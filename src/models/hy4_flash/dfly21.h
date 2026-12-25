#pragma once

// Native CUDA DFly2.1 speculative block drafter for Tencent Hy4-Flash.
// Ported and adapted from chonk.cpp (donor-v242: new/src/chonk/dfly21.{h,cpp},
// dfly21-adaptive.h, MIT / llama.cpp-derived) into NInfer native CUDA kernels
// and ops::gguf::vector_product with zero persistent draft KV cache and zero
// CPU-GPU index gather round-trips.

#include "core/device_buffer.h"
#include "core/pinned_memory.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::hy4_flash {

struct Dfly21Hparams {
    std::uint32_t n_embd             = 3072;
    std::uint32_t n_layer            = 5;
    std::uint32_t n_ff               = 9216;
    std::uint32_t n_head             = 32;
    std::uint32_t n_head_kv          = 1;
    std::uint32_t q_lora_rank        = 1024;
    std::uint32_t kv_lora_rank       = 512;
    std::uint32_t qk_head_dim        = 256; // qk_nope + qk_rope
    std::uint32_t v_head_dim         = 256;
    std::uint32_t rope_dim           = 64;
    std::uint32_t vocab_size         = 120832;
    float rms_norm_eps               = 1e-5F;

    std::uint32_t block_size         = 8;
    std::int32_t mask_token_id       = 120009;
    std::vector<std::int32_t> target_kv_layers;
    std::vector<std::int32_t> target_index_layers;
    std::uint32_t target_index_topk  = 2048;
    std::string mtp_fusion           = "fuse012";
    bool sample_from_anchor          = true;
    bool attn_post_proj_norm         = true;
    bool attn_causal                 = true;
    bool gated_mla                   = true;
    bool learnable_sink              = true;
    bool enable_logit_correction     = true;
    std::uint32_t lc_rank            = 128;
    std::uint32_t lc_intermediate    = 3072;
    std::uint32_t lc_num_slots       = 7;
    bool enable_confidence_head      = true;
    bool confidence_head_with_lc     = true;
};

// Adaptive verify-length policy ported from chonk.cpp dfly21-adaptive.h (MIT).
struct Dfly21AdaptiveConfig {
    bool enabled       = false; // NINFER_DFLY_ADAPTIVE
    float alpha_miss   = 0.45F; // NINFER_DFLY_ALPHA_MISS
    float beta         = 0.72F; // NINFER_DFLY_BETA
    int k_min          = 1;     // NINFER_DFLY_K_MIN
    float cum_conf_min = 0.0F;  // NINFER_DFLY_CUM_CONF_MIN
    float conf_thresh  = 0.0F;  // NINFER_DFLY_CONF_THRESH
};

inline Dfly21AdaptiveConfig dfly21_adaptive_config_from_env() {
    auto parse_bool = [](const char* name, bool def) {
        const char* e = std::getenv(name);
        if (!e || !e[0]) { return def; }
        return std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 || std::strcmp(e, "on") == 0;
    };
    auto parse_float = [](const char* name, float def, float lo, float hi) {
        const char* e = std::getenv(name);
        if (!e || !e[0]) { return def; }
        char* end = nullptr;
        const float v = std::strtof(e, &end);
        if (end == e || !std::isfinite(v)) { return def; }
        return std::max(lo, std::min(hi, v));
    };
    auto parse_int = [](const char* name, int def, int lo, int hi) {
        const char* e = std::getenv(name);
        if (!e || !e[0]) { return def; }
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end == e) { return def; }
        return int(std::max<long>(lo, std::min<long>(hi, v)));
    };
    Dfly21AdaptiveConfig cfg;
    cfg.enabled      = parse_bool("NINFER_DFLY_ADAPTIVE", false);
    cfg.alpha_miss   = parse_float("NINFER_DFLY_ALPHA_MISS", 0.45F, 0.0F, 100.0F);
    cfg.beta         = parse_float("NINFER_DFLY_BETA", 0.72F, 0.01F, 4.0F);
    cfg.k_min        = parse_int("NINFER_DFLY_K_MIN", 1, 0, 7);
    cfg.cum_conf_min = parse_float("NINFER_DFLY_CUM_CONF_MIN", 0.0F, 0.0F, 1.0F);
    cfg.conf_thresh  = parse_float("NINFER_DFLY_CONF_THRESH", 0.0F, 0.0F, 1.0F);
    return cfg;
}

struct Dfly21VramHitTracker {
    std::uint64_t prev_hits   = 0;
    std::uint64_t prev_misses = 0;
    float ema_hit             = 1.0F;
    bool initialized          = false;

    float update(std::uint64_t hits, std::uint64_t misses, bool valid) noexcept {
        if (!valid) {
            ema_hit     = 1.0F;
            initialized = false;
            return 1.0F;
        }
        const std::uint64_t dh = hits >= prev_hits ? (hits - prev_hits) : hits;
        const std::uint64_t dm = misses >= prev_misses ? (misses - prev_misses) : misses;
        prev_hits              = hits;
        prev_misses            = misses;
        const std::uint64_t dt = dh + dm;
        if (dt > 0) {
            const float cur = float(double(dh) / double(dt));
            ema_hit         = initialized ? (0.35F * cur + 0.65F * ema_hit) : cur;
            initialized     = true;
        } else if (!initialized) {
            return 1.0F;
        }
        return std::max(0.0F, std::min(1.0F, ema_hit));
    }
};

inline int dfly21_choose_verify_len(const float* conf, int n_draft,
                                    const Dfly21AdaptiveConfig& cfg,
                                    float recent_vram_hit_rate) noexcept {
    if (n_draft <= 0) { return 0; }
    int take = n_draft;
    if (cfg.conf_thresh > 0.0F && conf != nullptr) {
        take = 0;
        while (take < n_draft && conf[take] >= cfg.conf_thresh) { ++take; }
    }
    if (take <= 0) { return 0; }

    const bool use_cum = std::isfinite(cfg.cum_conf_min) && cfg.cum_conf_min > 0.0F;
    if (!cfg.enabled && !use_cum) { return take; }
    if (conf == nullptr) { return take; }

    int k_hi = take;
    if (use_cum) {
        float surv = 1.0F;
        k_hi       = 0;
        for (int j = 0; j < take; ++j) {
            const float c = std::isfinite(conf[j]) ? std::max(0.0F, std::min(1.0F, conf[j])) : 0.0F;
            surv *= c;
            if (surv < cfg.cum_conf_min) { break; }
            k_hi = j + 1;
        }
    }
    if (!cfg.enabled) { return k_hi; }

    const int k_lo = std::max(0, std::min(cfg.k_min, take));
    if (k_hi < k_lo) { return k_hi; }

    const float hit = std::isfinite(recent_vram_hit_rate)
                          ? std::max(0.0F, std::min(1.0F, recent_vram_hit_rate))
                          : 1.0F;
    const float miss_scale = cfg.alpha_miss * (1.0F - hit);

    int best_k       = k_lo;
    float best_score = -1.0F;
    float surv       = 1.0F;
    float exp_acc    = 1.0F;
    if (k_lo == 0) {
        best_k     = 0;
        best_score = 1.0F;
    }
    for (int k = 1; k <= k_hi; ++k) {
        const float c =
            std::isfinite(conf[k - 1]) ? std::max(0.0F, std::min(1.0F, conf[k - 1])) : 0.0F;
        surv *= c;
        exp_acc += surv;
        if (k < k_lo) { continue; }
        const float cost  = 1.0F + miss_scale * (std::pow(float(k + 1), cfg.beta) - 1.0F);
        const float score = exp_acc / cost;
        if (score > best_score) {
            best_score = score;
            best_k     = k;
        }
    }
    return best_k;
}

struct Dfly21TargetMatrix {
    bool is_bf16                  = false;
    ops::gguf::GgmlType ggml      = ops::gguf::GgmlType::Q4_K;
    const void* data              = nullptr;
    int rows                      = 0;
    int k                         = 0;
    std::int64_t row_bytes        = 0;
};

struct Dfly21DraftRequest {
    Dfly21TargetMatrix token_embedding;
    Dfly21TargetMatrix output_head;
    const float* freq_sparse = nullptr;
    std::span<const __half* const> hist_caches;
    std::span<const std::int32_t* const> vis_pos;
    std::span<const std::int32_t* const> vis_count;
    const float* d_h_prev      = nullptr;
    std::int32_t anchor_token  = 0;
    std::int32_t anchor_pos    = 0;
    std::int32_t max_draft     = 7;
    std::int32_t* out_tokens   = nullptr;
    float* out_conf            = nullptr;
    cudaStream_t stream        = nullptr;
};

class Dfly21Drafter {
public:
    explicit Dfly21Drafter(const std::filesystem::path& gguf_path, cudaStream_t stream);
    ~Dfly21Drafter();
    Dfly21Drafter(const Dfly21Drafter&)            = delete;
    Dfly21Drafter& operator=(const Dfly21Drafter&) = delete;

    [[nodiscard]] const Dfly21Hparams& hparams() const noexcept;
    [[nodiscard]] std::uint32_t max_draft_tokens() const noexcept;
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept;

    void run_selftest(cudaStream_t stream) const;

    std::int32_t draft(const Dfly21DraftRequest& req);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::hy4_flash
