#pragma once

// Unified Permuted 2-Bit INT8 Tensor-Core Proxy + Exact Q6_K Rescore Head for sm_89 (K = 2048).
// Adapted from KurrynDev13/Basalt-Ada (7b1d1064f7: head_proxy.cuh, q6k_vhead.{hpp,cu}),
// extended with a unified permuted layout serving both MTP proposal (131K) and target verify
// (248K), overflow-proof per-block top-16 + exact binary-search top-R selection, DraftMentions
// exact scoring, and bit-exact NInfer Q6_K rescore (memcmp == 0 on all rescored rows).

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::gguf {

class Q6KProxyHead {
public:
    static constexpr std::int32_t kHidden         = 2048;
    static constexpr std::int32_t kMaxCols        = 8;
    static constexpr std::int32_t kMaxRescore     = 256;
    static constexpr std::int32_t kGreedyRescore  = 128;
    static constexpr std::int32_t kSampledRescore = 256;

    Q6KProxyHead() = default;
    ~Q6KProxyHead();
    Q6KProxyHead(const Q6KProxyHead&)            = delete;
    Q6KProxyHead& operator=(const Q6KProxyHead&) = delete;
    Q6KProxyHead(Q6KProxyHead&& other) noexcept;
    Q6KProxyHead& operator=(Q6KProxyHead&& other) noexcept;

    [[nodiscard]] static bool supported(std::int32_t vocab_rows, std::int32_t k,
                                        std::int32_t proposal_rows = 0);

    // Build the unified permuted 2-bit proxy from resident device Q6_K weights `w_q6k`
    // ([vocab_rows, k]). When `proposal_ids_dev != nullptr && proposal_rows > 0`, places those
    // rows first in [0..proposal_rows) so both MTP proposal and target verify share one buffer.
    void build(const void* w_q6k, std::int32_t vocab_rows, std::int32_t k,
               const std::int32_t* proposal_ids_dev, std::int32_t proposal_rows,
               cudaStream_t stream);

    [[nodiscard]] bool ready() const noexcept { return wq_ != nullptr; }
    [[nodiscard]] std::size_t bytes() const noexcept { return total_bytes_; }
    [[nodiscard]] std::int32_t vocab_rows() const noexcept { return vocab_rows_; }
    [[nodiscard]] std::int32_t proposal_rows() const noexcept { return proposal_rows_; }

    // MTP Proposal Mode (T = 1, shortlist [0..proposal_rows) + optional exact DraftMentions).
    // Outputs remapped public token IDs `out_top1` (required), `out_top2` (optional), and
    // `out_logprob` (optional, log-probability of top1 over shortlist + mentions).
    void proposal_step(const void* x_bf16, const std::int32_t* mentions_ids,
                       std::int32_t mentions_count, std::int32_t* out_top1,
                       std::int32_t* out_top2, float* out_logprob, cudaStream_t stream,
                       const void* mentions_bf16 = nullptr) const;

    // Target Verify / Decode Mode (cols in 1..8, full vocab_rows).
    // Writes finite negative floor (-1.045e37f, BF16 0xFCFC) to non-rescored rows and exact
    // bit-for-bit Q6_K BF16 logits to the top `rescore_k` (128 greedy / 256 sampled) candidates.
    void verify_head(const void* x_bf16, std::int32_t cols, std::int32_t rescore_k,
                     void* out_logits_bf16, cudaStream_t stream) const;

    // DFlash2 Top-16 Candidate Selection Mode (cols in 1..8).
    // Scans either the proposal shortlist [0..proposal_rows) (+ optional contiguous BF16 mentions)
    // or full vocab_rows, rescores top-128 exact Q6_K rows per column, and writes exact sorted
    // top-16 public token IDs (< valid_domain) and BF16-rounded FP32 logits.
    void dflash2_select(const void* x_bf16, std::int32_t cols, std::int32_t valid_domain,
                        bool use_shortlist, const std::int32_t* mentions_ids,
                        const void* mentions_bf16, std::int32_t mentions_count,
                        std::int32_t* out_ids, float* out_scores, cudaStream_t stream) const;

private:
    void release() noexcept;

    const std::uint8_t* w_q6k_ = nullptr;
    void* wq_                  = nullptr;
    void* sc_                  = nullptr;
    std::int32_t* perm_        = nullptr;
    std::int8_t* qs_           = nullptr;
    void* ds_                  = nullptr;
    void* block_cands_         = nullptr;
    void* tile_part_           = nullptr;
    float* mention_exact_      = nullptr;
    std::int32_t* pick_prow_   = nullptr;
    float* pick_approx_        = nullptr;
    float* pick_exact_         = nullptr;
    std::int32_t vocab_rows_   = 0;
    std::int32_t proposal_rows_= 0;
    std::int32_t grid_         = 144;
    std::size_t total_bytes_   = 0;
};

} // namespace ninfer::ops::gguf
