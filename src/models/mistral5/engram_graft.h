#pragma once

// Cross-tokenizer Engram graft sidecar for Mistral 5 Nano (off by default; --engram-graft PATH).
//
// Ported from basalt PR #3932 (Orolol, MIT): `src/models/mistral5/engram_graft.{hpp,cpp}`,
// `engram_graft_spec.cpp` and `kernels/engram_graft.cu`. Adapted to ninfer:
//   * the donor table is read through qwen4_exp::NgramTableReader, ninfer's own SSD/RAM row
//     reader, instead of basalt's ngram::PleReader; the official DeepSeek-V4.1-Flash-1214
//     Layer-1 shard keeps its FP8 codes and UE8M0 scales in two arrays, so one reader serves
//     each (rows of 256 and of 8 bytes);
//   * the donor tokenizer is ninfer's own qwen3_5::frontend::Tokenizer over the donor's
//     tokenizer.json (basalt loaded a GGUF/directory byte-level BPE);
//   * the projection multiplies the adapter's published FP16 weights with cuBLAS HGEMM and an
//     FP32 accumulator (basalt quantised them to Q8_0 and used MMVQ / INT8 GEMM);
//   * the injection kernel is the donor's, unchanged, over ninfer's three-stream residual.
// The adapter weights are nxtlvltech's clean-room Apache-2.0 `basalt_pr3932` bundle, trained
// against the donor's exact forward equation (signed-sqrt sigmoid gate, max(0, g - tau),
// post-sigmoid stream mask, alpha).
//
// Without the flag nothing here is constructed, allocated or called.

#include "core/device_buffer.h"
#include "core/pinned_memory.h"
#include "models/mistral5/model.h"
#include "models/mistral5/weights.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen4_exp/ngram_table.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::mistral5 {

inline constexpr int kEngramStreams   = 3;  // the three mHC residual streams
inline constexpr int kEngramMaxSlots  = 2;  // donor insertion slots (blk.1, blk.14)
inline constexpr int kEngramTile      = 256; // rows per prefill tile

enum class EngramGraftMode { TrueHash, ShuffledHash };

// The manifest (`engram_graft.json`) or adapter directory `--engram-graft` names.
struct EngramGraftSpec {
    std::filesystem::path engram_file; // donor Layer-1 table (DeepSeek safetensors shard)
    std::filesystem::path donor_vocab; // donor tokenizer.json, or the directory holding it
    std::filesystem::path meta_json;
    std::filesystem::path token_map;
    std::filesystem::path kv_bin[kEngramMaxSlots];
    std::filesystem::path gate_bin[kEngramMaxSlots];
    float alpha[kEngramMaxSlots]        = {0.0F, 0.0F};
    float tau[kEngramMaxSlots]          = {0.0F, 0.0F};
    float stream_mask[kEngramStreams]   = {0.0F, 0.0F, 1.0F};
    int window_tokens                   = 8;
    bool prefill_only                   = false;
    EngramGraftMode mode                = EngramGraftMode::TrueHash;
    std::uint64_t shuffle_seed          = 20260405ULL;
    std::uint64_t cache_rows            = 1ULL << 20;
    std::uint64_t ram_mib               = 0; // rows cached in RAM by the reader (0: none)
};

// Donor hash geometry (`ds41_engram_meta.json` + `ds41_token_map.bin`).
struct EngramGraftMeta {
    int n_slots                        = 0;
    int ple_layers[kEngramMaxSlots]    = {-1, -1};
    int n_gram                         = 4;
    int heads_per_ngram                = 8;
    int head_dim                       = 256;
    std::uint64_t n_rows               = 0;
    std::int32_t pad_mapped_id         = 2;
    std::vector<std::uint64_t> mult;    // [slots * n_gram]
    std::vector<std::uint32_t> offsets; // [slots * n_cols]
    std::vector<std::uint32_t> primes;  // [slots * n_cols]
    std::vector<std::int32_t> token_map;

    [[nodiscard]] int n_cols() const { return (n_gram - 1) * heads_per_ngram; }
    [[nodiscard]] int row_dim() const { return n_cols() * head_dim; }
};

// One sequence's share of a call's rows. Positions and token lookup stay inside this share;
// row0 only places its output rows in the flat batch.
struct EngramSeg {
    std::uint32_t sequence = 0;
    int row0               = 0; // first output row of this share in the flat batch
    int rows               = 0;
    int tok_offset         = 0; // index in the call's tokens of this share's first token
    std::int64_t pos0      = 0; // sequence position of this share's first token
};

// Deterministic SplitMix64 within-bucket row scrambler: the SHUFFLED_HASH negative control.
[[nodiscard]] std::int32_t engram_shuffle_in_bucket(std::int32_t row_id, std::uint32_t offset,
                                                    std::uint32_t prime, std::uint64_t seed, int slot,
                                                    int col);

// The `n_cols` table rows a trailing donor-token window addresses (donor's rolling XOR hash).
void engram_hash_donor_ids(const EngramGraftMeta& meta, int slot, const std::int32_t* ds_ids, int n_ds,
                           EngramGraftMode mode, std::uint64_t shuffle_seed, std::int32_t* out_rows);

class EngramGraft {
public:
    // Loads the manifest, both tokenizers, the donor table readers and the adapter weights on the
    // current device. Throws std::runtime_error on anything it cannot load.
    EngramGraft(const std::filesystem::path& path, const Model& model, std::uint32_t sequences,
                cublasHandle_t blas);
    ~EngramGraft();
    EngramGraft(const EngramGraft&)            = delete;
    EngramGraft& operator=(const EngramGraft&) = delete;

    [[nodiscard]] const EngramGraftSpec& spec() const noexcept { return spec_; }
    [[nodiscard]] const EngramGraftMeta& meta() const noexcept { return meta_; }
    [[nodiscard]] std::uint64_t device_bytes() const noexcept { return device_bytes_; }
    [[nodiscard]] std::uint64_t host_bytes() const noexcept { return host_bytes_; }
    [[nodiscard]] std::uint64_t rows_fetched() const noexcept;
    [[nodiscard]] std::uint64_t gate_fires() const noexcept;
    [[nodiscard]] std::uint64_t dead_rows() const noexcept;

    // The slot inserted at `layer` (a model.layers index), or -1.
    [[nodiscard]] int slot_for_layer(int layer) const noexcept;

    // Records a call's tokens at `position`, dropping anything the sequence has rolled back.
    void observe(std::uint32_t sequence, std::span<const std::int32_t> tokens, std::uint32_t position);
    // Clears one sequence's recipient-token history (a reset sequence must not see its old bridge).
    void reset(std::uint32_t sequence) noexcept;
    // The call whose rows `apply` serves: `tokens` are the call's host tokens.
    void begin_call(std::span<const std::int32_t> tokens, std::span<const EngramSeg> segs);
    void end_call() noexcept;

    // Injects slot `slot` into `residual` ([rows][3][hidden] FP32) before the layer runs.
    void apply(int slot, float* residual, int rows, float rms_eps, cudaStream_t stream);

    // Unit-test surface: the row ids and the gathered row of one position, without a device.
    [[nodiscard]] bool bridge_rows(std::uint32_t sequence, std::int64_t position,
                                   std::span<const std::int32_t> call_tokens, std::int64_t pos0,
                                   int slot, std::int32_t* out_rows, bool& dead) const;
    [[nodiscard]] bool fetch_row(int slot, std::int64_t position, std::span<const std::int32_t> call_tokens,
                                 std::int64_t pos0, float* out_row, bool& dead);

private:
    struct Slot {
        bool loaded = false;
        DeviceBuffer kv;    // FP16 [(kStreams + 1) * hidden][row_dim]
        DeviceBuffer gate;  // FP32 [kStreams][hidden]
        float alpha = 0.0F;
        float tau   = 0.0F;
    };

    void load_spec(const std::filesystem::path& path);
    void load_meta();
    void load_donor_tokenizer();
    void load_table();
    void load_weights();

    // The trailing recipient window of the token at `position`, bridged into donor ids.
    [[nodiscard]] bool bridge(std::uint32_t sequence, std::int64_t position,
                              std::span<const std::int32_t> call_tokens, std::int64_t pos0,
                              std::vector<std::int32_t>& donor_ids) const;
    [[nodiscard]] std::int32_t token_at(std::uint32_t sequence, std::int64_t position,
                                        std::span<const std::int32_t> call_tokens,
                                        std::int64_t pos0) const;

    EngramGraftSpec spec_;
    EngramGraftMeta meta_;
    std::shared_ptr<const qwen3_5::frontend::Tokenizer> recipient_;
    std::unique_ptr<qwen3_5::frontend::Tokenizer> donor_;
    std::string donor_json_, donor_config_, donor_generation_;
    std::unique_ptr<qwen4_exp::NgramTableReader> weights_, scales_;
    std::uint64_t weight_offset_ = 0, scale_offset_ = 0;
    Slot slot_[kEngramMaxSlots];
    cublasHandle_t blas_ = nullptr;

    std::vector<std::vector<std::int32_t>> history_;
    std::span<const std::int32_t> call_tokens_;
    std::vector<EngramSeg> call_segs_;
    bool call_open_ = false;

    // Staging for one tile.
    std::unique_ptr<PinnedHostBuffer> host_rows_, host_keep_;
    DeviceBuffer dev_rows_, dev_keep_, dev_kv_, dev_gates_, dev_h_, dev_h_post_;
    std::vector<float> host_gates_, host_h_, host_h_post_;
    // NINFER_ENGRAM_TRACE=path: one line per applied row (position, keep, gate, row sum, row ids).
    std::ofstream trace_;
    // NINFER_ENGRAM_TRACE_H=path: per row (int64 position, float keep, float gate, hidden floats).
    std::ofstream trace_h_;
    std::vector<std::uint64_t> ids_scratch_;
    std::vector<std::uint8_t> raw_weights_, raw_scales_;
    std::vector<std::int32_t> row_ids_scratch_;
    std::vector<float> row_f32_;

    std::uint64_t device_bytes_ = 0, host_bytes_ = 0;
    std::uint64_t rows_fetched_ = 0, gate_fires_ = 0, dead_rows_ = 0;
};

// The injection kernel (donor's `engram_graft_apply`), over kv [rows][(kStreams + 1) * width].
// `gates` (optional, [rows]) receives each row's thresholded gate of the masked stream; `debug_h`
// and `debug_h_post` (optional, [rows][width]) receive that stream's values before and after.
void engram_graft_apply(const float* kv, const float* gate_w, const float* keep, int rows, int width,
                        float rms_eps, float tau, float alpha, float s0, float s1, float s2,
                        float* streams, float* gates, float* debug_h, float* debug_h_post,
                        cudaStream_t stream);

} // namespace ninfer::models::mistral5
