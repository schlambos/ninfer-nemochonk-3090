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

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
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
    // Bounded VRAM row cache (CUDA sprint): table rows held on device, keyed by row id.
    // 0 keeps the default. Budget cap is 512 MiB; the default uses ~320 MiB on the 3090.
    std::uint64_t cache_slots           = 0;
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

// FP32 -> FP16 (round-to-nearest-even), the exact conversion the eager oracle stages rows with.
[[nodiscard]] std::uint16_t engram_float_to_half(float value);
// Direct-mapped VRAM cache slot of a table row (multiplicative hash, Lemire reduction).
[[nodiscard]] inline std::uint32_t engram_cache_slot(std::int32_t row, std::uint32_t slots) {
    const std::uint32_t h = static_cast<std::uint32_t>(row) * 2654435761U;
    return static_cast<std::uint32_t>((static_cast<std::uint64_t>(h) * slots) >> 32);
}

// Counters of the CUDA-graph graft path (atomics; read via EngramGraft::stats()).
struct EngramGraftStats {
    std::uint64_t bridge_ns = 0, bridge_calls = 0;
    std::uint64_t hash_ns = 0, hash_calls = 0;
    std::uint64_t fetch_ns = 0, fetch_rows = 0, fetch_calls = 0;
    std::uint64_t gather_ns = 0, gather_calls = 0;
    std::uint64_t cache_hits = 0, cache_misses = 0, cache_evictions = 0, direct_rows = 0;
    std::uint64_t graph_prepares = 0, eager_prepares = 0, gather_recoveries = 0;
    std::uint64_t prep_thread_posts = 0;
    std::uint64_t rows_requested = 0;
};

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

    // CUDA-graph decode path: prepares the current call's rows into the fixed device buffers
    // the captured graph reads (dev rows/keep), on the graft side stream, overlapped with the
    // main stream's in-flight work by the prep service thread; records the ready event and makes
    // `stream` wait for it. No host synchronisation on `stream`. Call between begin_call and the
    // graph launch; graph_prepared() then holds until end_call.
    bool prepare_graph(cudaStream_t stream);
    [[nodiscard]] bool graph_prepared() const noexcept { return graph_prepared_; }
    // Records that `stream` has consumed the fixed buffers (graph launch or eager projection),
    // so the next preparation may overwrite them. Called by the executor after a graph launch.
    void note_launch(cudaStream_t stream);
    [[nodiscard]] EngramGraftStats stats() const;
    [[nodiscard]] std::uint64_t cache_bytes() const noexcept { return cache_bytes_; }
    [[nodiscard]] std::uint32_t cache_slots() const noexcept { return cache_slots_; }

    // Unit-test surface for the GPU path: hash of one donor window on device, one position's
    // gathered row through hash/cache/gather, and single table rows direct vs through the cache.
    [[nodiscard]] bool hash_gpu_ids(int slot, std::span<const std::int32_t> donor_ids,
                                    EngramGraftMode mode, std::uint64_t seed,
                                    std::int32_t* out_rows);
    [[nodiscard]] bool fetch_row_prepared(int slot, std::int64_t position,
                                          std::span<const std::int32_t> call_tokens, std::int64_t pos0,
                                          std::uint16_t* out_row_bits, bool& dead);
    [[nodiscard]] bool read_table_row_direct(std::int32_t row_id, float* out_row);
    [[nodiscard]] bool read_table_row_cached(std::int32_t row_id, std::uint16_t* out_row_bits);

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

    // One call row bridged for staging: donor suffix (newest first) and liveness.
    struct RowPrep {
        bool dead = true;
        std::array<std::int32_t, 4> suffix{{-1, -1, -1, -1}};
        std::int64_t position = -1;
        std::uint32_t sequence = 0;
        std::vector<std::int32_t> donor_ids; // trace only
    };
    [[nodiscard]] std::vector<RowPrep> bridge_tile(int t0, int tn);
    // Hash -> cache fill -> gather for bridged rows into the fixed dev rows/keep buffers.
    // When `main_stream` is non-null the ready event is recorded and the stream waits for it;
    // otherwise the graft stream is synchronised before returning (test/eager-tile use).
    void stage_prepared(int slot, const std::vector<RowPrep>& preps, cudaStream_t main_stream);
    void enqueue_projection(int slot, int tn, float* residual, float rms_eps, cudaStream_t stream,
                            bool debug_h);
    [[nodiscard]] bool read_table_row(int row_id, float* out_row);
    [[nodiscard]] bool read_table_raw(int row_id, std::uint8_t* codes, std::uint8_t* scales);
    void prep_thread_main();

    EngramGraftSpec spec_;
    EngramGraftMeta meta_;
    std::shared_ptr<const qwen3_5::frontend::Tokenizer> recipient_;
    std::unique_ptr<qwen3_5::frontend::Tokenizer> donor_;
    std::string donor_json_, donor_config_, donor_generation_;
    std::unique_ptr<qwen4_exp::NgramTableReader> weights_, scales_;
    std::uint64_t weight_offset_ = 0, scale_offset_ = 0;
    int table_fd_ = -1; // direct pread descriptor for small miss batches (same file/offsets)
    Slot slot_[kEngramMaxSlots];
    cublasHandle_t blas_ = nullptr;

    std::vector<std::vector<std::int32_t>> history_;
    std::span<const std::int32_t> call_tokens_;
    std::vector<EngramSeg> call_segs_;
    bool call_open_ = false;

    // Staging for one tile.
    std::unique_ptr<PinnedHostBuffer> host_rows_, host_keep_;
    DeviceBuffer dev_rows_, dev_keep_, dev_kv_, dev_gates_, dev_h_, dev_h_post_;
    // Fixed-address graph staging (allocated once, never moved): donor suffixes, hashed row
    // ids, hash constants, the bounded VRAM row cache and its pinned side-stream staging.
    DeviceBuffer dev_suffix_, dev_row_ids_, dev_token_map_, dev_mult_, dev_primes_, dev_offsets_;
    DeviceBuffer dev_lut_, dev_miss_count_, dev_miss_list_, dev_miss_ids_;
    DeviceBuffer dev_codes_stage_, dev_scales_stage_, cache_data_, cache_tags_;
    std::unique_ptr<PinnedHostBuffer> host_suffix_, host_row_ids_, host_codes_stage_,
        host_scales_stage_, host_miss_count_;
    std::vector<std::int32_t> host_cache_tags_; // host mirror of cache_tags_ (-1: empty)
    std::uint32_t cache_slots_ = 0;
    std::uint64_t cache_bytes_ = 0;
    cudaStream_t graft_stream_ = nullptr;
    cudaEvent_t prep_done_ = nullptr, main_done_ = nullptr, gates_done_ = nullptr;
    bool main_done_recorded_ = false;
    int device_index_ = 0;
    bool graph_prepared_ = false;
    // Prep service thread (ExpertDelivery service pattern): bridges/hashes/fetches/gathers for
    // graph decode while the caller's stream keeps working. Depth one, waited before launch.
    std::thread prep_thread_;
    std::mutex prep_mu_;
    std::condition_variable prep_cv_;
    bool prep_stop_ = false, prep_pending_ = false, prep_done_flag_ = false;
    int prep_slot_ = -1;
    cudaStream_t prep_stream_ = nullptr;
    std::exception_ptr prep_error_;
    bool prep_disabled_ = false;
    // Lazy gate-fire accounting (gates copied async, counted when the copy lands).
    std::unique_ptr<PinnedHostBuffer> host_gates_pinned_;
    bool gates_pending_ = false;
    int gates_pending_rows_ = 0;
    // Trace scratch kept across a tile (positions/sequences/row ids for the text trace).
    std::vector<RowPrep> trace_preps_;
    std::vector<std::int32_t> trace_row_ids_;
    // Monotonic counters (prep thread and caller both update).
    std::atomic<std::uint64_t> c_bridge_ns_{0}, c_bridge_calls_{0}, c_hash_ns_{0}, c_hash_calls_{0};
    std::atomic<std::uint64_t> c_fetch_ns_{0}, c_fetch_rows_{0}, c_fetch_calls_{0};
    std::atomic<std::uint64_t> c_gather_ns_{0}, c_gather_calls_{0};
    std::atomic<std::uint64_t> c_cache_hits_{0}, c_cache_misses_{0}, c_cache_evictions_{0};
    std::atomic<std::uint64_t> c_direct_rows_{0}, c_recoveries_{0}, c_rows_requested_{0};
    std::atomic<std::uint64_t> c_graph_prepares_{0}, c_eager_prepares_{0}, c_prep_posts_{0};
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

// GPU hash: suffix [rows][4] donor ids, newest first (-1: absent) -> row ids [rows][n_cols].
// Bit-identical to engram_hash_donor_ids over the same donor window (tested head by head).
void engram_hash_gpu(const std::int32_t* suffix, const float* keep, const std::int32_t* token_map,
                     int token_map_size, const std::uint64_t* mult, const std::uint32_t* primes,
                     const std::uint32_t* offsets, std::int32_t pad, int shuffled,
                     std::uint64_t seed, int slot, int rows, std::int32_t* out_rows,
                     cudaStream_t stream);
// GPU gather/dequant from the VRAM row cache into FP16 rows [rows][row_dim]; tag misses are
// zeroed and appended to the miss list (count first) for host recovery.
void engram_gather_gpu(const std::uint8_t* cache_data, const std::int32_t* cache_tags,
                       std::uint32_t slots, const std::int32_t* row_ids, const float* keep,
                       const float* lut, std::uint32_t n_rows, int rows, int n_cols, int head_dim,
                       std::uint16_t* out_rows, std::uint32_t* miss_count, std::int32_t* miss_list,
                       int miss_capacity, cudaStream_t stream);
// Cache fill: staged raw rows (codes [count][head_dim], scales [count][head_dim/32]) -> cache.
void engram_fill_gpu(const std::uint8_t* codes, const std::uint8_t* scales,
                     const std::int32_t* row_ids, int count, int head_dim, std::uint8_t* cache_data,
                     std::int32_t* cache_tags, std::uint32_t slots, cudaStream_t stream);
// One cached table row dequantised to FP16 bits [head_dim] (cache verification surface).
void engram_cache_row_gpu(const std::uint8_t* cache_data, const std::int32_t* cache_tags,
                          std::uint32_t slots, std::int32_t row_id, const float* lut, int head_dim,
                          std::uint16_t* out_bits, std::uint32_t* miss_count, cudaStream_t stream);

} // namespace ninfer::models::mistral5
