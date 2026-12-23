#pragma once

#include "models/mistral5/kv_rows.h"
#include "models/mistral5/model.h"
#include "models/expert_profile.h"
#include "models/score_rows.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"

namespace ninfer::models::mistral5 {

struct Options {
    std::uint32_t max_context{}, sequences{}, prefill_chunk = 2048, lookup_tokens{}, mtp_tokens{};
    std::uint32_t trail_rows{}; // intermediate recurrent states in one verification round
    bool checkpoints{}, cuda_graphs{};
    // Banned words (--structured-output): each sequence keeps its recurrent state where a banned
    // word's hold began, in a buffer of that state's size, and can return there (hold()).
    bool holds{};
    // The target layers' rows (kv_rows.h); the MTP layer's are BF16.
    KvForm kv_form = KvForm::Exact;
    std::uint32_t image_cells{};
    std::optional<std::uint64_t> expert_cache_bytes;
    std::uint64_t rans_vram_bytes{}; // ExpertDeliveryOptions::rans_vram_bytes
    bool expert_lock{}; // ExpertDeliveryOptions::lock_primed
    bool expert_fxs{};  // ExpertDeliveryOptions::fxs (zero-lock exclusive VRAM<->host swap)
    bool adaptive_cache{}; // lend unused KV backing to the expert cache
    std::optional<ExpertRouteCounts> profile;
    // The share of a narrow call's missing experts copied to the GPU while CPU threads compute the
    // rest (cpu_experts.h). Unset: each call splits its misses by measured CPU and bus speeds.
    std::optional<float> expert_dma_share;
    std::uint32_t expert_cpu_threads{}; // 0: pool_cpu_count()
    ExpertDiskReads disk{};
    // Expert parallelism over every device of the context (--tensor-parallel, host or disk
    // experts): each device serves a contiguous share of every layer's routed experts from a
    // delivery and cache of its own, the shares in proportion to `expert_split` or, when it is
    // empty, to each device's room and bus speed.
    bool expert_parallel{};
    std::vector<double> expert_split;
    // --fast-prefill (lossy): a prompt's dense products of the text layers' matrices run on the
    // MMQ integer kernels, Q8_0 weights against Q8_1 inputs.
    bool fast_prefill{};
    std::shared_ptr<RouteTrace> trace;
    // --engram-graft PATH: the cross-tokenizer Engram graft sidecar. Empty: off.
    std::string engram_graft;
};

struct Memory {
    // kv_backed_bytes: what the device backs now, of kv_bytes at most. Beside an elastic expert
    // cache the attention caches grow with their sequences (kv_grows).
    std::uint64_t kv_bytes{}, kv_backed_bytes{}, workspace_bytes{}, drafter_bytes{};
    std::uint64_t trail_bytes{}; // included in kv_bytes
    bool kv_grows{};
    ExpertDeliveryMemory experts;
};

struct Snapshot {
    std::uint32_t position{};
};

struct Piece {
    std::uint32_t sequence;
    std::span<const std::int32_t> tokens;
    bool logits;
};

struct StepHostTimings {
    std::uint64_t graph_launch_ns    = 0;
    std::uint64_t graph_launch_calls = 0;
    std::uint64_t eager_launch_ns    = 0;
    std::uint64_t eager_launch_calls = 0;
    std::uint64_t embed_gather_ns    = 0;
};

class Executor {
public:
    static constexpr std::uint32_t kMaxLogitRows = 256;
    Executor(const Model& model, DeviceContext& device, Options options);
    ~Executor();
    const Options& options() const;
    Memory memory() const;
    Memory rank_memory(std::size_t rank) const;
    void warm_up();
    cudaStream_t head_stream() const;
    void check_experts() const;
    void prompt_phase(bool active);
    void idle_rebalance();
    ExpertDeliveryStats expert_stats() const;
    ExpertRouteCounts expert_totals() const;
    std::string expert_cpu_description() const; // ExpertDelivery::cpu_description
    // Each device's experts [first, last) under expert parallelism; empty otherwise.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> expert_ranges() const;

    // The most tokens one forward() takes: a chunk, or a span of several.
    std::uint32_t prompt_step() const;

    // The widest alone feed (a thinking control span after its anchor token) that still runs
    // through narrow expert delivery; 0 keeps such feeds in one forward().
    std::uint32_t narrow_feed_width() const;

    void set_media(std::uint32_t sequence, const qwen3_5::PreparedPromptData& prompt);
    // After the prompt stream has completed.
    double vision_seconds(std::uint32_t sequence) const;
    void reset(std::uint32_t sequence);
    std::uint32_t position(std::uint32_t sequence) const;
    void forward(std::uint32_t seq, std::span<const std::int32_t> tokens, std::uint32_t rows,
                 std::uint32_t state_at = 0);
    void score(std::uint32_t seq, std::span<const std::int32_t> tokens, std::size_t first,
               const LogitRows& take);
    void forward_branches(std::uint32_t seq, std::span<const std::int32_t> tokens,
                          std::span<const std::uint32_t> lengths);
    void forward_prompt_branches(std::uint32_t seq, std::span<const std::int32_t> prompt,
                                 std::span<const std::int32_t> tokens,
                                 std::span<const std::uint32_t> lengths);

    bool shares_prompt_passes() const { return true; }

    void forward_pieces(std::span<const Piece> pieces);
    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens);
    // Device-chained single-token decode (Item 4): consumes the previous step's sampled device
    // token id on-stream without host readback, backing up `recurrence` into verification_trail
    // slot 0 so rollback_chained() can restore exact state if the async readback terminates or
    // triggers a control span.
    [[nodiscard]] bool can_decode_chained(std::uint32_t slot) const noexcept;
    void decode_chained(std::uint32_t slot, const std::int32_t* device_token);
    void rollback_chained(std::uint32_t slot);
    [[nodiscard]] StepHostTimings step_host_timings() const noexcept;
    Tensor logits(std::uint32_t rows) const;

    std::uint32_t draft_tokens() const { return options().mtp_tokens; }

    void draft(std::span<const std::uint32_t> slots, std::span<const int> anchors,
               std::uint32_t steps, std::span<int> drafts, std::span<float> confidence);

    std::uint32_t verify_tokens() const {
        return std::max(options().lookup_tokens, options().mtp_tokens);
    }

    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths);
    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> kept);
    void snapshot(std::uint32_t seq, Snapshot& out);
    void restore(std::uint32_t seq, const Snapshot& from);

    // Banned words: keeps the state after the sequence's first `at` tokens, now where the sequence
    // stands there, else from the round that commit() keeps past it (Options::holds).
    void hold(std::uint32_t seq, std::uint32_t at);
    // Takes the sequence back `n` tokens to the state hold() kept; false where it kept none there.
    bool rewind(std::uint32_t seq, std::uint32_t n);
    // Any distance where hold() keeps, is to keep or can keep the state at `position` (the
    // sequence's position or a later one); 0 elsewhere and without Options::holds.
    std::uint32_t rewind_reach(std::uint32_t seq, std::uint32_t position) const;

    std::uint64_t image_bytes(std::uint32_t position) const;

    std::uint64_t image_stable_bytes(std::uint32_t) const { return 0; }

    std::uint32_t take_image_floor(std::uint32_t seq);

    Snapshot save_image(std::uint32_t seq, const Snapshot* at, std::span<std::byte* const> pages,
                        std::size_t page_bytes, std::size_t first_page = 0);
    void load_image(std::uint32_t seq, const Snapshot& at, std::span<std::byte* const> pages,
                    std::size_t page_bytes);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::mistral5
