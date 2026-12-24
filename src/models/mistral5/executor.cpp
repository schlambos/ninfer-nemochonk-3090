#include "models/mistral5/executor.h"
#include "models/mistral5/engram_graft.h"

#include "core/decode_graph.h"
#include "models/weight_read_ahead.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_parallel.h"
#include "core/growable_region.h"
#include "core/pinned_memory.h"
#include "core/tensor_parallel.h"
#include "core/tensor_split.h"
#include "core/vmm.h"
#include "models/mistral5/cpu_experts.h"
#include "models/mistral5/kernels.h"
#include "models/inkling2/vision_kernels.h"

#include "ninfer/ops/argmax.h"
#include "ninfer/ops/linear.h"
#include "ops/common/device_tier.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <stdexcept>
#include <utility>

namespace ninfer::models::mistral5 {
namespace {

using kernels::B;
using Tokens  = std::span<const std::int32_t>;
using Indices = std::span<const std::uint32_t>;

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Mistral 5 projection failed, ") +
                                 cublasGetStatusString(status));
    }
}

struct Blas {
    cublasHandle_t handle{};

    Blas() { check_blas(cublasCreate(&handle)); }

    ~Blas() { cublasDestroy(handle); }

    Blas(const Blas&)            = delete;
    Blas& operator=(const Blas&) = delete;
};

// A sequence's attention caches, each layer's rows for every position of the context: owned whole,
// or, beside an elastic expert cache, a growable region whose rows are backed only as far as the
// sequence has reached (Impl::back), so that the expert cache holds the rest of the device until
// then.
struct Caches {
    DeviceBuffer owned;
    GrowableRegion region;
    void* p = nullptr;
    std::size_t bytes = 0;
    std::uint32_t backed = 0; // positions backed in every layer
};

// A fixed-VA workspace whose ordinary chunk/decode prefix stays backed. A wide prompt maps only
// the span tail it needs, then returns those granules to the elastic expert cache. The reservation
// and every pointer captured in a CUDA Graph stay unchanged throughout.
struct FixedWorkspace {
    GrowableRegion region;
    void* p = nullptr;
    std::size_t bytes = 0;     // logical capacity
    std::size_t baseline = 0;  // logical bytes every ordinary chunk needs
    std::size_t resident = 0;  // physical prefix backed at rest, granule-aligned

    void reset(std::size_t logical, std::size_t ordinary, int device) {
        bytes = logical;
        baseline = ordinary;
        resident = 0;
        p = nullptr;
        if (!bytes) {
            region = GrowableRegion();
            return;
        }
        region = GrowableRegion(bytes, {.device = device});
        p = region.data();
        const std::size_t granule = region.granule();
        resident = std::min(region.bytes(), (baseline + granule - 1) / granule * granule);
        if (resident && !region.map(0, resident)) {
            throw DeviceMemoryExhausted("Mistral 5 Nano: cannot back the fixed workspace prefix");
        }
    }

    std::size_t end_for(std::size_t required) const {
        if (!region) { return 0; }
        const std::size_t granule = region.granule();
        const std::size_t logical = std::max(required, baseline);
        return std::min(region.bytes(), (logical + granule - 1) / granule * granule);
    }

    std::size_t borrow_bytes(std::size_t required) const {
        return end_for(required) - resident;
    }

    bool borrow(std::size_t required) {
        const std::size_t end = end_for(required);
        return end == resident || region.map(resident, end - resident);
    }

    void map_all() {
        if (region && resident < region.bytes() &&
            !region.map(resident, region.bytes() - resident)) {
            throw DeviceMemoryExhausted("Mistral 5 Nano: cannot back the prompt workspace");
        }
    }

    void release() {
        if (region && resident < region.bytes()) {
            region.unmap(resident, region.bytes() - resident);
        }
    }

    std::size_t reclaimable() const { return region ? region.bytes() - resident : 0; }
};

// A fixed-VA buffer backed at rest whose provably idle tail granules can be lent temporarily to a
// wide prompt span and restored at the same VAs on return (preserving CUDA Graph pointers).
struct LoanableBuffer {
    DeviceBuffer owned;
    GrowableRegion region;
    void* p = nullptr;
    std::size_t bytes = 0;      // logical bytes
    std::size_t lent_bytes = 0; // physical tail bytes currently unmapped

    void reset(std::size_t n, bool loanable, int device, const char* what) {
        bytes = n;
        lent_bytes = 0;
        p = nullptr;
        owned = {};
        region = {};
        if (!n) { return; }
        if (loanable) {
            region = GrowableRegion(n, {.device = device});
            if (!region.map(0, region.bytes())) {
                throw DeviceMemoryExhausted(std::string("Mistral 5 Nano: cannot back ") + what);
            }
            p = region.data();
        } else {
            owned = DeviceBuffer(n);
            p = owned.p;
        }
    }

    std::size_t lendable(std::size_t keep_bytes = 0) const noexcept {
        if (!region) { return 0; }
        const std::size_t g = region.granule();
        const std::size_t keep = std::min(region.bytes(), (keep_bytes + g - 1) / g * g);
        const std::size_t mapped = region.bytes() - lent_bytes;
        return mapped > keep ? mapped - keep : 0;
    }

    std::size_t lend(std::size_t want, std::size_t keep_bytes = 0) {
        if (!region || !want) { return 0; }
        const std::size_t g = region.granule();
        const std::size_t avail = lendable(keep_bytes);
        const std::size_t take = std::min(avail, (want + g - 1) / g * g);
        if (!take) { return 0; }
        region.unmap(region.bytes() - lent_bytes - take, take);
        lent_bytes += take;
        return take;
    }

    std::size_t missing() const noexcept {
        return region ? region.unmapped_bytes(0, region.bytes()) : 0;
    }

    bool restore() {
        if (!region || !lent_bytes) { return true; }
        if (!region.map(0, region.bytes())) { return false; }
        lent_bytes = 0;
        return true;
    }
};

struct Sequence {
    std::uint32_t position{};
    std::uint32_t proposed{};
    std::uint32_t image_floor{};
    std::size_t trail_offset{};
    Caches kv;
    DeviceBuffer recurrence, checkpoint, image;
    // Banned words (Options::holds): the state after the first `held_at` tokens, where a hold
    // began; hold_wanted, the position whose state the round that commit() keeps is to leave there.
    DeviceBuffer held;
    std::optional<std::uint32_t> held_at, hold_wanted;
    std::vector<qwen3_5::VisionItem> items;
    std::vector<std::shared_ptr<const qwen3_5::PreparedMediaPayload>> payloads;
    std::size_t next_image = 0;
    bool encoded           = false;
    std::optional<CudaEventTimer> vision_timer;
    double prior_vision_ms = 0;
    bool timed             = false;
};

constexpr std::size_t state_stride =
    kernels::state_values * sizeof(float) + kernels::history * sizeof(B);

} // namespace

struct Executor::Impl {
    const Model& model;
    DeviceContext& device;
    Options options;
    cudaStream_t stream;
    bool tensor_cores;
    bool fp16; // wide calls on FP16 tensor cores (Volta, Turing)
    Memory memory;
    Blas blas;
    // --engram-graft: the donor table, both tokenizers and the adapter weights. Null without
    // the flag, and every grafted path below is skipped when it is null.
    std::unique_ptr<EngramGraft> graft;
    // Beside an automatic cache of host or disk experts the attention caches grow with their
    // sequences, and the expert cache is elastic (ExpertDeliveryOptions::elastic): it gives memory
    // back when a sequence needs more rows and takes it again when one is reset.
    bool growing = false;
    static constexpr std::size_t kKvHeadroom = 0;
    std::uint64_t kv_fixed = 0; // the bytes that do not grow
    std::atomic<std::uint64_t> kv_backed{0};
    std::vector<Sequence> sequences;
    DeviceBuffer products32; // linear_fp32()'s, on a card without tensor cores for BF16
    // The BF16 words of a coded matrix for a wide call's products: the whole matrix, or a band of
    // the head's rows. In a span of several chunks the coded matrices of the layer that runs stay
    // there after its first chunk (`decoded`, their offsets), so each is decoded once a span.
    FixedWorkspace words;
    std::size_t words_active = 0; // logical bytes available to the current call's decoded cache
    std::vector<std::pair<Weight, std::int64_t>> decoded;
    std::int64_t decoded_end = 0;
    bool keeps_decoded       = false;
    // --fast-prefill: a prompt's wide products of the text layers' matrices with BF16 outputs (not
    // the router's FP32 ones) in integer arithmetic on the MMQ kernels, the weights rounded to
    // ggml Q8_0 rows (`rounded`, each matrix once a layer) and the inputs to Q8_1. The products of
    // a band of q8_band rows pass through an FP32 plane.
    DeviceBuffer q8_weights, q8_input, q8_plane, q8_fixup;
    std::vector<std::pair<Weight, std::int64_t>> rounded;
    std::int64_t rounded_end = 0;
    int q8_band              = 0;
    bool integer_layers      = false;
    bool prompting           = false; // the call that runs is a prompt's (forward(), forward_pieces())
    static constexpr std::size_t kPlaneBytes = std::size_t(64) << 20;
    static constexpr std::int64_t rounded_bytes(std::int64_t values) {
        return (values / 32 * 34 + 255) / 256 * 256;
    }
    // A wide call multiplies the head a band of rows at a time, either form, so that a 12-bit head
    // gives the products of the BF16 one.
    static constexpr int kHeadRows = 8192;
    struct BufferView {
        void* p           = nullptr;
        std::size_t bytes = 0;
    };
    DeviceBuffer handle_workspace, workspace_arena, tokens, position, indices;
    LoanableBuffer logits;
    FixedWorkspace streams;
    DeviceBuffer weights, branch, routing;
    DeviceBuffer fused_flags; // a fused narrow call's arrived/done counters (kernels.h)
    bool fused_narrow = true; // NINFER_NO_FUSED_NARROW keeps a stage's two launches
    BufferView scratch, scores, top, router;
    int index_rows = 0;
    std::unique_ptr<CpuExperts> cpu_experts; // outlives `delivery`, whose service calls it
    std::unique_ptr<ExpertDelivery> delivery;
    // Expert parallelism: device r serves experts [ranges[r].first, ranges[r].second) of every MoE
    // layer from a delivery and cache of its own. Rank 0 routes a call, sends its latent inputs and
    // routes to the others (route()), which reply with the product rows of their pairs, and takes
    // those rows beside its own before combine(): every pair's row is the one a single device
    // computes.
    struct Peer {
        cudaStream_t stream = nullptr;
        std::unique_ptr<ExpertDelivery> delivery;
        DeviceBuffer local, intermediate, workspace; // its pairs' IDs, up products, grouping
        DeviceBuffer fused_flags; // its fused narrow call's counters, as rank 0's
    };
    std::vector<std::pair<std::uint32_t, std::uint32_t>> ranges;
    std::vector<Peer> peers; // by rank; rank 0's is unused
    std::unique_ptr<ExpertParallelExchange> exchange;
    DeviceBuffer pack, local; // rank 0's input of a call and its pairs' IDs
    std::size_t slot = 0;     // the exchange's, of the call that runs
    // The first sequence's decode step (index 0) and verifications of two to kGraphTokens tokens,
    // and each of its draft steps.
    static constexpr std::uint32_t kGraphTokens = 4;
    std::vector<DecodeGraphExecutable> graphs, draft_graphs;
    // Reads a narrow call's weights into the L2 cache beside the kernels before those that take
    // them. Null where the device's cache is too small (ops::weight_read_ahead_budget).
    std::unique_ptr<models::WeightReadAhead> ahead;
    bool reads_ahead = false; // the call that runs

    // The side stream of fork_experts().
    struct Side {
        cudaStream_t stream = nullptr;

        ~Side() {
            if (stream) { (void)cudaStreamDestroy(stream); }
        }
    } side;

    struct Mark {
        cudaEvent_t event = nullptr;

        Mark() { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }

        ~Mark() { (void)cudaEventDestroy(event); }
    } forked, joined, rows_copied;
    std::unique_ptr<PinnedHostBuffer> row_stage;
    // Pinned 4-slot int ring for truly async position H2D on device-chained decode steps, plus
    // atomic CUPTI-free inter-step host timing counters (read from /stats without locking).
    std::unique_ptr<PinnedHostBuffer> host_pos_ring;
    std::uint32_t host_pos_cursor = 0;
    std::uint32_t chained_backup_pos = 0;
    std::atomic<std::uint64_t> stat_graph_launch_ns{0};
    std::atomic<std::uint64_t> stat_graph_launch_calls{0};
    std::atomic<std::uint64_t> stat_eager_launch_ns{0};
    std::atomic<std::uint64_t> stat_eager_launch_calls{0};
    std::atomic<std::uint64_t> stat_embed_gather_ns{0};

    // The first scratch rows are dead until after embed. The graph consumes the
    // last group here at the same VA as eager execution. Earlier groups expand
    // directly to their final residual rows, even across a borrowed span.
    int stage_rows(Tokens input) {
        if (!model.rows) return 0;
        const auto batch = std::min<std::size_t>(EmbeddingRows::batch, options.prefill_chunk);
        int first = 0;
        while (!input.empty()) {
            const auto part = input.first(std::min(input.size(), batch));
            CUDA_CHECK(ninfer::wait_for_event(rows_copied.event));
            model.rows->gather(part, static_cast<std::uint16_t*>(row_stage->data()));
            CUDA_CHECK(cudaMemcpyAsync(scratch.p, row_stage->data(), part.size() * hidden * 2,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaEventRecord(rows_copied.event, stream));
            input = input.subspan(part.size());
            if (input.empty()) break;
            kernels::embed(nullptr, scratch.p, static_cast<float*>(streams.p) +
                           std::size_t(first) * 3 * hidden, int(part.size()), stream);
            first += int(part.size());
        }
        return first;
    }

    ExpertDelivery::Call call; // of the MoE layer that runs
    DeviceBuffer draft_ids, draft_probs, draft_state, image_input;
    std::unique_ptr<PinnedHostBuffer> drafted; // the drafts and then their log-probabilities
    DeviceBuffer pixels, vision_scores, vision_prob;
    static constexpr int tile = 64;
    std::unique_ptr<WorkspaceArena> head_space;
    // A prompt step (prompt_step()): one chunk, or a span of up to kSpanChunks of them that run
    // layer by layer: with host or disk experts, so that a layer's missing experts cross the bus
    // once for the span, and with device experts beside 12-bit matrices, decoded once for it
    // (coded_span()). Every chunk computes the bits it would alone.
    static constexpr std::uint32_t kSpanChunks = 8;
    std::uint32_t span_tokens                  = 0;
    bool span_borrow                           = false;
    bool prompt_active                         = false;
    bool span_held                             = false;
    std::uint32_t held_slot                    = 0;
    std::uint32_t held_n                       = 0;
    bool held_words                            = false;
    std::size_t held_logits_keep               = 0;
    bool held_trail_idle                       = false;
    // One verification is live until commit. Its sequences use disjoint ranges, in input
    // order, for all but their last states (which are already in recurrence).
    LoanableBuffer verification_trail;

    // One sequence's rows of a call: all of them, or beside other sequences' a few from `first` on.
    struct Part {
        Sequence* sequence;
        int first, n;
        kernels::Trail trail;
    };

    using Parts = std::span<const Part>;

    std::size_t recurrent_bytes() const {
        return state_stride * model.recurrent + (model.mtp ? hidden * sizeof(B) : 0);
    }

    // The target layers keep their caches in the rows of --kv-dtype (kv_rows.h); the MTP layer,
    // whose keys and values are not rounded, in BF16 rows after them.
    KvForm form(int state) const {
        return model.mtp && state == model.mtp->layer.state ? KvForm::Bf16 : options.kv_form;
    }
    std::size_t row_bytes(int state) const { return row_layout(form(state)).bytes; }
    // The bytes of a position in the caches of the layers before `state`, of all of them by default.
    std::size_t position_bytes(int state = -1) const {
        std::size_t bytes = 0;
        for (int i = 0; i < (state < 0 ? model.attention : state); ++i) { bytes += row_bytes(i); }
        return bytes;
    }
    void* layer_cache(const Sequence& s, int state) const {
        return static_cast<std::byte*>(s.kv.p) + position_bytes(state) * options.max_context;
    }

    B* last_hidden(Sequence& s) const {
        return reinterpret_cast<B*>(static_cast<std::byte*>(s.recurrence.p) +
                                    model.recurrent * state_stride);
    }

    Impl(const Model& m, DeviceContext& context, Options opt)
        : model(m), device(context), options(std::move(opt)), stream(context.entry().stream),
          tensor_cores(device.entry().compute_capability() >= 80),
          fp16(!tensor_cores && kernels::fp16_products()),
          growing(!m.banks.empty() && !options.expert_cache_bytes &&
                  vmm::granularity(context.rank(0).device) != 0),
          sequences(options.sequences) {
        fused_narrow = std::getenv("NINFER_NO_FUSED_NARROW") == nullptr;
        if (options.trail_rows) {
            verification_trail.reset(std::size_t(options.trail_rows) * recurrent_bytes(), growing,
                                     device.rank(0).device, "the verification trail");
            memory.trail_bytes = verification_trail.bytes;
            memory.kv_bytes += memory.trail_bytes;
            kv_fixed += memory.trail_bytes;
        }
        for (auto& s : sequences) {
            s.recurrence = DeviceBuffer(recurrent_bytes());
            s.kv.bytes   = position_bytes() * options.max_context;
            if (growing) {
                s.kv.region = GrowableRegion(s.kv.bytes, {.device = device.rank(0).device});
                s.kv.p      = s.kv.region.data();
            } else {
                s.kv.owned = DeviceBuffer(s.kv.bytes);
                s.kv.p     = s.kv.owned.p;
            }
            s.checkpoint = DeviceBuffer(s.recurrence.bytes);
            if (options.holds) { s.held = DeviceBuffer(s.recurrence.bytes); }
            memory.kv_bytes += s.recurrence.bytes + s.kv.bytes + s.checkpoint.bytes +
                               s.held.bytes;
            kv_fixed += s.recurrence.bytes + s.checkpoint.bytes + s.held.bytes +
                        (growing ? 0 : s.kv.bytes);
        }
        memory.kv_grows = growing;
        kv_backed       = kv_fixed;
        const std::size_t n    = options.prefill_chunk;
        auto reserve           = [&](DeviceBuffer& block, std::size_t bytes) {
            block = DeviceBuffer(bytes);
            memory.workspace_bytes += bytes;
        };
        auto reserve_fixed     = [&](FixedWorkspace& block, std::size_t bytes,
                                 std::size_t baseline, bool lazy) {
            block.reset(bytes, baseline, device.rank(0).device);
            memory.workspace_bytes += lazy ? block.resident : bytes;
        };
        reserve(handle_workspace, 8U << 20);
        check_blas(cublasSetStream(blas.handle, stream));
        check_blas(cublasSetWorkspace(blas.handle, handle_workspace.p, handle_workspace.bytes));
        if (!options.engram_graft.empty()) {
            graft = std::make_unique<EngramGraft>(options.engram_graft, model, options.sequences,
                                                  blas.handle);
            std::fprintf(stderr,
                         "Mistral 5: Engram graft, %.1f MiB VRAM, %.1f MiB host, %d slot(s)\n",
                         double(graft->device_bytes()) / 1048576.0,
                         double(graft->host_bytes()) / 1048576.0, graft->meta().n_slots);
        }
        if (!tensor_cores) { reserve(products32, kernels::product_space * sizeof(float)); }
        if (options.fast_prefill && integer_dense()) {
            std::int64_t most = 0;
            for (const Layer& l : model.layers) {
                std::int64_t sum = 0;
                for (const Matrix* w : {&l.q, &l.k, &l.v, &l.out, &l.decay, &l.beta, &l.gate,
                                        &l.idx_q, &l.idx_k, &l.idx_w, &l.up, &l.down, &l.compress,
                                        &l.expand}) {
                    sum += *w ? rounded_bytes(w->values) : 0;
                }
                most = std::max(most, sum);
            }
            constexpr int widest = std::max({hidden, 4096, 12288, width, latent});
            q8_band = std::max(128, int(kPlaneBytes / (n * sizeof(float))) / 128 * 128);
            reserve(q8_weights, std::size_t(most));
            reserve(q8_input, ops::gguf::matrix_activation_bytes(widest, int(n)));
            reserve(q8_plane, std::size_t(q8_band) * n * sizeof(float));
            reserve(q8_fixup, ops::gguf::matrix_fixup_capacity_bytes());
        }
        reserve(branch, recurrent_bytes());
        logits.reset(std::size_t(kMaxLogitRows) * vocab * sizeof(B), growing,
                     device.rank(0).device, "logits");
        memory.workspace_bytes += logits.bytes;
        reserve(position, std::max(kSpanChunks, prompt_span_max_chunks_cap) * sizeof(int));
        reserve(indices, n * selected * sizeof(int));
        reserve(weights, n * selected * sizeof(float));
        // Alias strictly non-overlapping per-phase buffers inside one fixed-VA arena so CUDA
        // Graph addresses stay fixed and reclaimed VRAM becomes decode expert cache slots:
        //   - common prefix [0, tmp_off): x, y, routed, down
        //   - MoE wide phase: tmp = intermediate + products [tmp_off, moe_end)
        //   - GDP mixer phase: d.{q..out} + span/TC-WY workspace [tmp_off, gdp_end)
        //   - Attention mixer phase: a.{q..out} + results, then scores + top [tmp_off, attn_end)
        //   - Route phase: router [tmp_off, tmp_off + router_bytes)
        //     (for narrow forked calls n <= projection_tokens, router and fork_experts' tail
        //      slice stay strictly disjoint from mixer's a.* and scores/top).
        const auto align256 = [](std::size_t bytes) {
            return (bytes + 255) & ~std::size_t(255);
        };
        const std::size_t common_prefix = align256(n * (3 * hidden + latent) * sizeof(B));
        const std::size_t moe_tmp_bytes = align256(n * selected * (width + latent) * sizeof(B));
        const std::size_t gdp_tmp_bytes =
            align256(n * (3072 + 9216 + 4608 + 80 + 32 + 1536 + 1536) * sizeof(B)) +
            align256(kernels::span_workspace_bytes(int(n)));
        const std::size_t attn_tmp_bytes =
            align256(n * (4096 + 256 + 256 + 128 + 16 + 512 + 4096) * sizeof(B)) +
            align256(std::min<std::size_t>(n, kernels::piece_tokens) * kernels::attention_parts *
                         sizeof(float) +
                     256);
        const std::size_t router_bytes = align256(n * experts * sizeof(float));
        const std::size_t narrow_n     = std::min<std::size_t>(n, kernels::projection_tokens);
        const std::size_t narrow_router_bytes = align256(narrow_n * experts * sizeof(float));
        const std::size_t narrow_fork_bytes =
            align256(narrow_n * (selected * (width + latent) + 2 * latent) * sizeof(B));
        std::size_t scores_bytes = 0, top_bytes = 0;
        if (options.max_context > index_top) {
            index_rows = kernels::index_rows(options.max_context, n);
            scores_bytes =
                align256(index_rows * std::size_t(kernels::index_stride(options.max_context)) *
                         sizeof(unsigned));
            top_bytes = align256(n * index_top * sizeof(int));
        }
        const std::size_t router_off = common_prefix;
        const std::size_t scores_off =
            common_prefix + align256(std::max(attn_tmp_bytes, narrow_router_bytes));
        const std::size_t top_off   = scores_off + scores_bytes;
        const std::size_t top_end   = top_off + top_bytes;
        const std::size_t arena_len = std::max({common_prefix + moe_tmp_bytes,
                                                common_prefix + gdp_tmp_bytes, top_end,
                                                std::max(top_end, router_off + router_bytes) +
                                                    narrow_fork_bytes});
        reserve(workspace_arena, arena_len);
        auto* arena_base = static_cast<std::byte*>(workspace_arena.p);
        scratch          = {arena_base, arena_len};
        router           = {arena_base + router_off, router_bytes};
        if (scores_bytes) {
            scores = {arena_base + scores_off, scores_bytes};
            top    = {arena_base + top_off, top_bytes};
        }
        reserve(routing, kernels::expert_workspace_bytes(int(n)));
        reserve(fused_flags, 2 * kernels::fused_max_pairs * sizeof(int));
        fused_flags.fill();
        host_pos_ring = std::make_unique<PinnedHostBuffer>(4 * sizeof(int));
        if (m.vision) {
            const std::size_t cells = options.image_cells;
            // Patches, residual and projected activations share storage over disjoint lifetimes.
            reserve(pixels, 4 * cells * 8 * 2048 * sizeof(B));
            if (tensor_cores) {
                reserve(vision_scores, 4 * cells * 16 * tile * sizeof(float));
                reserve(vision_prob, 4 * cells * 16 * tile * sizeof(B));
            }
            if (m.mtp) { reserve(image_input, n * hidden * sizeof(B)); }
            for (auto& seq : sequences) {
                reserve(seq.image, cells * hidden * sizeof(B));
                seq.vision_timer.emplace(device, stream);
            }
        }
        if (m.mtp) {
            draft_ids   = DeviceBuffer((1 + options.mtp_tokens) * sizeof(int));
            draft_probs = DeviceBuffer(options.mtp_tokens * sizeof(float));
            draft_state = DeviceBuffer(hidden * sizeof(B));
            auto bytes  = ops::argmax_logprobs_workspace_bytes(vocab, 1);
            if (const auto& head = m.mtp->head) {
                bytes = std::max(
                    bytes, ops::linear_workspace_capacity_bytes(head->qtype, vocab, hidden,
                                                                ops::LinearPolicy::AllowA8, 1, 1));
            }
            head_space = std::make_unique<WorkspaceArena>(bytes);
            drafted    = std::make_unique<PinnedHostBuffer>(options.mtp_tokens * 2 * sizeof(float));
            memory.drafter_bytes = draft_ids.bytes + draft_probs.bytes + draft_state.bytes + bytes;
        }
        if (tensor_cores) { ahead = std::make_unique<models::WeightReadAhead>(); }
        if (ahead && !ahead->active()) { ahead.reset(); }
        if (n >= 64) { // fork_experts() needs room in `scratch`; route() stays on the main stream
            CUDA_CHECK(cudaStreamCreateWithFlags(&side.stream, cudaStreamNonBlocking));
        }
        if (options.expert_parallel) { plan_ranges(); }
        const std::uint64_t slot = growing ? expert_slot() : 0;
        const std::uint64_t planned_reclaim = prompt_span_reclaim(
            model, options.prefill_chunk, options.max_context, slot, device.rank(0).device);
        span_borrow = growing && planned_reclaim != 0;
        std::uint32_t target_span_chunks = prompt_span_wide_chunks;
        if (const char* env = std::getenv("NINFER_MAX_SPAN_CHUNKS")) {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(env, &end, 10);
            if (end != env && parsed >= prompt_span_chunks && parsed <= prompt_span_max_chunks_cap) {
                target_span_chunks = static_cast<std::uint32_t>(parsed);
            }
        }
        span_tokens = span_borrow
                          ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                                options.max_context,
                                std::uint64_t(target_span_chunks) * std::uint64_t(options.prefill_chunk)))
                          : plan_span();
        if (m.coded) {
            const std::int64_t band =
                m.head.encoded() ? std::int64_t(kHeadRows) * hidden : 0;
            const std::int64_t span = span_tokens > n ? layer_values() : 0;
            const std::size_t baseline =
                std::size_t(std::max(m.coded_values, band)) * sizeof(B);
            const std::size_t full =
                std::size_t(std::max({m.coded_values, band, span})) * sizeof(B);
            reserve_fixed(words, full, baseline, span_borrow);
        }
        if (m.rows)
            row_stage = std::make_unique<PinnedHostBuffer>(EmbeddingRows::batch * hidden * 2);
        reserve(tokens, span_tokens * sizeof(int));
        reserve_fixed(streams, span_tokens * span_row,
                      std::size_t(std::min(span_tokens, options.prefill_chunk)) * span_row,
                      span_borrow);
        const std::uint64_t baseline_span_tokens = std::min<std::uint64_t>(
            options.max_context, std::uint64_t(prompt_span_chunks) * std::uint64_t(options.prefill_chunk));
        const std::uint64_t baseline_reclaim =
            streams.borrow_bytes(baseline_span_tokens * span_row) + words.reclaimable();
        if (span_borrow && baseline_reclaim != planned_reclaim) {
            throw std::logic_error("Mistral 5 Nano: prompt-span reclaim differs from its pinning plan");
        }
        if (span_borrow) {
            words_active = words.baseline;
            std::fprintf(stderr,
                         "Mistral 5: prompt-span fixed-VA borrow up to %u tokens (%u chunks; "
                         "VA tail %.0f MiB: streams %.0f MiB, words %.0f MiB; baseline reclaim %.0f MiB)\n",
                         span_tokens,
                         (span_tokens + options.prefill_chunk - 1u) / options.prefill_chunk,
                         double(streams.reclaimable() + words.reclaimable()) / 1048576.0,
                         double(streams.reclaimable()) / 1048576.0,
                         double(words.reclaimable()) / 1048576.0,
                         double(baseline_reclaim) / 1048576.0);
        } else {
            streams.map_all();
            words.map_all();
            words_active = words.bytes;
        }
        if (!ranges.empty()) {
            reserve(pack, input_bytes(int(n)));
            reserve(local, n * selected * sizeof(int));
            exchange = std::make_unique<ExpertParallelExchange>(device, input_bytes(int(n)),
                                                                n * selected * latent * sizeof(B));
            peers.resize(device.size());
            for (std::size_t r = 1; r < peers.size(); ++r) {
                RankBinding bind(device, r);
                Peer& peer = peers[r];
                CUDA_CHECK(cudaStreamCreateWithFlags(&peer.stream, cudaStreamNonBlocking));
                peer.local        = DeviceBuffer(n * selected * sizeof(int));
                peer.intermediate = DeviceBuffer(n * selected * width * sizeof(B));
                peer.workspace    = DeviceBuffer(kernels::expert_workspace_bytes(int(n)));
                peer.fused_flags  = DeviceBuffer(2 * kernels::fused_max_pairs * sizeof(int));
                peer.fused_flags.fill();
            }
        }
        if (growing) {
            // The rows that grow later need their memory too: the elastic cache gives it back, but
            // what else the device holds must leave room for all of them.
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            const std::uint64_t keep = ExpertDeliveryOptions{}.keep_free_bytes + kKvHeadroom;
            if (unbacked() + keep > free) {
                throw DeviceMemoryExhausted(
                    "Mistral 5 Nano: " + std::to_string(unbacked() >> 20) +
                    " MiB of attention caches and " + std::to_string(keep >> 20) +
                    " MiB kept free need more than the " + std::to_string(free >> 20) +
                    " MiB free beside the workspace; lower --max-concurrency or --max-context");
            }
        }
        if (!m.banks.empty()) {
            const std::uint32_t held = ranges.empty() ? experts : ranges[0].second;
            std::vector<ExpertDeliveryLayer> sources = delivery_sources(0, held);
            ExpertDeliveryOptions transport;
            transport.pair_capacity = options.prefill_chunk * selected;
            transport.top_k         = selected;
            transport.trace         = options.trace;
            // Nano's cache halves its counts every four decode passes where the other families keep
            // 95% of them, so a reply's routes displace a long prompt's sooner (upstream PR #1020).
            transport.tier.decay    = 0.5F;
            transport.tier.cost_aware = true;
            transport.cache_bytes   = options.expert_cache_bytes;
            transport.lock_primed   = options.expert_lock;
            if (options.expert_fxs && model.fxs_host && ranges.empty()) {
                transport.fxs           = true;
                transport.fxs_pal1_vram = model.expert_pal1;
                transport.fxs_host      = model.fxs_host.get();
                transport.lock_primed   = false;
            }
            // A growing cache's next positions come from the headroom before the expert cache has
            // to give memory back.
            if (growing) { transport.keep_free_bytes += kKvHeadroom; }
            transport.residents =
                expert_residents(m.storage_stats().device_bytes(0), kv_fixed, memory.workspace_bytes);
            transport.elastic       = growing;
            transport.rans_vram_bytes = options.rans_vram_bytes;
            transport.disk          = options.disk;
            transport.device_waits  = options.cuda_graphs;
            transport.staging_bytes = 32ULL << 20;
            const float dma_share   = options.expert_dma_share.value_or(0.F);
            if (!(dma_share >= 0 && dma_share <= 1) || options.expert_cpu_threads > 256) {
                throw std::invalid_argument(
                    "Mistral 5 Nano: the DMA share must be 0..1 and CPU threads 0..256");
            }
            // Under expert parallelism every device copies its misses.
            if (dma_share < 1 && ranges.empty()) {
                constexpr int most          = (kernels::grouped_pairs - 1) / selected;
                cpu_experts                 = std::make_unique<CpuExperts>();
                transport.cpu.products      = cpu_experts.get();
                transport.cpu.input_bytes   = CpuExperts::input_bytes(most);
                transport.cpu.product_bytes = CpuExperts::product_bytes(most);
                transport.cpu.share         = 1.0 - double(dma_share);
                transport.cpu.balance       = !options.expert_dma_share;
                transport.cpu.threads       = options.expert_cpu_threads;
            }
            delivery = std::make_unique<ExpertDelivery>(device.entry(), m.files, std::move(sources),
                                                        transport);
            for (std::size_t r = 1; r < peers.size(); ++r) {
                RankBinding bind(device, r);
                ExpertDeliveryOptions peer = transport;
                peer.cpu                   = {};
                peer.elastic               = false; // the caches live on the first device
                peer.residents             = expert_residents(m.storage_stats().device_bytes(r));
                // The delivery serves the calls on the rank's own stream.
                RankContext rank   = device.rank(r);
                rank.stream        = peers[r].stream;
                peers[r].delivery  = std::make_unique<ExpertDelivery>(
                    rank, m.files, delivery_sources(ranges[r].first, ranges[r].second), peer);
            }
        }
    }

    ~Impl() {
        try { release_held_span(); } catch (...) {}
        if (growing) { (void)ninfer::wait_for_stream(stream); }
        for (std::size_t r = 1; r < peers.size(); ++r) {
            Peer& peer = peers[r];
            if (!peer.stream) { continue; }
            RankBinding bind(device, r);
            (void)ninfer::wait_for_stream(peer.stream);
            peer.delivery.reset();
            peer.local        = {};
            peer.intermediate = {};
            peer.workspace    = {};
            (void)cudaStreamDestroy(peer.stream);
        }
        exchange.reset();
    }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    // The banks' experts [first, last) of every layer: one device's delivery sources.
    std::vector<ExpertDeliveryLayer> delivery_sources(std::uint32_t first,
                                                      std::uint32_t last) const {
        std::vector<ExpertDeliveryLayer> sources;
        for (const auto& bank : model.banks) {
            ExpertDeliveryLayer layer;
            layer.aliases = bank.delivery.aliases;
            layer.experts.assign(bank.delivery.experts.begin() + first,
                                 bank.delivery.experts.begin() + last);
            // One executor owns the pin layout for this model's lifetime.
            if (options.sequences == 1 && options.expert_lock && ranges.empty())
                for (auto& expert : layer.experts)
                    for (auto& blob : expert)
                        if (!blob.stored_bytes && !blob.pal2_bytes)
                            blob.movable_pin = const_cast<void*>(blob.pinned);
            sources.push_back(std::move(layer));
        }
        return sources;
    }

    // ---- Growing caches -----------------------------------------------------------------------

    // Layer i's rows of positions [0, positions) in a sequence's caches.
    std::pair<std::size_t, std::size_t> layer_rows(int i, std::uint32_t positions) const {
        return {position_bytes(i) * options.max_context, std::size_t(positions) * row_bytes(i)};
    }

    // Device bytes the growing caches may still take.
    std::size_t unbacked() const {
        std::size_t bytes = 0;
        for (const Sequence& s : sequences) {
            if (s.kv.region) { bytes += s.kv.region.bytes() - s.kv.region.mapped_bytes(); }
        }
        return bytes;
    }

    void count_backed() {
        std::uint64_t bytes = kv_fixed;
        for (const Sequence& s : sequences) { bytes += s.kv.region.mapped_bytes(); }
        kv_backed.store(bytes, std::memory_order_relaxed);
    }

    // Before a call that writes or reads positions of `s` below `end`: every layer's rows are
    // backed up to the 256-position tile that holds `end`, the expert cache giving memory back when
    // the device keeps less than its headroom beside them. Outside capture.
    void back(Sequence& s, std::uint32_t end) {
        if (!growing) { return; }
        const auto positions =
            std::min<std::uint32_t>(options.max_context, (end + 255) / 256 * 256);
        if (positions <= s.kv.backed) { return; }
        std::size_t need = 0;
        for (int i = 0; i < model.attention; ++i) {
            const auto [at, bytes] = layer_rows(i, positions);
            need += s.kv.region.unmapped_bytes(at, bytes);
        }
        const auto apply = [&] {
            for (int i = 0; i < model.attention; ++i) {
                const auto [at, bytes] = layer_rows(i, positions);
                if (!s.kv.region.map(at, bytes, stream)) { return false; }
            }
            return true;
        };
        if (need) {
            const std::uint64_t keep = ExpertDeliveryOptions{}.keep_free_bytes;
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            if (free < need + keep) {
                if (span_held) {
                    const auto memory = delivery->memory();
                    const std::uint64_t shrinkable =
                        memory.cache_bytes > memory.locked_bytes
                            ? memory.cache_bytes - memory.locked_bytes
                            : 0;
                    if (need + keep - free > shrinkable) {
                        release_held_span();
                        CUDA_CHECK(cudaMemGetInfo(&free, &total));
                    }
                }
                if (free < need + keep) { delivery->shrink_cache(need + keep - free); }
            }
            while (!apply()) {
                if (span_held) {
                    release_held_span();
                    continue;
                }
                if (delivery->shrink_cache(std::max(need, std::size_t(64) << 20)) == 0) {
                    count_backed();
                    throw DeviceMemoryExhausted(
                        "Mistral 5 Nano: no device memory left to grow the attention caches to " +
                        std::to_string(positions) + " positions");
                }
            }
        }
        s.kv.backed = positions;
        count_backed();
    }

    // A reset sequence's rows go back to the device, and the expert cache takes what is free beyond
    // its headroom.
    void release(Sequence& s) {
        if (!growing || !s.kv.backed) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        s.kv.region.unmap(0, s.kv.bytes);
        s.kv.backed = 0;
        count_backed();
        delivery->grow_cache();
    }

    // The largest span of `n` tokens (n itself, or a whole number of chunks below it) whose
    // fixed-VA borrow fits beside the locked experts now, and whether the decoded-words tail
    // fits with it; one chunk when no wider span fits. A refused full span still runs in the
    // widest spans that fit, so a layer's bank fills once a span instead of once a chunk; a
    // span without the words tail only re-decodes its coded matrices per chunk.
    std::size_t logits_keep_bytes(std::uint32_t rows, std::uint32_t first) const noexcept {
        return (std::size_t(first) + rows) * vocab * sizeof(B);
    }

    bool trail_idle_for_span(bool verifies) const noexcept {
        return !verifies &&
               std::none_of(sequences.begin(), sequences.end(),
                            [](const Sequence& s) { return s.proposed > 1; });
    }

    std::pair<std::uint32_t, bool> span_that_fits(std::uint32_t n, std::uint32_t rows,
                                                  std::uint32_t first, bool verifies) {
        const std::uint32_t chunk = options.prefill_chunk;
        if (!span_borrow || n <= chunk) { return {n, true}; }
        const auto memory            = delivery->memory();
        const std::uint64_t keep     = ExpertDeliveryOptions{}.keep_free_bytes + kKvHeadroom;
        const std::uint64_t loanable =
            (trail_idle_for_span(verifies) ? verification_trail.lendable() : 0) +
            logits.lendable(logits_keep_bytes(rows, first));
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const auto fits = [&](std::uint32_t tokens, bool with_words) {
            const std::uint64_t borrow =
                streams.borrow_bytes(std::size_t(tokens) * span_row) +
                (with_words ? words.borrow_bytes(words.bytes) : 0);
            return prompt_span_borrow_fits(borrow, memory.cache_bytes, memory.locked_bytes, free,
                                           keep, loanable);
        };
        if (fits(n, true)) { return {n, true}; }
        if (fits(n, false)) { return {n, false}; }
        for (std::uint32_t tokens = (n - 1) / chunk * chunk; tokens >= 2 * chunk;
             tokens -= chunk) {
            if (fits(tokens, true)) { return {tokens, true}; }
            if (fits(tokens, false)) { return {tokens, false}; }
        }
        return {chunk, false};
    }

    // Map a wide span's fixed-VA tails after its KV rows are backed. The borrow must fit beside
    // the locked profile experts (prompt_span_borrow_fits: backed KV already shrank the cache in
    // back(), so only the borrow itself is charged); when shrinkable cache and free headroom alone
    // fall short, provably idle fixed-VA tails (verification_trail when no sequence has an
    // uncommitted verification round, and logits past first + rows) are lent for the span and
    // restored in give_back_span() on both success and failure.
    bool borrow_span(std::uint32_t slot, std::uint32_t n, bool with_words, std::uint32_t rows,
                     std::uint32_t first, bool verifies) {
        if (!span_borrow) { return true; }
        const std::size_t stream_bytes = streams.borrow_bytes(std::size_t(n) * span_row);
        const std::size_t word_bytes   = with_words ? words.borrow_bytes(words.bytes) : 0;
        const std::uint64_t borrow     = stream_bytes + word_bytes;
        const auto memory              = delivery->memory();
        const std::uint64_t keep       = ExpertDeliveryOptions{}.keep_free_bytes + kKvHeadroom;
        const bool trail_idle          = trail_idle_for_span(verifies);
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        std::size_t keep_logits = logits_keep_bytes(rows, first);
        if (prompt_active && !verifies && rows == 0 && logits.region) {
            const std::size_t keep_one = logits_keep_bytes(1, 0);
            const std::uint64_t loan_one =
                (trail_idle ? verification_trail.lendable() : 0) + logits.lendable(keep_one);
            if (prompt_span_borrow_fits(borrow, memory.cache_bytes, memory.locked_bytes, free, keep,
                                        loan_one)) {
                keep_logits = keep_one;
            }
        }
        const std::uint64_t loanable =
            (trail_idle ? verification_trail.lendable() : 0) + logits.lendable(keep_logits);
        if (!prompt_span_borrow_fits(borrow, memory.cache_bytes, memory.locked_bytes, free, keep,
                                     loanable)) {
            words_active = words.baseline;
            std::fprintf(stderr,
                         "Mistral 5: prompt-span borrow refused at %u tokens (borrow %llu > "
                         "cache %llu - locked %llu + free %llu - keep %llu + loan %llu); "
                         "using smaller spans\n",
                         n, static_cast<unsigned long long>(borrow),
                         static_cast<unsigned long long>(memory.cache_bytes),
                         static_cast<unsigned long long>(memory.locked_bytes),
                         static_cast<unsigned long long>(free),
                         static_cast<unsigned long long>(keep),
                         static_cast<unsigned long long>(loanable));
            return false;
        }
        const std::uint64_t loan_want =
            prompt_span_loan_needed(borrow, memory.cache_bytes, memory.locked_bytes, free, keep);
        bool synced_for_loan = false;
        std::uint64_t total_lent = 0;
        const auto lend_up_to = [&](std::uint64_t want) {
            if (!want || total_lent >= borrow) { return; }
            want = std::min<std::uint64_t>(want, borrow - total_lent);
            if (!synced_for_loan) {
                CUDA_CHECK(ninfer::wait_for_stream(stream));
                synced_for_loan = true;
            }
            std::uint64_t lent = 0;
            if (trail_idle) { lent += verification_trail.lend(want); }
            if (lent < want) { lent += logits.lend(want - lent, keep_logits); }
            total_lent += lent;
        };
        try {
            if (loan_want) {
                lend_up_to(loan_want);
                CUDA_CHECK(cudaMemGetInfo(&free, &total));
            }
            const std::uint64_t need = borrow + keep;
            const std::uint64_t shrinkable =
                memory.cache_bytes > memory.locked_bytes ? memory.cache_bytes - memory.locked_bytes
                                                         : 0;
            std::uint64_t shrunk = 0;
            while (free < need && shrunk < shrinkable) {
                const std::uint64_t want =
                    std::min<std::uint64_t>(need - free, shrinkable - shrunk);
                const auto freed = delivery->shrink_cache(want);
                if (!freed) { break; }
                shrunk += freed;
                CUDA_CHECK(cudaMemGetInfo(&free, &total));
            }
            if (free < need) {
                lend_up_to(need - free);
                CUDA_CHECK(cudaMemGetInfo(&free, &total));
            }
            if (free < need || !streams.borrow(std::size_t(n) * span_row) ||
                (with_words && !words.borrow(words.bytes))) {
                give_back_span();
                (void)cudaGetLastError();
                std::fprintf(
                    stderr, "Mistral 5: prompt-span borrow could not map %u tokens; using chunks\n",
                    n);
                return false;
            }
        } catch (...) {
            try { give_back_span(); } catch (...) {}
            throw;
        }
        words_active     = with_words ? words.bytes : words.baseline;
        span_held        = true;
        held_slot        = slot;
        held_n           = n;
        held_words       = with_words;
        held_logits_keep = keep_logits;
        held_trail_idle  = trail_idle;
        return true;
    }

    void release_held_span() {
        if (span_held) { give_back_span(); }
    }

    void give_back_span() {
        span_held        = false;
        held_slot        = 0;
        held_n           = 0;
        held_words       = false;
        held_logits_keep = 0;
        held_trail_idle  = false;
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        streams.release();
        words.release();
        words_active = words.baseline;
        const auto restore_buffer = [&](LoanableBuffer& buf, const char* what) {
            while (!buf.restore()) {
                const std::size_t missing = buf.missing();
                if (!delivery || !delivery->shrink_cache(missing)) {
                    throw DeviceMemoryExhausted(
                        std::string("Mistral 5 Nano: cannot restore ") + what);
                }
            }
        };
        restore_buffer(logits, "logits");
        restore_buffer(verification_trail, "the verification trail");
        delivery->grow_cache();
    }

    // An expert's bytes in a device slot.
    std::uint64_t expert_slot() const {
        std::uint64_t slot = 0;
        for (const auto& blob : model.banks.front().delivery.experts.front()) {
            slot += (blob.bytes + blob.zero_tail + 255) / 256 * 256;
        }
        return slot;
    }

    // A call's input to the other devices: its latent rows, then its routes.
    static std::size_t input_bytes(int n) {
        return std::size_t(n) * (latent * sizeof(B) + selected * sizeof(int));
    }

    // Each device's experts: in proportion to --tensor-split, or so that every device's misses
    // take the same time, its cache holding what its room beside its own buffers allows and its
    // bus copying the rest (delivery_shares).
    void plan_ranges() {
        if (model.banks.empty() || device.size() < 2) {
            throw std::invalid_argument("Mistral 5 Nano divides host or disk experts over two or "
                                        "more devices");
        }
        std::vector<double> weights = options.expert_split;
        if (weights.empty()) {
            const std::size_t n = options.prefill_chunk;
            const std::uint64_t peer =
                n * selected * (width + latent) * sizeof(B) + input_bytes(int(n)) +
                kernels::expert_workspace_bytes(int(n)) + ExpertDeliveryOptions{}.keep_free_bytes;
            const auto free = rank_free_bytes(device);
            std::vector<double> room(device.size());
            for (std::size_t r = 0; r < device.size(); ++r) {
                // Rank 0 keeps an eighth of its memory for the prompt's spans and workspace.
                const std::uint64_t keep = r ? peer : peer + free[0] / 8;
                room[r] = options.expert_cache_bytes ? double(*options.expert_cache_bytes)
                          : free[r] > keep           ? double(free[r] - keep)
                                                     : 0.0;
            }
            const double all = double(expert_slot()) * experts * double(model.banks.size());
            weights = delivery_shares(room, rank_host_copy_bandwidth(device), all,
                                      rank_copy_bandwidth(device));
        }
        if (weights.size() != device.size()) {
            throw std::invalid_argument("--tensor-split needs a weight for every device");
        }
        const auto ends = split_experts(experts, weights);
        for (std::size_t r = 0; r + 1 < ends.size(); ++r) {
            ranges.emplace_back(std::uint32_t(ends[r]), std::uint32_t(ends[r + 1]));
        }
        if (ranges[0].second == 0) {
            throw std::invalid_argument(
                "Mistral 5 Nano: the first device of --tensor-split needs a share of the experts");
        }
    }

    struct Rows {
        const Matrix& weights;
        int rows, cols = hidden;
    };

    void read_ahead(std::initializer_list<Rows> matrices) {
        if (!reads_ahead) { return; }
        models::WeightSpans spans;
        for (const Rows& m : matrices) {
            spans.add(m.weights.data, kernels::matrix_bytes(m.weights, m.rows, m.cols));
            if (m.weights.is_mxfp8()) {
                spans.add(m.weights.scales, std::int64_t(m.rows) * m.cols / 32);
            }
        }
        ahead->launch(spans, stream);
    }

    static constexpr std::size_t span_row = 3 * hidden * sizeof(float); // a token's residual

    // The most chunks (kSpanChunks, 4 or 2, within the context) whose residual rows fit beside two
    // whole-layer banks: beside an automatic expert cache in an eighth of its memory, which the
    // span's other chunks must save in copies, beside a fixed one in half the memory left.
    std::uint32_t plan_span() const {
        const std::uint32_t chunk = options.prefill_chunk;
        if (chunk < 64) { return chunk; }
        if (model.banks.empty()) { return coded_span(); }
        const std::uint64_t held = ranges.empty() ? experts : ranges[0].second;
        const std::uint64_t bank = expert_slot() * held, all = bank * model.banks.size();
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t fixed = ExpertDeliveryOptions{}.keep_free_bytes + chunk * span_row +
                                    2 * bank + options.expert_cache_bytes.value_or(0);
        if (free <= fixed) { return chunk; }
        const std::uint64_t room = free - fixed, cache = options.expert_cache_bytes.value_or(room);
        if (cache >= all) { return chunk; }
        // Five 2048-row chunks let prompts just past 16K cross the banks twice.
        // The extra residuals cost 72 MiB, versus 288 MiB for eight chunks.
        for (const std::uint32_t chunks : {5U, 4U, 2U}) {
            const std::uint32_t tokens = std::min(options.max_context, chunks * chunk);
            if (tokens <= chunk) { continue; }
            const std::uint64_t extra  = std::uint64_t(tokens - chunk) * span_row;
            const std::uint64_t others = (tokens + chunk - 1) / chunk - 1;
            if (options.expert_cache_bytes ? 2 * extra <= room
                                           : 8 * extra <= room && others * (all - cache) > extra) {
                return tokens;
            }
        }
        return chunk;
    }

    // The most values of one layer's coded matrices.
    std::int64_t layer_values() const { return decoded_layer_values(model); }

    // With device experts, coded matrices take spans of up to kSpanChunks chunks layer by layer,
    // so that a long prompt decodes each matrix once a span and not once a chunk; the span's
    // residual rows and a layer's words take at most half the free memory.
    std::uint32_t coded_span() const {
        const std::uint32_t chunk = options.prefill_chunk;
        if (!model.coded) { return chunk; }
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t words = std::uint64_t(layer_values()) * sizeof(B);
        for (std::uint32_t chunks = kSpanChunks; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(options.max_context, chunks * chunk);
            if (tokens <= chunk) { continue; }
            const std::uint64_t extra = std::uint64_t(tokens - chunk) * span_row + words;
            if (2 * (extra + ExpertDeliveryOptions{}.keep_free_bytes) <= free) { return tokens; }
        }
        return chunk;
    }

    // The BF16 words of coded rows first .. first + rows - 1 of `w` for a wide call.
    const B* words_of(const Matrix& w, int first, int rows, int cols) {
        auto* base = static_cast<B*>(words.p);
        if (!keeps_decoded) {
            kernels::decode(w, first, rows, cols, base, stream);
            return base;
        }
        for (const auto& [data, at] : decoded) {
            if (data == w.data) { return base + at; }
        }
        const std::int64_t values = std::int64_t(rows) * cols;
        if ((decoded_end + values) * std::int64_t(sizeof(B)) > std::int64_t(words_active)) {
            decoded.clear();
            decoded_end = 0;
        }
        kernels::decode(w, first, rows, cols, base + decoded_end, stream);
        decoded.emplace_back(w.data, decoded_end);
        decoded_end += values;
        return base + decoded.back().second;
    }

    // Whether the device runs --fast-prefill's dense products: not Volta, whose FP16 tensor cores
    // outrun its integer dot products.
    static bool integer_dense() {
        return !ops::current_device_volta() &&
               ops::gguf::has_matrix_kernel(ops::gguf::GgmlType::Q8_0);
    }

    // The Q8_0 rows of matrix `w`, rounded at its first wide call of the layer.
    const void* rounded_of(const Matrix& w, int rows, int cols) {
        auto* base = static_cast<std::byte*>(q8_weights.p);
        for (const auto& [data, at] : rounded) {
            if (data == w.data) { return base + at; }
        }
        const std::int64_t values = std::int64_t(rows) * cols, bytes = rounded_bytes(values);
        if (rounded_end + bytes > std::int64_t(q8_weights.bytes)) {
            rounded.clear();
            rounded_end = 0;
        }
        const B* words = w.encoded() ? words_of(w, 0, rows, cols) : static_cast<const B*>(w.data);
        kernels::round_q8_0(words, values, base + rounded_end, stream);
        rounded.emplace_back(w.data, rounded_end);
        rounded_end += bytes;
        return base + rounded.back().second;
    }

    // --fast-prefill's product of a text layer's matrix: Q8_0 weights and Q8_1 inputs, chunk by
    // chunk of tokens and band by band of rows.
    void integer_linear(const Matrix& w, const B* x, B* out, int rows, int cols, int n) {
        using ops::gguf::GgmlType;
        const auto* weights          = static_cast<const std::byte*>(rounded_of(w, rows, cols));
        const std::int64_t row_bytes = cols / 32 * 34;
        const int columns            = int(options.prefill_chunk);
        for (int first = 0; first < n; first += columns) {
            const int m = std::min(columns, n - first);
            ops::gguf::quantize_matrix_activation(GgmlType::Q8_0, x + std::int64_t(first) * cols,
                                                  cols, m, nullptr, q8_input.p, stream);
            for (int row = 0; row < rows; row += q8_band) {
                ops::gguf::matrix_product_bf16(
                    GgmlType::Q8_0, weights + row * row_bytes, row_bytes,
                    std::min(q8_band, rows - row), cols, q8_input.p, m,
                    out + std::int64_t(first) * rows + row, rows,
                    static_cast<float*>(q8_plane.p), q8_fixup.p, stream);
            }
        }
    }

    void linear(const Matrix& w, const B* x, void* out, int rows, int cols, int n,
                bool fp32 = false) {
        if (n <= kernels::projection_tokens && cols % 256 == 0) {
            const kernels::Projection one{w, out, rows, fp32};
            kernels::project(&one, 1, x, cols, n, stream);
            return;
        }
        if (integer_layers && !fp32 && rows % 128 == 0 && cols % 512 == 0) {
            integer_linear(w, x, static_cast<B*>(out), rows, cols, n);
            return;
        }
        const int band = &w == &model.head ? kHeadRows : rows;
        for (int first = 0; first < rows; first += band) {
            const int count = std::min(band, rows - first);
            Weight weights  = static_cast<const B*>(w.data) + std::int64_t(first) * cols;
            if (w.encoded()) { weights = words_of(w, first, count, cols); }
            wide_linear(weights, x,
                        static_cast<std::byte*>(out) + first * (fp32 ? sizeof(float) : sizeof(B)),
                        rows, count, cols, n, fp32);
        }
    }

    // Token t's `rows` products start at value t * stride of `out`.
    void wide_linear(Weight w, const B* x, void* out, int stride, int rows, int cols, int n,
                     bool fp32) {
        if (fp16) {
            kernels::linear_fp16(w, x, out, stride, rows, cols, n, fp32, products32.p, stream);
            return;
        }
        if (!tensor_cores) {
            kernels::linear_fp32(w, x, out, stride, rows, cols, n, fp32,
                                 static_cast<float*>(products32.p), blas.handle, stream);
            return;
        }
        const float alpha = 1.f, beta = 0.f;
        check_blas(cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, cols, &alpha, w,
                                CUDA_R_16BF, cols, x, CUDA_R_16BF, cols, &beta, out,
                                fp32 ? CUDA_R_32F : CUDA_R_16BF, stride, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
    }

    // Several matrices over one input: in one launch for a few tokens.
    void linears(std::span<const kernels::Projection> parts, const B* x, int cols, int n) {
        if (n <= kernels::projection_tokens) {
            kernels::project(parts.data(), int(parts.size()), x, cols, n, stream);
            return;
        }
        for (const auto& p : parts) { linear(p.weights, x, p.out, p.rows, cols, n, p.fp32); }
    }

    void vision_attention(B* q, B* k, B* v, B* out, int n) {
        if (!tensor_cores) {
            kernels::vision_attention_simt(q, k, v, out, n, stream);
            return;
        }
        constexpr int h = 2048, d = 128;
        const float scale = 1.f / std::sqrt(float(d)), one = 1.f, zero = 0.f;
        auto* score = static_cast<float*>(vision_scores.p);
        auto* prob  = static_cast<B*>(vision_prob.p);
        for (int first = 0; first < n; first += tile) {
            int m = std::min(n - first, tile);
            check_blas(cublasGemmStridedBatchedEx(
                blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, d, &scale, k, CUDA_R_16BF, h, d,
                q + first * h, CUDA_R_16BF, h, d, &zero, score, CUDA_R_32F, n, n * m, 16,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            inkling2::vision_kernels::softmax_rows(score, 16 * m, n, prob, stream);
            check_blas(cublasGemmStridedBatchedEx(blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, d, m, n,
                                                  &one, v, CUDA_R_16BF, h, d, prob, CUDA_R_16BF, n,
                                                  n * m, &zero, out + first * h, CUDA_R_16BF, h, d,
                                                  16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }

    void encode_image(Sequence& seq, const qwen3_5::VisionItem& item) {
        constexpr int h = 2048;
        int n           = item.grid.height * item.grid.width;
        const auto data = seq.payloads.at(seq.next_image)->span();
        if (!model.vision || !n || item.grid.height % 2 || item.grid.width % 2 ||
            data.size() != std::size_t(n) * 588 || std::size_t(n) > 4 * options.image_cells) {
            throw std::invalid_argument("Invalid Mistral 5 image grid");
        }
        auto& tower    = *model.vision;
        auto* residual = static_cast<B*>(pixels.p);
        B* x           = residual + n * h;
        B* a           = x + n * h;
        B* b           = a + 3 * n * h;
        CUDA_CHECK(
            cudaMemcpyAsync(x, data.data(), data.size_bytes(), cudaMemcpyHostToDevice, stream));
        linear(tower.patch, x, residual, h, 588, n);
        kernels::vision_norm(residual, nullptr, tower.pre, residual, n, stream);
        B* update = nullptr;
        for (auto& block : tower.blocks) {
            kernels::vision_norm(residual, update, block.attention_norm, x, n, stream);
            B* q = a;
            B* k = a + n * h;
            B* v = k + n * h;
            linear(block.q, x, q, h, h, n);
            linear(block.k, x, k, h, h, n);
            linear(block.v, x, v, h, h, n);
            kernels::vision_rope(q, k, n, item.grid.width, stream);
            vision_attention(q, k, v, b, n);
            linear(block.out, b, a, h, h, n);
            kernels::vision_norm(residual, a, block.ffn_norm, x, n, stream);
            linear(block.gate, x, a, 3 * h, h, n);
            linear(block.up, x, b, 3 * h, h, n);
            kernels::vision_activation(a, b, 3 * n * h, stream);
            linear(block.down, a, x, h, 3 * h, n);
            update = x;
        }
        kernels::vision_norm(residual, update, tower.norm, b, n, stream);
        kernels::vision_merge(b, x, n, item.grid.width, stream);
        linear(tower.merge, x, a, h, 4 * h, n / 4);
        linear(tower.input, a, b, hidden, h, n / 4);
        kernels::vision_activation(b, nullptr, hidden * (n / 4), stream);
        linear(tower.output, b, static_cast<B*>(seq.image.p), hidden, hidden, n / 4);
    }

    // Only the cells occupy image embeddings. Row separators and the image end
    // use their normal token vectors, even when a chunk ends in an image.
    bool inject(Sequence& seq, int n, float* residual) {
        const auto from = std::size_t(seq.position), until = from + n;
        bool injected = false;
        bool started  = false;
        while (seq.next_image < seq.items.size()) {
            const auto& item = seq.items[seq.next_image];
            if (item.token_spans.front().begin >= until) { break; }
            if (!seq.encoded) {
                // One event pair per sequence. Read it at the prompt fence, or before
                // another chunk with a new image needs to use the same pair.
                if (!started) {
                    if (seq.timed) {
                        CUDA_CHECK(ninfer::wait_for_stream(stream));
                        seq.prior_vision_ms += seq.vision_timer->elapsed_ms();
                    }
                    seq.vision_timer->start();
                    started = true;
                }
                encode_image(seq, item);
                seq.encoded = true;
            }
            std::size_t offset = 0;
            for (auto span : item.token_spans) {
                auto start = std::max(from, span.begin),
                     end   = std::min(until, span.begin + span.count);
                if (start < end) {
                    auto* embeddings =
                        static_cast<B*>(seq.image.p) + (offset + start - span.begin) * hidden;
                    kernels::overlay(residual + (start - from) * 3 * hidden, embeddings,
                                     int(end - start), stream);
                    injected = true;
                }
                offset += span.count;
            }
            const auto last = item.token_spans.back();
            if (last.begin + last.count > until) { break; }
            seq.payloads[seq.next_image++].reset();
            seq.encoded = false;
        }
        if (started) {
            seq.vision_timer->record_stop();
            seq.timed = true;
        }
        return injected;
    }

    // `at`: the device cell with the rows' first position, one a part; `limit`: the longest context
    // after them.
    void mixer(const Layer& l, Parts parts, const B* x, B* y, B* tmp, int n, const int* at,
               int limit) {
        // Each sequence's rows advance its own state. One sequence's are the call's n, which may be
        // a chunk of its part.
        const auto each = [&](auto&& advance) {
            if (parts.size() == 1) { return advance(parts.front(), 0, n, at); }
            for (std::size_t i = 0; i < parts.size(); ++i) {
                advance(parts[i], parts[i].first, parts[i].n, at + i);
            }
        };
        std::array<kernels::Projection, kernels::projection_parts> matrices;
        int count    = 0;
        auto project = [&](const Matrix& w, int dim) {
            B* out = tmp;
            tmp += (dim * n + 15) / 16 * 16; // the kernels load 16 bytes at once
            matrices[count++] = {w, out, dim, false};
            return out;
        };
        const auto run_projections = [&] {
            linears(std::span(std::as_const(matrices)).first(count), x, hidden, n);
        };
        if (l.kind == 'M') {
            kernels::Delta d{project(l.q, 3072),
                             project(l.k, 9216),
                             project(l.v, 4608),
                             project(l.beta, 72),
                             project(l.decay, 24),
                             project(l.gate, 1536),
                             tmp};
            run_projections();
            read_ahead({{l.out, hidden, 1536}, {l.up, width}, {l.down, hidden, width}});
            each([&](const Part& part, int row, int m, const int*) {
                auto* state = reinterpret_cast<float*>(
                    static_cast<std::byte*>(part.sequence->recurrence.p) + l.state * state_stride);
                auto* conv = reinterpret_cast<B*>(state + kernels::state_values);
                kernels::Trail kept;
                if (part.trail.p) {
                    kept = {part.trail.p + l.state * state_stride, part.trail.stride};
                }
                const kernels::Delta rows{
                    d.q + row * 3072,   d.k + row * 9216,    d.v + row * 4608,  d.beta + row * 72,
                    d.decay + row * 24, d.gate + row * 1536, d.out + row * 1536};
                kernels::delta(l, rows, conv, state, d.out + n * heads * value, m, kept, stream);
            });
            linear(l.out, d.out, y, hidden, 1536, n);
            return;
        }
        kernels::Attention a{};
        a.form             = form(l.state);
        a.round_kv         = !model.mtp || &l != &model.mtp->layer;
        const bool indexed = options.max_context > index_top,
                   selects = indexed && limit > index_top;
        a.q                = project(l.q, 4096);
        a.k                = project(l.k, 256);
        a.v                = project(l.v, 256);
        if (indexed) { a.idx_k = project(l.idx_k, 128); }
        if (selects) { a.idx_weight = project(l.idx_w, 4); }
        run_projections();
        read_ahead({{l.out, hidden, 4096}, {l.up, width}, {l.down, hidden, width}});
        if (indexed) {
            kernels::norm(a.idx_k, l.idx_k_norm, l.idx_k_bias, a.idx_k, 128, n, stream);
        }
        if (selects) {
            kernels::norm(x, l.idx_norm, l.idx_bias, y, hidden, n, stream);
            a.idx_q = tmp;
            tmp += 512 * n;
            linear(l.idx_q, y, a.idx_q, 512, hidden, n);
        }
        a.out    = tmp;
        a.scores = static_cast<unsigned*>(scores.p);
        a.top    = static_cast<int*>(top.p);
        tmp += 4096 * n;
        // The partial results of a few tokens; a wide call leaves none.
        auto* results =
            reinterpret_cast<float*>((reinterpret_cast<std::uintptr_t>(tmp) + 15) / 16 * 16);
        each([&](const Part& part, int row, int m, const int* at) {
            kernels::Attention rows = a;
            rows.q += row * 4096, rows.k += row * 256, rows.v += row * 256, rows.out += row * 4096;
            if (indexed) { rows.idx_k += row * 128; }
            if (selects) { rows.idx_weight += row * 4, rows.idx_q += row * 512; }
            kernels::attend(rows, layer_cache(*part.sequence, l.state), at, limit, index_rows,
                            results, m, stream);
        });
        linear(l.out, a.out, y, hidden, 4096, n);
    }

    // A call whose pairs run one by one, in two stages around the transfer of missing experts.
    static bool narrow(int n) { return n * selected < kernels::grouped_pairs; }

    void route(const Layer& l, const B* in, B* down, int n) {
        auto* ids  = static_cast<int*>(indices.p);
        auto* gate = static_cast<float*>(router.p);
        linears(std::array<kernels::Projection, 2>{{{l.router, gate, experts, true},
                                                    {l.compress, down, latent, false}}},
                in, hidden, n);
        kernels::route(gate, l.bias, ids, static_cast<float*>(weights.p), n, stream);
        const int* held = ids;
        if (!ranges.empty()) {
            send_experts(l, down, ids, n);
            held = static_cast<int*>(local.p);
            ops::gguf::moe_local_experts(ids, n * selected, 0, int(ranges[0].second),
                                         static_cast<int*>(local.p), stream);
        }
        if (delivery) {
            const ExpertDelivery::Input input{down, CpuExperts::input_bytes(n)};
            call = delivery->begin(l.bank, held, n * selected, stream,
                                   cpu_experts && narrow(n)
                                       ? std::span(&input, 1)
                                       : std::span<const ExpertDelivery::Input>());
        }
    }

    int* fused_counters() {
        return fused_narrow ? static_cast<int*>(fused_flags.p) : nullptr;
    }

    // The product rows of a call's pairs whose experts `from` holds (`count` of them, which `ids`
    // number): a narrow call's in two stages around the transfer of the missing experts.
    static void held_products(const Layer& l, ExpertDelivery& from, const ExpertDelivery::Call& c,
                              int count, const int* ids, const B* x, B* intermediate, B* products,
                              void* workspace, int n, cudaStream_t on, int* fused_counters) {
        const auto table     = from.tables(l.bank);
        const auto pal2_mask = from.pal2_mask(l.bank);
        if (narrow(n)) {
            kernels::narrow_experts(l, table, count, c.cached_ids, x, intermediate, products, n,
                                    on, false, pal2_mask, fused_counters);
            from.await(on);
            kernels::narrow_experts(l, table, count, c.missing_ids, x, intermediate, products, n,
                                    on, true, pal2_mask, fused_counters);
        } else {
            from.await(on);
            kernels::expert_products(l, table, count, ids, x, intermediate, products, workspace,
                                     n, on, pal2_mask, fused_counters);
        }
    }

    // Rank 0's half of a call's exchange (routed_experts() collects it): the call's latent rows
    // and routes go to every other device, which computes the rows of its experts' pairs on its
    // own stream and replies with them.
    void send_experts(const Layer& l, const B* down, const int* ids, int n) {
        const std::size_t pairs = std::size_t(n) * selected, rows = n * latent * sizeof(B);
        auto* in                = static_cast<std::byte*>(pack.p);
        CUDA_CHECK(cudaMemcpyAsync(in, down, rows, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(in + rows, ids, pairs * sizeof(int), cudaMemcpyDeviceToDevice,
                                   stream));
        const std::size_t bytes = input_bytes(n);
        slot                    = exchange->send(pack.p, bytes, stream);
        for (std::size_t r = 1; r < peers.size(); ++r) {
            RankBinding bind(device, r);
            Peer& peer  = peers[r];
            auto* input = static_cast<std::byte*>(exchange->receive(r, bytes, slot, peer.stream));
            auto* mine  = static_cast<int*>(peer.local.p);
            const auto [first, last] = ranges[r];
            ops::gguf::moe_local_experts(reinterpret_cast<const int*>(input + rows), int(pairs),
                                         int(first), int(last), mine, peer.stream);
            const auto c = peer.delivery->begin(l.bank, mine, std::uint32_t(pairs), peer.stream);
            held_products(l, *peer.delivery, c, int(last - first), mine,
                          reinterpret_cast<const B*>(input), static_cast<B*>(peer.intermediate.p),
                          static_cast<B*>(exchange->part(r)), peer.workspace.p, n, peer.stream,
                          fused_narrow ? static_cast<int*>(peer.fused_flags.p) : nullptr);
            exchange->reply(r, pairs * latent * sizeof(B), slot, peer.stream);
        }
    }

    void feed_forward(const Layer& l, const B* x, B* y, B* tmp, int n) {
        int dim = l.kind == '-' ? 12288 : width;
        // A few tokens take project() in linear() anyway: its store applies the shared MLPs'
        // relu2() to the rounded product itself, bit for bit what activate() would rewrite.
        // Wider calls keep linear() + activate() (a cuBLAS store has no epilogue to fuse into).
        if (n <= kernels::projection_tokens) {
            const kernels::Projection up{l.up, tmp, dim, false, true};
            kernels::project(&up, 1, x, hidden, n, stream);
        } else {
            linear(l.up, x, tmp, dim, hidden, n);
            kernels::activate(tmp, n * dim, stream);
        }
        linear(l.down, tmp, y, hidden, dim, n);
    }

    // The delivery's products are ready: add CPU rows and peer rows, combine them and expand on
    // the calling stream. In a forked call this is after join_experts(), not on the side stream.
    void finish_delivery(const Layer& l, B* sum, B* routed, B* products, int n) {
        const auto* share = static_cast<const float*>(weights.p);
        const auto* ids   = static_cast<const int*>(indices.p);
        // On one device combine() reads the CPU's rows itself (the take_rows predicate), so the
        // copy into `products` goes away. With peer ranges the gathered rows must overwrite the
        // CPU's in `products` first, so the copy stays there.
        const bool fused_take = call.cpu && ranges.empty();
        if (call.cpu && !fused_take) {
            kernels::take_rows(call.products, products, call.cached_ids, call.missing_ids,
                               call.cpu, n, stream);
        }
        if (!ranges.empty()) {
            const auto parts =
                exchange->collect(std::size_t(n) * selected * latent * sizeof(B), slot, stream);
            for (std::size_t r = 1; r < peers.size(); ++r) {
                kernels::gather_rows(static_cast<const B*>(parts[r - 1]), products, ids,
                                     int(ranges[r].first), int(ranges[r].second), n, stream);
            }
        }
        if (fused_take) {
            kernels::combine(l, products, share, sum, n, stream,
                             static_cast<const B*>(call.products), call.cached_ids,
                             call.missing_ids, call.cpu);
        } else {
            kernels::combine(l, products, share, sum, n, stream);
        }
        linear(l.expand, sum, routed, hidden, latent, n);
    }

    // The routed experts after route(): `sum` takes their latent sum.
    void routed_experts(const Layer& l, const B* down, B* sum, B* routed, B* tmp, int n) {
        const auto* share = static_cast<const float*>(weights.p);
        const auto* ids   = static_cast<const int*>(indices.p);
        B* products       = tmp + n * selected * width;
        if (!delivery) {
            kernels::moe(l, nullptr, ids, share, down, tmp, products, sum, routing.p, n, stream,
                         fused_counters());
            linear(l.expand, sum, routed, hidden, latent, n);
            return;
        }
        // A narrow call's experts at hand run while the others arrive or the CPU computes them.
        held_products(l, *delivery, call, ranges.empty() ? experts : int(ranges[0].second),
                      ranges.empty() ? ids : static_cast<const int*>(local.p), down, tmp,
                      products, routing.p, n, stream, fused_counters());
        finish_delivery(l, sum, routed, products, n);
    }

    struct ForkBuffers {
        B *down, *sum, *tmp, *products;
    };

    // The fork's buffers lie at the end of `scratch`, past what the mixer takes of a narrow call.
    ForkBuffers fork_buffers(int n) const {
        B* end = static_cast<B*>(scratch.p) + scratch.bytes / sizeof(B) / 16 * 16;
        B* tmp = end - n * selected * (width + latent);
        B* sum = tmp - n * latent;
        return {sum - n * latent, sum, tmp, tmp + n * selected * width};
    }

    // Route and its delivery doorbell run on the main stream before the mixer fills every SM.
    // Only the local held products fork to the side stream; their consumers rejoin below. With
    // device-resident experts and no delivery, the original whole branched call is unchanged.
    void fork_experts(const Layer& l, B* routed, int n) {
        const auto b = fork_buffers(n);
        if (!delivery) {
            CUDA_CHECK(cudaEventRecord(forked.event, stream));
            CUDA_CHECK(cudaStreamWaitEvent(side.stream, forked.event, 0));
            std::swap(stream, side.stream);
            route(l, routed, b.down, n);
            routed_experts(l, b.down, b.sum, routed, b.tmp, n);
            std::swap(stream, side.stream);
            return;
        }
        route(l, routed, b.down, n);
        CUDA_CHECK(cudaEventRecord(forked.event, stream));
        CUDA_CHECK(cudaStreamWaitEvent(side.stream, forked.event, 0));
        std::swap(stream, side.stream);
        const auto* ids = static_cast<const int*>(indices.p);
        held_products(l, *delivery, call, ranges.empty() ? experts : int(ranges[0].second),
                      ranges.empty() ? ids : static_cast<const int*>(local.p), b.down, b.tmp,
                      b.products, routing.p, n, stream, fused_counters());
        std::swap(stream, side.stream);
    }

    void join_experts() {
        CUDA_CHECK(cudaEventRecord(joined.event, side.stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, joined.event, 0));
    }

    void finish_forked_experts(const Layer& l, B* routed, int n) {
        if (!delivery) { return; }
        const auto b = fork_buffers(n);
        finish_delivery(l, b.sum, routed, b.products, n);
    }

    // Their projections must not take cuBLAS, whose handle runs on one stream.
    bool forks(int n) const { return side.stream && n <= kernels::projection_tokens; }

    // Only the MTP block's keys, values and index keys survive a target pass.
    // The target token at p pairs with the previous hidden state in cell p-1.
    void advance_draft(Sequence& seq, const int* ids, const int* at, B* current, B* tmp, int n,
                       bool image) {
        auto& d     = *model.mtp;
        auto& l     = d.layer;
        auto* prior = last_hidden(seq);
        kernels::draft_input(image ? nullptr : ids, image ? image_input.p : model.embedding, prior,
                             current, d.norm_e, d.norm_h, tmp, n, stream);
        CUDA_CHECK(cudaMemcpyAsync(prior, current + (n - 1) * hidden, hidden * sizeof(B),
                                   cudaMemcpyDeviceToDevice, stream));
        B* projected = tmp + 2 * n * hidden;
        linear(d.linear, tmp, projected, hidden, 2 * hidden, n);
        kernels::residual_norm(projected, nullptr, nullptr, l.mixer.norm, nullptr, tmp, n, stream);
        kernels::Attention a{};
        a.form     = KvForm::Bf16;
        a.round_kv = false;
        a.k        = projected;
        a.v        = a.k + n * 256;
        if (options.max_context > index_top) {
            a.idx_k = a.v + n * 256;
            const std::array<kernels::Projection, 3> kv_parts{
                {{l.k, a.k, 256, false}, {l.v, a.v, 256, false}, {l.idx_k, a.idx_k, 128, false}}};
            linears(kv_parts, tmp, hidden, n);
            kernels::norm(a.idx_k, l.idx_k_norm, l.idx_k_bias, a.idx_k, 128, n, stream);
        } else {
            const std::array<kernels::Projection, 2> kv_parts{
                {{l.k, a.k, 256, false}, {l.v, a.v, 256, false}}};
            linears(kv_parts, tmp, hidden, n);
        }
        kernels::draft_cache(a, layer_cache(seq, l.state), at, n, stream);
    }

    // Draft step j of `seq`, whose position is in cell j; `limit` is the context after it.
    void draft_step(Sequence& seq, int j, int limit) {
        const auto& d   = *model.mtp;
        const auto& l   = d.layer;
        B* x            = static_cast<B*>(scratch.p);
        B* y            = x + hidden;
        B* routed       = y + hidden;
        B* sum          = routed + hidden;
        B* down         = sum + hidden;
        B* tmp          = down + latent;
        const int* at   = static_cast<int*>(position.p) + j;
        auto* ids       = static_cast<int*>(draft_ids.p);
        auto* state     = static_cast<B*>(draft_state.p);
        const Part part = {&seq, 0, 1, {}};
        kernels::draft_input(ids + j, model.embedding, j ? state : last_hidden(seq), nullptr,
                             d.norm_e, d.norm_h, tmp, 1, stream);
        linear(d.linear, tmp, sum, hidden, 2 * hidden, 1);
        kernels::residual_norm(sum, nullptr, nullptr, l.pre_norm, nullptr, routed, 1, stream);
        const bool forked = forks(1);
        if (forked) {
            fork_experts(l, routed, 1);
        } else {
            route(l, routed, down, 1);
        }
        kernels::residual_norm(sum, nullptr, nullptr, l.mixer.norm, nullptr, x, 1, stream);
        mixer(l, Parts(&part, 1), x, y, tmp, 1, at, limit);
        kernels::residual_norm(sum, y, nullptr, l.ffn.norm, sum, x, 1, stream);
        feed_forward(l, x, y, tmp, 1);
        if (forked) {
            join_experts();
            finish_forked_experts(l, routed, 1);
        } else {
            routed_experts(l, down, x, routed, tmp, 1);
        }
        kernels::residual_norm(sum, y, routed, d.norm, nullptr, state, 1, stream);
        Tensor head(logits.p, DType::BF16, {vocab, 1});
        if (d.head) {
            auto scope = head_space->scope();
            ops::linear(Tensor(state, DType::BF16, {hidden, 1}), *d.head, head,
                        ops::LinearPolicy::AllowA8, *head_space, stream);
        } else {
            linear(model.head, state, logits.p, vocab, hidden, 1);
        }
        Tensor token(ids + j + 1, DType::I32, {1}),
            logprob(static_cast<float*>(draft_probs.p) + j, DType::FP32, {1});
        auto scope = head_space->scope();
        ops::argmax_logprobs(head, nullptr, vocab, token, logprob, *head_space, stream);
    }

    void propose(std::uint32_t slot, int anchor, int steps, int* result, float* confidence) {
        auto& seq = sequences.at(slot);
        back(seq, seq.position + std::uint32_t(steps));
        std::array<int, kSpanChunks> at{};
        for (int j = 0; j < steps; ++j) { at[j] = int(seq.position) - 1 + j; }
        auto* ids = static_cast<int*>(draft_ids.p);
        CUDA_CHECK(cudaMemcpyAsync(ids, &anchor, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(position.p, at.data(), sizeof(at), cudaMemcpyHostToDevice, stream));
        for (int j = 0; j < steps; ++j) {
            if (slot == 0 && std::size_t(j) < draft_graphs.size()) {
                draft_graphs[j].launch(stream);
            } else {
                draft_step(seq, j, at[j] + 1);
            }
        }
        // A copy to pageable memory waits for the stream inside the driver, with the driver's lock:
        // the expert service, whose copies the graphs wait for, could then create no event.
        auto* token = static_cast<int*>(drafted->data());
        auto* log   = static_cast<float*>(drafted->data()) + options.mtp_tokens;
        CUDA_CHECK(
            cudaMemcpyAsync(token, ids + 1, sizeof(int) * steps, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(log, draft_probs.p, sizeof(float) * steps,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        std::copy_n(token, steps, result);
        std::transform(log, log + steps, confidence, [](float p) { return std::exp(p); });
    }

    // `n` tokens that end at position `limit`; the last `rows` of them leave logits from `first`.
    // Images arrive one chunk at a time (inject()).
    void run(Parts parts, int n, int limit, int rows, int first, int staged = 0) {
        const int chunk = std::min(n, int(options.prefill_chunk));
        auto* residual  = static_cast<float*>(streams.p);
        auto* ids       = static_cast<int*>(tokens.p);
        auto* at        = static_cast<int*>(position.p);
        auto* x         = static_cast<B*>(scratch.p);
        B* y            = x + chunk * hidden;
        B* routed       = y + chunk * hidden;
        B* down         = routed + chunk * hidden;
        B* tmp          = down + chunk * latent;
        if (model.rows) {
            kernels::embed(nullptr, scratch.p, residual + std::size_t(staged) * 3 * hidden,
                           n - staged, stream);
        } else {
            kernels::embed(ids, model.embedding, residual, n, stream);
        }
        const bool image = model.vision && parts.size() == 1 && n == chunk &&
                           inject(*parts.front().sequence, n, residual);
        if (image && model.mtp) {
            kernels::save_embeddings(residual, static_cast<B*>(image_input.p), n, stream);
        }
        const bool forked = forks(n);
        // Beside the forked experts a verification's kernels leave the memory nothing to read ahead
        // with: two drafts on an RTX PRO 6000 ran 202 tok/s with it and 206 without.
        reads_ahead      = ahead && n <= (forked ? 1 : ahead->columns());
        // A layer's last write waits for the next layer's reads and runs in their kernel, when the
        // call takes the layers in one chunk; a chunked call writes at each layer's end.
        const bool carries     = n == chunk;
        kernels::Write pending = {};
        const auto connect     = [&](float* residual, std::initializer_list<kernels::Read> reads,
                                 int n) {
            kernels::connect(residual, pending, reads, n, stream);
            pending = {};
        };
        const auto layer = [&](const Layer& l, float* residual, const int* at, int n, int limit) {
            if (l.kind == 'M') {
                read_ahead({{l.q, 3072}, {l.k, 9216}, {l.v, 4608}, {l.gate, 1536}});
            } else if (l.kind != '-') {
                read_ahead({{l.q, 4096}, {l.k, 256}, {l.v, 256}});
            }
            const kernels::Read mixer_input{l.mixer.read, l.mixer.norm, x},
                ffn_input{l.ffn.read, l.ffn.norm, x};
            if (l.bank >= 0) {
                // The experts' and the next block's readers see the same residual; neither the
                // routing nor the forked experts touch x. Overlap the expert transfer with the
                // mixer and the shared MLP.
                connect(residual, {{l.shortcut, l.pre_norm, routed}, l.kind != '-' ? mixer_input : ffn_input},
                        n);
                if (forked) {
                    fork_experts(l, routed, n);
                } else {
                    route(l, routed, down, n);
                }
            } else {
                connect(residual, {l.kind != '-' ? mixer_input : ffn_input}, n);
            }
            if (l.kind != '-') {
                mixer(l, parts, x, y, tmp, n, at, limit);
                pending = {&l.mixer, y, nullptr};
                if (l.bank >= 0) { connect(residual, {ffn_input}, n); }
            }
            if (l.kind == '-' || l.bank >= 0) {
                feed_forward(l, x, y, tmp, n);
                if (l.bank >= 0) {
                    if (forked) {
                        join_experts();
                        finish_forked_experts(l, routed, n);
                    } else {
                        routed_experts(l, down, x, routed, tmp, n);
                    }
                }
                pending = {&l.ffn, y, l.bank >= 0 ? routed : nullptr};
            }
            if (!carries) { connect(residual, {}, n); }
        };
        keeps_decoded  = model.coded && n > chunk;
        integer_layers = options.fast_prefill && prompting && q8_weights.p != nullptr;
        for (std::size_t index = 0; index < model.layers.size(); ++index) {
            const Layer& l = model.layers[index];
            if (graft) {
                const int slot = graft->slot_for_layer(int(index));
                if (slot >= 0) {
                    // Basalt flushes the previous layer's pending residual write before the graft.
                    // Without this the gate reads s2 before the preceding MLP result lands.
                    if (pending.connection) { connect(residual, {}, n); }
                    graft->apply(slot, residual, n, 1e-5F, stream);
                }
            }
            decoded.clear();
            decoded_end = 0;
            rounded.clear();
            rounded_end = 0;
            for (int row = 0; row < n; row += chunk) {
                const int m = std::min(chunk, n - row);
                layer(l, residual + std::int64_t(row) * 3 * hidden, at + row / chunk, m,
                      limit - n + row + m);
            }
        }
        keeps_decoded  = false;
        integer_layers = false;
        for (int row = 0; row < n; row += chunk) {
            const int m = std::min(chunk, n - row), kept = row + m == n ? rows : 0;
            const int outputs = model.mtp ? m : kept;
            if (!outputs) { continue; }
            const kernels::Read readout{model.readout, model.norm, x};
            if (pending.connection && outputs < n) { connect(residual, {}, n); }
            connect(residual + std::int64_t(row + m - outputs) * 3 * hidden, {readout}, outputs);
            if (model.mtp) {
                for (std::size_t i = 0; i < parts.size(); ++i) {
                    const Part& part = parts[i];
                    const int from = part.first, count = parts.size() == 1 ? m : part.n;
                    if (part.trail.p && count > 1) {
                        CUDA_CHECK(cudaMemcpy2DAsync(part.trail.p + model.recurrent * state_stride,
                                                     part.trail.stride, x + from * hidden,
                                                     hidden * sizeof(B), hidden * sizeof(B),
                                                     count - 1, cudaMemcpyDeviceToDevice, stream));
                    }
                    advance_draft(*part.sequence, ids + row + from, at + row / chunk + i,
                                  x + from * hidden, tmp, count, image);
                }
            }
            if (kept) {
                linear(model.head, x + (outputs - kept) * hidden,
                       static_cast<B*>(logits.p) + first * vocab, vocab, hidden, kept);
            }
        }
        if (pending.connection) { connect(residual, {}, n); }
        if (reads_ahead) { ahead->join(stream); }
        reads_ahead = false;
    }

    // A first prompt would load the prompt's kernels, cuBLAS's among them, as it reaches them:
    // about 0.15 s. With host or disk experts only the products run here, not the experts'
    // transfer.
    void load_prompt_kernels() {
        const int n = int(std::min(options.prefill_chunk, options.max_context - 1));
        if (!delivery) {
            const int from = std::min(int(options.max_context) - n, 2 * index_top);
            CUDA_CHECK(cudaMemsetAsync(tokens.p, 0, n * sizeof(int), stream));
            CUDA_CHECK(
                cudaMemcpyAsync(position.p, &from, sizeof(int), cudaMemcpyHostToDevice, stream));
            const std::vector<std::int32_t> zeros(n);
            run(std::array{Part{&sequences.front(), 0, n, {}}}, n, from + n, 1, 0,
                stage_rows(zeros));
        } else {
            CUDA_CHECK(cudaMemsetAsync(scratch.p, 0, n * hidden * sizeof(B), stream));
            auto* x = static_cast<B*>(scratch.p);
            linear(model.layers.front().up ? model.layers.front().up : model.head, x,
                   x + n * hidden, latent, hidden, n);
        }
    }

    // The trail a verification of `slot` writes.
    kernels::Trail trail(std::uint32_t slot) {
        auto& s = sequences.at(slot);
        if (!verification_trail.p || s.proposed == 1) { return {}; }
        return {static_cast<std::byte*>(verification_trail.p) + s.trail_offset, s.recurrence.bytes};
    }

    void step(std::uint32_t slot, Tokens input, std::uint32_t rows, std::uint32_t first = 0,
              bool verifies = false) {
        auto& seq = sequences.at(slot);
        if (input.size() > options.prefill_chunk && input.size() <= span_tokens &&
            seq.next_image < seq.items.size()) {
            for (; input.size() > options.prefill_chunk;
                 input = input.subspan(options.prefill_chunk)) {
                step(slot, input.first(options.prefill_chunk), 0);
            }
        }
        if (input.empty() || input.size() > span_tokens ||
            rows > (input.size() - 1) % options.prefill_chunk + 1 || first + rows > kMaxLogitRows ||
            input.size() > options.max_context - seq.position ||
            std::any_of(input.begin(), input.end(), [](int id) { return id < 0 || id >= vocab; })) {
            throw std::invalid_argument("Invalid Mistral 5 token, context or logit range");
        }
        const int n         = int(input.size());
        const bool borrowed = n > int(options.prefill_chunk) && span_borrow;
        if (!borrowed) { release_held_span(); }
        back(seq, seq.position + std::uint32_t(input.size()));
        if (borrowed) {
            const bool trail_idle  = trail_idle_for_span(verifies);
            const std::size_t need_logits = logits_keep_bytes(rows, first);
            const bool reuse_held =
                span_held && held_slot == slot && !verifies && std::uint32_t(n) <= held_n &&
                need_logits <= held_logits_keep && trail_idle == held_trail_idle;
            if (reuse_held) {
                words_active = held_words ? words.bytes : words.baseline;
            } else {
                release_held_span();
                const auto [piece, with_words] =
                    span_that_fits(std::uint32_t(n), rows, first, verifies);
                if (piece < std::uint32_t(n) ||
                    !borrow_span(slot, n, with_words, rows, first, verifies)) {
                    const int step_tokens =
                        int(piece < std::uint32_t(n) ? piece : options.prefill_chunk);
                    if (piece < std::uint32_t(n)) {
                        std::fprintf(stderr,
                                     "Mistral 5: prompt-span borrow fits %u of %u tokens; running "
                                     "in spans of %d\n",
                                     piece, std::uint32_t(n), step_tokens);
                    }
                    for (int row = 0; row < n; row += step_tokens) {
                        const int m     = std::min(n - row, step_tokens);
                        const bool last = row + m == n;
                        step(slot, input.subspan(std::size_t(row), std::size_t(m)), last ? rows : 0,
                             last ? first : 0, verifies);
                    }
                    return;
                }
            }
        }
        struct SpanGuard {
            Impl* self;
            bool active;
            ~SpanGuard() {
                if (!active) { return; }
                try { self->give_back_span(); }
                catch (const std::exception& e) {
                    std::fprintf(stderr, "Mistral 5: failed to give back span: %s\n", e.what());
                }
            }
        } span_guard{this, borrowed};
        using SteadyClock = std::chrono::steady_clock;
        const bool time_decode = !prompting;
        const auto t_embed0 = time_decode ? SteadyClock::now() : SteadyClock::time_point{};
        if (n == 1 && host_pos_ring) {
            if (!model.rows || model.mtp.has_value()) {
                CUDA_CHECK(cudaMemcpyAsync(tokens.p, input.data(), sizeof(int),
                                           cudaMemcpyHostToDevice, stream));
            }
            auto* pos_slot = static_cast<int*>(host_pos_ring->data()) + (host_pos_cursor++ & 3u);
            *pos_slot      = int(seq.position);
            CUDA_CHECK(cudaMemcpyAsync(position.p, pos_slot, sizeof(int), cudaMemcpyHostToDevice,
                                       stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(tokens.p, input.data(), input.size_bytes(),
                                       cudaMemcpyHostToDevice, stream));
            const std::uint32_t step_chunks = std::max<std::uint32_t>(
                kSpanChunks, (std::uint32_t(n) + options.prefill_chunk - 1u) / options.prefill_chunk);
            std::array<int, prompt_span_max_chunks_cap> at{};
            for (std::uint32_t i = 0; i < step_chunks; ++i) {
                at[i] = int(seq.position + i * options.prefill_chunk);
            }
            CUDA_CHECK(cudaMemcpyAsync(position.p, at.data(), step_chunks * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
        }
        if (graft) {
            graft->observe(slot, input, seq.position);
            const std::array<EngramSeg, 1> segs{
                EngramSeg{slot, 0, n, 0, std::int64_t(seq.position)}};
            graft->begin_call(input, segs);
        }
        const int staged = stage_rows(input);
        const auto t_launch0 = time_decode ? SteadyClock::now() : SteadyClock::time_point{};
        if (time_decode) {
            stat_embed_gather_ns.fetch_add(
                static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t_launch0 - t_embed0)
                        .count()),
                std::memory_order_relaxed);
        }
        // Grafted decode/verify runs under the same captured graphs: prepare_graph stages the
        // call's rows into the fixed buffers on the graft side stream (prep service thread,
        // overlapped with this stream's in-flight work) and makes this stream wait only on an
        // event - no host synchronisation - before the replay. Widths beyond the captured set
        // (and packed calls) stay on the eager tile path in run()/apply.
        const bool graph_call = slot == 0 && !staged && !first && rows == input.size() &&
                                input.size() <= graphs.size() &&
                                (n == 1 || (verifies && !seq.trail_offset)) &&
                                seq.next_image == seq.items.size();
        const bool graft_ready = graft && graph_call && graft->prepare_graph(stream);
        if (graph_call && (!graft || graft_ready)) {
            graphs[n - 1].launch(stream);
            if (graft) { graft->note_launch(stream); }
            if (time_decode) {
                const auto t_launch1 = SteadyClock::now();
                stat_graph_launch_ns.fetch_add(
                    static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(t_launch1 - t_launch0)
                            .count()),
                    std::memory_order_relaxed);
                stat_graph_launch_calls.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            run(std::array{Part{&seq, 0, n, verifies ? trail(slot) : kernels::Trail{}}}, n,
                int(seq.position) + n, int(rows), int(first), staged);
            if (time_decode) {
                const auto t_launch1 = SteadyClock::now();
                stat_eager_launch_ns.fetch_add(
                    static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(t_launch1 - t_launch0)
                            .count()),
                    std::memory_order_relaxed);
                stat_eager_launch_calls.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (graft) { graft->end_call(); }
        if (borrowed) {
            const bool keep_span_after =
                prompt_active && !verifies && rows == 0 && trail_idle_for_span(verifies);
            span_guard.active = false;
            if (!keep_span_after) { give_back_span(); }
        }
        seq.position += std::uint32_t(input.size());
    }

    // A few tokens of each of several sequences, all with their logits, in calls of up to
    // projection_tokens: the calls read the fixed weights once for their sequences.
    void together(Indices slots, Tokens input, Indices widths, bool verifies) {
        std::array<Part, kernels::projection_tokens> parts;
        std::array<int, kernels::projection_tokens> at{};
        static_assert(kernels::projection_tokens <= int(kSpanChunks));
        for (std::size_t i = 0, row = 0; i < slots.size();) {
            int n = 0, count = 0, limit = 0;
            const std::size_t first = i;
            for (; i < slots.size() && n + int(widths[i]) <= kernels::projection_tokens; ++i) {
                auto& s = sequences.at(slots[i]);
                if (s.next_image != s.items.size() ||
                    widths[i] > options.max_context - s.position) {
                    break;
                }
                at[count]      = int(s.position);
                parts[count++] = {&s, n, int(widths[i]),
                                  verifies ? trail(slots[i]) : kernels::Trail{}};
                n += int(widths[i]);
                limit = std::max(limit, int(s.position + widths[i]));
            }
            if (count < 2) { // the sequence alone, with its checks and graphs
                i = first + 1;
                step(slots[first], input.subspan(row, widths[first]), widths[first],
                     std::uint32_t(row), verifies);
                row += widths[first];
                continue;
            }
            for (int j = 0; j < count; ++j) {
                back(*parts[j].sequence, parts[j].sequence->position + std::uint32_t(parts[j].n));
            }
            const Tokens ids = input.subspan(row, n);
            if (row + n > kMaxLogitRows ||
                std::any_of(ids.begin(), ids.end(), [](int id) { return id < 0 || id >= vocab; })) {
                throw std::invalid_argument("Invalid Mistral 5 token or logit range");
            }
            CUDA_CHECK(cudaMemcpyAsync(tokens.p, ids.data(), ids.size_bytes(),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(position.p, at.data(), count * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
            if (graft) {
                std::vector<EngramSeg> segs;
                segs.reserve(static_cast<std::size_t>(count));
                for (int j = 0; j < count; ++j) {
                    const std::uint32_t slot = slots[first + static_cast<std::size_t>(j)];
                    const Part& part         = parts[j];
                    graft->observe(slot,
                                   ids.subspan(static_cast<std::size_t>(part.first),
                                               static_cast<std::size_t>(part.n)),
                                   static_cast<std::uint32_t>(at[j]));
                    segs.push_back(
                        EngramSeg{slot, part.first, part.n, part.first, std::int64_t(at[j])});
                }
                graft->begin_call(ids, segs);
            }
            run(Parts(parts).first(count), n, limit, n, int(row), stage_rows(ids));
            if (graft) { graft->end_call(); }
            for (int j = 0; j < count; ++j) {
                parts[j].sequence->position += std::uint32_t(parts[j].n);
            }
            row += std::size_t(n);
        }
    }

    void copy(const DeviceBuffer& src, DeviceBuffer& dst) { copy(src, dst, src.bytes); }

    // Banned words: the sequence's state now is where its hold began.
    void keep(Sequence& s) {
        copy(s.recurrence, s.held);
        s.held_at = s.position;
    }

    void copy(const DeviceBuffer& src, DeviceBuffer& dst, std::size_t bytes, std::size_t from = 0) {
        CUDA_CHECK(cudaMemcpyAsync(dst.p, static_cast<const std::byte*>(src.p) + from, bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }

    void copy(const LoanableBuffer& src, DeviceBuffer& dst, std::size_t bytes,
              std::size_t from = 0) {
        CUDA_CHECK(cudaMemcpyAsync(dst.p, static_cast<const std::byte*>(src.p) + from, bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }

    void image(Sequence& seq, std::uint32_t at, bool saved, std::span<std::byte* const> pages,
               std::size_t page_bytes, bool load) {
        std::size_t off = 0;
        auto transfer   = [&](void* p, std::size_t bytes) {
            auto* data = static_cast<std::byte*>(p);
            while (bytes) {
                if (!page_bytes || off / page_bytes >= pages.size()) {
                    throw std::invalid_argument("Truncated Mistral 5 context image");
                }
                std::byte* host = pages[off / page_bytes] + off % page_bytes;
                const auto n    = std::min(bytes, page_bytes - off % page_bytes);
                if (load) {
                    CUDA_CHECK(cudaMemcpyAsync(data, host, n, cudaMemcpyHostToDevice, stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(host, data, n, cudaMemcpyDeviceToHost, stream));
                }
                off += n;
                data += n;
                bytes -= n;
            }
        };
        transfer(saved ? seq.checkpoint.p : seq.recurrence.p, seq.recurrence.bytes);
        for (int i = 0; i < model.attention; ++i) {
            transfer(layer_cache(seq, i), at * row_bytes(i));
        }
    }
};

Executor::Executor(const Model& m, DeviceContext& device, Options options)
    : impl_(std::make_unique<Impl>(m, device, std::move(options))) {}

Executor::~Executor() = default;

const Options& Executor::options() const { return impl_->options; }

std::uint32_t Executor::prompt_step() const { return impl_->span_tokens; }

std::uint32_t Executor::narrow_feed_width() const {
    // Only with host delivery and its CPU share does a short feed gain from narrow calls:
    // the CPU product buffers already hold this many tokens (the Impl's `most`).
    return impl_->delivery && impl_->cpu_experts
               ? std::uint32_t((kernels::grouped_pairs - 1) / selected)
               : 0;
}

Memory Executor::rank_memory(std::size_t rank) const {
    auto& p = *impl_;
    Memory out;
    if (rank == 0) {
        out = p.memory;
        out.kv_backed_bytes = p.kv_backed.load(std::memory_order_relaxed);
        if (p.delivery) { out.experts = p.delivery->memory(); }
    } else {
        const auto& peer = p.peers.at(rank);
        out.workspace_bytes = peer.local.bytes + peer.intermediate.bytes + peer.workspace.bytes;
        if (peer.delivery) { out.experts = peer.delivery->memory(); }
    }
    if (p.exchange) { out.workspace_bytes += p.exchange->device_bytes(rank); }
    return out;
}

Memory Executor::memory() const {
    auto out = rank_memory(0);
    for (std::size_t r = 1; r < impl_->peers.size(); ++r) {
        if (!impl_->peers[r].delivery) { continue; }
        const auto peer = rank_memory(r);
        out.workspace_bytes += peer.workspace_bytes;
        const auto& m = peer.experts;
        out.experts.cache_bytes += m.cache_bytes;
        out.experts.bank_bytes += m.bank_bytes;
        out.experts.metadata_bytes += m.metadata_bytes;
        out.experts.pinned_bytes += m.pinned_bytes;
        out.experts.locked_bytes += m.locked_bytes;
        out.experts.cache_slots += m.cache_slots;
        out.experts.banks += m.banks;
        out.experts.lent_slots += m.lent_slots;
        out.experts.locked_slots += m.locked_slots;
    }
    return out;
}

cudaStream_t Executor::head_stream() const { return impl_->stream; }

void Executor::check_experts() const {
    if (impl_->delivery) { impl_->delivery->check(); }
    for (std::size_t r = 1; r < impl_->peers.size(); ++r) { impl_->peers[r].delivery->check(); }
}

void Executor::prompt_phase(bool active) {
    const bool hold = active && options().sequences == 1 && impl_->ranges.empty();
    impl_->prompt_active = hold;
    if (!hold) { impl_->release_held_span(); }
    if (impl_->delivery && options().sequences == 1)
        impl_->delivery->prompt_phase(active);
}
void Executor::idle_rebalance() {
    if (impl_->delivery && options().sequences == 1 && impl_->ranges.empty())
        impl_->delivery->idle_rebalance();
}

ExpertDeliveryStats Executor::expert_stats() const {
    auto out = impl_->delivery ? impl_->delivery->stats() : ExpertDeliveryStats{};
    for (std::size_t r = 1; r < impl_->peers.size(); ++r) {
        out = out + impl_->peers[r].delivery->stats();
    }
    return out;
}

ExpertRouteCounts Executor::expert_totals() const {
    if (!impl_->delivery) { return {}; }
    auto out = impl_->delivery->totals();
    // Under expert parallelism every device's counts at its experts' places.
    for (std::size_t r = 1; r < impl_->peers.size(); ++r) {
        const auto first  = impl_->ranges[r].first;
        const auto counts = impl_->peers[r].delivery->totals();
        for (std::size_t layer = 0; layer < counts.size(); ++layer) {
            out[layer].resize(std::max<std::size_t>(out[layer].size(), first + counts[layer].size()));
            for (std::size_t e = 0; e < counts[layer].size(); ++e) {
                out[layer][first + e] += counts[layer][e];
            }
        }
    }
    return out;
}

std::vector<std::pair<std::uint32_t, std::uint32_t>> Executor::expert_ranges() const {
    return impl_->ranges;
}

std::string Executor::expert_cpu_description() const {
    return impl_->delivery ? impl_->delivery->cpu_description() : std::string{};
}

void Executor::warm_up() {
    auto& p = *impl_;
    p.load_prompt_kernels();
    // Preload clamp_token_kernel while no graph is active so its first launch during
    // overlapped device-chained decode never takes the driver lock behind a live handshake wait.
    CUDA_CHECK(cudaMemsetAsync(p.tokens.p, 0, sizeof(int), p.stream));
    kernels::clamp_token(static_cast<const int*>(p.tokens.p), static_cast<int*>(p.tokens.p), vocab,
                         p.stream);
    CUDA_CHECK(ninfer::wait_for_stream(p.stream));
    for (std::uint32_t i = 0; i < options().sequences; ++i) { reset(i); }
    // With the graft the captured body includes its projection+injection over the fixed
    // staging buffers (EngramGraft::apply detects capture); prepare_graph fills them per replay.
    if (options().cuda_graphs) {
        CUDA_CHECK(ninfer::wait_for_stream(p.stream));
        const auto record = [&](auto&& body) {
            DecodeGraphDefinition definition;
            definition.capture(p.stream, body);
            DecodeGraphExecutable out;
            out.instantiate(definition);
            out.upload(p.stream);
            return out;
        };
        auto& seq                = p.sequences.front();
        const int limit          = int(options().max_context);
        const auto drafts        = std::max(options().lookup_tokens, options().mtp_tokens);
        const std::uint32_t most = std::min(drafts + 1, Impl::kGraphTokens);
        for (std::uint32_t n = 1; n <= most; ++n) {
            const Impl::Part part{&seq, 0, int(n), n == 1 ? kernels::Trail{} : p.trail(0)};
            p.graphs.push_back(
                record([&] { p.run(Impl::Parts(&part, 1), int(n), limit, int(n), 0); }));
        }
        for (std::uint32_t j = 0; j < options().mtp_tokens; ++j) {
            p.draft_graphs.push_back(record([&] { p.draft_step(seq, int(j), limit); }));
        }
        CUDA_CHECK(ninfer::wait_for_stream(p.stream));
    }
    if (!p.delivery) { return; }
    const auto& profile = options().profile;
    if (p.ranges.empty()) {
        p.delivery->prime(profile ? &*profile : nullptr);
        const auto memory = p.delivery->memory();
        std::fprintf(stderr,
                     "Mistral 5: residency VRAM raw %u slots (%llu MiB, %u locked), "
                     "VRAM compressed %u blobs / %u experts (%u without a host copy, "
                     "%llu MiB)\n",
                     memory.cache_slots + memory.lent_slots,
                     static_cast<unsigned long long>(memory.cache_bytes >> 20),
                     memory.locked_slots, memory.compressed_blobs,
                     memory.compressed_experts, memory.compressed_unique,
                     static_cast<unsigned long long>(memory.compressed_bytes >> 20));
        return;
    }
    // Each device's slice of the routing profile.
    for (std::size_t r = 0; r < p.ranges.size(); ++r) {
        std::optional<ExpertRouteCounts> slice;
        if (profile) {
            slice.emplace();
            for (const auto& layer : *profile) {
                slice->emplace_back(layer.begin() + p.ranges[r].first,
                                    layer.begin() + p.ranges[r].second);
            }
        }
        RankBinding bind(p.device, r);
        (r ? *p.peers[r].delivery : *p.delivery).prime(slice ? &*slice : nullptr);
    }
}

void Executor::set_media(std::uint32_t slot, const qwen3_5::PreparedPromptData& prompt) {
    auto& seq           = impl_->sequences.at(slot);
    seq.items           = prompt.vision_items;
    seq.payloads        = prompt.media_payloads;
    seq.next_image      = 0;
    seq.encoded         = false;
    seq.timed           = false;
    seq.prior_vision_ms = 0;
}

double Executor::vision_seconds(std::uint32_t slot) const {
    const auto& seq = impl_->sequences.at(slot);
    return seq.timed ? (seq.prior_vision_ms + seq.vision_timer->elapsed_ms()) / 1000.0 : 0.0;
}

void Executor::reset(std::uint32_t slot) {
    impl_->release_held_span();
    auto& s    = impl_->sequences.at(slot);
    impl_->release(s);
    s.position    = 0;
    s.proposed    = 0;
    s.image_floor = 0;
    s.items.clear();
    s.payloads.clear();
    s.next_image = 0;
    s.held_at.reset();
    s.hold_wanted.reset();
    if (impl_->graft) { impl_->graft->reset(slot); }
    CUDA_CHECK(cudaMemsetAsync(s.recurrence.p, 0, s.recurrence.bytes, head_stream()));
}

std::uint32_t Executor::position(std::uint32_t slot) const {
    return impl_->sequences.at(slot).position;
}

void Executor::forward(std::uint32_t slot, Tokens input, std::uint32_t rows, std::uint32_t) {
    struct PromptScope {
        bool& flag;
        bool prev;
        explicit PromptScope(bool& f) : flag(f), prev(f) { flag = true; }
        ~PromptScope() { flag = prev; }
    } scope(impl_->prompting);
    impl_->step(slot, input, rows);
}

void Executor::score(std::uint32_t slot, Tokens input, std::size_t first, const LogitRows& take) {
    // Exercise the one-token generation path, including the unscored overlap of a sliding
    // window. Keep the prompt workspace and cache sized exactly as in a normal launch.
    const char* mode = std::getenv("NINFER_M5_SCORE");
    const bool decode = mode && std::string_view(mode) == "narrow";
    const auto chunk = decode ? 1U : std::min(kMaxLogitRows, options().prefill_chunk);
    score_chunks(input, chunk, {&take, first},
                 [&](Tokens part, std::uint32_t rows) {
                     forward(slot, part, decode ? 1U : rows);
                     return rows ? logits(rows) : Tensor{};
                 });
}

void Executor::forward_branches(std::uint32_t slot, Tokens input, Indices lengths) {
    auto& s       = impl_->sequences.at(slot);
    const auto at = s.position;
    impl_->copy(s.recurrence, impl_->branch);
    std::uint32_t row = 0;
    for (auto n : lengths) {
        impl_->step(slot, input.first(n), 1, row++);
        impl_->copy(impl_->branch, s.recurrence);
        s.position = at;
        input      = input.subspan(n);
    }
}

void Executor::forward_prompt_branches(std::uint32_t slot, Tokens prompt, Tokens input,
                                       Indices lengths) {
    forward(slot, prompt, 0);
    forward_branches(slot, input, lengths);
}

void Executor::forward_pieces(std::span<const Piece> pieces) {
    struct PromptScope {
        bool& flag;
        bool prev;
        explicit PromptScope(bool& f) : flag(f), prev(f) { flag = true; }
        ~PromptScope() { flag = prev; }
    } scope(impl_->prompting);
    std::uint32_t row = 0;
    for (const auto& p : pieces) {
        impl_->step(p.sequence, p.tokens, p.logits ? 1 : 0, row);
        row += p.logits;
    }
}

void Executor::decode(Indices slots, Tokens input) {
    impl_->release_held_span();
    impl_->together(slots, input, std::vector<std::uint32_t>(slots.size(), 1), false);
}

bool Executor::can_decode_chained(std::uint32_t slot) const noexcept {
    const auto& p = *impl_;
    if (p.graft) {
        // Graft + device-chained decode do not compose: the bridge retokenises the sampled
        // token on host, but a chained step never surfaces that token to the host. Grafted
        // sequences take the host-token decode/verify paths instead (graphs included).
        return false;
    }
    if (slot != 0 || slot >= p.sequences.size() || p.model.rows != nullptr ||
        p.model.mtp.has_value() || p.graphs.empty() || p.verification_trail.p == nullptr ||
        p.verification_trail.lent_bytes != 0 || p.span_held) {
        return false;
    }
    const auto& seq = p.sequences[slot];
    if (seq.next_image != seq.items.size() || seq.position + 1 > p.options.max_context ||
        seq.proposed != 0) {
        return false;
    }
    if (p.growing && seq.position + 1 > seq.kv.backed) { return false; }
    return true;
}

void Executor::decode_chained(std::uint32_t slot, const std::int32_t* device_token) {
    auto& p   = *impl_;
    auto& seq = p.sequences.at(slot);
    if (!can_decode_chained(slot)) {
        throw std::logic_error("Mistral 5: decode_chained called on ineligible sequence");
    }
    using SteadyClock = std::chrono::steady_clock;
    const auto t0     = SteadyClock::now();
    // Back up live recurrent state into idle verification_trail slot 0 (zero extra VRAM) so
    // rollback_chained() restores exact bit-identical state on unexpected EOS/stop/control.
    CUDA_CHECK(cudaMemcpyAsync(p.verification_trail.p, seq.recurrence.p, seq.recurrence.bytes,
                               cudaMemcpyDeviceToDevice, p.stream));
    p.chained_backup_pos = seq.position;
    kernels::clamp_token(device_token, static_cast<int*>(p.tokens.p), vocab, p.stream);
    auto* pos_slot = static_cast<int*>(p.host_pos_ring->data()) + (p.host_pos_cursor++ & 3u);
    *pos_slot      = int(seq.position);
    CUDA_CHECK(cudaMemcpyAsync(p.position.p, pos_slot, sizeof(int), cudaMemcpyHostToDevice,
                               p.stream));
    const auto t1 = SteadyClock::now();
    p.stat_embed_gather_ns.fetch_add(
        static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()),
        std::memory_order_relaxed);
    p.graphs[0].launch(p.stream);
    const auto t2 = SteadyClock::now();
    p.stat_graph_launch_ns.fetch_add(
        static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count()),
        std::memory_order_relaxed);
    p.stat_graph_launch_calls.fetch_add(1, std::memory_order_relaxed);
    seq.position += 1;
}

void Executor::rollback_chained(std::uint32_t slot) {
    auto& p   = *impl_;
    auto& seq = p.sequences.at(slot);
    CUDA_CHECK(cudaMemcpyAsync(seq.recurrence.p, p.verification_trail.p, seq.recurrence.bytes,
                               cudaMemcpyDeviceToDevice, p.stream));
    seq.position    = p.chained_backup_pos;
    seq.image_floor = std::min(seq.image_floor, seq.position);
}

StepHostTimings Executor::step_host_timings() const noexcept {
    const auto& p = *impl_;
    return StepHostTimings{
        .graph_launch_ns    = p.stat_graph_launch_ns.load(std::memory_order_relaxed),
        .graph_launch_calls = p.stat_graph_launch_calls.load(std::memory_order_relaxed),
        .eager_launch_ns    = p.stat_eager_launch_ns.load(std::memory_order_relaxed),
        .eager_launch_calls = p.stat_eager_launch_calls.load(std::memory_order_relaxed),
        .embed_gather_ns    = p.stat_embed_gather_ns.load(std::memory_order_relaxed),
    };
}

Tensor Executor::logits(std::uint32_t rows) const {
    if (!rows || rows > kMaxLogitRows) {
        throw std::invalid_argument("Invalid Mistral 5 logit rows");
    }
    return Tensor(impl_->logits.p, DType::BF16, {vocab, int(rows)});
}

void Executor::draft(Indices slots, Tokens anchors, std::uint32_t steps, std::span<int> drafts,
                     std::span<float> confidence) {
    impl_->release_held_span();
    for (std::size_t i = 0; i < slots.size(); ++i) {
        impl_->propose(slots[i], anchors[i], int(steps), drafts.data() + i * steps,
                       confidence.data() + i * steps);
    }
}

void Executor::verify(Indices slots, Tokens input, Indices widths) {
    auto& p = *impl_;
    p.release_held_span();
    std::size_t rows = 0;
    for (std::size_t i = 0; i < slots.size(); ++i) {
        auto& s = p.sequences.at(slots[i]);
        if (!widths[i] || widths[i] - 1 > p.options.trail_rows - rows) {
            throw std::logic_error("Mistral 5 verification exceeds the round capacity");
        }
        s.proposed     = widths[i];
        s.trail_offset = rows * s.recurrence.bytes;
        rows += widths[i] - 1;
    }
    p.together(slots, input, widths, true);
}

void Executor::commit(Indices slots, Indices kept) {
    auto& p = *impl_;
    p.release_held_span();
    for (std::size_t i = 0; i < slots.size(); ++i) {
        auto& s                  = p.sequences.at(slots[i]);
        const auto width         = s.proposed;
        const std::uint32_t base = s.position - width, end = base + kept[i];
        // A banned word's hold that begins inside the kept tokens: the state after its first
        // `*at - base` of them.
        const auto at       = std::exchange(s.hold_wanted, std::nullopt);
        const bool inside   = at && *at > base && *at <= end;
        const bool midround = inside && *at < end;
        if (midround) {
            p.copy(p.verification_trail, s.held, s.held.bytes,
                   s.trail_offset + (*at - base - 1) * s.recurrence.bytes);
            s.held_at = *at;
        }
        if (kept[i] < width) {
            if (!kept[i]) { throw std::logic_error("A Mistral 5 round keeps its first token"); }
            s.position = end;
        s.image_floor = std::min(s.image_floor, s.position);
            p.copy(p.verification_trail, s.recurrence, s.recurrence.bytes,
                   s.trail_offset + (kept[i] - 1) * s.recurrence.bytes);
        }
        if (inside && !midround) { p.keep(s); }
        s.proposed = 0;
    }
}

void Executor::hold(std::uint32_t slot, std::uint32_t at) {
    auto& p = *impl_;
    auto& s = p.sequences.at(slot);
    s.held_at.reset();
    s.hold_wanted.reset();
    if (!s.held.p) { return; }
    if (!s.proposed) {
        if (at == s.position) { p.keep(s); }
    } else if (at > s.position - s.proposed && at <= s.position) {
        s.hold_wanted = at;
    }
}

bool Executor::rewind(std::uint32_t slot, std::uint32_t n) {
    if (n == 0) { return true; }
    auto& p = *impl_;
    auto& s = p.sequences.at(slot);
    if (!s.held_at || n > s.position || s.position - n != *s.held_at) { return false; }
    p.copy(s.held, s.recurrence);
    s.position    = *s.held_at;
    s.proposed    = 0;
    s.image_floor = std::min(s.image_floor, s.position);
    return true;
}

std::uint32_t Executor::rewind_reach(std::uint32_t slot, std::uint32_t position) const {
    const auto& p = *impl_;
    const auto& s = p.sequences.at(slot);
    // hold() keeps the state wherever the sequence stands when a hold begins, so a hold may
    // begin at its position or later; an earlier one only where hold() kept it.
    const bool keeps = s.held.p != nullptr && (position >= s.position || s.held_at == position ||
                                               s.hold_wanted == position);
    return keeps ? p.options.max_context : 0;
}

void Executor::snapshot(std::uint32_t slot, Snapshot& at) {
    auto& s     = impl_->sequences.at(slot);
    at.position = s.position;
    impl_->copy(s.recurrence, s.checkpoint);
}

void Executor::restore(std::uint32_t slot, const Snapshot& at) {
    impl_->release_held_span();
    auto& s = impl_->sequences.at(slot);
    impl_->copy(s.checkpoint, s.recurrence);
    s.position    = at.position;
    s.image_floor = std::min(s.image_floor, s.position);
}

std::uint64_t Executor::image_bytes(std::uint32_t at) const {
    return impl_->recurrent_bytes() + impl_->position_bytes() * at;
}

std::uint32_t Executor::take_image_floor(std::uint32_t slot) {
    auto& s = impl_->sequences.at(slot);
    return std::exchange(s.image_floor, s.position);
}

Snapshot Executor::save_image(std::uint32_t slot, const Snapshot* at,
                              std::span<std::byte* const> pages, std::size_t page_bytes,
                              std::size_t first) {
    if (first) { throw std::logic_error("A Mistral 5 image starts at its recurrent state"); }
    impl_->release_held_span();
    auto& s = impl_->sequences.at(slot);
    auto n  = at ? at->position : s.position;
    impl_->image(s, n, at != nullptr, pages, page_bytes, false);
    return {n};
}

void Executor::load_image(std::uint32_t slot, const Snapshot& at, std::span<std::byte* const> pages,
                          std::size_t page_bytes) {
    impl_->release_held_span();
    auto& s = impl_->sequences.at(slot);
    impl_->back(s, at.position);
    impl_->image(s, at.position, false, pages, page_bytes, true);
    s.position    = at.position;
    s.image_floor = at.position;
    s.held_at.reset();
    s.hold_wanted.reset();
}

} // namespace ninfer::models::mistral5
