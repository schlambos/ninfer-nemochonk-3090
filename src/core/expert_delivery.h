#pragma once

#include "core/expert_disk.h"
#include "core/expert_route_bias.h"
#include "core/expert_tier.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer {

struct RankContext;
class RouteTrace;

// A blob is copied without decoding or repacking. File extents concatenate in order.
struct ExpertExtent {
    std::size_t file = 0;
    std::uint64_t offset = 0, bytes = 0;
    // The extent's bytes in ordinary host memory (MaterializedArtifact::locked_bytes): staged copies
    // and the CPU take them from there instead of reading the file. Null: read from the file.
    const std::byte* memory = nullptr;
};
struct ExpertBlob {
    const void* pinned = nullptr;
    // Where a kernel reads `pinned` in place (ExpertDeliveryOptions::copy_kernel): the device
    // address of a registered block, which under WDDM may differ from the host's. Null: `pinned`.
    const void* pinned_device = nullptr;
    // The base of the host allocation `pinned` lies in. Neighbouring pinned blobs of one nonzero
    // region are copied together; a copy never spans two allocations.
    std::uintptr_t pinned_region = 0;
    std::vector<ExpertExtent> extents;
    std::uint64_t bytes = 0;
    // Zero bytes a kernel may read past the blob's end (whole K steps past a row's end decode the
    // following bytes as blocks of the same format, so they must be zeros or that format's data).
    std::uint64_t zero_tail = 0;
    // Immutable file address retained while a movable pin owns this payload.
    std::vector<ExpertExtent> origin;
    void* movable_pin = nullptr;
    // NMR1-compressed payload (core/mxfp4_rans.h): `bytes` raw bytes stored in this many
    // bytes at `pinned` (a host compressed arena) or in `extents` (a sidecar file), decoded
    // on the device into the raw slot a copy would have filled. Zero: stored verbatim.
    std::uint64_t stored_bytes = 0;
    // Inline PAL2-bitmap payload (core/mxfp4_pal2.h): `bytes` raw MXFP4 bytes stored in
    // this many bytes with raw E2M1 nibbles, copied verbatim to VRAM and decoded inline
    // by the CPU/GPU kernels with zero staging buffer or extra kernel launch. 0: not PAL2.
    std::uint64_t pal2_bytes = 0;
    // The stored size of the `origin` payload in the same sense (0: the origin is raw), so
    // an idle pin exchange can hand an arena expert back to its file source exactly.
    std::uint64_t origin_stored = 0;
    // rANS wire version when stored_bytes != 0: 0/1 = NMR1 (S<=24), 2 = NMR2 (S<=192).
    std::uint8_t rans_version = 0;
};
struct ExpertAlias {
    std::size_t blob = 0;
    std::uint64_t offset = 0;
};
struct ExpertDeliveryLayer {
    // [expert][blob]. Aliases describe the projection-major device pointer table.
    std::vector<std::vector<ExpertBlob>> experts;
    std::vector<ExpertAlias> aliases;
};
class CpuSpinPool;

// A family's CPU products of the routed experts a call leaves to the CPU: computed from the
// experts' stored bytes in host memory for the call's inputs that begin() copied to the host, into
// the products the family's second stage adds after await(). They reproduce the GPU's products bit
// for bit, so how a call splits its misses never changes a result.
class ExpertCpuProducts {
public:
    virtual ~ExpertCpuProducts() = default;
    // Whether the CPU computes `layer`'s experts.
    [[nodiscard]] virtual bool supports(std::size_t layer) const = 0;
    struct Work {
        std::size_t layer = 0;
        std::span<const std::int32_t> experts; // the CPU's experts, each listed once
        // blobs[i][b]: blob b of experts[i] in host memory (a disk expert's read for this call).
        std::span<const std::vector<const std::byte*>> blobs;
        std::span<const std::int32_t> ids; // every pair's expert, as begin() received them
        const std::byte* inputs = nullptr; // the device inputs begin() copied, in order
        std::byte* products     = nullptr; // ExpertCpuOptions::product_bytes
        CpuSpinPool* pool       = nullptr; // the service thread and its pinned workers
        // rans[i][b]: the NMR1 stored size of blobs[i][b] when it holds a compressed payload
        // to decode segment by segment (core/mxfp4_rans.h), else 0. Parallel to `blobs`;
        // empty when the delivery has no compressed experts.
        std::span<const std::vector<std::uint32_t>> rans;
        // pal2[i][b]: PAL2-bitmap stored size of blobs[i][b] when inline-encoded, else 0.
        std::span<const std::vector<std::uint32_t>> pal2;
    };

    struct Done {
        // The bytes of the product buffer the pairs used, from its start (at most
        // ExpertCpuOptions::product_bytes): only those reach the device.
        std::size_t bytes   = 0;
        double microseconds = 0; // the products' time
    };

    // Writes the products of the pairs routed to work.experts. Runs on the delivery's service
    // thread, after the call's copies are issued.
    virtual Done compute(const Work& work) = 0;
};

struct ExpertCpuOptions {
    ExpertCpuProducts* products = nullptr; // null: the GPU copies every miss
    std::size_t input_bytes = 0, product_bytes = 0;
    double share = 0;          // the share of a call's missing experts the CPU computes
    bool balance = false;      // instead, the split whose copies and products end soonest
    std::uint32_t threads = 0; // the CPU pool, the service thread included; 0: pool_cpu_count()
    std::uint32_t first_core = 0; // the pool's first physical core (another pool holds those before)
    // A narrow call's CPU-served miss that the CPU already computed at least this many times
    // (2: nominated on the 3rd CPU service) stays on the CPU for the current call and nominates
    // itself for a cost-aware asynchronous background fill on the side stream during a proven
    // end-of-token gap. Also orders equal-pair misses hottest-first by tier count without changing
    // the measured CPU/GPU split count. Counts reset on landing, halve every 128 decode passes,
    // and clear at a prompt's first wide call (not small wide control feeds). 0: off.
    std::uint32_t promote_misses = 0;
    // Maximum extra asynchronous CPU-miss background fills issued per decode token across all
    // layers (0: real zero-issue path).
    std::uint32_t bg_fills_per_token = 1;
    // Maximum bytes copied by asynchronous CPU-miss background fills per decode token (0: off).
    std::uint64_t bg_fill_max_bytes = 8ULL << 20;
    // Post-worker round pacing: avoid inter-layer round copies behind demand-copy calls or while
    // the side stream is busy, and drain ordinary tier rounds preferentially inside proven
    // end-of-token slack without suppressing required work.
    bool pace_rounds = false;
};

// Fixed-size per-blob pinned host swap slot pool for FXS exclusive VRAM<->Host-RAM exchange.
// Each slot holds one expert blob (w1 or w2) in-place within its registered pinned host region.
// Two size classes (normal ~1.54 MiB fitting 100% of w2 and >93% of w1; large = raw size) avoid
// wasting RAM on high-entropy outliers while keeping O(1) zero-fragmentation allocation and
// zero extra host RAM during load-time compaction.
struct FxsHostSlot {
    std::byte* host          = nullptr;
    const void* device_alias = nullptr;
    std::uintptr_t region    = 0;
    std::uint32_t capacity   = 0;
    std::uint8_t size_class  = 0; // 0 = normal, 1 = large
    std::int32_t layer       = -1;
    std::int32_t expert      = -1;
    std::int8_t blob         = -1;
};

struct FxsHostPool {
    std::uint32_t normal_bytes = 0;
    std::uint32_t large_bytes  = 0;
    std::vector<FxsHostSlot> slots;
    std::vector<std::int32_t> free_slots[2];
};

struct ExpertDeliveryOptions {
    std::uint32_t pair_capacity = 0;
    // The experts a token routes through a layer: a decode pass's routes, the scale of a routing
    // profile's and a prompt's counts in the tier (ExpertTier::steady). 0: a profile and a prompt
    // place experts only into free slots and leave the counts to the decode.
    std::uint32_t top_k = 0;
    // Persistent cache only; the layer banks are separate. Both explicit and automatic cache keep
    // keep_free_bytes free after physical allocation rounding.
    std::optional<std::uint64_t> cache_bytes;
    std::uint64_t keep_free_bytes = 512ULL << 20;
    // prime(): a profile expert placed in a slot that has no copy in host memory (the pinned block
    // left it to this cache) keeps the slot: the tier never takes it as a victim.
    bool lock_primed = false;
    // FXS exclusive VRAM<->Host-RAM swap with zero-lock SLRU residency across persistent + lent
    // VRAM slots. Requires `fxs_host` (carved from the pinned host blocks) and `!lock_primed`.
    bool fxs = false;
    // Encode SSD->VRAM admissions on-the-fly into PAL1-2level so VRAM and Host RAM share one
    // uniform compressed wire format and compact VRAM slot stride.
    bool fxs_pal1_vram = false;
    // Asynchronous FXS background promotion budget per decode token at end-of-token slack
    // (AW1 e336bd3ec cost/slack-gated pattern adapted to FXS). 0 disables background fills.
    std::uint32_t fxs_bg_fills_per_token = 6;
    std::uint64_t fxs_bg_fill_max_bytes  = 24ULL << 20;
    FxsHostPool* fxs_host = nullptr;
    // What else the owner placed on the device, for an error that finds it short: "12,288 MiB of
    // weights, 9,216 MiB of attention caches for 393,216 positions".
    std::string residents;
    // Disk only: the two pinned halves that reads of the artifact's files fill while the other's
    // copies run. Mistral 5 Nano with disk experts, the file in the page cache and no drafts
    // reached the first token of 4,096 and 64,000 tokens in 1.87-1.88 and 9.23-9.25 s with 16 MiB
    // against 2.03-2.05 and 9.39-9.40 s with 128 MiB on an RTX 4090 (i9-13900KF), and in 0.97-1.03
    // and 6.28-6.35 s against 1.33-1.77 and 6.66-6.70 s on an RTX 5090 (Ryzen 9 9950X3D); 8 and 32
    // MiB were slower on the RTX 4090, 4 and 2 MiB on the RTX 5090, decode the same; an RTX 3090 (EPYC
    // 7B12) took 2.46-2.49 and 18.94-18.97 s against 2.89-3.06 and 19.13-19.44 s (2.34-2.37 and
    // 18.73-18.78 s with 8 MiB).
    std::uint64_t staging_bytes = 16ULL << 20;
    // Disk only: the two halves of the direct path's device window (core/expert_direct.h).
    std::uint64_t direct_bytes = 128ULL << 20;
    // Disk only: a drive mirror and the direct path (core/expert_disk.h).
    ExpertDiskReads disk{};
    // Whole-layer device windows that hold the experts the cache does not. Two let the next layer
    // of a wide call (a prompt chunk, a wide verification) arrive while the current one computes;
    // one halves their memory and gives that up. Two fall back to one when memory is short.
    std::uint32_t banks = 2;
    // Between wide calls the banks serve as cache slots: once two narrow passes have run without a
    // wide call, each bank holds whole slots for the narrow calls' misses the tier does not admit,
    // and the next wide call takes its bank back.
    bool lend_banks = true;
    // A secondary device tier of NMR1-compressed experts beside the raw cache, at most this
    // many bytes of it: misses it holds decode on the device instead of crossing the bus.
    // Its entries are never a sole copy, and shrink_cache gives its memory back first.
    // Zero (default): no compressed tier.
    std::uint64_t rans_vram_bytes = 0;
    bool suspendable = false; // existing VmmRegion allocations, fixed virtual addresses
    // The cache reserves addresses for every expert and backs only the slots it has, so its owner
    // can give slots back to memory that grows (shrink_cache) and take them again (grow_cache).
    // Needs CUDA virtual memory management.
    bool elastic = false;
    // Which experts the cache holds once it is full (core/expert_tier.h), a pool per slot size.
    ExpertTierOptions tier{};
    ExpertCpuOptions cpu{};
    // Whether the calls' copies and their post work's run as kernel launches on the delivery's copy
    // streams that read their sources in place (core/mapped_host_copy.h, SegmentCopies) instead of
    // the copy engine. Where a device's copies queue behind one another (serialized_copy_queue),
    // a copy-engine copy could wait behind the copies a replayed graph queued after a layer's
    // device-side wait for the call, and the wait would never end. Unset:
    // copy_kernel_default(device_waits).
    std::optional<bool> copy_kernel;
    // Whether a replayed CUDA Graph may wait on the device for the calls (the owner captures
    // graphs); without, only the host waits for them.
    bool device_waits = true;
    std::shared_ptr<RouteTrace> trace;
};
// ExpertDeliveryOptions::residents from what the owner placed on the device: its share of the
// weights and, where the owner sizes them before the delivery, its attention caches and workspace
// (0 leaves one out).
[[nodiscard]] std::string expert_residents(std::uint64_t weight_bytes, std::uint64_t cache_bytes = 0,
                                           std::uint64_t workspace_bytes = 0);

struct ExpertDeliveryStats {
    std::uint64_t requests = 0, routes = 0, hits = 0, misses = 0, evictions = 0;
    std::uint64_t pairs = 0, pair_hits = 0, admissions = 0;
    // Missing experts and their pairs the CPU computed.
    std::uint64_t cpu_experts = 0, cpu_pairs = 0;
    // Forced per-call promotions (gpu_least) kept off the CPU (0 under async FXS promotion).
    std::uint64_t cpu_promotions = 0;
    // Asynchronous FXS background promotion observability (AW1 e336bd3ec pattern adapted to FXS).
    std::uint64_t fxs_bg_nominations = 0, fxs_bg_candidates = 0;
    std::uint64_t fxs_bg_issued = 0, fxs_bg_completed = 0, fxs_bg_cancelled = 0;
    std::uint64_t fxs_bg_copied_bytes = 0;
    std::uint64_t fxs_bg_useful_hits = 0, fxs_bg_useful_fills = 0, fxs_bg_unused_evictions = 0;
    std::uint64_t fxs_bg_skip_one_off = 0, fxs_bg_skip_resident = 0, fxs_bg_skip_pending = 0;
    std::uint64_t fxs_bg_skip_duplicate = 0, fxs_bg_skip_unprofitable = 0;
    std::uint64_t fxs_bg_skip_busy_victim = 0, fxs_bg_skip_rounds_busy = 0;
    std::uint64_t fxs_bg_skip_no_slack = 0, fxs_bg_skip_budget = 0, fxs_bg_skip_no_host_slot = 0;
    // Separated cache admissions and H2D bytes: demand misses, ordinary tier rounds, and
    // asynchronous CPU-miss background fills.
    std::uint64_t demand_admissions = 0, round_admissions = 0, round_issued = 0;
    std::uint64_t demand_copied_bytes = 0, round_copied_bytes = 0, cpu_bg_copied_bytes = 0;
    // Asynchronous CPU-miss background fill observability (nominations distinct from admissions).
    std::uint64_t cpu_bg_nominations = 0, cpu_bg_candidates = 0;
    std::uint64_t cpu_bg_issued = 0, cpu_bg_completed = 0, cpu_bg_cancelled = 0;
    std::uint64_t cpu_bg_skip_one_off = 0, cpu_bg_skip_resident = 0, cpu_bg_skip_pending = 0;
    std::uint64_t cpu_bg_skip_lent = 0, cpu_bg_skip_duplicate = 0, cpu_bg_skip_unprofitable = 0;
    std::uint64_t cpu_bg_skip_busy_victim = 0, cpu_bg_skip_rounds_busy = 0;
    std::uint64_t cpu_bg_skip_no_slack = 0, cpu_bg_skip_budget = 0;
    std::uint64_t cpu_bg_useful_hits = 0, cpu_bg_useful_fills = 0, cpu_bg_unused_evictions = 0;
    // Misses found already present in a layer bank (a prefetched layer, a repeated wide call).
    std::uint64_t bank_reuses = 0, prefetched_layers = 0;
    // Misses that entered a slot of a lent bank, and experts that left one (for another miss, or
    // because a wide call took the bank back).
    std::uint64_t lent_admissions = 0, lent_evictions = 0;
    // Host-to-device expert bytes (misses, rounds, bg fills, prefetches); device copies from bank.
    std::uint64_t read_bytes = 0, copied_bytes = 0, promoted_bytes = 0;
    // Wide bank fills: exits per call, batches per planned layer (landed at handoff).
    std::uint64_t ahead_asked = 0, ahead_same_layer = 0, ahead_completed = 0, ahead_empty = 0;
    std::uint64_t ahead_needed = 0, ahead_issued = 0, ahead_landed = 0;
    // Eager await after prior GPU work finishes; graph replay has no host wait.
    std::uint64_t bank_wait_ns = 0;
    std::uint64_t ram_miss_count = 0, file_miss_count = 0, miss_read_bytes = 0;
    std::uint64_t fxs_swaps = 0, fxs_d2h_bytes = 0;
    float tier_cost_ratio = 1;
    // Latest live ExpertSplit fitted lines and measured end-of-token gap (snapshots, not summed).
    double split_copy_a_us = 0, split_copy_b_us_per_mb = 0;
    double split_cpu_a_us = 0, split_cpu_b_us_per_mb = 0;
    double split_copy_1exp_us = 0, split_cpu_1exp_us = 0;
    double eot_gap_us = 0;
    double service_seconds = 0, serve_seconds = 0, post_seconds = 0;
};
// Counters accumulated after `start` (startup warm-up work excluded from request statistics).
[[nodiscard]] inline ExpertDeliveryStats operator-(ExpertDeliveryStats now,
                                                   const ExpertDeliveryStats& start) noexcept {
    now.requests -= start.requests;
    now.routes -= start.routes;
    now.hits -= start.hits;
    now.misses -= start.misses;
    now.evictions -= start.evictions;
    now.pairs -= start.pairs;
    now.pair_hits -= start.pair_hits;
    now.admissions -= start.admissions;
    now.cpu_experts -= start.cpu_experts;
    now.cpu_pairs -= start.cpu_pairs;
    now.cpu_promotions -= start.cpu_promotions;
    now.fxs_bg_nominations -= start.fxs_bg_nominations;
    now.fxs_bg_candidates -= start.fxs_bg_candidates;
    now.fxs_bg_issued -= start.fxs_bg_issued;
    now.fxs_bg_completed -= start.fxs_bg_completed;
    now.fxs_bg_cancelled -= start.fxs_bg_cancelled;
    now.fxs_bg_copied_bytes -= start.fxs_bg_copied_bytes;
    now.fxs_bg_useful_hits -= start.fxs_bg_useful_hits;
    now.fxs_bg_useful_fills -= start.fxs_bg_useful_fills;
    now.fxs_bg_unused_evictions -= start.fxs_bg_unused_evictions;
    now.fxs_bg_skip_one_off -= start.fxs_bg_skip_one_off;
    now.fxs_bg_skip_resident -= start.fxs_bg_skip_resident;
    now.fxs_bg_skip_pending -= start.fxs_bg_skip_pending;
    now.fxs_bg_skip_duplicate -= start.fxs_bg_skip_duplicate;
    now.fxs_bg_skip_unprofitable -= start.fxs_bg_skip_unprofitable;
    now.fxs_bg_skip_busy_victim -= start.fxs_bg_skip_busy_victim;
    now.fxs_bg_skip_rounds_busy -= start.fxs_bg_skip_rounds_busy;
    now.fxs_bg_skip_no_slack -= start.fxs_bg_skip_no_slack;
    now.fxs_bg_skip_budget -= start.fxs_bg_skip_budget;
    now.fxs_bg_skip_no_host_slot -= start.fxs_bg_skip_no_host_slot;
    now.demand_admissions -= start.demand_admissions;
    now.round_admissions -= start.round_admissions;
    now.round_issued -= start.round_issued;
    now.demand_copied_bytes -= start.demand_copied_bytes;
    now.round_copied_bytes -= start.round_copied_bytes;
    now.cpu_bg_copied_bytes -= start.cpu_bg_copied_bytes;
    now.cpu_bg_nominations -= start.cpu_bg_nominations;
    now.cpu_bg_candidates -= start.cpu_bg_candidates;
    now.cpu_bg_issued -= start.cpu_bg_issued;
    now.cpu_bg_completed -= start.cpu_bg_completed;
    now.cpu_bg_cancelled -= start.cpu_bg_cancelled;
    now.cpu_bg_skip_one_off -= start.cpu_bg_skip_one_off;
    now.cpu_bg_skip_resident -= start.cpu_bg_skip_resident;
    now.cpu_bg_skip_pending -= start.cpu_bg_skip_pending;
    now.cpu_bg_skip_lent -= start.cpu_bg_skip_lent;
    now.cpu_bg_skip_duplicate -= start.cpu_bg_skip_duplicate;
    now.cpu_bg_skip_unprofitable -= start.cpu_bg_skip_unprofitable;
    now.cpu_bg_skip_busy_victim -= start.cpu_bg_skip_busy_victim;
    now.cpu_bg_skip_rounds_busy -= start.cpu_bg_skip_rounds_busy;
    now.cpu_bg_skip_no_slack -= start.cpu_bg_skip_no_slack;
    now.cpu_bg_skip_budget -= start.cpu_bg_skip_budget;
    now.cpu_bg_useful_hits -= start.cpu_bg_useful_hits;
    now.cpu_bg_useful_fills -= start.cpu_bg_useful_fills;
    now.cpu_bg_unused_evictions -= start.cpu_bg_unused_evictions;
    now.bank_reuses -= start.bank_reuses;
    now.prefetched_layers -= start.prefetched_layers;
    now.lent_admissions -= start.lent_admissions;
    now.lent_evictions -= start.lent_evictions;
    now.read_bytes -= start.read_bytes;
    now.ram_miss_count -= start.ram_miss_count;
    now.file_miss_count -= start.file_miss_count;
    now.miss_read_bytes -= start.miss_read_bytes;
    now.fxs_swaps -= start.fxs_swaps;
    now.fxs_d2h_bytes -= start.fxs_d2h_bytes;
    now.copied_bytes -= start.copied_bytes;
    now.promoted_bytes -= start.promoted_bytes;
    now.ahead_asked -= start.ahead_asked;
    now.ahead_same_layer -= start.ahead_same_layer;
    now.ahead_completed -= start.ahead_completed;
    now.ahead_empty -= start.ahead_empty;
    now.ahead_needed -= start.ahead_needed;
    now.ahead_issued -= start.ahead_issued;
    now.ahead_landed -= start.ahead_landed;
    now.bank_wait_ns -= start.bank_wait_ns;
    now.service_seconds -= start.service_seconds;
    now.serve_seconds -= start.serve_seconds;
    now.post_seconds -= start.post_seconds;
    return now;
}
// Sum over ranks.
[[nodiscard]] inline ExpertDeliveryStats operator+(ExpertDeliveryStats a,
                                                   const ExpertDeliveryStats& b) noexcept {
    a.requests += b.requests;
    a.routes += b.routes;
    a.hits += b.hits;
    a.misses += b.misses;
    a.evictions += b.evictions;
    a.pairs += b.pairs;
    a.pair_hits += b.pair_hits;
    a.admissions += b.admissions;
    a.cpu_experts += b.cpu_experts;
    a.cpu_pairs += b.cpu_pairs;
    a.cpu_promotions += b.cpu_promotions;
    a.fxs_bg_nominations += b.fxs_bg_nominations;
    a.fxs_bg_candidates += b.fxs_bg_candidates;
    a.fxs_bg_issued += b.fxs_bg_issued;
    a.fxs_bg_completed += b.fxs_bg_completed;
    a.fxs_bg_cancelled += b.fxs_bg_cancelled;
    a.fxs_bg_copied_bytes += b.fxs_bg_copied_bytes;
    a.fxs_bg_useful_hits += b.fxs_bg_useful_hits;
    a.fxs_bg_useful_fills += b.fxs_bg_useful_fills;
    a.fxs_bg_unused_evictions += b.fxs_bg_unused_evictions;
    a.fxs_bg_skip_one_off += b.fxs_bg_skip_one_off;
    a.fxs_bg_skip_resident += b.fxs_bg_skip_resident;
    a.fxs_bg_skip_pending += b.fxs_bg_skip_pending;
    a.fxs_bg_skip_duplicate += b.fxs_bg_skip_duplicate;
    a.fxs_bg_skip_unprofitable += b.fxs_bg_skip_unprofitable;
    a.fxs_bg_skip_busy_victim += b.fxs_bg_skip_busy_victim;
    a.fxs_bg_skip_rounds_busy += b.fxs_bg_skip_rounds_busy;
    a.fxs_bg_skip_no_slack += b.fxs_bg_skip_no_slack;
    a.fxs_bg_skip_budget += b.fxs_bg_skip_budget;
    a.fxs_bg_skip_no_host_slot += b.fxs_bg_skip_no_host_slot;
    a.demand_admissions += b.demand_admissions;
    a.round_admissions += b.round_admissions;
    a.round_issued += b.round_issued;
    a.demand_copied_bytes += b.demand_copied_bytes;
    a.round_copied_bytes += b.round_copied_bytes;
    a.cpu_bg_copied_bytes += b.cpu_bg_copied_bytes;
    a.cpu_bg_nominations += b.cpu_bg_nominations;
    a.cpu_bg_candidates += b.cpu_bg_candidates;
    a.cpu_bg_issued += b.cpu_bg_issued;
    a.cpu_bg_completed += b.cpu_bg_completed;
    a.cpu_bg_cancelled += b.cpu_bg_cancelled;
    a.cpu_bg_skip_one_off += b.cpu_bg_skip_one_off;
    a.cpu_bg_skip_resident += b.cpu_bg_skip_resident;
    a.cpu_bg_skip_pending += b.cpu_bg_skip_pending;
    a.cpu_bg_skip_lent += b.cpu_bg_skip_lent;
    a.cpu_bg_skip_duplicate += b.cpu_bg_skip_duplicate;
    a.cpu_bg_skip_unprofitable += b.cpu_bg_skip_unprofitable;
    a.cpu_bg_skip_busy_victim += b.cpu_bg_skip_busy_victim;
    a.cpu_bg_skip_rounds_busy += b.cpu_bg_skip_rounds_busy;
    a.cpu_bg_skip_no_slack += b.cpu_bg_skip_no_slack;
    a.cpu_bg_skip_budget += b.cpu_bg_skip_budget;
    a.cpu_bg_useful_hits += b.cpu_bg_useful_hits;
    a.cpu_bg_useful_fills += b.cpu_bg_useful_fills;
    a.cpu_bg_unused_evictions += b.cpu_bg_unused_evictions;
    a.bank_reuses += b.bank_reuses;
    a.prefetched_layers += b.prefetched_layers;
    a.lent_admissions += b.lent_admissions;
    a.lent_evictions += b.lent_evictions;
    a.read_bytes += b.read_bytes;
    a.ram_miss_count += b.ram_miss_count;
    a.file_miss_count += b.file_miss_count;
    a.miss_read_bytes += b.miss_read_bytes;
    a.fxs_swaps += b.fxs_swaps;
    a.fxs_d2h_bytes += b.fxs_d2h_bytes;
    if (b.requests) {
        a.tier_cost_ratio = b.tier_cost_ratio;
        if (b.split_copy_b_us_per_mb > 0) {
            a.split_copy_a_us        = b.split_copy_a_us;
            a.split_copy_b_us_per_mb = b.split_copy_b_us_per_mb;
            a.split_cpu_a_us         = b.split_cpu_a_us;
            a.split_cpu_b_us_per_mb  = b.split_cpu_b_us_per_mb;
            a.split_copy_1exp_us     = b.split_copy_1exp_us;
            a.split_cpu_1exp_us      = b.split_cpu_1exp_us;
        }
        if (b.eot_gap_us > 0) { a.eot_gap_us = b.eot_gap_us; }
    }
    a.copied_bytes += b.copied_bytes;
    a.promoted_bytes += b.promoted_bytes;
    a.ahead_asked += b.ahead_asked;
    a.ahead_same_layer += b.ahead_same_layer;
    a.ahead_completed += b.ahead_completed;
    a.ahead_empty += b.ahead_empty;
    a.ahead_needed += b.ahead_needed;
    a.ahead_issued += b.ahead_issued;
    a.ahead_landed += b.ahead_landed;
    a.bank_wait_ns += b.bank_wait_ns;
    a.service_seconds += b.service_seconds;
    a.serve_seconds += b.serve_seconds;
    a.post_seconds += b.post_seconds;
    return a;
}
struct ExpertDeliveryMemory {
    std::uint64_t cache_bytes = 0, bank_bytes = 0, metadata_bytes = 0, pinned_bytes = 0;
    // The compressed tier's mapped bytes and how many blobs it holds, and the NMR1 decode
    // staging arenas' bytes (in metadata_bytes as well).
    std::uint64_t compressed_bytes = 0, rans_staging_bytes = 0;
    // Blobs held, experts with both blobs held, and of those the experts with no host
    // copy (the tier is their only off-NVMe home beside a device slot).
    std::uint32_t compressed_blobs = 0, compressed_experts = 0, compressed_unique = 0;
    // Physical granules containing primed experts locked against eviction, and their slot count.
    std::uint64_t locked_bytes = 0;
    // lent_slots: the slots the lent banks hold now (ExpertDeliveryOptions::lend_banks).
    // fxs_bg_pending: reserved or in-flight asynchronous FXS background fills now.
    // bg_pending: in-flight or reserved asynchronous CPU-miss background fills now.
    std::uint32_t cache_slots = 0, banks = 0, lent_slots = 0, locked_slots = 0;
    std::uint32_t fxs_bg_pending = 0, bg_pending = 0;
};

// One Program, rank and serial compute stream. Sources outlive this object. All device addresses
// stay fixed until destruction. The caller drains graph users before destroying their graphs.
//
// The cache's slots form pools, one for the layers whose experts need the same room (each blob's
// largest bytes and tail): every layer holds about as many slots as any other whatever its
// experts' size, and an expert enters only a slot of its own pool.
//
// Each call splits its routes into experts the persistent cache holds and the rest. A call that
// comes with the CPU's operands (decode, verification) leaves a share of its missing experts to the
// CPU when the family computes them there (ExpertCpuOptions): those cross no bus and take no slot.
// A narrow call's other misses enter a free cache slot, else the slot of the coldest expert the
// call does not route when the expert tier admits them, else a layer bank. The tier counts the narrow calls' routes; a call to a layer
// below the last narrow call's ends a pass, and every few passes a round swaps the most routed
// experts the cache lacks into the slots of the least routed ones, copied on a side stream a few
// at a time after the calls' own work, each candidate's entries moved once its copy has landed.
// A wide call (half the layer's experts or more: a prompt chunk, a decode round of many requests)
// brings its misses into a layer bank, laid out like a resident bank (expert e of blob b at a fixed
// stride) with one copy per run of consecutive experts (repeated wide calls to one layer, a prompt
// span's chunks, fill only what its bank lacks). One without the CPU's operands starts the bank of
// the other layer whose wide call followed its last wide call (narrow calls between prompts do not
// change that order); one with them leaves the next layer's misses to the CPU and the bus by the
// measured split instead of bringing in the whole layer. A wide call promotes its most routed experts
// from the bank by device copies: into free cache slots up to the layer's share, then, with top_k,
// into the slots of colder experts under the tier's rule, its routes joining the tier's counts
// scaled down to the decode's steady sum (ExpertTier::prompt). A prompt so places the cache its
// reply starts with, and a long one never outweighs the reply's own routes.
// While only narrow calls run, the banks are lent to the cache (ExpertDeliveryOptions::lend_banks):
// a narrow call's miss that no cache slot takes enters a free slot of a lent bank, else the slot of
// its least routed expert the call does not route, and stays there for later calls. A round
// candidate that a narrow call routes from a lent slot moves to its cache slot only at a later call,
// so no miss of the call takes the slot its cached pairs read. A wide call treats the lent slots as
// misses and takes back the bank it fills. A call that routes every expert without CPU
// operands also takes back the second bank when a previous pass identified the next layer.
class ExpertDelivery {
public:
    ExpertDelivery(const RankContext& rank, std::vector<std::filesystem::path> files,
                   std::vector<ExpertDeliveryLayer> layers, ExpertDeliveryOptions options);
    ~ExpertDelivery();
    ExpertDelivery(const ExpertDelivery&) = delete;
    ExpertDelivery& operator=(const ExpertDelivery&) = delete;

    // The call's cached and missing sets on the device: per pair, its expert or -1 when the pair
    // lies in the other set, and as lists of experts (their count, then the experts ascending).
    struct Call {
        const std::int32_t* cached_ids      = nullptr;
        const std::int32_t* missing_ids     = nullptr;
        const std::int32_t* cached_experts  = nullptr;
        const std::int32_t* missing_experts = nullptr;
        // With a CPU share, after await(): the CPU's products (ExpertCpuOptions::product_bytes),
        // valid when *cpu is nonzero.
        const void* products = nullptr;
        const std::int32_t* cpu = nullptr;
    };
    struct Input {
        const void* data = nullptr;
        std::size_t bytes = 0;
    };

    // Capturable. The next begin must follow every consumer of the preceding call on stream, and
    // every begin needs its await. Cached pairs can run immediately. Missing pairs run only after
    // await(); with a CPU share they exclude the CPU's pairs, whose products the family adds then.
    // Neither set drops or renormalizes routes; an expert's pairs all fall in one set. `inputs`
    // (device ranges, ExpertCpuOptions::input_bytes in all) reach the CPU's products; a call
    // without them leaves nothing to the CPU (call.products and call.cpu stay null).
    [[nodiscard]] Call begin(std::size_t layer, const std::int32_t* ids, std::uint32_t pairs,
                             cudaStream_t stream, std::span<const Input> inputs = {});
    void await(cudaStream_t stream);
    // Projection-major [aliases][experts], including aliases into the same blob.
    [[nodiscard]] const void* const* tables(std::size_t layer) const;
    // Optional device bitmask [blob][ceil(experts/32)] marking VRAM-held experts stored as
    // PAL2-bitmap (1 = PAL2, 0 = raw). Null when the delivery holds no PAL2 blobs.
    [[nodiscard]] const std::uint32_t* pal2_mask(std::size_t layer) const;
    // The route bias `bias` toward layer `layer`'s experts in the cache or a lent bank (alias 0 of
    // tables(layer)). A narrow call reads a lent expert as cached; a wide one copies it again.
    [[nodiscard]] ExpertRouteBias route_bias(std::size_t layer, float bias) const;
    // Whether every entry of alias `alias` in tables(layer) is a multiple of `bytes` (a power of
    // two up to 256). Cache slots, lent slots and layer banks start at 256-byte boundaries, so the
    // alias's offset and the bank stride of its blob decide.
    [[nodiscard]] bool alias_aligned(std::size_t layer, std::size_t alias,
                                     std::uint64_t bytes) const;
    void check() const;
    // Drain before suspend. Invalidate preserves allocations and graph addresses for restore.
    void drain();
    void prompt_phase(bool active);
    std::size_t idle_rebalance();
    void invalidate();
    void release_device_backing(); // drain first, then release every transport device allocation
    void restore_device_backing(); // map at the same addresses and invalidate residency
    [[nodiscard]] std::uint64_t state_backing_bytes() const noexcept;
    [[nodiscard]] ExpertDeliveryStats stats() const;
    [[nodiscard]] ExpertDeliveryMemory memory() const noexcept;
    // Once warm-up is done, before the first request: empties the cache, forgets the routes the
    // tier and the totals learned, and fills the slots with the most routed (layer, expert) pairs
    // of `profile` ([layer][expert], a routing profile of these layers) over every layer; with
    // top_k, the profile also seeds the tier's counts (ExpertTier::seed). An explicit full
    // preload keeps its tables and slots across prime so captured resident calls stay valid.
    void prime(const std::vector<std::vector<std::uint64_t>>* profile);
    // If every expert of every layer fits in the non-elastic persistent cache, preloads all of
    // them until invalidation or release. An insufficient cache is left untouched. Call only
    // between passes, before capturing a graph that bypasses the service.
    bool preload_all();
    // Null ranks own no experts. Join every worker before propagating any load error.
    static void preload_ranks(std::span<ExpertDelivery* const> ranks);
    [[nodiscard]] bool fully_resident() const noexcept;
    // Every route the narrow calls took through each layer's experts since prime().
    [[nodiscard]] std::vector<std::vector<std::uint64_t>> totals() const;
    // With a CPU share: its threads and vector backend, e.g. "15 pinned threads"; else empty.
    [[nodiscard]] std::string cpu_description() const;

    // An elastic cache (ExpertDeliveryOptions::elastic), after the compute stream's last call:
    // shrink_cache gives at least `bytes` of whole granules back to the device, or every slot when
    // the cache has fewer, from the pools whose layers hold the most slots each, keeping each
    // pool's most routed experts (moved into its remaining slots when they sat past them);
    // grow_cache takes free device memory, beyond keep_free_bytes, for empty slots, to the pools
    // whose layers hold the fewest. Both return the device bytes they freed or took. Graphs stay
    // valid.
    std::uint64_t shrink_cache(std::uint64_t bytes);
    std::uint64_t grow_cache();
    // The free device memory grow_cache leaves (ExpertDeliveryOptions::keep_free_bytes).
    void set_keep_free_bytes(std::uint64_t bytes);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer
