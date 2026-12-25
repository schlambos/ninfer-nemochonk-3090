#pragma once

// Dynamic pinned-RAM S3-FIFO expert cache (HostTier) with multi-size-class pools.
// Ported and adapted from chonk.cpp (donor-v242: new/src/chonk/host-tier.{h,cpp}, MIT)
// for NInfer's multi-blob ExpertDelivery layout with zero-copy 4 KiB-aligned O_DIRECT
// staging and zero D2H traffic.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninfer {

struct HostExpertCacheStats {
    std::uint64_t hits         = 0;
    std::uint64_t misses       = 0;
    std::uint64_t inserts      = 0;
    std::uint64_t evictions    = 0;
    std::uint64_t ghost_hits   = 0;
    std::uint64_t slots_total  = 0;
    std::uint64_t slots_used   = 0;
    std::uint64_t pinned_bytes = 0;
};

class HostExpertCache {
public:
    static constexpr std::size_t kMaxBlobs    = 4;
    static constexpr std::size_t kDirectAlign = 4096;

    // Multi-size-class constructor: each layer supplies its raw blob sizes.
    // Layers with identical aligned blob-size tuples share an S3-FIFO pool;
    // budget_bytes is split across pools proportionally to (layers_in_pool * slot_bytes).
    HostExpertCache(std::uint64_t budget_bytes, std::size_t max_experts,
                    std::span<const std::vector<std::uint64_t>> layer_blob_bytes);

    // Uniform constructor (single size class across all layers).
    HostExpertCache(std::uint64_t budget_bytes, std::size_t num_layers, std::size_t max_experts,
                    std::span<const std::uint64_t> blob_bytes);

    ~HostExpertCache();
    HostExpertCache(const HostExpertCache&)            = delete;
    HostExpertCache& operator=(const HostExpertCache&) = delete;

    [[nodiscard]] std::size_t capacity() const noexcept;
    [[nodiscard]] std::size_t pool_count() const noexcept;
    [[nodiscard]] std::uint64_t pinned_bytes() const noexcept;
    [[nodiscard]] bool has_free(std::size_t layer) const noexcept;
    [[nodiscard]] std::size_t blob_cap(std::int32_t slot, std::size_t blob_idx) const noexcept;
    [[nodiscard]] bool contains(std::size_t layer, std::int32_t expert) const noexcept;

    void begin_epoch() noexcept;
    void pin_for_rounds(std::int32_t slot) noexcept;
    void release_round_pins() noexcept;

    [[nodiscard]] std::int32_t lookup(std::size_t layer, std::int32_t expert,
                                      bool count_stats = true) noexcept;
    [[nodiscard]] const std::byte* blob_data(std::int32_t slot,
                                             std::size_t blob_idx) const noexcept;

    [[nodiscard]] std::int32_t stage_begin(std::size_t layer, std::int32_t expert,
                                           std::span<const std::uint32_t> prefixes);
    [[nodiscard]] std::uint8_t* stage_buf(std::int32_t slot, std::size_t blob_idx) noexcept;
    void stage_commit(std::int32_t slot, bool force_main = false) noexcept;
    void stage_abort(std::int32_t slot) noexcept;

    void release_to_vram(std::size_t layer, std::int32_t expert) noexcept;
    void clear() noexcept;
    [[nodiscard]] HostExpertCacheStats stats() const noexcept;

private:
    struct Pool;
    std::vector<std::unique_ptr<Pool>> pools_;
    std::vector<std::uint8_t> layer_pool_;
    std::size_t total_capacity_ = 0;
    std::uint64_t pinned_bytes_ = 0;

    static constexpr std::int32_t encode_handle(std::size_t pi, std::int32_t local) noexcept {
        return static_cast<std::int32_t>((pi << 24) | static_cast<std::size_t>(local));
    }
    static constexpr std::size_t decode_pool(std::int32_t handle) noexcept {
        return static_cast<std::size_t>(handle >> 24);
    }
    static constexpr std::int32_t decode_local(std::int32_t handle) noexcept {
        return handle & 0x00FFFFFF;
    }
};

} // namespace ninfer
