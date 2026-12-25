#pragma once

// Dynamic pinned-RAM MoE expert cache using S3-FIFO eviction (Yang et al., SOSP 2023),
// adapted from V3sr chonk.cpp HostTier (commit 5385768b1498e325167026d9a91bfeb3db36595c, MIT).
//
// Zero D2H PCIe traffic: on any NVMe SSD miss during narrow decode/verify, the expert is read
// directly via zero-copy 4096-byte-aligned O_DIRECT into a dynamic pinned RAM slot and DMAd H2D
// straight from that slot. Wide prefills read hits from this cache without polluting it.

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer {

struct HostExpertCacheStats {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t inserts = 0;
    std::uint64_t evictions = 0;
    std::uint64_t ghost_hits = 0;
    std::uint64_t slots_total = 0;
    std::uint64_t slots_used = 0;
    std::uint64_t pinned_bytes = 0;
};

class HostExpertCache {
public:
    static constexpr std::size_t kDirectAlign = 4096;
    static constexpr std::size_t kMaxBlobs = 4;

    // Allocates up to `budget_bytes` of chunked CUDA pinned host memory sliced into uniform
    // per-expert slots. Each blob sub-slot is 4096-byte aligned with >=8192 extra bytes so
    // arbitrary file offsets land in-place with zero-copy O_DIRECT.
    HostExpertCache(std::uint64_t budget_bytes, std::size_t num_layers, std::size_t max_experts,
                    std::span<const std::uint64_t> max_blob_bytes);
    ~HostExpertCache();

    HostExpertCache(const HostExpertCache&) = delete;
    HostExpertCache& operator=(const HostExpertCache&) = delete;

    [[nodiscard]] std::size_t capacity() const noexcept { return slots_.size(); }
    [[nodiscard]] std::size_t blobs() const noexcept { return blob_count_; }
    [[nodiscard]] std::uint64_t pinned_bytes() const noexcept { return pinned_bytes_; }
    [[nodiscard]] std::size_t blob_cap(std::size_t b) const noexcept { return blob_cap_[b]; }

    // Advance call epoch. Slots touched or staged in the current epoch are protected from eviction.
    void begin_epoch() noexcept { ++cur_epoch_; }

    // Round-stream pin protection: slots referenced by an async rounds copy stay un-evictable
    // until release_round_pins() runs after the rounds stream finishes.
    void pin_for_rounds(std::int32_t slot);
    void release_round_pins() noexcept;

    // O(1) residency check without mutating S3-FIFO state.
    [[nodiscard]] bool contains(std::size_t layer, std::int32_t expert) const noexcept;

    // O(1) lookup + touch (bumps S3-FIFO frequency counter and stamps current epoch).
    // Returns slot index >= 0 on hit, -1 on miss.
    [[nodiscard]] std::int32_t lookup(std::size_t layer, std::int32_t expert,
                                      bool count_stats = true) noexcept;

    // Logical blob pointer for a valid slot (includes O_DIRECT head prefix).
    [[nodiscard]] const std::byte* blob_data(std::int32_t slot, std::size_t b) const noexcept;

    // Stage a new expert for zero-copy O_DIRECT read. Allocates/evicts a non-in-flight slot via
    // S3-FIFO. Returns slot index >= 0, or -1 if no evictable slot is available.
    [[nodiscard]] std::int32_t stage_begin(std::size_t layer, std::int32_t expert,
                                           std::span<const std::uint32_t> prefixes);

    // 4096-byte-aligned base buffer for blob `b` of a staged slot (for QueuedFileRead::direct_buf).
    [[nodiscard]] std::uint8_t* stage_buf(std::int32_t slot, std::size_t b) const noexcept;

    // Commit a staged slot once all its blobs have landed from NVMe.
    // `force_main`: place directly into Main FIFO (used for startup profile seeding).
    void stage_commit(std::int32_t slot, bool force_main = false) noexcept;

    // Roll back a staged slot on I/O failure.
    void stage_abort(std::int32_t slot) noexcept;

    // Reset all cached entries (keeps pinned allocations).
    void clear() noexcept;

    [[nodiscard]] HostExpertCacheStats stats() const noexcept;

private:
    static constexpr std::uint8_t kQueueFree  = 0;
    static constexpr std::uint8_t kQueueSmall = 1;
    static constexpr std::uint8_t kQueueMain  = 2;

    struct Slot {
        std::uint8_t* base = nullptr;
        std::int32_t key = -1;
        std::uint32_t prefix[kMaxBlobs]{};
        std::uint64_t epoch = 0;
        std::int32_t prev = -1;
        std::int32_t next = -1;
        std::uint8_t queue_id = kQueueFree;
        std::uint8_t freq = 0;
        bool valid = false;
        bool staging = false;
        bool round_pin = false;
    };

    struct GhostEntry {
        std::int32_t key = -1;
        std::uint64_t seq = 0;
    };

    std::size_t num_layers_ = 0;
    std::size_t max_experts_ = 0;
    std::size_t blob_count_ = 0;
    std::size_t blob_off_[kMaxBlobs]{};
    std::size_t blob_cap_[kMaxBlobs]{};
    std::size_t slot_stride_ = 0;
    std::size_t small_cap_ = 1;
    std::uint64_t pinned_bytes_ = 0;
    std::uint64_t cur_epoch_ = 1;

    std::vector<void*> pinned_chunks_;
    std::vector<Slot> slots_;
    std::vector<std::int32_t> index_; // [num_layers * max_experts] -> slot or -1
    std::vector<std::int32_t> round_pinned_;

    std::int32_t head_[3]{-1, -1, -1};
    std::int32_t tail_[3]{-1, -1, -1};
    std::size_t qcount_[3]{0, 0, 0};

    // Open-addressed Ghost table for S3-FIFO (power-of-two capacity).
    std::vector<GhostEntry> ghost_;
    std::uint64_t ghost_clock_ = 0;
    std::size_t ghost_cap_ = 0;

    std::uint64_t hits_ = 0;
    std::uint64_t misses_ = 0;
    std::uint64_t inserts_ = 0;
    std::uint64_t evictions_ = 0;
    std::uint64_t ghost_hits_ = 0;

    [[nodiscard]] std::int32_t make_key(std::size_t layer, std::int32_t expert) const noexcept {
        return static_cast<std::int32_t>(layer * max_experts_ + static_cast<std::size_t>(expert));
    }
    void q_unlink(std::int32_t s) noexcept;
    void q_push_tail(std::uint8_t q, std::int32_t s) noexcept;
    void ghost_insert(std::int32_t key) noexcept;
    [[nodiscard]] bool ghost_contains(std::int32_t key) const noexcept;
    [[nodiscard]] std::int32_t evict_s3fifo() noexcept;
};

} // namespace ninfer
