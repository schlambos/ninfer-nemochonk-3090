#include "core/host_expert_cache.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace ninfer {
namespace {

std::size_t align_up(std::size_t value, std::size_t to) {
    return (value + to - 1) / to * to;
}

std::size_t next_pow2(std::size_t n) {
    std::size_t p = 64;
    while (p < n && p <= (std::size_t(1) << 28)) { p <<= 1; }
    return p;
}

std::size_t hash_key(std::int32_t key) noexcept {
    std::uint32_t x = static_cast<std::uint32_t>(key);
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return static_cast<std::size_t>(x);
}

} // namespace

HostExpertCache::HostExpertCache(std::uint64_t budget_bytes, std::size_t num_layers,
                                 std::size_t max_experts,
                                 std::span<const std::uint64_t> max_blob_bytes)
    : num_layers_(num_layers), max_experts_(max_experts), blob_count_(max_blob_bytes.size()) {
    if (blob_count_ == 0 || blob_count_ > kMaxBlobs || num_layers_ == 0 || max_experts_ == 0) {
        throw std::invalid_argument("host expert cache: invalid geometry");
    }
    slot_stride_ = 0;
    for (std::size_t b = 0; b < blob_count_; ++b) {
        blob_off_[b] = slot_stride_;
        // +8192 bytes covers arbitrary 4096-byte head prefix + 4096-byte tail round-up for O_DIRECT.
        blob_cap_[b] = align_up(static_cast<std::size_t>(max_blob_bytes[b]) + 2 * kDirectAlign,
                                kDirectAlign);
        slot_stride_ += blob_cap_[b];
    }
    const std::size_t total_keys = num_layers_ * max_experts_;
    index_.assign(total_keys, -1);

    const std::size_t max_possible_slots = static_cast<std::size_t>(budget_bytes / slot_stride_);
    const std::size_t target_slots = std::min(max_possible_slots, total_keys);
    if (target_slots == 0) { return; }

    // Allocate pinned host memory in ~64 MiB chunks (whole numbers of slots) so allocation succeeds
    // smoothly even on fragmented host RAM and stops gracefully at OS pin limits.
    constexpr std::size_t kChunkTarget = 64ULL << 20;
    const std::size_t slots_per_chunk = std::max<std::size_t>(1, kChunkTarget / slot_stride_);
    slots_.reserve(target_slots);

    std::size_t remaining = target_slots;
    while (remaining > 0) {
        const std::size_t take = std::min(remaining, slots_per_chunk);
        const std::size_t chunk_bytes = take * slot_stride_;
        void* ptr = nullptr;
        const cudaError_t err = cudaHostAlloc(&ptr, chunk_bytes, cudaHostAllocDefault);
        if (err != cudaSuccess || ptr == nullptr) {
            cudaGetLastError(); // clear error
            if (take > 1) {
                // Retry once with half chunk size to squeeze remaining pinned headroom.
                const std::size_t half = take / 2;
                const std::size_t half_bytes = half * slot_stride_;
                if (cudaHostAlloc(&ptr, half_bytes, cudaHostAllocDefault) == cudaSuccess &&
                    ptr != nullptr) {
                    pinned_chunks_.push_back(ptr);
                    pinned_bytes_ += half_bytes;
                    auto* base = static_cast<std::uint8_t*>(ptr);
                    for (std::size_t i = 0; i < half; ++i) {
                        Slot s;
                        s.base = base + i * slot_stride_;
                        slots_.push_back(s);
                    }
                    remaining -= half;
                    continue;
                }
                cudaGetLastError();
            }
            break;
        }
        pinned_chunks_.push_back(ptr);
        pinned_bytes_ += chunk_bytes;
        auto* base = static_cast<std::uint8_t*>(ptr);
        for (std::size_t i = 0; i < take; ++i) {
            Slot s;
            s.base = base + i * slot_stride_;
            slots_.push_back(s);
        }
        remaining -= take;
    }

    if (slots_.empty()) { return; }

    // S3-FIFO sizing: 10% Small queue, 90% Main queue, Ghost table = 2x Main capacity (power of 2).
    small_cap_ = std::max<std::size_t>(1, slots_.size() / 10);
    ghost_cap_ = std::max<std::size_t>(16, slots_.size() - small_cap_);
    ghost_.assign(next_pow2(ghost_cap_ * 2), GhostEntry{});

    // Link all slots onto Free queue.
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        q_push_tail(kQueueFree, static_cast<std::int32_t>(i));
    }
}

HostExpertCache::~HostExpertCache() {
    for (void* ptr : pinned_chunks_) {
        if (ptr != nullptr) { cudaFreeHost(ptr); }
    }
}

void HostExpertCache::q_unlink(std::int32_t s) noexcept {
    auto& slot = slots_[static_cast<std::size_t>(s)];
    const std::uint8_t q = slot.queue_id;
    if (slot.prev >= 0) {
        slots_[static_cast<std::size_t>(slot.prev)].next = slot.next;
    } else if (head_[q] == s) {
        head_[q] = slot.next;
    }
    if (slot.next >= 0) {
        slots_[static_cast<std::size_t>(slot.next)].prev = slot.prev;
    } else if (tail_[q] == s) {
        tail_[q] = slot.prev;
    }
    slot.prev = slot.next = -1;
    if (qcount_[q] > 0) { --qcount_[q]; }
}

void HostExpertCache::q_push_tail(std::uint8_t q, std::int32_t s) noexcept {
    auto& slot = slots_[static_cast<std::size_t>(s)];
    slot.queue_id = q;
    slot.prev = tail_[q];
    slot.next = -1;
    if (tail_[q] >= 0) {
        slots_[static_cast<std::size_t>(tail_[q])].next = s;
    } else {
        head_[q] = s;
    }
    tail_[q] = s;
    ++qcount_[q];
}

void HostExpertCache::ghost_insert(std::int32_t key) noexcept {
    if (ghost_.empty() || key < 0) { return; }
    const std::size_t mask = ghost_.size() - 1;
    const std::size_t start = hash_key(key) & mask;
    std::size_t oldest_idx = start;
    std::uint64_t oldest_seq = UINT64_MAX;
    for (std::size_t probe = 0; probe < 8; ++probe) {
        const std::size_t idx = (start + probe) & mask;
        auto& e = ghost_[idx];
        if (e.seq == 0 || e.key == key) {
            e.key = key;
            e.seq = ++ghost_clock_;
            return;
        }
        if (e.seq < oldest_seq) {
            oldest_seq = e.seq;
            oldest_idx = idx;
        }
    }
    ghost_[oldest_idx].key = key;
    ghost_[oldest_idx].seq = ++ghost_clock_;
}

bool HostExpertCache::ghost_contains(std::int32_t key) const noexcept {
    if (ghost_.empty() || key < 0) { return false; }
    const std::size_t mask = ghost_.size() - 1;
    const std::size_t start = hash_key(key) & mask;
    const std::uint64_t min_seq = ghost_clock_ > ghost_cap_ ? (ghost_clock_ - ghost_cap_) : 0;
    for (std::size_t probe = 0; probe < 8; ++probe) {
        const std::size_t idx = (start + probe) & mask;
        const auto& e = ghost_[idx];
        if (e.seq == 0) { return false; }
        if (e.key == key && e.seq > min_seq) { return true; }
    }
    return false;
}

void HostExpertCache::pin_for_rounds(std::int32_t slot) {
    if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size()) { return; }
    auto& s = slots_[static_cast<std::size_t>(slot)];
    if (!s.round_pin) {
        s.round_pin = true;
        round_pinned_.push_back(slot);
    }
}

void HostExpertCache::release_round_pins() noexcept {
    for (const std::int32_t slot : round_pinned_) {
        slots_[static_cast<std::size_t>(slot)].round_pin = false;
    }
    round_pinned_.clear();
}

bool HostExpertCache::contains(std::size_t layer, std::int32_t expert) const noexcept {
    if (slots_.empty() || layer >= num_layers_ || expert < 0 ||
        static_cast<std::size_t>(expert) >= max_experts_) {
        return false;
    }
    const std::int32_t s = index_[static_cast<std::size_t>(make_key(layer, expert))];
    return s >= 0 && slots_[static_cast<std::size_t>(s)].valid;
}

std::int32_t HostExpertCache::lookup(std::size_t layer, std::int32_t expert,
                                     bool count_stats) noexcept {
    if (slots_.empty() || layer >= num_layers_ || expert < 0 ||
        static_cast<std::size_t>(expert) >= max_experts_) {
        if (count_stats) { ++misses_; }
        return -1;
    }
    const std::int32_t s = index_[static_cast<std::size_t>(make_key(layer, expert))];
    if (s < 0) {
        if (count_stats) { ++misses_; }
        return -1;
    }
    auto& slot = slots_[static_cast<std::size_t>(s)];
    if (!slot.valid) {
        if (count_stats) { ++misses_; }
        return -1;
    }
    if (slot.freq < 3) { ++slot.freq; }
    slot.epoch = cur_epoch_;
    if (count_stats) { ++hits_; }
    return s;
}

const std::byte* HostExpertCache::blob_data(std::int32_t slot, std::size_t b) const noexcept {
    const auto& s = slots_[static_cast<std::size_t>(slot)];
    return reinterpret_cast<const std::byte*>(s.base + blob_off_[b] + s.prefix[b]);
}

std::uint8_t* HostExpertCache::stage_buf(std::int32_t slot, std::size_t b) const noexcept {
    const auto& s = slots_[static_cast<std::size_t>(slot)];
    return s.base + blob_off_[b];
}

std::int32_t HostExpertCache::evict_s3fifo() noexcept {
    if (head_[kQueueFree] >= 0) {
        const std::int32_t s = head_[kQueueFree];
        q_unlink(s);
        return s;
    }
    // Helper: check if slot is safe to evict (not touched/staged in current epoch and not pinned).
    auto can_evict = [&](const Slot& sl) noexcept {
        return !sl.staging && !sl.round_pin && sl.epoch < cur_epoch_;
    };

    // 1. Try evicting from Small FIFO when Small >= small_cap_ (or Main is empty).
    if (qcount_[kQueueSmall] >= small_cap_ || qcount_[kQueueMain] == 0) {
        std::size_t scanned = 0;
        const std::size_t limit = qcount_[kQueueSmall] + 1;
        while (head_[kQueueSmall] >= 0 && scanned < limit) {
            const std::int32_t s = head_[kQueueSmall];
            auto& sl = slots_[static_cast<std::size_t>(s)];
            q_unlink(s);
            ++scanned;
            if (!can_evict(sl)) {
                q_push_tail(kQueueSmall, s);
                continue;
            }
            if (sl.freq > 0) {
                sl.freq = 0;
                q_push_tail(kQueueMain, s);
                // If Main grew large enough, fall through to evict from Main.
                if (qcount_[kQueueSmall] < small_cap_ && qcount_[kQueueMain] > 0) { break; }
            } else {
                if (sl.valid && sl.key >= 0) {
                    index_[static_cast<std::size_t>(sl.key)] = -1;
                    ghost_insert(sl.key);
                }
                sl.valid = false;
                sl.key = -1;
                ++evictions_;
                return s;
            }
        }
    }

    // 2. Evict from Main FIFO (second-chance decrementing freq up to 4 passes).
    if (head_[kQueueMain] >= 0) {
        const std::size_t max_steps = qcount_[kQueueMain] * 4 + 4;
        for (std::size_t step = 0; step < max_steps && head_[kQueueMain] >= 0; ++step) {
            const std::int32_t s = head_[kQueueMain];
            auto& sl = slots_[static_cast<std::size_t>(s)];
            q_unlink(s);
            if (!can_evict(sl)) {
                q_push_tail(kQueueMain, s);
                continue;
            }
            if (sl.freq > 0) {
                --sl.freq;
                q_push_tail(kQueueMain, s);
            } else {
                if (sl.valid && sl.key >= 0) {
                    index_[static_cast<std::size_t>(sl.key)] = -1;
                }
                sl.valid = false;
                sl.key = -1;
                ++evictions_;
                return s;
            }
        }
    }

    // 3. Fallback: scan Small FIFO ignoring freq if Main was all busy.
    if (head_[kQueueSmall] >= 0) {
        const std::size_t limit = qcount_[kQueueSmall];
        for (std::size_t step = 0; step < limit && head_[kQueueSmall] >= 0; ++step) {
            const std::int32_t s = head_[kQueueSmall];
            auto& sl = slots_[static_cast<std::size_t>(s)];
            q_unlink(s);
            if (!can_evict(sl)) {
                q_push_tail(kQueueSmall, s);
                continue;
            }
            if (sl.valid && sl.key >= 0) {
                index_[static_cast<std::size_t>(sl.key)] = -1;
                ghost_insert(sl.key);
            }
            sl.valid = false;
            sl.key = -1;
            ++evictions_;
            return s;
        }
    }
    return -1;
}

std::int32_t HostExpertCache::stage_begin(std::size_t layer, std::int32_t expert,
                                          std::span<const std::uint32_t> prefixes) {
    if (slots_.empty() || layer >= num_layers_ || expert < 0 ||
        static_cast<std::size_t>(expert) >= max_experts_ || prefixes.size() != blob_count_) {
        return -1;
    }
    const std::int32_t key = make_key(layer, expert);
    if (index_[static_cast<std::size_t>(key)] >= 0) {
        return -1; // already resident
    }
    const std::int32_t s = evict_s3fifo();
    if (s < 0) { return -1; }
    auto& sl = slots_[static_cast<std::size_t>(s)];
    sl.key = key;
    sl.epoch = cur_epoch_;
    sl.freq = 0;
    sl.valid = false;
    sl.staging = true;
    for (std::size_t b = 0; b < blob_count_; ++b) {
        sl.prefix[b] = prefixes[b];
    }
    return s;
}

void HostExpertCache::stage_commit(std::int32_t slot, bool force_main) noexcept {
    if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size()) { return; }
    auto& sl = slots_[static_cast<std::size_t>(slot)];
    if (!sl.staging) { return; }
    sl.staging = false;
    sl.valid = true;
    sl.freq = force_main ? 1 : 0;
    sl.epoch = cur_epoch_;
    if (sl.key >= 0) {
        index_[static_cast<std::size_t>(sl.key)] = slot;
    }
    const bool in_ghost = !force_main && ghost_contains(sl.key);
    if (in_ghost) { ++ghost_hits_; }
    q_push_tail((force_main || in_ghost) ? kQueueMain : kQueueSmall, slot);
    ++inserts_;
}

void HostExpertCache::stage_abort(std::int32_t slot) noexcept {
    if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size()) { return; }
    auto& sl = slots_[static_cast<std::size_t>(slot)];
    if (!sl.staging) { return; }
    sl.staging = false;
    sl.valid = false;
    sl.key = -1;
    q_push_tail(kQueueFree, slot);
}

void HostExpertCache::clear() noexcept {
    std::fill(index_.begin(), index_.end(), -1);
    std::fill(ghost_.begin(), ghost_.end(), GhostEntry{});
    ghost_clock_ = 0;
    round_pinned_.clear();
    for (int q = 0; q < 3; ++q) {
        head_[q] = tail_[q] = -1;
        qcount_[q] = 0;
    }
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        auto& sl = slots_[i];
        sl.key = -1;
        sl.epoch = 0;
        sl.prev = sl.next = -1;
        sl.freq = 0;
        sl.valid = false;
        sl.staging = false;
        sl.round_pin = false;
        q_push_tail(kQueueFree, static_cast<std::int32_t>(i));
    }
}

HostExpertCacheStats HostExpertCache::stats() const noexcept {
    return {
        .hits = hits_,
        .misses = misses_,
        .inserts = inserts_,
        .evictions = evictions_,
        .ghost_hits = ghost_hits_,
        .slots_total = slots_.size(),
        .slots_used = qcount_[kQueueSmall] + qcount_[kQueueMain],
        .pinned_bytes = pinned_bytes_,
    };
}

} // namespace ninfer
