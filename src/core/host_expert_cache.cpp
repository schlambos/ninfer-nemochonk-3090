// Dynamic pinned-RAM S3-FIFO expert cache (HostTier) with multi-size-class pools.
// Ported and adapted from chonk.cpp (donor-v242: new/src/chonk/host-tier.{h,cpp}, MIT).

#include "core/host_expert_cache.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace ninfer {
namespace {

constexpr std::uint8_t kQueueFree  = 0;
constexpr std::uint8_t kQueueSmall = 1;
constexpr std::uint8_t kQueueMain  = 2;
constexpr std::uint8_t kMaxFreq    = 3;
constexpr std::size_t kChunkTarget = std::size_t(64) << 20; // 64 MiB pinned chunks

std::size_t round_up_4k(std::size_t x) noexcept {
    return ((x + HostExpertCache::kDirectAlign - 1) / HostExpertCache::kDirectAlign) *
           HostExpertCache::kDirectAlign;
}

struct Chunk {
    std::byte* base         = nullptr;
    std::size_t bytes       = 0;
    std::size_t first_slot  = 0;
    std::size_t slot_count  = 0;
};

struct Slot {
    std::byte* base = nullptr;
    std::int32_t key = -1;
    std::uint64_t epoch = 0;
    std::int32_t prev = -1;
    std::int32_t next = -1;
    std::uint8_t queue = kQueueFree;
    std::uint8_t freq = 0;
    bool valid = false;
    bool staging = false;
    bool round_pin = false;
    std::array<std::uint32_t, HostExpertCache::kMaxBlobs> prefix{};
};

struct GhostEntry {
    std::int32_t key = -1;
    std::uint64_t ts = 0;
};

} // namespace

struct HostExpertCache::Pool {
    std::size_t num_layers = 0;
    std::size_t max_experts = 0;
    std::size_t blob_count = 0;
    std::array<std::size_t, kMaxBlobs> blob_cap{};
    std::array<std::size_t, kMaxBlobs> blob_off{};
    std::size_t slot_stride = 0;
    std::uint64_t pinned_bytes = 0;

    std::vector<Chunk> chunks;
    std::vector<Slot> slots;
    std::vector<std::int32_t> index;

    std::array<std::int32_t, 3> head{-1, -1, -1};
    std::array<std::int32_t, 3> tail{-1, -1, -1};
    std::array<std::size_t, 3> qcount{0, 0, 0};
    std::size_t small_target = 0;

    std::vector<GhostEntry> ghost;
    std::uint64_t ghost_clock = 0;
    std::uint64_t cur_epoch = 1;
    std::vector<std::int32_t> round_pinned;

    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t inserts = 0;
    std::uint64_t evictions = 0;
    std::uint64_t ghost_hits = 0;

    Pool(std::uint64_t budget_bytes, std::size_t n_layers, std::size_t max_exp,
         std::span<const std::uint64_t> blob_bytes)
        : num_layers(n_layers), max_experts(max_exp), blob_count(blob_bytes.size()) {
        if (blob_count == 0 || blob_count > kMaxBlobs || num_layers == 0 || max_experts == 0) {
            return;
        }
        std::size_t off = 0;
        for (std::size_t b = 0; b < blob_count; ++b) {
            const std::size_t cap = round_up_4k(std::size_t(blob_bytes[b]) + 2 * kDirectAlign);
            blob_off[b] = off;
            blob_cap[b] = cap;
            off += cap;
        }
        slot_stride = round_up_4k(off);
        if (slot_stride == 0 || budget_bytes < slot_stride) { return; }

        const std::size_t target_slots = static_cast<std::size_t>(budget_bytes / slot_stride);
        const std::size_t slots_per_chunk = std::max<std::size_t>(1, kChunkTarget / slot_stride);

        std::size_t allocated_slots = 0;
        while (allocated_slots < target_slots) {
            const std::size_t want = std::min(slots_per_chunk, target_slots - allocated_slots);
            const std::size_t raw_bytes = want * slot_stride + kDirectAlign;
            void* raw_ptr = nullptr;
            const cudaError_t err = cudaHostAlloc(&raw_ptr, raw_bytes, cudaHostAllocDefault);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                if (want > 1) {
                    const std::size_t half = want / 2;
                    void* retry_ptr = nullptr;
                    if (cudaHostAlloc(&retry_ptr, half * slot_stride + kDirectAlign,
                                      cudaHostAllocDefault) == cudaSuccess) {
                        chunks.push_back({static_cast<std::byte*>(retry_ptr),
                                          half * slot_stride + kDirectAlign, allocated_slots, half});
                        allocated_slots += half;
                        pinned_bytes += half * slot_stride + kDirectAlign;
                        continue;
                    }
                    (void)cudaGetLastError();
                }
                break;
            }
            chunks.push_back({static_cast<std::byte*>(raw_ptr), raw_bytes, allocated_slots, want});
            allocated_slots += want;
            pinned_bytes += raw_bytes;
        }

        if (allocated_slots == 0) { return; }
        slots.resize(allocated_slots);
        for (const auto& ch : chunks) {
            const auto base_addr = reinterpret_cast<std::uintptr_t>(ch.base);
            const auto aligned_addr =
                ((base_addr + kDirectAlign - 1) / kDirectAlign) * kDirectAlign;
            auto* aligned = reinterpret_cast<std::byte*>(aligned_addr);
            for (std::size_t i = 0; i < ch.slot_count; ++i) {
                slots[ch.first_slot + i].base = aligned + i * slot_stride;
            }
        }
        index.assign(num_layers * max_experts, -1);
        small_target = std::max<std::size_t>(1, allocated_slots / 10);
        std::size_t gsize = 1;
        while (gsize < allocated_slots * 2) { gsize <<= 1; }
        ghost.assign(gsize, GhostEntry{});
        clear();
    }

    ~Pool() {
        for (const auto& ch : chunks) {
            if (ch.base) { (void)cudaFreeHost(ch.base); }
        }
    }

    [[nodiscard]] std::int32_t make_key(std::size_t layer, std::int32_t expert) const noexcept {
        return static_cast<std::int32_t>(layer * max_experts + static_cast<std::size_t>(expert));
    }

    void q_unlink(std::int32_t s) noexcept {
        auto& sl = slots[static_cast<std::size_t>(s)];
        const std::uint8_t q = sl.queue;
        if (sl.prev >= 0) { slots[static_cast<std::size_t>(sl.prev)].next = sl.next; }
        else { head[q] = sl.next; }
        if (sl.next >= 0) { slots[static_cast<std::size_t>(sl.next)].prev = sl.prev; }
        else { tail[q] = sl.prev; }
        sl.prev = sl.next = -1;
        if (qcount[q] > 0) { --qcount[q]; }
    }

    void q_push_head(std::uint8_t q, std::int32_t s) noexcept {
        auto& sl = slots[static_cast<std::size_t>(s)];
        sl.queue = q;
        sl.prev = -1;
        sl.next = head[q];
        if (head[q] >= 0) { slots[static_cast<std::size_t>(head[q])].prev = s; }
        else { tail[q] = s; }
        head[q] = s;
        ++qcount[q];
    }

    void q_push_tail(std::uint8_t q, std::int32_t s) noexcept {
        auto& sl = slots[static_cast<std::size_t>(s)];
        sl.queue = q;
        sl.prev = tail[q];
        sl.next = -1;
        if (tail[q] >= 0) { slots[static_cast<std::size_t>(tail[q])].next = s; }
        else { head[q] = s; }
        tail[q] = s;
        ++qcount[q];
    }

    static std::size_t hash_key(std::int32_t key) noexcept {
        std::uint64_t x = static_cast<std::uint64_t>(key);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<std::size_t>(x ^ (x >> 31));
    }

    void ghost_insert(std::int32_t key) noexcept {
        if (ghost.empty() || key < 0) { return; }
        const std::size_t mask = ghost.size() - 1;
        const std::size_t h = hash_key(key) & mask;
        std::size_t best = h;
        std::uint64_t oldest = UINT64_MAX;
        for (std::size_t probe = 0; probe < 4; ++probe) {
            const std::size_t idx = (h + probe) & mask;
            if (ghost[idx].key == key || ghost[idx].key < 0) { best = idx; break; }
            if (ghost[idx].ts < oldest) { oldest = ghost[idx].ts; best = idx; }
        }
        ghost[best] = {key, ++ghost_clock};
    }

    bool ghost_contains(std::int32_t key) const noexcept {
        if (ghost.empty() || key < 0) { return false; }
        const std::size_t mask = ghost.size() - 1;
        const std::size_t h = hash_key(key) & mask;
        for (std::size_t probe = 0; probe < 4; ++probe) {
            if (ghost[(h + probe) & mask].key == key) { return true; }
        }
        return false;
    }

    std::int32_t evict_s3fifo() noexcept {
        if (head[kQueueFree] >= 0) {
            const std::int32_t s = head[kQueueFree];
            q_unlink(s);
            return s;
        }
        auto can_evict = [&](const Slot& sl) noexcept {
            return !sl.staging && !sl.round_pin && sl.epoch != cur_epoch;
        };
        if (qcount[kQueueSmall] >= small_target && head[kQueueSmall] >= 0) {
            const std::size_t limit = qcount[kQueueSmall];
            for (std::size_t step = 0; step < limit && head[kQueueSmall] >= 0; ++step) {
                const std::int32_t s = head[kQueueSmall];
                auto& sl = slots[static_cast<std::size_t>(s)];
                q_unlink(s);
                if (!can_evict(sl)) { q_push_tail(kQueueSmall, s); continue; }
                if (sl.freq > 0) {
                    sl.freq = 0;
                    q_push_tail(kQueueMain, s);
                } else {
                    if (sl.valid && sl.key >= 0) {
                        index[static_cast<std::size_t>(sl.key)] = -1;
                        ghost_insert(sl.key);
                    }
                    sl.valid = false;
                    sl.key = -1;
                    ++evictions;
                    return s;
                }
            }
        }
        if (head[kQueueMain] >= 0) {
            const std::size_t limit = qcount[kQueueMain] * (kMaxFreq + 1);
            for (std::size_t step = 0; step < limit && head[kQueueMain] >= 0; ++step) {
                const std::int32_t s = head[kQueueMain];
                auto& sl = slots[static_cast<std::size_t>(s)];
                q_unlink(s);
                if (!can_evict(sl)) { q_push_tail(kQueueMain, s); continue; }
                if (sl.freq > 0) {
                    --sl.freq;
                    q_push_tail(kQueueMain, s);
                } else {
                    if (sl.valid && sl.key >= 0) {
                        index[static_cast<std::size_t>(sl.key)] = -1;
                    }
                    sl.valid = false;
                    sl.key = -1;
                    ++evictions;
                    return s;
                }
            }
        }
        if (head[kQueueSmall] >= 0) {
            const std::size_t limit = qcount[kQueueSmall];
            for (std::size_t step = 0; step < limit && head[kQueueSmall] >= 0; ++step) {
                const std::int32_t s = head[kQueueSmall];
                auto& sl = slots[static_cast<std::size_t>(s)];
                q_unlink(s);
                if (!can_evict(sl)) { q_push_tail(kQueueSmall, s); continue; }
                if (sl.valid && sl.key >= 0) {
                    index[static_cast<std::size_t>(sl.key)] = -1;
                    ghost_insert(sl.key);
                }
                sl.valid = false;
                sl.key = -1;
                ++evictions;
                return s;
            }
        }
        return -1;
    }

    void clear() noexcept {
        std::fill(index.begin(), index.end(), -1);
        std::fill(ghost.begin(), ghost.end(), GhostEntry{});
        ghost_clock = 0;
        round_pinned.clear();
        for (int q = 0; q < 3; ++q) { head[q] = tail[q] = -1; qcount[q] = 0; }
        for (std::size_t i = 0; i < slots.size(); ++i) {
            auto& sl = slots[i];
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
};

HostExpertCache::HostExpertCache(std::uint64_t budget_bytes, std::size_t max_experts,
                                 std::span<const std::vector<std::uint64_t>> layer_blob_bytes) {
    const std::size_t n_layers = layer_blob_bytes.size();
    if (n_layers == 0 || max_experts == 0 || budget_bytes == 0) { return; }

    struct ClassInfo {
        std::vector<std::uint64_t> blobs;
        std::size_t stride = 0;
        std::size_t layer_count = 0;
    };
    std::vector<ClassInfo> classes;
    layer_pool_.resize(n_layers, 0);

    for (std::size_t li = 0; li < n_layers; ++li) {
        const auto& b = layer_blob_bytes[li];
        std::size_t found = classes.size();
        for (std::size_t c = 0; c < classes.size(); ++c) {
            if (classes[c].blobs == b) { found = c; break; }
        }
        if (found == classes.size()) {
            std::size_t off = 0;
            for (const auto sz : b) { off += round_up_4k(std::size_t(sz) + 2 * kDirectAlign); }
            classes.push_back({b, round_up_4k(off), 0});
        }
        layer_pool_[li] = static_cast<std::uint8_t>(found);
        ++classes[found].layer_count;
    }

    double total_weight = 0.0;
    for (const auto& c : classes) {
        total_weight += double(c.layer_count) * double(c.stride);
    }
    if (total_weight <= 0.0) { return; }

    pools_.reserve(classes.size());
    std::uint64_t remaining = budget_bytes;
    for (std::size_t c = 0; c < classes.size(); ++c) {
        const double w = double(classes[c].layer_count) * double(classes[c].stride);
        const std::uint64_t share =
            (c + 1 == classes.size())
                ? remaining
                : std::min<std::uint64_t>(remaining, std::uint64_t(double(budget_bytes) * (w / total_weight)));
        remaining -= share;
        auto pool = std::make_unique<Pool>(share, n_layers, max_experts, classes[c].blobs);
        total_capacity_ += pool->slots.size();
        pinned_bytes_ += pool->pinned_bytes;
        pools_.push_back(std::move(pool));
    }
}

HostExpertCache::HostExpertCache(std::uint64_t budget_bytes, std::size_t num_layers,
                                 std::size_t max_experts,
                                 std::span<const std::uint64_t> blob_bytes)
    : HostExpertCache(budget_bytes, max_experts,
                      std::vector<std::vector<std::uint64_t>>(
                          num_layers, std::vector<std::uint64_t>(blob_bytes.begin(), blob_bytes.end()))) {}

HostExpertCache::~HostExpertCache() = default;

std::size_t HostExpertCache::capacity() const noexcept { return total_capacity_; }
std::size_t HostExpertCache::pool_count() const noexcept { return pools_.size(); }
std::uint64_t HostExpertCache::pinned_bytes() const noexcept { return pinned_bytes_; }

bool HostExpertCache::has_free(std::size_t layer) const noexcept {
    if (layer >= layer_pool_.size()) { return false; }
    const auto& p = *pools_[layer_pool_[layer]];
    return p.head[kQueueFree] >= 0;
}

std::size_t HostExpertCache::blob_cap(std::int32_t slot, std::size_t blob_idx) const noexcept {
    if (slot < 0) { return 0; }
    const std::size_t pi = decode_pool(slot);
    if (pi >= pools_.size() || blob_idx >= pools_[pi]->blob_count) { return 0; }
    return pools_[pi]->blob_cap[blob_idx];
}

void HostExpertCache::begin_epoch() noexcept {
    for (auto& p : pools_) { ++p->cur_epoch; }
}

void HostExpertCache::pin_for_rounds(std::int32_t slot) noexcept {
    if (slot < 0) { return; }
    const std::size_t pi = decode_pool(slot);
    const std::int32_t ls = decode_local(slot);
    if (pi >= pools_.size() || ls < 0 || static_cast<std::size_t>(ls) >= pools_[pi]->slots.size()) {
        return;
    }
    auto& p = *pools_[pi];
    if (!p.slots[static_cast<std::size_t>(ls)].round_pin) {
        p.slots[static_cast<std::size_t>(ls)].round_pin = true;
        p.round_pinned.push_back(ls);
    }
}

void HostExpertCache::release_round_pins() noexcept {
    for (auto& p : pools_) {
        for (const std::int32_t ls : p->round_pinned) {
            if (ls >= 0 && static_cast<std::size_t>(ls) < p->slots.size()) {
                p->slots[static_cast<std::size_t>(ls)].round_pin = false;
            }
        }
        p->round_pinned.clear();
    }
}

bool HostExpertCache::contains(std::size_t layer, std::int32_t expert) const noexcept {
    if (layer >= layer_pool_.size() || expert < 0) { return false; }
    const auto& p = *pools_[layer_pool_[layer]];
    if (p.slots.empty() || static_cast<std::size_t>(expert) >= p.max_experts) { return false; }
    const std::int32_t ls = p.index[static_cast<std::size_t>(p.make_key(layer, expert))];
    return ls >= 0 && p.slots[static_cast<std::size_t>(ls)].valid;
}

std::int32_t HostExpertCache::lookup(std::size_t layer, std::int32_t expert,
                                     bool count_stats) noexcept {
    if (layer >= layer_pool_.size() || expert < 0) { return -1; }
    const std::size_t pi = layer_pool_[layer];
    auto& p = *pools_[pi];
    if (p.slots.empty() || static_cast<std::size_t>(expert) >= p.max_experts) { return -1; }
    const std::int32_t ls = p.index[static_cast<std::size_t>(p.make_key(layer, expert))];
    if (ls < 0 || !p.slots[static_cast<std::size_t>(ls)].valid) {
        if (count_stats) { ++p.misses; }
        return -1;
    }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    sl.epoch = p.cur_epoch;
    if (sl.freq < kMaxFreq) { ++sl.freq; }
    if (count_stats) { ++p.hits; }
    return encode_handle(pi, ls);
}

const std::byte* HostExpertCache::blob_data(std::int32_t slot,
                                            std::size_t blob_idx) const noexcept {
    if (slot < 0) { return nullptr; }
    const std::size_t pi = decode_pool(slot);
    const std::int32_t ls = decode_local(slot);
    if (pi >= pools_.size()) { return nullptr; }
    const auto& p = *pools_[pi];
    if (ls < 0 || static_cast<std::size_t>(ls) >= p.slots.size() || blob_idx >= p.blob_count) {
        return nullptr;
    }
    const auto& sl = p.slots[static_cast<std::size_t>(ls)];
    return sl.base + p.blob_off[blob_idx] + sl.prefix[blob_idx];
}

std::uint8_t* HostExpertCache::stage_buf(std::int32_t slot, std::size_t blob_idx) noexcept {
    if (slot < 0) { return nullptr; }
    const std::size_t pi = decode_pool(slot);
    const std::int32_t ls = decode_local(slot);
    if (pi >= pools_.size()) { return nullptr; }
    auto& p = *pools_[pi];
    if (ls < 0 || static_cast<std::size_t>(ls) >= p.slots.size() || blob_idx >= p.blob_count) {
        return nullptr;
    }
    return reinterpret_cast<std::uint8_t*>(p.slots[static_cast<std::size_t>(ls)].base +
                                           p.blob_off[blob_idx]);
}

std::int32_t HostExpertCache::stage_begin(std::size_t layer, std::int32_t expert,
                                          std::span<const std::uint32_t> prefixes) {
    if (layer >= layer_pool_.size() || expert < 0) { return -1; }
    const std::size_t pi = layer_pool_[layer];
    auto& p = *pools_[pi];
    if (p.slots.empty() || static_cast<std::size_t>(expert) >= p.max_experts ||
        prefixes.size() != p.blob_count) {
        return -1;
    }
    const std::int32_t key = p.make_key(layer, expert);
    if (p.index[static_cast<std::size_t>(key)] >= 0) { return -1; }
    const std::int32_t ls = p.evict_s3fifo();
    if (ls < 0) { return -1; }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    sl.key = key;
    sl.epoch = p.cur_epoch;
    sl.freq = 0;
    sl.valid = false;
    sl.staging = true;
    for (std::size_t b = 0; b < p.blob_count; ++b) { sl.prefix[b] = prefixes[b]; }
    return encode_handle(pi, ls);
}

void HostExpertCache::stage_commit(std::int32_t slot, bool force_main) noexcept {
    if (slot < 0) { return; }
    const std::size_t pi = decode_pool(slot);
    const std::int32_t ls = decode_local(slot);
    if (pi >= pools_.size()) { return; }
    auto& p = *pools_[pi];
    if (ls < 0 || static_cast<std::size_t>(ls) >= p.slots.size()) { return; }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    if (!sl.staging) { return; }
    sl.staging = false;
    sl.valid = true;
    sl.freq = force_main ? 1 : 0;
    sl.epoch = p.cur_epoch;
    if (sl.key >= 0) { p.index[static_cast<std::size_t>(sl.key)] = ls; }
    const bool in_ghost = !force_main && p.ghost_contains(sl.key);
    if (in_ghost) { ++p.ghost_hits; }
    p.q_push_tail((force_main || in_ghost) ? kQueueMain : kQueueSmall, ls);
    ++p.inserts;
}

void HostExpertCache::stage_abort(std::int32_t slot) noexcept {
    if (slot < 0) { return; }
    const std::size_t pi = decode_pool(slot);
    const std::int32_t ls = decode_local(slot);
    if (pi >= pools_.size()) { return; }
    auto& p = *pools_[pi];
    if (ls < 0 || static_cast<std::size_t>(ls) >= p.slots.size()) { return; }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    if (!sl.staging) { return; }
    sl.staging = false;
    sl.valid = false;
    sl.key = -1;
    p.q_push_tail(kQueueFree, ls);
}

void HostExpertCache::release_to_vram(std::size_t layer, std::int32_t expert) noexcept {
    if (layer >= layer_pool_.size() || expert < 0) { return; }
    auto& p = *pools_[layer_pool_[layer]];
    if (p.slots.empty() || static_cast<std::size_t>(expert) >= p.max_experts) { return; }
    const std::int32_t key = p.make_key(layer, expert);
    const std::int32_t ls  = p.index[static_cast<std::size_t>(key)];
    if (ls < 0) { return; }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    if (!sl.valid || sl.staging) { return; }
    if (!sl.round_pin && sl.epoch != p.cur_epoch) {
        p.q_unlink(ls);
        p.index[static_cast<std::size_t>(key)] = -1;
        sl.valid = false;
        sl.key   = -1;
        sl.freq  = 0;
        p.q_push_tail(kQueueFree, ls);
    } else {
        sl.freq = 0;
        if (sl.queue != kQueueSmall || p.head[kQueueSmall] != ls) {
            p.q_unlink(ls);
            p.q_push_head(kQueueSmall, ls);
        }
    }
}

void HostExpertCache::clear() noexcept {
    for (auto& p : pools_) { p->clear(); }
}

HostExpertCacheStats HostExpertCache::stats() const noexcept {
    HostExpertCacheStats out{};
    out.pinned_bytes = pinned_bytes_;
    for (const auto& p : pools_) {
        out.hits += p->hits;
        out.misses += p->misses;
        out.inserts += p->inserts;
        out.evictions += p->evictions;
        out.ghost_hits += p->ghost_hits;
        out.slots_total += p->slots.size();
        out.slots_used += p->qcount[kQueueSmall] + p->qcount[kQueueMain];
    }
    return out;
}

} // namespace ninfer
