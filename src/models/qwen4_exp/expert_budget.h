#pragma once

#include "core/host_memory.h"

#include <algorithm>
#include <cstdint>
#include <optional>

namespace ninfer::models::qwen4_exp {

// A snapshot on one rank. CUDA and WDDM can account for the same allocation
// differently. A missing OS sample leaves the CUDA limit in force.
struct ExpertMemoryRoom {
    std::uint64_t cuda_free;
    std::optional<LocalVideoMemory> local;

    [[nodiscard]] std::uint64_t available() const { return budgeted_free_bytes(cuda_free, local); }

    [[nodiscard]] std::uint64_t deficit(std::uint64_t keep) const {
        const auto debt = local && local->usage_bytes > local->budget_bytes
                              ? local->usage_bytes - local->budget_bytes
                              : 0;
        return debt + (keep - std::min(available(), keep));
    }
};

// Fixed includes slots lent by workspace even while a prompt has reclaimed them.
// Elastic is the actual mapped size, including granule padding, on this pass.
struct ExpertBudget {
    std::uint64_t limit;
    std::uint64_t fixed = 0;

    [[nodiscard]] std::uint64_t remaining(std::uint64_t elastic = 0) const {
        const auto left = limit - std::min(limit, fixed);
        return left - std::min(left, elastic);
    }

    [[nodiscard]] std::uint64_t reserve_loan(std::uint64_t bytes) {
        const auto lent = std::min(remaining(), bytes);
        fixed += lent;
        return lent;
    }

    [[nodiscard]] std::uint64_t growth(ExpertMemoryRoom room, std::uint64_t keep,
                                       std::uint64_t elastic = 0) const {
        const auto free = room.available();
        return std::min(remaining(elastic), free - std::min(free, keep));
    }

    // Growth of elastic slots alone: what the device has free beside `keep`, without the
    // static limit. The limit still bounds the own and lent slots that stay (`fixed`);
    // elastic slots are the ones a longer context takes back before it maps its planes
    // (the executor's make_room ahead of every backing), so they may also hold the
    // memory the full context will need while no sequence has reached it. This is the
    // workspace-tail loan's rule (AW1 068094033: the cache grows into the tail beside a
    // reserve and shrinks ahead of the call that needs it) stated for the elastic
    // region, and Basalt's slots_beside(free, keep) sizing for borrowed copies beside
    // the homes a full context keeps.
    [[nodiscard]] std::uint64_t elastic_growth(ExpertMemoryRoom room,
                                               std::uint64_t keep) const {
        const auto free = room.available();
        return free - std::min(free, keep);
    }
};

} // namespace ninfer::models::qwen4_exp
