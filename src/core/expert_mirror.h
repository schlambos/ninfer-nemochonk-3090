#pragma once

// Disk experts read from two drives: a directory holding byte-identical copies of the artifact's
// files (by file name) on a second drive, the mirror. Each read goes to one of the two copies by
// the stripe of its file offset, so the misses of a call spread over both drives, and a range is
// always read from the same copy, so the OS page cache never holds it twice.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace ninfer {

// Asymmetric dual-NVMe weighted striping cycle (4 MiB period = 2.5 MiB primary + 1.5 MiB mirror).
// Both boundaries are 4 KiB-aligned for zero-copy O_DIRECT, giving 62.5% / 37.5% split on every
// ~4 MiB expert (matching SN850 ~6.3 GB/s + DRAM-less BG6 ~3.7 GB/s -> ~9.85 GB/s combined).
inline constexpr std::uint64_t kExpertMirrorStripe  = 4ULL << 20;
inline constexpr std::uint64_t kExpertMirrorPrimary = 2560ULL << 10;

// 0: the artifact's copy, 1: the mirror's.
[[nodiscard]] constexpr std::size_t expert_mirror_copy(std::uint64_t offset) noexcept {
    return (offset % kExpertMirrorStripe) < kExpertMirrorPrimary ? 0U : 1U;
}

// Bytes from `offset` until the next primary <-> mirror switch boundary.
[[nodiscard]] constexpr std::uint64_t expert_mirror_run_remaining(std::uint64_t offset) noexcept {
    const std::uint64_t pos = offset % kExpertMirrorStripe;
    return pos < kExpertMirrorPrimary ? (kExpertMirrorPrimary - pos)
                                      : (kExpertMirrorStripe - pos);
}

// The mirror copies of `files` in `directory`: each the same file name, a regular file of the same
// size whose first and last 64 KiB equal the original's. Throws std::invalid_argument naming the
// first copy that is missing or differs. An empty `directory` gives no copies.
[[nodiscard]] std::vector<std::filesystem::path>
expert_mirror_files(std::span<const std::filesystem::path> files,
                    const std::filesystem::path& directory);

} // namespace ninfer
