#include "core/file_read_pool.h"

#include "core/file_read_error.h"
#include "core/expert_mirror.h"
#include <cstdlib>
#include <charconv>
#include <cstring>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <cerrno>
#    include <cstring>
#    include <fcntl.h>
#    include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#endif

namespace ninfer {
namespace {

constexpr std::size_t kThreads = 8, kPart = 512ULL << 10, kPage = 4096;

std::size_t reader_threads() {
    const char* value = std::getenv("NINFER_READ_THREADS");
    if (value == nullptr) { return kThreads; }
    const char* const end = value + std::strlen(value);
    std::size_t threads = 0;
    const auto [last, error] = std::from_chars(value, end, threads);
    if (error != std::errc{} || last != end || threads < 1 || threads > 24) {
        throw std::invalid_argument("NINFER_READ_THREADS must be 1..24");
    }
    return threads;
}
bool enabled(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}
} // namespace

struct FileReadPool::File {
    std::filesystem::path path;
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;

    explicit File(std::filesystem::path name) : path(std::move(name)) {
        // Overlapped: reads of a synchronous handle run one after another.
        handle = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                             nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("file read pool: cannot open " + path.string() + " (error " +
                                     std::to_string(GetLastError()) + ")");
        }
    }
    ~File() { CloseHandle(handle); }
#else
    int handle = -1;

    explicit File(std::filesystem::path name) : path(std::move(name)) {
        handle = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (handle < 0) {
            throw std::runtime_error("file read pool: cannot open " + path.string() + ": " +
                                     std::strerror(errno));
        }
#    ifdef POSIX_FADV_RANDOM
        // Same per-handle hint as artifact/file_io.cpp; never change system readahead.
        if (enabled("NINFER_READ_RANDOM")) {
            (void)::posix_fadvise(handle, 0, 0, POSIX_FADV_RANDOM);
        }
#    endif
    }
    ~File() { ::close(handle); }
#endif
    File(const File&)            = delete;
    File& operator=(const File&) = delete;

    void read(std::uint64_t offset, std::uint8_t* out, std::size_t bytes) const {
        while (bytes != 0) {
            const std::size_t got = some(offset, out, bytes);
            if (got == 0) { throw FileReadError("file read pool: " + path.string() + " ends early"); }
            offset += got;
            out += got;
            bytes -= got;
        }
    }

private:
    [[nodiscard]] std::size_t some(std::uint64_t offset, std::uint8_t* out,
                                   std::size_t bytes) const {
#ifdef _WIN32
        struct Event {
            HANDLE handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            ~Event() {
                if (handle != nullptr) { CloseHandle(handle); }
            }
        };
        static thread_local const Event event;
        OVERLAPPED position{};
        position.Offset     = static_cast<DWORD>(offset);
        position.OffsetHigh = static_cast<DWORD>(offset >> 32U);
        position.hEvent     = event.handle;
        DWORD got           = 0;
        if (event.handle == nullptr) { fail(GetLastError()); }
        if (!ReadFile(handle, out, static_cast<DWORD>(bytes), nullptr, &position)) {
            const DWORD error = GetLastError();
            if (error == ERROR_HANDLE_EOF) { return 0; }
            if (error != ERROR_IO_PENDING) { fail(error); }
        }
        if (!GetOverlappedResult(handle, &position, &got, TRUE)) {
            const DWORD error = GetLastError();
            if (error == ERROR_HANDLE_EOF) { return 0; }
            fail(error);
        }
        return got;
    }

    [[noreturn]] void fail(DWORD error) const {
        throw FileReadError("file read pool: " + path.string() + " read failed (error " +
                            std::to_string(error) + ")");
    }
#else
        for (;;) {
            const auto got = ::pread(handle, out, bytes, static_cast<off_t>(offset));
            if (got >= 0) { return static_cast<std::size_t>(got); }
            if (errno == EINTR) { continue; }
            throw FileReadError("file read pool: " + path.string() +
                                " read failed: " + std::strerror(errno));
        }
    }
#endif
};

FileReadPool::FileReadPool(std::span<const std::filesystem::path> paths, std::size_t mirror_base)
    : mirror_base_(enabled("NINFER_READ_STRIPES") ? mirror_base : 0),
      pool_(reader_threads(), "file reads") {
    if (mirror_base_ && (paths.size() % 2 || mirror_base_ != paths.size() / 2)) {
        throw std::invalid_argument("file read pool: missing mirror files");
    }
    for (const auto& path : paths) { files_.push_back(std::make_unique<File>(path)); }
}

FileReadPool::~FileReadPool() = default;

void FileReadPool::read(std::span<const FileRead> reads,
                        const std::function<void(std::size_t)>& landed) {
    if (reads.size() > capacity_) {
        left_     = std::make_unique<std::atomic<std::uint32_t>[]>(reads.size());
        capacity_ = reads.size();
    }
    parts_.clear();
    const auto part_bytes = enabled("NINFER_READ_128K") ? (128ULL << 10) : kPart;
    for (std::size_t i = 0; i < reads.size(); ++i) {
        const auto& read        = reads[i];
        const std::size_t whole = read.destination.size();
        if (read.file >= files_.size() ||
            read.offset > std::uint64_t(std::numeric_limits<std::int64_t>::max()) - whole) {
            throw std::invalid_argument("file read pool: invalid file or offset");
        }
        std::uint32_t count = 0;
        for (std::size_t at = 0; at < whole; ++count) {
            // Parts end on a page of the file, so no two threads read the same one.
            const std::size_t room  = part_bytes - std::size_t((read.offset + at) % kPage);
            std::size_t bytes = std::min(room, whole - at);
            if (mirror_base_) {
                const auto stripe_left = kExpertMirrorStripe - (read.offset + at) % kExpertMirrorStripe;
                bytes = std::min<std::size_t>(bytes, stripe_left);
            }
            parts_.push_back({i, at, bytes});
            at += bytes;
        }
        left_[i].store(count, std::memory_order_relaxed);
    }
    std::atomic<bool> failed{false};
    pool_.start(parts_.size(), [&](std::size_t p) {
        const Part& part = parts_[p];
        const auto& read = reads[part.read];
        const auto done  = [&] {
            auto& left = left_[part.read];
            const auto prev = left.fetch_sub(1, std::memory_order_acq_rel);
            if ((prev & 0x7FFFFFFFU) == 1 && (prev & 0x80000000U)) { left.notify_one(); }
        };
        try {
            if (!failed.load(std::memory_order_relaxed)) {
                auto file = read.file;
                if (mirror_base_) {
                    file = file % mirror_base_ + mirror_base_ * expert_mirror_copy(read.offset + part.begin);
                }
                files_[file]->read(read.offset + part.begin,
                                        read.destination.data() + part.begin, part.bytes);
            }
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            done();
            throw;
        }
        done();
    });
    try {
        for (std::size_t i = 0; landed && i < reads.size(); ++i) {
            constexpr int kSpinLimit = 250000;
            int spins = 0;
            for (auto left = left_[i].load(std::memory_order_acquire);
                 (left & 0x7FFFFFFFU) != 0;
                 left = left_[i].load(std::memory_order_acquire)) {
                if (spins < kSpinLimit) {
                    ++spins;
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
#endif
                    continue;
                }
                const auto marked = left_[i].fetch_or(0x80000000U, std::memory_order_acq_rel) | 0x80000000U;
                if ((marked & 0x7FFFFFFFU) == 0) { break; }
                left_[i].wait(marked, std::memory_order_acquire);
            }
            if (failed.load(std::memory_order_relaxed)) { break; }
            if (!reads[i].destination.empty()) { landed(i); }
        }
    } catch (...) {
        failed.store(true, std::memory_order_relaxed); // the parts not yet begun read nothing
        try {
            pool_.finish();
        } catch (...) {}
        throw;
    }
    pool_.finish();
}

} // namespace ninfer
