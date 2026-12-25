#include "core/file_read_queue.h"
#include "core/file_read_error.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#elif defined(__linux__)
#    include <cerrno>
#    include <fcntl.h>
#    include <linux/io_uring.h>
#    include <sys/mman.h>
#    include <sys/syscall.h>
#    include <sys/uio.h>
#    include <unistd.h>
#endif

namespace ninfer {
namespace {
constexpr std::size_t kAlignment = 4096;

struct AlignedFree {
    void operator()(std::uint8_t* p) const noexcept {
        ::operator delete(p, std::align_val_t{kAlignment});
    }
};

struct ReadSlot {
    std::unique_ptr<std::uint8_t, AlignedFree> bounce;
    std::size_t capacity = 0;
    std::uint8_t* data = nullptr;
    std::uint64_t offset = 0;
    std::size_t requested = 0, needed = 0, have = 0, prefix = 0;
    std::size_t orig_index = 0;
    std::size_t file = 0;
    int error = 0;
    bool done = false;
    bool needs_copy = false;
};

#if defined(__linux__)
unsigned acquire(unsigned* p) { return std::atomic_ref<unsigned>(*p).load(std::memory_order_acquire); }
void release(unsigned* p, unsigned value) {
    std::atomic_ref<unsigned>(*p).store(value, std::memory_order_release);
}
#endif
} // namespace

struct FileReadQueue::Impl {
    bool direct;
    std::vector<ReadSlot> slots;
    std::vector<std::filesystem::path> paths;
#ifdef _WIN32
    HANDLE port = nullptr;
    std::vector<HANDLE> files;
    std::vector<OVERLAPPED> positions;
#elif defined(__linux__)
    int ring = -1;
    std::vector<int> files;
    std::vector<iovec> vectors;
    void* sq_map = MAP_FAILED;
    void* cq_map = MAP_FAILED;
    void* entries_map = MAP_FAILED;
    std::size_t sq_bytes = 0, cq_bytes = 0, entries_bytes = 0;
    unsigned *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr;
    unsigned *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    io_uring_sqe* entries = nullptr;
    io_uring_cqe* completions = nullptr;
#endif

    Impl(bool direct_io, std::size_t depth) : direct(direct_io), slots(depth) {}

    ~Impl() {
#ifdef _WIN32
        for (const auto file : files) { CloseHandle(file); }
        if (port != nullptr) { CloseHandle(port); }
#elif defined(__linux__)
        if (entries_map != MAP_FAILED) { ::munmap(entries_map, entries_bytes); }
        if (cq_map != MAP_FAILED && cq_map != sq_map) { ::munmap(cq_map, cq_bytes); }
        if (sq_map != MAP_FAILED) { ::munmap(sq_map, sq_bytes); }
        if (ring >= 0) { ::close(ring); }
        for (const int file : files) { ::close(file); }
#endif
    }

    bool initialize(std::span<const std::filesystem::path> input) {
        paths.assign(input.begin(), input.end());
#ifdef _WIN32
        positions.resize(slots.size());
        files.reserve(paths.size());
        port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0,
                                      static_cast<DWORD>(std::numeric_limits<LONG>::max()));
        if (port == nullptr) { throw std::runtime_error("file read queue: cannot create IOCP"); }
        for (const auto& path : paths) {
            DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
            if (direct) { flags |= FILE_FLAG_NO_BUFFERING; }
            const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                            OPEN_EXISTING, flags, nullptr);
            if (file == INVALID_HANDLE_VALUE) {
                throw std::runtime_error("file read queue: cannot open " + path.string() +
                                         " (error " + std::to_string(GetLastError()) + ")");
            }
            files.push_back(file);
            if (CreateIoCompletionPort(file, port, 0, 0) == nullptr) {
                throw std::runtime_error("file read queue: cannot attach " + path.string() + " to IOCP");
            }
        }
        return true;
#elif defined(__linux__)
        io_uring_params params{};
        ring = static_cast<int>(::syscall(__NR_io_uring_setup, slots.size(), &params));
        if (ring < 0) {
            if (errno == EINVAL || errno == ENOSYS || errno == EPERM || errno == EACCES || errno == EOPNOTSUPP) {
                return false;
            }
            throw std::runtime_error("file read queue: io_uring_setup: " + std::string(std::strerror(errno)));
        }
        sq_bytes = params.sq_off.array + params.sq_entries * sizeof(unsigned);
        cq_bytes = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
        const bool shared = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (shared) { sq_bytes = std::max(sq_bytes, cq_bytes); }
        const auto map = [&](std::size_t bytes, std::uint64_t offset) {
            void* memory = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ring, offset);
            if (memory == MAP_FAILED) {
                throw std::runtime_error("file read queue: mmap: " + std::string(std::strerror(errno)));
            }
            return memory;
        };
        sq_map = map(sq_bytes, IORING_OFF_SQ_RING);
        cq_map = shared ? sq_map : map(cq_bytes, IORING_OFF_CQ_RING);
        entries_bytes = params.sq_entries * sizeof(io_uring_sqe);
        entries_map = map(entries_bytes, IORING_OFF_SQES);
        const auto field = [](void* base, unsigned offset) {
            return reinterpret_cast<unsigned*>(static_cast<std::uint8_t*>(base) + offset);
        };
        sq_head = field(sq_map, params.sq_off.head);
        sq_tail = field(sq_map, params.sq_off.tail);
        sq_mask = field(sq_map, params.sq_off.ring_mask);
        sq_array = field(sq_map, params.sq_off.array);
        cq_head = field(cq_map, params.cq_off.head);
        cq_tail = field(cq_map, params.cq_off.tail);
        cq_mask = field(cq_map, params.cq_off.ring_mask);
        entries = static_cast<io_uring_sqe*>(entries_map);
        completions = reinterpret_cast<io_uring_cqe*>(static_cast<std::uint8_t*>(cq_map) + params.cq_off.cqes);
        vectors.resize(slots.size());
        files.reserve(paths.size());
        for (const auto& path : paths) {
            const int file = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0));
            if (file < 0 && direct && (errno == EINVAL || errno == EOPNOTSUPP)) return false;
            if (file < 0) {
                throw std::runtime_error("file read queue: cannot open " + path.string() + ": " +
                                         std::strerror(errno));
            }
            files.push_back(file);
        }
        return true;
#else
        return false;
#endif
    }

    void prepare_one(std::size_t slot_idx, std::size_t orig_idx, const QueuedFileRead& read) {
        auto& slot = slots[slot_idx];
        slot.orig_index = orig_idx;
        slot.file = read.file;
        slot.have = 0;
        slot.error = 0;
        slot.done = read.destination.empty();
        slot.needs_copy = false;
        if (slot.done) {
            slot.prefix = 0;
            slot.offset = read.offset;
            slot.needed = 0;
            slot.requested = 0;
            slot.data = read.destination.data();
            return;
        }
        if (direct && read.direct_buf != nullptr) {
            // Zero-copy O_DIRECT straight into caller-provided 4096-aligned buffer.
            slot.prefix = read.offset % kAlignment;
            slot.offset = read.offset - slot.prefix;
            slot.needed = slot.prefix + read.destination.size();
            slot.requested = (slot.needed + kAlignment - 1) & ~(kAlignment - 1);
            slot.data = read.direct_buf;
            slot.needs_copy = false;
            return;
        }
        const bool exact = direct && read.sector_aligned &&
                           !(read.offset % 512) && !(read.destination.size() % 512);
        const bool inplace = exact && !(reinterpret_cast<std::uintptr_t>(
                                                read.destination.data()) % 512);
        slot.prefix = direct && !exact ? read.offset % kAlignment : 0;
        slot.offset = read.offset - slot.prefix;
        slot.needed = slot.prefix + read.destination.size();
        slot.requested = direct && !exact ? (slot.needed + kAlignment - 1) & ~(kAlignment - 1) : slot.needed;
        if (direct && !inplace) {
            if (slot.requested > slot.capacity) {
                slot.bounce.reset(static_cast<std::uint8_t*>(
                    ::operator new(slot.requested, std::align_val_t{kAlignment})));
                slot.capacity = slot.requested;
            }
            slot.data = slot.bounce.get();
            slot.needs_copy = true;
        } else {
            slot.data = read.destination.data();
            slot.needs_copy = false;
        }
    }

    void enqueue(std::size_t index, std::size_t file) noexcept {
        auto& slot = slots[index];
        const auto offset = slot.offset + slot.have;
#ifdef _WIN32
        auto& position = positions[index];
        position = {};
        position.Offset = static_cast<DWORD>(offset);
        position.OffsetHigh = static_cast<DWORD>(offset >> 32);
        const BOOL ok = ReadFile(files[file], slot.data + slot.have,
                                 static_cast<DWORD>(slot.requested - slot.have), nullptr, &position);
        if (!ok && GetLastError() != ERROR_IO_PENDING) {
            slot.error = static_cast<int>(GetLastError());
            slot.done = true;
        }
#elif defined(__linux__)
        const unsigned tail = acquire(sq_tail);
        const unsigned entry = tail & *sq_mask;
        vectors[index] = {slot.data + slot.have, slot.requested - slot.have};
        auto& sqe = entries[entry];
        sqe = {};
        sqe.opcode = IORING_OP_READV;
        sqe.fd = files[file];
        sqe.off = offset;
        sqe.addr = reinterpret_cast<std::uintptr_t>(&vectors[index]);
        sqe.len = 1;
        sqe.user_data = index;
        sq_array[entry] = entry;
        release(sq_tail, tail + 1);
#else
        (void)file;
        (void)offset;
#endif
    }

    void flush() noexcept {
#if defined(__linux__)
        for (;;) {
            const unsigned head = acquire(sq_head), tail = acquire(sq_tail);
            if (head == tail) { return; }
            const long result = ::syscall(__NR_io_uring_enter, ring, tail - head, 0, 0, nullptr, 0);
            if (result >= 0 || errno == EINTR) { continue; }
            const int error = errno;
            const unsigned consumed = acquire(sq_head);
            for (unsigned item = consumed; item != tail; ++item) {
                auto& slot = slots[entries[sq_array[item & *sq_mask]].user_data];
                slot.error = error;
                slot.done = true;
            }
            release(sq_tail, consumed);
            return;
        }
#endif
    }

    bool try_complete(std::pair<std::size_t, std::int64_t>& out) noexcept {
#if defined(__linux__)
        const unsigned head = acquire(cq_head);
        if (head != acquire(cq_tail)) {
            const auto cqe = completions[head & *cq_mask];
            release(cq_head, head + 1);
            out = {static_cast<std::size_t>(cqe.user_data), cqe.res};
            return true;
        }
#else
        (void)out;
#endif
        return false;
    }

    std::pair<std::size_t, std::int64_t> complete() noexcept {
#ifdef _WIN32
        for (;;) {
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            OVERLAPPED* position = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(port, &bytes, &key, &position, INFINITE);
            if (position != nullptr) {
                return {static_cast<std::size_t>(position - positions.data()),
                        ok ? std::int64_t(bytes) : -std::int64_t(GetLastError())};
            }
            for (const auto file : files) { CancelIoEx(file, nullptr); }
            std::this_thread::yield();
        }
#elif defined(__linux__)
        for (;;) {
            std::pair<std::size_t, std::int64_t> out;
            if (try_complete(out)) { return out; }
            if (::syscall(__NR_io_uring_enter, ring, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0) < 0 &&
                errno != EINTR) {
                std::this_thread::yield();
            }
        }
#else
        return {};
#endif
    }

    void read(std::span<const QueuedFileRead> reads,
              const std::function<void(std::size_t)>& landed) {
        if (reads.empty()) { return; }
        // Validate everything and pre-size bounce buffers before any submission.
        std::size_t max_bounce = 0;
        for (const auto& read : reads) {
            if (read.file >= paths.size() || read.destination.size() > (1U << 30) ||
                read.offset > std::uint64_t(std::numeric_limits<std::int64_t>::max()) -
                                  read.destination.size() - kAlignment) {
                throw std::invalid_argument("file read queue: invalid file, offset or range size");
            }
            if (direct && read.direct_buf != nullptr && !read.destination.empty()) {
                const std::size_t pfx = read.offset % kAlignment;
                const std::size_t req = (pfx + read.destination.size() + kAlignment - 1) & ~(kAlignment - 1);
                if ((reinterpret_cast<std::uintptr_t>(read.direct_buf) % kAlignment) != 0 ||
                    read.direct_cap < req) {
                    throw std::invalid_argument("file read queue: direct_buf misaligned or too small");
                }
            } else if (direct && !read.destination.empty()) {
                const bool exact = read.sector_aligned && !(read.offset % 512) &&
                                   !(read.destination.size() % 512);
                const bool inplace = exact && !(reinterpret_cast<std::uintptr_t>(
                                                    read.destination.data()) % 512);
                if (!inplace) {
                    const std::size_t pfx = !exact ? read.offset % kAlignment : 0;
                    const std::size_t req =
                        !exact ? ((pfx + read.destination.size() + kAlignment - 1) & ~(kAlignment - 1))
                               : read.destination.size();
                    max_bounce = std::max(max_bounce, req);
                }
            }
        }
        if (max_bounce > 0) {
            const std::size_t need_slots = std::min(slots.size(), reads.size());
            for (std::size_t i = 0; i < need_slots; ++i) {
                if (slots[i].capacity < max_bounce) {
                    slots[i].bounce.reset(static_cast<std::uint8_t*>(
                        ::operator new(max_bounce, std::align_val_t{kAlignment})));
                    slots[i].capacity = max_bounce;
                }
            }
        }

        // Sort submission order by (offset, file) so multi-drive striped chunks interleave
        // across NVMe drives while keeping ascending LBA order on each drive and keeping
        // each expert's chunks contiguous for immediate landed() H2D overlap.
        std::vector<std::size_t> order(reads.size());
        std::iota(order.begin(), order.end(), 0);
        if (reads.size() > 1) {
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                if (reads[a].offset != reads[b].offset) { return reads[a].offset < reads[b].offset; }
                return reads[a].file < reads[b].file;
            });
        }

        std::size_t next = 0;
        std::size_t in_flight = 0;
        int first_err = 0;
        std::size_t err_file = 0;
        std::exception_ptr callback_err;

        auto submit_slot = [&](std::size_t s) {
            while (next < order.size() && first_err == 0 && !callback_err) {
                const std::size_t orig = order[next++];
                prepare_one(s, orig, reads[orig]);
                if (slots[s].done) {
                    if (landed) {
                        try { landed(orig); } catch (...) { callback_err = std::current_exception(); }
                    }
                    continue;
                }
                enqueue(s, reads[orig].file);
                if (slots[s].done) {
                    // Synchronous enqueue error (Windows)
                    if (slots[s].error != 0 && first_err == 0) {
                        first_err = slots[s].error;
                        err_file = slots[s].file;
                    }
                    continue;
                }
                ++in_flight;
                break;
            }
        };

        const std::size_t initial = std::min(slots.size(), order.size());
        for (std::size_t s = 0; s < initial; ++s) {
            submit_slot(s);
        }

        auto handle_cqe = [&](std::size_t idx, std::int64_t result) {
            auto& slot = slots[idx];
            if (result <= 0) {
                slot.error = result < 0 ? static_cast<int>(-result) : -1;
                slot.done = true;
            } else {
                slot.have += static_cast<std::size_t>(result);
                if (slot.have >= slot.needed) {
                    slot.done = true;
                } else if (direct && slot.have % kAlignment != 0) {
                    slot.error = -1;
                    slot.done = true;
                } else {
                    enqueue(idx, slot.file);
                    return; // still in flight
                }
            }
            --in_flight;
            if (slot.error != 0) {
                if (first_err == 0) {
                    first_err = slot.error;
                    err_file = slot.file;
                }
            } else if (first_err == 0 && !callback_err) {
                if (slot.needs_copy) {
                    const auto& r = reads[slot.orig_index];
                    if (!r.destination.empty()) {
                        std::memcpy(r.destination.data(), slot.data + slot.prefix,
                                    r.destination.size());
                    }
                }
                if (landed) {
                    try { landed(slot.orig_index); } catch (...) { callback_err = std::current_exception(); }
                }
            }
            submit_slot(idx);
        };

        while (in_flight > 0) {
            flush();
            // Check for any slots marked done by flush() error
            for (std::size_t s = 0; s < initial; ++s) {
                if (slots[s].done && slots[s].error != 0 && first_err == 0) {
                    first_err = slots[s].error;
                    err_file = slots[s].file;
                }
            }
            // Wait for at least one completion, then harvest all immediately ready CQEs
            auto cqe = complete();
            handle_cqe(cqe.first, cqe.second);
            while (in_flight > 0 && try_complete(cqe)) {
                handle_cqe(cqe.first, cqe.second);
            }
        }

        if (first_err != 0) {
#if defined(__linux__)
            if (direct && (first_err == EINVAL || first_err == EOPNOTSUPP)) {
                throw DirectReadUnsupported("file read queue: unsupported direct I/O");
            }
#endif
            throw FileReadError("file read queue: " + paths[err_file].string() +
                                (first_err == -1 ? " ends early"
                                                 : " read failed (error " +
                                                       std::to_string(first_err) + ")"));
        }
        if (callback_err) { std::rethrow_exception(callback_err); }
    }
};

std::unique_ptr<FileReadQueue> FileReadQueue::open(
    std::span<const std::filesystem::path> paths, bool direct, std::size_t depth) {
    if (depth == 0 || depth > 1024) { throw std::invalid_argument("file read queue: depth must be 1..1024"); }
    auto impl = std::make_unique<Impl>(direct, depth);
    if (!impl->initialize(paths)) { return nullptr; }
    return std::unique_ptr<FileReadQueue>(new FileReadQueue(std::move(impl)));
}

FileReadQueue::FileReadQueue(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
FileReadQueue::~FileReadQueue() = default;
void FileReadQueue::read(std::span<const QueuedFileRead> reads) { impl_->read(reads, {}); }
void FileReadQueue::read(std::span<const QueuedFileRead> reads,
                         const std::function<void(std::size_t)>& landed) {
    impl_->read(reads, landed);
}
const char* FileReadQueue::backend() const noexcept {
#ifdef _WIN32
    return "iocp";
#elif defined(__linux__)
    return "io_uring";
#else
    return "none";
#endif
}

} // namespace ninfer
