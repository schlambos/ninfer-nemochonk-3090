#include "core/device.h"
#include "core/device_buffer.h"
#include "core/expert_delivery.h"
#include "core/expert_pin_exchange.h"
#include "core/mxfp4_rans.h"
#include "core/mapped_host_copy.h"
#include "core/pinned_memory.h"
#include "core/vmm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ninfer;
namespace {

// How the disk fixtures' experts are read (a drive mirror, direct reads into a host window); the
// Fixture copies its files into the mirror directory.
ExpertDiskReads disk_reads;
// How every scenario's delivery copies (ExpertDeliveryOptions::copy_kernel): main() runs them with
// the copy engine and with the copy kernel.
std::optional<bool> copy_kernel;

const char* disk_label(bool disk) {
    if (!disk) { return "host"; }
    const bool direct = disk_reads.direct == ExpertDirect::On;
    if (disk_reads.mirror.empty()) { return direct ? "disk direct" : "disk"; }
    return direct ? "disk mirror direct" : "disk mirror";
}
constexpr int kLayers = 4, kExperts = 16, kPairs = 2048, kTail = 512;
constexpr std::uint64_t kGu = 131072, kDown = 98304;

__host__ __device__ unsigned char signature(int layer, int expert, int blob, std::uint64_t at) {
    auto x = std::uint32_t(at) * 0x27d4eb2du ^ std::uint32_t(layer + 1) * 0x9e3779b1u ^
             std::uint32_t(expert + 1) * 0x85ebca77u ^ std::uint32_t(blob + 1) * 0xc2b2ae3du;
    x ^= x >> 15;
    return static_cast<unsigned char>(x);
}

// Layer l's down blobs are `step` bytes shorter than layer l - 1's (Fixture).
__global__ void inspect(const void* const* table, const std::int32_t* ids, int pairs, int layer,
                        unsigned long long* failures, unsigned long long* visited,
                        std::uint64_t step = 256) {
    const int p = blockIdx.x;
    if (p >= pairs || ids[p] < 0) { return; }
    const int expert = ids[p];
    if (threadIdx.x == 0) { atomicAdd(visited, 1ull); }
    for (int b = 0; b < 2; ++b) {
        const auto* data = static_cast<const unsigned char*>(table[(b ? 3 : 2) * kExperts + expert]);
        if (!data) { if (!threadIdx.x) { atomicAdd(failures, 1ull); } continue; }
        const auto bytes = b ? kDown - std::uint64_t(layer) * step : kGu;
        // Every represented byte, its last byte, and every tail byte.
        for (std::uint64_t at = threadIdx.x; at < bytes; at += blockDim.x) {
            if (data[at] != signature(layer, expert, b, at)) { atomicAdd(failures, 1ull); }
        }
        if (data[bytes - 1] != signature(layer, expert, b, bytes - 1)) { atomicAdd(failures, 1ull); }
        // A kernel may read kTail bytes past a blob: zeros, or in a layer bank the next expert of
        // the same layer and blob, laid out as in a resident bank.
        for (int at = threadIdx.x; at < kTail; at += blockDim.x) {
            const unsigned char value = data[bytes + at];
            if (value && (expert + 1 == kExperts || value != signature(layer, expert + 1, b, at))) {
                atomicAdd(failures, 1ull);
            }
        }
        if (!b && !threadIdx.x) {
            if (table[expert] != data || table[kExperts + expert] != data + kGu / 2) {
                atomicAdd(failures, 1ull);
            }
            if (reinterpret_cast<std::uintptr_t>(data) % 256) { atomicAdd(failures, 1ull); }
        }
    }
}

// A set's list (its count, then its experts ascending) against its pairs: exactly the experts some
// pair of the set routes to.
__global__ void listed(const std::int32_t* set, int pairs, const std::int32_t* list,
                       unsigned long long* failures) {
    __shared__ int routed[kExperts];
    for (int e = threadIdx.x; e < kExperts; e += blockDim.x) { routed[e] = 0; }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        if (set[p] >= 0 && set[p] < kExperts) { routed[set[p]] = 1; }
    }
    __syncthreads();
    if (threadIdx.x != 0) { return; }
    int count = 0;
    for (int e = 0; e < kExperts; ++e) {
        if (!routed[e]) { continue; }
        if (count >= list[0] || list[1 + count] != e) {
            atomicAdd(failures, 1ull);
            return;
        }
        ++count;
    }
    if (count != list[0]) { atomicAdd(failures, 1ull); }
}

// Four layers of sixteen experts, each a [gate; up] blob and a down blob whose layer l is `step`
// bytes shorter than layer l - 1's: with the default step every layer's slots need their own room.
struct Fixture {
    std::vector<std::unique_ptr<PinnedHostBuffer>> pinned;
    std::vector<ExpertDeliveryLayer> layers;
    std::vector<std::filesystem::path> paths;

    explicit Fixture(bool disk, const std::filesystem::path& directory, std::uint64_t step = 256) {
        std::array<std::ofstream, 2> output;
        if (disk) {
            for (int i = 0; i < 2; ++i) {
                paths.push_back(directory / ("part-" + std::to_string(i)));
                output[i].open(paths[i], std::ios::binary);
                if (!output[i]) { throw std::runtime_error("fixture open failed"); }
            }
        }
        std::uint64_t file_offsets[2]{};
        for (int l = 0; l < kLayers; ++l) {
            ExpertDeliveryLayer layer;
            layer.aliases = {{0, 0}, {0, kGu / 2}, {0, 0}, {1, 0}};
            // Host blobs of one layer and blob index share an allocation, experts in order, as a
            // model's pinned parent does: runs of them copy as one.
            std::array<std::byte*, 2> host{};
            if (!disk) {
                for (int b = 0; b < 2; ++b) {
                    pinned.push_back(std::make_unique<PinnedHostBuffer>(
                        kExperts * (b ? kDown - std::uint64_t(l) * step : kGu)));
                    host[b] = static_cast<std::byte*>(pinned.back()->data());
                }
            }
            for (int e = 0; e < kExperts; ++e) {
                std::vector<ExpertBlob> expert;
                for (int b = 0; b < 2; ++b) {
                    ExpertBlob blob;
                    blob.bytes     = b ? kDown - std::uint64_t(l) * step : kGu;
                    blob.zero_tail = kTail;
                    std::vector<unsigned char> data(blob.bytes);
                    for (std::uint64_t i = 0; i < blob.bytes; ++i) { data[i] = signature(l, e, b, i); }
                    if (disk) {
                        const auto split = blob.bytes / 3;
                        output[0].write(reinterpret_cast<const char*>(data.data()), split);
                        output[1].write(reinterpret_cast<const char*>(data.data() + split), blob.bytes - split);
                        blob.extents = {{0, file_offsets[0], split},
                                        {1, file_offsets[1], blob.bytes - split}};
                        file_offsets[0] += split;
                        file_offsets[1] += blob.bytes - split;
                    } else {
                        auto* target = host[b] + std::uint64_t(e) * blob.bytes;
                        std::memcpy(target, data.data(), data.size());
                        blob.pinned = target;
                        blob.pinned_region = reinterpret_cast<std::uintptr_t>(host[b]);
                    }
                    expert.push_back(std::move(blob));
                }
                layer.experts.push_back(std::move(expert));
            }
            layers.push_back(std::move(layer));
        }
        for (auto& file : output) { file.close(); }
        if (disk && !disk_reads.mirror.empty()) {
            std::filesystem::create_directories(disk_reads.mirror);
            for (const auto& path : paths) {
                std::filesystem::copy_file(path, disk_reads.mirror / path.filename(),
                                           std::filesystem::copy_options::overwrite_existing);
            }
        }
    }
};

int resident_preload(DeviceContext& device, bool disk, const std::filesystem::path& path) {
    ExpertDeliveryOptions options;
    options.copy_kernel   = copy_kernel;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 64ULL << 20;
    options.staging_bytes = 512ULL << 10; // force reuse of both halves inside one layer
    options.direct_bytes  = 512ULL << 10;
    options.disk          = disk_reads;
    options.suspendable   = !disk && vmm::granularity(device.device) != 0;
    Fixture fixture(disk, path);
    ExpertDelivery full(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    Fixture small_fixture(false, path);
    auto small_options        = options;
    small_options.cache_bytes = 6ULL << 20;
    small_options.suspendable = false;
    ExpertDelivery small(device.rank(0), {}, std::move(small_fixture.layers), small_options);
    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts));
    profile[0][0] = 1;
    small.prime(&profile);
    const auto partial = small.stats();
    const void* held   = nullptr;
    CUDA_CHECK(cudaMemcpy(&held, small.tables(0), sizeof(held), cudaMemcpyDeviceToHost));
    std::array<ExpertDelivery*, 4> ranks{nullptr, &small, &full, &full};
    ExpertDelivery::preload_ranks(ranks);
    if (!full.fully_resident() || small.fully_resident() || small.preload_all()) { return 1; }
    const void* after = nullptr;
    CUDA_CHECK(cudaMemcpy(&after, small.tables(0), sizeof(after), cudaMemcpyDeviceToHost));
    if (!held || held != after || partial.admissions != 1 || small.stats().admissions != 1) {
        return 1;
    }
    std::uint64_t bytes = 0;
    for (int l = 0; l < kLayers; ++l) { bytes += kExperts * (kGu + kDown - 256 * l); }
    const auto before = full.stats();
    if (before.admissions != kLayers * kExperts || before.copied_bytes != bytes ||
        before.read_bytes != (disk ? bytes : 0) || !full.preload_all()) {
        return 1;
    }
    full.prime(&profile);
    full.prime(nullptr);
    if (!full.fully_resident() || full.stats().admissions != before.admissions ||
        full.stats().copied_bytes != bytes || full.stats().read_bytes != before.read_bytes) {
        return 1;
    }
    std::array<std::int32_t, kExperts> indices{};
    for (int i = 0; i < kExperts; ++i) { indices[i] = i; }
    DeviceBuffer ids(sizeof(indices)), failures(8), visited(8);
    ids.copy_from_host(indices.data(), sizeof(indices));
    failures.fill();
    visited.fill();
    for (int l = 0; l < kLayers; ++l) {
        inspect<<<kExperts, 128, 0, device.stream>>>(
            full.tables(l), static_cast<const std::int32_t*>(ids.p), kExperts, l,
            static_cast<unsigned long long*>(failures.p),
            static_cast<unsigned long long*>(visited.p));
    }
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, sizeof(bad));
    visited.copy_to_host(&count, sizeof(count));
    std::printf("resident preload %s: visited=%llu errors=%llu\n", disk_label(disk), count, bad);
    if (bad != 0 || count != kLayers * kExperts) { return 1; }
    if (options.suspendable) {
        full.release_device_backing();
        if (full.fully_resident() || full.preload_all()) { return 1; }
        full.restore_device_backing();
    } else {
        full.invalidate();
    }
    if (full.fully_resident() || !full.preload_all()) { return 1; }
    return full.stats().admissions != 2 * before.admissions ||
           full.stats().read_bytes != 2 * before.read_bytes;
}

int preload_error(DeviceContext& device, const std::filesystem::path& path) {
    ExpertDeliveryOptions options;
    options.copy_kernel   = copy_kernel;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 64ULL << 20;
    options.staging_bytes = 512ULL << 10;
    options.disk.direct   = ExpertDirect::Off; // deterministic short read on every host
    Fixture healthy(false, path);
    ExpertDelivery other(device.rank(0), {}, std::move(healthy.layers), options);
    bool caught = false;
    {
        Fixture truncated(true, path);
        // Windows does not allow truncating a file held open by the delivery.
        // Fail in the last layer, after earlier layers have already launched transfers.
        const auto& file = truncated.paths.back();
        std::filesystem::resize_file(file, std::filesystem::file_size(file) - 1);
        ExpertDelivery broken(device.rank(0), truncated.paths, std::move(truncated.layers),
                              options);
        std::array<ExpertDelivery*, 2> ranks{&broken, &other};
        try {
            ExpertDelivery::preload_ranks(ranks);
        } catch (const std::runtime_error& error) {
            std::printf("preload error propagated: %s\n", error.what());
            caught = true;
        }
        if (!caught || broken.fully_resident() || !other.fully_resident() ||
            broken.stats().admissions || broken.stats().read_bytes) {
            return 1;
        }
        // No partial table may be visible. A new read of a valid expert must not replay the
        // stale final extent or reuse an occupied slot from the failed preload.
        std::array<const void*, 4 * kExperts> table{};
        for (int l = 0; l < kLayers; ++l) {
            CUDA_CHECK(
                cudaMemcpy(table.data(), broken.tables(l), sizeof(table), cudaMemcpyDeviceToHost));
            for (const auto* entry : table) {
                if (entry != nullptr) { return 1; }
            }
        }
        std::vector<std::vector<std::uint64_t>> profile(kLayers,
                                                        std::vector<std::uint64_t>(kExperts));
        profile[0][0] = 1;
        broken.prime(&profile);
        if (broken.stats().admissions != 1 || broken.stats().read_bytes != kGu + kDown) {
            return 1;
        }
    }
    // Rebuild the failed delivery with a fresh, complete source, as on an executor restart.
    return resident_preload(device, true, path);
}

int run(DeviceContext& device, bool disk, std::uint64_t cache, const std::filesystem::path& path,
        bool shifting = false) {
    Fixture fixture(disk, path);
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.disk          = disk_reads;
    options.pair_capacity = kPairs;
    options.cache_bytes = cache;
    options.staging_bytes = 4096; // exercise repeated DMA half reuse inside one blob
    options.direct_bytes  = 4096;
    options.suspendable = true;
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    DeviceBuffer ids(kPairs * 4), failures(8), visited(8);
    failures.fill();
    visited.fill();
    const auto pass = [&] {
        for (int l = 0; l < kLayers; ++l) {
            const auto call = delivery.begin(l, static_cast<const std::int32_t*>(ids.p), kPairs, device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), call.cached_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
            listed<<<1, 256, 0, device.stream>>>(call.cached_ids, kPairs, call.cached_experts,
                                                 static_cast<unsigned long long*>(failures.p));
            delivery.await(device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), call.missing_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
            listed<<<1, 256, 0, device.stream>>>(call.missing_ids, kPairs, call.missing_experts,
                                                 static_cast<unsigned long long*>(failures.p));
            CUDA_CHECK(cudaGetLastError());
        }
    };
    std::vector<std::int32_t> routes(kPairs);
    for (int i = 0; i < kPairs; ++i) { routes[i] = i % 5; }
    ids.copy_from_host(routes.data(), ids.bytes);
    pass(); // load all kernels before a captured GPU wait can run
    delivery.drain();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
    pass();
    CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    constexpr int repeats = 12;
    for (int iteration = 0; iteration < repeats; ++iteration) {
        for (int p = 0; p < kPairs; ++p) {
            if (shifting) {
                // Narrow calls whose five experts move by three every replay, and a wide call every
                // fourth: once the cache is full, admissions and the tier's rounds evict experts of
                // every layer while the GPU reads the next call's cached pairs.
                routes[p] = iteration % 4 == 3 ? p % kExperts : (3 * iteration + p % 5) % kExperts;
            } else {
                routes[p] = iteration % 3 == 0 ? p % 5 : (p + iteration) % kExperts;
            }
        }
        ids.copy_from_host(routes.data(), ids.bytes);
        CUDA_CHECK(cudaGraphLaunch(executable, device.stream));
        delivery.drain();
        if (iteration == 5) {
            const auto* addresses = delivery.tables(0);
            const auto bytes = delivery.state_backing_bytes();
            if (!bytes) { throw std::runtime_error("suspend did not account device backing"); }
            delivery.release_device_backing();
            delivery.restore_device_backing();
            if (delivery.tables(0) != addresses) {
                throw std::runtime_error("suspend changed graph table address");
            }
        }
    }
    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, 8);
    visited.copy_to_host(&count, 8);
    const auto stats = delivery.stats();
    const auto memory = delivery.memory();
    // Two of three replays route all sixteen experts of every layer (wide calls): without a cache
    // the next layer's bank is prefetched and reused; with one, wide calls promote by device copies.
    const bool ok = !bad && count == std::uint64_t(repeats + 1) * kLayers * kPairs &&
                    stats.routes == stats.hits + stats.misses && stats.misses &&
                    (cache ? stats.hits != 0 : stats.hits == 0) &&
                    (disk ? stats.read_bytes == stats.copied_bytes : stats.read_bytes == 0) &&
                    (cache ? memory.cache_bytes != 0 : memory.cache_bytes == 0) &&
                    memory.banks == 2 &&
                    (cache ? shifting || stats.promoted_bytes != 0
                           : stats.prefetched_layers != 0 && stats.bank_reuses != 0) &&
                    (!shifting || stats.evictions != 0);
    std::printf("%s%s cache=%llu bad=%llu pairs=%llu hits=%llu misses=%llu evictions=%llu "
                "admissions=%llu bank_reuses=%llu prefetched=%llu read=%llu copied=%llu "
                "promoted=%llu banks=%u %s\n",
                disk_label(disk), shifting ? " shifting" : "", (unsigned long long)cache, bad,
                count, (unsigned long long)stats.hits, (unsigned long long)stats.misses,
                (unsigned long long)stats.evictions, (unsigned long long)stats.admissions,
                (unsigned long long)stats.bank_reuses, (unsigned long long)stats.prefetched_layers,
                (unsigned long long)stats.read_bytes, (unsigned long long)stats.copied_bytes,
                (unsigned long long)stats.promoted_bytes, memory.banks, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// Prompt spans (each layer's wide calls one after another, layer by layer) with four decode passes
// between them to lend the banks, no cache: the second span prefetches every layer after the first
// while the layer before it runs, through the decode pass, and a layer's repeated calls and its
// prefetched bank serve every miss.
int span_prefetch(DeviceContext& device, bool disk, const std::filesystem::path& path) {
    Fixture fixture(disk, path);
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.disk          = disk_reads;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 0;
    options.staging_bytes = 4096;
    options.direct_bytes  = 4096;
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    DeviceBuffer wide(kPairs * 4), narrow(kPairs * 4), failures(8), visited(8);
    failures.fill();
    visited.fill();
    std::vector<std::int32_t> routes(kPairs);
    for (int p = 0; p < kPairs; ++p) { routes[p] = p % kExperts; }
    wide.copy_from_host(routes.data(), wide.bytes);
    for (int p = 0; p < kPairs; ++p) { routes[p] = p % 5; }
    narrow.copy_from_host(routes.data(), narrow.bytes);
    const auto call = [&](int l, const DeviceBuffer& ids) {
        const auto* pairs = static_cast<const std::int32_t*>(ids.p);
        const auto c      = delivery.begin(l, pairs, kPairs, device.stream);
        inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), c.cached_ids, kPairs, l,
            static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
        delivery.await(device.stream);
        inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), c.missing_ids, kPairs, l,
            static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
        CUDA_CHECK(cudaGetLastError());
    };
    const auto span = [&] {
        for (int l = 0; l < kLayers; ++l) {
            for (int chunk = 0; chunk < 2; ++chunk) { call(l, wide); }
        }
    };
    const auto decode = [&] {
        for (int l = 0; l < kLayers; ++l) { call(l, narrow); }
    };
    span();
    for (int pass = 0; pass < 4; ++pass) { decode(); }
    delivery.drain();
    const auto before = delivery.stats();
    span();
    delivery.drain();
    const auto after = delivery.stats();
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, 8);
    visited.copy_to_host(&count, 8);
    const auto prefetched = after.prefetched_layers - before.prefetched_layers;
    const auto reuses     = after.bank_reuses - before.bank_reuses;
    const bool ok = !bad && before.lent_admissions != 0 && count == std::uint64_t(8) * kLayers * kPairs &&
                    prefetched == kLayers - 1 && reuses == std::uint64_t(2 * kLayers - 1) * kExperts;
    std::printf("%s span prefetch bad=%llu pairs=%llu prefetched=%llu bank_reuses=%llu %s\n",
                disk_label(disk), bad, count, (unsigned long long)prefetched,
                (unsigned long long)reuses, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int span_prefetch_ahead(DeviceContext& device, bool disk, const std::filesystem::path& path) {
    Fixture fixture(disk, path);
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.disk          = disk_reads;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 0;
    options.staging_bytes = 4096;
    options.direct_bytes  = 4096;
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    DeviceBuffer wide(kPairs * 4), narrow(kPairs * 4), failures(8), visited(8);
    failures.fill();
    visited.fill();
    std::vector<std::int32_t> routes(kPairs);
    for (int p = 0; p < kPairs; ++p) { routes[p] = p % kExperts; }
    wide.copy_from_host(routes.data(), wide.bytes);
    for (int p = 0; p < kPairs; ++p) { routes[p] = p % 5; }
    narrow.copy_from_host(routes.data(), narrow.bytes);
    const auto call = [&](int l, const DeviceBuffer& ids) {
        const auto* pairs = static_cast<const std::int32_t*>(ids.p);
        const auto c      = delivery.begin(l, pairs, kPairs, device.stream);
        inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), c.cached_ids, kPairs, l,
            static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
        delivery.await(device.stream);
        inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), c.missing_ids, kPairs, l,
            static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
        CUDA_CHECK(cudaGetLastError());
    };
    const auto span = [&] {
        for (int l = 0; l < kLayers; ++l) {
            for (int chunk = 0; chunk < 2; ++chunk) { call(l, wide); }
        }
    };
    const auto decode = [&] {
        for (int l = 0; l < kLayers; ++l) { call(l, narrow); }
    };
    span();
    decode();
    delivery.drain();
    const auto before = delivery.stats();
    span();
    delivery.drain();
    const auto after = delivery.stats();
    // A smaller final chunk still reads layer 0's bank. The handoff of the
    // prefetched bank belongs to layer 1, even though the tail routes only five experts.
    call(0, wide);
    call(0, narrow);
    delivery.drain();
    const auto tail = delivery.stats() - after;
    call(1, wide);
    delivery.drain();
    const auto next = delivery.stats() - after;
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, 8);
    visited.copy_to_host(&count, 8);
    const auto delta = after - before;
    const auto prefetched = delta.prefetched_layers;
    const auto reuses     = after.bank_reuses - before.bank_reuses;
    const bool ok = !bad && count == std::uint64_t(5 * kLayers + 3) * kPairs &&
                    tail.prefetched_layers == 1 && tail.ahead_issued == 0 &&
                    next.ahead_issued == 1 && next.bank_reuses == 5 + kExperts &&
                    delta.ahead_asked + delta.ahead_completed + delta.ahead_empty == 2 * kLayers &&
                    delta.ahead_landed <= delta.ahead_issued && delta.ahead_issued <= delta.ahead_needed &&
                    delta.ahead_needed == prefetched && delta.bank_wait_ns > 0 &&
                    prefetched == kLayers - 1 && reuses == std::uint64_t(2 * kLayers - 1) * kExperts;
    std::printf("%s span prefetch ahead bad=%llu pairs=%llu prefetched=%llu bank_reuses=%llu %s\n",
                disk_label(disk), bad, count, (unsigned long long)prefetched,
                (unsigned long long)reuses, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// A routing profile fills the cache with the lowest of experts 0..7 of every layer, seeding the
// tier's counts with top_k; a prompt (a wide call) routing layer 0's experts 8..15 joins its routes to them. The
// next narrow call, routing the cached experts 0 and 1 only (no misses), settles the cache: with
// top_k the prompt's experts take layer 0's other slots, copied behind that call, so a call routing
// experts 8 and 9 finds them in the cache (its split read the table before they landed, so they
// count as misses that need no admission) and the next such call hits them. Without top_k nothing
// moves: a miss takes a slot only from the coldest experts as the last pass ended, and no pass has
// ended since prime(), so both calls routing experts 8 and 9 miss them.
//
// `lock` (ExpertDeliveryOptions::lock_primed): a primed expert with no host copy keeps its slot, so
// the settle cannot give it to the prompt's experts. The disk fixture has no host copies, so there
// nothing moves, whatever top_k; the host fixture's experts all have one, so the lock changes nothing.
int prompt_settle(DeviceContext& device, bool disk, std::uint32_t top_k,
                  const std::filesystem::path& path, bool lock = false) {
    Fixture fixture(disk, path);
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.disk          = disk_reads;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 6ULL << 20;
    options.top_k         = top_k;
    options.lock_primed   = lock;
    options.tier          = {.every = 4, .decay = 0.75F, .min_gain = 1.5F, .gain_ratio = 1.5F};
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    // Expert e < 8 routed 100 - e times: a layer holds its lowest experts, the highest of them
    // coldest, so a settle replaces them highest first and never reaches 0 and 1.
    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 1));
    for (auto& layer : profile) {
        for (int e = 0; e < 8; ++e) { layer[std::size_t(e)] = 100 - std::uint64_t(e); }
    }
    delivery.prime(&profile);
    const auto primed = delivery.memory();
    DeviceBuffer prompt(kPairs * 4), cached(kPairs * 4), reply(kPairs * 4), failures(8), visited(8);
    failures.fill();
    visited.fill();
    std::vector<std::int32_t> routes(kPairs);
    const auto fill = [&](DeviceBuffer& ids, int first, int count) {
        for (int p = 0; p < kPairs; ++p) { routes[p] = first + p % count; }
        ids.copy_from_host(routes.data(), ids.bytes);
    };
    fill(prompt, 8, 8);
    fill(cached, 0, 2);
    fill(reply, 8, 2);
    const auto call = [&](const DeviceBuffer& ids) {
        const auto* pairs = static_cast<const std::int32_t*>(ids.p);
        const auto c      = delivery.begin(0, pairs, kPairs, device.stream);
        inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(0), c.cached_ids, kPairs, 0,
            static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
        delivery.await(device.stream);
        inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(0), c.missing_ids, kPairs, 0,
            static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        delivery.drain();
    };
    call(prompt);
    const auto before_cached = delivery.stats();
    call(cached);
    const auto settled = delivery.stats() - before_cached;
    const auto before_first = delivery.stats();
    call(reply);
    const auto first = delivery.stats() - before_first;
    const auto before_reply = delivery.stats();
    call(reply);
    const auto answered = delivery.stats() - before_reply;
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, 8);
    visited.copy_to_host(&count, 8);
    // Every layer holds about as many slots as any other; the call routing 0 and 1 keeps theirs.
    const std::uint64_t per_layer = primed.cache_slots / kLayers;
    const bool moves  = top_k != 0 && !(lock && disk);
    const bool placed = moves ? settled.admissions >= 2 && answered.hits == 2 &&
                                         answered.misses == 0
                                   : settled.admissions == 0 && answered.hits == 0 &&
                                         answered.misses == 2;
    const bool ok = !bad && count == 4ULL * kPairs && per_layer >= 4 && per_layer < 8 &&
                    settled.hits == 2 && settled.misses == 0 && first.misses == 2 &&
                    first.admissions == 0 && placed;
    std::printf("%s prompt settle top_k=%u lock=%d bad=%llu pairs=%llu slots=%u settled %llu, first "
                "reply admitted %llu, next reply hits=%llu misses=%llu %s\n",
                disk_label(disk), top_k, int(lock), bad, count, primed.cache_slots,
                (unsigned long long)settled.admissions, (unsigned long long)first.admissions,
                (unsigned long long)answered.hits, (unsigned long long)answered.misses,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// A round swaps an expert that a lent slot holds into the full cache while narrow calls keep
// routing it beside a new miss each pass. A call's cached pairs read the table as its split found
// it, so the expert's lent slot keeps its bytes for the whole call that routes it, whenever its
// copy lands; a wide call then finds it in the cache.
int lent_landing(DeviceContext& device, bool disk, const std::filesystem::path& path) {
    Fixture fixture(disk, path);
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 3 * kLayers * (kGu + kDown + 2 * kTail + 512);
    options.staging_bytes = 4096;
    options.direct_bytes  = 4096;
    options.tier.every    = 1; // a round at every pass
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    const int slots = int(delivery.memory().cache_slots) / kLayers;
    DeviceBuffer ids(kPairs * 4), failures(8), visited(8), split_table(4 * kExperts * sizeof(void*));
    failures.fill();
    visited.fill();
    const auto* pairs = static_cast<const std::int32_t*>(ids.p);
    std::vector<std::int32_t> routes;
    // One call of `layer` over `experts`, a pair each; its cached pairs are inspected through the
    // table as the call's split read it (the table the preceding drained call left).
    const auto call = [&](int layer, std::vector<std::int32_t> experts) {
        routes = std::move(experts);
        ids.copy_from_host(routes.data(), routes.size() * 4);
        const int n = int(routes.size());
        CUDA_CHECK(cudaMemcpyAsync(split_table.p, delivery.tables(layer), split_table.bytes,
                                   cudaMemcpyDeviceToDevice, device.stream));
        const auto c = delivery.begin(layer, pairs, std::uint32_t(n), device.stream);
        delivery.await(device.stream);
        inspect<<<n, 32, 0, device.stream>>>(static_cast<const void* const*>(split_table.p),
            c.cached_ids, n, layer, static_cast<unsigned long long*>(failures.p),
            static_cast<unsigned long long*>(visited.p));
        inspect<<<n, 32, 0, device.stream>>>(delivery.tables(layer), c.missing_ids, n, layer,
            static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
        CUDA_CHECK(cudaGetLastError());
        delivery.drain();
        std::vector<std::int32_t> cached(kExperts + 1);
        CUDA_CHECK(cudaMemcpy(cached.data(), c.cached_experts, cached.size() * 4, cudaMemcpyDeviceToHost));
        return cached;
    };
    std::vector<std::int32_t> held(slots);
    for (int e = 0; e < slots; ++e) { held[e] = e; }
    // Two passes fill both layers' slots; from the third the banks are lent, and layer 1's expert
    // x, which the tier does not admit against experts its call routes, takes a lent slot.
    const int x = slots;
    for (int pass = 0; pass < 2; ++pass) {
        call(0, held);
        call(1, held);
    }
    call(0, held);
    call(1, {x});
    const auto before = delivery.stats();
    // Then x and a new miss y each pass, while the held experts cool: a round swaps x in.
    int bad_steps = 0;
    for (int y = x + 1; y < kExperts; ++y) {
        call(0, held);
        call(1, {x, y});
    }
    const auto rounds = delivery.stats() - before;
    std::vector<std::int32_t> wide(kExperts);
    for (int e = 0; e < kExperts; ++e) { wide[e] = e; }
    const auto cached = call(1, wide);
    const bool in_cache = std::find(cached.begin() + 1, cached.begin() + 1 + cached[0], x) !=
                          cached.begin() + 1 + cached[0];
    if (slots < 1 || 2 * (slots + 1) > kExperts) { ++bad_steps; }
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, 8);
    visited.copy_to_host(&count, 8);
    const bool ok = !bad_steps && !bad && rounds.admissions != 0 && rounds.lent_admissions != 0 &&
                    in_cache;
    std::printf("%s lent landing slots=%d bad=%llu pairs=%llu round_admissions=%llu "
                "lent_admissions=%llu x_cached=%d %s\n",
                disk_label(disk), slots, bad, count, (unsigned long long)rounds.admissions,
                (unsigned long long)rounds.lent_admissions, int(in_cache), ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int failure_control(DeviceContext& device, const std::filesystem::path& path, bool omit_wait) {
    Fixture fixture(true, path);
    // Keep the original extents but shorten the file before opening read handles: Windows
    // share-read handles forbid resize_file. The first service read still fails asynchronously
    // and must release the GPU wait without publishing an incomplete expert.
    if (!omit_wait) { std::filesystem::resize_file(fixture.paths.front(), 0); }
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.pair_capacity = kPairs;
    options.cache_bytes = 0;
    options.staging_bytes = 4096;
    options.direct_bytes  = 4096;
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    DeviceBuffer ids(kPairs * 4), failures(8), visited(8);
    failures.fill();
    visited.fill();
    std::vector<std::int32_t> routes(kPairs, -1);
    ids.copy_from_host(routes.data(), ids.bytes);
    // Load inspect before an asynchronous transfer can start.
    inspect<<<1, 32, 0, device.stream>>>(delivery.tables(0), static_cast<const std::int32_t*>(ids.p),
        1, 0, static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    std::fill(routes.begin(), routes.end(), 0);
    ids.copy_from_host(routes.data(), ids.bytes);
    const auto call = delivery.begin(0, static_cast<const std::int32_t*>(ids.p), kPairs, device.stream);
    if (omit_wait) {
        inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(0), call.missing_ids, kPairs, 0,
            static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
        delivery.await(device.stream);
        delivery.drain();
        unsigned long long bad = 0;
        failures.copy_to_host(&bad, 8);
        std::printf("positive control without ready dependency: %llu mismatches\n", bad);
        return bad ? 1 : 0; // this intentionally broken execution must fail
    }
    try { delivery.await(device.stream); }
    catch (const std::exception&) {
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        std::puts("truncated source: error propagated and GPU wait released PASS");
        return 0;
    }
    std::puts("FAIL truncated source was accepted");
    return 1;
}

int admission_boundaries(DeviceContext& device) {
    PinnedHostBuffer source(256);
    std::memset(source.data(), 0, source.size());
    ExpertDeliveryLayer layer;
    layer.experts = {{ExpertBlob{.pinned = source.data(), .bytes = 256}}};
    layer.aliases = {{0, 0}};
    for (const bool suspendable : {false, true}) {
        ExpertDeliveryOptions options;
        options.copy_kernel = copy_kernel;
        options.pair_capacity = 1;
        options.suspendable = suspendable;
        options.banks = 1;
        // Every miss needs a layer bank: with nothing available it is refused before allocation.
        options.keep_free_bytes = std::numeric_limits<std::uint64_t>::max();
        options.cache_bytes = 0;
        options.residents   = expert_residents(3ULL << 30, 1ULL << 30);
        bool rejected = false;
        try { ExpertDelivery delivery(device.rank(0), {}, {layer}, options); }
        catch (const DeviceMemoryExhausted& error) {
            const std::string what = error.what();
            // The error names the device it ran short on and what its owner placed there.
            rejected = what.find("expert delivery: a layer bank") == 0 &&
                       what.find("CUDA device " + std::to_string(device.device) + " (") !=
                           std::string::npos &&
                       what.find(", 3072 MiB of weights, 1024 MiB of attention caches and "
                                 "states among them") != std::string::npos;
            if (!rejected) { throw std::runtime_error(what); }
        }
        if (!rejected) { throw std::runtime_error("a layer bank consumed the reserved budget"); }
        // The exact zero-cache boundary remains valid, both explicitly and automatically.
        options.residents.clear();
        options.keep_free_bytes = 0;
        std::uint64_t mandatory_backing = 0;
        {
            ExpertDelivery delivery(device.rank(0), {}, {layer}, options);
            if (delivery.memory().cache_bytes || delivery.memory().banks != 1) {
                throw std::runtime_error("zero cache allocated backing");
            }
            mandatory_backing = delivery.state_backing_bytes();
        }
        // With available room, report the physical size of a sub-granule slot, not its 256-byte
        // logical size.
        options.cache_bytes = 256;
        {
            ExpertDelivery delivery(device.rank(0), {}, {layer}, options);
            const auto granule = suspendable ? vmm::granularity(device.device) : 1;
            const auto expected = (256 + granule - 1) / granule * granule;
            if (delivery.memory().cache_bytes != expected || delivery.memory().cache_slots != 1) {
                throw std::runtime_error("sub-granule cache did not report its physical backing");
            }
        }
#ifndef _WIN32
        // Linux pinned buffers do not consume device backing. Use the observed mandatory
        // footprint, without assuming its allocation layout, to leave 256 bytes for the cache.
        // The logical slot fits; its VMM granule must be refused, and auto must choose zero.
        if (suspendable) {
            const auto granule = vmm::granularity(device.device);
            if (granule > 256) {
                std::size_t free = 0, total = 0;
                CUDA_CHECK(cudaMemGetInfo(&free, &total));
                if (free <= mandatory_backing + granule) {
                    throw std::runtime_error("insufficient free memory for cache admission boundary test");
                }
                options.keep_free_bytes = free - mandatory_backing - 256;
                rejected = false;
                try { ExpertDelivery delivery(device.rank(0), {}, {layer}, options); }
                catch (const std::invalid_argument& error) {
                    const std::string what = error.what();
                    rejected = what.find("has only 256 bytes left") != std::string::npos &&
                               what.find("for layer banks and ") != std::string::npos &&
                               what.find("for metadata") != std::string::npos &&
                               what.find("uses 0 bytes for layer banks") == std::string::npos;
                    if (!rejected) { throw std::runtime_error(error.what()); }
                }
                if (!rejected) { throw std::runtime_error("VMM cache rounding consumed the reserve"); }
                CUDA_CHECK(cudaMemGetInfo(&free, &total));
                options.keep_free_bytes = free - mandatory_backing - (granule - 1);
                options.cache_bytes.reset();
                ExpertDelivery delivery(device.rank(0), {}, {layer}, options);
                if (delivery.memory().cache_bytes) {
                    throw std::runtime_error("auto cache rounded past its physical remainder");
                }
            }
        }
#endif
        std::printf("cache admission suspendable=%d bank reject, zero/auto accept, "
                    "physical rounding PASS\n", int(suspendable));
    }
    return 0;
}

// Two layers of twelve experts with a four-slot cache, every call narrow: misses fill the free
// slots; once they are full, a miss enters only when its routes beat a cold expert its call does
// not route by the tier's gain.
int tier_policy(DeviceContext& device) {
    constexpr int experts = 12, slots = 4;
    std::vector<std::unique_ptr<PinnedHostBuffer>> sources;
    std::vector<ExpertDeliveryLayer> layers(2);
    for (auto& layer : layers) {
        layer.aliases = {{0, 0}};
        sources.push_back(std::make_unique<PinnedHostBuffer>(std::size_t(experts) * 256));
        std::memset(sources.back()->data(), 0, sources.back()->size());
        for (int e = 0; e < experts; ++e) {
            auto* data = static_cast<std::byte*>(sources.back()->data()) + std::size_t(e) * 256;
            layer.experts.push_back({ExpertBlob{.pinned = data,
                .pinned_region = reinterpret_cast<std::uintptr_t>(sources.back()->data()), .bytes = 256}});
        }
    }
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.pair_capacity = 64;
    options.cache_bytes = slots * 256;
    options.tier.every = 1; // a round at every pass
    ExpertDelivery delivery(device.rank(0), {}, layers, options);
    if (delivery.memory().cache_slots != slots) { throw std::runtime_error("tier: slot count"); }
    DeviceBuffer ids(64 * 4);
    const auto call = [&](int layer, const std::vector<std::int32_t>& routed) {
        ids.copy_from_host(routed.data(), routed.size() * 4);
        (void)delivery.begin(layer, static_cast<const std::int32_t*>(ids.p), std::uint32_t(routed.size()),
                             device.stream);
        delivery.await(device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        delivery.drain();
        return delivery.stats();
    };
    int failures = 0;
    const auto expect = [&](bool condition, const char* what) {
        if (!condition) {
            std::printf("tier policy: %s\n", what);
            ++failures;
        }
    };
    // Pass 1 fills the four slots.
    call(0, {0, 1});
    auto stats = call(1, {0, 1});
    expect(stats.admissions == 4 && stats.evictions == 0, "free slots take every miss");
    // Pass 2: one pair of a new expert does not beat a held expert's route by 1.5.
    call(0, {0, 1});
    stats = call(0, {2});
    expect(stats.evictions == 0 && stats.admissions == 4, "a weak miss stays out of a full cache");
    stats = call(1, {0, 1});
    // Pass 3: twenty pairs of expert 3 beat the coldest expert its call does not route.
    stats = call(0, std::vector<std::int32_t>(20, 3));
    expect(stats.evictions == 1 && stats.admissions == 5, "a strong miss takes the coldest slot");
    const auto after = call(0, std::vector<std::int32_t>(20, 3));
    expect(after.pair_hits - stats.pair_hits == 20, "the admitted expert hits");
    // The slots serve every layer: a strong miss of layer 1, whose call routes its own held
    // experts, takes the slot of layer 0's cold expert 1.
    stats = call(1, {0, 1, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9});
    expect(stats.evictions == 2 && call(0, {1}).misses == stats.misses + 1,
           "a strong miss takes another layer's cold expert");
    std::printf("tier policy admissions=%llu evictions=%llu hits=%llu %s\n",
                (unsigned long long)stats.admissions, (unsigned long long)stats.evictions,
                (unsigned long long)stats.pair_hits, failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}

// The CPU's products partition a call with the cache and the copies, a narrow or a wide one (half
// the layer's experts or more, a decode round of many requests): every pair is cached,
// missing or computed on the CPU, which reads each expert's stored bytes (pinned or from the
// files) and the call's inputs, joined in order; and a routing profile seeds the cache, so the
// first call of its experts hits.
class PairEcho final : public ExpertCpuProducts {
public:
    bool supports(std::size_t) const override { return true; }

    Done compute(const Work& work) override {
        auto* out = reinterpret_cast<std::int32_t*>(work.products);
        const auto* inputs = reinterpret_cast<const std::int32_t*>(work.inputs);
        for (std::size_t p = 0; p < work.ids.size(); ++p) {
            out[p] = -1;
            if (inputs[p] != work.ids[p]) { ++bad; }
            for (std::size_t i = 0; i < work.experts.size(); ++i) {
                if (work.experts[i] == work.ids[p]) { out[p] = work.ids[p]; }
            }
        }
        for (std::size_t i = 0; i < work.experts.size(); ++i) {
            for (int b = 0; b < 2; ++b) {
                const auto bytes = b ? kDown - std::uint64_t(work.layer) * 256 : kGu;
                const auto* data = reinterpret_cast<const unsigned char*>(work.blobs[i][std::size_t(b)]);
                for (const std::uint64_t at : {std::uint64_t(0), bytes / 2, bytes - 1}) {
                    if (data[at] != signature(int(work.layer), work.experts[i], b, at)) { ++bad; }
                }
            }
        }
        ++calls;
        return {work.ids.size() * 4, 1.0};
    }
    std::uint64_t bad = 0, calls = 0;
};

__global__ void partition(const std::int32_t* ids, const std::int32_t* cached, const std::int32_t* missing,
                          const std::int32_t* products, const std::int32_t* cpu, int pairs,
                          unsigned long long* failures, unsigned long long* cpu_pairs) {
    const int p = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= pairs) { return; }
    const int e = ids[p];
    const bool c = cached[p] >= 0, m = missing[p] >= 0, u = *cpu != 0 && products[p] >= 0;
    if (int(c) + int(m) + int(u) != 1 || (c && cached[p] != e) || (m && missing[p] != e) ||
        (u && products[p] != e)) {
        atomicAdd(failures, 1ull);
    }
    if (u) { atomicAdd(cpu_pairs, 1ull); }
}

// With every miss on the CPU, only the profile and the tier's rounds fill the cache. Wide calls
// (`routed` ten of the sixteen experts) leave the CPU its share too and bring in no other layer's
// bank.
int cpu_share(DeviceContext& device, bool disk, double share, const std::filesystem::path& path,
              int routed = 6) {
    Fixture fixture(disk, path);
    PairEcho echo;
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.disk              = disk_reads;
    options.pair_capacity = kPairs;
    options.cache_bytes = 6ULL << 20;
    options.cpu.products = &echo;
    options.cpu.input_bytes = kPairs * 4;
    options.cpu.product_bytes = kPairs * 4;
    options.cpu.share = share;
    options.cpu.threads = 2;
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    // A profile of layer 0's experts 0..2 seeds the cache.
    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
    profile[0] = {9, 8, 7};
    profile[0].resize(kExperts, 0);
    delivery.prime(&profile);
    DeviceBuffer ids(kPairs * 4), failures(8), visited(8), cpu_pairs(8);
    failures.fill();
    visited.fill();
    cpu_pairs.fill();
    std::vector<std::int32_t> routes(kPairs);
    std::uint64_t seeded_hits = 0;
    for (int iteration = 0; iteration < 8; ++iteration) {
        // Narrow calls of six experts or wide calls of ten, one shifted each time.
        for (int p = 0; p < kPairs; ++p) { routes[p] = (iteration + p % routed) % kExperts; }
        ids.copy_from_host(routes.data(), ids.bytes);
        for (int l = 0; l < kLayers; ++l) {
            const auto before = delivery.stats();
            // The ids as three inputs, which the CPU reads joined.
            const auto* id          = static_cast<const std::int32_t*>(ids.p);
            const std::size_t third = kPairs / 3;
            const ExpertDelivery::Input inputs[3]{{id, third * 4},
                                                  {id + third, third * 4},
                                                  {id + 2 * third, (kPairs - 2 * third) * 4}};
            const auto call = delivery.begin(l, id, kPairs, device.stream, {inputs, 3});
            inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), call.cached_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
            delivery.await(device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), call.missing_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
            // Without the CPU's experts: the list the host rewrote.
            listed<<<1, 256, 0, device.stream>>>(call.missing_ids, kPairs, call.missing_experts,
                                                 static_cast<unsigned long long*>(failures.p));
            partition<<<kPairs / 256, 256, 0, device.stream>>>(
                static_cast<const std::int32_t*>(ids.p), call.cached_ids, call.missing_ids,
                static_cast<const std::int32_t*>(call.products), call.cpu, kPairs,
                static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(cpu_pairs.p));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            delivery.drain();
            if (iteration == 0 && l == 0) { seeded_hits = delivery.stats().hits - before.hits; }
        }
    }
    unsigned long long bad = 0, computed = 0;
    failures.copy_to_host(&bad, 8);
    cpu_pairs.copy_to_host(&computed, 8);
    const auto stats = delivery.stats();
    // Seeded experts 0..2 of layer 0 serve six routed experts' calls; with every miss on the CPU,
    // more hits come only from slots a round filled (narrow calls teach the tier, wide ones do not).
    const bool wide = 2 * routed >= kExperts;
    const bool ok = !bad && !echo.bad && echo.calls != 0 && computed == stats.cpu_pairs &&
                    stats.cpu_experts != 0 && seeded_hits == 3 &&
                    (wide ? stats.prefetched_layers == 0 : share < 1 || stats.hits > 6) &&
                    delivery.cpu_description().find("2 ") == 0;
    std::printf(
        "%s cpu share %.1f %s bad=%llu echo_bad=%llu cpu_experts=%llu cpu_pairs=%llu hits=%llu "
        "seeded_hits=%llu prefetched=%llu %s\n",
        disk_label(disk), share, wide ? "wide" : "narrow", bad, (unsigned long long)echo.bad,
        (unsigned long long)stats.cpu_experts, computed, (unsigned long long)stats.hits,
        (unsigned long long)seeded_hits, (unsigned long long)stats.prefetched_layers,
        ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// Cost-aware asynchronous background fills for repeated CPU-served misses:
// 1. Nomination keeps the current miss on the CPU (never imposes a gpu_least floor or forces a
//    demand copy), shares bg_fills_per_token across all layers, publishes safely on the side stream
//    at end-of-token slack, hits on later passes, decays over 128 passes, resets on a large wide
//    prompt boundary, and preserves counts across a small wide control feed.
// 2. Policy off (promote_misses == 0) and explicit zero budget (bg_fills_per_token == 0) issue
//    nothing and stay on the CPU.
// 3. Unprofitable candidates (failing tier gain margin or cost-aware CPU savings vs transfer cost)
//    are rejected without eviction or copies.
// 4. Busy victims (currently routed by the end-of-token layer) are never overwritten; once unbusy,
//    the candidate safely evicts and publishes.
// 5. Zero slack (back-to-back passes with no end-of-token gap) skips without evicting or blocking.
// 6. Pending reread (re-routing a pending destination before copy completion) never treats it as a
//    hit, never waits for optional work, serves exact bytes, and publishes cleanly once complete.
int cpu_miss_promotion(DeviceContext& device, const std::filesystem::path& path) {
    bool all_ok = true;
    const auto check = [&](bool condition, const char* sub, const char* what) {
        if (!condition) {
            std::printf("cpu miss bg fill [%s]: %s\n", sub, what);
            all_ok = false;
        }
    };

    auto make_pass_runner = [&](ExpertDelivery& delivery, DeviceBuffer& ids, DeviceBuffer& failures,
                                DeviceBuffer& visited, DeviceBuffer& cpu_pairs) {
        return [&](std::initializer_list<int> set, bool do_drain = true, bool with_cpu = true,
                   int pair_count = kPairs) {
            std::vector<int> v(set);
            std::vector<std::int32_t> routes(static_cast<std::size_t>(pair_count));
            for (int p = 0; p < pair_count; ++p) { routes[std::size_t(p)] = v[std::size_t(p) % v.size()]; }
            ids.copy_from_host(routes.data(), std::size_t(pair_count) * 4);
            const auto before = delivery.stats();
            for (int l = 0; l < kLayers; ++l) {
                const auto* id = static_cast<const std::int32_t*>(ids.p);
                const ExpertDelivery::Input input{id, std::size_t(pair_count) * 4};
                const auto call = delivery.begin(
                    l, id, std::uint32_t(pair_count), device.stream,
                    with_cpu ? std::span<const ExpertDelivery::Input>{&input, 1}
                             : std::span<const ExpertDelivery::Input>{});
                inspect<<<pair_count, 32, 0, device.stream>>>(
                    delivery.tables(l), call.cached_ids, pair_count, l,
                    static_cast<unsigned long long*>(failures.p),
                    static_cast<unsigned long long*>(visited.p));
                delivery.await(device.stream);
                inspect<<<pair_count, 32, 0, device.stream>>>(
                    delivery.tables(l), call.missing_ids, pair_count, l,
                    static_cast<unsigned long long*>(failures.p),
                    static_cast<unsigned long long*>(visited.p));
                if (with_cpu) {
                    partition<<<(pair_count + 255) / 256, 256, 0, device.stream>>>(
                        id, call.cached_ids, call.missing_ids,
                        static_cast<const std::int32_t*>(call.products), call.cpu, pair_count,
                        static_cast<unsigned long long*>(failures.p),
                        static_cast<unsigned long long*>(cpu_pairs.p));
                }
                CUDA_CHECK(cudaGetLastError());
            }
            if (do_drain) { delivery.drain(); }
            return delivery.stats() - before;
        };
    };

    // (A) Policy off (promote_misses == 0) & explicit zero budget (bg_fills_per_token == 0)
    for (const std::pair<std::uint32_t, std::uint32_t> cfg :
         {std::pair{0U, 1U}, std::pair{2U, 0U}}) {
        Fixture fixture(false, path);
        PairEcho echo;
        ExpertDeliveryOptions options;
        options.copy_kernel            = copy_kernel;
        options.pair_capacity          = kPairs;
        options.top_k                  = 4;
        options.cache_bytes            = 6ULL << 20;
        options.tier.every             = 0;
        options.cpu.products           = &echo;
        options.cpu.input_bytes        = kPairs * 4;
        options.cpu.product_bytes      = kPairs * 4;
        options.cpu.share              = 1.0;
        options.cpu.threads            = 2;
        options.cpu.promote_misses     = cfg.first;
        options.cpu.bg_fills_per_token = cfg.second;
        ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
        std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
        for (auto& layer : profile) { layer[0] = 100; layer[1] = 99; layer[2] = 98; }
        delivery.prime(&profile);
        DeviceBuffer ids(kPairs * 4), failures(8), visited(8), cpu_pairs(8);
        failures.fill(); visited.fill(); cpu_pairs.fill();
        auto pass = make_pass_runner(delivery, ids, failures, visited, cpu_pairs);
        const char* tag = cfg.first == 0 ? "policy_off" : "zero_budget";
        for (int i = 0; i < 4; ++i) {
            const auto d = pass({0, 1, 2, 15});
            check(d.cpu_experts == kLayers && d.cpu_bg_issued == 0 && d.cpu_bg_copied_bytes == 0 &&
                      d.admissions + d.lent_admissions == 0,
                  tag, "miss stays on CPU with zero background fills");
            if (cfg.first == 0) {
                check(d.cpu_bg_nominations == 0, tag, "policy off never nominates");
            } else if (i >= 2) {
                check(d.cpu_bg_nominations == kLayers && d.cpu_bg_skip_budget == kLayers,
                      tag, "zero budget records nominations and budget skips without issuing");
            }
        }
        unsigned long long bad = 0;
        failures.copy_to_host(&bad, 8);
        check(bad == 0 && echo.bad == 0 && delivery.memory().bg_pending == 0, tag, "exact bytes and no pending");
    }

    // (B) Positive path: CPU service on nomination, 1-per-token shared budget across all layers,
    //     async publication and later hit, 128-pass decay, prompt reset, small-wide preservation.
    {
        Fixture fixture(false, path);
        PairEcho echo;
        ExpertDeliveryOptions options;
        options.copy_kernel            = copy_kernel;
        options.pair_capacity          = kPairs;
        options.top_k                  = 4;
        options.cache_bytes            = 6ULL << 20;
        options.tier.every             = 0;
        options.cpu.products           = &echo;
        options.cpu.input_bytes        = kPairs * 4;
        options.cpu.product_bytes      = kPairs * 4;
        options.cpu.share              = 1.0;
        options.cpu.threads            = 2;
        options.cpu.promote_misses     = 2;
        options.cpu.bg_fills_per_token = 1;
        options.cpu.pace_rounds        = true;
        ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
        std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
        for (auto& layer : profile) { layer[0] = 100; layer[1] = 99; layer[2] = 98; }
        delivery.prime(&profile);
        DeviceBuffer ids(kPairs * 4), failures(8), visited(8), cpu_pairs(8);
        failures.fill(); visited.fill(); cpu_pairs.fill();
        auto pass = make_pass_runner(delivery, ids, failures, visited, cpu_pairs);

        const auto p1 = pass({0, 1, 2, 15});
        const auto p2 = pass({0, 1, 2, 15});
        const auto p3 = pass({0, 1, 2, 15});
        check(p1.cpu_experts == kLayers && p1.cpu_bg_nominations == 0 && p1.cpu_bg_issued == 0 &&
                  p1.cpu_bg_skip_one_off == kLayers,
              "positive", "pass 1 stays on CPU and skips as one-off");
        check(p2.cpu_experts == kLayers && p2.cpu_bg_nominations == 0 && p2.cpu_bg_issued == 0 &&
                  p2.cpu_bg_skip_one_off == kLayers,
              "positive", "pass 2 stays on CPU below threshold");
        // Pass 3: STILL served on CPU (no forced GPU copy!), nominates all kLayers, issues ONLY 1!
        check(p3.cpu_experts == kLayers && p3.demand_admissions == 0 &&
                  p3.demand_copied_bytes == 0 && p3.round_copied_bytes == 0 &&
                  p3.cpu_bg_nominations == kLayers && p3.cpu_bg_candidates == kLayers &&
                  p3.cpu_bg_issued == 1 && p3.cpu_bg_skip_budget == kLayers - 1 &&
                  p3.cpu_bg_copied_bytes > 0,
              "positive", "pass 3 serves on CPU and shares 1-per-token async fill across layers");
        check(delivery.memory().bg_pending == 1, "positive", "one async fill pending before next land");

        // Passes 4..6 each land the previous layer's fill and issue 1 more layer; pass 7 hits all 4.
        const auto p4 = pass({0, 1, 2, 15});
        const auto p5 = pass({0, 1, 2, 15});
        const auto p6 = pass({0, 1, 2, 15});
        const auto p7 = pass({0, 1, 2, 15});
        const auto p8 = pass({0, 1, 2, 15});
        check(p4.cpu_bg_completed == 1 && p4.cpu_experts == kLayers - 1 && p4.cpu_bg_issued == 1 &&
                  p4.cpu_bg_skip_budget == kLayers - 2,
              "positive", "pass 4 lands layer 0 fill, serves 1 fewer on CPU, issues 1 more");
        check(p5.cpu_bg_completed == 1 && p5.cpu_experts == kLayers - 2 && p5.cpu_bg_issued == 1 &&
                  p5.cpu_bg_useful_hits >= 1,
              "positive", "pass 5 lands second fill and records useful hit");
        check(p6.cpu_bg_completed == 1 && p6.cpu_experts == kLayers - 3 && p6.cpu_bg_issued == 1,
              "positive", "pass 6 lands third fill and issues fourth");
        check(p7.cpu_bg_completed == 1 && p7.cpu_experts == 0 && p7.cpu_bg_issued == 0 &&
                  delivery.memory().bg_pending == 0,
              "positive", "pass 7 lands fourth fill with zero pending remaining");
        check(p8.misses == 0 && p8.cpu_experts == 0 && p8.cpu_bg_useful_hits == kLayers,
              "positive", "pass 8 hits all four bg-filled experts");

        // Decay: expert 14 computes once, decays over 128 hit-only passes, must re-earn 3 CPU misses.
        const auto d0 = pass({0, 1, 2, 14});
        check(d0.cpu_experts == kLayers && d0.cpu_bg_issued == 0, "decay", "first miss on CPU");
        for (int i = 0; i < 128; ++i) { (void)pass({0, 1, 2}); }
        const auto d1 = pass({0, 1, 2, 14});
        const auto d2 = pass({0, 1, 2, 14});
        const auto d3 = pass({0, 1, 2, 14});
        const auto d4 = pass({0, 1, 2, 14});
        check(d1.cpu_experts == kLayers && d1.cpu_bg_issued == 0 &&
                  d2.cpu_experts == kLayers && d2.cpu_bg_issued == 0,
              "decay", "decayed count must earn nomination again");
        check(d3.cpu_experts == kLayers && d3.cpu_bg_issued == 1,
              "decay", "third CPU miss after decay issues async fill");
        check(d4.cpu_bg_completed == 1 && d4.cpu_experts == kLayers - 1,
              "decay", "expert 14 lands after decay");

        // Small wide call (width <= 512, no CPU operands) must NOT clear CPU-miss counts;
        // a large wide prompt call (> 512 pairs) MUST clear them.
        (void)pass({0, 1, 2, 12});
        (void)pass({0, 1, 2, 12}); // count == 2
        // Small wide call: 8 of 16 experts = wide, 256 pairs <= 512, no CPU operands.
        (void)pass({0, 1, 2, 3, 4, 5, 6, 7}, true, false, 256);
        const auto after_small = pass({0, 1, 2, 12});
        check(after_small.cpu_experts == kLayers && after_small.cpu_bg_nominations == kLayers,
              "small_wide", "small wide control feed preserves CPU-miss history");

        unsigned long long bad = 0;
        failures.copy_to_host(&bad, 8);
        check(bad == 0 && echo.bad == 0, "positive", "every pair's bytes and products are exact");
    }

    // (B2) Large wide prompt reset: CPU-miss history (count == 2) clears on a large wide call
    //      (> 512 pairs, no CPU operands), so the expert must re-earn 3 fresh CPU misses.
    {
        Fixture fixture(false, path);
        PairEcho echo;
        ExpertDeliveryOptions options;
        options.copy_kernel            = copy_kernel;
        options.pair_capacity          = kPairs;
        options.top_k                  = 0; // no prompt settle confounding expert 13 residency
        options.cache_bytes            = 6ULL << 20;
        options.tier.every             = 0;
        options.cpu.products           = &echo;
        options.cpu.input_bytes        = kPairs * 4;
        options.cpu.product_bytes      = kPairs * 4;
        options.cpu.share              = 1.0;
        options.cpu.threads            = 2;
        options.cpu.promote_misses     = 2;
        options.cpu.bg_fills_per_token = 1;
        ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
        std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
        for (auto& layer : profile) { layer[0] = 100; layer[1] = 99; layer[2] = 98; }
        delivery.prime(&profile);
        DeviceBuffer ids(kPairs * 4), failures(8), visited(8), cpu_pairs(8);
        failures.fill(); visited.fill(); cpu_pairs.fill();
        auto pass = make_pass_runner(delivery, ids, failures, visited, cpu_pairs);
        (void)pass({0, 1, 2, 13});
        (void)pass({0, 1, 2, 13}); // count == 2 on every layer
        // Large wide prompt (> 512 pairs, no CPU operands): clears cpu_misses across all layers.
        (void)pass({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, true, false, kPairs);
        const auto after_p1 = pass({0, 1, 2, 13});
        const auto after_p2 = pass({0, 1, 2, 13});
        const auto after_p3 = pass({0, 1, 2, 13});
        check(after_p1.cpu_bg_nominations == 0 && after_p1.cpu_bg_issued == 0 &&
                  after_p2.cpu_bg_nominations == 0 && after_p2.cpu_bg_issued == 0 &&
                  after_p3.cpu_bg_nominations >= 1 && after_p3.cpu_bg_issued == 1,
              "prompt_reset", "large wide prompt resets CPU-miss history to re-earn 3 misses");
        unsigned long long bad = 0;
        failures.copy_to_host(&bad, 8);
        check(bad == 0 && echo.bad == 0, "prompt_reset", "exact bytes and products");
    }

    // (C) Unprofitable rejection: full cache with hot victims rejects a weak repeated CPU miss.
    {
        Fixture fixture(false, path);
        PairEcho echo;
        ExpertDeliveryOptions options;
        options.copy_kernel            = copy_kernel;
        options.pair_capacity          = kPairs;
        options.top_k                  = 4;
        // Exact room for 12 slots (3 primed experts * 4 layers): zero free slots!
        const std::uint64_t slot_sz =
            ((kGu + kTail + 255) / 256 * 256) + ((kDown + kTail + 255) / 256 * 256);
        options.cache_bytes            = 12 * slot_sz;
        options.tier.every             = 0;
        options.cpu.products           = &echo;
        options.cpu.input_bytes        = kPairs * 4;
        options.cpu.product_bytes      = kPairs * 4;
        options.cpu.share              = 1.0;
        options.cpu.threads            = 2;
        options.cpu.promote_misses     = 2;
        options.cpu.bg_fills_per_token = 1;
        ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
        std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
        for (auto& layer : profile) { layer[0] = 100; layer[1] = 100; layer[2] = 100; }
        delivery.prime(&profile);
        check(delivery.memory().cache_slots == 12, "unprofitable", "cache holds exact 12 slots");
        DeviceBuffer ids(kPairs * 4), failures(8), visited(8), cpu_pairs(8);
        failures.fill(); visited.fill(); cpu_pairs.fill();
        auto pass = make_pass_runner(delivery, ids, failures, visited, cpu_pairs);
        // Warm held experts {0, 1, 2} heavily, then route a weak 1-pair miss on expert 15 thrice.
        (void)pass({0, 1, 2}, true, true, 600);
        (void)pass({0, 1, 2}, true, true, 600);
        auto pass_one_miss = [&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::vector<std::int32_t> routes{0, 1, 15};
            ids.copy_from_host(routes.data(), routes.size() * 4);
            const auto before = delivery.stats();
            for (int l = 0; l < kLayers; ++l) {
                const auto* id = static_cast<const std::int32_t*>(ids.p);
                const ExpertDelivery::Input input{id, routes.size() * 4};
                const auto call = delivery.begin(l, id, std::uint32_t(routes.size()), device.stream,
                                                 {&input, 1});
                delivery.await(device.stream);
                CUDA_CHECK(cudaGetLastError());
            }
            delivery.drain();
            return delivery.stats() - before;
        };
        (void)pass_one_miss();
        (void)pass_one_miss();
        const auto u3 = pass_one_miss();
        check(u3.cpu_experts == kLayers && u3.cpu_bg_nominations == kLayers &&
                  u3.cpu_bg_issued == 0 && u3.cpu_bg_skip_unprofitable == kLayers &&
                  u3.evictions == 0 && u3.cpu_bg_copied_bytes == 0,
              "unprofitable", "weak repeated CPU miss is rejected against warm victims");
    }

    // (D) Busy victim protection: single shared pool of 3 slots all primed to the EOT layer
    //     (layer 1) experts {0, 1, 2}. While layer 1 routes all 3, both layer 0 and layer 1
    //     candidates must reject with busy_victim and zero evictions; once layer 1 stops routing
    //     expert 2, the hot candidate safely evicts (1, 2) and publishes cleanly.
    {
        constexpr int bLayers = 2, bExperts = 16, bPairs = 256;
        std::vector<std::unique_ptr<PinnedHostBuffer>> mem;
        std::vector<ExpertDeliveryLayer> bspec(bLayers);
        for (int l = 0; l < bLayers; ++l) {
            bspec[l].aliases = {{0, 0}, {0, kGu / 2}, {0, 0}, {1, 0}};
            const std::uint64_t one = kGu + kDown;
            mem.push_back(std::make_unique<PinnedHostBuffer>(std::size_t(bExperts) * one));
            auto* base = static_cast<unsigned char*>(mem.back()->data());
            for (int e = 0; e < bExperts; ++e) {
                auto* gu = base + std::size_t(e) * one;
                auto* dn = gu + kGu;
                for (std::uint64_t at = 0; at < kGu; ++at) { gu[at] = signature(l, e, 0, at); }
                for (std::uint64_t at = 0; at < kDown; ++at) { dn[at] = signature(l, e, 1, at); }
                bspec[l].experts.push_back({
                    ExpertBlob{.pinned = gu, .pinned_region = reinterpret_cast<std::uintptr_t>(base),
                               .bytes = kGu, .zero_tail = kTail},
                    ExpertBlob{.pinned = dn, .pinned_region = reinterpret_cast<std::uintptr_t>(base),
                               .bytes = kDown, .zero_tail = kTail}});
            }
        }
        class EqualEcho final : public ExpertCpuProducts {
        public:
            bool supports(std::size_t) const override { return true; }
            Done compute(const Work& w) override {
                auto* out = reinterpret_cast<std::int32_t*>(w.products);
                for (std::size_t i = 0; i < w.ids.size(); ++i) { out[i] = w.ids[i]; }
                return {w.ids.size() * 4, 1.0};
            }
        } eecho;
        const std::uint64_t slot_sz =
            ((kGu + kTail + 255) / 256 * 256) + ((kDown + kTail + 255) / 256 * 256);
        ExpertDeliveryOptions options;
        options.copy_kernel            = copy_kernel;
        options.pair_capacity          = bPairs + 8;
        options.top_k                  = 0;
        options.cache_bytes            = 3 * slot_sz; // single shared pool: 3 slots total
        options.tier.every             = 0;
        options.cpu.products           = &eecho;
        options.cpu.input_bytes        = (bPairs + 8) * 4;
        options.cpu.product_bytes      = (bPairs + 8) * 4;
        options.cpu.share              = 1.0;
        options.cpu.threads            = 2;
        options.cpu.promote_misses     = 2;
        options.cpu.bg_fills_per_token = 1;
        ExpertDelivery delivery(device.rank(0), {}, std::move(bspec), options);
        std::vector<std::vector<std::uint64_t>> profile(bLayers, std::vector<std::uint64_t>(bExperts, 0));
        profile[1][0] = 1; profile[1][1] = 1; profile[1][2] = 1;
        delivery.prime(&profile);
        check(delivery.memory().cache_slots == 3, "busy_victim", "shared pool holds 3 slots");
        DeviceBuffer ids((bPairs + 8) * 4), failures(8), visited(8);
        failures.fill(); visited.fill();
        auto pass_eot = [&](bool route_e2) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::vector<std::int32_t> l0_routes(64, 14);
            std::vector<std::int32_t> l1_routes{0, 1};
            if (route_e2) { l1_routes.push_back(2); }
            for (int i = 0; i < bPairs; ++i) { l1_routes.push_back(15); }
            const auto before = delivery.stats();
            for (int l = 0; l < bLayers; ++l) {
                const auto& r = (l == 0) ? l0_routes : l1_routes;
                ids.copy_from_host(r.data(), r.size() * 4);
                const auto* id = static_cast<const std::int32_t*>(ids.p);
                const ExpertDelivery::Input input{id, r.size() * 4};
                const auto call = delivery.begin(l, id, std::uint32_t(r.size()), device.stream,
                                                 {&input, 1});
                inspect<<<int(r.size()), 32, 0, device.stream>>>(
                    delivery.tables(l), call.cached_ids, int(r.size()), l,
                    static_cast<unsigned long long*>(failures.p),
                    static_cast<unsigned long long*>(visited.p), 0);
                delivery.await(device.stream);
                inspect<<<int(r.size()), 32, 0, device.stream>>>(
                    delivery.tables(l), call.missing_ids, int(r.size()), l,
                    static_cast<unsigned long long*>(failures.p),
                    static_cast<unsigned long long*>(visited.p), 0);
                CUDA_CHECK(cudaGetLastError());
            }
            delivery.drain();
            return delivery.stats() - before;
        };
        (void)pass_eot(true);
        (void)pass_eot(true);
        const auto b3 = pass_eot(true);
        check(b3.cpu_bg_issued == 0 && b3.cpu_bg_skip_busy_victim == 2 && b3.evictions == 0,
              "busy_victim", "all-busy EOT victims block both cross-layer and same-layer eviction");
        const auto b4 = pass_eot(false);
        check(b4.cpu_bg_issued == 1 && b4.evictions == 1,
              "busy_victim", "once victim is unbusy, async fill evicts and issues safely");
        const auto b5 = pass_eot(false);
        check(b5.cpu_bg_completed == 1 && b5.cpu_bg_useful_hits >= 1,
              "busy_victim", "async fill lands and hits cleanly");
        unsigned long long bad = 0;
        failures.copy_to_host(&bad, 8);
        check(bad == 0, "busy_victim", "no victim corruption");
    }

    // (E) Zero slack (back-to-back passes on stream with large blobs and no inter-token gap)
    //     and Pending reread (re-routing a pending destination without waiting for optional work).
    {
        // Build a compact 2-layer, 8-expert pinned fixture with 2 MiB experts (~110 us fitted copy,
        // needing >= 220 us EOT slack).
        constexpr int zLayers = 2, zExperts = 8, zPairs = 64;
        constexpr std::uint64_t zBlob = 2ULL << 20;
        std::vector<std::unique_ptr<PinnedHostBuffer>> mem;
        std::vector<ExpertDeliveryLayer> zspec(zLayers);
        for (int l = 0; l < zLayers; ++l) {
            zspec[l].aliases = {{0, 0}};
            mem.push_back(std::make_unique<PinnedHostBuffer>(std::size_t(zExperts) * zBlob));
            auto* base = static_cast<unsigned char*>(mem.back()->data());
            for (int e = 0; e < zExperts; ++e) {
                std::memset(base + std::size_t(e) * zBlob, (l * 17 + e + 1) & 0xff, zBlob);
                zspec[l].experts.push_back({ExpertBlob{
                    .pinned        = base + std::size_t(e) * zBlob,
                    .pinned_region = reinterpret_cast<std::uintptr_t>(base),
                    .bytes         = zBlob}});
            }
        }
        class SimpleCpu final : public ExpertCpuProducts {
        public:
            bool supports(std::size_t) const override { return true; }
            Done compute(const Work& w) override {
                auto* out = reinterpret_cast<std::int32_t*>(w.products);
                for (std::size_t i = 0; i < w.ids.size(); ++i) { out[i] = w.ids[i]; }
                return {w.ids.size() * 4, 1.0};
            }
        } scpu;
        ExpertDeliveryOptions options;
        options.copy_kernel            = copy_kernel;
        options.pair_capacity          = zPairs;
        options.top_k                  = 4;
        options.cache_bytes            = 8 * zBlob; // plenty of free slots
        options.tier.every             = 0;
        options.cpu.products           = &scpu;
        options.cpu.input_bytes        = zPairs * 4;
        options.cpu.product_bytes      = zPairs * 4;
        options.cpu.share              = 1.0;
        options.cpu.threads            = 2;
        options.cpu.promote_misses     = 2;
        options.cpu.bg_fills_per_token = 1;
        options.cpu.bg_fill_max_bytes  = 4ULL << 20;
        ExpertDelivery delivery(device.rank(0), {}, std::move(zspec), options);
        DeviceBuffer ids(zPairs * 4);
        std::vector<std::int32_t> routes(zPairs, 5); // single miss expert 5, 64 pairs
        ids.copy_from_host(routes.data(), routes.size() * 4);
        const auto* id = static_cast<const std::int32_t*>(ids.p);
        const ExpertDelivery::Input input{id, routes.size() * 4};

        // Zero slack: queue 4 passes back-to-back on stream with NO inter-token idle gap.
        const auto before_z = delivery.stats();
        for (int p = 0; p < 4; ++p) {
            for (int l = 0; l < zLayers; ++l) {
                (void)delivery.begin(l, id, zPairs, device.stream, {&input, 1});
                delivery.await(device.stream);
            }
        }
        delivery.drain();
        const auto dz = delivery.stats() - before_z;
        check(dz.cpu_bg_nominations >= zLayers && dz.cpu_bg_skip_no_slack >= zLayers &&
                  dz.cpu_bg_issued == 0 && dz.cpu_bg_copied_bytes == 0,
              "zero_slack", "back-to-back zero-slack stream skips without issuing");

        // Now give real EOT slack (>1 ms between passes) to trigger an async fill on pass +1,
        // then immediately re-read the pending expert without draining (both GPU demand & CPU)!
        for (int p = 0; p < 3; ++p) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            for (int l = 0; l < zLayers; ++l) {
                (void)delivery.begin(l, id, zPairs, device.stream, {&input, 1});
                delivery.await(device.stream);
            }
            delivery.drain();
        }
        const auto after_slack = delivery.stats();
        check(after_slack.cpu_bg_issued >= 1, "pending_reread",
              "same candidate issues once real EOT slack is proven");

        // Trigger a fresh pending fill for expert 6 and immediately re-read it without waiting!
        std::vector<std::int32_t> r6(zPairs, 6);
        ids.copy_from_host(r6.data(), r6.size() * 4);
        for (int p = 0; p < 2; ++p) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            for (int l = 0; l < zLayers; ++l) {
                (void)delivery.begin(l, id, zPairs, device.stream, {&input, 1});
                delivery.await(device.stream);
            }
            delivery.drain();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        const auto before_pend = delivery.stats();
        // Pass 3 triggers async bg fill for (layer 0, expert 6); immediately enqueue reread WITHOUT drain!
        for (int l = 0; l < zLayers; ++l) {
            (void)delivery.begin(l, id, zPairs, device.stream, {&input, 1});
            delivery.await(device.stream);
        }
        // Immediate reread (GPU demand without CPU inputs) while (0, 6) copy is in flight or just issued:
        (void)delivery.begin(0, id, zPairs, device.stream, {});
        delivery.await(device.stream);
        delivery.drain();
        // Two subsequent passes: pass +1 lands cleanly even if the reread placed expert 6 into
        // a lent slot (deferring layer 0 until layer 1 via keep_hits), pass +2 hits in cache!
        for (int k = 0; k < 2; ++k) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            for (int l = 0; l < zLayers; ++l) {
                (void)delivery.begin(l, id, zPairs, device.stream, {&input, 1});
                delivery.await(device.stream);
            }
            delivery.drain();
        }
        const auto dp = delivery.stats() - before_pend;
        check(dp.cpu_bg_issued >= 1 && dp.cpu_bg_completed >= 1 && dp.cpu_bg_useful_hits >= 1,
              "pending_reread", "pending reread succeeds safely and lands cleanly");
    }

    std::printf("cpu miss promotion %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

// An elastic cache of one pool under a graph captured before it changes: narrow passes over
// experts 0..4 of every layer (four times) and 5..7 (once) fill it; giving back all but two
// granules keeps the most routed experts that fit; giving back everything leaves every expert to
// the banks; growing takes the slots back. Every replay reads every pair's bytes.
int elastic_cache(DeviceContext& device, bool disk, const std::filesystem::path& path) {
    // Every layer's slots alike, so the cache is one pool of interchangeable slots.
    Fixture fixture(disk, path, 0);
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 64ULL << 20; // every expert
    options.staging_bytes = 4096;
    options.direct_bytes  = 4096;
    options.suspendable   = true;
    options.elastic       = true;
    options.lend_banks    = false; // the banks serve every miss the cache's slots do not hold
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    if (delivery.preload_all() || delivery.fully_resident()) { return 1; }
    constexpr std::uint64_t slot = 131584 + 98816; // each blob and its tail, 256-byte aligned
    const std::uint64_t granule  = vmm::granularity(device.device);
    DeviceBuffer ids(kPairs * 4), failures(8), visited(8);
    failures.fill();
    visited.fill();
    const auto pass = [&] {
        for (int l = 0; l < kLayers; ++l) {
            const auto call = delivery.begin(l, static_cast<const std::int32_t*>(ids.p), kPairs, device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(
                delivery.tables(l), call.cached_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p),
                static_cast<unsigned long long*>(visited.p), 0);
            listed<<<1, 256, 0, device.stream>>>(call.cached_ids, kPairs, call.cached_experts,
                                                 static_cast<unsigned long long*>(failures.p));
            delivery.await(device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(
                delivery.tables(l), call.missing_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p),
                static_cast<unsigned long long*>(visited.p), 0);
            listed<<<1, 256, 0, device.stream>>>(call.missing_ids, kPairs, call.missing_experts,
                                                 static_cast<unsigned long long*>(failures.p));
            CUDA_CHECK(cudaGetLastError());
        }
    };
    std::vector<std::int32_t> routes(kPairs);
    const auto route = [&](int first, int count) {
        for (int p = 0; p < kPairs; ++p) { routes[p] = first + p % count; }
        ids.copy_from_host(routes.data(), ids.bytes);
    };
    route(0, 5);
    pass();
    delivery.drain();
    delivery.prime(nullptr);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
    pass();
    CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    int replays = 0;
    const auto replay = [&](int first, int count) {
        route(first, count);
        const auto before = delivery.stats();
        CUDA_CHECK(cudaGraphLaunch(executable, device.stream));
        delivery.drain();
        ++replays;
        return delivery.stats() - before;
    };
    int bad_steps = 0;
    const auto expect = [&](bool condition, const char* what) {
        if (!condition) {
            std::printf("elastic cache: %s\n", what);
            ++bad_steps;
        }
    };
    for (int i = 0; i < 4; ++i) { replay(0, 5); }
    replay(5, 3);
    const auto full = delivery.memory();
    expect(full.cache_slots == kLayers * kExperts, "the cache holds every expert");
    // All but two granules go back.
    const auto freed = delivery.shrink_cache(full.cache_bytes - 2 * granule);
    const auto kept = delivery.memory();
    const auto keep = std::min<std::uint64_t>(full.cache_slots, 2 * granule / slot);
    expect(freed == full.cache_bytes - 2 * granule && kept.cache_bytes == 2 * granule &&
           kept.cache_slots == keep, "shrinking keeps the slots of two granules");
    // The hottest experts stayed: experts 0..4 of the four layers, as many as fit.
    const auto hot = replay(0, 5);
    expect(hot.hits == std::min<std::uint64_t>(keep, kLayers * 5), "the most routed experts stay");
    delivery.shrink_cache(std::uint64_t(1) << 40);
    expect(delivery.memory().cache_slots == 0 && delivery.memory().cache_bytes == 0,
           "everything goes back");
    const auto empty = replay(0, 5);
    expect(empty.hits == 0 && empty.misses == kLayers * 5, "an empty cache serves from the banks");
    const auto grown = delivery.grow_cache();
    expect(grown != 0 && delivery.memory().cache_slots == kLayers * kExperts, "growing takes it back");
    // A copy that has not landed when the next call starts serves only a later one.
    for (int i = 0; i < 4; ++i) { replay(0, 5); }
    const auto again = replay(0, 5);
    expect(again.hits == kLayers * 5, "the grown slots fill and hit");
    const auto* addresses = delivery.tables(0);
    delivery.release_device_backing();
    delivery.restore_device_backing();
    expect(delivery.tables(0) == addresses && delivery.memory().cache_slots == kLayers * kExperts,
           "suspend keeps the grown cache");
    replay(5, 3);
    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, 8);
    visited.copy_to_host(&count, 8);
    const bool ok = !bad_steps && !bad && count == std::uint64_t(replays + 1) * kLayers * kPairs;
    std::printf("%s elastic cache keep=%llu hot_hits=%llu bad=%llu pairs=%llu %s\n",
                disk_label(disk), (unsigned long long)keep, (unsigned long long)hot.hits, bad,
                count, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
// Lent banks under a captured graph, with no cache: narrow passes over five experts of every layer
// lend both banks after two passes, and their misses then stay in lent slots and hit; a wide pass
// takes the banks back, reading every expert's bytes; narrow passes lend them again. Every replay
// reads every pair's bytes.
int lent_banks(DeviceContext& device, bool disk, const std::filesystem::path& path) {
    Fixture fixture(disk, path);
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.disk          = disk_reads;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 0;
    options.staging_bytes = 4096;
    options.direct_bytes  = 4096;
    options.suspendable   = true;
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    DeviceBuffer ids(kPairs * 4), failures(8), visited(8);
    failures.fill();
    visited.fill();
    const auto pass = [&] {
        for (int l = 0; l < kLayers; ++l) {
            const auto call = delivery.begin(l, static_cast<const std::int32_t*>(ids.p), kPairs, device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), call.cached_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
            listed<<<1, 256, 0, device.stream>>>(call.cached_ids, kPairs, call.cached_experts,
                                                 static_cast<unsigned long long*>(failures.p));
            delivery.await(device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), call.missing_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
            listed<<<1, 256, 0, device.stream>>>(call.missing_ids, kPairs, call.missing_experts,
                                                 static_cast<unsigned long long*>(failures.p));
            CUDA_CHECK(cudaGetLastError());
        }
    };
    std::vector<std::int32_t> routes(kPairs);
    const auto route = [&](int first, int count) {
        for (int p = 0; p < kPairs; ++p) { routes[p] = (first + p % count) % kExperts; }
        ids.copy_from_host(routes.data(), ids.bytes);
    };
    route(0, 5);
    pass();
    delivery.drain();
    delivery.prime(nullptr);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
    pass();
    CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    int replays = 0;
    const auto replay = [&](int first, int count) {
        route(first, count);
        const auto before = delivery.stats();
        CUDA_CHECK(cudaGraphLaunch(executable, device.stream));
        delivery.drain();
        ++replays;
        return delivery.stats() - before;
    };
    int bad_steps = 0;
    const auto expect = [&](bool condition, const char* what) {
        if (!condition) {
            std::printf("lent banks: %s\n", what);
            ++bad_steps;
        }
    };
    replay(0, 5);
    replay(0, 5);
    expect(delivery.memory().lent_slots == 0, "two narrow passes lend nothing");
    const auto lending = replay(0, 5);
    const auto lent = delivery.memory().lent_slots;
    expect(lent >= kExperts && lending.lent_admissions == kLayers * 5,
           "the third narrow pass lends both banks and its misses enter them");
    const auto held = replay(0, 5);
    expect(held.hits == kLayers * 5 && held.misses == 0, "lent slots hit");
    const auto moved = replay(3, 5);
    expect(moved.misses == kLayers * 3 && moved.lent_admissions == kLayers * 3,
           "new experts enter free lent slots");
    const auto wide = replay(0, kExperts);
    expect(wide.hits == 0 && delivery.memory().lent_slots == 0 && wide.lent_evictions != 0,
           "a wide pass reads lent slots as misses and takes the banks back");
    replay(0, 5);
    replay(0, 5);
    const auto again = replay(0, 5);
    expect(delivery.memory().lent_slots == lent && again.hits == kLayers * 5,
           "narrow passes lend the banks again");
    const auto* addresses = delivery.tables(0);
    delivery.release_device_backing();
    delivery.restore_device_backing();
    expect(delivery.tables(0) == addresses && delivery.memory().lent_slots == 0,
           "suspend returns the banks");
    replay(5, 5);
    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, 8);
    visited.copy_to_host(&count, 8);
    const auto stats = delivery.stats();
    const bool ok = !bad_steps && !bad && count == std::uint64_t(replays + 1) * kLayers * kPairs;
    std::printf(
        "%s lent banks slots=%u lent_admissions=%llu lent_evictions=%llu bad=%llu pairs=%llu %s\n",
        disk_label(disk), lent, (unsigned long long)stats.lent_admissions,
        (unsigned long long)stats.lent_evictions, bad, count, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// Every pair's expert at its table entry: its first, middle and last byte of blob 0.
__global__ void sampled(const void* const* table, const std::int32_t* ids, int pairs, int layer,
                        std::uint64_t bytes, unsigned long long* failures) {
    const int p = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= pairs || ids[p] < 0) { return; }
    const auto* data = static_cast<const unsigned char*>(table[ids[p]]);
    if (!data) {
        atomicAdd(failures, 1ull);
        return;
    }
    const std::uint64_t at[3]{0, bytes / 2, bytes - 1};
    for (const auto a : at) {
        if (data[a] != signature(layer, ids[p], 0, a)) { atomicAdd(failures, 1ull); }
    }
}

// Layers of two sizes, 64 KiB experts in layers 0 and 1 and 32 KiB ones in layers 2 and 3, 64
// each: the cache gives every layer as many slots, each its own size, and an expert enters only a
// slot of its size. An explicit cache of eight slots per layer holds 32 slots where slots of the
// largest expert would hold 24; once every layer's eight experts fill them, a strong miss of layer
// 2 takes a slot of its own pool and layers 0 and 1 keep theirs. An elastic cache of every expert
// gives back at least what is asked and keeps each layer's routed experts; it gives back
// everything and takes it again. Every pair reads its expert's bytes.
int slot_pools(DeviceContext& device) {
    constexpr int layer_count = 4, experts = 64;
    const auto size = [](int layer) { return std::uint64_t(layer < 2 ? 65536 : 32768); };
    std::vector<std::unique_ptr<PinnedHostBuffer>> sources;
    std::vector<ExpertDeliveryLayer> layers(layer_count);
    for (int l = 0; l < layer_count; ++l) {
        auto& layer   = layers[std::size_t(l)];
        layer.aliases = {{0, 0}};
        sources.push_back(std::make_unique<PinnedHostBuffer>(std::size_t(experts * size(l))));
        auto* base = static_cast<std::byte*>(sources.back()->data());
        for (int e = 0; e < experts; ++e) {
            auto* data = base + std::uint64_t(e) * size(l);
            for (std::uint64_t at = 0; at < size(l); ++at) {
                data[at] = std::byte(signature(l, e, 0, at));
            }
            layer.experts.push_back(
                {ExpertBlob{.pinned        = data,
                            .pinned_region = reinterpret_cast<std::uintptr_t>(base),
                            .bytes         = size(l)}});
        }
    }
    int failures      = 0;
    const auto expect = [&](bool condition, const char* what) {
        if (!condition) {
            std::printf("slot pools: %s\n", what);
            ++failures;
        }
    };
    DeviceBuffer ids(64 * 4), bad(8);
    bad.fill();
    const auto run_call = [&](ExpertDelivery& delivery, int layer,
                              const std::vector<std::int32_t>& routed) {
        ids.copy_from_host(routed.data(), routed.size() * 4);
        const auto before = delivery.stats();
        const auto call =
            delivery.begin(std::size_t(layer), static_cast<const std::int32_t*>(ids.p),
                           std::uint32_t(routed.size()), device.stream);
        sampled<<<1, 64, 0, device.stream>>>(delivery.tables(std::size_t(layer)), call.cached_ids,
                                             int(routed.size()), layer, size(layer),
                                             static_cast<unsigned long long*>(bad.p));
        delivery.await(device.stream);
        sampled<<<1, 64, 0, device.stream>>>(delivery.tables(std::size_t(layer)), call.missing_ids,
                                             int(routed.size()), layer, size(layer),
                                             static_cast<unsigned long long*>(bad.p));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        delivery.drain();
        return delivery.stats() - before;
    };
    const std::vector<std::int32_t> eight{0, 1, 2, 3, 4, 5, 6, 7};
    const auto pass = [&](ExpertDelivery& delivery) {
        ExpertDeliveryStats total;
        for (int l = 0; l < layer_count; ++l) { total = total + run_call(delivery, l, eight); }
        return total;
    };
    {
        ExpertDeliveryOptions options;
        options.copy_kernel = copy_kernel;
        options.pair_capacity = 64;
        options.cache_bytes   = 2 * 8 * size(0) + 2 * 8 * size(2);
        options.lend_banks    = false;
        options.tier.every    = 0; // admissions only
        ExpertDelivery delivery(device.rank(0), {}, layers, options);
        expect(delivery.memory().cache_slots == 32, "eight slots of its own size for every layer");
        expect(pass(delivery).admissions == 32, "every layer's eight experts enter free slots");
        expect(pass(delivery).hits == 32, "and hit");
        const auto strong = run_call(delivery, 2, std::vector<std::int32_t>(20, 9));
        expect(strong.admissions == 1 && strong.evictions == 1, "a strong miss takes a slot");
        const auto rest = pass(delivery);
        expect(rest.hits == 31 && rest.misses == 1, "it took one of its own size");
    }
    {
        ExpertDeliveryOptions options;
        options.copy_kernel = copy_kernel;
        options.pair_capacity = 64;
        options.cache_bytes   = 64ULL << 20; // every expert
        options.suspendable   = true;
        options.elastic       = true;
        options.lend_banks    = false;
        ExpertDelivery delivery(device.rank(0), {}, layers, options);
        delivery.prime(nullptr);
        const auto full = delivery.memory();
        expect(full.cache_slots == layer_count * experts, "the elastic cache holds every expert");
        pass(delivery);
        expect(pass(delivery).hits == 32, "the routed experts hit");
        const std::uint64_t ask = 4ULL << 20;
        const auto freed        = delivery.shrink_cache(ask);
        const auto kept         = delivery.memory();
        expect(freed >= ask && kept.cache_bytes == full.cache_bytes - freed &&
                   kept.cache_slots < full.cache_slots,
               "shrinking gives back what is asked");
        expect(pass(delivery).hits == 32, "every layer keeps its routed experts");
        delivery.shrink_cache(std::uint64_t(1) << 40);
        expect(delivery.memory().cache_slots == 0 && delivery.memory().cache_bytes == 0,
               "everything goes back");
        expect(pass(delivery).hits == 0, "an empty cache serves from the banks");
        expect(delivery.grow_cache() == full.cache_bytes &&
                   delivery.memory().cache_slots == full.cache_slots,
               "growing takes it back");
        pass(delivery);
        expect(pass(delivery).hits == 32, "the grown slots fill and hit");
    }
    unsigned long long wrong = 0;
    bad.copy_to_host(&wrong, 8);
    expect(wrong == 0, "every pair reads its expert");
    std::printf("slot pools bad=%llu %s\n", wrong, failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}

// Entries of alias `alias` (of `experts` per alias) that are set and not a multiple of `bytes`.
__global__ void misaligned(const void* const* table, int alias, int experts, std::uint64_t bytes,
                           unsigned long long* count) {
    const int e = threadIdx.x;
    if (e >= experts) { return; }
    const void* entry = table[alias * experts + e];
    if (entry && reinterpret_cast<std::uintptr_t>(entry) % bytes) { atomicAdd(count, 1ull); }
}

// alias_aligned() against the entries the delivery writes, in its banks (a wide call), cache slots
// and lent slots (narrow calls): layer 0 has equal 4,096-byte blobs; layer 1 equal 1,028-byte
// [gate; up] blobs, a bank stride of whole 4 bytes but not of 16; layer 2 its up alias 8 bytes in;
// layer 3 blobs of unequal sizes that are not whole 16 bytes, which the banks place at a rounded
// stride.
int alignment(DeviceContext& device) {
    constexpr int layer_count = 4, experts = 8, aliases = 4;
    const auto bytes = [](int layer, int expert, int blob) -> std::uint64_t {
        if (layer == 1) { return blob ? 2048 : 1028; }
        if (layer == 3) { return 1000 + 4 * std::uint64_t(expert) + 12 * std::uint64_t(blob); }
        return 4096;
    };
    std::vector<std::unique_ptr<PinnedHostBuffer>> sources;
    std::vector<ExpertDeliveryLayer> layers(layer_count);
    for (int l = 0; l < layer_count; ++l) {
        auto& layer   = layers[std::size_t(l)];
        layer.aliases = {{0, 0}, {0, l == 2 ? 8u : 512u}, {0, 0}, {1, 0}};
        for (int b = 0; b < 2; ++b) {
            std::uint64_t total = 0;
            for (int e = 0; e < experts; ++e) { total += bytes(l, e, b); }
            sources.push_back(std::make_unique<PinnedHostBuffer>(std::size_t(total)));
        }
        auto* gate_up = static_cast<std::byte*>(sources[sources.size() - 2]->data());
        auto* down    = static_cast<std::byte*>(sources.back()->data());
        std::byte* at[2] = {gate_up, down};
        for (int e = 0; e < experts; ++e) {
            std::vector<ExpertBlob> expert;
            for (int b = 0; b < 2; ++b) {
                std::memset(at[b], 0, bytes(l, e, b));
                expert.push_back(ExpertBlob{
                    .pinned        = at[b],
                    .pinned_region = reinterpret_cast<std::uintptr_t>(b ? down : gate_up),
                    .bytes         = bytes(l, e, b),
                    .zero_tail     = 256});
                at[b] += bytes(l, e, b);
            }
            layer.experts.push_back(std::move(expert));
        }
    }
    int failures      = 0;
    const auto expect = [&](bool condition, const char* what) {
        if (!condition) {
            std::printf("alignment: %s\n", what);
            ++failures;
        }
    };
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.pair_capacity = 64;
    options.cache_bytes   = 64ULL << 10; // fewer slots than experts: narrow calls also lend banks
    ExpertDelivery delivery(device.rank(0), {}, layers, options);
    bool predicted[layer_count][aliases];
    for (int l = 0; l < layer_count; ++l) {
        for (int a = 0; a < aliases; ++a) { predicted[l][a] = delivery.alias_aligned(l, a, 16); }
    }
    expect(predicted[0][0] && predicted[0][1] && predicted[0][2] && predicted[0][3],
           "equal 4,096-byte blobs are aligned");
    expect(!predicted[1][0] && !predicted[1][1] && !predicted[1][2] && predicted[1][3],
           "a 1,028-byte stride is not, the down blob's 2,048 is");
    expect(delivery.alias_aligned(1, 0, 4), "a 1,028-byte stride is a whole number of 4 bytes");
    expect(predicted[2][0] && !predicted[2][1] && predicted[2][2] && predicted[2][3],
           "an alias 8 bytes in is not");
    expect(predicted[3][0] && predicted[3][1] && predicted[3][2] && predicted[3][3],
           "unequal blobs sit at a rounded stride");
    DeviceBuffer ids(64 * 4), counts(layer_count * aliases * 8);
    counts.fill();
    const auto call = [&](int layer, const std::vector<std::int32_t>& routed) {
        ids.copy_from_host(routed.data(), routed.size() * 4);
        (void)delivery.begin(std::size_t(layer), static_cast<const std::int32_t*>(ids.p),
                             std::uint32_t(routed.size()), device.stream);
        delivery.await(device.stream);
        for (int a = 0; a < aliases; ++a) {
            misaligned<<<1, experts, 0, device.stream>>>(
                delivery.tables(std::size_t(layer)), a, experts, 16,
                static_cast<unsigned long long*>(counts.p) + layer * aliases + a);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        delivery.drain();
    };
    for (int round = 0; round < 3; ++round) {
        for (int l = 0; l < layer_count; ++l) {
            call(l, {0, 1, 2, 3, 4, 5, 6, 7}); // wide: the layer bank
            call(l, {1, 2});                     // narrow: slots
            call(l, {5, 6, 7});
        }
    }
    unsigned long long count[layer_count][aliases]{};
    counts.copy_to_host(count, sizeof(count));
    for (int l = 0; l < layer_count; ++l) {
        for (int a = 0; a < aliases; ++a) {
            if (predicted[l][a]) {
                expect(count[l][a] == 0, "an entry of an aligned alias is not");
            }
        }
    }
    expect(count[1][0] != 0 && count[2][1] != 0, "the refused aliases do hold unaligned entries");
    std::printf("alignment unaligned entries: layer 1 gate %llu, layer 2 up %llu %s\n", count[1][0],
                count[2][1], failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}

// NMR1 experts through the whole delivery: pinned-arena and sidecar-file blobs decode on
// the GPU into slots and banks, the compressed tier retains and serves them, and elastic
// shrink/grow drops and restores the tier without losing a byte.
constexpr int kRLayers = 2, kRExperts = 8, kRPairs = 64;
constexpr std::uint32_t kRRaw = 2 * std::uint32_t(kMxfp4SegmentBytes);

__global__ void rans_inspect(const void* const* table, const std::int32_t* ids, int pairs,
                             const unsigned char* expected, int layer,
                             unsigned long long* failures, unsigned long long* visited) {
    const int p = blockIdx.x;
    if (p >= pairs || ids[p] < 0) { return; }
    const int expert = ids[p];
    if (threadIdx.x == 0) { atomicAdd(visited, 1ull); }
    for (int b = 0; b < 2; ++b) {
        const auto* data = static_cast<const unsigned char*>(table[b * kRExperts + expert]);
        if (!data) { if (!threadIdx.x) { atomicAdd(failures, 1ull); } continue; }
        const auto* want = expected + ((std::size_t(layer) * kRExperts + expert) * 2 + b) * kRRaw;
        for (std::uint32_t at = threadIdx.x; at < kRRaw; at += blockDim.x) {
            if (data[at] != want[at]) { atomicAdd(failures, 1ull); }
        }
        const auto* next_want =
            expected + ((std::size_t(layer) * kRExperts + expert + 1) * 2 + b) * kRRaw;
        for (int at = int(threadIdx.x); at < kTail; at += int(blockDim.x)) {
            const unsigned char value = data[kRRaw + at];
            if (value && (expert + 1 == kRExperts || value != next_want[at])) {
                atomicAdd(failures, 1ull);
            }
        }
    }
}

std::vector<unsigned char> rans_blob(int layer, int expert, int blob) {
    std::vector<unsigned char> raw(kRRaw);
    std::uint64_t state = 0x9e3779b97f4a7c15ull + std::uint64_t(layer * 131 + expert * 17 + blob);
    const auto next = [&] {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        return std::uint32_t(state >> 32);
    };
    static constexpr unsigned char kNibble[32] = {0,0,0,0,1,1,1,2,2,3,4,5,6,7,8,8,
                                                  9,9,10,10,11,12,13,14,15,0,1,2,8,9,3,11};
    for (std::size_t at = 0; at < raw.size(); at += kMxfp4BlockBytes) {
        const std::uint32_t r = next() % 100;
        raw[at] = r < 8 ? 117 : r < 22 ? 119 : r < 62 ? 120 : r < 86 ? 121 : r < 96 ? 122 : 124;
        for (int j = 1; j <= 16; ++j) {
            raw[at + j] = static_cast<unsigned char>(kNibble[next() & 31] | (kNibble[next() & 31] << 4));
        }
    }
    return raw;
}

int rans_delivery(DeviceContext& device, const std::filesystem::path& path) {
    if (vmm::granularity(device.device) == 0) { return 0; }
    std::vector<unsigned char> expected;
    std::vector<ExpertDeliveryLayer> layers;
    std::vector<std::unique_ptr<PinnedHostBuffer>> pinned;
    const auto sidecar = path / "rans-sidecar.bin";
    std::ofstream out(sidecar, std::ios::binary);
    if (!out) { return 1; }
    std::uint64_t file_at = 0;
    std::vector<unsigned char> wire(kRRaw);
    for (int l = 0; l < kRLayers; ++l) {
        ExpertDeliveryLayer layer;
        layer.aliases = {{0, 0}, {1, 0}};
        // One pinned arena a layer: blobs at 256-byte offsets, as the load compaction lays them.
        pinned.push_back(std::make_unique<PinnedHostBuffer>(std::size_t(kRExperts) * 2 * kRRaw));
        auto* arena = static_cast<std::byte*>(pinned.back()->data());
        std::size_t cursor = 0;
        for (int e = 0; e < kRExperts; ++e) {
            std::vector<ExpertBlob> expert;
            for (int b = 0; b < 2; ++b) {
                auto raw = rans_blob(l, e, b);
                expected.insert(expected.end(), raw.begin(), raw.end());
                ExpertBlob blob;
                blob.bytes = kRRaw;
                blob.zero_tail = kTail;
                const std::uint32_t stored = mxfp4_rans_encode(raw.data(), kRRaw, wire.data());
                if (stored == kRRaw) { return 1; }
                if (e < kRExperts / 2) {
                    std::memcpy(arena + cursor, wire.data(), stored);
                    blob.pinned = arena + cursor;
                    blob.pinned_region = reinterpret_cast<std::uintptr_t>(arena);
                    blob.origin = {{0, file_at, stored}};
                    blob.origin_stored = stored;
                    cursor += (stored + 255) / 256 * 256;
                } else {
                    blob.extents = {{0, file_at, stored}};
                }
                out.write(reinterpret_cast<const char*>(wire.data()), stored);
                file_at += stored;
                blob.stored_bytes = stored;
                expert.push_back(std::move(blob));
            }
            layer.experts.push_back(std::move(expert));
        }
        layers.push_back(std::move(layer));
    }
    out.close();
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.pair_capacity = kRPairs;
    options.top_k = 4;
    options.tier.cost_aware = true;
    options.lock_primed = true;
    options.elastic = true;
    options.rans_vram_bytes = 4ULL << 20;
    options.cache_bytes = 3ULL << 20;
    options.staging_bytes = 256ULL << 10;
    ExpertDelivery delivery(device.rank(0), {sidecar}, std::move(layers), options);
    DeviceBuffer ids(kRPairs * 4), failures(8), visited(8), want(expected.size());
    want.copy_from_host(expected.data(), expected.size());
    failures.fill();
    visited.fill();
    std::vector<std::vector<std::uint64_t>> profile(kRLayers,
                                                    std::vector<std::uint64_t>(kRExperts, 1));
    delivery.prime(&profile);
    const auto check = [&](const char* what) {
        for (int round = 0; round < 3; ++round) {
            std::array<std::int32_t, kRPairs> routed{};
            for (int i = 0; i < kRPairs; ++i) { routed[i] = (i * 7 + round * 3) % kRExperts; }
            ids.copy_from_host(routed.data(), sizeof(routed));
            for (int l = 0; l < kRLayers; ++l) {
                const auto call = delivery.begin(
                    l, static_cast<const std::int32_t*>(ids.p), kRPairs, device.stream);
                rans_inspect<<<kRPairs, 64, 0, device.stream>>>(
                    delivery.tables(l), call.cached_ids, kRPairs,
                    static_cast<const unsigned char*>(want.p), l,
                    static_cast<unsigned long long*>(failures.p),
                    static_cast<unsigned long long*>(visited.p));
                delivery.await(device.stream);
                rans_inspect<<<kRPairs, 64, 0, device.stream>>>(
                    delivery.tables(l), call.missing_ids, kRPairs,
                    static_cast<const unsigned char*>(want.p), l,
                    static_cast<unsigned long long*>(failures.p),
                    static_cast<unsigned long long*>(visited.p));
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        unsigned long long bad = 0;
        failures.copy_to_host(&bad, sizeof(bad));
        std::printf("rans delivery %s: errors=%llu\n", what, bad);
        return bad != 0;
    };
    int failed = check("prime and passes");
    const auto memory = delivery.memory();
    std::printf("rans delivery: slots=%u locked=%u tier blobs=%u experts=%u unique=%u "
                "compressed=%llu MiB staging=%llu MiB\n",
                memory.cache_slots, memory.locked_slots, memory.compressed_blobs,
                memory.compressed_experts, memory.compressed_unique,
                static_cast<unsigned long long>(memory.compressed_bytes >> 20),
                static_cast<unsigned long long>(memory.rans_staging_bytes >> 20));
    if (!memory.compressed_bytes || !memory.compressed_blobs || !memory.locked_slots) {
        failed = 1;
    }
    const auto slots_before = memory.cache_slots;
    if (delivery.shrink_cache(64ULL << 20) == 0) { failed = 1; }
    const auto shrunk = delivery.memory();
    if (shrunk.compressed_bytes != 0 || shrunk.cache_slots >= slots_before) { failed = 1; }
    failed |= check("after shrink");
    delivery.grow_cache();
    const auto grown = delivery.memory();
    if (grown.cache_slots < slots_before || !grown.compressed_bytes) { failed = 1; }
    failed |= check("after grow");
    const auto stats = delivery.stats();
    // Stored bytes crossed the bus, not raw bytes: well under the raw volume routed.
    if (!stats.misses || stats.copied_bytes >= stats.misses * std::uint64_t(kRRaw)) {
        failed = 1;
    }
    return failed;
}

// FXS exclusive VRAM<->Host-RAM swap with zero-lock SLRU across persistent + lent VRAM slots,
// CUDA Graph capture/replay, concurrent CPU-share host reads, wide-call bank reclaim, and
// elastic shrink/grow: zero file misses during steady-state decode and bit-exact payloads.
int fxs_exclusive(DeviceContext& device, const std::filesystem::path& path) {
    if (vmm::granularity(device.device) == 0) { return 0; }
    Fixture fixture(true, path, 0); // equal blob sizes across layers -> single pool
    constexpr std::uint32_t kHostBlobSz   = (kGu + 255u) / 256u * 256u;
    constexpr std::size_t kPinnedExperts  = 34; // bottom 34 experts in host RAM
    constexpr std::size_t kFreeHostBlobs  = 16;
    constexpr std::size_t kTotalHostBlobs = kPinnedExperts * 2 + kFreeHostBlobs;
    PinnedHostBuffer host_arena(kTotalHostBlobs * kHostBlobSz);
    std::memset(host_arena.data(), 0, host_arena.size());
    auto* arena_base = static_cast<std::byte*>(host_arena.data());
    const auto region_key = reinterpret_cast<std::uintptr_t>(arena_base);
    FxsHostPool host_pool;
    host_pool.normal_bytes = kHostBlobSz;
    host_pool.large_bytes  = kHostBlobSz;

    // Populate bottom 34 experts (layers 0..3, higher expert ids first) into per-blob host swap
    // slots; leave the top 30 experts unpinned so prime() loads them exclusively into VRAM.
    std::size_t placed_experts = 0, slot_cursor = 0;
    for (int e = kExperts - 1; e >= 0 && placed_experts < kPinnedExperts; --e) {
        for (int l = 0; l < kLayers && placed_experts < kPinnedExperts; ++l) {
            auto& blobs = fixture.layers[std::size_t(l)].experts[std::size_t(e)];
            for (int b = 0; b < 2; ++b) {
                std::byte* slot_ptr = arena_base + slot_cursor * kHostBlobSz;
                for (std::uint64_t i = 0; i < blobs[std::size_t(b)].bytes; ++i) {
                    slot_ptr[i] = std::byte(signature(l, e, b, i));
                }
                blobs[std::size_t(b)].origin        = blobs[std::size_t(b)].extents;
                blobs[std::size_t(b)].extents.clear();
                blobs[std::size_t(b)].pinned        = slot_ptr;
                blobs[std::size_t(b)].pinned_region = region_key;
                host_pool.slots.push_back(FxsHostSlot{
                    slot_ptr, nullptr, region_key, kHostBlobSz, 0u, l, e, std::int8_t(b)});
                ++slot_cursor;
            }
            ++placed_experts;
        }
    }
    for (std::size_t i = 0; i < kFreeHostBlobs; ++i) {
        std::byte* slot_ptr = arena_base + (slot_cursor + i) * kHostBlobSz;
        const auto idx = std::int32_t(host_pool.slots.size());
        host_pool.slots.push_back(
            FxsHostSlot{slot_ptr, nullptr, region_key, kHostBlobSz, 0u, -1, -1, -1});
        host_pool.free_slots[0].push_back(idx);
    }

    // CPU-share checker for step=0 equal-sized layers.
    class EqualPairEcho final : public ExpertCpuProducts {
    public:
        bool supports(std::size_t) const override { return true; }
        Done compute(const Work& work) override {
            auto* out          = reinterpret_cast<std::int32_t*>(work.products);
            const auto* inputs = reinterpret_cast<const std::int32_t*>(work.inputs);
            for (std::size_t p = 0; p < work.ids.size(); ++p) {
                out[p] = -1;
                if (inputs[p] != work.ids[p]) { ++bad; }
                for (std::size_t i = 0; i < work.experts.size(); ++i) {
                    if (work.experts[i] == work.ids[p]) { out[p] = work.ids[p]; }
                }
            }
            for (std::size_t i = 0; i < work.experts.size(); ++i) {
                for (int b = 0; b < 2; ++b) {
                    const auto bytes = b ? kDown : kGu;
                    const auto* data =
                        reinterpret_cast<const unsigned char*>(work.blobs[i][std::size_t(b)]);
                    for (const std::uint64_t at : {std::uint64_t(0), bytes / 2, bytes - 1}) {
                        if (data[at] != signature(int(work.layer), work.experts[i], b, at)) { ++bad; }
                    }
                }
            }
            ++calls;
            return {work.ids.size() * 4, 1.0};
        }
        std::uint64_t bad = 0, calls = 0;
    } echo;

    ExpertDeliveryOptions options;
    options.copy_kernel       = copy_kernel;
    options.pair_capacity     = kPairs;
    options.top_k             = 4;
    options.cache_bytes       = 2ULL << 20; // ~9 persistent slots + 30 lent slots = 39 VRAM slots
    options.staging_bytes     = 256ULL << 10;
    options.elastic           = true;
    options.fxs               = true;
    options.fxs_host          = &host_pool;
    options.cpu.products      = &echo;
    options.cpu.input_bytes   = kPairs * 4;
    options.cpu.product_bytes = kPairs * 4;
    options.cpu.share         = 0.25;
    options.cpu.threads       = 2;
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);

    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts));
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts; ++e) { profile[std::size_t(l)][std::size_t(e)] = 100 - e; }
    }
    delivery.prime(&profile);

    DeviceBuffer ids(kPairs * 4), failures(8), visited(8), cpu_pairs(8);
    failures.fill();
    visited.fill();
    cpu_pairs.fill();
    const auto pass = [&](bool with_cpu) {
        for (int l = 0; l < kLayers; ++l) {
            const auto* id = static_cast<const std::int32_t*>(ids.p);
            const ExpertDelivery::Input input{id, kPairs * 4};
            const auto call =
                with_cpu ? delivery.begin(l, id, kPairs, device.stream, {&input, 1})
                         : delivery.begin(l, id, kPairs, device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(
                delivery.tables(l), call.cached_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p),
                static_cast<unsigned long long*>(visited.p), 0);
            delivery.await(device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(
                delivery.tables(l), call.missing_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p),
                static_cast<unsigned long long*>(visited.p), 0);
            if (with_cpu) {
                partition<<<kPairs / 256, 256, 0, device.stream>>>(
                    id, call.cached_ids, call.missing_ids,
                    static_cast<const std::int32_t*>(call.products), call.cpu, kPairs,
                    static_cast<unsigned long long*>(failures.p),
                    static_cast<unsigned long long*>(cpu_pairs.p));
            }
            CUDA_CHECK(cudaGetLastError());
        }
    };
    std::vector<std::int32_t> routes(kPairs);
    const auto route = [&](int first, int count) {
        for (int p = 0; p < kPairs; ++p) { routes[p] = (first + p % count) % kExperts; }
        ids.copy_from_host(routes.data(), ids.bytes);
    };
    // Warm kernels then capture CUDA Graph for narrow FXS decode passes with CPU share.
    route(0, 4);
    pass(true);
    delivery.drain();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
    pass(true);
    CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    const auto before_decode = delivery.stats();
    // Rotate through all 16 experts per layer across 16 passes -> forces continuous FXS D2H/H2D swaps.
    for (int iter = 0; iter < 16; ++iter) {
        route((iter * 3) % kExperts, 5);
        CUDA_CHECK(cudaGraphLaunch(exec, device.stream));
        delivery.drain();
    }
    const auto decode_delta = delivery.stats() - before_decode;

    // Exercise wide call (reclaims banks) + elastic shrink/grow + return to narrow passes.
    route(0, kExperts);
    pass(false);
    delivery.drain();
    (void)delivery.shrink_cache(vmm::granularity(device.device));
    route(2, 5);
    CUDA_CHECK(cudaGraphLaunch(exec, device.stream));
    delivery.drain();
    (void)delivery.grow_cache();
    route(9, 5);
    CUDA_CHECK(cudaGraphLaunch(exec, device.stream));
    delivery.drain();

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));

    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, sizeof(bad));
    visited.copy_to_host(&count, sizeof(count));
    const bool ok = !bad && !echo.bad && echo.calls != 0 &&
                    decode_delta.fxs_swaps > 0 && decode_delta.fxs_d2h_bytes > 0 &&
                    decode_delta.file_miss_count == 0;
    std::printf("fxs exclusive bad=%llu echo_bad=%llu swaps=%llu d2h_bytes=%llu "
                "decode_file_misses=%llu decode_ram_misses=%llu %s\n",
                bad, (unsigned long long)echo.bad, (unsigned long long)decode_delta.fxs_swaps,
                (unsigned long long)decode_delta.fxs_d2h_bytes,
                (unsigned long long)decode_delta.file_miss_count,
                (unsigned long long)decode_delta.ram_miss_count, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int fxs_cpu_miss_promotion(DeviceContext& device, const std::filesystem::path& path) {
    if (vmm::granularity(device.device) == 0) { return 0; }
    Fixture fixture(true, path, 0);
    constexpr std::uint32_t kHostBlobSz   = (kGu + 255u) / 256u * 256u;
    constexpr std::size_t kPinnedExperts  = 34;
    constexpr std::size_t kFreeHostBlobs  = 16;
    constexpr std::size_t kTotalHostBlobs = kPinnedExperts * 2 + kFreeHostBlobs;
    PinnedHostBuffer host_arena(kTotalHostBlobs * kHostBlobSz);
    std::memset(host_arena.data(), 0, host_arena.size());
    auto* arena_base = static_cast<std::byte*>(host_arena.data());
    const auto region_key = reinterpret_cast<std::uintptr_t>(arena_base);
    FxsHostPool host_pool;
    host_pool.normal_bytes = kHostBlobSz;
    host_pool.large_bytes  = kHostBlobSz;

    std::size_t placed_experts = 0, slot_cursor = 0;
    for (int e = kExperts - 1; e >= 0 && placed_experts < kPinnedExperts; --e) {
        for (int l = 0; l < kLayers && placed_experts < kPinnedExperts; ++l) {
            auto& blobs = fixture.layers[std::size_t(l)].experts[std::size_t(e)];
            for (int b = 0; b < 2; ++b) {
                std::byte* slot_ptr = arena_base + slot_cursor * kHostBlobSz;
                for (std::uint64_t i = 0; i < blobs[std::size_t(b)].bytes; ++i) {
                    slot_ptr[i] = std::byte(signature(l, e, b, i));
                }
                blobs[std::size_t(b)].origin        = blobs[std::size_t(b)].extents;
                blobs[std::size_t(b)].extents.clear();
                blobs[std::size_t(b)].pinned        = slot_ptr;
                blobs[std::size_t(b)].pinned_region = region_key;
                host_pool.slots.push_back(FxsHostSlot{
                    slot_ptr, nullptr, region_key, kHostBlobSz, 0u, l, e, std::int8_t(b)});
                ++slot_cursor;
            }
            ++placed_experts;
        }
    }
    for (std::size_t i = 0; i < kFreeHostBlobs; ++i) {
        std::byte* slot_ptr = arena_base + (slot_cursor + i) * kHostBlobSz;
        const auto idx = std::int32_t(host_pool.slots.size());
        host_pool.slots.push_back(
            FxsHostSlot{slot_ptr, nullptr, region_key, kHostBlobSz, 0u, -1, -1, -1});
        host_pool.free_slots[0].push_back(idx);
    }

    class FastCpuEcho final : public ExpertCpuProducts {
    public:
        bool supports(std::size_t) const override { return true; }
        Done compute(const Work& work) override {
            auto* out          = reinterpret_cast<std::int32_t*>(work.products);
            const auto* inputs = reinterpret_cast<const std::int32_t*>(work.inputs);
            for (std::size_t p = 0; p < work.ids.size(); ++p) {
                out[p] = -1;
                if (inputs[p] != work.ids[p]) { ++bad; }
                for (std::size_t i = 0; i < work.experts.size(); ++i) {
                    if (work.experts[i] == work.ids[p]) { out[p] = work.ids[p]; }
                }
            }
            return {work.ids.size() * 4, 1.0};
        }
        std::uint64_t bad = 0;
    } echo;

    ExpertDeliveryOptions options;
    options.copy_kernel       = copy_kernel;
    options.pair_capacity     = kPairs;
    options.top_k             = 4;
    options.cache_bytes       = 2ULL << 20;
    options.staging_bytes     = 256ULL << 10;
    options.elastic           = true;
    options.fxs               = true;
    options.fxs_host          = &host_pool;
    options.cpu.products      = &echo;
    options.cpu.input_bytes   = kPairs * 4;
    options.cpu.product_bytes = kPairs * 4;
    options.cpu.share         = 1.0;
    options.cpu.threads       = 2;
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);

    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts));
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts; ++e) { profile[std::size_t(l)][std::size_t(e)] = 100 - e; }
    }
    delivery.prime(&profile);

    DeviceBuffer ids(kPairs * 4), failures(8), visited(8), cpu_pairs(8);
    failures.fill();
    visited.fill();
    cpu_pairs.fill();
    std::vector<std::int32_t> routes(kPairs);
    const auto run_pass = [&](std::initializer_list<int> set) {
        std::vector<int> v(set);
        for (int p = 0; p < kPairs; ++p) { routes[p] = v[std::size_t(p) % v.size()]; }
        ids.copy_from_host(routes.data(), ids.bytes);
        const auto before = delivery.stats();
        for (int l = 0; l < kLayers; ++l) {
            const auto* id = static_cast<const std::int32_t*>(ids.p);
            const ExpertDelivery::Input input{id, kPairs * 4};
            const auto call = delivery.begin(l, id, kPairs, device.stream, {&input, 1});
            inspect<<<kPairs, 32, 0, device.stream>>>(
                delivery.tables(l), call.cached_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p),
                static_cast<unsigned long long*>(visited.p), 0);
            delivery.await(device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(
                delivery.tables(l), call.missing_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p),
                static_cast<unsigned long long*>(visited.p), 0);
            partition<<<kPairs / 256, 256, 0, device.stream>>>(
                id, call.cached_ids, call.missing_ids,
                static_cast<const std::int32_t*>(call.products), call.cpu, kPairs,
                static_cast<unsigned long long*>(failures.p),
                static_cast<unsigned long long*>(cpu_pairs.p));
            CUDA_CHECK(cudaGetLastError());
        }
        delivery.drain();
        // Simulate a short end-of-token slack window (real LM head + sampling is ~840 us)
        // so EOT slack estimation passes deterministically in the synthetic 4-layer fixture.
        std::this_thread::sleep_for(std::chrono::microseconds(250));
        return delivery.stats() - before;
    };

    // Lend banks via 3 quiet hit-only passes before exercising async FXS CPU-miss promotion.
    (void)run_pass({0, 1, 2, 3});
    (void)run_pass({0, 1, 2, 3});
    (void)run_pass({0, 1, 2, 3});

    // Expert 15 is host-resident: miss 1 goes to CPU (skipped as one-off), miss 2 is STILL
    // served on CPU (cpu_promotions == 0) and nominates all 4 layers for async EOT background
    // promotion. With default fxs_bg_fills_per_token=6, all 4 layers promote after pass 2 and
    // pass 3 hits VRAM on all 4 layers with useful_fills/useful_hits.
    const auto p1 = run_pass({0, 1, 2, 15});
    const auto p2 = run_pass({0, 1, 2, 15});
    const auto p3 = run_pass({0, 1, 2, 15});

    // Expert 14: miss once on CPU, run 128 hit-only passes to decay counter (1 >> 1 == 0),
    // then verify miss 1 after decay still skips as one-off before miss 2 nominates & promotes.
    const auto d0 = run_pass({0, 1, 2, 14});
    for (int i = 0; i < 128; ++i) {
        std::vector<int> v{0, 1, 2, 3};
        for (int p = 0; p < kPairs; ++p) { routes[p] = v[std::size_t(p) % v.size()]; }
        ids.copy_from_host(routes.data(), ids.bytes);
        for (int l = 0; l < kLayers; ++l) {
            const auto* id = static_cast<const std::int32_t*>(ids.p);
            const ExpertDelivery::Input input{id, kPairs * 4};
            (void)delivery.begin(l, id, kPairs, device.stream, {&input, 1});
            delivery.await(device.stream);
        }
        delivery.drain();
    }
    // Re-establish simulated LM-head EOT slack after the tight 128-pass decay loop.
    for (int i = 0; i < 6; ++i) {
        (void)run_pass({0, 1, 2, 3});
        std::this_thread::sleep_for(std::chrono::microseconds(250));
    }
    const auto d1 = run_pass({0, 1, 2, 14});
    const auto d2 = run_pass({0, 1, 2, 14});
    const auto d3 = run_pass({0, 1, 2, 14});

    unsigned long long bad = 0;
    failures.copy_to_host(&bad, sizeof(bad));
    const bool ok =
        !bad && !echo.bad &&
        p1.cpu_experts == kLayers && p1.cpu_promotions == 0 && p1.fxs_bg_issued == 0 &&
        p2.cpu_experts == kLayers && p2.cpu_promotions == 0 &&
        p2.fxs_bg_nominations == kLayers && p2.fxs_bg_issued == kLayers &&
        p2.fxs_bg_completed == kLayers &&
        p3.misses == 0 && p3.cpu_experts == 0 && p3.fxs_bg_useful_fills == kLayers &&
        p3.fxs_bg_useful_hits == kLayers &&
        d0.cpu_experts == kLayers && d1.cpu_experts == kLayers && d1.fxs_bg_issued == 0 &&
        d2.cpu_experts == kLayers && d2.fxs_bg_nominations == kLayers &&
        d2.fxs_bg_issued == kLayers && d2.fxs_bg_completed == kLayers &&
        d3.misses == 0 && d3.cpu_experts == 0;
    std::printf("fxs cpu-miss bg promo bad=%llu echo_bad=%llu p_cpu=[%llu,%llu,%llu] "
                "p_bg=%llu d_cpu=[%llu,%llu,%llu,%llu] %s\n",
                bad, (unsigned long long)echo.bad,
                (unsigned long long)p1.cpu_experts, (unsigned long long)p2.cpu_experts,
                (unsigned long long)p3.misses,
                (unsigned long long)p2.fxs_bg_completed, (unsigned long long)d0.cpu_experts,
                (unsigned long long)d1.cpu_experts, (unsigned long long)d2.cpu_experts,
                (unsigned long long)d3.misses, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    {
        unsigned char pin = 7;
        std::vector<ExpertBlob> a(1), b(1);
        a[0].bytes = b[0].bytes = 1;
        a[0].origin = {{0, 5, 1}};
        b[0].extents = {{0, 6, 1}};
        auto fetch = [](bool hot, std::size_t, void* p) {
            *static_cast<unsigned char*>(p) = hot ? 7 : 9;
        };
        try {
            exchange_verified_pins(a, b, fetch);
            return 1;
        } catch (const std::invalid_argument&) {}
        a[0].pinned = a[0].movable_pin = &pin;
        exchange_verified_pins(a, b, fetch);
        if (pin != 9 || a[0].pinned || a[0].extents.at(0).offset != 5 ||
            b[0].pinned != &pin || b[0].origin.at(0).offset != 6) return 1;
        ExpertTier policy({4}, {0}, {.cost_aware = true});
        policy.observe(ExpertTier::Service::Ram, 260);
        policy.observe(ExpertTier::Service::File, 1560);
        policy.backing(0, 0, true);
        policy.set(0, 0, ExpertTier::State::Held);
        policy.set(0, 1, ExpertTier::State::Held);
        policy.set(0, 2, ExpertTier::State::Pending);
        policy.route(0, 0, 5);
        policy.route(0, 1, 6);
        policy.route(0, 3, 14);
        const auto swaps = policy.settle();
        if (swaps.size() != 1 || swaps[0].out != 1 || swaps[0].in != 3) return 1;
        const unsigned char busy[]{1, 1, 0, 0};
        if (policy.admission_victim(0, 3, 100, busy).expert >= 0) return 1;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { return 77; }
    try {
        DeviceContext device(0);
        if (argc == 2 && std::string(argv[1]) == "--admission-only") {
            return admission_boundaries(device);
        }
        const auto path = std::filesystem::temp_directory_path() /
            ("ninfer-expert-delivery-" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
        struct Cleanup { std::filesystem::path path; ~Cleanup() { std::filesystem::remove_all(path); } } cleanup{path};
        if (argc == 2 && std::string(argv[1]) == "--no-ready-wait") {
            return failure_control(device, path, true);
        }
        // Every scenario with the copy engine and with the copy kernel. Where copies queue behind
        // one another (serialized_copy_queue) the graph replays' engine copies could wait for
        // ever, so only the kernel runs; NINFER_MISS_COPY_KERNEL=0|1 runs only the copy it names.
        std::vector<std::optional<bool>> copies{false, true};
        if (std::getenv("NINFER_MISS_COPY_KERNEL") != nullptr) {
            copies = {std::nullopt};
        } else if (serialized_copy_queue()) {
            copies = {true};
        }
        int failures = 0;
        for (const auto copy : copies) {
            copy_kernel = copy;
            std::printf("-- %s\n", !copy ? "copies as forced" : *copy ? "copy kernel" : "copy engine");
            failures += resident_preload(device, false, path);
            failures += preload_error(device, path);
            const auto mirror = path / "mirror";
            for (const auto& reads : {ExpertDiskReads{{}, ExpertDirect::On, true},
                                      ExpertDiskReads{mirror, ExpertDirect::Off, false},
                                      ExpertDiskReads{mirror, ExpertDirect::On, true}}) {
                disk_reads = reads;
                failures += resident_preload(device, true, path);
            }
            disk_reads = {};
            if (argc == 2 && std::string(argv[1]) == "--preload-only") { continue; }
            failures += admission_boundaries(device);
            failures += rans_delivery(device, path);
            failures += fxs_exclusive(device, path);
            failures += fxs_cpu_miss_promotion(device, path);
            failures += tier_policy(device);
            failures += cpu_miss_promotion(device, path);
            failures += slot_pools(device);
            failures += alignment(device);
            for (bool disk : {false, true}) {
                for (auto cache : {0ULL, 6ULL << 20, 64ULL << 20}) {
                    failures += run(device, disk, cache, path);
                }
                failures += run(device, disk, 6ULL << 20, path, true);
                for (const double share : {0.5, 1.0}) {
                    for (const int routed : {6, 10}) {
                        failures += cpu_share(device, disk, share, path, routed);
                    }
                }
                failures += elastic_cache(device, disk, path);
                failures += lent_banks(device, disk, path);
                failures += span_prefetch(device, disk, path);
                failures += span_prefetch_ahead(device, disk, path);
                failures += lent_landing(device, disk, path);
                for (const std::uint32_t top_k : {0U, 8U}) { failures += prompt_settle(device, disk, top_k, path); }
                failures += prompt_settle(device, disk, 8, path, true);
            }
            // Disk experts read directly (into the host window), from a drive mirror, and both.
            for (const auto& reads : {ExpertDiskReads{{}, ExpertDirect::On, true},
                                      ExpertDiskReads{mirror, ExpertDirect::Off, false},
                                      ExpertDiskReads{mirror, ExpertDirect::On, true}}) {
                disk_reads = reads;
                for (auto cache : {0ULL, 6ULL << 20}) { failures += run(device, true, cache, path); }
                failures += run(device, true, 6ULL << 20, path, true);
                failures += cpu_share(device, true, 0.5, path);
                failures += lent_banks(device, true, path);
                failures += span_prefetch(device, true, path);
                failures += span_prefetch_ahead(device, true, path);
            }
            disk_reads = {};
            failures += failure_control(device, path, false);
        }
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL %s\n", error.what());
        return 1;
    }
}
