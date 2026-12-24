// Standalone GB/s harness for the Inkling-2-Mini decode-critical vector products at
// decode-realistic shapes: dense Q8_0 [6144x2304] (attention out/gate-up families), the Q6_K
// LM head [200058x2304], and NVFP4 MoE expert rows (gate/up [2304x1152], down [1152x2304]) at
// 1..8 routed pairs per token and the 28-token case. Reports achieved GB/s from CUDA events and
// memcmps the candidate output against a reference run (bit-exactness gate).
#include "core/device_buffer.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace ninfer;
namespace gguf = ops::gguf;

void check(cudaError_t s, const char* what) {
    if (s != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(s)); std::exit(1); }
}

template <typename F>
double time_ms(F&& f, int iters) {
    cudaEvent_t a, b;
    check(cudaEventCreate(&a), "event"); check(cudaEventCreate(&b), "event");
    f();
    check(cudaDeviceSynchronize(), "sync");
    check(cudaEventRecord(a), "a");
    for (int i = 0; i < iters; ++i) f();
    check(cudaEventRecord(b), "b");
    check(cudaEventSynchronize(b), "sync b");
    float ms = 0; check(cudaEventElapsedTime(&ms, a, b), "elapsed");
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms / iters;
}

std::vector<std::uint8_t> random_bytes(std::size_t n, std::mt19937& rng) {
    std::vector<std::uint8_t> v(n);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& b : v) b = static_cast<std::uint8_t>(byte(rng));
    return v;
}

struct Shape { const char* name; QType q; int rows; int k; };

void dense_case(const Shape& s, int columns, std::mt19937& rng) {
    const auto block = gguf_block_shape(s.q);
    const std::int64_t row_bytes = std::int64_t(s.k / block.elements) * block.bytes;
    const auto host = random_bytes(std::size_t(s.rows) * row_bytes + 256, rng);
    DeviceBuffer d_weight(host.size());
    check(cudaMemset(d_weight.p, 0, host.size()), "zero");
    d_weight.copy_from_host(host.data(), host.size());
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<__nv_bfloat16> x(std::size_t(s.k) * columns);
    for (auto& v : x) v = __float2bfloat16(2.0f * normal(rng));
    DeviceBuffer d_x(x.size() * 2), d_xq(gguf::vector_activation_bytes(s.k, columns));
    d_x.copy_from_host(x.data(), x.size() * 2);
    gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_x.p), s.k, columns, nullptr,
                                     d_xq.p, nullptr);
    std::vector<float> out(std::size_t(s.rows) * columns, 0.0f);
    DeviceBuffer d_out(out.size() * 4);
    const gguf::GgmlType type = ops::detail::gguf_type(s.q);
    gguf::VectorOutput vo;
    vo.f32 = static_cast<float*>(d_out.p);
    vo.column_stride = s.rows;
    gguf::vector_product(type, d_weight.p, row_bytes, s.rows, s.k, d_xq.p, columns, vo, nullptr);
    check(cudaDeviceSynchronize(), "warm");
    std::vector<float> ref = [&] { std::vector<float> v(out.size()); d_out.copy_to_host(v.data(), v.size() * 4); return v; }();
    const int iters = std::max(20, int(2000 / std::max(1, s.rows / 4096)));
    const double ms = time_ms([&] {
        gguf::vector_product(type, d_weight.p, row_bytes, s.rows, s.k, d_xq.p, columns, vo, nullptr);
    }, iters);
    gguf::vector_product(type, d_weight.p, row_bytes, s.rows, s.k, d_xq.p, columns, vo, nullptr);
    check(cudaDeviceSynchronize(), "after");
    std::vector<float> got(out.size());
    d_out.copy_to_host(got.data(), got.size() * 4);
    const bool same = std::memcmp(ref.data(), got.data(), got.size() * 4) == 0;
    const double bytes = double(s.rows) * row_bytes;
    std::printf("dense %-6s rows=%6d k=%4d cols=%d  %8.2f us  %7.1f GB/s  memcmp=%d\n",
                s.name, s.rows, s.k, columns, ms * 1e3, bytes / (ms * 1e-3) / 1e9, int(same));
}

void moe_case(int tokens, int rows, int k, const char* what, std::mt19937& rng) {
    constexpr int kExperts = 128, kTopK = 8;
    const QType q = QType::GGUF_NVFP4;
    const auto block = gguf_block_shape(q);
    const std::int64_t row_bytes = std::int64_t(k / block.elements) * block.bytes;
    const int pairs = tokens * kTopK;
    std::vector<std::vector<std::uint8_t>> banks;
    std::vector<DeviceBuffer> d_banks;
    std::vector<const void*> table(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        auto host = random_bytes(std::size_t(rows) * row_bytes + 256, rng);
        d_banks.emplace_back(host.size());
        check(cudaMemset(d_banks.back().p, 0, host.size()), "zero");
        d_banks.back().copy_from_host(host.data(), host.size());
        table[std::size_t(e)] = d_banks.back().p;
    }
    DeviceBuffer d_table(table.size() * sizeof(void*));
    d_table.copy_from_host(table.data(), table.size() * sizeof(void*));
    const gguf::MoeTable moe{static_cast<const void* const*>(d_table.p), row_bytes, rows, k};
    std::vector<std::int32_t> ids(pairs);
    // GBPS_DISTINCT > 0: that many distinct experts; default Inkling-like overlap (~40).
    const int distinct = std::getenv("GBPS_DISTINCT") ? std::atoi(std::getenv("GBPS_DISTINCT")) : 40;
    for (int t = 0; t < tokens; ++t)
        for (int j = 0; j < kTopK; ++j) ids[std::size_t(t) * kTopK + j] = (j * 5 + t) % distinct;
    DeviceBuffer d_ids(ids.size() * 4);
    d_ids.copy_from_host(ids.data(), ids.size() * 4);
    DeviceBuffer d_routing(gguf::moe_routing_bytes(kExperts, pairs));
    const gguf::MoeRouting routing = gguf::moe_sort_routes(
        static_cast<const std::int32_t*>(d_ids.p), pairs, kExperts, d_routing.p, nullptr);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<__nv_bfloat16> x(std::size_t(k) * tokens);
    for (auto& v : x) v = __float2bfloat16(2.0f * normal(rng));
    DeviceBuffer d_x(x.size() * 2), d_xq(gguf::vector_activation_bytes(k, tokens));
    d_x.copy_from_host(x.data(), x.size() * 2);
    gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_x.p), k, tokens, nullptr,
                                     d_xq.p, nullptr);
    std::vector<float> out(std::size_t(pairs) * rows, 0.0f);
    DeviceBuffer d_out(out.size() * 4);
    const gguf::GgmlType type = ops::detail::gguf_type(q);
    gguf::MoeOutput mo;
    mo.f32 = static_cast<float*>(d_out.p);
    const int chunk = std::getenv("GBPS_CHUNK") ? std::atoi(std::getenv("GBPS_CHUNK"))
                                                : (tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : 8);
    const int max_active = std::min(pairs, kExperts);
    gguf::moe_vector_product(type, moe, routing, max_active, kTopK, kTopK, d_xq.p, tokens, mo, chunk,
                             nullptr);
    check(cudaDeviceSynchronize(), "warm");
    std::vector<float> ref(out.size());
    d_out.copy_to_host(ref.data(), ref.size() * 4);
    const int iters = 100;
    const double ms = time_ms([&] {
        gguf::moe_vector_product(type, moe, routing, max_active, kTopK, kTopK, d_xq.p, tokens, mo, chunk,
                                 nullptr);
    }, iters);
    gguf::moe_vector_product(type, moe, routing, max_active, kTopK, kTopK, d_xq.p, tokens, mo, chunk,
                             nullptr);
    check(cudaDeviceSynchronize(), "after");
    std::vector<float> got(out.size());
    d_out.copy_to_host(got.data(), got.size() * 4);
    const bool same = std::memcmp(ref.data(), got.data(), got.size() * 4) == 0;
    const double bytes = double(pairs) * rows * row_bytes;
    std::printf("moe %-8s tokens=%2d pairs=%3d rows=%4d k=%4d %9.2f us %7.1f GB/s memcmp=%d\n",
                what, tokens, pairs, rows, k, ms * 1e3, bytes / (ms * 1e-3) / 1e9, int(same));
}
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "no CUDA device; skipped\n"; return 77;
    }
    std::mt19937 rng(20261224);
    const Shape dense[] = {
        {"Q8_0", QType::GGUF_Q8_0, 6144, 2304},
        {"Q8_0", QType::GGUF_Q8_0, 2048, 2304},
        {"Q6_K", QType::GGUF_Q6_K, 200058, 2304},
    };
    for (const auto& s : dense) {
        for (int cols : {1, 2, 4, 8}) dense_case(s, cols, rng);
    }
    for (int tokens : {1, 2, 4, 8, 28}) {
        moe_case(tokens, 2304, 1152, "gate/up", rng);
        moe_case(tokens, 1152, 2304, "down", rng);
    }
    std::printf("gbps_bench: OK\n");
    return 0;
}
