// Microbenchmark + bit-equality for Inkling 2's split-row glue kernels vs the row kernels
// at decode-realistic shapes (1..8 rows, plus the 28-row control-feed geometry). Reports
// kernel-only CUDA-event latency and memcmp equality; used by the AW1 deep-CUDA sprint.
#include "core/device_buffer.h"
#include "models/inkling2/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace ninfer;
namespace k = ninfer::models::inkling2::kernels;
using bf16 = __nv_bfloat16;

constexpr int kHidden = 2304, kTaps = 4;

void check(cudaError_t s, const char* what) {
    if (s != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(s)); std::exit(1); }
}

template <typename T>
DeviceBuffer upload(const std::vector<T>& v) {
    DeviceBuffer b(std::max<std::size_t>(v.size() * sizeof(T), 16));
    if (!v.empty()) b.copy_from_host(v.data(), v.size() * sizeof(T));
    return b;
}
template <typename T>
std::vector<T> download(const DeviceBuffer& b, std::size_t n) {
    std::vector<T> v(n); b.copy_to_host(v.data(), n * sizeof(T)); return v;
}
template <typename T> T* as(DeviceBuffer& b) { return static_cast<T*>(b.p); }

template <typename F>
double time_ms(F&& f, int iters) {
    cudaEvent_t a, b;
    check(cudaEventCreate(&a), "event"); check(cudaEventCreate(&b), "event");
    f();
    check(cudaDeviceSynchronize(), "sync");
    check(cudaEventRecord(a), "record a");
    for (int i = 0; i < iters; ++i) f();
    check(cudaEventRecord(b), "record b");
    check(cudaEventSynchronize(b), "sync b");
    float ms = 0; check(cudaEventElapsedTime(&ms, a, b), "elapsed");
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms / iters;
}
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "no CUDA device; skipped\n"; return 77;
    }
    std::mt19937 rng(20261224);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto normal = [&](std::size_t n, float s) {
        std::vector<float> v(n); for (auto& x : v) x = dist(rng) * s; return v;
    };
    int failures = 0;
    for (int t : {1, 2, 3, 4, 5, 6, 7, 8, 28}) {
        const std::size_t per = std::size_t(t) * kHidden;
        const auto states = normal(std::size_t(2) * per, 0.5f);
        const auto queries = normal(std::size_t(3) * kHidden, 0.3f);
        const auto norms = normal(std::size_t(3) * kHidden, 1.0f);
        const auto conv = normal(std::size_t(kHidden) * kTaps, 0.4f);
        const auto cur = normal(per, 1.0f);
        const auto hist = normal(std::size_t(kHidden) * 16, 1.0f);
        const auto y = normal(per, 1.0f);
        DeviceBuffer d_states = upload(states), d_q = upload(queries), d_norms = upload(norms),
                     d_conv = upload(conv), d_cur = upload(cur), d_hist = upload(hist), d_y = upload(y);
        DeviceBuffer raw_row(per * 3 * 4), f32_row(per * 3 * 4), out_row(per * 3 * 2),
                     raw_split(per * 3 * 4), f32_split(per * 3 * 4), out_split(per * 3 * 2),
                     split(k::mix_split_floats(t, kHidden) * 4);
        k::MixArgs m;
        m.states[0] = as<float>(d_states); m.states[1] = as<float>(d_states) + per;
        m.states[2] = as<float>(d_cur); m.count = 3;
        m.queries = as<float>(d_q); m.query_count = 3; m.tokens = t; m.hidden = kHidden;
        m.eps = 1e-6f; m.query_stride = std::int64_t(per);
        for (int q = 0; q < 3; ++q) m.norm[q] = as<float>(d_norms) + q * kHidden;
        m.raw = as<float>(raw_row); m.f32 = as<float>(f32_row); m.out = as<bf16>(out_row);
        k::MixArgs ms = m;
        ms.split = as<float>(split); ms.raw = as<float>(raw_split);
        ms.f32 = as<float>(f32_split); ms.out = as<bf16>(out_split);
        k::mix(m, nullptr); k::mix(ms, nullptr); check(cudaDeviceSynchronize(), "mix");
        const auto raw_r = download<float>(raw_row, per * 3);
        const auto raw_s = download<float>(raw_split, per * 3);
        const auto f32_r = download<float>(f32_row, per * 3);
        const auto f32_s = download<float>(f32_split, per * 3);
        const auto out_r = download<bf16>(out_row, per * 3);
        const auto out_s = download<bf16>(out_split, per * 3);
        const bool mix_same = std::memcmp(raw_r.data(), raw_s.data(), per * 3 * 4) == 0 &&
                              std::memcmp(f32_r.data(), f32_s.data(), per * 3 * 4) == 0 &&
                              std::memcmp(out_r.data(), out_s.data(), per * 3 * 2) == 0;
        if (!mix_same && t > 1) {
            for (std::size_t i = 0; i < per * 3; ++i) {
                if (std::memcmp(&raw_r[i], &raw_s[i], 4) != 0) {
                    std::printf("  raw diff at %zu/%zu: row %zu split %zu\n", i, per*3, i/per, i%per); break;
                }
            }
            for (std::size_t i = 0; i < per * 3; ++i) {
                if (std::memcmp(&f32_r[i], &f32_s[i], 4) != 0) {
                    std::printf("  f32 diff at %zu/%zu: row %zu split %zu\n", i, per*3, i/per, i%per); break;
                }
            }
            for (std::size_t i = 0; i < per * 3; ++i) {
                if (std::memcmp(&out_r[i], &out_s[i], 2) != 0) {
                    std::printf("  out diff at %zu/%zu: row %zu split %zu\n", i, per*3, i/per, i%per); break;
                }
            }
        }
        const double row_ms = time_ms([&] { k::mix(m, nullptr); }, 200);
        const double split_ms = time_ms([&] { k::mix(ms, nullptr); }, 200);
        // Residual with the mix fused (the decode shape), row vs split.
        std::vector<std::int32_t> pos(t), seq(t, 0);
        for (int i = 0; i < t; ++i) pos[i] = 100 + i;
        DeviceBuffer d_pos = upload(pos), d_seq = upload(seq);
        DeviceBuffer d_cur_row = upload(cur), d_cur_split = upload(cur);
        k::ResidualArgs r;
        r.rows.tokens = t;
        r.rows.positions = as<std::int32_t>(d_pos); r.rows.sequences = as<std::int32_t>(d_seq);
        r.rows.starts = nullptr;
        r.y = as<float>(d_y); r.conv = as<float>(d_conv);
        r.history = k::History{as<float>(d_hist), std::int64_t(kHidden) * 16, kHidden, 16};
        r.keep = false; r.start = false; r.cur = as<float>(d_cur_row); r.hidden = kHidden;
        r.mix = m; r.mix.states[2] = r.cur;
        k::ResidualArgs rs = r;
        rs.cur = as<float>(d_cur_split);
        rs.mix = ms; rs.mix.states[2] = rs.cur;
        k::residual(r, nullptr); k::residual(rs, nullptr); check(cudaDeviceSynchronize(), "res");
        const bool res_same = std::memcmp(download<float>(raw_row, per * 3).data(),
                                          download<float>(raw_split, per * 3).data(), per * 3 * 4) == 0 &&
                              std::memcmp(download<float>(f32_row, per * 3).data(),
                                          download<float>(f32_split, per * 3).data(), per * 3 * 4) == 0 &&
                              std::memcmp(download<float>(d_cur_row, per).data(),
                                          download<float>(d_cur_split, per).data(), per * 4) == 0;
        const double rrow_ms = time_ms([&] { k::residual(r, nullptr); }, 200);
        const double rsplit_ms = time_ms([&] { k::residual(rs, nullptr); }, 200);
        std::printf("rows=%2d mix row=%7.2fus split=%7.2fus same=%d | residual row=%7.2fus split=%7.2fus same=%d\n",
                    t, row_ms * 1e3, split_ms * 1e3, int(mix_same), rrow_ms * 1e3, rsplit_ms * 1e3, int(res_same));
        failures += !(mix_same && res_same);
    }
    std::printf("glue_bench: %s\n", failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
}
