#include "ops/linear/q8/q8_simt_launch.cuh"
#include "ops/linear/q8/q8_a16_rows.cuh"
#include "ops/linear/q8/q8_mma_launch.cuh"
#include "ops/linear/q8/q8_sliced_k_launch.cuh"
#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_shapes.h"
#include "ops/common/device_tier.h"

namespace ninfer::ops::detail {
namespace {

template <int K, int T, class Output>
__global__ void q8_verify_rows(Q8LinearOperands a, Output output) {
    using Schedule = q8_instances::SimtR4T4W2G16S2;
    constexpr int R = Schedule::kBlockRows;
    constexpr int W = Schedule::kWarpsPerRow;
    static_assert(W == 2 && K % (W * 256) == 0 && T >= 1 && T <= 8);
    __shared__ float partial[R][W][T];
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int local_row = warp / W, split = warp % W;
    const int row = int(blockIdx.x) * R + local_row;
    const int begin = split * (K / W) + lane * 8;
    const auto group = std::int64_t(row) * a.padded_k + begin;
    const auto* codes = a.codes + group;
    const auto* scales = a.scales + (group / 32) * 2;
    float acc[T] = {};
    pdl::arch_wait_release();
    const auto* xs = pdl::arch_coherent(a.x) + begin;
#pragma unroll
    for (int k = 0; k < K / W; k += 256) {
        const uint2 packed = load_vec<uint2>(codes + k);
        const auto bits = q8_rows_load_scale(scales + (k / 32) * 2);
        const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
        float w[8];
        q8_rows_decode(make_uint4(packed.x, packed.y, 0, 0), 0, w);
#pragma unroll
        for (auto& v : w) { v *= scale; }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 values = load_vec<uint4>(xs + t * K + k);
            const unsigned words[] = {values.x, values.y, values.z, values.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto x = bf16x2_bits_to_float2(words[j]);
                acc[t] = fmaf(w[2 * j], x.x, acc[t]);
                acc[t] = fmaf(w[2 * j + 1], x.y, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = warp_reduce_sum(acc[t]);
        if (!lane) { partial[local_row][split][t] = sum; }
    }
    __syncthreads();
    if (!split && !lane) {
        float sums[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            sums[t] = partial[local_row][0][t] + partial[local_row][1][t];
        }
        linear_finish_row(output, LinearIdentityEpilogue{}, row, 0, sums, T);
    }
}

template <int T, class Output>
void verify_or_simt_t(const Tensor& x, const Weight& w, Output output, cudaStream_t stream) {
    using Schedule = q8_instances::SimtR4T4W2G16S2;
    const auto a = q8_linear_operands(x, w);
    const int capability = current_device_compute_capability();
    if (T >= 5 && a.k == 512 && (capability == 86 || capability == 89)) {
        // The shared-expert down projection kept the incumbent's sliced route before the T<=8
        // verify specialization. Restore that route only for this shape; the k=2560/k=6144
        // verify kernels and their reduction order stay unchanged.
        return launch_q8_a16_sliced_k_mma<q8_instances::SlicedR16T16W4S2>(
            a, output, LinearIdentityEpilogue{}, stream);
    }
    if (a.rows % Schedule::kBlockRows != 0 ||
        (a.k != 2560 && !(a.k == 6144 && a.rows == 2560))) {
        return launch_q8_a16_simt<Schedule>(a, output, LinearIdentityEpilogue{}, stream);
    }
    validate_q8_operands(a);
    pdl::launch_arch(dim3(a.rows / Schedule::kBlockRows), dim3(Schedule::kThreads), 0, stream,
                     a.k == 2560 ? q8_verify_rows<2560, T, Output> : q8_verify_rows<6144, T, Output>,
                     a, output);
    CUDA_CHECK(cudaGetLastError());
}

template <int T>
void verify_q8_t(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (out.dtype == DType::FP32) {
        return verify_or_simt_t<T>(x, w, LinearFp32Output{static_cast<float*>(out.data), w.n}, stream);
    }
    verify_or_simt_t<T>(x, w, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n}, stream);
}

template <class Schedule>
void mma_fp32(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_mma<Schedule>(q8_linear_operands(x, w),
        LinearFp32Output{static_cast<float*>(out.data), w.n}, LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void simt_fp32(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_simt<Schedule>(q8_linear_operands(x, w),
        LinearFp32Output{static_cast<float*>(out.data), w.n}, LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void sliced_k_mma_fp32(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<Schedule>(q8_linear_operands(x, w),
        LinearFp32Output{static_cast<float*>(out.data), w.n}, LinearIdentityEpilogue{}, stream);
}

} // namespace

Q8Launch select_q8_general_launch(std::int32_t tokens, DType out) {
    using namespace q8_instances;
    if (current_device_tier() == DeviceTier::Ampere) {
        if (tokens == 1) return verify_q8_t<1>;
        if (tokens == 2) return verify_q8_t<2>;
        if (tokens == 3) return verify_q8_t<3>;
        if (tokens == 4) return verify_q8_t<4>;
        if (tokens == 5) return verify_q8_t<5>;
        if (tokens == 6) return verify_q8_t<6>;
        if (tokens == 7) return verify_q8_t<7>;
        if (tokens == 8) return verify_q8_t<8>;
    }
    if (out == DType::FP32) {
        if (tokens <= 4) return simt_fp32<SimtR4T4W2G16S2>;
        if (tokens <= 16) return sliced_k_mma_fp32<SlicedR16T16W4S2>;
        if (tokens <= 32) return sliced_k_mma_fp32<SlicedR16T32W4S2>;
        if (tokens <= 64) return mma_fp32<MmaR32T64>;
        return mma_fp32<MmaR64T128>;
    }
    if (tokens <= 4) {
        return current_device_tier() == DeviceTier::Blackwell ? launch_q8_a16_simt_r8_t4
                                                              : launch_q8_a16_simt_r4_t4_w2_g16_s2;
    }
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w4_s2;
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t32_w4_s2;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t64;
    return launch_q8_a16_mma_r64_t128;
}

} // namespace ninfer::ops::detail
