// FP16 RMSNorm, affine modulation and gated residual for Krea 2 on SM75.
// Match the reduction order of the verified PyTorch FP32 RMSNorm and preserve
// the FP16 rounding points of the surrounding elementwise operations.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <limits.h>
#if defined(_WIN32)
#define SM75_EXPORT __declspec(dllexport)
#else
#define SM75_EXPORT __attribute__((visibility("default")))
#endif

struct alignas(8) half4 { __half v[4]; };

template<bool FMA, bool AFFINE = false>
__global__ void rmsnorm_compatible(
    const __half* __restrict__ x, const float* __restrict__ weight,
    __half* __restrict__ out, int features, float eps,
    const __half* __restrict__ scale = nullptr,
    const __half* __restrict__ shift = nullptr, int length = 1) {
    // PyTorch 2.13 vectorized layer_norm_kernel.cu: vec_size=4, block 32x4.
    constexpr int threads = 128;
    __shared__ float sums[4];
    __shared__ float inv;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t start = int64_t(blockIdx.x) * features;
    const half4* input = reinterpret_cast<const half4*>(x + start);
    half4* output = reinterpret_cast<half4*>(out + start);
    float sum = 0.f;
    for (int col = tid; col < features / 4; col += threads) {
        half4 values = input[col];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const float v = __half2float(values.v[j]);
            if constexpr (FMA) sum = __fmaf_rn(v, v, sum);
            else sum = __fadd_rn(sum, __fmul_rn(v, v));
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
    if (lane == 0) sums[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float total = __fadd_rn(__fadd_rn(sums[0], sums[2]), __fadd_rn(sums[1], sums[3]));
        inv = rsqrtf(total / float(features) + eps);
    }
    __syncthreads();
    for (int col = tid; col < features / 4; col += threads) {
        half4 values = input[col], y;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float v = __fmul_rn(inv, __half2float(values.v[j]));
            __half norm = __float2half_rn(__fmul_rn(weight[col * 4 + j], v));
            if constexpr (AFFINE) {
                int64_t k = int64_t(blockIdx.x / length) * features + col * 4 + j;
                norm = __hadd(__hmul(__hadd(__float2half_rn(1.f), scale[k]), norm), shift[k]);
            }
            y.v[j] = norm;
        }
        output[col] = y;
    }
}

__global__ void gated_residual_fp16(
    const __half2* __restrict__ residual, const __half2* __restrict__ activation,
    const __half2* __restrict__ gate, __half2* __restrict__ output,
    int64_t pairs, int width, int length) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const int64_t row = (i / (int64_t(width) * length)) * width + (i % width);
    output[i] = __hadd2(residual[i], __hmul2(gate[row], activation[i]));
}

extern "C" SM75_EXPORT int krea_rmsnorm(
    const void* x, const void* weight, void* out, int rows, int features,
    float eps, void* stream) {
    if (rows <= 0 || features <= 0 || features % 4) return int(cudaErrorInvalidValue);
    rmsnorm_compatible<true><<<rows, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(x), static_cast<const float*>(weight),
        static_cast<__half*>(out), features, eps);
    return int(cudaPeekAtLastError());
}

extern "C" SM75_EXPORT int krea_rms_affine(
    const void* x, const void* weight, const void* scale, const void* shift,
    void* out, int batch, int length, int features, float eps, void* stream) {
    if (batch <= 0 || length <= 0 || int64_t(batch) * length > INT_MAX ||
        features <= 0 || features % 4) return int(cudaErrorInvalidValue);
    rmsnorm_compatible<true, true><<<batch * length, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(x), static_cast<const float*>(weight),
        static_cast<__half*>(out), features, eps,
        static_cast<const __half*>(scale), static_cast<const __half*>(shift), length);
    return int(cudaPeekAtLastError());
}

extern "C" SM75_EXPORT int krea_gated_residual(
    const void* x, const void* act, const void* gate, void* out,
    int batch, int length, int features, void* stream) {
    if (batch <= 0 || length <= 0 || features <= 0 || features % 2)
        return int(cudaErrorInvalidValue);
    const int64_t pairs = int64_t(batch) * length * (features / 2);
    if ((pairs + 255) / 256 > INT_MAX) return int(cudaErrorInvalidValue);
    gated_residual_fp16<<<(pairs + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half2*>(x), static_cast<const __half2*>(act),
        static_cast<const __half2*>(gate), static_cast<__half2*>(out), pairs, features / 2, length);
    return int(cudaPeekAtLastError());
}
