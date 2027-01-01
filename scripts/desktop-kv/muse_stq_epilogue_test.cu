// nvcc -std=c++17 -arch=sm_<device> muse_stq_epilogue_test.cu
// Check the native MMA lane mapping, partial last tile, both projection
// scales and row padding against a scalar ordered Hadamard transform.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int kMxBT = 128, kMxBR = 128, kMxThreads = 256, kMxSmemBytes = 67584;
constexpr int cols = 256, pitch = cols + 13, offset = 128;
struct Params {
    const uint16_t *svh0, *svh1;
    float* out;
    int ld_y, M, row0;
};

__global__ void test_tile(Params a, const float* src) {
    extern __shared__ __align__(1024) uint8_t smem[];
    const int m = blockIdx.z, block_m = blockIdx.y, block_n = blockIdx.x;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int group = lane / 4, tig = lane % 4, warp_m = warp / 4, warp_n = warp % 4;
    float acc[4][4][4];
    for (int t = 0; t < 4; ++t)
        for (int r = 0; r < 4; ++r)
            for (int i = 0; i < 4; ++i) {
                const int token = block_m * 128 + warp_m * 64 + t * 16 + group + (i / 2) * 8;
                const int c = block_n * 128 + warp_n * 32 + r * 8 + tig * 2 + i % 2;
                acc[t][r][i] = token < a.M ? src[(m * a.M + token) * cols + c] : 42.f;
            }
#include "muse_stq_epilogue.inc"
}

void check(cudaError_t r) {
    if (r != cudaSuccess) std::exit(2);
}
} // namespace

int main() {
    check(cudaFuncSetAttribute(test_tile, cudaFuncAttributeMaxDynamicSharedMemorySize, kMxSmemBytes));
    for (int n : {1, 128, 143}) {
        std::vector<float> src(n * 2 * cols), ref(n * 2 * pitch, -123.f), out(ref);
        std::vector<__half> scale(2 * (offset + cols));
        uint32_t state = 42;
        for (auto& x : src) {
            state = 1664525u * state + 1013904223u;
            x = (static_cast<int>(state >> 8) - 8388608) * 0.0000031f;
        }
        for (int i = 0; i < static_cast<int>(scale.size()); ++i)
            scale[i] = __float2half((i % 23 - 11) * 0.21f);
        float *x, *y;
        uint16_t* s;
        check(cudaMalloc(&x, src.size() * sizeof(float)));
        check(cudaMalloc(&y, out.size() * sizeof(float)));
        check(cudaMalloc(&s, scale.size() * sizeof(__half)));
        check(cudaMemcpy(x, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(y, out.data(), out.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(s, scale.data(), scale.size() * sizeof(__half), cudaMemcpyHostToDevice));
        Params args{s, n == 1 ? nullptr : s + offset + cols, y, pitch, n, offset};
        test_tile<<<dim3(2, (n + 127) / 128, 2), kMxThreads, kMxSmemBytes>>>(args, x);
        check(cudaGetLastError());
        check(cudaMemcpy(out.data(), y, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int row = 0; row < 2 * n; ++row) {
            auto* v = src.data() + row * cols;
            auto* dst = ref.data() + row * pitch;
            if (row >= n && !args.svh1) {
                std::memcpy(dst, v, cols * sizeof(float));
                continue;
            }
            for (int d = 1; d < 128; d *= 2)
                for (int i = 0; i < cols; ++i)
                    if (!(i & d)) {
                        const float a = v[i], b = v[i + d];
                        v[i] = a + b;
                        v[i + d] = a - b;
                    }
            for (int i = 0; i < cols; ++i)
                dst[i] = v[i] * 0.08838834764831845f *
                    __half2float(scale[row / n * (offset + cols) + offset + i]);
        }
        if (std::memcmp(out.data(), ref.data(), out.size() * sizeof(float))) return 3;
        check(cudaFree(x));
        check(cudaFree(y));
        check(cudaFree(s));
    }
}
