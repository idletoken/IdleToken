// PAIR1 MXFP8 prompt GEMM only. Keep fwht128's order (1,2,4,8,16,32,64)
// and its two final multiplies. One MMA lane owns pairs separated by 8,
// and four lanes together own 32 adjacent columns of the same token.
static_assert(kMxBT == 128 && kMxBR == 128 && kMxThreads == 256);
static_assert(kMxSmemBytes >= 128 * 128 * sizeof(float));
const uint16_t* scales = m == 0 ? a.svh0 : a.svh1;
float* tile = reinterpret_cast<float*>(smem);
auto butterfly = [](float& lo, float& hi) {
    const float x = lo, y = hi;
    lo = x + y;
    hi = x - y;
};
#pragma unroll
for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
    for (int half_row = 0; half_row < 2; ++half_row) {
        const int lt = warp_m * 64 + mt * 16 + half_row * 8 + group;
        const int j = half_row * 2;
        if (scales) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                butterfly(acc[mt][r][j], acc[mt][r][j + 1]);
#pragma unroll
                for (int d = 1; d <= 2; d *= 2) {
#pragma unroll
                    for (int i = j; i < j + 2; ++i) {
                        float& v = acc[mt][r][i];
                        const float other = __shfl_xor_sync(0xffffffffu, v, d);
                        v = (tig & d) ? other - v : v + other;
                    }
                }
            }
#pragma unroll
            for (int i = j; i < j + 2; ++i) {
                butterfly(acc[mt][0][i], acc[mt][1][i]);
                butterfly(acc[mt][2][i], acc[mt][3][i]);
                butterfly(acc[mt][0][i], acc[mt][2][i]);
                butterfly(acc[mt][1][i], acc[mt][3][i]);
            }
        }
        // The four groups of each half warp write distinct bank octets.
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int col = warp_n * 32 + (r ^ (lt & 3)) * 8 + 2 * tig;
            *reinterpret_cast<float2*>(tile + lt * 128 + col) =
                make_float2(acc[mt][r][j], acc[mt][r][j + 1]);
        }
    }
}
__syncthreads();

// Each warp now owns a token. Complete both cross-warp stages locally.
const int col = block_n * 128 + lane;
float scale[4];
#pragma unroll
for (int q = 0; q < 4; ++q)
    scale[q] = scales ? __half2float(__ushort_as_half(scales[a.row0 + col + q * 32])) : 1.0f;
const int rows = min(kMxBT, a.M - block_m * kMxBT);
for (int lt = warp; lt < rows; lt += kMxThreads / 32) {
    float v[4];
    const int src = lt * 128 + (lane ^ ((lt & 3) * 8));
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] = tile[src + 32 * q];
    if (scales) {
        butterfly(v[0], v[1]);
        butterfly(v[2], v[3]);
        butterfly(v[0], v[2]);
        butterfly(v[1], v[3]);
    }
    float* dst = a.out + ((size_t)m * a.M + block_m * kMxBT + lt) * a.ld_y + col;
#pragma unroll
    for (int q = 0; q < 4; ++q)
        dst[32 * q] = scales ? (v[q] * 0.08838834764831845f) * scale[q] : v[q];
}
