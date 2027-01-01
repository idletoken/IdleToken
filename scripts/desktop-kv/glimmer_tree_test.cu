// Run with nvcc -std=c++17 -arch=sm_<device> -I<patched engine/src/glimmer>.
// The reference is the same native linear verification kernel, fed only
// the causal path with the query in its normal anchor (first) row. No model, tokenizer, network or user session is needed.
#include "glimmer_kernels.cuh"
#include "glimmer_flash_attn_tc.cuh"
#include "glimmer_tree.cuh"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::glimmer;
static std::vector<void*> buffers;

void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(rc));
        std::exit(2);
    }
}
template<class T> T* alloc(int n) {
    T* p = nullptr;
    check(cudaMallocManaged(&p, sizeof(T) * n));
    std::memset(p, 0, sizeof(T) * n);
    buffers.push_back(p);
    return p;
}

int main() {
    constexpr int width = 16, heads = 32, row = heads * 128, splits = 8;
    int sm = 0;
    check(cudaDeviceGetAttribute(&sm, cudaDevAttrComputeCapabilityMajor, 0));
    assert(sm >= 8);
    auto* tree = alloc<branch16::Tree>(1);
    auto* ids = alloc<int>(width);
    auto* counts = alloc<uint8_t>(15);
    auto* candidates = alloc<kernels::DraftCand>(15 * width);
    for (int d = 0; d < 15; ++d) {
        counts[d] = 2;
        candidates[d * width] = {0.f, 2 * d + 1};
        candidates[d * width + 1] = {d == 0 || d == 3 ? -0.25f : -7.f, 2 * d + 2};
    }
    auto* pred = alloc<__nv_bfloat16>(32 * 256);
    auto* succ = alloc<__nv_bfloat16>(32 * 256);
    auto* anchor = alloc<int>(1);
    auto* gate = alloc<float>(15 * 256);
    branch16::propose<<<1, 512>>>(pred, succ, candidates, counts, gate, ids, tree, anchor, 32, 31, -1);
    check(cudaDeviceSynchronize());
    constexpr int pos = 93, capacity = 128, kv = 256;
    auto* p = alloc<int>(1);
    *p = pos;
    auto* q = alloc<float>(width * row);
    auto* k = alloc<__half>(capacity * kv);
    auto* v = alloc<__half>(capacity * kv);
    auto* ref_k = alloc<__half>(capacity * kv);
    auto* ref_v = alloc<__half>(capacity * kv);
    auto* actual = alloc<float>(width * row);
    auto* expected = alloc<float>(width * row);
    auto* partial = alloc<float>(width * row * splits);
    auto* m = alloc<float>(width * heads * splits);
    auto* l = alloc<float>(width * heads * splits);
    for (int i = 0; i < width * row; ++i) q[i] = float(i % 19 - 9) / 17;
    for (int i = 0; i < capacity * kv; ++i) {
        k[i] = __float2half(float(i % 23 - 11) / 13);
        v[i] = __float2half(float(i % 29 - 14) / 15);
    }

    std::vector<int> longest;
    for (int cap : {0, 96}) {
        const auto slot = [&](int i) { return cap ? (pos + i) % cap : pos + i; };
        const auto attention = [&](const __half* ck, const __half* cv, float* out, const int* layout) {
            const bool ok = fatc::launch_gqa16_splitk_tc(fatc::kKvFp16, q, ck, cv, partial, m, l, p,
                width, heads, 2, 128, cap ? 61 : 0, cap, true, 0.08838835f, splits, sm, nullptr, 0, layout);
            assert(ok);
            kernels::launch_gqa_split_reduce(partial, m, l, out, width, heads, 128, splits, splits, nullptr);
            check(cudaDeviceSynchronize());
        };
        *p = pos;
        attention(k, v, actual, tree->layout);
        for (int i = 0; i < width; ++i) {
            std::vector<int> path;
            for (int j = i; j >= 0; j = tree->parent[j]) {
                assert(tree->parent[j] < j);
                path.push_back(j);
            }
            std::reverse(path.begin(), path.end());
            const int depth = int(path.size()) - 1;
            assert(depth == tree->layout[i] && path.front() == 0);
            if (i != depth && path.size() > longest.size()) longest = path;
            std::copy_n(k, capacity * kv, ref_k);
            std::copy_n(v, capacity * kv, ref_v);
            for (int d = 0; d <= depth; ++d) {
                std::copy_n(k + slot(path[d]) * kv, kv, ref_k + slot(d) * kv);
                std::copy_n(v + slot(path[d]) * kv, kv, ref_v + slot(d) * kv);
            }
            *p = pos + depth;
            if (i) std::swap_ranges(q + i * row, q + (i + 1) * row, q);
            attention(ref_k, ref_v, expected, nullptr);
            if (i) std::swap_ranges(q + i * row, q + (i + 1) * row, q);
            assert(!std::memcmp(actual + i * row, expected, row * sizeof(float)));
        }
    }

    *p = pos;
    assert(longest.size() >= 4);
    constexpr int stride = 140;
    auto* taps = alloc<uint4>(width * stride);
    auto* target = alloc<int>(width);
    for (int i = 0; i < width * stride; ++i) taps[i].x = i;
    for (size_t i = 1; i < longest.size(); ++i) target[longest[i - 1]] = ids[longest[i]];
    branch16::Slots slots{};
    slots.k[0] = reinterpret_cast<uint4*>(k);
    slots.v[0] = reinterpret_cast<uint4*>(v);
    slots.ring[0] = 96;
    branch16::select_path<<<1, 1>>>(tree, ids, target);
    branch16::compact<<<4, 128>>>(tree, p, slots, 1, taps, stride);
    check(cudaDeviceSynchronize());
    assert(tree->kept == int(longest.size()) && ids[tree->kept] == -1);
    for (int i = 0; i < tree->kept; ++i) {
        const int dst = (pos + i) % 96, src = (pos + longest[i]) % 96;
        assert(tree->path[i] == longest[i] && (!i || ids[i] == target[i - 1]));
        for (int j = 0; j < stride; ++j) assert(taps[i * stride + j].x == longest[i] * stride + j);
        for (int j = 0; j < kv; ++j) {
            assert(__half2float(k[dst * kv + j]) == __half2float(__float2half(float((src * kv + j) % 23 - 11) / 13)));
            assert(__half2float(v[dst * kv + j]) == __half2float(__float2half(float((src * kv + j) % 29 - 14) / 15)));
        }
    }
    for (void* b : buffers) check(cudaFree(b));
    std::puts("32 attention rows and wrapped path OK");
}
