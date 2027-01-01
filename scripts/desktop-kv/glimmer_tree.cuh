// Muse DFlash-2, greedy CUDA conditional graph only. All state is private to
// the existing workspace. No extra graph, allocation, host sync or token store.
#pragma once

namespace strata::glimmer::branch16 {

struct Tree {
    // First 16 entries: logical position offsets for RoPE and SWA. Next 16: the
    // causal attention masks, including the node itself. Physical rows stay
    // topologically ordered, so the winning path can move left in-place.
    int layout[32 + 64];
    int parent[16], path[16], kept;
};
static_assert(sizeof(Tree) <= 15 * 16 * sizeof(float), "greedy selector scratch");

struct Slots {
    uint4 *k[64], *v[64];
    int ring[64];
};

__global__ void propose(const __nv_bfloat16* pred, const __nv_bfloat16* succ,
                        const kernels::DraftCand* cand, const uint8_t* counts, const float* gates,
                        int* ids, Tree* tree, const int* anchor, int vocab, int eos, int eot) {
    constexpr unsigned all = 0xffffffffu;
    constexpr int rank = 256;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ float frontier[16 * 16], mass[16];
    __shared__ int depth[16], token[16], ancestors[16];
    if (threadIdx.x == 0) {
        mass[0] = 0.f;
        ancestors[0] = 1;
        depth[0] = 0;
        token[0] = (*anchor >= 0 && *anchor < vocab) ? *anchor : 0;
        tree->parent[0] = -1;
    }
    // Each newly inserted node contributes one 16-way distribution. Rank
    // whole paths, not just siblings. The scale affects proposals only.
    for (int row = 0; row < 15; ++row) {
        __syncthreads();
        const int d = depth[row]; // depth <= row
        const auto c = cand[16 * d + warp];
        float value = -INFINITY;
        if (isfinite(mass[row]) && warp < counts[d] && c.id >= 0 && c.id < vocab &&
            isfinite(c.score)) {
            float dot = 0.f;
#pragma unroll
            for (int i = lane; i < rank; i += 32) {
                const float a = __bfloat162float(pred[token[row] * rank + i]);
                const float b = __bfloat162float(succ[c.id * rank + i]);
                dot = fmaf(a * gates[d * rank + i], b, dot);
            }
#pragma unroll
            for (int i = 16; i; i >>= 1) dot += __shfl_xor_sync(all, dot, i);
            // Keep the head's logit at full strength. An uncertain preceding
            // proposal should not let the transition dominate the next row.
            value = c.score + 0.5f * dot;
        }
        if (!lane) frontier[row * 16 + warp] = isfinite(value) ? value : -INFINITY;
        __syncthreads();
        if (warp == 0) {
            const int base = row * 16;
            const float score = lane < 16 ? frontier[base + lane] : -INFINITY;
            float high = score;
#pragma unroll
            for (int i = 16; i; i >>= 1) high = fmaxf(high, __shfl_xor_sync(all, high, i));
            float sum = isfinite(high) ? expf(score - high) : 0.f;
#pragma unroll
            for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(all, sum, i);
            if (lane < 16) {
                const int candidate = cand[d * 16 + lane].id;
                // Stop tokens can always be emitted as the target bonus.
                frontier[base + lane] = sum > 0.f && candidate != eos && candidate != eot
                    ? mass[row] + (score - high) - logf(sum) : -INFINITY;
            }
            __syncwarp();
            float best = -INFINITY;
            int idx = -1;
            for (int i = lane; i < base + 16; i += 32) {
                const float v = frontier[i];
                if (v > best) { best = v; idx = i; }
            }
#pragma unroll
            for (int i = 16; i; i >>= 1) {
                const float v = __shfl_down_sync(all, best, i);
                const int j = __shfl_down_sync(all, idx, i);
                if (v > best || (v == best && j < idx)) { best = v; idx = j; }
            }
            if (!lane) {
                const int next = row + 1;
                const int p = idx < 0 ? -1 : (idx >> 4);
                tree->parent[next] = p;
                depth[next] = p < 0 ? 0 : depth[p] + 1;
                ancestors[next] = (1 << next) | (p < 0 ? 0 : ancestors[p]);
                token[next] = p < 0 ? token[0] : cand[16 * depth[p] + (idx & 15)].id;
                mass[next] = best;
                if (idx >= 0) frontier[idx] = -INFINITY;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        ids[lane] = token[lane];
        tree->layout[lane] = depth[lane];
        tree->layout[16 + lane] = ancestors[lane];
        // The last 256 bytes address keys by logical depth. Masked
        // padding in the final tile reads the valid root slot.
        auto* path = reinterpret_cast<unsigned char*>(tree->layout + 32) + 16 * lane;
        int bits = ancestors[lane];
        for (int i = 0; i < 16; ++i) {
            path[i] = bits ? __ffs(bits) - 1 : 0;
            bits &= bits - 1;
        }
    }
}

// Keep the existing conditional loop in charge of rejection, output budget,
// stop tokens, publication and cancellation. Present just the target's path.
__global__ void select_path(Tree* tree, int* ids, int* target) {
    int cur = 0, n = 0;
    for (int j = 0; j < 16; ++j) {
        if (j && (tree->parent[j] != cur || ids[j] != target[cur])) continue;
        cur = j;
        tree->path[n] = cur;
        ids[n] = ids[cur];
        target[n] = target[cur];
        ++n;
    }
    if (n < 16) ids[n] = -1; // mismatch after the last verified token
    tree->kept = n;
}

// Each thread owns a column across all rows. Sources strictly increase and
// are never to the left of the destination, including across a ring wrap.
__global__ void compact(const Tree* tree, const int* pos, Slots slots, int layers,
                        uint4* taps, int tap_stride) {
    const int plane = blockIdx.x;
    const bool kv = plane < 2 * layers;
    const int l = plane / 2;
    const int cap = kv ? slots.ring[l] : 0;
    const int start = kv ? *pos : 0;
    const int stride = kv ? 32 : tap_stride; // 2 KV heads * 128 fp16
    const int x = threadIdx.x + (kv ? 0 : (plane - 2 * layers) * blockDim.x);
    if (x >= stride) return;
    uint4* dst = kv ? ((plane & 1) ? slots.v[l] : slots.k[l]) : taps;
    for (int i = 1; i < tree->kept; ++i) {
        const int j = tree->path[i];
        if (i == j) continue;
        const int a = cap ? (start + i) % cap : start + i;
        const int b = cap ? (start + j) % cap : start + j;
        dst[a * stride + x] = dst[b * stride + x];
    }
}

} // namespace strata::glimmer::branch16
