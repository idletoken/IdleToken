/* plan.c — cluster mode decision + PP layer split (pure, unit-testable).
 * See include/idletoken_plan.h for contracts and docs/architecture.md §5.
 * Model-shaped numbers all come from the idletoken_model_spec (multi-model
 * design §3.3) — this file must stay free of per-model constants. */
#include "idletoken_plan.h"
#include "idletoken_modelsize.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GiB (1024ull * 1024 * 1024)

uint32_t idletoken_llama_product_ctx_ceiling(
        const idletoken_model_spec *model) {
    if (!model) return 0;
    uint32_t ceiling = model->ctx_yarn_max > model->ctx_max
        ? model->ctx_yarn_max : model->ctx_max;
    if (ceiling > IDLETOKEN_PRODUCT_CONTEXT_CAP)
        ceiling = IDLETOKEN_PRODUCT_CONTEXT_CAP;
    return ceiling;
}

/* Average layers per node — the overhead estimate used before the actual
 * split exists (needed_bytes, capacity caps). Ceil so we err conservative. */
static int avg_layers_per_node(const idletoken_model_spec *m, int n_nodes) {
    if (n_nodes < 1) n_nodes = 1;
    return (int)(((int)m->n_layers + n_nodes - 1) / n_nodes);
}

uint64_t idletoken_needed_bytes_quant(const idletoken_model_spec *model,
                                   const char *quant,
                                   uint32_t ctx_size, int n_nodes,
                                   uint8_t backend) {
    if (n_nodes < 1) n_nodes = 1;
    idletoken_llm_model_size size;
    if (!model || idletoken_model_size_resolve(model, quant, NULL, &size,
                                                NULL, 0) != 0)
        return UINT64_MAX;
    /* The shipped automatic KV tier is a function of selected weight
     * precision. This is the same closed mapping coord_main applies before it
     * asks the llama.cpp planner; 1-2 bit uses q4_0, every quantized 3-15 bit
     * tier uses q8_0, and only unquantized/unknown remains f16. Restating only
     * the old 3-4-bit slice here is what left Q5/Q6/Q8 capability rows priced
     * against a cache the engine no longer launches. */
    const double kv_scale = idletoken_llama_kv_growth_scale_for_weight(
        idletoken_quant_weight_bits(quant));
    if (kv_scale != 1.0)
        idletoken_llama_model_kv_scale(&size, kv_scale);
    const uint64_t hard = idletoken_llama_hard_need(&size, ctx_size, n_nodes, backend);
    return hard > UINT64_MAX - size.total_bytes ? UINT64_MAX : size.total_bytes + hard;
}

uint64_t idletoken_needed_bytes(const idletoken_model_spec *model,
                             uint32_t ctx_size, int n_nodes, uint8_t backend) {
    /* The model's own default precision — one code path, no drift. */
    return idletoken_needed_bytes_quant(model, NULL, ctx_size, n_nodes, backend);
}

idletoken_mode idletoken_mode_decide_quant(const idletoken_model_spec *model,
                                     const char *quant,
                                     const idletoken_node_mem *nodes, int n,
                                     uint32_t ctx_size,
                                     uint64_t *shortfall_out,
                                     char *why, size_t whylen) {
    if (!nodes || n <= 0) {
        if (why) snprintf(why, whylen, "no nodes");
        return IDLETOKEN_MODE_REFUSE;
    }
    if (!model->available || model->n_layers == 0) {
        if (why) snprintf(why, whylen,
                          "refuse: model '%s' is not runnable in this build",
                          model->id);
        return IDLETOKEN_MODE_REFUSE;
    }

    const uint64_t needed = idletoken_needed_bytes_quant(
        model, quant, ctx_size, n, idletoken_llama_roster_backend(nodes, n));
    if (shortfall_out) *shortfall_out = 0;
    uint64_t sum_vram = 0;
    for (int i = 0; i < n; i++) {
        sum_vram += nodes[i].vram_usable;
    }
    /* Engram has an indivisible coordinator-local placement constraint, so
     * the old aggregate advisor below is not an honest preview for it: spare
     * RAM or VRAM on a worker cannot hold the lookup tables. Reuse the native
     * per-node planner with manifest-estimated tensor buckets instead. Node 0
     * is the coordinator throughout the advisor/capability call chain. The
     * result stays a preview (`estimated`); runtime still requires the exact
     * downloaded GGUF directory. */
    const idletoken_model_variant *selected =
        idletoken_model_variant_get(model, quant);
    if (selected && selected->engram_table_bytes > 0) {
        idletoken_llm_model_size preview;
        idletoken_llama_plan plan;
        if (idletoken_model_size_resolve(model, quant, NULL, &preview,
                                         NULL, 0) != 0) {
            if (why) snprintf(why, whylen,
                              "refuse: cannot resolve %s's Engram resource layout",
                              model->id);
            return IDLETOKEN_MODE_REFUSE;
        }
        const double kv_scale = idletoken_llama_kv_growth_scale_for_weight(
            idletoken_quant_weight_bits(quant));
        if (kv_scale != 1.0)
            idletoken_llama_model_kv_scale(&preview, kv_scale);
        if (idletoken_plan_llamacpp(&preview, nodes, n, 0, ctx_size, 0,
                                    &plan) != 0) {
            if (why) snprintf(why, whylen,
                              "refuse: internal Engram planner error for %s",
                              model->id);
            return IDLETOKEN_MODE_REFUSE;
        }
        if (why) snprintf(why, whylen, "%s", plan.why);
        if (plan.kind == IDLETOKEN_LLPLAN_REFUSE) {
            if (shortfall_out && plan.gpu_need_bytes > sum_vram)
                *shortfall_out = plan.gpu_need_bytes - sum_vram;
            return IDLETOKEN_MODE_REFUSE;
        }
        return plan.mode;
    }
    if (sum_vram >= needed) {
        if (why) snprintf(why, whylen,
                          "GPU_ONLY: %.1f GiB VRAM >= %.1f GiB needed (%s)",
                          (double)sum_vram / (double)GiB,
                          (double)needed   / (double)GiB, model->id);
        return IDLETOKEN_MODE_GPU_ONLY;
    }
    /* Client/advisor estimate for the MoE-only Hybrid shapes. The runtime
     * planner below is stricter: it reads the selected GGUF's tensor directory
     * and proves an exact prefix for every owning node. The manifest-level
     * advisor has no file yet, so this is only the coarse question "is Hybrid
     * worth offering?" RAM is counted only on discrete CUDA nodes; it is never
     * pooled across nodes by the runtime admission check. */
    if (model->n_expert > 0) {
        uint64_t ram = 0;
        int hybrid_hw_ok = 1;
        for (int i = 0; i < n; ++i) {
            if (nodes[i].backend == IDLETOKEN_NODE_BACKEND_CUDA &&
                nodes[i].vram_usable < 4 * GiB) {
                hybrid_hw_ok = 0;
            }
            if (!nodes[i].unified &&
                nodes[i].backend == IDLETOKEN_NODE_BACKEND_CUDA) {
                ram = UINT64_MAX - ram < nodes[i].ram_usable
                    ? UINT64_MAX : ram + nodes[i].ram_usable;
            }
        }
        const uint64_t gap = needed - sum_vram;
        if (hybrid_hw_ok && ram >= gap) {
            if (why && n == 1) {
                snprintf(why, whylen,
                         "HYBRID candidate: MoE model is %.1f GiB short in "
                         "VRAM; this machine has %.1f GiB usable RAM. The "
                         "selected GGUF's exact --n-cpu-moe prefix is checked "
                         "at load time (%s)",
                         (double)gap / (double)GiB,
                         (double)ram / (double)GiB, model->id);
            } else if (why) {
                snprintf(why, whylen,
                         "CLUSTER HYBRID candidate: MoE model is %.1f GiB "
                         "short in aggregate VRAM; discrete CUDA nodes expose "
                         "%.1f GiB usable RAM. Exact expert tensors, owner-node "
                         "VRAM/RAM and worker capability are checked at load "
                         "time; RAM is never pooled across nodes (%s)",
                         (double)gap / (double)GiB,
                         (double)ram / (double)GiB, model->id);
            }
            return IDLETOKEN_MODE_HYBRID;
        }
        if (shortfall_out) {
            *shortfall_out = hybrid_hw_ok && gap > ram ? gap - ram : gap;
        }
    } else if (shortfall_out) {
        *shortfall_out = needed - sum_vram;
    }
    if (why) snprintf(why, whylen,
                      "[RESOURCE_INSUFFICIENT] %s needs %.1f GiB of GPU memory "
                      "for ctx=%u on %d node(s); only %.1f GiB is available.%s "
                      "Free GPU memory, choose a smaller quantization, or add "
                      "nodes.",
                      model->id,
                      (double)needed   / (double)GiB, ctx_size, n,
                      (double)sum_vram / (double)GiB, "");
    return IDLETOKEN_MODE_REFUSE;
}

idletoken_mode idletoken_mode_decide(const idletoken_model_spec *model,
                               const idletoken_node_mem *nodes, int n,
                               uint32_t ctx_size, char *why, size_t whylen) {
    return idletoken_mode_decide_quant(model, NULL, nodes, n, ctx_size, NULL,
                                    why, whylen);
}

/* Per-node layer weight. Serving is GPU-only. */
static uint64_t node_split_weight(const idletoken_node_mem *m, idletoken_mode mode) {
    (void)mode;
    uint64_t w = m->vram_usable;
    return w == 0 ? 1 : w;   /* probe-failure guard: avoid div by zero */
}

/* Max layers node i can actually hold in `mode`:
 * (mode-appropriate usable memory − shared weights − per-node overhead) /
 * per-layer bytes. Floor of 1: mode_decide admitted the node, and a PP stage
 * needs ≥1 layer — the estimates are too coarse to evict a member here. */
static int node_layer_cap(const idletoken_model_spec *model,
                          const idletoken_node_mem *m, idletoken_mode mode,
                          uint32_t ctx_size, int avg_layers,
                          uint64_t per_layer_bytes) {
    const uint64_t budget   = node_split_weight(m, mode);
    const uint64_t reserved = model->shared_weight_bytes +
                              idletoken_model_overhead(model, ctx_size, avg_layers);
    if (budget <= reserved + per_layer_bytes) return 1;
    int cap = (int)((budget - reserved) / per_layer_bytes);
    return cap < 1 ? 1 : cap;
}

int idletoken_plan_layers(const idletoken_model_spec *model,
                       const idletoken_node_mem *nodes, int n,
                       uint32_t ctx_size, int *out_counts, idletoken_mode mode) {
    const int n_layers = (int)model->n_layers;
    if (!nodes || !out_counts || n <= 0 || n > n_layers) return -1;

    uint64_t total_weight = 0;
    for (int i = 0; i < n; i++) total_weight += node_split_weight(&nodes[i], mode);

    /* Floor allocation with a 1-layer minimum per node. */
    int total_assigned = 0;
    for (int i = 0; i < n; i++) {
        uint64_t w = node_split_weight(&nodes[i], mode);
        int share = (int)((uint64_t)n_layers * w / total_weight);
        if (share < 1) share = 1;
        out_counts[i] = share;
        total_assigned += share;
    }
    /* Hand remainders to the strongest (front) nodes. */
    while (total_assigned < n_layers) {
        for (int i = 0; i < n && total_assigned < n_layers; i++) {
            out_counts[i]++;
            total_assigned++;
        }
    }
    /* Claw back overshoot (from the ≥1 floor) from the weakest nodes. */
    while (total_assigned > n_layers) {
        int took = 0;
        for (int i = n - 1; i >= 0; i--) {
            if (out_counts[i] > 1 && total_assigned > n_layers) {
                out_counts[i]--;
                total_assigned--;
                took = 1;
            }
        }
        if (!took) break;   /* everyone at 1 — n == n_layers */
    }

    /* ---- capacity-cap repair (bin-packing against per-node ceilings) ----
     * Proportional shares size by RELATIVE weight; a node can still land above
     * what its memory absolutely holds (e.g. remainder handing, or a cluster
     * where every node is near its limit). Move the excess of over-cap nodes
     * to nodes with headroom, strongest first. If total cap < n_layers the
     * loop simply stops when nobody has headroom — graceful degradation to
     * the proportional split (see header contract). */
    int caps[64];
    if (n > (int)(sizeof(caps) / sizeof(caps[0]))) return 0; /* absurd n: skip repair */
    const uint64_t per_layer = model->layer_weight_bytes / (uint64_t)n_layers;
    const int avg = avg_layers_per_node(model, n);
    for (int i = 0; i < n; i++)
        caps[i] = node_layer_cap(model, &nodes[i], mode, ctx_size, avg, per_layer);

    for (int i = 0; i < n; i++) {
        while (out_counts[i] > caps[i]) {
            int moved = 0;
            for (int j = 0; j < n; j++) {
                if (j != i && out_counts[j] < caps[j]) {
                    out_counts[j]++;
                    out_counts[i]--;
                    moved = 1;
                    break;
                }
            }
            if (!moved) break;   /* no headroom anywhere — degrade gracefully */
        }
    }

    /* ---- boundary-multiple snap (align split boundaries, best-effort) ---
     * Some models prefer PP cuts on multiples of k (GLM-5.2: k=4, layers in a
     * group share a DSA indexer). Nudge each cumulative boundary to the
     * nearest multiple by shifting layers between the two adjacent stages,
     * only when both sides stay within [1, cap]. Estimates never get worse
     * than the proportional split by more than k-1 layers per stage. */
    const int k = (int)model->split_boundary_multiple;
    if (k > 1) {
        int cum = 0;
        for (int i = 0; i < n - 1; i++) {
            cum += out_counts[i];
            const int rem = cum % k;
            if (rem == 0) continue;
            const int up = k - rem;   /* grow stage i by `up` … */
            const int dn = rem;       /* … or shrink it by `dn` */
            if (up <= dn && out_counts[i] + up <= caps[i] &&
                out_counts[i + 1] - up >= 1) {
                out_counts[i] += up; out_counts[i + 1] -= up; cum += up;
            } else if (out_counts[i] - dn >= 1 &&
                       out_counts[i + 1] + dn <= caps[i + 1]) {
                out_counts[i] -= dn; out_counts[i + 1] += dn; cum -= dn;
            }
            /* neither direction legal — leave the ragged boundary */
        }
    }
    return 0;
}

/* ===== llama.cpp-engine scheduling (v2 rebuild WS-B2) ======================
 * Contracts + the usable-memory formula: include/idletoken_plan.h. */

/* Per-node engine overhead beyond weights + KV + workspace.
 *
 * RETIRED 2026-09-01: `768 MiB + weights/64`. It was calibrated on ONE small
 * model at ctx 4096 and then extrapolated, and it had no context term at all.
 * Measured against the engine's own dry-run at 256K
 * (results/memory-need-measured-20260901.md) it was 59% high on Qwen3.5-0.8B
 * and 9.6x LOW on DeepSeek-V2-Lite — 1013 MiB charged against 9764 MiB real.
 * The workspace's growth rate is set by the model's ARCHITECTURE (DS-V2-Lite
 * grows linearly with context, Qwen3.5 is flat), so the failure was not a bad
 * constant; it was the belief that a constant existed. The workspace is now a
 * measured per-model input (`compute_bytes_*`), and what remains here is only
 * what genuinely is per-NODE.
 *
 * CUDA context: the driver's own allocation when a process initializes CUDA.
 * MEASURED 2026-09-01 on an RTX 5060 Ti (driver-current): NVML reported
 * 16050 MiB free from outside the process, the engine reported 15172 MiB free
 * from inside it, i.e. **878 MiB**. Metal has no analogue (~0), so charging
 * the CUDA figure everywhere is conservative in the safe direction on a Mac.
 *
 * ⚠ This is per-node because each machine runs its own engine process and so
 * pays its own context. Weights, KV and workspace are NOT per-node: the
 * tensor split divides them.
 *
 * The 100 MiB is the ONLY margin in the whole budget, and it is deliberately
 * small: the standing rule (2026-09-01) is no reserves anywhere, and 100 MB is
 * the stated ceiling for the one exception. It covers allocator fragmentation,
 * not a category of cost we failed to enumerate — if a real shortfall appears,
 * measure it and give it its own term rather than growing this one. */
#define IDLETOKEN_LLAMA_CUDA_CONTEXT_BYTES (878ull * 1024 * 1024)
#define IDLETOKEN_LLAMA_NODE_MARGIN_BYTES  (100ull * 1024 * 1024)
#define idletoken_llama_node_overhead(model_bytes) \
    ((void)(model_bytes), \
     IDLETOKEN_LLAMA_CUDA_CONTEXT_BYTES + IDLETOKEN_LLAMA_NODE_MARGIN_BYTES)

uint32_t idletoken_llama_ctx_tier_of(uint32_t ctx_size) {
    if (ctx_size == 0) return 0;
    if (ctx_size <= IDLETOKEN_CTX_TIER_128K) return IDLETOKEN_CTX_TIER_128K;
    if (ctx_size <= IDLETOKEN_CTX_TIER_256K) return IDLETOKEN_CTX_TIER_256K;
    if (ctx_size == IDLETOKEN_CTX_TIER_1M)   return IDLETOKEN_CTX_TIER_1M;
    /* Between 256K and 1M there is nothing measured and nothing offered.
     * Returning the 1M slot would be a guess; returning 0 makes the planner
     * refuse, which is the documented treatment of an unmeasured window. */
    return 0;
}

int idletoken_llama_is_ctx_tier(uint32_t ctx_size) {
    return ctx_size == IDLETOKEN_CTX_TIER_128K ||
           ctx_size == IDLETOKEN_CTX_TIER_256K ||
           ctx_size == IDLETOKEN_CTX_TIER_1M;
}

uint64_t idletoken_llama_compute_bytes(const idletoken_llm_model_size *model,
                                       uint32_t ctx_size, uint8_t backend) {
    if (!model) return 0;
    if (ctx_size == 8192 && backend == IDLETOKEN_NODE_BACKEND_CUDA &&
        model->local_compute_bytes_8k_cuda) {
        return model->local_compute_bytes_8k_cuda;
    }
    /* Three product tiers, three measurements (docs/ctx-tiers-2026-09.md).
     * Nothing is interpolated between them: the low tiers are dominated by an
     * n_ubatch floor and only the high end is linear in ctx, so a midpoint
     * would be wrong in both directions depending on where you stood. */
    uint64_t cuda = 0, metal = 0, architecture_floor = 0;
    switch (idletoken_llama_ctx_tier_of(ctx_size)) {
        case IDLETOKEN_CTX_TIER_128K:
            cuda  = model->compute_bytes_128k_cuda;
            metal = model->compute_bytes_128k_metal;
            architecture_floor = model->candidate_mask_workspace_floor_128k;
            break;
        case IDLETOKEN_CTX_TIER_256K:
            cuda  = model->compute_bytes_256k_cuda;
            metal = model->compute_bytes_256k_metal;
            architecture_floor = model->candidate_mask_workspace_floor_256k;
            break;
        case IDLETOKEN_CTX_TIER_1M:
            cuda  = model->compute_bytes_1m_cuda;
            metal = model->compute_bytes_1m_metal;
            architecture_floor = model->candidate_mask_workspace_floor_1m;
            break;
        default:
            return 0;   /* not a product tier — refuse, never round */
    }
    /* The values above are complete backend measurements, so adding the mask
     * floor would count the same allocation twice. It is instead a negative
     * control on the measurement: a non-zero total smaller than a tensor the
     * graph necessarily materializes is stale or was measured on the wrong
     * graph, and must behave like no measurement at all. Validate each backend
     * independently; one good Metal number cannot make a bad CUDA row safe. */
    if (architecture_floor > 0) {
        if (cuda < architecture_floor) cuda = 0;
        if (metal < architecture_floor) metal = 0;
    }
    switch (backend) {
        case IDLETOKEN_NODE_BACKEND_CUDA:  return cuda;
        case IDLETOKEN_NODE_BACKEND_METAL: return metal;
        default: break;
    }
    /* Unknown backend: charge the larger. Picking one would be a guess about
     * the machine, and on GLM-5.2 that guess is wrong by 22x in the direction
     * that OOMs. If EITHER measurement is missing the answer is 0, which the
     * planner turns into a refusal — an unmeasured model must not become a
     * cheap one. */
    if (cuda == 0 || metal == 0) return 0;
    return cuda > metal ? cuda : metal;
}

uint8_t idletoken_llama_roster_backend(const idletoken_node_mem *nodes, int n) {
    if (!nodes || n <= 0) return IDLETOKEN_NODE_BACKEND_UNKNOWN;
    const uint8_t first = nodes[0].backend;
    if (first == IDLETOKEN_NODE_BACKEND_UNKNOWN)
        return IDLETOKEN_NODE_BACKEND_UNKNOWN;
    for (int i = 1; i < n; i++)
        if (nodes[i].backend != first) return IDLETOKEN_NODE_BACKEND_UNKNOWN;
    return first;
}

uint64_t idletoken_llama_node_usable(const idletoken_node_mem *node) {
    return node ? node->vram_usable : 0;
}

uint64_t idletoken_llama_kv_pool(const idletoken_node_mem *node) {
    if (!node) return 0;
    return node->vram_usable;
}

static uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    return UINT64_MAX - a < b ? UINT64_MAX : a + b;
}

static uint64_t sat_mul_u64(uint64_t a, uint64_t b) {
    return a && b > UINT64_MAX / a ? UINT64_MAX : a * b;
}

static uint64_t round_cells_256(uint64_t cells) {
    if (cells > UINT64_MAX - 255) return UINT64_MAX;
    return (cells + 255) / 256 * 256;
}

uint64_t idletoken_llama_mtp_compute_bytes(const idletoken_llm_model_size *model,
                                          uint32_t ctx_size, uint8_t backend) {
    if (!model || !model->mtp_enabled) return 0;
    uint64_t cuda = 0, metal = 0;
    switch (idletoken_llama_ctx_tier_of(ctx_size)) {
    case IDLETOKEN_CTX_TIER_128K:
        cuda = model->mtp_compute_bytes_128k_cuda;
        metal = model->mtp_compute_bytes_128k_metal;
        break;
    case IDLETOKEN_CTX_TIER_256K:
        cuda = model->mtp_compute_bytes_256k_cuda;
        metal = model->mtp_compute_bytes_256k_metal;
        break;
    case IDLETOKEN_CTX_TIER_1M:
        cuda = model->mtp_compute_bytes_1m_cuda;
        metal = model->mtp_compute_bytes_1m_metal;
        break;
    default: return 0;
    }
    uint64_t compute = 0;
    if (backend == IDLETOKEN_NODE_BACKEND_CUDA) compute = cuda;
    else if (backend == IDLETOKEN_NODE_BACKEND_METAL) compute = metal;
    else if (cuda && metal) compute = cuda > metal ? cuda : metal;
    return compute;
}

uint64_t idletoken_llama_mtp_bytes(const idletoken_llm_model_size *model,
                                  uint32_t ctx_size, uint8_t backend) {
    if (!model || !model->mtp_enabled) return 0;
    if ((!model->mtp_layers && !model->mtp_external_weight_bytes) ||
        (!model->mtp_weight_bytes && !model->mtp_external_weight_bytes) ||
        model->mtp_weight_bytes > model->total_bytes ||
        !model->mtp_kv_bytes_per_token) return UINT64_MAX;
    const uint64_t compute = idletoken_llama_mtp_compute_bytes(model, ctx_size, backend);
    if (!compute) return UINT64_MAX;
    /* The draft cache uses f16 independently of the target's selected KV
     * dtype. Never send this field through model_kv_scale(). */
    return sat_add_u64(model->mtp_external_weight_bytes, sat_add_u64(compute,
        sat_mul_u64(model->mtp_kv_bytes_per_token, ctx_size)));
}

uint64_t idletoken_llama_mtp_host_bytes(const idletoken_llm_model_size *model,
                                      uint32_t ctx_size, uint8_t backend) {
    if (!model || !model->mtp_enabled) return 0;
    uint64_t cuda = 0, metal = 0;
    switch (idletoken_llama_ctx_tier_of(ctx_size)) {
    case IDLETOKEN_CTX_TIER_128K:
        cuda = model->mtp_host_compute_bytes_128k_cuda;
        metal = model->mtp_host_compute_bytes_128k_metal;
        break;
    case IDLETOKEN_CTX_TIER_256K:
        cuda = model->mtp_host_compute_bytes_256k_cuda;
        metal = model->mtp_host_compute_bytes_256k_metal;
        break;
    case IDLETOKEN_CTX_TIER_1M:
        cuda = model->mtp_host_compute_bytes_1m_cuda;
        metal = model->mtp_host_compute_bytes_1m_metal;
        break;
    default: return 0;
    }
    if (backend == IDLETOKEN_NODE_BACKEND_CUDA) return cuda;
    if (backend == IDLETOKEN_NODE_BACKEND_METAL) return metal;
    return cuda > metal ? cuda : metal;
}

uint64_t idletoken_llama_kv_bytes(const idletoken_llm_model_size *model,
                                  uint32_t ctx_size) {
    if (!model) return 0;
    uint64_t bytes = model->kv_fixed_bytes_per_seq;
    if (model->dsv4_raw_bytes_per_cell != 0) {
        /* Mirrors llama-kv-cache-dsv4.cpp exactly: raw has one cell per
         * context token; CSA/HCA use compressed cell counts, each padded to a
         * 256-cell allocation boundary. csa_bytes_per_cell already includes
         * the lightning-indexer cache attached to CSA layers. */
        const uint64_t raw_cells = ctx_size;
        const uint64_t csa_cells = round_cells_256(((uint64_t)ctx_size + 3) / 4);
        const uint64_t hca_cells = round_cells_256(((uint64_t)ctx_size + 127) / 128);
        bytes = sat_add_u64(bytes,
            sat_mul_u64(model->dsv4_raw_bytes_per_cell, raw_cells));
        bytes = sat_add_u64(bytes,
            sat_mul_u64(model->dsv4_csa_bytes_per_cell, csa_cells));
        bytes = sat_add_u64(bytes,
            sat_mul_u64(model->dsv4_hca_bytes_per_cell, hca_cells));
        return bytes;
    }
    return sat_add_u64(bytes,
        sat_mul_u64(model->kv_bytes_per_token, (uint64_t)ctx_size));
}

void idletoken_llama_model_kv_scale(idletoken_llm_model_size *model,
                                    double scale) {
    if (!model || !(scale > 0.0)) return;
#define SCALE_FIELD(field_) \
    model->field_ = (uint64_t)((double)model->field_ * scale + 0.5)
    SCALE_FIELD(kv_bytes_per_token);
    SCALE_FIELD(dsv4_raw_bytes_per_cell);
    SCALE_FIELD(dsv4_csa_bytes_per_cell);
    SCALE_FIELD(dsv4_hca_bytes_per_cell);
#undef SCALE_FIELD
}

/* Bytes this model needs on `n_nodes` machines at `ctx_size`:
 * weights (whole file) + KV cache for the requested context + fixed per-node
 * engine overhead.
 *
 * ⚠ This is the FULL-SPEED requirement, not the feasibility bound — see
 * idletoken_llama_hard_need() for what actually has to be resident. It is
 * still the right number for "will this run WELL", which is what ctx sizing
 * and the single-node fast path ask. */
static uint64_t llplan_needed(const idletoken_llm_model_size *model,
                              uint32_t ctx_size, int n_nodes, uint8_t backend,
                              int coordinator_unified) {
    if (n_nodes < 1) n_nodes = 1;
    uint64_t need = sat_add_u64(model->total_bytes,
                                idletoken_llama_kv_bytes(model, ctx_size));
    /* The graph workspace is charged PER NODE, like the CUDA context. It used
     * to be charged once for the whole cluster on the theory that the tensor
     * split divides the graph; measured on the pinned engine (2026-09-13,
     * llama-fit-params dry-run across CUDA0 + a loopback rpc-server), it does
     * not. Every device reserves its own compute buffer, the last device in
     * the chain reserves roughly the whole-model peak, and the others reserve
     * a model-specific amount that is not a fraction of it:
     *
     *   Qwen3.5-0.8B @128K  peak 489 MiB -> 168 + 489 across two devices
     *   Qwen3.5-0.8B  @32K  peak 512 MiB ->  72 + 514
     *   Qwen3.5-27B  @128K  peak 617 MiB -> 250 + 617
     *   GLM-5.2      @256K  peak 1892 MiB -> 1740 + 1996
     *
     * Charging once therefore understated a two-machine cluster by 26-49%,
     * 1.84 GiB on GLM-5.2 — in the direction that admits a plan and then OOMs
     * during load. Charging the peak per node is within 1.3% of the measured
     * total on the large MoE (where it matters) and conservative on the small
     * dense models. The exact rule needs the secondary-device figure measured
     * per model and ctx tier, which the manifest does not carry yet;
     * results/moe-hybrid-1m-refusal-20260913.md §7 has the recipe. */
    need = sat_add_u64(need,
        sat_mul_u64((uint64_t)n_nodes,
                    idletoken_llama_compute_bytes(model, ctx_size, backend)));
    need = sat_add_u64(need,
        sat_mul_u64((uint64_t)n_nodes,
                    idletoken_llama_node_overhead(model->total_bytes)));
    /* The vision tower: once, not per node. It is indivisible and lives on the
     * coordinator's device (see idletoken_llm_model_size.mmproj_bytes). Zero
     * for a text-only model, so this line changes nothing for them. */
    need = sat_add_u64(sat_add_u64(need, model->mmproj_bytes),
                       idletoken_llama_mtp_bytes(model, ctx_size, backend));
    /* MTP blocks/KV are local, but a shared output head can still execute on
     * the final worker. TLS loopback measurement found 1,013,760 bytes there
     * in addition to the full local draft buffer. Charge the full measured
     * draft workspace per GPU, as for target workspaces, until per-split
     * profiles exist. This is conservative, not an exact remote allocation. */
    need = sat_add_u64(need, sat_mul_u64((uint64_t)n_nodes - 1,
        idletoken_llama_mtp_compute_bytes(model, ctx_size, backend)));
    return sat_add_u64(need, coordinator_unified
        ? idletoken_llama_mtp_host_bytes(model, ctx_size, backend) : 0);
}

uint64_t idletoken_llama_hard_need(const idletoken_llm_model_size *model,
                                   uint32_t ctx_size, int n_nodes,
                                   uint8_t backend) {
    if (!model) return 0;
    if (n_nodes < 1) n_nodes = 1;
    /* The workspace is resident like the KV cache is: it is allocated, not
     * mmap'd, so it belongs on this side of the line even though the weights
     * do not. Per node, for the reason measured in llplan_needed(). */
    uint64_t need = sat_add_u64(idletoken_llama_kv_bytes(model, ctx_size),
        sat_mul_u64((uint64_t)n_nodes,
                    idletoken_llama_compute_bytes(model, ctx_size, backend)));
    need = sat_add_u64(need,
        sat_mul_u64((uint64_t)n_nodes,
                    idletoken_llama_node_overhead(model->total_bytes)));
    need = sat_add_u64(need, sat_mul_u64((uint64_t)n_nodes - 1,
        idletoken_llama_mtp_compute_bytes(model, ctx_size, backend)));
    /* Resident like the KV cache: the tower is loaded into device memory, not
     * mmap'd. Once for the cluster, on the coordinator. */
    /* This backend-only diagnostic has no node memory-kind input. It reports
     * a conservative physical allocation budget; runtime admission separates
     * coordinator Host RAM from discrete VRAM exactly. */
    return sat_add_u64(sat_add_u64(need, model->mmproj_bytes),
        sat_add_u64(idletoken_llama_mtp_bytes(model, ctx_size, backend),
                    idletoken_llama_mtp_host_bytes(model, ctx_size, backend)));
}

uint64_t idletoken_llama_working_set(const idletoken_llm_model_size *model) {
    if (!model) return 0;
    /* The GGUF manifests currently expose the total file size and MoE routing
     * counts, but not the byte-exact split between always-hot tensors and each
     * expert's tensors. A ratio derived from expert counts would therefore be
     * a guess. Use the whole mapped file until the tensor-directory parser can
     * provide those exact byte buckets. This is deliberately conservative: it
     * may label a runnable MoE configuration "slow", but it never promises a
     * full-speed working set that was not measured. */
    return model->total_bytes;
}

uint32_t idletoken_llama_fit_ctx(uint64_t usable_bytes,
                                 const idletoken_llm_model_size *model,
                                 uint32_t ctx_want, uint32_t ctx_floor,
                                 uint8_t backend) {
    if (!model || ctx_want == 0) return 0;
    if (model->kv_bytes_per_token == 0 &&
        model->dsv4_raw_bytes_per_cell == 0) return ctx_want; /* unknown ≠ free */
    const uint64_t fixed = model->total_bytes +
                           idletoken_llama_node_overhead(model->total_bytes);
    if (usable_bytes <= fixed) return 0;
    uint32_t lo = 0, hi = ctx_want / 1024;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo + 1) / 2;
        /* The workspace is a function of the context being tried, so it has to
         * move inside the search — hoisting it into `fixed` would size the
         * window against a different window's workspace. */
        const uint64_t need = sat_add_u64(sat_add_u64(idletoken_llama_mtp_bytes(
                    model, mid * 1024u, backend), idletoken_llama_mtp_host_bytes(
                    model, mid * 1024u, backend)), sat_add_u64(fixed,
            sat_add_u64(idletoken_llama_kv_bytes(model, mid * 1024u),
                        idletoken_llama_compute_bytes(model, mid * 1024u,
                                                      backend))));
        if (need <= usable_bytes) lo = mid; else hi = mid - 1;
    }
    const uint32_t tokens = lo * 1024u;
    return tokens < ctx_floor ? 0 : tokens;
}

int idletoken_quant_bits_from_path(const char *path) {
    /* The client launches the coordinator with only a GGUF path (no
     * --model-id/--quant), so the weight-quant tier must read the file NAME:
     * curated downloads all carry the variant token ("...-UD-IQ2_XXS.gguf",
     * "...-Q4_K_M.gguf"). Scan for the LAST token shaped like a quant name —
     * (I)Q<digits>, BF16/F16, or MXFP4/FP4 at a word boundary — and return
     * its bits.
     * No match -> 0 (conservative tier), same never-guess-low rule. */
    if (!path || !path[0]) return 0;
    const char *base = path;
    for (const char *p = path; *p; p++)
        if (*p == '/' || *p == '\\') base = p + 1;
    int bits = 0;
    for (const char *p = base; *p; p++) {
        const int at_boundary =
            (p == base) || !((p[-1] >= 'A' && p[-1] <= 'Z') ||
                             (p[-1] >= 'a' && p[-1] <= 'z') ||
                             (p[-1] >= '0' && p[-1] <= '9'));
        if (!at_boundary) continue;
        const char *q = p;
        if ((q[0] == 'M' || q[0] == 'm') &&
            (q[1] == 'X' || q[1] == 'x') &&
            (q[2] == 'F' || q[2] == 'f') &&
            (q[3] == 'P' || q[3] == 'p')) q += 4;
        else if ((q[0] == 'F' || q[0] == 'f') &&
                 (q[1] == 'P' || q[1] == 'p')) q += 2;
        else if ((q[0] == 'B' || q[0] == 'b') &&
                 (q[1] == 'F' || q[1] == 'f')) q += 2;
        else {
            if (q[0] == 'I' || q[0] == 'i') q++;
            if (q[0] == 'Q' || q[0] == 'q') q++;
            else if (q[0] == 'F' || q[0] == 'f') q++;
            else continue;
        }
        if (!(*q >= '0' && *q <= '9')) continue;
        int b = 0;
        while (*q >= '0' && *q <= '9') b = b * 10 + (*q++ - '0');
        /* Must END the token here: "Qwen3" (Q + 3 + 'w'-less but followed by
         * '.') is a real trap only when letters follow; digits already
         * consumed, so reject a trailing letter that would make this a word. */
        if ((*q >= 'A' && *q <= 'Z' && *q != '_') || (*q >= 'a' && *q <= 'z'))
            continue;
        if (b >= 1 && b <= 32) bits = b;   /* keep scanning: LAST match wins */
    }
    return bits;
}

int idletoken_quant_weight_bits(const char *quant) {
    /* Use the same token parser as a GGUF filename. "first digit wins" read
     * the 3 in Qwen3.5 from the MXFP4 variant label and happened to choose the
     * same tier for the wrong reason. */
    return idletoken_quant_bits_from_path(quant);
}

/* REVISED 2026-09-02 (user decision), replacing the 08-26 three-tier rule:
 * q8_0 now covers EVERY quantized weight tier, 3 bit through 15, so Q5/Q6/Q8
 * no longer keep an f16 cache. f16 is left to BF16/F16 weights alone — an
 * unquantized model is the one case where a quantized cache would be the only
 * lossy thing in the pipeline. The 1-2 bit tier keeps q4_0.
 *
 * What this buys: on qwen3.8-27b Q8_K_XL @256K the growing KV drops 16.00 ->
 * 8.50 GiB, and the whole-cluster requirement 46.9 -> 39.4 GiB.
 *
 * ⚠ Not yet ppl-gated at the newly-covered tiers (5-15 bit). The 1-2 bit tier's
 * q4_0 has weak field evidence only (cluster-5 served weeks on it), and the
 * 3-4 bit tier's q8_0 likewise. Treat "q8_0 KV costs nothing measurable next to
 * Q8 weights" as an assumption on record, not a measurement.
 *
 * ⚠ Setting a type also makes the sidecar pass `-fa on` (a quantized V cache
 * requires flash attention), so that now applies to Q5-Q8 as well, where the
 * engine previously chose FA itself. */
int idletoken_llama_kv_tier_for_weight(int weight_bits) {
    if (weight_bits >= 1 && weight_bits <= 2) return IDLETOKEN_KV_TIER_Q4_0;
    if (weight_bits >= 3 && weight_bits <= 15) return IDLETOKEN_KV_TIER_Q8_0;
    /* 0 = unknown and >=16 = unquantized both keep f16. Unknown must not be
     * guessed DOWN: the planner and the engine agree only because both fall
     * back to f16 here, and a cheaper guess would under-charge the budget. */
    return IDLETOKEN_KV_TIER_F16;
}

const char *idletoken_llama_kv_tier_name(int tier) {
    switch (tier) {
        case IDLETOKEN_KV_TIER_F16:  return "f16";
        case IDLETOKEN_KV_TIER_Q8_0: return "q8_0";
        case IDLETOKEN_KV_TIER_Q4_0: return "q4_0";
        default: return "f16";
    }
}

int idletoken_llama_kv_tier_of_name(const char *name) {
    /* "" and bf16 both mean "the engine's default cache", which is what the
     * f16 slot was measured under. Everything else the escape hatch allows
     * (q5_1, q5_0, iq4_nl, q4_1) has NO measured workspace, and -1 says so
     * rather than letting a caller round it to a neighbour. */
    if (!name || !name[0]) return IDLETOKEN_KV_TIER_F16;
    for (int t = 0; t < IDLETOKEN_KV_TIER_COUNT; t++)
        if (strcmp(name, idletoken_llama_kv_tier_name(t)) == 0) return t;
    if (strcmp(name, "bf16") == 0) return IDLETOKEN_KV_TIER_F16;
    return -1;
}

const char *idletoken_llama_kv_type_for_weight(int weight_bits) {
    /* Derived, never a second boundary table: the f16 tier returns NULL so the
     * coordinator passes no -ctk/-ctv and the engine uses its own default,
     * which is the configuration the f16 workspace was measured under. */
    const int tier = idletoken_llama_kv_tier_for_weight(weight_bits);
    return tier == IDLETOKEN_KV_TIER_F16 ? NULL
                                         : idletoken_llama_kv_tier_name(tier);
}

double idletoken_llama_kv_growth_scale_for_weight(int weight_bits) {
    switch (idletoken_llama_kv_tier_for_weight(weight_bits)) {
        case IDLETOKEN_KV_TIER_Q4_0: return 18.0 / 64.0;
        case IDLETOKEN_KV_TIER_Q8_0: return 34.0 / 64.0;
        default:                     return 1.0;
    }
}

/* Display rounding is retained for diagnostics. Product starts use the exact
 * selected 128K, 256K, or 1M context and never call this as an automatic ladder. */
uint32_t idletoken_llama_ctx_display_tier(uint32_t max_ctx) {
    static const uint32_t tiers[] = {
        16384, 32768, 65536, 131072, 262144, 524288, 1048576,
    };
    uint32_t best = 0;
    for (size_t i = 0; i < sizeof(tiers) / sizeof(tiers[0]); i++) {
        if (tiers[i] > max_ctx) break;
        best = tiers[i];
    }
    return best;
}

int idletoken_llama_seq_slots(const idletoken_node_mem *node,
                              const idletoken_llm_model_size *model,
                              uint32_t ctx_size, double layer_share, int cap) {
    if (cap <= 0) cap = IDLETOKEN_LLAMA_SLOT_CAP;
    if (!node || !model || ctx_size == 0 || model->kv_bytes_per_token == 0)
        return 1;
    /* MTP memory profiles and recurrent rollback are validated for the
     * product's single sequence only; diagnostics must not promise another
     * sequence by applying the non-MTP proportional-cache formula. */
    if (model->mtp_enabled) return 1;
    if (!(layer_share > 0.0)) layer_share = 1.0;
    if (layer_share > 1.0)    layer_share = 1.0;

    /* The pool the KV will be allocated in — NOT the node's total capacity.
     * On a discrete card that is VRAM alone, because -ngl 99 puts the KV
     * there; see idletoken_llama_kv_pool for the machine this taught us. */
    const uint64_t pool = idletoken_llama_kv_pool(node);

    const uint64_t weights = (uint64_t)((double)model->total_bytes * layer_share);
    /* The workspace is split with the graph, so it takes the share; the CUDA
     * context does not — it costs the same on a machine holding three layers
     * as on one holding all of them. */
    const uint64_t workspace = (uint64_t)(
        (double)idletoken_llama_compute_bytes(model, ctx_size, node->backend) *
        layer_share);
    const uint64_t fixed = weights + workspace +
                           idletoken_llama_node_overhead(model->total_bytes);
    /* Also the slow-tier rule: weights that do not fit the KV pool are weights
     * spilling to host RAM, and a machine already paying PCIe per token must
     * not also be asked to hold a second context in the memory it ran out of. */
    if (pool <= fixed) return 1;

    const uint64_t kv_per_seq =
        (uint64_t)((double)idletoken_llama_kv_bytes(model, ctx_size) * layer_share);
    if (kv_per_seq == 0) return 1;

    uint64_t slots = (pool - fixed) / kv_per_seq;
    if (slots < 1) return 1;
    if (slots > (uint64_t)cap) slots = (uint64_t)cap;
    return (int)slots;
}

static uint64_t mul_div_ceil_u64(uint64_t value, uint32_t num, uint32_t den) {
    if (den == 0) return UINT64_MAX;
    const uint64_t q = value / den;
    const uint64_t r = value % den;
    const uint64_t whole = sat_mul_u64(q, num);
    const uint64_t tail = (r * num + den - 1) / den;
    return sat_add_u64(whole, tail);
}

/* The exact per-layer expert buckets come from the selected GGUF's tensor
 * directory. A real parse is self-consistent by construction; a synthetic or
 * corrupt size table might not be, and a planner that trusted it would move
 * bytes that do not exist (and admit a node that then OOMs). Both Hybrid
 * shapes refuse to plan from a table that does not add up. */
typedef struct {
    uint64_t slot_bytes, max_tensor, weights;
} moe_cache_geometry;

static int moe_cache_add_layer(const idletoken_llm_model_size *model,
                               uint32_t layer, moe_cache_geometry *cache) {
    const uint64_t slots = model->expert_pool_slot_bytes_per_layer[layer];
    const uint64_t tensor = model->expert_pool_max_tensor_per_layer[layer];
    const uint64_t count = model->expert_pool_weight_count_per_layer[layer];
    if (model->expert_bytes_per_layer[layer] == 0)
        return slots == 0 && tensor == 0 && count == 0 ? 0 : -1;
    if (!slots || !tensor || !count ||
        tensor > model->expert_bytes_per_layer[layer] ||
        slots > model->expert_bytes_per_layer[layer] ||
        UINT64_MAX - cache->slot_bytes < slots ||
        UINT64_MAX - cache->weights < count) return -1;
    cache->slot_bytes += slots;
    cache->weights += count;
    if (tensor > cache->max_tensor) cache->max_tensor = tensor;
    return 0;
}

/* Fixed cost of the post-load expert POOL, if the engine gets to create one:
 * its own full-tensor staging buffer, the 512-byte tail on every per-weight
 * allocation, and the device reserve sched_moe_auto_enable() leaves
 * uncommitted.
 *
 * The base GPU requirement excludes this cost: cache-target selection checks
 * it against the remaining VRAM separately. Do not charge it twice. A fixed
 * single-node plan may retain the correctness-only zero-pool path; explicit
 * cluster AUTO requires space for at least the active experts and fails
 * loudly if the measured runtime allocation cannot satisfy that contract.
 *
 * ⚠ The reserve is the engine's, and it has moved twice: 512 MiB under patch
 * 0006, 1 GiB under 0012, back to 512 MiB under 0017. Name the patch when
 * touching it — reading only 0012 is how this comment nearly grew a second
 * wrong constant. Current value tracks sched_moe_auto_enable() as of 0017. */
static uint64_t moe_cache_fixed(const moe_cache_geometry *cache) {
    if (!cache->weights) return 0;
    return sat_add_u64(512ull << 20, sat_add_u64(cache->max_tensor,
        sat_mul_u64(sat_add_u64(cache->weights, 1), 512)));
}

uint32_t idletoken_llama_moe_cache_target_experts(
                                    const idletoken_llm_model_size *model) {
    if (!model || model->n_expert == 0 || model->n_expert_used == 0 ||
        model->n_expert_used > model->n_expert) return 0;
    /* A two-route floor prevents the top-k-only cliff, but it is still tiny
     * for sparse models: Qwen3.5 has 256 experts and activates 8, so 16 slots
     * retained too little route history and cold decode plateaued around
     * 31--34 tok/s on the 16-GiB Windows test node. A population floor is the
     * model-generic signal for route diversity: one third restored 40--44
     * tok/s without naming a model, GPU, layer count, or byte size. Exact
     * per-tensor accounting and the relaxed pass remain the resource gates.
     *
     * Write both ceilings without overflowing uint32_t. */
    const uint32_t two_routes = model->n_expert_used > model->n_expert / 2
        ? model->n_expert : model->n_expert_used * 2;
    const uint32_t population = model->n_expert / 3 +
        (model->n_expert % 3 != 0);
    return two_routes > population ? two_routes : population;
}

static uint64_t moe_cache_need(const moe_cache_geometry *cache,
                               uint32_t slots) {
    if (!slots) return 0;
    return sat_add_u64(moe_cache_fixed(cache),
        sat_mul_u64(cache->slot_bytes, slots));
}

static uint64_t moe_cache_floor(const idletoken_llm_model_size *model,
                                const moe_cache_geometry *cache) {
    const uint32_t target = idletoken_llama_moe_cache_target_experts(model);
    if (target == 0) return UINT64_MAX;
    return moe_cache_need(cache, target);
}

int idletoken_llama_moe_cache_budget(const idletoken_llm_model_size *model,
                                    uint32_t lo, uint32_t hi,
                                    uint64_t *slot_bytes, uint64_t *fixed_bytes) {
    if (!model || !slot_bytes || !fixed_bytes || lo > hi ||
        hi > model->n_layers || hi > IDLETOKEN_LLPLAN_MAX_LAYERS ||
        model->n_expert_used == 0 || model->n_expert_used > model->n_expert) return -1;
    moe_cache_geometry cache = {0};
    for (uint32_t layer = lo; layer < hi; layer++)
        if (moe_cache_add_layer(model, layer, &cache) != 0) return -1;
    if (moe_cache_floor(model, &cache) == UINT64_MAX) return -1;
    *slot_bytes = cache.slot_bytes;
    *fixed_bytes = moe_cache_fixed(&cache);
    return 0;
}

/* Exact buckets from the GGUF, or the manifest's measured total spread evenly
 * because there is no GGUF yet. Both are plannable; only the first is
 * launchable, which `idletoken_llama_plan.estimated` carries downstream (the
 * coordinator refuses an estimated plan, the client labels it). Letting the
 * estimate through is what puts a RAM figure on the card BEFORE a 80 GB
 * download, which is the moment the figure is for. */
static int expert_buckets_consistent(const idletoken_llm_model_size *model) {
    if ((!model->expert_bytes_complete && !model->expert_bytes_estimated) ||
        model->expert_bytes_total == 0 ||
        model->expert_bytes_total > model->total_bytes ||
        model->n_layers > IDLETOKEN_LLPLAN_MAX_LAYERS) {
        return 0;
    }
    uint64_t sum = 0;
    uint64_t weights = model->weight_bytes_shared;
    for (uint32_t i = 0; i < model->n_layers; i++) {
        if (model->weight_bytes_per_layer[i] < model->expert_bytes_per_layer[i]) return 0;
        sum = sat_add_u64(sum, model->expert_bytes_per_layer[i]);
        weights = sat_add_u64(weights, model->weight_bytes_per_layer[i]);
    }
    uint64_t slots = 0, fixed = 0;
    return sum == model->expert_bytes_total && weights == model->total_bytes &&
        idletoken_llama_moe_cache_budget(model, 0, model->n_layers, &slots, &fixed) == 0 && slots > 0;
}

/* Find a contiguous per-node layer placement for cluster MoE Hybrid.
 *
 * This is deliberately separate from the GPU-only water-fill below. The old
 * plan remains byte-for-byte the first choice; this search runs only when that
 * plan cannot fit. A candidate node keeps the full layer, attention, KV and
 * workspace share on its GPU, then moves the smallest prefix of that node's
 * own routed-expert tensors to the same machine's RAM. Dynamic programming
 * picks the feasible set of boundaries with the fewest total RAM bytes.
 *
 * llama.cpp normally assigns its extra virtual output-layer slice to the
 * final device. Hybrid overrides the output head onto the coordinator and
 * charges actual shared/head bytes to slot 0, while tensor_split below covers
 * only contiguous transformer blocks. Each cumulative split is placed halfway
 * between the last layer of the left node and the first layer of the right node. A split exactly at
 * `boundary/(L+1)` is a floating-point tie: formatting it for argv made layer
 * 18 move to the wrong device in the reverse Windows topology, so the worker
 * cache expected 75 expert tensors while its real graph held 72. */
/* Whether `spill` bytes of experts may live in a node's RAM: the usable RAM
 * the probe measured, whole, and — when the node measured it — no more than
 * the host memory its GPU can page-lock (`ram_pinnable`). No percentage share
 * and no guessed host overhead (owner's rule, 2026-09-07): capacity is the
 * plain sum of what the machine reports, and the need side carries only
 * measured costs. A 72 % share and a "2 GiB + spill/8" term lived here for
 * one night after a 64 GiB Windows test node froze with 44.9 GiB of experts;
 * that was one
 * observation, not a measurement, and a fixed share means something
 * different on every machine.
 *
 * The pinnable ceiling IS a measurement (rpc-server --pinned-probe, cached
 * per machine, see idletoken_engine_pinned_ceiling): the engine keeps the
 * RAM-resident experts in the GPU's page-locked host buffers, and when the
 * lock fails it silently continues in pageable memory at a fraction of the
 * PCIe speed — a 48 GiB Windows test node was handed 31.4 GiB on 2026-09-07 and decoded at
 * 1.4–5.6 tok/s with an idle GPU. 0 = not measured = unconstrained. */
static uint64_t ram_expert_cap(const idletoken_node_mem *nd) {
    uint64_t cap = nd->ram_usable;
    if (nd->ram_pinnable > 0 && nd->ram_pinnable < cap) cap = nd->ram_pinnable;
    return cap;
}

static int ram_expert_fits(uint64_t spill, const idletoken_node_mem *nd) {
    return spill <= ram_expert_cap(nd);
}


/* `gap` receives the reason Hybrid could not close the shortfall, for the
 * caller's refusal sentence. Empty means there was nothing to attempt (a dense
 * model), and the GPU-only sentence is then the whole truth.
 *
 * Every other failure MUST say that Hybrid was attempted and which gate closed
 * it. Without that the refusal prints one number — the sum of the cluster's
 * VRAM — and says nothing about host RAM, so on 2026-09-13 a two-machine pair
 * holding 83 GiB of RAM refused an 80.93 GiB MoE model at ctx 1M with
 * "31.27 GiB available — 67.13 GiB short", and the only available reading was
 * that the planner had forgotten RAM entirely. It had not: RAM may hold routed
 * experts and nothing else, and at that window the KV cache alone (14.00 GiB)
 * plus the non-expert weights, workspace and per-machine context already
 * exceeded both cards. That is a sentence the refusal has to be able to say. */
/* `cache_slots` = require each owner that spills experts to keep this many
 * cache slots free. The strict target is the larger of two complete routes and
 * one third of the GGUF's expert population, capped at the total expert count.
 * The active route alone is only an execution floor. A top-k-only pool caused
 * a real discrete-boundary regression: slightly MORE usable VRAM kept one
 * extra Qwen block on the GPU, collapsed the remaining pool from 16 to 8
 * slots, and cut cold decode roughly in half on Windows. Two routes removed
 * the cliff but still plateaued around 31--34 tok/s; the population floor
 * restored the measured 40--44 tok/s range (2026-09-26).
 *
 * The caller tries the strict target first, then the largest achievable common
 * target covering an active route, and only then zero. Zero preserves the old
 * correctness-only availability when even an active-route cache cannot fit on
 * every spilled owner. Each fixed target minimizes total owner-local RAM. */
static int try_cluster_moe_hybrid(const idletoken_llm_model_size *model,
                                  const idletoken_node_mem *nodes,
                                  int n, uint32_t ctx_size, uint8_t backend,
                                  idletoken_llama_plan *out,
                                  char *gap, size_t gap_cap, uint32_t cache_slots) {
    if (gap && gap_cap) gap[0] = '\0';
    if (!model || !nodes || !out || n < 2 || model->n_expert == 0) return 0;
    if (!expert_buckets_consistent(model)) {
        if (gap && gap_cap)
            snprintf(gap, gap_cap,
                     "MoE Hybrid could move routed experts to host RAM, but the "
                     "selected GGUF's exact expert-tensor layout is unavailable "
                     "or does not add up, and Hybrid will not guess it.");
        return 0;
    }
    if (model->n_layers < (uint32_t)n) {
        if (gap && gap_cap)
            snprintf(gap, gap_cap,
                     "MoE Hybrid cannot be planned: this model has %u blocks for "
                     "%d machines, so at least one machine would own none.",
                     model->n_layers, n);
        return 0;
    }

    int has_ram_node = 0;
    for (int i = 0; i < n; ++i) {
        const idletoken_node_mem * nd = &nodes[out->order[i]];
        if (!nd->unified && nd->backend == IDLETOKEN_NODE_BACKEND_CUDA &&
            nd->ram_usable > 0) {
            has_ram_node = 1;
            break;
        }
    }
    if (!has_ram_node) {
        if (gap && gap_cap)
            snprintf(gap, gap_cap,
                     "MoE Hybrid needs at least one machine that can hold expert "
                     "tensors in its own RAM, and none here can: a machine offers "
                     "owner-local RAM only with a discrete CUDA GPU and an engine "
                     "carrying the node-local MoE commands (unified-memory hosts "
                     "spend one budget, so moving experts there frees nothing).");
        return 0;
    }

    const uint32_t layers = model->n_layers;
    const uint32_t denom = layers + model->mtp_layers + 1;
    const uint64_t kv_all = idletoken_llama_kv_bytes(model, ctx_size);
    const uint64_t mtp_compute = idletoken_llama_mtp_compute_bytes(model, ctx_size, backend);
    const uint64_t graph_bytes = sat_add_u64(
        idletoken_llama_compute_bytes(model, ctx_size, backend), mtp_compute);
    const uint64_t mtp_weights = model->mtp_enabled ? model->mtp_weight_bytes : 0;
    const uint64_t mtp_extra = idletoken_llama_mtp_bytes(model, ctx_size, backend);
    if (mtp_weights > model->weight_bytes_shared || mtp_extra == UINT64_MAX) return 0;
    const uint64_t mtp_local_kv = mtp_extra - mtp_compute;
    const uint64_t host_bytes = idletoken_llama_mtp_host_bytes(model, ctx_size, backend);
    const uint64_t host_gpu = nodes[out->order[0]].unified ? host_bytes : 0;
    const uint64_t host_ram = nodes[out->order[0]].unified ? 0 : host_bytes;
    uint64_t weight_prefix[IDLETOKEN_LLPLAN_MAX_LAYERS + 1] = {0};
    for (uint32_t l = 0; l < layers; ++l)
        weight_prefix[l + 1] = sat_add_u64(weight_prefix[l], model->weight_bytes_per_layer[l]);
    const uint64_t overhead = idletoken_llama_node_overhead(model->total_bytes);
    const uint64_t inf = UINT64_MAX;
    uint64_t dp[IDLETOKEN_LLPLAN_MAX_NODES + 1][IDLETOKEN_LLPLAN_MAX_LAYERS + 1];
    int16_t prev[IDLETOKEN_LLPLAN_MAX_NODES + 1][IDLETOKEN_LLPLAN_MAX_LAYERS + 1];
    uint16_t spill_hi[IDLETOKEN_LLPLAN_MAX_NODES + 1][IDLETOKEN_LLPLAN_MAX_LAYERS + 1];
    uint64_t spill_at[IDLETOKEN_LLPLAN_MAX_NODES + 1][IDLETOKEN_LLPLAN_MAX_LAYERS + 1];
    uint64_t gpu_at[IDLETOKEN_LLPLAN_MAX_NODES + 1][IDLETOKEN_LLPLAN_MAX_LAYERS + 1];
    uint64_t gpu_max_at[IDLETOKEN_LLPLAN_MAX_NODES + 1][IDLETOKEN_LLPLAN_MAX_LAYERS + 1];

    for (int i = 0; i <= n; ++i) {
        for (uint32_t l = 0; l <= layers; ++l) {
            dp[i][l] = inf;
            prev[i][l] = -1;
            spill_hi[i][l] = 0;
            spill_at[i][l] = 0;
            gpu_at[i][l] = 0;
            gpu_max_at[i][l] = 0;
        }
    }
    dp[0][0] = 0;

    for (int used = 1; used <= n; ++used) {
        const int slot = used - 1;
        idletoken_node_mem owner = nodes[out->order[slot]];
        if (slot == 0 && host_ram) {
            if (owner.ram_usable < host_ram) return 0;
            owner.ram_usable -= host_ram;
            /* Host workspace spends ordinary physical RAM, not page-locked
             * expert bytes.  The remaining expert capacity is therefore
             * min(pinnable, remaining physical), not pinnable-host_ram. */
            if (owner.ram_pinnable > owner.ram_usable)
                owner.ram_pinnable = owner.ram_usable;
        }
        const idletoken_node_mem * nd = &owner;
        const uint32_t min_hi = (uint32_t)used;
        const uint32_t max_hi = layers - (uint32_t)(n - used);
        for (uint32_t hi = min_hi; hi <= max_hi; ++hi) {
            for (uint32_t lo = (uint32_t)(used - 1); lo < hi; ++lo) {
                if (dp[used - 1][lo] == inf) continue;
                const uint32_t count = hi - lo;
                /* Layer count controls placement, not weight bytes. Mixed
                 * quantization can make later blocks much larger. Price the
                 * exact owner range; only shared/head bytes belong to slot 0.
                 * KV follows the layer share. Graph peak is not additive by
                 * layer: a short range can still contain its largest operation.
                 * Charge the measured whole-model peak per owner. */
                /* The vision tower rides with the shared weights: both are
                 * carried by slot 0 alone (order[0] is the coordinator) and
                 * neither divides with the layers. Without it a vision MoE
                 * would be admitted ~0.9 GiB short of what the coordinator
                 * actually loads — and the four vision MoE models are exactly
                 * the ones that reach this Hybrid path. */
                const uint64_t weights = sat_add_u64(weight_prefix[hi] - weight_prefix[lo],
                    slot == 0 ? sat_add_u64(model->weight_bytes_shared,
                                            model->mmproj_bytes) : 0);
                uint64_t gpu = sat_add_u64(overhead, sat_add_u64(weights,
                    sat_add_u64(graph_bytes, mul_div_ceil_u64(kv_all, count, layers))));
                if (slot == 0) gpu = sat_add_u64(gpu, sat_add_u64(host_gpu, mtp_local_kv));
                const uint64_t gpu_base = gpu;
                uint64_t spill = 0;
                moe_cache_geometry cache = {0};
                uint32_t cpu_hi = lo;
                /* `gpu` is what this owner must hold and is what the plan
                 * reports; `gate` is what the search has to fit, which in the
                 * strict pass also leaves the pool its floor. Keeping them
                 * apart is what lets moe_pool_bytes stay "the leftover". */
                uint64_t gate = gpu;
                if (gate > nd->vram_usable) {
                    if (nd->unified || nd->backend != IDLETOKEN_NODE_BACKEND_CUDA ||
                        nd->ram_usable == 0) {
                        continue;
                    }
                    /* Move this node's routed experts to its RAM one layer at
                     * a time until the GPU share fits. The subtraction is of
                     * THIS layer's experts and saturates at zero. The previous
                     * form compared the CUMULATIVE spill with the remaining
                     * GPU need and zeroed the need once the two crossed:
                     * on 2026-09-06 that admitted DeepSeek-V4-Flash [0,35) on
                     * a 15.7 GiB card with 20 of 35 layers spilled (35.9 GiB)
                     * while the other 15 layers' experts (29 GB) were deemed
                     * to fit a GPU with no room — Windows paged them to host
                     * memory and the pair decoded at 1.9 tok/s. */
                    while (cpu_hi < hi && gate > nd->vram_usable) {
                        const uint64_t e = model->expert_bytes_per_layer[cpu_hi];
                        spill = sat_add_u64(spill, e);
                        if (moe_cache_add_layer(model, cpu_hi, &cache) != 0) break;
                        /* The ordinary graph allocator owns one full
                         * expert-tensor staging buffer per device for the
                         * RAM-resident experts, and it owns it from load. The
                         * worker has this local arena IN ADDITION to the RPC
                         * client's graph buffer (measured separately in k1).
                         * This one IS an admission cost. */
                        const uint64_t staging = cache.weights
                            ? sat_add_u64(cache.max_tensor, 512) : 0;
                        const uint64_t want = sat_add_u64(staging,
                            moe_cache_need(&cache, cache_slots));
                        /* The expert POOL is not. It is created after the first
                         * complete graph, sized from whatever VRAM is free THEN
                         * (sched_moe_auto_enable, patch 0012), and when the room
                         * is not there the engine logs "adaptive cache not
                         * enabled" and keeps running without it — slower, but
                         * running. Charging its floor here made the planner
                         * refuse plans the engine can load: 2026-09-13,
                         * DSv4-Flash IQ1_M at ctx 1M on two 16 GiB cards came
                         * out 2.51 GiB short, and the floor was 4.87 GiB of
                         * that. It was an admission term when the coordinator
                         * still had to pre-size the pool (patch 0006); 0012
                         * moved the decision into the engine and this did not
                         * follow. The pool budget below still reports the room,
                         * which is what the engine actually consults. */
                        const uint64_t rest = gpu_base > spill ? gpu_base - spill : 0;
                        gpu  = sat_add_u64(rest, staging);
                        gate = sat_add_u64(rest, want);
                        cpu_hi++;
                    }
                    /* The independent RAM/pinnable gate uses measured node
                     * ceilings; it must not borrow another owner's capacity. */
                    if (gate > nd->vram_usable || !ram_expert_fits(spill, nd)) continue;
                }
                /* For this cache target, minimize admitted RAM bytes. */
                const uint64_t cost = sat_add_u64(dp[used - 1][lo], spill);
                const uint64_t gpu_max = gpu > gpu_max_at[used - 1][lo] ? gpu : gpu_max_at[used - 1][lo];
                if (cost < dp[used][hi] || (cost == dp[used][hi] && gpu_max < gpu_max_at[used][hi])) {
                    dp[used][hi] = cost;
                    prev[used][hi] = (int16_t)lo;
                    spill_hi[used][hi] = (uint16_t)cpu_hi;
                    spill_at[used][hi] = spill;
                    gpu_at[used][hi] = gpu;
                    gpu_max_at[used][hi] = gpu_max;
                }
            }
        }
    }
    if (dp[n][layers] == inf) {
        if (gap && gap_cap) {
            /* Two different dead ends, and the useful sentence differs.
             *
             * `resident` is a true lower bound on what the cluster must keep in
             * GPU memory with EVERY routed expert already in RAM: RAM takes
             * expert tensors and nothing else. The expert cache/staging each
             * card must also hold is deliberately left out of it, so the first
             * branch is only claimed when the bound alone already exceeds the
             * cluster's VRAM — no argument about staging can rescue that. */
            uint64_t vram_sum = 0, ram_cap_sum = 0, tight_cap = 0;
            int eligible = 0, tight = -1;
            for (int i = 0; i < n; ++i) {
                idletoken_node_mem available = nodes[out->order[i]];
                vram_sum = sat_add_u64(vram_sum, available.vram_usable);
                if (i == 0 && host_ram) {
                    if (available.ram_usable < host_ram) continue;
                    available.ram_usable -= host_ram;
                    if (available.ram_pinnable > available.ram_usable)
                        available.ram_pinnable = available.ram_usable;
                }
                const idletoken_node_mem * nd = &available;
                if (nd->unified || nd->backend != IDLETOKEN_NODE_BACKEND_CUDA ||
                    nd->ram_usable == 0)
                    continue;
                const uint64_t cap = ram_expert_cap(nd);
                ram_cap_sum = sat_add_u64(ram_cap_sum, cap);
                if (tight < 0 || cap < tight_cap) { tight = i; tight_cap = cap; }
                eligible++;
            }
            const uint64_t non_expert = model->total_bytes > model->expert_bytes_total
                ? model->total_bytes - model->expert_bytes_total : 0;
            const uint64_t per_node = sat_add_u64(graph_bytes, overhead);
            const uint64_t resident = sat_add_u64(host_gpu, sat_add_u64(mtp_local_kv, sat_add_u64(model->mmproj_bytes,
                sat_add_u64(non_expert,
                    sat_add_u64(kv_all, sat_mul_u64((uint64_t)n, per_node))))));
            /* The refused placement's two halves, for the resource card: RAM
             * would have to hold every routed expert, and `resident` is the
             * floor of what stays in video memory even then. Both are
             * diagnostics on a REFUSE — never a plan — and they replace the
             * GPU-only figure the caller set, which describes a placement this
             * model cannot use. */
            out->ram_need_bytes = sat_add_u64(model->expert_bytes_total, host_ram);
            out->gpu_need_bytes = resident;
            if (resident > vram_sum)
                snprintf(gap, gap_cap,
                         "MoE Hybrid was planned and cannot close it: host RAM may "
                         "hold routed expert tensors (%.2f GiB of them) and nothing "
                         "else, so even with every expert in RAM %.2f GiB stays in "
                         "GPU memory — %.2f GiB of non-expert weights, %.2f GiB of "
                         "KV cache for this window, and %d x %.2f GiB of workspace "
                         "and engine context — against %.2f GiB of usable VRAM.",
                         (double)model->expert_bytes_total / (double)GiB,
                         (double)resident / (double)GiB,
                         (double)non_expert / (double)GiB,
                         (double)kv_all / (double)GiB,
                         n, (double)per_node / (double)GiB,
                         (double)vram_sum / (double)GiB);
            else if (tight >= 0)
                snprintf(gap, gap_cap,
                         "MoE Hybrid was planned and cannot close it: host RAM may "
                         "hold routed expert tensors (%.2f GiB of them) and nothing "
                         "else, and a layer's experts must live in the RAM of the "
                         "machine that owns that layer — %d machine(s) offer %.2f GiB "
                         "of expert RAM (%s the least at %.2f GiB), and no split of "
                         "the %u blocks leaves every machine's own share of the "
                         "%.2f GiB KV cache for this window, plus workspace and "
                         "expert staging, inside its VRAM.",
                         (double)model->expert_bytes_total / (double)GiB,
                         eligible, (double)ram_cap_sum / (double)GiB,
                         nodes[out->order[tight]].label[0]
                             ? nodes[out->order[tight]].label : "one machine",
                         (double)tight_cap / (double)GiB, layers,
                         (double)kv_all / (double)GiB);
        }
        return 0;
    }

    uint32_t cursor = layers;
    uint64_t total_gpu = 0;
    for (int used = n; used >= 1; --used) {
        const int slot = used - 1;
        const int lo = prev[used][cursor];
        if (lo < 0) return 0;
        const idletoken_node_mem * nd = &nodes[out->order[slot]];
        out->layer_lo[slot] = (uint32_t)lo;
        out->layer_hi[slot] = cursor;
        out->cpu_moe_layer_hi[slot] = spill_hi[used][cursor];
        out->cpu_moe_bytes_per_node[slot] = spill_at[used][cursor];
        out->gpu_need_bytes_per_node[slot] = gpu_at[used][cursor];
        /* Cache only the minimum prefix selected by the resource solver.
         *
         * The budget is the WHOLE leftover, not leftover + floor: since
         * 2026-09-13 the need above no longer reserves the floor, so the
         * leftover already contains whatever room a pool could use. Adding the
         * floor on top of it (which was right while the need reserved it)
         * counts that room twice, and the fixed-pool paths in coord_main turn
         * bytes into slots — i.e. it would size a pool for VRAM that is not
         * there. A leftover smaller than the floor is the honest answer "no
         * pool here": coord_moe_pool_room() then yields zero slots. */
        uint64_t slot_bytes = 0, fixed_bytes = 0;
        if (idletoken_llama_moe_cache_budget(model, (uint32_t)lo,
                out->cpu_moe_layer_hi[slot], &slot_bytes, &fixed_bytes) != 0) return 0;
        out->moe_pool_bytes_per_node[slot] =
            nd->vram_usable - out->gpu_need_bytes_per_node[slot];
        total_gpu = sat_add_u64(total_gpu, out->gpu_need_bytes_per_node[slot]);
        cursor = (uint32_t)lo;
    }
    if (cursor != 0) return 0;

    /* llama.cpp assigns layer il from the position il/(L+1), including the
     * output layer at L. Put each device boundary strictly between two layer
     * positions, never on one. These are placement controls, not byte-budget
     * fractions; the exact per-node byte gates above remain authoritative. */
    double previous_cut = 0.0;
    for (int slot = 0; slot < n; ++slot) {
        const double cut = slot == n - 1
            ? 1.0
            : ((double)out->layer_hi[slot] - 0.5) / (double)denom;
        out->tensor_split[slot] = cut - previous_cut;
        previous_cut = cut;
    }

    out->kind = IDLETOKEN_LLPLAN_CLUSTER;
    out->output_head_local = 1;
    out->cpu_moe_bytes = 0;
    for (int slot = 0; slot < n; ++slot)
        out->cpu_moe_bytes = sat_add_u64(out->cpu_moe_bytes, out->cpu_moe_bytes_per_node[slot]);
    out->ram_need_bytes = sat_add_u64(out->cpu_moe_bytes, host_ram);
    out->mtp_host_ram_bytes = host_ram;
    out->gpu_need_bytes = total_gpu;
    out->working_set_fits = 1;
    if (out->cpu_moe_bytes == 0) {
        /* The exact layer DP is also a valid repair for a GPU-only split whose
         * continuous ratios cross a discrete layer/indivisible-resource
         * boundary. Calling that HYBRID with 0 bytes in RAM leaked a false
         * mode into the UI and made the coordinator enable CPU placement for
         * a plan that uses none. */
        out->mode = IDLETOKEN_MODE_GPU_ONLY;
        out->cluster_moe_hybrid = 0;
        snprintf(out->why, sizeof(out->why),
                 "CLUSTER GPU_ONLY: exact contiguous layer placement fits every "
                 "machine's own GPU memory; no routed-expert tensor is placed "
                 "in RAM. The output head stays on the coordinator.");
    } else {
        out->mode = IDLETOKEN_MODE_HYBRID;
        out->cluster_moe_hybrid = 1;
        snprintf(out->why, sizeof(out->why),
                 "CLUSTER HYBRID (node-local MoE): %.2f GiB of routed-expert "
                 "tensors stay in RAM on the same machines that own their layers; "
                 "only selected expert ranges move over each machine's local PCIe "
                 "link. Expert weights never cross the LAN; only layer-boundary "
                 "hidden states do. The output head stays on the coordinator so "
                 "the final worker returns one hidden vector, not full logits.",
                 (double)out->cpu_moe_bytes / (double)GiB);
    }
    return 1;
}

/* Exact sparse-table accounting is a launch requirement. A manifest-only
 * total may drive the pre-download resource card, but it is marked estimated
 * downstream and the coordinator already refuses estimated plans. */
static int engram_table_layout_consistent(
        const idletoken_llm_model_size *model) {
    if (!model || model->engram_table_bytes_total == 0) return 1;
    if (model->engram_table_bytes_total > model->total_bytes ||
        model->n_layers == 0 ||
        model->n_layers > IDLETOKEN_LLPLAN_MAX_LAYERS ||
        (model->engram_table_bytes_complete &&
         model->engram_table_bytes_estimated)) return 0;
    if (!model->engram_table_bytes_complete &&
        !model->engram_table_bytes_estimated) return 0;
    uint64_t sum = 0;
    for (uint32_t i = 0; i < model->n_layers; ++i) {
        if (model->engram_table_bytes_per_layer[i] >
            model->weight_bytes_per_layer[i]) return 0;
        sum = sat_add_u64(sum, model->engram_table_bytes_per_layer[i]);
    }
    return sum == model->engram_table_bytes_total;
}

/* Build the GPU-visible model after extracting its sparse Engram lookup
 * tables. For a GPU_ONLY attempt the tables are re-added as an indivisible
 * coordinator-local allocation (`mmproj_bytes` already has precisely those
 * placement semantics). For a host attempt the caller charges the same bytes
 * to coordinator RAM instead. The temporary copy never escapes this planner;
 * the real vision-tower field and registry remain unchanged. */
static int engram_model_without_tables(
        const idletoken_llm_model_size *model,
        int pin_on_coordinator_gpu,
        idletoken_llm_model_size *out) {
    if (!model || !out || !engram_table_layout_consistent(model)) return -1;
    *out = *model;
    const uint64_t bytes = model->engram_table_bytes_total;
    if (!bytes) return 0;
    out->total_bytes -= bytes;

    if (model->engram_table_bytes_complete ||
        model->engram_table_bytes_estimated) {
        for (uint32_t i = 0; i < model->n_layers; ++i)
            out->weight_bytes_per_layer[i] -=
                model->engram_table_bytes_per_layer[i];
    }

    out->engram_table_bytes_total = 0;
    memset(out->engram_table_bytes_per_layer, 0,
           sizeof out->engram_table_bytes_per_layer);
    out->engram_table_bytes_complete = 0;
    out->engram_table_bytes_estimated = 0;
    out->engram_table_payload_bytes_total = 0;
    memset(out->engram_table_payload_bytes_per_layer, 0,
           sizeof out->engram_table_payload_bytes_per_layer);
    out->engram_table_payload_bytes_complete = 0;
    if (pin_on_coordinator_gpu) {
        const uint64_t fixed = sat_add_u64(out->mmproj_bytes, bytes);
        if (fixed == UINT64_MAX) return -1;
        out->mmproj_bytes = fixed;
    }
    return 0;
}

static int plan_llamacpp_core(const idletoken_llm_model_size *model,
                              const idletoken_node_mem *nodes, int n,
                              int coordinator, uint32_t ctx_size,
                              int force_cluster, idletoken_llama_plan *out,
                              int suggest_ctx);
static int plan_llamacpp_inner(const idletoken_llm_model_size *model,
                               const idletoken_node_mem *nodes, int n,
                               int coordinator, uint32_t ctx_size,
                               int force_cluster, idletoken_llama_plan *out,
                               int suggest_ctx);

/* The largest SHORTER product context tier this roster admits, or 0.
 *
 * Worth the extra passes because the KV cache is the one term a user can move
 * without buying hardware, and it dominates at the top tier: DSv4-Flash IQ1_M
 * needs 13.99 GiB of KV at 1M and 3.51 GiB at 256K, i.e. the tier choice is
 * worth more than either card in a two-machine cluster. The refusals it
 * replaces recommended freeing VRAM, requantizing, or adding machines, none of
 * which is the cheapest move. Naming the tier is not shrinking the window:
 * hard constraint #7 stands, the request is still refused, and the user
 * decides. `suggest_ctx = 0` on the nested calls keeps recursion one deep. */
static uint32_t smaller_ctx_tier_that_fits(const idletoken_llm_model_size *model,
                                        const idletoken_node_mem *nodes, int n,
                                        int coordinator, uint32_t ctx_size,
                                        int force_cluster) {
    static const uint32_t tiers[] = { IDLETOKEN_CTX_TIER_1M,
                                      IDLETOKEN_CTX_TIER_256K,
                                      IDLETOKEN_CTX_TIER_128K };
    for (size_t i = 0; i < sizeof tiers / sizeof tiers[0]; i++) {
        if (tiers[i] >= ctx_size) continue;   /* only offer a CHEAPER window */
        idletoken_llama_plan probe;
        if (plan_llamacpp_inner(model, nodes, n, coordinator, tiers[i],
                                force_cluster, &probe, 0) == 0 &&
            probe.kind != IDLETOKEN_LLPLAN_REFUSE)
            return tiers[i];
    }
    return 0;
}

/* Append "and a shorter window would fit" when one would. Placed before the
 * generic remedies so the cheapest change is read first. */
static void append_ctx_hint(idletoken_llama_plan *out,
                            const idletoken_llm_model_size *model,
                            const idletoken_node_mem *nodes, int n,
                            int coordinator, uint32_t ctx_size,
                            int force_cluster, int suggest_ctx) {
    if (!suggest_ctx) return;
    const uint32_t fits = smaller_ctx_tier_that_fits(model, nodes, n, coordinator,
                                                  ctx_size, force_cluster);
    const size_t used = strlen(out->why);
    if (!fits || used + 1 >= sizeof out->why) return;
    snprintf(out->why + used, sizeof out->why - used,
             " A %u-token context does fit these machines.", fits);
}

/* For a fixed target, increasing cache slots only tightens each owner gate.
 * Binary search therefore finds the largest common active-route target with
 * logarithmically many DP solves. Owners that need no RAM experts need no pool;
 * each spilled owner still receives its own full remaining cache budget. */
static int try_cluster_moe_hybrid_any(const idletoken_llm_model_size *model,
                                      const idletoken_node_mem *nodes,
                                      int n, uint32_t ctx_size, uint8_t backend,
                                      idletoken_llama_plan *out,
                                      char *gap, size_t gap_cap) {
    const uint32_t target = idletoken_llama_moe_cache_target_experts(model);
    if (try_cluster_moe_hybrid(model, nodes, n, ctx_size, backend, out,
                               NULL, 0, target))
        return 1;
    uint32_t best_slots = 0;
    if (model->n_expert_used < target) {
        const idletoken_llama_plan seed = *out;
        idletoken_llama_plan candidate = seed;
        if (try_cluster_moe_hybrid(model, nodes, n, ctx_size, backend,
                &candidate, NULL, 0, model->n_expert_used)) {
            best_slots = model->n_expert_used;
            *out = candidate;
            uint32_t lo = best_slots + 1, hi = target - 1;
            while (lo <= hi) {
                const uint32_t mid = lo + (hi - lo) / 2;
                candidate = seed;
                if (try_cluster_moe_hybrid(model, nodes, n, ctx_size, backend,
                        &candidate, NULL, 0, mid)) {
                    best_slots = mid;
                    *out = candidate;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
        }
    }
    if (!best_slots && !try_cluster_moe_hybrid(model, nodes, n, ctx_size,
            backend, out, gap, gap_cap, 0)) return 0;
    const size_t used = strlen(out->why);
    if (used + 1 < sizeof out->why) {
        if (best_slots)
            snprintf(out->why + used, sizeof out->why - used,
                     " Relaxed expert cache: the expert-cache performance floor "
                     "of %u slots cannot fit; %u is the largest common target "
                     "across spilled owners. Each owner retains its full local "
                     "cache budget; no capacity is borrowed across machines.",
                     target, best_slots);
        else
            snprintf(out->why + used, sizeof out->why - used,
                     " Relaxed expert cache: the expert-cache performance floor "
                     "cannot fit, and no placement can retain a complete active "
                     "route on every spilled owner. The minimum-RAM "
                     "correctness-only placement is used.");
    }
    return 1;
}

int idletoken_plan_llamacpp(const idletoken_llm_model_size *model,
                            const idletoken_node_mem *nodes, int n,
                            int coordinator, uint32_t ctx_size,
                            int force_cluster,
                            idletoken_llama_plan *out) {
    return plan_llamacpp_inner(model, nodes, n, coordinator, ctx_size,
                               force_cluster, out, 1);
}

int idletoken_plan_llamacpp_requirement_envelope(
                            const idletoken_llm_model_size *model,
                            const idletoken_node_mem *nodes, int n,
                            int coordinator, uint32_t ctx_size,
                            int force_cluster,
                            uint64_t *gpu_need_out,
                            uint64_t *ram_need_out) {
    if (!gpu_need_out || !ram_need_out) return -1;
    idletoken_llama_requirement_envelope envelope;
    if (idletoken_plan_llamacpp_requirement_envelope_components(
            model, nodes, n, coordinator, ctx_size, force_cluster,
            &envelope) != 0)
        return -1;
    *gpu_need_out = envelope.gpu_need_bytes;
    *ram_need_out = envelope.ram_need_bytes;
    return 0;
}

int idletoken_plan_llamacpp_requirement_envelope_components(
                            const idletoken_llm_model_size *model,
                            const idletoken_node_mem *nodes, int n,
                            int coordinator, uint32_t ctx_size,
                            int force_cluster,
                            idletoken_llama_requirement_envelope *out) {
    static const uint32_t tiers[] = { IDLETOKEN_CTX_TIER_128K,
                                      IDLETOKEN_CTX_TIER_256K,
                                      IDLETOKEN_CTX_TIER_1M };
    if (!model || !nodes || !out) return -1;
    /* A measured single-window profile has no smaller tiers to include.
     * Never infer an 8K cost from one of the general product tiers. */
    const int measured_8k = ctx_size == 8192 && n == 1 && !force_cluster &&
        nodes[0].backend == IDLETOKEN_NODE_BACKEND_CUDA && model->local_compute_bytes_8k_cuda;
    if (!measured_8k && !idletoken_llama_is_ctx_tier(ctx_size)) return -1;

    idletoken_llama_requirement_envelope envelope = {
        .requirements_complete = 1,
    };
    int seen = 0;
    for (size_t i = 0; i < sizeof tiers / sizeof tiers[0]; ++i) {
        if (measured_8k ? i > 0 : tiers[i] > ctx_size) break;
        const uint32_t window = measured_8k ? ctx_size : tiers[i];
        idletoken_llama_plan probe;
        if (plan_llamacpp_inner(model, nodes, n, coordinator, window,
                                force_cluster, &probe, 0) != 0)
            return -1;
        if (!probe.requirements_complete)
            envelope.requirements_complete = 0;
        const uint64_t coordinator_host = sat_add_u64(
            probe.mtp_host_ram_bytes, probe.engram_host_ram_bytes);
        /* Every planner outcome, including a refused Hybrid-shaped
         * alternative, classifies its RAM need into these two pools.  Treat a
         * mismatch as an internal error instead of underflowing and publishing
         * an optimistic resource card. */
        if (coordinator_host > probe.ram_need_bytes) return -1;
        const uint64_t owner_expert =
            probe.ram_need_bytes - coordinator_host;
        if (probe.gpu_need_bytes > envelope.gpu_need_bytes)
            envelope.gpu_need_bytes = probe.gpu_need_bytes;
        if (probe.ram_need_bytes > envelope.ram_need_bytes)
            envelope.ram_need_bytes = probe.ram_need_bytes;
        if (owner_expert > envelope.owner_expert_ram_bytes)
            envelope.owner_expert_ram_bytes = owner_expert;
        if (coordinator_host > envelope.coordinator_host_ram_bytes)
            envelope.coordinator_host_ram_bytes = coordinator_host;
        seen = 1;
    }
    if (!seen) return -1;
    *out = envelope;
    return 0;
}

static int plan_llamacpp_core(const idletoken_llm_model_size *model,
                              const idletoken_node_mem *nodes, int n,
                              int coordinator, uint32_t ctx_size,
                              int force_cluster, idletoken_llama_plan *out,
                              int suggest_ctx) {
    if (!model || !nodes || !out || n <= 0 || n > IDLETOKEN_LLPLAN_MAX_NODES ||
        coordinator < 0 || coordinator >= n || model->total_bytes == 0)
        return -1;
    memset(out, 0, sizeof(*out));
    out->single_node = -1;
    out->layer0_node = -1;
    /* A normal plan/refusal carries measured numeric requirements.  The two
     * pre-admission measurement failures below clear this explicitly so a
     * zero-initialized gpu_need_bytes can never be rendered as a zero-byte
     * hardware shortfall. */
    out->requirements_complete = 1;
    /* Travels with every outcome, refusals included: what the caller may do
     * with this answer depends on whether the expert layout was read from the
     * file or spread from the manifest. */
    out->estimated = model->expert_bytes_estimated ? 1 : 0;

    /* No measurement, no admission (2026-09-01). A zero workspace is the ONE
     * value that must never be taken at face value: charging 0 means the
     * budget silently omits a term that measured 9764 MiB on a 15.7 GiB model
     * at 256K, so the plan would say "fits", the user would wait through a
     * full load, and the engine would OOM. Refusing is the honest answer and
     * the fix is mechanical — run the dry-run and record it.
     *
     * Deliberately BEFORE the invariant checks below: "we never measured this"
     * is a fact about the build, not about the user's machines, and a machine
     * report cannot make it true or false. */
    const uint8_t backend = idletoken_llama_roster_backend(nodes, n);
    if (idletoken_llama_mtp_bytes(model, ctx_size, backend) == UINT64_MAX) {
        out->kind = IDLETOKEN_LLPLAN_REFUSE;
        out->requirements_complete = 0;
        snprintf(out->why, sizeof(out->why),
                 "[RESOURCE_INSUFFICIENT] MTP is enabled for this GGUF, but its "
                 "draft cache geometry or measured GPU workspace for a %u-token "
                 "context is unavailable. Record its pinned-engine MTP memory "
                 "measurement before serving; this build will not guess or "
                 "silently disable MTP.", ctx_size);
        return 0;
    }
    if (idletoken_llama_compute_bytes(model, ctx_size, backend) == 0) {
        out->kind = IDLETOKEN_LLPLAN_REFUSE;
        out->requirements_complete = 0;
        snprintf(out->why, sizeof(out->why),
                 "[RESOURCE_INSUFFICIENT] this model has no measured GPU "
                 "workspace for a %u-token context, so its memory requirement "
                 "is unknown. Measure it against the pinned engine "
                 "(scripts/measure_model_memory.sh <gguf> %u) and record the "
                 "result in the model manifest; this build will not guess.",
                 ctx_size, ctx_size);
        return 0;
    }

    const uint64_t host_bytes = idletoken_llama_mtp_host_bytes(model, ctx_size, backend);
    const uint64_t host_gpu = nodes[coordinator].unified ? host_bytes : 0;
    const uint64_t host_ram = nodes[coordinator].unified ? 0 : host_bytes;
    const uint64_t need1 = llplan_needed(model, ctx_size, 1, backend,
                                         nodes[coordinator].unified);
    out->gpu_need_bytes = need1;
    out->mtp_host_ram_bytes = host_ram;
    out->ram_need_bytes = host_ram;
    idletoken_node_mem coord_expert_mem = nodes[coordinator];
    if (host_ram) {
        if (coord_expert_mem.ram_usable < host_ram) {
            if (force_cluster && n > 1)
                out->gpu_need_bytes = llplan_needed(model, ctx_size, n, backend,
                                                      nodes[coordinator].unified);
            out->kind = IDLETOKEN_LLPLAN_REFUSE;
            snprintf(out->why, sizeof(out->why),
                     "[RESOURCE_INSUFFICIENT] MTP needs %.2f GiB of coordinator "
                     "host workspace at ctx %u, but this machine has %.2f GiB "
                     "of usable system RAM. Free RAM on the coordinator.",
                     (double)host_ram / (double)GiB, ctx_size,
                     (double)coord_expert_mem.ram_usable / (double)GiB);
            return 0;
        }
        coord_expert_mem.ram_usable -= host_ram;
        if (coord_expert_mem.ram_pinnable > coord_expert_mem.ram_usable)
            coord_expert_mem.ram_pinnable = coord_expert_mem.ram_usable;
    }
    const uint64_t coord_usable = idletoken_llama_node_usable(&nodes[coordinator]);

    /* ---- hard invariant #1 first: layer 0 + the embedding lookup stay with
     * the coordinator. That rules out BOTH "cluster around a memoryless
     * coordinator" and "run single on a strong worker instead" — either way
     * the raw prompt would leave the machine that decrypted it, and a remote
     * layer 0 lets any worker recover it from the public GGUF. */
    if (coord_usable == 0) {
        out->kind = IDLETOKEN_LLPLAN_REFUSE;
        snprintf(out->why, sizeof(out->why),
                 "refuse: the coordinator machine has no usable compute memory, "
                 "but layer 0 and the embedding table must stay on the "
                 "coordinator (privacy invariant — a remote layer 0 lets any "
                 "worker recover the prompt from the public GGUF). Run the "
                 "coordinator on a machine with a supported GPU, or free "
                 "memory on this one.");
        return 0;
    }

    /* ---- default: fits the coordinator alone → select SINGLE.
     * "The best single node" is the coordinator by construction: a lone
     * worker could hold the bytes, but layer 0 may not move there (above),
     * so the only machine that can legally run single IS the coordinator.
     * This is a default, not a veto: an explicit multi-machine choice wins. */
    if (coord_usable >= need1 && !(force_cluster && n > 1)) {
        out->kind = IDLETOKEN_LLPLAN_SINGLE;
        out->mode = IDLETOKEN_MODE_GPU_ONLY;
        out->single_node = coordinator;
        out->layer0_node = coordinator;
        /* Keep SINGLE diagnostics as complete as the CLUSTER and MoE-Hybrid
         * paths below. This is also the plan consumed by the Engram wrapper:
         * the wrapper can add the extracted table bytes only if the base
         * model's resident need and working set were recorded first. */
        out->hard_need_bytes = idletoken_llama_hard_need(
            model, ctx_size, 1, backend);
        out->working_set_bytes = idletoken_llama_working_set(model);
        out->working_set_fits = 1;
        snprintf(out->why, sizeof(out->why),
                 "SINGLE: %.2f GiB needed (weights %.2f + KV@%u + overhead) fits "
                 "the coordinator's %.2f GiB usable — clustering would only add "
                 "round-trip cost",
                 (double)need1 / (double)GiB,
                 (double)model->total_bytes / (double)GiB, ctx_size,
                 (double)coord_usable / (double)GiB);
        return 0;
    }

    /* Single-machine MoE Hybrid: keep complete layers, attention, KV and graph
     * on the GPU; move only the routed-expert tensors of the smallest leading
     * block prefix that retains the selected cache target. This is what the pinned
     * engine's `--n-cpu-moe N` means. Dense models never get a generic layer
     * spill, which is the slow Qwen3.8-27B failure mode that retired the old
     * product-wide Hybrid switch.
     *
     * Unified-memory machines have no second capacity pool to unlock: CPU and
     * GPU allocations spend the same physical budget, so offloading experts
     * there can only change execution placement, not make a model fit. */
    if (n == 1) {
        if (model->n_expert > 0 && !nodes[coordinator].unified) {
            if (!expert_buckets_consistent(model)) {
                out->kind = IDLETOKEN_LLPLAN_REFUSE;
                snprintf(out->why, sizeof(out->why),
                         "[RESOURCE_INSUFFICIENT] this MoE model is %.2f GiB "
                         "short in GPU memory, but the selected GGUF's exact "
                         "expert tensor layout is unavailable or does not add "
                         "up. Hybrid will not "
                         "guess from expert counts; verify the complete GGUF "
                         "download and start again.",
                         (double)(need1 - coord_usable) / (double)GiB);
                return 0;
            }
            uint64_t prefix = 0;
            uint32_t selected = 0;
            uint64_t selected_gpu = 0, selected_ram = 0;
            const uint32_t cache_target = idletoken_llama_moe_cache_target_experts(model);
            uint32_t selected_slots = 0;
            /* First placement whose GPU half fits but whose RAM half does not.
             * This is a real refusal candidate, not "no GPU placement exists".
             * The old loop broke at exactly this point without recording it,
             * leaving `selected == 0`; the branch below then claimed that even
             * moving every expert could not fit in GPU memory. On the reported
             * Windows case the GPU half already fit and RAM was the only short
             * pool, so both the message and the card numbers were wrong. */
            uint32_t ram_short_layers = 0;
            uint64_t ram_short_gpu = 0, ram_short_ram = 0;
            /* A single owner has only one prefix dimension: compute its
             * achievable integer cache capacity directly in one linear scan.
             * The first strict target still wins unchanged. Otherwise retain
             * the largest capacity covering an active route, with the first
             * prefix breaking ties. Only if no such cache exists does the
             * first correctness-only prefix survive. */
            moe_cache_geometry cache = {0};
            for (uint32_t i = 0; i < model->n_layers; i++) {
                prefix = sat_add_u64(prefix, model->expert_bytes_per_layer[i]);
                if (moe_cache_add_layer(model, i, &cache) != 0) break;
                const uint64_t staging = cache.weights
                    ? sat_add_u64(cache.max_tensor, 512) : 0;
                const uint64_t rest = prefix < need1 ? need1 - prefix : 0;
                const uint64_t gpu = sat_add_u64(rest, staging);
                if (gpu > coord_usable) continue;
                if (!ram_expert_fits(prefix, &coord_expert_mem)) {
                    ram_short_layers = i + 1;
                    ram_short_gpu = gpu;
                    ram_short_ram = prefix;
                    break; /* Deeper prefixes cannot fit the owner RAM gate. */
                }
                const uint64_t available = coord_usable - gpu;
                const uint64_t fixed = moe_cache_fixed(&cache);
                const uint64_t capacity = cache.slot_bytes && available > fixed
                    ? (available - fixed) / cache.slot_bytes : 0;
                const uint32_t slots = capacity < model->n_expert_used ? 0
                    : capacity < cache_target ? (uint32_t)capacity : cache_target;
                if (!selected || slots > selected_slots) {
                    selected = i + 1;
                    selected_gpu = gpu;
                    selected_ram = prefix;
                    selected_slots = slots;
                }
                if (selected_slots == cache_target) break;
            }
            if (selected > 0) {
                out->kind = IDLETOKEN_LLPLAN_SINGLE;
                out->mode = IDLETOKEN_MODE_HYBRID;
                out->single_node = coordinator;
                out->layer0_node = coordinator;
                out->n_cpu_moe = selected;
                out->cpu_moe_bytes = selected_ram;
                out->ram_need_bytes = sat_add_u64(out->cpu_moe_bytes, host_ram);
                out->gpu_need_bytes = selected_gpu;
                /* The whole leftover; see the cluster path for why the floor is
                 * not added on top of it any more. */
                out->moe_pool_bytes = coord_usable - selected_gpu;
                out->hard_need_bytes = idletoken_llama_hard_need(
                    model, ctx_size, 1, backend);
                out->working_set_bytes = idletoken_llama_working_set(model);
                out->working_set_fits = 1;
                char cache_note[384] = "";
                if (selected_slots < cache_target) {
                    if (selected_slots)
                        snprintf(cache_note, sizeof cache_note,
                                 " Relaxed expert cache: the expert-cache performance floor "
                                 "of %u slots cannot fit; %u is the largest achievable "
                                 "target within this machine's VRAM and RAM limits. "
                                 "The smallest prefix retaining that target is selected.",
                                 cache_target, selected_slots);
                    else
                        snprintf(cache_note, sizeof cache_note,
                                 " Relaxed expert cache: the expert-cache performance floor "
                                 "cannot fit, and no prefix can retain a complete active "
                                 "route. The minimum correctness-only prefix is selected.");
                }
                snprintf(out->why, sizeof(out->why),
                         "SINGLE HYBRID (MoE only): GPU needs %.2f GiB and has "
                         "%.2f GiB; the first %u block(s) contribute %.2f GiB "
                         "of expert tensors to usable RAM (%.2f GiB). Every "
                         "complete layer and the KV cache stay GPU-offloaded; "
                         "GPU need includes the expert staging buffer.%s",
                         (double)out->gpu_need_bytes / (double)GiB,
                         (double)coord_usable / (double)GiB, selected,
                         (double)selected_ram / (double)GiB,
                         (double)coord_expert_mem.ram_usable / (double)GiB,
                         cache_note);
                return 0;
            }
            if (ram_short_layers > 0) {
                out->kind = IDLETOKEN_LLPLAN_REFUSE;
                /* RAM is the pool that ran out: the GPU half of this placement
                 * does fit. Reporting both is what lets the card say which one
                 * is short instead of showing a single impossible number. */
                out->n_cpu_moe = ram_short_layers;
                out->cpu_moe_bytes = ram_short_ram;
                out->gpu_need_bytes = ram_short_gpu;
                out->ram_need_bytes = sat_add_u64(ram_short_ram, host_ram);
                if (coord_expert_mem.ram_pinnable > 0)
                    snprintf(out->why, sizeof(out->why),
                             "[RESOURCE_INSUFFICIENT] MoE Hybrid can close the GPU "
                             "shortfall by placing %.2f GiB of expert tensors in "
                             "RAM, but only %.2f GiB of usable RAM is available "
                             "and only %.2f GiB of it can be page-locked for the "
                             "GPU. Free system memory or choose a smaller "
                             "quantization.",
                             (double)ram_short_ram / (double)GiB,
                             (double)coord_expert_mem.ram_usable / (double)GiB,
                             (double)coord_expert_mem.ram_pinnable / (double)GiB);
                else
                    snprintf(out->why, sizeof(out->why),
                             "[RESOURCE_INSUFFICIENT] MoE Hybrid can close the GPU "
                             "shortfall by placing %.2f GiB of expert tensors in "
                             "RAM, but only %.2f GiB of usable RAM is available. "
                             "Free system memory or choose a smaller quantization.",
                             (double)ram_short_ram / (double)GiB,
                             (double)coord_expert_mem.ram_usable / (double)GiB);
                append_ctx_hint(out, model, nodes, n, coordinator, ctx_size,
                                force_cluster, suggest_ctx);
                return 0;
            }
            out->kind = IDLETOKEN_LLPLAN_REFUSE;
            /* The other way round: RAM would take every expert and the GPU is
             * still over. Compute the full-spill point independently: an
             * earlier RAM-short break must never truncate this diagnostic. */
            moe_cache_geometry full_cache = {0};
            uint64_t full_ram = 0;
            for (uint32_t i = 0; i < model->n_layers; ++i) {
                full_ram = sat_add_u64(full_ram,
                                       model->expert_bytes_per_layer[i]);
                if (moe_cache_add_layer(model, i, &full_cache) != 0) {
                    full_ram = UINT64_MAX;
                    break;
                }
            }
            const uint64_t full_staging = full_cache.weights
                ? sat_add_u64(full_cache.max_tensor, 512) : 0;
            out->gpu_need_bytes = sat_add_u64(
                full_ram < need1 ? need1 - full_ram : 0, full_staging);
            out->ram_need_bytes = sat_add_u64(full_ram, host_ram);
            snprintf(out->why, sizeof(out->why),
                     "[RESOURCE_INSUFFICIENT] even moving all %.2f GiB of this "
                     "MoE model's expert tensors to RAM leaves more than the "
                     "available %.2f GiB of GPU memory in use (the KV cache for "
                     "ctx %u is %.2f GiB of it, and RAM can hold experts only). "
                     "Choose a smaller quantization or add cluster nodes.",
                     (double)model->expert_bytes_total / (double)GiB,
                     (double)coord_usable / (double)GiB, ctx_size,
                     (double)idletoken_llama_kv_bytes(model, ctx_size) / (double)GiB);
            append_ctx_hint(out, model, nodes, n, coordinator, ctx_size,
                            force_cluster, suggest_ctx);
            return 0;
        }
        out->kind = IDLETOKEN_LLPLAN_REFUSE;
        snprintf(out->why, sizeof(out->why),
                 "[RESOURCE_INSUFFICIENT] this model needs %.2f GiB of GPU "
                 "memory at ctx %u (weights + KV + engine overhead), but this "
                 "machine has %.2f GiB available — %.2f GiB short. Free GPU "
                 "memory, choose a smaller quantization, or add cluster nodes.",
                 (double)need1 / (double)GiB, ctx_size,
                 (double)coord_usable / (double)GiB,
                 (double)(need1 - coord_usable) / (double)GiB);
        append_ctx_hint(out, model, nodes, n, coordinator, ctx_size,
                        force_cluster, suggest_ctx);
        return 0;
    }

    uint64_t total_usable = 0;
    for (int i = 0; i < n; i++) total_usable += idletoken_llama_node_usable(&nodes[i]);
    const uint64_t need_n = llplan_needed(model, ctx_size, n, backend,
                                          nodes[coordinator].unified);
    const uint64_t hard = idletoken_llama_hard_need(model, ctx_size, n, backend) - host_ram;
    const uint64_t wset = idletoken_llama_working_set(model);
    out->hard_need_bytes   = hard;
    out->working_set_bytes = wset;
    out->working_set_fits  = (total_usable >= need_n);
    /* From here the question is about this roster, not one machine: every
     * refusal below quotes need_n, and so must the figure the card draws. A
     * Hybrid attempt that follows replaces it with its own two halves. */
    out->gpu_need_bytes = need_n;

    /* Participation order is shared by both GPU-only and Hybrid plans. */
    out->n_nodes = n;
    out->order[0] = coordinator;
    int k = 1;
    for (int i = 0; i < n; i++) if (i != coordinator) out->order[k++] = i;
    for (int i = 1; i < n - 1; i++)
        for (int j = i + 1; j < n; j++)
            if (idletoken_llama_kv_pool(&nodes[out->order[j]]) >
                idletoken_llama_kv_pool(&nodes[out->order[i]])) {
                int t = out->order[i]; out->order[i] = out->order[j]; out->order[j] = t;
            }
    out->layer0_node = coordinator;

    if (total_usable < need_n) {
        char gap[512] = "";
        if (try_cluster_moe_hybrid_any(model, nodes, n, ctx_size, backend, out,
                                       gap, sizeof gap)) {
            return 0;
        }
        out->kind = IDLETOKEN_LLPLAN_REFUSE;
        snprintf(out->why, sizeof(out->why),
                 "[RESOURCE_INSUFFICIENT] this model needs %.2f GiB of GPU "
                 "memory at ctx %u (weights + KV + per-node engine overhead), "
                 "but the %d machine(s) have %.2f GiB of usable video memory — "
                 "%.2f GiB short.%s%s Free GPU memory, choose a smaller "
                 "quantization, or add cluster nodes.",
                 (double)need_n / (double)GiB, ctx_size,
                 n, (double)total_usable / (double)GiB,
                 (double)(need_n - total_usable) / (double)GiB,
                 gap[0] ? " " : "", gap);
        append_ctx_hint(out, model, nodes, n, coordinator, ctx_size,
                        force_cluster, suggest_ctx);
        return 0;
    }

    /* Participation order: coordinator first (see the header for why that IS
     * the layer-0 pin), then the rest strongest-first — "strongest" measured in
     * the pool the node can be handed layers in (below), not in what the
     * machine owns. */
    out->kind = IDLETOKEN_LLPLAN_CLUSTER;
    out->mode = IDLETOKEN_MODE_GPU_ONLY;

    /* ---- the split is proportional to the pool a node can be HANDED LAYERS
     * IN, which is not what the machine owns (2026-08-20, T16) ---------------
     *
     * In cluster mode every layer is a real allocation on a compute device:
     * the coordinator's llama-server runs `-ngl 99`, and a worker's
     * rpc-server is started `-d CUDA0`. A discrete worker's system RAM
     * therefore cannot hold a single layer — and unlike the single-node path
     * there is no mmap to fall back on, because the far side receives its
     * slice over the wire into a device buffer rather than mapping the file.
     *
     * That is exactly the question idletoken_llama_kv_pool() answers — "what
     * can the engine backend on this node allocate" — so this reuses it
     * instead of adding a second function that could drift from it. The KV was
     * merely the first caller to discover the distinction (2026-08-18, the
     * WDDM freeze on a Windows desktop); the weight slice is the second.
     *
     * Measured (results/t14-engine-bump-phaseb-20260820.md): DSv4-Flash,
     * 80.76 GiB, across a unified-memory node (107.61 GiB) and a discrete-GPU
     * node (13.2 GiB VRAM + 37.3 GiB RAM). Budgeted against the machine, the
     * joiner's share came
     * out 50.48/158.09 = 0.3193 = 25.8 GiB onto a 13.2 GiB card; the driver
     * paged VRAM out to system memory and the rpc-server died mid-decode. The
     * same split was produced for a 0.5 GiB model and an 80.76 GiB one, which
     * is the tell: it never looked at the bytes it was handing out. */
    const uint64_t kv_total = idletoken_llama_kv_bytes(model, ctx_size);
    /* What gets split: weights and KV divide with the layers. The graph
     * workspace does NOT — measured 2026-09-13, every device reserves its own
     * (see llplan_needed) — so it joins the CUDA context in the per-node cost
     * a machine pays before it can host a single layer. Leaving it in the
     * divisible slice while llplan_needed() charged it per node would have let
     * the cap admit a layer share the node cannot hold. */
    const uint64_t mtp_weights = model->mtp_enabled ? model->mtp_weight_bytes : 0;
    const uint64_t mtp_compute = idletoken_llama_mtp_compute_bytes(model, ctx_size, backend);
    const uint64_t mtp_local_bytes = sat_add_u64(mtp_weights,
        idletoken_llama_mtp_bytes(model, ctx_size, backend) - mtp_compute);
    const uint64_t slice_all = sat_add_u64(model->total_bytes - mtp_weights, kv_total);
    const uint64_t per_node_oh = sat_add_u64(
        idletoken_llama_node_overhead(model->total_bytes),
        sat_add_u64(idletoken_llama_compute_bytes(model, ctx_size, backend), mtp_compute));

    /* cap[i] = the largest layer fraction node i can actually hold.
     *
     * Discrete: (VRAM − per-node engine overhead) / (weights + KV). Unified:
     * 1.0, i.e. "the whole model, as far as THIS check is concerned" — whether
     * an over-subscribed unified pool is feasible is the 2026-08-16 page-cache
     * question, already decided by the hard-need and over-subscription checks
     * above, and this change deliberately does not re-open it. */
    double   cap[IDLETOKEN_LLPLAN_MAX_NODES];
    uint64_t pool_of[IDLETOKEN_LLPLAN_MAX_NODES];
    uint64_t fixed_of[IDLETOKEN_LLPLAN_MAX_NODES];
    double   cap_total = 0.0;
    int      tightest = 0;
    for (int i = 0; i < n; i++) {
        const idletoken_node_mem *nd = &nodes[out->order[i]];
        pool_of[i] = idletoken_llama_kv_pool(nd);
        /* The vision tower is an indivisible coordinator-local allocation.
         * It was added to gpu_need_bytes_per_node[0] after water-filling but
         * not subtracted here before the cap was derived. Near a boundary that
         * produced a nominally successful plan whose coordinator exceeded its
         * own card by exactly the tower (hundreds of MiB). */
        fixed_of[i] = sat_add_u64(per_node_oh,
                                  i == 0 ? model->mmproj_bytes : 0);
        if (i == 0) fixed_of[i] = sat_add_u64(fixed_of[i], host_gpu);
        if (i == 0) fixed_of[i] = sat_add_u64(fixed_of[i], mtp_local_bytes);
        const uint64_t room = pool_of[i] > fixed_of[i]
                                  ? pool_of[i] - fixed_of[i] : 0;
        cap[i] = slice_all ? (double)room / (double)slice_all : 1.0;
        if (cap[i] > 1.0) cap[i] = 1.0;
        cap_total += cap[i];
        if (cap[i] < cap[tightest]) tightest = i;
    }

    const double min_frac = model->n_layers > 0
                                ? 1.0 / (double)model->n_layers : 0.0;

    /* Layer 0 may not leave the coordinator (hard invariant #1), so a
     * coordinator that cannot hold one layer's worth in its own pool is a
     * refusal, not a re-plan. */
    if (cap[0] < min_frac) {
        char gap[512] = "";
        if (try_cluster_moe_hybrid_any(model, nodes, n, ctx_size, backend, out,
                                       gap, sizeof gap)) {
            return 0;
        }
        out->kind = IDLETOKEN_LLPLAN_REFUSE;
        snprintf(out->why, sizeof(out->why),
                 "[RESOURCE_INSUFFICIENT] the coordinator can only hold %.2f GiB in the memory "
                 "its GPU can address (%.2f GiB of video memory, minus %.2f GiB "
                 "of engine overhead), which is less than the %.2f GiB one layer "
                 "of this model needs at ctx %u — and layer 0 must stay on the "
                 "coordinator (privacy invariant).%s%s Free video memory on this "
                 "machine, choose a smaller quantization, or add cluster nodes.",
                 cap[0] * (double)slice_all / (double)GiB,
                 (double)pool_of[0] / (double)GiB,
                 (double)fixed_of[0] / (double)GiB,
                 min_frac * (double)slice_all / (double)GiB, ctx_size,
                 gap[0] ? " " : "", gap);
        append_ctx_hint(out, model, nodes, n, coordinator, ctx_size,
                        force_cluster, suggest_ctx);
        return 0;
    }

    /* Even handing every machine everything its engine can address, does the
     * model fit? Names the machine that runs out and WHICH memory it ran out
     * of — the useful sentence is "this node's card is too small", not "the
     * cluster is short". */
    if (cap_total < 1.0) {
        char gap[512] = "";
        if (try_cluster_moe_hybrid_any(model, nodes, n, ctx_size, backend, out,
                                       gap, sizeof gap)) {
            return 0;
        }
        out->kind = IDLETOKEN_LLPLAN_REFUSE;
        snprintf(out->why, sizeof(out->why),
                 "[RESOURCE_INSUFFICIENT] %.2f GiB of weights + KV at ctx %u must be split "
                 "across %d machines, but a machine can only be handed layers "
                 "in memory its GPU can address. Node %d has %.2f GiB of video "
                 "memory, and cluster-wide only "
                 "%.2f GiB is reachable — %.2f GiB short.%s%s Add a machine with "
                 "more video memory or choose a smaller quantization.",
                 (double)slice_all / (double)GiB, ctx_size, n,
                 out->order[tightest], (double)pool_of[tightest] / (double)GiB,
                 cap_total * (double)slice_all / (double)GiB,
                 (1.0 - cap_total) * (double)slice_all / (double)GiB,
                 gap[0] ? " " : "", gap);
        append_ctx_hint(out, model, nodes, n, coordinator, ctx_size,
                        force_cluster, suggest_ctx);
        return 0;
    }

    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        out->tensor_split[i] = (double)pool_of[i];
        sum += out->tensor_split[i];
    }
    if (sum <= 0.0) {   /* cap_total >= 1.0 rules this out; belt and braces */
        out->kind = IDLETOKEN_LLPLAN_REFUSE;
        snprintf(out->why, sizeof(out->why),
                 "[RESOURCE_INSUFFICIENT] no machine in this cluster reports GPU memory its engine "
                 "can allocate in. Check that each machine has a supported GPU "
                 "with free video memory.");
        return 0;
    }
    for (int i = 0; i < n; i++) out->tensor_split[i] /= sum;

    /* The coordinator's slice must cover layer 0 in practice, not just in
     * intent: bump it to at least one layer's share and renormalize. */
    if (min_frac > 0.0 && out->tensor_split[0] < min_frac) {
        const double deficit = min_frac - out->tensor_split[0];
        const double others = 1.0 - out->tensor_split[0];
        for (int i = 1; i < n; i++)
            out->tensor_split[i] -= deficit * (out->tensor_split[i] / others);
        out->tensor_split[0] = min_frac;
    }

    /* Water-filling: whatever a node cannot hold goes back to the nodes that
     * can, proportionally to the room they have left. Each round pins at least
     * one node at its cap and a pinned node never moves again, so n rounds is
     * enough; the loop bound is there so a rounding pathology cannot spin.
     * cap[0] >= min_frac (checked above) is what keeps the layer-0 floor
     * intact through this. */
    for (int round = 0; round < n; round++) {
        double excess = 0.0, room = 0.0;
        for (int i = 0; i < n; i++)
            if (out->tensor_split[i] > cap[i]) {
                excess += out->tensor_split[i] - cap[i];
                out->tensor_split[i] = cap[i];
            }
        if (excess <= 1e-12) break;
        for (int i = 0; i < n; i++) {
            const double r = cap[i] - out->tensor_split[i];
            if (r > 0.0) room += r;
        }
        if (room <= 1e-12) break;
        for (int i = 0; i < n; i++) {
            const double r = cap[i] - out->tensor_split[i];
            if (r > 0.0) out->tensor_split[i] += excess * (r / room);
        }
    }

    /* Fail closed if the layers did not all find a home. This is not a
     * formality: llama.cpp NORMALIZES --tensor-split itself, so a vector
     * summing to 0.9 does not under-load the cluster — it is rescaled, and the
     * node we just clamped is handed its old over-sized share again. A plan
     * that cannot be expressed as a ratio must not be shipped as one. */
    double placed = 0.0;
    for (int i = 0; i < n; i++) placed += out->tensor_split[i];
    if (placed < 0.999) {
        char gap[512] = "";
        if (try_cluster_moe_hybrid_any(model, nodes, n, ctx_size, backend, out,
                                       gap, sizeof gap)) {
            return 0;
        }
        out->kind = IDLETOKEN_LLPLAN_REFUSE;
        snprintf(out->why, sizeof(out->why),
                 "[RESOURCE_INSUFFICIENT] only %.1f%% of this model's layers could be placed in "
                 "memory the machines' GPUs can address (node %d holds at most "
                 "%.2f GiB of the %.2f GiB total at ctx %u).%s%s Add a machine with "
                 "more video memory or choose a smaller quantization.",
                 placed * 100.0, out->order[tightest],
                 cap[tightest] * (double)slice_all / (double)GiB,
                 (double)slice_all / (double)GiB, ctx_size,
                 gap[0] ? " " : "", gap);
        append_ctx_hint(out, model, nodes, n, coordinator, ctx_size,
                        force_cluster, suggest_ctx);
        return 0;
    }

    /* What each machine is actually being asked to hold. The Hybrid search
     * fills this per owner; the GPU-only split expressed it only as a ratio,
     * which left the resource card with nothing to show per machine and no way
     * to say WHICH machine is short. Same terms as the cap above: its share of
     * the divisible weights+KV, plus the workspace and engine context it pays
     * on its own. */
    uint64_t assigned_slice = 0;
    uint64_t slice_per_node[IDLETOKEN_LLPLAN_MAX_NODES] = {0};
    for (int i = 0; i < n; i++) {
        uint64_t share = (uint64_t)(out->tensor_split[i] * (double)slice_all);
        if (share > slice_all - assigned_slice)
            share = slice_all - assigned_slice;
        assigned_slice += share;
        slice_per_node[i] = share;
    }
    /* Floating shares lose a handful of bytes when converted to integers.
     * Put that remainder on whichever owner has the most real headroom, never
     * blindly on the final owner (which may sit exactly at its cap). */
    uint64_t remainder = slice_all - assigned_slice;
    while (remainder > 0) {
        int best = -1;
        uint64_t best_room = 0;
        for (int i = 0; i < n; ++i) {
            const uint64_t used = sat_add_u64(fixed_of[i], slice_per_node[i]);
            const uint64_t room = pool_of[i] > used ? pool_of[i] - used : 0;
            if (room > best_room) { best = i; best_room = room; }
        }
        if (best < 0 || best_room == 0) break;
        const uint64_t give = remainder < best_room ? remainder : best_room;
        slice_per_node[best] += give;
        remainder -= give;
    }
    if (remainder > 0) {
        /* Preserve the exact aggregate so the owner check below fails on a
         * concrete byte count rather than hiding unplaced bytes in rounding. */
        slice_per_node[tightest] =
            sat_add_u64(slice_per_node[tightest], remainder);
        remainder = 0;
    }
    for (int i = 0; i < n; ++i) {
        out->gpu_need_bytes_per_node[i] =
            sat_add_u64(fixed_of[i], slice_per_node[i]);
    }

    /* A successful plan must fit every physical owner, not merely the sum.
     * This check is intentionally after all indivisible coordinator costs and
     * integer rounding have landed. */
    for (int i = 0; i < n; ++i) {
        if (out->gpu_need_bytes_per_node[i] <= pool_of[i]) continue;
        char gap[512] = "";
        if (try_cluster_moe_hybrid_any(model, nodes, n, ctx_size, backend, out,
                                       gap, sizeof gap))
            return 0;
        out->kind = IDLETOKEN_LLPLAN_REFUSE;
        snprintf(out->why, sizeof out->why,
                 "[RESOURCE_INSUFFICIENT] node %d would need %.2f GiB in GPU "
                 "memory after indivisible coordinator resources and split "
                 "rounding, but it has %.2f GiB.%s%s Choose a smaller "
                 "quantization or add a machine with more video memory.",
                 out->order[i],
                 (double)out->gpu_need_bytes_per_node[i] / (double)GiB,
                 (double)pool_of[i] / (double)GiB,
                 gap[0] ? " " : "", gap);
        append_ctx_hint(out, model, nodes, n, coordinator, ctx_size,
                        force_cluster, suggest_ctx);
        return 0;
    }

    if (coord_usable >= need1) {
        /* The user explicitly selected a cluster even though the model fits
         * the coordinator. Say that without pretending capacity required it. */
        snprintf(out->why, sizeof(out->why),
                 "CLUSTER (selected): %.2f GiB needed FITS the coordinator's "
                 "%.2f GiB usable — using the user's multi-machine choice; "
                 "splitting across %d nodes (%.2f GiB total), layer 0 pinned "
                 "to the coordinator (node %d).",
                 (double)need1 / (double)GiB, (double)coord_usable / (double)GiB,
                 n, (double)total_usable / (double)GiB, coordinator);
    } else {
        snprintf(out->why, sizeof(out->why),
                 "CLUSTER: %.2f GiB needed exceeds the coordinator's %.2f GiB "
                 "usable; splitting across %d nodes (%.2f GiB total), layer 0 "
                 "pinned to the coordinator (node %d).",
                 (double)need1 / (double)GiB, (double)coord_usable / (double)GiB,
                 n, (double)total_usable / (double)GiB, coordinator);
    }
    return 0;
}

/* DeepSeek V4.1 Engram is an automatic extension of the existing HYBRID
 * planner, not a user-visible mode. First preserve the normal preference:
 * pin the sparse tables to the coordinator GPU and let the ordinary planner
 * try GPU_ONLY (or its existing owner-local expert Hybrid). Only when that
 * placement refuses may a discrete coordinator move the complete tables into
 * its own RAM and retry. Unified memory has one physical pool, so a host retry
 * cannot unlock capacity there and is deliberately skipped. */
static int plan_llamacpp_inner(const idletoken_llm_model_size *model,
                               const idletoken_node_mem *nodes, int n,
                               int coordinator, uint32_t ctx_size,
                               int force_cluster, idletoken_llama_plan *out,
                               int suggest_ctx) {
    if (!model || !nodes || !out || n <= 0 ||
        coordinator < 0 || coordinator >= n)
        return -1;
    const uint64_t table_bytes = model->engram_table_bytes_total;
    if (!table_bytes)
        return plan_llamacpp_core(model, nodes, n, coordinator, ctx_size,
                                  force_cluster, out, suggest_ctx);

    if (!engram_table_layout_consistent(model)) {
        memset(out, 0, sizeof(*out));
        out->kind = IDLETOKEN_LLPLAN_REFUSE;
        out->requirements_complete = 0;
        out->single_node = -1;
        out->layer0_node = -1;
        snprintf(out->why, sizeof out->why,
                 "[RESOURCE_INSUFFICIENT] this GGUF declares sparse Engram "
                 "lookup tables, but their exact padded tensor layout is "
                 "missing or inconsistent. Automatic Hybrid will not guess "
                 "their coordinator-local GPU/RAM placement.");
        return 0;
    }

    idletoken_llm_model_size gpu_model;
    if (engram_model_without_tables(model, 1, &gpu_model) != 0) return -1;
    int rc = plan_llamacpp_core(&gpu_model, nodes, n, coordinator, ctx_size,
                                force_cluster, out, suggest_ctx);
    if (rc != 0) return rc;
    out->estimated |= model->engram_table_bytes_estimated ? 1 : 0;
    out->engram_table_bytes = table_bytes;
    out->engram_table_local = 1;
    out->engram_table_host = 0;
    out->working_set_bytes = sat_add_u64(out->working_set_bytes, table_bytes);
    if (out->kind != IDLETOKEN_LLPLAN_REFUSE) {
        const size_t used = strlen(out->why);
        if (used + 1 < sizeof out->why)
            snprintf(out->why + used, sizeof out->why - used,
                     " The %.2f GiB sparse Engram lookup tables are pinned to "
                     "the coordinator's local GPU; token-derived row indices "
                     "never reach an RPC worker.",
                     (double)table_bytes / (double)GiB);
        return 0;
    }

    const idletoken_llama_plan gpu_refusal = *out;
    if (nodes[coordinator].unified) return 0;

    if (nodes[coordinator].ram_usable < table_bytes) {
        *out = gpu_refusal;
        out->engram_table_host = 1; /* refused host-shaped alternative */
        out->engram_host_ram_bytes = table_bytes;
        out->ram_need_bytes = sat_add_u64(out->ram_need_bytes, table_bytes);
        const size_t used = strlen(out->why);
        if (used + 1 < sizeof out->why)
            snprintf(out->why + used, sizeof out->why - used,
                     " The fallback Engram Hybrid placement also refuses: its "
                     "complete %.2f GiB lookup tables must stay in this "
                     "coordinator's RAM, but only %.2f GiB is usable; remote "
                     "RAM, mmap and page cache do not count.",
                     (double)table_bytes / (double)GiB,
                     (double)nodes[coordinator].ram_usable / (double)GiB);
        return 0;
    }

    idletoken_llm_model_size host_model;
    if (engram_model_without_tables(model, 0, &host_model) != 0) return -1;
    idletoken_node_mem host_nodes[IDLETOKEN_LLPLAN_MAX_NODES];
    memcpy(host_nodes, nodes, (size_t)n * sizeof(*host_nodes));
    host_nodes[coordinator].ram_usable -= table_bytes;
    if (host_nodes[coordinator].ram_pinnable >
        host_nodes[coordinator].ram_usable)
        host_nodes[coordinator].ram_pinnable =
            host_nodes[coordinator].ram_usable;

    rc = plan_llamacpp_core(&host_model, host_nodes, n, coordinator, ctx_size,
                            force_cluster, out, suggest_ctx);
    if (rc != 0) return rc;
    out->estimated |= model->engram_table_bytes_estimated ? 1 : 0;
    out->engram_table_bytes = table_bytes;
    out->engram_table_local = 1;
    out->engram_table_host = 1;
    out->engram_host_ram_bytes = table_bytes;
    out->ram_need_bytes = sat_add_u64(out->ram_need_bytes, table_bytes);
    out->hard_need_bytes = sat_add_u64(out->hard_need_bytes, table_bytes);
    out->working_set_bytes = sat_add_u64(out->working_set_bytes, table_bytes);
    if (out->kind != IDLETOKEN_LLPLAN_REFUSE) {
        const char *kind = out->kind == IDLETOKEN_LLPLAN_SINGLE
            ? "SINGLE" : "CLUSTER";
        const char *moe = out->cluster_moe_hybrid || out->n_cpu_moe
            ? " plus owner-local routed experts" : "";
        char base[sizeof out->why];
        snprintf(base, sizeof base, "%s", out->why);
        out->mode = IDLETOKEN_MODE_HYBRID;
        snprintf(out->why, sizeof out->why,
                 "%s HYBRID (Engram%s): %.2f GiB of sparse lookup tables stay "
                 "in coordinator RAM after the local-GPU placement refused. "
                 "They are fully charged and never mmap/stream from disk or "
                 "move over RPC. %s",
                 kind, moe, (double)table_bytes / (double)GiB, base);
    } else {
        const size_t used = strlen(out->why);
        if (used + 1 < sizeof out->why)
            snprintf(out->why + used, sizeof out->why - used,
                     " This retry already reserves %.2f GiB of coordinator "
                     "RAM for the Engram lookup tables.",
                     (double)table_bytes / (double)GiB);
    }
    return 0;
}

int idletoken_llama_device_layer_range(
        unsigned n_layers, int n_gpu_layers,
        const double *shares, int n_devices,
        int dev_lo, int dev_hi,
        unsigned *layer_lo, unsigned *layer_hi) {
    if (!shares || n_devices < 1 ||
        n_devices > IDLETOKEN_LLPLAN_MAX_DEVICES ||
        dev_lo < 0 || dev_hi > n_devices || dev_lo >= dev_hi ||
        !layer_lo || !layer_hi) {
        return -1;
    }

    /* Match llama.cpp exactly: its command-line tensor split and cumulative
     * positions are floats. Using doubles here let the worker prepare a range
     * that differed by one layer from the engine after argv serialization. */
    float sum = 0.0f;
    float cumulative[IDLETOKEN_LLPLAN_MAX_DEVICES];
    for (int d = 0; d < n_devices; d++) {
        if (shares[d] < 0.0) return -1;
        sum += (float)shares[d];
        cumulative[d] = sum;
    }
    if (sum <= 0.0f) return -1;
    for (int d = 0; d < n_devices; d++) cumulative[d] /= sum;

    const int n_all = (int)n_layers;
    const int start = n_all + 1 - n_gpu_layers > 0
                          ? n_all + 1 - n_gpu_layers : 0;
    const int active = n_gpu_layers < n_all + 1
                           ? n_gpu_layers : n_all + 1;
    int first = -1, last = -1;
    for (int il = 0; il < n_all; il++) {
        if (il < start || il - start >= active) continue;
        const float pos = (float)(il - start) / (float)active;
        int owner = 0;
        while (owner < n_devices && pos >= cumulative[owner]) owner++;
        if (owner >= n_devices) owner = n_devices - 1;
        if (owner >= dev_lo && owner < dev_hi) {
            if (first < 0) first = il;
            last = il;
        }
    }
    if (first < 0) {
        *layer_lo = n_layers;
        *layer_hi = n_layers;
    } else {
        *layer_lo = (unsigned)first;
        *layer_hi = (unsigned)(last + 1);
    }
    return 0;
}
