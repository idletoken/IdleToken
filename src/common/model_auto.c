/* model_auto.c — open model intake: GGUF header -> runtime model spec (WS-B4).
 * See include/idletoken_model_auto.h for the contract.
 *
 * Everything here reads the header region only (idletoken_gguf_meta_open); the
 * one whole-file fact used is the on-disk size (stat), which the scheduler
 * needs because llama.cpp keeps the entire file's weights resident.
 */
#include "idletoken_model_auto.h"
#include "idletoken_gguf.h"
#include "idletoken_modelsize.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define GiB (1024ull * 1024 * 1024)

/* --- helpers -------------------------------------------------------------- */

static const char *path_basename(const char *path) {
    const char *b = path;
    for (const char *p = path; *p; p++)
        if (*p == '/' || *p == '\\') b = p + 1;
    return b;
}

/* The "-NNNNN-of-NNNNN.gguf" convention and the on-disk size (parts summed)
 * both live in modelsize.c now — the scheduler's budget needs the same two
 * answers, and two copies of "how big is this model" is precisely the drift
 * that made T8 necessary. */
#define split_name_parts idletoken_gguf_split_parts

/* Lowercase + keep [a-z0-9._], everything else collapses to a single '-'.
 * Result never empty (falls back to "model") and never starts/ends with '-'. */
static void sanitize_id(const char *name, char *out, size_t cap) {
    size_t o = 0;
    int pending_dash = 0;
    for (const char *p = name; *p && o + 1 < cap; p++) {
        char c = *p;
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        const int keep = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                         c == '.' || c == '_';
        if (keep) {
            if (pending_dash && o > 0 && o + 2 < cap) out[o++] = '-';
            pending_dash = 0;
            out[o++] = c;
        } else {
            pending_dash = 1;   /* collapse runs; drop leading/trailing */
        }
    }
    out[o] = '\0';
    if (o == 0) snprintf(out, cap, "model");
}

/* <arch>.<suffix> u32 lookup. Returns 0/-1. */
static int arch_u32(const idletoken_gguf_meta *m, const char *arch,
                    const char *suffix, uint32_t *out) {
    char key[128];
    snprintf(key, sizeof(key), "%s.%s", arch, suffix);
    return idletoken_gguf_meta_u32(m, key, out);
}

/* Validate the irreducible allocation created by DeepSeek V4.1's two-level
 * candidate selector. The backend dry-run remains the source of truth for the
 * complete graph workspace; this only establishes a lower bound which that
 * measurement cannot physically undercut.
 *
 * The managed server fixes n_ubatch at llama.cpp's 512-token default, and the
 * sidecar locks the whole measured graph profile (including context/ubatch).
 * At candidate source ratio 1, build_candidate_mask materializes an F32
 * [ctx,n_ubatch] tensor, so the three exact floors are ctx * 512 *
 * sizeof(float). Do not generalize a future compressed source here: its
 * lifetime and padded row count need a new audit. */
static int candidate_mask_workspace_floors(
        const idletoken_gguf_meta *m, const char *arch,
        uint32_t n_layers, uint32_t ctx_max,
        uint64_t *floor_128k, uint64_t *floor_256k, uint64_t *floor_1m) {
    uint32_t source = 0, block = 0, topk = 0;
    const int has_source =
        arch_u32(m, arch, "attention.candidate_source_layer_id", &source) == 0;
    const int has_block =
        arch_u32(m, arch, "attention.candidate_block_size", &block) == 0;
    const int has_topk =
        arch_u32(m, arch, "attention.candidate_topk_blocks", &topk) == 0;
    const int count = has_source + has_block + has_topk;
    const int is_deepseek41 = strcmp(arch, "deepseek41") == 0;
    *floor_128k = *floor_256k = *floor_1m = 0;
    /* Candidate selection is architectural for DeepSeek V4.1, not an
     * optional optimization. Accepting all three keys as absent would produce
     * zero floors while the candidate engine refuses the same GGUF. Other
     * architectures retain the old no-metadata/no-floor behaviour. */
    if (count == 0) return is_deepseek41 ? -1 : 0;
    if (count != 3 || !is_deepseek41 || source >= n_layers ||
        block == 0 || topk == 0 || block > 0x7fffffffu ||
        topk > 0x7fffffffu || (uint64_t)block * topk > 0xffffffffull)
        return -1;

    char ratios_key[128];
    snprintf(ratios_key, sizeof ratios_key,
             "%s.attention.compress_ratios", arch);
    uint64_t n_ratios = 0;
    int32_t source_ratio = 0;
    if (idletoken_gguf_meta_arr_len(m, ratios_key, &n_ratios) != 0 ||
        n_ratios < n_layers ||
        source >= n_ratios ||
        idletoken_gguf_meta_arr_i32(m, ratios_key, source,
                                    &source_ratio) != 0 ||
        source_ratio != 1)
        return -1;

    const uint64_t activation_rows = (uint64_t)block * topk;
    /* The engine enables the two-level selector only after the compressed
     * stream grows beyond this threshold. With the required source ratio 1,
     * a context no larger than the threshold never activates it; admitting a
     * nonzero/zero boundary as a usable candidate graph would validate the
     * wrong execution path. */
    if (ctx_max == 0 || (uint64_t)ctx_max <= activation_rows)
        return -1;
    const uint32_t tiers[] = {
        IDLETOKEN_CTX_TIER_128K,
        IDLETOKEN_CTX_TIER_256K,
        IDLETOKEN_CTX_TIER_1M,
    };
    uint64_t *floors[] = { floor_128k, floor_256k, floor_1m };
    for (size_t i = 0; i < sizeof(tiers) / sizeof(tiers[0]); ++i) {
        const uint64_t ctx = ctx_max && ctx_max < tiers[i] ? ctx_max : tiers[i];
        if (ctx > activation_rows)
            *floors[i] = ctx * 512ull * 4ull; /* GGML_TYPE_F32 */
    }
    return 0;
}

/* --- tensor directory: layer vs shared byte split -------------------------
 * Tensor sizes are recovered from offset deltas (offsets are ascending in
 * every llama.cpp-family writer; we sort defensively anyway), which includes
 * each tensor's alignment padding — the conservative direction for a memory
 * planner. Classification: "blk.<n>.*" = per-layer, everything else
 * (token_embd, output, output_norm, rope factors...) = shared. */
static void split_layer_shared(const idletoken_gguf_meta *m, uint64_t data_bytes,
                               uint64_t *layer_out, uint64_t *shared_out) {
    *layer_out = 0;
    *shared_out = 0;
    const uint64_t n = idletoken_gguf_meta_n_tensors(m);
    if (n == 0 || data_bytes == 0) return;

    typedef struct { uint64_t off; uint8_t is_layer; } ent;
    ent *e = (ent *)malloc(sizeof(ent) * (size_t)n);
    if (!e) return;   /* split stays 0/0 — callers treat that as "unknown" */
    for (uint64_t i = 0; i < n; i++) {
        idletoken_gguf_tensor t;
        if (idletoken_gguf_tensor_info(m, i, &t) != 0) { free(e); return; }
        e[i].off = t.offset;
        e[i].is_layer = strncmp(t.name, "blk.", 4) == 0;
    }
    /* insertion sort by offset: directories are already ordered in practice,
     * so this is O(n) there and merely correct elsewhere. */
    for (uint64_t i = 1; i < n; i++) {
        ent k = e[i];
        uint64_t j = i;
        while (j > 0 && e[j - 1].off > k.off) { e[j] = e[j - 1]; j--; }
        e[j] = k;
    }
    for (uint64_t i = 0; i < n; i++) {
        const uint64_t end = (i + 1 < n) ? e[i + 1].off : data_bytes;
        const uint64_t sz = end > e[i].off ? end - e[i].off : 0;
        if (e[i].is_layer) *layer_out += sz; else *shared_out += sz;
    }
    free(e);
}

/* --- KV bytes per context token (whole model) -----------------------------
 * f16 KV cache (llama.cpp default): per attention layer,
 *   n_head_kv × (key_length + value_length) × 2 bytes.
 * head_count_kv may be a PER-LAYER array (hybrid linear-attention models store
 * 0 on the recurrent layers, which correctly contributes no KV); a scalar
 * combined with <arch>.full_attention_interval means only every interval-th
 * layer holds a KV cache (Qwen3.5's encoding). The recurrent layers' fixed
 * state is small and ctx-independent — it is charged to the per-node overhead
 * constant, not here. */
static uint64_t kv_bytes_per_token(const idletoken_gguf_meta *m, const char *arch,
                                   uint32_t n_layers, uint32_t n_embd) {
    char key[128];
    uint32_t head_count = 0;
    (void)arch_u32(m, arch, "attention.head_count", &head_count);

    uint32_t key_len = 0, val_len = 0;
    (void)arch_u32(m, arch, "attention.key_length", &key_len);
    (void)arch_u32(m, arch, "attention.value_length", &val_len);
    if (key_len == 0 && head_count > 0) key_len = n_embd / head_count;
    if (val_len == 0) val_len = key_len;

    /* Per-layer kv-head array first (qwen3next-style hybrids). */
    snprintf(key, sizeof(key), "%s.attention.head_count_kv", arch);
    uint64_t arr_n = 0;
    if (idletoken_gguf_meta_arr_len(m, key, &arr_n) == 0 && arr_n > 0) {
        uint64_t total = 0;
        for (uint64_t i = 0; i < arr_n; i++) {
            int32_t v = 0;
            if (idletoken_gguf_meta_arr_i32(m, key, i, &v) == 0 && v > 0)
                total += (uint64_t)v * (key_len + val_len) * 2;
        }
        return total;
    }

    uint32_t n_kv = 0;
    if (arch_u32(m, arch, "attention.head_count_kv", &n_kv) != 0 || n_kv == 0) {
        if (head_count == 0) return 0;   /* no attention shape at all */
        n_kv = head_count;               /* plain MHA */
    }
    if (key_len == 0) return 0;

    uint32_t attn_layers = n_layers;
    uint32_t interval = 0;
    if (arch_u32(m, arch, "full_attention_interval", &interval) == 0 && interval > 1)
        attn_layers = (n_layers + interval - 1) / interval;

    return (uint64_t)attn_layers * n_kv * (key_len + val_len) * 2;
}

/* --- public entry ---------------------------------------------------------- */

int idletoken_model_from_gguf(const char *path, idletoken_auto_model *out,
                              char *err, size_t errlen) {
#define FAILF(...) do { if (err && errlen) snprintf(err, errlen, __VA_ARGS__); \
                        idletoken_gguf_meta_close(m); return -1; } while (0)
    if (!path || !out) {
        if (err && errlen) snprintf(err, errlen, "no path");
        return -1;
    }
    memset(out, 0, sizeof(*out));

    const char *base = path_basename(path);
    snprintf(out->gguf_name, sizeof(out->gguf_name), "%s", base);

    /* Whole-set size: a split GGUF is summed over its parts here, so the split
     * handling below only has to police "is this part 1" and the metadata. */
    char serr[512] = "";
    out->file_bytes = idletoken_gguf_bytes_on_disk(path, serr, sizeof(serr));
    if (out->file_bytes == 0) {
        if (err && errlen) snprintf(err, errlen, "%s", serr);
        return -1;
    }

    char merr[256] = "";
    idletoken_gguf_meta *m = idletoken_gguf_meta_open(path, merr, sizeof(merr));
    if (!m) {
        if (err && errlen) snprintf(err, errlen, "%s", merr);
        return -1;
    }

    /* Split (multi-file) GGUFs. Supported since 2026-08-16: EVERY model past
     * ~50 GB ships split on HF, i.e. exactly the models whose size the
     * scheduler most needs to measure, and llama.cpp loads them natively by
     * finding the siblings by name.
     *
     * The part-1 check and the whole-set sum are idletoken_gguf_bytes_on_disk's
     * job (it already ran, above). What is left here is the case only the
     * header can see: metadata that says "split" on a file whose NAME does not,
     * which is what a renamed part looks like — nothing can find its siblings,
     * so the size above is one part's worth and saying so beats guessing. */
    uint32_t split_count = 0;
    (void)idletoken_gguf_meta_u32(m, "split.count", &split_count);
    unsigned part_idx = 0, part_total = 0;
    const int split_by_name = split_name_parts(base, &part_idx, &part_total);
    (void)part_idx; (void)part_total;
    if (split_count > 1 && !split_by_name)
        FAILF("%s says it is part of a %u-part split GGUF but its name does not "
              "follow the -00001-of-%05u.gguf convention, so its siblings cannot "
              "be found; restore the original filenames.",
              base, split_count, split_count);

    if (idletoken_gguf_meta_str(m, "general.architecture",
                                out->arch, sizeof(out->arch)) != 0)
        FAILF("%s has no general.architecture — not a model GGUF this build can "
              "serve", base);

    /* Label + id: general.name, else the filename stem. */
    if (idletoken_gguf_meta_str(m, "general.name",
                                out->label, sizeof(out->label)) != 0 ||
        out->label[0] == '\0') {
        snprintf(out->label, sizeof(out->label), "%s", base);
        char *dot = strrchr(out->label, '.');
        if (dot && !strcmp(dot, ".gguf")) *dot = '\0';
    }
    sanitize_id(out->label, out->id, sizeof(out->id));

    uint32_t n_layers = 0;
    if (arch_u32(m, out->arch, "block_count", &n_layers) != 0 || n_layers == 0)
        FAILF("%s (arch %s) declares no %s.block_count — cannot plan a model "
              "with an unknown layer count", base, out->arch, out->arch);
    /* Several GGUFs append NextN/MTP draft blocks to block_count. Target
     * decoding excludes them; the MTP budget prices them separately. Counting
     * them as target layers overstates KV and corrupts PP boundaries. */
    uint32_t n_nextn = 0;
    if (arch_u32(m, out->arch, "nextn_predict_layers", &n_nextn) == 0 &&
        n_nextn > 0 && n_nextn < n_layers)
        n_layers -= n_nextn;

    uint32_t n_embd = 0;
    (void)arch_u32(m, out->arch, "embedding_length", &n_embd);

    uint32_t ctx_max = 0;
    (void)arch_u32(m, out->arch, "context_length", &ctx_max);
    if (ctx_max == 0) ctx_max = 32768;   /* header silent: a served-context cap
                                          * still needs SOME value; 32K matches
                                          * the coordinator's default ask */

    /* vocab: explicit key first, else the token table's length. */
    uint32_t n_vocab = 0;
    if (arch_u32(m, out->arch, "vocab_size", &n_vocab) != 0 || n_vocab == 0) {
        uint64_t ntok = 0;
        if (idletoken_gguf_meta_arr_len(m, "tokenizer.ggml.tokens", &ntok) == 0)
            n_vocab = (uint32_t)ntok;
    }

    uint8_t kv_kind = IDLETOKEN_KV_GQA;
    uint32_t kv_per_attn_layer = 0;
    uint32_t state_per_linear_layer = 0;
    uint32_t full_attn_interval = 0;
    uint64_t dsv4_raw = 0, dsv4_csa = 0, dsv4_hca = 0, dsv4_fixed = 0;

    /* DeepSeek4 uses a custom K-only raw + padded compressed cache in this
     * exact engine pin. Derive every byte from the GGUF instead of feeding its
     * metadata through the generic K+V formula (which is the wrong cache). */
    char ratios_key[128];
    snprintf(ratios_key, sizeof ratios_key, "%s.attention.compress_ratios", out->arch);
    uint64_t n_ratios = 0;
    if (!strcmp(out->arch, "deepseek4") &&
        idletoken_gguf_meta_arr_len(m, ratios_key, &n_ratios) == 0) {
        uint32_t n_kv = 1, key_len = 0, indexer_len = 0;
        (void)arch_u32(m, out->arch, "attention.head_count_kv", &n_kv);
        (void)arch_u32(m, out->arch, "attention.key_length", &key_len);
        (void)arch_u32(m, out->arch, "attention.indexer.key_length", &indexer_len);
        uint32_t csa_layers = 0, hca_layers = 0;
        const uint64_t scan = n_ratios < n_layers ? n_ratios : n_layers;
        for (uint64_t i = 0; i < scan; i++) {
            int32_t ratio = 0;
            if (idletoken_gguf_meta_arr_i32(m, ratios_key, i, &ratio) != 0) continue;
            if (ratio == 4) csa_layers++;
            else if (ratio == 128) hca_layers++;
        }
        const uint64_t raw_layer = (uint64_t)n_kv * key_len * 2; /* f16 K only */
        dsv4_raw = raw_layer * n_layers;
        dsv4_csa = (raw_layer + (uint64_t)indexer_len * 2) * csa_layers;
        dsv4_hca = raw_layer * hca_layers;
        /* Two f32 tensors (state + score) per compressor. CSA/LID retain
         * 2*ratio rows; HCA retains ratio rows. n_rs_seq=0 in the shipped
         * non-speculative server, hence one plane per sequence. */
        dsv4_fixed = csa_layers *
                (2ull * (2ull * key_len) * 8ull * 4ull +
                 2ull * (2ull * indexer_len) * 8ull * 4ull) +
            hca_layers * (2ull * key_len * 128ull * 4ull);
        out->kv_bytes_per_token = dsv4_raw + (dsv4_csa + 3) / 4 +
                                  (dsv4_hca + 127) / 128;
        kv_kind = IDLETOKEN_KV_DSV4;
    } else {
        /* MLA stores one latent K row: (kv_lora_rank + RoPE dims) f16 values,
         * not generic key_length + value_length. */
        uint32_t kv_rank = 0, rope_dim = 0;
        if (arch_u32(m, out->arch, "attention.kv_lora_rank", &kv_rank) == 0 &&
            kv_rank > 0) {
            (void)arch_u32(m, out->arch, "rope.dimension_count", &rope_dim);
            kv_per_attn_layer = (kv_rank + rope_dim) * 2;
            out->kv_bytes_per_token = (uint64_t)kv_per_attn_layer * n_layers;
            kv_kind = IDLETOKEN_KV_MLA;
        } else {
            out->kv_bytes_per_token =
                kv_bytes_per_token(m, out->arch, n_layers, n_embd);
            uint32_t n_kv = 0, key_len = 0, val_len = 0;
            (void)arch_u32(m, out->arch, "attention.head_count_kv", &n_kv);
            (void)arch_u32(m, out->arch, "attention.key_length", &key_len);
            (void)arch_u32(m, out->arch, "attention.value_length", &val_len);
            if (val_len == 0) val_len = key_len;
            kv_per_attn_layer = n_kv && key_len
                ? n_kv * (key_len + val_len) * 2 : 0;
            if (arch_u32(m, out->arch, "full_attention_interval",
                         &full_attn_interval) == 0 && full_attn_interval > 1) {
                uint32_t inner = 0, state = 0, groups = 0, conv = 0;
                (void)arch_u32(m, out->arch, "ssm.inner_size", &inner);
                (void)arch_u32(m, out->arch, "ssm.state_size", &state);
                (void)arch_u32(m, out->arch, "ssm.group_count", &groups);
                (void)arch_u32(m, out->arch, "ssm.conv_kernel", &conv);
                state_per_linear_layer =
                    (uint32_t)(((uint64_t)state * inner +
                        (uint64_t)(conv > 0 ? conv - 1 : 0) *
                            (inner + 2ull * groups * state)) * 4ull);
                kv_kind = IDLETOKEN_KV_HYBRID;
            } else if (!strcmp(out->arch, "gpt-oss")) {
                /* GPT-OSS alternates sliding-window and full attention. The
                 * GGUF carries the window but not the interval because the
                 * 1:1 alternation is part of this architecture. Treat the
                 * bounded layer as a fixed KV state so a 128K run is not
                 * charged as though all layers were full attention. */
                uint32_t sliding_window = 0;
                if (arch_u32(m, out->arch, "attention.sliding_window",
                             &sliding_window) == 0 && sliding_window > 0) {
                    full_attn_interval = 2;
                    state_per_linear_layer = (uint32_t)
                        ((uint64_t)kv_per_attn_layer * sliding_window);
                    kv_kind = IDLETOKEN_KV_HYBRID;
                }
            }
        }
    }

    /* MoE shape. Absent on a dense model, and absence must stay 0/0 — the
     * working-set estimate reads that as "every byte is hot", which is the
     * conservative reading. */
    {
        uint32_t ec = 0, eu = 0;
        if (arch_u32(m, out->arch, "expert_count", &ec) == 0)      out->n_expert = ec;
        if (arch_u32(m, out->arch, "expert_used_count", &eu) == 0) out->n_expert_used = eu;
    }
    uint32_t hc_streams = 1;
    (void)arch_u32(m, out->arch, "hyper_connection.count", &hc_streams);

    uint64_t candidate_floor_128k = 0;
    uint64_t candidate_floor_256k = 0;
    uint64_t candidate_floor_1m = 0;
    if (candidate_mask_workspace_floors(
            m, out->arch, n_layers, ctx_max,
            &candidate_floor_128k, &candidate_floor_256k,
            &candidate_floor_1m) != 0)
        FAILF("%s has incomplete or unsupported candidate-mask metadata; "
              "managed admission cannot validate its graph workspace", base);

    uint64_t layer_b = 0, shared_b = 0;
    const uint64_t data_off = idletoken_gguf_data_offset(m);
    const uint64_t data_bytes =
        out->file_bytes > data_off ? out->file_bytes - data_off : 0;
    split_layer_shared(m, data_bytes, &layer_b, &shared_b);
    if (layer_b == 0 && shared_b == 0) {
        /* Metadata-only fixture or unclassifiable directory: put everything in
         * the layer bucket so total sizing still adds up to the file. */
        layer_b = data_bytes;
    }
    /* The header region itself is resident too (mmap'd); charge it to shared. */
    shared_b += data_off < out->file_bytes ? data_off : out->file_bytes;

    idletoken_gguf_meta_close(m);
    m = NULL;

    idletoken_model_spec *s = &out->spec;
    s->id      = out->id;
    s->label   = out->label;
    s->backend = IDLETOKEN_BACKEND_LLAMACPP;
    s->available = 1;
    /* CLUSTER means technically splittable, not "must span machines". The
     * client derives a default from model + precision + current memory, while
     * an explicit user choice wins over that default. A static SINGLE_NODE
     * here would veto legitimately large precisions before planning. */
    s->deployment = IDLETOKEN_DEPLOY_CLUSTER;
    s->n_layers = (uint16_t)n_layers;
    s->n_embd   = n_embd;
    s->hc_streams = (uint8_t)(hc_streams > 255 ? 255 : hc_streams);
    s->n_vocab  = n_vocab;
    s->n_expert = (uint16_t)out->n_expert;
    s->n_expert_used = (uint16_t)out->n_expert_used;
    s->layer_weight_bytes  = layer_b;
    s->shared_weight_bytes = shared_b;
    s->ctx_max  = ctx_max;
    s->split_boundary_multiple = 0;
    s->kv_kind = kv_kind;
    s->kv_bytes_per_token_layer = kv_per_attn_layer;
    s->state_bytes_per_layer = state_per_linear_layer;
    s->full_attn_interval = full_attn_interval;
    s->dsv4_raw_bytes_per_cell = dsv4_raw;
    s->dsv4_csa_bytes_per_cell = dsv4_csa;
    s->dsv4_hca_bytes_per_cell = dsv4_hca;
    s->dsv4_fixed_bytes_per_seq = dsv4_fixed;
    s->candidate_mask_workspace_floor_128k = candidate_floor_128k;
    s->candidate_mask_workspace_floor_256k = candidate_floor_256k;
    s->candidate_mask_workspace_floor_1m = candidate_floor_1m;
    /* Engine compute buffers + margin. ESTIMATE, calibration TODO (WS-B2):
     * llama.cpp's compute buffer scales with n_embd and batch size; 1 GiB
     * covers every model measured so far on the M4/DGX with headroom. */
    s->overhead_base_bytes = 1ull * GiB;
    s->default_gguf = out->gguf_name;
    s->variants = NULL;
    s->n_variants = 0;
    s->default_variant = 0;

    /* Measured GPU workspace, when this file IS one of the curated models.
     *
     * `plan.c` refuses to plan a model whose `compute_bytes_*` are zero, and it
     * is right to: charging 0 for the workspace understated a 15.7 GiB model at
     * 256K by 9764 MiB, which reads as "fits" and OOMs after a full load. But
     * nothing here ever set those fields, and the CLIENT starts every engine —
     * single machine and cluster alike — with `--llama-gguf`, which lands on
     * this function. So the refusal fired on every curated model on the product
     * path: measured on a Windows node 2026-09-02, both qwen3.8-27b and
     * qwen3.5-0.8b refused at 32K and at 256K, i.e. the client could not start
     * an engine at all.
     *
     * Copying the registry's measurement for a matching id is NOT the guess the
     * gate exists to stop. The gate's subject is "we never measured this
     * model"; when `idletoken_model_get()` finds the id, we did measure it, and
     * these are the same bytes the `--model-id` path would use. A GGUF that is
     * NOT in the registry (open intake) still finds nothing here, keeps its
     * zeros, and is still refused — which is the case the gate was written for.
     *
     * Copied per field rather than by struct: measured workspaces and draft
     * cache geometry come from the registry. Everything else describes THIS file and must keep
     * coming from its header — a registry row for the same id can name a
     * different quantization with different layer sizes.
     *
     * Each field is a KV-tier-indexed array since 2026-09-02, so the whole
     * array is copied: which entry applies is decided later, by the precision
     * this run launches with (idletoken_model_size_resolve). */
    {
        const idletoken_model_spec *reg = idletoken_model_get(out->id);
        if (reg) {
            memcpy(s->compute_bytes_128k_cuda,  reg->compute_bytes_128k_cuda,
                   sizeof s->compute_bytes_128k_cuda);
            memcpy(s->compute_bytes_256k_cuda,  reg->compute_bytes_256k_cuda,
                   sizeof s->compute_bytes_256k_cuda);
            memcpy(s->compute_bytes_1m_cuda,    reg->compute_bytes_1m_cuda,
                   sizeof s->compute_bytes_1m_cuda);
            memcpy(s->compute_bytes_128k_metal, reg->compute_bytes_128k_metal,
                   sizeof s->compute_bytes_128k_metal);
            memcpy(s->compute_bytes_256k_metal, reg->compute_bytes_256k_metal,
                   sizeof s->compute_bytes_256k_metal);
            memcpy(s->compute_bytes_1m_metal,   reg->compute_bytes_1m_metal,
                   sizeof s->compute_bytes_1m_metal);
            s->mtp_kv_bytes_per_token = reg->mtp_kv_bytes_per_token;
            memcpy(s->mtp_compute_bytes_128k_cuda, reg->mtp_compute_bytes_128k_cuda,
                   sizeof s->mtp_compute_bytes_128k_cuda);
            memcpy(s->mtp_compute_bytes_256k_cuda, reg->mtp_compute_bytes_256k_cuda,
                   sizeof s->mtp_compute_bytes_256k_cuda);
            memcpy(s->mtp_compute_bytes_1m_cuda, reg->mtp_compute_bytes_1m_cuda,
                   sizeof s->mtp_compute_bytes_1m_cuda);
            memcpy(s->mtp_compute_bytes_128k_metal, reg->mtp_compute_bytes_128k_metal,
                   sizeof s->mtp_compute_bytes_128k_metal);
            memcpy(s->mtp_compute_bytes_256k_metal, reg->mtp_compute_bytes_256k_metal,
                   sizeof s->mtp_compute_bytes_256k_metal);
            memcpy(s->mtp_compute_bytes_1m_metal, reg->mtp_compute_bytes_1m_metal,
                   sizeof s->mtp_compute_bytes_1m_metal);
            memcpy(s->mtp_host_compute_bytes_128k_cuda, reg->mtp_host_compute_bytes_128k_cuda,
                   sizeof s->mtp_host_compute_bytes_128k_cuda);
            memcpy(s->mtp_host_compute_bytes_256k_cuda, reg->mtp_host_compute_bytes_256k_cuda,
                   sizeof s->mtp_host_compute_bytes_256k_cuda);
            memcpy(s->mtp_host_compute_bytes_1m_cuda, reg->mtp_host_compute_bytes_1m_cuda,
                   sizeof s->mtp_host_compute_bytes_1m_cuda);
            memcpy(s->mtp_host_compute_bytes_128k_metal, reg->mtp_host_compute_bytes_128k_metal,
                   sizeof s->mtp_host_compute_bytes_128k_metal);
            memcpy(s->mtp_host_compute_bytes_256k_metal, reg->mtp_host_compute_bytes_256k_metal,
                   sizeof s->mtp_host_compute_bytes_256k_metal);
            memcpy(s->mtp_host_compute_bytes_1m_metal, reg->mtp_host_compute_bytes_1m_metal,
                   sizeof s->mtp_host_compute_bytes_1m_metal);
        }
    }
    return 0;
#undef FAILF
}
