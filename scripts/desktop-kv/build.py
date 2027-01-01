"""Build-host only. Apply the single-slot extension to authenticated sources."""
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
BASALT_SOURCE = {
    "url": "https://codeload.github.com/jesdga95/basalt/tar.gz/refs/tags/v0.11.0",
    "file": "basalt-0.11.0.tgz",
    "sha256": "d618c4821fd89fb5324ffee363ac3adc57fb8d33d058828ec31cdcbcfe5e62bd",
}
STRATA_SOURCE = "e586618c60db81b9c9f7a3f72c8f1eac12cde673548e8eefbcaa8524bf877353"


def edit(path, old, replacement):
    code = path.read_text(encoding="utf-8")
    if code.count(old) != 1 or replacement in code:
        raise ValueError("Review pinned owner cache hook: " + path.name)
    path.write_text(code.replace(old, replacement), encoding="utf-8")


def before(path, marker, extra):
    edit(path, marker, extra + "\n" + marker)


def include(root, name):
    path = root / name
    data = (HERE / name).read_bytes()
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)


def patch_deepseek_prefill(source):
    d = source / "src/models/deepseek41"
    include(d, "basalt_deepseek.hpp")
    ffn, prompt = d / "prefill_ffn.cpp", d / "session_prompt.cpp"
    for path in (ffn, prompt):
        before(path, "namespace basalt::models::deepseek41 {", '#include "basalt_deepseek.hpp"\n')

    # A tail wider than a decode window otherwise makes two trips through the
    # layers. Reuse the existing short workspace only on a suitable file tier.
    edit(prompt,
         "    if (r.n_tokens > 1 && std::max(r.total_tokens, r.n_tokens) > prefillp::kStepPrompt) {",
         """    bool batch_tail = false;
    if (prefill_ && short_prompt_ && r.pos > 0 && !r.more && !split_ &&
        r.n_tokens > kMaxWindow && std::max(r.total_tokens, r.n_tokens) <= prefillp::kStepPrompt &&
        !m_.prompt_dims().stq_dq_bytes) {
        std::string why;
        batch_tail = idletoken::deepseek::file_tier(op_[0]->expert_tier(why));
    }
    if (r.n_tokens > 1 && (batch_tail || std::max(r.total_tokens, r.n_tokens) > prefillp::kStepPrompt)) {""")

    # This hook is after the separate STQ and long read-ahead paths. Preserve
    # the normal file staging path when the native tier cannot admit a blob.
    before(ffn, "    Share share;", """    idletoken::deepseek::PromptReads prompt_reads;
    if (m_.cards() == 1 && !el.has_per_expert()) {
        const bool early_copy = early_layer_ == il;
        const auto fence = [&] { return !early_copy || stage_ok(cudaStreamSynchronize(copy_), err); };
        if (!prompt_reads.prepare(tier_, il - tier_lo_, used,
                                  !early_copy && T <= prefillp::kStepPrompt, fence, err)) return false;
    }""")
    before(ffn, "    const uint64_t first = launch_;",
           "    if (!prompt_reads.start(tier_, tl, g_.n_expert, used, err)) return false;")
    edit(ffn, "        while (b0 + (size_t) nb < used.size() && nb < kStageExperts) {",
         """        size_t group_end = used.size();
        if (!prompt_reads.group_limit(b0, group_end, err)) return false;
        while (b0 + (size_t) nb < group_end && nb < kStageExperts) {""")

    # The shared direct Engram reader reserves the full index at open. Delay
    # initializing its empty tags until the first lookup under the reader lock.
    # Eagerly written pages can be swapped out during the bulk weight load.
    ple = source / "src/ngram/ple_reader.cpp"
    edit(ple, "        index = std::vector<Entry>(capacity);",
         """#if defined(__linux__)
        std::vector<Entry> fresh;
        fresh.reserve(capacity);
        index.swap(fresh);
#else
        index = std::vector<Entry>(capacity);
#endif""")
    edit(ple, "        if (!sets) return nullptr;",
         """        if (!sets) return nullptr;
#if defined(__linux__)
        if (index.empty()) index.resize(sets * WAYS);
#endif""")


def patch_basalt_drafts(source):
    serve = source / "src/program/serve"
    slot = serve / "slot_window.cpp"
    muse = source / "src/models/museglimmer"
    core = source / "include/basalt/core"
    include(core, "draft_window.hpp")
    include(core, "basalt_tree.hpp")
    before(slot, '#include "slot_window.hpp"', '#include "basalt/core/draft_window.hpp"\n'
           '#include "basalt/core/basalt_tree.hpp"')
    # Price only the reachable suffix against the tree. Otherwise an early
    # stop can turn a long, attractive lookup into a much shorter window
    # after the native policy has already discarded the tree.
    before(slot, "    if (sl.sfx && most >= 2) {",
           """    const bool bound_draft = o.batch == 1 && lone_round && (sp.greedy || sp.temperature <= 0.0f) &&
        !(sl.guard && sl.guard->on()) && !sl.script_guard.on && sl.bias.empty() &&
        !w.cost_planned && !o.reproducible &&
        (o.arch == "qwen4exp" || o.arch == "hy4flash" || o.arch == "museglimmer");""")
    edit(slot, "const int k = sl.sfx->propose(lookup - 1, sl.sbuf.data());",
         """int k = sl.sfx->propose(lookup - 1, sl.sbuf.data());
            if (bound_draft && is_tree && o.arch == "museglimmer" && k > 0)
                k = idletoken::linear_rows_until(k + 1, sl.sbuf.data(), available, o.eos_ids) - 1;""")

    # Charge the same reachable length when deciding whether to skip
    # DFlash. A repeated turn can match a long prompt and still have only
    # a few usable predictions before the first stop.
    runtime = serve / "session_runtime.hpp"
    before(runtime, '#include "basalt/core/gpu_mem_info.hpp"', '#include "basalt/core/draft_window.hpp"')
    before(runtime, "            if (rt_.sfx->replaces_launch(pre_match, pre_k, max_window(),",
           """            const bool check_tail = runtime_.o.arch == "museglimmer" && runtime_.o.batch == 1 &&
                !runtime_.o.reproducible && (req_sp.greedy || req_temperature <= 0.0f) &&
                !grammar_window && !script_guard.on && !req_bias_present && !hist_n;
            const int usable = check_tail && pre_k > 0 ? idletoken::linear_rows_until(
                pre_k + 1, sbuf_.data(), pre_k + 1, runtime_.o.eos_ids) - 1 : pre_k;""")
    edit(runtime, "rt_.sfx->replaces_launch(pre_match, pre_k,", "rt_.sfx->replaces_launch(pre_match, usable,")
    before(slot, "        if (sl.sfx->replaces_launch(m, k, s.max_window(), bpolicy->lookup_rate(m) >= 0.90, grammar_window)) {",
           """        const auto& sampler = slot_sampling[(size_t) b];
        const bool check_tail = o.arch == "museglimmer" && o.batch == 1 && !o.reproducible &&
            (sampler.greedy || sampler.temperature <= 0.0f) && !grammar_window &&
            !sl.script_guard.on && sl.bias.empty() && !sl.pen_n;
        const int usable = check_tail && k > 0 ? idletoken::linear_rows_until(
            k + 1, sl.sbuf.data(), k + 1, o.eos_ids) - 1 : k;""")
    edit(slot, "sl.sfx->replaces_launch(m, k,", "sl.sfx->replaces_launch(m, usable,")
    edit(slot, "sl.sbuf[0] == sl.dr[0] || allow_override)) {",
         """sl.sbuf[0] == sl.dr[0] ||
                          (allow_override && !(bound_draft && is_tree && o.arch == "museglimmer" &&
                                               k < sl.sfx->fill_tokens(most))))) {""")
    # A suffix is linear even when the competing neural proposal was a tree.
    before(slot, "    std::copy(sl.dprob, sl.dprob + std::min(T - 1, sl.n_dr), w.chance);",
           """    if (T > 1 && bound_draft) {
        const int64_t left = sl.max_new - sl.produced;
        const bool full_tree = is_tree && o.arch == "museglimmer" && sl.pen_n == 0 &&
            (w.from_sfx ? (w.match > 0 && T > most && most == sl.n_dr + 1) : T == sl.n_dr + 1);
        if (full_tree) {
            const int keep = basalt::models::museglimmer::limit_tree(
                s, sl.dr, sl.n_dr + 1, left, o.eos_ids, w.from_sfx ? sl.sbuf.data() : nullptr, T - 1, sl.sfx.get());
            if (keep > 0) {
                w.from_sfx = false;
                w.T = T = keep;
                sl.n_dr = T - 1;
            }
        }
        if (w.from_sfx || !is_tree) {
            const int32_t* ids = w.from_sfx ? sl.sbuf.data() : sl.dr;
            w.T = T = idletoken::linear_rows_until(T, ids, left, o.eos_ids);
        }
    }""")
    # Keep the tree and the serve slot's proposal identical. No public
    # model/session ABI change or second copy of the session state.
    before(muse / "session_internal.hpp", 'namespace basalt::models::museglimmer {',
           '#include "basalt/core/basalt_tree.hpp"')
    edit(muse / "session_internal.hpp", "class Session final : public model::BatchSession {",
         """class Session final : public model::BatchSession {
    friend int limit_tree(model::ModelSession&, int32_t*, int, int64_t, const std::vector<int64_t>&, const int32_t*, int, const spec::SuffixDrafter*);""")
    drafter = muse / "drafter.cpp"
    before(drafter, '#include "models/museglimmer/drafter.hpp"', '#include "basalt/spec/suffix_drafter.hpp"')
    before(drafter, "}  // namespace basalt::models::museglimmer",
           """int limit_tree(model::ModelSession& base, int32_t* ids, int rows, int64_t left,
               const std::vector<int64_t>& stops, const int32_t* lookup, int count, const spec::SuffixDrafter* history) {
    auto* s = dynamic_cast<Session*>(&base);
    const int fallback = lookup ? 0 : rows;
    if (!s || !s->ds_ || s->view_ || s->m_.cut().split()) return fallback;
    DraftState& ds = *s->ds_;
    if (!ds.tree_ready || !ds.tree_h || rows != ds.tree_offered + 1) return fallback;
    if (lookup && (ds.tree_h->n_nodes != rows || !idletoken::ends_before_lookup(*ds.tree_h, lookup, count, stops)))
        return 0;
    const int n = idletoken::prune_tree(*ds.tree_h, ids, rows, left, stops);
    if (!lookup && n == rows && history)
        idletoken::complete_ending(*ds.tree_h, ids, n, left, stops, *history);
    ds.tree_offered = n - 1;
    return n;
}
""")

    # A short cached extension fits the NVFP4 solo verification scratch. Let
    # the existing forced-input window compute its tail and first pick in one
    # pass. Keep every non-turn checkpoint and guard on its normal read path.
    before(serve / "session_request_read.cpp", "    // the short tail after a turn checkpoint is read by the first decode window itself, not as a part of its own:",
           """    if (runtime_.o.arch == "museglimmer" && runtime_.o.batch == 1 && !runtime_.o.reproducible &&
        !batch_first && !rt_.batch_running() && !runtime_.admit_hold &&
        (req_sp.greedy || req_temperature <= 0.0f) && !req_bias_present && !hist_n &&
        req_logprobs < 0 && req_score < 0 && !geni && !ppl && !script_guard.on &&
        (!gguard || !gguard->on()) && runtime_.req_imgs.empty() && runtime_.live_imgs.empty() &&
        next_block_ >= blocks_.size() && at > 0 && at == resume && to == n - 1 && to > at &&
        rt_.session().max_lookup_window() > rt_.session().max_window() &&
        n - at <= rt_.session().max_lookup_window() &&
        (ck_to < 0 || (ck_to == turn_at && ck_to != root_at && !stride_checkpoint(ck_to) &&
                       n - ck_to <= rt_.session().checkpoint_lag_rows()))) {
        fold_p0 = at;
        at = to;
        return Flow::proceed;
    }""")
    request = serve / "session_request.cpp"
    before(request, "    if (r.ok() && tree_acc_ >= 0)",
           """    // Muse can checkpoint behind the live head. The retained prefix ends
    // at the original turn boundary, before the new assistant header.
    if (r.ok() && first_window && tail_only && runtime_.o.arch == "museglimmer" &&
        p == resume && p + T == n && turn_at > p && turn_at < n) {
        if (!rt_.checkpoint_at(turn_at, ConvCheckpoint::kTurnEnd, ids)) {
            error_ = "saving a conversation checkpoint failed: " + runtime_.err;
            return false;
        }
        if (turn_anchor) mark_turn_anchor(runtime_.checks, turn_at);
    }""")


def patch_muse_stq(source):
    kernels = source / "src/models/museglimmer/kernels"
    cu = kernels / "stq_prompt_mxfp8.cu"
    # The MMA lane layout, scratch alias and the order of the transform
    # all belong to the pinned kernel. Never transplant it by name alone.
    text = cu.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != "8fd84bab2d6a5ae5d8e530bfdb199567622cd76ddc19fe854ad5ced507791eae":
        raise ValueError("Review Muse STQ prompt layout")
    # Pack the strip scratch by 128-column K slices. All producers
    # (including the fused norm and SwiGLU) write directly into the new
    # layout. One matrix has exactly M*K bytes plus M*K/32 scale bytes.
    # A partial final token tile is never rounded up in the allocation.
    def swap(old, new, count=1):
        nonlocal text
        if text.count(old) != count:
            raise ValueError("Review Muse STQ strip hook: " + old)
        text = text.replace(old, new)

    swap("size_t row, int K, int blk, int i128", "size_t stripe, int i128")
    swap("row * (size_t) K + (size_t) blk * kHad", "stripe * kHad", 2)
    swap("row * (size_t) (K >> 5) + (size_t) blk * 4", "stripe * 4", 2)
    swap("(size_t) m * (size_t) M + (size_t) t, K, b, i128", "(size_t) blockIdx.x * M + t, i128")
    swap("const size_t row = (size_t) m * (size_t) M + (size_t) t;",
         "const size_t stripe = (size_t) (m * nb + blk) * M + t;")
    swap("(size_t) t, total_rows, (row0 / kHad) + (int) blockIdx.x,",
         "(size_t) (row0 / kHad + blockIdx.x) * M + t,")
    swap("const size_t dst_row = (size_t) m * (size_t) a.strip_rows +",
         "const size_t stripe = ((size_t) m * gridDim.y + blockIdx.y) * a.strip_rows +", 2)
    swap("dst_row * (size_t) a.K + (size_t) bk * 32", "stripe * kHad + warp * 32")
    swap("dst_row * (size_t) (a.K >> 5) + (size_t) blockIdx.y * 4", "stripe * 4")

    # Schedule short panels of token tiles together for weight reuse.
    # For the final panel keep the exact grid size, including M < 128.
    swap("""    const int m = (int) blockIdx.x / n_tiles;
    const int block_n = (int) blockIdx.x % n_tiles;
    const int block_m = (int) blockIdx.y;""", """    const int panel = (int) blockIdx.y & ~3;
    const int height = min(4, (int) gridDim.y - panel);
    const int linear = ((int) blockIdx.y - panel) * gridDim.x + blockIdx.x;
    const int packed = linear / height;
    const int m = packed / n_tiles, block_n = packed % n_tiles;
    const int block_m = panel + linear % height;""")
    swap("((size_t) m * (size_t) a.strip_rows + (size_t) block_n * kMxBR) * (size_t) a.K",
         "(size_t) m * a.strip_rows * a.K + (size_t) block_n * kMxBR * kMxBK")
    swap("((size_t) m * (size_t) a.strip_rows + (size_t) block_n * kMxBR) * (size_t) ks_stride",
         "(size_t) m * a.strip_rows * ks_stride + (size_t) block_n * kMxBR * 4")
    for row, stride in (("tok", "a.M"), ("r", "a.strip_rows")):
        swap(f"(size_t) {row} * (size_t) a.K + (size_t) kt * kMxBK",
             f"((size_t) kt * {stride} + {row}) * kMxBK")
        swap(f"(size_t) {row} * (size_t) ks_stride + (size_t) kt * 4",
             f"((size_t) kt * {stride} + {row}) * 4")

    # Two 8x32 FP8 fragments in one ldmatrix.x4, ordered as
    # [row group 0 low/high, row group 1 low/high].
    start = text.index("            for (int r = 0; r < 4; ++r) {", text.index("auto step ="))
    end = text.index("\n        };", start)
    swap(text[start:end], """            for (int pair = 0; pair < 2; ++pair) {
                unsigned bf[4];
                const int row = warp_n * 32 + pair * 16 + (lane & 7) + (lane >> 4) * 8;
                const int byte = KS * 32 + ((lane >> 3) & 1) * 16;
                ldsm4(bf[0], bf[1], bf[2], bf[3], smem_u32(bs + sw128(row, byte)));
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int r = pair * 2 + half;
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt)
                        mma_mxfp8<KS>(acc[mt][r], af[mt], bf[2 * half], bf[2 * half + 1], sfa[mt], sfb[r]);
                }
            }""")
    start = text.index("    // Fused epilogue: scatter 128 tokens")
    end = text.index("\n}", start)
    include(kernels, "muse_stq_epilogue.inc")
    swap(text[start:end], '#include "muse_stq_epilogue.inc"')
    cu.write_text(text, encoding="utf-8")


def patch_stq_pair(source):
    # The Qwen4 STQ prompt dequantizer expands PAIR1 tiles to ordered
    # FP16 weights. Decode lanes visit 8 rows x 4 pairs. With 129-word
    # pitch, row + 2*pair repeats banks in a warp. Give row bits 1:2 to
    # the pair and move them to 3:4 in the physical row index instead.
    src = source / "src/kernels/cuda/exl3_dequant.cuh"
    code = src.read_text(encoding="utf-8")
    if hashlib.sha256(code.encode()).hexdigest() != "c8bf7e1e761f66d1e96c8dc893927de599cd06e0c3fed5114fe92798c85f590d":
        raise ValueError("Review STQ expert transform and bank layout")
    before(src, "template<int K2, int N>\n__device__ void exl3_dequant_stage(const DqMat& M, int kb, int nb) {",
           """template<int N>
__device__ __forceinline__ constexpr int dq_row(int r) {
    if constexpr (!N) return r;
    return (r & ~30) | ((r & 6) << 2) | ((r & 24) >> 2);
}
// This permutation is additive on disjoint row bits. The second pass
// acts independently on every physical row. Only the row-crossing
// butterflies need to translate their logical rows back.
static_assert(kDqRow == 129 && kDqT == 512);
""")
    edit(src, "#pragma unroll 1\n        for (int j = warp;", """        constexpr int decode_passes = N ? 4 : 1;
#pragma unroll decode_passes
        for (int j = warp;""")
    edit(src, "(16 * n8 + (lane >> 2)) * kDqRow", "dq_row<N>(16 * n8 + (lane >> 2)) * kDqRow")
    edit(src, "(i >> 1) * 8 * kDqRow", "(i >> 1) * dq_row<N>(8) * kDqRow")
    edit(src, "(t >> 5) * 8 * kDqRow", "dq_row<N>((t >> 5) * 8) * kDqRow")
    for prefix, suffix in (("v[m] = ", ";"), ("", " = v[m];")):
        edit(src, prefix + "e[(m & 7) * kDqRow + (m >> 3) * 32]" + suffix,
             prefix + "e[dq_row<N>(m & 7) * kDqRow + (m >> 3) * 32]" + suffix)
    edit(src, "sm[(8 * m + j) * kDqRow + k]", "sm[dq_row<N>(8 * m + j) * kDqRow + k]")
    edit(src, "sm[(kDqHalf + 8 * m + j) * kDqRow + k]",
         "sm[(kDqHalf + dq_row<N>(8 * m + j)) * kDqRow + k]")


def patch_qwen_stream(source):
    p = source / "src/models/qwen4exp/prefill"
    # compute_fp16 enqueues a complete run on dq_s before the first
    # expert's GEMMs. All consumers use cs in order. One event at the
    # head covers the run. Each slot still has its own release event.
    fp = p / "expert_fp16.cpp"
    edit(fp, "                    cudaEventRecord(m.dq_done[qi], m.dq_s);",
         """                    if (i == 0 && (cudaEventRecord(m.dq_done[qi], m.dq_s) != cudaSuccess ||
                                   cudaStreamWaitEvent(m.cs, m.dq_done[qi], 0) != cudaSuccess)) return false;""")
    edit(fp, "    if (m.dq_live) cudaStreamWaitEvent(m.cs, m.dq_done[q], 0);   // this slot's fp16 weights are made",
         "    // The first expert in a run already joined the dequantizer stream.")

    # Only in-place MMQ defers every read until point_group. All regular
    # staging copies run in walk order on m.copy, after this layer's
    # prefetches. Prefetch slots start at STAGE and ascend in copy order
    # (not walk order). A circular regular slot number conveys no order.
    flags = p / "experts.hpp"
    before(flags, "    mmq::GatherGroup gg;",
           """    bool join_group() const {
        return in_place && !mx8_l && !m.ring_peer && !m.remote_res && !m.tp_sync;
    }""")
    edit(p / "expert_stream.cpp", "if (!experts.chunk.wait_copy(stage_of[j]))",
         "if (!join_group() && !experts.chunk.wait_copy(stage_of[j]))")
    before(p / "expert_mmq.cpp", "        mmq::point_group(gg, f.up_off, f.down_off, ptrs, m.cs, f.tail ? f.bytes - f.tail : 0,",
           """        if (gg_nslots && join_group()) {
            int last = gg_slots[0];
            for (int i = 1; i < gg_nslots; ++i) {
                const int s = gg_slots[i];
                if (s < STAGE || (last >= STAGE && s > last)) last = s;
            }
            if (!experts.chunk.wait_copy(last)) return false;
        }""")
    # A slow pageable copy in the following group must not hold up
    # launching an already staged group. Pinned lookahead stays enabled.
    edit(p / "expert_stream.cpp", "            while (staged < order.size() && staged <= j + lookahead) {",
         """            const size_t end = (j / MMQ_GROUP + 1) * MMQ_GROUP;
            while (staged < order.size() && staged <= j + lookahead) {
                if (staged >= end && job_of[staged] >= 0 && join_group()) break;""")


def patch_ds4_low(source):
    p = source / "engine/src/dsv41"
    pool = p / "ds4_pool.hpp"
    cu = p / "ds4_model.cu"
    # A job can finish between flow_pump() and the wait. The notifier
    # decrements left before locking done_mu_. Check under that same lock
    # so an already completed read never needs a subsequent notification.
    edit(pool, """    void wait_any(int us) {
        std::unique_lock<std::mutex> lk(done_mu_);""",
         """    void wait_any(int us, const std::atomic<int>* pending = nullptr) {
        std::unique_lock<std::mutex> lk(done_mu_);
        if (pending && pending->load(std::memory_order_acquire) == 0) return;""")
    edit(cu, "if (c.n_read > c.n_dma) c.io->wait_any(500);",
         "if (c.n_read > c.n_dma) c.io->wait_any(500, &fit(c, c.n_dma).left);")

    # The prompt already fetched these expert matrices. Keep hot ones in
    # spare native store slots, without a second read or a new cache.
    # A queued upload may still borrow a pointer into another store slot.
    # This path must never evict any existing slot.
    store = p / "ds4_store.hpp"
    edit(store, "uint8_t* put_begin(int layer, int e) {",
         "uint8_t* put_begin(int layer, int e, bool from_prompt = false) {")
    # Leave at least half the store for normal decode demand. Do not
    # grow past this share even when the native allocation chunk is large.
    edit(store, "        const int s = take_slot(false);",
         """        if (from_prompt && nalloc_ > nmax_ / 2) return nullptr;
        const int s = take_slot(false, from_prompt);""")
    edit(store, "    int take_slot(bool demand) {",
         "    int take_slot(bool demand, bool free_only = false) {")
    edit(store, "        if (grow()) return take_slot(demand);",
         """        if (free_only && nalloc_ + kChunk > nmax_ / 2) return -1;
        if (grow()) return take_slot(demand, free_only);
        if (free_only) return -1;""")
    before(cu, "        int64_t after = -1;                            // (layer-major)",
           "        bool retain = false;")
    # Only known picks from this chunk. Skip guesses, existing layer-cache
    # copies, direct rings and host-resident weights. Use the routing
    # density of the current layer rather than a device or prompt preset.
    edit(cu, "            if (v >= l.pv_n + c.n_spec && b[(size_t) v + 1] > b[(size_t) v]) flow_push(c, l, mi, k, e, v);",
         """            if (v < l.pv_n + c.n_spec) continue;
            const int hits = b[(size_t) v + 1] - b[(size_t) v];
            if (hits <= 0) continue;
            flow_push(c, l, mi, k, e, v);
            auto& it = c.items.back();
            if (hits > 1 && store && devs.size() == 1 && l.nm == 1 && !c.direct && !c.lm &&
                it.stage >= 0 && !it.ram && !it.keep && !store->gpu_mapped() && !store_bg.joinable() &&
                (int64_t) hits * l.n_exp >= (int64_t) fl_rows(c, k, il) * l.k_exp)
                it.retain = true;""")
    # Copy only after the three reads succeeded. The staging buffer cannot
    # be recycled until n_dma advances. Publish the whole immutable blob.
    before(cu, "            c.stream_bytes += (double) unit(l);\n            ++c.n_dma;\n        }\n        return true;",
           """            if (it.retain) {
                if (uint8_t* saved = store->put_begin(it.il, it.e, true)) {
                    for (int part = 0; part < 3; ++part)
                        std::memcpy(saved + lay.trellis[part], it.src[part], mx_part_bytes(l, part));
                    store->put_done(it.il, it.e, true);
                }
            }""")

    ds = p / "ds4_main.cpp"
    # Strong greedy matches can consume more than four proposals in a
    # single native verification. No speculative state across requests.
    edit(ds, "int tok, int room, std::vector<int>& out) {",
         "int tok, int room, std::vector<int>& out, int verify_rows) {")
    edit(ds, "                    const int avail = std::min(cap, n - 1 - pos);",
         """                    int width = cap;
                    if (L == 10 && verify_rows > cap + 1 && n - 1 - pos > cap) {
                        const int limit = std::min({verify_rows - 1, room - 1, n - 1 - pos});
                        // Offer no more new tokens than this exact match
                        // supports. Never copy past already committed rows.
                        int matched = L;
                        while (matched < limit && matched <= pos &&
                               hist[(size_t) (pos - matched)] == hist[(size_t) (n - matched)]) ++matched;
                        width = std::min(matched, limit);
                    }
                    const int avail = std::min(width, n - 1 - pos);""")
    edit(ds, "        if (g_suffix.propose(m.tokens(), tok, room, sdrafts)) {",
         """        const int rows = stops && m.draft_block() == 0 && m.is_tight_vram() ? m.verify_max() : 0;
        if (g_suffix.propose(m.tokens(), tok, room, sdrafts, rows)) {""")


def patch_basalt_json(serve):
    """Extend only the staged standard Basalt server, before component hashing."""
    # The native schema converter accepts a top-level array. Keep object
    # mode unchanged. Bare text must never be guessed to be structured.
    edit(serve / "api/structured.py",
         '''    if spec["schema"].get("type") != "object":
        raise ValueError("response_format schema must have type object at its root")''',
         '''    root_type = spec["schema"].get("type")
    if root_type != "object" and not (root_type == "array" and spec.get("strict") is True):
        raise ValueError("response_format needs an object root or a strict array root")''')
    # check_format has validated the envelope and all local references.
    # Without grammar support grammar_for would return None, losing strictness.
    before(serve / "service_load.py", "        if unenforced(self.grammar, response_format):",
           '''        if (not self.grammar_engine and isinstance(response_format, dict)
                and response_format.get("type") == "json_schema"
                and response_format["json_schema"]["schema"].get("type") == "array"):
            raise ValueError("A strict JSON array requires native grammar support")''')


def patch_basalt(source):
    patch_stq_pair(source)
    patch_qwen_stream(source)
    patch_muse_stq(source)
    patch_deepseek_prefill(source)
    patch_basalt_drafts(source)
    b = source / "src/program/serve"
    # After emitting the first token, the desktop service runs the remaining
    # decode rounds through slot_window_begin, including with just one slot.
    include(b, "basalt_lookup.hpp")
    before(b / "slot_window.cpp", '#include "slot_window.hpp"', '#include "basalt_lookup.hpp"')
    edit(b / "slot_window.cpp", "                    w.T = std::min(pk.t, lookup);",
         """                    w.T = std::min(pk.t, lookup);
                    if (o.arch == "deepseek41" && o.batch == 1 && lone_round && greedy &&
                        !constrained && !sl.script_guard.on && sl.bias.empty() && !is_tree &&
                        !w.cost_planned && !o.reproducible) {
                        w.T = idletoken::deepseek::lookup_rows(*bpolicy, w.T, w.match,
                            sl.sbuf.data(), k, o.eos_ids, available, sl.n_dr == 0);
                    }""")
    include(b, "owner_cache.hpp")
    include(b, "basalt.inc")
    include(source / "include/basalt/core", "basalt_snapshot.hpp")
    snapshot = '#include "basalt/core/basalt_snapshot.hpp"'
    before(b / "session_write.cpp", '#include "card_kv.hpp"', snapshot)
    before(b / "runtime.cpp", '#include "basalt/core/on_device.hpp"', snapshot)
    before(b / "runtime.cpp", "    std::memcpy(c.state_a.data(), rs.head.data(), rs.head.size());",
           "    idletoken::prepare_checkpoint(c.state_a.data(), c.state_a.size(), rs.head.size());")
    # A sliding window can be much smaller than running_bytes(). Only touch
    # the actual live range, skipping the already prepared fixed-size path.
    edit(b / "session_write.cpp", "    to.resize(rs.bytes());",
         "    const bool fresh = to.empty();\n"
         "    to.resize(rs.bytes());\n"
         "    if (fresh) idletoken::prepare_checkpoint(to.data(), to.size(), rs.head.size());")
    # Muse stores the window in the running state. Only global layers have
    # separate K/V rows. Prepare all their destinations before the first DMA.
    muse = source / "src/models/museglimmer/session_state.cpp"
    before(muse, '#include "models/museglimmer/session_internal.hpp"', snapshot)
    edit(muse, "    kv.clear();", """    kv.clear();
    const bool prepare = idletoken::prepare_host_pages();
    size_t next = 0;
    if (prepare) {
        const size_t bytes = (size_t) positions * cell_bytes();
        for (int l = 0; l < g_.n_layers; ++l) {
            if (g_.swa[(size_t) l]) continue;
            auto& dest = kv.emplace_back();
            dest.k.resize(bytes);
            dest.v.resize(bytes);
        }
    }""")
    edit(muse, "        core::ConversationKv k;",
         "        auto& k = prepare ? kv[next++] : kv.emplace_back();")
    edit(muse, "        k.k.resize_for_overwrite(run);\n        k.v.resize_for_overwrite(run);",
         "        if (!prepare) {\n"
         "            k.k.resize_for_overwrite(run);\n"
         "            k.v.resize_for_overwrite(run);\n"
         "        }")
    edit(muse, "        kv.push_back(std::move(k));\n    }\n    return {};",
         "    }\n    return {};  // K/V rows were allocated in place.")
    # The MTP draft is saved after the main layers. Give it fresh storage
    # from the same plan. It never receives prefix credit or retained cells.
    slots = source / "src/models/qwen4exp/serve/slots.cpp"
    before(slots, '#include "admission.hpp"', snapshot)
    edit(slots, "    // The draft snapshot is saved afresh without the warm pool: count its bytes, never credit warm segments.",
         "    // The solo draft can take empty segments. Always copy its full payload.")
    edit(slots, "conversation_kv_bytes(mtp.kv_state(), mg, positions, false);",
         "conversation_kv_bytes(mtp.kv_state(), mg, positions, false, nullptr,\n"
         "        segments && !batch_spec && idletoken::prepare_host_pages() ? segments : nullptr);")
    edit(slots, "conversation_kv_save(kv.back(), mtp.kv_state(), mg, positions, false, e))",
         "conversation_kv_save(kv.back(), mtp.kv_state(), mg, positions, false, e,\n"
         "                            0, nullptr, pool && idletoken::prepare_host_pages() ? pool : nullptr))")
    before(b / "state.hpp", "    virtual int init_before_input()",
           "    virtual bool owner_exchange() { return false; }")
    before(b / "session_runtime.hpp", "namespace basalt::program::serve {", '#include "owner_cache.hpp"')
    before(b / "session_runtime.hpp", "    int init_before_input() override;",
           "    idletoken::OwnerCache<basalt::core::SavedConversation> owner_bank;\n"
           "    bool owner_exchange() override;")
    before(b / "session_write.cpp", "}  // namespace basalt::program::serve", '#include "basalt.inc"')
    before(b / "commands.cpp", '    if (line == "CACHE CLEAR")',
           '    if (line.rfind("ITKV1 ", 0) == 0) return owner_exchange() ? Flow::next : Flow::error;')


def patch_strata_drafts(s):
    include(s, "draft_window.hpp")
    header = '#include "../draft_window.hpp"'
    main = s / "program/generate.cpp"
    before(main, '#include "strata/spec/draft_policy.hpp"', header)
    # Apply the limit before staging the verifier, not just to the commit.
    before(main, "                int T_mtp = T;", """                if (T > 1 && !first_window && !merged && !batch_direct_slot &&
                    req_sp.greedy && req_temperature <= 0.0f && !srv_round_tree &&
                    !req_mask && !gated_proposal && !win_forced && !span.width &&
                    !hold_on && req_bias.empty() && fol == nullptr && !chain_n && !sfx_pad &&
                    !(use_mtp && !req_df2 && active_mtp().prob())) {
                    const auto* ids = from_sfx ? sbuf.data() : drafts.data();
                    T = idletoken::linear_rows_until(T, ids, cap_now() - produced_n, o.eos_ids);
                }""")

    ds = s / "dsv41/ds4_main.cpp"
    before(ds, '#include "ds4_model.hpp"', header)
    edit(ds, "int& accepted, std::string& err, float cum_min = -1.0f) {",
         "int& accepted, std::string& err, float cum_min = -1.0f, const std::vector<int>* stops = nullptr) {")
    for req in ("r", "a.r"):
        edit(ds, f"off, acc, err, {req}.cum)) {{", f"off, acc, err, {req}.cum, &eos)) {{")
    before(ds, "            drafts.resize((size_t) keep);",
           """            if (stops && temperature <= 0.0f)
                keep = idletoken::linear_rows_until(keep + 1, drafts.data(), room, *stops) - 1;""")
    proposal = "        if (g_suffix.propose(m.tokens(), tok, room, sdrafts)) {"
    edit(ds, proposal, proposal + """
            if (stops)
                sdrafts.resize(idletoken::linear_rows_until((int) sdrafts.size() + 1, sdrafts.data(), room, *stops) - 1);""")

    muse = s / "glimmer/glimmer_engine.cu"
    before(muse, '#include "glimmer_engine.hpp"', header)
    before(muse, "    auto emit_one_width1 = [&](bool capture_taps) -> bool {",
           """    const bool host_tile = greedy_fast && use_dflash && impl_->model.selector_on_host &&
        impl_->host_selector.ready() && !impl_->has_cpu_ffn && impl_->model.num_gpus == 1 &&
        !impl_->paged_batch_active && !impl_->prof_ops_active && impl_->allow_tc16(impl_->ws[0]) &&
        impl_->draft_offer_k + 1 == Impl::kMaxDraft && impl_->model.df_cfg.block_size == Impl::kMaxDraft;
    auto live_rows = [&](int rows, const int32_t* drafts, int left) {
        return idletoken::linear_rows(rows, drafts, left,
            [&](int32_t id) { return id == cfg.eos_id || id == cfg.eot_id; });
    };
    auto bound_window = [&](std::vector<int32_t>& ids, int left) {
        if (!greedy_fast || impl_->paged_batch_active || ids.size() < 2) return;
        const int rows = live_rows(static_cast<int>(ids.size()), ids.data() + 1, left);
        if (rows >= static_cast<int>(ids.size())) return;
        // On a host-selected chain the unfused target also accepts exact
        // widths. Keep the live tail in one pass instead of rounding e.g.
        // 15 down to 8 and doing more full target passes for 4, 2 and 1.
        if (host_tile && rows <= Impl::kMaxDraft) {
            ids.resize(rows);
            return;
        }
        // Only native width buckets have reusable CUDA graphs.
        const bool graphs = impl_->model.num_gpus == 1 && !impl_->has_cpu_ffn && !impl_->prof_ops_active;
        ids.resize(graphs ? SuffixDrafter::adaptive_width(rows, rows) : rows);
    };""")
    # An unconfirmed, minimum-length prompt match ending mid-proposal is
    # a poor reason to leave an already resident DFlash device loop.
    # A productive device burst has just validated almost a full block per
    # pass. If an unlocked lookup would pad a full block or more, let the
    # device try one additional block and immediately reconsider the lookup.
    edit(muse, "        int suffix_miss_streak = 0;",
         "        int suffix_miss_streak = 0;\n        bool dense_burst = false;")
    edit(muse, "                    cs.max_rounds = suffix_active ? ((suffix_miss_streak >= 2) ? 12 : 4) : 0;",
         "                    cs.max_rounds = extend_once ? 1 : (suffix_active ? ((suffix_miss_streak >= 2) ? 12 : 4) : 0);")
    before(muse, "                        stats.drafts_offered += cs.offered_total;",
           """                        dense_burst = !extend_once && cs.rounds > 0 && impl_->greedy_tree() &&
                            cs.accepted_total + cs.rounds >= cs.offered_total;""")
    before(muse, "            if (sp.can_wide64() && rem_gen >= 24 && pos + 64 <= impl_->max_ctx && max_allowed_width >= 64) {\n"
           "                // Wide-64 linear suffix fast path (skips DFlash-2 draft; syncs DFlash-2 taps after verify).",
           """            const bool extend_once = dense_burst && can_cond_loop && impl_->cond_loop.ready() &&
                rem_gen >= 24 && max_allowed_width >= 64 && sp.has_draft() && sp.can_wide64() && !sp.from_cursor &&
                sp.draft_len + 1 <= 64 - condloop::kBlockSize && sp.matched_ctx_len < condloop::kBlockSize;
            dense_burst = false;
            if (extend_once) sp = {};
            if (can_cond_loop && impl_->cond_loop.ready() && rem_gen >= condloop::kBlockSize &&
                sp.has_draft() && !sp.from_cursor && !sp.from_gen && sp.matched_ctx_len == SuffixDrafter::kMinMatch &&
                live_rows(sp.draft_len + 1, sp.draft_tokens.data(), rem_gen) < std::min(sp.width, sp.draft_len + 1))
                sp = {};""")
    before(muse, "            const int W = static_cast<int>(draft_ids.size());",
           """            if (host_tile && from_suffix && draft_ids.size() > Impl::kMaxDraft) {
                // Avoid multi-tile verification of repeated padding or a
                // short, unconfirmed match. Re-evaluate after the commit.
                const bool probe = !sp.from_cursor && !sp.from_gen && sp.matched_ctx_len < Impl::kMaxDraft;
                const int limit = probe ? Impl::kMaxDraft : static_cast<int>(draft_ids.size());
                const int available = std::min(sp.draft_len + 1, limit);
                draft_ids.resize(available <= Impl::kMaxDraft ? available :
                    SuffixDrafter::adaptive_width(available, limit));
            }
            bound_window(draft_ids, rem_gen);
            if (draft_ids.size() == 1) {
                if (!emit_one_width1(/*capture_taps=*/true)) break;
                continue;
            }""")
    before(muse, "            ++stats.suffix_rounds;\n            impl_->ensure_kv_mapped(pos + W);",
           """            bound_window(draft_ids, rem_gen);
            W = static_cast<int>(draft_ids.size());
            if (W == 1) {
                if (!emit_one_width1(/*capture_taps=*/false)) break;
                continue;
            }""")


def patch_glimmer_tree(g):
    """Keep the 16-row greedy CUDA loop. Only its proposal and verification change."""
    def section(path, start, end, changes):
        code = path.read_text(encoding="utf-8")
        a = code.index(start)
        b = code.index(end, a + len(start))
        original = code[a:b]
        updated = original
        for old, new in changes:
            if updated.count(old) != 1:
                raise ValueError(f"Review Muse tree hook: {path.name}: {old}")
            updated = updated.replace(old, new)
        edit(path, original, updated)

    include(g, "glimmer_tree.cuh")
    engine = g / "glimmer_engine.cu"
    before(engine, "namespace strata::glimmer {", '#include "glimmer_tree.cuh"\n')
    # RoPE and SWA use logical depth. KV stores remain physical. Original calls (including draft tap ingest) pass no layout.
    section(g / "glimmer_kernels.cuh", "__global__ void k_qk_norm_rope_kv(", "\n}", [
        ("bool interleaved_rope = true)", "bool interleaved_rope = true, const int* tree = nullptr)"),
        ("rope_sincos(pos0 + row,", "rope_sincos(pos0 + (tree ? tree[row] : row),"),
    ])
    tc = g / "glimmer_flash_attn_tc.cuh"
    # Keep each path in the ordinary linear split-K order. A physical
    # sibling gap must never move a key to another softmax reduction lane.
    section(tc, "template <int KV_FMT>\n__device__ __forceinline__ void split_load_kv_tile(",
            "\n#else", [
        ("template <int KV_FMT>", "template <int KV_FMT, bool Branched = false>"),
        ("int kv_mask, int tid)", "int kv_mask, int tid, const unsigned char* path = nullptr, int pos0 = 0)"),
        ("const int slot = sw_slot_fast(min_p0 + tile_lo + j, kv_cap, kv_mask);",
         """int key = min_p0 + tile_lo + j;
                if constexpr (Branched) {
                    if (key >= pos0) key = pos0 + (key - pos0 < 16 ? path[key - pos0] : 0);
                }
                const int slot = sw_slot_fast(key, kv_cap, kv_mask);"""),
    ])
    section(tc, "template <int KV_FMT, int kRowTile>\n__global__ void __launch_bounds__(128, 2) k_gqa16_splitk_tc(",
            "\n}", [
        ("int kRowTile>", "int kRowTile, bool Branched = false>"),
        ("int split_stride) {", "int split_stride, const int* tree = nullptr) {"),
        ("static_cast<int>(blockIdx.y) * kRowTile;", "static_cast<int>(blockIdx.y) * (Branched ? 1 : kRowTile);"),
        ("const int tile_r = min(kRowTile, T - row0);",
         """int tile_r = min(kRowTile, T - row0);
    const unsigned char* path = nullptr;
    int group = row0;
    if constexpr (Branched) {
        // Match the split boundaries this query gets as the first row
        // of a native 16-row verify, independent of prior accept counts.
        // Neighbours may share a tile only with the same lower bound
        // and split size. Their upper padding is causally masked.
        const auto joins = [&](int i) {
            if (i <= 0 || i >= T || tree[i] % kRowTile == 0 ||
                !(tree[16 + i] & (1 << (i - 1)))) return false;
            const int pos = pos0 + tree[i];
            return (sw_win <= 0 || pos + 1 <= sw_win) && (pos + kRowTile - 1) % num_splits != 0;
        };
        if (joins(row0)) return;
        group = tree[row0];
        tile_r = 1;
        while (tile_r < kRowTile && joins(row0 + tile_r)) ++tile_r;
        path = reinterpret_cast<const unsigned char*>(tree + 32) + 16 * (row0 + tile_r - 1);
    }"""),
        ("pos0 + row0 + 1", "pos0 + group + 1"),
        ("pos0 + row0 + tile_r", "pos0 + group + (Branched ? kRowTile : tile_r)"),
        ("pos0 + row + 1", "pos0 + (Branched && compute ? tree[row] : row) + 1"),
        ("split_load_kv_tile<KV_FMT>(sm.k[0]", "split_load_kv_tile<KV_FMT, Branched>(sm.k[0]"),
        ("split_load_kv_tile<KV_FMT>(sm.k[nxt]", "split_load_kv_tile<KV_FMT, Branched>(sm.k[nxt]"),
        ("min_p0, sp_start, sp_end, kv_cap, kv_mask, tid);",
         "min_p0, sp_start, sp_end, kv_cap, kv_mask, tid, path, pos0);"),
        ("min_p0, tile + kSplitTile, sp_end, kv_cap, kv_mask, tid);",
         "min_p0, tile + kSplitTile, sp_end, kv_cap, kv_mask, tid, path, pos0);"),
    ])
    section(tc, "inline bool launch_gqa16_splitk_tc(", "\n}", [
        ("int split_stride = 0)", "int split_stride = 0, const int* tree = nullptr)"),
        ("    if (T == 1) {", """    if (tree) {
        if (kv_fmt != kKvFp16 || T != 16 || !causal) return false;
        detail::k_gqa16_splitk_tc<kKvFp16, 4, true><<<dim3(n_kv, T, num_splits), 128, 0, stream>>>(
            q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap,
            causal, scale, num_splits, eff_stride, tree);
        return true;
    }
    if (T == 1) {"""),
    ])
    section(engine, "    void run_solo_attention(", "\n    }", [
        ("bool kv_stacked, float attn_scale)", "bool kv_stacked, float attn_scale, const int* tree)"),
        ("w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,\n"
         "                        cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);",
         "w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,\n"
         "                        cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, true, tree);"),
        ("sw_win, kv_cap, true, attn_scale, splits, w.sm_major, w.stream))",
         "sw_win, kv_cap, true, attn_scale, splits, w.sm_major, w.stream, 0, tree))"),
        ("\n        switch (lkv) {", '\n        if (tree) throw std::runtime_error("Muse tree attention unavailable");\n'
                                    '        switch (lkv) {'),
    ])
    edit(engine, "void forward_target_body(int T, LogitMode logit_mode, bool capture_taps)",
         "void forward_target_body(int T, LogitMode logit_mode, bool capture_taps, const int* tree = nullptr)")
    solo = "run_solo_attention(w, l, lw, T, use_rope, sw_win, kv_cap, lkv, lfmt, kv_stacked, attn_scale"
    edit(engine, solo + ");", solo + ", tree);")
    before(engine, "    void target_verify16_body_gpu() {", """    // Called only when capturing or warming the single-device greedy loop.
    branch16::Tree* greedy_tree() {
        const auto& c = model.cfg;
        auto& w = ws[0];
        if (model.num_gpus != 1 || model.draft_device != 0 || paged_batch_active ||
            !use_kv_split || !w.kv_part_o || !fatc::available(w.sm_major, w.sm_minor) ||
            kv_splits_t16 < 1 || kv_splits_t16 > 96 || !w.df_cand_q || !w.df_cand_cnt ||
            c.n_kv != 2 || c.n_head != 32 || c.head_dim != 128 || c.n_embd % 4 ||
            c.n_layers < 1 || c.n_layers > 64 || model.df_cfg.selector_rank != 256 ||
            global_kv_mode != KvMode::Fp16 || swa_kv_mode != KvMode::Fp16 ||
            (target_swa_ring_cap > 0 && target_swa_ring_cap < max_ctx &&
             target_swa_ring_cap < target_sw_win + 16)) return nullptr;
        for (int l = 0; l < c.n_layers; ++l) {
            const auto& kv = model.layers[l].wkv;
            if ((kv.d_ptr && kv.n_out == 2 * c.n_kv * c.head_dim) ||
                !w.cache_k[l] || !w.cache_v[l]) return nullptr;
        }
        return reinterpret_cast<branch16::Tree*>(w.df_cand_q);
    }
""")
    edit(engine, "        forward_target_body(kMaxDraft, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);",
         """        auto* tree = greedy_tree();
        forward_target_body(kMaxDraft, LogitMode::AllGreedyArgmax, true, tree ? tree->layout : nullptr);
        if (tree) {
            const auto& c = model.cfg;
            branch16::Slots slots{};
            for (int l = 0; l < c.n_layers; ++l) {
                slots.k[l] = reinterpret_cast<uint4*>(w.cache_k[l]);
                slots.v[l] = reinterpret_cast<uint4*>(w.cache_v[l]);
                slots.ring[l] = c.sw_pattern[l] ? target_swa_ring_cap : 0;
            }
            const int stride = 5 * c.n_embd / 4;
            branch16::select_path<<<1, 1, 0, w.stream>>>(tree, w.df_ids, w.argmax_ids);
            branch16::compact<<<2 * c.n_layers + (stride + 127) / 128, 128, 0, w.stream>>>(
                tree, w.d_pos, slots, c.n_layers, reinterpret_cast<uint4*>(w.taps), stride);
        }""")
    edit(engine, "void draft_propose_body_gpu(DeviceWorkspace& w, bool gpu_anchor_emb, bool gpu_sel_in_graph)",
         "void draft_propose_body_gpu(DeviceWorkspace& w, bool gpu_anchor_emb, bool gpu_sel_in_graph, "
         "branch16::Tree* tree = nullptr)")
    edit(engine, "        if (gpu_sel_in_graph) {\n            kernels::launch_dflash_selector_chain15(",
         """        if (tree) {
            branch16::propose<<<1, 512, 0, w.stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
                reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
                w.df_cands, w.df_cand_cnt, w.df_gate, w.df_ids, tree, w.df_anchor,
                cfg.vocab_size, cfg.eos_id, cfg.eot_id);
        } else if (gpu_sel_in_graph) {
            kernels::launch_dflash_selector_chain15(""")
    call = "draft_propose_body_gpu(tw, /*gpu_anchor_emb=*/true, /*gpu_sel_in_graph=*/true);"
    for indent, scope in ((12, ""), (16, ""), (24, "impl_->")):
        prefix = "\n" + " " * indent + scope
        edit(engine, prefix + call, prefix + "draft_propose_body_gpu(tw, true, true, " + scope + "greedy_tree());")


def patch_strata(source):
    s = source / "engine/src"
    patch_strata_drafts(s)
    patch_ds4_low(source)
    patch_glimmer_tree(s / "glimmer")
    include(s, "owner_cache.hpp")
    include(s / "program", "strata.inc")
    # Keep the native slot and file-cache callers unchanged. This opt-in is
    # only for fresh single-owner snapshots, never retained prefix buffers.
    header = source / "engine/include/strata/core/conversation_snapshot.hpp"
    state = s / "core/conversation_state.cpp"
    include(s / "core", "strata_snapshot.inc")
    edit(header, "std::vector<ConversationCheckpoint>* moved = nullptr);",
         "std::vector<ConversationCheckpoint>* moved = nullptr, bool owner_snapshot = false);")
    edit(state, "std::vector<ConversationCheckpoint>* moved) {",
         "std::vector<ConversationCheckpoint>* moved, bool owner_snapshot) {\n"
         "    if (owner_snapshot && (!reuse.kv.empty() || reuse.unchanged_tokens != 0))\n"
         '        return fail(error, "owner snapshots require fresh K/V");')
    before(state, "    // STRATA_PARK_ASYNC / STRATA_PARK_VRAM_MIB: size the VRAM stage by device-resident bytes only.",
           '#include "strata_snapshot.inc"')
    main = s / "program/generate.cpp"
    before(main, '        strata::core::ConversationCache conversations(',
           '        idletoken::OwnerCache<strata::core::SavedConversation> owner_bank;')
    before(main, '            if (line.rfind("SAVE ", 0) == 0', '#include "strata.inc"')
    first = next(line for line in main.read_text(encoding="utf-8").splitlines() if line.startswith("#include "))
    before(main, first, '#include "../owner_cache.hpp"')

    d = s / "dsv41"
    include(d, "dsv41.inc")
    before(d / "ds4_main.cpp", '#include "ds4_model.hpp"', '#include "../owner_cache.hpp"')
    before(d / "ds4_main.cpp", "    const bool multi = m.seq_count() > 1;",
           "    struct OwnerImage { int64_t n; std::vector<uint8_t> data; };\n"
           "    idletoken::OwnerCache<OwnerImage> owner_bank;")
    before(d / "ds4_main.cpp", '        const bool geni = line.rfind("GENI ", 0) == 0;', '#include "dsv41.inc"')
    before(d / "ds4_model.hpp", '    uint64_t slot_save(', "    size_t owner_bytes() const;")
    before(d / "ds4_model.cu", 'uint64_t Model::slot_save(',
           'size_t Model::owner_bytes() const { return p_->slot_bytes(); }')

    g = s / "glimmer"
    include(g, "glimmer.inc")
    before(g / "glimmer_engine.hpp", "    void invalidate_cache();",
           "    bool owner_exchange(const std::string& line);")
    before(g / "glimmer_engine.cu", '#include "glimmer_engine.hpp"', '#include "../owner_cache.hpp"')
    before(g / "glimmer_engine.cu", "    void invalidate_cache() {", '#include "glimmer.inc"')
    before(g / "glimmer_engine.cu", "void GlimmerEngine::invalidate_cache() {",
           "bool GlimmerEngine::owner_exchange(const std::string& line) { return impl_->owner_exchange(line); }")
    before(g / "glimmer_main.cpp", '        if (line.rfind("BSTOP ", 0) == 0)',
           '        if (line.rfind("ITKV1 ", 0) == 0) {\n'
           '            if (batch_busy || !engine.owner_exchange(line)) return 1;\n'
           '            continue;\n        }')


def patch_strata_arm(source):
    # GCC 13 can emit '.arch armv8-a+dotprod' for the short target
    # attribute. Ubuntu 22.04's assembler rejects sdot in that mode.
    # Select the upstream full spelling for those two functions only.
    # The generic TU stays at the ARMv8-A floor and retains getauxval.
    edit(source / "engine/src/quant/sk_codecs.cpp",
         "#elif !defined(__clang__) && __GNUC__ < 12\n// GCC 11",
         "#elif !defined(__clang__)\n// GCC 11")


def patch_windows_cuda(source):
    # The CUDA 13 pack for Windows doesn't require a separate cudart DLL.
    # CUDA_RUNTIME_LIBRARY alone cannot override an explicit import.
    root = source / "engine"
    edit(root / "cmake/backends/cuda.cmake", "set(_strata_gpu_runtime_target CUDA::cudart)",
         "set(_strata_gpu_runtime_target CUDA::cudart_static)")
    edit(root / "src/dsv41/CMakeLists.txt", "set(_dsv41_gpu_runtime CUDA::cudart)",
         "set(_dsv41_gpu_runtime CUDA::cudart_static)")
    glimmer = root / "src/glimmer/CMakeLists.txt"
    edit(glimmer, "    CUDA::cudart\n", "    CUDA::cudart_static\n")
    edit(glimmer, "strata-glimmer PROPERTIES CUDA_RUNTIME_LIBRARY Shared",
         "strata-glimmer PROPERTIES CUDA_RUNTIME_LIBRARY Static")


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


PROGRAMS = ("basalt", "qwen", "flash", "muse", "deepseek")
RECIPE = ("build.py", "owner_cache.hpp", "basalt.inc", "basalt_snapshot.hpp", "basalt_deepseek.hpp", "basalt_lookup.hpp",
          "draft_window.hpp", "basalt_tree.hpp", "muse_stq_epilogue.inc",
          "strata.inc", "strata_snapshot.inc", "glimmer.inc", "glimmer_tree.cuh", "dsv41.inc")


def recipe_digest(target):
    h = hashlib.sha256()
    for name in RECIPE:
        h.update(name.encode() + b"\0")
        h.update(hashlib.sha256((HERE / name).read_bytes()).digest())
    if target.startswith("linux-"):
        import build_linux_ports
        h.update(b"build_linux_ports.py\0")
        h.update(hashlib.sha256(Path(build_linux_ports.__file__).read_bytes()).digest())
    return h.hexdigest()


def receipt(native, target, component, program):
    """Write within the component's authenticated file set, after PE stamping."""
    if component not in PROGRAMS or program.is_symlink() or not program.is_file():
        raise ValueError("Unexpected owner program")
    digest = file_digest(program)
    row = dict(protocol="ITKV1", component=component, target=target, recipeSha256=recipe_digest(target),
               programSha256=digest, sourceSha256=BASALT_SOURCE["sha256"] if component == "basalt" else STRATA_SOURCE)
    folder = native / component
    # Preserve upstream metadata as provenance only. It describes the unmodified CLI.
    for name in ("BUILD.json", "engine-component.json"):
        original = folder / name
        if original.exists():
            original.rename(folder / ("upstream-" + name))
    path = folder / "owner-kv-v1.json"
    path.write_text(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n", encoding="ascii")
    return path


def toolchain(env):
    env = dict(env)
    home = os.environ.get("IDLETOKEN_CUDA13_ROOT")
    if not home:
        home = (os.environ.get("CUDA_PATH_V13_0") or os.environ.get("CUDA_PATH")
                if os.name == "nt" else "/usr/local/cuda")
    nvcc = Path(home or "") / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
    if not nvcc.is_file() or not re.search(r"release 13\.\d+,", subprocess.check_output([nvcc, "--version"], text=True)):
        raise ValueError("Select a CUDA 13 toolkit with IDLETOKEN_CUDA13_ROOT")
    nvcc = nvcc.resolve()
    env["CUDACXX"] = str(nvcc)
    env["CUDA_PATH"] = env["CUDAToolkit_ROOT"] = str(nvcc.parent.parent)
    env["PATH"] = str(nvcc.parent) + os.pathsep + env["PATH"]
    for command in ("cmake", "ninja"):
        if not shutil.which(command, path=env["PATH"]):
            raise ValueError("Missing desktop build tool: " + command)
    return env


def build(native, target, archives, programs, env, unpack):
    """Build the reviewed CUDA 13 single-slot programs, never on the client."""
    temp = native.parent / "owner"
    b, s = temp / "basalt", temp / "strata"
    for archive, src, expected in ((archives["basalt_source"], b, BASALT_SOURCE["sha256"]),
                                   (archives["source"], s, STRATA_SOURCE)):
        if file_digest(archive) != expected:
            raise ValueError("Unreviewed CUDA source")
        unpack(archive, src, lambda n: n.partition("/")[2])
    patch_basalt(b)
    patch_basalt_json(native / "basalt" / "serve")
    patch_strata(s)
    arm = target == "linux-arm64"
    win = target == "windows-x64"
    if arm:
        patch_strata_arm(s)
    if win:
        patch_windows_cuda(s)
    jobs = env.get("CMAKE_BUILD_PARALLEL_LEVEL") or "4"

    def compile_targets(source, name, arch, bins, options):
        out = temp / ("obj-" + name)
        flags = ["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=" + arch,
                 "-DCMAKE_CUDA_COMPILER=" + Path(env["CUDACXX"]).as_posix(),
                 "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"]
        if not win:
            from build_linux_ports import linux_options
            flags += linux_options(source, out)
            if name == "basalt":
                flags.append("-DBASALT_CUDA_RUNPATH=OFF")
        subprocess.run(["cmake", "-G", "Ninja", "-S", source, "-B", out, *flags, *options], env=env, check=True)
        subprocess.run(["cmake", "--build", out, "--parallel", jobs, "--target", *bins], env=env, check=True)
        for cli, component in bins.items():
            exe = (b / "bin" if component == "basalt" else out) / (cli + (".exe" if win else ""))
            dest = native / programs[component]
            if exe.is_symlink() or not exe.stat().st_size or dest.is_symlink() or not dest.is_file():
                raise ValueError("Unexpected CUDA build output")
            shutil.copyfile(exe, dest)
            dest.chmod(0o755)

    compile_targets(b, "basalt", "121" if arm else "120", {"basalt": "basalt"},
                    ["-DBASALT_PYTHON_ENV=OFF", "-DBUILD_TESTING=OFF"])
    archs = "121" if arm else "75-real;80-real;86-real;89-real;90-real;120"
    common = ["-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_NATIVE_EXPERTS=ON",
              "-DSTRATA_PORTABLE=ON", "-DSTRATA_BUILD_INKLING2=OFF", "-DSTRATA_BUILD_INKLING=OFF",
              "-DCMAKE_CUDA_RUNTIME_LIBRARY=" + ("Static" if win else "Shared")]
    compile_targets(s / "engine", "flash", archs, {"strata": "flash", "strata-glimmer": "muse",
                    "strata-dsv41": "deepseek"}, common + ["-DSTRATA_GEOMETRY=flash_next",
                    "-DSTRATA_BUILD_GLIMMER=ON", "-DSTRATA_BUILD_DSV41=ON"])
    compile_targets(s / "engine", "qwen", archs, {"strata": "qwen"}, common + ["-DSTRATA_GEOMETRY=q4_lite"])
