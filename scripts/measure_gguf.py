#!/usr/bin/env python3
"""Measure a remote GGUF's layer / shared weight bytes without downloading it.

`models/<id>.json` and the engine registry (src/common/model.c) both need
`layer_weight_bytes` and `shared_weight_bytes` per precision. Those numbers
drive the fit judgment, the split, and the capability table -- and they are NOT
guessable: on 2026-08-11 four of qwen3-8b's five variants turned out to be
round numbers somebody estimated, 0.4-0.6 GB high each, and one of them
(BF16) named a file that does not exist in the repo at all. Hence this script:
measuring is now cheaper than guessing.

How it works: a GGUF's whole tensor directory lives in the file header, so one
HTTP Range request for the first few MiB is enough to see every tensor's name
and offset. Sizes come from the gaps between consecutive offsets, and the last
tensor's size from the file size. Tensors named `blk.<N>.*` are per-layer
weights; everything else (embeddings, output head, norms) is shared.

    scripts/measure_gguf.py unsloth/Qwen3.5-4B-GGUF Q5_K_M Q6_K
    scripts/measure_gguf.py unsloth/Qwen3.5-4B-GGUF --all-files

Self-check: `layer + shared + data_start == file_size` must hold exactly. It is
not a sanity heuristic -- it is the whole reason the result can be trusted, so
a mismatch is a hard error rather than a warning.

Two traps this script exists to avoid (both cost an afternoon once):
  * Do NOT take the file size from `curl -I`: after the redirect to the CDN you
    get the Content-Length of the redirect body (a value like 1465), which makes
    the last tensor come out negative. The size comes from the HF API instead.
  * `resolve/main/<file>` is a 302 to the CDN, so the Range request must follow
    redirects.
"""
import argparse
import json
import os
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request

# `HF_ENDPOINT` is the same variable huggingface_hub itself honours, so a mirror
# already configured for other tooling works here with no extra setting. Needed
# because not every machine can reach huggingface.co directly, and hand-shipping
# headers to the ones that cannot is a step that silently goes stale. Trailing
# slashes are stripped so both spellings work.
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
HF_API = HF_ENDPOINT + "/api/models/{repo}?blobs=true"
HF_API_REV = HF_ENDPOINT + "/api/models/{repo}/revision/{revision}?blobs=true"
HF_FILE = HF_ENDPOINT + "/{repo}/resolve/{revision}/{name}"

# GGUF metadata value types, and how many bytes the fixed-width ones take.
FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
       6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
T_STRING, T_ARRAY = 8, 9


class Short(Exception):
    """The header ran past what we fetched; caller refetches a bigger prefix."""


class Reader:
    def __init__(self, buf):
        self.b, self.i = buf, 0

    def take(self, n):
        if self.i + n > len(self.b):
            raise Short()
        out = self.b[self.i : self.i + n]
        self.i += n
        return out

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        return self.take(self.u64()).decode("utf-8", "replace")

    def skip_value(self, t):
        if t in FIXED:
            self.take(FIXED[t])
        elif t == T_STRING:
            self.string()
        elif t == T_ARRAY:
            et, n = self.u32(), self.u64()
            if et in FIXED:
                self.take(FIXED[et] * n)  # bulk-skip; arrays here reach millions of entries
            else:
                for _ in range(n):
                    self.skip_value(et)
        else:
            raise ValueError(f"unknown GGUF value type {t}")

    def read_value(self, t, cap=128):
        """Same walk as skip_value, but keeps the value (arrays truncated to `cap`).

        Only --meta uses this. The 128-value cap is deliberate: architecture
        arrays such as DeepSeek V4's one compression ratio per layer are
        planning inputs and must be visible in full, while tokenizer arrays
        still contain hundreds of thousands of entries and remain summarized.
        The byte cursor must advance identically either
        way, so the two functions handle exactly the same type set: a value we
        can print but not skip (or vice versa) would desynchronise the reader
        and turn every later key into garbage.
        """
        if t in FMT:
            return struct.unpack(FMT[t], self.take(FIXED[t]))[0]
        if t == T_STRING:
            return self.string()
        if t == T_ARRAY:
            et, n = self.u32(), self.u64()
            if et in FIXED and n > cap:
                self.take(FIXED[et] * n)
                return f"<{n} values of type {et}>"
            head = []
            for i in range(n):
                v = self.read_value(et, cap)
                if i < cap:
                    head.append(v)
            return head if n <= cap else head + [f"... ({n} total)"]
        raise ValueError(f"unknown GGUF value type {t}")


class _Redirect308(urllib.request.HTTPRedirectHandler):
    """Follow 308 like 307.

    urllib grew 308 support in Python 3.11; 3.9 ships on the machines this runs
    on and raises HTTPError instead. hf-mirror.com answers the API path with a
    308, so without this the mirror looks like a hard failure rather than a
    redirect -- the third variant of the same "the redirect is the content"
    trap already recorded at the top of this file.
    """
    def http_error_308(self, req, fp, code, msg, headers):
        # Pass 307, not 308: 3.9's redirect_request() has an explicit allow-list
        # (301/302/303/307) and raises on anything else, so delegating with the
        # original code lands in the same rejection one frame deeper.
        return self.http_error_307(req, fp, 307, msg, headers)

    https_error_308 = http_error_308


_OPENER = urllib.request.build_opener(_Redirect308)


def http_get(url, byte_range=None):
    req = urllib.request.Request(url, headers={"User-Agent": "idletoken-measure/1"})
    if byte_range:
        req.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
    # Follows the 302/308 to the CDN and re-sends the Range header.
    with _OPENER.open(req, timeout=120) as r:
        return r.read()


def parse_header(buf, keep_kv=False):
    """-> (tensors[(name, dims, offset)], data_start, kv). Raises Short if buf is too small.

    `kv` is empty unless keep_kv: the measuring path never needed the metadata,
    and reading a 250k-entry tokenizer vocabulary to throw it away is pure cost.
    """
    r = Reader(buf)
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF file (bad magic)")
    r.u32()  # version
    n_tensors, n_kv = r.u64(), r.u64()
    alignment = 32
    kv = {}
    for _ in range(n_kv):
        key = r.string()
        t = r.u32()
        if key == "general.alignment":
            # Needed for data_start, so read it rather than skipping it.
            if t != 4:
                raise ValueError("general.alignment is not UINT32")
            alignment = r.u32()
            kv[key] = alignment
        elif keep_kv:
            kv[key] = r.read_value(t)
        else:
            r.skip_value(t)
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        n_dims = r.u32()
        dims = struct.unpack(f"<{n_dims}Q", r.take(8 * n_dims))
        r.u32()  # ggml type
        tensors.append((name, dims, r.u64()))
    data_start = (r.i + alignment - 1) // alignment * alignment
    return tensors, data_start, kv


def fetch_header(repo, name, keep_kv=False, first=16 << 20, revision="main"):
    """-> (tensors, data_start, kv), growing the Range request until it fits.

    `first` is the initial probe size. 16 MiB suits a model's part 1, whose
    tensor directory is megabytes; the LATER parts of a split set carry only a
    few KiB of header, and probing those at 16 MiB apiece wastes over half a
    gigabyte on a 37-part model. Callers that know which case they are in say
    so; the doubling below still covers a wrong guess.
    """
    want = first
    while True:
        buf = http_get(HF_FILE.format(
            repo=repo,
            revision=urllib.parse.quote(revision, safe=""),
            name=urllib.parse.quote(name),
        ), (0, want - 1))
        try:
            return parse_header(buf, keep_kv=keep_kv)
        except Short:
            if want >= (256 << 20):
                raise SystemExit(f"{name}: header exceeds 256 MiB — refusing to keep fetching")
            want *= 2


_EXPERT_ROOTS = ("gate_up", "down", "gate", "up")


def expert_layer_of(tname):
    """The block index if this tensor is a ROUTED EXPERT weight, else None.

    Must stay spelled exactly like `tensor_is_moe_expert()` in
    src/common/modelsize.c, which in turn tracks the pinned engine's
    LLM_FFN_EXPS_REGEX: these are the tensors `--n-cpu-moe` moves to host RAM,
    and nothing else may be counted as expert bytes. A loose `_exps` substring
    test would charge a future `ffn_norm_exps` as movable and quietly overstate
    what Hybrid can offload.
    """
    if not tname.startswith("blk."):
        return None
    rest = tname[4:]
    num, _, tail = rest.partition(".")
    if not num.isdigit() or not tail.startswith("ffn_"):
        return None
    tail = tail[4:]
    for root in _EXPERT_ROOTS:            # longest first: gate_up before gate
        if tail.startswith(root):
            suffix = tail[len(root):]
            if suffix.startswith("_exps") or suffix.startswith("_chexps"):
                return int(num)
    return None


def engram_table_layer_of(tname):
    """The block index if this is a DeepSeek V4.1 Engram lookup table.

    Only ``engram_embd.weight`` is the large token-derived lookup table that
    must stay on the coordinator host. The small Engram Q/K/WKV projections
    are normal block compute weights and remain on the owning GPU. Keeping the
    match exact prevents a future Engram tensor from silently becoming an
    unpriced host offload.
    """
    if not tname.startswith("blk."):
        return None
    rest = tname[4:]
    num, sep, tail = rest.partition(".")
    if (not sep or not num or any(ch < "0" or ch > "9" for ch in num)
            or tail != "engram_embd.weight"):
        return None
    # This spelling is part of the managed-engine digest contract. Normalizing
    # blk.01 to blk.1 would let the product hash a different tensor name from
    # the engine. Match the C scanner's uint32 canonical-decimal parser.
    if len(num) > 1 and num[0] == "0":
        raise ValueError(
            f"noncanonical Engram table layer spelling in {tname!r}")
    layer = int(num)
    if layer > 0xFFFFFFFF:
        raise ValueError(f"Engram table layer overflows uint32 in {tname!r}")
    return layer


def _record_engram_table(tables, layer, size, source):
    """Record exactly one lookup table for a backbone layer.

    Split GGUFs may cut a routed-expert block between files, so expert bytes
    are summed by layer. Engram is different: the canonical contract names one
    complete ``blk.N.engram_embd.weight`` tensor per layer. Seeing that layer
    twice is a duplicate table, never two fragments to normalize and sum.
    """
    if layer in tables:
        raise ValueError(
            f"duplicate Engram lookup table for layer {layer} in {source}")
    tables[layer] = size


def selftest():
    assert engram_table_layer_of("blk.0.engram_embd.weight") == 0
    assert engram_table_layer_of(
        "blk.4294967295.engram_embd.weight") == 0xFFFFFFFF
    assert engram_table_layer_of("blk.+1.engram_embd.weight") is None
    assert engram_table_layer_of("blk.1.engram_q.weight") is None
    for bad in ("blk.01.engram_embd.weight",
                "blk.4294967296.engram_embd.weight"):
        try:
            engram_table_layer_of(bad)
        except ValueError:
            pass
        else:
            raise SystemExit(f"selftest: noncanonical table {bad!r} was accepted")
    tables = {}
    _record_engram_table(tables, 7, 10, "part 1")
    try:
        _record_engram_table(tables, 7, 20, "part 2")
    except ValueError:
        pass
    else:
        raise SystemExit("selftest: duplicate Engram layer was summed")
    print("MEASURE_GGUF_SELFTEST_OK")


def _measure_all(repo, name, file_size, first=16 << 20, revision="main"):
    tensors, data_start, _ = fetch_header(
        repo, name, first=first, revision=revision)
    tensors.sort(key=lambda t: t[2])
    layer = shared = 0
    experts = {}
    engram_tables = {}
    max_expert_tensor = 0
    for i, (tname, _dims, off) in enumerate(tensors):
        end = tensors[i + 1][2] if i + 1 < len(tensors) else file_size - data_start
        size = end - off
        if size < 0:
            raise SystemExit(f"{name}: tensor {tname} has negative size — bad file_size?")
        if tname.startswith("blk."):
            layer += size
            il = expert_layer_of(tname)
            if il is not None:
                experts[il] = experts.get(il, 0) + size
                # One expert tensor holds ALL experts of one projection, and the
                # graph allocator stages a whole one at a time. That staging
                # buffer is an admission cost, so it is measured rather than
                # divided out of the layer total (gate_up-fused models would
                # make any such division wrong by 1.5x).
                max_expert_tensor = max(max_expert_tensor, size)
            try:
                el = engram_table_layer_of(tname)
                if el is not None:
                    _record_engram_table(engram_tables, el, size, name)
            except ValueError as exc:
                raise SystemExit(f"{name}: {exc}") from exc
        else:
            shared += size
    # A split set's part 1 is sometimes metadata only (unsloth ships
    # DeepSeek-V4-Pro that way: 5.2 MB, zero tensors, the weights start in part
    # 2). There the aligned data offset lands PAST the end of the file, because
    # the padding after the directory is never written, so the equality below
    # cannot hold and its failure would say nothing about the measurement.
    # Assert the property that does hold instead: no tensors, no bytes.
    if not tensors:
        if layer or shared:
            raise SystemExit(f"{name}: no tensor directory but {layer + shared} "
                             f"bytes were attributed — refusing to guess")
        return layer, shared, data_start, experts, max_expert_tensor, engram_tables
    # The contract that makes the result trustworthy. Never downgrade to a warning.
    if layer + shared + data_start != file_size:
        raise SystemExit(
            f"{name}: self-check FAILED — layer({layer}) + shared({shared}) + "
            f"header({data_start}) = {layer + shared + data_start} != file_size({file_size})"
        )
    return layer, shared, data_start, experts, max_expert_tensor, engram_tables


def measure(repo, name, file_size, first=16 << 20, revision="main"):
    """-> (layer_bytes, shared_bytes, data_start, experts, max_expert_tensor).

    `expert_bytes_per_layer` maps block index -> routed-expert bytes in THIS
    file. A split set is summed by the caller, because a model's experts are
    spread across its parts.
    """
    layer, shared, data_start, experts, max_expert_tensor, _engram = _measure_all(
        repo, name, file_size, first=first, revision=revision)
    return layer, shared, data_start, experts, max_expert_tensor


def dump_meta(repo, name, revision="main"):
    """Print a GGUF's metadata and its tensor shapes, one Range request.

    Onboarding a model needs facts the byte totals do not carry: which
    architecture the file declares (an arch the pinned engine does not know is a
    hard refusal, not a slow path), how many blocks it has, KV head geometry,
    and whether extra blocks (a NextN/MTP draft head, a vision tower) are baked
    into the same file or shipped separately.
    """
    tensors, data_start, kv = fetch_header(
        repo, name, keep_kv=True, revision=revision)
    print(f"# {repo}/{name}")
    print(f"# {len(kv)} metadata keys, {len(tensors)} tensors, data starts at {data_start:,}")
    for k in sorted(kv):
        print(f"{k} = {kv[k]!r}")
    prefixes = {}
    for tname, dims, _off in tensors:
        parts = tname.split(".")
        # blk.<N>.<rest> -> one bucket per <rest>, so 62 identical layers print once.
        key = f"blk.*.{'.'.join(parts[2:])}" if parts[0] == "blk" else tname
        prefixes.setdefault(key, []).append((tname, dims))
    print(f"# --- tensors ({len(prefixes)} distinct shapes) ---")
    for key in sorted(prefixes):
        group = prefixes[key]
        tname, dims = group[0]
        count = f" x{len(group)}" if len(group) > 1 else ""
        print(f"{key:<44} dims={list(dims)}{count}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", nargs="?",
                    help="HF repo, e.g. unsloth/Qwen3.5-4B-GGUF")
    ap.add_argument("quants", nargs="*", help="quant names to measure, e.g. Q5_K_M Q6_K")
    ap.add_argument("--all-files", action="store_true", help="measure every .gguf in the repo")
    ap.add_argument("--json", action="store_true", help="emit manifest-shaped variant objects")
    ap.add_argument("--meta", metavar="FILE",
                    help="dump one file's GGUF metadata and tensor shapes instead of "
                         "measuring (the arch / layer counts a new manifest needs)")
    ap.add_argument("--revision", default="main",
                    help="immutable HF revision/commit to inspect (default: main)")
    ap.add_argument("--selftest", action="store_true",
                    help="run canonical Engram-name and duplicate-table checks")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if not args.repo:
        ap.error("repo is required unless --selftest is used")

    if args.meta:
        dump_meta(args.repo, args.meta, revision=args.revision)
        return

    api_url = (HF_API.format(repo=args.repo) if args.revision == "main" else
               HF_API_REV.format(
                   repo=args.repo,
                   revision=urllib.parse.quote(args.revision, safe="")))
    api = json.loads(http_get(api_url))
    sizes = {
        s["rfilename"]: s.get("size")
        for s in api.get("siblings", [])
        if s["rfilename"].endswith(".gguf")
    }
    if not sizes:
        raise SystemExit(f"{args.repo}: no .gguf files listed")

    stem = args.repo.split("/")[-1].removesuffix("-GGUF")
    if args.all_files:
        picks = sorted(sizes)
    else:
        picks = []
        for q in args.quants:
            fn = f"{stem}-{q}.gguf"
            if fn not in sizes:
                # A missing file is the failure mode that put a 404 in the
                # shipped precision menu. Say so loudly and keep going.
                print(f"MISSING  {fn} is not in {args.repo}", file=sys.stderr)
                continue
            picks.append(fn)

    out = []
    for fn in picks:
        layer, shared, hdr, experts, max_exp, engram = _measure_all(
            args.repo, fn, sizes[fn], revision=args.revision)
        quant = fn.removesuffix(".gguf").removeprefix(stem + "-")
        row = {
            "quant": quant,
            "layer_weight_bytes": layer,
            "shared_weight_bytes": shared,
            "repo": args.repo,
            "gguf": fn,
        }
        if experts:
            row["expert_weight_bytes"] = sum(experts.values())
            row["expert_max_tensor_bytes"] = max_exp
            row["moe_first_layer"] = min(experts)
        if engram:
            # Only blk.*.engram_embd.weight belongs to the host-eligible
            # sparse lookup-table family. Keep the public field precise: the
            # smaller Engram Q/K/WKV projections remain ordinary GPU weights.
            row["engram_table_bytes"] = sum(engram.values())
            row["engram_tables"] = [
                {"layer": layer, "bytes": engram[layer]}
                for layer in sorted(engram)
            ]
        out.append(row)
        extra = ""
        if experts:
            lo, hi = min(experts), max(experts)
            per = sorted(experts.values())
            extra = (f" experts={sum(experts.values()):>14,} blocks={lo}..{hi}"
                     f" spread={(per[-1] - per[0]) / per[-1]:.3%}")
        if engram:
            extra += (f" engram={sum(engram.values()):>14,}"
                      f" layers={','.join(str(x) for x in sorted(engram))}")
        print(
            f"{fn:<40} layer={layer:>14,} shared={shared:>13,} header={hdr:>10,} "
            f"total={sizes[fn]:>14,}{extra}",
            file=sys.stderr,
        )
    if args.json:
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
