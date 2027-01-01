"""Offline, single-device adapter for the pinned Strata components."""
from contextlib import ExitStack
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import strata_cache
import strata_runtime
import basalt_runtime

ROOT = Path(__file__).resolve().parent
TERMINAL = ROOT / "terminal"
TOOLS = TERMINAL / "tools"
BACKEND = "metal" if sys.platform == "darwin" else "cuda"
GIB = 1 << 30
MIB = 1 << 20
MODELS = {key: model["id"] for key, model in basalt_runtime.CATALOG["models"].items()}
sys.path[:0] = [str(TERMINAL), str(TOOLS)]


def _exe(profile, opts):
    root = getattr(opts, "component_root", None) or ROOT
    return strata_runtime.program(root, profile, opts, metal=BACKEND == "metal")


def _result(status, reason, ctx=None, gpu=None, ram=None, **details):
    return dict(status=status, reason=reason, effectiveContext=ctx,
                gpuBytes=None if gpu is None else round(gpu * GIB),
                ramBytes=None if ram is None else round(ram * GIB), **details)


def _inputs(opts, profile):
    # Upstream rules include system reserves and accept physical capacities.
    uma = bool(opts.unified)
    ram = opts.ram_total / GIB
    gpu = ram if uma else opts.vram_total / GIB
    build = profile.get("build") or profile["quant"]
    if profile["family"] == "muse" and build == "NVFP4-GGUF":
        build = "NVFP4"
    return dict(vram_gb=gpu, ram_gb=ram, is_uma=uma, context=opts.ctx,
                parallel=1, build=build)


def _muse(inputs, opts):
    sm = int(getattr(opts, "cc", 0) or 0)
    # Match the upstream setup defaults. Supplying a sidecar unconditionally
    # forces the C++ planner to reserve it even on an 8 GiB card.
    from strata_control import glimmer_family
    return dict(inputs, draft=None, kv=glimmer_family.DEFAULT_KV,
                sm_major=sm // 10 if sm >= 60 else sm)


def _asset_size(profile, index):
    return basalt_runtime.CATALOG["assets"][profile["files"][index]]["bytes"]


def _storage(table, experts=0):
    # These are bytes of existing model files backing the live session.
    # Installation and conversion space are checked independently.
    return dict(tableDiskBytes=table, expertDiskBytes=experts,
                ssdBytes=table + experts, reference=True)


def _host_available(opts):
    # resource.c already kept IDLETOKEN_RAM_SAFETY_BYTES out of the usable
    # figure on CUDA hosts. Upstream policies start with OS available RAM.
    return min(opts.ram_total, getattr(opts, "ram", opts.ram_total) + 4 * GIB)


def _qwen_layout(opts, profile, need, host, mode, compact, fit):
    # The upstream fit includes an OS reserve even when no model data is
    # placed in host memory. Also, a GPU-resident trunk need not have a
    # resident lookup table. Keep the two decisions independent.
    uma = bool(opts.unified)
    usable = getattr(opts, "ram", opts.ram_total)
    gpu = getattr(opts, "vram", opts.vram_total)
    table = _asset_size(profile, 1)
    reserve = fit.UMA_RESERVE_GIB if uma else fit.OS_RESERVE_GIB
    host_bytes = max(0, round((host - reserve) * GIB))
    full = round(need * GIB)
    # Metal and the .strata main engine read the table directly, whereas
    # gguf_plan includes it in the host allocation even for a drive plan.
    if compact:
        work = full if uma else host_bytes
    else:
        work = full if uma else max(0, full - opts.vram_total)
    if not uma:
        # The upstream spill above already includes bytes above total VRAM.
        # Only add the extra displacement due to other applications.
        work += max(0, min(full, opts.vram_total) - gpu)
    direct = (compact or BACKEND == "metal" or table + work > usable or
              table + _asset_size(profile, 0) + 8 * GIB > _host_available(opts))
    spill = max(0, work - usable)
    resident = work - spill + (0 if direct else table)
    split = not uma and full > gpu
    kind = "drive" if spill else ("hybrid" if split else mode)
    risk = compact or mode == "drive" or split or spill > 0 or not (usable if uma else gpu)
    return _result("unknown" if risk else "estimated", "QWEN_" + kind.upper(), opts.ctx,
                   None if uma else min(full, gpu) / GIB, resident / GIB,
                   placement=kind, fullResidencyBytes=full,
                   cpuWork="experts" if split and compact else None,
                   **_storage(table if direct else 0, spill))


def _deepseek_layout(opts, profile, row):
    # dsv41_fit's only SSD term is the cold expert pool. The Engram reader
    # always uses the separate file with a bounded RAM row cache, even on
    # UMA and even when every expert is hot. Never count that entire file
    # again in RAM. Dynamic experts can shrink to leave room for other apps.
    from strata_control import dsv41_family as family
    place = row["placement"]
    card, host, cold = (round(place[k] * GIB) for k in ("vram_gb", "ram_gb", "ssd_gb"))
    usable = getattr(opts, "ram", opts.ram_total)
    # The Python placement omits the DSpark trunk despite reserving space
    # for it. Preserve the engine's automatic drafter mode on tight devices.
    draft = family.DSPARK_GIB if row["dspark_mode"] == "on" else family.DSPARK_TRUNK_GIB
    card += round(draft * GIB)
    # Only expert slots are elastic. The trunk and the draft still have
    # to fit, even when part of the expert set can be read from disk.
    gpu_budget = usable if opts.unified else getattr(opts, "vram", opts.vram_total)
    displaced = min(max(0, card - gpu_budget), max(0, card - round((family.DENSE_TRUNK_GIB + draft) * GIB)))
    card -= displaced
    total = round(family.BUILD_EXPERTS_GIB[row["build"]] * GIB)
    hot = min(total, max(0, card - round((family.DENSE_TRUNK_GIB + draft) * GIB)))
    if opts.unified:
        cold += displaced
    else:
        # CPU lanes can hold the full set with an 8 GiB margin. Otherwise
        # store_gb_now() keeps 12 decimal GB free, with a 4 GB store minimum.
        available = _host_available(opts)
        remaining = host + cold + displaced
        if remaining + 8 * GIB <= available:
            host = remaining
        else:
            room = available - 12_000_000_000
            host = min(remaining, room) if room >= 4_000_000_000 else 0
        cold = remaining - host
    return _result("estimated" if row["feasible"] else "unknown", "DEEPSEEK_FIT", opts.ctx,
                   None if opts.unified else card / GIB, (card if opts.unified else host) / GIB,
                   placement=row["mode"], dsparkMode=row["dspark_mode"],
                   expertTotalBytes=total, expertGpuBytes=hot,
                   cpuWork="experts" if not opts.unified and (host or cold) else None,
                   **_storage(_asset_size(profile, -2), cold))


# Strata 0.2.41 terminal/setup.py MODELS[build].arena_gb, decimal GB.
# The last source shard contains the lookup table, separate from this arena.
_FLASH_ARENA_GB = {"IQ3_S": 50.3, "IQ3_XXS": 42.9, "IQ2_XS": 35.5, "Q2_0": 34,
                   "UD-Q4_K_XL": 77, "UD-IQ3_XXS": 50.3, "UD-IQ2_XS": 42.3, "UD-IQ1_M": 34.8}


def _flash_layout(opts, profile, row):
    # A fit for CUDA accounts for the chosen KV window, reserve, drafter
    # and prefill chunk. Its slack is what remains for hot experts. This
    # projection is for ordering/display only; cache sizing stays automatic.
    build = profile["build"]
    if build not in _FLASH_ARENA_GB or not row.get("fitsGpu"):
        return row
    from strata_control import drafting, vram_fit
    arena = round(_FLASH_ARENA_GB[build] * 1e9)
    table = _asset_size(profile, -3)
    gpu = getattr(opts, "vram", opts.vram_total)
    ram = getattr(opts, "ram", opts.ram_total)
    slack = vram_fit.slack_mib("qwen3.8-flash-next-" + build.lower(), gpu / GIB, opts.ctx,
                               "int8", row["reserveMiB"], row["prefill"], BACKEND,
                               kv_resident=row["kvResident"] or 0, drafter="dflash2")
    room = max(0, round(slack * MIB))
    # A full arena on Windows/Linux may coexist with a GPU cache. Reserve
    # room for that copy before predicting a locked PLE table. A short host
    # can use the engine's mapped experts and tiered file reads instead.
    direct = arena + table + 8 * GIB > _host_available(opts)
    full_arena = ram >= arena
    host = arena if full_arena else min(ram, max(0, arena - room))
    spill = max(0, arena - room - host)
    # Use the fit's residual budget after KV, draft, scratch and reserve.
    # Keep --expert-cache auto. This estimate only tunes verification.
    slots = min(drafting.MAX_SLOTS, int(room / max(arena / drafting.MAX_SLOTS, drafting.SLOT_MIB * MIB)))
    row.update(expertSlots=slots, fullArena=full_arena,
               expertTotalBytes=arena, expertGpuBytes=min(arena, room),
               gpuBytes=max(0, gpu - round(slack * MIB)) + min(arena, room),
               ramBytes=host + (0 if direct else table),
               placement="hybrid" if room < arena else "resident",
               **_storage(table if direct else 0, spill))
    return row


def prepared_hit(opts, profile, paths):
    """Fast disk-space hint for an existing complete set of local source files."""
    return bool(paths and profile["engine"] == "strata" and profile["family"] in ("qwen", "flash")
                and strata_cache.hit(paths, profile, BACKEND, opts, _exe(profile, opts).name))


def plan(opts, profile, paths, work):
    row = _plan(opts, profile, paths, work)
    row["prepared"] = prepared_hit(opts, profile, paths)
    return row


def _plan(opts, profile, paths, work):
    family = profile["family"]
    ctx = opts.ctx
    if (family not in strata_runtime.FAMILIES or opts.model != MODELS.get(profile.get("catalogFamily", family))
            or profile["engine"] != "strata"
            or ctx not in profile["contexts"]):
        return _result("blocked", "UNSUPPORTED_PROFILE")
    if not getattr(opts, "preflight", False) and not _exe(profile, opts).is_file():
        return _result("blocked", "COMPONENT_MISSING")
    if opts.capped:
        return _result("blocked", "RESOURCE_CAP_UNSUPPORTED")
    if paths and (len(paths) != len(profile["files"]) or not all(p.is_file() for p in paths)):
        return _result("blocked", "WEIGHTS_INCOMPLETE")
    inputs = _inputs(opts, profile)
    gpu, ram, uma, build = (inputs[k] for k in ("vram_gb", "ram_gb", "is_uma", "build"))
    if family == "qwen":
        from strata_control import qwen4_fit as fit
        compact = profile["quant"].startswith("Compact")
        tier = "Compact" if compact else build
        if not compact and tier not in fit.GGUF_QUANT_NAMES:
            return _result("blocked", "UNSUPPORTED_BUILD")
        actual = fit.clamp_context(tier, ctx)
        if actual != ctx:
            return _result("blocked", "CONTEXT_MISMATCH", actual)
        params = dict(unified=uma, ctx=ctx, build=tier, mtp=True, kv="int8")
        if compact:
            row = fit.advise(None if uma else gpu, ram, **params, ple="Q4", vision=False,
                             disk_free_gb=opts.disk_avail / 1e9 if opts.disk_avail else None,
                             backend=BACKEND, on_main=BACKEND == "cuda")
            need, host, mode = row["vram_need_gib"], row["ram_need_gib"], row["mode"]
        else:
            # advise() silently substitutes a tier for GGUF names.
            need, host, mode = fit.gguf_plan(gpu, ram, **params)
        return _qwen_layout(opts, profile, need, host, mode, compact, fit)
    if family == "muse":
        from strata_control import glimmer_family, glimmer_fit
        params = _muse(inputs, opts)
        native = glimmer_fit.plan(**params)
        if native.context != ctx:
            return _result("blocked", "MUSE_PLAN_MISMATCH", native.context)
        selector = native.use_dflash and native.host_selector == "1"
        details = dict(dflash=native.use_dflash, kv=params["kv"], reference=True,
                       cpuWork="selector" if selector else None)
        if build not in glimmer_family.BUILDS:
            # No size row for this GGUF. Never present the default build's placement.
            return _result("unknown", "MUSE_BUILD_UNMEASURED", ctx, **details)
        row = glimmer_fit.fit_row(**params, backend=BACKEND, vision=False)
        if row["context"] != ctx or row["dflash"] != native.use_dflash:
            return _result("blocked", "MUSE_PLAN_MISMATCH", row["context"])
        placement = row["placement"]
        host = placement["ram_gb"]
        # fit_row includes a selector reserve even with no draft loaded.
        if not native.use_dflash and native.host_selector == "1":
            host = max(0, host - 0.2)
        if row["mode"] == "hybrid_cpu_ffn":
            details["cpuWork"] = "ffn+selector" if selector else "ffn"
        return _result("unknown", "MUSE_COARSE_FIT", ctx,
                       None if uma else placement["vram_gb"],
                       placement["vram_gb"] if uma else host,
                       placement=row["mode"], ssdBytes=round(placement["ssd_gb"] * GIB), **details)
    if family == "deepseek":
        from strata_control import dsv41_family, dsv41_fit
        if build not in dsv41_family.BUILDS:
            return _result("blocked", "UNSUPPORTED_BUILD")
        row = dsv41_fit.fit_row(**inputs, dspark=True, vision=False, backend=BACKEND)
        if row["context"] != ctx or not row["dspark"]:
            return _result("blocked", "DEEPSEEK_PLAN_MISMATCH", row["context"])
        return _deepseek_layout(opts, profile, row)
    from strata_control import vram_fit
    model = "qwen3.8-flash-next-" + build.lower()
    if BACKEND == "metal":
        from strata_control import mac_fit
        if build not in mac_fit.MAC_MODELS or mac_fit.repacked_gb(build):
            return _result("blocked", "FLASH_REPACK_REQUIRED")
        stream = mac_fit.streams(build, ram)
        need = round(mac_fit.model_need_gb(build) * 1e9)
        cap = min(getattr(opts, "ram", opts.ram_total), round(mac_fit.gpu_budget_gb(ram) * 1e9))
        spill = max(0, need - cap) if stream else 0
        return _result("unknown", "FLASH_METAL_FIT", ctx, ram=(need - spill) / GIB, stream=stream,
                       **_storage(_asset_size(profile, -3), spill))
    # fit_start excludes shared-memory chips. setup_config uses a mapped
    # GGUF arena on GB10 so RAM does not hold a second copy of GPU experts.
    if uma:
        details = dict(placement="unified", prefill="auto", kvResident=None, reserveMiB=None)
        if build not in _FLASH_ARENA_GB:
            return _result("unknown", "FLASH_UNIFIED", ctx, **details)
        # The mapped expert arena shares the GPU pool. Keep the reference
        # approximate: vram_fit is calibrated on discrete GPUs only.
        fixed = round(-vram_fit.slack_mib(model, 0, ctx, vendor=BACKEND, drafter="dflash2") * MIB)
        arena = round(_FLASH_ARENA_GB[build] * 1e9)
        table = _asset_size(profile, -3)
        usable = getattr(opts, "ram", opts.ram_total)
        spill = min(arena, max(0, fixed + arena - usable))
        direct = fixed + arena + table + 8 * GIB > _host_available(opts)
        return _result("unknown", "FLASH_UNIFIED", ctx,
                       ram=(fixed + arena - spill + (0 if direct else table)) / GIB,
                       **details, **_storage(table if direct else 0, spill))
    row = vram_fit.plan(model, gpu, ctx, vendor=BACKEND, drafter="dflash2",
                        ctx_fixed=True, kv_fixed=True)
    if row.ctx != ctx:
        return _result("blocked", "CONTEXT_MISMATCH", row.ctx)
    measured = vram_fit.measured(model, 0, BACKEND, "dflash2")
    return _flash_layout(opts, profile, _result(
        "unknown", "FLASH_PARTIAL_FIT" if measured else "FLASH_UNMEASURED",
        ctx, reserveMiB=row.reserve_mib, prefill=row.prefill or "auto",
        kvResident=row.kv_resident, fitsGpu=row.fits if measured else None))


def _convert(tool, *args, **env):
    # No model directory, user site, or remembered Strata install on sys.path.
    subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c",
                    "import runpy,sys;sys.path[:0]=sys.argv[1:4];sys.argv=sys.argv[4:];"
                    "runpy.run_path(sys.argv[0],run_name='__main__')",
                    ROOT / "packages", TOOLS, TERMINAL, TOOLS / (tool + ".py"), *args],
                   check=True, env={**os.environ, **env,
                                    # iq_pack invokes strata_tokenizer in a child interpreter.
                                    "PYTHONPATH": os.pathsep.join(map(str, (ROOT / "packages", TOOLS))),
                                    "PYTHONNOUSERSITE": "1", "PYTHONSAFEPATH": "1"}, stdout=sys.stderr)


def _prepare_qwen(paths, profile, out, scratch):
    convert = partial(_convert, TMPDIR=scratch, TEMP=scratch, TMP=scratch)
    from strata_control import qwen4_family as family
    compact = profile["quant"].startswith("Compact")
    metal = BACKEND == "metal"
    src, ple = paths[:2]
    pack, gguf, rt, ranks = out / "pack", out / "trunk.gguf", out / "rt", out / "profile.bin"
    vendor = TERMINAL / "third_party" / "strata-gguf-py"
    if compact:
        hf = family.build_hf_dir(dict(zip(family.HF_DIR_LAYOUT, paths[3:], strict=True)), out / "hf")
        convert("qwen4_strata_to_gguf", "--strata", src, "--hf-dir", hf, "--ple-gguf", ple,
                 "--out", gguf, "--gguf-py", vendor, Q4S_ROT="0")
    else:
        convert("qwen4_split_gguf", "--gguf", src, "--out", gguf,
                 *family.gguf_split_args(profile["quant"]))
    convert("iq_pack", "--gguf", gguf, "--out", pack, "--compat-bf16")
    if compact:
        convert("qwen4_strata_pack_fix", pack, *([] if metal else ["--q4s", "--strata", src]))
        if metal:
            family.write_uniform_profile(ranks)
        else:
            family.write_main_profile(ranks, strata_path=src)
    else:
        family.ensure_gguf_profile(ranks, backend=BACKEND)
    if metal:
        rt.mkdir()
        convert("qwen4_mtp_strata_to_gguf", "--strata", paths[2],
                 "--out", out / family.METAL_MTP_GGUF, "--gguf-py", vendor)
    elif compact:
        convert("qwen4_mtp_strata_rt", "--strata", paths[2], "--out", rt, "--gguf-py", vendor)
    else:
        convert("qwen4_mtp_rt", "--gguf", src, "--out", rt, "--experts", "native")
    if family.mtp_files_missing(rt, gguf=not compact, metal=metal, main=compact and not metal):
        raise ValueError("DRAFT_PACK_INCOMPLETE")
    shutil.copyfile(TERMINAL / "data/draft_vocab.bin", rt / "draft_vocab.bin")

    if family.required_files_missing(["--native", str(gguf), "--expert-profile", str(ranks)]):
        raise ValueError("CACHE_INCOMPLETE")


def _qwen(paths, profile, opts, out):
    from strata_control import qwen4_family as family
    compact = profile["quant"].startswith("Compact")
    metal = BACKEND == "metal"
    ple = paths[1]
    pack, gguf, rt, ranks = out / "pack", out / "trunk.gguf", out / "rt", out / "profile.bin"
    converted = dict(pack=pack, gguf=gguf, profile=ranks)
    if compact and metal:
        args = family.metal_engine_args(converted, ple, ctx=opts.ctx, build="Compact")
        args += family.mtp_engine_args(rt, "on", metal=True)
    elif compact:
        args = family.main_engine_args(converted, ple, ctx=opts.ctx, kv="int8", backend=BACKEND,
                                       build="Compact", mtp_rt=rt)
    else:
        inputs = _inputs(opts, profile)
        args = family.gguf_engine_args(gguf, ple, pack=pack, profile=ranks, ctx=opts.ctx, kv="int8",
                                       unified=inputs["is_uma"], vram_gb=inputs["vram_gb"],
                                       ram_gb=inputs["ram_gb"], backend=BACKEND)
        i = args.index("--spec")
        args[i:i+2] = family.mtp_engine_args(rt, "on", gguf=True, mac_gguf=metal, spec_k=3)
    return dict(args=args, arch=family.ARCH, tokenizer=str(pack / "tokenizer"),
                env={} if compact else family.gguf_run_env(profile["quant"]))


def _prepare_flash(paths, profile, work, scratch):
    convert = partial(_convert, TMPDIR=scratch, TEMP=scratch, TMP=scratch)
    from strata_control import drafting
    shards, draft, config = paths[:-2], paths[-2], paths[-1]
    pack, drafter = work / "pack", work / "dflash2.bin"
    compat = ["--compat-bf16"] if profile["build"].startswith("UD-") else []
    convert("iq_pack", "--gguf", shards[0], "--out", pack, *compat)
    convert("dflash2_pack", draft, config, drafter, "--q4_0")
    with drafter.open("rb") as src:
        if (drafter.stat().st_size != drafting.PACK_BYTES or
                hashlib.file_digest(src, "sha256").hexdigest() != drafting.PACK_SHA256):
            raise ValueError("DRAFT_PACK_MISMATCH")


def _flash(paths, profile, opts, work, row):
    from strata_control import drafting
    shards = paths[:-2]
    pack, drafter = work / "pack", work / "dflash2.bin"
    if BACKEND == "metal":
        from strata_control import mac_fit
        args = mac_fit.engine_args(pack, shards, work / "rt", opts.ctx, stream=row["stream"],
                                   ram_gb=opts.ram_total / GIB, model=profile["build"],
                                   profile=TERMINAL / "data/expert-profile.bin")
        args = drafting.strip_mtp_flags(args)
        if "--spec" in args:
            i = args.index("--spec")
            del args[i:i+2]
        args += drafting.engine_flags(drafter, drafting.shipped_vocab())
        return dict(args=args, tokenizer=str(pack / "tokenizer"))
    args = ["--pack", str(pack), "--native", str(shards[0]), "--expert-cache", "auto",
            "--expert-profile", str(TERMINAL / "data/expert-profile.bin"),
            "--max-context", str(opts.ctx), "--prefill", str(row["prefill"])]
    if len(shards) == 2:
        args += ["--ple-gguf", str(shards[1])]
    args += ["--kv", "int8"]
    if opts.unified:
        args += ["--mmap-experts"]
    else:
        args += ["--vram-reserve-mib", str(row["reserveMiB"])]
    if row["kvResident"]:
        args += ["--kv-resident", str(row["kvResident"])]
    args += drafting.engine_flags(drafter, drafting.shipped_vocab())
    return dict(args=args, tokenizer=str(pack / "tokenizer"))


def _direct(paths, profile, opts, work, exe, row):
    tok = work / "tokenizer"
    tok.mkdir()
    inputs = _inputs(opts, profile)
    if profile["family"] == "muse":
        from strata_control import glimmer_family as family, glimmer_fit
        subprocess.run([exe, "--export-tokenizer", paths[0], tok], check=True,
                       timeout=120, stdout=sys.stderr)
        # Suppress upstream discovery of unverified mmproj files next to the GGUF.
        args = glimmer_fit.launch_plan(paths[0], **_muse(inputs, opts), draft_path=paths[1],
                                       mmproj_path=work / "no-vision")
        if ("--draft" in args) != row["dflash"] or "--mmproj" in args:
            raise ValueError("MUSE_PLAN_MISMATCH")
    else:
        from strata_control import dsv41_family as family, dsv41_fit
        import strata_tokenizer
        strata_tokenizer.extract_dir(paths[0], tok)
        shutil.copyfile(TERMINAL / "serve/fixtures/deepseek41/chat_template.jinja",
                        tok / "chat_template.jinja")
        args = dsv41_fit.launch_plan(paths[0], **inputs, engram_path=paths[-2],
                                     dspark_path=paths[-1], dspark=True, vision=False)
        # --dspark-gguf implies on. The later --dspark auto permits the
        # engine to skip loading the drafter when expert streaming dominates.
        mode = args[args.index("--dspark") + 1] if "--dspark" in args else "on"
        if ("--dspark-gguf" not in args or "--engram" not in args
                or mode != row["dsparkMode"] or "--mmproj" in args):
            raise ValueError("DEEPSEEK_PLAN_MISMATCH")
        args += ["--gpus", "0", "--profile-readonly"]
    return dict(args=args, arch=family.ARCH, tokenizer=str(tok), sampling=family.SAMPLING_DEFAULTS)


def _cache_policy(cfg, profile, shared):
    # The pinned CUDA Qwen GGUF binary, despite the q4-lite archive
    # name, also has the main engine's parked conversation bank.
    kind = strata_runtime.family_for(profile, BACKEND == "metal")
    if kind in ("qwen", "flash") and BACKEND == "cuda":
        cfg["args"] += ["--prompt-cache-root", "256", "--prompt-cache-every", "4096",
                        "--conversation-spill-mib", "0"]
        if shared:
            cfg["args"] += ["--conversation-cache-mib", "0", "--conversation-cache-slots", "0"]
    if kind == "deepseek" and shared:
        # DS4 has a second system-prefix bank independent of the live state.
        cfg.setdefault("env", {}).update(STRATA_DS4_SLOT_KEEP="0", STRATA_DS4_PREFIX_KEEP="0",
                                         STRATA_DS4_REUSE="1")


def _audit(server, exe, args, ctx):
    """Freeze argv through upstream retries, and reject a reduced READY before serving."""
    flag = "--ctx" if "--ctx" in args else "--max-context"
    if args.count(flag) != 1 or args[args.index(flag)+1] != str(ctx):
        raise ValueError("CONTEXT_MISMATCH")
    expected = [str(exe), "--serve", *args]
    spawn = server.popen

    def checked(what, cmd, *a, **kw):
        if list(map(str, cmd)) != expected:
            raise ValueError("UNPLANNED_ENGINE_COMMAND")
        return spawn(what, cmd, *a, **kw)

    def no_image(*_args, **_kwargs):
        raise ValueError("TEXT_ONLY")

    def pump(proc, out):
        # Both pinned Glimmer binaries report these fields before READY.
        muse = "--ctx" in args
        verified = not muse
        try:
            for line in proc.stdout:
                if muse and line.startswith("INFO "):
                    fields = dict(pair.split("=", 1) for pair in line.split()[1:] if "=" in pair)
                    if fields.get("arch") == "muse-glimmer":
                        verified = (fields.get("mtp") == str(int("--draft" in args))
                                    and fields.get("images") == "0" and fields.get("gpus") == "1"
                                    and fields.get("batch_slots") == "1")
                        if not verified:
                            proc.kill()
                            break
                if line.startswith("READY"):
                    if not verified or line.split()[1:2] != [str(ctx)]:
                        proc.kill()
                        break
                    out.put(line)
                    return
                out.put(line)
        except (OSError, ValueError):
            pass
        out.put(None)

    # Upstream dispatches DeepSeek protocol handling by executable basename.
    server.dsv41_kind.EXE_PREFIX = "idletoken-deepseek"
    # --offline governs MCP and setup. Image loaders have separate local
    # and HTTP paths, neither of which is part of these text-only packages.
    server.Vision.load = server.Vision.download = staticmethod(no_image)
    server.engine_args = lambda *a, **kw: expected[2:]
    server.popen = checked
    server.StrataEngine._ready_pump = staticmethod(pump)


def start(opts, profile, paths, work, private_api):
    if getattr(opts, "review", None):
        # The desktop has already reviewed the last full-weight plan.
        # Do not replace it with an unchecked second sample.
        row = getattr(opts, "_strata_launch", None)
        opts._strata_launch = None
        if row is None:
            raise ValueError("FULL_REVIEW_REQUIRED")
    else:
        row = plan(opts, profile, paths, work)
    if not paths or row["status"] == "blocked" or row["effectiveContext"] != opts.ctx:
        raise ValueError(row["reason"])
    family = profile["family"]
    exe = _exe(profile, opts)
    with ExitStack() as stack:
        if family in ("qwen", "flash"):
            prepare = _prepare_qwen if family == "qwen" else _prepare_flash
            out = stack.enter_context(strata_cache.prepared(
                paths, profile, BACKEND, opts, exe.name, partial(prepare, paths, profile)))
            cfg = (_qwen(paths, profile, opts, out) if family == "qwen"
                   else _flash(paths, profile, opts, out, row))
        else:
            cfg = _direct(paths, profile, opts, work, exe, row)
        strata_runtime.tune_decode(cfg["args"], profile, opts, row)
        _cache_policy(cfg, profile, bool(getattr(opts, "isolated_sessions", False)))
        if not (Path(cfg["tokenizer"]) / "vocab.json").is_file():
            raise ValueError("TOKENIZER_INCOMPLETE")
        native = strata_runtime.library_dir(getattr(opts, "component_root", None) or ROOT, opts.cc)
        cfg.update(exe=str(exe), cwd=str(TERMINAL), model_name=opts.model, port=opts.port,
                   log=None if getattr(opts, "isolated_sessions", False) else str(work / "engine.log"),
                   lib_dirs=[str(native)], backend=BACKEND,
                   drafting={"deepseek": "auto", "flash": "dflash2"}.get(family, "off"),
                   ui_vision_enabled=False)
        config = work / "start.json"
        config.write_text(json.dumps(cfg), encoding="utf-8")
        from serve import server
        private_api(server, opts.model, opts.ctx, "strata")
        _audit(server, exe, cfg["args"], opts.ctx)
        sys.argv = ["idletoken-local", "--engine", "strata", "--offline", "--config", str(config),
                    "--host", "127.0.0.1", "--port", str(opts.port)]
        return server.main()
