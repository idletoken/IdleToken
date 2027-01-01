"""Single-device Basalt planner and private server entry."""
import http.client
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Lock

import basalt_runtime
from basalt_sparse import (MissingDraftIndex, PlanningDiskError, disk_error, embedded_vision,
                           materialize, remaining)

ROOT = Path(__file__).resolve().parent
_gpu_plan = Lock()
# gpu_plan_json emits the shape registry name (src/models/registry_table.cpp),
# independent of the CUDA device, filename, quant and server alias.
MODELS = {
    "qwen": ("qwen4exp", "Qwen4-35B-A3B", "int8"),
    "flash": ("qwen4exp", "Qwen3.8-Flash-Next", "int8"),
    "muse": ("museglimmer", "Muse-Glimmer-1.5-30B", "int8"),
    "deepseek": ("deepseek41", "DeepSeek-V4.1-Flash", "fp8"),
}


def flags(family, ctx, ple_mode=None, component=None):
    # A zero checkpoint count disables even the live, single-slot prefix.
    # Plan the same small native pool we actually launch. Never park a chat.
    args = ["--gpu", "0", "--kv", MODELS[family][2], "--max-context", str(ctx),
            "--max-running", "1", "--conversation-cache-mib", "0",
            "--conversation-cache-disk-mib", "0", "--prompt-cache", "4",
            "--conversation-cache-min-tokens", str(ctx)]
    if component == "basalt":
        args += ["--prompt-cache-root", "256"]
        if family in ("qwen", "flash"):
            args += ["--prompt-cache-every", "4096"]
    if ple_mode is not None:
        if MODELS[family][0] not in ("qwen4exp", "deepseek41") or ple_mode not in ("ram", "direct"):
            raise ValueError("Invalid PLE placement")
        args.extend(["--ple-io", ple_mode])
    return args


def result(status, reason, **fields):
    return {"status": status, "reason": reason, "gpuBytes": None, "ramBytes": None,
            "effectiveContext": None, **fields}


def interpret(opts, family, report, pin_limit=None):
    arch, model, kv = MODELS[family]
    if report["error"] != "" or report["warning"] != "":
        return result("unknown", "PLAN_DIAGNOSTIC")
    if (report["arch"], report["model"]) != (arch, model):
        return result("blocked", "MODEL_MISMATCH")
    m = report["memory"]
    if not m:
        return result("unknown", "MEMORY_PLAN_MISSING")
    if m["context"] != opts.ctx or report["max_context"] != opts.ctx:
        return result("blocked", "CONTEXT_MISMATCH")
    if m["kv"] != kv:
        return result("blocked", "PLAN_MISMATCH")
    limits = m["largest_context"][kv]
    fields = dict(effectiveContext=opts.ctx, kv=kv, verdict=m["verdict"], largestContext=limits)
    if m["verdict"] == "no":
        return result("blocked", "RESOURCE_INSUFFICIENT", **fields)
    if len(m["cards"]) != 1:
        return result("blocked", "DEVICE_MISMATCH")
    card, host = m["cards"][0], m["host"]
    if (card["device"], card["visible"], card["role"]) != (0, 0, "main"):
        return result("blocked", "DEVICE_MISMATCH")
    used, ram = card["used"], host["total"]
    free, available = card["free"], host["available"]
    current, full = card["kv"]["bytes"], card["kv"]["full"]
    if (m["verdict"] not in ("fits", "ram") or
            not all(type(n) is int and n >= 0 for n in
                    (used, ram, free, available, current, full, limits["starts"], limits["fits"])) or
            not used or not free or not available or not full or current > full or
            limits["starts"] < opts.ctx or limits["fits"] > limits["starts"]):
        return result("unknown", "PLAN_INCOMPLETE")
    # Native verdict already considers reserve and growth into reclaimable slots.
    # Report start allocations. Host total includes pinned experts and any RAM PLE.
    experts = card.get("experts", {})
    fields.update(gpuBytes=used, ramBytes=ram, pleMode=host.get("ple_mode"),
                  expertCount=experts.get("count"), fullExpertCount=experts.get("full"),
                  totalExpertCount=(m.get("experts") or {}).get("total"),
                  hostExpertBytes=host.get("expert_bytes"))
    # Muse's native card.used excludes both the reserve and future KV
    # growth. Keep the remaining margin internal to the draft planner.
    if family == "muse" and type(card.get("reserve")) is int and card["reserve"] > 0:
        fields.update(reserveBytes=card["reserve"],
                      remainingBytes=free - used - (full - current) - card["reserve"])
    spec = m.get("experts") or {}
    total, size, slots = spec.get("total"), spec.get("bytes"), experts.get("full")
    if (all(type(n) is int and 0 <= n < 1 << 53 for n in (total, size, slots))
            and total and size and slots <= total):
        # At the selected window KV growth can reclaim cache slots. Flash
        # prices each planner slot at the largest aligned blob. Its loader
        # packs variable-size blobs, so compare the byte budget, not the
        # pessimistic slot count times the average weight size.
        hot = size * slots // total
        arena, count = experts.get("bytes"), experts.get("count")
        if (family == "flash" and type(arena) is int and 0 < arena <= used
                and type(count) is int and 0 < count <= total and slots <= count):
            hot = min(size, arena * slots // count)
        fields.update(expertTotalBytes=size, expertGpuBytes=hot)
    # Basalt's Windows plan budgets the entire host arena. Its WDDM loader
    # can page-lock less than that, so even with enough RAM the unplaced
    # tail can still be read from the weight file. Use the card's full
    # allocation as an upper bound on GPU payload, never add the tail to RAM.
    if family == "flash" and pin_limit is not None:
        gpu = experts.get("bytes")
        if "expertGpuBytes" in fields and type(gpu) is int and 0 <= gpu < 1 << 53:
            gpu = min(gpu, fields["expertGpuBytes"])
            cold = max(0, size - gpu - pin_limit)
            fields.update(expertDiskBytes=cold, ssdBytes=cold, reference=bool(cold))
    # DeepSeek's native tier planner gives a per-layer slot count. Device
    # bytes include alignment and the startup cache can shrink for KV growth.
    # Price the uncovered payload at the selected window, in file bytes.
    # A host copy can overlap GPU slots. This is a lower bound on the cold
    # set, never an assertion about how many bytes a request will read.
    if family == "deepseek":
        cpu = host.get("expert_bytes")
        if "expertGpuBytes" in fields and type(cpu) is int and 0 <= cpu < 1 << 53:
            cold = max(0, size - fields["expertGpuBytes"] - cpu)
            fields.update(expertDiskBytes=cold, ssdBytes=cold, reference=bool(cold))
    # Explicit caps are handled before planning. Client usable figures already
    # subtract a different reserve and cannot override the native snapshot.
    # On UMA, CUDA free constrains GPU allocations only. The physical pool
    # (host.available) must cover both sets of allocations exactly once.
    pool_needed = ram + used if opts.unified else ram
    if used > free or pool_needed > available:
        return result("unknown", "RESOURCE_SNAPSHOT_CONFLICT", **fields)
    return result("estimated", "NATIVE_" + m["verdict"].upper(), **fields)


def dynamic_vision(profile, build, path):
    # Only the reviewed single-device Qwen4 server supports this invocation.
    # A port, an enterprise worker or a pack without both sections stays text-only.
    if (build["component"] != "basalt" or profile["family"] != "qwen"
            or basalt_runtime.MODEL_STORE or not profile.get("files")):
        return False
    return embedded_vision(path, basalt_runtime.CATALOG["assets"][profile["files"][0]])


def tuned_build(opts, profile):
    build = basalt_runtime.for_profile(profile, opts.cc, opts.unified)
    return (build and build["component"] in ("basalt", "basalt_ampere", "basalt_ada")
            and basalt_runtime.reviewed_profile(opts, profile, build["component"]))


def decode_options(opts, profile, layout=None):
    """Use pack capabilities and the planned expert cache, never the GPU name."""
    if profile["family"] not in ("qwen", "flash", "muse") or not tuned_build(opts, profile):
        return ()
    if profile["family"] == "muse":
        # On WDDM, allocations between the plan and attaching the session
        # can consume the small margin beyond the default 1 GiB reserve.
        # Keep the full DFlash window. Only recheck already fitting STQ
        # plans, with the original KV window and no user memory cap.
        if (layout and not opts.unified and basalt_runtime.TARGET == "windows-x64"
                and profile["quant"].startswith("STQ-") and not opts.capped
                and layout.get("status") == "estimated" and layout.get("verdict") == "fits"
                and layout.get("reserveBytes") == 1024 << 20
                and 0 <= layout.get("remainingBytes", -1) < layout["reserveBytes"] // 2):
            return ("--spec", "16", "--vram-reserve-mib", "768")
        return ()
    if profile["family"] == "qwen":
        if profile["quant"] == "NVFP4":
            # Check the default DFlash plan first. A resident MTP trial
            # needs full expert coverage at the requested KV window.
            if not layout or layout.get("status") != "estimated":
                return ()
            if layout.get("verdict") == "fits":
                if not _resident_experts(layout):
                    return ()
            elif layout.get("verdict") != "ram" or opts.unified:
                return ()
        # Use both native MTP vocabulary tiers, including tokens from the
        # ongoing conversation. DFlash only scores the base tier. Keep suffix
        # windows wide for repetition, but cap expensive neural proposals.
        return ("--drafter", "mtp", "--short-read", "128", "--spec", "16",
                "--mtp-max-t", "4", "--suffix-draft", "2")
    if not layout or layout["status"] != "estimated":
        return ()
    if _resident_experts(layout):
        # Flash Next has a native MTP layer. Size the neural chain and
        # the suffix verifier separately. On a discrete card short inputs
        # also benefit from the regular parallel prompt path.
        if opts.unified:
            return ("--short-read", "128", "--spec", "16", "--mtp-max-t", "4", "--suffix-draft", "2")
        return ("--short-read", "0", "--spec", "8", "--mtp-max-t", "3", "--suffix-draft", "2")
    if opts.unified or layout.get("verdict") != "ram":
        return ()
    slots, total = layout.get("fullExpertCount"), layout.get("totalExpertCount")
    # Under heavy churn a small cache needs to follow topic changes early.
    # Each swap also needs four spare entries. Re-plan the larger round and
    # keep the original layout if it would cause new memory pressure.
    if (type(slots) is int and type(total) is int and 4 * 192 <= slots < total / 2
            and 0 < (layout.get("ramBytes") or 0) <= opts.ram):
        # A prompt pass borrows and repopulates the expert cache. On a
        # mixed placement let the existing verifier handle up to four
        # 8-row windows first. Images and unsupported KV modes still use
        # the engine's batched prompt path.
        return ("--adapt-swaps", "192", "--adapt-decay", "0.76", "--mtp-max-t", "3",
                "--suffix-draft", "2", "--short-read", "32")
    return ()


def _resident_experts(plan):
    total = plan.get("totalExpertCount")
    return (plan.get("verdict") == "fits" and type(total) is int and total > 0
            and plan.get("fullExpertCount") == total)


def _draft_fits(opts, base, tuned, mode, family):
    if (tuned["status"] != "estimated"
            or tuned["gpuBytes"] > opts.vram
            or tuned["ramBytes"] + (tuned["gpuBytes"] if opts.unified else 0) > opts.ram
            or tuned.get("expertDiskBytes", 0) > base.get("expertDiskBytes", 0)):
        return False
    if family == "muse":
        return (tuned.get("verdict") == "fits" and tuned.get("reserveBytes") == 768 << 20
                and tuned.get("remainingBytes", -1) >= 0)
    if tuned.get("pleMode") != mode:
        return False
    # Never lose a resident cache to make room for a wider verifier.
    return base.get("verdict") != "fits" or (
        _resident_experts(tuned) and tuned["totalExpertCount"] == base["totalExpertCount"])


def launch_key(opts, profile, paths, build, ple_mode, vision, decode):
    return (profile["key"], opts.model, opts.ctx, opts.quant, tuple(paths),
            tuple(flags(profile["family"], opts.ctx, ple_mode, build["component"])), vision, opts.capped, opts.cc, opts.unified,
            build["component"], basalt_runtime.program(build, getattr(opts, "component_root", None)),
            decode)


def placement(opts, family, query, pin_limit=None):
    # Ask the same executable for complete layouts. A direct layout can
    # change the GPU cache as well as host allocations. Never derive it by
    # subtracting the table from the resident plan. Only use explicit modes
    # when we have a host budget and a build with that verified interface.
    uma = opts.unified and basalt_runtime.TARGET == "linux-arm64"
    if family == "muse" or not (uma or getattr(opts, "ram_total", 0)):
        return interpret(opts, family, query(None), pin_limit), None
    report = query("ram")
    answer = interpret(opts, family, report, pin_limit)
    if answer["status"] != "estimated" and answer["reason"] not in (
            "RESOURCE_INSUFFICIENT", "RESOURCE_SNAPSHOT_CONFLICT"):
        return answer, None
    host = report["memory"].get("host", {})
    table = host.get("ple")
    if (host.get("ple_mode") != "ram" or type(table) is not int or
            not 0 < table <= host.get("total", 0) < (1 << 53)):
        if answer["status"] == "blocked":
            return answer, None
        return result("unknown", "PLAN_MISMATCH"), None
    # A discrete GPU has its own budget. On UMA the card and host are
    # disjoint allocations from the same physical pool. Prefer keeping the
    # experts hot over pinning a sparsely accessed lookup table.
    resident = answer["status"] == "estimated" and (
        answer["ramBytes"] + (answer["gpuBytes"] if opts.unified else 0) <= opts.ram)
    if resident and not answer.get("expertDiskBytes"):
        return dict(answer, ssdBytes=0, tableDiskBytes=0), "ram"
    direct = interpret(opts, family, query("direct"), pin_limit)
    if direct["status"] == "estimated" and direct.get("pleMode") != "direct":
        return result("unknown", "PLAN_MISMATCH"), None
    if resident and (direct["status"] != "estimated" or
                     direct.get("expertDiskBytes", 0) >= answer["expertDiskBytes"]):
        return dict(answer, tableDiskBytes=0), "ram"
    if direct.get("pleMode") == "direct":
        direct.update(ssdBytes=table + direct.get("expertDiskBytes", 0), tableDiskBytes=table)
    return direct, "direct"


def plan(opts, profile, paths, work):
    opts._basalt_launch = None
    if opts.capped or opts.max_vram_mb or opts.max_ram_mb:
        # Upstream reserve knobs cannot enforce a hard process limit.
        return result("blocked", "CAP_UNSUPPORTED")
    build = basalt_runtime.for_profile(profile, opts.cc, opts.unified)
    if not build:
        return result("blocked", "DEVICE_UNSUPPORTED")
    if opts.ctx not in profile["contexts"]:
        return result("blocked", "CONTEXT_UNSUPPORTED")
    exe = basalt_runtime.program(build, getattr(opts, "component_root", None))
    if not exe.is_file():
        return result("unknown", "PLANNER_UNAVAILABLE")
    family = profile["family"]
    reason = "METADATA_UNAVAILABLE"
    try:
        if opts.preflight:
            remaining(opts.plan_deadline)
        with tempfile.TemporaryDirectory(dir=work) as directory:
            if paths:
                path, = paths
            elif opts.preflight:
                catalog = basalt_runtime.CATALOG
                asset = catalog["assets"][profile["files"][0]]
                model_root = Path(getattr(opts, "path", ""))
                path = materialize(asset, opts.cache, Path(directory), deadline=opts.plan_deadline,
                                   model_root=model_root,
                                   require_dspark=family == "deepseek")
            else:
                return result("blocked", "WEIGHTS_REQUIRED")
            vision = dynamic_vision(profile, build, path)
            draft = decode_options(opts, profile)
            # All candidates and redirects share one preflight deadline.
            # Launch with verified weights retains its independent full check.
            def query(ple_mode):
                nonlocal reason
                reason = "PLAN_UNAVAILABLE"
                timeout = remaining(opts.plan_deadline) if opts.preflight else 120
                proc = subprocess.run([str(exe), "--model", str(path), "--serve",
                                       *(["--vision"] if vision else []),
                                       *flags(family, opts.ctx, ple_mode, build["component"]), *draft, "--gpu-plan"],
                                      cwd=work, check=True, timeout=timeout, stdin=subprocess.DEVNULL,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                reason = "PLAN_INVALID"
                return json.loads(proc.stdout)

            pin_limit = None
            if (family == "flash" and not opts.unified and tuned_build(opts, profile)
                    and basalt_runtime.TARGET == "windows-x64" and getattr(opts, "ram_total", 0)):
                # 0.11.0, expert_source_complement.cpp, kPinnedArenaRoofPercent.
                pin_limit = opts.ram_total * 45 // 100
            with _gpu_plan:
                answer, mode = placement(opts, family, query, pin_limit)
                if draft and answer["reason"] in ("RESOURCE_INSUFFICIENT", "RESOURCE_SNAPSHOT_CONFLICT"):
                    # A wider verifier must not make a working configuration
                    # disappear. Keep the model, quality, vision and KV window
                    # identical while checking the original draft settings.
                    draft = ()
                    answer, mode = placement(opts, family, query, pin_limit)
                elif (not draft and answer["status"] == "estimated"
                        and (trial := decode_options(opts, profile, answer))):
                    draft = trial
                    # An unavailable optional verifier can't invalidate
                    # the complete, successful default plan above.
                    try:
                        tuned = interpret(opts, family, query(mode), pin_limit)
                    except (OSError, subprocess.SubprocessError, KeyError, IndexError,
                            TypeError, ValueError, AttributeError):
                        tuned = None
                    if tuned and _draft_fits(opts, answer, tuned, mode, family):
                        if family == "muse":
                            answer = tuned
                        else:
                            table = answer.get("tableDiskBytes", 0)
                            answer = dict(tuned, tableDiskBytes=table, ssdBytes=table + tuned.get("expertDiskBytes", 0))
                    else:
                        draft = ()
            if draft:
                answer["decodeOptions"] = draft
            if vision:
                answer["vision"] = True
            if paths and not opts.preflight and answer["status"] == "estimated":
                opts._basalt_launch = (mode, draft, launch_key(opts, profile, paths, build, mode, vision, draft))
            return answer
    except MissingDraftIndex:
        return result("unknown", "NATIVE_PARTIAL_FIT_DSPARK")
    except PlanningDiskError as exc:
        return result("blocked", exc.code, **({"metadataGapBytes": exc.gap} if exc.gap else {}))
    except (TimeoutError, subprocess.TimeoutExpired):
        return result("unknown", "PLAN_TIMEOUT")
    except OSError as exc:
        if reason == "METADATA_UNAVAILABLE":
            return result("blocked", disk_error(exc).code)
        return result("unknown", reason)
    except (http.client.HTTPException, subprocess.SubprocessError,
            KeyError, IndexError, TypeError, ValueError, AttributeError):
        return result("unknown", reason)


def start(opts, profile, paths, work, private_api):
    build = basalt_runtime.for_profile(profile, opts.cc, opts.unified)
    mode, draft, reviewed = getattr(opts, "_basalt_launch", None) or (None, (), None)
    if not build or not paths or opts.preflight or opts.max_vram_mb or opts.max_ram_mb:
        raise RuntimeError("Full model plan required for this configuration")
    vision = dynamic_vision(profile, build, paths[0])
    if reviewed != launch_key(opts, profile, paths, build, mode, vision, draft):
        raise RuntimeError("Full model plan required for this configuration")
    opts._basalt_launch = None
    root = getattr(opts, "component_root", None) or ROOT
    module_root = root / build["root"] / "basalt"
    sys.path.insert(0, str(module_root))
    from serve import handler, server
    if any(Path(m.__file__).resolve().parent != module_root / "serve" for m in (handler, server)):
        raise RuntimeError("Wrong local serving component")
    private_api(handler, opts.model, opts.ctx, "basalt", vision)
    sys.argv = ["idletoken-local", "--engine-bin", str(basalt_runtime.program(build, root)), "--model", str(paths[0]),
                "--host", "127.0.0.1", "--port", str(opts.port), "--alias", opts.model,
                *(["--vision", "dynamic", "--image-remote-only", "--vision-cache-mib", "0"] if vision else []),
                *flags(profile["family"], opts.ctx, mode, build["component"]), *draft]
    return server.main()
