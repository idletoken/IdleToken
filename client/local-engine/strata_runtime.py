"""Resolve the same Strata program for planning, preparation and serving."""
import sys

import basalt_runtime


CUDA12 = basalt_runtime.CATALOG["cuda12"]
FAMILIES = ("muse", "qwen", "flash", "deepseek")


def decode_options(profile, opts, row):
    """Policy for the actual placement. The native planner owns capacity."""
    family = profile["family"]
    if (family not in ("muse", "flash", "deepseek")
            or not basalt_runtime.reviewed_profile(opts, profile, component(family, opts.cc))):
        return ()
    if opts.unified:
        # A resident pool can afford to verify longer DSpark proposals.
        # The Engram table is read independently and is not a cold expert.
        # A partial cache, CPU lane or other runtime retains its own policy.
        total = row.get("expertTotalBytes")
        if (family == "deepseek" and basalt_runtime.TARGET == "linux-arm64"
                and opts.cc not in CUDA12["cc"] and row.get("status") == "estimated"
                and row.get("dsparkMode") == "on" and not row.get("cpuWork")
                and row.get("expertDiskBytes") == 0 and type(total) is int and total > 0
                and row.get("expertGpuBytes") == total
                and 0 < (row.get("ramBytes") or 0) <= opts.ram):
            return ("--dspark", "on", "--dspark-conf", "0.35", "--suffix-lookahead", "on")
        return ()
    if (family == "deepseek" and row.get("dsparkMode") in ("on", "auto")
            and row.get("cpuWork") == "experts" and row.get("expertGpuBytes") is not None
            and row["expertGpuBytes"] < (row.get("expertTotalBytes") or 0)):
        # The upstream fit can request unconditional drafting even when
        # most experts are on the host. Keep its full allocation budget and
        # let the loader compare actual weight bytes against live GPU room.
        return ("--dspark", "auto")
    if family == "muse" and row.get("dflash") and row.get("cpuWork") in ("selector", "ffn+selector"):
        # The host already scores the full 15-token chain. A resident
        # trunk can verify it with the anchor in one INT8 TC tile. Keep
        # shorter offers for CPU FFN, unmeasured fits and older backends.
        resident = (row["cpuWork"] == "selector" and row.get("placement") == "resident"
                    and row.get("reason") == "MUSE_COARSE_FIT" and opts.cc >= 75
                    and row.get("effectiveContext") == opts.ctx
                    and 0 < (row.get("gpuBytes") or 0) <= opts.vram
                    and 0 < (row.get("ramBytes") or 0) <= opts.ram and row.get("ssdBytes") == 0)
        return ("--draft-k", "15" if resident else "7")
    if (family == "flash" and row.get("placement") == "hybrid"
            and row.get("fitsGpu") is True and row.get("expertSlots") is not None):
        from strata_control import drafting
        slots = row["expertSlots"]
        # Use the pinned engine's confidence curve. Fewer resident slots
        # make long verification chains across PCIe more expensive.
        threshold = drafting.conf_for("cuda", slots)
        extra = ("--draft-conf", f"{threshold:.2f}")
        # Overlap swaps only when a complete host arena can back them.
        # With disk misses or a mostly resident cache keep native autotuning.
        if row.get("fullArena") and row.get("expertDiskBytes") == 0 and 0 < slots < drafting.MAX_SLOTS // 2:
            extra += ("--adapt-async", "1")
        return extra
    return ()


def tune_decode(args, profile, opts, row):
    """Apply reviewed generation options after fit, before the launch audit."""
    extra = decode_options(profile, opts, row)
    if "--draft-k" in extra and "--draft" not in args:
        raise ValueError("MUSE_PLAN_MISMATCH")
    if "--dspark" in extra and (args.count("--dspark-gguf") != 1 or "--profile-readonly" not in args):
        raise ValueError("DEEPSEEK_PLAN_MISMATCH")
    if "--draft-conf" in extra:
        if args.count("--draft-conf") != 1 or args.count("--draft") != 1:
            raise ValueError("FLASH_PLAN_MISMATCH")
        index = args.index("--draft") + 1
        if index >= len(args) or args[index] != "dflash2":
            raise ValueError("FLASH_PLAN_MISMATCH")
    for flag, value in zip(extra[::2], extra[1::2], strict=True):
        if flag in args:
            i = args.index(flag)
            if args.count(flag) != 1 or i + 1 >= len(args) or args[i + 1].startswith("--"):
                raise ValueError("DECODE_OPTION_MISMATCH")
            args[i + 1] = value
        else:
            args.extend((flag, value))


def supported(cc, unified, total):
    return (cc in CUDA12["cc"] and basalt_runtime.TARGET in CUDA12["targets"]
            and not unified and total >= 8_000_000_000)


def library_dir(root, cc):
    return (root / CUDA12["root"] if cc in CUDA12["cc"] else root) / "native"


def libraries(root, target):
    names = (("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll")
             if target.startswith("windows-") else
             ("libcublas.so.12", "libcublasLt.so.12", "libcudart.so.12"))
    for name in names:
        yield root / CUDA12["root"] / "native" / name


def family_for(profile, metal):
    if profile["family"] == "qwen" and profile["quant"].startswith("Compact") and not metal:
        return "flash"  # Q4S v6 requires the full main engine.
    return profile["family"]


def component(family, cc):
    if cc == 60 and family in CUDA12["sm60Families"]:
        return "sm60_" + family
    return ("cuda12_" if cc in CUDA12["cc"] else "") + family


def binary(root, family, cc, target):
    if family not in FAMILIES:
        raise ValueError("Invalid component")
    if cc in CUDA12["cc"] and target not in CUDA12["targets"]:
        raise ValueError("Unsupported CUDA 12 host")
    folder = library_dir(root, cc)
    if component(family, cc).startswith("sm60_"):
        folder = folder.parent / "sm60" / "native"
    return folder / ("idletoken-" + family + (".exe" if target.startswith("windows-") else ""))


def program(root, profile, opts, metal=None):
    if metal is None:
        metal = sys.platform == "darwin"
    return binary(root, family_for(profile, metal), opts.cc, basalt_runtime.TARGET)
