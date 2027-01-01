"""Read-only statistics for the running model. Never feed these back into placement."""
import ctypes as ct
import os
import sys
import time
from threading import Lock


def _dedicated_windows(pid):
    # NVML normally reports NOT_AVAILABLE for per-process VRAM under WDDM.
    # PDH's English names work on localized Windows. Do not use GPU committed
    # memory here: it includes the shared system-memory segment.
    class Item(ct.Structure):
        _fields_ = [("name", ct.c_wchar_p), ("status", ct.c_uint32), ("value", ct.c_int64)]

    pdh = ct.WinDLL("pdh.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    query, counter = ct.c_void_p(), ct.c_void_p()
    if pdh.PdhOpenQueryW(None, 0, ct.byref(query)):
        return None
    try:
        path = r"\GPU Process Memory(*)\Dedicated Usage"
        if (pdh.PdhAddEnglishCounterW(query, path, 0, ct.byref(counter))
                or pdh.PdhCollectQueryData(query)):
            return None
        size, count = ct.c_uint32(), ct.c_uint32()
        read = pdh.PdhGetFormattedCounterArrayW
        args = (counter, 0x400, ct.byref(size), ct.byref(count))  # PDH_FMT_LARGE
        read(*args, None)
        if not 0 < size.value <= 4 << 20:
            return None
        buf = ct.create_string_buffer(size.value)
        if read(*args, buf) or count.value * ct.sizeof(Item) > len(buf):
            return None
        values = [it.value for it in (Item * count.value).from_buffer(buf)
                  if it.status in (0, 1) and it.name and it.name.startswith(f"pid_{pid}_")
                  and it.value >= 0]
        return sum(values) if values else None
    finally:
        pdh.PdhCloseQuery(query)


class _GpuProcess(ct.Structure):
    _fields_ = [("pid", ct.c_uint), ("used", ct.c_uint64),
                ("gpu_instance", ct.c_uint), ("compute_instance", ct.c_uint)]


def _nvidia(pid):
    """Device zero is the desktop's only compute device. Unknown is not zero."""
    windows = sys.platform == "win32"
    free = used = None
    if windows:
        try:
            used = _dedicated_windows(pid)
        except (AttributeError, OSError):
            pass
    try:
        lib = (ct.WinDLL("nvml.dll", winmode=0x800) if windows
               else ct.CDLL("libnvidia-ml.so.1"))
    except OSError:
        return free, used
    dev = ct.c_void_p()
    if lib.nvmlInit_v2():
        return free, used
    try:
        if lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(dev)):
            return free, used
        mem = (ct.c_uint64 * 3)()  # total, free, used (nvmlMemory_t v1)
        if not lib.nvmlDeviceGetMemoryInfo(dev, ct.byref(mem)) and 0 <= mem[1] <= mem[0] and mem[0]:
            free = mem[1]
        if not used:
            processes = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v3", None)
            if not processes:
                processes = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v2", None)
            if not processes:
                return free, used
            rows = (_GpuProcess * 256)()
            n = ct.c_uint(len(rows))
            if not processes(dev, ct.byref(n), rows) and n.value <= len(rows):
                sizes = [p.used for p in rows[:n.value] if p.pid == pid and p.used < 1 << 53]
                if sizes:
                    used = sum(sizes)
        return free, used
    finally:
        lib.nvmlShutdown()


def _bytes(value):
    return value if type(value) is int and 0 <= value < 1 << 53 else None


def _disk(info, table, complete):
    # Only the serving engine knows how many experts remain exclusively
    # file-backed. Neither the preflight spill estimate nor cumulative IO is
    # a measurement. A known table with an unknown remainder is a lower bound.
    spill = _bytes(info.get("spill_bytes"))
    if spill is None and info.get("spill_experts") == 0:
        spill = 0
    # Strata DeepSeek reports counts, not bytes per expert. Only a fully
    # covered CPU lane establishes a zero remainder without assuming a size.
    if spill is None and info.get("engine_kind") == "ds4":
        cpu, ram = _bytes(info.get("cpu_experts")), _bytes(info.get("ram_experts"))
        if cpu is not None and ram is not None and cpu <= ram:
            spill = 0
    direct = _bytes(table)
    known = (direct or 0) + (spill or 0)
    exact = direct is not None and (complete or spill is not None)
    return {"ssdBytes": known if known or exact else None, "ssdPartial": not exact}


def for_launch(opts, profile, paths, row):
    """Pin only known backing files from this full launch, never a fit estimate."""
    family = profile["family"]
    table = None
    if profile["engine"] == "basalt":
        launch = getattr(opts, "_basalt_launch", None)
        if launch:
            # The adapter checks this exact --ple-io mode again at spawn.
            # The byte length comes from the full model's table descriptor.
            if launch[0] == "direct":
                table = row.get("tableDiskBytes")
            elif launch[0] == "ram":
                table = 0
    elif family == "deepseek":
        # The loaded Strata adapter always passes the standalone Engram
        # file as --engram. Its row cache doesn't allocate another file.
        table = paths[-2].stat().st_size
    elif family == "qwen" and (profile["quant"].startswith("Compact") or sys.platform == "darwin"):
        table = paths[1].stat().st_size
    if family == "muse":
        table = 0
    return sampler(bool(opts.unified), table, complete=family == "muse")


def _sample(engine, proc, unified, table, complete):
    import psutil
    process = psutil.Process(proc.pid)
    if process.ppid() != os.getpid() or proc.poll() is not None:
        return None
    ram = process.memory_info().rss
    available = psutil.virtual_memory().available
    free = used = None
    if not unified:
        try:
            free, used = _nvidia(proc.pid)
        except (OSError, AttributeError):
            pass  # OS permissions or a driver may hide one counter.
    if getattr(engine, "proc", None) is not proc or proc.poll() is not None:
        return None
    return dict(parent=os.getppid(), unified=unified, ramAvailable=_bytes(available), gpuAvailable=_bytes(free),
                ramBytes=_bytes(ram), gpuBytes=_bytes(used),
                **_disk(getattr(engine, "info", None) or {}, table, complete))


def sampler(unified, table=None, complete=False):
    """Bound work even for simultaneous, repeated local property reads."""
    guard = Lock()
    last, stamp, data = None, 0, None

    def read(engine):
        nonlocal last, stamp, data
        with guard:
            proc = getattr(engine, "proc", None)
            if proc is None or proc.poll() is not None:
                return None
            if last is not proc or time.monotonic() - stamp >= 0.75:
                data = _sample(engine, proc, unified, table, complete)
                last, stamp = proc, time.monotonic()
            return data

    return read
