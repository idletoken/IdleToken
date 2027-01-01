"""Materialize only the authenticated metadata used by Basalt 0.11.0 --gpu-plan."""
from concurrent.futures import Future, TimeoutError as FutureTimeout
from contextlib import contextmanager, ExitStack
import errno
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import re
import stat
import struct
import sys
import tempfile
from threading import Lock, Thread
import time
from urllib.parse import quote, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from basalt_pins import DSPARK_INDEXES, HEADERS
from basalt_runtime import CATALOG, METADATA

# New immutable packs can carry coverage for their preflight ranges as data.
HEADERS = {**HEADERS, **{key: (row["size"], row["digest"])
                         for key, row in METADATA.get("headers", {}).items()}}
DSPARK_INDEXES = {**DSPARK_INDEXES,
                  **{key: (row["size"], row["bytes"], row["digest"])
                     for key, row in METADATA.get("indexes", {}).items()}}

# Capture the host policy before serve_local cleans inherited variables.
OFFLINE = os.environ.get("IDLETOKEN_DISTRIBUTION_OFFLINE") == "1"
HEADER = 65536
MIB = 1 << 20
KEEP = {"meta", "dense.index", "experts.layout", "mtp/dense.index", "mtp/draft_vocab", "stq.layout"}


def check(ok):
    if not ok:
        raise ValueError("Invalid planning metadata")


class MissingDraftIndex(ValueError):
    """A draft-aware native plan would silently omit unverified weights."""


class PlanningDiskError(ValueError):
    """Only bounded diagnostics may leave the local planner."""
    def __init__(self, code, gap=None):
        super().__init__(code)
        self.code = code
        self.gap = gap


def disk_error(exc):
    if (exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)) or
            getattr(exc, "winerror", None) in (39, 112, 1295)):
        return PlanningDiskError("DISK_SPACE")
    return PlanningDiskError("DISK_UNAVAILABLE")


def _directory(head, total, *, require_dspark=False):
    check(len(head) == HEADER and HEADER < total <= 512 * 1024 * MIB)
    magic, version, count, length, part, extra = struct.unpack_from("<8sIIQBB", head)
    check(magic == b"BASALTMF" and version in (2, 3) and length == total and not part and not extra)
    check(0 < count <= (HEADER - 64) // 128)
    names, spans, keep = set(), [], []
    for i in range(count):
        raw, offset, size, digest, part = struct.unpack_from("<64sQQ32sB", head, 64 + i * 128)
        name = raw.rstrip(b"\0").decode("ascii")
        check(name and "\0" not in name and name not in names and not part)
        check(offset >= HEADER and size > 0 and offset + size <= total and any(digest))
        names.add(name)
        spans.append((offset, offset + size))
        if name == "dspark/gguf":
            # v0.11.0 silently skips draft memory when its GGUF reader cannot
            # read the tensor directory. Never hand it a hole in this range.
            pin = DSPARK_INDEXES.get(digest.hex())
            if pin is None or pin[0] != size or not 0 < pin[1] < size:
                raise MissingDraftIndex()
            keep.append((offset, pin[1], pin[2]))
        elif name in KEEP or name.startswith("tokenizer/"):
            keep.append((offset, size, digest.hex()))
    spans.sort()
    check(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])))
    check("meta" in names and ("stq" not in names or "stq.layout" in names))
    if require_dspark and "dspark/gguf" not in names:
        raise MissingDraftIndex()
    check(len(keep) <= 24 and sum(s for _, s, _ in keep) <= 64 * MIB)
    return keep, names


def sections(head, total, *, require_dspark=False):
    return _directory(head, total, require_dspark=require_dspark)[0]


def embedded_vision(path, asset):
    """Read the same authenticated directory on sparse and installed packs."""
    pin = HEADERS.get(asset["sha256"])
    if pin is None:
        return False
    total, digest = pin
    with path.open("rb") as f:
        head = f.read(HEADER)
    check(total == asset["bytes"] and hashlib.sha256(head).hexdigest() == digest)
    _, names = _directory(head, total)
    return {"vision/mmproj", "vision/text_vocab"} <= names


class NoRedirect(HTTPRedirectHandler):
    # urllib normally drains the entire redirect body. Close it unread instead.
    def http_error_302(self, req, fp, code, msg, headers):
        return fp

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("Metadata deadline reached")
    return left


def fetch(asset, offset, size, deadline):
    repo, revision = asset["repo"], asset["revision"]
    remote = asset.get("remote") or asset["file"]
    path = f"{repo}/resolve/{revision}/{quote(remote)}"
    sources = [(f"https://huggingface.co/{path}", False),
               (f"https://hf-mirror.com/{path}", False)]
    pin = CATALOG.get("modelScopeRevisions", {}).get(f"{repo}@{revision}")
    if pin is not None:
        check(re.fullmatch("[a-f0-9]{40}", pin))
        query = urlencode({"Revision": pin, "FilePath": remote})
        sources.append((f"https://modelscope.cn/api/v1/models/{repo}/repo?{query}", True))
    # All attempts for this bounded span share the original planning deadline.
    for index, (url, modelscope) in enumerate(sources):
        try:
            return fetch_range(url, asset, offset, size, deadline, modelscope)
        except (OSError, HTTPException, ValueError):
            if index + 1 == len(sources):
                raise
            remaining(deadline)


def fetch_range(url, asset, offset, size, deadline, modelscope):
    span = f"{offset}-{offset + size - 1}"
    mirror = urlsplit(url).hostname == "hf-mirror.com"
    opener = build_opener(ProxyHandler({}), NoRedirect()) if modelscope else build_opener(NoRedirect())
    for _ in range(6):
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        check(parsed.scheme == "https" and parsed.username is None and parsed.password is None
              and parsed.port in (None, 443))
        if modelscope:
            check(host == "modelscope.cn" or re.fullmatch(r"cdn-lfs-cn-[0-9]+\.modelscope\.cn", host))
        else:
            check(host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))
                  or (mirror and (host == "hf-mirror.com" or host.endswith(".hf-mirror.com"))))
        req = Request(url, headers={"Range": "bytes=" + span, "Accept-Encoding": "identity",
                                    "User-Agent": "IdleToken-Metadata/1.0"})
        with opener.open(req, timeout=min(5, remaining(deadline))) as r:
            if r.code in (301, 302, 303, 307, 308):
                check(r.headers.get("Location"))
                url = urljoin(url, r.headers["Location"])
                continue
            check(r.code == 206 and r.headers.get_all("Content-Range") == [f"bytes {span}/{asset['bytes']}"])
            check(r.headers.get("Content-Encoding", "identity") == "identity")
            check(r.headers.get_all("Content-Length", [str(size)]) == [str(size)])
            # Socket timeouts alone reset on every packet. read1 yields
            # after at most one underlying read, even on a trickling body.
            data = bytearray()
            while len(data) <= size:
                remaining(deadline)
                chunk = r.read1(min(256 * 1024, size + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
            check(len(data) == size)
            return data
    raise ValueError("Range redirect limit")


def regular(path, directory=False):
    info = path.lstat()
    check(not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    check(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode))
    return info


# One preflight process handles one model. Several packs may name identical
# tokenizer ranges. Coordinate by authenticated content, never by filename.
_range_locks = {}
_guard = Lock()


@contextmanager
def _locked(digests):
    # Lock in a common order, including when two packs list the same
    # tokenizer parts in different orders. Never wait under the registry lock.
    with _guard:
        locks = [_range_locks.setdefault(k, Lock()) for k in sorted(set(digests))]
    with ExitStack() as stack:
        for lock in locks:
            stack.enter_context(lock)
        yield


def _volume(path, sparse_file):
    """Return the pool, quota-aware writable bytes and allocation unit."""
    info = regular(path, True)
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        name = ctypes.c_wchar_p(str(path))
        root = ctypes.create_unicode_buffer(32768)
        available = ctypes.c_ulonglong()
        sectors, size = ctypes.c_ulong(), ctypes.c_ulong()
        unused1, unused2 = ctypes.c_ulong(), ctypes.c_ulong()
        if not (kernel.GetVolumePathNameW(name, root, len(root))
                and kernel.GetDiskFreeSpaceExW(name, ctypes.byref(available), None, None)
                and kernel.GetDiskFreeSpaceW(root, ctypes.byref(sectors), ctypes.byref(size),
                                             ctypes.byref(unused1), ctypes.byref(unused2))):
            raise ctypes.WinError(ctypes.get_last_error())
        # A sparse NTFS allocation can cover a 64 KiB compression unit.
        block = sectors.value * size.value
        pool, free = info.st_dev or root.value.casefold(), available.value
        if sparse_file and block:
            block = max(block, HEADER)
    else:
        statvfs = os.statvfs(path)
        if statvfs.f_flag & getattr(os, "ST_RDONLY", 1):
            raise PlanningDiskError("DISK_UNAVAILABLE")
        pool, block = info.st_dev, statvfs.f_frsize or statvfs.f_bsize
        free = max(0, statvfs.f_bavail) * block
    if not block or not os.access(path, os.W_OK):
        raise PlanningDiskError("DISK_UNAVAILABLE")
    return pool, free, block


def _extent_bytes(spans, block):
    # Only the blocks intersecting authenticated ranges are materialized.
    # Adjacent or separated ranges can occupy a single shared block.
    end = count = 0
    for offset, size in sorted(spans):
        first = offset // block
        limit = (offset + size + block - 1) // block
        count += max(0, limit - max(end, first))
        end = max(end, limit)
    return count * block


_space_lock = Lock()
_pending = {}


def _release(pool, cost):
    if cost:
        _pending[pool] -= cost
        if not _pending[pool]:
            del _pending[pool]


@contextmanager
def _reserve(cache, missing, folder=None, spans=()):
    """Admit every known write before a network read, across planner threads.

    Only outstanding bytes are reserved. A flush makes a write visible to
    the next free-space probe before its claim is retired, even if the
    sparse file is still serving a native probe. No network under this lock.
    """
    pools, free, claim = {}, {}, {}
    with _space_lock:
        for directory, scratch in ((folder, True), (cache, False)):
            if not directory or not (spans if scratch else missing):
                continue
            pool, available, block = _volume(directory, scratch)
            pools[scratch] = pool, block
            free[pool] = min(free.get(pool, available), available)
            cost = (_extent_bytes(spans, block) if scratch else
                    sum((n + block - 1) // block * block for n in missing.values()))
            claim[pool] = claim.get(pool, 0) + cost
        gap = sum(max(0, cost + _pending.get(pool, 0) - free[pool]) for pool, cost in claim.items())
        if gap:
            raise PlanningDiskError("DISK_SPACE", gap)
        for pool, cost in claim.items():
            _pending[pool] = _pending.get(pool, 0) + cost

    touched = []

    def recheck():
        # Creating the private staging directory and the output inode can
        # consume the last block, or another process can fill a volume.
        with _space_lock:
            current = {}
            for scratch, (pool, block) in pools.items():
                if not claim[pool]:
                    continue
                key, available, unit = _volume(folder if scratch else cache, scratch)
                if (key, unit) != (pool, block):
                    raise PlanningDiskError("DISK_UNAVAILABLE")
                current[pool] = min(current.get(pool, available), available)
            gap = sum(max(0, _pending.get(pool, 0) - n) for pool, n in current.items())
            if gap:
                raise PlanningDiskError("DISK_SPACE", gap)

    def write(f, data, offsets=None):
        scratch = offsets is not None
        pool, block = pools[scratch]
        with _space_lock:
            if scratch:
                previous = _extent_bytes(touched, block)
                touched.extend((p, len(data)) for p in offsets)
                cost = _extent_bytes(touched, block) - previous
            else:
                cost = (len(data) + block - 1) // block * block
            check(0 <= cost <= claim[pool])
            for offset in offsets if scratch else (0,):
                f.seek(offset)
                if f.write(data) != len(data):
                    raise PlanningDiskError("DISK_SPACE")
            f.flush()
            claim[pool] -= cost
            _release(pool, cost)

    try:
        yield write, recheck
    finally:
        with _space_lock:
            for pool, cost in claim.items():
                _release(pool, cost)


def local_range(source, asset, offset, size, digest):
    # An imported file has no verification receipt yet. Only authenticated
    # bytes can be copied into the planner's sparse file, never pass it the
    # imported path or create a full-file receipt here.
    if source is None or not source.is_absolute() or ".." in source.parts:
        return None
    try:
        for parent in reversed(source.parents):
            regular(parent, True)
        if regular(source).st_size != asset["bytes"]:
            return None
        with open(source, "rb", opener=lambda name, flags: os.open(
                name, flags | getattr(os, "O_NOFOLLOW", 0))) as f:
            f.seek(offset)
            data = f.read(size)
        if len(data) == size and hashlib.sha256(data).hexdigest() == digest:
            return data
    except (FileNotFoundError, ValueError):
        pass
    return None


def _existing(cache, asset, offset, size, digest, source):
    path = cache / digest
    try:
        if regular(path).st_size == size:
            with open(path, "rb", opener=lambda name, flags: os.open(
                    name, flags | getattr(os, "O_NOFOLLOW", 0))) as f:
                data = f.read(size + 1)
            if len(data) == size and hashlib.sha256(data).hexdigest() == digest:
                return data
    except FileNotFoundError:
        pass
    return local_range(source, asset, offset, size, digest)


def _download(asset, offset, size, digest, deadline):
    # DNS and a slowly trickling HTTP header can outlive socket timeouts.
    # Only the caller may write files. A late response is discarded and
    # cannot keep this one-shot preflight process alive at shutdown.
    response = Future()

    def download():
        try:
            response.set_result(fetch(asset, offset, size, deadline))
        except Exception as exc:
            response.set_exception(exc)

    remaining(deadline)
    Thread(target=download, daemon=True).start()
    try:
        data = response.result(timeout=remaining(deadline))
    except FutureTimeout as exc:
        # On Python before 3.11 the future raises a distinct timeout class.
        raise TimeoutError("Metadata deadline reached") from exc
    except OSError as exc:
        # Keep transport exceptions separate from local file errors.
        raise ValueError("Metadata transfer failed") from exc
    check(len(data) == size and hashlib.sha256(data).hexdigest() == digest)
    remaining(deadline)
    return data


def _publish(cache, asset, offset, size, digest, deadline, write, recheck):
    if OFFLINE:
        raise ValueError("Required planning metadata is not available offline")
    # Exercise directory and file permissions before starting a transfer.
    with tempfile.TemporaryDirectory(dir=cache) as staging:
        temp = Path(staging) / digest
        with temp.open("xb") as f:
            recheck()
            data = _download(asset, offset, size, digest, deadline)
            write(f, data)
        temp.replace(cache / digest)
    return data


def cached(cache, asset, offset, size, digest, deadline, source=None, folder=None):
    with _locked([digest]):
        data = _existing(cache, asset, offset, size, digest, source)
        if data is not None:
            return data
        # The signed header is the only known span until it has been read.
        with _reserve(cache, {digest: size}, folder, [(offset, size)]) as (write, recheck):
            return _publish(cache, asset, offset, size, digest, deadline, write, recheck)


def sparse(f, total):
    if os.name == "nt":
        import ctypes
        import msvcrt
        # FSCTL_SET_SPARSE must succeed before extending the logical file.
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(f.fileno()))
        returned = ctypes.c_uint32()
        def win_check(ok):
            if not ok:
                error = getattr(ctypes, "GetLastError", lambda: 0)()
                if error:
                    raise disk_error(ctypes.WinError(error))
                raise PlanningDiskError("DISK_UNAVAILABLE")
        win_check(ctypes.windll.kernel32.DeviceIoControl(
            handle, 0x900C4, None, 0, None, 0, ctypes.byref(returned), None))
        # CPython's Windows truncate can extend through _chsize_s, writing
        # zeros across the logical model even on a sparse NTFS file. Set the
        # end directly, before any authenticated ranges have been written.
        check(f.seek(total) == total)
        win_check(ctypes.windll.kernel32.SetEndOfFile(handle))
        check(f.seek(0) == 0 and os.fstat(f.fileno()).st_size == total)
    elif sys.platform.startswith("linux"):
        f.truncate(MIB)
        if os.fstat(f.fileno()).st_blocks != 0 or os.lseek(f.fileno(), 0, os.SEEK_HOLE) != 0:
            raise PlanningDiskError("DISK_UNAVAILABLE")
        f.truncate(total)
    else:
        raise PlanningDiskError("DISK_UNAVAILABLE")


def materialize(asset, cache, folder, *, deadline, require_dspark=False, model_root=None):
    total, digest = HEADERS[asset["sha256"]]
    check(total == asset["bytes"] and cache.is_absolute() and ".." not in cache.parts)
    cache = cache / "basalt-v1"
    for parent in [*reversed(cache.parents), cache]:
        try:
            regular(parent, True)
        except FileNotFoundError:
            parent.mkdir(mode=0o700, exist_ok=True)
            regular(parent, True)
    source = None
    if model_root and model_root.is_absolute() and ".." not in model_root.parts:
        rel = Path(asset["file"])
        check(not rel.anchor and ".." not in rel.parts)
        source = model_root / rel
    path = folder / "plan.basalt"
    with path.open("xb") as f:
        sparse(f, total)
        head = cached(cache, asset, 0, HEADER, digest, deadline, source, folder)
        ranges = sections(head, total, require_dspark=require_dspark)
        spans = [(0, HEADER)]
        by_digest = {}
        for offset, size, sha in ranges:
            spans.append((offset, size))
            expected, offsets = by_digest.setdefault(sha, (size, []))
            check(expected == size)
            offsets.append(offset)
        # Verify each local hit once. The authenticated directory caps
        # this set at 64 MiB, independent of the logical model length.
        hits, missing = {}, {}
        for sha, (size, offsets) in by_digest.items():
            for offset in offsets:
                data = _existing(cache, asset, offset, size, sha, source)
                if data is not None:
                    hits[sha] = data
                    break
            else:
                missing[sha] = size
        with _locked(missing):
            # A sibling may have published one or more of these ranges.
            for sha in list(missing):
                data = _existing(cache, asset, by_digest[sha][1][0], missing[sha], sha, None)
                if data is not None:
                    hits[sha] = data
                    del missing[sha]
            # The header is already cached (or came from local bytes).
            # Its sparse copy and every other known extent still need room.
            with _reserve(cache, missing, folder, spans) as (write, recheck):
                write(f, head, [0])
                for sha in list(hits):
                    write(f, hits.pop(sha), by_digest[sha][1])
                for sha, size in missing.items():
                    offsets = by_digest[sha][1]
                    data = _publish(cache, asset, offsets[0], size, sha, deadline, write, recheck)
                    write(f, data, offsets)
    return path
