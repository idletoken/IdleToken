"""Private Strata conversions. Only the per-user receipt publishes a generation.

Rust verifies the pinned sources before launching this process. Derived files
are not trusted on the strength of a marker or manifest in the model folder.
No prompt, request, launch argv or executable is ever loaded from this cache.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MARKER = b"IdleToken-Qwen4-v1"  # weights.rs prepared_cache, including Flash
RECIPE = "strata-conversion-v3"
LEGACY = "strata-conversion-v2"


def _check(path, directory=False, private=False, source=None):
    md = path.lstat()
    if (getattr(md, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not (stat.S_ISDIR(md.st_mode) if directory else stat.S_ISREG(md.st_mode))
            or (not directory and md.st_nlink != 1 and not (
                source is not None and os.path.samestat(md, source.lstat())))):
        raise ValueError("CACHE_UNSAFE_PATH")
    if private and os.name != "nt" and (md.st_uid != os.getuid() or md.st_mode & 0o022):
        raise ValueError("CACHE_UNSAFE_PERMISSIONS")
    return md


def _parents(path):
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("CACHE_UNSAFE_PATH")
    for parent in reversed(path.parents):
        _check(parent, directory=True)


def _receipts(opts, create):
    # The manager supplies this trusted path before sandboxing HOME.
    root = getattr(opts, "cache", None)
    if not isinstance(root, Path):
        raise ValueError("CACHE_USER_DIRECTORY")
    _parents(root)
    if create:
        root.mkdir(mode=0o700, exist_ok=True)
    _check(root, directory=True, private=True)
    receipts = root / "strata"
    if create:
        receipts.mkdir(mode=0o700, exist_ok=True)
    _check(receipts, directory=True, private=True)
    return receipts


def _stamp(md):
    return md.st_dev, md.st_ino, md.st_size, md.st_mtime_ns, md.st_ctime_ns


def _open_stamp(md):
    # The embedded Windows 3.12 runtime can report creation time through
    # lstat().st_ctime_ns and change time through fstat().st_ctime_ns.
    # Compare creation time across APIs and change time within each API.
    if os.name == "nt" and hasattr(md, "st_birthtime_ns"):
        return (*_stamp(md)[:-1], md.st_birthtime_ns)
    return _stamp(md)


def _digest(path):
    before = _check(path)
    with path.open("rb") as src:
        opened = os.fstat(src.fileno())
        if _open_stamp(opened) != _open_stamp(before):
            raise ValueError("CACHE_CHANGED")
        result = hashlib.file_digest(src, "sha256").hexdigest()
        if _stamp(os.fstat(src.fileno())) != _stamp(opened):
            raise ValueError("CACHE_CHANGED")
    if _stamp(before) != _stamp(_check(path)):
        raise ValueError("CACHE_CHANGED")
    return result


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _inventory(out, verify=True, marker=None):
    entries = {}

    def visit(folder, depth):
        _check(folder, directory=True)
        if depth > 12:
            raise ValueError("CACHE_UNSAFE_TREE")
        for child in folder.iterdir():
            if child == marker:
                continue
            name = child.relative_to(out).as_posix()
            if stat.S_ISDIR(child.lstat().st_mode):
                entries[name] = None
                visit(child, depth + 1)
            else:
                md = _check(child)
                entries[name] = _digest(child) if verify else _stamp(md)
    visit(out, 0)
    return _hash(entries)


@contextmanager
def _exclusive(path):
    try:
        path.touch(mode=0o600, exist_ok=False)
    except FileExistsError:
        pass
    md = _check(path, private=True)
    with path.open("r+b") as lock:
        if _open_stamp(md) != _open_stamp(os.fstat(lock.fileno())):
            raise ValueError("CACHE_CHANGED")
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield  # closing releases the lock, including on process death


def _publish(path, value):
    tmp = path.with_suffix(".tmp")
    if tmp.exists() or tmp.is_symlink():
        _check(tmp, private=True)
        tmp.unlink()
    with open(tmp, "x", encoding="ascii",
              opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def _sources(paths, profile):
    import basalt_runtime as runtime
    catalog = (runtime.CATALOG if runtime.RUNTIME else
               json.loads((ROOT / "catalog.json").read_text(encoding="utf-8")))
    rows = []
    base = paths[0].parents[len(Path(catalog["assets"][profile["files"][0]]["file"]).parts) - 1]
    for path, key in zip(paths, profile["files"], strict=True):
        _parents(path)
        asset = catalog["assets"][key]
        source = None
        if runtime.MODEL_STORE:
            source = Path(runtime.MODEL_STORE) / asset["sha256"]
            _parents(source)
            _check(source.parent, directory=True, private=True)
        # Only the exact, pre-verified blob can have a second logical name.
        md = _check(path, source=source)
        if md.st_size != asset["bytes"] or path != base / asset["file"]:
            raise ValueError("WEIGHTS_CHANGED")
        rows.append((str(path), asset["sha256"], _stamp(md)))
    return rows


def _remove(out):
    # Only generation names from the separate receipt are eligible for removal.
    _parents(out)
    _inventory(out, verify=False)
    shutil.rmtree(out)


@dataclass(frozen=True)
class _Layout:
    directory: Path
    cache: Path
    state: Path
    identity: str
    legacy: Path
    legacy_identity: str
    sources: list


def _runtime_inputs(profile, opts):
    """Bind the selected program, its libraries and the conversion tools.

    The old digest covers the entire lock. Keep its exact calculation for
    read-only migration. Adding another unrelated engine to a v3 catalog
    must leave the active conversion usable.
    """
    import basalt_runtime as runtime
    import strata_runtime
    family = strata_runtime.family_for(profile, sys.platform == "darwin")
    name = strata_runtime.component(family, opts.cc)
    if runtime.RUNTIME:
        text = runtime.RUNTIME["lockText"].encode()
        pack = runtime.component_identity(name)
        legacy = [hashlib.sha256(text).hexdigest(), pack]
    else:
        path = ROOT / "runtime.lock.json"
        legacy = _digest(path)
        text = path.read_bytes()
        if hashlib.sha256(text).hexdigest() != legacy:
            raise ValueError("CACHE_CHANGED")
        # Development trees may precede component packaging.
        pack = None
        index = ROOT / "components.json"
        if index.exists() or index.is_symlink():
            _check(index)
            data = json.loads(index.read_bytes())
            if data["target"] != runtime.TARGET:
                raise ValueError("COMPONENT_NOT_AVAILABLE")
            packs = data["packs"]
            program = packs[name]
            shared = program["shared"]
            pack = [program["sha256"], packs[shared]["sha256"] if shared else None]
    lock = json.loads(text)
    target = lock[runtime.TARGET]
    selected = [runtime.TARGET, name, target[name], pack, lock.get("source"),
                target.get("python"), target.get("wheels")]
    return selected, legacy


def _identity(paths, profile, backend, opts, component, create):
    directory = Path(str(paths[0]) + ".it-cache")
    sources = _sources(paths, profile)
    selected, old = _runtime_inputs(profile, opts)
    adapter = _digest(ROOT / "strata_adapter.py")
    inputs = [sources, profile["key"], profile["quant"], profile.get("build"),
              backend, sys.platform, opts.cc, opts.unified, component]
    identity = _hash([RECIPE, *inputs, profile["family"], profile.get("catalogFamily"),
                      selected, adapter])
    previous = _hash([LEGACY, *inputs, old, adapter])
    receipts = _receipts(opts, create)
    if receipts.is_relative_to(directory) or directory.is_relative_to(receipts):
        raise ValueError("CACHE_UNSAFE_PATH")
    normalized = os.path.normcase(str(directory))
    legacy = receipts / _hash(normalized)
    if os.name == "nt":
        normalized = normalized.removeprefix("\\\\?\\")
    cache = receipts / hashlib.sha256(normalized.encode()).hexdigest()
    state = receipts / (cache.name + "-" + identity)
    return _Layout(directory, cache, state, identity, legacy, previous, sources)


def _read_state(state, layout, legacy):
    md = _check(state, private=True)
    if md.st_size > 4096:
        raise ValueError("CACHE_INVALID_RECEIPT")
    with state.open("rb") as stream:
        data = stream.read(4097)
        if len(data) != md.st_size or _open_stamp(md) != _open_stamp(os.fstat(stream.fileno())):
            raise ValueError("CACHE_CHANGED")
    def unique(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("CACHE_INVALID_RECEIPT")
        return value
    prev = json.loads(data.decode("ascii"), object_pairs_hook=unique)
    prefix = "v2-" if legacy else "v3-"
    if (not isinstance(prev, dict) or not isinstance(prev.get("generation"), str)
            or not re.fullmatch(prefix + "[0-9a-f]{24}", prev["generation"])):
        raise ValueError("CACHE_INVALID_RECEIPT")
    pending = {"generation"}
    if not legacy:
        pending.update(("schema", "cache", "identity"))
        if (type(prev.get("schema")) is not int or prev["schema"] != 3
                or prev.get("cache") != layout.cache.name or prev.get("identity") != layout.identity
                or prev["generation"][3:15] != layout.identity[:12]):
            raise ValueError("CACHE_INVALID_RECEIPT")
    if set(prev) != pending:
        proofs = {"identity", "digest", "metadata"}
        if (set(prev) != pending | proofs or
                not all(isinstance(prev[k], str) and re.fullmatch("[0-9a-f]{64}", prev[k])
                        for k in proofs)):
            raise ValueError("CACHE_INVALID_RECEIPT")
    return prev


def _records(layout):
    for state, legacy in ((layout.state, False), (layout.legacy, True)):
        if state.exists() or state.is_symlink():
            prev = _read_state(state, layout, legacy)
            if legacy and prev.get("identity") != layout.legacy_identity:
                continue
            out = layout.directory / prev["generation"]
            if out.exists() or out.is_symlink():
                _check(out, directory=True, private=True)
                marker = out / ".idletoken-converting"
                if legacy or not (marker.exists() or marker.is_symlink()):
                    if "digest" not in prev:
                        raise ValueError("CACHE_INVALID_RECEIPT")
                    marker = None
                elif (_check(marker, private=True).st_size != 64
                      or marker.read_bytes() != layout.identity.encode("ascii")):
                    raise ValueError("CACHE_INVALID_RECEIPT")
                yield out, prev, legacy, marker


def _owned(directory):
    _parents(directory)
    _check(directory, directory=True, private=True)
    marker = directory / ".idletoken-prepared"
    if _check(marker).st_size != len(MARKER) or marker.read_bytes() != MARKER:
        raise ValueError("CACHE_NOT_OWNED")


def hit(paths, profile, backend, opts, component):
    """Read-only metadata hint for disk planning. Never sufficient for launch."""
    try:
        layout = _identity(paths, profile, backend, opts, component, False)
        _owned(layout.directory)
        return any("digest" in prev and prev["metadata"] == _inventory(out, False, marker)
                   for out, prev, _, marker in _records(layout))
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False


@contextmanager
def prepared(paths, profile, backend, opts, component, convert):
    layout = _identity(paths, profile, backend, opts, component, True)
    directory = layout.directory
    # Both the storage manager and a previous app version must observe a
    # live conversion. Retain both exclusions for the whole service lifetime.
    with _exclusive(layout.cache.with_suffix(".lock")), _exclusive(layout.legacy.with_suffix(".lock")):
        marker = directory / ".idletoken-prepared"
        try:
            directory.mkdir(mode=0o700)
        except FileExistsError:
            pass
        else:
            with marker.open("xb") as f:
                f.write(MARKER)
        _owned(directory)
        for out, prev, legacy, marker in _records(layout):
            if "digest" not in prev:
                # Only this identity's unfinished conversion is reclaimable.
                _remove(out)
                continue
            if prev["digest"] == _inventory(out, marker=marker):
                if layout.sources != _sources(paths, profile):
                    raise ValueError("WEIGHTS_CHANGED")
                if marker is not None:
                    marker.unlink()  # Interrupted after receipt publication.
                yield out
                return
            if not legacy:
                # Keep the damaged output separate for inspection. Never
                # remove unknown files or a different build's conversion.
                quarantine = directory / (".invalid-" + out.name)
                if quarantine.exists() or quarantine.is_symlink():
                    raise ValueError("CACHE_INVALID_RECEIPT")
                out.rename(quarantine)

        if shutil.disk_usage(directory).free < profile["prepare"] * (1 << 20):
            raise ValueError("WEIGHTS_DISK_SPACE")
        # iq_pack embeds absolute paths. Keep the random generation name fixed.
        # A pending receipt enables recovery without publishing any partial tree.
        generation = "v3-" + layout.identity[:12] + secrets.token_hex(6)
        out = directory / generation
        receipt = dict(schema=3, generation=generation, cache=layout.cache.name,
                       identity=layout.identity)
        out.mkdir(mode=0o700)
        try:
            marker = out / ".idletoken-converting"
            with open(marker, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
                stream.write(layout.identity.encode("ascii"))
            _publish(layout.state, receipt)
            # A killed converter leaves any spill files inside this same
            # unpublished generation, reclaimable on the next launch.
            with tempfile.TemporaryDirectory(dir=out, prefix=".scratch-") as scratch:
                convert(out, scratch)
            for name in ("pack/tokenizer/vocab.json", "pack/native_experts.txt", "pack/dense.bin"):
                if not _check(out / name).st_size:
                    raise ValueError("CACHE_INCOMPLETE")
            _owned(directory)
            # Keep the pending proof throughout the potentially long hash.
            # A crash before publication can then reclaim the incomplete copy.
            metadata = _inventory(out, False, marker)
            digest = _inventory(out, marker=marker)
            if metadata != _inventory(out, False, marker):
                raise ValueError("CACHE_CHANGED")
            if layout.sources != _sources(paths, profile):
                raise ValueError("WEIGHTS_CHANGED")
            _publish(layout.state, dict(receipt, digest=digest, metadata=metadata))
        except BaseException:
            _remove(out)
            raise
        marker.unlink()
        yield out
