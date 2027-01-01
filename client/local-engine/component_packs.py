"""Build-only. Split a verified staging tree into immutable release assets.

A gzip stream contains the files in manifest order. Names, modes and lengths
come only from the index embedded in the desktop host. There are no archive
paths, links, owners, scripts or permission records to interpret at runtime.
"""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import zlib

import basalt_runtime
import strata_runtime
from public_payload import PayloadAudit, validate_name

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "src-tauri/target/release/components"
BUILD_ONLY = {"stage.py", "build_cuda12.py", "build_linux_ports.py", "component_packs.py"}
INDEX = "components.json"
CHUNK = 1 << 20


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def filename(target, pack):
    return f"IdleToken-{target}-{pack['sha256']}.gz"


def dependency(target, name):
    if target == "macos-arm64":
        return None if name == "muse" else "metal"
    if name == "lapilli" or name.startswith(("cuda12_", "sm60_")):
        return "cuda12"
    return "cuda13"


def programs(target):
    for build in basalt_runtime.BUILDS:
        if target in build["targets"]:
            yield build["component"], basalt_runtime.program(build, Path("."), target.startswith("windows"))
    for family in strata_runtime.FAMILIES:
        yield family, strata_runtime.binary(Path("."), family, 0, target)
        if target in strata_runtime.CUDA12["targets"]:
            for cc in (61, 60):
                name = strata_runtime.component(family, cc)
                if cc == 61 or name.startswith("sm60_"):
                    yield name, strata_runtime.binary(Path("."), family, cc, target)


def groups(root, target):
    binaries = dict(programs(target))
    packs = defaultdict(dict)
    for name, exe in binaries.items():
        packs[name][exe] = root / exe
        build = next((b for b in basalt_runtime.BUILDS if b["component"] == name), None)
        if build:
            prefixes = [Path(build["root"]) / part for part in ("basalt", "data")]
        else:
            family = name.split("_")[-1]
            prefixes = [Path("cuda12" if name.startswith(("sm60_", "cuda12_")) else ".") / family]
        for prefix in prefixes:
            for path in (root / prefix).rglob("*"):
                if path.is_file():
                    packs[name][path.relative_to(root)] = path

    for base in (Path("native"), Path("cuda12/native")):
        for file in (root / base).rglob("*"):
            path = file.relative_to(root)
            if not file.is_file() or path in binaries.values():
                continue
            if target == "macos-arm64":
                owner = "metal" if path.parts[1] == "metal" else "muse"
            else:
                owner = "cuda12" if path.parts[0] == "cuda12" else "cuda13"
            packs[owner][path] = file
    # CUDA notices travel with the libraries even for a Basalt-only download.
    for name in ("cuda12", "cuda13"):
        if name not in packs:
            continue
        prefix = Path("cuda12" if name == "cuda12" else ".")
        for family in strata_runtime.FAMILIES:
            for notice in (root / prefix / family / "licenses").glob("*"):
                if notice.is_file():
                    packs[name][prefix / "notices" / family / notice.name] = notice
        if not any("nvidia" in p.name.lower() for p in packs[name]):
            raise ValueError("Missing CUDA license for " + name)
    covered = {p for group in packs.values() for p in group.values()}
    if any(p.is_symlink() or (p.is_file() and p not in covered) for p in root.rglob("*")):
        raise ValueError("Unassigned native component or unexpected link")
    return packs


def encode(directory, target, files, exe):
    # Include the layout in the content address, even if two upstream
    # programs happen to have identical bytes under different names.
    rows = [dict(path=p.as_posix(), bytes=src.stat().st_size, sha256=digest(src), executable=p == exe)
            for p, src in sorted(files.items(), key=lambda item: item[0].as_posix())]
    layout = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    output = directory / "payload.tmp"
    with output.open("xb") as stream:
        with gzip.GzipFile(filename=layout, fileobj=stream, mode="wb", mtime=0, compresslevel=6) as archive:
            for row in rows:
                audit = PayloadAudit(row["path"])
                source = files[Path(row["path"])]
                if source.is_symlink() or not source.is_file():
                    raise ValueError("Unexpected component link")
                written, check = 0, hashlib.sha256()
                with source.open("rb") as src:
                    for block in iter(lambda: src.read(CHUNK), b""):
                        audit.feed(block)
                        written += len(block)
                        check.update(block)
                        archive.write(block)
                if written != row["bytes"] or check.hexdigest() != row["sha256"]:
                    raise ValueError("Component changed during assembly")
    pack = dict(sha256=digest(output), bytes=output.stat().st_size, files=rows)
    output.rename(directory / filename(target, pack))
    return pack


def check_index(index, target):
    binaries = dict(programs(target))
    if (index["schema"] != 1 or index["target"] != target
            or index["version"] != json.loads((HERE.parent / "package.json").read_text())["version"]
            or index["lockSha256"] != digest(HERE / "runtime.lock.json")):
        raise ValueError("Wrong desktop component index")
    shared = {dependency(target, name) for name in binaries} - {None}
    if index["packs"].keys() != binaries.keys() | shared:
        raise ValueError("Wrong desktop component set")
    for name, pack in index["packs"].items():
        files = {f["path"] for f in pack["files"]}
        exe = [f["path"] for f in pack["files"] if f["executable"]]
        if (not files or len({p.casefold() for p in files}) != len(pack["files"])
                or not 0 < pack["bytes"] < (2 << 30)
                or not re.fullmatch("[a-f0-9]{64}", pack["sha256"])
                or exe != ([binaries[name].as_posix()] if name in binaries else [])
                or pack["shared"] != (dependency(target, name) if name in binaries else None)):
            raise ValueError("Invalid component " + name)
        for member in pack["files"]:
            path = member["path"]
            validate_name(path)
            if (not re.fullmatch("[a-f0-9]{64}", member["sha256"])
                    or not 0 <= member["bytes"] <= (2 << 30)
                    or any(c in path for c in "\\:\0") or set(path.split("/")) & {"", ".", ".."}
                    or re.fullmatch(r"libcuda\.so(\..*)?|nvcuda(64)?\.dll", Path(path).name, re.I)):
                raise ValueError("Unsafe component file " + path)
        if pack["shared"] and files.intersection(f["path"] for f in index["packs"][pack["shared"]]["files"]):
            raise ValueError("Component shadows a shared dependency")
        if name in ("cuda12", "cuda13"):
            major = name[-2:]
            # The pinned Windows CUDA 13 programs import cuBLAS and cuBLASLt,
            # without a separate cudart DLL. Staging checks actual PE imports
            # too, so a dynamic runtime can never be supplied by the build PC.
            windows = target.startswith("windows")
            libs = ["cublas", "cublasLt"]
            if not (windows and major == "13"):
                libs.append("cudart")
            prefix = "cuda12/native/" if major == "12" else "native/"
            required = {prefix + (f"{lib}64_{major}.dll" if windows else f"lib{lib}.so.{major}")
                        for lib in libs}
            if not required.issubset(files):
                raise ValueError("Incomplete " + name)
        for build in basalt_runtime.BUILDS:
            if build["component"] == name:
                if any(p.as_posix() not in files for p in basalt_runtime.payload(build, Path("."), target)):
                    raise ValueError("Incomplete " + name)


def verify_asset(target, pack, directory, destination=None):
    """Optionally extract one verified build artifact for an isolated smoke run."""
    verify_archive(directory / filename(target, pack), pack, destination)


class _SingleGzip:
    """Bound each inflate operation. Accept exactly one complete gzip stream."""
    def __init__(self, source):
        self.source = source
        self.sha = hashlib.sha256()
        self.decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)

    def read(self, size):
        while not self.decoder.eof:
            chunk = self.decoder.unconsumed_tail
            if not chunk:
                chunk = self.source.read(CHUNK)
                if not chunk:
                    raise ValueError("Incomplete gzip stream")
                self.sha.update(chunk)
            try:
                result = self.decoder.decompress(chunk, size)
            except zlib.error as exc:
                raise ValueError("Invalid gzip stream") from exc
            if result:
                return result
        if self.decoder.unused_data or self.source.read(1):
            raise ValueError("Trailing gzip data")
        return b""


def verify_archive(path, pack, destination=None):
    """Check a content-addressed object with the same policy as a named release asset."""
    path = Path(path)
    if (path.is_symlink() or not path.is_file() or type(pack["bytes"]) is not int
            or not 0 < pack["bytes"] < 2 << 30 or path.stat().st_size != pack["bytes"]
            or digest(path) != pack["sha256"] or not pack["files"]):
        raise ValueError("Invalid component asset " + path.name)
    with path.open("rb") as source:
        stream = _SingleGzip(source)
        names = set()
        for row in pack["files"]:
            audit = PayloadAudit(row["path"])
            key = row["path"].casefold()
            if key in names:
                raise ValueError("Duplicate component member")
            names.add(key)
            if type(row["bytes"]) is not int or not 0 <= row["bytes"] <= 2 << 30:
                raise ValueError("Invalid component size")
            out = None
            if destination is not None:
                file = destination / row["path"]
                if any(parent.is_symlink() for parent in file.parents if parent == destination
                       or destination in parent.parents):
                    raise ValueError("Unexpected component directory link")
                file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                out = file.open("xb")
            try:
                remaining, h = row["bytes"], hashlib.sha256()
                while remaining:
                    block = stream.read(min(CHUNK, remaining))
                    if not block:
                        raise ValueError("Short component asset")
                    remaining -= len(block)
                    h.update(block)
                    audit.feed(block)
                    if out:
                        out.write(block)
                if h.hexdigest() != row["sha256"]:
                    raise ValueError("Invalid member " + row["path"])
            finally:
                if out:
                    out.close()
            if destination is not None and row["executable"]:
                file.chmod(0o700)
        if stream.read(1) or stream.sha.hexdigest() != pack["sha256"]:
            raise ValueError("Trailing or changed component data")


def verify_assets(index, directory):
    expected = {filename(index["target"], p) for p in index["packs"].values()}
    if {p.name for p in directory.glob("*.gz")} != expected:
        raise ValueError("Missing or stale component assets")
    for pack in index["packs"].values():
        verify_asset(index["target"], pack, directory)


def publish(root, target, bootstrap, output):
    if output.resolve() == bootstrap.resolve() or bootstrap.resolve() in output.resolve().parents:
        raise ValueError("Component downloads must be outside installer resources")
    programs_by_id = dict(programs(target))
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / target
        folder.mkdir()
        index = dict(schema=1, target=target, lockSha256=digest(HERE / "runtime.lock.json"),
                     version=json.loads((HERE.parent / "package.json").read_text())["version"], packs={})
        for name, files in groups(root, target).items():
            pack = encode(folder, target, files, programs_by_id.get(name))
            pack["shared"] = dependency(target, name) if name in programs_by_id else None
            index["packs"][name] = pack
        check_index(index, target)
        (bootstrap / INDEX).write_text(json.dumps(index, sort_keys=True, separators=(",", ":")) + "\n",
                                       encoding="utf-8")
        shutil.copyfile(bootstrap / INDEX, folder / INDEX)
        if output.exists():
            if output.is_symlink() or not (output / INDEX).is_file():
                raise ValueError("Refusing to replace an unrelated component folder")
            old = json.loads((output / INDEX).read_text(encoding="utf-8"))
            if old.get("target") != target or {p.name for p in output.iterdir()} != (
                    {INDEX} | {filename(target, p) for p in old["packs"].values()}):
                raise ValueError("Unexpected files in the component folder")
            output.rename(Path(tmp) / "previous")
        folder.rename(output)
