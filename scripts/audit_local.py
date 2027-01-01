#!/usr/bin/env python3
"""Verify a built local desktop, its source dependencies and all component artifacts."""
from __future__ import annotations

from email.parser import BytesParser
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / "client"
HOST = CLIENT / "src-tauri"
ENGINE = CLIENT / "local-engine"
OUT = HOST / "target/release"
sys.path.insert(0, str(ENGINE))
import component_packs as packs
from public_payload import PayloadAudit
import stage


def require(ok, description):
    if not ok:
        raise ValueError(description)


def plain(path, directory=False, links=1):
    entry = path.lstat()
    require((stat.S_ISDIR if directory else stat.S_ISREG)(entry.st_mode)
            and not getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            and (directory or entry.st_nlink == links), "Unexpected file type or link")
    return entry


def stamp(entry):
    return (entry.st_dev, entry.st_ino, entry.st_size, entry.st_mode, entry.st_nlink,
            entry.st_mtime_ns, entry.st_ctime_ns)


def matches(path, expected, handle):
    if expected == handle:
        return True
    # CRT handles omit the execute bits Windows infers from a pathname.
    return (os.name == "nt" and path.suffix.lower() in (".exe", ".bat", ".cmd", ".com")
            and expected[3] & 0o111 == 0o111 and stat.S_ISREG(expected[3])
            and handle == (*expected[:3], expected[3] & ~0o111, *expected[4:]))


class Review:
    def __init__(self):
        self.seen = {}

    def observe(self, path, directory=False, links=1):
        entry = plain(path, directory, links)
        current = stamp(entry)
        require(self.seen.setdefault(path, current) == current, "Input changed during review")
        return entry

    def folder(self, path):
        require(path.is_absolute() and path.resolve(strict=True) == path, "Linked build directory")
        self.observe(path, True)
        return path

    def file(self, path, *, limit=None, links=1):
        info = self.observe(path, links=links)
        require(path.resolve(strict=True) == path, "Linked build input")
        if limit is not None:
            require(0 < info.st_size <= limit and not info.st_mode & 0o111,
                    "Unexpected metadata size or permissions")

        digest = hashlib.sha256()
        with path.open("rb") as stream:
            def stable():
                handle = os.fstat(stream.fileno())
                require(not getattr(handle, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                        and matches(path, stamp(info), stamp(handle)),
                        "File replaced during review")
                self.observe(path, links=links)

            stable()
            if limit is None:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
            else:
                data = stream.read(limit + 1)
                require(len(data) == info.st_size, "Metadata changed during review")
            stable()
        if limit is not None:
            return data
        return [info.st_size, bool(info.st_mode & 0o111), digest.hexdigest()]

    def inventory(self, root):
        rows = {}

        def visit(folder):
            for path in self.folder(folder).iterdir():
                name = path.relative_to(root).as_posix()
                if stat.S_ISDIR(path.lstat().st_mode):
                    rows[name] = None
                    visit(path)
                else:
                    rows[name] = self.file(path)

        visit(root)
        require(len({key.casefold() for key in rows}) == len(rows), "Ambiguous file name")
        return rows

    def release_runtime(self, host, files, *, required):
        """Tauri can retain nested output from a previous build. Never merge stale resources."""
        target = host / "target/release/runtime"
        if not required and not os.path.lexists(target):
            return
        names = {p.name for p in self.folder(target).iterdir()}
        if not required and not names:
            return
        require(names == {"local"} and self.inventory(target / "local") == files,
                "Local release and staging runtime differ")

    def finish(self):
        for path, before in self.seen.items():
            self.observe(path, stat.S_ISDIR(before[3]), before[4])


def review_runtime(host):
    review = Review()
    roots = {p.name for p in review.folder(host / "runtime").iterdir()}
    require(roots == {"local"}, "Unexpected staged runtime directory")
    files = review.inventory(host / "runtime/local")
    review.release_runtime(host, files, required=True)
    return review


def ordinary(path, directory=False):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return (not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            and (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)))


CARGO_LOCKS = {".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock"}


def cargo_lock(path):
    """Accept only empty Cargo bookkeeping. Never take, release or write its locks."""
    parent, entry = path.parent.lstat(), path.lstat()
    refuse = "Unexpected Cargo lock"
    require(path.name in CARGO_LOCKS and stat.S_ISREG(entry.st_mode)
            and entry.st_nlink == 1 and entry.st_size == 0 and not entry.st_mode & 0o111
            and not getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            and entry.st_uid == parent.st_uid, refuse)
    if os.name != "nt":
        return entry

    # Windows stat does not identify the owner or enumerate alternate streams.
    # Read metadata only, allowing Cargo to keep its original handles and locks.
    import ctypes as c
    import struct
    kernel = c.WinDLL("kernel32")
    security = c.WinDLL("advapi32")
    open_info = kernel.CreateFileW
    open_info.restype = c.c_void_p

    def owner(item, original, directory):
        # READ_CONTROL | FILE_READ_ATTRIBUTES, share all, OPEN_EXISTING,
        # FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS.
        handle = c.c_void_p(open_info(str(item), 0x20080, 7, None, 3, 0x02200000, None))
        require(handle.value not in (None, c.c_void_p(-1).value), refuse)
        descriptor, sid = c.c_void_p(), c.c_void_p()
        try:
            def query(kind):
                buf = c.create_string_buffer(512)
                require(kernel.GetFileInformationByHandleEx(handle, kind, buf, len(buf)), refuse)
                return buf.raw

            attributes = int.from_bytes(query(9)[:4], "little")  # FileAttributeTagInfo
            require(int.from_bytes(query(18)[8:24], "little") == original.st_ino  # FileIdInfo
                    and not attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    and bool(attributes & stat.FILE_ATTRIBUTE_DIRECTORY) == directory, refuse)
            if not directory:
                streams = query(7)  # A single empty unnamed ::$DATA stream.
                require(struct.unpack_from("<IIq", streams) == (0, 14, 0)
                        and streams[24:38] == "::$DATA".encode("utf-16le"), refuse)
            require(security.GetSecurityInfo(handle, 1, 1, c.byref(sid), None, None, None,
                                             c.byref(descriptor)) == 0 and sid.value, refuse)
            end = item.lstat()
            length = security.GetLengthSid(sid)
            require(os.path.samestat(original, end) and original.st_mode == end.st_mode
                    and original.st_nlink == end.st_nlink and original.st_size == end.st_size
                    and original.st_mtime_ns == end.st_mtime_ns and original.st_ctime_ns == end.st_ctime_ns
                    and original.st_file_attributes == end.st_file_attributes and 8 <= length <= 68, refuse)
            return c.string_at(sid, length)
        finally:
            if descriptor.value:
                kernel.LocalFree(descriptor)
            kernel.CloseHandle(handle)

    require(owner(path, entry, False) == owner(path.parent, parent, True), refuse)
    return entry


def layout(host, target, triple):
    """Keep native outputs isolated, including when a Cargo target is reused."""
    out = host / "target/release"
    windows = target == "windows-x64"
    suffix = ".exe" if windows else ""
    compiler = {"build", "deps", "examples", "incremental", ".fingerprint"}
    files = {"idletoken-local.d", "local-audit.json",
             "idletoken-local" + suffix, "idletoken-coord" + suffix}
    if windows:
        files |= {"WebView2Loader.dll", "idletoken_local.pdb", "idletoken-local.pdb"}
    require(ordinary(out.parent, True) and ordinary(out, True), "Linked build output")
    for item in out.iterdir():
        if item.name in CARGO_LOCKS:
            cargo_lock(item)
        elif item.name in compiler | {"runtime", "components"}:
            require(ordinary(item, True), "Linked output directory")
        else:
            require(item.name in files and ordinary(item), "Unexpected desktop artifact")
    sidecar = f"idletoken-coord-{triple}{suffix}"
    for folder, name, is_dir in [(out / "runtime", "local", True),
                                 (out / "components", target, True),
                                 (host / "binaries", sidecar, False)]:
        require(ordinary(folder, True) and {f.name for f in folder.iterdir()} == {name}
                and ordinary(folder / name, is_dir), "Unexpected native resource")
    require(packs.digest(out / ("idletoken-coord" + suffix)) == packs.digest(host / "binaries" / sidecar),
            "Stale coordinator in desktop output")
    loader = out / "WebView2Loader.dll"
    if windows and (loader.exists() or triple.endswith("-gnu")):
        # x64/WebView2Loader.dll in the Cargo.lock webview2-com-sys 0.38.2 archive.
        require(ordinary(loader) and loader.stat().st_size == 160320 and packs.digest(loader) ==
                "8427b1fc58ec707813e5c0a51eb5d69397bb333250a7b891be4d3b123f1e0f1c",
                "Unexpected Windows WebView loader")


def native_host():
    return next(s[6:] for s in subprocess.check_output(
        ["rustc", "-vV"], text=True).splitlines() if s.startswith("host: "))


def components(runtime):
    raw = (runtime / packs.INDEX).read_bytes()
    index = json.loads(raw)
    target = stage.basalt_runtime.TARGET
    packs.check_index(index, target)
    directory = packs.OUTPUT / target
    require(not directory.is_symlink() and (directory / packs.INDEX).read_bytes() == raw,
            "Build index and component output differ")
    expected = {packs.INDEX, *(packs.filename(target, p) for p in index["packs"].values())}
    require({p.name for p in directory.iterdir()} == expected, "Unexpected file in component output")
    packs.verify_assets(index, directory)
    for name, pack in index["packs"].items():
        notices = [member for member in pack["files"] if member["bytes"] and not member["executable"]
                   and ("license" in Path(member["path"]).name.lower()
                        or "nvidia" in Path(member["path"]).name.lower())]
        require(notices, f"Review missing notice in new component {name}")
    return directory, index


def check_data(name, reader):
    guard = PayloadAudit(name)
    while block := reader.read(1 << 20):
        guard.feed(block)


def check_file(file, relative):
    """Inspect data-only archives in pinned upstream dependencies, never extract them."""
    require(ordinary(file), f"Unexpected link {relative}")
    require(relative.casefold() not in stage.STRATA_CONSOLE_UPDATES,
            f"Unexpected upstream console updater {relative}")
    if relative.startswith(("python/", "packages/", "terminal/")):
        if relative.endswith((".whl", ".npz")):
            with zipfile.ZipFile(file) as source:
                require(sum(i.file_size for i in source.infolist()) <= 256 << 20,
                        "Review unusually large runtime archive")
                for item in source.infolist():
                    if item.is_dir():
                        continue
                    require(not stat.S_ISLNK(item.external_attr >> 16), "Unexpected archive link")
                    with source.open(item) as member:
                        check_data(item.filename, member)
            return
        if relative.endswith((".dat.gz", ".json.gz", ".pkl.gz")):
            with gzip.open(file) as member:
                raw = member.read((128 << 20) + 1)
                require(len(raw) <= 128 << 20, "Review unusually large runtime data")
                check_data(relative[:-3], io.BytesIO(raw))
            return
    with file.open("rb") as stream:
        check_data(relative, stream)


def inspect_tree(root):
    require(ordinary(root, True), f"Linked root {root.name}")
    count = 0
    for path in root.rglob("*"):
        if path.is_dir():
            require(ordinary(path, True), f"Unexpected link in {root.name}")
        else:
            check_file(path, path.relative_to(root).as_posix())
            count += 1
    require(count, f"Missing build output {root.name}")
    return count


def inventory(runtime):
    """Report declared dependency terms, never local paths or environment data."""
    packages = {}
    def record(kind, name, version, license_name, has_file=False):
        if isinstance(license_name, dict):
            license_name = license_name.get("type")
        license_name = license_name or ("see bundled license file" if has_file else "")
        require(name and version and license_name and str(license_name).upper() != "UNLICENSED",
                f"Review missing license for {kind}/{name}")
        packages[f"{kind}/{name}@{version}"] = str(license_name)[:256]
    host = native_host()
    graph = json.loads(subprocess.check_output([
        "cargo", "metadata", "--offline", "--locked", "--format-version", "1",
        "--filter-platform", host, "--features", "custom-protocol"], cwd=HOST))
    for item in graph["packages"]:
        if item["source"] is not None:
            require(item["source"].startswith("registry+") and "crates.io" in item["source"],
                    "Review an unpublished Rust dependency")
        record("cargo", item["name"], item["version"], item["license"], item["license_file"])
    require((CLIENT / "node_modules/.pnpm").is_dir(), "Expected the pnpm dependency tree")
    for pattern in ("*/node_modules/*/package.json", "*/node_modules/@*/*/package.json"):
        for path in (CLIENT / "node_modules/.pnpm").glob(pattern):
            if path.parent.is_symlink():
                continue
            info = json.loads(path.read_bytes())
            record("npm", info["name"], info["version"], info.get("license") or info.get("licenses"),
                   any(f.name.lower().startswith(("license", "licence", "copying")) for f in path.parent.iterdir()))
    for path in (runtime / "packages").glob("*.dist-info/METADATA"):
        info = BytesParser().parsebytes(path.read_bytes(), headersonly=True)
        record("python", info["Name"], info["Version"], info["License-Expression"] or info["License"],
               any(f.name.lower().startswith(("license", "copying")) for f in path.parent.iterdir()))
    for name in ("npm", "cargo", "python"):
        require(any(k.startswith(name + "/") for k in packages), f"Missing {name} inventory")
    return packages


def audit():
    layout(HOST, stage.basalt_runtime.TARGET, native_host())
    mirror = review_runtime(HOST)
    runtime = OUT / "runtime/local"
    expected = stage.bootstrap_files()
    roots = {*expected, "python", "packages", "terminal", ".idletoken-runtime", packs.INDEX}
    require(roots <= {item.name for item in runtime.iterdir()} <= roots | {"native-builds.json"},
            "Unexpected bootstrap layout")
    for path in expected:
        require(ordinary(runtime / path) and (runtime / path).read_bytes() == (ENGINE / path).read_bytes(),
                f"Changed bootstrap file {path}")
    for name in ("desktop-fonts-OFL.txt", "noto-sans-sc-OFL.txt"):
        font = CLIENT / "dist/fonts" / name
        require(ordinary(font) and font.read_bytes() == (CLIENT / "public/fonts" / name).read_bytes(),
                "Missing or changed font notice")
    require((runtime / "terminal/LICENSE").is_file() and
            any(p.name.lower().startswith("license") for p in (runtime / "python").rglob("*")),
            "Missing runtime license")
    suffix = ".exe" if sys.platform == "win32" else ""
    artifacts = {}
    for binary in ("idletoken-local", "idletoken-coord"):
        path = OUT / (binary + suffix)
        check_file(path, "desktop-binary" + suffix)
        artifacts[binary] = packs.digest(path)
    for file in ("LICENSE", "NOTICE", "vendor/ds4/LICENSE", "client/public/fonts/desktop-fonts-OFL.txt",
                 "client/public/fonts/noto-sans-sc-OFL.txt", "client/pnpm-lock.yaml",
                 "client/src-tauri/Cargo.lock", "client/local-engine/runtime.lock.json"):
        require((ROOT / file).is_file() and (ROOT / file).stat().st_size, f"Missing source input {file}")
        artifacts[file] = packs.digest(ROOT / file)
    directory, index = components(runtime)
    details = dict(frontend=inspect_tree(CLIENT / "dist"), runtime=inspect_tree(runtime),
                   manifests=artifacts, components=packs.digest(directory / packs.INDEX),
                   dependencies=inventory(runtime))
    report = OUT / "local-audit.json"
    if os.path.lexists(report):
        require(ordinary(report) and report.stat().st_nlink == 1, "Unexpected report link")
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        staged = Path(tmp) / "report"
        staged.write_text(json.dumps(details, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        mirror.finish()
        staged.replace(report)
    print(f"LOCAL_AUDIT_OK components={len(index['packs'])} dependencies={len(details['dependencies'])} "
          f"frontend={details['frontend']} runtime={details['runtime']}")


if __name__ == "__main__":
    audit()
