"""Stage the desktop bootstrap and its separate pinned component downloads.

Run on the build host, never in a user's session. Only pinned upstream assets
are accepted. Nothing is executed from the download cache. Python and the two
protocol adapters are private to the app, separate from the system interpreter.
"""
import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

import basalt_runtime
import strata_runtime
import build_cuda12
import component_packs

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "runtime.lock.json").read_text(encoding="utf-8"))


def owner_recipe():
    spec = importlib.util.spec_from_file_location("desktop_owner_kv", HERE.parents[1] / "scripts/desktop-kv/build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def asset(cache, pin):
    url = pin["url"]
    name = pin.get("file") or url.rsplit("/", 1)[1]
    path = cache / name
    if path.is_symlink():
        raise ValueError("Unexpected cache link: " + name)
    if path.is_file() and digest(path) == pin["sha256"]:
        return path
    if os.environ.get("IDLETOKEN_RUNTIME_OFFLINE") == "1":
        raise ValueError("Verified offline input required: " + name)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        part = Path(tmp) / name
        limit = int(os.environ.get("IDLETOKEN_RUNTIME_ARCHIVE_LIMIT", 2 << 30))
        maximum = min(limit, pin.get("bytes", limit))
        if maximum <= 0:
            raise ValueError("Invalid archive size limit")
        direct = pin.get("direct", False)
        subprocess.run(["curl", "-q", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
                        "--max-redirs", "0" if direct else "5", "--max-filesize", str(maximum),
                        "--retry", "0" if direct else "2", "--connect-timeout", "30", "-o", str(part), url], check=True)
        if ("bytes" in pin and part.stat().st_size != pin["bytes"]) or digest(part) != pin["sha256"]:
            raise ValueError("SHA-256 mismatch for " + name)
        part.replace(path)
    return path


def unpack(path, root, select):
    """Copy regular files only. Do not restore archive permissions or links."""
    def copy(name, src):
        parts = PurePosixPath(name.replace("\\", "/")).parts
        if any(":" in p or p in ("/", "..") for p in parts):
            raise ValueError("Unsafe archive path")
        dest = select("/".join(parts))
        if not dest:
            return
        target = root / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            # The two Strata archives ship the same CUDA libraries.
            a = hashlib.sha256()
            for block in iter(lambda: src.read(4 << 20), b""):
                a.update(block)
            if digest(target) != a.hexdigest():
                raise ValueError("Conflicting files for " + dest)
            return
        with target.open("xb") as f:
            shutil.copyfileobj(src, f, 1 << 20)
        if target.name.startswith("idletoken-") or target.suffix == ".exe":
            target.chmod(0o755)

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                if not item.is_dir():
                    with archive.open(item) as f:
                        copy(item.filename, f)
    else:
        with tarfile.open(path, "r|gz", bufsize=1 << 20) as archive:
            for item in archive:
                if item.isfile():
                    with archive.extractfile(item) as f:
                        copy(item.name, f)


def interpreter(name):
    if name == "python/bin/python3.12":
        return "python/bin/idletoken-local"
    if name == "python/python.exe":
        return "python/idletoken-local.exe"
    # Linux uses a headless interpreter. The upstream Tcl/Tk libraries
    # carry an absolute /tools/deps/lib search path from their build host.
    # Omit the extension and its native libraries, preserving all notices.
    if (name.startswith("python/lib/") and name.endswith(".so")
            and Path(name).name.startswith(("_tkinter.", "libtcl", "libtk"))):
        return None
    if (name.startswith("python/") and "/site-packages/" not in name
            and not name.startswith(("python/bin/", "python/include/", "python/share/terminfo/"))
            and not name.lower().endswith((".exe", ".pdb", ".a", ".pyc"))):
        return name


# Strata's standalone console can replace executables from its own feed.
# IdleToken uses only its offline planner, converters and serving adapter.
# The signed component manager is the sole installer of inference programs.
STRATA_CONSOLE_UPDATES = frozenset({
    "terminal/strata_control/updater.py",
    "terminal/strata_control/engine_update.py",
    "terminal/strata_control/engine_library.py",
})


def terminal(name):
    _, _, name = name.partition("/")
    if name.casefold() in STRATA_CONSOLE_UPDATES:
        return None
    # Compact and Metal MTP converters use Strata's pinned GGUF library.
    vendor = "engine/third_party/strata-gguf-py/"
    if name.startswith(vendor):
        rel = name[len(vendor):]
        if rel in ("LICENSE", "UPSTREAM.md") or rel.startswith("gguf/"):
            return "terminal/third_party/strata-gguf-py/" + rel
    if name == "LICENSE":
        return "terminal/LICENSE"
    if name.startswith(("terminal/serve/", "terminal/strata_control/", "terminal/tools/", "terminal/data/")):
        if "/tests/" not in name and not Path(name).name.startswith("test_") and not name.endswith(".pyc"):
            return name


def patch_strata_json(root):
    """Adapt the pinned common Strata HTTP layer before any runtime is staged."""
    path = root / "terminal/serve/structured.py"
    code = path.read_text(encoding="utf-8")

    def edit(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError("Review the pinned Strata structured output adapter")
        code = code.replace(old, new)

    # Token counts and generation both use prepare_format. Keep the original
    # object/union handling, offline reference checks and schema compiler.
    edit('        if not _only_objects(schema, schema):\n'
         '            raise ValueError("response_format schema must accept only JSON objects at its root "\n'
         '                             "(type object, or anyOf/oneOf of object schemas)")\n'
         '        modules = jsonschema_modules()',
         '''        array = spec.get("strict") is True and schema.get("type") == "array"
        if not array and not _only_objects(schema, schema):
            raise ValueError("response_format needs an object root or a strict array root")
        modules = jsonschema_modules()
        if not modules:
            raise ValueError("JSON Schema validation is unavailable")''')
    # Change only the instructions, never field names, descriptions or values
    # in the caller's schema. Leave json_object and text exactly as upstream.
    edit('    directive = ("OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. "',
         '''    noun = "array" if schema.get("type") == "array" else "object"
    directive = (f"OUTPUT FORMAT REQUIREMENT: Return exactly one JSON {noun} matching the JSON Schema below. "''')
    edit('directive += ("\\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is "',
         'directive += (f"\\nThis applies only to your final answer. To use a tool, call it as usual; the JSON {noun} is "')

    # A strict reply must be one complete value. Upstream's object extractor
    # can otherwise return an object inside a list or drop trailing prose.
    edit('    if not inject_prompt:', '''    if kind == "json_schema" and spec.get("strict") is True:
        validator = _Strict(validator)
    if not inject_prompt:''')
    edit('class _Repairing:', '''class _Strict:
    def __init__(self, inner):
        self.iter_errors = inner.iter_errors


class _Repairing:''')
    edit('value = json.loads(extract_json(text), object_pairs_hook=pairs, parse_constant=constant)',
         '''check = validator.inner if isinstance(validator, _Repairing) else validator
        source = text if isinstance(check, _Strict) else extract_json(text)
        value = json.loads(source, object_pairs_hook=pairs, parse_constant=constant)''')
    edit('repair_latex_escapes(extract_json(text))', 'repair_latex_escapes(source)')
    compile(code, str(path), "exec")
    path.write_bytes(code.encode("utf-8"))


def basalt(name):
    _, _, name = name.partition("/")
    if name in ("bin/basalt", "bin/basalt.exe"):
        return "native/idletoken-inference" + Path(name).suffix
    # install_root() is the parent of the directory containing the native
    # executable. The GPU planner may still report "fits" without these
    # files, while the serving process refuses to load the very same pack.
    if name.startswith("data/profiles/"):
        return name
    if name in ("LICENSE", "THIRD_PARTY_LICENSES", "pyproject.toml") or name.startswith(("serve/", "tools/", "data/")):
        return "basalt/" + name


FAMILIES = strata_runtime.FAMILIES


def engine(kind, name):
    leaf = name.split("/")[-1]
    if leaf in ("strata", "strata.exe", "strata-glimmer", "strata-glimmer.exe",
                "strata-dsv41", "strata-dsv41.exe"):
        return "native/idletoken-" + kind + Path(leaf).suffix
    if leaf.startswith("strata-vision"):
        return None
    if name.startswith("licenses/") or name in ("BUILD.json", "engine-component.json", "SYSTEM-LIBS.txt"):
        return kind + "/" + name
    return "native/" + name


def stage_basalt(target, archives, root):
    # Each executable resolves its own data/profiles relative to install_root.
    # The server modules also differ across releases, even at the same base tag.
    for build in basalt_runtime.BUILDS:
        if target not in build["targets"]:
            continue
        component = build["component"]
        unpack(archives[component], root / build["root"], basalt)
        if LOCK[target][component].get("build") == "sm70":
            source = root.parent / "lapilli-src"
            unpack(archives[component], source, lambda n: n.partition("/")[2])
            compile_component(root, source, component, component, basalt_runtime.program(build, root),
                              LOCK[target][component], 70)
        for path in basalt_runtime.payload(build, root, target):
            if not path.is_file() or not path.stat().st_size:
                raise ValueError("Incomplete runtime: " + str(path.relative_to(root)))
        sha = LOCK[target][component].get("programSha256")
        if sha and digest(basalt_runtime.program(build, root, target.startswith("windows"))) != sha:
            raise ValueError("Wrong native program for " + component)


def compile_component(root, source, component, kind, out, pin, cc):
    build_cuda12.build(source, root.parent / ("build-" + component), kind, out)
    manifest = root / "native-builds.json"
    receipts = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    receipts[component] = dict(cc=cc, sourceSha256=pin["sha256"], programSha256=digest(out),
                               recipeSha256=digest(HERE / "build_cuda12.py"))
    manifest.write_text(json.dumps(receipts, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify_components(root, target):
    base = root / strata_runtime.CUDA12["root"]
    win = target.startswith("windows")
    shapes = dict(qwen="q4_lite", flash=None, muse="glimmer", deepseek="dsv41")
    for kind in FAMILIES:
        data = json.loads((base / kind / "engine-component.json").read_text(encoding="utf-8"))
        required = {"sm_" + str(cc) for cc in strata_runtime.CUDA12["cc"]
                    if strata_runtime.component(kind, cc).startswith("cuda12_")}
        if (data["variant"] != "cuda12" or data["backend"] != "cuda" or data["version"] != "0.1.93"
                or data["platform"] != ("windows-x86_64" if win else "linux-x86_64")
                or data.get("shape") != shapes[kind] or not required.issubset(data["archs"])):
            raise ValueError("Unexpected CUDA 12 component for " + kind)
        entry = next(f for f in data["files"] if f["path"] == data["entrypoint"])
        program = strata_runtime.binary(root, kind, 61, target)
        if program.stat().st_size != entry["bytes"] or digest(program) != entry["sha256"]:
            raise ValueError("Incorrect CUDA 12 program for " + kind)
    for path in strata_runtime.libraries(root, target):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError("Missing CUDA 12 dependency " + path.name)


def verify_cuda12(root, target):
    if target not in strata_runtime.CUDA12["targets"]:
        if (root / strata_runtime.CUDA12["root"]).exists():
            raise ValueError("Unexpected CUDA 12 runtime for " + target)
        return
    verify_components(root, target)
    recipes = json.loads((root / "native-builds.json").read_text(encoding="utf-8"))
    outputs = {strata_runtime.component(k, 60):
               (60, LOCK["source"], strata_runtime.binary(root, k, 60, target))
               for k in strata_runtime.CUDA12["sm60Families"]}
    if LOCK[target]["lapilli"].get("build"):
        build = next(b for b in basalt_runtime.BUILDS if b["component"] == "lapilli")
        outputs["lapilli"] = (70, LOCK[target]["lapilli"], basalt_runtime.program(build, root, False))
    if recipes.keys() != outputs.keys():
        raise ValueError("Unexpected CUDA build set")
    for key, (cc, pin, program) in outputs.items():
        expected = dict(cc=cc, sourceSha256=pin["sha256"], programSha256=digest(program),
                        recipeSha256=digest(HERE / "build_cuda12.py"))
        if program.is_symlink() or not program.stat().st_size or recipes[key] != expected:
            raise ValueError("Incorrect compiled program for " + key)


def stage_cuda12(target, archives, root):
    spec = strata_runtime.CUDA12
    if target not in spec["targets"]:
        return
    base = root / spec["root"]
    for kind in FAMILIES:
        unpack(archives["cuda12_" + kind], base, lambda n: engine(kind, n))
    verify_components(root, target)
    source = root.parent / "strata-src"
    unpack(archives["source"], source, lambda n: n.partition("/")[2] if "/engine/" in n else None)
    for kind in spec["sm60Families"]:
        binary = strata_runtime.binary(root, kind, 60, target)
        compile_component(root, source, strata_runtime.component(kind, 60), kind, binary, LOCK["source"], 60)


def stamp_windows_engines(root, target):
    """Stamp and verify the Task Manager name and app icon before hashing unsigned build copies."""
    version = json.loads((HERE.parent / "package.json").read_text(encoding="utf-8"))["version"]
    script = HERE.parents[1] / "scripts/windows_release_identity.ps1"
    for component, rel in component_packs.programs(target):
        if rel.name != "idletoken-inference.exe":
            continue
        program = root / rel
        upstream = LOCK[target][component].get("programSha256")
        if program.is_symlink() or (upstream and digest(program) != upstream):
            raise ValueError("Unexpected input for Windows version resource: " + component)
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                        "-File", str(script), "-Path", str(program), "-Version", version,
                        "-Description", "Local Inference Engine", "-OriginalFilename", rel.name], check=True)


def check_windows_dependencies(root, target, env):
    """Resolve CUDA imports only against the selected generation's private DLLs."""
    dumpbin = shutil.which("dumpbin", path=env["PATH"])
    if not dumpbin:
        raise ValueError("MSVC dumpbin is required to verify Windows CUDA dependencies")
    for group, cc in (("cuda12", 61), ("cuda13", 120)):
        libs = strata_runtime.library_dir(root, cc)
        programs = [root / exe for name, exe in component_packs.programs(target)
                    if component_packs.dependency(target, name) == group]
        for pe in programs + list(libs.glob("*.dll")):
            output = subprocess.check_output([dumpbin, "/nologo", "/dependents", str(pe)], env=env)
            for raw in output.splitlines():
                dll = raw.strip().lower()
                if not re.fullmatch(rb"(?:cudart|cublas(?:lt)?|cufft|curand|cusolver|cusparse|nvrtc|nvjitlink)[\w-]*\.dll", dll):
                    continue
                name = dll.decode("ascii")
                if not (libs / name).is_file():
                    raise ValueError(f"{pe.name} requires missing {group} dependency {name}")


def check_linux_dependencies(root, target):
    if not target.startswith("linux-") or target != basalt_runtime.TARGET:
        return
    # Native programs and their private libraries no longer participate in
    # the Debian/RPM payload scan. Keep the same Ubuntu 22.04 ABI floor here.
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        with path.open("rb") as f:
            if f.read(4) != b"\x7fELF":
                continue
        versions = subprocess.check_output(["readelf", "--wide", "--dynamic", "--version-info", str(path)], text=True,
                                           env={**os.environ, "LC_ALL": "C"})
        for search in re.findall(r"\((?:RPATH|RUNPATH)\).*?\[(.*?)\]", versions):
            if search != "$ORIGIN":
                raise ValueError(f"Non-portable native search path in {path.name}")
        for version in re.findall(r"Name: GLIBC_([0-9.]+)", versions):
            if tuple(map(int, version.split("."))) > (2, 35):
                raise ValueError(f"{path.name} requires GLIBC_{version} above the 2.35 release floor")
    for name, exe in component_packs.programs(target):
        legacy = component_packs.dependency(target, name) == "cuda12"
        libs = str(strata_runtime.library_dir(root, 61 if legacy else 120).resolve())
        output = subprocess.check_output(["ldd", str(root / exe)], text=True,
                                         env={**os.environ, "LD_LIBRARY_PATH": libs, "LC_ALL": "C"})
        for line in output.splitlines():
            if "not found" in line and not any(s in line for s in ("libcuda.so.1", "libnvidia-ml.so.1")):
                raise ValueError(f"Missing dependency of {exe}: {line}")
            if any(lib in line for lib in ("libcublas.", "libcublasLt.", "libcudart.")) and libs + "/" not in line:
                raise ValueError("Non-portable CUDA dependency of " + name)


def bootstrap_files(required=()):
    scripts = (HERE / "bootstrap.list").read_text(encoding="ascii").splitlines()
    if (scripts != sorted(set(scripts)) or "serve_local.py" not in scripts
            or not all(re.fullmatch("[a-z_0-9]+[.]py", name) for name in scripts)):
        raise ValueError("Invalid local runtime manifest")
    names = [*scripts, "bootstrap.list", "runtime.lock.json", "catalog.json", "performance.json"]
    for name in required:
        if not re.fullmatch("[a-z_0-9]+[.]py", name) or name in names:
            raise ValueError("Invalid host module")
        names.append(name)
    for name in names:
        source = HERE / name
        if source.is_symlink() or not source.is_file() or not source.stat().st_size:
            raise ValueError("Missing required runtime input: " + name)
    return names


def include_strata_notices(root, native, target):
    """Carry the upstream notice with each independently usable new asset."""
    notice = root / "terminal/LICENSE"
    text = notice.read_bytes()
    if (notice.is_symlink() or b"MIT License" not in text or b"Strata contributors" not in text
            or b"Permission is hereby granted" not in text):
        raise ValueError("Review the pinned Strata license before packaging")
    prefixes = [native]
    if target in strata_runtime.CUDA12["targets"]:
        prefixes.append(native / "cuda12")
    locations = [prefix / name / "licenses" for prefix in prefixes for name in FAMILIES]
    if target == "macos-arm64":
        locations.append(native / "native/metal")
    for folder in locations:
        folder.mkdir(exist_ok=True, parents=True)
        destination = folder / "LICENSE-strata.txt"
        if destination.is_symlink():
            raise ValueError("Invalid license link")
        if not destination.exists():
            destination.write_bytes(text)
        elif not destination.is_file() or not destination.stat().st_size:
            raise ValueError("Missing upstream license")


GCC_NOTICES = {
    "GPL-3.0.txt": "8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903",
    "GCC-Runtime-Library-Exception-3.1.txt": "9d6b43ce4d8de0c878bf16b54d8e7a10d9bd42b75178153e3af6a815bdc90f74",
}


def include_linux_runtime_notices(native, target):
    """Each CUDA dependency set also carries the GCC runtime notices."""
    if target not in ("linux-arm64", "linux-x64"):
        return
    notices = HERE / "notices"
    records = {"GCC-runtime.txt": (
        b"GNU C++ standard library (libstdc++) and GCC runtime support\n"
        b"Copyright (C) Free Software Foundation, Inc. and contributors.\n"
        b"GNU GPL version 3 or later with the GCC Runtime Library Exception 3.1.\n"
        b"See GPL-3.0.txt and GCC-Runtime-Library-Exception-3.1.txt.\n"
        b"Source: https://gcc.gnu.org/\n")}
    for name, digest in GCC_NOTICES.items():
        path = notices / name
        if path.resolve() != path or not path.is_file():
            raise ValueError("Missing GCC runtime notice")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Modified GCC runtime notice")
        records[name] = data
    prefixes = [native, native / "cuda12"] if target == "linux-x64" else [native]
    for prefix in prefixes:
        folder = prefix / "native/notices"
        folder.mkdir(exist_ok=True, parents=True)
        if folder.resolve() != folder:
            raise ValueError("Unsafe GCC notice destination")
        for name, data in records.items():
            with (folder / name).open("xb") as dst:
                dst.write(data)


def stage(target, cache, out, components=None, required=()):
    inputs = bootstrap_files(required)
    components = components or component_packs.OUTPUT / target
    payload, output = out.resolve(), components.resolve()
    resources = (HERE.parent / "src-tauri" / "runtime").resolve()
    if (output == payload or payload in output.parents or output in payload.parents or
            resources == output or resources in output.parents):
        raise ValueError("Separate the installer and component output directories")
    marker = ".idletoken-runtime"
    if out.is_symlink() or (out.exists() and (not (out / marker).is_file() and any(out.iterdir()))):
        raise ValueError("Refusing to replace an unrelated folder")
    tool_env = os.environ.copy()
    if target in strata_runtime.CUDA12["targets"]:
        if target != basalt_runtime.TARGET:
            raise ValueError("Build the x64 CUDA components on the matching release host")
        _, tool_env = build_cuda12.toolchain()
    pins = LOCK[target]
    sources = dict(source=LOCK["source"], **{k: p for k, p in pins.items() if k != "wheels"})
    owner = None
    if target in ("linux-arm64", "linux-x64", "windows-x64"):
        if target != basalt_runtime.TARGET:
            raise ValueError("Build CUDA 13 components on the matching release host")
        owner = owner_recipe()
        cuda13 = owner.toolchain(tool_env)
        sources["basalt_source"] = owner.BASALT_SOURCE
        if target == "linux-x64":
            import build_linux_ports
            sources.update(build_linux_ports.inputs(cuda13))
    cache.mkdir(exist_ok=True, parents=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        archives = dict(zip(sources, pool.map(lambda p: asset(cache, p), sources.values())))
        wheels = list(pool.map(lambda p: asset(cache, p), pins["wheels"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "local"
        unpack(archives["python"], root, interpreter)
        for path in wheels:
            unpack(path, root, lambda n: "packages/" + n)
        unpack(archives["source"], root, terminal)
        patch_strata_json(root)
        # This tree never enters Tauri resources. CUDA dependencies are
        # deduplicated here before producing individually pinned downloads.
        native = Path(tmp) / "engines"
        stage_basalt(target, archives, native)
        stage_cuda12(target, archives, native)
        for kind in FAMILIES:
            unpack(archives[kind], native, lambda n: engine(kind, n))
        verify_cuda12(native, target)
        if owner:
            programs = dict(component_packs.programs(target))
            owner.build(native, target, archives, programs, cuda13, unpack)
            if target == "linux-x64":
                build_linux_ports.build(native, pins, archives, programs, cuda13, unpack, digest)
        if target.startswith("windows-"):
            stamp_windows_engines(native, target)
            check_windows_dependencies(native, target, tool_env)
        check_linux_dependencies(native, target)
        if owner:
            for component in owner.PROGRAMS:
                owner.receipt(native, target, component, native / programs[component])
        if (native / "native-builds.json").is_file():
            (native / "native-builds.json").rename(root / "native-builds.json")
        for name in inputs:
            shutil.copyfile(HERE / name, root / name)
        win = target.startswith("windows")
        programs = ["python/idletoken-local.exe" if win else "python/bin/idletoken-local",
                    "terminal/third_party/strata-gguf-py/gguf/__init__.py",
                    "terminal/serve/server.py", "packages/numpy/__init__.py"]
        programs += ["terminal/LICENSE", "terminal/serve/structured.py", "packages/jsonschema/__init__.py",
                     "packages/jsonschema_specifications/__init__.py", "packages/referencing/__init__.py",
                     "packages/rpds/__init__.py", "packages/attrs/__init__.py", "packages/typing_extensions.py"]
        for program in programs:
            if not (root / program).is_file() or not (root / program).stat().st_size:
                raise ValueError("Incomplete runtime: " + program)
        interpreter_path = root / programs[0]
        Path(str(interpreter_path) + ".sha256").write_text(
            hashlib.sha256(interpreter_path.read_bytes()).hexdigest() + "\n", encoding="ascii")
        include_strata_notices(root, native, target)
        include_linux_runtime_notices(native, target)
        component_packs.publish(native, target, root, components)
        # Install only in the dedicated generated directory. A failed fetch,
        # extraction or hash check must leave the previous bundle intact.
        (root / marker).write_text(target + "\n", encoding="ascii")
        if out.exists():
            if out.is_symlink() or (not (out / marker).is_file() and any(out.iterdir())):
                raise ValueError("Refusing to replace an unrelated folder")
            out.rename(Path(tmp) / "previous")
        root.rename(out)


def main(required=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=[k for k in LOCK if k != "source"], default=basalt_runtime.TARGET)
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("IDLETOKEN_RUNTIME_CACHE", Path.home() / ".cache" / "idletoken" / "runtime")))
    parser.add_argument("--out", type=Path, default=HERE.parent / "src-tauri" / "runtime" / "local")
    parser.add_argument("--components", type=Path, help="separate build output, outside Tauri resources")
    opts = parser.parse_args()
    stage(opts.target, opts.cache, opts.out, opts.components, required)


if __name__ == "__main__":
    main()
