"""Build the optional local Windows Qwen text runtime and coordinator pin.
Use a clean CPython 3.12 venv containing only terminal/requirements.txt.
Use --seal-only on your own trusted build after editing bridge.py or preparing
another model. A local pin does not authenticate an unknown runtime.
"""
import argparse
import base64
import importlib.metadata
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile

from prepare import ROOT, IDS, check_source, verified, digest, flash_license_notice

# Windows CPython 3.12 selection from the pinned Strata terminal/requirements.txt.
PACKAGES = {
    "numpy": "2.5.3", "jinja2": "3.1.6", "regex": "2026.9.10", "pyyaml": "6.0.3",
    "tqdm": "4.70.1", "requests": "2.34.2", "pillow": "13.0.0", "psutil": "7.2.2",
    "zstandard": "0.25.0", "markupsafe": "3.0.3", "certifi": "2026.10.19",
    "truststore": "0.10.5", "charset-normalizer": "3.5.1", "idna": "3.20",
    "urllib3": "2.8.0", "colorama": "0.4.6",
}

# engine-component.json from the verified archives in sources.json, also
# checked when --seal-only reuses an already unpacked component.
COMPONENT_PINS = {
    "q4": "8dd5116df23ffcf0fb7b65d5ecedbfe3b89bf4fe2bd89001d7e441b9f2b22e36",
    "q38": "3bcb78f43d0c86ba0665b998351e95db02382a113b85ed602538fea28e919664",
}
VC_FILES = ("MSVCP140.dll", "VCRUNTIME140.dll", "VCRUNTIME140_1.dll")
VC_NOTICE = "licenses/microsoft-vc-runtime.txt"


def copy(src, dest):
    if not src.is_file() or src.is_symlink():
        raise RuntimeError("Expected a regular file: " + str(src))
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def package_files(packages):
    # Never recursively bundle arbitrary site-packages, user hooks or local
    # install URLs. Each wheel's RECORD includes its license and notices.
    distributions = {}
    for dist in importlib.metadata.distributions(path=[str(packages)]):
        name = dist.name.lower().replace("_", "-")
        if name == "pip":
            continue
        if name in distributions or PACKAGES.get(name) != dist.version or not dist.files:
            raise RuntimeError("Unexpected package or version in the Strata venv: " + name)
        distributions[name] = dist
    if distributions.keys() != PACKAGES.keys():
        raise RuntimeError("Install all pinned Strata requirements in the venv")
    for dist in distributions.values():
        for entry in dist.files:
            rel = Path(entry)
            if (rel.anchor or set(rel.parts) & {"..", "__pycache__", "tests", "test"} or
                    rel.suffix.lower() in (".pyc", ".pth", ".env") or
                    rel.name in ("RECORD", "direct_url.json", ".env")):
                continue
            file = packages / rel
            if (file.resolve() != file or not entry.hash or entry.hash.mode != "sha256" or
                    base64.urlsafe_b64encode(bytes.fromhex(digest(file))).decode().rstrip("=") != entry.hash.value):
                raise ValueError("Unexpected file in Strata venv: " + str(rel))
            yield rel


def install_python(out):
    if os.name != "nt" or sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
        raise RuntimeError("Use a clean Windows Python 3.12 virtual environment")
    base = Path(sys.base_prefix)
    for name in ("python.exe", "python312.dll", "python3.dll", "vcruntime140.dll",
                 "vcruntime140_1.dll", "LICENSE.txt"):
        copy(base / name, out / name)
    for file in (base / "DLLs").iterdir():
        if file.suffix.lower() in (".dll", ".pyd") and not file.name.startswith(("_test", "_tk")):
            copy(file, out / "DLLs" / file.name)
    lib = base / "Lib"
    with zipfile.ZipFile(out / "python312.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=5) as zf:
        for file in sorted(lib.rglob("*.py")):
            rel = file.relative_to(lib)
            if set(rel.parts) & {"site-packages","test","tests","idlelib","ensurepip","tkinter","turtledemo","venv"}:
                continue
            zf.write(file, rel.as_posix())
    packages = (Path(sys.prefix) / "Lib/site-packages").resolve()
    for rel in package_files(packages):
        copy(packages / rel, out / "packages" / rel)
    (out / "python312._pth").write_bytes(b"python312.zip\nDLLs\npackages\nterminal\nterminal/tools\n.\n")
    (out / "python.exe.sha256").write_bytes((digest(out / "python.exe") + "\n").encode("ascii"))


def install_engine(src, app, out, kind):
    q4 = kind == "q4"
    archive = verified(src, "q4-engine.tar.gz" if q4 else "engine.tar.gz")
    eng = out / ("engine-q4" if q4 else "engine")
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            path = Path(member.name)
            if path.name in ("strata.exe","cublas64_13.dll","cublasLt64_13.dll","BUILD.json","engine-component.json"):
                dest = eng / path.name
            elif "licenses" in path.parts:
                dest = eng / Path(*path.parts[path.parts.index("licenses"):])
            else:
                continue
            if ".." in dest.parts or not dest.resolve().is_relative_to(eng):
                raise ValueError("Unsafe archive path")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, dest.open("xb") as file:
                shutil.copyfileobj(source, file)
    for name in (*VC_FILES, VC_NOTICE):
        copy(app / "strata-glimmer" / name, eng / name)


def check_engine(engine, kind):
    descriptor = engine / "engine-component.json"
    if digest(descriptor) != COMPONENT_PINS[kind]:
        raise ValueError("Wrong Strata engine manifest for " + kind)
    component = json.loads(descriptor.read_bytes())
    inventory = {x["path"]: x["sha256"] for x in component["files"]}
    for name in ("strata.exe", "cublas64_13.dll", "cublasLt64_13.dll", "BUILD.json",
                 "licenses/nvidia-cuda-runtime.txt", "licenses/strata-static-components.txt"):
        if digest(engine / name) != inventory[name]:
            raise ValueError("Wrong engine component: " + name)
    # Same VC++ redistribution files as the optional Glimmer package.
    manifest = ROOT.parents[2] / "src/coord/strata_files.inc"
    pins = dict(re.findall(r'\{"([a-zA-Z0-9_.-]+)", "([a-f0-9]{64})"\}', manifest.read_text()))
    for name in VC_FILES:
        if digest(engine / name) != pins[name]:
            raise ValueError("Wrong Visual C++ runtime: " + name)
    if not (engine / VC_NOTICE).stat().st_size:
        raise ValueError("Missing Visual C++ runtime notice")


def install_strata(repo, src, app, out):
    check_source(repo)
    copy(repo / "LICENSE", out / "LICENSE-Strata")
    files = subprocess.check_output(["git", "-C", str(repo), "ls-files", "-z", "--",
                  "terminal/serve", "terminal/tools", "terminal/strata_control",
                  "terminal/ref", "terminal/strata_cli", "notices"]).decode().split("\0")
    for name in files:
        path = Path(name)
        if not name or "tests" in path.parts or path.name.startswith("test_"):
            continue
        if path.parts[0] == "notices" or path.suffix in (".py", ".jinja", ".jinja2"):
            copy(repo / path, out / path)


def seal(out, models, pins, flash_adaptive=False):
    copy(ROOT / "bridge.py", out / "bridge.py")
    entries = {}
    for kind, model in IDS.items():
        meta = models / kind / "prepared.json"
        if not meta.exists():
            continue
        engine = out / ("engine-q4" if kind == "q4" else "engine")
        check_engine(engine, kind)
        data = json.loads(meta.read_bytes())
        if data["model"] != model or not data["files"]:
            raise ValueError(kind)
        # Imported GGUF / expert indexes can embed absolute file paths.
        data["root"] = str(models)
        data["expert_policy"] = "adaptive" if kind=="q38" and flash_adaptive else "fixed"
        entries[model] = data
    if not entries:
        raise ValueError("Prepare at least one Qwen model before sealing")
    (out / "models.json").write_bytes(json.dumps(entries, indent=2).encode())
    lines = []
    manifest = out / "runtime.sha256"
    for file in sorted(out.rglob("*")):
        if file.is_symlink() or file.is_junction():
            raise ValueError("No reparse points in a sealed runtime")
        if file.is_file() and file != manifest:
            rel = file.relative_to(out).as_posix()
            lines.append(f"{digest(file)}  {rel}\n")
    manifest.write_bytes("".join(lines).encode("ascii"))
    pins.mkdir(parents=True, exist_ok=True)
    (pins / "idletoken_qwen_pin.h").write_bytes(
        f'#define IDLETOKEN_QWEN_RUNTIME_SHA "{digest(manifest)}"\n'.encode("ascii"))
    print("Sealed", len(lines), "files for", list(entries), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("strata","downloads","app","models","pins"):
        ap.add_argument(key, type=lambda p: Path(p).resolve())
    ap.add_argument("--seal-only", action="store_true")
    ap.add_argument("--flash-adaptive", action="store_true",
                    help="Use adaptive expert placement on Flash-Next in this sealed build")
    a = ap.parse_args()
    out = a.app / "strata-qwen"
    if (a.models / "q38/prepared.json").is_file():
        flash_license_notice()
    if not a.seal_only:
        out.mkdir(parents=True, exist_ok=False)
        install_python(out)
        install_strata(a.strata, a.downloads, a.app, out)
    # The two strata.exe files report the same version. Their compiled model
    # geometries differ. Only q4_lite includes Q4S v6 expert layout support.
    for kind, dirname in (("q4","engine-q4"),("q38","engine")):
        if (a.models / kind / "prepared.json").is_file() and not (out / dirname).exists():
            install_engine(a.downloads, a.app, out, kind)
    seal(out, a.models, a.pins, a.flash_adaptive)
