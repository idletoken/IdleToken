#!/usr/bin/env python3
"""Build a native, unbundled local development desktop from the exported tree."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / "client"
HOST = CLIENT / "src-tauri"
TARGET = HOST / "target"
WINDOWS = sys.platform == "win32"
EXE = ".exe" if WINDOWS else ""
IDENTIFIER = "ai.idletoken.local"
PROGRAM = TARGET / "release" / ("idletoken-local" + EXE)
COORD = ROOT / "build" / ("idletoken-coord-local" + EXE)


def require_source():
    config = json.loads((HOST / "tauri.conf.json").read_bytes())
    if (config["identifier"] != IDENTIFIER or config["bundle"]["active"]
            or config["bundle"]["externalBin"] != ["binaries/idletoken-coord"]):
        raise ValueError("Run this command in an independent source checkout")
    # Keep Tauri's native development layout. Linux and macOS locate their
    # resources relative to Cargo's target/<profile> directory and lock file.
    os.environ["CARGO_TARGET_DIR"] = str(TARGET)


def call(args, cwd=ROOT):
    subprocess.run([str(a) for a in args], cwd=cwd, check=True)


def coordinator():
    triple = next(line[6:] for line in subprocess.check_output(
        ["rustc", "-vV"], text=True).splitlines() if line.startswith("host: "))
    if WINDOWS:
        os.environ["BUILD"] = "build"
        call(["cmd", "/d", "/c", "scripts\\build_local_coord_win.bat"])
    else:
        call(["make", "-f", "scripts/local-coord.mk", "local-coord", "BUILD=build"])
    if COORD.is_symlink() or not COORD.is_file():
        raise ValueError("Missing native coordinator")
    out = HOST / "binaries" / f"idletoken-coord-{triple}{EXE}"
    out.parent.mkdir(exist_ok=True)
    if out.is_symlink():
        raise ValueError("Refusing linked build output")
    shutil.copy2(COORD, out)


def cache_dir():
    home = Path.home()
    if WINDOWS:
        return Path(os.environ["LOCALAPPDATA"]) / IDENTIFIER
    if sys.platform == "darwin":
        return home / "Library/Application Support" / IDENTIFIER
    return Path(os.environ.get("XDG_DATA_HOME") or home / ".local/share") / IDENTIFIER


def private_dir(folder, *, parent=False):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = folder.lstat()
    if (not folder.is_absolute() or not stat.S_ISDIR(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not WINDOWS and (info.st_uid != os.geteuid() or info.st_mode & (0o022 if parent else 0o077))):
        raise ValueError("Expected a private per-user directory")


def import_local_objects():
    """Copy verified gzip objects only. The host independently verifies and installs them."""
    from audit_local import components, packs
    directory, index = components(TARGET / "release/runtime/local")
    parent = cache_dir()
    private_dir(parent, parent=True)
    folder = parent / "inference-v1"
    private_dir(folder)
    added = 0
    for item in index["packs"].values():
        name = item["sha256"]
        target = folder / (name + ".part")
        if os.path.lexists(target) or os.path.lexists(folder / name):
            continue
        # Create in this directory and publish without replacing an interrupted
        # transfer or an object installed concurrently by the app.
        with tempfile.TemporaryDirectory(prefix=".seed-", dir=folder) as tmp:
            staged = Path(tmp) / "object"
            shutil.copyfile(directory / packs.filename(index["target"], item), staged)
            staged.chmod(0o600)
            if staged.stat().st_size != item["bytes"] or packs.digest(staged) != name:
                raise ValueError("Local object changed after verification")
            try:
                os.link(staged, target)
                added += 1
            except FileExistsError:
                pass
    print(f"Imported {added} verified component object(s). Existing files left in place.")


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("action", choices=["build", "test", "run", "audit", "seed", "coord"])
    options.add_argument("--offline", action="store_true",
                         help="Require cached dependencies and verified runtime inputs")
    args = options.parse_args()
    require_source()
    if args.offline:
        os.environ.update(CARGO_NET_OFFLINE="true", IDLETOKEN_RUNTIME_OFFLINE="1")
    if args.action == "seed":
        import_local_objects()
        return
    if args.action in ("build", "test", "coord"):
        coordinator()
    if args.action == "test":
        call([sys.executable, "-B", "client/tests/test_basalt_adapter.py"])
        call([sys.executable, "-IB", "client/tests/test_linux_ports.py"])
        call([sys.executable, "-B", "client/tests/test_local_source.py"])
        call([sys.executable, "-IB", "client/tests/test_local_review.py", COORD])
        for script in ("strata_cache_test.py", "strata_cache_generations_test.py"):
            call([sys.executable, "-I", "-B", "-X", "utf8", ROOT / "scripts" / script])
        call([sys.executable, "-B", "client/tests/backend-v2-host.py", COORD])
        call([sys.executable, "-B", "client/tests/reply-limits.py", COORD])
        call([sys.executable, "-B", "client/tests/test_local_lifetime.py", COORD, "--control"])
        call([sys.executable, "-IB", "client/tests/test_local_session.py", COORD])
        call(["cargo", "test", "--locked"], HOST)
    if args.action == "build":
        sys.path.insert(0, str(ROOT / "scripts/desktop-refactor"))
        import rust_build_paths
        os.environ["CARGO_ENCODED_RUSTFLAGS"] = rust_build_paths.encoded_flags(ROOT, os.environ)
        pnpm = shutil.which("pnpm")
        if not pnpm:
            raise ValueError("pnpm is required")
        call([pnpm, "install", "--frozen-lockfile", *(["--offline"] if args.offline else [])], CLIENT)
        call([pnpm, "build"], CLIENT)
        call(["cargo", "build", "--locked", "--release", "--features", "custom-protocol"], HOST)
        rust_build_paths.check_binaries(ROOT, os.environ, [PROGRAM, COORD])
    if args.action in ("audit", "build"):
        from audit_local import audit
        audit()
    if args.action == "run":
        if not PROGRAM.is_file():
            raise ValueError("Run build first")
        call([PROGRAM], HOST)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
