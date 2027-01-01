"""Compile one deliberately synthetic CPU build into a fresh test directory."""
import argparse
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FAULTS = ("none", "wrong-window", "start-failure", "plan-timeout", "wrong-target",
          "wrong-config", "wrong-limit", "wrong-pid", "wrong-features", "slow-start", "slow-stream",
          "exit-after-reply")


def native_target():
    os_name = {"linux": "linux", "win32": "windows", "darwin": "macos"}[sys.platform]
    arch = {"x86_64": "x64", "amd64": "x64", "arm64": "arm64",
            "aarch64": "arm64"}[platform.machine().lower()]
    return f"{os_name}-{arch}"


def stage(target, output, component="ext_fixture", revision="A", fault="none", abi=None):
    if (target != native_target() or not re.fullmatch(r"ext_[a-z][a-z0-9_]{0,39}", component)
            or not re.fullmatch(r"[A-Z][A-Z0-9]{0,7}", revision) or fault not in FAULTS):
        raise ValueError("Invalid native test target, name, revision or fault")
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        raise RuntimeError("The test requires a local C compiler")
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Only an empty test directory may be used")
    (output / "native").mkdir(parents=True)
    name = f"idletoken-{component}" + (".exe" if sys.platform == "win32" else "")
    subprocess.run([compiler, "-std=c11", "-Wall", "-Wextra", "-Werror",
                    f'-DFIXTURE_REVISION="{revision}"', f'-DFIXTURE_FAULT="{fault}"',
                    str(HERE / "fixture.c"), "-o", str(output / "native" / name)],
                   timeout=30, check=True)
    (output / "adapter").mkdir()
    for path in ("serve_local.py", "LICENSE"):
        shutil.copyfile(HERE / "adapter" / path, output / "adapter" / path)
    abi = abi or ("darwin" if sys.platform == "darwin" else "gnu")
    return dict(api=2, engine="fixture", directory=str(output), shared=None,
                device=dict(kind="cpu", api="cpu", abi=abi, isa=[]),
                contexts=[32768, 409600], features=["text"], enforcesLimits=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("target")
    parser.add_argument("output", type=Path)
    parser.add_argument("--component", default="ext_fixture")
    parser.add_argument("--revision", default="A")
    parser.add_argument("--fault", choices=FAULTS, default="none")
    parser.add_argument("--abi", choices=["gnu", "darwin", "msvc", "musl"])
    print(json.dumps(stage(**vars(parser.parse_args()))))
