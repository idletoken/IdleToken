"""Build-host only. Compile the missing Pascal components and Linux V100 CLI.

Inputs are fresh copies of the sources authenticated by stage.py. These
changes are confined to the SM 6.0 build tree. Official binaries for the
other architectures, and their CPU and native DP4A paths, stay untouched.
"""
from functools import lru_cache
import os
from pathlib import Path
import re
import shutil
import subprocess


def patch_pascal(source):
    # The split DSV41 engine calls CUDA's intrinsic directly. Reuse the
    # signed, four-lane implementation shipped in Strata's main engine.
    for name, count in (("ds4_gguf.cu", 16), ("ds4_iq.cu", 40)):
        path = source / name
        code = path.read_text(encoding="utf-8")
        if code.count("__dp4a(") != count:
            raise ValueError("Review SM 6.0 signed dots in " + name)
        path.write_text('#include "strata/kernels/dp4a.hpp"\n' +
                        code.replace("__dp4a(", "STRATA_DP4A("), encoding="utf-8")
    # The two EXL3 codebook sums are UNSIGNED. Use their existing portable
    # unsigned expression, not the signed emulation above.
    for name in ("exl3.cu", "exl3_legacy.cu"):
        path = source / "vendor" / name
        code = path.read_text(encoding="utf-8")
        old = "return __dp4a(x, 0x01010101u, acc);"
        if code.count(old) != 1:
            raise ValueError("Review SM 6.0 unsigned byte sum in " + name)
        path.write_text(code.replace(old, "return acc + (x & 255u) + ((x >> 8) & 255u) + "
                                     "((x >> 16) & 255u) + (x >> 24);"), encoding="utf-8")


def _pin_toolkit(env, nvcc, *, windows):
    # Windows normalizes names in os.environ and vcvars output, but this
    # child environment is an ordinary, case-sensitive dict. Never leave a
    # second spelling for the CUDA 13 build to inherit from the CUDA 12 host.
    if windows:
        for name in tuple(env):
            if name.upper() == "CUDATOOLKIT_ROOT":
                del env[name]
    env["CUDACXX"] = str(nvcc)
    env["CUDA_PATH"] = env["CUDAToolkit_ROOT"] = str(nvcc.parent.parent)


@lru_cache(maxsize=1)
def toolchain():
    """Check the release host before downloading multi-GB runtime archives."""
    nvcc = os.environ.get("CUDACXX")
    if not nvcc:
        toolkit = os.environ.get("CUDA_PATH_V12_9") if os.name == "nt" else "/usr/local/cuda-12.9"
        candidate = Path(toolkit) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc") if toolkit else None
        nvcc = candidate if candidate and candidate.is_file() else shutil.which("nvcc")
    if not nvcc:
        raise ValueError("CUDA 12.9 is required on the desktop build host")
    nvcc = Path(shutil.which(str(nvcc)) or nvcc).resolve()
    version = subprocess.check_output([nvcc, "--version"], text=True)
    if not re.search(r"release 12\.9,", version):
        raise ValueError("Select the CUDA 12.9 toolchain with CUDACXX")
    env = os.environ.copy()
    _pin_toolkit(env, nvcc, windows=os.name == "nt")
    env["PATH"] = str(nvcc.parent) + os.pathsep + env["PATH"]
    if os.name == "nt" and not shutil.which("cl"):
        # A Tauri build can run in a GNU or ordinary shell. Keep the MSVC
        # environment local to the two CUDA component builds.
        finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        vs = subprocess.check_output([finder, "-latest", "-products", "*", "-requires",
                                      "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                      "-property", "installationPath", "-utf8"], encoding="utf-8").strip()
        if not vs:
            raise ValueError("The Windows CUDA build requires MSVC x64")
        env["IDLETOKEN_VCVARS"] = str(Path(vs) / "VC/Auxiliary/Build/vcvars64.bat")
        lines = subprocess.check_output('cmd.exe /d /u /c call "%IDLETOKEN_VCVARS%" >nul && set',
                                        env=env, encoding="utf-16le")
        for line in lines.splitlines():
            key, sep, value = line.partition("=")
            if key and sep:
                env[key.upper()] = value
        _pin_toolkit(env, nvcc, windows=True)
    for command in ("cmake", "ninja", "cuobjdump"):
        if not shutil.which(command, path=env["PATH"]):
            raise ValueError("Missing desktop build tool: " + command)
    return nvcc, env


def build(source, directory, kind, out):
    nvcc, env = toolchain()
    lapilli = kind == "lapilli"
    arch = "70" if lapilli else "60"
    if lapilli:
        target = "basalt"
        options = ["-DBASALT_MODELS=qwen4exp;deepseek41", "-DBASALT_PYTHON_ENV=OFF",
                   "-DBUILD_TESTING=OFF"]
    else:
        family = {"muse": "glimmer", "deepseek": "dsv41"}[kind]
        source = source / "engine/src" / family
        target = "strata-" + family
        if family == "dsv41":
            patch_pascal(source)
        options = ["-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_ENABLE_CUDA=ON"]
    if os.name != "nt":
        from build_linux_ports import linux_options
        options += linux_options(source, directory)
        if lapilli:
            options.append("-DBASALT_CUDA_RUNPATH=OFF")
    subprocess.run(["cmake", "-S", source, "-B", directory, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=" + arch,
                    "-DCMAKE_CUDA_COMPILER=" + nvcc.as_posix(), *options], env=env, check=True)
    jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or "4"
    subprocess.run(["cmake", "--build", directory, "--target", target, "--parallel", jobs], env=env, check=True)
    binary = (source / "bin" if lapilli else directory) / (target + (".exe" if os.name == "nt" else ""))
    tool = nvcc.with_name("cuobjdump" + nvcc.suffix)
    listing = subprocess.check_output([tool, "--list-elf", binary], text=True)
    if set(re.findall(r"\bsm_(\d+)\b", listing)) != {arch}:
        raise ValueError("Unexpected device code in " + target)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(binary, out)
    out.chmod(0o755)
