"""Build-host only. Rebuild the locked SM86/SM89 Linux releases for glibc 2.35.

The release archives supply every support file. Their own CLIs require 2.38.
Use each tag's exact source and release options, independent of the SM120 recipe.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import NamedTuple


def linux_options(source, obj):
    """Use the same native paths and per-object seeds in both distributions."""
    launcher = [sys.executable, "-IBS", str(Path(__file__).resolve()),
                str(source.resolve()), str(obj.resolve())]
    if any(any(c in entry for c in ";\n\r") for entry in launcher):
        raise ValueError("Unsupported CMake launcher path")
    return ["-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN",
            "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF", *(
                f"-DCMAKE_{lang}_COMPILER_LAUNCHER=" + ";".join([*launcher, lang])
                for lang in ("C", "CXX", "CUDA"))]


def compile_args(source, obj, language, args):
    """CMake/Ninja launcher. The output name is unique within a build tree."""
    if (language not in ("C", "CXX", "CUDA") or args.count("-o") != 1 or
            args[-1] == "-o" or not args[args.index("-o") + 1]):
        raise ValueError("Expected one Ninja compilation output")
    output = Path(args[args.index("-o") + 1]).resolve().relative_to(obj)
    maps = [f"-ffile-prefix-map={source}=./src", f"-ffile-prefix-map={obj}=./build"]
    if language == "CUDA":
        if any("," in flag for flag in maps):
            raise ValueError("Commas cannot be escaped in an NVCC host option")
        if any("orig_src_path_name" in arg or "frandom-seed" in arg for arg in args):
            raise ValueError("CMake must not override the CUDA module identity")
        # NVCC forwards this seed to GCC/Clang. Reusing one seed across
        # translation units can generate colliding device symbols.
        seed = hashlib.sha256(output.as_posix().encode()).hexdigest()[:16]
        # cudafe also hashes the absolute input path into anonymous CUDA
        # symbols. Only map its logical name. Ninja still sees the original
        # input and dependency files (tested with CUDA 12.9 and 13.0).
        flags = ["--objdir-as-tempdir", "--frandom-seed=0x" + seed,
                 "-Xcudafe", f"--orig_src_path_name,/__idletoken_build__/obj/{seed}.cu",
                 *("-Xcompiler=" + entry for entry in maps)]
    else:
        flags = maps
    return [*flags, *args]


class Port(NamedTuple):
    cc: int
    repo: str
    tag: str
    commit: str
    size: int
    sha256: str
    support: str

    def source(self):
        return dict(file="basalt-" + self.repo.split("-")[-1].lower() + "-" + self.commit + ".tgz",
                    url=f"https://codeload.github.com/{self.repo}/tar.gz/{self.commit}",
                    bytes=self.size, sha256=self.sha256, direct=True)


PORTS = {
    "basalt_ampere": Port(86, "dunkman/Basalt-Ampere", "v0.11.0-ampere.2",
                          "3c7a824a8379f064be0337824e4f35287141f5be", 19092638,
                          "0750776aa7677008929fa1c0c9495b91a51cf3061c65b9c75f6b98462f74c3df",
                          "4d0f209c286464db6b0bba50476464d3ec62ae3ab8757864b91047ad6f3ed075"),
    "basalt_ada": Port(89, "KurrynDev13/Basalt-Ada", "v0.11.0-ada.3",
                       "9cee10da1369a19cce3fd0cc42d28b9faf5c1dd5", 17471462,
                       "a3bdc5fa74c29dc0edd6a9b2440e81a70f21775f15ae087cdba1156a9378c371",
                       "102fea2a421302e72a2940d4970ed37350967adae8fece20dc518cf77a0e3f2d"),
}


def inputs(env):
    if not Path(env["CUDACXX"]).with_name("cuobjdump").is_file():
        raise ValueError("Missing cuobjdump in the CUDA 13 toolkit")
    return {key + "_source": port.source() for key, port in PORTS.items()}


def companions(base, source, digest):
    """Reconstruct upstream names after stage.basalt relocates data/profiles."""
    members = {}
    for folder in ("basalt", "data"):
        root = base / folder
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Missing Linux Basalt release folder")
        for path in root.rglob("*"):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError("Invalid Linux Basalt support file")
            if path.is_dir():
                continue
            name = path.relative_to(root if folder == "basalt" else base).as_posix()
            actual = digest(path)
            if name in members or not (source / name).is_file() or actual != digest(source / name):
                raise ValueError("Linux Basalt support file differs from source: " + name)
            members[name] = actual
    # Bind both names and bytes. Missing licenses, model profiles or modules
    # must fail even when all remaining files match the source commit.
    h = hashlib.sha256()
    for name, value in sorted(members.items()):
        h.update(name.encode() + b"\0" + value.encode() + b"\0")
    return h.hexdigest()


def compile_port(source, obj, cc, env):
    arch = str(cc)
    nvcc = Path(env["CUDACXX"])
    subprocess.run(["cmake", "-S", source, "-B", obj, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF", "-DBASALT_MODELS=all",
                    "-DBASALT_PYTHON_ENV=OFF", "-DBASALT_CUDA_RUNPATH=OFF",
                    *linux_options(source, obj),
                    "-DCMAKE_CUDA_ARCHITECTURES=" + arch, "-DCMAKE_CUDA_COMPILER=" + nvcc.as_posix(),
                    "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"], env=env, check=True)
    # Match the upstream release workflow's complete registration check.
    cmake = (source / "cmake/models.cmake").read_text(encoding="utf-8")
    names = re.findall(r"^set\(BASALT_BUILTIN_MODELS ([^)]+)\)$", cmake, re.M)
    generated = (obj / "generated/builtin_models.inc").read_text(encoding="utf-8")
    built = re.findall(r"^BASALT_BUILT_MODEL\(([^)]+)\)$", generated, re.M)
    if len(names) != 1 or not built or sorted(names[0].split()) != sorted(built):
        raise ValueError("Incomplete Linux Basalt model registration")
    binary = source / "bin/basalt"
    if binary.exists() or binary.is_symlink():
        raise ValueError("Unexpected prebuilt Linux Basalt program")
    subprocess.run(["cmake", "--build", obj, "--target", "basalt", "--parallel",
                    env.get("CMAKE_BUILD_PARALLEL_LEVEL") or "4"], env=env, check=True)
    if binary.is_symlink() or not binary.is_file():
        raise ValueError("Missing Linux Basalt program")
    with binary.open("rb") as stream:
        header = stream.read(20)
    if header[:6] != b"\x7fELF\x02\x01" or header[18:] != b"\x3e\x00":
        raise ValueError("Expected an x86-64 Linux Basalt ELF")
    listing = subprocess.check_output([nvcc.with_name("cuobjdump"), "--list-elf", binary],
                                      env=env, text=True)
    if set(re.findall(r"sm_([0-9]+[a-zA-Z]*)", listing)) != {arch}:
        raise ValueError("Unexpected device code in Linux Basalt SM" + arch)
    return binary


def build(native, pins, archives, programs, env, unpack, digest):
    """Replace only the two authenticated CLIs in the private staging tree."""
    for name, port in PORTS.items():
        prefix = Path(f"sm{port.cc}")
        base = native / prefix
        program = base / "native/idletoken-inference"
        pin = pins[name]
        if (programs[name] != prefix / "native/idletoken-inference" or program.is_symlink()
                or not program.is_file() or digest(program) != pin["programSha256"]
                or pin["url"] != f"https://github.com/{port.repo}/releases/download/{port.tag}/{pin['file']}"):
            raise ValueError("Wrong upstream Linux Basalt program or tag: " + name)
        with tempfile.TemporaryDirectory(dir=native.parent, prefix=name + "-") as folder:
            work = Path(folder)
            source = work / "source"
            archive = archives[name + "_source"]
            if archive.is_symlink() or not archive.is_file() or archive.stat().st_size != port.size:
                raise ValueError("Invalid Linux Basalt source: " + name)
            # Authenticate the same private copy that will feed the build.
            local = work / "source.tgz"
            shutil.copyfile(archive, local)
            if digest(local) != port.sha256:
                raise ValueError("Unreviewed Linux Basalt source: " + name)
            root = port.repo.split("/")[1] + "-" + port.commit
            unpack(local, source, lambda path: path.partition("/")[2] if path.startswith(root + "/") else None)
            if companions(base, source, digest) != port.support:
                raise ValueError("Wrong Linux Basalt release support manifest: " + name)
            binary = compile_port(source, work / "build", port.cc, env)
            shutil.copyfile(binary, program)
            program.chmod(0o755)
            receipt = dict(schema=1, target="linux-x64", component=name, cc=port.cc,
                           tag=port.tag, commit=port.commit, sourceSha256=port.sha256,
                           upstreamSha256=pin["sha256"], upstreamProgramSha256=pin["programSha256"],
                           supportSha256=port.support, programSha256=digest(program),
                           recipeSha256=digest(Path(__file__)))
            with (base / "basalt/linux-build-v1.json").open("x", encoding="ascii") as stream:
                stream.write(json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    # Only used by the trusted build host. No shell expansion or user config.
    src, out, lang, compiler, *arguments = sys.argv[1:]
    os.execv(compiler, [compiler, *compile_args(src, out, lang, arguments)])
