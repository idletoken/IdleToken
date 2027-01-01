"""Offline Linux build checks using inert archives and a simulated compiler."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local-engine"))
import build_linux_ports as ports
import stage


def sha(data):
    return hashlib.sha256(data).hexdigest()


def archive(path, prefix, files):
    with tarfile.open(path, "w:gz") as stream:
        for name, data in files.items():
            member = tarfile.TarInfo(prefix + "/" + name)
            member.size = len(data)
            stream.addfile(member, io.BytesIO(data))
    return path


class LinuxPorts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name).resolve()
        self.native = self.work / "engines"
        self.env = dict(CUDACXX=str(self.work / "nvcc"), CMAKE_TOOLCHAIN_FILE="toolchain.cmake")
        self.objdump = self.work / "cuobjdump"
        self.objdump.touch()
        self.programs = dict(stage.component_packs.programs("linux-x64"))
        self.pins, self.sources, self.rules = {}, {}, {}
        self.arches = []
        self.models = ["qwen4exp", "deepseek41", "hy4flash", "museglimmer"]
        self.elf = b"\x7fELF\x02\x01" + bytes(12) + b"\x3e\x00"
        for name, port in ports.PORTS.items():
            pin = dict(stage.LOCK["linux-x64"][name])
            files = {"LICENSE": b"test notice", "THIRD_PARTY_LICENSES": b"test licenses",
                     "serve/server.py": name.encode(), "data/profiles/test.prof": port.tag.encode()}
            support = sha(b"".join(k.encode() + b"\0" + sha(v).encode() + b"\0" for k, v in sorted(files.items())))
            original = b"old-" + name.encode()
            release = archive(self.work / pin["file"], "release", {**files, "bin/basalt": original})
            stage.unpack(release, self.native / f"sm{port.cc}", stage.basalt)
            self.pins[name] = dict(pin, sha256=stage.digest(release), programSha256=sha(original))
            files["cmake/models.cmake"] = ("set(BASALT_BUILTIN_MODELS " + " ".join(self.models) + ")\n").encode()
            src = archive(self.work / port.source()["file"], port.repo.split("/")[1] + "-" + port.commit, files)
            self.sources[name + "_source"] = src
            self.rules[name] = port._replace(sha256=stage.digest(src), size=src.stat().st_size, support=support)
        self.code = None

    def cmake(self, cmd, *, env, check):
        self.assertIs(env, self.env)
        self.assertTrue(check)
        self.assertEqual(cmd[0], "cmake")
        if cmd[1] == "--build":
            self.assertEqual(cmd[2:5], [self.build, "--target", "basalt"])
            (self.source / "bin").mkdir()
            (self.source / "bin/basalt").write_bytes(self.elf + self.arch.encode())
            return
        for flag in ("-DBASALT_PYTHON_ENV=OFF", "-DBUILD_TESTING=OFF", "-DBASALT_MODELS=all",
                     "-DBASALT_CUDA_RUNPATH=OFF", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
                     "-DCMAKE_CUDA_COMPILER=" + Path(env["CUDACXX"]).as_posix()):
            self.assertIn(flag, cmd)
        self.source, self.build = cmd[cmd.index("-S") + 1], cmd[cmd.index("-B") + 1]
        self.arch, = (flag.split("=")[1] for flag in cmd if str(flag).startswith("-DCMAKE_CUDA_ARCHITECTURES="))
        self.arches.append(self.arch)
        inc = self.build / "generated/builtin_models.inc"
        inc.parent.mkdir(parents=True)
        inc.write_text("".join(f"BASALT_BUILT_MODEL({name})\n" for name in self.models), encoding="ascii")

    def listing(self, cmd, *, env, text):
        self.assertEqual(cmd, [self.objdump, "--list-elf", self.source / "bin/basalt"])
        return self.code if self.code is not None else "ELF file 1: fixture.sm_" + self.arch + ".cubin\n"

    def compile(self):
        with patch.object(ports, "PORTS", self.rules), patch.object(ports.subprocess, "run", self.cmake), \
                patch.object(ports.subprocess, "check_output", self.listing):
            ports.build(self.native, self.pins, self.sources, self.programs, self.env, stage.unpack, stage.digest)

    def test_only_build_host_fetches_pinned_sources(self):
        self.assertNotIn("build_linux_ports.py", stage.bootstrap_files())
        inputs = ports.inputs(self.env)
        self.assertEqual(set(inputs), {"basalt_ampere_source", "basalt_ada_source"})
        for name, pin in inputs.items():
            self.assertTrue(pin["direct"])
            self.assertRegex(pin["url"], r"^https://codeload\.github\.com/[^/]+/[^/]+/tar\.gz/[a-f0-9]{40}$")
            self.assertIn(pin["url"].split("/")[-1], pin["file"])
            self.assertLess(pin["bytes"], 20 << 20)
            with patch.dict(os.environ, IDLETOKEN_RUNTIME_OFFLINE="1"), patch.object(stage.subprocess, "run") as net:
                with self.assertRaisesRegex(ValueError, "offline input"):
                    stage.asset(self.work, pin)
                net.assert_not_called()
        self.objdump.unlink()
        with self.assertRaisesRegex(ValueError, "cuobjdump"):
            ports.inputs(self.env)

    def test_two_pinned_programs_keep_separate_receipts_and_support(self):
        self.compile()
        self.assertEqual(self.arches, ["86", "89"])
        packs = stage.component_packs
        groups = packs.groups(self.native, "linux-x64")
        for name, rule in self.rules.items():
            base = self.native / f"sm{rule.cc}"
            binary = self.native / self.programs[name]
            self.assertEqual(binary.read_bytes(), self.elf + str(rule.cc).encode())
            self.assertEqual((base / "basalt/serve/server.py").read_bytes(), name.encode())
            self.assertEqual((base / "data/profiles/test.prof").read_bytes(), rule.tag.encode())
            receipt = json.loads((base / "basalt/linux-build-v1.json").read_bytes())
            pin = self.pins[name]
            self.assertEqual(receipt, dict(schema=1, target="linux-x64", component=name, cc=rule.cc,
                             tag=rule.tag, commit=rule.commit, sourceSha256=rule.sha256,
                             upstreamSha256=pin["sha256"], upstreamProgramSha256=pin["programSha256"],
                             supportSha256=rule.support, programSha256=stage.digest(binary),
                             recipeSha256=stage.digest(Path(ports.__file__))))
            pack = packs.encode(self.work, "linux-x64", groups[name], self.programs[name])
            packs.verify_asset("linux-x64", pack, self.work)
            marker, = [row for row in pack["files"] if row["path"].endswith("/linux-build-v1.json")]
            self.assertEqual(marker["path"], f"sm{rule.cc}/basalt/linux-build-v1.json")
            self.assertFalse(marker["executable"])
            self.assertEqual([row["sha256"] for row in pack["files"] if row["executable"]],
                             [receipt["programSha256"]])
        self.assertFalse((self.native / "native-builds.json").exists())
        self.assertFalse(list(self.native.rglob("owner-kv-v1.json")))

    def test_source_fetch_cannot_redirect_or_retry(self):
        sample = b"test source"
        pin = dict(ports.PORTS["basalt_ada"].source(), bytes=len(sample), sha256=sha(sample))

        def fetch(cmd, *, check):
            self.assertTrue(check)
            self.assertEqual(cmd[-1], pin["url"])
            self.assertEqual(cmd[cmd.index("--proto") + 1], "=https")
            for flag in ("--max-redirs", "--retry"):
                self.assertEqual(cmd[cmd.index(flag) + 1], "0")
            self.assertEqual(cmd[cmd.index("--max-filesize") + 1], str(len(sample)))
            Path(cmd[cmd.index("-o") + 1]).write_bytes(sample)

        with patch.dict(os.environ, IDLETOKEN_RUNTIME_OFFLINE="0"), \
                patch.object(stage.subprocess, "run", side_effect=fetch) as net:
            self.assertEqual(stage.asset(self.work, pin).read_bytes(), sample)
            self.assertEqual(stage.asset(self.work, pin).read_bytes(), sample)
            net.assert_called_once()

    def test_new_elf_still_subject_to_jammy_abi_and_dependency_checks(self):
        self.compile()
        with patch.object(stage.basalt_runtime, "TARGET", "linux-x64"), \
                patch.object(stage.subprocess, "check_output") as system:
            for search in ("/tools/lib:$ORIGIN", "", "$ORIGIN:", "$ORIGIN/../cuda12", "."):
                system.return_value = f"(RUNPATH) Library runpath: [{search}]"
                with self.assertRaisesRegex(ValueError, "Non-portable native"):
                    stage.check_linux_dependencies(self.native, "linux-x64")
            system.return_value = "Name: GLIBC_2.38"
            with self.assertRaisesRegex(ValueError, "above the 2.35"):
                stage.check_linux_dependencies(self.native, "linux-x64")
            system.side_effect = lambda cmd, **kw: (
                "Name: GLIBC_2.35" if cmd[0] == "readelf" else
                "libstdc++.so.6 => not found" if "sm89" in Path(cmd[-1]).parts else "")
            with self.assertRaisesRegex(ValueError, "Missing dependency.*sm89"):
                stage.check_linux_dependencies(self.native, "linux-x64")

    def test_headless_python_omits_native_console_libraries_but_keeps_notices(self):
        for entry in ("libtcl9.0.so", "libtcl9tk9.0.so", "thread3.0/libtcl9thread3.0.so",
                      "python3.12/lib-dynload/_tkinter.cpython-312-x86_64-linux-gnu.so"):
            self.assertIsNone(stage.interpreter("python/lib/" + entry))
        for entry in ("python/lib/tcl9.0/license.terms", "python/lib/libpython3.12.so"):
            self.assertEqual(stage.interpreter(entry), entry)

    def test_native_rebuild_has_stable_distinct_seeds_and_no_external_search_path(self):
        def flags(base, obj):
            return ports.compile_args(base / "src", base / "out", "CUDA",
                                      ["-c", "sample.cu", "-o", str(base / "out" / obj)])
        def seed(arguments):
            result, = (a for a in arguments if a.startswith("--frandom-seed="))
            return result
        args = flags(self.work, "alpha.cu.o")
        self.assertIn("--objdir-as-tempdir", args)
        self.assertIn("-Xcompiler=-ffile-prefix-map=" + str(self.work / "src") + "=./src", args)
        self.assertEqual(seed(args), seed(flags(self.work / "another root", "alpha.cu.o")))
        self.assertNotEqual(seed(args), seed(flags(self.work, "beta.cu.o")))
        def cuda_name(argv):
            return argv[argv.index("-Xcudafe") + 1]
        self.assertEqual(cuda_name(args), "--orig_src_path_name,/__idletoken_build__/obj/" +
                         seed(args).split("0x")[1] + ".cu")
        self.assertEqual(cuda_name(args), cuda_name(flags(self.work / "other", "alpha.cu.o")))
        self.assertNotEqual(cuda_name(args), cuda_name(flags(self.work, "other/alpha.cu.o")))
        self.assertIn("sample.cu", args)
        with self.assertRaises(ValueError):
            flags(self.work, "../outside.o")
        options = ports.linux_options(self.work / "src", self.work / "out")
        self.assertIn("-DCMAKE_INSTALL_RPATH=$ORIGIN", options)
        for lang in ("C", "CXX", "CUDA"):
            self.assertTrue(any(x.startswith(f"-DCMAKE_{lang}_COMPILER_LAUNCHER=") for x in options))

    def test_launcher_rejects_module_overrides_and_truncated_output(self):
        binary = str(self.work / "out/test.o")
        for extra in (["-o"], ["-o", ""], ["-o", binary, "-o", binary],
                      ["-o", binary, "-Xcudafe=--orig_src_path_name,b.cu"],
                      ["-o", binary, "--frandom-seed=0x1"]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                ports.compile_args(self.work / "src", self.work / "out", "CUDA", extra)
        self.assertNotIn("-Xcudafe", ports.compile_args(
            self.work / "src", self.work / "out", "CXX", ["-c", "a.cpp", "-o", binary]))

    def test_wrong_program_tag_or_source_rejected_before_cmake(self):
        key = "basalt_ampere"
        pin = self.pins[key]
        for change in (dict(url=self.pins["basalt_ada"]["url"]), dict(programSha256="0" * 64)):
            with patch.dict(pin, change), self.assertRaisesRegex(ValueError, "upstream"):
                self.compile()
        src = self.sources[key + "_source"]
        src.write_bytes(bytes(src.stat().st_size))
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            self.compile()
        self.assertFalse(self.arches)

    def test_wrong_support_or_missing_license_rejected_before_cmake(self):
        base = self.native / "sm86/basalt"
        server = base / "serve/server.py"
        server.write_bytes(b"basalt_ada")
        with self.assertRaisesRegex(ValueError, "differs"):
            self.compile()
        server.write_bytes(b"basalt_ampere")
        (base / "LICENSE").unlink()
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.compile()
        self.assertFalse(self.arches)

    def test_wrong_elf_arch_or_incomplete_model_registration_fails_closed(self):
        for listing in ("", "sm_89", "sm_86 sm_89", "sm_86 sm_90a"):
            self.code = listing
            with self.assertRaisesRegex(ValueError, "device code"):
                self.compile()
        self.elf = b"non-Linux"
        with self.assertRaisesRegex(ValueError, "x86-64"):
            self.compile()
        self.models.pop()
        with self.assertRaisesRegex(ValueError, "registration"):
            self.compile()
        self.assertFalse(list(self.native.rglob("linux-build-v1.json")))
        self.assertEqual(stage.digest(self.native / self.programs["basalt_ampere"]),
                         self.pins["basalt_ampere"]["programSha256"])


if __name__ == "__main__":
    unittest.main()
