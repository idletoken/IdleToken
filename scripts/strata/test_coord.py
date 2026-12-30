"""Admission guards for a local Windows coordinator build. No generated responses."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(sys.platform == "win32" and os.environ.get("IDLETOKEN_TEST_COORD"),
                     "set IDLETOKEN_TEST_COORD to the built coordinator")
class AdmissionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="IdleToken test ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root/".idletoken").mkdir()
        self.bin = str(Path(os.environ["IDLETOKEN_TEST_COORD"]).resolve(strict=True))
        self.env = {k:os.environ[k] for k in ("SystemRoot","WINDIR","TEMP","TMP","COMSPEC",
                    "SystemDrive","NUMBER_OF_PROCESSORS","PATHEXT","PROCESSOR_ARCHITECTURE","PATH")
                    if k in os.environ}
        self.env["HOME"] = self.env["USERPROFILE"] = str(self.root)
        self.preset = ["--http","--engine-bin",str(self.root/"absent.exe"),
                       "--model",str(self.root/"none.gguf")]
        self.strata = ["--strata-bin",str(self.root/"absent-strata.exe")]

    def run_coord(self, args):
        p = subprocess.run([self.bin,*args], cwd=self.root, env=self.env, capture_output=True,
                           stdin=subprocess.DEVNULL, timeout=35)
        return p.returncode,p.stdout+p.stderr

    def refused(self, args, needle):
        rc,log = self.run_coord(args)
        self.assertEqual(rc,2,log[-300:])
        self.assertIn(needle,log)

    def test_selftest(self):
        rc,log = self.run_coord(["--selftest"])
        self.assertEqual(rc,0,log[-300:])
        self.assertIn(b"selftest: ALL PASS",log)
        self.assertIn(b"local workspace: preserve production",log)

    def test_flash_requires_local_loopback_without_platform(self):
        flash = self.preset + ["--strata-qwen","qwen3.8-flash-next","--ctx-size","8192"]
        for flags in (["--shared"], ["--api-unix",str(self.root/"ipc")],
                      ["--api-bind","0.0.0.0:8000"], ["--api-bind","127.0.0.1:0"],
                      ["--api-bind","127.0.0.1:65536"], ["--api-bind","127.0.0.1:80x"],
                      ["--overflow-url","https://example.invalid"], ["--overflow-key","test"]):
            with self.subTest(flags=flags):
                self.refused(flash+flags,b"Flash-Next requires local loopback only")
        self.refused(flash+["--force-cluster"],b"standalone loopback 8K")

    def test_qwen_requires_one_shared_text_backend(self):
        # The admission checks run before either binary or a model can be loaded.
        qwen = ["--strata-qwen","qwen4-35b-a3b"]
        standard = ["--shared","--api-unix",str(self.root/"ipc"),"--ctx-size","8192"]
        reason = b"--strata-qwen needs a standalone shared 8K text service"
        for flags in (standard[1:], standard[:1]+standard[3:], standard[:-1]+["16384"],
                      standard+self.strata, standard+["--num-workers","1"],
                      standard+["--strata-nvfp4"]):
            with self.subTest(flags=flags):
                self.refused(self.preset+qwen+flags,reason)
        self.env["IDLETOKEN_LLAMA_ARGS"] = "--device CPU"
        self.refused(self.preset+qwen+standard,reason)

    def test_configuration_requires_path(self):
        for flag in ("--strata-required","--strata-nvfp4"):
            self.refused(self.preset+[flag],b"Strata requires --strata-bin")


if __name__ == "__main__":
    unittest.main()
