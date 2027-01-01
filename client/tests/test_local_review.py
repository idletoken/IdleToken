"""Review the built-in adapter contract without loading a model or a GPU kernel."""
from contextlib import ExitStack
import errno
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local-engine"))
import serve_local as host
import strata_adapter as strata


class ReviewTests(unittest.TestCase):
    def test_shared_rust_vectors(self):
        row = dict(key="reviewed", cc=89, status="estimated", reason="FIT", effectiveContext=32768,
                   vision=True, hybrid=True, diskOffload=False, cpuWork="experts",
                   launchRecipeSha256="a"*64, buildSha256="b"*64, configurationSha256="c"*64,
                   placementSha256="d"*64, gpuBytes=20123456789, ramBytes=9481234567,
                   ssdBytes=0, expertDiskBytes=0)
        for exact, expected in [
                (False, "849bda5ac6c1ae11464987f4fde1e09ad99e67ac256c94dac51544d48c5f2bdd"),
                (True, "9a17eee211f6ba2b5ce5fd4b8d3b755cbf96aee16a8ee39a9978b0a1f992821b")]:
            self.assertEqual(host.review_digest(row, exact), expected)
            value = f"{'0'*64}:{int(exact)}:{expected}"
            self.assertEqual(host.launch_review(value), (exact, expected))
            for bad in (value.upper(), value[1:], value + " ", value[:65] + "2" + value[66:]):
                with self.assertRaises(ValueError):
                    host.launch_review(bad)
        self.assertIsNone(host.launch_review(None))

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.work = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.profile = dict(engine="strata", key="reviewed", family="qwen", quant="fixture")
        self.opts = SimpleNamespace(ctx=32768, model="test", port=14539, cc=120,
                                    unified=0, preflight=True, capped=False,
                                    key="reviewed", quant="fixture", max_vram_mb=0, max_ram_mb=0,
                                    vram_total=17000000000, ram_total=32000000000,
                                    vram=16000000000, ram=24000000000)
        self.answer = dict(status="estimated", reason="FIT", effectiveContext=32768,
                           gpuBytes=9000000000, ramBytes=6000000000, ssdBytes=0,
                           expertTotalBytes=4000000000, expertGpuBytes=1000000000,
                           tableDiskBytes=0, expertDiskBytes=0, cpuWork="experts",
                           placement="hybrid", kv="int8", prefill="auto", expertSlots=12)
        self.paths = [Path(__file__).resolve()]
        def mock(module, name, **kwargs):
            return self.stack.enter_context(patch.object(module, name, **kwargs))
        mock(host, "candidates", return_value=[self.profile])
        mock(host, "weight_paths", return_value=self.paths)
        mock(host, "build_hash", return_value=(host.basalt_runtime.TARGET, "b"*64))
        mock(host, "component_stamp", return_value=["f"*64, None])
        mock(host.basalt_runtime, "resolve", return_value=None)
        mock(host.strata_runtime, "program", return_value=self.paths[0])
        self.plan = mock(strata, "plan", side_effect=lambda *_: dict(self.answer))

    def check(self):
        return host.check_plan(self.opts, self.profile, self.paths, self.work)

    def test_metadata_deficit_is_typed_and_only_valid_for_a_disk_refusal(self):
        self.answer = dict(status="blocked", reason="DISK_SPACE", metadataGapBytes=65535)
        row = self.check()
        self.assertEqual(row["metadataGapBytes"], 65535)
        self.assertEqual(row["status"], "blocked")
        for field, value in [("metadataGapBytes", n) for n in (0, -1, True, 1 << 53, "file")] + [
                ("status", "estimated"), ("reason", "DISK_UNAVAILABLE")]:
            with self.subTest(field=field, value=value), patch.dict(self.answer, {field: value}):
                self.assertNotIn("metadataGapBytes", self.check())

    def test_private_scratch_failure_never_uses_network_or_cwd(self):
        from contextlib import redirect_stdout
        import io
        args = ["--preflight", "--cache", str(self.work), "auto", "test", "", str(self.work),
                "0", "32768", "100", "100", "0", "120", "200", "200", "0", "0", "100"]
        for number, code in [(errno.ENOSPC, "DISK_SPACE"), (errno.EROFS, "DISK_UNAVAILABLE")]:
            out = io.StringIO()
            failure = OSError(number, "PRIVATE_DIAGNOSTIC")
            with patch.object(host.tempfile, "TemporaryDirectory", side_effect=failure), redirect_stdout(out):
                self.assertEqual(host.main(args), 0)
            self.assertEqual(json.loads(out.getvalue()), [
                dict(key="reviewed", cc=120, status="blocked", reason=code)])
            self.plan.assert_not_called()

    def test_preflight_and_recheck_share_evidence_and_stable_recipe(self):
        row = self.check()
        self.assertEqual(len(row["configurationSha256"]), 64)
        self.assertEqual(len(row["placementSha256"]), 64)
        self.opts.preflight = False
        self.opts.review = True, host.review_digest(row, True)
        self.opts.ram -= 65536
        self.opts.vram += 4096
        self.assertEqual(self.check(), row)
        self.answer["ramBytes"] -= 1
        newer = self.check()
        self.assertNotEqual(host.review_digest(newer, True), self.opts.review[1])
        self.assertEqual(host.review_digest(newer, False), host.review_digest(row, False))
        self.answer["ramBytes"] += 1
        for key, value in [("kv", "fp16"), ("placement", "resident"), ("cpuWork", "selector"),
                           ("expertSlots", 13), ("expertGpuBytes", self.answer["expertTotalBytes"]),
                           ("dflash", True), ("kvResident", 1024), ("vision", True),
                           ("dsparkMode", "on"), ("prefill", 2048)]:
            with self.subTest(key=key), patch.dict(self.answer, {key: value}):
                self.assertNotEqual(self.check()["launchRecipeSha256"], row["launchRecipeSha256"])
        with patch.dict(self.answer, ssdBytes=1, expertDiskBytes=1):
            self.assertNotEqual(self.check()["launchRecipeSha256"], row["launchRecipeSha256"])
        with patch.object(host.strata_runtime, "decode_options", return_value=("--draft-k", "7")):
            self.assertNotEqual(self.check()["launchRecipeSha256"], row["launchRecipeSha256"])

    def test_partial_is_bound_but_does_not_acquire_measurements(self):
        self.answer.update(status="unknown", reason="QWEN_HYBRID")
        row = self.check()
        self.assertNotIn("configurationSha256", row)
        self.assertNotIn("placementSha256", row)
        self.assertEqual(len(row["launchRecipeSha256"]), 64)
        self.opts.review = False, host.review_digest(row, False)
        self.opts.preflight = False
        self.assertEqual(self.check(), row)
        self.answer["kv"] = "fp16"
        with patch.object(strata, "start") as start:
            self.assertEqual(host.run(self.opts, self.work), 78)
            start.assert_not_called()

    def test_exact_rejects_drift_before_loading_and_consumes_once(self):
        self.opts.review = True, host.review_digest(self.check(), True)
        self.opts.preflight = False
        with patch.dict(self.answer, ramBytes=6000000001), patch.object(strata, "start") as start:
            self.assertEqual(host.run(self.opts, self.work), 78)
            start.assert_not_called()
        self.plan.reset_mock()
        with patch.object(strata, "_exe", side_effect=RuntimeError("loader")):
            with self.assertRaisesRegex(RuntimeError, "loader"):
                host.run(self.opts, self.work)
            with self.assertRaisesRegex(ValueError, "FULL_REVIEW_REQUIRED"):
                strata.start(self.opts, self.profile, self.paths, self.work, None)
            self.plan.assert_called_once()


# This process is only a strict readiness fixture. It has no generation API.
ADAPTER = r"""
import http.server, json, os, pathlib, sys
case = pathlib.Path(sys.argv[4]).read_text()
pathlib.Path("started").touch()
review = os.environ.get("IDLETOKEN_LOCAL_REVIEW")
if case.startswith("legacy"):
    assert review is None
else:
    assert review and review[67:] == "a"*64
if case in ("changed", "legacy-exit"):
    sys.exit(78)
if case == "spoof":
    print("[REVIEW_CHANGED]", file=sys.stderr, flush=True)
    sys.exit(1)
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == "/ready"
        self.server.probes = getattr(self.server, "probes", 0) + 1
        nth = self.server.probes
        receipt = dict(status="ok", pid=os.getpid())
        if case in ("vision", "caps-all"):
            receipt["vision"] = True
        if case.startswith("caps-") and case != "caps-missing":
            assert os.environ.get("IDLETOKEN_APP_CAPS") == "1"
            if case == "caps-order":
                receipt.update(structured=True, tools=True)
            else:
                receipt.update(tools=case != "caps-text", structured=case != "caps-text")
            if case == "caps-unsafe":
                receipt["structured"] = "true"
        if review and case != "no-echo":
            mismatch = case == "bad-echo" or (case == "caps-loading-bad" and nth > 1)
            receipt["reviewSha256"] = ("b" if mismatch else "a")*64
        status = 200
        if case in ("caps-loading", "caps-loading-bad", "caps-failed", "caps-false-ready"):
            pathlib.Path("probes").write_text(str(nth))
            if nth == 1:
                status = 500 if case == "caps-failed" else 503
                # A non-200 cannot claim readiness even with an exact receipt.
                if case != "caps-false-ready":
                    receipt = dict(status="failed" if status == 500 else "loading")
            elif case == "caps-false-ready":
                receipt = dict(status="failed")
                status = 500
        raw = json.dumps(receipt, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
http.server.HTTPServer(("127.0.0.1", int(sys.argv[5])), Handler).serve_forever()
"""


class CoordinatorReviewTests(unittest.TestCase):
    coordinator = None

    def test_built_in_adapter_receipts(self):
        if not self.coordinator:
            self.skipTest("Pass a coordinator for the loopback tests")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            env = {k: os.environ[k] for k in ("PATH", "WINDIR", "SystemRoot", "SYSTEMROOT") if k in os.environ}
            env.update(HOME=str(root), USERPROFILE=str(root), LOCALAPPDATA=str(root), APPDATA=str(root),
                       TMPDIR=str(root), TMP=str(root), TEMP=str(root), IDLETOKEN_DISTRIBUTION_OFFLINE="1")
            probe = subprocess.run([self.coordinator, "--probe-json"], env=env, cwd=root,
                                   capture_output=True, timeout=10)
            self.assertIn(probe.returncode, (0, 2))
            device = json.loads(probe.stdout)
            if device["hw_status"] != 0:
                self.skipTest("Standard v1 requires a supported device for the probe")
            for fault in ["legacy", "ready", "vision", "missing", "spoof-cli", "malformed", "stale", "bad-echo",
                          "no-echo", "changed", "legacy-exit", "spoof", "caps-text", "caps-all",
                          "caps-order", "caps-unsafe", "caps-missing", "caps-loading",
                          "caps-loading-bad", "caps-failed", "caps-false-ready"]:
                with self.subTest(fault=fault):
                    self.launch(root / fault, dict(env), device, fault)

    def launch(self, root, env, device, fault):
        root.mkdir()
        entry, weights = root / "serve_local.py", root / "fixture"
        entry.write_text(ADAPTER, encoding="ascii")
        weights.write_text(fault, encoding="ascii")
        with socket.socket() as outer, socket.socket() as inner:
            for s in (outer, inner):
                s.bind(("127.0.0.1", 0))
            port, internal = outer.getsockname()[1], inner.getsockname()[1]
        fingerprint = device["inventory"]["fingerprint"]
        if fault.startswith("caps-"):
            env["IDLETOKEN_APP_CAPS"] = "1"
        if not fault.startswith("legacy"):
            env.update(IDLETOKEN_DESKTOP_CONTROL="1", IDLETOKEN_INSTANCE="f"*32)
            if fault not in ("missing", "spoof-cli"):
                if fault == "stale":
                    fingerprint = "0"*64
                env["IDLETOKEN_LOCAL_REVIEW"] = fingerprint + ":0:" + ("A" if fault == "malformed" else "a")*64
        cc = device["cc_major"] * 10 + device["cc_minor"]
        args = [self.coordinator, "--local-shape", "32,4096,4096,1,0,0,32768",
                "--local-package", "reviewed", "--local-cc", str(cc),
                "--local-entry", entry, "--engine-bin", sys.executable, "--model", weights,
                "--model-id", "qwen4-35b-a3b", "--quant", "Q4", "--engine-port", str(internal),
                "--http", "--api-bind", f"127.0.0.1:{port}", "--ctx-size", "32768",
                "--max-decode", "64", "--max-vram-mb", "0", "--max-ram-mb", "0"]
        if fault == "spoof-cli":
            args += ["--local-program-sha256", "1"*64, "--local-config-sha256", "2"*64]
        allowed = fault in ("legacy", "ready", "vision", "caps-text", "caps-all", "caps-loading")
        with (root / "log").open("wb") as out:
            child = subprocess.Popen(args, cwd=root, env=env, stdin=subprocess.PIPE, stdout=out, stderr=out)
            try:
                deadline = time.monotonic() + 12
                while child.poll() is None and time.monotonic() < deadline:
                    with socket.socket() as probe:
                        probe.settimeout(.2)
                        if probe.connect_ex(("127.0.0.1", port)) == 0:
                            self.assertTrue(allowed, fault)
                            client = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                            try:
                                client.request("GET", "/idletoken/v1/stats")
                                stats = json.loads(client.getresponse().read(65536))
                            finally:
                                client.close()
                            self.assertEqual((stats["pid"], stats["vision"]), (child.pid, fault in ("vision", "caps-all")))
                            if fault == "caps-all":
                                self.assertEqual(set(stats["features"]), {"text", "tools", "vision", "structured"})
                            if fault == "caps-text":
                                self.assertEqual(stats["features"], ["text"])
                            if fault == "caps-loading":
                                self.assertGreaterEqual(int((root / "probes").read_text()), 2)
                                self.assertEqual(set(stats["features"]), {"text", "tools", "structured"})
                            self.assertNotIn("reviewSha256", stats)
                            return
                    time.sleep(.04)
                self.assertFalse(allowed, (root / "log").read_bytes()[-768:])
                self.assertNotIn(child.poll(), (None, 0))
                self.assertEqual(child.returncode == 78, fault == "changed")
                if fault in ("caps-failed", "caps-loading-bad", "caps-false-ready"):
                    self.assertEqual(int((root / "probes").read_text()), 1 if fault == "caps-failed" else 2)
                self.assertEqual((root / "started").is_file(),
                                 fault not in ("missing", "spoof-cli", "malformed", "stale"))
            finally:
                child.stdin.close()
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()


class StagedReceiptTests(unittest.TestCase):
    def test_compiled_legacy_target_binds_its_own_build(self):
        target = "linux-x64"
        profile = next(p for p in host.CATALOG["profiles"]
                       if p["engine"] == "strata" and p["family"] == "muse")
        opts = SimpleNamespace(ctx=32768, model="test", quant=profile["quant"], cc=60, capped=False,
                               unified=0, vram_total=1 << 34, ram_total=1 << 35,
                               vram=1 << 33, ram=1 << 34, max_vram_mb=0, max_ram_mb=0)
        stamp = host.runtime_stamp()
        lock = (host.ROOT / "runtime.lock.json").read_bytes()
        with tempfile.TemporaryDirectory() as d, patch.object(host, "ROOT", Path(d)), \
                patch.object(host.basalt_runtime, "TARGET", target), patch.object(host, "runtime_stamp", return_value=stamp):
            # Synthetic metadata only. Stage independently verifies the real
            # source, recipe, target, program and pack before installation.
            (host.ROOT / "runtime.lock.json").write_bytes(lock)
            index = dict(target=target, packs={
                "sm60_muse": dict(sha256="1"*64, shared="cuda12", files=[]),
                "cuda12": dict(sha256="2"*64, shared=None, files=[])})
            (host.ROOT / "components.json").write_text(json.dumps(index), encoding="ascii")
            with self.assertRaises(FileNotFoundError):
                host.launch_recipe(opts, profile, {})
            digests = set()
            for program in ("3"*64, "4"*64):
                manifest = {"sm60_muse": dict(cc=60, programSha256=program)}
                (host.ROOT / "native-builds.json").write_text(json.dumps(manifest), encoding="ascii")
                self.assertEqual(host.build_hash(opts, profile), (target, program))
                digests.add(host.launch_recipe(opts, profile, {}))
            self.assertEqual(len(digests), 2)


if __name__ == "__main__":
    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        CoordinatorReviewTests.coordinator = Path(sys.argv.pop()).resolve()
    unittest.main()
