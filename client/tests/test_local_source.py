"""Local-only bootstrap, plan scope, cold startup and artifact format regressions."""
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local-engine"))
import component_packs as packs
from session_state import NativeLifetime, SessionBoundary, StartupCheck
import serve_local
import stage


class Process:
    code = None

    def poll(self):
        return self.code


class Service:
    def __init__(self, fault=None):
        self.fifo = threading.Lock()
        self.engine = SimpleNamespace(proc=Process(), last=None, generate=self.generate)
        self.trial = self.engine.proc
        self.fault = fault
        self.calls = []

    def loaded(self):
        return self.engine.proc.poll() is None

    def generate(self, tokens, limit, params, cancelled):
        self.calls.append((tokens, limit, params, cancelled.is_set()))
        if self.fault == "exit":
            self.trial.code = 3
        if self.fault != "incomplete":
            self.engine.last = dict(finish="length", prompt_tokens=1, generated=1,
                                    reused=int(self.fault == "cached"))
        yield 7

    def unload(self):
        if self.fault != "lingering":
            self.trial.code = 0
        return "unloaded"

    def load(self):
        if self.fault == "reuse":
            self.trial.code = None
        else:
            self.engine.proc = Process()
        if self.fault == "reload":
            self.engine.proc.code = 1


class SourceTests(unittest.TestCase):
    def test_strata_runtime_omits_independent_console_updates(self):
        for module in ("updater", "engine_update", "engine_library"):
            entry = "terminal/strata_control/" + module
            for name in (entry + ".py", entry + ".pyc", entry + ".PY"):
                self.assertIsNone(stage.terminal("source-v1/" + name))
        for name in ("strata_control/qwen4_fit.py", "strata_control/runtime.py",
                     "serve/server.py", "serve/structured.py"):
            self.assertEqual(stage.terminal("source-v1/terminal/" + name), "terminal/" + name)
        self.assertEqual(stage.terminal("source-v1/LICENSE"), "terminal/LICENSE")

    def test_linux_runtime_notices_cover_each_shared_cuda_set_and_are_pinned(self):
        with tempfile.TemporaryDirectory() as td:
            native = Path(td).resolve()
            stage.include_linux_runtime_notices(native, "macos-arm64")
            self.assertEqual(list(native.iterdir()), [])
            stage.include_linux_runtime_notices(native, "linux-x64")
            for base in (native, native / "cuda12"):
                copied = base / "native/notices"
                self.assertIn(b"libstdc++", (copied / "GCC-runtime.txt").read_bytes())
                for name, digest in stage.GCC_NOTICES.items():
                    self.assertEqual(sha256((copied / name).read_bytes()).hexdigest(), digest)
            (native / "notices").mkdir()
            (native / "notices/GPL-3.0.txt").write_bytes(b"truncated")
            with patch.object(stage, "HERE", native), self.assertRaises(ValueError):
                stage.include_linux_runtime_notices(native / "altered", "linux-arm64")
            self.assertFalse((native / "altered").exists())

    def test_adapter_rejects_stale_reads_and_native_restarts(self):
        class Upstream:
            def parse_request(self): return True
            def send_error(self, code): self.code = code
            def send_response(self, code): self.code = code
            def send_header(self, *_): pass
            def end_headers(self): pass

        for kind in ("basalt", "strata"):
            with self.subTest(kind=kind), subprocess.Popen(
                [sys.executable, "-IB", "-c", "import sys;sys.stdin.buffer.read()"],
                stdin=subprocess.PIPE,
            ) as child:
                # A stale loaded() must not grant a fresh receipt.
                native = NativeLifetime()
                engine = SimpleNamespace(proc=child, max_context=32768)
                service = SimpleNamespace(model="local", loading=False, loaded=lambda: True,
                                          engine=engine, reported_ctx=lambda: 32768)
                target = SimpleNamespace(services=[service], shown=lambda: service) if kind == "basalt" else service
                module = SimpleNamespace(make_handler=lambda _: Upstream)
                serve_local.private_api(module, "local", 32768, kind, native=native)
                h = module.make_handler(target)()
                def request(method, path):
                    h.command, h.path, h.headers = method, path, {}
                    h.wfile, h.code = io.BytesIO(), None
                    if h.parse_request() and method == "GET":
                        h.do_GET()
                    return h.code
                self.assertEqual(request("POST", "/tokenize"), 503)
                self.assertEqual(request("GET", "/ready"), 200)
                self.assertIsNone(request("POST", "/tokenize"))
                signal = threading.Event()
                with patch("session_state._thread.interrupt_main", side_effect=signal.set), \
                        self.assertRaisesRegex(RuntimeError, "Native service exited"), native.monitor():
                    child.terminate()
                    child.wait(timeout=5)
                    self.assertTrue(signal.wait(3), "failure detection required an HTTP poll")
                    engine.proc = Process()  # stale automatic restart by upstream
                    for path in ("/health", "/ready", "/props"):
                        self.assertEqual(request("GET", path), 500)
                    for path in ("/v1/chat/completions", "/tokenize"):
                        self.assertEqual(request("POST", path), 503)
                    with self.assertRaisesRegex(RuntimeError, "unavailable"):
                        h._openai({})

    def test_only_a_live_serialized_reset_can_change_native_processes(self):
        for fault in (None, "busy", "expired", "exit", "reload", "reuse", "lingering", "ended"):
            with self.subTest(fault=fault):
                native = NativeLifetime()
                service = Service(fault)
                boundary = SessionBoundary(native=native)
                def load():
                    self.assertTrue(boundary.reloading())
                    self.assertFalse(native.accepts(service))
                    self.assertFalse(native.failed)
                    Service.load(service)
                service.engine.restart = load
                service.load = lambda: service.engine.restart()
                self.assertTrue(native.accepts(service, ready=True))
                if not fault:
                    boundary._reset(service)
                    self.assertFalse(boundary.reloading())
                    self.assertTrue(native.accepts(service))
                    self.assertFalse(native.failed)
                    with self.assertRaisesRegex(RuntimeError, "Unapproved"):
                        service.engine.restart()
                elif fault == "busy":
                    service.unload = lambda: "busy"
                    with self.assertRaisesRegex(RuntimeError, "still in use"):
                        boundary._reset(service)
                    self.assertTrue(native.accepts(service))
                    self.assertFalse(native.failed)
                    continue
                elif fault == "expired":
                    with self.assertRaises(RuntimeError), native.replacing(service, time.monotonic() - 1):
                        service.unload()
                        service.engine.restart()
                else:
                    if fault == "exit":
                        service.trial.code = 5
                    elif fault == "ended":
                        service.engine.ended = True
                    with self.assertRaises(RuntimeError):
                        boundary._reset(service)
                self.assertTrue(native.failed)
                self.assertFalse(native.accepts(service, ready=True))

    def test_disposable_trial_state_never_authorizes_another_service(self):
        for fault in (None, "exit", "cached", "incomplete", "lingering", "reuse", "reload"):
            with self.subTest(fault=fault):
                service = Service(fault)
                native = NativeLifetime()
                probe = StartupCheck(native)
                self.assertFalse(probe.poll(service))
                end = time.monotonic() + 5
                while probe.state == "checking" and time.monotonic() < end:
                    time.sleep(.01)
                self.assertEqual(probe.state, "failed" if fault else "passed")
                self.assertEqual(probe.poll(service), not fault)
                self.assertEqual(native.accepts(service), not fault)
                self.assertFalse(probe.poll(Service()))
                self.assertEqual(service.calls, [([42], 1, {"temperature": 0.0}, False)])

    def test_planner_scope_only_narrows_preflight(self):
        opts = SimpleNamespace(cc=0, unified=True, vram_total=1 << 35, model="qwen4-35b-a3b",
                               quant="", ctx=32768, preflight=True)
        with patch.object(sys, "platform", "darwin"):
            keys = lambda: [s["key"] for s in serve_local.candidates(opts)]
            original = keys()
            self.assertGreater(len(original), 1)
            self.assertIsNone(serve_local.preflight_keys(None))
            opts.plan_keys = serve_local.preflight_keys(json.dumps([original[-1], "missing"]))
            self.assertEqual(keys(), original[-1:])
            opts.plan_keys = serve_local.preflight_keys("[]")
            self.assertEqual(keys(), [])
            opts.preflight = False
            self.assertEqual(keys(), original)
        for raw in ["{}", '[""]', '["k","k"]', "[null]", "bad"]:
            with self.assertRaises(ValueError):
                serve_local.preflight_keys(raw)

    def test_bootstrap_is_an_exact_source_manifest(self):
        inputs = stage.bootstrap_files()
        self.assertEqual(len(inputs), len(set(inputs)))
        self.assertIn("session_state.py", inputs)
        self.assertIn("serve_local.py", inputs)
        for name in ("a/b.py", "unknown.py", "serve_local.py"):
            with self.assertRaises(ValueError):
                stage.bootstrap_files((name,))

    def test_checked_object_is_exactly_one_stream(self):
        raw = b"x" * ((2 << 20) + 3)
        def check(obj, suffix="native/synthetic"):
            path.write_bytes(obj)
            member = dict(path=suffix, bytes=len(raw), executable=False, sha256=sha256(raw).hexdigest())
            packs.verify_archive(path, dict(bytes=len(obj), sha256=sha256(obj).hexdigest(), files=[member]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "object"
            stream = gzip.compress(raw)
            check(stream)
            for invalid in (stream[:-1], stream + b"\0", stream + gzip.compress(b""),
                            gzip.compress(raw + b"\0"), stream + b"extra"):
                with self.assertRaises(ValueError):
                    check(invalid)
            for invalid_path in ("../file", "native/file.zip", "native/a\\b", "native/a:payload"):
                with self.assertRaises(ValueError):
                    check(stream, invalid_path)


if __name__ == "__main__":
    unittest.main()
