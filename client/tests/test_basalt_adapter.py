"""Offline adapter tests. No model files, GPU or network required."""
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import struct
import sys
import tempfile
import time
from threading import Barrier, Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local-engine"))
import basalt_adapter as adapter
import basalt_runtime as runtime
import basalt_sparse as sparse
import component_packs as packs
import live_resources
import serve_local
import stage
import strata_runtime


def report(family):
    arch, model, kv = adapter.MODELS[family]
    card = dict(device=0, visible=0, role="main", used=90, free=100, reserve=8,
                kv=dict(bytes=3, full=45))
    memory = dict(context=131072, kv=kv, verdict="ram", cards=[card],
                  host=dict(total=20, available=120, ple_mode="direct"),
                  largest_context={kv: dict(starts=262144, fits=0)})
    return dict(arch=arch, model=model, error="", warning="", max_context=131072, memory=memory)


class AdapterTests(unittest.TestCase):
    def test_app_capability_opt_in_consumed_before_environment_scrub(self):
        review = "a" * 64 + ":1:" + "b" * 64
        args = ["key", "model", "quant", ".", "8000", "32768", "1", "1", "0", "86",
                "1", "1", "0", "0", "0"]

        def inspect(opts, work, extension):
            self.assertNotIn("IDLETOKEN_APP_CAPS", os.environ)
            self.assertNotIn("IDLETOKEN_LOCAL_REVIEW", os.environ)
            return opts.app_caps

        with patch.object(serve_local, "ROOT", Path.cwd()), patch.object(serve_local, "run", inspect):
            for flag, reviewed, expected in ((None, True, False), ("true", True, False),
                                             ("1", False, False), ("1", True, True)):
                with self.subTest(flag=flag, reviewed=reviewed), patch.dict(os.environ):
                    for key in ("IDLETOKEN_LOCAL_REVIEW", "IDLETOKEN_APP_CAPS", "IDLETOKEN_COMPONENT_ROOT"):
                        os.environ.pop(key, None)
                    if flag is not None:
                        os.environ["IDLETOKEN_APP_CAPS"] = flag
                    if reviewed:
                        os.environ["IDLETOKEN_LOCAL_REVIEW"] = review
                    self.assertIs(serve_local.main(args), expected)

    def test_managed_app_receipt_has_independent_live_capabilities(self):
        class Upstream:
            def parse_request(self): return True
            def send_response(self, code): self.code = code
            def send_header(self, *_): pass
            def end_headers(self): pass

        class BrokenTools:
            @property
            def parser(self):
                raise RuntimeError("unavailable")

        def grammar(tools, choice, raw, fmt):
            self.assertEqual((tools, choice, raw), (None, None, None))
            self.assertIs(fmt["json_schema"]["strict"], True)
            return {"kind": "json_schema", "schema": fmt["json_schema"]["schema"]}

        digest = "7" * 64
        svc = SimpleNamespace(model="test", loading=False, loaded=lambda: True, grammar_engine=True,
                              dialect=SimpleNamespace(forced_opening=str, parser=str), grammar_for=grammar,
                              vision=SimpleNamespace(mode="dynamic"),
                              engine=SimpleNamespace(max_context=32768, proc=SimpleNamespace(poll=lambda: None)))
        target = SimpleNamespace(services=[svc], shown=lambda: svc)
        raw = SimpleNamespace(check_format=lambda fmt: True)

        def get(review=digest, opted=True, path="/ready"):
            module = SimpleNamespace(make_handler=lambda _: Upstream)
            serve_local.private_api(module, "test", 32768, "basalt", vision=True,
                                    review=review, app_caps=opted)
            handler = module.make_handler(target)()
            handler.command, handler.path, handler.headers = "GET", path, {}
            handler.wfile = io.BytesIO()
            self.assertTrue(handler.parse_request())
            handler.do_GET()
            self.assertEqual(handler.code, 200)
            return handler.wfile.getvalue()

        prefix = ('{"status":"ok","pid":%d,"vision":true' % os.getpid()).encode()
        suffix = (',"reviewSha256":"%s"}' % digest).encode()
        with patch.dict(sys.modules, {"serve": SimpleNamespace(handler_raw=raw)}):
            with patch.object(serve_local, "_strict_schema") as check:
                self.assertEqual(get(opted=False), prefix + suffix)
                self.assertEqual(get(review=None), prefix + b"}")
                self.assertEqual(get(path="/health"), b'{"status":"ok"}')
                get(path="/props")
                check.assert_not_called()
            self.assertEqual(get(), prefix + b',"tools":true,"structured":true' + suffix)
            with patch.object(svc, "grammar_engine", False), patch.object(svc, "grammar_for") as disabled:
                self.assertEqual(get(), prefix + b',"tools":true,"structured":false' + suffix)
                disabled.assert_not_called()
            with patch.object(raw, "check_format", lambda fmt: fmt["json_schema"]["schema"]["type"] == "object"):
                self.assertFalse(json.loads(get())["structured"])
            with patch.object(svc, "grammar_for", return_value={"kind": "json_object"}):
                self.assertFalse(json.loads(get())["structured"])
            with patch.object(raw, "check_format", side_effect=ValueError("unsupported")):
                self.assertEqual(get(), prefix + b',"tools":true,"structured":false' + suffix)
            svc.dialect = BrokenTools()
            self.assertEqual(get(), prefix + b',"tools":false,"structured":true' + suffix)
            self.assertFalse(json.loads(get(path="/props"))["chat_template_caps"]["supports_tool_calls"])

    def test_private_props_for_application_alias(self):
        class Upstream:
            def parse_request(self): return True
            def send_error(self, code): self.code = code
            def send_response(self, code): self.code = code
            def send_header(self, key, value): self.sent[key] = value
            def end_headers(self): pass

        for engine in ("basalt", "strata"):
            dialect = SimpleNamespace(forced_opening=str, parser=str)
            svc = SimpleNamespace(model="test", loading=False, loaded=lambda: True, dialect=dialect,
                                  engine=SimpleNamespace(max_context=32768, proc=SimpleNamespace(poll=lambda: None)))
            target = (SimpleNamespace(services=[svc], shown=lambda: svc) if engine == "basalt"
                      else svc)
            svc.reported_ctx = lambda: svc.engine.max_context
            module = SimpleNamespace(make_handler=lambda target: Upstream, tool_choice_of=str, openai_chunks=str)
            samples = []
            def sample(instance):
                samples.append(instance)
                return {"ramBytes": 127}
            serve_local.private_api(module, "test", 32768, engine, resource_sample=sample)
            handler = module.make_handler(target)()

            def get(path, headers=None):
                handler.command, handler.path, handler.headers = "GET", path, headers or {}
                handler.wfile, handler.sent = io.BytesIO(), {}
                if not handler.parse_request():
                    return handler.code, None
                handler.do_GET()
                body = handler.wfile.getvalue()
                self.assertEqual(int(handler.sent["Content-Length"]), len(body))
                return handler.code, json.loads(body)

            with self.subTest(engine=engine):
                self.assertEqual(get("/props"), (200, {
                    "default_generation_settings": {"n_ctx": 32768},
                    "chat_template_caps": {"supports_tools": True, "supports_tool_calls": True},
                    "modalities": {"vision": False},
                }))
                self.assertEqual(get("/props", {"Origin": "https://example.org"})[0], 403)
                self.assertEqual(get("/models")[0], 403)
                self.assertNotIn("vision", get("/ready")[1])
                headers = {"X-IdleToken-Resources": "1"}
                self.assertNotIn("resources", get("/ready", headers)[1])
                self.assertEqual(get("/props", dict(headers, Origin="https://example.org"))[0], 403)
                self.assertEqual(samples, [])
                self.assertEqual(get("/props", headers)[1]["resources"], {"ramBytes": 127})
                self.assertEqual(samples, [svc.engine])
                dialect.parser = module.openai_chunks = None
                self.assertFalse(get("/props")[1]["chat_template_caps"]["supports_tool_calls"])
                svc.engine.max_context = 8192
                self.assertEqual(get("/props"), (503, {"status": "loading"}))
                self.assertEqual(get("/props", headers), (503, {"status": "loading"}))
                self.assertEqual(samples, [svc.engine])
                self.assertEqual(get("/ready")[0], 503)
                svc.engine.max_context, svc.model = 32768, "another-model"
                self.assertEqual(get("/props")[0], 503)
                if engine == "basalt":
                    svc.model = "test"
                    module.make_handler = lambda target: Upstream
                    serve_local.private_api(module, "test", 32768, engine, vision=True)
                    handler = module.make_handler(target)()
                    self.assertEqual(get("/ready")[0], 503)
                    svc.vision = SimpleNamespace(mode="dynamic")
                    self.assertTrue(get("/ready")[1]["vision"])
                    self.assertTrue(get("/props")[1]["modalities"]["vision"])

    def test_live_resources_only_count_confirmed_allocations(self):
        self.assertEqual(live_resources._disk({}, 23, False), {"ssdBytes": 23, "ssdPartial": True})
        self.assertIsNone(live_resources._disk({"spill_bytes": -1}, None, False)["ssdBytes"])
        self.assertEqual(live_resources._disk({"spill_bytes": 10}, 23, False),
                         {"ssdBytes": 33, "ssdPartial": False})
        info = {"engine_kind": "ds4", "cpu_experts": 3, "ram_experts": 3}
        self.assertFalse(live_resources._disk(info, 23, False)["ssdPartial"])
        self.assertTrue(live_resources._disk(dict(info, ram_experts=1), 23, False)["ssdPartial"])
        process = SimpleNamespace(ppid=os.getpid, memory_info=lambda: SimpleNamespace(rss=89))
        system = SimpleNamespace(Process=lambda _: process, virtual_memory=lambda: SimpleNamespace(available=11))
        child = SimpleNamespace(pid=123, poll=lambda: None)
        engine = SimpleNamespace(proc=child, info=info)
        with patch.dict(sys.modules, {"psutil": system}), patch.object(live_resources, "_nvidia", return_value=(5, 95)) as gpu:
            sample = live_resources.sampler(False, 23)
            first = sample(engine)
            self.assertEqual((first["ramBytes"], first["ramAvailable"]), (89, 11))
            self.assertEqual((first["gpuBytes"], first["gpuAvailable"]), (95, 5))
            self.assertEqual(first, sample(engine))
            unified = live_resources.sampler(True)(engine)
            self.assertTrue(unified["unified"])
            self.assertIsNone(unified["gpuBytes"])
            gpu.assert_called_once_with(123)
            child.poll = lambda: 0
            self.assertIsNone(sample(engine))
            engine.proc = SimpleNamespace(pid=124, poll=lambda: None)
            process.ppid = lambda: -1
            self.assertIsNone(sample(engine))

    def test_only_inline_images(self):
        def check(kind, url):
            serve_local.check_image_parts({"messages": [{"content": [
                {"type": kind, "image_url": {"url": url}}]}]})
        check("image_url", "data:image/png;base64,AAAA")
        for url in ("file:///tmp/secret", "https://example.org/photo.jpg", "data:video/mp4;base64,AAAA"):
            with self.assertRaises(ValueError):
                check("image_url", url)
        with self.assertRaises(ValueError):
            check("video_url", "data:image/png;base64,AAAA")

    def test_profile_defaults_preserve_explicit_request(self):
        request = b'{"model":"test","temperature":0,"messages":[]}'
        result = serve_local.apply_sampling(request, {"temperature": 0.7, "topP": 0.9})
        self.assertEqual(json.loads(result), dict(model="test", temperature=0, top_p=0.9, messages=[]))
        self.assertEqual(serve_local.apply_sampling(request, {}), request)
        self.assertEqual(serve_local.apply_sampling(b"{", {"temperature": 1}), b"{")

    def setUp(self):
        target = patch.object(runtime, "TARGET", "linux-x64")
        target.start()
        self.addCleanup(target.stop)
        self.opts = SimpleNamespace(ctx=131072, unified=0, vram=100, ram=120, cc=120,
                                    capped=False, max_vram_mb=0, max_ram_mb=0,
                                    model="test", quant="test", preflight=False)

    def test_decode_tracks_capacity_not_machine_or_context_names(self):
        profiles = {p["key"]: p for p in runtime.CATALOG["profiles"]}
        q, m = profiles["qwen-stq300"], profiles["muse-iq3xxs"]
        flash = profiles["flash-basalt-ud-iq2-xs"]
        opts = self.opts
        partial = dict(status="estimated", verdict="ram", fullExpertCount=4000,
                       totalExpertCount=24576, ramBytes=90)
        for target, cc, vram, ctx in (("windows-x64", 120, 16, 32768), ("linux-x64", 86, 12, 8192),
                                      ("windows-x64", 89, 24, 65536), ("linux-x64", 120, 32, 131072)):
            runtime.TARGET = target
            opts.cc, opts.vram_total, opts.ctx = cc, vram << 30, ctx
            for key in ("qwen-stq400", "qwen-stq300", "qwen-stq275", "qwen-stq250", "qwen-stq200"):
                self.assertIn("mtp", adapter.decode_options(opts, profiles[key]))
            self.assertFalse(adapter.decode_options(opts, profiles["qwen-nv"]))
            self.assertIn("mtp", adapter.decode_options(opts, profiles["qwen-nv"], partial))
            mixed = adapter.decode_options(opts, flash, partial)
            self.assertIn("--adapt-swaps", mixed)
            self.assertEqual(mixed[mixed.index("--short-read") + 1], "32")
            for change in (dict(fullExpertCount=10), dict(fullExpertCount=22000), dict(ramBytes=121),
                           dict(verdict="fits"), dict(status="unknown")):
                self.assertFalse(adapter.decode_options(opts, flash, dict(partial, **change)))
            for cpu in ("selector", "ffn+selector", None):
                args = ["--draft", "local", "--ctx", str(ctx)]
                strata_runtime.tune_decode(args, m, opts, dict(dflash=True, cpuWork=cpu))
                self.assertEqual("--draft-k" in args, bool(cpu))
            fit = dict(dflash=True, cpuWork="selector", placement="resident", reason="MUSE_COARSE_FIT",
                       effectiveContext=ctx, gpuBytes=opts.vram, ramBytes=opts.ram, ssdBytes=0)
            self.assertEqual(strata_runtime.decode_options(m, opts, fit), ("--draft-k", "15"))
            for change in (dict(cpuWork="ffn+selector"), dict(placement="hybrid_cpu_ffn"),
                           dict(effectiveContext=ctx // 2), dict(gpuBytes=opts.vram + 1),
                           dict(ramBytes=None), dict(ssdBytes=1)):
                self.assertEqual(strata_runtime.decode_options(m, opts, {**fit, **change}), ("--draft-k", "7"))
            with patch.object(opts, "cc", 70):
                self.assertNotIn("15", strata_runtime.decode_options(m, opts, fit))
            self.assertFalse(strata_runtime.decode_options(m, opts, dict(dflash=False, cpuWork="selector")))
        with patch.object(opts, "capped", True):
            self.assertFalse(adapter.decode_options(opts, q))
        self.assertFalse(adapter.decode_options(opts, dict(q, parameters={"temperature": 0.5})))
        with patch.dict(runtime.CATALOG["assets"][q["files"][0]], sha256="0" * 64):
            self.assertFalse(adapter.decode_options(opts, q))
        with patch.object(runtime, "RUNTIME", {"lockText": "{}"}):
            self.assertFalse(adapter.decode_options(opts, q))
            self.assertFalse(strata_runtime.decode_options(m, opts, dict(dflash=True, cpuWork="selector")))
        opts.cc = 70
        self.assertFalse(adapter.decode_options(opts, profiles["qwen-volta-nv"]))

    def test_flash_neural_chain_depends_on_pool_and_full_window_residency(self):
        opts = self.opts
        profile = next(p for p in runtime.CATALOG["profiles"] if p["key"] == "flash-basalt-ud-iq2-xs")
        full = dict(status="estimated", verdict="fits", fullExpertCount=8192, totalExpertCount=8192,
                    ramBytes=20, gpuBytes=90, pleMode="direct")
        for target, unified, cc, spec, chain in (("linux-x64", False, 120, "8", "3"),
                                                 ("linux-arm64", True, 121, "16", "4")):
            runtime.TARGET, opts.unified, opts.cc = target, unified, cc
            flags = adapter.decode_options(opts, profile, full)
            self.assertEqual(flags[flags.index("--spec") + 1], spec)
            self.assertEqual(flags[flags.index("--mtp-max-t") + 1], chain)
            self.assertEqual(flags[flags.index("--short-read") + 1], "128" if unified else "0")
            self.assertTrue(adapter._draft_fits(opts, full, full, "direct", "flash"))
            for change in (dict(fullExpertCount=8191), dict(verdict="ram"), dict(pleMode="ram"),
                           dict(expertDiskBytes=1), dict(gpuBytes=101), dict(status="unknown")):
                self.assertFalse(adapter._draft_fits(opts, full, dict(full, **change), "direct", "flash"))
            mixed = dict(full, verdict="ram", fullExpertCount=2048)
            self.assertEqual(bool(adapter.decode_options(opts, profile, mixed)), not unified)
            self.assertFalse(adapter.decode_options(opts, profile, dict(full, fullExpertCount=None)))

    def test_muse_rechecks_full_window_when_the_default_margin_is_tight(self):
        opts = self.opts
        profile = next(p for p in runtime.CATALOG["profiles"] if p["key"] == "muse-stq")
        opts.ctx, opts.quant, opts.vram = 32768, profile["quant"], 20 << 30
        runtime.TARGET = "windows-x64"

        def layout(reserve, spare):
            data = report("muse")
            data["max_context"] = opts.ctx
            mem = data["memory"]
            mem.update(context=opts.ctx, verdict="fits")
            card = mem["cards"][0]
            card.update(used=12 << 30, reserve=reserve << 20, free=(12 << 30) + ((reserve + spare) << 20),
                        kv=dict(bytes=1 << 20, full=2 << 20))
            return SimpleNamespace(stdout=json.dumps(data))

        with patch.object(runtime, "program", return_value=Path(sys.executable)), \
                patch.object(adapter.subprocess, "run") as run:
            for spare, second, expected in [(2, layout(768, 258), True), (2, layout(768, 0), False),
                                            (2, layout(1024, 2), False), (2, TimeoutError(), False),
                                            (1024, None, False)]:
                run.reset_mock()
                run.side_effect = [layout(1024, spare), second]
                result = adapter.plan(opts, profile, [Path("verified.basalt")], Path.cwd())
                self.assertEqual(result["status"], "estimated")
                self.assertEqual(run.call_count, 2 if second else 1)
                self.assertEqual(result["effectiveContext"], opts.ctx)
                self.assertEqual(opts._basalt_launch[1], ("--spec", "16", "--vram-reserve-mib", "768")
                                 if expected else ())
                self.assertNotIn("tableDiskBytes", result)

    def test_dspark_confidence_only_for_a_fully_planned_unified_expert_set(self):
        opts = self.opts
        opts.unified, opts.cc, runtime.TARGET = True, 121, "linux-arm64"
        profile = next(p for p in runtime.CATALOG["profiles"] if p["key"] == "deepseek-strata-gsq-rco-iq1-s")
        row = dict(status="estimated", dsparkMode="on", expertGpuBytes=80, expertTotalBytes=80,
                   ramBytes=110, expertDiskBytes=0, tableDiskBytes=200)
        args = ["--dspark-gguf", "draft", "--profile-readonly", "--dspark", "on"]
        strata_runtime.tune_decode(args, profile, opts, row)
        self.assertEqual(args.count("--dspark"), 1)
        self.assertEqual(args[args.index("--dspark-conf") + 1], "0.35")
        self.assertIn("--suffix-lookahead", args)
        for change in (dict(expertGpuBytes=79), dict(dsparkMode="auto"), dict(ramBytes=121),
                       dict(expertDiskBytes=1), dict(expertDiskBytes=None), dict(cpuWork="experts"),
                       dict(status="unknown"), dict(expertTotalBytes=None)):
            self.assertFalse(strata_runtime.decode_options(profile, opts, dict(row, **change)))
        opts.unified, opts.cc, runtime.TARGET = False, 120, "linux-x64"
        self.assertEqual(strata_runtime.decode_options(profile, opts, dict(row, expertGpuBytes=70, cpuWork="experts")),
                         ("--dspark", "auto"))

    def test_optional_verifier_cannot_block_the_original_window(self):
        opts = self.opts
        profile = next(p for p in runtime.CATALOG["profiles"] if p["key"] == "qwen-stq300")
        opts.quant = profile["quant"]
        short = report("qwen")
        short["memory"]["verdict"] = "no"
        with patch.object(runtime, "program", return_value=Path(sys.executable)), \
                patch.object(adapter, "dynamic_vision", return_value=True), \
                patch.object(adapter.subprocess, "run") as run:
            run.side_effect = [SimpleNamespace(stdout=json.dumps(r)) for r in (short, report("qwen"))]
            row = adapter.plan(opts, profile, [Path("verified.basalt")], Path.cwd())
            self.assertEqual(row["status"], "estimated")
            self.assertNotIn("decodeOptions", row)
            first, second = (call.args[0] for call in run.call_args_list)
            self.assertIn("--drafter", first)
            self.assertNotIn("--drafter", second)
            self.assertEqual(first[:first.index("--drafter")], second[:-1])
            self.assertIn("--vision", second)
            self.assertEqual(second[second.index("--max-context") + 1], str(opts.ctx))

    def test_resident_qwen_draft_rechecks_experts_and_both_memory_topologies(self):
        profile = next(p for p in runtime.CATALOG["profiles"] if p["key"] == "qwen-nv")
        opts = self.opts
        opts.quant, opts.ram_total, opts.vram_total = profile["quant"], 140, 130
        opts.ram, opts.vram = 115, 100

        def layout(slots=8, used=90, host=20, mode="ram"):
            data = report("qwen")
            m = data["memory"]
            m.update(verdict="fits", experts=dict(total=8, bytes=64))
            m["cards"][0].update(used=used, experts=dict(count=8, full=slots))
            m["host"].update(ple=10, ple_mode=mode, total=host, available=140)
            return SimpleNamespace(stdout=json.dumps(data))

        with patch.object(runtime, "program", return_value=Path(sys.executable)), \
                patch.object(adapter, "dynamic_vision", return_value=True), \
                patch.object(adapter.subprocess, "run") as run:
            for target, cc, unified in [("linux-x64", 120, 0), ("linux-arm64", 121, 1)]:
                runtime.TARGET, opts.cc, opts.unified = target, cc, unified
                for trial, expected in [(layout(used=89), True), (layout(slots=7), False),
                                        (layout(host=26 if unified else 116), False),
                                        (layout(mode="direct"), False), (TimeoutError(), False)]:
                    with self.subTest(target=target, expected=expected, trial=trial):
                        run.reset_mock()
                        run.side_effect = [layout(), trial]
                        row = adapter.plan(opts, profile, [Path("verified.basalt")], Path.cwd())
                        original, proposed = [call.args[0] for call in run.call_args_list]
                        self.assertNotIn("--drafter", original)
                        self.assertEqual(proposed[proposed.index("--drafter") + 1], "mtp")
                        self.assertEqual(original[:-1], proposed[:proposed.index("--drafter")])
                        self.assertIn("--vision", original)
                        self.assertEqual(row["status"], "estimated")
                        self.assertEqual(row["gpuBytes"], 89 if expected else 90)
                        self.assertEqual(row["effectiveContext"], opts.ctx)
                        mode, flags, _ = opts._basalt_launch
                        self.assertEqual(mode, "ram")
                        self.assertEqual(flags, row.get("decodeOptions", ()))
                        self.assertEqual("mtp" in flags, expected)
                run.reset_mock()
                run.side_effect = [layout(slots=7)]
                partial = adapter.plan(opts, profile, [Path("verified.basalt")], Path.cwd())
                self.assertNotIn("decodeOptions", partial)
                self.assertEqual(run.call_count, 1)

    def test_qwen_resident_table_binds_draft_and_placement(self):
        opts = self.opts
        opts.preflight, opts.ram_total, opts.vram_total = True, 140, 130
        profiles = {p["key"]: p for p in runtime.CATALOG["profiles"]}

        def bind(key, host, draft=()):
            row = dict(status="estimated", reason="NATIVE_FITS", effectiveContext=opts.ctx,
                       gpuBytes=90, ramBytes=host, tableDiskBytes=0, ssdBytes=0, hybrid=False)
            serve_local.bind_plan(row, opts, profiles[key], dict(row, decodeOptions=draft))
            return row["configurationSha256"], row["placementSha256"]

        for key in ("qwen-nv", "qwen-q4"):
            first, second = bind(key, 20), bind(key, 21)
            self.assertEqual(first[0], second[0])
            self.assertNotEqual(first[1], second[1])
        self.assertNotEqual(bind("qwen-nv", 20)[0], bind("qwen-nv", 20, ("--drafter", "mtp"))[0])

    def test_windows_imports_cannot_use_another_cuda_installation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "cuda12/native").mkdir(parents=True)
            (base / "cuda12/native/cudart64_13.dll").touch()
            with patch.object(stage.shutil, "which", return_value="dumpbin"), \
                 patch.object(stage.subprocess, "check_output", return_value=b"    CUDART64_13.dll\r\n"):
                with self.assertRaisesRegex(ValueError, "missing cuda13 dependency cudart64_13"):
                    stage.check_windows_dependencies(base, "windows-x64", {"PATH": ""})

    def test_downloads_isolate_cuda_generations_and_share_libraries(self):
        # A small layout fixture catches misrouting without a toolkit or GPU.
        for target in ("linux-x64", "windows-x64", "linux-arm64"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                native, bootstrap, output = base / "input", base / "slim", base / "assets"
                bootstrap.mkdir()
                def write(path):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(path.name.encode())
                for name, exe in packs.programs(target):
                    write(native / exe)
                for build in runtime.BUILDS:
                    if target in build["targets"]:
                        for path in runtime.payload(build, native, target):
                            write(path)
                for major in (12, 13) if target.endswith("x64") else (13,):
                    folder = native / ("cuda12" if major == 12 else ".")
                    write(folder / "qwen/licenses/nvidia-cuda-runtime.txt")
                    for lib in ("cublas", "cublasLt", "cudart"):
                        if target == "windows-x64" and major == 13 and lib == "cudart":
                            continue
                        leaf = f"{lib}64_{major}.dll" if target.startswith("windows") else f"lib{lib}.so.{major}"
                        write(folder / "native" / leaf)
                owner = stage.owner_recipe()
                for name, exe in packs.programs(target):
                    if name in owner.PROGRAMS:
                        (native / name).mkdir(exist_ok=True)
                        proof = owner.receipt(native, target, name, native / exe)
                        self.assertEqual(json.loads(proof.read_bytes())["programSha256"], packs.digest(native / exe))
                packs.publish(native, target, bootstrap, output)
                idx = json.loads((bootstrap / packs.INDEX).read_bytes())
                with patch.object(serve_local, "ROOT", bootstrap), patch.object(runtime, "RUNTIME", None):
                    serve_local.owner_program.cache_clear()
                    try:
                        for name, exe in packs.programs(target):
                            expected = packs.digest(native / exe) if name in owner.PROGRAMS else None
                            self.assertEqual(serve_local.owner_program(target, name), expected)
                    finally:
                        serve_local.owner_program.cache_clear()
                self.assertEqual(len(idx["packs"]), 16 if target.endswith("x64") else 6)
                self.assertEqual(list(bootstrap.iterdir()), [bootstrap / packs.INDEX])
                for name, pack in idx["packs"].items():
                    if name in ("cuda12", "cuda13"):
                        self.assertEqual(sum("blas" in f["path"] for f in pack["files"]), 2)
                        continue
                    legacy = name.startswith(("cuda12_", "sm60_")) or name == "lapilli"
                    self.assertEqual(pack["shared"], "cuda12" if legacy else "cuda13")
                    self.assertEqual(sum(f["executable"] for f in pack["files"]), 1)
                    self.assertFalse(any("blas" in f["path"] for f in pack["files"]))

    def test_cold_planner_never_fetches_code_or_claims_fit(self):
        self.opts.preflight = True
        profile = next(p for p in serve_local.CATALOG["profiles"] if p["key"] == "qwen-nv")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "components.json").write_text("{}")
            index = (serve_local.ROOT / "runtime.lock.json").read_bytes()
            (root / "runtime.lock.json").write_bytes(index)
            with patch.object(serve_local, "ROOT", root), patch.object(adapter, "plan") as planner:
                result = serve_local.check_plan(self.opts, profile, [], root)
                self.assertEqual((result["status"], result["reason"]), ("unknown", "COMPONENT_PENDING"))
                self.assertIsNone(result["effectiveContext"])
                self.assertEqual(result["buildSha256"], json.loads(index)["linux-x64"]["basalt"]["sha256"])
                self.opts.component_root = root / "incomplete"
                self.assertEqual(serve_local.check_plan(self.opts, profile, [], root)["status"], "blocked")
                planner.assert_not_called()

    def test_cuda_candidates_and_release_isolation(self):
        opts = self.opts
        opts.quant = ""
        opts.preflight = True
        opts.plan_deadline = time.monotonic() + 45
        pins = json.loads((serve_local.ROOT / "runtime.lock.json").read_text())
        for target in ("linux-x64", "windows-x64"):
            platform = "win32" if target.startswith("windows") else "linux"
            with patch.object(runtime, "TARGET", target), patch.object(sys, "platform", platform):
                for cc, pin, base in [(86, "basalt_ampere", "sm86"), (89, "basalt_ada", "sm89")]:
                    opts.cc = cc
                    build = runtime.resolve(cc, opts.unified)
                    self.assertEqual(build["root"], base)
                    self.assertEqual(build["component"], pin)
                    self.assertIsNone(runtime.resolve(cc, True))
                    for family, model in serve_local.CATALOG["models"].items():
                        opts.model = model["id"]
                        profiles = list(serve_local.candidates(opts))
                        self.assertEqual({p["engine"] for p in profiles}, {"basalt", "strata"})
                        self.assertNotIn("muse-nvgg", {p["key"] for p in profiles})
                        profile = next(p for p in profiles if p["engine"] == "basalt")
                        row = dict(status="estimated", hybrid=False, reason="NATIVE_FITS",
                                   gpuBytes=90, ramBytes=20, effectiveContext=opts.ctx)
                        serve_local.bind_plan(row, opts, profile, dict(kv=adapter.MODELS[family][2], verdict="fits"))
                        self.assertEqual(row["buildSha256"], pins[target][pin]["sha256"])
                for cc in (75, 80, 87, 90):
                    opts.cc = cc
                    self.assertEqual({p["engine"] for p in serve_local.candidates(opts)}, {"strata"})
        with patch.object(runtime, "TARGET", "linux-arm64"):
            for cc in (86, 89):
                self.assertIsNone(runtime.resolve(cc, False))
            self.assertEqual(runtime.resolve(121, True)["component"], "basalt")

    def test_linux_port_identity_binds_the_selected_executable_without_owner_kv(self):
        target = "linux-x64"
        lock = (serve_local.ROOT / "runtime.lock.json").read_text(encoding="utf-8")
        pins = json.loads(lock)[target]
        profile = next(p for p in serve_local.CATALOG["profiles"] if p["key"] == "qwen-nv")
        with tempfile.TemporaryDirectory() as tmp, patch.object(serve_local, "ROOT", Path(tmp)), \
                patch.object(runtime, "TARGET", target), patch.object(runtime, "RUNTIME", None):
            (Path(tmp) / "runtime.lock.json").write_text(lock)
            path = Path(tmp) / "components.json"
            for cc, name in ((86, "basalt_ampere"), (89, "basalt_ada")):
                opts = SimpleNamespace(cc=cc, unified=False)
                pin = pins[name]
                program = dict(path=f"sm{cc}/native/idletoken-inference", executable=True,
                               sha256=pin["programSha256"])
                marker = dict(path=f"sm{cc}/basalt/linux-build-v1.json", executable=False,
                              sha256="c"*64)
                files = [program]
                index = dict(target=target, packs={name: dict(files=files)})
                path.write_text(json.dumps(index))
                self.assertEqual(serve_local.build_hash(opts, profile), (target, pin["sha256"]))
                program["sha256"] = "f"*64
                path.write_text(json.dumps(index))
                with self.assertRaisesRegex(ValueError, "Missing Linux port"):
                    serve_local.build_hash(opts, profile)
                files.append(marker)
                path.write_text(json.dumps(index))
                self.assertEqual(serve_local.build_hash(opts, profile), (target, "f"*64))
                self.assertIsNone(serve_local.owner_program(target, name))
                # The active signed snapshot takes precedence over local files.
                program["sha256"] = "d"*64
                with patch.object(runtime, "RUNTIME", {"lockText":lock, "indexes":[json.dumps(index)]}):
                    self.assertEqual(serve_local.build_hash(opts, profile), (target, "d"*64))
                    self.assertIsNone(serve_local.owner_program(target, name))
                marker["path"] = "sm70/basalt/linux-build-v1.json"
                path.write_text(json.dumps(index))
                with self.assertRaises(ValueError):
                    serve_local.build_hash(opts, profile)
                program["path"] = "sm70/native/idletoken-inference"
                path.write_text(json.dumps(index))
                with self.assertRaisesRegex(ValueError, "Invalid Linux port"):
                    serve_local.build_hash(opts, profile)

    def test_partial_and_mixed_port_bindings(self):
        opts = self.opts
        opts.cc = 86
        opts.preflight = True
        profiles = {p["key"]: p for p in serve_local.CATALOG["profiles"]}

        def bind(key, answer, **fields):
            row = dict(status="unknown", reason="FLASH_PARTIAL_FIT", effectiveContext=opts.ctx,
                       hybrid=False, gpuBytes=None, ramBytes=None)
            row.update(fields)
            serve_local.bind_plan(row, opts, profiles[key], answer)
            self.assertEqual(row["status"], fields.get("status", "unknown"))
            return row.get("configurationSha256")

        flash = "flash-strata-ud-iq2-xs"
        self.assertIsNone(bind(flash, dict(fitsGpu=False)))
        self.assertIsNone(bind(flash, dict(fitsGpu=True), reason="FLASH_UNMEASURED"))
        self.assertIsNone(bind(flash, dict(fitsGpu=True), effectiveContext=262144))
        self.assertTrue(bind(flash, dict(fitsGpu=True)))
        self.assertNotEqual(bind(flash, dict(fitsGpu=True, kvResident=8192)),
                            bind(flash, dict(fitsGpu=True, kvResident=4096)))
        deepseek = "deepseek-strata-gsq-rco-iq1-m"
        values = dict(status="estimated", reason="DEEPSEEK_FIT", gpuBytes=80, ramBytes=110, hybrid=True)
        a = bind(deepseek, dict(placement="ssd_spill", ssdBytes=60), **values)
        b = bind(deepseek, dict(placement="hybrid_ram_vram", ssdBytes=0), **values)
        self.assertTrue(a and b)
        self.assertNotEqual(a, b)
        for cc in (86, 89):
            opts.cc = cc
            native = dict(values, reason="NATIVE_RAM")
            normal = bind("qwen-stq300", dict(verdict="ram"), **native)
            tuned = bind("qwen-stq300", dict(verdict="ram", decodeOptions=("--spec", "16")), **native)
            self.assertTrue(normal and tuned)
            self.assertNotEqual(normal, tuned)
            muse = dict(placement="resident", dflash=True)
            coarse = dict(values, reason="MUSE_COARSE_FIT", status="unknown", hybrid=False)
            gpu = bind("muse-iq3xxs", muse, **coarse)
            cpu = bind("muse-iq3xxs", dict(muse, cpuWork="selector"), **coarse)
            self.assertTrue(gpu and cpu)
            self.assertNotEqual(gpu, cpu)
        values["ramBytes"] = opts.ram + 1
        self.assertIsNone(bind(deepseek, dict(placement="ssd_spill", ssdBytes=60), **values))

    def test_cuda12_targets_assets_and_components(self):
        opts = self.opts
        opts.quant, opts.vram_total = "", 8_000_000_000
        catalog = serve_local.CATALOG
        pins = json.loads((serve_local.ROOT / "runtime.lock.json").read_text())
        current = catalog["assets"]["qwen_nv"]
        volta = catalog["assets"]["qwen_volta_nv"]
        self.assertEqual(volta["remote"], current["file"])
        self.assertNotEqual(volta["file"], current["file"])
        self.assertEqual(sparse.HEADERS[volta["sha256"]][0], volta["bytes"])
        for target, platform in (("windows-x64", "win32"), ("linux-x64", "linux")):
            with patch.object(runtime, "TARGET", target), patch.object(sys, "platform", platform):
                for cc in (60, 61, 70):
                    opts.cc = cc
                    for family, model in catalog["models"].items():
                        opts.model = model["id"]
                        candidates = list(serve_local.candidates(opts))
                        self.assertTrue(any(p["engine"] == "strata" for p in candidates))
                        ports = [p for p in candidates if p["engine"] == "basalt"]
                        self.assertEqual(bool(ports), cc == 70 and family != "muse")
                        if cc == 70 and family == "qwen":
                            self.assertEqual([p["key"] for p in ports], ["qwen-volta-nv"])
                        for profile in candidates:
                            component = serve_local.component_for(profile, opts)
                            if profile["engine"] == "basalt":
                                self.assertEqual(component, "lapilli")
                                continue
                            kind = "flash" if profile["quant"].startswith("Compact") else family
                            sm60 = cc == 60 and kind in ("muse", "deepseek")
                            self.assertEqual(component, ("sm60_" if sm60 else "cuda12_") + kind)
                            if not sm60:
                                self.assertIn("cuda-cuda12", pins[target][component]["file"])
                            program = strata_runtime.program(Path("root"), profile, opts)
                            base = Path("root/cuda12/sm60" if sm60 else "root/cuda12")
                            leaf = "idletoken-" + kind + (".exe" if platform == "win32" else "")
                            self.assertEqual(program, base / "native" / leaf)
                self.assertIsNone(runtime.for_profile(next(p for p in catalog["profiles"]
                                  if p["key"] == "qwen-nv"), 70, False))
                self.assertFalse(strata_runtime.supported(70, False, 7_999_999_999))
                self.assertFalse(strata_runtime.supported(70, True, 8_000_000_000))
                self.assertFalse(strata_runtime.supported(62, False, 8_000_000_000))
        with patch.object(runtime, "TARGET", "linux-arm64"):
            self.assertFalse(strata_runtime.supported(61, False, 8_000_000_000))
            self.assertIsNone(runtime.resolve(70, False))

    def test_plan_and_start_use_the_same_release(self):
        opts = self.opts
        opts.port = 9876
        paths = [Path.cwd() / "verified.basalt"]
        with tempfile.TemporaryDirectory() as directory, patch.object(sys, "path", sys.path.copy()), \
                patch.object(sys, "argv", []), patch.object(adapter.subprocess, "run") as run:
            root = Path(directory).resolve()
            for cc, directory in [(70, "sm70"), (86, "sm86"), (89, "sm89")]:
                opts.cc = cc
                build = runtime.resolve(cc, False)
                exe = runtime.program(build, root)
                for path in runtime.payload(build, root, "windows-x64" if sys.platform == "win32" else "linux-x64"):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"test")
                module = root / directory / "basalt" / "serve"
                handler = SimpleNamespace(__file__=module / "handler.py")
                server = SimpleNamespace(__file__=module / "server.py", main=lambda: sys.argv.copy())
                with patch.object(adapter, "ROOT", root), patch.object(serve_local, "ROOT", root), \
                        patch.object(runtime, "ROOT", root), \
                        patch.dict(sys.modules, serve=SimpleNamespace(server=server, handler=handler)):
                    for family in adapter.MODELS:
                        if cc == 70 and family == "muse":
                            continue
                        profile = next(p for p in serve_local.CATALOG["profiles"]
                                       if p["engine"] == "basalt" and p["family"] == family
                                       and build["device"] in p["devices"])
                        opts.model = serve_local.CATALOG["models"][family]["id"]
                        opts.quant = profile["quant"]
                        run.return_value.stdout = json.dumps(report(family))
                        row = serve_local.check_plan(opts, profile, paths, root)
                        self.assertEqual(row["status"], "estimated")
                        self.assertEqual(run.call_args.args[0][0], str(exe))
                        opts.cc = 89 if cc == 86 else 86
                        with self.assertRaises(RuntimeError):
                            adapter.start(opts, profile, paths, root, None)
                        opts.cc = cc
                        args = adapter.start(opts, profile, paths, root, lambda *a: None)
                        self.assertEqual(sys.path[0], str(module.parent))
                        self.assertEqual(args[args.index("--engine-bin")+1], str(exe))
                        self.assertEqual(args[args.index("--gpu"):],
                                         adapter.flags(family, opts.ctx, component=build["component"]))
                    exe.unlink()
                    row = serve_local.check_plan(opts, profile, paths, root)
                    self.assertEqual((row["status"], row["reason"]), ("blocked", "LOCAL_RUNTIME_MISSING"))

    def test_full_plan_and_binding(self):
        # Deliberately smaller than native allocations due to client reserves.
        self.opts.vram, self.opts.ram = 80, 15
        work = Path.cwd()
        paths = [work / "verified.basalt"]
        for family in adapter.MODELS:
            profile = dict(key=family, family=family, contexts=[131072], devices=["blackwell"])
            with patch.object(runtime, "program", return_value=Path(sys.executable)), patch.object(adapter.subprocess, "run") as run:
                run.return_value.stdout = json.dumps(report(family))
                answer = adapter.plan(self.opts, profile, paths, work)
                self.assertEqual(answer["status"], "estimated")
                self.assertEqual((answer["gpuBytes"], answer["ramBytes"]), (90, 20))
                self.assertEqual(run.call_args.args[0][4:],
                                 [*adapter.flags(family, 131072, component="basalt"), "--gpu-plan"])
                self.assertNotIn("--ple-io", run.call_args.args[0])
                self.opts.ctx *= 2
                with self.assertRaises(RuntimeError):
                    adapter.start(self.opts, profile, paths, work, None)
                self.opts.ctx //= 2

    def test_gb10_ple_uses_the_same_native_layout_for_preflight_and_start(self):
        # program() captures the host OS at import time. This fixture exercises
        # the Linux GB10 layout even when Python itself runs on Windows.
        program = runtime.program

        def gb10_program(build, root=None, windows=False):
            self.assertFalse(windows)
            return program(build, root, windows=False)

        opts = self.opts
        opts.cc, opts.unified, opts.port = 121, 1, 9876
        opts.vram, opts.ram = 120, 120
        profile = next(p for p in serve_local.CATALOG["profiles"] if p["key"] == "qwen-nv")
        opts.model = serve_local.CATALOG["models"]["qwen"]["id"]
        opts.quant = profile["quant"]
        with tempfile.TemporaryDirectory() as directory, patch.object(runtime, "TARGET", "linux-arm64"), \
                patch.object(runtime, "program", gb10_program), \
                patch.object(sys, "path", sys.path.copy()), patch.object(sys, "argv", []), \
                patch.object(adapter.subprocess, "run") as run:
            root = Path(directory).resolve()
            opts.component_root = root
            build = runtime.resolve(opts.cc, opts.unified)
            for file in runtime.payload(build, root, "linux-arm64"):
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"test")
            executable = root / build["root"] / "native/idletoken-inference"
            self.assertTrue(executable.is_file())
            module = root / build["root"] / "basalt/serve"
            fake = SimpleNamespace(handler=SimpleNamespace(__file__=module / "handler.py"),
                                   server=SimpleNamespace(__file__=module / "server.py", main=lambda: sys.argv[:]))
            paths = [root / "verified.basalt"]
            asset = serve_local.CATALOG["assets"][profile["files"][0]]
            header = bytearray(sparse.HEADER)
            struct.pack_into("<8sIIQ", header, 0, b"BASALTMF", 3, 3, asset["bytes"])
            for i, name in enumerate((b"meta", b"vision/mmproj", b"vision/text_vocab")):
                struct.pack_into("<64sQQ32s", header, 64 + i * 128, name, (i+1) << 21, 32, b"x"*32)
            paths[0].write_bytes(header)
            with self.assertRaises(ValueError):
                adapter.dynamic_vision(profile, build, paths[0])
            pin = patch.dict(sparse.HEADERS, {asset["sha256"]: (asset["bytes"], hashlib.sha256(header).hexdigest())})
            pin.start()
            self.addCleanup(pin.stop)
            ram, direct = report("qwen"), report("qwen")
            ram["memory"]["host"].update(total=30, ple=10, ple_mode="ram")
            direct["memory"]["host"].update(ple=0)
            for budget, expected, modes in [(120, 120, ["ram"]), (119, 110, ["ram", "direct"])]:
                opts.ram = budget
                for preview in (True, False):
                    opts.preflight = preview
                    opts.plan_deadline = time.monotonic() + 30
                    run.reset_mock()
                    run.side_effect = [SimpleNamespace(stdout=json.dumps(plan)) for plan in (ram, direct)]
                    row = serve_local.check_plan(opts, profile, paths, root)
                    self.assertEqual(row["status"], "estimated")
                    self.assertEqual((row["gpuBytes"], row["ramBytes"]), (expected, None))
                    self.assertEqual(row["ssdBytes"], 10 if expected == 110 else 0)
                    self.assertEqual(row["diskOffload"], expected == 110)
                    self.assertEqual([c.args[0][-2] for c in run.call_args_list], modes)
                    self.assertTrue(all(c.args[0][0] == str(executable) for c in run.call_args_list))
                    self.assertTrue(all(c.args[0][4:6] == ["--vision", "--gpu"] for c in run.call_args_list))
                    if preview:
                        self.assertIsNone(opts._basalt_launch)
                    else:
                        with patch.dict(sys.modules, serve=fake):
                            args = adapter.start(opts, profile, paths, root, lambda *a: None)
                        self.assertEqual(args[args.index("--engine-bin")+1], str(executable))
                        self.assertEqual(args[args.index("--gpu"):], run.call_args.args[0][5:-1])
                        self.assertEqual(args[args.index("--vision")+1], "dynamic")
                        self.assertIn("--image-remote-only", args)
                        self.assertEqual(args[args.index("--vision-cache-mib")+1], "0")
                        with self.assertRaises(RuntimeError):
                            adapter.start(opts, profile, paths, root, None)

    def test_gb10_does_not_hide_invalid_plans_behind_a_direct_retry(self):
        self.opts.cc, self.opts.unified = 121, 1
        with patch.object(runtime, "TARGET", "linux-arm64"):
            for field, value in [("ple_mode", "direct"), ("ple", 0)]:
                data = report("qwen")
                data["memory"]["host"].update(ple_mode="ram", ple=10)
                data["memory"]["host"][field] = value
                calls = []
                answer, _ = adapter.placement(self.opts, "qwen", lambda mode: calls.append(mode) or data)
                self.assertEqual(answer["status"], "unknown")
                self.assertEqual(calls, ["ram"])
            data = report("flash")
            data["memory"]["host"].update(ple_mode="ram", ple=10, available=105)
            direct = report("flash")
            answer, mode = adapter.placement(self.opts, "flash", lambda mode: data if mode == "ram" else direct)
            self.assertEqual((answer["ssdBytes"], mode), (10, "direct"))

    def test_discrete_table_uses_the_host_budget_and_the_whole_direct_plan(self):
        self.opts.unified, self.opts.ram_total = 0, 120
        for family in ("qwen", "flash", "deepseek"):
            resident, direct = report(family), report(family)
            resident["memory"]["host"].update(total=30, ple=10, ple_mode="ram")
            direct["memory"]["cards"][0]["used"] = 92
            direct["memory"]["host"]["total"] = 21
            for budget, expected, calls in ((30, (90, 30, 0), ["ram"]),
                                            (29, (92, 21, 10), ["ram", "direct"])):
                self.opts.ram = budget
                seen = []
                def query(mode):
                    seen.append(mode)
                    return resident if mode == "ram" else direct
                row, mode = adapter.placement(self.opts, family, query)
                self.assertEqual((row["gpuBytes"], row["ramBytes"], row["ssdBytes"]), expected)
                self.assertEqual((seen, mode), (calls, calls[-1]))

    def test_flash_pinned_arena_reports_uncovered_experts_once(self):
        self.opts.ram_total, self.opts.ram = 100, 75
        def plan(mode):
            data = report("flash")
            m = data["memory"]
            m["host"].update(ple_mode=mode, ple=10 if mode == "ram" else 0,
                             expert_bytes=70, total=80 if mode == "ram" else 70)
            m["experts"] = dict(total=10, bytes=70)
            m["cards"][0]["experts"] = dict(count=2, full=2, bytes=14)
            return data
        row, mode = adapter.placement(self.opts, "flash", plan, pin_limit=45)
        self.assertEqual((mode, row["ramBytes"], row["tableDiskBytes"], row["expertDiskBytes"],
                          row["ssdBytes"]), ("direct", 70, 10, 11, 21))
        self.assertEqual(adapter.placement(self.opts, "flash", plan)[0]["ssdBytes"], 10)
        self.assertEqual(adapter.placement(self.opts, "flash", plan, pin_limit=64)[0]["expertDiskBytes"], 0)

    def test_deepseek_trades_a_resident_table_only_for_fewer_cold_experts(self):
        self.opts.unified, self.opts.ram_total, self.opts.ram = 0, 120, 50
        def plan(mode, count):
            data = report("deepseek")
            m = data["memory"]
            m["host"].update(ple_mode=mode, ple=10 if mode == "ram" else 0, expert_bytes=10)
            m["experts"] = dict(total=10, bytes=100)
            m["cards"][0]["experts"] = dict(full=count)
            return data
        for direct_slots, expected in ((6, ("direct", 10, 30, 40)), (5, ("ram", 0, 40, 40))):
            row, mode = adapter.placement(self.opts, "deepseek",
                                          lambda m: plan(m, 5 if m == "ram" else direct_slots))
            self.assertEqual((mode, row["tableDiskBytes"], row["expertDiskBytes"], row["ssdBytes"]), expected)

    def test_unified_single_pool(self):
        data = report("qwen")
        self.opts.unified = 1
        # CUDA free 100 covers GPU 90. Physical 120 covers GPU 90 + host 20.
        self.assertEqual(adapter.interpret(self.opts, "qwen", data)["status"], "estimated")
        data["memory"]["host"]["available"] = 109
        self.assertEqual(adapter.interpret(self.opts, "qwen", data)["status"], "unknown")
        data["memory"]["host"]["available"] = 120
        data["memory"]["cards"][0]["free"] = 89
        self.assertEqual(adapter.interpret(self.opts, "qwen", data)["status"], "unknown")

    def test_no_false_positive(self):
        data = report("qwen")
        self.assertEqual(adapter.interpret(self.opts, "flash", data)["status"], "blocked")
        data["memory"]["verdict"] = "no"
        self.assertEqual(adapter.interpret(self.opts, "qwen", data)["status"], "blocked")
        data["memory"] = None
        self.assertEqual(adapter.interpret(self.opts, "qwen", data)["status"], "unknown")
        self.opts.max_ram_mb = 1
        self.assertEqual(adapter.plan(self.opts, {}, [], None)["status"], "blocked")

    def test_sparse_sections(self):
        head = bytearray(sparse.HEADER)
        total = 1 << 24
        struct.pack_into("<8sIIQ", head, 0, b"BASALTMF", 3, 3, total)
        for i, name in enumerate((b"meta", b"stq.layout", b"gguf")):
            struct.pack_into("<64sQQ32s", head, 64 + i * 128, name, (i+1) << 21, 32, b"x"*32)
        self.assertEqual(len(sparse.sections(head, total)), 2)
        for bad in (0, 1 << 21, total-1):
            struct.pack_into("<Q", head, 256, bad)
            with self.assertRaises(ValueError):
                sparse.sections(head, total)

    def test_win32_extends_sparse_file_without_zero_filling(self):
        import ctypes
        from unittest.mock import Mock
        f = Mock()
        f.fileno.return_value = 9
        f.seek.side_effect = lambda position: position
        size = 13 * 1024 * sparse.MIB
        win = SimpleNamespace(name="nt", fstat=lambda _: SimpleNamespace(st_size=size))
        kernel = Mock()
        with patch.object(sparse, "os", win), \
                patch.dict(sys.modules, msvcrt=SimpleNamespace(get_osfhandle=lambda _: 9)), \
                patch.object(ctypes, "windll", SimpleNamespace(kernel32=kernel), create=True):
            sparse.sparse(f, size)
            kernel.DeviceIoControl.assert_called_once()
            kernel.SetEndOfFile.assert_called_once()
            self.assertEqual([c.args[0] for c in f.seek.call_args_list], [size, 0])
            kernel.DeviceIoControl.return_value = 0
            with self.assertRaises(ValueError):
                sparse.sparse(f, size)
            kernel.SetEndOfFile.assert_called_once()
            f.truncate.assert_not_called()
            f.write.assert_not_called()

    def test_preflight_tries_hf_then_mirror_then_pinned_modelscope(self):
        from urllib.parse import parse_qs, urlsplit

        def reply(status, *, location=None):
            response = io.BytesIO(b"abcd")
            response.code, response.headers = status, Message()
            if location:
                response.headers["Location"] = location
            else:
                response.headers["Content-Range"] = "bytes 8-11/100"
            return response

        a = dict(repo="org/repo", file="local.basalt", remote="dir/model.basalt",
                 bytes=100, revision="a"*40)
        with patch.dict(sparse.CATALOG, {"modelScopeRevisions": {"org/repo@" + "a"*40: "b"*40}}), \
                patch.object(sparse, "build_opener") as opener:
            request = opener.return_value.open
            hosts = lambda: [call.args[0].host for call in request.call_args_list]
            request.side_effect = [reply(206)]
            self.assertEqual(sparse.fetch(a, 8, 4, float("inf")), b"abcd")
            self.assertEqual(hosts(), ["huggingface.co"])
            request.reset_mock()
            request.side_effect = [OSError(), reply(206)]
            self.assertEqual(sparse.fetch(a, 8, 4, float("inf")), b"abcd")
            self.assertEqual(hosts(), ["huggingface.co", "hf-mirror.com"])
            for call in request.call_args_list:
                self.assertEqual(urlsplit(call.args[0].full_url).path,
                                 "/org/repo/resolve/" + "a"*40 + "/dir/model.basalt")
            request.reset_mock()
            request.side_effect = [OSError(), reply(200),
                                   reply(302, location="https://cdn-lfs-cn-1.modelscope.cn/file"),
                                   reply(206)]
            self.assertEqual(sparse.fetch(a, 8, 4, float("inf")), b"abcd")
            calls = [args[0][0] for args in request.call_args_list]
            self.assertEqual(hosts(), ["huggingface.co", "hf-mirror.com",
                                       "modelscope.cn", "cdn-lfs-cn-1.modelscope.cn"])
            self.assertEqual(parse_qs(urlsplit(calls[2].full_url).query),
                             {"Revision": ["b"*40], "FilePath": ["dir/model.basalt"]})
            self.assertTrue(all(r.get_header("Range") == "bytes=8-11" for r in calls))
            request.reset_mock()
            request.side_effect = [reply(302, location="https://hf-mirror.com/unpinned"),
                                   reply(302, location="https://hf-mirror.com.invalid/file"),
                                   reply(302, location="https://modelscope.cn.invalid/file")]
            with self.assertRaises(ValueError):
                sparse.fetch(a, 8, 4, float("inf"))
            self.assertEqual(hosts(), ["huggingface.co", "hf-mirror.com", "modelscope.cn"])
            request.reset_mock()
            request.side_effect = [OSError(), OSError()]
            with self.assertRaises(OSError):
                sparse.fetch(dict(a, revision="c"*40), 8, 4, float("inf"))
            self.assertEqual(hosts(), ["huggingface.co", "hf-mirror.com"])

    def test_range_rejected_before_body(self):
        asset = dict(repo="a/b", file="a", revision="c"*40, bytes=100)
        for status, span in [(200, "0-3/100"), (206, "1-4/100"), (206, "0-3/200")]:
            r = io.BytesIO(b"abcd")
            r.code, r.headers = status, Message()
            r.headers["Content-Range"] = "bytes " + span
            with patch.object(sparse, "build_opener") as opener, patch.object(r, "read1") as read:
                opener.return_value.open.return_value = r
                with self.assertRaises(ValueError):
                    sparse.fetch_range("https://huggingface.co/a", asset, 0, 4, float("inf"), False)
                read.assert_not_called()

    def test_dspark_needs_authenticated_index(self):
        head = bytearray(sparse.HEADER)
        size, prefix, digest = next(iter(sparse.DSPARK_INDEXES.values()))
        total = size + (4 << 20)
        struct.pack_into("<8sIIQ", head, 0, b"BASALTMF", 3, 1, total)
        struct.pack_into("<64sQQ32s", head, 64, b"meta", sparse.HEADER, 32, b"m"*32)
        with self.assertRaises(sparse.MissingDraftIndex):
            sparse.sections(head, total, require_dspark=True)
        struct.pack_into("<I", head, 12, 2)
        sha = bytes.fromhex(next(iter(sparse.DSPARK_INDEXES)))
        for length, signature in [(size, b"x"*32), (size-1, sha), (size, sha)]:
            struct.pack_into("<64sQQ32s", head, 192, b"dspark/gguf", 2 << 20, length, signature)
            if length != size or signature != sha:
                with self.assertRaises(sparse.MissingDraftIndex):
                    sparse.sections(head, total, require_dspark=True)
        spans = sparse.sections(head, total, require_dspark=True)
        self.assertEqual(spans[1], (2 << 20, prefix, digest))
        self.assertLess(sum(span[1] for span in spans), 64 << 20)

    def test_dspark_preflight_never_sends_unverified_holes(self):
        self.opts.preflight = True
        self.opts.plan_deadline = time.monotonic() + 30
        self.opts.cache = Path.cwd()
        profile = dict(family="deepseek", contexts=[131072], devices=["blackwell"], files=["deepseek_ud_iq1_m"])
        with patch.object(runtime, "program", return_value=Path(sys.executable)), patch.object(adapter, "materialize") as build, \
                patch.object(adapter.subprocess, "run") as run:
            build.side_effect = sparse.MissingDraftIndex()
            row = adapter.plan(self.opts, profile, [], Path.cwd())
            self.assertEqual((row["status"], row["reason"]), ("unknown", "NATIVE_PARTIAL_FIT_DSPARK"))
            self.assertTrue(build.call_args.kwargs["require_dspark"])
            run.assert_not_called()
            build.side_effect = None
            build.return_value = Path("plan.basalt")
            run.return_value.stdout = json.dumps(report("deepseek"))
            row = adapter.plan(self.opts, profile, [], Path.cwd())
            self.assertEqual(row["status"], "estimated")
            self.assertEqual(run.call_args.args[0][-1], "--gpu-plan")
            self.assertIsNone(self.opts._basalt_launch)

    def test_preflight_deadline_does_not_override_refusal(self):
        self.opts.preflight = True
        self.opts.plan_deadline = 45
        profile = dict(family="qwen", contexts=[131072], devices=["blackwell"])
        data = report("qwen")
        data["memory"]["verdict"] = "no"
        with patch.object(runtime, "program", return_value=Path(sys.executable)), \
                patch.object(adapter.subprocess, "run") as run, \
                patch.object(sparse.time, "monotonic", side_effect=[41, 43, 46]):
            run.return_value.stdout = json.dumps(data)
            args = (self.opts, profile, [Path("verified.basalt")], Path.cwd())
            self.assertEqual(adapter.plan(*args)["status"], "blocked")
            self.assertEqual(run.call_args.kwargs["timeout"], 2)
            self.assertEqual(adapter.plan(*args)["reason"], "PLAN_TIMEOUT")
            run.assert_called_once()

    def test_range_deadline_and_size(self):
        asset = dict(repo="a/b", file="a", revision="c"*40, bytes=100)
        for body, times, error in [(b"abcd", [1, 2, 6], TimeoutError),
                                   (b"abcde", [1, 2], ValueError), (b"abcd", [1, 2, 3], None)]:
            r = io.BytesIO(body)
            r.code, r.headers = 206, Message()
            r.headers["Content-Range"] = "bytes 0-3/100"
            with patch.object(sparse, "build_opener") as opener, \
                    patch.object(sparse.time, "monotonic", side_effect=times):
                opener.return_value.open.return_value = r
                if error:
                    with self.assertRaises(error):
                        sparse.fetch_range("https://huggingface.co/a", asset, 0, 4, 5, False)
                else:
                    self.assertEqual(sparse.fetch_range("https://huggingface.co/a", asset, 0, 4, 5, False), body)
                self.assertEqual(opener.return_value.open.call_args.kwargs["timeout"], 4)

    def test_stalled_fetch_cannot_publish(self):
        release = Event()
        digest = hashlib.sha256(b"abcd").hexdigest()
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder, \
                patch.object(sparse, "fetch", side_effect=lambda *_: release.wait(2) and b"abcd"):
            try:
                with self.assertRaises(TimeoutError):
                    sparse.cached(Path(folder), {}, 0, 4, digest, time.monotonic() + 0.05)
            finally:
                release.set()
            self.assertFalse((Path(folder) / digest).exists())
            self.assertFalse(sparse._pending)

    def test_imported_metadata_never_trusts_unverified_weights(self):
        digest = hashlib.sha256(b"meta").hexdigest()
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder, \
                patch.object(sparse, "OFFLINE", True), patch.object(sparse, "fetch") as fetch:
            cache = Path(folder).resolve()
            path = cache / "import.basalt"
            path.write_bytes(b"1234metadata")
            read = lambda source: sparse.cached(cache, {"bytes": 12}, 4, 4, digest,
                                                 time.monotonic() + 5, source)
            self.assertEqual(read(path), b"meta")
            self.assertFalse(Path(str(path) + ".sha256").exists())
            link = cache / "linked.basalt"
            link.symlink_to(path)
            with self.assertRaises(ValueError):
                read(link)
            path.write_bytes(b"1234xxxxdata")
            with self.assertRaises(ValueError):
                read(path)
            fetch.assert_not_called()

    def test_cache_shared_and_verified(self):
        digest = hashlib.sha256(b"abcd").hexdigest()
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            cache = Path(folder)
            deadline = time.monotonic() + 5
            with patch.object(sparse, "fetch", return_value=b"abcd") as fetch:
                sparse.cached(cache, {}, 0, 4, digest, deadline)
                sparse.cached(cache, {}, 10, 4, digest, 0)
                fetch.assert_called_once()
                (cache / digest).write_bytes(b"bad!")
                fetch.return_value = b"bad!"
                with self.assertRaises(ValueError):
                    sparse.cached(cache, {}, 0, 4, digest, deadline)
                (cache / digest).unlink()
                (cache / digest).symlink_to(cache / "absent")
                with self.assertRaises(ValueError):
                    sparse.cached(cache, {}, 0, 4, digest, deadline)

    def test_parallel_preflight_reuses_ranges_and_preserves_order(self):
        gate = Barrier(2, timeout=3)
        digest = hashlib.sha256(b"data").hexdigest()
        deadline = time.monotonic() + 6
        profiles = [dict(key=key, engine=engine, quant=key)
                    for key, engine in [("a", "basalt"), ("b", "strata"), ("c", "basalt")]]
        opts = SimpleNamespace(installed=[], plan_deadline=deadline)

        def visit(current, profile, paths, work):
            self.assertEqual(current.key, profile["key"])
            self.assertEqual(current.plan_deadline, deadline)
            if profile["engine"] == "basalt":
                gate.wait()
                data = sparse.cached(work, {}, 0, 4, digest, deadline)
                self.assertEqual(data, b"data")
            return current.key

        with tempfile.TemporaryDirectory() as folder, patch.object(serve_local, "check_plan", visit), \
                patch.object(sparse, "fetch", return_value=b"data") as fetch:
            rows = serve_local.preflight_rows(opts, profiles, Path(folder))
            self.assertEqual(rows, ["a", "b", "c"])
            fetch.assert_called_once()

    def test_discrete_flash_binding_requires_table_only_and_two_fitting_pools(self):
        opts = self.opts
        opts.preflight = True
        profile = dict(engine="strata", family="flash")
        row = dict(status="unknown", reason="FLASH_PARTIAL_FIT", gpuBytes=90, ramBytes=110,
                   hybrid=True, effectiveContext=opts.ctx)
        answer = dict(fitsGpu=True, placement="hybrid", tableDiskBytes=80, ssdBytes=80,
                      expertDiskBytes=0, reserveMiB=500)
        with patch.object(serve_local, "runtime_stamp", return_value="adapter"), \
                patch.object(serve_local, "build_hash", return_value=("linux-x64", "a" * 64)):
            def bind(plan, **changes):
                result = dict(row, **changes)
                serve_local.bind_plan(result, opts, profile, plan)
                self.assertEqual(result["status"], "unknown")
                return result.get("configurationSha256")

            self.assertTrue(bind(answer))
            full = dict(answer, placement="resident", expertGpuBytes=70, expertTotalBytes=70)
            self.assertTrue(bind(full))
            self.assertIsNone(bind(dict(full, expertGpuBytes=69)))
            self.assertNotEqual(bind(answer), bind(dict(answer, reserveMiB=600)))
            for change in (dict(fitsGpu=False), dict(tableDiskBytes=0), dict(ssdBytes=81),
                           dict(expertDiskBytes=1), dict(expertDiskBytes=None), dict(placement="unified")):
                self.assertIsNone(bind(dict(answer, **change)))
            for change in (dict(gpuBytes=101), dict(ramBytes=121), dict(effectiveContext=8192)):
                self.assertIsNone(bind(answer, **change))

    def test_partial_unified_evidence_requires_one_known_fitting_pool(self):
        opts = self.opts
        opts.unified, opts.cc, opts.preflight = True, 121, True
        opts.vram_total = opts.ram_total = 160
        runtime.TARGET = "linux-arm64"
        with patch.object(serve_local, "runtime_stamp", return_value="adapter"), \
                patch.object(serve_local, "build_hash", return_value=("linux-arm64", "a" * 64)):
            for family, reason in (("flash", "FLASH_UNIFIED"), ("muse", "MUSE_COARSE_FIT")):
                profile = dict(engine="strata", family=family)
                answer = dict(placement="unified", dflash=True, ssdBytes=0, expertDiskBytes=0)

                def bind(plan, **changes):
                    row = dict(status="unknown", reason=reason, gpuBytes=115, ramBytes=None,
                               hybrid=True, effectiveContext=opts.ctx)
                    row.update(changes)
                    serve_local.bind_plan(row, opts, profile, plan)
                    self.assertEqual(row["status"], "unknown")
                    return row.get("placementSha256")

                self.assertTrue(bind(answer))
                for bad in (dict(gpuBytes=121), dict(gpuBytes=None), dict(ramBytes=1), dict(effectiveContext=0)):
                    self.assertIsNone(bind(answer, **bad))
                self.assertIsNone(bind(dict(answer, ssdBytes=1, expertDiskBytes=1)))

    def test_partial_muse_binding_never_upgrades_fit_or_covers_offload(self):
        opts = self.opts
        opts.preflight = True
        profile = dict(engine="strata", family="muse")
        row = dict(status="unknown", reason="MUSE_COARSE_FIT", gpuBytes=90, ramBytes=10, hybrid=False)
        with tempfile.TemporaryDirectory() as folder, patch.object(serve_local, "ROOT", Path(folder)), \
                patch.object(serve_local, "runtime_stamp", return_value="adapter"):
            root = Path(folder)
            (root/".idletoken-runtime").write_text("target")
            (root/"runtime.lock.json").write_text(json.dumps({"target": {"muse": {"sha256": "a"*64}}}))
            def bound(draft=True, **change):
                result = dict(row, **change)
                serve_local.bind_plan(result, opts, profile, dict(dflash=draft, placement="resident"))
                self.assertEqual(result["status"], change.get("status", "unknown"))
                return result.get("configurationSha256")
            self.assertTrue(bound())
            self.assertNotEqual(bound(), bound(False))
            for change in (dict(hybrid=True), dict(gpuBytes=101), dict(ramBytes=121),
                           dict(reason="MUSE_BUILD_UNMEASURED"), dict(status="blocked")):
                self.assertIsNone(bound(**change))


class SparseSpaceTests(unittest.TestCase):
    block = 4096

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.cache = self.root / "cache" / "basalt-v1"
        self.cache.mkdir(parents=True)
        self.asset = dict(file="sample.basalt", bytes=2*sparse.HEADER, sha256="a"*64)
        head = bytearray(sparse.HEADER)
        struct.pack_into("<8sIIQ", head, 0, b"BASALTMF", 3, 2, self.asset["bytes"])
        # Two authenticated copies of the same payload occupy one scratch
        # block and one file in the content-addressed metadata cache.
        self.offsets = [sparse.HEADER+16, sparse.HEADER+128]
        self.sha = hashlib.sha256(b"data").hexdigest()
        for i, name in enumerate((b"meta", b"tokenizer/data")):
            struct.pack_into("<64sQQ32s", head, 64+i*128, name, self.offsets[i], 4, bytes.fromhex(self.sha))
        self.head = bytes(head)
        self.digest = hashlib.sha256(self.head).hexdigest()
        self.deadline = time.monotonic()+10
        pin = (self.asset["bytes"], self.digest)
        def install(mock):
            self.addCleanup(mock.stop)
            return mock.start()

        install(patch.dict(sparse.HEADERS, {self.asset["sha256"]: pin}))
        install(patch.object(sparse, "OFFLINE", False))
        install(patch.object(sparse, "sparse", side_effect=lambda f, n: f.truncate(n)))
        self.fetch = install(patch.object(sparse, "fetch", side_effect=lambda _, o, *_args: b"data" if o else self.head))

    def tearDown(self):
        self.assertFalse(sparse._pending)

    def build(self, model=None):
        scratch = Path(tempfile.mkdtemp(dir=self.root))
        return sparse.materialize(self.asset, self.cache.parent, scratch, deadline=self.deadline,
                                  model_root=model)

    def short(self, gap):
        with self.assertRaises(sparse.PlanningDiskError) as error:
            self.build()
        self.assertEqual((error.exception.code, error.exception.gap), ("DISK_SPACE", gap))
        self.fetch.assert_not_called()
        self.assertFalse(sparse._pending)

    def test_check_each_known_set_before_fetch_on_shared_pool(self):
        with patch.object(sparse, "_volume", return_value=(1, 2*sparse.HEADER-self.block, self.block)):
            self.short(self.block)
        (self.cache / self.digest).write_bytes(self.head)
        (self.cache / self.sha).write_bytes(b"bad!")
        with patch.object(sparse, "_volume", return_value=(1, sparse.HEADER+self.block, self.block)):
            self.short(self.block)
        self.assertEqual((self.cache / self.sha).read_bytes(), b"bad!")
        with patch.object(sparse, "_volume", return_value=(1, sparse.HEADER+2*self.block, self.block)):
            data = self.build().read_bytes()
        self.assertEqual(data[:sparse.HEADER], self.head)
        self.assertEqual([data[p:p+4] for p in self.offsets], [b"data", b"data"])
        self.fetch.assert_called_once_with(self.asset, self.offsets[0], 4, self.deadline)
        self.assertEqual((self.cache / self.sha).read_bytes(), b"data")

    def test_independent_pools_cannot_lend_each_other_space(self):
        (self.cache / self.digest).write_bytes(self.head)
        available = {True: sparse.HEADER, False: 0}
        with patch.object(sparse, "_volume", side_effect=lambda _, tmp: (tmp, available[tmp], self.block)):
            self.short(2*self.block)
            available[True] += 10*self.block
            self.short(self.block)
            available[True], available[False] = sparse.HEADER+self.block, self.block
            self.build()
        self.fetch.assert_called_once()

    def test_stop_after_authenticated_header_when_full_layout_becomes_known(self):
        def volume(_path, _scratch):
            # The first immutable span fits, but once its cache file
            # exists, the rest of this layout no longer does.
            consumed = sparse.HEADER if (self.cache / self.digest).exists() else 0
            return 1, 2*sparse.HEADER-consumed, self.block
        with patch.object(sparse, "_volume", side_effect=volume), self.assertRaises(sparse.PlanningDiskError) as exc:
            self.build()
        self.assertEqual(exc.exception.gap, 2*self.block)
        self.fetch.assert_called_once_with(self.asset, 0, sparse.HEADER, self.deadline)
        self.assertEqual((self.cache / self.digest).read_bytes(), self.head)
        self.assertFalse((self.cache / self.sha).exists())

    def test_read_only_and_inaccessible_directories_fail_before_transfer(self):
        for readonly, writable in ((1, True), (0, False)):
            fs = SimpleNamespace(f_flag=readonly, f_frsize=self.block, f_bavail=128)
            system = SimpleNamespace(name="posix", statvfs=lambda _: fs, access=lambda *_: writable, W_OK=2)
            with patch.object(sparse, "os", system), self.assertRaises(sparse.PlanningDiskError) as exc:
                sparse._volume(self.cache, False)
            self.assertEqual(exc.exception.code, "DISK_UNAVAILABLE")
        with patch.object(sparse.tempfile, "TemporaryDirectory", side_effect=PermissionError), \
                self.assertRaises(PermissionError):
            sparse.cached(self.cache, {}, 0, 4, self.sha, self.deadline)
        self.fetch.assert_not_called()

    def test_windows_volume_quota_and_sparse_allocation_units(self):
        import ctypes
        def volume(_path, root, _size):
            root.value = "X:/"
            return 1

        def quota(_path, available, *_args):
            available._obj.value = 5 << 30
            return 1

        def size(_root, sectors, sector, *_args):
            sectors._obj.value, sector._obj.value = 8, 512
            return 1

        kernel = SimpleNamespace(GetVolumePathNameW=volume, GetDiskFreeSpaceExW=quota, GetDiskFreeSpaceW=size)
        with patch.object(sparse, "os", SimpleNamespace(name="nt", access=lambda *_: True, W_OK=2)), \
                patch.object(ctypes, "WinDLL", return_value=kernel, create=True):
            key, free, block = sparse._volume(self.cache, False)
            self.assertEqual((free, block), (5 << 30, 4096))
            self.assertEqual(sparse._volume(self.root, True), (key, free, 65536))
        self.assertEqual(sparse._extent_bytes([(0, 65536), (65537, 8), (1024**3, 12)], 65536), 3*65536)

    def test_readable_cache_or_local_import_only_needs_sparse_extents(self):
        def scratch_only(_, tmp):
            self.assertTrue(tmp)
            return 1, sparse.HEADER+self.block, self.block

        content = bytearray(self.asset["bytes"])
        content[:sparse.HEADER] = self.head
        for p in self.offsets:
            content[p:p+4] = b"data"
        (self.root / self.asset["file"]).write_bytes(content)
        with patch.object(sparse, "_volume", side_effect=scratch_only):
            self.assertEqual(self.build(self.root).read_bytes(), content)
            self.assertEqual(list(self.cache.iterdir()), [])
            (self.cache / self.digest).write_bytes(self.head)
            (self.cache / self.sha).write_bytes(b"data")
            self.assertEqual(self.build().read_bytes(), content)
        self.fetch.assert_not_called()

    def test_recheck_after_staging_before_fetch(self):
        probes = [(1, self.block, self.block), (1, 0, self.block)]
        with patch.object(sparse, "_volume", side_effect=probes), self.assertRaises(sparse.PlanningDiskError) as exc:
            sparse.cached(self.cache, {}, 0, 4, self.sha, self.deadline)
        self.assertEqual(exc.exception.gap, self.block)
        self.assertEqual(list(self.cache.iterdir()), [])
        self.fetch.assert_not_called()

    def test_concurrent_requests_share_the_same_pool_budget(self):
        entered, release = Event(), Event()
        def wait(*_args):
            entered.set()
            self.assertTrue(release.wait(3))
            return b"data"

        self.fetch.side_effect = wait
        with patch.object(sparse, "_volume", return_value=(1, 3*self.block, self.block)), \
                ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(sparse.cached, self.cache, {}, 0, 4, self.sha, self.deadline, folder=self.root)
            try:
                self.assertTrue(entered.wait(3))
                with self.assertRaises(sparse.PlanningDiskError) as exc:
                    sparse.cached(self.cache, {}, 0, 4, "c"*64, self.deadline, folder=self.root)
                self.assertEqual(exc.exception.gap, self.block)
            finally:
                release.set()
            self.assertEqual(first.result(), b"data")
        self.fetch.assert_called_once()

    def test_failed_write_releases_reservations_and_preserves_previous_entry(self):
        target = self.cache / self.sha
        target.write_bytes(b"bad!")
        with patch.object(Path, "replace", side_effect=OSError(errno.ENOSPC, "full")), self.assertRaises(OSError):
            sparse.cached(self.cache, {}, self.offsets[0], 4, self.sha, self.deadline)
        self.assertEqual(target.read_bytes(), b"bad!")
        self.assertEqual(list(self.cache.iterdir()), [target])
        self.assertFalse(sparse._pending)

    def test_storage_and_transport_failures_are_distinct_in_plan(self):
        opts = SimpleNamespace(cc=120, unified=0, ctx=32768, capped=False, max_vram_mb=0, max_ram_mb=0,
                               preflight=True, plan_deadline=self.deadline, cache=self.cache.parent,
                               component_root=self.root)
        profile = next(p for p in serve_local.CATALOG["profiles"] if p["key"] == "qwen-nv")
        with patch.object(runtime, "for_profile", return_value={"component": "basalt"}), \
                patch.object(runtime, "program", return_value=Path(sys.executable)), \
                patch.object(runtime, "resources", return_value=[]), \
                patch.dict(runtime.CATALOG["assets"], {profile["files"][0]: self.asset}), \
                patch.object(adapter.subprocess, "run") as native:
            def plan():
                return serve_local.check_plan(opts, profile, [], self.root)
            with patch.object(sparse, "_volume", return_value=(1, sparse.HEADER, self.block)):
                row = plan()
            self.assertEqual((row["status"], row["reason"], row["metadataGapBytes"]),
                             ("blocked", "DISK_SPACE", sparse.HEADER))
            for code in [errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC), errno.EROFS, errno.EACCES, errno.EPERM]:
                reason = "DISK_UNAVAILABLE" if code in (errno.EROFS, errno.EACCES, errno.EPERM) else "DISK_SPACE"
                with patch.object(sparse, "_volume", side_effect=OSError(code, "private diagnostics")):
                    row = plan()
                self.assertEqual((row["status"], row["reason"]), ("blocked", reason))
                self.assertNotIn("metadataGapBytes", row)
                self.assertNotIn("private diagnostics", str(row))
            self.fetch.assert_not_called()
            for error in (OSError(errno.ENETUNREACH, "unreachable"),
                          URLError(socket.gaierror(socket.EAI_AGAIN, "DNS")),
                          URLError(socket.timeout("timeout")),
                          ConnectionResetError(errno.ECONNRESET, "reset"),
                          HTTPError("https://example.invalid/", 500, "error", Message(), None),
                          TimeoutError("request timed out")):
                with self.subTest(error=error):
                    self.fetch.side_effect = error
                    row = plan()
                    self.assertEqual(row["status"], "unknown")
                    self.assertIn(row["reason"], ("METADATA_UNAVAILABLE", "PLAN_TIMEOUT"))
                    self.assertNotIn("metadataGapBytes", row)
                    self.assertEqual(list(self.cache.iterdir()), [])
            native.assert_not_called()


if __name__ == "__main__":
    unittest.main()
