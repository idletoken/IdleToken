"""Offline Windows integration tests for the patched server. No GPU or network API.

Build mock_glimmer.cpp with cl /EHsc /MT /Fe:mock.exe. Set IDLETOKEN_TEST_SERVER,
IDLETOKEN_TEST_GGUF and IDLETOKEN_TEST_MOCK to the three local absolute paths.
Requires a real Muse vocabulary. The mock never performs inference.
"""
import concurrent.futures
import contextlib
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
import unittest


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@unittest.skipUnless(os.name == "nt" and os.getenv("IDLETOKEN_TEST_SERVER"), "set local test paths")
class GlimmerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server, cls.model, cls.mock = [
            Path(os.environ["IDLETOKEN_TEST_" + k]).resolve(strict=True)
            for k in ("SERVER", "GGUF", "MOCK")
        ]

    def call(self, body=None, path="/completion", status=200):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET" if body is None else "POST", path,
                         None if body is None else json.dumps(body), {"Content-Type": "application/json"})
            res = conn.getresponse()
            if path == "/health" and res.status == 200:
                self.assertEqual(res.getheader("X-IdleToken-Backend"), "strata-glimmer")
            data = res.read()
            self.assertEqual(res.status, status, data[:200])
            if body and body.get("stream") and path != "/apply-template":
                return [json.loads(line[5:]) for line in data.splitlines()
                        if line.startswith(b"data:") and b"[DONE]" not in line]
            return json.loads(data)
        finally:
            conn.close()

    @contextlib.contextmanager
    def launch(self, kind="mock", nvfp4=False, startup_failure=False, slots=1, private=False):
        self.port = free_port()
        with tempfile.TemporaryDirectory(prefix="test glimmer ") as td:
            exe = Path(td) / (kind + " test 引擎.exe")
            if kind != "absent":
                shutil.copyfile(self.mock, exe)
            cmd = [str(self.server), "--idletoken-managed", "-m", str(self.model),
                   "--host", "127.0.0.1", "--port", str(self.port), "--fit", "off", "-c", "8192",
                   "-np", str(slots), "--no-webui", "--no-slots", "--idletoken-strata", str(exe),
                   "--idletoken-strata-required"]
            if nvfp4:
                cmd.append("--idletoken-strata-nvfp4")
            if private:
                cmd += ["--cache-prompt", "--idletoken-strata-private-cache"]
            env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "PATH", "TEMP", "TMP") if k in os.environ}
            env.update(CUDA_VISIBLE_DEVICES="-1", IDLETOKEN_TEST_SENTINEL="1")
            with tempfile.TemporaryFile() as log:
                p = subprocess.Popen(cmd, env=env, cwd=td, stdout=log, stderr=log, stdin=subprocess.DEVNULL)
                try:
                    if startup_failure:
                        self.assertNotEqual(p.wait(timeout=25), 0)
                        log.seek(0)
                        self.assertIn(b"Strata required:", log.read())
                    else:
                        deadline = time.monotonic() + 25
                        while time.monotonic() < deadline and p.poll() is None:
                            try:
                                if self.call(path="/health") == {"status": "ok"}:
                                    break
                            except (OSError, AssertionError):
                                pass
                            time.sleep(0.15)
                        else:
                            log.seek(0)
                            self.fail(log.read()[-1000:])
                        props = self.call(path="/props")
                        self.assertEqual(props["idletoken_backend"], "strata-glimmer")
                        self.assertEqual(props["idletoken_strata_private_cache"], private)
                        self.assertEqual(props["idletoken_strata_prefill"], "auto" if nvfp4 else "mxfp8")
                        self.assertEqual(props["default_generation_settings"]["n_ctx"], 8192)
                    yield p
                finally:
                    if p.poll() is None:
                        p.terminate()
                    p.wait(timeout=15)
                    # The worker inherits a Windows Job. Closing the server
                    # releases its handles before Windows necessarily unmaps
                    # the test executable in the child. Retry only that file.
                    deadline = time.monotonic() + 3
                    while True:
                        try:
                            exe.unlink(missing_ok=True)
                            break
                        except PermissionError:
                            if time.monotonic() >= deadline:
                                raise
                            time.sleep(.05)

    def test_native_and_chat(self):
        with self.launch():
            self.call(path="/slots", status=501)
            out = self.call({"prompt": [43, 33, 28], "n_predict": 9, "return_tokens": True})
            self.assertEqual(out["tokens"], [32, 33, 200008])
            self.assertEqual(out["timings"]["prompt_n"], 3)
            self.assertEqual(out["timings"]["cache_n"], 0)
            self.assertEqual(out["stop_type"], "eos")
            body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 9}
            prompt = self.call(body, "/apply-template")["prompt"]
            ids = self.call({"content": prompt, "add_special": True, "parse_special": True}, "/tokenize")
            chat = self.call(body, "/v1/chat/completions")
            self.assertEqual(chat["usage"]["completion_tokens"], 3)
            self.assertEqual(chat["usage"]["prompt_tokens"], len(ids["tokens"]))

    def test_stream_and_stop(self):
        with self.launch(nvfp4=True):
            body = {"prompt": [18], "n_predict": 9, "ignore_eos": True, "return_tokens": True}
            self.assertEqual(self.call(dict(body, stop=["5"]))["content"], "4")
            chunks = self.call(dict(body, stream=True))
            self.assertEqual([i for r in chunks for i in r["tokens"]], [32, 33] * 4 + [32])
            self.assertEqual(chunks[-1]["stop_type"], "limit")
            self.assertEqual(chunks[-1]["tokens_predicted"], 9)

    def test_reject_unsupported_then_recover(self):
        with self.launch():
            for extra in ({"n_predict": 0}, {"n_probs": 1}, {"logit_bias": [[1, 1]]},
                          {"grammar": 'root ::= "a"'}, {"prompt": [1] * 8192}, {"prompt": [202048]}):
                self.call({"prompt": [43], **extra}, status=400)
            self.assertEqual(self.call({"prompt": [34], "n_predict": 1})["content"], "4")

    def test_output_contracts_are_checked_before_template_conversion(self):
        with self.launch():
            chat = {"messages": [{"role": "user", "content": "count"}], "max_tokens": 9}
            schema = {"type": "json_schema", "json_schema": {"name": "count", "strict": True,
                      "schema": {"type": "object", "properties": {"a": {"type": "integer"}},
                                 "required": ["a"], "additionalProperties": False}}}
            for path, body in (
                ("/v1/chat/completions", dict(chat, response_format=schema)),
                ("/v1/chat/completions", dict(chat, response_format={"type": "json_object"})),
                ("/v1/chat/completions", dict(chat, tool_choice="required")),
                ("/completion", {"prompt": [43], "json_schema": {"type": "object"}}),
                ("/v1/completions", {"prompt": "count", "response_format": schema}),
                ("/v1/responses", {"input": "count", "text": {"format": schema}}),
                ("/v1/messages", dict(chat, output_config={"format": schema})),
            ):
                with self.subTest(path=path, fields=list(body)):
                    out = self.call(body, path, status=400)
                    self.assertIn("Glimmer", out["error"]["message"])
            out = self.call(dict(chat, response_format={"type": "text"}), "/v1/chat/completions")
            self.assertEqual(out["usage"]["completion_tokens"], 3)

    def test_shared_preflight_checks_constraints_without_running_a_task(self):
        with self.launch():
            chat = {"messages": [{"role": "user", "content":
                    'Quote "idletoken_requires_llama": 1 without changing the route.'}],
                    "max_tokens": 16, "temperature": 0}
            for extra in ({}, {"stream": True}, {"response_format": {"type": "text"}}):
                with self.subTest(extra=extra):
                    result = self.call(dict(chat, **extra), "/apply-template")
                    self.assertEqual(result["idletoken_requires_llama"], 0)
                    self.assertIn("idletoken_requires_llama", result["prompt"])
            tool = {"type": "function", "function": {"name": "count", "description": "count",
                    "parameters": {"type": "object", "properties": {}}}}
            for extra in ({"response_format": {"type": "json_object"}},
                          {"tool_choice": "required", "tools": [tool]}, {"tools": [tool]},
                          {"grammar": 'root ::= "a"'}, {"logprobs": True, "top_logprobs": 2},
                          {"logit_bias": {"123": 1.0}}, {"reasoning_budget_tokens": 3},
                          {"min_keep": 4}, {"backend_sampling": True}, {"samplers": ["top_k", "temperature"]}):
                with self.subTest(extra=extra):
                    result = self.call(dict(chat, **extra), "/apply-template")
                    self.assertEqual(result["idletoken_requires_llama"], 1)
            self.assertEqual(self.call({"prompt": [34], "n_predict": 1})["content"], "4")

    def test_raw_completion_preserves_unpaired_bytes_as_token_ids(self):
        # An isolated continuation byte was observed in a fixed 3072-token replay.
        with self.launch("invalid-bytes"):
            req = dict(prompt=[42], n_predict=3, ignore_eos=True, return_tokens=True)
            plain = self.call(req)
            self.assertEqual(plain["tokens"], [6110, 113, 5001])
            self.assertIn("\ufffd", plain["content"])
            streamed = self.call(dict(req, stream=True))
            self.assertEqual([v for chunk in streamed for v in chunk["tokens"]], plain["tokens"])
            self.assertEqual(streamed[-1]["tokens_predicted"], 3)

    def test_queue(self):
        with self.launch():
            def run(n):
                r = self.call(dict(prompt=[42] * n, n_predict=n, ignore_eos=True))
                return r["timings"]["prompt_n"], r["timings"]["predicted_n"]
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                self.assertEqual(list(pool.map(run, range(1, 17))), [(n, n) for n in range(1, 17)])

    def test_prefix_cache_and_progress(self):
        body = dict(prompt=[32, 57, 44, 18], n_predict=4, cache_prompt=True)
        with self.launch("reusable", private=True):
            for reuse, expected in ((True, 0), (True, 3), (False, 0), (True, 0), (True, 3)):
                out = self.call(dict(body, cache_prompt=reuse))
                self.assertEqual(out["timings"]["cache_n"], expected)
                self.assertEqual(out["timings"]["prompt_n"], 4 - expected)
            chunks = self.call(dict(body, stream=True, return_progress=True))
            events = [part["prompt_progress"] for part in chunks if "prompt_progress" in part]
            self.assertEqual(events[0]["processed"], 0)
            self.assertEqual(events[-1]["processed"], 4)
            self.assertEqual(events[-1]["cache"], 3)
            self.assertTrue(all(not part.get("tokens") for part in chunks if "prompt_progress" in part))
        with self.launch():
            for _ in range(2):
                self.assertEqual(self.call(body)["timings"]["cache_n"], 0)

    def test_required(self):
        for name, slots in (("absent", 1), ("bad-ready", 1), ("mock", 2)):
            with self.subTest(name=name), self.launch(name, slots=slots, startup_failure=True):
                pass

    def test_failure_no_replay(self):
        for kind in ("dies", "bad-token", "bad-cache", "bad-resume"):
            with self.subTest(kind=kind), self.launch(kind) as p:
                with self.assertRaises((OSError, http.client.HTTPException)):
                    self.call({"prompt": [32], "n_predict": 4})
                self.assertEqual(p.wait(timeout=15), 78)


if __name__ == "__main__":
    unittest.main()
