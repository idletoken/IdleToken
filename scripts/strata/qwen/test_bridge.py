"""Transport contract with Strata's scripted engine. No weights, network or GPU."""
import ctypes
import hashlib
from unittest.mock import patch
import http.client
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest

if sys.platform != "win32" or sys.version_info < (3, 12):
    raise unittest.SkipTest("requires Windows and Python 3.12")
import bridge
try:
    from serve import server as api
except ModuleNotFoundError as exc:
    if exc.name != "serve":
        raise
    raise unittest.SkipTest("add the pinned Strata terminal directory to PYTHONPATH") from exc


class InventoryTest(unittest.TestCase):
    def test_native_files_are_bound_to_the_selected_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model = "qwen4-35b-a3b"
            kind,leaf = bridge.NAMES[model]
            folder = root/kind/"pack"
            folder.mkdir(parents=True)
            primary = root/leaf
            primary.write_bytes(b"abc")
            record = {"path":leaf,"bytes":3,"sha256":hashlib.sha256(b"abc").hexdigest()}
            inventory = {model:{"root":str(root),"model":model,"files":[record]}}
            (root/"models.json").write_text(json.dumps(inventory),encoding="utf8")
            with patch.object(bridge,"ROOT",root):
                bridge.verify_inventory(primary,model)
                with self.assertRaises(ValueError):
                    bridge.verify_inventory(primary,"qwen3.8-flash-next")
                extra = folder/"experts.bin"
                extra.write_bytes(b"shadow")
                with self.assertRaises(ValueError):
                    bridge.verify_inventory(primary,model)
                extra.unlink()
                primary.write_bytes(b"abd")
                with self.assertRaises(ValueError):
                    bridge.verify_inventory(primary,model)

    def test_optional_flash_draft_is_scoped_to_its_pack(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = "qwen3.8-flash-next"
            kind, name = bridge.NAMES[model]
            primary = root / name
            main = bridge.arguments(root,primary,model)
            self.assertNotIn("--mtp", main)
            self.assertEqual(main[main.index("--spec")+1], "4")
            draft = root/kind/"mtp"
            draft.mkdir(parents=True)
            (draft/"experts.bin").touch()
            args = bridge.arguments(root,primary,model)
            self.assertEqual(args[args.index("--mtp")+1], str(draft))
            self.assertEqual(args[args.index("--spec")+1], "4")
            self.assertIn("--deterministic",args)
            def configure(policy):
                (root/"models.json").write_text(json.dumps({model:{"expert_policy":policy}}),encoding="utf8")
                return bridge.arguments(root,primary,model)
            self.assertIn("--deterministic", configure("fixed"))
            adaptive = configure("adaptive")
            self.assertNotIn("--deterministic",adaptive)
            self.assertNotIn("--adapt-every",adaptive)
            self.assertIn("--mtp",adaptive)
            with self.assertRaises(ValueError):
                configure("arbitrary")

    def test_independent_shared_profiles(self):
        for model,(kind,name) in bridge.NAMES.items():
            args = bridge.arguments(Path.cwd(),Path.cwd()/name,model)
            self.assertEqual(args[args.index("--prompt-cache")+1],"0")
            self.assertEqual(args[args.index("--conversation-cache-mib")+1],"0")
            self.assertEqual(args[args.index("--max-context")+1],"8192")
            self.assertEqual("--mtp" in args,kind=="q4")
            self.assertIn("--ple-gguf",args)
            if kind == "q4":
                self.assertEqual(args[args.index("--adapt-every")+1],"0")
                self.assertIn("--deterministic",args)
            else:
                self.assertEqual(args[args.index("--ram-keep-gib")+1],"6")


class EndpointTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "q.sock"
        tok = api.ByteTokenizer()
        template = api.ChatTemplate(api.ROOT/'serve/chat_template.jinja')
        self.engine = api.MockEngine(tok, "seven", max_context=8192)
        self.engine.alive = lambda: True
        self.srv = bridge.LocalOnly(self.path, bridge.make_api(
            api, self.engine, tok, template, 'qwen3.8-flash-next'))
        threading.Thread(target=self.srv.serve_forever,kwargs={'poll_interval': .05},daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.chat = {"messages":[{"role":"user","content":"3 + 4?"}],
                     "chat_template_kwargs":{"enable_thinking":False}, "max_tokens":24, "temperature":0}

    def call(self, path, body=None, code=200):
        conn = http.client.HTTPConnection("localhost", timeout=6)
        sock = socket.socket(1, socket.SOCK_STREAM, 0)
        self.addCleanup(conn.close)
        conn.sock = sock
        fn = ctypes.WinDLL("ws2_32").connect
        fn.argtypes = [ctypes.c_size_t, ctypes.c_char_p, ctypes.c_int]
        addr = b"\x01\x00" + str(self.path).encode().ljust(108,b"\x00")
        self.assertEqual(fn(sock.fileno(), addr, len(addr)),0)
        sock.settimeout(6)
        conn.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body))
        resp = conn.getresponse()
        data = resp.read()
        self.assertEqual(resp.status,code,data[:128])
        return data if body and body.get("stream") else json.loads(data)

    def test_relay(self):
        self.assertEqual(self.call("/health"),{"status":"ok"})
        self.assertEqual(len(self.call("/tokenize",{"content":"abc"})["tokens"]),3)
        count = self.call("/apply-template",self.chat)["idletoken_prompt_tokens"]
        answer = self.call("/v1/chat/completions",self.chat)
        self.assertEqual(answer["usage"]["prompt_tokens"],count)
        self.assertIn("seven",answer["choices"][0]["message"]["content"])
        for _ in range(2):
            stream = self.call("/v1/chat/completions",dict(self.chat,stream=True,
                              stream_options={"include_usage":False}))
            self.assertEqual(stream.count(b"[DONE]"),1)
            chunks = [json.loads(line[5:]) for line in stream.splitlines()
                      if line.startswith(b"data:") and not line.endswith(b"[DONE]")]
            self.assertEqual([x["usage"] for x in chunks if x.get("usage")], [answer["usage"]])

    def test_rejected_before_generation(self):
        self.call("/slots",code=404)
        self.call("/v1/responses", self.chat,404)
        for feature in (dict(strata_mcp=True),dict(n=2),dict(grammar="anything"),
                        dict(response_format={"type":"unknown"}),dict(tool_choice="required"),
                        dict(tool_choice={"type":"function","function":{"name":"test"}}),
                        dict(prompt_cache_key="shared"),dict(id_slot=1),dict(adapters=[]),
                        dict(messages=[dict(role="user",content=[dict(type="image_url")])])):
            for path in ("/apply-template","/v1/chat/completions"):
                self.call(path,self.chat | feature,400)
        self.assertFalse(self.engine.last_prompt)


if __name__ == "__main__":
    unittest.main()
