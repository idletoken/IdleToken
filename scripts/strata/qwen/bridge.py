"""Private AF_UNIX sidecar for the two Windows Qwen profiles. No TCP, launcher,
public Strata API, MCP, prompt history, model selection or local file requests.
Only the IdleToken coordinator admits requests and publishes generation usage.
"""
import argparse
import ctypes
import hashlib
import http.server
import json
import os
from pathlib import Path
import socket
import socketserver
import sys
import threading

ROOT = Path(__file__).resolve().parent
CTX = 8192
BACKEND = "strata-qwen"
NAMES = {"qwen4-35b-a3b": ("q4", "Qwen4-35B-A3B-Compact-v2-dense.gguf"),
         "qwen3.8-flash-next": ("q38", "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf")}
LIMIT = 16 << 20


def arguments(root, primary, model):
    kind, leaf = NAMES[model]
    if primary.name != leaf:
        raise ValueError("Unexpected model filename")
    home = primary.parent / kind
    args = ["--pack", str(home / "pack"), "--native", str(primary)]
    if kind == "q4":
        # Keep the Q4S profile resident across unrelated buyers. On a 16 GB
        # 5080 Laptop the adaptive swaps learned hundreds of short questions
        # and tripled the decode time for the next long answer.
        args += ["--adapt-every", "0", "--deterministic",
                 "--native-dense-gguf", str(primary),
                 "--ple-gguf", str(home / "Qwen4-35B-A3B-PLE-Q4.gguf"),
                 "--mtp", str(home / "mtp"), "--spec", "2"]
    else:
        # 31.64 GiB of experts, in addition to dense weights, KV and runtime.
        # Use Strata's memory budget mode if a full arena would squeeze the OS.
        args += ["--ple-gguf", str(primary.with_name(leaf.replace("00001-", "00002-"))),
                 "--ram-keep-gib", "6", "--spec", "4"]
        # Strata's native IQ loader needs a verify window even without the
        # external draft. In that case it uses prompt lookup (draft_layer.py).
        if (home / "mtp/experts.bin").is_file():
            args += ["--mtp", str(home / "mtp"), "--spec-min-p", "0.5"]
        # Choose at packaging time, never from the request or model directory.
        # Fixed placement reduced greedy output variation in our 5080 tests.
        # Adaptive placement can decode longer responses faster on this card.
        config = root / "models.json"
        policy = (json.loads(config.read_bytes()).get(model, {}).get("expert_policy", "fixed")
                  if config.is_file() else "fixed")
        if policy == "fixed":
            args += ["--adapt-every", "0", "--deterministic"]
        elif policy != "adaptive":
            raise ValueError("Unknown Flash-Next expert profile")
    # A shared machine must not resume another caller's sequence. Do not change
    # these defaults via CLI or config files in a model directory.
    return args + ["--expert-profile", str(home / "profile.bin"), "--ple-io", "direct",
                   "--expert-cache", "auto", "--kv", "int8", "--max-context", str(CTX),
                   "--prefill", "2048", "--prompt-cache", "0", "--conversation-cache-mib", "0"]


def tokenizer(api, path):
    import strata_tokenizer as st
    def read(name):
        return json.loads((path / name).read_text("utf-8"))
    vocab = read("vocab.json")
    tokens = [None] * len(vocab)
    for word, idx in vocab.items():
        tokens[idx] = word
    cfg = read("tokenizer.json")
    tok = st.Tokenizer(tokens, [x for x in (path / 'merges.txt').read_text('utf8').split('\n') if x],
                       read('token_type.json'), cfg.get('pre') or 'qwen35', cfg.get('special_ids') or None,
                       normalizer=cfg.get('normalizer'))
    template = path / "chat_template.jinja"
    return tok, api.ChatTemplate(template if template.is_file() else api.ROOT / 'serve/chat_template.jinja')


def validate(body):
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        raise ValueError("messages required")
    if body.get("n", 1) != 1 or body.get("strata_mcp"):
        raise ValueError("Only one local text completion is allowed")
    # Strata may downgrade an unsupported forced call to "auto". Reject
    # those choices before counting or generating a billable completion.
    if body.get("tool_choice") not in (None, "auto", "none"):
        raise ValueError("Forced tool choice is unsupported")
    if any(k in body for k in ("images", "image", "media", "audio", "input_audio",
                               "prompt_cache_key", "conversation_id", "slot_id", "id_slot",
                               "lora", "adapters", "grammar", "json_schema", "guided_json",
                               "logits_all", "samplers", "cache_type_k", "cache_type_v")):
        raise ValueError("Unsupported Qwen request option")
    for message in body["messages"]:
        if not isinstance(message, dict) or any(k in message for k in ("images","audio","image_url")):
            raise ValueError("Invalid text message")
        content = message.get("content")
        if isinstance(content, list):
            if not all(isinstance(p,dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
                       for p in content):
                raise ValueError("Only text is supported")
        elif content is not None and not isinstance(content, str):
            raise ValueError("Invalid message text")
    return body


def make_api(api, engine, tok, template, model):
    # A new service per HTTP request confines turn history, cached reasoning,
    # queues and in-memory OpenAI records to a single authenticated request.
    slot = threading.Lock()

    def serve(conn, peer, owner):
        svc = api.Service(engine, tok, template, model_name=model, fit_max_tokens=False)
        svc.offline = True
        svc.model_arch = "qwen4exp_q4_lite" if NAMES[model][0] == "q4" else "qwen4exp"
        svc.set_family("qwen4" if NAMES[model][0] == "q4" else None)

        class Endpoint(api.make_handler(svc)):
            protocol_version = "HTTP/1.0"
            timeout = 60
            disable_nagle_algorithm = False
            record = None

            def handle_one_request(self):
                self.answer_started = False
                self.close_connection = True
                try:
                    http.server.BaseHTTPRequestHandler.handle_one_request(self)
                finally:
                    if self.watch_done is not None:
                        self.watch_done.set()
                    self.close_connection = True

            def _json(self, code, obj, *args, **kwargs):
                if self.path == "/apply-template" and code == 200:
                    obj = {"idletoken_prompt_tokens": obj["count"]}
                if self.path == "/v1/chat/completions" and code == 200 and svc.last_timings:
                    obj.setdefault("timings", svc.last_timings)
                if code >= 400:
                    obj = {"error": {"message": "Qwen refused this request", "type": "invalid_request_error"}}
                data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
                self.answer_started = True
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.send_header("X-IdleToken-Backend", BACKEND)
                self.end_headers()
                self.wfile.write(data)

            def _sse(self):
                self.answer_started = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()

            def do_GET(self):
                if self.path == "/health" and engine.alive():
                    self._json(200, {"status": "ok"})
                else:
                    self._json(503 if self.path == "/health" else 404, {})

            def do_POST(self):
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if size < 1 or size > LIMIT or "Transfer-Encoding" in self.headers:
                        return self._json(400, {})
                    req = json.loads(self.rfile.read(size))
                    if self.path == "/tokenize":
                        ids = tok.encode(req["content"], parse_special=False)
                        return self._json(200, {"tokens": ids})
                    if self.path not in ("/apply-template", "/v1/chat/completions"):
                        return self._json(404, {})
                    validate(req)
                    if self.path == "/apply-template":
                        return self._tokenize(req)
                    if not slot.acquire(False):
                        return self._json(503, {})
                    try:
                        if not engine.alive():
                            return self._json(503, {})
                        if req.get("stream"):
                            req["stream_options"] = {"include_usage": True}
                        self._openai(req)
                    finally:
                        slot.release()
                except (KeyError, TypeError, ValueError, IndexError) as e:
                    print("qwen: request error", type(e).__name__, flush=True)
                    if not self.answer_started:
                        self._json(400, {})
                except (BrokenPipeError, ConnectionError, TimeoutError):
                    if self.cancel_event:
                        self.cancel_event.set()
                except Exception as e:
                    # Avoid prompt, tool argument and credential data in diagnostics.
                    import traceback
                    print("qwen: backend error", type(e).__name__,
                          [(Path(f.filename).name, f.lineno) for f in traceback.extract_tb(e.__traceback__)[-4:]],
                          flush=True)
                    if not self.answer_started:
                        self._json(503, {})
        Endpoint(conn, peer, owner)
    return serve


class LocalOnly(socketserver.ThreadingMixIn, socketserver.BaseServer):
    """Winsock supports AF_UNIX, but Windows CPython lacks the sockaddr encoder."""
    daemon_threads = True
    def __init__(self, path, handler):
        super().__init__(str(path), handler)
        raw = str(path).encode("utf8")
        if len(raw) >= 108 or not path.is_absolute() or path.suffix != ".sock":
            raise ValueError("Invalid AF_UNIX socket path")
        self.socket = socket.socket(1, socket.SOCK_STREAM, 0)
        fn = ctypes.WinDLL("ws2_32").bind
        fn.argtypes = [ctypes.c_size_t, ctypes.c_char_p, ctypes.c_int]
        addr = b"\x01\x00" + raw.ljust(108, b"\x00")
        if fn(self.fileno(), addr, len(addr)):
            raise OSError("Could not bind coordinator socket")
        self.socket.listen(32)

    def fileno(self):
        return self.socket.fileno()

    def get_request(self):
        accept = ctypes.WinDLL("ws2_32").accept
        accept.argtypes = [ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
        accept.restype = ctypes.c_size_t
        fd = accept(self.fileno(), None, None)
        if fd == ctypes.c_size_t(-1).value:
            raise OSError("AF_UNIX accept failed")
        sock = socket.socket(1, socket.SOCK_STREAM, 0, fileno=fd)
        return sock, ("127.0.0.1", 0)

    def close_request(self, request):
        request.close()

    def server_close(self):
        self.socket.close()
        super().server_close()

    def handle_error(self, request, client_address):
        print("qwen: transport error", type(sys.exception()).__name__, flush=True)


def verify_inventory(primary, model):
    """Read only an inventory inside the coordinator-verified package."""
    inventory = json.loads((ROOT / "models.json").read_bytes()).get(model)
    if not inventory or inventory["model"] != model or not primary.is_absolute():
        raise ValueError("Missing Qwen profile")
    root = Path(inventory["root"])
    if primary.parent.resolve() != root or primary.name != NAMES[model][1]:
        raise ValueError("Model path differs from the imported profile")
    # iq_pack can also load sidecars placed next to the expert index. Reject
    # unexpected files or reparse points rather than letting them shadow the
    # pinned pack. The offline import descriptor is never a runtime input.
    kind = NAMES[model][0]
    home = root / kind
    expected = {r["path"] for r in inventory["files"]}
    if home.is_symlink() or home.is_junction():
        raise ValueError("Qwen model directory is a link")
    for entry in home.rglob("*"):
        rel = entry.relative_to(root).as_posix()
        if entry.is_symlink() or entry.is_junction() or (
                entry.is_file() and rel != kind + "/prepared.json" and rel not in expected):
            raise ValueError("Unexpected file in Qwen model package")
    names = set()
    for record in inventory["files"]:
        rel = record["path"]
        path = root / rel
        if (not path.resolve().is_relative_to(root) or path.is_symlink() or
                path.stat().st_size != record["bytes"] or rel in names):
            raise ValueError("Missing or unexpected Qwen component")
        names.add(rel)
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != record["sha256"]:
                raise ValueError("Qwen component digest mismatch")
    if primary.name not in names:
        raise ValueError("Primary file is missing from the inventory")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=NAMES, required=True)
    ap.add_argument("--primary", type=Path, required=True)
    ap.add_argument("--socket", type=Path, required=True)
    a = ap.parse_args()
    # Only the packaged interpreter and pinned terminal modules are used.
    # No model-side configuration is interpreted as an argument or command.
    verify_inventory(a.primary, a.model)
    from serve import server as api
    args = arguments(ROOT, a.primary, a.model)
    tok, template = tokenizer(api, a.primary.parent / NAMES[a.model][0] / "pack/tokenizer")
    engine_dir = "engine-q4" if NAMES[a.model][0] == "q4" else "engine"
    exe = ROOT / engine_dir / "strata.exe"
    api.end_leftover_engines = lambda _: None  # lifecycle belongs to the IdleToken Windows Job
    engine = api.StrataEngine(str(exe), args, cwd=str(exe.parent), env=dict(os.environ))
    try:
        print("qwen: native engine ready", a.model, flush=True)
        with LocalOnly(a.socket, make_api(api, engine, tok, template, a.model)) as server:
            server.timeout = .35
            while engine.alive():
                server.handle_request()
    finally:
        engine.close()


if __name__ == "__main__":
    main()
