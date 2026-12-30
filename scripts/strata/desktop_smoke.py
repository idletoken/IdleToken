"""Short, opt-in Windows integration check using a synthetic local marketplace.

Requires PyNaCl. The only network destinations are loopback and the temporary
coordinator socket. Never start this using the user's running client/profile.
At most three short generations. No benchmark or paid API. The CLI uses a
temporary profile for all test credentials, local keys and logs.
"""
import argparse
import base64
import contextlib
import ctypes
from ctypes import wintypes
import http.client
import http.server
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import threading
import time

MODEL = "muse-glimmer-1.5-30b-gsq-rco"
QUANT = "IQ3_XXS"
CHAT = "/v1/chat/completions"
STATS = "/idletoken/v1/stats"
SAMPLE = [{"role": "user", "content": "Answer only with the number. What is 3 plus 4?"}]


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def clean_env(home):
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "COMSPEC", "SystemDrive",
           "PATHEXT", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE") if k in os.environ}
    for name in (".idletoken", "tmp", "local", "roaming"):
        (home / name).mkdir(exist_ok=True)
    env.update(USERPROFILE=str(home), HOME=str(home), LOCALAPPDATA=str(home / "local"),
               APPDATA=str(home / "roaming"), TEMP=str(home / "tmp"), TMP=str(home / "tmp"),
               PATH=str(Path(env["SystemRoot"]) / "System32") + ";" + env["SystemRoot"],
               NO_PROXY="localhost,127.0.0.1", IDLETOKEN_API_TOKEN=secrets.token_hex(24))
    return env


@contextlib.contextmanager
def owned(cmd, env, root, log):
    # One dedicated Job per test launcher. Also close grandchildren on failure.
    dll = ctypes.WinDLL("kernel32", use_last_error=True)
    def fn(name, result, *params):
        call = getattr(dll, name)
        call.restype, call.argtypes = result, params
        return call
    handle, ptr, integer = wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD
    job = fn("CreateJobObjectW", handle, ptr, ptr)(None, None)
    check(job and ctypes.sizeof(handle) == 8, "Windows x64 job required")
    try:
        limits = (integer * 36)()
        limits[4] = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        check(fn("SetInformationJobObject", ctypes.c_int, handle, ctypes.c_int, ptr, integer)(
            job, 9, limits, ctypes.sizeof(limits)), "cannot set job limits")
        with (root / log).open("wb") as out:
            proc = subprocess.Popen(cmd, cwd=root, env=env, stdin=subprocess.DEVNULL,
                                    stdout=out, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            if not fn("AssignProcessToJobObject", ctypes.c_int, handle, handle)(job, int(proc._handle)):
                proc.kill()
                proc.wait()
                raise RuntimeError("cannot contain test child")
            try:
                yield proc
            finally:
                fn("TerminateJobObject", ctypes.c_int, handle, integer)(job, 0)
                proc.wait(timeout=10)
    finally:
        fn("CloseHandle", ctypes.c_int, handle)(job)


class LocalGateway(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"ok": True})

    def do_POST(self):
        from nacl.public import SealedBox, PublicKey
        gw = self.server
        size = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(size) or b"{}")
        if self.path == "/providers":
            gw.model = req["capacity"]["models"][0]
            gw.peer = PublicKey(base64.b64decode(req["pubkey"]))
            return self.reply({"id": "local-test"}, 201)
        if self.path.endswith("/relay/poll"):
            with gw.lock:
                first = not gw.sent
                gw.sent = True
            if not first:
                time.sleep(.1)
                return self.reply({"job_id": None})
            payload = dict(model=gw.expected_model, messages=SAMPLE, maxTokens=128, temperature=0,
                           chat_template_kwargs={"reasoning_effort": "low"})
            if gw.tool:
                payload.update(
                    messages=[{"role": "user", "content": "Call the function ping now."}],
                    tools=[{"type": "function", "function": {"name": "ping", "description": "Ping",
                        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}],
                    tool_choice="required", parallel_tool_calls=False,
                )
            sealed = SealedBox(gw.peer).encrypt(json.dumps(payload).encode())
            return self.reply(dict(job_id="local-smoke", delivery_token="local-delivery",
                                   expires_at_ms=int(time.time()*1000) + 60000, remaining_ms=60000,
                                   sealed_request=base64.b64encode(sealed).decode(),
                                   reply_to=base64.b64encode(bytes(gw.key.public_key)).decode()))
        if self.path.endswith(("/relay/ack", "/relay/result")):
            if req.get("job_id") != "local-smoke" or req.get("delivery_token") != "local-delivery":
                return self.reply({"ok": False}, 403)
        if self.path.endswith("/relay/ack"):
            gw.acks += 1
            return self.reply({"ok": True, "provider_lease_ms": 60000})
        if self.path.endswith("/relay/result"):
            gw.results += 1
            if req.get("sealed_response"):
                sealed = base64.b64decode(req["sealed_response"])
                gw.answer = json.loads(SealedBox(gw.key).decrypt(sealed))
            self.reply({"ok": True})
            gw.done.set()
            return
        self.reply({"ok": True})

    do_PUT = do_POST


def platform_job(app, root, env, sock, *, tool=False, model=MODEL, quant=QUANT):
    from nacl.public import PrivateKey
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), LocalGateway) as gw:
        gw.lock, gw.done = threading.Lock(), threading.Event()
        gw.key, gw.sent, gw.answer, gw.model = PrivateKey.generate(), False, None, {}
        gw.tool, gw.expected_model = tool, model
        gw.acks = gw.results = 0
        threading.Thread(target=gw.serve_forever, daemon=True).start()
        cmd = [app / "idletoken-platform-agent.exe", "--relay", "--platform",
               "http://127.0.0.1:" + str(gw.server_port), "--coord-unix", str(sock),
               "--name", "desktop-smoke", "--key-file", root / "test-provider.key"]
        try:
            with owned(cmd, env | {"IDLETOKEN_PLATFORM_JWT": "local-stub"}, root, "agent.log") as proc:
                until = time.monotonic() + 35
                while not gw.done.wait(.1):
                    check(proc.poll() is None and time.monotonic() < until, "local relay failed")
                check(gw.model.get("model") == model and gw.model.get("quant") == quant and
                      gw.model.get("ctx") == 8192, "incorrect advertised model, quant or context")
                # ACKs renew the same delivery lease during generation. It is
                # the final response and the inference counter that must be unique.
                print("relay", "acknowledgements", gw.acks, "results", gw.results, flush=True)
                check(gw.acks >= 1 and gw.results == 1 and gw.answer, "expected one acknowledged sealed reply")
                print("reply", "visible", len(gw.answer.get("text", "")), "reasoning",
                      len(gw.answer.get("reasoning", "")), "finish", gw.answer.get("finish_reason"),
                      "usage", gw.answer.get("usage"), flush=True)
                if tool:
                    calls = gw.answer.get("tool_calls", [])
                    check(len(calls) == 1 and calls[0]["function"]["name"] == "ping" and
                          json.loads(calls[0]["function"]["arguments"]) == {},
                          "forced tool call did not survive the relay")
                else:
                    check(gw.answer.get("text", "").strip() == "7", "unexpected shared answer")
                check(gw.answer.get("cache_hit") is False and gw.answer.get("cached_tokens") == 0,
                      "fresh platform request must not claim a cache discount")
                usage = gw.answer["usage"]
                return usage["in"], usage["out"]
        finally:
            gw.shutdown()


QWEN = {"q4": ("qwen4-35b-a3b", "Compact-v2"), "q38": ("qwen3.8-flash-next", "Q2_0")}


def exercise(app, root, env, sock, api_port, proc, mode):
    model, quant = QWEN.get(mode, (MODEL, QUANT))
    shared = mode != "q38"

    def send(path, body=None, auth=True, want=200):
        c = http.client.HTTPConnection("127.0.0.1", api_port, timeout=55)
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = "Bearer " + env["IDLETOKEN_API_TOKEN"]
        try:
            c.request("POST" if body is not None else "GET", path,
                      json.dumps(body) if body is not None else None, headers)
            r = c.getresponse()
            data = r.read()
            check(r.status == want, f"{path}: expected HTTP {want}, got {r.status}")
            if want != 200:
                return {}
            if body and body.get("stream"):
                lines = [s[5:].strip() for s in data.splitlines() if s.startswith(b"data:")]
                check(lines and lines[-1] == b"[DONE]", "stream has no terminal marker")
                usages = [obj["usage"] for obj in map(json.loads, lines[:-1]) if obj.get("usage")]
                check(len(usages) == 1, "expected exactly one stream usage trailer")
                return {"usage": usages[0]}
            return json.loads(data)
        finally:
            c.close()

    end = time.monotonic() + 300
    while time.monotonic() < end:
        check(proc.poll() is None, f"coordinator stopped, exit {proc.returncode}")
        try:
            state = send("/health")
            if state.get("engine_state") == "ready":
                break
            check(state.get("engine_state") != "failed", "engine failed")
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(.25)
    else:
        raise TimeoutError("engine loading")
    before = send(STATS)
    fields = ("requests", "input_tokens", "output_tokens")
    def delta(label, measured):
        nonlocal before
        now = send(STATS)
        actual = tuple(now[k] - before[k] for k in fields)
        check(actual == (1, *measured) and min(measured) > 0, f"{label}: usage mismatch {actual} / {measured}")
        check(now["engine_verified"] and now["engine_link"] == "unix" and bool(now["shared_mode"]) == shared,
              "sharing protections changed")
        print(label, now["inference_backend"], "delta", actual, flush=True)
        before = now

    expected = "strata-glimmer" if mode in ("auto", "tool") else "llama.cpp"
    if mode in QWEN:
        expected = "strata-qwen"
    print("ready", {k:before[k] for k in ("inference_backend","engine_verified","engine_link","shared_mode",
          "ctx_size","model","quant","kv_cache_k","kv_cache_v")}, flush=True)
    check(before["inference_backend"] == expected and before["engine_verified"] and
          before["engine_link"] == "unix" and bool(before["shared_mode"]) == shared, "unexpected engine or transport")
    check(before["model"] == model and before["quant"] == quant and before["ctx_size"] == 8192,
          "identity mismatch")
    simple = dict(model=model, messages=SAMPLE, temperature=0, max_tokens=16,
                  chat_template_kwargs={"reasoning_effort": "low"})
    send(CHAT, simple, auth=False, want=401)
    raw = send("/idletoken/v1/tokenize", {"text": "One short metering sample."})["tokens"]
    check(raw > 0, "tokenization failed")
    check(all(send(STATS)[k] == before[k] for k in fields), "authentication or tokenizer changed usage")
    if mode in QWEN:
        simple.update(max_tokens=32, chat_template_kwargs={"enable_thinking": False})
        send(CHAT, simple | {"tool_choice": "required"}, want=400)
        check(all(send(STATS)[k] == before[k] for k in fields), "rejected request changed usage")
    if shared:
        delta("agent", platform_job(app, root, env, sock, tool=mode == "tool", model=model, quant=quant))
    if mode in QWEN:
        for stream in (False, True):
            result = send(CHAT, simple | {"stream": stream})
            if not stream:
                check(result["choices"][0]["message"]["content"].strip() == "7", "unexpected answer")
            u = result["usage"]
            delta("stream" if stream else "chat", (u["prompt_tokens"], u["completion_tokens"]))
            check(before["inference_backend"] == expected and before["engine_restarts"] == 0,
                  "unexpected Qwen backend or restart")
        print("PASS", mode, "raw_tokens", raw, flush=True)
        return
    check(before["inference_backend"] == ("llama.cpp" if mode == "tool" else expected),
          "unexpected shared request backend")
    if mode == "auto":
        u = send(CHAT, simple | {"stream": True})["usage"]
        delta("stream", (u["prompt_tokens"], u["completion_tokens"]))
        check(before["inference_backend"] == expected, "ordinary request fell back")
        body = simple | {"messages": [{"role": "user", "content": 'Return {"answer":7} as JSON.'}],
                         "response_format": {"type": "json_object"}, "max_tokens": 128}
        answer = send(CHAT, body)
        check(json.loads(answer["choices"][0]["message"]["content"]) == {"answer": 7}, "invalid JSON answer")
        label = "json-fallback"
    else:
        answer = send(CHAT, simple)
        label = "baseline"
    u = answer["usage"]
    delta(label, (u["prompt_tokens"], u["completion_tokens"]))
    check(before["inference_backend"] == "llama.cpp" and before["engine_restarts"] == 0,
          "planned switch reported as crash or did not complete")
    check(raw == send("/idletoken/v1/tokenize", {"text": "One short metering sample."})["tokens"],
          "tokenizer count changed")
    print("PASS", mode, "raw_tokens", raw, flush=True)


def run(app, model, root, mode):
    env = clean_env(root)
    sock = root / ".idletoken" / "coord-api.sock"
    api_port, engine_port = port(), port()
    cmd = [app / "idletoken-coord.exe", "--bind", "127.0.0.1:" + str(port()),
           "--llama-server-bin", app / "idletoken-server.exe", "--llama-gguf", model,
           "--llama-port", str(engine_port), "--http", "--api-bind", "127.0.0.1:" + str(api_port),
           "--ctx-size", "8192", "--max-decode", "256"]
    if mode != "q38":
        cmd += ["--shared", "--api-unix", sock]
    if mode in QWEN:
        cmd += ["--strata-qwen", QWEN[mode][0]]
    elif mode != "llama":
        worker = (app if mode in ("auto", "tool") else root) / "strata-glimmer" / "strata-glimmer.exe"
        cmd += ["--strata-bin", worker]
    with owned(cmd, env, root, "coordinate.log") as proc:
        exercise(app, root, env, sock, api_port, proc, mode)


@contextlib.contextmanager
def temporary_profile():
    # Windows can still hold coord-admission.key.lock briefly after the
    # coordinator exits. Retry only removal of this test's own directory.
    profile = tempfile.TemporaryDirectory(prefix="idle-smoke-")
    try:
        yield Path(profile.name)
    finally:
        deadline = time.monotonic() + 5.0
        while True:
            try:
                profile.cleanup()
                break
            except OSError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33, 145) or time.monotonic() >= deadline:
                    raise
                time.sleep(.1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("app", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--mode", choices=("auto", "absent", "llama", "tool", *QWEN), default="auto")
    args = parser.parse_args()
    with temporary_profile() as root:
        run(args.app.resolve(strict=True), args.model.resolve(strict=True), root, args.mode)
