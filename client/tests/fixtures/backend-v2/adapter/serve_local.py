"""IDLETOKEN_SYNTHETIC_BACKEND_TEST_ONLY. No AI inference or external I/O."""
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

TEST = "IDLETOKEN_SYNTHETIC_BACKEND_TEST_ONLY"
WEIGHTS = b"synthetic model data"
ROOT = Path(__file__).resolve().parents[1]
SLOT = threading.Lock()


def encode(obj):
    return json.dumps(obj, separators=(",", ":")).encode()


def require(valid):
    if not valid:
        raise ValueError("Invalid synthetic host request")


def native(req, execute=False):
    component = req["component"]
    require(re.fullmatch(r"ext_[a-z][a-z0-9_]{0,39}", component))
    file = ROOT / "native" / ("idletoken-" + component + (".exe" if os.name == "nt" else ""))
    require(not file.is_symlink() and sha256(file.read_bytes()).hexdigest() == req["programSha256"])
    command = [str(file), "--execute" if execute else "--plan",
               str(req["ctx"]), str(req["maxVramMb"]), str(req["maxRamMb"])]
    proof = json.loads(subprocess.run(command, input=WEIGHTS if execute else b"",
                                      stdout=subprocess.PIPE, timeout=10, check=True).stdout)
    require(proof["test"] == TEST and proof["threads"] == 1 and proof["ctx"] == req["ctx"]
            and proof["maxVramMb"] == req["maxVramMb"] and proof["maxRamMb"] == req["maxRamMb"])
    return proof


def checked_request():
    req = json.loads(os.environ["IDLETOKEN_LOCAL_REQUEST"])
    require(os.environ["IDLETOKEN_DISTRIBUTION_OFFLINE"] == "1"
            and os.environ["IDLETOKEN_COMPONENT"] == req["component"]
            and os.environ["IDLETOKEN_PROFILE"] == req["key"]
            and Path(os.environ["IDLETOKEN_COMPONENT_ROOT"]).resolve() == ROOT
            and "IDLETOKEN_API_TOKEN" not in os.environ and "cc" not in req
            and req["api"] == 2 and req["engine"] == "fixture"
            and req["targetId"] == req["target"]["targetId"] == "cpu0"
            and req["target"]["kind"] == req["target"]["api"] == "cpu"
            and req["features"] == (["text", "tools"] if req["component"] in
                                    ("ext_crash", "ext_used") else ["text"])
            and req["host"]["cpuCount"] >= 1)
    for name in ["packageSha256", "deviceFingerprint", "programSha256", "catalogId"]:
        require(re.fullmatch("[0-9a-f]{64}", req[name]))
    return req


def response(req, proof):
    identity = ["api", "key", "model", "quant", "ctx", "features", "deviceFingerprint", "targetId",
                "packageSha256", "programSha256", "maxVramMb", "maxRamMb"]
    config = sha256(encode([req[key] for key in identity]
                           + [req.get("parameters"), proof["revision"], proof["threads"]])).hexdigest()
    fits = proof["fits"] and proof["ramBytes"] <= req["target"]["usableBytes"]
    return dict(api=2, key=req["key"], kind="cpu", targetId=req["targetId"],
                deviceFingerprint=req["deviceFingerprint"], buildSha256=req["programSha256"],
                packageSha256=req["packageSha256"], features=req["features"], installed=req["installed"],
                status="estimated" if fits else "blocked", reason="NATIVE_FITS" if fits else "RESOURCE_LIMIT",
                effectiveContext=proof["ctx"], effectiveQuant=req["quant"], effectiveParameters=req.get("parameters"),
                maxVramMb=proof["maxVramMb"], maxRamMb=proof["maxRamMb"], limitsEnforced=True,
                configurationSha256=config, threads=proof["threads"],
                placementSha256=sha256(encode([config, proof["threads"], proof["ramBytes"]])).hexdigest(),
                gpuBytes=None, ramBytes=proof["ramBytes"], ssdBytes=0)


class Service(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, obj):
        data = encode(obj)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if "Origin" in self.headers:
            self.send_error(403)
        elif self.path == "/ready":
            self.reply(self.server.receipt)
        elif self.path == "/health":
            self.reply({"status": "ok"})
        elif self.path == "/props":
            tools = "tools" in self.server.receipt["features"]
            self.reply({"default_generation_settings": {"n_ctx": self.server.receipt["ctx"]},
                        "chat_template_caps": {"supports_tools": tools, "supports_tool_calls": tools},
                        "modalities": {"vision": False}})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/tokenize") or "Origin" in self.headers:
            return self.send_error(403)
        try:
            length = int(self.headers["Content-Length"])
            require(0 < length <= 65536)
            wire = self.rfile.read(length)
            body = json.loads(wire)
            require(isinstance(body, dict))
            if body.get("tools"):
                # The only additional request shape used by the crash test.
                # No function is executed, even for this synthetic declaration.
                require("tools" in self.server.req["features"] and len(body["tools"]) == 1
                        and body["tools"][0]["function"]["name"] == "noop_fixture")
        except (ValueError, TypeError):
            return self.send_error(400)
        if self.path == "/tokenize":
            return self.reply({"tokens": [1]})
        with SLOT:
            proof = native(self.server.req, execute=True)
            # A completed user request must never be retried. Exit while
            # idle without telling either the coordinator or the WebView.
            if proof["fault"] == "exit-after-reply":
                threading.Timer(1.5, lambda: os._exit(17)).start()
            common = dict(model=self.server.req["model"], id="chatcmpl-fixture", created=1)
            message = dict(role="assistant", content=proof["result"])
            if body.get("messages") == [{"role":"user", "content":TEST + "_LIMIT"}]:
                # Report only the output limit observed at the engine, including
                # whether duplicate keys made it through the coordinator.
                keys = {"max_tokens", "max_completion_tokens", "max_output_tokens", "n_predict"}
                fields = [(k, v) for k, v in json.loads(wire, object_pairs_hook=list) if k in keys]
                label = "invalid" if fields else "absent"
                if len(fields) == 1 and fields[0][0] == "max_tokens" and type(fields[0][1]) is int:
                    label = str(fields[0][1])
                message["content"] = "limit=" + label
            usage = dict(prompt_tokens=1, completion_tokens=1, total_tokens=2,
                         prompt_tokens_details={"cached_tokens": 0})
            if not body.get("stream"):
                return self.reply(dict(**common, object="chat.completion", usage=usage,
                                       choices=[dict(index=0, message=message, finish_reason="stop")]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = dict(**common, object="chat.completion.chunk")
            try:
                for delta, reason in [(message, None), ({}, "stop")]:
                    if reason:
                        chunk["usage"] = usage
                    data = dict(**chunk, choices=[dict(index=0, delta=delta, finish_reason=reason)])
                    self.wfile.write(b"data: " + encode(data) + b"\n\n")
                    self.wfile.flush()
                    if not reason and proof["fault"] == "slow-stream":
                        time.sleep(1)
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                self.close_connection = True


def main():
    req = checked_request()
    proof = native(req)
    fault = proof["fault"]
    row = response(req, proof)
    if sys.argv[1] == "--plan-v2":
        require(len(sys.argv) == 3 and req["operation"] in ("plan", "review"))
        if req["operation"] == "review":
            require(req["installed"] is True)
        if fault == "plan-timeout":
            time.sleep(90)
        print(encode([row]).decode())
        return
    require(len(sys.argv) == 4 and sys.argv[1] == "--start-v2" and req["operation"] == "start"
            and row["status"] == "estimated" and req["installed"] is True
            and req["configurationSha256"] == row["configurationSha256"])
    path = Path(sys.argv[2])
    require(path.is_absolute() and not path.is_symlink() and path.is_file()
            and path.stat().st_size == len(WEIGHTS) and path.read_bytes() == WEIGHTS)
    require(native(req, execute=True)["result"] == "OK")
    if fault == "slow-start":
        time.sleep(6)
    receipt = dict(status="ok", api=2, pid=os.getpid(), key=req["key"], model=req["model"],
                   quant=req["quant"], ctx=proof["ctx"], targetId=req["targetId"],
                   deviceFingerprint=req["deviceFingerprint"], features=req["features"],
                   maxVramMb=proof["maxVramMb"], maxRamMb=proof["maxRamMb"],
                   programSha256=req["programSha256"], configurationSha256=row["configurationSha256"])
    receipt.update({
        "wrong-window": {"ctx": req["ctx"] - 1}, "wrong-target": {"targetId": "unselected"},
        "wrong-config": {"configurationSha256": "0" * 64}, "wrong-limit": {"maxRamMb": 1},
        "wrong-pid": {"pid": os.getpid() + 1}, "wrong-features": {"features": ["text", "vision"]},
    }.get(fault, {}))
    port = int(sys.argv[3])
    require(1024 <= port <= 65535)
    with ThreadingHTTPServer(("127.0.0.1", port), Service) as server:
        server.req = req
        server.receipt = receipt
        server.serve_forever()


if __name__ == "__main__":
    main()
