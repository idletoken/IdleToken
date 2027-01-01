#!/usr/bin/env python3
"""Offline loopback smoke for a local coordinator using the synthetic CPU backend."""
import argparse
from contextlib import ExitStack, closing
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures/backend-v2"))
from stage import native_target, stage

WEIGHTS = b"synthetic model data"
LOOPBACK = "127.0.0.1"
BAD_READY = ["start-failure", "wrong-window", "wrong-target", "wrong-config",
             "wrong-pid", "wrong-features", "wrong-limit"]
BAD_PLAN = ["stale-fingerprint", "over-cap", "legacy-cc", "absent-device"]


def check(result, details):
    if not result:
        raise AssertionError(details)


def wait_for_windows_adapter(cleanup, pid, timeout_ms=5000):
    """Keep a wait-only handle while the coordinator still owns the adapter."""
    import _winapi

    check(type(pid) is int and 0 < pid <= 0xffffffff, "invalid fixture PID")
    handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
    cleanup.callback(_winapi.CloseHandle, handle)
    check(_winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT, "fixture exited early")

    def wait():
        if _winapi.WaitForSingleObject(handle, timeout_ms) != _winapi.WAIT_OBJECT_0:
            raise TimeoutError("The synthetic adapter survived coordinator shutdown")

    cleanup.callback(wait)


def exchange(port, path, body=None, headers=None):
    with closing(HTTPConnection(LOOPBACK, port, timeout=5)) as conn:
        if body is None:
            conn.request("GET", path, headers=headers or {})
        else:
            conn.request("POST", path, json.dumps(body),
                         {"Content-Type": "application/json", **(headers or {})})
        response = conn.getresponse()
        return response.status, response.read(65536)


def verify_api(port, pid, token, instance, req):
    status, data = exchange(port, "/idletoken/v1/stats")
    check(status == 200, (status, data))
    got = json.loads(data)
    expected = dict(model=req["model"], quant=req["quant"], ctx_size=req["ctx"],
                    instance_id=instance, package_key=req["key"], pid=pid, api_port=port,
                    engine_state="ready", features=["text"], vision=False)
    check(all(got.get(k) == v for k, v in expected.items()), (got, expected))
    body = dict(model=req["model"], max_tokens=8, messages=[dict(role="user", content="test")])
    for path, header, anth in [
        ("/v1/chat/completions", {"Authorization": "Bearer " + token}, False),
        ("/apps/openai/v1/chat/completions", {"Authorization": "Bearer " + token}, False),
        ("/v1/messages", {"x-api-key": token}, True),
        ("/apps/claude-code/v1/messages", {"x-api-key": token}, True)
    ]:
        check(exchange(port, path, body)[0] == 401, ("unauthorized", path))
        check(exchange(port, path, body, dict(header, Origin="null"))[0] == 403,
              ("browser", path))
        status, data = exchange(port, path, body, header)
        check(status == 200, (path, status, data))
        reply = json.loads(data)
        value = reply["content"][0]["text"] if anth else reply["choices"][0]["message"]["content"]
        check(value == "OK", reply)
        status, data = exchange(port, path, dict(body, stream=True), header)
        check(status == 200 and b"OK" in data and (b"message_stop" if anth else b"[DONE]") in data,
              (path, status, data))


def coordinator_case(coord, root, fault, ctx, *, token_enabled=True, verify=None, lifetime=None,
                     max_decode=4096, check_arguments=None):
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "SYSTEMROOT", "WINDIR") if k in os.environ}
    target = native_target()
    component = "ext_a" if fault == "none" else "ext_b"
    key = "fixture-" + component[-1]
    pack = root / "runtime"
    env.update(HOME=str(root), TMPDIR=str(root), TEMP=str(root), TMP=str(root),
               USERPROFILE=str(root), LOCALAPPDATA=str(root), APPDATA=str(root),
               IDLETOKEN_FORCE_NO_NVML="1", IDLETOKEN_DISTRIBUTION_OFFLINE="1",
               IDLETOKEN_COMPONENT=component, IDLETOKEN_COMPONENT_ROOT=str(pack),
               IDLETOKEN_PROFILE=key)
    probe = subprocess.run([coord, "--probe-json"], cwd=root, env=env, capture_output=True, timeout=10)
    check(probe.returncode in (0, 2), probe.stderr)
    snapshot = json.loads(probe.stdout)
    inv = snapshot["inventory"]
    cpu = next(t for t in inv["devices"] if t["kind"] == "cpu")
    check(inv["schema"] == 2 and cpu["api"] == "cpu" and cpu["memoryPool"] == "host", inv)
    stage(target, pack, component, component[-1].upper(),
          fault if fault in BAD_READY else "none", inv["abi"])
    program = pack / "native" / ("idletoken-" + component + (".exe" if os.name == "nt" else ""))
    entry = pack / "adapter/serve_local.py"
    weights = root / "fixture.strata"
    weights.write_bytes(WEIGHTS)
    request = dict(api=2, operation="plan", engine="fixture", component=component,
                   key=key, model="qwen4-35b-a3b", quant="Q4", ctx=ctx, features=["text"], parameters=None,
                   installed=False, programSha256=sha256(program.read_bytes()).hexdigest(),
                   catalogId=sha256(b"test-index").hexdigest(), packageSha256=sha256(WEIGHTS).hexdigest(),
                   targetId=cpu["targetId"], deviceFingerprint=inv["fingerprint"], target=cpu,
                   host=dict(os=snapshot["os"], arch=inv["arch"], abi=inv["abi"], isa=inv["isa"],
                             cpuCount=snapshot["cpu_count"], ramTotal=snapshot["ram_total"],
                             ramUsable=snapshot["ram_usable"], modelVolumeAvailable=shutil.disk_usage(root).free),
                   maxVramMb=0, maxRamMb=512)

    def plan(req):
        env["IDLETOKEN_LOCAL_REQUEST"] = json.dumps(req)
        run = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", entry, "--plan-v2", root],
                             cwd=root, env=env, capture_output=True, timeout=10)
        check(run.returncode == 0, run.stderr)
        row, = json.loads(run.stdout)
        return row

    reviewed = plan(dict(request, installed=True, operation="review"))
    check(reviewed["status"] == "estimated" and reviewed["effectiveContext"] == ctx
          and reviewed["buildSha256"] == request["programSha256"] and reviewed["gpuBytes"] is None
          and reviewed["limitsEnforced"] is True and reviewed["ramBytes"] == 67108864, reviewed)
    if fault == "none":
        check(plan(dict(request, maxRamMb=63))["status"] == "blocked", "host cap")
        check(plan(request) == dict(reviewed, installed=False), "preflight and full review differ")
    request.update(operation="start", installed=True, configurationSha256=reviewed["configurationSha256"])
    token = secrets.token_hex(24) if token_enabled else ""
    instance = secrets.token_hex(16)
    env.update(IDLETOKEN_LOCAL_REQUEST=json.dumps(request), IDLETOKEN_API_TOKEN=token,
               IDLETOKEN_INSTANCE=instance, IDLETOKEN_LOCAL_TRIAL="1")
    with socket.socket() as a, socket.socket() as b:
        a.bind((LOOPBACK, 0))
        b.bind((LOOPBACK, 0))
        port, private = a.getsockname()[1], b.getsockname()[1]
    fingerprint = "0" * 64 if fault == "stale-fingerprint" else inv["fingerprint"]
    selected = "cpu999" if fault == "absent-device" else request["targetId"]
    args = [coord, "--local-shape", "native,409600", "--local-package", key,
            "--local-entry", entry, "--engine-bin", sys.executable, "--model", weights,
            "--model-id", request["model"], "--quant", request["quant"], "--engine-port", str(private),
            "--http", "--api-bind", f"{LOOPBACK}:{port}", "--ctx-size", str(ctx), "--max-decode", str(max_decode),
            "--max-vram-mb", "0", "--max-ram-mb", "63" if fault == "over-cap" else "512",
            "--local-target", f"{selected},{fingerprint},0,0,{reviewed['ramBytes']}",
            "--local-program-sha256", request["programSha256"],
            "--local-config-sha256", request["configurationSha256"]]
    if fault == "legacy-cc":
        args.extend(["--local-cc", "0"])
    if check_arguments is not None:
        args = check_arguments(args, env, root)
    if lifetime is not None:
        return lifetime(args, env, entry, port, private)
    # Windows closes the coordinator's job asynchronously. Wait for the actual
    # adapter to release its working directory before TemporaryDirectory runs.
    with ExitStack() as cleanup, (root / "coord.log").open("w") as out:
        p = subprocess.Popen(args, cwd=root, env=env, stdout=out, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 15
            while p.poll() is None and time.monotonic() < deadline:
                with socket.socket() as s:
                    s.settimeout(.15)
                    if s.connect_ex((LOOPBACK, port)) == 0:
                        check(fault == "none", f"Public API opened for fault {fault}")
                        if os.name == "nt":
                            status, raw = exchange(private, "/ready")
                            receipt = json.loads(raw)
                            check(status == 200 and receipt["status"] == "ok" and
                                  all(receipt[k] == request[k] for k in
                                      ("key", "targetId", "configurationSha256", "programSha256")),
                                  "wrong synthetic adapter")
                            wait_for_windows_adapter(cleanup, receipt["pid"])
                        (verify or verify_api)(port, p.pid, token, instance, request)
                        return
                time.sleep(.03)
            check(fault != "none" and p.poll() not in (None, 0), (fault, p.poll()))
            if fault in BAD_PLAN:
                check(p.returncode == 3 and "[DEVICE_CHANGED]" in (root / "coord.log").read_text(),
                      (fault, p.returncode))
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(8)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("coordinator", type=Path)
    parser.add_argument("--ctx", type=int, choices=[32768, 409600], default=409600)
    parser.add_argument("--fault", choices=["none"] + BAD_READY + BAD_PLAN, action="append")
    args = parser.parse_args()
    for fault in args.fault or (["none"] + BAD_READY + BAD_PLAN):
        with tempfile.TemporaryDirectory(prefix="it-v2-") as tmp:
            root = Path(tmp).resolve()
            try:
                coordinator_case(args.coordinator.resolve(), root, fault, args.ctx)
            except Exception:
                for log in root.rglob("*.log"):
                    print(log.name, log.read_bytes()[-3000:].decode("utf8", "replace"), file=sys.stderr)
                raise
            print(f"ok synthetic cpu {args.ctx} {fault}", flush=True)


if __name__ == "__main__":
    main()
