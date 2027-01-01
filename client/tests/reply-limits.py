#!/usr/bin/env python3
"""Check the actual local HTTP host and a disposable, synthetic CPU adapter."""
from contextlib import ExitStack, closing
from http.client import HTTPConnection
from pathlib import Path
import argparse
import json
import os
import runpy
import subprocess
import sys
import tempfile
import time


fixture = runpy.run_path(str(Path(__file__).with_name("backend-v2-host.py")))
check = fixture["check"]
sentinel = "IDLETOKEN_SYNTHETIC_BACKEND_TEST_ONLY_LIMIT"
paths = ("/v1/chat/completions", "/apps/openai/v1/chat/completions",
         "/v1/messages", "/apps/claude-code/v1/messages")


def launch(args, env, root):
    def run(argv):
        return subprocess.run(argv, env=env, cwd=root, capture_output=True, timeout=5,
                              stdin=subprocess.DEVNULL)

    refused = 0
    for flag in ("--max-vram-mb", "--max-ram-mb"):
        for a, b in (("0", "73"), ("73", "0")):
            probe = run([args[0], "--probe-json", flag, a, flag, b])
            check(probe.returncode == 2 and not probe.stdout, ("duplicate probe", flag))
            refused += 1
    valid = run([args[0], "--probe-json", "--max-ram-mb", "64", "--max-vram-mb", "0"])
    check(valid.returncode in (0, 2) and json.loads(valid.stdout)["ram_usable"] <= 64 << 20, "probe")

    # Validate the real process flags for the same package used below.
    # A trailing zero or repeated identity must never override an earlier one.
    for flag in ("--max-decode", "--max-vram-mb", "--max-ram-mb",
                 "--ctx-size", "--engine-port", "--api-bind",
                 "--local-package", "--local-target", "--local-program-sha256",
                 "--local-config-sha256", "--model-id", "--quant"):
        pos = args.index(flag) + 1
        for extra in ([flag, args[pos]], [flag, "0"]):
            duplicate = run([*args, *extra])
            check(duplicate.returncode == 2, ("duplicate option", flag, duplicate.returncode))
            refused += 1
    for flag in ("--max-decode", "--max-vram-mb", "--max-ram-mb", "--ctx-size", "--engine-port", "--api-bind"):
        pos = args.index(flag) + 1
        prefix = "127.0.0.1:" if flag == "--api-bind" else ""
        n = int(args[pos][len(prefix):])
        for invalid in ("", "abc", "-1", str(n) + ".0", "2147483648", str(2**32 + n)):
            bad = list(args)
            bad[pos] = prefix + invalid
            process = run(bad)
            check(process.returncode == 2, ("invalid option", flag, invalid, process.returncode))
            refused += 1
    print(f"PASS local launch and probe arguments, {refused} rejected", flush=True)
    # Reverse all option pairs for one positive run. A launch must bind the
    # same window, budgets, binary, model and configuration in either order.
    flags = list(args[1:])
    flags.remove("--http")
    pairs = list(zip(flags[::2], flags[1::2], strict=True))
    return [args[0], "--http", *(v for pair in reversed(pairs) for v in pair)]


def verify(cap, port, token, model):
    def stats():
        status, raw = fixture["exchange"](port, "/idletoken/v1/stats")
        check(status == 200, status)
        return json.loads(raw)["requests"]

    def request(path, stream, field, expected):
        anth = path.endswith("/messages")
        header = {"x-api-key": token} if anth else {"Authorization": "Bearer " + token}
        # A nested schema may describe its own field with the same name.
        data = dict(model=model, stream=stream, metadata={"max_tokens": 12},
                    messages=[dict(role="user", content=sentinel)])
        raw = json.dumps(data, separators=(",", ":"))
        if field:
            raw = raw[:-1] + "," + field + "}"
        with closing(HTTPConnection(fixture["LOOPBACK"], port, timeout=5)) as conn:
            conn.request("POST", path, raw, {"Content-Type": "application/json", **header})
            reply = conn.getresponse()
            content = reply.read(65536)
        case = (path, stream, cap, field, expected, reply.status)
        if expected == "reject":
            check(reply.status == 400 and json.loads(content)["error"]["type"] == "invalid_request_error", case)
            return
        check(reply.status == 200, case)
        if stream:
            check((b"message_stop" if anth else b"[DONE]") in content, case)
            events = [json.loads(line[6:]) for line in content.splitlines() if line.startswith(b"data: {")]
            if anth:
                value = "".join(event.get("delta", {}).get("text", "") for event in events)
            else:
                value = "".join(item["delta"].get("content", "")
                                for event in events for item in event.get("choices", []))
        else:
            data = json.loads(content)
            value = data["content"][0]["text"] if anth else data["choices"][0]["message"]["content"]
        check(value == "limit=" + str(expected), (*case, value))

    accepted = refused = 0
    for path in paths:
        anth = path.endswith("/messages")
        for stream in (False, True):
            normal = [
                ("", cap or "absent"),
                ('"max_tokens":11', 11),
                ('"max_tokens":2147483647', cap or 2147483647),
                (r'"max\u005ftokens": 111', cap or 111),
                *[(f'"max_tokens":{v}', cap or ("absent" if anth else 0)) for v in ["0", "-1", "null"]],
            ]
            if not anth:
                normal += [(' "max_completion_tokens" : 9 ', 9),
                           (r'"max_completion\u005ftokens":99', cap or 99)]
            for field, expected in normal:
                request(path, stream, field, expected)
                accepted += 1
            invalid = [
                '"max_tokens":1,"max_tokens":2',
                r'"max_tokens":1,"max\u005ftokens":1',
                '"max_completion_tokens":1,"max_tokens":1',
                '"max_tokens":1,"max_completion_tokens":2',
                '"max_completion_tokens":1,"max_completion_tokens":2',
                '"n_predict":12', '"max_output_tokens":12', '"max_new_tokens":12',
                *[f'"max_tokens":{v}' for v in [
                    "-2", "true", "false", '"13"', "1.5", "1e2", "{}", "[]", "2147483648",
                    "9" * 128, "12x", "12,", "01",
                ]],
            ]
            if anth:
                invalid.append('"max_completion_tokens":15')
            # A successful response can reach the client just before the
            # worker commits its usage. Require the exact accepted count
            # before testing refusals. Never wait through an overcount.
            deadline = time.monotonic() + 2
            before = stats()
            while before < accepted and time.monotonic() < deadline:
                time.sleep(.01)
                before = stats()
            check(before == accepted, ("accepted usage mismatch", path, stream, cap, accepted, before))
            for field in invalid:
                request(path, stream, field, "reject")
                refused += 1
            after = stats()
            check(after == before, ("a refused request reached generation", path, stream, cap, before, after))
    print(f"PASS local reply ceiling {cap}, {accepted} accepted, {refused} rejected before generation", flush=True)


def windows_cleanup_test():
    # A live child holds its working directory. Cleanup must fail if it outlives
    # the deadline, then succeed once that same child actually exits.
    with tempfile.TemporaryDirectory(prefix="it-wait-") as tmp:
        child = subprocess.Popen([sys.executable, "-IBS", "-c", "import sys; sys.stdin.buffer.read(1)"],
                                 cwd=tmp, stdin=subprocess.PIPE)
        try:
            try:
                with ExitStack() as cleanup:
                    fixture["wait_for_windows_adapter"](cleanup, child.pid, 20)
            except TimeoutError:
                check(child.poll() is None, "unexpected test child exit")
            else:
                raise AssertionError("live child accepted as stopped")
            with ExitStack() as cleanup:
                fixture["wait_for_windows_adapter"](cleanup, child.pid)
                child.stdin.close()
            check(child.poll() == 0, "child exit not confirmed")
        finally:
            child.stdin.close()
            if child.poll() is None:
                child.kill()
            child.wait(5)
    check(not Path(tmp).exists(), "leftover test directory")
    print("PASS Windows adapter exit wait and timeout", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("coordinator", type=Path)
    args = parser.parse_args()
    if os.name == "nt":
        windows_cleanup_test()
    for cap in (73, 0):
        with tempfile.TemporaryDirectory(prefix="it-reply-") as tmp:
            def observe(port, _pid, token, _instance, req):
                verify(cap, port, token, req["model"])

            fixture["coordinator_case"](args.coordinator.resolve(), Path(tmp).resolve(), "none",
                                        32768, max_decode=cap, verify=observe,
                                        check_arguments=launch if cap else None)


if __name__ == "__main__":
    main()
