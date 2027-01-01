#!/usr/bin/env python3
"""Exercise abrupt parent loss with the same synthetic CPU backend and no model."""
from pathlib import Path
import argparse
import os
import runpy
import socket
import subprocess
import sys
import tempfile
import time

coordinator_case = runpy.run_path(str(Path(__file__).with_name("backend-v2-host.py")))["coordinator_case"]

# Keep the coordinator as a direct child of this subprocess, as in the desktop.
PARENT = """
import subprocess, sys, os, time
env = dict(os.environ, IDLETOKEN_DIE_WITH_PARENT="1", IDLETOKEN_PARENT_PID=str(os.getpid()))
p = subprocess.Popen(sys.argv[1:], env=env, stdin=subprocess.PIPE)
command = sys.stdin.buffer.read(1)
if command == b'k':
    p.kill()
elif command == b'f':
    try:
        sys.exit(0 if p.wait(timeout=7) != 0 else 6)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        sys.exit(7)
elif command == b's':
    p.stdin.write(b'service-stop-')
    p.stdin.flush()
    time.sleep(.15)
    if p.poll() is not None:
        sys.exit(3)
    p.stdin.write(b'v1\\n')
    p.stdin.flush()
    try:
        sys.exit(0 if p.wait(timeout=7) == 0 else 4)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        sys.exit(5)
elif command == b't' or not command:
    p.terminate()
sys.exit(0 if p.wait(timeout=10) is not None else 2)
"""
# A subprocess which deliberately ignores soft termination to model a blocked
# native loader. The fixture has a hard lifetime independent of the host.
BLOCKED = """
import signal, socket, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    sock.listen()
    Path(sys.argv[1]).write_text(str(sock.getsockname()[1]))
    sock.settimeout(.25)
    end = time.monotonic() + 20
    while time.monotonic() < end:
        try:
            sock.accept()[0].close()
        except socket.timeout:
            pass
"""


def listening(port):
    with socket.socket() as client:
        client.settimeout(.2)
        return client.connect_ex(("127.0.0.1", port)) == 0


def wait_for(test, what, seconds=8):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if test():
            return
        time.sleep(.05)
    raise AssertionError(what)


def lifetime(root, phase, stop, controls=None):
    def execute(args, env, entry, api, adapter):
        marker = root / "worker-port"
        adapter_marker = root / "adapter-port"
        fail = root / "stop-adapter"
        # This copy lives only in the synthetic backend's temporary test tree.
        # A real host accepts no such script from a model or UI argument.
        script = entry.read_text(encoding="utf-8")
        check = """
if "--start-v2" in sys.argv:
    import socket
    sentinel = socket.socket()
    sentinel.bind(("127.0.0.1", 0))
    sentinel.listen()
    Path(%r).write_text(str(sentinel.getsockname()[1]))
    def accept():
        while True:
            sentinel.accept()[0].close()
    threading.Thread(target=accept, daemon=True).start()
    threading.Timer(20, lambda: os._exit(1)).start()
    def watch():
        while not Path(%r).exists():
            time.sleep(.03)
        os._exit(70)
    threading.Thread(target=watch, daemon=True).start()
    subprocess.Popen([sys.executable, "-I", "-B", "-c", %r, %r])
    if %r:
        time.sleep(15)
""" % (str(adapter_marker), str(fail), BLOCKED, str(marker), phase == "preheat")
        entry.write_text(script.replace('if __name__ == "__main__":', check + '\nif __name__ == "__main__":'),
                         encoding="utf-8")
        if stop == "pipe":
            env.update(IDLETOKEN_DESKTOP_CONTROL="1", **(controls or {}))
        parent = subprocess.Popen([sys.executable, "-I", "-B", "-c", PARENT, *args],
                                  cwd=root, env=env, stdin=subprocess.PIPE)
        try:
            wait_for(lambda: marker.is_file() and marker.stat().st_size, "no native child")
            worker = int(marker.read_text())
            sentinel = int(adapter_marker.read_text())
            if phase == "ready":
                wait_for(lambda: listening(adapter) and listening(api), "no loopback service")
            elif listening(api):
                raise AssertionError("public API available during preheat")
            if not listening(worker) or not listening(sentinel) or parent.poll() is not None:
                raise AssertionError("fixture did not start")
            if stop == "parent":
                parent.kill()
            else:
                if stop == "adapter":
                    fail.touch()
                parent.stdin.write({"coord": b"k", "terminate": b"t", "pipe": b"s", "adapter": b"f"}[stop])
                parent.stdin.flush()
            parent.wait(timeout=10)
            if stop in ("pipe", "adapter") and parent.returncode:
                raise AssertionError(f"supervised {stop} stop failed ({parent.returncode})")
            wait_for(lambda: not any(listening(p) for p in (worker, sentinel, adapter, api)),
                     "orphaned subprocess after " + stop)
        finally:
            parent.stdin.close()
            if parent.poll() is None:
                parent.wait(timeout=12)
    return execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coordinator", type=Path)
    parser.add_argument("--control", action="store_true", help="Also verify the inherited shutdown pipe")
    opts = parser.parse_args()
    for phase in ("preheat", "ready"):
        modes = ["coord", "parent", "terminate", "adapter"]
        if opts.control and phase == "ready":
            modes.append("pipe")
        for stop in modes:
            with tempfile.TemporaryDirectory(prefix="local-tree-") as tmp:
                root = Path(tmp).resolve()
                coordinator_case(opts.coordinator.resolve(), root, "none", 32768,
                                 lifetime=lifetime(root, phase, stop))
                print(f"ok local process cleanup {phase} {stop}", flush=True)


if __name__ == "__main__":
    main()
