#!/usr/bin/env python3
"""Check single-request segment receipts and cross-process restart exclusion."""
import argparse
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest


case = runpy.run_path(str(Path(__file__).with_name("backend-v2-host.py")))["coordinator_case"]
helpers = runpy.run_path(str(Path(__file__).with_name("test_local_lifetime.py")))
wait_for, listening = helpers["wait_for"], helpers["listening"]
sessions = runpy.run_path(str(Path(__file__).resolve().parents[1] / "local-engine" / "session_state.py"))


class SegmentEngine:
    """Model GEN, the first RESUME observation and synchronous STOP -> DONE."""
    batch = 0

    def __init__(self):
        self.proc = SimpleNamespace(poll=lambda: None)
        self.last = dict(prompt_tokens=3, generated=2, finish="cancel", reused=0)
        self.resume = self.calls = 0
        self.drain = lambda done: done

    def generate(self, ids, limit, sampling, cancel):
        self.calls += 1
        if self.resume is not None:
            self.reused = self.resume
        try:
            yield None  # heartbeat, never proof of a successful read
            yield 7
            yield 9
        except GeneratorExit:
            finish = "cancel"
            raise
        else:
            finish = "stop"
        finally:
            self.last = self.drain(dict(prompt_tokens=len(ids), generated=2,
                                       finish=finish, reused=self.resume))


class ColdSegments(unittest.TestCase):
    def setUp(self):
        self.engine = SegmentEngine()
        self.service = SimpleNamespace(engine=self.engine, loaded=lambda: True, fifo=threading.Lock(),
            status_lock=threading.Lock(), status={}, _clear_prompt_caches=lambda: None)
        self.gate = sessions["SessionBoundary"]("strata", lambda *_: 0)
        self.gate.last = self.gate.DIRTY
        self.gate.bank._command = lambda _, cmd: f"CACHE ITKV1 {cmd.split()[1]} 0 0"
        self.event = threading.Event()

    def request(self):
        return self.gate.generation(self.service, self.gate.LOCAL)

    def generate(self, *, size=3, event=None):
        return self.engine.generate(list(range(size)), 8, {}, self.event if event is None else event)

    def close_segment(self, size=3):
        source = self.generate(size=size)
        self.assertIsNone(next(source))
        self.assertEqual(next(source), 7)
        source.close()

    def rejected(self, **kw):
        calls = self.engine.calls
        with self.assertRaises(RuntimeError):
            list(self.generate(**kw))
        self.assertEqual(self.engine.calls, calls)

    def test_internal_stop_and_same_request_followup(self):
        with self.request():
            before = self.engine.last
            self.close_segment()
            self.assertFalse(sessions["_completed"](self.engine, before))
            self.assertIs(self.gate.last, self.gate.DIRTY)
            self.engine.resume = 4
            self.close_segment(5)
            self.engine.resume = 6
            self.assertEqual(list(self.generate(size=7)), [None, 7, 9])
        self.assertIs(self.gate.last, self.gate.LOCAL)
        self.assertEqual(self.gate.bank.serial, 1)

    def test_terminal_stop_on_close_requires_clear_event(self):
        # The parser closes on the actual EOS token too. A terminal DONE
        # is still valid then, unless this was an external cancellation.
        for cancelled in (False, True):
            with self.subTest(cancelled=cancelled):
                self.setUp()
                with self.request():
                    self.close_segment()
                    self.engine.resume = 4
                    self.engine.drain = lambda done: dict(done, finish="stop")
                    self.close_segment(5)
                    if cancelled:
                        self.event.set()
                self.assertIs(self.gate.last, self.gate.DIRTY if cancelled else self.gate.LOCAL)
                if not cancelled:
                    with self.request():
                        self.assertEqual(list(self.generate(size=5, event=threading.Event())), [None, 7, 9])
                    self.assertEqual(self.gate.bank.serial, 1)

    def test_drain_required_for_every_pass(self):
        for fault in (lambda done: self.engine.last, lambda done: {}, lambda done: None,
                      lambda done: dict(done, prompt_tokens=4), lambda done: dict(done, reused=1),
                      lambda done: dict(done, reused=False), lambda done: dict(done, generated=0),
                      lambda done: dict(done, generated=9), lambda done: dict(done, finish="error"),
                      lambda done: {k: v for k, v in done.items() if k != "reused"}):
            with self.subTest(fault=fault):
                self.setUp()
                self.engine.drain = fault
                with self.request():
                    self.close_segment()
                    self.rejected()
                self.assertIs(self.gate.last, self.gate.DIRTY)
        self.setUp()
        with self.request():
            self.close_segment()
            self.engine.drain = lambda done: dict(done, reused=1)
            with self.assertRaisesRegex(RuntimeError, "continuation receipt"):
                list(self.generate())
        self.assertIs(self.gate.last, self.gate.DIRTY)

    def test_missing_or_nonzero_resume_blocks_first_token(self):
        for resume in (None, 1, False):
            with self.subTest(resume=resume):
                self.setUp()
                self.engine.resume = resume
                with self.request():
                    source = self.generate()
                    self.assertIsNone(next(source))
                    with self.assertRaisesRegex(RuntimeError, "Unexpected native resume"):
                        next(source)
                self.assertIs(self.gate.last, self.gate.DIRTY)
                self.assertIsNone(self.gate.kind)

    def test_continuation_resume_cannot_exceed_either_prompt_or_prior_chain(self):
        # Previous GEN read three and generated two. Four can fit that
        # chain but cannot be reused by a new two-token prompt.
        for size, reused in ((2, 4), (9, 6)):
            with self.subTest(size=size, reused=reused):
                self.setUp()
                with self.request():
                    self.close_segment()
                    self.engine.resume = reused
                    source = self.generate(size=size)
                    self.assertIsNone(next(source))
                    with self.assertRaisesRegex(RuntimeError, "Unexpected native resume"):
                        next(source)
                self.assertIs(self.gate.last, self.gate.DIRTY)
                self.assertIsNone(self.gate.kind)

    def test_cancel_and_interruption_do_not_finish(self):
        for when in ("before", "heartbeat", "during", "between", "after", "no-followup"):
            with self.subTest(when=when):
                self.setUp()
                with self.request():
                    if when == "before":
                        self.event.set()
                    if when == "during":
                        self.engine.drain = lambda done: self.event.set() or done
                    if when == "heartbeat":
                        gen = self.generate()
                        self.assertIsNone(next(gen))
                        gen.close()
                    else:
                        self.close_segment()
                    if when == "between":
                        self.event.set()
                    if when == "after":
                        list(self.generate())
                        self.event.set()
                    elif when != "no-followup":
                        self.rejected()
                self.assertIs(self.gate.last, self.gate.DIRTY)
        self.setUp()
        with self.request():
            def interrupted(done):
                self.engine.last = done
                raise InterruptedError()
            self.engine.drain = interrupted
            with self.assertRaises(InterruptedError):
                self.close_segment()
            self.rejected()
        self.assertIs(self.gate.last, self.gate.DIRTY)

    def test_receipt_cannot_cross_identity_or_native_sequence(self):
        for fault in ("event", "engine", "process", "dead", "tamper", "replacement", "batch", "counter"):
            with self.subTest(fault=fault):
                self.setUp()
                with self.request():
                    self.close_segment()
                    if fault == "engine":
                        self.service.engine = SegmentEngine()
                    if fault == "process":
                        self.engine.proc = SimpleNamespace(poll=lambda: None)
                    if fault == "dead":
                        self.engine.proc.poll = lambda: 0
                    if fault == "tamper":
                        self.engine.last["generated"] += 1
                    if fault == "replacement":
                        self.engine.last = self.engine.last.copy()
                    if fault == "batch":
                        self.engine.batch = 1
                    if fault == "counter":
                        self.engine.last["reused"] = False
                    self.rejected(event=threading.Event() if fault == "event" else self.event)
                self.assertIs(self.gate.last, self.gate.DIRTY)

    def test_unsupported_call_cannot_issue_a_continuation(self):
        for fault in ("no-event", "keyword", "batch", "thread", "process", "overlap"):
            with self.subTest(fault=fault):
                self.setUp()
                with self.request():
                    if fault == "batch":
                        self.engine.batch = 1
                    if fault == "no-event":
                        segment = self.engine.generate([1, 2, 3], 8, {}, None)
                    elif fault == "keyword":
                        segment = self.engine.generate([1, 2, 3], 8, {}, cancel=self.event)
                    else:
                        segment = self.generate()
                    self.assertIsNone(next(segment))
                    self.assertEqual(next(segment), 7)
                    if fault == "overlap":
                        self.rejected()
                    if fault == "process":
                        self.engine.proc = SimpleNamespace(poll=lambda: None)
                    if fault == "thread":
                        thread = threading.Thread(target=segment.close)
                        thread.start()
                        thread.join(timeout=2)
                        self.assertFalse(thread.is_alive())
                    else:
                        segment.close()
                    if fault != "overlap":
                        self.rejected()
                self.assertIs(self.gate.last, self.gate.DIRTY)

    def test_old_iterators_and_new_request_require_their_own_proof(self):
        with self.request():
            early = self.generate()
            self.close_segment()
            with self.assertRaises(RuntimeError):
                next(early)
            late = self.generate()
        with self.assertRaises(RuntimeError):
            next(late)
        self.assertIs(self.gate.last, self.gate.DIRTY)
        self.engine.resume = 1
        with self.gate.generation(self.service, "different-owner"):
            with self.assertRaisesRegex(RuntimeError, "Unexpected native resume"):
                list(self.generate())
        self.assertIs(self.gate.last, self.gate.DIRTY)
        self.assertEqual(self.gate.bank.serial, 2)


def available(path):
    if os.name == "nt":
        # Python's CRT open() maps both sharing violations and denied access
        # to EACCES and can omit winerror. Probe the native handle directly.
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        acquire = kernel.CreateFileW
        acquire.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                            ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        acquire.restype = wintypes.HANDLE
        close = kernel.CloseHandle
        close.argtypes = [wintypes.HANDLE]
        close.restype = wintypes.BOOL
        # Match the coordinator's read/write, no sharing, OPEN_EXISTING and
        # FILE_FLAG_OPEN_REPARSE_POINT. Only ERROR_SHARING_VIOLATION is busy.
        handle = acquire(str(path), 0xC0000000, 0, None, 3, 0x00200000, None)
        if handle == wintypes.HANDLE(-1).value:
            error = ctypes.get_last_error()
            if error == 32:
                return False
            raise ctypes.WinError(error)
        if not close(handle):
            raise ctypes.WinError(ctypes.get_last_error())
        return True
    try:
        with path.open("r+b") as stream:
            if os.name == "posix":
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
    except BlockingIOError:
        return False


# The fixture writer models a process that cannot run Drop. The actual
# coordinator must independently exclude a second owner after writer death.
PARENT = """
from pathlib import Path
import os, signal, subprocess, sys
env = dict(os.environ, IDLETOKEN_DIE_WITH_PARENT="1", IDLETOKEN_PARENT_PID=str(os.getpid()))
writer = Path(env['IDLETOKEN_COORDINATOR_LOCK']).with_name('installation.lock').open('r+b')
if os.name == 'posix':
    import fcntl
    fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
p = subprocess.Popen(sys.argv[1:], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
print(p.pid, flush=True)
if sys.stdin.buffer.read(1) == b's':
    p.send_signal(signal.SIGSTOP)
    _, status = os.waitpid(p.pid, os.WUNTRACED)
    if not os.WIFSTOPPED(status):
        sys.exit(2)
    print(p.pid, flush=True)
    sys.stdin.buffer.read(1)
    if p.poll() is None:
        p.send_signal(signal.SIGCONT)
if p.poll() is None:
    p.terminate()
p.wait(timeout=8)
"""


def lease(root, identifier):
    folder = root / identifier / "installation-v1"
    folder.mkdir(mode=0o700, parents=True)
    path = folder / "coordinator.lock"
    path.touch(mode=0o600)
    return path


def check(root):
    def run(args, env, entry, api, adapter):
        active = lease(root, "ai.idletoken.local")
        independent = lease(root, "ai.idletoken.client")
        shared_models = lease(root, "model-locks-v1/0000000000000001-0000000000000002")
        segment = "0000000000000001-0000000000000003"
        nested = lease(root, "model-locks-v1/" + segment)
        writer = active.with_name("installation.lock")
        writer.touch(mode=0o600)
        if os.name == "nt":
            # An ACL or path failure must never be evidence of a live owner.
            test_file = root / "probe.lock"
            for expected in (2, 5):  # FILE_NOT_FOUND, ACCESS_DENIED
                if expected == 5:
                    test_file.touch()
                    test_file.chmod(0o400)
                try:
                    available(test_file)
                except OSError as error:
                    if error.winerror != expected:
                        raise
                else:
                    raise AssertionError("Unexpected lease result for a missing or read-only file")
                finally:
                    if expected == 5:
                        test_file.chmod(0o600)
                        test_file.unlink()
        original = active.stat().st_ino
        own_env = dict(env, IDLETOKEN_DIE_WITH_PARENT="1", IDLETOKEN_PARENT_PID=str(os.getpid()))

        def reject(path, model_lock=shared_models, **extra):
            attempt = subprocess.run(args, cwd=root, stdin=subprocess.DEVNULL, timeout=5,
                env=dict(own_env, IDLETOKEN_COORDINATOR_LOCK=str(path),
                         IDLETOKEN_MODEL_COORDINATOR_LOCK=str(model_lock), **extra), capture_output=True)
            if attempt.returncode == 0 or b"DEPLOYMENT_BUSY" not in attempt.stderr:
                raise AssertionError("Conflicting or invalid lease was not rejected before startup")

        reject(root / "missing" / "installation-v1" / "coordinator.lock")
        occupied = lease(root, "nonempty")
        occupied.write_bytes(b"preserve")
        reject(occupied)
        reject(active, occupied)
        if occupied.read_bytes() != b"preserve":
            raise AssertionError("Unexpected write to a nonempty file")
        if os.name == "posix":
            for ids in ["../other", segment + ",", "1"*33, segment + "," + segment, "0"*4352]:
                reject(active, IDLETOKEN_NESTED_MODEL_LOCKS=ids)
            unsafe = lease(root, "linked")
            unsafe.unlink()
            unsafe.symlink_to(independent)
            reject(unsafe)
            unsafe.unlink()
            os.link(independent, unsafe)
            reject(unsafe)
            unsafe.unlink()
            unsafe.touch(mode=0o600)
            unsafe.chmod(0o644)
            reject(unsafe)
        scoped = dict(env, IDLETOKEN_COORDINATOR_LOCK=str(active),
                      IDLETOKEN_MODEL_COORDINATOR_LOCK=str(shared_models))
        if os.name == "posix":
            scoped["IDLETOKEN_NESTED_MODEL_LOCKS"] = segment
        parent = subprocess.Popen([sys.executable, "-IB", "-c", PARENT, *args], cwd=root,
                                  env=scoped, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL)
        paused = None
        watcher = None
        try:
            wait_for(lambda: listening(adapter) and listening(api), "session failed to start")
            if available(active) or available(shared_models) or not available(independent):
                raise AssertionError("Lease failed to isolate the two application identifiers")
            if os.name == "posix" and available(writer):
                raise AssertionError("Missing desktop writer")
            reject(active)
            reject(independent)
            if os.name == "posix":
                if available(nested):
                    raise AssertionError("Missing lease for a nested model directory")
                reject(independent, nested)
            if not available(independent):
                raise AssertionError("Failed second lease retained first lease")
            if sys.platform == "darwin":
                # Keep the same child suspended during the exact restart
                # window. Linux PDEATHSIG and Windows jobs can kill a child
                # synchronously, so those systems test before and after.
                import select
                child = int(parent.stdout.readline())
                # Bind to this kernel process object before suspension.
                # The sandbox need not permit /bin/ps, and a reused PID
                # cannot clear the original object's NOTE_EXIT notification.
                watcher = select.kqueue()
                watch = select.kevent(child, filter=select.KQ_FILTER_PROC,
                    flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                    fflags=select.KQ_NOTE_EXIT)
                if watcher.control([watch], 1, 0):
                    raise AssertionError("Disposable child exited before suspension")
                parent.stdin.write(b"s")
                parent.stdin.flush()
                if not select.select([parent.stdout], [], [], 5)[0]:
                    raise AssertionError("Could not suspend test child")
                paused = int(parent.stdout.readline())
                if paused != child:
                    raise AssertionError("Unexpected suspended test process")
            parent.kill()
            parent.wait(timeout=5)
            if os.name == "posix" and not available(writer):
                raise AssertionError("Writer survived parent crash")
            if paused is not None:
                if available(active) or available(shared_models):
                    raise AssertionError("Coordinator lost ownership when desktop died")
                reject(active)
                reject(independent)
                reject(independent, nested)
        finally:
            if paused is not None:
                if not watcher.control(None, 1, 0):
                    os.kill(child, signal.SIGCONT)
            if watcher is not None:
                watcher.close()
            parent.stdin.close()
            parent.stdout.close()
            if parent.poll() is None:
                parent.wait(timeout=10)
        wait_for(lambda: available(active) and available(shared_models) and not listening(adapter) and not listening(api),
                 "Previous coordinator still owns the session")
        if not available(nested):
            raise AssertionError("Nested lease leaked after crash")
        if active.stat().st_ino != original or active.stat().st_size:
            raise AssertionError("Restart lock file changed")
        # No stale PID and no manual cleanup after abnormal exit.
        with subprocess.Popen(args, cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, env=dict(own_env, IDLETOKEN_COORDINATOR_LOCK=str(active),
                              IDLETOKEN_MODEL_COORDINATOR_LOCK=str(shared_models))) as restarted:
            try:
                wait_for(lambda: listening(api), "Recovery blocked by stale lock")
                if available(active) or available(shared_models):
                    raise AssertionError("Missing lease after restart")
            finally:
                if restarted.poll() is None:
                    restarted.terminate()
                try:
                    restarted.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    restarted.kill()
                    restarted.wait()
                    raise
        if not available(active) or not available(shared_models):
            raise AssertionError("Lock leaked after normal shutdown")
        print("PASS coordinator lease, independent directories, crash, conflict and restart",
              "suspended-window" if paused is not None else "before/after")
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coordinator", type=Path)
    binary = parser.parse_args().coordinator.resolve(strict=True)
    tests = unittest.defaultTestLoader.loadTestsFromTestCase(ColdSegments)
    if not unittest.TextTestRunner().run(tests).wasSuccessful():
        raise SystemExit(1)
    with tempfile.TemporaryDirectory(prefix="it-lease-") as tmp:
        path = Path(tmp).resolve()
        case(binary, path, "none", 32768, lifetime=check(path))
