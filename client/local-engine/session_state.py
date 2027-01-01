"""Single-slot session isolation and native launch checks, independent of transport."""
import contextlib
import _thread
import os
import threading
import time


def _completed(engine, previous):
    done = getattr(engine, "last", None)
    return (isinstance(done, dict) and done is not previous
            and done.get("finish") in ("stop", "length"))


class _ResetBusy(RuntimeError):
    """No reset started because the single slot is still in use."""


class NativeLifetime:
    """One approved service and native process, independent of its HTTP parent.

    Some upstream servers transparently start a new process on their next
    request. Recovery belongs to the deployment host. The only exception is
    our own bounded, serialized cold reset while discarding session state.
    """
    def __init__(self):
        self._lock = threading.RLock()
        self._failed = threading.Event()
        self._closing = threading.Event()
        self._service = self._engine = self._proc = self._guarded = None
        self._reloader = None
        self._deadline = 0.0

    def _bind(self, service):
        engine = service.engine
        proc = engine.proc
        if proc is None or proc.poll() is not None:
            raise RuntimeError("Native process unavailable")
        restart = getattr(engine, "restart", None)
        if callable(restart) and restart is not self._guarded:
            def guarded(*args, **kwargs):
                with self._lock:
                    if (self._failed.is_set() or self._engine is not engine
                            or self._reloader != threading.get_ident()
                            or time.monotonic() >= self._deadline):
                        self._failed.set()
                        raise RuntimeError("Unapproved native restart")
                return restart(*args, **kwargs)
            engine.restart = self._guarded = guarded
        self._service, self._engine, self._proc = service, engine, proc

    def _live(self):
        if self._closing.is_set() or self._failed.is_set() or self._proc is None:
            return False
        if self._reloader is not None:
            if time.monotonic() >= self._deadline:
                self._failed.set()
            return False
        try:
            if (self._service.engine is self._engine and self._engine.proc is self._proc
                    and getattr(self._engine, "ended", False) is not True
                    and self._proc.poll() is None):
                return True
        except Exception:
            pass
        self._failed.set()
        return False

    @property
    def failed(self):
        with self._lock:
            self._live()
            return self._failed.is_set()

    def accepts(self, service, *, ready=False):
        with self._lock:
            if ready and self._proc is None and not self._failed.is_set():
                try:
                    self._bind(service)
                except Exception:
                    self._failed.set()
            if not self._live():
                return False
            if service is not self._service:
                self._failed.set()
                return False
            return True

    @contextlib.contextmanager
    def replacing(self, service, deadline):
        with self._lock:
            if not self.accepts(service):
                raise RuntimeError("Lost native process before reset")
            old = self._proc
            self._reloader, self._deadline = threading.get_ident(), deadline
        try:
            yield
            with self._lock:
                if (self._failed.is_set() or time.monotonic() >= deadline
                        or old.poll() is None or old is service.engine.proc):
                    raise RuntimeError("Unconfirmed native reset")
                self._bind(service)
        except _ResetBusy:
            # A competing operation can own the slot. Only the unmodified,
            # live previous instance can be retried at the next handoff.
            with self._lock:
                self._reloader = None
                self._live()
            raise
        except BaseException:
            with self._lock:
                self._failed.set()
            raise
        finally:
            with self._lock:
                self._reloader = None

    def _watch(self):
        while not self._closing.wait(.2):
            if self.failed:
                # Let the server close handlers and release the model lock.
                # A blocked main thread must not leave the adapter registered.
                _thread.interrupt_main()
                if not self._closing.wait(5):
                    os._exit(70)
                return

    @contextlib.contextmanager
    def monitor(self):
        listener = threading.Thread(target=self._watch, daemon=True)
        listener.start()
        try:
            yield
        finally:
            self._closing.set()
            listener.join(timeout=1)
        if self._failed.is_set():
            raise RuntimeError("Native service exited")


def _reset_live(service, kind):
    """Drop the active chain on reviewed, single-slot builds.

    CACHE CLEAR alone only evicts parked conversations. With parking off,
    a one-token GEN can resume zero positions only. That native path resets
    KV, recurrent state, draft state and checkpoints. Consume its own DONE
    before allowing any caller input. No HTTP or text decoding.
    """
    engine = service.engine
    # Basalt may expose its solo session as pooled slot 0 (batch_slots=1).
    if (engine.batch not in (0, 1) or getattr(engine, "dsv41_multi", 0) > 1
            or not service.loaded() or not service.fifo.acquire(blocking=False)):
        return False
    try:
        with service.status_lock:
            if (getattr(service, "live_reqs", None)
                    or service.status.get("busy") or service.status.get("queued")):
                return False
        if kind == "strata":
            service._clear_prompt_caches()
        previous = engine.last
        # A regular, non-template token in all four pinned vocabularies.
        # Zero is DeepSeek's BOS and would count as one cached token.
        for _ in engine.generate([42], 1, {"temperature": 0.0}, threading.Event()):
            pass
        if (not _completed(engine, previous) or engine.last.get("prompt_tokens") != 1
                or engine.last.get("reused") != 0 or engine.last.get("generated") not in (0, 1)):
            return False
        if kind == "basalt":
            cleared = engine.clear_cache(timeout=5.0)
            if cleared.get("conversations") != 0 or cleared.get("disk_conversations") != 0:
                return False
        return engine is service.engine and service.loaded()
    finally:
        service.fifo.release()


def owner_budget(engine, held, resources):
    """Charge inactive CPU images once, including on unified-memory systems.

    Use the resident model's measured headroom. A smaller GPU margin leaves
    more host room for the active chain and offloaded experts. Never grow GPU
    slots or reserve an additional context on behalf of a parked user.
    """
    try:
        sample = resources(engine) if resources else None
        if not sample or type(sample.get("ramAvailable")) is not int:
            return 0
        unified = sample["unified"]
        gpu = sample.get("gpuAvailable")
        # All snapshots are in host RAM, not a second pool of GPU memory.
        # Reserve 2.5 GiB, then use at most 1/8 of the remainder (1/16
        # for a unified pool or limited / unknown free discrete VRAM).
        share = 16 if unified or type(gpu) is not int or gpu < 512 << 20 else 8
        return min(4 << 30, max(0, sample["ramAvailable"] + held - (2560 << 20)) // share)
    except (AttributeError, KeyError, OSError, RuntimeError, ValueError):
        return 0


class OwnerBank:
    """One active chain. The engine holds bounded, single-use RAM images.

    The adapter alone maps authenticated ownership to move-only handles.
    A serial is never reused, including after native restart. Stale or
    unauthenticated owners cannot name a saved entry.
    """
    def __init__(self, kind, budget):
        self.kind = kind
        self.budget = budget
        self.serial = 0
        self.parked = {}
        self.process = None
        self.next_check = 0

    def _command(self, engine, command):
        if self.kind == "basalt":
            with engine.cache_lock:
                run = engine._run
                engine._send(command, target=(run.proc, run.wlock))
                return run.cache_q.get(timeout=30)
        with engine._exclusive_control():
            engine.proc.stdin.write(command + "\n")
            engine.proc.stdin.flush()
            return engine.lines.get(timeout=30)

    def _receipt(self, line, give, take, cap, expired):
        # The engine may drop any parked image under pressure. It cannot
        # invent one, restore a different handle, or resurrect an expired one.
        if not isinstance(line, str) or len(line) > 512:
            raise RuntimeError("Missing private cache receipt")
        words = line.split()
        if not 5 <= len(words) <= 13 or words[:3] != ["CACHE", "ITKV1", str(self.serial)]:
            raise RuntimeError("Invalid private cache receipt")
        restored, total = map(int, words[3:5])
        if restored not in (0, take) or total < 0 or total > cap:
            raise RuntimeError("Unknown private cache entry")
        kept = {}
        for word in words[5:]:
            handle, size = map(int, word.split(":"))
            if handle in kept or handle == take or handle <= expired or size <= 0:
                raise RuntimeError("Duplicate private cache entry")
            if handle == self.serial and give:
                kept[handle] = (*give, size)
            else:
                old = self.parked.get(handle)
                if not old or old[2] != size:
                    raise RuntimeError("Stale private cache entry")
                kept[handle] = old
        if sum(row[2] for row in kept.values()) != total:
            raise RuntimeError("Invalid private cache size")
        self.parked = kept
        return bool(restored)

    def switch(self, service, previous, owner, expires, handoff):
        engine = service.engine
        proc = engine.proc
        now = time.monotonic()
        if self.process is not proc:
            self.parked.clear()
            self.process = proc
        if not handoff and (not self.parked or now < self.next_check):
            return False
        self.next_check = now + 2
        held = sum(row[2] for row in self.parked.values())
        cap = self.budget(engine, held)
        if not handoff and held <= cap and all(r[1] > now for r in self.parked.values()):
            return False
        if (engine.batch not in (0, 1) or getattr(engine, "dsv41_multi", 0) > 1
                or not service.loaded() or not service.fifo.acquire(blocking=False)):
            raise RuntimeError("Private slot unavailable")
        try:
            with service.status_lock:
                if (getattr(service, "live_reqs", None)
                        or service.status.get("busy") or service.status.get("queued")):
                    raise RuntimeError("Private slot busy")
            if handoff and self.kind == "strata":
                service._clear_prompt_caches()
            self.serial += 1
            give = None
            take = 0
            if handoff:
                if (previous is SessionBoundary.LOCAL or isinstance(previous, str)) and expires > now and cap:
                    give = (previous, expires)
                if cap:
                    take = next((k for k, (who, end, _) in self.parked.items()
                                 if who == owner and end > now), 0)
            mode = 2 if give else int(handoff)
            # Deadlines are monotonic in park order. Expire from the last
            # successful generation, even if it spent most of its TTL live.
            expired = max((k for k, (_, end, _) in self.parked.items() if end <= now), default=0)
            reply = self._command(engine, f"ITKV1 {self.serial} {mode} {take} {cap} {expired}")
            if service.engine is not engine or engine.proc is not proc or not service.loaded():
                raise RuntimeError("Private slot changed")
            return self._receipt(reply, give, take, cap, expired)
        finally:
            service.fifo.release()


class _StrataSegment:
    """Evidence for one drained pass of the current single-slot request.

    The decoder can close GEN at a reasoning boundary, drain STOP, then
    continue with the same cancellation event. Such a STOP is never a
    successful request. Keep this evidence only inside one cold read.
    """

    def __init__(self, service, engine, args):
        self.service, self.engine = service, engine
        self.proc = getattr(engine, "proc", None)
        self.thread = threading.current_thread()
        self.event = args[3] if len(args) == 4 and type(args[3]) is threading.Event else None
        self.started = self.event is not None and not self.event.is_set()
        self.prompt = len(args[0]) if args and isinstance(args[0], (list, tuple)) else 0
        self.limit = args[1] if len(args) == 4 else None
        self.before = engine.last
        self.resume = self.done = self.snapshot = None
        self.tokens = 0

    def live(self):
        return (self.started and not self.event.is_set()
                and self.proc is not None and callable(getattr(self.proc, "poll", None))
                and self.service.engine is self.engine and self.engine.proc is self.proc
                and self.proc.poll() is None and not getattr(self.engine, "ended", False)
                and getattr(self.engine, "batch", None) == 0 and getattr(self.engine, "dsv41_multi", 0) <= 1
                and threading.current_thread() is self.thread)

    def drained(self, cold):
        done = self.engine.last
        # The single-slot decoder zeroes reused before GEN, then updates
        # it on RESUME. A missing field must not count as a zero read.
        if not (self.live() and self.done is None and isinstance(done, dict)
                and done is not self.before and done.get("finish") in ("cancel", "length", "stop")
                and type(self.resume) is int and 0 <= self.resume <= self.prompt
                and (not cold or self.resume == 0)
                and type(done.get("reused")) is int and done["reused"] == self.resume
                and type(done.get("prompt_tokens")) is int and done["prompt_tokens"] == self.prompt > 0
                and type(done.get("generated")) is int and type(self.limit) is int
                and 0 < self.tokens <= done["generated"] <= self.limit):
            return False
        self.done, self.snapshot = done, done.copy()
        return True

    def current(self):
        return (self.live() and self.done is not None and self.engine.last is self.done
                and self.done == self.snapshot
                and all(type(self.done.get(k)) is int for k in ("reused", "prompt_tokens", "generated")))


class SessionBoundary:
    """A single owner at a time. Never restore another owner's chain."""
    LOCAL = object()
    DIRTY = object()
    TTL = 300

    def __init__(self, kind=None, budget=None, native=None):
        self.native = native
        self.bank = OwnerBank(kind, budget) if kind and budget else None
        self.lock = threading.Lock()
        self.last = None
        self.kind = kind
        self.expires = 0.0
        self._reload_deadline = 0.0

    def reloading(self):
        # Only the in-flight liveness probe needs this signal. Do not wait
        # for the generation lock or publish a new model readiness receipt.
        return time.monotonic() < self._reload_deadline

    def _reset(self, service):
        if self.kind in ("basalt", "strata"):
            # Unsupported capabilities or an incomplete native receipt must
            # never turn into a speculative cache hit.
            with contextlib.suppress(Exception):
                if _reset_live(service, self.kind):
                    return True
        self._reload_deadline = time.monotonic() + 180
        try:
            change = (self.native.replacing(service, self._reload_deadline)
                      if self.native else contextlib.nullcontext())
            with change:
                unloaded = service.unload()
                if unloaded == "busy":
                    raise _ResetBusy("Engine still in use")
                if unloaded != "unloaded" and (self.native or unloaded != "not loaded"):
                    raise RuntimeError("Engine still in use")
                service.load()
                if not service.loaded():
                    raise RuntimeError("Engine reset failed")
        finally:
            self._reload_deadline = 0.0
        return False

    @contextlib.contextmanager
    def _cold_read(self, service, engine):
        """Check the first native read after handoff, before emitting tokens.

        The engines announce a prefix via RESUME before decoding when
        supported. Check the final DONE too. Any discrepancy disables the
        fast path for this service lifetime. Follow-up tool or reasoning
        passes within this same request can reuse its own input normally.
        """
        generate = engine.generate
        was_set = "generate" in vars(engine)
        pending, active, allowed, completed = True, True, True, False
        segment = first = None

        def checked(*args, **kwargs):
            # Bind the invocation to the current pass even if the iterator
            # is created now and advanced only after another call.
            if not active or not allowed:
                raise RuntimeError("Unverified native segment")
            return iterate(segment, args, kwargs)

        def iterate(previous, args, kwargs):
            nonlocal pending, allowed, segment, completed, first
            if not active or not allowed or previous is not segment:
                raise RuntimeError("Stale native segment")
            if not pending and segment is None:
                yield from generate(*args, **kwargs)
                return
            # Never grant a continuation on a stale receipt, overlapping
            # generation, generator failure, caller cancellation or reload.
            completed = allowed = False
            current = _StrataSegment(service, engine, args) if self.kind == "strata" else None
            if pending:
                first = current
            if segment is not None and (not segment.current() or current is None
                                        or current.event is not segment.event or kwargs):
                raise RuntimeError("Native segment changed")
            before = engine.last
            closed = False
            with contextlib.closing(generate(*args, **kwargs)) as output:
                for token in output:
                    if token is None:
                        yield None
                        continue
                    if current is None:
                        if engine.prompt_progress().get("cache", 0):
                            self.kind = None
                            raise RuntimeError("Unexpected native resume")
                        yield token
                        yield from output
                        break
                    if not current.tokens:
                        current.resume = getattr(engine, "reused", None)
                        bound = 0 if pending else min(current.prompt, segment.prompt + segment.done["generated"])
                        if type(current.resume) is not int or not 0 <= current.resume <= bound:
                            self.kind = None
                            raise RuntimeError("Unexpected native resume")
                    current.tokens += 1
                    try:
                        yield token
                    except GeneratorExit:
                        closed = not kwargs and engine.last is before and current.live()
                        if not closed:
                            raise
                        break
            if closed:
                # closing() has drained this pass before we inspect DONE.
                # The parser also closes on an actual stop token. Only
                # ordinary stop/length may commit, never an internal cancel.
                if current.drained(pending):
                    segment, pending, allowed = current, False, True
                    completed = _completed(engine, before)
                elif pending and isinstance(engine.last, dict) and engine.last.get("reused"):
                    self.kind = None
                return
            if _completed(engine, before):
                if pending and engine.last.get("reused") != 0:
                    self.kind = None
                    raise RuntimeError("Unexpected native cache receipt")
                if segment is not None:
                    if not current.drained(False):
                        raise RuntimeError("Invalid native continuation receipt")
                    segment = current
                pending, allowed, completed = False, True, True

        def finished():
            # Other engines keep their original end-of-request DONE check.
            if self.kind != "strata":
                return True
            if not completed or (first.event is not None and (not first.started or first.event.is_set())):
                return False
            return segment is None or segment.current()

        engine.generate = checked
        try:
            yield finished
        finally:
            active = False
            if was_set:
                engine.generate = generate
            else:
                del engine.generate

    @contextlib.contextmanager
    def generation(self, service, owner):
        """Use only opaque host-assigned identities. An unknown owner is one-use."""
        if owner is not self.LOCAL and (not isinstance(owner, str) or not owner):
            owner = object()
        expires = owner is not self.LOCAL
        with self.lock:
            if self.native and not self.native.accepts(service):
                raise RuntimeError("Native service unavailable")
            previous, self.last = self.last, self.DIRTY
            handoff = previous is not None and (previous != owner or (expires and time.monotonic() >= self.expires))
            cold = False
            if self.bank and self.kind:
                try:
                    restored = self.bank.switch(service, previous, owner, self.expires, handoff)
                    cold = handoff and not restored
                except Exception:
                    # A broken acknowledgement or partially restored image
                    # retires this process, including every parked handle.
                    self.bank = None
                    self.kind = None
                    self._reset(service)
            elif handoff:
                cold = self._reset(service)
            engine = getattr(service, "engine", None)
            before = getattr(engine, "last", None)
            with self._cold_read(service, engine) if cold else contextlib.nullcontext() as finished:
                yield
            # Upstream may catch a disconnect/cancellation. No new successful
            # native DONE means the next request must run the isolation path.
            if ((not cold or self.kind and finished())
                    and (_completed(engine, before) or (not expires and engine is None))):
                self.last = owner
                self.expires = time.monotonic() + self.TTL

class StartupCheck:
    """Run a single native step before exposing the first ready receipt.

    Requests never enter the HTTP, tool, history or usage paths. A disposable
    engine process owns the check's state. The real instance must have a new
    process and pass the same model, context and feature checks before use.
    """
    def __init__(self, native=None):
        self._lock = threading.Lock()
        self._native = native
        self._state = "new"
        self._service = None

    @property
    def state(self):
        with self._lock:
            return self._state

    def poll(self, service):
        with self._lock:
            if self._state == "new":
                self._state = "checking"
                self._service = service
                threading.Thread(target=self._run, args=(service,), daemon=True).start()
            return self._state == "passed" and service is self._service

    def _run(self, service):
        passed = False
        try:
            with service.fifo:
                engine = service.engine
                old = engine.proc
                if not old or old.poll() is not None or not service.loaded():
                    return
                before = engine.last
                # A single non-special token in every shipped vocabulary.
                # The caller never supplies data and no result is retained.
                for _ in engine.generate([42], 1, {"temperature": 0.0}, threading.Event()):
                    pass
                if (not _completed(engine, before) or engine.last.get("prompt_tokens") != 1
                        or engine.last.get("reused") != 0 or engine.last.get("generated") not in (0, 1)
                        or engine.proc is not old or old.poll() is not None):
                    return
            if service.unload() != "unloaded" or old.poll() is None:
                return
            service.load()
            new = service.engine.proc
            passed = bool(service.loaded() and new and new is not old and new.poll() is None)
            if passed and self._native:
                passed = self._native.accepts(service, ready=True)
        except Exception:
            # An unsupported reset, incomplete DONE, or child exit is terminal
            # for this trial. Do not log any upstream text or claim readiness.
            pass
        finally:
            with self._lock:
                self._state = "passed" if passed else "failed"
