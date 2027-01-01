"""Offline compatibility, interruption and rollback checks for tiny conversions."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from strata_cache_test import basalt_runtime as runtime, cache, fill, fixture, setup, unexpected


@contextmanager
def isolated():
    with tempfile.TemporaryDirectory(prefix="strata-versions-") as tmp:
        root = Path(tmp).resolve() / "work space-\u03a9"
        root.mkdir(mode=0o700)
        previous = cache.ROOT
        try:
            yield root, fixture(root)
        finally:
            cache.ROOT = previous


@contextmanager
def refused(code):
    try:
        yield
    except ValueError as error:
        assert str(error) == code, error
    else:
        raise AssertionError("accepted " + code)


def expect_reuse(args, expected):
    assert cache.hit(*args)
    with patch.object(cache.shutil, "disk_usage", side_effect=AssertionError("warm allocation")):
        with cache.prepared(*args, unexpected) as out:
            assert out == expected


def test_concurrent_builds_and_interruption():
    with isolated() as (root, current):
        previous = setup(root)
        previous[1]["key"] = "trusted-a"
        mask = os.umask(0o002)
        try:
            with cache.prepared(*previous, fill) as first:
                a = cache._identity(*previous, False)
                b = cache._identity(*current, False)
                assert a.cache == b.cache and a.state != b.state
                assert a.state.name == a.cache.name + "-" + a.identity
                assert first.name.startswith("v3-" + a.identity[:12])
                if os.name != "nt":
                    assert a.state.stat().st_mode & 0o077 == 0
                for lock in (a.cache, a.legacy):
                    try:
                        with cache._exclusive(lock.with_suffix(".lock")):
                            raise AssertionError("concurrent removal")
                    except OSError:
                        pass
                try:
                    with cache.prepared(*current, unexpected):
                        raise AssertionError("concurrent conversion")
                except OSError:
                    pass
        finally:
            os.umask(mask)
        original = a.state.read_bytes()
        with patch.object(cache.shutil, "disk_usage", return_value=SimpleNamespace(free=(1 << 20) - 1)):
            with refused("WEIGHTS_DISK_SPACE"), cache.prepared(*current, unexpected):
                pass
        assert not b.state.exists()
        expect_reuse(previous, first)
        child = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8",
                                str(SCRIPTS / "strata_cache_test.py"), str(root)], timeout=30)
        assert child.returncode == 42 and not cache.hit(*current)
        partial = b.directory / json.loads(b.state.read_bytes())["generation"]
        assert (partial / "partial").is_file()
        marker = partial / ".idletoken-converting"
        marker.write_bytes(a.identity.encode("ascii"))
        with refused("CACHE_INVALID_RECEIPT"), cache.prepared(*current, unexpected):
            pass
        marker.write_bytes(b.identity.encode("ascii"))
        expect_reuse(previous, first)
        assert partial.exists() and not cache.hit(*current)
        with cache.prepared(*current, fill) as second:
            assert second != first and not partial.exists()
        expect_reuse(previous, first)
        expect_reuse(current, second)
        assert a.state.read_bytes() == original
        valid = json.loads(b.state.read_bytes())
        for patch_fields in ({"cache": "1" * 64}, {"identity": a.identity},
                             {"generation": first.name}, {"generation": "../outside"},
                             {"metadata": "bad"}, {"schema": 1}, {"unknown": 1}):
            b.state.write_text(json.dumps({**valid, **patch_fields}))
            assert not cache.hit(*current)
            with refused("CACHE_INVALID_RECEIPT"), cache.prepared(*current, unexpected):
                pass
            expect_reuse(previous, first)
        b.state.write_text(json.dumps(valid))
        expect_reuse(current, second)
        assert a.state.read_bytes() == original and (root / "main").read_bytes() == b"input"


def test_exact_read_only_v2_migration():
    with isolated() as (root, args):
        paths, profile, backend, opts, program = args
        directory = root / "main.it-cache"
        directory.mkdir(mode=0o700)
        (directory / ".idletoken-prepared").write_bytes(cache.MARKER)
        out = directory / ("v2-" + "a" * 24)
        out.mkdir(mode=0o700)
        fill(out, out / "scratch")
        # Build the historical receipt from its original field order and
        # JSON encoding. Non-ASCII paths distinguish it from the raw hash.
        def sha(data):
            return hashlib.sha256(data).hexdigest()
        def digest(obj):
            return sha(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())
        name = os.path.normcase(str(directory))
        state = opts.cache / "strata" / digest(name)
        state.parent.mkdir(mode=0o700)
        identity = digest([
            "strata-conversion-v2", cache._sources(paths, profile), profile["key"], profile["quant"],
            profile.get("build"), backend, sys.platform, opts.cc, opts.unified, program,
            sha((root / "runtime.lock.json").read_bytes()), sha((root / "strata_adapter.py").read_bytes()),
        ])
        ledger = dict(generation=out.name, identity=identity,
                      digest=cache._inventory(out), metadata=cache._inventory(out, False))
        state.write_text(json.dumps(ledger))
        state.chmod(0o600)
        before = state.read_bytes(), state.stat().st_mtime_ns
        layout = cache._identity(*args, False)
        assert layout.legacy == state and layout.cache != state
        assert layout.cache.name == sha((name.removeprefix("\\\\?\\") if os.name == "nt" else name).encode())
        expect_reuse(args, out)
        assert not layout.state.exists()
        alternate = setup(root)
        alternate[1]["key"] = "other"
        with cache.prepared(*alternate, fill) as newer:
            assert newer != out
        expect_reuse(args, out)
        expect_reuse(alternate, newer)
        (out / "pack/dense.bin").write_bytes(b"unverified")
        with cache.prepared(*args, fill) as fresh:
            assert fresh != out
        assert (out / "pack/dense.bin").read_bytes() == b"unverified"
        assert (state.read_bytes(), state.stat().st_mtime_ns) == before
        expect_reuse(args, fresh)


def test_selected_release_inputs():
    with isolated() as (root, args):
        lockfile = root / "runtime.lock.json"
        lock = json.loads(lockfile.read_bytes())
        index = {"target": runtime.TARGET, "packs": {
            "qwen": {"sha256": "a" * 64, "shared": "common"},
            "common": {"sha256": "b" * 64}, "other": {"sha256": "c" * 64},
        }}
        (root / "components.json").write_text(json.dumps(index))
        with cache.prepared(*args, fill) as first:
            pass
        lock[runtime.TARGET]["flash"]["sha256"] = "d" * 64
        lockfile.write_text(json.dumps(lock))
        expect_reuse(args, first)
        catalog = dict(runtime.CATALOG, **json.loads((root / "catalog.json").read_bytes()))
        release = dict(indexes=[json.dumps(index)], lockText=json.dumps(lock))
        with patch.object(runtime, "CATALOG", catalog), patch.object(runtime, "RUNTIME", release):
            expect_reuse(args, first)
            index["packs"]["other"]["sha256"] = "d" * 64
            release["indexes"] = [json.dumps(index)]
            expect_reuse(args, first)
            for family in ("qwen", "common"):
                pack = index["packs"][family]
                previous = pack["sha256"]
                pack["sha256"] = "e" * 64
                release["indexes"] = [json.dumps(index)]
                assert not cache.hit(*args)
                with cache.prepared(*args, fill) as second:
                    assert second != first
                expect_reuse(args, second)
                pack["sha256"] = previous
                release["indexes"] = [json.dumps(index)]
                expect_reuse(args, first)
            assert len(list(first.parent.glob("v3-*"))) == 3


def test_source_mutation():
    with isolated() as (root, args):
        def changed(out, scratch):
            fill(out, scratch)
            (root / "main").write_bytes(b"other")
        with refused("WEIGHTS_CHANGED"), cache.prepared(*args, changed):
            pass
        assert not cache.hit(*args)
        assert not list((root / "main.it-cache").glob("v3-*"))


def interrupt_publication(root, when):
    original_scan, original_publish = cache._inventory, cache._publish

    def scan(out, verify=True, marker=None):
        if when == "hash" and verify:
            os._exit(43)
        return original_scan(out, verify, marker)

    def publish(path, value):
        original_publish(path, value)
        if when == "commit" and "digest" in value:
            os._exit(44)

    with patch.object(cache, "_inventory", scan), patch.object(cache, "_publish", publish):
        with cache.prepared(*setup(root), fill):
            raise AssertionError("interruption missed")


def test_interrupted_publication():
    for when, code in (("hash", 43), ("commit", 44)):
        with isolated() as (root, args):
            child = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8",
                                    __file__, str(root), when], timeout=30)
            assert child.returncode == code
            layout = cache._identity(*args, False)
            out = layout.directory / json.loads(layout.state.read_bytes())["generation"]
            marker = out / ".idletoken-converting"
            assert marker.is_file()
            if when == "hash":
                assert not cache.hit(*args)
                with cache.prepared(*args, fill) as recovered:
                    assert recovered != out and not out.exists()
                expect_reuse(args, recovered)
            else:
                expect_reuse(args, out)
                assert not marker.exists()


def test_bundled_inputs():
    # Resolve actual pinned converter inputs without executing any programs.
    # Each row supplies the platform, device class and adapter family.
    cases = (
        ("windows-x64", "win32", 60, "cuda"), ("windows-x64", "win32", 86, "cuda"),
        ("linux-x64", "linux", 61, "cuda"), ("linux-x64", "linux", 120, "blackwell"),
        ("macos-arm64", "darwin", 0, "metal"), ("linux-arm64", "linux", 121, "gb10"),
    )
    checked = 0
    for target, platform, cc, kind in cases:
        with patch.object(runtime, "TARGET", target), patch.object(sys, "platform", platform):
            found = set()
            for profile in runtime.CATALOG["profiles"]:
                if (profile["engine"] == "strata" and profile["family"] in ("qwen", "flash")
                        and kind in profile["devices"]):
                    selected, old = cache._runtime_inputs(profile, SimpleNamespace(cc=cc))
                    assert len(old) == 64 and selected[0] == target
                    found.add(profile["family"])
                    checked += 1
            assert found == {"qwen", "flash"}
    print("Checked", checked, "bundled conversion profiles over", len(cases), "device cases")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        interrupt_publication(Path(sys.argv[1]), sys.argv[2])
    test_concurrent_builds_and_interruption()
    test_exact_read_only_v2_migration()
    test_selected_release_inputs()
    test_source_mutation()
    test_interrupted_publication()
    test_bundled_inputs()
    print("PASS Strata v2 compatibility, versioned receipts, storage, interruption, isolation and rollback")
