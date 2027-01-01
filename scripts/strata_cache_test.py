"""Small isolated cache transactions, no model downloads or accelerator."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client/local-engine"))
import basalt_runtime
import strata_cache as cache


def setup(root):
    cache.ROOT = root
    opts = SimpleNamespace(cc=120, unified=False, cache=root / "state")
    profile = dict(key="test", family="qwen", files=["main"], quant="q", prepare=1)
    return [root / "main"], profile, "cuda", opts, "idletoken-qwen"


def fixture(root):
    (root / "state").mkdir(mode=0o700)
    for file in ("main", "strata_adapter.py"):
        (root / file).write_bytes(b"input")
    main = dict(file="main", bytes=5, sha256=hashlib.sha256(b"input").hexdigest())
    (root / "catalog.json").write_text(json.dumps(dict(assets=dict(main=main))))
    lock = {
        "source": {"sha256": "1" * 64},
        basalt_runtime.TARGET: {
            "python": {"sha256": "2" * 64}, "wheels": [],
            "qwen": {"sha256": "3" * 64}, "flash": {"sha256": "4" * 64},
        },
    }
    (root / "runtime.lock.json").write_text(json.dumps(lock))
    return setup(root)


def fill(out, scratch):
    assert Path(scratch).parent == out
    (out / "pack/tokenizer").mkdir(parents=True)
    for name in ("tokenizer/vocab.json", "native_experts.txt", "dense.bin"):
        (out / "pack" / name).write_bytes(b"prepared")


def unexpected(*_):
    raise AssertionError("cache miss")


def interrupt(out, scratch):
    (Path(scratch) / "spill").write_bytes(b"spill")
    (out / "partial").write_bytes(b"incomplete")
    os._exit(42)


if __name__ == "__main__" and len(sys.argv) == 2:
    with cache.prepared(*setup(Path(sys.argv[1])), interrupt):
        raise AssertionError("partial tree published")


def test_cache():
    # CPython 3.12 on Windows can expose different ctime semantics across
    # the two APIs. Never lose a file identity or content change in the fix.
    fields = dict(st_dev=1, st_ino=2, st_size=3, st_mtime_ns=4, st_ctime_ns=5, st_birthtime_ns=5)
    path_stat = SimpleNamespace(**fields)
    handle = SimpleNamespace(**{**fields, "st_ctime_ns": 6})
    with patch.object(cache.os, "name", "nt"):
        assert cache._open_stamp(path_stat) == cache._open_stamp(handle)
        assert cache._stamp(path_stat) != cache._stamp(handle)
        for key in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_birthtime_ns"):
            changed = SimpleNamespace(**{**fields, key: 100})
            assert cache._open_stamp(path_stat) != cache._open_stamp(changed)
    with patch.object(cache.os, "name", "posix"):
        assert cache._open_stamp(path_stat) != cache._open_stamp(handle)
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        root = Path(tmp).resolve()
        args = fixture(root)
        cache_dir = root / "main.it-cache"
        rc = subprocess.run([sys.executable, "-I", "-B", __file__, tmp]).returncode
        assert rc == 42 and list(cache_dir.glob("v3-*/partial"))
        assert not cache.hit(*args)
        with cache.prepared(*args, fill) as first:
            assert not list(cache_dir.glob("v3-*/partial"))
            assert (cache_dir / ".idletoken-prepared").read_bytes() == b"IdleToken-Qwen4-v1"
            try:
                with cache.prepared(*args, unexpected):
                    raise AssertionError("concurrent conversion")
            except OSError:
                pass
        assert cache.hit(*args)
        with patch.object(cache.shutil, "disk_usage", side_effect=AssertionError("warm space check")):
            with cache.prepared(*args, unexpected) as reused:
                assert reused == first
        (first / "pack/dense.bin").write_bytes(b"tampered")
        assert not cache.hit(*args)
        with cache.prepared(*args, fill) as second:
            assert second != first and not first.exists()
            assert (cache_dir / (".invalid-" + first.name) / "pack/dense.bin").read_bytes() == b"tampered"
        args[3].cc = 75
        with cache.prepared(*args, fill) as third:
            assert third != second
        for link in (os.symlink, os.link):
            target = third / "foreign"
            link(root / "main", target)
            try:
                with cache.prepared(*args, unexpected):
                    raise AssertionError("linked asset accepted")
            except ValueError as exc:
                assert str(exc) == "CACHE_UNSAFE_PATH"
            target.unlink()
        (root / "strata_adapter.py").write_bytes(b"new recipe")
        try:
            with cache.prepared(*args, lambda *_: None):
                raise AssertionError("missing outputs accepted")
        except FileNotFoundError:
            pass
        # A failed trial cannot discard either previous complete conversion.
        assert set(cache_dir.glob("v3-*")) == {second, third}
        with cache.prepared(*args, fill) as final:
            assert final != third
        assert (root / "main").read_bytes() == b"input"


if __name__ == "__main__":
    test_cache()
    print("Strata cache checks passed")
