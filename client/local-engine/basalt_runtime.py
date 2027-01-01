"""Resolve a single, self-contained Basalt release from the desktop catalog."""
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import sys


ROOT = Path(__file__).resolve().parent
def snapshot():
    """Only data flows from the host's content store; never add it to sys.path."""
    directory = os.environ.get("IDLETOKEN_DISTRIBUTION")
    if not directory:
        return {"catalog": json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))}, None
    def read(role):
        digest = os.environ["IDLETOKEN_" + role + "_SNAPSHOT"]
        if len(digest) != 64 or any(n not in "0123456789abcdef" for n in digest):
            raise ValueError("Invalid catalog reference")
        item = Path(directory) / digest
        if not item.is_absolute() or item.is_symlink() or item.stat().st_size > 8 * 1024 * 1024:
            raise ValueError("Invalid catalog file")
        data = item.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Changed catalog file")
        value = json.loads(data)
        if value.get("schema") != 1:
            raise ValueError("Unknown catalog schema")
        return value
    return read("MODEL"), read("RUNTIME")


METADATA, RUNTIME = snapshot()
# Set only by the enterprise host for its per-enrollment content store.
MODEL_STORE = os.environ.get("IDLETOKEN_ENTERPRISE_MODEL_STORE") if RUNTIME else None
CATALOG = METADATA["catalog"]
BUILDS = CATALOG["basaltBuilds"]
PROFILES = {
    "qwen": ("qwen4exp-40x256",),
    "flash": ("qwen4exp-48x512",),
    "deepseek": ("deepseek41-40x384", "deepseek41-dspark-3x128"),
    "muse": (),
}


def host_target():
    system = {"darwin": "macos", "win32": "windows", "linux": "linux"}.get(sys.platform)
    arch = {"x86_64": "x64", "amd64": "x64", "arm64": "arm64",
            "aarch64": "arm64"}.get(platform.machine().lower())
    return system + "-" + arch if system and arch else ""


TARGET = host_target()


@lru_cache(maxsize=1)
def _shipped():
    """Reference contracts for the adapters packaged with this host."""
    return (json.loads((ROOT / "catalog.json").read_text(encoding="utf-8")),
            json.loads((ROOT / "runtime.lock.json").read_text(encoding="utf-8")))


def reviewed_profile(opts, profile, component):
    """Allow an optional tuning only for an unchanged, supported combination.

    New catalog packages, engine revisions and enterprise overrides keep their
    own settings. A failed match never affects eligibility for inference.
    """
    if opts.capped or opts.ctx not in profile.get("contexts", ()) or not component:
        return False
    try:
        shipped, lock = _shipped()
        pin = lock[TARGET][component]
        if RUNTIME and json.loads(RUNTIME["lockText"])[TARGET][component] != pin:
            return False
        if profile not in shipped["profiles"]:
            return False
        return all((CATALOG["assets"][key][field] == shipped["assets"][key][field])
                   for key in profile["files"] for field in ("revision", "sha256"))
    except (KeyError, OSError, ValueError, TypeError):
        return False


def component_identity(name):
    """Bind measurements and conversions to this program and its own libraries."""
    for text in RUNTIME["indexes"]:
        index = json.loads(text)
        if index["target"] == TARGET:
            packs = index["packs"]
            pack = packs[name]
            return [pack["sha256"], packs[pack["shared"]]["sha256"] if pack["shared"] else None]
    raise ValueError("COMPONENT_NOT_AVAILABLE")


def resolve(cc, unified):
    for build in BUILDS:
        if cc in build["cc"] and TARGET in build["targets"]:
            if unified and build["device"] != "blackwell":
                return None
            return build
    return None


def for_profile(profile, cc, unified):
    build = resolve(cc, unified)
    device = "gb10" if unified else build and build["device"]
    if build and device in profile["devices"]:
        return build
    return None


def program(build, root=None, windows=os.name == "nt"):
    return (root or ROOT) / build["root"] / "native" / ("idletoken-inference.exe" if windows else "idletoken-inference")


def resources(build, root, families):
    base = root / build["root"]
    for item in ("serve/server.py", "serve/handler.py", "serve/handler_raw.py"):
        yield base / "basalt" / item
    for family in families:
        for name in PROFILES[family]:
            yield base / "data/profiles" / (name + ".prof")


def payload(build, root, target):
    yield program(build, root, target.startswith("windows"))
    yield from resources(build, root, PROFILES)
    for name in ("LICENSE", "THIRD_PARTY_LICENSES"):
        yield root / build["root"] / "basalt" / name
