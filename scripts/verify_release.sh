#!/usr/bin/env bash
# Offline verification of archived signed release records.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
if [[ $# == 1 && $1 == --self-test ]]; then
    exec python3 -IB "$here/minisign_verify.py" --self-test
fi
exec python3 -IB - "$here" "$@" <<'PY'
import argparse
import hashlib
import json
from pathlib import Path
import stat
import sys
import tempfile

here = Path(sys.argv.pop(1))
sys.path.insert(0, str(here))
import minisign_verify

def require(condition, problem):
    if not condition:
        raise ValueError(problem)

def read(path, limit):
    require(stat.S_ISREG(path.lstat().st_mode), "expected a regular file")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    require(0 < len(data) <= limit, "empty or oversized metadata")
    return data

def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate field")
    return result

def verify(args):
    record = read(args.provenance, 8 << 20)
    signature = read(args.sig or Path(str(args.provenance) + ".sig"), 64 << 10)
    channels = json.loads(read(here / "release-channels.json", 1 << 20), object_pairs_hook=unique)
    key = channels["releaseSigningKey"]["publicKey"]
    # Verify exactly the bytes parsed below. Pass absolute file names for
    # every input, including the pinned key, to avoid path/content ambiguity.
    with tempfile.TemporaryDirectory() as folder:
        paths = [Path(folder).resolve() / part for part in ("record", "signature", "key")]
        for path, data in zip(paths, (record, signature, key.encode("ascii"))):
            path.write_bytes(data)
        verified = minisign_verify.verify_file(*map(str, paths))
    require(verified["ok"], "untrusted provenance")
    doc = json.loads(record, object_pairs_hook=unique)
    require(doc["schema"] == "idletoken-release-provenance/1", "unknown provenance schema")
    require(not args.expect_version or args.expect_version == doc["version"], "version mismatch")
    listed = {item["name"]: item for item in doc["artifacts"]}
    require(len(listed) == len(doc["artifacts"]), "duplicate artifact name")
    for path in args.artifact:
        require(path.name in listed, "artifact not listed")
        item = listed[path.name]
        meta = path.lstat()
        require(stat.S_ISREG(meta.st_mode) and type(item["bytes"]) is int
                and meta.st_size == item["bytes"], "artifact type or size mismatch")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        require(digest.hexdigest() == item["sha256"], "artifact SHA-256 mismatch")
    print("Verified provenance SHA-256", verified["sha256"])
    print("VERIFY_RELEASE_OK")

parser = argparse.ArgumentParser(prog="verify_release.sh")
parser.add_argument("--provenance", type=Path, required=True)
parser.add_argument("--sig", type=Path)
parser.add_argument("--expect-version")
parser.add_argument("artifact", nargs="+", type=Path)
try:
    verify(parser.parse_args())
except (OSError, KeyError, TypeError, ValueError, minisign_verify.FormatError) as exc:
    sys.exit(f"VERIFY_RELEASE_FAIL: {exc}")
PY
