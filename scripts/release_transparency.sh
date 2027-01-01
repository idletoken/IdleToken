#!/usr/bin/env bash
# Inspect archived release log entries. This tool cannot append or sign.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd -P)"
exec python3 -IB - "$root" "$@" <<'PY'
import argparse
import hashlib
import json
from pathlib import Path
import sys

def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result

def verify(args):
    previous = "0" * 64
    n = 0
    with args.log.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            entry = json.loads(line, object_pairs_hook=unique)
            if (entry["schema"] != "idletoken-release-log/1" or entry["prev"] != previous
                    or entry["provenanceSigned"] is not True):
                raise ValueError(f"invalid record or previous hash on line {n}")
            expected = entry.pop("hash")
            body = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()
            previous = hashlib.sha256(body).hexdigest()
            if expected != previous:
                raise ValueError(f"entry hash mismatch on line {n}")
    if not n or (args.expect_head is not None and args.expect_head != previous):
        raise ValueError("empty log or unexpected chain head")
    print(f"RELEASE_LOG_OK: {n} entries, chain head {previous}")

root = Path(sys.argv.pop(1))
parser = argparse.ArgumentParser(prog="release_transparency.sh")
parser.add_argument("action", choices=["verify"])
parser.add_argument("--log", type=Path, default=root / "releases/transparency-log.jsonl")
parser.add_argument("--expect-head")
try:
    verify(parser.parse_args())
except (OSError, KeyError, TypeError, ValueError) as exc:
    sys.exit(f"RELEASE_LOG_FAIL: {exc}")
PY
