"""Optionally add Strata's pinned Flash-Next MTP layer to an offline import, before sealing."""
from __future__ import annotations
import argparse
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from prepare import FLASH_REVISION as REVISION, IDS, check_source, digest, flash_license_notice


def validate(tools, src):
    # Rehash all tensors. In particular don't trust a downloader cache or
    # the empty-success case of mtp_fetch verify on a missing tensors folder.
    sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location("mtp_fetch", tools / "mtp_fetch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.PINNED_REVISION != REVISION or not mod.SHA256:
        raise ValueError("Unexpected Flash-Next revision")
    rows = json.loads((src / "mtp-manifest.json").read_bytes())
    if len(rows) != len(mod.SHA256) or {r["name"] for r in rows} != set(mod.SHA256):
        raise ValueError("Missing or duplicate MTP tensors")
    for row in rows:
        name = row["name"]
        path = src / "tensors" / (name + ".bin")
        if (Path(row["file"]) != Path("tensors") / path.name or path.is_symlink() or
                not path.resolve().is_relative_to(src) or any(type(d) != int or d <= 0 for d in row["shape"]) or
                2 * math.prod(row["shape"]) != path.stat().st_size or
                row["sha256"] != mod.SHA256[name] or digest(path) != row["sha256"]):
            raise ValueError("Invalid MTP tensor: " + name)
    print("Verified", len(rows), "draft tensors", REVISION, flush=True)


def install(repo, src, models):
    flash_license_notice()
    check_source(repo)
    terminal = repo / "terminal"
    tools = terminal / "tools"
    home = models / "q38"
    config = home / "prepared.json"
    original = json.loads(config.read_bytes())
    if original["model"] != IDS["q38"] or any(r["path"].startswith("q38/mtp/") for r in original["files"]):
        raise ValueError("Expected a main-only Flash-Next import")
    draft = home / "mtp"
    if draft.exists():
        raise FileExistsError(draft)
    validate(tools, src)
    with tempfile.TemporaryDirectory(dir=models) as tmp:
        stage = Path(tmp)
        gguf = stage / "mtp-q2_0.gguf"
        out = stage / "rt"
        for cmd in (["mtp_pack.py", "--src", src, "--experts", "q2_0", "--out", gguf],
                    ["mtp_rt.py", "--gguf", gguf, "--out", out]):
            subprocess.run([sys.executable, "-E", "-s", "-B", "-X", "utf8", tools/cmd[0], *cmd[1:]],
                           cwd=stage, check=True)
        shutil.copyfile(terminal / "data/draft_vocab.bin", out / "draft_vocab.bin")
        if not all((out/name).stat().st_size for name in
                   ("dense.bin", "dense.txt", "experts.bin", "draft_vocab.bin")):
            raise ValueError("Incomplete MTP runtime")
        for path in sorted(out.iterdir()):
            original["files"].append(dict(path="q38/mtp/"+path.name, bytes=path.stat().st_size,
                                          sha256=digest(path)))
        descriptor = stage / "prepared.json"
        descriptor.write_text(json.dumps(original, indent=2), encoding="utf8")
        out.rename(draft)
        try:
            descriptor.replace(config)
        except OSError:
            draft.rename(out)
            raise
    print("Installed Flash-Next MTP. Reseal and rebuild the coordinator before use.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("strata", "tensors_root", "models"):
        ap.add_argument(key, type=lambda x: Path(x).resolve())
    args = ap.parse_args()
    install(args.strata, args.tensors_root, args.models)
