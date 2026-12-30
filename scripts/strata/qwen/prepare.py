"""Offline import of pinned Strata 0.1.93 Qwen text components. Input files stay untouched."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCES = json.loads((ROOT / "sources.json").read_text())
STRATA = "b931c30634583e5db46bb8ef95433b13d588c249"
Q4 = "Qwen4-35B-A3B-Compact-v2-dense.gguf"
Q38 = "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"
PLE = "Qwen4-35B-A3B-PLE-Q4.gguf"
TIER = "Qwen4-35B-A3B-Compact.strata"
MTP = "Qwen4-35B-A3B-MTP.strata"
IDS = {"q4": "qwen4-35b-a3b", "q38": "qwen3.8-flash-next"}
FLASH_REVISION = "de4b8e4d43b917e7706784d8bb445c9af86a3540"


def flash_license_notice():
    print("Flash-Next weights and draft tensors use the Qwen Community License. "
          "Review section 2 before commercial use, including shared inference. "
          f"https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/{FLASH_REVISION}/LICENSE",
          file=sys.stderr, flush=True)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(src, key):
    path = src / key
    _, size, pin = SOURCES[key]
    if (path.is_symlink() or not path.resolve().is_relative_to(src.resolve()) or
            path.stat().st_size != size or digest(path) != pin):
        raise ValueError(f"Bad {key} (expected {size} bytes, SHA256 {pin})")
    return path


def link(source, dest):
    if dest.exists():
        if not os.path.samefile(source, dest):
            raise FileExistsError(dest)
    else:
        os.link(source, dest)


def check_source(repo):
    git = ["git", "-C", str(repo)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != STRATA:
        raise RuntimeError(f"Use Strata checkout {STRATA}")
    paths = ["--", "terminal", "LICENSE", "notices"]
    # Untracked and ignored files could shadow the pinned converter modules.
    if (subprocess.run([*git, "diff", "--quiet", "HEAD", *paths]).returncode or
            subprocess.check_output([*git, "ls-files", "--others", "-z", *paths])):
        raise RuntimeError("Use a clean Strata checkout without local files under terminal or notices")
    sys.dont_write_bytecode = True


def prepare(repo, src, models, kind):
    if kind == "q38":
        flash_license_notice()
    check_source(repo)
    terminal = repo / 'terminal'
    sys.path.insert(0, str(terminal))
    from strata_control import qwen4_family as fam
    files = {Path(k).name: verified(src, k) for k in SOURCES if k.startswith(kind+'/')}
    folder = models / kind
    pack = folder / 'pack'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'prepared.json').exists():
        raise RuntimeError("Already prepared. Choose a fresh location to rebuild.")
    def run(script, *args):
        # Run only pinned converters, no setup auto-downloads or external services.
        subprocess.run([sys.executable, '-E', '-s', '-B', '-X', 'utf8',
                        str(terminal/'tools'/script), *map(str,args)],
                       cwd=folder, env=dict(os.environ, Q4S_ROT='0'), check=True)
    if kind == "q4":
        hf = fam.build_hf_dir(files, folder/'hf')
        for name in (TIER, PLE, MTP):
            link(files[name], folder/name)
        primary = models/Q4
        run('qwen4_strata_to_gguf.py', '--strata', folder/TIER, '--hf-dir', hf,
            '--ple-gguf', folder/PLE, '--out', primary)
        run('iq_pack.py', '--gguf', primary, '--out', pack, '--compat-bf16')
        run('qwen4_strata_pack_fix.py', pack, '--q4s', '--strata', folder/TIER)
        fam.write_main_profile(folder/'profile.bin', strata_path=folder/TIER)
        run('qwen4_mtp_strata_rt.py', '--strata', folder/MTP, '--out', folder/'mtp')
    else:
        for name in files:
            link(files[name], models/name)
        primary = models/Q38
        run('iq_pack.py', '--gguf', primary, '--out', pack)
        shutil.copyfile(terminal/'data/expert-profile.bin', folder/'profile.bin')
    for path in (primary, pack/'tokenizer/vocab.json', pack/'native_experts.txt', folder/'profile.bin'):
        if not path.is_file() or path.stat().st_size < 1:
            raise ValueError(f"Import incomplete: {path.name}")
    records = []
    for file in sorted([*folder.rglob('*'), primary] +
                       ([models/Q38.replace('00001-', '00002-')] if kind == 'q38' else [])):
        if file.is_file():
            # The input hashes were checked before linking. Generated files have their own pins.
            pin = (SOURCES[kind+'/'+file.name][2] if file.name in files and
                   os.path.samefile(files[file.name], file) else digest(file))
            records.append(dict(path=file.relative_to(models).as_posix(), bytes=file.stat().st_size, sha256=pin))
    (folder/'prepared.json').write_text(json.dumps(dict(model=IDS[kind], files=records),indent=2), encoding='utf8')
    print('Prepared', kind, len(records), 'files', primary.name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('kind',choices=IDS)
    ap.add_argument('strata',type=Path)
    ap.add_argument('downloads',type=Path)
    ap.add_argument('models',type=Path)
    args = ap.parse_args()
    prepare(args.strata.resolve(), args.downloads.resolve(), args.models.resolve(), args.kind)
