"""Fetch pinned public Strata text assets with resumable, verified range downloads.
No user logins, APIs, model execution or auto-update. See docs/strata.md.
"""
import argparse
import concurrent.futures
from pathlib import Path
import shutil
import subprocess
import threading
import time
from urllib.parse import urlsplit

from prepare import SOURCES, digest, flash_license_notice, verified

CHUNK = 64 << 20


def transfer(root, key, jobs, proxy):
    url, size, sha = SOURCES[key]
    if urlsplit(url).scheme != "https" or urlsplit(url).hostname not in {"huggingface.co", "github.com"}:
        raise ValueError("Unexpected source host")
    dest = root / key
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        verified(root,key)
        print("already verified",key,flush=True)
        return
    part = Path(str(dest)+".part")
    done = Path(str(dest)+".done")
    if not part.exists():
        if done.exists():
            raise FileExistsError(f"Orphaned resume ledger: {done}")
        with part.open("xb") as f:
            f.truncate(size)
    if part.stat().st_size != size:
        raise ValueError(f"Wrong partial size: {part}")
    chunks = (size+CHUNK-1)//CHUNK
    completed = set(map(int,done.read_text().split())) if done.exists() else set()
    lock = threading.Lock()
    def piece(i):
        if i in completed:
            return
        a, b = i*CHUNK, min(size,(i+1)*CHUNK)-1
        tmp = Path(str(dest)+f".{i}.tmp")
        cmd = ["curl.exe","-q","-fsSL","--proto","=https","--proto-redir","=https",
               "--connect-timeout","20","--max-time","280","--speed-limit","65536",
               "--speed-time","45","--max-filesize",str(b-a+1),"-r",f"{a}-{b}",
               "-w","%{http_code}","-o",str(tmp)]
        if proxy:
            cmd += ["--proxy",proxy]
        for n in range(7):
            result = subprocess.run(cmd+[url],capture_output=True)
            if (result.returncode == 0 and (result.stdout==b"206" or
                    (chunks==1 and result.stdout==b"200")) and tmp.stat().st_size==b-a+1):
                with lock:
                    with part.open("r+b") as dst, tmp.open("rb") as src:
                        dst.seek(a)
                        shutil.copyfileobj(src,dst,1<<20)
                    tmp.unlink()
                    with done.open("a") as f:
                        print(i,file=f)
                    completed.add(i)
                    print(key,len(completed),chunks,flush=True)
                return
            if result.stdout in (b"401",b"403",b"404"):
                break
            time.sleep(2*(n+1))
        raise RuntimeError(f"Download failed: {key}, chunk {i}. Re-run to resume.")
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        list(pool.map(piece,range(chunks)))
    if digest(part) != sha:
        raise ValueError(f"Bad digest for {key}. Move its .part and .done files aside before retrying.")
    part.rename(dest)
    print("verified",key,sha,flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("downloads",type=Path)
    ap.add_argument("--kind", choices=["q4", "q38", "both"], default="q4",
                    help="Default q4. Selecting q38 or both includes Flash-Next "
                         "weights under the Qwen Community License.")
    ap.add_argument("--proxy",help="Optional unauthenticated HTTP(S) proxy")
    ap.add_argument("--jobs",type=int,choices=range(1,11),default=4)
    args = ap.parse_args()
    if args.proxy and (urlsplit(args.proxy).scheme not in ("http","https") or
                       urlsplit(args.proxy).username is not None):
        ap.error("Supply only an unauthenticated proxy address")
    if args.kind in ("q38", "both"):
        flash_license_notice()
    for key in sorted(SOURCES,key=lambda k:SOURCES[k][1]):
        kind = {"engine.tar.gz": "q38", "q4-engine.tar.gz": "q4"}.get(key,key.split("/")[0])
        if args.kind in (kind,"both"):
            transfer(args.downloads.resolve(),key,args.jobs,args.proxy)
