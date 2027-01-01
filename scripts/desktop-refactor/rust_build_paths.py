"""Keep builder-local paths out of desktop executables without editing binaries."""
from __future__ import annotations

import mmap
import os
from pathlib import Path
import sys
import unicodedata

SEPARATOR = "\x1f"


def mappings(source, env):
    """Include lexical and physical names. rustc applies the last matching rule."""
    home = (env.get("USERPROFILE") if os.name == "nt" else None) or env.get("HOME")
    if not home:
        raise ValueError("Missing builder home")
    roots = {}
    for path, dest in (
        (home, "/build/user"),
        (env.get("CARGO_HOME") or os.path.join(home, ".cargo"), "/build/cargo"),
        (env.get("RUSTUP_HOME") or os.path.join(home, ".rustup"), "/build/rustup"),
        (source, "/build/source"),
    ):
        path = os.fspath(path)
        if not path or not os.path.isabs(path) or any(ord(c) < 32 for c in path):
            raise ValueError("Build roots must be absolute, single-line paths")
        for name in (os.path.normpath(path), os.path.realpath(path)):
            if name == os.path.dirname(name) or any(ord(c) < 32 for c in name):
                raise ValueError("Invalid build root")
            roots[name] = dest
    return sorted(roots.items(), key=lambda item: len(item[0]))


def encoded_flags(source, env):
    # Cargo gives encoded flags precedence. The unit separator keeps spaces
    # in checkout and user names inside the same argument on macOS.
    existing = env.get("CARGO_ENCODED_RUSTFLAGS")
    if existing is None:
        existing = SEPARATOR.join(env.get("RUSTFLAGS", "").split())
    flags = [existing] if existing else []
    flags += [f"--remap-path-prefix={path}={dest}" for path, dest in mappings(source, env)]
    return SEPARATOR.join(flags)


def check_binaries(source, env, binaries):
    """Check the delivered bytes, including literal paths injected outside rustc."""
    if not binaries:
        raise ValueError("Missing executable")
    paths = set()
    for path, _ in mappings(source, env):
        for spelling in {path.replace("/", "\\") + "\\", path.replace("\\", "/") + "/"}:
            paths.add(unicodedata.normalize("NFC", spelling).casefold())
            paths.add(unicodedata.normalize("NFC", spelling.replace("\\", "\\\\")).casefold())
    overlap = max(map(len, paths)) * 8 + 16
    for binary in map(Path, binaries):
        if binary.is_symlink() or not binary.is_file() or not binary.stat().st_size:
            raise ValueError("Expected a regular, non-empty executable")
        with binary.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for start in range(0, len(data), 1 << 20):
                chunk = data[start:start + (1 << 20) + overlap]
                # UTF-16 literals can start at either offset in an executable.
                for offset, encoding in ((0, "utf-8"), (0, "utf-16le"), (1, "utf-16le")):
                    text = chunk[offset:].decode(encoding, "replace")
                    if not any(separator in text for separator in ("/", "\\")):
                        continue
                    normalized = unicodedata.normalize("NFC", text).casefold()
                    if any(prefix in normalized for prefix in paths):
                        raise ValueError(f"Builder path in {binary.name}")


def main(argv):
    if len(argv) == 2 and argv[0] == "flags":
        sys.stdout.write(encoded_flags(argv[1], os.environ))
    elif len(argv) >= 3 and argv[0] == "check":
        check_binaries(argv[1], os.environ, argv[2:])
        print("BUILD_PATHS_OK", len(argv) - 2)
    else:
        raise ValueError("Use flags ROOT or check ROOT PROGRAM...")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError) as error:
        sys.exit(str(error))
