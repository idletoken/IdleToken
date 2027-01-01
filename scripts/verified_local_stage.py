#!/usr/bin/env python3
"""Review native output of an independent local desktop before a host-only rebuild.

Use -IBS in a trusted source checkout. Capture only after a full build and
independent review of both output pins on the same machine. The old checkout
is data, never an import path. Keep both trees exclusive until the build and
its fresh local audit finish. Nothing is installed, copied or downloaded here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
    raise RuntimeError("Run the local stage verifier with python -IBS")
PIN = "IDLETOKEN_REVIEWED_LOCAL_SHA256"
if "IDLETOKEN_DISTRIBUTION" in os.environ or "IDLETOKEN_REVIEWED_STAGE_SHA256" in os.environ:
    raise ValueError("Unexpected build input")

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "client/local-engine"
sys.path.insert(0, str(ROOT / "scripts"))
import audit_local as audit
from audit_local import packs, require, stage, stamp, Review

REQUIRED_FILES = (
    "terminal/third_party/strata-gguf-py/gguf/__init__.py",
    "terminal/serve/server.py", "packages/numpy/__init__.py", "terminal/LICENSE",
    "terminal/serve/structured.py", "packages/jsonschema/__init__.py",
    "packages/jsonschema_specifications/__init__.py", "packages/referencing/__init__.py",
    "packages/rpds/__init__.py", "packages/attrs/__init__.py", "packages/typing_extensions.py",
)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate metadata field")
    return result


def checked_sha(value):
    require(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value),
            "Supply an independently reviewed SHA-256")
    return value


def local_host(root, review):
    host = review.folder(review.folder(root) / "client/src-tauri")
    config = json.loads(review.file(host / "tauri.conf.json", limit=1 << 20), object_pairs_hook=unique)
    bundle = config["bundle"]
    require(config["identifier"] == "ai.idletoken.local" and bundle["active"] is False
            and bundle["createUpdaterArtifacts"] is False and bundle["resources"] == ["runtime/local/"]
            and bundle["externalBin"] == ["binaries/idletoken-coord"]
            and re.match(rb'\s*\[package\]\s*name\s*=\s*"idletoken-local"\s*\n',
                         review.file(host / "Cargo.toml", limit=1 << 20)),
            "Use the independent local desktop only")
    return host


def recipe(target, bootstrap, root, review):
    CLIENT = ROOT / "client"
    inputs = [SOURCE / name for name in (*bootstrap, "stage.py", "component_packs.py",
                                          "public_payload/__init__.py")]
    inputs.append(CLIENT / "package.json")
    if target.startswith("linux-"):
        inputs.append(SOURCE / "build_linux_ports.py")
    if target.endswith("-x64"):
        inputs.append(SOURCE / "build_cuda12.py")
    if target == "windows-x64":
        inputs += [CLIENT / "src-tauri/icons/icon.ico",
                   CLIENT.parent / "scripts/windows_release_identity.ps1"]
    if target.startswith("linux-") or target == "windows-x64":
        owner = stage.owner_recipe()
        inputs.extend(owner.HERE / name for name in owner.RECIPE)
        inputs.extend((SOURCE / "notices").glob("*.txt"))
    result = {}
    for path in inputs:
        name = path.relative_to(ROOT).as_posix()
        size, _, result[name] = review.file(root / name)
        require(size, "Missing recipe input")
    return result


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True,
                                     separators=(",", ":")).encode("ascii")).hexdigest()


def check_native_builds(target, root, index, review):
    """Match receipts to the executable digests in the independently pinned index."""
    if target == "macos-arm64":
        return

    def program(name):
        row, = (item for item in index["packs"][name]["files"] if item["executable"])
        return row["sha256"]

    def marker(name, path, expected):
        raw = (json.dumps(expected, sort_keys=True, separators=(",", ":")) + os.linesep).encode("ascii")
        require(dict(path=path, executable=False, bytes=len(raw),
                     sha256=hashlib.sha256(raw).hexdigest()) in index["packs"][name]["files"],
                "Native receipt differs from the reviewed recipe: " + name)

    owner = stage.owner_recipe()
    for name in owner.PROGRAMS:
        expected = dict(protocol="ITKV1", component=name, target=target, recipeSha256=owner.recipe_digest(target),
                        programSha256=program(name),
                        sourceSha256=owner.BASALT_SOURCE["sha256"] if name == "basalt" else owner.STRATA_SOURCE)
        marker(name, name + "/owner-kv-v1.json", expected)
    if target == "linux-x64":
        import build_linux_ports
        for name, port in build_linux_ports.PORTS.items():
            pin = stage.LOCK[target][name]
            marker(name, f"sm{port.cc}/basalt/linux-build-v1.json", dict(
                schema=1, target=target, component=name, cc=port.cc,
                tag=port.tag, commit=port.commit, sourceSha256=port.sha256,
                upstreamSha256=pin["sha256"], upstreamProgramSha256=pin["programSha256"],
                supportSha256=port.support, programSha256=program(name),
                recipeSha256=packs.digest(SOURCE / "build_linux_ports.py")))
    if target in stage.strata_runtime.CUDA12["targets"]:
        expected = {}
        for family in stage.strata_runtime.CUDA12["sm60Families"]:
            name = stage.strata_runtime.component(family, 60)
            expected[name] = (60, stage.LOCK["source"]["sha256"])
        pin = stage.LOCK[target]["lapilli"]
        if pin.get("build"):
            expected["lapilli"] = (70, pin["sha256"])
        raw = review.file(root / "native-builds.json", limit=64 << 10)
        receipts = json.loads(raw, object_pairs_hook=unique)
        canonical = (json.dumps(receipts, sort_keys=True, indent=2) + "\n").replace("\n", os.linesep)
        require(raw == canonical.encode("ascii") and isinstance(receipts, dict)
                and all(type(row.get("cc")) is int for row in receipts.values()),
                "Noncanonical CUDA 12 receipts")
        require(receipts == {name: dict(cc=cc, sourceSha256=source, programSha256=program(name),
                                        recipeSha256=packs.digest(SOURCE / "build_cuda12.py"))
                             for name, (cc, source) in expected.items()}, "Unexpected CUDA 12 receipts")


def binary(path, name, pin, review):
    links = path.lstat().st_nlink
    if links == 2 and name == "idletoken-local":
        # Cargo can publish the host as a second link to its hashed output.
        deps = review.folder(path.parent / "deps")
        pattern = r"idletoken_local-[0-9a-f]{16}" + re.escape(path.suffix)
        twin, = (p for p in deps.iterdir() if re.fullmatch(pattern, p.name)
                 and os.path.samestat(path.lstat(), p.lstat()))
        require(stamp(review.observe(twin, links=2)) == stamp(review.observe(path, links=2)),
                "Unexpected Cargo output link")
    else:
        require(links == 1, "Unexpected desktop link")
    require(review.file(path, links=links)[2] == checked_sha(pin), "Unexpected desktop binary")
    audit.check_file(path, "desktop-binary" + path.suffix)


def capture(root, target, files, index_pin, audit_pin, review):
    """Read only a completed local release and its separately reviewed audit."""
    host = root / "client/src-tauri"
    output = review.folder(host / "target/release")
    triples = {"linux-x64": ["x86_64-unknown-linux-gnu"], "linux-arm64": ["aarch64-unknown-linux-gnu"],
               "macos-arm64": ["aarch64-apple-darwin"],
               "windows-x64": ["x86_64-pc-windows-msvc", "x86_64-pc-windows-gnu"]}
    suffix = ".exe" if target == "windows-x64" else ""
    sidecar, = review.folder(host / "binaries").iterdir()
    triple, = (t for t in triples[target] if sidecar.name == "idletoken-coord-" + t + suffix)
    review.observe(sidecar)
    audit.layout(host, target, triple)

    raw = review.file(output / "local-audit.json", limit=8 << 20)
    require(hashlib.sha256(raw).hexdigest() == checked_sha(audit_pin), "Unreviewed local audit")
    record = json.loads(raw, object_pairs_hook=unique)
    require(set(record) == {"components", "frontend", "runtime", "manifests", "dependencies"}
            and record["components"] == checked_sha(index_pin)
            and type(record["runtime"]) is int and type(record["frontend"]) is int
            and record["runtime"] == sum(row is not None for row in files.values())
            and record["frontend"] == audit.inspect_tree(review.folder(root / "client/dist")),
            "Wrong local release audit")
    deps = record["dependencies"]
    require(isinstance(deps, dict)
            and all(isinstance(value, str) and value.strip() and value.upper() != "UNLICENSED"
                    for value in deps.values())
            and all(any(key.startswith(kind + "/") for key in deps) for kind in ("cargo", "npm", "python")),
            "Missing local dependencies")
    hosts = {"idletoken-local", "idletoken-coord"}
    inputs = {"LICENSE", "NOTICE", "vendor/ds4/LICENSE", "client/public/fonts/desktop-fonts-OFL.txt",
              "client/public/fonts/noto-sans-sc-OFL.txt", "client/pnpm-lock.yaml",
              "client/src-tauri/Cargo.lock", "client/local-engine/runtime.lock.json"}
    manifest = record["manifests"]
    require(set(manifest) == inputs | hosts, "Unexpected local release manifest")
    for name in inputs:
        require(review.file(root / name)[2] == checked_sha(manifest[name]), "Stale source receipt")
    for name in hosts:
        binary(output / (name + suffix), name, manifest[name], review)
    review.release_runtime(host, files, required=True)


def check(target, *, source=None, reviewed_index=None, reviewed_audit=None, verify=None):
    require(target == stage.basalt_runtime.TARGET and target in stage.LOCK,
            "Review on the original local build platform")
    if verify is not None:
        checked_sha(verify)
        require(source is None and reviewed_index is None and reviewed_audit is None,
                "Choose a single review mode")
    else:
        checked_sha(reviewed_index)
        checked_sha(reviewed_audit)

    review = Review()
    local_host(ROOT, review)
    source = source or ROOT
    host = local_host(source, review)
    bootstrap = stage.bootstrap_files()
    inputs = recipe(target, bootstrap, ROOT, review)
    if source != ROOT:
        require(source not in ROOT.parents and ROOT not in source.parents
                and recipe(target, bootstrap, source, review) == inputs, "Different build inputs")

    runtime = host / "runtime/local"
    assets = host / "target/release/components" / target
    for folder in (runtime, assets):
        require([p.name for p in review.folder(folder.parent).iterdir()] == [folder.name],
                "Unexpected resource folder")
        review.folder(folder)

    files = review.inventory(runtime)
    receipts = {"native-builds.json"} if target in stage.strata_runtime.CUDA12["targets"] else set()
    require({name for name in files if "/" not in name} ==
            {*bootstrap, "python", "packages", "terminal", ".idletoken-runtime", packs.INDEX, *receipts},
            "Unexpected local runtime layout")
    for name in bootstrap:
        require(files[name] and files[name][2] == inputs["client/local-engine/" + name],
                "Changed local bootstrap")
    interpreter = "python/idletoken-local.exe" if target == "windows-x64" else "python/bin/idletoken-local"
    for name in (interpreter, interpreter + ".sha256", *REQUIRED_FILES, *receipts):
        require(files.get(name) and files[name][0], "Incomplete runtime: " + name)
    require(files[interpreter][1] and
            review.file(runtime / (interpreter + ".sha256"), limit=128) ==
            (files[interpreter][2] + os.linesep).encode("ascii"), "Invalid interpreter")
    require(review.file(runtime / ".idletoken-runtime", limit=128) == (target + os.linesep).encode("ascii"),
            "Wrong runtime target")

    raw = review.file(runtime / packs.INDEX, limit=16 << 20)
    index_sha = hashlib.sha256(raw).hexdigest()
    require(index_sha == files[packs.INDEX][2] and raw == review.file(assets / packs.INDEX, limit=16 << 20),
            "Component indexes differ")
    witness = fingerprint(dict(schema=1, product="local", target=target, inputs=inputs, runtime=files))
    if verify is None:
        require(reviewed_index == index_sha, "Unreviewed component index")
        capture(source, target, files, reviewed_index, reviewed_audit, review)
    else:
        require(verify == witness, "Reviewed runtime or build inputs changed")
        review.release_runtime(host, files, required=False)

    index = json.loads(raw, object_pairs_hook=unique)
    packs.check_index(index, target)
    check_native_builds(target, runtime, index, review)
    expected = {packs.INDEX} | {packs.filename(target, item) for item in index["packs"].values()}
    require({p.name for p in assets.iterdir()} == expected, "Unexpected component inventory")
    for name in expected:
        review.observe(assets / name)
    # Recheck every compressed object, its members and the local payload policy.
    audit.inspect_tree(runtime)
    packs.verify_assets(index, assets)
    require(recipe(target, bootstrap, ROOT, review) == inputs, "Recipe changed during review")
    review.finish()
    return witness


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--target", required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--reviewed-index-sha256")
    parser.add_argument("--reviewed-audit-sha256")
    parser.add_argument("--verify")
    options = parser.parse_args()
    verify = options.verify
    if PIN in os.environ:
        require(verify is None or verify == os.environ[PIN], "Conflicting local review pins")
        verify = checked_sha(os.environ[PIN])
    witness = check(options.target, source=options.source_root, verify=verify,
                    reviewed_index=options.reviewed_index_sha256, reviewed_audit=options.reviewed_audit_sha256)
    print("LOCAL_STAGE_WITNESS_OK" if verify is None else "REVIEWED_LOCAL_STAGE_OK",
          options.target, witness)


if __name__ == "__main__":
    main()
