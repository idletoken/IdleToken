# Build and run the local desktop

The public source builds the **local desktop executable** for development. No account, private repository, online service key or installer tooling is required. This is a source workflow. The personal installer also contains proprietary features. The public commit identifies its local inference code only. See the [overview](../README.md), [security notes](../SECURITY.md) and [notices](../NOTICE).

## Prerequisites

Use a native host with Python 3.11 or newer, curl, Node.js 22 or 24, pnpm 10 or 11, Rust stable, Cargo and a C compiler. Use the checked-in lockfiles. The desktop uses Tauri 2 and the operating system webview.

| Build host | Additional requirements |
| --- | --- |
| macOS on Apple Silicon | Xcode Command Line Tools, Metal and Make |
| Linux arm64 or x86-64 | Make, pkg-config, GTK 3 and WebKitGTK 4.1 development libraries, a desktop session to run the UI |
| Windows 10 or 11 x64 | MSVC and Windows SDK, WebView2, MinGW-w64 GCC and windres on PATH, PowerShell |

The local coordinator can be compiled separately with `python3 -B scripts/build_local.py coord`. The Linux probe loads NVML from the NVIDIA driver when available. Building that probe needs no CUDA SDK or NVML development headers. Use a compatible glibc environment for the packaged NVIDIA libraries. A static musl coordinator can check portable CPU paths only.

The coordinator supervises its adapter and native descendants during startup, generation and shutdown. Windows requires support for attaching a process to a Job Object at creation. Launch fails if the system or a parent job prevents this. On POSIX a dedicated process in the adapter's group watches a pipe owned by the coordinator. The group is reaped if the coordinator disappears during startup.

The desktop and coordinator hold separate operating system locks in the application's `installation-v1` directory. After a crash, a replacement waits for the previous coordinator to exit before recovering a trial or modifying installed files. If you see `DEPLOYMENT_BUSY`, let shutdown finish and retry. Leave the lock files in place. They are reusable after the owning processes exit. Avoid writing the same model folder from two applications at once.

For the pinned Linux and Windows releases install CUDA Toolkit 13, a supported C++20 compiler, Ninja and CMake 3.24+. Point `IDLETOKEN_CUDA13_ROOT` at the CUDA 13 toolkit. The x64 builds also need CUDA 12.9 for the compatibility components. Set `CUDACXX` to the 12.9 nvcc executable. Windows uses the matching Visual Studio C++ tools. See the [CUDA recipes](../scripts/desktop-kv/build.py) and [legacy device recipe](../client/local-engine/build_cuda12.py). These toolkits are used to build the native components. Local inference on a supported installed system uses the packaged runtime libraries and the system driver.

On Linux the pinned Basalt sources require GCC 13 or newer when using GCC. Match the CUDA host compiler to that toolchain. Check that the C++ standard library available on the target provides the symbols used by the build, including those for `std::format`. For a separate toolchain, set `CMAKE_TOOLCHAIN_FILE` to a trusted local file that sets `CMAKE_C_COMPILER`, `CMAKE_CXX_COMPILER` and `CMAKE_CUDA_HOST_COMPILER`. Keep the system compiler installed. Verify every staged program and library on the target before use.

For both Linux arm64 and x86-64, keep the target sysroot and linker compatible with glibc 2.35. Staging rejects native programs or private libraries that require a newer GLIBC symbol version. Check each staged ELF with `readelf --version-info`. On x86-64, use an assembler that recognizes `vpdpbssd`. The Ubuntu 22.04 build passed with GNU as 2.42. Version 2.38 rejected that instruction.

The Ampere and Ada ports also require the locked upstream releases and the two commit archives in the [Linux build recipe](../client/local-engine/build_linux_ports.py). Copy those archives into the stage cache under the exact filenames returned by `Port.source()` before an offline build. The recipe checks the accompanying server, profiles and licenses against each matching source tree, then uses CUDA 13 to build the SM 86 and SM 89 executables separately. Keep `cuobjdump` beside `nvcc`. A missing or modified dependency stops the build. No compiler runs on an installed client.

## From a clean checkout

Run from the root of the independent source tree. On Windows replace `python3` with `python`. The commands below build no installer and start no inference until you choose Start service in the desktop.

```sh
python3 -B scripts/build_local.py test
python3 -B scripts/build_local.py build
python3 -B scripts/build_local.py seed
python3 -B scripts/build_local.py run
```

1. `test` compiles the local coordinator, runs the offline Python tests and synthetic CPU smoke tests, and runs Cargo tests. The tests need temporary loopback ports. The synthetic backend has no model, weights or GPU dependency. It cannot enter a release component. A first run can need Cargo dependencies.
2. `build` installs the pinned frontend dependencies, runs TypeScript and Vite, builds the native desktop and audits its inputs and outputs. The [build script](../scripts/build_local.py) keeps Tauri's development layout at `client/src-tauri/target/release`. Keep the entire release directory together, including hidden files. On Linux, losing the original `.cargo-lock` can break resource lookup. The component archives are under `client/src-tauri/target/release/components/<target>`.
3. Run `seed` before the first launch and after rebuilding components. An unpublished or locally compiled archive may have no matching online copy. This step checks the compressed stream, manifest and members, then imports missing archives into your local cache. The host checks the files again and assembles the selected component. [Strata conversion storage](../client/local-engine/strata_cache.md) is tracked separately from the original weights.
4. `run` starts the desktop. In Settings, choose a model folder you can write to or allow room for a download. Keep the exact relative file names from the [catalog](../client/local-engine/catalog.json). Use ordinary files with no symlinks or extra hard links. A read-only volume, an upstream cache root or a single arbitrary GGUF file will not work. Check the estimate before you start. A model can require tens of gigabytes. You can follow the transfer or cancel.

The host stores its application data under `ai.idletoken.local` in the system local data directory. This separates the development cache from installed clients. On Linux this directory is under `XDG_DATA_HOME` or `~/.local/share`, on Windows under `LOCALAPPDATA` and on macOS under `~/Library/Application Support`. An API token remains in the running session. If required, enter it again after restart or explicitly disable authentication.

Model files are a separate resource. Two builds running as the same user coordinate writes with operating system locks in `.idletoken/model-locks-v1` under the user's home directory. A parent folder and a model subfolder can overlap even through different names. Close the other writer and let its adapter exit before retrying. Do not clear the model directory, lock files or transfer fragments.

### Local build recovery

Close the desktop and wait for its coordinator to exit. Run `python3 -B scripts/build_local.py audit` and stop if any build files fail verification. Then repeat `python3 -B scripts/build_local.py seed`. It preserves installed files. If an installed component has missing, extra or damaged members, the command can place a verified archive beside it. The host checks and repairs the component when needed.

If `seed` reports an unverified transfer, the original file is still in `inference-v1` under the local application's data directory. Never mark it complete or edit it in place. Keep usable partial downloads for normal resumption. For a disconnected recovery with no available matching source, use a fresh private development profile and repeat `seed` there. Keep the original profile and model folder. Stop if a cache path is linked or owned by another user.

## Offline inputs and audit

The [runtime lock](../client/local-engine/runtime.lock.json) pins upstream archives. The desktop also carries the [catalog](../client/local-engine/catalog.json), [performance evidence](../client/local-engine/performance.json) and [adapter list](../client/local-engine/bootstrap.list). The first native build may fetch pinned archives. The stage cache defaults to `~/.cache/idletoken/runtime`. Set `IDLETOKEN_RUNTIME_CACHE` to choose another cache directory.

With complete caches, use `test --offline` and `build --offline`. These require local Cargo and pnpm inputs and set `IDLETOKEN_RUNTIME_OFFLINE=1`. Some pnpm versions consult the registry for supply-chain metadata even with cached packages. For a disconnected build, provision all package metadata and use a verified offline toolchain and network policy. Stop on missing or mismatched inputs. No model is downloaded by the build.

The build flag `--offline` applies to the build tools. The running desktop can request planning metadata while you browse. Starting the service can fetch missing weights from Hugging Face, HF Mirror or a separately pinned ModelScope revision. For a disconnected launch, prepare the matching components, model shards and metadata in advance. If all sources lack a pinned revision, check the catalog and the files available to you before retrying.

Run `python3 -B scripts/build_local.py audit` to repeat the [artifact checks](../scripts/audit_local.py). The report at `client/src-tauri/target/release/local-audit.json` records binary and lockfile digests and dependency declarations for this host. Keep upstream license files and review redistribution terms for each engine, library and model. A successful scan checks the supplied files and metadata. It cannot grant redistribution rights or certify an official installer.

### Reusing a reviewed native build

An optional shortcut applies when rebuilding the desktop on the same host with unchanged native inputs. Start with a clean source checkout, the previous independent local release and its separately recorded SHA-256 values for the component index and `client/src-tauri/target/release/local-audit.json`. Keep both trees private and free of other writers. Use the full build above if you cannot establish the provenance of either value, if the target or native recipe changed, or if any check fails. Official packages and third-party caches are ineligible.

For example, on Linux x86-64 set `PREVIOUS` to the absolute path of the previous checkout and supply the two reviewed digests. Run these commands from the new checkout.

```sh
python3 -IBS scripts/verified_local_stage.py --target linux-x64 \
  --source-root "$PREVIOUS" --reviewed-index-sha256 "$INDEX_SHA" \
  --reviewed-audit-sha256 "$AUDIT_SHA"
```

Record the digest printed after `LOCAL_STAGE_WITNESS_OK linux-x64` as `WITNESS`. Copy only `client/src-tauri/runtime/local` and `client/src-tauri/target/release/components/linux-x64` to the same empty paths in the new checkout. Preserve modes. Use independent copies, without links to the previous checkout. Substitute the host target in both the command and the path on other systems.

```sh
python3 -IBS scripts/verified_local_stage.py --target linux-x64 --verify "$WITNESS"
IDLETOKEN_REVIEWED_LOCAL_SHA256="$WITNESS" python3 -B scripts/build_local.py build --offline
python3 -B scripts/build_local.py audit
```

The verifier compares the recipe, runtime inventories and native build receipts, then checks each compressed asset and its contents. Keep the new audit and index digests with the build record. Scope the environment variable to this one native release build. A witness is a local integrity check and cannot establish publisher identity.

## Runtime checks

After startup verify the running model, precision and context. Send a short local chat message, cancel a longer response, and use both connection examples from the active service. Check the base paths `/apps/openai/v1` and `/apps/claude-code`. If the port changes, refresh the copied configuration. The [selection notes](../client/local-engine/selection.md) describe how resource ceilings and capability checks constrain the automatic choice.

The local build shares the device probe, planner, adapter inputs, engine optimizations, chat and API conversion code with the official desktop. It uses a coordinator linked only with local dependencies. It has no account commands, remote inference protocol or platform processes. Independent distribution is optional. Builds without configured public trust roots use the compiled catalog.
