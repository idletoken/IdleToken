# Optional Strata backends on Windows

This is a developer preview for one NVIDIA GPU on Windows x64. Normal startup uses llama.cpp. Installing files alone does not enable Strata. Existing preferences without an explicit `strataEnabled: true` also start on llama.cpp.

| Selection | Engine | Service and fallback |
| --- | --- | --- |
| Existing GGUF profiles | llama.cpp | Existing context tiers and launch path |
| [Muse Glimmer 1.5 30B IQ3_XXS](../models/muse-glimmer-1.5-30b-gsq-rco.json) | llama.cpp or **Auto · Prefer Strata** | Single node, 8192 tokens, FP16 KV. Auto uses Glimmer for compatible text requests. |
| Qwen4-35B-A3B Compact-v2 | Explicit installed Strata profile | 8192 tokens, INT8 KV, one slot. Requires the protected coordinator and private engine socket. |
| Qwen3.8-Flash-Next Q2_0 | Explicit installed Strata profile | Same context and KV, loopback only. No provider, platform socket, LAN service or borrowing. |

Start Muse from the desktop model picker. Choose the backend before starting the service. Use the separate installed-profile buttons for Qwen. Check `inference_backend` and `engine_state` in the desktop or at `/idletoken/v1/stats`. Changing engines does not grant permission to share or borrow.

The coordinator remains responsible for authentication, admission, token counting and usage. A missing or unverified Glimmer package leaves Muse on llama.cpp. For incompatible generation constraints, the coordinator switches before generation, recalculates the prompt cost and stays on llama.cpp for the session. This reload can take time. A failure after dispatch does not replay a request. A bad model, failed authentication or insufficient resources can still stop a request.

Qwen needs Strata's native expert files. A dense component or one GGUF shard cannot serve as a standalone fallback. Invalid installations and unsupported requests, including images, grammar and forced tool choices, fail explicitly. Stop the service and choose a regular GGUF to switch back. The Qwen bridge uses a private socket and keeps prompt and conversation caches disabled.

## Build a local review copy

Use a separate staging directory and a regular Windows developer build of IdleToken. Build the server from the project's pinned llama.cpp with the complete patch series via `scripts\build_llamacpp_win.bat`. The added patches cover the Glimmer subprocess (0059), constraint preflight (0060) and raw completion token IDs (0061). Rebuild the worker and coordinator too. Keep the normal server digest, platform agent, runtime DLLs and licenses alongside the executables.

### Muse

1. Obtain [the Windows CUDA 13 Glimmer archive](https://github.com/Niko1221/Strata/releases/download/v0.2.41/strata-glimmer-0.1.93-windows-x86_64-cuda-cuda13.tar.gz) from Strata v0.2.41. Its SHA-256 is `a01624a319900f0c64a43fd232bf07168ea10ad6ce33cc13c3de205647a58556`. Extract into an empty directory.
2. To include the optional component in Windows release preparation, set `IDLETOKEN_STRATA_GLIMMER_DIR` to that directory. For a local copy, run the following from the repository root. Define `$app` as the absolute path of the staging app folder and `$glimmer` as the extracted directory.

```powershell
. .\scripts\strata\windows_package.ps1
Copy-GlimmerPackage -Source $glimmer -Destination "$app\strata-glimmer"
Test-GlimmerPackage -Source "$app\strata-glimmer"
```

3. Use the exact file, revision and SHA-256 in the Muse manifest above. The service window is 8192, independent of the training context. The profile requires a single discrete CUDA GPU and enough memory for the model and workspace.

### Qwen developer package

Use an empty workspace on one NTFS volume. Set `$stage` to its absolute path and place the app in `$stage\IdleToken`. Complete the Glimmer packaging step above for the verified VC++ runtime and notices. Keep `$stage\models` next to the app. The import uses hard links and records absolute paths. Moving the files requires a fresh import and pin. The standard installer does not bundle Qwen.

Use a clean, detached Strata checkout, without extra files or bytecode under its terminal and notices directories. Keep the Python 3.12 venv outside that checkout. Run the following in PowerShell from the IdleToken repository root. The fetch step downloads multi-gigabyte public assets listed in [sources.json](../scripts/strata/qwen/sources.json). Skip it for an existing verified cache.

```powershell
$app = "$stage\IdleToken"
$src = "$stage\Strata"
$py = "$stage\venv\Scripts\python.exe"
$q = ".\scripts\strata\qwen"
git clone --no-checkout https://github.com/Niko1221/Strata.git $src
git -C $src config core.autocrlf false
git -C $src checkout --detach b931c30634583e5db46bb8ef95433b13d588c249
py -3.12 -m venv "$stage\venv"
& $py -m pip install -r "$src\terminal\requirements.txt"
& $py -B "$q\fetch.py" "$stage\downloads" --kind q4
& $py -B "$q\prepare.py" q4 $src "$stage\downloads" "$stage\models"
& $py -B "$q\package.py" $src "$stage\downloads" $app "$stage\models" "$stage\pins"
$env:IDLETOKEN_QWEN_PIN_DIR = "$stage\pins"
.\scripts\build_coord_win.bat
if ($LASTEXITCODE) { throw "Coordinator build failed" }
Copy-Item .\idletoken-coord.exe $app
Remove-Item Env:IDLETOKEN_QWEN_PIN_DIR
```

The packager checks a fixed dependency set, source revision, engine components and model descriptors. Use only your own freshly prepared inputs. The generated pin binds this coordinator to the local runtime and model inventory. It cannot establish the provenance of a third-party staging directory. Only use `--seal-only` on a trusted build after a deliberate change. Rebuild the coordinator after every seal.

For Flash-Next, review the [Qwen Community License, section 2](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/LICENSE) first. Certain commercial services require a separate grant. The default fetch excludes Flash. For local testing use `--kind q38` and `prepare.py q38` before packaging. To include both, fetch `--kind both` and run both imports. An optional pre-verified MTP tensor set can be installed with `flash_draft.py <strata> <tensors_root> <models>` before sealing. See [NOTICE](../NOTICE) for component and weight terms. This repository contains no engine archives or model weights.

## Verification and rollback

- Run `idletoken-coord.exe --selftest`. Set `IDLETOKEN_TEST_COORD`, `IDLETOKEN_TEST_SERVER`, `IDLETOKEN_TEST_GGUF` and `IDLETOKEN_TEST_MOCK` to absolute paths. Use the Muse GGUF and build the protocol double with `cl /EHsc /MT scripts\strata\mock_glimmer.cpp /Fe:mock.exe`. Run `py -3.12 -B -m unittest discover -s scripts\strata -p "test_*.py" -v`.
- Set `$env:PYTHONPATH = "$src\terminal"` and run `& $py -B "$q\test_bridge.py" -v` on Windows. Keep test dependencies out of the packaging venv.
- In a separate Python environment with PyNaCl, run `python scripts\strata\desktop_smoke.py <app> <primary-gguf> --mode auto` on a free GPU. Use `absent`, `llama` or `tool` for the other Muse paths. For Qwen, specify its primary file and mode `q4` or `q38`. The script uses a temporary profile. Shared tests send a sealed job to a loopback test gateway and reconcile usage counters. Flash runs only local requests. These tests do not establish live settlement, performance, quality parity or long-running reliability.
- To roll back, stop the service, choose llama.cpp and a supported GGUF, and restart. For a stock build, omit the optional directories and both build variables. To remove the integration entirely, revert the integration commit and rebuild the app, server, coordinator and worker together.
