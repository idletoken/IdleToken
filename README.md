<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo.svg" alt="IdleToken" width="320">
  </picture>
</p>

[Chinese](README.zh-CN.md) · [Desktop guide](docs/user-guide.md) · [Build from source](docs/local-source-build.md) · [Security](SECURITY.md) · [Website](https://idletoken.ai)

# IdleToken lets you chat and code with a local model

Start a model once and use it in the desktop chat, a coding assistant or another application on the same computer. **Local inference requires no account.**

| What you want to do | Where to start |
| --- | --- |
| Install the full personal client | Open [Releases](https://github.com/idletoken/IdleToken/releases/latest) and choose the [installer for your system](docs/user-guide.md#install-the-personal-client) under **Assets**. The official build includes accounts, sharing and paid assistance. |
| Run the open source client | [Build the local desktop](#build-the-local-desktop) for chat and the local API. It works independently of the platform. |
| Connect a tool you already use | [Copy the settings](#connect-your-software) from the running service. |
| Upgrade an older installation | [Keep your model directory and check saved settings](docs/user-guide.md#upgrades-and-recovery). |

> This page describes the source on `main`. The latest installer may be from an earlier generation. Read its release notes before installing. The [previous desktop source](https://github.com/idletoken/IdleToken/tree/legacy/desktop-before-2026-12-31) remains available for existing installations.

## Start the service

1. Open **Service** if you built the desktop from source, or **Local AI** in the official app. On a metered connection, wait for the download estimate. Starting while the size is unknown can use tens of gigabytes. IdleToken checks for missing files again at startup.
2. Choose **Start service** once. IdleToken checks the hardware, selects a compatible model and backend, downloads missing files, verifies them and starts the service. You can follow progress or cancel. Verified files and usable partial downloads are kept.
3. Select **Start chatting** and send a short message. To choose a model, precision, context or resource ceiling yourself, stop the service and open **Customize**. If those settings cannot work together, the client explains the constraint.

The built-in catalog contains Qwen4-35B-A3B, Muse Glimmer 1.5 30B, Qwen3.8-Flash-Next and DeepSeek V4.1 Flash 1214. Basalt and Strata are the first supported backends. Current builds target compatible NVIDIA devices on Windows and Linux, and Apple silicon on macOS. A working combination depends on the model package, driver, backend build and available resources. See [how IdleToken chooses a model](client/local-engine/selection.md).

**Memory limits** require an approved build that can enforce them. The built-in combinations currently cannot. If you set a limit, the client keeps it and stops before downloading. You can review that choice under **Customize → Resource limits**.

## Connect your software

Choose **Connect an app** → **OpenAI** or **Claude Code** → **Copy for an agent**. Paste the instructions into your agent and name the application. For manual setup, use the **current model ID and port**. The OpenAI-compatible base URL ends in `/apps/openai/v1` and the Claude Code URL ends in `/apps/claude-code`.

After you copy a configuration, automatic selection keeps the model and port that the app expects. To switch models, pick one explicitly, restart the service and update the app with the new configuration.

The source build serves requests on loopback. Browser origins are rejected. The instructions never contain the local token. If authentication is enabled, set `IDLETOKEN_API_TOKEN` separately on your computer. [Test the connection](docs/user-guide.md#connect-an-application) with a short, non-sensitive message.

## Build the local desktop

Follow the [toolchain and hardware requirements](docs/local-source-build.md#prerequisites) first. Run these commands at the root of the public checkout. On Windows use `python` in place of `python3`.

```sh
python3 -B scripts/build_local.py test
python3 -B scripts/build_local.py build
python3 -B scripts/build_local.py seed
python3 -B scripts/build_local.py run
```

The first build can fetch dependencies and pinned backend inputs. Run `seed` before the first launch and after a component changes. Your locally built archives may have no matching download online. Models are separate. To reuse verified weights, select the writable folder with the [catalog](client/local-engine/catalog.json) file layout in **Settings**. See [offline inputs and auditing](docs/local-source-build.md#offline-inputs-and-audit).

## What is open source?

The local inference core builds independently under [Apache-2.0](LICENSE). It includes device detection, [selection](client/local-engine/selection.md), model and backend management, local optimizations, chat, application configuration and both API protocols. The same local inference code and reviewed model configurations power the official client.

The single official personal installer for each supported platform adds proprietary account, compute sharing, overflow assistance, platform communications and settlement features. These have separate permissions. Enterprise deployment uses a separate build. This repository builds the local application without an installer. A public commit identifies the open components only.

[Third-party notices](NOTICE) · [Report an issue](https://github.com/idletoken/IdleToken/issues) · [Community](https://discord.gg/XbaWCH4t2J)

Model weights and native dependencies retain their own terms. Review their notices before redistributing a build. When filing an issue, include your operating system, device type and the error code. Remove personal paths, prompts and credentials.
