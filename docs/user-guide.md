# IdleToken desktop guide

[Guide in Simplified Chinese](../README.zh-CN.md#desktop-guide)

This guide describes the current source tree. Check the notes for your installed version before upgrading. You can run a model and connect a local application without an account.

## Install the personal client

Expand **Assets** on the [official releases page](https://github.com/idletoken/IdleToken/releases). Choose the installer for your operating system and processor. Skip the source archives and any separate runtime components. Verify the published checksum before installing. If the checksum differs or a signature check fails, stop and obtain a verified copy.

| Computer | File | Installation |
| --- | --- | --- |
| Windows x64 | `_x64-setup.exe` | Check that Microsoft Edge WebView2 Runtime is installed. Run the installer and launch IdleToken from the Start menu. |
| Apple silicon Mac | `_aarch64.dmg` | Open the disk image and drag IdleToken to Applications |
| Debian or Ubuntu | `_amd64.deb` or `_arm64.deb` | Open the matching package with your package manager |
| RPM-based Linux | `.x86_64.rpm` or `.aarch64.rpm` | Install the matching RPM with your package manager |

Linux requires glibc 2.35 or later and the desktop libraries listed by the package. The built-in NVIDIA configurations require at least 8,000,000,000 bytes of physical video memory, a supported architecture and a compatible driver. Apple silicon uses one shared memory pool. Actual requirements vary with the model, precision, context length and available disk space. Detection alone does not establish that a compatible backend is available.

On Windows, exit the previous version before upgrading. An older per-user installation, its startup settings and your data remain in place. Check your startup apps to avoid running both versions.

There is one personal edition for each target. It includes the proprietary account and sharing features. The [local source build](local-source-build.md) runs independently. Enterprise users should install their organization's separate client and use the assigned site.

## Start a local service

1. Open **Local AI** in the personal client or **Service** in the local source build. Check the estimated download and available disk space. **On a metered connection, check how much data you have left before starting.** If the estimate is pending or unavailable, starting may download tens of gigabytes. Even a zero estimate can change if the startup check finds missing or damaged files.
2. Choose **Start service** once to authorize the required downloads. IdleToken checks the device, selects a compatible model and backend, downloads and verifies missing files, then starts the service. Even large downloads begin without a second prompt. You can leave the page and return to the same task. Cancelling keeps verified files and usable partial downloads.
3. Wait for the running model to appear. Select **Start chatting** and send a short message. The image option appears only when the running service confirms it supports image input.

### Customize the model and memory use

Stop the service before changing these settings. In the personal client, open **Local AI → Customize → Resource limits**. In the local source build, open **Service → Customize → Resource limits**.

**The current built-in configurations cannot enforce hard memory limits.** The **Balanced** and **Conservative** presets and any nonzero **Custom** limit in MiB require an approved backend build that explicitly supports them. If none is available, the service stays stopped. IdleToken never relaxes your limits automatically. Select **No limit** only if you can run without a cap.

Under **Customize**, you can also select the model, precision and context. New configurations use 32K (32,768 tokens). A 400K selection requests exactly 409,600 tokens. A saved choice stays in place if it becomes unavailable. A shorter context can reduce memory use.

## Connect an application

After startup, select **Connect an app** and choose OpenAI or Claude Code. Use **Copy for an agent** and tell the agent which application you use. The instructions ask for a separate profile, preserve your defaults and suggest a short test. If you prefer manual setup, copy the individual fields or the shell block shown for your system.

Using a copy button tells IdleToken that an app may depend on this address, even before you send a request. With automatic selection, future starts keep the current model ID and port. If you explicitly change the model or port, restart the service, copy the new settings and reconnect the app.

| Field | Value |
| --- | --- |
| OpenAI-compatible base URL | The displayed loopback address ending in `/apps/openai/v1` |
| Claude Code base URL | The displayed address ending in `/apps/claude-code` |
| Model | The current model ID shown by IdleToken |
| Optional local authentication | Set the secret locally and reference `IDLETOKEN_API_TOKEN` in the application environment |

Do not paste a token into a chat or support report. If authentication is off, IdleToken omits the key field. Keep the application on the same computer. The service uses loopback and rejects browser-origin requests. See the [security notes](../SECURITY.md).

Use a separate profile without credentials from other services. New local tokens last for the current session. Enter the token again after reopening IdleToken.

For **local inference only**, send the header `X-IdleToken-Local-Only: 1`. If your app cannot set a custom header, check that automatic assistance is off and decline any one-time forwarding request during the test. If in doubt, pause the test and preserve your forwarding preferences. In the official app, signing in and authorizing paid assistance allows eligible requests sent to the loopback address to be forwarded to another provider. Successful assistance costs Sparks. Sharing requires a separate opt-in and platform approval.

Send one short, non-sensitive request from the target application. Verify the local address, model and reply. In the official client, also check the matching local activity record. Copying instructions alone does not verify a connection.

## Upgrades and recovery

- Keep the existing model directory. IdleToken verifies reusable files and only fetches missing data. A normal catalog update leaves the current service running. The next start can try an approved replacement. If it fails, the client can return to a compatible, still-authorized installation. Interrupted requests are never replayed automatically.
- Old preferences are retained when their origin is unclear. **Automatic** still protects the model and port used by a connected app. Enter the token again if a previously authenticated service requires it.
- The current service uses one computer. LAN worker pairing and network ports are unnecessary. Previous multi-computer installations need a compatible local device and a complete model on it.
- In the official client, sharing your computer and using paid assistance have separate permissions. Local inference remains available when a build does not qualify for sharing. Signing in alone does not enable either feature.

| Symptom | What to do |
| --- | --- |
| No compatible option | Check your driver, required features, model, precision, context and [resource limits](#customize-the-model-and-memory-use) |
| Space or memory shortage | Free the indicated space on the affected volume, or close memory-intensive applications before retrying |
| Download interrupted | Restore connectivity or reconnect the model volume, then retry. Keep partial files in place |
| Verification failed | Retry from the client. Never replace program files manually or disable verification |
| Application cannot connect | Confirm IdleToken is ready, check the exact model and address, and verify local authentication in that application |
| Port already used | Check which program owns the address before entering a secret. Reconfigure the port and reconnect the application if necessary |

If the problem persists, include only your operating system, device type, version and error code in a [support report](https://github.com/idletoken/IdleToken/issues). Remove personal paths, messages, account data and tokens.
