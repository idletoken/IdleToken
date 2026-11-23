// Minimal i18n: two complete locales (English + Simplified Chinese), a typed key set, and
// a persisted language choice. No dependency — the string table is small and the
// dashboard is the only surface in v0.1.
import { createContext, useContext } from "react";

export type Lang = "en" | "zh";

export const STRINGS = {
  en: {
    // Topbar pill states: Offline / Preparing… / Cluster ready. "standalone" =
    // nothing serving on this machine (not merely "no cluster" — a local engine
    // counts as serving); the ready state reuses "cluster.ready" below.
    "cluster.standalone": "Offline",
    "share.off": "Share compute",
    "share.on": "Sharing",
    "share.opening": "Opening sharing",
    "share.reconnecting": "Reconnecting sharing",
    "share.failed": "Could not start sharing",
    "share.agentStopped": "The sharing agent stopped. Try opening sharing again.",
    "share.startTimeout": "The platform did not confirm sharing within 60 seconds. Check your connection and try again.",
    "share.unlisted": "The platform did not list this service. Try opening sharing again.",
    "share.needLogin": "Sign in first to share compute",
    "share.needService": "Start a model before turning on sharing.",
    "weights.needed": "Not in the model folder yet",
    "weights.downloading": "Downloading weights",
    "weights.download": "Download weights",
    "weights.ready": "Ready in the model folder",
    "weights.visionNeeded": "Model ready — image support needs one more file",
    "weights.assetsNeeded": "Model present — required files are missing",
    "weights.verifyNeeded": "Model files need verification",
    "weights.verify": "Verify files",
    "weights.complete": "Complete download",
    "weights.err.invalidAsset": "The selected model files are not declared correctly ({detail}). Update the client and try again.",
    "weights.err.changed": "A model file changed during verification. Verify the files again.",
    "weights.cancel": "Cancel",
    // No "Download failed" string any more (2026-08-13): an unfinished download
    // leaves the machine without the weights, which is what `weights.needed` /
    // `weights.partial` already say, next to the button that fixes it.
    "weights.partial": "{have} downloaded — the rest continues from here",
    // Client-error codes from the Rust download path (see ERROR_KEYS below).
    "weights.err.noSource":
      "No usable download source ({detail}). Check your network and try again — or download the GGUF file yourself and put it in the model download folder (Settings → Models → Storage).",
    "weights.note.partOverrun":
      "the partial file was longer than the source and could not be a resume point; starting over",
    "weights.note.noResume": "the server does not support resumption; restarting from the beginning",
    "weights.note.verifying": "verifying the file against the curated model hash…",
    "weights.verifying": "Verifying: {have} / {total}",
    "weights.verifyingPart": "Verifying part {part}/{parts}: {have} / {total}",
    "weights.err.sha256Mismatch":
      "The file does not match the curated model ({detail}). It was deleted for safety — download it again. If this repeats, the download source may be compromised: please report it through Settings → Data & about → Report a problem.",
    "weights.resume": "Continue download",
    "weights.lastStop": "last attempt stopped: {why}",
    "weights.goSettings": "Download in Settings",
    "weights.err.notDownloaded":
      "The selected model's weights are not in the model folder ({detail}). Download them under Settings → Models — or point the folder at the disk that already holds them — then start again.",
    "settings.model.current": "Selected",
    // Stored weights (Settings -> Cluster & API -> Model & storage): what the
    // model folder holds and how to get the space back.
    "store.loading": "Reading the model folder…",
    "store.empty": "This folder holds no model weights.",
    "store.unreadable": "Could not read the model folder.",
    "store.total": "{size} in total",
    "store.partial": "unfinished",
    "store.delete": "Delete",
    "store.deleting": "Deleting…",
    "store.ask": "Delete these weights? Running this model again downloads them from scratch.",
    "store.askPartial": "Delete this unfinished download? What is already here would otherwise be continued, not fetched again.",
    "store.keep": "Keep",
    "store.confirm": "Delete",
    "store.deleteFailed": "Delete failed: {detail}",
    // The local problem log (Settings -> Data & about). Recording is
    // unconditional and local; the log leaves the machine only inside a
    // diagnostics bundle the user exports and sends by hand (the share
    // switch was removed 2026-08-15 — exporting IS the consent).
    "prob.none": "No problems recorded.",
    "prob.kind.chat": "chat",
    "prob.kind.download": "download",
    "prob.kind.cluster": "cluster",
    "prob.more": "Show {n} more",
    "prob.less": "Show fewer",
    "prob.clear": "Clear the log",
    // Also shown while a single-machine engine loads, and while a roster is
    // open waiting for the user to press Start — "Preparing" covers all three
    // without promising an action the user still has to take.
    "cluster.joining": "Preparing…",
    "cluster.ready": "Cluster ready",
    "node.thisNode": "This node",
    "node.gpu": "GPU",
    "node.chip": "Chip",
    "node.vram": "VRAM",
    "node.computeMemory": "Compute memory",
    "node.unifiedMemory": "Unified memory",
    "node.ram": "RAM",
    "node.cpu": "CPU",
    "node.threads": "{n} threads",
    "node.unified": "unified memory",
    "pairing.moeResources": "GPU {gpu} · MoE RAM {ram}",
    // Hardware floor (engine `idletoken_hw_check`). The engine also returns an
    // English sentence; these are the localized headline + fix so a
    // non-technical user knows what to do without reading engine logs.
    "node.hw.blocked": "This machine cannot run models",
    "node.hw.noGpu": "No NVIDIA GPU detected. Install the NVIDIA driver (or use a machine with an NVIDIA card).",
    "node.hw.ccLow": "This graphics card is too old. IdleToken needs an RTX 20 series card or newer.",
    "node.hw.driverOld": "The NVIDIA driver is too old for this build. Update it and start IdleToken again.",
    "node.hw.resourceSmall": "This machine does not have enough available resources to run models.",
    "node.hw.gpuUnsupported": "This machine's GPU is not one IdleToken can compute on. It needs an NVIDIA card (Windows/Linux) or Apple Silicon (macOS).",
    // Since the 2026-08-14 pivot Macs ARE compute nodes (llama.cpp Metal), so
    // this status can only come from an OUTDATED engine build that still
    // carries the old seal. Not a hardware complaint — the fix is an update,
    // and the copy must not read as "your Mac is too weak".
    "node.hw.macosSealed": "This engine build predates macOS compute support — Macs now serve models with Metal. Update IdleToken on this Mac to let it compute; until then it can still control a cluster and chat.",
    "node.driver": "driver",
    // Capability table (G-ADVISE): the answer to "what can my machines run?"
    "cap.title": "What you can run",
    "cap.loading": "Checking what your hardware can run…",
    "cap.error": "Could not read the capability report",
    "cap.model": "Model",
    "cap.quant": "Precision",
    "cap.size": "Download",
    "cap.need": "Estimated resources",
    // The three verdict words. No longer a capability-table column
    // (2026-08-21) but still the ModelPicker's fit chip, which is the
    // only place a verdict is shown at all now.
    "cap.yesGpu": "Runs locally at full speed",
    "cap.yesHybrid": "Runs locally with GPU + RAM",
    "cap.no": "Cannot run locally",
    "spine.fits": "This machine can hold the whole model.",
    "spine.no": "Available memory may fall short.",
    "spine.clusterFits": "These {n} machines can hold the whole model.",
    "spine.hybridFits": "VRAM and memory both meet the estimated minimum.",
    "spine.hybridReading": "Reading the downloaded model's exact expert layout…",
    "spine.hybridDownload": "Download the model to calculate exact Hybrid requirements.",
    "spine.hybridUnavailable": "Could not read the model's exact expert layout; startup will check it again.",
    // A member that does not report its memory makes the total a lower bound;
    // only a shortfall can be wrong that way, so only a shortfall says this.
    "spine.unknown": "Cannot tell yet — a machine has not reported its usable resources.",
    "auth.title": "Sign in to IdleToken",
    "auth.subtitle": "Your email groups your machines into one cluster.",
    "auth.tabSignIn": "Sign in",
    "auth.tabSignUp": "Create account",
    "auth.noAccount": "No account yet?",
    "auth.registerOnWeb": "Create one on the website",
    "auth.email": "Email",
    "auth.password": "Password",
    "auth.passwordHint": "At least 8 characters.",
    "auth.forgotPassword": "Forgot your password?",
    "auth.submitSignIn": "Sign in",
    "auth.submitSignUp": "Create account",
    "auth.working": "Working…",
    "auth.localNote": "This build has no platform server configured, so your account stays on this machine only. Tip: pairing by code needs no account at all.",
    "auth.cloudNote": "Your account lives on the IdleToken platform — machines signed in to it can pair automatically.",
    "auth.signOut": "Sign out",
    "auth.err.email": "Enter a valid email address.",
    "auth.err.weak": "Password must be at least 8 characters.",
    "auth.err.exists": "An account with this email already exists — sign in instead.",
    "auth.err.invalid": "Email or password is incorrect.",
    "auth.err.unverified": "This email is not verified yet — click the link in the verification email, then sign in.",
    "auth.err.registerOnWeb": "Accounts are created on the website — use the link below.",
    "auth.resendVerify": "Resend it",
    "auth.verifySent": "Sent — check your inbox.",
    "auth.verifyTooOften": "One was just sent — wait a minute before asking again.",
    "auth.verifyFailed": "Could not reach the platform server. Try again shortly.",
    "auth.err.network": "Can't reach the platform server — check the platform URL in Settings and your network.",
    "auth.err.server": "The platform server returned an unexpected error. Try again shortly.",
    "pairing.title": "Form a cluster",
    "pairing.devSim": "DEV SIM",
    "pairing.devSimNote": "Simulated cluster — this is the browser dev build. The desktop app pairs over the real LAN.",
    "pairing.chooseCreate": "Create a cluster",
    "pairing.chooseCreateHint": "This machine hosts and coordinates.",
    "pairing.chooseJoin": "Join a cluster",
    "pairing.chooseJoinHint": "Enter the code shown on the hosting machine.",
    "pairing.createNeedsCompute": "Creating a cluster requires supported compute hardware and verified local model weights.",
    "pairing.accountTitle": "Same-account mode",
    "pairing.accountCreate": "Create with this account",
    "pairing.accountCreateHint": "No code needed — this machine hosts; account machines auto-join.",
    "pairing.accountJoin": "Auto-join this account's cluster",
    "pairing.accountJoinHint": "Scan this LAN for a cluster created under {email}.",
    "pairing.accountNeedLogin": "Sign in (top right) to let same-account machines pair with no code. Code mode above works fully offline.",
    "pairing.accountCluster": "Account cluster — machines signed in to {email} on this LAN join without a code.",
    "pairing.enterCode": "Enter join code",
    "pairing.join": "Join",
    // Named on purpose: the user is agreeing to one specific multi-gigabyte
    // download, not to "whatever this cluster happens to want".
    "pairing.fetchModel": "Download {model} ({quant}) and join",
    "pairing.fetchingModel": "Downloading…",
    "pairing.invalidCode": "Codes are 6 letters and numbers.",
    // Join failures (pairing.rs lastError codes). A failed join used to reset
    // silently to idle — indistinguishable from the button doing nothing.
    "pairing.err.notFound":
      "No cluster with that code was found. Check the code, make sure both machines are on the same network, and allow UDP port {port} and TCP port 14098 through the firewall on both machines.",
    "pairing.err.notFoundManual":
      "No cluster answered. LAN auto-discovery is off on this machine — add the hosting machine's IP under Manual peer IPs in Settings, then try again.",
    "pairing.err.badCode": "The code was not accepted. Check it on the hosting machine and try again.",
    // The hosting machine answered but does not speak the current join
    // handshake, so this machine refuses rather than sending the code in a form
    // that older build understands (2026-08-20, audit A-P0-3).
    "pairing.err.oldCreator":
      "The hosting machine is running an older version of IdleToken. Update it, then create the cluster again.",
    "pairing.err.subnet":
      "The cluster refused this machine: it is on a different subnet, and that cluster is restricted to one subnet.",
    // 2026-09-01: admission requires the weights to be on disk already. The
    // refusal names the model because a refused machine never reaches the
    // roster that used to be how it learned what to fetch. Not to be confused
    // with `pairing.err.modelNotReady` below, which is the START-time
    // complaint about an admitted member; this one is why a join was refused.
    "pairing.err.joinNeedsModel":
      "This cluster runs {model} at {quant}, and this machine does not have those weights yet. Download them to join.",
    // Same refusal code, different cause: the weights are here but the context
    // window disagrees. Split out because the fix is a click in the picker, not
    // a download, and telling someone to download weights they already have is
    // how a two-minute fix becomes an hour.
    "pairing.err.joinNeedsCtx":
      "This cluster serves a {want} context window and this machine is set to {have}. All machines in a cluster must use the same window — change it above and try again.",
    "pairing.err.rejected": "The cluster refused this machine: {detail}",
    "pairing.err.portBusy":
      "Could not create the cluster: port {port} on this machine is already in use, so other machines cannot register. Close the program using it (often an earlier IdleToken that is still running), or create the cluster on another machine.",
    "pairing.err.creatorLost":
      "Lost contact with the cluster creator. Check that machine — its power, network connection and firewall. This machine keeps retrying and reconnects on its own once the creator is back.",
    "pairing.err.lanRoute":
      "Could not find a direct LAN route to the coordinator. Keep Ethernet or Wi-Fi connected; VPNs may stay enabled, but model and tensor traffic will not use them. Details: {detail}",
    "pairing.err.notCreator": "Only the cluster creator can do that.",
    "pairing.err.needTwo": "The cluster needs at least 2 machines before it can start.",
    "pairing.err.started": "The cluster has already started.",
    "pairing.err.noMember": "That machine is no longer in the cluster.",
    "pairing.err.modelMismatch": "This machine prepared a different model than the cluster ({detail}).",
    "pairing.err.modelNotReady": "A cluster member has not finished preparing the selected model ({detail}).",
    "pairing.needsModel":
      "Download and verify the selected model on this machine before creating or joining a cluster.",
    "pairing.yourCode": "Share this code to add machines:",
    "pairing.addMachine": "Add another machine…",
    "pairing.copy": "Copy",
    "pairing.copied": "Copied",
    "pairing.members": "Cluster · {n} machine(s)",
    "pairing.you": "you",
    "pairing.coordinator": "Coordinator",
    "pairing.worker": "Worker",
    "pairing.makeCoord": "Make coordinator",
    "pairing.waiting": "Waiting for machines to join…",
    "pairing.model.preparing": "Preparing selected model…",
    "pairing.model.waiting": "Waiting for every machine to download and verify this model. Start becomes available when all are ready.",
    "pairing.startCluster": "Start the cluster ({n} machines)",
    "pairing.leave": "Leave cluster",
    "pairing.back": "Back",
    "pairing.stage.joined": "Joined",
    "pairing.stage.probing": "Probing…",
    "pairing.stage.assigned": "Assigned",
    "pairing.stage.loading": "Loading…",
    "pairing.stage.ready": "Ready",
    "pairing.stage.error": "Engine error",
    "pairing.offline": "offline",
    "pairing.layers": "layers {lo}–{hi}",
    "pairing.phase.starting": "Starting engines and loading the model…",
    "pairing.phase.probing": "Probing machines…",
    "pairing.phase.splitting": "Splitting the model across nodes…",
    "pairing.phase.loading": "Loading layer shards…",
    "pairing.phase.ready": "Cluster ready",
    "startup.elapsed": "Elapsed {time}",
    "startup.launching": "Starting the inference processes…",
    "startup.loadingModel": "Loading the model into memory…",
    "startup.restarting": "The inference process restarted; loading again…",
    "startup.finding": "Finding the cluster on this network…",
    "startup.clusterDetail":
      "Each machine is allocating memory and loading its assigned model layers. Large models or GPU + RAM loading can take several minutes.",
    "startup.localDetail":
      "This machine is allocating the selected context and loading model weights. Large models or GPU + RAM loading can take several minutes.",
    "startup.findingDetail":
      "Listening for the hosting machine and completing the secure pairing handshake.",
    "pairing.api.online": "Online",
    "pairing.api.starting": "Starting…",
    "engine.title": "Engine diagnostics",
    "engine.state.stopped": "Stopped",
    "engine.state.starting": "Starting…",
    "engine.state.running": "Running",
    "engine.state.restarting": "Restarting…",
    "engine.state.crashed": "Crashed",
    "engine.restarts": "{n} auto-restart(s)",
    "engine.crashedHint": "The engine kept crashing — open the log below for the reason, then start it again.",
    // A refusal, unlike a crash, was NOT retried: the engine decided this
    // machine will not join. The reason comes from the engine verbatim.
    "engine.refused": "This machine did not join:",
    "engine.logs": "Recent engine log",
    // Client-authored engine errors (ERROR_KEYS below). Real engine refusals
    // pass through verbatim; only sentences this client writes are localized.
    "engine.err.binMissing":
      "The IdleToken engine is missing from this installation ({detail}). The package is incomplete — reinstall IdleToken.",
    // Development builds only (see ERROR_KEYS): the fix there is to build and
    // stage the engine, and naming a shell script at an installed user is
    // noise they cannot act on.
    "engine.err.binMissingDev":
      "The idletoken-server engine binary is missing ({detail}). Build it with scripts/build_llamacpp.sh, then stage it with scripts/stage_sidecars.sh.",
    "engine.err.refusedSilent":
      "The engine refused to start and gave no reason — open the engine log below.",
    "engine.err.resourceInsufficient":
      "Available resources are insufficient for this model. Free resources, choose a smaller precision, or add cluster nodes.",
    "engine.err.coordinatorMemoryRequired":
      "This machine currently has no memory available for the model. To protect the prompt, layer 0 and the embedding table cannot be handed to a remote machine. Free memory here and start again, or create the cluster on a machine with available compute memory.",
    "fixture.badge": "DEV FIXTURE",
    "fixture.title": "Placeholder data",
    "fixture.body": "The client is running outside the engine, so these numbers are a development placeholder — not a real probe.",
    "state.loading": "Probing this machine…",
    "state.errorTitle": "Probe failed",
    "state.retry": "Retry",
    "theme.toLight": "Switch to light",
    "theme.toDark": "Switch to dark",
    "lang.switch": "中文",
    "settings.title": "Settings",
    "settings.searchLabel": "Search settings",
    "a11y.close": "Close",
    "settings.model": "Model downloads",
    "settings.precision": "Precision",
    "settings.maxVram": "Max VRAM",
    "settings.maxUnifiedMemory": "Max unified memory",
    "settings.maxRam": "Max RAM",
    "settings.noCap": "No limit",
    "settings.appearance": "Appearance",
    "settings.language": "Language",
    "settings.theme": "Theme",
    "settings.themeDark": "Dark",
    "settings.themeLight": "Light",
    "settings.done": "Done",
    "settings.reservedTag": "not active yet",
    "settings.tier": "Context / performance",
    "tier.1.name": "Fast",
    "tier.2.name": "Standard",
    "tier.3.name": "Deep",
    "tier.4.name": "Long doc",
    "tier.5.name": "Extreme",
    "settings.resource": "This machine's usage",
    "settings.resource.nextStart": "A changed limit applies the next time a model starts.",
    "preset.conservative": "Conservative",
    "preset.balanced": "Balanced",
    "preset.max": "Max",
    "preset.custom": "Custom",
    "settings.reset": "Restore defaults",
    "platform.guide.noUrl":
      "This build has no IdleToken platform configured, so there is nothing to share compute with. Download a release build from the website to lend this machine and earn Sparks.",
    "platform.guide.needSignIn": "Platform URL is set — sign in with your email to open the console.",
    "platform.guide.needCloud": "You are signed in with a local identity — sign in again to get a platform session.",
    "platform.goSettings": "Set the platform URL",
    "platform.goSignIn": "Sign in",
    "platform.loading": "Loading…",
    "platform.refresh": "Refresh",
    "platform.err": "Request failed: {msg}",
    "platform.err.noUrl": "The platform URL is empty — set it in Settings first.",
    "platform.err.noSession": "Not signed in to the platform (no session token).",
    "platform.balance": "Spark balance",
    "platform.balance.unit": "Sparks",
    "spark.balance.unit": "Sparks",
    "spark.balance.unknown": "Sparks —",
    "spark.balance.failed": "Temporarily unavailable",
    // Shown IN THE PILL when the balance request failed, so that a dead link
    // does not look like one that is still loading. The tooltip carries the
    // underlying message.
    "spark.balance.unavailable": "Sparks ⚠",
    "spark.balance.open": "Open Personal → Sparks in the portal",
    "platform.providers": "My providers",
    "platform.providers.empty": "No provider registered yet — turn sharing on above and this cluster is registered automatically.",
    "platform.provider.online": "Online",
    "platform.provider.offline": "Offline",
    "platform.provider.suspended": "Suspended",
    "platform.provider.lastBeat": "heartbeat {t}",
    "platform.share": "Sharing",
    "platform.share.explain":
      "Let this machine complete other users' requests while it has capacity and earn Sparks. It dials out to the platform; no inbound port is opened, and prompts are encrypted end to end.",
    "platform.share.start": "Turn on",
    "platform.share.stop": "Turn off",
    "platform.share.on": "On",
    "platform.share.off": "Off",
    "platform.share.working": "Working…",
    "platform.overflow.name": "Request help",
    "platform.overflow.optionHint": "While a request waits for the local inference slot, keep asking shared compute to complete it sooner (spends Sparks only when borrowed compute succeeds).",
    "platform.overflow.off": "Request help when busy",
    "platform.overflow.on": "Help ready",
    "platform.overflow.needLogin": "Sign in to route unfinished local requests to another user's machine.",
    "platform.overflow.needService": "Start a model before turning on Request help.",
    "platform.overflow.hint":
      "While a request waits locally, IdleToken keeps looking for an available provider. It remains queued locally if nobody is free. The switch takes effect immediately — no need to restart the model.",
    "platform.overflow.notReady":
      "Requesting outside help is on, but it cannot route right now — the sign-in or the key it pays with is missing. Sign in and switch it on again.",
    "platform.share.notReady": "This machine's cluster isn't ready yet. You can still turn sharing on — the agent waits for the coordinator on port {port}.",
    "platform.share.browser": "Sharing needs the desktop app; this is the browser dev build.",
    // The engine reads the borrowing settings once, at start. Same words as a
    // model switch, because it is the same event.
    "platform.share.restart": "Request help takes effect when the engine next starts. Restart the cluster to apply it now.",
    "platform.share.failed": "Could not turn sharing on: {msg}. Nothing was changed.",
    "platform.share.offFailed": "Could not turn sharing off cleanly: {msg}.",
    "platform.share.cap": "Daily borrowing limit",
    "platform.share.capUnit": "Sparks per day",
    "platform.share.capHint": "The most Request help may cost in one day (UTC). The platform's own record is the one that counts.",
    "platform.share.wait": "Borrow only after waiting",
    "platform.share.waitUnit": "seconds",
    "platform.share.waitHint": "Shared-compute attempts start immediately while the request remains safely queued for local service.",
    "platform.share.advanced": "Advanced",
    "platform.agent.log": "Recent agent log",
    "platform.keys": "API keys",
    "platform.keys.hint": "For calling the platform API on this account's Sparks.",
    "platform.keys.new": "New key",
    "platform.keys.empty": "No API keys yet.",
    "platform.keys.revoke": "Revoke",
    "platform.keys.revoked": "revoked",
    "platform.keys.plainWarn": "Copy this key now — it is shown only once.",
    "platform.rdv": "Pairing token",
    "platform.rdv.hint": "For account pairing from the CLI (passed as --account-token). Scope is limited to exchanging cluster addresses.",
    "platform.rdv.new": "Get token",
    "platform.rdv.warn": "Every machine in a cluster must use the same token. Valid for {days} days.",
    "cluster.emptyTitle": "Start your model",
    "cluster.create": "Create a cluster",
    "cluster.serveLocal": "Run it here",
    "deploy.local": "On this machine only",
    // Said next to the disabled button, not on a page you reach by pressing it.
    "deploy.cluster": "Across several machines",
    "cluster.title": "Cluster",
    "cluster.machines": "{n} machines",
    "cluster.manage": "Manage cluster",
    "cluster.api": "API address",
    "cluster.serving": "Serving",
    "cluster.waiting": "Waiting for machines to join",
    "cluster.loadingHint": "First start downloads this machine's model shard — allow a few minutes on a fast network.",
    "capacity.available": "Available",
    "capacity.availableRam": "Available memory",
    "capacity.coordinatorReserve": "Coordinator host reserve: {n} (part of system RAM)",
    /* Every requirement figure says "estimated" (2026-09-13, owner's ruling).
     * The numbers come from the planner the coordinator admits with, but they
     * are still a prediction of runtime memory, and a user who picked a model
     * on a figure that later refuses should have been told that up front. The
     * available side carries no marker: it is measured. */
    "capacity.required": "Needed (estimated)",
    "capacity.minimum": "Minimum needed (estimated)",
    "capacity.reserveBudget": "Budget to reserve (estimated)",
    "capacity.expertStorage": "Expert memory budget (estimated)",
    "stats.requests": "requests served",
    "stats.tokens": "tokens",
    "stats.ctx": "context",
    "stats.ctxTitle": "the exact window selected for this service; KV cache precision follows automatically",
    "stats.cache": "KV reuse saved",
    "stats.cacheTitle": "prefill tokens skipped via KV prefix cache reuse",
    "stats.uptime": "online",
    "stats.mins": "{n} min",
    "stats.hours": "{n} h",
    "stats.days": "{n} d",
    "nav.cluster": "Cluster",
    "nav.chat": "Chat",
    "nav.settings": "Settings",
    "chat.placeholder": "Message your cluster…",
    "chat.new": "New chat",
    "chat.stop": "Stop",
    "chat.attach": "Attach an image",
    "model.vision": "Images",
    "model.vision.hint": "This model can read images you attach.",
    "chat.attachRemove": "Remove this image",
    "chat.noConvos": "No conversations yet.",
    "chat.untitled": "New chat",
    "chat.delete": "Delete this chat",
    "chat.sidebar.label": "Conversations",
    "chat.sidebar.show": "Show conversations",
    "chat.sidebar.hide": "Hide conversations",
    "chat.reasoning": "Reasoning",
    "chat.copy": "Copy",
    "chat.copied": "Copied",
    "chat.regen": "Regenerate",
    "chat.thinking": "Thinking…",
    "chat.prefill": "Reading your prompt… {done}/{total} tokens",
    "chat.copyError": "Copy error",
    // Mid-stream timeout. Waiting for the first response byte has no timeout;
    // only Stop removes a locally queued request. ⚠ "300" mirrors
    // READ_TIMEOUT_S in src-tauri/src/main.rs — change both together.
    "chat.err.timeoutMid":
      "The cluster went silent for 300 seconds mid-reply, so this generation was cut off (what arrived is kept). Check the coordinator — it is most likely stuck, not merely slow.",
    // Compatibility surface for coordinators older than the durable local
    // queue. Current coordinators never reject a turn merely for being busy.
    "chat.err.busy":
      "This coordinator is too old to queue busy requests ({detail}). Upgrade IdleToken on the coordinator; current versions wait until local or shared compute is available.",
    "chat.prefillCached": "Reading your prompt… {done}/{total} tokens ({reused} reused from cache, {fresh} new)",
    "chat.kvHit": "KV cache hit · {reused}/{total} prompt tokens reused",
    "chat.kvMiss": "KV cache miss · all {total} prompt tokens recomputed",
    "chat.needCluster": "Chat needs a running cluster with its API online.",
    "chat.goCluster": "Go to Cluster",
    "chat.you": "You",
    "chat.assistant": "IdleToken",
    "chat.sendHint": "Enter to send · Shift+Enter for a new line",
    "chat.generating": "Generating a reply here",
    // Said instead of an animated ellipsis while a turn has been sent and the
    // cluster has not answered yet. Two sentences, because there are two
    // situations and only one of them justifies the word "queued": the second
    // is used only when another conversation's reply has demonstrably been
    // picked up (the coordinator serves one request at a time).
    "chat.queued": "Sent — waiting for the cluster to start on it",
    "chat.queuedBehind": "Queued — the cluster is finishing another conversation's reply first",
    "chat.toLatest": "Latest",
    "chat.toLive": "Follow the reply",
    // Which model is in play. Two deliberately different claims: "Answering
    // with" is the coordinator reporting what it loaded; "Selected" is only
    // this machine's setting, which is all we can say before a cluster runs (or
    // on an older engine that does not report one).
    "model.serving": "Answering with",
    "model.selected": "Selected",
    // The context window became a three-way choice on 2026-09-02
    // (docs/ctx-tiers-2026-09.md). Deliberately no "recommended" marker on any
    // tier: the default is already the signal, and labelling one option would
    // read as advice the estimate cannot actually give for every machine.
    "model.contextWindow": "Context window",
    "model.change": "Change",
    "model.change.paired": "Paired: leave the cluster to change the model",
    "chat.model.servingTitle": "Reported by the coordinator that loaded it — this is what answers you.",
    "chat.model.selectedTitle": "Your choice in Settings. The cluster has not reported which model it loaded, so this is what requests are sent for.",
    // Switching. The engine has no hot swap, so a switch while something is
    // running is a restart — say what it will do BEFORE doing it.
    "model.pick.title": "Choose a model",
    "model.pick.family": "Choose a family",
    "model.pick.back": "Families",
    "model.pick.modelCount": "{n} models",
    "model.pick.familyCurrent": "{n} models · current: {model}",
    "model.switch.title": "Switch to {model}?",
    "model.switch.solo": "This restarts this machine's engine: serving stops for as long as the new model takes to load, and any reply being generated is lost. Weights not yet in the model folder download first.",
    "model.switch.cluster": "This restarts the whole cluster. Serving stops, and the other {n} machine(s) rejoin automatically using the same join code — you press Start once they are back. Any reply being generated is lost.",
    "model.switch.cancel": "Keep current",
    "model.pick.apply": "Apply",
    "model.switch.go": "Switch and restart",
    // Curated registry only (the open intake was removed 2026-08-15): every
    // listed model is one we have verified on real hardware. Missing one is a
    // request, not a file box.
    "model.request.hint": "Missing a model you need?",
    "model.request.link": "Request it on GitHub",
    // Usage ordering (platform leaderboard). The label is the SIGNAL that the
    // order came from real usage: no platform, no label, no numbers — never a
    // reordered list that pretends to be ranked.
    "model.rank.byUsage": "Ordered by usage on the platform, last 7 days",
    "model.rank.tokens": "{n} tokens · 7d",
    // Local llama.cpp engine card (llamacpp single-machine mode).
    "local.title": "Local engine",
    "local.note": "This machine's coordinator drives a local llama.cpp engine serving the file below. Model details come from the GGUF itself.",
    "local.state.starting": "Loading the model…",
    "local.state.ready": "Serving",
    "local.state.restarting": "Engine crashed — restarting…",
    "local.state.failed": "Engine failed",
    "local.restarts": "{n} engine restart(s)",
    "local.verdict": "Plan",
    "local.refusedTitle": "The engine refused to start this model",
    "local.stop": "Stop serving",
    "local.starting": "Starting the engine…",
    // Cluster panel: the inference engine's health, mirrored from the
    // coordinator's /health (engine_state). Chat answers 503 until ready — the
    // panel says so instead of letting a silent 503 look like a broken chat.
    "cluster.engine.starting": "The inference engine is loading the model. Chat is unavailable until it is ready.",
    "cluster.engine.restarting": "Inference engine crashed and is restarting…",
    "cluster.engine.failed": "Inference engine failed — a restart will not help; check the engine log.",
    "cluster.engine.restarts": "{n} engine restart(s)",
    // Generic refusal surface (same channel as JOIN_REFUSED): the engine's own
    // sentence is the content; this is only the headline over it.
    "cluster.refusedTitle": "The engine refused",
    "tryit.stats": "first token {ttft}s · ~{n} tokens · {rate} tok/s",
    "cluster.errorHint": "A machine's engine hit an error — open \u201cManage cluster\u201d to check it, or restart its engine from that machine.",
    "cluster.offlineHint":
      "A machine has stopped answering — check its power, network connection and firewall. It comes back on its own once it can reach the cluster again.",
    "cluster.apiOffline": "Offline",
    "tryit.send": "Send",
    "tryit.browserNote": "(dev-sim reply — the real answer comes from your cluster in the desktop app)",
    "engine.advancedNote": "The inference engine is started and stopped by the cluster flows. This panel is read-only: its live state, crash or refusal reasons, and the most recent log lines, for troubleshooting.",
    "time.now": "just now",
    "time.min": "{n} min ago",
    "time.hour": "{n} h ago",
    "time.day": "{n} d ago",
    "time.never": "never",
    // Version notice (2026-09-14). These replace the string table of the in-app
    // updater removed on 2026-09-02, which had gone on sitting here with no
    // code referencing any of it.
    //
    // Note what is deliberately absent: there is no "up to date", no "checking"
    // and no "check failed". This build never claims to be current — the
    // platform's number comes from whenever the gateway was last deployed and
    // can honestly lag a release, and "you are on the latest version" said on
    // stale information is how a machine sits months behind believing
    // otherwise. Either there is something newer to mention, or nothing is
    // shown at all.
    "update.available": "Version {version} is available.",
    "update.openDownloads": "Open the download page",
    // The sharing switch refusing a build below the marketplace floor. This is
    // the ONLY place a version blocks anything, so it is also the only place
    // that has to explain that nothing else is affected.
    "update.share.title": "Sharing needs a newer version",
    "update.share.yours": "Installed",
    "update.share.needed": "Needed to share",
    "update.share.body": "Install the current release, then turn sharing on again.",
    "update.share.unaffected": "Nothing else is affected: running locally and the local API keep working.",
    "update.share.notNow": "Not now",
    // Sharing is switched on but the agent that actually sells is not running.
    // Deliberately says what is NOT happening ("nobody can reach it") rather
    // than only naming a component: the person reading this wants to know
    // whether their machine is earning, not which process died.
    "share.agentDown": "Sharing is on, but the marketplace agent is not running — this machine is not listed and cannot receive work.",
    "share.notListed": "Sharing is on and the agent is running, but the marketplace has this machine unlisted, so it is receiving no work. Turn sharing off and on again to re-list it once the cause below is resolved.",
    // Tray menu. Kept short: on Windows this is a right-click menu in the
    // notification area, not a place for sentences.
    "tray.open": "Open IdleToken",
    "tray.quit": "Quit IdleToken",
    "tray.statusIdle": "IdleToken — not serving",
    "tray.statusServing": "IdleToken — serving ({n} machines)",
    "tray.statusStarting": "IdleToken — starting…",
    // Said once, where the window disappears to: the first close-to-tray is
    // otherwise indistinguishable from the app having quit.
    "tray.hidden": "IdleToken keeps running in the tray. Your cluster stays up.",
  },
  zh: {
    "cluster.standalone": "未在线",
    "share.off": "打开分享",
    "share.on": "分享中",
    "share.opening": "打开中",
    "share.reconnecting": "分享正在重连",
    "share.failed": "分享未能打开",
    "share.agentStopped": "分享代理已停止，请重新打开分享。",
    "share.startTimeout": "60 秒内未收到平台的分享确认，请检查网络后重试。",
    "share.unlisted": "平台未将这项服务上架，请重新打开分享。",
    "share.needLogin": "登录后才能共享算力，点击前往登录",
    "share.needService": "启动模型后才能开启共享",
    "weights.needed": "当前模型目录下没有",
    "weights.downloading": "正在下载权重",
    "weights.download": "下载权重",
    "weights.ready": "当前模型目录下已就绪",
    "weights.visionNeeded": "模型已就绪 — 图片支持还需要一个文件",
    "weights.assetsNeeded": "模型已存在 — 还需补齐配套文件",
    "weights.verifyNeeded": "模型文件尚需校验",
    "weights.verify": "校验文件",
    "weights.complete": "补齐下载",
    "weights.err.invalidAsset": "所选模型的文件清单不完整或不匹配（{detail}），请更新客户端后重试。",
    "weights.err.changed": "模型文件在校验过程中发生了变化，请重新校验。",
    "weights.cancel": "取消",
    "weights.partial": "已下载 {have}，可从此处继续",
    "weights.err.noSource":
      "没有可用的下载源（{detail}）。请检查网络后重试——也可以自行下载 GGUF 文件，放进模型下载目录（设置 → 模型 → 存储）。",
    "weights.note.partOverrun": "本地未完成的文件比源文件还长，无法续传；已重新开始下载",
    "weights.note.noResume": "服务器不支持断点续传；已从头开始下载",
    "weights.note.verifying": "正在按精选模型哈希校验文件…",
    "weights.verifying": "正在校验：{have} / {total}",
    "weights.verifyingPart": "正在校验第 {part}/{parts} 卷：{have} / {total}",
    "weights.err.sha256Mismatch":
      "文件与精选模型不一致（{detail}）。已删除该文件，请重新下载。若反复出现，下载源可能已被污染：请通过 设置 → 数据与关于 → 反馈问题 告知我们。",
    "weights.resume": "继续下载",
    "weights.lastStop": "上次中断：{why}",
    "weights.goSettings": "前往设置下载",
    "weights.err.notDownloaded": "当前模型目录下没有所选模型的权重（{detail}）。请到 设置 → 模型 下载，或把模型目录指向已存放权重的磁盘，然后重新启动。",
    "settings.model.current": "当前选用",
    "store.loading": "正在读取模型目录…",
    "store.empty": "该目录下没有模型权重。",
    "store.unreadable": "无法读取模型目录。",
    "store.total": "共占用 {size}",
    "store.partial": "未完成",
    "store.delete": "删除",
    "store.deleting": "删除中…",
    "store.ask": "删除这份权重？下次运行该模型时需要重新下载。",
    "store.askPartial": "删除这个未完成的下载？保留它可以从断点继续，删除后需从头下载。",
    "store.keep": "保留",
    "store.confirm": "删除",
    "store.deleteFailed": "删除失败：{detail}",
    "prob.none": "暂无问题记录。",
    "prob.kind.chat": "聊天",
    "prob.kind.download": "下载",
    "prob.kind.cluster": "集群",
    "prob.more": "显示更多 {n} 条",
    "prob.less": "收起",
    "prob.clear": "清空记录",
    "cluster.joining": "准备中…",
    "cluster.ready": "集群就绪",
    "node.thisNode": "本机",
    "node.gpu": "显卡",
    "node.chip": "芯片",
    "node.vram": "显存",
    "node.computeMemory": "计算内存",
    "node.unifiedMemory": "统一内存",
    "node.ram": "内存",
    "node.cpu": "CPU",
    "node.threads": "{n} 线程",
    "node.unified": "统一内存",
    "pairing.moeResources": "GPU {gpu} · MoE 可用内存 {ram}",
    "node.hw.blocked": "这台机器无法参与计算",
    "node.hw.noGpu": "没有检测到 NVIDIA 显卡。请先安装 NVIDIA 驱动，或使用一台配备 NVIDIA 显卡的机器。",
    "node.hw.ccLow": "这张显卡型号过旧。IdleToken 需要 RTX 20 系列或更新的显卡。",
    "node.hw.driverOld": "NVIDIA 驱动版本低于本版本所需。请更新驱动后重新启动 IdleToken。",
    "node.hw.resourceSmall": "这台机器可用资源不足，无法运行模型。",
    "node.hw.gpuUnsupported": "这台机器的 GPU 不是 IdleToken 能用来计算的类型。计算节点需要 NVIDIA 显卡（Windows/Linux）或 Apple Silicon（macOS）。",
    "node.hw.macosSealed": "本机引擎版本较旧，还不支持 macOS 计算——现在 Mac 可以用 Metal 跑模型了。更新这台 Mac 上的 IdleToken 即可参与计算；更新前它仍可控制集群、正常聊天。",
    "node.driver": "驱动",
    "cap.title": "可运行的模型",
    "cap.loading": "正在评估你的硬件可以运行哪些模型…",
    "cap.error": "读取能力报告失败",
    "cap.model": "模型",
    "cap.quant": "精度",
    "cap.size": "下载体积",
    "cap.need": "预估资源需求",
    "cap.yesGpu": "本机全速运行",
    "cap.yesHybrid": "本机 GPU + 内存运行",
    "cap.no": "本机无法运行",
    "spine.fits": "本机能放下全部。",
    "spine.no": "可用资源可能不足。",
    "spine.clusterFits": "这 {n} 台机器能放下全部。",
    "spine.hybridFits": "显存和内存均达到预估最低要求。",
    "spine.hybridReading": "正在读取模型文件，精确核算专家参数…",
    "spine.hybridDownload": "下载模型后可精确核算混合运行所需资源。",
    "spine.hybridUnavailable": "暂时无法读取专家参数布局；启动时会再次精确核验。",
    "spine.unknown": "暂时无法判断——有机器还没上报可用资源。",
    "auth.title": "登录 IdleToken",
    "auth.subtitle": "用邮箱把你的机器组成一个集群。",
    "auth.tabSignIn": "登录",
    "auth.tabSignUp": "注册",
    "auth.noAccount": "还没有账号？",
    "auth.registerOnWeb": "去网站注册",
    "auth.email": "邮箱",
    "auth.password": "密码",
    "auth.passwordHint": "至少 8 位。",
    "auth.forgotPassword": "忘记密码？",
    "auth.submitSignIn": "登录",
    "auth.submitSignUp": "注册",
    "auth.working": "处理中…",
    "auth.localNote": "此构建未配置平台服务器，账号只保存在本机。提示：组网码组网本就无需账号。",
    "auth.cloudNote": "账号保存在 IdleToken 平台——登录同一账号的机器可自动组网。",
    "auth.signOut": "退出登录",
    "auth.err.email": "请输入有效的邮箱地址。",
    "auth.err.weak": "密码至少 8 位。",
    "auth.err.exists": "该邮箱已注册——请直接登录。",
    "auth.err.invalid": "邮箱或密码不正确。",
    "auth.err.unverified": "这个邮箱还没验证——点开验证邮件里的链接完成验证后再登录。",
    "auth.err.registerOnWeb": "账号需在网站上注册——请使用下方链接。",
    "auth.resendVerify": "重发验证邮件",
    "auth.verifySent": "已发送，请查收邮箱。",
    "auth.verifyTooOften": "刚发过一封，请等 1 分钟再试。",
    "auth.verifyFailed": "连不上平台服务器，稍后再试。",
    "auth.err.network": "连不上平台服务器——请检查设置里的平台地址与网络。",
    "auth.err.server": "平台服务器返回异常错误，请稍后重试。",
    "pairing.title": "组建集群",
    "pairing.devSim": "开发模拟",
    "pairing.devSimNote": "模拟集群——这是浏览器开发环境；桌面应用走真实局域网发现。",
    "pairing.chooseCreate": "创建集群",
    "pairing.chooseCreateHint": "本机作为主机与协调者。",
    "pairing.chooseJoin": "加入集群",
    "pairing.chooseJoinHint": "输入主机上显示的组网码。",
    "pairing.createNeedsCompute": "创建集群需要受支持的计算硬件，以及已在本机校验完成的模型权重。",
    "pairing.accountTitle": "账号模式",
    "pairing.accountCreate": "用账号创建集群",
    "pairing.accountCreateHint": "无需组网码——本机作主机，同账号机器自动加入。",
    "pairing.accountJoin": "自动加入同账号集群",
    "pairing.accountJoinHint": "在本局域网内查找 {email} 创建的集群。",
    "pairing.accountNeedLogin": "登录（右上角）后，同账号机器可免码互相发现；上方组网码模式离线即可用。",
    "pairing.accountCluster": "账号集群——本局域网内登录 {email} 的机器免码加入。",
    "pairing.enterCode": "输入组网码",
    "pairing.join": "加入",
    "pairing.fetchModel": "下载 {model}（{quant}）并加入",
    "pairing.fetchingModel": "正在下载…",
    "pairing.invalidCode": "组网码为 6 位字母和数字。",
    "pairing.err.notFound":
      "没有找到使用这个组网码的集群。请核对组网码、确认两台机器在同一局域网，并在两台机器的防火墙上放行 UDP {port} 与 TCP 14098 端口。",
    "pairing.err.notFoundManual":
      "没有集群应答。本机已关闭局域网自动发现——请到设置的「手动节点 IP」里填入主机的 IP 后重试。",
    "pairing.err.badCode": "组网码未被接受。请到主机上核对后重试。",
    "pairing.err.oldCreator": "主机上的 IdleToken 版本过旧。请先更新那台机器，然后重新创建集群。",
    "pairing.err.subnet": "集群拒绝了本机：本机与集群不在同一子网，而该集群限制了「仅限同子网」。",
    "pairing.err.joinNeedsModel":
      "该集群运行 {model} 的 {quant} 精度，本机还没有这份权重。下载完成后即可加入。",
    "pairing.err.joinNeedsCtx":
      "该集群的上下文长度是 {want}，本机设置的是 {have}。同一集群内所有机器必须使用相同的上下文长度，请在上方改成一致后重试。",
    "pairing.err.rejected": "集群拒绝了本机：{detail}",
    "pairing.err.portBusy":
      "无法创建集群：本机端口 {port} 已被占用，其它机器将无法注册。请关闭占用该端口的程序（通常是尚未退出的旧 IdleToken），或换一台机器创建集群。",
    "pairing.err.creatorLost":
      "与集群创建者失联。请检查创建集群的那台机器——电源、网络与防火墙。本机会持续重试，创建者恢复后自动重连。",
    "pairing.err.lanRoute":
      "找不到直连协调者的局域网路径。请保持网线或 Wi-Fi 已连接；VPN 可以继续开启，但模型与张量流量不会走 VPN。详情：{detail}",
    "pairing.err.notCreator": "只有集群创建者才能执行这个操作。",
    "pairing.err.needTwo": "至少要有 2 台机器才能启动集群。",
    "pairing.err.started": "集群已经启动。",
    "pairing.err.noMember": "这台机器已不在集群成员名单里。",
    "pairing.err.modelMismatch": "本机准备的模型与集群不一致（{detail}）。",
    "pairing.err.modelNotReady": "还有集群成员未完成所选模型的准备（{detail}）。",
    "pairing.needsModel": "请先在本机下载并校验所选模型，就绪后才能创建或加入集群。",
    "pairing.yourCode": "分享此组网码以添加机器：",
    "pairing.addMachine": "添加机器…",
    "pairing.copy": "复制",
    "pairing.copied": "已复制",
    "pairing.members": "集群 · {n} 台机器",
    "pairing.you": "本机",
    "pairing.coordinator": "协调者",
    "pairing.worker": "工作节点",
    "pairing.makeCoord": "设为协调者",
    "pairing.waiting": "等待其他机器加入…",
    "pairing.model.preparing": "正在准备所选模型…",
    "pairing.model.waiting": "正在等待每台机器下载并校验该模型；全部就绪后才能启动。",
    "pairing.startCluster": "启动集群（{n} 台机器）",
    "pairing.leave": "退出集群",
    "pairing.back": "返回",
    "pairing.stage.joined": "已加入",
    "pairing.stage.probing": "探测中…",
    "pairing.stage.assigned": "已分配",
    "pairing.stage.loading": "加载中…",
    "pairing.stage.ready": "就绪",
    "pairing.stage.error": "引擎异常",
    "pairing.offline": "离线",
    "pairing.layers": "第 {lo}–{hi} 层",
    "pairing.phase.starting": "正在启动引擎并加载模型…",
    "pairing.phase.probing": "正在探测各机资源…",
    "pairing.phase.splitting": "正在把模型切分到各节点…",
    "pairing.phase.loading": "正在加载分片层…",
    "pairing.phase.ready": "集群就绪",
    "startup.elapsed": "已等待 {time}",
    "startup.launching": "正在启动推理进程…",
    "startup.loadingModel": "正在把模型加载到内存…",
    "startup.restarting": "推理进程已重启，正在重新加载…",
    "startup.finding": "正在本局域网查找集群…",
    "startup.clusterDetail":
      "各机器正在分配内存并加载自己负责的模型层；大模型或 GPU + RAM 混合加载可能需要几分钟。",
    "startup.localDetail":
      "本机正在分配所选上下文并加载模型权重；大模型或 GPU + RAM 混合加载可能需要几分钟。",
    "startup.findingDetail": "正在等待主机应答，并完成安全组网握手。",
    "pairing.api.online": "在线",
    "pairing.api.starting": "启动中…",
    "engine.title": "引擎诊断",
    "engine.state.stopped": "未运行",
    "engine.state.starting": "启动中…",
    "engine.state.running": "运行中",
    "engine.state.restarting": "重启中…",
    "engine.state.crashed": "已崩溃",
    "engine.restarts": "自动重启 {n} 次",
    "engine.crashedHint": "引擎连续崩溃——请在下方日志中查看原因，然后重新启动。",
    "engine.refused": "这台机器没有加入集群：",
    "engine.logs": "最近引擎日志",
    "engine.err.binMissing": "本次安装缺少 IdleToken 引擎（{detail}）。安装包不完整，请重新安装 IdleToken。",
    "engine.err.binMissingDev":
      "缺少 idletoken-server 引擎二进制（{detail}）。请先用 scripts/build_llamacpp.sh 构建，再用 scripts/stage_sidecars.sh 放置。",
    "engine.err.refusedSilent": "引擎拒绝启动，且没有给出原因——请查看下方引擎日志。",
    "engine.err.resourceInsufficient": "可用资源不足。请释放资源、降低精度或增加集群节点。",
    "engine.err.coordinatorMemoryRequired": "本机当前没有可用于模型的内存。为保护提示词，第 0 层和词嵌入表不能交给远程机器。请释放本机内存后重新启动，或改用有可用计算内存的机器创建集群。",
    "fixture.badge": "开发占位",
    "fixture.title": "占位数据",
    "fixture.body": "客户端未连接引擎，这些数字只是开发占位——不是真实探测结果。",
    "state.loading": "正在探测本机…",
    "state.errorTitle": "探测失败",
    "state.retry": "重试",
    "theme.toLight": "切换浅色",
    "theme.toDark": "切换深色",
    "lang.switch": "EN",
    "settings.title": "设置",
    "settings.searchLabel": "搜索设置",
    "a11y.close": "关闭",
    "settings.model": "模型下载管理",
    "settings.precision": "精度",
    "settings.maxVram": "最大显存",
    "settings.maxUnifiedMemory": "最大统一内存",
    "settings.maxRam": "最大内存",
    "settings.noCap": "不限制",
    "settings.appearance": "外观",
    "settings.language": "语言",
    "settings.theme": "主题",
    "settings.themeDark": "深色",
    "settings.themeLight": "浅色",
    "settings.done": "完成",
    "settings.reservedTag": "暂未生效",
    "settings.tier": "上下文 / 性能",
    "tier.1.name": "快速",
    "tier.2.name": "标准",
    "tier.3.name": "深度",
    "tier.4.name": "长文档",
    "tier.5.name": "极限",
    "settings.resource": "本机资源占用",
    "settings.resource.nextStart": "改动的上限在模型下次启动时生效。",
    "preset.conservative": "保守",
    "preset.balanced": "均衡",
    "preset.max": "全力",
    "preset.custom": "自定义",
    "settings.reset": "恢复默认设置",
    "platform.guide.noUrl": "此构建未配置 IdleToken 平台，无法分享算力。请到官网下载正式版，即可出借本机算力、赚取火花。",
    "platform.guide.needSignIn": "已配置平台地址，使用邮箱登录即可打开控制台。",
    "platform.guide.needCloud": "当前为本机身份，请重新登录以获取平台会话。",
    "platform.goSettings": "前往设置平台地址",
    "platform.goSignIn": "前往登录",
    "platform.loading": "加载中…",
    "platform.refresh": "刷新",
    "platform.err": "请求失败：{msg}",
    "platform.err.noUrl": "平台地址为空——请先在设置里填写。",
    "platform.err.noSession": "尚未登录平台（没有会话令牌）。",
    "platform.balance": "火花余额",
    "platform.balance.unit": "火花",
    "spark.balance.unit": "火花",
    "spark.balance.unknown": "火花 —",
    "spark.balance.failed": "暂时无法获取",
    "spark.balance.unavailable": "火花 ⚠",
    "spark.balance.open": "打开门户“个人 → 火花”",
    "platform.providers": "我的算力节点",
    "platform.providers.empty": "尚未注册算力节点——在上方开启共享后，本集群会自动注册。",
    "platform.provider.online": "在线",
    "platform.provider.offline": "离线",
    "platform.provider.suspended": "已停用",
    "platform.provider.lastBeat": "心跳 {t}",
    "platform.share": "共享",
    "platform.share.explain": "本机有余力时接收并完成其他用户的请求，赚取火花。本机只建立出站连接，不开放入站端口；提示词端到端加密。",
    "platform.share.start": "开启",
    "platform.share.stop": "关闭",
    "platform.share.on": "已开启",
    "platform.share.off": "已关闭",
    "platform.share.working": "处理中…",
    "platform.overflow.name": "请求外援",
    "platform.overflow.optionHint": "请求等待本地推理槽时，持续寻找外援提前完成；只有外援成功时才消耗火花。",
    "platform.overflow.off": "繁忙时请求外援",
    "platform.overflow.on": "外援就绪",
    "platform.overflow.needLogin": "登录后才能把本地来不及完成的请求路由给其他用户。",
    "platform.overflow.needService": "启动模型后才能开启外援",
    "platform.overflow.hint":
      "请求会继续在本地排队，同时持续寻找可用外援；暂时没有外援也不会拒绝。开关立即生效，不需要重启模型。",
    "platform.overflow.notReady":
      "「请求外援」已打开，但现在派不出去——登录状态或用于付费的密钥不在了。重新登录后再打开一次即可。",
    "platform.share.notReady": "本机集群尚未就绪。仍可开启——代理会等待端口 {port} 上的协调者。",
    "platform.share.browser": "共享功能需要桌面应用；当前是浏览器开发环境。",
    "platform.share.restart": "请求外援在引擎下次启动时生效。如需立即生效，请重启集群。",
    "platform.share.failed": "开启共享失败：{msg}。未做任何更改。",
    "platform.share.offFailed": "关闭共享未能完全完成：{msg}。",
    "platform.share.cap": "每日借用上限",
    "platform.share.capUnit": "火花／天",
    "platform.share.capHint": "一个自然日（UTC）内请求外援最多可花费的火花，以平台流水为准。",
    "platform.share.wait": "等待超过此时长才借用",
    "platform.share.waitUnit": "秒",
    "platform.share.waitHint": "请求会持续在本地排队，同时立即并持续尝试寻找可用外援。",
    "platform.share.advanced": "高级",
    "platform.agent.log": "最近代理日志",
    "platform.keys": "API 密钥",
    "platform.keys.hint": "用于以本账号的火花调用平台 API。",
    "platform.keys.new": "新建密钥",
    "platform.keys.empty": "暂无 API 密钥。",
    "platform.keys.revoke": "吊销",
    "platform.keys.revoked": "已吊销",
    "platform.keys.plainWarn": "请立即复制——密钥只显示这一次。",
    "platform.rdv": "组网令牌",
    "platform.rdv.hint": "用于命令行方式的账号组网（作为 --account-token 传入）。权限仅限交换集群地址。",
    "platform.rdv.new": "获取令牌",
    "platform.rdv.warn": "同一集群的所有机器须使用同一份令牌。有效期 {days} 天。",
    "cluster.emptyTitle": "启动你的模型",
    "cluster.create": "创建集群",
    "cluster.serveLocal": "仅在本机运行",
    "deploy.local": "仅用本机",
    "deploy.cluster": "多台机器一起",
    "cluster.title": "集群",
    "cluster.machines": "{n} 台机器",
    "cluster.manage": "管理集群",
    "cluster.api": "API 地址",
    "cluster.serving": "正在服务",
    "cluster.waiting": "等待机器加入",
    "cluster.loadingHint": "首次启动需下载本机的模型分片——视网速可能需要几分钟。",
    "capacity.available": "可用",
    "capacity.availableRam": "可用内存",
    "capacity.coordinatorReserve": "其中协调者本机需预留 {n}（内存子项）",
    "capacity.required": "需要（预估）",
    "capacity.minimum": "最低需要（预估）",
    "capacity.reserveBudget": "需预留（预估）",
    "capacity.expertStorage": "专家内存预留（预估）",
    "stats.requests": "次请求",
    "stats.tokens": "词元",
    "stats.ctx": "上下文",
    "stats.ctxTitle": "该服务所选的精确上下文窗口；KV 缓存精度自动决定",
    "stats.cache": "KV 复用省",
    "stats.cacheTitle": "前缀缓存复用省下的预填充词元数",
    "stats.uptime": "在线",
    "stats.mins": "{n} 分钟",
    "stats.hours": "{n} 小时",
    "stats.days": "{n} 天",
    "nav.cluster": "集群",
    "nav.chat": "聊天",
    "nav.settings": "设置",
    "chat.placeholder": "向你的集群发送消息…",
    "chat.new": "新对话",
    "chat.stop": "停止生成",
    "chat.attach": "添加图片",
    "model.vision": "图片",
    "model.vision.hint": "该模型可以读取你添加的图片。",
    "chat.attachRemove": "移除这张图片",
    "chat.noConvos": "还没有对话。",
    "chat.untitled": "新对话",
    "chat.delete": "删除这个对话",
    "chat.sidebar.label": "对话列表",
    "chat.sidebar.show": "展开对话列表",
    "chat.sidebar.hide": "收起对话列表",
    "chat.reasoning": "思考过程",
    "chat.copy": "复制",
    "chat.copied": "已复制",
    "chat.regen": "重新生成",
    "chat.thinking": "正在思考…",
    "chat.prefill": "正在读取提示词… {done}/{total} 词元",
    "chat.copyError": "复制错误信息",
    "chat.err.timeoutMid":
      "生成中途集群 300 秒没有任何响应，本次生成已被截断（已收到的内容会保留）。请检查协调者——它很可能已经卡住，而不只是响应慢。",
    "chat.err.busy": "协调者版本过旧，无法排队处理繁忙请求（{detail}）。请升级协调者上的 IdleToken；当前版本会一直等待本地或外援算力可用。",
    "chat.prefillCached": "正在读取提示词… {done}/{total} 词元（复用缓存 {reused}，新算 {fresh}）",
    "chat.kvHit": "命中 KV 缓存 · 复用 {reused}/{total} 提示词词元",
    "chat.kvMiss": "未命中 KV 缓存 · {total} 个提示词词元全部重算",
    "chat.needCluster": "聊天需要集群正在运行且 API 在线。",
    "chat.goCluster": "前往集群页",
    "chat.you": "你",
    "chat.assistant": "IdleToken",
    "chat.sendHint": "Enter 发送 · Shift+Enter 换行",
    "chat.generating": "这个对话正在生成回复",
    "chat.queued": "已发送——正在等待集群开始处理",
    "chat.queuedBehind": "排队中——集群正在先完成另一个对话的回复",
    "chat.toLatest": "回到最新",
    "chat.toLive": "跟随生成",
    "model.serving": "正在回答",
    "model.selected": "已选模型",
    "model.contextWindow": "上下文长度",
    "model.change": "更换",
    "model.change.paired": "已组网：解散集群后才能更换模型",
    "chat.model.servingTitle": "由加载它的协调者上报——回答你的就是这个模型。",
    "chat.model.selectedTitle": "这是你在「设置」里选的模型。集群还没上报它加载的是哪个，请求就按这个发。",
    "model.pick.title": "选择模型",
    "model.pick.family": "选择模型系列",
    "model.pick.back": "返回系列",
    "model.pick.modelCount": "{n} 个模型",
    "model.pick.familyCurrent": "{n} 个模型 · 当前 {model}",
    "model.switch.title": "切换到 {model}？",
    "model.switch.solo": "这会重启本机引擎：新模型加载完成之前无法服务，正在生成的回复会丢失。模型目录下缺少的权重会先下载。",
    "model.switch.cluster": "这会重启整个集群。服务会中断，另外 {n} 台机器用同一个组网码自动重新加入——它们回来后再按「启动」。正在生成的回复会丢失。",
    "model.switch.cancel": "保持不变",
    "model.pick.apply": "确定",
    "model.switch.go": "切换并重启",
    "model.request.hint": "需要其他模型？",
    "model.request.link": "去 GitHub 提交需求",
    "model.rank.byUsage": "按平台近 7 天调用量排序",
    "model.rank.tokens": "近 7 天 {n} 词元",
    "local.title": "本机引擎",
    "local.note": "本机的协调进程驱动一个本地 llama.cpp 引擎来服务下面这个文件。模型信息来自 GGUF 文件本身。",
    "local.state.starting": "正在加载模型…",
    "local.state.ready": "服务中",
    "local.state.restarting": "引擎崩溃，正在重启…",
    "local.state.failed": "引擎失败",
    "local.restarts": "引擎重启 {n} 次",
    "local.verdict": "方案",
    "local.refusedTitle": "引擎拒绝启动这个模型",
    "local.stop": "停止服务",
    "local.starting": "正在启动引擎…",
    "cluster.engine.starting": "推理引擎正在加载模型，就绪前无法聊天。",
    "cluster.engine.restarting": "推理引擎崩溃，正在重启…",
    "cluster.engine.failed": "推理引擎已失败——重启也没用，请查看引擎日志。",
    "cluster.engine.restarts": "引擎重启 {n} 次",
    "cluster.refusedTitle": "引擎拒绝",
    "tryit.stats": "首字 {ttft} 秒 · 约 {n} 词元 · 每秒 {rate} 词元",
    "cluster.errorHint": "有机器引擎异常——打开「管理集群」查看，或在那台机器上重启引擎。",
    "cluster.offlineHint": "有机器失去响应——请检查那台机器的电源、网络与防火墙。恢复连通后它会自动回到集群。",
    "cluster.apiOffline": "离线",
    "tryit.send": "发送",
    "tryit.browserNote": "（模拟应答——桌面应用中由你的集群真实作答）",
    "engine.advancedNote": "推理引擎由集群流程自动启动与停止。此面板仅供排查：显示实时状态、崩溃或拒绝原因、以及最近的引擎日志。",
    "time.now": "刚刚",
    "time.min": "{n} 分钟前",
    "time.hour": "{n} 小时前",
    "time.day": "{n} 天前",
    "time.never": "从未",
    "update.available": "新版本 {version} 已发布。",
    "update.openDownloads": "前往下载页",
    "update.share.title": "分享需要较新的版本",
    "update.share.yours": "当前版本",
    "update.share.needed": "分享所需",
    "update.share.body": "安装新版本后，重新打开分享即可。",
    "update.share.unaffected": "其他功能不受影响：本地独立运行、本机 API 全部照常工作。",
    "update.share.notNow": "以后再说",
    "share.agentDown": "分享已打开，但市场代理没有在运行——这台机器没有上架，也收不到任务。",
    "share.notListed": "分享已打开、代理也在运行，但市场把这台机器摘牌了，所以它收不到任何任务。下面的原因解决之后，把分享关掉再打开一次即可重新上架。",
    "tray.open": "打开 IdleToken",
    "tray.quit": "退出 IdleToken",
    "tray.statusIdle": "IdleToken — 未在服务",
    "tray.statusServing": "IdleToken — 服务中（{n} 台机器）",
    "tray.statusStarting": "IdleToken — 启动中…",
    "tray.hidden": "IdleToken 仍在托盘中运行，你的集群不会中断。",
  },
} as const;

export type StringKey = keyof (typeof STRINGS)["en"];

// Client-authored errors cross the Rust/JS boundary as strings carrying a
// stable "[CODE] detail" prefix (grep the code names in src-tauri/src to find
// each producer). tErr() maps a code to its localized sentence, passing the
// detail as the {detail} / {port} variable where the sentence wants it.
// Engine VERBATIM output never carries the prefix and passes through
// untouched — that channel is by design not translated.

/** True in `pnpm dev` / `tauri dev`, false in anything a user installs. */
const IS_DEV_BUILD: boolean =
  !!(typeof import.meta !== "undefined" && (import.meta as any).env?.DEV);

const ERROR_KEYS: Record<string, StringKey> = {
  CHAT_TIMEOUT_MID: "chat.err.timeoutMid",
  CHAT_BUSY: "chat.err.busy",
  WEIGHTS_NO_SOURCE: "weights.err.noSource",
  WEIGHTS_PART_OVERRUN: "weights.note.partOverrun",
  WEIGHTS_NO_RESUME: "weights.note.noResume",
  WEIGHTS_NOT_DOWNLOADED: "weights.err.notDownloaded",
  WEIGHTS_VARIANT_UNKNOWN: "weights.err.invalidAsset",
  WEIGHTS_ASSET_INVALID: "weights.err.invalidAsset",
  WEIGHTS_CHANGED_DURING_VERIFY: "weights.err.changed",
  WEIGHTS_VERIFYING: "weights.note.verifying",
  WEIGHTS_SHA256_MISMATCH: "weights.err.sha256Mismatch",
  // A-P1-4: an installed user cannot run scripts/build_llamacpp.sh — telling
  // them to is noise that also leaks the development layout into a shipped
  // error message. Their fix is to reinstall; the developer's is to build.
  ENGINE_BIN_MISSING: IS_DEV_BUILD ? "engine.err.binMissingDev" : "engine.err.binMissing",
  ENGINE_REFUSED_SILENT: "engine.err.refusedSilent",
  RESOURCE_INSUFFICIENT: "engine.err.resourceInsufficient",
  PLATFORM_URL_EMPTY: "platform.err.noUrl",
  PLATFORM_NO_SESSION: "platform.err.noSession",
  PAIR_NOT_CREATOR: "pairing.err.notCreator",
  PAIR_NEED_TWO: "pairing.err.needTwo",
  SHARE_AGENT_STOPPED: "share.agentStopped",
  SHARE_START_TIMEOUT: "share.startTimeout",
  SHARE_NOT_LISTED: "share.unlisted",
  PAIR_ALREADY_STARTED: "pairing.err.started",
  PAIR_NO_MEMBER: "pairing.err.noMember",
  PAIR_MODEL_MISMATCH: "pairing.err.modelMismatch",
  PAIR_MODEL_NOT_READY: "pairing.err.modelNotReady",
};

/* Older/current native planners send this privacy refusal without a stable
 * error prefix. Keep diagnostics verbatim, but recognise the one shipped
 * sentence at the presentation boundary so a Chinese UI does not suddenly
 * switch to an English paragraph. New unknown engine messages still pass
 * through untouched. */
const ENGINE_REFUSAL_PATTERNS: ReadonlyArray<{ prefix: string; key: StringKey }> = [
  {
    // engine.rs strips `idletoken-coord: refuse: ` before exposing
    // refusedReason, so match the sentence the React layer really receives.
    prefix: "the coordinator machine has no usable compute memory,",
    key: "engine.err.coordinatorMemoryRequired",
  },
];

export const LangContext = createContext<{
  lang: Lang;
  setLang: (l: Lang) => void;
}>({ lang: "en", setLang: () => {} });

export function useI18n() {
  const { lang, setLang } = useContext(LangContext);
  const t = (key: StringKey, vars?: Record<string, string | number>) => {
    let s: string = STRINGS[lang][key] ?? key;
    // Global replacement: a placeholder that appears twice must be filled
    // twice, not once (plain replace() only handles the first occurrence).
    if (vars) for (const [k, v] of Object.entries(vars)) s = s.replaceAll(`{${k}}`, String(v));
    return s;
  };
  /** Localize a client-error string ("[CODE] detail"). Unknown codes fall back
   *  to the detail. Known legacy engine refusals are localized; every other
   *  unprefixed engine message passes through verbatim. */
  const tErr = (raw: string): string => {
    const knownRefusal = ENGINE_REFUSAL_PATTERNS.find(({ prefix }) => raw.startsWith(prefix));
    if (knownRefusal) return t(knownRefusal.key);
    const m = /^\[([A-Z0-9_]+)\]\s*/.exec(raw);
    if (!m) return raw;
    const detail = raw.slice(m[0].length).trim();
    const key = ERROR_KEYS[m[1]];
    return key ? t(key, { detail }) : detail;
  };
  return { t, tErr, lang, setLang };
}
