// Engine sidecar supervisor (acceptance P1 / P4).
//
// The native engine (idletoken-worker / idletoken-coord) is a separate process the
// client launches and babysits (design philosophy 17). This module owns that
// lifecycle: spawn as a Tauri sidecar, capture stdout/stderr into a ring
// buffer, detect exits, restart with exponential backoff, and give up after
// repeated quick crashes. State changes and log lines are pushed to the
// webview as events (`engine:status` / `engine:log`) so the UI stays live
// without polling — the JS side of this contract is
// client/src/provider/engineTauri.ts.
//
// Multi-child: the supervisor keeps one independent slot per role, keyed by
// "coordinator" / "worker". A machine chosen as coordinator runs BOTH (coord +
// a co-located worker) so it also contributes compute (P4); a plain worker
// machine runs one. Each slot has its own backoff/generation; the status the
// UI sees is an aggregate across the live slots.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_shell::process::CommandChild;
use tauri_plugin_shell::process::CommandEvent;
use tauri_plugin_shell::ShellExt;

const LOG_CAPACITY: usize = 500;
/// Role key for the marketplace platform agent (`idletoken-platform-agent`). It
/// shares the supervisor machinery (backoff, ring buffer, generations) but is
/// EXCLUDED from the aggregate engine status: sharing compute and running the
/// inference engine are independent lifecycles in the UI, and stopping one
/// must not silently stop the other. Its status is pushed separately on the
/// `platform-agent:status` event.
pub const ROLE_PLATFORM_AGENT: &str = "platform-agent";
/// Give up (state = crashed) after this many consecutive quick crashes.
const MAX_QUICK_RESTARTS: u32 = 5;
/// A process that stayed up this long counts as stable: the restart counter
/// resets, so a rare crash after hours of work doesn't inch toward giving up.
const STABLE_UPTIME_MS: u64 = 60_000;

#[derive(Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineState {
    Stopped,
    Starting,
    Running,
    Restarting,
    Crashed,
}

impl EngineState {
    fn as_str(self) -> &'static str {
        match self {
            EngineState::Stopped => "stopped",
            EngineState::Starting => "starting",
            EngineState::Running => "running",
            EngineState::Restarting => "restarting",
            EngineState::Crashed => "crashed",
        }
    }
    /// Aggregate priority: a more-alarming/active state wins when several slots
    /// disagree, so the single status pill never hides a crashed child.
    fn rank(self) -> u8 {
        match self {
            EngineState::Crashed => 4,
            EngineState::Starting => 3,
            EngineState::Restarting => 2,
            EngineState::Running => 1,
            EngineState::Stopped => 0,
        }
    }
}

#[derive(Clone, Serialize)]
pub struct LogLine {
    ts: u64,
    stream: &'static str,
    line: String,
}

/// Mirror of the TS `EngineStatus` (minus `source`, added JS-side). This is the
/// aggregate over all role slots; `role` becomes e.g. "coordinator+worker".
#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineStatus {
    state: EngineState,
    role: Option<String>,
    pid: Option<u32>,
    started_at: Option<u64>,
    restarts: u32,
    last_exit_code: Option<i32>,
    /// Set when the engine refused to join for a reason retrying cannot fix —
    /// the hardware floor, or the coordinator turning this node away (wrong OS
    /// family, say). Carries the engine's own sentence so the UI can show it
    /// instead of a bare "crashed". See IDLETOKEN_JOIN_REFUSED_MARK in
    /// include/idletoken_resource.h.
    refused_reason: Option<String>,
}

/// One supervised sidecar process (a role's lifecycle).
struct Slot {
    state: EngineState,
    args: Vec<String>,
    /// Extra env vars for the sidecar (e.g. an internal repository override
    /// used by diagnostics and compatibility tests).
    env: Vec<(String, String)>,
    pid: Option<u32>,
    started_at: Option<u64>,
    restarts: u32,
    last_exit_code: Option<i32>,
    /// The engine said "I will not join, and restarting will not help".
    /// Suppresses the backoff loop; cleared on the next user-initiated start.
    refused_reason: Option<String>,
    child: Option<CommandChild>,
    /// Bumped on every start/stop touching this slot. A supervisor loop that
    /// observes a generation different from the one it was spawned with is
    /// stale and must exit — this is how "stop" and "user restart" cancel the
    /// old loop without signals.
    generation: u64,
}

impl Slot {
    fn starting(args: Vec<String>, env: Vec<(String, String)>, generation: u64) -> Self {
        Slot {
            state: EngineState::Starting,
            args,
            env,
            pid: None,
            started_at: None,
            restarts: 0,
            last_exit_code: None,
            refused_reason: None,
            child: None,
            generation,
        }
    }
}

/// Marker the engine prints on the one refusal it wants the client to surface.
/// Mirrors IDLETOKEN_JOIN_REFUSED_MARK in include/idletoken_resource.h — change
/// both together.
///
/// This is the GENERIC refusal channel: whatever sentence the engine sends
/// through it is displayed verbatim (hardware floor, mixed-OS cluster, and —
/// WS-C — "upgrade machine X" for a llama.cpp version mismatch). New refusal
/// kinds on the engine side need no client change.
const JOIN_REFUSED_MARK: &str = "JOIN_REFUSED: ";

/// Second refusal spelling (v2, llamacpp mode): the coordinator's scheduler
/// prints `idletoken-coord: refuse: <reason>` and exits 3 when the model does
/// not fit / the context floor cannot be met. Same contract as the marker —
/// the sentence is the whole point (results/llamacpp-b2b4-20260814.md).
const COORD_REFUSE_MARK: &str = "idletoken-coord: refuse: ";

/// Exit code the coordinator uses for a scheduler refusal (llamacpp mode).
/// A refusal is a decision, not a crash: retrying repeats it verbatim.
const COORD_REFUSE_EXIT: i32 = 3;

/// Pull the reason out of an engine stderr line, if that line is a refusal.
/// The engine prefixes its own name, so match on the marker anywhere in the
/// line rather than at the start.
fn refusal_reason(line: &str) -> Option<String> {
    let after = line
        .split_once(JOIN_REFUSED_MARK)
        .or_else(|| line.split_once(COORD_REFUSE_MARK))
        .or_else(|| line.split_once("platform-agent: refuse: "))
        .map(|x| x.1)?;
    let reason = after.trim();
    if reason.is_empty() {
        None
    } else {
        Some(reason.to_string())
    }
}

struct Inner {
    /// role ("coordinator" | "worker") -> its supervised process.
    slots: HashMap<String, Slot>,
    /// Monotonic source for slot generations (shared so stop can invalidate
    /// every live loop with fresh, never-reused values).
    gen_counter: u64,
    logs: VecDeque<LogLine>,
}

pub struct Engine(Mutex<Inner>);

impl Default for Engine {
    fn default() -> Self {
        Engine(Mutex::new(Inner {
            slots: HashMap::new(),
            gen_counter: 0,
            logs: VecDeque::with_capacity(LOG_CAPACITY),
        }))
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Collapse every engine role slot into the single status the UI renders.
/// The platform agent slot is deliberately skipped (see ROLE_PLATFORM_AGENT).
fn aggregate_status(inner: &Inner) -> EngineStatus {
    let mut state = EngineState::Stopped;
    let mut pid: Option<u32> = None;
    let mut restarts = 0u32;
    let mut started_at: Option<u64> = None;
    let mut last_exit_code: Option<i32> = None;
    let mut refused_reason: Option<String> = None;
    let mut roles: Vec<&str> = Vec::new();

    for (role, slot) in inner.slots.iter() {
        if role == ROLE_PLATFORM_AGENT {
            continue;
        }
        if slot.state != EngineState::Stopped {
            roles.push(role.as_str());
        }
        if slot.state.rank() > state.rank() {
            state = slot.state;
        }
        restarts = restarts.max(slot.restarts);
        // Prefer the coordinator's pid as the representative one.
        if slot.pid.is_some() && (pid.is_none() || role == "coordinator") {
            pid = slot.pid;
        }
        if let Some(t) = slot.started_at {
            started_at = Some(started_at.map_or(t, |s| s.min(t)));
        }
        if slot.last_exit_code.is_some() {
            last_exit_code = slot.last_exit_code;
        }
        if refused_reason.is_none() {
            refused_reason = slot.refused_reason.clone();
        }
    }
    roles.sort_unstable();
    EngineStatus {
        state,
        role: if roles.is_empty() {
            None
        } else {
            Some(roles.join("+"))
        },
        pid,
        started_at,
        restarts,
        last_exit_code,
        refused_reason,
    }
}

/// Status of one specific role slot (the platform agent's own pill).
fn slot_status(inner: &Inner, role: &str) -> EngineStatus {
    match inner.slots.get(role) {
        Some(s) => EngineStatus {
            state: s.state,
            role: if s.state != EngineState::Stopped {
                Some(role.to_string())
            } else {
                None
            },
            pid: s.pid,
            started_at: s.started_at,
            restarts: s.restarts,
            last_exit_code: s.last_exit_code,
            refused_reason: s.refused_reason.clone(),
        },
        None => EngineStatus {
            state: EngineState::Stopped,
            role: None,
            pid: None,
            started_at: None,
            restarts: 0,
            last_exit_code: None,
            refused_reason: None,
        },
    }
}

fn emit_status(app: &AppHandle) {
    let engine = app.state::<Engine>();
    let (agg, agent) = {
        let inner = engine.0.lock().unwrap();
        (
            aggregate_status(&inner),
            slot_status(&inner, ROLE_PLATFORM_AGENT),
        )
    };
    let _ = app.emit("engine:status", &agg);
    let _ = app.emit("platform-agent:status", &agent);
}

fn push_log(app: &AppHandle, role: &str, stream: &'static str, line: String) {
    // Tag the role so a coordinator machine's two children are distinguishable.
    let line = format!("[{role}] {line}");
    // Mirror to the client's own stderr so `idletoken-client` run from a terminal
    // (or a CI harness) shows the engine lifecycle without the UI.
    eprintln!("[engine {stream}] {line}");
    let entry = LogLine {
        ts: now_ms(),
        stream,
        line,
    };
    {
        let engine = app.state::<Engine>();
        let mut inner = engine.0.lock().unwrap();
        if inner.logs.len() >= LOG_CAPACITY {
            inner.logs.pop_front();
        }
        inner.logs.push_back(entry.clone());
    }
    let _ = app.emit("engine:log", &entry);
}

/// NO_PROXY value for every child process this supervisor spawns.
///
/// A local HTTP proxy (Clash and friends) that intercepts loopback traffic
/// hijacks the coordinator's SSE stream and swallows the end-of-stream signal,
/// leaving clients hung forever (known trap, documented in the user guide).
/// The engine talks to itself over 127.0.0.1, so loopback must always bypass
/// the proxy. The user's own NO_PROXY entries are kept — loopback is appended,
/// never substituted.
fn merged_no_proxy() -> String {
    let existing = std::env::var("NO_PROXY")
        .or_else(|_| std::env::var("no_proxy"))
        .unwrap_or_default();
    let mut parts: Vec<String> = existing
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    for needed in ["127.0.0.1", "localhost"] {
        if !parts.iter().any(|p| p.eq_ignore_ascii_case(needed)) {
            parts.push(needed.to_string());
        }
    }
    parts.join(",")
}

fn sidecar_name(role: &str) -> &'static str {
    // "worker" and "weights" (the repo server) are both the worker binary.
    if role == "coordinator" {
        "idletoken-coord"
    } else if role == ROLE_PLATFORM_AGENT {
        "idletoken-platform-agent"
    } else {
        "idletoken-worker"
    }
}

/// One supervisor loop per (role, user-initiated start). Spawns the sidecar,
/// drains its output, and on exit decides between backoff-restart and giving
/// up. `role` is "coordinator" or "worker".
fn supervise(app: AppHandle, role: String, generation: u64) {
    tauri::async_runtime::spawn(async move {
        loop {
            let (args, extra_env) = {
                let engine = app.state::<Engine>();
                let inner = engine.0.lock().unwrap();
                match inner.slots.get(&role) {
                    Some(s) if s.generation == generation => (s.args.clone(), s.env.clone()),
                    _ => return, // superseded by a stop or a newer start
                }
            };

            let spawned = app
                .shell()
                .sidecar(sidecar_name(&role))
                .map_err(|e| e.to_string())
                .and_then(|mut c| {
                    // Engine self-destructs if this client dies (even SIGKILL)
                    // — see the IDLETOKEN_DIE_WITH_PARENT handling in the engine.
                    // PARENT_PID lets the Windows side watch our process handle
                    // (Linux uses PR_SET_PDEATHSIG and ignores it).
                    c = c
                        .env("IDLETOKEN_DIE_WITH_PARENT", "1")
                        .env("IDLETOKEN_PARENT_PID", std::process::id().to_string());
                    // Loopback must bypass any local HTTP proxy (Clash et al.
                    // hijack 127.0.0.1 SSE and eat the stream end); set every
                    // spelling libraries look at. See merged_no_proxy.
                    let no_proxy = merged_no_proxy();
                    c = c.env("NO_PROXY", &no_proxy).env("no_proxy", &no_proxy);
                    for (k, v) in &extra_env {
                        c = c.env(k, v);
                    }
                    c.args(args).spawn().map_err(|e| e.to_string())
                });

            let mut rx = match spawned {
                Ok((rx, child)) => {
                    let engine = app.state::<Engine>();
                    let mut inner = engine.0.lock().unwrap();
                    match inner.slots.get_mut(&role) {
                        Some(s) if s.generation == generation => {
                            s.pid = Some(child.pid());
                            s.child = Some(child);
                            s.state = EngineState::Running;
                            s.started_at = Some(now_ms());
                        }
                        _ => {
                            let _ = child.kill(); // stopped while we were spawning
                            return;
                        }
                    }
                    drop(inner);
                    emit_status(&app);
                    rx
                }
                Err(e) => {
                    push_log(&app, &role, "stderr", format!("spawn failed: {e}"));
                    if should_retry_after_exit(&app, &role, generation, None).await {
                        continue;
                    }
                    return;
                }
            };

            let mut exit_code: Option<i32> = None;
            // Last non-empty stderr line: the fallback reason when the engine
            // exits with the refusal code without printing either marker (e.g.
            // "could not measure this machine's memory" before a llamacpp-mode
            // start). The marker lines stay authoritative when present.
            let mut last_stderr = String::new();
            while let Some(ev) = rx.recv().await {
                match ev {
                    CommandEvent::Stdout(bytes) => {
                        push_log(
                            &app,
                            &role,
                            "stdout",
                            String::from_utf8_lossy(&bytes).trim_end().to_string(),
                        );
                    }
                    CommandEvent::Stderr(bytes) => {
                        let line = String::from_utf8_lossy(&bytes).trim_end().to_string();
                        // A refusal must be caught HERE, not inferred from the
                        // exit code: only this line carries the reason, and the
                        // reason is the whole point (a bare "crashed" pill sent
                        // the user to a log ring buffer they never open).
                        if let Some(reason) = refusal_reason(&line) {
                            let engine = app.state::<Engine>();
                            let mut inner = engine.0.lock().unwrap();
                            if let Some(s) = inner.slots.get_mut(&role) {
                                if s.generation == generation {
                                    s.refused_reason = Some(reason);
                                }
                            }
                        }
                        if !line.trim().is_empty() {
                            last_stderr = line.clone();
                        }
                        push_log(&app, &role, "stderr", line);
                    }
                    CommandEvent::Error(e) => {
                        push_log(&app, &role, "stderr", format!("process error: {e}"));
                    }
                    CommandEvent::Terminated(t) => {
                        exit_code = t.code;
                        break;
                    }
                    _ => {}
                }
            }

            // Exit 3 IS the coordinator saying "this configuration cannot run"
            // (llamacpp scheduler refusal). If no marker line supplied the
            // sentence, the last stderr line is the best available one — a
            // backoff loop here would re-print the same refusal five times and
            // end in "crashed" with the reason buried.
            if exit_code == Some(COORD_REFUSE_EXIT) {
                let engine = app.state::<Engine>();
                let mut inner = engine.0.lock().unwrap();
                if let Some(s) = inner.slots.get_mut(&role) {
                    if s.generation == generation && s.refused_reason.is_none() {
                        s.refused_reason = Some(if last_stderr.is_empty() {
                            // Client-authored sentence (not engine verbatim), so
                            // it carries a code the UI can localize — the
                            // "[CODE] detail" convention (ERROR_KEYS, i18n.ts).
                            "[ENGINE_REFUSED_SILENT] the engine refused to start (exit 3) with no reason on stderr — check the engine log".to_string()
                        } else {
                            last_stderr.clone()
                        });
                    }
                }
            }

            if !should_retry_after_exit(&app, &role, generation, exit_code).await {
                return;
            }
        }
    });
}

/// Book-keep a slot's exit and sleep the backoff. Returns false when the loop
/// must end: superseded generation, or too many consecutive quick crashes.
async fn should_retry_after_exit(
    app: &AppHandle,
    role: &str,
    generation: u64,
    code: Option<i32>,
) -> bool {
    let delay_s;
    {
        let engine = app.state::<Engine>();
        let mut inner = engine.0.lock().unwrap();
        let s = match inner.slots.get_mut(role) {
            Some(s) if s.generation == generation => s,
            _ => return false, // user stopped it; the exit is expected
        };
        s.child = None;
        s.pid = None;
        s.last_exit_code = code;
        let uptime = s
            .started_at
            .map(|t| now_ms().saturating_sub(t))
            .unwrap_or(0);
        s.started_at = None;
        // A refusal is a decision, not a crash. Restarting repeats it five
        // times, ends in "crashed", and buries the one sentence that explains
        // what the user has to change. Stop now and keep the reason.
        if let Some(reason) = s.refused_reason.clone() {
            s.state = EngineState::Crashed;
            drop(inner);
            emit_status(app);
            push_log(
                app,
                role,
                "stderr",
                format!("not joining: {reason} (not retrying)"),
            );
            return false;
        }
        if uptime >= STABLE_UPTIME_MS {
            s.restarts = 0;
        }
        if s.restarts >= MAX_QUICK_RESTARTS {
            s.state = EngineState::Crashed;
            drop(inner);
            emit_status(app);
            push_log(
                app,
                role,
                "stderr",
                format!("engine kept crashing (last exit {code:?}); giving up until started again"),
            );
            return false;
        }
        s.restarts += 1;
        s.state = EngineState::Restarting;
        // 2s, 4s, 8s, 16s, 30s
        delay_s = (1u64 << s.restarts.min(5)).min(30);
        drop(inner);
        emit_status(app);
        push_log(
            app,
            role,
            "stderr",
            format!("engine exited (code {code:?}); restarting in {delay_s}s"),
        );
    }
    tokio::time::sleep(Duration::from_secs(delay_s)).await;
    let engine = app.state::<Engine>();
    let inner = engine.0.lock().unwrap();
    matches!(inner.slots.get(role), Some(s) if s.generation == generation)
}

/// Aggregate lifecycle state as the wire string ("stopped" | "starting" | ...),
/// for the pairing layer to report this machine's progress to the roster.
pub fn current_state_str(app: &AppHandle) -> &'static str {
    let engine = app.state::<Engine>();
    let inner = engine.0.lock().unwrap();
    aggregate_status(&inner).state.as_str()
}

/// One role's own lifecycle state ("stopped" when that role has no slot).
///
/// Not the aggregate: `aggregate_status` reports the highest-ranked state
/// across every slot, and Crashed outranks Running — so a stale crashed
/// "worker" from an earlier run would describe a perfectly healthy
/// coordinator as crashed. Anything that acts on a role's liveness (the
/// pairing layer tearing a forming cluster down, 2026-08-15) has to ask about
/// that role.
pub fn role_state_str(app: &AppHandle, role: &str) -> &'static str {
    let engine = app.state::<Engine>();
    let inner = engine.0.lock().unwrap();
    inner
        .slots
        .get(role)
        .map(|s| s.state.as_str())
        .unwrap_or("stopped")
}

/// Record a permanent failure that happened *inside* a healthy sidecar.
///
/// The client supervises `idletoken-coord`; the coordinator in turn supervises
/// the llama engine. When the engine gives up (five quick restarts, "a restart
/// will not help") the coordinator process is still perfectly alive, so nothing
/// in this module notices — the role stays "running" and every liveness check
/// here answers honestly that it is. The failure is only visible in the
/// coordinator's own status, which the pairing layer polls; this is how that
/// knowledge gets onto the card the user is actually looking at.
///
/// Same field the join-refusal path uses, so the UI needs no new state: it
/// suppresses the backoff loop and is cleared by the next user-initiated start.
pub fn note_role_refusal(app: &AppHandle, role: &str, reason: &str) {
    let engine = app.state::<Engine>();
    let mut inner = engine.0.lock().unwrap();
    if let Some(slot) = inner.slots.get_mut(role) {
        if slot.refused_reason.is_none() {
            slot.refused_reason = Some(reason.to_string());
        }
    }
}

/// Tear down a formation attempt after the engine *inside* a healthy sidecar
/// has stopped permanently.
///
/// Merely recording the refusal is not enough: the coordinator process is
/// still alive, so the next Start would fail with "coordinator already
/// running". Preserve the refusal on the stopped slot (for the UI), then stop
/// every inference sidecar from this attempt. `start_engine` replaces that
/// slot on the next explicit Start, which clears the old reason and makes the
/// retry real rather than another stuck state.
pub fn stop_after_permanent_failure(app: &AppHandle, role: &str, reason: &str) {
    note_role_refusal(app, role, reason);
    stop_matching(app, |r| r != ROLE_PLATFORM_AGENT);
    push_log(
        app,
        role,
        "stderr",
        format!("engine stopped after a permanent failure: {reason}"),
    );
}

/// Start (or restart) one role's sidecar. Public (not just a command) so the
/// pairing layer can materialize the cluster through the exact same path the UI
/// uses. Idempotent per role: starting a role that is already active is an
/// error, but the coordinator machine can start "coordinator" and "worker"
/// independently.
pub fn start_engine(
    app: &AppHandle,
    role: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
) -> Result<(), String> {
    if role != "worker" && role != "coordinator" && role != "weights" && role != ROLE_PLATFORM_AGENT
    {
        return Err(format!("unknown role: {role}"));
    }
    let generation;
    {
        let engine = app.state::<Engine>();
        let mut inner = engine.0.lock().unwrap();
        if role == ROLE_PLATFORM_AGENT {
            let coord = inner.slots.get("coordinator").filter(|s| matches!(
                s.state,
                EngineState::Starting | EngineState::Running | EngineState::Restarting
            ));
            check_agent_profile(coord.map(|s| s.args.as_slice()).unwrap_or_default(), &args)?;
        } else if role == "coordinator" && flag_value(&args, "--strata-qwen").is_some() {
            // A late resume from the previous service must not win the race
            // between stopping its agent and creating this coordinator.
            if let Some(agent) = inner.slots.get(ROLE_PLATFORM_AGENT).filter(|s| matches!(
                s.state,
                EngineState::Starting | EngineState::Running | EngineState::Restarting
            )) {
                check_agent_profile(&args, &agent.args)?;
            }
        }
        if let Some(s) = inner.slots.get(&role) {
            if matches!(
                s.state,
                EngineState::Starting | EngineState::Running | EngineState::Restarting
            ) {
                return Err(format!("{role} already running"));
            }
        }
        inner.gen_counter += 1;
        generation = inner.gen_counter;
        inner
            .slots
            .insert(role.clone(), Slot::starting(args, env, generation));
        drop(inner);
        emit_status(app);
    }
    push_log(app, &role, "stdout", format!("starting {role} sidecar"));
    supervise(app.clone(), role, generation);
    Ok(())
}

/// Stop every slot whose role matches `want` (invalidate its loop with a fresh
/// generation, mark stopped, kill the child).
fn stop_matching(app: &AppHandle, want: impl Fn(&str) -> bool) {
    let mut children: Vec<CommandChild> = Vec::new();
    {
        let engine = app.state::<Engine>();
        let mut inner = engine.0.lock().unwrap();
        // Invalidate each live loop with a fresh generation, then mark stopped.
        let roles: Vec<String> = inner.slots.keys().filter(|r| want(r)).cloned().collect();
        for role in roles {
            inner.gen_counter += 1;
            let g = inner.gen_counter;
            if let Some(s) = inner.slots.get_mut(&role) {
                s.generation = g;
                if let Some(c) = s.child.take() {
                    children.push(c);
                }
                s.state = EngineState::Stopped;
                s.pid = None;
                s.started_at = None;
                s.restarts = 0;
            }
        }
        drop(inner);
        emit_status(app);
    }
    for c in children {
        // SIGTERM first, hard kill as the backstop (unix). CommandChild::kill
        // is SIGKILL, and a SIGKILLed coordinator in llamacpp mode cannot take
        // its idletoken-server child down — on macOS (no PR_SET_PDEATHSIG) that
        // orphaned a idletoken-server holding the model in RAM after every clean
        // client quit (seen live 2026-08-14; the gap is documented in
        // results/llamacpp-b1-sidecar-20260814.md deviations #4). The
        // coordinator handles SIGTERM by shutting the sidecar down cleanly.
        #[cfg(unix)]
        {
            let pid = c.pid();
            let terminated = std::process::Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if terminated {
                // Grace period, then make sure. If the app is exiting, this
                // task dies with it — the SIGTERM is already delivered, which
                // is the part that matters.
                tauri::async_runtime::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(2500)).await;
                    let _ = c.kill();
                });
                continue;
            }
            let _ = c.kill();
        }
        #[cfg(not(unix))]
        {
            let _ = c.kill();
        }
    }
}

/// Stop the inference-engine sidecars (worker/coordinator/weights). The
/// platform agent is deliberately NOT touched: leaving the cluster or pressing
/// the engine card's Stop must not silently end compute sharing — in relay
/// mode the agent just waits for a coordinator to come back.
pub fn stop_engine(app: &AppHandle) -> Result<(), String> {
    stop_matching(app, |r| r != ROLE_PLATFORM_AGENT);
    push_log(app, "engine", "stdout", "engine stopped by user".into());
    Ok(())
}

/// Stop everything including the platform agent (app shutdown path).
pub fn stop_all(app: &AppHandle) -> Result<(), String> {
    stop_matching(app, |_| true);
    push_log(app, "engine", "stdout", "all sidecars stopped".into());
    Ok(())
}

#[tauri::command]
pub fn engine_start(app: AppHandle, role: String, args: Option<Vec<String>>) -> Result<(), String> {
    let args = args.unwrap_or_default();
    if args.iter().any(|arg| matches!(arg.split('=').next(),
        Some("--strata-qwen" | "--strata-bin" | "--strata-required"))) {
        return Err("Select Strata through an installed profile".into());
    }
    start_engine(&app, role, args, Vec::new())
}

#[tauri::command]
pub fn engine_stop(app: AppHandle) -> Result<(), String> {
    stop_engine(&app)
}

#[tauri::command]
pub fn engine_status(state: State<'_, Engine>) -> EngineStatus {
    aggregate_status(&state.0.lock().unwrap())
}

#[tauri::command]
pub fn engine_logs(state: State<'_, Engine>, max_lines: Option<usize>) -> Vec<LogLine> {
    let inner = state.0.lock().unwrap();
    let n = max_lines.unwrap_or(200).min(LOG_CAPACITY);
    let skip = inner.logs.len().saturating_sub(n);
    inner.logs.iter().skip(skip).cloned().collect()
}

/// Start the marketplace platform agent under the same supervisor as the
/// engine sidecars (crash backoff, log ring, status pushed on the
/// `platform-agent:status` event). Relay mode (integration plan 4.2): the
/// agent dials OUT to the platform (long-poll), so no inbound port is opened
/// on the home side; it self-registers the provider, reconnects on drops, and
/// waits for the local coordinator — starting before the cluster is ready is
/// allowed and honest ("waiting for coord" shows in the log tail).
///
/// A missing `idletoken-platform-agent` sidecar binary fails exactly like a
/// missing engine binary: "spawn failed: …" in the log, backoff, then crashed.
///
/// SECURITY (2026-08-20 audit A-P0-4): the coordinator token now travels in the
/// child's ENVIRONMENT, not its argv — `/proc/<pid>/cmdline` is world-readable
/// on Linux and `ps` shows argv everywhere, so any other account on the machine
/// could read it. `/proc/<pid>/environ` is owner-only, and the variable is set
/// on the child (`Command::env`), never on this process.
///
/// Both secrets now travel this way: the coord token as `IDLETOKEN_API_TOKEN`
/// and the platform JWT as `IDLETOKEN_PLATFORM_JWT` (A-P0-4, closed 2026-08-21).
/// The agent reads both from the environment (`src/tools/platform_agent.c`),
/// with an explicit `--jwt`/`--coord-token` flag still winning if given, so
/// nothing account-spending sits in argv where any local user could read it.
///
/// Do NOT log either — push_log never prints slot args or env, and nothing here
/// persists them; the frontend passes the live session token on each start.
/// The socket the platform agent hands the buyer's plaintext to the
/// coordinator over, in shared mode.
///
/// Why the client owns this path: the coordinator and the agent are two
/// separate processes that must agree on it, and the client is the only thing
/// that starts both. Deriving it independently on each side would be a second
/// copy of a convention — the kind that drifts silently.
///
/// Why a socket at all: on loopback TCP that leg carries the prompt in the
/// clear, and one `tcpdump -i lo` reads it. Measured on a real node
/// 2026-08-16 (results/shared-mode-realmachine-20260816.md).
pub(crate) fn native_path_arg(path: &std::path::Path, purpose: &str) -> Result<String, String> {
    path.to_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("{purpose} is not valid Unicode: {}", path.display()))
}

pub(crate) fn coord_api_socket() -> Result<String, String> {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .map_err(|_| "coordinator socket path needs HOME or USERPROFILE".to_string())?;
    if home.is_empty() {
        return Err("coordinator socket path has an empty HOME/USERPROFILE".into());
    }
    let dir = std::path::PathBuf::from(home).join(".idletoken");
    std::fs::create_dir_all(&dir).map_err(|e| {
        format!(
            "cannot create the coordinator socket directory {}: {e}",
            dir.display()
        )
    })?;
    native_path_arg(&dir.join("coord-api.sock"), "coordinator socket path")
}

/// Preserve the platform's TLS scheme, custom port, IPv6 host and base path.
/// Both native consumers use the shared public HTTP transport.
pub(crate) fn engine_platform_url(url: &str) -> String {
    url.trim().trim_end_matches('/').to_string()
}

/// Where the agent should reach the relay, given an optional entry point the
/// platform named for this machine.
///
/// Why an override exists at all: a relay job carries the whole request, and an
/// image request is megabytes of it. The agent reads that body under a transfer
/// budget and hands the job back if the body has not arrived in time, so the
/// platform still has time to place it elsewhere. On a path with high RTT and
/// packet loss that budget turns "slow" into a hard, repeatable failure — the
/// same picture succeeds or is handed back depending on the minute. A regional
/// entry point terminates the TCP connection near the machine, which raises the
/// bytes that fit inside one budget by roughly 3x (measured 2026-09-16).
///
/// Scope is deliberately narrow: this moves the AGENT only. The control plane
/// (sign-in, heartbeat, catalog) keeps its direct TLS path — those are hundreds
/// of bytes, they are nowhere near any transfer budget, and routing them
/// through one more hop would buy nothing while widening what that hop sees.
///

#[tauri::command]
pub fn platform_agent_start(
    app: AppHandle,
    platform_url: String,
    jwt: String,
    name: String,
    coord_api_port: u16,
    coord_token: String,
    model_id: String,
    quant: String,
) -> Result<(), String> {
    let platform_url = platform_url.trim().to_string();
    if platform_url.is_empty() {
        return Err("[PLATFORM_URL_EMPTY] platform URL is empty — set it in Settings first".into());
    }
    // The configured public URL reaches the agent without changing its transport.
    let platform_url = engine_platform_url(&platform_url);
    if jwt.trim().is_empty() {
        return Err(
            "[PLATFORM_NO_SESSION] not signed in to the platform (no session token)".into(),
        );
    }
    // Must match the front end's default cluster name (settings.ts /
    // pairing.ts): account-mode pairing derives its secret from this value,
    // so a drifted fallback would split one account's machines in two.
    let name = if name.trim().is_empty() {
        "IdleToken-Home".to_string()
    } else {
        name.trim().to_string()
    };
    let mut args: Vec<String> = vec![
        "--relay".into(),
        "--platform".into(),
        platform_url,
        "--name".into(),
        name,
        "--coord".into(),
        format!("http://127.0.0.1:{coord_api_port}"),
    ];
    // What this machine actually serves. The agent's own default is
    // "dsv4-flash" (DSv4's platform billing id, a relic), and registration
    // happens once at startup — so an agent started without this registered
    // every machine as a DSv4 provider no matter what the engine loaded, and
    // the marketplace routed qwen requests around it while offering it DSv4
    // work it cannot do (found on a test machine, 2026-08-21: provider
    // online, listed, and unroutable for its real model).
    if !model_id.trim().is_empty() {
        args.push("--model".into());
        args.push(model_id.trim().to_string());
    }
    if !quant.trim().is_empty() {
        args.push("--quant".into());
        args.push(quant.trim().to_string());
    }
    // The coordinator's own API token. It has always been allowed to require
    // one; since overflow routing it MUST when borrowing is on, and the sharing
    // switch turns lending and borrowing on together. Without this the
    // coordinator answers 401 to every dispatched job and the machine looks to
    // its owner like one the platform stopped sending work to.
    //
    // Through the environment, not `--coord-token` (A-P0-4). The agent reads
    // IDLETOKEN_API_TOKEN as a fallback for exactly this argument — verified in
    // src/tools/platform_agent.c before switching, because a token the agent
    // never receives means every dispatched job comes back 401.
    let mut env: Vec<(String, String)> = Vec::new();
    // The platform JWT goes the same way (A-P0-4). It is the more valuable of
    // the two — it spends this account's Sparks — so it must not sit in argv
    // where /proc/<pid>/cmdline exposes it to any local user. The agent reads
    // IDLETOKEN_PLATFORM_JWT as its fallback (src/tools/platform_agent.c).
    env.push(("IDLETOKEN_PLATFORM_JWT".into(), jwt));
    if !coord_token.trim().is_empty() {
        env.push(("IDLETOKEN_API_TOKEN".into(), coord_token.trim().to_string()));
    }
    // Hand the plaintext over the socket instead of loopback TCP. The agent
    // treats this as exclusive: if the socket is not there it exits loudly
    // rather than falling back to a transport this machine's owner can sniff.
    let coord_socket = coord_api_socket()?;
    args.push("--coord-unix".into());
    args.push(coord_socket.clone());
    // A STABLE machine identity. Without --key-file the agent generates an
    // EPHEMERAL keypair per start (platform_agent.c load_or_make_key(NULL)),
    // and the platform now keys provider identity by that pubkey — so every
    // agent restart minted a brand-new provider row (measured 2026-08-24:
    // cluster-2 and cluster-3 within nine seconds, both orphans on the next
    // restart). The key lives beside the coord socket in ~/.idletoken.
    let dir = std::path::Path::new(&coord_socket)
        .parent()
        .ok_or_else(|| "coordinator socket path has no parent directory".to_string())?;
    args.push("--key-file".into());
    args.push(native_path_arg(
        &dir.join("agent.key"),
        "platform agent key path",
    )?);
    let args = args;
    start_engine(&app, ROLE_PLATFORM_AGENT.into(), args, env)
}

/// Stop only the platform agent (the engine sidecars keep running).
#[tauri::command]
pub fn platform_agent_stop(app: AppHandle) -> Result<(), String> {
    stop_matching(&app, |r| r == ROLE_PLATFORM_AGENT);
    push_log(
        &app,
        ROLE_PLATFORM_AGENT,
        "stdout",
        "platform agent stopped by user".into(),
    );
    Ok(())
}

/// The platform agent slot's own status (same shape as engine_status).
#[tauri::command]
pub fn platform_agent_status(state: State<'_, Engine>) -> EngineStatus {
    slot_status(&state.0.lock().unwrap(), ROLE_PLATFORM_AGENT)
}

/// Resolve the idletoken-server engine binary the coordinator will spawn.
///
/// It is staged NEXT TO the client executable — scripts/stage_sidecars.sh puts
/// it in target/debug/ for dev runs, and the bundler ships it beside the app
/// binary (tauri.conf.json externalBin) — the same resolution Tauri itself
/// uses for sidecars. `IDLETOKEN_LLAMA_SERVER_BIN` overrides for experiments,
/// matching the env var the coordinator reads.
///
/// A missing binary is a hard, worded error, not a silent fallback: hard
/// invariant 4 (docs/v2-rebuild-plan-2026-08.md §5) — if the engine cannot
/// start, the answer is red, never a mock.
pub(crate) fn llama_server_bin() -> Result<std::path::PathBuf, String> {
    if let Ok(p) = std::env::var("IDLETOKEN_LLAMA_SERVER_BIN") {
        if !p.is_empty() {
            let pb = std::path::PathBuf::from(&p);
            if pb.is_file() {
                return Ok(pb);
            }
            return Err(format!(
                "IDLETOKEN_LLAMA_SERVER_BIN points at {p}, which does not exist"
            ));
        }
    }
    let exe =
        std::env::current_exe().map_err(|e| format!("cannot locate this app's executable: {e}"))?;
    let dir = exe
        .parent()
        .ok_or_else(|| "cannot locate this app's directory".to_string())?;
    // The bundled name is ours (2026-08-15): upstream's "llama-server" in Task
    // Manager read as some third-party thing having installed itself. The
    // binary IS llama.cpp's server (attribution stays in About and NOTICE, as
    // MIT asks); only the file name is branded. The old name is still accepted
    // second so a checkout staged before the rename keeps working — the pair
    // was accidentally two copies of the NEW name, which quietly turned the
    // fallback off.
    let names: &[&str] = if cfg!(windows) {
        &["idletoken-server.exe", "llama-server.exe"]
    } else {
        &["idletoken-server", "llama-server"]
    };
    for name in names {
        let p = dir.join(name);
        if p.is_file() {
            return Ok(p);
        }
    }
    // "[CODE] detail": the UI localizes the sentence (with the fix-it steps)
    // and keeps the path as the variable detail; logs read fine as-is.
    Err(format!(
        "[ENGINE_BIN_MISSING] looked for {}",
        dir.join(names[0]).display()
    ))
}

/// Directory containing the pinned llama.cpp executables used by cluster
/// mode. The coordinator and every rpc worker must resolve their binaries from
/// one directory so the engine-version handshake compares like with like.
pub(crate) fn llama_engine_dir() -> Result<std::path::PathBuf, String> {
    if let Ok(p) = std::env::var("IDLETOKEN_ENGINE_DIR") {
        if !p.trim().is_empty() {
            let dir = std::path::PathBuf::from(p.trim());
            let rpc = dir.join(if cfg!(windows) {
                "idletoken-rpc-server.exe"
            } else {
                "idletoken-rpc-server"
            });
            let server_ok = ["idletoken-server", "llama-server"].iter().any(|n| {
                dir.join(if cfg!(windows) {
                    format!("{n}.exe")
                } else {
                    n.to_string()
                })
                .is_file()
            });
            if rpc.is_file() && server_ok {
                return Ok(dir);
            }
            return Err(format!(
                "IDLETOKEN_ENGINE_DIR must contain idletoken-server and idletoken-rpc-server (checked {})",
                dir.display()
            ));
        }
    }
    let server = llama_server_bin()?;
    let dir = server
        .parent()
        .ok_or_else(|| "cannot locate the llama.cpp engine directory".to_string())?
        .to_path_buf();
    let rpc = dir.join(if cfg!(windows) {
        "idletoken-rpc-server.exe"
    } else {
        "idletoken-rpc-server"
    });
    if !rpc.is_file() {
        return Err(format!(
            "the idletoken-rpc-server engine binary is missing (looked for {})",
            rpc.display()
        ));
    }
    Ok(dir)
}

/// Serve one GGUF on this machine through the coordinator's llamacpp
/// single-machine mode (v2 rebuild WS-D1; coordinator contract in
/// results/llamacpp-b1-sidecar-20260814.md / -b2b4-):
///
/// NOTE (2026-08-15): the open model intake that used to call this from the
/// UI was removed (curated registry only). The command stays: it is the
/// coordinator's llamacpp-mode contract, and the curated single-machine path
/// is expected to move onto it.
///
///   idletoken-coord --llama-server-bin P --llama-gguf P --http
///                   --api-bind H:P [--api-token T] [--ctx-size N] [--max-decode N]
///
/// No `--model-id`: the coordinator builds the manifest from the GGUF header
/// and /v1/models reports the auto id. The scheduler verdict (or refusal, exit
/// 3 + stderr) comes back through the supervisor's log/refusal channels.
///
/// Any engine sidecar already running is stopped first: a model switch is a
/// restart, never a hot swap (repo memory: a model switch tears the cluster
/// down and rebuilds it).
#[tauri::command]
pub fn llamacpp_serve(
    app: AppHandle,
    gguf_path: String,
    api_host: String,
    api_port: u16,
    api_token: String,
    ctx_size: u32,
    max_decode: u32,
    max_vram_mb: u32,
    max_ram_mb: u32,
) -> Result<(), String> {
    let gguf = gguf_path.trim().to_string();
    if gguf.is_empty() {
        return Err("no GGUF file selected".into());
    }
    if !std::path::Path::new(&gguf).is_file() {
        return Err(format!("GGUF file not found: {gguf}"));
    }
    let engine_bin = llama_server_bin()?;
    let engine_bin_arg = native_path_arg(&engine_bin, "llama-server path")?;
    // Loopback regardless of what the settings still say: the coordinator
    // rewrites a non-loopback API bind to 127.0.0.1 anyway (2026-08-15), and
    // passing one through would only add a warning line to explain away.
    let host = {
        let h = api_host.trim();
        if h.is_empty() || (!h.starts_with("127.") && h != "localhost") {
            "127.0.0.1"
        } else {
            h
        }
    };
    let mut args: Vec<String> = vec![
        // Same reasoning as the cluster path in pairing.rs: the engine is
        // started hardened whether or not this machine is currently serving
        // anyone else, because every one of those settings is fixed at spawn
        // and sharing is switched on later.
        "--shared".into(),
        "--llama-server-bin".into(),
        engine_bin_arg,
        "--llama-gguf".into(),
        gguf,
        "--http".into(),
        "--api-bind".into(),
        format!("{host}:{api_port}"),
    ];
    // Shared mode's second door. The TCP listener above stays — this machine's
    // own user talks to it — but platform work arrives on the socket, so the
    // buyer's plaintext never crosses the IP stack. Failure to construct the
    // path refuses startup here; omitting the door would only defer the failure
    // until sharing is requested and risks a future loopback fallback.
    args.push("--api-unix".into());
    args.push(coord_api_socket()?);
    // Through the environment, not `--api-token` (A-P0-4): argv is readable by
    // every account on the machine. The coordinator reads IDLETOKEN_API_TOKEN
    // as a fallback for this exact flag.
    let mut env: Vec<(String, String)> = Vec::new();
    if !api_token.is_empty() {
        env.push(("IDLETOKEN_API_TOKEN".into(), api_token));
    }
    // 0 = let the coordinator size the context from available memory (its
    // default asks for 32K and refuses below the 16K floor with a worded
    // reason). An explicit value is passed through and fit-checked engine-side.
    if ctx_size > 0 {
        args.push("--ctx-size".into());
        args.push(ctx_size.to_string());
    }
    if max_decode > 0 {
        args.push("--max-decode".into());
        args.push(max_decode.to_string());
    }
    // The "this machine's usage" sliders: cap what the coordinator's own
    // probe reports before it plans (0 = uncapped, same as the worker flag).
    if max_vram_mb > 0 {
        args.push("--max-vram-mb".into());
        args.push(max_vram_mb.to_string());
    }
    if max_ram_mb > 0 {
        args.push("--max-ram-mb".into());
        args.push(max_ram_mb.to_string());
    }
    // Idempotent for an IDENTICAL request: serving the same GGUF with the same
    // flags while that exact serve is already up (or still loading) is a no-op,
    // not a restart. Without this, a doubled trigger — a double-click, or the
    // macOS webview loading the page twice and re-running a UI-test directive —
    // killed a coordinator mid-load and re-measured a machine whose memory the
    // dying engine still held, which turned a fitting model into a refusal
    // (seen live, 2026-08-14). A DIFFERENT request still restarts below.
    {
        let engine = app.state::<Engine>();
        let inner = engine.0.lock().unwrap();
        if let Some(s) = inner.slots.get("coordinator") {
            if matches!(
                s.state,
                EngineState::Starting | EngineState::Running | EngineState::Restarting
            ) && s.args == args
                // The env is part of the request now that the API token lives
                // there (A-P0-4). Comparing args alone would make "same GGUF,
                // new token" look identical and skip the restart, leaving the
                // engine gated by the token the user just replaced.
                && s.env == env
            {
                return Ok(());
            }
        }
    }
    // Restart semantics: stop whatever engine sidecars run (the platform agent
    // keeps going — sharing compute is an independent lifecycle).
    stop_matching(&app, |r| r != ROLE_PLATFORM_AGENT);
    start_engine(&app, "coordinator".into(), args, env)
}

/// "Clear my cache now" (acceptance P5): one-shot `idletoken-worker --kv-clear`.
/// Fails honestly (surfaces in the UI) until the engine implements the flag —
/// the contract is defined here so the engine side has a fixed target.
/// `kv_dir` is settings.kvDir; empty/None = the engine's platform default dir.
#[tauri::command]
pub async fn clear_kv_cache(app: AppHandle, kv_dir: Option<String>) -> Result<(), String> {
    let sidecar = app
        .shell()
        .sidecar("idletoken-worker")
        .map_err(|e| format!("sidecar not found: {e}"))?;
    let mut args: Vec<String> = vec!["--kv-clear".into()];
    if let Some(d) = kv_dir {
        if !d.is_empty() {
            args.push("--kv-dir".into());
            args.push(d);
        }
    }
    let output = sidecar
        .args(args)
        .output()
        .await
        .map_err(|e| format!("failed to run worker: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "kv clear failed (exit {}): {}",
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(())
}

// Public URLs must reach both native consumers without transport downgrades.
#[cfg(test)]
mod engine_platform_url_tests {
    use super::engine_platform_url;

    #[test]
    fn preserves_scheme_authority_and_path() {
        for url in [
            "https://api.idletoken.ai",
            "https://api.idletoken.ai:443",
            "https://[2001:db8::1]:8443/platform",
            "http://localhost:8080",
        ] {
            assert_eq!(engine_platform_url(url), url);
        }
        assert_eq!(
            engine_platform_url(" https://example.test/base/ "),
            "https://example.test/base"
        );
    }
}

// Prepared packages are multi-file native models, never ordinary GGUF downloads.
// Only show the two known profiles. The coordinator authenticates the package,
// then the worker verifies every pinned weight before claiming readiness.
pub(crate) const MUSE_GLIMMER: &str = "muse-glimmer-1.5-30b-gsq-rco";
pub(crate) const LOCAL_ONLY_QWEN: &str = "qwen3.8-flash-next";
const QWEN: [(&str, &str, &str, &str); 2] = [
    ("qwen4-35b-a3b", "Qwen4-35B-A3B", "Compact-v2", "Qwen4-35B-A3B-Compact-v2-dense.gguf"),
    (LOCAL_ONLY_QWEN, "Qwen3.8-Flash-Next", "Q2_0", "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"),
];

#[tauri::command]
pub fn strata_qwen_profiles() -> Vec<serde_json::Value> {
    let mut profiles = Vec::new();
    if !cfg!(target_os = "windows") { return profiles; }
    let Ok(exe) = std::env::current_exe() else { return profiles };
    let Some(dir) = exe.parent() else { return profiles };
    let Some(parent) = dir.parent() else { return profiles };
    let runtime = dir.join("strata-qwen");
    if !runtime.join("python.exe").is_file() {
        return profiles;
    }
    let Ok(bytes) = std::fs::read(runtime.join("models.json")) else { return profiles };
    let Ok(models) = serde_json::from_slice::<serde_json::Value>(&bytes) else { return profiles };
    let root = parent.join("models");
    for (id, label, quant, name) in QWEN {
        let engine = if id == "qwen4-35b-a3b" { "engine-q4" } else { "engine" };
        if !runtime.join(engine).join("strata.exe").is_file() { continue; }
        let Some(model) = models.get(id) else { continue };
        let Some(files) = model.get("files").and_then(|v| v.as_array()) else { continue };
        if model["model"].as_str() != Some(id)
            || model["root"].as_str() != root.to_str()
            || !files.iter().any(|file| file["path"].as_str() == Some(name))
        {
            continue;
        }
        if !files.iter().all(|record| {
            let Some(rel) = record["path"].as_str() else { return false };
            if !std::path::Path::new(rel).components().all(|c| matches!(c, std::path::Component::Normal(_))) {
                return false;
            }
            root.join(rel).metadata().is_ok_and(|m| m.is_file() && Some(m.len()) == record["bytes"].as_u64())
        }) { continue; }
        if let Ok(path) = native_path_arg(&root.join(name), "Strata Qwen model") {
            profiles.push(serde_json::json!({"modelId":id,"label":label,"quant":quant,"path":path}));
        }
    }
    profiles
}

pub(crate) fn is_strata_qwen(id: &str) -> bool {
    QWEN.iter().any(|p| p.0 == id)
}

fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2).find(|p| p[0] == flag).map(|p| p[1].as_str())
}

fn check_agent_profile(coord: &[String], agent: &[String]) -> Result<(), String> {
    let active = flag_value(coord, "--strata-qwen");
    let requested = flag_value(agent, "--model");
    if active == Some(LOCAL_ONLY_QWEN) || requested == Some(LOCAL_ONLY_QWEN) {
        return Err("Flash-Next is local only".into());
    }
    if active.is_some() || requested.is_some_and(is_strata_qwen) {
        if active != requested || !QWEN.iter().any(|&(id, _, quant, _)| {
            active == Some(id) && flag_value(agent, "--quant") == Some(quant)
        }) {
            return Err("Provider registration does not match the active Strata model".into());
        }
    }
    Ok(())
}

pub(crate) fn matches_installed_qwen(
    profiles: &[serde_json::Value],
    id: &str,
    quant: &str,
    path: &str,
) -> bool {
    is_strata_qwen(id) && profiles.iter().any(|p| {
        p["modelId"].as_str() == Some(id)
            && p["quant"].as_str() == Some(quant)
            && p["path"].as_str() == Some(path)
    })
}

/// Called only after the explicit installed-profile action was checked by
/// pairing_start. Never infer the model from a user-supplied GGUF basename.
pub(crate) fn append_inference_backend(
    args: &mut Vec<String>,
    id: &str,
    ctx: u32,
    strata_enabled: bool,
    strata_qwen: bool,
) {
    if !cfg!(target_os = "windows") || ctx != 8192 {
        return;
    }
    if strata_qwen && is_strata_qwen(id) {
        args.extend(["--strata-qwen".into(), id.into()]);
        return;
    }
    if !strata_enabled || id != MUSE_GLIMMER {
        return;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("strata-glimmer").join("strata-glimmer.exe");
            if candidate.is_file() {
                if let Ok(path) = native_path_arg(&candidate, "Glimmer path") {
                    append_glimmer_candidate(args, path);
                }
            }
        }
    }
}

fn append_glimmer_candidate(args: &mut Vec<String>, path: String) {
    // The caller has already built the complete coordinator argument list.
    if !args.iter().any(|s| s == "--shared")
        || !args.iter().any(|s| s == "--api-unix")
        || args.iter().any(|s| matches!(s.as_str(),
            "--num-workers" | "--force-cluster" | "--mmproj-path" |
            "--mtp-draft-path" | "--tokenizer-only" | "--strata-bin"))
    {
        return;
    }
    args.extend(["--strata-bin".into(), path]);
}

#[cfg(test)]
mod backend_tests {
    use super::{append_glimmer_candidate, append_inference_backend, check_agent_profile, matches_installed_qwen, QWEN, LOCAL_ONLY_QWEN};

    #[test]
    fn provider_never_registers_flash_or_a_stale_qwen_identity() {
        let flash = ["--strata-qwen".into(), LOCAL_ONLY_QWEN.into()];
        let q4 = ["--strata-qwen".into(), "qwen4-35b-a3b".into()];
        let mut agent = ["--model".into(), "qwen4-35b-a3b".into(), "--quant".into(), "Compact-v2".into()];
        assert!(check_agent_profile(&flash, &agent).is_err());
        assert!(check_agent_profile(&q4, &agent).is_ok());
        assert!(check_agent_profile(&[], &agent).is_err());
        agent[3] = "Q2_0".into();
        assert!(check_agent_profile(&q4, &agent).is_err());
        agent[1] = LOCAL_ONLY_QWEN.into();
        assert!(check_agent_profile(&[], &agent).is_err());
        agent[1] = "qwen3-8b".into();
        assert!(check_agent_profile(&q4, &agent).is_err());
        assert!(check_agent_profile(&[], &agent).is_ok());
    }

    #[test]
    fn qwen_requires_an_explicit_installed_profile_and_exact_primary() {
        for (id, _, quant, leaf) in QWEN {
            let path = format!("installed/models/{leaf}");
            let profiles = [serde_json::json!({"modelId":id, "quant":quant, "path":path})];
            assert!(matches_installed_qwen(&profiles, id, quant, &path));
            assert!(!matches_installed_qwen(&profiles, id, quant, &format!("other/{leaf}")));
            assert!(!matches_installed_qwen(&profiles, id, "different", &path));
            assert!(!matches_installed_qwen(&profiles, "wrong", quant, &path));
            assert!(!matches_installed_qwen(&[], id, quant, &path));

            let mut args = vec!["--llama-gguf".into(), path];
            let before = args.clone();
            append_inference_backend(&mut args, id, 8192, true, false);
            append_inference_backend(&mut args, id, 4096, false, true);
            assert_eq!(args, before);
            if cfg!(target_os = "windows") {
                append_inference_backend(&mut args, id, 8192, false, true);
                assert_eq!(&args[before.len()..], ["--strata-qwen", id]);
            }
        }
    }

    #[test]
    fn glimmer_keeps_the_platform_socket_caps_and_overflow_unchanged() {
        let mut args = vec!["--shared", "--api-unix", "test.sock", "--max-vram-mb",
                            "15500", "--overflow-url", "https://example.invalid"]
            .into_iter().map(String::from).collect::<Vec<_>>();
        let before = args.clone();
        append_glimmer_candidate(&mut args, "test worker.exe".into());
        assert_eq!(&args[..before.len()], before.as_slice());
        assert_eq!(&args[before.len()..], ["--strata-bin", "test worker.exe"]);
        assert!(!args.iter().any(|s| s == "--local-8k" || s == "--strata-required"));
    }

    #[test]
    fn keep_other_deployments_on_the_original_engine() {
        for flag in ["--force-cluster", "--num-workers", "--mmproj-path",
                     "--mtp-draft-path", "--tokenizer-only", "--strata-bin"] {
            let mut args = vec!["--shared".to_string(), "--api-unix".into(),
                                "test.sock".into(), flag.into()];
            let before = args.clone();
            append_glimmer_candidate(&mut args, "test.exe".into());
            assert_eq!(args, before);
        }
        let mut no_agent = vec!["--shared".to_string()];
        append_glimmer_candidate(&mut no_agent, "test.exe".into());
        assert_eq!(no_agent, ["--shared"]);
    }
}

#[cfg(test)]
mod refusal_tests {
    use super::refusal_reason;

    #[test]
    fn join_refused_marker_yields_the_reason() {
        let line =
            "idletoken-worker: JOIN_REFUSED: this cluster runs linux; this machine runs macos";
        assert_eq!(
            refusal_reason(line).as_deref(),
            Some("this cluster runs linux; this machine runs macos")
        );
    }

    #[test]
    fn llamacpp_scheduler_refusal_yields_the_reason() {
        // Real shape from results/llamacpp-b2b4-20260814.md.
        let line = "idletoken-coord: refuse: this model needs 1.87 GiB at ctx 32768 but this machine has 1.60 GiB usable — 0.27 GiB short.";
        assert_eq!(
            refusal_reason(line).as_deref(),
            Some("this model needs 1.87 GiB at ctx 32768 but this machine has 1.60 GiB usable — 0.27 GiB short.")
        );
    }

    #[test]
    fn ordinary_stderr_is_not_a_refusal() {
        assert_eq!(refusal_reason("coord: scheduler: SINGLE: fits"), None);
        assert_eq!(
            refusal_reason("coord: refused 1.2.3.4 (worker): version"),
            None
        );
        assert_eq!(refusal_reason("idletoken-coord: JOIN_REFUSED: "), None); // empty reason
    }
}
