// Shared process lifetime, request identity and host-controlled launch boundary.
use std::collections::HashMap;
use std::collections::VecDeque;
use std::sync::mpsc::SyncSender;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_shell::process::CommandChild;
use tauri_plugin_shell::process::CommandEvent;
use tauri_plugin_shell::ShellExt;

const LOG_CAPACITY: usize = 500;
use tauri_plugin_shell::process::Command;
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
}
#[derive(Clone, Serialize)]
pub struct LogLine {
    ts: u64,
    stream: &'static str,
    line: String,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineStatus {
    state: EngineState,
    role: Option<String>,
    pid: Option<u32>,
    started_at: Option<u64>,
    restarts: u32,
    last_exit_code: Option<i32>,
    refused_reason: Option<String>,
    #[serde(flatten)]
    details: StatusExtras,
}

/// A dependent process may outlive neither its parent run nor its authorization.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ProcessIdentity {
    generation: u64,
    run: u64,
    pid: u32,
}

impl ProcessIdentity {
    fn check_owner(actual: Option<Self>, expected: Option<Self>) -> Result<(), String> {
        if actual != expected {
            return Err("LOCAL_NOT_READY".into());
        }
        Ok(())
    }

    fn ready(slot: &Slot) -> Option<Self> {
        let pid = slot.pid?;
        if slot.state != EngineState::Running
            || slot.child.is_none()
            || !crate::local_package::deployment::ready_process(pid)
        {
            return None;
        }
        Some(Self {
            generation: slot.generation,
            run: slot.run,
            pid,
        })
    }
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
    details: StatusExtras,
    child: Option<CommandChild>,
    /// Set only after this exact generation returned its readiness receipt.
    /// Before then there may be no control reader listening on the pipe.
    shutdown_armed: bool,
    /// One non-secret instance nonce, captured before dropping credentials.
    /// An actual OS exit event is the only source of this failure signal.
    review_exit: Option<(u64, String)>,
    owner: Option<ProcessIdentity>,
    /// Bumped on every start/stop touching this slot. A supervisor loop that
    /// observes a generation different from the one it was spawned with is
    /// stale and must exit — this is how "stop" and "user restart" cancel the
    /// old loop without signals.
    generation: u64,
    /// A crash restart retains its supervisor but must invalidate old controls,
    /// even on operating systems that quickly reuse a process id.
    run: u64,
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
            details: StatusExtras::default(),
            child: None,
            shutdown_armed: false,
            review_exit: None,
            owner: None,
            generation,
            run: 0,
        }
    }

    fn record_review_exit(&mut self, role: &str, code: Option<i32>) {
        // IDLETOKEN_LOCAL_REVIEW_CHANGED in idletoken_local_sidecar.h.
        if role == "coordinator"
            && code == Some(78)
            && !self.shutdown_armed
            && self.env.iter().any(|(k, _)| k == "IDLETOKEN_LOCAL_REVIEW")
        {
            self.review_exit = self
                .env
                .iter()
                .find(|(k, value)| k == "IDLETOKEN_INSTANCE" && value.len() == 32)
                .map(|(_, id)| (self.generation, id.clone()));
        }
    }

    fn review_changed(&self, instance: &str) -> bool {
        self.state == EngineState::Crashed
            && self.last_exit_code == Some(78)
            && self
                .review_exit
                .as_ref()
                .is_some_and(|(generation, id)| self.generation == *generation && id == instance)
    }
}
/// Marker the engine prints on the one refusal it wants the client to surface.
/// Mirrors IDLETOKEN_JOIN_REFUSED_MARK in include/idletoken_resource.h — change
/// both together.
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
    // The single-node and LAN planners print different prefixes on exit 3.
    // Preserve the leading error code for localization, even if the process
    // emits additional diagnostics before exiting. Logs keep the original line.
    if let Some(reason) = line
        .strip_prefix("idletoken-coord: ")
        .or_else(|| line.strip_prefix("coord: scheduler: "))
    {
        if reason.split_whitespace().next() == Some("[RESOURCE_INSUFFICIENT]") {
            return Some(reason.trim().to_owned());
        }
    }
    let after = line
        .split_once(JOIN_REFUSED_MARK)
        .or_else(|| line.split_once(COORD_REFUSE_MARK))
        .or_else(|| extra_refusal(line))
        .map(|x| x.1)?;
    let reason = after.trim();
    if reason.is_empty() {
        None
    } else {
        Some(reason.to_string())
    }
}

struct Inner {
    slots: HashMap<String, Slot>,
    /// Monotonic source for slot generations (shared so stop can invalidate
    /// every live loop with fresh, never-reused values).
    gen_counter: u64,
    policy: LaunchPolicy,
    // A detached child still owns its resources until the OS reports exit.
    reaping: HashMap<u64, String>,
    awaiting_receipt: Option<u64>,
    clean_coord_exit: Option<(u64, CoordExit)>,
    // A lossy hint can only prevent a fallback. It never enters usage,
    // authorization, failure history or the clean exit protocol.
    recovery_restriction: Option<(u64, u8)>,
    logs: VecDeque<LogLine>,
}

pub struct Engine(Mutex<Inner>);

impl Default for Engine {
    fn default() -> Self {
        Engine(Mutex::new(Inner {
            slots: HashMap::new(),
            gen_counter: 0,
            policy: LaunchPolicy::default(),
            reaping: HashMap::new(),
            awaiting_receipt: None,
            clean_coord_exit: None,
            recovery_restriction: None,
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

fn aggregate_status(inner: &Inner) -> EngineStatus {
    slot_status(inner, "coordinator")
}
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
            details: s.details.clone(),
        },
        None => EngineStatus {
            state: EngineState::Stopped,
            role: None,
            pid: None,
            started_at: None,
            restarts: 0,
            last_exit_code: None,
            refused_reason: None,
            details: StatusExtras::default(),
        },
    }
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

impl Engine {
    // A supervisor can sit in the task queue while the deployment is
    // cancelled. Take the session lock *before* the slot lock, matching
    // distribution::launch. The child handle is stored before either drops.
    fn attach_queued<T>(
        &self,
        role: &str,
        generation: u64,
        install: impl FnOnce(&mut Slot) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        crate::distribution::with_spawn(None, |pin, cancel| {
            self.install_pinned(role, generation, pin, cancel, install)
        })
    }

    fn install_pinned<T>(
        &self,
        role: &str,
        generation: u64,
        pin: &crate::distribution::Pin,
        cancel: &std::sync::atomic::AtomicBool,
        install: impl FnOnce(&mut Slot) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        self.install_running(role, generation, |slot| {
            if cancel.load(std::sync::atomic::Ordering::Acquire) {
                return Err("SELECTION_CANCELLED".into());
            }
            if role == "coordinator" {
                let arg = |key: &str| {
                    slot.args
                        .windows(2)
                        .find(|pair| pair[0] == key)
                        .map(|pair| pair[1].as_str())
                };
                if arg("--local-package") != Some(pin.key.as_str())
                    || arg("--ctx-size").and_then(|v| v.parse().ok()) != Some(pin.ctx)
                    || (arg("--local-target").is_none()
                        && arg("--local-cc").and_then(|v| v.parse().ok()) != Some(pin.cc))
                {
                    return Err("SELECTION_CHANGED".into());
                }
            } else if slot.owner.is_none() {
                // Dependent processes also require the exact owner's live
                // process identity, rechecked by install_running below.
                return Err("LOCAL_NOT_READY".into());
            }
            install(slot)
        })
    }

    fn install_running<T>(
        &self,
        role: &str,
        generation: u64,
        install: impl FnOnce(&mut Slot) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        let mut inner = self.0.lock().unwrap();
        let Some(slot) = inner.slots.get(role).filter(|s| s.generation == generation) else {
            return Ok(None);
        };
        // Recheck immediately before every spawn, including a retry. This
        // reads only an atomic readiness latch while holding the process lock.
        if let Some(owner) = slot.owner {
            if inner
                .slots
                .get("coordinator")
                .and_then(ProcessIdentity::ready)
                != Some(owner)
            {
                let slot = inner.slots.get_mut(role).unwrap();
                slot.refused_reason = Some("LOCAL_NOT_READY".into());
                slot.env.clear();
                return Err("LOCAL_NOT_READY".into());
            }
        }
        let slot = inner.slots.get_mut(role).unwrap();
        let result = install(slot)?;
        slot.run += 1;
        slot.shutdown_armed = false;
        slot.state = EngineState::Running;
        slot.started_at = Some(now_ms());
        slot.details = StatusExtras::default();
        Ok(Some(result))
    }
}

/// Probes and launch must see the same hardware. Never inherit a test
/// override, loader path, API credential or arbitrary proxy setting.
pub(crate) fn local_environment(mut command: Command) -> Command {
    command = command
        .env_clear()
        .env("IDLETOKEN_DIE_WITH_PARENT", "1")
        .env("IDLETOKEN_DESKTOP_CONTROL", "1")
        .env("IDLETOKEN_PARENT_PID", std::process::id().to_string())
        .env("NO_PROXY", "127.0.0.1,localhost");
    for key in [
        "SYSTEMROOT",
        "WINDIR",
        "SYSTEMDRIVE",
        "LANG",
        "LC_ALL",
        "TEMP",
        "TMP",
        "TMPDIR",
        "NUMBER_OF_PROCESSORS",
    ] {
        if let Ok(value) = std::env::var(key) {
            command = command.env(key, value);
        }
    }
    command
}

/// Construct the shell command outside the engine lock. Reading the slot,
/// spawning and publishing its child are a single operation under that lock.
/// Otherwise an OFF during spawn can clear the slot while the old command
/// still starts with its old authorization. Never wait for output here.
fn spawn_and_attach(
    app: &AppHandle,
    role: &str,
    generation: u64,
) -> Result<Option<tauri::async_runtime::Receiver<CommandEvent>>, String> {
    let mut command = command_for(app, role)?;
    app.state::<Engine>()
        .attach_queued(role, generation, |slot| {
            if slot.args.iter().any(|arg| arg == "--local-package") {
                command = local_environment(command);
                // Without HOME/USERPROFILE the coordinator opens a relative
                // engine log. Windows shortcuts start in read-only Program Files.
                #[cfg(windows)]
                {
                    let logs = app
                        .path()
                        .app_local_data_dir()
                        .map_err(|e| e.to_string())?
                        .join("engine-logs");
                    std::fs::create_dir_all(&logs).map_err(|e| e.to_string())?;
                    command = command.current_dir(logs);
                }
                command = configure_environment(command, slot);
                // The host keeps the installation lock until OS wait. A
                // second lock in the coordinator covers abrupt host loss.
                // Neither the renderer nor a model directory chooses it.
                let lease = crate::distribution::Installation::coordinator_lock(app)?;
                command = command
                    .env("IDLETOKEN_COORDINATOR_LOCK", lease)
                    .env("IDLETOKEN_APP_EXIT_RECEIPT", "1");
            }
            for (name, value) in &slot.env {
                if name.eq_ignore_ascii_case("IDLETOKEN_COORDINATOR_LOCK")
                    || name.eq_ignore_ascii_case("IDLETOKEN_APP_EXIT_RECEIPT")
                {
                    return Err("LOCAL_CONFIG".into());
                }
                command = command.env(name, value);
            }
            let (rx, child) = command
                .args(&slot.args)
                .spawn()
                .map_err(|e| e.to_string())?;
            slot.pid = Some(child.pid());
            slot.child = Some(child);
            Ok(rx)
        })
}

#[cfg(test)]
mod queued_spawn_tests {
    use super::*;
    use crate::distribution::{cancel_job, Pin};
    use std::sync::atomic::AtomicBool;

    fn queued(target: bool) -> (Engine, Pin) {
        let engine = Engine::default();
        let mut args = vec![
            "--local-package".into(),
            "profile".into(),
            "--ctx-size".into(),
            "32768".into(),
        ];
        if target {
            args.extend(["--local-target".into(), "verified-target".into()]);
        } else {
            args.extend(["--local-cc".into(), "89".into()]);
        }
        let slot = Slot::starting(args, Vec::new(), 7);
        engine
            .0
            .lock()
            .unwrap()
            .slots
            .insert("coordinator".into(), slot);
        let pin = Pin {
            key: "profile".into(),
            cc: if target { 0 } else { 89 },
            ctx: 32768,
            files: vec!["model.bin".into()],
            digests: ["a".repeat(64)].into(),
        };
        (engine, pin)
    }

    #[test]
    fn cancelling_an_already_queued_start_never_invokes_the_spawn_callback() {
        for target in [false, true] {
            let (engine, pin) = queued(target);
            let cancel = AtomicBool::new(false);
            assert!(!cancel_job(&cancel));
            assert!(cancel_job(&cancel));
            let never = |_: &mut Slot| -> Result<(), String> {
                panic!("a cancelled queued command cannot create a process")
            };
            let result = engine.install_pinned("coordinator", 7, &pin, &cancel, never);
            assert_eq!(result.unwrap_err(), "SELECTION_CANCELLED");
            let inner = engine.0.lock().unwrap();
            let slot = &inner.slots["coordinator"];
            assert_eq!(slot.run, 0);
            assert!(slot.pid.is_none() && slot.child.is_none());
        }
    }

    #[test]
    fn only_the_same_generation_profile_device_and_context_can_attach() {
        for target in [false, true] {
            let (engine, pin) = queued(target);
            let cancel = AtomicBool::new(false);
            let never = |_: &mut Slot| -> Result<(), String> { panic!("obsolete grant") };
            assert!(engine
                .install_pinned("coordinator", 6, &pin, &cancel, never)
                .unwrap()
                .is_none());
            let mut wrong = pin.clone();
            wrong.key = "other".into();
            let mut mismatches = vec![wrong];
            let mut wrong = pin.clone();
            wrong.ctx = 8192;
            mismatches.push(wrong);
            if !target {
                let mut wrong = pin.clone();
                wrong.cc = 86;
                mismatches.push(wrong);
            }
            for other in mismatches {
                assert_eq!(
                    engine
                        .install_pinned("coordinator", 7, &other, &cancel, never)
                        .unwrap_err(),
                    "SELECTION_CHANGED"
                );
            }
            engine
                .install_pinned("coordinator", 7, &pin, &cancel, |slot| {
                    slot.pid = Some(101);
                    Ok(())
                })
                .unwrap()
                .unwrap();
            let inner = engine.0.lock().unwrap();
            assert_eq!(inner.slots["coordinator"].pid, Some(101));
            assert_eq!(inner.slots["coordinator"].run, 1);
        }
    }
}

// One observer per generation. A local service never auto-restarts. The
// deployment controller must check the latest permissions and plan first.
fn supervise(app: AppHandle, role: String, generation: u64, roster: Option<SyncSender<()>>) {
    tauri::async_runtime::spawn(async move {
        loop {
            let mut rx = match spawn_and_attach(&app, &role, generation) {
                Ok(Some(rx)) => {
                    emit_status(&app);
                    rx
                }
                Ok(None) => return, // superseded by a stop or a newer start
                Err(e) => {
                    push_log(&app, &role, "stderr", format!("spawn failed: {e}"));
                    if should_retry_after_exit(&app, &role, generation, None, None).await {
                        continue;
                    }
                    return;
                }
            };

            let mut exit_code: Option<i32> = None;
            let mut reaped = false;
            // Last non-empty stderr line: the fallback reason when the engine
            // exits with the refusal code without printing either marker (e.g.
            // "could not measure this machine's memory" before a llamacpp-mode
            // start). The marker lines stay authoritative when present.
            let mut last_stderr = String::new();
            while let Some(ev) = rx.recv().await {
                match ev {
                    CommandEvent::Stdout(bytes) => {
                        let line = String::from_utf8_lossy(&bytes);
                        let line = line.trim_end_matches(['\r', '\n']);
                        if let Some(hint) = line.strip_prefix("LOCAL_RECOVERY_REQUIRES ") {
                            if role == "coordinator" {
                                let state = app.state::<Engine>();
                                state.0.lock().unwrap().restrict_recovery(generation, hint);
                            }
                            continue;
                        }
                        push_log(&app, &role, "stdout", line.trim_end().to_string());
                    }
                    CommandEvent::Stderr(bytes) => {
                        let line = String::from_utf8_lossy(&bytes).trim_end().to_string();
                        observe_line(&app, &role, generation, &line);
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
                        reaped = true;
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

            if !reaped {
                // A channel close without a wait receipt cannot authorize a
                // second instance. Retain the handle for explicit shutdown.
                let engine = app.state::<Engine>();
                let mut inner = engine.0.lock().unwrap();
                if let Some(s) = inner
                    .slots
                    .get_mut(&role)
                    .filter(|s| s.generation == generation)
                {
                    s.state = EngineState::Crashed;
                    s.refused_reason = Some("LOCAL_EXIT_UNKNOWN".into());
                }
                drop(inner);
                stop_matching(&app, |_, slot| {
                    slot.owner.is_some_and(|o| o.generation == generation)
                });
                emit_status(&app);
                return;
            }
            if !should_retry_after_exit(&app, &role, generation, exit_code, roster.as_ref()).await {
                return;
            }
        }
    });
}
async fn should_retry_after_exit(
    app: &AppHandle,
    role: &str,
    generation: u64,
    code: Option<i32>,
    roster: Option<&SyncSender<()>>,
) -> bool {
    {
        let engine = app.state::<Engine>();
        let mut inner = engine.0.lock().unwrap();
        if let Some(retired) = inner.reaping.remove(&generation) {
            if retired == "coordinator" && inner.awaiting_receipt == Some(generation) {
                inner.awaiting_receipt = None;
                inner.clean_coord_exit = coord_exit(code).map(|ack| (generation, ack));
            }
            return false;
        }
        let Some(s) = inner
            .slots
            .get_mut(role)
            .filter(|s| s.generation == generation)
        else {
            return false;
        };
        s.child = None;
        s.pid = None;
        if s.args.iter().any(|arg| arg == "--local-package") {
            s.started_at = None;
            s.last_exit_code = code;
            s.state = EngineState::Crashed;
            s.record_review_exit(role, code);
            s.env.clear();
            s.details = StatusExtras::default();
            drop(inner);
            stop_matching(app, |_, slot| {
                slot.owner.is_some_and(|o| o.generation == generation)
            });
            emit_status(app);
            return false;
        }
    }
    retry_auxiliary(app, role, generation, code, roster).await
}
/// Weight deletion must not race a starting, running or restarting model.
pub fn current_state_str(app: &AppHandle) -> &'static str {
    let engine = app.state::<Engine>();
    let inner = engine.0.lock().unwrap();
    if inner.reaping.values().any(|r| r == "coordinator") {
        return "stopping";
    }
    aggregate_status(&inner).state.as_str()
}

/// No webview-supplied PID, URL or port may be used to query a model.
/// Bind both the model volume and the private listener to this process run.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct LocalRun {
    pub pid: u32,
    pub started_at: u64,
    pub port: u16,
    pub resource_path: &'static str,
    pub directory: std::path::PathBuf,
    generation: u64,
    run: u64,
}

pub(crate) fn local_run(app: &AppHandle) -> Option<LocalRun> {
    let engine = app.state::<Engine>();
    let inner = engine.0.lock().ok()?;
    let slot = inner.slots.get("coordinator")?;
    if slot.state != EngineState::Running || slot.child.is_none() {
        return None;
    }
    let arg = |name: &str| slot.args.windows(2).find(|p| p[0] == name).map(|p| &p[1]);
    arg("--local-package")?;
    let (port, resource_path) = resource_endpoint(slot)?;
    Some(LocalRun {
        pid: slot.pid?,
        started_at: slot.started_at?,
        port,
        resource_path,
        directory: std::path::Path::new(arg("--model")?).parent()?.to_owned(),
        generation: slot.generation,
        run: slot.run,
    })
}

fn slot_port(slot: &Slot, arg: &str) -> Option<u16> {
    let url = &slot.args.windows(2).find(|p| p[0] == arg)?[1];
    url.rsplit_once(':')?.1.parse::<u16>().ok()
}

// Keep credentials out of the serializable status, including debug output.
pub(crate) struct ManagedCoord {
    pub local_package: bool,
    pub private: bool,
    pub port: u16,
    pub pid: u32,
    pub token: String,
    pub(crate) instance: String,
    generation: u64,
    run: u64,
    revision: u64,
}

impl ManagedCoord {
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    pub(crate) fn same_run(&self, other: &Self) -> bool {
        self.generation == other.generation
            && self.run == other.run
            && self.pid == other.pid
            && self.port == other.port
            && self.instance == other.instance
    }
}

impl Inner {
    fn restrict_recovery(&mut self, generation: u64, hint: &str) {
        let Some((id, mask)) = hint.split_once(' ') else {
            return;
        };
        if !matches!(mask.as_bytes(), [b'1'..=b'7'])
            || id.len() != 32
            || !self.slots.get("coordinator").is_some_and(|slot| {
                slot.generation == generation
                    && slot.args.iter().any(|a| a == "--local-package")
                    && slot
                        .env
                        .iter()
                        .any(|(k, v)| k == "IDLETOKEN_INSTANCE" && v == id)
            })
        {
            return;
        }
        let used = self.recovery_mask(generation) | (mask.as_bytes()[0] - b'0');
        self.recovery_restriction = Some((generation, used));
    }

    fn recovery_mask(&self, generation: u64) -> u8 {
        self.recovery_restriction
            .filter(|(owner, _)| *owner == generation)
            .map_or(0, |(_, bits)| bits)
    }

    fn managed_coord(&self) -> Option<ManagedCoord> {
        let slot = self.slots.get("coordinator")?;
        if slot.state != EngineState::Running || slot.child.is_none() {
            return None;
        }
        let port = slot_port(slot, "--api-bind")?;
        let pid = slot.pid?;
        let env = |name| {
            slot.env
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, value)| value.clone())
                .unwrap_or_default()
        };
        Some(ManagedCoord {
            local_package: slot.args.iter().any(|a| a == "--local-package"),
            private: private_package(slot),
            port,
            pid,
            token: env("IDLETOKEN_API_TOKEN"),
            instance: env("IDLETOKEN_INSTANCE"),
            generation: slot.generation,
            run: slot.run,
            revision: policy_revision(&self.policy),
        })
    }
}

/// Read only after the exact child has been reaped. A later generation
/// cannot inherit, override or be authorized by this restriction.
pub(crate) fn recovery_mask(app: &AppHandle, generation: u64) -> u8 {
    let engine = app.state::<Engine>();
    let inner = engine.0.lock().unwrap();
    inner.recovery_mask(generation)
}

#[test]
fn only_this_local_instance_may_narrow_its_own_recovery() {
    let engine = Engine::default();
    let mut inner = engine.0.lock().unwrap();
    let id = "f".repeat(32);
    let slot = Slot::starting(
        vec!["--local-package".into(), "fixture".into()],
        vec![("IDLETOKEN_INSTANCE".into(), id.clone())],
        17,
    );
    inner.slots.insert("coordinator".into(), slot);
    for bad in ["", "0", "8", "01", "1 2", " 1", "1\t", "7\n0"] {
        inner.restrict_recovery(17, &format!("{id} {bad}"));
    }
    inner.restrict_recovery(17, &format!("{} 7", "b".repeat(32)));
    inner.restrict_recovery(16, &format!("{id} 7"));
    assert_eq!(inner.recovery_mask(17), 0);
    for (sent, expected) in [(4, 4), (1, 5), (1, 5), (2, 7)] {
        inner.restrict_recovery(17, &format!("{id} {sent}"));
        assert_eq!(inner.recovery_mask(17), expected);
    }
    assert_eq!(inner.recovery_mask(18), 0);
    assert!(inner.clean_coord_exit.is_none());
}
pub(crate) fn managed_coord(app: &AppHandle) -> Option<ManagedCoord> {
    app.state::<Engine>().0.lock().unwrap().managed_coord()
}

pub(crate) fn review_changed(app: &AppHandle, instance: &str) -> bool {
    app.state::<Engine>().0.lock().is_ok_and(|inner| {
        inner
            .slots
            .get("coordinator")
            .is_some_and(|s| s.review_changed(instance))
    })
}

#[test]
fn launch_review_requires_the_same_instance_and_real_exit_status() {
    let id = "a".repeat(32);
    for (code, armed, bound, accepted) in [
        (None, false, true, false),
        (Some(1), false, true, false),
        (Some(3), false, true, false),
        (Some(78), true, true, false),
        (Some(78), false, false, false),
        (Some(78), false, true, true),
    ] {
        let mut env = vec![("IDLETOKEN_INSTANCE".into(), id.clone())];
        if bound {
            env.push(("IDLETOKEN_LOCAL_REVIEW".into(), "binding".into()));
        }
        let mut slot = Slot::starting(vec!["--local-package".into()], env, 19);
        slot.refused_reason = Some("[REVIEW_CHANGED]".into());
        slot.shutdown_armed = armed;
        slot.last_exit_code = code;
        slot.state = EngineState::Crashed;
        slot.record_review_exit("coordinator", code);
        slot.env.clear();
        assert_eq!(slot.review_changed(&id), accepted);
        assert!(!slot.review_changed(&"b".repeat(32)));
        slot.generation += 1;
        assert!(!slot.review_changed(&id));
    }
}

/// A process existing is insufficient authorization to send a credential.
pub(crate) fn ready_coord(app: &AppHandle) -> Option<ManagedCoord> {
    managed_coord(app).filter(|s| crate::local_package::deployment::ready_process(s.pid))
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum CoordExit {
    Idle,
    Application(u8),
}

// Only the desktop's verified coordinator returns these codes in response
// to a stop frame. In particular, adapter exit codes and log lines cannot
// supply a receipt. 81 indicates a successful text-only application call.
fn coord_exit(code: Option<i32>) -> Option<CoordExit> {
    match code? {
        80 => Some(CoordExit::Idle),
        n @ 81..=88 => Some(CoordExit::Application((n - 81) as u8)),
        _ => None,
    }
}

#[test]
fn only_stop_receipt_codes_can_describe_use_of_a_local_application() {
    for n in [
        None,
        Some(0),
        Some(1),
        Some(3),
        Some(78),
        Some(79),
        Some(89),
        Some(-1),
    ] {
        assert_eq!(coord_exit(n), None);
    }
    assert_eq!(coord_exit(Some(80)), Some(CoordExit::Idle));
    for mask in 0u8..=7 {
        assert_eq!(
            coord_exit(Some(81 + i32::from(mask))),
            Some(CoordExit::Application(mask))
        );
    }
}

pub(crate) fn take_coord_exit(app: &AppHandle, generation: u64) -> Option<CoordExit> {
    let state = app.state::<Engine>();
    let mut inner = state.0.lock().ok()?;
    if !inner.reaping.is_empty() || inner.clean_coord_exit?.0 != generation {
        return None;
    }
    inner.clean_coord_exit.take().map(|(_, exit)| exit)
}

/// A verified service can unwind its own queue and adapter. An unverified
/// trial must not open a listener after a cancel while loading. The control
/// pipe and the fallback kill belong to one child, never to a numeric PID.
pub(crate) fn arm_graceful_shutdown(app: &AppHandle, run: &ManagedCoord) -> bool {
    let state = app.state::<Engine>();
    let Ok(mut inner) = state.0.lock() else {
        return false;
    };
    if !inner
        .managed_coord()
        .is_some_and(|now| now.local_package && run.same_run(&now))
    {
        return false;
    }
    inner.slots.get_mut("coordinator").unwrap().shutdown_armed = true;
    true
}

pub fn start_engine(
    app: &AppHandle,
    role: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
    roster: Option<SyncSender<()>>,
) -> Result<(), String> {
    start_for(app, role, args, env, roster, None)
}

fn start_for(
    app: &AppHandle,
    role: String,
    mut args: Vec<String>,
    mut env: Vec<(String, String)>,
    roster: Option<SyncSender<()>>,
    expected_owner: Option<ProcessIdentity>,
) -> Result<(), String> {
    let generation;
    {
        let engine = app.state::<Engine>();
        let mut inner = engine.0.lock().unwrap();
        if inner.reaping.values().any(|name| name == &role) {
            return Err("LOCAL_EXIT_PENDING".into());
        }
        let owner = authorize(&inner, &role, &mut args, &mut env)?;
        // A dependent may only start for the exact run captured before
        // entering the supervisor. Never inherit the replacement's identity.
        ProcessIdentity::check_owner(owner, expected_owner)?;
        if let Some(s) = inner.slots.get(&role) {
            if s.child.is_some()
                || matches!(
                    s.state,
                    EngineState::Starting | EngineState::Running | EngineState::Restarting
                )
            {
                return Err(format!("{role} already running"));
            }
        }
        inner.gen_counter += 1;
        generation = inner.gen_counter;
        let mut slot = Slot::starting(args, env, generation);
        slot.owner = owner;
        restrict(&inner.policy, &role, &mut slot)?;
        inner.slots.insert(role.clone(), slot);
        drop(inner);
        emit_status(app);
    }
    push_log(app, &role, "stdout", format!("starting {role} sidecar"));
    supervise(app.clone(), role, generation, roster);
    Ok(())
}

/// Stop every slot whose role matches `want` (invalidate its loop with a fresh
/// generation, mark stopped, kill the child).
fn stop_matching(app: &AppHandle, want: impl Fn(&str, &Slot) -> bool) {
    let mut children = Vec::new();
    {
        let engine = app.state::<Engine>();
        let mut inner = engine.0.lock().unwrap();
        // Invalidate each live loop with a fresh generation, then mark stopped.
        let roles: Vec<String> = inner
            .slots
            .iter()
            .filter(|(r, s)| want(r, s))
            .map(|(r, _)| r.clone())
            .collect();
        for role in roles {
            inner.gen_counter += 1;
            let g = inner.gen_counter;
            if let Some(s) = inner.slots.get_mut(&role) {
                let retired = s.generation;
                s.generation = g;
                if let Some(c) = s.child.take() {
                    children.push((retired, role.clone(), c, s.shutdown_armed));
                }
                s.shutdown_armed = false;
                s.env.clear();
                s.args.clear();
                s.state = EngineState::Stopped;
                s.pid = None;
                s.started_at = None;
                s.restarts = 0;
            }
        }
        for (generation, role, _, armed) in &children {
            if role == "coordinator" {
                inner.clean_coord_exit = None;
                inner.awaiting_receipt = armed.then_some(*generation);
            }
            inner.reaping.insert(*generation, role.clone());
        }
        drop(inner);
        emit_status(app);
    }
    // Close dependent work first. Never block the supervisor mutex on I/O.
    children.sort_by_key(|(_, role, _, _)| role == "coordinator");
    for (_, role, mut c, armed) in children {
        let delay = if role == "coordinator" && !armed {
            None
        } else {
            before_stop(&role, &mut c)
        };
        if let Some(delay) = delay {
            // SharedChild serializes kill and wait. Calling kill(pid, ...)
            // directly could signal an unrelated process after wait returned.
            tauri::async_runtime::spawn(async move {
                tokio::time::sleep(delay).await;
                let _ = c.kill();
            });
        } else {
            let _ = c.kill();
        }
    }
}

/// Wait for the matching OS wait receipt, including a concurrent revocation.
/// On timeout, prohibit fallback rather than competing for the same device.
pub(crate) async fn stop_and_wait(app: &AppHandle) -> Result<(), String> {
    stop_engine(app)?;
    let deadline = std::time::Instant::now() + Duration::from_secs(12);
    loop {
        {
            let engine = app.state::<Engine>();
            let inner = engine.0.lock().map_err(|_| "LOCAL_EXIT_UNKNOWN")?;
            if inner
                .slots
                .get("coordinator")
                .is_some_and(|s| s.child.is_some())
            {
                return Err("LOCAL_SERVICE_CHANGED".into());
            }
            if inner.reaping.is_empty() {
                return Ok(());
            }
        }
        if std::time::Instant::now() >= deadline {
            return Err("LOCAL_EXIT_TIMEOUT".into());
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

/// The active package keeps its signed snapshot while the coordinator runs.
pub(crate) fn local_key(app: &AppHandle) -> Option<String> {
    let state = app.state::<Engine>();
    let inner = state.0.lock().ok()?;
    let s = inner.slots.get("coordinator")?;
    if s.child.is_none()
        && !matches!(
            s.state,
            EngineState::Starting | EngineState::Running | EngineState::Restarting
        )
    {
        return None;
    }
    s.args
        .windows(2)
        .find(|x| x[0] == "--local-package")
        .map(|x| x[1].clone())
}

pub fn stop_all(app: &AppHandle) -> Result<(), String> {
    stop_matching(app, |_, _| true);
    push_log(app, "engine", "stdout", "all sidecars stopped".into());
    Ok(())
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

pub(crate) fn native_path_arg(path: &std::path::Path, purpose: &str) -> Result<String, String> {
    path.to_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("{purpose} is not valid Unicode: {}", path.display()))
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
    fn planner_memory_refusals_keep_the_code_and_details() {
        let reason = "[RESOURCE_INSUFFICIENT] this model needs 16.38 GiB at ctx 1048576";
        for prefix in [
            "idletoken-coord: ",
            "coord: scheduler: ",
            "idletoken-coord: refuse: ",
        ] {
            let line = format!("{prefix}{reason}");
            assert_eq!(refusal_reason(&line).as_deref(), Some(reason), "{prefix}");
        }
    }

    #[test]
    fn ordinary_stderr_is_not_a_refusal() {
        for line in [
            "idletoken-coord: warning: [RESOURCE_INSUFFICIENT] diagnostic",
            "coord: scheduler: [RESOURCE_INSUFFICIENTLY_SPECIFIED] detail",
            "coord: scheduler: [RESOURCE_INSUFFICIENT]suffix",
            "log: idletoken-coord: [RESOURCE_INSUFFICIENT] detail",
            "idletoken-coord: [UNKNOWN] detail",
        ] {
            assert_eq!(refusal_reason(line), None, "{line}");
        }
        assert_eq!(refusal_reason("coord: scheduler: SINGLE: fits"), None);
        assert_eq!(
            refusal_reason("coord: refused 1.2.3.4 (worker): version"),
            None
        );
        assert_eq!(refusal_reason("idletoken-coord: JOIN_REFUSED: "), None); // empty reason
    }
}
