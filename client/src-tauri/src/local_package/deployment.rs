//! Native deployment transaction shared by the desktop shells. A preview can
//! supersede another preview, but never an explicit launch. Every asynchronous
//! completion is tied to both the job and the individual candidate attempt.
use super::selection::{self, Choice};
use super::{components, distribution, ComponentSelection, LATEST_PLAN};
use crate::{engine, weights};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Component, Path};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use tauri::AppHandle;

mod audit;
mod execution;
mod health;
pub(crate) use health::renderer_stats;
mod planning;
#[cfg(test)]
mod tests;

type Result<T> = std::result::Result<T, String>;
pub(super) struct Launch {
    pub(super) directory: Arc<weights::DirectoryLock>,
    pub(super) trial: bool,
    pub(super) measured: bool,
    pub(super) instance: String,
    pub(super) fingerprint: String,
    pub(super) row: Value,
    pub(super) started: Arc<AtomicBool>,
}

const CANCELLED: &str = "SELECTION_CANCELLED";
const CHANGED: &str = "SELECTION_CHANGED";
const CONFIG: &str = "CONFIG_UNSUPPORTED";

// Read while the supervisor holds its own slot lock. Never acquire the
// controller lock from there: deployment commits in the opposite order.
static READY_PID: AtomicU32 = AtomicU32::new(0);

pub(crate) fn ready_process(pid: u32) -> bool {
    pid != 0 && READY_PID.load(Ordering::Acquire) == pid
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(super) enum ResourcePreset {
    // Callers before presets were sent separately already provided MiB.
    #[default]
    Custom,
    Max,
    Conservative,
    Balanced,
}

/// No program, URL, selected file, package key, digest, receipt or flags can
/// be supplied by a client. Keep credentials out of Debug and serialization.
#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Intent {
    pub(super) model_id: Option<String>,
    pub(super) quant: Option<String>,
    pub(super) ctx_tokens: u32,
    pub(super) api_port: u16,
    pub(super) api_token: String,
    pub(super) model_dir: String,
    #[serde(default)]
    pub(super) resource_preset: ResourcePreset,
    pub(super) max_vram_mb: u64,
    pub(super) max_ram_mb: u64,
    pub(super) max_decode: u32,
    pub(super) required_features: Vec<String>,
    pub(super) origins: HashMap<String, String>,
}

const FIELDS: &[&str] = &[
    "modelId",
    "quant",
    "ctxTokens",
    "apiPort",
    "apiToken",
    "modelDir",
    "maxVramMb",
    "maxRamMb",
    "maxDecode",
    "requiredFeatures",
];

impl Intent {
    fn checked(mut self) -> Result<Self> {
        super::validate_limits(self.ctx_tokens, self.max_vram_mb, self.max_ram_mb)
            .map_err(|_| CONFIG)?;
        if self.model_dir.is_empty() {
            self.model_dir = weights::weights_default_dir();
        }
        let dir = Path::new(&self.model_dir);
        if self.origins.len() != FIELDS.len()
            || !FIELDS.iter().all(|k| {
                matches!(
                    self.origins.get(*k).map(String::as_str),
                    Some("auto" | "explicit" | "legacy-preserved")
                )
            })
            || self.api_port == 0
            || (self.resource_preset != ResourcePreset::Custom
                && (self.max_vram_mb != 0 || self.max_ram_mb != 0))
            || self.max_decode > i32::MAX as u32
            || self.api_token.len() > 4096
            || self.api_token.chars().any(char::is_control)
            || self.model_dir.contains('\0')
            || !dir.is_absolute()
            || dir.components().any(|c| c == Component::ParentDir)
            || self.required_features.len() > 64
            || !self.required_features.iter().all(|f| super::identifier(f))
            || self
                .model_id
                .as_deref()
                .is_some_and(|s| !super::identifier(s))
            || self
                .quant
                .as_deref()
                .is_some_and(|s| s.is_empty() || s.len() > 128 || s.chars().any(char::is_control))
            || (!self.automatic("modelId") && self.model_id.is_none())
            || (!self.automatic("quant") && self.quant.is_none())
        {
            return Err(CONFIG.into());
        }
        self.required_features.sort();
        self.required_features.dedup();
        Ok(self)
    }

    fn automatic(&self, name: &str) -> bool {
        self.origins.get(name).is_some_and(|s| s == "auto")
    }

    fn automatic_choice(&self) -> bool {
        self.automatic("modelId") && self.automatic("quant")
    }

    fn apply_memory_pool(&mut self, snapshot: &Value) -> bool {
        if snapshot["unified_memory"] != true {
            return false;
        }
        let (gpu, ram) = (self.max_vram_mb, self.max_ram_mb);
        let limit = if gpu == 0 || ram == 0 {
            gpu.max(ram)
        } else {
            gpu.min(ram)
        };
        // A CPU-only adapter on a unified host must obey the same single
        // slider as a GPU adapter. This is one ceiling, never two pools.
        self.max_vram_mb = limit;
        self.max_ram_mb = limit;
        gpu != limit || ram != limit
    }

    // The renderer may be displaying a previous (even unified) device.
    // Always start from raw user input and the host's current uncapped totals.
    fn resolve_limits(&mut self, snapshot: &Value) -> Result<bool> {
        let quarters = match self.resource_preset {
            ResourcePreset::Custom | ResourcePreset::Max => {
                return Ok(self.apply_memory_pool(snapshot));
            }
            ResourcePreset::Balanced => 3,
            ResourcePreset::Conservative => 2,
        };
        let cap = |bytes: u64| {
            bytes
                .checked_mul(quarters)
                .map(|scaled| scaled / (4 * 1024 * 1024))
                .filter(|n| *n > 0 && *n <= i32::MAX as u64)
                .ok_or("RESOURCE_LIMIT")
        };
        let gpu = snapshot["vram_total"].as_u64().ok_or("DEVICE_CHANGED")?;
        let ram = snapshot["ram_total"].as_u64().ok_or("DEVICE_CHANGED")?;
        let unified = snapshot["unified_memory"]
            .as_bool()
            .ok_or("DEVICE_CHANGED")?;
        self.max_ram_mb = cap(ram)?;
        self.max_vram_mb = if !unified
            && gpu == 0
            && snapshot["inventory"]["devices"]
                .as_array()
                .is_some_and(|devices| {
                    !devices.is_empty() && devices.iter().all(|d| d["kind"] == "cpu")
                }) {
            0
        } else {
            cap(gpu)?
        };
        self.apply_memory_pool(snapshot);
        Ok(true)
    }

    fn preserve_service(&mut self, history: &distribution::History) -> Result<()> {
        // An empty restored field can also mean that credentials were lost.
        // Only an explicit action in this application session may turn off auth.
        if history.last_auth_required == Some(true)
            && self.api_token.is_empty()
            && self.origins.get("apiToken").map(String::as_str) != Some("explicit")
        {
            return Err("API_TOKEN_REQUIRED".into());
        }
        if self.automatic("apiPort") {
            self.api_port = history.last_port.unwrap_or(self.api_port);
        }
        if history.integrated {
            if self.automatic("apiPort") {
                self.origins
                    .insert("apiPort".into(), "legacy-preserved".into());
            }
            if self.model_id.is_none() {
                self.model_id = history.last_model.clone();
            }
            if self.model_id == history.last_model && history.last_port == Some(self.api_port) {
                // Tools/vision first used through /apps are additional to
                // the user's checkboxes. Preserve them across restarts, but
                // respect an explicit removal of a previously checked box.
                let prior = history.last_requested_features.as_deref().unwrap_or(&[]);
                let automatic = self.automatic("requiredFeatures");
                self.required_features.extend(
                    history
                        .last_features
                        .iter()
                        .filter(|f| automatic || !prior.contains(f))
                        .cloned(),
                );
                self.required_features.sort();
                self.required_features.dedup();
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ServicePin {
    pub(crate) package_key: String,
    pub(crate) model_id: String,
    pub(crate) quant: String,
    pub(crate) ctx_tokens: u32,
    pub(crate) api_port: u16,
    pub(crate) auth_required: bool,
}
impl ServicePin {
    fn new(choice: &Choice, intent: &Intent) -> Self {
        Self {
            package_key: choice.key.clone(),
            model_id: choice.model_id.clone(),
            quant: choice.quant.clone(),
            ctx_tokens: intent.ctx_tokens,
            api_port: intent.api_port,
            auth_required: !intent.api_token.is_empty(),
        }
    }
    fn selection(&self, cc: u32) -> ComponentSelection {
        ComponentSelection {
            package_key: self.package_key.clone(),
            model_id: self.model_id.clone(),
            quant: self.quant.clone(),
            ctx: self.ctx_tokens,
            cc,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
enum Phase {
    #[default]
    Idle,
    Selecting,
    Preparing,
    Checking,
    Downloading,
    Verifying,
    Starting,
    Validating,
    Ready,
    Cancelling,
    Cancelled,
    Stopping,
    Failed,
}

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Report {
    job_id: u64,
    attempt_id: u64,
    revision: u64,
    phase: Phase,
    #[serde(skip_serializing_if = "Option::is_none")]
    pid: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pin: Option<ServicePin>,
    #[serde(skip_serializing_if = "Option::is_none")]
    plan: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    done_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metadata_gap_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<&'static str>,
}

#[derive(Clone)]
struct Job {
    id: u64,
    cancel: Arc<AtomicBool>,
}
impl Job {
    fn check(&self) -> Result<()> {
        if self.cancel.load(Ordering::Acquire) {
            Err(CANCELLED.into())
        } else {
            Ok(())
        }
    }

    fn next_revision(&self) -> Result<u64> {
        let state = controller();
        state.check(self, state.report.attempt_id)?;
        Ok(LATEST_PLAN.fetch_add(1, Ordering::AcqRel) + 1)
    }

    fn update(&self, attempt: u64, change: impl FnOnce(&mut Report)) -> Result<()> {
        controller().update(self, attempt, change)
    }

    fn phase(&self, attempt: u64, phase: Phase) -> Result<()> {
        self.update(attempt, |r| r.phase = phase)
    }
}

#[derive(Default)]
struct Controller {
    report: Report,
    job: Option<Job>,
    preview: Option<Arc<AtomicBool>>,
    closing: bool,
    installed: Option<Arc<Mutex<distribution::Installation>>>,
    // Other desktop identities can point to the same physical weights.
    // Keep this lease until the supervisor has reaped every local child.
    directory: Option<Arc<weights::DirectoryLock>>,
    // Native process generations are never input from the renderer.
    ready_generation: Option<u64>,
    ready_features: Vec<String>,
    requested_stop: Option<u64>,
}

fn controller() -> MutexGuard<'static, Controller> {
    static STATE: OnceLock<Mutex<Controller>> = OnceLock::new();
    STATE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

impl Controller {
    fn invalidate_previews(&mut self) -> u64 {
        if let Some(previous) = self.preview.take() {
            previous.store(true, Ordering::Release);
        }
        LATEST_PLAN.fetch_add(1, Ordering::AcqRel) + 1
    }

    fn preview(&mut self) -> Result<(Arc<AtomicBool>, u64)> {
        if self.job.is_some() || self.closing {
            return Err("DEPLOYMENT_BUSY".into());
        }
        let revision = self.invalidate_previews();
        let cancel = Arc::new(AtomicBool::new(false));
        self.preview = Some(cancel.clone());
        Ok((cancel, revision))
    }

    fn start(&mut self) -> Result<Option<Job>> {
        if self.closing {
            return Err(CANCELLED.into());
        }
        // Repeated clicks reattach to the existing job. An in-flight stop
        // cannot be turned into a delayed restart by a second click.
        if self.job.is_some() {
            return Ok(None);
        }
        self.invalidate_previews();
        let job = Job {
            id: self.report.job_id + 1,
            cancel: Arc::new(AtomicBool::new(false)),
        };
        self.report = Report {
            job_id: job.id,
            phase: Phase::Selecting,
            revision: 1,
            ..Report::default()
        };
        self.job = Some(job.clone());
        Ok(Some(job))
    }

    fn check(&self, job: &Job, attempt: u64) -> Result<()> {
        job.check()?;
        if self.closing
            || self.job.as_ref().map(|j| j.id) != Some(job.id)
            || self.report.attempt_id != attempt
        {
            return Err(CHANGED.into());
        }
        Ok(())
    }

    fn update(&mut self, job: &Job, attempt: u64, change: impl FnOnce(&mut Report)) -> Result<()> {
        self.check(job, attempt)?;
        change(&mut self.report);
        self.report.revision += 1;
        Ok(())
    }

    fn cancel(&mut self, id: u64, stop: bool) -> Report {
        if let Some(job) = self.job.as_ref().filter(|j| j.id == id) {
            READY_PID.store(0, Ordering::Release);
            if !distribution::cancel_job(&job.cancel) {
                if stop && !self.closing && self.report.phase == Phase::Ready {
                    self.requested_stop = self.ready_generation;
                }
                LATEST_PLAN.fetch_add(1, Ordering::AcqRel);
                self.report.pid = None;
                self.report.phase = if stop || self.report.phase == Phase::Ready {
                    Phase::Stopping
                } else {
                    Phase::Cancelling
                };
                self.report.revision += 1;
            }
        }
        self.report.clone()
    }

    fn awaiting_reap(&mut self, id: u64) {
        if self.job.as_ref().map(|j| j.id) == Some(id)
            && self.report.error != Some("PROCESS_STOP_FAILED")
        {
            self.report.pid = None;
            self.report.phase = Phase::Stopping;
            self.requested_stop = None;
            self.report.error = Some("PROCESS_STOP_FAILED");
            self.report.revision += 1;
        }
    }

    fn finish(&mut self, id: u64, error: Option<&str>) {
        if self.job.as_ref().map(|j| j.id) != Some(id) {
            return;
        }
        let (phase, reason) = match self.report.phase {
            _ if error == Some("PROCESS_STOP_FAILED") => {
                (Phase::Failed, Some("PROCESS_STOP_FAILED"))
            }
            Phase::Stopping => (Phase::Idle, None),
            Phase::Cancelling => (Phase::Cancelled, None),
            _ => (
                Phase::Failed,
                Some(safe_error(error.unwrap_or("LOCAL_NOT_READY"))),
            ),
        };
        self.job = None;
        self.installed = None;
        self.directory = None;
        self.requested_stop = None;
        self.ready_generation = None;
        self.ready_features.clear();
        self.report = Report {
            job_id: id,
            attempt_id: self.report.attempt_id,
            phase,
            error: reason,
            metadata_gap_bytes: self
                .report
                .metadata_gap_bytes
                .filter(|_| reason == Some("DISK_SPACE")),
            revision: self.report.revision + 1,
            ..Report::default()
        };
    }
}

// Map internal failures to fixed codes. Never return a raw URL, path,
// command line, API token, subprocess log or untrusted adapter error.
fn safe_error(reason: &str) -> &'static str {
    const KNOWN: &[&str] = &[
        CONFIG,
        CHANGED,
        "DEPLOYMENT_BUSY",
        "DEVICE_CHANGED",
        "PORT_IN_USE",
        "API_TOKEN_REQUIRED",
        "NO_COMPATIBLE_PACKAGE",
        "UNSUPPORTED_DEVICE",
        "AMBIGUOUS_DEVICE",
        "DRIVER_UPDATE_REQUIRED",
        "COMPONENT_UNAVAILABLE",
        "COMPONENT_DOWNLOAD_FAILED",
        "COMPONENT_CACHE_ERROR",
        "COMPONENT_CACHE_UNSAFE",
        "COMPONENT_HASH_MISMATCH",
        "COMPONENT_REVIEW",
        "COMPONENT_CHANGED",
        "LOCAL_RUNTIME_MISSING",
        "DISK_SPACE",
        "DISK_UNAVAILABLE",
        "WEIGHTS_FAILED",
        "WEIGHTS_FILE_CONFLICT",
        "FILES_CHANGED",
        "WEIGHTS_INVALID",
        "DISTRIBUTION_INVALID",
        "DISTRIBUTION_EXPIRED",
        "DISTRIBUTION_REVOKED",
        "TRIAL_FAILED",
        "LOCAL_NOT_READY",
        "PROCESS_STOP_FAILED",
        "RESOURCE_LIMIT",
        "RESOURCE_INSUFFICIENT",
        "RESOURCE_SNAPSHOT_CONFLICT",
        "CONTEXT_MISMATCH",
        "CAPABILITY_MISMATCH",
        "INSTALLATION_BUSY",
        "INSTALLATION_INVALID",
        "INCOMPLETE_PLAN",
        "NETWORK_UNAVAILABLE",
        "PREVIOUS_FAILURE",
        "RUNTIME_MISMATCH",
        "PLAN_UNAVAILABLE",
    ];
    KNOWN
        .iter()
        .copied()
        .find(|code| *code == reason)
        .unwrap_or("LOCAL_NOT_READY")
}

pub(crate) fn ready_pin(job_id: u64) -> Option<ServicePin> {
    let state = controller();
    let job = state.job.as_ref()?;
    (state.report.phase == Phase::Ready && job_id == job.id && job.check().is_ok())
        .then(|| state.report.pin.clone())
        .flatten()
}

/// Address and model alone may identify several consecutive processes, even
/// within one job after recovery. Match the exact observation made by the UI.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ServiceInstance {
    pub(crate) job_id: u64,
    pub(crate) attempt_id: u64,
    pub(crate) pid: u32,
}

impl ServiceInstance {
    fn matches(&self, state: &Controller) -> bool {
        let report = &state.report;
        self.pid != 0
            && self.attempt_id != 0
            && report.phase == Phase::Ready
            && report.job_id == self.job_id
            && report.attempt_id == self.attempt_id
            && report.pid == Some(self.pid)
            && state
                .job
                .as_ref()
                .is_some_and(|job| job.id == self.job_id && job.check().is_ok())
    }

    pub(crate) fn current(&self) -> bool {
        self.matches(&controller()) && ready_process(self.pid)
    }
}

pub(crate) fn shutdown() {
    let mut state = controller();
    state.closing = true;
    let id = state.report.job_id;
    state.cancel(id, true);
    state.invalidate_previews();
}

fn preview_error(error: &str, gap: Option<u64>) -> Value {
    let code = execution::classify(error);
    match (code, gap) {
        ("DISK_SPACE", Some(n)) if (1..(1 << 53)).contains(&n) => {
            serde_json::json!({"code": code, "metadataGapBytes": n})
        }
        _ => code.into(),
    }
}

#[tauri::command]
pub async fn local_deployment_preview(
    app: AppHandle,
    intent: Intent,
) -> std::result::Result<Value, Value> {
    let intent = intent.checked()?;
    let (cancel, revision) = controller().preview()?;
    let mut reasons = audit::Reasons::default();
    planning::preview(app, intent, cancel, revision, &mut reasons)
        .await
        .map_err(|e| preview_error(&e, reasons.metadata_gap_bytes))
}

#[tauri::command]
pub fn local_deployment_start(app: AppHandle, intent: Intent) -> Result<Report> {
    let intent = intent.checked()?;
    let (job, report) = {
        let mut state = controller();
        (state.start()?, state.report.clone())
    };
    if let Some(job) = job {
        tauri::async_runtime::spawn(execution::supervise(app, intent, job));
    }
    Ok(report)
}

#[tauri::command]
pub fn local_deployment_status() -> Report {
    controller().report.clone()
}

#[tauri::command]
pub fn local_deployment_cancel(job_id: u64) -> Report {
    controller().cancel(job_id, false)
}

#[tauri::command]
pub fn local_deployment_stop(job_id: u64) -> Report {
    controller().cancel(job_id, true)
}

#[tauri::command]
pub fn local_deployment_integrated(service: ServiceInstance) -> Result<()> {
    let state = controller();
    if !service.matches(&state) || !ready_process(service.pid) {
        return Err(CHANGED.into());
    }
    let mut install = state
        .installed
        .as_ref()
        .ok_or(CHANGED)?
        .lock()
        .map_err(|_| CHANGED)?;
    install.integrated()
}
