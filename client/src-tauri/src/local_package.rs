//! One verified catalog for local single-device inference. Only the host
//! resolves a user's intent to executable files, adapters and launch flags.
mod backend;
pub(crate) mod deployment;
mod planner;
pub(crate) mod selection;
use crate::{distribution, runtime_components as components};
use backend::Extension;
use serde::Deserialize;
use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;
use std::{collections::BTreeSet, sync::Arc};
use std::{collections::HashMap, path::Path, sync::OnceLock};
use tauri::{AppHandle, Manager};

#[derive(Deserialize)]
pub(crate) struct Catalog {
    #[serde(skip)]
    extensions: HashMap<String, Extension>,
    cuda12: Cuda12,
    #[serde(rename = "basaltBuilds")]
    basalt_builds: Vec<BasaltBuild>,
    models: HashMap<String, Model>,
    // A second immutable revision of the same repo and paths. No catalog
    // value can select a host, supply credentials, or change the asset bytes.
    #[serde(default, rename = "modelScopeRevisions")]
    modelscope_revisions: HashMap<String, String>,
    pub(crate) assets: HashMap<String, Asset>,
    profiles: Vec<Profile>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Cuda12 {
    cc: Vec<u32>,
    targets: Vec<String>,
    root: String,
    sm60_families: Vec<String>,
}

#[derive(Deserialize)]
struct BasaltBuild {
    component: String,
    cc: Vec<u32>,
    targets: Vec<String>,
    root: String,
    device: String,
}

pub(crate) fn runtime_target() -> String {
    let arch = match std::env::consts::ARCH {
        "x86_64" => "x64",
        "aarch64" => "arm64",
        other => other,
    };
    format!("{}-{arch}", std::env::consts::OS)
}

#[derive(Deserialize)]
struct Model {
    id: String,
    #[serde(default)]
    n_layers: u16,
    #[serde(default)]
    n_embd: u32,
    #[serde(default)]
    n_vocab: u32,
    #[serde(default)]
    hc_streams: u8,
    #[serde(default)]
    n_expert: u16,
    #[serde(default)]
    n_expert_used: u16,
}
#[derive(Deserialize, Clone)]
pub(crate) struct Asset {
    pub(crate) file: String,
    pub(crate) remote: Option<String>,
    pub(crate) repo: String,
    pub(crate) revision: String,
    pub(crate) sha256: String,
    pub(crate) bytes: u64,
}

#[derive(Deserialize, Clone)]
struct Profile {
    component: Option<String>,
    parameters: Option<Value>,
    #[serde(rename = "adapterFamily")]
    adapter_family: Option<String>,
    key: String,
    family: String,
    engine: String,
    quant: String,
    devices: Vec<String>,
    files: Vec<String>,
    contexts: Vec<u32>,
    #[serde(default)]
    features: Vec<String>,
    #[serde(default, rename = "defaultGiB")]
    default_gib: Option<u64>,
    #[serde(default)]
    prepare: u64,
}

fn bundled() -> Arc<Catalog> {
    static DATA: OnceLock<Arc<Catalog>> = OnceLock::new();
    DATA.get_or_init(|| {
        Arc::new(
            serde_json::from_str(include_str!("../../local-engine/catalog.json"))
                .expect("invalid bundled desktop model catalog"),
        )
    })
    .clone()
}

pub(crate) fn catalog() -> Arc<Catalog> {
    distribution::active()
        .map(|s| s.catalog.clone())
        .unwrap_or_else(bundled)
}

pub(crate) fn identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 90
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b))
        && !matches!(s, "prototype" | "constructor")
}
fn safe_path(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 240
        && s.split('/').all(|x| {
            !x.is_empty()
                && !x.starts_with('.')
                && !x.ends_with('.')
                && !crate::weights::reserved_component(x)
                && x.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b))
        })
}
fn valid_parameters(v: &Value, extension: bool) -> bool {
    v.as_object().is_some_and(|obj| {
        !obj.is_empty()
            && obj.iter().all(|(k, v)| match k.as_str() {
                "kv" if extension => {
                    matches!(v.as_str(), Some("int8" | "fp8" | "f16" | "q8_0" | "q4_0"))
                }
                "temperature" => v.as_f64().is_some_and(|x| (0.0..=2.0).contains(&x)),
                "topP" => v.as_f64().is_some_and(|x| x > 0.0 && x <= 1.0),
                "batch" if extension => matches!(v.as_u64(), Some(1..=65536)),
                "draft" if extension => matches!(v.as_u64(), Some(0..=32)),
                _ => false,
            })
    })
}

pub(crate) fn validated(
    value: &mut Value,
    revoked: &BTreeSet<String>,
    index: &components::Index,
    extensions: &Value,
    target: &str,
) -> Result<Catalog, String> {
    let bad = "DISTRIBUTION_INVALID";
    let mut c: Catalog = serde_json::from_value(value.clone()).map_err(|_| bad)?;
    c.extensions = serde_json::from_value(extensions.clone()).map_err(|_| bad)?;
    let mut ids = BTreeSet::new();
    let mut paths = BTreeSet::new();
    let mut keys = BTreeSet::new();
    let hex = |s: &str, n| {
        s.len() == n
            && s.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    };
    if !(1..=256).contains(&c.models.len())
        || !(1..=4096).contains(&c.assets.len())
        || c.modelscope_revisions.len() > 4096
        || c.modelscope_revisions.iter().any(|(key, revision)| {
            !hex(revision, 40)
                || !key.split_once('@').is_some_and(|(repo, original)| {
                    safe_path(repo) && repo.split('/').count() == 2 && hex(original, 40)
                })
        })
        || !(1..=2048).contains(&c.profiles.len())
        || c.cuda12.root != "cuda12"
        || c.cuda12.cc.iter().any(|n| !matches!(n, 60 | 61 | 70))
        || c.basalt_builds.iter().any(|b| {
            b.cc.is_empty()
                || !matches!(
                    b.component.as_str(),
                    "basalt" | "basalt_ampere" | "basalt_ada" | "lapilli"
                )
                || b.root
                    != if b.component == "basalt" {
                        ".".to_string()
                    } else {
                        format!("sm{}", b.cc[0])
                    }
        })
    {
        return Err(bad.into());
    }
    for (name, x) in &c.extensions {
        if !x.valid(name, &extensions[name], target)
            || !index.supports(name, &x.program_sha256, x.shared.as_deref())
        {
            return Err(bad.into());
        }
    }
    for (family, m) in &c.models {
        let detail = &value["models"][family];
        let opaque = [
            "n_layers",
            "n_embd",
            "n_vocab",
            "hc_streams",
            "n_expert",
            "n_expert_used",
        ]
        .iter()
        .all(|k| detail.get(*k).is_none())
            && c.profiles
                .iter()
                .filter(|p| p.family == *family)
                .all(|p| p.component.is_some());
        if !identifier(family)
            || !identifier(&m.id)
            || m.id.len() >= 64
            || m.n_vocab > 999_999_999
            || m.n_embd > 999_999_999
            || m.id != m.id.to_ascii_lowercase()
            || !ids.insert(&m.id)
            || (!opaque
                && (m.n_layers == 0 || m.n_vocab == 0 || m.n_embd == 0 || m.hc_streams == 0))
            || m.n_expert_used > m.n_expert
            || !["label", "params_summary", "family", "license"]
                .iter()
                .all(|k| {
                    detail[*k].as_str().is_some_and(|s| {
                        !s.is_empty() && s.len() <= 512 && !s.chars().any(char::is_control)
                    })
                })
        {
            return Err(bad.into());
        }
    }
    for (name, a) in &c.assets {
        if !identifier(name)
            || !safe_path(&a.file)
            || a.remote.as_ref().is_some_and(|x| !safe_path(x))
            || !matches!(
                a.file.rsplit('.').next(),
                Some("gguf" | "basalt" | "strata" | "safetensors" | "json" | "jinja")
            )
            || !safe_path(&a.repo)
            || a.repo.split('/').count() != 2
            || !hex(&a.revision, 40)
            || !hex(&a.sha256, 64)
            || revoked.contains(&a.sha256)
            || !(1..=(1u64 << 43)).contains(&a.bytes)
            || !paths.insert(a.file.to_ascii_lowercase())
        {
            return Err(bad.into());
        }
    }
    for (i, p) in c.profiles.iter().enumerate() {
        let raw = &value["profiles"][i];
        if !identifier(&p.key)
            || p.key.len() >= 64
            || p.quant.len() >= 64
            || !identifier(&p.quant)
            || !keys.insert(&p.key)
            || !c.models.contains_key(&p.family)
            || !identifier(&p.engine)
            || (p.component.is_none()
                && (!matches!(p.engine.as_str(), "basalt" | "strata") || !p.features.is_empty()))
            || !(1..=64).contains(&p.files.len())
            || p.files.iter().any(|f| !c.assets.contains_key(f))
            || p.files.iter().collect::<BTreeSet<_>>().len() != p.files.len()
            || p.contexts.is_empty()
            || p.contexts.iter().any(|n| !supported_context(*n as u64))
            || p.devices.is_empty()
            || p.devices.iter().any(|d| !identifier(d))
            || p.prepare > 16_777_216
            || raw
                .get("build")
                .is_some_and(|v| !v.as_str().is_some_and(identifier))
            || raw
                .get("parameters")
                .is_some_and(|v| !valid_parameters(v, p.component.is_some()))
            || raw
                .get("required")
                .is_some_and(|r| r.as_array().map_or(true, |arr| !arr.is_empty()))
        {
            return Err(bad.into());
        }
        if let Some(name) = &p.component {
            if !identifier(name)
                || !name.starts_with("ext_")
                || p.adapter_family.is_some()
                || c.extensions.get(name).is_some_and(|x| !x.permits(p))
            {
                return Err(bad.into());
            }
        } else if !bundled()
            .models
            .contains_key(p.adapter_family.as_ref().unwrap_or(&p.family))
        {
            return Err(bad.into());
        }
    }
    drop(keys);
    drop(ids);
    // The same signed catalog can contain profiles for other operating systems.
    c.profiles.retain(|p| {
        p.component
            .as_ref()
            .map_or(true, |name| c.extensions.contains_key(name))
    });
    let available: BTreeSet<_> = c.profiles.iter().map(|p| p.key.as_str()).collect();
    value["profiles"]
        .as_array_mut()
        .ok_or(bad)?
        .retain(|p| p["key"].as_str().is_some_and(|k| available.contains(k)));
    c.models
        .retain(|family, _| c.profiles.iter().any(|p| p.family == *family));
    value["models"]
        .as_object_mut()
        .ok_or(bad)?
        .retain(|k, _| c.models.contains_key(k));
    if c.models.is_empty() {
        return Err(bad.into());
    }
    if !compatible_files(&c, &bundled()) {
        return Err(bad.into());
    }
    Ok(c)
}
pub(crate) fn files_for(c: &Catalog, key: &str) -> Vec<String> {
    c.profiles
        .iter()
        .filter(|p| p.key == key)
        .flat_map(|p| p.files.iter().map(|f| c.assets[f].file.clone()))
        .collect()
}
pub(crate) fn compatible_files(new: &Catalog, previous: &Catalog) -> bool {
    let old: HashMap<_, _> = previous
        .assets
        .values()
        .map(|a| (a.file.to_ascii_lowercase(), &a.sha256))
        .collect();
    new.assets.values().all(|a| {
        old.get(&a.file.to_ascii_lowercase())
            .map_or(true, |digest| **digest == a.sha256)
    })
}

#[allow(dead_code)] // The archived pairing path still checks the full local catalog.
pub(crate) fn is_local(id: &str) -> bool {
    catalog().models.values().any(|model| model.id == id)
}

pub(crate) fn asset(file: &str) -> Option<Asset> {
    catalog().assets.values().find(|a| a.file == file).cloned()
}

pub(crate) fn modelscope_revision(repo: &str, revision: &str) -> Option<String> {
    catalog()
        .modelscope_revisions
        .get(&format!("{repo}@{revision}"))
        .cloned()
}

pub(crate) fn known_file(relative: &str) -> bool {
    asset(relative).is_some()
}

pub(crate) fn owns_cache(path: &Path) -> bool {
    let data = catalog();
    data.profiles
        .iter()
        .any(|p| p.prepare > 0 && path.ends_with(&data.assets[&p.files[0]].file))
}

fn matches_selection(p: &Profile, model: &str, quant: &str, ctx: u32, metal: bool) -> bool {
    let data = catalog();
    data.models.get(&p.family).is_some_and(|m| m.id == model)
        && (quant.is_empty() || p.quant == quant)
        && p.contexts.contains(&ctx)
        && (extension_v2(&data, p).is_some() || p.devices.iter().any(|d| (d == "metal") == metal))
}

fn extension_v2<'a>(data: &'a Catalog, p: &Profile) -> Option<&'a Extension> {
    data.extensions
        .get(p.component.as_ref()?)
        .filter(|x| x.api == 2)
}

fn supports_limits(p: &Profile) -> bool {
    extension_v2(&catalog(), p).is_some_and(|x| x.enforces_limits)
}

// A v1 runtime already pins the native program before download. Its signed
// digest can match a staging comparison, never a configuration or readiness
// receipt. Keep the latter unknown until the actual planner runs.
fn legacy_pending(key: &str, cc: u32, extension: &Extension) -> Value {
    serde_json::json!({
        "key":key,"cc":cc,"buildSha256":extension.program_sha256,
        "status":"unknown","reason":"COMPONENT_PENDING",
        "gpuBytes":null,"ramBytes":null,"effectiveContext":null
    })
}

fn supports_intent(p: &Profile, snapshot: &Value, ctx: u32, required: &[String]) -> bool {
    if !p.contexts.contains(&ctx) {
        return false;
    }
    if p.component.is_some() {
        // v1 extensions have no verified tool or vision receipt.
        return required
            .iter()
            .all(|f| f == "text" || p.features.contains(f));
    }
    let family = p.adapter_family.as_ref().unwrap_or(&p.family);
    if p.engine == "strata"
        && family == "deepseek"
        && snapshot["unified_memory"] == false
        && snapshot["vram_total"]
            .as_u64()
            .is_some_and(|n| n > 0 && n <= 17 << 30)
        && !(32768..=262144).contains(&ctx)
    {
        return false;
    }
    required.iter().all(|f| match f.as_str() {
        "text" | "tools" => true,
        // These adapters can verify schema handling against the selected
        // runtime. This is only preselection. Their live, PID-bound receipt
        // must demonstrate both object and array support before publication.
        "structured" => {
            p.engine == "strata"
                || (p.engine == "basalt"
                    && snapshot["cc_major"] == 12
                    && matches!(snapshot["cc_minor"].as_u64(), Some(0 | 1)))
        }
        // Only the standard Qwen adapter can verify both vision tensors.
        // Its actual plan and the live instance still have to confirm vision.
        "vision" => {
            p.engine == "basalt"
                && family == "qwen"
                && snapshot["cc_major"] == 12
                && matches!(snapshot["cc_minor"].as_u64(), Some(0 | 1))
        }
        _ => false,
    })
}

/// Application usage can narrow future choices only to capabilities of
/// the exact reviewed service. This is never permission to start a device.
pub(crate) fn supports_recorded_features(
    key: &str,
    cc: u32,
    ctx: u32,
    features: &[String],
) -> bool {
    let target = serde_json::json!({"cc_major":cc/10, "cc_minor":cc%10});
    catalog()
        .profiles
        .iter()
        .any(|p| p.key == key && supports_intent(p, &target, ctx, features))
}

fn legacy_device_rejection(snapshot: &Value) -> &'static str {
    let legacy_api = if snapshot["os"] == "macos" {
        "metal"
    } else {
        "cuda"
    };
    if snapshot["cuda_device_count"]
        .as_u64()
        .is_some_and(|n| n > 1)
        || snapshot["inventory"]["devices"]
            .as_array()
            .is_some_and(|targets| {
                targets
                    .iter()
                    .filter(|d| d["api"] == legacy_api)
                    .nth(1)
                    .is_some()
            })
    {
        return "AMBIGUOUS_DEVICE";
    }
    if snapshot["hw_status"] == 3 {
        "DRIVER_TOO_OLD"
    } else {
        "UNSUPPORTED_DEVICE"
    }
}

fn device_rejection(snapshot: &Value) -> &'static str {
    // Consulted only after there is no compatible candidate. A rejected
    // ordinal must not disqualify an independently bound CPU or accelerator.
    let legacy = legacy_device_rejection(snapshot);
    if legacy == "AMBIGUOUS_DEVICE" {
        return legacy;
    }
    let mut old_driver = legacy == "DRIVER_TOO_OLD";
    for x in catalog().extensions.values().filter(|x| x.api == 2) {
        match x.binding(snapshot, &runtime_target()) {
            Err("AMBIGUOUS_DEVICE") => return "AMBIGUOUS_DEVICE",
            Err("DRIVER_TOO_OLD") => old_driver = true,
            _ => {}
        }
    }
    if old_driver {
        "DRIVER_TOO_OLD"
    } else {
        "UNSUPPORTED_DEVICE"
    }
}

fn runtime(app: &AppHandle) -> Result<(PathBuf, PathBuf), String> {
    let dir = app
        .path()
        .resource_dir()
        .map_err(|e| e.to_string())?
        .join("runtime/local");
    let python = dir.join(if cfg!(windows) {
        "python/idletoken-local.exe"
    } else {
        "python/bin/idletoken-local"
    });
    let entry = dir.join("serve_local.py");
    if !python.is_file()
        || !entry.is_file()
        || std::fs::read(dir.join("catalog.json")).ok().as_deref()
            != Some(include_bytes!("../../local-engine/catalog.json").as_slice())
        || std::fs::read(dir.join("runtime.lock.json")).ok().as_deref()
            != Some(include_bytes!("../../local-engine/runtime.lock.json").as_slice())
        || components::INDEX.is_empty()
        || std::fs::read(dir.join("components.json")).ok().as_deref() != Some(components::INDEX)
    {
        return Err(
            "[LOCAL_RUNTIME_MISSING] reinstall the desktop client to run this model".into(),
        );
    }
    crate::adapter::digest(&dir)?;
    Ok((python, entry))
}

pub(crate) fn supported_context(ctx: u64) -> bool {
    matches!(
        ctx,
        8192 | 16384 | 32768 | 65536 | 131072 | 262144 | 409600 | 1048576
    )
}

fn validate_limits(ctx: u32, vram: u64, ram: u64) -> Result<(), String> {
    if !supported_context(ctx.into()) || vram > i32::MAX as u64 || ram > i32::MAX as u64 {
        return Err("[LOCAL_CONFIG] invalid context or resource limit".into());
    }
    Ok(())
}

fn valid_legacy_placement(row: &Value, snapshot: &Value, weight_bytes: u64) -> bool {
    // The SSD figure describes ranges read from the verified model. The
    // installer separately checks the volume's peak for new files and scratch.
    row["installed"] == true
        && row["gpuBytes"]
            .as_u64()
            .is_some_and(|n| n != 0 && n <= snapshot["vram_usable"].as_u64().unwrap_or(0))
        && (if snapshot["unified_memory"] == true {
            row["ramBytes"].is_null()
        } else {
            row["ramBytes"]
                .as_u64()
                .is_some_and(|n| n <= snapshot["ram_usable"].as_u64().unwrap_or(0))
        })
        && row["ssdBytes"].as_u64().is_some_and(|n| n <= weight_bytes)
}

use std::sync::atomic::{AtomicU64, Ordering};
static LATEST_PLAN: AtomicU64 = AtomicU64::new(0);

fn planning_storage_error(error: std::io::Error) -> String {
    #[cfg(unix)]
    let full = matches!(error.raw_os_error(), Some(libc::ENOSPC | libc::EDQUOT));
    #[cfg(windows)]
    let full = matches!(error.raw_os_error(), Some(39 | 112 | 1295 | 1816));
    #[cfg(not(any(unix, windows)))]
    let full = false;
    if full {
        "DISK_SPACE"
    } else {
        "DISK_UNAVAILABLE"
    }
    .into()
}

fn planning_workspace(command: &mut Command) -> Result<tempfile::TempDir, String> {
    // Cancellation kills the planner tree before Python's finally handlers.
    // Keep a per-process owner here, outside the model and component stores.
    let dir = tempfile::Builder::new()
        .prefix("idletoken-plan-")
        .tempdir()
        .map_err(planning_storage_error)?;
    for key in ["TMPDIR", "TEMP", "TMP"] {
        command.env(key, dir.path());
    }
    Ok(dir)
}

fn run_planner(
    mut command: Command,
    revision: u64,
    catalog_id: Option<&str>,
    digests: &BTreeSet<String>,
) -> Result<Value, String> {
    // Only the verified planner and its private probe are in this tree,
    // never a running model. A queued request can outlive its grant.
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = LOCK.lock().map_err(|_| "PLAN_UNAVAILABLE")?;
    let _work = planning_workspace(&mut command)?;
    let mut online = command
        .get_envs()
        .any(|(key, value)| key == "IDLETOKEN_DISTRIBUTION_OFFLINE" && value == Some("0".as_ref()));
    if online && distribution::ensure_fetch().is_err() {
        command.env("IDLETOKEN_DISTRIBUTION_OFFLINE", "1");
        online = false;
    }
    planner::execute(
        command,
        || {
            if revision != LATEST_PLAN.load(Ordering::Acquire) {
                return Err("SELECTION_CHANGED".into());
            }
            distribution::authorize_planner(catalog_id, digests, online)
        },
        std::time::Duration::from_secs(60),
    )
}

pub(crate) fn plan_cache(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_cache_dir()
        .map_err(|_| "DISK_UNAVAILABLE")?
        .join("plans");
    std::fs::create_dir_all(&dir).map_err(planning_storage_error)?;
    if !std::fs::symlink_metadata(&dir).is_ok_and(|m| m.is_dir() && !m.is_symlink()) {
        return Err("DISK_UNAVAILABLE".into());
    }
    Ok(dir)
}

// One call per model, sharing a single generation and probe across the batch.
async fn preflight_with_snapshot(
    app: AppHandle,
    model_id: String,
    model_dir: Option<String>,
    catalog_id: Option<String>,
    quant: String,
    ctx: u32,
    max_vram_mb: u64,
    max_ram_mb: u64,
    full_package: Option<String>,
    local_only: bool,
    snapshot: Value,
    revision: u64,
    allowed_keys: &BTreeSet<String>,
) -> Result<Value, String> {
    let full = full_package.is_some();
    preflight_scoped(
        app,
        model_id,
        model_dir,
        catalog_id,
        quant,
        ctx,
        max_vram_mb,
        max_ram_mb,
        full_package,
        local_only,
        snapshot,
        revision,
        full,
        Some(allowed_keys),
    )
    .await
}

// A first-pass plan may be restricted to a single candidate after acquiring
// its native planner. A full verification must always be scoped and offline.
async fn preflight_scoped(
    app: AppHandle,
    model_id: String,
    model_dir: Option<String>,
    catalog_id: Option<String>,
    quant: String,
    ctx: u32,
    max_vram_mb: u64,
    max_ram_mb: u64,
    full_package: Option<String>,
    local_only: bool,
    snapshot: Value,
    revision: u64,
    full: bool,
    allowed_keys: Option<&BTreeSet<String>>,
) -> Result<Value, String> {
    if full && full_package.is_none() {
        return Err("COMPONENT_REVIEW".into());
    }
    distribution::check(catalog_id.as_deref())?;
    validate_limits(ctx, max_vram_mb, max_ram_mb)?;
    if revision != LATEST_PLAN.load(Ordering::Acquire) {
        return Err("SELECTION_CHANGED".into());
    }
    let release = distribution::active();
    let data = release
        .as_ref()
        .map(|s| s.catalog.clone())
        .unwrap_or_else(bundled);
    let target = runtime_target();
    // This compatibility value is only consumed by the v1 protocol.
    let cc = snapshot["cc_major"]
        .as_u64()
        .unwrap_or(0)
        .checked_mul(10)
        .and_then(|n| n.checked_add(snapshot["cc_minor"].as_u64().unwrap_or(0)))
        .and_then(|n| u32::try_from(n).ok())
        .ok_or("INVALID_DEVICE_SNAPSHOT")?;
    let candidates: Vec<_> = data
        .profiles
        .iter()
        .filter(|p| allowed_keys.map_or(true, |keys| keys.contains(&p.key)))
        .filter(|p| full_package.as_ref().map_or(true, |key| p.key == *key))
        .filter(|p| matches_selection(p, &model_id, &quant, ctx, cfg!(target_os = "macos")))
        .filter(|p| {
            device_matches(p, cc, &snapshot, &target) && supports_intent(p, &snapshot, ctx, &[])
        })
        .collect();
    if candidates.is_empty() {
        return Err("NO_COMPATIBLE_PACKAGE".into());
    }
    let blocked = |reason: &str| {
        Value::Array(
            candidates
                .iter()
                .map(|p| {
                    serde_json::json!({
                        "key": p.key, "reason": reason, "status": "blocked",
                        "gpuBytes": null, "ramBytes": null, "effectiveContext": null
                    })
                })
                .collect(),
        )
    };
    let Ok((python, entry)) = runtime(&app) else {
        return Ok(blocked("LOCAL_RUNTIME_MISSING"));
    };
    let legacy = candidates.iter().any(|p| extension_v2(&data, p).is_none());
    let bytes = |key: &str| {
        if legacy {
            snapshot[key].as_u64().ok_or("INVALID_DEVICE_SNAPSHOT")
        } else {
            Ok(0)
        }
    };
    let unified = snapshot["unified_memory"] == true;
    let cache = plan_cache(&app)?;
    let dir = model_dir.as_deref().map(Path::new).filter(|p| {
        p.is_absolute() && !p.components().any(|c| c == std::path::Component::ParentDir)
    });
    let available = dir
        .and_then(|d| crate::setup::volume_space(d).ok())
        .unwrap_or(0);
    let env = release
        .as_ref()
        .map(|s| s.vars())
        .transpose()?
        .unwrap_or_default();
    let limits = [
        0,
        ctx as u64,
        bytes("vram_usable")?,
        bytes("ram_usable")?,
        unified as u64,
        cc as u64,
        bytes("vram_total")?,
        bytes("ram_total")?,
        max_vram_mb,
        max_ram_mb,
        available,
    ]
    .map(|v| v.to_string());
    let installed: BTreeSet<_> = candidates
        .iter()
        .filter(|p| {
            dir.is_some_and(|root| {
                p.files.iter().all(|key| {
                    let a = &data.assets[key];
                    crate::weights::verified_local_asset(root, &a.file, a.bytes, &a.sha256)
                })
            })
        })
        .map(|p| p.key.clone())
        .collect();
    let model_root = dir.unwrap_or_else(|| Path::new("unused")).to_owned();
    // An extension receives one exact profile, including the resolved quant
    // for automatic choices, just as it does on an enterprise compute node.
    let can_fetch = !full && distribution::ensure_fetch().is_ok();
    let status_dir = model_root.clone();
    let planner_installed = installed.clone();
    let planner = move |entry: &Path,
                        profile: Option<&Profile>,
                        request: Option<&backend::Request>,
                        allowed: Option<&BTreeSet<String>>| {
        let mut command = Command::new(&python);
        command.env_clear();
        for key in [
            "SYSTEMROOT",
            "WINDIR",
            "SYSTEMDRIVE",
            "TEMP",
            "TMP",
            "TMPDIR",
            "LANG",
            "LC_ALL",
            "NUMBER_OF_PROCESSORS",
        ] {
            if let Some(v) = std::env::var_os(key) {
                command.env(key, v);
            }
        }
        command.envs(env.iter().map(|(k, v)| (k, v)));
        command.env(
            "IDLETOKEN_DISTRIBUTION_OFFLINE",
            if !can_fetch || local_only || distribution::ensure_fetch().is_err() {
                "1"
            } else {
                "0"
            },
        );
        command.args(["-I", "-B", "-X", "utf8"]).arg(entry);
        if let Some(request) = request {
            request.planner(&mut command, &model_root);
            return command;
        }
        command.args(["--preflight", "--cache"]).arg(&cache);
        for key in &planner_installed {
            if profile.map_or(true, |p| p.key == *key)
                && allowed.map_or(true, |keys| keys.contains(key))
            {
                command.args(["--installed", key]);
            }
        }
        let (key, precision) = profile.map_or(("auto", quant.as_str()), |p| {
            (p.key.as_str(), p.quant.as_str())
        });
        command
            .args([key, &model_id, precision])
            .arg(&model_root)
            .args(&limits);
        command
    };
    // Strata's bundled fit modules don't need a serving binary. Basalt's
    // --gpu-plan may run only from the verified device-specific cache.
    let standard = candidates
        .iter()
        .filter(|p| p.component.is_none())
        .map(|p| {
            let exe = native_program_for(&data, p, cc, &target)?;
            let digests = profile_digests(&data, p, release.as_deref(), &exe)?;
            Ok((p.key.clone(), digests))
        })
        .collect::<Result<std::collections::BTreeMap<_, _>, String>>()?;
    let exact = full_package.is_some().then(|| candidates[0].clone());
    let extensions: Vec<Profile> = candidates
        .iter()
        .filter(|p| p.component.is_some())
        .map(|p| (*p).clone())
        .collect();
    tauri::async_runtime::spawn_blocking(move || {
        distribution::check(catalog_id.as_deref())?;
        if revision != LATEST_PLAN.load(Ordering::Acquire) {
            return Err("SELECTION_CHANGED".into());
        }
        let authorize = |ids: &BTreeSet<String>| {
            distribution::authorize_planner(catalog_id.as_deref(), ids, false).map(drop)
        };
        let resolve = |exe: &Path, ids: &BTreeSet<String>| {
            let plan = components::plan(&app, exe, release.as_deref());
            // A newly withdrawn executable can cause plan() to fail before
            // reaching run_planner. Distinguish it from malformed metadata.
            authorize(ids)?;
            plan
        };
        let mut rows = Vec::new();
        for p in extensions {
            // Scope each extension separately. A generation change or
            // cancellation invalidates the whole batch.
            let evaluate = || -> Result<Value, String> {
                let name = p.component.as_ref().ok_or("COMPONENT_CHANGED")?;
                if (max_vram_mb != 0 || max_ram_mb != 0) && !supports_limits(&p) {
                    return Err("RESOURCE_LIMIT_UNSUPPORTED".into());
                }
                let extension = &data.extensions[name];
                let request = if extension.api == 2 {
                    let current = release.as_ref().ok_or("COMPONENT_CHANGED")?;
                    Some(backend::Request::new(
                        &p,
                        &data.models[&p.family].id,
                        extension,
                        &snapshot,
                        &target,
                        ctx,
                        max_vram_mb,
                        max_ram_mb,
                        available,
                        current.id(),
                        current.manifests.get(&p.key).ok_or("COMPONENT_CHANGED")?,
                        installed.contains(&p.key),
                        full,
                    )?)
                } else {
                    None
                };
                let mut answer = request
                    .as_ref()
                    .map(backend::Request::pending)
                    .unwrap_or_else(|| legacy_pending(&p.key, cc, extension));
                let exe = native_program_for(&data, &p, cc, &target)?;
                let digests = profile_digests(&data, &p, release.as_deref(), &exe)?;
                let plan = resolve(&exe, &digests)?;
                if let Some((root, status)) = plan.verified_for_plan(&status_dir) {
                    let mut probe = planner(
                        &root.join("adapter/serve_local.py"),
                        Some(&p),
                        request.as_ref(),
                        None,
                    );
                    probe
                        .env("IDLETOKEN_COMPONENT_ROOT", &root)
                        .env("IDLETOKEN_COMPONENT", name)
                        .env("IDLETOKEN_PROFILE", &p.key);
                    let result = run_planner(probe, revision, catalog_id.as_deref(), &digests)?;
                    let row = result
                        .as_array()
                        .filter(|a| a.len() == 1)
                        .and_then(|a| a.first().filter(|r| r["key"] == p.key))
                        .ok_or("COMPONENT_REVIEW")?;
                    let bytes = p
                        .files
                        .iter()
                        .try_fold(0u64, |n, key| n.checked_add(data.assets[key].bytes))
                        .ok_or("COMPONENT_REVIEW")?;
                    if let Some(request) = request {
                        let mut checked = request.response(row, bytes)?;
                        if checked["status"] == "estimated" {
                            distribution::review(
                                release.as_ref().ok_or("COMPONENT_CHANGED")?.id(),
                                &p.key,
                                cc,
                                ctx,
                                &backend::review_digest(&checked),
                                full,
                            )?;
                        }
                        checked["componentStatus"] = serde_json::json!(status);
                        return Ok(checked);
                    }
                    if row["cc"] != cc
                        || row["buildSha256"] != extension.program_sha256
                        || (row["status"] != "blocked"
                            && (row["status"] != "estimated"
                                || row["effectiveContext"] != ctx
                                || row["effectiveQuant"] != p.quant
                                || row["configurationSha256"].as_str().map_or(true, |v| {
                                    v.len() != 64
                                        || !v.bytes().all(|b| {
                                            b.is_ascii_hexdigit() && !b.is_ascii_uppercase()
                                        })
                                })))
                    {
                        return Err("COMPONENT_REVIEW".into());
                    }
                    if row["status"] == "estimated" {
                        if full && !valid_legacy_placement(row, &snapshot, bytes) {
                            return Err("COMPONENT_REVIEW".into());
                        }
                        distribution::review(
                            release.as_ref().ok_or("COMPONENT_CHANGED")?.id(),
                            &p.key,
                            cc,
                            ctx,
                            row["configurationSha256"]
                                .as_str()
                                .ok_or("COMPONENT_REVIEW")?,
                            full,
                        )?;
                    }
                    answer = row.clone();
                    if let Some(obj) = answer.as_object_mut() {
                        for k in [
                            "targetId",
                            "kind",
                            "deviceFingerprint",
                            "features",
                            "limitsEnforced",
                            "vision",
                        ] {
                            obj.remove(k);
                        }
                    }
                    answer["componentStatus"] = serde_json::json!(status);
                }
                Ok(answer)
            };
            match evaluate() {
                Ok(answer) => rows.push(answer),
                Err(reason) if exact.is_none() && reason == planner::REVOKED => {
                    rows.push(planner::withdrawn(&p.key));
                }
                Err(reason)
                    if !full
                        && matches!(
                            reason.as_str(),
                            "COMPONENT_REVIEW" | "PLAN_UNAVAILABLE" | "RESOURCE_LIMIT_UNSUPPORTED"
                        ) =>
                {
                    rows.push(
                        serde_json::json!({"key":p.key,"reason":reason,"status":"blocked",
                        "gpuBytes":null,"ramBytes":null,"effectiveContext":null}),
                    );
                }
                Err(error) => return Err(error),
            }
        }
        let builtin = |keys: &BTreeSet<String>, digests: &BTreeSet<String>| {
            let program = data
                .profiles
                .iter()
                .filter(|p| keys.contains(&p.key) && p.engine == "basalt")
                .find_map(|p| native_program_for(&data, p, cc, &target).ok());
            let mut command = planner(&entry, exact.as_ref(), None, Some(keys));
            command.env(
                "IDLETOKEN_PLAN_KEYS",
                serde_json::to_string(keys).map_err(|_| "PLAN_UNAVAILABLE")?,
            );
            let mut verified = None;
            if let Some(exe) = &program {
                let plan = resolve(exe, digests)?;
                if let Some((root, status)) = plan.verified_for_plan(&status_dir) {
                    command.env("IDLETOKEN_COMPONENT_ROOT", root);
                    verified = Some(serde_json::json!(status));
                }
            }
            let mut builtin = run_planner(command, revision, catalog_id.as_deref(), digests)?;
            let results = builtin.as_array_mut().ok_or("PLAN_UNAVAILABLE")?;
            for row in results.iter_mut() {
                let fields = row.as_object_mut().ok_or("PLAN_UNAVAILABLE")?;
                fields.remove("componentStatus");
                fields.remove("metadataPending");
                // Strata fit runs without a serving binary. Only attach the
                // host's check to the exact program used for this plan.
                if let Some(status) = &verified {
                    if data.profiles.iter().any(|p| {
                        p.component.is_none()
                            && p.engine == "basalt"
                            && row["key"] == p.key
                            && native_program_for(&data, p, cc, &target).ok() == program
                    }) {
                        row["componentStatus"] = status.clone();
                        if can_fetch && local_only && row["reason"] == "METADATA_UNAVAILABLE" {
                            row["metadataPending"] = Value::Bool(true);
                        }
                    }
                }
            }
            Ok(std::mem::take(results))
        };
        rows.extend(planner::run_group(
            &standard,
            exact.is_some(),
            authorize,
            builtin,
        )?);
        if revision != LATEST_PLAN.load(Ordering::Acquire) {
            return Err("SELECTION_CHANGED".into());
        }
        distribution::check(catalog_id.as_deref())?;
        Ok(Value::Array(rows))
    })
    .await
    .map_err(|_| "PLAN_UNAVAILABLE")?
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tuning {
    model_id: String,
    quant: String,
    ctx_size: u32,
    api_port: u16,
    #[serde(default)]
    api_token: String,
    #[serde(default)]
    max_decode: u32,
    #[serde(default)]
    max_vram_mb: u64,
    #[serde(default)]
    max_ram_mb: u64,
}

fn selected_profile(key: &str, t: &Tuning, path: &Path, metal: bool) -> Result<Profile, String> {
    let data = catalog();
    validate_limits(t.ctx_size, t.max_vram_mb, t.max_ram_mb)?;
    if t.quant.is_empty()
        || !path.is_absolute()
        || path
            .components()
            .any(|c| c == std::path::Component::ParentDir)
    {
        return Err("[WEIGHTS_ASSET_INVALID] invalid local package path or precision".into());
    }
    data.profiles
        .iter()
        .find(|p| {
            p.key == key
                && matches_selection(p, &t.model_id, &t.quant, t.ctx_size, metal)
                && path.ends_with(&data.assets[&p.files[0]].file)
        })
        .cloned()
        .ok_or_else(|| "[WEIGHTS_VARIANT_UNKNOWN] no compatible package for this selection".into())
}

fn native_program(profile: &Profile, cc: u32, target: &str) -> Result<PathBuf, String> {
    native_program_for(&catalog(), profile, cc, target)
}

fn native_program_for(
    data: &Catalog,
    profile: &Profile,
    cc: u32,
    target: &str,
) -> Result<PathBuf, String> {
    let family = profile.adapter_family.as_ref().unwrap_or(&profile.family);
    let (root, name) = if let Some(name) = &profile.component {
        let supported = data.extensions.get(name).is_some_and(|x| match x.api {
            1 => x.cc.contains(&cc),
            // API 2 indexes are already scoped to the host target.
            // This resolves an address, never permission to install it.
            2 => target == runtime_target() && x.permits(profile),
            _ => false,
        });
        if !supported {
            return Err("[LOCAL_CONFIG] DEVICE_UNSUPPORTED".into());
        }
        (PathBuf::from("."), name.as_str())
    } else if profile.engine == "basalt" {
        // Only a verified catalog supplies program paths. The coordinator
        // checks the reviewed capability against its own probe at launch.
        let build = data
            .basalt_builds
            .iter()
            .find(|b| {
                b.cc.contains(&cc)
                    && b.targets.iter().any(|t| t == target)
                    && profile.devices.contains(&b.device)
            })
            .ok_or("[LOCAL_CONFIG] DEVICE_UNSUPPORTED")?;
        (PathBuf::from(&build.root), "inference")
    } else if profile.engine == "strata" {
        let compact = family == "qwen" && profile.quant.starts_with("Compact");
        let name = if compact && !target.starts_with("macos-") {
            "flash"
        } else {
            family.as_str()
        };
        let legacy = &data.cuda12;
        let mut root = PathBuf::from(".");
        if legacy.cc.contains(&cc) {
            if !legacy.targets.iter().any(|t| t == target)
                || !profile.devices.iter().any(|d| d == "cuda")
            {
                return Err("[LOCAL_CONFIG] DEVICE_UNSUPPORTED".into());
            }
            root = PathBuf::from(&legacy.root);
            if cc == 60 && legacy.sm60_families.iter().any(|f| f == name) {
                root.push("sm60");
            }
        } else if cc < 75 && !(cc == 0 && target == "macos-arm64") {
            return Err("[LOCAL_CONFIG] DEVICE_UNSUPPORTED".into());
        }
        (root, name)
    } else {
        return Err("[LOCAL_CONFIG] UNSUPPORTED_COMPONENT".into());
    };
    let extension = if target.starts_with("windows-") {
        ".exe"
    } else {
        ""
    };
    Ok(root
        .join("native")
        .join(format!("idletoken-{name}{extension}")))
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ComponentSelection {
    package_key: String,
    model_id: String,
    quant: String,
    ctx: u32,
    cc: u32,
}

// Preflight and installation share the exact same authority, including all
// dependencies and data files. Resolve them from one immutable generation.
fn profile_digests(
    data: &Catalog,
    profile: &Profile,
    snapshot: Option<&distribution::Snapshot>,
    exe: &Path,
) -> Result<BTreeSet<String>, String> {
    let index = match snapshot {
        Some(s) => &s.index,
        None => components::index()?,
    };
    let mut digests = index.identities(exe)?;
    if let Some(s) = snapshot {
        s.add_authority(&mut digests);
        digests.insert(
            s.manifests
                .get(&profile.key)
                .ok_or("COMPONENT_CHANGED")?
                .clone(),
        );
    } else {
        use sha2::{Digest, Sha256};
        digests.insert(format!(
            "{:x}",
            Sha256::digest(include_bytes!("../../local-engine/catalog.json"))
        ));
    }
    for name in &profile.files {
        digests.insert(
            data.assets
                .get(name)
                .ok_or("COMPONENT_CHANGED")?
                .sha256
                .clone(),
        );
    }
    Ok(digests)
}

#[cfg(test)]
pub(crate) fn fixture_planner_inputs(
    snapshot: &distribution::Snapshot,
    key: &str,
    exe: &Path,
) -> (BTreeSet<String>, Vec<String>) {
    let data = &snapshot.catalog;
    let p = data.profiles.iter().find(|p| p.key == key).unwrap();
    let grant = profile_digests(data, p, Some(snapshot), exe).unwrap();
    let weights = p
        .files
        .iter()
        .map(|name| data.assets[name].sha256.clone())
        .collect();
    (grant, weights)
}

impl ComponentSelection {
    pub(crate) fn pin(&self) -> Result<distribution::Pin, String> {
        let snapshot = distribution::active();
        let data = snapshot
            .as_ref()
            .map(|s| s.catalog.clone())
            .unwrap_or_else(bundled);
        let profile = self.profile_in(&data)?;
        let exe = native_program_for(&data, &profile, self.cc, &runtime_target())?;
        let digests = profile_digests(&data, &profile, snapshot.as_deref(), &exe)?;
        Ok(distribution::Pin {
            key: self.package_key.clone(),
            cc: self.cc,
            ctx: self.ctx,
            files: files_for(&data, &self.package_key),
            digests,
        })
    }
    fn profile(&self) -> Result<Profile, String> {
        self.profile_in(&catalog())
    }
    fn profile_in(&self, data: &Catalog) -> Result<Profile, String> {
        data.profiles
            .iter()
            .find(|p| {
                p.key == self.package_key
                    && !self.quant.is_empty()
                    && matches_selection(
                        p,
                        &self.model_id,
                        &self.quant,
                        self.ctx,
                        cfg!(target_os = "macos"),
                    )
            })
            .cloned()
            .ok_or_else(|| "PACKAGE_MISMATCH".into())
    }
}

fn device_matches(profile: &Profile, cc: u32, snapshot: &Value, target: &str) -> bool {
    let data = catalog();
    if let Some(extension) = extension_v2(&data, profile) {
        return extension.permits(profile) && extension.binding(snapshot, target).is_ok();
    }
    backend::legacy_bound(snapshot, cc, target) && legacy_compatible(profile, cc, snapshot, target)
}

/// Historical playback has flat snapshots only. Never authorize a download
/// or launch with this predicate alone. Live calls must use device_matches.
fn legacy_compatible(profile: &Profile, cc: u32, snapshot: &Value, target: &str) -> bool {
    // This compatibility branch is specific to the existing CUDA and
    // Metal runtimes. Neither the CUDA number nor this GPU floor is a
    // prerequisite for the availability of unrelated approved backends.
    if snapshot["hw_status"].as_i64() != Some(0)
        || snapshot["cc_major"].as_u64() != Some((cc / 10) as u64)
        || snapshot["cc_minor"].as_u64() != Some((cc % 10) as u64)
        || snapshot.get("runtime_target").is_some_and(|t| t != target)
        || native_program(profile, cc, target).is_err()
    {
        return false;
    }
    let Some(unified) = snapshot["unified_memory"].as_bool() else {
        return false;
    };
    let supports = |class| profile.devices.iter().any(|d| d == class);
    if target == "macos-arm64" {
        return cc == 0
            && unified
            && supports("metal")
            && snapshot.get("gpu_vendor").map_or(true, |v| v == "apple")
            && snapshot["vram_total"].as_u64().unwrap_or(0) >= 4 << 30;
    }
    if !matches!(target, "windows-x64" | "linux-x64" | "linux-arm64")
        || snapshot.get("gpu_vendor").is_some_and(|v| v != "nvidia")
        || snapshot["vram_total"].as_u64().unwrap_or(0) < 8_000_000_000
    {
        return false;
    }
    if unified {
        return matches!(cc, 120 | 121) && supports("gb10");
    }
    if profile.engine == "basalt" && profile.component.is_none() {
        return true;
    }
    supports(if matches!(cc, 120 | 121) {
        "blackwell"
    } else {
        "cuda"
    })
}

// Resolve descriptive identity for the shell only from the current catalog.
pub(crate) fn standard_identity(key: &str) -> Option<(String, String)> {
    let data = catalog();
    let profile = data
        .profiles
        .iter()
        .find(|p| p.key == key && p.component.is_none())?;
    Some((
        data.models.get(&profile.family)?.id.clone(),
        profile.quant.clone(),
    ))
}

/// Bind the final installed v1 plan to its native launch. Only a trusted
/// planner can supply the decision digest. Measured comparisons and native
/// allocation reports must also match their exact resource receipts.
fn review_digest(row: &Value, exact: bool) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let sha = |v: &Value| {
        v.as_str().is_some_and(|s| {
            s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        })
    };
    let needs_layout = row["hybrid"] == true
        || row["diskOffload"] == true
        || !row["cpuWork"].is_null()
        || row["ramBytes"].as_u64().is_some_and(|n| n > 0);
    if !sha(&row["launchRecipeSha256"])
        || !matches!(row["status"].as_str(), Some("estimated" | "unknown"))
        || !row["vision"].is_boolean()
        || !row["hybrid"].is_boolean()
        || !row["diskOffload"].is_boolean()
        || (exact
            && (!sha(&row["configurationSha256"])
                || !sha(&row["buildSha256"])
                || ((needs_layout || !row["placementSha256"].is_null())
                    && !sha(&row["placementSha256"]))))
    {
        return Err("COMPONENT_REVIEW".into());
    }
    // Keep this fixed, typed tuple aligned with serve_local.review_digest.
    let mut fields = vec![Value::from("local-review-v1"), Value::Bool(exact)];
    for key in [
        "key",
        "cc",
        "status",
        "reason",
        "effectiveContext",
        "vision",
        "hybrid",
        "diskOffload",
        "cpuWork",
        "launchRecipeSha256",
    ] {
        fields.push(row[key].clone());
    }
    if exact {
        for key in [
            "buildSha256",
            "configurationSha256",
            "placementSha256",
            "gpuBytes",
            "ramBytes",
            "ssdBytes",
            "tableDiskBytes",
            "expertDiskBytes",
            "expertTotalBytes",
            "expertGpuBytes",
        ] {
            fields.push(row[key].clone());
        }
    }
    Ok(format!(
        "{:x}",
        Sha256::digest(Value::Array(fields).to_string().as_bytes())
    ))
}

// A missing device snapshot says nothing about this particular backend.
// Reuse the existing device-change path even for the last check after the
// trial record is opened. Never put a program on cooldown for driver I/O.
async fn probe_for_selection(
    app: &AppHandle,
    max_vram_mb: u64,
    max_ram_mb: u64,
    cancel: &Arc<std::sync::atomic::AtomicBool>,
) -> Result<Value, String> {
    let snapshot = crate::probe_resources_with_cancel(
        app.clone(),
        max_vram_mb,
        max_ram_mb,
        Some(cancel.clone()),
    )
    .await;
    if cancel.load(std::sync::atomic::Ordering::Acquire) {
        return Err("SELECTION_CANCELLED".into());
    }
    snapshot.map_err(|_| "DEVICE_CHANGED".into())
}

async fn local_start(
    app: AppHandle,
    package_key: String,
    cc: u32,
    model_path: String,
    tuning: Tuning,
    cancel: Arc<std::sync::atomic::AtomicBool>,
    launch: deployment::Launch,
) -> Result<(), String> {
    distribution::check_pin(&package_key, cc, tuning.ctx_size)?;
    let release = distribution::active();
    let t = tuning;
    let path = Path::new(&model_path);
    let profile = selected_profile(&package_key, &t, path, cfg!(target_os = "macos"))?;
    if (t.max_vram_mb != 0 || t.max_ram_mb != 0) && !supports_limits(&profile) {
        return Err("RESOURCE_LIMIT_UNSUPPORTED".into());
    }
    if t.api_port == 0 || t.max_decode > i32::MAX as u32 || t.api_token.contains(['\r', '\n', '\0'])
    {
        return Err("[LOCAL_CONFIG] invalid API options".into());
    }
    let data = catalog();
    let first = &data.assets[&profile.files[0]];
    let root = path
        .ancestors()
        .nth(Path::new(&first.file).components().count())
        .ok_or("[WEIGHTS_ASSET_INVALID] missing model directory")?;
    launch.directory.check_root(root)?;
    for key in &profile.files {
        let a = &data.assets[key];
        if !crate::weights::verified_local_asset(root, &a.file, a.bytes, &a.sha256) {
            return Err("[WEIGHTS_NOT_DOWNLOADED] a model dependency needs verification".into());
        }
    }
    let (python, entry) = runtime(&app)?;
    let target = runtime_target();
    let mut receipt = Vec::new();
    let row = &launch.row;
    if row["key"] != package_key
        || row["installed"] != true
        || row["effectiveContext"] != t.ctx_size
    {
        return Err("COMPONENT_REVIEW".into());
    }
    if let Some(name) = &profile.component {
        if row["status"] != "estimated" || (data.extensions[name].api == 1 && row["cc"] != cc) {
            return Err("COMPONENT_REVIEW".into());
        }
        receipt = vec![
            "--local-program-sha256".to_owned(),
            data.extensions[name].program_sha256.clone(),
            "--local-config-sha256".to_owned(),
            row["configurationSha256"]
                .as_str()
                .ok_or("COMPONENT_REVIEW")?
                .to_owned(),
        ];
    }
    let snapshot = probe_for_selection(&app, t.max_vram_mb, t.max_ram_mb, &cancel).await?;
    if snapshot["inventory"]["fingerprint"] != launch.fingerprint
        || !device_matches(&profile, cc, &snapshot, &target)
        || !supports_intent(&profile, &snapshot, t.ctx_size, &[])
    {
        return Err("DEVICE_CHANGED".into());
    }
    let mut request = None;
    if let Some(extension) = extension_v2(&data, &profile) {
        let current = release.as_ref().ok_or("COMPONENT_CHANGED")?;
        let start = backend::Request::new(
            &profile,
            &t.model_id,
            extension,
            &snapshot,
            &target,
            t.ctx_size,
            t.max_vram_mb,
            t.max_ram_mb,
            crate::setup::volume_space(root).map_err(|_| "DISK_UNAVAILABLE")?,
            current.id(),
            current
                .manifests
                .get(&package_key)
                .ok_or("COMPONENT_CHANGED")?,
            true,
            true,
        )?;
        let weight_bytes = profile.files.iter().map(|k| data.assets[k].bytes).sum();
        let (binding, message) = start.launch(row, weight_bytes)?;
        receipt.extend(["--local-target".to_owned(), binding]);
        request = Some(message);
    } else {
        receipt.extend(["--local-cc".to_owned(), cc.to_string()]);
    }
    let exe = native_program(&profile, cc, &target)?;
    let mut entry = entry;
    if profile.component.is_none() {
        crate::desktop_bridge::prepare(&exe, &profile.key, t.ctx_size, &mut entry, &mut receipt)?;
    }
    let host = app.clone();
    let fixed = release.clone();
    let component = tauri::async_runtime::spawn_blocking(move || {
        components::plan(&host, &exe, fixed.as_deref()).map(|p| p.verified())
    })
    .await
    .map_err(|_| "COMPONENT_CACHE_ERROR")??
    .ok_or("COMPONENT_CHANGED")?;
    let entry = if profile.component.is_some() {
        component.join("adapter/serve_local.py")
    } else {
        entry
    };
    let model = &data.models[&profile.family];
    let max_ctx = profile.contexts.iter().max().ok_or("PACKAGE_MISMATCH")?;
    let shape = if model.n_layers == 0 {
        format!("native,{max_ctx}")
    } else {
        format!(
            "{},{},{},{},{},{},{}",
            model.n_layers,
            model.n_embd,
            model.n_vocab,
            model.hc_streams,
            model.n_expert,
            model.n_expert_used,
            max_ctx
        )
    };
    let private_port = std::net::TcpListener::bind(("127.0.0.1", 0))
        .and_then(|listener| listener.local_addr())
        .map_err(|e| e.to_string())?
        .port();
    if private_port == t.api_port {
        return Err("[LOCAL_CONFIG] retry to allocate a private port".into());
    }
    let mut args = vec![
        "--local-shape".into(),
        shape,
        "--local-package".into(),
        profile.key.clone(),
        "--local-entry".into(),
        crate::engine::native_path_arg(&entry, "local runtime")?,
        "--engine-bin".into(),
        crate::engine::native_path_arg(&python, "local program")?,
        "--model".into(),
        model_path.clone(),
        "--model-id".into(),
        t.model_id,
        "--quant".into(),
        t.quant,
        "--engine-port".into(),
        private_port.to_string(),
        "--http".into(),
        "--api-bind".into(),
        format!("127.0.0.1:{}", t.api_port),
        "--ctx-size".into(),
        t.ctx_size.to_string(),
        "--max-decode".into(),
        t.max_decode.to_string(),
        "--max-vram-mb".into(),
        t.max_vram_mb.to_string(),
        "--max-ram-mb".into(),
        t.max_ram_mb.to_string(),
    ];
    args.extend(receipt);
    let mut env = vec![
        (
            "IDLETOKEN_MODEL_COORDINATOR_LOCK".into(),
            crate::engine::native_path_arg(launch.directory.coordinator_path(), "model session")?,
        ),
        ("IDLETOKEN_API_TOKEN".into(), t.api_token),
        ("IDLETOKEN_INSTANCE".into(), launch.instance),
        (
            "IDLETOKEN_LOCAL_TRIAL".into(),
            if launch.trial { "1" } else { "0" }.into(),
        ),
        (
            "IDLETOKEN_COMPONENT_ROOT".into(),
            crate::engine::native_path_arg(&component, "component cache")?,
        ),
        (
            "IDLETOKEN_PLAN_CACHE".into(),
            crate::engine::native_path_arg(&plan_cache(&app)?, "plan cache")?,
        ),
    ];
    #[cfg(unix)]
    {
        let nested = launch.directory.nested_coordinators()?;
        if !nested.is_empty() {
            env.push(("IDLETOKEN_NESTED_MODEL_LOCKS".into(), nested));
        }
    }
    for k in [
        "IDLETOKEN_DISTRIBUTION",
        "IDLETOKEN_MODEL_SNAPSHOT",
        "IDLETOKEN_RUNTIME_SNAPSHOT",
    ] {
        if release.is_none() {
            env.push((k.into(), String::new()));
        }
    }
    if let Some(s) = release {
        env.extend(s.vars()?);
    }
    if let Some(message) = request {
        env.push(("IDLETOKEN_LOCAL_REQUEST".into(), message));
        env.push(("HF_HUB_OFFLINE".into(), "1".into()));
    }
    if profile.component.is_none() {
        if row["cc"] != cc {
            return Err("DEVICE_CHANGED".into());
        }
        let exact = launch.measured || profile.engine == "basalt";
        let digest = review_digest(row, exact)?;
        env.push(("IDLETOKEN_APP_CAPS".into(), "1".into()));
        env.push((
            "IDLETOKEN_LOCAL_REVIEW".into(),
            format!("{}:{}:{digest}", launch.fingerprint, u8::from(exact)),
        ));
    }
    // At launch every dependency has already been verified locally.
    env.push(("IDLETOKEN_DISTRIBUTION_OFFLINE".into(), "1".into()));
    env.push((
        "IDLETOKEN_COMPONENT".into(),
        profile.component.unwrap_or_default(),
    ));
    env.push(("IDLETOKEN_PROFILE".into(), profile.key));
    // Close the gap between the final (possibly long) file verification
    // and process creation. A newer revocation can arrive via a second app.
    distribution::observe_before_install(&app)?;
    launch.directory.check_root(root)?;
    distribution::launch(&package_key, cc, t.ctx_size, || {
        crate::engine::start_engine(&app, "coordinator".into(), args, env, None)?;
        launch.started.store(true, Ordering::Release);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn launch_review_matches_adapter_and_keeps_measurements_exact() {
        // Shared wire vectors with test_local_review.py.
        let row = serde_json::json!({
            "key":"reviewed", "cc":89, "status":"estimated", "reason":"FIT",
            "effectiveContext":32768, "vision":true, "hybrid":true, "diskOffload":false,
            "cpuWork":"experts", "launchRecipeSha256":"a".repeat(64),
            "buildSha256":"b".repeat(64), "configurationSha256":"c".repeat(64),
            "placementSha256":"d".repeat(64), "gpuBytes":20123456789u64,
            "ramBytes":9481234567u64, "ssdBytes":0, "expertDiskBytes":0
        });
        let normal = "849bda5ac6c1ae11464987f4fde1e09ad99e67ac256c94dac51544d48c5f2bdd";
        let exact = "9a17eee211f6ba2b5ce5fd4b8d3b755cbf96aee16a8ee39a9978b0a1f992821b";
        assert_eq!(review_digest(&row, false).unwrap(), normal);
        assert_eq!(review_digest(&row, true).unwrap(), exact);
        let mut change = row.clone();
        change["ramBytes"] = Value::from(9481234568u64);
        assert_eq!(review_digest(&change, false).unwrap(), normal);
        assert_ne!(review_digest(&change, true).unwrap(), exact);
        for key in [
            "launchRecipeSha256",
            "buildSha256",
            "configurationSha256",
            "placementSha256",
        ] {
            let mut missing = row.clone();
            missing[key] = Value::Null;
            assert!(review_digest(&missing, true).is_err());
            assert_eq!(
                review_digest(&missing, false).is_err(),
                key == "launchRecipeSha256"
            );
        }
        let mut resident = row.clone();
        resident["placementSha256"] = Value::Null;
        resident["hybrid"] = false.into();
        resident["cpuWork"] = Value::Null;
        assert!(review_digest(&resident, true).is_err());
        resident["ramBytes"] = 0.into();
        assert!(review_digest(&resident, true).is_ok());
        for key in [
            "launchRecipeSha256",
            "placementSha256",
            "configurationSha256",
        ] {
            let mut drift = row.clone();
            drift[key] = "e".repeat(64).into();
            assert_ne!(review_digest(&drift, true).unwrap(), exact);
        }
        for key in ["vision", "hybrid", "diskOffload"] {
            let mut drift = row.clone();
            drift[key] = Value::Bool(row[key] == false);
            assert_ne!(review_digest(&drift, false).unwrap(), normal);
            assert_ne!(review_digest(&drift, true).unwrap(), exact);
        }
    }

    #[test]
    fn installed_v1_ssd_reads_consume_no_additional_install_space() {
        let gib = 1u64 << 30;
        let mut row = serde_json::json!({"installed":true,"gpuBytes":gib,
            "ramBytes":2*gib,"ssdBytes":8*gib});
        let mut snapshot = serde_json::json!({"vram_usable":gib,"ram_usable":2*gib,
            "unified_memory":false,"disk_available":gib});
        assert!(valid_legacy_placement(&row, &snapshot, 8 * gib));
        assert!(!valid_legacy_placement(&row, &snapshot, 8 * gib - 1));
        for (key, value) in [
            ("gpuBytes", Value::from(gib + 1)),
            ("ramBytes", Value::from(2 * gib + 1)),
            ("installed", Value::Bool(false)),
            ("ssdBytes", Value::Null),
            ("ssdBytes", Value::from(-1)),
        ] {
            let mut invalid = row.clone();
            invalid[key] = value;
            assert!(!valid_legacy_placement(&invalid, &snapshot, 8 * gib));
        }
        snapshot["unified_memory"] = true.into();
        assert!(!valid_legacy_placement(&row, &snapshot, 8 * gib));
        row["ramBytes"] = Value::Null;
        assert!(valid_legacy_placement(&row, &snapshot, 8 * gib));
    }

    #[test]
    fn unbound_cuda_ordinal_has_a_distinct_rejection() {
        let mut snapshot = serde_json::json!({"os":"linux", "hw_status":5, "cuda_device_count":2});
        assert_eq!(device_rejection(&snapshot), "AMBIGUOUS_DEVICE");
        snapshot["cuda_device_count"] = 1.into();
        snapshot["inventory"] = serde_json::json!({"devices":[{"api":"hip"},{"api":"cuda"}]});
        assert_eq!(device_rejection(&snapshot), "UNSUPPORTED_DEVICE");
        snapshot["hw_status"] = 3.into();
        assert_eq!(device_rejection(&snapshot), "DRIVER_TOO_OLD");
        snapshot["inventory"]["devices"][0]["api"] = "cuda".into();
        assert_eq!(device_rejection(&snapshot), "AMBIGUOUS_DEVICE");
    }

    #[test]
    fn signed_asset_names_cannot_resolve_to_devices_or_conversion_directories() {
        for name in [
            "aux/config.json",
            "m/PrN.gguf",
            "NUL.bin/p.strata",
            "aux. /shard.gguf",
            "CoM1.gguf",
            "LPT9.bin/asset.json",
            "model.IT-CACHE/other.gguf",
            "conin$.json",
            "CONOUT$.txt/other.gguf",
            "lpt\u{b2}/file.gguf",
        ] {
            assert!(!safe_path(name), "{name}");
        }
        for name in [
            "v1/config.json",
            "common.gguf",
            "auxiliary.bin/p.strata",
            "com10.gguf",
        ] {
            assert!(safe_path(name), "{name}");
        }
    }

    #[test]
    fn preparation_and_launch_require_the_reviewed_capability_and_hardware_floor() {
        let data = catalog();
        let p = data.profiles.iter().find(|p| p.key == "qwen-nv").unwrap();
        let mut d = serde_json::json!({"hw_status":0,"cc_major":8,"cc_minor":6,
                                      "vram_total":8_000_000_000u64,"unified_memory":false});
        assert!(legacy_compatible(p, 86, &d, "windows-x64"));
        assert!(!device_matches(p, 86, &d, "windows-x64"));
        d.as_object_mut().unwrap().extend(
            serde_json::json!({
                "os":"windows", "runtime_target":"windows-x64", "driver_version":"610.88",
                "gpu_vendor":"nvidia", "cpu_count":8, "ram_total":1024, "ram_usable":800,
                "vram_usable":512, "cuda_device_count":1,
                "inventory":{"schema":2, "fingerprint":"2".repeat(64), "arch":"x64",
                    "abi":"gnu","isa":["sse2"],"devices":[
                        {"targetId":"cpu0","kind":"cpu","api":"cpu","vendor":"generic","driver":"",
                         "architecture":"x64","memoryPool":"host","memoryBytes":1024,"usableBytes":800},
                        {"targetId":"cuda0","kind":"discrete","api":"cuda","vendor":"nvidia",
                         "driver":"610.88","architecture":"sm_86","memoryPool":"gpu0",
                         "memoryBytes":8_000_000_000u64,"usableBytes":512}
                    ]},
            })
            .as_object()
            .unwrap()
            .clone(),
        );
        assert!(device_matches(p, 86, &d, "windows-x64"));
        assert!(!device_matches(p, 89, &d, "windows-x64"));
        d["vram_total"] = 7_999_999_999u64.into();
        d["inventory"]["devices"][1]["memoryBytes"] = d["vram_total"].clone();
        assert!(!device_matches(p, 86, &d, "windows-x64"));
    }

    #[test]
    fn programs_are_bound_to_capability_and_host() {
        let data = catalog();
        for p in &data.profiles {
            if p.engine == "basalt" {
                for (cc, subdir) in [(70, "sm70"), (86, "sm86"), (89, "sm89"), (120, ".")] {
                    let device = if cc == 70 { "volta" } else { "blackwell" };
                    if !p.devices.iter().any(|d| d == device) {
                        assert!(native_program(p, cc, "linux-x64").is_err());
                        assert!(native_program(p, cc, "windows-x64").is_err());
                        continue;
                    }
                    let native = Path::new(subdir).join("native");
                    assert_eq!(
                        native_program(p, cc, "linux-x64").unwrap(),
                        native.join("idletoken-inference")
                    );
                    assert_eq!(
                        native_program(p, cc, "windows-x64").unwrap(),
                        native.join("idletoken-inference.exe")
                    );
                }
                for (cc, target) in [
                    (60, "linux-x64"),
                    (61, "windows-x64"),
                    (70, "linux-arm64"),
                    (75, "windows-x64"),
                    (80, "linux-x64"),
                    (86, "linux-arm64"),
                    (89, "macos-arm64"),
                    (90, "linux-x64"),
                ] {
                    assert!(native_program(p, cc, target).is_err());
                }
                assert_eq!(
                    native_program(p, 121, "linux-arm64").is_ok(),
                    p.devices.iter().any(|d| d == "blackwell")
                );
            } else if p.quant.starts_with("Compact") {
                assert!(native_program(p, 86, "linux-x64")
                    .unwrap()
                    .ends_with("idletoken-flash"));
                assert!(native_program(p, 0, "macos-arm64")
                    .unwrap()
                    .ends_with("idletoken-qwen"));
            }
        }
    }

    #[test]
    fn cuda12_binds_the_correct_component_before_start() {
        for cc in [60, 61, 70] {
            let mut families = HashSet::new();
            let data = catalog();
            for p in data.profiles.iter().filter(|p| p.engine == "strata") {
                assert!(native_program(p, cc, "linux-arm64").is_err());
                assert!(native_program(p, 62, "linux-x64").is_err());
                if !p.devices.iter().any(|d| d == "cuda") {
                    assert!(native_program(p, cc, "windows-x64").is_err());
                    continue;
                }
                families.insert(&p.family);
                let family = if p.quant.starts_with("Compact") {
                    "flash"
                } else {
                    &p.family
                };
                let root = if cc == 60 && matches!(family, "muse" | "deepseek") {
                    "cuda12/sm60"
                } else {
                    "cuda12"
                };
                for (target, ext) in [("linux-x64", ""), ("windows-x64", ".exe")] {
                    assert_eq!(
                        native_program(p, cc, target).unwrap(),
                        Path::new(root)
                            .join("native")
                            .join(format!("idletoken-{family}{ext}"))
                    );
                }
            }
            assert_eq!(families.len(), 4);
        }
    }

    #[test]
    fn packages_bind_exact_selection_paths_and_context() {
        let data = catalog();
        for n in [8192, 16384, 32768, 65536, 131072, 262144, 409600, 1048576] {
            assert!(validate_limits(n, 0, 0).is_ok());
            assert!(validate_limits(n - 1, 0, 0).is_err());
        }
        assert_eq!(data.models.len(), 4);
        let mut keys = HashSet::new();
        for p in &data.profiles {
            assert!(keys.insert(&p.key));
            let model = &data.models[&p.family].id;
            let mut t = Tuning {
                model_id: model.clone(),
                quant: p.quant.clone(),
                ctx_size: p.contexts[0],
                api_port: 8000,
                api_token: String::new(),
                max_decode: 0,
                max_vram_mb: 0,
                max_ram_mb: 0,
            };
            let path = std::env::temp_dir().join(&data.assets[&p.files[0]].file);
            for metal in [false, true] {
                if !p.devices.iter().any(|d| (d == "metal") == metal) {
                    continue;
                }
                assert_eq!(
                    selected_profile(&p.key, &t, &path, metal).unwrap().key,
                    p.key
                );
                assert!(selected_profile("unknown", &t, &path, metal).is_err());
                t.ctx_size += 1;
                assert!(selected_profile(&p.key, &t, &path, metal).is_err());
                t.ctx_size -= 1;
            }
            for k in &p.files {
                let a = &data.assets[k];
                assert!(a.bytes > 0 && a.sha256.len() == 64 && known_file(&a.file));
                assert!(Path::new(&a.file)
                    .components()
                    .all(|c| matches!(c, std::path::Component::Normal(_))));
            }
        }
        assert!(!known_file("unlisted.strata"));
    }
}
