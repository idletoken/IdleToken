//! One native choice for both preview and deployment. A ranked row grants no
//! execution rights. The deployment transaction must still pin the exact
//! package, check actual free space, verify all bytes and recheck the plan.
use super::{components, deployment::Intent, distribution, Catalog, Profile, LATEST_PLAN};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use tauri::AppHandle;

mod evidence;
mod placement;
#[cfg(test)]
mod tests;

const INVALID: &str = "PREFLIGHT_INVALID";
const CHANGED: &str = "SELECTION_CHANGED";
const DEVICE: &str = "DEVICE_CHANGED";
const EMPTY: &str = "NO_COMPATIBLE_PACKAGE";

/// Read from the host's inventories, never from the webview or from the
/// benchmark file. An uninspected volume is not a zero-byte transfer.
#[derive(Default, Clone, Debug)]
pub(super) struct Facts {
    pub model_bytes: Option<u64>,
    pub component_bytes: Option<u64>,
    /// Every model asset already has a current local receipt. Zero transfer
    /// alone can also mean an unverified complete part or a pending copy.
    pub weights_ready: bool,
    pub installed: bool,
    pub last_good: bool,
    pub retained_build: bool,
    pub previous_good: bool,
    pub previous_model: bool,
    pub failed: bool,
    pub retain_service: bool,
}

/// One post-exit comparison only. This is never a known-good binding for
/// the new requirements and is not persisted or consulted by the ranker.
pub(crate) struct RecoveryProbe {
    pub binding: String,
    pub contract: String,
    pub original: Vec<String>,
    pub identities: BTreeSet<String>,
}

/// Negative evidence only. B may already have served the new capability
/// before it failed, even though that capability was not a startup option.
#[derive(Clone, Debug)]
pub(crate) struct LearnedFailure {
    pub binding: String,
    pub contract: String,
    pub original: Vec<String>,
    pub effective: Vec<String>,
    pub scope: Option<FailureScope>,
}

#[derive(Clone, Debug)]
pub(super) struct Choice {
    pub key: String,
    pub model_id: String,
    pub quant: String,
    pub cc: u32,
    pub plan: Value,
    pub basis: String,
    /// A replacement must stay local to the available model files, even if
    /// rechecking the planner changes the explanation or the receipt.
    replacement: bool,
    pub service_contender: bool,
    /// Set only for a timing-based attempt to displace a healthy incumbent.
    /// Selecting an explicitly different model is a fresh comparison.
    pub requires_gain: bool,
    /// Content identity, independent of the backend, path and catalog order.
    pub weights_digest: String,
    /// Stable history identity. A new performance file cannot reset failures.
    pub binding_digest: String,
    engine: String,
    family: String,
    assets: Vec<String>,
    weight_bytes: u64,
    tier: Option<u64>,
    order: usize,
    component: bool,
    custom_profile: bool,
    supports_limits: bool,
    program_digest: String,
    reviewed_build: Option<String>,
    fixed_builds: Vec<String>,
    runtime_digest: String,
    device_digest: String,
    failure_device: Option<FailureDevice>,
}

/// Only a negative lookup hint. Linux can reserve a few different pages on
/// each boot. Keep the reported bytes exact, including in the ordinary device
/// fingerprint. Never use this index for an approval, a score or a preference.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct FailureScope {
    pub(crate) sha256: String,
    pub(crate) ram_total: u64,
}

impl FailureScope {
    pub(crate) fn valid(&self) -> bool {
        self.ram_total > 0
            && self.ram_total % 4096 == 0
            && self.sha256.len() == 64
            && self.sha256.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    }

    pub(crate) fn boot_drift(&self, other: &Self) -> bool {
        self.sha256 == other.sha256
            && self.ram_total != other.ram_total
            && self.ram_total.abs_diff(other.ram_total) <= 64 * 1024
    }
}

#[derive(Clone, Debug)]
struct FailureDevice {
    machine: String,
    ram_total: u64,
}

// Same family inputs as inventory_cpu_family in resource.c. An older report,
// unrecognised CPU or incomplete inventory gets exact matching only.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(unused_unsafe)] // __cpuid requires unsafe on the minimum supported Rust.
fn linux_family() -> Option<String> {
    use std::arch::x86_64::__cpuid;
    // SAFETY: CPUID is available on x86-64. Check the leaf before using it.
    let vendor = unsafe { __cpuid(0) };
    if vendor.eax < 1 {
        return None;
    }
    let version = unsafe { __cpuid(1) }.eax;
    (version != 0).then(|| {
        format!(
            "x86-{:08x}{:08x}{:08x}-{version:08x}",
            vendor.ebx, vendor.edx, vendor.ecx
        )
    })
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn linux_family() -> Option<String> {
    let midr = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/regs/identification/midr_el1")
        .ok()?;
    let family = u32::from_str_radix(midr.trim().trim_start_matches("0x"), 16).ok()?;
    (family != 0).then(|| format!("arm-{family:08x}"))
}

#[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
fn linux_family() -> Option<String> {
    None
}

fn failure_device(snapshot: &Value, family: &str) -> Option<FailureDevice> {
    let inventory = &snapshot["inventory"];
    let ram_total = snapshot["ram_total"].as_u64()?;
    if snapshot["os"] != "linux"
        || snapshot["unified_memory"] != false
        || snapshot["cpu_count"].as_u64()? == 0
        || ram_total == 0
        || ram_total % 4096 != 0
        || inventory["schema"] != 2
        || !sha(&inventory["fingerprint"])
        || !matches!(inventory["abi"].as_str(), Some("gnu" | "musl"))
        || !matches!(inventory["arch"].as_str(), Some("x64" | "arm64"))
        || inventory["isa"].as_array()?.is_empty()
    {
        return None;
    }
    let mut devices = inventory["devices"].as_array()?.clone();
    let mut cpu = false;
    for item in &mut devices {
        let fields = item.as_object_mut()?;
        fields.remove("usableBytes");
        if fields.get("targetId")? == "cpu0" {
            if cpu
                || fields.get("kind")? != "cpu"
                || fields.get("api")? != "cpu"
                || fields.get("memoryPool")? != "host"
                || fields.get("architecture")? != &inventory["arch"]
                || fields.remove("memoryBytes")?.as_u64()? != ram_total
            {
                return None;
            }
            cpu = true;
        } else if fields.get("kind")? != "discrete" || fields.get("memoryBytes")?.as_u64()? == 0 {
            return None;
        }
    }
    if !cpu {
        return None;
    }
    let machine = digest(json!([
        "linux-boot-v1", family, inventory["arch"], inventory["abi"], inventory["isa"],
        snapshot["cpu_count"], snapshot["gpu_name"].as_str()?, snapshot["gpu_vendor"].as_str()?,
        snapshot["driver_version"].as_str()?, snapshot["vram_total"].as_u64()?,
        snapshot["cc_major"].as_u64()?, snapshot["cc_minor"].as_u64()?,
        snapshot["cuda_device_count"].as_u64()?, snapshot["memory_bus_bits"].as_u64()?,
        snapshot["memory_clock_max_mhz"].as_u64()?, devices
    ]));
    Some(FailureDevice { machine, ram_total })
}

#[derive(Debug)]
pub(super) struct Decision {
    pub choices: Vec<Choice>,
    pub rejected: Vec<(String, String)>,
    pub evidence_rejected: Vec<(String, String)>,
}

fn digest(v: Value) -> String {
    format!("{:x}", Sha256::digest(v.to_string().as_bytes()))
}

fn sha(v: &Value) -> bool {
    v.as_str().is_some_and(|s| {
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    })
}

// No host name, installation path, network interface, prompt, token or live
// free memory belongs to a stable device identity. V1 snapshots lacked a
// fingerprint. They can still use the original hardware comparison fields.
fn device_digest(snapshot: &Value) -> String {
    let fingerprint = &snapshot["inventory"]["fingerprint"];
    if sha(fingerprint) {
        return fingerprint.as_str().unwrap().to_owned();
    }
    digest(json!([
        super::runtime_target(),
        snapshot["os"],
        snapshot["gpu_name"],
        snapshot["cc_major"],
        snapshot["cc_minor"],
        snapshot["driver_version"],
        snapshot["unified_memory"],
        snapshot["vram_total"],
        snapshot["ram_total"],
        snapshot["cpu_count"],
        snapshot["memory_bus_bits"],
        snapshot["memory_clock_max_mhz"]
    ]))
}

fn adapter_digest() -> &'static str {
    static STAMP: OnceLock<String> = OnceLock::new();
    STAMP.get_or_init(|| {
        let files: &[(&str, &[u8])] = include!(concat!(env!("OUT_DIR"), "/adapters.rs"));
        let mut hash = Sha256::new();
        for &(name, bytes) in files.iter().filter(|(n, _)| n.ends_with(".py")) {
            hash.update(name.as_bytes());
            hash.update(Sha256::digest(bytes));
        }
        format!("{:x}", hash.finalize())
    })
}

fn weight_identity(catalog: &Catalog, profile: &Profile) -> (String, u64, Vec<String>) {
    let mut files = BTreeSet::new();
    let mut assets = Vec::new();
    for key in &profile.files {
        let asset = &catalog.assets[key];
        files.insert((&asset.sha256, asset.bytes));
        assets.push(format!("{}/{}", asset.revision, asset.sha256));
    }
    (
        digest(json!(files)),
        files.iter().map(|(_, n)| n).sum(),
        assets,
    )
}

// Bind only this build, its actual dependencies and its model revision. A
// release containing an additional unrelated build must not invalidate A.
fn runtime_identity(profile: &Profile, cc: u32, order: usize) -> Result<(String, String), String> {
    let target = super::runtime_target();
    let binary = super::native_program(profile, cc, &target)?;
    let release = distribution::active();
    let (index, manifest) = if let Some(current) = release.as_ref() {
        (
            &current.index,
            current.manifests.get(&profile.key).ok_or(CHANGED)?.clone(),
        )
    } else {
        static SEED: OnceLock<Value> = OnceLock::new();
        let seed = SEED.get_or_init(|| {
            serde_json::from_str(include_str!("../../../local-engine/catalog.json"))
                .expect("bundled catalog")
        });
        let entry = &seed["profiles"][order];
        if entry["key"] != profile.key {
            return Err(CHANGED.into());
        }
        (
            components::index()?,
            digest(json!([entry, seed["models"][&profile.family]])),
        )
    };
    let ids = index.stable_identities(&binary)?;
    let adapter = profile.component.is_none().then(adapter_digest);
    Ok((
        digest(json!(["build-v1", target, manifest, ids, adapter])),
        index.program_digest(&binary)?.to_owned(),
    ))
}

impl Choice {
    /// Immutable identifiers for local diagnostics. Never include request
    /// text, credential material, host names or file paths.
    pub(super) fn audit_digests(&self) -> (&str, &str, &str) {
        (
            &self.program_digest,
            &self.runtime_digest,
            &self.device_digest,
        )
    }

    pub(super) fn replacement(&self) -> bool {
        self.replacement
    }

    /// Rebinding a previously installed model to a new manifest is not
    /// permission to fetch fresh weights if a verified file disappears.
    pub(super) fn local_weights_only(&self) -> bool {
        self.replacement || self.service_contender
    }

    /// A missing native memory report is never a fit. A second local
    /// inspection is useful only for a bundled planner with local weights
    /// and a host-verified program. The host replaces componentStatus on
    /// every invocation. An external adapter cannot opt into this path.
    pub(super) fn missing_local_memory(&self, row: &Value) -> bool {
        !self.component
            && !self.custom_profile
            && row["key"] == self.key
            && row["cc"] == self.cc
            && row["installed"] == true
            && row["componentStatus"]["ready"] == true
            && row["componentStatus"]["remaining"] == 0
            && row["status"] == "unknown"
            && row["reason"] == "MEMORY_PLAN_MISSING"
            && row["gpuBytes"].is_null()
            && row["ramBytes"].is_null()
            && row["effectiveContext"].is_null()
            && row["buildSha256"].is_null()
            && row["configurationSha256"].is_null()
            && row["targetId"].is_null()
    }

    /// A second, weaker identity for a service whose elastic allocation has
    /// changed. Keep its static inputs and target. Discard the planner's
    /// dynamic settings and layout. Authentication contributes one bit only.
    pub(super) fn build_contract(&self, intent: &Intent) -> String {
        self.contract_for(intent, &intent.required_features)
    }

    fn contract_for(&self, intent: &Intent, required: &[String]) -> String {
        let fixed = json!({
            "targetId": self.plan["targetId"],
            "kind": self.plan["kind"],
            "features": self.plan["features"],
            "vision": self.plan["vision"],
            "limitsEnforced": self.plan["limitsEnforced"],
        });
        digest(json!([
            "build-contract-v1",
            self.identity_for(intent, &fixed, required),
            self.program_digest,
            intent.api_port,
            !intent.api_token.is_empty()
        ]))
    }

    /// A previously healthy build can get a preference for reinspection
    /// only. It must still pass the current review and first-use self-test.
    pub(super) fn retains(&self, intent: &Intent, history: &distribution::History) -> bool {
        self.retains_if(intent, history, distribution::ensure_fetch().is_ok())
    }

    fn retains_if(&self, intent: &Intent, history: &distribution::History, current: bool) -> bool {
        current
            && exact_intent(intent, &self.model_id, &self.quant)
            && history
                .last_good
                .as_ref()
                .is_some_and(|old| *old != self.binding_digest && !history.failed.contains(old))
            && !self.failed(intent, history)
            && history.build_contract.as_ref().is_some_and(|previous| {
                previous == &self.build_contract(intent)
                    || self.retains_application(intent, history, previous)
            })
    }

    // An application can first exercise tools or images after the service
    // committed. Restore only the preference for that same capable build.
    // The new binding still requires review, a trial and its own evidence.
    fn retains_application(
        &self,
        intent: &Intent,
        history: &distribution::History,
        previous: &str,
    ) -> bool {
        let Some(original) = history.build_features.as_ref() else {
            return false;
        };
        let required = &intent.required_features;
        if !history.integrated
            || !history.build_application_used
            || history.last_model.as_deref() != Some(&self.model_id)
            || intent.model_id != history.last_model
            || (intent.origins.get("requiredFeatures").map(String::as_str) != Some("auto")
                && !history
                    .last_requested_features
                    .as_ref()
                    .is_some_and(|requested| {
                        requested
                            .iter()
                            .all(|f| original.contains(f) && required.contains(f))
                    }))
            || original.len() >= required.len()
            || !original.iter().all(|f| required.contains(f))
            || !history.last_features.iter().all(|f| required.contains(f))
            || self.plan["status"] != "estimated" && !placement::reviewed_partial(self, &self.plan)
        {
            return false;
        }
        self.meets_additions(required, original, history)
            && previous == self.contract_for(intent, original)
    }

    fn meets_additions(
        &self,
        required: &[String],
        original: &[String],
        history: &distribution::History,
    ) -> bool {
        let declared = self.plan["features"].as_array();
        required.iter().filter(|f| !original.contains(f)).all(|f| {
            history.last_features.contains(f)
                && match f.as_str() {
                    "tools" | "structured" => {
                        declared.map_or(!self.component, |list| list.iter().any(|x| x == f))
                    }
                    "vision" => placement::vision(&self.plan),
                    _ => false,
                }
        })
    }

    pub(super) fn rechecks_prior(
        &self,
        intent: &Intent,
        history: &distribution::History,
        prior: &RecoveryProbe,
    ) -> bool {
        self.matches_probe(intent, history, prior)
            && distribution::ensure_fetch().is_ok()
            && distribution::check_components(&prior.identities).is_ok()
            && super::supports_recorded_features(
                &self.key,
                self.cc,
                intent.ctx_tokens,
                &intent.required_features,
            )
    }

    fn matches_probe(
        &self,
        intent: &Intent,
        history: &distribution::History,
        prior: &RecoveryProbe,
    ) -> bool {
        let required = &intent.required_features;
        history.integrated
            && history.application_used
            && intent.model_id.as_ref() == Some(&self.model_id)
            && intent.model_id == history.last_model
            && intent.quant.as_ref() == Some(&self.quant)
            && Some(intent.api_port) == history.last_port
            && Some(!intent.api_token.is_empty()) == history.last_auth_required
            && required.len() == history.last_features.len()
            && history.last_features.iter().all(|f| required.contains(f))
            && prior.original.len() < required.len()
            && prior.original.iter().all(|f| required.contains(f))
            && !history.failed.contains(&prior.binding)
            && !self.failed(intent, history)
            && (self.plan["status"] == "estimated" || placement::reviewed_partial(self, &self.plan))
            && self.meets_additions(required, &prior.original, history)
            // Reconstruct the actual prior binding, including its layout.
            // Only the newly observed feature requirements may differ.
            && prior.contract == self.contract_for(intent, &prior.original)
            && prior.binding == self.identity_for(intent, &self.plan, &prior.original)
            && prior.binding != self.binding_digest
            && self.binding_digest == self.identity(intent, &self.plan)
    }

    fn identity(&self, intent: &Intent, row: &Value) -> String {
        self.identity_for(intent, row, &intent.required_features)
    }

    fn identity_for(&self, intent: &Intent, row: &Value, required: &[String]) -> String {
        self.identity_on(intent, row, required, &self.device_digest)
    }

    pub(super) fn failure_scope(&self, intent: &Intent) -> Option<FailureScope> {
        self.failure_scope_for(intent, &intent.required_features)
    }

    fn failure_scope_for(&self, intent: &Intent, required: &[String]) -> Option<FailureScope> {
        let device = self.failure_device.as_ref()?;
        let mut row = self.plan.clone();
        // The v2 receipts may embed the exact fingerprint. V1 configuration
        // stays exact, but its placement also hashes Linux MemTotal. Reuse
        // the actual, verified layout fields in identity_on for this veto.
        if self.component && row["deviceFingerprint"] == self.device_digest {
            row["configurationSha256"] = Value::Null;
        }
        row["placementSha256"] = Value::Null;
        let identity = self.identity_on(intent, &row, required, &device.machine);
        Some(FailureScope {
            sha256: digest(json!([
                "linux-failure-v1", identity, self.program_digest, intent.api_port,
                !intent.api_token.is_empty(), row["effectiveContext"], row["effectiveQuant"],
                row["effectiveParameters"], row["packageSha256"]
            ])),
            ram_total: device.ram_total,
        })
    }

    pub(super) fn failed(&self, intent: &Intent, history: &distribution::History) -> bool {
        history.failed.contains(&self.binding_digest)
            || (!history.failed_scopes.is_empty()
                && history.blocks_drift(self.failure_scope(intent).as_ref()))
            || (intent.origins.get("requiredFeatures").map(String::as_str) == Some("auto")
                && intent.model_id.as_ref() == Some(&self.model_id)
                && intent.model_id == history.last_model
                && history.learned_failures.iter().any(|old| {
                    // Only the exact union inherited from application use.
                    // Never treat an explicit change as the old request.
                    if intent.required_features != old.effective
                        || !history.failed.contains(&old.binding)
                    {
                        return false;
                    }
                    (old.contract == self.contract_for(intent, &old.original)
                        && old.binding == self.identity_for(intent, &self.plan, &old.original))
                        || old.scope.as_ref().is_some_and(|scope| {
                            self.failure_scope_for(intent, &old.original)
                                .is_some_and(|current| scope.boot_drift(&current))
                        })
                }))
    }

    fn identity_on(
        &self,
        intent: &Intent,
        row: &Value,
        required: &[String],
        device: &str,
    ) -> String {
        // V1 partial fits sometimes lack a placement receipt. Include the
        // known layout for history, but never synthesize performance evidence.
        let layout = if sha(&row["placementSha256"]) {
            row["placementSha256"].clone()
        } else {
            json!([
                row["gpuBytes"],
                row["ramBytes"],
                row["ssdBytes"],
                row["cpuWork"],
                row["tableDiskBytes"],
                row["expertDiskBytes"],
                row["expertGpuBytes"],
                row["expertTotalBytes"],
                row["hybrid"],
                row["diskOffload"]
            ])
        };
        digest(json!([
            "selection-v1",
            device,
            self.runtime_digest,
            self.key,
            self.model_id,
            self.quant,
            self.weights_digest,
            self.assets,
            intent.ctx_tokens,
            intent.max_vram_mb,
            intent.max_ram_mb,
            intent.max_decode,
            required,
            self.cc,
            row["targetId"],
            row["kind"],
            row["threads"],
            row["features"],
            row["vision"],
            row["limitsEnforced"],
            row["buildSha256"],
            row["configurationSha256"],
            layout
        ]))
    }
}

fn exact_intent(intent: &Intent, model: &str, quant: &str) -> bool {
    intent.model_id.as_deref().map_or(true, |v| v == model)
        && intent.quant.as_deref().map_or(true, |v| v == quant)
}

/// A group is one invocation of the model planner and its approved extensions.
/// Use catalog order here. Iterating the models HashMap would shuffle peers.
fn groups(
    data: &Catalog,
    intent: &Intent,
    snapshot: &Value,
    cc: u32,
    target: &str,
    rejected: &mut Vec<(String, String)>,
) -> Result<Vec<(String, Vec<usize>)>, String> {
    let mut ordered: Vec<(String, Vec<usize>)> = Vec::new();
    let mut supported = false;
    let mut context_mismatch = false;
    let mut missing_feature = false;
    let mut limits = false;
    for (idx, profile) in data.profiles.iter().enumerate() {
        if !super::device_matches(profile, cc, snapshot, target) {
            let why = if let Some(extension) = super::extension_v2(data, profile) {
                match extension.binding(snapshot, target).err() {
                    Some("AMBIGUOUS_DEVICE") => "AMBIGUOUS_DEVICE",
                    Some("DRIVER_TOO_OLD") => "DRIVER_TOO_OLD",
                    _ => "UNSUPPORTED_DEVICE",
                }
            } else {
                super::legacy_device_rejection(snapshot)
            };
            rejected.push((profile.key.clone(), why.into()));
            continue;
        }
        supported = true;
        let id = &data.models[&profile.family].id;
        if !exact_intent(intent, id, &profile.quant) {
            rejected.push((profile.key.clone(), "INTENT_MISMATCH".into()));
            continue;
        }
        if !super::supports_intent(profile, snapshot, intent.ctx_tokens, &[]) {
            context_mismatch = true;
            rejected.push((profile.key.clone(), "CONTEXT_MISMATCH".into()));
            continue;
        }
        if !super::supports_intent(
            profile,
            snapshot,
            intent.ctx_tokens,
            &intent.required_features,
        ) {
            missing_feature = true;
            rejected.push((profile.key.clone(), "FEATURE_UNAVAILABLE".into()));
            continue;
        }
        if (intent.max_ram_mb != 0 || intent.max_vram_mb != 0) && !super::supports_limits(profile) {
            rejected.push((profile.key.clone(), "RESOURCE_LIMIT_UNSUPPORTED".into()));
            limits = true;
            continue;
        }
        if let Some((_, list)) = ordered.iter_mut().find(|(model, _)| model == id) {
            list.push(idx);
        } else {
            ordered.push((id.clone(), vec![idx]));
        }
    }
    if ordered.is_empty() {
        return Err(if limits {
            "RESOURCE_LIMIT_UNSUPPORTED"
        } else if missing_feature {
            "FEATURE_UNAVAILABLE"
        } else if context_mismatch {
            "CONTEXT_MISMATCH"
        } else if supported {
            EMPTY
        } else {
            super::device_rejection(snapshot)
        }
        .into());
    }
    Ok(ordered)
}

fn authorization(p: &Profile, model: &str, ctx: u32, cc: u32) -> Result<(), String> {
    // Historical build IDs deliberately omit unrelated programs. Actual
    // authorization includes the index, view, shared libraries, manifest and
    // every asset, even when a file is available in the local cache.
    let selection = super::ComponentSelection {
        package_key: p.key.clone(),
        model_id: model.to_owned(),
        quant: p.quant.clone(),
        ctx,
        cc,
    };
    distribution::check_components(&selection.pin()?.digests)
        .map_err(|_| "DISTRIBUTION_REVOKED".into())
}

// Only fixed host codes may leave the selector as persistent diagnostics.
// Even a syntactically valid planner reason can encode private information.
fn rejection_code(reason: &str) -> &'static str {
    match reason {
        "INTENT_MISMATCH" | "MODEL_MISMATCH" => "INTENT_MISMATCH",
        "UNSUPPORTED_DEVICE" | "DEVICE_MISMATCH" | "DEVICE_UNSUPPORTED" => "UNSUPPORTED_DEVICE",
        "AMBIGUOUS_DEVICE" => "AMBIGUOUS_DEVICE",
        "DRIVER_TOO_OLD" => "DRIVER_TOO_OLD",
        "DISK_SPACE" => "DISK_SPACE",
        "DISK_UNAVAILABLE" => "DISK_UNAVAILABLE",
        "CONTEXT_MISMATCH" | "CONTEXT_UNSUPPORTED" => "CONTEXT_MISMATCH",
        "FEATURE_UNAVAILABLE" => "FEATURE_UNAVAILABLE",
        "RESOURCE_LIMIT_UNSUPPORTED" | "RESOURCE_CAP_UNSUPPORTED" | "CAP_UNSUPPORTED" => {
            "RESOURCE_LIMIT_UNSUPPORTED"
        }
        "DISTRIBUTION_REVOKED" => "DISTRIBUTION_REVOKED",
        "COMPONENT_UNAVAILABLE" | "COMPONENT_MISSING" => "COMPONENT_UNAVAILABLE",
        "COMPONENT_REVIEW" | "PLAN_MISMATCH" | "MUSE_PLAN_MISMATCH" | "DEEPSEEK_PLAN_MISMATCH" => {
            "COMPONENT_REVIEW"
        }
        "PLAN_UNAVAILABLE" | "PLAN_TIMEOUT" => "PLAN_UNAVAILABLE",
        "UNSUPPORTED_PROFILE" | "UNSUPPORTED_BUILD" | "FLASH_REPACK_REQUIRED" | EMPTY => EMPTY,
        "PRECISION_MISMATCH" => "PRECISION_MISMATCH",
        "RESOURCE_LIMIT" => "RESOURCE_LIMIT",
        "RESOURCE_INSUFFICIENT" | "RESOURCE_SNAPSHOT_CONFLICT" => "RESOURCE_INSUFFICIENT",
        "WEIGHTS_INCOMPLETE" | "WEIGHTS_REQUIRED" => "WEIGHTS_INCOMPLETE",
        "LOCAL_RUNTIME_MISSING" => "LOCAL_RUNTIME_MISSING",
        "PREVIOUS_FAILURE" => "PREVIOUS_FAILURE",
        _ => INVALID,
    }
}

fn allowed_keys(
    data: &Catalog,
    indexes: &[usize],
    rejected: &mut Vec<(String, String)>,
    mut authorize: impl FnMut(&Profile) -> Result<(), String>,
) -> Result<BTreeSet<String>, String> {
    let mut keys = BTreeSet::new();
    let mut last_error = EMPTY.to_owned();
    for &index in indexes {
        let profile = &data.profiles[index];
        match authorize(profile) {
            Ok(()) => {
                keys.insert(profile.key.clone());
            }
            Err(error) => {
                rejected.push((profile.key.clone(), rejection_code(&error).into()));
                last_error = error;
            }
        }
    }
    if keys.is_empty() {
        return Err(last_error);
    }
    Ok(keys)
}

fn check_generation(
    latest: &std::sync::atomic::AtomicU64,
    revision: u64,
    cancelled: &AtomicBool,
) -> Result<(), String> {
    if cancelled.load(Ordering::Acquire) {
        // Never cancel a successor that has already acquired its own generation.
        let _ = latest.compare_exchange(
            revision,
            revision.wrapping_add(1),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        return Err("SELECTION_CANCELLED".into());
    }
    if latest.load(Ordering::Acquire) != revision {
        return Err(CHANGED.into());
    }
    Ok(())
}

// Request cancellation while an actual planner is running. The caller waits
// for its child to exit before returning the grant or starting another plan.
async fn wait_for_group<T>(
    latest: &std::sync::atomic::AtomicU64,
    revision: u64,
    current: &impl Fn() -> Result<(), String>,
    run: impl std::future::Future<Output = T>,
) -> Result<T, String> {
    current()?;
    let mut run = std::pin::pin!(run);
    loop {
        match tokio::time::timeout(std::time::Duration::from_millis(50), run.as_mut()).await {
            Ok(result) => {
                current()?;
                return Ok(result);
            }
            Err(_) => {
                if let Err(error) = current() {
                    let _ = latest.compare_exchange(
                        revision,
                        revision.wrapping_add(1),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                    let _ = run.await;
                    return Err(error);
                }
            }
        }
    }
}

/// One revision, inventory and catalog per batch. Do not split this into a
/// Promise.all of independent local_preflight calls. They cancel each other.
#[allow(clippy::too_many_arguments)]
pub(super) async fn batch(
    app: &AppHandle,
    intent: &Intent,
    catalog_id: &str,
    snapshot: &Value,
    local_only: bool,
    cancelled: &AtomicBool,
    revision: u64,
    rejected: &mut Vec<(String, String)>,
) -> Result<Vec<Choice>, String> {
    super::validate_limits(intent.ctx_tokens, intent.max_vram_mb, intent.max_ram_mb)?;
    distribution::check(Some(catalog_id))?;
    check_generation(&LATEST_PLAN, revision, cancelled)?;
    let data = super::catalog();
    let cc = snapshot["cc_major"]
        .as_u64()
        .unwrap_or(0)
        .checked_mul(10)
        .and_then(|n| n.checked_add(snapshot["cc_minor"].as_u64().unwrap_or(0)))
        .and_then(|n| u32::try_from(n).ok())
        .ok_or(DEVICE)?;
    let groups = groups(
        &data,
        intent,
        snapshot,
        cc,
        &super::runtime_target(),
        rejected,
    )?;
    let device_digest = device_digest(snapshot);
    let failure_device = linux_family().and_then(|family| failure_device(snapshot, &family));
    let current = || {
        check_generation(&LATEST_PLAN, revision, cancelled)?;
        distribution::check(Some(catalog_id))
    };
    let mut choices = Vec::new();
    let mut unavailable = EMPTY.to_owned();
    for (model_id, indexes) in groups {
        current()?;
        let authorize = |p: &Profile| authorization(p, &model_id, intent.ctx_tokens, cc);
        let allowed = match allowed_keys(&data, &indexes, rejected, authorize) {
            Ok(keys) => keys,
            Err(reason) => {
                unavailable = reason;
                continue;
            }
        };
        let run = super::preflight_with_snapshot(
            app.clone(),
            model_id.clone(),
            Some(intent.model_dir.clone()),
            Some(catalog_id.into()),
            intent.quant.clone().unwrap_or_default(),
            intent.ctx_tokens,
            intent.max_vram_mb,
            intent.max_ram_mb,
            None,
            local_only,
            snapshot.clone(),
            revision,
            &allowed,
        );
        let result = wait_for_group(&LATEST_PLAN, revision, &current, run).await?;
        let rows = match result {
            Ok(Value::Array(rows)) => rows,
            Ok(_) => return Err(INVALID.into()),
            Err(error)
                if matches!(
                    error.as_str(),
                    "PLAN_UNAVAILABLE" | "COMPONENT_REVIEW" | "DISTRIBUTION_REVOKED" | EMPTY
                ) =>
            {
                for key in &allowed {
                    rejected.push((key.clone(), rejection_code(&error).into()));
                }
                unavailable = error;
                continue;
            }
            Err(error) => return Err(error),
        };
        let mut seen = HashSet::new();
        for mut row in rows {
            let key = row["key"].as_str().ok_or(INVALID)?;
            if !allowed.contains(key) {
                continue;
            }
            let Some(&order) = indexes.iter().find(|&&idx| data.profiles[idx].key == key) else {
                // The v1 adapter can enumerate more profiles than the host
                // requested (for example a text-only sibling). Ignore them.
                continue;
            };
            let p = &data.profiles[order];
            if !seen.insert(order) {
                return Err("AMBIGUOUS_PACKAGE".into());
            }
            let (weights_digest, weight_bytes, assets) = weight_identity(&data, p);
            let (runtime_digest, program_digest) = if row["status"] == "blocked" {
                (String::new(), String::new())
            } else {
                // Revocation can arrive while this group is being planned.
                // Skip a revoked sibling. A changed catalog invalidates all
                // of the proposals through the generation check.
                match authorize(p).and_then(|()| runtime_identity(p, cc, order)) {
                    Ok(identity) => identity,
                    Err(error) => {
                        current()?;
                        rejected.push((p.key.clone(), rejection_code(&error).into()));
                        unavailable = error;
                        continue;
                    }
                }
            };
            let mut choice = Choice {
                key: p.key.clone(),
                model_id: model_id.clone(),
                quant: p.quant.clone(),
                cc,
                plan: Value::Null,
                basis: String::new(),
                replacement: false,
                service_contender: false,
                requires_gain: false,
                weights_digest,
                binding_digest: String::new(),
                runtime_digest,
                program_digest,
                device_digest: device_digest.clone(),
                failure_device: failure_device.clone(),
                fixed_builds: super::extension_v2(&data, p)
                    .map(|x| x.fixed_builds.clone())
                    .unwrap_or_default(),
                family: p.adapter_family.as_ref().unwrap_or(&p.family).clone(),
                engine: p.engine.clone(),
                assets,
                weight_bytes,
                component: p.component.is_some(),
                custom_profile: p.parameters.is_some() || p.adapter_family.is_some(),
                reviewed_build: row["buildSha256"].as_str().map(str::to_owned),
                supports_limits: super::supports_limits(p),
                order,
                tier: p.default_gib,
            };
            if let Err(reason) = placement::normalize(&choice, intent, snapshot, &mut row) {
                if reason != INVALID {
                    return Err(reason);
                }
                // Do not let malformed metadata in one planner suppress an
                // independent reviewed alternative, or leak its raw response.
                row = json!({"key":p.key,"reason":INVALID,"status":"blocked",
                    "gpuBytes":null,"ramBytes":null,"effectiveContext":null});
            }
            choice.binding_digest = choice.identity(intent, &row);
            choice.plan = row;
            choices.push(choice);
        }
        for &idx in &indexes {
            let key = &data.profiles[idx].key;
            if allowed.contains(key) && !seen.contains(&idx) {
                rejected.push((key.clone(), "PLAN_UNAVAILABLE".into()));
            }
        }
    }
    current()?;
    if choices.is_empty() {
        return Err(unavailable);
    }
    Ok(choices)
}

/// Rebuild the exact identity after acquiring the selected planner. An absent
/// fingerprint may be filled in here. A changed known target is never a match.
pub(super) fn recheck(
    choice: &mut Choice,
    intent: &Intent,
    snapshot: &Value,
    mut plan: Value,
) -> Result<(), String> {
    if choice.device_digest != device_digest(snapshot) {
        return Err(DEVICE.into());
    }
    if !exact_intent(intent, &choice.model_id, &choice.quant)
        || choice.identity(intent, &choice.plan) != choice.binding_digest
        || plan["key"] != choice.key
    {
        return Err(CHANGED.into());
    }
    placement::normalize(choice, intent, snapshot, &mut plan)?;
    // Refusals and failed metadata requests can omit build and target
    // receipts. They must remain refusals without cancelling other choices.
    if plan["status"] == "blocked" {
        return Err(plan["reason"].as_str().unwrap_or(EMPTY).into());
    }
    if plan["reason"] == "COMPONENT_PENDING" {
        return Err("COMPONENT_REVIEW".into());
    }
    if plan["status"] != "estimated" && !placement::reviewed_partial(choice, &plan) {
        return Err(plan["reason"].as_str().unwrap_or("PLAN_UNAVAILABLE").into());
    }
    if !choice.plan["targetId"].is_null() && choice.plan["targetId"] != plan["targetId"] {
        return Err(DEVICE.into());
    }
    // The bundled Strata fit can lose its optional timing receipt when
    // placement changes. Its reviewed program is still pinned independently.
    let partial = placement::reviewed_partial(choice, &plan) && plan["buildSha256"].is_null();
    if !partial
        && choice
            .reviewed_build
            .as_deref()
            .is_some_and(|sha| plan["buildSha256"] != sha)
    {
        return Err("COMPONENT_REVIEW".into());
    }
    if intent.required_features.iter().any(|f| f == "vision") && !placement::vision(&plan) {
        return Err("FEATURE_UNAVAILABLE".into());
    }
    let fingerprint = choice.identity(intent, &plan);
    if choice.binding_digest != fingerprint {
        choice.basis = "heuristic:rechecked".into();
    }
    if choice.reviewed_build.is_none() {
        choice.reviewed_build = plan["buildSha256"].as_str().map(str::to_owned);
    }
    choice.binding_digest = fingerprint;
    choice.plan = plan;
    Ok(())
}

fn bundled_evidence() -> &'static Value {
    static DATA: OnceLock<Value> = OnceLock::new();
    DATA.get_or_init(|| {
        let mut data: Value =
            serde_json::from_str(include_str!("../../../local-engine/performance.json"))
                .expect("bundled performance evidence");
        data["reference"] =
            serde_json::from_str(include_str!("../../../src/runtimeReference.json"))
                .expect("bundled allocation references");
        data
    })
}

/// Validate both the pre-transfer and full-package reviews. A successful
/// estimate alone cannot enforce a memory cap. A program must declare and
/// acknowledge that ability in the signed host contract.
pub(super) fn runnable(
    choice: &Choice,
    intent: &Intent,
    snapshot: &Value,
    full: bool,
) -> Result<(), String> {
    if choice.device_digest != device_digest(snapshot) {
        return Err(DEVICE.into());
    }
    if !exact_intent(intent, &choice.model_id, &choice.quant)
        || choice.binding_digest != choice.identity(intent, &choice.plan)
    {
        return Err(CHANGED.into());
    }
    let mut plan = choice.plan.clone();
    placement::normalize(choice, intent, snapshot, &mut plan)?;
    if plan["status"] == "blocked" {
        return Err(plan["reason"].as_str().unwrap_or(EMPTY).into());
    }
    if plan["status"] != "estimated" && !placement::reviewed_partial(choice, &plan) {
        return Err(plan["reason"].as_str().unwrap_or("PLAN_UNAVAILABLE").into());
    }
    if full && plan["installed"] != true {
        return Err("WEIGHTS_INCOMPLETE".into());
    }
    if intent.required_features.iter().any(|f| f == "vision") && !placement::vision(&plan) {
        return Err("FEATURE_UNAVAILABLE".into());
    }
    if plan["effectiveContext"] != intent.ctx_tokens {
        return Err("CONTEXT_MISMATCH".into());
    }
    let capped = intent.max_vram_mb != 0 || intent.max_ram_mb != 0;
    if capped
        && (!choice.supports_limits
            || plan["status"] != "estimated"
            || plan["limitsEnforced"] != true
            || plan["maxRamMb"] != intent.max_ram_mb
            || plan["maxVramMb"] != intent.max_vram_mb)
    {
        return Err("RESOURCE_LIMIT_UNSUPPORTED".into());
    }
    Ok(())
}

/// Return every eligible fallback, keeping its original certainty and plan.
/// The caller budgets attempts and new weight sets across the whole job.
pub(super) fn rank(
    intent: &Intent,
    snapshot: &Value,
    choices: Vec<Choice>,
    facts: &HashMap<String, Facts>,
    evidence: &Value,
) -> Result<Decision, String> {
    let evidence = if evidence.is_null() {
        bundled_evidence()
    } else {
        evidence
    };
    let mut rejected = Vec::new();
    let mut pool = Vec::new();
    let mut seen = HashSet::new();
    let device = device_digest(snapshot);
    for mut c in choices {
        if !seen.insert(c.key.clone()) {
            return Err("AMBIGUOUS_PACKAGE".into());
        }
        if device != c.device_digest {
            return Err(DEVICE.into());
        }
        let mut plan = c.plan.take();
        placement::normalize(&c, intent, snapshot, &mut plan)?;
        c.plan = plan;
        let history = facts.get(&c.key).cloned().unwrap_or_default();
        let reason = if !exact_intent(intent, &c.model_id, &c.quant) {
            Some("INTENT_MISMATCH")
        } else if c.plan["status"] == "blocked" {
            Some(c.plan["reason"].as_str().unwrap_or(EMPTY))
        } else if c.binding_digest != c.identity(intent, &c.plan) {
            return Err(CHANGED.into());
        } else if history.failed {
            Some("PREVIOUS_FAILURE")
        } else {
            None
        };
        if let Some(reason) = reason {
            rejected.push((c.key, rejection_code(reason).into()));
        } else {
            pool.push(placement::Candidate::new(
                c,
                history,
                intent,
                snapshot,
                &evidence["reference"],
            ));
        }
    }
    let mut omissions = evidence::Omissions::default();
    let choices = placement::order(pool, intent, snapshot, evidence, &mut omissions);
    Ok(Decision {
        choices,
        rejected,
        evidence_rejected: omissions.into_rows(),
    })
}
