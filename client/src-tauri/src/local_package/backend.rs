//! The runtime signer describes devices, the model signer selects profiles,
//! and only the local host can join those permissions to a fresh inventory.
//! v1 stays on its original adapter protocol. v2 never needs a CUDA number.
use super::{identifier, supported_context, Profile};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

const MISMATCH: &str = "UNSUPPORTED_DEVICE";
const REVIEW: &str = "COMPONENT_REVIEW";
const FEATURES: [&str; 3] = ["text", "tools", "vision"];
const ISA: [&str; 7] = ["sse2", "avx", "avx2", "fma", "avx512f", "neon", "dotprod"];

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Extension {
    pub(super) api: u32,
    pub(super) engine: String,
    #[serde(default)]
    pub(super) cc: Vec<u32>,
    pub(super) program_sha256: String,
    pub(super) shared: Option<String>,
    device: Option<DeviceRule>,
    #[serde(default)]
    features: Vec<String>,
    #[serde(default)]
    contexts: Vec<u32>,
    #[serde(default)]
    pub(super) enforces_limits: bool,
    #[serde(default)]
    pub(super) fixed_builds: Vec<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DeviceRule {
    kind: String,
    api: String,
    abi: String,
    isa: Vec<String>,
    vendor: Option<String>,
    architectures: Option<Vec<String>>,
    min_driver: Option<String>,
    #[serde(default)]
    min_memory_bytes: u64,
}

fn distinct<T: Ord>(values: &[T]) -> bool {
    values.iter().collect::<BTreeSet<_>>().len() == values.len()
}

fn digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn slug(s: &str, extra: &[u8]) -> bool {
    (1..=40).contains(&s.len())
        && s.as_bytes()[0].is_ascii_lowercase()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || extra.contains(&b))
}

fn driver(s: &str) -> Option<[u32; 4]> {
    let mut version = [0; 4];
    for (i, field) in s.split('.').enumerate() {
        if !(1..=5).contains(&field.len()) || !field.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        *version.get_mut(i)? = field.parse().ok()?;
    }
    Some(version)
}

// An unknown build may still run a backend whose ProductVersion floor is
// met. It cannot establish that two measured Metal environments are equal.
pub(super) fn metal_evidence_known(snapshot: &Value) -> bool {
    if snapshot["os"] != "macos" {
        return true;
    }
    let inventory = &snapshot["inventory"];
    let metal = inventory["devices"]
        .as_array()
        .and_then(|devices| devices.iter().find(|d| d["api"] == "metal"));
    if snapshot["gpu_vendor"] != "apple" && metal.is_none() {
        return true;
    }
    inventory["metalBuildKnown"] == true
        && snapshot["driver_version"]
            .as_str()
            .and_then(driver)
            .is_some()
        && metal.is_some_and(|d| d["driver"] == snapshot["driver_version"])
}

impl DeviceRule {
    fn valid(&self, target: &str, raw: &Value) -> bool {
        let (os, arch) = match target.split_once('-') {
            Some((os, arch @ ("x64" | "arm64"))) => (os, arch),
            _ => return false,
        };
        if !matches!(
            (os, self.abi.as_str()),
            ("linux", "gnu" | "musl") | ("windows", "gnu" | "msvc") | ("macos", "darwin")
        ) || self.min_memory_bytes > (1u64 << 53) - 1
            || !distinct(&self.isa)
            || self.isa.iter().any(|key| {
                !ISA.contains(&key.as_str())
                    || (matches!(key.as_str(), "neon" | "dotprod") != (arch == "arm64"))
            })
        {
            return false;
        }
        if self.kind == "cpu" || self.api == "cpu" {
            return self.kind == "cpu"
                && self.api == "cpu"
                && ["vendor", "architectures", "minDriver"]
                    .iter()
                    .all(|k| raw.get(k).is_none());
        }
        let Some(architectures) = self.architectures.as_ref() else {
            return false;
        };
        let vendor = self.vendor.as_deref();
        if !matches!(self.kind.as_str(), "discrete" | "integrated" | "unified")
            || !matches!(vendor, Some("nvidia" | "apple" | "amd" | "intel"))
            || !(1..=32).contains(&architectures.len())
            || !distinct(architectures)
            || architectures.iter().any(|a| {
                !(1..=40).contains(&a.len())
                    || !a.as_bytes()[0].is_ascii_alphanumeric()
                    || !a.bytes().all(|b| {
                        b.is_ascii_lowercase() || b.is_ascii_digit() || b"_.-".contains(&b)
                    })
            })
            || (raw.get("minDriver").is_some()
                && self.min_driver.as_deref().and_then(driver).is_none())
        {
            return false;
        }
        match self.api.as_str() {
            "cuda" => {
                vendor == Some("nvidia")
                    && matches!(os, "windows" | "linux")
                    && architectures.iter().all(|s| {
                        s.strip_prefix("sm_").is_some_and(|n| {
                            (2..=3).contains(&n.len()) && n.bytes().all(|c| c.is_ascii_digit())
                        })
                    })
            }
            "metal" => vendor == Some("apple") && os == "macos" && self.kind == "unified",
            "hip" | "sycl" | "vulkan" => true,
            _ => false,
        }
    }
}

impl Extension {
    pub(super) fn valid(&self, name: &str, raw: &Value, target: &str) -> bool {
        if !identifier(name)
            || !name.strip_prefix("ext_").is_some_and(|id| slug(id, b"_"))
            || !digest(&self.program_sha256)
        {
            return false;
        }
        if self.api == 1 {
            // A protocol upgrade cannot arrive as optional fields on an old descriptor.
            return raw.as_object().is_some_and(|obj| obj.len() == 5)
                && !self.cc.is_empty()
                && distinct(&self.cc)
                && matches!(self.engine.as_str(), "basalt" | "strata")
                && self.cc.iter().all(|n| match (target, *n) {
                    ("macos-arm64", 0) => self.shared.as_deref() == Some("metal"),
                    ("macos-arm64", _) => false,
                    (_, 60 | 61 | 70) => self.shared.as_deref() == Some("cuda12"),
                    (_, 75..=999) => self.shared.as_deref() == Some("cuda13"),
                    _ => false,
                });
        }
        self.api == 2
            && raw.get("cc").is_none()
            && raw.get("shared").is_some()
            && slug(&self.engine, b"_-")
            && self.fixed_builds.len() <= 32
            && distinct(&self.fixed_builds)
            && self
                .fixed_builds
                .iter()
                .all(|s| digest(s) && s != &self.program_sha256)
            && self.device.as_ref().is_some_and(|rule| {
                rule.valid(target, &raw["device"])
                    && match self.shared.as_deref() {
                        None => true,
                        Some(_) if rule.kind == "cpu" => false,
                        Some("cuda12" | "cuda13") => rule.api == "cuda",
                        Some("metal") => rule.api == "metal",
                        Some(s) => s.strip_prefix("common_").is_some_and(|id| slug(id, b"_")),
                    }
            })
            && distinct(&self.features)
            && self.features.iter().any(|f| f == "text")
            && self.features.iter().all(|f| FEATURES.contains(&f.as_str()))
            && !self.contexts.is_empty()
            && distinct(&self.contexts)
            && self.contexts.iter().all(|n| supported_context((*n).into()))
    }

    pub(super) fn permits(&self, p: &Profile) -> bool {
        if self.engine != p.engine {
            return false;
        }
        if self.api == 1 {
            return p.features.is_empty();
        }
        self.device
            .as_ref()
            .is_some_and(|d| p.devices.len() == 1 && p.devices[0] == d.kind)
            && distinct(&p.contexts)
            && p.contexts.iter().all(|ctx| self.contexts.contains(ctx))
            && distinct(&p.features)
            && p.features.iter().all(|f| self.features.contains(f))
    }

    /// Return one exact target only. A second match would require a new
    /// per-target selection identity, not implicit ordering by probe arrival.
    pub(super) fn binding(&self, snapshot: &Value, target: &str) -> Result<Binding, &'static str> {
        let rule = self.device.as_ref().ok_or(MISMATCH)?;
        let devices = checked_inventory(snapshot, target)?;
        if devices.abi != rule.abi
            || !rule
                .isa
                .iter()
                .all(|key| devices.isa.iter().any(|value| value == key))
        {
            return Err(MISMATCH);
        }
        let mut found = None;
        let mut reason = MISMATCH;
        for d in devices.targets {
            if rule.kind != d.kind || rule.api != d.api || d.memory_bytes < rule.min_memory_bytes {
                continue;
            }
            if d.kind == "cpu" {
                if d.architecture != devices.arch
                    || d.memory_pool != "host"
                    || snapshot["ram_total"] != d.memory_bytes
                    || snapshot["ram_usable"] != d.usable_bytes
                {
                    return Err(MISMATCH);
                }
            } else {
                if rule.vendor.as_deref() != Some(d.vendor.as_str())
                    || !rule
                        .architectures
                        .as_ref()
                        .is_some_and(|v| v.contains(&d.architecture))
                {
                    continue;
                }
                // A shared aperture can address more memory than the host
                // physically owns. It cannot satisfy a physical RAM floor.
                if !slug(&d.memory_pool, b"_-")
                    || (d.kind == "unified" && d.memory_pool != "host")
                    || (d.kind == "discrete" && d.memory_pool == "host")
                    || (d.memory_pool == "host"
                        && (d.memory_bytes > snapshot["ram_total"].as_u64().unwrap_or(0)
                            || d.usable_bytes > snapshot["ram_usable"].as_u64().unwrap_or(0)))
                {
                    return Err(MISMATCH);
                }
                if let Some(floor) = &rule.min_driver {
                    if driver(&d.driver) < driver(floor) {
                        reason = "DRIVER_TOO_OLD";
                        continue;
                    }
                }
            }
            if found.is_some() {
                return Err("AMBIGUOUS_DEVICE");
            }
            found = Some(Binding {
                target: d,
                fingerprint: devices.fingerprint.to_owned(),
            });
        }
        found.ok_or(reason)
    }
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Target {
    target_id: String,
    kind: String,
    api: String,
    vendor: String,
    architecture: String,
    driver: String,
    memory_pool: String,
    memory_bytes: u64,
    usable_bytes: u64,
}

struct CheckedInventory<'a> {
    abi: &'a str,
    arch: &'a str,
    isa: &'a [Value],
    fingerprint: &'a str,
    targets: Vec<Target>,
}

fn checked_inventory<'a>(
    snapshot: &'a Value,
    runtime: &str,
) -> Result<CheckedInventory<'a>, &'static str> {
    let inventory = &snapshot["inventory"];
    let fingerprint = inventory["fingerprint"]
        .as_str()
        .filter(|s| digest(s))
        .ok_or(MISMATCH)?;
    let (os, target_arch) = runtime.split_once('-').ok_or(MISMATCH)?;
    let arch = inventory["arch"].as_str().ok_or(MISMATCH)?;
    let abi = inventory["abi"].as_str().ok_or(MISMATCH)?;
    let isa = inventory["isa"].as_array().ok_or(MISMATCH)?;
    let mut features = BTreeSet::new();
    if inventory["schema"] != 2
        || arch != target_arch
        || !matches!(arch, "x64" | "arm64")
        || !matches!(
            (os, abi),
            ("linux", "gnu" | "musl") | ("windows", "gnu" | "msvc") | ("macos", "darwin")
        )
        || snapshot["os"] != os
        || snapshot["runtime_target"] != runtime
        || !snapshot["cpu_count"]
            .as_u64()
            .is_some_and(|n| (1..=u64::from(u32::MAX)).contains(&n))
        || !snapshot["ram_total"]
            .as_u64()
            .is_some_and(|n| (1..(1u64 << 53)).contains(&n))
        || snapshot["ram_usable"]
            .as_u64()
            .map_or(true, |n| n > snapshot["ram_total"].as_u64().unwrap_or(0))
        || !isa.iter().all(|v| {
            v.as_str().is_some_and(|s| {
                ISA.contains(&s)
                    && matches!(s, "neon" | "dotprod") == (arch == "arm64")
                    && features.insert(s)
            })
        })
    {
        return Err(MISMATCH);
    }
    let mut ids = BTreeSet::new();
    let mut targets = Vec::new();
    for raw in inventory["devices"].as_array().ok_or(MISMATCH)? {
        let d: Target = serde_json::from_value(raw.clone()).map_err(|_| MISMATCH)?;
        if !slug(&d.target_id, b"_-")
            || !ids.insert(d.target_id.clone())
            || !(1..(1u64 << 53)).contains(&d.memory_bytes)
            || d.usable_bytes > d.memory_bytes
        {
            return Err(MISMATCH);
        }
        targets.push(d);
    }
    Ok(CheckedInventory {
        abi,
        arch,
        isa,
        fingerprint,
        targets,
    })
}

/// Older adapters address a single CUDA or Metal device by ordinal zero.
/// A flat v1 record is useful for historical ranking only. Live preparation
/// must agree with a unique target in the same native inventory.
pub(super) fn legacy_bound(snapshot: &Value, cc: u32, runtime: &str) -> bool {
    let Ok(devices) = checked_inventory(snapshot, runtime) else {
        return false;
    };
    let metal = runtime == "macos-arm64";
    let api = if metal { "metal" } else { "cuda" };
    let mut matches = devices.targets.iter().filter(|d| d.api == api);
    let Some(d) = matches.next() else {
        return false;
    };
    let (Some(unified), Some(usable), Some(ram)) = (
        snapshot["unified_memory"].as_bool(),
        snapshot["vram_usable"].as_u64(),
        snapshot["ram_usable"].as_u64(),
    ) else {
        return false;
    };
    let count = snapshot.get("cuda_device_count");
    matches.next().is_none()
        && (metal || count.map_or(true, |n| n == 1))
        && d.target_id == if metal { "metal0" } else { "cuda0" }
        && d.vendor == if metal { "apple" } else { "nvidia" }
        && d.architecture
            == if metal {
                "apple7".to_owned()
            } else {
                format!("sm_{cc}")
            }
        && d.kind == if unified { "unified" } else { "discrete" }
        && d.memory_pool == if unified { "host" } else { "gpu0" }
        && d.usable_bytes == if unified { usable.min(ram) } else { usable }
        && snapshot["gpu_vendor"] == d.vendor
        && snapshot["driver_version"] == d.driver
        && snapshot["vram_total"] == d.memory_bytes
        && usable <= d.memory_bytes
}

pub(super) struct Binding {
    target: Target,
    fingerprint: String,
}

fn features(p: &Profile) -> Vec<&'static str> {
    FEATURES
        .into_iter()
        .filter(|&k| k == "text" || p.features.iter().any(|f| f == k))
        .collect()
}

/// Only this projection may reach a v2 adapter. It carries no hostname,
/// credential, URL, arbitrary flag, component path or unselected target.
#[derive(Clone)]
pub(super) struct Request(Value);

impl Request {
    pub(super) fn new(
        p: &Profile,
        model: &str,
        extension: &Extension,
        snapshot: &Value,
        runtime_target: &str,
        ctx: u32,
        max_vram_mb: u64,
        max_ram_mb: u64,
        available: u64,
        catalog_id: &str,
        package: &str,
        installed: bool,
        full: bool,
    ) -> Result<Self, String> {
        let binding = extension.binding(snapshot, runtime_target)?;
        if !extension.permits(p)
            || !p.contexts.contains(&ctx)
            || !digest(catalog_id)
            || !digest(package)
            || p.component.is_none()
            || (full && !installed)
        {
            return Err(REVIEW.into());
        }
        if (max_vram_mb != 0 || max_ram_mb != 0) && !extension.enforces_limits {
            return Err("RESOURCE_LIMIT_UNSUPPORTED".into());
        }
        Ok(Self(json!({
            "api": 2, "operation": if full { "review" } else { "plan" },
            "engine": p.engine, "component": p.component, "key": p.key, "model": model,
            "quant": p.quant, "ctx": ctx, "features": features(p), "installed": installed,
            "parameters":p.parameters,
            "programSha256": extension.program_sha256, "catalogId":catalog_id, "packageSha256":package,
            "targetId": binding.target.target_id, "deviceFingerprint":binding.fingerprint,
            "target":binding.target, "host":{
                "os":snapshot["os"], "arch":snapshot["inventory"]["arch"],
                "abi":snapshot["inventory"]["abi"], "isa":snapshot["inventory"]["isa"],
                "cpuCount":snapshot["cpu_count"], "ramTotal":snapshot["ram_total"],
                "ramUsable":snapshot["ram_usable"], "modelVolumeAvailable":available,
            },
            "maxVramMb":max_vram_mb, "maxRamMb":max_ram_mb,
        })))
    }

    pub(super) fn pending(&self) -> Value {
        let x = &self.0;
        json!({
            "key":x["key"], "targetId":x["targetId"], "kind":x["target"]["kind"],
            "deviceFingerprint":x["deviceFingerprint"], "buildSha256":x["programSha256"],
            "features":x["features"], "reason":"COMPONENT_PENDING", "status":"unknown",
            "gpuBytes":null, "ramBytes":null, "effectiveContext":null,
        })
    }

    pub(super) fn planner(
        &self,
        command: &mut std::process::Command,
        model_root: &std::path::Path,
    ) {
        command
            .arg("--plan-v2")
            .arg(model_root)
            .env("IDLETOKEN_LOCAL_REQUEST", self.0.to_string())
            .env("IDLETOKEN_DISTRIBUTION_OFFLINE", "1")
            .env("HF_HUB_OFFLINE", "1");
    }

    /// Check identity before considering a refusal or estimate. Invalid or
    /// unbounded responses are never copied into a UI event or trusted pin.
    pub(super) fn response(&self, row: &Value, weight_bytes: u64) -> Result<Value, String> {
        let x = &self.0;
        if row["api"] != 2
            || row["key"] != x["key"]
            || row.get("cc").is_some()
            || row["targetId"] != x["targetId"]
            || row["deviceFingerprint"] != x["deviceFingerprint"]
            || row["buildSha256"] != x["programSha256"]
            || row["packageSha256"] != x["packageSha256"]
            || row["kind"] != x["target"]["kind"]
            || !row["reason"].as_str().is_some_and(identifier)
            || row
                .get("required")
                .is_some_and(|v| !v.as_array().is_some_and(Vec::is_empty))
        {
            return Err(REVIEW.into());
        }
        let mut checked = self.pending();
        checked["reason"] = row["reason"].clone();
        checked["status"] = row["status"].clone();
        if row["status"] == "blocked" {
            return Ok(checked);
        }
        let limit = x["maxVramMb"] != 0 || x["maxRamMb"] != 0;
        if row["status"] != "estimated"
            || row["features"] != x["features"]
            || row
                .get("vision")
                .is_some_and(|v| v.as_bool() != Some(feature_mask(x) & 2 != 0))
            || row["effectiveContext"] != x["ctx"]
            || row["effectiveQuant"] != x["quant"]
            || row["effectiveParameters"] != x["parameters"]
            || row["installed"] != x["installed"]
            || !row["configurationSha256"].as_str().is_some_and(digest)
            || row["maxVramMb"] != x["maxVramMb"]
            || row["maxRamMb"] != x["maxRamMb"]
            || (limit && row["limitsEnforced"] != true)
            || (!row["limitsEnforced"].is_null() && !row["limitsEnforced"].is_boolean())
            || (!row["placementSha256"].is_null()
                && !row["placementSha256"].as_str().is_some_and(digest))
        {
            return Err(REVIEW.into());
        }
        let target = &x["target"];
        let cpu = target["kind"] == "cpu";
        let shared = !cpu && target["memoryPool"] == "host";
        let usable = target["usableBytes"].as_u64().ok_or(REVIEW)?;
        let host = x["host"]["ramUsable"].as_u64().ok_or(REVIEW)?;
        let gpu = row["gpuBytes"].as_u64();
        let ram = row["ramBytes"].as_u64();
        let limit_ok = |used: u64, cap: &str| {
            x[cap]
                .as_u64()
                .is_some_and(|mb| mb == 0 || used <= mb.saturating_mul(1 << 20))
        };
        if (if cpu {
            row.get("gpuBytes") != Some(&Value::Null)
                || ram.unwrap_or(0) == 0
                || !row["threads"]
                    .as_u64()
                    .is_some_and(|n| n > 0 && n <= x["host"]["cpuCount"].as_u64().unwrap_or(0))
        } else {
            gpu.map_or(true, |n| n == 0 || n > usable || !limit_ok(n, "maxVramMb"))
        }) || (if shared {
            row.get("ramBytes") != Some(&Value::Null) || !limit_ok(gpu.unwrap_or(0), "maxRamMb")
        } else {
            ram.map_or(true, |n| n > host || !limit_ok(n, "maxRamMb"))
        }) || row["ssdBytes"].as_u64().map_or(true, |n| n > weight_bytes)
        {
            return Err(REVIEW.into());
        }
        // Existing read-only tables and expert weights may reside on a full
        // volume. Installer peak-space checks handle only *new* allocations.
        for key in [
            "gpuBytes",
            "ramBytes",
            "ssdBytes",
            "effectiveContext",
            "effectiveQuant",
            "effectiveParameters",
            "configurationSha256",
            "placementSha256",
            "installed",
            "limitsEnforced",
            "maxVramMb",
            "maxRamMb",
            "packageSha256",
        ] {
            checked[key] = row[key].clone();
        }
        for key in [
            "threads",
            "tableDiskBytes",
            "expertDiskBytes",
            "expertTotalBytes",
            "expertGpuBytes",
        ] {
            if let Some(n) = row[key].as_u64() {
                checked[key] = n.into();
            }
        }
        if matches!(
            row["cpuWork"].as_str(),
            Some("selector" | "ffn" | "ffn+selector" | "experts")
        ) {
            checked["cpuWork"] = row["cpuWork"].clone();
        }
        checked["hybrid"] = (row["hybrid"] == true).into();
        checked["diskOffload"] = (row["ssdBytes"] != 0).into();
        checked["prepared"] = (row["prepared"] == true).into();
        checked["vision"] = (feature_mask(&checked) & 2 != 0).into();
        Ok(checked)
    }

    pub(super) fn launch(
        mut self,
        row: &Value,
        weight_bytes: u64,
    ) -> Result<(String, String), String> {
        // Recheck against the latest availability. Never change target or
        // silently let a lower budget select a different configuration.
        if row.get("api").is_some_and(|v| v != 2) {
            return Err(REVIEW.into());
        }
        let mut response = row.clone();
        response["api"] = 2.into();
        self.response(&response, weight_bytes)?;
        if row["status"] != "estimated"
            || self.0["installed"] != true
            || self.0["operation"] != "review"
        {
            return Err(REVIEW.into());
        }
        self.0["operation"] = "start".into();
        self.0["configurationSha256"] = row["configurationSha256"].clone();
        let arg = format!(
            "{},{},{},{},{}",
            row["targetId"].as_str().ok_or(REVIEW)?,
            row["deviceFingerprint"].as_str().ok_or(REVIEW)?,
            feature_mask(row),
            row["gpuBytes"].as_u64().unwrap_or(0),
            row["ramBytes"].as_u64().unwrap_or(0)
        );
        Ok((arg, self.0.to_string()))
    }
}

fn feature_mask(row: &Value) -> u8 {
    let has = |k: &str| {
        row["features"]
            .as_array()
            .is_some_and(|fs| fs.iter().any(|f| f == k))
    };
    has("tools") as u8 | ((has("vision") as u8) << 1)
}

/// Bind the same static placement to preview and launch without letting
/// temporary memory pressure invalidate an otherwise identical plan.
pub(super) fn review_digest(row: &Value) -> String {
    let binding = json!([
        "host-api-2",
        row["key"],
        row["buildSha256"],
        row["packageSha256"],
        row["configurationSha256"],
        row["targetId"],
        row["deviceFingerprint"],
        row["effectiveContext"],
        row["effectiveQuant"],
        row["effectiveParameters"],
        row["features"],
        row["maxVramMb"],
        row["maxRamMb"],
        row["limitsEnforced"],
        row["threads"],
        row["gpuBytes"],
        row["ramBytes"],
        row["ssdBytes"],
        row["placementSha256"],
    ]);
    format!("{:x}", Sha256::digest(binding.to_string()))
}

#[cfg(test)]
mod tests;
