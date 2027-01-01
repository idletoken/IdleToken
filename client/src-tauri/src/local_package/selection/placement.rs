//! Compare only the memory pools actually used by the selected compute
//! target. Display projections never confer fit or override a native refusal.
use super::{evidence, sha, Choice, Facts, Intent, DEVICE, INVALID};
use serde_json::Value;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
const MEMORY_SHORTFALL: u8 = 5;

pub(super) fn vision(row: &Value) -> bool {
    if let Some(value) = row.get("vision") {
        return value == true;
    }
    row["features"]
        .as_array()
        .is_some_and(|a| a.iter().any(|v| v == "vision"))
}

pub(super) fn reviewed_partial(c: &Choice, plan: &Value) -> bool {
    c.engine == "strata"
        && !c.component
        && plan["status"] == "unknown"
        && matches!(
            (c.family.as_str(), plan["reason"].as_str()),
            ("muse", Some("MUSE_COARSE_FIT" | "MUSE_BUILD_UNMEASURED"))
                | (
                    "flash",
                    Some(
                        "FLASH_UNIFIED"
                            | "FLASH_PARTIAL_FIT"
                            | "FLASH_METAL_FIT"
                            | "FLASH_UNMEASURED"
                    )
                )
                | ("deepseek", Some("DEEPSEEK_FIT"))
                | (
                    "qwen",
                    Some("QWEN_HYBRID" | "QWEN_DRIVE" | "QWEN_UNIFIED" | "QWEN_RESIDENT")
                )
        )
}

fn memory(snapshot: &Value, row: &Value) -> (bool, bool, u64, u64) {
    let target = row["targetId"].as_str().and_then(|id| {
        snapshot["inventory"]["devices"]
            .as_array()?
            .iter()
            .find(|v| v["targetId"] == id)
    });
    let cpu = row["kind"] == "cpu";
    let unified = !cpu
        && target.map_or(snapshot["unified_memory"] == true, |v| {
            v["memoryPool"] == "host"
        });
    let ram = snapshot["ram_usable"].as_u64().unwrap_or(0);
    let gpu = if unified {
        ram
    } else {
        snapshot["vram_usable"].as_u64().unwrap_or(0)
    };
    let available = target.and_then(|v| v["usableBytes"].as_u64());
    if cpu {
        (
            true,
            false,
            0,
            available.map_or(ram, |bytes| bytes.min(ram)),
        )
    } else {
        (
            false,
            unified,
            available.map_or(gpu, |bytes| if unified { bytes.min(ram) } else { bytes }),
            ram,
        )
    }
}

fn exceeds(need: Option<u64>, cap_mb: u64) -> bool {
    cap_mb > 0 && need.is_some_and(|bytes| bytes > cap_mb.saturating_mul(MIB))
}

fn block(row: &mut Value, reason: &str) {
    row["status"] = "blocked".into();
    row["reason"] = reason.into();
}

/// Keep missing fields nullable. Unknown estimates can guide preparation,
/// but may neither claim a successful fit nor enforce a hard limit.
pub(super) fn normalize(
    c: &Choice,
    intent: &Intent,
    snapshot: &Value,
    row: &mut Value,
) -> Result<(), String> {
    if row["key"] != c.key
        || !matches!(
            row["status"].as_str(),
            Some("blocked" | "estimated" | "unknown")
        )
    {
        return Err(INVALID.into());
    }
    if (!row["cc"].is_null() && row["cc"] != c.cc)
        || (!row["deviceFingerprint"].is_null() && row["deviceFingerprint"] != c.device_digest)
    {
        return Err(DEVICE.into());
    }
    if (!row["targetId"].is_null() || !row["kind"].is_null())
        && (!sha(&row["deviceFingerprint"])
            || !snapshot["inventory"]["devices"]
                .as_array()
                .is_some_and(|devices| {
                    devices.iter().any(|target| {
                        target["targetId"] == row["targetId"] && target["kind"] == row["kind"]
                    })
                }))
    {
        return Err(DEVICE.into());
    }
    if !row["reason"].as_str().is_some_and(|r| {
        !r.is_empty()
            && r.len() <= 96
            && r.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
    }) {
        return Err(INVALID.into());
    }
    if let Some(gap) = row.get("metadataGapBytes") {
        if row["status"] != "blocked"
            || row["reason"] != "DISK_SPACE"
            || !gap.as_u64().is_some_and(|n| (1..1 << 53).contains(&n))
        {
            return Err(INVALID.into());
        }
    }
    if row["status"] == "blocked" {
        return Ok(());
    }
    for name in ["buildSha256", "configurationSha256", "placementSha256"] {
        if !row[name].is_null() && !sha(&row[name]) {
            return Err(INVALID.into());
        }
    }
    for name in [
        "gpuBytes",
        "ramBytes",
        "ssdBytes",
        "tableDiskBytes",
        "expertDiskBytes",
        "expertTotalBytes",
        "expertGpuBytes",
        "effectiveContext",
    ] {
        if !row[name].is_null() && !row[name].as_u64().is_some_and(|n| n < 1 << 53) {
            return Err(INVALID.into());
        }
    }
    let gpu = row["gpuBytes"].as_u64();
    let ram = row["ramBytes"].as_u64();
    let table = row["tableDiskBytes"].as_u64();
    let experts = row["expertDiskBytes"].as_u64();
    let ssd = row["ssdBytes"].as_u64();
    let capacity = row["expertTotalBytes"].as_u64();
    let hot = row["expertGpuBytes"].as_u64();
    if (table.is_some() || experts.is_some())
        && Some(table.unwrap_or(0) + experts.unwrap_or(0)) != ssd
    {
        return Err(INVALID.into());
    }
    // The cold pool is a reservation, not a disjoint byte range. A planner
    // can round its size independently of its resident allocation. Only the
    // resident portion itself must fit both the device and the expert arena.
    if hot.zip(capacity).is_some_and(|(used, total)| used > total)
        || hot.zip(gpu).is_some_and(|(used, total)| used > total)
    {
        return Err(INVALID.into());
    }
    if !row["effectiveContext"].is_null() && row["effectiveContext"] != intent.ctx_tokens {
        block(row, "CONTEXT_MISMATCH");
        return Ok(());
    }
    if !row["effectiveQuant"].is_null() && row["effectiveQuant"] != c.quant {
        block(row, "PRECISION_MISMATCH");
        return Ok(());
    }
    let features = row["features"].as_array();
    if row["reason"] != "COMPONENT_PENDING"
        && intent.required_features.iter().any(|f| {
            (f == "vision" && row["status"] == "estimated" && !vision(row))
                || features.is_some_and(|list| !list.iter().any(|v| v == f.as_str()))
        })
    {
        block(row, "FEATURE_UNAVAILABLE");
        return Ok(());
    }
    if !row["cpuWork"].is_null()
        && !matches!(
            row["cpuWork"].as_str(),
            Some("ffn" | "ffn+selector" | "selector" | "experts")
        )
    {
        return Err(INVALID.into());
    }
    if ssd.unwrap_or(0) > 0 {
        row["diskOffload"] = true.into();
    }
    if row["diskOffload"] == true || (!row["cpuWork"].is_null() && row["cpuWork"] != "selector") {
        row["hybrid"] = true.into();
    }
    let (cpu, unified, gpu_budget, ram_budget) = memory(snapshot, row);
    if unified && ram.is_some() || cpu && gpu.is_some() {
        return Err(INVALID.into());
    }
    if row["status"] == "estimated" {
        // Existing single-pool preferences carry the one visible limit in
        // the VRAM field. A CPU build enforces the RAM field. Deployment
        // mirrors the stricter limit into both before planning. If a stale
        // request misses that conversion, never run the CPU uncapped.
        let shared_cpu = cpu && snapshot["unified_memory"] == true && intent.max_vram_mb > 0;
        if exceeds(gpu, intent.max_vram_mb)
            || exceeds(if unified { gpu } else { ram }, intent.max_ram_mb)
            || (shared_cpu && exceeds(ram, intent.max_vram_mb))
        {
            block(row, "RESOURCE_LIMIT");
        } else if shared_cpu && (intent.max_ram_mb == 0 || intent.max_ram_mb > intent.max_vram_mb) {
            block(row, "RESOURCE_LIMIT_UNSUPPORTED");
        } else if (!cpu && gpu.unwrap_or(0) == 0)
            || (!unified && ram.is_none())
            || (cpu && ram == Some(0))
            || row["effectiveContext"].is_null()
        {
            row["status"] = "unknown".into();
            row["reason"] = "PREFLIGHT_INCOMPLETE".into();
        } else if gpu.is_some_and(|n| n > gpu_budget) || ram.is_some_and(|n| n > ram_budget) {
            // The live pool can shrink after a plan. Re-probe before use.
            row["status"] = "unknown".into();
            row["reason"] = "RESOURCE_SNAPSHOT_CONFLICT".into();
        }
    }
    Ok(())
}

// A cold allocation is a preference only on the exact recorded device and
// build. A changed asset, context or program invalidates that reference.
fn recorded(c: &Choice, snapshot: &Value, ctx: u32, reference: &Value) -> Option<u64> {
    let item = &reference["plans"][&c.key];
    if c.component
        || c.custom_profile
        || c.engine != "basalt"
        || c.assets.len() != 1
        || snapshot["unified_memory"] != true
        || reference["target"] != snapshot["runtime_target"]
        || reference["computeCapability"] != c.cc
        || !sha(&reference["buildSha256"])
        || reference["buildSha256"] != c.plan["buildSha256"]
        || reference["unifiedTotal"] != snapshot["ram_total"]
        || reference["unifiedTotal"] != snapshot["vram_total"]
        || item["assetSha256"] != c.assets[0].split_once('/')?.1
    {
        return None;
    }
    let key = ctx.to_string();
    let allocation = |group: &Value, width| {
        let slots = group[&key].as_array().filter(|a| a.len() == width)?;
        slots[0].as_u64()?.checked_add(slots[1].as_u64()?)
    };
    allocation(&item["ramByContext"], 2)
        .filter(|n| *n <= snapshot["ram_usable"].as_u64().unwrap_or(0))
        .or_else(|| allocation(&item["byContext"], 3))
}

fn transfer_cost(row: &Value) -> u8 {
    if row["expertDiskBytes"].as_u64().unwrap_or(0) > 0 {
        return 4;
    }
    if row["diskOffload"] == true {
        return if row["tableDiskBytes"].as_u64().unwrap_or(0) > 0
            && row["tableDiskBytes"] == row["ssdBytes"]
        {
            2
        } else {
            3
        };
    }
    if matches!(
        row["cpuWork"].as_str(),
        Some("ffn" | "ffn+selector" | "experts")
    ) {
        return 2;
    }
    // A host draft selector is not a feed-forward layer or expert offload.
    u8::from(
        row["hybrid"] == true
            || (row["tableDiskBytes"] == 0 && row["ramBytes"].as_u64().unwrap_or(0) > 0),
    )
}

fn headroom(need: Option<u64>, budget: u64) -> Option<u64> {
    if budget == 0 {
        return None;
    }
    Some((u128::from(budget.saturating_sub(need?)) * 1_000_000 / u128::from(budget)) as u64)
}

pub(super) struct Candidate {
    pub choice: Choice,
    pub facts: Facts,
    risk: u8,
    transfer: u8,
    cold: Option<u64>,
    hot: Option<u64>,
    spare: Option<u64>,
    tier: Option<u64>,
    incremental: Option<u64>,
}

impl Candidate {
    pub(super) fn new(
        choice: Choice,
        facts: Facts,
        intent: &Intent,
        snapshot: &Value,
        reference: &Value,
    ) -> Self {
        let row = &choice.plan;
        let (cpu, unified, gpu, ram) = memory(snapshot, row);
        let card = row["gpuBytes"].as_u64();
        let host = row["ramBytes"].as_u64();
        let spare = if cpu {
            headroom(host, ram)
        } else if unified || host == Some(0) {
            headroom(card, gpu)
        } else {
            headroom(card, gpu)
                .zip(headroom(host, ram))
                .map(|(a, b)| a.min(b))
        };
        let total = snapshot[if unified || cpu {
            "ram_total"
        } else {
            "vram_total"
        }]
        .as_u64()
        .unwrap_or(0);
        // Only the catalog's soft quality hint uses nominal GiB. Never round
        // a byte count for compatibility, allocation, limits or actual fit.
        let tier = choice.tier.filter(|n| {
            *n <= total.saturating_add(GIB / 2) / GIB
                && (cpu || intent.max_vram_mb == 0 || *n <= intent.max_vram_mb / 1024)
                && (!(cpu || unified) || intent.max_ram_mb == 0 || *n <= intent.max_ram_mb / 1024)
        });
        // A locally verified planner may still need bounded model metadata.
        // Keep the same provisional priority as a missing planner. A sibling
        // with a built-in fit must not win solely because the first launch
        // has already installed this program but not yet fetched its header.
        let may_prepare = row["reason"] == "COMPONENT_PENDING"
            || (!choice.component
                && choice.engine == "basalt"
                && row["reason"] == "METADATA_UNAVAILABLE"
                && row["metadataPending"] == true);
        let risk = if row["status"] == "estimated" {
            0
        } else if row["reason"] == "RESOURCE_SNAPSHOT_CONFLICT"
            || card.is_some_and(|v| v > gpu)
            || host.is_some_and(|v| v > ram)
        {
            // A nominal catalog tier cannot erase a live allocation conflict.
            // Coarse plans remain eligible for review if nothing else fits.
            MEMORY_SHORTFALL
        } else if may_prepare
            && intent.max_vram_mb == 0
            && intent.max_ram_mb == 0
            && recorded(&choice, snapshot, intent.ctx_tokens, reference).map_or_else(
                || {
                    tier.is_some()
                        || (choice.tier.is_none()
                            && choice.weight_bytes
                                <= if cpu || unified {
                                    ram
                                } else {
                                    ram.saturating_add(gpu)
                                })
                },
                |n| n <= ram,
            )
        {
            1
        } else if row["effectiveContext"] == intent.ctx_tokens {
            if card.is_some() || host.is_some() {
                2
            } else {
                3
            }
        } else {
            4
        };
        let transfer = transfer_cost(row);
        let cold = row["expertDiskBytes"].as_u64().or_else(|| {
            (row["ssdBytes"] == 0 || row["diskOffload"] != true && row["status"] == "estimated")
                .then_some(0)
        });
        let hot = row["expertGpuBytes"]
            .as_u64()
            .zip(row["expertTotalBytes"].as_u64())
            .filter(|(_, total)| *total > 0)
            .map(|(hot, total)| (u128::from(hot) * 1_000_000 / u128::from(total)) as u64);
        let incremental = facts
            .model_bytes
            .zip(facts.component_bytes)
            .and_then(|(a, b)| a.checked_add(b));
        Self {
            choice,
            facts,
            risk,
            transfer,
            cold,
            hot,
            spare,
            tier,
            incremental,
        }
    }

    fn priority(&self, local: bool) -> u8 {
        // Missing a native planner at first launch must not automatically
        // hand the model to a backend that embeds a lightweight estimator.
        if self.risk == 1 && (!local || self.facts.installed) {
            0
        } else {
            self.risk
        }
    }

    pub(super) fn comparable_partial(&self) -> bool {
        // A complete timing pair may refine a partial fit only with an
        // actual checked allocation for every physical pool. The program
        // still has to review the model and its exact context on disk.
        self.risk == 2
            && self.spare.is_some()
            && self.choice.plan["gpuBytes"].as_u64().is_some_and(|v| v > 0)
            && reviewed_partial(&self.choice, &self.choice.plan)
    }

    fn usable_history(&self) -> bool {
        self.facts.installed
            && self.facts.component_bytes == Some(0)
            && self.reusable_weights()
            && self.choice.plan["reason"] != "COMPONENT_PENDING"
    }

    /// When both old identities have changed, this preference requires
    /// current confirmation. Exact and elastic matches can carry the flag
    /// from the prior installation alone, even if no hint is available.
    pub(super) fn current_service_preference(&self) -> bool {
        self.facts.previous_model
            && self.facts.retain_service
            && !self.facts.last_good
            && !self.facts.retained_build
            && self.reusable_weights()
    }

    /// A verified weight set can save a second large transfer even if its
    /// serving program needs repair. It still needs a fresh plan and trial.
    pub(super) fn reusable_weights(&self) -> bool {
        (self.facts.weights_ready || self.facts.installed)
            && self.facts.model_bytes == Some(0)
            && self.facts.component_bytes.is_some()
            && self.risk < MEMORY_SHORTFALL
            && (self.risk == 0
                || reviewed_partial(&self.choice, &self.choice.plan)
                || self.choice.plan["reason"] == "COMPONENT_PENDING")
    }

    fn prefer_reuse_over(&self, other: &Self) -> bool {
        // A verified weight set and a missing planner can be reviewed before
        // any new weights. An untested coarse fit cannot displace a complete
        // native fit solely because its model file happens to be present.
        self.risk <= other.risk.max(1) && self.reusable_weights() && !other.reusable_weights()
    }

    fn compare(&self, other: &Self, local: bool, within_model: bool) -> Ordering {
        let less = |a: Option<u64>, b: Option<u64>| (a.is_none(), a).cmp(&(b.is_none(), b));
        self.priority(local)
            .cmp(&other.priority(local))
            .then_with(|| other.facts.previous_good.cmp(&self.facts.previous_good))
            .then_with(|| self.transfer.cmp(&other.transfer))
            .then_with(|| {
                if self.transfer >= 3 {
                    less(self.cold, other.cold)
                } else {
                    Ordering::Equal
                }
            })
            .then_with(|| {
                if within_model {
                    other.tier.cmp(&self.tier)
                } else {
                    Ordering::Equal
                }
            })
            .then_with(|| other.hot.cmp(&self.hot))
            .then_with(|| other.facts.installed.cmp(&self.facts.installed))
            .then_with(|| {
                // Compare headroom between estimates of equal provenance.
                // A reference can omit allocations the native plan includes.
                (self.choice.plan["reference"] == true)
                    .cmp(&(other.choice.plan["reference"] == true))
            })
            .then_with(|| other.spare.cmp(&self.spare))
            .then_with(|| less(self.incremental, other.incremental))
            .then_with(|| self.choice.order.cmp(&other.choice.order))
            .then_with(|| self.choice.key.cmp(&other.choice.key))
    }
}

/// A partially covered cache and a resident peer can report the same total
/// transfer class. Compare actual fractions, after the requested window's KV.
fn resident_peer<'a>(
    base: &Candidate,
    peers: &[&'a Candidate],
    intent: &Intent,
    snapshot: &Value,
) -> Option<&'a Candidate> {
    let a = &base.choice;
    if a.engine != "basalt"
        || a.component
        || a.custom_profile
        || base.risk != 0
        || intent.max_vram_mb > 0
        || intent.max_ram_mb > 0
    {
        return None;
    }
    let valid = |v: &Choice| {
        !v.component
            && !v.custom_profile
            && sha(&v.plan["buildSha256"])
            && sha(&v.plan["configurationSha256"])
            && v.plan["effectiveContext"] == intent.ctx_tokens
    };
    if !valid(a) {
        return None;
    }
    if a.family == "qwen" && a.tier.is_some() && base.hot.is_some_and(|n| n < 1_000_000) {
        return peers.iter().copied().find(|p| {
            let b = &p.choice;
            b.engine == "strata"
                && b.tier == a.tier
                && p.risk == 0
                && valid(b)
                && (!base.facts.installed || p.facts.installed)
                && (!base.reusable_weights() || p.reusable_weights())
                && b.plan["cpuWork"].is_null()
                && b.plan["diskOffload"] != true
                && b.plan["tableDiskBytes"] == 0
                && b.plan["expertDiskBytes"] == 0
                && (b.plan["expertTotalBytes"].is_null() || p.hot == Some(1_000_000))
                && matches!(
                    b.plan["reason"].as_str(),
                    Some("QWEN_RESIDENT" | "QWEN_UNIFIED")
                )
        });
    }
    if a.family != "flash"
        || snapshot["unified_memory"] == true
        || a.plan["reason"] != "NATIVE_RAM"
        || a.plan["reference"] != true
        || !a.plan["cpuWork"].is_null()
        || !sha(&a.plan["placementSha256"])
    {
        return None;
    }
    let peer = peers.iter().copied().find(|p| {
        let b = &p.choice;
        b.engine == "strata"
            && a.quant == b.quant
            && valid(b)
            && (!base.facts.installed || p.facts.installed)
            && (!base.reusable_weights() || p.reusable_weights())
            && b.plan["reference"] == true
            && b.plan["reason"] == "FLASH_PARTIAL_FIT"
            && b.plan["cpuWork"].is_null()
            && b.plan["expertDiskBytes"] == 0
            && b.plan["tableDiskBytes"] == b.plan["ssdBytes"]
            && sha(&b.plan["placementSha256"])
            && p.spare.is_some()
            && p.risk == 2
    })?;
    let b = &peer.choice;
    let total = a.plan["expertTotalBytes"].as_u64()?;
    let other_total = b.plan["expertTotalBytes"].as_u64()?;
    let cold = base.cold?;
    if cold == 0
        || a.plan["expertGpuBytes"].as_u64()? + cold > total
        || b.plan["ramBytes"].as_u64()? < other_total
        || base.hot? == 0
        || peer.hot? == 0
    {
        return None;
    }
    // Windows can cache some additional unpinned pages. Count only memory
    // beyond the existing allocation for ordering. Preserve the SSD estimate.
    let host = a.plan["ramBytes"].as_u64()?;
    let spare =
        if snapshot["os"] == "windows" && a.plan["tableDiskBytes"].as_u64()? > 0 && host >= total {
            snapshot["ram_usable"].as_u64()?.saturating_sub(host)
        } else {
            0
        };
    let gain = cold.saturating_sub(spare) as f64 / total as f64;
    let loss = a.plan["expertGpuBytes"].as_u64()? as f64 / total as f64
        - b.plan["expertGpuBytes"].as_u64()? as f64 / other_total as f64;
    (gain > loss + f64::EPSILON).then_some(peer)
}

fn choose_model(
    peers: &[&Candidate],
    intent: &Intent,
    snapshot: &Value,
    database: &Value,
    omissions: &mut evidence::Omissions,
) -> (String, String) {
    let base = peers[0];
    if peers.len() == 1 {
        return (base.choice.key.clone(), "heuristic:only".into());
    }
    let estimated: Vec<_> = peers.iter().copied().filter(|p| p.risk == 0).collect();
    if let Some(best) = evidence::compare(&estimated, intent, snapshot, database, false, omissions)
    {
        return (best.key, best.basis);
    }
    if base.risk == 0 {
        // Narrow comparisons refine the already selected quality tier. Never
        // search for a lucky sub-pair by dropping an unmeasured leading peer.
        let a = &base.choice;
        let mut engines = BTreeSet::new();
        let leading: Vec<_> = peers
            .iter()
            .copied()
            .filter(|p| {
                let b = &p.choice;
                if a.family == "qwen" {
                    return b.tier == a.tier && (a.tier.is_some() || a.quant == b.quant);
                }
                if a.family == "flash" && b.quant != a.quant {
                    return false;
                }
                if a.family == "muse"
                    && a.quant == "NVFP4"
                    && !matches!(b.quant.as_str(), "NVFP4" | "NVFP4-GGUF")
                {
                    return false;
                }
                // Several individually reviewed builds can use the same
                // engine label. A missing measurement for one of them must
                // not disappear when narrowing to leading peers.
                engines.insert((&b.engine, b.component.then_some(&b.runtime_digest)))
            })
            .collect();
        if leading.iter().any(|p| p.choice.engine != a.engine)
            && (!base.facts.installed || leading.iter().all(|p| p.facts.installed))
        {
            if let Some(best) =
                evidence::compare(&leading, intent, snapshot, database, false, omissions)
            {
                return (best.key, best.basis);
            }
        }
    }
    if let Some(peer) = peers.iter().find(|p| p.prefer_reuse_over(base)) {
        return (peer.choice.key.clone(), "heuristic:download".into());
    }
    if let Some(peer) = evidence::hint(base, peers, intent, snapshot, database) {
        return (peer, "heuristic:paired-hint".into());
    }
    if let Some(peer) = resident_peer(base, peers, intent, snapshot) {
        return (peer.choice.key.clone(), "heuristic:resident-experts".into());
    }
    let basis = if base.priority(true) != peers[1].priority(true)
        || base.choice.plan["reference"] != peers[1].choice.plan["reference"]
    {
        "heuristic:confidence"
    } else if base.transfer != peers[1].transfer || base.cold != peers[1].cold {
        "heuristic:placement"
    } else if base.tier != peers[1].tier {
        "heuristic:tier"
    } else if base.spare != peers[1].spare {
        "heuristic:headroom"
    } else if base.incremental != peers[1].incremental {
        "heuristic:download"
    } else {
        "heuristic:catalog"
    };
    (base.choice.key.clone(), basis.into())
}

/// A healthy service may change programs, but the recovery path also needs
/// the same model, precision and weight set. Other installed weights remain
/// available for an initial choice or recovery after the incumbent fails.
fn trial(
    old: &Candidate,
    peers: &[Candidate],
    intent: &Intent,
    snapshot: &Value,
    database: &Value,
    omissions: &mut evidence::Omissions,
) -> Option<(String, String)> {
    let mut group = vec![old];
    for peer in peers {
        let new = &peer.choice;
        if old.choice.model_id != new.model_id
            || old.choice.quant != new.quant
            || old.choice.weights_digest != new.weights_digest
            || old.choice.key == new.key
            || (old.facts.retain_service && !peer.facts.retain_service)
            || peer.facts.model_bytes != Some(0)
            || peer.facts.component_bytes.is_none()
            || peer.risk == MEMORY_SHORTFALL
            || (peer.risk != 0 && new.plan["reason"] != "COMPONENT_PENDING")
        {
            continue;
        }
        group.push(peer);
    }

    // An eligible repair takes precedence over timings. Trace its direction
    // by program digest, including aliases, so a direct or indirect cycle
    // cannot alternate between two services on successive starts.
    let superseded: BTreeSet<&str> = group
        .iter()
        .copied()
        .flat_map(|p| p.choice.fixed_builds.iter().map(String::as_str))
        .collect();
    let incumbent = &old.choice.program_digest;
    if superseded.contains(incumbent.as_str()) {
        let mut older = BTreeMap::<&str, Vec<&str>>::new();
        for peer in &group {
            older
                .entry(&peer.choice.program_digest)
                .or_default()
                .extend(peer.choice.fixed_builds.iter().map(String::as_str));
        }
        let mut ancestors = BTreeSet::new();
        let mut pending = vec![incumbent.as_str()];
        while let Some(program) = pending.pop() {
            if ancestors.insert(program) {
                pending.extend(older.remove(program).unwrap_or_default());
            }
        }
        // Only a direct declaration can authorize a repair. If all direct
        // repairs point back into the chain, keep the healthy incumbent.
        return group
            .iter()
            .skip(1)
            .find(|p| {
                p.choice.fixed_builds.contains(incumbent)
                    && !ancestors.contains(p.choice.program_digest.as_str())
            })
            .map(|p| (p.choice.key.clone(), "reviewed:fix".to_owned()));
    }
    // A third build may be faster than the repair. It must not then
    // reintroduce the original defect via another timing comparison.
    group.retain(|p| !superseded.contains(p.choice.program_digest.as_str()));
    let best = evidence::compare(&group, intent, snapshot, database, true, omissions)?;
    if !best.clear_gain {
        return None;
    }
    let winner = group.iter().find(|p| p.choice.key == best.key)?;
    if winner.choice.plan["reason"] == "COMPONENT_PENDING" {
        Some((best.key, "review:component".into()))
    } else {
        Some((best.key, best.basis))
    }
}

pub(super) fn order(
    mut pool: Vec<Candidate>,
    intent: &Intent,
    snapshot: &Value,
    database: &Value,
    omissions: &mut evidence::Omissions,
) -> Vec<Choice> {
    if pool.is_empty() {
        return Vec::new();
    }
    let local = pool.iter().any(|p| p.facts.installed);
    let mut models: BTreeMap<&str, Vec<&Candidate>> = BTreeMap::new();
    for candidate in &pool {
        models
            .entry(&candidate.choice.model_id)
            .or_default()
            .push(candidate);
    }
    let mut basis = BTreeMap::new();
    let mut leaders = Vec::new();
    for mut peers in models.into_values() {
        peers.sort_by(|a, b| a.compare(b, local, true));
        let (key, why) = choose_model(&peers, intent, snapshot, database, omissions);
        if let Some(leader) = peers.into_iter().find(|p| p.choice.key == key) {
            basis.insert(key, why);
            leaders.push(leader);
        }
    }
    leaders.sort_by(|a, b| a.compare(b, local, false));
    let mut previous: Vec<_> = pool
        .iter()
        .filter(|p| p.facts.previous_model && p.reusable_weights())
        .collect();
    let mut winner = leaders[0].choice.key.clone();
    let mut restore = None;
    let mut rebound = false;
    if let Some(old) = pool
        .iter()
        .find(|p| p.facts.last_good && p.usable_history())
        .or_else(|| {
            pool.iter()
                .find(|p| p.facts.retained_build && p.usable_history())
        })
    {
        let prior = if old.facts.last_good {
            "history:last-good"
        } else {
            "history:build"
        };
        basis.insert(old.choice.key.clone(), prior.into());
        winner = old.choice.key.clone();
        if let Some((key, reason)) = trial(old, &pool, intent, snapshot, database, omissions) {
            restore = Some(winner);
            winner = key;
            basis.insert(winner.clone(), reason);
        }
    } else if !previous.is_empty() {
        // A signed manifest can change both identities while the same
        // local files still satisfy the service. Only narrow the comparison.
        // Keep all fallbacks and never turn a model match into a build receipt.
        rebound = true;
        if previous.iter().any(|p| p.current_service_preference()) {
            previous.retain(|p| p.current_service_preference());
        }
        previous.sort_by(|a, b| a.compare(b, local, true));
        winner = choose_model(&previous, intent, snapshot, database, omissions).0;
        basis.insert(winner.clone(), "history:model".into());
    } else if let Some(best) =
        evidence::compare(&leaders, intent, snapshot, database, false, omissions)
    {
        winner = best.key;
        basis.insert(winner.clone(), best.basis);
    } else if leaders.len() > 1 {
        // A measured backend win within one model is not evidence that
        // this model outperformed another model on the same task.
        if let Some(ready) = leaders.iter().find(|p| p.prefer_reuse_over(leaders[0])) {
            winner = ready.choice.key.clone();
            basis.insert(winner.clone(), "heuristic:download".into());
        } else {
            basis.insert(winner.clone(), "heuristic:cross-model".into());
        }
    }
    let leader_keys: BTreeSet<_> = leaders.into_iter().map(|p| p.choice.key.clone()).collect();
    let selected = pool.iter().find(|p| p.choice.key == winner);
    let model = selected.map(|p| p.choice.model_id.clone());
    let weights = selected.map(|p| p.choice.weights_digest.clone());
    let lane = |c: &Candidate| {
        if c.choice.key == winner {
            0
        } else if restore.as_ref() == Some(&c.choice.key) {
            1
        } else if weights.as_ref() == Some(&c.choice.weights_digest) {
            2
        } else if c.facts.previous_good {
            3
        } else if c.reusable_weights() {
            4
        } else if model.as_ref() == Some(&c.choice.model_id) {
            5
        } else if leader_keys.contains(&c.choice.key) {
            6
        } else {
            7
        }
    };
    pool.sort_by(|a, b| {
        lane(a)
            .cmp(&lane(b))
            .then_with(|| a.compare(b, local, false))
    });
    pool.into_iter()
        .map(|mut p| {
            p.choice.basis = basis
                .remove(&p.choice.key)
                .unwrap_or_else(|| "heuristic:fallback".into());
            p.choice.replacement = restore.is_some() && p.choice.key == winner;
            // Also retain the eligible *unpreferred* alternatives. The
            // current preference can change while a trial is warming up.
            p.choice.service_contender = rebound && p.facts.previous_model && p.reusable_weights();
            p.choice.requires_gain = p.choice.replacement()
                && !matches!(p.choice.basis.as_str(), "review:fix" | "reviewed:fix");
            p.choice
        })
        .collect()
}
