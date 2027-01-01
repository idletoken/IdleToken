//! Performance can refine a recommendation. It cannot approve a program,
//! override a quality gate, or manufacture a native resource result.
use super::placement::Candidate;
use super::{sha, Choice, Intent};
use chrono::DateTime;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

const SAFE_INTEGER: u64 = (1 << 53) - 1;

pub(super) struct Winner {
    pub key: String,
    pub basis: String,
    pub clear_gain: bool,
}

/// Only report the package and a fixed local code. The same arm can be
/// considered in the full pool and again for a narrower replacement.
#[derive(Default)]
pub(super) struct Omissions(BTreeSet<(String, &'static str)>);

impl Omissions {
    fn record(&mut self, peer: &Candidate, reason: &'static str) {
        self.0.insert((peer.choice.key.clone(), reason));
    }

    pub(super) fn into_rows(self) -> Vec<(String, String)> {
        self.0
            .into_iter()
            .map(|(key, reason)| (key, reason.to_owned()))
            .collect()
    }
}

fn positive(n: &Value) -> Option<u64> {
    n.as_u64().filter(|n| (1..=SAFE_INTEGER).contains(n))
}

// This is deliberately the same v1 representation used by offline replays.
// V2 binds the entire stable inventory (including ABI) and one target.
fn v1_device(d: &Value) -> Option<Value> {
    // macOS ProductVersion alone omits the OS build. A legacy tuple can
    // never prove the same Metal driver, even when this probe read both.
    if d["os"] == "macos" {
        return None;
    }
    for key in ["os", "gpu_name", "driver_version"] {
        if d[key].as_str()?.is_empty() {
            return None;
        }
    }
    positive(&d["vram_total"])?;
    positive(&d["ram_total"])?;
    positive(&d["cpu_count"])?;
    Some(json!([
        d["os"],
        d["gpu_name"],
        d["cc_major"],
        d["cc_minor"],
        d["driver_version"],
        d["unified_memory"],
        d["vram_total"],
        d["ram_total"],
        d["cpu_count"],
        d["memory_bus_bits"],
        d["memory_clock_max_mhz"]
    ]))
}

fn scenario(w: &Value, intent: &Intent) -> Option<String> {
    let input = positive(&w["inputTokens"])?;
    let output = positive(&w["outputTokens"])?;
    let concurrency = positive(&w["concurrency"])?;
    if input + output > u64::from(intent.ctx_tokens)
        || (intent.max_decode != 0 && output > u64::from(intent.max_decode))
        || !sha(&w["corpusSha256"])
        || !matches!(w["cache"].as_str()?, "cold" | "warm" | "hit")
        || !matches!(w["path"].as_str()?, "desktop" | "local-api" | "engine")
    {
        return None;
    }
    if let Some(cached) = w.get("cachedTokens") {
        let cached = cached.as_u64()?;
        if cached > input || (cached > 0) != (w["cache"] == "hit") {
            return None;
        }
    }
    Some(
        json!([
            w["path"],
            concurrency,
            input,
            output,
            w["cache"],
            w["cachedTokens"],
            w["corpusSha256"]
        ])
        .to_string(),
    )
}

fn weights(plan: &Value, intent: &Intent) -> Option<BTreeMap<String, f64>> {
    let Some(mix) = plan.get("mix") else {
        return Some(BTreeMap::from([(scenario(plan, intent)?, 1.0)]));
    };
    let items = mix.as_array()?;
    let first = &items.first()?["workload"];
    let mut frequencies = BTreeMap::new();
    let mut count = 0u64;
    for item in items {
        let w = &item["workload"];
        let n = positive(&item["requests"])?;
        count = count.checked_add(n)?;
        if count > SAFE_INTEGER
            || w["path"] != first["path"]
            || w["concurrency"] != first["concurrency"]
            || frequencies.insert(scenario(w, intent)?, n as f64).is_some()
        {
            return None;
        }
    }
    for n in frequencies.values_mut() {
        *n /= count as f64;
    }
    Some(frequencies)
}

fn mixed(row: &Value) -> bool {
    row["hybrid"] == true
        || row["diskOffload"] == true
        || !row["cpuWork"].is_null()
        || row["kind"] == "cpu"
        // The table breakdown is optional. A positive host allocation still
        // needs a layout receipt even when the planner omits that breakdown.
        // Unified targets already report a single allocation in gpuBytes.
        || row["ramBytes"].as_u64().is_some_and(|n| n > 0)
}

fn assets_match(c: &Choice, arm: &Value) -> bool {
    arm["assets"].as_array().is_some_and(|assets| {
        assets.len() == c.assets.len() && assets.iter().zip(&c.assets).all(|(a, b)| a == b.as_str())
    })
}

// Text is always part of the contract. Older records omit this field and
// describe only text. Every scenario must cover the same extra capabilities
// as the request, even when the loaded program supports all of them.
fn features_match(arm: &Value, intent: &Intent) -> bool {
    let Some(value) = arm.get("requiredFeatures") else {
        return intent.required_features.iter().all(|f| f == "text");
    };
    let Some(items) = value.as_array().filter(|items| items.len() <= 64) else {
        return false;
    };
    let mut found = BTreeSet::new();
    for item in items {
        let Some(name) = item.as_str().filter(|s| super::super::identifier(s)) else {
            return false;
        };
        if !found.insert(name) {
            return false;
        }
    }
    found.remove("text");
    found
        == intent
            .required_features
            .iter()
            .map(String::as_str)
            .filter(|&f| f != "text")
            .collect()
}

fn has_identity(
    candidate: &Candidate,
    arm: &Value,
    snapshot: &Value,
    legacy: Option<&str>,
    allow_stage: bool,
) -> bool {
    let c = &candidate.choice;
    let row = &c.plan;
    let pending = row["reason"] == "COMPONENT_PENDING";
    if arm["packageId"] != c.key
        || arm["targetId"] != row["targetId"]
        || arm["quant"] != c.quant
        || !assets_match(c, arm)
        || !sha(&arm["buildSha256"])
        || !sha(&arm["configurationSha256"])
        || row["buildSha256"] != arm["buildSha256"]
        || (!arm["runtimeTarget"].is_null() && arm["runtimeTarget"] != snapshot["runtime_target"])
        || (!arm["runtimeSha256"].is_null() && arm["runtimeSha256"] != c.runtime_digest)
        || (!arm["modelId"].is_null() && arm["modelId"] != c.model_id)
    {
        return false;
    }
    let exact_device =
        sha(&snapshot["inventory"]["fingerprint"]) && arm["device"] == c.device_digest;
    // Legacy flat GPU records may refine an initial recommendation. An
    // attempt to displace a working service needs current, unambiguous
    // inventory and runtime identities for both arms, even when both are
    // already installed and use the built-in adapters.
    if allow_stage
        || candidate.current_service_preference()
        || c.component
        || c.custom_profile
        || !row["targetId"].is_null()
        || pending
    {
        if !exact_device || arm["runtimeSha256"] != c.runtime_digest {
            return false;
        }
    } else if !exact_device && (legacy.is_none() || legacy != arm["device"].as_str()) {
        return false;
    }
    if pending {
        // This can authorize inspection of ONE signed component only. Its
        // real configuration and placement must win a second comparison.
        return allow_stage && (arm["placementSha256"].is_null() || sha(&arm["placementSha256"]));
    }
    if row["configurationSha256"] != arm["configurationSha256"] {
        return false;
    }
    if mixed(row) || !row["placementSha256"].is_null() || !arm["placementSha256"].is_null() {
        return sha(&row["placementSha256"]) && arm["placementSha256"] == row["placementSha256"];
    }
    true
}

fn hinted_identity(c: &Choice, arm: &Value, ctx: u32) -> bool {
    if c.component
        || c.custom_profile
        || c.key != arm["key"]
        || c.quant != arm["quant"]
        || !assets_match(c, arm)
        || !sha(&arm["buildSha256"])
        || arm["buildSha256"] != c.plan["buildSha256"]
    {
        return false;
    }
    if c.plan["reason"] == "COMPONENT_PENDING" {
        return true;
    }
    if !arm["placementSha256"].is_null()
        && (arm["placementSha256"] != c.plan["placementSha256"] || !sha(&arm["placementSha256"]))
    {
        return false;
    }
    c.plan["effectiveContext"] == ctx
        && sha(&c.plan["configurationSha256"])
        && (arm["configurationSha256"] == c.plan["configurationSha256"]
            || arm["compatibleConfigurationSha256"] == c.plan["configurationSha256"])
}

fn faster_hint(a: &Value, b: &Value) -> bool {
    let valid = |arm: &Value| {
        let p50 = arm["e2eP50Ms"].as_f64()?;
        let mad = arm["e2eMadMs"].as_f64()?;
        let p95 = arm["e2eP95Ms"].as_f64()?;
        (positive(&arm["samples"])? >= 5 && p50 > 0.0 && mad >= 0.0 && p95 >= p50)
            .then_some((p50, mad, p95))
    };
    valid(a)
        .zip(valid(b))
        .is_some_and(|(a, b)| a.0 + a.1 < b.0 - b.1 && a.2 < b.2)
        && a["samples"] == b["samples"]
}

/// The legacy pairs do not specify every scenario or task. Keep their narrow
/// placement hints, never count them as measured winners or upgrade evidence.
pub(super) fn hint(
    base: &Candidate,
    peers: &[&Candidate],
    intent: &Intent,
    snapshot: &Value,
    database: &Value,
) -> Option<String> {
    if intent.max_vram_mb != 0
        || intent.max_ram_mb != 0
        || base.choice.component
        // Legacy pairs do not bind the runtime manifest on either side.
        || peers.iter().any(|p| p.current_service_preference())
        || intent.required_features.iter().any(|f| f != "text")
    {
        return None;
    }
    let hardware = v1_device(snapshot)?;
    let hardware_key = hardware.to_string();
    if database["records"].as_array().is_some_and(|records| {
        records.iter().any(|r| {
            r["ctx"] == intent.ctx_tokens
                && (r["device"] == hardware_key || r["device"] == base.choice.device_digest)
                && peers.iter().any(|p| p.choice.key == r["packageId"])
        })
    }) {
        return None;
    }
    let a = &base.choice;
    let cold = a.plan["reason"] == "COMPONENT_PENDING";
    for pair in database["researchPairs"].as_array()? {
        let (baseline, alternative) = (&pair["baseline"], &pair["alternative"]);
        if pair["device"] != hardware
            || pair["ctx"] != intent.ctx_tokens
            || !hinted_identity(a, baseline, intent.ctx_tokens)
            || !faster_hint(alternative, baseline)
        {
            continue;
        }
        let Some(peer) = peers.iter().find(|p| p.choice.key == alternative["key"]) else {
            continue;
        };
        let b = &peer.choice;
        if a.engine == b.engine
            || (base.facts.installed && !peer.facts.installed)
            || (base.reusable_weights() && !peer.reusable_weights())
            || !hinted_identity(b, alternative, intent.ctx_tokens)
            || b.plan["reason"] == "COMPONENT_PENDING"
            || b.plan["reference"] != true
            || (cold && peers.iter().any(|p| p.facts.installed) && !peer.facts.installed)
        {
            continue;
        }
        let enough = |d: &str, field: &str| {
            snapshot[d]
                .as_u64()
                .zip(positive(&pair[field]))
                .is_some_and(|(n, min)| n >= min)
        };
        if !enough("ram_usable", "ramUsable") || (cold && !enough("vram_usable", "vramUsable")) {
            continue;
        }
        let fit = |c: &Choice| {
            let gpu = c.plan["gpuBytes"].as_u64();
            let ram = c.plan["ramBytes"].as_u64();
            if snapshot["unified_memory"] == true {
                ram.is_none()
                    && gpu
                        .is_some_and(|n| n > 0 && n <= snapshot["ram_usable"].as_u64().unwrap_or(0))
            } else {
                gpu.is_some_and(|n| n > 0 && n <= snapshot["vram_usable"].as_u64().unwrap_or(0))
                    && ram.is_some_and(|n| n <= snapshot["ram_usable"].as_u64().unwrap_or(0))
            }
        };
        if !fit(b) || (!cold && !fit(a)) {
            continue;
        }
        let compatible = match b.plan["reason"].as_str() {
            Some("FLASH_UNIFIED") => {
                snapshot["unified_memory"] == true
                    && a.quant == b.quant
                    && b.plan["expertDiskBytes"] == 0
                    && b.plan["hybrid"] == true
            }
            Some("FLASH_PARTIAL_FIT") => {
                a.quant == b.quant
                    && b.plan["expertDiskBytes"] == 0
                    && sha(&alternative["placementSha256"])
                    && (cold || sha(&baseline["placementSha256"]))
                    && b.plan["tableDiskBytes"] == b.plan["ssdBytes"]
                    && b.plan["cpuWork"].is_null()
            }
            Some("MUSE_COARSE_FIT") => {
                b.plan["hybrid"] != true
                    && b.plan["ssdBytes"] == 0
                    && (b.plan["cpuWork"].is_null() || b.plan["cpuWork"] == "selector")
            }
            _ => false,
        };
        if compatible {
            return Some(b.key.clone());
        }
    }
    None
}

// Cross-model timings are meaningful only when every arm passed the same
// reviewed end-to-end task set. An optional failed review invalidates even
// a same-model comparison. Tokens/second is not an input to this decision.
fn quality(arm: &Value, cross_model: bool) -> Option<&str> {
    let Some(q) = arm.get("quality") else {
        return (!cross_model).then_some("");
    };
    if !sha(&q["taskSetSha256"])
        || !["completion", "tools", "format", "longInput"]
            .iter()
            .all(|k| q[*k] == true)
    {
        return None;
    }
    q["taskSetSha256"].as_str()
}

struct Score<'a> {
    candidate: &'a Candidate,
    samples: u64,
    typical: f64,
    tail: f64,
    first: f64,
    error: f64,
}

type Group<'a> = Vec<(usize, String, &'a Value)>;

fn score_group<'a>(
    peers: &[&'a Candidate],
    group: &Group<'_>,
    scenarios: &BTreeMap<String, f64>,
    cross: bool,
    omissions: &mut Omissions,
) -> Option<(i64, Vec<Score<'a>>)> {
    let mut unique = BTreeSet::new();
    let mut counts = vec![0; peers.len()];
    for (position, scenario, _) in group {
        if !unique.insert((*position, scenario)) {
            omissions.record(peers[*position], "EVIDENCE_INCOMPLETE");
        } else {
            counts[*position] += 1;
        }
    }
    if unique.len() != group.len() || unique.len() != peers.len().checked_mul(scenarios.len())? {
        for (peer, count) in peers.iter().zip(counts) {
            if count != scenarios.len() {
                omissions.record(peer, "EVIDENCE_INCOMPLETE");
            }
        }
        return None;
    }
    let mut oldest = i64::MAX;
    let mut task = None;
    let mut valid = true;
    let mut scores: Vec<_> = peers
        .iter()
        .map(|candidate| Score {
            candidate,
            samples: u64::MAX,
            typical: 0.0,
            tail: 0.0,
            first: 0.0,
            error: 0.0,
        })
        .collect();
    for (position, scenario, r) in group {
        let peer = peers[*position];
        let Some(passed) = quality(r, cross) else {
            omissions.record(
                peer,
                if cross && r.get("quality").is_none() {
                    "EVIDENCE_QUALITY_MISSING"
                } else {
                    "EVIDENCE_QUALITY_FAILED"
                },
            );
            valid = false;
            continue;
        };
        if task.is_some_and(|id| id != passed) {
            for peer in peers {
                omissions.record(peer, "EVIDENCE_QUALITY_MISMATCH");
            }
            return None;
        }
        task = Some(passed);
        let date = r["measuredAt"]
            .as_str()
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok());
        let (Some(sample), Some(typical), Some(first), Some(tail), Some(error), Some(date)) = (
            positive(&r["samples"]).filter(|&n| n >= 5),
            r["e2eP50Ms"].as_f64(),
            r["ttftP50Ms"].as_f64(),
            r["e2eP95Ms"].as_f64(),
            r["uncertaintyMs"].as_f64(),
            date,
        ) else {
            omissions.record(peer, "EVIDENCE_INCOMPLETE");
            valid = false;
            continue;
        };
        if r["failures"] != 0
            || r["stable"] != true
            || first <= 0.0
            || first > typical
            || typical > tail
            || error < 0.0
        {
            omissions.record(peer, "EVIDENCE_UNSTABLE");
            valid = false;
            continue;
        }
        oldest = oldest.min(date.timestamp_millis());
        let weight = scenarios[scenario];
        let score = &mut scores[*position];
        score.samples = score.samples.min(sample);
        score.typical += weight * typical;
        score.tail += weight * tail;
        score.first += weight * first;
        score.error += weight * error;
    }
    for s in &scores {
        if !(s.typical + s.error).is_finite() || !s.tail.is_finite() || !s.first.is_finite() {
            omissions.record(s.candidate, "EVIDENCE_UNSTABLE");
            valid = false;
        }
    }
    valid.then_some((oldest, scores))
}

/// Exactly one arm per candidate/scenario in one group. Never pool sources
/// or complete a missing scenario with a different template or workload.
pub(super) fn compare(
    peers: &[&Candidate],
    intent: &Intent,
    snapshot: &Value,
    database: &Value,
    allow_stage: bool,
    omissions: &mut Omissions,
) -> Option<Winner> {
    if peers.len() < 2 || !super::super::backend::metal_evidence_known(snapshot) {
        return None;
    }
    let scenarios = weights(&database["workload"], intent)?;
    let mut positions = BTreeMap::new();
    for (idx, peer) in peers.iter().enumerate() {
        let c = &peer.choice;
        if positions.insert(c.key.as_str(), idx).is_some() {
            return None;
        }
        if c.plan["status"] == "estimated" {
            continue;
        }
        if allow_stage && c.plan["reason"] == "COMPONENT_PENDING" {
            continue;
        }
        if !peer.comparable_partial()
            || c.plan["reference"] != true
            || !sha(&c.plan["placementSha256"])
            || intent.max_ram_mb != 0
            || intent.max_vram_mb != 0
            || peers[0].choice.model_id != c.model_id
            || c.plan["effectiveContext"] != intent.ctx_tokens
        {
            return None;
        }
    }
    let legacy = v1_device(snapshot).map(|v| v.to_string());
    let cross = peers
        .iter()
        .any(|p| p.choice.model_id != peers[0].choice.model_id);
    let mut groups: BTreeMap<(&str, &str), Group<'_>> = BTreeMap::new();
    for arm in database["records"].as_array()? {
        let Some(&position) = arm["packageId"].as_str().and_then(|k| positions.get(k)) else {
            continue;
        };
        let Some(id) = arm["comparisonId"]
            .as_str()
            .filter(|id| !id.is_empty() && id.len() <= 128 && !id.chars().any(char::is_control))
        else {
            continue;
        };
        let Some(source @ ("production" | "research")) = arm["source"].as_str() else {
            continue;
        };
        if arm["ctx"] != intent.ctx_tokens
            || arm["maxVramMb"] != intent.max_vram_mb
            || arm["maxRamMb"] != intent.max_ram_mb
            || !has_identity(
                peers[position],
                arm,
                snapshot,
                legacy.as_deref(),
                allow_stage,
            )
        {
            continue;
        }
        let Some(key) = scenario(&arm["workload"], intent) else {
            continue;
        };
        if scenarios.contains_key(&key) {
            if !features_match(arm, intent) {
                omissions.record(peers[position], "EVIDENCE_FEATURE_MISMATCH");
                continue;
            }
            groups
                .entry((source, id))
                .or_default()
                .push((position, key, arm));
        }
    }
    let (source, id, _, scores) = groups
        .into_iter()
        .filter_map(|((source, id), group)| {
            let (oldest, scores) = score_group(peers, &group, &scenarios, cross, omissions)?;
            Some((source, id, oldest, scores))
        })
        .max_by_key(|(source, _, date, _)| (*source == "production", *date))?;
    // Only intervals containing the smallest upper bound are tied. With
    // three or more builds a wide interval around the fastest median can
    // overlap two mutually disjoint intervals. The slower of those two
    // must not win on tail latency.
    let earliest_upper = scores
        .iter()
        .map(|s| s.typical + s.error)
        .min_by(f64::total_cmp)?;
    // E2E already includes prefill and delivery. Tail and first-token latency
    // break overlapping intervals only, never double-count the first token.
    let best = scores
        .iter()
        .filter(|s| s.typical - s.error <= earliest_upper)
        .min_by(|a, b| {
            a.tail
                .total_cmp(&b.tail)
                .then_with(|| a.first.total_cmp(&b.first))
                .then_with(|| {
                    b.candidate
                        .facts
                        .installed
                        .cmp(&a.candidate.facts.installed)
                })
                .then_with(|| b.samples.cmp(&a.samples))
                .then_with(|| a.typical.total_cmp(&b.typical))
                .then_with(|| a.candidate.choice.key.cmp(&b.candidate.choice.key))
        })?;
    let incumbent = &scores[0];
    Some(Winner {
        key: best.candidate.choice.key.clone(),
        basis: format!(
            "measured:{source}:{id}/mix={}/min-n={}",
            scenarios.len(),
            best.samples
        ),
        clear_gain: best.typical + best.error < incumbent.typical - incumbent.error,
    })
}
