//! A read-only view of install costs. All numbers are recomputed for the
//! selected program and its actual destination before either transfer.
use super::*;
use crate::setup;
use serde_json::json;
use std::net::{Ipv4Addr, TcpListener};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tauri::Emitter;

pub(super) struct CatalogView {
    pub id: String,
    pub evidence: Value,
}

pub(super) fn view(app: &AppHandle) -> Result<CatalogView> {
    let release = distribution::local_catalog(app.clone())?;
    let id = if release.is_null() {
        "bundled"
    } else {
        release["id"].as_str().ok_or("DISTRIBUTION_INVALID")?
    };
    distribution::check(Some(id))?;
    let mut evidence = release["evidence"].clone();
    if !release.is_null() {
        if !evidence.is_object() {
            return Err("DISTRIBUTION_INVALID".into());
        }
        evidence["reference"] = release["reference"].clone();
    }
    Ok(CatalogView {
        id: id.to_owned(),
        evidence,
    })
}

pub(super) fn choose_port(intent: &mut Intent) -> Result<()> {
    if TcpListener::bind((Ipv4Addr::LOCALHOST, intent.api_port)).is_ok() {
        return Ok(());
    }
    if !intent.automatic("apiPort") {
        return Err("PORT_IN_USE".into());
    }
    intent.api_port = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .and_then(|s| s.local_addr())
        .map_err(|_| "PORT_IN_USE")?
        .port();
    Ok(())
}

pub(super) fn fingerprint(snapshot: &Value) -> Result<&str> {
    snapshot["inventory"]["fingerprint"]
        .as_str()
        .filter(|s| {
            s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        })
        .ok_or_else(|| "DEVICE_CHANGED".into())
}

pub(super) async fn probe(
    app: &AppHandle,
    intent: &Intent,
    cancel: &Arc<AtomicBool>,
) -> Result<Value> {
    let snapshot = super::super::probe_for_selection(
        app,
        intent.max_vram_mb,
        intent.max_ram_mb,
        cancel,
    )
    .await?;
    fingerprint(&snapshot)?;
    Ok(snapshot)
}

pub(super) async fn initial_probe(
    app: &AppHandle,
    intent: &mut Intent,
    cancel: &Arc<AtomicBool>,
) -> Result<Value> {
    let snapshot = probe(app, intent, cancel).await?;
    if !intent.resolve_limits(&snapshot)? {
        return Ok(snapshot);
    }
    let capped = probe(app, intent, cancel).await?;
    if fingerprint(&snapshot)? != fingerprint(&capped)?
        || ["vram_total", "ram_total", "unified_memory"]
            .iter()
            .any(|key| snapshot[*key] != capped[*key])
    {
        return Err("DEVICE_CHANGED".into());
    }
    Ok(capped)
}

#[derive(Clone)]
pub(super) struct Cost {
    pub model: weights::Inventory,
    pub component: components::Status,
    pub prepare_bytes: u64,
    pub reviewed_change: bool,
    pub gap: Gaps,
    pub available: Option<u64>,
}

fn shortage(need: u64, available: Option<u64>) -> Result<u64> {
    if need == 0 {
        return Ok(0);
    }
    Ok(need.saturating_sub(available.ok_or("DISK_UNAVAILABLE")?))
}

// Attach only the shortfall to the preview. Absolute paths, mount names
// and the per-component inventory stay in the host.
#[derive(Clone, Debug, Default, serde::Serialize, PartialEq, Eq)]
pub(super) struct Gaps {
    pub model: u64,
    pub data: u64,
    pub mounted: Vec<u64>,
}

impl Gaps {
    pub(super) fn total(&self) -> u64 {
        self.mounted
            .iter()
            .copied()
            .fold(self.model.saturating_add(self.data), u64::saturating_add)
    }
}

pub(super) struct Demand {
    pub required: u64,
    pub available: Option<u64>,
    pub root: bool,
    pub with_data: Option<bool>,
}

// Weights and conversion scratch are grouped by destination volume. The
// component archives expand before weights start, then only the installed
// bytes remain. Charge the larger of those two peaks exactly once.
pub(super) fn peaks(
    volumes: impl IntoIterator<Item = Demand>,
    component: &components::Status,
) -> Result<Gaps> {
    let mut gaps = Gaps::default();
    let needs_data = component.required_bytes != 0 || component.installed_bytes != 0;
    let mut charged = false;
    let mut root_seen = false;
    for v in volumes {
        if v.required == 0 {
            continue;
        }
        let shared = needs_data && v.with_data.ok_or("DISK_UNAVAILABLE")?;
        let missing = if shared {
            if charged {
                return Err("DISK_UNAVAILABLE".into());
            }
            charged = true;
            let free = v.available.zip(component.available).map(|(a, b)| a.min(b));
            let together = component
                .installed_bytes
                .checked_add(v.required)
                .ok_or("DISK_SPACE")?;
            shortage(component.required_bytes.max(together), free)?
        } else {
            shortage(v.required, v.available)?
        };
        if v.root {
            if root_seen {
                return Err("DISK_UNAVAILABLE".into());
            }
            root_seen = true;
            gaps.model = missing;
        } else if missing > 0 {
            gaps.mounted.push(missing);
        }
    }
    if needs_data && !charged {
        gaps.data = shortage(component.required_bytes, component.available)?;
    }
    Ok(gaps)
}

#[cfg(test)]
pub(super) fn peak(
    model: u64,
    available: Option<u64>,
    component: &components::Status,
) -> Result<Gaps> {
    peaks(
        [Demand {
            required: model,
            available,
            root: true,
            with_data: component.same_model_volume,
        }],
        component,
    )
}

impl Cost {
    pub(super) fn inventory_facts(&self) -> selection::Facts {
        selection::Facts {
            model_bytes: Some(self.model.remaining),
            component_bytes: Some(self.component.remaining),
            weights_ready: self.model.ready,
            installed: self.model.ready && self.component.ready,
            ..Default::default()
        }
    }

    // The preview labels the model, independently of whether a program
    // update is pending. Keep this observation out of planner receipts.
    pub(super) fn preview_plan(&self, choice: &Choice) -> Value {
        let mut plan = choice.plan.clone();
        plan["installed"] = self.model.ready.into();
        plan
    }

    pub fn remaining(&self) -> u64 {
        self.component
            .remaining
            .saturating_add(self.model.remaining)
    }
    pub fn restart(&self) -> u64 {
        self.component.restart.saturating_add(self.model.restart)
    }
    pub fn require_room(&self) -> Result<()> {
        // Making room cannot authorize a download from an expired snapshot.
        // Complete local files still qualify for verification and conversion.
        if self.remaining() > 0 {
            distribution::ensure_fetch()?;
        }
        if self.gap.total() != 0 {
            return Err("DISK_SPACE".into());
        }
        Ok(())
    }
}

struct Inventory<'a> {
    app: &'a AppHandle,
    dir: &'a Path,
    available: Option<u64>,
    cancel: &'a AtomicBool,
    components: HashMap<PathBuf, components::Status>,
}

impl<'a> Inventory<'a> {
    fn new(app: &'a AppHandle, dir: &'a Path, cancel: &'a AtomicBool) -> Self {
        Self {
            app,
            dir,
            available: setup::volume_space(dir).ok(),
            cancel,
            components: HashMap::new(),
        }
    }

    fn inspect(&mut self, choice: &Choice, intent: &Intent) -> Result<Cost> {
        let selection = ServicePin::new(choice, intent).selection(choice.cc);
        distribution::check_components(&selection.pin()?.digests)
            .map_err(|_| "DISTRIBUTION_REVOKED")?;
        let profile = selection.profile()?;
        let exe =
            super::super::native_program(&profile, choice.cc, &super::super::runtime_target())?;
        let component = match self.components.get(&exe) {
            Some(status) => status.clone(),
            None => {
                let release = distribution::active();
                let plan = components::plan(self.app, &exe, release.as_deref())?;
                let status = plan.inspect_with(self.dir, self.cancel)?;
                self.components.insert(exe.clone(), status.clone());
                status
            }
        };
        let model = weights::inventory(&choice.key, self.dir)?;
        let prepare = if model.ready && choice.plan["prepared"] == true {
            0
        } else {
            profile.prepare.checked_mul(1 << 20).ok_or("DISK_SPACE")?
        };
        let volumes = model.disk_requirements(prepare)?;
        let mut destinations = Vec::with_capacity(volumes.len());
        let mut remaining = model
            .required_bytes
            .checked_add(prepare)
            .ok_or("DISK_SPACE")?;
        for volume in volumes {
            let root = setup::same_volume(&volume.directory, self.dir).ok_or("DISK_UNAVAILABLE")?;
            let with_data = if root {
                component.same_model_volume
            } else if component.required_bytes == 0 && component.installed_bytes == 0 {
                None
            } else {
                setup::same_volume(&volume.directory, &components::storage(self.app)?)
            };
            let free = if root {
                self.available.map(|bytes| bytes.min(volume.available))
            } else {
                Some(volume.available)
            };
            remaining = remaining
                .checked_sub(volume.required_bytes)
                .ok_or("DISK_UNAVAILABLE")?;
            destinations.push(Demand {
                required: volume.required_bytes,
                available: free,
                root,
                with_data,
            });
        }
        if remaining != 0 {
            return Err("DISK_UNAVAILABLE".into());
        }
        let gap = peaks(destinations, &component)?;
        Ok(Cost {
            model,
            component,
            prepare_bytes: prepare,
            reviewed_change: crate::desktop_bridge::reviewed_change(
                &exe,
                &choice.key,
                intent.ctx_tokens,
            ),
            gap,
            available: self.available,
        })
    }
}

pub(super) async fn inspect(
    app: &AppHandle,
    intent: &Intent,
    job: &Job,
    choice: &Choice,
) -> Result<Cost> {
    let (app, intent, cancel, choice) = (
        app.clone(),
        intent.clone(),
        job.cancel.clone(),
        choice.clone(),
    );
    let cost = tauri::async_runtime::spawn_blocking(move || {
        Inventory::new(&app, Path::new(&intent.model_dir), &cancel).inspect(&choice, &intent)
    })
    .await
    .map_err(|_| "COMPONENT_UNAVAILABLE")??;
    job.check()?;
    cost.require_room()?;
    Ok(cost)
}

pub(super) struct Ranked {
    pub choices: Vec<Choice>,
    pub costs: HashMap<String, Cost>,
}

/// Compare only candidates whose inventory permits the next step. A failed
/// trial or a native allocation exceeding a changed live pool cannot make the
/// group look viable and hide the disk deficit of an otherwise usable plan.
/// Coarse estimates keep their original uncertainty and full review.
pub(super) fn available_candidates(
    rows: Vec<Choice>,
    facts: &HashMap<String, selection::Facts>,
    costs: &HashMap<String, Cost>,
    reasons: &mut audit::Reasons,
) -> (Vec<Choice>, Option<String>) {
    let mut candidates = Vec::new();
    let mut short = Vec::new();
    let mut first = None;
    let mut fits = false;
    for row in rows {
        if row.plan["status"] == "blocked" || facts.get(&row.key).is_some_and(|f| f.failed) {
            if row.plan["status"] == "blocked" && row.plan["reason"] == "DISK_SPACE" {
                if let Some(gap) = row.plan["metadataGapBytes"].as_u64() {
                    reasons.metadata_gap_bytes =
                        Some(reasons.metadata_gap_bytes.map_or(gap, |n| n.min(gap)));
                }
            }
            // Keep these rows for the selector's precise rejection codes.
            candidates.push(row);
            continue;
        }
        let result = match costs.get(&row.key) {
            _ if row.plan["status"] == "unknown"
                && row.plan["reason"] == "RESOURCE_SNAPSHOT_CONFLICT" =>
            {
                Err("RESOURCE_SNAPSHOT_CONFLICT".to_owned())
            }
            Some(cost) => match cost.require_room() {
                Err(reason) if reason == "DISK_SPACE" => {
                    short.push((cost.gap.total(), row));
                    continue;
                }
                result => result,
            },
            None => Err("COMPONENT_UNAVAILABLE".to_owned()),
        };
        match result {
            Ok(()) => {
                fits = true;
                candidates.push(row);
            }
            Err(reason) => {
                first.get_or_insert_with(|| reason.clone());
                reasons.rejected.push((row.key, reason));
            }
        }
    }
    // The batch already honors explicit choices. When nothing fits, show
    // the smallest actionable *peak* deficit among the remaining plans.
    // Compare tied plans as usual, without letting a favored large package
    // inflate the amount the user is asked to free. Execution still calls
    // require_room() before binding or fetching anything.
    let minimum = if fits {
        0
    } else {
        short.iter().map(|(gap, _)| *gap).min().unwrap_or(0)
    };
    for (gap, row) in short {
        if gap == minimum {
            candidates.push(row);
        } else {
            reasons.rejected.push((row.key, "DISK_SPACE".into()));
        }
    }
    (candidates, first)
}

fn generation(cancel: &AtomicBool, revision: u64) -> Result<()> {
    if cancel.load(Ordering::Acquire) || LATEST_PLAN.load(Ordering::Acquire) != revision {
        return Err(CHANGED.into());
    }
    Ok(())
}

// One sparse header/index set, for an already verified native planner only.
// The range reader caps this at 64 KiB + 64 MiB of verified data for one
// asset and shares a deadline across sources. Never refresh on sampling.
const BACKGROUND_INTERVAL: Duration = Duration::from_secs(300);

pub(super) fn claim_metadata(last: &mut Option<Instant>, now: Instant) -> bool {
    if last.is_some_and(|time| now.saturating_duration_since(time) < BACKGROUND_INTERVAL) {
        return false;
    }
    *last = Some(now);
    true
}

fn refresh_metadata(
    app: AppHandle,
    intent: &Intent,
    ranked: &Ranked,
    snapshot: Value,
    catalog: String,
    cancel: Arc<AtomicBool>,
    revision: u64,
) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let Some(choice) = ranked.choices.iter().find(|choice| {
        choice.plan["metadataPending"] == true
            && choice.plan["reason"] == "METADATA_UNAVAILABLE"
            && ranked.costs.get(&choice.key).is_some_and(|cost| {
                cost.component.ready && !cost.model.ready && cost.gap.total() == 0
            })
            && super::super::standard_identity(&choice.key)
                .is_some_and(|(id, quant)| id == choice.model_id && quant == choice.quant)
    }) else {
        return;
    };
    let pin = ServicePin::new(choice, intent);
    let selection = pin.selection(choice.cc);
    let (dir, gpu, ram) = (
        intent.model_dir.clone(),
        intent.max_vram_mb,
        intent.max_ram_mb,
    );
    tauri::async_runtime::spawn(async move {
        // Starting a deployment or changing a control retires this preview.
        // Never carry an API credential into a background task.
        tokio::time::sleep(Duration::from_millis(500)).await;
        let Ok(grant) = selection.pin() else { return };
        let current = || {
            generation(&cancel, revision).is_ok()
                && distribution::check(Some(&catalog)).is_ok()
                && distribution::check_components(&grant.digests).is_ok()
                && distribution::ensure_fetch().is_ok()
        };
        if !current()
            || !LAST
                .lock()
                .is_ok_and(|mut t| claim_metadata(&mut t, Instant::now()))
        {
            return;
        }
        let result = super::super::preflight_scoped(
            app.clone(),
            pin.model_id,
            Some(dir),
            Some(catalog.clone()),
            pin.quant,
            pin.ctx_tokens,
            gpu,
            ram,
            Some(pin.package_key.clone()),
            false,
            snapshot,
            revision,
            false,
            None,
        )
        .await;
        if current()
            && result.is_ok_and(|rows| {
                rows.as_array().is_some_and(|rows| rows.len() == 1)
                    && rows[0]["key"] == pin.package_key
                    && !matches!(
                        rows[0]["reason"].as_str(),
                        Some(
                            "METADATA_UNAVAILABLE"
                                | "PLAN_TIMEOUT"
                                | "DISK_SPACE"
                                | "DISK_UNAVAILABLE"
                        )
                    )
            })
        {
            // A notification is just an invalidation. The fresh preview and
            // eventual launch both read and verify their own local receipts.
            let _ = app.emit("local-preview-updated", revision);
        }
    });
}

pub(super) async fn rank(
    app: &AppHandle,
    intent: &Intent,
    view: &CatalogView,
    snapshot: &Value,
    history: &distribution::History,
    cancel: &Arc<AtomicBool>,
    revision: u64,
    reasons: &mut audit::Reasons,
) -> Result<Ranked> {
    let rows = selection::batch(
        app,
        intent,
        &view.id,
        snapshot,
        true,
        cancel,
        revision,
        &mut reasons.rejected,
    )
    .await?;
    generation(cancel, revision)?;
    let (host, request, flag, history) =
        (app.clone(), intent.clone(), cancel.clone(), history.clone());
    let (rows, facts, costs, obstacles) =
        tauri::async_runtime::spawn_blocking(move || -> Result<_> {
            let mut inventory = Inventory::new(&host, Path::new(&request.model_dir), &flag);
            let mut facts = HashMap::new();
            let mut costs = HashMap::new();
            let mut candidates = Vec::with_capacity(rows.len());
            let mut obstacles = Vec::new();
            let retain = crate::desktop_bridge::prefer_existing();
            for choice in rows {
                generation(&flag, revision)?;
                if choice.plan["status"] == "blocked" {
                    candidates.push(choice);
                    continue;
                }
                let cost = match inventory.inspect(&choice, &request) {
                    Ok(cost) => cost,
                    Err(reason) => {
                        obstacles.push((choice.key.clone(), reason));
                        continue;
                    }
                };
                let last_good = history.last_good.as_ref() == Some(&choice.binding_digest);
                let retained_build = choice.retains(&request, &history);
                let fact = selection::Facts {
                    last_good,
                    retained_build,
                    previous_good: history.previous_good.as_ref() == Some(&choice.binding_digest),
                    previous_model: history.last_model.as_ref() == Some(&choice.model_id),
                    failed: choice.failed(&request, &history),
                    retain_service: retain && (last_good || retained_build || cost.reviewed_change),
                    ..cost.inventory_facts()
                };
                facts.insert(choice.key.clone(), fact);
                costs.insert(choice.key.clone(), cost);
                candidates.push(choice);
            }
            Ok((candidates, facts, costs, obstacles))
        })
        .await
        .map_err(|_| "PLAN_UNAVAILABLE")??;
    generation(cancel, revision)?;
    distribution::check(Some(&view.id))?;
    let obstacle = obstacles.first().map(|(_, reason)| reason.clone());
    reasons.rejected.extend(obstacles);
    let (rows, unavailable) = available_candidates(rows, &facts, &costs, reasons);
    let decision = selection::rank(intent, snapshot, rows, &facts, &view.evidence)?;
    let first_rejected = decision.rejected.first().map(|(_, why)| why.clone());
    reasons.rejected.extend(decision.rejected);
    reasons.evidence.extend(decision.evidence_rejected);
    if decision.choices.is_empty() {
        return Err(unavailable
            .or(obstacle)
            .or(first_rejected)
            .unwrap_or_else(|| "NO_COMPATIBLE_PACKAGE".into()));
    }
    Ok(Ranked {
        choices: decision.choices,
        costs,
    })
}

pub(super) async fn preview(
    app: AppHandle,
    mut intent: Intent,
    cancel: Arc<AtomicBool>,
    revision: u64,
    reasons: &mut audit::Reasons,
) -> Result<Value> {
    let view = view(&app)?;
    let history = distribution::read_history(&app)?;
    intent.preserve_service(&history)?;
    choose_port(&mut intent)?;
    let snapshot = initial_probe(&app, &mut intent, &cancel).await?;
    let ranked = rank(
        &app, &intent, &view, &snapshot, &history, &cancel, revision, reasons,
    )
    .await?;
    let first = ranked.choices.first().ok_or("NO_COMPATIBLE_PACKAGE")?;
    let cost = ranked
        .costs
        .get(&first.key)
        .ok_or("COMPONENT_UNAVAILABLE")?;
    generation(&cancel, revision)?;
    refresh_metadata(app, &intent, &ranked, snapshot, view.id, cancel, revision);
    Ok(json!({
        "revision": revision,
        "pin": ServicePin::new(first, &intent), "plan": cost.preview_plan(first), "basis": first.basis,
        "remaining": cost.remaining(), "restart": cost.restart(),
        "gap": cost.gap.total(), "volumeGaps": cost.gap, "available": cost.available
    }))
}
