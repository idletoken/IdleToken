//! Only this module can turn a ranked proposal into a session. Every transfer
//! is awaited, including after cancellation. The immutable catalog outlives
//! each candidate, the running child and its final reap.
use super::planning::{self, CatalogView, Cost, Ranked};
use super::*;
use std::{collections::HashSet, path::PathBuf, time::Duration};

const REVIEW: &str = "COMPONENT_REVIEW";
const NEW_BUILD_LIMIT: usize = 3;
const LAUNCH_FAILED: &str = "TRIAL_FAILED";

// A complete local file can seed an offline plan, but it never replaces
// the first configuration receipt required by the subsequent full review.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReviewMode {
    Plan,
    LocalPlan,
    Full,
}

#[derive(Default)]
pub(super) struct Budget {
    seen: HashSet<String>,
    new: usize,
    fallback: bool,
    weights: Option<String>,
    transfer_failed: bool,
    repaired: bool,
    changed_device: bool,
    refreshed_layout: bool,
    reprobed_memory: bool,
    postponed: Option<String>,
}

impl Budget {
    pub(super) fn admit(
        &mut self,
        key: &str,
        fallback: bool,
        digest: &str,
        remaining: u64,
    ) -> bool {
        if self.seen.contains(key) || !self.can_fetch(digest, remaining) {
            return false;
        }
        if fallback && !self.fallback {
            self.fallback = true;
        } else if self.new < NEW_BUILD_LIMIT {
            self.new += 1;
        } else {
            return false;
        }
        self.seen.insert(key.into());
        true
    }
    fn can_fetch(&self, digest: &str, remaining: u64) -> bool {
        remaining == 0
            || (!self.transfer_failed && self.weights.as_deref().map_or(true, |a| a == digest))
    }
    pub(super) fn refuse_more_weights(&mut self) {
        self.transfer_failed = true;
    }

    // A healthy, uncommitted candidate may yield to a newly preferred
    // peer once. Reserve one attempt for each. Never enlarge the budget
    // or reopen the weight transfer path if that peer proves unusable.
    pub(super) fn can_postpone(&self) -> bool {
        self.postponed.is_none() && self.new + 2 <= NEW_BUILD_LIMIT
    }

    pub(super) fn prioritize_history(&self, recovering: bool) -> bool {
        // A deferred candidate can itself be the previous good build.
        // Re-evaluate the newly preferred alternative before that build.
        recovering || self.postponed.is_none()
    }

    pub(super) fn reserved_candidate(&self) -> Option<&str> {
        self.postponed
            .as_deref()
            .filter(|key| self.new + 1 == NEW_BUILD_LIMIT && !self.seen.contains(*key))
    }

    pub(super) fn postpone(&mut self, key: &str) {
        if self.can_postpone() && self.seen.remove(key) {
            self.postponed = Some(key.to_owned());
            self.refuse_more_weights();
        }
    }
    pub(super) fn transfer(&mut self, digest: &str, remaining: u64) -> Result<()> {
        if !self.can_fetch(digest, remaining) {
            return Err("WEIGHTS_CHANGED".into());
        }
        if remaining > 0 {
            self.weights = Some(digest.into());
        }
        Ok(())
    }
    pub(super) fn repair(&mut self) -> bool {
        !std::mem::replace(&mut self.repaired, true)
    }

    // One repeat across the entire click, including any device change,
    // recovery or alternate build. Never fetch or downgrade a full check.
    fn repeat_memory(
        &mut self,
        mode: ReviewMode,
        missing: bool,
        error: &str,
    ) -> Option<ReviewMode> {
        if !missing || error != "MEMORY_PLAN_MISSING" || self.reprobed_memory {
            return None;
        }
        self.reprobed_memory = true;
        Some(match mode {
            ReviewMode::Plan | ReviewMode::LocalPlan => ReviewMode::LocalPlan,
            ReviewMode::Full => ReviewMode::Full,
        })
    }

    // A matching coordinator can reject a plan if live placement changed
    // after full review. This permits one local-only review per click.
    pub(super) fn refresh_layout(&mut self, error: &str, child: bool, recovery: bool) -> bool {
        if error != "REVIEW_CHANGED" || !child || recovery || self.refreshed_layout {
            return false;
        }
        self.refreshed_layout = true;
        self.refuse_more_weights();
        true
    }

    // A physical device change invalidates all previous receipts. It does
    // not authorize a second set of model data, more retries, or removal
    // of any pin. A second change during this click is a hard stop.
    pub(super) fn change_device(
        &mut self,
        intent: &Intent,
        before: &str,
        after: &str,
    ) -> Result<()> {
        if self.changed_device || before == after || !intent.automatic_choice() {
            return Err("DEVICE_CHANGED".into());
        }
        self.changed_device = true;
        self.seen.clear();
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn missing_memory_repeats_only_locally_once_and_never_resets_transfer_limits() {
    use ReviewMode::*;
    for (initial, next) in [(Plan, LocalPlan), (LocalPlan, LocalPlan), (Full, Full)] {
        let mut budget = Budget::default();
        assert!(budget.admit("selected", false, "digest", 1));
        budget.refuse_more_weights();
        assert_eq!(budget.repeat_memory(initial, false, "MEMORY_PLAN_MISSING"), None);
        assert_eq!(budget.repeat_memory(initial, true, "DEVICE_CHANGED"), None);
        assert_eq!(
            budget.repeat_memory(initial, true, "MEMORY_PLAN_MISSING"),
            Some(next)
        );
        assert_eq!(budget.repeat_memory(Full, true, "MEMORY_PLAN_MISSING"), None);
        assert!(!budget.admit("selected", false, "digest", 0));
        assert!(budget.transfer("digest", 1).is_err());
    }
}

// Even if a shard disappears between ranking and the second inspection,
// an optional upgrade is never a reason to download model data.
pub(super) fn check_upgrade_bytes(local_only: bool, remaining: u64) -> Result<()> {
    if local_only && remaining != 0 {
        return Err("FILES_CHANGED".into());
    }
    Ok(())
}

// Freeing memory or space and reconnecting a network or volume should
// allow another click immediately. None of these is a failed backend trial.
pub(super) fn record_failure(error: &str) -> bool {
    !matches!(
        error,
        "UPGRADE_DEFERRED" | "PREVIOUS_FAILURE" | "REVIEW_CHANGED" | "PROCESS_STOP_FAILED"
    ) && !matches!(
        classify(error),
        "DISK_SPACE"
            | "DISK_UNAVAILABLE"
            | "DISTRIBUTION_EXPIRED"
            | "RESOURCE_SNAPSHOT_CONFLICT"
            | "RESOURCE_INSUFFICIENT"
            | "RESOURCE_LIMIT"
            | "NETWORK_UNAVAILABLE"
            | "COMPONENT_DOWNLOAD_FAILED"
            | "COMPONENT_CACHE_UNSAFE"
            | "COMPONENT_CACHE_ERROR"
            | "WEIGHTS_FILE_CONFLICT"
            | "FILES_CHANGED"
            | "WEIGHTS_FAILED"
    )
}

struct Task {
    app: AppHandle,
    intent: Intent,
    view: CatalogView,
    job: Job,
    journal: Arc<Mutex<distribution::Installation>>,
    directory: Arc<weights::DirectoryLock>,
    device: String,
    requested_limits: (u64, u64),
    user_features: Vec<String>,
    attempt: u64,
    budget: Budget,
    rebound_peers: Vec<(PathBuf, String)>,
    child: Arc<AtomicBool>,
    recovery: Option<Recovery>,
}

// Only an already installed, authorized, previously healthy build can
// replace a published instance. Never carry an HTTP request, a receipt,
// assist approval or a sharing grant across the process boundary.
struct Recovery {
    weights: String,
    probe: Option<selection::RecoveryProbe>,
}

impl Recovery {
    fn allows(&self, choice: &Choice, cost: &Cost, stable: bool) -> bool {
        stable
            && self.weights == choice.weights_digest
            && cost.component.ready
            && cost.model.ready
            && cost.remaining() == 0
    }
}

fn known(history: &distribution::History, binding: &str) -> bool {
    history.last_good.as_deref() == Some(binding)
        || history.previous_good.as_deref() == Some(binding)
}

pub(super) fn classify(reason: &str) -> &'static str {
    match reason {
        "COMPONENT_DISK_SPACE" | "WEIGHTS_DISK_SPACE" => "DISK_SPACE",
        "COMPONENT_INDEX_INVALID" | "COMPONENT_MISSING" => "COMPONENT_UNAVAILABLE",
        "FEATURE_UNAVAILABLE" => "CAPABILITY_MISMATCH",
        "REVIEW_CHANGED" | "PLAN_MISMATCH" | "MUSE_PLAN_MISMATCH" | "DEEPSEEK_PLAN_MISMATCH"
        | "MODEL_MISMATCH" | "PRECISION_MISMATCH" => "COMPONENT_REVIEW",
        "CONTEXT_UNSUPPORTED" => "CONTEXT_MISMATCH",
        "DEVICE_MISMATCH" | "DEVICE_UNSUPPORTED" | "[LOCAL_CONFIG] DEVICE_UNSUPPORTED" => {
            "UNSUPPORTED_DEVICE"
        }
        "DRIVER_TOO_OLD" => "DRIVER_UPDATE_REQUIRED",
        "RESOURCE_LIMIT_UNSUPPORTED" | "RESOURCE_CAP_UNSUPPORTED" | "CAP_UNSUPPORTED" => {
            "RESOURCE_LIMIT"
        }
        "PLAN_INCOMPLETE" | "PREFLIGHT_INCOMPLETE" | "PREFLIGHT_INVALID" | "PLAN_INVALID"
        | "PLAN_DIAGNOSTIC" | "MEMORY_PLAN_MISSING" | "NATIVE_PARTIAL_FIT_DSPARK" => {
            "INCOMPLETE_PLAN"
        }
        "PLAN_TIMEOUT" | "PLANNER_UNAVAILABLE" => "PLAN_UNAVAILABLE",
        "INVALID_DEVICE_SNAPSHOT" => "DEVICE_CHANGED",
        "DISTRIBUTION_STORAGE" => "DISTRIBUTION_INVALID",
        "WEIGHTS_CHANGED" => "FILES_CHANGED",
        "WEIGHTS_INCOMPLETE" => "WEIGHTS_FAILED",
        "METADATA_UNAVAILABLE" | "DISTRIBUTION_UNAVAILABLE" => "NETWORK_UNAVAILABLE",
        s if s.starts_with("[WEIGHTS_FILE_CONFLICT]") => "WEIGHTS_FILE_CONFLICT",
        s if s.starts_with("[WEIGHTS_SHA256_MISMATCH]")
            || s.starts_with("[WEIGHTS_ASSET_INVALID]") =>
        {
            "WEIGHTS_INVALID"
        }
        s if s.starts_with("[WEIGHTS_") => "WEIGHTS_FAILED",
        s if s.starts_with("[LOCAL_RUNTIME_MISSING]") => "LOCAL_RUNTIME_MISSING",
        _ => safe_error(reason),
    }
}

impl Task {
    fn journal(&self) -> Result<MutexGuard<'_, distribution::Installation>> {
        self.journal
            .lock()
            .map_err(|_| "INSTALLATION_INVALID".into())
    }

    async fn check_device(&self) -> Result<Value> {
        self.job.check()?;
        distribution::check(Some(&self.view.id))?;
        let snapshot = planning::probe(&self.app, &self.intent, &self.job.cancel).await?;
        self.job.check()?;
        if self.device != planning::fingerprint(&snapshot)? {
            return Err("DEVICE_CHANGED".into());
        }
        Ok(snapshot)
    }

    // The old address and model are now observable by callers, even before
    // an application-copy receipt. Hold them fixed for the repair attempt.
    fn recover(&mut self, choice: &Choice, generation: u64) -> Result<()> {
        if self.recovery.is_some() {
            return Err(LAUNCH_FAILED.into());
        }
        let record = self.journal()?;
        let history = record.history();
        let probe = if history.last_good.is_none() && history.previous_good.is_none() {
            Some(record.recovery_probe(&choice.binding_digest).ok_or(LAUNCH_FAILED)?)
        } else {
            None
        };
        drop(record);
        self.intent.model_id = Some(choice.model_id.clone());
        self.intent.quant = Some(choice.quant.clone());
        for field in ["apiPort", "modelId", "quant"] {
            if self.intent.automatic(field) {
                self.intent
                    .origins
                    .insert(field.into(), "legacy-preserved".into());
            }
        }
        self.intent.preserve_service(&history)?;
        // The live receipt describes everything B *offers*. An older A
        // need only meet the user's requirements and actual app needs.
        // A use just before a crash may have missed the final stats poll.
        // In that case a one-way hint can veto recovery. It cannot add
        // privileges, confirm usage or blacklist an untried A.
        let mask = engine::recovery_mask(&self.app, generation);
        if !health::covers_use(mask, &self.intent.required_features) {
            return Err(LAUNCH_FAILED.into());
        }
        self.budget.refuse_more_weights();
        self.recovery = Some(Recovery {
            weights: choice.weights_digest.clone(),
            probe,
        });
        Ok(())
    }

    async fn watch(&self, choice: &Choice, mut ready: health::Ready) -> Result<u64> {
        loop {
            self.job.check()?;
            distribution::check_pin(&choice.key, choice.cc, self.intent.ctx_tokens)?;
            if !engine::managed_coord(&self.app).is_some_and(|now| ready.run.same_run(&now))
                || ready
                    .observe(&self.app, &self.journal, &choice.binding_digest)
                    .await
                    .is_err()
            {
                READY_PID.store(0, Ordering::Release);
                self.job.update(self.attempt, |report| {
                    report.phase = Phase::Selecting;
                    report.pid = None;
                    report.pin = None;
                    report.plan = None;
                })?;
                return Ok(ready.run.generation());
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    // Called only after the previous child is reaped, any tentative
    // installation is aborted and its attempt grant has been released.
    async fn change_device(&mut self) -> Result<Value> {
        self.job.check()?;
        if !self.intent.automatic_choice() || self.budget.changed_device {
            return Err("DEVICE_CHANGED".into());
        }
        distribution::check(Some(&self.view.id))?;
        let mut next = self.intent.clone();
        // Normalizing a unified pool on the previous machine must not
        // overwrite independent limits on a newly detected discrete GPU.
        (next.max_vram_mb, next.max_ram_mb) = self.requested_limits;
        let snapshot = planning::initial_probe(&self.app, &mut next, &self.job.cancel).await?;
        self.job.check()?;
        let fingerprint = planning::fingerprint(&snapshot)?;
        self.budget
            .change_device(&next, &self.device, fingerprint)?;
        self.device = fingerprint.into();
        self.intent = next;
        Ok(snapshot)
    }

    async fn rank(&self, snapshot: &Value, reasons: &mut audit::Reasons) -> Result<Ranked> {
        let history = self.journal()?.history();
        let revision = self.job.next_revision()?;
        // Use the local inventory for ranking. A winner can ask for its
        // bounded planning metadata when the native program is ready.
        planning::rank(
            &self.app,
            &self.intent,
            &self.view,
            snapshot,
            &history,
            &self.job.cancel,
            revision,
            reasons,
        )
        .await
    }

    fn bind(&mut self, choice: &Choice, phase: Phase) -> Result<()> {
        self.job.check()?;
        let next = self.attempt + 1;
        let pin = ServicePin::new(choice, &self.intent);
        let grant = pin.selection(choice.cc).pin()?;
        distribution::bind_attempt(self.job.id, next, grant)?;
        self.job.update(self.attempt, |r| {
            r.attempt_id = next;
            r.phase = phase;
            r.pin = Some(pin);
            r.plan = Some(choice.plan.clone());
            r.done_bytes = None;
            r.total_bytes = None;
            r.metadata_gap_bytes = None;
        })?;
        self.attempt = next;
        Ok(())
    }

    fn renew(&mut self, choice: &Choice, phase: Phase) -> Result<()> {
        distribution::release_attempt(self.job.id, self.attempt)?;
        self.bind(choice, phase)
    }

    async fn prepare_program(&self, choice: &Choice, cost: &Cost) -> Result<()> {
        if self
            .recovery
            .as_ref()
            .is_some_and(|r| !r.allows(choice, cost, true))
        {
            return Err("COMPONENT_CHANGED".into());
        }
        let pin = ServicePin::new(choice, &self.intent);
        let selection = pin.selection(choice.cc);
        let profile = selection.profile()?;
        let target = super::super::runtime_target();
        let device = self.check_device().await?;
        if !super::super::device_matches(&profile, choice.cc, &device, &target) {
            return Err("DEVICE_CHANGED".into());
        }
        let exe = super::super::native_program(&profile, choice.cc, &target)?;
        let (app, job, attempt) = (self.app.clone(), self.job.clone(), self.attempt);
        let status = cost.component.clone();
        let (remaining, restart) = (status.remaining, status.restart);
        self.job.update(attempt, |r| {
            r.phase = Phase::Preparing;
            r.done_bytes = Some(restart.saturating_sub(remaining));
            r.total_bytes = Some(restart);
        })?;
        tauri::async_runtime::spawn_blocking(move || {
            job.check()?;
            super::super::runtime(&app)?;
            distribution::check_pin(&selection.package_key, selection.cc, selection.ctx)?;
            let release = distribution::active();
            let plan = components::plan(&app, &exe, release.as_deref())?;
            plan.prepare_with(&status, &job.cancel, &|event| {
                progress(&job, attempt, Phase::Preparing, event);
            })?;
            job.check()
        })
        .await
        .map_err(|_| "COMPONENT_UNAVAILABLE")?
    }

    async fn review_row(&self, choice: &Choice, mode: ReviewMode) -> Result<(Value, Value)> {
        self.job.check()?;
        self.directory
            .check_root(Path::new(&self.intent.model_dir))?;
        let full = matches!(mode, ReviewMode::Full);
        let snapshot = self.check_device().await?;
        let ctx = self.intent.ctx_tokens;
        distribution::check_pin(&choice.key, choice.cc, ctx)?;
        let revision = self.job.next_revision()?;
        let mut pending = std::pin::pin!(super::super::preflight_scoped(
            self.app.clone(),
            choice.model_id.clone(),
            Some(self.intent.model_dir.clone()),
            Some(self.view.id.clone()),
            choice.quant.clone(),
            ctx,
            self.intent.max_vram_mb,
            self.intent.max_ram_mb,
            Some(choice.key.clone()),
            !matches!(mode, ReviewMode::Plan),
            snapshot.clone(),
            revision,
            full,
            None,
        ));
        let rows = loop {
            match tokio::time::timeout(Duration::from_millis(100), pending.as_mut()).await {
                Ok(result) => break result?,
                Err(_) if self.job.check().is_err() => {
                    let _ = LATEST_PLAN.compare_exchange(
                        revision,
                        revision.wrapping_add(1),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                    let _ = pending.await;
                    return Err(CANCELLED.into());
                }
                Err(_) => (),
            }
        };
        self.job.check()?;
        let row = rows
            .as_array()
            .filter(|v| v.len() == 1)
            .and_then(|v| v.first())
            .ok_or(REVIEW)?
            .clone();
        Ok((snapshot, row))
    }

    async fn review(&mut self, choice: &mut Choice, mut mode: ReviewMode) -> Result<Value> {
        let snapshot = loop {
            let (snapshot, row) = self.review_row(choice, mode).await?;
            let deficit = row["metadataGapBytes"].as_u64();
            let missing = choice.missing_local_memory(&row);
            match selection::recheck(choice, &self.intent, &snapshot, row) {
                Ok(()) => break snapshot,
                Err(error) => {
                    if let Some(next) = self.budget.repeat_memory(mode, missing, &error) {
                        mode = next;
                        continue;
                    }
                    if error == "DISK_SPACE" {
                        self.job
                            .update(self.attempt, |r| r.metadata_gap_bytes = deficit)?;
                    }
                    return Err(error);
                }
            }
        };
        selection::runnable(choice, &self.intent, &snapshot, mode == ReviewMode::Full)?;
        if choice.failed(&self.intent, &self.journal()?.history()) {
            return Err("PREVIOUS_FAILURE".into());
        }
        Ok(snapshot)
    }

    async fn weights(&mut self, choice: &Choice, cost: &Cost) -> Result<PathBuf> {
        self.job.check()?;
        self.budget
            .transfer(&choice.weights_digest, cost.model.remaining)?;
        let (job, attempt, key) = (self.job.clone(), self.attempt, choice.key.clone());
        let dir = PathBuf::from(&self.intent.model_dir);
        let directory = self.directory.clone();
        let model = cost.model.clone();
        let prepare_bytes = cost.prepare_bytes;
        let phase = if model.can_finish_parts() {
            Phase::Verifying
        } else {
            Phase::Downloading
        };
        job.update(attempt, |r| {
            r.phase = phase;
            r.total_bytes = Some(model.total);
            r.done_bytes = Some(if phase == Phase::Verifying {
                0
            } else {
                model.total.saturating_sub(model.remaining)
            });
        })?;
        let path = tauri::async_runtime::spawn_blocking(move || {
            job.check()?;
            directory.check_root(&dir)?;
            let files = super::super::files_for(&super::super::catalog(), &key);
            directory.protect_files(&files)?;
            let path = weights::prepare_profile(
                &key,
                &dir,
                &model,
                prepare_bytes,
                &job.cancel,
                &|event| progress(&job, attempt, phase, event),
            )?;
            directory.check_root(&dir)?;
            directory.protect_files(&files)?;
            Ok::<_, String>(path)
        })
        .await
        .map_err(|_| "WEIGHTS_FAILED")??;
        self.job.check()?;
        self.directory
            .check_root(Path::new(&self.intent.model_dir))?;
        if path != cost.model.path {
            return Err("WEIGHTS_INVALID".into());
        }
        Ok(path)
    }

    async fn confirm_upgrade(&self, choice: &mut Choice, snapshot: &Value) -> Result<()> {
        let ranked = self.rank(snapshot, &mut audit::Reasons::default()).await?;
        let winner = ranked.choices.first().ok_or(REVIEW)?;
        if winner.key != choice.key
            || winner.binding_digest != choice.binding_digest
            || !winner.requires_gain
            || !winner.basis.starts_with("measured:")
        {
            return Err("UPGRADE_DEFERRED".into());
        }
        choice.basis.clone_from(&winner.basis);
        Ok(())
    }

    async fn attempt(&mut self, choice: &mut Choice, initial: &Cost) -> Result<health::Ready> {
        let local_only = choice.local_weights_only();
        if local_only {
            // Applies to the rest of this job, even after the current
            // candidate is dropped and an inventory is taken again.
            self.budget.refuse_more_weights();
        }
        let mut cost = planning::inspect(&self.app, &self.intent, &self.job, choice).await?;
        check_upgrade_bytes(local_only, cost.model.remaining)?;
        if cost.remaining() != initial.remaining() || cost.restart() != initial.restart() {
            self.renew(choice, Phase::Preparing)?;
        }
        if let Err(e) = self.prepare_program(choice, &cost).await {
            if e != "COMPONENT_CHANGED" || !self.budget.repair() {
                return Err(e);
            }
            self.check_device().await?;
            cost = planning::inspect(&self.app, &self.intent, &self.job, choice).await?;
            check_upgrade_bytes(local_only, cost.model.remaining)?;
            self.renew(choice, Phase::Preparing)?;
            self.prepare_program(choice, &cost).await?;
        }
        // An interrupted hash can leave a complete .part without any cached
        // planning ranges. Only the bound attempt may finish it. Reuse the
        // locked, pinned transfer transaction, whose exact step comparison
        // rejects a changed source before it can fetch or copy anything.
        let finish_parts = cost.model.can_finish_parts() && choice.plan["status"] == "unknown";
        if finish_parts {
            self.check_device().await?;
            distribution::check_pin(&choice.key, choice.cc, self.intent.ctx_tokens)?;
            self.budget.refuse_more_weights();
            self.weights(choice, &cost).await?;
        }
        self.job.phase(self.attempt, Phase::Checking)?;
        let initial_binding = choice.binding_digest.clone();
        let candidate_upgrade = choice.basis == "review:component";
        let must_confirm = choice.requires_gain;
        let planning = if finish_parts || self.recovery.as_ref().is_some_and(|r| r.probe.is_some()) {
            ReviewMode::LocalPlan
        } else {
            ReviewMode::Plan
        };
        let snapshot = self.review(choice, planning).await?;
        // The incumbent's placement can change while the winner's remains
        // identical. Repeat the comparison under the current resource caps.
        if candidate_upgrade || must_confirm {
            self.confirm_upgrade(choice, &snapshot).await?;
        }
        let mut fresh = planning::inspect(&self.app, &self.intent, &self.job, choice).await?;
        if !fresh.component.ready {
            return Err("COMPONENT_CHANGED".into());
        }
        if choice.binding_digest != initial_binding || fresh.model.remaining != cost.model.remaining
        {
            self.renew(choice, Phase::Checking)?;
        }
        let model = loop {
            check_upgrade_bytes(local_only || finish_parts, fresh.model.remaining)?;
            if finish_parts {
                // Do not change sources or hash a second time. A changed
                // receipt after promotion requires a fresh user action.
                if !fresh.model.ready || fresh.model.path != cost.model.path {
                    return Err("WEIGHTS_CHANGED".into());
                }
                break fresh.model.path;
            }
            match self.weights(choice, &fresh).await {
                Err(e) if e == "WEIGHTS_CHANGED" && self.budget.repair() => {
                    self.check_device().await?;
                    fresh = planning::inspect(&self.app, &self.intent, &self.job, choice).await?;
                    if !fresh.component.ready {
                        return Err("COMPONENT_CHANGED".into());
                    }
                    self.renew(choice, Phase::Checking)?;
                }
                Err(e) => {
                    // The fetcher already exhausted its mirror and repair
                    // budget. Another backend sharing these weights may
                    // reuse local content, but cannot reset that budget.
                    self.budget.refuse_more_weights();
                    return Err(e);
                }
                Ok(path) => break path,
            }
        };
        let initial = self.verify_and_launch(choice, &model).await;
        let Err(reason) = &initial else {
            return initial;
        };
        if !self.budget.refresh_layout(
            reason,
            self.child.load(Ordering::Acquire),
            self.recovery.is_some(),
        ) {
            return initial;
        }
        let exit = reap(&self.app, &self.child, self.job.id).await;
        self.journal()?.abort()?;
        exit?;
        self.job.check()?;
        self.renew(choice, Phase::Checking)?;
        self.review(choice, ReviewMode::LocalPlan).await?;
        self.verify_and_launch(choice, &model).await
    }

    async fn verify_and_launch(
        &mut self,
        choice: &mut Choice,
        model: &Path,
    ) -> Result<health::Ready> {
        self.job.phase(self.attempt, Phase::Verifying)?;
        self.directory
            .check_root(Path::new(&self.intent.model_dir))?;
        let planned = choice.binding_digest.clone();
        let config = choice.plan["configurationSha256"].clone();
        let first_full = self.review(choice, ReviewMode::Full).await;
        let changed = match &first_full {
            Ok(_) => !config.is_null() && choice.plan["configurationSha256"] != config,
            Err(e) => e == "REVIEW_CHANGED",
        };
        let full_snapshot = if changed {
            // Updated resources may have changed the layout. A fresh paired
            // preflight and full receipt must now describe exactly one build.
            self.renew(choice, Phase::Checking)?;
            self.review(choice, ReviewMode::LocalPlan).await?;
            let refreshed = choice.plan["configurationSha256"].clone();
            let expected = choice.binding_digest.clone();
            let snapshot = self.review(choice, ReviewMode::Full).await?;
            if choice.plan["configurationSha256"] != refreshed
                || (refreshed.is_null() && choice.binding_digest != expected)
            {
                return Err(REVIEW.into());
            }
            snapshot
        } else {
            first_full?
        };
        if choice.requires_gain {
            self.confirm_upgrade(choice, &full_snapshot).await?;
        }
        let confirmed = planning::inspect(&self.app, &self.intent, &self.job, choice).await?;
        if choice.replacement()
            && crate::desktop_bridge::prefer_existing()
            && !confirmed.reviewed_change
        {
            return Err("UPGRADE_DEFERRED".into());
        }
        if !confirmed.model.ready || !confirmed.component.ready || confirmed.remaining() != 0 {
            return Err("COMPONENT_CHANGED".into());
        }
        let before = self.intent.api_port;
        planning::choose_port(&mut self.intent)?;
        if planned != choice.binding_digest || before != self.intent.api_port {
            self.renew(choice, Phase::Verifying)?;
        }
        self.launch(choice, model.to_owned()).await
    }

    async fn launch(&mut self, choice: &Choice, model: PathBuf) -> Result<health::Ready> {
        let pin = ServicePin::new(choice, &self.intent);
        let binding = &choice.binding_digest;
        let probe = self.recovery.as_ref().and_then(|r| r.probe.as_ref());
        let trial = {
            let mut record = self.journal()?;
            let history = record.history();
            // A conflicting automatic port can change after the final review.
            if choice.failed(&self.intent, &history) {
                return Err("PREVIOUS_FAILURE".into());
            }
            // The full review may have returned a different configuration
            // since ranking. Never transfer a probe to another placement.
            if probe.is_some_and(|p| !choice.rechecks_prior(&self.intent, &history, p)) {
                return Err(CHANGED.into());
            }
            let trial = probe.is_some()
                || !known(&history, binding)
                || history.last_auth_required != Some(pin.auth_required);
            record.stage(
                binding,
                &pin.model_id,
                pin.api_port,
                &self.intent.required_features,
                &self.user_features,
            )?;
            record.configure(
                binding,
                &pin.quant,
                pin.auth_required,
                self.intent.max_vram_mb,
                self.intent.max_ram_mb,
                self.intent.max_decode,
                &self.device,
                &choice.weights_digest,
                &choice.plan,
                &choice.build_contract(&self.intent),
                choice.failure_scope(&self.intent),
            )?;
            record.trial(binding)?;
            trial
        };
        let id = health::instance()?;
        let tuning = super::super::Tuning {
            model_id: pin.model_id.clone(),
            quant: pin.quant.clone(),
            ctx_size: pin.ctx_tokens,
            api_port: pin.api_port,
            api_token: self.intent.api_token.clone(),
            max_decode: self.intent.max_decode,
            max_vram_mb: self.intent.max_vram_mb,
            max_ram_mb: self.intent.max_ram_mb,
        };
        self.job.update(self.attempt, |r| {
            r.phase = Phase::Starting;
            r.plan = Some(choice.plan.clone());
            r.pin = Some(pin.clone());
            r.total_bytes = None;
            r.done_bytes = None;
        })?;
        distribution::check_pin(&choice.key, choice.cc, pin.ctx_tokens)?;
        super::super::local_start(
            self.app.clone(),
            choice.key.clone(),
            choice.cc,
            model.to_str().ok_or(CONFIG)?.to_owned(),
            tuning,
            self.job.cancel.clone(),
            Launch {
                directory: self.directory.clone(),
                trial,
                measured: choice.basis.starts_with("measured:") || choice.requires_gain,
                instance: id.clone(),
                fingerprint: self.device.clone(),
                row: choice.plan.clone(),
                started: self.child.clone(),
            },
        )
        .await?;
        self.job.phase(self.attempt, Phase::Validating)?;
        let running = health::wait(
            &self.app,
            &self.job,
            &pin,
            &self.intent.required_features,
            &id,
        )
        .await?;
        // Serialize the final state change with Stop. Neither cancellation
        // nor an obsolete callback can publish a partially ready process.
        self.check_device().await?;
        distribution::check_pin(&choice.key, choice.cc, pin.ctx_tokens)?;
        if let Some(probe) = probe {
            distribution::check_components(&probe.identities)?;
        }
        {
            let mut state = controller();
            state.check(&self.job, self.attempt)?;
            if !engine::managed_coord(&self.app).is_some_and(|now| now.same_run(&running.run)) {
                return Err(LAUNCH_FAILED.into());
            }
            if choice.replacement() || !self.rebound_peers.is_empty() {
                let profile = pin.selection(choice.cc).profile()?;
                let exe = super::super::native_program(
                    &profile,
                    choice.cc,
                    &super::super::runtime_target(),
                )?;
                let commit = || self.journal()?.commit(binding);
                if choice.replacement() {
                    crate::desktop_bridge::commit_change(
                        &exe,
                        &choice.key,
                        pin.ctx_tokens,
                        commit,
                    )?;
                } else {
                    let publication = crate::desktop_bridge::commit_rebound(
                        &exe,
                        &choice.key,
                        pin.ctx_tokens,
                        &self.rebound_peers,
                        commit,
                    );
                    if matches!(&publication, Err(error) if error == "UPGRADE_DEFERRED") {
                        self.budget.postpone(&choice.key);
                    }
                    publication?;
                }
            } else {
                self.journal()?.commit(binding)?;
            }
            state.update(&self.job, self.attempt, |r| {
                r.phase = Phase::Ready;
                r.pid = Some(running.run.pid);
            })?;
            state.ready_generation = Some(running.run.generation());
            state.ready_features = running.features.clone();
            READY_PID.store(running.run.pid, Ordering::Release);
        }
        Ok(running)
    }

    async fn run(&mut self, mut snapshot: Value) -> Result<()> {
        let mut last_error = None;
        let mut log = audit::Decision::new(self.job.id, &self.view.id, &self.intent);
        loop {
            self.job.update(self.attempt, |report| {
                report.phase = Phase::Selecting;
                report.pin = None;
                report.plan = None;
                report.total_bytes = None;
                report.done_bytes = None;
            })?;
            let mut reasons = audit::Reasons::default();
            let mut ranked = match self.rank(&snapshot, &mut reasons).await {
                Ok(ranked) => ranked,
                Err(e) => {
                    if last_error.is_none() && e == "DISK_SPACE" {
                        self.job.update(self.attempt, |r| {
                            r.metadata_gap_bytes = reasons.metadata_gap_bytes
                        })?;
                    }
                    log.assessed(&reasons, None);
                    log.save(&self.journal, self.attempt, None, Some(&e));
                    return Err(last_error.unwrap_or(e));
                }
            };
            let history = self.journal()?.history();
            if last_error.is_some() && self.budget.prioritize_history(self.recovery.is_some()) {
                ranked.choices.sort_by_key(|c| {
                    if history.last_good.as_ref() == Some(&c.binding_digest)
                        || c.retains(&self.intent, &history)
                    {
                        0
                    } else if history.previous_good.as_ref() == Some(&c.binding_digest) {
                        1
                    } else {
                        2
                    }
                });
            } else if let Some(key) = self.budget.reserved_candidate() {
                // The candidate that yielded already passed health checks.
                // Reserve the final attempt only if it is still eligible
                // and fully local. Never resurrect a revoked or failed row.
                ranked.choices.sort_by_key(|c| {
                    !(c.key == key
                        && c.service_contender
                        && ranked.costs.get(&c.key).is_some_and(|cost| {
                            cost.gap.total() == 0
                                && cost.model.ready
                                && cost.component.ready
                                && cost.remaining() == 0
                        }))
                });
            }
            log.assessed(&reasons, Some(&ranked));
            let choice = ranked.choices.iter().find(|c| {
                let Some(cost) = ranked.costs.get(&c.key) else {
                    return false;
                };
                let stable = match self.recovery.as_ref().and_then(|r| r.probe.as_ref()) {
                    Some(p) => c.rechecks_prior(&self.intent, &history, p),
                    None => known(&history, &c.binding_digest) || c.retains(&self.intent, &history),
                };
                if self
                    .recovery
                    .as_ref()
                    .is_some_and(|r| !r.allows(c, cost, stable))
                {
                    return false;
                }
                self.budget
                    .admit(&c.key, stable, &c.weights_digest, cost.model.remaining)
            });
            let Some(mut choice) = choice.cloned() else {
                let error = last_error.unwrap_or_else(|| "NO_COMPATIBLE_PACKAGE".into());
                log.save(&self.journal, self.attempt, None, Some(&error));
                return Err(error);
            };
            self.rebound_peers.clear();
            if choice.service_contender && self.recovery.is_none() && self.budget.can_postpone() {
                let target = super::super::runtime_target();
                for peer in &ranked.choices {
                    if !peer.service_contender
                        || peer.model_id != choice.model_id
                        || self.budget.seen.contains(&peer.key)
                        || !ranked.costs.get(&peer.key).is_some_and(|cost| {
                            cost.model.ready && cost.model.remaining == 0 && cost.gap.total() == 0
                        })
                    {
                        continue;
                    }
                    let profile = ServicePin::new(peer, &self.intent)
                        .selection(peer.cc)
                        .profile()?;
                    let exe = super::super::native_program(&profile, peer.cc, &target)?;
                    self.rebound_peers.push((exe, peer.key.clone()));
                }
            }
            let cost = ranked.costs.get(&choice.key).ok_or(REVIEW)?;
            log.selected(&choice, cost);
            // If the preview retained all candidates to show a disk deficit,
            // no candidate fit. Do not bind one or pollute failure history.
            if let Err(e) = cost.require_room() {
                log.save(&self.journal, self.attempt, None, Some(&e));
                return Err(e);
            }
            self.bind(&choice, Phase::Preparing)?;
            log.save(&self.journal, self.attempt, None, None);
            let reprobed = self.budget.reprobed_memory;
            let result = self.attempt(&mut choice, cost).await;
            if !reprobed && self.budget.reprobed_memory {
                log.memory_reprobe();
            }
            let (error, lost) = match result {
                Ok(ready) => {
                    log.save(&self.journal, self.attempt, Some(&choice), None);
                    let generation = self.watch(&choice, ready).await?;
                    (LAUNCH_FAILED.to_owned(), Some(generation))
                }
                Err(error) => {
                    let state = controller();
                    log.failed_at(&state.report, self.attempt);
                    (error, None)
                }
            };
            // Keep this exact choice, its phase and the installation lock
            // until the OS acknowledges exit. Even after a timeout the
            // original failure must be settled once, before leaving the job.
            let exit = reap(&self.app, &self.child, self.job.id).await;
            log.save(&self.journal, self.attempt, Some(&choice), Some(&error));
            if self.job.check().is_err() {
                self.journal()?.abort()?;
                exit?;
                return Err(CANCELLED.into());
            }
            let reason = classify(&error);
            let terminate = matches!(
                reason,
                "PORT_IN_USE"
                    | "PROCESS_STOP_FAILED"
                    | "DEVICE_CHANGED"
                    | "DISTRIBUTION_INVALID"
                    | "DISTRIBUTION_REVOKED"
                    | "SELECTION_CHANGED"
                    | "INSTALLATION_INVALID"
                    | "LOCAL_RUNTIME_MISSING"
            );
            if terminate || !record_failure(&error) {
                self.journal()?.abort()?;
            } else {
                let hard = matches!(
                    reason,
                    "CAPABILITY_MISMATCH" | "CONTEXT_MISMATCH" | "RUNTIME_MISMATCH"
                );
                if lost.is_some() {
                    self.journal()?.fail_running(&choice.binding_digest, hard)?;
                } else {
                    self.journal()?.fail(&choice.binding_digest, hard)?;
                }
            }
            distribution::release_attempt(self.job.id, self.attempt)?;
            exit?;
            // Even a successful recovery that later fails cannot loop.
            if self.recovery.is_some() {
                return Err(reason.into());
            }
            if let Some(generation) = lost {
                self.recover(&choice, generation)?;
            }
            if reason == "DEVICE_CHANGED" {
                snapshot = self.change_device().await?;
                last_error = None;
                continue;
            }
            if terminate {
                return Err(reason.into());
            }
            last_error.get_or_insert_with(|| reason.into());
            snapshot = match self.check_device().await {
                Err(e) if e == "DEVICE_CHANGED" => {
                    last_error = None;
                    self.change_device().await?
                }
                other => other?,
            };
        }
    }
}

fn progress(job: &Job, attempt: u64, phase: Phase, event: Value) {
    let fields = if phase == Phase::Verifying {
        ("phaseHave", "phaseTotal")
    } else {
        ("have", "total")
    };
    let (Some(have), Some(total)) = (event[fields.0].as_u64(), event[fields.1].as_u64()) else {
        return;
    };
    if total == 0 || have > total {
        return;
    }
    let _ = job.update(attempt, |r| {
        if r.phase == phase {
            r.done_bytes = Some(have);
            r.total_bytes = Some(total);
        }
    });
}

async fn reap(app: &AppHandle, child: &AtomicBool, job_id: u64) -> Result<()> {
    let mut result = Ok(());
    if child.load(Ordering::Acquire) {
        // Timeouts stop further fallback, not ownership. The installation
        // lock and catalog grant outlive an arbitrarily delayed OS wait.
        while engine::stop_and_wait(app).await.is_err() {
            READY_PID.store(0, Ordering::Release);
            controller().awaiting_reap(job_id);
            result = Err("PROCESS_STOP_FAILED".into());
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        child.store(false, Ordering::Release);
    }
    result
}

async fn execute(
    app: AppHandle,
    mut intent: Intent,
    job: Job,
    child: Arc<AtomicBool>,
) -> Result<()> {
    job.check()?;
    if matches!(
        engine::current_state_str(&app),
        "starting" | "running" | "restarting" | "stopping"
    ) {
        return Err("DEPLOYMENT_BUSY".into());
    }
    let view = planning::view(&app)?;
    distribution::begin_job(&view.id, job.id)?;
    distribution::attach_cancel(job.id, job.cancel.clone())?;
    job.check()?;
    let install = distribution::Installation::open(&app)?;
    let user_features = intent.required_features.clone();
    intent.preserve_service(&install.history())?;
    let journal = Arc::new(Mutex::new(install));
    job.check()?;
    let root = PathBuf::from(&intent.model_dir);
    let directory = Arc::new(
        tauri::async_runtime::spawn_blocking(move || {
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
            builder
                .recursive(true)
                .create(&root)
                .map_err(|_| "WEIGHTS_INVALID")?;
            weights::DirectoryLock::open(&root)
        })
        .await
        .map_err(|_| "WEIGHTS_INVALID")??,
    );
    {
        // Hold the cross-process lock beyond any early return or panic in
        // execute. Only the supervisor releases it, after reaping the child.
        let mut state = controller();
        state.check(&job, 0)?;
        state.installed = Some(journal.clone());
        state.directory = Some(directory.clone());
    }
    planning::choose_port(&mut intent)?;
    let requested_limits = (intent.max_vram_mb, intent.max_ram_mb);
    let snapshot = planning::initial_probe(&app, &mut intent, &job.cancel).await?;
    let device = planning::fingerprint(&snapshot)?.to_owned();
    let mut task = Task {
        app,
        intent,
        view,
        job,
        journal,
        directory,
        device,
        requested_limits,
        user_features,
        attempt: 0,
        budget: Budget::default(),
        rebound_peers: Vec::new(),
        child,
        recovery: None,
    };
    let result = task.run(snapshot).await;
    if task.job.cancel.load(Ordering::Acquire) {
        task.journal()?.abort()?;
    }
    result
}

pub(super) async fn supervise(app: AppHandle, intent: Intent, job: Job) {
    let child = Arc::new(AtomicBool::new(false));
    let mut result =
        tauri::async_runtime::spawn(execute(app.clone(), intent, job.clone(), child.clone()))
            .await
            .unwrap_or_else(|_| Err("LOCAL_NOT_READY".into()));
    READY_PID.store(0, Ordering::Release);
    if let Err(reason) = reap(&app, &child, job.id).await {
        result = Err(reason);
    }
    // Only an explicit Stop after a successful publication can record a
    // clean restart. Neither a cancelled trial nor a forced kill can retire
    // a fallback. A missing optional receipt keeps all previous contents.
    if result.as_ref().err().map(String::as_str) == Some(CANCELLED) {
        let clean = {
            let state = controller();
            state
                .requested_stop
                .filter(|_| {
                    !state.closing
                        && state.report.job_id == job.id
                        && state.report.phase == Phase::Stopping
                        && state.report.error.is_none()
                })
                .zip(state.installed.clone())
                .map(|(generation, journal)| (generation, journal, state.ready_features.clone()))
        };
        if let Some((generation, journal, actual)) = clean {
            if let Some(exit) = engine::take_coord_exit(&app, generation) {
                // Re-read local withdrawal state before applying the final
                // receipt. A failed read cannot authorize a clean restart.
                if distribution::observe_before_install(&app).is_ok() {
                    if let Ok(mut install) = journal.lock() {
                        let learned = match exit {
                            engine::CoordExit::Idle => Ok(()),
                            engine::CoordExit::Application(mask) => {
                                health::exit_features(mask, &actual)
                                    .and_then(|features| install.final_application(&features))
                            }
                        };
                        if learned.is_ok() {
                            let _ = install.normal_stop();
                        }
                    }
                }
            }
        }
    }
    let _ = distribution::end_job(job.id);
    let mut state = controller();
    let failure = if state.report.error == Some("PROCESS_STOP_FAILED") {
        Some("PROCESS_STOP_FAILED")
    } else if job.cancel.load(Ordering::Acquire) {
        Some("DISTRIBUTION_REVOKED")
    } else {
        result.as_ref().err().map(|e| classify(e))
    };
    state.finish(job.id, failure);
}
