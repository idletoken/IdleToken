//! Crash-safe local deployment history. This is a preference for the selector,
//! never a source of authorization. A recovered candidate is resolved again
//! from the current signed catalog, checked against withdrawals and reverified.
use super::{
    commit, components, decode, generation, hash, local_package, now, read, require, state, unhex,
    AppHandle, BTreeMap, BTreeSet, Pin, Result, Session, IO, LIMIT, STALE,
};
use crate::local_package::selection::{FailureScope, LearnedFailure, RecoveryProbe};
use crate::weights::lock::FileLock;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
};
use tauri::Manager;

const JOURNAL: &str = "history.json";
const COORDINATOR: &str = "coordinator.lock";
const BUSY: &str = "DEPLOYMENT_BUSY";
const INVALID: &str = "INSTALLATION_INVALID";
// Expiry ends the cooldown. Preserve only the counter for a further day so
// restarting the app does not reset repeated transient failures to 30 s.
const RETAIN_TRANSIENT_MS: u64 = 24 * 60 * 60 * 1_000;

#[derive(Clone, Default, Debug)]
pub(crate) struct History {
    pub last_good: Option<String>,
    pub build_contract: Option<String>,
    pub build_features: Option<Vec<String>>,
    pub build_application_used: bool,
    pub previous_good: Option<String>,
    pub failed: BTreeSet<String>,
    pub failed_scopes: Vec<FailureScope>,
    pub learned_failures: Vec<LearnedFailure>,
    pub last_model: Option<String>,
    pub last_port: Option<u16>,
    pub last_features: Vec<String>,
    pub last_requested_features: Option<Vec<String>>,
    pub last_auth_required: Option<bool>,
    pub integrated: bool,
    pub application_used: bool,
}

impl History {
    pub(crate) fn blocks_drift(&self, scope: Option<&FailureScope>) -> bool {
        scope.is_some_and(|s| self.failed_scopes.iter().any(|f| f.boot_drift(s)))
    }
}

fn valid_features(features: &[String]) -> bool {
    features.len() <= 64
        && features.iter().all(|f| local_package::identifier(f))
        && features.windows(2).all(|pair| pair[0] < pair[1])
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Configuration {
    quant: String,
    auth_required: bool,
    max_vram_mb: u64,
    max_ram_mb: u64,
    max_decode: u32,
    device_sha256: String,
    weights_sha256: String,
    configuration_sha256: Option<String>,
    placement_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    build_contract: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    required_features: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    failure_scope: Option<FailureScope>,
}
impl Configuration {
    fn valid(&self) -> bool {
        local_package::identifier(&self.quant)
            && self.failure_scope.as_ref().map_or(true, FailureScope::valid)
            && unhex::<32>(&self.device_sha256).is_ok()
            && unhex::<32>(&self.weights_sha256).is_ok()
            && self
                .configuration_sha256
                .as_ref()
                .map_or(true, |d| unhex::<32>(d).is_ok())
            && self
                .placement_sha256
                .as_ref()
                .map_or(true, |d| unhex::<32>(d).is_ok())
            && self
                .build_contract
                .as_ref()
                .map_or(true, |d| unhex::<32>(d).is_ok())
            && self
                .required_features
                .as_deref()
                .map_or(true, valid_features)
    }
}

/// Only signed relative names and digests enter the journal. No application
/// tokens, paths to user folders, prompts, command lines or raw diagnostics.
#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Record {
    job: u64,
    attempt: u64,
    catalog: String,
    binding: String,
    model: String,
    port: u16,
    features: Vec<String>,
    // The caller's settings before restoring capabilities from earlier runs.
    // An explicit empty list is meaningful. Older journals omitted the field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    user_features: Option<Vec<String>>,
    pin: Pin,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    configuration: Option<Configuration>,
    integrated: bool,
    #[serde(default)]
    application_used: bool,
}
impl Record {
    fn failure_scope(&self) -> Option<&FailureScope> {
        self.configuration.as_ref()?.failure_scope.as_ref()
    }

    fn same_endpoint(&self, other: &Self) -> bool {
        self.model == other.model
            && self.port == other.port
            && self.pin.ctx == other.pin.ctx
            && self.configuration
                .as_ref()
                .zip(other.configuration.as_ref())
                .is_some_and(|(a, b)| a.auth_required == b.auth_required)
    }

    // Only an actual response after commit can add requirements to those
    // used at startup. A copy marker or a stale/incomplete record cannot.
    fn before_application_use(&self) -> Option<&[String]> {
        let original = self.configuration.as_ref()?.required_features.as_deref()?;
        (self.integrated
            && self.application_used
            && original.len() < self.features.len()
            && original.iter().all(|f| self.features.contains(f))
            && self.features.iter().all(|f| {
                original.contains(f) || matches!(f.as_str(), "tools" | "vision" | "structured")
            }))
        .then_some(original)
    }

    fn valid(&self) -> bool {
        local_package::identifier(&self.model)
            && self.port != 0
            && (!self.application_used || self.integrated)
            && self.features.len() <= 64
            && self
                .features
                .iter()
                .all(|name| local_package::identifier(name))
            && self.user_features.as_ref().map_or(true, |requested| {
                valid_features(requested) && requested.iter().all(|f| self.features.contains(f))
            })
            && self
                .configuration
                .as_ref()
                .map_or(true, Configuration::valid)
            && unhex::<32>(&self.binding).is_ok()
            && (self.catalog == "bundled" || unhex::<32>(&self.catalog).is_ok())
            && local_package::identifier(&self.pin.key)
            && !self.pin.files.is_empty()
            && self.pin.files.iter().all(|s| {
                !s.is_empty()
                    && s.len() <= 240
                    && s.split('/').all(|part| {
                        !part.is_empty()
                            && !part.starts_with('.')
                            && part
                                .bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b))
                    })
            })
            && !self.pin.digests.is_empty()
            && self.pin.digests.iter().all(|d| unhex::<32>(d).is_ok())
    }

    // A revoked or cancelled owner can still discard its own uncommitted
    // attempt. Ownership alone never authorizes launch or a failure mark.
    fn owned_by(&self, s: &Session) -> bool {
        s.job
            .as_ref()
            .is_some_and(|j| j.id == self.job && j.attempt == Some(self.attempt))
            && generation(s) == self.catalog
            && s.pin.as_ref() == Some(&self.pin)
    }

    fn bound_to(&self, s: &Session) -> bool {
        !s.blocked
            && self.owned_by(s)
            && self.pin.digests.is_disjoint(&s.revoked)
            && !s.revoked.contains(&self.catalog)
    }

    fn matches(&self, s: &Session) -> bool {
        s.allowed() && self.bound_to(s)
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Trial {
    candidate: Record,
    fallback: Option<String>,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
enum FailureKind {
    InterruptedTrial,
    Incompatible,
    Transient,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Failure {
    reason: FailureKind,
    phase: Phase,
    count: u32,
    timestamp: u64,
    retry_after: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    failure_scope: Option<FailureScope>,
}

impl Failure {
    fn blocks(&self, at: u64) -> bool {
        self.retry_after.map_or(true, |until| at < until)
    }

    fn retained(&self, at: u64) -> bool {
        self.retry_after
            .map_or(true, |until| until.saturating_add(RETAIN_TRANSIENT_MS) > at)
    }

    fn running_counter(&self) -> bool {
        matches!(self.phase, Phase::Running)
            && matches!(self.reason, FailureKind::Transient)
            && self.retry_after.is_some()
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
enum Phase {
    Preparing,
    Staged,
    Trial,
    Running,
}

#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Journal {
    staged: Option<Record>,
    trial: Option<Trial>,
    last_good: Option<Record>,
    previous_good: Option<Record>,
    failed: BTreeMap<String, Failure>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    schema: u8,
    body: String,
    sha256: String,
}

impl Journal {
    fn load(dir: &Path) -> Result<Self> {
        let path = dir.join(JOURNAL);
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(_) => return Err(IO.into()),
            Ok(_) => (),
        }
        let envelope: Envelope = decode(&read(&path, LIMIT)?).map_err(|_| INVALID)?;
        if envelope.schema != 1 || hash(&envelope.body) != envelope.sha256 {
            return Err(INVALID.into());
        }
        let journal: Self = decode(envelope.body.as_bytes()).map_err(|_| INVALID)?;
        if journal.staged.is_some() && journal.trial.is_some()
            || journal.trial.as_ref().is_some_and(|t| {
                !t.candidate.valid()
                    || t.fallback.as_ref().is_some_and(|fallback| {
                        !journal
                            .last_good
                            .iter()
                            .chain(journal.previous_good.iter())
                            .any(|r| &r.binding == fallback)
                    })
            })
            || [&journal.staged, &journal.last_good, &journal.previous_good]
                .into_iter()
                .any(|record| record.as_ref().is_some_and(|r| !r.valid()))
            || journal.failed.iter().any(|(k, f)| {
                unhex::<32>(k).is_err() || f.failure_scope.as_ref().is_some_and(|s| !s.valid())
            })
        {
            return Err(INVALID.into());
        }
        Ok(journal)
    }

    fn encoded(&self) -> Result<Vec<u8>> {
        let body = serde_json::to_string(self).map_err(|_| IO)?;
        let bytes = serde_json::to_vec(&Envelope {
            schema: 1,
            sha256: hash(&body),
            body,
        })
        .map_err(|_| IO)?;
        require(bytes.len() <= LIMIT)?;
        Ok(bytes)
    }

    fn save(&self, dir: &Path) -> Result<()> {
        commit(dir, JOURNAL, &self.encoded()?)
    }

    fn failure(
        &mut self,
        binding: &str,
        reason: FailureKind,
        phase: Phase,
        at: u64,
        scope: Option<&FailureScope>,
    ) {
        // Never demote a known hard failure to a temporary one on a later
        // network timeout. An unrelated signature or benchmark cannot heal it.
        let previous = self.failed.get(binding).filter(|f| f.retained(at));
        if matches!(reason, FailureKind::Transient)
            && previous.is_some_and(|f| f.retry_after.is_none())
        {
            return;
        }
        let count = previous.map_or(1, |f| f.count.saturating_add(1));
        let transient = matches!(reason, FailureKind::Transient);
        let retry_after = transient.then(|| at.saturating_add(30_000 << (count - 1).min(5)));
        self.failed.insert(
            binding.into(),
            Failure {
                reason,
                phase,
                count,
                timestamp: at,
                retry_after,
                failure_scope: scope.cloned(),
            },
        );
    }

    // Called only by the supervisor that just recorded the loss of B.
    // A's prior usage is not an inventory of its capabilities. If B added
    // an observed requirement, allow a fresh, fully local trial of the same
    // A, never an ordinary history match or a reuse of its old ready receipt.
    fn recovery_probe(
        &self,
        lost: &str,
        revoked: &BTreeSet<String>,
        at: u64,
    ) -> Option<RecoveryProbe> {
        let a = self.previous_good.as_ref()?;
        let b = self.last_good.as_ref()?;
        let failure = self.failed.get(lost)?;
        let old = a.configuration.as_ref()?;
        let new = b.configuration.as_ref()?;
        let requested = a.user_features.as_ref()?;
        let original = old.required_features.as_ref()?;
        let inherited = b.before_application_use()?;
        let mut prior_needs = a.features.clone();
        prior_needs.sort();
        let history = self.history(revoked, at);
        if self.staged.is_some()
            || self.trial.is_some()
            || !failure.running_counter()
            || !failure.blocks(at)
            || b.binding != lost
            || !a.same_endpoint(b)
            || a.pin.cc != b.pin.cc
            || a.pin.key == b.pin.key
            || old.quant != new.quant
            || old.device_sha256 != new.device_sha256
            || old.weights_sha256 != new.weights_sha256
            || old.max_vram_mb != new.max_vram_mb
            || old.max_ram_mb != new.max_ram_mb
            || old.max_decode != new.max_decode
            || history.failed.contains(&a.binding)
            || history.blocks_drift(a.failure_scope())
            || requested != b.user_features.as_ref()?
            || !requested.iter().all(|f| original.contains(f))
            || !original.iter().all(|f| a.features.contains(f))
            // B had to start with all of A's requirements, including actual
            // application use on A. Only B's subsequent use may add a need.
            || inherited != prior_needs.as_slice()
        {
            return None;
        }
        let mut identities = a.pin.digests.clone();
        identities.extend(b.pin.digests.iter().cloned());
        identities.extend([a.catalog.clone(), b.catalog.clone()]);
        if !identities.is_disjoint(revoked) {
            return None;
        }
        Some(RecoveryProbe {
            binding: a.binding.clone(),
            contract: old.build_contract.clone()?,
            original: original.clone(),
            identities,
        })
    }

    // Re-evaluate the same failure against the automatically expanded
    // request. Do not duplicate a failure entry or start a second timer.
    fn learned_failure(
        &self,
        record: &Record,
        revoked: &BTreeSet<String>,
        at: u64,
    ) -> Option<LearnedFailure> {
        let failure = self.failed.get(&record.binding)?;
        let latest = self.last_good.as_ref()?;
        let original = record.before_application_use()?;
        let mut effective = record.features.clone();
        effective.sort();
        if !failure.running_counter()
            || !failure.blocks(at)
            || !latest.integrated
            || !record.same_endpoint(latest)
            || record.user_features.as_ref()? != latest.user_features.as_ref()?
            || !record.user_features.as_ref()?.iter().all(|f| original.contains(f))
            || !valid_features(&effective)
            || latest.features.len() != effective.len()
            || !effective.iter().all(|f| latest.features.contains(f))
            || revoked.contains(&record.catalog)
            || !record.pin.digests.is_disjoint(revoked)
        {
            return None;
        }
        Some(LearnedFailure {
            binding: record.binding.clone(),
            contract: record.configuration.as_ref()?.build_contract.clone()?,
            original: original.to_vec(),
            effective,
            scope: failure.failure_scope.clone(),
        })
    }

    fn history(&self, revoked: &BTreeSet<String>, at: u64) -> History {
        let mut failed = self
            .failed
            .iter()
            .filter(|(_, entry)| entry.blocks(at))
            .map(|(binding, _)| binding.clone())
            .collect::<BTreeSet<_>>();
        let mut failed_scopes: Vec<_> = self
            .failed
            .values()
            .filter(|entry| entry.blocks(at))
            .filter_map(|entry| entry.failure_scope.clone())
            .collect();
        // A preview may run before the installer has taken the process lock.
        // Never choose a possibly interrupted trial as a known-good candidate.
        if let Some(trial) = &self.trial {
            failed.insert(trial.candidate.binding.clone());
            failed_scopes.extend(trial.candidate.failure_scope().cloned());
        }
        let allowed = |record: &&Record| {
            !failed.contains(&record.binding)
                && !record
                    .failure_scope()
                    .is_some_and(|s| failed_scopes.iter().any(|f| f.boot_drift(s)))
                && !revoked.contains(&record.catalog)
                && record.pin.digests.is_disjoint(revoked)
        };
        let last = self.last_good.as_ref();
        // Apply the service contract before exposing *either* rollback slot.
        // A previous binding can otherwise bypass the stable candidate checks
        // when the current service is withdrawn or enters a cooldown.
        let prior = self.previous_good.as_ref().filter(allowed).filter(|p| {
            last.is_some_and(|r| {
                p.same_endpoint(r) && r.features.iter().all(|f| p.features.contains(f))
            })
        });
        let stable = last.filter(allowed).or(prior);
        History {
            last_good: stable.map(|r| r.binding.clone()),
            build_contract: stable
                .and_then(|r| r.configuration.as_ref())
                .and_then(|c| c.build_contract.clone()),
            build_features: stable
                .and_then(|r| r.configuration.as_ref())
                .and_then(|c| c.required_features.clone()),
            build_application_used: stable.is_some_and(|r| r.application_used),
            previous_good: prior
                .filter(|p| stable.map(|r| &r.binding) != Some(&p.binding))
                .map(|r| r.binding.clone()),
            last_model: last.map(|r| r.model.clone()),
            last_port: last.map(|r| r.port),
            last_features: last.map(|r| r.features.clone()).unwrap_or_default(),
            last_requested_features: last.and_then(|r| {
                r.user_features.clone().or_else(|| {
                    r.configuration
                        .as_ref()
                        .and_then(|c| c.required_features.clone())
                })
            }),
            last_auth_required: last
                .and_then(|r| r.configuration.as_ref())
                .map(|c| c.auth_required),
            integrated: last.is_some_and(|r| r.integrated),
            application_used: last.is_some_and(|r| r.application_used),
            learned_failures: last
                .into_iter()
                .chain(self.previous_good.as_ref())
                .filter_map(|r| self.learned_failure(r, revoked, at))
                .collect(),
            failed,
            failed_scopes,
        }
    }
}

fn directory(app: &AppHandle) -> Result<PathBuf> {
    let cache = components::storage(app)?;
    let dir = cache.parent().ok_or(IO)?.join("installation-v1");
    components::create_private(&dir)?;
    Ok(dir)
}

/// Keep the file in place. Only an OS lock represents an active owner.
pub(super) fn exclusive(dir: &Path) -> Result<FileLock> {
    lock_file(&dir.join("installation.lock"))
}

fn lock_file(path: &Path) -> Result<FileLock> {
    let mut options = File::options();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(0).custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
    }
    let file = options.open(path).map_err(|e| {
        if cfg!(windows) && e.raw_os_error() == Some(32) {
            BUSY
        } else {
            IO
        }
    })?;
    let md = file.metadata().map_err(|_| IO)?;
    require(
        md.is_file()
            && (path.file_name() != Some(COORDINATOR.as_ref()) || md.len() == 0)
            && !crate::weights::metadata_is_link(&md)
            && crate::weights::owned_by_user(&md),
    )?;
    let lock = FileLock::acquire(file).map_err(|_| BUSY)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let named = fs::symlink_metadata(path).map_err(|_| IO)?;
        require(
            md.nlink() == 1
                && md.mode() & 0o077 == 0
                && named.nlink() == 1
                && (md.dev(), md.ino()) == (named.dev(), named.ino()),
        )?;
    }
    Ok(lock)
}

fn idle_at(dir: &Path) -> Result<FileLock> {
    let writer = exclusive(dir)?;
    // A killed desktop can leave a coordinator handling its final shutdown.
    // Probe that process's independent lock *before* recovering the journal,
    // removing weights, or touching installed files. The writer remains held
    // until the supervisor has reaped any child it launches.
    drop(lock_file(&dir.join(COORDINATOR))?);
    Ok(writer)
}

pub(crate) fn read_history(app: &AppHandle) -> Result<History> {
    let parent = app.path().app_local_data_dir().map_err(|_| IO)?;
    preview_history(&parent)
}

fn preview_history(parent: &Path) -> Result<History> {
    let dir = parent.join("installation-v1");
    match fs::symlink_metadata(&dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(History::default()),
        Err(_) => return Err(IO.into()),
        Ok(_) => require(components::private_dir(parent) && components::private_dir(&dir))?,
    }
    let journal = Journal::load(&dir)?;
    Ok(journal.history(&state().revoked, now()))
}

pub(crate) struct Installation {
    dir: PathBuf,
    _lock: FileLock,
    journal: Journal,
    visit: Option<super::retention::Visit>,
    // A persisted last_good may have the same job and attempt numbers after
    // a host restart. Only this lock holder's commit can publish a run.
    published: bool,
}

impl Installation {
    pub(crate) fn idle(app: &AppHandle) -> Result<FileLock> {
        idle_at(&directory(app)?)
    }

    pub(crate) fn coordinator_lock(app: &AppHandle) -> Result<PathBuf> {
        Ok(directory(app)?.join(COORDINATOR))
    }

    pub(crate) fn open(app: &AppHandle) -> Result<Self> {
        let mut installation = Self::at(directory(app)?)?;
        // Proof failures only prevent future retirement. Never make them
        // part of the launch, upgrade or rollback authorization path.
        if super::anchor()?.is_some() {
            installation.visit = super::retention::Visit::begin(&installation.dir).ok();
        }
        // Another process may have changed the trusted head while we waited
        // for its installation lock. Keep the selected generation pinned,
        // but apply any authenticated revocation before a transfer starts.
        super::observe_before_install(app)?;
        Ok(installation)
    }

    fn at(dir: PathBuf) -> Result<Self> {
        let lock = idle_at(&dir)?;
        let mut journal = Journal::load(&dir)?;
        let count = journal.failed.len();
        let at = now();
        journal.failed.retain(|_, failure| failure.retained(at));
        // A staged candidate never ran. Its previous lock holder is gone,
        // so it cannot attribute a new preparation failure to the old stage.
        let mut changed = journal.staged.take().is_some() || count != journal.failed.len();
        if let Some(trial) = journal.trial.take() {
            // A new trial that never reported readiness must not boot-loop.
            // If a previously good service was interrupted on an ordinary
            // restart, a bounded cooldown suffices; the process is gone.
            let reason = if journal
                .last_good
                .iter()
                .chain(journal.previous_good.iter())
                .any(|old| old.binding == trial.candidate.binding)
            {
                FailureKind::Transient
            } else {
                FailureKind::InterruptedTrial
            };
            journal.failure(
                &trial.candidate.binding,
                reason,
                Phase::Trial,
                at,
                trial.candidate.failure_scope(),
            );
            changed = true;
        }
        if changed {
            journal.save(&dir)?;
        }
        Ok(Self {
            dir,
            _lock: lock,
            journal,
            visit: None,
            published: false,
        })
    }

    pub(crate) fn history(&self) -> History {
        self.journal.history(&state().revoked, now())
    }

    pub(crate) fn recovery_probe(&self, lost: &str) -> Option<RecoveryProbe> {
        self.journal.recovery_probe(lost, &state().revoked, now())
    }

    fn published_record(&self, s: &Session) -> Result<&Record> {
        self.journal
            .last_good
            .as_ref()
            .filter(|r| {
                self.published
                    && self.journal.staged.is_none()
                    && self.journal.trial.is_none()
                    && r.bound_to(s)
                    && s.running.as_ref().map_or(true, |p| p == &r.pin)
            })
            .ok_or_else(|| STALE.into())
    }

    fn finish_publication(&mut self, s: &Session) -> Result<()> {
        let r = self.published_record(s)?;
        if self
            .journal
            .failed
            .get(&r.binding)
            .is_some_and(Failure::running_counter)
        {
            let mut next = self.journal.clone();
            next.failed.remove(&r.binding);
            self.write(next)?;
        }
        self.published = false;
        Ok(())
    }

    // Supervisor only, after a normal stop and an OS wait receipt. An
    // explicit stop also sets the cancellation flag, so verify the exact
    // released service without treating that flag as launch authorization.
    pub(crate) fn normal_stop(&mut self) -> Result<()> {
        // A clean stop resolves this run's old cooldown, including for a
        // bundled service. Any other unresolved failure still blocks retirement.
        self.finish_publication(&state())?;
        let Some(visit) = self.visit.take() else {
            return Ok(());
        };
        let r = self.journal.last_good.as_ref().ok_or(STALE)?;
        {
            let s = state();
            let job = s.job.as_ref().ok_or(STALE)?;
            require(
                !s.blocked
                    && s.pending.is_none()
                    && job.id == r.job
                    && job.attempt == Some(r.attempt)
                    && s.pin.as_ref() == Some(&r.pin)
                    && s.running.as_ref().map_or(true, |p| p == &r.pin)
                    && s.active
                        .as_ref()
                        .is_some_and(|a| a.id() == r.catalog && a.can_fetch())
                    && r.pin.digests.is_disjoint(&s.revoked)
                    && !s.revoked.contains(&r.catalog)
                    && self.journal.failed.is_empty()
                    && self.journal.trial.is_none()
                    && self.journal.staged.is_none(),
            )?;
        }
        let c = r.configuration.as_ref().ok_or(STALE)?;
        let service = hash(
            serde_json::to_vec(&(
                &r.model,
                r.port,
                r.pin.ctx,
                &c.quant,
                c.auth_required,
                c.max_vram_mb,
                c.max_ram_mb,
                c.max_decode,
                &c.device_sha256,
                &c.weights_sha256,
                &r.features,
            ))
            .map_err(|_| INVALID)?,
        );
        visit.finish(
            r.job,
            &r.pin,
            &r.catalog,
            &r.binding,
            service,
            r.application_used,
            &self.journal.encoded()?,
        )
    }

    /// A redacted, write-only diagnostic. Neither recovery nor trust decisions
    /// ever consult this file. The Installation owns the cross-process lock.
    pub(crate) fn save_decision(&self, bytes: &[u8]) -> Result<()> {
        require((1..=256 * 1024).contains(&bytes.len()) && components::private_dir(&self.dir))?;
        commit(&self.dir, "selection.json", bytes)
    }

    fn write(&mut self, next: Journal) -> Result<()> {
        next.save(&self.dir)?;
        self.journal = next;
        Ok(())
    }

    pub(crate) fn stage(
        &mut self,
        binding: &str,
        model_id: &str,
        port: u16,
        features: &[String],
        user_features: &[String],
    ) -> Result<()> {
        self.stage_in(&state(), binding, model_id, port, features, user_features)
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_in(
        &mut self,
        s: &Session,
        binding: &str,
        model_id: &str,
        port: u16,
        features: &[String],
        user_features: &[String],
    ) -> Result<()> {
        let job = s.job.as_ref().ok_or(STALE)?;
        let mut next = self.journal.clone();
        let pin = s.pin.clone().ok_or(STALE)?;
        // A client points at the model and loopback endpoint even when the
        // user adjusts a limit, changes tools, or updates authentication.
        let retained = next
            .last_good
            .as_ref()
            .filter(|r| r.integrated && r.model == model_id && r.port == port);
        let mut requested = user_features.to_vec();
        requested.sort();
        requested.dedup();
        let record = Record {
            job: job.id,
            attempt: job.attempt.ok_or(STALE)?,
            catalog: generation(s).to_owned(),
            binding: binding.into(),
            model: model_id.into(),
            port,
            features: features.to_vec(),
            user_features: Some(requested),
            integrated: retained.is_some(),
            application_used: retained.is_some_and(|r| {
                r.application_used
                    && r.binding == binding
                    && r.pin == pin
                    && !s.revoked.contains(&r.catalog)
                    && r.features.iter().all(|f| features.contains(f))
            }),
            pin,
            configuration: None,
        };
        if !record.valid()
            || !record.matches(s)
            || next.trial.is_some()
            || next.history(&s.revoked, now()).failed.contains(binding)
        {
            return Err(STALE.into());
        }
        next.staged = Some(record);
        self.write(next)?;
        self.published = false;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn configure(
        &mut self,
        binding: &str,
        quant: &str,
        auth_required: bool,
        max_vram_mb: u64,
        max_ram_mb: u64,
        max_decode: u32,
        device: &str,
        weights_digest: &str,
        plan: &serde_json::Value,
        build_contract: &str,
        failure_scope: Option<FailureScope>,
    ) -> Result<()> {
        let digest = |key: &str| -> Result<Option<String>> {
            match &plan[key] {
                serde_json::Value::Null => Ok(None),
                serde_json::Value::String(id) if unhex::<32>(id).is_ok() => Ok(Some(id.clone())),
                _ => Err(INVALID.into()),
            }
        };
        let configuration = Configuration {
            quant: quant.into(),
            auth_required,
            max_vram_mb,
            max_ram_mb,
            max_decode,
            device_sha256: device.into(),
            weights_sha256: weights_digest.into(),
            configuration_sha256: digest("configurationSha256")?,
            placement_sha256: digest("placementSha256")?,
            build_contract: Some(build_contract.into()),
            required_features: None,
            failure_scope,
        };
        self.configure_in(&state(), binding, configuration)
    }

    fn configure_in(
        &mut self,
        s: &Session,
        binding: &str,
        mut configuration: Configuration,
    ) -> Result<()> {
        let mut next = self.journal.clone();
        let candidate = next
            .staged
            .as_mut()
            .filter(|r| r.binding == binding && r.matches(s))
            .ok_or(STALE)?;
        // Keep the features used to sign the build preference independent
        // from capabilities learned through successful application requests.
        if configuration.build_contract.is_some() {
            let mut features = candidate.features.clone();
            features.sort();
            features.dedup();
            configuration.required_features = Some(features);
        }
        if !configuration.valid() {
            return Err(INVALID.into());
        }
        if next
            .last_good
            .as_ref()
            .and_then(|r| r.configuration.as_ref())
            .map_or(true, |last| {
                last.auth_required != configuration.auth_required
            })
        {
            candidate.application_used = false;
        }
        candidate.configuration = Some(configuration);
        self.write(next)
    }

    pub(crate) fn trial(&mut self, binding: &str) -> Result<()> {
        self.trial_in(&state(), binding)
    }

    fn trial_in(&mut self, s: &Session, binding: &str) -> Result<()> {
        let mut next = self.journal.clone();
        let candidate = next
            .staged
            .take()
            .filter(|r| r.binding == binding && r.matches(s) && r.configuration.is_some())
            .ok_or(STALE)?;
        let history = next.history(&s.revoked, now());
        if history.blocks_drift(candidate.failure_scope()) {
            return Err("PREVIOUS_FAILURE".into());
        }
        next.trial = Some(Trial {
            candidate,
            fallback: history.last_good,
        });
        self.write(next)
    }

    /// Caller checks the actual instance identity, service contract, readiness
    /// and isolated self-test. Recheck the pin while atomically publishing.
    pub(crate) fn commit(&mut self, binding: &str) -> Result<()> {
        self.commit_in(&state(), binding)
    }

    fn commit_in(&mut self, s: &Session, binding: &str) -> Result<()> {
        let mut next = self.journal.clone();
        let trial = next
            .trial
            .take()
            .filter(|trial| {
                let r = &trial.candidate;
                r.binding == binding && r.matches(s) && s.running.as_ref() == Some(&r.pin)
            })
            .ok_or(STALE)?;
        if next
            .last_good
            .as_ref()
            .is_some_and(|r| r.binding != binding)
        {
            // B might have been withdrawn or failed between a successful
            // A -> B change and the trial of C. Keep A as the usable rollback
            // instead of overwriting it with an ineligible B.
            let eligible = next.history(&s.revoked, now()).last_good;
            let retain_prior = next
                .previous_good
                .as_ref()
                .is_some_and(|p| p.binding != binding && Some(&p.binding) == eligible.as_ref());
            if !retain_prior {
                next.previous_good = next.last_good.take();
            }
        }
        next.last_good = Some(trial.candidate);
        // Passing the startup probe does not demonstrate that a service
        // which crashed on real requests can now survive them. A dormant
        // running counter does not block this retry (see Journal::history).
        if !next
            .failed
            .get(binding)
            .is_some_and(Failure::running_counter)
        {
            next.failed.remove(binding);
        }
        self.write(next)?;
        self.published = true;
        Ok(())
    }

    pub(crate) fn integrated(&mut self) -> Result<()> {
        self.integrated_in(&state())
    }

    fn integrated_in(&mut self, s: &Session) -> Result<()> {
        self.published_record(s)?;
        let mut next = self.journal.clone();
        let r = next.last_good.as_mut().ok_or(STALE)?;
        if !r.matches(s) || s.running.as_ref() != Some(&r.pin) {
            return Err(STALE.into());
        }
        if r.integrated {
            return Ok(());
        }
        r.integrated = true;
        self.write(next)
    }

    /// A successful /apps/ response is stronger evidence than copying setup
    /// instructions. Store only the capabilities needed for future selection.
    pub(crate) fn application_used(&mut self, binding: &str, features: &[String]) -> Result<()> {
        let pin = &self.journal.last_good.as_ref().ok_or(STALE)?.pin;
        // catalog() acquires state internally. Recheck the full immutable pin
        // after obtaining that lock, immediately before journal publication.
        let declared =
            local_package::supports_recorded_features(&pin.key, pin.cc, pin.ctx, features);
        self.application_used_in(&state(), binding, features, declared)
    }

    fn application_used_in(
        &mut self,
        s: &Session,
        binding: &str,
        features: &[String],
        declared: bool,
    ) -> Result<()> {
        self.published_record(s)?;
        let mut next = self.journal.clone();
        let record = next.last_good.as_mut().ok_or(STALE)?;
        if record.binding != binding
            || !record.matches(s)
            || s.running.as_ref() != Some(&record.pin)
            || next
                .failed
                .get(binding)
                .is_some_and(|entry| entry.blocks(now()))
        {
            return Err(STALE.into());
        }
        self.save_application(next, features, declared)
    }

    // Only the supervisor calls this after consuming a successful stop
    // receipt. Stop has already cancelled the job. The same publication,
    // pin, catalog, job, attempt and lack of revocation still have to hold.
    pub(crate) fn final_application(&mut self, features: &[String]) -> Result<()> {
        let pin = &self.journal.last_good.as_ref().ok_or(STALE)?.pin;
        let declared =
            local_package::supports_recorded_features(&pin.key, pin.cc, pin.ctx, features);
        self.final_application_in(&state(), features, declared)
    }

    fn final_application_in(
        &mut self,
        s: &Session,
        features: &[String],
        declared: bool,
    ) -> Result<()> {
        let published = self.published_record(s)?;
        if !s.job.as_ref().is_some_and(|job| job.cancelled())
            || self
                .journal
                .failed
                .get(&published.binding)
                .is_some_and(|entry| entry.blocks(now()))
        {
            return Err(STALE.into());
        }
        self.save_application(self.journal.clone(), features, declared)
    }

    fn save_application(
        &mut self,
        mut next: Journal,
        features: &[String],
        declared: bool,
    ) -> Result<()> {
        let record = next.last_good.as_mut().ok_or(STALE)?;
        if !declared
            || features
                .iter()
                .any(|name| !matches!(name.as_str(), "text" | "tools" | "vision" | "structured"))
        {
            return Err(INVALID.into());
        }
        let mut changed = !record.application_used;
        for feature in features {
            if feature != "text" && !record.features.contains(feature) {
                record.features.push(feature.clone());
                changed = true;
            }
        }
        if !changed {
            return Ok(());
        }
        record.integrated = true;
        record.application_used = true;
        if !record.valid() {
            return Err(INVALID.into());
        }
        self.write(next)
    }

    /// Only failures after successful publication count as running failures.
    /// The supervisor obtains a wait receipt before releasing this attempt.
    pub(crate) fn fail_running(&mut self, binding: &str, hard: bool) -> Result<()> {
        self.fail_running_in(&state(), binding, hard)
    }

    fn fail_running_in(&mut self, s: &Session, binding: &str, hard: bool) -> Result<()> {
        if !s.allowed() || self.published_record(s)?.binding != binding {
            return Err(STALE.into());
        }
        self.save_failure(self.journal.clone(), binding, hard, Phase::Running)?;
        self.published = false;
        Ok(())
    }

    pub(crate) fn fail(&mut self, binding: &str, hard: bool) -> Result<()> {
        self.fail_in(&state(), binding, hard)
    }

    fn fail_in(&mut self, s: &Session, binding: &str, hard: bool) -> Result<()> {
        unhex::<32>(binding)?;
        if self.published {
            return Err(STALE.into());
        }
        let pin = s.pin.as_ref().ok_or(STALE)?;
        let mut next = self.journal.clone();
        let phase = if let Some(t) = next.trial.take() {
            if t.candidate.binding != binding || !t.candidate.owned_by(s) {
                return Err(STALE.into());
            }
            Phase::Trial
        } else if let Some(r) = next.staged.take() {
            if r.binding != binding || !r.owned_by(s) {
                return Err(STALE.into());
            }
            Phase::Staged
        } else {
            Phase::Preparing
        };
        // Cancellation can win after the supervisor's last check but before
        // settlement. Clear only this attempt so the next host cannot mistake
        // an acknowledged stop for a power loss or a broken build.
        if !s.allowed() || !pin.digests.is_disjoint(&s.revoked) || s.revoked.contains(generation(s))
        {
            if !matches!(phase, Phase::Preparing) {
                self.write(next)?;
            }
            return Err(STALE.into());
        }
        self.save_failure(next, binding, hard, phase)
    }

    fn save_failure(
        &mut self,
        mut next: Journal,
        binding: &str,
        hard: bool,
        phase: Phase,
    ) -> Result<()> {
        let reason = if hard {
            FailureKind::Incompatible
        } else {
            FailureKind::Transient
        };
        // fail_in removed the candidate from the prospective journal. Only
        // copy the matching phase's receipt from the still-published state.
        let scope = match phase {
            Phase::Preparing => None,
            Phase::Staged => self.journal.staged.as_ref(),
            Phase::Trial => self.journal.trial.as_ref().map(|trial| &trial.candidate),
            Phase::Running => self.journal.last_good.as_ref(),
        }
        .filter(|r| r.binding == binding)
        .and_then(Record::failure_scope);
        next.failure(binding, reason, phase, now(), scope);
        self.write(next)
    }

    pub(crate) fn abort(&mut self) -> Result<()> {
        self.abort_in(&state())
    }

    fn abort_in(&mut self, s: &Session) -> Result<()> {
        let Some(pending) = self
            .journal
            .trial
            .as_ref()
            .map(|t| &t.candidate)
            .or(self.journal.staged.as_ref())
        else {
            return Ok(());
        };
        if !pending.owned_by(s) {
            return Err(STALE.into());
        }
        let mut next = self.journal.clone();
        next.trial = None;
        next.staged = None;
        self.write(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    fn bind(s: &mut Session, attempt: u64, name: &str) {
        s.bind(
            1,
            attempt,
            Pin {
                key: name.into(),
                cc: 89,
                ctx: 409600,
                files: vec!["existing.strata".into()],
                digests: BTreeSet::from([hash(name), hash("shared model")]),
            },
        )
        .unwrap();
    }
    fn stage(installation: &mut Installation, s: &Session, name: &str) {
        installation
            .stage_in(
                s,
                &hash(name),
                "model",
                8000,
                &["text".into()],
                &["text".into()],
            )
            .unwrap();
        installation
            .configure_in(s, &hash(name), config(true))
            .unwrap();
    }
    fn config(auth_required: bool) -> Configuration {
        Configuration {
            quant: "NVFP4".into(),
            auth_required,
            max_vram_mb: 8192,
            max_ram_mb: 16384,
            max_decode: 128,
            device_sha256: hash("device"),
            weights_sha256: hash("weights"),
            configuration_sha256: Some(hash("config")),
            placement_sha256: Some(hash("placement")),
            build_contract: Some(hash("contract")),
            required_features: None,
            failure_scope: None,
        }
    }
    fn trial(installation: &mut Installation, s: &mut Session, name: &str) {
        stage(installation, s, name);
        installation.trial_in(s, &hash(name)).unwrap();
        s.running = s.pin.clone();
    }
    fn session() -> Session {
        let mut s = Session::default();
        s.begin_job("bundled", 1).unwrap();
        bind(&mut s, 1, "a");
        s
    }

    fn scope(pages: u64) -> FailureScope {
        FailureScope {
            sha256: hash("negative-only"),
            ram_total: 8_323_031_040 + 4096 * pages,
        }
    }

    #[test]
    fn pending_trial_and_recovery_block_only_nearby_linux_boot_variants() {
        let dir = tempfile::tempdir().unwrap();
        let open = || Installation::at(dir.path().into()).unwrap();
        let mut install = open();
        let s = session();
        stage(&mut install, &s, "a");
        let mut a = config(true);
        a.failure_scope = Some(scope(0));
        install.configure_in(&s, &hash("a"), a).unwrap();
        // No negative evidence until this candidate enters Trial.
        assert!(!install.history().blocks_drift(Some(&scope(2))));
        install.trial_in(&s, &hash("a")).unwrap();
        drop(install);
        let pending = Journal::load(dir.path()).unwrap().history(&BTreeSet::new(), now());
        let mut recovered = open();
        for h in [pending, recovered.history()] {
            assert_eq!(h.failed, BTreeSet::from([hash("a")]));
            assert!(h.blocks_drift(Some(&scope(2))));
            assert!(h.blocks_drift(Some(&scope(16))));
            assert!(!h.blocks_drift(None));
            assert!(!h.blocks_drift(Some(&scope(0))));
            assert!(!h.blocks_drift(Some(&scope(17))));
            assert_eq!(h.last_good, None);
            assert_eq!(h.build_contract, None);
        }
        // A different exact binding cannot race the last check at Trial.
        let mut changed = session();
        changed.release(1, 1).unwrap();
        bind(&mut changed, 2, "changed");
        stage(&mut recovered, &changed, "changed");
        let mut drifted = config(true);
        drifted.failure_scope = Some(scope(2));
        recovered.configure_in(&changed, &hash("changed"), drifted).unwrap();
        assert_eq!(
            recovered.trial_in(&changed, &hash("changed")).unwrap_err(),
            "PREVIOUS_FAILURE"
        );
        assert!(Journal::load(dir.path()).unwrap().trial.is_none());
    }

    #[test]
    fn drift_veto_expires_at_the_original_deadline_and_old_journals_stay_exact() {
        let dir = tempfile::tempdir().unwrap();
        let mut journal = Journal::default();
        journal.failure(&hash("old"), FailureKind::Transient, Phase::Trial, 100, None);
        journal.save(dir.path()).unwrap();
        let bytes = fs::read(dir.path().join(JOURNAL)).unwrap();
        assert!(!String::from_utf8_lossy(&bytes).contains("failureScope"));
        let mut journal = Journal::load(dir.path()).unwrap();
        assert_eq!(journal.encoded().unwrap(), bytes);
        let old = journal.history(&BTreeSet::new(), 101);
        assert!(old.failed.contains(&hash("old")));
        assert!(!old.blocks_drift(Some(&scope(2))));
        journal.failure(
            &hash("new"),
            FailureKind::Transient,
            Phase::Running,
            200,
            Some(&scope(2)),
        );
        journal.save(dir.path()).unwrap();
        let mut journal = Journal::load(dir.path()).unwrap();
        let until = journal.failed[&hash("new")].retry_after.unwrap();
        let history = |at| journal.history(&BTreeSet::new(), at);
        assert!(history(until - 1).blocks_drift(Some(&scope(0))));
        assert!(!history(until).blocks_drift(Some(&scope(0))));
        assert!(history(until).failed.is_empty());
        let entry = journal.failed.get_mut(&hash("new")).unwrap();
        entry.failure_scope.as_mut().unwrap().ram_total += 1;
        journal.save(dir.path()).unwrap();
        assert_eq!(Journal::load(dir.path()).err().unwrap(), INVALID);
    }

    #[test]
    fn surviving_coordinator_prevents_recovery_before_any_journal_or_cache_change() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(JOURNAL);
        let mut install = Installation::at(dir.path().into()).unwrap();
        let mut s = session();
        stage(&mut install, &s, "a");
        install.trial_in(&s, &hash("a")).unwrap();
        drop(install);
        let before = fs::read(&path).unwrap();
        let coordinator = lock_file(&dir.path().join(COORDINATOR)).unwrap();
        assert!(matches!(Installation::at(dir.path().into()), Err(error) if error == BUSY));
        assert_eq!(before, fs::read(&path).unwrap());
        drop(coordinator);
        let recovered = Installation::at(dir.path().into()).unwrap();
        assert!(recovered.history().failed.contains(&hash("a")));
        s.release(1, 1).unwrap();
    }

    #[test]
    fn recovery_never_overwrites_a_foreign_or_linked_session_file() {
        let root = tempfile::tempdir().unwrap();
        let file = root.path().join(COORDINATOR);
        drop(lock_file(&file).unwrap());
        fs::write(&file, b"keep").unwrap();
        assert!(Installation::at(root.path().into()).is_err());
        assert_eq!(fs::read(&file).unwrap(), b"keep");
        fs::write(&file, []).unwrap();
        let other = root.path().join("other");
        fs::hard_link(&file, &other).unwrap();
        assert!(Installation::at(root.path().into()).is_err());
        assert!(!root.path().join(JOURNAL).exists());
        fs::remove_file(&other).unwrap();
        assert!(Installation::at(root.path().into()).is_ok());
    }

    #[test]
    fn a06_component_limits_are_shared_by_attempts_but_never_grant_another_job_access() {
        let mut s = session();
        let shared = hash("shared model");
        let a = hash("a");
        let b = hash("b");
        assert_eq!(s.claim_component(&b).unwrap_err(), STALE);
        s.claim_component(&shared).unwrap();
        s.claim_component(&shared).unwrap();
        s.claim_component(&a).unwrap();
        s.component(&a).unwrap().rejected = true;
        s.release(1, 1).unwrap();
        assert_eq!(s.claim_component(&shared).unwrap_err(), STALE);
        bind(&mut s, 2, "b");
        s.claim_component(&shared).unwrap();
        assert_eq!(
            s.claim_component(&shared).unwrap_err(),
            "COMPONENT_UNAVAILABLE"
        );
        s.claim_component(&b).unwrap();
        s.release(1, 2).unwrap();
        bind(&mut s, 3, "a");
        assert_eq!(s.claim_component(&a).unwrap_err(), "COMPONENT_UNAVAILABLE");
        s.end(1).unwrap();
        assert_eq!(s.claim_component(&shared).unwrap_err(), STALE);
        s.begin_job("bundled", 1).unwrap();
        bind(&mut s, 1, "a");
        s.claim_component(&a).unwrap();
        s.revoked.insert(a);
        assert_eq!(s.claim_component(&shared).unwrap_err(), STALE);
    }

    #[test]
    fn build_contract_is_optional_for_legacy_history_and_only_tracks_stable_records() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = session();
        let mut install = Installation::at(dir.path().to_owned()).unwrap();
        let mut old = config(true);
        old.build_contract = None;
        let legacy = serde_json::to_value(&old).unwrap();
        assert!(legacy.get("buildContract").is_none());
        assert!(legacy.get("requiredFeatures").is_none());
        let old: Configuration = serde_json::from_value(legacy).unwrap();
        assert!(old.valid() && old.build_contract.is_none());
        stage(&mut install, &s, "a");
        let mut bad = config(true);
        bad.build_contract = Some("short".into());
        assert!(!bad.valid());
        assert!(install.configure_in(&s, &hash("a"), bad).is_err());
        for invalid in [
            vec!["vision".into(), "tools".into()],
            vec!["text".into(), "text".into()],
            vec!["not an identifier".into()],
            (0..65).map(|n| format!("valid-{n:02}")).collect(),
        ] {
            let mut invalid_config = config(true);
            invalid_config.required_features = Some(invalid);
            assert!(!invalid_config.valid());
        }
        install.configure_in(&s, &hash("a"), old).unwrap();
        install.trial_in(&s, &hash("a")).unwrap();
        s.running = s.pin.clone();
        install.commit_in(&s, &hash("a")).unwrap();
        assert_eq!(install.history().build_contract, None);
        s.release(1, 1).unwrap();
        bind(&mut s, 2, "b");
        trial(&mut install, &mut s, "b");
        assert_eq!(install.history().build_contract, None);
        install.commit_in(&s, &hash("b")).unwrap();
        assert_eq!(install.history().build_contract, Some(hash("contract")));
        s.revoked.insert(hash("b"));
        let prior = install.journal.history(&s.revoked, now());
        assert_eq!(prior.last_good, Some(hash("a")));
        assert_eq!(prior.build_contract, None);
        assert_eq!(prior.build_features, None);
    }

    #[test]
    fn only_a_changed_configuration_of_the_authorized_review_can_be_replanned() {
        let mut s = session();
        let preflight = hash("initial");
        let full = hash("new");
        let check = |s: &mut Session| s.review("bundled", "a", 89, 409600, &full, true);
        assert_eq!(check(&mut s).unwrap_err(), "COMPONENT_REVIEW");
        for (cc, ctx) in [(86, 409600), (89, 32768)] {
            s.review("bundled", "a", cc, ctx, &preflight, false)
                .unwrap();
            assert_eq!(check(&mut s).unwrap_err(), "COMPONENT_REVIEW");
        }
        s.review("bundled", "a", 89, 409600, &preflight, false)
            .unwrap();
        assert_eq!(
            s.review("changed", "a", 89, 409600, &full, true)
                .unwrap_err(),
            STALE
        );
        assert_eq!(
            s.review("bundled", "b", 89, 409600, &full, true)
                .unwrap_err(),
            STALE
        );
        assert_eq!(check(&mut s).unwrap_err(), "REVIEW_CHANGED");
        assert_eq!(check(&mut s).unwrap_err(), "REVIEW_CHANGED");
        s.review("bundled", "a", 89, 409600, &full, false).unwrap();
        check(&mut s).unwrap();
        s.revoked.insert(hash("a"));
        assert_eq!(
            s.review("bundled", "a", 89, 409600, &preflight, true)
                .unwrap_err(),
            STALE
        );
    }

    #[test]
    fn stop_ack_can_narrow_a_published_service_but_never_resurrect_a_withdrawal() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = session();
        let mut install = Installation::at(dir.path().to_owned()).unwrap();
        let a = hash("a");
        let schema = ["structured".to_string()];
        let cancel = Arc::new(AtomicBool::new(false));
        s.job.as_mut().unwrap().cancel = Some(cancel.clone());
        trial(&mut install, &mut s, "a");
        assert!(install.final_application_in(&s, &schema, true).is_err());
        install.commit_in(&s, &a).unwrap();
        assert!(install.final_application_in(&s, &schema, true).is_err());
        cancel.store(true, Ordering::Release);
        assert!(install.application_used_in(&s, &a, &schema, true).is_err());
        assert!(install.final_application_in(&s, &schema, false).is_err());
        assert!(!install.history().application_used);
        s.running = None;
        install.final_application_in(&s, &schema, true).unwrap();
        let stable = install.history();
        assert!(stable.integrated && stable.application_used);
        assert!(stable.last_features.contains(&schema[0]));
        s.revoked.insert(a);
        assert!(install
            .final_application_in(&s, &["tools".into()], true)
            .is_err());
        assert_eq!(install.history().last_features, stable.last_features);
    }

    #[test]
    fn copied_setup_and_real_application_use_have_separate_lifetimes() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = session();
        let mut install = Installation::at(dir.path().to_owned()).unwrap();
        let a = hash("a");
        let b = hash("b");
        let tools = ["tools".to_string()];
        let vision = ["vision".to_string()];
        trial(&mut install, &mut s, "a");
        assert_eq!(
            install
                .application_used_in(&s, &a, &tools, true)
                .unwrap_err(),
            STALE
        );
        install.commit_in(&s, &a).unwrap();
        install.integrated_in(&s).unwrap();
        assert!(install.history().integrated && !install.history().application_used);
        // Old journals carry only the explicit copy marker.
        let mut legacy = serde_json::to_value(&install.journal).unwrap();
        legacy["lastGood"]
            .as_object_mut()
            .unwrap()
            .remove("userFeatures");
        legacy["lastGood"]
            .as_object_mut()
            .unwrap()
            .remove("applicationUsed");
        let body = legacy.to_string();
        let old = Envelope {
            schema: 1,
            sha256: hash(&body),
            body,
        };
        commit(dir.path(), JOURNAL, &serde_json::to_vec(&old).unwrap()).unwrap();
        install.journal = Journal::load(dir.path()).unwrap();
        assert!(!install.history().application_used);
        assert_eq!(
            install.history().last_requested_features,
            Some(vec!["text".into()])
        );
        let before = fs::read(dir.path().join(JOURNAL)).unwrap();
        assert_eq!(
            install
                .application_used_in(&s, &b, &tools, true)
                .unwrap_err(),
            STALE
        );
        assert_eq!(
            install
                .application_used_in(&s, &a, &tools, false)
                .unwrap_err(),
            INVALID
        );
        assert_eq!(
            install
                .application_used_in(&s, &a, &["prompt".into()], true)
                .unwrap_err(),
            INVALID
        );
        assert_eq!(fs::read(dir.path().join(JOURNAL)).unwrap(), before);
        install.application_used_in(&s, &a, &tools, true).unwrap();
        install.application_used_in(&s, &a, &vision, true).unwrap();
        let after = fs::read(dir.path().join(JOURNAL)).unwrap();
        install.application_used_in(&s, &a, &tools, true).unwrap();
        assert_eq!(fs::read(dir.path().join(JOURNAL)).unwrap(), after);
        let history = install.history();
        assert!(history.integrated && history.application_used);
        assert_eq!(history.last_features, ["text", "tools", "vision"]);
        assert_eq!(history.build_features, Some(vec!["text".into()]));
        assert_eq!(history.last_requested_features, Some(vec!["text".into()]));
        s.running = None;
        assert_eq!(
            install.application_used_in(&s, &a, &[], true).unwrap_err(),
            STALE
        );
        s.release(1, 1).unwrap();
        bind(&mut s, 2, "b");
        install
            .stage_in(
                &s,
                &b,
                "model",
                8000,
                &history.last_features,
                &["text".into()],
            )
            .unwrap();
        install.configure_in(&s, &b, config(true)).unwrap();
        install.trial_in(&s, &b).unwrap();
        s.running = s.pin.clone();
        install.commit_in(&s, &b).unwrap();
        let replacement = install.history();
        assert!(replacement.integrated && !replacement.application_used);
        assert_eq!(replacement.last_features, history.last_features);
        assert_eq!(
            replacement.last_requested_features,
            Some(vec!["text".into()])
        );
        assert_eq!(
            replacement.build_features,
            Some(history.last_features.clone())
        );
        assert!(!replacement.build_application_used);
        s.revoked.insert(b.clone());
        let recovered = install.journal.history(&s.revoked, now());
        assert!(!recovered.application_used && recovered.build_application_used);
        assert_eq!(recovered.last_good, Some(a));
        assert_eq!(recovered.last_features, ["text", "tools", "vision"]);
        assert_eq!(recovered.build_features, Some(vec!["text".into()]));
        assert_eq!(
            install
                .application_used_in(&s, &b, &tools, true)
                .unwrap_err(),
            STALE
        );
    }

    #[test]
    fn endpoint_survives_restarts_without_confusing_user_choices_and_learned_features() {
        let dir = tempfile::tempdir().unwrap();
        let tools = vec!["tools".to_owned()];
        let vision = vec!["vision".to_owned()];
        let both = vec!["tools".to_owned(), "vision".to_owned()];
        let start = |key: &str, ctx: u32, required: &[String], user: &[String], auth: bool| {
            // Reopen the on-disk journal on each restart. Even identical job
            // numbers do not identify a previous service.
            let mut install = Installation::at(dir.path().to_owned()).unwrap();
            let mut s = Session::default();
            s.begin_job("bundled", 1).unwrap();
            bind(&mut s, 1, key);
            s.pin.as_mut().unwrap().ctx = ctx;
            let binding = hash(key);
            install
                .stage_in(&s, &binding, "model", 8000, required, user)
                .unwrap();
            install.configure_in(&s, &binding, config(auth)).unwrap();
            install.trial_in(&s, &binding).unwrap();
            s.running = s.pin.clone();
            install.commit_in(&s, &binding).unwrap();
            (install, s)
        };
        {
            let (mut install, s) = start("a", 32768, &tools, &tools, true);
            install
                .application_used_in(&s, &hash("a"), &vision, true)
                .unwrap();
            let history = install.history();
            assert!(history.integrated && history.application_used);
            assert_eq!(history.last_requested_features.as_ref(), Some(&tools));
            assert_eq!(history.last_features, both);
        }
        // A different window preserves the endpoint but neither the old
        // application's receipt nor the old trial's recovery eligibility.
        for _ in 0..2 {
            let (install, _) = start("b", 65536, &both, &tools, true);
            let history = install.history();
            assert!(history.integrated && !history.application_used);
            assert_eq!(history.last_requested_features.as_ref(), Some(&tools));
            assert_eq!(history.last_features, both);
            assert_eq!(history.build_features.as_ref(), Some(&both));
            assert_eq!(history.previous_good, None);
            let revoked = install.journal.history(&BTreeSet::from([hash("b")]), now());
            assert!(
                revoked.integrated
                    && revoked.last_good.is_none()
                    && revoked.previous_good.is_none()
            );
            assert_eq!(revoked.last_requested_features.as_ref(), Some(&tools));
        }
        // The user unchecks tools while the application still needs vision.
        for _ in 0..2 {
            let (install, _) = start("c", 65536, &vision, &[], true);
            let history = install.history();
            assert!(history.integrated && !history.application_used);
            assert_eq!(history.last_requested_features, Some(vec![]));
            assert_eq!(history.last_features, vision);
            assert_eq!(history.build_features.as_ref(), Some(&vision));
        }
        {
            let (mut install, s) = start("c", 65536, &vision, &[], true);
            install
                .application_used_in(&s, &hash("c"), &vision, true)
                .unwrap();
        }
        {
            let (install, _) = start("c", 65536, &vision, &[], true);
            assert!(install.history().application_used);
        }
        {
            let (install, _) = start("c", 65536, &vision, &[], false);
            let history = install.history();
            assert_eq!(history.last_auth_required, Some(false));
            assert!(history.integrated && !history.application_used);
            assert_eq!(history.previous_good, None);
        }
    }

    #[test]
    fn changing_the_model_or_endpoint_does_not_carry_an_application_binding() {
        let dir = tempfile::tempdir().unwrap();
        let mut install = Installation::at(dir.path().into()).unwrap();
        let mut s = session();
        trial(&mut install, &mut s, "a");
        install.commit_in(&s, &hash("a")).unwrap();
        install
            .application_used_in(&s, &hash("a"), &[], true)
            .unwrap();
        s.release(1, 1).unwrap();
        bind(&mut s, 2, "b");
        for (model, port) in [("another-model", 8000), ("model", 8001)] {
            install
                .stage_in(&s, &hash("b"), model, port, &["text".into()], &[])
                .unwrap();
            let staged = install.journal.staged.as_ref().unwrap();
            assert!(!staged.integrated && !staged.application_used);
            install.abort_in(&s).unwrap();
            assert!(install.history().integrated && install.history().application_used);
        }
        assert!(install
            .stage_in(&s, &hash("b"), "model", 8000, &[], &["vision".into()])
            .is_err());
        assert!(install.journal.staged.is_none());
    }

    #[test]
    fn preview_does_not_mutate_a_live_trial_or_drop_auth_on_revocation() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("application");
        components::create_private(&root).unwrap();
        let store = root.join("installation-v1");
        assert!(preview_history(&root).unwrap().last_auth_required.is_none());
        assert!(!store.exists());
        components::create_private(&store).unwrap();
        let mut s = session();
        let mut install = Installation::at(store.clone()).unwrap();
        install
            .stage_in(
                &s,
                &hash("a"),
                "model",
                8000,
                &["text".into()],
                &["text".into()],
            )
            .unwrap();
        assert!(install.trial_in(&s, &hash("a")).is_err());
        trial(&mut install, &mut s, "a");
        install.commit_in(&s, &hash("a")).unwrap();
        let prior = preview_history(&root).unwrap();
        assert_eq!(prior.last_auth_required, Some(true));
        assert!(!prior.integrated);
        install.integrated_in(&s).unwrap();
        s.release(1, 1).unwrap();
        bind(&mut s, 2, "b");
        trial(&mut install, &mut s, "b");
        let record = store.join(JOURNAL);
        let before = fs::read(&record).unwrap();
        let preview = preview_history(&root).unwrap();
        assert_eq!(preview.last_good, Some(hash("a")));
        assert_eq!(preview.last_auth_required, Some(true));
        assert!(preview.integrated && preview.failed.contains(&hash("b")));
        assert_eq!(fs::read(&record).unwrap(), before);
        assert!(Journal::load(&store).unwrap().trial.is_some());
        install.commit_in(&s, &hash("b")).unwrap();
        let revoked = BTreeSet::from([hash("shared model")]);
        let contract = Journal::load(&store).unwrap().history(&revoked, now());
        assert_eq!(contract.last_good, None);
        assert_eq!(contract.previous_good, None);
        assert_eq!(contract.build_contract, None);
        assert_eq!(contract.build_features, None);
        assert_eq!(contract.last_features, ["text"]);
        assert_eq!(contract.last_port, Some(8000));
        assert_eq!(contract.last_model.as_deref(), Some("model"));
        assert_eq!(contract.last_auth_required, Some(true));
        assert!(contract.integrated);
        s.release(1, 2).unwrap();
        bind(&mut s, 3, "c");
        stage(&mut install, &s, "c");
        install.configure_in(&s, &hash("c"), config(false)).unwrap();
        install.trial_in(&s, &hash("c")).unwrap();
        s.running = s.pin.clone();
        install.commit_in(&s, &hash("c")).unwrap();
        let changed = preview_history(&root).unwrap();
        assert_eq!(changed.last_auth_required, Some(false));
        assert!(changed.integrated && !changed.application_used);
    }

    #[test]
    fn another_process_cannot_recover_an_in_progress_trial() {
        const CHILD: &str = "IDLETOKEN_TEST_TRIAL_LOCK";
        if let Some(path) = std::env::var_os(CHILD) {
            assert_eq!(Installation::at(path.into()).err().unwrap(), BUSY);
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut s = session();
        let mut install = Installation::at(dir.path().to_owned()).unwrap();
        trial(&mut install, &mut s, "a");
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .env(CHILD, dir.path())
            .args(["--exact", "distribution::installation::tests::another_process_cannot_recover_an_in_progress_trial"])
            .output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        assert!(Journal::load(dir.path()).unwrap().trial.is_some());
        install.commit_in(&s, &hash("a")).unwrap();
    }

    #[test]
    fn generation_and_attempt_grants_are_exclusive_and_cancel_wins() {
        let mut s = session();
        let pin = s.pin.clone().unwrap();
        assert!(s.begin_job("bundled", 2).is_err());
        assert!(s.end(2).is_err());
        assert!(s.release(1, 2).is_err());
        assert!(s.bind(1, 2, pin.clone()).is_err());
        s.release(1, 1).unwrap();
        assert!(!s.allowed());
        assert!(s.begin_job("bundled", 2).is_err());
        assert!(s.bind(1, 1, pin.clone()).is_err());
        s.revoked.insert(hash("a"));
        assert!(s.bind(1, 2, pin).is_err());
        let cancel = Arc::new(AtomicBool::new(false));
        s.job.as_mut().unwrap().cancel = Some(cancel.clone());
        bind(&mut s, 2, "b");
        assert!(s.allowed());
        cancel.store(true, Ordering::Release);
        assert!(!s.allowed());
        let pin = s.pin.clone().unwrap();
        s.release(1, 2).unwrap();
        assert!(s.bind(1, 3, pin).is_err());
        s.end(1).unwrap();
        assert!(s.begin_job("obsolete", 2).is_err());
    }

    #[test]
    fn interrupted_trial_preserves_a_and_rejects_withdrawn_recovery() {
        let dir = tempfile::tempdir().unwrap();
        let open = || Installation::at(dir.path().to_owned());
        let mut s = session();
        let mut install = open().unwrap();
        assert_eq!(open().err().unwrap(), BUSY);
        trial(&mut install, &mut s, "a");
        install.commit_in(&s, &hash("a")).unwrap();
        s.release(1, 1).unwrap();
        s.running = None;
        bind(&mut s, 2, "b");
        stage(&mut install, &s, "b");
        assert!(install.commit_in(&s, &hash("b")).is_err());
        assert_eq!(install.history().last_good, Some(hash("a")));
        install.trial_in(&s, &hash("b")).unwrap();
        assert!(install.commit_in(&s, &hash("b")).is_err());
        drop(install); // power failure between spawning and a readiness receipt
        let mut install = open().unwrap();
        let history = install.history();
        assert_eq!(history.last_good, Some(hash("a")));
        assert_eq!(history.last_model.as_deref(), Some("model"));
        assert_eq!(history.last_port, Some(8000));
        assert_eq!(history.last_features, ["text"]);
        assert!(history.failed.contains(&hash("b")));
        assert!(install
            .stage_in(&s, &hash("b"), "model", 8000, &[], &[])
            .is_err());
        s.revoked.insert(hash("a"));
        assert_eq!(install.journal.history(&s.revoked, now()).last_good, None);
        s.release(1, 2).unwrap();
        bind(&mut s, 3, "fixed");
        trial(&mut install, &mut s, "fixed");
        s.revoked.insert(hash("fixed"));
        assert!(install.commit_in(&s, &hash("fixed")).is_err());
        install.abort_in(&s).unwrap();
        assert!(install.journal.trial.is_none());
    }

    #[test]
    fn interrupted_rollback_to_previously_good_a_is_not_a_new_failed_trial() {
        let dir = tempfile::tempdir().unwrap();
        let open = || Installation::at(dir.path().to_owned()).unwrap();
        let mut install = open();
        let mut s = session();
        trial(&mut install, &mut s, "a");
        install.commit_in(&s, &hash("a")).unwrap();
        s.release(1, 1).unwrap();
        bind(&mut s, 2, "b");
        trial(&mut install, &mut s, "b");
        install.commit_in(&s, &hash("b")).unwrap();
        s.release(1, 2).unwrap();
        s.revoked.insert(hash("b"));
        assert_eq!(
            install.journal.history(&s.revoked, now()).last_good,
            Some(hash("a"))
        );
        bind(&mut s, 3, "a");
        trial(&mut install, &mut s, "a");
        drop(install);
        let install = open();
        let retry = install.journal.failed[&hash("a")].retry_after.unwrap();
        assert_eq!(
            install.journal.history(&s.revoked, retry - 1).last_good,
            None
        );
        assert_eq!(
            install.journal.history(&s.revoked, retry).last_good,
            Some(hash("a"))
        );
        s.revoked.insert(hash("a"));
        assert_eq!(install.journal.history(&s.revoked, retry).last_good, None);
    }

    #[test]
    fn a10_eligible_a_survives_withdrawn_b_then_c_commit_and_another_interruption() {
        let dir = tempfile::tempdir().unwrap();
        let open = || Installation::at(dir.path().to_owned()).unwrap();
        let mut install = open();
        let mut s = session();
        trial(&mut install, &mut s, "a");
        install.commit_in(&s, &hash("a")).unwrap();
        s.release(1, 1).unwrap();
        bind(&mut s, 2, "b");
        trial(&mut install, &mut s, "b");
        install.commit_in(&s, &hash("b")).unwrap();
        s.release(1, 2).unwrap();
        s.revoked.insert(hash("b"));
        bind(&mut s, 3, "c");
        trial(&mut install, &mut s, "c");
        let record = Journal::load(dir.path()).unwrap().trial.unwrap();
        assert_eq!(record.fallback, Some(hash("a")));
        install.commit_in(&s, &hash("c")).unwrap();
        s.release(1, 3).unwrap();
        drop(install);
        let mut install = open();
        let stable = install.journal.history(&s.revoked, now());
        assert_eq!(stable.last_good, Some(hash("c")));
        assert_eq!(stable.previous_good, Some(hash("a")));
        s.revoked.insert(hash("c"));
        assert_eq!(
            install.journal.history(&s.revoked, now()).last_good,
            Some(hash("a"))
        );
        bind(&mut s, 4, "a");
        trial(&mut install, &mut s, "a");
        drop(install);
        let install = open();
        let retry = install.journal.failed[&hash("a")].retry_after.unwrap();
        assert_eq!(
            install.journal.history(&s.revoked, retry).last_good,
            Some(hash("a"))
        );
        s.revoked.insert(hash("shared model"));
        assert_eq!(install.journal.history(&s.revoked, retry).last_good, None);
    }

    #[test]
    fn a10_new_app_use_on_b_can_only_request_a_fresh_probe_of_a() {
        for prior_use in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let mut install = Installation::at(dir.path().to_owned()).unwrap();
            let mut s = session();
            let a = hash("a");
            let b = hash("b");
            trial(&mut install, &mut s, "a");
            install.commit_in(&s, &a).unwrap();
            install.integrated_in(&s).unwrap();
            if prior_use {
                install
                    .application_used_in(&s, &a, &["vision".into()], true)
                    .unwrap();
            }
            let prior = install.history();
            s.release(1, 1).unwrap();
            bind(&mut s, 2, "b");
            install
                .stage_in(&s, &b, "model", 8000, &prior.last_features, &["text".into()])
                .unwrap();
            install.configure_in(&s, &b, config(true)).unwrap();
            install.trial_in(&s, &b).unwrap();
            s.running = s.pin.clone();
            install.commit_in(&s, &b).unwrap();
            install
                .application_used_in(&s, &b, &["tools".into()], true)
                .unwrap();
            assert!(install.journal.recovery_probe(&b, &s.revoked, now()).is_none());
            install.fail_running_in(&s, &b, false).unwrap();
            s.release(1, 2).unwrap();
            let saved = Journal::load(dir.path()).unwrap();
            let at = saved.failed[&b].timestamp;
            let history = saved.history(&s.revoked, at);
            assert!(history.last_good.is_none() && history.previous_good.is_none());
            assert!(!history.build_application_used && history.application_used);
            assert_eq!(history.learned_failures.len(), 1);
            assert_eq!(history.learned_failures[0].binding, b);
            assert_eq!(history.failed.len(), 1);
            assert_eq!(history.last_features.iter().any(|f| f == "vision"), prior_use);
            assert!(history.last_features.iter().any(|f| f == "tools"));
            let probe = saved.recovery_probe(&b, &s.revoked, at).unwrap();
            assert_eq!(probe.binding, a);
            assert_eq!(probe.contract, hash("contract"));
            assert_eq!(probe.original, ["text"]);
            assert!(saved.recovery_probe(&a, &s.revoked, at).is_none());
            let until = saved.failed[&b].retry_after.unwrap();
            assert!(saved.recovery_probe(&b, &s.revoked, until).is_none());
            for digest in [a.clone(), b.clone(), hash("shared model"), "bundled".into()] {
                assert!(saved.recovery_probe(&b, &BTreeSet::from([digest]), at).is_none());
            }
            for edit in [
                |p: &mut Record| p.port += 1,
                |p: &mut Record| p.model.push('2'),
                |p: &mut Record| p.pin.ctx /= 2,
                |p: &mut Record| p.pin.cc += 1,
                |p: &mut Record| p.configuration.as_mut().unwrap().auth_required = false,
                |p: &mut Record| p.configuration.as_mut().unwrap().max_ram_mb += 1,
                |p: &mut Record| p.configuration.as_mut().unwrap().max_vram_mb += 1,
                |p: &mut Record| p.configuration.as_mut().unwrap().max_decode += 1,
                |p: &mut Record| p.configuration.as_mut().unwrap().quant = "Q4".into(),
                |p: &mut Record| p.configuration.as_mut().unwrap().weights_sha256 = hash("other"),
                |p: &mut Record| p.configuration.as_mut().unwrap().device_sha256 = hash("other"),
                |p: &mut Record| p.configuration.as_mut().unwrap().build_contract = None,
                |p: &mut Record| p.configuration.as_mut().unwrap().required_features = None,
                |p: &mut Record| p.user_features = None,
            ] {
                let mut changed = saved.clone();
                edit(changed.previous_good.as_mut().unwrap());
                assert!(changed.recovery_probe(&b, &s.revoked, at).is_none());
            }
            for edit in [
                |r: &mut Record| r.application_used = false,
                |r: &mut Record| r.features.retain(|f| f != "text" && f != "vision"),
                |r: &mut Record| r.features.push("audio".into()),
                |r: &mut Record| r.user_features = Some(vec!["text".into(), "tools".into()]),
                |r: &mut Record| {
                    r.configuration.as_mut().unwrap().required_features = Some(r.features.clone());
                },
            ] {
                let mut changed = saved.clone();
                edit(changed.last_good.as_mut().unwrap());
                assert!(changed.recovery_probe(&b, &s.revoked, at).is_none());
            }
            let mut failed = saved.clone();
            failed.failure(&a, FailureKind::Incompatible, Phase::Trial, at, None);
            assert!(failed.recovery_probe(&b, &s.revoked, at).is_none());
            // A trial of A with the expanded contract cannot inherit either
            // instance's application-use receipt, even after its own commit.
            let repaired = hash("a with tools");
            bind(&mut s, 3, "a");
            install
                .stage_in(
                    &s,
                    &repaired,
                    "model",
                    8000,
                    &history.last_features,
                    &["text".into()],
                )
                .unwrap();
            install.configure_in(&s, &repaired, config(true)).unwrap();
            install.trial_in(&s, &repaired).unwrap();
            assert!(install.journal.recovery_probe(&b, &s.revoked, at).is_none());
            s.running = s.pin.clone();
            install.commit_in(&s, &repaired).unwrap();
            let live = install.history();
            assert_eq!(live.last_good, Some(repaired));
            assert_eq!(live.last_features, history.last_features);
            assert!(!live.application_used && !live.build_application_used);
            assert!(live.failed.contains(&b));
            // A new process re-derives the veto from B in the previous slot,
            // until the original deadline. A's new trial creates no failure.
            let closed = Journal::load(dir.path()).unwrap();
            assert_eq!(closed.failed.len(), 1);
            assert_eq!(closed.failed[&b].count, 1);
            assert_eq!(closed.failed[&b].retry_after, Some(until));
            let veto = closed.history(&s.revoked, until - 1).learned_failures;
            assert_eq!(veto.len(), 1);
            assert_eq!(veto[0].binding, b);
            assert!(closed.history(&s.revoked, until).learned_failures.is_empty());
            assert!(closed
                .history(&BTreeSet::from([b.clone()]), at)
                .learned_failures
                .is_empty());
            for edit in [
                |j: &mut Journal| j.last_good.as_mut().unwrap().port += 1,
                |j: &mut Journal| j.last_good.as_mut().unwrap().user_features = Some(vec![]),
                |j: &mut Journal| j.last_good.as_mut().unwrap().features.push("structured".into()),
                |j: &mut Journal| j.previous_good.as_mut().unwrap().application_used = false,
                |j: &mut Journal| j.failed.values_mut().next().unwrap().phase = Phase::Trial,
            ] {
                let mut changed = closed.clone();
                edit(&mut changed);
                assert!(changed.history(&s.revoked, at).learned_failures.is_empty());
            }
        }
    }

    #[test]
    fn a10_running_failure_round_trips_and_rebinding_never_inherits_a_child() {
        let dir = tempfile::tempdir().unwrap();
        let mut install = Installation::at(dir.path().to_owned()).unwrap();
        let mut s = session();
        trial(&mut install, &mut s, "a");
        install.commit_in(&s, &hash("a")).unwrap();
        s.release(1, 1).unwrap();
        bind(&mut s, 2, "b");
        trial(&mut install, &mut s, "b");
        install.commit_in(&s, &hash("b")).unwrap();
        install.fail_running_in(&s, &hash("b"), false).unwrap();
        let record = Journal::load(dir.path()).unwrap();
        assert!(matches!(record.failed[&hash("b")].phase, Phase::Running));
        assert_eq!(record.history(&s.revoked, now()).last_good, Some(hash("a")));
        s.release(1, 2).unwrap();
        assert!(s.running.is_none() && s.pin.is_none());
        bind(&mut s, 3, "a");
        stage(&mut install, &s, "a");
        install.trial_in(&s, &hash("a")).unwrap();
        assert!(install.commit_in(&s, &hash("a")).is_err());
        s.running = s.pin.clone();
        install.commit_in(&s, &hash("a")).unwrap();
        assert_eq!(install.history().last_good, Some(hash("a")));
        for phase in ["preparing", "staged", "trial", "running"] {
            assert!(serde_json::from_value::<Phase>(serde_json::json!(phase)).is_ok());
        }
    }

    #[test]
    fn a10_repeated_post_ready_crashes_back_off_until_a_verified_clean_stop() {
        let dir = tempfile::tempdir().unwrap();
        let open = || Installation::at(dir.path().to_owned()).unwrap();
        let mut install = open();
        let mut s = session();
        let a = hash("a");
        let b = hash("b");
        trial(&mut install, &mut s, "a");
        install.commit_in(&s, &a).unwrap();
        s.release(1, 1).unwrap();
        for (attempt, expected_ms) in [(2, 30_000), (4, 60_000)] {
            bind(&mut s, attempt, "b");
            trial(&mut install, &mut s, "b");
            install.commit_in(&s, &b).unwrap();
            assert_eq!(install.history().last_good, Some(b.clone()));
            assert!(!install.history().failed.contains(&b));
            if attempt == 4 {
                // An expired counter cannot invalidate the republished
                // service or prevent real application-use evidence.
                install.integrated_in(&s).unwrap();
                install.application_used_in(&s, &b, &[], true).unwrap();
                assert!(install.history().application_used);
            }
            assert_eq!(install.fail_in(&s, &b, false).unwrap_err(), STALE);
            assert_eq!(install.fail_running_in(&s, &a, false).unwrap_err(), STALE);
            s.running = None; // the child's wait receipt may already have arrived
            install.fail_running_in(&s, &b, false).unwrap();
            assert_eq!(install.fail_running_in(&s, &b, false).unwrap_err(), STALE);
            assert_eq!(install.history().last_good, Some(a.clone()));
            let failure = &install.journal.failed[&b];
            assert!(failure.running_counter());
            assert_eq!(
                failure.retry_after.unwrap() - failure.timestamp,
                expected_ms
            );
            s.release(1, attempt).unwrap();
            bind(&mut s, attempt + 1, "a");
            trial(&mut install, &mut s, "a");
            install.commit_in(&s, &a).unwrap();
            install.finish_publication(&s).unwrap();
            s.release(1, attempt + 1).unwrap();

            // Advance just the retry deadline and reopen the actual journal.
            let failure = install.journal.failed.get_mut(&b).unwrap();
            let expiration = now() - 1;
            failure.retry_after = Some(expiration);
            failure.timestamp = expiration - expected_ms;
            install.journal.save(dir.path()).unwrap();
            drop(install);
            install = open();
            assert!(install.journal.failed[&b].running_counter());
        }
        bind(&mut s, 6, "b");
        trial(&mut install, &mut s, "b");
        install.commit_in(&s, &b).unwrap();
        let cancel = Arc::new(AtomicBool::new(true));
        s.job.as_mut().unwrap().cancel = Some(cancel);
        assert_eq!(install.fail_running_in(&s, &b, false).unwrap_err(), STALE);
        install.abort_in(&s).unwrap(); // explicit Stop clears only pending stages
        s.running = None;
        install.finish_publication(&s).unwrap();
        assert!(Journal::load(dir.path()).unwrap().failed.is_empty());
        assert_eq!(install.finish_publication(&s).unwrap_err(), STALE);
    }

    #[test]
    fn a10_reopening_a_previous_success_does_not_publish_or_inherit_an_old_stage() {
        let dir = tempfile::tempdir().unwrap();
        let open = || Installation::at(dir.path().to_owned()).unwrap();
        let mut install = open();
        let mut s = session();
        let a = hash("a");
        trial(&mut install, &mut s, "a");
        install.commit_in(&s, &a).unwrap();
        drop(install);
        // The same numerical job/attempt and exact pin can occur after a restart.
        let mut install = open();
        assert_eq!(install.fail_running_in(&s, &a, false).unwrap_err(), STALE);
        assert_eq!(install.integrated_in(&s).unwrap_err(), STALE);
        stage(&mut install, &s, "a");
        drop(install);
        let mut install = open();
        assert!(install.journal.staged.is_none());
        assert!(install.history().failed.is_empty());
        install.fail_in(&s, &a, false).unwrap();
        let record = Journal::load(dir.path()).unwrap();
        assert!(matches!(record.failed[&a].phase, Phase::Preparing));
        assert_eq!(record.last_good.unwrap().binding, a);
    }

    #[test]
    fn a02_cancellation_or_withdrawal_at_settlement_discards_only_the_owned_attempt() {
        for trial_started in [false, true] {
            for withdrawal in [false, true] {
                let dir = tempfile::tempdir().unwrap();
                let open = || Installation::at(dir.path().to_owned()).unwrap();
                let mut install = open();
                let mut s = session();
                trial(&mut install, &mut s, "a");
                install.commit_in(&s, &hash("a")).unwrap();
                s.release(1, 1).unwrap();
                bind(&mut s, 2, "b");
                let cancel = Arc::new(AtomicBool::new(false));
                s.job.as_mut().unwrap().cancel = Some(cancel.clone());
                stage(&mut install, &s, "b");
                if trial_started {
                    install.trial_in(&s, &hash("b")).unwrap();
                }
                let before = fs::read(dir.path().join(JOURNAL)).unwrap();
                let mut other = session();
                other.release(1, 1).unwrap();
                bind(&mut other, 3, "b");
                assert_eq!(install.abort_in(&other).unwrap_err(), STALE);
                assert_eq!(
                    install.fail_in(&other, &hash("b"), true).unwrap_err(),
                    STALE
                );
                assert_eq!(install.fail_in(&s, &hash("a"), true).unwrap_err(), STALE);
                assert_eq!(fs::read(dir.path().join(JOURNAL)).unwrap(), before);

                if withdrawal {
                    s.withdraw(&BTreeSet::from([hash("b")]));
                } else {
                    cancel.store(true, Ordering::Release);
                }
                assert!(cancel.load(Ordering::Acquire));
                assert_eq!(install.fail_in(&s, &hash("b"), true).unwrap_err(), STALE);
                let saved = Journal::load(dir.path()).unwrap();
                assert!(saved.staged.is_none() && saved.trial.is_none());
                assert!(saved.failed.is_empty());
                assert_eq!(saved.history(&s.revoked, now()).last_good, Some(hash("a")));
                // A second cancellation or a late Preparing callback is inert.
                install.abort_in(&s).unwrap();
                assert_eq!(install.fail_in(&s, &hash("b"), false).unwrap_err(), STALE);
                drop(install);
                assert!(open().journal.failed.is_empty());
            }
        }
    }

    #[test]
    fn an_unrelated_withdrawal_preserves_real_stage_and_trial_failure_reasons() {
        for started in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let mut install = Installation::at(dir.path().into()).unwrap();
            let mut s = session();
            let binding = hash("a");
            stage(&mut install, &s, "a");
            if started {
                install.trial_in(&s, &binding).unwrap();
            }
            s.withdraw(&BTreeSet::from([hash("unrelated")]));
            install.fail_in(&s, &binding, true).unwrap();
            let saved = Journal::load(dir.path()).unwrap();
            assert!(saved.staged.is_none() && saved.trial.is_none());
            assert!(matches!(
                (started, saved.failed[&binding].phase),
                (true, Phase::Trial) | (false, Phase::Staged)
            ));
            assert!(saved.failed[&binding].retry_after.is_none());
        }
    }

    #[test]
    fn transient_backoff_survives_restart_and_old_counters_are_collected() {
        let dir = tempfile::tempdir().unwrap();
        let open = || Installation::at(dir.path().to_owned()).unwrap();
        let mut install = open();
        let key = hash("a");
        install.journal.failure(
            &key,
            FailureKind::Transient,
            Phase::Preparing,
            now() - 31_000,
            None,
        );
        install.journal.failure(
            &hash("old"),
            FailureKind::Transient,
            Phase::Preparing,
            now() - RETAIN_TRANSIENT_MS - 31_000,
            None,
        );
        install.journal.save(dir.path()).unwrap();
        drop(install);
        let mut install = open();
        assert!(!install.history().failed.contains(&key));
        assert!(!install.journal.failed.contains_key(&hash("old")));
        let s = session();
        install.fail_in(&s, &key, false).unwrap();
        let entry = &install.journal.failed[&key];
        assert_eq!(entry.retry_after.unwrap() - entry.timestamp, 60_000);
        install.fail_in(&s, &key, true).unwrap();
        install.fail_in(&s, &key, false).unwrap();
        let entry = &install.journal.failed[&key];
        assert!(matches!(entry.reason, FailureKind::Incompatible) && entry.retry_after.is_none());
    }

    #[test]
    fn stable_a_to_b_retains_previous_without_repeating_history_on_restarts() {
        let dir = tempfile::tempdir().unwrap();
        let mut install = Installation::at(dir.path().to_owned()).unwrap();
        let mut s = session();
        trial(&mut install, &mut s, "a");
        install.commit_in(&s, &hash("a")).unwrap();
        for i in 2..=3 {
            s.release(1, i - 1).unwrap();
            bind(&mut s, i, "b");
            trial(&mut install, &mut s, "b");
            install.commit_in(&s, &hash("b")).unwrap();
        }
        assert_eq!(install.history().last_good, Some(hash("b")));
        assert_eq!(install.history().previous_good, Some(hash("a")));
        s.revoked.insert(hash("b"));
        assert_eq!(
            install.journal.history(&s.revoked, now()).last_good,
            Some(hash("a"))
        );
        s.revoked.insert(hash("shared model"));
        assert_eq!(install.journal.history(&s.revoked, now()).last_good, None);
    }

    #[test]
    fn cancelled_trial_is_not_a_crash_and_temporary_failures_expire() {
        let dir = tempfile::tempdir().unwrap();
        let mut install = Installation::at(dir.path().to_owned()).unwrap();
        let mut s = session();
        trial(&mut install, &mut s, "a");
        install.abort_in(&s).unwrap();
        drop(install);
        let mut install = Installation::at(dir.path().to_owned()).unwrap();
        assert!(install.history().failed.is_empty());
        install.fail_in(&s, &hash("a"), false).unwrap();
        s.release(1, 1).unwrap();
        bind(&mut s, 2, "b");
        install.fail_in(&s, &hash("b"), true).unwrap();
        assert!(install.history().failed.contains(&hash("a")));
        let later = install.journal.history(&s.revoked, u64::MAX);
        assert_eq!(later.failed, BTreeSet::from([hash("b")]));
        drop(install);
        fs::write(dir.path().join(JOURNAL), b"{}").unwrap();
        assert_eq!(
            Installation::at(dir.path().to_owned()).err().unwrap(),
            INVALID
        );
    }

    #[cfg(unix)]
    #[test]
    fn do_not_follow_lock_or_history_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("keep");
        fs::write(&target, b"unchanged").unwrap();
        for leaf in ["installation.lock", COORDINATOR, JOURNAL] {
            let root = tempfile::tempdir().unwrap();
            std::os::unix::fs::symlink(&target, root.path().join(leaf)).unwrap();
            assert!(Installation::at(root.path().to_owned()).is_err());
        }
        assert_eq!(fs::read(&target).unwrap(), b"unchanged");
    }

    #[test]
    fn decision_diagnostic_is_private_bounded_and_never_used_as_a_journal() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("state");
        components::create_private(&dir).unwrap();
        let path = dir.join("selection.json");
        let installation = Installation::at(dir.clone()).unwrap();
        installation.save_decision(&vec![b'x'; 256 * 1024]).unwrap();
        installation.save_decision(b"{}").unwrap();
        assert!(installation.save_decision(&[]).is_err());
        assert!(installation
            .save_decision(&vec![0; 256 * 1024 + 1])
            .is_err());
        assert_eq!(fs::read(&path).unwrap(), b"{}");
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
        }
        drop(installation);
        fs::write(&path, b"invalid").unwrap();
        assert!(Installation::at(dir).unwrap().history().last_good.is_none());
    }
}
