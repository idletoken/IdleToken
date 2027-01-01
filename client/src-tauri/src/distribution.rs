//! Desktop distribution. This trust anchor is provisioned at build time only.
//! No updater key, user-selected URL, or mutable cache file authorizes code.
use crate::{local_package, runtime_components as components};
use ring::signature::{UnparsedPublicKey, ED25519};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tauri::AppHandle;

mod installation;
pub(crate) mod retention;
mod schedule;
pub(crate) use installation::{read_history, History, Installation};

const BAD: &str = "DISTRIBUTION_INVALID";
const STALE: &str = "SELECTION_CHANGED";
const IO: &str = "DISTRIBUTION_STORAGE";
const NETWORK: &str = "DISTRIBUTION_UNAVAILABLE";
const FIRST_SYNC: &str = "first-sync";
const INCOMING: &str = "incoming-head";
const RECEIPT_SIZE: usize = 32 + 8;
const HEAD_LIMIT: usize = 65536;
const LIMIT: usize = 8 * 1024 * 1024;
const ROLES: [&str; 3] = ["models", "runtime", "performance"];
type Result<T> = std::result::Result<T, String>;
fn require(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(BAD.into())
    }
}
fn hash(data: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(data))
}
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
fn unhex<const N: usize>(s: &str) -> Result<[u8; N]> {
    require(
        s.len() == N * 2
            && s.bytes()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
    )?;
    let mut result = [0; N];
    for (i, x) in result.iter_mut().enumerate() {
        *x = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|_| BAD)?;
    }
    Ok(result)
}
fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    serde_json::from_slice(bytes).map_err(|_| BAD.to_owned())
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Trust {
    schema: u32,
    scope: String,
    channel: String,
    version: u64,
    keys: BTreeMap<String, String>,
    #[serde(default)]
    origin: String,
}
impl Trust {
    fn check(&self) -> Result<()> {
        require(
            self.schema == 1
                && self.scope == "public"
                && self.keys.len() == 5
                && self.version > 0
                && self.version <= 9_007_199_254_740_991
                && local_package::identifier(&self.channel)
                && self.channel != "."
                && self.channel != "..",
        )?;
        let mut keys = BTreeSet::new();
        for name in ["root", "catalog", "models", "runtime", "performance"] {
            require(keys.insert(unhex::<32>(self.keys.get(name).ok_or(BAD)?)?))?;
        }
        Ok(())
    }
    fn verify(&self, role: &str, digest: &str, signature: &str) -> Result<()> {
        let key = unhex::<32>(self.keys.get(role).ok_or(BAD)?)?;
        let message = format!(
            "IdleToken-distribution-v1\n{role}\n{}\n{}\n{digest}",
            self.scope, self.channel
        );
        UnparsedPublicKey::new(&ED25519, key)
            .verify(message.as_bytes(), &unhex::<64>(signature)?)
            .map_err(|_| BAD.into())
    }
}
fn anchor() -> Result<Option<Trust>> {
    let Some(text) = option_env!("IDLETOKEN_DISTRIBUTION_TRUST") else {
        return Ok(None);
    };
    let trust: Trust = decode(text.as_bytes())?;
    trust.check()?;
    let uri = reqwest::Url::parse(&trust.origin).map_err(|_| BAD)?;
    require(
        uri.scheme() == "https"
            && uri.domain().is_some()
            && uri.username().is_empty()
            && uri.password().is_none()
            && uri.query().is_none()
            && uri.fragment().is_none()
            && uri.path() == "/"
            && trust.origin == uri.origin().ascii_serialization(),
    )?;
    Ok(Some(trust))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Rotation {
    body: String,
    old_signature: String,
    new_signature: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    body: String,
    signature: String,
    links: Vec<Rotation>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ref {
    sha256: String,
    bytes: usize,
    signature: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Head {
    schema: u32,
    scope: String,
    channel: String,
    root_version: u64,
    sequence: u64,
    issued: u64,
    expires: u64,
    refs: BTreeMap<String, Ref>,
    #[serde(deserialize_with = "withdrawals")]
    revoked: BTreeSet<String>,
    #[serde(skip)]
    id: String,
}
impl Head {
    fn valid_at(&self, time: u64) -> bool {
        self.issued <= time && time < self.expires
    }
}
fn withdrawals<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<BTreeSet<String>, D::Error> {
    let values = Vec::<String>::deserialize(deserializer)?;
    let count = values.len();
    let set: BTreeSet<_> = values.into_iter().collect();
    if count != set.len() {
        return Err(serde::de::Error::custom(BAD));
    }
    Ok(set)
}
fn verified_head(
    raw: &[u8],
    anchor: &Trust,
    prior: Option<&Head>,
    at: Option<u64>,
) -> Result<Head> {
    require(raw.len() <= HEAD_LIMIT)?;
    let envelope: Envelope = decode(raw)?;
    require(envelope.links.len() <= 32)?;
    let mut trust = anchor.clone();
    for link in envelope.links {
        let next: Trust = decode(link.body.as_bytes())?;
        next.check()?;
        require(
            next.version == trust.version + 1
                && next.scope == trust.scope
                && next.channel == trust.channel,
        )?;
        let digest = hash(link.body.as_bytes());
        trust.verify("root", &digest, &link.old_signature)?;
        next.verify("root", &digest, &link.new_signature)?;
        trust = next;
    }
    let id = hash(envelope.body.as_bytes());
    trust.verify("catalog", &id, &envelope.signature)?;
    let mut h: Head = decode(envelope.body.as_bytes())?;
    h.id = id;
    require(
        h.schema == 1
            && h.scope == trust.scope
            && h.channel == trust.channel
            && h.root_version == trust.version
            && h.sequence > 0
            && h.sequence <= 9_007_199_254_740_991
            && h.issued > 0
            && h.issued < h.expires
            && h.expires <= 9_007_199_254_740_991
            && !h.revoked.contains(&h.id)
            && h.refs.len() == ROLES.len()
            && h.revoked.iter().all(|s| unhex::<32>(s).is_ok()),
    )?;
    if let Some(t) = at {
        require(h.valid_at(t))?;
    }
    if let Some(old) = prior {
        require(
            (h.sequence > old.sequence || (h.sequence == old.sequence && h.id == old.id))
                && h.root_version >= old.root_version
                && old.revoked.is_subset(&h.revoked),
        )?;
    }
    for role in ROLES {
        let r = h.refs.get(role).ok_or(BAD)?;
        unhex::<32>(&r.sha256)?;
        require((1..=LIMIT).contains(&r.bytes) && !h.revoked.contains(&r.sha256))?;
        trust.verify(role, &r.sha256, &r.signature)?;
    }
    Ok(h)
}

pub(crate) struct Snapshot {
    head: Head,
    pub catalog: Arc<local_package::Catalog>,
    pub index: components::Index,
    pub manifests: std::collections::BTreeMap<String, String>,
    pub origin: String,
    root: PathBuf,
    view: Value,
}
impl Snapshot {
    pub fn id(&self) -> &str {
        &self.head.id
    }
    // History must remember which signed metadata authorized this use even
    // after a newer active generation has replaced it. Stable build identity
    // stays independent, so an ordinary catalog update does not force a trial.
    pub(crate) fn add_authority(&self, digests: &mut BTreeSet<String>) {
        digests.insert(self.head.id.clone());
        digests.extend(self.head.refs.values().map(|r| r.sha256.clone()));
    }
    pub fn vars(&self) -> Result<Vec<(String, String)>> {
        Ok(vec![
            (
                "IDLETOKEN_DISTRIBUTION".into(),
                self.root.to_str().ok_or(IO)?.into(),
            ),
            (
                "IDLETOKEN_MODEL_SNAPSHOT".into(),
                self.head.refs["models"].sha256.clone(),
            ),
            (
                "IDLETOKEN_RUNTIME_SNAPSHOT".into(),
                self.head.refs["runtime"].sha256.clone(),
            ),
        ])
    }
    pub fn can_fetch(&self) -> bool {
        self.head.valid_at(now())
    }
    fn withdrawn(&self, revoked: &BTreeSet<String>) -> bool {
        revoked.contains(&self.head.id)
            || self.head.refs.values().any(|r| revoked.contains(&r.sha256))
            || self.index.revoked(revoked)
            || self.manifests.values().any(|id| revoked.contains(id))
            || self
                .catalog
                .assets
                .values()
                .any(|a| revoked.contains(&a.sha256))
    }
}
fn read(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let meta = fs::symlink_metadata(path).map_err(|_| IO)?;
    require(
        meta.is_file()
            && !crate::weights::metadata_is_link(&meta)
            && crate::weights::owned_by_user(&meta)
            && meta.len() <= limit as u64,
    )?;
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(|_| IO)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| IO)?;
    require(bytes.len() <= limit)?;
    Ok(bytes)
}
fn commit(dir: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(dir).map_err(|_| IO)?;
    tmp.write_all(bytes).map_err(|_| IO)?;
    persist(dir, name, tmp)
}
fn persist(dir: &Path, name: &str, tmp: tempfile::NamedTempFile) -> Result<()> {
    tmp.as_file().sync_all().map_err(|_| IO)?;
    tmp.persist(dir.join(name)).map_err(|_| IO)?;
    #[cfg(unix)]
    fs::File::open(dir)
        .and_then(|f| f.sync_all())
        .map_err(|_| IO)?;
    Ok(())
}
fn object(dir: &Path, r: &Ref) -> Result<Vec<u8>> {
    let bytes = read(&dir.join(&r.sha256), r.bytes)?;
    require(bytes.len() == r.bytes && hash(&bytes) == r.sha256)?;
    Ok(bytes)
}

fn reviewed_features(record: &Value) -> bool {
    record.is_object()
        && record.get("requiredFeatures").map_or(true, |value| {
            value.as_array().is_some_and(|items| {
                let mut seen = BTreeSet::new();
                items.len() <= 64
                    && items.iter().all(|v| {
                        v.as_str().is_some_and(|name| {
                            local_package::identifier(name) && seen.insert(name)
                        })
                    })
            })
        })
}

fn materialize(dir: &Path, origin: String, head: Head, target: &str) -> Result<Snapshot> {
    let section = |role: &str| -> Result<Value> {
        let v: Value = decode(&object(dir, &head.refs[role])?)?;
        require(v["schema"] == 1)?;
        Ok(v)
    };
    let models = section("models")?;
    let runtime = section("runtime")?;
    let performance = section("performance")?;
    require(
        matches!(runtime["hostApi"].as_u64(), Some(1 | 2))
            && runtime.get("extensions").map_or(true, |targets| {
                targets.as_object().is_some_and(|targets| {
                    targets.values().all(|extensions| {
                        extensions.as_object().is_some_and(|extensions| {
                            extensions.values().all(|x| {
                                x["api"] == 1 || (runtime["hostApi"] == 2 && x["api"] == 2)
                            })
                        })
                    })
                })
            })
            && performance["evidence"]["records"]
                .as_array()
                .is_some_and(|rows| rows.iter().all(reviewed_features))
            && (performance["reference"].is_null()
                || performance["reference"]["plans"].is_object())
            && performance["evidence"]["researchPairs"].is_array(),
    )?;
    let lock = runtime["lockText"].as_str().ok_or(BAD)?;
    let pins: Value = decode(lock.as_bytes())?;
    require(pins[target].is_object())?;
    let version = runtime["version"].as_str().ok_or(BAD)?;
    require(local_package::identifier(version))?;
    let mut idx = None;
    for encoded in runtime["indexes"].as_array().ok_or(BAD)? {
        let raw = encoded.as_str().ok_or(BAD)?.as_bytes();
        let info: Value = decode(raw)?;
        if info["target"] == target {
            require(idx.is_none() && !head.revoked.contains(&hash(raw)))?;
            idx = Some(components::Index::distributed(
                raw,
                target,
                version,
                &hash(lock),
                &head.revoked,
            )?);
        }
    }
    let index = idx.ok_or(BAD)?;
    let mut catalog = models["catalog"].clone();
    let manifests: std::collections::BTreeMap<String, String> =
        serde_json::from_value(models["manifests"].clone()).map_err(|_| BAD)?;
    let profiles = catalog["profiles"].as_array().ok_or(BAD)?;
    require(
        manifests.len() == profiles.len()
            && profiles.iter().all(|p| {
                p["key"]
                    .as_str()
                    .and_then(|k| manifests.get(k))
                    .is_some_and(|id| unhex::<32>(id).is_ok() && !head.revoked.contains(id))
            }),
    )?;
    let ext = runtime["extensions"]
        .get(target)
        .cloned()
        .unwrap_or_else(|| json!({}));
    let checked = local_package::validated(&mut catalog, &head.revoked, &index, &ext, target)?;
    let view = json!({"id":head.id,"catalog":catalog,"pins":pins,"extensions":ext,
        "evidence":performance["evidence"],"reference":performance["reference"]});
    Ok(Snapshot {
        head,
        catalog: Arc::new(checked),
        index,
        manifests,
        origin,
        root: dir.into(),
        view,
    })
}

#[derive(Clone, serde::Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Pin {
    pub key: String,
    pub cc: u32,
    pub ctx: u32,
    pub files: Vec<String>,
    pub digests: BTreeSet<String>,
}

struct Job {
    id: u64,
    attempt: Option<u64>,
    seen: BTreeSet<u64>,
    cancel: Option<Arc<AtomicBool>>,
    // A running bundled deployment keeps the permission it acquired before
    // the first signed head. A later job cannot inherit it.
    bundled_fetch: bool,
    // Several engines may depend on the same runtime. Changing profile or
    // retrying an interrupted install must not reset that runtime's budget.
    transfers: BTreeMap<String, ComponentTransfer>,
}

#[derive(Default)]
struct ComponentTransfer {
    requests: u8,
    rejected: bool,
}
impl Job {
    fn cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }
}

impl Pin {
    fn matches(&self, key: &str, cc: u32, ctx: u32, revoked: &BTreeSet<String>) -> bool {
        self.key == key && self.cc == cc && self.ctx == ctx && self.digests.is_disjoint(revoked)
    }
}
#[derive(Default)]
struct Session {
    active: Option<Arc<Snapshot>>,
    pending: Option<Arc<Snapshot>>,
    initialized: bool,
    job: Option<Job>,
    pin: Option<Pin>,
    running: Option<Pin>,
    // Last native review, per profile in this generation. Never supplied by the UI.
    reviews: BTreeMap<String, (u32, u32, String)>,
    blocked: bool,
    revoked: BTreeSet<String>,
    floor: Option<(u64, u64, String)>,
}
static SESSION: OnceLock<Mutex<Session>> = OnceLock::new();
static SYNC: Mutex<()> = Mutex::new(());
// Only serialize promotion of the signed floor and its observation in this
// process. SYNC also spans network I/O, which a reader must never wait for.
static FLOOR_IO: Mutex<()> = Mutex::new(());
fn state() -> std::sync::MutexGuard<'static, Session> {
    SESSION
        .get_or_init(Default::default)
        .lock()
        .expect("catalog lock")
}
pub(crate) fn active() -> Option<Arc<Snapshot>> {
    state().active.clone()
}
fn generation(s: &Session) -> &str {
    s.active.as_ref().map_or("bundled", |r| r.head.id.as_str())
}
pub(crate) fn check(id: Option<&str>) -> Result<()> {
    let s = state();
    require(!s.blocked)?;
    if id.unwrap_or("bundled") != generation(&s) {
        return Err(STALE.into());
    }
    Ok(())
}
pub(crate) fn ensure_fetch() -> Result<()> {
    if !state().may_fetch() {
        return Err("DISTRIBUTION_EXPIRED".into());
    }
    Ok(())
}
pub(crate) fn check_components(ids: &BTreeSet<String>) -> Result<()> {
    let s = state();
    require(!s.blocked && ids.is_disjoint(&s.revoked))
}
// Preflight can precede the attempt pin. The guard orders the actual spawn
// against a withdrawal, and is dropped before reading or waiting on a child.
pub(crate) fn authorize_planner(
    id: Option<&str>,
    digests: &BTreeSet<String>,
    online: bool,
) -> Result<impl Drop> {
    let s = state();
    s.authorize_planner(id, digests, online)?;
    Ok(s)
}
// Isolate live child-process tests from the desktop's global SESSION.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct PlannerTestState(Mutex<Session>);
#[cfg(test)]
impl PlannerTestState {
    pub(crate) fn authorize(&self, digests: &BTreeSet<String>) -> Result<impl Drop + '_> {
        let s = self
            .0
            .try_lock()
            .expect("planner held a grant while waiting");
        s.authorize_planner(None, digests, false)?;
        Ok(s)
    }

    pub(crate) fn withdraw(&self, digest: &str) {
        let mut s = self
            .0
            .try_lock()
            .expect("planner held a grant while waiting");
        s.withdraw(&BTreeSet::from([digest.to_owned()]));
    }
}
pub(crate) fn review(
    id: &str,
    key: &str,
    cc: u32,
    ctx: u32,
    config: &str,
    installed: bool,
) -> Result<()> {
    state().review(id, key, cc, ctx, config, installed)
}
impl Session {
    fn authorize_planner(
        &self,
        id: Option<&str>,
        digests: &BTreeSet<String>,
        online: bool,
    ) -> Result<()> {
        require(!self.blocked && !digests.is_empty())?;
        if id.unwrap_or("bundled") != generation(self) {
            return Err(STALE.into());
        }
        if !digests.is_disjoint(&self.revoked) {
            return Err("DISTRIBUTION_REVOKED".into());
        }
        if online && !self.may_fetch() {
            return Err("DISTRIBUTION_EXPIRED".into());
        }
        Ok(())
    }

    fn may_fetch(&self) -> bool {
        if self.blocked {
            return false;
        }
        if let Some(snapshot) = &self.active {
            return snapshot.can_fetch();
        }
        // Derive this from the authenticated floor, whether received here,
        // observed from a peer, or recovered from an interrupted first sync.
        // With no signed history the embedded baseline remains independent.
        self.floor.is_none()
            || self
                .job
                .as_ref()
                .is_some_and(|job| job.bundled_fetch && !job.cancelled())
    }

    fn review(
        &mut self,
        id: &str,
        key: &str,
        cc: u32,
        ctx: u32,
        config: &str,
        installed: bool,
    ) -> Result<()> {
        if self.blocked || id != generation(self) {
            return Err(STALE.into());
        }
        if installed {
            valid_pin(self, key, cc, ctx)?;
            let reviewed = self
                .reviews
                .get(key)
                .filter(|(device, window, _)| *device == cc && *window == ctx)
                .ok_or("COMPONENT_REVIEW")?;
            if reviewed.2 != config {
                // The caller may request one new *pair* of receipts. Never
                // accept this mismatch as the next preflight receipt.
                return Err("REVIEW_CHANGED".into());
            }
        } else {
            self.reviews
                .insert(key.to_owned(), (cc, ctx, config.to_owned()));
        }
        Ok(())
    }

    fn begin_job(&mut self, id: &str, job_id: u64) -> Result<()> {
        if self.blocked || self.job.is_some() || self.pin.is_some() || generation(self) != id {
            return Err(STALE.into());
        }
        self.job = Some(Job {
            id: job_id,
            attempt: None,
            seen: BTreeSet::new(),
            cancel: None,
            bundled_fetch: self.active.is_none() && self.floor.is_none(),
            transfers: BTreeMap::new(),
        });
        self.reviews.clear();
        Ok(())
    }

    fn bind(&mut self, job_id: u64, attempt_id: u64, pin: Pin) -> Result<()> {
        let job = self.job.as_mut().filter(|j| j.id == job_id).ok_or(STALE)?;
        if self.blocked
            || job.cancelled()
            || self.pin.is_some()
            || job.attempt.is_some()
            || !pin.digests.is_disjoint(&self.revoked)
            || pin.digests.is_empty()
            || pin.files.is_empty()
            || !job.seen.insert(attempt_id)
        {
            return Err(STALE.into());
        }
        job.attempt = Some(attempt_id);
        self.pin = Some(pin);
        Ok(())
    }

    fn release(&mut self, job_id: u64, attempt_id: u64) -> Result<()> {
        let job = self
            .job
            .as_mut()
            .filter(|j| j.id == job_id && j.attempt == Some(attempt_id))
            .ok_or(STALE)?;
        job.attempt = None;
        // The supervisor releases an attempt only after any child has
        // returned its OS wait receipt. No subsequent trial may inherit it.
        if self.running == self.pin {
            self.running = None;
        }
        self.pin = None;
        Ok(())
    }

    fn end(&mut self, job_id: u64) -> Result<()> {
        if !self.job.as_ref().is_some_and(|job| job.id == job_id) {
            return Err(STALE.into());
        }
        self.pin = None;
        self.job = None;
        Ok(())
    }

    fn allowed(&self) -> bool {
        !self.blocked
            && self
                .job
                .as_ref()
                .is_some_and(|j| j.attempt.is_some() && !j.cancelled())
    }

    fn component(&mut self, digest: &str) -> Result<&mut ComponentTransfer> {
        let pin = self.pin.as_ref().ok_or(STALE)?;
        valid_pin(self, &pin.key, pin.cc, pin.ctx)?;
        if !pin.digests.contains(digest) {
            return Err(STALE.into());
        }
        let transfer = self
            .job
            .as_mut()
            .ok_or(STALE)?
            .transfers
            .entry(digest.into())
            .or_default();
        if transfer.rejected {
            return Err("COMPONENT_UNAVAILABLE".into());
        }
        Ok(transfer)
    }

    fn claim_component(&mut self, digest: &str) -> Result<()> {
        let transfer = self.component(digest)?;
        if transfer.requests >= 3 {
            return Err("COMPONENT_UNAVAILABLE".into());
        }
        transfer.requests += 1;
        Ok(())
    }
}

/// Hold the immutable signed generation across attempts. These are host-only
/// calls. The webview cannot turn a preview into a download or execution grant.
pub(crate) fn begin_job(id: &str, job_id: u64) -> Result<()> {
    let mut s = state();
    if !s.initialized && anchor()?.is_some() {
        return Err(STALE.into());
    }
    s.begin_job(id, job_id)
}
pub(crate) fn attach_cancel(job_id: u64, cancel: Arc<AtomicBool>) -> Result<()> {
    let mut s = state();
    let job = s
        .job
        .as_mut()
        .filter(|job| job.id == job_id && job.cancel.is_none())
        .ok_or(STALE)?;
    job.cancel = Some(cancel);
    Ok(())
}
/// Serialize user cancellation (including shutdown) with the OS spawn.
/// Withdrawals already hold the session lock while setting this same bit.
/// Lock ordering is deployment controller, session, then process slots.
pub(crate) fn cancel_job(cancel: &AtomicBool) -> bool {
    let _guard = state();
    cancel.swap(true, Ordering::AcqRel)
}

impl Session {
    fn with_spawn<T>(
        &self,
        expected: Option<(u64, u64)>,
        install: impl FnOnce(&Pin, &AtomicBool) -> Result<T>,
    ) -> Result<T> {
        let job = self.job.as_ref().ok_or(STALE)?;
        let attempt = job.attempt.ok_or(STALE)?;
        let cancel = job.cancel.as_deref().ok_or(STALE)?;
        let pin = self.running.as_ref().ok_or(STALE)?;
        if expected.is_some_and(|ids| ids != (job.id, attempt)) || self.pin.as_ref() != Some(pin) {
            return Err(STALE.into());
        }
        valid_pin(self, &pin.key, pin.cc, pin.ctx)?;
        install(pin, cancel)
    }
}

/// The engine queues a supervisor before it actually spawns. Reacquire the
/// original grant here and keep cancellation, withdrawal and rebinding out
/// until the new child is attached. Never acquire the controller in `install`.
pub(crate) fn with_spawn<T>(
    expected: Option<(u64, u64)>,
    install: impl FnOnce(&Pin, &AtomicBool) -> Result<T>,
) -> Result<T> {
    state().with_spawn(expected, install)
}

pub(crate) fn bind_attempt(job_id: u64, attempt_id: u64, pin: Pin) -> Result<()> {
    state().bind(job_id, attempt_id, pin)
}
pub(crate) fn release_attempt(job_id: u64, attempt_id: u64) -> Result<()> {
    state().release(job_id, attempt_id)
}
pub(crate) fn end_job(job_id: u64) -> Result<()> {
    state().end(job_id)
}
fn valid_pin(s: &Session, key: &str, cc: u32, ctx: u32) -> Result<()> {
    if !s.allowed()
        || !s
            .pin
            .as_ref()
            .is_some_and(|pin| pin.matches(key, cc, ctx, &s.revoked))
    {
        return Err(STALE.into());
    }
    Ok(())
}
pub(crate) fn check_pin(key: &str, cc: u32, ctx: u32) -> Result<()> {
    valid_pin(&state(), key, cc, ctx)
}
pub(crate) fn check_file(file: &str) -> Result<()> {
    let s = state();
    if !s.allowed()
        || !s.pin.as_ref().is_some_and(|pin| {
            pin.digests.is_disjoint(&s.revoked) && pin.files.iter().any(|name| name == file)
        })
    {
        return Err(STALE.into());
    }
    Ok(())
}

pub(crate) fn check_profile(key: &str, files: &[String]) -> Result<()> {
    let s = state();
    let pin = s.pin.as_ref().ok_or(STALE)?;
    if pin.files != files {
        return Err(STALE.into());
    }
    valid_pin(&s, key, pin.cc, pin.ctx)
}

pub(crate) fn check_packs<'a>(
    id: Option<&str>,
    digests: impl Iterator<Item = &'a str>,
) -> Result<()> {
    let s = state();
    let pin = s.pin.as_ref().ok_or(STALE)?;
    if generation(&s) != id.unwrap_or("bundled")
        || !digests.into_iter().all(|sha| pin.digests.contains(sha))
    {
        return Err(STALE.into());
    }
    valid_pin(&s, &pin.key, pin.cc, pin.ctx)
}
pub(crate) fn claim_component(digest: &str) -> Result<()> {
    state().claim_component(digest)
}
pub(crate) fn component_allowed(digest: &str) -> Result<()> {
    state().component(digest).map(|_| ())
}
pub(crate) fn reject_component(digest: &str) {
    if let Ok(transfer) = state().component(digest) {
        transfer.rejected = true;
    }
}
pub(crate) fn launch(
    key: &str,
    cc: u32,
    ctx: u32,
    start: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let mut s = state();
    valid_pin(&s, key, cc, ctx)?;
    start()?;
    s.running = s.pin.clone();
    Ok(())
}

fn download(
    client: &reqwest::blocking::Client,
    url: &str,
    limit: usize,
    etag: Option<&str>,
) -> Result<Option<Vec<u8>>> {
    // A connectivity change can arrive while a previous object is in flight.
    if !schedule::online() {
        return Err(NETWORK.into());
    }
    let mut request = client.get(url);
    if let Some(tag) = etag {
        request = request.header("If-None-Match", format!("\"{tag}\""));
    }
    let response = request.send().map_err(|_| NETWORK)?;
    if response.status() == 304 && etag.is_some() {
        return Ok(None);
    }
    if response.status() != 200 || response.content_length().is_some_and(|v| v > limit as u64) {
        return Err(NETWORK.into());
    }
    let mut buf = Vec::new();
    response
        .take(limit as u64 + 1)
        .read_to_end(&mut buf)
        .map_err(|_| NETWORK)?;
    require(buf.len() <= limit)?;
    Ok(Some(buf))
}
fn directory(app: &AppHandle, trust: &Trust) -> Result<PathBuf> {
    // Trust history must outlive removal of downloaded engine packs and weights.
    let cache = components::storage(app)?;
    let history = cache.parent().ok_or(IO)?.join("distribution-v1");
    components::create_private(&history)?;
    let path = history.join(format!("public-{}", trust.channel));
    components::create_private(&path)?;
    Ok(path)
}
type Saved = (Head, Vec<u8>);
fn saved(dir: &Path, trust: &Trust, name: &str) -> Result<Option<Saved>> {
    let path = dir.join(name);
    match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(IO.into()),
        Ok(_) => (),
    }
    let raw = read(&path, HEAD_LIMIT)?;
    Ok(Some((verified_head(&raw, trust, None, None)?, raw)))
}

fn absent(path: &Path) -> bool {
    matches!(fs::symlink_metadata(path), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
}

// Only an empty channel can enter this transaction. Its write-ahead record
// is the exact authenticated envelope, never a flag permitting fallback.
// Successive attempts must advance the signed floor, including withdrawals.
fn first_sync(dir: &Path, raw: &[u8]) -> bool {
    absent(&dir.join("current")) && read(&dir.join(FIRST_SYNC), HEAD_LIMIT).is_ok_and(|f| f == raw)
}

fn publish_floor(dir: &Path, prior: Option<&Saved>, raw: &[u8]) -> Result<()> {
    if prior.is_none() || !absent(&dir.join(FIRST_SYNC)) {
        commit(dir, FIRST_SYNC, raw)?;
    }
    commit(dir, "highest", raw)
}

fn publish_current(dir: &Path, raw: &[u8]) -> Result<()> {
    // Consume the receipt first. A crash here can still repair current from
    // the complete set of verified objects, never from a missing pointer.
    if read(&dir.join(FIRST_SYNC), HEAD_LIMIT).is_ok_and(|f| f == raw) {
        fs::remove_file(dir.join(FIRST_SYNC)).map_err(|_| IO)?;
    }
    commit(dir, "current", raw)
}

// An empty channel or a writer lock left by an unsuccessful first check is
// normal. We only write digest-named objects after persisting a signed floor.
// Their presence without that floor is a damaged installation, not permission
// to boot the bundled catalog or accept an old generation as the first one.
fn committed_floor(dir: &Path, trust: &Trust) -> Result<Option<Saved>> {
    let highest = saved(dir, trust, "highest")?;
    if highest.is_none() {
        for item in fs::read_dir(dir).map_err(|_| IO)? {
            let name = item.map_err(|_| IO)?.file_name();
            let name = name.to_string_lossy();
            if name == "current" || unhex::<32>(&name).is_ok() {
                // Another instance may have atomically published its first
                // highest pointer after the initial read. Require that exact
                // signed floor. Never reconstruct it from current or an object.
                let reread = saved(dir, trust, "highest")?;
                require(reread.is_some())?;
                return Ok(reread);
            }
        }
    }
    if let Some(staged) = saved(dir, trust, FIRST_SYNC)? {
        // Restoring an older current cannot erase an already persisted
        // withdrawal. Eligibility for local-only first use is separate.
        if let Some((old, _)) = &highest {
            verified_head(&staged.1, trust, Some(old), None)?;
        }
        return Ok(Some(staged));
    }
    Ok(highest)
}

// Reserve the bounded reply before contacting the channel. Do not accept a
// signature until the complete, still untrusted packet has a durable name.
// This is independent of first-sync. An established channel needs exactly
// the same protection against ENOSPC between authentication and publication.
fn reserve_incoming(dir: &Path) -> Result<tempfile::NamedTempFile> {
    require(absent(&dir.join(INCOMING)))?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir).map_err(|_| IO)?;
    tmp.write_all(&vec![0; HEAD_LIMIT + RECEIPT_SIZE])
        .map_err(|_| IO)?;
    tmp.as_file().sync_all().map_err(|_| IO)?;
    Ok(tmp)
}
fn receive(dir: &Path, mut tmp: tempfile::NamedTempFile, raw: &[u8], received: u64) -> Result<()> {
    require(raw.len() <= HEAD_LIMIT && absent(&dir.join(INCOMING)))?;
    let timestamp = received.to_be_bytes();
    let digest = Sha256::new()
        .chain_update(timestamp)
        .chain_update(raw)
        .finalize();
    tmp.rewind().map_err(|_| IO)?;
    tmp.write_all(&digest)
        .and_then(|_| tmp.write_all(&timestamp))
        .and_then(|_| tmp.write_all(raw))
        .map_err(|_| IO)?;
    tmp.as_file()
        .set_len((RECEIPT_SIZE + raw.len()) as u64)
        .map_err(|_| IO)?;
    persist(dir, INCOMING, tmp)
}
fn incoming_packet(dir: &Path) -> Result<Option<Vec<u8>>> {
    let file = dir.join(INCOMING);
    match read(&file, HEAD_LIMIT + RECEIPT_SIZE) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(reason) if reason == IO && absent(&file) => Ok(None),
        Err(reason) => Err(reason),
    }
}
fn received_head(bytes: &[u8], trust: &Trust, prior: Option<&Head>) -> Result<Option<Saved>> {
    require(bytes.len() >= RECEIPT_SIZE)?;
    let (digest, packet) = bytes.split_at(32);
    require(Sha256::digest(packet)[..] == *digest)?;
    let received = u64::from_be_bytes(packet[..8].try_into().map_err(|_| BAD)?);
    let raw = &packet[8..];
    // The checksum detects torn storage, never authenticity. A malformed,
    // replayed or unsigned network response has no effect on a valid floor.
    // Expiry at the original receipt governs withdrawals only. Downloads
    // and new authorizations still check the current clock.
    Ok(verified_head(raw, trust, prior, Some(received))
        .ok()
        .map(|h| (h, raw.to_vec())))
}
fn saved_floor(dir: &Path, trust: &Trust) -> Result<Option<Saved>> {
    // Read the temporary record FIRST. If the writer has already removed
    // it, its durable decision is visible in the subsequent pointer read.
    let packet = incoming_packet(dir)?;
    floor_after_packet(dir, trust, packet.as_deref())
}
fn floor_after_packet(dir: &Path, trust: &Trust, packet: Option<&[u8]>) -> Result<Option<Saved>> {
    let base = committed_floor(dir, trust)?;
    match packet {
        None => Ok(base),
        Some(bytes) => Ok(received_head(bytes, trust, base.as_ref().map(|(h, _)| h))?.or(base)),
    }
}
fn finish_incoming(
    dir: &Path,
    trust: &Trust,
    advance: impl FnOnce(&Head) -> Result<()>,
) -> Result<()> {
    let Some(packet) = incoming_packet(dir)? else {
        return Ok(());
    };
    let base = committed_floor(dir, trust)?;
    if let Some((head, raw)) = received_head(&packet, trust, base.as_ref().map(|(h, _)| h))? {
        advance(&head)?;
        publish_floor(dir, base.as_ref(), &raw)?;
    }
    fs::remove_file(dir.join(INCOMING)).map_err(|_| IO.to_owned())
}

fn saved_heads(dir: &Path, trust: &Trust) -> Result<(Option<Saved>, Option<Saved>)> {
    let highest = saved_floor(dir, trust)?;
    let current = match saved(dir, trust, "current") {
        Err(_) if highest.is_some() => None,
        result => result?,
    };
    // A durable "highest" is always written first. A missing or replayed
    // floor cannot be reconstructed from the lower, possibly stale pointer.
    if let Some((old, _)) = &current {
        let (_, raw) = highest.as_ref().ok_or(BAD)?;
        verified_head(raw, trust, Some(old), None)?;
    }
    Ok((highest, current))
}

fn check_floor(s: &Session, head: Option<&Head>) -> Result<()> {
    if let Some((sequence, root, id)) = &s.floor {
        let h = head.ok_or(BAD)?;
        require(
            h.root_version >= *root
                && (h.sequence > *sequence || (h.sequence == *sequence && &h.id == id))
                && s.revoked.is_subset(&h.revoked),
        )?;
    }
    Ok(())
}

fn remember(app: &AppHandle, floor: &Head) -> Result<()> {
    let (cancel, running) = state().advance(floor)?;
    // The generation floor and all affected grants change under one lock.
    // Dispatch file and process cancellation only after releasing that lock.
    if let Some(pin) = cancel {
        for file in pin.files {
            crate::weights::weights_cancel(file);
        }
    }
    if let Some(run) = running {
        if crate::engine::local_key(app).as_deref() == Some(run.key.as_str()) {
            let _ = crate::engine::stop_engine(app);
        }
    }
    Ok(())
}

fn refresh(app: &AppHandle, trust: &Trust) -> Result<bool> {
    let _guard = SYNC.lock().map_err(|_| IO)?;
    let dir = directory(app, trust)?;
    let _writer = installation::exclusive(&dir)?;
    {
        let _publishing = FLOOR_IO.lock().map_err(|_| IO)?;
        finish_incoming(&dir, trust, |head| remember(app, head))?;
    }
    let (latest, valid) = saved_heads(&dir, trust)?;
    let prior = latest.as_ref().map(|v| &v.0);
    // A failed disk write can leave this process ahead of the durable
    // pointer. In that case a 304 would leave us stuck. Fetch a full head
    // and require it to satisfy *both* the disk and in-process floors.
    let current_floor = check_floor(&state(), prior).is_ok();
    if let Some(floor) = prior.filter(|_| current_floor) {
        remember(app, floor)?;
    }
    let tag = valid
        .as_ref()
        .filter(|(h, _)| {
            current_floor
                && h.expires > now()
                && prior.is_some_and(|p| p.id == h.id)
                && !state().blocked
                && h.refs.values().all(|r| object(&dir, r).is_ok())
        })
        .map(|item| hash(&item.1));
    let http = reqwest::blocking::Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(8))
        .timeout(Duration::from_secs(25))
        .build()
        .map_err(|_| NETWORK)?;
    let base = format!("{}/distribution/v1", trust.origin);
    let slot = reserve_incoming(&dir)?;
    let Some(raw) = download(
        &http,
        &format!("{base}/channels/{}/head", trust.channel),
        HEAD_LIMIT,
        tag.as_deref(),
    )?
    else {
        return Ok(false);
    };
    let head = {
        let _publishing = FLOOR_IO.lock().map_err(|_| IO)?;
        let received = now();
        receive(&dir, slot, &raw, received)?;
        let head = match verified_head(&raw, trust, prior, Some(received)) {
            Ok(head) => head,
            Err(reason) => {
                fs::remove_file(dir.join(INCOMING)).map_err(|_| IO)?;
                return Err(reason);
            }
        };
        remember(app, &head)?;
        publish_floor(&dir, latest.as_ref(), &raw)?;
        fs::remove_file(dir.join(INCOMING)).map_err(|_| IO)?;
        head
    };
    for r in head.refs.values() {
        if object(&dir, r).is_ok() {
            continue;
        }
        // Fetching the previous role may have consumed the remaining TTL.
        require(head.valid_at(now()))?;
        let bytes = download(
            &http,
            &format!("{base}/objects/{}", r.sha256),
            r.bytes,
            None,
        )?
        .ok_or(NETWORK)?;
        require(bytes.len() == r.bytes && hash(&bytes) == r.sha256)?;
        commit(&dir, &r.sha256, &bytes)?;
    }
    let snapshot = materialize(
        &dir,
        trust.origin.clone(),
        head,
        &local_package::runtime_target(),
    )?;
    require(
        snapshot.can_fetch()
            && local_package::compatible_files(&snapshot.catalog, &local_package::catalog()),
    )?;
    state().queue_after(Arc::new(snapshot), || publish_current(&dir, &raw))?;
    Ok(true)
}
impl Session {
    fn advance(&mut self, floor: &Head) -> Result<(Option<Pin>, Option<Pin>)> {
        check_floor(self, Some(floor))?;
        require(self.revoked.is_subset(&floor.revoked))?;
        self.floor = Some((floor.sequence, floor.root_version, floor.id.clone()));
        Ok(self.withdraw(&floor.revoked))
    }

    fn queue(&mut self, next: Arc<Snapshot>) -> Result<()> {
        self.queue_after(next, || Ok(()))
    }

    // Validate against the latest in-memory generation before moving the
    // durable pointer. Disk failure must not evict the last complete update.
    fn queue_after(
        &mut self,
        next: Arc<Snapshot>,
        publish: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        check_floor(self, Some(&next.head))?;
        for previous in self.active.iter().chain(self.pending.iter()) {
            require(
                next.head.root_version >= previous.head.root_version
                    && (next.head.sequence > previous.head.sequence
                        || (next.head.sequence == previous.head.sequence
                            && next.id() == previous.id()))
                    && previous.head.revoked.is_subset(&next.head.revoked)
                    && local_package::compatible_files(&next.catalog, &previous.catalog),
            )?;
        }
        require(self.revoked.is_subset(&next.head.revoked) && !next.withdrawn(&self.revoked))?;
        publish()?;
        self.pending = Some(next);
        Ok(())
    }

    fn withdraw(&mut self, revoked: &BTreeSet<String>) -> (Option<Pin>, Option<Pin>) {
        self.revoked.extend(revoked.iter().cloned());
        // A staged generation might have been superseded during a long job.
        // Never install it after a later withdrawal arrived.
        if self
            .pending
            .as_ref()
            .is_some_and(|p| p.withdrawn(&self.revoked))
        {
            self.pending = None;
        }
        let metadata = self.active.as_ref().is_some_and(|r| {
            revoked.contains(&r.head.id)
                || r.head
                    .refs
                    .values()
                    .any(|item| revoked.contains(&item.sha256))
        });
        if metadata {
            self.blocked = true;
        }
        let affected = |pin: &&Pin| metadata || !pin.digests.is_disjoint(revoked);
        if metadata || self.pin.as_ref().filter(affected).is_some() {
            if let Some(flag) = self.job.as_ref().and_then(|j| j.cancel.as_ref()) {
                flag.store(true, Ordering::Release);
            }
        }
        (
            self.pin.as_ref().filter(affected).cloned(),
            self.running.as_ref().filter(affected).cloned(),
        )
    }
    fn activate(&mut self, running: bool) {
        if !running {
            self.running = None;
        }
        if self.job.is_none() && !running {
            if let Some(next) = self.pending.take().filter(|p| !p.withdrawn(&self.revoked)) {
                self.active = Some(next);
                self.reviews.clear();
                self.blocked = false;
            }
        }
    }
}

#[tauri::command]
pub async fn local_refresh_catalog(app: AppHandle, reason: String, online: bool) -> Result<bool> {
    let Some(trust) = anchor()? else {
        return Ok(false);
    };
    watch_channel(&app, &trust);
    schedule::signal(app, trust, &reason, online).await
}
fn recover(
    dir: &Path,
    trust: &Trust,
    target: &str,
    highest: &Saved,
    current: Option<Saved>,
) -> Result<Snapshot> {
    // Only a fully verified set may repair a torn current pointer. A partial
    // update keeps the last complete version, subject to the newer revocations.
    let previous = current.map(|(h, _)| materialize(dir, trust.origin.clone(), h, target));
    if let Some(Ok(ref snapshot)) = previous {
        if snapshot.head.id == highest.0.id {
            return previous.unwrap();
        }
    }
    let next = verified_head(&highest.1, trust, None, None)?;
    match materialize(dir, trust.origin.clone(), next, target) {
        Ok(next) if !matches!(&previous, Some(Ok(old)) if !local_package::compatible_files(&next.catalog, &old.catalog)) => {
            match publish_current(dir, &highest.1) {
                Ok(()) => Ok(next),
                Err(reason) => previous.unwrap_or(Err(reason)),
            }
        }
        _ => previous.unwrap_or_else(|| Err(BAD.into())),
    }
}

// Under the channel writer lock, complete any interrupted floor publication.
// Only an actual absence, not a wrong size, hash or malformed object, permits
// local reuse. Existing signed channels never receive a first-sync receipt.
fn incomplete_first_sync(dir: &Path, trust: &Trust, highest: &Saved) -> Result<bool> {
    if !first_sync(dir, &highest.1) {
        return Ok(false);
    }
    let disk = saved(dir, trust, "highest")?;
    if !disk.as_ref().is_some_and(|(_, raw)| raw == &highest.1) {
        verified_head(&highest.1, trust, disk.as_ref().map(|(h, _)| h), None)?;
        if commit(dir, "highest", &highest.1).is_err() {
            // The signed first-sync receipt is still durable. A failure
            // to repair highest permits verified local files only.
            check_first_objects(dir, highest)?;
            return Ok(true);
        }
    }
    check_first_objects(dir, highest)
}
fn check_first_objects(dir: &Path, highest: &Saved) -> Result<bool> {
    let mut missing = false;
    for r in highest.0.refs.values() {
        if absent(&dir.join(&r.sha256)) {
            missing = true;
        } else {
            let section: Value = decode(&object(dir, r)?)?;
            require(section["schema"] == 1)?;
        }
    }
    Ok(missing)
}

fn load(app: &AppHandle, trust: &Trust) -> Result<()> {
    let dir = directory(app, trust)?;
    let _writer = match installation::exclusive(&dir) {
        Ok(writer) => writer,
        Err(reason) if reason == "DEPLOYMENT_BUSY" => {
            // A peer may be holding the channel lock throughout an HTTP
            // timeout. Startup can consume its last complete generation
            // read-only, but may never repair or downgrade the pointers.
            let snapshot =
                committed_during_refresh(&dir, trust, &local_package::runtime_target(), |head| {
                    remember(app, head)
                })?;
            return state().queue(Arc::new(snapshot));
        }
        Err(reason) => return Err(reason),
    };
    let unfinished = {
        let _publishing = FLOOR_IO.lock().map_err(|_| IO)?;
        match finish_incoming(&dir, trust, |head| remember(app, head)) {
            Ok(()) => false,
            Err(reason) if reason == IO => true,
            Err(reason) => return Err(reason),
        }
    };
    let (latest, current) = saved_heads(&dir, trust)?;
    check_floor(&state(), latest.as_ref().map(|(h, _)| h))?;
    if let Some(highest) = latest {
        remember(app, &highest.0)?;
        // Read-only storage may still contain an authenticated incoming
        // withdrawal. Never publish current ahead of the durable highest.
        if unfinished {
            if let Some((head, _)) = current {
                let old = materialize(
                    &dir,
                    trust.origin.clone(),
                    head,
                    &local_package::runtime_target(),
                )?;
                state().active = Some(Arc::new(old));
                remember(app, &highest.0)?;
                return Ok(());
            }
            let base = committed_floor(&dir, trust)?;
            require(
                absent(&dir.join("current"))
                    && base.as_ref().map_or(true, |(_, raw)| first_sync(&dir, raw)),
            )?;
            check_first_objects(&dir, &highest)?;
            return Ok(());
        }
        if incomplete_first_sync(&dir, trust, &highest)? {
            return Ok(());
        }
        let recovered = recover(
            &dir,
            trust,
            &local_package::runtime_target(),
            &highest,
            current,
        );
        state().active = Some(Arc::new(recovered.map_err(|_| BAD)?));
        // A complete older catalog may itself be covered by the new floor.
        remember(app, &highest.0)?;
    }
    Ok(())
}

fn committed_during_refresh(
    dir: &Path,
    trust: &Trust,
    target: &str,
    mut advance: impl FnMut(&Head) -> Result<()>,
) -> Result<Snapshot> {
    const BUSY: &str = "DEPLOYMENT_BUSY";
    let snapshot = observe_channel(dir, trust, target, |floor| {
        advance(floor.ok_or(BUSY)?)?;
        Ok(true)
    })?
    .ok_or(BUSY)?;
    // Highest can move while the current generation's objects are being
    // verified. Apply any newly signed withdrawals before returning busy.
    let _lock = FLOOR_IO.lock().map_err(|_| IO)?;
    let (highest, signed) = saved_floor(dir, trust)?.ok_or(BUSY)?;
    if highest.id != snapshot.id() {
        advance(&highest)?;
        return Err(BUSY.into());
    }
    if !read(&dir.join("current"), HEAD_LIMIT).is_ok_and(|raw| raw == signed) {
        return Err(BUSY.into());
    }
    Ok(snapshot)
}

// Other processes use the same channel directory but do not share SESSION.
// Only read atomic pointers here. In particular do not wait on the writer
// lock: its owner may still be fetching objects after publishing a withdrawal.
fn observe_channel(
    dir: &Path,
    trust: &Trust,
    target: &str,
    advance: impl FnOnce(Option<&Head>) -> Result<bool>,
) -> Result<Option<Snapshot>> {
    // A reader must not treat the gap between in-memory revocation and
    // fsync/rename of highest as rollback. If that write actually fails,
    // check_floor still rejects the lower on-disk generation.
    let reading = FLOOR_IO.lock().map_err(|_| IO)?;
    let mut floor = match saved_floor(dir, trust) {
        Ok(value) => value,
        Err(reason) => {
            // Independently authentic withdrawals must stop affected jobs
            // even if another pointer is corrupt. Never activate from here.
            let mut latest = saved(dir, trust, "highest").ok().flatten();
            if let Ok(Some(staged)) = saved(dir, trust, FIRST_SYNC) {
                if verified_head(&staged.1, trust, latest.as_ref().map(|(h, _)| h), None).is_ok() {
                    latest = Some(staged);
                }
            }
            if let Ok(Some(bytes)) = incoming_packet(dir) {
                if let Ok(Some(incoming)) =
                    received_head(&bytes, trust, latest.as_ref().map(|(h, _)| h))
                {
                    latest = Some(incoming);
                }
            }
            if let Some((floor, _)) = latest {
                advance(Some(&floor))?;
            }
            return Err(reason);
        }
    };
    if floor.is_none() {
        match fs::symlink_metadata(dir.join("current")) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(_) => return Err(IO.into()),
            Ok(_) => {
                floor = saved(dir, trust, "highest")?;
                require(floor.is_some())?;
            }
        }
    }
    let Some((head, signed)) = floor else {
        advance(None)?;
        return Ok(None);
    };
    // Withdrawals are independent of the availability of current, the
    // platform-specific runtime or any other object. Never activate a
    // lower current pointer, even if its objects are all present.
    if !advance(Some(&head))? {
        return Ok(None);
    }
    drop(reading);
    if !read(&dir.join("current"), HEAD_LIMIT).is_ok_and(|bytes| bytes == signed) {
        return Ok(None);
    }
    // A newer but incomplete or incompatible update cannot evict the last
    // verified snapshot. Recheck next time in case the writer repairs it.
    Ok(materialize(dir, trust.origin.clone(), head, target).ok())
}

fn observe(app: &AppHandle, trust: &Trust) -> Result<()> {
    let dir = directory(app, trust)?;
    let next = observe_channel(&dir, trust, &local_package::runtime_target(), |head| {
        let Some(head) = head else {
            check_floor(&state(), None)?;
            return Ok(false);
        };
        let known = {
            let s = state();
            check_floor(&s, Some(head))?;
            s.floor.as_ref().is_some_and(|(_, _, id)| id == &head.id)
        };
        if !known {
            remember(app, head)?;
        }
        let s = state();
        Ok(generation(&s) != head.id && !s.pending.as_ref().is_some_and(|p| p.id() == head.id))
    })?;
    if let Some(snapshot) = next {
        if local_package::compatible_files(&snapshot.catalog, &local_package::catalog()) {
            state().queue(Arc::new(snapshot))?;
            schedule::changed(app);
        }
    }
    Ok(())
}

pub(crate) fn observe_before_install(app: &AppHandle) -> Result<()> {
    if let Some(trust) = anchor()? {
        observe(app, &trust)?;
    }
    Ok(())
}

fn watch_channel(app: &AppHandle, trust: &Trust) {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let (app, trust) = (app.clone(), trust.clone());
        tauri::async_runtime::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                schedule::tick(&app, &trust);
                let (app, trust) = (app.clone(), trust.clone());
                // This local observation never performs HTTP, installs a
                // pack, activates a generation or repeats a failed startup.
                if tauri::async_runtime::spawn_blocking(move || observe(&app, &trust))
                    .await
                    .is_err()
                {
                    break;
                }
            }
        });
    });
}

#[tauri::command]
pub fn local_catalog(app: AppHandle) -> Result<Value> {
    if !state().initialized {
        let _guard = SYNC.lock().map_err(|_| IO)?;
        if !state().initialized {
            if let Some(trust) = anchor()? {
                if let Err(reason) = load(&app, &trust) {
                    if reason != "DEPLOYMENT_BUSY" {
                        state().blocked = true;
                        state().initialized = true;
                    }
                    return Err(reason);
                }
            }
            state().initialized = true;
        }
    }
    if let Some(trust) = anchor()? {
        watch_channel(&app, &trust);
        observe(&app, &trust)?;
    }
    let mut s = state();
    let running = crate::engine::local_key(&app).is_some();
    s.activate(running);
    require(!s.blocked)?;
    Ok(s.active.as_ref().map_or(Value::Null, |a| a.view.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spawn_and_registration_require_the_uncancelled_live_attempt() {
        let mut s = Session::default();
        let pin = Pin {
            key: "test".into(),
            cc: 89,
            ctx: 32768,
            files: vec!["model.bin".into()],
            digests: BTreeSet::from([hash("test")]),
        };
        let denied = |_: &Pin, _: &AtomicBool| -> Result<()> {
            panic!("a cancelled, stale or unregistered supervisor must not attach")
        };
        let expected = Some((7, 1));
        s.begin_job("bundled", 7).unwrap();
        s.bind(7, 1, pin.clone()).unwrap();
        s.running = Some(pin.clone());
        assert_eq!(s.with_spawn(None, denied).unwrap_err(), STALE);
        let cancel = Arc::new(AtomicBool::new(false));
        s.job.as_mut().unwrap().cancel = Some(cancel.clone());
        assert_eq!(s.with_spawn(Some((8, 1)), denied).unwrap_err(), STALE);
        assert_eq!(s.with_spawn(Some((7, 2)), denied).unwrap_err(), STALE);
        s.withdraw(&BTreeSet::from([hash("unrelated")]));
        s.with_spawn(expected, |bound, bit| {
            assert!(bound == &pin && std::ptr::eq(bit, cancel.as_ref()));
            Ok(())
        })
        .unwrap();
        s.release(7, 1).unwrap();
        assert_eq!(s.with_spawn(None, denied).unwrap_err(), STALE);
        s.bind(7, 2, pin.clone()).unwrap();
        assert_eq!(s.with_spawn(None, denied).unwrap_err(), STALE);
        s.running = Some(pin);
        assert_eq!(s.with_spawn(expected, denied).unwrap_err(), STALE);
        s.withdraw(&BTreeSet::from([hash("test")]));
        assert!(cancel.load(Ordering::Acquire));
        assert_eq!(s.with_spawn(None, denied).unwrap_err(), STALE);
        assert_eq!(s.with_spawn(Some((7, 2)), denied).unwrap_err(), STALE);
    }

    #[test]
    fn cancellation_competing_with_process_creation_waits_for_attachment() {
        // Exercise the actual process-global lock without touching another
        // test's live session. The child runs only this synthetic callback.
        let only = [
            "--exact",
            "distribution::tests::cancellation_competing_with_process_creation_waits_for_attachment",
        ];
        if !std::env::args_os().skip(1).eq(only) {
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(only)
                .output()
                .unwrap();
            let output = String::from_utf8_lossy(&child.stdout);
            assert!(
                child.status.success() && output.contains("1 passed"),
                "{output}"
            );
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut s = state();
            s.begin_job("bundled", 9).unwrap();
            s.job.as_mut().unwrap().cancel = Some(cancel.clone());
            s.bind(
                9,
                4,
                Pin {
                    key: "test".into(),
                    cc: 89,
                    ctx: 32768,
                    files: vec!["model.bin".into()],
                    digests: BTreeSet::from([hash("test")]),
                },
            )
            .unwrap();
            s.running = s.pin.clone();
        }
        let attached = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let (enter, entered) = std::sync::mpsc::channel();
            let (unlock, contested) = std::sync::mpsc::channel();
            let attached = &attached;
            let stopping = scope.spawn(move || {
                entered.recv_timeout(Duration::from_secs(5)).unwrap();
                let busy = matches!(
                    SESSION.get().unwrap().try_lock(),
                    Err(std::sync::TryLockError::WouldBlock)
                );
                unlock.send(busy).unwrap();
                assert!(!cancel_job(&cancel));
                assert!(attached.load(Ordering::Acquire));
            });
            with_spawn(Some((9, 4)), |_, bit| {
                enter.send(()).unwrap();
                assert!(contested.recv_timeout(Duration::from_secs(5)).unwrap());
                assert!(!bit.load(Ordering::Acquire));
                attached.store(true, Ordering::Release);
                Ok(())
            })
            .unwrap();
            stopping.join().unwrap();
        });
        for expected in [None, Some((9, 4))] {
            let denied = |_: &Pin, _: &AtomicBool| -> Result<()> { panic!("late attachment") };
            assert_eq!(with_spawn(expected, denied).unwrap_err(), STALE);
        }
    }

    // Session ordering is also covered with real signed heads below. Keep
    // these races independent of the release tooling and of global SESSION.
    fn generation_fixture(
        sequence: u64,
        manifest: &str,
        revoked: BTreeSet<String>,
    ) -> Arc<Snapshot> {
        Arc::new(Snapshot {
            head: Head {
                schema: 1, scope: "public".into(), channel: "stable".into(),
                root_version: 1, sequence, issued: 1, expires: 2,
                id: hash(sequence.to_string()), revoked, refs: BTreeMap::new(),
            },
            catalog: local_package::catalog(),
            index: serde_json::from_value(serde_json::json!({
                "schema":1,"target":"macos-arm64","version":"test","lockSha256":hash("lock"),"packs":{}
            })).unwrap(),
            manifests: BTreeMap::from([("test".into(), hash(manifest))]),
            origin: String::new(), root: PathBuf::new(), view: Value::Null,
        })
    }

    #[test]
    fn planner_authority_checks_the_generation_and_ttl_for_each_online_probe() {
        let current = generation_fixture(1, "a", BTreeSet::new());
        assert!(!current.head.valid_at(0));
        assert!(current.head.valid_at(1));
        assert!(!current.head.valid_at(2));
        let mut s = Session {
            active: Some(current.clone()),
            ..Default::default()
        };
        let ids = BTreeSet::from([current.manifests["test"].clone()]);
        let id = Some(current.id());
        assert_eq!(s.authorize_planner(None, &ids, false).unwrap_err(), STALE);
        assert!(s.authorize_planner(id, &BTreeSet::new(), false).is_err());
        assert_eq!(
            s.authorize_planner(id, &ids, true).unwrap_err(),
            "DISTRIBUTION_EXPIRED"
        );
        s.authorize_planner(id, &ids, false).unwrap();
        s.withdraw(&BTreeSet::from([current.id().to_owned()]));
        assert!(s.authorize_planner(id, &ids, false).is_err());
    }

    #[test]
    fn missing_trust_pointers_with_cached_objects_are_not_a_first_install() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let trust = Trust {
            schema: 1,
            scope: "public".into(),
            channel: "stable".into(),
            version: 1,
            keys: BTreeMap::new(),
            origin: String::new(),
        };
        let _writer = installation::exclusive(path).unwrap();
        let observe = || observe_channel(path, &trust, "macos-arm64", |_| Ok(false));
        assert!(matches!(saved_heads(path, &trust), Ok((None, None))));
        assert!(matches!(observe(), Ok(None)));
        let object = hash("legacy catalog");
        commit(path, &object, b"legacy catalog").unwrap();
        assert!(saved_heads(path, &trust).is_err());
        assert!(observe().is_err());
        assert_eq!(fs::read(path.join(object)).unwrap(), b"legacy catalog");
    }

    #[test]
    fn interrupted_bootstrap_rechecks_the_bundle_without_granting_network_access() {
        let mut s = Session::default();
        assert!(s.may_fetch());
        let revoked = hash("old program");
        let next = generation_fixture(1, "new program", BTreeSet::from([revoked.clone()]));
        s.advance(&next.head).unwrap();
        assert!(!s.may_fetch());
        s.begin_job("bundled", 1).unwrap();
        let mut pin = Pin {
            key: "old".into(),
            cc: 0,
            ctx: 32768,
            files: vec!["a.gguf".into()],
            digests: BTreeSet::from([revoked]),
        };
        assert!(!s.may_fetch());
        assert!(s.bind(1, 1, pin.clone()).is_err());
        pin.digests = BTreeSet::from([hash("unaffected program")]);
        s.bind(1, 2, pin).unwrap();
        valid_pin(&s, "old", 0, 32768).unwrap();
        s.queue(next.clone()).unwrap();
        s.activate(false);
        assert_eq!(generation(&s), "bundled");
        assert!(!s.may_fetch());
        s.release(1, 2).unwrap();
        s.end(1).unwrap();
        s.activate(false);
        assert_eq!(generation(&s), next.id());
        assert!(!s.may_fetch(), "an expired replacement is still local-only");
    }

    #[test]
    fn only_a_job_older_than_the_first_head_keeps_its_bundled_downloads() {
        // An unconfigured build never receives a floor, including on reuse.
        let mut s = Session::default();
        let ids = BTreeSet::from([hash("installed")]);
        for id in [1, 2] {
            s.begin_job("bundled", id).unwrap();
            s.authorize_planner(None, &ids, true).unwrap();
            s.end(id).unwrap();
        }
        s.begin_job("bundled", 3).unwrap();
        let next = generation_fixture(1, "new program", BTreeSet::new());
        s.advance(&next.head).unwrap();
        s.authorize_planner(None, &ids, true).unwrap();
        assert!(s.end(2).is_err());
        assert!(s.may_fetch());
        s.end(3).unwrap();
        assert!(!s.may_fetch());
        s.begin_job("bundled", 4).unwrap();
        assert_eq!(
            s.authorize_planner(None, &ids, true).unwrap_err(),
            "DISTRIBUTION_EXPIRED"
        );
        s.authorize_planner(None, &ids, false).unwrap();
        s.end(4).unwrap();
        assert!(!s.may_fetch());
    }

    #[test]
    fn performance_features_are_bounded_and_unambiguous() {
        assert!(reviewed_features(&json!({})));
        assert!(reviewed_features(&json!({"requiredFeatures":[]})));
        assert!(reviewed_features(
            &json!({"requiredFeatures":["tools","vision"]})
        ));
        for invalid in [
            json!(null),
            json!("tools"),
            json!(["tools", "tools"]),
            json!(["bad id"]),
            json!([1]),
            json!((0..65).map(|n| format!("feature-{n}")).collect::<Vec<_>>()),
        ] {
            assert!(!reviewed_features(&json!({"requiredFeatures":invalid})));
        }
    }

    #[test]
    fn pending_generation_survives_an_interrupted_or_late_publication() {
        let old = generation_fixture(1, "old", BTreeSet::new());
        let pending = generation_fixture(2, "pending", BTreeSet::new());
        let next = generation_fixture(3, "next", BTreeSet::new());
        let mut session = Session {
            active: Some(old.clone()),
            ..Default::default()
        };
        session.advance(&pending.head).unwrap();
        session.queue(pending.clone()).unwrap();
        session.advance(&next.head).unwrap();
        assert_eq!(
            session
                .queue_after(old.clone(), || panic!("late pointer"))
                .unwrap_err(),
            BAD
        );
        assert_eq!(
            session
                .queue_after(next.clone(), || Err(IO.into()))
                .unwrap_err(),
            IO
        );
        assert_eq!(session.pending.as_ref().unwrap().id(), pending.id());
        assert_eq!(generation(&session), old.id());
        session.queue_after(next.clone(), || Ok(())).unwrap();
        session.activate(false);
        assert_eq!(generation(&session), next.id());
    }

    #[test]
    fn concurrent_refresh_cannot_restore_a_withdrawn_pending_generation() {
        use std::sync::Barrier;
        let first = generation_fixture(1, "installed", BTreeSet::new());
        let second = generation_fixture(2, "unpublished", BTreeSet::new());
        let safe = generation_fixture(
            3,
            "fixed",
            BTreeSet::from([hash("unpublished"), hash("installed")]),
        );
        let mut s = Session {
            active: Some(first.clone()),
            ..Default::default()
        };
        s.advance(&first.head).unwrap();
        s.begin_job(first.id(), 42).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        s.job.as_mut().unwrap().cancel = Some(cancel.clone());
        let pin = Pin {
            key: "test".into(),
            cc: 0,
            ctx: 32768,
            files: vec!["model.bin".into()],
            digests: BTreeSet::from([hash("installed")]),
        };
        s.bind(42, 1, pin.clone()).unwrap();
        s.running = Some(pin);
        let state = Mutex::new(s);
        let barrier = Barrier::new(2);
        std::thread::scope(|scope| {
            let ordinary = scope.spawn(|| {
                {
                    let mut s = state.lock().unwrap();
                    s.advance(&second.head).unwrap();
                    s.queue(second.clone()).unwrap();
                }
                barrier.wait();
                // A late completion or repeated catalog read must never
                // restore an older generation over a newer revocation.
                let mut s = state.lock().unwrap();
                let _ = s.queue(second.clone());
                s.activate(false);
                assert_eq!(generation(&s), first.id());
            });
            barrier.wait();
            {
                let mut s = state.lock().unwrap();
                let (transfer, _) = s.advance(&safe.head).unwrap();
                assert!(transfer.is_some() && cancel.load(Ordering::Acquire));
                assert!(s.pending.is_none() && !s.allowed());
                assert!(s.queue(second.clone()).is_err());
                s.queue(safe.clone()).unwrap();
            }
            ordinary.join().unwrap();
        });
        let mut s = state.into_inner().unwrap();
        assert!(s.advance(&second.head).is_err());
        assert!(s.queue(second).is_err());
        assert_eq!(s.pending.as_ref().unwrap().id(), safe.id());
        s.end(42).unwrap();
        s.activate(true);
        assert_eq!(generation(&s), first.id());
        s.activate(false);
        assert_eq!(generation(&s), safe.id());
        assert!(s.begin_job(first.id(), 43).is_err());
    }

    #[test]
    fn metadata_withdrawal_cancels_between_attempts_but_unrelated_head_does_not() {
        let old = generation_fixture(1, "a", BTreeSet::new());
        let mut s = Session {
            active: Some(old.clone()),
            ..Default::default()
        };
        let cancel = Arc::new(AtomicBool::new(false));
        s.begin_job(old.id(), 5).unwrap();
        s.job.as_mut().unwrap().cancel = Some(cancel.clone());
        let update = generation_fixture(2, "b", BTreeSet::from([hash("unrelated")]));
        s.advance(&update.head).unwrap();
        s.queue(update.clone()).unwrap();
        assert!(!s.blocked && !cancel.load(Ordering::Acquire));
        let mut revoked = update.head.revoked.clone();
        revoked.insert(old.id().to_owned());
        let next = generation_fixture(3, "c", revoked);
        s.advance(&next.head).unwrap();
        assert!(s.blocked && cancel.load(Ordering::Acquire));
        s.queue(next.clone()).unwrap();
        s.activate(false);
        assert!(s.blocked);
        s.end(5).unwrap();
        s.activate(false);
        assert!(!s.blocked);
        assert_eq!(generation(&s), next.id());
    }

    fn assert_signed_planner_authority(snapshot: Arc<Snapshot>, key: &str, exe: &Path) {
        let (grant, mut revoked) = local_package::fixture_planner_inputs(&snapshot, key, exe);
        assert!(!revoked.is_empty());
        revoked.push(snapshot.manifests[key].clone());
        revoked.push(snapshot.index.program_digest(exe).unwrap().to_owned());
        let id = Some(snapshot.id());
        let mut authorized = snapshot.index.identities(exe).unwrap();
        snapshot.add_authority(&mut authorized);
        assert!(authorized.is_subset(&grant));
        for digest in revoked {
            let mut session = Session {
                active: Some(snapshot.clone()),
                ..Default::default()
            };
            session.begin_job(snapshot.id(), 1).unwrap();
            let cancel = Arc::new(AtomicBool::new(false));
            session.job.as_mut().unwrap().cancel = Some(cancel.clone());
            session.authorize_planner(id, &grant, false).unwrap();
            session.withdraw(&BTreeSet::from([digest]));
            assert_eq!(
                session.authorize_planner(id, &grant, false).unwrap_err(),
                "DISTRIBUTION_REVOKED"
            );
            assert!(!session.blocked);
            assert!(!cancel.load(Ordering::Acquire));
        }
    }

    #[test]
    #[ignore = "requires the workspace distribution assembler and Node"]
    fn signed_distribution_keeps_legacy_channels_separate_and_honors_v1_repairs() {
        let dir = tempfile::tempdir().unwrap();
        let script = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/inference-distribution-v2.test.mjs");
        assert!(std::process::Command::new("node")
            .arg(script)
            .arg("--legacy-channels")
            .arg(dir.path())
            .status()
            .unwrap()
            .success());
        let files = |name: &str| read(&dir.path().join(name), HEAD_LIMIT).unwrap();
        let trust: Trust = decode(&files("trust-v1.json")).unwrap();
        let modern: Trust = decode(&files("trust-v2.json")).unwrap();
        trust.check().unwrap();
        modern.check().unwrap();
        let target = "macos-arm64";
        let objects = dir.path().join("objects");
        let v2 = files("modern.head");
        assert!(verified_head(&v2, &trust, None, Some(now())).is_err());
        let head = verified_head(&v2, &modern, None, Some(now())).unwrap();
        let separate = materialize(&objects, modern.origin, head, target).unwrap();
        assert!(separate.manifests.contains_key("fixture-cpu"));
        let mut session = Session::default();
        let mut first_build = BTreeSet::new();
        for (name, seq, legacy, withdrawn) in [
            ("legacy", 1, true, false),
            ("misrouted", 2, false, false),
            ("reissued", 3, true, false),
            ("withdrawn", 4, false, true),
            ("fixed", 5, true, true),
        ] {
            let raw = files(&format!("{name}.head"));
            let prior = session.active.as_ref().map(|p| &p.head);
            let head = verified_head(&raw, &trust, prior, Some(now())).unwrap();
            assert_eq!(head.sequence, seq);
            session.advance(&head).unwrap();
            let next = materialize(&objects, trust.origin.clone(), head, target).unwrap();
            assert_eq!(next.manifests.contains_key("trial-test"), legacy);
            if legacy {
                let ids = next
                    .index
                    .identities(Path::new("native/idletoken-ext_site"))
                    .unwrap();
                assert!(ids.is_disjoint(&session.revoked));
                if seq == 1 {
                    first_build = ids;
                }
            }
            assert_eq!(!first_build.is_disjoint(&session.revoked), withdrawn);
            session.queue(Arc::new(next)).unwrap();
            session.activate(false);
            assert_eq!(session.active.as_ref().unwrap().head.sequence, seq);
            if seq == 1 {
                assert_signed_planner_authority(
                    session.active.clone().unwrap(),
                    "trial-test",
                    Path::new("native/idletoken-ext_site"),
                );
            }
            if seq > 1 {
                let replay = verified_head(&files("legacy.head"), &trust, None, None).unwrap();
                assert!(session.advance(&replay).is_err());
            }
        }
    }

    #[test]
    #[ignore = "requires the workspace distribution assembler and Node"]
    fn signed_distribution_expired_profile_reuses_only_local_assets() {
        let root = tempfile::tempdir().unwrap();
        let script = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/inference-distribution-v2.test.mjs");
        assert!(std::process::Command::new("node")
            .arg(script)
            .arg("--offline-profile")
            .arg(root.path())
            .status()
            .unwrap()
            .success());
        let trust: Trust =
            decode(&read(&root.path().join("trust.json"), HEAD_LIMIT).unwrap()).unwrap();
        let raw = read(&root.path().join("channels/stable/head"), HEAD_LIMIT).unwrap();
        assert!(verified_head(&raw, &trust, None, Some(now())).is_err());
        let head = verified_head(&raw, &trust, None, None).unwrap();
        let objects = root.path().join("objects");
        let snapshot = materialize(&objects, trust.origin, head, "macos-arm64").unwrap();
        assert!(!snapshot.can_fetch());
        let asset = snapshot.catalog.assets["fixture"].clone();
        let epoch = snapshot.id().to_owned();
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(&asset.file);
        let cancel = Arc::new(AtomicBool::new(false));
        // This explicitly selected workspace test is the only signed test
        // using the host session. Reset it even on an assertion failure.
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                *state() = Session::default();
            }
        }
        let _reset = Reset;
        {
            let mut session = state();
            session.active = Some(Arc::new(snapshot));
            session.initialized = true;
        }
        begin_job(&epoch, 1).unwrap();
        attach_cancel(1, cancel.clone()).unwrap();
        let pin = |key: &str| Pin {
            key: key.into(),
            cc: 0,
            ctx: 32768,
            files: vec![asset.file.clone()],
            digests: BTreeSet::from([asset.sha256.clone()]),
        };
        bind_attempt(1, 1, pin("fixture-a")).unwrap();
        let prepare = |key: &str, remaining| {
            let approved = crate::weights::inventory(key, dir.path())?;
            assert!(approved.remaining <= remaining);
            crate::weights::prepare_profile(key, dir.path(), &approved, 0, &cancel, &|_| {})
        };
        assert_eq!(
            prepare("fixture-a", asset.bytes).unwrap_err(),
            "DISTRIBUTION_EXPIRED"
        );
        assert!(!file.exists());
        fs::copy(objects.join(&asset.sha256), &file).unwrap();
        let initial = crate::weights::inventory("fixture-a", dir.path()).unwrap();
        assert_eq!(initial.remaining, 0);
        assert!(!initial.ready);
        assert_eq!(prepare("fixture-a", 0).unwrap(), file);
        assert_eq!(prepare("fixture-b", 0).unwrap_err(), STALE);
        release_attempt(1, 1).unwrap();
        bind_attempt(1, 2, pin("fixture-b")).unwrap();
        let next = crate::weights::inventory("fixture-b", dir.path()).unwrap();
        assert_eq!(
            (next.remaining, next.restart, next.required_bytes),
            (0, 0, 0)
        );
        assert!(next.ready);
        assert_eq!(prepare("fixture-b", 0).unwrap(), file);
        fs::write(&file, b"damaged").unwrap();
        assert_eq!(
            prepare("fixture-b", asset.bytes).unwrap_err(),
            "WEIGHTS_CHANGED"
        );
        assert!(!file.exists());
        fs::write(&file, b"unrelated owner").unwrap();
        assert!(prepare("fixture-b", asset.bytes)
            .unwrap_err()
            .starts_with("[WEIGHTS_FILE_CONFLICT]"));
        assert_eq!(fs::read(&file).unwrap(), b"unrelated owner");
        end_job(1).unwrap();
    }

    #[test]
    #[ignore = "requires the workspace distribution assembler and Node"]
    fn signed_distribution_observes_peer_withdrawals_before_publication() {
        let root = tempfile::tempdir().unwrap();
        let script = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/inference-distribution-v2.test.mjs");
        assert!(std::process::Command::new("node")
            .arg(script)
            .arg("--fixture")
            .arg(root.path())
            .status()
            .unwrap()
            .success());
        let dir = root.path().join("objects");
        let read_fixture = |file| read(&root.path().join(file), HEAD_LIMIT).unwrap();
        let trust: Trust = decode(&read_fixture("trust.json")).unwrap();
        let target = "macos-arm64";
        let first = verified_head(&read_fixture("first-head"), &trust, None, None).unwrap();
        let active = Arc::new(materialize(&dir, trust.origin.clone(), first, target).unwrap());
        let a = Path::new("native/idletoken-ext_a");
        let cancel = Arc::new(AtomicBool::new(false));
        let mut s = Session {
            active: Some(active.clone()),
            ..Default::default()
        };
        s.advance(&active.head).unwrap();
        s.begin_job(active.id(), 1).unwrap();
        s.job.as_mut().unwrap().cancel = Some(cancel.clone());
        s.bind(
            1,
            1,
            Pin {
                key: "fixture-a".into(),
                cc: 0,
                ctx: 32768,
                files: vec!["model.bin".into()],
                digests: active.index.identities(a).unwrap(),
            },
        )
        .unwrap();
        s.running = s.pin.clone();
        let publish = |source: &str, destination: &str| {
            let writer = std::process::Command::new("node")
                .args([
                    "-e",
                    "const fs=require('node:fs'),[src,dst]=process.argv.slice(1);
                    fs.copyFileSync(src,dst+'.new'); fs.renameSync(dst+'.new',dst)",
                ])
                .arg(root.path().join(source))
                .arg(dir.join(destination))
                .status()
                .unwrap();
            assert!(writer.success());
        };
        let observe = |s: &mut Session| -> Result<()> {
            let candidate = observe_channel(&dir, &trust, target, |head| {
                s.advance(head.ok_or(BAD)?)?;
                Ok(true)
            })?;
            if let Some(candidate) = candidate {
                s.queue(Arc::new(candidate))?;
            }
            Ok(())
        };
        publish("channels/stable/head", "highest");
        {
            let _writer = installation::exclusive(&dir).unwrap();
            assert!(installation::exclusive(&dir).is_err());
            let mut cold = Session::default();
            let load = |cold: &mut Session| {
                committed_during_refresh(&dir, &trust, target, |head| {
                    cold.advance(head).map(|_| ())
                })
            };
            assert!(matches!(load(&mut cold), Err(e) if e == "DEPLOYMENT_BUSY"));
            assert!(!dir.join("current").exists());
            publish("first-head", "current");
            assert!(matches!(load(&mut cold), Err(e) if e == "DEPLOYMENT_BUSY"));
            assert_eq!(
                fs::read(dir.join("current")).unwrap(),
                read_fixture("first-head")
            );
            publish("channels/stable/head", "current");
            let complete = load(&mut cold).unwrap();
            assert_eq!(complete.head.sequence, 2);
            cold.queue(Arc::new(complete)).unwrap();
            cold.activate(false);
            assert_eq!(cold.active.unwrap().head.sequence, 2);
        }
        publish("channels/stable/head", "current");
        observe(&mut s).unwrap();
        assert_eq!(s.pending.as_ref().unwrap().head.sequence, 2);
        s.activate(true);
        assert_eq!(generation(&s), active.id());
        assert!(!cancel.load(Ordering::Acquire));

        // An unsigned replacement has no authority to stop the running A.
        let mut envelope: Value = decode(&read_fixture("withdrawn-head")).unwrap();
        envelope["signature"] = json!("00".repeat(64));
        fs::write(
            root.path().join("forged"),
            serde_json::to_vec(&envelope).unwrap(),
        )
        .unwrap();
        publish("forged", "highest");
        assert!(observe(&mut s).is_err());
        assert!(!cancel.load(Ordering::Acquire));
        assert_eq!(s.pending.as_ref().unwrap().head.sequence, 2);

        let next = verified_head(&read_fixture("withdrawn-head"), &trust, None, None).unwrap();
        let runtime = dir.join(&next.refs["runtime"].sha256);
        let unavailable = root.path().join("unavailable");
        fs::rename(&runtime, &unavailable).unwrap();
        publish("withdrawn-head", "highest");
        observe(&mut s).unwrap();
        assert!(cancel.load(Ordering::Acquire));
        assert!(s.pending.is_none() && valid_pin(&s, "fixture-a", 0, 32768).is_err());
        publish("withdrawn-head", "current");
        observe(&mut s).unwrap();
        assert!(s.pending.is_none(), "a missing object must not be queued");
        fs::rename(unavailable, runtime).unwrap();
        observe(&mut s).unwrap();
        assert_eq!(s.pending.as_ref().unwrap().head.sequence, 3);
        publish("channels/stable/head", "highest");
        assert!(
            observe(&mut s).is_err(),
            "a peer cannot roll the floor back"
        );
        assert_eq!(s.pending.as_ref().unwrap().head.sequence, 3);
        s.end(1).unwrap();
        s.activate(false);
        assert_eq!(generation(&s), next.id);
        assert!(s.active.as_ref().unwrap().index.identities(a).is_err());
    }

    #[test]
    #[ignore = "requires the workspace distribution assembler and Node"]
    fn signed_distribution_interrupted_first_update_preserves_only_the_verified_bundle() {
        let root = tempfile::tempdir().unwrap();
        let script = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/inference-distribution-v2.test.mjs");
        assert!(std::process::Command::new("node")
            .arg(script)
            .arg("--fixture")
            .arg(root.path())
            .status()
            .unwrap()
            .success());
        let load = |file| read(&root.path().join(file), HEAD_LIMIT).unwrap();
        let trust: Trust = decode(&load("trust.json")).unwrap();
        let first = load("first-head");
        let second = load("channels/stable/head");
        let third = load("withdrawn-head");
        let channel = tempfile::tempdir().unwrap();
        let dir = channel.path();
        let _writer = installation::exclusive(dir).unwrap();
        let floor = || saved_heads(dir, &trust).unwrap().0.unwrap();
        // Power loss between precommit and highest, then between highest
        // and the first object. The precommit is itself fully signed.
        commit(dir, FIRST_SYNC, &first).unwrap();
        assert!(absent(&dir.join("highest")));
        assert!(incomplete_first_sync(dir, &trust, &floor()).unwrap());
        assert_eq!(read(&dir.join("highest"), HEAD_LIMIT).unwrap(), first);
        let models = &floor().0.refs["models"].sha256;
        let copy = |id: &str| {
            let src = root.path().join("objects").join(id);
            commit(dir, id, &read(&src, LIMIT).unwrap()).unwrap();
        };
        copy(models);
        assert!(incomplete_first_sync(dir, &trust, &floor()).unwrap());
        // The publisher, a watching peer, and a fresh reader must all see
        // the same authorization even while the writer still holds its lock.
        let mut publisher = Session::default();
        let mut peer = Session::default();
        let mut restarted = Session::default();
        publisher.advance(&floor().0).unwrap();
        assert!(observe_channel(dir, &trust, "macos-arm64", |head| {
            peer.advance(head.ok_or(BAD)?)?;
            Ok(true)
        })
        .unwrap()
        .is_none());
        let (persisted, current) = saved_heads(dir, &trust).unwrap();
        let persisted = persisted.unwrap();
        assert!(current.is_none());
        restarted.advance(&persisted.0).unwrap();
        assert!(incomplete_first_sync(dir, &trust, &persisted).unwrap());
        for s in [&mut publisher, &mut peer, &mut restarted] {
            assert!(!s.may_fetch());
            s.begin_job("bundled", 10).unwrap();
            assert!(!s.may_fetch());
            s.end(10).unwrap();
        }
        commit(dir, models, b"corrupt").unwrap();
        assert!(incomplete_first_sync(dir, &trust, &floor()).is_err());
        copy(models);
        // Even if the second attempt also loses power before highest,
        // comparison with the previous floor is mandatory.
        commit(dir, FIRST_SYNC, &second).unwrap();
        assert_eq!(floor().0.sequence, 2);
        assert!(incomplete_first_sync(dir, &trust, &floor()).unwrap());
        commit(dir, FIRST_SYNC, &first).unwrap();
        assert!(saved_heads(dir, &trust).is_err());
        commit(dir, FIRST_SYNC, b"invalid").unwrap();
        assert!(saved_heads(dir, &trust).is_err());
        commit(dir, FIRST_SYNC, &second).unwrap();
        publish_floor(dir, Some(&floor()), &third).unwrap();
        let latest = floor();
        assert!(incomplete_first_sync(dir, &trust, &latest).unwrap());
        assert!(!latest.0.revoked.is_empty());
        let mut running = Session::default();
        running.begin_job("bundled", 1).unwrap();
        running.job.as_mut().unwrap().cancel = Some(Arc::new(AtomicBool::new(false)));
        running
            .bind(
                1,
                1,
                Pin {
                    key: "a".into(),
                    cc: 0,
                    ctx: 32768,
                    files: vec!["model.gguf".into()],
                    digests: latest.0.revoked.clone(),
                },
            )
            .unwrap();
        running.running = running.pin.clone();
        commit(dir, FIRST_SYNC, b"torn").unwrap();
        let rejected = observe_channel(dir, &trust, "macos-arm64", |head| {
            let (transfer, service) = running.advance(head.ok_or(BAD)?)?;
            assert!(transfer.is_some() && service.is_some());
            Ok(true)
        });
        assert!(rejected.is_err());
        assert_eq!(running.revoked, latest.0.revoked);
        assert!(!running.may_fetch(), "withdrawal supersedes an earlier job");
        commit(dir, FIRST_SYNC, &third).unwrap();
        commit(dir, "highest", b"invalid").unwrap();
        assert!(saved_heads(dir, &trust).is_err());
        assert!(incomplete_first_sync(dir, &trust, &latest).is_err());
        assert_eq!(read(&dir.join("highest"), HEAD_LIMIT).unwrap(), b"invalid");
        commit(dir, "highest", &third).unwrap();
        commit(dir, "current", b"invalid").unwrap();
        assert!(!incomplete_first_sync(dir, &trust, &floor()).unwrap());
        assert!(recover(dir, &trust, "macos-arm64", &floor(), None).is_err());
        fs::remove_file(dir.join("current")).unwrap();
        for r in latest.0.refs.values() {
            copy(&r.sha256);
        }
        assert!(!incomplete_first_sync(dir, &trust, &latest).unwrap());
        let ready = recover(dir, &trust, "macos-arm64", &latest, None).unwrap();
        assert_eq!(ready.head.sequence, 3);
        let ready = Arc::new(ready);
        for s in [&mut publisher, &mut peer, &mut restarted] {
            s.advance(&latest.0).unwrap();
            s.queue(ready.clone()).unwrap();
            assert!(!s.may_fetch());
            s.activate(false);
            assert_eq!(generation(s), ready.id());
            assert!(s.may_fetch());
        }
        assert!(absent(&dir.join(FIRST_SYNC)));
        assert_eq!(read(&dir.join("current"), HEAD_LIMIT).unwrap(), third);
        // Damage after the first successful activation is never a new
        // installation. Retrying the same signed head cannot rearm it.
        fs::remove_file(dir.join("current")).unwrap();
        fs::remove_file(dir.join(&latest.0.refs["runtime"].sha256)).unwrap();
        publish_floor(dir, Some(&floor()), &third).unwrap();
        assert!(absent(&dir.join(FIRST_SYNC)));
        assert!(!incomplete_first_sync(dir, &trust, &floor()).unwrap());
        assert!(recover(dir, &trust, "macos-arm64", &floor(), None).is_err());
    }

    #[test]
    #[ignore = "requires the workspace distribution assembler and Node"]
    fn signed_distribution_incoming_receipt_covers_storage_failure_and_peers() {
        let root = tempfile::tempdir().unwrap();
        let script = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/inference-distribution-v2.test.mjs");
        assert!(std::process::Command::new("node")
            .arg(script)
            .arg("--fixture")
            .arg(root.path())
            .status()
            .unwrap()
            .success());
        let load = |name| read(&root.path().join(name), HEAD_LIMIT).unwrap();
        let trust: Trust = decode(&load("trust.json")).unwrap();
        let a = load("first-head");
        let b = load("channels/stable/head");
        let c = load("withdrawn-head");
        let withdrawn = verified_head(&c, &trust, None, Some(now())).unwrap();
        assert!(!withdrawn.revoked.is_empty());
        for installed in [false, true] {
            let ch = tempfile::tempdir().unwrap();
            let dir = ch.path();
            let _writer = installation::exclusive(dir).unwrap();
            if installed {
                publish_floor(dir, None, &b).unwrap();
                publish_current(dir, &b).unwrap();
            }
            let before = || saved_heads(dir, &trust).unwrap().0.map(|v| v.0.sequence);
            let put = |body: &[u8], when| {
                receive(dir, reserve_incoming(dir).unwrap(), body, when).unwrap()
            };
            // A lost request, a previously expired response and a failed
            // signature are never a grant or a reason to evict a good A.
            drop(reserve_incoming(dir).unwrap());
            for (invalid, when) in [
                (b"untrusted".as_slice(), now()),
                (&c[..], withdrawn.expires),
            ] {
                put(invalid, when);
                assert_eq!(before(), installed.then_some(2));
                finish_incoming(dir, &trust, |_| panic!("invalid head accepted")).unwrap();
                assert!(absent(&dir.join(INCOMING)));
            }
            if installed {
                put(&a, now());
                finish_incoming(dir, &trust, |_| panic!("replay accepted")).unwrap();
                assert_eq!(before(), Some(2));
            }
            // Simulate loss of the first write after authentication.
            put(&c, now());
            let mut sender = Session::default();
            let result = finish_incoming(dir, &trust, |h| {
                sender.advance(h)?;
                Err(IO.into())
            });
            assert_eq!(result.unwrap_err(), IO);
            assert!(reserve_incoming(dir).is_err());
            assert_eq!(
                saved(dir, &trust, "highest").unwrap().map(|v| v.0.sequence),
                installed.then_some(2)
            );
            let mut peer = Session::default();
            assert!(observe_channel(dir, &trust, "macos-arm64", |floor| {
                peer.advance(floor.ok_or(BAD)?)?;
                Ok(true)
            })
            .unwrap()
            .is_none());
            let mut restarted = Session::default();
            restarted
                .advance(&saved_heads(dir, &trust).unwrap().0.unwrap().0)
                .unwrap();
            for view in [&sender, &peer, &restarted] {
                assert_eq!(view.revoked, withdrawn.revoked);
                assert!(!view.may_fetch());
            }
            // A damaged independent pointer cannot suppress this revocation.
            commit(dir, "highest", b"partial").unwrap();
            let mut stopped = Session::default();
            assert!(observe_channel(dir, &trust, "macos-arm64", |floor| {
                stopped.advance(floor.ok_or(BAD)?)?;
                Ok(true)
            })
            .is_err());
            assert_eq!(stopped.revoked, withdrawn.revoked);
            if installed {
                commit(dir, "highest", &b).unwrap();
            } else {
                fs::remove_file(dir.join("highest")).unwrap();
            }
            let observed = incoming_packet(dir).unwrap();
            finish_incoming(dir, &trust, |h| restarted.advance(h).map(|_| ())).unwrap();
            assert!(absent(&dir.join(INCOMING)));
            // The peer can publish and consume the receipt between either
            // of our reads. Capturing the old packet, a newer packet or no
            // packet may never hide the now-published withdrawal.
            for bytes in [observed.as_deref(), None] {
                assert_eq!(
                    floor_after_packet(dir, &trust, bytes)
                        .unwrap()
                        .unwrap()
                        .0
                        .revoked,
                    withdrawn.revoked
                );
            }
            put(&a, now());
            let replayed = incoming_packet(dir).unwrap();
            finish_incoming(dir, &trust, |_| panic!("replay")).unwrap();
            assert_eq!(
                floor_after_packet(dir, &trust, replayed.as_deref())
                    .unwrap()
                    .unwrap()
                    .0
                    .sequence,
                3
            );
            assert_eq!(before(), Some(3));
            assert_eq!(first_sync(dir, &c), !installed);
            commit(dir, INCOMING, b"torn").unwrap();
            assert!(saved_heads(dir, &trust).is_err());
            assert!(reserve_incoming(dir).is_err());
        }

        let dir = &root.path().join("objects");
        commit(dir, "highest", &b).unwrap();
        commit(dir, FIRST_SYNC, &c).unwrap();
        commit(dir, "current", &a).unwrap();
        let (highest, old) = saved_heads(dir, &trust).unwrap();
        assert_eq!(highest.unwrap().0.revoked, withdrawn.revoked);
        assert!(!first_sync(dir, &c));
        // A non-replaceable current must not lose the previously verified
        // catalog. The caller still applies the latest revocations to it.
        fs::remove_file(dir.join(FIRST_SYNC)).unwrap();
        fs::remove_file(dir.join("current")).unwrap();
        fs::create_dir(dir.join("current")).unwrap();
        let latest = saved_floor(dir, &trust).unwrap().unwrap();
        assert_eq!(
            recover(dir, &trust, "macos-arm64", &latest, old)
                .unwrap()
                .head
                .sequence,
            1
        );
        assert!(dir.join("current").is_dir());
    }

    #[test]
    #[ignore = "requires the workspace distribution assembler and Node"]
    fn signed_distribution_v2_recovery_and_independent_views() {
        let root = tempfile::tempdir().unwrap();
        let cache = tempfile::tempdir().unwrap();
        let script = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/inference-distribution-v2.test.mjs");
        assert!(std::process::Command::new("node")
            .arg(script)
            .arg("--fixture")
            .arg(root.path())
            .status()
            .unwrap()
            .success());
        let load = |file| read(&root.path().join(file), HEAD_LIMIT).unwrap();
        let trust: Trust = decode(&load("trust.json")).unwrap();
        trust.check().unwrap();
        let target = "macos-arm64";
        let dir = &root.path().join("objects");
        let first = load("first-head");
        let second = load("channels/stable/head");
        let third = load("withdrawn-head");
        let restore = || -> Result<Snapshot> {
            let (highest, current) = saved_heads(dir, &trust)?;
            recover(dir, &trust, target, &highest.ok_or(BAD)?, current)
        };
        let a = Path::new("native/idletoken-ext_a");
        let b = Path::new("native/idletoken-ext_b");
        let c = Path::new("native/idletoken-ext_c");
        commit(dir, "current", &first).unwrap();
        assert!(
            restore().is_err(),
            "a missing floor cannot be inferred from current"
        );
        commit(dir, "highest", &first).unwrap();
        let before = restore().unwrap();
        let mut authority = BTreeSet::new();
        before.add_authority(&mut authority);
        assert_eq!(authority.len(), 4);
        assert!(authority.contains(before.id()));
        assert!(before
            .head
            .refs
            .values()
            .all(|r| authority.contains(&r.sha256)));
        let stable = before.index.stable_identities(a).unwrap();
        let installed = before.index.install_fixture(cache.path(), dir, a).unwrap();
        assert_eq!(installed.len(), 1);

        commit(dir, "highest", &second).unwrap();
        commit(dir, "current", b"truncated").unwrap();
        let update = Arc::new(restore().unwrap());
        assert_eq!(update.head.sequence, 2);
        assert_signed_planner_authority(update.clone(), "fixture-a", a);
        assert_signed_planner_authority(update.clone(), "fixture-c", c);
        assert_eq!(read(&dir.join("current"), HEAD_LIMIT).unwrap(), second);
        assert_eq!(before.manifests["fixture-a"], update.manifests["fixture-a"]);
        assert_eq!(update.index.stable_identities(a).unwrap(), stable);
        assert_ne!(
            before.index.identities(a).unwrap(),
            update.index.identities(a).unwrap()
        );
        assert_ne!(update.index.stable_identities(b).unwrap(), stable);
        let files = |key| local_package::files_for(&update.catalog, key);
        assert!(!files("fixture-a").is_empty());
        assert_eq!(files("fixture-a"), files("fixture-b"));
        assert!(update
            .index
            .install_fixture(cache.path(), dir, a)
            .unwrap()
            .is_empty());
        let (bpack, shared) = update.index.pack_digests(b).unwrap();
        assert!(shared.is_none());
        assert_eq!(
            update.index.install_fixture(cache.path(), dir, b).unwrap(),
            [bpack]
        );
        assert!(update
            .index
            .install_fixture(cache.path(), dir, a)
            .unwrap()
            .is_empty());
        let (cpack, clib) = update.index.pack_digests(c).unwrap();
        assert!(!cache.path().join(cpack).exists());
        assert!(!cache.path().join(clib.unwrap()).exists());

        commit(dir, "highest", &first).unwrap();
        assert!(
            restore().is_err(),
            "a lower floor must not authorize a replay"
        );
        commit(dir, "highest", &third).unwrap();
        let floor = verified_head(&third, &trust, None, None).unwrap();
        let missing = dir.join(&floor.refs["runtime"].sha256);
        let bytes = read(&missing, LIMIT).unwrap();
        fs::write(&missing, b"corrupt").unwrap();
        let carried = restore().unwrap();
        assert_eq!(carried.head.sequence, 2);
        assert!(!carried
            .index
            .identities(a)
            .unwrap()
            .is_disjoint(&floor.revoked));
        assert!(carried
            .index
            .identities(b)
            .unwrap()
            .is_disjoint(&floor.revoked));
        fs::write(&missing, bytes).unwrap();
        let safe = restore().unwrap();
        assert!(safe.index.identities(a).is_err());
        assert!(safe
            .index
            .install_fixture(cache.path(), dir, b)
            .unwrap()
            .is_empty());
        assert!(verified_head(&second, &trust, Some(&safe.head), None).is_err());

        let (before, safe) = (Arc::new(before), Arc::new(safe));
        let mut session = Session {
            active: Some(before.clone()),
            ..Session::default()
        };
        session.begin_job(before.id(), 7).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        session.job.as_mut().unwrap().cancel = Some(cancel.clone());
        let pin = Pin {
            key: "fixture-a".into(),
            cc: 0,
            ctx: 32768,
            files: local_package::files_for(&before.catalog, "fixture-a"),
            digests: before.index.identities(a).unwrap(),
        };
        session.bind(7, 1, pin.clone()).unwrap();
        session.queue(update.clone()).unwrap();
        session.activate(false);
        assert_eq!(generation(&session), before.id());
        session.release(7, 1).unwrap();
        session.activate(false);
        assert_eq!(
            generation(&session),
            before.id(),
            "attempt changes hold the same generation"
        );
        session.bind(7, 2, pin.clone()).unwrap();
        session.running = Some(pin);
        session.activate(true);
        let other = BTreeSet::from([update.index.program_digest(c).unwrap().to_owned()]);
        let (download, running) = session.withdraw(&other);
        assert!(download.is_none() && running.is_none() && !cancel.load(Ordering::Acquire));
        assert!(session.pending.is_none());
        assert!(session.queue(update).is_err());
        let (download, running) = session.withdraw(&safe.head.revoked);
        assert!(download.is_some() && running.is_some() && cancel.load(Ordering::Acquire));
        assert!(valid_pin(&session, "fixture-a", 0, 32768).is_err());
        session.queue(safe.clone()).unwrap();
        session.end(7).unwrap();
        session.activate(true);
        assert_eq!(generation(&session), before.id());
        session.activate(false);
        assert_eq!(generation(&session), safe.id());
        commit(dir, "highest", b"bad signature").unwrap();
        assert!(restore().is_err());
    }

    // The fixture only writes a public anchor, inert metadata and signatures.
    // It lives with private packaging tools and is not needed by public builds.
    #[test]
    #[ignore = "requires the workspace distribution assembler and Node"]
    fn signed_distribution() {
        let dir = tempfile::tempdir().unwrap();
        let script = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../enterprise/tests/distribution-fixture.mjs");
        assert!(std::process::Command::new("node")
            .arg(script)
            .arg(dir.path())
            .status()
            .unwrap()
            .success());
        let trust: Trust =
            decode(&read(&dir.path().join("trust.json"), HEAD_LIMIT).unwrap()).unwrap();
        trust.check().unwrap();
        let raw = read(&dir.path().join("channels/stable/head"), HEAD_LIMIT).unwrap();
        let head = verified_head(&raw, &trust, None, Some(now())).unwrap();
        let target = "macos-arm64";
        let objects = dir.path().join("objects");
        assert!(verified_head(&raw, &trust, None, Some(head.expires)).is_err());
        let mut newer = verified_head(&raw, &trust, None, None).unwrap();
        newer.sequence += 1;
        assert!(verified_head(&raw, &trust, Some(&newer), Some(now())).is_err());
        let mut tampered: Value = decode(&raw).unwrap();
        tampered["signature"] = json!("00".repeat(64));
        assert!(
            verified_head(&serde_json::to_vec(&tampered).unwrap(), &trust, None, None).is_err()
        );
        let path = objects.join(&head.refs["runtime"].sha256);
        let snap = materialize(&objects, trust.origin.clone(), head, target).unwrap();
        assert_eq!(snap.view["catalog"]["models"].as_object().unwrap().len(), 5);
        assert!(snap.view["catalog"]["models"]["trial"]
            .get("n_layers")
            .is_none());
        let expected: Value =
            decode(&read(&dir.path().join("check.json"), HEAD_LIMIT).unwrap()).unwrap();
        let identities = snap
            .index
            .identities(Path::new("native/idletoken-ext_site"))
            .unwrap();
        for k in ["runtime", "view", "program"] {
            assert!(
                identities.contains(expected[k].as_str().unwrap()),
                "missing {k} identity"
            );
        }
        assert_eq!(snap.manifests["trial-test"], expected["package"]);
        for k in ["runtime", "view", "program", "package", "asset"] {
            let mut withdrawn = verified_head(&raw, &trust, None, None).unwrap();
            withdrawn
                .revoked
                .insert(expected[k].as_str().unwrap().to_owned());
            assert!(materialize(&objects, trust.origin.clone(), withdrawn, target).is_err());
        }
        assert_eq!(
            local_package::files_for(&snap.catalog, "trial-test"),
            ["trial-v1.strata"]
        );
        assert!(snap.can_fetch());
        fs::write(path, b"{}").unwrap();
        assert!(materialize(&objects, trust.origin, snap.head, target).is_err());
    }
}
