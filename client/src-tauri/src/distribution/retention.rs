//! Evidence for *explicit* retirement of an obsolete program, never permission
//! to execute it. The host never removes installed versions. Absence, damage,
//! interrupted runs and unsupported filesystems all leave the cache intact.
use super::{
    commit, components, decode, hash, read, require, state, verified_head, Pin, Result, BAD,
    HEAD_LIMIT, IO, LIMIT,
};
use ring::hmac;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Mutex,
};

const FOLDER: &str = "retention-v1";
const KEY: &str = "ownership.bin";
const PROOF: &str = "proof.json";
const DOMAIN: &[u8] = b"IdleToken-retention-v1\n";

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Birth {
    target: String,
    pack: String,
    view: String,
    stamp: String,
    // Retain the exact signed bytes. The offline verifier must authenticate
    // the old manifest against an external public root before inspecting files.
    head: String,
}

struct Fresh {
    job: u64,
    pin: Pin,
    birth: Birth,
}

// The native review can renew the attempt number after installing a planner.
// Ownership stays bound to the same job and full pin, never a new selection.
static FRESH: Mutex<Option<Fresh>> = Mutex::new(None);

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Stop {
    binding: String,
    service: String,
    profile: String,
    catalog: String,
    used: bool,
    restarted: bool,
    birth: Birth,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Chain {
    history: Option<String>,
    stops: Vec<Stop>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    schema: u8,
    body: String,
    mac: String,
}

fn seal(chain: &Chain, key: &hmac::Key) -> Result<Vec<u8>> {
    let body = serde_json::to_string(chain).map_err(|_| BAD)?;
    let message = [DOMAIN, body.as_bytes()].concat();
    let tag = hmac::sign(key, &message);
    let mac = tag.as_ref().iter().map(|b| format!("{b:02x}")).collect();
    serde_json::to_vec(&Envelope {
        schema: 1,
        body,
        mac,
    })
    .map_err(|_| BAD.into())
}

fn unseal(raw: &[u8], key: &hmac::Key) -> Result<Chain> {
    let envelope: Envelope = decode(raw)?;
    require(envelope.schema == 1)?;
    hmac::verify(
        key,
        &[DOMAIN, envelope.body.as_bytes()].concat(),
        &super::unhex::<32>(&envelope.mac)?,
    )
    .map_err(|_| BAD)?;
    let chain: Chain = decode(envelope.body.as_bytes())?;
    require(chain.stops.len() <= 3)?;
    Ok(chain)
}

fn private(path: &Path, dir: bool) -> Result<fs::Metadata> {
    let m = fs::symlink_metadata(path).map_err(|_| IO)?;
    require(
        !crate::weights::metadata_is_link(&m)
            && crate::weights::owned_by_user(&m)
            && if dir { m.is_dir() } else { m.is_file() },
    )?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        require(m.mode() & 0o077 == 0)?;
    }
    Ok(m)
}

fn private_bytes(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let m = private(path, false)?;
    #[cfg(unix)]
    require(std::os::unix::fs::MetadataExt::nlink(&m) == 1)?;
    require(m.len() > 0)?;
    read(path, limit)
}

#[cfg(unix)]
fn stamp(cache: &Path, pack: &str, view: &str, files: &[&str]) -> Result<String> {
    use std::os::unix::fs::MetadataExt;
    let object = cache.join(pack);
    let runnable = cache.join(format!("run-{view}"));
    let mut rows = String::new();
    let identity =
        |m: &fs::Metadata| format!("{}:{}:{}:{}", m.dev(), m.ino(), m.ctime(), m.ctime_nsec());
    for path in [&object, &runnable] {
        rows.push_str(&format!("{}\n", identity(&private(path, true)?)));
    }
    for file in files {
        let one = private(&object.join(file), false)?;
        let two = private(&runnable.join(file), false)?;
        require(one.nlink() == 2 && two.nlink() == 2 && identity(&one) == identity(&two))?;
        rows.push_str(&format!("{file}:{}\n", identity(&one)));
    }
    Ok(hash(rows))
}

// No substitute based on size, path or mtime on systems where these
// identifiers are unavailable. The read-only inventory still works there.
#[cfg(not(unix))]
fn stamp(_: &Path, _: &str, _: &str, _: &[&str]) -> Result<String> {
    Err(BAD.into())
}

pub(crate) fn installed(
    cache: &Path,
    target: &str,
    catalog: &str,
    pack: &str,
    files: &[&str],
) -> Result<()> {
    let view = hash(pack.as_bytes());
    let (job, pin, active) = {
        let s = state();
        let active = s.active.clone().ok_or(BAD)?;
        let pin = s.pin.as_ref().ok_or(BAD)?;
        require(
            s.allowed()
                && active.id() == catalog
                && active.can_fetch()
                && pin.digests.contains(pack)
                && pin.digests.contains(&view)
                && pin.digests.is_disjoint(&s.revoked),
        )?;
        let job = s.job.as_ref().ok_or(BAD)?;
        (job.id, pin.clone(), active)
    };
    let trust = super::anchor()?.ok_or(BAD)?;
    require(
        super::absent(&active.root.join(super::INCOMING))
            && super::absent(&active.root.join(super::FIRST_SYNC)),
    )?;
    let raw = private_bytes(&active.root.join("current"), HEAD_LIMIT)?;
    require(raw == private_bytes(&active.root.join("highest"), HEAD_LIMIT)?)?;
    let signed = verified_head(&raw, &trust, None, Some(super::now()))?;
    require(signed.id == catalog && components::private_dir(cache))?;
    let birth = Birth {
        target: target.into(),
        pack: pack.into(),
        stamp: stamp(cache, pack, &view, files)?,
        view,
        head: String::from_utf8(raw).map_err(|_| BAD)?,
    };
    *FRESH.lock().map_err(|_| IO)? = Some(Fresh { job, pin, birth });
    Ok(())
}

pub(super) struct Visit {
    dir: PathBuf,
    key: hmac::Key,
    chain: Chain,
    open: Vec<u8>,
}

impl Visit {
    // Already under the installation lock. Consume any previous clean exit
    // before starting the next visit. A crash leaves an empty, sealed chain.
    pub(super) fn begin(parent: &Path) -> Result<Self> {
        require(cfg!(unix) && components::private_dir(parent))?;
        *FRESH.lock().map_err(|_| IO)? = None;
        let dir = parent.join(FOLDER);
        let created = match fs::symlink_metadata(&dir) {
            Ok(_) => false,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let mut builder = fs::DirBuilder::new();
                #[cfg(unix)]
                std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
                builder.create(&dir).map_err(|_| IO)?;
                let mut bytes = [0u8; 32];
                getrandom::getrandom(&mut bytes).map_err(|_| IO)?;
                commit(&dir, KEY, &bytes)?;
                true
            }
            Err(_) => return Err(IO.into()),
        };
        private(&dir, true)?;
        let material = private_bytes(&dir.join(KEY), 32)?;
        require(material.len() == 32)?;
        let key = hmac::Key::new(hmac::HMAC_SHA256, &material);
        let chain = if created {
            Chain::default()
        } else {
            let old = unseal(&private_bytes(&dir.join(PROOF), LIMIT)?, &key)?;
            if old.history.as_ref().is_some_and(|digest| {
                private_bytes(&parent.join("history.json"), LIMIT).is_ok_and(|b| &hash(b) == digest)
            }) {
                old
            } else {
                Chain::default()
            }
        };
        let open = seal(&Chain::default(), &key)?;
        commit(&dir, PROOF, &open)?;
        Ok(Self {
            dir,
            key,
            chain,
            open,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(
        self,
        job: u64,
        pin: &Pin,
        catalog: &str,
        binding: &str,
        service: String,
        used: bool,
        journal: &[u8],
    ) -> Result<()> {
        let birth = FRESH
            .lock()
            .map_err(|_| IO)?
            .take()
            .filter(|f| f.job == job && f.pin == *pin)
            .map(|f| f.birth);
        self.record(pin, catalog, binding, service, used, journal, birth)
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        mut self,
        pin: &Pin,
        catalog: &str,
        binding: &str,
        service: String,
        used: bool,
        journal: &[u8],
        birth: Option<Birth>,
    ) -> Result<()> {
        let matches = |b: &Birth| pin.digests.contains(&b.pack) && pin.digests.contains(&b.view);
        let stops = &mut self.chain.stops;
        if stops.last().is_some_and(|old| old.service != service) {
            stops.clear();
        }
        if let Some(last) = stops.last_mut().filter(|old| old.binding == binding) {
            require(
                birth.is_none()
                    && last.profile == pin.key
                    && last.catalog == catalog
                    && matches(&last.birth),
            )?;
            last.restarted |= last.used && used;
            last.used |= used;
        } else {
            let birth = birth.filter(matches).ok_or(BAD)?;
            require(
                stops
                    .iter()
                    .all(|s| s.birth.pack != birth.pack && s.binding != binding),
            )?;
            stops.push(Stop {
                binding: binding.into(),
                service,
                profile: pin.key.clone(),
                catalog: catalog.into(),
                used,
                restarted: false,
                birth,
            });
            if stops.len() > 3 {
                stops.remove(0);
            }
        }
        let parent = self.dir.parent().ok_or(BAD)?;
        require(private_bytes(&parent.join("history.json"), LIMIT)? == journal)?;
        require(private_bytes(&self.dir.join(PROOF), LIMIT)? == self.open)?;
        self.chain.history = Some(hash(journal));
        commit(&self.dir, PROOF, &seal(&self.chain, &self.key)?)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn pin(name: &str) -> Pin {
        let pack = hash(name);
        Pin {
            key: name.into(),
            cc: 0,
            ctx: 32768,
            files: vec!["weight".into()],
            digests: BTreeSet::from([hash(&pack), pack]),
        }
    }
    fn birth(name: &str) -> Birth {
        Birth {
            target: "macos-arm64".into(),
            pack: hash(name),
            view: hash(hash(name)),
            stamp: hash("inode"),
            head: "opaque".into(),
        }
    }
    fn stop(dir: &Path, name: &str, fresh: bool, used: bool, service: &str) {
        let visit = Visit::begin(dir).unwrap();
        let record = format!("{name}:{used}");
        commit(dir, "history.json", record.as_bytes()).unwrap();
        visit
            .record(
                &pin(name),
                &hash(name),
                &hash(name),
                hash(service),
                used,
                record.as_bytes(),
                fresh.then(|| birth(name)),
            )
            .unwrap();
    }
    fn inspect(dir: &Path) -> Chain {
        let file = dir.join(FOLDER);
        let key = private_bytes(&file.join(KEY), 32).unwrap();
        let key = hmac::Key::new(hmac::HMAC_SHA256, &key);
        unseal(&private_bytes(&file.join(PROOF), LIMIT).unwrap(), &key).unwrap()
    }

    #[test]
    fn only_same_service_real_use_followed_by_a_normal_restart_counts() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        for name in ["a", "b", "c"] {
            stop(dir, name, true, false, "one");
        }
        stop(dir, "c", false, false, "one");
        assert!(!inspect(dir).stops[2].restarted);
        stop(dir, "c", false, true, "one");
        assert!(!inspect(dir).stops[2].restarted);
        stop(dir, "c", false, true, "one");
        let proven = inspect(dir);
        assert!(proven.stops[2].restarted);
        assert_eq!(proven.stops[0].profile, "a");
        stop(dir, "d", true, true, "other");
        assert_eq!(inspect(dir).stops.len(), 1);
        drop(Visit::begin(dir).unwrap());
        assert!(inspect(dir).stops.is_empty());
        let visit = Visit::begin(dir).unwrap();
        assert!(
            visit
                .record(
                    &pin("d"),
                    &hash("d"),
                    &hash("d"),
                    hash("other"),
                    true,
                    b"d:true",
                    None
                )
                .is_err(),
            "a cache hit cannot recreate lost ownership"
        );
    }

    #[test]
    fn altered_history_or_ownership_is_never_adopted() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        stop(dir, "a", true, true, "one");
        commit(dir, "history.json", b"other").unwrap();
        assert!(Visit::begin(dir).unwrap().chain.stops.is_empty());
        let root = dir.join(FOLDER);
        let mut proof: Envelope =
            decode(&private_bytes(&root.join(PROOF), LIMIT).unwrap()).unwrap();
        proof.body.push(' ');
        let tampered = serde_json::to_vec(&proof).unwrap();
        commit(&root, PROOF, &tampered).unwrap();
        assert!(Visit::begin(dir).is_err());
        assert_eq!(private_bytes(&root.join(PROOF), LIMIT).unwrap(), tampered);
    }

    #[test]
    fn exact_file_identity_and_two_links_are_required() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = tmp.path();
        let pack = hash("a");
        let view = hash(&pack);
        let program = cache.join(&pack);
        let runnable = cache.join(format!("run-{view}"));
        components::create_private(&program).unwrap();
        components::create_private(&runnable).unwrap();
        commit(&program, "file", b"payload").unwrap();
        let file = program.join("file");
        fs::hard_link(&file, runnable.join("file")).unwrap();
        let original = stamp(cache, &pack, &view, &["file"]).unwrap();
        fs::hard_link(&file, cache.join("extra")).unwrap();
        assert!(stamp(cache, &pack, &view, &["file"]).is_err());
        commit(&program, "file", b"payload").unwrap();
        assert!(stamp(cache, &pack, &view, &["file"]).is_err());
        fs::remove_file(runnable.join("file")).unwrap();
        fs::hard_link(&file, runnable.join("file")).unwrap();
        assert_ne!(stamp(cache, &pack, &view, &["file"]).unwrap(), original);
    }

    #[test]
    #[ignore = "requires private offline maintenance tools, Node and Python 3.11+"]
    fn signed_distribution_retirement_requires_all_three_locks_and_rebuild_media() {
        use crate::distribution::{installation::exclusive, materialize, Trust};
        use serde_json::{json, Value};
        use std::process::Command;
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let app = root.join("app");
        let cache = app.join("inference-v1");
        let state = app.join("installation-v1");
        let channel = app.join("distribution-v1/public-stable");
        for path in [&cache, &state, &channel] {
            components::create_private(path).unwrap();
        }
        for path in [&state, &channel] {
            commit(path, "installation.lock", b"lock").unwrap();
        }
        commit(&state, "coordinator.lock", b"").unwrap();
        let tools = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts");
        assert!(Command::new("node")
            .arg(tools.join("inference-distribution-v2.test.mjs"))
            .arg("--retention")
            .arg(root)
            .status()
            .unwrap()
            .success());
        let trust_file = root.join("trust.json");
        let trust: Trust = decode(&fs::read(&trust_file).unwrap()).unwrap();
        let target = "macos-arm64";
        let mut recent = Value::Null;
        let mut prior = Value::Null;
        let mut first_pack = String::new();
        for (i, name) in ["a", "b", "c", "c"].into_iter().enumerate() {
            let visit = Visit::begin(&state).unwrap();
            let raw = fs::read(root.join(format!("head-{name}"))).unwrap();
            let head = verified_head(&raw, &trust, None, Some(super::super::now())).unwrap();
            for r in head.refs.values() {
                commit(
                    &channel,
                    &r.sha256,
                    &fs::read(root.join("objects").join(&r.sha256)).unwrap(),
                )
                .unwrap();
            }
            for pointer in ["highest", "current"] {
                commit(&channel, pointer, &raw).unwrap();
            }
            let snapshot = materialize(&channel, trust.origin.clone(), head, target).unwrap();
            let profile = format!("fixture-{name}");
            let executable = format!("native/idletoken-ext_{name}");
            let binary = Path::new(&executable);
            let mut digests = snapshot.index.identities(binary).unwrap();
            snapshot.add_authority(&mut digests);
            digests.insert(snapshot.manifests[&profile].clone());
            let pin = Pin {
                key: profile.clone(),
                cc: 0,
                ctx: 32768,
                files: vec!["fixture.strata".into()],
                digests,
            };
            let writes = snapshot
                .index
                .install_fixture(&cache, &root.join("objects"), binary)
                .unwrap();
            let birth = if i < 3 {
                assert_eq!(writes.len(), 1);
                let pack = writes[0].clone();
                if i == 0 {
                    first_pack = pack.clone();
                }
                let view = hash(&pack);
                let stamp = stamp(
                    &cache,
                    &pack,
                    &view,
                    &[&executable, "adapter/serve_local.py", "adapter/LICENSE"],
                )
                .unwrap();
                Some(Birth {
                    target: target.into(),
                    pack,
                    view,
                    stamp,
                    head: String::from_utf8(raw).unwrap(),
                })
            } else {
                assert!(writes.is_empty());
                None
            };
            let binding = hash(name);
            if i < 3 {
                prior = recent;
            }
            recent = json!({"binding":binding,"pin":pin,"catalog":snapshot.id(),
                "model":snapshot.view["catalog"]["models"]["qwen"]["id"],
                "configuration":{"quant":"Q4"},"applicationUsed":true});
            let body = json!({"lastGood":recent, "previousGood":prior, "failed":{}}).to_string();
            let journal = json!({"schema":1,"body":body,"sha256":hash(&body)}).to_string();
            commit(&state, "history.json", journal.as_bytes()).unwrap();
            visit
                .record(
                    &pin,
                    snapshot.id(),
                    &binding,
                    hash("service"),
                    true,
                    journal.as_bytes(),
                    birth,
                )
                .unwrap();
        }
        let archive = root.join(format!("IdleToken-{target}-{first_pack}.gz"));
        let run = |apply: Option<&str>| {
            let python = if Path::new("/opt/homebrew/bin/python3").is_file() {
                "/opt/homebrew/bin/python3"
            } else {
                "python3"
            };
            let mut cmd = Command::new(python);
            cmd.args(["-I", "-B"])
                .arg(tools.join("retire-inference-cache.py"))
                .arg(&app)
                .arg("--trust")
                .arg(&trust_file)
                .arg("--archive")
                .arg(&archive);
            if let Some(digest) = apply {
                cmd.arg("--apply").arg(digest);
            }
            cmd.output().unwrap()
        };
        let bytes = fs::read(&archive).unwrap();
        let journal = fs::read(state.join("history.json")).unwrap();
        let preflight = run(None);
        assert!(
            preflight.status.success(),
            "{}",
            String::from_utf8_lossy(&preflight.stderr)
        );
        let report: Value = decode(&preflight.stdout).unwrap();
        assert_eq!(report["applied"], false);
        assert_eq!(report["pack"], first_pack);
        let token = report["reviewSha256"].as_str().unwrap();
        assert!(!run(Some(&hash("stale"))).status.success());
        for dir in [&state, &channel] {
            let _guard = exclusive(dir).unwrap();
            assert!(!run(Some(token)).status.success());
        }
        let lock = fs::File::open(state.join("coordinator.lock")).unwrap();
        let guard = crate::weights::lock::FileLock::acquire(lock).unwrap();
        assert!(!run(Some(token)).status.success());
        drop(guard);
        commit(&state, "coordinator.lock", b"unexpected").unwrap();
        assert!(!run(Some(token)).status.success());
        commit(&state, "coordinator.lock", b"").unwrap();
        let current = fs::read(channel.join("current")).unwrap();
        for name in [super::super::INCOMING, super::super::FIRST_SYNC] {
            commit(&channel, name, &current).unwrap();
            assert!(!run(Some(token)).status.success());
            assert_eq!(fs::read(channel.join(name)).unwrap(), current);
            fs::remove_file(channel.join(name)).unwrap();
        }
        commit(&channel, "current", &fs::read(root.join("head-b")).unwrap()).unwrap();
        assert!(!run(Some(token)).status.success());
        commit(&channel, "current", &current).unwrap();
        let header = fs::read(channel.join("highest")).unwrap();
        commit(&channel, "highest", b"unauthenticated").unwrap();
        assert!(!run(Some(token)).status.success());
        commit(&channel, "highest", &header).unwrap();
        fs::write(&archive, vec![0; bytes.len()]).unwrap();
        assert!(!run(Some(token)).status.success());
        fs::write(&archive, &bytes).unwrap();
        let note = cache.join("unrecognized");
        fs::write(&note, b"keep").unwrap();
        assert!(!run(Some(token)).status.success());
        assert_eq!(fs::read(&note).unwrap(), b"keep");
        fs::rename(&note, root.join("test-note")).unwrap();
        let part = cache.join(format!("{first_pack}.part"));
        fs::write(&part, b"resume").unwrap();
        assert!(!run(Some(token)).status.success());
        assert_eq!(fs::read(&part).unwrap(), b"resume");
        fs::rename(&part, root.join("test-prefix")).unwrap();
        assert_eq!(fs::read_dir(&cache).unwrap().count(), 6);
        let applied = run(Some(token));
        assert!(
            applied.status.success(),
            "{}",
            String::from_utf8_lossy(&applied.stderr)
        );
        assert!(
            !cache.join(&first_pack).exists()
                && !cache.join(format!("run-{}", hash(&first_pack))).exists()
        );
        assert_eq!(fs::read_dir(&cache).unwrap().count(), 4);
        assert_eq!(fs::read(&archive).unwrap(), bytes);
        assert_eq!(fs::read(state.join("history.json")).unwrap(), journal);
        assert!(!run(Some(token)).status.success());
    }
}
