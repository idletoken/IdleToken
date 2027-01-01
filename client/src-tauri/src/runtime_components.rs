//! Content-addressed runtime packs. Only the bundled or independently signed
//! index can authorize bytes or paths. The webview never supplies a URL,
//! command, download directory, archive member, or hash.
use crate::{setup, weights};
use flate2::bufread::GzDecoder;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{self, BufRead, BufReader, Read, Write},
    path::{Component, Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        OnceLock,
    },
    time::{Duration, Instant},
};
use tauri::{AppHandle, Manager};

pub(crate) const INDEX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/components.json"));
const ORIGIN: &str = "https://github.com/idletoken/IdleToken/releases/download";
const INVALID: &str = "COMPONENT_INDEX_INVALID";
const CACHE: &str = "COMPONENT_CACHE_ERROR";
const UNSAFE_DIR: &str = "COMPONENT_CACHE_UNSAFE";
const HASH: &str = "COMPONENT_HASH_MISMATCH";
const CHANGED: &str = "COMPONENT_CHANGED";
const NETWORK: &str = "COMPONENT_DOWNLOAD_FAILED";
const UNAVAILABLE: &str = "COMPONENT_UNAVAILABLE";
const DISK: &str = "COMPONENT_DISK_SPACE";
const JOB: &str = "local-components";
type Result<T> = std::result::Result<T, String>;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct Index {
    #[serde(skip)]
    hash: String,
    schema: u32,
    target: String,
    version: String,
    lock_sha256: String,
    packs: BTreeMap<String, Pack>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pack {
    sha256: String,
    bytes: u64,
    #[serde(deserialize_with = "Deserialize::deserialize")]
    shared: Option<String>,
    files: Vec<Member>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Member {
    path: String,
    bytes: u64,
    sha256: String,
    executable: bool,
}

fn sha(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

// Driver libraries belong to the device, never to an adapter or a common
// dependency. Apply the same rule as the release packer to the entire index.
fn driver_library(path: &str) -> bool {
    let leaf = path
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    matches!(leaf.as_str(), "nvcuda.dll" | "nvcuda64.dll" | "libcuda.so")
        || leaf.starts_with("libcuda.so.")
}

fn common_pack(name: &str, pack: &Pack) -> bool {
    let Some(suffix) = name.strip_prefix("common_") else {
        return false;
    };
    if !(1..=40).contains(&suffix.len())
        || !suffix.as_bytes()[0].is_ascii_lowercase()
        || !suffix
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        || pack.shared.is_some()
    {
        return false;
    }
    let mut license = false;
    let mut library = false;
    for member in &pack.files {
        let Some((folder, leaf)) = member.path.split_once('/') else {
            return false;
        };
        if folder != name
            || member.executable
            || leaf.is_empty()
            || !matches!(leaf.as_bytes()[0], b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_')
            || !leaf
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
        {
            return false;
        }
        let so = leaf.rsplit_once(".so").is_some_and(|(_, tail)| {
            tail.is_empty()
                || tail.strip_prefix('.').is_some_and(|versions| {
                    versions
                        .split('.')
                        .all(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                })
        });
        if leaf == "LICENSE" {
            license = member.bytes > 0;
        } else if so || leaf.ends_with(".dylib") || leaf.ends_with(".dll") {
            library |= member.bytes > 0;
        } else if !leaf.ends_with(".txt") && !leaf.ends_with(".md") {
            return false;
        }
    }
    library && license
}

impl Index {
    #[cfg(test)]
    pub(crate) fn install_fixture(
        &self,
        cache: &Path,
        objects: &Path,
        binary: &Path,
    ) -> Result<Vec<String>> {
        let plan = Plan::resolve(self, cache.into(), binary)?;
        let calls = std::cell::RefCell::new(Vec::new());
        let cost = plan.inspect(cache);
        plan.install(
            cost.remaining,
            cost.restart,
            &AtomicBool::new(false),
            &|_| {},
            |p, dst, _| {
                calls.borrow_mut().push(p.sha256.clone());
                fs::copy(objects.join(&p.sha256), dst).map_err(|_| CACHE)?;
                Ok(())
            },
        )?;
        plan.verified().ok_or(HASH)?;
        Ok(calls.into_inner())
    }

    fn checked(raw: &[u8], target: &str) -> Result<Self> {
        Self::checked_for(
            raw,
            target,
            env!("CARGO_PKG_VERSION"),
            &format!(
                "{:x}",
                Sha256::digest(include_bytes!("../../local-engine/runtime.lock.json"))
            ),
        )
    }

    pub(crate) fn distributed(
        raw: &[u8],
        target: &str,
        version: &str,
        lock: &str,
        revoked: &BTreeSet<String>,
    ) -> Result<Self> {
        let data = Self::checked_for(raw, target, version, lock)?;
        if data.revoked(revoked) {
            return Err(INVALID.into());
        }
        Ok(data)
    }
    fn view_ids(&self, name: &str, program: &Pack) -> [String; 2] {
        let mut hash = Sha256::new();
        if let Some(lib) = program
            .shared
            .as_ref()
            .and_then(|name| self.packs.get(name))
        {
            hash.update(lib.sha256.as_bytes());
        }
        hash.update(program.sha256.as_bytes());
        let view = format!("{:x}", hash.finalize());
        let runtime = format!(
            "{:x}",
            Sha256::digest(format!("{}.{name}.{view}", self.hash))
        );
        [view, runtime]
    }
    /// Resolve the exact executable from the same index as the verified pack.
    pub(crate) fn program_digest(&self, binary: &Path) -> Result<&str> {
        let plan = Plan::resolve(self, PathBuf::new(), binary)?;
        let binary = binary.strip_prefix(".").unwrap_or(binary);
        plan.packs
            .last()
            .ok_or(INVALID)?
            .files
            .iter()
            .find(|m| m.executable && Path::new(&m.path) == binary)
            .map(|m| m.sha256.as_str())
            .ok_or_else(|| INVALID.into())
    }

    pub(crate) fn identities(&self, binary: &Path) -> Result<BTreeSet<String>> {
        self.collect_identities(binary, true)
    }

    /// Failure and success keys bind only the selected program and its
    /// dependencies. A new index adding another GPU must not reset that history.
    /// Authorization always uses identities(), including the signed index.
    pub(crate) fn stable_identities(&self, binary: &Path) -> Result<BTreeSet<String>> {
        self.collect_identities(binary, false)
    }

    pub(crate) fn pack_digests(&self, binary: &Path) -> Result<(String, Option<String>)> {
        let plan = Plan::resolve(self, PathBuf::new(), binary)?;
        let program = plan.packs.last().ok_or(INVALID)?;
        let shared = program
            .shared
            .as_ref()
            .map(|name| self.packs[name].sha256.clone());
        Ok((program.sha256.clone(), shared))
    }

    fn collect_identities(&self, binary: &Path, include_index: bool) -> Result<BTreeSet<String>> {
        let plan = Plan::resolve(self, PathBuf::new(), binary)?;
        let program = plan.packs.last().ok_or(INVALID)?;
        let (name, p) = self
            .packs
            .iter()
            .find(|(_, p)| p.sha256 == program.sha256)
            .ok_or(INVALID)?;
        let [view, runtime] = self.view_ids(name, p);
        let mut ids = BTreeSet::from([view]);
        if include_index {
            ids.extend([self.hash.clone(), runtime]);
        }
        for p in plan.packs {
            ids.insert(p.sha256.clone());
            ids.extend(p.files.iter().map(|m| m.sha256.clone()));
        }
        Ok(ids)
    }
    pub(crate) fn revoked(&self, revoked: &BTreeSet<String>) -> bool {
        revoked.contains(&self.hash)
            || self.packs.iter().any(|(name, p)| {
                revoked.contains(&p.sha256)
                    || self.view_ids(name, p).iter().any(|id| revoked.contains(id))
                    || p.files.iter().any(|f| revoked.contains(&f.sha256))
            })
    }
    pub(crate) fn supports(&self, name: &str, program: &str, shared: Option<&str>) -> bool {
        self.packs.get(name).is_some_and(|p| {
            p.shared.as_deref() == shared
                && ["adapter/serve_local.py", "adapter/LICENSE"]
                    .iter()
                    .all(|x| {
                        p.files
                            .iter()
                            .any(|f| f.path == *x && !f.executable && f.bytes > 0)
                    })
                && p.files.iter().any(|f| {
                    f.executable
                        && f.sha256 == program
                        && f.path
                            == format!(
                                "native/idletoken-{name}{}",
                                if self.target.starts_with("windows-") {
                                    ".exe"
                                } else {
                                    ""
                                }
                            )
                })
        })
    }
    fn checked_for(raw: &[u8], target: &str, version: &str, lock: &str) -> Result<Self> {
        let mut index: Self = serde_json::from_slice(raw).map_err(|_| INVALID)?;
        index.hash = format!("{:x}", Sha256::digest(raw));
        if index.schema != 1
            || index.target != target
            || index.version != version
            || index.lock_sha256 != lock
            || index.packs.is_empty()
            || index.packs.len() > 512
        {
            return Err(INVALID.into());
        }
        let mut seen = BTreeSet::new();
        let mut programs = BTreeSet::new();
        for (name, pack) in &index.packs {
            if !sha(&pack.sha256)
                || !(1..2_147_483_648).contains(&pack.bytes)
                || pack.files.is_empty()
                || pack.files.len() > 8192
                || !crate::local_package::identifier(name)
                || !seen.insert(&pack.sha256)
                || (name.starts_with("common_") && !common_pack(name, pack))
                || (name.starts_with("ext_") && !pack.files.iter().any(|f| f.executable))
                || pack.files.iter().filter(|f| f.executable).count() > 1
                || pack.shared.as_ref().is_some_and(|shared| {
                    !index.packs.get(shared).is_some_and(|s| {
                        s.shared.is_none() && !s.files.iter().any(|f| f.executable)
                    })
                })
            {
                return Err(INVALID.into());
            }
            let mut names = BTreeSet::new();
            for member in &pack.files {
                if !sha(&member.sha256)
                    || (member.executable
                        && (member.bytes == 0
                            || !programs.insert(member.path.to_ascii_lowercase())))
                    || driver_library(&member.path)
                    || (name.starts_with("ext_")
                        && !member.executable
                        && !member.path.starts_with("adapter/"))
                    || member.bytes > 2_147_483_648
                    || member.path.contains(['\\', ':', '\0'])
                    || member.path.len() > 512
                    || member.path.chars().any(char::is_control)
                    || member
                        .path
                        .split('/')
                        .any(|s| s.is_empty() || weights::reserved_component(s))
                    || !Path::new(&member.path)
                        .components()
                        .all(|c| matches!(c, Component::Normal(_)))
                    || !names.insert(member.path.to_ascii_lowercase())
                {
                    return Err(INVALID.into());
                }
            }
        }
        Ok(index)
    }
}

pub(crate) fn index() -> Result<&'static Index> {
    static DATA: OnceLock<Result<Index>> = OnceLock::new();
    DATA.get_or_init(|| Index::checked(INDEX, &crate::local_package::runtime_target()))
        .as_ref()
        .map_err(Clone::clone)
}

pub(crate) fn private_dir(dir: &Path) -> bool {
    fs::symlink_metadata(dir).is_ok_and(|m| {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if m.mode() & 0o022 != 0 {
                return false;
            }
        }
        m.is_dir() && !weights::metadata_is_link(&m) && weights::owned_by_user(&m)
    })
}

pub(crate) fn create_private(dir: &Path) -> Result<()> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.recursive(true).create(dir).map_err(|_| CACHE)?;
    if !private_dir(dir) {
        return Err(UNSAFE_DIR.into());
    }
    Ok(())
}

fn staging_dir(parent: &Path) -> Result<tempfile::TempDir> {
    let mut builder = tempfile::Builder::new();
    builder.prefix("install-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(fs::Permissions::from_mode(0o700));
    }
    builder.tempdir_in(parent).map_err(|_| CACHE.to_string())
}

// On Ubuntu, the webview or an earlier installation can create the app's
// data directory with umask 0002 before the first component check. Repair
// only this parent, never an existing pack, executable, or model directory.
#[cfg(target_os = "linux")]
fn secure_app_parent(parent: &Path) -> Result<()> {
    use std::os::unix::{
        fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
        io::AsRawFd,
    };
    let dir = match File::options()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(parent)
    {
        Ok(dir) => dir,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) if matches!(e.raw_os_error(), Some(libc::ENOTDIR | libc::ELOOP)) => {
            return Err(UNSAFE_DIR.into());
        }
        Err(_) => return Err(CACHE.into()),
    };
    let meta = dir.metadata().map_err(|_| CACHE)?;
    if meta.mode() & 0o022 == 0 {
        return Ok(());
    }
    // SAFETY: getegid has no parameters or memory preconditions.
    if meta.mode() & 0o7777 != 0o775
        || !weights::owned_by_user(&meta)
        || meta.gid() != unsafe { libc::getegid() }
    {
        return Err(UNSAFE_DIR.into());
    }
    // chmod would also change a custom ACL mask. Leave managed folders
    // untouched. Both inspection and chmod use the same no-follow handle.
    for name in [c"system.posix_acl_access", c"system.posix_acl_default"] {
        // SAFETY: dir stays open, name is NUL-terminated, and a zero-length
        // request only queries the attribute's size.
        let size =
            unsafe { libc::fgetxattr(dir.as_raw_fd(), name.as_ptr(), std::ptr::null_mut(), 0) };
        if size >= 0
            || !matches!(
                io::Error::last_os_error().raw_os_error(),
                Some(libc::ENODATA | libc::ENOTSUP)
            )
        {
            return Err(UNSAFE_DIR.into());
        }
    }
    dir.set_permissions(fs::Permissions::from_mode(0o755))
        .map_err(|_| CACHE.into())
}

fn storage_at(parent: &Path) -> Result<PathBuf> {
    #[cfg(target_os = "linux")]
    secure_app_parent(parent)?;
    create_private(parent)?;
    let root = parent.join("inference-v1");
    create_private(&root)?;
    Ok(root)
}

pub(crate) fn storage(app: &AppHandle) -> Result<PathBuf> {
    let parent = app.path().app_local_data_dir().map_err(|_| CACHE)?;
    storage_at(&parent)
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        return Err("COMPONENT_CANCELLED".into());
    }
    Ok(())
}

fn regular(path: &Path) -> Option<fs::Metadata> {
    fs::symlink_metadata(path)
        .ok()
        .filter(|m| m.is_file() && weights::owned_by_user(m) && !weights::metadata_is_link(m))
}

fn transfer_size(path: &Path) -> Result<u64> {
    let md = match fs::symlink_metadata(path) {
        Ok(meta)
            if meta.is_file()
                && weights::owned_by_user(&meta)
                && !weights::metadata_is_link(&meta) =>
        {
            meta
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        _ => return Err(CACHE.into()),
    };
    #[cfg(unix)]
    if std::os::unix::fs::MetadataExt::nlink(&md) != 1 {
        return Err(CACHE.into());
    }
    Ok(md.len())
}

fn transfer_stamp(path: &Path, pack: &Pack) -> Result<weights::WeightFingerprint> {
    if transfer_size(path)? != pack.bytes {
        return Err(CACHE.into());
    }
    weights::weight_fingerprint(path).map_err(|_| CACHE.into())
}

fn remove_transfer(path: &Path, pack: &Pack, stamp: &weights::WeightFingerprint) -> Result<()> {
    // The compression and expansion steps can be long. Never unlink a file
    // substituted at the same name while a previous copy was being verified.
    if &transfer_stamp(path, pack)? != stamp {
        return Err(CACHE.into());
    }
    fs::remove_file(path).map_err(|_| CACHE.into())
}

fn valid_member(base: &Path, entry: &Member, cancel: &AtomicBool) -> bool {
    let path = base.join(&entry.path);
    let Some(md) = regular(&path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = md.permissions().mode();
        if mode & 0o022 != 0 || (entry.executable && mode & 0o100 == 0) {
            return false;
        }
    }
    md.len() == entry.bytes
        && weights::stable_file_sha256(&path, JOB, cancel, &|_| {})
            .is_ok_and(|digest| digest == entry.sha256)
}

// No extra DLL, Python module, bytecode or symlink may enter the search path.
// Walk only directories specified by the compiled layout.
fn valid_tree(base: &Path, packs: &[&Pack], cancel: &AtomicBool) -> bool {
    let mut directories = BTreeSet::from([base.to_path_buf()]);
    let mut members = BTreeMap::new();
    for entry in packs.iter().flat_map(|p| &p.files) {
        let path = base.join(&entry.path);
        for parent in path.ancestors().skip(1).take_while(|p| *p != base) {
            directories.insert(parent.to_path_buf());
        }
        if members.insert(path, entry).is_some() {
            return false;
        }
    }
    for folder in &directories {
        if !private_dir(folder) {
            return false;
        }
        let Ok(items) = fs::read_dir(folder) else {
            return false;
        };
        for item in items {
            let Ok(item) = item else { return false };
            let path = item.path();
            if !directories.contains(&path) && !members.contains_key(&path) {
                return false;
            }
        }
    }
    members.values().all(|f| valid_member(base, f, cancel))
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Status {
    pub ready: bool,
    pub remaining: u64,
    pub restart: u64,
    pub installed_bytes: u64,
    pub required_bytes: u64,
    pub available: Option<u64>,
    pub same_model_volume: Option<bool>,
    pub same_temp_volume: Option<bool>,
}

pub(crate) struct Plan<'a> {
    cache: PathBuf,
    target: &'a str,
    origin: Option<(&'a str, &'a str)>,
    packs: Vec<&'a Pack>,
    root: PathBuf,
}

pub(crate) fn plan<'a>(
    app: &AppHandle,
    binary: &Path,
    snapshot: Option<&'a crate::distribution::Snapshot>,
) -> Result<Plan<'a>> {
    let data = match snapshot {
        Some(s) => &s.index,
        None => index()?,
    };
    crate::distribution::check_components(&data.identities(binary)?)?;
    if let Some(s) = snapshot {
        let mut plan = Plan::resolve(&s.index, storage(app)?, binary)?;
        plan.origin = Some((&s.origin, s.id()));
        Ok(plan)
    } else {
        Plan::resolve(index()?, storage(app)?, binary)
    }
}

impl<'a> Plan<'a> {
    fn resolve(index: &'a Index, cache: PathBuf, binary: &Path) -> Result<Self> {
        let binary = binary.strip_prefix(".").unwrap_or(binary);
        let mut matching = index.packs.values().filter(|p| {
            p.files
                .iter()
                .any(|f| f.executable && Path::new(&f.path) == binary)
        });
        let engine = matching.next().ok_or(INVALID)?;
        if matching.next().is_some() {
            return Err(INVALID.into());
        }
        let mut packs = Vec::new();
        if let Some(name) = &engine.shared {
            let library = index.packs.get(name).ok_or(INVALID)?;
            if library.shared.is_some() || library.files.iter().any(|f| f.executable) {
                return Err(INVALID.into());
            }
            packs.push(library);
        }
        packs.push(engine);
        let mut paths = BTreeSet::new();
        if packs
            .iter()
            .flat_map(|p| &p.files)
            .any(|m| !paths.insert(m.path.to_ascii_lowercase()))
            || paths.iter().any(|path| {
                path.match_indices('/')
                    .any(|(i, _)| paths.contains(&path[..i]))
            })
        {
            return Err(INVALID.into());
        }
        let mut key = Sha256::new();
        for pack in &packs {
            key.update(pack.sha256.as_bytes());
        }
        let root = cache.join(format!("run-{:x}", key.finalize()));
        Ok(Self {
            cache,
            target: &index.target,
            origin: None,
            packs,
            root,
        })
    }

    // The program and dependency hashes both participate in the runnable
    // view's identity. A previous version may keep running during an upgrade.
    pub(crate) fn verified(&self) -> Option<PathBuf> {
        valid_tree(&self.root, &self.packs, &AtomicBool::new(false)).then(|| self.root.clone())
    }

    // Report the transfer budget from the exact verification that authorized
    // the planner. This snapshot never authorizes execution or installation.
    pub(crate) fn verified_for_plan(&self, model: &Path) -> Option<(PathBuf, Status)> {
        self.verified()
            .map(|root| (root, self.estimate(&[], model, true)))
    }

    fn part(&self, pack: &Pack) -> PathBuf {
        self.cache.join(format!("{}.part", pack.sha256))
    }

    fn partial(&self, pack: &Pack) -> u64 {
        regular(&self.part(pack))
            .map(|m| m.len())
            .filter(|n| *n <= pack.bytes)
            .unwrap_or(0)
    }

    // The client may have crashed after publishing a pack but before
    // unlinking its compressed transfer. Never touch an incomplete prefix,
    // a foreign archive or a view that an earlier generation may still use.
    fn cleanup_transfer(&self, pack: &Pack, cancel: &AtomicBool) {
        let path = self.part(pack);
        let Ok(stamp) = transfer_stamp(&path, pack) else {
            return;
        };
        if !valid_tree(&self.cache.join(&pack.sha256), &[pack], cancel) {
            return;
        }
        if weights::stable_file_sha256(&path, JOB, cancel, &|_| {})
            .is_ok_and(|hash| hash == pack.sha256)
            && !cancel.load(Ordering::Acquire)
        {
            let _ = remove_transfer(&path, pack, &stamp);
        }
    }

    fn missing(&self, cancel: &AtomicBool) -> Vec<&'a Pack> {
        self.packs
            .iter()
            .copied()
            .filter(|p| !valid_tree(&self.cache.join(&p.sha256), &[*p], cancel))
            .collect()
    }

    fn estimate(&self, missing: &[&Pack], model: &Path, ready: bool) -> Status {
        let mut s = Status {
            ready,
            remaining: 0,
            restart: 0,
            installed_bytes: 0,
            required_bytes: 0,
            available: setup::volume_space(&self.cache).ok(),
            same_model_volume: setup::same_volume(&self.cache, model),
            same_temp_volume: setup::same_volume(&self.cache, &std::env::temp_dir()),
        };
        for p in missing {
            let partial = self.partial(p);
            let remaining = p.bytes - partial;
            s.remaining += remaining;
            s.restart += p.bytes;
            // A Range resume first copies the existing prefix into a fresh
            // private file. After replacement only the suffix is extra.
            if remaining != 0 {
                // On the last retry the new private copy can briefly coexist
                // with an almost complete prefix from the preceding request.
                let retry_peak = (p.bytes - 1) * 2 - partial;
                s.required_bytes = s.required_bytes.max(s.installed_bytes + retry_peak);
            }
            s.installed_bytes += p.files.iter().map(|f| f.bytes).sum::<u64>();
            // One compressed file and its verified expansion coexist. Each
            // completed download is removed before starting the next.
            s.required_bytes = s.required_bytes.max(s.installed_bytes + remaining);
        }
        s
    }

    pub(crate) fn inspect(&self, model: &Path) -> Status {
        let cancel = AtomicBool::new(false);
        self.inspect_with(model, &cancel).expect("no cancellation")
    }

    pub(crate) fn inspect_with(&self, model: &Path, cancel: &AtomicBool) -> Result<Status> {
        check_cancel(cancel)?;
        let ready = valid_tree(&self.root, &self.packs, cancel);
        check_cancel(cancel)?;
        let missing = if ready {
            Vec::new()
        } else {
            self.missing(cancel)
        };
        check_cancel(cancel)?;
        Ok(self.estimate(&missing, model, ready))
    }

    pub(crate) fn prepare_with(
        &self,
        status: &Status,
        cancel: &AtomicBool,
        emit: &dyn Fn(Value),
    ) -> Result<()> {
        let authorized = || {
            crate::distribution::check_packs(
                self.origin.map(|(_, id)| id),
                self.packs.iter().map(|pack| pack.sha256.as_str()),
            )
        };
        authorized()?;
        // Register only a new, standalone signed extension fetched from
        // byte zero. A cache hit, resume, repair, shared pack, bundled
        // program or pre-existing view can never acquire this ownership.
        let absent = |path: &Path| matches!(fs::symlink_metadata(path), Err(e) if e.kind() == io::ErrorKind::NotFound);
        let candidate = self.origin.and_then(|(_, id)| {
            let [pack] = self.packs.as_slice() else {
                return None;
            };
            (cfg!(unix)
                && !status.ready
                && status.remaining == pack.bytes
                && pack.shared.is_none()
                && pack
                    .files
                    .iter()
                    .any(|f| f.executable && f.path.starts_with("native/idletoken-ext_"))
                && absent(&self.root)
                && absent(&self.cache.join(&pack.sha256))
                && absent(&self.part(pack))
                && index().is_ok_and(|i| i.packs.values().all(|p| p.sha256 != pack.sha256)))
            .then_some((id, *pack))
        });
        let fetched = std::cell::Cell::new(false);
        self.install_checked(
            status,
            cancel,
            emit,
            crate::distribution::component_allowed,
            crate::distribution::reject_component,
            |pack, part, prefix, progress| {
                crate::distribution::ensure_fetch()?;
                fetched.set(prefix == 0);
                let (url, redirects) = match self.origin {
                    Some((origin, _)) => (
                        format!("{origin}/distribution/v1/objects/{}", pack.sha256),
                        reqwest::redirect::Policy::none(),
                    ),
                    None => (
                        format!(
                            "{ORIGIN}/runtime-v{}/IdleToken-{}-{}.gz",
                            env!("CARGO_PKG_VERSION"),
                            self.target,
                            pack.sha256
                        ),
                        reqwest::redirect::Policy::limited(10),
                    ),
                };
                let mut headers = reqwest::header::HeaderMap::new();
                if let Some((_, id)) = self.origin {
                    headers.insert("x-distribution", id.parse().map_err(|_| INVALID)?);
                }
                let client = reqwest::Client::builder()
                    .default_headers(headers)
                    .redirect(redirects)
                    .https_only(true)
                    .connect_timeout(Duration::from_secs(20))
                    .user_agent(concat!("IdleToken/", env!("CARGO_PKG_VERSION")))
                    .build()
                    .map_err(|_| NETWORK)?;
                let mut cursor = prefix;
                for attempt in 0..=2 {
                    check_cancel(cancel)?;
                    authorized()?;
                    crate::distribution::ensure_fetch()?;
                    if transfer_size(part)? != cursor {
                        return Err(CACHE.into());
                    }
                    if cursor == pack.bytes {
                        // A connection can end just after the last byte. The
                        // signed size and digest still have to match below.
                        return Ok(());
                    }
                    let expanded = pack.files.iter().map(|f| f.bytes).sum::<u64>();
                    let needed = cursor.max(pack.bytes - cursor + expanded);
                    if !setup::volume_space(&self.cache).is_ok_and(|n| n >= needed) {
                        return Err(DISK.into());
                    }
                    crate::distribution::claim_component(&pack.sha256)?;
                    let result = download(&client, &url, pack, part, &mut cursor, cancel, progress);
                    check_cancel(cancel)?;
                    if attempt == 2 || result.as_ref().err().map(String::as_str) != Some(NETWORK) {
                        return result;
                    }
                    for _ in 0..(2 << attempt) {
                        check_cancel(cancel)?;
                        std::thread::sleep(Duration::from_millis(100));
                    }
                }
                Err(NETWORK.into())
            },
        )?;
        authorized()?;
        if let Some((id, pack)) =
            candidate.filter(|_| fetched.get() && !cancel.load(Ordering::Acquire))
        {
            let paths: Vec<_> = pack.files.iter().map(|f| f.path.as_str()).collect();
            let _ = crate::distribution::retention::installed(
                &self.cache,
                self.target,
                id,
                &pack.sha256,
                &paths,
            );
        }
        Ok(())
    }

    #[cfg(test)]
    fn install(
        &self,
        remaining: u64,
        restart: u64,
        cancel: &AtomicBool,
        emit: &dyn Fn(Value),
        fetch: impl Fn(&Pack, &Path, &dyn Fn(Value)) -> Result<()>,
    ) -> Result<()> {
        let mut status = self.inspect(&self.cache);
        status.remaining = remaining;
        status.restart = restart;
        self.install_checked(
            &status,
            cancel,
            emit,
            |_| Ok(()),
            |_| {},
            |pack, part, _, progress| fetch(pack, part, progress),
        )
    }

    fn install_checked(
        &self,
        approved: &Status,
        cancel: &AtomicBool,
        emit: &dyn Fn(Value),
        allowed: impl Fn(&str) -> Result<()>,
        reject: impl Fn(&str),
        fetch: impl Fn(&Pack, &Path, u64, &dyn Fn(Value)) -> Result<()>,
    ) -> Result<()> {
        check_cancel(cancel)?;
        if valid_tree(&self.root, &self.packs, cancel) {
            for pack in &self.packs {
                self.cleanup_transfer(pack, cancel);
            }
            check_cancel(cancel)?;
            return Ok(());
        }
        let missing = self.missing(cancel);
        for pack in &self.packs {
            if !missing.iter().any(|m| m.sha256 == pack.sha256) {
                self.cleanup_transfer(pack, cancel);
            }
        }
        check_cancel(cancel)?;
        let state = self.estimate(&missing, &self.cache, false);
        if state.remaining > approved.remaining
            || state.restart > approved.restart
            || state.required_bytes > approved.required_bytes
            || state.installed_bytes > approved.installed_bytes
        {
            return Err(CHANGED.into());
        }
        if state.required_bytes != 0 && !state.available.is_some_and(|n| n >= state.required_bytes)
        {
            return Err(DISK.into());
        }
        // Count every cached prefix, including one belonging to a later pack.
        // Do not charge more bytes when a prefix disappeared during inspection.
        let mut base = state.restart - state.remaining;
        let mut budget = state.remaining;
        let mut pending = missing.into_iter();
        while let Some(pack) = pending.next() {
            check_cancel(cancel)?;
            allowed(&pack.sha256)?;
            let part = self.part(pack);
            let have = transfer_size(&part)?;
            let prefix = if have > pack.bytes {
                quarantine(&part)?;
                0
            } else {
                have
            };
            budget = budget.checked_sub(pack.bytes - prefix).ok_or(CHANGED)?;
            base = base.checked_sub(prefix).ok_or(CHANGED)?;
            let progress = |mut event: Value| {
                if !cancel.load(Ordering::Acquire) {
                    let have = if event["phase"] == "verifying" {
                        pack.bytes
                    } else {
                        event["have"].as_u64().unwrap_or(0).min(pack.bytes)
                    };
                    event["have"] = json!(base + have);
                    event["total"] = json!(state.restart);
                    emit(event);
                }
            };
            if prefix != pack.bytes {
                if let Err(reason) = fetch(pack, &part, prefix, &progress) {
                    if reason == HASH || reason == UNAVAILABLE || reason == CACHE {
                        reject(&pack.sha256);
                    }
                    return Err(reason);
                }
            }
            check_cancel(cancel)?;
            let stamp = transfer_stamp(&part, pack)?;
            let digest = weights::stable_file_sha256(&part, JOB, cancel, &progress);
            check_cancel(cancel)?;
            let digest = digest.map_err(|_| HASH)?;
            if transfer_stamp(&part, pack)? != stamp {
                return Err(CACHE.into());
            }
            if digest != pack.sha256 {
                quarantine(&part)?;
                // A damaged old prefix needs a new disk and transfer budget.
                // Never replay a bad fresh download under this exception.
                if prefix == 0 {
                    reject(&pack.sha256);
                    return Err(HASH.into());
                }
                // Multiple old completed prefixes can have been damaged
                // together. Quarantine them all before the one allowed replan.
                for other in pending {
                    let path = self.part(other);
                    if transfer_size(&path)? == other.bytes {
                        let result = weights::stable_file_sha256(&path, JOB, cancel, &|_| {});
                        check_cancel(cancel)?;
                        if result.map_err(|_| HASH)? != other.sha256 {
                            quarantine(&path)?;
                        }
                    }
                }
                return Err(CHANGED.into());
            }
            let expanded = pack.files.iter().map(|f| f.bytes).sum::<u64>();
            if !setup::volume_space(&self.cache).is_ok_and(|n| n >= expanded) {
                return Err(DISK.into());
            }
            let staging = staging_dir(&self.cache)?;
            if let Err(reason) = expand(&part, pack, staging.path(), cancel) {
                if reason == HASH {
                    reject(&pack.sha256);
                }
                return Err(reason);
            }
            check_cancel(cancel)?;
            if transfer_stamp(&part, pack)? != stamp {
                return Err(CACHE.into());
            }
            publish(staging, &self.cache.join(&pack.sha256))?;
            remove_transfer(&part, pack, &stamp)?;
            progress(
                json!({"id": JOB, "kind":"progress", "phase":"verifying", "have": pack.bytes}),
            );
            base += pack.bytes;
        }
        // All links are between private folders on the same local volume.
        // Each view has exactly one executable and its library generation,
        // preserving DLL, CUDA, Metal and profile paths without copying bytes.
        let staging = staging_dir(&self.cache)?;
        for pack in &self.packs {
            let source = self.cache.join(&pack.sha256);
            for member in &pack.files {
                check_cancel(cancel)?;
                let path = staging.path().join(&member.path);
                create_private(path.parent().ok_or(CACHE)?)?;
                fs::hard_link(source.join(&member.path), path).map_err(|_| CACHE)?;
            }
        }
        if !valid_tree(staging.path(), &self.packs, cancel) {
            check_cancel(cancel)?;
            return Err(HASH.into());
        }
        check_cancel(cancel)?;
        publish(staging, &self.root)
    }
}

fn quarantine(to: &Path) -> Result<()> {
    let dir = tempfile::Builder::new()
        .prefix("invalid-")
        .tempdir_in(to.parent().ok_or(CACHE)?)
        .map_err(|_| CACHE)?;
    fs::rename(to, dir.path().join("old")).map_err(|_| CACHE)?;
    let _ = dir.keep();
    Ok(())
}

fn publish(staging: tempfile::TempDir, to: &Path) -> Result<()> {
    if let Ok(md) = fs::symlink_metadata(to) {
        if !md.is_dir() || weights::metadata_is_link(&md) || !weights::owned_by_user(&md) {
            return Err(CACHE.into());
        }
        // Preserve unexpected contents without making them runnable.
        quarantine(to)?;
    }
    fs::rename(staging.path(), to).map_err(|_| CACHE.to_string())
}

fn expand(path: &Path, pack: &Pack, dir: &Path, cancel: &AtomicBool) -> Result<()> {
    let mut data = GzDecoder::new(BufReader::new(File::open(path).map_err(|_| CACHE)?));
    let mut buffer = vec![0u8; 1 << 20];
    for entry in &pack.files {
        let target = dir.join(&entry.path);
        create_private(target.parent().ok_or(CACHE)?)?;
        let mut out = File::options()
            .create_new(true)
            .write(true)
            .open(&target)
            .map_err(|_| CACHE)?;
        let mut h = Sha256::new();
        let mut left = entry.bytes;
        while left > 0 {
            check_cancel(cancel)?;
            let n = data
                .read(&mut buffer[..left.min(1 << 20) as usize])
                .map_err(|_| HASH)?;
            if n == 0 {
                return Err(HASH.into());
            }
            h.update(&buffer[..n]);
            out.write_all(&buffer[..n]).map_err(|_| CACHE)?;
            left -= n as u64;
        }
        if format!("{:x}", h.finalize()) != entry.sha256 {
            return Err(HASH.into());
        }
        out.sync_all().map_err(|_| CACHE)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            out.set_permissions(fs::Permissions::from_mode(if entry.executable {
                0o700
            } else {
                0o600
            }))
            .map_err(|_| CACHE)?;
        }
    }
    if data.read(&mut buffer[..1]).map_err(|_| HASH)? != 0
        || !data.into_inner().fill_buf().map_err(|_| HASH)?.is_empty()
    {
        return Err(HASH.into());
    }
    Ok(())
}

fn download(
    client: &reqwest::Client,
    url: &str,
    pack: &Pack,
    path: &Path,
    cursor: &mut u64,
    cancel: &AtomicBool,
    emit: &dyn Fn(Value),
) -> Result<()> {
    let have = transfer_size(path)?;
    if have != *cursor || have >= pack.bytes {
        return Err(CACHE.into());
    }
    let mut request = client.get(url).header("Accept-Encoding", "identity");
    if have > 0 {
        request = request.header("Range", format!("bytes={have}-"));
    }
    let mut response = weights::transfer_io(cancel, request.send()).map_err(|_| NETWORK)?;
    if response
        .headers()
        .get_all(reqwest::header::CONTENT_ENCODING)
        .iter()
        .any(|value| !value.as_bytes().eq_ignore_ascii_case(b"identity"))
    {
        return Err(UNAVAILABLE.into());
    }
    let mut pos = match response.status().as_u16() {
        408 | 429 | 500..=599 => return Err(NETWORK.into()),
        200 if have == 0
            && !response
                .headers()
                .contains_key(reqwest::header::CONTENT_RANGE)
            && response.content_length().map_or(true, |n| n == pack.bytes) =>
        {
            0
        }
        206 if weights::response_range(response.headers(), response.content_length())
            == Some((have, pack.bytes - 1, pack.bytes)) =>
        {
            have
        }
        _ => return Err(UNAVAILABLE.into()),
    };
    // Never open a pre-existing, user-writable filename for writing. Resume
    // from a private copy, so even a substituted hard link cannot be modified.
    let mut fresh =
        tempfile::NamedTempFile::new_in(path.parent().ok_or(CACHE)?).map_err(|_| CACHE)?;
    if pos > 0 {
        let mut src = File::open(path).map_err(|_| CACHE)?;
        let mut left = pos;
        while left > 0 {
            check_cancel(cancel)?;
            let n =
                io::copy(&mut (&mut src).take(left.min(4 << 20)), &mut fresh).map_err(|_| CACHE)?;
            if n == 0 {
                return Err(CACHE.into());
            }
            left -= n;
        }
    }
    if transfer_size(path)? != have {
        return Err(CACHE.into());
    }
    let mut out = fresh.persist(path).map_err(|_| CACHE)?;
    let mut last = Instant::now();
    let progress = |done| {
        emit(json!({"id": JOB, "kind":"progress", "phase":"downloading",
                                     "have":done, "total":pack.bytes}))
    };
    progress(pos);
    while let Some(chunk) = weights::transfer_io(cancel, response.chunk()).map_err(|_| NETWORK)? {
        check_cancel(cancel)?;
        if chunk.len() as u64 > pack.bytes - pos {
            return Err(UNAVAILABLE.into());
        }
        out.write_all(&chunk).map_err(|_| CACHE)?;
        pos += chunk.len() as u64;
        *cursor = pos;
        if last.elapsed() >= Duration::from_millis(250) {
            progress(pos);
            last = Instant::now();
        }
    }
    out.sync_all().map_err(|_| CACHE)?;
    if pos != pack.bytes {
        return Err(NETWORK.into());
    }
    progress(pos);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{write::GzEncoder, Compression};
    use std::cell::RefCell;

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_app_parent_upgrades_only_the_legacy_mode() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let temp = tempfile::tempdir().unwrap();
        let app = temp.path().join("ai.idletoken.client");
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o7777;
        let set = |p: &Path, m| fs::set_permissions(p, fs::Permissions::from_mode(m)).unwrap();
        fs::create_dir(&app).unwrap();
        set(&app, 0o775);
        let cache = storage_at(&app).unwrap();
        assert_eq!((mode(&app), mode(&cache)), (0o755, 0o700));
        assert_eq!(storage_at(&app).unwrap(), cache);
        set(&cache, 0o775);
        assert_eq!(storage_at(&app).unwrap_err(), UNSAFE_DIR);
        assert_eq!(mode(&cache), 0o775);
        set(&app, 0o777);
        assert_eq!(storage_at(&app).unwrap_err(), UNSAFE_DIR);
        assert_eq!(mode(&app), 0o777);
        set(&app, 0o775);
        let link = temp.path().join("link");
        symlink(&app, &link).unwrap();
        assert_eq!(storage_at(&link).unwrap_err(), UNSAFE_DIR);
        assert_eq!(mode(&app), 0o775);
        let fresh = temp.path().join("fresh");
        assert!(storage_at(&fresh).is_ok());
        assert_eq!(mode(&fresh), 0o700);
    }

    fn fixture() -> (Index, BTreeMap<String, Vec<u8>>) {
        let mut packs = BTreeMap::new();
        let mut blobs = BTreeMap::new();
        for (name, path) in [
            ("cuda", "native/lib"),
            ("flash", "native/idletoken-flash"),
            ("muse", "native/idletoken-muse"),
        ] {
            let content = name.as_bytes();
            let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
            encoder.write_all(content).unwrap();
            let blob = encoder.finish().unwrap();
            let hash = format!("{:x}", Sha256::digest(&blob));
            let exe = name != "cuda";
            packs.insert(
                name.into(),
                Pack {
                    sha256: hash.clone(),
                    bytes: blob.len() as u64,
                    shared: exe.then(|| "cuda".into()),
                    files: vec![Member {
                        path: path.into(),
                        bytes: content.len() as u64,
                        executable: exe,
                        sha256: format!("{:x}", Sha256::digest(content)),
                    }],
                },
            );
            blobs.insert(hash, blob);
        }
        (
            Index {
                hash: String::new(),
                schema: 1,
                target: "test".into(),
                version: "test".into(),
                lock_sha256: String::new(),
                packs,
            },
            blobs,
        )
    }

    #[test]
    fn index_requires_unique_program_paths_explicit_dependencies_and_no_driver_libraries() {
        let pack = |name: &str, path: &str| {
            json!({
                "bytes":42,"sha256":format!("{:x}", Sha256::digest(name.as_bytes())),
                "shared":null,
                "files":[{"path":path,"bytes":1,"sha256":"a".repeat(64),"executable":true}]
            })
        };
        let base = json!({
            "schema":1,"version":"test","target":"linux-x64","lockSha256":"lock",
            "packs":{
                "ext_a":pack("a","native/idletoken-ext_a"),
                "ext_b":pack("b","native/idletoken-ext_b")
            }
        });
        let parse = |data: &Value| {
            Index::checked_for(data.to_string().as_bytes(), "linux-x64", "test", "lock")
        };
        assert!(parse(&base).is_ok());
        let mut absent = base.clone();
        absent["packs"]["ext_a"]
            .as_object_mut()
            .unwrap()
            .remove("shared");
        assert!(parse(&absent).is_err());
        let mut collision = base.clone();
        collision["packs"]["ext_b"]["files"][0]["path"] = json!("native/IDLETOKEN-EXT_A");
        assert!(parse(&collision).is_err());
        for file in [
            "libcuda.so",
            "libcuda.so.1",
            "NvCuDa.DLL",
            "nvcuda64.dll",
            "nul.dll",
            "LPT9/demo",
            "PRN .json",
            "COM\u{b2}.so",
            "run?.exe",
            "aux",
        ] {
            let mut changed = base.clone();
            changed["packs"]["ext_a"]["files"].as_array_mut().unwrap().push(json!({
                "path":format!("adapter/{file}"),"bytes":1,"sha256":"b".repeat(64),"executable":false
            }));
            assert!(parse(&changed).is_err());
        }
    }

    #[test]
    fn selection_reuses_verified_dependencies_and_rejects_cache_tampering() {
        let (index, blobs) = fixture();
        let tmp = tempfile::tempdir().unwrap();
        let plan = |name: &str| Plan::resolve(&index, tmp.path().into(), Path::new(name)).unwrap();
        let first = plan("./native/idletoken-flash");
        let second = plan("native/idletoken-muse");
        let calls = RefCell::new(Vec::new());
        let cancel = AtomicBool::new(false);
        let fetch = |p: &Pack, path: &Path, _: &dyn Fn(Value)| {
            calls.borrow_mut().push(p.sha256.clone());
            fs::write(path, &blobs[&p.sha256]).unwrap();
            Ok(())
        };
        let initial = first.inspect(tmp.path());
        assert!(!initial.ready);
        assert_eq!(initial.installed_bytes, 9);
        assert_eq!(initial.same_model_volume, Some(true));
        assert!(first.install(0, 0, &cancel, &|_| {}, fetch).is_err());
        assert!(calls.borrow().is_empty());
        first
            .install(initial.remaining, initial.restart, &cancel, &|_| {}, fetch)
            .unwrap();
        let (root, status) = first.verified_for_plan(tmp.path()).unwrap();
        assert!(status.ready);
        assert_eq!(status.remaining, 0);
        assert_eq!(status.required_bytes, 0);
        assert!(!root.join("native/idletoken-muse").exists());
        assert_eq!(first.inspect(tmp.path()).remaining, 0);
        let stale = first.part(&index.packs["flash"]);
        let prefix = first.part(&index.packs["cuda"]);
        fs::write(&stale, &blobs[&index.packs["flash"].sha256]).unwrap();
        fs::write(&prefix, b"keep").unwrap();
        first
            .install(0, 0, &cancel, &|_| {}, |_, _, _| panic!("offline hit"))
            .unwrap();
        assert!(!stale.exists());
        assert_eq!(fs::read(&prefix).unwrap(), b"keep");
        let next = second.inspect(tmp.path());
        assert_eq!(next.remaining, index.packs["muse"].bytes);
        assert_eq!(next.installed_bytes, 4);
        second
            .install(next.remaining, next.restart, &cancel, &|_| {}, fetch)
            .unwrap();
        assert_eq!(calls.borrow().len(), 3);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(
                fs::metadata(root.join("native/lib")).unwrap().ino(),
                fs::metadata(second.verified().unwrap().join("native/lib"))
                    .unwrap()
                    .ino()
            );
        }
        fs::write(root.join("native/injected.dll"), b"unexpected").unwrap();
        assert!(first.verified().is_none());
        assert!(first.verified_for_plan(tmp.path()).is_none());
        first
            .install(0, 0, &cancel, &|_| {}, |_, _, _| {
                panic!("reuse pinned packs")
            })
            .unwrap();
        fs::write(root.join("native/idletoken-flash"), b"wrong").unwrap();
        assert!(first.verified().is_none());
        assert_eq!(
            first.inspect(tmp.path()).remaining,
            index.packs["flash"].bytes
        );
        assert!(second.verified().is_some());
        let repair = first.inspect(tmp.path());
        assert_eq!(
            first.install(0, 0, &cancel, &|_| {}, fetch).unwrap_err(),
            CHANGED
        );
        assert_eq!(calls.borrow().len(), 3);
        first
            .install(repair.remaining, repair.restart, &cancel, &|_| {}, fetch)
            .unwrap();
        assert_eq!(&calls.borrow()[3..], &[index.packs["flash"].sha256.clone()]);
        assert_eq!(
            fs::read(first.verified().unwrap().join("native/idletoken-flash")).unwrap(),
            b"flash"
        );
        assert!(second.verified().is_some());
        // Corrupting a shared inode invalidates both views. Repairing one
        // copy of the common pack lets both views be rebuilt without a
        // second download, without changing either executable.
        fs::write(root.join("native/lib"), b"oops").unwrap();
        assert!(first.verified().is_none() && second.verified().is_none());
        fs::write(&prefix, &blobs[&index.packs["cuda"].sha256][..4]).unwrap();
        let repair = second.inspect(tmp.path());
        assert_eq!(repair.remaining, index.packs["cuda"].bytes - 4);
        second
            .install(repair.remaining, repair.restart, &cancel, &|_| {}, fetch)
            .unwrap();
        assert_eq!(&calls.borrow()[4..], &[index.packs["cuda"].sha256.clone()]);
        assert!(!first.inspect(tmp.path()).ready);
        first
            .install(0, 0, &cancel, &|_| {}, |_, _, _| {
                panic!("use the repaired shared pack")
            })
            .unwrap();
        assert!(first.verified().is_some() && second.verified().is_some());
        assert!(Plan::resolve(&index, tmp.path().into(), Path::new("../native/lib")).is_err());
    }

    #[test]
    fn a10_cleanup_only_unlinks_the_same_verified_redundant_transfer() {
        let (index, blobs) = fixture();
        let tmp = tempfile::tempdir().unwrap();
        let resolve = |name| Plan::resolve(&index, tmp.path().into(), Path::new(name)).unwrap();
        let previous = resolve("native/idletoken-flash");
        let current = resolve("native/idletoken-muse");
        let cancel = AtomicBool::new(false);
        for plan in [&previous, &current] {
            let budget = plan.inspect(tmp.path());
            plan.install(
                budget.remaining,
                budget.restart,
                &cancel,
                &|_| {},
                |pack, path, _| {
                    fs::write(path, &blobs[&pack.sha256]).unwrap();
                    Ok(())
                },
            )
            .unwrap();
        }
        let program = &index.packs["muse"];
        let part = current.part(program);
        let shared = &index.packs["cuda"];
        let archived = previous.part(&index.packs["flash"]);
        let unknown = tmp.path().join("install-user-owned");
        fs::write(&unknown, b"keep").unwrap();
        fs::write(&archived, &blobs[&index.packs["flash"].sha256]).unwrap();
        fs::write(&part, &blobs[&program.sha256]).unwrap();
        let stamp = transfer_stamp(&part, program).unwrap();
        fs::rename(&part, tmp.path().join("retained")).unwrap();
        let replacement = vec![42; program.bytes as usize];
        fs::write(&part, &replacement).unwrap();
        fs::File::options()
            .write(true)
            .open(&part)
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH + Duration::from_secs(1))
            .unwrap();
        assert!(remove_transfer(&part, program, &stamp).is_err());
        current.cleanup_transfer(program, &cancel);
        assert_eq!(fs::read(&part).unwrap(), replacement);
        let good = current.part(shared);
        fs::write(&good, &blobs[&shared.sha256]).unwrap();
        current.cleanup_transfer(shared, &AtomicBool::new(true));
        assert!(good.exists());
        #[cfg(unix)]
        {
            let linked = tmp.path().join("reserved");
            fs::hard_link(&good, &linked).unwrap();
            current.cleanup_transfer(shared, &cancel);
            assert!(linked.exists() && good.exists());
            fs::remove_file(linked).unwrap();
        }
        current
            .install(0, 0, &cancel, &|_| {}, |_, _, _| {
                panic!("already installed")
            })
            .unwrap();
        assert!(!good.exists());
        assert!(archived.exists() && part.exists());
        assert_eq!(fs::read(&unknown).unwrap(), b"keep");
        assert!(previous.verified().is_some() && current.verified().is_some());
    }

    #[test]
    fn damaged_saved_archive_requires_a_new_budget_and_preserves_old_bytes() {
        let (index, blobs) = fixture();
        let dependency = &index.packs["cuda"];
        let program = &index.packs["flash"];
        let cancel = AtomicBool::new(false);
        for prefix in [5, dependency.bytes] {
            let temp = tempfile::tempdir().unwrap();
            let plan = Plan::resolve(
                &index,
                temp.path().into(),
                Path::new("native/idletoken-flash"),
            )
            .unwrap();
            let mut stale = blobs[&dependency.sha256].clone();
            stale[0] ^= 1;
            fs::write(plan.part(dependency), &stale[..prefix as usize]).unwrap();
            fs::write(plan.part(program), &blobs[&program.sha256]).unwrap();
            let prior = plan.inspect(temp.path());
            assert_eq!(prior.remaining, dependency.bytes - prefix);
            let resume = |pack: &Pack, part: &Path, _: &dyn Fn(Value)| {
                assert_eq!(pack.sha256, dependency.sha256);
                assert!(prefix < pack.bytes);
                let mut file = File::options().append(true).open(part).unwrap();
                file.write_all(&blobs[&pack.sha256][prefix as usize..])
                    .unwrap();
                Ok(())
            };
            assert_eq!(
                plan.install(prior.remaining, prior.restart, &cancel, &|_| {}, resume)
                    .unwrap_err(),
                CHANGED
            );
            assert!(!plan.part(dependency).exists() && plan.verified().is_none());
            assert!(fs::read_dir(temp.path()).unwrap().flatten().any(|d| {
                d.file_name().to_string_lossy().starts_with("invalid-")
                    && fs::read(d.path().join("old")).is_ok_and(|bytes| bytes == stale)
            }));
            let no_fetch =
                |_: &Pack, _: &Path, _: &dyn Fn(Value)| -> Result<()> { panic!("no grant") };
            assert_eq!(
                plan.install(prior.remaining, prior.restart, &cancel, &|_| {}, no_fetch)
                    .unwrap_err(),
                CHANGED
            );
            let revised = plan.inspect(temp.path());
            assert_eq!(revised.remaining, dependency.bytes);
            let previous = RefCell::new(program.bytes);
            let progress = |event: Value| {
                let have = event["have"].as_u64().unwrap();
                assert!(have >= *previous.borrow());
                *previous.borrow_mut() = have;
            };
            plan.install(
                revised.remaining,
                revised.restart,
                &cancel,
                &progress,
                |pack, part, emit| {
                    assert_eq!(pack.sha256, dependency.sha256);
                    emit(json!({"phase":"downloading", "have":1}));
                    fs::write(part, &blobs[&pack.sha256]).unwrap();
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(previous.into_inner(), revised.restart);
            assert!(plan.verified().is_some());
        }
    }

    #[test]
    fn install_reports_aggregate_progress_and_rejects_trailing_or_incomplete_gzip() {
        let (index, blobs) = fixture();
        let temp = tempfile::tempdir().unwrap();
        let plan = Plan::resolve(
            &index,
            temp.path().into(),
            Path::new("native/idletoken-flash"),
        )
        .unwrap();
        let status = plan.inspect(temp.path());
        let cancel = AtomicBool::new(false);
        let events = RefCell::new(Vec::new());
        let collect = |event: Value| {
            assert_eq!(event["total"], status.restart);
            events.borrow_mut().push(event["have"].as_u64().unwrap());
        };
        plan.install(
            status.remaining,
            status.restart,
            &cancel,
            &collect,
            |pack, path, progress| {
                progress(json!({"phase":"downloading", "have":1}));
                fs::write(path, &blobs[&pack.sha256]).unwrap();
                Ok(())
            },
        )
        .unwrap();
        let events = events.into_inner();
        assert!(events.windows(2).all(|pair| pair[0] <= pair[1]));
        assert_eq!(events.last(), Some(&status.restart));
        let pack = &index.packs["flash"];
        let blob = &blobs[&pack.sha256];
        for data in [
            blob[..blob.len() - 1].to_vec(),
            [blob.as_slice(), b"trailing"].concat(),
            [blob.as_slice(), blob].concat(),
        ] {
            let staged = staging_dir(temp.path()).unwrap();
            let path = temp.path().join("invalid");
            fs::write(&path, data).unwrap();
            assert_eq!(
                expand(&path, pack, staged.path(), &cancel).unwrap_err(),
                HASH
            );
        }
        cancel.store(true, Ordering::Release);
        assert_eq!(
            plan.inspect_with(temp.path(), &cancel).unwrap_err(),
            "COMPONENT_CANCELLED"
        );
        let stage = staging_dir(temp.path()).unwrap();
        let part = temp.path().join("cancelled");
        fs::write(&part, blob).unwrap();
        assert_eq!(
            expand(&part, pack, stage.path(), &cancel).unwrap_err(),
            "COMPONENT_CANCELLED"
        );
        assert!(plan.verified().is_some());
    }

    #[test]
    fn a06_new_disk_peak_or_changed_resume_cursor_never_authorizes_a_download() {
        let (index, _) = fixture();
        let temp = tempfile::tempdir().unwrap();
        let plan = Plan::resolve(
            &index,
            temp.path().into(),
            Path::new("native/idletoken-flash"),
        )
        .unwrap();
        let cancel = AtomicBool::new(false);
        for installed in [false, true] {
            let mut status = plan.inspect(temp.path());
            if installed {
                status.installed_bytes -= 1;
            } else {
                status.required_bytes -= 1;
            }
            let result = plan.install_checked(
                &status,
                &cancel,
                &|_| {},
                |_| Ok(()),
                |_| panic!("local budget change"),
                |_, _, _, _| panic!("no request permitted"),
            );
            assert_eq!(result.unwrap_err(), CHANGED);
        }
        let pack = &index.packs["cuda"];
        let path = plan.part(pack);
        fs::write(&path, b"a").unwrap();
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let mut cursor = 2;
        let result = download(
            &client,
            "invalid",
            pack,
            &path,
            &mut cursor,
            &cancel,
            &|_| {},
        );
        assert_eq!(result.unwrap_err(), CACHE);
        assert_eq!(cursor, 2);
        assert_eq!(fs::read(&path).unwrap(), b"a");
        #[cfg(unix)]
        {
            fs::hard_link(&path, temp.path().join("other")).unwrap();
            assert_eq!(transfer_size(&path).unwrap_err(), CACHE);
        }
    }

    #[test]
    fn a06_repair_all_completed_old_prefixes_once_and_block_bad_new_bytes() {
        let (index, _) = fixture();
        let temp = tempfile::tempdir().unwrap();
        let plan = Plan::resolve(
            &index,
            temp.path().into(),
            Path::new("native/idletoken-flash"),
        )
        .unwrap();
        let cancel = AtomicBool::new(false);
        for p in &plan.packs {
            fs::write(plan.part(p), vec![1; p.bytes as usize]).unwrap();
        }
        let prior = plan.inspect(temp.path());
        assert_eq!(prior.remaining, 0);
        let result = plan.install_checked(
            &prior,
            &cancel,
            &|_| {},
            |_| Ok(()),
            |_| panic!("old bytes"),
            |_, _, _, _| panic!("all prefixes are complete"),
        );
        assert_eq!(result.unwrap_err(), CHANGED);
        assert!(plan.packs.iter().all(|p| !plan.part(p).exists()));
        let revised = plan.inspect(temp.path());
        assert_eq!(revised.remaining, prior.restart);
        let blocked = RefCell::new(Vec::new());
        let result = plan.install_checked(
            &revised,
            &cancel,
            &|_| {},
            |_| Ok(()),
            |digest| blocked.borrow_mut().push(digest.to_owned()),
            |pack, path, prefix, _| {
                assert_eq!(prefix, 0);
                fs::write(path, vec![0; pack.bytes as usize]).unwrap();
                Ok(())
            },
        );
        assert_eq!(result.unwrap_err(), HASH);
        assert_eq!(blocked.into_inner(), [index.packs["cuda"].sha256.clone()]);
    }

    #[test]
    fn insufficient_component_space_fails_before_any_transfer() {
        let (mut index, _) = fixture();
        let temp = tempfile::tempdir().unwrap();
        // Synthetic size only. Never reserve the bytes or depend on concurrent
        // changes to the amount of free space on the test volume.
        index.packs.get_mut("flash").unwrap().files[0].bytes = u64::MAX / 2;
        let plan = Plan::resolve(
            &index,
            temp.path().into(),
            Path::new("native/idletoken-flash"),
        )
        .unwrap();
        let state = plan.inspect(temp.path());
        let result = plan.install(
            state.remaining,
            state.restart,
            &AtomicBool::new(false),
            &|_| {},
            |_, _, _| panic!("insufficient disk space cannot authorize a transfer"),
        );
        assert_eq!(result.unwrap_err(), "COMPONENT_DISK_SPACE");
    }

    #[test]
    fn corrupt_or_cancelled_download_is_never_promoted_or_followed_by_another() {
        let (index, blobs) = fixture();
        let temp = tempfile::tempdir().unwrap();
        let plan = Plan::resolve(
            &index,
            temp.path().into(),
            Path::new("native/idletoken-muse"),
        )
        .unwrap();
        let cancel = AtomicBool::new(false);
        let status = plan.inspect(temp.path());
        let result = plan.install(
            status.remaining,
            status.restart,
            &cancel,
            &|_| {},
            |pack, part, _| {
                assert_eq!(pack.sha256, index.packs["cuda"].sha256);
                fs::write(part, vec![0; pack.bytes as usize]).unwrap();
                Ok(())
            },
        );
        assert_eq!(result.unwrap_err(), HASH);
        assert!(plan.verified().is_none());
        assert!(!plan.part(&index.packs["cuda"]).exists());
        let result = plan.install(
            status.remaining,
            status.restart,
            &cancel,
            &|_| {},
            |pack, part, _| {
                assert_eq!(pack.sha256, index.packs["cuda"].sha256);
                fs::write(part, &blobs[&pack.sha256][..4]).unwrap();
                cancel.store(true, Ordering::SeqCst);
                Ok(())
            },
        );
        assert!(result.is_err());
        assert!(!plan.root.exists());
        assert_eq!(plan.inspect(temp.path()).remaining, status.remaining - 4);
    }

    #[test]
    fn resumes_exact_range_and_refuses_misaligned_response() {
        let (index, blobs) = fixture();
        let temp = tempfile::tempdir().unwrap();
        let pack = &index.packs["cuda"];
        let path = temp.path().join("shared.part");
        let data = &blobs[&pack.sha256];
        fs::write(&path, &data[..3]).unwrap();
        for start in [0, 1, 2, 3] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}/pack", listener.local_addr().unwrap());
            let body = data.clone();
            let server = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let headers: Vec<_> = BufReader::new(&stream)
                    .lines()
                    .map(|l| l.unwrap().to_lowercase())
                    .take_while(|l| !l.is_empty())
                    .collect();
                assert!(headers.iter().any(|l| l == "range: bytes=3-"));
                if start == 0 {
                    stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                    return;
                }
                if start == 1 {
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .unwrap();
                    let _ = stream.write_all(&body);
                    return;
                }
                write!(stream,"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()-1, body.len(), body.len()-start).unwrap();
                stream.write_all(&body[start..]).unwrap();
            });
            let client = reqwest::Client::builder().no_proxy().build().unwrap();
            let mut cursor = 3;
            let result = download(
                &client,
                &url,
                pack,
                &path,
                &mut cursor,
                &AtomicBool::new(false),
                &|_| {},
            );
            server.join().unwrap();
            if start != 3 {
                assert_eq!(
                    result.as_ref().err().map(String::as_str),
                    Some("COMPONENT_UNAVAILABLE")
                );
            }
            assert_eq!(cursor, if start == 3 { pack.bytes } else { 3 });
            assert_eq!(result.is_ok(), start == 3);
            assert_eq!(
                fs::read(&path).unwrap(),
                if start == 3 {
                    data.as_slice()
                } else {
                    &data[..3]
                }
            );
        }
    }

    #[test]
    #[ignore = "requires the current host's staged release assets"]
    fn staged_component_roundtrip() {
        let index = index().unwrap();
        let folder = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/release/components")
            .join(&index.target);
        let cache = tempfile::tempdir().unwrap();
        let exe = format!("./native/idletoken-qwen{}", std::env::consts::EXE_SUFFIX);
        let plan = Plan::resolve(index, cache.path().into(), Path::new(&exe)).unwrap();
        let pending = plan.inspect(cache.path());
        let cancel = AtomicBool::new(false);
        plan.install(
            pending.remaining,
            pending.restart,
            &cancel,
            &|_| {},
            |pack, to, _| {
                let file = folder.join(format!("IdleToken-{}-{}.gz", index.target, pack.sha256));
                fs::copy(file, to).unwrap();
                Ok(())
            },
        )
        .unwrap();
        let root = plan.verified().unwrap();
        assert!(root.join(exe).is_file());
        assert!(plan.inspect(cache.path()).ready);
        let flash = format!("native/idletoken-flash{}", std::env::consts::EXE_SUFFIX);
        let other = Plan::resolve(index, cache.path().into(), Path::new(&flash)).unwrap();
        assert_eq!(
            other.inspect(cache.path()).remaining,
            index.packs["flash"].bytes
        );
    }
}
