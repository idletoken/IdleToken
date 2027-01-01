//! Model-bundle transactions for the native deployment job. The caller supplies
//! a profile key; all file names, origins, revisions and hashes come from the
//! same catalog generation. Preview never contacts a network or hashes a model.
use super::*;
use crate::local_package::{self, Asset};
use serde_json::{json, Value};

const CHANGED: &str = "WEIGHTS_CHANGED";
const INVALID: &str = "[WEIGHTS_ASSET_INVALID] Invalid model bundle";
const CONFLICT: &str = "[WEIGHTS_FILE_CONFLICT] A different file already occupies this name";
const CANCELLED: &str = "cancelled (partial file preserved)";
const DISK: &str = "WEIGHTS_DISK_SPACE";
const UNAVAILABLE: &str = "DISK_UNAVAILABLE";
type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, Eq, PartialEq)]
enum Step {
    Local,
    UnverifiedFinal,
    CompletePart,
    Copy(PathBuf),
    Fetch(u64),
}

/// Host-only. Never expose a model path or mount name in the preview.
#[derive(Debug)]
pub(crate) struct Volume {
    pub directory: PathBuf,
    pub required_bytes: u64,
    pub available: u64,
}

// Missing directories inherit their nearest existing parent's volume. Check
// the directory identities as well as the quota: swapping a mounted directory
// for a same-size empty one must invalidate an approved transaction.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Anchor {
    path: PathBuf,
    id: lock::Identity,
}

impl Anchor {
    fn resolve(root: &Path, directory: &Path) -> Result<Self> {
        let suffix = directory.strip_prefix(root).map_err(|_| INVALID)?;
        let mut path = root.to_path_buf();
        let mut parts = suffix.components();
        loop {
            match fs::symlink_metadata(&path) {
                Ok(md) if md.is_dir() && !metadata_is_link(&md) => (),
                Ok(_) => return Err(INVALID.into()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    // A new model root can itself have missing ancestors.
                    while path.pop() {
                        match fs::symlink_metadata(&path) {
                            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                            Err(_) => return Err(UNAVAILABLE.into()),
                            Ok(_) => break,
                        }
                    }
                    break;
                }
                Err(_) => return Err(UNAVAILABLE.into()),
            }
            let Some(next) = parts.next() else { break };
            path.push(next);
        }
        // A user-selected root can have a system alias above it (e.g. /var).
        if !path.starts_with(root) {
            path = path.canonicalize().map_err(|_| UNAVAILABLE)?;
        }
        let id = lock::identity(&path).map_err(|_| UNAVAILABLE)?;
        Ok(Self { path, id })
    }

    fn check(&self) -> Result<()> {
        if lock::identity(&self.path).ok() != Some(self.id) {
            return Err(CHANGED.into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Writes {
    root: PathBuf,
    // Only writes are pinned. A completely local, prepared profile never
    // has to prove it has space to download its own files.
    targets: BTreeMap<PathBuf, (Anchor, u64)>,
}

impl Writes {
    fn add(&mut self, directory: &Path, bytes: u64) -> Result<()> {
        if bytes != 0 {
            let entry = match self.targets.entry(directory.to_owned()) {
                std::collections::btree_map::Entry::Vacant(v) => {
                    v.insert((Anchor::resolve(&self.root, directory)?, 0))
                }
                std::collections::btree_map::Entry::Occupied(o) => o.into_mut(),
            };
            entry.1 = entry.1.checked_add(bytes).ok_or(DISK)?;
        }
        Ok(())
    }

    fn consume(&mut self, directory: &Path, bytes: u64) -> Result<()> {
        let (_, left) = self.targets.get_mut(directory).ok_or(CHANGED)?;
        *left = left.checked_sub(bytes).ok_or(CHANGED)?;
        Ok(())
    }

    fn measure(
        &mut self,
        same: impl Fn(&Path, &Path) -> Option<bool>,
        free: impl Fn(&Path) -> Option<u64>,
    ) -> Result<Vec<Volume>> {
        let mut volumes: Vec<Volume> = Vec::new();
        for (dir, (anchor, bytes)) in &mut self.targets {
            let current = Anchor::resolve(&self.root, dir)?;
            if current != *anchor {
                // A previous shard may have created a missing directory.
                // A changed identity or newly mounted volume needs a replan.
                anchor.check()?;
                // The nearest ancestor above a missing model root may
                // resolve a system alias such as /var to /private/var.
                let before = anchor.path.canonicalize().map_err(|_| CHANGED)?;
                let after = current.path.canonicalize().map_err(|_| CHANGED)?;
                if !after.starts_with(before) || same(&current.path, &anchor.path) != Some(true) {
                    return Err(CHANGED.into());
                }
                *anchor = current;
            }
            if *bytes == 0 {
                continue;
            }
            let available = free(&anchor.path).ok_or(UNAVAILABLE)?;
            let mut shared = false;
            for volume in &mut volumes {
                if same(&volume.directory, &anchor.path).ok_or(UNAVAILABLE)? {
                    volume.required_bytes =
                        volume.required_bytes.checked_add(*bytes).ok_or(DISK)?;
                    volume.available = volume.available.min(available);
                    shared = true;
                    break;
                }
            }
            if !shared {
                volumes.push(Volume {
                    directory: anchor.path.clone(),
                    required_bytes: *bytes,
                    available,
                });
            }
        }
        for (anchor, _) in self.targets.values() {
            anchor.check()?;
        }
        Ok(volumes)
    }

    fn volumes(&mut self) -> Result<Vec<Volume>> {
        self.measure(crate::setup::same_volume, |p| {
            crate::setup::volume_space(p).ok()
        })
    }

    fn reserve(&mut self) -> Result<()> {
        if self
            .volumes()?
            .iter()
            .any(|v| v.required_bytes > v.available)
        {
            return Err(DISK.into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Inventory {
    pub path: PathBuf,
    pub total: u64,
    pub remaining: u64,
    pub restart: u64,
    pub required_bytes: u64,
    pub ready: bool,
    writes: Writes,
    // Equal aggregate bytes never authorize a different set of prefixes.
    steps: Vec<Step>,
}

impl Inventory {
    fn reservations(&self, prepare_bytes: u64) -> Result<Writes> {
        let mut writes = self.writes.clone();
        if prepare_bytes != 0 {
            // Strata creates its scratch and generation in the primary
            // shard's .it-cache, which can itself be a mount point.
            let mut cache = self.path.as_os_str().to_owned();
            cache.push(".it-cache");
            writes.add(Path::new(&cache), prepare_bytes)?;
        }
        Ok(writes)
    }

    pub(crate) fn disk_requirements(&self, prepare_bytes: u64) -> Result<Vec<Volume>> {
        self.reservations(prepare_bytes)?.volumes()
    }

    /// A local-only completion pass is safe only when every byte is already
    /// in the intended destination. A same-size alias is not a partial.
    pub(crate) fn can_finish_parts(&self) -> bool {
        self.remaining == 0
            && self.required_bytes == 0
            && self.steps.contains(&Step::CompletePart)
            && self
                .steps
                .iter()
                .all(|s| matches!(s, Step::Local | Step::CompletePart))
    }
}

fn assets(key: &str) -> Result<Vec<Asset>> {
    let catalog = local_package::catalog();
    let files = local_package::files_for(&catalog, key);
    if files.is_empty() || files.len() > 4096 {
        return Err(INVALID.into());
    }
    files
        .into_iter()
        .map(|file| {
            catalog
                .assets
                .values()
                .find(|a| a.file == file)
                .cloned()
                .ok_or_else(|| INVALID.into())
        })
        .collect()
}

pub(super) fn paths(dir: &Path, assets: &[Asset]) -> Result<BTreeSet<PathBuf>> {
    let mut claimed = BTreeSet::new();
    for a in assets {
        if !pinned(&a.revision, 40)
            || !pinned(&a.sha256, 64)
            || a.bytes == 0
            || !claimed.insert(part_of(&dir.join(&a.file)))
        {
            return Err(INVALID.into());
        }
        check_destination(dir, &a.file)?;
    }
    Ok(claimed)
}

/// A verified alias with another immutable name can supply the bytes without
/// any traffic. Keep both user files independent on disk. Identical profile
/// paths (the usual A/B case) reuse the same file without even a copy.
fn alias(dir: &Path, asset: &Asset) -> Option<PathBuf> {
    local_package::catalog()
        .assets
        .values()
        .filter(|a| a.file != asset.file && a.bytes == asset.bytes && a.sha256 == asset.sha256)
        .filter(|a| verified_local_asset(dir, &a.file, a.bytes, &a.sha256))
        .map(|a| dir.join(&a.file))
        .min()
}

fn size(path: &Path) -> Result<Option<u64>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() && !metadata_is_link(&meta) => Ok(Some(meta.len())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        _ => Err(INVALID.into()),
    }
}

fn inspect(dir: &Path, assets: &[Asset]) -> Result<Inventory> {
    if !dir.is_absolute() || dir.components().any(|part| part == Component::ParentDir) {
        return Err(INVALID.into());
    }
    paths(dir, assets)?;
    let mut result = Inventory {
        path: dir.join(&assets.first().ok_or(INVALID)?.file),
        total: 0,
        remaining: 0,
        restart: 0,
        required_bytes: 0,
        ready: true,
        writes: Writes {
            root: dir.to_owned(),
            targets: BTreeMap::new(),
        },
        steps: Vec::with_capacity(assets.len()),
    };
    for a in assets {
        result.total = result.total.checked_add(a.bytes).ok_or(INVALID)?;
        let path = dir.join(&a.file);
        let final_size = size(&path)?;
        let complete = final_size == Some(a.bytes);
        // verify_local cannot replace an unrelated final, even with a complete
        // partial or a verified alias. Extra disk space cannot resolve that.
        if final_size.is_some() && !complete && !previously_managed(&path, a) {
            return Err(CONFLICT.into());
        }
        let part = size(&part_of(&path))?;
        if complete && part.is_none() && marker_matches(&path, &a.sha256) {
            result.steps.push(Step::Local);
            continue;
        }
        result.ready = false;
        result.restart += a.bytes;
        // Exact length alone never authorizes a launch. The deployment pass
        // hashes this file; a mismatch invalidates the old byte budget.
        if final_size.is_none() && part == Some(a.bytes) {
            result.steps.push(Step::CompletePart);
            continue;
        }
        if complete || part == Some(a.bytes) {
            result.steps.push(Step::UnverifiedFinal);
            continue;
        }
        if let Some(source) = alias(dir, a) {
            result.writes.add(path.parent().ok_or(INVALID)?, a.bytes)?;
            result.required_bytes += a.bytes;
            result.steps.push(Step::Copy(source));
            continue;
        }
        let prefix = part.filter(|n| *n <= a.bytes).unwrap_or(0);
        result.steps.push(Step::Fetch(prefix));
        let additional = a.bytes - prefix;
        result
            .writes
            .add(path.parent().ok_or(INVALID)?, additional)?;
        result.remaining += additional;
        result.required_bytes += additional;
    }
    Ok(result)
}

pub(crate) fn inventory(key: &str, dir: &Path) -> Result<Inventory> {
    inspect(dir, &assets(key)?)
}

/// Preserve unrecognized content under a non-loadable name, even when
/// renaming a second file or writing a marker is interrupted.
pub(super) fn quarantine(path: &Path) -> Result<()> {
    let md = fs::symlink_metadata(path).map_err(|_| CONFLICT)?;
    if !md.is_file() || metadata_is_link(&md) || !owned_by_user(&md) {
        return Err(CONFLICT.into());
    }
    let target = tempfile::Builder::new()
        .prefix(".invalid-weights-")
        .tempdir_in(path.parent().ok_or(CONFLICT)?)
        .map_err(|_| CONFLICT)?;
    let preserved = target.keep();
    fs::rename(path, preserved.join("payload")).map_err(|_| CONFLICT.into())
}

fn previously_managed(path: &Path, a: &Asset) -> bool {
    let marker = marker_of(path);
    if !fs::symlink_metadata(&marker)
        .is_ok_and(|m| m.is_file() && !metadata_is_link(&m) && owned_by_user(&m) && m.len() <= 4096)
    {
        return false;
    }
    let Some(record) = fs::read(marker)
        .ok()
        .and_then(|raw| serde_json::from_slice::<WeightVerification>(&raw).ok())
    else {
        return false;
    };
    let Ok(current) = weight_fingerprint(path) else {
        return false;
    };
    // An unrelated replacement with the same filename is still a user file.
    // Do not move it based on the previous occupant's stale marker.
    record.version == 1
        && record.sha256 == a.sha256
        && record.file.bytes == a.bytes
        && record.file.same_object(&current)
}

/// Verify all existing finals and complete prefixes before opening a network
/// connection. Several shards may have been damaged in the same interruption.
/// Report their combined replacement cost in one replan, and keep all good
/// shards ready. An unknown conflicting file is never moved.
fn verify_local(
    dir: &Path,
    assets: &[Asset],
    cancel: &AtomicBool,
    emit: &dyn Fn(Value),
) -> Result<Vec<u64>> {
    let id = &assets.first().ok_or(INVALID)?.file;
    let mut saved = Vec::with_capacity(assets.len());
    let mut total = 0_u64;
    for a in assets {
        check_destination(dir, &a.file)?;
        total = total.checked_add(a.bytes).ok_or(INVALID)?;
        let path = dir.join(&a.file);
        let have = if size(&path)? == Some(a.bytes) {
            a.bytes
        } else {
            size(&part_of(&path))?
                .filter(|&n| n <= a.bytes)
                .unwrap_or(0)
        };
        saved.push(have);
    }
    let available = saved.iter().sum::<u64>();
    let mut damaged = false;
    for (i, a) in assets.iter().enumerate() {
        if cancel.load(Ordering::Acquire) {
            return Err(CANCELLED.into());
        }
        let path = dir.join(&a.file);
        let part_path = part_of(&path);
        let progress = |event| {
            if !cancel.load(Ordering::Acquire) {
                emit(whole_model_progress(
                    event,
                    available.saturating_sub(a.bytes),
                    total,
                    i as u64 + 1,
                    assets.len() as u64,
                ));
            }
        };
        if let Some(len) = size(&path)? {
            let verified = if len == a.bytes {
                ensure_final_verified(&path, &a.sha256, id, cancel, &progress)
            } else {
                Err(CONFLICT.into())
            };
            if cancel.load(Ordering::Acquire) {
                return Err(CANCELLED.into());
            }
            match verified {
                Ok(()) => {
                    if size(&part_path)?.is_some() {
                        quarantine(&part_path)?;
                    }
                    if !verified_local_asset(dir, &a.file, a.bytes, &a.sha256)
                        || saved[i] != a.bytes
                    {
                        return Err(CHANGED.into());
                    }
                    continue;
                }
                Err(reason)
                    if reason.starts_with("[WEIGHTS_FILE_CONFLICT]")
                        && previously_managed(&path, a) =>
                {
                    check_destination(dir, &a.file)?;
                    quarantine(&path)?;
                    quarantine(&marker_of(&path))?;
                    damaged = true;
                }
                Err(reason) => return Err(reason),
            }
        }
        let part = size(&part_path)?.filter(|&n| n <= a.bytes).unwrap_or(0);
        if part == a.bytes {
            if cancel.load(Ordering::Acquire) {
                return Err(CANCELLED.into());
            }
            match promote_verified(&part_path, &path, &a.sha256, id, cancel, &progress) {
                Ok(()) => (),
                Err(reason) if reason.starts_with("[WEIGHTS_SHA256_MISMATCH]") => damaged = true,
                Err(reason) => return Err(reason),
            }
        }
        if saved[i] != part {
            damaged = true;
        }
    }
    if damaged {
        return Err(CHANGED.into());
    }
    Ok(saved)
}

fn reuse_alias(
    source: &Path,
    dir: &Path,
    a: &Asset,
    cancel: &AtomicBool,
    emit: &dyn Fn(Value),
) -> Result<()> {
    let path = dir.join(&a.file);
    let parent = path.parent().ok_or(INVALID)?;
    fs::create_dir_all(parent).map_err(|_| CONFLICT)?;
    check_destination(dir, &a.file)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent).map_err(|_| CONFLICT)?;
    let mut input = fs::File::open(source).map_err(|_| CHANGED)?;
    let mut copied = 0;
    let mut buf = vec![0_u8; 1 << 20];
    while copied < a.bytes {
        if cancel.load(Ordering::Acquire) {
            return Err(CANCELLED.into());
        }
        let n = input.read(&mut buf).map_err(|_| CHANGED)?;
        if n == 0 || copied + n as u64 > a.bytes {
            return Err(CHANGED.into());
        }
        tmp.write_all(&buf[..n]).map_err(|_| "WEIGHTS_DISK_SPACE")?;
        copied += n as u64;
    }
    tmp.as_file().sync_all().map_err(|_| "WEIGHTS_DISK_SPACE")?;
    // A pending Windows writer can defer LastWriteTime until close.
    let tmp = tmp.into_temp_path();
    let (digest, verified) = verify_weight_bytes(&tmp, &a.file, cancel, emit)?;
    if digest != a.sha256 {
        return Err(CHANGED.into());
    }
    if cancel.load(Ordering::Acquire) {
        return Err(CANCELLED.into());
    }
    check_destination(dir, &a.file)?;
    tmp.persist_noclobber(&path).map_err(|_| CONFLICT)?;
    if part_of(&path).exists() {
        quarantine(&part_of(&path))?;
    }
    publish_receipt(&path, &a.sha256, &verified, true, cancel)
}

/// Across all origins there are at most two transient retries per shard.
/// A bad range or unsupported revision immediately advances to the next
/// approved origin. A failed integrity check never replays a large body.
fn retry(
    origins: &[String],
    cancel: &AtomicBool,
    mut fetch: impl FnMut(&[String]) -> Result<()>,
) -> Result<()> {
    let mut retries = 0;
    let mut last = "[WEIGHTS_NO_SOURCE] No source available. Partial file preserved.".to_owned();
    for origin in origins {
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err(CANCELLED.into());
            }
            let result = fetch(std::slice::from_ref(origin));
            if cancel.load(Ordering::Acquire) {
                return Err(CANCELLED.into());
            }
            let Err(reason) = result else { return Ok(()) };
            if reason.starts_with("[WEIGHTS_BAD_RANGE]")
                || reason.starts_with("[WEIGHTS_NO_SOURCE]")
            {
                if !last.starts_with("[WEIGHTS_BAD_RANGE]") {
                    last = reason;
                }
                break;
            }
            if !reason.starts_with("[WEIGHTS_DOWNLOAD_INTERRUPTED]") {
                return Err(reason);
            }
            last = reason;
            if retries == 2 {
                break;
            }
            retries += 1;
            for _ in 0..(1 << retries) {
                if cancel.load(Ordering::Acquire) {
                    return Err(CANCELLED.into());
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
    Err(last)
}

struct TransferGuard<'a>(&'a str);
impl Drop for TransferGuard<'_> {
    fn drop(&mut self) {
        unregister(self.0);
    }
}

// CHANGED is a one-time authorization to replan before any traffic. An
// offset or mount change after a request must not reset the transfer budget.
fn transfer_error(error: String) -> String {
    if error == CHANGED {
        CONFLICT.to_owned()
    } else {
        error
    }
}

/// Run on a blocking worker for a pinned attempt. Network and copy steps
/// require native review. A complete partial can be verified locally first.
/// No paths or origin hints from the webview enter the shard requests.
pub(crate) fn prepare_profile(
    key: &str,
    dir: &Path,
    approved: &Inventory,
    prepare_bytes: u64,
    cancel: &Arc<AtomicBool>,
    emit: &dyn Fn(Value),
) -> Result<PathBuf> {
    let assets = assets(key)?;
    let files: Vec<_> = assets.iter().map(|a| a.file.clone()).collect();
    crate::distribution::check_profile(key, &files)?;
    if cancel.load(Ordering::Acquire) {
        return Err(CANCELLED.into());
    }
    let id = &files[0];
    register_with(id, paths(dir, &assets)?, cancel.clone())?;
    let _guard = TransferGuard(id);
    let report = inspect(dir, &assets)?;
    if &report != approved {
        return Err(CHANGED.into());
    }
    let mut writes = report.reservations(prepare_bytes)?;
    writes.reserve()?;
    for a in &assets {
        check_pin(
            &a.repo,
            &a.revision,
            a.remote.as_deref().unwrap_or(&a.file),
            &a.file,
            a.bytes,
            &a.sha256,
        )?;
    }
    let saved = verify_local(dir, &assets, cancel, emit)?;
    // Finish all local repairs and copies before any transfer. A CHANGED
    // result permits one replan and is only legal before the first request.
    for ((step, a), &have) in report.steps.iter().zip(&assets).zip(&saved) {
        match step {
            Step::Local | Step::UnverifiedFinal | Step::CompletePart if have == a.bytes => (),
            Step::Copy(source) if have < a.bytes && alias(dir, a).as_ref() == Some(source) => (),
            Step::Fetch(prefix) if have == *prefix && have < a.bytes => (),
            _ => return Err(CHANGED.into()),
        }
    }
    let mut base = saved.iter().sum::<u64>();
    // The copy path needs the full file even if a short remote prefix exists.
    let local = (0..assets.len()).filter(|&i| matches!(report.steps[i], Step::Copy(_)));
    let remote = (0..assets.len()).filter(|&i| matches!(report.steps[i], Step::Fetch(_)));
    for i in local.chain(remote) {
        let a = &assets[i];
        if cancel.load(Ordering::Acquire) {
            return Err(CANCELLED.into());
        }
        crate::distribution::check_profile(key, &files)?;
        check_destination(dir, &a.file)?;
        let destination = dir.join(&a.file);
        let parent = destination.parent().ok_or(INVALID)?;
        base = base.checked_sub(saved[i]).ok_or(INVALID)?;
        let progress = |event| {
            if !cancel.load(Ordering::Acquire) {
                emit(whole_model_progress(
                    event,
                    base,
                    report.total,
                    i as u64 + 1,
                    assets.len() as u64,
                ))
            }
        };
        match &report.steps[i] {
            Step::Copy(source) => {
                if alias(dir, a).as_ref() != Some(source) {
                    return Err(CHANGED.into());
                }
                writes.reserve()?;
                reuse_alias(source, dir, a, cancel, &progress)?;
                writes.consume(parent, a.bytes)?;
            }
            Step::Fetch(prefix) => {
                let mut cursor = *prefix;
                let mut accounted = cursor;
                let remote = a.remote.as_deref().unwrap_or(&a.file);
                retry(&sources::download_endpoints(), cancel, |origins| {
                    // A previous request can leave an additional prefix.
                    // Only debit that shard's own destination, exactly once.
                    writes.consume(parent, cursor.checked_sub(accounted).ok_or(CHANGED)?)?;
                    accounted = cursor;
                    check_destination(dir, &a.file)?;
                    writes.reserve()?;
                    crate::distribution::check_file(&a.file)?;
                    crate::distribution::ensure_fetch()?;
                    fetch_shard(
                        id,
                        &a.repo,
                        remote,
                        &a.file,
                        dir.to_str().ok_or(INVALID)?,
                        a.bytes,
                        &a.sha256,
                        &a.revision,
                        origins,
                        &mut cursor,
                        cancel,
                        &progress,
                        &mut || writes.reserve(),
                    )
                    .map(|_| ())
                })
                .map_err(transfer_error)?;
                writes
                    .consume(parent, a.bytes.checked_sub(accounted).ok_or(CONFLICT)?)
                    .map_err(transfer_error)?;
            }
            Step::Local | Step::UnverifiedFinal | Step::CompletePart => return Err(INVALID.into()),
        }
        if cancel.load(Ordering::Acquire) {
            return Err(CANCELLED.into());
        }
        if !verified_local_asset(dir, &a.file, a.bytes, &a.sha256) {
            return Err(CONFLICT.into());
        }
        progress(
            json!({"id":id,"kind":"progress","phase":"verifying","have":a.bytes,
                        "phaseHave":a.bytes,"phaseTotal":a.bytes}),
        );
        base += a.bytes;
    }
    writes.reserve().map_err(transfer_error)?;
    crate::distribution::check_profile(key, &files)?;
    if writes
        .targets
        .values()
        .try_fold(0_u64, |n, (_, bytes)| n.checked_add(*bytes))
        != Some(prepare_bytes)
        || base != report.total
        || !assets
            .iter()
            .all(|a| verified_local_asset(dir, &a.file, a.bytes, &a.sha256))
    {
        return Err(CONFLICT.into());
    }
    Ok(report.path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shard(file: &str, bytes: u64) -> Asset {
        Asset {
            file: file.to_owned(),
            remote: None,
            bytes,
            sha256: format!("{:x}", Sha256::digest(b"abc")),
            repo: "temporary/fixture".into(),
            revision: "f".repeat(40),
        }
    }

    #[test]
    fn a01_inventory_has_no_size_threshold_or_side_effects() {
        let root = tempfile::tempdir().unwrap();
        for bytes in [9_999_999_999, 10_000_000_000, 10_000_000_001] {
            let result = inspect(root.path(), &[shard("fixture.gguf", bytes)]).unwrap();
            assert!(!result.ready);
            assert_eq!(result.total, bytes);
            assert_eq!(result.remaining, bytes);
            assert_eq!(result.restart, bytes);
            assert_eq!(result.required_bytes, bytes);
        }
        assert_eq!(fs::read_dir(root.path()).unwrap().count(), 0);
    }

    #[test]
    fn a08_unmanaged_wrong_length_is_a_conflict_before_disk_ranking() {
        let assets = [shard("occupied.gguf", 3)];
        for contents in ["ab", "abcd"] {
            for prefix in ["", "a", "abc"] {
                let root = tempfile::tempdir().unwrap();
                let dir = root.path();
                let path = dir.join(&assets[0].file);
                let part = part_of(&path);
                let marker = marker_of(&path);
                fs::write(&path, contents).unwrap();
                if !prefix.is_empty() {
                    fs::write(&part, prefix).unwrap();
                    fs::write(&marker, b"not a verification record").unwrap();
                }
                assert_eq!(inspect(dir, &assets).unwrap_err(), CONFLICT);
                assert_eq!(fs::read(&path).unwrap(), contents.as_bytes());
                if prefix.is_empty() {
                    assert!(!part.exists() && !marker.exists());
                } else {
                    assert_eq!(fs::read(&part).unwrap(), prefix.as_bytes());
                    assert_eq!(fs::read(&marker).unwrap(), b"not a verification record");
                }
            }
        }
    }

    #[test]
    fn a08_matching_import_and_managed_truncation_still_allow_local_repair() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        let assets = [shard("repair.gguf", 3)];
        let path = dir.join(&assets[0].file);
        let cancel = AtomicBool::new(false);
        let snapshot = || inspect(dir, &assets).unwrap();
        fs::write(&path, b"abc").unwrap();
        assert_eq!(snapshot().steps, [Step::UnverifiedFinal]);
        assert!(!marker_of(&path).exists());
        assert_eq!(verify_local(dir, &assets, &cancel, &|_| {}).unwrap(), [3]);
        assert!(snapshot().ready);
        fs::write(&path, b"a").unwrap();
        assert_eq!(snapshot().remaining, 3);
        fs::write(part_of(&path), b"abc").unwrap();
        let repair = snapshot();
        assert_eq!((repair.remaining, repair.required_bytes), (0, 0));
        assert!(!repair.ready && !repair.can_finish_parts());
        assert_eq!(
            verify_local(dir, &assets, &cancel, &|_| {}).unwrap_err(),
            CHANGED
        );
        assert!(snapshot().ready);
        assert_eq!(fs::read(&path).unwrap(), b"abc");
    }

    #[test]
    fn a02_a13_only_finish_complete_parts_with_the_model_lock_and_full_hash() {
        let home = tempfile::tempdir().unwrap();
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        let assets = [
            shard(&assets("qwen-nv").unwrap()[0].file, 3),
            shard("existing.gguf", 3),
        ];
        let files: Vec<_> = assets.iter().map(|a| a.file.clone()).collect();
        let path = dir.join(&files[0]);
        let part = part_of(&path);
        let sibling = dir.join(&files[1]);
        fs::write(&part, b"abc").unwrap();
        let snapshot = || inspect(dir, &assets).unwrap();
        assert!(!snapshot().can_finish_parts()); // Missing sibling.
        fs::write(&sibling, b"abc").unwrap();
        assert!(!snapshot().can_finish_parts()); // Unverified import.
        write_verified_marker(&sibling, &assets[1].sha256).unwrap();
        let approved = snapshot();
        assert!(approved.can_finish_parts());
        assert!(!approved.ready && !path.exists() && !marker_of(&path).exists());
        let directory = DirectoryLock::open_in(dir, home.path()).unwrap();
        directory.protect_files(&files).unwrap();
        assert!(DirectoryLock::open_in(dir, home.path()).is_err());
        let cancel = Arc::new(AtomicBool::new(true));
        let claimed = paths(dir, &assets).unwrap();
        register_with(&files[0], claimed.clone(), cancel.clone()).unwrap();
        let _guard = TransferGuard(&files[0]);
        assert!(register("parallel-preflight", claimed).is_err());
        assert_eq!(
            verify_local(dir, &assets, &cancel, &|_| {}).unwrap_err(),
            CANCELLED
        );
        assert_eq!(fs::read(&part).unwrap(), b"abc");
        assert_eq!(snapshot(), approved);
        cancel.store(false, Ordering::Release);
        assert_eq!(
            verify_local(dir, &assets, &cancel, &|_| {}).unwrap(),
            [3, 3]
        );
        directory.check_root(dir).unwrap();
        directory.protect_files(&files).unwrap();
        let promoted = snapshot();
        assert!(promoted.ready && !promoted.can_finish_parts() && !part.exists());
        assert!(verified_local_asset(dir, &files[0], 3, &assets[0].sha256));
        assert_eq!(fs::read(&path).unwrap(), b"abc");
        assert_eq!(fs::read(&sibling).unwrap(), b"abc");
    }

    #[test]
    fn a13_wrong_complete_part_or_changed_destination_is_not_a_local_repair() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        let assets = [shard(&assets("qwen-nv").unwrap()[0].file, 3)];
        let path = dir.join(&assets[0].file);
        let part = part_of(&path);
        let snapshot = || inspect(dir, &assets).unwrap();
        let cancel = AtomicBool::new(false);
        fs::write(&part, b"ab").unwrap();
        assert!(!snapshot().can_finish_parts());
        fs::write(&part, b"bad").unwrap();
        let approved = snapshot();
        assert!(approved.can_finish_parts());
        assert_eq!(
            verify_local(dir, &assets, &cancel, &|_| {}).unwrap_err(),
            CHANGED
        );
        assert!(!path.exists() && !marker_of(&path).exists() && !part.exists());
        assert_eq!(snapshot().remaining, 3);
        assert!(!snapshot().can_finish_parts());
        fs::write(&part, b"abc").unwrap();
        fs::write(&path, b"old").unwrap();
        assert_ne!(snapshot(), approved);
        assert!(!snapshot().can_finish_parts());
        assert!(verify_local(dir, &assets, &cancel, &|_| {})
            .unwrap_err()
            .starts_with("[WEIGHTS_FILE_CONFLICT]"));
        assert_eq!(fs::read(&path).unwrap(), b"old");
        assert_eq!(fs::read(&part).unwrap(), b"abc");
        #[cfg(unix)]
        {
            fs::rename(&part, dir.join("elsewhere")).unwrap();
            std::os::unix::fs::symlink(dir.join("elsewhere"), &part).unwrap();
            assert!(inspect(dir, &assets).is_err());
            assert_eq!(fs::read(dir.join("elsewhere")).unwrap(), b"abc");
        }
    }

    #[test]
    fn a06_equal_totals_do_not_mask_a_changed_shard_or_scratch_reservation() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        let assets = [shard("first.gguf", 3), shard("second.gguf", 3)];
        for (path, bytes) in [("first.gguf.part", "ab"), ("second.gguf.part", "a")] {
            fs::write(dir.join(path), bytes).unwrap();
        }
        let approved = inspect(dir, &assets).unwrap();
        fs::write(dir.join("first.gguf.part"), b"a").unwrap();
        fs::write(dir.join("second.gguf.part"), b"ab").unwrap();
        let current = inspect(dir, &assets).unwrap();
        assert_eq!(approved.remaining, current.remaining);
        assert_eq!(approved.required_bytes, current.required_bytes);
        assert_ne!(approved, current);
        assert_eq!(current.disk_requirements(u64::MAX).unwrap_err(), DISK);
        let mut scratch = current.reservations(u64::MAX).unwrap();
        scratch.targets.remove(dir);
        assert_eq!(scratch.reserve().unwrap_err(), DISK);
        current.reservations(1).unwrap().reserve().unwrap();
        let mut offset = 2;
        assert_eq!(
            fetch_shard(
                "fixture",
                "temporary/fixture",
                "first.gguf",
                "",
                dir.to_str().unwrap(),
                3,
                &assets[0].sha256,
                &assets[0].revision,
                &[],
                &mut offset,
                &AtomicBool::new(false),
                &|_| panic!("no transfer allowed"),
                &mut || panic!("no write allowed")
            )
            .unwrap_err(),
            CHANGED
        );
        assert_eq!(offset, 2);
        assert_eq!(fs::read(dir.join("first.gguf.part")).unwrap(), b"a");
    }

    #[test]
    fn a08_nested_mounts_reserve_each_destination_and_refund_only_its_prefix() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let nested = dir.join("nested");
        fs::create_dir(&nested).unwrap();
        let assets = [
            shard("nested/main.gguf", 9),
            shard("nested/missing/part.gguf", 4),
            shard("side.gguf", 5),
            shard("verified.gguf", 3),
            shard("complete.gguf", 3),
        ];
        fs::write(nested.join("main.gguf.part"), b"ab").unwrap();
        let verified = dir.join("verified.gguf");
        fs::write(&verified, b"abc").unwrap();
        write_verified_marker(&verified, &assets[3].sha256).unwrap();
        fs::write(dir.join("complete.gguf.part"), b"abc").unwrap();
        let model = inspect(dir, &assets).unwrap();
        assert_eq!((model.remaining, model.required_bytes), (16, 16));
        let mut writes = model.reservations(7).unwrap();
        let same = |a: &Path, b: &Path| Some(a == b);
        let free = |p: &Path| Some(if p == nested { 14 } else { 100 });
        let measure = |writes: &mut Writes| {
            writes
                .measure(same, free)
                .unwrap()
                .into_iter()
                .map(|v| (v.directory, (v.required_bytes, v.available)))
                .collect::<BTreeMap<_, _>>()
        };
        let before = measure(&mut writes);
        assert_eq!(before.len(), 2);
        assert_eq!(before[dir], (5, 100));
        assert_eq!(before[&nested], (18, 14));
        assert!(!nested.join("missing").exists());
        assert!(!nested.join("main.gguf.it-cache").exists());
        writes.consume(&nested, 3).unwrap();
        assert_eq!(measure(&mut writes)[&nested], (15, 14));
        assert_eq!(measure(&mut writes)[dir], (5, 100));
        assert_eq!(writes.consume(&nested, 5).unwrap_err(), CHANGED);
        assert_eq!(writes.measure(|_, _| None, free).unwrap_err(), UNAVAILABLE);
        assert_eq!(writes.measure(same, |_| None).unwrap_err(), UNAVAILABLE);
        // A pre-existing mount at the conversion directory gets its own quota.
        let scratch = nested.join("main.gguf.it-cache");
        fs::create_dir(&scratch).unwrap();
        assert_eq!(writes.measure(same, free).unwrap_err(), CHANGED);
        let mut fresh = model.reservations(7).unwrap();
        let after = measure(&mut fresh);
        assert_eq!(after.len(), 3);
        assert_eq!(after[&nested], (11, 14));
        assert_eq!(after[&scratch], (7, 100));
        let one = fresh.measure(|_, _| Some(true), free).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!((one[0].required_bytes, one[0].available), (23, 14));
    }

    #[test]
    fn a08_new_directories_use_the_nearest_existing_volume_and_recheck_identity() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("missing").join("models");
        let nested = dir.join("bundle");
        let model = inspect(&dir, &[shard("bundle/main.gguf", 3)]).unwrap();
        let before = model.disk_requirements(2).unwrap();
        assert_eq!(before.len(), 1);
        assert_eq!(before[0].required_bytes, 5);
        assert_eq!(before[0].directory, tmp.path().canonicalize().unwrap());
        assert!(!dir.exists());
        let mut first = model.reservations(2).unwrap();
        fs::create_dir_all(&nested).unwrap();
        first.reserve().unwrap();
        let next = inspect(&dir, &[shard("bundle/main.gguf", 3)]).unwrap();
        let mut writes = next.reservations(2).unwrap();
        writes.reserve().unwrap();
        fs::rename(&nested, dir.join("original")).unwrap();
        fs::create_dir(&nested).unwrap();
        assert_eq!(writes.reserve().unwrap_err(), CHANGED);
        assert_eq!(
            writes.reserve().map_err(transfer_error).unwrap_err(),
            CONFLICT
        );
        assert_ne!(
            next,
            inspect(&dir, &[shard("bundle/main.gguf", 3)]).unwrap()
        );
    }

    #[cfg(unix)]
    #[test]
    fn a08_refuses_retargeted_writes_without_requiring_space_for_local_reads() {
        use std::os::unix::fs::symlink;
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let nested = dir.join("nested");
        let assets = [shard("nested/ready.gguf", 3)];
        let mut writes = inspect(dir, &assets).unwrap().reservations(0).unwrap();
        fs::create_dir(&nested).unwrap();
        writes.reserve().unwrap();
        let original = dir.join("original");
        fs::rename(&nested, &original).unwrap();
        symlink(&original, &nested).unwrap();
        assert_eq!(writes.reserve().unwrap_err(), INVALID);
        assert_eq!(fs::read_dir(&original).unwrap().count(), 0);
        let ready = dir.join("local.gguf");
        let local = [shard("local.gguf", 3)];
        fs::write(&ready, b"abc").unwrap();
        write_verified_marker(&ready, &local[0].sha256).unwrap();
        symlink(&original, dir.join("local.gguf.it-cache")).unwrap();
        let installed = inspect(dir, &local).unwrap();
        assert!(installed.ready);
        assert!(installed.disk_requirements(0).unwrap().is_empty());
        assert_eq!(installed.disk_requirements(1).unwrap_err(), INVALID);
    }

    #[test]
    fn a08_recheck_after_headers_preserves_a_replacement_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let nested = dir.join("nested");
        let original = dir.join("original");
        let part = nested.join("main.gguf.part");
        let source = dir.join("fixture");
        fs::create_dir(&nested).unwrap();
        fs::write(&source, b"abc").unwrap();
        let asset = shard("nested/main.gguf", 3);
        let model = inspect(dir, std::slice::from_ref(&asset)).unwrap();
        let mut writes = model.reservations(0).unwrap();
        writes.reserve().unwrap();
        let (origin, server) = super::super::integrity_tests::serve_pinned_file(&source);
        let mut cursor = 0;
        let result = fetch_shard(
            "fixture",
            &asset.repo,
            &asset.file,
            "",
            dir.to_str().unwrap(),
            asset.bytes,
            &asset.sha256,
            &asset.revision,
            &[origin],
            &mut cursor,
            &AtomicBool::new(false),
            &|event| {
                if event.get("endpoint").is_some() && !original.exists() {
                    fs::rename(&nested, &original).unwrap();
                    fs::create_dir(&nested).unwrap();
                    fs::write(&part, b"preserve").unwrap();
                }
            },
            &mut || writes.reserve(),
        );
        server.join().unwrap();
        assert_eq!(result.map_err(transfer_error).unwrap_err(), CONFLICT);
        assert_eq!(cursor, 0);
        assert_eq!(fs::read(&part).unwrap(), b"preserve");
        assert_eq!(fs::read_dir(&nested).unwrap().count(), 1);
        assert_eq!(fs::read_dir(&original).unwrap().count(), 0);
    }

    #[test]
    fn verified_shards_resume_once_and_unverified_copies_require_a_hash() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        let assets = [shard("first.gguf", 3), shard("second.gguf", 3)];
        fs::write(dir.join("first.gguf"), b"abc").unwrap();
        fs::write(dir.join("second.gguf.part"), b"a").unwrap();
        let old = inspect(dir, &assets).unwrap();
        assert!(!old.ready);
        assert_eq!((old.remaining, old.restart, old.required_bytes), (2, 6, 2));
        assert!(!marker_of(&old.path).exists());
        let cancel = AtomicBool::new(false);
        ensure_final_verified(&old.path, &assets[0].sha256, "first", &cancel, &|_| {}).unwrap();
        let resumed = inspect(dir, &assets).unwrap();
        assert!(!resumed.ready);
        assert_eq!(
            (resumed.total, resumed.remaining, resumed.restart),
            (6, 2, 3)
        );
        fs::write(dir.join("second.gguf.part"), b"abc").unwrap();
        assert!(!inspect(dir, &assets).unwrap().ready);
        promote_verified(
            &dir.join("second.gguf.part"),
            &dir.join("second.gguf"),
            &assets[1].sha256,
            "second",
            &cancel,
            &|_| {},
        )
        .unwrap();
        let ready = inspect(dir, &assets).unwrap();
        assert!(ready.ready);
        assert_eq!(
            (ready.remaining, ready.restart, ready.required_bytes),
            (0, 0, 0)
        );
        assert!(previously_managed(&ready.path, &assets[0]));
        fs::write(&ready.path, b"bad").unwrap();
        assert!(!inspect(dir, &assets).unwrap().ready);
        assert!(previously_managed(&ready.path, &assets[0]));
        fs::rename(&ready.path, dir.join("kept")).unwrap();
        fs::write(&ready.path, b"user").unwrap();
        assert!(!previously_managed(&ready.path, &assets[0]));
        assert_eq!(inspect(dir, &assets).unwrap_err(), CONFLICT);
        assert_eq!(fs::read(&ready.path).unwrap(), b"user");
    }

    #[test]
    fn a06_repairs_multiple_bad_shards_in_one_replan_without_moving_user_files() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        let cancel = AtomicBool::new(false);
        let assets = [
            "bad.gguf",
            "short.gguf",
            "resume.gguf",
            "good.gguf",
            "complete.gguf",
        ]
        .map(|name| shard(name, 3));
        for a in &assets[..2] {
            let path = dir.join(&a.file);
            fs::write(&path, b"abc").unwrap();
            write_verified_marker(&path, &a.sha256).unwrap();
            fs::write(&path, if a.file == "bad.gguf" { "bad" } else { "a" }).unwrap();
            fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(std::time::UNIX_EPOCH + Duration::from_secs(1))
                .unwrap();
        }
        fs::write(dir.join("resume.gguf.part"), b"xyz").unwrap();
        fs::write(dir.join("good.gguf"), b"abc").unwrap();
        fs::write(dir.join("complete.gguf.part"), b"abc").unwrap();
        assert_eq!(
            verify_local(dir, &assets, &cancel, &|_| {}).unwrap_err(),
            CHANGED
        );
        let after = inspect(dir, &assets).unwrap();
        assert_eq!(
            (after.remaining, after.restart, after.required_bytes),
            (9, 9, 9)
        );
        for a in &assets[3..] {
            assert!(verified_local_asset(dir, &a.file, 3, &a.sha256));
        }
        let isolated = fs::read_dir(dir)
            .unwrap()
            .flatten()
            .filter_map(|d| fs::read(d.path().join("payload")).ok())
            .collect::<Vec<_>>();
        for bytes in ["bad", "a", "xyz"] {
            assert!(isolated.iter().any(|v| v.as_slice() == bytes.as_bytes()));
        }
        for a in &assets[..3] {
            fs::write(part_of(&dir.join(&a.file)), b"abc").unwrap();
        }
        let saved = verify_local(dir, &assets, &cancel, &|_| {}).unwrap();
        assert_eq!(saved, [3, 3, 3, 3, 3]);
        assert!(inspect(dir, &assets).unwrap().ready);
        fs::rename(dir.join("bad.gguf"), dir.join("retained")).unwrap();
        fs::write(dir.join("bad.gguf"), b"xxx").unwrap();
        assert!(verify_local(dir, &assets, &cancel, &|_| {})
            .unwrap_err()
            .starts_with("[WEIGHTS_FILE_CONFLICT]"));
        assert_eq!(fs::read(dir.join("bad.gguf")).unwrap(), b"xxx");
        assert_eq!(fs::read(dir.join("retained")).unwrap(), b"abc");
        cancel.store(true, Ordering::Release);
        assert_eq!(
            verify_local(dir, &assets, &cancel, &|_| {}).unwrap_err(),
            CANCELLED
        );
    }

    #[test]
    fn alias_reuse_checks_bytes_and_never_mutates_the_source() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("shared.gguf");
        let candidate = shard("independent.gguf", 3);
        let cancel = AtomicBool::new(false);
        fs::write(&source, b"bad").unwrap();
        assert!(reuse_alias(&source, root.path(), &candidate, &cancel, &|_| {}).is_err());
        assert!(!root.path().join(&candidate.file).exists());
        fs::write(&source, b"abc").unwrap();
        reuse_alias(&source, root.path(), &candidate, &cancel, &|_| {}).unwrap();
        assert!(inspect(root.path(), &[candidate]).unwrap().ready);
        fs::write(root.path().join("independent.gguf"), b"new").unwrap();
        assert_eq!(fs::read(&source).unwrap(), b"abc");
    }

    #[test]
    fn a06_retries_have_one_budget_across_origins_and_never_retry_a_bad_digest() {
        let cancel = AtomicBool::new(false);
        let origins = sources::download_endpoints();
        let mut calls = vec![];
        let error = retry(&origins, &cancel, |subset| {
            assert_eq!(subset.len(), 1);
            calls.push(subset[0].clone());
            Err("[WEIGHTS_DOWNLOAD_INTERRUPTED] simulated outage".into())
        })
        .unwrap_err();
        assert!(error.starts_with("[WEIGHTS_DOWNLOAD_INTERRUPTED]"));
        assert_eq!(
            calls,
            [
                &origins[0],
                &origins[0],
                &origins[0],
                &origins[1],
                &origins[2]
            ]
            .map(String::clone)
        );
        let mut bad = 0;
        retry(&origins, &cancel, |_| {
            bad += 1;
            Err("[WEIGHTS_SHA256_MISMATCH] fixture".into())
        })
        .unwrap_err();
        assert_eq!(bad, 1);
        let mut failover = vec![];
        retry(&origins, &cancel, |source| {
            failover.push(source[0].clone());
            if source[0] == origins[0] {
                Err("[WEIGHTS_BAD_RANGE] fixture".into())
            } else {
                Ok(())
            }
        })
        .unwrap();
        assert_eq!(failover, origins[..2]);
        let mut attempts = 0;
        assert_eq!(
            retry(&origins, &cancel, |_| {
                attempts += 1;
                cancel.store(true, Ordering::Release);
                Err("[WEIGHTS_DOWNLOAD_INTERRUPTED] cancelled".into())
            })
            .unwrap_err(),
            CANCELLED
        );
        assert_eq!(attempts, 1);
    }
}
