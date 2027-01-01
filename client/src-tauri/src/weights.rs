//! Desktop model downloads. The native deployment job selects a package and
//! checks every path, revision, size and digest against the pinned catalog.
//!
//! Reuse local files before Hugging Face, HF Mirror and finally ModelScope.
//! The last source requires its own matching revision. All sources share the
//! pinned .part prefix. Publish only after full verification.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter};

mod conversions;
pub(crate) mod lock;
mod profile;
mod sources;
pub(crate) use lock::DirectoryLock;
pub(crate) use profile::{inventory, prepare_profile, Inventory};
/// A single lock protects the complete split set until the task exits.
/// Cancellation marks the task but does not prematurely release the files.
struct ActiveTransfer {
    id: String,
    paths: BTreeSet<PathBuf>,
    cancel: Arc<AtomicBool>,
}

static ACTIVE: Mutex<Vec<ActiveTransfer>> = Mutex::new(Vec::new());

pub(crate) fn register(id: &str, paths: BTreeSet<PathBuf>) -> Result<Arc<AtomicBool>, String> {
    let cancel = Arc::new(AtomicBool::new(false));
    register_with(id, paths, cancel.clone())?;
    Ok(cancel)
}

fn register_with(id: &str, paths: BTreeSet<PathBuf>, cancel: Arc<AtomicBool>) -> Result<(), String> {
    // Canonicalize only the parent, never a leaf symlink. A selected folder
    // can also be addressed through a junction or an OS temporary alias.
    let paths: BTreeSet<_> = paths.into_iter().map(|p| {
        for parent in p.ancestors().skip(1) {
            if let Ok(dir) = parent.canonicalize() {
                return dir.join(p.strip_prefix(parent).expect("ancestor is a prefix"));
            }
        }
        p
    }).collect();
    let mut active = ACTIVE.lock().unwrap();
    if active.iter().any(|task| task.id == id || !task.paths.is_disjoint(&paths)) {
        return Err("This file is still in use. Wait for the previous transfer to stop.".into());
    }
    active.push(ActiveTransfer { id: id.into(), paths, cancel });
    Ok(())
}

pub(crate) fn unregister(id: &str) {
    ACTIVE.lock().unwrap().retain(|task| task.id != id);
}

struct Reservation(String);
impl Drop for Reservation {
    fn drop(&mut self) { unregister(&self.0); }
}

fn pinned(value: &str, length: usize) -> bool {
    value.len() == length && value.bytes().all(|c| c.is_ascii_hexdigit())
}

/// Complete, partial or absent. The front end uses this to decide what the
/// download button says.
#[derive(serde::Serialize)]
pub struct WeightsState {
    /// Absolute path of the final file (always provided, present or not: the
    /// front end uses it to fill in ggufPath).
    path: String,
    /// The final file exists and is no smaller than the **lower bound** (see the
    /// comment on `expect_bytes`).
    complete: bool,
    /// Bytes already on disk (from the complete file or the .part, whichever exists).
    have_bytes: u64,
    /// Only a .part can be resumed. A short final file is not a prefix.
    partial_bytes: u64,
    /// The file has passed the SHA-256 gate against the hash the caller expects
    /// (or no hash is expected — an unpinned manifest has nothing to verify).
    /// `complete && !verified` means: run `weights_verify` before serving.
    verified: bool,
}

/// Where to download when the user has not set a directory in settings.
///
/// No `dirs`-style dependency: on all three platforms the home directory is one
/// of these two environment variables, and adding a crate for one line of logic
/// is not worth it (bundle size is a hard constraint). If neither is available we
/// fall back to `models/` under the current directory -- ugly, but better than
/// returning an empty string and writing the download to the filesystem root.
#[tauri::command]
pub fn weights_default_dir() -> String {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_default();
    if home.is_empty() {
        return "models".into();
    }
    PathBuf::from(home)
        .join(".idletoken")
        .join("models")
        .to_string_lossy()
        .into_owned()
}

// WARNING: `expect_bytes` is a **lower bound, not the file size**.
//
// It comes from the manifest's `layer_weight_bytes + shared_weight_bytes`, which
// counts **tensor data only** and excludes the GGUF header and metadata (tensor
// directory, kv metadata, tokenizer vocabulary, alignment padding).
// Measured one by one against the real server on 2026-08-08, the declared value
// is invariably **5-11 MB smaller than the actual file** (5.33 MB for DSv4, about
// 11 MB for the Qwen family, whose vocabulary metadata is larger):
//
// ```text
//   qwen3.5-4b   manifest 2,729,969,664   server 2,740,937,888
//   dsv4-flash   manifest 86,714,777,664  server 86,720,111,488
// ```
//
// Hence `>=` here and **not** `==`, and this is not a casually loose comparison:
// **changing it to `==` would make the completeness test permanently false**,
// while looking very much like a bug fix.
//
// Real completeness is guaranteed by the download path, which renames `.part` to
// the final name only after validating against the total length from the server's
// Content-Range. This lower bound only rejects obviously truncated files -- for
// instance one copied in half-finished from elsewhere.
/// Downloads nothing; only answers "how far along is this file on this machine".
#[tauri::command]
pub fn weights_state(
    dest_dir: String,
    file: String,
    expect_bytes: u64,
    expect_sha256: String,
) -> Result<WeightsState, String> {
    if !crate::local_package::asset(&file)
        .is_some_and(|a| a.bytes == expect_bytes && a.sha256 == expect_sha256)
    {
        return Err("[WEIGHTS_ASSET_INVALID] Unknown catalog file or pin".into());
    }
    Ok(inspect_file(dest_dir, file, expect_bytes, expect_sha256))
}

fn inspect_file(dest_dir: String, file: String, expect_bytes: u64, expect_sha256: String) -> WeightsState {
    let final_path = PathBuf::from(&dest_dir).join(&file);
    let part_path = part_of(&final_path);
    let curated = crate::local_package::asset(&file);
    let final_len = fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
    let part_len = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
    // A `.part` present means last time did not finish (the download path renames
    // only after validation), so it always counts as incomplete.
    // Otherwise: the final file exists and is no smaller than the lower bound.
    // expect_bytes==0 means the manifest does not state it, and then "it exists,
    // so it is complete" is the best judgment we can offer.
    let complete = if let Some(asset) = &curated {
        !part_path.exists() && final_len == asset.bytes
            && check_destination(Path::new(&dest_dir), &file).is_ok()
    } else {
        part_len == 0 && final_len > 0 && (expect_bytes == 0 || final_len >= expect_bytes)
    };
    // Cheap check only — this command must stay instant, so it consults the
    // marker written by a past verification, never the file contents. A
    // complete-but-unverified file is the caller's cue to run weights_verify.
    let verified = complete && match curated {
        Some(a) => a.sha256 == expect_sha256 && marker_matches(&final_path, &a.sha256),
        None => expect_sha256.is_empty() || marker_matches(&final_path, &expect_sha256),
    };
    WeightsState {
        path: final_path.to_string_lossy().into_owned(),
        complete,
        have_bytes: if final_len > 0 { final_len } else { part_len },
        partial_bytes: part_len,
        verified,
    }
}

/// One bounded, read-only pass over the curated candidates. No directory
/// walk, legacy-file adoption, hash computation, or network access.
#[tauri::command]
pub async fn catalog_files(
    dir: String,
    files: Vec<(String, u64, String)>,
) -> Result<Vec<WeightsState>, String> {
    if files.len() > 4096 || files.iter().any(|(name, _, _)| {
        name.is_empty() || Path::new(name).components().any(|c| !matches!(c, Component::Normal(_)))
    }) {
        return Err("Invalid model bundle".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        let root = if dir.is_empty() { weights_default_dir() } else { dir };
        files.into_iter().map(|(file, size, sha)| {
            weights_state(root.clone(), file, size, sha)
        }).collect::<Result<Vec<_>, String>>()
    }).await.map_err(|e| e.to_string())?
}

/// Request cancellation of a download. The `.part` already on disk is kept, and
/// the next attempt resumes from it.
#[tauri::command]
pub fn weights_cancel(id: String) -> bool {
    let a = ACTIVE.lock().unwrap();
    match a.iter().find(|task| task.id == id) {
        Some(task) => {
            task.cancel.store(true, Ordering::SeqCst);
            true
        }
        None => false,
    }
}

fn part_of(final_path: &Path) -> PathBuf {
    let mut s = final_path.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

/// Sidecar recording the SHA-256 this exact file was verified against, so the
/// serve path does not have to re-hash tens of gigabytes on every startup.
/// The marker is written only after a full hash matched the manifest; deleting
/// it costs nothing but a one-time re-verification.
fn marker_of(final_path: &Path) -> PathBuf {
    let mut s = final_path.as_os_str().to_os_string();
    s.push(".sha256");
    PathBuf::from(s)
}

/// A cached digest belongs to a particular file, not just its path. Old digest-
/// only markers trigger one real verification when upgrading. This avoids
/// trusting a replaced or edited weight file with a stale neighboring marker.
#[derive(serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub(crate) struct WeightFingerprint {
    bytes: u64,
    modified_secs: u64,
    modified_nanos: u32,
    identity: String,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct WeightVerification {
    version: u32,
    sha256: String,
    file: WeightFingerprint,
}

fn modified_time(md: &fs::Metadata) -> Result<Duration, String> {
    md.modified()
        .map_err(|e| format!("cannot read file timestamp: {e}"))?
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| format!("invalid file timestamp: {e}"))
}

// Observe identity, content time and metadata change time on the same object.
// A rename may update the change time, but must preserve the file ID, length
// and last write time. A reused path alone never carries a successful hash.
fn observe_weight(path: &Path) -> Result<(WeightFingerprint, Duration), String> {
    #[cfg(windows)]
    let (md, identity, changed) = lock::weight_file(path)?;
    #[cfg(not(windows))]
    let md = fs::symlink_metadata(path)
        .map_err(|e| format!("cannot inspect {}: {e}", path.display()))?;
    if !md.is_file() || metadata_is_link(&md) {
        return Err(format!("weights are not a regular file: {}", path.display()));
    }
    let modified = modified_time(&md)?;
    #[cfg(unix)]
    let (identity, changed) = {
        use std::os::unix::fs::MetadataExt;
        if md.ino() == 0 || md.ctime() < 0 || !(0..1_000_000_000).contains(&md.ctime_nsec()) {
            return Err("invalid weight identity".into());
        }
        (
            format!("{}:{}:{}:{}", md.dev(), md.ino(), md.ctime(), md.ctime_nsec()),
            Duration::new(md.ctime() as u64, md.ctime_nsec() as u32),
        )
    };
    #[cfg(not(any(unix, windows)))]
    let (identity, changed) = (format!("{:?}", md.created().ok()), modified);
    Ok((WeightFingerprint {
        bytes: md.len(),
        modified_secs: modified.as_secs(),
        modified_nanos: modified.subsec_nanos(),
        identity,
    }, changed))
}

pub(crate) fn weight_fingerprint(path: &Path) -> Result<WeightFingerprint, String> {
    observe_weight(path).map(|(file, _)| file)
}

impl WeightFingerprint {
    fn same_object(&self, other: &Self) -> bool {
        self.identity.split(':').take(2).eq(other.identity.split(':').take(2))
    }

    fn same_rename(&self, other: &Self) -> bool {
        self.same_object(other)
            && self.bytes == other.bytes
            && self.modified_secs == other.modified_secs
            && self.modified_nanos == other.modified_nanos
    }

    // An ordinary write can leave both clocks unchanged within a filesystem
    // tick. Observe a later change-time tick on the same volume. A preserved
    // (even future) mtime must not alias the receipt timestamp either.
    fn separate_tick(&self, changed: Duration, receipt: Duration) -> bool {
        receipt > changed
            && (receipt.as_secs(), receipt.subsec_nanos()) != (self.modified_secs, self.modified_nanos)
    }
}

pub(crate) fn verified_local_asset(root: &Path, file: &str, bytes: u64, digest: &str) -> bool {
    let path = root.join(file);
    check_destination(root, file).is_ok()
        && fs::symlink_metadata(&path).is_ok_and(|m| m.is_file() && m.len() == bytes)
        && !part_of(&path).exists() && marker_matches(&path, digest)
}

fn cached_fingerprint(path: &Path, digest: &str) -> Option<WeightFingerprint> {
    let receipt = marker_of(path);
    let md = fs::symlink_metadata(&receipt).ok()?;
    if !md.is_file() || metadata_is_link(&md) || md.len() > 4096 {
        return None;
    }
    let stamp = modified_time(&md).ok()?;
    let raw = fs::read(&receipt).ok()?;
    let marker: WeightVerification = serde_json::from_slice(&raw).ok()?;
    if marker.version != 1 || !marker.sha256.eq_ignore_ascii_case(digest) {
        return None;
    }
    let (file, changed) = observe_weight(path).ok()?;
    (file == marker.file && file.separate_tick(changed, stamp)).then_some(file)
}

fn marker_matches(path: &Path, digest: &str) -> bool {
    cached_fingerprint(path, digest).is_some()
}

const VERIFY_CHANGED: &str =
    "[WEIGHTS_CHANGED_DURING_VERIFY] weights changed during verification; check them again";
const RECEIPT_UNAVAILABLE: &str = "DISK_UNAVAILABLE";

// The OS assigns the time. Never choose a timestamp to manufacture a match.
// Close the writer first (Windows), and retry only on a clock collision.
// The bounded delay is on the verification worker, never in a catalog scan.
fn after_file_tick(
    path: &Path,
    file: &WeightFingerprint,
    changed: Duration,
    contents: &[u8],
    cancel: &AtomicBool,
) -> Result<tempfile::TempPath, String> {
    let parent = path.parent().ok_or(RECEIPT_UNAVAILABLE)?;
    let start = Instant::now();
    let mut backoff = Duration::from_millis(1);
    loop {
        if cancel.load(Ordering::Acquire) {
            return Err("verification cancelled".into());
        }
        let mut tmp = tempfile::NamedTempFile::new_in(parent).map_err(|_| RECEIPT_UNAVAILABLE)?;
        tmp.write_all(contents).map_err(|_| RECEIPT_UNAVAILABLE)?;
        if !contents.is_empty() {
            tmp.as_file().sync_all().map_err(|_| RECEIPT_UNAVAILABLE)?;
        }
        let closed = tmp.into_temp_path();
        let md = fs::symlink_metadata(&closed).map_err(|_| RECEIPT_UNAVAILABLE)?;
        if !md.is_file() || metadata_is_link(&md) || md.len() != contents.len() as u64 {
            return Err(VERIFY_CHANGED.into());
        }
        if file.separate_tick(changed, modified_time(&md)?) {
            return Ok(closed);
        }
        if start.elapsed() >= Duration::from_millis(2200) {
            return Err(RECEIPT_UNAVAILABLE.into());
        }
        drop(closed);
        std::thread::sleep(backoff);
        backoff = (backoff * 2).min(Duration::from_millis(50));
    }
}

// Separate recent writes from the start of the hash as well as publication.
// Component checks use stable_file_sha256 directly and never write a probe.
fn verify_weight_bytes(
    path: &Path,
    id: &str,
    cancel: &AtomicBool,
    emit: &dyn Fn(serde_json::Value),
) -> Result<(String, WeightFingerprint), String> {
    let (before, changed) = observe_weight(path)?;
    drop(after_file_tick(path, &before, changed, &[], cancel)?);
    let digest = file_sha256(path, id, cancel, emit)?;
    if before != weight_fingerprint(path)? {
        return Err(VERIFY_CHANGED.into());
    }
    Ok((digest, before))
}

fn publish_receipt(
    path: &Path,
    digest: &str,
    verified: &WeightFingerprint,
    renamed: bool,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let (file, changed) = observe_weight(path)?;
    if !(file == *verified || (renamed && file.same_rename(verified))) {
        return Err(VERIFY_CHANGED.into());
    }
    let marker = WeightVerification {
        version: 1,
        sha256: digest.to_ascii_lowercase(),
        file,
    };
    let encoded = serde_json::to_vec(&marker).map_err(|e| e.to_string())?;
    let tmp = after_file_tick(path, &marker.file, changed, &encoded, cancel)?;
    if marker.file != weight_fingerprint(path)? {
        return Err(VERIFY_CHANGED.into());
    }
    if cancel.load(Ordering::Acquire) {
        return Err("verification cancelled".into());
    }
    tmp.persist(marker_of(path)).map_err(|_| RECEIPT_UNAVAILABLE)?;
    Ok(())
}

#[cfg(test)]
fn write_verified_marker(path: &Path, digest: &str) -> Result<(), String> {
    publish_receipt(path, digest, &weight_fingerprint(path)?, false, &AtomicBool::new(false))
}

pub(crate) fn stable_file_sha256(
    path: &Path,
    id: &str,
    cancel: &AtomicBool,
    emit: &dyn Fn(serde_json::Value),
) -> Result<String, String> {
    let before = weight_fingerprint(path)?;
    let digest = file_sha256(path, id, cancel, emit)?;
    if before != weight_fingerprint(path)? {
        return Err(VERIFY_CHANGED.into());
    }
    Ok(digest)
}

/// Stream a file through SHA-256 with progress events and cancellation.
/// Hashing an 80 GiB model takes minutes; doing it silently looks like a hang.
fn file_sha256(
    path: &Path,
    id: &str,
    cancel: &AtomicBool,
    emit: &dyn Fn(serde_json::Value),
) -> Result<String, String> {
    let total = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let mut f = fs::File::open(path)
        .map_err(|e| format!("cannot open {} for verification: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20]; // 1 MiB, same unit as the download loop
    let mut done = 0u64;
    let mut last_emit = Instant::now();
    loop {
        if cancel.load(Ordering::SeqCst) {
            return Err("verification cancelled".into());
        }
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read failed while verifying {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        done += n as u64;
        if last_emit.elapsed() >= Duration::from_millis(400) {
            emit(serde_json::json!({
                "id": id, "kind": "progress",
                "phase": "verifying",
                // "[CODE] detail" — localized by the UI (ERROR_KEYS in i18n.ts).
                "note": "[WEIGHTS_VERIFYING] checking the file hash against the manifest",
                // `have` / `total` preserve the standalone-verify contract.
                // A split-model download additionally rewrites those two to
                // the monotonic whole-model download position; these phase
                // fields keep the actual hash pass visible without making the
                // download bar walk the same bytes a second time.
                "have": done, "total": total,
                "phaseHave": done, "phaseTotal": total
            }));
            last_emit = Instant::now();
        }
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// The single gate between "bytes on disk" and "a file this client will serve":
/// when the manifest pins a hash, nothing is promoted to the final name without
/// matching it. A damaged shard is removed from the resume path. No final
/// file is ever overwritten, and unrelated shards stay usable.
fn promote_verified(
    part_path: &Path,
    final_path: &Path,
    expect_sha256: &str,
    id: &str,
    cancel: &AtomicBool,
    emit: &dyn Fn(serde_json::Value),
) -> Result<(), String> {
    let verified = if !expect_sha256.is_empty() {
        let (got, file) = verify_weight_bytes(part_path, id, cancel, emit)?;
        if !got.eq_ignore_ascii_case(expect_sha256) {
            profile::quarantine(part_path)?;
            return Err(format!(
                "[WEIGHTS_SHA256_MISMATCH] The downloaded file does not match the curated model (got {got}, manifest says {expect_sha256}). The damaged shard was isolated."
            ));
        }
        Some(file)
    } else {
        None
    };
    if cancel.load(Ordering::Acquire) {
        return Err("cancelled (partial file preserved)".into());
    }
    // A prior installation (or a user copy) must survive a racing rename.
    let temp = tempfile::TempPath::try_from_path(part_path)
        .map_err(|_| "[WEIGHTS_ASSET_INVALID] Missing verified partial")?;
    if let Err(e) = temp.persist_noclobber(final_path) {
        let _ = e.path.keep();
        return Err("[WEIGHTS_FILE_CONFLICT] Cannot promote without overwriting an existing file".into());
    }
    if let Some(file) = verified {
        // Keep the promoted file. A retry after restoring write access can
        // verify it locally without fetching any shard a second time.
        publish_receipt(final_path, expect_sha256, &file, true, cancel)?;
    }
    Ok(())
}

/// Verify an already-promoted file (downloaded by an older client or by
/// `model_fetch.sh`, which never passes through the promotion gate). Fast path
/// is the marker; the full hash runs once and leaves one behind.
fn ensure_final_verified(
    final_path: &Path,
    expect_sha256: &str,
    id: &str,
    cancel: &AtomicBool,
    emit: &dyn Fn(serde_json::Value),
) -> Result<(), String> {
    if expect_sha256.is_empty() {
        return Ok(());
    }
    if marker_matches(final_path, expect_sha256) {
        return Ok(());
    }
    let (got, file) = verify_weight_bytes(final_path, id, cancel, emit)?;
    if !got.eq_ignore_ascii_case(expect_sha256) {
        // The final path may belong to a different approved revision.
        // Keep even unrecognized bytes intact until the user removes them.
        return Err("[WEIGHTS_FILE_CONFLICT] Existing file does not match this revision".into());
    }
    // A missing receipt would be mistaken for a concurrent replacement
    // and cause a second full pass over the same multi-GB file.
    publish_receipt(final_path, expect_sha256, &file, false, cancel)
}

/// One logical model sitting in the model folder. A split GGUF is one row,
/// even though it occupies several files in a repository subdirectory.
#[derive(serde::Serialize)]
pub struct StoredWeights {
    /// Primary GGUF path, relative to the configured model folder and using
    /// forward slashes. For a split set this is its `00001-of-N` member.
    pub file: String,
    /// Every GGUF member actually present (finished or `.part`), also relative
    /// to the model folder. The delete command receives this exact allow-list.
    pub files: Vec<String>,
    pub bytes: u64,
    /// An unfinished `.part`, or a split set with one or more members missing.
    pub partial: bool,
}

#[derive(Default)]
struct StoredWeightGroup {
    file: String,
    files: BTreeSet<String>,
    bytes: u64,
    has_partial: bool,
    split_total: u32,
    split_parts: BTreeSet<u32>,
}

#[cfg(windows)]
pub(crate) fn metadata_is_link(md: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
    md.file_type().is_symlink() || md.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

#[cfg(not(windows))]
pub(crate) fn metadata_is_link(md: &fs::Metadata) -> bool {
    md.file_type().is_symlink()
}

fn relative_for_ui(path: &Path) -> String {
    path.components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// Parse `name-00002-of-00003.gguf` without assuming a particular model,
/// quantization, number of digits, or repository directory. The returned key
/// names part one so the front end can resolve the set against its manifest.
fn split_gguf_key(rel: &str) -> Option<(String, u32, u32)> {
    let (parent, leaf) = rel.rsplit_once('/').unwrap_or(("", rel));
    let body = leaf.strip_suffix(".gguf")?;
    let (left, total_s) = body.rsplit_once("-of-")?;
    let (prefix, part_s) = left.rsplit_once('-')?;
    if part_s.is_empty()
        || total_s.is_empty()
        || !part_s.bytes().all(|b| b.is_ascii_digit())
        || !total_s.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let part = part_s.parse::<u32>().ok()?;
    let total = total_s.parse::<u32>().ok()?;
    if part == 0 || total == 0 || part > total {
        return None;
    }
    let first = format!(
        "{prefix}-{:0width$}-of-{total_s}.gguf",
        1,
        width = part_s.len()
    );
    let key = if parent.is_empty() {
        first
    } else {
        format!("{parent}/{first}")
    };
    Some((key, part, total))
}

// Only directories created by the bundled converter belong to a model.
// A similarly named user folder, junction or symlink is never a deletion target.
fn prepared_cache(path: &Path) -> Option<PathBuf> {
    if !crate::local_package::owns_cache(path) {
        return None;
    }
    let cache = append_suffix(path, ".it-cache");
    let marker = cache.join(".idletoken-prepared");
    let dir = fs::symlink_metadata(&cache).ok()?;
    if !dir.is_dir() || !owned_by_user(&dir) || metadata_is_link(&dir) {
        return None;
    }
    let md = fs::symlink_metadata(&marker).ok()?;
    if !md.is_file() || metadata_is_link(&md) || md.len() != b"IdleToken-Qwen4-v1".len() as u64
        || fs::read(marker).ok()? != b"IdleToken-Qwen4-v1" {
        return None;
    }
    Some(cache)
}

fn cache_bytes(dir: &Path, depth: usize) -> u64 {
    if depth > 16 { return 0; }
    let Ok(entries) = fs::read_dir(dir) else { return 0 };
    let mut total = 0u64;
    for item in entries.flatten() {
        let Ok(md) = fs::symlink_metadata(item.path()) else { continue };
        if metadata_is_link(&md) { continue; }
        if md.is_dir() {
            total = total.saturating_add(cache_bytes(&item.path(), depth + 1));
        } else if md.is_file() {
            total = total.saturating_add(md.len());
        }
    }
    total
}

fn collect_weight_files(root: &Path, dir: &Path, depth: usize, out: &mut Vec<(String, u64, bool)>) {
    // Model repositories use one quantization directory. The bound is only a
    // defence against a pathological directory tree; it is not a product
    // assumption about a particular model layout.
    if depth > 32 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let path = entry.path();
        let Ok(md) = fs::symlink_metadata(&path) else {
            continue;
        };
        // Do not follow a symlink/junction placed inside the model folder. The
        // configured folder itself may be a junction (a normal Windows disk
        // migration), but a nested reparse point could escape the delete root
        // or create a recursive scan.
        if metadata_is_link(&md) {
            continue;
        }
        if md.is_dir() {
            if path.file_name().and_then(|s| s.to_str()).is_some_and(|s| s.ends_with(".it-cache")) {
                continue;
            }
            collect_weight_files(root, &path, depth + 1, out);
            continue;
        }
        if !md.is_file() {
            continue;
        }
        let Ok(rel_path) = path.strip_prefix(root) else {
            continue;
        };
        let rel = relative_for_ui(rel_path);
        let (base, partial) = match rel.strip_suffix(".part") {
            Some(b) => (b.to_string(), true),
            None => (rel, false),
        };
        if !base.ends_with(".gguf") && !crate::local_package::known_file(&base) {
            continue;
        }
        let extra = if partial { 0 } else {
            prepared_cache(&path).map_or(0, |cache| cache_bytes(&cache, 0))
        };
        out.push((base, md.len().saturating_add(extra), partial));
    }
}

/// What is actually on disk in the model folder.
///
/// A **scan**, not a lookup of the models we know about: the folder fills up
/// with precisions you tried once and moved away from, and with the leftovers
/// of a switch. Asking the manifests "is qwen3-8b/Q4_K_M here?" can only ever
/// find what we thought to ask for, which is exactly not the file you are
/// hunting when the disk is full.
#[tauri::command]
pub fn weights_list(dest_dir: String) -> Vec<StoredWeights> {
    let root = PathBuf::from(&dest_dir);
    let mut found = Vec::new();
    collect_weight_files(&root, &root, 0, &mut found);

    let mut groups: BTreeMap<String, StoredWeightGroup> = BTreeMap::new();
    for (base, bytes, partial) in found {
        let split = split_gguf_key(&base);
        let key = split
            .as_ref()
            .map(|v| v.0.clone())
            .unwrap_or_else(|| base.clone());
        let g = groups
            .entry(key.clone())
            .or_insert_with(|| StoredWeightGroup {
                file: key,
                ..StoredWeightGroup::default()
            });
        g.files.insert(base);
        g.bytes = g.bytes.saturating_add(bytes);
        g.has_partial |= partial;
        if let Some((_, part, total)) = split {
            g.split_total = total;
            g.split_parts.insert(part);
        }
    }

    let mut out: Vec<StoredWeights> = groups
        .into_values()
        .map(|g| {
            let partial = g.has_partial
                || (g.split_total > 0 && g.split_parts.len() != g.split_total as usize);
            StoredWeights {
                file: g.file,
                files: g.files.into_iter().collect(),
                bytes: g.bytes,
                partial,
            }
        })
        .collect();
    out.sort_by(|a, b| b.bytes.cmp(&a.bytes));
    out
}

// A portable catalog, including a Unix-built release, must never provision a
// Windows device or treat part of a conversion cache as an ordinary model.
pub(crate) fn reserved_component(part: &str) -> bool {
    if part.ends_with([' ', '.'])
        || part.contains(['<', '>', '"', '|', '?', '*', '\\', ':'])
        || part.chars().any(char::is_control) {
        return true;
    }
    let lowercase = part.to_ascii_lowercase();
    let stem = lowercase.split('.').next().unwrap_or("").trim_end_matches(' ');
    lowercase.ends_with(".it-cache")
        || matches!(stem, "aux" | "con" | "conin$" | "conout$" | "nul" | "prn")
        || stem.strip_prefix("com").or_else(|| stem.strip_prefix("lpt"))
            .is_some_and(|n| n.chars().count() == 1 && n.chars().all(|c| {
                c.is_ascii_digit() || matches!(c, '\u{b9}' | '\u{b2}' | '\u{b3}')
            }))
}

fn validate_weight_relative(file: &str) -> Result<PathBuf, String> {
    // The scanner emits this portable form on every OS. Keeping one accepted
    // separator makes the traversal rules identical in Windows and Unix tests.
    if file.is_empty() || file.contains('\\') || file.starts_with('/') {
        return Err(format!(
            "refusing to delete {file:?}: not a relative weights path"
        ));
    }
    let pieces: Vec<&str> = file.split('/').collect();
    if pieces
        .iter()
        .any(|p| p.is_empty() || reserved_component(p))
        || (!pieces.last().is_some_and(|p| p.ends_with(".gguf")) && !crate::local_package::known_file(file))
    {
        return Err(format!("refusing to delete {file:?}: not a weights path"));
    }
    let path = PathBuf::from(file);
    if path
        .components()
        .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(format!(
            "refusing to delete {file:?}: path leaves the model folder"
        ));
    }
    Ok(path)
}

/// Move a vision tower downloaded before towers had model-scoped names onto the
/// name this model now looks for. Returns true when something was renamed.
///
/// Called on the miss path of the presence probe, so the upgrade does not tell
/// a user with the file already on disk that they "need one more file" -- the
/// exact sentence that has been wrong twice before on this feature.
///
/// **Identity comes from the MARKER, never from a hash computed here.** This
/// runs on a UI path where a 900 MB hash would be a freeze, and the marker is
/// already the proof that this exact file passed the gate: it is written only
/// after a full hash matched. No marker (hand-copied file, older client) means
/// no rename -- the download path adopts that one, where hashing is expected
/// and has a progress bar.
///
/// Nothing is ever deleted or overwritten. Under the shared remote name the
/// file may belong to any of nine models, and a wrong guess here would destroy
/// another model's tower.
#[tauri::command]
pub fn weights_adopt(
    dest_dir: String,
    from: String,
    to: String,
    expect_bytes: u64,
    expect_sha256: String,
) -> bool {
    adopt_using(dest_dir, from, to, expect_bytes, expect_sha256, DirectoryLock::open)
}

fn adopt_using(
    dest_dir: String,
    from: String,
    to: String,
    expect_bytes: u64,
    expect_sha256: String,
    reserve: impl FnOnce(&Path) -> Result<DirectoryLock, String>,
) -> bool {
    // Legacy vision migration cannot rename a model, sidecar or conversion.
    if !from.starts_with("mmproj-") || !to.ends_with(&format!("-{from}"))
        || from.contains('/') || to.contains('/') || !pinned(&expect_sha256, 64)
        || crate::local_package::known_file(&from) || crate::local_package::known_file(&to)
        || check_destination(Path::new(&dest_dir), &from).is_err()
        || check_destination(Path::new(&dest_dir), &to).is_err()
        || expect_bytes == 0
    {
        return false;
    }
    let (Ok(rel_from), Ok(rel_to)) = (
        validate_weight_relative(&from),
        validate_weight_relative(&to),
    ) else {
        return false;
    };
    let root = PathBuf::from(&dest_dir);
    if !root.join(&rel_from).is_file() {
        return false;
    }
    let Ok(lease) = reserve(&root) else { return false };
    if check_destination(&root, &from).is_err() || check_destination(&root, &to).is_err() {
        return false;
    }
    let (src, dst) = (root.join(rel_from), root.join(rel_to));
    // Never overwrite: whatever is already under the new name is this model's
    // tower by construction, and it is the one that has been checked.
    if dst.exists() {
        return false;
    }
    // Exact size. The two 27B towers are 448 bytes apart, so `>=` would let one
    // stand in for the other right up to the hash gate.
    if fs::metadata(&src).map(|m| m.len()).unwrap_or(0) != expect_bytes {
        return false;
    }
    let Some(file) = cached_fingerprint(&src, &expect_sha256) else {
        return false;
    };
    if lease.check_root(&root).is_err() || fs::rename(&src, &dst).is_err() {
        return false;
    }
    // The marker travels with the file it certifies; leaving it behind would
    // bless whatever lands under the old name next.
    let _ = fs::remove_file(marker_of(&src));
    publish_receipt(&dst, &expect_sha256, &file, true, &AtomicBool::new(false)).is_ok()
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

pub(crate) fn owned_by_user(md: &fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // SAFETY: geteuid has no parameters or memory preconditions.
        md.uid() == unsafe { libc::geteuid() }
    }
    #[cfg(not(unix))]
    {
        let _ = md;
        true // Native filesystem ACLs govern mutation.
    }
}

#[cfg(test)]
fn remove_prepared(cache: &Path, receipts: &Path) -> Result<u64, String> {
    conversions::Removal::prepare(cache, receipts)?.remove()
}

/// Delete one logical model's weights from the folder. `files` is the exact
/// relative allow-list returned by `weights_list`; split sets are therefore
/// removed as one UI operation without teaching this disk-facing layer about
/// the curated manifest registry.
///
/// Returns the bytes freed. A file the OS will not let go of (Windows keeps a
/// loaded model open) comes back as an error the UI can show, rather than a
/// silent no-op that leaves the row on screen.
#[tauri::command]
pub fn weights_delete(app: AppHandle, dest_dir: String, files: Vec<String>) -> Result<u64, String> {
    if !matches!(crate::engine::current_state_str(&app), "stopped" | "crashed") {
        return Err("Stop the local service before removing weights".into());
    }
    let _idle = crate::distribution::Installation::idle(&app)?;
    let directory = DirectoryLock::open(Path::new(&dest_dir))?;
    let receipts = crate::local_package::plan_cache(&app)?.join("strata");
    delete_files(dest_dir, files, &receipts, &directory)
}

fn delete_files(
    dest_dir: String, files: Vec<String>, receipts: &Path, directory: &DirectoryLock,
) -> Result<u64, String> {
    if files.is_empty() {
        return Err("refusing to delete an empty weights set".into());
    }
    directory.protect_files(&files)?;
    let root = fs::canonicalize(&dest_dir)
        .map_err(|e| format!("cannot open model folder {dest_dir}: {e}"))?;
    directory.check_root(&root)?;
    let mut targets = BTreeSet::new();
    for file in &files {
        let rel = validate_weight_relative(file)?;
        let mut current = root.clone();
        for component in rel.components() {
            let Component::Normal(piece) = component else {
                unreachable!()
            };
            current.push(piece);
            if let Ok(md) = fs::symlink_metadata(&current) {
                if metadata_is_link(&md) {
                    return Err(format!(
                        "refusing to delete {file:?}: a symlink or junction leaves the model folder"
                    ));
                }
            }
        }
        if fs::symlink_metadata(&current).is_ok_and(|m| !owned_by_user(&m)) {
            return Err("Cannot remove another user’s weights".into());
        }
        targets.insert(current);
    }

    // Serialize only the check and reservation with downloads. Keep Cancel
    // responsive while removing a large cache tree.
    let paths = targets.iter().map(|p| part_of(p)).collect();
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let operation = format!("delete:{}", NEXT.fetch_add(1, Ordering::Relaxed));
    let _reservation = register(&operation, paths)?;
    let _release = Reservation(operation);
    let mut freed = 0u64;
    let mut errs: Vec<String> = Vec::new();
    let mut parents = BTreeSet::new();
    // Resolve every generation before removing anything. Keep the converter
    // locks until all source shards have been handled, across app instances.
    let conversions = targets.iter()
        .filter_map(|p| prepared_cache(p))
        .map(|cache| conversions::Removal::prepare(&cache, receipts))
        .collect::<Result<Vec<_>, _>>()?;
    directory.check_root(&root)?;
    for conversion in &conversions {
        freed = freed.saturating_add(conversion.remove()?);
    }
    for final_path in targets {
        if let Some(parent) = final_path.parent() {
            parents.insert(parent.to_path_buf());
        }
        // Verification/index sidecars belong to the same exact GGUF. Leaving
        // them behind both wastes space and can bless or describe a later file
        // that the sidecar never saw.
        for p in [
            final_path.clone(),
            part_of(&final_path),
            marker_of(&final_path),
            append_suffix(&final_path, ".idx"),
            append_suffix(&final_path, ".idx.gen"),
        ] {
            let Ok(md) = fs::symlink_metadata(&p) else {
                continue;
            };
            if metadata_is_link(&md) || !md.is_file() || !owned_by_user(&md) {
                errs.push(format!("{}: refusing unsafe or unowned file", p.display()));
                continue;
            }
            let len = md.len();
            match fs::remove_file(&p) {
                Ok(()) => freed = freed.saturating_add(len),
                Err(e) => errs.push(format!("{}: {e}", p.display())),
            }
        }
    }
    // Remove only newly-empty repository subdirectories. The root is a user
    // setting and must remain even after its last model is deleted.
    let mut parents: Vec<PathBuf> = parents.into_iter().collect();
    parents.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
    for mut p in parents {
        while p != root {
            if fs::remove_dir(&p).is_err() {
                break;
            }
            let Some(parent) = p.parent() else { break };
            p = parent.to_path_buf();
        }
    }
    if errs.is_empty() {
        Ok(freed)
    } else {
        Err(errs.join("; "))
    }
}

/// Convert one part's progress into the whole split model's progress story.
///
/// Download bytes are offset by the parts already complete. Verification is
/// different: the current part is already fully downloaded, and hashing merely
/// reads it back from local disk. Keep the whole-model download bar parked at
/// the end of that part while `phaseHave` / `phaseTotal` report the hash pass.
fn whole_model_progress(
    mut v: serde_json::Value,
    base: u64,
    declared_total: u64,
    part: u64,
    parts: u64,
) -> serde_json::Value {
    if let Some(o) = v.as_object_mut() {
        let verifying = o.get("phase").and_then(|x| x.as_str()) == Some("verifying");
        if verifying {
            if let Some(part_total) = o.get("phaseTotal").and_then(|x| x.as_u64()) {
                o.insert("have".into(), base.saturating_add(part_total).into());
            }
        } else if let Some(h) = o.get("have").and_then(|x| x.as_u64()) {
            o.insert("have".into(), base.saturating_add(h).into());
        }
        if declared_total > 0 {
            o.insert("total".into(), declared_total.into());
        }
        if parts > 1 {
            o.insert("part".into(), part.into());
            o.insert("parts".into(), parts.into());
        }
    }
    v
}

fn check_pin(repo: &str, revision: &str, remote: &str, local: &str, bytes: u64, hash: &str)
    -> Result<(), String>
{
    let name = if local.is_empty() { remote } else { local };
    if crate::local_package::asset(name).is_some_and(|a| {
        a.repo == repo && a.revision == revision && a.bytes == bytes && a.sha256 == hash
            && a.remote.as_deref().unwrap_or(&a.file) == remote
    }) {
        Ok(())
    } else {
        Err("[WEIGHTS_ASSET_INVALID] File does not match the selected catalog".into())
    }
}

// Check nested components as well as the three paths the downloader writes.
fn check_destination(root: &Path, name: &str) -> Result<(), String> {
    let mut path = root.to_path_buf();
    for component in validate_weight_relative(name)?.components() {
        path.push(component);
        if fs::symlink_metadata(&path).is_ok_and(|m| metadata_is_link(&m)) {
            return Err("[WEIGHTS_ASSET_INVALID] Linked model path".into());
        }
    }
    for leaf in [path.clone(), marker_of(&path), part_of(&path)] {
        if let Ok(m) = fs::symlink_metadata(leaf) {
            if metadata_is_link(&m) || !m.is_file() || !owned_by_user(&m) {
                return Err("[WEIGHTS_ASSET_INVALID] Invalid asset destination".into());
            }
            #[cfg(unix)]
            if std::os::unix::fs::MetadataExt::nlink(&m) != 1 {
                return Err("[WEIGHTS_ASSET_INVALID] Hard-linked asset destination".into());
            }
        }
    }
    Ok(())
}

/// Only append a byte range that starts exactly at our saved offset. A
/// partial response's Content-Length describes the slice, never the file.
pub(crate) fn response_range(
    headers: &reqwest::header::HeaderMap, content_length: Option<u64>,
) -> Option<(u64, u64, u64)> {
    if headers.get_all(reqwest::header::CONTENT_RANGE).iter().count() != 1 {
        return None;
    }
    let header = headers.get(reqwest::header::CONTENT_RANGE)?.to_str().ok()?;
    let (unit, range) = header.trim().split_once(' ')?;
    if !unit.eq_ignore_ascii_case("bytes") { return None; }
    let (bounds, total) = range.split_once('/')?;
    let (start, end) = bounds.split_once('-')?;
    if [start, end, total].iter().any(|s| !s.bytes().all(|b| b.is_ascii_digit())) {
        return None;
    }
    let (start, end, total) = (start.parse::<u64>().ok()?, end.parse::<u64>().ok()?,
                               total.parse::<u64>().ok()?);
    if start > end || end >= total ||
        content_length.is_some_and(|len| len != end - start + 1) {
        return None;
    }
    Some((start, end, total))
}

/// The filesystem transaction runs on a blocking worker, but a blocking
/// network read cannot observe Cancel while a server is silent. Poll the same
/// pinned future in short slices. Dropping it stops the actual transfer, with
/// no detached reader that could keep writing after a retry. The stall limit
/// is per operation so a healthy multi-hour transfer has no wall-clock limit.
pub(crate) fn transfer_io<T>(
    cancel: &AtomicBool,
    operation: impl std::future::Future<Output = Result<T, reqwest::Error>>,
) -> Result<T, String> {
    transfer_io_with_timeout(cancel, operation, Duration::from_secs(120))
}

fn transfer_io_with_timeout<T>(
    cancel: &AtomicBool,
    operation: impl std::future::Future<Output = Result<T, reqwest::Error>>,
    timeout: Duration,
) -> Result<T, String> {
    tauri::async_runtime::block_on(async {
        let mut pending = std::pin::pin!(operation);
        let started = Instant::now();
        loop {
            if cancel.load(Ordering::SeqCst) {
                return Err("cancelled (partial file preserved)".into());
            }
            match tokio::time::timeout(Duration::from_millis(150), pending.as_mut()).await {
                Ok(result) => return result.map_err(|e| format!(
                    "Download interrupted: {}. Partial file preserved.", e.without_url()
                )),
                Err(_) if started.elapsed() >= timeout => {
                    return Err("Download timed out. Partial file preserved. Retry to resume.".into());
                }
                Err(_) => continue,
            }
        }
    })
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn fetch_inner(
    id: &str, repo: &str, file: &str, save_as: &str, dest_dir: &str,
    expect_bytes: u64, expect_sha256: &str, revision: &str, origins: &[String],
    cancel: &AtomicBool, emit: &dyn Fn(serde_json::Value),
) -> Result<String, String> {
    let name = if save_as.is_empty() { file } else { save_as };
    let mut offset = fs::metadata(part_of(&Path::new(dest_dir).join(name)))
        .ok().map(|md| md.len()).filter(|n| *n <= expect_bytes).unwrap_or(0);
    fetch_shard(id, repo, file, save_as, dest_dir, expect_bytes, expect_sha256, revision,
        origins, &mut offset, cancel, emit, &mut || Ok(()))
}

#[allow(clippy::too_many_arguments)]
fn fetch_shard(
    id: &str,
    repo: &str,
    file: &str,
    // Local file name, when it must differ from the remote one. Empty = save
    // under `file`, which is what every weight download does.
    //
    // The vision towers need it: NINE curated models publish theirs as
    // `mmproj-F16.gguf` in their own repo, all different files (195 MB to
    // 927 MB, every digest distinct). Saving them under the remote name puts
    // them all on one path, so two vision models can never both be ready and
    // switching between them re-downloads up to 900 MB every time. Worse,
    // qwen3.5-27b and qwen3.8-27b differ by 448 bytes and the completeness
    // test is `on_disk >= expected` -- the wrong tower reads as present until
    // the hash gate catches it one step later.
    save_as: &str,
    dest_dir: &str,
    expect_bytes: u64,
    expect_sha256: &str,
    revision: &str,
    origins: &[String],
    offset: &mut u64,
    cancel: &AtomicBool,
    emit: &dyn Fn(serde_json::Value),
    before_write: &mut dyn FnMut() -> Result<(), String>,
) -> Result<String, String> {
    if cancel.load(Ordering::Acquire) {
        return Err("cancelled (partial file preserved)".into());
    }
    let dir = PathBuf::from(dest_dir);
    fs::create_dir_all(&dir)
        .map_err(|e| format!("cannot create the download directory {dest_dir}: {e}"))?;
    // The REMOTE name (`file`) still addresses the repo; only the local path
    // changes. Keeping the two separate is the whole point of `save_as`.
    let local_name = if save_as.is_empty() { file } else { save_as };
    let curated = crate::local_package::asset(local_name).is_some();
    if curated {
        check_destination(&dir, local_name)?;
    }
    let final_path = dir.join(local_name);
    let part_path = part_of(&final_path);

    // A complete copy already present is used -- downloaded by the script, or
    // finished on a previous run -- but only once it passes the hash gate
    // (script downloads never went through the promotion gate below).
    if let Ok(m) = fs::metadata(&final_path) {
        if curated && m.len() != expect_bytes {
            return Err("[WEIGHTS_FILE_CONFLICT] A different model already occupies this name".into());
        }
        if m.len() > 0 && (expect_bytes == 0 || m.len() >= expect_bytes) {
            ensure_final_verified(&final_path, expect_sha256, id, cancel, emit)?;
            // A verified final file supersedes an abandoned resume fragment.
            // Keeping it would make weights_state report incomplete forever.
            if part_path.exists() {
                profile::quarantine(&part_path)?;
            }
            return Ok(final_path.to_string_lossy().into_owned());
        }
    }

    // A tower downloaded by an older client sits under the REMOTE name, which
    // is where every vision model used to put its own. Adopt it -- rename, no
    // transfer -- but only on an exact hash match, which is proof it is this
    // model's tower and not one of the eight others called `mmproj-F16.gguf`.
    //
    // On a mismatch the file is left exactly where it is. It belongs to some
    // other model, whose own download will adopt it in turn; deleting it here
    // would make "fetch A" quietly destroy B's tower.
    if !curated && !save_as.is_empty() && !expect_sha256.is_empty() {
        let legacy = dir.join(file);
        // Exact size, not `>=`: the two 27B towers are 448 bytes apart, so a
        // loose comparison would send a 900 MB file through the hash for
        // nothing on every switch.
        let legacy_len = fs::metadata(&legacy).map(|m| m.len()).unwrap_or(0);
        if legacy != final_path && expect_bytes > 0 && legacy_len == expect_bytes {
            let adopt = if let Some(file) = cached_fingerprint(&legacy, expect_sha256) {
                Some(file)
            } else {
                match verify_weight_bytes(&legacy, id, cancel, emit) {
                    Ok((got, file)) => got.eq_ignore_ascii_case(expect_sha256).then_some(file),
                    // A cancel during the hash is still a cancel: falling
                    // through here would start the very transfer the user just
                    // stopped. Any other read failure just means "cannot
                    // adopt", and the normal download takes over.
                    Err(e) if cancel.load(Ordering::SeqCst) => return Err(e),
                    Err(_) => None,
                }
            };
            if let Some(file) = adopt.filter(|_| fs::rename(&legacy, &final_path).is_ok()) {
                let _ = fs::remove_file(marker_of(&legacy));
                publish_receipt(&final_path, expect_sha256, &file, true, cancel)?;
                return Ok(final_path.to_string_lossy().into_owned());
            }
        }
    }

    // A cancelled verification can leave a complete .part. The catalog
    // provides the exact size, so this case must work without any network.
    let total = expect_bytes;
    let saved = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
    let have = if saved > total { 0 } else { saved };
    // The offset is owned by this attempt. A missing, extended or truncated
    // partial must not silently authorize a larger transfer on any retry.
    if have != *offset {
        return Err("WEIGHTS_CHANGED".into());
    }
    if total > 0 && saved == total {
        promote_verified(&part_path, &final_path, expect_sha256, id, cancel, emit)?;
        return Ok(final_path.to_string_lossy().into_owned());
    }
    emit(serde_json::json!({
        "id": id, "kind": "probe", "phase": "probing", "have": have, "total": total
    }));
    if curated {
        crate::distribution::ensure_fetch()?;
    }
    let sources::Transfer { endpoint, response: mut resp } =
        sources::open(repo, file, revision, total, have, origins, cancel)?;
    if cancel.load(Ordering::SeqCst) {
        return Err("cancelled (partial file preserved)".into());
    }
    // Do not truncate even an oversized fragment until the replacement
    // source has returned valid headers and the local file is unchanged.
    if curated {
        crate::distribution::ensure_fetch()?;
        check_destination(&dir, local_name)?;
    }
    if fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0) != saved {
        return Err("[WEIGHTS_FILE_CONFLICT] Partial file changed during download".into());
    }
    if saved > total {
        emit(serde_json::json!({
            "id": id, "kind": "progress", "phase": "downloading",
            "note": "[WEIGHTS_PART_OVERRUN] invalid partial length, starting over",
            "have": 0u64, "total": total
        }));
    }
    emit(serde_json::json!({
        "id": id, "kind": "progress", "phase": "downloading", "endpoint": endpoint,
        "have": have, "total": total
    }));

    // Split-GGUF variants live in a SUBDIRECTORY of the model folder (the
    // manifest's file is e.g. "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf"),
    // and File::create does not create parents — so the one variant stored
    // under a subdir failed on every machine with "cannot create the download
    // file (os error 2)" while every flat-named quant downloaded fine
    // (measured 2026-08-24, BF16 on the DGX).
    if let Some(parent) = part_path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            format!(
                "cannot create the download directory {}: {e}",
                parent.display()
            )
        })?;
    }
    if curated {
        check_destination(&dir, local_name)?;
    }
    // Volume and directory identity can change while the request is waiting
    // for headers. Recheck before opening, appending or moving a saved prefix.
    before_write()?;
    if have == 0 && part_path.exists() {
        profile::quarantine(&part_path)?;
    }
    let mut options = fs::OpenOptions::new();
    if have > 0 { options.append(true); } else { options.write(true).create_new(true); }
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW);
    let mut f = options.open(&part_path).map_err(|e| format!("cannot open partial file: {e}"))?;
    let md = f.metadata().map_err(|e| e.to_string())?;
    if !md.is_file() || metadata_is_link(&md) || !owned_by_user(&md) || md.len() != have {
        return Err("[WEIGHTS_FILE_CONFLICT] Invalid partial file".into());
    }
    #[cfg(unix)]
    if std::os::unix::fs::MetadataExt::nlink(&md) != 1 {
        return Err("[WEIGHTS_ASSET_INVALID] Hard-linked partial file".into());
    }

    let mut done = have;
    let mut last_emit = Instant::now();
    while let Some(chunk) = transfer_io(cancel, resp.chunk()).map_err(|error| {
        if cancel.load(Ordering::SeqCst) { error }
        else { format!("[WEIGHTS_DOWNLOAD_INTERRUPTED] {error}") }
    })? {
        if cancel.load(Ordering::SeqCst) {
            let _ = f.flush();
            return Err(
                "cancelled (what has been downloaded is kept; the next attempt resumes)".into(),
            );
        }
        let n = chunk.len();
        if done.saturating_add(n as u64) > total {
            return Err("[WEIGHTS_BAD_RANGE] Response exceeds file length. Partial file preserved.".into());
        }
        f.write_all(&chunk)
            .map_err(|e| format!("write to disk failed: {e} (disk full?)"))?;
        done += n as u64;
        *offset = done;

        // Progress is emitted at most every 400 ms: one event per MiB would push
        // eighty thousand events to the front end over an 80 GiB download, and the
        // UI would be dragged down by its own progress bar.
        if last_emit.elapsed() >= Duration::from_millis(400) {
            emit(serde_json::json!({
                "id": id, "kind": "progress", "phase": "downloading",
                "have": done, "total": total,
                "endpoint": endpoint
            }));
            last_emit = Instant::now();
        }
    }
    f.sync_all()
        .map_err(|e| format!("write to disk failed: {e}"))?;
    drop(f);

    // Validation: rename only when the size checks out. Renaming a short file
    // means the next startup loads a partial file as complete weights.
    let got = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
    if got != total || done != total {
        return Err(format!(
            "[WEIGHTS_DOWNLOAD_INTERRUPTED] Received {got} of {total} bytes. Retry to resume."
        ));
    }
    promote_verified(&part_path, &final_path, expect_sha256, id, cancel, emit)?;
    Ok(final_path.to_string_lossy().into_owned())
}

/// Verify an already-downloaded file against the manifest hash without
/// downloading anything. This is the serve-path gate for files that predate
/// the promotion gate or came from `model_fetch.sh`. Progress arrives on the
/// same `weights-fetch` channel (kind "progress", note `[WEIGHTS_VERIFYING]`).
/// A mismatch stops the operation. Existing user files are preserved.
#[tauri::command]
pub async fn weights_verify(
    app: AppHandle,
    id: String,
    dest_dir: String,
    file: String,
    expect_sha256: String,
) -> Result<(), String> {
    check_destination(Path::new(&dest_dir), &file)?;
    if !crate::local_package::asset(&file).is_some_and(|a| a.sha256 == expect_sha256) {
        return Err("[WEIGHTS_ASSET_INVALID] Invalid weight or missing digest".into());
    }
    let final_path = PathBuf::from(&dest_dir).join(&file);
    let cancel = register(&id, BTreeSet::from([part_of(&final_path)]))?;
    let reservation = Reservation(id.clone());
    let id2 = id;
    let r = tauri::async_runtime::spawn_blocking(move || {
        // Closing the webview must not free a file still in use by the
        // blocking worker, or leave a stale in-process cancellation entry.
        let _reservation = reservation;
        let emit = |v: serde_json::Value| {
            let _ = app.emit("weights-fetch", v);
        };
        let out = (|| {
            let root = Path::new(&dest_dir);
            let directory = DirectoryLock::open(root)?;
            directory.protect_files(std::slice::from_ref(&file))?;
            check_destination(root, &file)?;
            directory.check_root(root)?;
            ensure_final_verified(&final_path, &expect_sha256, &id2, &cancel, &emit)
        })();
        match &out {
            Ok(()) => emit(serde_json::json!({
                "id": id2, "kind": "done",
                "path": final_path.to_string_lossy().into_owned()
            })),
            Err(e) if cancel.load(Ordering::SeqCst) => emit(serde_json::json!({
                "id": id2, "kind": "cancelled", "message": e
            })),
            Err(e) => emit(serde_json::json!({
                "id": id2, "kind": "error", "message": e
            })),
        }
        out
    })
    .await;
    match r {
        Ok(inner) => inner,
        Err(e) => Err(format!("verification task exited abnormally: {e}")),
    }
}

#[cfg(test)]
fn delete_fixture(dest_dir: String, files: Vec<String>) -> Result<u64, String> {
    let home = tempfile::tempdir().unwrap();
    let directory = DirectoryLock::open_in(Path::new(&dest_dir), home.path())?;
    let receipts = Path::new(&dest_dir).join("receipts");
    delete_files(dest_dir, files, &receipts, &directory)
}

/// Regression tests for split-model progress. A hash pass rereads bytes that
/// have already downloaded, so it gets its own counters and never rewinds the
/// whole-model transfer position.
#[cfg(test)]
mod progress_tests {
    use super::*;

    #[test]
    fn download_progress_is_offset_by_completed_parts() {
        let got = whole_model_progress(
            serde_json::json!({
                "kind": "progress", "phase": "downloading",
                "have": 20u64, "total": 50u64
            }),
            100,
            300,
            2,
            3,
        );
        assert_eq!(got["have"].as_u64(), Some(120));
        assert_eq!(got["total"].as_u64(), Some(300));
        assert_eq!(got["part"].as_u64(), Some(2));
        assert_eq!(got["parts"].as_u64(), Some(3));
    }

    #[test]
    fn verification_keeps_download_position_at_end_of_current_part() {
        let got = whole_model_progress(
            serde_json::json!({
                "kind": "progress", "phase": "verifying",
                "have": 7u64, "total": 50u64,
                "phaseHave": 7u64, "phaseTotal": 50u64
            }),
            100,
            300,
            2,
            3,
        );
        assert_eq!(got["have"].as_u64(), Some(150));
        assert_eq!(got["total"].as_u64(), Some(300));
        assert_eq!(got["phaseHave"].as_u64(), Some(7));
        assert_eq!(got["phaseTotal"].as_u64(), Some(50));
    }
}

/// Tests for the disk-facing half of "delete a model".
///
/// `weights_delete` takes relative paths from the front end and removes them,
/// so the guard on those paths is the only thing between a housekeeping feature
/// and an arbitrary-file-delete. It is pure path work plus the filesystem,
/// which means it can be tested here rather than argued about.
#[cfg(test)]
mod delete_tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering as O};

    static N: AtomicU32 = AtomicU32::new(0);

    /// A private directory for one test (no rand/time available here).
    fn tmpdir() -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "idletoken-wtest-{}-{}",
            std::process::id(),
            N.fetch_add(1, O::SeqCst)
        ));
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn write(dir: &Path, name: &str, len: usize) {
        fs::write(dir.join(name), vec![0u8; len]).unwrap();
    }

    #[test]
    fn deleting_one_split_package_leaves_shared_draft_and_unrelated_files() {
        let d = tmpdir();
        let first = "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf";
        let second = first.replace("00001-of", "00002-of");
        let draft = "Flash-Next-DFlash2-model.safetensors";
        write(&d, first, 5);
        write(&d, &second, 5);
        write(&d, draft, 3);
        let cache = d.join(format!("{first}.it-cache"));
        fs::create_dir(&cache).unwrap();
        fs::write(cache.join(".idletoken-prepared"), b"IdleToken-Qwen4-v1").unwrap();
        write(&cache, "unrelated", 2);
        let dir = d.to_string_lossy().into_owned();
        let row = weights_list(dir.clone()).into_iter().find(|r| r.file == first).unwrap();
        assert_eq!(row.files.len(), 2);
        assert_eq!(delete_fixture(dir, row.files).unwrap(), 10);
        assert!(d.join(draft).exists() && cache.join("unrelated").exists());
    }

    #[test]
    fn deletion_respects_reserved_shards_and_cache_boundaries() {
        let d = tmpdir();
        let name = "model-00002-of-00002.gguf";
        write(&d, name, 3);
        let id = "delete-active-shard";
        register(id, BTreeSet::from([part_of(&d.join(name))])).unwrap();
        let result = delete_fixture(d.to_string_lossy().into(), vec![name.into()]);
        unregister(id);
        assert!(result.is_err());
        assert!(d.join(name).exists());
        assert!(validate_weight_relative("model.it-cache/v2-123/trunk.gguf").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn removing_a_conversion_requires_the_private_receipt_and_idle_lock() {
        let d = tmpdir();
        let cache = d.join("model.it-cache");
        let receipts = d.join("receipts");
        let generation = "v2-0123456789abcdef01234567";
        fs::create_dir_all(cache.join(generation)).unwrap();
        fs::create_dir(&receipts).unwrap();
        write(&cache, "unrelated", 5);
        write(&cache.join(generation), "dense.bin", 7);
        assert_eq!(remove_prepared(&cache, &receipts).unwrap(), 0);
        let state = receipts.join(format!("{:x}", Sha256::digest(cache.to_str().unwrap().as_bytes())));
        fs::write(&state, serde_json::json!({"generation":generation}).to_string()).unwrap();
        let lock = fs::File::create(state.with_extension("lock")).unwrap();
        // Simulate a converter owning this receipt during a removal request.
        let lock = super::lock::FileLock::acquire(lock).unwrap();
        assert!(remove_prepared(&cache, &receipts).is_err());
        drop(lock);
        assert_eq!(remove_prepared(&cache, &receipts).unwrap(), 7);
        assert!(!state.exists() && !cache.join(generation).exists());
        assert!(cache.join("unrelated").exists());
    }

    #[test]
    fn deletes_the_file_and_its_leftover_part() {
        let d = tmpdir();
        write(&d, "m.gguf", 10);
        write(&d, "m.gguf.part", 5);
        let freed = delete_fixture(d.to_string_lossy().into(), vec!["m.gguf".into()]).unwrap();
        assert_eq!(freed, 15, "both files count towards the space freed");
        assert!(!d.join("m.gguf").exists());
        assert!(
            !d.join("m.gguf.part").exists(),
            "a stale .part would keep the disk full"
        );
    }

    #[test]
    fn deleting_a_partial_only_download_works() {
        let d = tmpdir();
        write(&d, "m.gguf.part", 7);
        let freed = delete_fixture(d.to_string_lossy().into(), vec!["m.gguf".into()]).unwrap();
        assert_eq!(freed, 7);
        assert!(!d.join("m.gguf.part").exists());
    }

    #[test]
    fn refuses_to_leave_the_folder() {
        let outside = tmpdir();
        write(&outside, "precious.gguf", 3);
        let inside = tmpdir();
        for name in [
            "../precious.gguf",
            "..\\precious.gguf",
            "/tmp/precious.gguf",
            "sub//precious.gguf",
            "./precious.gguf",
            "C:/precious.gguf",
        ] {
            let r = delete_fixture(inside.to_string_lossy().into(), vec![name.into()]);
            assert!(r.is_err(), "{name:?} must be refused");
        }
        assert!(
            outside.join("precious.gguf").exists(),
            "nothing outside the folder may be touched"
        );
    }

    #[test]
    fn refuses_anything_that_is_not_weights() {
        let d = tmpdir();
        write(&d, "notes.txt", 3);
        assert!(delete_fixture(d.to_string_lossy().into(), vec!["notes.txt".into()]).is_err());
        assert!(delete_fixture(d.to_string_lossy().into(), vec!["".into()]).is_err());
        assert!(delete_fixture(d.to_string_lossy().into(), Vec::new()).is_err());
        assert!(d.join("notes.txt").exists());
    }

    #[test]
    fn missing_files_are_not_an_error() {
        // The row may already be gone (deleted in another window, or by hand).
        let d = tmpdir();
        assert_eq!(
            delete_fixture(d.to_string_lossy().into(), vec!["nope.gguf".into()]).unwrap(),
            0
        );
    }

    #[test]
    fn list_reports_partials_under_their_final_name() {
        let d = tmpdir();
        write(&d, "done.gguf", 100);
        write(&d, "half.gguf.part", 40);
        write(&d, "notes.txt", 5);
        let mut got = weights_list(d.to_string_lossy().into());
        got.sort_by(|a, b| a.file.cmp(&b.file));
        assert_eq!(got.len(), 2, "only weights files are listed");
        assert_eq!(got[0].file, "done.gguf");
        assert_eq!(got[0].files, vec!["done.gguf"]);
        assert!(!got[0].partial);
        assert_eq!(got[0].bytes, 100);
        // The .part suffix is stripped so the front end can look the name up in
        // a manifest — otherwise every unfinished download shows as unknown.
        assert_eq!(got[1].file, "half.gguf");
        assert_eq!(got[1].files, vec!["half.gguf"]);
        assert!(got[1].partial);
        assert_eq!(got[1].bytes, 40);
    }

    #[test]
    fn recursively_groups_a_complete_split_model() {
        let d = tmpdir();
        let q = d.join("UD-IQ2_XXS");
        fs::create_dir_all(&q).unwrap();
        for (part, len) in [(1, 5), (2, 50), (3, 41)] {
            write(
                &q,
                &format!("DeepSeek-V4-Flash-UD-IQ2_XXS-{part:05}-of-00003.gguf"),
                len,
            );
        }
        let got = weights_list(d.to_string_lossy().into());
        assert_eq!(got.len(), 1, "one split model must be one UI row");
        assert_eq!(
            got[0].file,
            "UD-IQ2_XXS/DeepSeek-V4-Flash-UD-IQ2_XXS-00001-of-00003.gguf"
        );
        assert_eq!(got[0].files.len(), 3);
        assert_eq!(got[0].bytes, 96);
        assert!(!got[0].partial);
    }

    #[test]
    fn a_missing_or_partial_split_member_marks_the_set_unfinished() {
        let d = tmpdir();
        let q = d.join("quant");
        fs::create_dir_all(&q).unwrap();
        write(&q, "model-00001-of-00003.gguf", 5);
        write(&q, "model-00002-of-00003.gguf.part", 17);
        let got = weights_list(d.to_string_lossy().into());
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].bytes, 22);
        assert!(got[0].partial);
        assert_eq!(
            got[0].files,
            vec![
                "quant/model-00001-of-00003.gguf",
                "quant/model-00002-of-00003.gguf",
            ]
        );
    }

    #[test]
    fn deletes_a_nested_split_set_and_its_sidecars() {
        let d = tmpdir();
        let q = d.join("quant");
        fs::create_dir_all(&q).unwrap();
        for part in 1..=3 {
            let name = format!("model-{part:05}-of-00003.gguf");
            write(&q, &name, part as usize);
            write(&q, &format!("{name}.sha256"), 2);
        }
        write(&q, "model-00001-of-00003.gguf.idx", 4);
        write(&q, "model-00001-of-00003.gguf.idx.gen", 3);
        let row = weights_list(d.to_string_lossy().into()).pop().unwrap();
        let freed = delete_fixture(d.to_string_lossy().into(), row.files).unwrap();
        assert_eq!(
            freed, 19,
            "weights plus verification/index sidecars are removed"
        );
        assert!(
            !q.exists(),
            "an empty quantization directory should not linger"
        );
        assert!(d.exists(), "the configured model folder itself must remain");
    }

    #[cfg(unix)]
    #[test]
    fn scan_and_delete_do_not_follow_a_nested_symlink() {
        use std::os::unix::fs::symlink;
        let outside = tmpdir();
        write(&outside, "precious.gguf", 9);
        let inside = tmpdir();
        symlink(&outside, inside.join("escape")).unwrap();
        assert!(weights_list(inside.to_string_lossy().into()).is_empty());
        assert!(delete_fixture(
            inside.to_string_lossy().into(),
            vec!["escape/precious.gguf".into()]
        )
        .is_err());
        assert!(outside.join("precious.gguf").exists());
    }

    #[test]
    fn list_of_a_missing_folder_is_empty_not_a_crash() {
        assert!(weights_list("/nonexistent/idletoken/models".into()).is_empty());
    }

    #[test]
    fn chinese_model_and_cache_paths_round_trip_without_replacement() {
        let d = tmpdir().join("模型缓存");
        fs::create_dir_all(&d).unwrap();
        write(&d, "中文模型.gguf", 13);
        let dir = d
            .to_str()
            .expect("the CJK fixture must be Unicode")
            .to_owned();

        let listed = weights_list(dir.clone());
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].file, "中文模型.gguf");
        assert_eq!(listed[0].bytes, 13);

        let state = inspect_file(dir.clone(), "中文模型.gguf".into(), 13, String::new());
        assert!(state.complete && state.verified);
        assert!(state.path.contains("模型缓存"));
        assert!(state.path.ends_with("中文模型.gguf"));

        assert_eq!(
            delete_fixture(dir, vec!["中文模型.gguf".into()]).unwrap(),
            13
        );
        assert!(!d.join("中文模型.gguf").exists());
    }
}

/// Tests for the SHA-256 integrity gate.
///
/// The expected hashes are **external truth** (the published SHA-256 test
/// vector for "abc" and a value computed with `shasum -a 256` outside this
/// codebase), not values produced by the code under test — an oracle that
/// shares the implementation would pass no matter what the implementation
/// does. Every gate also has its positive control: the corrupted-content
/// cases MUST go red, or the passing cases prove nothing.
#[cfg(test)]
mod integrity_tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering as O};

    static N: AtomicU32 = AtomicU32::new(0);

    fn tmpdir() -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "idletoken-itest-{}-{}",
            std::process::id(),
            N.fetch_add(1, O::SeqCst)
        ));
        fs::create_dir_all(&d).unwrap();
        d
    }

    /// FIPS 180-2 test vector: SHA-256("abc").
    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    fn no_emit(_: serde_json::Value) {}

    #[test]
    fn curated_remote_name_and_pin_must_match() {
        let file = "Flash-Next-DFlash2-config.json";
        let a = crate::local_package::asset(file).unwrap();
        let check = |remote, bytes| check_pin(&a.repo, &a.revision, remote, file, bytes, &a.sha256);
        assert!(check("config.json", a.bytes).is_ok());
        assert!(check(file, a.bytes).is_err());
        assert!(check("config.json", a.bytes + 1).is_err());
        assert!(profile::paths(Path::new("."), &[a]).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn curated_partial_must_not_follow_links() {
        let dir = tmpdir();
        let name = "Flash-Next-DFlash2-config.json";
        std::os::unix::fs::symlink(dir.join("other"), part_of(&dir.join(name))).unwrap();
        assert!(check_destination(&dir, name).is_err());
    }

    #[test]
    fn one_transfer_reserves_every_shard_until_cancellation_finishes() {
        let dir = tmpdir();
        let asset = |local: &str| crate::local_package::Asset {
            file: local.to_owned(), bytes: 3, sha256: ABC.into(),
            remote: None, repo: "publisher/model".into(), revision: "a".repeat(40),
        };
        let first = asset("folder/local-1.gguf");
        let second_file = asset("folder/local-2.gguf");
        let paths = profile::paths(&dir, &[first.clone(), second_file.clone()]).unwrap();
        let second = BTreeSet::from([dir.join("folder/local-2.gguf.part")]);
        assert_eq!(paths.len(), 2);
        let flag = register("split-guard", paths).unwrap();
        assert!(register("other-guard", second.clone()).is_err());
        assert!(register("split-guard", BTreeSet::from([dir.join("unrelated.gguf.part")])).is_err());
        assert!(weights_cancel("split-guard".into()));
        assert!(flag.load(O::SeqCst));
        assert!(register("other-guard", second.clone()).is_err());
        unregister("split-guard");
        assert!(register("other-guard", second).is_ok());
        unregister("other-guard");
        let mut bad_revision = first.clone();
        bad_revision.revision = "main".into();
        let mut bad_digest = first;
        bad_digest.sha256.clear();
        for bad in [bad_revision, bad_digest, second_file.clone(), asset("../a.gguf")] {
            assert!(profile::paths(&dir, &[bad, second_file.clone()]).is_err());
        }
    }

    #[test]
    fn candidate_inventory_is_bounded_read_only_and_reports_resume_offsets() {
        let dir = tmpdir();
        let read = |files| tauri::async_runtime::block_on(catalog_files(
            dir.to_string_lossy().into(), files,
        ));
        for name in ["", "../other.gguf", "/absolute.gguf"] {
            assert!(read(vec![(name.to_owned(), 3, ABC.into())]).is_err());
        }
        assert!(read(vec![("m.gguf".into(), 3, ABC.into()); 4097]).is_err());
        assert!(read(vec![("m.gguf".into(), 3, ABC.into())]).is_err());
        let pin = |name: &str| {
            let a = crate::local_package::asset(name).unwrap();
            (a.file.clone(), a.bytes, a.sha256.clone())
        };
        let main = pin("Flash-Next-DFlash2-config.json");
        fs::write(dir.join(format!("{}.part", main.0)), b"a").unwrap();
        let rows = read(vec![main, pin("Flash-Next-DFlash2-model.safetensors")]).unwrap();
        assert_eq!(rows[0].partial_bytes, 1);
        assert!(!rows[0].verified && !rows[0].complete);
        assert_eq!(rows[1].have_bytes, 0);
        assert_eq!(fs::read_dir(dir).unwrap().count(), 1);
    }

    /// The first GET must use the actual resume point, even after a disconnect.
    fn range_download(dir: &Path, data: &'static str, range: &'static str)
        -> Result<String, String>
    {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                let mut block = [0; 1024];
                let n = socket.read(&mut block).unwrap();
                assert!(n > 0);
                buf.extend_from_slice(&block[..n]);
            }
            let text = String::from_utf8(buf).unwrap().to_ascii_lowercase();
            if range.is_empty() {
                assert!(!text.contains("\r\nrange: "));
            } else {
                assert!(text.contains(&format!("range: {range}\r\n")), "{text}");
            }
            socket.write_all(format!("HTTP/1.1 {data}").as_bytes()).unwrap();
        });
        let result = fetch_inner(
            "t", "repo/x", "m.gguf", "", dir.to_str().unwrap(), 3, ABC, "pinned",
            &[url], &AtomicBool::new(false), &no_emit,
        );
        server.join().unwrap();
        result
    }

    #[test]
    fn completed_partial_verifies_offline_before_looking_for_a_source() {
        let dir = tempfile::tempdir().unwrap();
        let part = dir.path().join("m.gguf.part");
        fs::write(&part, b"abc").unwrap();
        fetch_inner("t", "repo/x", "m.gguf", "", dir.path().to_str().unwrap(),
                    3, ABC, "pinned", &[], &AtomicBool::new(false), &no_emit).unwrap();
        assert!(marker_matches(&dir.path().join("m.gguf"), ABC));
        assert!(!part.exists());
    }

    #[test]
    fn cancel_interrupts_silent_headers_and_body_preserving_the_prefix() {
        for headers_sent in [false, true] {
            let dir = tmpdir();
            fs::write(dir.join("m.gguf.part"), b"a").unwrap();
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let cancel = std::sync::Arc::new(AtomicBool::new(false));
            let signal = cancel.clone();
            let server = std::thread::spawn(move || {
                let (mut socket, _) = listener.accept().unwrap();
                socket.set_read_timeout(Some(Duration::from_secs(4))).unwrap();
                let mut request = Vec::new();
                while !request.windows(4).any(|s| s == b"\r\n\r\n") {
                    let mut buffer = [0u8; 256];
                    let n = socket.read(&mut buffer).unwrap();
                    assert!(n > 0);
                    request.extend_from_slice(&buffer[..n]);
                }
                if headers_sent {
                    socket.write_all(b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 1-2/3\r\nContent-Length: 2\r\n\r\n").unwrap();
                }
                // Leave the request blocked at the specified network step.
                std::thread::sleep(Duration::from_millis(80));
                let start = Instant::now();
                signal.store(true, Ordering::SeqCst);
                match socket.read(&mut [0u8]) {
                    Ok(0) => (),
                    Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => (),
                    result => panic!("Transfer connection did not close: {result:?}"),
                }
                start.elapsed()
            });
            let path = dir.clone();
            // Match the command's actual blocking-worker runtime context.
            let result = tauri::async_runtime::block_on(async {
                tauri::async_runtime::spawn_blocking(move || fetch_inner(
                    "blocked", "repo/x", "m.gguf", "", path.to_str().unwrap(), 3, ABC,
                    "pinned", &[url], &cancel, &no_emit,
                )).await.unwrap()
            });
            assert!(result.unwrap_err().contains("cancelled"));
            let elapsed = server.join().unwrap();
            eprintln!("Cancel to socket close: {} ms, headers sent: {headers_sent}", elapsed.as_millis());
            assert!(elapsed < Duration::from_secs(2));
            assert_eq!(fs::read(dir.join("m.gguf.part")).unwrap(), b"a");
            assert!(!dir.join("m.gguf").exists());
        }
    }

    #[test]
    #[ignore = "network smoke test of one pinned 4 KiB dependency"]
    fn live_tiny_pinned_dependency() {
        check_tiny_pinned_dependency(&["https://huggingface.co".into()]);
    }

    #[test]
    #[ignore = "network smoke test using the desktop's default origin and mirror policy"]
    fn live_default_pinned_dependency() {
        check_tiny_pinned_dependency(&sources::download_endpoints());
    }

    fn check_tiny_pinned_dependency(endpoints: &[String]) {
        let dir = tmpdir();
        let manifest: serde_json::Value = serde_json::from_str(
            &fs::read_to_string("../../models/qwen3.5-0.8b.json").unwrap(),
        ).unwrap();
        let draft = &manifest["mtp_draft"];
        let part = draft["parts"].as_array().unwrap().last().unwrap();
        let sha = part["sha256"].as_str().unwrap();
        let revision = draft["revision"].as_str().unwrap();
        assert_eq!(sha.len(), 64);
        assert_eq!(revision.len(), 40);
        assert_eq!(part["bytes"], 4288);
        let selected = std::cell::RefCell::new(String::new());
        let path = fetch_inner(
            "test", draft["repo"].as_str().unwrap(), part["file"].as_str().unwrap(), "",
            dir.to_str().unwrap(), 4288, sha, revision, endpoints,
            &AtomicBool::new(false), &|event| {
                if let Some(ep) = event["endpoint"].as_str() {
                    *selected.borrow_mut() = ep.to_owned();
                }
            },
        ).unwrap();
        let selected = selected.into_inner();
        assert!(endpoints.contains(&selected));
        assert!(marker_matches(Path::new(&path), sha));
        assert_eq!(fs::metadata(&path).unwrap().len(), 4288);
        eprintln!("Verified 4288 bytes over HTTPS after cancellable reader update ({selected})");
        fs::remove_file(marker_of(Path::new(&path))).unwrap();
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    /// Real opt-in installation exercise. Keep this out of default tests:
    /// it transfers about 1.05 GB and retains a disposable bundle for a
    /// subsequent local engine smoke test. Never touch a configured model dir.
    #[test]
    #[ignore = "downloads the pinned Qwen3.5-0.8B bundle into a fresh temporary directory"]
    fn live_pinned_bundle_into_new_temporary_folder() {
        exercise_pinned_bundle(None, &["https://huggingface.co".into()]);
    }

    /// Exercise the same endpoint policy that is used on a fresh desktop.
    /// This is separate from the explicit-origin test so a successful mirror
    /// transfer cannot be misreported as a successful direct transfer.
    #[test]
    #[ignore = "downloads the entire pinned bundle using desktop default endpoints"]
    fn live_default_bundle_into_new_temporary_folder() {
        exercise_pinned_bundle(None, &sources::download_endpoints());
    }

    /// Re-run the real transfer loop without another network download. Read
    /// only the exact hard-pinned files from a previous opt-in test run.
    #[test]
    #[ignore = "requires a previously downloaded temporary test bundle"]
    fn replay_verified_temporary_bundle_on_loopback() {
        let pid: u32 = std::env::var("IDLETOKEN_TEST_BUNDLE_ID").unwrap().parse().unwrap();
        let source = std::env::temp_dir().join(format!("idletoken-setup-smoke-{pid}"));
        exercise_pinned_bundle(Some(&source), &[]);
    }

    pub(super) fn serve_pinned_file(path: &Path) -> (String, std::thread::JoinHandle<()>) {
        let mut file = fs::File::open(path).unwrap();
        let bytes = file.metadata().unwrap().len();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            let mut request = Vec::new();
            while !request.windows(4).any(|s| s == b"\r\n\r\n") {
                let mut buffer = [0u8; 512];
                let n = socket.read(&mut buffer).unwrap();
                assert!(n > 0 && request.len() < 8192);
                request.extend_from_slice(&buffer[..n]);
            }
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: {bytes}\r\n\r\n").unwrap();
                assert_eq!(std::io::copy(&mut file, &mut socket).unwrap(), bytes);
        });
        (endpoint, server)
    }

    fn exercise_pinned_bundle(replay: Option<&Path>, endpoints: &[String]) {
        let dir = std::env::temp_dir().join(format!("idletoken-setup-smoke-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        eprintln!("Temporary setup smoke id {}", std::process::id());
        let man: serde_json::Value = serde_json::from_str(
            &fs::read_to_string("../../models/qwen3.5-0.8b.json").unwrap(),
        ).unwrap();
        let model = man["variants"].as_array().unwrap().iter()
            .find(|v| v["quant"] == "Q4_K_M").unwrap();
        assert_eq!(model["mtp_draft_compatible"], true);
        let mut file_count = 0;
        let mut bytes = 0;
        for (source, prefix) in [(model, ""), (&man["mmproj"], "qwen3.5-0.8b-"),
                                 (&man["mtp_draft"], "qwen3.5-0.8b-mtp-")] {
            let repo = source["repo"].as_str().unwrap();
            let revision = source["revision"].as_str().unwrap();
            assert_eq!(revision.len(), 40);
            let parts = source["parts"].as_array().map(Vec::as_slice).unwrap_or_default();
            let size = source["bytes"].as_u64().unwrap_or_else(|| {
                source["layer_weight_bytes"].as_u64().unwrap()
                    + source["shared_weight_bytes"].as_u64().unwrap()
            });
            let first = size - parts.iter().map(|p| p["bytes"].as_u64().unwrap()).sum::<u64>();
            for (index, part) in std::iter::once(source).chain(parts).enumerate() {
                let name = part[if index == 0 { "gguf" } else { "file" }].as_str().unwrap();
                let expected = if index == 0 { first } else { part["bytes"].as_u64().unwrap() };
                let local = format!("{prefix}{name}");
                let sha = part["sha256"].as_str().unwrap();
                assert_eq!(sha.len(), 64);
                let server = replay.map(|source| serve_pinned_file(&source.join(&local)));
                let origins = match &server {
                    Some((endpoint, _)) => std::slice::from_ref(endpoint),
                    None => endpoints,
                };
                let selected = std::cell::RefCell::new(String::new());
                let path = fetch_inner(
                    "setup-smoke", repo, name, &local, dir.to_str().unwrap(), expected, sha,
                    revision, origins, &AtomicBool::new(false), &|event| {
                        if let Some(ep) = event["endpoint"].as_str() {
                            *selected.borrow_mut() = ep.to_owned();
                        }
                    },
                ).unwrap();
                let selected = selected.into_inner();
                assert!(origins.contains(&selected));
                assert!(marker_matches(Path::new(&path), sha));
                let actual = fs::metadata(&path).unwrap().len();
                assert_eq!(actual, expected);
                if let Some((_, server)) = server {
                    server.join().unwrap();
                    fs::remove_file(marker_of(Path::new(&path))).unwrap();
                    fs::remove_file(path).unwrap();
                }
                bytes += actual;
                file_count += 1;
                eprintln!("Verified {local} {actual} bytes ({selected})");
            }
        }
        assert_eq!(file_count, 20);
        assert_eq!(bytes, 1_040_374_432u64);
        if replay.is_some() { fs::remove_dir(dir).unwrap(); }
        eprintln!("Verified {file_count} files, {bytes} bytes");
    }

    #[test]
    fn interruption_then_restart_resumes_at_the_saved_offset() {
        let dir = tmpdir();
        let first = range_download(&dir, "200 OK\r\nContent-Length: 3\r\n\r\na", "");
        assert!(first.is_err());
        assert_eq!(fs::read(dir.join("m.gguf.part")).unwrap(), b"a");
        let second = range_download(&dir,
            "206 Partial Content\r\nContent-Range: bytes 1-2/3\r\nContent-Length: 2\r\n\r\nbc",
            "bytes=1-");
        assert!(second.is_ok(), "{second:?}");
        assert!(marker_matches(&dir.join("m.gguf"), ABC));
        assert!(!dir.join("m.gguf.part").exists());
    }

    #[test]
    fn ignored_range_never_discards_or_appends_to_the_saved_prefix() {
        let dir = tmpdir();
        fs::write(dir.join("m.gguf.part"), b"a").unwrap();
        let result = range_download(&dir,
            "200 OK\r\nContent-Length: 3\r\n\r\nabc", "bytes=1-");
        assert!(result.unwrap_err().contains("[WEIGHTS_BAD_RANGE]"));
        assert_eq!(fs::read(dir.join("m.gguf.part")).unwrap(), b"a");
        assert!(!dir.join("m.gguf").exists());
    }

    #[test]
    fn wrong_range_or_changed_source_preserves_the_partial() {
        let dir = tmpdir();
        fs::write(dir.join("m.gguf.part"), b"a").unwrap();
        for reply in [
            "206 Partial Content\r\nContent-Range: bytes 0-1/3\r\nContent-Length: 2\r\n\r\nab",
            "206 Partial Content\r\nContent-Range: bytes 1-2/4\r\nContent-Length: 2\r\n\r\nbc",
            "206 Partial Content\r\nContent-Length: 2\r\n\r\nbc",
            "200 OK\r\nContent-Length: 1\r\n\r\na",
        ] {
            let result = range_download(&dir, reply, "bytes=1-");
            assert!(result.unwrap_err().contains("[WEIGHTS_BAD_RANGE]"));
            assert_eq!(fs::read(dir.join("m.gguf.part")).unwrap(), b"a");
            assert!(!dir.join("m.gguf").exists());
        }
    }

    #[test]
    fn resumed_wrong_bytes_never_promote() {
        let dir = tmpdir();
        fs::write(dir.join("m.gguf.part"), b"a").unwrap();
        let result = range_download(&dir,
            "206 Partial Content\r\nContent-Range: bytes 1-2/3\r\nContent-Length: 2\r\n\r\nbd",
            "bytes=1-");
        assert!(result.unwrap_err().contains("[WEIGHTS_SHA256_MISMATCH]"));
        assert!(!dir.join("m.gguf.part").exists());
        assert!(!dir.join("m.gguf").exists());
    }

    #[test]
    fn promotion_accepts_a_matching_file_and_leaves_a_marker() {
        let d = tmpdir();
        let part = d.join("m.gguf.part");
        let fin = d.join("m.gguf");
        fs::write(&part, b"abc").unwrap();
        let cancel = AtomicBool::new(false);
        promote_verified(&part, &fin, ABC, "t", &cancel, &no_emit).unwrap();
        assert!(fin.exists() && !part.exists());
        assert!(marker_matches(&fin, ABC));
    }

    #[test]
    fn verified_final_file_repairs_an_abandoned_partial_without_network() {
        let d = tmpdir();
        fs::write(d.join("m.gguf"), b"abc").unwrap();
        fs::write(d.join("m.gguf.part"), b"ab").unwrap();
        let cancel = AtomicBool::new(false);
        assert!(
            !inspect_file(d.to_string_lossy().into(), "m.gguf".into(), 3, ABC.into()).complete
        );
        fetch_inner(
            "t",
            "repo/x",
            "m.gguf",
            "",
            d.to_str().unwrap(),
            3,
            ABC,
            "",
            &nowhere(),
            &cancel,
            &no_emit,
        )
        .unwrap();
        let state = inspect_file(d.to_string_lossy().into(), "m.gguf".into(), 3, ABC.into());
        assert!(state.complete && state.verified);
        assert!(!d.join("m.gguf.part").exists());
    }

    /// An unreachable endpoint, so "it reached the network" is a visible
    /// failure rather than a slow test that quietly downloads something.
    fn nowhere() -> Vec<String> {
        vec!["http://127.0.0.1:1".to_string()]
    }

    #[test]
    fn a_tower_under_the_old_remote_name_is_adopted_not_re_downloaded() {
        // What the user hits after upgrading: the tower is already there, under
        // the name every vision model used to share.
        let d = tmpdir();
        fs::write(d.join("mmproj-F16.gguf"), b"abc").unwrap();
        let cancel = AtomicBool::new(false);
        let got = fetch_inner(
            "t",
            "repo/x",
            "mmproj-F16.gguf",
            "qwen3.5-9b-mmproj-F16.gguf",
            d.to_str().unwrap(),
            3,
            ABC,
            "",
            &nowhere(),
            &cancel,
            &no_emit,
        )
        .expect("a matching local file must be adopted without any transfer");
        assert_eq!(PathBuf::from(&got), d.join("qwen3.5-9b-mmproj-F16.gguf"));
        assert!(
            !d.join("mmproj-F16.gguf").exists(),
            "adopted, so moved -- not left as a 900 MB orphan"
        );
        assert!(marker_matches(&PathBuf::from(&got), ABC));
    }

    #[test]
    fn another_models_tower_under_the_same_name_is_left_alone() {
        // Same name, same length, one byte different -- i.e. one of the eight
        // other `mmproj-F16.gguf` files. Fetching this model must not consume
        // it, and above all must not delete it.
        let d = tmpdir();
        fs::write(d.join("mmproj-F16.gguf"), b"abd").unwrap();
        let cancel = AtomicBool::new(false);
        let r = fetch_inner(
            "t",
            "repo/x",
            "mmproj-F16.gguf",
            "qwen3.5-9b-mmproj-F16.gguf",
            d.to_str().unwrap(),
            3,
            ABC,
            "",
            &nowhere(),
            &cancel,
            &no_emit,
        );
        assert!(
            r.is_err(),
            "with no adoptable file and no network there is nothing to return"
        );
        assert!(
            d.join("mmproj-F16.gguf").exists(),
            "fetching one model must never destroy another's tower"
        );
        assert!(!d.join("qwen3.5-9b-mmproj-F16.gguf").exists());
    }

    #[test]
    fn weights_are_never_adopted_from_another_name() {
        // Negative control for the gate itself: with no save_as there is no
        // second path to look at, so this must not quietly pick up a
        // same-length file that happens to be sitting nearby.
        let d = tmpdir();
        fs::write(d.join("other.gguf"), b"abc").unwrap();
        let cancel = AtomicBool::new(false);
        let r = fetch_inner(
            "t",
            "repo/x",
            "wanted.gguf",
            "",
            d.to_str().unwrap(),
            3,
            ABC,
            "",
            &nowhere(),
            &cancel,
            &no_emit,
        );
        assert!(r.is_err());
        assert!(d.join("other.gguf").exists());
        assert!(!d.join("wanted.gguf").exists());
    }

    /// The upgrade case: the tower is on disk under the shared remote name,
    /// with the marker this client wrote when it downloaded it.
    fn legacy_tower(d: &Path, bytes: &[u8], marker: &str) {
        fs::write(d.join("mmproj-F16.gguf"), bytes).unwrap();
        write_verified_marker(&d.join("mmproj-F16.gguf"), marker).unwrap();
    }

    fn adopt_fixture(
        dir: String, from: String, to: String, bytes: u64, sha: String,
    ) -> bool {
        let home = tempfile::tempdir().unwrap();
        adopt_using(dir, from, to, bytes, sha, |root| DirectoryLock::open_in(root, home.path()))
    }

    #[test]
    fn migration_cannot_move_a_tower_in_use_by_another_application() {
        let d = tmpdir();
        let home = tempfile::tempdir().unwrap();
        legacy_tower(&d, b"abc", ABC);
        let _held = DirectoryLock::open_in(&d, home.path()).unwrap();
        assert!(!adopt_using(
            d.to_string_lossy().into(), "mmproj-F16.gguf".into(),
            "old-mmproj-F16.gguf".into(), 3, ABC.into(),
            |root| DirectoryLock::open_in(root, home.path()),
        ));
        assert!(marker_matches(&d.join("mmproj-F16.gguf"), ABC));
        assert!(!d.join("old-mmproj-F16.gguf").exists());
    }

    #[test]
    fn adopt_claims_a_marked_tower_and_takes_its_marker_along() {
        let d = tmpdir();
        legacy_tower(&d, b"abc", ABC);
        assert!(adopt_fixture(
            d.to_string_lossy().into(),
            "mmproj-F16.gguf".into(),
            "qwen3.5-9b-mmproj-F16.gguf".into(),
            3,
            ABC.into(),
        ));
        assert!(d.join("qwen3.5-9b-mmproj-F16.gguf").exists());
        assert!(!d.join("mmproj-F16.gguf").exists());
        assert!(
            !marker_of(&d.join("mmproj-F16.gguf")).exists(),
            "a marker left behind would bless the next file under that name"
        );
        assert!(marker_matches(&d.join("qwen3.5-9b-mmproj-F16.gguf"), ABC));
    }

    #[test]
    fn adopt_refuses_a_tower_whose_marker_names_another_model() {
        // Same name, same length, verified as something else: one of the eight
        // other `mmproj-F16.gguf` files. Must be left exactly where it is.
        let d = tmpdir();
        let other = "0000000000000000000000000000000000000000000000000000000000000000";
        legacy_tower(&d, b"abd", other);
        assert!(!adopt_fixture(
            d.to_string_lossy().into(),
            "mmproj-F16.gguf".into(),
            "qwen3.5-9b-mmproj-F16.gguf".into(),
            3,
            ABC.into(),
        ));
        assert!(d.join("mmproj-F16.gguf").exists());
        assert!(!d.join("qwen3.5-9b-mmproj-F16.gguf").exists());
    }

    #[test]
    fn adopt_refuses_an_unmarked_file() {
        // No marker = no proof, and this path must never hash: it runs on the
        // UI thread's probe. The download path adopts this one instead.
        let d = tmpdir();
        fs::write(d.join("mmproj-F16.gguf"), b"abc").unwrap();
        assert!(!adopt_fixture(
            d.to_string_lossy().into(),
            "mmproj-F16.gguf".into(),
            "qwen3.5-9b-mmproj-F16.gguf".into(),
            3,
            ABC.into(),
        ));
        assert!(d.join("mmproj-F16.gguf").exists());
    }

    #[test]
    fn adopt_refuses_on_a_size_mismatch_and_never_overwrites() {
        let d = tmpdir();
        legacy_tower(&d, b"abc", ABC);
        // Wrong declared size: the two 27B towers are 448 bytes apart, so this
        // check has to be exact.
        assert!(!adopt_fixture(
            d.to_string_lossy().into(),
            "mmproj-F16.gguf".into(),
            "qwen3.5-9b-mmproj-F16.gguf".into(),
            4,
            ABC.into(),
        ));
        // And a destination that already exists is never replaced.
        fs::write(d.join("qwen3.5-9b-mmproj-F16.gguf"), b"keep").unwrap();
        assert!(!adopt_fixture(
            d.to_string_lossy().into(),
            "mmproj-F16.gguf".into(),
            "qwen3.5-9b-mmproj-F16.gguf".into(),
            3,
            ABC.into(),
        ));
        assert_eq!(
            fs::read(d.join("qwen3.5-9b-mmproj-F16.gguf")).unwrap(),
            b"keep"
        );
    }

    #[test]
    fn adopt_refuses_to_leave_the_model_folder() {
        let d = tmpdir();
        legacy_tower(&d, b"abc", ABC);
        for bad in ["../escaped.gguf", "/etc/passwd.gguf", "sub/../../x.gguf"] {
            assert!(
                !adopt_fixture(
                    d.to_string_lossy().into(),
                    "mmproj-F16.gguf".into(),
                    bad.into(),
                    3,
                    ABC.into(),
                ),
                "{bad} must be refused"
            );
        }
        assert!(d.join("mmproj-F16.gguf").exists());
    }

    #[test]
    fn promotion_rejects_and_deletes_a_corrupted_file() {
        // Positive control for the whole gate: same length, one byte off.
        let d = tmpdir();
        let part = d.join("m.gguf.part");
        let fin = d.join("m.gguf");
        fs::write(&part, b"abd").unwrap();
        let cancel = AtomicBool::new(false);
        let e = promote_verified(&part, &fin, ABC, "t", &cancel, &no_emit).unwrap_err();
        assert!(e.contains("WEIGHTS_SHA256_MISMATCH"), "got: {e}");
        assert!(!part.exists(), "a provably wrong file must not be kept");
        assert!(!fin.exists(), "and must never reach the final name");
    }

    #[test]
    fn promotion_without_a_pinned_hash_just_renames() {
        // Unpinned manifest (transition state): no verification, no marker —
        // a marker would claim a check that never happened.
        let d = tmpdir();
        let part = d.join("m.gguf.part");
        let fin = d.join("m.gguf");
        fs::write(&part, b"anything").unwrap();
        let cancel = AtomicBool::new(false);
        promote_verified(&part, &fin, "", "t", &cancel, &no_emit).unwrap();
        assert!(fin.exists());
        assert!(!marker_of(&fin).exists());
    }

    #[test]
    fn marker_write_failure_preserves_verified_bytes_for_local_retry() {
        // A directory at the receipt name makes atomic persistence fail
        // deterministically on all platforms, even in root-run containers.
        for partial in [false, true] {
            let dir = tmpdir();
            let path = dir.join("model.gguf");
            let part = part_of(&path);
            let receipt = marker_of(&path);
            fs::create_dir(&receipt).unwrap();
            fs::write(if partial { &part } else { &path }, b"abc").unwrap();
            let cancel = AtomicBool::new(false);
            let result = if partial {
                promote_verified(&part, &path, ABC, "t", &cancel, &no_emit)
            } else {
                ensure_final_verified(&path, ABC, "t", &cancel, &no_emit)
            };
            assert_eq!(result.unwrap_err(), "DISK_UNAVAILABLE");
            assert_eq!(fs::read(&path).unwrap(), b"abc");
            assert!(!part.exists() && !marker_matches(&path, ABC));
            fs::remove_dir(&receipt).unwrap();
            ensure_final_verified(&path, ABC, "t", &cancel, &no_emit).unwrap();
            assert!(marker_matches(&path, ABC));
        }
    }

    #[test]
    fn legacy_file_verifies_once_then_hits_the_marker() {
        let d = tmpdir();
        let fin = d.join("m.gguf");
        fs::write(&fin, b"abc").unwrap();
        let cancel = AtomicBool::new(false);
        // No marker (script download): full hash, then a marker appears.
        ensure_final_verified(&fin, ABC, "t", &cancel, &no_emit).unwrap();
        assert!(marker_of(&fin).exists());
        // Hashing refuses cancellation before its first read. A cached result
        // needs no I/O pass, so it remains usable with this diagnostic flag.
        let cancel_hash = AtomicBool::new(true);
        ensure_final_verified(&fin, ABC, "t", &cancel_hash, &no_emit).unwrap();
    }

    #[test]
    fn changed_file_invalidates_verification_even_at_the_same_size() {
        let d = tmpdir();
        let fin = d.join("m.gguf");
        fs::write(&fin, b"abc").unwrap();
        let cancel = AtomicBool::new(false);
        ensure_final_verified(&fin, ABC, "t", &cancel, &no_emit).unwrap();
        // No sleep. The receipt must already be unambiguous on return.
        fs::write(&fin, b"abd").unwrap();
        assert!(!marker_matches(&fin, ABC));
        let state = inspect_file(d.to_string_lossy().into(), "m.gguf".into(), 3, ABC.into());
        assert!(state.complete && !state.verified);
        let err = ensure_final_verified(&fin, ABC, "t", &cancel, &no_emit).unwrap_err();
        assert!(err.contains("WEIGHTS_FILE_CONFLICT"));
    }

    #[test]
    fn marker_colliding_file_times_require_a_local_recheck() {
        let root = tempfile::tempdir().unwrap();
        let file = root.path().join("legacy.gguf");
        let receipt = marker_of(&file);
        let cancel = AtomicBool::new(false);
        for bytes in [b"abc", b"bad"] {
            fs::write(&file, bytes).unwrap();
            // Simulate an old same-tick overwrite deterministically. All
            // fingerprint fields match, including the inode and ctime.
            let marker = WeightVerification {
                version: 1,
                sha256: ABC.into(),
                file: weight_fingerprint(&file).unwrap(),
            };
            fs::write(&receipt, serde_json::to_vec(&marker).unwrap()).unwrap();
            let stamp = fs::metadata(&file).unwrap().modified().unwrap();
            fs::File::options().write(true).open(&receipt).unwrap()
                .set_modified(stamp).unwrap();
            assert_eq!(fs::metadata(&receipt).unwrap().modified().unwrap(), stamp);
            assert!(!marker_matches(&file, ABC));
            let result = ensure_final_verified(&file, ABC, "test", &cancel, &no_emit);
            if bytes == b"abc" {
                result.unwrap();
                assert!(marker_matches(&file, ABC));
            } else {
                assert!(result.unwrap_err().contains("WEIGHTS_FILE_CONFLICT"));
                assert!(!marker_matches(&file, ABC));
            }
            assert_eq!(fs::read(&file).unwrap(), bytes);
        }
    }

    #[test]
    fn marker_never_certifies_a_substituted_same_size_file() {
        let root = tempfile::tempdir().unwrap();
        let file = root.path().join("shard.gguf");
        let cancel = AtomicBool::new(false);
        fs::write(&file, b"abc").unwrap();
        let original = fs::metadata(&file).unwrap().modified().unwrap();
        let (digest, verified) = verify_weight_bytes(&file, "test", &cancel, &no_emit).unwrap();
        assert_eq!(digest, ABC);
        let kept = root.path().join("original");
        fs::rename(&file, &kept).unwrap();
        fs::write(&file, b"bad").unwrap();
        fs::File::options().write(true).open(&file).unwrap()
            .set_modified(original).unwrap();
        for renamed in [false, true] {
            assert_eq!(
                publish_receipt(&file, ABC, &verified, renamed, &cancel).unwrap_err(),
                VERIFY_CHANGED
            );
            assert!(!marker_of(&file).exists());
        }
        assert_eq!(fs::read(&file).unwrap(), b"bad");
        assert_eq!(fs::read(&kept).unwrap(), b"abc");
        publish_receipt(&kept, ABC, &verified, true, &cancel).unwrap();
        assert!(marker_matches(&kept, ABC));
    }

    #[test]
    fn legacy_digest_only_marker_requires_verification() {
        let d = tmpdir();
        let fin = d.join("m.gguf");
        fs::write(&fin, b"abc").unwrap();
        fs::write(marker_of(&fin), format!("{ABC}\n")).unwrap();
        assert!(!marker_matches(&fin, ABC));
        let cancel = AtomicBool::new(false);
        ensure_final_verified(&fin, ABC, "t", &cancel, &no_emit).unwrap();
        assert!(marker_matches(&fin, ABC));
    }

    #[test]
    fn replaced_file_does_not_inherit_the_previous_markers_identity() {
        let d = tmpdir();
        let fin = d.join("m.gguf");
        fs::write(&fin, b"abc").unwrap();
        write_verified_marker(&fin, ABC).unwrap();
        fs::remove_file(&fin).unwrap();
        fs::write(&fin, b"abcdef").unwrap();
        assert!(!marker_matches(&fin, ABC));
    }

    #[test]
    fn existing_file_with_a_different_digest_is_preserved() {
        let d = tmpdir();
        let fin = d.join("m.gguf");
        fs::write(&fin, b"abd").unwrap();
        let cancel = AtomicBool::new(false);
        let e = ensure_final_verified(&fin, ABC, "t", &cancel, &no_emit).unwrap_err();
        assert!(e.contains("WEIGHTS_FILE_CONFLICT"), "got: {e}");
        assert_eq!(fs::read(&fin).unwrap(), b"abd");
    }

    #[test]
    fn stale_marker_forces_a_real_rehash() {
        // The manifest hash changed (curation update): the old marker must not
        // bless the file against the NEW expectation.
        let d = tmpdir();
        let fin = d.join("m.gguf");
        fs::write(&fin, b"abc").unwrap();
        fs::write(
            marker_of(&fin),
            "0000000000000000000000000000000000000000000000000000000000000000\n",
        )
        .unwrap();
        let cancel = AtomicBool::new(false);
        ensure_final_verified(&fin, ABC, "t", &cancel, &no_emit).unwrap();
        assert!(
            marker_matches(&fin, ABC),
            "the marker must describe the verified file"
        );
    }

    #[test]
    fn state_reports_verified_only_with_a_matching_marker() {
        let d = tmpdir();
        let dir = d.to_string_lossy().into_owned();
        fs::write(d.join("m.gguf"), b"abc").unwrap();
        // Complete but never verified.
        let s = inspect_file(dir.clone(), "m.gguf".into(), 0, ABC.into());
        assert!(s.complete && !s.verified);
        // No hash pinned: nothing to verify, not blocked.
        let s = inspect_file(dir.clone(), "m.gguf".into(), 0, String::new());
        assert!(s.complete && s.verified);
        // Marker present and matching.
        write_verified_marker(&d.join("m.gguf"), ABC).unwrap();
        let s = inspect_file(dir.clone(), "m.gguf".into(), 0, ABC.into());
        assert!(s.complete && s.verified);
        // Marker for a different hash (uppercase compare also covered).
        let s = inspect_file(dir, "m.gguf".into(), 0, "AB".repeat(32));
        assert!(s.complete && !s.verified);
    }

    #[test]
    fn delete_removes_the_marker_with_the_file() {
        let d = tmpdir();
        fs::write(d.join("m.gguf"), b"abc").unwrap();
        fs::write(d.join("m.gguf.sha256"), ABC).unwrap();
        delete_fixture(d.to_string_lossy().into(), vec!["m.gguf".into()]).unwrap();
        assert!(
            !d.join("m.gguf.sha256").exists(),
            "an orphaned marker would bless a future download it never saw"
        );
    }
}
