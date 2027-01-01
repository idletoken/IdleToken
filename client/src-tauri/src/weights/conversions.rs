//! Strata keeps one private receipt per conversion identity. A model-folder
//! marker authorizes no deletion on its own. Only an explicit model removal
//! collects generations named by matching receipts, under the converter locks.
use super::{lock::FileLock, metadata_is_link, owned_by_user};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fmt::Write,
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
};

const INVALID: &str = "Invalid conversion receipt";
const BUSY: &str = "Conversion still in use";
type Result<T> = std::result::Result<T, String>;

fn hex(value: &str, n: usize) -> bool {
    value.len() == n
        && value
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn sha(value: &str) -> String {
    format!("{:x}", Sha256::digest(value.as_bytes()))
}

// Match the exact bytes of legacy json.dumps(path, ensure_ascii=True).
// Non-BMP characters become a pair of escaped UTF-16 code units.
fn legacy_key(path: &str) -> String {
    let json = serde_json::to_string(path).expect("valid string");
    let mut text = String::new();
    for unit in json.encode_utf16() {
        if unit < 0x7f {
            text.push(unit as u8 as char);
        } else {
            write!(text, "\\u{unit:04x}").expect("string write");
        }
    }
    sha(&text)
}

fn keys(cache: &Path) -> Result<(String, BTreeSet<String>)> {
    let path = cache.to_str().ok_or(INVALID)?;
    #[cfg(windows)]
    let normalized = path.replace('/', "\\").to_lowercase();
    #[cfg(windows)]
    let path = normalized.strip_prefix(r"\\?\").unwrap_or(&normalized);
    let legacy = BTreeSet::from([legacy_key(path)]);
    #[cfg(windows)]
    let legacy = legacy
        .into_iter()
        .chain([legacy_key(&normalized)])
        .collect();
    Ok((sha(path), legacy))
}

fn private(md: &fs::Metadata, is_dir: bool) -> bool {
    if !owned_by_user(md)
        || metadata_is_link(md)
        || if is_dir { !md.is_dir() } else { !md.is_file() }
    {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if md.mode() & 0o022 != 0 || (!is_dir && md.nlink() != 1) {
            return false;
        }
    }
    true
}

fn lock_existing(path: &Path) -> Result<Option<FileLock>> {
    let _before = match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Ok(md) if private(&md, false) => md,
        _ => return Err(INVALID.into()),
    };
    let mut options = fs::OpenOptions::new();
    options.read(true).write(true);
    #[cfg(windows)]
    std::os::windows::fs::OpenOptionsExt::share_mode(&mut options, 0);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW);
    let file = options.open(path).map_err(|_| BUSY)?;
    let opened = file.metadata().map_err(|_| INVALID)?;
    if !private(&opened, false) {
        return Err(INVALID.into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if (opened.dev(), opened.ino()) != (_before.dev(), _before.ino()) {
            return Err(INVALID.into());
        }
    }
    Ok(Some(FileLock::acquire(file).map_err(|_| BUSY)?))
}

// Missing fields distinguish pending and published receipts. An explicit null
// must not silently turn a malformed published record into a pending one.
fn present<'de, T, D>(value: D) -> std::result::Result<Option<T>, D::Error>
where
    T: Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    T::deserialize(value).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    #[serde(default, deserialize_with = "present")]
    schema: Option<u8>,
    #[serde(default, deserialize_with = "present")]
    cache: Option<String>,
    generation: String,
    #[serde(default, deserialize_with = "present")]
    identity: Option<String>,
    #[serde(default, deserialize_with = "present")]
    digest: Option<String>,
    #[serde(default, deserialize_with = "present")]
    metadata: Option<String>,
}

fn read_proof(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let before = fs::symlink_metadata(path).map_err(|_| INVALID)?;
    if !private(&before, false) || before.len() > limit {
        return Err(INVALID.into());
    }
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW);
    let file = options.open(path).map_err(|_| INVALID)?;
    let opened = file.metadata().map_err(|_| INVALID)?;
    if !private(&opened, false) || opened.len() != before.len() {
        return Err(INVALID.into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if (opened.dev(), opened.ino()) != (before.dev(), before.ino()) {
            return Err(INVALID.into());
        }
    }
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| INVALID)?;
    if bytes.len() as u64 != before.len() || !bytes.is_ascii() {
        return Err(INVALID.into());
    }
    Ok(bytes)
}

fn generation(path: &Path, raw: &str, identity: Option<&str>) -> Result<Receipt> {
    let receipt: Receipt = serde_json::from_slice(&read_proof(path, 4096)?).map_err(|_| INVALID)?;
    let complete = match (&receipt.digest, &receipt.metadata) {
        (None, None) => false,
        (Some(d), Some(m)) if hex(d, 64) && hex(m, 64) => true,
        _ => return Err(INVALID.into()),
    };
    let prefix = if let Some(id) = identity {
        if receipt.schema != Some(3)
            || receipt.cache.as_deref() != Some(raw)
            || receipt.identity.as_deref() != Some(id)
            || !receipt
                .generation
                .strip_prefix("v3-")
                .is_some_and(|g| g.starts_with(&id[..12]))
        {
            return Err(INVALID.into());
        }
        "v3-"
    } else {
        if receipt.schema.is_some()
            || receipt.cache.is_some()
            || (complete && !receipt.identity.as_deref().is_some_and(|id| hex(id, 64)))
            || (!complete && receipt.identity.is_some())
        {
            return Err(INVALID.into());
        }
        "v2-"
    };
    if !receipt
        .generation
        .strip_prefix(prefix)
        .is_some_and(|id| hex(id, 24))
    {
        return Err(INVALID.into());
    }
    Ok(receipt)
}

pub(super) struct Removal {
    cache: PathBuf,
    _locks: Vec<FileLock>,
    generations: Vec<(PathBuf, PathBuf)>,
}

impl Removal {
    pub(super) fn prepare(cache: &Path, receipts: &Path) -> Result<Self> {
        let mut state = Self {
            cache: cache.into(),
            _locks: vec![],
            generations: vec![],
        };
        if cache.starts_with(receipts) || receipts.starts_with(cache) {
            return Err(INVALID.into());
        }
        match fs::symlink_metadata(receipts) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(state),
            Ok(md) if private(&md, true) => (),
            _ => return Err(INVALID.into()),
        }
        if !fs::symlink_metadata(cache).is_ok_and(|md| private(&md, true)) {
            return Err(INVALID.into());
        }
        let (raw, legacy) = keys(cache)?;
        let mut locked = BTreeSet::new();
        // Follow the converter's order. Never create a missing proof of ownership.
        for key in std::iter::once(&raw).chain(&legacy) {
            if let Some(file) = lock_existing(&receipts.join(format!("{key}.lock")))? {
                state._locks.push(file);
                locked.insert(key);
            }
        }
        let mut seen = BTreeSet::new();
        let prefix = format!("{raw}-");
        for entry in fs::read_dir(receipts).map_err(|_| INVALID)? {
            let entry = entry.map_err(|_| INVALID)?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let (key, id) = if name == raw || legacy.contains(name) {
                (name, None)
            } else if let Some(id) = name.strip_prefix(&prefix).filter(|id| hex(id, 64)) {
                (raw.as_str(), Some(id))
            } else {
                continue;
            };
            if !locked.iter().any(|k| k.as_str() == key) {
                return Err(INVALID.into());
            }
            let path = entry.path();
            let receipt = generation(&path, &raw, id)?;
            let output = cache.join(&receipt.generation);
            if !seen.insert(output.clone()) {
                return Err(INVALID.into());
            }
            match fs::symlink_metadata(&output) {
                Err(e) if e.kind() == io::ErrorKind::NotFound => (),
                Ok(md) if private(&md, true) => {
                    if let Some(identity) = id.filter(|_| receipt.digest.is_none()) {
                        let marker = read_proof(&output.join(".idletoken-converting"), 64)?;
                        if marker != identity.as_bytes() {
                            return Err(INVALID.into());
                        }
                    }
                }
                _ => return Err(INVALID.into()),
            }
            state.generations.push((path, output));
        }
        Ok(state)
    }

    pub(super) fn remove(&self) -> Result<u64> {
        let mut freed = 0u64;
        for (receipt, out) in &self.generations {
            match fs::symlink_metadata(out) {
                Ok(md) if private(&md, true) => {
                    freed = freed.saturating_add(super::cache_bytes(out, 0));
                    fs::remove_dir_all(out).map_err(|e| e.to_string())?;
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => (),
                _ => return Err(INVALID.into()),
            }
            fs::remove_file(receipt).map_err(|e| e.to_string())?;
        }
        // Leave unrelated entries intact, including the container marker.
        if !self.generations.is_empty()
            && fs::read_dir(&self.cache).is_ok_and(|mut entries| {
                matches!(entries.next(), Some(Ok(e)) if e.file_name() == ".idletoken-prepared")
                    && entries.next().is_none()
            })
        {
            let _ = fs::remove_file(self.cache.join(".idletoken-prepared"));
            let _ = fs::remove_dir(&self.cache);
        }
        Ok(freed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn path_hash_matches_both_python_generations_including_non_bmp_and_quotes() {
        let path = "/private/tmp/Tests/\u{4e2d}\u{1f4be}-\\-\"\n.it-cache";
        assert_eq!(
            sha(path),
            "cc1eafdda42a07cbc383dcc8d95d2ffdb3294ea81eb2db5aa6c99993aae253fc"
        );
        assert_eq!(
            legacy_key(path),
            "685f7b12ef7cee655777242a05207fc4ec20f58b838774f1fbb3ea065acfcfc5"
        );
    }

    #[test]
    fn mixed_receipts_validate_and_lock_all_generations_before_explicit_removal() {
        let temp = tempfile::tempdir().unwrap();
        let cache = temp.path().join("model.it-cache");
        let receipts = temp.path().join("strata");
        fs::create_dir(&cache).unwrap();
        fs::create_dir(&receipts).unwrap();
        let (raw, legacy) = keys(&cache).unwrap();
        let old = legacy.into_iter().next().unwrap();
        let lock = receipts.join(format!("{raw}.lock"));
        let old_lock = receipts.join(format!("{old}.lock"));
        let marker = cache.join(".idletoken-prepared");
        let old_generation = format!("v2-{}", "0".repeat(24));
        let (a, b) = ("1".repeat(64), "2".repeat(64));
        let a_generation = format!("v3-{}", &a[..24]);
        let b_generation = format!("v3-{}", &b[..24]);
        let unrelated = format!("v3-{}", "3".repeat(24));
        for name in [&old_generation, &a_generation, &b_generation, &unrelated] {
            let dir = cache.join(name);
            fs::create_dir(&dir).unwrap();
            fs::write(dir.join("fixture"), b"weights").unwrap();
        }
        fs::write(&marker, b"IdleToken-Qwen4-v1").unwrap();
        fs::write(&old_lock, []).unwrap();
        fs::write(
            receipts.join(&old),
            json!({
                "generation": old_generation, "identity": sha("legacy"),
                "digest": sha("files"), "metadata": sha("layout")
            })
            .to_string(),
        )
        .unwrap();
        let a_path = receipts.join(format!("{raw}-{a}"));
        let b_path = receipts.join(format!("{raw}-{b}"));
        let tmp = b_path.with_extension("tmp");
        fs::write(&tmp, b"unpublished").unwrap();
        fs::write(
            &a_path,
            json!({
                "schema":3, "cache":raw, "identity":a, "generation":a_generation,
                "digest": sha("A"), "metadata": sha("meta")
            })
            .to_string(),
        )
        .unwrap();
        let valid = json!({"schema":3, "cache":raw, "identity":b, "generation":b_generation});
        fs::write(&b_path, valid.to_string()).unwrap();
        let prepare = || Removal::prepare(&cache, &receipts);
        assert!(prepare().is_err(), "no new converter lock");
        fs::write(&lock, []).unwrap();
        let held = lock_existing(&old_lock).unwrap().unwrap();
        assert!(prepare().is_err());
        drop(held);
        assert!(
            prepare().is_err(),
            "pending generation lacks ownership marker"
        );
        let converting = cache.join(&b_generation).join(".idletoken-converting");
        fs::write(&converting, &a).unwrap();
        assert!(prepare().is_err(), "wrong conversion marker");
        fs::write(&converting, &b).unwrap();
        let mut malformed = valid.clone();
        malformed["digest"] = serde_json::Value::Null;
        fs::write(&b_path, malformed.to_string()).unwrap();
        assert!(prepare().is_err(), "null is not equivalent to pending");
        for (key, invalid) in [
            ("generation", a_generation.clone()),
            ("generation", "../escape".into()),
            ("identity", a.clone()),
            ("cache", sha("another directory")),
            ("digest", sha("missing metadata")),
        ] {
            let mut wrong = valid.clone();
            wrong[key] = json!(invalid);
            fs::write(&b_path, wrong.to_string()).unwrap();
            assert!(prepare().is_err());
            assert!(cache.join(&a_generation).exists() && cache.join(&old_generation).exists());
        }
        fs::write(&b_path, valid.to_string()).unwrap();
        let removal = prepare().unwrap();
        assert!(prepare().is_err());
        assert_eq!(removal.remove().unwrap(), 21 + 64);
        assert!(!a_path.exists() && !b_path.exists() && !receipts.join(old).exists());
        assert!(tmp.exists() && marker.exists() && cache.join(unrelated).exists());
        assert!(lock_existing(&lock).is_err());
        drop(removal);
        assert_eq!(prepare().unwrap().remove().unwrap(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn private_converter_proofs_must_not_be_links() {
        use std::os::unix::fs::symlink;
        let temp = tempfile::tempdir().unwrap();
        let original = temp.path().join("source");
        let path = temp.path().join("receipt");
        fs::write(
            &original,
            json!({"generation":"v2-000000000000000000000000"}).to_string(),
        )
        .unwrap();
        symlink(&original, &path).unwrap();
        assert!(lock_existing(&path).is_err() && generation(&path, "", None).is_err());
        let hard = temp.path().join("duplicate");
        fs::hard_link(&original, &hard).unwrap();
        assert!(lock_existing(&hard).is_err() && generation(&hard, "", None).is_err());
    }
}
