//! The deployment controller owns the immutable launch plan. The source
//! assembly adds no external service or extra launch arguments.
use std::path::{Path, PathBuf};

pub(crate) fn prepare(
    _exe: &Path,
    _key: &str,
    _ctx: u32,
    entry: &mut PathBuf,
    _receipt: &mut Vec<String>,
) -> Result<(), String> {
    if entry.file_name() != Some("serve_local.py".as_ref()) || !entry.is_file() {
        return Err("LOCAL_RUNTIME_MISSING".into());
    }
    Ok(())
}

pub(crate) fn prefer_existing() -> bool {
    false
}

pub(crate) fn reviewed_change(_exe: &Path, _key: &str, _ctx: u32) -> bool {
    false
}

pub(crate) fn commit_change(
    _exe: &Path,
    _key: &str,
    _ctx: u32,
    commit: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    commit()
}

pub(crate) fn commit_rebound(
    _exe: &Path,
    _key: &str,
    _ctx: u32,
    _peers: &[(PathBuf, String)],
    commit: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    commit()
}
