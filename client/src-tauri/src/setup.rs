//! Read-only checks for a new local deployment. The quota belongs to the
//! destination volume, which may be different from the app or home volume.

use serde_json::Value;
use std::io;
use std::net::{Ipv4Addr, TcpListener};
use std::path::Path;
#[cfg(unix)]
fn available(dir: &Path) -> io::Result<u64> {
    use std::os::unix::ffi::OsStrExt;
    let name = std::ffi::CString::new(dir.as_os_str().as_bytes())?;
    let mut facts = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: name is NUL-terminated and the output is only read on success.
    if unsafe { libc::statvfs(name.as_ptr(), facts.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let facts = unsafe { facts.assume_init() };
    Ok((facts.f_bavail as u64).saturating_mul(facts.f_frsize as u64))
}

#[cfg(windows)]
fn available(dir: &Path) -> io::Result<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(
            name: *const u16,
            available: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    let mut name: Vec<u16> = dir.as_os_str().encode_wide().collect();
    if name.contains(&0) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    name.extend([b'\\' as u16, 0]);
    let mut space = 0;
    // SAFETY: valid UTF-16 path with a terminator, valid output pointer,
    // and null for the two optional fields (we need the user's quota).
    if unsafe {
        GetDiskFreeSpaceExW(
            name.as_ptr(),
            &mut space,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(space)
}

fn volume_path(dir: &Path) -> io::Result<std::path::PathBuf> {
    let absolute = if dir.is_absolute() {
        dir.to_owned()
    } else {
        std::env::current_dir()?.join(dir)
    };
    // A new install will not yet have created its models directory. Never
    // mask permission errors, non-directories, or a broken link as free space.
    for path in absolute.ancestors() {
        match std::fs::metadata(path) {
            Ok(m) if m.is_dir() => return Ok(path.to_owned()),
            Ok(_) => return Err(io::ErrorKind::InvalidInput.into()),
            Err(e)
                if e.kind() == io::ErrorKind::NotFound
                    && std::fs::symlink_metadata(path).is_err() =>
            {
                continue
            }
            Err(e) => return Err(e),
        }
    }
    Err(io::ErrorKind::NotFound.into())
}

pub(crate) fn volume_space(dir: &Path) -> io::Result<u64> {
    available(&volume_path(dir)?)
}

#[cfg(unix)]
fn volume_id(dir: &Path) -> io::Result<u64> {
    use std::os::unix::fs::MetadataExt;
    Ok(std::fs::metadata(volume_path(dir)?)?.dev())
}

#[cfg(windows)]
fn volume_id(dir: &Path) -> io::Result<Vec<u16>> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetVolumePathNameW(file: *const u16, volume: *mut u16, capacity: u32) -> i32;
    }
    let mut path: Vec<_> = volume_path(dir)?
        .canonicalize()?
        .as_os_str()
        .encode_wide()
        .collect();
    path.push(0);
    let mut root = vec![0u16; 32768];
    // SAFETY: the input is NUL-terminated, the output has capacity wide characters.
    if unsafe { GetVolumePathNameW(path.as_ptr(), root.as_mut_ptr(), root.len() as u32) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(root)
}

pub(crate) fn same_volume(a: &Path, b: &Path) -> Option<bool> {
    Some(volume_id(a).ok()? == volume_id(b).ok()?)
}

fn inspect(dir: &Path, port: u16) -> Value {
    let space = volume_space(dir);
    let temp = std::env::temp_dir();
    let temporary = volume_space(&temp);
    let same = same_volume(dir, &temp);
    // Binding does not contact another program or send credentials. The
    // listener drops immediately. The coordinator still checks at launch.
    let bind = if port == 0 {
        Err(io::Error::from(io::ErrorKind::InvalidInput))
    } else {
        TcpListener::bind((Ipv4Addr::LOCALHOST, port)).map(drop)
    };
    let alternative = if bind.is_err() {
        TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .and_then(|s| s.local_addr())
            .ok()
            .map(|a| a.port())
    } else {
        None
    };
    serde_json::json!({
        "temporaryAvailable": temporary.as_ref().ok(),
        "temporaryError": temporary.err().map(|e| e.to_string()),
        "sameVolume": same,
        "available": space.as_ref().ok(),
        "diskError": space.err().map(|e| e.to_string()),
        "portAvailable": bind.is_ok(),
        "alternative": alternative,
        "portError": bind.err().map(|e| e.to_string()),
    })
}

#[tauri::command]
pub async fn deployment_check(dir: String, port: u16) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let path = if dir.is_empty() {
            crate::weights::weights_default_dir()
        } else {
            dir
        };
        inspect(Path::new(&path), port)
    })
    .await
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_folder_inherits_volume_without_writing() {
        let tmp = std::env::temp_dir();
        let new = tmp
            .join(format!("setup-{}-missing", std::process::id()))
            .join("models");
        assert!(!new.exists());
        assert!(volume_space(&new).unwrap() > 0);
        assert!(!new.exists());
        assert!(volume_space(&std::env::current_exe().unwrap().join("models")).is_err());
    }

    #[test]
    fn detects_conflict_but_leaves_original_service_alone() {
        let original = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = original.local_addr().unwrap().port();
        let check = inspect(&std::env::temp_dir(), port);
        assert_eq!(check["sameVolume"], true);
        assert!(check["temporaryAvailable"].as_u64().is_some());
        assert_eq!(check["portAvailable"], false);
        assert_ne!(check["alternative"].as_u64().unwrap(), port as u64);
        assert!(original.local_addr().is_ok());
        drop(original);
        assert_eq!(inspect(&std::env::temp_dir(), port)["portAvailable"], true);
    }
}
