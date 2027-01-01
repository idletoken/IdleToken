//! The host owns the module list and bytes, independent of the download cache.
use sha2::{Digest, Sha256};
use std::path::Path;

const CHANGED: &str = "[LOCAL_RUNTIME_MISSING] desktop adapter mismatch";
const BUNDLE: &[(&str, &[u8])] = include!(concat!(env!("OUT_DIR"), "/bootstrap.rs"));

fn checked_file(root: &Path, name: &str, expected: &[u8]) -> Result<(), String> {
    let path = root.join(name);
    let meta = path.symlink_metadata().map_err(|_| CHANGED)?;
    if !meta.is_file()
        || crate::weights::metadata_is_link(&meta)
        || meta.len() != expected.len() as u64
        || std::fs::read(&path).ok().as_deref() != Some(expected)
    {
        return Err(CHANGED.to_owned());
    }
    Ok(())
}

pub(crate) fn checked_digest(root: &Path, files: &[(&str, &[u8])]) -> Result<String, String> {
    let mut bundle = Sha256::new();
    for &(name, bytes) in files {
        checked_file(root, name, bytes)?;
        bundle.update(name.as_bytes());
        bundle.update(Sha256::digest(bytes));
    }
    Ok(format!("{:x}", bundle.finalize()))
}

pub(crate) fn digest(root: &Path) -> Result<String, String> {
    if crate::weights::metadata_is_link(&root.symlink_metadata().map_err(|_| CHANGED)?) {
        return Err(CHANGED.to_owned());
    }
    checked_file(
        root,
        "bootstrap.list",
        include_bytes!("../../local-engine/bootstrap.list"),
    )?;
    for entry in root.read_dir().map_err(|_| CHANGED)? {
        let entry = entry.map_err(|_| CHANGED)?;
        let name = entry.file_name().into_string().map_err(|_| CHANGED)?;
        let meta = entry.path().symlink_metadata().map_err(|_| CHANGED)?;
        // Python resolves a package directory before a module of the same
        // name, and -B alone does not suppress reading existing bytecode.
        let allowed = if meta.is_dir() {
            matches!(name.as_str(), "python" | "packages" | "terminal")
        } else {
            meta.is_file()
                && (BUNDLE.iter().any(|&(file, _)| file == name)
                    || matches!(
                        name.as_str(),
                        "bootstrap.list"
                            | ".idletoken-runtime"
                            | "components.json"
                            | "native-builds.json"
                            | "performance.json"
                            | ".DS_Store"
                    ))
        };
        if !allowed || crate::weights::metadata_is_link(&meta) {
            return Err(CHANGED.to_owned());
        }
    }
    checked_digest(root, BUNDLE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_changed_or_extra_modules_invalidate_bootstrap() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        assert!(digest(dir).is_err());
        for &(name, bytes) in BUNDLE {
            std::fs::write(dir.join(name), bytes).unwrap();
        }
        std::fs::write(
            dir.join("bootstrap.list"),
            include_bytes!("../../local-engine/bootstrap.list"),
        )
        .unwrap();
        assert_eq!(digest(dir).unwrap().len(), 64);
        let extra = dir.join("unexpected.py");
        std::fs::write(&extra, "pass").unwrap();
        assert!(digest(dir).is_err());
        std::fs::remove_file(extra).unwrap();
        for name in ["serve_local", "__pycache__"] {
            let package = dir.join(name);
            std::fs::create_dir(&package).unwrap();
            std::fs::write(package.join("__init__.py"), b"pass").unwrap();
            assert!(digest(dir).is_err());
            std::fs::remove_dir_all(package).unwrap();
        }
        #[cfg(unix)]
        {
            let alias = dir.join("packages");
            std::os::unix::fs::symlink(dir, &alias).unwrap();
            assert!(digest(dir).is_err());
            std::fs::remove_file(alias).unwrap();
        }
        for name in ["python", "terminal", "packages"] {
            std::fs::create_dir(dir.join(name)).unwrap();
        }
        assert!(digest(dir).is_ok());
        std::fs::write(dir.join("serve_local.py"), b"modified").unwrap();
        assert!(digest(dir).is_err());
    }
}
