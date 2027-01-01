//! Lifetime locks for validated app-owned files. On Windows, acquire an
//! exclusive handle with share_mode(0) before calling FileLock::acquire.
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub(crate) struct FileLock {
    _file: File,
    #[cfg(unix)]
    owner: u32,
}

impl FileLock {
    pub(crate) fn acquire(file: File) -> io::Result<Self> {
        Self::take(file, false)
    }

    fn take(file: File, shared: bool) -> io::Result<Self> {
        #[cfg(windows)]
        {
            // The corresponding share mode was set at open time.
            let _ = shared;
            single_file(&file)?;
        }
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            let mode = if shared { libc::LOCK_SH } else { libc::LOCK_EX };
            // SAFETY: ownership transfers to this guard for the entire critical section.
            while unsafe { libc::flock(file.as_raw_fd(), mode | libc::LOCK_NB) } != 0 {
                let error = io::Error::last_os_error();
                if error.kind() != io::ErrorKind::Interrupted {
                    return Err(error);
                }
            }
        }
        Ok(Self {
            _file: file,
            #[cfg(unix)]
            owner: std::process::id(),
        })
    }
}

const INVALID: &str = "WEIGHTS_INVALID";
const BUSY: &str = "DEPLOYMENT_BUSY";
type Result<T> = std::result::Result<T, String>;
pub(super) type Identity = (u64, u64);

/// Use the directory object as the key. Drive case, bind mounts, junctions
/// and the macOS /var alias must not create independent writer namespaces.
#[cfg(unix)]
pub(super) fn identity(path: &Path) -> Result<Identity> {
    use std::os::unix::fs::MetadataExt;
    let md = fs::symlink_metadata(path).map_err(|_| INVALID)?;
    if !md.is_dir() || md.ino() == 0 {
        return Err(INVALID.into());
    }
    Ok((md.dev(), md.ino()))
}

#[cfg(windows)]
fn object_identity(handle: &File, directory: bool) -> Result<Identity> {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    #[derive(Default)]
    struct Information {
        attributes: u32,
        times: [u32; 6],
        volume: u32,
        size: [u32; 2],
        links: u32,
        high: u32,
        low: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandle(handle: *mut std::ffi::c_void, info: *mut Information)
            -> i32;
    }
    let mut info = Information::default();
    // SAFETY: Information matches BY_HANDLE_FILE_INFORMATION. The borrowed
    // handle stays live until the SDK finishes filling its output.
    let ok = unsafe { GetFileInformationByHandle(handle.as_raw_handle(), &mut info) };
    let index = (u64::from(info.high) << 32) | u64::from(info.low);
    let expected = if directory { 0x10 } else { 0 };
    if ok == 0 || info.attributes & 0x410 != expected || index == 0 {
        return Err(INVALID.into());
    }
    Ok((info.volume.into(), index))
}

#[cfg(windows)]
pub(super) fn identity(path: &Path) -> Result<Identity> {
    use std::os::windows::fs::OpenOptionsExt;
    // FILE_READ_ATTRIBUTES, BACKUP_SEMANTICS and OPEN_REPARSE_POINT. Resolve
    // the user's root first, but never follow a nested junction under it.
    let handle = File::options()
        .access_mode(0x80)
        .custom_flags(0x0220_0000)
        .open(path)
        .map_err(|_| INVALID)?;
    object_identity(&handle, true)
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetFileInformationByHandleEx(
        handle: *mut std::ffi::c_void,
        class: i32,
        info: *mut std::ffi::c_void,
        size: u32,
    ) -> i32;
}

#[cfg(windows)]
fn change_time(ticks: i64) -> Result<std::time::Duration> {
    // Windows counts 100 ns intervals since 1601. Subtract before converting
    // the remainder to nanoseconds so the absolute timestamp cannot overflow.
    const EPOCH: u64 = 116_444_736_000_000_000;
    let elapsed = u64::try_from(ticks)
        .ok()
        .and_then(|n| n.checked_sub(EPOCH))
        .ok_or(INVALID)?;
    Ok(std::time::Duration::new(
        elapsed / 10_000_000,
        (elapsed % 10_000_000) as u32 * 100,
    ))
}

/// Bind every field to one open object. This is a metadata observation, not
/// a lock: verification may still own a writable temporary file handle.
#[cfg(windows)]
pub(super) fn weight_file(path: &Path) -> Result<(fs::Metadata, String, std::time::Duration)> {
    use std::os::windows::{
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawHandle,
    };
    #[derive(Default)]
    #[repr(C)]
    struct BasicInfo {
        created: i64,
        accessed: i64,
        written: i64,
        changed: i64,
        attributes: u32,
    }
    const FILE_BASIC_INFO: i32 = 0;
    let file = File::options()
        .access_mode(0x80) // FILE_READ_ATTRIBUTES
        .share_mode(7) // allow read, write and delete
        .custom_flags(0x0020_0000) // OPEN_REPARSE_POINT
        .open(path)
        .map_err(|_| INVALID)?;
    let (volume, index) = object_identity(&file, false)?;
    let md = file.metadata().map_err(|_| INVALID)?;
    let mut basic = BasicInfo::default();
    // SAFETY: BasicInfo has the FILE_BASIC_INFO layout. The SDK writes at
    // most the supplied buffer size and the file stays open for the call.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FILE_BASIC_INFO,
            (&mut basic as *mut BasicInfo).cast(),
            std::mem::size_of::<BasicInfo>() as u32,
        )
    };
    if ok == 0
        || !md.is_file()
        || basic.attributes & 0x410 != 0
        || basic.attributes != md.file_attributes()
        || basic.created as u64 != md.creation_time()
        || basic.written as u64 != md.last_write_time()
    {
        return Err(INVALID.into());
    }
    // The first two fields identify a previously managed file. They cannot
    // match a legacy marker that recorded creation time and attributes only.
    let id = format!(
        "win{volume}-{index}:{}:{}:{}",
        md.creation_time(),
        basic.attributes,
        basic.changed
    );
    Ok((md, id, change_time(basic.changed)?))
}

fn canonical(path: &Path) -> Result<PathBuf> {
    if !path.is_absolute()
        || path
            .components()
            .any(|p| p == std::path::Component::ParentDir)
    {
        return Err(INVALID.into());
    }
    path.canonicalize().map_err(|_| INVALID.into())
}

// Create one component at a time. Never chmod a pre-existing user folder
// or create a descendant through a link supplied in the private path.
fn private_child(parent: &Path, name: &str) -> Result<PathBuf> {
    let path = parent.join(name);
    #[cfg(unix)]
    let created =
        std::os::unix::fs::DirBuilderExt::mode(&mut fs::DirBuilder::new(), 0o700).create(&path);
    #[cfg(windows)]
    let created = fs::create_dir(&path);
    match created {
        Ok(()) => (),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
        Err(_) => return Err(INVALID.into()),
    }
    let md = fs::symlink_metadata(&path).map_err(|_| INVALID)?;
    if !md.is_dir() || super::metadata_is_link(&md) || !super::owned_by_user(&md) {
        return Err(INVALID.into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let forbidden = if name == ".idletoken" { 0o022 } else { 0o077 };
        if md.mode() & forbidden != 0 {
            return Err(INVALID.into());
        }
    }
    Ok(path)
}

fn lock_error(e: io::Error) -> String {
    if e.kind() == io::ErrorKind::WouldBlock
        || (cfg!(windows) && matches!(e.raw_os_error(), Some(32 | 33)))
    {
        BUSY.into()
    } else {
        INVALID.into()
    }
}

fn named_lock(path: &Path, shared: bool) -> Result<FileLock> {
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
        // Ancestors can coexist with other descendant reservations. Both
        // exclude a root writer opened without sharing. No delete sharing.
        options
            .share_mode(if shared { 3 } else { 0 })
            .custom_flags(0x0020_0000);
    }
    let file = options.open(path).map_err(lock_error)?;
    check_lock(path, &file)?;
    let lock = FileLock::take(file, shared).map_err(lock_error)?;
    check_lock(path, &lock._file)?;
    Ok(lock)
}

fn check_lock(_path: &Path, file: &File) -> Result<()> {
    let md = file.metadata().map_err(|_| INVALID)?;
    if !md.is_file() || md.len() != 0 || super::metadata_is_link(&md) || !super::owned_by_user(&md)
    {
        return Err(INVALID.into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let named = fs::symlink_metadata(_path).map_err(|_| INVALID)?;
        if md.nlink() != 1
            || named.nlink() != 1
            || named.mode() & 0o077 != 0
            || (md.dev(), md.ino()) != (named.dev(), named.ino())
        {
            return Err(INVALID.into());
        }
    }
    Ok(())
}

struct Claim {
    writer: FileLock,
    coordinator: PathBuf,
}

impl Claim {
    fn take(base: &Path, id: Identity, shared: bool) -> Result<Self> {
        let parent = private_child(base, &format!("{:016x}-{:016x}", id.0, id.1))?;
        let dir = private_child(&parent, "installation-v1")?;
        let writer = named_lock(&dir.join("installation.lock"), shared)?;
        let coordinator = dir.join("coordinator.lock");
        // A hard-killed desktop may leave a coordinator finishing shutdown.
        // Its own independent lock survives until the actual process exits.
        drop(named_lock(&coordinator, shared)?);
        Ok(Self {
            writer,
            coordinator,
        })
    }

    fn check(&self) -> Result<()> {
        check_lock(
            &self.coordinator.with_file_name("installation.lock"),
            &self.writer._file,
        )
    }
}

#[derive(Default)]
struct Nested {
    by_id: BTreeMap<Identity, Claim>,
    by_path: BTreeMap<PathBuf, Identity>,
}

/// The official and independent clients have distinct app-data directories.
/// Arbitration must instead be per user and per physical model directory.
/// Keep the empty lock files forever. Only their live handles mean "busy".
pub(crate) struct DirectoryLock {
    base: PathBuf,
    root: PathBuf,
    id: Identity,
    claim: Claim,
    ancestors: Vec<Claim>,
    nested: Mutex<Nested>,
}

impl DirectoryLock {
    pub(crate) fn open(root: &Path) -> Result<Self> {
        #[cfg(unix)]
        let home = std::env::var_os("HOME");
        #[cfg(windows)]
        let home = std::env::var_os("USERPROFILE");
        Self::open_in(root, Path::new(&home.ok_or(INVALID)?))
    }

    pub(super) fn open_in(requested: &Path, home: &Path) -> Result<Self> {
        let root = canonical(requested)?;
        let id = identity(&root)?;
        let base = private_child(
            &private_child(&canonical(home)?, ".idletoken")?,
            "model-locks-v1",
        )?;
        let claim = Claim::take(&base, id, false)?;
        let mut seen = BTreeSet::from([id]);
        let mut ancestors = vec![];
        // Choosing a repository subdirectory as a second root must conflict
        // with its parent in either acquisition order. Siblings may coexist.
        for path in root.ancestors().skip(1) {
            let parent = identity(path)?;
            if seen.insert(parent) {
                ancestors.push(Claim::take(&base, parent, true)?);
            }
        }
        let guard = Self {
            base,
            root,
            id,
            claim,
            ancestors,
            nested: Mutex::new(Nested::default()),
        };
        guard.check_root(requested)?;
        Ok(guard)
    }

    pub(crate) fn coordinator_path(&self) -> &Path {
        &self.claim.coordinator
    }

    // A selected shard directory can be bind-mounted under an unrelated
    // root. Preserve its physical identity in the coordinator too. Only
    // fixed-width directory identifiers cross the process boundary.
    #[cfg(unix)]
    pub(crate) fn nested_coordinators(&self) -> Result<String> {
        let nested = self.nested.lock().map_err(|_| INVALID)?;
        if nested.by_id.len() > 128 {
            return Err(INVALID.into());
        }
        Ok(nested
            .by_id
            .keys()
            .map(|(dev, ino)| format!("{dev:016x}-{ino:016x}"))
            .collect::<Vec<_>>()
            .join(","))
    }

    pub(crate) fn check_root(&self, root: &Path) -> Result<()> {
        if identity(&canonical(root)?)? != self.id || identity(&self.root)? != self.id {
            return Err(INVALID.into());
        }
        self.claim.check()?;
        let nested = self.nested.lock().map_err(|_| INVALID)?;
        for (dir, id) in &nested.by_path {
            if identity(dir)? != *id {
                return Err(INVALID.into());
            }
        }
        for claim in self.ancestors.iter().chain(nested.by_id.values()) {
            claim.check()?;
        }
        Ok(())
    }

    /// Check only the selected files' directory chains. A bind mount below
    /// the model root can also be a separate client's top-level directory.
    pub(crate) fn protect_files(&self, names: &[String]) -> Result<()> {
        let mut nested = self.nested.lock().map_err(|_| INVALID)?;
        for name in names {
            let relative = super::validate_weight_relative(name).map_err(|_| INVALID)?;
            let mut dir = self.root.clone();
            for part in relative.parent().ok_or(INVALID)?.components() {
                dir.push(part);
                if let Some(previous) = nested.by_path.get(&dir) {
                    if identity(&dir)? != *previous {
                        return Err(INVALID.into());
                    }
                    continue;
                }
                match fs::symlink_metadata(&dir) {
                    Err(e) if e.kind() == io::ErrorKind::NotFound => break,
                    Ok(md) if md.is_dir() && !super::metadata_is_link(&md) => (),
                    _ => return Err(INVALID.into()),
                }
                let id = identity(&dir)?;
                if id != self.id {
                    if let std::collections::btree_map::Entry::Vacant(entry) =
                        nested.by_id.entry(id)
                    {
                        entry.insert(Claim::take(&self.base, id, false)?);
                    }
                }
                nested.by_path.insert(dir.clone(), id);
            }
        }
        drop(nested);
        self.check_root(&self.root)
    }
}

// MetadataExt on the minimum supported Rust toolchain does not expose the
// link count. Query the same exclusive handle rather than reopening by path.
#[cfg(windows)]
fn single_file(file: &File) -> io::Result<()> {
    use std::{mem, os::windows::io::AsRawHandle};
    #[derive(Default)]
    #[repr(C)]
    struct StandardInfo {
        allocation_size: i64,
        end_of_file: i64,
        links: u32,
        deleting: u8,
        directory: u8,
    }
    const FILE_STANDARD_INFO: i32 = 1;
    let mut info = StandardInfo::default();
    // SAFETY: file remains open, and the SDK's FILE_STANDARD_INFO layout
    // and byte size are provided for this writable stack value.
    if unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FILE_STANDARD_INFO,
            (&mut info as *mut StandardInfo).cast(),
            mem::size_of::<StandardInfo>() as u32,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    if info.links != 1 || info.deleting != 0 || info.directory != 0 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(())
}

#[cfg(unix)]
impl Drop for FileLock {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        if self.owner != std::process::id() {
            return;
        }
        // A concurrent spawn can briefly duplicate our open file description
        // before exec closes its descriptors. Only the original process may
        // end the lock. A crashed owner is still handled by the kernel.
        // SAFETY: the guard owns the locked descriptor throughout drop.
        while unsafe { libc::flock(self._file.as_raw_fd(), libc::LOCK_UN) } != 0 {
            if io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn windows_change_time_is_exact_to_one_filetime_tick() {
        use std::time::Duration;
        let epoch = 116_444_736_000_000_000;
        assert!(change_time(-1).is_err());
        assert!(change_time(epoch - 1).is_err());
        assert_eq!(change_time(epoch).unwrap(), Duration::ZERO);
        assert_eq!(change_time(epoch + 10_000_001).unwrap(), Duration::new(1, 100));
        assert_eq!(
            change_time(i64::MAX).unwrap().as_nanos(),
            (i64::MAX - epoch) as u128 * 100
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_weight_identity_accepts_temp_writers_and_tracks_the_file() {
        use std::io::Write;
        use std::os::windows::fs::MetadataExt;
        let (_home, root) = fixture();
        let mut temp = tempfile::NamedTempFile::new_in(&root).unwrap();
        temp.write_all(b"weights").unwrap();
        temp.as_file().sync_all().unwrap();
        let (md, id, changed) = weight_file(temp.path()).unwrap();
        assert_eq!(md.len(), 7);
        let parts: Vec<_> = id.split(':').collect();
        assert_eq!(parts.len(), 4);
        assert!(parts[0].starts_with("win"));
        assert_eq!(parts[1], md.creation_time().to_string());
        assert_eq!(parts[2], md.file_attributes().to_string());
        assert_eq!(change_time(parts[3].parse().unwrap()).unwrap(), changed);
        assert!(weight_file(&root).is_err());
        let path = root.join("weights.bin");
        temp.persist_noclobber(&path).unwrap();
        assert_eq!(weight_file(&path).unwrap().1.split(':').next(), Some(parts[0]));
        let kept = root.join("kept.bin");
        fs::rename(&path, kept).unwrap();
        fs::write(&path, b"replace").unwrap();
        assert_ne!(weight_file(&path).unwrap().1.split(':').next(), Some(parts[0]));
    }

    fn fixture() -> (tempfile::TempDir, PathBuf) {
        let home = tempfile::tempdir().unwrap();
        let root = home.path().join("models");
        fs::create_dir(&root).unwrap();
        (home, root)
    }

    #[test]
    fn another_application_cannot_open_the_same_directory_until_release() {
        // Run the same test in an independent process, without any shared
        // program state. Exit directly to exercise the no-destructors path.
        if std::env::var_os("DIRECTORY_LOCK_PROBE_CHILD").is_some() {
            let dir = std::env::current_dir().unwrap().join("models");
            let held = DirectoryLock::open(&dir);
            std::process::exit(match &held {
                Ok(_) => 41,
                Err(e) if e == BUSY => 42,
                Err(e) => panic!("unexpected directory lock error: {e}"),
            });
        }
        let (home, root) = fixture();
        let probe = || {
            std::process::Command::new(std::env::current_exe().unwrap())
                .arg("--exact")
                .arg(std::thread::current().name().unwrap())
                .current_dir(home.path())
                .env("HOME", home.path())
                .env("USERPROFILE", home.path())
                .env("DIRECTORY_LOCK_PROBE_CHILD", "1")
                .status()
                .unwrap()
                .code()
        };
        let parent = DirectoryLock::open_in(&root, home.path()).unwrap();
        assert_eq!(probe(), Some(42));
        drop(parent);
        assert_eq!(probe(), Some(41));
        assert!(DirectoryLock::open_in(&root, home.path()).is_ok());
    }

    #[test]
    fn reservations_exclude_overlaps_in_both_orders_but_allow_siblings() {
        let (home, root) = fixture();
        let a = root.join("a");
        let b = root.join("b");
        fs::create_dir(&a).unwrap();
        fs::create_dir(&b).unwrap();
        let open = |path: &Path| DirectoryLock::open_in(path, home.path());
        let parent = open(&root).unwrap();
        assert_eq!(open(&a).err().as_deref(), Some(BUSY));
        drop(parent);
        let first = open(&a).unwrap();
        let second = open(&b).unwrap();
        assert_eq!(open(&root).err().as_deref(), Some(BUSY));
        let coordinator = named_lock(first.coordinator_path(), false).unwrap();
        drop((first, second));
        assert_eq!(open(&a).err().as_deref(), Some(BUSY));
        let resumed = open(&root).unwrap();
        assert_eq!(
            resumed.protect_files(&["a/x.gguf".into()]).unwrap_err(),
            BUSY
        );
        drop(coordinator);
        resumed.protect_files(&["a/x.gguf".into()]).unwrap();
    }

    #[test]
    fn only_existing_selected_directories_are_bound_and_rechecked() {
        let (home, root) = fixture();
        let hold = DirectoryLock::open_in(&root, home.path()).unwrap();
        let paths = ["split/a.gguf".into(), "split/b.gguf".into()];
        hold.protect_files(&paths).unwrap();
        let dir = root.join("split");
        assert!(!dir.exists());
        fs::create_dir(&dir).unwrap();
        hold.protect_files(&paths).unwrap();
        #[cfg(unix)]
        {
            let (dev, ino) = identity(&dir).unwrap();
            assert_eq!(
                hold.nested_coordinators().unwrap(),
                format!("{dev:016x}-{ino:016x}")
            );
        }
        assert_eq!(
            hold.protect_files(&["../bad.gguf".into()]).unwrap_err(),
            INVALID
        );
        fs::rename(&dir, root.join("previous")).unwrap();
        fs::create_dir(&dir).unwrap();
        assert_eq!(hold.check_root(&root).unwrap_err(), INVALID);
        assert_eq!(hold.protect_files(&paths).unwrap_err(), INVALID);
        drop(hold);
        let hold = DirectoryLock::open_in(&root, home.path()).unwrap();
        fs::rename(&root, home.path().join("old")).unwrap();
        fs::create_dir(&root).unwrap();
        assert_eq!(hold.check_root(&root).unwrap_err(), INVALID);
    }

    #[test]
    fn refuses_hard_linked_or_nonempty_coordination_files_without_repairing_them() {
        let (home, root) = fixture();
        let open = || DirectoryLock::open_in(&root, home.path());
        let coordinator = open().unwrap().coordinator_path().to_owned();
        assert!(coordinator.ends_with(Path::new("installation-v1").join("coordinator.lock")));
        let other = home.path().join("other");
        fs::hard_link(&coordinator, &other).unwrap();
        assert_eq!(open().err().as_deref(), Some(INVALID));
        fs::remove_file(&other).unwrap();
        fs::write(&coordinator, b"preserve this").unwrap();
        assert_eq!(open().err().as_deref(), Some(INVALID));
        assert_eq!(fs::read(&coordinator).unwrap(), b"preserve this");
    }

    #[cfg(unix)]
    #[test]
    fn absolute_aliases_share_one_lease_without_writing_the_model_folder() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let (home, root) = fixture();
        let alias = home.path().join("alias");
        symlink(&root, &alias).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o555)).unwrap();
        let open = |path: &Path| DirectoryLock::open_in(path, home.path());
        let held = open(&alias).unwrap();
        assert_eq!(open(&root).err().as_deref(), Some(BUSY));
        held.check_root(&root).unwrap();
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
        assert_eq!(root.metadata().unwrap().permissions().mode() & 0o777, 0o555);
        assert!(held.coordinator_path().starts_with(
            home.path()
                .canonicalize()
                .unwrap()
                .join(".idletoken/model-locks-v1")
        ));
        fs::remove_file(&alias).unwrap();
        symlink(home.path(), &alias).unwrap();
        assert_eq!(held.check_root(&alias).unwrap_err(), INVALID);
    }

    #[cfg(unix)]
    #[test]
    fn private_links_unsafe_permissions_and_replaced_writers_fail_closed() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let (home, root) = fixture();
        let private = home.path().join(".idletoken");
        let open = || DirectoryLock::open_in(&root, home.path());
        symlink(&root, &private).unwrap();
        assert_eq!(open().err().as_deref(), Some(INVALID));
        assert!(!root.join("model-locks-v1").exists());
        fs::remove_file(&private).unwrap();
        let held = open().unwrap();
        symlink(home.path(), root.join("outside")).unwrap();
        assert_eq!(
            held.protect_files(&["outside/file.gguf".into()])
                .unwrap_err(),
            INVALID
        );
        let writer = held.coordinator_path().with_file_name("installation.lock");
        let moved = writer.with_extension("old");
        fs::rename(&writer, &moved).unwrap();
        symlink(&moved, &writer).unwrap();
        assert_eq!(held.check_root(&root).unwrap_err(), INVALID);
        drop(held);
        assert_eq!(open().err().as_deref(), Some(INVALID));
        fs::remove_file(&writer).unwrap();
        fs::rename(&moved, &writer).unwrap();
        fs::set_permissions(&writer, fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(open().err().as_deref(), Some(INVALID));
        assert_eq!(
            writer.metadata().unwrap().permissions().mode() & 0o777,
            0o644
        );
    }

    fn take(path: &std::path::Path) -> io::Result<FileLock> {
        let mut options = File::options();
        options.read(true).write(true);
        #[cfg(windows)]
        std::os::windows::fs::OpenOptionsExt::share_mode(&mut options, 0);
        FileLock::acquire(options.open(path)?)
    }

    #[test]
    fn competing_holders_cannot_end_the_owners_lock() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("private.lock");
        std::fs::write(&path, []).unwrap();
        let held = take(&path).unwrap();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| assert!(take(&path).is_err()));
            }
        });
        assert!(take(&path).is_err());
        #[cfg(unix)]
        let inherited = held._file.try_clone().unwrap();
        drop(held);
        let next = take(&path).unwrap();
        #[cfg(unix)]
        drop(inherited);
        assert!(take(&path).is_err());
        drop(next);
        assert!(take(&path).is_ok());
    }
}
