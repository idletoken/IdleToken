use super::{Result, MISSING, TICK, UNAVAILABLE};
use std::io::{ErrorKind, Read};
use std::os::fd::AsRawFd;
use std::os::unix::process::CommandExt;
use std::process::{Child, ChildStdout, Command, Stdio};

// Use the same verified interpreter, with no adapter imports, inherited
// environment or site initialization. Rust's stdin writer is close-on-exec.
// The guardian is its own group leader and can signal only its own group.
// This also avoids running Rust/Python callbacks in a forked desktop process.
const GUARD: &str = r#"
import os, signal
leader = os.getpid()
if leader <= 1 or os.getpgrp() != leader:
    os._exit(125)
signal.pthread_sigmask(signal.SIG_BLOCK, (signal.SIGINT, signal.SIGTERM, signal.SIGHUP))
try:
    os.write(1, b'G')
    os.read(0, 1)
finally:
    os.killpg(leader, signal.SIGKILL)
"#;

fn nonblocking(pipe: &ChildStdout) -> Result<()> {
    let fd = pipe.as_raw_fd();
    // The pipe owns the descriptor throughout both operations.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        if flags < 0 || libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) < 0 {
            return Err(UNAVAILABLE.into());
        }
    }
    Ok(())
}

fn read(pipe: &mut ChildStdout, buf: &mut [u8]) -> Result<Option<usize>> {
    match pipe.read(buf) {
        Ok(n) => Ok(Some(n)),
        Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => Ok(None),
        Err(_) => Err(UNAVAILABLE.into()),
    }
}

struct Group(Child);

impl Group {
    fn start<G>(planner: &Command, check: &impl Fn() -> Result<G>) -> Result<Self> {
        let mut group = Group(
            Command::new(planner.get_program())
                .env_clear()
                .args(["-I", "-B", "-S", "-X", "utf8", "-c", GUARD])
                .process_group(0)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|_| MISSING)?,
        );
        let pipe = group.0.stdout.as_mut().ok_or(UNAVAILABLE)?;
        nonblocking(pipe)?;
        let mut byte = [0u8];
        loop {
            check()?;
            match read(pipe, &mut byte)? {
                Some(1) if byte[0] == b'G' => return Ok(group),
                Some(_) => return Err(UNAVAILABLE.into()),
                None => std::thread::sleep(TICK),
            }
        }
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        // Reap the leader only *after* signalling. Even if a faulty helper
        // died first, its child PID cannot be recycled in the meantime.
        if let Ok(id) = i32::try_from(self.0.id()) {
            if id > 1 {
                unsafe { libc::kill(-id, libc::SIGKILL) };
            }
        }
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub(super) struct Tree {
    group: Option<Group>,
    child: Child,
}

impl Tree {
    pub(super) fn launch<G>(mut command: Command, check: &impl Fn() -> Result<G>) -> Result<Self> {
        let group = Group::start(&command, check)?;
        let leader = i32::try_from(group.0.id()).map_err(|_| UNAVAILABLE)?;
        // A missing or foreign group causes spawn itself to fail before exec.
        command
            .process_group(leader)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let grant = check()?;
        let child = command.spawn();
        drop(grant);
        let child = child.map_err(|_| MISSING)?;
        let tree = Self {
            group: Some(group),
            child,
        };
        nonblocking(tree.child.stdout.as_ref().ok_or(UNAVAILABLE)?)?;
        Ok(tree)
    }

    pub(super) fn status(&mut self) -> Result<Option<bool>> {
        let guard = self.group.as_mut().ok_or(UNAVAILABLE)?;
        if read(guard.0.stdout.as_mut().ok_or(UNAVAILABLE)?, &mut [0u8])?.is_some() {
            return Err(UNAVAILABLE.into());
        }
        Ok(self
            .child
            .try_wait()
            .map_err(|_| UNAVAILABLE)?
            .map(|s| s.success()))
    }

    pub(super) fn read(&mut self, buf: &mut [u8]) -> Result<Option<usize>> {
        read(self.child.stdout.as_mut().ok_or(UNAVAILABLE)?, buf)
    }

    pub(super) fn terminate(&mut self) {
        if let Some(group) = self.group.take() {
            drop(group);
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        self.terminate();
    }
}
