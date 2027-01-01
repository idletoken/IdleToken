use super::{Result, MISSING, UNAVAILABLE};
use std::ffi::{c_void, OsStr};
use std::os::windows::ffi::OsStrExt;
use std::process::Command;

#[repr(C)]
pub(super) struct Tree {
    job: *mut c_void,
    process: *mut c_void,
    reader: *mut c_void,
}

extern "C" {
    fn idletoken_planner_start(
        tree: *mut Tree,
        program: *const u16,
        args: *mut u16,
        env: *mut u16,
    ) -> i32;
    fn idletoken_planner_status(tree: *const Tree) -> i32;
    fn idletoken_planner_read(tree: *const Tree, data: *mut u8, cap: u32) -> i32;
    fn idletoken_planner_stop(tree: *mut Tree);
    fn idletoken_planner_release(tree: *mut Tree);
}

fn wide(value: &OsStr) -> Result<Vec<u16>> {
    let value: Vec<_> = value.encode_wide().collect();
    if value.contains(&0) {
        return Err(UNAVAILABLE.into());
    }
    Ok(value)
}

// Python on Windows receives CRT argv. Always quote and double the runs of
// backslashes preceding a quote (including the final closing quote).
fn quote(line: &mut Vec<u16>, input: &[u16]) {
    const QUOTE: u16 = b'"' as u16;
    const SLASH: u16 = b'\\' as u16;
    line.push(QUOTE);
    let mut slashes = 0;
    for ch in input {
        if *ch == SLASH {
            slashes += 1;
        } else {
            if *ch == QUOTE {
                line.resize(line.len() + slashes + 1, SLASH);
            }
            slashes = 0;
        }
        line.push(*ch);
    }
    line.resize(line.len() + slashes, SLASH);
    line.push(QUOTE);
}

impl Tree {
    pub(super) fn launch<G>(command: Command, check: &impl Fn() -> Result<G>) -> Result<Self> {
        let mut tree = Self {
            job: std::ptr::null_mut(),
            process: std::ptr::null_mut(),
            reader: std::ptr::null_mut(),
        };
        let mut program = wide(command.get_program())?;
        if command.get_current_dir().is_some()
            || !std::path::Path::new(command.get_program()).is_absolute()
            || program.contains(&(b'"' as u16))
        {
            return Err(UNAVAILABLE.into());
        }
        let mut args = Vec::new();
        quote(&mut args, &program);
        program.push(0);
        for arg in command.get_args() {
            args.push(b' ' as u16);
            quote(&mut args, &wide(arg)?);
        }
        args.push(0);
        if args.len() > 32767 {
            return Err(UNAVAILABLE.into());
        }
        // Only explicit host-provided keys. No ambient token or search path.
        let mut env = Vec::new();
        for (key, value) in command.get_envs() {
            let Some(value) = value else { continue };
            let key = key.to_str().ok_or(UNAVAILABLE)?;
            if key.is_empty() || !key.bytes().all(|b| b.is_ascii_uppercase() || b == b'_') {
                return Err(UNAVAILABLE.into());
            }
            env.extend(key.encode_utf16());
            env.push(b'=' as u16);
            env.extend(wide(value)?);
            env.push(0);
        }
        if env.is_empty() {
            env.push(0);
        }
        env.push(0);
        let grant = check()?;
        // All arguments are NUL terminated, live and writable for CreateProcessW.
        // The C code transfers only owned handles into the repr(C) tree.
        let started = unsafe {
            idletoken_planner_start(
                &mut tree,
                program.as_ptr(),
                args.as_mut_ptr(),
                env.as_mut_ptr(),
            )
        };
        drop(grant);
        if started != 1 {
            return Err(MISSING.into());
        }
        Ok(tree)
    }

    pub(super) fn status(&mut self) -> Result<Option<bool>> {
        match unsafe { idletoken_planner_status(self) } {
            0 => Ok(None),
            1 => Ok(Some(true)),
            2 => Ok(Some(false)),
            _ => Err(UNAVAILABLE.into()),
        }
    }

    pub(super) fn read(&mut self, buf: &mut [u8]) -> Result<Option<usize>> {
        let cap = u32::try_from(buf.len()).map_err(|_| UNAVAILABLE)?;
        match unsafe { idletoken_planner_read(self, buf.as_mut_ptr(), cap) } {
            -1 => Ok(None),
            n if n >= 0 && n <= cap as i32 => Ok(Some(n as usize)),
            _ => Err(UNAVAILABLE.into()),
        }
    }

    pub(super) fn terminate(&mut self) {
        unsafe { idletoken_planner_stop(self) };
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        unsafe { idletoken_planner_release(self) };
    }
}
