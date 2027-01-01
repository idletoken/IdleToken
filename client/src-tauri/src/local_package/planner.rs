//! Supervise a single preflight. A successful interpreter exit is not proof
//! that native probes have stopped or released their copies of stdout.
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;
use std::time::{Duration, Instant};

#[cfg(unix)]
mod unix;
#[cfg(unix)]
use unix::Tree;
#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows::Tree;

type Result<T> = std::result::Result<T, String>;
const UNAVAILABLE: &str = "PLAN_UNAVAILABLE";
const MISSING: &str = "LOCAL_RUNTIME_MISSING";
const MAX_RESPONSE: usize = 1 << 20;
const TICK: Duration = Duration::from_millis(15);

pub(super) const REVOKED: &str = "DISTRIBUTION_REVOKED";

pub(super) fn withdrawn(key: &str) -> Value {
    serde_json::json!({"key":key,"reason":REVOKED,"status":"blocked",
        "gpuBytes":null,"ramBytes":null,"effectiveContext":null})
}

// The bundled v1 interpreter handles several approved profiles at once.
// A withdrawal kills that invocation, including native helpers. Re-plan
// only a strictly smaller set, never a selected or full-package review.
pub(super) fn run_group(
    profiles: &BTreeMap<String, BTreeSet<String>>,
    scoped: bool,
    authorize: impl Fn(&BTreeSet<String>) -> Result<()>,
    mut run: impl FnMut(&BTreeSet<String>, &BTreeSet<String>) -> Result<Vec<Value>>,
) -> Result<Vec<Value>> {
    let mut previous = None;
    loop {
        let mut keys = BTreeSet::new();
        let mut digests = BTreeSet::new();
        let mut rows = Vec::new();
        for (key, ids) in profiles {
            match authorize(ids) {
                Ok(()) => {
                    keys.insert(key.clone());
                    digests.extend(ids.iter().cloned());
                }
                Err(e) if !scoped && e == REVOKED => rows.push(withdrawn(key)),
                Err(e) => return Err(e),
            }
        }
        if keys.is_empty() {
            return Ok(rows);
        }
        if previous.is_some_and(|n| keys.len() >= n) {
            return Err(REVOKED.into());
        }
        match run(&keys, &digests) {
            Err(e) if !scoped && e == REVOKED => previous = Some(keys.len()),
            Err(e) => return Err(e),
            Ok(results) => {
                rows.extend(
                    results
                        .into_iter()
                        .filter(|row| row["key"].as_str().is_some_and(|key| keys.contains(key))),
                );
                return Ok(rows);
            }
        }
    }
}

pub(super) fn execute<G>(
    command: Command,
    authorized: impl Fn() -> Result<G>,
    timeout: Duration,
) -> Result<Value> {
    let deadline = Instant::now() + timeout;
    let check = || {
        let grant = authorized()?;
        if Instant::now() >= deadline {
            return Err(UNAVAILABLE.into());
        }
        Ok(grant)
    };
    check()?;
    let mut tree = Tree::launch(command, &check)?;
    let mut bytes = Vec::new();
    let mut buffer = [0u8; 16 * 1024];
    let mut finished = false;
    let mut eof = false;
    // Nonblocking reads keep the deadline and cancellation in force even
    // after the direct child exited. No detached reader can retain the pipe.
    while !finished || !eof {
        check()?;
        if !finished {
            if let Some(ok) = tree.status()? {
                tree.terminate();
                if !ok {
                    return Err(UNAVAILABLE.into());
                }
                finished = true;
            }
        }
        if !eof {
            match tree.read(&mut buffer)? {
                Some(0) => eof = true,
                Some(n) if bytes.len() + n > MAX_RESPONSE => return Err(UNAVAILABLE.into()),
                Some(n) => {
                    bytes.extend_from_slice(&buffer[..n]);
                    continue;
                }
                None => {}
            }
        }
        if !finished || !eof {
            std::thread::sleep(TICK);
        }
    }
    drop(tree);
    check()?;
    let rows: Value = serde_json::from_slice(&bytes).map_err(|_| UNAVAILABLE)?;
    if !rows.is_array() {
        return Err(UNAVAILABLE.into());
    }
    Ok(rows)
}

#[cfg(test)]
mod tests;
