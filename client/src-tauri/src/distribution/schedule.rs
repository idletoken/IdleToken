//! Anonymous metadata checks. The webview supplies only connectivity and
//! lifecycle hints. It never owns a long-lived timer or supplies an origin.
use super::{now, refresh, AppHandle, Result, Trust, BAD};
use std::sync::{Mutex, MutexGuard, OnceLock};
use tauri::Emitter;

const NORMAL: u64 = 6 * 60 * 60 * 1000;
const FIRST_RETRY: u64 = 60_000;

#[derive(Default)]
struct Checks {
    // Until the host sees a connectivity hint, even a configured channel
    // only observes signed changes already present on the local filesystem.
    online: bool,
    checking: bool,
    due: u64,
    failures: u8,
}
impl Checks {
    fn hint(&mut self, reason: &str, online: bool, at: u64) -> Result<bool> {
        if !matches!(reason, "startup" | "identity" | "connectivity" | "resume") {
            return Err(BAD.into());
        }
        let restored = !self.online && online;
        self.online = online;
        if restored || reason == "identity" {
            self.due = 0;
        }
        Ok(self.claim(at))
    }

    fn claim(&mut self, at: u64) -> bool {
        // A wall-clock deadline survives machine sleep. Recheck on a large
        // backwards clock change without weakening the signed validity dates.
        if !self.online || self.checking || (at < self.due && self.due - at <= NORMAL * 11 / 10) {
            return false;
        }
        self.checking = true;
        true
    }

    fn finish(&mut self, success: bool, at: u64, jitter: u8) {
        self.checking = false;
        let interval = if success {
            self.failures = 0;
            NORMAL
        } else {
            self.failures = self.failures.saturating_add(1).min(10);
            (FIRST_RETRY << (self.failures - 1)).min(NORMAL)
        };
        // Uniformly vary the interval by up to ten percent.
        let scale = 900 + u64::from(jitter) * 200 / 255;
        self.due = at.saturating_add(interval * scale / 1000);
    }
}

fn checks() -> MutexGuard<'static, Checks> {
    static STATE: OnceLock<Mutex<Checks>> = OnceLock::new();
    STATE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

pub(super) fn online() -> bool {
    checks().online
}

pub(super) fn changed(app: &AppHandle) {
    // Never send a possibly pending view to the webview. Its read command
    // checks the pinned service and job before publishing the new generation.
    let _ = app.emit("inference-catalog-changed", ());
}

async fn run(app: AppHandle, trust: Trust) -> Result<bool> {
    let host = app.clone();
    let result = tauri::async_runtime::spawn_blocking(move || refresh(&host, &trust))
        .await
        .unwrap_or_else(|_| Err(super::NETWORK.into()));
    let mut jitter = [128_u8];
    let _ = getrandom::getrandom(&mut jitter);
    checks().finish(result.is_ok(), now(), jitter[0]);
    if matches!(result, Ok(true)) {
        changed(&app);
    }
    result
}

pub(super) async fn signal(
    app: AppHandle,
    trust: Trust,
    reason: &str,
    online: bool,
) -> Result<bool> {
    let claimed = checks().hint(reason, online, now())?;
    if claimed {
        run(app, trust).await
    } else {
        Ok(false)
    }
}

// Driven by the existing host watcher. Never await network I/O in the local
// withdrawal observer, even if an object endpoint does not respond.
pub(super) fn tick(app: &AppHandle, trust: &Trust) {
    if checks().claim(now()) {
        let (app, trust) = (app.clone(), trust.clone());
        tauri::async_runtime::spawn(async move {
            let _ = run(app, trust).await;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_startup_and_repeated_hints_do_not_grant_periodic_network_access() {
        let mut s = Checks::default();
        assert!(!s.claim(700));
        assert!(!s.hint("startup", false, 701).unwrap());
        assert!(!s.hint("identity", false, 702).unwrap());
        assert!(!s.claim(NORMAL));
        assert!(s.hint("https://unconfigured.invalid", true, 703).is_err());
        assert!(!s.online);
        assert!(s.hint("connectivity", true, 704).unwrap());
        assert!(!s.hint("identity", true, 705).unwrap());
        assert!(!s.claim(NORMAL + 706));
        s.finish(true, 710, 128);
        assert!(!s.hint("startup", true, 711).unwrap());
        assert!(!s.hint("resume", true, 712).unwrap());
        assert!(s.hint("identity", true, 713).unwrap());
        assert!(!s.hint("connectivity", false, 714).unwrap());
        s.finish(false, 715, 128);
        assert!(!s.claim(NORMAL + 716));
        assert!(s.hint("connectivity", true, NORMAL + 717).unwrap());
    }

    #[test]
    fn native_checks_run_without_renderer_timers_and_back_off_independently_of_runtime() {
        let mut s = Checks::default();
        assert!(s.hint("startup", true, 100).unwrap());
        s.finish(true, 100, 0);
        assert_eq!(s.due, 100 + NORMAL * 9 / 10);
        assert!(!s.claim(s.due - 1));
        assert!(s.claim(s.due));
        let mut at = s.due;
        for retry in 0..13 {
            s.finish(false, at, 128);
            assert_eq!(s.due - at, (FIRST_RETRY << retry).min(NORMAL));
            assert!(!s.claim(s.due - 1));
            assert!(s.claim(s.due));
            at = s.due;
        }
        s.finish(true, at, 255);
        assert_eq!(s.failures, 0);
        assert_eq!(s.due, at + NORMAL * 11 / 10);
        assert!(!s.claim(at));
        assert!(s.hint("resume", true, s.due + 1).unwrap());
        s.finish(true, s.due, 128);
        assert!(s.claim(1), "a clock rollback cannot stall checks forever");
    }
}
