// Shared desktop hardware probe and authenticated loopback IPC.
/// The CPU's marketing name, for the dashboard's CPU tile (the engine probe
/// reports only the thread count). Client-side on purpose: reading a brand
/// string needs no engine change, and each platform has a one-step way to it.
/// Empty string = unknown; the UI shows a dash.
#[tauri::command]
fn cpu_name() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        // CPUID brand string, leaves 0x80000002..=0x80000004 (supported by
        // every x86_64 CPU new enough to run this app).
        let mut bytes = Vec::with_capacity(48);
        unsafe {
            for leaf in 0x8000_0002u32..=0x8000_0004 {
                let r = std::arch::x86_64::__cpuid(leaf);
                for v in [r.eax, r.ebx, r.ecx, r.edx] {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let s = String::from_utf8_lossy(&bytes).to_string();
        // Trademark suffixes and padded spacing are noise on a dashboard tile.
        let s = s
            .trim_matches(char::from(0))
            .replace("(R)", "")
            .replace("(TM)", "")
            .replace("(tm)", "");
        let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
        if !s.is_empty() {
            return s;
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        if let Ok(o) = std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
        {
            let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if !s.is_empty() {
                return s;
            }
        }
    }
    String::new()
}

/// The one JSON object the worker prints on stdout, or an error carrying the
/// reason it printed none.
///
/// Exit code 2 is overloaded in the worker: it means both "the probe ran and
/// this machine is below the hardware floor" (the JSON is still on stdout and
/// the caller must render it) and "refused before doing any work" (an unknown
/// argument, or on Windows the UTF-8 manifest check). Only the first is a
/// usable answer. Treating every 2 as success and then searching stdout turned
/// the second into an empty `no JSON in probe output:` — the worker's own
/// sentence is on stderr, and it was the only thing that said what to fix.
fn sidecar_json_line<'a>(
    what: &str,
    code: i32,
    stdout: &'a str,
    stderr: &str,
) -> Result<&'a str, String> {
    if let Some(line) = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
    {
        return Ok(line);
    }
    // First non-empty stderr line: for a rejected argument that is the
    // `unknown argument: ...` sentence, and the usage text after it would only
    // bury the reason in a dashboard banner.
    let reason = stderr
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    if reason.is_empty() {
        Err(format!(
            "probe exited with {code} without printing {what} JSON (empty stdout and \
             stderr; the sidecar may be a stale or wrong build)"
        ))
    } else {
        Err(format!(
            "probe exited with {code} without printing {what} JSON: {reason}"
        ))
    }
}

#[cfg(test)]
mod sidecar_json_line_tests {
    use super::sidecar_json_line;

    #[test]
    fn uses_the_last_json_object_when_the_worker_printed_leading_noise() {
        let out = "warning: something\n{\"hw_status\":0}\n{\"hw_status\":1,\"why\":\"x\"}\n";
        assert_eq!(
            sidecar_json_line("probe", 2, out, "").unwrap(),
            "{\"hw_status\":1,\"why\":\"x\"}"
        );
    }

    #[test]
    fn a_hardware_floor_verdict_is_a_real_answer() {
        // Exit 2 with JSON: the machine cannot join, but the probe succeeded.
        assert!(sidecar_json_line("probe", 2, "{\"hw_status\":1}\n", "").is_ok());
    }

    #[test]
    fn refusal_reports_the_stderr_line_instead_of_empty_stdout() {
        let stderr = "idletoken-coord: unknown argument: --probe-json\n\nUsage: ...";
        let err = sidecar_json_line("probe", 2, "", stderr).unwrap_err();
        assert!(err.contains("unknown argument: --probe-json"), "{err}");
        assert!(!err.contains("Usage:"), "{err}");
        assert!(!err.contains("no JSON in"), "{err}");
    }

    #[test]
    fn a_silent_worker_says_so() {
        let err = sidecar_json_line("probe", 0, "", "").unwrap_err();
        assert!(err.contains("exited with 0"), "{err}");
        assert!(err.contains("empty stdout"), "{err}");
    }
}

// A probe may enter a driver call that never returns. Own a separate child,
// never a service slot, process group or PID looked up by name. A worker
// retains its permit until wait confirms exit, even after the caller leaves.
mod hardware_probe {
    use std::future::Future;
    use std::io::{ErrorKind, Read};
    #[cfg(unix)]
    use std::os::fd::AsRawFd as Handle;
    #[cfg(windows)]
    use std::os::windows::io::AsRawHandle as Handle;
    use std::process::{Child, Command, Output, Stdio};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use tokio::sync::{oneshot, Semaphore, SemaphorePermit};

    static SLOTS: Semaphore = Semaphore::const_new(2);
    const BUDGET: Duration = Duration::from_secs(10);
    const GRACE: Duration = Duration::from_secs(1);
    const TICK: Duration = Duration::from_millis(15);
    const LIMIT: usize = 1 << 20;
    const TIMEOUT: &str = "hardware probe timed out";
    const CANCELLED: &str = "SELECTION_CANCELLED";
    const FAILED: &str = "hardware probe supervision failed";
    const TOO_LARGE: &str = "hardware probe exceeded output limit";
    type Result<T> = std::result::Result<T, String>;

    struct Process {
        child: Child,
        slot: Option<SemaphorePermit<'static>>,
    }

    impl Drop for Process {
        fn drop(&mut self) {
            // Never signal after a wait error or a successful reap. In the
            // former case the OS may no longer recognize this child.
            if let Ok(None) = self.child.try_wait() {
                let _ = self.child.kill();
            }
            if self.child.wait().is_err() {
                // An unconfirmed exit must not authorize another launch.
                if let Some(slot) = self.slot.take() {
                    slot.forget();
                }
            }
        }
    }

    // As in the native planner, use a single nonblocking reader for both
    // pipes. Inherited writers must not leave a reader thread behind.
    fn prepare<P: Handle>(pipe: Option<P>) -> Result<P> {
        let pipe = pipe.ok_or(FAILED)?;
        #[cfg(unix)]
        {
            let fd = pipe.as_raw_fd();
            // SAFETY: this worker exclusively owns the live pipe.
            unsafe {
                let flags = libc::fcntl(fd, libc::F_GETFL);
                if flags < 0 || libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) < 0 {
                    return Err(FAILED.into());
                }
            }
        }
        Ok(pipe)
    }

    #[cfg(windows)]
    fn available(pipe: &impl Handle) -> Result<Option<usize>> {
        use std::ffi::c_void;
        use std::ptr::null_mut;
        #[link(name = "kernel32")]
        extern "system" {
            fn PeekNamedPipe(
                handle: *mut c_void, buffer: *mut c_void, size: u32, read: *mut u32,
                available: *mut u32, left: *mut u32,
            ) -> i32;
        }
        let mut bytes = 0;
        // SAFETY: only the byte count is requested. No other reader can
        // consume the reported bytes before read() below.
        let ok = unsafe {
            PeekNamedPipe(pipe.as_raw_handle(), null_mut(), 0, null_mut(), &mut bytes, null_mut())
        };
        if ok != 0 {
            Ok((bytes > 0).then_some(bytes as usize))
        } else if std::io::Error::last_os_error().kind() == ErrorKind::BrokenPipe {
            Ok(Some(0))
        } else {
            Err(FAILED.into())
        }
    }

    fn drain<P: Read + Handle>(pipe: &mut Option<P>, bytes: &mut Vec<u8>) -> Result<bool> {
        let Some(reader) = pipe.as_mut() else { return Ok(false) };
        let mut buf = [0u8; 16384];
        #[cfg(windows)]
        let size = match available(reader)? {
            Some(n) => n.min(buf.len()),
            None => return Ok(false),
        };
        #[cfg(unix)]
        let size = buf.len();
        match if size == 0 { Ok(0) } else { reader.read(&mut buf[..size]) } {
            Ok(0) => *pipe = None,
            Ok(n) if bytes.len() + n > LIMIT => return Err(TOO_LARGE.into()),
            Ok(n) => bytes.extend_from_slice(&buf[..n]),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {
                return Ok(false);
            }
            Err(_) => return Err(FAILED.into()),
        }
        Ok(true)
    }

    fn collect(mut process: Process, check: impl Fn() -> Result<()>) -> Result<Output> {
        let mut out = Some(prepare(process.child.stdout.take())?);
        let mut err = Some(prepare(process.child.stderr.take())?);
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        loop {
            check()?;
            let progress = drain(&mut out, &mut stdout)? | drain(&mut err, &mut stderr)?;
            if out.is_none() && err.is_none() {
                if let Some(status) = process.child.try_wait().map_err(|_| FAILED)? {
                    return Ok(Output { status, stdout, stderr });
                }
            }
            if !progress {
                std::thread::sleep(TICK);
            }
        }
    }

    fn check(deadline: Instant, cancel: Option<&AtomicBool>) -> Result<()> {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            Err(CANCELLED.into())
        } else if Instant::now() >= deadline {
            Err(TIMEOUT.into())
        } else {
            Ok(())
        }
    }

    // Keep the same queued semaphore future across cancellation checks so
    // frequent dashboard refreshes cannot jump ahead of a deployment.
    async fn until<F: Future>(
        future: F,
        deadline: Instant,
        cancel: Option<&AtomicBool>,
    ) -> Result<F::Output> {
        let mut pending = std::pin::pin!(future);
        loop {
            check(deadline, cancel)?;
            let left = deadline.saturating_duration_since(Instant::now());
            let step = if cancel.is_some() { left.min(TICK) } else { left };
            if let Ok(value) = tokio::time::timeout(step, &mut pending).await {
                return Ok(value);
            }
        }
    }

    async fn supervise(
        mut command: Command,
        cancel: Option<Arc<AtomicBool>>,
        slots: &'static Semaphore,
        budget: Duration,
    ) -> Result<Output> {
        let deadline = Instant::now() + budget;
        let slot = until(slots.acquire(), deadline, cancel.as_deref()).await?
            .map_err(|_| FAILED)?;
        let (tx, mut rx) = oneshot::channel();
        let stop = cancel.clone();
        // A wedged driver can even delay SIGKILL. Keep OS spawn/wait off
        // Tauri's executor and its blocking pool (including runtime shutdown).
        std::thread::Builder::new().name("hardware-probe".into()).spawn(move || {
            let check = || {
                if tx.is_closed() {
                    return Err(CANCELLED.into());
                }
                check(deadline, stop.as_deref())
            };
            let result = (|| {
                check()?;
                let child = command.stdin(Stdio::null()).stdout(Stdio::piped())
                    .stderr(Stdio::piped()).spawn()
                    .map_err(|e| format!("failed to run probe: {e}"))?;
                collect(Process { child, slot: Some(slot) }, check)
            })();
            let _ = tx.send(result);
        }).map_err(|_| FAILED)?;
        match until(&mut rx, deadline, cancel.as_deref()).await {
            Ok(reply) => {
                check(deadline, cancel.as_deref())?;
                reply.map_err(|_| FAILED)?
            }
            Err(reason) => {
                // The worker independently observes the same deadline or
                // cancellation. A late result can never become a snapshot.
                let _ = tokio::time::timeout(GRACE, rx).await;
                Err(reason)
            }
        }
    }

    pub(super) async fn run(command: Command, cancel: Option<Arc<AtomicBool>>) -> Result<Output> {
        supervise(command, cancel, &SLOTS, BUDGET).await
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::io::Write;
        use tauri::async_runtime::block_on;
        use tokio::time::timeout;

        // Only re-exec this test binary in fixtures. No GPU, shell, actual
        // coordinator, network, or user's service is involved.
        fn fixture(mode: &str) -> Command {
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", "hardware_probe::tests::fixture_child", "--nocapture"])
                .env("IDLETOKEN_PROBE_UNIT_CHILD", mode);
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x08000000);
            }
            cmd
        }

        #[test]
        fn fixture_child() {
            let Ok(mode) = std::env::var("IDLETOKEN_PROBE_UNIT_CHILD") else { return };
            match mode.as_str() {
                "park" => {
                    std::fs::File::create_new("started").unwrap();
                    std::thread::sleep(Duration::from_secs(15));
                }
                "floor" => println!("\n{{\"hw_status\":1}}"),
                "refused" => eprintln!("refused before probing"),
                "noise" => std::io::stderr().write_all(&vec![b'x'; LIMIT + 1]).unwrap(),
                "huge" => std::io::stdout().write_all(&vec![b'x'; LIMIT + 1]).unwrap(),
                "bad" => println!("\n{{bad"),
                "failed" => {
                    println!("\n{{\"hw_status\":0}}");
                    std::process::exit(1);
                }
                "ok" => {
                    println!("\n{{\"hw_status\":0}}");
                    return;
                }
                _ => panic!("unknown fixture"),
            }
            std::process::exit(2);
        }

        #[test]
        fn real_exit_two_needs_json_and_neither_stream_can_grow_without_bound() {
            static PAIR: Semaphore = Semaphore::const_new(2);
            block_on(async {
                for (mode, reason) in [
                    ("floor", ""),
                    ("refused", "refused before probing"),
                    ("bad", "bad probe JSON"),
                    ("failed", "probe exited with 1"),
                    ("noise", TOO_LARGE),
                    ("huge", TOO_LARGE),
                ] {
                    let reply = supervise(fixture(mode), None, &PAIR, BUDGET)
                        .await
                        .and_then(crate::parse_probe_output);
                    if reason.is_empty() {
                        assert_eq!(reply.unwrap()["hw_status"], 1);
                    } else {
                        let error = reply.unwrap_err();
                        assert!(error.contains(reason), "{mode}: {error}");
                    }
                    assert_eq!(PAIR.available_permits(), 2);
                }
            });
        }

        #[test]
        fn soft_timeout_reaps_a_hung_probe_and_allows_a_new_sample() {
            static ONE: Semaphore = Semaphore::const_new(1);
            block_on(async {
                let dir = tempfile::tempdir().unwrap();
                let mut child = fixture("park");
                child.current_dir(dir.path());
                let started = Instant::now();
                let result = supervise(child, None, &ONE, Duration::from_secs(1)).await;
                assert_eq!(result.unwrap_err(), TIMEOUT);
                assert!(started.elapsed() < Duration::from_secs(3));
                assert!(dir.path().join("started").is_file());
                assert_eq!(ONE.available_permits(), 1);
                let next = supervise(fixture("ok"), None, &ONE, BUDGET).await.unwrap();
                assert_eq!(crate::parse_probe_output(next).unwrap()["hw_status"], 0);
            });
        }

        #[test]
        fn dropping_the_future_or_cancelling_its_job_reaps_only_that_probe() {
            static ONE: Semaphore = Semaphore::const_new(1);
            block_on(async {
                for explicit in [true, false] {
                    let dir = tempfile::tempdir().unwrap();
                    let mut child = fixture("park");
                    child.current_dir(dir.path());
                    let flag = Arc::new(AtomicBool::new(false));
                    let mut running = Box::pin(supervise(child, Some(flag.clone()), &ONE, BUDGET));
                    while !dir.path().join("started").is_file() {
                        assert!(timeout(TICK, &mut running).await.is_err());
                    }
                    assert_eq!(ONE.available_permits(), 0);
                    if explicit {
                        flag.store(true, Ordering::Release);
                        let answer = timeout(GRACE, running).await.unwrap();
                        assert_eq!(answer.unwrap_err(), CANCELLED);
                    } else {
                        drop(running);
                    }
                    let _slot = timeout(GRACE, ONE.acquire()).await.unwrap().unwrap();
                }
            });
        }

        #[test]
        fn bursts_queue_fairly_and_cancelled_waiters_never_spawn() {
            static PAIR: Semaphore = Semaphore::const_new(2);
            block_on(async {
                let held = PAIR.acquire_many(2).await.unwrap();
                let dir = tempfile::tempdir().unwrap();
                let mut stale = fixture("park");
                stale.current_dir(dir.path());
                let flag = Arc::new(AtomicBool::new(false));
                let mut waiting = Box::pin(supervise(stale, Some(flag.clone()), &PAIR, BUDGET));
                assert!(timeout(TICK, &mut waiting).await.is_err());
                flag.store(true, Ordering::Release);
                assert_eq!(waiting.await.unwrap_err(), CANCELLED);
                let requests: Vec<_> = (0..8)
                    .map(|_| tauri::async_runtime::spawn(supervise(fixture("ok"), None, &PAIR, BUDGET)))
                    .collect();
                drop(held);
                for request in requests {
                    assert!(request.await.unwrap().unwrap().status.success());
                }
                assert_eq!(PAIR.available_permits(), 2);
                assert!(!dir.path().join("started").exists());
            });
        }

        #[test]
        fn inherited_open_writer_cannot_block_or_get_killed() {
            static PAIR: Semaphore = Semaphore::const_new(2);
            let dir = tempfile::tempdir().unwrap();
            let mut holder = Process {
                child: fixture("park").current_dir(dir.path()).stdout(Stdio::piped()).spawn().unwrap(),
                slot: Some(PAIR.try_acquire().unwrap()),
            };
            let mut child = fixture("ok").stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
            assert!(child.wait().unwrap().success());
            // Simulate an unrelated writer that retained stdout after exit.
            child.stdout = holder.child.stdout.take();
            let deadline = Instant::now() + Duration::from_millis(120);
            let dead = Process { child, slot: Some(PAIR.try_acquire().unwrap()) };
            assert_eq!(collect(dead, || check(deadline, None)).unwrap_err(), TIMEOUT);
            assert!(holder.child.try_wait().unwrap().is_none());
            assert_eq!(PAIR.available_permits(), 1);
            drop(holder);
            assert_eq!(PAIR.available_permits(), 2);
        }

        #[cfg(unix)]
        #[test]
        fn hard_timeout_cannot_release_a_stalled_os_operation() {
            use std::os::unix::{net::UnixStream, process::CommandExt};
            static ONE: Semaphore = Semaphore::const_new(1);
            block_on(async {
                let (mut release, gate) = UnixStream::pair().unwrap();
                let mut child = fixture("ok");
                // A bounded pre-exec stall simulates the OS not returning
                // from spawn. Only async-signal-safe poll runs after fork.
                unsafe {
                    child.pre_exec(move || {
                        let mut fd = libc::pollfd {
                            fd: gate.as_raw_fd(), events: libc::POLLIN, revents: 0,
                        };
                        libc::poll(&mut fd, 1, 5000);
                        Ok(())
                    });
                }
                let started = Instant::now();
                let answer = supervise(child, None, &ONE, Duration::from_millis(250)).await;
                assert_eq!(answer.unwrap_err(), TIMEOUT);
                assert!(started.elapsed() >= GRACE && started.elapsed() < Duration::from_secs(3));
                assert_eq!(ONE.available_permits(), 0);
                let blocked = supervise(fixture("ok"), None, &ONE, TICK).await;
                assert_eq!(blocked.unwrap_err(), TIMEOUT);
                release.write_all(b"go").unwrap();
                let _slot = timeout(GRACE, ONE.acquire()).await.unwrap().unwrap();
            });
        }
    }
}

/// Run the native engine's hardware probe as a sidecar and return the parsed
/// JSON report. This is the local RPC boundary between the GUI (web frontend)
/// and the decoupled inference engine (design philosophy 17): the client never
/// links the engine, it launches `idletoken-coord --probe-json` as a separate
/// process and reads one line of JSON back.
///
/// `max_vram_mb` / `max_ram_mb` are the client's usage caps (0 = no cap); they
/// are forwarded so the engine clamps its reported usable values.
#[tauri::command]
async fn probe_resources(
    app: tauri::AppHandle,
    max_vram_mb: u64,
    max_ram_mb: u64,
) -> Result<Value, String> {
    probe_resources_with_cancel(app, max_vram_mb, max_ram_mb, None).await
}

async fn probe_resources_with_cancel(
    app: tauri::AppHandle,
    max_vram_mb: u64,
    max_ram_mb: u64,
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> Result<Value, String> {
    let sidecar = app
        .shell()
        .sidecar("idletoken-coord")
        .map_err(|e| format!("sidecar not found (bundle binaries/idletoken-coord): {e}"))?;

    let mut args: Vec<String> = vec!["--probe-json".into()];
    if max_vram_mb > 0 {
        args.push("--max-vram-mb".into());
        args.push(max_vram_mb.to_string());
    }
    if max_ram_mb > 0 {
        args.push("--max-ram-mb".into());
        args.push(max_ram_mb.to_string());
    }

    // Conversion retains Tauri's resolved sidecar and Windows CREATE_NO_WINDOW.
    let command = engine::local_environment(sidecar).args(args).into();
    let output = hardware_probe::run(command, cancel).await?;
    let mut snapshot = parse_probe_output(output)?;
    snapshot.as_object_mut().ok_or("bad probe JSON")?.insert(
        "runtime_target".into(),
        Value::String(local_package::runtime_target()),
    );
    Ok(snapshot)
}

fn parse_probe_output(output: std::process::Output) -> Result<Value, String> {
    // Exit code 2 is not a failure to probe — it is a successful probe whose
    // verdict is "this machine cannot serve layers" (hardware floor, G-HW).
    // The JSON is still on stdout and carries hw_status/hw_reason, and the
    // dashboard renders that as a readable notice. Turning it into a generic
    // Err here would replace the one message the user needs with "worker
    // exited with 2". But 2 is also what a worker returns when it refuses
    // before probing at all, so the verdict still has to be backed by JSON —
    // `sidecar_json_line` enforces that and reports stderr otherwise.
    let code = output.status.code().unwrap_or(-1);
    if !output.status.success() && code != 2 {
        return Err(format!(
            "probe exited with {}: {}",
            code,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }

    // The probe prints diagnostics to stderr and exactly one JSON object on
    // stdout. Take the last line that looks like a JSON object to be robust
    // against any leading warnings.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let line = sidecar_json_line("probe", code, &stdout, &stderr)?;

    serde_json::from_str::<Value>(line).map_err(|e| format!("bad probe JSON: {e}"))
}

// Only the supervised loopback API accepts local inference requests.
// No DNS lookups, LAN addresses, redirects, paths or userinfo.
fn local_authority(base: &str, token: &str) -> Result<String, String> {
    if token.bytes().any(|b| b.is_ascii_control()) {
        return Err("invalid local API credential".into());
    }
    let port = base.trim_end_matches('/')
        .strip_prefix("http://127.0.0.1:")
        .filter(|raw| !raw.is_empty() && raw.bytes().all(|v| v.is_ascii_digit()))
        .and_then(|raw| raw.parse::<u16>().ok())
        .filter(|p| *p != 0)
        .ok_or("invalid local API address")?;
    Ok(format!("127.0.0.1:{port}"))
}

#[cfg(test)]
#[test]
fn local_api_boundary() {
    assert_eq!(local_authority("http://127.0.0.1:8000/", "").unwrap(), "127.0.0.1:8000");
    for base in ["http://192.0.2.1:8000", "http://127.0.0.1:0", "http://localhost:8000",
                 "http://127.0.0.1:8000/path", "http://127.0.0.1:8000@elsewhere"] {
        assert!(local_authority(base, "").is_err());
    }
    assert!(local_authority("http://127.0.0.1:8000", "secret\r\n").is_err());
}

// Keep the local credential in the supervisor. A settings reset, a new
// webview, or a stale UI value must not switch a live service's API key.
fn chat_target(
    app: &tauri::AppHandle,
    service: &crate::local_package::deployment::ServiceInstance,
    base: &str,
    fallback: String,
) -> Result<engine::ManagedCoord, String> {
    let mut target = engine::ready_coord(app).ok_or("coordinator_unavailable")?;
    if target.pid != service.pid || !service.current()
        || local_authority(base, "")? != format!("127.0.0.1:{}", target.port)
    {
        return Err("coordinator_unavailable".into());
    }
    if !target.local_package {
        target.token = fallback;
    }
    Ok(target)
}

fn active_chat(
    app: &tauri::AppHandle,
    service: &crate::local_package::deployment::ServiceInstance,
    run: &engine::ManagedCoord,
) -> bool {
    service.current() && engine::ready_coord(app).is_some_and(|current| run.same_run(&current))
}

/// No other port or process may supply the desktop's serving counters.
#[tauri::command]
async fn api_stats(app: tauri::AppHandle, base_url: String) -> Result<Value, String> {
    local_package::deployment::renderer_stats(&app, &base_url).await
}

/// In-flight chat streams: id -> cancel flag. A generation can run for minutes;
/// "stop" is not a nicety, it is the only way out short of quitting the app.
///
/// Dropping the socket is what stops the ENGINE: the coordinator's next SSE
/// write hits a broken pipe and it abandons the request, so a cancelled reply
/// stops costing GPU almost immediately rather than generating into the void.
static CHAT_CANCEL: std::sync::Mutex<Vec<(String, std::sync::Arc<std::sync::atomic::AtomicBool>)>> =
    std::sync::Mutex::new(Vec::new());

fn chat_register(id: &str) -> Result<std::sync::Arc<std::sync::atomic::AtomicBool>, String> {
    let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut a = CHAT_CANCEL.lock().unwrap();
    if id.is_empty() || a.iter().any(|(k, _)| k == id) {
        return Err("invalid or duplicate request id".into());
    }
    a.push((id.to_string(), flag.clone()));
    Ok(flag)
}

fn chat_unregister(id: &str) {
    CHAT_CANCEL.lock().unwrap().retain(|(k, _)| k != id);
}

/// Stop a running generation. Returns false if it had already finished.
#[tauri::command]
fn api_chat_cancel(id: String) -> bool {
    let a = CHAT_CANCEL.lock().unwrap();
    match a.iter().find(|(k, _)| *k == id) {
        Some((_, flag)) => {
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
            true
        }
        None => false,
    }
}

/// Streaming chat sets
/// `"stream": true` and relays the engine's SSE frames (Anthropic event
/// sequence, close-delimited plain HTTP — see engine sse_begin/sse_delta) to
/// the webview as `api-chat` events tagged with the caller's `id`:
///   { id, kind: "delta" | "reasoning", text, fragments }  one channel per batch
///   { id, kind: "progress", done, total, reused }  per prefill tick
///   { id, kind: "usage", promptTokens, cachedTokens, cacheHit, prefillTps, decodeTps, outputTokens }
///                                    Each rate is null without its engine timing
///   { id, kind: "done" }         on message_stop / socket close
///   { id, kind: "error", message } on any failure
/// Rust validates the service instance before sending any bytes.
///
/// **Every event carries `id`, and that is load-bearing** (2026-08-17): the chat
/// UI runs several conversations at once, `app.emit` broadcasts to the whole
/// webview, and the only thing keeping one conversation's deltas out of
/// another's bubble is the frontend filtering on this field. An event kind
/// added here without an `id` would not fail — it would silently interleave two
/// replies. Concurrency otherwise needs nothing from this function: each invoke
/// owns its own socket, its own timeout accounting and its own cancel flag, and
/// Tauri runs each on its own blocking task.
#[tauri::command]
async fn api_chat_stream(
    app: tauri::AppHandle,
    service: crate::local_package::deployment::ServiceInstance,
    id: String,
    base_url: String,
    messages: Value,
    token: String,
    model: Option<String>,
    // 0 / absent = do not send the field, i.e. let the engine generate until
    // EOS or the context runs out. The 512 that used to be hardcoded here made
    // the "Max tokens per reply" setting a decoration: the user changed it and
    // nothing happened.
    max_tokens: Option<u32>,
    local_only: Option<bool>,
    force_local_only: Option<bool>,
    reasoning_effort: Option<ChatEffort>,
) -> Result<(), String> {
    use tauri::Emitter;
    // Registered HERE, before the blocking task is spawned. It used to be the
    // first line inside the closure, which leaves a window between the frontend
    // learning the id (it generates the id itself, then invokes) and the flag
    // existing. A stop pressed in that window found no entry, api_chat_cancel
    // returned false — and the caller discards the return value, so the press
    // was silently lost and the generation ran to completion.
    // Checked before anything is registered or spawned (A-P2-5): this used to
    // fall back to a hardcoded "deepseek-v4-flash", which turned "the caller
    // forgot the model id" into "the cluster answered about a model the user
    // never picked".
    let model = model
        .filter(|m| !m.is_empty())
        .ok_or("no model id given — the caller must pass the model its cluster serves")?;
    let run = chat_target(&app, &service, &base_url, token)?;
    let cancel = chat_register(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        let out = stream_chat_inner(
            &base_url,
            &messages,
            &run.token,
            &model,
            max_tokens,
            local_only.unwrap_or(false),
            force_local_only,
            reasoning_effort,
            &cancel,
            || active_chat(&app, &service, &run),
            &mut |kind, text, fragments| {
                let _ = app.emit(
                    "api-chat",
                    serde_json::json!({ "id": id, "kind": kind, "text": text, "fragments": fragments }),
                );
            },
            // Prefill progress: "128/512" tokens of the prompt processed. On a
            // LAN cluster this phase is minutes, so it is the difference
            // between a live UI and one that looks hung.
            &mut |done, total, reused| {
                let _ = app.emit(
                    "api-chat",
                    serde_json::json!({ "id": id, "kind": "progress", "done": done,
                                        "total": total, "reused": reused }),
                );
            },
            &mut |prompt_tokens, cached_tokens, cache_hit, prefill_tps, decode_tps, output_tokens| {
                let _ = app.emit(
                    "api-chat",
                    serde_json::json!({ "id": id, "kind": "usage",
                                        "promptTokens": prompt_tokens,
                                        "cachedTokens": cached_tokens,
                                        "cacheHit": cache_hit,
                                        "outputTokens": output_tokens,
                                        "prefillTps": prefill_tps,
                                        "decodeTps": decode_tps }),
                );
            },
        );
        // Every id is fresh, so without this the registry grows for the life of
        // the process and holds a flag nobody can ever reach again.
        chat_unregister(&id);
        let kind = if out.is_ok() { "done" } else { "error" };
        let _ = app.emit(
            "api-chat",
            serde_json::json!({ "id": id, "kind": kind, "message": out.err(),
                "cancelled": cancel.load(std::sync::atomic::Ordering::SeqCst) }),
        );
    })
    .await
    .map_err(|e| e.to_string())
}

/// How long a streaming socket may stay completely silent AFTER the response
/// has started before we call it dead. Before the first byte there is no time
/// limit: the coordinator may be holding this request in its local queue, and
/// only the user's Stop action is allowed to remove it.
/// ⚠ Also quoted by `chat.err.timeoutMid` in client/src/i18n.ts.
const READ_TIMEOUT_S: u64 = 300;

/// How long a single `read` may block. The cancel flag is only observable
/// BETWEEN reads, so this — not READ_TIMEOUT_S — is what bounds how long a
/// "stop" press goes unheard. It used to be the same 300 s: while a turn waits
/// its place in the coordinator's queue the socket is completely silent, so the
/// reader sat parked in one blocking read and the stop button did nothing for
/// up to five minutes. Silence is accumulated across slices instead, so the
/// liveness ceiling above is unchanged.
const READ_SLICE_S: u64 = 1;

// The native reader still consumes every SSE frame. Limit WebView work to one
// update per interval, except for the first text in each channel and the tail.
// Keep this buffer local to the request, including when multiple chats overlap.
const CHAT_UPDATE: Duration = Duration::from_millis(50);
const CHAT_BURST_UPDATE: Duration = Duration::from_millis(100);
const CHAT_BATCH_BYTES: usize = 16 * 1024;

struct ChatBatch<'a> {
    send: &'a mut dyn FnMut(&str, &str, u32),
    kind: &'static str,
    last: Instant,
    interval: Duration,
    text: String,
    fragments: u32,
}

impl<'a> ChatBatch<'a> {
    fn new(send: &'a mut dyn FnMut(&str, &str, u32)) -> Self {
        Self {
            send, kind: "", last: Instant::now(), interval: CHAT_UPDATE,
            text: String::new(), fragments: 0,
        }
    }

    fn push(&mut self, kind: &'static str, text: &str, now: Instant) {
        if text.is_empty() { return; }
        let first = self.kind != kind;
        if first || self.text.len() + text.len() > CHAT_BATCH_BYTES {
            self.flush(now);
        }
        self.kind = kind;
        if first || text.len() >= CHAT_BATCH_BYTES {
            (self.send)(kind, text, 1);
            self.last = now;
            self.interval = CHAT_UPDATE;
            return;
        }
        self.text.push_str(text);
        self.fragments += 1;
        if now.duration_since(self.last) >= self.interval {
            self.flush(now);
        }
    }

    fn flush(&mut self, now: Instant) {
        if self.fragments == 0 { return; }
        (self.send)(self.kind, &self.text, self.fragments);
        // At several hundred fragments per second, painting each speculative
        // burst competes with the decoder. Re-evaluate on every delivery so
        // slower streams keep their original cadence without a device list.
        self.interval = if self.fragments >= 12 { CHAT_BURST_UPDATE } else { CHAT_UPDATE };
        self.text.clear();
        self.fragments = 0;
        self.last = now;
    }
}

// A disconnect, an error frame or cancellation can return from any read.
// Deliver the last partial text before the caller emits its terminal event.
impl Drop for ChatBatch<'_> {
    fn drop(&mut self) {
        self.flush(Instant::now());
    }
}

#[derive(Clone, Copy, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum ChatEffort {
    Off,
    Low,
    Medium,
    High,
    Max,
}

/// Blocking SSE consumer: connect → POST with stream:true → parse
/// `event:/data:` frames until the engine closes the connection.
/// Always send full history. A prefix hit is optional and never required for correctness.
fn stream_chat_inner(
    base_url: &str,
    messages: &Value,
    token: &str,
    model: &str,
    max_tokens: Option<u32>,
    local_only: bool,
    force_local_only: Option<bool>,
    reasoning_effort: Option<ChatEffort>,
    cancel: &std::sync::atomic::AtomicBool,
    current: impl FnOnce() -> bool,
    on_content: &mut dyn FnMut(&str, &str, u32),
    on_progress: &mut dyn FnMut(u32, u32, u32),
    on_usage: &mut dyn FnMut(u32, u32, bool, Option<f64>, Option<f64>, Option<u32>),
) -> Result<(), String> {
    use std::io::{Read, Write};
    let host_port = local_authority(base_url, token)?;
    let mut body_obj = serde_json::json!({
        "model": model,
        "stream": true,
        "messages": messages,
    });
    if let Some(n) = max_tokens.filter(|n| *n > 0) {
        body_obj["max_tokens"] = serde_json::json!(n);
    }
    if let Some(level) = reasoning_effort {
        // Keep the engine's default untouched when the user hasn't chosen a
        // level. The coordinator translates these fields for both adapters.
        if matches!(level, ChatEffort::Off) {
            body_obj["thinking"] = serde_json::json!({"type": "disabled"});
        } else {
            body_obj["thinking"] = serde_json::json!({"type": "adaptive"});
            body_obj["output_config"] = serde_json::json!({"effort": level});
        }
    }
    let body = body_obj.to_string();
    let auth = if token.is_empty() {
        String::new()
    } else {
        format!("Authorization: Bearer {token}\r\n")
    };
    // A caller may narrow routing for just this request. The existing
    // strict completion checks still apply to local-only conversations.
    let routing = if local_only || force_local_only.unwrap_or(true) {
        "X-IdleToken-Local-Only: 1\r\n"
    } else {
        ""
    };
    let req = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nX-IdleToken-App: idletoken\r\n{routing}{auth}Content-Length: {len}\r\nConnection: close\r\n\r\n{body}",
        host = host_port.split(':').next().unwrap_or(&host_port),
        len = body.len(),
    );
    if cancel.load(std::sync::atomic::Ordering::SeqCst) {
        return Ok(());
    }
    let mut stream = std::net::TcpStream::connect(&host_port)
        .map_err(|e| format!("connect {host_port}: {e}"))?;
    // Per-read ceiling: a dead cluster must error out rather than hang the box
    // forever. This is now a genuine liveness check rather than a race against
    // prefill — the engine ticks the stream once per prefill chunk, so the
    // socket only goes quiet this long if something is actually wrong. (Before
    // that tick existed, a prompt whose prefill ran past the ceiling died here
    // with a bare "os error 10060".)
    let read_slice = Duration::from_secs(READ_SLICE_S);
    stream.set_read_timeout(Some(read_slice)).map_err(|e| e.to_string())?;
    // Recovery can reuse the exact port. Revalidate after connect so a
    // replacement process never receives the old request or its credential.
    if !current() {
        return Err("coordinator_unavailable".into());
    }
    if cancel.load(std::sync::atomic::Ordering::SeqCst) {
        return Ok(());
    }
    stream
        .write_all(req.as_bytes())
        .map_err(|e| e.to_string())?;

    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let mut headers_done = false;
    let mut is_sse = false;
    let mut got_bytes = false;
    let mut status: u16 = 0;
    // Seconds the coordinator asked us to wait, from the 429 it sends when every
    // sequence slot is in flight. Kept so the refusal can say when to try again
    // instead of just "busy".
    let mut retry_after_s: u64 = 0;
    let mut chunk = [0u8; 4096];
    let mut last_byte = Instant::now();
    let mut batch = ChatBatch::new(on_content);
    let mut short_read = false;
    // The Anthropic stream puts prompt_tokens in message_start and the cache
    // verdict in message_delta; OpenAI-compatible streams carry all of them in
    // the final usage chunk. Keep the pieces until the protocol terminator so
    // the UI gets one coherent usage event instead of seeing a false miss
    // between the two frames.
    let mut usage_prompt_tokens: Option<u32> = None;
    let mut usage_output_tokens: Option<u32> = None;
    let mut usage_cached_tokens: Option<u32> = None;
    let mut usage_cache_hit = false;
    let mut prefill_tps = None;
    let mut decode_tps = None;
    loop {
        // Checked before every read AND after every frame below: deltas arrive
        // every few milliseconds while generating, so a stop lands almost at
        // once. Returning drops `stream`, which is what tells the engine.
        if cancel.load(std::sync::atomic::Ordering::SeqCst) {
            return Ok(());
        }
        // A burst followed by silence must still reach the screen. Use a
        // short timeout while streaming, then return to inexpensive idle reads.
        if !short_read && batch.fragments > 0 {
            stream.set_read_timeout(Some(CHAT_UPDATE)).map_err(|e| e.to_string())?;
            short_read = true;
        }
        let n = match stream.read(&mut chunk) {
            Ok(n) => n,
            // A read timeout is not the same failure as a broken socket, and
            // it must not be reported as one. The engine keeps the stream warm
            // with a tick per prefill chunk, so silence this long means the
            // cluster really did stall — say that, in words, instead of
            // surfacing "os error 10060", which is what the user actually saw.
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                // One quiet slice is normal (a queued turn is silent until the
                // coordinator reaches it). Only the ACCUMULATED silence counts
                // against the liveness ceiling; going back round the loop is
                // what gives the cancel check above its chance to run.
                if short_read {
                    batch.flush(Instant::now());
                    stream.set_read_timeout(Some(read_slice)).map_err(|e| e.to_string())?;
                    short_read = false;
                }
                // Silence before the response begins is an honest queue. It is
                // intentionally unbounded and remains cancelable because each
                // read lasts only READ_SLICE_S. Once bytes have arrived,
                // prolonged silence means a started stream stalled.
                if !got_bytes || last_byte.elapsed() < Duration::from_secs(READ_TIMEOUT_S) {
                    continue;
                }
                // "[CODE] detail" (client-error convention, ERROR_KEYS in
                // i18n.ts): the UI shows a localized sentence for the code;
                // the English detail survives in logs and the problem record.
                return Err(format!("[CHAT_TIMEOUT_MID] the cluster went silent for {READ_TIMEOUT_S}s mid-reply, so this generation was cut off (what arrived is kept). Check the coordinator — it is most likely stuck, not merely slow."));
            }
            Err(e) => return Err(format!("read: {e}")),
        };
        if n == 0 {
            break;
        }
        last_byte = Instant::now();
        got_bytes = true;
        buf.extend_from_slice(&chunk[..n]);
        if !headers_done {
            if let Some(pos) = find_seq(&buf, b"\r\n\r\n") {
                let raw_head = String::from_utf8_lossy(&buf[..pos]).to_string();
                let head = raw_head.to_lowercase();
                is_sse = head.contains("text/event-stream");
                // Keep the status line. When the body turns out not to be a
                // shape we recognise, the status is often the only thing that
                // says WHICH failure it was, and reporting the body alone threw
                // it away.
                status = raw_head
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|c| c.parse::<u16>().ok())
                    .unwrap_or(0);
                retry_after_s = head
                    .lines()
                    .find_map(|l| l.strip_prefix("retry-after:"))
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .unwrap_or(0);
                buf.drain(..pos + 4);
                headers_done = true;
                if local_only && is_sse && status != 200 {
                    return Err(format!("[CHAT_INCOMPLETE] Local stream returned HTTP {status}"));
                }
            } else {
                continue;
            }
        }
        if !is_sse {
            continue; // non-SSE (error JSON / old engine): fall through to the tail parse
        }
        // Drain complete SSE frames (blank-line terminated).
        let mut stream_ended = false;
        let mut consumed = 0;
        while let Some(pos) = find_seq(&buf[consumed..], b"\n\n") {
            let frame = String::from_utf8_lossy(&buf[consumed..consumed + pos]);
            consumed += pos + 2;
            for line in frame.lines() {
                // This request's engine timing comes before the terminator.
                // A content delta may contain several tokens or part of one.
                let rate = |raw: &str| raw.trim().parse::<f64>().ok()
                    .filter(|v| v.is_finite() && *v > 0.0);
                if let Some(rest) = line.strip_prefix(": prefill_tps ") {
                    prefill_tps = rate(rest);
                    continue;
                }
                if let Some(rest) = line.strip_prefix(": decode_tps ") {
                    decode_tps = rate(rest);
                    continue;
                }
                // SSE comment carrying prefill progress (`: prefill 128/512`).
                // Comments are ignored by the spec, so this is invisible to
                // Claude Code and every other client; ours reads it.
                if let Some(rest) = line.strip_prefix(": prefill ") {
                    // "<done>/<total> reuse=<n>"; the reuse field is what makes
                    // a cache hit distinguishable from a miss on screen.
                    let rest = rest.trim();
                    let (counts, reused) = match rest.split_once(" reuse=") {
                        Some((c, r)) => (c, r.parse::<u32>().unwrap_or(0)),
                        None => (rest, 0),
                    };
                    if let Some((a, b)) = counts.split_once('/') {
                        if let (Ok(done), Ok(total)) = (a.parse::<u32>(), b.parse::<u32>()) {
                            batch.flush(Instant::now());
                            on_progress(done, total, reused);
                        }
                    }
                    continue;
                }
                let Some(data) = line.strip_prefix("data: ") else {
                    continue;
                };
                // OpenAI's terminator is a sentinel, not JSON, so it has to be
                // matched before the parse.
                if data.trim() == "[DONE]" {
                    stream_ended = true;
                    continue;
                }
                let Ok(v) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                if v["type"] == "message_start" {
                    if let Some(n) = v["message"]["usage"]["input_tokens"].as_u64() {
                        usage_prompt_tokens = Some(n.min(u32::MAX as u64) as u32);
                    }
                }
                // OpenAI usage is nested under `usage`; our Anthropic adapter
                // carries the same prompt count in message_start and puts the
                // cache verdict on the terminal message_delta. Accept both
                // shapes because the client is also used against older/mock
                // coordinators during development.
                if let Some(u) = v.get("usage") {
                    if let Some(n) = u["output_tokens"].as_u64()
                        .or_else(|| u["completion_tokens"].as_u64())
                    {
                        usage_output_tokens = Some(n.min(u32::MAX as u64) as u32);
                    }
                    if let Some(n) = u["prompt_tokens"].as_u64()
                        .or_else(|| u["input_tokens"].as_u64())
                    {
                        usage_prompt_tokens = Some(n.min(u32::MAX as u64) as u32);
                    }
                    if let Some(n) = u["prompt_tokens_details"]["cached_tokens"]
                        .as_u64()
                        .or_else(|| u["cached_tokens"].as_u64())
                    {
                        usage_cached_tokens = Some(n.min(u32::MAX as u64) as u32);
                    }
                }
                if let Some(n) = v["cached_tokens"].as_u64() {
                    usage_cached_tokens = Some(n.min(u32::MAX as u64) as u32);
                }
                if let Some(hit) = v["cache_hit"].as_bool() {
                    usage_cache_hit = hit;
                }
                // Anthropic's terminator. END ON THE PROTOCOL, NOT ON THE
                // SOCKET: this loop used to exit only on EOF, so if the server
                // held the connection open after the last frame — which is
                // ordinary HTTP keep-alive behaviour, and which our own engine
                // did on Windows because close() does not close a socket there
                // — the reply was complete on screen while the client sat
                // waiting, and 300 seconds later reported the generation as cut
                // off. A finished stream says so; waiting for the peer to hang
                // up is not a termination condition.
                if local_only && v["delta"]["stop_reason"] == "max_tokens" {
                    return Err("[CHAT_REPLY_LIMIT] Local reply reached the token limit".into());
                }
                if v["type"] == "message_stop" {
                    stream_ended = true;
                    continue;
                }
                if v["type"] == "content_block_delta" {
                    if let Some(t) = v["delta"]["text"].as_str() {
                        batch.push("delta", t, Instant::now());
                    }
                    // The model's thinking, which arrives in its own block ahead
                    // of the answer. Kept on a separate channel all the way to
                    // the transcript: the UI shows it in the collapsed
                    // "Reasoning" panel, and — the part that matters — it is NOT
                    // part of the message text, so the next turn does not send
                    // the scratchpad back as something the model said.
                    if let Some(t) = v["delta"]["thinking"].as_str() {
                        batch.push("reasoning", t, Instant::now());
                    }
                }
                // A failure partway through: the HTTP status was committed to
                // 200 before the engine knew, so the stream is the only place
                // the truth can arrive. This used to be dropped on the floor —
                // a failed generation looked like a successful empty reply.
                if let Some(msg) = v["error"]["message"].as_str() {
                    return Err(msg.to_string());
                }
            }
            if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                return Ok(());
            }
        }
        buf.drain(..consumed);
        if batch.fragments > 0 && batch.last.elapsed() >= batch.interval {
            batch.flush(Instant::now());
        }
        if stream_ended {
            batch.flush(Instant::now());
            if usage_prompt_tokens.is_some() || usage_cached_tokens.is_some()
                || prefill_tps.is_some() || decode_tps.is_some() || usage_output_tokens.is_some() {
                on_usage(
                    usage_prompt_tokens.unwrap_or(0),
                    usage_cached_tokens.unwrap_or(0),
                    usage_cache_hit || usage_cached_tokens.unwrap_or(0) > 0,
                    prefill_tps,
                    decode_tps,
                    usage_output_tokens,
                );
            }
            return Ok(());
        }
    }
    batch.flush(Instant::now());
    if usage_prompt_tokens.is_some() || usage_cached_tokens.is_some() {
        on_usage(
            usage_prompt_tokens.unwrap_or(0),
            usage_cached_tokens.unwrap_or(0),
            usage_cache_hit || usage_cached_tokens.unwrap_or(0) > 0,
            None,
            None, // A socket close alone is not a completed generation.
            None,
        );
    }
    if !headers_done {
        return Err("empty response from the cluster API".into());
    }
    if local_only && is_sse {
        return Err("[CHAT_INCOMPLETE] Local reply ended before the completion event".into());
    }
    if !is_sse {
        // The engine answered non-streaming (error body or no SSE support):
        // surface its JSON honestly — text as one delta, errors as errors.
        let payload = String::from_utf8_lossy(&buf);
        // 429 is not a fault, it is a fact about the cluster: every sequence
        // slot is in flight (coord_main.c sends it both for a full intake queue
        // and for no free slot). It gets its own code so the UI can say "the
        // turn was not run, send it again" rather than showing the engine's
        // English sentence as if it were an error the user caused.
        //
        // NOTHING here or above it retries. Several conversations can now be
        // generating at once, and a client that retries a busy coordinator by
        // itself turns one queue into a stampede — the user decides when to
        // send again.
        if status == 429 {
            let why = serde_json::from_str::<Value>(payload.trim())
                .ok()
                .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
                .unwrap_or_else(|| "no free sequence slot".to_string());
            return Err(if retry_after_s > 0 {
                format!("[CHAT_BUSY] {why}; the coordinator suggested retrying in {retry_after_s}s")
            } else {
                format!("[CHAT_BUSY] {why}")
            });
        }
        let v: Value = serde_json::from_str(payload.trim())
            .map_err(|_| format!("cluster replied HTTP {status} with: {}", payload.trim()))?;
        if local_only && status != 200 {
            return Err(format!("[CHAT_INCOMPLETE] Local reply returned HTTP {status}"));
        }
        if local_only && v["stop_reason"] == "max_tokens" {
            return Err("[CHAT_REPLY_LIMIT] Local reply reached the token limit".into());
        }
        if let Some(t) = v["content"][0]["text"].as_str() {
            batch.push("delta", t, Instant::now());
            return Ok(());
        }
        if let Some(err) = v["error"]["message"].as_str() {
            return Err(err.to_string());
        }
        return Err(format!("cluster replied HTTP {status}: {}", payload.trim()));
    }
    Ok(())
}

fn find_seq(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Tests for the SSE consumer. It is worth testing in isolation because the
/// bugs it has had were all "the wire said X and we showed the user Y":
/// a mid-stream error reported as a successful empty reply, and a read timeout
/// reported as a raw Windows error code. Each test speaks canned frames over a
/// real loopback socket, so the framing is exercised, not mocked around.
#[cfg(test)]
mod stream_tests {
    use std::io::{Read, Write};
    use std::sync::atomic::AtomicBool;

    /// Serve one connection with `script` (raw bytes after the request is read)
    /// and return the base URL to point the consumer at.
    fn serve(script: &'static [u8]) -> String {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf); // drain the request; we do not assert on it here
            let _ = s.write_all(script);
        });
        format!("http://127.0.0.1:{port}")
    }

    /// `(result, answer text, reasoning text, progress ticks)`. The two texts
    /// are kept apart here for the same reason they are kept apart on the wire:
    /// a test that concatenated them could not tell the two channels crossing
    /// from them working.
    fn run(script: &'static [u8]) -> (Result<(), String>, String, String, Vec<(u32, u32, u32)>) {
        run_with_policy(script, false)
    }

    fn run_with_policy(script: &'static [u8], local_only: bool)
        -> (Result<(), String>, String, String, Vec<(u32, u32, u32)>)
    {
        let url = serve(script);
        let cancel = AtomicBool::new(false);
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut prog: Vec<(u32, u32, u32)> = Vec::new();
        let msgs = serde_json::json!([{ "role": "user", "content": "hi" }]);
        let out = super::stream_chat_inner(
            &url,
            &msgs,
            "",
            "m",
            None,
            local_only,
            None,
            None,
            &cancel,
            || true,
            &mut |kind, t, _| match kind {
                "delta" => text.push_str(t),
                "reasoning" => reasoning.push_str(t),
                _ => panic!("unexpected channel {kind}"),
            },
            &mut |d, n, r| prog.push((d, n, r)),
            &mut |_, _, _, _, _, _| {},
        );
        (out, text, reasoning, prog)
    }

    const HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";

    #[test]
    fn batches_emit_first_channel_switch_deadline_and_tail_in_order() {
        let mut sent = Vec::new();
        {
            let mut emit = |kind: &str, text: &str, n| sent.push((kind.to_owned(), text.to_owned(), n));
            let mut batch = super::ChatBatch::new(&mut emit);
            let start = std::time::Instant::now();
            batch.push("reasoning", "想", start);
            assert_eq!(batch.fragments, 0);
            batch.push("reasoning", "法", start);
            batch.push("reasoning", "🤔", start);
            batch.push("delta", "a", start);
            assert_eq!(batch.fragments, 0);
            for _ in 0..18 {
                batch.push("delta", "b", start);
            }
            batch.push("delta", "c", start + super::CHAT_UPDATE);
            assert_eq!(batch.fragments, 0);
            assert_eq!(batch.interval, super::CHAT_BURST_UPDATE);
            batch.push("delta", "d", start + super::CHAT_UPDATE * 2);
            assert_eq!(batch.fragments, 1);
            batch.push("delta", "e", start + super::CHAT_UPDATE + super::CHAT_BURST_UPDATE);
            assert_eq!(batch.interval, super::CHAT_UPDATE);
            batch.push("delta", "f", start + super::CHAT_UPDATE + super::CHAT_BURST_UPDATE);
        }
        assert_eq!(sent, vec![
            ("reasoning".into(), "想".into(), 1),
            ("reasoning".into(), "法🤔".into(), 2),
            ("delta".into(), "a".into(), 1),
            ("delta".into(), "b".repeat(18) + "c", 19),
            ("delta".into(), "de".into(), 2),
            ("delta".into(), "f".into(), 1),
        ]);
    }

    #[test]
    fn error_preserves_the_unflushed_tail() {
        let body = concat!(
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"abc\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"尾\"}}\n\n",
            "data: {\"type\":\"error\",\"error\":{\"message\":\"stopped\"}}\n\n",
        );
        let (result, text, _, _) = run(Box::leak(format!("{HEAD}{body}").into_bytes().into_boxed_slice()));
        assert_eq!(result.unwrap_err(), "stopped");
        assert_eq!(text, "abc尾");
    }

    #[test]
    fn internal_turns_identify_the_app_and_local_only_survives_the_wire() {
        for (local, forced, effort) in [
            (false, None, None),
            (false, Some(false), None),
            (false, Some(false), Some("off")),
            (true, Some(false), Some("low")),
            (false, Some(false), Some("medium")),
            (false, Some(false), Some("high")),
            (true, Some(false), Some("max")),
            (false, Some(true), Some("medium")),
        ] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let server = std::thread::spawn(move || {
                let (mut socket, _) = listener.accept().unwrap();
                let mut buf = Vec::new();
                while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    let mut part = [0; 512];
                    let n = socket.read(&mut part).unwrap();
                    assert!(n > 0);
                    buf.extend_from_slice(&part[..n]);
                }
                let split = buf.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
                let size: usize = std::str::from_utf8(&buf[..split]).unwrap().lines()
                    .find_map(|line| line.strip_prefix("Content-Length: ")).unwrap().parse().unwrap();
                let received = buf.len();
                buf.resize(split + size, 0);
                socket.read_exact(&mut buf[received..]).unwrap();
                socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n").unwrap();
                String::from_utf8(buf).unwrap()
            });
            super::stream_chat_inner(
                &url, &serde_json::json!([]), "", "m", Some(129),
                local,
                forced,
                effort.map(|v| serde_json::from_value(serde_json::json!(v)).unwrap()),
                &AtomicBool::new(false),
                || true,
                &mut |_, _, _| {}, &mut |_, _, _| {}, &mut |_, _, _, _, _, _| {},
            ).unwrap();
            let request = server.join().unwrap();
            assert!(request.contains("\r\nX-IdleToken-App: idletoken\r\n"));
            assert_eq!(request.contains("\r\nX-IdleToken-Local-Only: 1\r\n"), local || forced != Some(false));
            assert!(!request.contains("\r\nX-IdleToken-Session:"));
            let json = request.split_once("\r\n\r\n").unwrap().1;
            let body: serde_json::Value = serde_json::from_str(json).unwrap();
            assert_eq!(body["max_tokens"], 129);
            assert!(body.get("temperature").is_none());
            match effort {
                None => assert!(body.get("thinking").is_none() && body.get("output_config").is_none()),
                Some("off") => {
                    assert_eq!(body["thinking"]["type"], "disabled");
                    assert!(body.get("output_config").is_none());
                }
                Some(level) => {
                    assert_eq!(body["thinking"]["type"], "adaptive");
                    assert_eq!(body["output_config"]["effort"], level);
                }
            }
        }
    }

    #[test]
    fn local_turn_rejects_truncation_and_forged_terminal_events_on_http_failure() {
        let frames = [
            ("200 OK", "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"partial\"}}\n\n", "[CHAT_INCOMPLETE]"),
            ("200 OK", "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}\n\ndata: {\"type\":\"message_stop\"}\n\n", "[CHAT_REPLY_LIMIT]"),
            ("503 Busy", "data: {\"type\":\"message_stop\"}\n\n", "[CHAT_INCOMPLETE]"),
        ];
        for (status, body, code) in frames {
            let raw = format!("HTTP/1.1 {status}\r\nContent-Type: text/event-stream\r\n\r\n{body}");
            let (result, _, _, _) = run_with_policy(Box::leak(raw.into_bytes().into_boxed_slice()), true);
            assert!(result.unwrap_err().starts_with(code));
        }
    }

    #[test]
    fn deltas_accumulate_and_progress_comments_are_reported() {
        let script: &'static [u8] = Box::leak(
            format!(
                "{HEAD}\
                 : prefill 6/8 reuse=6\n\n\
                 : prefill 8/8 reuse=6\n\n\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"he\"}}}}\n\n\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"llo\"}}}}\n\n\
                 event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
            )
            .into_boxed_str(),
        )
        .as_bytes();
        let (out, text, _reasoning, prog) = run(script);
        assert!(out.is_ok(), "{out:?}");
        assert_eq!(text, "hello");
        // The comment must never leak into the reply text, and must be decoded.
        // A cache HIT must be readable as one: 6 of 8 prompt tokens reused.
        assert_eq!(prog, vec![(6, 8, 6), (8, 8, 6)]);
    }

    #[test]
    fn terminal_usage_reports_prompt_and_cache_hit() {
        assert_eq!(terminal_usage(": prefill_tps 812.5\n\n: decode_tps 147.7\n\n"),
            vec![(128, 96, true, Some(812.5), Some(147.7), Some(2))]);
        assert_eq!(terminal_usage(": prefill_tps 812.5\n\n"),
            vec![(128, 96, true, Some(812.5), None, Some(2))]);
        for (timing, rate) in [
            (": prefill_tps NaN\n\n", None),
            (": decode_tps 147.7\n\n", Some(147.7)),
            ("", None),
            (": decode_tps NaN\n\n", None),
            (": decode_tps inf\n\n", None),
            (": decode_tps 0\n\n", None),
            (": decode_tps -1.25\n\n", None),
        ] {
            assert_eq!(terminal_usage(timing), vec![(128, 96, true, None, rate, Some(2))]);
        }
    }

    fn terminal_usage(timing: &str) -> Vec<(u32, u32, bool, Option<f64>, Option<f64>, Option<u32>)> {
        let script: &'static [u8] = Box::leak(
            format!(
                "{HEAD}\
                 event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"usage\":{{\"input_tokens\":128}}}}}}\n\n\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"ok\"}}}}\n\n\
                 {timing}event: message_delta\ndata: {{\"type\":\"message_delta\",\"usage\":{{\"output_tokens\":2}},\"cache_hit\":true,\"cached_tokens\":96}}\n\n\
                 event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
            )
            .into_boxed_str(),
        )
        .as_bytes();
        let url = serve(script);
        let cancel = AtomicBool::new(false);
        let mut usages = Vec::new();
        let msgs = serde_json::json!([{ "role": "user", "content": "hi" }]);
        let out = super::stream_chat_inner(
            &url,
            &msgs,
            "",
            "m",
            None,
            false,
            None,
            None,
            &cancel,
            || true,
            &mut |_, _, _| {},
            &mut |_, _, _| {},
            &mut |prompt, cached, hit, prefill, rate, output| usages.push((prompt, cached, hit, prefill, rate, output)),
        );
        assert!(out.is_ok(), "{out:?}");
        usages
    }

    #[test]
    fn thinking_deltas_land_on_their_own_channel() {
        // The coordinator sends the model's thinking as its own content block,
        // ahead of the answer (index 0 = thinking, index 1 = text). The two must
        // not be concatenated: the reply text is what the NEXT turn sends back
        // as the assistant's words, and a scratchpad in there is the model being
        // told it said things it only considered.
        //
        // These frames are a VERBATIM capture from a real coordinator
        // (Qwen3.5-0.8B, 2026-09-12; results/reasoning-default-on-20260912.md),
        // trimmed to two deltas per channel. Hand-written frames here would only
        // prove that this consumer agrees with whatever this test's author
        // imagined the emitter sends.
        let script: &'static [u8] = Box::leak(
            format!(
                "{HEAD}\
                 event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"Thinking\"}}}}\n\n\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\" Process\"}}}}\n\n\
                 event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n\
                 event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"text_delta\",\"text\":\"There\"}}}}\n\n\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"text_delta\",\"text\":\" are\"}}}}\n\n\
                 event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":1}}\n\n\
                 event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
            )
            .into_boxed_str(),
        )
        .as_bytes();
        let (out, text, reasoning, _) = run(script);
        assert!(out.is_ok(), "{out:?}");
        assert_eq!(text, "There are", "thinking must not reach the reply text");
        assert_eq!(reasoning, "Thinking Process");
    }

    #[test]
    fn a_reply_without_thinking_reports_no_reasoning() {
        // The other half of the pair: a non-thinking reply must not acquire an
        // empty reasoning panel, and the text channel must be untouched by the
        // new branch.
        let script: &'static [u8] = Box::leak(
            format!(
                "{HEAD}\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"plain\"}}}}\n\n\
                 event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
            )
            .into_boxed_str(),
        )
        .as_bytes();
        let (out, text, reasoning, _) = run(script);
        assert!(out.is_ok(), "{out:?}");
        assert_eq!(text, "plain");
        assert!(
            reasoning.is_empty(),
            "got unexpected reasoning: {reasoning:?}"
        );
    }

    #[test]
    fn mid_stream_error_event_fails_the_request() {
        // Regression: this used to be ignored, so a failed generation arrived
        // in the UI as a successful reply with no text at all.
        let script: &'static [u8] = Box::leak(
            format!(
                "{HEAD}\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"partial\"}}}}\n\n\
                 event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":\"cluster prefill failed\"}}}}\n\n"
            )
            .into_boxed_str(),
        )
        .as_bytes();
        let (out, text, _, _) = run(script);
        assert_eq!(out.unwrap_err(), "cluster prefill failed");
        assert_eq!(
            text, "partial",
            "text received before the error must survive"
        );
    }

    #[test]
    fn openai_shaped_error_frame_also_fails() {
        let script: &'static [u8] = Box::leak(
            format!(
                "{HEAD}data: {{\"error\":{{\"type\":\"api_error\",\"message\":\"boom\"}}}}\n\n"
            )
            .into_boxed_str(),
        )
        .as_bytes();
        assert_eq!(run(script).0.unwrap_err(), "boom");
    }

    #[test]
    fn context_overflow_413_reaches_the_user_as_its_own_sentence() {
        // The coordinator refuses an over-long conversation with a 413 whose
        // body carries diagnostic fields ALONGSIDE `error`. The parser must
        // still find the message: this is the one error a user is expected to
        // act on, and it is useless if it arrives as "unexpected response".
        let body = "{\"error\":{\"type\":\"context_length_exceeded\",\"message\":\"This \
conversation needs 33000 tokens but the cluster is running a 32768-token context. \
Start a new conversation, or raise the context tier in Settings and restart the \
cluster.\"},\"prompt_tokens\":32984,\"context_size\":32768}";
        let script: &'static [u8] = Box::leak(
            format!(
                "HTTP/1.1 413 Payload Too Large\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .into_boxed_str(),
        )
        .as_bytes();
        let err = run(script).0.unwrap_err();
        assert!(
            err.starts_with("This conversation needs 33000 tokens"),
            "{err}"
        );
        assert!(err.contains("raise the context tier"), "{err}");
    }

    #[test]
    fn busy_429_gets_its_own_code_and_carries_retry_after() {
        // The coordinator's refusal when no sequence slot is free. It used to
        // come out verbatim, indistinguishable from a genuine failure; with
        // several conversations generating at once it is an ordinary, expected
        // answer, so it is coded (CHAT_BUSY -> chat.err.busy) and the suggested
        // wait is kept rather than thrown away.
        let body = "{\"error\":{\"message\":\"all sequence slots busy\"}}";
        let script: &'static [u8] = Box::leak(
            format!(
                "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\n\
                 Retry-After: 7\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .into_boxed_str(),
        )
        .as_bytes();
        let err = run(script).0.unwrap_err();
        assert!(
            err.starts_with("[CHAT_BUSY] all sequence slots busy"),
            "{err}"
        );
        assert!(err.contains("retrying in 7s"), "{err}");
    }

    #[test]
    fn non_sse_error_body_that_is_not_429_is_surfaced_verbatim() {
        let body = "{\"error\":{\"message\":\"model not loaded\"}}";
        let script: &'static [u8] = Box::leak(
            format!(
                "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .into_boxed_str(),
        )
        .as_bytes();
        assert_eq!(run(script).0.unwrap_err(), "model not loaded");
    }

    /// Two streams at once must not mix. This is the property the whole
    /// multi-conversation feature rests on, and §4.2 of the plan asks for it to
    /// be MEASURED rather than reasoned about: each consumer holds its own
    /// socket, buffer and silence counter, so the only way to find out whether
    /// that is really true is to run two and check the transcripts.
    #[test]
    fn two_concurrent_streams_do_not_interleave() {
        fn frames(word: &str, n: usize) -> String {
            let mut s = String::from(HEAD);
            for i in 0..n {
                s.push_str(&format!(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"{word}{i}\"}}}}\n\n"
                ));
            }
            s.push_str("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
            s
        }
        // Leaked so both scripts have 'static lifetime, as `serve` wants.
        let a: &'static [u8] = Box::leak(frames("A", 40).into_boxed_str()).as_bytes();
        let b: &'static [u8] = Box::leak(frames("B", 40).into_boxed_str()).as_bytes();
        let (ua, ub) = (serve(a), serve(b));
        let run_one = |url: String| {
            std::thread::spawn(move || {
                let cancel = AtomicBool::new(false);
                let mut text = String::new();
                let msgs = serde_json::json!([{ "role": "user", "content": "hi" }]);
                let out = super::stream_chat_inner(
                    &url,
                    &msgs,
                    "",
                    "m",
                    None,
                    false,
                    None,
                    None,
                    &cancel,
                    || true,
                    &mut |_, t, _| text.push_str(t),
                    &mut |_, _, _| {},
                    &mut |_, _, _, _, _, _| {},
                );
                (out, text)
            })
        };
        let (ha, hb) = (run_one(ua), run_one(ub));
        let (oa, ta) = ha.join().unwrap();
        let (ob, tb) = hb.join().unwrap();
        assert!(oa.is_ok() && ob.is_ok(), "{oa:?} {ob:?}");
        assert_eq!(ta, (0..40).map(|i| format!("A{i}")).collect::<String>());
        assert_eq!(tb, (0..40).map(|i| format!("B{i}")).collect::<String>());
    }

    #[test]
    fn replaced_or_cancelled_service_receives_no_request_bytes() {
        for cancelled in [true, false] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let cancel = AtomicBool::new(false);
            let result = super::stream_chat_inner(
                &url, &serde_json::json!([{"role":"user","content":"never send"}]),
                "private", "model", None, true, None, None, &cancel,
                || {
                    cancel.store(cancelled, std::sync::atomic::Ordering::SeqCst);
                    cancelled
                },
                &mut |_, _, _| panic!("unexpected content"),
                &mut |_, _, _| panic!("unexpected progress"),
                &mut |_, _, _, _, _, _| panic!("unexpected usage"),
            );
            let mut bytes = Vec::new();
            listener.accept().unwrap().0.read_to_end(&mut bytes).unwrap();
            assert!(bytes.is_empty());
            if cancelled {
                result.unwrap();
            } else {
                assert_eq!(result.unwrap_err(), "coordinator_unavailable");
            }
        }
    }

    /// Cancelling one conversation must not touch another's. The registry is
    /// keyed by request id, but "keyed by id" is exactly the kind of claim that
    /// is true until someone replaces the Vec with a single global flag.
    #[test]
    fn cancelling_one_request_leaves_the_others_running() {
        let a = super::chat_register("req-a").unwrap();
        let b = super::chat_register("req-b").unwrap();
        assert!(super::chat_register("req-a").is_err());
        assert!(super::chat_register("").is_err());
        assert!(
            super::api_chat_cancel("req-a".into()),
            "a live id must be found"
        );
        assert!(a.load(std::sync::atomic::Ordering::SeqCst));
        assert!(
            !b.load(std::sync::atomic::Ordering::SeqCst),
            "cancelling A stopped B"
        );
        super::chat_unregister("req-a");
        // Unregistering A must not have taken B's entry with it, and a stop for
        // an id that has already finished must answer honestly (false) so the
        // UI can fall back to recovering its own state.
        assert!(
            !super::api_chat_cancel("req-a".into()),
            "a finished id must report not-found"
        );
        assert!(
            super::api_chat_cancel("req-b".into()),
            "B's registration was collateral damage"
        );
        super::chat_unregister("req-b");
    }

    /// Accept one connection, then hold it open in complete silence until the
    /// test releases it. This is the state a turn is in while it waits its
    /// place in the coordinator's intake queue (coord_main.c executes one
    /// request at a time): the socket is alive and not one byte arrives.
    fn serve_silent() -> (String, std::sync::Arc<AtomicBool>) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let d2 = done.clone();
        std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf);
            while !d2.load(std::sync::atomic::Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        });
        (format!("http://127.0.0.1:{port}"), done)
    }

    /// A stop pressed while the socket is silent must be acted on promptly.
    ///
    /// REGRESSION (2026-08-16). The cancel flag is only observable BETWEEN
    /// reads, and the read timeout used to be the full READ_TIMEOUT_S. A turn
    /// queued behind another one sends nothing, so the consumer sat parked in a
    /// single 300 s read and the stop button did nothing for up to five minutes
    /// — the user-visible bug was "it hangs, no text, and stop does not work".
    ///
    /// This test is sensitive to exactly that: set READ_SLICE_S back to
    /// READ_TIMEOUT_S and it stops finishing (verified by doing it).
    #[test]
    fn cancel_is_honoured_while_the_socket_is_silent() {
        let (url, done) = serve_silent();
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        let c2 = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            c2.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        let msgs = serde_json::json!([{ "role": "user", "content": "hi" }]);
        let t0 = std::time::Instant::now();
        let out = super::stream_chat_inner(
            &url,
            &msgs,
            "",
            "m",
            None,
            false,
            None,
            None,
            &cancel,
            || true,
            &mut |_, _, _| {},
            &mut |_, _, _| {},
            &mut |_, _, _, _, _, _| {},
        );
        let dt = t0.elapsed();
        done.store(true, std::sync::atomic::Ordering::SeqCst);
        // A cancelled stream is a normal end, not a failure: whatever already
        // streamed in is kept and the turn is not marked as errored.
        assert!(
            out.is_ok(),
            "a cancelled stream must not be an error: {out:?}"
        );
        assert!(
            dt < std::time::Duration::from_secs(5),
            "cancel took {dt:?}; it must land within about one read slice"
        );
    }
}
