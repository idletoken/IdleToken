//! Isolated process-tree tests for desktop preflight.
use super::*;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;

fn python() -> &'static Path {
    static PYTHON: OnceLock<PathBuf> = OnceLock::new();
    PYTHON.get_or_init(|| {
        let name = if cfg!(windows) { "python" } else { "python3" };
        let result = Command::new(name)
            .args([
                "-IB",
                "-X",
                "utf8",
                "-c",
                "import sys; print(sys.executable)",
            ])
            .output()
            .unwrap();
        assert!(result.status.success());
        PathBuf::from(String::from_utf8(result.stdout).unwrap().trim())
    })
}

fn probe(source: &str) -> Command {
    let mut cmd = Command::new(python());
    cmd.env_clear();
    for key in ["SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR"] {
        if let Some(value) = std::env::var_os(key) {
            cmd.env(key, value);
        }
    }
    cmd.args(["-I", "-B", "-X", "utf8", "-c", source]);
    cmd
}

// Use kernel locks rather than process names or polling reusable PIDs.
// Both processes deliberately keep stdout open. No model, network or GPU.
const LOCK: &str = r#"
import os, sys, time
def hold(path):
    f = open(path, 'a+b')
    if os.name == 'nt':
        import msvcrt
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return f
"#;

fn family(root: &Path, mode: &str) -> Command {
    let helper =
        format!("{LOCK}\nlock = hold('probe')\nopen('ready', 'w').close()\ntime.sleep(12)");
    let mut command = probe(&format!(
        r#"{LOCK}
import subprocess
os.chdir(sys.argv[1])
lock = hold('adapter')
subprocess.Popen([sys.executable,'-IB','-X','utf8','-c',sys.argv[3]], stdout=sys.stdout)
while not os.path.exists('ready'):
    time.sleep(.01)
if sys.argv[2] == 'fail': os._exit(17)
if sys.argv[2] == 'stay': time.sleep(12)
print('[]')
"#
    ));
    command.arg(root).arg(mode).arg(helper);
    command
}

fn released(root: &Path) {
    assert!(root.join("ready").is_file(), "native helper did not start");
    let status = probe(&format!(
        r#"{LOCK}
os.chdir(sys.argv[1])
end = time.monotonic() + 2
for path in ('adapter', 'probe'):
    while True:
        try:
            hold(path)
            break
        except OSError:
            if time.monotonic() >= end: raise
            time.sleep(.01)
"#
    ))
    .arg(root)
    .status()
    .unwrap();
    assert!(status.success(), "a planner or native probe is still alive");
}

const LIMIT: Duration = Duration::from_secs(6);

#[test]
fn withdrawal_before_spawn_and_mid_probe_reaps_only_the_affected_tree() {
    use crate::distribution::PlannerTestState;
    let ids = |items: &[&str]| items.iter().map(|v| v.to_string()).collect::<BTreeSet<_>>();
    let a = ids(&["program-a", "manifest-a", "weights-a", "shared"]);
    let b = ids(&["program-b", "manifest-b", "weights-b", "shared"]);
    for digest in ["program-a", "manifest-a", "weights-a"] {
        let session = PlannerTestState::default();
        let dir = tempfile::tempdir().unwrap();
        let status = execute(
            family(dir.path(), "stay"),
            || {
                if dir.path().join("ready").is_file() {
                    session.withdraw(digest);
                }
                session.authorize(&a)
            },
            LIMIT,
        );
        assert_eq!(status.unwrap_err(), REVOKED);
        released(dir.path());
        let fresh = tempfile::tempdir().unwrap();
        let denied = execute(
            family(fresh.path(), "stay"),
            || session.authorize(&a),
            LIMIT,
        );
        assert_eq!(denied.unwrap_err(), REVOKED);
        assert!(!fresh.path().join("adapter").exists());
        let sibling = execute(
            family(fresh.path(), "exit"),
            || session.authorize(&b),
            LIMIT,
        );
        assert_eq!(sibling.unwrap(), serde_json::json!([]));
        released(fresh.path());
    }
}

#[test]
fn grouped_preflight_retries_only_the_remaining_grants_never_a_scoped_review() {
    use crate::distribution::PlannerTestState;
    let session = PlannerTestState::default();
    let profiles = BTreeMap::from([
        (
            "a".to_owned(),
            BTreeSet::from(["a".into(), "shared".into()]),
        ),
        (
            "b".to_owned(),
            BTreeSet::from(["b".into(), "shared".into()]),
        ),
    ]);
    let authorize = |ids: &BTreeSet<String>| session.authorize(ids).map(drop);
    let mut attempts = Vec::new();
    let rows = run_group(&profiles, false, authorize, |keys, ids| {
        attempts.push(keys.clone());
        if attempts.len() == 1 {
            session.withdraw("a");
        }
        authorize(ids)?;
        assert_eq!(ids, &profiles["b"]);
        // The interpreter cannot smuggle a withdrawn row back in.
        Ok(vec![
            serde_json::json!({"key":"a","status":"estimated"}),
            serde_json::json!({"key":"b","status":"estimated"}),
        ])
    })
    .unwrap();
    assert_eq!(
        attempts,
        [
            BTreeSet::from(["a".into(), "b".into()]),
            BTreeSet::from(["b".into()])
        ]
    );
    assert_eq!(
        rows,
        [
            withdrawn("a"),
            serde_json::json!({"key":"b","status":"estimated"})
        ]
    );
    let never = |_: &BTreeSet<String>, _: &BTreeSet<String>| panic!("revoked launch");
    assert_eq!(
        run_group(&profiles, true, authorize, never).unwrap_err(),
        REVOKED
    );
    session.withdraw("shared");
    assert_eq!(
        run_group(&profiles, false, authorize, never).unwrap(),
        [withdrawn("a"), withdrawn("b")]
    );
    let mut calls = 0;
    let result = run_group(
        &profiles,
        false,
        |_| Ok(()),
        |_, _| {
            calls += 1;
            Err(REVOKED.into())
        },
    );
    assert_eq!(result.unwrap_err(), REVOKED);
    assert_eq!(calls, 1);
}

#[test]
fn inherited_stdout_cannot_stall_success_or_leak_after_failure() {
    for mode in ["exit", "fail"] {
        let dir = tempfile::tempdir().unwrap();
        let started = Instant::now();
        let status = execute(family(dir.path(), mode), || Ok(()), LIMIT);
        if mode == "exit" {
            assert_eq!(status.unwrap(), serde_json::json!([]));
        } else {
            assert_eq!(status.unwrap_err(), UNAVAILABLE);
        }
        assert!(started.elapsed() < LIMIT);
        released(dir.path());
    }
}

#[test]
fn cancel_and_timeout_collect_the_entire_tree() {
    for cancelled in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let status = execute(
            family(dir.path(), "stay"),
            || {
                if cancelled && dir.path().join("ready").is_file() {
                    return Err("SELECTION_CHANGED".into());
                }
                Ok(())
            },
            if cancelled {
                LIMIT
            } else {
                Duration::from_secs(2)
            },
        );
        let reason = if cancelled {
            "SELECTION_CHANGED"
        } else {
            UNAVAILABLE
        };
        assert_eq!(status.unwrap_err(), reason);
        released(dir.path());
    }
}

#[test]
fn killing_the_desktop_releases_adapter_and_native_locks() {
    const CHILD: &str = "IDLETOKEN_TEST_PLANNER_PARENT";
    if let Some(root) = std::env::var_os(CHILD) {
        let _ = execute(family(Path::new(&root), "stay"), || Ok(()), LIMIT);
        panic!("this process should have been stopped by the test");
    }
    let dir = tempfile::tempdir().unwrap();
    let module = module_path!().split_once("::").unwrap().1;
    let mut host = Command::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg(format!(
            "{module}::killing_the_desktop_releases_adapter_and_native_locks"
        ))
        .env(CHILD, dir.path())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + LIMIT;
    while !dir.path().join("ready").is_file() && Instant::now() < deadline {
        assert!(host.try_wait().unwrap().is_none(), "test host failed");
        std::thread::sleep(TICK);
    }
    host.kill().unwrap();
    assert!(!host.wait().unwrap().success());
    released(dir.path());
}

#[test]
fn bounded_capture_rejects_a_valid_prefix_and_preserves_arguments() {
    let mut command = probe(
        r#"import sys,json
print(json.dumps([sys.argv[1:], "a" * 120000]))"#,
    );
    let args = ["", "\u{4e2d}\u{6587} path", "C:\\model path\\", r#"x\\"y"#];
    command.args(args);
    let answer = execute(command, || Ok(()), LIMIT).unwrap();
    assert_eq!(answer[0], serde_json::json!(args));
    assert_eq!(answer[1].as_str().unwrap().len(), 120000);
    for source in ["print('{}')", "print('[]' + ' ' * (1 << 20))"] {
        assert_eq!(
            execute(probe(source), || Ok(()), LIMIT).unwrap_err(),
            UNAVAILABLE
        );
    }
}
