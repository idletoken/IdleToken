//! One supervised, host-approved loopback service.
include!("engine_host.rs");

#[derive(Default)]
struct LaunchPolicy;

#[derive(Default, Clone, Serialize)]
struct StatusExtras {}

fn policy_revision(_: &LaunchPolicy) -> u64 {
    0
}
fn private_package(_: &Slot) -> bool {
    true
}
fn extra_refusal(_: &str) -> Option<(&str, &str)> {
    None
}

fn authorize(
    _: &Inner,
    role: &str,
    args: &mut Vec<String>,
    _: &mut Vec<(String, String)>,
) -> Result<Option<ProcessIdentity>, String> {
    if role != "coordinator" || !args.iter().any(|s| s == "--local-package") {
        return Err("LOCAL_CONFIG".into());
    }
    Ok(None)
}

fn restrict(_: &LaunchPolicy, _: &str, slot: &mut Slot) -> Result<(), String> {
    let addr = slot
        .args
        .windows(2)
        .find(|a| a[0] == "--api-bind")
        .ok_or("LOCAL_CONFIG")?;
    crate::local_authority(&format!("http://{}", addr[1]), "")?;
    if slot.env.iter().any(|(key, _)| {
        !matches!(
            key.as_str(),
            "IDLETOKEN_API_TOKEN"
                | "IDLETOKEN_INSTANCE"
                | "IDLETOKEN_DISTRIBUTION"
                | "IDLETOKEN_COMPONENT_ROOT"
                | "IDLETOKEN_MODEL_SNAPSHOT"
                | "IDLETOKEN_RUNTIME_SNAPSHOT"
                | "IDLETOKEN_LOCAL_REQUEST"
                | "IDLETOKEN_LOCAL_REVIEW"
                | "IDLETOKEN_APP_CAPS"
                | "IDLETOKEN_MODEL_COORDINATOR_LOCK"
                | "IDLETOKEN_NESTED_MODEL_LOCKS"
                | "IDLETOKEN_COMPONENT"
                | "IDLETOKEN_PROFILE"
                | "IDLETOKEN_DISTRIBUTION_OFFLINE"
                | "IDLETOKEN_PLAN_CACHE"
                | "IDLETOKEN_LOCAL_TRIAL"
                | "HF_HUB_OFFLINE"
        )
    }) {
        return Err("LOCAL_CONFIG".into());
    }
    Ok(())
}

#[test]
fn local_admission_accepts_only_the_host_generated_lease_and_capability_options() {
    let mut slot = Slot::starting(
        vec!["--api-bind".into(), "127.0.0.1:8000".into()],
        [
            "IDLETOKEN_APP_CAPS",
            "IDLETOKEN_MODEL_COORDINATOR_LOCK",
            "IDLETOKEN_NESTED_MODEL_LOCKS",
            "IDLETOKEN_LOCAL_REVIEW",
        ]
        .map(|key| (key.into(), "host".into()))
        .into(),
        1,
    );
    assert!(restrict(&LaunchPolicy, "coordinator", &mut slot).is_ok());
    for forbidden in [
        "IDLETOKEN_COORDINATOR_LOCK",
        "IDLETOKEN_APP_EXIT_RECEIPT",
        "PYTHONPATH",
        "LD_PRELOAD",
        "HTTPS_PROXY",
    ] {
        slot.env.push((forbidden.into(), "unexpected".into()));
        assert!(restrict(&LaunchPolicy, "coordinator", &mut slot).is_err());
        slot.env.pop();
    }
}

fn emit_status(app: &AppHandle) {
    let status = engine_status(app.state::<Engine>());
    let _ = app.emit("engine:status", status);
}

fn resource_endpoint(slot: &Slot) -> Option<(u16, &'static str)> {
    let port = slot.args.windows(2).find(|a| a[0] == "--engine-port")?[1]
        .parse()
        .ok()?;
    Some((port, "/props"))
}

fn command_for(app: &AppHandle, _: &str) -> Result<Command, String> {
    app.shell()
        .sidecar("idletoken-coord")
        .map_err(|e| e.to_string())
}

fn configure_environment(command: Command, _: &Slot) -> Command {
    command
}
fn observe_line(_: &AppHandle, _: &str, _: u64, _: &str) {}
fn before_stop(role: &str, child: &mut CommandChild) -> Option<Duration> {
    if role != "coordinator" {
        return None;
    }
    child.write(b"service-stop-v1\n").ok()?;
    Some(Duration::from_secs(8))
}
async fn retry_auxiliary(
    _: &AppHandle,
    _: &str,
    _: u64,
    _: Option<i32>,
    _: Option<&SyncSender<()>>,
) -> bool {
    false
}

pub fn stop_engine(app: &AppHandle) -> Result<(), String> {
    stop_all(app)
}
