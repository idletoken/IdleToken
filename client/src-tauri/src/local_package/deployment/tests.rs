use super::*;
use serde_json::json;
use std::net::TcpListener;
mod disk_faults;

fn request() -> Value {
    json!({
        "modelId": null, "quant": null, "ctxTokens": 32768, "apiPort": 8000,
        "apiToken": "never-serialize-this-test-token", "modelDir": std::env::temp_dir(),
        "maxVramMb": 0, "maxRamMb": 0, "maxDecode": 0, "requiredFeatures": [],
        "origins": FIELDS.iter().map(|s| (s.to_string(), "auto")).collect::<HashMap<_,_>>()
    })
}

fn intent() -> Intent {
    serde_json::from_value::<Intent>(request())
        .unwrap()
        .checked()
        .unwrap()
}

fn pin() -> ServicePin {
    ServicePin {
        package_key: "fixture-a".into(),
        model_id: "qwen4-35b-a3b".into(),
        quant: "Q4".into(),
        ctx_tokens: 409600,
        api_port: 6724,
        auth_required: true,
    }
}

#[test]
fn the_same_job_port_and_pid_cannot_authorize_an_old_attempt() {
    let mut controller = Controller::default();
    let job = controller.start().unwrap().unwrap();
    let instance = ServiceInstance {
        job_id: job.id,
        attempt_id: 1,
        pid: 49,
    };
    assert!(!instance.matches(&controller));
    controller
        .update(&job, 0, |r| {
            r.pin = Some(pin());
            r.pid = Some(49);
            r.attempt_id = 1;
            r.phase = Phase::Ready;
        })
        .unwrap();
    assert!(instance.matches(&controller));
    assert!(!ServiceInstance {
        pid: 50,
        ..instance
    }
    .matches(&controller));
    assert!(!ServiceInstance {
        job_id: job.id + 1,
        ..instance
    }
    .matches(&controller));
    controller.update(&job, 1, |r| r.attempt_id = 2).unwrap();
    assert!(!instance.matches(&controller));
    let next = ServiceInstance {
        attempt_id: 2,
        ..instance
    };
    assert!(next.matches(&controller));
    job.cancel.store(true, Ordering::Release);
    assert!(!next.matches(&controller));
    assert!(serde_json::from_value::<ServiceInstance>(json!({"jobId":job.id,"pid":49})).is_err());
}

#[test]
fn no_size_threshold_or_secondary_consent_in_the_host() {
    for n in [9_999_999_999, 10_000_000_000, 10_000_000_001] {
        let mut state = Controller::default();
        let mut budget = execution::Budget::default();
        assert!(state.start().unwrap().is_some());
        assert!(budget.admit("winner", false, "weights", n));
        assert!(budget.transfer("weights", n).is_ok());
        assert!(!budget.admit("unrelated", false, "unrelated", n));
        assert!(budget.admit("same", false, "weights", n));
        assert!(budget.admit("cached", false, "other", 0));
    }
}

#[test]
fn untrusted_selection_and_partial_intent_do_not_deserialize_as_authority() {
    for key in [
        "selection",
        "url",
        "packageKey",
        "allowExternal",
        "path",
        "build",
        "trusted",
    ] {
        let mut request = request();
        request[key] = "untrusted".into();
        assert!(serde_json::from_value::<Intent>(request).is_err());
    }
    for (key, value) in [
        ("apiPort", json!(0)),
        ("ctxTokens", json!(400000)),
        ("modelDir", json!("../outside")),
        ("requiredFeatures", json!(["../bad"])),
        ("apiToken", json!("a\r\nb")),
        ("maxVramMb", json!(u64::MAX)),
        ("maxRamMb", json!(u64::MAX)),
    ] {
        let mut r = request();
        r[key] = value;
        assert!(serde_json::from_value::<Intent>(r)
            .unwrap()
            .checked()
            .is_err());
    }
    for key in ["modelId", "quant"] {
        let mut input = intent();
        input.origins.insert(key.into(), "legacy-preserved".into());
        assert!(input.checked().is_err());
    }
}

#[test]
fn double_click_supersedes_only_previews_and_stale_callbacks_cannot_attach() {
    let mut state = Controller::default();
    let (preview, _) = state.preview().unwrap();
    let job = state.start().unwrap().unwrap();
    assert!(preview.load(Ordering::Acquire));
    assert!(state.start().unwrap().is_none());
    assert!(state.preview().is_err());
    state.update(&job, 0, |r| r.attempt_id = 1).unwrap();
    state.update(&job, 1, |r| r.attempt_id = 2).unwrap();
    assert!(state.update(&job, 1, |r| r.phase = Phase::Ready).is_err());
    let before = state.report.revision;
    assert_eq!(state.cancel(job.id + 1, true).revision, before);
    assert!(job.check().is_ok());
    state.cancel(job.id, false);
    state.finish(job.id, None);
    assert_eq!(state.report.phase, Phase::Cancelled);
    let next = state.start().unwrap().unwrap();
    assert!(next.id > job.id);
    state.finish(job.id, Some("TRIAL_FAILED"));
    assert_eq!(state.report.phase, Phase::Selecting);
    assert!(state.update(&job, 2, |r| r.phase = Phase::Ready).is_err());
}

#[test]
fn cancellation_wins_at_all_io_and_launch_boundaries() {
    for phase in [
        Phase::Selecting,
        Phase::Preparing,
        Phase::Checking,
        Phase::Downloading,
        Phase::Verifying,
        Phase::Starting,
        Phase::Validating,
        Phase::Ready,
    ] {
        let mut state = Controller::default();
        let job = state.start().unwrap().unwrap();
        state
            .update(&job, 0, |r| {
                r.phase = phase;
                r.pin = Some(pin());
            })
            .unwrap();
        let previous = state.report.revision;
        let cancel = state.cancel(job.id, false);
        assert!(cancel.revision > previous);
        assert!(job.check().is_err());
        assert!(state.start().unwrap().is_none());
        assert!(state.update(&job, 0, |r| r.phase = Phase::Ready).is_err());
        state.finish(job.id, Some("TRIAL_FAILED"));
        assert_eq!(
            state.report.phase,
            if phase == Phase::Ready {
                Phase::Idle
            } else {
                Phase::Cancelled
            }
        );
        assert!(state.report.pin.is_none());
        assert!(state.report.error.is_none());
    }
}

#[test]
fn only_a_user_stop_of_the_published_generation_can_confirm_a_restart() {
    for (phase, stop, closing, withdrawn, expected) in [
        (Phase::Ready, true, false, false, Some(15)),
        (Phase::Validating, true, false, false, None),
        (Phase::Selecting, true, false, false, None),
        (Phase::Ready, false, false, false, None),
        (Phase::Ready, true, true, false, None),
        (Phase::Ready, true, false, true, None),
    ] {
        let mut c = Controller::default();
        let job = c.start().unwrap().unwrap();
        c.ready_generation = Some(15);
        c.report.phase = phase;
        c.closing = closing;
        job.cancel.store(withdrawn, Ordering::Release);
        c.cancel(job.id + 1, true);
        assert_eq!(c.requested_stop, None);
        c.cancel(job.id, stop);
        assert_eq!(c.requested_stop, expected);
        c.awaiting_reap(job.id);
        assert_eq!(c.requested_stop, None);
        c.finish(job.id, None);
        assert!(c.ready_generation.is_none());
    }
}

#[test]
fn stop_keeps_lifetime_reserved_until_reap_and_fails_loudly_on_unknown_exit() {
    let mut state = Controller::default();
    let job = state.start().unwrap().unwrap();
    assert_eq!(state.cancel(job.id, true).phase, Phase::Stopping);
    assert!(state.start().unwrap().is_none());
    state.awaiting_reap(job.id);
    assert!(state.start().unwrap().is_none());
    assert!(state.preview().is_err());
    assert!(state.job.is_some());
    assert_eq!(state.report.phase, Phase::Stopping);
    assert_eq!(state.report.error, Some("PROCESS_STOP_FAILED"));
    state.finish(job.id, Some("PROCESS_STOP_FAILED"));
    assert_eq!(state.report.phase, Phase::Failed);
    assert_eq!(state.report.error, Some("PROCESS_STOP_FAILED"));
    state.closing = true;
    assert!(state.start().is_err());
}

#[test]
fn a_changed_live_layout_only_allows_one_local_review_per_click() {
    let mut budget = execution::Budget::default();
    assert!(!budget.refresh_layout("TRIAL_FAILED", true, false));
    assert!(!budget.refresh_layout("REVIEW_CHANGED", false, false));
    assert!(!budget.refresh_layout("REVIEW_CHANGED", true, true));
    assert!(budget.refresh_layout("REVIEW_CHANGED", true, false));
    assert!(!budget.refresh_layout("REVIEW_CHANGED", true, false));
    assert!(budget.transfer("same", 0).is_ok());
    assert!(budget.transfer("same", 1).is_err());
    assert!(!execution::record_failure("REVIEW_CHANGED"));
    assert!(!execution::record_failure("PROCESS_STOP_FAILED"));
}

#[test]
fn fixing_storage_issues_can_retry_immediately_without_waiving_a_bad_trial() {
    for code in [
        "DISK_SPACE",
        "DISK_UNAVAILABLE",
        "COMPONENT_DISK_SPACE",
        "WEIGHTS_DISK_SPACE",
        "RESOURCE_SNAPSHOT_CONFLICT",
        "RESOURCE_INSUFFICIENT",
        "RESOURCE_LIMIT_UNSUPPORTED",
        "COMPONENT_DOWNLOAD_FAILED",
        "NETWORK_UNAVAILABLE",
        "[WEIGHTS_DOWNLOAD_INTERRUPTED] disconnected",
        "[WEIGHTS_FILE_CONFLICT] test",
        "DISTRIBUTION_EXPIRED",
        "FILES_CHANGED",
        "WEIGHTS_CHANGED",
        "UPGRADE_DEFERRED",
        "PREVIOUS_FAILURE",
    ] {
        assert!(!execution::record_failure(code));
    }
    for code in [
        "TRIAL_FAILED",
        "CAPABILITY_MISMATCH",
        "WEIGHTS_INVALID",
        "[WEIGHTS_SHA256_MISMATCH] corrupt",
        "CONTEXT_MISMATCH",
        "COMPONENT_HASH_MISMATCH",
        // A definitive component refusal differs from a previously valid
        // layout changing while the GPU is being allocated.
        "COMPONENT_REVIEW",
    ] {
        assert!(execution::record_failure(code));
    }
}

#[test]
fn transient_memory_and_transfer_errors_have_distinct_safe_messages() {
    for (raw, expected) in [
        ("RESOURCE_SNAPSHOT_CONFLICT", "RESOURCE_SNAPSHOT_CONFLICT"),
        ("RESOURCE_INSUFFICIENT", "RESOURCE_INSUFFICIENT"),
        ("RESOURCE_LIMIT_UNSUPPORTED", "RESOURCE_LIMIT"),
        ("CONTEXT_UNSUPPORTED", "CONTEXT_MISMATCH"),
        ("DEVICE_MISMATCH", "UNSUPPORTED_DEVICE"),
        ("PLAN_DIAGNOSTIC", "INCOMPLETE_PLAN"),
        ("PLAN_INVALID", "INCOMPLETE_PLAN"),
        ("MEMORY_PLAN_MISSING", "INCOMPLETE_PLAN"),
        ("NATIVE_PARTIAL_FIT_DSPARK", "INCOMPLETE_PLAN"),
        ("PLANNER_UNAVAILABLE", "PLAN_UNAVAILABLE"),
        ("PLAN_MISMATCH", "COMPONENT_REVIEW"),
        ("MUSE_PLAN_MISMATCH", "COMPONENT_REVIEW"),
        ("DEEPSEEK_PLAN_MISMATCH", "COMPONENT_REVIEW"),
        ("MODEL_MISMATCH", "COMPONENT_REVIEW"),
        ("PRECISION_MISMATCH", "COMPONENT_REVIEW"),
        ("PLAN_INVALID: personal detail", "LOCAL_NOT_READY"),
        (
            "[WEIGHTS_FILE_CONFLICT] private path",
            "WEIGHTS_FILE_CONFLICT",
        ),
        ("[WEIGHTS_SHA256_MISMATCH] digests", "WEIGHTS_INVALID"),
        ("COMPONENT_HASH_MISMATCH", "COMPONENT_HASH_MISMATCH"),
        ("WEIGHTS_CHANGED", "FILES_CHANGED"),
        ("[WEIGHTS_BAD_RANGE] private peer", "WEIGHTS_FAILED"),
        ("untrusted exception", "LOCAL_NOT_READY"),
    ] {
        assert_eq!(safe_error(execution::classify(raw)), expected);
    }
}

#[test]
fn upgrades_cannot_redownload_missing_weights_or_reset_mirror_limits() {
    assert!(execution::check_upgrade_bytes(true, 0).is_ok());
    assert!(execution::check_upgrade_bytes(false, 1).is_ok());
    assert_eq!(
        execution::check_upgrade_bytes(true, 1).unwrap_err(),
        "FILES_CHANGED"
    );
    let mut budget = execution::Budget::default();
    assert!(budget.admit("a", false, "weights", 1));
    assert!(budget.transfer("weights", 1).is_ok());
    budget.refuse_more_weights();
    assert!(!budget.admit("b", false, "weights", 1));
    assert!(!budget.admit("c", true, "weights", 1));
    assert!(budget.transfer("weights", 1).is_err());
    assert!(budget.admit("cached", true, "weights", 0));
    assert!(budget.transfer("weights", 0).is_ok());
}

#[test]
fn a_warm_candidate_can_yield_once_and_survive_failure_of_its_peer() {
    let mut budget = execution::Budget::default();
    assert!(budget.prioritize_history(false));
    assert!(budget.admit("b", false, "w", 0));
    assert!(budget.can_postpone());
    budget.postpone("b");
    assert!(budget.reserved_candidate().is_none());
    assert!(!budget.prioritize_history(false));
    assert!(budget.prioritize_history(true));
    assert!(!budget.can_postpone());
    assert!(!budget.admit("a", false, "w", 1));
    assert!(budget.admit("a", false, "w", 0));
    assert_eq!(budget.reserved_candidate(), Some("b"));
    budget.postpone("a");
    assert!(!budget.admit("a", false, "w", 0));
    assert!(budget.admit("b", false, "w", 0));
    assert!(budget.reserved_candidate().is_none());
    assert!(!budget.admit("c", false, "w", 0));
    assert!(!budget.admit("b", true, "w", 0));
    assert!(budget.admit("stable", true, "w", 0));
    assert!(!execution::record_failure("UPGRADE_DEFERRED"));
}

#[test]
fn attempt_and_repair_budgets_are_shared_across_the_job() {
    let mut budget = execution::Budget::default();
    for key in ["a", "b", "c"] {
        assert!(budget.admit(key, false, "w", 0));
        assert!(!budget.admit(key, true, "w", 0));
    }
    assert!(!budget.admit("d", false, "w", 0));
    assert!(budget.admit("a0", true, "w", 0));
    assert!(!budget.admit("a1", true, "w", 0));
    assert!(budget.repair());
    assert!(!budget.repair());
    assert!(budget.transfer("w", 1).is_ok());
    assert!(budget.transfer("other", 0).is_ok());
    assert!(budget.transfer("other", 1).is_err());
}

#[test]
fn background_metadata_is_bounded_across_previews() {
    use std::time::{Duration, Instant};
    let now = Instant::now();
    let mut last = None;
    assert!(planning::claim_metadata(&mut last, now));
    for n in [0, 1, 2, 20, 299] {
        assert!(!planning::claim_metadata(
            &mut last,
            now + Duration::from_secs(n)
        ));
    }
    assert!(planning::claim_metadata(
        &mut last,
        now + Duration::from_secs(300)
    ));
    assert!(!planning::claim_metadata(&mut last, now));
}

#[test]
fn a_changed_device_cannot_expand_or_reuse_old_authority() {
    let mut request = intent();
    request.ctx_tokens = 409600;
    request.max_vram_mb = 11264;
    request.max_ram_mb = 4096;
    request.required_features.push("vision".into());
    for field in [
        "ctxTokens",
        "apiPort",
        "maxRamMb",
        "maxVramMb",
        "requiredFeatures",
    ] {
        request.origins.insert(field.into(), "explicit".into());
    }
    let mut budget = execution::Budget::default();
    assert!(budget.admit("a", false, "w", 123));
    budget.transfer("w", 123).unwrap();
    assert!(budget.repair());
    for field in ["modelId", "quant"] {
        for source in ["explicit", "legacy-preserved"] {
            let mut manual = request.clone();
            manual.origins.insert(field.into(), source.into());
            assert_eq!(
                budget.change_device(&manual, "1", "2").unwrap_err(),
                "DEVICE_CHANGED"
            );
        }
    }
    assert!(budget.change_device(&request, "1", "1").is_err());
    assert!(budget.change_device(&request, "1", "2").is_ok());
    assert!(!budget.repair());
    assert!(!budget.admit("b", false, "new", 124));
    assert!(budget.admit("a", false, "w", 0));
    assert!(!budget.admit("a", false, "w", 0));
    assert!(budget.admit("b", false, "w", 0));
    assert!(!budget.admit("c", false, "w", 0));
    assert!(budget.change_device(&request, "2", "3").is_err());
    assert_eq!(request.required_features, ["vision"]);
    assert_eq!(request.ctx_tokens, 409600);
    assert_eq!((request.max_vram_mb, request.max_ram_mb), (11264, 4096));
    assert_eq!(safe_error("AMBIGUOUS_DEVICE"), "AMBIGUOUS_DEVICE");
}

#[test]
fn successful_port_and_capabilities_are_preserved_for_existing_integrations() {
    let port = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let taken = port.local_addr().unwrap().port();
    let mut auto = intent();
    auto.api_port = taken;
    planning::choose_port(&mut auto).unwrap();
    assert_ne!(auto.api_port, taken);
    let history = distribution::History {
        last_model: Some("qwen4-35b-a3b".into()),
        last_port: Some(taken),
        last_features: vec!["tools".into()],
        integrated: true,
        ..Default::default()
    };
    auto.preserve_service(&history).unwrap();
    assert_eq!(auto.model_id, history.last_model);
    assert_eq!(auto.required_features, history.last_features);
    assert_eq!(auto.api_port, taken);
    assert_eq!(planning::choose_port(&mut auto).unwrap_err(), "PORT_IN_USE");
    assert_eq!(port.local_addr().unwrap().port(), taken);
    let mut manual = intent();
    manual.model_id = Some("muse-glimmer-1.5-30b".into());
    manual.origins.insert("apiPort".into(), "explicit".into());
    manual.preserve_service(&history).unwrap();
    assert_eq!(manual.api_port, 8000);
    assert!(manual.required_features.is_empty());
    assert_eq!(manual.model_id.as_deref(), Some("muse-glimmer-1.5-30b"));
}

#[test]
fn existing_application_combines_learned_features_with_user_requirements() {
    let history = distribution::History {
        last_model: Some("qwen4-35b-a3b".into()),
        last_port: Some(8000),
        last_features: vec!["tools".into(), "vision".into()],
        last_requested_features: Some(vec!["tools".into()]),
        integrated: true,
        ..Default::default()
    };
    for origin in ["explicit", "legacy-preserved"] {
        let mut user = intent();
        user.origins
            .insert("requiredFeatures".into(), origin.into());
        user.required_features = vec!["tools".into()];
        let mut first = user.clone();
        first.preserve_service(&history).unwrap();
        assert_eq!(first.required_features, ["tools", "vision"]);
        assert_eq!(first.model_id, history.last_model);
        user.required_features.clear();
        user.preserve_service(&history).unwrap();
        assert_eq!(user.required_features, ["vision"]);
    }
    let mut new_address = intent();
    new_address
        .origins
        .insert("apiPort".into(), "explicit".into());
    new_address.api_port = 8089;
    new_address.preserve_service(&history).unwrap();
    assert!(new_address.required_features.is_empty());
}

#[test]
fn resource_percentages_are_recomputed_on_the_current_physical_pools() {
    let unified = json!({"unified_memory":true,"vram_total":32_u64<<30,"ram_total":32_u64<<30});
    let discrete = json!({"unified_memory":false,"vram_total":10_u64<<30,"ram_total":16_u64<<30});
    let cpu = json!({"unified_memory":false,"vram_total":0,"ram_total":16_u64<<30,
        "inventory":{"devices":[{"kind":"cpu"}]}});
    for (preset, single, vram, ram) in [
        ("balanced", 24576, 7680, 12288),
        ("conservative", 16384, 5120, 8192),
    ] {
        let mut raw = request();
        raw["resourcePreset"] = preset.into();
        let mut user = serde_json::from_value::<Intent>(raw.clone())
            .unwrap()
            .checked()
            .unwrap();
        assert!(user.resolve_limits(&unified).unwrap());
        assert_eq!((user.max_vram_mb, user.max_ram_mb), (single, single));
        assert!(user.resolve_limits(&discrete).unwrap());
        assert_eq!((user.max_vram_mb, user.max_ram_mb), (vram, ram));
        assert!(user.resolve_limits(&cpu).unwrap());
        assert_eq!((user.max_vram_mb, user.max_ram_mb), (0, ram));
        for field in ["vram_total", "ram_total"] {
            for n in [0, 1, u64::MAX] {
                let mut unknown = unified.clone();
                unknown[field] = n.into();
                assert_eq!(user.resolve_limits(&unknown).unwrap_err(), "RESOURCE_LIMIT");
            }
        }
        let mut unknown = cpu.clone();
        unknown["inventory"]["devices"][0]["kind"] = "discrete".into();
        assert!(user.resolve_limits(&unknown).is_err());
        raw["maxRamMb"] = json!(2048);
        assert!(serde_json::from_value::<Intent>(raw)
            .unwrap()
            .checked()
            .is_err());
    }
    let mut raw = request();
    raw["resourcePreset"] = "unknown".into();
    assert!(serde_json::from_value::<Intent>(raw).is_err());
}

#[test]
fn one_memory_pool_also_caps_a_cpu_only_candidate() {
    for (gpu, ram, common) in [
        (0, 0, 0),
        (64, 0, 64),
        (0, 96, 96),
        (32, 64, 32),
        (64, 32, 32),
    ] {
        let mut input = intent();
        input.max_vram_mb = gpu;
        input.max_ram_mb = ram;
        assert!(!input.apply_memory_pool(&json!({"unified_memory":false})));
        assert_eq!((input.max_vram_mb, input.max_ram_mb), (gpu, ram));
        assert_eq!(
            input.apply_memory_pool(&json!({"unified_memory":true})),
            gpu != ram
        );
        assert_eq!((input.max_vram_mb, input.max_ram_mb), (common, common));
        assert!(!input.apply_memory_pool(&json!({"unified_memory":true})));
    }
}

#[test]
fn lost_credentials_never_turn_off_auth_implicitly() {
    for integrated in [false, true] {
        let history = distribution::History {
            last_auth_required: Some(true),
            integrated,
            ..Default::default()
        };
        let mut old = intent();
        old.api_token.clear();
        for origin in ["auto", "legacy-preserved"] {
            old.origins.insert("apiToken".into(), origin.into());
            assert_eq!(
                old.preserve_service(&history).unwrap_err(),
                "API_TOKEN_REQUIRED"
            );
        }
        old.api_token = "test-only".into();
        old.preserve_service(&history).unwrap();
        old.api_token.clear();
        old.origins.insert("apiToken".into(), "explicit".into());
        old.preserve_service(&history).unwrap();
    }
}

#[test]
fn peaks_account_for_independent_volumes_and_free_space_at_expansion() {
    let mut c = components::Status {
        ready: false,
        remaining: 4,
        restart: 7,
        required_bytes: 34,
        installed_bytes: 30,
        available: Some(32),
        same_model_volume: Some(true),
        same_temp_volume: Some(false),
    };
    assert_eq!(planning::peak(1, Some(32), &c).unwrap().total(), 2);
    assert_eq!(planning::peak(11, Some(32), &c).unwrap().total(), 9);
    assert!(planning::peak(u64::MAX, Some(32), &c).is_err());
    c.same_model_volume = Some(false);
    assert_eq!(planning::peak(11, Some(5), &c).unwrap().total(), 8);
    let both = planning::peak(11, Some(5), &c).unwrap();
    assert_eq!((both.model, both.data), (6, 2));
    let demand = |required, available, root, with_data| planning::Demand {
        required,
        available: Some(available),
        root,
        with_data: Some(with_data),
    };
    let nested = planning::peaks(
        [
            demand(11, 5, true, false),
            demand(9, 8, false, false),
            demand(14, 32, false, true),
        ],
        &c,
    )
    .unwrap();
    // Data expands on the third drive. Its standalone shortage must not
    // be counted twice or charged to the top-level models folder.
    assert_eq!(nested.total(), 6 + 1 + 12);
    assert_eq!(
        serde_json::to_value(&nested).unwrap(),
        json!({"model":6,"data":0,"mounted":[1,12]})
    );
    assert!(planning::peaks([demand(1, 2, true, true), demand(1, 2, false, true)], &c).is_err());
    assert!(planning::peak(11, None, &c).is_err());
    c.required_bytes = 0;
    c.installed_bytes = 0;
    assert_eq!(planning::peak(0, None, &c).unwrap().total(), 0);
}

#[test]
fn exact_live_instance_required_before_publishing() {
    let nonce = health::instance().unwrap();
    let row = json!({
        "engine":"local","engine_state":"ready","instance_id":nonce,
        "pid":37,"api_port":6724,"model":"qwen4-35b-a3b","quant":"Q4",
        "package_key":"fixture-a","ctx_size":409600,"ctx_now":409600,
        "vision":true, "features":["text","vision","tools"]
    });
    let check = |row: &Value| health::verify(row, 37, &nonce, &pin(), &["vision".into()]);
    check(&row).unwrap();
    assert_eq!(check(&json!({})).unwrap_err(), "PORT_IN_USE");
    for (key, wrong) in [
        ("pid", json!(1)),
        ("api_port", json!(8000)),
        ("instance_id", json!(health::instance().unwrap())),
        ("model", json!("different")),
        ("package_key", json!("fixture-b")),
        ("quant", json!("Q8")),
        ("ctx_size", json!(400000)),
        ("ctx_now", json!(262144)),
        ("engine_state", json!("starting")),
        ("features", json!(["text"])),
        ("vision", json!(false)),
        ("engine", json!("other")),
    ] {
        let mut modified = row.clone();
        modified[key] = wrong;
        let expected = match key {
            "pid" | "api_port" | "instance_id" => "PORT_IN_USE",
            "ctx_size" | "ctx_now" => "CONTEXT_MISMATCH",
            "features" | "vision" => "CAPABILITY_MISMATCH",
            _ => "RUNTIME_MISMATCH",
        };
        assert_eq!(check(&modified).unwrap_err(), expected, "{key}");
    }
}

#[test]
fn status_and_errors_do_not_serialize_secrets_or_underlying_paths() {
    let token = intent().api_token;
    let mut state = Controller::default();
    let job = state.start().unwrap().unwrap();
    state.report.pin = Some(pin());
    let ready = serde_json::to_string(&state.report).unwrap();
    assert!(ready.contains("\"authRequired\":true"));
    assert!(!ready.contains(&token));
    state.finish(job.id, Some(&format!("/folder/model {token}")));
    let failure = serde_json::to_string(&state.report).unwrap();
    assert!(!failure.contains(&token) && !failure.contains("/folder"));
    assert!(failure.contains("LOCAL_NOT_READY"));
}
