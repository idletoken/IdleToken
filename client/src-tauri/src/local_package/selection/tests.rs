//! Hermetic policy fixtures. No application, real device or network access.
use super::*;
use std::sync::atomic::AtomicU64;

const GIB: u64 = 1 << 30;

fn intent() -> Intent {
    Intent {
        model_id: None,
        quant: None,
        ctx_tokens: 32768,
        max_decode: 512,
        api_port: 8000,
        api_token: String::new(),
        model_dir: String::new(),
        resource_preset: Default::default(),
        max_vram_mb: 0,
        max_ram_mb: 0,
        required_features: Vec::new(),
        origins: HashMap::new(),
    }
}

fn device() -> Value {
    json!({
        "os":"linux", "runtime_target":"linux-x64", "gpu_name":"Test device",
        "driver_version":"5.1", "cc_major":12, "cc_minor":0, "hw_status":0,
        "unified_memory":false, "vram_total":24*GIB, "vram_usable":20*GIB,
        "ram_total":64*GIB, "ram_usable":52*GIB, "cpu_count":12,
        "memory_bus_bits":256, "memory_clock_max_mhz":14000,
        "inventory":{"fingerprint":"a".repeat(64), "devices":[
            {"targetId":"accel0","kind":"discrete","memoryPool":"device","usableBytes":20*GIB},
            {"targetId":"cpu0","kind":"cpu","memoryPool":"host","usableBytes":52*GIB}
        ]}
    })
}

fn choice(key: &str, model: &str, order: usize) -> Choice {
    let row = json!({
        "key":key,"status":"estimated","reason":"NATIVE_FITS",
        "gpuBytes":8*GIB,"ramBytes":0,"ssdBytes":0,"tableDiskBytes":0,"expertDiskBytes":0,
        "effectiveQuant":"q4","effectiveContext":32768,"installed":true,
        "buildSha256":digest(json!(["build", key])),
        "configurationSha256":digest(json!(["config", key])),
    });
    let mut c = Choice {
        key: key.into(),
        model_id: model.into(),
        quant: "q4".into(),
        cc: 120,
        plan: row,
        basis: String::new(),
        replacement: false,
        service_contender: false,
        requires_gain: false,
        binding_digest: String::new(),
        family: model.into(),
        weights_digest: digest(json!(["model", model])),
        engine: key.into(),
        assets: vec![format!("{}/{}", "a".repeat(40), digest(json!(model)))],
        tier: Some(16),
        order,
        component: false,
        custom_profile: false,
        reviewed_build: Some(digest(json!(["build", key]))),
        supports_limits: false,
        weight_bytes: 20 * GIB,
        runtime_digest: digest(json!(["runtime", key])),
        device_digest: device_digest(&device()),
        failure_device: None,
        program_digest: digest(json!(["build", key])),
        fixed_builds: Vec::new(),
    };
    c.binding_digest = c.identity(&intent(), &c.plan);
    c
}

fn plan(c: &mut Choice, changes: Value, i: &Intent, d: &Value) {
    for (name, value) in changes.as_object().unwrap() {
        c.plan[name] = value.clone();
    }
    c.device_digest = device_digest(d);
    let mut row = c.plan.take();
    placement::normalize(c, i, d, &mut row).unwrap();
    c.binding_digest = c.identity(i, &row);
    c.plan = row;
}

fn linux_boot(total: u64) -> Value {
    let mut d = device();
    d["ram_total"] = total.into();
    d["gpu_vendor"] = "nvidia".into();
    d["cuda_device_count"] = 1.into();
    d["inventory"] = json!({
        "schema":2, "arch":"x64", "abi":"gnu", "isa":["sse2", "avx2"],
        "fingerprint":digest(json!(["exact-machine",total])),
        "devices":[
            {"targetId":"cpu0","kind":"cpu","api":"cpu","vendor":"generic",
             "architecture":"x64","driver":"","memoryPool":"host",
             "memoryBytes":total,"usableBytes":total/2},
            {"targetId":"cuda0","kind":"discrete","api":"cuda","vendor":"nvidia",
             "architecture":"sm_120","driver":"5.1","memoryPool":"gpu0",
             "memoryBytes":24*GIB,"usableBytes":20*GIB}
        ]
    });
    d
}

fn linux_candidate(total: u64) -> Choice {
    let mut c = choice("a", "model", 0);
    let d = linux_boot(total);
    c.component = true;
    c.failure_device = failure_device(&d, "family");
    c.device_digest = device_digest(&d);
    c.plan["targetId"] = "cpu0".into();
    c.plan["kind"] = "cpu".into();
    c.plan["deviceFingerprint"] = c.device_digest.clone().into();
    c.plan["configurationSha256"] = digest(json!(["config", c.device_digest])).into();
    c.plan["placementSha256"] = digest(json!(["layout", c.device_digest])).into();
    c.plan["gpuBytes"] = Value::Null;
    c.plan["ramBytes"] = GIB.into();
    c.plan["threads"] = 2.into();
    c.binding_digest = c.identity(&intent(), &c.plan);
    c
}

#[test]
fn small_linux_boot_drift_denies_failures_but_cannot_transfer_a_positive_identity() {
    let i = intent();
    let old = linux_candidate(8_323_031_040);
    let next = linux_candidate(8_323_039_232);
    assert_ne!(old.device_digest, next.device_digest);
    assert_ne!(old.binding_digest, next.binding_digest);
    assert_ne!(old.build_contract(&i), next.build_contract(&i));
    let mut history = distribution::History {
        last_good: Some(old.binding_digest.clone()),
        build_contract: Some(old.build_contract(&i)),
        ..Default::default()
    };
    assert!(!next.retains_if(&i, &history, true));
    history.failed.insert(old.binding_digest.clone());
    assert!(old.failed(&i, &history));
    assert!(!next.failed(&i, &history)); // old failure without a supplemental scope
    history.failed_scopes.push(old.failure_scope(&i).unwrap());
    assert!(next.failed(&i, &history));
    assert!(!linux_candidate(8_323_031_040 + 69_632).failed(&i, &history));
    let mut same = old.clone();
    same.binding_digest = digest(json!("different-exact-binding"));
    assert!(!same.failed(&i, &history));

    for mutate in [
        (|p: &mut Intent| p.api_port += 1) as fn(&mut Intent),
        |p| p.api_token = "test-only".into(),
        |p| p.ctx_tokens *= 2,
        |p| p.max_ram_mb = 8192,
        |p| p.max_vram_mb = 4096,
        |p| p.max_decode += 1,
        |p| p.required_features.push("tools".into()),
    ] {
        let mut request = intent();
        mutate(&mut request);
        assert!(!next.failed(&request, &history));
    }
    for mutate in [
        (|c: &mut Choice| c.key = "replacement".into()) as fn(&mut Choice),
        |c| c.model_id = "replacement".into(),
        |c| c.quant = "q5".into(),
        |c| c.program_digest = "d".repeat(64),
        |c| c.runtime_digest = "b".repeat(64),
        |c| c.weights_digest = "c".repeat(64),
        |c| c.plan["threads"] = 1.into(),
        |c| c.plan["targetId"] = "cpu1".into(),
        |c| c.plan["effectiveParameters"] = json!({"revision":2}),
        |c| c.plan["ramBytes"] = (GIB + 4096).into(),
        |c| c.plan["expertDiskBytes"] = 4096.into(),
        |c| c.plan["cpuWork"] = true.into(),
    ] {
        let mut c = next.clone();
        mutate(&mut c);
        assert!(!c.failed(&i, &history));
    }
}

#[test]
fn linux_drift_veto_keeps_cpu_isa_abi_gpu_driver_and_legacy_configuration_exact() {
    let total = 8_323_031_040;
    let mut d = linux_boot(total + 8192);
    let original = failure_device(&linux_boot(total), "family").unwrap().machine;
    d["inventory"]["devices"][1]["usableBytes"] = GIB.into();
    assert_eq!(original, failure_device(&d, "family").unwrap().machine);
    assert_ne!(original, failure_device(&d, "other").unwrap().machine);
    for (path, value) in [
        ("/os", json!("windows")),
        ("/unified_memory", json!(true)),
        ("/inventory/abi", json!("musl")),
        ("/inventory/arch", json!("arm64")),
        ("/inventory/isa/1", json!("avx512f")),
        ("/inventory/devices/0/memoryBytes", json!(total)),
        ("/inventory/devices/1/memoryBytes", json!(23 * GIB)),
        ("/inventory/devices/1/architecture", json!("sm_121")),
        ("/inventory/devices/1/driver", json!("5.2")),
        ("/driver_version", json!("5.2")),
        ("/cpu_count", json!(16)),
        ("/memory_bus_bits", json!(128)),
        ("/memory_clock_max_mhz", json!(15000)),
    ] {
        let mut changed = d.clone();
        *changed.pointer_mut(path).unwrap() = value;
        assert!(!failure_device(&changed, "family").is_some_and(|v| v.machine == original));
    }
    let mut v1 = linux_candidate(total);
    v1.component = false;
    let mut next = linux_candidate(total + 8192);
    next.component = false;
    let veto = v1.failure_scope(&intent()).unwrap();
    assert!(!veto.boot_drift(&next.failure_scope(&intent()).unwrap()));
    next.plan["configurationSha256"] = v1.plan["configurationSha256"].clone();
    assert!(veto.boot_drift(&next.failure_scope(&intent()).unwrap()));
}

impl Choice {
    /// Build a reviewed synthetic row for deployment inventory fault tests
    /// through the same normalizer used by the selector.
    pub(in crate::local_package) fn inventory_fixture(
        key: &str,
        request: &Intent,
        snapshot: &Value,
        fields: Value,
    ) -> Self {
        let mut c = choice(key, key, 0);
        c.engine = "strata".into();
        c.family = "muse".into();
        plan(&mut c, fields, request, snapshot);
        c
    }
}

fn pair() -> Vec<Choice> {
    vec![choice("a", "main", 0), choice("b", "main", 1)]
}

fn workload() -> Value {
    json!({"inputTokens":256,"outputTokens":128,"concurrency":1,"cache":"cold",
        "path":"local-api","corpusSha256":"1".repeat(64)})
}

fn arm(c: &Choice, w: &Value, ms: u32) -> Value {
    json!({
        "source":"research","comparisonId":"paired","measuredAt":"2026-12-31T06:26:00Z",
        "device":c.device_digest,"targetId":c.plan["targetId"], "runtimeSha256":c.runtime_digest,
        "packageId":c.key,"quant":c.quant,"modelId":c.model_id,"assets":c.assets,
        "buildSha256":c.plan["buildSha256"],"configurationSha256":c.plan["configurationSha256"],
        "placementSha256":c.plan["placementSha256"],"ctx":32768,"maxVramMb":0,"maxRamMb":0,
        "workload":w,"samples":5,"stable":true,"failures":0,"e2eP50Ms":ms,
        "e2eP95Ms":ms+10,"ttftP50Ms":5,"uncertaintyMs":1
    })
}

fn comparison(rows: &[Choice]) -> Value {
    let w = workload();
    let records: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(idx, c)| arm(c, &w, if idx == 1 { 50 } else { 100 }))
        .collect();
    json!({"workload":w,"records":records})
}

fn pick(rows: &[Choice], history: &HashMap<String, Facts>, db: &Value) -> Choice {
    rank(&intent(), &device(), rows.to_vec(), history, db)
        .unwrap()
        .choices
        .remove(0)
}

fn history() -> HashMap<String, Facts> {
    HashMap::from([
        (
            "a".into(),
            Facts {
                model_bytes: Some(0),
                component_bytes: Some(0),
                installed: true,
                last_good: true,
                previous_model: true,
                ..Default::default()
            },
        ),
        (
            "b".into(),
            Facts {
                model_bytes: Some(0),
                component_bytes: Some(65536),
                previous_model: true,
                ..Default::default()
            },
        ),
    ])
}

fn legacy_device(target: &str, cc: u32) -> Value {
    let mut d = device();
    d["runtime_target"] = target.into();
    d["cc_major"] = (cc / 10).into();
    d["cc_minor"] = (cc % 10).into();
    let (os, arch) = target.split_once('-').unwrap();
    let metal = os == "macos";
    let unified = arch == "arm64";
    d["unified_memory"] = unified.into();
    if unified {
        d["vram_total"] = d["ram_total"].clone();
        d["vram_usable"] = d["ram_usable"].clone();
    }
    d["os"] = os.into();
    d["gpu_vendor"] = if metal { "apple" } else { "nvidia" }.into();
    d["driver_version"] = if metal { "15.7.3" } else { "590.48" }.into();
    d["inventory"] = json!({
        "schema":2,"fingerprint":"a".repeat(64),"arch":arch,
        "abi":match os { "macos" => "darwin", "windows" => "msvc", _ => "gnu" },
        "isa":if arch == "arm64" { vec!["neon"] } else { vec!["sse2"] },
        "devices":[
            {"targetId":"cpu0","kind":"cpu","api":"cpu","vendor":"generic","driver":"",
                "architecture":arch,"memoryPool":"host","memoryBytes":d["ram_total"],
                "usableBytes":d["ram_usable"]},
            {"targetId":if metal {"metal0"} else {"cuda0"},
                "kind":if unified {"unified"} else {"discrete"},
                "api":if metal {"metal"} else {"cuda"},"vendor":d["gpu_vendor"],
                "driver":d["driver_version"],
                "architecture":if metal {"apple7".to_owned()} else {format!("sm_{cc}")},
                "memoryPool":if unified {"host"} else {"gpu0"},
                "memoryBytes":d["vram_total"],"usableBytes":d["vram_usable"]}
        ]
    });
    d
}

#[test]
fn report_the_constraint_that_excluded_the_last_compatible_profile() {
    let data = super::super::bundled();
    let target = "macos-arm64";
    let d = legacy_device(target, 0);
    let mut i = intent();
    i.model_id = Some(data.models["muse"].id.clone());
    i.required_features = vec!["vision".into()];
    assert_eq!(
        groups(&data, &i, &d, 0, target, &mut Vec::new()).unwrap_err(),
        "FEATURE_UNAVAILABLE"
    );
    i.ctx_tokens = 4097;
    assert_eq!(
        groups(&data, &i, &d, 0, target, &mut Vec::new()).unwrap_err(),
        "CONTEXT_MISMATCH"
    );
    i.quant = Some("unknown".into());
    assert_eq!(
        groups(&data, &i, &d, 0, target, &mut Vec::new()).unwrap_err(),
        EMPTY
    );
}

#[test]
fn all_four_models_share_a_generation_and_cancel_only_their_own_batch() {
    let data = super::super::bundled();
    let target = super::super::runtime_target();
    let cc = match target.as_str() {
        "macos-arm64" => 0,
        "linux-arm64" => 121,
        "windows-x64" | "linux-x64" => 120,
        _ => return,
    };
    let d = legacy_device(&target, cc);
    let schedule = groups(&data, &intent(), &d, cc, &target, &mut Vec::new()).unwrap();
    assert_eq!(schedule.len(), 4);
    let mut flat = d.clone();
    flat.as_object_mut().unwrap().remove("inventory");
    assert!(groups(&data, &intent(), &flat, cc, &target, &mut Vec::new()).is_err());
    assert!(super::super::legacy_compatible(
        &data.profiles[schedule[0].1[0]],
        cc,
        &flat,
        &target
    ));
    let token = AtomicU64::new(23);
    let cancel = AtomicBool::new(false);
    let mut seen = HashSet::new();
    for (id, indices) in schedule {
        check_generation(&token, 23, &cancel).unwrap();
        assert!(seen.insert(id.clone()));
        assert!(indices
            .iter()
            .all(|idx| data.models[&data.profiles[*idx].family].id == id));
        let mut fixed = intent();
        fixed.model_id = Some(id);
        fixed.quant = Some(data.profiles[indices[0]].quant.clone());
        let mut rejected = Vec::new();
        let selected = groups(&data, &fixed, &d, cc, &target, &mut rejected).unwrap();
        assert_eq!(rejected.len() + selected[0].1.len(), data.profiles.len());
        assert!(rejected
            .iter()
            .any(|(_, reason)| reason == "INTENT_MISMATCH"));
        assert_eq!(selected.len(), 1);
        assert!(selected[0]
            .1
            .iter()
            .all(|&idx| data.profiles[idx].quant == fixed.quant.as_deref().unwrap()));
    }
    cancel.store(true, Ordering::Release);
    assert_eq!(
        check_generation(&token, 23, &cancel).unwrap_err(),
        "SELECTION_CANCELLED"
    );
    assert_eq!(token.load(Ordering::Acquire), 24);
    assert!(check_generation(&token, 23, &cancel).is_err());
    assert_eq!(token.load(Ordering::Acquire), 24);
    cancel.store(false, Ordering::Release);
    assert_eq!(check_generation(&token, 23, &cancel).unwrap_err(), CHANGED);
}

#[test]
fn revoking_one_profile_preserves_the_other_authorized_plans() {
    let data = super::super::bundled();
    let first = data.profiles[0].key.clone();
    let second = data.profiles[1].key.clone();
    let mut rejected = Vec::new();
    let authorized = allowed_keys(&data, &[0, 1], &mut rejected, |p| {
        if p.key == first {
            Err("DISTRIBUTION_REVOKED".into())
        } else {
            Ok(())
        }
    })
    .unwrap();
    assert_eq!(authorized, BTreeSet::from([second.clone()]));
    assert_eq!(rejected, [(first.clone(), "DISTRIBUTION_REVOKED".into())]);
    rejected.clear();
    let denied = allowed_keys(&data, &[0, 1], &mut rejected, |p| {
        if p.key == second {
            Err("DISTRIBUTION_REVOKED".into())
        } else {
            Err("COMPONENT_UNAVAILABLE".into())
        }
    });
    assert_eq!(denied.unwrap_err(), "DISTRIBUTION_REVOKED");
    assert_eq!(
        rejected,
        [
            (first, "COMPONENT_UNAVAILABLE".into()),
            (second, "DISTRIBUTION_REVOKED".into())
        ]
    );
}

#[test]
fn cancellation_while_a_planner_is_running_drains_it_before_return() {
    tauri::async_runtime::block_on(async {
        let generation = AtomicU64::new(7);
        let cancelled = AtomicBool::new(false);
        let drained = AtomicBool::new(false);
        let current = || check_generation(&generation, 7, &cancelled);
        for n in 0..4 {
            let result = wait_for_group(&generation, 7, &current, async { n }).await;
            assert_eq!(result.unwrap(), n);
        }
        let failure = wait_for_group(&generation, 7, &current, async {
            cancelled.store(true, Ordering::Release);
            for _ in 0..300 {
                if generation.load(Ordering::Acquire) != 7 {
                    drained.store(true, Ordering::Release);
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
            panic!("planner did not receive cancellation");
        })
        .await;
        assert_eq!(failure.unwrap_err(), "SELECTION_CANCELLED");
        assert!(drained.load(Ordering::Acquire));
        assert_eq!(generation.load(Ordering::Acquire), 8);
        generation.store(9, Ordering::Release);
        let stale = wait_for_group(&generation, 7, &current, async {
            panic!("a stale planner must never launch")
        })
        .await;
        assert!(stale.is_err());
        assert_eq!(generation.load(Ordering::Acquire), 9);
    });
}

#[test]
fn weights_are_content_addressed_but_programs_and_receipts_are_distinct() {
    let data = super::super::bundled();
    let original = data.profiles.iter().find(|p| p.files.len() > 1).unwrap();
    let mut sibling = original.clone();
    sibling.key = "future-build".into();
    sibling.files.reverse();
    let (identity, bytes, ordered) = weight_identity(&data, original);
    let (other, size, assets) = weight_identity(&data, &sibling);
    assert_eq!(identity, other);
    assert_eq!(size, bytes);
    assert_ne!(ordered, assets);
    let mut changed = pair();
    assert_eq!(changed[0].weights_digest, changed[1].weights_digest);
    assert_ne!(changed[0].binding_digest, changed[1].binding_digest);
    let saved = changed[0].binding_digest.clone();
    let mut dynamic = device();
    dynamic["ram_usable"] = (25 * GIB).into();
    let mut i = intent();
    i.api_token = "rotated".into();
    i.api_port = 8765;
    plan(&mut changed[0], json!({}), &i, &dynamic);
    assert_eq!(saved, changed[0].binding_digest);
    i.max_ram_mb = 1024;
    plan(&mut changed[0], json!({}), &i, &dynamic);
    assert_ne!(saved, changed[0].binding_digest);
    plan(
        &mut changed[0],
        json!({"placementSha256":"b".repeat(64)}),
        &intent(),
        &dynamic,
    );
    assert_ne!(saved, changed[0].binding_digest);
}

#[test]
fn ambiguous_and_stale_candidates_never_enter_a_transaction() {
    let mut rows = pair();
    let mut d = device();
    d["inventory"]["fingerprint"] = "c".repeat(64).into();
    assert_eq!(
        rank(&intent(), &d, rows.clone(), &HashMap::new(), &Value::Null).unwrap_err(),
        DEVICE
    );
    let other = rows[1].plan.clone();
    assert_eq!(
        recheck(&mut rows[0], &intent(), &device(), other).unwrap_err(),
        CHANGED
    );
    rows[1].key = rows[0].key.clone();
    assert_eq!(
        rank(&intent(), &device(), rows, &HashMap::new(), &Value::Null).unwrap_err(),
        "AMBIGUOUS_PACKAGE"
    );
}

#[test]
fn each_bundled_context_refuses_unenforceable_memory_caps_before_planning() {
    let data = super::super::bundled();
    let profiles = &data.profiles;
    assert_eq!(profiles.len(), 55);
    let expected: BTreeSet<_> = profiles
        .iter()
        .flat_map(|p| p.contexts.iter().map(|&ctx| (p.key.as_str(), ctx)))
        .collect();
    assert_eq!(expected.len(), 414);
    assert_eq!(
        expected.iter().filter(|(_, ctx)| *ctx == 409600).count(),
        42
    );
    let mut exercised = BTreeSet::new();
    for (target, cc) in [
        ("linux-x64", 120),
        ("windows-x64", 70),
        ("macos-arm64", 0),
        ("windows-x64", 86),
        ("linux-x64", 89),
        ("linux-arm64", 121),
    ] {
        let d = legacy_device(target, cc);
        for ctx in [8192, 16384, 32768, 65536, 131072, 262144, 409600, 1048576] {
            let mut i = intent();
            i.ctx_tokens = ctx;
            // A positive output ceiling does not disable an otherwise valid
            // memory plan. Collect only rows the device can actually bind.
            let schedule = groups(&data, &i, &d, cc, target, &mut Vec::new()).unwrap();
            let eligible: Vec<_> = schedule
                .into_iter()
                .flat_map(|(_, indices)| indices)
                .map(|idx| profiles[idx].key.as_str())
                .collect();
            for (vram, ram) in [(8192, 0), (0, 8192), (8192, 8192)] {
                i.max_vram_mb = vram;
                i.max_ram_mb = ram;
                let mut rejected = Vec::new();
                assert_eq!(
                    groups(&data, &i, &d, cc, target, &mut rejected).unwrap_err(),
                    "RESOURCE_LIMIT_UNSUPPORTED",
                    "{target} {cc} {ctx}"
                );
                let reasons: HashMap<_, _> = rejected.into_iter().collect();
                for &key in &eligible {
                    assert_eq!(reasons[key], "RESOURCE_LIMIT_UNSUPPORTED", "{key} {ctx}");
                    exercised.insert((key, ctx));
                }
            }
        }
    }
    assert_eq!(exercised, expected);
}

#[test]
fn an_enforcing_backend_must_acknowledge_both_caps_and_fit_live_pools() {
    let mut i = intent();
    i.max_vram_mb = 8192;
    i.max_ram_mb = 4096;
    let d = device();
    let mut c = choice("v2", "manual", 0);
    c.component = true;
    c.supports_limits = true;
    plan(
        &mut c,
        json!({
            "targetId":"accel0", "kind":"discrete", "threads":2,
            "deviceFingerprint":d["inventory"]["fingerprint"],
            "gpuBytes":8*GIB, "ramBytes":4*GIB, "limitsEnforced":true,
            "maxVramMb":i.max_vram_mb, "maxRamMb":i.max_ram_mb,
        }),
        &i,
        &d,
    );
    let decision = rank(&i, &d, vec![c], &HashMap::new(), &Value::Null).unwrap();
    let c = &decision.choices[0];
    for full in [false, true] {
        assert!(runnable(c, &i, &d, full).is_ok());
        let mut stale = d.clone();
        stale["inventory"]["devices"][0]["usableBytes"] = (8 * GIB - 1).into();
        assert_eq!(
            runnable(c, &i, &stale, full).unwrap_err(),
            "RESOURCE_SNAPSHOT_CONFLICT"
        );
        let mut stale = d.clone();
        stale["ram_usable"] = (4 * GIB - 1).into();
        assert_eq!(
            runnable(c, &i, &stale, full).unwrap_err(),
            "RESOURCE_SNAPSHOT_CONFLICT"
        );
        for (patch, code) in [
            (json!({"gpuBytes":8*GIB+1}), "RESOURCE_LIMIT"),
            (json!({"ramBytes":4*GIB+1}), "RESOURCE_LIMIT"),
            (json!({"maxVramMb":8191}), "RESOURCE_LIMIT_UNSUPPORTED"),
            (json!({"maxRamMb":4097}), "RESOURCE_LIMIT_UNSUPPORTED"),
            (
                json!({"limitsEnforced":false}),
                "RESOURCE_LIMIT_UNSUPPORTED",
            ),
        ] {
            let mut invalid = c.clone();
            plan(&mut invalid, patch, &i, &d);
            assert_eq!(runnable(&invalid, &i, &d, full).unwrap_err(), code);
        }
    }
}

#[test]
fn hard_limits_are_not_inferred_from_a_small_estimate() {
    let d = device();
    let mut i = intent();
    i.max_vram_mb = 8192;
    let mut c = choice("a", "manual", 0);
    plan(&mut c, json!({"limitsEnforced":true}), &i, &d);
    assert_eq!(
        runnable(&c, &i, &d, true).unwrap_err(),
        "RESOURCE_LIMIT_UNSUPPORTED"
    );
    c.supports_limits = true;
    assert_eq!(
        runnable(&c, &i, &d, false).unwrap_err(),
        "RESOURCE_LIMIT_UNSUPPORTED"
    );
    plan(&mut c, json!({"maxRamMb":0,"maxVramMb":8193}), &i, &d);
    assert_eq!(
        runnable(&c, &i, &d, false).unwrap_err(),
        "RESOURCE_LIMIT_UNSUPPORTED"
    );
    plan(&mut c, json!({"maxVramMb":8192}), &i, &d);
    assert!(runnable(&c, &i, &d, true).is_ok());
    plan(&mut c, json!({"gpuBytes":8*GIB+1}), &i, &d);
    assert_eq!(runnable(&c, &i, &d, false).unwrap_err(), "RESOURCE_LIMIT");
    let mut other = choice("b", "manual", 1);
    plan(
        &mut other,
        json!({"status":"unknown","gpuBytes":9*GIB}),
        &i,
        &d,
    );
    assert_eq!(other.plan["status"], "unknown");
    assert!(runnable(&other, &i, &d, false).is_err());
}

#[test]
fn exact_window_quant_and_required_feature_are_not_relaxed() {
    let (mut i, d) = (intent(), device());
    i.ctx_tokens = 409600;
    i.quant = Some("q4".into());
    i.model_id = Some("manual".into());
    i.required_features = vec!["vision".into()];
    let mut c = choice("exact", "manual", 0);
    plan(
        &mut c,
        json!({"effectiveContext":409600,"vision":true}),
        &i,
        &d,
    );
    assert!(runnable(&c, &i, &d, true).is_ok());
    for (change, reason) in [
        (json!({"effectiveContext":262144}), "CONTEXT_MISMATCH"),
        (json!({"effectiveQuant":"q3"}), "PRECISION_MISMATCH"),
        (json!({"vision":false}), "FEATURE_UNAVAILABLE"),
        (
            json!({"vision":false,"features":["vision"]}),
            "FEATURE_UNAVAILABLE",
        ),
    ] {
        let mut bad = c.clone();
        plan(&mut bad, change, &i, &d);
        assert_eq!(runnable(&bad, &i, &d, true).unwrap_err(), reason);
    }
    let other = choice("other", "other", 1);
    let decision = rank(&i, &d, vec![c, other], &HashMap::new(), &Value::Null).unwrap();
    assert_eq!(decision.choices.len(), 1);
    assert_eq!(decision.rejected[0].1, "INTENT_MISMATCH");
}

#[test]
fn choosing_a_new_model_preserves_explicit_constraints_without_requiring_an_upgrade() {
    let (mut i, d) = (intent(), device());
    i.model_id = Some("new".into());
    i.quant = Some("q4".into());
    i.ctx_tokens = 409600;
    i.api_port = 8123;
    i.required_features = vec!["tools".into()];
    i.max_vram_mb = 8192;
    i.max_ram_mb = 2048;
    for field in [
        "modelId",
        "quant",
        "ctxTokens",
        "requiredFeatures",
        "maxVramMb",
        "maxRamMb",
    ] {
        i.origins.insert(field.into(), "explicit".into());
    }
    i.origins
        .insert("apiPort".into(), "legacy-preserved".into());
    let mut rows = vec![
        choice("a", "old", 0),
        choice("b", "new", 1),
        choice("c", "new", 2),
    ];
    for c in &mut rows[1..] {
        c.component = true;
        c.supports_limits = true;
        plan(
            c,
            json!({
                "targetId":"accel0","kind":"discrete","deviceFingerprint":d["inventory"]["fingerprint"],
                "features":["text","tools"],"effectiveContext":409600,"limitsEnforced":true,
                "maxVramMb":8192,"maxRamMb":2048
            }),
            &i,
            &d,
        );
    }
    let mut db = comparison(&rows[1..]);
    for record in db["records"].as_array_mut().unwrap() {
        record["ctx"] = i.ctx_tokens.into();
        record["maxVramMb"] = i.max_vram_mb.into();
        record["maxRamMb"] = i.max_ram_mb.into();
        record["requiredFeatures"] = json!(["tools"]);
    }
    let mut facts = history();
    facts.remove("b");
    let decision = rank(&i, &d, rows.clone(), &facts, &db).unwrap();
    assert_eq!(decision.rejected, [("a".into(), "INTENT_MISMATCH".into())]);
    let selected = &decision.choices[0];
    assert_eq!(selected.key, "c");
    assert!(selected.basis.starts_with("measured:"));
    assert!(!selected.requires_gain);
    assert!(runnable(selected, &i, &d, true).is_ok());
    assert_eq!(i.api_port, 8123);
    for delta in [
        json!({"features":["text"]}),
        json!({"effectiveQuant":"q3"}),
        json!({"effectiveContext":32768}),
        json!({"ramBytes":2*GIB+1}),
        json!({"gpuBytes":8*GIB+1}),
    ] {
        let mut alternatives = rows.clone();
        plan(&mut alternatives[2], delta, &i, &d);
        let decision = rank(&i, &d, alternatives, &facts, &db).unwrap();
        assert_eq!(decision.choices.len(), 1);
        assert_eq!(decision.choices[0].key, "b");
    }
}

#[test]
fn ambiguous_cuda_is_explained_without_rejecting_an_independent_cpu_plan() {
    let data = super::super::bundled();
    let mut d = device();
    d["cuda_device_count"] = 2.into();
    d["hw_status"] = 5.into();
    for k in ["cc_major", "cc_minor", "vram_total", "vram_usable"] {
        d[k] = 0.into();
    }
    d["inventory"]["devices"] = json!([d["inventory"]["devices"][1]]);
    let mut i = intent();
    for model in [None, Some(data.models["qwen"].id.clone())] {
        i.model_id = model;
        let mut rejected = Vec::new();
        assert_eq!(
            groups(&data, &i, &d, 0, "linux-x64", &mut rejected).unwrap_err(),
            "AMBIGUOUS_DEVICE"
        );
        assert_eq!(rejected.len(), data.profiles.len());
        assert!(rejected
            .iter()
            .all(|(_, reason)| reason == "AMBIGUOUS_DEVICE"));
        let mut c = choice("cpu", &data.models["qwen"].id, 0);
        c.component = true;
        c.cc = 0;
        plan(
            &mut c,
            json!({
                "targetId":"cpu0","kind":"cpu","deviceFingerprint":d["inventory"]["fingerprint"],
                "gpuBytes":null,"ramBytes":8*GIB,"features":["text"]
            }),
            &i,
            &d,
        );
        let decision = rank(&i, &d, vec![c], &HashMap::new(), &Value::Null).unwrap();
        assert_eq!(decision.choices.len(), 1);
        assert!(runnable(&decision.choices[0], &i, &d, true).is_ok());
    }
}

#[test]
fn per_profile_hardware_diagnostics_match_the_final_device_reason() {
    let data = super::super::bundled();
    for (os, api) in [("linux", "cuda"), ("macos", "metal")] {
        let mut d = device();
        d["os"] = os.into();
        d["hw_status"] = 3.into();
        d["inventory"]["devices"] = json!([{"api":api}]);
        for reason in ["DRIVER_TOO_OLD", "AMBIGUOUS_DEVICE"] {
            let mut rejected = Vec::new();
            assert_eq!(
                groups(
                    &data,
                    &intent(),
                    &d,
                    0,
                    if os == "macos" {
                        "macos-arm64"
                    } else {
                        "linux-x64"
                    },
                    &mut rejected
                )
                .unwrap_err(),
                reason
            );
            assert_eq!(rejected.len(), data.profiles.len());
            assert!(rejected.iter().all(|(_, why)| why == reason));
            d["inventory"]["devices"]
                .as_array_mut()
                .unwrap()
                .push(json!({"api":api}));
        }
    }
}

#[test]
fn cpu_does_not_need_cuda_and_unified_memory_is_counted_once() {
    let (mut d, mut i) = (device(), intent());
    d["hw_status"] = 2.into();
    d["vram_usable"] = 0.into();
    i.max_ram_mb = 16384;
    let mut c = choice("cpu", "single", 0);
    c.supports_limits = true;
    plan(
        &mut c,
        json!({"targetId":"cpu0","kind":"cpu","deviceFingerprint":d["inventory"]["fingerprint"],
        "gpuBytes":null,"ramBytes":16*GIB,"limitsEnforced":true,
        "maxVramMb":i.max_vram_mb,"maxRamMb":i.max_ram_mb}),
        &i,
        &d,
    );
    assert!(runnable(&c, &i, &d, true).is_ok());
    plan(&mut c, json!({"ramBytes":16*GIB+1}), &i, &d);
    assert_eq!(c.plan["reason"], "RESOURCE_LIMIT");
    let mut unified = choice("um", "single", 0);
    unified.supports_limits = true;
    d["unified_memory"] = true.into();
    d["ram_usable"] = (16 * GIB).into();
    plan(
        &mut unified,
        json!({"gpuBytes":16*GIB,"ramBytes":null,"limitsEnforced":true,
        "maxVramMb":i.max_vram_mb,"maxRamMb":i.max_ram_mb}),
        &i,
        &d,
    );
    assert!(runnable(&unified, &i, &d, true).is_ok());
    let mut double = unified.plan.clone();
    double["ramBytes"] = 0.into();
    assert!(placement::normalize(&unified, &i, &d, &mut double).is_err());
    plan(&mut unified, json!({"gpuBytes":16*GIB+1}), &i, &d);
    assert_eq!(unified.plan["reason"], "RESOURCE_LIMIT");
}

#[test]
fn a_cpu_plan_on_a_unified_machine_cannot_escape_the_single_pool_cap() {
    let mut d = device();
    d["unified_memory"] = true.into();
    for (vram, ram, expected) in [
        (8192, 0, Some("RESOURCE_LIMIT_UNSUPPORTED")),
        (8192, 16384, Some("RESOURCE_LIMIT_UNSUPPORTED")),
        (0, 8192, None),
        (8192, 8192, None),
        (16384, 8192, None),
        (4096, 0, Some("RESOURCE_LIMIT")),
        (4096, 4096, Some("RESOURCE_LIMIT")),
    ] {
        let mut i = intent();
        i.max_vram_mb = vram;
        i.max_ram_mb = ram;
        let mut c = choice("cpu", "single", 0);
        c.component = true;
        c.supports_limits = true;
        plan(
            &mut c,
            json!({"targetId":"cpu0","kind":"cpu",
            "deviceFingerprint":d["inventory"]["fingerprint"],"threads":2,
            "gpuBytes":null,"ramBytes":8*GIB,"limitsEnforced":true,
            "maxVramMb":vram,"maxRamMb":ram}),
            &i,
            &d,
        );
        for full in [false, true] {
            assert_eq!(runnable(&c, &i, &d, full).err().as_deref(), expected);
        }
    }
}

#[test]
fn missing_memory_never_counts_as_a_plan_or_rebinds_the_selected_build() {
    let (i, d) = (intent(), device());
    let mut c = choice("basalt", "qwen", 0);
    let prior = (c.binding_digest.clone(), c.plan.clone());
    let row = json!({"key":"basalt","cc":120,"installed":true,
        "componentStatus":{"ready":true,"remaining":0},
        "status":"unknown","reason":"MEMORY_PLAN_MISSING",
        "effectiveContext":null,"gpuBytes":null,"ramBytes":null});
    assert!(c.missing_local_memory(&row));
    for _ in 0..2 {
        assert_eq!(
            recheck(&mut c, &i, &d, row.clone()).unwrap_err(),
            "MEMORY_PLAN_MISSING"
        );
        assert_eq!(c.binding_digest, prior.0);
        assert_eq!(c.plan, prior.1);
    }
    for (field, value) in [
        ("key", json!("different")),
        ("cc", json!(89)),
        ("installed", json!(false)),
        ("componentStatus", Value::Null),
        ("componentStatus", json!({"ready":false,"remaining":0})),
        ("componentStatus", json!({"ready":true,"remaining":32})),
        ("status", json!("blocked")),
        ("reason", json!("PLAN_DIAGNOSTIC")),
        ("gpuBytes", json!(0)),
        ("effectiveContext", json!(8192)),
        ("buildSha256", json!("d".repeat(64))),
        ("targetId", json!("other")),
    ] {
        let mut changed = row.clone();
        changed[field] = value;
        assert!(!c.missing_local_memory(&changed), "{field}");
    }
    let mut mismatch = row.clone();
    mismatch["effectiveQuant"] = json!("unrequested");
    assert_eq!(
        recheck(&mut c, &i, &d, mismatch).unwrap_err(),
        "PRECISION_MISMATCH"
    );
    c.component = true;
    assert!(!c.missing_local_memory(&row));
    c.component = false;
    c.custom_profile = true;
    assert!(!c.missing_local_memory(&row));
}

#[test]
fn recheck_propagates_real_refusals_and_preserves_the_pinned_program() {
    let (i, d) = (intent(), device());
    let mut c = choice("strata", "muse", 0);
    plan(
        &mut c,
        json!({"status":"unknown","reason":"COMPONENT_PENDING",
        "effectiveContext":null,"gpuBytes":null,"ramBytes":null}),
        &i,
        &d,
    );
    let initial = c.binding_digest.clone();
    for (status, reason) in [
        ("blocked", "RESOURCE_INSUFFICIENT"),
        ("unknown", "METADATA_UNAVAILABLE"),
    ] {
        let row = json!({"key":"strata","status":status,"reason":reason});
        assert_eq!(recheck(&mut c, &i, &d, row).unwrap_err(), reason);
        assert_eq!(c.binding_digest, initial);
    }
    let mut fit = json!({"key":"strata","status":"unknown","reason":"MUSE_COARSE_FIT",
        "effectiveContext":32768,"installed":true,"buildSha256":"2".repeat(64)});
    assert_eq!(
        recheck(&mut c, &i, &d, fit.clone()).unwrap_err(),
        "COMPONENT_REVIEW"
    );
    fit["buildSha256"] = Value::Null;
    recheck(&mut c, &i, &d, fit).unwrap();
    assert_ne!(c.binding_digest, initial);
    assert_eq!(c.basis, "heuristic:rechecked");
    assert!(runnable(&c, &i, &d, true).is_ok());
    let mut different = c.plan.clone();
    different["buildSha256"] = "2".repeat(64).into();
    assert_eq!(
        recheck(&mut c, &i, &d, different).unwrap_err(),
        "COMPONENT_REVIEW"
    );
}

#[test]
fn only_a_known_partial_fit_can_defer_the_final_check_to_the_loader() {
    let mut c = choice("strata", "muse", 0);
    let (i, d) = (intent(), device());
    plan(
        &mut c,
        json!({"status":"unknown","reason":"MUSE_COARSE_FIT","reference":true}),
        &i,
        &d,
    );
    assert!(runnable(&c, &i, &d, true).is_ok());
    plan(&mut c, json!({"installed":false}), &i, &d);
    assert!(runnable(&c, &i, &d, false).is_ok());
    assert_eq!(
        runnable(&c, &i, &d, true).unwrap_err(),
        "WEIGHTS_INCOMPLETE"
    );
    c.component = true;
    assert!(runnable(&c, &i, &d, false).is_err());
    c.component = false;
    plan(&mut c, json!({"reason":"DEEPSEEK_FIT"}), &i, &d);
    assert!(runnable(&c, &i, &d, false).is_err());
    plan(&mut c, json!({"reason":"PLAN_UNAVAILABLE"}), &i, &d);
    assert!(runnable(&c, &i, &d, false).is_err());
}

#[test]
fn metal_muse_unmeasured_build_needs_the_full_file_review_and_exact_native_context() {
    // Replay only the structure returned by the pinned Metal adapter. This
    // cannot prove a model load or establish a performance comparison.
    let data = super::super::bundled();
    let (order, p) = data
        .profiles
        .iter()
        .enumerate()
        .find(|(_, p)| p.key == "muse-ud-iq2-xxs")
        .unwrap();
    let model = &data.models[&p.family].id;
    let mut i = intent();
    i.model_id = Some(model.clone());
    i.quant = Some(p.quant.clone());
    let mut d = device();
    d["unified_memory"] = true.into();
    d["vram_total"] = (12 * GIB).into();
    d["ram_total"] = (16 * GIB).into();
    d["ram_usable"] = (10 * GIB).into();
    d["vram_usable"] = (9 * GIB).into();
    d["runtime_target"] = "macos-arm64".into();
    d["os"] = "macos".into();
    d["cc_major"] = 0.into();
    d["inventory"]["devices"] = json!([{"targetId":"metal0","kind":"unified",
        "memoryPool":"host","usableBytes":9*GIB}]);
    let mut c = choice(&p.key, model, order);
    c.cc = 0;
    c.family.clone_from(&p.family);
    c.quant.clone_from(&p.quant);
    c.engine.clone_from(&p.engine);
    (c.weights_digest, c.weight_bytes, c.assets) = weight_identity(&data, p);
    c.reviewed_build = None;
    c.plan = json!({
        "key":p.key,"cc":0,"status":"unknown","reason":"MUSE_BUILD_UNMEASURED",
        "gpuBytes":null,"ramBytes":null,"effectiveContext":32768,"vision":false,
        "ssdBytes":null,"tableDiskBytes":null,"expertDiskBytes":null,
        "expertTotalBytes":null,"expertGpuBytes":null,"reference":true,
        "hybrid":false,"diskOffload":false,"installed":false,"prepared":false
    });
    plan(&mut c, json!({}), &i, &d);
    let mut selected = rank(&i, &d, vec![c], &HashMap::new(), &Value::Null)
        .unwrap()
        .choices
        .remove(0);
    assert_eq!(selected.plan["status"], "unknown");
    assert!(!selected.basis.starts_with("measured:"));
    let sparse = selected.plan.clone();
    recheck(&mut selected, &i, &d, sparse.clone()).unwrap();
    assert!(runnable(&selected, &i, &d, false).is_ok());
    assert_eq!(
        runnable(&selected, &i, &d, true).unwrap_err(),
        "WEIGHTS_INCOMPLETE"
    );
    let mut complete = sparse;
    complete["installed"] = true.into();
    recheck(&mut selected, &i, &d, complete.clone()).unwrap();
    assert!(runnable(&selected, &i, &d, true).is_ok());
    assert_eq!(selected.plan["status"], "unknown");
    for (field, value, reason) in [
        ("effectiveContext", json!(16384), "CONTEXT_MISMATCH"),
        ("effectiveQuant", json!("other"), "PRECISION_MISMATCH"),
        ("reason", json!("PLAN_UNAVAILABLE"), "PLAN_UNAVAILABLE"),
    ] {
        let mut changed = complete.clone();
        changed[field] = value;
        assert_eq!(recheck(&mut selected, &i, &d, changed).unwrap_err(), reason);
    }
    i.max_ram_mb = 12288;
    plan(&mut selected, json!({}), &i, &d);
    assert_eq!(
        runnable(&selected, &i, &d, true).unwrap_err(),
        "RESOURCE_LIMIT_UNSUPPORTED"
    );
}

#[test]
fn stable_ties_and_incremental_bytes_do_not_assume_missing_costs_are_zero() {
    let mut rows = pair();
    let mut facts = HashMap::new();
    assert_eq!(pick(&rows, &facts, &Value::Null).key, "a");
    rows.reverse();
    assert_eq!(pick(&rows, &facts, &Value::Null).key, "a");
    facts.insert(
        "b".into(),
        Facts {
            model_bytes: Some(99),
            component_bytes: Some(20),
            ..Default::default()
        },
    );
    assert_eq!(pick(&rows, &facts, &Value::Null).key, "b");
    facts.insert(
        "a".into(),
        Facts {
            model_bytes: Some(20),
            component_bytes: Some(100),
            ..Default::default()
        },
    );
    assert_eq!(pick(&rows, &facts, &Value::Null).key, "b");
    facts.get_mut("a").unwrap().component_bytes = Some(98);
    assert_eq!(pick(&rows, &facts, &Value::Null).key, "a");
}

#[test]
fn distinguish_selector_ffn_table_and_cold_experts() {
    let (i, d) = (intent(), device());
    let mut rows = pair();
    plan(&mut rows[0], json!({"cpuWork":"ffn+selector"}), &i, &d);
    plan(&mut rows[1], json!({"cpuWork":"selector"}), &i, &d);
    assert_eq!(pick(&rows, &HashMap::new(), &Value::Null).key, "b");
    plan(
        &mut rows[0],
        json!({"ssdBytes":1024,"expertDiskBytes":1024}),
        &i,
        &d,
    );
    plan(
        &mut rows[1],
        json!({"ssdBytes":8*GIB,"tableDiskBytes":8*GIB}),
        &i,
        &d,
    );
    let answer = pick(&rows, &HashMap::new(), &Value::Null);
    assert_eq!(answer.key, "b");
    assert_eq!(answer.plan["ssdBytes"], 8 * GIB);
    let mut row = rows[0].plan.clone();
    row["ssdBytes"] = 0.into();
    assert!(placement::normalize(&rows[0], &i, &d, &mut row).is_err());
}

#[test]
fn the_selector_only_returns_fixed_reasons_and_bound_audit_digests() {
    let mut rows = pair();
    let selected = &rows[0];
    let (program, runtime, hardware) = selected.audit_digests();
    assert_eq!(program, selected.plan["buildSha256"]);
    assert_eq!(runtime, digest(json!(["runtime", "a"])));
    assert_eq!(hardware, device()["inventory"]["fingerprint"]);
    for (from, expected) in [
        ("adapter-private-string", INVALID),
        ("RESOURCE_SNAPSHOT_CONFLICT", "RESOURCE_INSUFFICIENT"),
        ("DRIVER_TOO_OLD", "DRIVER_TOO_OLD"),
        ("CONTEXT_UNSUPPORTED", "CONTEXT_MISMATCH"),
    ] {
        rows[1].plan["status"] = "blocked".into();
        rows[1].plan["reason"] = from.into();
        let d = rank(
            &intent(),
            &device(),
            rows.clone(),
            &HashMap::new(),
            &json!({}),
        )
        .unwrap();
        assert_eq!(d.choices.len(), 1);
        assert_eq!(d.rejected, [("b".into(), expected.into())]);
        assert!(d.evidence_rejected.is_empty());
    }
}

#[test]
fn discarded_evidence_cannot_exclude_a_package_or_leak_comparison_inputs() {
    let rows = vec![choice("a", "left", 0), choice("b", "right", 1)];
    let mut db = comparison(&rows);
    let decide = |db: &Value| {
        let result = rank(&intent(), &device(), rows.clone(), &HashMap::new(), db).unwrap();
        assert!(result.rejected.is_empty());
        assert_eq!(result.choices.len(), 2);
        result
    };
    let missing = decide(&db);
    assert_eq!(
        missing.evidence_rejected,
        [
            ("a".into(), "EVIDENCE_QUALITY_MISSING".into()),
            ("b".into(), "EVIDENCE_QUALITY_MISSING".into())
        ]
    );
    for r in db["records"].as_array_mut().unwrap() {
        r["comparisonId"] = "private-test-id".into();
        r["quality"] = json!({"taskSetSha256":"d".repeat(64),"completion":true,
            "tools":true,"format":true,"longInput":true});
    }
    assert!(decide(&db).evidence_rejected.is_empty());
    assert_eq!(decide(&db).choices[0].key, "b");
    for (field, value, reason) in [
        (
            "requiredFeatures",
            json!(["tools"]),
            "EVIDENCE_FEATURE_MISMATCH",
        ),
        ("quality", json!({"tools":false}), "EVIDENCE_QUALITY_FAILED"),
        ("samples", json!(4), "EVIDENCE_INCOMPLETE"),
        ("stable", json!(false), "EVIDENCE_UNSTABLE"),
    ] {
        let mut bad = db.clone();
        bad["records"][1][field] = value;
        let result = decide(&bad);
        assert_eq!(result.choices[0].key, "a", "{field}");
        assert!(result
            .evidence_rejected
            .contains(&("b".into(), reason.into())));
        assert!(result
            .evidence_rejected
            .iter()
            .all(|(k, r)| k == "b" && (r == reason || r == "EVIDENCE_INCOMPLETE")));
    }
    db["records"][1]["quality"]["taskSetSha256"] = "e".repeat(64).into();
    assert_eq!(
        decide(&db).evidence_rejected,
        [
            ("a".into(), "EVIDENCE_QUALITY_MISMATCH".into()),
            ("b".into(), "EVIDENCE_QUALITY_MISMATCH".into())
        ]
    );
}

#[test]
fn measurements_require_every_identity_and_a_complete_stable_comparison() {
    let rows = pair();
    let good = comparison(&rows);
    let top = pick(&rows, &HashMap::new(), &good);
    assert_eq!(top.key, "b");
    assert!(top.basis.starts_with("measured:research:paired"));
    for (field, value) in [
        ("source", json!("production")),
        ("comparisonId", json!("different")),
        ("device", json!("c".repeat(64))),
        ("runtimeTarget", json!("windows-x64")),
        ("buildSha256", rows[0].plan["buildSha256"].clone()),
        (
            "configurationSha256",
            rows[0].plan["configurationSha256"].clone(),
        ),
        ("runtimeSha256", json!(rows[0].runtime_digest)),
        ("assets", json!([])),
        ("placementSha256", json!("b".repeat(64))),
        ("quant", json!("q3")),
        ("ctx", json!(65536)),
        ("maxRamMb", json!(1)),
        ("maxVramMb", json!(2)),
        ("samples", json!(4)),
        ("failures", json!(1)),
        ("stable", json!(false)),
        ("ttftP50Ms", json!(51)),
        ("e2eP50Ms", json!(0)),
        ("e2eP95Ms", json!(49)),
        ("uncertaintyMs", json!(-1)),
        ("measuredAt", json!("not-a-date")),
    ] {
        let mut bad = good.clone();
        bad["records"][1][field] = value;
        let chosen = pick(&rows, &HashMap::new(), &bad);
        assert_eq!(chosen.key, "a", "bad field {field}");
        assert!(!chosen.basis.starts_with("measured:"), "bad field {field}");
    }
    let mut duplicates = good.clone();
    duplicates["records"]
        .as_array_mut()
        .unwrap()
        .push(good["records"][1].clone());
    assert_eq!(pick(&rows, &HashMap::new(), &duplicates).key, "a");
    let mut one = good;
    one["records"].as_array_mut().unwrap().remove(0);
    assert_eq!(pick(&rows, &HashMap::new(), &one).key, "a");
}

#[test]
fn metal_patch_reuses_installed_files_but_needs_new_measurements() {
    let mut d = legacy_device("macos-arm64", 0);
    d["inventory"]["metalBuildKnown"] = true.into();
    let mut rows = pair();
    for c in &mut rows {
        c.cc = 0;
        plan(c, json!({"ramBytes":null}), &intent(), &d);
    }
    let choose = |d: &Value, rows: &[Choice], db: &Value| {
        rank(&intent(), d, rows.to_vec(), &HashMap::new(), db)
            .unwrap()
            .choices
            .remove(0)
    };
    let old = comparison(&rows);
    assert_eq!(choose(&d, &rows, &old).key, "b");
    let before = rows.clone();
    // Same ProductVersion and runtime, different OS build in the C fingerprint.
    d["inventory"]["fingerprint"] = "d".repeat(64).into();
    assert_eq!(
        rank(&intent(), &d, rows.clone(), &HashMap::new(), &old).unwrap_err(),
        DEVICE
    );
    for (c, previous) in rows.iter_mut().zip(&before) {
        plan(c, json!({}), &intent(), &d);
        assert_ne!(c.binding_digest, previous.binding_digest);
        assert_eq!(c.runtime_digest, previous.runtime_digest);
        assert_eq!(c.weights_digest, previous.weights_digest);
        assert_eq!(c.assets, previous.assets);
        assert!(c.plan["installed"] == true);
        assert!(runnable(c, &intent(), &d, true).is_ok());
    }
    assert_eq!(choose(&d, &rows, &old).key, "a");
    let current = comparison(&rows);
    assert_eq!(choose(&d, &rows, &current).key, "b");
    let mut flat = current.clone();
    let legacy = json!([
        d["os"],
        d["gpu_name"],
        d["cc_major"],
        d["cc_minor"],
        d["driver_version"],
        d["unified_memory"],
        d["vram_total"],
        d["ram_total"],
        d["cpu_count"],
        d["memory_bus_bits"],
        d["memory_clock_max_mhz"]
    ])
    .to_string();
    for arm in flat["records"].as_array_mut().unwrap() {
        arm["device"] = legacy.clone().into();
    }
    assert_eq!(choose(&d, &rows, &flat).key, "a");
    for flag in [Value::Null, json!(false), json!("true")] {
        d["inventory"]["metalBuildKnown"] = flag;
        let selected = choose(&d, &rows, &current);
        assert_eq!(selected.key, "a");
        assert!(!selected.basis.starts_with("measured:"));
    }
}

#[test]
fn legacy_evidence_cannot_displace_a_working_service() {
    let rows = pair();
    let good = comparison(&rows);
    let d = device();
    let flat = json!([
        d["os"],
        d["gpu_name"],
        d["cc_major"],
        d["cc_minor"],
        d["driver_version"],
        d["unified_memory"],
        d["vram_total"],
        d["ram_total"],
        d["cpu_count"],
        d["memory_bus_bits"],
        d["memory_clock_max_mhz"]
    ])
    .to_string();
    assert!(pick(&rows, &history(), &good).replacement());
    for index in 0..2 {
        for (legacy, missing_runtime) in [(true, true), (true, false), (false, true)] {
            let mut db = good.clone();
            let arm = &mut db["records"][index];
            if legacy {
                arm["device"] = flat.clone().into();
            }
            if missing_runtime {
                arm.as_object_mut().unwrap().remove("runtimeSha256");
            }
            assert_eq!(pick(&rows, &HashMap::new(), &db).key, "b");
            // An adapter override or signed parameter revision can reuse a
            // built-in program and weight bytes but still changes its contract.
            let mut custom = rows.clone();
            custom[index].custom_profile = true;
            assert_eq!(pick(&custom, &HashMap::new(), &db).key, "a");
            assert_eq!(pick(&custom, &HashMap::new(), &good).key, "b");
            let stable = pick(&rows, &history(), &db);
            assert_eq!(stable.key, "a");
            assert!(!stable.replacement());
        }
    }
}

#[test]
fn more_than_two_engines_compare_together_and_do_not_mix_arms() {
    let mut rows = pair();
    rows.push(choice("c", "main", 2));
    let mut evidence = comparison(&rows);
    evidence["records"][2]["e2eP50Ms"] = 15.into();
    evidence["records"][2]["e2eP95Ms"] = 25.into();
    assert_eq!(pick(&rows, &HashMap::new(), &evidence).key, "c");
    evidence["records"][2]["comparisonId"] = "incomplete".into();
    assert_eq!(pick(&rows, &HashMap::new(), &evidence).key, "a");
    let mut accepted = comparison(&rows);
    for r in accepted["records"].as_array_mut().unwrap() {
        r["source"] = "production".into();
        r["measuredAt"] = "2026-12-28T00:00:00Z".into();
    }
    evidence["records"][2]["comparisonId"] = "paired".into();
    evidence["records"]
        .as_array_mut()
        .unwrap()
        .extend(accepted["records"].as_array().unwrap().iter().cloned());
    let selected = pick(&rows, &HashMap::new(), &evidence);
    assert_eq!(selected.key, "b");
    assert!(selected.basis.starts_with("measured:production:"));
}

#[test]
fn sibling_builds_with_the_same_name_are_distinct_comparison_arms() {
    let mut rows = pair();
    rows.push(choice("c", "main", 2));
    for c in &mut rows[1..] {
        c.component = true;
        c.engine = "sibling".into();
    }
    let incomplete = comparison(&rows[..2]);
    let top = pick(&rows, &HashMap::new(), &incomplete);
    assert_eq!(top.key, "a");
    assert!(!top.basis.starts_with("measured:"));
    assert_eq!(pick(&rows, &HashMap::new(), &comparison(&rows)).key, "b");
}

#[test]
fn partial_timings_require_complete_live_memory_estimates() {
    let (i, d) = (intent(), device());
    let mut rows = pair();
    rows[1].engine = "strata".into();
    rows[1].family = "muse".into();
    plan(
        &mut rows[1],
        json!({"status":"unknown","reason":"MUSE_COARSE_FIT",
        "reference":true,"placementSha256":"e".repeat(64)}),
        &i,
        &d,
    );
    let evidence = comparison(&rows);
    let chosen = pick(&rows, &HashMap::new(), &evidence);
    assert_eq!(chosen.key, "b");
    assert_eq!(chosen.plan["status"], "unknown");
    for delta in [
        json!({"gpuBytes":null}),
        json!({"ramBytes":null}),
        json!({"gpuBytes":20*GIB+1}),
        json!({"ramBytes":52*GIB+1}),
    ] {
        let mut edited = rows.clone();
        plan(&mut edited[1], delta, &i, &d);
        assert_eq!(pick(&edited, &HashMap::new(), &evidence).key, "a");
    }
}

#[test]
fn acquiring_a_planner_does_not_disqualify_a_cold_metadata_candidate() {
    let (i, d) = (intent(), device());
    let mut rows = pair();
    rows[0].engine = "basalt".into();
    rows[0].tier = Some(24);
    plan(
        &mut rows[0],
        json!({"status":"unknown","reason":"COMPONENT_PENDING",
        "gpuBytes":null,"ramBytes":null,"effectiveContext":null,"installed":false}),
        &i,
        &d,
    );
    assert_eq!(pick(&rows, &HashMap::new(), &Value::Null).key, "a");
    plan(
        &mut rows[0],
        json!({"reason":"METADATA_UNAVAILABLE","metadataPending":true}),
        &i,
        &d,
    );
    let winner = pick(&rows, &HashMap::new(), &Value::Null);
    assert_eq!(winner.key, "a");
    assert_eq!(
        runnable(&winner, &i, &d, false).unwrap_err(),
        "METADATA_UNAVAILABLE"
    );
    plan(&mut rows[0], json!({"metadataPending":false}), &i, &d);
    assert_eq!(pick(&rows, &HashMap::new(), &Value::Null).key, "b");
}

#[test]
fn mixed_placements_must_bind_layout_even_for_cpu_selector_and_host_table() {
    for delta in [
        json!({"cpuWork":"selector"}),
        json!({"ramBytes":123,"tableDiskBytes":0}),
        json!({"ssdBytes":2048,"tableDiskBytes":2048}),
        json!({"ssdBytes":2048,"expertDiskBytes":2048}),
    ] {
        let mut rows = pair();
        plan(&mut rows[1], delta, &intent(), &device());
        assert_eq!(pick(&rows, &HashMap::new(), &comparison(&rows)).key, "a");
        plan(
            &mut rows[1],
            json!({"placementSha256":"2".repeat(64)}),
            &intent(),
            &device(),
        );
        let mut evidence = comparison(&rows);
        assert_eq!(pick(&rows, &HashMap::new(), &evidence).key, "b");
        evidence["records"][1]["placementSha256"] = "3".repeat(64).into();
        assert_eq!(pick(&rows, &HashMap::new(), &evidence).key, "a");
    }
}

#[test]
fn gpu_and_host_allocations_need_a_receipt_without_optional_table_details() {
    let (i, d) = (intent(), device());
    for extension in [false, true] {
        let mut rows = pair();
        let proposed = &mut rows[1];
        proposed.component = extension;
        if extension {
            proposed.plan["kind"] = "discrete".into();
            proposed.plan["targetId"] = "accel0".into();
            proposed.plan["deviceFingerprint"] = d["inventory"]["fingerprint"].clone();
        }
        // API 2 makes the table breakdown optional. A v1 adapter can also
        // report the two totals without knowing the detailed allocation.
        let fields = proposed.plan.as_object_mut().unwrap();
        fields.remove("tableDiskBytes");
        fields.remove("expertDiskBytes");
        plan(proposed, json!({"ramBytes":GIB,"hybrid":false}), &i, &d);
        let missing = comparison(&rows);
        for facts in [HashMap::new(), history()] {
            let chosen = pick(&rows, &facts, &missing);
            assert_eq!(chosen.key, "a", "extension={extension}");
            assert!(!chosen.basis.starts_with("measured:"));
        }

        // A fully resident alternative and a matched layout remain valid.
        let mut resident = rows.clone();
        plan(&mut resident[1], json!({"ramBytes":0}), &i, &d);
        assert_eq!(pick(&resident, &history(), &comparison(&resident)).key, "b");
        plan(
            &mut rows[1],
            json!({"placementSha256":"d".repeat(64)}),
            &i,
            &d,
        );
        assert_eq!(pick(&rows, &history(), &comparison(&rows)).key, "b");
        assert_eq!(pick(&rows, &history(), &missing).key, "a");
    }
}

#[test]
fn an_existing_mixed_plan_loses_fit_as_soon_as_either_live_memory_pool_shrinks() {
    let (i, d) = (intent(), device());
    let mut rows = pair();
    let candidate = &mut rows[1];
    plan(
        candidate,
        json!({
            "gpuBytes":12*GIB, "ramBytes":20*GIB, "cpuWork":"experts",
            "ssdBytes":8*GIB, "tableDiskBytes":3*GIB, "expertDiskBytes":5*GIB,
            "expertGpuBytes":6*GIB, "expertTotalBytes":11*GIB, "placementSha256":"7".repeat(64)
        }),
        &i,
        &d,
    );
    let db = comparison(&rows);
    let winner = pick(&rows, &history(), &db);
    assert_eq!(winner.key, "b");
    assert!(winner.replacement());
    assert!(runnable(&winner, &i, &d, true).is_ok());
    for (field, used) in [("vram_usable", 12 * GIB), ("ram_usable", 20 * GIB)] {
        let mut less = d.clone();
        less[field] = used.into();
        assert!(runnable(&winner, &i, &less, true).is_ok());
        less[field] = (used - 1).into();
        assert_eq!(
            runnable(&winner, &i, &less, true).unwrap_err(),
            "RESOURCE_SNAPSHOT_CONFLICT"
        );
        let mut pending = winner.clone();
        assert_eq!(
            recheck(&mut pending, &i, &less, winner.plan.clone()).unwrap_err(),
            "RESOURCE_SNAPSHOT_CONFLICT"
        );
        let current = rank(&i, &less, rows.clone(), &history(), &db).unwrap();
        assert_eq!(current.choices[0].key, "a");
        assert!(!current.choices[0].replacement());
    }
    let mut moved = d;
    moved["inventory"]["fingerprint"] = "f".repeat(64).into();
    assert_eq!(runnable(&winner, &i, &moved, false).unwrap_err(), DEVICE);
    assert_eq!(rank(&i, &moved, rows, &history(), &db).unwrap_err(), DEVICE);
}

#[test]
fn frequency_uses_request_counts_and_full_latency_without_adding_ttft() {
    let rows = pair();
    let first = workload();
    let mut hit = first.clone();
    hit["cache"] = "hit".into();
    hit["cachedTokens"] = 128.into();
    let mut db = json!({
        "workload":{"mix":[{"workload":first,"requests":1},{"workload":hit,"requests":4}]},
        "records":[arm(&rows[0],&first,50),arm(&rows[1],&first,100),
            arm(&rows[0],&hit,70),arm(&rows[1],&hit,50)]
    });
    db["records"][0]["samples"] = 1000.into();
    db["records"][3]["ttftP50Ms"] = 45.into();
    let selected = pick(&rows, &HashMap::new(), &db);
    assert_eq!(selected.key, "b");
    assert!(selected.basis.ends_with("mix=2/min-n=5"));
    for (field, value) in [
        ("concurrency", json!(2)),
        ("path", json!("engine")),
        ("cachedTokens", json!(0)),
        ("corpusSha256", json!("f".repeat(64))),
        ("outputTokens", json!(33000)),
    ] {
        let mut broken = db.clone();
        broken["records"][3]["workload"][field] = value;
        assert_eq!(pick(&rows, &HashMap::new(), &broken).key, "a");
    }
    for field in ["path", "concurrency"] {
        let mut incoherent = db.clone();
        let value = if field == "path" {
            json!("engine")
        } else {
            json!(2)
        };
        incoherent["workload"]["mix"][1]["workload"][field] = value.clone();
        for idx in [2, 3] {
            incoherent["records"][idx]["workload"][field] = value.clone();
        }
        assert_eq!(pick(&rows, &HashMap::new(), &incoherent).key, "a");
    }
    db["workload"]["mix"][0]["requests"] = 5.into();
    assert_eq!(pick(&rows, &HashMap::new(), &db).key, "a");
}

#[test]
fn two_models_need_the_same_passing_task_set_before_timing_can_decide() {
    let rows = vec![choice("a", "left", 0), choice("b", "right", 1)];
    let mut db = comparison(&rows);
    db["records"][1]["tokensPerSecond"] = 1_000_000.into();
    assert_eq!(pick(&rows, &HashMap::new(), &db).key, "a");
    for r in db["records"].as_array_mut().unwrap() {
        r["quality"] = json!({"taskSetSha256":"d".repeat(64),"completion":true,
            "tools":true,"format":true,"longInput":true});
    }
    assert_eq!(pick(&rows, &HashMap::new(), &db).key, "b");
    for field in ["completion", "tools", "format", "longInput"] {
        let mut bad = db.clone();
        bad["records"][1]["quality"][field] = false.into();
        assert_eq!(pick(&rows, &HashMap::new(), &bad).key, "a");
    }
    db["records"][1]["quality"]["taskSetSha256"] = "e".repeat(64).into();
    assert_eq!(pick(&rows, &HashMap::new(), &db).key, "a");
}

#[test]
fn a_wide_interval_cannot_rescue_a_provably_slower_third_build() {
    let mut rows = pair();
    rows.push(choice("c", "main", 2));
    let mut db = comparison(&rows);
    for (idx, (median, error, tail)) in [(100, 10, 200), (102, 1, 150), (108, 1, 110)]
        .into_iter()
        .enumerate()
    {
        let record = &mut db["records"][idx];
        record["e2eP50Ms"] = median.into();
        record["uncertaintyMs"] = error.into();
        record["e2eP95Ms"] = tail.into();
    }
    // A overlaps B and C, but even the best case for C (107) is slower
    // than the worst case for B (103). Only A and B can use a tail tie.
    for _ in 0..3 {
        let chosen = pick(&rows, &HashMap::new(), &db);
        assert_eq!(chosen.key, "b");
        assert!(chosen.basis.starts_with("measured:"));
        rows.rotate_left(1);
    }
    // At the exact boundary all three overlap, so C's short tail wins.
    db["records"][2]["uncertaintyMs"] = 5.into();
    assert_eq!(pick(&rows, &HashMap::new(), &db).key, "c");
}

#[test]
fn retain_a_healthy_service_when_intervals_overlap() {
    let rows = pair();
    let mut db = comparison(&rows);
    db["records"][1]["e2eP50Ms"] = 99.into();
    db["records"][1]["e2eP95Ms"] = 101.into();
    assert_eq!(pick(&rows, &HashMap::new(), &db).key, "b");
    assert_eq!(pick(&rows, &history(), &db).key, "a");
    db["records"][1]["e2eP50Ms"] = 98.into();
    assert_eq!(pick(&rows, &history(), &db).key, "a");
    db["records"][1]["e2eP50Ms"] = 97.into();
    let ranked = rank(&intent(), &device(), rows, &history(), &db).unwrap();
    assert_eq!(ranked.choices[0].key, "b");
    assert!(ranked.choices[0].replacement());
    assert!(ranked.choices[0].requires_gain);
    assert_eq!(ranked.choices[1].key, "a");
    assert!(!ranked.choices[1].replacement());
    assert!(!ranked.choices[1].requires_gain);
    assert_eq!(ranked.choices[1].basis, "history:last-good");
}

#[test]
fn a_previous_failure_cannot_be_erased_by_new_performance_data() {
    let rows = pair();
    let db = comparison(&rows);
    let mut facts = history();
    facts.get_mut("b").unwrap().failed = true;
    let decision = rank(&intent(), &device(), rows.clone(), &facts, &db).unwrap();
    assert_eq!(decision.choices.len(), 1);
    assert_eq!(decision.choices[0].key, "a");
    assert_eq!(decision.rejected, [("b".into(), "PREVIOUS_FAILURE".into())]);
    facts.get_mut("a").unwrap().failed = true;
    assert!(rank(&intent(), &device(), rows, &facts, &db)
        .unwrap()
        .choices
        .is_empty());
}

#[test]
fn stable_service_does_not_request_a_second_weight_set() {
    let mut rows = pair();
    let db = comparison(&rows);
    let mut facts = history();
    rows[1].weights_digest = "4".repeat(64);
    plan(&mut rows[1], json!({}), &intent(), &device());
    facts.get_mut("b").unwrap().model_bytes = Some(25 * GIB);
    assert_eq!(pick(&rows, &facts, &db).key, "a");
    facts.get_mut("a").unwrap().failed = true;
    assert_eq!(pick(&rows, &facts, &db).key, "b");
}

#[test]
fn an_existing_service_only_upgrades_to_an_independently_eligible_peer() {
    for retained in [false, true] {
        let mut rows = pair();
        let measured = comparison(&rows);
        let mut facts = history();
        let incumbent = facts.get_mut("a").unwrap();
        incumbent.last_good = !retained;
        incumbent.retained_build = retained;
        incumbent.retain_service = true;
        // Both timing and approved repair proposals must respect the
        // incumbent's external service requirements.
        assert_eq!(pick(&rows, &facts, &measured).key, "a");
        rows[1].fixed_builds = vec![rows[0].program_digest.clone()];
        assert_eq!(pick(&rows, &facts, &measured).key, "a");
        rows[1].fixed_builds.clear();
        facts.get_mut("b").unwrap().retain_service = true;
        let mut incomplete = measured.clone();
        incomplete["records"][1]["samples"] = 4.into();
        assert_eq!(pick(&rows, &facts, &incomplete).key, "a");
        let winner = pick(&rows, &facts, &measured);
        assert_eq!(winner.key, "b");
        assert!(winner.replacement() && winner.requires_gain);
        assert!(winner.basis.starts_with("measured:"));
        facts.get_mut("b").unwrap().failed = true;
        assert_eq!(pick(&rows, &facts, &measured).key, "a");
    }
}

#[test]
fn current_service_preference_survives_manifest_rebinding_without_borrowing_history() {
    let (i, d) = (intent(), device());
    let mut rows = pair();
    let old = distribution::History {
        last_model: Some(rows[0].model_id.clone()),
        last_good: Some(rows[0].binding_digest.clone()),
        build_contract: Some(rows[0].build_contract(&i)),
        ..Default::default()
    };
    let old_evidence = comparison(&rows);
    // Moving the same program and weights into an independently signed
    // manifest changes the runtime identity even on the same device.
    rows[0].runtime_digest = digest(json!(["signed", rows[0].runtime_digest]));
    plan(&mut rows[0], json!({}), &i, &d);
    let a = &rows[0];
    assert_ne!(old.last_good.as_ref(), Some(&a.binding_digest));
    assert_ne!(old.build_contract.as_ref(), Some(&a.build_contract(&i)));
    assert!(!a.retains_if(&i, &old, true));
    let measured = comparison(&rows);
    let mut facts = history();
    facts.get_mut("a").unwrap().last_good = false;
    let b = facts.get_mut("b").unwrap();
    b.installed = true;
    b.component_bytes = Some(0);
    // No preference or no current review: compare normally. A timing pair
    // measured against the former manifest no longer qualifies.
    assert_eq!(pick(&rows, &facts, &measured).key, "b");
    assert_eq!(pick(&rows, &facts, &old_evidence).key, "a");
    facts.get_mut("a").unwrap().retain_service = true;
    let kept = pick(&rows, &facts, &measured);
    assert_eq!(kept.key, "a");
    assert_eq!(kept.basis, "history:model");
    assert_eq!(kept.binding_digest, rows[0].binding_digest);
    assert!(!kept.replacement() && !kept.requires_gain);
    let rebound = rank(&i, &d, rows.clone(), &facts, &measured).unwrap();
    assert_eq!(rebound.choices.len(), 2);
    assert!(rebound.choices.iter().all(|c| c.service_contender));
    assert!(rebound.choices.iter().all(Choice::local_weights_only));
    facts.get_mut("b").unwrap().retain_service = true;
    assert_eq!(pick(&rows, &facts, &measured).key, "b");
    assert_eq!(pick(&rows, &facts, &old_evidence).key, "a");
    for arm in [0, 1] {
        let mut unbound = measured.clone();
        unbound["records"][arm]["runtimeSha256"] = Value::Null;
        assert_eq!(pick(&rows, &facts, &unbound).key, "a");
    }
}

#[test]
fn a_model_preference_never_waives_current_eligibility_or_explicit_intent() {
    let (i, d) = (intent(), device());
    let rows = pair();
    let measured = comparison(&rows);
    let mut facts = history();
    let a = facts.get_mut("a").unwrap();
    a.last_good = false;
    a.retain_service = true;
    let b = facts.get_mut("b").unwrap();
    b.installed = true;
    b.component_bytes = Some(0);
    assert_eq!(pick(&rows, &facts, &measured).key, "a");
    for invalidate in [
        |f: &mut Facts| f.failed = true,
        |f: &mut Facts| f.model_bytes = Some(1),
        |f: &mut Facts| f.component_bytes = None,
        |f: &mut Facts| f.installed = false,
        |f: &mut Facts| f.retain_service = false,
    ] {
        let mut unavailable = facts.clone();
        invalidate(unavailable.get_mut("a").unwrap());
        assert_eq!(pick(&rows, &unavailable, &measured).key, "b");
    }
    for change in [
        json!({"status":"blocked","reason":"UNSUPPORTED_DEVICE"}),
        json!({"effectiveContext":8192}),
        json!({"gpuBytes":20*GIB+1}),
    ] {
        let mut unavailable = rows.clone();
        plan(&mut unavailable[0], change, &i, &d);
        assert_eq!(pick(&unavailable, &facts, &measured).key, "b");
    }
    let mut explicit = i.clone();
    explicit.quant = Some("q8".into());
    let mut alternatives = rows.clone();
    alternatives[1].quant = "q8".into();
    plan(
        &mut alternatives[1],
        json!({"effectiveQuant":"q8"}),
        &explicit,
        &d,
    );
    let decision = rank(&explicit, &d, alternatives, &facts, &measured).unwrap();
    assert_eq!(decision.choices.len(), 1);
    assert_eq!(decision.choices[0].key, "b");
    assert_eq!(decision.rejected, [("a".into(), "INTENT_MISMATCH".into())]);

    // An unavailable exact/elastic match can carry the service flag even
    // when no current review is present. It must not narrow this branch.
    for retained in [false, true] {
        let mut stale = facts.clone();
        let a = stale.get_mut("a").unwrap();
        a.last_good = !retained;
        a.retained_build = retained;
        a.installed = false;
        a.weights_ready = true;
        a.component_bytes = Some(65536);
        let mut pending = rows.clone();
        plan(
            &mut pending[0],
            json!({"status":"unknown","reason":"COMPONENT_PENDING",
            "installed":false,"effectiveContext":null,"gpuBytes":null}),
            &i,
            &d,
        );
        assert_eq!(pick(&pending, &stale, &measured).key, "b");
    }
    // A tag on a fresh installation is not a prior service contract.
    for f in facts.values_mut() {
        f.previous_model = false;
    }
    assert_eq!(pick(&rows, &facts, &measured).key, "b");
}

#[test]
fn only_an_exact_signed_fix_can_bypass_the_timing_gate() {
    let mut rows = pair();
    assert_eq!(pick(&rows, &history(), &Value::Null).key, "a");
    rows[1].fixed_builds = vec!["c".repeat(64)];
    assert_eq!(pick(&rows, &history(), &Value::Null).key, "a");
    rows[1].fixed_builds = vec![rows[0].program_digest.clone()];
    let mut fixed = pick(&rows, &history(), &Value::Null);
    assert_eq!(fixed.key, "b");
    assert!(!fixed.requires_gain);
    assert_eq!(fixed.basis, "reviewed:fix");
    assert!(fixed.replacement());
    let mut revised = fixed.plan.clone();
    revised["configurationSha256"] = "3".repeat(64).into();
    recheck(&mut fixed, &intent(), &device(), revised).unwrap();
    assert_eq!(fixed.basis, "heuristic:rechecked");
    assert!(fixed.replacement());
    assert!(!fixed.requires_gain);
    // An approved repair may still exceed the current memory budget.
    plan(
        &mut rows[1],
        json!({"gpuBytes":20*GIB+1}),
        &intent(),
        &device(),
    );
    assert_eq!(pick(&rows, &history(), &Value::Null).key, "a");
}

fn installed_history(rows: &[Choice], current: &str) -> HashMap<String, Facts> {
    rows.iter()
        .map(|c| {
            (
                c.key.clone(),
                Facts {
                    installed: true,
                    weights_ready: true,
                    component_bytes: Some(0),
                    model_bytes: Some(0),
                    last_good: c.key == current,
                    previous_model: true,
                    ..Default::default()
                },
            )
        })
        .collect()
}

#[test]
fn an_optional_change_cannot_replace_the_weight_set_or_precision() {
    for (other_weights, other_quant) in [(true, false), (false, true), (true, true)] {
        let mut rows = pair();
        if other_weights {
            rows[1].weights_digest = digest(json!("other installed weights"));
            rows[1].assets = vec![format!("{}/{}", "a".repeat(40), "6".repeat(64))];
        }
        if other_quant {
            rows[1].quant = "q3".into();
            rows[1].plan["effectiveQuant"] = "q3".into();
        }
        plan(&mut rows[1], json!({}), &intent(), &device());
        let db = comparison(&rows);
        let mut facts = installed_history(&rows, "a");
        assert_eq!(pick(&rows, &HashMap::new(), &db).key, "b");
        assert_eq!(pick(&rows, &facts, &db).key, "a");
        rows[1].fixed_builds = vec![rows[0].program_digest.clone()];
        assert_eq!(pick(&rows, &facts, &db).key, "a");
        if other_quant {
            let mut change = intent();
            change.quant = Some("q3".into());
            let explicit = rank(&change, &device(), rows.clone(), &facts, &db).unwrap();
            assert_eq!(explicit.choices[0].key, "b");
            assert!(!explicit.choices[0].replacement());
        }
        facts.get_mut("a").unwrap().failed = true;
        let restore = pick(&rows, &facts, &db);
        assert_eq!(restore.key, "b");
        assert!(!restore.replacement());
        if other_quant {
            let mut fixed = intent();
            fixed.quant = Some("q4".into());
            assert!(rank(&fixed, &device(), rows, &facts, &db)
                .unwrap()
                .choices
                .is_empty());
        }
    }
}

#[test]
fn a_direct_fix_chain_cannot_loop_or_claim_a_transitive_repair() {
    let mut rows = pair();
    rows.push(choice("c", "main", 2));
    rows[1].fixed_builds = vec![rows[0].program_digest.clone()];
    rows[2].fixed_builds = vec![rows[1].program_digest.clone()];
    for (from, to) in [("a", "b"), ("b", "c"), ("c", "c")] {
        let result = pick(&rows, &installed_history(&rows, from), &Value::Null);
        assert_eq!(result.key, to);
        assert_eq!(result.replacement(), from != to);
    }
    // A failed, withdrawn or incomplete intermediate cannot confer its
    // approval on the final build. The incumbent still works.
    let mut facts = installed_history(&rows, "a");
    facts.get_mut("b").unwrap().failed = true;
    assert_eq!(pick(&rows, &facts, &Value::Null).key, "a");
    facts.get_mut("b").unwrap().failed = false;
    facts.get_mut("b").unwrap().component_bytes = None;
    assert_eq!(pick(&rows, &facts, &Value::Null).key, "a");
    let mut withdrawn = rows.clone();
    withdrawn[1].plan["status"] = "blocked".into();
    withdrawn[1].plan["reason"] = "DISTRIBUTION_REVOKED".into();
    assert_eq!(
        pick(&withdrawn, &installed_history(&rows, "a"), &Value::Null).key,
        "a"
    );

    for count in [2, 3] {
        let mut ring = rows[..count].to_vec();
        ring[0].fixed_builds = vec![ring[count - 1].program_digest.clone()];
        for old in &ring {
            let facts = installed_history(&ring, &old.key);
            let kept = pick(&ring, &facts, &comparison(&ring));
            assert_eq!(kept.key, old.key);
            assert!(!kept.replacement());
        }
    }
}

#[test]
fn timings_cannot_restore_a_superseded_program_through_a_third_build() {
    let mut rows = pair();
    rows.push(choice("c", "main", 2));
    rows[1].fixed_builds = vec![rows[0].program_digest.clone()];
    let w = workload();
    let db = json!({"workload":w,"records":[
        arm(&rows[0], &w, 30), arm(&rows[1], &w, 90), arm(&rows[2], &w, 60)
    ]});
    for (from, to) in [("a", "b"), ("b", "c"), ("c", "c")] {
        let result = pick(&rows, &installed_history(&rows, from), &db);
        assert_eq!(result.key, to);
        assert_eq!(result.requires_gain, from == "b");
    }
    // A repair is not a withdrawal. A remains a legal local recovery if
    // the repair fails. A withdrawn A must still be excluded independently.
    let mut facts = installed_history(&rows, "b");
    facts.get_mut("b").unwrap().failed = true;
    assert_eq!(pick(&rows, &facts, &db).key, "a");
    rows[0].plan["status"] = "blocked".into();
    rows[0].plan["reason"] = "DISTRIBUTION_REVOKED".into();
    assert_eq!(pick(&rows, &facts, &db).key, "c");
}

#[test]
fn missing_files_turn_an_optional_upgrade_back_into_a_local_restore() {
    let mut rows = pair();
    let mut facts = installed_history(&rows, "a");
    let db = comparison(&rows);
    let upgrade = pick(&rows, &facts, &db);
    assert_eq!(upgrade.key, "b");
    assert!(upgrade.replacement() && upgrade.requires_gain);
    // A new inventory, even with the same plan and historical records, can
    // show a missing shard. Do not carry the old attempt's privileges over.
    rows[1] = upgrade;
    facts.get_mut("b").unwrap().model_bytes = Some(12 * GIB);
    facts.get_mut("b").unwrap().installed = false;
    facts.get_mut("b").unwrap().weights_ready = false;
    rows[1].fixed_builds = vec![rows[0].program_digest.clone()];
    let fallback = rank(&intent(), &device(), rows.clone(), &facts, &db).unwrap();
    assert_eq!(fallback.choices[0].key, "a");
    assert!(fallback
        .choices
        .iter()
        .all(|c| !c.replacement() && !c.requires_gain));
    // A can no longer serve this request. Restoring service is now required
    // and can legitimately entail a download under a fresh attempt.
    facts.get_mut("a").unwrap().failed = true;
    let recovery = pick(&rows, &facts, &db);
    assert_eq!(recovery.key, "b");
    assert!(!recovery.replacement());
}

#[test]
fn legacy_pending_needs_a_matching_signed_build_and_an_actual_second_review() {
    let mut rows = pair();
    let (i, d) = (intent(), device());
    rows[1].component = true;
    let raw = json!({"api":1,"engine":"strata","shared":"cuda13",
        "cc":[120],"programSha256":rows[1].program_digest});
    let ext: super::super::Extension = serde_json::from_value(raw.clone()).unwrap();
    assert!(ext.valid("ext_strata1", &raw, "linux-x64"));
    let ready = rows[1].plan.clone();
    let db = comparison(&rows);
    // Go through exactly the pending branch used for an uninstalled API 1
    // extension. There is no plan, device target id or configuration yet.
    rows[1].plan = super::super::legacy_pending(&rows[1].key, 120, &ext);
    assert_eq!(rows[1].plan["buildSha256"], rows[1].program_digest);
    assert!(rows[1].plan["targetId"].is_null());
    assert!(rows[1].plan["configurationSha256"].is_null());
    plan(&mut rows[1], json!({}), &i, &d);
    for field in ["buildSha256", "runtimeSha256", "device"] {
        let mut wrong = db.clone();
        wrong["records"][1][field] = "f".repeat(64).into();
        assert_eq!(pick(&rows, &history(), &wrong).key, "a");
    }
    let pending = pick(&rows, &history(), &db);
    assert_eq!(pending.key, "b");
    assert_eq!(pending.basis, "review:component");
    assert!(pending.requires_gain && pending.replacement());
    assert!(runnable(&pending, &i, &d, false).is_err());
    let mut wrong = ready.clone();
    wrong["buildSha256"] = "c".repeat(64).into();
    assert!(recheck(&mut pending.clone(), &i, &d, wrong).is_err());
    rows[1] = pending;
    recheck(&mut rows[1], &i, &d, ready).unwrap();
    assert_eq!(pick(&rows, &history(), &db).key, "b");
    let mut changed = rows[1].plan.clone();
    changed["configurationSha256"] = "a".repeat(64).into();
    let mut stale = rows.clone();
    stale[1].plan = changed.clone();
    assert!(matches!(
        rank(&i, &d, stale, &history(), &db),
        Err(ref e) if e == "SELECTION_CHANGED"
    ));
    recheck(&mut rows[1], &i, &d, changed).unwrap();
    assert_eq!(pick(&rows, &history(), &db).key, "a");
}

#[test]
fn pending_upgrade_can_stage_only_then_must_win_again() {
    let mut rows = pair();
    let (i, d) = (intent(), device());
    rows[1].component = true;
    plan(
        &mut rows[1],
        json!({"kind":"discrete","targetId":"accel0","deviceFingerprint":d["inventory"]["fingerprint"]}),
        &i,
        &d,
    );
    let db = comparison(&rows);
    let ready = rows[1].plan.clone();
    plan(
        &mut rows[1],
        json!({"status":"unknown","reason":"COMPONENT_PENDING","installed":false,
        "configurationSha256":null,"gpuBytes":null,"ramBytes":null,"effectiveContext":null}),
        &i,
        &d,
    );
    let mut pending = pick(&rows, &history(), &db);
    assert_eq!(pending.basis, "review:component");
    assert!(pending.replacement());
    assert!(pending.requires_gain);
    assert!(runnable(&pending, &i, &d, false).is_err());
    let mut foreign = db.clone();
    foreign["records"][1]["runtimeSha256"] = "2".repeat(64).into();
    assert_eq!(pick(&rows, &history(), &foreign).key, "a");
    let before = pending.binding_digest.clone();
    recheck(&mut pending, &i, &d, ready.clone()).unwrap();
    assert!(pending.requires_gain);
    assert!(pending.replacement());
    assert_ne!(before, pending.binding_digest);
    assert!(!pending.basis.starts_with("measured:"));
    rows[1] = pending;
    assert_eq!(pick(&rows, &history(), &db).key, "b");
    let mut changed = ready;
    changed["configurationSha256"] = "3".repeat(64).into();
    recheck(&mut rows[1], &i, &d, changed).unwrap();
    assert_eq!(pick(&rows, &history(), &db).key, "a");
}

#[test]
fn a_rounded_expert_reservation_does_not_mask_other_plans() {
    // A real unified-memory fit rounds the cold pool independently. Keep
    // both reported amounts, including the separate direct-read table.
    let mut d = device();
    d["unified_memory"] = true.into();
    d["ram_usable"] = 115_545_133_056u64.into();
    let mut c = choice("strata", "deepseek", 0);
    plan(
        &mut c,
        json!({
            "reason":"DEEPSEEK_FIT","gpuBytes":115545133056u64,"ramBytes":null,
            "ssdBytes":125638638299u64,"tableDiskBytes":110595290720u64,"expertDiskBytes":15043347579u64,
            "expertTotalBytes":115846005391u64,"expertGpuBytes":100813395231u64
        }),
        &intent(),
        &d,
    );
    assert!(runnable(&c, &intent(), &d, true).is_ok());
    assert_eq!(c.plan["expertDiskBytes"], 15_043_347_579u64);
    let mut over = c.plan.clone();
    over["expertGpuBytes"] = 115_545_133_057u64.into();
    assert!(placement::normalize(&c, &intent(), &d, &mut over).is_err());
}

#[test]
fn measured_engine_win_does_not_certify_a_cross_model_recommendation() {
    let mut rows = pair();
    let db = comparison(&rows);
    let mut other = choice("c", "different", 2);
    plan(&mut other, json!({"gpuBytes":12*GIB}), &intent(), &device());
    rows.push(other);
    let result = pick(&rows, &HashMap::new(), &db);
    assert_eq!(result.key, "b");
    assert_eq!(result.basis, "heuristic:cross-model");
    let mut installed = choice("d", "main", 3);
    installed.weights_digest = "9".repeat(64);
    plan(&mut installed, json!({}), &intent(), &device());
    rows.push(installed);
    let mut facts = history();
    facts.insert(
        "d".into(),
        Facts {
            installed: true,
            model_bytes: Some(0),
            component_bytes: Some(0),
            ..Default::default()
        },
    );
    let upgraded = pick(&rows, &facts, &db);
    assert_eq!(upgraded.key, "b");
    assert!(upgraded.basis.starts_with("measured:"));
}

#[test]
fn an_output_cap_cannot_import_a_longer_benchmark() {
    let mut rows = pair();
    let db = comparison(&rows);
    let mut i = intent();
    i.max_decode = 127;
    for c in &mut rows {
        plan(c, json!({}), &i, &device());
    }
    let ranked = rank(&i, &device(), rows, &HashMap::new(), &db).unwrap();
    assert_eq!(ranked.choices[0].key, "a");
    assert!(!ranked.choices[0].basis.starts_with("measured:"));
}

#[test]
fn changing_window_or_mandatory_features_invalidates_an_in_flight_review() {
    let mut c = choice("a", "main", 0);
    let mut i = intent();
    let row = c.plan.clone();
    i.ctx_tokens = 65536;
    assert_eq!(
        recheck(&mut c, &i, &device(), row.clone()).unwrap_err(),
        CHANGED
    );
    i.ctx_tokens = 32768;
    i.required_features.push("tools".into());
    assert_eq!(recheck(&mut c, &i, &device(), row).unwrap_err(), CHANGED);
}

#[test]
fn model_history_requires_reusable_weights_and_current_memory() {
    let mut rows = vec![choice("former", "old", 0), choice("local", "other", 1)];
    let mut facts = HashMap::from([
        (
            "former".into(),
            Facts {
                model_bytes: Some(20 * GIB),
                component_bytes: Some(0),
                previous_model: true,
                ..Default::default()
            },
        ),
        (
            "local".into(),
            Facts {
                installed: true,
                weights_ready: true,
                model_bytes: Some(0),
                component_bytes: Some(0),
                ..Default::default()
            },
        ),
    ]);
    // A different directory can lack the former model. The raw order,
    // available headroom and placement would all favor that old profile.
    plan(
        &mut rows[1],
        json!({"gpuBytes":12*GIB,"ramBytes":GIB,"cpuWork":"experts"}),
        &intent(),
        &device(),
    );
    for missing in [20 * GIB, 1, 0] {
        // An exact-length part still pending verification can cost zero.
        facts.get_mut("former").unwrap().model_bytes = Some(missing);
        let chosen = pick(&rows, &facts, &Value::Null);
        assert_eq!(chosen.key, "local");
        assert_eq!(chosen.basis, "heuristic:download");
    }
    let old = facts.get_mut("former").unwrap();
    old.weights_ready = true;
    old.component_bytes = Some(65536);
    plan(
        &mut rows[0],
        json!({"status":"unknown","reason":"COMPONENT_PENDING",
        "gpuBytes":null,"ramBytes":null,"effectiveContext":null}),
        &intent(),
        &device(),
    );
    let chosen = pick(&rows, &facts, &Value::Null);
    assert_eq!(chosen.key, "former");
    assert_eq!(chosen.basis, "history:model");
    assert!(runnable(&chosen, &intent(), &device(), true).is_err());
    // A nominal tier or a prior success cannot conceal a live shortfall.
    plan(
        &mut rows[0],
        json!({"gpuBytes":20*GIB+1}),
        &intent(),
        &device(),
    );
    assert_eq!(pick(&rows, &facts, &Value::Null).key, "local");
    let old = facts.get_mut("former").unwrap();
    old.installed = true;
    old.last_good = true;
    old.component_bytes = Some(0);
    plan(
        &mut rows[0],
        json!({"status":"estimated","reason":"NATIVE_FITS",
        "effectiveContext":32768,"gpuBytes":8*GIB,"ramBytes":52*GIB+1}),
        &intent(),
        &device(),
    );
    assert_eq!(rows[0].plan["reason"], "RESOURCE_SNAPSHOT_CONFLICT");
    assert_eq!(pick(&rows, &facts, &Value::Null).key, "local");
    let mut pinned = intent();
    pinned.model_id = Some("old".into());
    let decision = rank(&pinned, &device(), rows, &facts, &Value::Null).unwrap();
    assert_eq!(decision.choices.len(), 1);
    assert_eq!(decision.choices[0].key, "former");
    assert!(runnable(&decision.choices[0], &pinned, &device(), false).is_err());
}

#[test]
fn a_fresh_inventory_can_reuse_weights_without_a_prior_success() {
    let mut rows = pair();
    let mut facts = HashMap::from([
        (
            "a".into(),
            Facts {
                model_bytes: Some(40 * GIB),
                component_bytes: Some(0),
                ..Default::default()
            },
        ),
        (
            "b".into(),
            Facts {
                model_bytes: Some(0),
                component_bytes: Some(65536),
                weights_ready: true,
                ..Default::default()
            },
        ),
    ]);
    rows[0].tier = Some(24);
    rows[0].weights_digest = "4".repeat(64);
    plan(&mut rows[0], json!({}), &intent(), &device());
    plan(
        &mut rows[1],
        json!({"status":"unknown","reason":"COMPONENT_PENDING",
        "gpuBytes":null,"ramBytes":null,"effectiveContext":null}),
        &intent(),
        &device(),
    );
    for cross_model in [false, true] {
        if cross_model {
            rows[1].model_id = "other".into();
            plan(&mut rows[1], json!({}), &intent(), &device());
        }
        let winner = pick(&rows, &facts, &Value::Null);
        assert_eq!(winner.key, "b");
        assert!(!winner.basis.starts_with("history:"));
    }
    facts.get_mut("b").unwrap().component_bytes = None;
    assert_eq!(pick(&rows, &facts, &Value::Null).key, "a");
    // The complete native plan keeps precedence over a coarse estimate
    // until the latter has actually succeeded on this installation.
    rows[1].family = "muse".into();
    rows[1].engine = "strata".into();
    plan(
        &mut rows[1],
        json!({"reason":"MUSE_COARSE_FIT","effectiveContext":32768,
        "gpuBytes":8*GIB,"ramBytes":GIB}),
        &intent(),
        &device(),
    );
    let partial = facts.get_mut("b").unwrap();
    partial.component_bytes = Some(0);
    partial.installed = true;
    assert_eq!(pick(&rows, &facts, &Value::Null).key, "a");
    facts.get_mut("b").unwrap().previous_model = true;
    assert_eq!(pick(&rows, &facts, &Value::Null).key, "b");
}

#[test]
fn retain_usable_installed_model_after_layout_changes_without_reusing_its_receipt() {
    let mut rows = pair();
    let mut facts = history();
    facts.get_mut("a").unwrap().last_good = false;
    rows[1].tier = Some(24);
    rows[1].weights_digest = "e".repeat(64);
    plan(&mut rows[1], json!({}), &intent(), &device());
    facts.get_mut("b").unwrap().model_bytes = Some(25 * GIB);
    let db = comparison(&rows);
    let retained = pick(&rows, &facts, &db);
    assert_eq!(retained.key, "a");
    assert_eq!(retained.basis, "history:model");
    plan(
        &mut rows[0],
        json!({"status":"blocked","reason":"RESOURCE_LIMIT"}),
        &intent(),
        &device(),
    );
    assert_eq!(pick(&rows, &facts, &db).key, "b");
}

#[test]
fn an_elastic_incumbent_needs_its_own_current_comparison_to_be_displaced() {
    let (i, d) = (intent(), device());
    let mut rows = pair();
    let old = distribution::History {
        last_good: Some(rows[0].binding_digest.clone()),
        build_contract: Some(rows[0].build_contract(&i)),
        ..Default::default()
    };
    let stale = comparison(&rows);
    // Only the incumbent changes. The faster arm can still claim its own
    // measured configuration but no longer has a matching control.
    plan(
        &mut rows[0],
        json!({"gpuBytes":17*GIB, "placementSha256":"b".repeat(64),
            "configurationSha256":"c".repeat(64),"threads":4}),
        &i,
        &d,
    );
    rows[1].tier = Some(24);
    let mut facts = history();
    facts.get_mut("a").unwrap().last_good = false;
    let challenger = facts.get_mut("b").unwrap();
    challenger.installed = true;
    challenger.component_bytes = Some(0);
    assert_eq!(pick(&rows, &facts, &stale).key, "b");
    assert_ne!(old.last_good.as_ref(), Some(&rows[0].binding_digest));
    assert!(rows[0].retains_if(&i, &old, true));
    assert!(!rows[1].retains_if(&i, &old, true));
    facts.get_mut("a").unwrap().retained_build = true;
    let incumbent = pick(&rows, &facts, &stale);
    assert_eq!(incumbent.key, "a");
    assert_eq!(incumbent.basis, "history:build");
    assert!(!incumbent.replacement());
    let win = pick(&rows, &facts, &comparison(&rows));
    assert_eq!(win.key, "b");
    assert!(win.replacement() && win.requires_gain);
    facts.get_mut("a").unwrap().installed = false;
    assert_eq!(pick(&rows, &facts, &stale).key, "b");
}

#[test]
fn a_previous_build_preference_cannot_override_live_constraints_or_withdrawals() {
    let mut i = intent();
    i.api_token = "first".into();
    let mut a = choice("a", "main", 0);
    let old = distribution::History {
        last_good: Some(a.binding_digest.clone()),
        build_contract: Some(a.build_contract(&i)),
        ..Default::default()
    };
    assert!(!a.retains_if(&i, &old, true)); // Exact matches have their own gate.
    plan(&mut a, json!({"gpuBytes":9*GIB}), &i, &device());
    assert!(a.retains_if(&i, &old, true));
    assert!(!a.retains_if(&i, &old, false));
    let mut denied = old.clone();
    denied.last_good = None;
    assert!(!a.retains_if(&i, &denied, true));
    let mut legacy = old.clone();
    legacy.build_contract = None;
    assert!(!a.retains_if(&i, &legacy, true));
    for failure in [old.last_good.as_ref().unwrap(), &a.binding_digest] {
        let mut failed = old.clone();
        failed.failed.insert(failure.clone());
        assert!(!a.retains_if(&i, &failed, true));
    }
    for mutate in [
        |r: &mut Intent| r.ctx_tokens *= 2,
        |r: &mut Intent| r.api_token.clear(),
        |r: &mut Intent| r.api_port += 1,
        |r: &mut Intent| r.required_features.push("tools".into()),
        |r: &mut Intent| r.model_id = Some("other".into()),
        |r: &mut Intent| r.quant = Some("q8".into()),
        |r: &mut Intent| r.max_ram_mb = 512,
        |r: &mut Intent| r.max_vram_mb = 2048,
        |r: &mut Intent| r.max_decode += 1,
    ] {
        let mut changed = i.clone();
        mutate(&mut changed);
        assert!(!a.retains_if(&changed, &old, true));
    }
    for mutate in [
        |c: &mut Choice| c.program_digest = "b".repeat(64),
        |c: &mut Choice| c.runtime_digest = "b".repeat(64),
        |c: &mut Choice| c.device_digest = "b".repeat(64),
        |c: &mut Choice| c.weights_digest = "b".repeat(64),
        |c: &mut Choice| c.assets.clear(),
        |c: &mut Choice| c.plan["targetId"] = "cpu0".into(),
        |c: &mut Choice| c.plan["features"] = json!(["text"]),
    ] {
        let mut changed = a.clone();
        mutate(&mut changed);
        assert!(!changed.retains_if(&i, &old, true));
    }
    i.api_token = "rotated".into();
    assert!(a.retains_if(&i, &old, true)); // No secret or token digest in history.
}

#[test]
fn a10_cooldown_covers_only_automatically_inherited_use_on_the_failed_build() {
    let mut i = intent();
    i.model_id = Some("model".into());
    i.origins.insert("requiredFeatures".into(), "auto".into());
    let total = 8_323_031_040;
    let candidate = |mem: u64, request: &Intent| {
        let mut row = linux_candidate(mem);
        row.plan["features"] = json!(["text", "tools", "vision"]);
        row.binding_digest = row.identity(request, &row.plan);
        row
    };
    let old = candidate(total, &i);
    let history = distribution::History {
        last_model: i.model_id.clone(),
        failed: BTreeSet::from([old.binding_digest.clone()]),
        failed_scopes: vec![old.failure_scope(&i).unwrap()],
        learned_failures: vec![LearnedFailure {
            binding: old.binding_digest.clone(),
            contract: old.build_contract(&i),
            original: vec![],
            effective: vec!["tools".into()],
            scope: old.failure_scope(&i),
        }],
        ..Default::default()
    };
    i.required_features.push("tools".into());
    let next = candidate(total, &i);
    assert_ne!(next.binding_digest, old.binding_digest);
    assert!(next.failed(&i, &history));
    assert!(candidate(total + 8192, &i).failed(&i, &history));
    assert!(!candidate(total + 69_632, &i).failed(&i, &history));
    let mut legacy = history.clone();
    legacy.learned_failures[0].scope = None;
    assert!(next.failed(&i, &legacy));
    assert!(!candidate(total + 8192, &i).failed(&i, &legacy));
    let mut expired = history.clone();
    expired.failed.clear();
    assert!(!next.failed(&i, &expired));
    for edit in [
        |r: &mut Intent| r.api_port += 1,
        |r: &mut Intent| r.api_token.push('x'),
        |r: &mut Intent| r.ctx_tokens *= 2,
        |r: &mut Intent| r.max_decode += 1,
        |r: &mut Intent| r.max_ram_mb += 1,
        |r: &mut Intent| r.max_vram_mb += 1,
        |r: &mut Intent| r.required_features.push("vision".into()),
        |r: &mut Intent| r.required_features = vec!["vision".into()],
        |r: &mut Intent| r.origins.clear(),
        |r: &mut Intent| {
            r.origins.insert("requiredFeatures".into(), "explicit".into());
        },
        |r: &mut Intent| {
            r.origins.insert("requiredFeatures".into(), "legacy-preserved".into());
        },
    ] {
        let mut changed = i.clone();
        edit(&mut changed);
        for mem in [total, total + 8192] {
            assert!(!candidate(mem, &changed).failed(&changed, &history));
        }
    }
    for edit in [
        |c: &mut Choice| c.key = "new".into(),
        |c: &mut Choice| c.program_digest = "d".repeat(64),
        |c: &mut Choice| c.runtime_digest = "d".repeat(64),
        |c: &mut Choice| c.weights_digest = "d".repeat(64),
        |c: &mut Choice| c.quant = "nvfp4".into(),
        |c: &mut Choice| c.plan["threads"] = 4.into(),
    ] {
        for mem in [total, total + 8192] {
            let mut changed = candidate(mem, &i);
            edit(&mut changed);
            changed.binding_digest = changed.identity(&i, &changed.plan);
            assert!(!changed.failed(&i, &history));
        }
    }
    let mut different_layout = next.clone();
    different_layout.plan["placementSha256"] = "d".repeat(64).into();
    different_layout.binding_digest = different_layout.identity(&i, &different_layout.plan);
    assert!(!different_layout.failed(&i, &history));
}

#[test]
fn a10_probe_requires_the_same_plan_and_the_union_of_real_application_needs() {
    let mut i = intent();
    i.model_id = Some("main".into());
    i.quant = Some("q4".into());
    let d = device();
    let mut a = choice("a", "main", 0);
    a.component = true;
    plan(
        &mut a,
        json!({"features":["text","tools","vision"],"vision":true}),
        &i,
        &d,
    );
    let prior = RecoveryProbe {
        binding: a.binding_digest.clone(),
        contract: a.build_contract(&i),
        original: vec![],
        identities: BTreeSet::new(),
    };
    // A first used vision. B carried it and later used tools. The stable
    // preference and application-use flags for A remain deliberately unset.
    let history = distribution::History {
        integrated: true,
        application_used: true,
        last_model: i.model_id.clone(),
        last_port: Some(i.api_port),
        last_auth_required: Some(false),
        last_features: vec!["vision".into(), "tools".into()],
        ..Default::default()
    };
    i.required_features = vec!["tools".into(), "vision".into()];
    plan(&mut a, json!({}), &i, &d);
    assert!(!a.retains_if(&i, &history, true));
    assert!(a.matches_probe(&i, &history, &prior));
    for binding in [&prior.binding, &a.binding_digest] {
        let mut denied = history.clone();
        denied.failed.insert(binding.clone());
        assert!(!a.matches_probe(&i, &denied, &prior));
    }
    for change in [
        |x: &mut Intent| x.model_id = None,
        |x: &mut Intent| x.quant = Some("q8".into()),
        |x: &mut Intent| x.api_port += 1,
        |x: &mut Intent| x.api_token.push('x'),
        |x: &mut Intent| x.max_ram_mb += 1,
        |x: &mut Intent| x.ctx_tokens *= 2,
        |x: &mut Intent| x.required_features.truncate(1),
        |x: &mut Intent| x.required_features.retain(|f| f != "tools"),
        |x: &mut Intent| x.required_features.push("structured".into()),
    ] {
        let mut request = i.clone();
        change(&mut request);
        let mut current = a.clone();
        current.binding_digest = current.identity(&request, &current.plan);
        assert!(!current.matches_probe(&request, &history, &prior));
    }
    for change in [
        |x: &mut Choice| x.program_digest = "b".repeat(64),
        |x: &mut Choice| x.device_digest = "b".repeat(64),
        |x: &mut Choice| x.runtime_digest = "b".repeat(64),
        |x: &mut Choice| x.weights_digest = "b".repeat(64),
        |x: &mut Choice| x.plan["placementSha256"] = "c".repeat(64).into(),
        |x: &mut Choice| x.plan["configurationSha256"] = "c".repeat(64).into(),
        |x: &mut Choice| x.plan["status"] = "blocked".into(),
    ] {
        let mut changed = a.clone();
        change(&mut changed);
        changed.binding_digest = changed.identity(&i, &changed.plan);
        assert!(!changed.matches_probe(&i, &history, &prior));
    }
    // A trusted historical identity is insufficient if it never declared
    // one of the actual requirements in the first place.
    for (key, value) in [
        ("features", json!(["text", "vision"])),
        ("features", Value::Null),
        ("vision", json!(false)),
    ] {
        let mut unsupported = a.clone();
        unsupported.plan[key] = value;
        unsupported.binding_digest = unsupported.identity(&i, &unsupported.plan);
        let old = RecoveryProbe {
            binding: unsupported.identity_for(&i, &unsupported.plan, &[]),
            contract: unsupported.contract_for(&i, &[]),
            original: vec![],
            identities: BTreeSet::new(),
        };
        assert!(!unsupported.matches_probe(&i, &history, &old));
    }
}

#[test]
fn application_features_retain_only_the_working_build_and_require_a_fresh_trial() {
    let mut i = intent();
    i.model_id = Some("main".into());
    i.origins.insert("requiredFeatures".into(), "auto".into());
    let d = device();
    let mut rows = pair();
    for row in &mut rows {
        row.component = true;
        plan(
            row,
            json!({"features":["text","tools","vision"],"vision":true}),
            &i,
            &d,
        );
    }
    let old = distribution::History {
        last_model: i.model_id.clone(),
        last_good: Some(rows[0].binding_digest.clone()),
        build_contract: Some(rows[0].build_contract(&i)),
        build_features: Some(vec![]),
        build_application_used: true,
        last_features: vec!["vision".into(), "tools".into()],
        integrated: true,
        application_used: true,
        ..Default::default()
    };
    i.required_features = vec!["tools".into(), "vision".into()];
    for row in &mut rows {
        plan(row, json!({}), &i, &d);
    }
    let a = &rows[0];
    assert_ne!(Some(&a.binding_digest), old.last_good.as_ref());
    assert_ne!(Some(a.build_contract(&i)), old.build_contract);
    assert!(a.retains_if(&i, &old, true));
    assert!(!rows[1].retains_if(&i, &old, true));
    assert!(!a.retains_if(&i, &old, false));
    // A newly withdrawn successor inherited the service contract, but it
    // had no requests before withdrawal. The recovered build did have them.
    let mut fallback = old.clone();
    fallback.application_used = false;
    assert!(a.retains_if(&i, &fallback, true));
    for mutate in [
        |h: &mut distribution::History| h.integrated = false,
        |h: &mut distribution::History| h.build_application_used = false,
        |h: &mut distribution::History| h.last_model = Some("other".into()),
        |h: &mut distribution::History| h.last_features.clear(),
        |h: &mut distribution::History| h.build_features = None,
        |h: &mut distribution::History| h.build_features = Some(vec!["tools".into()]),
    ] {
        let mut changed = old.clone();
        mutate(&mut changed);
        assert!(!a.retains_if(&i, &changed, true));
    }
    for mutate in [
        |x: &mut Intent| {
            x.origins
                .insert("requiredFeatures".into(), "explicit".into());
        },
        |x: &mut Intent| x.required_features.truncate(1),
        |x: &mut Intent| x.api_port += 1,
        |x: &mut Intent| x.max_decode += 1,
        |x: &mut Intent| x.required_features.push("audio".into()),
    ] {
        let mut changed = i.clone();
        mutate(&mut changed);
        assert!(!a.retains_if(&changed, &old, true));
    }
    for (key, value) in [
        ("features", json!(["text", "vision"])),
        ("vision", json!(false)),
        ("status", json!("blocked")),
    ] {
        let mut changed = a.clone();
        changed.plan[key] = value;
        assert!(!changed.retains_if(&i, &old, true));
    }
    let mut facts = history();
    let incumbent = facts.get_mut("a").unwrap();
    incumbent.last_good = false;
    incumbent.retained_build = true;
    let select = |db: &Value| {
        rank(&i, &d, rows.clone(), &facts, db)
            .unwrap()
            .choices
            .remove(0)
    };
    let mut db = comparison(&rows);
    assert_eq!(select(&db).basis, "history:build");
    db["records"][0]["requiredFeatures"] = json!(["tools", "vision"]);
    assert_eq!(select(&db).basis, "history:build");
    db["records"][1]["requiredFeatures"] = json!(["vision", "text", "tools"]);
    let candidate = select(&db);
    assert_eq!(candidate.key, "b");
    assert!(candidate.replacement() && candidate.requires_gain);
}

#[test]
fn service_features_are_required_for_each_scenario_and_each_comparison_arm() {
    let mut i = intent();
    let d = device();
    let mut rows = pair();
    let cold = workload();
    let mut warm = cold.clone();
    warm["cache"] = "warm".into();
    let mut data = json!({
        "workload":{"mix":[{"workload":cold,"requests":2},{"workload":warm,"requests":1}]},
        "records":[arm(&rows[0], &cold, 100),arm(&rows[0], &warm, 100),
            arm(&rows[1], &cold, 40),arm(&rows[1], &warm, 40)],
    });
    i.required_features = vec!["tools".into()];
    for row in &mut rows {
        plan(row, json!({"features":["text","tools"]}), &i, &d);
    }
    let facts = HashMap::new();
    let select = |db: &Value| {
        rank(&i, &d, rows.clone(), &facts, db)
            .unwrap()
            .choices
            .remove(0)
    };
    assert_eq!(select(&data).key, "a");
    for record in data["records"].as_array_mut().unwrap() {
        record["requiredFeatures"] = json!(["tools"]);
    }
    assert_eq!(select(&data).key, "b");
    for n in 0..4 {
        for invalid in [
            json!(null),
            json!([]),
            json!(["text"]),
            json!(["tools", "tools"]),
            json!(["tools", "vision"]),
            json!([1]),
            json!("tools"),
        ] {
            let mut incomplete = data.clone();
            incomplete["records"][n]["requiredFeatures"] = invalid;
            let picked = select(&incomplete);
            assert_eq!(picked.key, "a");
            assert!(!picked.basis.starts_with("measured:"));
        }
    }
    assert_eq!(pick(&pair(), &facts, &data).key, "a");
    for record in data["records"].as_array_mut().unwrap() {
        record["requiredFeatures"] = json!(["text"]);
    }
    assert_eq!(pick(&pair(), &facts, &data).key, "b");
}

/// Consume only sanitized summaries in the existing offline replay format.
/// This is test code. No file path or supplied device can reach deployment.
#[test]
fn replay_recorded_native_plans() {
    let inputs = if let Some(path) = std::env::var_os("IDLETOKEN_SELECTION_REPLAY") {
        use std::io::Read;
        let file = std::fs::File::open(path).expect("open replay fixture");
        let meta = file.metadata().unwrap();
        assert!(meta.is_file() && meta.len() <= 16 << 20);
        serde_json::from_reader(file.take(16 << 20)).expect("local replay JSON")
    } else {
        json!([{
            "device":device(),"modelId":"qwen4-35b-a3b","ctx":32768,
            "rows":[{"key":"qwen-nv","status":"estimated","reason":"NATIVE_FITS",
                "gpuBytes":8*GIB,"ramBytes":0,"ssdBytes":0,"effectiveContext":32768},
                {"key":"qwen-q4","status":"blocked","reason":"RESOURCE_INSUFFICIENT"}]
        }])
    };
    let data = super::super::bundled();
    let mut summary = Vec::new();
    for input in inputs.as_array().expect("array of recorded plans") {
        let d = &input["device"];
        let target = d["runtime_target"].as_str().expect("recorded platform");
        let cc =
            u32::try_from(d["cc_major"].as_u64().unwrap() * 10 + d["cc_minor"].as_u64().unwrap())
                .unwrap();
        let mut i = intent();
        i.model_id = match &input["modelId"] {
            Value::Null => None,
            model => Some(model.as_str().unwrap().to_owned()),
        };
        i.quant = input["quant"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        i.ctx_tokens = u32::try_from(input["ctx"].as_u64().unwrap()).unwrap();
        i.max_decode = 0;
        let mut candidates = Vec::new();
        let mut facts = HashMap::new();
        for row in input["rows"].as_array().expect("recorded planner rows") {
            let (idx, profile) = data
                .profiles
                .iter()
                .enumerate()
                .find(|(_, p)| p.key == row["key"])
                .expect("reviewed bundled profile");
            let model = &data.models[&profile.family].id;
            if !exact_intent(&i, model, &profile.quant)
                || !super::super::legacy_compatible(profile, cc, d, target)
                || !super::super::supports_intent(profile, d, i.ctx_tokens, &[])
            {
                continue;
            }
            let (weights, bytes, assets) = weight_identity(&data, profile);
            let mut c = choice(&profile.key, model, idx);
            c.cc = cc;
            c.tier = profile.default_gib;
            c.quant = profile.quant.clone();
            c.engine = profile.engine.clone();
            c.family = profile.family.clone();
            c.weights_digest = weights;
            c.assets = assets;
            c.weight_bytes = bytes;
            c.runtime_digest.clear();
            c.program_digest.clear();
            c.reviewed_build = row["buildSha256"].as_str().map(str::to_owned);
            c.plan = Value::Object(Default::default());
            plan(&mut c, row.clone(), &i, d);
            let installed = row["installed"] == true;
            facts.insert(
                c.key.clone(),
                Facts {
                    model_bytes: Some(if installed { 0 } else { bytes }),
                    component_bytes: Some(0),
                    installed,
                    ..Default::default()
                },
            );
            candidates.push(c);
        }
        let automatic = i.model_id.is_none();
        let rows = candidates.len();
        let reverse = automatic.then(|| {
            let represented: BTreeSet<_> = candidates.iter().map(|c| &c.model_id).collect();
            assert_eq!(represented.len(), data.models.len());
            let reversed = candidates.iter().rev().cloned().collect();
            rank(&i, d, reversed, &facts, &input["evidence"]).unwrap()
        });
        let decision = rank(&i, d, candidates, &facts, &input["evidence"]).unwrap();
        assert_eq!(decision.choices.len() + decision.rejected.len(), rows);
        if let Some(reverse) = reverse {
            let order = |ranked: &Decision| {
                ranked
                    .choices
                    .iter()
                    .map(|c| (c.key.clone(), c.binding_digest.clone(), c.basis.clone()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(order(&decision), order(&reverse));
        }
        let chosen = decision.choices.first().expect("no usable profile");
        let result = runnable(chosen, &i, d, false);
        assert!(result.is_ok(), "selected profile failed review: {result:?}");
        summary.push(
            json!({"chosen":chosen.key,"status":chosen.plan["status"],"basis":chosen.basis,
            "eligible":decision.choices.len(),"blocked":decision.rejected.len()}),
        );
    }
    assert!(!summary.is_empty());
    println!("SELECTION_REPLAY {}", Value::Array(summary));
}
