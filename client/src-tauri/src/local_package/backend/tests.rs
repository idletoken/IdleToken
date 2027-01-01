use super::*;

const TARGET: &str = "linux-x64";
const MIB: u64 = 1 << 20;

fn raw() -> Value {
    json!({
        "api":2, "engine":"third", "shared":null, "features":["text","tools"],
        "contexts":[32768,409600], "programSha256":"1".repeat(64), "enforcesLimits":true,
        "device":{"kind":"cpu","api":"cpu","abi":"gnu","isa":["sse2","avx2"]},
    })
}

fn ext(v: &Value) -> Extension {
    let e: Extension = serde_json::from_value(v.clone()).unwrap();
    assert!(e.valid("ext_third", v, TARGET));
    e
}

fn profile() -> Profile {
    serde_json::from_value(json!({
        "key":"fixture", "family":"qwen", "engine":"third", "quant":"Q4", "files":["synthetic"],
        "component":"ext_third","contexts":[32768,409600],"devices":["cpu"],
        "parameters":{"batch":128, "temperature":0.0}
    }))
    .unwrap()
}

fn probe() -> Value {
    json!({
        "hostname":"never-forward", "hw_status":1,"runtime_target":TARGET,"os":"linux","cpu_count":4,
        "ram_usable":256*MIB,"ram_total":2_000_000_000u64,
        "inventory":{
            "schema":2,"fingerprint":"2".repeat(64),"arch":"x64","abi":"gnu","isa":["sse2","avx2","fma"],
            "devices":[{
                "targetId":"cpu0","kind":"cpu","api":"cpu","vendor":"generic","driver":"",
                "architecture":"x64","memoryPool":"host","memoryBytes":2_000_000_000u64,"usableBytes":256*MIB
            }]
        }
    })
}

fn request(p: &Profile, e: &Extension, snap: &Value, full: bool) -> Result<Request, String> {
    Request::new(
        p,
        "fixture-model",
        e,
        snap,
        TARGET,
        409600,
        96,
        64,
        0,
        &"3".repeat(64),
        &"4".repeat(64),
        true,
        full,
    )
}

fn row(req: &Request) -> Value {
    let x = &req.0;
    json!({
        "api":2,"kind":x["target"]["kind"],"key":x["key"],"targetId":x["targetId"],
        "deviceFingerprint":x["deviceFingerprint"],"buildSha256":x["programSha256"],
        "packageSha256":x["packageSha256"],"status":"estimated","reason":"NATIVE_FITS",
        "installed":true, "configurationSha256":"5".repeat(64), "features":x["features"],
        "effectiveContext":x["ctx"],"effectiveQuant":x["quant"], "effectiveParameters":x["parameters"],
        "limitsEnforced":true,"maxVramMb":x["maxVramMb"],"maxRamMb":x["maxRamMb"],
        "ramBytes":64*MIB, "gpuBytes":null,"threads":4,"ssdBytes":0,
    })
}

#[test]
fn strict_protocol_separation_and_signed_capabilities() {
    let v1 = json!({"api":1,"engine":"strata","cc":[70],"shared":"cuda12","programSha256":"1".repeat(64)});
    let legacy = ext(&v1);
    assert!(!legacy.valid("ext_forbidden-id", &v1, TARGET));
    let reject = |v: Value| {
        assert!(
            !serde_json::from_value::<Extension>(v.clone())
                .is_ok_and(|x| x.valid("ext_test", &v, TARGET)),
            "{v}"
        )
    };
    for (k, v) in [
        ("api", json!(2)),
        ("features", json!([])),
        ("contexts", json!([])),
        ("cc", json!([70, 70])),
        ("engine", json!("third")),
        ("shared", json!("cuda13")),
        ("fixedBuilds", json!([])),
        ("device", Value::Null),
    ] {
        let mut x = v1.clone();
        x[k] = v;
        reject(x);
    }
    let v2 = raw();
    for (k, v) in [
        ("cc", json!([])),
        ("api", json!(3)),
        ("features", json!(["vision"])),
        ("features", json!(["text", "text"])),
        ("features", json!(["text", "unknown"])),
        ("contexts", json!([400000])),
        ("contexts", json!([8192, 8192])),
        ("shared", json!("cuda12")),
        ("shared", json!("common_wrong")),
        ("fixedBuilds", json!(["1".repeat(64)])),
        ("fixedBuilds", json!(["2".repeat(64), "2".repeat(64)])),
        ("argv", json!(["--extra"])),
        ("programSha256", json!("A".repeat(64))),
    ] {
        let mut x = v2.clone();
        x[k] = v;
        reject(x);
    }
    for (k, v) in [
        ("kind", json!("discrete")),
        ("vendor", Value::Null),
        ("abi", json!("msvc")),
        ("isa", json!(["neon"])),
        ("isa", json!(["avx2", "avx2"])),
        ("architecture", json!("x64")),
        ("minMemoryBytes", json!(1u64 << 53)),
        ("minDriver", json!("600")),
    ] {
        let mut x = v2.clone();
        x["device"][k] = v;
        reject(x);
    }
    let e = ext(&v2);
    let mut p = profile();
    assert!(e.permits(&p));
    p.features = vec!["vision".into()];
    assert!(!e.permits(&p));
    p.features.clear();
    p.contexts.push(8192);
    assert!(!e.permits(&p));
}

#[test]
fn cpu_target_without_a_legacy_gpu_and_without_synthetic_cc() {
    let e = ext(&raw());
    let p = profile();
    let s = probe();
    let req = request(&p, &e, &s, true).unwrap();
    assert_eq!(req.0["features"], json!(["text"]));
    assert_eq!(req.0["parameters"], json!({"batch":128,"temperature":0.0}));
    assert!(req.0.get("cc").is_none());
    assert!(!req.0.to_string().contains("never-forward"));
    let mut answer = row(&req);
    answer["privateDebug"] = "never-forward".into();
    let checked = req.response(&answer, 10).unwrap();
    assert!(checked.get("privateDebug").is_none());
    assert_eq!(checked["vision"], false);
    let (binding, message) = req.clone().launch(&checked, 10).unwrap();
    assert_eq!(binding, format!("cpu0,{},0,0,67108864", "2".repeat(64)));
    assert_eq!(
        serde_json::from_str::<Value>(&message).unwrap()["operation"],
        "start"
    );
    assert!(request(&p, &e, &s, false)
        .unwrap()
        .launch(&checked, 10)
        .is_err());
    let mut stale = s.clone();
    stale["ram_usable"] = json!(63 * MIB);
    stale["inventory"]["devices"][0]["usableBytes"] = json!(63 * MIB);
    assert!(request(&p, &e, &stale, true)
        .unwrap()
        .launch(&checked, 10)
        .is_err());
    for (k, v) in [
        ("isa", json!(["sse2"])),
        ("isa", json!(["sse2", "avx2", "neon"])),
        ("abi", json!("musl")),
        ("fingerprint", json!("bad")),
        ("arch", json!("arm64")),
        ("schema", json!(1)),
    ] {
        let mut x = s.clone();
        x["inventory"][k] = v;
        assert!(e.binding(&x, TARGET).is_err());
    }
    for (k, v) in [("cpu_count", 1u64 << 32), ("ram_total", 1u64 << 53)] {
        let mut x = s.clone();
        x[k] = v.into();
        if k == "ram_total" {
            x["inventory"]["devices"][0]["memoryBytes"] = v.into();
        }
        assert!(e.binding(&x, TARGET).is_err());
    }
    let mut no = raw();
    no["enforcesLimits"] = false.into();
    assert_eq!(
        request(&p, &ext(&no), &s, true).err().unwrap(),
        "RESOURCE_LIMIT_UNSUPPORTED"
    );
}

#[test]
fn cpu_target_preserves_unique_binding_on_an_ambiguous_cuda_host() {
    let mut s = probe();
    // NVML found multiple adapters. A bare CUDA ordinal is ambiguous,
    // so the probe deliberately publishes no selected GPU or CUDA CC.
    s["hw_status"] = json!(5);
    s["cuda_device_count"] = json!(2);
    s["cc_major"] = json!(0);
    s["cc_minor"] = json!(0);
    assert!(!legacy_bound(&s, 0, TARGET));
    let req = request(&profile(), &ext(&raw()), &s, true).unwrap();
    assert_eq!(req.0["targetId"], "cpu0");
    assert!(req.0.get("cc").is_none());
    let checked = req.response(&row(&req), 10).unwrap();
    assert_eq!(
        req.launch(&checked, 10).unwrap().0,
        format!("cpu0,{},0,0,67108864", "2".repeat(64))
    );
}

#[test]
fn cpu_contracts_match_the_exact_host_target_and_os_enabled_isa() {
    for (os, arch, abi, feature, foreign_abi) in [
        ("macos", "arm64", "darwin", "neon", "gnu"),
        ("linux", "arm64", "gnu", "dotprod", "musl"),
        ("linux", "arm64", "musl", "neon", "gnu"),
        ("windows", "x64", "gnu", "avx2", "msvc"),
        ("windows", "x64", "msvc", "sse2", "gnu"),
    ] {
        let target = format!("{os}-{arch}");
        let mut v = raw();
        v["device"]["abi"] = abi.into();
        v["device"]["isa"] = json!([feature]);
        let e: Extension = serde_json::from_value(v.clone()).unwrap();
        assert!(e.valid("ext_demo", &v, &target));
        let mut s = probe();
        s["runtime_target"] = target.clone().into();
        s["os"] = os.into();
        s["inventory"]["arch"] = arch.into();
        s["inventory"]["abi"] = abi.into();
        s["inventory"]["isa"] = json!([feature]);
        s["inventory"]["devices"][0]["architecture"] = arch.into();
        assert_eq!(e.binding(&s, &target).unwrap().target.target_id, "cpu0");
        for (key, changed) in [
            ("abi", json!(foreign_abi)),
            ("isa", json!([])),
            ("isa", json!(["avx2", "dotprod"])),
        ] {
            let mut other = s.clone();
            other["inventory"][key] = changed;
            assert!(e.binding(&other, &target).is_err());
        }
        s["runtime_target"] = "unknown".into();
        assert!(e.binding(&s, &target).is_err());
    }
}

#[test]
fn refuse_unbound_or_oversubscribed_native_answers() {
    let req = request(&profile(), &ext(&raw()), &probe(), true).unwrap();
    let original = row(&req);
    for (k, v) in [
        ("cc", json!(0)),
        ("threads", json!(0)),
        ("threads", json!(5)),
        ("gpuBytes", json!(0)),
        ("ramBytes", json!(64 * MIB + 1)),
        ("ssdBytes", json!(11)),
        ("api", json!(1)),
        ("key", json!("other")),
        ("kind", json!("integrated")),
        ("targetId", json!("cpu1")),
        ("deviceFingerprint", json!("a".repeat(64))),
        ("features", json!(["text", "vision"])),
        ("status", json!("ready")),
        ("effectiveContext", json!(32768)),
        ("effectiveQuant", json!("Q8")),
        ("effectiveParameters", json!({"batch":256})),
        ("installed", json!(false)),
        ("limitsEnforced", json!(false)),
        ("maxVramMb", json!(0)),
        ("maxRamMb", json!(0)),
        ("buildSha256", json!("f".repeat(64))),
        ("configurationSha256", json!("bad")),
        ("packageSha256", json!("f".repeat(64))),
        ("required", json!(["unsupported"])),
    ] {
        let mut x = original.clone();
        x[k] = v;
        assert!(req.response(&x, 10).is_err(), "{k}");
    }
    let mut blocked = original.clone();
    blocked["status"] = "blocked".into();
    assert!(req.response(&blocked, 10).unwrap()["ramBytes"].is_null());
    assert!(req.clone().launch(&blocked, 10).is_err());
    let d = review_digest(&original);
    for k in [
        "configurationSha256",
        "effectiveParameters",
        "deviceFingerprint",
        "buildSha256",
        "effectiveContext",
        "threads",
        "ramBytes",
        "limitsEnforced",
        "targetId",
        "features",
    ] {
        let mut changed = original.clone();
        changed[k] = Value::Null;
        assert_ne!(review_digest(&changed), d, "{k}");
    }
}

#[test]
fn metal_driver_floor_is_numeric_macos_version_independent_of_build_identity() {
    const MAC: &str = "macos-arm64";
    let mut rule = raw();
    rule["shared"] = "metal".into();
    rule["device"] = json!({"kind":"unified","api":"metal","abi":"darwin","isa":["neon"],
        "vendor":"apple","architectures":["apple7"],"minDriver":"15.10.2"});
    let e: Extension = serde_json::from_value(rule.clone()).unwrap();
    assert!(e.valid("ext_third", &rule, MAC));
    let mut s = probe();
    s["runtime_target"] = MAC.into();
    s["os"] = "macos".into();
    s["gpu_vendor"] = "apple".into();
    s["inventory"]["arch"] = "arm64".into();
    s["inventory"]["abi"] = "darwin".into();
    s["inventory"]["isa"] = json!(["neon"]);
    s["inventory"]["devices"] = json!([{"targetId":"metal0","api":"metal","kind":"unified",
        "vendor":"apple","memoryPool":"host","architecture":"apple7","memoryBytes":512*MIB,
        "usableBytes":128*MIB,"driver":""}]);
    for (version, compatible) in [
        ("", false),
        ("24G419", false),
        ("15.9.12", false),
        ("15.10.1", false),
        ("15.10.2", true),
        ("26.0", true),
    ] {
        s["driver_version"] = version.into();
        s["inventory"]["devices"][0]["driver"] = version.into();
        assert!(!metal_evidence_known(&s));
        if compatible {
            assert_eq!(e.binding(&s, MAC).unwrap().target.target_id, "metal0");
        } else {
            assert!(matches!(e.binding(&s, MAC), Err("DRIVER_TOO_OLD")));
        }
    }
    s["inventory"]["metalBuildKnown"] = true.into();
    assert!(metal_evidence_known(&s));
    s["driver_version"] = "".into();
    assert!(!metal_evidence_known(&s));
    s["inventory"]["devices"][0]["driver"] = "".into();
    rule["device"].as_object_mut().unwrap().remove("minDriver");
    let compatible: Extension = serde_json::from_value(rule.clone()).unwrap();
    assert!(compatible.valid("ext_third", &rule, MAC));
    assert!(compatible.binding(&s, MAC).is_ok());
    assert!(!metal_evidence_known(&s));
}

#[test]
fn simulated_accelerators_match_exact_driver_topology_and_abi() {
    for (api, vendor, kind, arch, pool) in [
        ("hip", "amd", "discrete", "gfx1100", "gpu0"),
        ("sycl", "intel", "integrated", "xe1", "host"),
        ("vulkan", "amd", "unified", "gfx1103", "host"),
        ("cuda", "nvidia", "discrete", "sm_120", "gpu0"),
    ] {
        let mut raw = raw();
        raw["device"] = json!({"kind":kind, "api":api, "vendor":vendor, "abi":"gnu",
            "architectures":[arch],"isa":[],"minDriver":"10.9.1","minMemoryBytes":512*MIB});
        raw["shared"] = "common_kernels".into();
        let e = ext(&raw);
        let mut p = profile();
        p.devices = vec![kind.into()];
        let mut s = probe();
        let gpu = json!({"targetId":"accel0","kind":kind,"api":api,"vendor":vendor,"driver":"10.10",
            "architecture":arch,"memoryPool":pool,"memoryBytes":512*MIB,"usableBytes":128*MIB});
        s["inventory"]["devices"]
            .as_array_mut()
            .unwrap()
            .push(gpu.clone());
        let req = request(&p, &e, &s, true).unwrap();
        let mut reply = row(&req);
        reply["gpuBytes"] = json!(64 * MIB);
        if pool == "host" {
            assert!(req.response(&reply, 10).is_err());
            reply["ramBytes"] = Value::Null;
        }
        let valid = req.response(&reply, 10).unwrap();
        assert_eq!(valid["targetId"], "accel0");
        if pool == "host" {
            for (field, bytes) in [("memoryBytes", "ram_total"), ("usableBytes", "ram_usable")] {
                let mut bad = s.clone();
                bad["inventory"]["devices"][1][field] = (s[bytes].as_u64().unwrap() + 1).into();
                assert!(e.binding(&bad, TARGET).is_err());
            }
        }
        reply["gpuBytes"] = json!((if pool == "host" { 64 } else { 96 }) * MIB + 1);
        assert!(req.response(&reply, 10).is_err());
        for (k, v) in [
            ("architecture", json!("unknown")),
            ("vendor", json!("other")),
            ("driver", json!("10.9")),
            ("driver", json!("")),
            ("memoryBytes", json!(512 * MIB - 1)),
        ] {
            let mut bad = s.clone();
            bad["inventory"]["devices"][1][k] = v;
            assert!(e.binding(&bad, TARGET).is_err(), "{api}: {k}");
        }
        s["inventory"]["devices"].as_array_mut().unwrap().push(gpu);
        assert!(e.binding(&s, TARGET).is_err());
        s["inventory"]["devices"][2]["targetId"] = "accel1".into();
        assert_eq!(e.binding(&s, TARGET).err(), Some("AMBIGUOUS_DEVICE"));
    }
}

#[test]
fn mixed_devices_bind_only_one_approved_target_and_preserve_cpu_fallback() {
    let mut s = probe();
    let mut descriptor = raw();
    let context = json!({
        "gpu_vendor":"nvidia","driver_version":"610.88","cc_major":12,"cc_minor":0,
        "cuda_device_count":1,"unified_memory":false,"vram_total":8_000_000_000u64,
        "vram_usable":128*MIB,"hw_status":0
    });
    s.as_object_mut()
        .unwrap()
        .extend(context.as_object().unwrap().clone());
    let cuda = json!({"targetId":"cuda0","api":"cuda","vendor":"nvidia","architecture":"sm_120",
        "kind":"discrete","driver":"610.88","memoryPool":"gpu0","memoryBytes":8_000_000_000u64,
        "usableBytes":128*MIB});
    let mut amd = cuda.clone();
    amd["targetId"] = "hip1".into();
    amd["api"] = "hip".into();
    amd["vendor"] = "amd".into();
    amd["architecture"] = "gfx1100".into();
    amd["memoryPool"] = "gpu1".into();
    let mut integrated = amd.clone();
    integrated["targetId"] = "hip0".into();
    integrated["kind"] = "integrated".into();
    integrated["memoryPool"] = "host".into();
    integrated["memoryBytes"] = json!(512 * MIB);
    integrated["architecture"] = "gfx1103".into();
    s["inventory"]["devices"].as_array_mut().unwrap().extend([
        integrated.clone(),
        amd.clone(),
        cuda.clone(),
    ]);
    assert!(legacy_bound(&s, 120, TARGET));
    for (field, changed) in [
        ("cuda_device_count", json!(2)),
        ("vram_usable", json!(128 * MIB + 1)),
        ("driver_version", json!("610.89")),
        ("gpu_vendor", json!("amd")),
        ("vram_total", json!(7_999_999_999u64)),
    ] {
        let mut drift = s.clone();
        drift[field] = changed;
        assert!(!legacy_bound(&drift, 120, TARGET));
    }
    for device in [&amd, &integrated, &cuda] {
        descriptor["device"] = json!({"abi":"gnu","isa":[],"api":device["api"],
            "kind":device["kind"],"vendor":device["vendor"],"architectures":[device["architecture"]]});
        let binding = ext(&descriptor).binding(&s, TARGET).unwrap();
        assert_eq!(binding.target.target_id, device["targetId"]);
    }
    let mut second = cuda;
    second["targetId"] = "cuda1".into();
    second["memoryPool"] = "gpu2".into();
    s["inventory"]["devices"]
        .as_array_mut()
        .unwrap()
        .insert(0, second);
    assert_eq!(
        ext(&descriptor).binding(&s, TARGET).err(),
        Some("AMBIGUOUS_DEVICE")
    );
    assert!(!legacy_bound(&s, 120, TARGET));
    assert_eq!(
        ext(&raw()).binding(&s, TARGET).unwrap().target.target_id,
        "cpu0"
    );
    s["inventory"]["devices"][0]["architecture"] = "sm_89".into();
    assert_eq!(
        ext(&descriptor)
            .binding(&s, TARGET)
            .unwrap()
            .target
            .target_id,
        "cuda0"
    );
    assert!(!legacy_bound(&s, 120, TARGET));
}
