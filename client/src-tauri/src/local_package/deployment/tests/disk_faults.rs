//! Offline disk fault injection using catalog metadata and tiny local prefixes.
use super::{audit, components, planning, selection, weights, Choice};
use crate::{local_package, setup};
use serde_json::{json, Value};
use std::{collections::HashMap, fs, path::Path};

#[test]
fn sparse_preflight_errors_do_not_trigger_weight_downloads_or_network_diagnostics() {
    let intent = super::intent();
    let device = json!({"inventory":{"fingerprint":"b".repeat(64)}, "unified_memory":false,
        "vram_usable":8u64<<30,"ram_usable":4u64<<30,"vram_total":16u64<<30,"ram_total":32u64<<30});
    let mut reasons = audit::Reasons::default();
    let blocked = |key, reason, gap| {
        let mut fields = json!({"status":"blocked","reason":reason});
        if gap > 0 {
            fields["metadataGapBytes"] = Value::from(gap);
        }
        Choice::inventory_fixture(key, &intent, &device, fields)
    };
    let rows = vec![
        blocked("one", "DISK_SPACE", 1000u64),
        blocked("two", "DISK_SPACE", 300),
        blocked("three", "DISK_UNAVAILABLE", 0),
    ];
    let facts = HashMap::new();
    let (available, _) =
        planning::available_candidates(rows, &facts, &HashMap::new(), &mut reasons);
    let decision = selection::rank(&intent, &device, available, &facts, &Value::Null).unwrap();
    assert!(decision.choices.is_empty());
    assert_eq!(reasons.metadata_gap_bytes, Some(300));
    assert_eq!(decision.rejected[0].1, "DISK_SPACE");
    assert_eq!(decision.rejected[2].1, "DISK_UNAVAILABLE");
    assert_eq!(
        super::preview_error("DISK_SPACE", reasons.metadata_gap_bytes),
        json!({"code":"DISK_SPACE", "metadataGapBytes":300})
    );
    assert_eq!(
        super::preview_error("DISK_UNAVAILABLE", reasons.metadata_gap_bytes),
        "DISK_UNAVAILABLE"
    );
    assert_eq!(
        super::preview_error("DISK_SPACE", Some(u64::MAX)),
        "DISK_SPACE"
    );
}

#[test]
fn host_reclaims_only_its_private_planning_files_even_without_a_python_exit_handler() {
    let mut cmd = std::process::Command::new("unused");
    let work = local_package::planning_workspace(&mut cmd).unwrap();
    let private = work.path().to_owned();
    for var in ["TMPDIR", "TEMP", "TMP"] {
        assert!(cmd
            .get_envs()
            .any(|(k, v)| k == var && v == Some(private.as_os_str())));
    }
    let keep = tempfile::tempdir().unwrap();
    let good = keep.path().join("verified");
    fs::write(&good, b"cached").unwrap();
    fs::write(private.join("plan.basalt"), b"incomplete").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&good, private.join("external")).unwrap();
    drop(work);
    assert!(!private.exists());
    assert_eq!(fs::read(&good).unwrap(), b"cached");
    #[cfg(unix)]
    for code in [libc::ENOSPC, libc::EDQUOT] {
        assert_eq!(
            local_package::planning_storage_error(std::io::Error::from_raw_os_error(code)),
            "DISK_SPACE"
        );
    }
    #[cfg(windows)]
    for code in [39, 112, 1295, 1816] {
        assert_eq!(
            local_package::planning_storage_error(std::io::Error::from_raw_os_error(code)),
            "DISK_SPACE"
        );
    }
}

// Vary only the aggregate inventory observed by ranking and preview. These
// fixtures are never passed to file preparation, verification or launch.
fn cost(
    source: &weights::Inventory,
    verified: bool,
    missing: u64,
    component: u64,
    free: u64,
) -> planning::Cost {
    let mut model = source.clone();
    model.ready = verified;
    model.remaining = missing;
    model.required_bytes = missing;
    let component = components::Status {
        ready: component == 0,
        remaining: component,
        restart: component,
        installed_bytes: 2 * component,
        required_bytes: 3 * component,
        available: Some(free),
        same_model_volume: Some(true),
        same_temp_volume: Some(true),
    };
    planning::Cost {
        gap: planning::peak(missing, Some(free), &component).unwrap(),
        model,
        component,
        prepare_bytes: 0,
        reviewed_change: false,
        available: Some(free),
    }
}

#[test]
fn when_nothing_fits_only_the_smallest_eligible_peak_deficits_compete() {
    let tmp = tempfile::tempdir().unwrap();
    let source = weights::inventory(&files().0, tmp.path()).unwrap();
    let intent = super::intent();
    let gib = 1u64 << 30;
    let device = json!({"inventory":{"fingerprint":"c".repeat(64)},"unified_memory":false,
        "vram_usable":8*gib,"ram_usable":4*gib,"vram_total":16*gib,"ram_total":32*gib});
    let row = |key| Choice::inventory_fixture(key, &intent, &device, json!({"installed":false}));
    let free = gib;
    // An update with the fewest bytes to download can still have a large
    // installation peak. A failed candidate must not set the target either.
    let costs: HashMap<String, _> = HashMap::from([
        ("large".into(), cost(&source, false, 5 * gib, 0, free)),
        ("update".into(), cost(&source, true, 0, gib, free)),
        ("failed".into(), cost(&source, false, free + 1, 0, free)),
        ("model".into(), cost(&source, false, 2 * gib, 0, free)),
        ("mixed".into(), cost(&source, false, gib, gib / 2, free)),
    ]);
    let mut facts: HashMap<String, _> = costs
        .iter()
        .map(|(key, item)| (key.clone(), item.inventory_facts()))
        .collect();
    facts.get_mut("failed").unwrap().failed = true;
    for keys in [
        ["large", "failed", "update", "model", "mixed"],
        ["mixed", "model", "update", "failed", "large"],
    ] {
        let mut reasons = audit::Reasons::default();
        let (rows, error) = planning::available_candidates(
            keys.into_iter().map(row).collect(),
            &facts,
            &costs,
            &mut reasons,
        );
        assert_eq!(error, None);
        for key in ["large", "update"] {
            assert!(reasons
                .rejected
                .contains(&(key.into(), "DISK_SPACE".into())));
        }
        let decision = selection::rank(&intent, &device, rows, &facts, &Value::Null).unwrap();
        assert_eq!(
            decision.rejected,
            [("failed".into(), "PREVIOUS_FAILURE".into())]
        );
        assert_eq!(decision.choices.len(), 2);
        for c in decision.choices {
            let selected = &costs[&c.key];
            assert_eq!(selected.gap.total(), gib);
            assert_eq!(selected.require_room().unwrap_err(), "DISK_SPACE");
        }
    }
    // A batch constrained to a single package must keep its own deficit.
    let (only, _) = planning::available_candidates(
        vec![row("large")],
        &facts,
        &costs,
        &mut audit::Reasons::default(),
    );
    assert_eq!(costs[&only[0].key].gap.total(), 4 * gib);
}

#[test]
fn a_live_memory_conflict_cannot_hide_the_missing_disk_space_or_force_a_download() {
    let tmp = tempfile::tempdir().unwrap();
    let source = weights::inventory(&files().0, tmp.path()).unwrap();
    let intent = super::intent();
    let gib = 1u64 << 30;
    let d = json!({"inventory":{"fingerprint":"b".repeat(64)},"unified_memory":false,
        "vram_usable":8*gib,"ram_usable":4*gib,"vram_total":16*gib,"ram_total":32*gib});
    let row = |key, patch| Choice::inventory_fixture(key, &intent, &d, patch);
    let short = row("new", json!({"installed":false}));
    let prior = row("prior", json!({"ramBytes":4*gib+1}));
    assert_eq!(prior.plan["reason"], "RESOURCE_SNAPSHOT_CONFLICT");
    let failed = row("failed", json!({}));
    let limited = row(
        "limit",
        json!({"status":"blocked","reason":"RESOURCE_LIMIT"}),
    );
    let pending = row(
        "repair",
        json!({"status":"unknown","reason":"COMPONENT_PENDING",
        "gpuBytes":null,"ramBytes":null,"effectiveContext":null,"installed":false}),
    );
    let coarse = row(
        "coarse",
        json!({"status":"unknown","reason":"MUSE_COARSE_FIT",
        "gpuBytes":8*gib+1,"reference":true}),
    );
    let free = source.total - 17;
    let local = cost(&source, true, 0, 0, free);
    let costs: HashMap<String, _> = HashMap::from([
        ("new".into(), cost(&source, false, source.total, 0, free)),
        ("prior".into(), local.clone()),
        ("failed".into(), local.clone()),
        ("coarse".into(), local),
        ("repair".into(), cost(&source, true, 0, 65536, free)),
    ]);
    let mut facts: HashMap<_, _> = costs
        .iter()
        .map(|(key, item)| (key.clone(), item.inventory_facts()))
        .collect();
    facts.get_mut("failed").unwrap().failed = true;
    facts.get_mut("prior").unwrap().previous_model = true;
    let assess = |rows| {
        let mut reasons = audit::Reasons::default();
        let (available, first) = planning::available_candidates(rows, &facts, &costs, &mut reasons);
        let decision = selection::rank(&intent, &d, available, &facts, &Value::Null).unwrap();
        reasons.rejected.extend(decision.rejected);
        (decision.choices, reasons.rejected, first)
    };
    let (choices, _, first) = assess(vec![prior.clone()]);
    assert!(choices.is_empty());
    assert_eq!(first.as_deref(), Some("RESOURCE_SNAPSHOT_CONFLICT"));
    let base = vec![prior, failed, limited, short];
    let (choices, rejected, _) = assess(base.clone());
    assert_eq!(choices.len(), 1);
    assert_eq!(choices[0].key, "new");
    for (key, why) in [
        ("prior", "RESOURCE_SNAPSHOT_CONFLICT"),
        ("failed", "PREVIOUS_FAILURE"),
        ("limit", "RESOURCE_LIMIT"),
    ] {
        assert!(rejected.contains(&(key.into(), why.into())));
    }
    let chosen = &costs[&choices[0].key];
    assert_eq!(chosen.gap.total(), 17);
    assert_eq!(chosen.require_room().unwrap_err(), "DISK_SPACE");
    for local in [pending, coarse] {
        let mut mixed = base.clone();
        mixed.push(local.clone());
        let (choices, rejected, _) = assess(mixed);
        assert_eq!(choices.len(), 1);
        assert_eq!(choices[0].key, local.key);
        assert_eq!(choices[0].plan["status"], "unknown");
        assert!(rejected.contains(&("new".into(), "DISK_SPACE".into())));
        let winner = &costs[&local.key];
        assert_eq!(winner.model.remaining, 0);
        assert!(winner.remaining() <= 65536);
        assert!(winner.require_room().is_ok());
        assert!(facts[&local.key].weights_ready);
        assert_eq!(facts[&local.key].installed, local.key == "coarse");
        assert_eq!(winner.preview_plan(&local)["installed"], true);
        assert_eq!(local.plan["installed"], local.key == "coarse");
    }
    let unverified = cost(&source, false, 0, 0, free);
    assert_eq!(unverified.remaining(), 0);
    assert!(!unverified.inventory_facts().weights_ready);
    assert_eq!(unverified.preview_plan(&base[0])["installed"], false);
}

fn files() -> (String, Vec<String>) {
    let data = local_package::bundled();
    let profile = data
        .profiles
        .iter()
        .find(|p| p.files.len() >= 2 && p.files.iter().all(|f| data.assets[f].bytes > 64))
        .unwrap();
    (
        profile.key.clone(),
        local_package::files_for(&data, &profile.key),
    )
}

fn prefix(root: &Path, file: &str, data: &[u8]) {
    let part = root.join(format!("{file}.part"));
    fs::create_dir_all(part.parent().unwrap()).unwrap();
    fs::write(part, data).unwrap();
}

#[test]
fn changing_model_roots_never_combines_prefixes_or_uses_foreign_markers() {
    let tmp = tempfile::tempdir().unwrap();
    let (key, files) = files();
    let old = tmp.path().join("old model root");
    let new = tmp.path().join("current model root");
    prefix(&old, &files[0], b"prefix");
    prefix(&new, &files[1], b"second");
    let prior = weights::inventory(&key, &old).unwrap();
    let current = weights::inventory(&key, &new).unwrap();
    assert_eq!(prior.remaining, current.remaining);
    assert_eq!(current.remaining, current.total - 6);
    assert_eq!(current.required_bytes, current.remaining);
    assert_eq!(current.path, new.join(&files[0]));
    assert_ne!(prior, current);
    assert!(!prior.ready && !current.ready);

    // A sidecar without a matching final file does not complete a shard.
    let path = new.join(format!("{}.sha256", files[1]));
    fs::write(&path, b"unverified").unwrap();
    assert_eq!(weights::inventory(&key, &new).unwrap(), current);
    let untouched = fs::read(old.join(format!("{}.part", files[0]))).unwrap();
    assert_eq!(untouched, b"prefix");
    assert_eq!(fs::read(path).unwrap(), b"unverified");
}

#[test]
fn changed_space_before_conversion_is_charged_only_to_the_correct_volume() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("models");
    let (key, files) = files();
    prefix(&root, &files[0], b"partial");
    let model = weights::inventory(&key, &root).unwrap();
    let free = setup::volume_space(&root).unwrap();
    // Model the conversion peak above this volume's actual available quota.
    // No allocation, download or temporary disk exhaustion is necessary.
    let prepare = free.saturating_sub(model.required_bytes) + 1;
    let required = model.required_bytes + prepare;
    let mut c = components::Status {
        ready: false,
        remaining: 8,
        restart: 16,
        installed_bytes: 1024,
        required_bytes: 1032,
        available: Some(free),
        same_model_volume: setup::same_volume(&root, tmp.path()),
        same_temp_volume: Some(true),
    };
    assert_eq!(c.same_model_volume, Some(true));
    let gap = planning::peak(required, Some(free), &c).unwrap();
    assert_eq!(gap.total(), required + 1024 - free);
    let cost = planning::Cost {
        model: model.clone(),
        component: c.clone(),
        prepare_bytes: prepare,
        reviewed_change: false,
        gap,
        available: Some(free),
    };
    assert_eq!(cost.require_room().unwrap_err(), "DISK_SPACE");
    assert_eq!(cost.remaining(), model.remaining + 8);
    c.same_model_volume = Some(false);
    c.available = Some(1031);
    assert_eq!(
        planning::peak(required, Some(free), &c).unwrap().total(),
        required - free + 1
    );
    c.same_model_volume = None;
    assert_eq!(
        planning::peak(required, Some(free), &c).unwrap_err(),
        "DISK_UNAVAILABLE"
    );
    assert_eq!(weights::inventory(&key, &root).unwrap(), model);
}

#[test]
fn conflicting_files_cannot_be_treated_as_empty_model_directories() {
    let tmp = tempfile::tempdir().unwrap();
    let (key, files) = files();
    let root = tmp.path().join("models");
    // An as-yet absent install directory may use the parent's quota.
    assert!(setup::volume_space(&root).is_ok());
    fs::write(&root, b"preserve").unwrap();
    assert!(setup::volume_space(&root).is_err());
    assert!(weights::inventory(&key, &root).is_err());
    assert_eq!(fs::read(&root).unwrap(), b"preserve");
    let another = tmp.path().join("different models");
    let conflict = another.join(format!("{}.part", files[1]));
    fs::create_dir_all(&conflict).unwrap();
    assert!(weights::inventory(&key, &another).is_err());
    assert!(conflict.is_dir());
}

#[cfg(unix)]
#[test]
fn linked_partial_cannot_borrow_progress_from_another_directory() {
    use std::os::unix::fs::symlink;
    let tmp = tempfile::tempdir().unwrap();
    let (key, files) = files();
    let old = tmp.path().join("old");
    let new = tmp.path().join("new");
    prefix(&old, &files[0], b"existing");
    let name = format!("{}.part", files[0]);
    let part = new.join(&name);
    fs::create_dir_all(part.parent().unwrap()).unwrap();
    symlink(old.join(&name), part).unwrap();
    assert!(weights::inventory(&key, &new).is_err());
    assert_eq!(fs::read(old.join(name)).unwrap(), b"existing");
    let missing = tmp.path().join("unavailable");
    symlink(tmp.path().join("missing-volume"), &missing).unwrap();
    assert!(setup::volume_space(&missing.join("models")).is_err());
}
