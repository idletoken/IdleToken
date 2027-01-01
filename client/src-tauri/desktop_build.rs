//! Checked-in source inputs and reproducible, pinned desktop dependencies.
use std::path::{Path, PathBuf};

pub fn require_file(name: &str) {
    let path = Path::new(name);
    let meta = path
        .symlink_metadata()
        .unwrap_or_else(|_| panic!("required file missing: {name}"));
    assert!(
        meta.file_type().is_file() && meta.len() > 0,
        "bad build input: {name}"
    );
    println!("cargo:rerun-if-changed={name}");
}

pub fn sources() -> Vec<String> {
    let names: Vec<_> = include_str!("../local-engine/bootstrap.list")
        .lines()
        .map(str::to_owned)
        .collect();
    assert!(names.iter().any(|n| n == "serve_local.py"));
    assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(names
        .iter()
        .all(|n| n.strip_suffix(".py").is_some_and(|s| !s.is_empty()
            && s.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'))));
    names
}

pub fn bundle(file: &str, extra: &[&str]) {
    let mut names = sources();
    names.extend(extra.iter().map(|name| name.to_string()));
    names.sort();
    names.extend(["runtime.lock.json".to_owned(), "catalog.json".to_owned()]);
    let mut files = String::from("&[");
    for name in names {
        require_file(&format!("../local-engine/{name}"));
        files.push_str(&format!(r#"("{name}", include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../local-engine/{name}")).as_slice()),"#));
    }
    files.push(']');
    std::fs::write(
        PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join(file),
        files,
    )
    .unwrap();
}

pub fn prepare(stage: &str, extra: &[&str]) {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        // Statically link the same atomic job assignment used by the
        // coordinator. There is no new sidecar or runtime input to trust.
        let source = "src/local_package/planner/windows.c";
        require_file(source);
        require_file("../../include/idletoken_local_job.h");
        cc::Build::new()
            .include("../../include")
            .file(source)
            .flag_if_supported("/std:c11")
            .compile("idletoken_planner");
    }
    bundle("adapters.rs", &[]);
    bundle("bootstrap.rs", extra);
    require_file(stage);
    for variable in [
        "IDLETOKEN_RUNTIME_CACHE",
        "IDLETOKEN_RUNTIME_OFFLINE",
        "IDLETOKEN_RUNTIME_ARCHIVE_LIMIT",
        "IDLETOKEN_DISTRIBUTION_TRUST",
    ] {
        println!("cargo:rerun-if-env-changed={variable}");
    }
    // Pin the component index in the host. A writable manifest in a model
    // directory, CDN or download cache can never authorize native code.
    let index = std::path::Path::new("runtime/local/components.json");
    let output =
        std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("components.json");
    let mut pins = Vec::new();
    if matches!(
        std::env::var("CARGO_CFG_TARGET_OS").as_deref(),
        Ok("macos" | "windows" | "linux")
    ) {
        println!("cargo:rerun-if-changed=../local-engine");
        println!("cargo:rerun-if-changed=../../scripts/desktop-kv");
        println!("cargo:rerun-if-changed=../package.json");
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
            // Both inputs change the bytes of the separately distributed engines.
            println!("cargo:rerun-if-changed=../../scripts/windows_release_identity.ps1");
            println!("cargo:rerun-if-changed=icons/icon.ico");
        }
        let root = std::path::Path::new("runtime/local");
        if std::env::var("PROFILE").as_deref() == Ok("release") {
            let target = match std::env::var("TARGET").unwrap().as_str() {
                "aarch64-apple-darwin" => "macos-arm64",
                "aarch64-unknown-linux-gnu" => "linux-arm64",
                "x86_64-unknown-linux-gnu" => "linux-x64",
                "x86_64-pc-windows-gnu" | "x86_64-pc-windows-msvc" => "windows-x64",
                other => panic!("unsupported desktop runtime target {other}"),
            };
            let interpreter = if cfg!(windows) { "python" } else { "python3" };
            // The full assembly imports only the checked-in staging modules
            // and the standard library, including for a reviewed rebuild.
            // Only the ordinary source compiler needs sibling modules on
            // Python's default search path. Isolate both review entry points.
            let flags = if extra.is_empty() && stage == "../local-engine/stage.py" {
                "-B"
            } else {
                "-IBS"
            };
            let status = std::process::Command::new(interpreter)
                .args([flags, stage, "--target", target])
                .status()
                .expect("Python 3 is needed on the desktop build host");
            assert!(status.success(), "local runtime staging failed");
            pins = std::fs::read(index).expect("component index missing from staged runtime");
        } else if !root.exists() {
            std::fs::create_dir_all(root).unwrap();
        }
        if pins.is_empty() {
            println!("cargo:rerun-if-changed=runtime/local/components.json");
            pins = std::fs::read(index).unwrap_or_default();
        }
    }
    std::fs::write(output, pins).unwrap();
    tauri_build::build()
}
