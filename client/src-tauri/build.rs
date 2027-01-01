mod desktop_build;

fn main() {
    const LOCAL: &str = "IDLETOKEN_REVIEWED_LOCAL_SHA256";
    const OTHER: &str = "IDLETOKEN_REVIEWED_STAGE_SHA256";
    for key in [LOCAL, OTHER] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    assert!(
        std::env::var_os(OTHER).is_none(),
        "only an independent local build may supply the reviewed components"
    );
    if std::env::var_os(LOCAL).is_some() {
        assert!(
            std::env::var("PROFILE").as_deref() == Ok("release")
                && matches!(
                    std::env::var("CARGO_CFG_TARGET_OS").as_deref(),
                    Ok("macos" | "windows" | "linux")
                )
                && std::env::var("HOST").expect("native host") == std::env::var("TARGET").expect("target"),
            "reviewed local components require a native release build"
        );
        for file in [
            "tauri.conf.json",
            "Cargo.toml",
            "../../scripts/audit_local.py",
        ] {
            desktop_build::require_file(file);
        }
        println!("cargo:rerun-if-env-changed=IDLETOKEN_DISTRIBUTION");
        println!("cargo:rerun-if-changed=runtime/local");
        println!("cargo:rerun-if-changed=target/release/components");
        desktop_build::prepare("../../scripts/verified_local_stage.py", &[]);
    } else {
        desktop_build::prepare("../local-engine/stage.py", &[]);
    }
}
