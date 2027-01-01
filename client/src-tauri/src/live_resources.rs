//! Read-only resource card. No result here can authorize a launch, change a
//! plan, or be treated as evidence of model performance.
use crate::engine;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::Duration;
use tauri::AppHandle;

#[derive(Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct Measurements {
    #[serde(skip_serializing)]
    parent: u32,
    #[serde(default, skip_serializing)]
    unified: bool,
    ram_available: Option<u64>,
    gpu_available: Option<u64>,
    ram_bytes: Option<u64>,
    gpu_bytes: Option<u64>,
    ssd_bytes: Option<u64>,
    #[serde(default)]
    ssd_partial: bool,
}

#[derive(Deserialize)]
struct Properties {
    resources: Option<Measurements>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Sample {
    pid: Option<u32>,
    started_at: Option<u64>,
    disk_available: Option<u64>,
    #[serde(flatten)]
    measurements: Measurements,
}

fn decode(body: &[u8], pid: u32) -> Option<Measurements> {
    let values = serde_json::from_slice::<Properties>(body).ok()?.resources?;
    let amounts = [
        values.ram_available,
        values.gpu_available,
        values.ram_bytes,
        values.gpu_bytes,
        values.ssd_bytes,
    ];
    (values.parent == pid && amounts.into_iter().flatten().all(|n| n < 1 << 53)).then_some(values)
}

async fn running(run: &engine::LocalRun) -> Option<Measurements> {
    // This property request never enters the inference queue. Neither app
    // credentials nor proxy configuration belong on the private connection.
    let response = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_millis(1250))
        .build()
        .ok()?
        .get(format!("http://127.0.0.1:{}{}", run.port, run.resource_path))
        .header("X-IdleToken-Resources", "1")
        .send()
        .await
        .ok()?;
    if response.status() != 200 || response.content_length()? > 4096 {
        return None;
    }
    decode(&response.bytes().await.ok()?, run.pid)
}

// Hardware snapshots expose the planner's reserved RAM separately. Only
// physical available memory belongs in the user-facing column, including UMA.
fn available(s: &serde_json::Value) -> Measurements {
    let bytes = |key: &str| s[key].as_u64();
    let ram_available = bytes("ram_total")
        .filter(|n| *n > 0)
        .and_then(|total| total.checked_sub(bytes("ram_used_other")?));
    Measurements {
        ram_available,
        gpu_available: bytes("vram_usable").filter(|_| bytes("vram_total").unwrap_or(0) > 0),
        ..Measurements::default()
    }
}

#[tauri::command]
pub(crate) async fn local_resources(
    app: AppHandle,
    model_dir: String,
    ready: bool,
) -> Result<Sample, String> {
    let run = engine::local_run(&app);
    let path = match &run {
        Some(active) => active.directory.clone(),
        None if model_dir.is_empty() => PathBuf::from(crate::weights::weights_default_dir()),
        None => PathBuf::from(model_dir),
    };
    let disk = tauri::async_runtime::spawn_blocking(move || {
        if !path.is_absolute() {
            return None;
        }
        crate::setup::volume_space(&path).ok()
    });
    let mut sample = match &run {
        Some(active) if ready => running(active).await.unwrap_or_default(),
        _ => Measurements::default(),
    };
    // Startup, legacy adapters and a temporarily unavailable driver still
    // get a live hardware reading. Never fill in missing usage from a plan.
    if sample.ram_available.is_none() || (!sample.unified && sample.gpu_available.is_none()) {
        if let Ok(snapshot) = crate::probe_resources(app.clone(), 0, 0).await {
            let raw = available(&snapshot);
            sample.ram_available = sample.ram_available.or(raw.ram_available);
            sample.gpu_available = sample.gpu_available.or(raw.gpu_available);
        }
    }
    let disk_available = disk.await.ok().flatten();
    if engine::local_run(&app) != run {
        return Err("LOCAL_RESOURCE_RUN_CHANGED".into());
    }
    Ok(Sample {
        pid: run.as_ref().map(|r| r.pid),
        started_at: run.as_ref().map(|r| r.started_at),
        disk_available,
        measurements: sample,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn system_free_excludes_no_planner_reserves() {
        let s = available(&json!({"ram_total":64,"ram_used_other":31,"ram_usable":29,
            "vram_total":16,"vram_usable":0,"vram_used_other":15}));
        assert_eq!(s.ram_available, Some(33));
        assert_eq!(s.gpu_available, Some(0));
        assert_eq!(s.gpu_bytes, None);
        assert_eq!(available(&json!({})).ram_available, None);
    }

    #[test]
    fn only_same_run_numeric_measurements_are_forwarded() {
        let body =
            br#"{"resources":{"parent":87,"ramBytes":32000,"ssdBytes":0,"secret":"hidden"}}"#;
        let s = decode(body, 87).unwrap();
        assert_eq!(s.ram_bytes, Some(32000));
        assert_eq!(s.gpu_bytes, None);
        assert_eq!(s.ssd_bytes, Some(0));
        assert!(decode(body, 88).is_none());
        assert!(decode(
            br#"{"resources":{"parent":87,"ramBytes":9007199254740992}}"#,
            87
        )
        .is_none());
        let public = serde_json::to_value(s).unwrap();
        assert!(public.get("secret").is_none() && public.get("parent").is_none());
    }
}
