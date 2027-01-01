//! Readiness is a response from this process run on its own loopback port.
//! The endpoint is public, so no token is sent until instance ownership is
//! established. The client ignores all system proxy and redirect settings.
use super::*;
use std::time::{Duration, Instant};

const LIMIT: usize = 16 * 1024;
const START_TIMEOUT: Duration = Duration::from_secs(15 * 60);
const NOT_READY: &str = "LOCAL_NOT_READY";

pub(super) fn instance() -> Result<String> {
    let mut nonce = [0u8; 16];
    getrandom::getrandom(&mut nonce).map_err(|_| NOT_READY)?;
    Ok(format!("{:032x}", u128::from_be_bytes(nonce)))
}

pub(super) fn verify(
    row: &Value,
    pid: u32,
    id: &str,
    pin: &ServicePin,
    features: &[String],
) -> Result<()> {
    if id.len() != 32
        || row["instance_id"] != id
        || row["pid"] != pid
        || row["api_port"] != pin.api_port
    {
        return Err("PORT_IN_USE".into());
    }
    if row["engine"] != "local"
        || row["engine_state"] != "ready"
        || row["package_key"] != pin.package_key
        || row["model"] != pin.model_id
        || row["quant"] != pin.quant
    {
        return Err("RUNTIME_MISMATCH".into());
    }
    if row["ctx_size"] != pin.ctx_tokens || row["ctx_now"] != pin.ctx_tokens {
        return Err("CONTEXT_MISMATCH".into());
    }
    let actual = row["features"].as_array().ok_or("CAPABILITY_MISMATCH")?;
    if !actual.iter().any(|f| f == "text")
        || (actual.iter().any(|f| f == "vision") && row["vision"] != true)
        || features
            .iter()
            .any(|f| !actual.iter().any(|a| a == f) || (f == "vision" && row["vision"] != true))
    {
        return Err("CAPABILITY_MISMATCH".into());
    }
    Ok(())
}

fn client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_millis(500))
        .timeout(Duration::from_secs(2))
        .build()
        .map_err(|_| NOT_READY.into())
}

async fn stats(client: &reqwest::Client, port: u16) -> Result<Option<Value>> {
    let url = format!("http://127.0.0.1:{port}/idletoken/v1/stats");
    let mut response = match client.get(url).send().await {
        Ok(s) => s,
        Err(err) if err.is_connect() || err.is_timeout() => return Ok(None),
        Err(_) => return Err(NOT_READY.into()),
    };
    if response.status() != reqwest::StatusCode::OK
        || response.content_length().is_some_and(|n| n > LIMIT as u64)
    {
        return Err("PORT_IN_USE".into());
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|_| NOT_READY)? {
        if bytes.len().saturating_add(chunk.len()) > LIMIT {
            return Err("RUNTIME_MISMATCH".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|_| "RUNTIME_MISMATCH".into())
}

/// Before bind, another listener can answer on the proposed port. Refuse
/// malformed replies without permanently blaming an unidentified build.
/// A parsed reply still needs the PID, nonce, port and exact service checks.
async fn initial_stats(http: &reqwest::Client, port: u16) -> Result<Option<Value>> {
    match stats(http, port).await {
        Err(reason) if reason == "RUNTIME_MISMATCH" => Err("PORT_IN_USE".into()),
        result => result,
    }
}

/// A busy service can miss an observation. A redirect, oversized body or
/// malformed response positively contradicts the verified service protocol.
async fn observe_stats(http: &reqwest::Client, port: u16) -> Result<Option<Value>> {
    match tokio::time::timeout(Duration::from_millis(300), stats(http, port)).await {
        Err(_) => Ok(None),
        Ok(Err(reason)) if reason == NOT_READY => Ok(None),
        Ok(result) => result,
    }
}

/// The renderer may only observe the verified run. Read through the same
/// bounded transport as the readiness probe, with no credential or redirect.
pub(crate) async fn renderer_stats(app: &AppHandle, base: &str) -> Result<Value> {
    let run = engine::ready_coord(app).ok_or(NOT_READY)?;
    if !run.local_package || crate::local_authority(base, "")? != format!("127.0.0.1:{}", run.port)
    {
        return Err(CHANGED.into());
    }
    let job = controller().report.job_id;
    let pin = ready_pin(job).ok_or(NOT_READY)?;
    if pin.api_port != run.port {
        return Err(CHANGED.into());
    }
    let data = stats(&client()?, run.port).await?.ok_or(NOT_READY)?;
    verify(&data, run.pid, &run.instance, &pin, &[])?;
    if !engine::ready_coord(app).is_some_and(|now| run.same_run(&now))
        || ready_pin(job).as_ref() != Some(&pin)
    {
        return Err(CHANGED.into());
    }
    visible_stats(data)
}

fn visible_stats(mut data: Value) -> Result<Value> {
    // Do not include process binding nonces or internal identifiers in the
    // webview or exported diagnostics, even when new native fields appear.
    let map = data.as_object_mut().ok_or(NOT_READY)?;
    map.retain(|key, _| {
        matches!(
            key.as_str(),
            "model"
                | "model_label"
                | "quant"
                | "package_key"
                | "engine"
                | "engine_state"
                | "engine_restarts"
                | "pid"
                | "api_port"
                | "vision"
                | "features"
                | "ctx_size"
                | "ctx_now"
                | "kv_cache_k"
                | "kv_cache_v"
                | "requests"
                | "cache_hits"
                | "cached_tokens"
                | "input_tokens"
                | "output_tokens"
                | "seq_slots"
                | "cluster_size"
                | "uptime_s"
                | "queue_depth"
                | "local_waiting"
                | "local_running"
                | "community_running"
                | "last_tok_per_s"
                | "last_prefill_tok_per_s"
                | "last_integrated_request"
                | "integrated_tools"
                | "integrated_vision"
                | "integrated_structured"
        )
    });
    Ok(data)
}

#[test]
fn diagnostics_only_expose_service_fields() {
    let row = serde_json::json!({
        "pid":42, "model":"fixture", "instance_id":"hidden", "private_id":"hidden",
        "token":"hidden", "input_tokens":12, "last_integrated_request":4
    });
    assert_eq!(
        visible_stats(row).unwrap(),
        serde_json::json!({
            "pid":42, "model":"fixture", "input_tokens":12, "last_integrated_request":4
        })
    );
    assert!(visible_stats(serde_json::json!("oversized")).is_err());
}

/// The coordinator counts successful, usable local /apps/ responses only.
/// An internal chat, clipboard copy, health probe or remote reply cannot
/// establish that an application actually depends on this local instance.
const APP_FEATURES: [(&str, &str); 3] = [
    ("integrated_tools", "tools"),
    ("integrated_vision", "vision"),
    ("integrated_structured", "structured"),
];

pub(super) fn covers_use(mask: u8, required: &[String]) -> bool {
    mask < 1 << APP_FEATURES.len()
        && APP_FEATURES
            .iter()
            .enumerate()
            .all(|(i, (_, name))| mask & (1 << i) == 0 || required.iter().any(|f| f == name))
}

#[test]
fn an_unobserved_last_call_can_veto_recovery_but_unused_capabilities_do_not() {
    assert!(covers_use(0, &[]));
    assert!(covers_use(0, &["text".into()]));
    for mask in 1..=7 {
        assert!(!covers_use(mask, &["text".into()]));
        assert!(covers_use(
            mask,
            &["tools".into(), "structured".into(), "vision".into()]
        ));
    }
    assert!(covers_use(5, &["tools".into(), "structured".into()]));
    assert!(!covers_use(5, &["tools".into()]));
    assert!(!covers_use(
        8,
        &["tools".into(), "structured".into(), "vision".into()]
    ));
}

pub(super) fn exit_features(mask: u8, actual: &[String]) -> Result<Vec<String>> {
    if mask >= 1 << APP_FEATURES.len() || !actual.iter().any(|name| name == "text") {
        return Err("CAPABILITY_MISMATCH".into());
    }
    APP_FEATURES
        .iter()
        .enumerate()
        .filter(|(i, _)| mask & (1 << i) != 0)
        .map(|(_, (_, name))| {
            actual
                .iter()
                .find(|f| *f == name)
                .cloned()
                .ok_or_else(|| "CAPABILITY_MISMATCH".into())
        })
        .collect()
}

fn application_use(row: &Value) -> Option<Vec<String>> {
    if row["last_integrated_request"].as_u64()? == 0 {
        return None;
    }
    let mut features = Vec::new();
    for (field, feature) in APP_FEATURES {
        if field == "integrated_structured" && row.get(field).is_none() {
            continue; // earlier coordinator
        }
        if row[field].as_bool()? {
            features.push(feature.to_owned());
        }
    }
    Some(features)
}

pub(super) struct Ready {
    pub run: engine::ManagedCoord,
    pub features: Vec<String>,
    http: reqwest::Client,
    id: String,
    pin: ServicePin,
    next: Instant,
    seen: Option<Vec<String>>,
    complete: bool,
}

impl Ready {
    /// Continue checking the identity even after learning every app feature.
    /// A slow loopback read under load is not proof that a live service has
    /// failed. Only an authoritative contradictory receipt ends the run.
    pub async fn observe(
        &mut self,
        app: &AppHandle,
        journal: &Mutex<distribution::Installation>,
        binding: &str,
    ) -> Result<()> {
        if Instant::now() < self.next {
            return Ok(());
        }
        self.next = Instant::now() + Duration::from_secs(if self.complete { 10 } else { 2 });
        let Some(row) = observe_stats(&self.http, self.pin.api_port).await? else {
            return Ok(());
        };
        verify(&row, self.run.pid, &self.id, &self.pin, &self.features)?;
        if self.complete {
            return Ok(());
        }
        let Some(features) = application_use(&row) else {
            return Ok(());
        };
        if self.seen.as_ref() == Some(&features)
            || verify(&row, self.run.pid, &self.id, &self.pin, &features).is_err()
            || !engine::ready_coord(app).is_some_and(|now| self.run.same_run(&now))
        {
            return Ok(());
        }
        if let Ok(mut install) = journal.lock() {
            if install.application_used(binding, &features).is_ok() {
                self.complete = APP_FEATURES.iter().all(|&(_, feature)| {
                    features.iter().any(|f| f == feature)
                        || !row["features"]
                            .as_array()
                            .is_some_and(|all| all.iter().any(|f| f == feature))
                });
                self.seen = Some(features);
            }
        }
        Ok(())
    }
}

pub(super) async fn wait(
    app: &AppHandle,
    job: &Job,
    pin: &ServicePin,
    features: &[String],
    id: &str,
) -> Result<Ready> {
    let deadline = Instant::now() + START_TIMEOUT;
    let http = client()?;
    loop {
        job.check()?;
        if Instant::now() > deadline
            || !matches!(engine::current_state_str(app), "starting" | "running")
        {
            if engine::review_changed(app, id) {
                return Err("REVIEW_CHANGED".into());
            }
            return Err("TRIAL_FAILED".into());
        }
        if let Some(run) = engine::managed_coord(app) {
            if !run.local_package
                || run.port != pin.api_port
                || run.token.is_empty() == pin.auth_required
            {
                return Err("RUNTIME_MISMATCH".into());
            }
            if let Some(row) = initial_stats(&http, run.port).await? {
                job.check()?;
                verify(&row, run.pid, id, pin, features)?;
                if run.instance != id || !engine::arm_graceful_shutdown(app, &run) {
                    return Err("TRIAL_FAILED".into());
                }
                return Ok(Ready {
                    run,
                    features: row["features"]
                        .as_array()
                        .ok_or("CAPABILITY_MISMATCH")?
                        .iter()
                        .map(|f| {
                            f.as_str()
                                .filter(|s| super::super::identifier(s))
                                .map(str::to_owned)
                                .ok_or("CAPABILITY_MISMATCH")
                        })
                        .collect::<std::result::Result<Vec<_>, _>>()?,
                    http,
                    id: id.to_owned(),
                    pin: pin.clone(),
                    next: Instant::now() + Duration::from_millis(500),
                    seen: None,
                    complete: false,
                });
            }
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn only_successful_local_apps_establish_feature_dependencies() {
        let mut stats = serde_json::json!({"requests": 42, "community_completed": 5,
            "last_integrated_request":0, "integrated_tools":true,"integrated_vision":false});
        assert_eq!(application_use(&stats), None);
        stats["last_integrated_request"] = 12.into();
        assert_eq!(application_use(&stats).unwrap(), ["tools"]);
        stats["integrated_vision"] = true.into();
        assert_eq!(application_use(&stats).unwrap(), ["tools", "vision"]);
        stats["integrated_structured"] = true.into();
        assert_eq!(
            application_use(&stats).unwrap(),
            ["tools", "vision", "structured"]
        );
        stats["integrated_structured"] = 1.into();
        assert_eq!(application_use(&stats), None);
        stats["integrated_structured"] = false.into();
        stats["integrated_tools"] = "unknown".into();
        assert_eq!(application_use(&stats), None);
        stats["integrated_vision"] = false.into();
        stats["integrated_tools"] = false.into();
        assert!(application_use(&stats).unwrap().is_empty());
    }

    #[test]
    fn final_usage_requires_verified_capabilities_of_this_instance() {
        let text = ["text".to_string()];
        assert_eq!(exit_features(0, &text).unwrap(), Vec::<String>::new());
        for unknown in 1..=255 {
            assert!(exit_features(unknown, &text).is_err());
        }
        let all = ["text", "tools", "vision", "structured"].map(str::to_owned);
        assert_eq!(
            exit_features(7, &all).unwrap(),
            ["tools", "vision", "structured"]
        );
        assert_eq!(exit_features(4, &all).unwrap(), ["structured"]);
        assert!(exit_features(7, &all[1..]).is_err());
    }

    #[test]
    fn health_does_not_follow_redirects_or_forward_auth() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let n = conn.read(&mut buf).unwrap();
            let request = std::str::from_utf8(&buf[..n]).unwrap().to_lowercase();
            assert!(request.starts_with("get /idletoken/v1/stats "));
            assert!(!request.contains("authorization:"));
            conn.write_all(
                b"HTTP/1.1 302 Found\r\nLocation: /untrusted\r\nContent-Length: 0\r\n\r\n",
            )
            .unwrap();
        });
        tauri::async_runtime::block_on(async {
            assert_eq!(
                observe_stats(&client().unwrap(), port).await.unwrap_err(),
                "PORT_IN_USE"
            );
        });
        handle.join().unwrap();
    }

    #[test]
    fn unowned_responses_fail_without_disqualifying_the_selected_build() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let large = " ".repeat(LIMIT + 1);
            for reply in [
                "200 OK\r\nContent-Length: 7\r\n\r\ninvalid".to_owned(),
                format!("200 OK\r\nConnection: close\r\n\r\n{large}"),
                format!("200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4001\r\n{large}\r\n0\r\n\r\n"),
                "200 OK\r\nContent-Length: 16385\r\n\r\n".to_owned(),
                "302 Found\r\nLocation: /other\r\nContent-Length: 0\r\n\r\n".to_owned(),
                "200 OK\r\nContent-Length: 2\r\n\r\n{}".to_owned(),
            ] {
                let (mut conn, _) = listener.accept().unwrap();
                let mut buf = [0u8; 2048];
                assert!(conn.read(&mut buf).unwrap() > 0);
                conn.write_all(format!("HTTP/1.1 {reply}").as_bytes()).unwrap();
            }
        });
        tauri::async_runtime::block_on(async {
            let http = client().unwrap();
            for _ in 0..5 {
                assert_eq!(initial_stats(&http, port).await.unwrap_err(), "PORT_IN_USE");
            }
            assert_eq!(
                initial_stats(&http, port).await.unwrap(),
                Some(serde_json::json!({}))
            );
        });
        handle.join().unwrap();
    }

    #[test]
    fn active_observation_tolerates_delay_but_rejects_a_wrong_protocol() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            for reply in [
                "",
                "HTTP/1.1 200 OK\r\nContent-Length: 7\r\n\r\ninvalid",
                "HTTP/1.1 200 OK\r\nContent-Length: 16385\r\n\r\n",
                "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}",
            ] {
                let (mut conn, _) = listener.accept().unwrap();
                let mut buf = [0u8; 2048];
                assert!(conn.read(&mut buf).unwrap() > 0);
                if reply.is_empty() {
                    std::thread::sleep(Duration::from_millis(375));
                } else {
                    conn.write_all(reply.as_bytes()).unwrap();
                }
            }
        });
        tauri::async_runtime::block_on(async {
            let http = client().unwrap();
            assert_eq!(observe_stats(&http, port).await.unwrap(), None);
            assert_eq!(
                observe_stats(&http, port).await.unwrap_err(),
                "RUNTIME_MISMATCH"
            );
            assert_eq!(observe_stats(&http, port).await.unwrap_err(), "PORT_IN_USE");
            assert_eq!(
                observe_stats(&http, port).await.unwrap(),
                Some(serde_json::json!({}))
            );
        });
        handle.join().unwrap();
    }
}
