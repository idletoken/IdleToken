// Prevents an extra console window on Windows in release.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde_json::Value;
use tauri::Manager;
use tauri_plugin_shell::ShellExt;

mod engine;
mod pairing;
mod platform_network;
mod secrets;
mod tray;
mod weights;
mod window;

/// The header every platform request advertises its client version under. Named
/// (not a literal at the call site) so the DIST-07 source contract can prove the
/// tag is present; mirrors `IDLETOKEN_VERSION_HEADER` in client/src/platformHttp.ts
/// and `IDLETOKEN_VERSION_HTTP_HEADER` in the C agent. Used only by the mobile
/// direct-reqwest path; desktop reaches the platform through the agent helper,
/// which stamps the same header itself (platform_network::request).
#[cfg_attr(not(mobile), allow(dead_code))]
const IDLETOKEN_VERSION_HEADER: &str = "X-IdleToken-Version";

/// Set once a quit has been decided (tray "Quit", the front end's quit path,
/// or an OS-level exit request). It is what tells the window's close handler
/// that this close is a real exit rather than "hide to the tray": without it,
/// `app.exit()` triggers a close event that we would then cancel, and the app
/// would refuse to die.
static QUITTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Quit for real, from wherever the request came. Sidecars are stopped by the
/// `RunEvent::Exit` handler at the bottom of this file, which every path here
/// goes through.
pub fn quit(app: &tauri::AppHandle) {
    QUITTING.store(true, std::sync::atomic::Ordering::SeqCst);
    window::remember_geometry(app);
    app.exit(0);
}

/// Quit from the front end (menu/keyboard, and the acceptance channel's
/// `quit:<ms>` directive). Distinct from closing the window, which with
/// "close to tray" on means "keep serving, get out of the way".
#[tauri::command]
fn app_quit(app: tauri::AppHandle) {
    quit(&app);
}

/// "Launch at login", through the OS mechanism for each platform. Kept next to
/// the other window/tray shell concerns because it is the same promise: this
/// machine contributes to the cluster without anyone having to remember to
/// start it.
#[tauri::command]
fn autostart_set(app: tauri::AppHandle, enabled: bool) -> Result<(), String> {
    use tauri_plugin_autostart::ManagerExt;
    let manager = app.autolaunch();
    if manager.is_enabled().map_err(|e| e.to_string())? == enabled {
        return Ok(());
    }
    if enabled {
        manager.enable().map_err(|e| e.to_string())
    } else {
        manager.disable().map_err(|e| e.to_string())
    }
}

/// What the OS actually reports — not what the settings file believes. The two
/// can differ (another tool cleared the registry key, the .desktop file was
/// removed), and the honest answer is the one the OS gives.
#[tauri::command]
fn autostart_get(app: tauri::AppHandle) -> Result<bool, String> {
    use tauri_plugin_autostart::ManagerExt;
    app.autolaunch().is_enabled().map_err(|e| e.to_string())
}

/// The CPU's marketing name, for the dashboard's CPU tile (the engine probe
/// reports only the thread count). Client-side on purpose: reading a brand
/// string needs no engine change, and each platform has a one-step way to it.
/// Empty string = unknown; the UI shows a dash.
#[tauri::command]
fn cpu_name() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        // CPUID brand string, leaves 0x80000002..=0x80000004 (supported by
        // every x86_64 CPU new enough to run this app).
        let mut bytes = Vec::with_capacity(48);
        unsafe {
            for leaf in 0x8000_0002u32..=0x8000_0004 {
                let r = std::arch::x86_64::__cpuid(leaf);
                for v in [r.eax, r.ebx, r.ecx, r.edx] {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let s = String::from_utf8_lossy(&bytes).to_string();
        // Trademark suffixes and padded spacing are noise on a dashboard tile.
        let s = s
            .trim_matches(char::from(0))
            .replace("(R)", "")
            .replace("(TM)", "")
            .replace("(tm)", "");
        let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
        if !s.is_empty() {
            return s;
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        if let Ok(o) = std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
        {
            let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if !s.is_empty() {
                return s;
            }
        }
    }
    String::new()
}

/// Run the native engine's hardware probe as a sidecar and return the parsed
/// JSON report. This is the local RPC boundary between the GUI (web frontend)
/// and the decoupled inference engine (design philosophy 17): the client never
/// links the engine, it launches `idletoken-worker --probe-json` as a separate
/// process and reads one line of JSON back.
///
/// `max_vram_mb` / `max_ram_mb` are the client's usage caps (0 = no cap); they
/// are forwarded so the engine clamps its reported usable values.
#[tauri::command]
async fn probe_resources(
    app: tauri::AppHandle,
    max_vram_mb: u64,
    max_ram_mb: u64,
) -> Result<Value, String> {
    let sidecar = app
        .shell()
        .sidecar("idletoken-worker")
        .map_err(|e| format!("sidecar not found (bundle binaries/idletoken-worker): {e}"))?;

    let mut args: Vec<String> = vec!["--probe-json".into()];
    if max_vram_mb > 0 {
        args.push("--max-vram-mb".into());
        args.push(max_vram_mb.to_string());
    }
    if max_ram_mb > 0 {
        args.push("--max-ram-mb".into());
        args.push(max_ram_mb.to_string());
    }

    let output = sidecar
        .args(args)
        .output()
        .await
        .map_err(|e| format!("failed to run worker: {e}"))?;

    // Exit code 2 is not a failure to probe — it is a successful probe whose
    // verdict is "this machine cannot serve layers" (hardware floor, G-HW).
    // The JSON is still on stdout and carries hw_status/hw_reason, and the
    // dashboard renders that as a readable notice. Turning it into a generic
    // Err here would replace the one message the user needs with "worker
    // exited with 2".
    let code = output.status.code().unwrap_or(-1);
    if !output.status.success() && code != 2 {
        return Err(format!(
            "worker exited with {}: {}",
            code,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }

    // The probe prints diagnostics to stderr and exactly one JSON object on
    // stdout. Take the last line that looks like a JSON object to be robust
    // against any leading warnings.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
        .ok_or_else(|| format!("no JSON in probe output: {stdout}"))?;

    serde_json::from_str::<Value>(line).map_err(|e| format!("bad probe JSON: {e}"))
}

/// "What can this machine run?" — the capability table (G-ADVISE) straight
/// from the engine, so the UI never re-derives the fit rule in TypeScript.
/// Exit code 2 means "probe fine, hardware below the floor": the JSON is still
/// valid and the caller renders it, same contract as `probe_resources`.
#[tauri::command]
async fn advise_capability(app: tauri::AppHandle) -> Result<Value, String> {
    let sidecar = app
        .shell()
        .sidecar("idletoken-worker")
        .map_err(|e| format!("sidecar not found (bundle binaries/idletoken-worker): {e}"))?;
    let output = sidecar
        .args(["--advise-json"])
        .output()
        .await
        .map_err(|e| format!("failed to run worker: {e}"))?;
    let code = output.status.code().unwrap_or(-1);
    if !output.status.success() && code != 2 {
        return Err(format!(
            "worker exited with {}: {}",
            code,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
        .ok_or_else(|| format!("no JSON in advise output: {stdout}"))?;
    serde_json::from_str::<Value>(line).map_err(|e| format!("bad advise JSON: {e}"))
}

/// Ask the SHIPPED planner what it would do, for the resource card.
///
/// The card used to compute its own numbers in TypeScript. That second
/// arithmetic drifted — on 2026-09-13 it put a cluster's MoE Hybrid need
/// 6.2 GiB under what the coordinator charged and told the user a model fits
/// that the coordinator then refused. An aggregate computed in the UI also
/// cannot express the constraints that decide (a layer's experts must sit in
/// the RAM of the machine that owns that layer; each machine's KV share must
/// sit on its own card), so making the two agree numerically would not have
/// been enough. The card asks the planner instead, and gets back the same
/// decision the coordinator will make, per machine.
///
/// `nodes` is one `vram:ram:pinnable:unified:backend[:label]` per machine,
/// coordinator first. One entry asks for the single-machine plan, several for
/// that cluster's plan — the card passes whichever the user is looking at.
#[tauri::command]
async fn plan_resources(
    app: tauri::AppHandle,
    model_id: String,
    quant: String,
    gguf_path: String,
    ctx: u32,
    nodes: String,
) -> Result<Value, String> {
    if model_id.trim().is_empty() || nodes.trim().is_empty() {
        return Err("model id and at least one node are required".into());
    }
    let sidecar = app
        .shell()
        .sidecar("idletoken-worker")
        .map_err(|e| format!("sidecar not found (bundle binaries/idletoken-worker): {e}"))?;
    let blank = |s: &str| {
        if s.trim().is_empty() {
            "-".to_string()
        } else {
            s.trim().to_string()
        }
    };
    let output = sidecar
        .args([
            "--plan-json",
            model_id.trim(),
            &blank(&quant),
            &blank(&gguf_path),
            &ctx.to_string(),
            nodes.trim(),
        ])
        .output()
        .await
        .map_err(|e| format!("failed to run the planner: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "worker exited with {}: {}",
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
        .ok_or_else(|| format!("no JSON in planner output: {stdout}"))?;
    serde_json::from_str::<Value>(line).map_err(|e| format!("bad planner JSON: {e}"))
}

/// Inspect the exact routed-expert byte layout of the selected, downloaded
/// GGUF. The browser cannot read arbitrary local files, and reimplementing the
/// GGUF tensor parser in TypeScript would give the resource card a second truth
/// source. The worker already links the same parser used by runtime admission.
#[tauri::command]
async fn inspect_model_layout(
    app: tauri::AppHandle,
    model_id: String,
    quant: String,
    gguf_path: String,
) -> Result<Value, String> {
    if model_id.trim().is_empty() || gguf_path.trim().is_empty() {
        return Err("model id and GGUF path are required".into());
    }
    let sidecar = app
        .shell()
        .sidecar("idletoken-worker")
        .map_err(|e| format!("sidecar not found (bundle binaries/idletoken-worker): {e}"))?;
    let quant_arg = if quant.trim().is_empty() {
        "-"
    } else {
        quant.trim()
    };
    let output = sidecar
        .args([
            "--model-layout-json",
            model_id.trim(),
            quant_arg,
            gguf_path.trim(),
        ])
        .output()
        .await
        .map_err(|e| format!("failed to inspect model layout: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "worker exited with {}: {}",
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
        .ok_or_else(|| format!("no JSON in model layout output: {stdout}"))?;
    serde_json::from_str::<Value>(line).map_err(|e| format!("bad model layout JSON: {e}"))
}

/// One-shot chat against the cluster's own HTTP API (the dashboard's "try it"
/// box). Lives in Rust because the engine speaks plain LAN HTTP without CORS
/// headers — the webview cannot fetch it directly. std-only HTTP/1.1 client:
/// the target is our own coordinator on the LAN, no TLS/redirect/chunked needs
/// beyond what the engine emits (it answers with Content-Length JSON).
#[tauri::command]
async fn api_chat(
    base_url: String,
    prompt: String,
    token: String,
    model: Option<String>,
) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || -> Result<String, String> {
        use std::io::{Read, Write};
        let host_port = base_url
            .trim()
            .strip_prefix("http://")
            .ok_or_else(|| format!("unsupported API url (need http://): {base_url}"))?
            .trim_end_matches('/')
            .to_string();
        // Model id comes from the caller's settings; the engine echoes back
        // whatever it actually serves (it does not switch models per request).
        //
        // No fallback id (2026-08-20 audit A-P2-5): it used to default to
        // "deepseek-v4-flash", so a caller that forgot the field silently asked
        // for a model this cluster may not serve and got an engine-side error
        // about a model the user never chose. An empty field is a bug in the
        // caller, and it says so here.
        let model = model
            .filter(|m| !m.is_empty())
            .ok_or("no model id given — the caller must pass the model its cluster serves")?;
        let body = serde_json::json!({
            "model": model,
            "max_tokens": 200,
            "messages": [{ "role": "user", "content": prompt }],
        })
        .to_string();
        let auth = if token.is_empty() {
            String::new()
        } else {
            format!("Authorization: Bearer {token}\r\n")
        };
        let req = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n{auth}Content-Length: {len}\r\nConnection: close\r\n\r\n{body}",
            host = host_port.split(':').next().unwrap_or(&host_port),
            len = body.len(),
        );
        let mut stream = std::net::TcpStream::connect(&host_port)
            .map_err(|e| format!("connect {host_port}: {e}"))?;
        // Long ceiling, not a latency promise: first tokens on a big prompt can be slow.
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(180)))
            .ok();
        stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).map_err(|e| format!("read: {e}"))?;
        let text = String::from_utf8_lossy(&raw);
        let payload = text
            .split_once("\r\n\r\n")
            .map(|(_, b)| b)
            .ok_or("malformed HTTP response")?;
        let v: Value =
            serde_json::from_str(payload.trim()).map_err(|e| format!("bad API JSON: {e}"))?;
        // Anthropic shape: the first TEXT block — not content[0], which is the
        // thinking block whenever the model reasoned (2026-09-12, coordinator
        // serves thinking by default). Indexing 0 and reading "text" off a
        // thinking block yields None, and this function then reported a
        // perfectly good answer as "unexpected API response".
        if let Some(t) = v["content"]
            .as_array()
            .and_then(|blocks| {
                blocks
                    .iter()
                    .find(|b| b["type"] == "text")
                    .and_then(|b| b["text"].as_str())
            })
        {
            return Ok(t.to_string());
        }
        if let Some(err) = v["error"]["message"].as_str() {
            return Err(err.to_string());
        }
        Err(format!("unexpected API response: {}", payload.trim()))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// GET `path` from an engine base URL and parse the JSON body.
///
/// Rust-side for the usual reason: the engine speaks plain LAN HTTP with **no
/// CORS headers**, so the webview's own `fetch` is rejected before it starts —
/// that is what "读取能力报告失败: TypeError: Failed to fetch" was.
///
/// Reads by Content-Length rather than to EOF. The coordinator answers
/// `Connection: close` and then leaves the socket open (verified 2026-08-11),
/// so `read_to_end` blocks until the read timeout and — crucially — returns Err,
/// throwing away a complete response it had already buffered. Three copies of
/// that same loop existed here; this is the one they now share.
fn engine_get_json_blocking(base_url: &str, path: &str) -> Result<Value, String> {
    engine_request_json_blocking(base_url, "GET", path, None)
}

/// One request to the LOCAL coordinator, method and body included.
///
/// Was GET-only until 2026-09-16, when switching borrowing on and off stopped
/// being a start-up argument and became something the running coordinator is
/// told. Reading the reply is identical either way, so the two share it rather
/// than growing a second copy of the Content-Length handling.
fn engine_request_json_blocking(
    base_url: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<Value, String> {
    use std::io::{Read, Write};
    let host_port = base_url
        .trim()
        .strip_prefix("http://")
        .ok_or_else(|| format!("unsupported API url (need http://): {base_url}"))?
        .trim_end_matches('/')
        .to_string();
    let host = host_port
        .split(':')
        .next()
        .unwrap_or(&host_port)
        .to_string();
    let req = match body {
        None => format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n"),
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n\
             Content-Length: {len}\r\nConnection: close\r\n\r\n{b}",
            len = b.as_bytes().len(),
        ),
    };
    let mut stream = std::net::TcpStream::connect(&host_port)
        .map_err(|e| format!("connect {host_port}: {e}"))?;
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .ok();
    stream
        .write_all(req.as_bytes())
        .map_err(|e| e.to_string())?;

    let mut raw: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&chunk[..n]);
                if let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4) {
                    let headers = String::from_utf8_lossy(&raw[..end]);
                    let len = headers.lines().find_map(|l| {
                        l.split_once(':')
                            .filter(|(k, _)| k.trim().eq_ignore_ascii_case("content-length"))
                            .and_then(|(_, v)| v.trim().parse::<usize>().ok())
                    });
                    match len {
                        Some(len) if raw.len() - end >= len => break,
                        None => break, // no length: EOF is the only terminator
                        _ => {}
                    }
                }
            }
            Err(_) => break, // timeout: keep what arrived rather than lose it
        }
    }
    let text = String::from_utf8_lossy(&raw);
    let payload = text
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .ok_or("malformed HTTP response")?;
    serde_json::from_str::<Value>(payload.trim()).map_err(|e| format!("bad JSON from {path}: {e}"))
}

/// One request to the platform gateway, made from the NATIVE side.
///
/// Why this exists (2026-08-21): sign-in was failing on every desktop build
/// with "cannot reach the platform server, check the address and your network",
/// while the server was up and answering. It was CORS. The webview's origin is
/// `tauri://localhost` (`http://tauri.localhost` on Windows), the gateway's
/// allowlist is `CORS_ORIGINS` — the portal's domains — and a preflight from an
/// origin that is not on it comes back 204 with no `Access-Control-Allow-Origin`
/// header, so the browser blocks the POST before a byte leaves. `fetch` then
/// rejects with a bare TypeError, which auth.ts can only classify as "network",
/// which is the message the user saw. Verified against production with a
/// positive control: the same preflight sent with `Origin: https://idletoken.ai`
/// DOES come back with the header, and with `Origin: tauri://localhost` does
/// not.
///
/// Fixing it by adding the tauri origins to `CORS_ORIGINS` would also work, and
/// is worth doing, but it is not sufficient: it would have to be redeployed,
/// every self-hosted gateway would hit the same wall, and the whole mechanism
/// protects browsers from other people's pages — which is not what this is.
/// A native request has no origin and no preflight, so the question does not
/// arise. Same reasoning that already routes `api_capability` and `api_stats`
/// through Rust.
///
/// Returns the status and body TEXT rather than parsed JSON, and treats a
/// non-2xx as SUCCESS: the caller distinguishes 401 (wrong password) from 403
/// (unverified email) from 409 (already exists) from a transport failure, and
/// collapsing those into one error is exactly the bug being fixed here. `Err`
/// means the request never completed.
#[derive(serde::Serialize)]
struct PlatformResponse {
    status: u16,
    body: String,
}

#[tauri::command]
async fn platform_http(
    app: tauri::AppHandle,
    method: String,
    url: String,
    body: Option<String>,
    bearer: Option<String>,
    timeout_ms: Option<u64>,
) -> Result<PlatformResponse, String> {
    let url = platform_network::validate_url(&url)?;
    reqwest::Method::from_bytes(method.as_bytes()).map_err(|_| "invalid HTTP method")?;
    #[cfg(desktop)]
    {
        let command = app
            .shell()
            .sidecar("idletoken-platform-agent")
            .map_err(|_| "bundled network helper is missing; reinstall IdleToken")?;
        platform_network::request(command.into(), method, url, body, bearer, timeout_ms).await
    }
    #[cfg(mobile)]
    {
        // Mobile control builds do not ship executable compute sidecars.
        // Preserve their existing native request path; desktop parity evidence
        // must not be reported as mobile PAC/certificate-store validation.
        let _ = app;
        tauri::async_runtime::spawn_blocking(move || {
            let client = reqwest::blocking::Client::builder()
                .timeout(std::time::Duration::from_millis(
                    timeout_ms.unwrap_or(20_000).clamp(1, 120_000),
                ))
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .map_err(|_| "could not initialize platform transport")?;
            let method = reqwest::Method::from_bytes(method.as_bytes())
                .map_err(|_| "invalid HTTP method")?;
            let mut request = client
                .request(method, url)
                .header(IDLETOKEN_VERSION_HEADER, env!("CARGO_PKG_VERSION"));
            if let Some(token) = bearer {
                request = request.bearer_auth(token);
            }
            if let Some(body) = body {
                request = request
                    .header("Content-Type", "application/json")
                    .body(body);
            }
            let response = request.send().map_err(|_| "platform connection failed")?;
            let status = response.status().as_u16();
            let body = response.text().map_err(|_| "incomplete platform reply")?;
            Ok(PlatformResponse { status, body })
        })
        .await
        .map_err(|_| "platform request task failed".to_string())?
    }
}

/// The cluster's capability table (engine `GET /idletoken/v1/capability`).
#[tauri::command]
async fn api_capability(base_url: String) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        engine_get_json_blocking(&base_url, "/idletoken/v1/capability")
    })
    .await
    .map_err(|e| e.to_string())?
}

/// GET the cluster's serving counters (engine `GET /idletoken/v1/stats`) for the
/// dashboard activity row. Rust-side for the usual reason: the engine speaks
/// plain LAN HTTP without CORS headers.
#[tauri::command]
async fn api_stats(base_url: String) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        engine_get_json_blocking(&base_url, "/idletoken/v1/stats")
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Switch borrowing on or off on the RUNNING coordinator.
///
/// `idletoken_overflow_enabled()` is read once per busy request, so this was
/// always a live variable — but until 2026-09-16 the only writer was the
/// coordinator's command line, which meant a user who switched borrowing off
/// kept borrowing, and kept paying, until the model was restarted. The switch
/// is a switch now, the way the sharing one already was.
#[tauri::command]
async fn api_overflow_set(base_url: String, enabled: bool) -> Result<Value, String> {
    let body = format!("{{\"enabled\":{enabled}}}");
    tauri::async_runtime::spawn_blocking(move || {
        engine_request_json_blocking(&base_url, "POST", "/idletoken/v1/overflow", Some(&body))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// In-flight chat streams: id -> cancel flag. A generation can run for minutes;
/// "stop" is not a nicety, it is the only way out short of quitting the app.
///
/// Dropping the socket is what stops the ENGINE: the coordinator's next SSE
/// write hits a broken pipe and it abandons the request, so a cancelled reply
/// stops costing GPU almost immediately rather than generating into the void.
static CHAT_CANCEL: std::sync::Mutex<Vec<(String, std::sync::Arc<std::sync::atomic::AtomicBool>)>> =
    std::sync::Mutex::new(Vec::new());

fn chat_register(id: &str) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
    let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut a = CHAT_CANCEL.lock().unwrap();
    a.retain(|(k, _)| k != id);
    a.push((id.to_string(), flag.clone()));
    flag
}

fn chat_unregister(id: &str) {
    CHAT_CANCEL.lock().unwrap().retain(|(k, _)| k != id);
}

/// Stop a running generation. Returns false if it had already finished.
#[tauri::command]
fn api_chat_cancel(id: String) -> bool {
    let a = CHAT_CANCEL.lock().unwrap();
    match a.iter().find(|(k, _)| *k == id) {
        Some((_, flag)) => {
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
            true
        }
        None => false,
    }
}

/// Streaming variant of `api_chat` for the dashboard's try-it box: sets
/// `"stream": true` and relays the engine's SSE frames (Anthropic event
/// sequence, close-delimited plain HTTP — see engine sse_begin/sse_delta) to
/// the webview as `api-chat` events tagged with the caller's `id`:
///   { id, kind: "delta", text }  per text_delta
///   { id, kind: "reasoning", text }  per thinking_delta (the model's scratchpad,
///                                    a separate channel — never the reply text)
///   { id, kind: "progress", done, total, reused }  per prefill tick
///   { id, kind: "usage", promptTokens, cachedTokens, cacheHit }  once on the
///                                    terminal usage frame
///   { id, kind: "done" }         on message_stop / socket close
///   { id, kind: "error", message } on any failure
/// Rust-side for the same reason as `api_chat` (no CORS on the engine).
///
/// **Every event carries `id`, and that is load-bearing** (2026-08-17): the chat
/// UI runs several conversations at once, `app.emit` broadcasts to the whole
/// webview, and the only thing keeping one conversation's deltas out of
/// another's bubble is the frontend filtering on this field. An event kind
/// added here without an `id` would not fail — it would silently interleave two
/// replies. Concurrency otherwise needs nothing from this function: each invoke
/// owns its own socket, its own timeout accounting and its own cancel flag, and
/// Tauri runs each on its own blocking task.
#[tauri::command]
async fn api_chat_stream(
    app: tauri::AppHandle,
    id: String,
    base_url: String,
    messages: Value,
    token: String,
    model: Option<String>,
    // 0 / absent = do not send the field, i.e. let the engine generate until
    // EOS or the context runs out. The 512 that used to be hardcoded here made
    // the "Max tokens per reply" setting a decoration: the user changed it and
    // nothing happened.
    max_tokens: Option<u32>,
) -> Result<(), String> {
    use tauri::Emitter;
    // Registered HERE, before the blocking task is spawned. It used to be the
    // first line inside the closure, which leaves a window between the frontend
    // learning the id (it generates the id itself, then invokes) and the flag
    // existing. A stop pressed in that window found no entry, api_chat_cancel
    // returned false — and the caller discards the return value, so the press
    // was silently lost and the generation ran to completion.
    // Checked before anything is registered or spawned (A-P2-5): this used to
    // fall back to a hardcoded "deepseek-v4-flash", which turned "the caller
    // forgot the model id" into "the cluster answered about a model the user
    // never picked".
    let model = model
        .filter(|m| !m.is_empty())
        .ok_or("no model id given — the caller must pass the model its cluster serves")?;
    let cancel = chat_register(&id);
    tauri::async_runtime::spawn_blocking(move || {
        let emit = |kind: &str, text: Option<&str>, message: Option<&str>| {
            let _ = app.emit(
                "api-chat",
                serde_json::json!({ "id": id, "kind": kind, "text": text, "message": message }),
            );
        };
        let out = stream_chat_inner(
            &base_url,
            &messages,
            &token,
            &model,
            max_tokens,
            &cancel,
            &mut |t| emit("delta", Some(t), None),
            &mut |t| emit("reasoning", Some(t), None),
            // Prefill progress: "128/512" tokens of the prompt processed. On a
            // LAN cluster this phase is minutes, so it is the difference
            // between a live UI and one that looks hung.
            &mut |done, total, reused| {
                let _ = app.emit(
                    "api-chat",
                    serde_json::json!({ "id": id, "kind": "progress", "done": done,
                                        "total": total, "reused": reused }),
                );
            },
            &mut |prompt_tokens, cached_tokens, cache_hit| {
                let _ = app.emit(
                    "api-chat",
                    serde_json::json!({ "id": id, "kind": "usage",
                                        "promptTokens": prompt_tokens,
                                        "cachedTokens": cached_tokens,
                                        "cacheHit": cache_hit }),
                );
            },
        );
        // Every id is fresh, so without this the registry grows for the life of
        // the process and holds a flag nobody can ever reach again.
        chat_unregister(&id);
        match out {
            Ok(()) => emit("done", None, None),
            Err(e) => emit("error", None, Some(&e)),
        }
    })
    .await
    .map_err(|e| e.to_string())
}

/// How long a streaming socket may stay completely silent AFTER the response
/// has started before we call it dead. Before the first byte there is no time
/// limit: the coordinator may be holding this request in its local queue, and
/// only the user's Stop action is allowed to remove it.
/// ⚠ Also quoted by `chat.err.timeoutMid` in client/src/i18n.ts.
const READ_TIMEOUT_S: u64 = 300;

/// How long a single `read` may block. The cancel flag is only observable
/// BETWEEN reads, so this — not READ_TIMEOUT_S — is what bounds how long a
/// "stop" press goes unheard. It used to be the same 300 s: while a turn waits
/// its place in the coordinator's queue the socket is completely silent, so the
/// reader sat parked in one blocking read and the stop button did nothing for
/// up to five minutes. Silence is accumulated across slices instead, so the
/// liveness ceiling above is unchanged.
const READ_SLICE_S: u64 = 1;

/// Blocking SSE consumer: connect → POST with stream:true → parse
/// `event:/data:` frames until the engine closes the connection.
/// `messages` is the FULL conversation ([{role, content}, …]) — the engine is
/// stateless per request, so multi-turn chat means resending the history.
fn stream_chat_inner(
    base_url: &str,
    messages: &Value,
    token: &str,
    model: &str,
    max_tokens: Option<u32>,
    cancel: &std::sync::atomic::AtomicBool,
    on_delta: &mut dyn FnMut(&str),
    on_reasoning: &mut dyn FnMut(&str),
    on_progress: &mut dyn FnMut(u32, u32, u32),
    on_usage: &mut dyn FnMut(u32, u32, bool),
) -> Result<(), String> {
    use std::io::{Read, Write};
    let host_port = base_url
        .trim()
        .strip_prefix("http://")
        .ok_or_else(|| format!("unsupported API url (need http://): {base_url}"))?
        .trim_end_matches('/')
        .to_string();
    let mut body_obj = serde_json::json!({
        "model": model,
        "stream": true,
        "messages": messages,
    });
    if let Some(n) = max_tokens.filter(|n| *n > 0) {
        body_obj["max_tokens"] = serde_json::json!(n);
    }
    let body = body_obj.to_string();
    let auth = if token.is_empty() {
        String::new()
    } else {
        format!("Authorization: Bearer {token}\r\n")
    };
    let req = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n{auth}Content-Length: {len}\r\nConnection: close\r\n\r\n{body}",
        host = host_port.split(':').next().unwrap_or(&host_port),
        len = body.len(),
    );
    let mut stream = std::net::TcpStream::connect(&host_port)
        .map_err(|e| format!("connect {host_port}: {e}"))?;
    // Per-read ceiling: a dead cluster must error out rather than hang the box
    // forever. This is now a genuine liveness check rather than a race against
    // prefill — the engine ticks the stream once per prefill chunk, so the
    // socket only goes quiet this long if something is actually wrong. (Before
    // that tick existed, a prompt whose prefill ran past the ceiling died here
    // with a bare "os error 10060".)
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(READ_SLICE_S)))
        .ok();
    stream
        .write_all(req.as_bytes())
        .map_err(|e| e.to_string())?;

    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let mut headers_done = false;
    let mut is_sse = false;
    let mut got_bytes = false;
    let mut status: u16 = 0;
    // Seconds the coordinator asked us to wait, from the 429 it sends when every
    // sequence slot is in flight. Kept so the refusal can say when to try again
    // instead of just "busy".
    let mut retry_after_s: u64 = 0;
    let mut chunk = [0u8; 4096];
    // Consecutive silence, summed over the short read slices. Reset by any byte.
    let mut silent_s: u64 = 0;
    // The Anthropic stream puts prompt_tokens in message_start and the cache
    // verdict in message_delta; OpenAI-compatible streams carry all of them in
    // the final usage chunk. Keep the pieces until the protocol terminator so
    // the UI gets one coherent usage event instead of seeing a false miss
    // between the two frames.
    let mut usage_prompt_tokens: Option<u32> = None;
    let mut usage_cached_tokens: Option<u32> = None;
    let mut usage_cache_hit = false;
    loop {
        // Checked before every read AND after every frame below: deltas arrive
        // every few milliseconds while generating, so a stop lands almost at
        // once. Returning drops `stream`, which is what tells the engine.
        if cancel.load(std::sync::atomic::Ordering::SeqCst) {
            return Ok(());
        }
        let n = match stream.read(&mut chunk) {
            Ok(n) => n,
            // A read timeout is not the same failure as a broken socket, and
            // it must not be reported as one. The engine keeps the stream warm
            // with a tick per prefill chunk, so silence this long means the
            // cluster really did stall — say that, in words, instead of
            // surfacing "os error 10060", which is what the user actually saw.
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                // One quiet slice is normal (a queued turn is silent until the
                // coordinator reaches it). Only the ACCUMULATED silence counts
                // against the liveness ceiling; going back round the loop is
                // what gives the cancel check above its chance to run.
                silent_s = silent_s.saturating_add(READ_SLICE_S);
                // Silence before the response begins is an honest queue. It is
                // intentionally unbounded and remains cancelable because each
                // read lasts only READ_SLICE_S. Once bytes have arrived,
                // prolonged silence means a started stream stalled.
                if !got_bytes || silent_s < READ_TIMEOUT_S {
                    continue;
                }
                // "[CODE] detail" (client-error convention, ERROR_KEYS in
                // i18n.ts): the UI shows a localized sentence for the code;
                // the English detail survives in logs and the problem record.
                return Err(format!("[CHAT_TIMEOUT_MID] the cluster went silent for {READ_TIMEOUT_S}s mid-reply, so this generation was cut off (what arrived is kept). Check the coordinator — it is most likely stuck, not merely slow."));
            }
            Err(e) => return Err(format!("read: {e}")),
        };
        if n == 0 {
            break;
        }
        silent_s = 0;
        got_bytes = true;
        buf.extend_from_slice(&chunk[..n]);
        if !headers_done {
            if let Some(pos) = find_seq(&buf, b"\r\n\r\n") {
                let raw_head = String::from_utf8_lossy(&buf[..pos]).to_string();
                let head = raw_head.to_lowercase();
                is_sse = head.contains("text/event-stream");
                // Keep the status line. When the body turns out not to be a
                // shape we recognise, the status is often the only thing that
                // says WHICH failure it was, and reporting the body alone threw
                // it away.
                status = raw_head
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|c| c.parse::<u16>().ok())
                    .unwrap_or(0);
                retry_after_s = head
                    .lines()
                    .find_map(|l| l.strip_prefix("retry-after:"))
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .unwrap_or(0);
                buf.drain(..pos + 4);
                headers_done = true;
            } else {
                continue;
            }
        }
        if !is_sse {
            continue; // non-SSE (error JSON / old engine): fall through to the tail parse
        }
        // Drain complete SSE frames (blank-line terminated).
        let mut stream_ended = false;
        while let Some(pos) = find_seq(&buf, b"\n\n") {
            let frame = String::from_utf8_lossy(&buf[..pos]).to_string();
            buf.drain(..pos + 2);
            for line in frame.lines() {
                // SSE comment carrying prefill progress (`: prefill 128/512`).
                // Comments are ignored by the spec, so this is invisible to
                // Claude Code and every other client; ours reads it.
                if let Some(rest) = line.strip_prefix(": prefill ") {
                    // "<done>/<total> reuse=<n>"; the reuse field is what makes
                    // a cache hit distinguishable from a miss on screen.
                    let rest = rest.trim();
                    let (counts, reused) = match rest.split_once(" reuse=") {
                        Some((c, r)) => (c, r.parse::<u32>().unwrap_or(0)),
                        None => (rest, 0),
                    };
                    if let Some((a, b)) = counts.split_once('/') {
                        if let (Ok(done), Ok(total)) = (a.parse::<u32>(), b.parse::<u32>()) {
                            on_progress(done, total, reused);
                        }
                    }
                    continue;
                }
                let Some(data) = line.strip_prefix("data: ") else {
                    continue;
                };
                // OpenAI's terminator is a sentinel, not JSON, so it has to be
                // matched before the parse.
                if data.trim() == "[DONE]" {
                    stream_ended = true;
                    continue;
                }
                let Ok(v) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                if v["type"] == "message_start" {
                    if let Some(n) = v["message"]["usage"]["input_tokens"].as_u64() {
                        usage_prompt_tokens = Some(n.min(u32::MAX as u64) as u32);
                    }
                }
                // OpenAI usage is nested under `usage`; our Anthropic adapter
                // carries the same prompt count in message_start and puts the
                // cache verdict on the terminal message_delta. Accept both
                // shapes because the client is also used against older/mock
                // coordinators during development.
                if let Some(u) = v.get("usage") {
                    if let Some(n) = u["prompt_tokens"].as_u64()
                        .or_else(|| u["input_tokens"].as_u64())
                    {
                        usage_prompt_tokens = Some(n.min(u32::MAX as u64) as u32);
                    }
                    if let Some(n) = u["prompt_tokens_details"]["cached_tokens"]
                        .as_u64()
                        .or_else(|| u["cached_tokens"].as_u64())
                    {
                        usage_cached_tokens = Some(n.min(u32::MAX as u64) as u32);
                    }
                }
                if let Some(n) = v["cached_tokens"].as_u64() {
                    usage_cached_tokens = Some(n.min(u32::MAX as u64) as u32);
                }
                if let Some(hit) = v["cache_hit"].as_bool() {
                    usage_cache_hit = hit;
                }
                // Anthropic's terminator. END ON THE PROTOCOL, NOT ON THE
                // SOCKET: this loop used to exit only on EOF, so if the server
                // held the connection open after the last frame — which is
                // ordinary HTTP keep-alive behaviour, and which our own engine
                // did on Windows because close() does not close a socket there
                // — the reply was complete on screen while the client sat
                // waiting, and 300 seconds later reported the generation as cut
                // off. A finished stream says so; waiting for the peer to hang
                // up is not a termination condition.
                if v["type"] == "message_stop" {
                    stream_ended = true;
                    continue;
                }
                if v["type"] == "content_block_delta" {
                    if let Some(t) = v["delta"]["text"].as_str() {
                        on_delta(t);
                    }
                    // The model's thinking, which arrives in its own block ahead
                    // of the answer. Kept on a separate channel all the way to
                    // the transcript: the UI shows it in the collapsed
                    // "Reasoning" panel, and — the part that matters — it is NOT
                    // part of the message text, so the next turn does not send
                    // the scratchpad back as something the model said.
                    if let Some(t) = v["delta"]["thinking"].as_str() {
                        on_reasoning(t);
                    }
                }
                // A failure partway through: the HTTP status was committed to
                // 200 before the engine knew, so the stream is the only place
                // the truth can arrive. This used to be dropped on the floor —
                // a failed generation looked like a successful empty reply.
                if let Some(msg) = v["error"]["message"].as_str() {
                    return Err(msg.to_string());
                }
            }
            if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                return Ok(());
            }
        }
        if stream_ended {
            if usage_prompt_tokens.is_some() || usage_cached_tokens.is_some() {
                on_usage(
                    usage_prompt_tokens.unwrap_or(0),
                    usage_cached_tokens.unwrap_or(0),
                    usage_cache_hit || usage_cached_tokens.unwrap_or(0) > 0,
                );
            }
            return Ok(());
        }
    }
    if usage_prompt_tokens.is_some() || usage_cached_tokens.is_some() {
        on_usage(
            usage_prompt_tokens.unwrap_or(0),
            usage_cached_tokens.unwrap_or(0),
            usage_cache_hit || usage_cached_tokens.unwrap_or(0) > 0,
        );
    }
    if !headers_done {
        return Err("empty response from the cluster API".into());
    }
    if !is_sse {
        // The engine answered non-streaming (error body or no SSE support):
        // surface its JSON honestly — text as one delta, errors as errors.
        let payload = String::from_utf8_lossy(&buf);
        // 429 is not a fault, it is a fact about the cluster: every sequence
        // slot is in flight (coord_main.c sends it both for a full intake queue
        // and for no free slot). It gets its own code so the UI can say "the
        // turn was not run, send it again" rather than showing the engine's
        // English sentence as if it were an error the user caused.
        //
        // NOTHING here or above it retries. Several conversations can now be
        // generating at once, and a client that retries a busy coordinator by
        // itself turns one queue into a stampede — the user decides when to
        // send again.
        if status == 429 {
            let why = serde_json::from_str::<Value>(payload.trim())
                .ok()
                .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
                .unwrap_or_else(|| "no free sequence slot".to_string());
            return Err(if retry_after_s > 0 {
                format!("[CHAT_BUSY] {why}; the coordinator suggested retrying in {retry_after_s}s")
            } else {
                format!("[CHAT_BUSY] {why}")
            });
        }
        let v: Value = serde_json::from_str(payload.trim())
            .map_err(|_| format!("cluster replied HTTP {status} with: {}", payload.trim()))?;
        if let Some(t) = v["content"][0]["text"].as_str() {
            on_delta(t);
            return Ok(());
        }
        if let Some(err) = v["error"]["message"].as_str() {
            return Err(err.to_string());
        }
        return Err(format!("cluster replied HTTP {status}: {}", payload.trim()));
    }
    Ok(())
}

fn find_seq(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// One-click diagnostics bundle (for support): everything needed to debug an
/// incident, collected into a single JSON the user can simply send over.
///
/// Why it has to exist: this is a GUI product, and a user facing "the cluster
/// will not start" has nothing in hand -- the engine log is in the sidecar's ring
/// buffer, the hardware verdict is in a worker's stderr, and the cluster topology
/// is behind the coordinator's HTTP. Without this button, every support
/// conversation starts with "could you open a terminal", which is precisely what
/// we promised users they would not have to do.
///
/// **Redaction is a hard requirement, not a nice-to-have**: access tokens,
/// platform JWTs and prompts must never go in. With a bundle that leaks a token,
/// the more cooperative the user is the more dangerous it gets. This collects
/// only machine- and engine-side facts; settings are merged in by the front end
/// after selecting fields against an **allowlist** (a missed entry in a denylist
/// is a leak, a missed entry in an allowlist is just one absent field -- the same
/// trade-off as the public mirror).
#[tauri::command]
async fn collect_diagnostics(
    app: tauri::AppHandle,
    base_url: Option<String>,
) -> Result<Value, String> {
    let mut out = serde_json::Map::new();
    out.insert("schema".into(), Value::from("idletoken-diagnostics/1"));
    out.insert(
        "generatedAt".into(),
        Value::from(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        ),
    );
    out.insert(
        "app".into(),
        serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
        }),
    );

    // Hardware and capability: ask the engine rather than computing a second
    // version in the client. The verdict must share a source with the planner
    // (the lesson of G-ADVISE: change one, drift in two, and the advisor promises
    // what the cluster then refuses).
    // Failures are recorded faithfully too -- "the probe failed" is often the
    // answer itself (missing driver, missing DLL, insufficient compute).
    match probe_resources(app.clone(), 0, 0).await {
        Ok(v) => out.insert("probe".into(), v),
        Err(e) => out.insert("probe".into(), serde_json::json!({ "error": e })),
    };
    match advise_capability(app.clone()).await {
        Ok(v) => out.insert("advise".into(), v),
        Err(e) => out.insert("advise".into(), serde_json::json!({ "error": e })),
    };

    // Current cluster state (the coordinator's HTTP). With no cluster running
    // this is an error, not an empty value -- the two must stay distinguishable.
    if let Some(base) = base_url.as_ref().filter(|b| !b.trim().is_empty()) {
        let url = format!("{}/idletoken/v1/cluster/status", base.trim_end_matches('/'));
        out.insert(
            "cluster".into(),
            match http_get_json(&url).await {
                Ok(v) => v,
                Err(e) => serde_json::json!({ "error": e }),
            },
        );
    }
    Ok(Value::Object(out))
}

/// A minimal GET returning JSON. It lives on the Rust side for the same reason as
/// `api_stats`: the engine speaks plaintext LAN HTTP without CORS headers, which
/// the webview cannot fetch directly.
async fn http_get_json(url: &str) -> Result<Value, String> {
    let url = url.to_string();
    tauri::async_runtime::spawn_blocking(move || {
        let rest = url
            .strip_prefix("http://")
            .ok_or_else(|| format!("unsupported url (need http://): {url}"))?;
        let (host_port, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, "/"),
        };
        engine_get_json_blocking(&format!("http://{host_port}"), path)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// macOS sends `RunEvent::Reopen` when the user clicks the app's Dock icon.
///
/// A close-to-tray window still exists, but AppKit has no default document
/// window to recreate, so ignoring that event leaves the app active with no
/// visible UI. Keep this next to the event loop rather than in the tray code:
/// the Dock is an application activation path, not the status-bar tray icon.
#[cfg(target_os = "macos")]
fn handle_macos_reopen(app: &tauri::AppHandle, has_visible_windows: bool) {
    eprintln!(
        "idletoken-client: macOS Dock reopen — restoring main window (visible_windows={has_visible_windows})"
    );
    window::show_main(app);
}

fn main() {
    // NVIDIA Linux (DGX, and any GTX/RTX desktop): WebKitGTK's DMA-BUF
    // renderer produces a fully blank window — no error, no log, just white.
    // Documented workaround is this env var; setting it here means installing
    // the deb is enough, instead of every user rediscovering the flag (it
    // bit the DGX on 0.1.19 and again on 0.1.23 before this line existed).
    // Respect an explicit user override; harmless on non-NVIDIA stacks.
    #[cfg(target_os = "linux")]
    if std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none() {
        std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1");
    }
    tauri::Builder::default()
        // Registered FIRST, before anything else can spin up state. A second
        // launch focuses the existing window and exits — two live instances
        // fight over the discovery port and each other's engines, and the
        // window the user happens to look at sits on "loading" forever while
        // the OTHER instance's cluster is already serving (seen for real on
        // 2026-08-15: coord ready on 127.0.0.1:8000, UI stuck).
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            window::show_main(app);
        }))
        .plugin(tauri_plugin_shell::init())
        // Native file dialog for the open-model picker (WS-D1: "any GGUF").
        // A dialog is the only honest way to take a local path: the old free-
        // text box handed unchecked strings to the engine (see settings.ts v4
        // migration note), and the webview's <input type=file> hides real paths.
        .plugin(tauri_plugin_dialog::init())
        // No launch arguments: the app is started at login the same way the
        // user starts it, and "start minimized" is a setting rather than a
        // second startup mode (see window.rs).
        .plugin(tauri_plugin_autostart::init(
            tauri_plugin_autostart::MacosLauncher::LaunchAgent,
            None,
        ))
        .manage(engine::Engine::default())
        .manage(pairing::Pairing::default())
        .manage(window::SysPrefs::default())
        .manage(tray::TrayState::default())
        .manage(secrets::Secrets::default())
        .setup(|app| {
            // One line about how the shell came up. It is the first thing
            // asked for in every support conversation, and on Windows it is
            // the only way to tell "the webview never loaded" apart from "the
            // app never started" — the two look identical from outside.
            eprintln!(
                "idletoken-client: starting v{} on {}",
                app.package_info().version,
                std::env::consts::OS
            );
            // The tray comes first: window.rs refuses to hide a window when
            // there is no tray to bring it back, so it has to know by the time
            // it decides whether to honour "start minimized".
            let handle = app.handle().clone();
            #[cfg(target_os = "macos")]
            if let Err(e) = window::install_fullscreen_exit_observer(&handle) {
                // Fail safe: full-screen close-to-tray will stay visible
                // instead of risking a black, stranded macOS Space.
                eprintln!("idletoken-client: macOS full-screen close observer unavailable: {e}");
            }
            if window::load(&handle).tray_icon {
                tray::install(&handle);
            }
            window::apply_startup(&handle);
            eprintln!(
                "idletoken-client: shell ready — tray={} window_visible={:?}",
                app.state::<window::SysPrefs>().tray_alive(),
                window::main_window(&handle).and_then(|w| w.is_visible().ok())
            );

            // Headless pairing trigger (acceptance §8): drive the real LAN
            // pairing path without the webview, for harnesses on machines whose
            // GUI can't run (e.g. a locked Windows session). No-op if unset.
            if let Ok(spec) = std::env::var("IDLETOKEN_HEADLESS_PAIR") {
                if !spec.trim().is_empty() {
                    pairing::headless_pair(&app.handle().clone(), spec.trim());
                }
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            // Continuing to serve after closing the window is an explicit
            // preference. New installations close normally; existing users
            // who chose background operation retain their preference.
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                let app = window.app_handle();
                let prefs = app.state::<window::SysPrefs>().get();
                if !QUITTING.load(std::sync::atomic::Ordering::SeqCst)
                    && prefs.close_to_tray
                    && window::hide_allowed(app)
                {
                    api.prevent_close();
                    if let Err(e) = window::close_to_tray(app) {
                        eprintln!("idletoken-client: close-to-tray refused: {e}");
                    }
                } else {
                    // Real close: keep the geometry for next launch. (Also the
                    // path taken when the tray is unavailable, which is why
                    // "close to tray" can never strand the app.)
                    window::remember_geometry(app);
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            probe_resources,
            cpu_name,
            advise_capability,
            inspect_model_layout,
            plan_resources,
            api_chat,
            api_chat_stream,
            api_stats,
            api_overflow_set,
            api_capability,
            api_chat_cancel,
            platform_http,
            collect_diagnostics,
            engine::engine_start,
            engine::engine_stop,
            engine::llamacpp_serve,
            engine::strata_qwen_profiles,
            engine::engine_status,
            engine::engine_logs,
            engine::clear_kv_cache,
            engine::platform_agent_start,
            engine::platform_agent_stop,
            engine::platform_agent_status,
            pairing::pairing_create,
            pairing::pairing_join,
            pairing::pairing_start,
            pairing::pairing_update_model,
            pairing::pairing_set_coordinator,
            pairing::pairing_leave,
            pairing::pairing_report_memory,
            pairing::pairing_status,
            pairing::net_lan_ip,
            weights::weights_fetch,
            weights::weights_verify,
            weights::weights_default_dir,
            weights::weights_state,
            weights::weights_adopt,
            weights::weights_cancel,
            weights::weights_list,
            weights::weights_delete,
            app_quit,
            autostart_set,
            autostart_get,
            tray::tray_sync,
            window::window_prefs_set,
            window::window_prefs_get,
            secrets::secrets_load,
            secrets::secrets_set,
            secrets::secrets_clear,
        ])
        .build(tauri::generate_context!())
        .expect("error while building IdleToken client")
        .run(|app, event| {
            // Graceful shutdown: take the engine down with the client so a
            // normal quit never leaves an orphaned sidecar. (A SIGKILLed
            // client can still orphan it — parent-death detection in the
            // engine is the follow-up for that.)
            match event {
                // Clicking the Dock icon is not a second launch on macOS, so
                // the single-instance callback above never sees it. AppKit
                // reports Reopen instead; restore even when it says a window
                // is visible, because a minimized window counts differently
                // across macOS releases and `show_main` is safely idempotent.
                #[cfg(target_os = "macos")]
                tauri::RunEvent::Reopen {
                    has_visible_windows,
                    ..
                } => handle_macos_reopen(app, has_visible_windows),
                tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit => {
                    // Whatever asked for this (Cmd-Q, the session ending, our
                    // own tray Quit), the window must stop trying to hide
                    // itself from here on.
                    QUITTING.store(true, std::sync::atomic::Ordering::SeqCst);
                    eprintln!("idletoken-client: shutdown event — stopping all sidecars");
                    let res = engine::stop_all(app);
                    eprintln!("idletoken-client: stop_all -> {res:?}");
                }
                _ => {}
            }
        });
}

/// Tests for the SSE consumer. It is worth testing in isolation because the
/// bugs it has had were all "the wire said X and we showed the user Y":
/// a mid-stream error reported as a successful empty reply, and a read timeout
/// reported as a raw Windows error code. Each test speaks canned frames over a
/// real loopback socket, so the framing is exercised, not mocked around.
#[cfg(test)]
mod stream_tests {
    use std::io::{Read, Write};
    use std::sync::atomic::AtomicBool;

    /// Serve one connection with `script` (raw bytes after the request is read)
    /// and return the base URL to point the consumer at.
    fn serve(script: &'static [u8]) -> String {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf); // drain the request; we do not assert on it here
            let _ = s.write_all(script);
        });
        format!("http://127.0.0.1:{port}")
    }

    /// `(result, answer text, reasoning text, progress ticks)`. The two texts
    /// are kept apart here for the same reason they are kept apart on the wire:
    /// a test that concatenated them could not tell the two channels crossing
    /// from them working.
    fn run(script: &'static [u8]) -> (Result<(), String>, String, String, Vec<(u32, u32, u32)>) {
        let url = serve(script);
        let cancel = AtomicBool::new(false);
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut prog: Vec<(u32, u32, u32)> = Vec::new();
        let msgs = serde_json::json!([{ "role": "user", "content": "hi" }]);
        let out = super::stream_chat_inner(
            &url,
            &msgs,
            "",
            "m",
            None,
            &cancel,
            &mut |t| text.push_str(t),
            &mut |t| reasoning.push_str(t),
            &mut |d, n, r| prog.push((d, n, r)),
            &mut |_, _, _| {},
        );
        (out, text, reasoning, prog)
    }

    const HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";

    #[test]
    fn deltas_accumulate_and_progress_comments_are_reported() {
        let script: &'static [u8] = Box::leak(
            format!(
                "{HEAD}\
                 : prefill 6/8 reuse=6\n\n\
                 : prefill 8/8 reuse=6\n\n\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"he\"}}}}\n\n\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"llo\"}}}}\n\n\
                 event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
            )
            .into_boxed_str(),
        )
        .as_bytes();
        let (out, text, _reasoning, prog) = run(script);
        assert!(out.is_ok(), "{out:?}");
        assert_eq!(text, "hello");
        // The comment must never leak into the reply text, and must be decoded.
        // A cache HIT must be readable as one: 6 of 8 prompt tokens reused.
        assert_eq!(prog, vec![(6, 8, 6), (8, 8, 6)]);
    }

    #[test]
    fn terminal_usage_reports_prompt_and_cache_hit() {
        let script: &'static [u8] = Box::leak(
            format!(
                "{HEAD}\
                 event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"usage\":{{\"input_tokens\":128}}}}}}\n\n\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"ok\"}}}}\n\n\
                 event: message_delta\ndata: {{\"type\":\"message_delta\",\"usage\":{{\"output_tokens\":2}},\"cache_hit\":true,\"cached_tokens\":96}}\n\n\
                 event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
            )
            .into_boxed_str(),
        )
        .as_bytes();
        let url = serve(script);
        let cancel = AtomicBool::new(false);
        let mut usages = Vec::new();
        let msgs = serde_json::json!([{ "role": "user", "content": "hi" }]);
        let out = super::stream_chat_inner(
            &url,
            &msgs,
            "",
            "m",
            None,
            &cancel,
            &mut |_| {},
            &mut |_| {},
            &mut |_, _, _| {},
            &mut |prompt, cached, hit| usages.push((prompt, cached, hit)),
        );
        assert!(out.is_ok(), "{out:?}");
        assert_eq!(usages, vec![(128, 96, true)]);
    }

    #[test]
    fn thinking_deltas_land_on_their_own_channel() {
        // The coordinator sends the model's thinking as its own content block,
        // ahead of the answer (index 0 = thinking, index 1 = text). The two must
        // not be concatenated: the reply text is what the NEXT turn sends back
        // as the assistant's words, and a scratchpad in there is the model being
        // told it said things it only considered.
        //
        // These frames are a VERBATIM capture from a real coordinator
        // (Qwen3.5-0.8B, 2026-09-12; results/reasoning-default-on-20260912.md),
        // trimmed to two deltas per channel. Hand-written frames here would only
        // prove that this consumer agrees with whatever this test's author
        // imagined the emitter sends.
        let script: &'static [u8] = Box::leak(
            format!(
                "{HEAD}\
                 event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"Thinking\"}}}}\n\n\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\" Process\"}}}}\n\n\
                 event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n\
                 event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"text_delta\",\"text\":\"There\"}}}}\n\n\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"text_delta\",\"text\":\" are\"}}}}\n\n\
                 event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":1}}\n\n\
                 event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
            )
            .into_boxed_str(),
        )
        .as_bytes();
        let (out, text, reasoning, _) = run(script);
        assert!(out.is_ok(), "{out:?}");
        assert_eq!(text, "There are", "thinking must not reach the reply text");
        assert_eq!(reasoning, "Thinking Process");
    }

    #[test]
    fn a_reply_without_thinking_reports_no_reasoning() {
        // The other half of the pair: a non-thinking reply must not acquire an
        // empty reasoning panel, and the text channel must be untouched by the
        // new branch.
        let script: &'static [u8] = Box::leak(
            format!(
                "{HEAD}\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"plain\"}}}}\n\n\
                 event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
            )
            .into_boxed_str(),
        )
        .as_bytes();
        let (out, text, reasoning, _) = run(script);
        assert!(out.is_ok(), "{out:?}");
        assert_eq!(text, "plain");
        assert!(
            reasoning.is_empty(),
            "got unexpected reasoning: {reasoning:?}"
        );
    }

    #[test]
    fn mid_stream_error_event_fails_the_request() {
        // Regression: this used to be ignored, so a failed generation arrived
        // in the UI as a successful reply with no text at all.
        let script: &'static [u8] = Box::leak(
            format!(
                "{HEAD}\
                 event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"partial\"}}}}\n\n\
                 event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":\"cluster prefill failed\"}}}}\n\n"
            )
            .into_boxed_str(),
        )
        .as_bytes();
        let (out, text, _, _) = run(script);
        assert_eq!(out.unwrap_err(), "cluster prefill failed");
        assert_eq!(
            text, "partial",
            "text received before the error must survive"
        );
    }

    #[test]
    fn openai_shaped_error_frame_also_fails() {
        let script: &'static [u8] = Box::leak(
            format!(
                "{HEAD}data: {{\"error\":{{\"type\":\"api_error\",\"message\":\"boom\"}}}}\n\n"
            )
            .into_boxed_str(),
        )
        .as_bytes();
        assert_eq!(run(script).0.unwrap_err(), "boom");
    }

    #[test]
    fn context_overflow_413_reaches_the_user_as_its_own_sentence() {
        // The coordinator refuses an over-long conversation with a 413 whose
        // body carries diagnostic fields ALONGSIDE `error`. The parser must
        // still find the message: this is the one error a user is expected to
        // act on, and it is useless if it arrives as "unexpected response".
        let body = "{\"error\":{\"type\":\"context_length_exceeded\",\"message\":\"This \
conversation needs 33000 tokens but the cluster is running a 32768-token context. \
Start a new conversation, or raise the context tier in Settings and restart the \
cluster.\"},\"prompt_tokens\":32984,\"context_size\":32768}";
        let script: &'static [u8] = Box::leak(
            format!(
                "HTTP/1.1 413 Payload Too Large\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .into_boxed_str(),
        )
        .as_bytes();
        let err = run(script).0.unwrap_err();
        assert!(
            err.starts_with("This conversation needs 33000 tokens"),
            "{err}"
        );
        assert!(err.contains("raise the context tier"), "{err}");
    }

    #[test]
    fn busy_429_gets_its_own_code_and_carries_retry_after() {
        // The coordinator's refusal when no sequence slot is free. It used to
        // come out verbatim, indistinguishable from a genuine failure; with
        // several conversations generating at once it is an ordinary, expected
        // answer, so it is coded (CHAT_BUSY -> chat.err.busy) and the suggested
        // wait is kept rather than thrown away.
        let body = "{\"error\":{\"message\":\"all sequence slots busy\"}}";
        let script: &'static [u8] = Box::leak(
            format!(
                "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\n\
                 Retry-After: 7\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .into_boxed_str(),
        )
        .as_bytes();
        let err = run(script).0.unwrap_err();
        assert!(
            err.starts_with("[CHAT_BUSY] all sequence slots busy"),
            "{err}"
        );
        assert!(err.contains("retrying in 7s"), "{err}");
    }

    #[test]
    fn non_sse_error_body_that_is_not_429_is_surfaced_verbatim() {
        let body = "{\"error\":{\"message\":\"model not loaded\"}}";
        let script: &'static [u8] = Box::leak(
            format!(
                "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .into_boxed_str(),
        )
        .as_bytes();
        assert_eq!(run(script).0.unwrap_err(), "model not loaded");
    }

    /// Two streams at once must not mix. This is the property the whole
    /// multi-conversation feature rests on, and §4.2 of the plan asks for it to
    /// be MEASURED rather than reasoned about: each consumer holds its own
    /// socket, buffer and silence counter, so the only way to find out whether
    /// that is really true is to run two and check the transcripts.
    #[test]
    fn two_concurrent_streams_do_not_interleave() {
        fn frames(word: &str, n: usize) -> String {
            let mut s = String::from(HEAD);
            for i in 0..n {
                s.push_str(&format!(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"{word}{i}\"}}}}\n\n"
                ));
            }
            s.push_str("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
            s
        }
        // Leaked so both scripts have 'static lifetime, as `serve` wants.
        let a: &'static [u8] = Box::leak(frames("A", 40).into_boxed_str()).as_bytes();
        let b: &'static [u8] = Box::leak(frames("B", 40).into_boxed_str()).as_bytes();
        let (ua, ub) = (serve(a), serve(b));
        let run_one = |url: String| {
            std::thread::spawn(move || {
                let cancel = AtomicBool::new(false);
                let mut text = String::new();
                let msgs = serde_json::json!([{ "role": "user", "content": "hi" }]);
                let out = super::stream_chat_inner(
                    &url,
                    &msgs,
                    "",
                    "m",
                    None,
                    &cancel,
                    &mut |t| text.push_str(t),
                    &mut |_| {},
                    &mut |_, _, _| {},
                    &mut |_, _, _| {},
                );
                (out, text)
            })
        };
        let (ha, hb) = (run_one(ua), run_one(ub));
        let (oa, ta) = ha.join().unwrap();
        let (ob, tb) = hb.join().unwrap();
        assert!(oa.is_ok() && ob.is_ok(), "{oa:?} {ob:?}");
        assert_eq!(ta, (0..40).map(|i| format!("A{i}")).collect::<String>());
        assert_eq!(tb, (0..40).map(|i| format!("B{i}")).collect::<String>());
    }

    /// Cancelling one conversation must not touch another's. The registry is
    /// keyed by request id, but "keyed by id" is exactly the kind of claim that
    /// is true until someone replaces the Vec with a single global flag.
    #[test]
    fn cancelling_one_request_leaves_the_others_running() {
        let a = super::chat_register("req-a");
        let b = super::chat_register("req-b");
        assert!(
            super::api_chat_cancel("req-a".into()),
            "a live id must be found"
        );
        assert!(a.load(std::sync::atomic::Ordering::SeqCst));
        assert!(
            !b.load(std::sync::atomic::Ordering::SeqCst),
            "cancelling A stopped B"
        );
        super::chat_unregister("req-a");
        // Unregistering A must not have taken B's entry with it, and a stop for
        // an id that has already finished must answer honestly (false) so the
        // UI can fall back to recovering its own state.
        assert!(
            !super::api_chat_cancel("req-a".into()),
            "a finished id must report not-found"
        );
        assert!(
            super::api_chat_cancel("req-b".into()),
            "B's registration was collateral damage"
        );
        super::chat_unregister("req-b");
    }

    /// Accept one connection, then hold it open in complete silence until the
    /// test releases it. This is the state a turn is in while it waits its
    /// place in the coordinator's intake queue (coord_main.c executes one
    /// request at a time): the socket is alive and not one byte arrives.
    fn serve_silent() -> (String, std::sync::Arc<AtomicBool>) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let d2 = done.clone();
        std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf);
            while !d2.load(std::sync::atomic::Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        });
        (format!("http://127.0.0.1:{port}"), done)
    }

    /// A stop pressed while the socket is silent must be acted on promptly.
    ///
    /// REGRESSION (2026-08-16). The cancel flag is only observable BETWEEN
    /// reads, and the read timeout used to be the full READ_TIMEOUT_S. A turn
    /// queued behind another one sends nothing, so the consumer sat parked in a
    /// single 300 s read and the stop button did nothing for up to five minutes
    /// — the user-visible bug was "it hangs, no text, and stop does not work".
    ///
    /// This test is sensitive to exactly that: set READ_SLICE_S back to
    /// READ_TIMEOUT_S and it stops finishing (verified by doing it).
    #[test]
    fn cancel_is_honoured_while_the_socket_is_silent() {
        let (url, done) = serve_silent();
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        let c2 = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            c2.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        let msgs = serde_json::json!([{ "role": "user", "content": "hi" }]);
        let t0 = std::time::Instant::now();
        let out = super::stream_chat_inner(
            &url,
            &msgs,
            "",
            "m",
            None,
            &cancel,
            &mut |_| {},
            &mut |_| {},
            &mut |_, _, _| {},
            &mut |_, _, _| {},
        );
        let dt = t0.elapsed();
        done.store(true, std::sync::atomic::Ordering::SeqCst);
        // A cancelled stream is a normal end, not a failure: whatever already
        // streamed in is kept and the turn is not marked as errored.
        assert!(
            out.is_ok(),
            "a cancelled stream must not be an error: {out:?}"
        );
        assert!(
            dt < std::time::Duration::from_secs(5),
            "cancel took {dt:?}; it must land within about one read slice"
        );
    }
}
