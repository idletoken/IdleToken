//! Local desktop assembly. Data, credentials and process ownership are scoped
//! to this application's own identifier. There is no host command to pick an
//! executable, override a catalog, or directly prepare a component.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde_json::Value;
use std::time::{Duration, Instant};
use tauri::Manager;
use tauri_plugin_shell::ShellExt;

mod adapter;
mod desktop_bridge;
mod distribution;
mod engine;
mod live_resources;
mod local_package;
mod runtime_components;
mod setup;
mod weights;

include!("local_ipc.rs");

fn main() {
    #[cfg(target_os = "linux")]
    if std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none() {
        std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1");
    }
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _, _| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.unminimize();
                let _ = window.show();
                let _ = window.set_focus();
            }
        }))
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_dialog::init())
        .manage(engine::Engine::default())
        .invoke_handler(tauri::generate_handler![
            probe_resources,
            cpu_name,
            live_resources::local_resources,
            distribution::local_catalog,
            distribution::local_refresh_catalog,
            local_package::deployment::local_deployment_preview,
            local_package::deployment::local_deployment_start,
            local_package::deployment::local_deployment_status,
            local_package::deployment::local_deployment_cancel,
            local_package::deployment::local_deployment_stop,
            local_package::deployment::local_deployment_integrated,
            setup::deployment_check,
            api_chat_stream,
            api_chat_cancel,
            api_stats,
            engine::engine_status,
            engine::engine_logs,
            weights::weights_verify,
            weights::weights_default_dir,
            weights::weights_state,
            weights::catalog_files,
            weights::weights_adopt,
            weights::weights_list,
            weights::weights_delete,
        ])
        .build(tauri::generate_context!())
        .expect("failed to start IdleToken")
        .run(|app, event| {
            if matches!(event, tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit) {
                local_package::deployment::shutdown();
                let _ = engine::stop_all(app);
            }
        });
}
