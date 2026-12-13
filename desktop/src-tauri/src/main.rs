#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Orchestra desktop backend (Tauri 2.0).
//! Probes the Orchestra FastAPI control plane and exposes desktop commands.

use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;
use tauri::{command, Builder};

const DEFAULT_BACKEND_URL: &str = "http://127.0.0.1:8001";

#[derive(Debug, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub mode: String,
    pub backend_url: String,
    pub detail: Option<String>,
}

fn parse_http_host_port(url: &str) -> Result<(String, u16, String), String> {
    let trimmed = url.trim().trim_end_matches('/');
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| format!("unsupported URL scheme for native probe: {trimmed}"))?;
    let (host_port, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let (host, port) = if let Some(stripped) = host_port.strip_prefix('[') {
        let end = stripped
            .find(']')
            .ok_or_else(|| "invalid IPv6 host".to_string())?;
        let h = &stripped[..end];
        let p = stripped[end + 1..]
            .strip_prefix(':')
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(80);
        (format!("[{h}]"), p)
    } else if let Some((h, p_str)) = host_port.rsplit_once(':') {
        let p = p_str
            .parse::<u16>()
            .map_err(|_| format!("invalid port in URL: {trimmed}"))?;
        (h.to_string(), p)
    } else {
        (host_port.to_string(), 80)
    };
    Ok((host, port, base_path.to_string()))
}

fn probe_backend_live(backend_url: &str) -> Result<String, String> {
    let (host, port, base_path) = parse_http_host_port(backend_url)?;
    let addr_host = host.trim_start_matches('[').trim_end_matches(']');
    let addrs: Vec<_> = (addr_host, port)
        .to_socket_addrs()
        .map_err(|e| format!("DNS resolution failed: {e}"))?
        .collect();
    let addr = addrs
        .first()
        .ok_or_else(|| "no socket address resolved".to_string())?;

    let mut stream = TcpStream::connect_timeout(addr, Duration::from_secs(2))
        .map_err(|e| format!("connection failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

    let path = format!("{}/health/live", base_path.trim_end_matches('/'));
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nAccept: application/json\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write failed: {e}"))?;

    let mut buf = String::new();
    stream
        .read_to_string(&mut buf)
        .map_err(|e| format!("read failed: {e}"))?;
    let status_line = buf.lines().next().unwrap_or_default().to_string();
    if status_line.contains(" 200 ") {
        Ok(status_line)
    } else {
        Err(format!("unexpected status: {status_line}"))
    }
}

#[command]
async fn health(backend_url: Option<String>) -> Result<HealthResponse, String> {
    let target = backend_url
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_BACKEND_URL.to_string());
    let target_clone = target.clone();
    let probe = tauri::async_runtime::spawn_blocking(move || probe_backend_live(&target_clone))
        .await
        .map_err(|e| format!("probe join error: {e}"))?;

    match probe {
        Ok(line) => Ok(HealthResponse {
            status: "ok".to_string(),
            mode: "backend".to_string(),
            backend_url: target,
            detail: Some(line),
        }),
        Err(err) => Ok(HealthResponse {
            status: "unreachable".to_string(),
            mode: "backend".to_string(),
            backend_url: target,
            detail: Some(err),
        }),
    }
}

#[command]
fn get_default_backend_url() -> String {
    "http://localhost:8001".to_string()
}

fn main() {
    Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_shell::init())
        .invoke_handler(tauri::generate_handler![health, get_default_backend_url])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
