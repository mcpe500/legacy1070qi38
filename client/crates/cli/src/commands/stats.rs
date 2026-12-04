//! `qwen38-client stats [--watch]`: the `/v1/stats` table, once or refreshed.
//! Live numbers are amber; nothing else is.

use qwen38_core::{profile, EngineClient};
use std::time::Duration;

use crate::ui;

fn row(label: &str, value: &str, live: bool) -> String {
    if live {
        format!("  {:<16} {}", ui::silk_dim(label), ui::amber(value))
    } else {
        format!("  {:<16} {}", ui::silk_dim(label), ui::silk(value))
    }
}

fn num(v: f64, unit: &str) -> String {
    format!("{v:.1}{unit}")
}

fn print_stats(v: &serde_json::Value) {
    let get = |key: &str| v.get(key).and_then(serde_json::Value::as_f64);
    let model = v
        .get("model_name")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("-");
    println!("  {:<16} {}", ui::silk_dim("model"), ui::silk(model));
    if let (Some(vram), Some(ctx)) = (get("vram_mib"), get("ctx")) {
        println!(
            "{}",
            row("vram", &format!("{vram:.0} MiB / budget 7373"), true)
        );
        let _ = ctx;
    }
    if let Some(rss) = get("rss_mib") {
        println!("{}", row("rss", &num(rss, " MiB"), true));
    }
    if let Some(tokens) = get("cached_tokens") {
        let ctx = get("ctx").unwrap_or(0.0) as u64;
        println!(
            "{}",
            row(
                "kv terpakai",
                &format!("{} / {ctx} token", tokens as u64),
                true
            )
        );
    }
    if let Some(busy) = v.get("busy").and_then(serde_json::Value::as_bool) {
        let state = if busy {
            "sedang mengerjakan request"
        } else {
            "diam"
        };
        println!("{}", row("engine", state, busy));
    }
    if let Some(mtp) = v.get("mtp_available").and_then(serde_json::Value::as_bool) {
        println!(
            "{}",
            row("mtp", if mtp { "tersedia" } else { "tidak" }, false)
        );
    }
    if let Some(up) = get("uptime_s") {
        println!("{}", row("uptime", &format!("{up:.0} s"), false));
    }
}

pub async fn run(watch: bool) -> i32 {
    let profile = match profile::load() {
        Ok(Some(p)) => p,
        Ok(None) => {
            println!("{}", ui::fault("belum ada server tersimpan"));
            println!(
                "{}",
                ui::silk_dim("langkah: qwen38-client set-server http://<ip>:8080")
            );
            return 1;
        }
        Err(e) => {
            println!("{}", ui::fault(&format!("profil rusak: {e}")));
            println!("{}", ui::silk_dim(&format!("langkah: {}", e.next_step())));
            return 1;
        }
    };
    let client = match EngineClient::new(profile.base_url.clone(), profile.api_key)
        .map(|c| c.with_admin_key(profile.admin_key.clone()))
        .and_then(|c| c.with_ca_cert(profile.ca_cert.clone()))
    {
        Ok(c) => c,
        Err(e) => {
            println!("{}", ui::fault(&format!("{e}")));
            println!("{}", ui::silk_dim(&format!("langkah: {}", e.next_step())));
            return e.exit_code();
        }
    };

    loop {
        match client.stats().await {
            Ok(v) => print_stats(&v),
            Err(e) => {
                println!("{}", ui::fault(&format!("{e}")));
                println!("{}", ui::silk_dim(&format!("langkah: {}", e.next_step())));
                return e.exit_code();
            }
        }
        if !watch {
            return 0;
        }
        // Ctrl+C stops the watch; the table stays on screen.
        tokio::select! {
            _ = tokio::signal::ctrl_c() => return 0,
            _ = tokio::time::sleep(Duration::from_secs(2)) => {
                print!("\x1b[H\x1b[2J");
            }
        }
    }
}
