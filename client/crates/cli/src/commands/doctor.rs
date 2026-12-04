//! `qwen38-client doctor`: one line per check, then the verdict.
//!
//! Exit codes: 0 healthy ("READY"), 1 connection or config, 2 auth.

use qwen38_core::run_doctor;

use crate::mcp;
use crate::ui;

pub async fn run(
    base_url: Option<String>,
    api_key: Option<String>,
    ca_cert: Option<String>,
) -> i32 {
    let report = run_doctor(base_url, api_key, ca_cert).await;

    if let Some(url) = &report.base_url {
        println!("{}", ui::silk_dim(&format!("server   {url}")));
        // Issue #89: a plain http URL to another machine carries the key and the chat in clear text.
        if let Some(warning) = qwen38_core::transport::key_warning(url, report.has_key) {
            println!("{}", ui::fault(&warning));
        }
    }
    for check in &report.checks {
        let status = if check.status == qwen38_core::doctor::Status::Ok {
            "ok"
        } else {
            "failed"
        };
        println!("{}", ui::check_row(status, &check.name, &check.detail));
    }

    if report.ready() {
        if let Some(info) = &report.info {
            let mut summary = String::from("READY");
            if let Some(model) = &info.model {
                summary.push_str(&format!(" — {model}"));
            }
            if let Some(n_ctx) = info.n_ctx {
                summary.push_str(&format!(", context {n_ctx} tokens"));
            }
            println!("{}", ui::gold(&summary));
        } else {
            println!("{}", ui::gold("READY"));
        }
        let workdir = std::env::current_dir().unwrap_or_else(|_| ".".into());
        let memory = crate::memory::load(&workdir);
        let skills = crate::skills::discover(&workdir);
        println!(
            "{}",
            ui::silk_dim(&format!(
                "instructions {}   skills {} registered",
                memory.summary(),
                skills.len()
            ))
        );
        let config = mcp::load_config(&workdir);
        if !config.servers.is_empty() || !config.problems.is_empty() {
            let manager = mcp::McpManager::start_all(&config).await;
            for line in manager.status_lines().await {
                println!("{}", ui::silk_dim(&format!("mcp       {line}")));
            }
        }
        return 0;
    }

    println!("{}", ui::fault("NOT READY"));
    let mut shown = 0usize;
    for check in report.failures() {
        if let Some(step) = &check.next_step {
            println!("{}", ui::silk_dim(&format!("Next step: {step}")));
            shown += 1;
        }
    }
    if shown == 0 {
        println!(
            "{}",
            ui::silk_dim("Next step: retry with --verbose, then report the issue.")
        );
    }
    report.exit_code()
}
