//! `qwen38-client set-server <url> [--api-key K] [--admin-key K]`: test the connection, then save.
//! Also the interactive fallback when no server is saved yet.

use qwen38_core::{profile, transport, EngineClient};

use crate::ui;

/// What the probe found. Returned so a caller (the chat session) can reuse the info
/// without a second probe.
#[expect(
    dead_code,
    reason = "fields read once chat reuses the probe result in F2"
)]
pub struct Saved {
    pub base_url: String,
    pub model: Option<String>,
    pub n_ctx: Option<u64>,
}

/// Connect, then write the profile. Errors come back as an exit code plus the text.
pub async fn run(
    base_url: &str,
    api_key: Option<String>,
    admin_key: Option<String>,
    ca_cert: Option<String>,
) -> (i32, Option<Saved>) {
    match EngineClient::new(base_url, api_key.clone())
        .map(|c| c.with_admin_key(admin_key.clone()))
        .and_then(|c| c.with_ca_cert(ca_cert.clone()))
    {
        Ok(client) => match client.probe().await {
            Ok(info) => {
                let profile = profile::Profile::new(&info.base_url, api_key)
                    .with_admin_key(admin_key)
                    .with_ca_cert(ca_cert);
                // Issue #89: a plain http URL to another machine carries the key in clear text.
                if let Some(warning) = transport::key_warning(&info.base_url, client.has_key()) {
                    println!("{}", ui::fault(&warning));
                }
                match profile::save(&profile) {
                    Ok(path) => {
                        let mut line = format!(
                            "Server profile saved to {}",
                            ui::silk_dim(&path.display().to_string())
                        );
                        if let Some(model) = &info.model {
                            line.push_str(&format!(" — {model}"));
                        }
                        if let Some(n) = info.n_ctx {
                            line.push_str(&format!(", context {n} tokens"));
                        }
                        println!("{line}");
                        println!("{}", ui::gold("READY"));
                        (
                            0,
                            Some(Saved {
                                base_url: info.base_url,
                                model: info.model,
                                n_ctx: info.n_ctx,
                            }),
                        )
                    }
                    Err(e) => {
                        println!("{}", ui::fault(&format!("failed to save profile: {e}")));
                        println!("{}", ui::silk_dim(&format!("Next step: {}", e.next_step())));
                        (1, None)
                    }
                }
            }
            Err(e) => {
                println!("{}", ui::fault(&format!("connection failed: {e}")));
                println!("{}", ui::silk_dim(&format!("Next step: {}", e.next_step())));
                (e.exit_code(), None)
            }
        },
        Err(e) => {
            println!("{}", ui::fault(&format!("Invalid server URL: {e}")));
            println!("{}", ui::silk_dim(&format!("Next step: {}", e.next_step())));
            (e.exit_code(), None)
        }
    }
}
