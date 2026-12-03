//! kiro-client: terminal client for qwen38-engine.
//!
//! F0 (this phase) delivers the scaffold, the CI matrix, and `doctor`.
//! `chat`, `set-server`, and `stats` arrive in the next phase.

mod commands;
mod ui;

use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(
    name = "kiro-client",
    version,
    about = "Klien terminal untuk qwen38-engine",
    after_help = "Tanpa argumen: sesi chat (fase berikutnya). Dokumen: client/README.md"
)]
struct Cli {
    /// Tanpa warna sama sekali (dihormati juga oleh NO_COLOR).
    #[arg(long, global = true)]
    plain: bool,

    /// Log verbose ke stderr; diam secara default.
    #[arg(long, global = true)]
    verbose: bool,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Cek sambungan: URL, server, API key, model, panjang konteks.
    Doctor {
        /// URL server; kalau kosong dipakai server yang tersimpan.
        base_url: Option<String>,

        /// API key untuk sekali ini (bukan disimpan).
        #[arg(long)]
        api_key: Option<String>,
    },
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    ui::set_plain(cli.plain);

    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(if cli.verbose { "info" } else { "warn" }));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();

    let result = match cli.command {
        Some(Command::Doctor { base_url, api_key }) => {
            commands::doctor::run(base_url, api_key).await
        }
        None => commands::doctor::run(None, None).await,
    };

    std::process::exit(result);
}
