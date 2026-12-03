//! qwen38-client: terminal client for qwen38-engine.
//!
//! F1 adds chat, set-server, and stats. Without a subcommand the CLI opens the chat
//! session (asking for the URL once when no server is saved yet).

mod commands;
mod ui;

use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(
    name = "qwen38-client",
    version,
    about = "Klien terminal untuk qwen38-engine",
    after_help = "Tanpa argumen: sesi chat. Dokumen: client/README.md"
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

    /// Tes koneksi lalu simpan server sebagai default.
    SetServer {
        /// URL engine, contoh http://192.168.1.10:8080.
        base_url: String,

        /// API key; kalau server belum memakai auth, kosongkan.
        #[arg(long)]
        api_key: Option<String>,
    },

    /// REPL chat streaming ke terminal.
    Chat {
        /// Suhu sampling.
        #[arg(long, default_value_t = 0.7)]
        temp: f32,

        /// Batas token jawaban.
        #[arg(long, default_value_t = 4096)]
        max_tokens: u32,

        /// Nonaktifkan pemakaian-ulang KV server (cache_prompt=false).
        #[arg(long)]
        no_reuse: bool,
    },

    /// Tabel dari /v1/stats; --watch menyegarkan tiap 2 detik.
    Stats {
        /// Segarkan terus sampai Ctrl+C.
        #[arg(long)]
        watch: bool,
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
        Some(Command::SetServer { base_url, api_key }) => {
            commands::set_server::run(&base_url, api_key).await.0
        }
        Some(Command::Chat {
            temp,
            max_tokens,
            no_reuse,
        }) => {
            commands::chat::run(
                commands::chat::Options {
                    temperature: temp,
                    max_tokens,
                    reuse_cache: !no_reuse,
                },
                None,
            )
            .await
        }
        Some(Command::Stats { watch }) => commands::stats::run(watch).await,
        None => commands::chat::run(commands::chat::Options::default(), None).await,
    };

    std::process::exit(result);
}
