//! qwen38-client: terminal client for qwen38-engine.
//!
//! F2a: the default session is now a full-screen TUI (transcript, input, status bar).
//! `--plain` keeps the F1 line-based REPL, and is what runs when stdout is not a
//! terminal (pipes, tests, CI).

mod agent;
mod attach;
mod commands;
mod context;
mod mcp;
mod memory;
mod session;
mod skills;
mod tools;
mod tui;
mod ui;

use clap::{Parser, Subcommand};
use std::io::IsTerminal;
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

    /// Satu prompt non-interaktif: jawab, keluar. Tanpa REPL, tanpa pertanyaan.
    #[arg(short = 'p', long, conflicts_with = "command")]
    print: Option<String>,

    /// Format keluaran untuk -p: teks biasa atau JSON penuh.
    #[arg(long, value_enum, default_value_t = OutputFormat::Text, requires = "print")]
    output: OutputFormat,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Text,
    Json,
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

        /// Sertifikat root (PEM) untuk HTTPS proxy dengan CA sendiri (issue #89).
        #[arg(long)]
        ca_cert: Option<String>,
    },

    /// Tes koneksi lalu simpan server sebagai default.
    SetServer {
        /// URL engine, contoh http://192.168.1.10:8080.
        base_url: String,

        /// API key; kalau server belum memakai auth, kosongkan.
        #[arg(long)]
        api_key: Option<String>,

        /// Admin key engine (issue #89): untuk endpoint yang mengubah state server.
        #[arg(long)]
        admin_key: Option<String>,

        /// Berkas sertifikat root (PEM) untuk HTTPS proxy dengan CA sendiri (issue #89).
        #[arg(long)]
        ca_cert: Option<String>,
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

        /// Lanjutkan sesi terakhir: transkrip + state engine bila cocok (issue #101).
        #[arg(long)]
        resume: bool,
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

    let result = if let Some(prompt) = cli.print {
        let options = commands::chat::Options {
            temperature: 0.7,
            max_tokens: 4096,
            reuse_cache: true,
            resume: false,
        };
        let output = commands::oneshot::Options {
            temperature: options.temperature,
            max_tokens: options.max_tokens,
            reuse_cache: options.reuse_cache,
            json: cli.output == OutputFormat::Json,
        };
        commands::oneshot::run(&prompt, &output).await
    } else {
        match cli.command {
            Some(Command::Doctor {
                base_url,
                api_key,
                ca_cert,
            }) => commands::doctor::run(base_url, api_key, ca_cert).await,
            Some(Command::SetServer {
                base_url,
                api_key,
                admin_key,
                ca_cert,
            }) => {
                commands::set_server::run(&base_url, api_key, admin_key, ca_cert)
                    .await
                    .0
            }
            Some(Command::Chat {
                temp,
                max_tokens,
                no_reuse,
                resume,
            }) => {
                let options = commands::chat::Options {
                    temperature: temp,
                    max_tokens,
                    reuse_cache: !no_reuse,
                    resume,
                };
                chat_entry(options, cli.plain).await
            }
            Some(Command::Stats { watch }) => commands::stats::run(watch).await,
            None => chat_entry(commands::chat::Options::default(), cli.plain).await,
        }
    };

    std::process::exit(result);
}

/// TUI when stdout is a terminal and plain mode was not forced.
async fn chat_entry(options: commands::chat::Options, plain: bool) -> i32 {
    let use_tui = !plain && std::io::stdout().is_terminal();
    if !use_tui {
        return commands::chat::run(options, None).await;
    }
    match commands::chat::session_for_tui(&options).await {
        Ok(mut session) => {
            session.start_mcp().await;
            session.seed_system_prompt().await;
            tui::run(tui::app::App::new(session)).await.unwrap_or(1)
        }
        Err(code) => code,
    }
}
