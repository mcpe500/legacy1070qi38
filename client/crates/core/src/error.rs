//! Errors that always carry one next step, in Indonesian.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    /// TCP connect failed. The server may be down, the port closed, or the host unreachable.
    #[error("tidak bisa menyambung ke {url} ({cause})")]
    Connection { url: String, cause: String },

    /// The name did not resolve. Distinct from Connection so `doctor` can name DNS.
    #[error("nama {host} tidak ditemukan ({cause})")]
    Dns { host: String, cause: String },

    /// The server answered 401: no key, or the key is wrong.
    #[error("server menolak API key saat meminta {path}")]
    Auth { path: String },

    /// Any other non-success status.
    #[error("server menjawab {status} untuk {path}: {body}")]
    Status {
        status: u16,
        path: String,
        body: String,
    },

    /// The body was not JSON.
    #[error("jawaban server untuk {path} bukan JSON yang sah ({cause})")]
    Json { path: String, cause: String },

    /// The base URL is not http or https.
    #[error("base URL tidak memakai http atau https: {input}")]
    BadUrl { input: String },

    /// A local file could not be read or written.
    #[error("tidak bisa {action} {path} ({cause})")]
    Io {
        action: String,
        path: String,
        cause: String,
    },

    /// No server saved yet and none on the command line.
    #[error("belum ada server yang tersimpan")]
    NoProfile,

    /// The server answer lacks a field the client needs.
    #[error("server tidak melaporkan {field} di {path}")]
    MissingField { field: String, path: String },
}

impl Error {
    /// One concrete thing the user does next. Always non-empty.
    pub fn next_step(&self) -> String {
        match self {
            Error::Connection { .. } => {
                "Nyalakan engine (scripts/serve.sh) atau periksa ip dan port; lalu `qwen38-client doctor`.".to_string()
            }
            Error::Dns { .. } => {
                "Pakai ip langsung (contoh http://192.168.1.10:8080), bukan nama.".to_string()
            }
            Error::Auth { .. } => {
                "Ambil API key dari dashboard http://<ip>:8080/admin, lalu `qwen38-client set-server <url> --api-key <key>`."
                    .to_string()
            }
            Error::Status { path, status, .. } => {
                if path == "/v1/state/save" && *status == 400 {
                    "Nyalakan engine dengan `--state-save <path>` (state-save sekarang mati), lalu ulangi."
                        .to_string()
                } else if path == "/v1/state/load" && *status == 400 {
                    "Nyalakan engine dengan `--state-load <path>` — berkas yang sama dengan `--state-save` (state-load sekarang mati); tanpa itu resume tetap jalan lewat transkrip."
                        .to_string()
                } else {
                    format!("Buka {path} di browser untuk melihat jawaban server; kalau 404, engine-nya terlalu lama.")
                }
            }
            Error::Json { .. } => {
                "Pastikan url menunjuk ke engine, bukan ke halaman lain (contoh: bukan IP kamera atau router).".to_string()
            }
            Error::BadUrl { .. } => "Ulangi dengan format http://<ip>:8080.".to_string(),
            Error::Io { .. } => "Periksa izin folder konfigurasi, lalu jalankan perintah yang sama lagi.".to_string(),
            Error::NoProfile => {
                "Jalankan `qwen38-client set-server http://<ip>:8080`, atau `qwen38-client` tanpa argumen lalu tempel URL."
                    .to_string()
            }
            Error::MissingField { field, .. } => {
                format!("Perbarui engine (field {field} hadir di build terbaru), atau laporkan versi engine di issue.")
            }
        }
    }

    /// Process exit code for scripts: 1 for connection and config, 2 for auth.
    pub fn exit_code(&self) -> i32 {
        match self {
            Error::Auth { .. } => 2,
            _ => 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_variant() -> Vec<Error> {
        vec![
            Error::Connection {
                url: "http://x:1".into(),
                cause: "refused".into(),
            },
            Error::Dns {
                host: "x".into(),
                cause: "not found".into(),
            },
            Error::Auth {
                path: "/v1/models".into(),
            },
            Error::Status {
                status: 500,
                path: "/v1/stats".into(),
                body: "boom".into(),
            },
            Error::Status {
                status: 400,
                path: "/v1/state/save".into(),
                body: "no --state-save".into(),
            },
            Error::Json {
                path: "/v1/models".into(),
                cause: "eof".into(),
            },
            Error::BadUrl {
                input: "ftp://x".into(),
            },
            Error::Io {
                action: "menulis".into(),
                path: "/tmp/x".into(),
                cause: "denied".into(),
            },
            Error::NoProfile,
            Error::MissingField {
                field: "n_ctx".into(),
                path: "/v1/models".into(),
            },
        ]
    }

    #[test]
    fn every_variant_has_a_next_step() {
        for e in every_variant() {
            let step = e.next_step();
            assert!(!step.trim().is_empty(), "{e:?} has an empty next step");
            assert!(
                step.ends_with('.'),
                "{e:?} next step should end with a period: {step}"
            );
        }
    }

    #[test]
    fn only_auth_exits_two() {
        for e in every_variant() {
            let want = if matches!(e, Error::Auth { .. }) {
                2
            } else {
                1
            };
            assert_eq!(e.exit_code(), want, "{e:?}");
        }
    }

    #[test]
    fn display_reads_like_a_sentence() {
        let e = Error::Auth {
            path: "/v1/models".into(),
        };
        assert!(e.to_string().contains("/v1/models"));
    }
}
