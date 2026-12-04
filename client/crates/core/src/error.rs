//! Errors that always carry one next step, in Indonesian.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    /// TCP connect failed. The server may be down, the port closed, or the host unreachable.
    #[error("cannot connect to {url} ({cause})")]
    Connection { url: String, cause: String },

    /// The name did not resolve. Distinct from Connection so `doctor` can name DNS.
    #[error("name {host} not found ({cause})")]
    Dns { host: String, cause: String },

    /// The server answered 401: no key, or the key is wrong.
    #[error("server rejected API key when requesting {path}")]
    Auth { path: String },

    /// Any other non-success status.
    #[error("Server returned {status} for {path}: {body}")]
    Status {
        status: u16,
        path: String,
        body: String,
    },

    /// The body was not JSON.
    #[error("server answer for {path} is not valid JSON ({cause})")]
    Json { path: String, cause: String },

    /// The base URL is not http or https.
    #[error("Base URL must use http or https: {input}")]
    BadUrl { input: String },

    /// A local file could not be read or written.
    #[error("can't {action} {path} ({cause})")]
    Io {
        action: String,
        path: String,
        cause: String,
    },

    /// No server saved yet and none on the command line.
    #[error("No server configured")]
    NoProfile,

    /// The server answer lacks a field the client needs.
    #[error("server does not report {field} in {path}")]
    MissingField { field: String, path: String },
}

impl Error {
    /// One concrete thing the user does next. Always non-empty.
    pub fn next_step(&self) -> String {
        match self {
            Error::Connection { .. } => {
                "Start the engine (scripts/serve.sh) or check the ip and port; then `qwen38-client doctor`.".to_string()
            }
            Error::Dns { .. } => {
                "Use the direct IP (example http://192.168.1.10:8080), not the name.".to_string()
            }
            Error::Auth { .. } => {
                "Take the API key from the dashboard http://<ip>:8080/admin, then `qwen38-client set-server <url> --api-key <key>`."
                    .to_string()
            }
            Error::Status { path, status, .. } => {
                if path == "/v1/state/save" && *status == 400 {
                    "Start the engine with `--state-save <path>`, then retry. State saving is currently disabled."
                        .to_string()
                } else if path == "/v1/state/load" && *status == 400 {
                    "Start the engine with `--state-load <path>` using the same file as `--state-save`. Until then, resume uses the transcript."
                        .to_string()
                } else {
                    format!("Open {path} in a browser to inspect the response. If it returns 404, update the engine.")
                }
            }
            Error::Json { .. } => {
                "Make sure the url points to the engine, not to another page (example: not the IP camera or router).".to_string()
            }
            Error::BadUrl { .. } => "Repeat with format http://<ip>:8080.".to_string(),
            Error::Io { .. } => "Check configuration folder permissions, then run the same command again.".to_string(),
            Error::NoProfile => {
                "Run `qwen38-client set-server http://<ip>:8080`, or `qwen38-client` without arguments then paste the URL."
                    .to_string()
            }
            Error::MissingField { field, .. } => {
                format!("Update the engine (field {field} is present in the latest build), or report the engine version in the issue.")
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
