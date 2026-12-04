//! `doctor`: connection diagnosis. One check per thing that can be wrong, each with a
//! next step. Exit codes: 0 healthy, 1 connection or config, 2 auth.

use crate::engine::{EngineClient, EngineInfo};
use crate::error::Error;
use crate::profile::{self, Profile};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ok,
    Fail,
}

#[derive(Debug, Clone)]
pub struct Check {
    pub name: String,
    pub status: Status,
    pub detail: String,
    pub next_step: Option<String>,
}

impl Check {
    fn ok(name: &str, detail: impl Into<String>) -> Self {
        Check {
            name: name.to_string(),
            status: Status::Ok,
            detail: detail.into(),
            next_step: None,
        }
    }

    fn fail(name: &str, detail: impl Into<String>, next_step: impl Into<String>) -> Self {
        Check {
            name: name.to_string(),
            status: Status::Fail,
            detail: detail.into(),
            next_step: Some(next_step.into()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Report {
    pub base_url: Option<String>,
    pub checks: Vec<Check>,
    pub info: Option<EngineInfo>,
    /// True when at least one failure was an auth rejection.
    pub auth_failed: bool,
    /// True when the run used an API key (issue #89: the key must not travel over plain http).
    pub has_key: bool,
}

impl Report {
    pub fn ready(&self) -> bool {
        !self.checks.is_empty() && self.checks.iter().all(|c| c.status == Status::Ok)
    }

    /// 0 healthy, 2 auth, 1 everything else.
    pub fn exit_code(&self) -> i32 {
        if self.ready() {
            0
        } else if self.auth_failed {
            2
        } else {
            1
        }
    }

    pub fn failures(&self) -> impl Iterator<Item = &Check> {
        self.checks.iter().filter(|c| c.status == Status::Fail)
    }
}

/// Run every check against `base_url`, or the saved profile when `base_url` is `None`.
pub async fn run(base_url: Option<String>, api_key: Option<String>, ca_cert: Option<String>) -> Report {
    let saved = if base_url.is_none() {
        profile::load().ok().flatten()
    } else {
        None
    };
    run_with_profile(base_url, api_key, ca_cert, saved).await
}

/// Same as [`run`], with the profile passed in. Tests use this so they never touch
/// the real config directory.
pub async fn run_with_profile(
    base_url: Option<String>,
    api_key: Option<String>,
    ca_cert: Option<String>,
    saved: Option<Profile>,
) -> Report {
    let mut checks = Vec::new();
    let mut info = None;
    let mut auth_failed = false;

    let resolved: Option<(String, Option<String>, Option<String>)> = match base_url {
        Some(url) => Some((url, api_key.clone(), ca_cert)),
        None => match saved {
            Some(p) => Some((p.base_url, p.api_key.or(api_key), p.ca_cert)),
            None => None,
        },
    };

    let (url, key, ca) = match resolved {
        Some(parts) => parts,
        None => {
            checks.push(Check::fail(
                "server tersimpan",
                "belum ada server yang dipakai",
                Error::NoProfile.next_step(),
            ));
            return Report {
                base_url: None,
                checks,
                info: None,
                auth_failed,
                has_key: false,
            };
        }
    };

    checks.push(Check::ok("server dipakai", url.clone()));
    let has_key = key.as_ref().is_some_and(|k| !k.trim().is_empty());

    let client = match EngineClient::new(url.clone(), key)
        .and_then(|c| c.with_ca_cert(ca))
    {
        Ok(c) => c,
        Err(e) => {
            if let Error::Auth { .. } = e {
                auth_failed = true;
            }
            checks.push(Check::fail("base URL sah", e.to_string(), e.next_step()));
            return Report {
                base_url: Some(url),
                checks,
                info: None,
                auth_failed,
                has_key,
            };
        }
    };

    match client.health().await {
        Ok((true, busy)) => {
            let mut detail = "server menjawab /health".to_string();
            if busy {
                detail.push_str(" — engine sedang mengerjakan request lain");
            }
            checks.push(Check::ok("sambungan server", detail));
        }
        Ok((false, _)) => checks.push(Check::fail(
            "sambungan server",
            "/health menjawab tapi statusnya bukan ok",
            "Restart engine, lalu ulangi `qwen38-client doctor`.",
        )),
        Err(e) => {
            if let Error::Auth { .. } = e {
                auth_failed = true;
            }
            checks.push(Check::fail(
                "sambungan server",
                e.to_string(),
                e.next_step(),
            ));
            return Report {
                base_url: Some(url),
                checks,
                info: None,
                auth_failed,
                has_key,
            };
        }
    }

    match client.models().await {
        Ok((model, n_ctx)) => {
            let mut detail = String::new();
            if let Some(m) = &model {
                detail.push_str(&format!("model {m}"));
            } else {
                detail.push_str("server tidak melaporkan nama model");
            }
            if let Some(n) = n_ctx {
                detail.push_str(&format!(", konteks {n} token"));
            } else {
                detail.push_str(", panjang konteks tidak diketahui");
            }
            if client.has_key() {
                detail.push_str(", key diterima");
            } else {
                detail.push_str(", tanpa key (server tidak memintanya)");
            }
            checks.push(Check::ok("model dan konteks", detail));
        }
        Err(e) => {
            if let Error::Auth { .. } = e {
                auth_failed = true;
            }
            checks.push(Check::fail(
                "model dan konteks",
                e.to_string(),
                e.next_step(),
            ));
        }
    }

    if let Ok(engine_info) = client.probe().await {
        info = Some(engine_info);
    }

    Report {
        base_url: Some(url),
        checks,
        info,
        auth_failed,
        has_key,
    }
}

/// Load the profile for commands that need it without asking again.
pub fn saved_profile() -> Result<Profile, Error> {
    match profile::load()? {
        Some(p) => Ok(p),
        None => Err(Error::NoProfile),
    }
}
