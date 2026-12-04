//! HTTP client for the qwen38-engine server. Endpoints: `/health`, `/v1/models`,
//! `/v1/stats`, `/v1/chat/completions` (SSE), `/v1/state/save`, `/v1/state/load`,
//! `/v1/cache/clear`. Streaming arrives in F1.

use std::time::Duration;

use reqwest::{Client, Response, StatusCode};
use serde_json::Value;

use crate::error::Error;

pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// What the server says about itself, gathered from `/health` + `/v1/models`.
#[derive(Debug, Clone)]
pub struct EngineInfo {
    pub base_url: String,
    pub healthy: bool,
    pub busy: bool,
    pub model: Option<String>,
    pub n_ctx: Option<u64>,
}

pub struct EngineClient {
    base_url: String,
    api_key: Option<String>,
    /// The engine's admin key (issue #89): the state endpoints want it in the header `X-Admin-Key`.
    admin_key: Option<String>,
    http: Client,
}

impl EngineClient {
    /// `base_url` must be http or https; a trailing slash is trimmed away.
    pub fn new(base_url: impl Into<String>, api_key: Option<String>) -> Result<Self, Error> {
        let raw = base_url.into();
        let trimmed = raw.trim().trim_end_matches('/').to_string();
        if !trimmed.starts_with("http://") && !trimmed.starts_with("https://") {
            return Err(Error::BadUrl { input: raw });
        }
        let http = Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(REQUEST_TIMEOUT)
            .build()
            .map_err(|e| Error::Io {
                action: "menyiapkan klien HTTP".to_string(),
                path: trimmed.clone(),
                cause: e.to_string(),
            })?;
        Ok(Self {
            base_url: trimmed,
            api_key,
            admin_key: None,
            http,
        })
    }

    /// Add the admin key, for the endpoints that change the state of the engine (issue #89).
    pub fn with_admin_key(mut self, admin_key: Option<String>) -> Self {
        self.admin_key = admin_key.filter(|k| !k.trim().is_empty());
        self
    }

    /// Trust one extra root certificate (PEM), for a self-hosted HTTPS proxy with its own local CA
    /// (issue #89: `start.sh --public` + Caddy `tls internal`). Rebuilds the HTTP client with the
    /// root added on top of the system store.
    pub fn with_ca_cert(mut self, ca_path: Option<String>) -> Result<Self, Error> {
        let Some(path) = ca_path.filter(|p| !p.trim().is_empty()) else {
            return Ok(self);
        };
        let pem = std::fs::read(&path).map_err(|e| Error::Io {
            action: "membaca sertifikat CA".to_string(),
            path: path.clone(),
            cause: e.to_string(),
        })?;
        let cert = reqwest::Certificate::from_pem(&pem).map_err(|e| Error::Io {
            action: "membaca sertifikat CA".to_string(),
            path: path.clone(),
            cause: e.to_string(),
        })?;
        self.http = Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(REQUEST_TIMEOUT)
            .add_root_certificate(cert)
            .build()
            .map_err(|e| Error::Io {
                action: "menyiapkan klien HTTP".to_string(),
                path,
                cause: e.to_string(),
            })?;
        Ok(self)
    }

    pub fn has_admin_key(&self) -> bool {
        self.admin_key.as_ref().is_some_and(|k| !k.is_empty())
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn has_key(&self) -> bool {
        self.api_key.as_ref().is_some_and(|k| !k.is_empty())
    }

    pub async fn health(&self) -> Result<(bool, bool), Error> {
        let resp = self.get("/health").await?;
        let v: Value = resp.json().await.map_err(|e| Error::Json {
            path: "/health".to_string(),
            cause: e.to_string(),
        })?;
        let healthy = v.pointer("/status").and_then(Value::as_str) == Some("ok");
        let busy = v.pointer("/busy").and_then(Value::as_bool).unwrap_or(false);
        Ok((healthy, busy))
    }

    /// Model id and context length from `/v1/models` (`data[0]`, `data[0].meta.n_ctx`).
    pub async fn models(&self) -> Result<(Option<String>, Option<u64>), Error> {
        let resp = self.get("/v1/models").await?;
        let v: Value = resp.json().await.map_err(|e| Error::Json {
            path: "/v1/models".to_string(),
            cause: e.to_string(),
        })?;
        let model = v
            .pointer("/data/0/id")
            .and_then(Value::as_str)
            .map(str::to_string);
        let n_ctx = v.pointer("/data/0/meta/n_ctx").and_then(Value::as_u64);
        Ok((model, n_ctx))
    }

    pub async fn stats(&self) -> Result<Value, Error> {
        let resp = self.get("/v1/stats").await?;
        resp.json().await.map_err(|e| Error::Json {
            path: "/v1/stats".to_string(),
            cause: e.to_string(),
        })
    }

    /// `/health` + `/v1/models`. Health errors stop the probe; a missing `n_ctx`
    /// only leaves the field `None`.
    pub async fn probe(&self) -> Result<EngineInfo, Error> {
        let (healthy, busy) = self.health().await?;
        let (model, n_ctx) = self.models().await.unwrap_or((None, None));
        Ok(EngineInfo {
            base_url: self.base_url.clone(),
            healthy,
            busy,
            model,
            n_ctx,
        })
    }

    /// POST builder with the bearer key already applied when a key is set.
    pub fn post(&self, url: &str) -> reqwest::RequestBuilder {
        let mut req = self.http.post(url);
        if let Some(key) = &self.api_key {
            if !key.is_empty() {
                req = req.bearer_auth(key);
            }
        }
        req
    }

    /// POST builder for the endpoints that change the state of the engine: it carries the admin key
    /// in the header `X-Admin-Key` (issue #89). The engine accepts the admin key alone, so a client
    /// that only holds it can still save and load the state.
    fn post_state(&self, url: &str) -> reqwest::RequestBuilder {
        let mut req = self.post(url);
        if let Some(key) = &self.admin_key {
            if !key.is_empty() {
                req = req.header("X-Admin-Key", key.as_str());
            }
        }
        req
    }

    /// POST `/v1/state/save`. A state save can take tens of seconds on a big context,
    /// so this one call gets its own longer timeout. The engine answers 400 when the
    /// server was started without `--state-save`.
    pub async fn save_state(&self) -> Result<String, Error> {
        let url = format!("{}/v1/state/save", self.base_url);
        let resp = self
            .post_state(&url)
            .timeout(Duration::from_secs(600))
            .send()
            .await
            .map_err(|e| self.transport_error(&url, e))?;
        match resp.status() {
            StatusCode::UNAUTHORIZED => {
                return Err(Error::Auth {
                    path: "/v1/state/save".to_string(),
                })
            }
            StatusCode::BAD_REQUEST => {
                let body = resp.text().await.unwrap_or_default();
                return Err(Error::Status {
                    status: 400,
                    path: "/v1/state/save".to_string(),
                    body,
                });
            }
            s if !s.is_success() => {
                return Err(Error::Status {
                    status: s.as_u16(),
                    path: "/v1/state/save".to_string(),
                    body: resp.text().await.unwrap_or_default(),
                })
            }
            _ => {}
        }
        let v: Value = resp.json().await.map_err(|e| Error::Json {
            path: "/v1/state/save".to_string(),
            cause: e.to_string(),
        })?;
        let tokens = v.pointer("/tokens").and_then(Value::as_u64).unwrap_or(0);
        let mib = v.pointer("/bytes").and_then(Value::as_u64).unwrap_or(0) as f64 / 1048576.0;
        let path = v
            .pointer("/path")
            .and_then(Value::as_str)
            .unwrap_or("(server path)")
            .to_string();
        Ok(format!(
            "state disimpan: {tokens} token, {mib:.1} MiB → {path}"
        ))
    }

    /// POST `/v1/state/load`: restore the KV the engine saved with `/v1/state/save`, so a resumed
    /// session extends the loaded tokens instead of prefilling the whole history (issue #101). The
    /// engine answers 400 when it was started without `--state-load`, and 500 with the reason when
    /// the file does not match the running model (the client then falls back to the transcript).
    pub async fn load_state(&self) -> Result<String, Error> {
        let path = "/v1/state/load";
        let url = format!("{}{}", self.base_url, path);
        let resp = self
            .post_state(&url)
            .timeout(Duration::from_secs(600))
            .send()
            .await
            .map_err(|e| self.transport_error(&url, e))?;
        match resp.status() {
            StatusCode::UNAUTHORIZED => {
                return Err(Error::Auth {
                    path: path.to_string(),
                })
            }
            StatusCode::BAD_REQUEST => {
                let body = resp.text().await.unwrap_or_default();
                return Err(Error::Status {
                    status: 400,
                    path: path.to_string(),
                    body,
                });
            }
            s if !s.is_success() => {
                return Err(Error::Status {
                    status: s.as_u16(),
                    path: path.to_string(),
                    body: resp.text().await.unwrap_or_default(),
                })
            }
            _ => {}
        }
        let v: Value = resp.json().await.map_err(|e| Error::Json {
            path: path.to_string(),
            cause: e.to_string(),
        })?;
        let tokens = v.pointer("/tokens").and_then(Value::as_u64).unwrap_or(0);
        let mib = v.pointer("/bytes").and_then(Value::as_u64).unwrap_or(0) as f64 / 1048576.0;
        Ok(format!("state dimuat: {tokens} token, {mib:.1} MiB"))
    }

    async fn get(&self, path: &str) -> Result<Response, Error> {
        let url = format!("{}{}", self.base_url, path);
        let mut req = self.http.get(&url);
        if let Some(key) = &self.api_key {
            if !key.is_empty() {
                req = req.bearer_auth(key);
            }
        }
        let resp = req
            .send()
            .await
            .map_err(|e| self.transport_error(&url, e))?;
        if resp.status() == StatusCode::UNAUTHORIZED {
            return Err(Error::Auth {
                path: path.to_string(),
            });
        }
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            return Err(Error::Status {
                status,
                path: path.to_string(),
                body,
            });
        }
        Ok(resp)
    }

    fn transport_error(&self, url: &str, e: reqwest::Error) -> Error {
        let cause = human_cause(&e);
        if e.is_timeout() {
            return Error::Connection {
                url: url.to_string(),
                cause,
            };
        }
        if e.is_connect() {
            if cause.to_lowercase().contains("dns") {
                return Error::Dns {
                    host: self.base_url.clone(),
                    cause,
                };
            }
            return Error::Connection {
                url: url.to_string(),
                cause,
            };
        }
        Error::Connection {
            url: url.to_string(),
            cause,
        }
    }
}

/// One short Indonesian phrase, not the raw reqwest sentence.
fn human_cause(e: &reqwest::Error) -> String {
    if e.is_timeout() {
        "waktu tunggu habis".to_string()
    } else if e.is_connect() {
        let text = e.to_string().to_lowercase();
        if text.contains("dns") {
            "DNS tidak menemukan alamat itu".to_string()
        } else if text.contains("refused") {
            "port menolak sambungan".to_string()
        } else {
            "sambungan TCP gagal".to_string()
        }
    } else if e.is_request() {
        "permintaan tidak bisa dikirim".to_string()
    } else {
        "sambungan terputus".to_string()
    }
}

impl std::fmt::Debug for EngineClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineClient")
            .field("base_url", &self.base_url)
            .field(
                "api_key",
                &self
                    .api_key
                    .as_ref()
                    .map(|k| if k.is_empty() { "kosong" } else { "ada" }),
            )
            .field(
                "admin_key",
                &self
                    .admin_key
                    .as_ref()
                    .map(|k| if k.is_empty() { "kosong" } else { "ada" }),
            )
            .finish()
    }
}
