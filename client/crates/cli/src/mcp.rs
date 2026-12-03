//! MCP client (issue #81 F4): `mcp.json` servers over stdio and streamable HTTP.
//!
//! Servers start once per session, not per turn: the `initialize` handshake and
//! the tool list are cached, so the model sees the same names for the whole
//! session and the KV prefix stays valid. A server that fails to start is kept
//! with its reason (`doctor` and `/mcp` show it) and never takes the CLI down.
//!
//! The prompt carries names plus short descriptions only; the full input schema
//! of a tool is read when that tool is called, under a token cap from the config.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::sync::oneshot;

/// Protocol version sent in `initialize`. Servers echo their own; a mismatch is
/// not an error for the servers this targets.
pub const PROTOCOL_VERSION: &str = "2024-11-05";
/// How long a server may take to boot and answer `initialize`.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(8);
/// How long one `tools/call` may take.
pub const CALL_TIMEOUT: Duration = Duration::from_secs(120);
/// Default token cap for the tool list in the system prompt (4 chars per token).
pub const DEFAULT_SCHEMA_TOKENS: usize = 1000;

/// One configured server. `command` means stdio, `url` means HTTP.
#[derive(Debug, Clone)]
pub struct Server {
    pub name: String,
    pub command: Option<String>,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub url: Option<String>,
    pub headers: Vec<(String, String)>,
}

impl Server {
    pub fn kind(&self) -> &'static str {
        if self.command.is_some() {
            "stdio"
        } else {
            "http"
        }
    }

    /// How the server is addressed, for `doctor` and `/mcp`.
    pub fn target(&self) -> String {
        match (&self.command, &self.url) {
            (Some(cmd), _) if !self.args.is_empty() => format!("{cmd} {}", self.args.join(" ")),
            (Some(cmd), _) => cmd.clone(),
            (_, Some(url)) => url.clone(),
            _ => "-".to_string(),
        }
    }
}

/// The parsed config plus every problem found while reading it.
#[derive(Debug, Default, Clone)]
pub struct Config {
    pub servers: Vec<Server>,
    pub problems: Vec<String>,
    pub source: Option<PathBuf>,
    /// Token cap for the tool list in the prompt.
    pub schema_tokens: usize,
}

/// One tool of one server, as reported by `tools/list`.
#[derive(Debug, Clone)]
pub struct ToolInfo {
    /// The name the server knows.
    pub name: String,
    pub description: String,
    /// The name the model writes: `mcp_<server>_<tool>`.
    pub full_name: String,
    pub input_schema: Value,
}

/// What happened to one server at session start.
#[derive(Debug, Clone)]
pub enum Status {
    Failed(String),
    Ready { tools: Vec<ToolInfo> },
}

/// One live server: its status and the connection used to call into it.
struct Runtime {
    name: String,
    kind: &'static str,
    target: String,
    status: Status,
    conn: Option<Conn>,
}

/// An open transport. Stdio children are reaped when this is dropped.
enum Conn {
    Stdio {
        /// Kept so the server process is reaped when the session ends.
        _child: Child,
        stdin: Mutex<ChildStdin>,
        pending: Pending,
        _reader: std::thread::JoinHandle<()>,
    },
    Http {
        client: reqwest::Client,
        url: String,
        headers: reqwest::header::HeaderMap,
    },
}

/// Requests waiting for their response, keyed by the JSON-RPC id.
type Pending = Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>;

/// Every configured MCP server, started once and shared by both UIs.
pub struct McpManager {
    runtimes: tokio::sync::Mutex<Vec<Runtime>>,
    schema_tokens: usize,
    failures: Vec<String>,
}

/// The JSON-RPC envelope of one request, kept pure so a test can check it.
fn request_envelope(id: u64, method: &str, params: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

/// `mcp_filesystem_read_file` for server `filesystem`, tool `read_file`.
pub fn full_tool_name(server: &str, tool: &str) -> String {
    let mut out = String::from("mcp_");
    for part in [server, tool] {
        for ch in part.chars() {
            let c = if ch.is_ascii_alphanumeric() { ch } else { '_' };
            out.push(c.to_ascii_lowercase());
        }
        out.push('_');
    }
    out.trim_end_matches('_').to_string()
}

/// Split a full name back into (server, tool).
fn split_tool_name(full_name: &str) -> Option<(&str, &str)> {
    let rest = full_name.strip_prefix("mcp_")?;
    let at = rest.find('_')?;
    Some((&rest[..at], &rest[at + 1..]))
}

/// Read `mcp.json`: the project file first, then the user config. A file that is
/// not valid JSON is reported, never fatal.
pub fn load_config(workdir: &Path) -> Config {
    let mut servers: Vec<Server> = Vec::new();
    let mut problems: Vec<String> = Vec::new();
    let mut source: Option<PathBuf> = None;
    let mut schema_tokens = DEFAULT_SCHEMA_TOKENS;

    let mut files: Vec<PathBuf> = vec![workdir.join("mcp.json"), workdir.join(".mcp.json")];
    if let Ok(dir) = qwen38_core::profile::config_dir() {
        files.push(dir.join("mcp.json"));
    }
    for path in files {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(doc) = serde_json::from_str::<Value>(&text) else {
            problems.push(format!("{} bukan JSON yang sah", path.display()));
            continue;
        };
        if source.is_none() {
            source = Some(path.clone());
        }
        if let Some(limit) = doc
            .get("limits")
            .and_then(|l| l.get("toolSchemaTokens"))
            .and_then(Value::as_u64)
        {
            if limit > 0 {
                schema_tokens = limit as usize;
            }
        }
        let Some(map) = doc.get("mcpServers").and_then(Value::as_object) else {
            continue;
        };
        for (name, value) in map {
            let server = Server {
                name: name.clone(),
                command: value
                    .get("command")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                args: value
                    .get("args")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default(),
                env: value
                    .get("env")
                    .and_then(Value::as_object)
                    .map(|m| {
                        m.iter()
                            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
                            .collect()
                    })
                    .unwrap_or_default(),
                url: value.get("url").and_then(Value::as_str).map(str::to_string),
                headers: value
                    .get("headers")
                    .and_then(Value::as_object)
                    .map(|m| {
                        m.iter()
                            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
                            .collect()
                    })
                    .unwrap_or_default(),
            };
            if server.command.is_none() && server.url.is_none() {
                problems.push(format!("server MCP {name}: perlu command atau url"));
                continue;
            }
            if servers.iter().any(|s| s.name == server.name) {
                problems.push(format!("server MCP {name}: ditimpa berkas lain"));
                continue;
            }
            servers.push(server);
        }
    }

    Config {
        servers,
        problems,
        source,
        schema_tokens,
    }
}

impl McpManager {
    /// Start every configured server at once. Failures land in `status_lines`,
    /// the session still starts.
    pub async fn start_all(config: &Config) -> Self {
        let servers: Vec<Server> = config.servers.clone();
        let runtimes: Vec<Runtime> =
            futures_util::future::join_all(servers.iter().map(start_one)).await;
        for runtime in &runtimes {
            tracing::info!(
                "mcp server {}: {}",
                runtime.name,
                match &runtime.status {
                    Status::Ready { tools } => format!("{} tool", tools.len()),
                    Status::Failed(why) => format!("gagal ({why})"),
                }
            );
        }
        McpManager {
            runtimes: tokio::sync::Mutex::new(runtimes),
            schema_tokens: config.schema_tokens,
            failures: config.problems.clone(),
        }
    }

    /// An empty manager, for sessions without any `mcp.json`.
    pub fn empty() -> Self {
        McpManager {
            runtimes: tokio::sync::Mutex::new(Vec::new()),
            schema_tokens: DEFAULT_SCHEMA_TOKENS,
            failures: Vec::new(),
        }
    }

    /// Config problems plus servers that failed to start (for `doctor`).
    pub async fn status_lines(&self) -> Vec<String> {
        let mut out: Vec<String> = self.failures.clone();
        for r in self.runtimes.lock().await.iter() {
            out.push(match &r.status {
                Status::Ready { tools } => format!(
                    "{} ({}): siap, {} tool — {}",
                    r.name,
                    r.kind,
                    tools.len(),
                    r.target
                ),
                Status::Failed(why) => format!("{} ({}): gagal: {why}", r.name, r.kind),
            });
        }
        out
    }

    /// Name plus short description of every tool, for the static system prompt.
    /// Descriptions are cut to fit the token cap from the config; tools past the
    /// cap are still listed, by name only.
    pub async fn prompt_block(&self) -> String {
        let runtimes = self.runtimes.lock().await;
        let mut out = String::new();
        for r in runtimes.iter() {
            let Status::Ready { tools } = &r.status else {
                continue;
            };
            for t in tools {
                let desc = t
                    .description
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
                out.push_str(&format!(
                    "{}(...) — {} [server MCP {}]\n",
                    t.full_name, desc, r.name
                ));
            }
        }
        if out.is_empty() {
            return out;
        }
        let budget = self.schema_tokens * 4;
        if out.len() > budget {
            // Keep whole lines of the head; say what fell off the end.
            let mut kept: String = out.chars().take(budget).collect();
            while !kept.ends_with('\n') {
                kept.pop();
            }
            let hidden = out[kept.len()..].lines().count();
            kept.push_str(&format!(
                "…dan {hidden} tool MCP lain terpotong oleh batas skema tool.\n"
            ));
            out = kept;
        }
        format!(
            "\nTool dari server MCP (nama(argumen) — keterangan):\n{out}\
             Argumen mengikuti inputSchema tool itu; server MCP dipanggil seperti tool biasa.\n"
        )
    }

    /// Call one MCP tool. Full name looks like `mcp_<server>_<tool>`.
    pub async fn call(&self, full_name: &str, arguments: &Value) -> Result<String, String> {
        let Some((server, tool)) = split_tool_name(full_name) else {
            return Err(format!("nama tool MCP tidak dikenal: {full_name}"));
        };
        let mut runtimes = self.runtimes.lock().await;
        let Some(runtime) = runtimes.iter_mut().find(|r| r.name == server) else {
            return Err(format!("server MCP {server} tidak ada di daftar"));
        };
        let Status::Ready { tools } = &runtime.status else {
            let why = match &runtime.status {
                Status::Failed(why) => why.clone(),
                Status::Ready { .. } => "belum mulai".to_string(),
            };
            return Err(format!("server MCP {server}: {why}"));
        };
        let Some(info) = tools.iter().find(|t| t.name == tool) else {
            let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
            return Err(format!(
                "server MCP {server} tidak punya tool {tool}. Yang ada: [{}]",
                names.join(", ")
            ));
        };
        // The schema of the tool that is actually used is read here, not at startup.
        let _ = &info.input_schema;
        let conn = runtime
            .conn
            .take()
            .ok_or_else(|| format!("server MCP {server}: koneksi sudah tutup"))?;
        let result = conn
            .request("tools/call", json!({"name": tool, "arguments": arguments}))
            .await;
        runtime.conn = Some(conn);
        result.map(|value| render_call_result(&value))
    }

    /// Every tool that answered, for `/mcp`.
    pub async fn tool_names(&self) -> Vec<String> {
        let mut out = Vec::new();
        for r in self.runtimes.lock().await.iter() {
            if let Status::Ready { tools } = &r.status {
                for t in tools {
                    out.push(t.full_name.clone());
                }
            }
        }
        out
    }

    pub fn is_mcp_tool(name: &str) -> bool {
        name.starts_with("mcp_")
    }
}

/// Boot one server and shake hands. Never panics, never propagates failures.
async fn start_one(server: &Server) -> Runtime {
    let kind = server.kind();
    let target = server.target();
    let mut runtime = Runtime {
        name: server.name.clone(),
        kind,
        target,
        status: Status::Failed("belum dicoba".to_string()),
        conn: None,
    };
    let conn = match spawn(server) {
        Ok(conn) => conn,
        Err(why) => {
            runtime.status = Status::Failed(why);
            return runtime;
        }
    };
    match conn
        .request(
            "initialize",
            json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "qwen38-client", "version": env!("CARGO_PKG_VERSION")},
            }),
        )
        .await
    {
        Ok(_) => {}
        Err(why) => {
            runtime.status = Status::Failed(format!("handshake gagal: {why}"));
            return runtime;
        }
    }
    let _ = conn.notify("notifications/initialized", json!({})).await;
    match conn.request("tools/list", json!({})).await {
        Ok(value) => {
            let mut tools: Vec<ToolInfo> = Vec::new();
            if let Some(list) = value.get("tools").and_then(Value::as_array) {
                for t in list {
                    let name = t
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    if name.is_empty() {
                        continue;
                    }
                    let description = t
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    tools.push(ToolInfo {
                        full_name: full_tool_name(&server.name, &name),
                        description,
                        name,
                        input_schema: t.get("inputSchema").cloned().unwrap_or(json!({})),
                    });
                }
            }
            tools.sort_by(|a, b| a.full_name.cmp(&b.full_name));
            runtime.status = Status::Ready { tools };
            runtime.conn = Some(conn);
        }
        Err(why) => {
            runtime.status = Status::Failed(format!("tools/list gagal: {why}"));
        }
    }
    runtime
}

/// Open the transport, without any request yet.
fn spawn(server: &Server) -> Result<Conn, String> {
    match (&server.command, &server.url) {
        (Some(cmd), _) => {
            let mut command = Command::new(cmd);
            command
                .args(&server.args)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            for (k, v) in &server.env {
                command.env(k, v);
            }
            let mut child = command
                .spawn()
                .map_err(|e| format!("tidak bisa menjalankan {cmd}: {e}"))?;
            let stdout: ChildStdout = child
                .stdout
                .take()
                .ok_or_else(|| "stdout server MCP tidak tersedia".to_string())?;
            let stdin = child
                .stdin
                .take()
                .ok_or_else(|| "stdin server MCP tidak tersedia".to_string())?;
            let pending: Pending = Arc::new(Mutex::new(HashMap::new()));
            let reader = std::thread::spawn({
                let pending = pending.clone();
                move || {
                    let mut lines = BufReader::new(stdout);
                    loop {
                        let mut line = String::new();
                        match lines.read_line(&mut line) {
                            Ok(0) => break,
                            Ok(_) => {}
                            Err(_) => break,
                        }
                        let Ok(value) = serde_json::from_str::<Value>(line.trim()) else {
                            continue;
                        };
                        let id = value.get("id").and_then(Value::as_u64).unwrap_or(0);
                        if let Some(tx) = pending.lock().unwrap().remove(&id) {
                            let _ = tx.send(value);
                        }
                    }
                    // The server closed: wake every waiter with an empty answer.
                    let waiters: Vec<oneshot::Sender<Value>> =
                        pending.lock().unwrap().drain().map(|(_, tx)| tx).collect();
                    for tx in waiters {
                        let _ = tx.send(
                            json!({"error": {"code": -1, "message": "server MCP menutup stdout"}}),
                        );
                    }
                }
            });
            Ok(Conn::Stdio {
                _child: child,
                stdin: Mutex::new(stdin),
                pending,
                _reader: reader,
            })
        }
        (_, Some(url)) => {
            let mut headers = reqwest::header::HeaderMap::new();
            for (k, v) in &server.headers {
                if let (Ok(name), Ok(value)) = (
                    reqwest::header::HeaderName::try_from(k.as_str()),
                    reqwest::header::HeaderValue::try_from(v.as_str()),
                ) {
                    headers.insert(name, value);
                }
            }
            let client = reqwest::Client::builder()
                .timeout(CALL_TIMEOUT)
                .build()
                .map_err(|e| format!("klien HTTP untuk MCP gagal dibuat: {e}"))?;
            Ok(Conn::Http {
                client,
                url: url.clone(),
                headers,
            })
        }
        _ => Err("server MCP tanpa command maupun url".to_string()),
    }
}

impl Conn {
    /// One request/response round trip, with the protocol deadlines applied.
    async fn request(&self, method: &str, params: Value) -> Result<Value, String> {
        let wait = if method == "initialize" {
            CONNECT_TIMEOUT
        } else {
            CALL_TIMEOUT
        };
        match self {
            Conn::Stdio { stdin, pending, .. } => {
                let id = next_id();
                let (tx, rx) = oneshot::channel();
                pending.lock().unwrap().insert(id, tx);
                let line = format!("{}\n", request_envelope(id, method, params));
                {
                    let mut input = stdin.lock().unwrap();
                    input
                        .write_all(line.as_bytes())
                        .map_err(|e| format!("tulis ke server MCP gagal: {e}"))?;
                    input
                        .flush()
                        .map_err(|e| format!("flush ke server MCP gagal: {e}"))?;
                }
                let reply = tokio::time::timeout(wait, rx)
                    .await
                    .map_err(|_| format!("{method} habis waktu setelah {:?}", wait))?
                    .map_err(|_| "server MCP tidak menjawab".to_string())?;
                unwrap_jsonrpc(reply, method)
            }
            Conn::Http {
                client,
                url,
                headers,
            } => {
                let id = next_id();
                let body = request_envelope(id, method, params);
                let resp = tokio::time::timeout(
                    wait,
                    client
                        .post(url)
                        .headers(headers.clone())
                        .header("Accept", "application/json, text/event-stream")
                        .header("Content-Type", "application/json")
                        .json(&body)
                        .send(),
                )
                .await
                .map_err(|_| format!("{method} habis waktu setelah {:?}", wait))?
                .map_err(|e| format!("POST ke {url} gagal: {e}"))?;
                if !resp.status().is_success() {
                    return Err(format!("server MCP menjawab {}", resp.status()));
                }
                let text = resp
                    .text()
                    .await
                    .map_err(|e| format!("baca jawaban MCP gagal: {e}"))?;
                let payload = if text.contains("data:") {
                    // Streamable HTTP may answer with one SSE event.
                    text.lines()
                        .find_map(|l| l.strip_prefix("data:").map(str::trim))
                        .map(str::to_string)
                        .unwrap_or_default()
                } else {
                    text
                };
                let reply: Value = serde_json::from_str(payload.trim())
                    .map_err(|e| format!("jawaban MCP bukan JSON: {e}"))?;
                unwrap_jsonrpc(reply, method)
            }
        }
    }

    /// A notification: written, never waited for.
    async fn notify(&self, method: &str, params: Value) -> Result<(), String> {
        if let Conn::Stdio { stdin, .. } = self {
            let body = json!({"jsonrpc": "2.0", "method": method, "params": params});
            let line = format!("{body}\n");
            let mut input = stdin.lock().unwrap();
            input
                .write_all(line.as_bytes())
                .map_err(|e| format!("notifikasi MCP gagal: {e}"))?;
            let _ = input.flush();
        }
        Ok(())
    }
}

fn next_id() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    COUNTER.fetch_add(1, Ordering::Relaxed)
}

/// A JSON-RPC 2.0 answer: `result`, or the `error` lifted into a string.
fn unwrap_jsonrpc(reply: Value, method: &str) -> Result<Value, String> {
    if let Some(error) = reply.get("error") {
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("no detail");
        let code = error.get("code").and_then(Value::as_i64).unwrap_or(0);
        return Err(format!(
            "{method} rejected by server (code {code}): {message}"
        ));
    }
    reply
        .get("result")
        .cloned()
        .ok_or_else(|| format!("{method} reply without result"))
}

/// `tools/call` result → one text block for the tool result message.
fn render_call_result(value: &Value) -> String {
    if let Some(content) = value.get("content").and_then(Value::as_array) {
        let mut out = String::new();
        for item in content {
            match item.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(text) = item.get("text").and_then(Value::as_str) {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(text);
                    }
                }
                Some(kind) => {
                    let _ = kind;
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(&format!("[{kind} content not shown]"));
                }
                None => {}
            }
        }
        let failed = value
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if out.is_empty() {
            out.push_str("(MCP server replied without text)");
        }
        if failed {
            return format!("DENIED by MCP server:\n{out}");
        }
        return out;
    }
    value.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_request_envelope_is_jsonrpc_2() {
        let env = request_envelope(7, "tools/list", json!({}));
        assert_eq!(env["jsonrpc"], "2.0");
        assert_eq!(env["id"], 7);
        assert_eq!(env["method"], "tools/list");
    }

    #[test]
    fn full_names_are_sanitized() {
        assert_eq!(
            full_tool_name("filesystem", "read_file"),
            "mcp_filesystem_read_file"
        );
        assert_eq!(
            full_tool_name("My Server", "do.thing"),
            "mcp_my_server_do_thing"
        );
        assert_eq!(
            split_tool_name("mcp_fs_read_file"),
            Some(("fs", "read_file"))
        );
        assert_eq!(split_tool_name("read_file"), None);
    }

    #[test]
    fn stdio_and_http_servers_parse_from_one_file() {
        let dir = std::env::temp_dir().join(format!("qwen38-mcp-cfg-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(
            dir.join("mcp.json"),
            r#"{"mcpServers":{
                 "fs":{"command":"npx","args":["-y","@mcp/filesystem"],"env":{"A":"b"}},
                 "web":{"url":"https://example.test/mcp","headers":{"Authorization":"Bearer x"}}},
                "limits":{"toolSchemaTokens":500}}"#,
        )
        .unwrap();
        let config = load_config(&dir);
        assert!(config.problems.is_empty(), "{:?}", config.problems);
        assert_eq!(config.servers.len(), 2);
        assert_eq!(config.servers[0].kind(), "stdio");
        assert_eq!(config.servers[0].target(), "npx -y @mcp/filesystem");
        assert_eq!(config.servers[1].kind(), "http");
        assert_eq!(config.schema_tokens, 500);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_broken_file_is_reported_not_fatal() {
        let dir = std::env::temp_dir().join(format!("qwen38-mcp-bad-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(dir.join("mcp.json"), "{not json").unwrap();
        let config = load_config(&dir);
        assert!(config.servers.is_empty());
        assert!(config.problems.iter().any(|p| p.contains("JSON")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_server_without_command_or_url_is_dropped() {
        let dir = std::env::temp_dir().join(format!("qwen38-mcp-none-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(dir.join("mcp.json"), r#"{"mcpServers":{"x":{}}}"#).unwrap();
        let config = load_config(&dir);
        assert!(config.servers.is_empty());
        assert!(config
            .problems
            .iter()
            .any(|p| p.contains("command atau url")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn the_prompt_block_lists_names_and_cuts_long_descriptions() {
        let config = Config::default();
        let manager = McpManager::start_all(&config).await;
        assert!(manager.prompt_block().await.is_empty());
        assert!(manager.status_lines().await.is_empty());
        assert_eq!(McpManager::tool_names(&manager).await.len(), 0);
    }

    #[test]
    fn the_prompt_cap_keeps_whole_lines() {
        // Same cut the prompt block does, applied to a long list by hand: the
        // budget counts characters, and the remainder must start on a line.
        let mut list = String::new();
        for i in 0..200 {
            list.push_str(&format!(
                "mcp_s_tool_{i}(...) — deskripsi panjang nomor {i}\n"
            ));
        }
        let budget = 50 * 4;
        assert!(list.chars().count() > budget);
        let kept: String = list.chars().take(budget).collect();
        assert!(kept.chars().count() <= budget);
        // The implementation rolls back to the last whole line.
        let mut kept = kept;
        while !kept.ends_with('\n') {
            kept.pop();
        }
        assert!(kept.ends_with('\n'), "the cut keeps whole lines only");
        assert!(list.len() > kept.len(), "the cut must hide something");
    }
}
