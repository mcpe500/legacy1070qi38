//! One chat session: the client, the append-only history, the estimator, and the
//! numbers the UI shows. The plain REPL and the TUI both drive this, so the protocol
//! lives here and the renderers stay dumb.

use std::path::PathBuf;

use futures_util::StreamExt;
use qwen38_core::chat::{chat_stream, ChatEvent, ChatParams, ChatStream, Message, Usage};
use qwen38_core::{profile, EngineClient, EngineInfo, Error, TokenEstimator};

pub struct Session {
    pub client: EngineClient,
    pub info: EngineInfo,
    pub messages: Vec<Message>,
    pub estimator: TokenEstimator,
    pub params: ChatParams,
    /// Session counters for the report printed at exit.
    pub report: crate::context::Report,
    /// Project memory (`AGENTS.md`, `CLAUDE.md`, `.agents/steering/*.md`), read once
    /// at session start and frozen: the prefix must not change mid-session.
    pub memory: crate::memory::Memory,
    /// Skills discovered at session start; only the index enters the prompt.
    pub skills: Vec<crate::skills::Skill>,
    /// The project directory the session was opened in.
    pub workdir: PathBuf,
    /// Attachments this session attached, newest last: `/context` shows the cost.
    pub attachments: Vec<crate::attach::Attachment>,
    /// MCP servers started at session start.
    pub mcp: std::sync::Arc<crate::mcp::McpManager>,
    /// The saved transcript says the engine state file was written for it (issue #101).
    pub state_saved: bool,
    /// The fingerprint stored next to the transcript; the engine state may only be loaded when it
    /// still matches the loaded conversation.
    pub saved_fingerprint: Option<u64>,
}

impl Session {
    /// Connect and probe. Errors carry a next step already.
    pub async fn connect(base_url: &str, api_key: Option<String>) -> Result<Self, Error> {
        let client = EngineClient::new(base_url, api_key)?;
        Self::with_client(client).await
    }

    pub async fn with_client(client: EngineClient) -> Result<Self, Error> {
        let info = client.probe().await?;
        let workdir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Ok(Session {
            client,
            info,
            messages: Vec::new(),
            estimator: TokenEstimator::new(),
            params: ChatParams {
                max_tokens: Some(4096),
                temperature: 0.7,
                cache_prompt: Some(true),
                enable_thinking: None,
                reasoning_effort: None,
                mtp_steps: None,
            },
            report: crate::context::Report::default(),
            memory: crate::memory::load(&workdir),
            skills: crate::skills::discover(&workdir),
            mcp: crate::mcp::McpManager::empty().into(),
            attachments: Vec::new(),
            state_saved: false,
            saved_fingerprint: None,
            workdir,
        })
    }

    /// Open a session from the saved profile.
    pub async fn from_saved_profile() -> Result<Self, Error> {
        match profile::load()? {
            Some(p) => {
                let client = EngineClient::new(p.base_url.clone(), p.api_key.clone())?
                    .with_admin_key(p.admin_key.clone())
                    .with_ca_cert(p.ca_cert.clone())?;
                // Issue #89: a plain http URL to another machine carries the key and the chat in
                // clear text. Say so out loud, once, before the first message.
                if let Some(warning) =
                    qwen38_core::transport::key_warning(&p.base_url, client.has_key())
                {
                    println!("{}", crate::ui::fault(&warning));
                }
                Self::with_client(client).await
            }
            None => Err(Error::NoProfile),
        }
    }

    /// Start the MCP servers of this project. Failures are kept and shown by
    /// `doctor` and `/mcp`; they never stop the session.
    pub async fn start_mcp(&mut self) {
        let config = crate::mcp::load_config(&self.workdir);
        if config.servers.is_empty() && config.problems.is_empty() {
            return;
        }
        tracing::info!(
            "MCP: {} servers from {}",
            config.servers.len(),
            config
                .source
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "-".to_string())
        );
        self.mcp = crate::mcp::McpManager::start_all(&config).await.into();
    }

    /// One line per MCP server, for `doctor` and `/mcp`.
    pub async fn mcp_status(&self) -> Vec<String> {
        self.mcp.status_lines().await
    }

    /// The MCP part of the system prompt: names plus short descriptions only.
    pub async fn mcp_prompt_block(&self) -> String {
        self.mcp.prompt_block().await
    }

    /// Seed the static system prompt: tool schema, the text protocol, project
    /// memory, and the skill index. It never changes during a session, so the
    /// engine keeps reusing the KV prefix.
    pub async fn seed_system_prompt(&mut self) {
        let workdir = self.workdir.display().to_string();
        let mut prompt = crate::tools::registry::system_prompt(&workdir, &self.model());
        prompt.push_str(&crate::skills::index_block(&self.skills));
        prompt.push_str(&self.mcp_prompt_block().await);
        if !self.memory.is_empty() {
            prompt.push_str("\nProject instructions (these govern how to respond).\n");
            prompt.push_str(self.memory.text.trim());
            prompt.push('\n');
            if self.memory.cut {
                prompt.push_str(&format!(
                    "Note: Project instructions were truncated at {} tokens.\n",
                    crate::memory::MEMORY_BUDGET_TOKENS
                ));
            }
        }
        if self.messages.is_empty() {
            self.messages.push(Message::system(prompt));
        }
    }

    pub fn model(&self) -> String {
        self.info.model.clone().unwrap_or_else(|| "-".to_string())
    }

    pub fn n_ctx(&self) -> Option<u64> {
        self.info.n_ctx
    }

    pub fn push_user(&mut self, text: &str) {
        self.messages.push(Message::user(text.to_string()));
    }

    /// Undo the last user turn when the request never left the ground.
    pub fn pop_user(&mut self) {
        if matches!(self.messages.last(), Some(m) if m.role == "user") {
            self.messages.pop();
        }
    }

    pub fn push_assistant(&mut self, text: &str) {
        if !text.is_empty() {
            self.messages.push(Message::assistant(text.to_string()));
        }
    }

    /// The raw assistant text, call blocks included: the history must match what the
    /// engine really produced, so its KV prefix stays reusable.
    pub fn push_assistant_raw(&mut self, text: &str) {
        if !text.is_empty() {
            self.messages.push(Message::assistant(text.to_string()));
        }
    }

    pub fn push_tool_result(&mut self, message: Message) {
        self.messages.push(message);
    }

    pub fn clear(&mut self) {
        self.messages.clear();
    }

    pub async fn send(&self) -> Result<ChatStream, Error> {
        chat_stream(&self.client, &self.messages, &self.params).await
    }

    /// Fold the server's exact token counts back into the estimator. The bytes sent are
    /// the user turn plus everything already in the history before it.
    pub fn calibrate(&mut self, usage: &Usage) {
        let actual = (usage.prompt_tokens + usage.completion_tokens) as usize;
        if actual == 0 {
            return;
        }
        let user_start = self
            .messages
            .iter()
            .rposition(|m| m.role == "user")
            .unwrap_or(self.messages.len());
        let bytes: usize = self.messages[..user_start]
            .iter()
            .chain(std::iter::once(&self.messages[user_start]))
            .map(|m| m.content.len())
            .sum();
        self.estimator.observe(bytes.max(1), actual);
        self.report.note_turn(
            usage.prompt_tokens as u64,
            usage.completion_tokens as u64,
            usage.reused_tokens as u64,
        );
    }

    /// A stable fingerprint of the conversation the engine state belongs to: model, context, and
    /// the messages in order. `/v1/state/load` may run only when this still matches after the
    /// transcript is loaded back, otherwise the state file belongs to a different conversation.
    pub fn resume_fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.model().hash(&mut h);
        self.info.n_ctx.hash(&mut h);
        for m in &self.messages {
            m.role.hash(&mut h);
            m.content.hash(&mut h);
        }
        h.finish()
    }

    /// Restore the engine-side KV for a resumed transcript: `POST /v1/state/load`. Returns the
    /// engine's line when the state is in place (the next turn reuses the cache without a real
    /// prefill), and `None` when the fallback stays "transcript only" — no state was saved, the
    /// conversation changed since, or the engine refused the file. Never fails the resume.
    pub async fn try_resume_state(&mut self) -> Option<String> {
        if !self.state_saved
            || self.messages.is_empty()
            || self.saved_fingerprint != Some(self.resume_fingerprint())
        {
            self.report.note_resume("transcript");
            return None;
        }
        match self.client.load_state().await {
            Ok(line) => {
                self.report.note_resume("engine state");
                Some(line)
            }
            Err(_) => {
                self.report.note_resume("transcript");
                None
            }
        }
    }

    /// Save the transcript to the user's config directory (`sessions/latest.json`).
    /// `state_saved` records whether the engine's state file was written for exactly this
    /// conversation (issue #101), so a later `/resume` knows it may load it.
    /// Called at exit and before `/clear`; `/resume` brings it back. Returns the
    /// path, or the error that stopped the save.
    pub fn save_to_disk(&self, state_saved: bool) -> Result<PathBuf, Error> {
        let dir = profile::config_dir()?.join("sessions");
        std::fs::create_dir_all(&dir).map_err(|e| Error::Io {
            action: "prepare session directory".to_string(),
            path: dir.display().to_string(),
            cause: e.to_string(),
        })?;
        let path = dir.join("latest.json");
        let messages: Vec<serde_json::Value> = self
            .messages
            .iter()
            .map(|m| serde_json::json!({"role": m.role, "content": m.content}))
            .collect();
        let doc = serde_json::json!({
            "saved_at_epoch_s": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            "model": self.model(),
            "n_ctx": self.info.n_ctx,
            "state_saved": state_saved,
            "fingerprint": self.resume_fingerprint(),
            "messages": messages,
        });
        let body = serde_json::to_string(&doc).map_err(|e| Error::Io {
            action: "serialize session".to_string(),
            path: path.display().to_string(),
            cause: e.to_string(),
        })?;
        std::fs::write(&path, body).map_err(|e| Error::Io {
            action: "write session".to_string(),
            path: path.display().to_string(),
            cause: e.to_string(),
        })?;
        Ok(path)
    }

    /// Load the transcript saved by `save_to_disk`. Returns the message count.
    /// The engine's KV cache cannot follow across processes, so the caller must
    /// say that the next turn prefills the whole history again.
    pub fn load_from_disk(&mut self) -> Result<usize, Error> {
        let path = profile::config_dir()?.join("sessions").join("latest.json");
        let text = std::fs::read_to_string(&path).map_err(|e| Error::Io {
            action: "read saved session".to_string(),
            path: path.display().to_string(),
            cause: e.to_string(),
        })?;
        let doc: serde_json::Value = serde_json::from_str(&text).map_err(|e| Error::Io {
            action: "read saved session".to_string(),
            path: path.display().to_string(),
            cause: e.to_string(),
        })?;
        let mut messages = Vec::new();
        for m in doc
            .get("messages")
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
        {
            let role = m.get("role").and_then(serde_json::Value::as_str);
            let content = m.get("content").and_then(serde_json::Value::as_str);
            if let (Some(role), Some(content)) = (role, content) {
                messages.push(Message::new(role, content));
            }
        }
        let count = messages.len();
        if count == 0 {
            return Err(Error::Io {
                action: "load session".to_string(),
                path: path.display().to_string(),
                cause: "file contains no messages".to_string(),
            });
        }
        self.messages = messages;
        self.estimator = TokenEstimator::new();
        self.state_saved = doc
            .get("state_saved")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        self.saved_fingerprint = doc.get("fingerprint").and_then(serde_json::Value::as_u64);
        Ok(count)
    }

    /// Estimated seconds to prefill the whole history again, at the 80-90 tok/s
    /// the GTX 1070 Ti measures. Shown by `/resume` so the wait is expected.
    pub fn prefill_estimate_seconds(&self) -> Option<u64> {
        let tokens = self.context_used_estimate() as u64;
        if tokens < 200 {
            return None;
        }
        Some(tokens / 85)
    }

    /// Rough context usage for the status bar, in tokens.
    pub fn context_used_estimate(&self) -> usize {
        self.messages
            .iter()
            .map(|m| self.estimator.estimate(&m.content))
            .sum()
    }

    /// Record the attachments a just-expanded turn attached, so `/context` can
    /// charge them against the session budget.
    pub fn note_attachments(&mut self, items: &[crate::attach::Attachment]) {
        self.attachments.extend(items.iter().cloned());
    }

    /// One line per part of the context, for `/context`: the static prompt, the
    /// turns, and what is left. Estimated tokens, never invented numbers.
    pub fn context_breakdown(&self) -> Vec<String> {
        let total = self.info.n_ctx;
        let system = self
            .messages
            .first()
            .map(|m| self.estimator.estimate(&m.content))
            .unwrap_or(0);
        let rest: usize = self
            .messages
            .iter()
            .skip(1)
            .map(|m| self.estimator.estimate(&m.content))
            .sum();
        let margin = total.map(crate::context::reply_margin).unwrap_or(0);
        let used = system + rest;
        let mut out = vec![
            format!("system prompt (tools, skills, memory, MCP): {system} tokens"),
            format!("conversation history: {rest} tokens"),
            format!("reply allowance: {margin} tokens"),
            format!("{used} tokens used"),
        ];
        if let Some(line) = self.attachment_note() {
            out.insert(1, line);
        }
        match total {
            Some(total) => {
                let left = total.saturating_sub((used + margin) as u64);
                out.push(format!("{left} of {total} tokens remaining"));
                let now = format!("{:.0}%", self.budget().pct());
                out.push(format!(
                    "compaction threshold: {}% → {}% ({now} tokens used)",
                    crate::context::COMPACT_AT_PCT,
                    crate::context::COMPACT_TARGET_PCT
                ));
            }
            None => out.push(
                "The server did not report n_ctx; the context budget is estimated".to_string(),
            ),
        }
        out
    }

    /// The attachments line for `/context`: count, total bytes, and the last few
    /// labels. None when this session attached nothing.
    pub fn attachment_note(&self) -> Option<String> {
        if self.attachments.is_empty() {
            return None;
        }
        let bytes: usize = self.attachments.iter().map(|a| a.bytes).sum();
        let clipped = self.attachments.iter().filter(|a| a.clipped).count();
        let labels: Vec<String> = self
            .attachments
            .iter()
            .rev()
            .take(4)
            .map(|a| a.label.clone())
            .collect();
        Some(format!(
            "Session attachments: {} files, {}, last {}{}",
            self.attachments.len(),
            crate::attach::fit_bytes(bytes),
            labels.join(" "),
            if clipped > 0 {
                format!(" ({clipped} truncated)")
            } else {
                String::new()
            }
        ))
    }

    /// The context budget for the current history.
    pub fn budget(&self) -> crate::context::Budget {
        crate::context::Budget::new(self.context_used_estimate(), self.info.n_ctx)
    }

    /// Summarize the oldest turns into one message. Returns the tokens dropped, or
    /// None when nothing was worth compacting. The prefix changes, so the next turn
    /// prefills from scratch: that is the cost, and it is paid on purpose.
    pub async fn compact_now(&mut self) -> Result<Option<usize>, Error> {
        let plan = match crate::context::plan(&self.messages, &self.estimator, &self.budget()) {
            Some(p) => p,
            None => return Ok(None),
        };
        let summarizer = crate::context::summarizer_messages(&self.messages, &plan);
        let mut summary = String::new();
        let mut stream = chat_stream(&self.client, &summarizer, &self.params).await?;
        while let Some(event) = stream.next().await {
            if let ChatEvent::Content(text) = event {
                summary.push_str(&text);
            }
        }
        if summary.trim().is_empty() {
            return Ok(None);
        }
        let dropped = plan.dropped_tokens;
        self.report.note_compaction();
        crate::context::apply(&mut self.messages, &plan, &summary);
        self.estimator = TokenEstimator::new();
        // Re-anchor the estimator on the real counts of this turn.
        let used = self.context_used_estimate();
        let actual = used;
        let bytes: usize = self.messages.iter().map(|m| m.content.len()).sum();
        self.estimator.observe(bytes.max(1), actual.max(1));
        Ok(Some(dropped))
    }
}
