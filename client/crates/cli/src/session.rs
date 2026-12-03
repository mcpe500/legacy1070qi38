//! One chat session: the client, the append-only history, the estimator, and the
//! numbers the UI shows. The plain REPL and the TUI both drive this, so the protocol
//! lives here and the renderers stay dumb.

use std::path::PathBuf;

use futures_util::StreamExt;
use kiro_core::chat::{chat_stream, ChatEvent, ChatParams, ChatStream, Message, Usage};
use kiro_core::{profile, EngineClient, EngineInfo, Error, TokenEstimator};

pub struct Session {
    pub client: EngineClient,
    pub info: EngineInfo,
    pub messages: Vec<Message>,
    pub estimator: TokenEstimator,
    pub params: ChatParams,
    /// Session counters for the report printed at exit.
    pub report: crate::context::Report,
}

impl Session {
    /// Connect and probe. Errors carry a next step already.
    pub async fn connect(base_url: &str, api_key: Option<String>) -> Result<Self, Error> {
        let client = EngineClient::new(base_url, api_key)?;
        Self::with_client(client).await
    }

    pub async fn with_client(client: EngineClient) -> Result<Self, Error> {
        let info = client.probe().await?;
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
        })
    }

    /// Open a session from the saved profile.
    pub async fn from_saved_profile() -> Result<Self, Error> {
        match profile::load()? {
            Some(p) => Self::connect(&p.base_url, p.api_key).await,
            None => Err(Error::NoProfile),
        }
    }

    /// Seed the static system prompt: tool schema plus the text protocol. It never
    /// changes during a session, so the engine keeps reusing the KV prefix.
    pub fn seed_system_prompt(&mut self) {
        let workdir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let prompt =
            crate::tools::registry::system_prompt(&workdir.display().to_string(), &self.model());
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

    /// Rough context usage for the status bar, in tokens.
    pub fn context_used_estimate(&self) -> usize {
        self.messages
            .iter()
            .map(|m| self.estimator.estimate(&m.content))
            .sum()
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
