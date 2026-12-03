//! Built-in coding tools and the text protocol that calls them.
//!
//! The engine has no native tool calling, so the assistant emits a call block in its
//! answer and this module parses it, checks permission, and runs it. The tool schema
//! lives in the static system prompt, so the prompt prefix keeps one shape all session.
//! A truncated or malformed block is never executed (issue #81, open question 1).

pub mod policy;
pub mod protocol;
pub mod registry;
