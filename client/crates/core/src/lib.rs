//! qwen38-core: HTTP+SSE client, profile storage, and connection diagnostics for
//! the qwen38-engine server. Shared with the desktop app (issue #82).

pub mod chat;
pub mod doctor;
pub mod engine;
pub mod error;
pub mod profile;
pub mod sse;
pub mod tokens;
pub mod transport;

pub use chat::{ChatEvent, ChatParams, ChatStream, Message, Usage};
pub use doctor::{run_with_profile, Report as DoctorReport};
pub use engine::{EngineClient, EngineInfo};
pub use error::Error;
pub use profile::Profile;
pub use tokens::TokenEstimator;

/// Run doctor against an explicit base URL or key, loading the saved profile itself.
pub async fn run_doctor(
    base_url: Option<String>,
    api_key: Option<String>,
    ca_cert: Option<String>,
) -> doctor::Report {
    let saved = if base_url.is_none() {
        profile::load().ok().flatten()
    } else {
        None
    };
    doctor::run_with_profile(base_url, api_key, ca_cert, saved).await
}
