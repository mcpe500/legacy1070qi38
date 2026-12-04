//! State save/load against the fake engine server (issue #101): the happy path returns the
//! engine's lines, and the "started without the state flags" 400s carry a next step that names
//! the missing flag. A resume that fails must degrade to the transcript, never abort the session.

mod common;

fn url(addr: std::net::SocketAddr) -> String {
    format!("http://{addr}")
}

#[tokio::test]
async fn save_and_load_report_tokens_and_path() {
    let mock = common::spawn(common::Mode::State).await;
    let client = qwen38_core::EngineClient::new(url(mock.addr), None).expect("client");

    let saved = client.save_state().await.expect("save");
    assert!(saved.contains("29927 token"), "save line: {saved}");
    assert!(saved.contains("engine.state"), "save line: {saved}");

    let loaded = client.load_state().await.expect("load");
    assert!(loaded.contains("29927 token"), "load line: {loaded}");
    mock.handle.abort();
}

#[tokio::test]
async fn load_without_the_flag_names_it_in_the_next_step() {
    let mock = common::spawn(common::Mode::StateOff).await;
    let client = qwen38_core::EngineClient::new(url(mock.addr), None).expect("client");

    let err = client.load_state().await.expect_err("400");
    let step = err.next_step();
    assert!(step.contains("--state-load"), "next step: {step}");

    let err = client.save_state().await.expect_err("400");
    let step = err.next_step();
    assert!(step.contains("--state-save"), "next step: {step}");
    mock.handle.abort();
}

#[tokio::test]
async fn state_endpoints_require_the_key_when_auth_is_on() {
    let mock = common::spawn(common::Mode::Auth).await;
    let client = qwen38_core::EngineClient::new(url(mock.addr), None).expect("client");

    let err = client.save_state().await.expect_err("401");
    assert!(matches!(err, qwen38_core::Error::Auth { .. }), "{err:?}");
    let err = client.load_state().await.expect_err("401");
    assert!(matches!(err, qwen38_core::Error::Auth { .. }), "{err:?}");
    mock.handle.abort();
}
