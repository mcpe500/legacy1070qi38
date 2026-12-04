//! `doctor` against the fake engine server.

mod common;

use qwen38_core::doctor;
use tokio::net::TcpListener;

fn mock_url(addr: std::net::SocketAddr) -> String {
    format!("http://{addr}")
}

#[tokio::test]
async fn healthy_server_is_ready_with_model_and_ctx() {
    let mock = common::spawn(common::Mode::Healthy).await;
    let report = doctor::run_with_profile(Some(mock_url(mock.addr)), None, None, None).await;

    assert!(report.ready(), "checks: {:?}", report.checks);
    assert_eq!(report.exit_code(), 0);
    assert!(!report.auth_failed);

    let info = report.info.expect("probe info");
    assert_eq!(info.model.as_deref(), Some("Bonsai-2.5-27B"));
    assert_eq!(info.n_ctx, Some(126976));
    assert!(info.healthy);

    let names: Vec<&str> = report.checks.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        names,
        vec!["active server", "server connection", "model and context"]
    );
    mock.handle.abort();
}

#[tokio::test]
async fn rejected_key_is_an_auth_failure_with_exit_code_two() {
    let mock = common::spawn(common::Mode::Auth).await;
    let report = doctor::run_with_profile(
        Some(mock_url(mock.addr)),
        Some("wrong-key".to_string()),
        None,
        None,
    )
    .await;

    assert!(!report.ready());
    assert_eq!(report.exit_code(), 2);
    assert!(report.auth_failed);

    let failure = report.failures().next().expect("one failure");
    assert_eq!(failure.name, "model and context");
    assert!(failure
        .next_step
        .as_deref()
        .is_some_and(|s| s.contains("/admin")));
    mock.handle.abort();
}

#[tokio::test]
async fn no_saved_server_says_what_to_run_next() {
    let report = doctor::run_with_profile(None, None, None, None).await;

    assert!(!report.ready());
    assert_eq!(report.exit_code(), 1);
    let failure = report.failures().next().expect("one failure");
    assert_eq!(failure.name, "saved server");
    assert!(failure
        .next_step
        .as_deref()
        .is_some_and(|s| s.contains("set-server")));
}

#[tokio::test]
async fn closed_port_is_a_connection_failure_with_exit_code_one() {
    // bind then drop: the port stays closed until the OS hands it out again
    let dead = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = dead.local_addr().expect("addr");
    drop(dead);

    let report = doctor::run_with_profile(Some(mock_url(addr)), None, None, None).await;
    assert!(!report.ready());
    assert_eq!(report.exit_code(), 1);
    assert!(!report.auth_failed);
    let failure = report.failures().next().expect("one failure");
    assert_eq!(failure.name, "server connection");
}

#[tokio::test]
async fn bad_url_scheme_fails_before_any_request() {
    let report =
        doctor::run_with_profile(Some("ftp://engine:8080".to_string()), None, None, None).await;

    assert!(!report.ready());
    assert_eq!(report.exit_code(), 1);
    let failure = report.failures().next().expect("one failure");
    assert_eq!(failure.name, "base URL");
}
