//! Profile round-trip on a temp path; the real config directory is never touched.

use qwen38_core::profile::{self, Profile};

fn tmp_path(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("qwen38-test-{}-{tag}.toml", std::process::id()))
}

#[test]
fn save_then_load_round_trips() {
    let path = tmp_path("round");
    let _ = std::fs::remove_file(&path);

    let saved = Profile::new("http://192.168.1.10:8080/", Some("k1".to_string()));
    profile::save_to(&path, &saved).expect("save");
    let loaded = profile::load_from(&path).expect("load").expect("some");

    assert_eq!(saved, loaded);
    assert_eq!(loaded.base_url, "http://192.168.1.10:8080");
    assert_eq!(loaded.api_key.as_deref(), Some("k1"));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&path).expect("meta").permissions().mode();
        assert_eq!(mode & 0o777, 0o600, "profile must stay private");
    }

    let _ = std::fs::remove_file(&path);
}

#[test]
fn empty_key_is_dropped() {
    let p = Profile::new("http://127.0.0.1:8080", Some("   ".to_string()));
    assert_eq!(p.api_key, None);
}

#[test]
fn missing_file_is_not_an_error() {
    let path = tmp_path("absent");
    let _ = std::fs::remove_file(&path);
    assert_eq!(profile::load_from(&path).expect("load"), None);
}
