//! Transport check for the engine URL (issue #89).
//!
//! Over plain http the bearer key and the whole chat travel in clear text. On this machine that is
//! harmless; over a LAN anyone on the same Wi-Fi can read them; over the internet everyone on the
//! path can. The client says it out loud instead of pretending the link is safe.

/// The host part of a URL, without userinfo, port, or path. IPv6 in brackets keeps its brackets.
fn host_of(url: &str) -> String {
    let rest = match url.split_once("://") {
        Some((_, r)) => r,
        None => return String::new(),
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let authority = match authority.rsplit_once('@') {
        Some((_, host)) => host,
        None => authority,
    };
    if let Some(rest) = authority.strip_prefix('[') {
        if let Some(end) = rest.find(']') {
            return format!("[{}]", &rest[..end]);
        }
    }
    authority
        .split(':')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase()
}

/// True for the addresses of this machine.
fn is_loopback(host: &str) -> bool {
    let h = host.trim_start_matches('[').trim_end_matches(']');
    h == "localhost" || h == "::1" || h.starts_with("127.")
}

/// True for the private ranges of a LAN (RFC 1918 and link-local).
fn is_private_lan(host: &str) -> bool {
    let h = host.trim_start_matches('[').trim_end_matches(']');
    if h.starts_with("10.") || h.starts_with("192.168.") || h.starts_with("169.254.") {
        return true;
    }
    if let Some(rest) = h.strip_prefix("172.") {
        if let Some(octet) = rest.split('.').next() {
            if let Ok(n) = octet.parse::<u32>() {
                if (16..=31).contains(&n) {
                    return true;
                }
            }
        }
    }
    h.starts_with("fc") || h.starts_with("fd") || h == "::1"
}

/// True when the URL sends the key and the chat over plain http.
pub fn is_plaintext(base_url: &str) -> bool {
    base_url.trim().to_ascii_lowercase().starts_with("http://")
}

/// The warning for a URL that carries the key over plain http. `None` when the link is https or
/// stays on this machine.
pub fn key_warning(base_url: &str, has_key: bool) -> Option<String> {
    if !is_plaintext(base_url) {
        return None;
    }
    let host = host_of(base_url);
    if host.is_empty() || is_loopback(&host) {
        return None;
    }
    let where_ = if is_private_lan(&host) {
        "jaringan lokal"
    } else {
        "jaringan publik"
    };
    let key_part = if has_key {
        "API key dan isi chat terkirim polos"
    } else {
        "isi chat terkirim polos"
    };
    Some(format!(
        "PERINGATAN: {base_url} memakai http:// — {key_part} ({where_}). \
         Pakai https:// (mode publik start.sh --public) atau jalankan engine di 127.0.0.1."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn https_has_no_warning() {
        assert!(key_warning("https://mesin.example", true).is_none());
    }

    #[test]
    fn loopback_has_no_warning() {
        assert!(key_warning("http://127.0.0.1:8080", true).is_none());
        assert!(key_warning("http://localhost:8080", true).is_none());
    }

    #[test]
    fn public_http_warns() {
        let w = key_warning("http://203.0.113.7:8080", true).expect("peringatan");
        assert!(w.contains("http://"));
        assert!(w.contains("jaringan publik"));
    }

    #[test]
    fn lan_http_warns_with_its_own_words() {
        let w = key_warning("http://192.168.1.10:8080", true).expect("peringatan");
        assert!(w.contains("jaringan lokal"));
    }

    #[test]
    fn host_parsing() {
        assert_eq!(host_of("http://192.168.1.10:8080/v1"), "192.168.1.10");
        assert_eq!(host_of("https://mesin.example:8443"), "mesin.example");
        assert_eq!(host_of("http://user:pw@host:80/x"), "host");
    }
}
