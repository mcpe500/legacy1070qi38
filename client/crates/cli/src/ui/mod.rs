//! Terminal colours from `branding/BRAND.md`: silkscreen text, gold for the one primary
//! action, amber for live measured data only, red for errors. Plain ASCII output so
//! Windows Terminal and PowerShell render the same.

use std::sync::OnceLock;

static PLAIN: OnceLock<bool> = OnceLock::new();

pub fn set_plain(plain: bool) {
    let _ = PLAIN.set(plain);
}

pub fn plain() -> bool {
    *PLAIN.get().unwrap_or(&false)
}

pub fn enabled() -> bool {
    !plain() && std::env::var_os("NO_COLOR").is_none()
}

/// Wrap `text` in a 24-bit foreground colour when colour is allowed.
pub fn paint(hex: &str, text: &str) -> String {
    if !enabled() {
        return text.to_string();
    }
    let (r, g, b) = rgb(hex);
    format!("\u{1b}[38;2;{r};{g};{b}m{text}\u{1b}[0m")
}

/// F1: answer text streams through this.
#[expect(dead_code, reason = "used by the streaming chat renderer in F1")]
pub fn silk(text: &str) -> String {
    paint("#E6E8DE", text)
}

pub fn silk_dim(text: &str) -> String {
    paint("#9DA399", text)
}

/// Live, measured numbers only: tok/s, context in use.
#[expect(dead_code, reason = "used by stats and the status bar in F1")]
pub fn amber(text: &str) -> String {
    paint("#E8863A", text)
}

/// The one primary action on this screen.
pub fn gold(text: &str) -> String {
    paint("#CFA44C", text)
}

/// Errors only.
pub fn fault(text: &str) -> String {
    paint("#E4544B", text)
}

fn rgb(hex: &str) -> (u8, u8, u8) {
    let h = hex.trim_start_matches('#');
    let n = u32::from_str_radix(h, 16).unwrap_or(0xFFFFFF);
    (
        ((n >> 16) & 0xFF) as u8,
        ((n >> 8) & 0xFF) as u8,
        (n & 0xFF) as u8,
    )
}

pub const LABEL_WIDTH: usize = 20;

/// One check row: `[ok]` / `[gagal]`, a fixed-width label, then the detail.
pub fn check_row(status: &str, label: &str, detail: &str) -> String {
    let tag = match status {
        "ok" => silk_dim("[ok]  "),
        _ => fault("[gagal]"),
    };
    format!("{tag} {:<width$} {detail}", label, width = LABEL_WIDTH)
}
