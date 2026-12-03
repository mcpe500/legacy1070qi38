//! Token estimate. No tokenizer is exposed by the engine, so the CLI estimates new
//! text and then calibrates against `usage.prompt_tokens`, which is exact for every
//! prompt already sent.

/// Bytes per token, refined from usage after each turn.
#[derive(Debug, Clone)]
pub struct TokenEstimator {
    bytes_per_token: f64,
    /// How many usage observations shaped `bytes_per_token`.
    observations: u32,
}

impl Default for TokenEstimator {
    fn default() -> Self {
        Self::new()
    }
}

impl TokenEstimator {
    /// Default ratio: 4 bytes per token, a middle value for code and English text.
    /// CJK text costs more, English prose less; usage calibration fixes the drift.
    pub fn new() -> Self {
        Self {
            bytes_per_token: 4.0,
            observations: 0,
        }
    }

    pub fn from_ratio(bytes_per_token: f64) -> Self {
        let mut s = Self::new();
        s.bytes_per_token = bytes_per_token.clamp(1.0, 12.0);
        s
    }

    /// Estimated tokens in `text`. Empty text is 0.
    pub fn estimate(&self, text: &str) -> usize {
        let bytes = text.len() as f64;
        if bytes == 0.0 {
            return 0;
        }
        (bytes / self.bytes_per_token).ceil() as usize
    }

    /// Calibrate the ratio after the server reports the real count.
    /// `estimated_bytes` is the byte length of the prompt that was sent.
    pub fn observe(&mut self, text_bytes: usize, actual_tokens: usize) {
        if text_bytes == 0 || actual_tokens == 0 {
            return;
        }
        let seen = text_bytes as f64 / actual_tokens as f64;
        // Move a third of the way so one outlier cannot swing the estimate.
        let target = (self.bytes_per_token * 2.0 + seen) / 3.0;
        self.bytes_per_token = target.clamp(1.0, 12.0);
        self.observations = self.observations.saturating_add(1);
    }

    pub fn observations(&self) -> u32 {
        self.observations
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_text_is_zero_tokens() {
        let e = TokenEstimator::new();
        assert_eq!(e.estimate(""), 0);
    }

    #[test]
    fn default_ratio_is_four_bytes_per_token() {
        let e = TokenEstimator::new();
        assert_eq!(e.estimate("12345678"), 2);
        assert_eq!(e.estimate("a"), 1);
    }

    #[test]
    fn usage_calibration_moves_the_ratio_toward_the_truth() {
        let mut e = TokenEstimator::new();
        // 400 bytes that were actually 100 tokens: 4 bytes/token, already right.
        e.observe(400, 100);
        assert!((e.bytes_per_token - 4.0).abs() < 1e-9);
        // 900 bytes that were 100 tokens: the text is denser, 9 bytes/token.
        e.observe(900, 100);
        assert!(
            e.bytes_per_token > 4.5 && e.bytes_per_token < 6.0,
            "{:?}",
            e.bytes_per_token
        );
        assert_eq!(e.observations(), 2);
    }

    #[test]
    fn extreme_ratios_are_clamped() {
        let mut e = TokenEstimator::new();
        e.observe(1, 10_000);
        assert!(e.bytes_per_token >= 1.0);
        e.observe(10_000, 1);
        assert!(e.bytes_per_token <= 12.0);
    }

    #[test]
    fn zero_inputs_do_not_move_the_ratio() {
        let mut e = TokenEstimator::new();
        e.observe(0, 0);
        e.observe(10, 0);
        assert_eq!(e.observations(), 0);
        assert_eq!(e.estimate("abcd"), 1);
    }
}
