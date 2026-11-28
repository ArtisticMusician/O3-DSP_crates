//! Errors reported by the convolution modules.

use std::fmt;

/// Errors reported by the convolution modules.
///
/// Construction does not fail: an empty IR is silence and block sizes are clamped. These errors
/// cover the control-rate operations that would otherwise silently corrupt state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvolverError {
    /// A replacement IR must have exactly the length the convolver was built for, so the audio
    /// thread never has to resize a buffer.
    LengthMismatch { expected: usize, actual: usize },
    /// An IR or audio buffer contained a NaN or an infinity.
    NonFiniteSample { index: usize },
}

impl fmt::Display for ConvolverError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { expected, actual } => write!(
                formatter,
                "impulse response length mismatch: expected {expected}, got {actual}"
            ),
            Self::NonFiniteSample { index } => {
                write!(formatter, "non-finite sample at index {index}")
            }
        }
    }
}

impl std::error::Error for ConvolverError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_messages_are_specific() {
        let mismatch = ConvolverError::LengthMismatch {
            expected: 64,
            actual: 32,
        };
        assert!(mismatch.to_string().contains("64"));
        assert!(mismatch.to_string().contains("32"));

        let non_finite = ConvolverError::NonFiniteSample { index: 7 };
        assert!(non_finite.to_string().contains('7'));
    }
}
