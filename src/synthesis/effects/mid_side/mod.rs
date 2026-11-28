//! Mid/side encoding, processing and dynamics.
//!
//! The suite is deliberately layered:
//!
//! - [`MidSideCodec`] is the stateless matrix. Use it when you want to edit the mid and side
//!   signals yourself and decode afterwards.
//! - [`MidSideProcessor`] adds independent smoothed gains and solo monitoring on top of the codec.
//! - [`MidSideCompressor`] adds independent dynamics on top of the codec.
//!
//! All three use the same unity-gain convention (`mid = (l + r) / 2`, `side = (l - r) / 2`), so a
//! codec, a processor and a compressor can be chained without level bookkeeping.

pub mod codec;
pub mod compressor;
pub mod processor;

pub use codec::{MidSideCodec, MidSideFrame};
pub use compressor::MidSideCompressor;
pub use processor::MidSideProcessor;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layers_share_the_same_matrix_convention() {
        let codec = MidSideCodec::new();
        let mut processor = MidSideProcessor::new(48_000.0);
        let mut compressor = MidSideCompressor::new(48_000.0);
        compressor.set_all_ratios(1.0);

        let (left, right) = (0.75, -0.25);
        let frame = codec.encode(left, right);
        let processed = processor.process_frame(frame);
        let compressed = compressor.process_frame(frame);

        assert!((frame.mid - 0.25).abs() < 1e-6);
        assert!((frame.side - 0.5).abs() < 1e-6);
        assert!((processed.mid - frame.mid).abs() < 1e-6);
        assert!((processed.side - frame.side).abs() < 1e-6);
        assert!((compressed.mid - frame.mid).abs() < 1e-6);
        assert!((compressed.side - frame.side).abs() < 1e-6);

        let (decoded_left, decoded_right) = processed.decode();
        assert!((decoded_left - left).abs() < 1e-6);
        assert!((decoded_right - right).abs() < 1e-6);
    }
}
