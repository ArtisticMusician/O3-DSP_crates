//! Convolution and impulse-response processing.
//!
//! Four engines share one vocabulary:
//!
//! - [`DirectConvolver`] - time-domain FIR convolution, zero latency, best for short impulse
//!   responses (roughly up to a few hundred taps).
//! - [`PartitionedConvolver`] - uniform partitioned overlap-add FFT convolution. Its latency is
//!   exactly one block, and its cost grows with the IR length rather than with the block size.
//! - [`HybridConvolver`] - a direct head followed by a partitioned tail. This is the zero-latency
//!   engine for long IRs: the first `block_size` taps run directly, and the FFT tail is delayed by
//!   exactly one block, which is precisely where the tail begins.
//! - [`Convolver`] - a facade that picks one of the three from [`ConvolverConfig`].
//!
//! [`StereoConvolver`] applies independent left/right IRs, while [`TrueStereoConvolver`] applies
//! four IRs (left-to-left, left-to-right, right-to-left, right-to-right).
//!
//! # Allocation and real-time use
//!
//! Every buffer, FFT table and coefficient spectrum is allocated in the constructor. The
//! `process_*` methods only index pre-allocated memory, so they are suitable for the audio thread.
//! [`ImpulseResponse`] is the control-thread companion for trimming, normalising and fading an IR
//! before it reaches a convolver.
//!
//! An empty impulse response is treated as silence, not as a bypass. This keeps latency and gain
//! predictable when an IR is still loading.
//!
//! # Sample rate
//!
//! Convolution is sample-rate agnostic, but an IR is not: a 48 kHz IR played through a 44.1 kHz
//! stream is both pitch- and time-scaled. Resample the IR with
//! [`crate::synthesis::utils::HermiteResampler`] when the capture rate and the host rate differ.
//!
//! # Choosing an engine
//!
//! | Situation | Engine |
//! |---|---|
//! | Cabinet / short room IR, lowest latency | [`DirectConvolver`] |
//! | Long reverb IR, offline or mix bus | [`PartitionedConvolver`] |
//! | Long IR on a live instrument | [`HybridConvolver`] |
//! | Unsure | [`Convolver::new`] with [`ConvolverConfig::default`] |

mod util;

pub mod convolver;
pub mod direct;
pub mod error;
pub mod hybrid;
pub mod ir;
pub mod partitioned;
pub mod stereo;
pub mod true_stereo;

pub use convolver::{Convolver, ConvolverConfig, ConvolverKind, ConvolverMode};
pub use direct::DirectConvolver;
pub use error::ConvolverError;
pub use hybrid::HybridConvolver;
pub use ir::ImpulseResponse;
pub use partitioned::PartitionedConvolver;
pub use stereo::StereoConvolver;
pub use true_stereo::TrueStereoConvolver;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_engine_is_reexported() {
        // A compile-time check that the public surface promised by the module docs exists.
        let _: fn(&[f32]) -> DirectConvolver = DirectConvolver::new;
        let _: fn(&[f32], usize) -> PartitionedConvolver = PartitionedConvolver::new;
        let _: fn(&[f32], usize) -> HybridConvolver = HybridConvolver::new;
        let _: fn(&[f32]) -> Convolver = Convolver::new;
        let _: fn(&[f32], &[f32]) -> StereoConvolver = StereoConvolver::new;
        let _: fn(&[f32], &[f32], &[f32], &[f32]) -> TrueStereoConvolver =
            TrueStereoConvolver::new;
    }
}
