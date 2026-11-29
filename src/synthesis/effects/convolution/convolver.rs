//! A facade that selects the right convolution engine for the IR length.

use super::direct::DirectConvolver;
use super::hybrid::HybridConvolver;
use super::partitioned::PartitionedConvolver;
use super::ConvolverError;
use crate::synthesis::utils::Processor;

/// How [`Convolver`] should run the IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvolverMode {
    /// Pick automatically from [`ConvolverConfig::auto_direct_threshold`]. Short IRs use a direct
    /// FIR; longer IRs use the zero-latency hybrid engine.
    Auto,
    /// Always use the time-domain FIR. Zero latency, `O(ir_len)` per sample.
    Direct,
    /// Always use uniform partitioned FFT convolution. Latency is one block; best throughput for
    /// long IRs.
    Partitioned { block_size: usize },
    /// Always use the direct-head plus partitioned-tail engine. Zero latency; more CPU than
    /// `Partitioned`.
    ZeroLatency { block_size: usize },
}

/// Construction parameters for [`Convolver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvolverConfig {
    pub mode: ConvolverMode,
    /// In `Auto` mode, IRs at or below this many taps use [`ConvolverMode::Direct`].
    pub auto_direct_threshold: usize,
    /// Block size used by `Auto` when it chooses the zero-latency engine. Rounded to a power of
    /// two in `[16, 16384]`.
    pub block_size: usize,
}

impl Default for ConvolverConfig {
    fn default() -> Self {
        Self {
            mode: ConvolverMode::Auto,
            auto_direct_threshold: 256,
            block_size: 256,
        }
    }
}

impl ConvolverConfig {
    /// Resolve `Auto` into a concrete mode for an IR of `ir_len` taps.
    ///
    /// Explicit modes are returned unchanged. The block size is not normalised here; the chosen
    /// engine normalises it when it is constructed.
    pub fn resolve(&self, ir_len: usize) -> ConvolverMode {
        match self.mode {
            ConvolverMode::Auto => {
                if ir_len <= self.auto_direct_threshold {
                    ConvolverMode::Direct
                } else {
                    ConvolverMode::ZeroLatency {
                        block_size: self.block_size,
                    }
                }
            }
            explicit => explicit,
        }
    }
}

/// The engine [`Convolver`] actually built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvolverKind {
    Direct,
    Partitioned,
    ZeroLatency,
}

/// One convolver with an engine chosen at construction.
///
/// This is the default entry point for an IR processor: [`Convolver::new`] uses
/// [`ConvolverConfig::default`], which keeps short IRs direct and long IRs zero-latency. Use
/// [`Convolver::with_mode`] or [`Convolver::with_config`] when latency or CPU needs a specific
/// engine.
///
/// # Example
///
/// ```
/// use o3dsp::synthesis::effects::convolution::{Convolver, ConvolverMode};
///
/// let mut convolver = Convolver::with_mode(&[0.5, 0.25, 0.125], ConvolverMode::Direct);
/// let output = convolver.process_sample(1.0);
/// assert!((output - 0.5).abs() < 1e-6);
/// ```
///
/// # Allocation
///
/// All memory is owned by the selected engine and allocated at construction. Processing and
/// same-length [`Self::set_ir`] calls do not allocate.
#[derive(Debug, Clone)]
pub struct Convolver {
    inner: ConvolverInner,
    kind: ConvolverKind,
    ir_len: usize,
    latency: usize,
}

#[derive(Debug, Clone)]
enum ConvolverInner {
    Direct(DirectConvolver),
    Partitioned(PartitionedConvolver),
    ZeroLatency(HybridConvolver),
}

impl Convolver {
    /// Build with [`ConvolverConfig::default`].
    pub fn new(ir: &[f32]) -> Self {
        Self::with_config(ir, ConvolverConfig::default())
    }

    /// Build with an explicit mode and the default threshold/block size.
    pub fn with_mode(ir: &[f32], mode: ConvolverMode) -> Self {
        Self::with_config(
            ir,
            ConvolverConfig {
                mode,
                ..ConvolverConfig::default()
            },
        )
    }

    /// Build with a full configuration.
    pub fn with_config(ir: &[f32], config: ConvolverConfig) -> Self {
        let resolved = config.resolve(ir.len());

        let (inner, kind, latency) = match resolved {
            ConvolverMode::Auto => unreachable!("ConvolverConfig::resolve never returns Auto"),
            ConvolverMode::Direct => (
                ConvolverInner::Direct(DirectConvolver::new(ir)),
                ConvolverKind::Direct,
                0,
            ),
            ConvolverMode::Partitioned { block_size } => {
                let convolver = PartitionedConvolver::new(ir, block_size);
                let latency = convolver.latency_samples();
                (
                    ConvolverInner::Partitioned(convolver),
                    ConvolverKind::Partitioned,
                    latency,
                )
            }
            ConvolverMode::ZeroLatency { block_size } => (
                ConvolverInner::ZeroLatency(HybridConvolver::new(ir, block_size)),
                ConvolverKind::ZeroLatency,
                0,
            ),
        };

        Self {
            inner,
            kind,
            ir_len: ir.len(),
            latency,
        }
    }

    /// Convolve one sample.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let input = if input.is_finite() { input } else { 0.0 };
        let out = match &mut self.inner {
            ConvolverInner::Direct(convolver) => convolver.process_sample(input),
            ConvolverInner::Partitioned(convolver) => convolver.process_sample(input),
            ConvolverInner::ZeroLatency(convolver) => convolver.process_sample(input),
        };
        if out.is_finite() { out } else { 0.0 }
    }

    /// Convolve a block into a separate output slice.
    #[inline]
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        let length = input.len().min(output.len());
        for index in 0..length {
            output[index] = self.process_sample(input[index]);
        }
    }

    /// Convolve a block in place.
    #[inline]
    pub fn process_in_place(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }

    /// Clear the selected engine's history.
    pub fn reset(&mut self) {
        match &mut self.inner {
            ConvolverInner::Direct(convolver) => convolver.reset(),
            ConvolverInner::Partitioned(convolver) => convolver.reset(),
            ConvolverInner::ZeroLatency(convolver) => convolver.reset(),
        }
    }

    /// Replace the IR with one of exactly the same length.
    ///
    /// The selected engine updates its coefficients in place, so this is allocation-free. It is
    /// not click-free; use two convolvers and a crossfade for an audible IR switch.
    pub fn set_ir(&mut self, ir: &[f32]) -> Result<(), ConvolverError> {
        if ir.len() != self.ir_len {
            return Err(ConvolverError::LengthMismatch {
                expected: self.ir_len,
                actual: ir.len(),
            });
        }

        match &mut self.inner {
            ConvolverInner::Direct(convolver) => convolver.set_ir(ir),
            ConvolverInner::Partitioned(convolver) => convolver.set_ir(ir),
            ConvolverInner::ZeroLatency(convolver) => convolver.set_ir(ir),
        }
    }

    /// The engine that was built.
    #[inline]
    pub fn kind(&self) -> ConvolverKind {
        self.kind
    }

    /// Engine latency in samples: zero for direct and zero-latency engines, one block for
    /// partitioned convolution.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.latency
    }

    /// Number of taps in the IR.
    #[inline]
    pub fn ir_len(&self) -> usize {
        self.ir_len
    }

    /// Whether the IR is empty (and the output is silence).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ir_len == 0
    }

    /// The normalised block size, when the selected engine has one.
    #[inline]
    pub fn block_size(&self) -> Option<usize> {
        match &self.inner {
            ConvolverInner::Direct(_) => None,
            ConvolverInner::Partitioned(convolver) => Some(convolver.block_size()),
            ConvolverInner::ZeroLatency(convolver) => Some(convolver.block_size()),
        }
    }
}

impl Processor for Convolver {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        Convolver::process_sample(self, sample)
    }

    #[inline]
    fn process_block(&mut self, buffer: &mut [f32]) {
        self.process_in_place(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_convolution(input: &[f32], ir: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0; input.len() + ir.len().saturating_sub(1)];
        for (index, &sample) in input.iter().enumerate() {
            for (tap, &coefficient) in ir.iter().enumerate() {
                output[index + tap] += sample * coefficient;
            }
        }
        output
    }

    fn render(convolver: &mut Convolver, input: &[f32]) -> Vec<f32> {
        input
            .iter()
            .map(|&sample| convolver.process_sample(sample))
            .collect()
    }

    #[test]
    fn default_config_is_auto_with_a_256_tap_threshold() {
        let config = ConvolverConfig::default();
        assert_eq!(config.mode, ConvolverMode::Auto);
        assert_eq!(config.auto_direct_threshold, 256);
        assert_eq!(config.block_size, 256);
    }

    #[test]
    fn auto_uses_direct_for_short_irs() {
        let ir = vec![0.5; 64];
        let convolver = Convolver::new(&ir);
        assert_eq!(convolver.kind(), ConvolverKind::Direct);
        assert_eq!(convolver.latency_samples(), 0);
        assert_eq!(convolver.block_size(), None);
    }

    #[test]
    fn auto_uses_the_zero_latency_engine_for_long_irs() {
        let ir = vec![0.5; 1_024];
        let convolver = Convolver::new(&ir);
        assert_eq!(convolver.kind(), ConvolverKind::ZeroLatency);
        assert_eq!(convolver.latency_samples(), 0);
        assert_eq!(convolver.block_size(), Some(256));
    }

    #[test]
    fn explicit_modes_are_honoured() {
        let ir = vec![0.25; 300];

        let direct = Convolver::with_mode(&ir, ConvolverMode::Direct);
        assert_eq!(direct.kind(), ConvolverKind::Direct);
        assert_eq!(direct.latency_samples(), 0);

        let partitioned = Convolver::with_mode(
            &ir,
            ConvolverMode::Partitioned { block_size: 128 },
        );
        assert_eq!(partitioned.kind(), ConvolverKind::Partitioned);
        assert_eq!(partitioned.latency_samples(), 128);
        assert_eq!(partitioned.block_size(), Some(128));

        let zero_latency = Convolver::with_mode(
            &ir,
            ConvolverMode::ZeroLatency { block_size: 64 },
        );
        assert_eq!(zero_latency.kind(), ConvolverKind::ZeroLatency);
        assert_eq!(zero_latency.latency_samples(), 0);
        assert_eq!(zero_latency.block_size(), Some(64));
    }

    #[test]
    fn auto_long_ir_processes_through_the_zero_latency_engine() {
        let ir: Vec<f32> = (0..700).map(|index| (index as f32 * 0.03).sin()).collect();
        let input: Vec<f32> = (0..300).map(|index| (index as f32 * 0.07).cos()).collect();
        let expected = naive_convolution(&input, &ir);

        let mut convolver = Convolver::new(&ir);
        assert_eq!(convolver.kind(), ConvolverKind::ZeroLatency);
        assert_eq!(convolver.latency_samples(), 0);

        for (index, &sample) in input.iter().enumerate() {
            let actual = convolver.process_sample(sample);
            assert!(
                (actual - expected[index]).abs() < 4e-4,
                "sample {index}: {actual} vs {}",
                expected[index]
            );
        }
    }

    #[test]
    fn the_threshold_is_configurable() {
        let ir = vec![0.5; 512];
        let config = ConvolverConfig {
            mode: ConvolverMode::Auto,
            auto_direct_threshold: 1_024,
            block_size: 256,
        };
        let convolver = Convolver::with_config(&ir, config);
        assert_eq!(convolver.kind(), ConvolverKind::Direct);
    }

    #[test]
    fn every_mode_matches_the_naive_convolution() {
        let ir: Vec<f32> = (0..180)
            .map(|index| ((index * 43 % 101) as f32 / 101.0) - 0.5)
            .collect();
        let input: Vec<f32> = (0..420)
            .map(|index| ((index * 61 % 97) as f32 / 97.0) * 2.0 - 1.0)
            .collect();
        let expected = naive_convolution(&input, &ir);

        for mode in [
            ConvolverMode::Direct,
            ConvolverMode::Partitioned { block_size: 64 },
            ConvolverMode::ZeroLatency { block_size: 64 },
        ] {
            let mut convolver = Convolver::with_mode(&ir, mode);
            let latency = convolver.latency_samples();
            let actual = render(&mut convolver, &input);

            for index in 0..input.len() {
                let reference = if index >= latency {
                    expected[index - latency]
                } else {
                    0.0
                };
                assert!(
                    (actual[index] - reference).abs() < 4e-4,
                    "mode {mode:?}, sample {index}: {} vs {}",
                    actual[index],
                    reference
                );
            }
        }
    }

    #[test]
    fn block_and_sample_paths_agree() {
        let ir: Vec<f32> = (0..300).map(|index| (index as f32 * 0.09).sin()).collect();
        let input: Vec<f32> = (0..511).map(|index| (index as f32 * 0.13).cos()).collect();

        let mut samplewise = Convolver::with_mode(
            &ir,
            ConvolverMode::ZeroLatency { block_size: 64 },
        );
        let expected = render(&mut samplewise, &input);

        let mut blocked = Convolver::with_mode(
            &ir,
            ConvolverMode::ZeroLatency { block_size: 64 },
        );
        let mut actual = vec![0.0; input.len()];
        blocked.process_block(&input, &mut actual);

        for (index, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            assert!((a - e).abs() < 1e-6, "sample {index}: {a} vs {e}");
        }
    }

    #[test]
    fn set_ir_replaces_the_ir_and_rejects_a_length_change() {
        let mut convolver = Convolver::with_mode(
            &[1.0, 0.0, 0.0, 0.0],
            ConvolverMode::ZeroLatency { block_size: 2 },
        );
        assert!(convolver.set_ir(&[0.0, 1.0, 0.0, 0.0]).is_ok());

        let error = convolver.set_ir(&[1.0, 2.0]).unwrap_err();
        assert_eq!(
            error,
            ConvolverError::LengthMismatch {
                expected: 4,
                actual: 2
            }
        );
    }

    #[test]
    fn an_empty_ir_is_silence() {
        for mode in [
            ConvolverMode::Direct,
            ConvolverMode::Partitioned { block_size: 32 },
            ConvolverMode::ZeroLatency { block_size: 32 },
        ] {
            let mut convolver = Convolver::with_mode(&[], mode);
            assert!(convolver.is_empty());
            for _ in 0..64 {
                assert_eq!(convolver.process_sample(1.0), 0.0);
            }
        }
    }

    #[test]
    fn reset_clears_the_selected_engine() {
        let ir = [0.5, -0.5, 0.25];
        let mut convolver = Convolver::with_mode(&ir, ConvolverMode::Direct);

        for _ in 0..64 {
            convolver.process_sample(1.0);
        }
        convolver.reset();
        for _ in 0..64 {
            assert_eq!(convolver.process_sample(0.0), 0.0);
        }

        let first = convolver.process_sample(1.0);
        assert!((first - ir[0]).abs() < 1e-6);
    }

    #[test]
    fn extreme_nan_and_randomized_stress_stay_finite() {
        let ir = [0.5, -0.25, 0.125];
        let mut convolver = Convolver::new(&ir);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else if i == 17 { f32::INFINITY } else { r };
            assert!(convolver.process_sample(x).is_finite());
        }
    }
}
