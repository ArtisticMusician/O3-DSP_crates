//! Two-channel convolution with independent left and right IRs.

use super::convolver::{Convolver, ConvolverConfig};
use super::ConvolverError;

/// A stereo convolver with one IR per channel.
///
/// Both channels are built with the same resolved [`super::ConvolverMode`], so their latency
/// always matches. This is the correct wrapper for a mono-to-stereo IR pair, a stereo room IR, or any
/// process where left and right should not be summed before convolution.
///
/// For cross-channel ("true stereo") routing, use [`super::TrueStereoConvolver`].
///
/// # Allocation
///
/// Both engines are allocated in [`Self::new`] / [`Self::with_config`]. Processing and same-length
/// [`Self::set_ir`] calls do not allocate.
#[derive(Debug, Clone)]
pub struct StereoConvolver {
    left: Convolver,
    right: Convolver,
    latency: usize,
    left_ir_len: usize,
    right_ir_len: usize,
}

impl StereoConvolver {
    /// Build with [`ConvolverConfig::default`], resolving the mode from the longer IR.
    pub fn new(ir_left: &[f32], ir_right: &[f32]) -> Self {
        Self::with_config(ir_left, ir_right, ConvolverConfig::default())
    }

    /// Build with an explicit configuration.
    ///
    /// The mode is resolved once from `max(ir_left.len(), ir_right.len())` and applied to both
    /// channels. That keeps a short IR and a long IR on the same latency even in `Auto` mode.
    pub fn with_config(
        ir_left: &[f32],
        ir_right: &[f32],
        config: ConvolverConfig,
    ) -> Self {
        let mode = config.resolve(ir_left.len().max(ir_right.len()));
        let left = Convolver::with_mode(ir_left, mode);
        let right = Convolver::with_mode(ir_right, mode);
        let latency = left.latency_samples().max(right.latency_samples());

        Self {
            left,
            right,
            latency,
            left_ir_len: ir_left.len(),
            right_ir_len: ir_right.len(),
        }
    }

    /// Convolve one stereo frame.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let l_in = if left.is_finite() { left } else { 0.0 };
        let r_in = if right.is_finite() { right } else { 0.0 };
        let l_out = self.left.process_sample(l_in);
        let r_out = self.right.process_sample(r_in);
        (
            if l_out.is_finite() { l_out } else { 0.0 },
            if r_out.is_finite() { r_out } else { 0.0 },
        )
    }

    /// Convolve separate left/right blocks into separate output blocks.
    ///
    /// Processing stops at the shortest of the four slices.
    #[inline]
    pub fn process_block(
        &mut self,
        left_input: &[f32],
        right_input: &[f32],
        left_output: &mut [f32],
        right_output: &mut [f32],
    ) {
        let length = left_input
            .len()
            .min(right_input.len())
            .min(left_output.len())
            .min(right_output.len());

        for index in 0..length {
            let (left, right) =
                self.process_stereo(left_input[index], right_input[index]);
            left_output[index] = left;
            right_output[index] = right;
        }
    }

    /// Convolve interleaved stereo samples in place (`[L, R, L, R, ...]`).
    ///
    /// A trailing odd sample is left untouched.
    #[inline]
    pub fn process_interleaved(&mut self, buffer: &mut [f32]) {
        for frame in buffer.chunks_exact_mut(2) {
            let (left, right) = self.process_stereo(frame[0], frame[1]);
            frame[0] = left;
            frame[1] = right;
        }
    }

    /// Clear both channels.
    pub fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
    }

    /// Replace both IRs. Each must match the length it replaced.
    ///
    /// Both lengths are checked before either channel is updated, so a failure leaves the
    /// convolver unchanged.
    pub fn set_ir(
        &mut self,
        ir_left: &[f32],
        ir_right: &[f32],
    ) -> Result<(), ConvolverError> {
        if ir_left.len() != self.left_ir_len {
            return Err(ConvolverError::LengthMismatch {
                expected: self.left_ir_len,
                actual: ir_left.len(),
            });
        }
        if ir_right.len() != self.right_ir_len {
            return Err(ConvolverError::LengthMismatch {
                expected: self.right_ir_len,
                actual: ir_right.len(),
            });
        }

        self.left.set_ir(ir_left)?;
        self.right.set_ir(ir_right)?;
        Ok(())
    }

    /// Latency shared by both channels.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.latency
    }

    /// Number of taps in the left IR.
    #[inline]
    pub fn left_ir_len(&self) -> usize {
        self.left_ir_len
    }

    /// Number of taps in the right IR.
    #[inline]
    pub fn right_ir_len(&self) -> usize {
        self.right_ir_len
    }

    /// Whether both IRs are empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.left_ir_len == 0 && self.right_ir_len == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::convolver::ConvolverMode;

    fn naive_convolution(input: &[f32], ir: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0; input.len() + ir.len().saturating_sub(1)];
        for (index, &sample) in input.iter().enumerate() {
            for (tap, &coefficient) in ir.iter().enumerate() {
                output[index + tap] += sample * coefficient;
            }
        }
        output
    }

    #[test]
    fn channels_are_independent() {
        let mut convolver = StereoConvolver::with_config(
            &[0.5],
            &[0.25],
            ConvolverConfig {
                mode: ConvolverMode::Direct,
                ..ConvolverConfig::default()
            },
        );

        let (left, right) = convolver.process_stereo(1.0, 1.0);
        assert!((left - 0.5).abs() < 1e-6);
        assert!((right - 0.25).abs() < 1e-6);
    }

    #[test]
    fn the_same_ir_can_be_used_for_both_channels() {
        let ir = [0.5, 0.25, 0.125];
        let mut convolver = StereoConvolver::new(&ir, &ir);

        let mut left = Vec::new();
        let mut right = Vec::new();
        for index in 0..16 {
            let input = if index == 0 { 1.0 } else { 0.0 };
            let (l, r) = convolver.process_stereo(input, input);
            left.push(l);
            right.push(r);
        }

        for index in 0..ir.len() {
            assert!((left[index] - ir[index]).abs() < 1e-6);
            assert!((right[index] - ir[index]).abs() < 1e-6);
        }
    }

    #[test]
    fn partitioned_channels_share_the_same_latency() {
        let left_ir = [1.0];
        let right_ir = [1.0, 0.0, 0.0, 0.0];
        let mut convolver = StereoConvolver::with_config(
            &left_ir,
            &right_ir,
            ConvolverConfig {
                mode: ConvolverMode::Partitioned { block_size: 32 },
                ..ConvolverConfig::default()
            },
        );

        assert_eq!(convolver.latency_samples(), 32);

        let mut left = Vec::new();
        let mut right = Vec::new();
        for index in 0..96 {
            let input = if index == 0 { 1.0 } else { 0.0 };
            let (l, r) = convolver.process_stereo(input, input);
            left.push(l);
            right.push(r);
        }

        assert!((left[32] - 1.0).abs() < 1e-5);
        assert!((right[32] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn auto_mode_uses_the_longer_ir_for_both_channels() {
        let short = vec![0.5; 8];
        let long = vec![0.5; 1_024];
        let convolver = StereoConvolver::new(&short, &long);
        // Auto picks the zero-latency engine for the long side, and applies it to both.
        assert_eq!(convolver.latency_samples(), 0);
    }

    #[test]
    fn block_and_sample_paths_agree() {
        let left_ir: Vec<f32> = (0..100).map(|index| (index as f32 * 0.07).sin()).collect();
        let right_ir: Vec<f32> = (0..100).map(|index| (index as f32 * 0.11).cos()).collect();
        let left_input: Vec<f32> = (0..257).map(|index| (index as f32 * 0.05).sin()).collect();
        let right_input: Vec<f32> = (0..257).map(|index| (index as f32 * 0.09).cos()).collect();

        let mut samplewise = StereoConvolver::with_config(
            &left_ir,
            &right_ir,
            ConvolverConfig {
                mode: ConvolverMode::ZeroLatency { block_size: 32 },
                ..ConvolverConfig::default()
            },
        );
        let mut expected_left = Vec::new();
        let mut expected_right = Vec::new();
        for index in 0..left_input.len() {
            let (l, r) =
                samplewise.process_stereo(left_input[index], right_input[index]);
            expected_left.push(l);
            expected_right.push(r);
        }

        let mut blocked = StereoConvolver::with_config(
            &left_ir,
            &right_ir,
            ConvolverConfig {
                mode: ConvolverMode::ZeroLatency { block_size: 32 },
                ..ConvolverConfig::default()
            },
        );
        let mut actual_left = vec![0.0; left_input.len()];
        let mut actual_right = vec![0.0; right_input.len()];
        blocked.process_block(
            &left_input,
            &right_input,
            &mut actual_left,
            &mut actual_right,
        );

        for index in 0..left_input.len() {
            assert!((actual_left[index] - expected_left[index]).abs() < 1e-6);
            assert!((actual_right[index] - expected_right[index]).abs() < 1e-6);
        }
    }

    #[test]
    fn interleaved_processing_matches_the_frame_api() {
        let ir = [0.5, -0.25, 0.125];
        let mut frame_api = StereoConvolver::new(&ir, &ir);
        let mut expected = Vec::new();
        for index in 0..64 {
            let left = (index as f32 * 0.1).sin();
            let right = (index as f32 * 0.2).cos();
            let (l, r) = frame_api.process_stereo(left, right);
            expected.push(l);
            expected.push(r);
        }

        let mut interleaved = StereoConvolver::new(&ir, &ir);
        let mut buffer = Vec::new();
        for index in 0..64 {
            buffer.push((index as f32 * 0.1).sin());
            buffer.push((index as f32 * 0.2).cos());
        }
        interleaved.process_interleaved(&mut buffer);

        for (index, (&a, &e)) in buffer.iter().zip(&expected).enumerate() {
            assert!((a - e).abs() < 1e-6, "sample {index}: {a} vs {e}");
        }
    }

    #[test]
    fn reset_clears_both_channels() {
        let mut convolver = StereoConvolver::new(&[0.5, 0.25], &[0.25, 0.5]);
        for _ in 0..64 {
            convolver.process_stereo(1.0, 1.0);
        }
        convolver.reset();

        for _ in 0..64 {
            let (left, right) = convolver.process_stereo(0.0, 0.0);
            assert_eq!(left, 0.0);
            assert_eq!(right, 0.0);
        }
    }

    #[test]
    fn set_ir_checks_both_lengths_before_changing_anything() {
        let mut convolver = StereoConvolver::new(&[0.5, 0.25], &[0.25, 0.5]);

        let error = convolver.set_ir(&[1.0], &[1.0, 2.0]).unwrap_err();
        assert_eq!(
            error,
            ConvolverError::LengthMismatch {
                expected: 2,
                actual: 1
            }
        );

        let error = convolver.set_ir(&[1.0, 2.0], &[1.0]).unwrap_err();
        assert_eq!(
            error,
            ConvolverError::LengthMismatch {
                expected: 2,
                actual: 1
            }
        );

        assert!(convolver.set_ir(&[1.0, 0.0], &[0.0, 1.0]).is_ok());
    }

    #[test]
    fn an_empty_pair_is_silence() {
        let mut convolver = StereoConvolver::new(&[], &[]);
        assert!(convolver.is_empty());
        for _ in 0..64 {
            assert_eq!(convolver.process_stereo(1.0, -1.0), (0.0, 0.0));
        }
    }

    #[test]
    fn matches_two_independent_naive_convolutions() {
        let left_ir: Vec<f32> = (0..90)
            .map(|index| ((index * 17 % 71) as f32 / 71.0) - 0.5)
            .collect();
        let right_ir: Vec<f32> = (0..90)
            .map(|index| ((index * 23 % 67) as f32 / 67.0) - 0.5)
            .collect();
        let left_input: Vec<f32> = (0..300)
            .map(|index| ((index * 31 % 61) as f32 / 61.0) * 2.0 - 1.0)
            .collect();
        let right_input: Vec<f32> = (0..300)
            .map(|index| ((index * 37 % 59) as f32 / 59.0) * 2.0 - 1.0)
            .collect();

        let expected_left = naive_convolution(&left_input, &left_ir);
        let expected_right = naive_convolution(&right_input, &right_ir);

        let mut convolver = StereoConvolver::with_config(
            &left_ir,
            &right_ir,
            ConvolverConfig {
                mode: ConvolverMode::ZeroLatency { block_size: 64 },
                ..ConvolverConfig::default()
            },
        );

        for index in 0..left_input.len() {
            let (left, right) =
                convolver.process_stereo(left_input[index], right_input[index]);
            assert!(
                (left - expected_left[index]).abs() < 4e-4,
                "left sample {index}: {left} vs {}",
                expected_left[index]
            );
            assert!(
                (right - expected_right[index]).abs() < 4e-4,
                "right sample {index}: {right} vs {}",
                expected_right[index]
            );
        }
    }

    #[test]
    fn extreme_nan_and_randomized_stress_stay_finite() {
        let mut convolver = StereoConvolver::new(&[0.5, -0.25], &[0.25, 0.5]);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = convolver.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
