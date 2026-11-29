//! Four-IR "true stereo" convolution.

use super::convolver::{Convolver, ConvolverConfig};
use super::ConvolverError;

/// Four-channel convolution for true-stereo impulse responses.
///
/// The four IRs are:
///
/// - `ir_ll`: left input to left output
/// - `ir_lr`: left input to right output
/// - `ir_rl`: right input to left output
/// - `ir_rr`: right input to right output
///
/// The output is
///
/// ```text
/// left_out  = ir_ll * left_in  + ir_rl * right_in
/// right_out = ir_lr * left_in  + ir_rr * right_in
/// ```
///
/// This is the routing used by sampled halls, plates and binaural rooms, where the left ear hears
/// both speakers. All four engines share one resolved mode, so their latency always matches.
///
/// # Allocation
///
/// Four engines are allocated in [`Self::new`] / [`Self::with_config`]. Processing and same-length
/// [`Self::set_ir`] calls do not allocate.
#[derive(Debug, Clone)]
pub struct TrueStereoConvolver {
    ll: Convolver,
    lr: Convolver,
    rl: Convolver,
    rr: Convolver,
    latency: usize,
    lengths: [usize; 4],
}

impl TrueStereoConvolver {
    /// Build with [`ConvolverConfig::default`], resolving the mode from the longest of the four
    /// IRs.
    pub fn new(ir_ll: &[f32], ir_lr: &[f32], ir_rl: &[f32], ir_rr: &[f32]) -> Self {
        Self::with_config(
            ir_ll,
            ir_lr,
            ir_rl,
            ir_rr,
            ConvolverConfig::default(),
        )
    }

    /// Build with an explicit configuration.
    ///
    /// The mode is resolved once from the longest IR and applied to all four paths.
    pub fn with_config(
        ir_ll: &[f32],
        ir_lr: &[f32],
        ir_rl: &[f32],
        ir_rr: &[f32],
        config: ConvolverConfig,
    ) -> Self {
        let lengths = [ir_ll.len(), ir_lr.len(), ir_rl.len(), ir_rr.len()];
        let mode = config.resolve(lengths.iter().copied().max().unwrap_or(0));

        let ll = Convolver::with_mode(ir_ll, mode);
        let lr = Convolver::with_mode(ir_lr, mode);
        let rl = Convolver::with_mode(ir_rl, mode);
        let rr = Convolver::with_mode(ir_rr, mode);

        let latency = ll
            .latency_samples()
            .max(lr.latency_samples())
            .max(rl.latency_samples())
            .max(rr.latency_samples());

        Self {
            ll,
            lr,
            rl,
            rr,
            latency,
            lengths,
        }
    }

    /// Convolve one stereo frame through the four-IR matrix.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let l_in = if left.is_finite() { left } else { 0.0 };
        let r_in = if right.is_finite() { right } else { 0.0 };
        let left_out = self.ll.process_sample(l_in) + self.rl.process_sample(r_in);
        let right_out = self.lr.process_sample(l_in) + self.rr.process_sample(r_in);
        (
            if left_out.is_finite() { left_out } else { 0.0 },
            if right_out.is_finite() { right_out } else { 0.0 },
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

    /// Clear all four paths.
    pub fn reset(&mut self) {
        self.ll.reset();
        self.lr.reset();
        self.rl.reset();
        self.rr.reset();
    }

    /// Replace all four IRs. Each must match the length it replaced.
    ///
    /// All lengths are checked before any path is updated, so a failure leaves the convolver
    /// unchanged.
    pub fn set_ir(
        &mut self,
        ir_ll: &[f32],
        ir_lr: &[f32],
        ir_rl: &[f32],
        ir_rr: &[f32],
    ) -> Result<(), ConvolverError> {
        let candidates = [ir_ll.len(), ir_lr.len(), ir_rl.len(), ir_rr.len()];
        for (index, &candidate) in candidates.iter().enumerate() {
            if candidate != self.lengths[index] {
                return Err(ConvolverError::LengthMismatch {
                    expected: self.lengths[index],
                    actual: candidate,
                });
            }
        }

        self.ll.set_ir(ir_ll)?;
        self.lr.set_ir(ir_lr)?;
        self.rl.set_ir(ir_rl)?;
        self.rr.set_ir(ir_rr)?;
        Ok(())
    }

    /// Latency shared by all four paths.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.latency
    }

    /// IR lengths in `[ll, lr, rl, rr]` order.
    #[inline]
    pub fn ir_lengths(&self) -> [usize; 4] {
        self.lengths
    }

    /// Whether all four IRs are empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.lengths.iter().all(|&length| length == 0)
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
    fn each_path_routes_to_the_expected_output() {
        let mut convolver = TrueStereoConvolver::with_config(
            &[0.5],
            &[0.25],
            &[0.125],
            &[0.0625],
            ConvolverConfig {
                mode: ConvolverMode::Direct,
                ..ConvolverConfig::default()
            },
        );

        let (left, right) = convolver.process_stereo(1.0, 0.0);
        assert!((left - 0.5).abs() < 1e-6);
        assert!((right - 0.25).abs() < 1e-6);

        let (left, right) = convolver.process_stereo(0.0, 1.0);
        assert!((left - 0.125).abs() < 1e-6);
        assert!((right - 0.0625).abs() < 1e-6);
    }

    #[test]
    fn the_four_paths_sum_correctly() {
        let mut convolver = TrueStereoConvolver::with_config(
            &[0.5],
            &[0.25],
            &[0.125],
            &[0.0625],
            ConvolverConfig {
                mode: ConvolverMode::Direct,
                ..ConvolverConfig::default()
            },
        );

        let (left, right) = convolver.process_stereo(1.0, 1.0);
        assert!((left - 0.625).abs() < 1e-6);
        assert!((right - 0.3125).abs() < 1e-6);
    }

    #[test]
    fn matches_four_naive_convolutions() {
        let ll_ir: Vec<f32> = (0..70).map(|i| (i as f32 * 0.05).sin()).collect();
        let lr_ir: Vec<f32> = (0..70).map(|i| (i as f32 * 0.07).cos()).collect();
        let rl_ir: Vec<f32> = (0..70).map(|i| (i as f32 * 0.09).sin()).collect();
        let rr_ir: Vec<f32> = (0..70).map(|i| (i as f32 * 0.11).cos()).collect();

        let left_input: Vec<f32> = (0..220).map(|i| (i as f32 * 0.13).sin()).collect();
        let right_input: Vec<f32> = (0..220).map(|i| (i as f32 * 0.17).cos()).collect();

        let expected_ll = naive_convolution(&left_input, &ll_ir);
        let expected_lr = naive_convolution(&left_input, &lr_ir);
        let expected_rl = naive_convolution(&right_input, &rl_ir);
        let expected_rr = naive_convolution(&right_input, &rr_ir);

        let mut convolver = TrueStereoConvolver::with_config(
            &ll_ir,
            &lr_ir,
            &rl_ir,
            &rr_ir,
            ConvolverConfig {
                mode: ConvolverMode::ZeroLatency { block_size: 32 },
                ..ConvolverConfig::default()
            },
        );

        for index in 0..left_input.len() {
            let (left, right) =
                convolver.process_stereo(left_input[index], right_input[index]);
            let expected_left = expected_ll[index] + expected_rl[index];
            let expected_right = expected_lr[index] + expected_rr[index];
            assert!(
                (left - expected_left).abs() < 5e-4,
                "left {index}: {left} vs {expected_left}"
            );
            assert!(
                (right - expected_right).abs() < 5e-4,
                "right {index}: {right} vs {expected_right}"
            );
        }
    }

    #[test]
    fn partitioned_paths_share_one_latency() {
        let mut convolver = TrueStereoConvolver::with_config(
            &[1.0],
            &[1.0, 0.0, 0.0, 0.0],
            &[1.0],
            &[1.0, 0.0],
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
            let (l, r) = convolver.process_stereo(input, 0.0);
            left.push(l);
            right.push(r);
        }

        assert!((left[32] - 1.0).abs() < 1e-5);
        assert!((right[32] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn block_and_sample_paths_agree() {
        let ir_ll: Vec<f32> = (0..80).map(|i| (i as f32 * 0.03).sin()).collect();
        let ir_lr: Vec<f32> = (0..80).map(|i| (i as f32 * 0.04).cos()).collect();
        let ir_rl: Vec<f32> = (0..80).map(|i| (i as f32 * 0.05).sin()).collect();
        let ir_rr: Vec<f32> = (0..80).map(|i| (i as f32 * 0.06).cos()).collect();
        let left_input: Vec<f32> = (0..200).map(|i| (i as f32 * 0.08).sin()).collect();
        let right_input: Vec<f32> = (0..200).map(|i| (i as f32 * 0.12).cos()).collect();

        let config = ConvolverConfig {
            mode: ConvolverMode::ZeroLatency { block_size: 32 },
            ..ConvolverConfig::default()
        };

        let mut samplewise =
            TrueStereoConvolver::with_config(&ir_ll, &ir_lr, &ir_rl, &ir_rr, config);
        let mut expected_left = Vec::new();
        let mut expected_right = Vec::new();
        for index in 0..left_input.len() {
            let (l, r) =
                samplewise.process_stereo(left_input[index], right_input[index]);
            expected_left.push(l);
            expected_right.push(r);
        }

        let mut blocked =
            TrueStereoConvolver::with_config(&ir_ll, &ir_lr, &ir_rl, &ir_rr, config);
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
        let mut frame_api = TrueStereoConvolver::new(&ir, &ir, &ir, &ir);
        let mut expected = Vec::new();
        for index in 0..64 {
            let left = (index as f32 * 0.1).sin();
            let right = (index as f32 * 0.2).cos();
            let (l, r) = frame_api.process_stereo(left, right);
            expected.push(l);
            expected.push(r);
        }

        let mut interleaved = TrueStereoConvolver::new(&ir, &ir, &ir, &ir);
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
    fn reset_clears_all_four_paths() {
        let mut convolver = TrueStereoConvolver::new(&[0.5], &[0.25], &[0.125], &[0.0625]);
        for _ in 0..64 {
            convolver.process_stereo(1.0, 1.0);
        }
        convolver.reset();

        for _ in 0..64 {
            assert_eq!(convolver.process_stereo(0.0, 0.0), (0.0, 0.0));
        }
    }

    #[test]
    fn set_ir_checks_all_lengths_before_changing_anything() {
        let mut convolver =
            TrueStereoConvolver::new(&[0.5, 0.25], &[0.25, 0.5], &[0.1, 0.2], &[0.2, 0.1]);

        let error = convolver
            .set_ir(&[1.0], &[1.0, 2.0], &[1.0, 2.0], &[1.0, 2.0])
            .unwrap_err();
        assert_eq!(
            error,
            ConvolverError::LengthMismatch {
                expected: 2,
                actual: 1
            }
        );

        assert!(convolver
            .set_ir(
                &[1.0, 0.0],
                &[0.0, 1.0],
                &[1.0, 0.0],
                &[0.0, 1.0]
            )
            .is_ok());
    }

    #[test]
    fn an_empty_set_is_silence() {
        let mut convolver = TrueStereoConvolver::new(&[], &[], &[], &[]);
        assert!(convolver.is_empty());
        for _ in 0..64 {
            assert_eq!(convolver.process_stereo(1.0, -1.0), (0.0, 0.0));
        }
    }

    #[test]
    fn extreme_nan_and_randomized_stress_stay_finite() {
        let mut convolver = TrueStereoConvolver::new(&[0.5], &[0.25], &[0.125], &[0.5]);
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
