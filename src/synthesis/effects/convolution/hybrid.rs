//! Zero-latency hybrid convolution: a direct head plus a partitioned tail.

use super::direct::DirectConvolver;
use super::partitioned::PartitionedConvolver;
use super::util::normalize_block_size;
use super::ConvolverError;
use crate::synthesis::utils::Processor;

/// Zero-latency convolution for long impulse responses.
///
/// The first `block_size` taps run through a [`DirectConvolver`], so the output responds on the
/// very first sample. The remaining taps run through a [`PartitionedConvolver`] with the same
/// block size. That engine delays its output by exactly one block, and the tail begins at exactly
/// one block, so the two halves line up without an extra delay line:
///
/// ```text
/// ir = [ head: block_size taps ][ tail: everything else ]
/// out[n] = head * x[n] + partitioned(tail) * x[n]
/// ```
///
/// The identity is exact: the partitioned engine's one-block latency is the tail's one-block
/// offset. This is the engine to reach for on a live instrument where the FFT tail must not add
/// audible latency.
///
/// # Cost
///
/// `O(block_size)` direct multiplies per sample plus the FFT tail. That is more work than
/// [`PartitionedConvolver`] alone, but it buys zero latency.
///
/// # Allocation
///
/// Everything is allocated in [`Self::new`]. Processing and same-length [`Self::set_ir`] calls do
/// not allocate.
#[derive(Debug, Clone)]
pub struct HybridConvolver {
    head: DirectConvolver,
    tail: Option<PartitionedConvolver>,
    block_size: usize,
    ir_len: usize,
}

impl HybridConvolver {
    /// Build a zero-latency convolver for `ir`.
    ///
    /// `block_size` is normalised to a power of two in `[16, 16384]` and becomes both the direct
    /// head length and the partitioned tail's block size.
    pub fn new(ir: &[f32], block_size: usize) -> Self {
        let block_size = normalize_block_size(block_size);
        let head_len = ir.len().min(block_size);
        let head = DirectConvolver::new(&ir[..head_len]);
        let tail = if ir.len() > head_len {
            Some(PartitionedConvolver::new(&ir[head_len..], block_size))
        } else {
            None
        };

        Self {
            head,
            tail,
            block_size,
            ir_len: ir.len(),
        }
    }

    /// Convolve one sample with no added latency.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let input = if input.is_finite() { input } else { 0.0 };
        let head = self.head.process_sample(input);
        let out = match &mut self.tail {
            Some(tail) => head + tail.process_sample(input),
            None => head,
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

    /// Clear both halves without changing the IR.
    pub fn reset(&mut self) {
        self.head.reset();
        if let Some(tail) = &mut self.tail {
            tail.reset();
        }
    }

    /// Replace the IR with one of exactly the same length.
    ///
    /// Both halves are updated in place, so this is allocation-free. It is not click-free.
    pub fn set_ir(&mut self, ir: &[f32]) -> Result<(), ConvolverError> {
        if ir.len() != self.ir_len {
            return Err(ConvolverError::LengthMismatch {
                expected: self.ir_len,
                actual: ir.len(),
            });
        }

        let head_len = self.ir_len.min(self.block_size);
        self.head.set_ir(&ir[..head_len])?;
        if let Some(tail) = &mut self.tail {
            tail.set_ir(&ir[head_len..])?;
        }
        Ok(())
    }

    /// Direct-head length, which equals the partitioned tail's block size.
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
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

    /// Always zero: the direct head covers the first block.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        0
    }

    /// Whether a partitioned tail exists. False when the IR fits entirely in the direct head.
    #[inline]
    pub fn has_tail(&self) -> bool {
        self.tail.is_some()
    }
}

impl Processor for HybridConvolver {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        HybridConvolver::process_sample(self, sample)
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

    fn render(convolver: &mut HybridConvolver, input: &[f32]) -> Vec<f32> {
        input
            .iter()
            .map(|&sample| convolver.process_sample(sample))
            .collect()
    }

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, context: &str) {
        assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
        for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tolerance,
                "{context}: sample {index} is {a}, expected {e} (tolerance {tolerance})"
            );
        }
    }

    #[test]
    fn the_first_sample_responds_immediately() {
        let mut convolver = HybridConvolver::new(&[0.75, 0.0, 0.0, 0.0], 32);
        assert_eq!(convolver.latency_samples(), 0);
        assert!(!convolver.has_tail());
        assert!((convolver.process_sample(1.0) - 0.75).abs() < 1e-6);
    }

    #[test]
    fn a_tail_delta_lands_at_the_right_sample() {
        let block_size = 32;
        let mut ir = vec![0.0; block_size + 8];
        ir[block_size + 3] = 1.0;

        let mut convolver = HybridConvolver::new(&ir, block_size);
        assert!(convolver.has_tail());

        let mut output = Vec::new();
        output.push(convolver.process_sample(1.0));
        for _ in 0..(block_size + 32) {
            output.push(convolver.process_sample(0.0));
        }

        for (index, &sample) in output.iter().enumerate() {
            if index == block_size + 3 {
                assert!((sample - 1.0).abs() < 1e-5, "delta at {index} is {sample}");
            } else {
                assert!(
                    sample.abs() < 1e-5,
                    "unexpected output {sample} at {index}"
                );
            }
        }
    }

    #[test]
    fn matches_the_direct_convolution_with_no_latency() {
        let ir: Vec<f32> = (0..200)
            .map(|index| ((index * 41 % 97) as f32 / 97.0) - 0.5)
            .collect();
        let input: Vec<f32> = (0..500)
            .map(|index| ((index * 59 % 89) as f32 / 89.0) * 2.0 - 1.0)
            .collect();

        let expected = naive_convolution(&input, &ir);
        let mut convolver = HybridConvolver::new(&ir, 64);
        let actual = render(&mut convolver, &input);

        assert_close(&actual, &expected[..input.len()], 3e-4, "hybrid vs naive");
    }

    #[test]
    fn short_ir_is_only_a_direct_head() {
        let ir = [0.5, -0.25, 0.125];
        let mut convolver = HybridConvolver::new(&ir, 64);
        assert!(!convolver.has_tail());

        let mut output = Vec::new();
        output.push(convolver.process_sample(1.0));
        for _ in 0..ir.len() {
            output.push(convolver.process_sample(0.0));
        }
        assert_close(&output[..ir.len()], &ir, 1e-6, "short IR");
    }

    #[test]
    fn an_ir_of_exactly_one_block_has_no_tail() {
        let ir = vec![0.5; 64];
        let convolver = HybridConvolver::new(&ir, 64);
        assert!(!convolver.has_tail());
    }

    #[test]
    fn an_ir_of_one_block_plus_one_has_a_tail() {
        let ir = vec![0.5; 65];
        let convolver = HybridConvolver::new(&ir, 64);
        assert!(convolver.has_tail());
    }

    #[test]
    fn silence_in_gives_silence_out() {
        let mut convolver = HybridConvolver::new(&[0.3, -0.2, 0.1], 32);
        for _ in 0..1_000 {
            assert_eq!(convolver.process_sample(0.0), 0.0);
        }
    }

    #[test]
    fn dc_gain_equals_the_sum_of_the_ir() {
        let ir: Vec<f32> = (0..100).map(|index| 0.01 * (index as f32 + 1.0)).collect();
        let expected: f32 = ir.iter().sum();
        let mut convolver = HybridConvolver::new(&ir, 32);

        for _ in 0..400 {
            convolver.process_sample(1.0);
        }
        let output = convolver.process_sample(1.0);
        assert!(
            (output - expected).abs() < 1e-3,
            "dc gain {output} vs {expected}"
        );
    }

    #[test]
    fn reset_clears_both_halves() {
        let ir = [0.5, -0.5, 0.25, 0.125, 0.0625];
        let mut convolver = HybridConvolver::new(&ir, 32);

        for _ in 0..200 {
            convolver.process_sample(1.0);
        }
        convolver.reset();
        for _ in 0..200 {
            assert_eq!(convolver.process_sample(0.0), 0.0);
        }

        let first = convolver.process_sample(1.0);
        assert!((first - ir[0]).abs() < 1e-6);
    }

    #[test]
    fn set_ir_replaces_both_halves_and_rejects_a_length_change() {
        let mut convolver = HybridConvolver::new(&[1.0, 0.0, 0.0, 0.0], 2);
        assert!(convolver.set_ir(&[0.0, 1.0, 0.0, 0.0]).is_ok());

        let mut output = Vec::new();
        output.push(convolver.process_sample(1.0));
        for _ in 0..8 {
            output.push(convolver.process_sample(0.0));
        }
        assert!((output[0]).abs() < 1e-6);
        assert!((output[1] - 1.0).abs() < 1e-6);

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
        let mut convolver = HybridConvolver::new(&[], 32);
        assert!(convolver.is_empty());
        assert!(!convolver.has_tail());
        assert_eq!(convolver.latency_samples(), 0);
        for _ in 0..64 {
            assert_eq!(convolver.process_sample(1.0), 0.0);
        }
    }

    #[test]
    fn block_and_sample_paths_agree() {
        let ir: Vec<f32> = (0..300).map(|index| (index as f32 * 0.07).sin()).collect();
        let input: Vec<f32> = (0..511).map(|index| (index as f32 * 0.11).cos()).collect();

        let mut samplewise = HybridConvolver::new(&ir, 64);
        let expected = render(&mut samplewise, &input);

        let mut blocked = HybridConvolver::new(&ir, 64);
        let mut actual = vec![0.0; input.len()];
        blocked.process_block(&input, &mut actual);

        assert_close(&actual, &expected, 1e-6, "block vs sample");
    }

    #[test]
    fn in_place_matches_separate_output() {
        let ir: Vec<f32> = (0..150).map(|index| (index as f32 * 0.09).sin()).collect();
        let input: Vec<f32> = (0..256).map(|index| (index as f32 * 0.13).cos()).collect();

        let mut separate = HybridConvolver::new(&ir, 32);
        let mut expected = vec![0.0; input.len()];
        separate.process_block(&input, &mut expected);

        let mut in_place = HybridConvolver::new(&ir, 32);
        let mut actual = input.clone();
        in_place.process_in_place(&mut actual);

        assert_close(&actual, &expected, 1e-6, "in place");
    }

    #[test]
    fn extreme_but_finite_values_stay_finite() {
        let ir: Vec<f32> = (0..100)
            .map(|index| if index % 2 == 0 { 1.0e6 } else { -1.0e6 })
            .collect();
        let mut convolver = HybridConvolver::new(&ir, 32);
        for index in 0..10_000 {
            let sample = if index % 2 == 0 { 1.0e6 } else { -1.0e6 };
            let output = convolver.process_sample(sample);
            assert!(output.is_finite(), "output became {output} at {index}");
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let ir = [0.5; 64];
        let mut convolver = HybridConvolver::new(&ir, 32);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            assert!(convolver.process_sample(x).is_finite());
        }
    }
}
