//! Zero-latency time-domain FIR convolution.

use super::util::dot_product;
use super::ConvolverError;
use crate::synthesis::utils::Processor;

/// A direct-form FIR convolver.
///
/// `process_sample` writes the input into a mirrored circular history buffer and evaluates the
/// convolution as one contiguous dot product between the reversed IR and the most recent `len`
/// samples. There is no FFT and therefore no block latency: the first output sample already
/// contains `ir[0] * input[0]`.
///
/// # Cost
///
/// `O(ir_len)` multiplies per sample. Use this engine for cabinet, short room and creative
/// "one-shot" IRs, or as the zero-latency head of [`super::HybridConvolver`]. For IRs longer than a
/// few hundred taps, [`super::PartitionedConvolver`] is cheaper per sample.
///
/// # Allocation
///
/// The IR copy, its reversal and the history buffer are allocated in [`Self::new`]. Processing
/// never allocates. [`Self::set_ir`] accepts a replacement of exactly the same length, so it also
/// never reallocates.
///
/// # Empty IR
///
/// An empty IR produces silence, matching the mathematical convolution with an empty sequence.
#[derive(Debug, Clone)]
pub struct DirectConvolver {
    ir: Vec<f32>,
    ir_reversed: Vec<f32>,
    /// Mirrored circular history: writing at `pos` also writes at `pos + capacity`.
    history: Vec<f32>,
    capacity: usize,
    mask: usize,
    write_pos: usize,
}

impl DirectConvolver {
    /// Build a direct convolver for `ir`.
    ///
    /// The IR is copied, so the caller keeps ownership of its slice.
    pub fn new(ir: &[f32]) -> Self {
        let length = ir.len();
        let capacity = length.max(1).next_power_of_two();

        let mut ir_reversed = vec![0.0; length];
        for (destination, &source) in ir_reversed.iter_mut().zip(ir.iter().rev()) {
            *destination = source;
        }

        Self {
            ir: ir.to_vec(),
            ir_reversed,
            history: vec![0.0; capacity * 2],
            capacity,
            mask: capacity - 1,
            write_pos: 0,
        }
    }

    /// Convolve one sample.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let length = self.ir.len();
        if length == 0 {
            return 0.0;
        }

        let input = if input.is_finite() { input } else { 0.0 };
        let write = self.write_pos;
        self.history[write] = input;
        self.history[write + self.capacity] = input;

        // The window is contiguous because the history is mirrored. For a full-length IR it spans
        // `write + 1 ..= write + capacity`, which contains the current sample and excludes the
        // sample that is exactly `capacity` steps old.
        let start = write + self.capacity - length + 1;
        let output = dot_product(&self.ir_reversed, &self.history[start..start + length]);

        self.write_pos = (write + 1) & self.mask;
        if output.is_finite() { output } else { 0.0 }
    }

    /// Convolve a block into a separate output slice.
    ///
    /// The two slices may alias only through the separate [`Self::process_in_place`] entry point;
    /// Rust's borrow rules prevent passing the same buffer twice here. Processing stops at the
    /// shorter length.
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

    /// Clear the history buffer without changing the IR.
    pub fn reset(&mut self) {
        self.history.fill(0.0);
        self.write_pos = 0;
    }

    /// Replace the IR with one of exactly the same length.
    ///
    /// The replacement is copied into the existing allocation, so this is allocation-free and can
    /// be called from the audio thread. It is not click-free: crossfade two convolvers if the IR
    /// change is audible.
    pub fn set_ir(&mut self, ir: &[f32]) -> Result<(), ConvolverError> {
        if ir.len() != self.ir.len() {
            return Err(ConvolverError::LengthMismatch {
                expected: self.ir.len(),
                actual: ir.len(),
            });
        }

        self.ir.copy_from_slice(ir);
        for (destination, &source) in self.ir_reversed.iter_mut().zip(self.ir.iter().rev()) {
            *destination = source;
        }
        Ok(())
    }

    /// Number of taps in the IR.
    #[inline]
    pub fn ir_len(&self) -> usize {
        self.ir.len()
    }

    /// Whether the IR is empty (and the output is silence).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ir.is_empty()
    }

    /// Always zero: direct convolution has no block latency.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        0
    }

    /// The current IR, in its original order.
    #[inline]
    pub fn impulse_response(&self) -> &[f32] {
        &self.ir
    }
}

impl Processor for DirectConvolver {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        DirectConvolver::process_sample(self, sample)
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
        if input.is_empty() || ir.is_empty() {
            return vec![0.0; input.len()];
        }
        let mut output = vec![0.0; input.len() + ir.len() - 1];
        for (index, &sample) in input.iter().enumerate() {
            for (tap, &coefficient) in ir.iter().enumerate() {
                output[index + tap] += sample * coefficient;
            }
        }
        output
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
    fn an_impulse_reproduces_the_ir() {
        let ir = [0.5, -0.25, 0.125, 0.0, 0.0625];
        let mut convolver = DirectConvolver::new(&ir);

        let mut output = Vec::new();
        output.push(convolver.process_sample(1.0));
        for _ in 0..ir.len() + 3 {
            output.push(convolver.process_sample(0.0));
        }

        assert_close(&output[..ir.len()], &ir, 1e-6, "impulse response");
        assert!(output[ir.len()..].iter().all(|sample| sample.abs() < 1e-7));
    }

    #[test]
    fn silence_in_gives_silence_out() {
        let mut convolver = DirectConvolver::new(&[0.3, -0.2, 0.1]);
        for _ in 0..1_000 {
            assert_eq!(convolver.process_sample(0.0), 0.0);
        }
    }

    #[test]
    fn a_step_response_is_the_running_sum_of_the_ir() {
        let ir = [0.5, 0.25, -0.125, 0.0625];
        let mut convolver = DirectConvolver::new(&ir);

        let mut running = 0.0;
        for (index, &coefficient) in ir.iter().enumerate() {
            running += coefficient;
            let output = convolver.process_sample(1.0);
            assert!(
                (output - running).abs() < 1e-6,
                "step sample {index}: {output} vs {running}"
            );
        }

        let dc_gain: f32 = ir.iter().sum();
        for _ in 0..16 {
            let output = convolver.process_sample(1.0);
            assert!((output - dc_gain).abs() < 1e-6);
        }
    }

    #[test]
    fn dc_gain_equals_the_sum_of_the_ir() {
        let ir = [0.25, 0.5, -0.125, 0.375];
        let expected: f32 = ir.iter().sum();
        let mut convolver = DirectConvolver::new(&ir);

        for _ in 0..100 {
            convolver.process_sample(1.0);
        }
        let output = convolver.process_sample(1.0);
        assert!(
            (output - expected).abs() < 1e-5,
            "dc gain {output} vs {expected}"
        );
    }

    #[test]
    fn matches_a_naive_convolution_for_a_random_signal() {
        let ir: Vec<f32> = (0..37)
            .map(|index| ((index * 37 % 101) as f32 / 101.0) - 0.5)
            .collect();
        let input: Vec<f32> = (0..200)
            .map(|index| ((index * 53 % 97) as f32 / 97.0) * 2.0 - 1.0)
            .collect();

        let expected = naive_convolution(&input, &ir);
        let mut convolver = DirectConvolver::new(&ir);
        let actual: Vec<f32> = input
            .iter()
            .map(|&sample| convolver.process_sample(sample))
            .collect();

        assert_close(&actual, &expected[..input.len()], 1e-5, "random signal");
    }

    #[test]
    fn block_and_sample_paths_agree() {
        let ir: Vec<f32> = (0..64).map(|index| (index as f32 * 0.11).sin()).collect();
        let input: Vec<f32> = (0..257).map(|index| (index as f32 * 0.07).cos()).collect();

        let mut samplewise = DirectConvolver::new(&ir);
        let expected: Vec<f32> = input
            .iter()
            .map(|&sample| samplewise.process_sample(sample))
            .collect();

        let mut blocked = DirectConvolver::new(&ir);
        let mut actual = vec![0.0; input.len()];
        blocked.process_block(&input, &mut actual);

        assert_close(&actual, &expected, 1e-6, "block vs sample");
    }

    #[test]
    fn in_place_matches_separate_output() {
        let ir = [0.1, 0.2, 0.3, 0.4];
        let input: Vec<f32> = (0..128).map(|index| (index as f32 * 0.13).sin()).collect();

        let mut separate = DirectConvolver::new(&ir);
        let mut expected = vec![0.0; input.len()];
        separate.process_block(&input, &mut expected);

        let mut in_place = DirectConvolver::new(&ir);
        let mut actual = input.clone();
        in_place.process_in_place(&mut actual);

        assert_close(&actual, &expected, 1e-6, "in place");
    }

    #[test]
    fn reset_clears_the_history_but_keeps_the_ir() {
        let ir = [0.5, -0.5, 0.25];
        let mut convolver = DirectConvolver::new(&ir);

        for _ in 0..32 {
            convolver.process_sample(1.0);
        }
        convolver.reset();
        for _ in 0..8 {
            assert_eq!(convolver.process_sample(0.0), 0.0);
        }

        let first = convolver.process_sample(1.0);
        assert!((first - ir[0]).abs() < 1e-6);
    }

    #[test]
    fn set_ir_replaces_the_ir_and_rejects_a_length_change() {
        let mut convolver = DirectConvolver::new(&[1.0, 0.0, 0.0]);
        assert!(convolver.set_ir(&[0.0, 1.0, 0.0]).is_ok());

        let mut output = Vec::new();
        output.push(convolver.process_sample(1.0));
        output.push(convolver.process_sample(0.0));
        assert!((output[0]).abs() < 1e-6);
        assert!((output[1] - 1.0).abs() < 1e-6);

        let error = convolver.set_ir(&[1.0, 2.0]).unwrap_err();
        assert_eq!(
            error,
            ConvolverError::LengthMismatch {
                expected: 3,
                actual: 2
            }
        );
    }

    #[test]
    fn an_empty_ir_is_silence() {
        let mut convolver = DirectConvolver::new(&[]);
        assert!(convolver.is_empty());
        assert_eq!(convolver.latency_samples(), 0);
        for _ in 0..64 {
            assert_eq!(convolver.process_sample(1.0), 0.0);
        }
    }

    #[test]
    fn superposition_holds() {
        let ir = [0.3, -0.1, 0.05];
        let a: Vec<f32> = (0..64).map(|index| (index as f32 * 0.09).sin()).collect();
        let b: Vec<f32> = (0..64).map(|index| (index as f32 * 0.17).cos()).collect();

        let mut convolver = DirectConvolver::new(&ir);
        let combined: Vec<f32> = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| convolver.process_sample(x + y))
            .collect();

        let mut convolver_a = DirectConvolver::new(&ir);
        let mut convolver_b = DirectConvolver::new(&ir);
        for (index, &sample) in combined.iter().enumerate() {
            let separate = convolver_a.process_sample(a[index]) + convolver_b.process_sample(b[index]);
            assert!(
                (sample - separate).abs() < 1e-5,
                "superposition failed at {index}"
            );
        }
    }

    #[test]
    fn extreme_but_finite_values_stay_finite() {
        let ir = [1.0e6, -1.0e6, 1.0e6, -1.0e6];
        let mut convolver = DirectConvolver::new(&ir);
        for index in 0..10_000 {
            let sample = if index % 2 == 0 { 1.0e6 } else { -1.0e6 };
            let output = convolver.process_sample(sample);
            assert!(output.is_finite(), "output became {output} at {index}");
        }
    }

    #[test]
    fn a_long_ir_matches_the_naive_reference() {
        let ir: Vec<f32> = (0..512)
            .map(|index| ((index * 29 % 251) as f32 / 251.0) - 0.5)
            .collect();
        let input: Vec<f32> = (0..700)
            .map(|index| ((index * 43 % 193) as f32 / 193.0) * 2.0 - 1.0)
            .collect();

        let expected = naive_convolution(&input, &ir);
        let mut convolver = DirectConvolver::new(&ir);
        let actual: Vec<f32> = input
            .iter()
            .map(|&sample| convolver.process_sample(sample))
            .collect();

        assert_close(&actual, &expected[..input.len()], 2e-4, "long IR");
    }
}
