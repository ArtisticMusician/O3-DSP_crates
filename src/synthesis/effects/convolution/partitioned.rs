//! Uniform partitioned overlap-add FFT convolution.

use super::util::normalize_block_size;
use super::ConvolverError;
use crate::synthesis::spectral::fft::{Complex, Fft};
use crate::synthesis::utils::Processor;

/// Uniform partitioned overlap-add (UPOLS) convolution.
///
/// The IR is cut into `ceil(ir_len / block_size)` partitions. Each partition is zero-padded to
/// `2 * block_size` and transformed once at construction. At run time each input block is
/// transformed, multiplied with every IR partition, accumulated, inverse-transformed and
/// overlap-added.
///
/// # Latency
///
/// Exactly [`Self::block_size`] samples. The first block of output is emitted after the first
/// block of input has been collected, which is the price of the FFT partition size.
///
/// # Cost
///
/// Per input block: one forward and one inverse FFT of size `2 * block_size`, plus one complex
/// multiply-accumulate per partition. That is `O(ir_len)` work per block rather than per sample,
/// which is why this engine wins for long IRs.
///
/// # Allocation
///
/// All spectra, buffers and FFT tables are allocated in [`Self::new`]. The process path never
/// allocates. [`Self::set_ir`] replaces an IR of exactly the same length without reallocating.
///
/// # Empty IR
///
/// An empty IR is silence, but the block latency remains [`Self::block_size`] so that a stereo
/// pair with one empty side stays aligned.
#[derive(Debug, Clone)]
pub struct PartitionedConvolver {
    fft: Fft,
    block_size: usize,
    fft_size: usize,
    partitions: usize,
    ir_len: usize,

    /// `partitions * fft_size` complex bins, partition-major.
    ir_spectra: Vec<Complex>,
    /// Ring of the last `partitions` input spectra, also partition-major.
    input_spectra: Vec<Complex>,
    /// One `fft_size` accumulation buffer.
    accumulation: Vec<Complex>,

    input_buffer: Vec<f32>,
    input_fill: usize,
    overlap: Vec<f32>,

    output_buffer: Vec<f32>,
    output_read: usize,
    output_available: usize,

    /// Index of the newest input spectrum in the ring.
    input_write: usize,
}

impl PartitionedConvolver {
    /// Build a partitioned convolver for `ir`.
    ///
    /// `block_size` is rounded up to a power of two in `[16, 16384]`. A larger block means more
    /// latency and fewer FFTs per second; 128-512 is a good default for audio.
    pub fn new(ir: &[f32], block_size: usize) -> Self {
        let block_size = normalize_block_size(block_size);
        let fft_size = block_size * 2;
        let fft = Fft::new(fft_size);

        let ir_len = ir.len();
        // Keep one partition even for an empty IR so the ring arithmetic and latency stay valid.
        let partitions = if ir_len == 0 {
            1
        } else {
            (ir_len + block_size - 1) / block_size
        };

        let mut ir_spectra = vec![Complex::zero(); partitions * fft_size];
        for partition in 0..partitions {
            let start = partition * block_size;
            let end = (start + block_size).min(ir_len);
            let slot = &mut ir_spectra[partition * fft_size..(partition + 1) * fft_size];
            if start < end {
                for (destination, &sample) in slot.iter_mut().zip(ir[start..end].iter()) {
                    *destination = Complex::new(sample, 0.0);
                }
            }
            fft.forward(slot);
        }

        Self {
            fft,
            block_size,
            fft_size,
            partitions,
            ir_len,
            ir_spectra,
            input_spectra: vec![Complex::zero(); partitions * fft_size],
            accumulation: vec![Complex::zero(); fft_size],
            input_buffer: vec![0.0; block_size],
            input_fill: 0,
            overlap: vec![0.0; block_size],
            output_buffer: vec![0.0; block_size],
            output_read: 0,
            output_available: 0,
            input_write: 0,
        }
    }

    /// Convolve one sample.
    ///
    /// Output is delayed by [`Self::block_size`] samples. Before the first block is complete the
    /// method returns zero.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let input = if input.is_finite() { input } else { 0.0 };
        let output = if self.output_available > 0 {
            let value = self.output_buffer[self.output_read];
            self.output_read += 1;
            self.output_available -= 1;
            value
        } else {
            0.0
        };

        self.input_buffer[self.input_fill] = input;
        self.input_fill += 1;
        if self.input_fill == self.block_size {
            self.compute_block();
            self.input_fill = 0;
        }

        if output.is_finite() { output } else { 0.0 }
    }

    /// Convolve a block into a separate output slice.
    ///
    /// The output is delayed by [`Self::block_size`] samples, so the first block of a fresh
    /// convolver is zeros. Processing stops at the shorter length.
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

    /// Clear all history and output state without changing the IR.
    pub fn reset(&mut self) {
        self.input_spectra.fill(Complex::zero());
        self.accumulation.fill(Complex::zero());
        self.input_buffer.fill(0.0);
        self.overlap.fill(0.0);
        self.output_buffer.fill(0.0);
        self.input_fill = 0;
        self.output_read = 0;
        self.output_available = 0;
        self.input_write = 0;
    }

    /// Replace the IR with one of exactly the same length.
    ///
    /// The new spectra are written into the existing allocations, so this is allocation-free.
    /// It is not click-free; crossfade two convolvers for an audible IR change.
    pub fn set_ir(&mut self, ir: &[f32]) -> Result<(), ConvolverError> {
        if ir.len() != self.ir_len {
            return Err(ConvolverError::LengthMismatch {
                expected: self.ir_len,
                actual: ir.len(),
            });
        }

        for partition in 0..self.partitions {
            let start = partition * self.block_size;
            let end = (start + self.block_size).min(self.ir_len);
            let slot = &mut self.ir_spectra
                [partition * self.fft_size..(partition + 1) * self.fft_size];
            slot.fill(Complex::zero());
            if start < end {
                for (destination, &sample) in slot.iter_mut().zip(ir[start..end].iter()) {
                    *destination = Complex::new(sample, 0.0);
                }
            }
            self.fft.forward(slot);
        }

        Ok(())
    }

    /// One FFT block: transform the newest input, accumulate every partition, inverse transform
    /// and overlap-add.
    fn compute_block(&mut self) {
        let fft_size = self.fft_size;
        let block_size = self.block_size;
        let write = self.input_write;

        {
            let slot = &mut self.input_spectra
                [write * fft_size..(write + 1) * fft_size];
            slot.fill(Complex::zero());
            for (destination, &sample) in slot.iter_mut().zip(self.input_buffer.iter()) {
                *destination = Complex::new(sample, 0.0);
            }
            self.fft.forward(slot);
        }

        self.accumulation.fill(Complex::zero());

        for partition in 0..self.partitions {
            let history_index = (write + self.partitions - partition) % self.partitions;
            let input = &self.input_spectra
                [history_index * fft_size..(history_index + 1) * fft_size];
            let ir = &self.ir_spectra
                [partition * fft_size..(partition + 1) * fft_size];

            for (accumulator, (&x, &h)) in self
                .accumulation
                .iter_mut()
                .zip(input.iter().zip(ir.iter()))
            {
                accumulator.re += x.re * h.re - x.im * h.im;
                accumulator.im += x.re * h.im + x.im * h.re;
            }
        }

        self.fft.inverse(&mut self.accumulation);

        for index in 0..block_size {
            self.output_buffer[index] = self.accumulation[index].re + self.overlap[index];
            self.overlap[index] = self.accumulation[block_size + index].re;
        }

        self.output_read = 0;
        self.output_available = block_size;
        self.input_write = (write + 1) % self.partitions;
    }

    /// Partition size in samples.
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// FFT size in complex points (`2 * block_size`).
    #[inline]
    pub fn fft_size(&self) -> usize {
        self.fft_size
    }

    /// Number of IR partitions.
    #[inline]
    pub fn partitions(&self) -> usize {
        self.partitions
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

    /// Exactly one block.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.block_size
    }
}

impl Processor for PartitionedConvolver {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        PartitionedConvolver::process_sample(self, sample)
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

    fn render(convolver: &mut PartitionedConvolver, input: &[f32]) -> Vec<f32> {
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
    fn block_size_is_normalised_to_a_power_of_two() {
        assert_eq!(PartitionedConvolver::new(&[], 0).block_size(), 16);
        assert_eq!(PartitionedConvolver::new(&[], 17).block_size(), 32);
        assert_eq!(PartitionedConvolver::new(&[], 100).block_size(), 128);
        assert_eq!(PartitionedConvolver::new(&[], 100_000).block_size(), 16_384);
        assert_eq!(PartitionedConvolver::new(&[], 128).fft_size(), 256);
    }

    #[test]
    fn latency_is_one_block() {
        let convolver = PartitionedConvolver::new(&[1.0; 100], 64);
        assert_eq!(convolver.latency_samples(), 64);
    }

    #[test]
    fn an_impulse_reproduces_the_ir_after_the_latency() {
        let ir = [0.5, -0.25, 0.125, 0.0, 0.0625];
        let block_size = 32;
        let mut convolver = PartitionedConvolver::new(&ir, block_size);

        let mut output = Vec::new();
        output.push(convolver.process_sample(1.0));
        for _ in 0..(block_size + ir.len() + 16) {
            output.push(convolver.process_sample(0.0));
        }

        assert!(
            output[..block_size].iter().all(|sample| sample.abs() < 1e-6),
            "pre-latency output should be silent"
        );
        assert_close(
            &output[block_size..block_size + ir.len()],
            &ir,
            1e-5,
            "impulse response",
        );
        assert!(output[block_size + ir.len()..]
            .iter()
            .all(|sample| sample.abs() < 1e-6));
    }

    #[test]
    fn matches_the_naive_convolution_after_the_latency() {
        let ir: Vec<f32> = (0..100)
            .map(|index| ((index * 31 % 89) as f32 / 89.0) - 0.5)
            .collect();
        let input: Vec<f32> = (0..400)
            .map(|index| ((index * 47 % 83) as f32 / 83.0) * 2.0 - 1.0)
            .collect();

        let expected = naive_convolution(&input, &ir);
        let block_size = 64;
        let mut convolver = PartitionedConvolver::new(&ir, block_size);
        let actual = render(&mut convolver, &input);

        for index in 0..input.len() {
            let reference = if index >= block_size {
                expected[index - block_size]
            } else {
                0.0
            };
            assert!(
                (actual[index] - reference).abs() < 2e-4,
                "sample {index}: {} vs {}",
                actual[index],
                reference
            );
        }
    }

    #[test]
    fn silence_in_gives_silence_out() {
        let mut convolver = PartitionedConvolver::new(&[0.3, -0.2, 0.1], 32);
        for _ in 0..1_000 {
            assert_eq!(convolver.process_sample(0.0), 0.0);
        }
    }

    #[test]
    fn a_step_response_is_delayed_but_correct() {
        let ir = [0.5, 0.25, -0.125];
        let block_size = 32;
        let mut convolver = PartitionedConvolver::new(&ir, block_size);

        let mut output = Vec::new();
        for _ in 0..(block_size + ir.len() + 8) {
            output.push(convolver.process_sample(1.0));
        }

        assert!(output[..block_size]
            .iter()
            .all(|sample| sample.abs() < 1e-6));

        let mut running = 0.0;
        for (index, &coefficient) in ir.iter().enumerate() {
            running += coefficient;
            assert!(
                (output[block_size + index] - running).abs() < 1e-5,
                "step sample {index}: {} vs {running}",
                output[block_size + index]
            );
        }

        let dc_gain: f32 = ir.iter().sum();
        assert!((output[block_size + ir.len()] - dc_gain).abs() < 1e-5);
    }

    #[test]
    fn dc_gain_equals_the_sum_of_the_ir() {
        let ir = [0.25, 0.5, -0.125, 0.375];
        let expected: f32 = ir.iter().sum();
        let mut convolver = PartitionedConvolver::new(&ir, 32);

        for _ in 0..200 {
            convolver.process_sample(1.0);
        }
        let output = convolver.process_sample(1.0);
        assert!(
            (output - expected).abs() < 1e-4,
            "dc gain {output} vs {expected}"
        );
    }

    #[test]
    fn reset_clears_the_history_but_keeps_the_ir() {
        let ir = [0.5, -0.5, 0.25];
        let mut convolver = PartitionedConvolver::new(&ir, 32);

        for _ in 0..200 {
            convolver.process_sample(1.0);
        }
        convolver.reset();
        for _ in 0..200 {
            assert_eq!(convolver.process_sample(0.0), 0.0);
        }

        let mut output = Vec::new();
        output.push(convolver.process_sample(1.0));
        for _ in 0..64 {
            output.push(convolver.process_sample(0.0));
        }
        assert_close(
            &output[32..32 + ir.len()],
            &ir,
            1e-5,
            "after reset",
        );
    }

    #[test]
    fn set_ir_replaces_the_ir_and_rejects_a_length_change() {
        let mut convolver = PartitionedConvolver::new(&[1.0, 0.0, 0.0, 0.0], 32);
        assert!(convolver.set_ir(&[0.0, 1.0, 0.0, 0.0]).is_ok());

        let mut output = Vec::new();
        output.push(convolver.process_sample(1.0));
        for _ in 0..64 {
            output.push(convolver.process_sample(0.0));
        }
        assert!((output[32]).abs() < 1e-6);
        assert!((output[33] - 1.0).abs() < 1e-6);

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
    fn an_empty_ir_is_silent_but_keeps_the_latency() {
        let convolver = PartitionedConvolver::new(&[], 64);
        assert!(convolver.is_empty());
        assert_eq!(convolver.latency_samples(), 64);
        assert_eq!(convolver.partitions(), 1);

        let mut convolver = convolver;
        for _ in 0..1_000 {
            assert_eq!(convolver.process_sample(1.0), 0.0);
        }
    }

    #[test]
    fn non_multiple_ir_lengths_are_handled() {
        for ir_len in [1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129] {
            let ir: Vec<f32> = (0..ir_len)
                .map(|index| (index as f32 * 0.21).sin())
                .collect();
            let input: Vec<f32> = (0..(ir_len * 3 + 50))
                .map(|index| (index as f32 * 0.11).cos())
                .collect();

            let expected = naive_convolution(&input, &ir);
            let block_size = 32;
            let mut convolver = PartitionedConvolver::new(&ir, block_size);
            let actual = render(&mut convolver, &input);

            for index in 0..input.len() {
                let reference = if index >= block_size {
                    expected[index - block_size]
                } else {
                    0.0
                };
                assert!(
                    (actual[index] - reference).abs() < 2e-4,
                    "ir_len {ir_len}, sample {index}: {} vs {}",
                    actual[index],
                    reference
                );
            }
        }
    }

    #[test]
    fn block_and_sample_paths_agree() {
        let ir: Vec<f32> = (0..200).map(|index| (index as f32 * 0.13).sin()).collect();
        let input: Vec<f32> = (0..517).map(|index| (index as f32 * 0.05).cos()).collect();

        let mut samplewise = PartitionedConvolver::new(&ir, 64);
        let expected = render(&mut samplewise, &input);

        let mut blocked = PartitionedConvolver::new(&ir, 64);
        let mut actual = vec![0.0; input.len()];
        blocked.process_block(&input, &mut actual);

        assert_close(&actual, &expected, 1e-6, "block vs sample");
    }

    #[test]
    fn in_place_matches_separate_output() {
        let ir = [0.1, 0.2, 0.3, 0.4];
        let input: Vec<f32> = (0..128).map(|index| (index as f32 * 0.17).sin()).collect();

        let mut separate = PartitionedConvolver::new(&ir, 32);
        let mut expected = vec![0.0; input.len()];
        separate.process_block(&input, &mut expected);

        let mut in_place = PartitionedConvolver::new(&ir, 32);
        let mut actual = input.clone();
        in_place.process_in_place(&mut actual);

        assert_close(&actual, &expected, 1e-6, "in place");
    }

    #[test]
    fn extreme_but_finite_values_stay_finite() {
        let ir = [1.0e6, -1.0e6, 1.0e6, -1.0e6, 1.0e6];
        let mut convolver = PartitionedConvolver::new(&ir, 32);
        for index in 0..10_000 {
            let sample = if index % 2 == 0 { 1.0e6 } else { -1.0e6 };
            let output = convolver.process_sample(sample);
            assert!(output.is_finite(), "output became {output} at {index}");
        }
    }

    #[test]
    fn a_long_ir_remains_accurate() {
        let ir: Vec<f32> = (0..1_000)
            .map(|index| ((index * 37 % 251) as f32 / 251.0) - 0.5)
            .collect();
        let input: Vec<f32> = (0..1_500)
            .map(|index| ((index * 53 % 197) as f32 / 197.0) * 2.0 - 1.0)
            .collect();

        let expected = naive_convolution(&input, &ir);
        let block_size = 128;
        let mut convolver = PartitionedConvolver::new(&ir, block_size);
        let actual = render(&mut convolver, &input);

        let mut worst = 0.0f32;
        for index in 0..input.len() {
            let reference = if index >= block_size {
                expected[index - block_size]
            } else {
                0.0
            };
            worst = worst.max((actual[index] - reference).abs());
        }
        assert!(worst < 5e-4, "long IR drifted by {worst}");
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let ir = [0.5, -0.25, 0.125, -0.0625];
        let mut convolver = PartitionedConvolver::new(&ir, 32);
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
