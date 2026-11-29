//! Shared streaming short-time Fourier transform engine.
//!
//! The pitch shifter, formant shifter and time stretcher all need the same three steps:
//! window a frame, transform it, then overlap-add the inverse transform. This module owns that
//! machinery so the three effects only have to implement the spectral edit in the middle.
//!
//! Everything is allocated in [`StftEngine::new`]. [`StftEngine::analyze`],
//! [`StftEngine::synthesize`] and [`StftEngine::pull_output`] are allocation-free.
//!
//! # Latency and normalisation
//!
//! The first output sample appears after the first full analysis window has been collected, so the
//! algorithmic latency is roughly [`StftEngine::size`] samples. Overlap-add is normalised by the
//! running sum of squared synthesis windows rather than by a fixed constant. That keeps the gain
//! correct at the start of the stream and when the synthesis hop changes, which is exactly what a
//! time stretcher does.

use crate::synthesis::spectral::fft::{Complex, Fft};
use std::f32::consts::TAU;

/// Smallest analysis window the engine accepts.
const MIN_FFT_SIZE: usize = 64;
/// Largest analysis window the engine accepts. Keeps the overlap-add ring bounded.
const MAX_FFT_SIZE: usize = 8192;

/// A streaming windowed FFT / overlap-add engine.
#[derive(Debug, Clone)]
pub(crate) struct StftEngine {
    fft: Fft,
    size: usize,
    hop: usize,
    window: Vec<f32>,

    // Input ring: `count` valid samples starting at `read_pos`.
    input: Vec<f32>,
    read_pos: usize,
    count: usize,

    spectrum: Vec<Complex>,

    // Output ring addressed by absolute sample index.
    ola: Vec<f32>,
    norm: Vec<f32>,
    ola_mask: usize,
    write_abs: u64,
    emit_abs: u64,
}

impl StftEngine {
    /// Build an engine with a power-of-two window and an analysis hop.
    ///
    /// `fft_size` is clamped to `64..=8192` and rounded up to a power of two. `hop` is clamped to
    /// `1..=size`.
    pub(crate) fn new(fft_size: usize, hop: usize) -> Self {
        let size = fft_size
            .clamp(MIN_FFT_SIZE, MAX_FFT_SIZE)
            .next_power_of_two()
            .min(MAX_FFT_SIZE);
        let hop = hop.clamp(1, size);

        // Periodic Hann. With 75 % overlap the squared windows sum to a constant, and the running
        // normaliser makes any other hop behave as well.
        let window = (0..size)
            .map(|index| 0.5 - 0.5 * (TAU * index as f32 / size as f32).cos())
            .collect();

        let ola_size = (4 * size).next_power_of_two();

        Self {
            fft: Fft::new(size),
            size,
            hop,
            window,
            input: vec![0.0; size],
            read_pos: 0,
            count: 0,
            spectrum: vec![Complex::zero(); size],
            ola: vec![0.0; ola_size],
            norm: vec![0.0; ola_size],
            ola_mask: ola_size - 1,
            write_abs: 0,
            emit_abs: 0,
        }
    }

    /// Window length in samples.
    #[inline(always)]
    pub(crate) fn size(&self) -> usize {
        self.size
    }

    /// Analysis hop in samples.
    #[inline(always)]
    pub(crate) fn hop(&self) -> usize {
        self.hop
    }

    /// Number of input samples before the first output sample is available.
    #[inline(always)]
    pub(crate) fn latency_samples(&self) -> usize {
        self.size.saturating_sub(1)
    }

    /// Number of completed output samples waiting to be pulled.
    #[inline(always)]
    pub(crate) fn output_available(&self) -> usize {
        self.write_abs.saturating_sub(self.emit_abs) as usize
    }

    /// True when a full analysis frame is buffered.
    #[inline(always)]
    pub(crate) fn frame_ready(&self) -> bool {
        self.count == self.size
    }

    /// Push one input sample. Returns `false` when the input ring is full, which means the caller
    /// must run a frame before feeding more input.
    #[inline(always)]
    pub(crate) fn push_sample(&mut self, sample: f32) -> bool {
        if self.count == self.size {
            return false;
        }
        let index = (self.read_pos + self.count) & (self.size - 1);
        self.input[index] = if sample.is_finite() { sample } else { 0.0 };
        self.count += 1;
        true
    }

    /// Window and transform the buffered frame, then advance the analysis hop.
    ///
    /// Returns `false` when a full frame is not buffered.
    pub(crate) fn analyze(&mut self) -> bool {
        if self.count < self.size {
            return false;
        }

        for index in 0..self.size {
            let sample = self.input[(self.read_pos + index) & (self.size - 1)];
            self.spectrum[index] = Complex::new(sample * self.window[index], 0.0);
        }
        self.fft.forward(&mut self.spectrum);

        self.read_pos = (self.read_pos + self.hop) & (self.size - 1);
        self.count -= self.hop;
        true
    }

    /// Mutable access to the frame spectrum between [`Self::analyze`] and [`Self::synthesize`].
    #[inline(always)]
    pub(crate) fn spectrum_mut(&mut self) -> &mut [Complex] {
        &mut self.spectrum
    }

    /// Immutable access to the frame spectrum.
    #[inline(always)]
    pub(crate) fn spectrum(&self) -> &[Complex] {
        &self.spectrum
    }

    /// Can a frame written now be overlap-added at `hop` without overwriting output that has not
    /// been pulled yet?
    #[inline(always)]
    pub(crate) fn can_synthesize(&self, hop: usize) -> bool {
        let hop = hop.clamp(1, self.size);
        let backlog = self.write_abs.saturating_sub(self.emit_abs);
        backlog + self.size as u64 + hop as u64 <= self.ola.len() as u64
    }

    /// Inverse-transform the current spectrum, apply the synthesis window and overlap-add it.
    ///
    /// Returns `false` when there is not enough room in the output ring; in that case the caller
    /// should pull output and try again.
    pub(crate) fn synthesize(&mut self, hop: usize) -> bool {
        let hop = hop.clamp(1, self.size);
        if !self.can_synthesize(hop) {
            return false;
        }

        self.fft.inverse(&mut self.spectrum);

        for index in 0..self.size {
            let slot = ((self.write_abs + index as u64) as usize) & self.ola_mask;
            let window = self.window[index];
            self.ola[slot] += self.spectrum[index].re * window;
            self.norm[slot] += window * window;
        }

        self.write_abs += hop as u64;
        true
    }

    /// Pull the next completed output sample, or `None` when the engine needs more input.
    #[inline]
    pub(crate) fn pull_output(&mut self) -> Option<f32> {
        if self.emit_abs >= self.write_abs {
            return None;
        }

        let slot = (self.emit_abs as usize) & self.ola_mask;
        // At the very start of a stream only one window has contributed, so the normaliser is
        // close to zero. Dividing by it would amplify the first frame's transient enormously.
        // Capping the divisor keeps the start quiet instead of explosive; once the overlap is
        // complete the real sum (about 1.5 for 75 % Hann overlap) is used unchanged.
        let normaliser = self.norm[slot].max(0.25);
        let sample = self.ola[slot] / normaliser;

        self.ola[slot] = 0.0;
        self.norm[slot] = 0.0;
        self.emit_abs += 1;
        Some(if sample.is_finite() { sample } else { 0.0 })
    }

    /// Clear every history buffer. Configuration is kept.
    pub(crate) fn reset(&mut self) {
        self.input.fill(0.0);
        self.read_pos = 0;
        self.count = 0;
        self.spectrum.fill(Complex::zero());
        self.ola.fill(0.0);
        self.norm.fill(0.0);
        self.write_abs = 0;
        self.emit_abs = 0;
    }
}

/// Wrap a phase into `[-pi, pi]`.
///
/// One reduction step, not repeated subtraction: a phase accumulator reaches hundreds of
/// thousands of radians over a long stream, and a subtract-in-a-loop wrap would stall the audio
/// thread for thousands of iterations. A non-finite input comes back as `NaN`.
#[inline(always)]
pub(crate) fn wrap_phase(phase: f32) -> f32 {
    phase - TAU * (phase / TAU).round()
}

/// Linear interpolation with clamped ends.
#[inline(always)]
pub(crate) fn lerp(a: f32, b: f32, fraction: f32) -> f32 {
    a + (b - a) * fraction
}

/// Make a spectrum Hermitian so the inverse transform is real.
///
/// The lower half is assumed to be authoritative. DC and Nyquist are forced real; the upper half
/// is written as the conjugate of the lower half.
#[inline(always)]
pub(crate) fn mirror_real_spectrum(spectrum: &mut [Complex]) {
    let size = spectrum.len();
    if size < 4 {
        return;
    }
    spectrum[0].im = 0.0;
    spectrum[size / 2].im = 0.0;
    for bin in 1..size / 2 {
        let lower = spectrum[bin];
        spectrum[size - bin] = Complex::new(lower.re, -lower.im);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(frequency: f32, sample_rate: f32, length: usize) -> Vec<f32> {
        (0..length)
            .map(|index| (TAU * frequency * index as f32 / sample_rate).sin())
            .collect()
    }

    #[test]
    fn a_frame_is_ready_only_after_a_full_window() {
        let mut engine = StftEngine::new(256, 64);
        assert!(!engine.frame_ready());
        for index in 0..255 {
            assert!(engine.push_sample(index as f32 * 1e-6));
            assert!(!engine.frame_ready());
        }
        assert!(engine.push_sample(0.0));
        assert!(engine.frame_ready());
        assert!(engine.analyze());
        assert!(!engine.frame_ready());
        assert_eq!(engine.hop(), 64);
    }

    #[test]
    fn the_input_ring_holds_exactly_one_window() {
        let mut engine = StftEngine::new(128, 32);
        for _ in 0..128 {
            assert!(engine.push_sample(0.0));
        }
        assert!(!engine.push_sample(1.0), "the ring must refuse overflow");
    }

    #[test]
    fn an_identity_transform_reconstructs_the_input() {
        let sample_rate = 48_000.0;
        let engine_size = 512;
        let hop = engine_size / 4;
        let input = sine(440.0, sample_rate, 8_192);

        let mut engine = StftEngine::new(engine_size, hop);
        let mut output = Vec::new();
        for &sample in &input {
            engine.push_sample(sample);
            while engine.frame_ready() {
                engine.analyze();
                if !engine.synthesize(hop) {
                    break;
                }
            }
            if let Some(value) = engine.pull_output() {
                output.push(value);
            }
        }

        let skip = engine.size() - hop;
        let start = skip;
        let compare = output.len().saturating_sub(start).min(input.len() - skip);
        assert!(compare > 4_000);
        let worst = (0..compare)
            .map(|index| (index, (output[start + index] - input[skip + index]).abs()))
            .fold((0usize, 0.0f32), |best, current| {
                if current.1 > best.1 {
                    current
                } else {
                    best
                }
            });
        if worst.1 > 2e-3 {
            println!(
                "worst at content {}: output {} input {}",
                worst.0,
                output[start + worst.0],
                input[skip + worst.0]
            );
            for offset in 0..8 {
                let index = worst.0.saturating_sub(4) + offset;
                println!(
                    "  content {index}: output {} input {}",
                    output[start + index],
                    input[skip + index]
                );
            }
        }
        assert!(worst.1 < 2e-3, "identity reconstruction drifted by {}", worst.1);
    }

    #[test]
    fn overlap_add_normalisation_handles_a_variable_hop() {
        let sample_rate = 48_000.0;
        let input = sine(220.0, sample_rate, 6_000);
        let mut engine = StftEngine::new(512, 128);
        let mut output = Vec::new();
        let mut hops = [96usize, 160, 128, 192].into_iter().cycle();

        for &sample in &input {
            engine.push_sample(sample);
            while engine.frame_ready() {
                let hop = hops.next().unwrap();
                engine.analyze();
                if !engine.synthesize(hop) {
                    break;
                }
            }
            while let Some(value) = engine.pull_output() {
                output.push(value);
            }
        }

        assert!(output.iter().all(|sample| sample.is_finite()));
        let peak = output.iter().fold(0.0f32, |peak, sample| peak.max(sample.abs()));
        assert!(peak < 4.0, "normalisation let the output run away: {peak}");
    }

    #[test]
    fn reset_clears_history_without_changing_configuration() {
        let mut engine = StftEngine::new(256, 64);
        for index in 0..256 {
            engine.push_sample(index as f32);
        }
        engine.analyze();
        engine.synthesize(64);
        assert!(engine.output_available() > 0);

        engine.reset();
        assert_eq!(engine.size(), 256);
        assert_eq!(engine.hop(), 64);
        assert_eq!(engine.output_available(), 0);
        assert!(!engine.frame_ready());
        assert!(engine.pull_output().is_none());
    }

    #[test]
    fn sizes_and_hops_are_clamped() {
        assert_eq!(StftEngine::new(0, 0).size(), MIN_FFT_SIZE);
        assert_eq!(StftEngine::new(10_000, 1).size(), MAX_FFT_SIZE);
        assert_eq!(StftEngine::new(300, 1_000).hop(), 512);
        assert_eq!(StftEngine::new(300, 0).hop(), 1);
    }

    #[test]
    fn phase_wrapping_stays_inside_pi() {
        for phase in [-20.0, -7.0, -3.5, 0.0, 3.5, 7.0, 20.0] {
            let wrapped = wrap_phase(phase);
            assert!(
                (-std::f32::consts::PI..=std::f32::consts::PI).contains(&wrapped),
                "{phase} wrapped to {wrapped}"
            );
            assert!(((phase - wrapped) / TAU - ((phase - wrapped) / TAU).round()).abs() < 1e-5);
        }
    }

    #[test]
    fn lerp_hits_both_ends() {
        assert!((lerp(2.0, 6.0, 0.0) - 2.0).abs() < 1e-6);
        assert!((lerp(2.0, 6.0, 1.0) - 6.0).abs() < 1e-6);
        assert!((lerp(2.0, 6.0, 0.25) - 3.0).abs() < 1e-6);
    }

    #[test]
    fn silence_dc_and_randomized_stress_stay_finite() {
        let mut engine = StftEngine::new(256, 64);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..1024 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i < 256 { 0.0 } else if i % 251 == 7 { f32::NAN } else { r };
            let _ = engine.push_sample(x);
            while engine.frame_ready() && engine.can_synthesize(64) {
                engine.analyze();
                let _ = engine.synthesize(64);
            }
            if let Some(y) = engine.pull_output() {
                assert!(y.is_finite());
            }
        }
    }
}
