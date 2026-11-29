//! Phase-vocoder time stretcher.
//!
//! Time stretching changes duration without changing pitch. The analysis hop stays fixed at a
//! quarter of the window while the synthesis hop is scaled by the stretch factor. Each bin's phase
//! is advanced at its measured instantaneous frequency over the *synthesis* hop, so partials stay
//! coherent and the pitch is unchanged.
//!
//! # Block API
//!
//! A time stretcher changes the number of samples, so it cannot honestly implement the
//! one-in-one-out [`Processor`](crate::synthesis::utils::Processor) trait. Feed it a block and it
//! returns how much input it consumed
//! and how much output it produced:
//!
//! ```
//! use o3dsp::synthesis::effects::time_stretcher::TimeStretcher;
//!
//! let mut stretcher = TimeStretcher::new(48_000.0);
//! stretcher.set_stretch(2.0);
//! let input = vec![0.0f32; 4_096];
//! let mut output = vec![0.0f32; 9_216];
//! let result = stretcher.process_block(&input, &mut output);
//! assert_eq!(result.consumed, input.len());
//! assert!(result.produced > 5_000);
//! ```
//!
//! If the output slice is too small, the call stops early and reports the partial counts; call it
//! again with the remaining input. Nothing is allocated by [`TimeStretcher::process_block`].

use super::stft_engine::{mirror_real_spectrum, wrap_phase, StftEngine};
use crate::synthesis::spectral::fft::Complex;
use crate::synthesis::utils::ParameterSmoother;
use std::f32::consts::TAU;

/// Smallest accepted stretch factor.
pub const MIN_STRETCH: f32 = 0.25;
/// Largest accepted stretch factor.
pub const MAX_STRETCH: f32 = 4.0;
/// Default analysis window in samples.
pub const DEFAULT_STRETCH_FFT_SIZE: usize = 1024;

/// Result of one [`TimeStretcher::process_block`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StretchBlock {
    /// Input samples consumed.
    pub consumed: usize,
    /// Output samples written.
    pub produced: usize,
}

/// Phase-vocoder time stretcher.
#[derive(Debug, Clone)]
pub struct TimeStretcher {
    engine: StftEngine,
    sample_rate: f32,
    stretch: ParameterSmoother,
    target_stretch: f32,
    current_stretch: f32,
    hop_accumulator: f32,

    previous_phase: Vec<f32>,
    synthesis_phase: Vec<f32>,
    phase: Vec<f32>,
    magnitude: Vec<f32>,
    instantaneous_frequency: Vec<f32>,
    first_frame: bool,
}

impl Default for TimeStretcher {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl TimeStretcher {
    /// Build a time stretcher with the default 1024-sample analysis window.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_fft_size(sample_rate, DEFAULT_STRETCH_FFT_SIZE)
    }

    /// Build a time stretcher with an explicit analysis window.
    pub fn with_fft_size(sample_rate: f32, fft_size: usize) -> Self {
        let size = fft_size.clamp(64, 8192).next_power_of_two().min(8192);
        let engine = StftEngine::new(size, (size / 4).max(1));
        let bins = engine.size() / 2 + 1;

        Self {
            engine,
            sample_rate,
            stretch: ParameterSmoother::new(sample_rate, 30.0, 1.0),
            target_stretch: 1.0,
            current_stretch: 1.0,
            hop_accumulator: 0.0,
            previous_phase: vec![0.0; bins],
            synthesis_phase: vec![0.0; bins],
            phase: vec![0.0; bins],
            magnitude: vec![0.0; bins],
            instantaneous_frequency: vec![0.0; bins],
            first_frame: true,
        }
    }

    /// Set the stretch factor. `2.0` doubles the duration, `0.5` halves it.
    ///
    /// Clamped to [`MIN_STRETCH`]..=[`MAX_STRETCH`] and smoothed over roughly 30 ms.
    pub fn set_stretch(&mut self, stretch: f32) {
        self.target_stretch = stretch.clamp(MIN_STRETCH, MAX_STRETCH);
        self.stretch.set_target(self.target_stretch);
    }

    /// Configured stretch factor.
    #[inline(always)]
    pub fn stretch(&self) -> f32 {
        self.target_stretch
    }

    /// Current smoothed stretch factor.
    #[inline(always)]
    pub fn current_stretch(&self) -> f32 {
        self.current_stretch
    }

    /// Analysis window in samples.
    #[inline(always)]
    pub fn fft_size(&self) -> usize {
        self.engine.size()
    }

    /// Algorithmic latency in samples.
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        self.engine.latency_samples()
    }

    /// Number of completed output samples waiting to be drained.
    #[inline(always)]
    pub fn output_available(&self) -> usize {
        self.engine.output_available()
    }

    /// Sample rate this stretcher was built for.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Clear all history and snap the stretch factor to its target.
    pub fn reset(&mut self) {
        self.engine.reset();
        self.previous_phase.fill(0.0);
        self.synthesis_phase.fill(0.0);
        self.phase.fill(0.0);
        self.magnitude.fill(0.0);
        self.instantaneous_frequency.fill(0.0);
        self.first_frame = true;
        self.hop_accumulator = 0.0;
        self.current_stretch = self.target_stretch;
        self.stretch.reset(self.target_stretch);
    }

    /// Process a block, writing stretched samples into `output`.
    ///
    /// The call stops when either the input or the output is exhausted. Check
    /// [`StretchBlock::consumed`] to find out where to resume. The output slice should normally
    /// hold at least `ceil(input.len() * stretch) + fft_size` samples to consume the whole block.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) -> StretchBlock {
        let mut consumed = 0;
        let mut produced = self.drain(output, 0);

        while consumed < input.len() && produced < output.len() {
            let stretch = self.stretch.process_sample();
            self.current_stretch = stretch;

            let raw = input[consumed];
            let sample = if raw.is_finite() { raw } else { 0.0 };
            if !self.engine.push_sample(sample) {
                self.process_frames();
                if !self.engine.push_sample(sample) {
                    break;
                }
            }
            consumed += 1;

            self.process_frames();
            produced += self.drain(output, produced);
        }

        self.process_frames();
        produced += self.drain(output, produced);

        StretchBlock { consumed, produced }
    }

    /// Process one input sample and return the output samples that became available.
    ///
    /// The callback is called for every complete output sample. This is the streaming form of
    /// [`Self::process_block`] for hosts that already own an output ring.
    pub fn push_sample(&mut self, sample: f32, mut emit: impl FnMut(f32)) {
        let sample = if sample.is_finite() { sample } else { 0.0 };
        let stretch = self.stretch.process_sample();
        self.current_stretch = stretch;

        if !self.engine.push_sample(sample) {
            self.process_frames();
            let _ = self.engine.push_sample(sample);
        }
        self.process_frames();
        while let Some(value) = self.engine.pull_output() {
            emit(if value.is_finite() { value } else { 0.0 });
        }
    }

    fn drain(&mut self, output: &mut [f32], start: usize) -> usize {
        let mut written = 0;
        while start + written < output.len() {
            match self.engine.pull_output() {
                Some(sample) => {
                    output[start + written] = if sample.is_finite() { sample } else { 0.0 };
                    written += 1;
                }
                None => break,
            }
        }
        written
    }

    fn process_frames(&mut self) {
        let analysis_hop = self.engine.hop();

        while self.engine.frame_ready() {
            let desired = self.hop_accumulator + analysis_hop as f32 * self.current_stretch;
            let hop = desired.round().max(1.0) as usize;
            let hop = hop.clamp(1, self.engine.size());

            if !self.engine.can_synthesize(hop) {
                break;
            }

            self.hop_accumulator = desired - hop as f32;
            self.engine.analyze();
            self.transform(hop);
            let _ = self.engine.synthesize(hop);
        }
    }

    fn transform(&mut self, hop: usize) {
        let size = self.engine.size();
        let bins = size / 2 + 1;
        let analysis_hop = self.engine.hop() as f32;
        let synthesis_hop = hop as f32;

        let (dc, nyquist) = {
            let spectrum = self.engine.spectrum();
            for bin in 0..bins {
                let value = spectrum[bin];
                let magnitude = value.magnitude();
                let phase = value.im.atan2(value.re);
                self.magnitude[bin] = magnitude;
                self.phase[bin] = phase;

                let expected = TAU * bin as f32 * analysis_hop / size as f32;
                let delta = wrap_phase(phase - self.previous_phase[bin] - expected);
                self.instantaneous_frequency[bin] = if bin == 0 || bin == bins - 1 {
                    0.0
                } else {
                    TAU * bin as f32 / size as f32 + delta / analysis_hop
                };
                self.previous_phase[bin] = phase;
            }
            (spectrum[0].re, spectrum[bins - 1].re)
        };

        let first = self.first_frame;
        let identity_hop = hop == self.engine.hop();
        let spectrum = self.engine.spectrum_mut();

        spectrum[0] = Complex::new(dc, 0.0);
        spectrum[bins - 1] = Complex::new(nyquist, 0.0);

        for bin in 1..bins - 1 {
            let phase = if first || identity_hop {
                // Identity frames emit the analysis phase itself, so the accumulator is re-synced to
                // what was actually written. Otherwise the first stretched frame after an identity
                // stretch would resume from a stale phase and jump.
                self.synthesis_phase[bin] = self.phase[bin];
                self.phase[bin]
            } else {
                // Kept inside one period: only `sin`/`cos` of it are used, and an accumulator left
                // to grow loses f32 resolution after a few minutes of audio.
                let advanced = wrap_phase(
                    self.synthesis_phase[bin] + self.instantaneous_frequency[bin] * synthesis_hop,
                );
                self.synthesis_phase[bin] = advanced;
                advanced
            };

            let magnitude = self.magnitude[bin];
            spectrum[bin] = Complex::new(magnitude * phase.cos(), magnitude * phase.sin());
        }

        self.first_frame = false;
        mirror_real_spectrum(spectrum);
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

    fn magnitude_at(signal: &[f32], sample_rate: f32, frequency: f32) -> f32 {
        let length = signal.len();
        let mut real = 0.0;
        let mut imaginary = 0.0;
        for (index, &sample) in signal.iter().enumerate() {
            let window = 0.5 - 0.5 * (TAU * index as f32 / length as f32).cos();
            let angle = TAU * frequency * index as f32 / sample_rate;
            real += sample * window * angle.cos();
            imaginary -= sample * window * angle.sin();
        }
        (real * real + imaginary * imaginary).sqrt()
    }

    fn run(stretcher: &mut TimeStretcher, input: &[f32], capacity: usize) -> Vec<f32> {
        let mut output = vec![0.0; capacity];
        let result = stretcher.process_block(input, &mut output);
        output.truncate(result.produced);
        output
    }

    #[test]
    fn silence_stays_silent() {
        let mut stretcher = TimeStretcher::new(48_000.0);
        stretcher.set_stretch(2.0);
        let output = run(&mut stretcher, &[0.0; 4_096], 12_000);
        assert!(output.iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn doubling_the_stretch_doubles_the_length() {
        let sample_rate = 48_000.0;
        let input = sine(440.0, sample_rate, 8_192);
        let mut stretcher = TimeStretcher::new(sample_rate);
        stretcher.set_stretch(2.0);
        let output = run(&mut stretcher, &input, 24_000);

        let expected = input.len() * 2;
        assert!(
            (output.len() as f32 - expected as f32).abs() < expected as f32 * 0.15,
            "expected about {expected} samples, produced {}",
            output.len()
        );
    }

    #[test]
    fn halving_the_stretch_halves_the_length() {
        let sample_rate = 48_000.0;
        let input = sine(440.0, sample_rate, 8_192);
        let mut stretcher = TimeStretcher::new(sample_rate);
        stretcher.set_stretch(0.5);
        let output = run(&mut stretcher, &input, 12_000);

        let expected = input.len() / 2;
        assert!(
            (output.len() as f32 - expected as f32).abs() < expected as f32 * 0.15,
            "expected about {expected} samples, produced {}",
            output.len()
        );
    }

    #[test]
    fn stretching_does_not_move_the_pitch() {
        let sample_rate = 48_000.0;
        let input = sine(440.0, sample_rate, 12_288);
        let mut stretcher = TimeStretcher::new(sample_rate);
        stretcher.set_stretch(2.0);
        let output = run(&mut stretcher, &input, 32_000);
        let tail = &output[output.len() / 2..];

        let at_440 = magnitude_at(tail, sample_rate, 440.0);
        let at_220 = magnitude_at(tail, sample_rate, 220.0);
        let at_880 = magnitude_at(tail, sample_rate, 880.0);
        assert!(
            at_440 > at_220 * 4.0 && at_440 > at_880 * 4.0,
            "pitch moved: 220 {at_220}, 440 {at_440}, 880 {at_880}"
        );
    }

    #[test]
    fn unity_stretch_reconstructs_the_input() {
        let sample_rate = 48_000.0;
        let input = sine(330.0, sample_rate, 8_192);
        let mut stretcher = TimeStretcher::new(sample_rate);
        let output = run(&mut stretcher, &input, 12_000);

        let skip = stretcher.fft_size() - stretcher.fft_size() / 4;
        let start = skip;
        let compare = output.len().saturating_sub(start).min(input.len() - skip);
        assert!(compare > 4_000);
        let worst = (0..compare)
            .map(|index| (output[start + index] - input[skip + index]).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 5e-3, "unity stretch drifted by {worst}");
    }

    #[test]
    fn extreme_stretches_stay_finite() {
        let sample_rate = 48_000.0;
        let input: Vec<f32> = (0..8_192)
            .map(|index| {
                let time = index as f32 / sample_rate;
                (TAU * 220.0 * time).sin() * 0.5
                    + (TAU * 1_700.0 * time).sin() * 0.3
                    + ((index as u32).wrapping_mul(2_654_435_761) as f32 * 1e-9).fract() * 0.2
            })
            .collect();

        for stretch in [MIN_STRETCH, 0.37, 1.0, 2.71, MAX_STRETCH] {
            let mut stretcher = TimeStretcher::with_fft_size(sample_rate, 256);
            stretcher.set_stretch(stretch);
            let output = run(&mut stretcher, &input, 64_000);
            assert!(
                output.iter().all(|sample| sample.is_finite()),
                "stretch {stretch} produced a non-finite sample"
            );
            let peak = output.iter().fold(0.0f32, |peak, sample| peak.max(sample.abs()));
            assert!(peak < 20.0, "stretch {stretch} ran away to {peak}");
        }
    }

    #[test]
    fn the_block_api_reports_partial_progress() {
        let sample_rate = 48_000.0;
        let input = sine(440.0, sample_rate, 4_096);
        let mut stretcher = TimeStretcher::new(sample_rate);
        stretcher.set_stretch(2.0);

        let mut output = vec![0.0; 64];
        let mut consumed = 0;
        let mut produced = 0;
        for _ in 0..2_000 {
            let result = stretcher.process_block(&input[consumed..], &mut output);
            consumed += result.consumed;
            produced += result.produced;
            if consumed == input.len() {
                break;
            }
        }

        assert_eq!(consumed, input.len(), "the block API stopped consuming");
        assert!(produced > 4_000, "only produced {produced} samples");
    }

    #[test]
    fn the_stretch_factor_is_clamped() {
        let mut stretcher = TimeStretcher::new(48_000.0);
        stretcher.set_stretch(0.001);
        assert_eq!(stretcher.stretch(), MIN_STRETCH);
        stretcher.set_stretch(100.0);
        assert_eq!(stretcher.stretch(), MAX_STRETCH);
    }

    #[test]
    fn reset_clears_history_and_keeps_the_factor() {
        let mut stretcher = TimeStretcher::new(48_000.0);
        stretcher.set_stretch(1.75);
        let _ = run(&mut stretcher, &sine(440.0, 48_000.0, 4_096), 12_000);
        stretcher.reset();
        assert_eq!(stretcher.stretch(), 1.75);
        let output = run(&mut stretcher, &[0.0; 2_048], 8_000);
        assert!(output.iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn the_synthesis_phase_accumulator_stays_bounded() {
        // The accumulated output phase is only ever used through `sin`/`cos`, so it must be kept
        // inside one period. Left to grow it passes the point where an f32 can resolve a fraction
        // of a radian within a few minutes of audio, and the stretched signal turns to phase noise.
        let sample_rate = 48_000.0;
        let input = sine(440.0, sample_rate, 48_000);
        let mut stretcher = TimeStretcher::new(sample_rate);
        stretcher.set_stretch(2.0);
        let _ = run(&mut stretcher, &input, 110_000);

        let worst = stretcher
            .synthesis_phase
            .iter()
            .fold(0.0f32, |worst, phase| worst.max(phase.abs()));
        assert!(
            worst < 4.0 * std::f32::consts::PI,
            "synthesis phase reached {worst} rad; it must stay inside one period"
        );
    }
}
