//! Formant shifter: move the spectral envelope without moving the pitch.
//!
//! The frame is split into a smooth envelope and a whitened excitation. The excitation is left in
//! place, so the harmonics (and therefore the perceived pitch) do not move, while the envelope is
//! resampled by the formant ratio and multiplied back. A global gain keeps the frame energy close
//! to the input energy, so shifting formants does not change the level.
//!
//! `shift = 1.0` is a transparent reconstruction. Values above one move formants up (a smaller
//! vocal tract); values below one move them down (a larger vocal tract).
//!
//! # Allocation
//!
//! All buffers are allocated by the constructor; processing is allocation-free.

use super::spectral_envelope::SpectralEnvelope;
use super::stft_engine::{lerp, mirror_real_spectrum, StftEngine};
use crate::synthesis::spectral::fft::Complex;
use crate::synthesis::utils::{ParameterSmoother, Processor};

/// Smallest accepted formant ratio.
pub const MIN_FORMANT_SHIFT: f32 = 0.25;
/// Largest accepted formant ratio.
pub const MAX_FORMANT_SHIFT: f32 = 4.0;
/// Default analysis window in samples.
pub const DEFAULT_FORMANT_FFT_SIZE: usize = 1024;

/// Spectral-envelope shifter.
#[derive(Debug, Clone)]
pub struct FormantShifter {
    engine: StftEngine,
    sample_rate: f32,
    shift: ParameterSmoother,
    target_shift: f32,
    envelope: SpectralEnvelope,
    magnitude: Vec<f32>,
    phase: Vec<f32>,
    shifted_envelope: Vec<f32>,
}

impl Default for FormantShifter {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl FormantShifter {
    /// Build a formant shifter with the default 1024-sample analysis window.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_fft_size(sample_rate, DEFAULT_FORMANT_FFT_SIZE)
    }

    /// Build a formant shifter with an explicit analysis window.
    pub fn with_fft_size(sample_rate: f32, fft_size: usize) -> Self {
        let size = fft_size.clamp(64, 8192).next_power_of_two().min(8192);
        let engine = StftEngine::new(size, (size / 4).max(1));
        let bins = engine.size() / 2 + 1;
        let radius = (bins / 64).max(2);

        Self {
            engine,
            sample_rate,
            shift: ParameterSmoother::new(sample_rate, 20.0, 1.0),
            target_shift: 1.0,
            envelope: SpectralEnvelope::new(bins, radius),
            magnitude: vec![0.0; bins],
            phase: vec![0.0; bins],
            shifted_envelope: vec![1.0; bins],
        }
    }

    /// Set the formant ratio. Clamped to [`MIN_FORMANT_SHIFT`]..=[`MAX_FORMANT_SHIFT`].
    pub fn set_shift(&mut self, shift: f32) {
        self.target_shift = shift.clamp(MIN_FORMANT_SHIFT, MAX_FORMANT_SHIFT);
        self.shift.set_target(self.target_shift);
    }

    /// Set the formant shift in semitones.
    pub fn set_semitones(&mut self, semitones: f32) {
        let shift = 2.0f32.powf(semitones.clamp(-24.0, 24.0) / 12.0);
        self.set_shift(shift);
    }

    /// Configured formant ratio.
    #[inline(always)]
    pub fn shift(&self) -> f32 {
        self.target_shift
    }

    /// Current smoothed formant ratio.
    #[inline(always)]
    pub fn current_shift(&self) -> f32 {
        self.shift.current_value()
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

    /// Set the envelope smoothing half-width in bins.
    pub fn set_envelope_smoothing(&mut self, bins: usize) {
        self.envelope
            .set_radius(bins.clamp(1, self.envelope.bins() / 2));
    }

    /// Envelope smoothing half-width in bins.
    #[inline(always)]
    pub fn envelope_smoothing(&self) -> usize {
        self.envelope.radius()
    }

    /// Sample rate this shifter was built for.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Clear all history and snap the formant ratio to its target.
    pub fn reset(&mut self) {
        self.engine.reset();
        self.envelope.reset();
        self.magnitude.fill(0.0);
        self.phase.fill(0.0);
        self.shifted_envelope.fill(1.0);
        self.shift.reset(self.target_shift);
    }

    fn transform(&mut self, shift: f32) {
        let size = self.engine.size();
        let bins = size / 2 + 1;

        let (dc, nyquist) = {
            let spectrum = self.engine.spectrum();
            for bin in 0..bins {
                let value = spectrum[bin];
                self.magnitude[bin] = value.magnitude();
                self.phase[bin] = value.im.atan2(value.re);
            }
            (spectrum[0].re, spectrum[bins - 1].re)
        };

        self.envelope.compute(&self.magnitude[..bins]);

        let mut input_energy = 0.0;
        let mut shifted_energy = 0.0;
        {
            let envelope = self.envelope.envelope();
            for bin in 0..bins {
                let source = bin as f32 / shift;
                let value = if source >= (bins - 1) as f32 {
                    0.0
                } else {
                    let lower = source.floor() as usize;
                    let fraction = source - lower as f32;
                    lerp(envelope[lower], envelope[lower + 1], fraction)
                };
                self.shifted_envelope[bin] = value;
                input_energy += envelope[bin] * envelope[bin];
                shifted_energy += value * value;
            }
        }

        let gain = if shifted_energy > 1e-12 {
            (input_energy / shifted_energy).sqrt().clamp(0.25, 4.0)
        } else {
            1.0
        };

        let inverse = self.envelope.inverse();
        let frame_energy: f32 = self.magnitude[..bins]
            .iter()
            .map(|value| value * value)
            .sum();
        let spectrum = self.engine.spectrum_mut();

        spectrum[0] = Complex::new(dc, 0.0);
        spectrum[bins - 1] = Complex::new(
            if (shift - 1.0).abs() < 1e-6 {
                nyquist
            } else {
                0.0
            },
            0.0,
        );

        for bin in 1..bins - 1 {
            let excitation = self.magnitude[bin] * inverse[bin];
            let magnitude = excitation * self.shifted_envelope[bin] * gain;
            let phase = self.phase[bin];
            spectrum[bin] = Complex::new(magnitude * phase.cos(), magnitude * phase.sin());
        }

        let mut output_energy = 0.0;
        for value in spectrum.iter().take(bins) {
            output_energy += value.re * value.re + value.im * value.im;
        }
        if output_energy > 1e-12 && frame_energy > 1e-12 {
            let scale = (frame_energy / output_energy).sqrt().clamp(0.25, 4.0);
            for value in spectrum.iter_mut().take(bins) {
                value.re *= scale;
                value.im *= scale;
            }
        }

        mirror_real_spectrum(spectrum);
    }
}

impl Processor for FormantShifter {
    fn process_sample(&mut self, sample: f32) -> f32 {
        let sample = if sample.is_finite() { sample } else { 0.0 };
        let shift = self.shift.process_sample();
        let _ = self.engine.push_sample(sample);
        let hop = self.engine.hop();

        while self.engine.frame_ready() {
            if !self.engine.can_synthesize(hop) {
                break;
            }
            self.engine.analyze();
            self.transform(shift);
            let _ = self.engine.synthesize(hop);
        }

        let out = self.engine.pull_output().unwrap_or(0.0);
        if out.is_finite() { out } else { 0.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn process(shifter: &mut FormantShifter, input: &[f32]) -> Vec<f32> {
        input
            .iter()
            .map(|&sample| shifter.process_sample(sample))
            .collect()
    }

    fn harmonic_vowel(sample_rate: f32, length: usize, formant_hz: f32) -> Vec<f32> {
        let fundamental = 100.0;
        (0..length)
            .map(|index| {
                let time = index as f32 / sample_rate;
                let mut value = 0.0;
                for harmonic in 1..=40 {
                    let frequency = fundamental * harmonic as f32;
                    let distance = (frequency - formant_hz) / 300.0;
                    let weight = (-distance * distance).exp();
                    value += weight * (TAU * frequency * time).sin();
                }
                value * 0.1
            })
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

    fn spectral_centroid(signal: &[f32], sample_rate: f32, max_hz: f32) -> f32 {
        let mut weighted = 0.0;
        let mut total = 0.0;
        let mut frequency = 40.0;
        while frequency < max_hz {
            let magnitude = magnitude_at(signal, sample_rate, frequency);
            weighted += frequency * magnitude;
            total += magnitude;
            frequency += 40.0;
        }
        if total > 1e-9 {
            weighted / total
        } else {
            0.0
        }
    }

    #[test]
    fn silence_stays_silent() {
        let mut shifter = FormantShifter::new(48_000.0);
        shifter.set_shift(2.0);
        let output = process(&mut shifter, &[0.0; 4_096]);
        assert!(output.iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn dc_is_preserved() {
        let mut shifter = FormantShifter::new(48_000.0);
        shifter.set_shift(1.7);
        let output = process(&mut shifter, &[0.5; 16_384]);
        let start = shifter.latency_samples() + shifter.fft_size() + 8;
        for &sample in &output[start..] {
            assert!((sample - 0.5).abs() < 0.05, "dc drifted to {sample}");
        }
    }

    #[test]
    fn unity_shift_reconstructs_the_input() {
        let sample_rate = 48_000.0;
        let input = harmonic_vowel(sample_rate, 8_192, 800.0);
        let mut shifter = FormantShifter::new(sample_rate);
        let output = process(&mut shifter, &input);

        let latency = shifter.latency_samples();
        let skip = shifter.fft_size() - shifter.fft_size() / 4;
        let start = latency + skip;
        let compare = output.len().saturating_sub(start).min(input.len() - skip);
        assert!(compare > 4_000);
        let worst = (0..compare)
            .map(|index| (output[start + index] - input[skip + index]).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 5e-3, "unity formant shift drifted by {worst}");
    }

    #[test]
    fn shifting_up_raises_the_spectral_centroid() {
        let sample_rate = 48_000.0;
        let input = harmonic_vowel(sample_rate, 12_288, 800.0);

        let mut neutral = FormantShifter::new(sample_rate);
        let neutral_output = process(&mut neutral, &input);

        let mut upward = FormantShifter::new(sample_rate);
        upward.set_shift(2.0);
        let upward_output = process(&mut upward, &input);

        let neutral_tail = &neutral_output[neutral_output.len() / 2..];
        let upward_tail = &upward_output[upward_output.len() / 2..];
        let neutral_centroid = spectral_centroid(neutral_tail, sample_rate, 4_000.0);
        let upward_centroid = spectral_centroid(upward_tail, sample_rate, 4_000.0);

        assert!(
            upward_centroid > neutral_centroid * 1.2,
            "centroid did not rise: {upward_centroid} vs {neutral_centroid}"
        );
    }

    #[test]
    fn shifting_down_lowers_the_spectral_centroid() {
        let sample_rate = 48_000.0;
        let input = harmonic_vowel(sample_rate, 12_288, 800.0);

        let mut neutral = FormantShifter::new(sample_rate);
        let neutral_output = process(&mut neutral, &input);

        let mut downward = FormantShifter::new(sample_rate);
        downward.set_shift(0.5);
        let downward_output = process(&mut downward, &input);

        let neutral_tail = &neutral_output[neutral_output.len() / 2..];
        let downward_tail = &downward_output[downward_output.len() / 2..];
        let neutral_centroid = spectral_centroid(neutral_tail, sample_rate, 4_000.0);
        let downward_centroid = spectral_centroid(downward_tail, sample_rate, 4_000.0);

        assert!(
            downward_centroid < neutral_centroid * 0.85,
            "centroid did not fall: {downward_centroid} vs {neutral_centroid}"
        );
    }

    #[test]
    fn the_fundamental_is_not_moved() {
        let sample_rate = 48_000.0;
        let length = 12_288;
        let input: Vec<f32> = (0..length)
            .map(|index| {
                let time = index as f32 / sample_rate;
                (1..=20)
                    .map(|harmonic| {
                        (TAU * 100.0 * harmonic as f32 * time).sin() / harmonic as f32
                    })
                    .sum::<f32>()
                    * 0.2
            })
            .collect();

        let mut shifter = FormantShifter::new(sample_rate);
        shifter.set_shift(2.0);
        let output = process(&mut shifter, &input);
        let tail = &output[output.len() / 2..];

        let at_100 = magnitude_at(tail, sample_rate, 100.0);
        let at_200 = magnitude_at(tail, sample_rate, 200.0);
        assert!(
            at_100 > at_200 * 1.5,
            "the fundamental moved: 100 {at_100}, 200 {at_200}"
        );
    }

    #[test]
    fn extreme_shifts_stay_finite() {
        let sample_rate = 48_000.0;
        let input: Vec<f32> = (0..8_192)
            .map(|index| {
                let time = index as f32 / sample_rate;
                (TAU * 220.0 * time).sin() * 0.5
                    + (TAU * 1_700.0 * time).sin() * 0.3
                    + ((index as u32).wrapping_mul(2_654_435_761) as f32 * 1e-9).fract() * 0.2
            })
            .collect();

        for shift in [MIN_FORMANT_SHIFT, 0.37, 1.0, 2.71, MAX_FORMANT_SHIFT] {
            let mut shifter = FormantShifter::with_fft_size(sample_rate, 256);
            shifter.set_shift(shift);
            let output = process(&mut shifter, &input);
            assert!(
                output.iter().all(|sample| sample.is_finite()),
                "shift {shift} produced a non-finite sample"
            );
            let peak = output.iter().fold(0.0f32, |peak, sample| peak.max(sample.abs()));
            assert!(peak < 20.0, "shift {shift} ran away to {peak}");
        }
    }

    #[test]
    fn the_shift_is_clamped() {
        let mut shifter = FormantShifter::new(48_000.0);
        shifter.set_shift(0.001);
        assert_eq!(shifter.shift(), MIN_FORMANT_SHIFT);
        shifter.set_shift(100.0);
        assert_eq!(shifter.shift(), MAX_FORMANT_SHIFT);
    }

    #[test]
    fn reset_clears_the_tail() {
        let mut shifter = FormantShifter::new(48_000.0);
        shifter.set_shift(1.5);
        let _ = process(&mut shifter, &harmonic_vowel(48_000.0, 4_096, 800.0));
        shifter.reset();
        let output = process(&mut shifter, &[0.0; 2_048]);
        assert!(output.iter().all(|sample| *sample == 0.0));
        assert_eq!(shifter.shift(), 1.5);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut shifter = FormantShifter::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            assert!(shifter.process_sample(x).is_finite());
        }
    }
}
