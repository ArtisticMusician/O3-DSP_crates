//! Phase-vocoder pitch shifter with optional formant preservation.
//!
//! # How it works
//!
//! The input is analysed in overlapping Hann-windowed frames. For every frame the instantaneous
//! frequency of each bin is measured from the phase advance between frames, the magnitude spectrum
//! is stretched or compressed around DC by the pitch ratio, and the output phase is advanced at
//! the shifted frequency. Overlap-add then reconstructs a signal with the same duration and a new
//! pitch.
//!
//! With formant preservation enabled, the frame is split into a smooth spectral envelope and a
//! whitened excitation. Only the excitation is shifted; the original envelope is reapplied to the
//! result. That keeps vowels sounding like vowels instead of chipmunks.
//!
//! # Latency
//!
//! One analysis window. The default 1024-sample window is about 21 ms at 48 kHz. Use
//! [`PitchShifter::with_fft_size`] to trade latency for frequency resolution.
//!
//! # Allocation
//!
//! Everything is allocated by the constructor. [`Processor::process_sample`] and
//! [`Processor::process_block`] never touch the heap.

use super::spectral_envelope::SpectralEnvelope;
use super::stft_engine::{lerp, mirror_real_spectrum, wrap_phase, StftEngine};
use crate::synthesis::spectral::fft::Complex;
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::TAU;

/// Smallest accepted pitch ratio (two octaves down).
pub const MIN_PITCH_RATIO: f32 = 0.25;
/// Largest accepted pitch ratio (two octaves up).
pub const MAX_PITCH_RATIO: f32 = 4.0;
/// Default analysis window in samples.
pub const DEFAULT_PITCH_FFT_SIZE: usize = 1024;

/// Phase-vocoder pitch shifter.
#[derive(Debug, Clone)]
pub struct PitchShifter {
    engine: StftEngine,
    sample_rate: f32,
    ratio: ParameterSmoother,
    target_ratio: f32,
    formant_preservation: bool,

    envelope: SpectralEnvelope,
    previous_phase: Vec<f32>,
    synthesis_phase: Vec<f32>,
    phase: Vec<f32>,
    magnitude: Vec<f32>,
    excitation: Vec<f32>,
    instantaneous_frequency: Vec<f32>,
    first_frame: bool,
}

impl Default for PitchShifter {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl PitchShifter {
    /// Build a pitch shifter with the default 1024-sample analysis window.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_fft_size(sample_rate, DEFAULT_PITCH_FFT_SIZE)
    }

    /// Build a pitch shifter with an explicit analysis window.
    ///
    /// `fft_size` is rounded up to a power of two and clamped to `64..=8192`. The hop is always a
    /// quarter of the window, so the overlap is 75 %.
    pub fn with_fft_size(sample_rate: f32, fft_size: usize) -> Self {
        let size = fft_size.clamp(64, 8192).next_power_of_two().min(8192);
        let engine = StftEngine::new(size, (size / 4).max(1));
        let bins = engine.size() / 2 + 1;
        let radius = (bins / 64).max(2);

        Self {
            engine,
            sample_rate,
            ratio: ParameterSmoother::new(sample_rate, 20.0, 1.0),
            target_ratio: 1.0,
            formant_preservation: false,
            envelope: SpectralEnvelope::new(bins, radius),
            previous_phase: vec![0.0; bins],
            synthesis_phase: vec![0.0; bins],
            phase: vec![0.0; bins],
            magnitude: vec![0.0; bins],
            excitation: vec![0.0; bins],
            instantaneous_frequency: vec![0.0; bins],
            first_frame: true,
        }
    }

    /// Set the pitch ratio. Clamped to [`MIN_PITCH_RATIO`]..=[`MAX_PITCH_RATIO`].
    ///
    /// The change is smoothed over roughly 20 ms so a moving control does not click.
    pub fn set_ratio(&mut self, ratio: f32) {
        self.target_ratio = ratio.clamp(MIN_PITCH_RATIO, MAX_PITCH_RATIO);
        self.ratio.set_target(self.target_ratio);
    }

    /// Set the pitch shift in semitones. Clamped to the ratio range.
    pub fn set_semitones(&mut self, semitones: f32) {
        let ratio = 2.0f32.powf(semitones.clamp(-24.0, 24.0) / 12.0);
        self.set_ratio(ratio);
    }

    /// Configured pitch ratio (the smoother's target).
    #[inline(always)]
    pub fn ratio(&self) -> f32 {
        self.target_ratio
    }

    /// Current smoothed pitch ratio.
    #[inline(always)]
    pub fn current_ratio(&self) -> f32 {
        self.ratio.current_value()
    }

    /// Enable or disable formant preservation.
    pub fn set_formant_preservation(&mut self, enabled: bool) {
        self.formant_preservation = enabled;
    }

    /// Whether formant preservation is enabled.
    #[inline(always)]
    pub fn formant_preservation(&self) -> bool {
        self.formant_preservation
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

    /// Clear all history and snap the pitch ratio to its target.
    pub fn reset(&mut self) {
        self.engine.reset();
        self.previous_phase.fill(0.0);
        self.synthesis_phase.fill(0.0);
        self.phase.fill(0.0);
        self.magnitude.fill(0.0);
        self.excitation.fill(0.0);
        self.instantaneous_frequency.fill(0.0);
        self.envelope.reset();
        self.first_frame = true;
        self.ratio.reset(self.target_ratio);
    }

    fn transform(&mut self, ratio: f32) {
        let size = self.engine.size();
        let bins = size / 2 + 1;
        let hop = self.engine.hop() as f32;

        // Measure magnitude, phase and instantaneous frequency of the analysis frame.
        {
            let spectrum = self.engine.spectrum();
            for bin in 0..bins {
                let value = spectrum[bin];
                let magnitude = value.magnitude();
                let phase = value.im.atan2(value.re);
                self.magnitude[bin] = magnitude;
                self.phase[bin] = phase;

                let expected = TAU * bin as f32 * hop / size as f32;
                let delta = wrap_phase(phase - self.previous_phase[bin] - expected);
                self.instantaneous_frequency[bin] = if bin == 0 || bin == bins - 1 {
                    0.0
                } else {
                    TAU * bin as f32 / size as f32 + delta / hop
                };
                self.previous_phase[bin] = phase;
            }
        }

        if self.formant_preservation {
            self.envelope.compute(&self.magnitude[..bins]);
            let inverse = self.envelope.inverse();
            for bin in 0..bins {
                self.excitation[bin] = self.magnitude[bin] * inverse[bin];
            }
        } else {
            self.excitation[..bins].copy_from_slice(&self.magnitude[..bins]);
        }

        let (dc, nyquist) = {
            let source = self.engine.spectrum();
            (source[0].re, source[bins - 1].re)
        };
        let first = self.first_frame;

        let input_energy: f32 = self.magnitude[..bins].iter().map(|value| value * value).sum();

        let envelope = if self.formant_preservation {
            Some(self.envelope.envelope())
        } else {
            None
        };
        let spectrum = self.engine.spectrum_mut();
        spectrum[0] = Complex::new(dc, 0.0);
        spectrum[bins - 1] = Complex::new(
            if (ratio - 1.0).abs() < 1e-6 {
                nyquist
            } else {
                0.0
            },
            0.0,
        );

        for bin in 1..bins - 1 {
            let source = bin as f32 / ratio;
            if source >= (bins - 1) as f32 {
                spectrum[bin] = Complex::zero();
                continue;
            }

            let lower = source.floor() as usize;
            let fraction = source - lower as f32;
            let excitation = lerp(self.excitation[lower], self.excitation[lower + 1], fraction);
            let frequency = lerp(
                self.instantaneous_frequency[lower],
                self.instantaneous_frequency[lower + 1],
                fraction,
            ) * ratio;

            let phase = if first {
                let initial = lerp(self.phase[lower], self.phase[lower + 1], fraction);
                self.synthesis_phase[bin] = initial;
                initial
            } else {
                // Kept inside one period: only `sin`/`cos` of it are used, and an accumulator left
                // to grow loses f32 resolution after a few minutes of audio.
                let advanced = wrap_phase(self.synthesis_phase[bin] + frequency * hop);
                self.synthesis_phase[bin] = advanced;
                advanced
            };

            let envelope_gain = match envelope {
                Some(values) => values[bin],
                None => 1.0,
            };
            let magnitude = excitation * envelope_gain;
            spectrum[bin] =
                Complex::new(magnitude * phase.cos(), magnitude * phase.sin());
        }

        self.first_frame = false;

        // Match the edited frame's spectral energy to the analysis frame. Phase-vocoder edits can
        // otherwise create or destroy energy depending on how the bins happen to line up.
        let mut output_energy = 0.0;
        for value in spectrum.iter().take(bins) {
            output_energy += value.re * value.re + value.im * value.im;
        }
        if output_energy > 1e-12 && input_energy > 1e-12 {
            let scale = (input_energy / output_energy).sqrt().clamp(0.25, 4.0);
            for value in spectrum.iter_mut().take(bins) {
                value.re *= scale;
                value.im *= scale;
            }
        }

        mirror_real_spectrum(spectrum);
    }
}

impl Processor for PitchShifter {
    fn process_sample(&mut self, sample: f32) -> f32 {
        let sample = if sample.is_finite() { sample } else { 0.0 };
        let ratio = self.ratio.process_sample();
        let _ = self.engine.push_sample(sample);
        let hop = self.engine.hop();

        while self.engine.frame_ready() {
            if !self.engine.can_synthesize(hop) {
                break;
            }
            self.engine.analyze();
            self.transform(ratio);
            let _ = self.engine.synthesize(hop);
        }

        let out = self.engine.pull_output().unwrap_or(0.0);
        if out.is_finite() { out } else { 0.0 }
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

    fn process(shifter: &mut PitchShifter, input: &[f32]) -> Vec<f32> {
        input
            .iter()
            .map(|&sample| shifter.process_sample(sample))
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

    #[test]
    fn silence_stays_silent() {
        let mut shifter = PitchShifter::new(48_000.0);
        shifter.set_semitones(7.0);
        let output = process(&mut shifter, &[0.0; 4_096]);
        assert!(output.iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn dc_input_stays_bounded() {
        let mut shifter = PitchShifter::new(48_000.0);
        shifter.set_semitones(12.0);
        let output = process(&mut shifter, &[0.5; 8_192]);
        assert!(output.iter().all(|sample| sample.is_finite()));
        let peak = output.iter().fold(0.0f32, |peak, sample| peak.max(sample.abs()));
        assert!(peak < 2.0, "dc input ran away to {peak}");
    }

    #[test]
    fn an_octave_up_moves_a_sine_up() {
        let sample_rate = 48_000.0;
        let input = sine(440.0, sample_rate, 16_384);
        let mut shifter = PitchShifter::new(sample_rate);
        shifter.set_ratio(2.0);
        let output = process(&mut shifter, &input);
        let tail = &output[output.len() / 2..];

        let at_440 = magnitude_at(tail, sample_rate, 440.0);
        let at_880 = magnitude_at(tail, sample_rate, 880.0);
        assert!(
            at_880 > at_440 * 4.0,
            "440 {at_440}, 880 {at_880}: the octave did not move"
        );
    }

    #[test]
    fn an_octave_down_moves_a_sine_down() {
        let sample_rate = 48_000.0;
        let input = sine(880.0, sample_rate, 16_384);
        let mut shifter = PitchShifter::new(sample_rate);
        shifter.set_ratio(0.5);
        let output = process(&mut shifter, &input);
        let tail = &output[output.len() / 2..];

        let at_440 = magnitude_at(tail, sample_rate, 440.0);
        let at_880 = magnitude_at(tail, sample_rate, 880.0);
        assert!(
            at_440 > at_880 * 4.0,
            "440 {at_440}, 880 {at_880}: the octave did not move down"
        );
    }

    #[test]
    fn formant_preservation_keeps_the_spectral_centroid() {
        let sample_rate = 48_000.0;
        let input = harmonic_vowel(sample_rate, 16_384, 800.0);

        let mut plain = PitchShifter::new(sample_rate);
        plain.set_ratio(2.0);
        let plain_output = process(&mut plain, &input);

        let mut preserved = PitchShifter::new(sample_rate);
        preserved.set_ratio(2.0);
        preserved.set_formant_preservation(true);
        let preserved_output = process(&mut preserved, &input);

        let plain_tail = &plain_output[plain_output.len() / 2..];
        let preserved_tail = &preserved_output[preserved_output.len() / 2..];
        let plain_centroid = spectral_centroid(plain_tail, sample_rate, 4_000.0);
        let preserved_centroid = spectral_centroid(preserved_tail, sample_rate, 4_000.0);

        assert!(
            preserved_centroid < plain_centroid * 0.8,
            "formant preservation did not hold the envelope: {preserved_centroid} vs {plain_centroid}"
        );
        assert!(
            (400.0..1_500.0).contains(&preserved_centroid),
            "preserved centroid left the formant region: {preserved_centroid}"
        );
    }

    #[test]
    fn extreme_ratios_stay_finite() {
        let sample_rate = 48_000.0;
        let input: Vec<f32> = (0..8_192)
            .map(|index| {
                let time = index as f32 / sample_rate;
                (TAU * 220.0 * time).sin() * 0.5
                    + (TAU * 1_700.0 * time).sin() * 0.3
                    + ((index as u32).wrapping_mul(2_654_435_761) as f32 * 1e-9).fract() * 0.2
            })
            .collect();

        for ratio in [MIN_PITCH_RATIO, 0.37, 1.0, 2.71, MAX_PITCH_RATIO] {
            for formant in [false, true] {
                let mut shifter = PitchShifter::with_fft_size(sample_rate, 256);
                shifter.set_ratio(ratio);
                shifter.set_formant_preservation(formant);
                let output = process(&mut shifter, &input);
                assert!(
                    output.iter().all(|sample| sample.is_finite()),
                    "ratio {ratio}, formant {formant} produced a non-finite sample"
                );
                let peak = output.iter().fold(0.0f32, |peak, sample| peak.max(sample.abs()));
                assert!(
                    peak < 20.0,
                    "ratio {ratio}, formant {formant} ran away to {peak}"
                );
            }
        }
    }

    #[test]
    fn semitones_and_ratios_agree() {
        let mut shifter = PitchShifter::new(48_000.0);
        shifter.set_semitones(12.0);
        assert!((shifter.ratio() - 2.0).abs() < 1e-5);
        shifter.set_semitones(-12.0);
        assert!((shifter.ratio() - 0.5).abs() < 1e-5);
        shifter.set_semitones(0.0);
        assert!((shifter.ratio() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn the_ratio_is_clamped() {
        let mut shifter = PitchShifter::new(48_000.0);
        shifter.set_ratio(0.001);
        assert_eq!(shifter.ratio(), MIN_PITCH_RATIO);
        shifter.set_ratio(100.0);
        assert_eq!(shifter.ratio(), MAX_PITCH_RATIO);
    }

    #[test]
    fn reset_clears_the_tail() {
        let mut shifter = PitchShifter::new(48_000.0);
        shifter.set_ratio(1.5);
        let _ = process(&mut shifter, &sine(440.0, 48_000.0, 4_096));
        shifter.reset();
        let output = process(&mut shifter, &[0.0; 2_048]);
        assert!(output.iter().all(|sample| *sample == 0.0));
        assert_eq!(shifter.ratio(), 1.5);
    }

    #[test]
    fn the_latency_matches_the_window() {
        let shifter = PitchShifter::with_fft_size(48_000.0, 512);
        assert_eq!(shifter.fft_size(), 512);
        assert_eq!(shifter.latency_samples(), 511);
    }

    #[test]
    fn the_synthesis_phase_accumulator_stays_bounded() {
        // The accumulated output phase is only ever used through `sin`/`cos`, so it must be kept
        // inside one period. Left to grow it passes the point where an f32 can resolve a fraction
        // of a radian within a few minutes of audio, and the shifted signal turns to phase noise.
        let sample_rate = 48_000.0;
        let input = sine(440.0, sample_rate, 48_000);
        let mut shifter = PitchShifter::new(sample_rate);
        shifter.set_semitones(7.0);
        let _ = process(&mut shifter, &input);

        let worst = shifter
            .synthesis_phase
            .iter()
            .fold(0.0f32, |worst, phase| worst.max(phase.abs()));
        assert!(
            worst < 4.0 * std::f32::consts::PI,
            "synthesis phase reached {worst} rad; it must stay inside one period"
        );
    }
}
