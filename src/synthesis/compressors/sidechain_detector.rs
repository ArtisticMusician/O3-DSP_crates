//! Shared sidechain key detector.
//!
//! A sidechain processor does not listen to its own input; it listens to a key signal. The key is
//! optionally filtered (so a bass line can key a compressor without being triggered by hats) and
//! then converted to a smoothed level in dB.
//!
//! The key filters are 12 dB/octave biquads built from the library's existing
//! [`BiquadCoefficients`](crate::synthesis::filters::BiquadCoefficients). Coefficients are only
//! recomputed when a cutoff changes, so the per-sample path is a handful of multiplies and adds.

use crate::synthesis::filters::biquad::BiquadCoefficients;
use crate::synthesis::math_utils::linear_to_db_approx;

/// One direct-form biquad used to shape the key.
#[derive(Debug, Clone, Copy, Default)]
struct KeyBiquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl KeyBiquad {
    fn set_coefficients(&mut self, coefficients: BiquadCoefficients) {
        self.b0 = coefficients.a0;
        self.b1 = coefficients.a1;
        self.b2 = coefficients.a2;
        self.a1 = coefficients.b1;
        self.a2 = coefficients.b2;
    }

    #[inline(always)]
    fn process(&mut self, sample: f32) -> f32 {
        let output = self.b0 * sample + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = sample;
        self.y2 = self.y1;
        self.y1 = output;
        output
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }
}

/// Filtered RMS detector for a sidechain key.
#[derive(Debug, Clone)]
pub(crate) struct SidechainDetector {
    sample_rate: f32,
    highpass: KeyBiquad,
    lowpass: KeyBiquad,
    // A second chain so a stereo key is filtered per channel instead of summed first.
    highpass_right: KeyBiquad,
    lowpass_right: KeyBiquad,
    highpass_enabled: bool,
    lowpass_enabled: bool,
    rms_coef: f32,
    rms_state: f32,
    level_db: f32,
}

impl SidechainDetector {
    pub(crate) fn new(sample_rate: f32) -> Self {
        let mut detector = Self {
            sample_rate,
            highpass: KeyBiquad::default(),
            lowpass: KeyBiquad::default(),
            highpass_right: KeyBiquad::default(),
            lowpass_right: KeyBiquad::default(),
            highpass_enabled: false,
            lowpass_enabled: false,
            rms_coef: 0.0,
            rms_state: 0.0,
            level_db: -144.0,
        };
        detector.set_rms_window_ms(10.0);
        detector
    }

    /// Set the key high-pass cutoff. Values at or below 1 Hz disable the filter.
    pub(crate) fn set_highpass_hz(&mut self, frequency_hz: f32) {
        let cutoff = frequency_hz.clamp(0.0, self.sample_rate * 0.45);
        self.highpass_enabled = cutoff > 1.0;
        if self.highpass_enabled {
            let coefficients = BiquadCoefficients::highpass(
                cutoff,
                std::f32::consts::FRAC_1_SQRT_2,
                self.sample_rate,
            );
            self.highpass.set_coefficients(coefficients);
            self.highpass_right.set_coefficients(coefficients);
        }
    }

    /// Set the key low-pass cutoff. Values at or above 45 % of the sample rate disable the filter.
    pub(crate) fn set_lowpass_hz(&mut self, frequency_hz: f32) {
        let cutoff = frequency_hz.clamp(0.0, self.sample_rate * 0.45);
        self.lowpass_enabled = cutoff > 1.0 && cutoff < self.sample_rate * 0.45;
        if self.lowpass_enabled {
            let coefficients = BiquadCoefficients::lowpass(
                cutoff,
                std::f32::consts::FRAC_1_SQRT_2,
                self.sample_rate,
            );
            self.lowpass.set_coefficients(coefficients);
            self.lowpass_right.set_coefficients(coefficients);
        }
    }

    /// Set the RMS averaging window.
    pub(crate) fn set_rms_window_ms(&mut self, ms: f32) {
        let seconds = (ms * 0.001).max(1e-5);
        self.rms_coef = (-1.0 / (seconds * self.sample_rate)).exp();
    }

    /// Current key level in dBFS.
    #[inline(always)]
    pub(crate) fn level_db(&self) -> f32 {
        self.level_db
    }

    /// Filter and integrate a stereo key pair. Returns the level in dBFS.
    ///
    /// Each channel is filtered on its own and the *mean power* is integrated. Summing the key to
    /// mono first would make an anti-phase key - the side signal of a wide synth bus, a
    /// polarity-inverted DI - cancel to silence, so the key would be loud but never trigger.
    #[inline]
    pub(crate) fn process_stereo(&mut self, left: f32, right: f32) -> f32 {
        let mut left_filtered = if left.is_finite() { left } else { 0.0 };
        let mut right_filtered = if right.is_finite() { right } else { 0.0 };
        if self.highpass_enabled {
            left_filtered = self.highpass.process(left_filtered);
            right_filtered = self.highpass_right.process(right_filtered);
        }
        if self.lowpass_enabled {
            left_filtered = self.lowpass.process(left_filtered);
            right_filtered = self.lowpass_right.process(right_filtered);
        }
        self.integrate(0.5 * (left_filtered * left_filtered + right_filtered * right_filtered))
    }

    /// One-pole RMS and level update.
    #[inline(always)]
    fn integrate(&mut self, power: f32) -> f32 {
        let next = self.rms_coef * self.rms_state + (1.0 - self.rms_coef) * power;
        self.rms_state = if !next.is_finite() || next.abs() < 1e-20 {
            0.0
        } else {
            next
        };
        self.level_db = linear_to_db_approx(self.rms_state.sqrt());
        self.level_db
    }

    pub(crate) fn reset(&mut self) {
        self.highpass.reset();
        self.lowpass.reset();
        self.highpass_right.reset();
        self.lowpass_right.reset();
        self.rms_state = 0.0;
        self.level_db = -144.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn sine(frequency: f32, sample_rate: f32, length: usize, amplitude: f32) -> Vec<f32> {
        (0..length)
            .map(|index| amplitude * (TAU * frequency * index as f32 / sample_rate).sin())
            .collect()
    }

    #[test]
    fn an_anti_phase_stereo_key_reads_the_same_level_as_an_in_phase_one() {
        let sample_rate = 48_000.0;
        let key = sine(100.0, sample_rate, 4_800, 0.8);

        for highpass in [0.0f32, 60.0] {
            let mut in_phase = SidechainDetector::new(sample_rate);
            let mut anti_phase = SidechainDetector::new(sample_rate);
            in_phase.set_highpass_hz(highpass);
            anti_phase.set_highpass_hz(highpass);

            for &sample in &key {
                in_phase.process_stereo(sample, sample);
                anti_phase.process_stereo(sample, -sample);
            }

            assert!(
                (in_phase.level_db() - anti_phase.level_db()).abs() < 0.1,
                "highpass {highpass}: anti-phase {} dB against in-phase {} dB",
                anti_phase.level_db(),
                in_phase.level_db()
            );
        }
    }

    fn settle(detector: &mut SidechainDetector, input: &[f32]) -> f32 {
        let mut level = -144.0;
        for &sample in input {
            level = detector.process_stereo(sample, sample);
        }
        level
    }

    #[test]
    fn a_louder_key_reads_a_higher_level() {
        let mut quiet = SidechainDetector::new(48_000.0);
        let mut loud = SidechainDetector::new(48_000.0);
        let quiet_level = settle(&mut quiet, &sine(440.0, 48_000.0, 4_800, 0.1));
        let loud_level = settle(&mut loud, &sine(440.0, 48_000.0, 4_800, 0.8));
        assert!(loud_level > quiet_level + 10.0);
    }

    #[test]
    fn silence_reads_the_floor() {
        let mut detector = SidechainDetector::new(48_000.0);
        let level = settle(&mut detector, &[0.0; 4_800]);
        assert!(level < -100.0, "silence read {level} dB");
    }

    #[test]
    fn the_highpass_rejects_a_low_key() {
        let sample_rate = 48_000.0;
        let mut detector = SidechainDetector::new(sample_rate);
        detector.set_highpass_hz(1_000.0);
        let level = settle(&mut detector, &sine(50.0, sample_rate, 9_600, 0.8));
        assert!(level < -50.0, "the low key was not rejected: {level} dB");
    }

    #[test]
    fn the_highpass_passes_a_high_key() {
        let sample_rate = 48_000.0;
        let mut detector = SidechainDetector::new(sample_rate);
        detector.set_highpass_hz(1_000.0);
        let level = settle(&mut detector, &sine(8_000.0, sample_rate, 9_600, 0.8));
        assert!(level > -20.0, "the high key was rejected: {level} dB");
    }

    #[test]
    fn the_lowpass_rejects_a_high_key() {
        let sample_rate = 48_000.0;
        let mut detector = SidechainDetector::new(sample_rate);
        detector.set_lowpass_hz(500.0);
        let level = settle(&mut detector, &sine(12_000.0, sample_rate, 9_600, 0.8));
        assert!(level < -40.0, "the high key was not rejected: {level} dB");
    }

    #[test]
    fn reset_returns_to_the_floor() {
        let mut detector = SidechainDetector::new(48_000.0);
        let _ = settle(&mut detector, &sine(440.0, 48_000.0, 4_800, 0.8));
        detector.reset();
        assert!(detector.level_db() < -100.0);
    }

    #[test]
    fn extreme_nan_and_randomized_stress_stay_finite() {
        let mut detector = SidechainDetector::new(48_000.0);
        detector.set_highpass_hz(f32::NAN);
        detector.set_lowpass_hz(f32::INFINITY);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let db = detector.process_stereo(x, -x);
            assert!(db.is_finite());
        }
    }
}
