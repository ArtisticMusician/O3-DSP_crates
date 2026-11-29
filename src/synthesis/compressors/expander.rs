//! Stereo-linked upward and downward expander with soft knee and range clamp.
//!
//! - [`ExpanderMode::Downward`]: Attenuates signals *below* the threshold, gently
//!   reducing noise or room bleed without the abrupt cutoff of a hard gate.
//! - [`ExpanderMode::Upward`]: Boosts signals *above* the threshold, increasing
//!   macro-dynamic punch, transient snap, and crest factor.

use crate::synthesis::compressors::upward_compressor::DetectorMode;
use crate::synthesis::math_utils::{db_to_linear_approx, linear_to_db_approx};
use crate::synthesis::utils::ParameterSmoother;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

#[inline(always)]
fn sanitize_sample(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-20 { 0.0 } else { x }
}

/// Expansion direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExpanderMode {
    /// Attenuate signals below threshold.
    #[default]
    Downward,
    /// Boost signals above threshold.
    Upward,
}

/// Real-time, zero-allocation stereo-linked expander (upward or downward).
#[derive(Debug, Clone)]
pub struct Expander {
    sample_rate: f32,
    mode: ExpanderMode,
    detector_mode: DetectorMode,
    threshold_db: f32,
    ratio: f32,
    range_db: f32,
    knee_half_db: f32,
    knee_inv: f32,
    attack_coef: f32,
    release_coef: f32,
    rms_coef: f32,
    rms_state: f32,
    envelope_db: f32,
    makeup_linear: f32,
    mix: ParameterSmoother,
}

impl Default for Expander {
    fn default() -> Self {
        Self::new(48_000.0, ExpanderMode::Downward)
    }
}

impl Expander {
    /// Create a new expander with the given [`ExpanderMode`].
    pub fn new(sample_rate: f32, mode: ExpanderMode) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let mut exp = Self {
            sample_rate: sr,
            mode,
            detector_mode: DetectorMode::Rms,
            threshold_db: -36.0,
            ratio: 2.0,
            range_db: 24.0,
            knee_half_db: 0.0,
            knee_inv: 0.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            rms_coef: 0.0,
            rms_state: 0.0,
            envelope_db: 0.0,
            makeup_linear: 1.0,
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
        };
        exp.set_knee_db(6.0);
        exp.set_attack_ms(5.0);
        exp.set_release_ms(120.0);
        exp.set_rms_window_ms(10.0);
        exp
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current expansion mode.
    #[inline(always)]
    pub fn mode(&self) -> ExpanderMode {
        self.mode
    }

    /// Current signed gain change in dB (positive for upward, negative for downward).
    #[inline(always)]
    pub fn gain_change_db(&self) -> f32 {
        self.envelope_db
    }

    /// Switch between [`ExpanderMode::Downward`] and [`ExpanderMode::Upward`].
    pub fn set_mode(&mut self, mode: ExpanderMode) {
        self.mode = mode;
    }

    /// Select RMS or Peak detection.
    pub fn set_detector_mode(&mut self, mode: DetectorMode) {
        self.detector_mode = mode;
    }

    /// Set threshold in dBFS (`-96.0..=0.0`).
    pub fn set_threshold_db(&mut self, threshold_db: f32) {
        self.threshold_db = sanitize(threshold_db, -36.0, -96.0, 0.0);
    }

    /// Set expansion ratio (`1.0..=20.0`, where `1.0` is bypass).
    pub fn set_ratio(&mut self, ratio: f32) {
        self.ratio = sanitize(ratio, 2.0, 1.0, 20.0);
    }

    /// Set maximum gain change range in dB (`0.0..=60.0`).
    pub fn set_range_db(&mut self, range_db: f32) {
        self.range_db = sanitize(range_db, 24.0, 0.0, 60.0);
    }

    /// Set soft-knee width in dB (`0.0..=24.0`). Zero gives a hard knee.
    pub fn set_knee_db(&mut self, knee_db: f32) {
        let width = sanitize(knee_db, 6.0, 0.0, 24.0);
        if width < 1e-5 {
            self.knee_half_db = 0.0;
            self.knee_inv = 0.0;
        } else {
            self.knee_half_db = width * 0.5;
            self.knee_inv = 1.0 / (2.0 * width);
        }
    }

    /// Set attack time in ms (`0.01..=1000.0`).
    pub fn set_attack_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 5.0, 0.01, 1000.0) * 0.001).max(1e-5);
        self.attack_coef = (-1.0 / (t * self.sample_rate)).exp();
    }

    /// Set release time in ms (`0.1..=5000.0`).
    pub fn set_release_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 120.0, 0.1, 5000.0) * 0.001).max(1e-5);
        self.release_coef = (-1.0 / (t * self.sample_rate)).exp();
    }

    /// Set RMS averaging window in ms (`0.1..=500.0`).
    pub fn set_rms_window_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 10.0, 0.1, 500.0) * 0.001).max(1e-5);
        self.rms_coef = (-1.0 / (t * self.sample_rate)).exp();
    }

    /// Set output makeup trim in dB (`-24.0..=24.0`).
    pub fn set_makeup_db(&mut self, makeup_db: f32) {
        self.makeup_linear = db_to_linear_approx(sanitize(makeup_db, 0.0, -24.0, 24.0));
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear detector and envelope state.
    pub fn reset(&mut self) {
        self.rms_state = 0.0;
        self.envelope_db = 0.0;
    }

    #[inline(always)]
    fn soft_over(&self, delta: f32) -> f32 {
        if self.knee_half_db > 0.0 {
            if delta >= self.knee_half_db {
                delta
            } else if delta > -self.knee_half_db {
                let x = delta + self.knee_half_db;
                x * x * self.knee_inv
            } else {
                0.0
            }
        } else {
            delta.max(0.0)
        }
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_sample(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let mix = self.mix.process_sample();

        let level_db = match self.detector_mode {
            DetectorMode::Rms => {
                let power = 0.5 * (left * left + right * right);
                self.rms_state = flush_denormal(
                    self.rms_coef * self.rms_state + (1.0 - self.rms_coef) * power,
                );
                linear_to_db_approx(self.rms_state.sqrt())
            }
            DetectorMode::Peak => linear_to_db_approx(left.abs().max(right.abs())),
        };

        let slope = self.ratio - 1.0;
        let target_db = match self.mode {
            ExpanderMode::Downward => {
                let below = self.threshold_db - level_db;
                -(self.soft_over(below) * slope).min(self.range_db)
            }
            ExpanderMode::Upward => {
                let over = level_db - self.threshold_db;
                (self.soft_over(over) * slope).min(self.range_db)
            }
        };

        let coef = if target_db.abs() > self.envelope_db.abs() {
            self.attack_coef
        } else {
            self.release_coef
        };
        self.envelope_db = flush_denormal(coef * self.envelope_db + (1.0 - coef) * target_db);

        let gain = db_to_linear_approx(self.envelope_db) * self.makeup_linear;
        let wet_l = left * gain;
        let wet_r = right * gain;

        (
            sanitize_sample(left * (1.0 - mix) + wet_l * mix),
            sanitize_sample(right * (1.0 - mix) + wet_r * mix),
        )
    }

    /// Process one mono sample.
    #[inline(always)]
    pub fn process_mono(&mut self, sample: f32) -> f32 {
        self.process_sample(sample, sample).0
    }

    /// Process a stereo block in place.
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_sample(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn sine(freq: f32, sr: f32, len: usize, amp: f32) -> Vec<f32> {
        (0..len)
            .map(|i| amp * (TAU * freq * i as f32 / sr).sin())
            .collect()
    }

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|s| s * s).sum::<f32>() / buf.len() as f32).sqrt()
    }

    #[test]
    fn silence_stays_silent_in_both_modes() {
        for mode in [ExpanderMode::Downward, ExpanderMode::Upward] {
            let mut exp = Expander::new(48_000.0, mode);
            for _ in 0..2048 {
                let (l, r) = exp.process_sample(0.0, 0.0);
                assert_eq!(l, 0.0);
                assert_eq!(r, 0.0);
            }
        }
    }

    #[test]
    fn downward_mode_attenuates_quiet_and_leaves_loud_alone() {
        let sr = 48_000.0;
        let quiet = sine(440.0, sr, 24_000, 0.01); // ~ -43 dBFS

        let mut exp = Expander::new(sr, ExpanderMode::Downward);
        exp.set_threshold_db(-20.0);
        exp.set_ratio(3.0);
        exp.set_range_db(30.0);

        let quiet_out: Vec<f32> = quiet.iter().map(|&s| exp.process_mono(s)).collect();
        assert!(exp.gain_change_db() < -10.0, "change={}", exp.gain_change_db());
        assert!(rms(&quiet_out[12_000..]) < rms(&quiet[12_000..]) * 0.3);

        exp.reset();
        let loud = sine(440.0, sr, 36_000, 0.8);
        let loud_out: Vec<f32> = loud.iter().map(|&s| exp.process_mono(s)).collect();
        assert!(exp.gain_change_db().abs() < 0.05);
        assert!((rms(&loud_out[24_000..]) - rms(&loud[24_000..])).abs() < 1e-3);
    }

    #[test]
    fn upward_mode_boosts_loud_and_leaves_quiet_alone() {
        let sr = 48_000.0;
        let quiet = sine(440.0, sr, 24_000, 0.01);
        let loud = sine(440.0, sr, 24_000, 0.8);

        let mut exp = Expander::new(sr, ExpanderMode::Upward);
        exp.set_threshold_db(-20.0);
        exp.set_ratio(2.0);
        exp.set_range_db(12.0);

        let quiet_out: Vec<f32> = quiet.iter().map(|&s| exp.process_mono(s)).collect();
        assert!(exp.gain_change_db().abs() < 0.05);
        assert!((rms(&quiet_out[12_000..]) - rms(&quiet[12_000..])).abs() < 1e-4);

        exp.reset();
        let loud_out: Vec<f32> = loud.iter().map(|&s| exp.process_mono(s)).collect();
        assert!(exp.gain_change_db() > 6.0 && exp.gain_change_db() <= 12.05);
        assert!(rms(&loud_out[12_000..]) > rms(&loud[12_000..]) * 2.0);
    }

    #[test]
    fn ratio_one_is_unity() {
        let sr = 48_000.0;
        let input = sine(440.0, sr, 8192, 0.05);
        let mut exp = Expander::new(sr, ExpanderMode::Downward);
        exp.set_ratio(1.0);
        let out: Vec<f32> = input.iter().map(|&s| exp.process_mono(s)).collect();
        assert!((rms(&out[2048..]) - rms(&input[2048..])).abs() < 1e-5);
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut exp = Expander::new(48_000.0, ExpanderMode::Upward);
        exp.set_threshold_db(f32::NAN);
        exp.set_ratio(f32::INFINITY);
        exp.set_range_db(f32::NEG_INFINITY);
        exp.set_knee_db(f32::NAN);
        exp.set_attack_ms(f32::NAN);
        exp.set_release_ms(f32::NAN);
        exp.set_makeup_db(f32::NAN);
        exp.set_mix(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            let (l, r) = exp.process_sample(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        exp.reset();
        assert_eq!(exp.gain_change_db(), 0.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut exp = Expander::new(48_000.0, ExpanderMode::Downward);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = exp.process_sample(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
