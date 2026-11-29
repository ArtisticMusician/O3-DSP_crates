//! Stereo-linked upward compressor with noise-floor gating and soft knee.
//!
//! Unlike a standard downward compressor that attenuates peaks above a threshold,
//! an upward compressor boosts quiet passages *below* the threshold up toward it,
//! bringing up low-level detail, room ambience, and sustain without squashing transients.
//! A configurable noise-floor taper prevents boosting silence or background hiss.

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

/// Level detection mode for dynamics processors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DetectorMode {
    /// Mean-power RMS integration across stereo channels.
    #[default]
    Rms,
    /// Instantaneous stereo peak (`max(|L|, |R|)`).
    Peak,
}

/// Real-time, zero-allocation stereo-linked upward compressor.
#[derive(Debug, Clone)]
pub struct UpwardCompressor {
    sample_rate: f32,
    detector_mode: DetectorMode,
    threshold_db: f32,
    floor_db: f32,
    floor_range_db: f32,
    ratio: f32,
    ratio_slope: f32,
    max_boost_db: f32,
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

impl Default for UpwardCompressor {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl UpwardCompressor {
    /// Create a new upward compressor (`threshold = -24 dB`, `floor = -60 dB`, `ratio = 3:1`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let mut comp = Self {
            sample_rate: sr,
            detector_mode: DetectorMode::Rms,
            threshold_db: -24.0,
            floor_db: -60.0,
            floor_range_db: 12.0,
            ratio: 3.0,
            ratio_slope: 2.0 / 3.0,
            max_boost_db: 18.0,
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
        comp.set_knee_db(6.0);
        comp.set_attack_ms(10.0);
        comp.set_release_ms(120.0);
        comp.set_rms_window_ms(10.0);
        comp
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current upward gain boost in dB (`>= 0.0`).
    #[inline(always)]
    pub fn gain_boost_db(&self) -> f32 {
        self.envelope_db
    }

    /// Select RMS or Peak detection.
    pub fn set_detector_mode(&mut self, mode: DetectorMode) {
        self.detector_mode = mode;
    }

    /// Set upper threshold in dBFS (`-96.0..=0.0`). Signals below this are boosted.
    pub fn set_threshold_db(&mut self, threshold_db: f32) {
        self.threshold_db = sanitize(threshold_db, -24.0, -96.0, 0.0);
    }

    /// Set noise-floor cutoff in dBFS (`-144.0..=-12.0`). Signals below `floor_db - 12 dB` get zero boost.
    pub fn set_floor_db(&mut self, floor_db: f32) {
        self.floor_db = sanitize(floor_db, -60.0, -144.0, -12.0);
    }

    /// Set upward compression ratio (`1.0..=20.0`, where `1.0` is bypass).
    pub fn set_ratio(&mut self, ratio: f32) {
        let r = sanitize(ratio, 3.0, 1.0, 20.0);
        self.ratio = r;
        self.ratio_slope = 1.0 - 1.0 / r;
    }

    /// Set maximum allowed upward boost in dB (`0.0..=48.0`).
    pub fn set_max_boost_db(&mut self, max_boost_db: f32) {
        self.max_boost_db = sanitize(max_boost_db, 18.0, 0.0, 48.0);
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
        let t = (sanitize(ms, 10.0, 0.01, 1000.0) * 0.001).max(1e-5);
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

    /// Set parallel wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear detector and envelope state.
    pub fn reset(&mut self) {
        self.rms_state = 0.0;
        self.envelope_db = 0.0;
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

        let below = self.threshold_db - level_db;
        let soft_below = if self.knee_half_db > 0.0 {
            if below >= self.knee_half_db {
                below
            } else if below > -self.knee_half_db {
                let x = below + self.knee_half_db;
                x * x * self.knee_inv
            } else {
                0.0
            }
        } else {
            below.max(0.0)
        };

        let raw_boost = (soft_below * self.ratio_slope).min(self.max_boost_db);

        // Smooth noise-floor taper: full boost above floor_db, linearly tapered to 0 over floor_range_db.
        let floor_taper = if level_db >= self.floor_db {
            1.0
        } else if level_db > self.floor_db - self.floor_range_db {
            (level_db - (self.floor_db - self.floor_range_db)) / self.floor_range_db
        } else {
            0.0
        };

        let target_db = raw_boost * floor_taper;
        let coef = if target_db > self.envelope_db {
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
    fn silence_stays_silent() {
        let mut comp = UpwardCompressor::new(48_000.0);
        for _ in 0..4096 {
            let (l, r) = comp.process_sample(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
        assert_eq!(comp.gain_boost_db(), 0.0);
    }

    #[test]
    fn quiet_signal_above_floor_is_boosted() {
        let sr = 48_000.0;
        let input = sine(440.0, sr, 24_000, 0.02); // ~ -37 dBFS RMS
        let mut comp = UpwardCompressor::new(sr);
        comp.set_threshold_db(-20.0);
        comp.set_floor_db(-60.0);
        comp.set_ratio(4.0);
        comp.set_max_boost_db(18.0);
        comp.set_attack_ms(2.0);

        let out: Vec<f32> = input.iter().map(|&s| comp.process_mono(s)).collect();
        assert!(comp.gain_boost_db() > 6.0, "boost was {}", comp.gain_boost_db());
        assert!(rms(&out[12_000..]) > rms(&input[12_000..]) * 2.0);
    }

    #[test]
    fn loud_signal_above_threshold_is_untouched() {
        let sr = 48_000.0;
        let input = sine(440.0, sr, 36_000, 0.8); // ~ -5 dBFS RMS
        let mut comp = UpwardCompressor::new(sr);
        comp.set_threshold_db(-20.0);
        comp.set_ratio(4.0);

        let out: Vec<f32> = input.iter().map(|&s| comp.process_mono(s)).collect();
        assert!(comp.gain_boost_db() < 0.05);
        assert!((rms(&out[24_000..]) - rms(&input[24_000..])).abs() < 1e-3);
    }

    #[test]
    fn signal_below_noise_floor_is_not_boosted() {
        let sr = 48_000.0;
        let input = sine(440.0, sr, 12_000, 1e-5); // ~ -103 dBFS
        let mut comp = UpwardCompressor::new(sr);
        comp.set_threshold_db(-20.0);
        comp.set_floor_db(-60.0);
        comp.set_ratio(4.0);

        for &s in &input {
            comp.process_mono(s);
        }
        assert!(comp.gain_boost_db() < 1e-4, "boosted noise floor: {}", comp.gain_boost_db());
    }

    #[test]
    fn max_boost_caps_gain_and_stereo_balance_is_preserved() {
        let sr = 48_000.0;
        let mut comp = UpwardCompressor::new(sr);
        comp.set_threshold_db(-6.0);
        comp.set_floor_db(-80.0);
        comp.set_ratio(10.0);
        comp.set_max_boost_db(6.0);
        comp.set_attack_ms(1.0);

        let left_in = sine(440.0, sr, 12_000, 0.02);
        let right_in = sine(440.0, sr, 12_000, 0.01);
        let mut l_out = left_in.clone();
        let mut r_out = right_in.clone();
        comp.process_block(&mut l_out, &mut r_out);

        assert!(comp.gain_boost_db() <= 6.05, "exceeded max_boost_db: {}", comp.gain_boost_db());
        let ratio = rms(&l_out[6000..]) / rms(&r_out[6000..]).max(1e-9);
        assert!((ratio - 2.0).abs() < 0.05, "stereo balance shifted: {ratio}");
    }

    #[test]
    fn soft_knee_is_continuous() {
        let comp = UpwardCompressor::new(48_000.0);
        let half = comp.knee_half_db;
        let knee = |b: f32| (b + half) * (b + half) * comp.knee_inv;
        assert!(knee(-half).abs() < 1e-5);
        assert!((knee(half) - half).abs() < 1e-5);
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut comp = UpwardCompressor::new(48_000.0);
        comp.set_threshold_db(f32::NAN);
        comp.set_floor_db(f32::INFINITY);
        comp.set_ratio(f32::NEG_INFINITY);
        comp.set_max_boost_db(f32::NAN);
        comp.set_knee_db(f32::NAN);
        comp.set_attack_ms(f32::NAN);
        comp.set_release_ms(f32::NAN);
        comp.set_makeup_db(f32::NAN);
        comp.set_mix(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            let (l, r) = comp.process_sample(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        comp.reset();
        assert_eq!(comp.gain_boost_db(), 0.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut comp = UpwardCompressor::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = comp.process_sample(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
