//! Independent mid/side dynamics.
//!
//! [`MidSideCompressor`] runs a feed-forward compressor on the mid and side components
//! separately, then decodes back to left/right. Compressing the mid controls the centre (usually
//! the vocal or kick) without touching the stereo spread, while compressing the side controls the
//! ambience and width without pulling down the centre.
//!
//! Each component has its own threshold, ratio, knee, attack, release, RMS window and makeup gain.
//! A component can be bypassed independently, which makes the module useful as a one-sided
//! processor as well.
//!
//! # Allocation
//!
//! The compressor is two small structs. Construction performs no allocation and processing is
//! allocation-free.

use super::codec::{MidSideCodec, MidSideFrame};
use crate::synthesis::math_utils::{db_to_linear_approx, linear_to_db_approx};
use crate::synthesis::utils::ParameterSmoother;

/// One component's feed-forward compressor.
#[derive(Debug, Clone, Copy)]
struct ComponentCompressor {
    threshold_db: f32,
    ratio_slope: f32,
    knee_half_db: f32,
    knee_inv: f32,
    attack_coef: f32,
    release_coef: f32,
    rms_coef: f32,
    rms_state: f32,
    envelope_db: f32,
    makeup_smoother: ParameterSmoother,
    enabled: bool,
}

impl ComponentCompressor {
    fn new(sample_rate: f32) -> Self {
        let mut compressor = Self {
            threshold_db: -18.0,
            ratio_slope: 0.0,
            knee_half_db: 0.0,
            knee_inv: 0.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            rms_coef: 0.0,
            rms_state: 0.0,
            envelope_db: 0.0,
            makeup_smoother: ParameterSmoother::new(sample_rate, 10.0, 1.0),
            enabled: true,
        };
        compressor.set_ratio(3.0);
        compressor.set_attack_ms(sample_rate, 10.0);
        compressor.set_release_ms(sample_rate, 120.0);
        compressor.set_rms_window_ms(sample_rate, 10.0);
        compressor.set_knee_db(6.0);
        compressor
    }

    fn set_attack_ms(&mut self, sample_rate: f32, ms: f32) {
        self.attack_coef = (-1.0 / ((ms * 0.001).max(1e-5) * sample_rate)).exp();
    }

    fn set_release_ms(&mut self, sample_rate: f32, ms: f32) {
        self.release_coef = (-1.0 / ((ms * 0.001).max(1e-5) * sample_rate)).exp();
    }

    fn set_rms_window_ms(&mut self, sample_rate: f32, ms: f32) {
        self.rms_coef = (-1.0 / ((ms * 0.001).max(1e-5) * sample_rate)).exp();
    }

    fn set_ratio(&mut self, ratio: f32) {
        // `f32::clamp` passes NaN through, and one NaN ratio latches the component to silence;
        // `max`/`min` drop it instead.
        let ratio = ratio.max(1.0).min(100.0);
        self.ratio_slope = 1.0 - 1.0 / ratio;
    }

    fn set_knee_db(&mut self, knee_db: f32) {
        let width = knee_db.max(0.0);
        if width < 1e-5 {
            self.knee_half_db = 0.0;
            self.knee_inv = 0.0;
        } else {
            self.knee_half_db = width * 0.5;
            self.knee_inv = 1.0 / (2.0 * width);
        }
    }

    fn reset(&mut self) {
        self.rms_state = 0.0;
        self.envelope_db = 0.0;
        self.makeup_smoother.snap();
    }

    #[inline(always)]
    fn gain_reduction_db(&self) -> f32 {
        self.envelope_db
    }

    #[inline]
    fn process(&mut self, sample: f32) -> f32 {
        let sample = if sample.is_finite() { sample } else { 0.0 };
        if !self.enabled {
            return sample;
        }

        let power = sample * sample;
        let next_rms = self.rms_coef * self.rms_state + (1.0 - self.rms_coef) * power;
        self.rms_state = if !next_rms.is_finite() || next_rms.abs() < 1e-20 {
            0.0
        } else {
            next_rms
        };
        let level_db = linear_to_db_approx(self.rms_state.sqrt());
        let over = level_db - self.threshold_db;

        let target_db = if self.knee_half_db > 0.0 {
            if over > self.knee_half_db {
                over * self.ratio_slope
            } else if over > -self.knee_half_db {
                let x = over + self.knee_half_db;
                self.ratio_slope * x * x * self.knee_inv
            } else {
                0.0
            }
        } else if over > 0.0 {
            over * self.ratio_slope
        } else {
            0.0
        };

        let coefficient = if target_db > self.envelope_db {
            self.attack_coef
        } else {
            self.release_coef
        };
        let next_env = coefficient * self.envelope_db + (1.0 - coefficient) * target_db;
        self.envelope_db = if !next_env.is_finite() || next_env.abs() < 1e-20 {
            0.0
        } else {
            next_env
        };

        let makeup = self.makeup_smoother.process_sample();
        let out = sample * db_to_linear_approx(-self.envelope_db) * makeup;
        if out.is_finite() { out } else { 0.0 }
    }
}

/// Independent mid/side compressor.
#[derive(Debug, Clone, Copy)]
pub struct MidSideCompressor {
    sample_rate: f32,
    mid: ComponentCompressor,
    side: ComponentCompressor,
}

impl Default for MidSideCompressor {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl MidSideCompressor {
    /// Build a compressor with 3:1 dynamics on both components.
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate,
            mid: ComponentCompressor::new(sample_rate),
            side: ComponentCompressor::new(sample_rate),
        }
    }

    /// Sample rate.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Set the mid threshold in dBFS.
    pub fn set_mid_threshold_db(&mut self, threshold_db: f32) {
        self.mid.threshold_db = threshold_db.max(-144.0).min(24.0);
    }

    /// Set the side threshold in dBFS.
    pub fn set_side_threshold_db(&mut self, threshold_db: f32) {
        self.side.threshold_db = threshold_db.max(-144.0).min(24.0);
    }

    /// Set the mid ratio.
    pub fn set_mid_ratio(&mut self, ratio: f32) {
        self.mid.set_ratio(ratio);
    }

    /// Set the side ratio.
    pub fn set_side_ratio(&mut self, ratio: f32) {
        self.side.set_ratio(ratio);
    }

    /// Set the mid attack time.
    pub fn set_mid_attack_ms(&mut self, ms: f32) {
        self.mid.set_attack_ms(self.sample_rate, ms);
    }

    /// Set the side attack time.
    pub fn set_side_attack_ms(&mut self, ms: f32) {
        self.side.set_attack_ms(self.sample_rate, ms);
    }

    /// Set the mid release time.
    pub fn set_mid_release_ms(&mut self, ms: f32) {
        self.mid.set_release_ms(self.sample_rate, ms);
    }

    /// Set the side release time.
    pub fn set_side_release_ms(&mut self, ms: f32) {
        self.side.set_release_ms(self.sample_rate, ms);
    }

    /// Set the mid soft-knee width in dB.
    pub fn set_mid_knee_db(&mut self, knee_db: f32) {
        self.mid.set_knee_db(knee_db);
    }

    /// Set the side soft-knee width in dB.
    pub fn set_side_knee_db(&mut self, knee_db: f32) {
        self.side.set_knee_db(knee_db);
    }

    /// Set the mid makeup gain.
    pub fn set_mid_makeup_db(&mut self, makeup_db: f32) {
        self.mid
            .makeup_smoother
            .set_target(db_to_linear_approx(makeup_db.max(-48.0).min(48.0)));
    }

    /// Set the side makeup gain.
    pub fn set_side_makeup_db(&mut self, makeup_db: f32) {
        self.side
            .makeup_smoother
            .set_target(db_to_linear_approx(makeup_db.max(-48.0).min(48.0)));
    }

    /// Set the mid detector's RMS averaging window.
    pub fn set_mid_rms_window_ms(&mut self, ms: f32) {
        self.mid.set_rms_window_ms(self.sample_rate, ms);
    }

    /// Set the side detector's RMS averaging window.
    pub fn set_side_rms_window_ms(&mut self, ms: f32) {
        self.side.set_rms_window_ms(self.sample_rate, ms);
    }

    /// Enable or bypass the mid compressor.
    pub fn set_mid_enabled(&mut self, enabled: bool) {
        self.mid.enabled = enabled;
    }

    /// Enable or bypass the side compressor.
    pub fn set_side_enabled(&mut self, enabled: bool) {
        self.side.enabled = enabled;
    }

    /// Set the threshold for both components.
    pub fn set_all_thresholds_db(&mut self, threshold_db: f32) {
        self.set_mid_threshold_db(threshold_db);
        self.set_side_threshold_db(threshold_db);
    }

    /// Set the ratio for both components.
    pub fn set_all_ratios(&mut self, ratio: f32) {
        self.set_mid_ratio(ratio);
        self.set_side_ratio(ratio);
    }

    /// Set the attack time for both components.
    pub fn set_all_attack_ms(&mut self, ms: f32) {
        self.set_mid_attack_ms(ms);
        self.set_side_attack_ms(ms);
    }

    /// Set the release time for both components.
    pub fn set_all_release_ms(&mut self, ms: f32) {
        self.set_mid_release_ms(ms);
        self.set_side_release_ms(ms);
    }

    /// Current mid gain reduction in positive dB.
    #[inline(always)]
    pub fn mid_gain_reduction_db(&self) -> f32 {
        self.mid.gain_reduction_db()
    }

    /// Current side gain reduction in positive dB.
    #[inline(always)]
    pub fn side_gain_reduction_db(&self) -> f32 {
        self.side.gain_reduction_db()
    }

    /// Clear both detectors and envelopes.
    pub fn reset(&mut self) {
        self.mid.reset();
        self.side.reset();
    }

    /// Process one explicit mid/side frame.
    #[inline]
    pub fn process_frame(&mut self, frame: MidSideFrame) -> MidSideFrame {
        MidSideFrame::new(self.mid.process(frame.mid), self.side.process(frame.side))
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_sample(&mut self, left: f32, right: f32) -> (f32, f32) {
        let codec = MidSideCodec::new();
        self.process_frame(codec.encode(left, right)).decode()
    }

    /// Process a stereo block in place.
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (left_sample, right_sample) in left.iter_mut().zip(right.iter_mut()) {
            let (out_left, out_right) = self.process_sample(*left_sample, *right_sample);
            *left_sample = out_left;
            *right_sample = out_right;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn the_default_knee_is_a_six_db_soft_knee() {
        let compressor = ComponentCompressor::new(48_000.0);
        assert_eq!(compressor.knee_half_db, 3.0);
        // The knee needs `1 / (2 * width)` = `1 / (4 * half-width)`, the same invariant
        // `set_knee_db` maintains. A doubled coefficient makes the gain reduction fall as the
        // level rises through the knee's upper half.
        assert!(
            (compressor.knee_inv - 1.0 / (4.0 * compressor.knee_half_db)).abs() < 1e-7,
            "knee coefficient {} does not match a {} dB knee",
            compressor.knee_inv,
            2.0 * compressor.knee_half_db
        );
    }

    #[test]
    fn the_gain_reduction_curve_is_continuous_across_the_knee() {
        let compressor = ComponentCompressor::new(48_000.0);
        let slope = compressor.ratio_slope;
        let half = compressor.knee_half_db;
        let knee = |over: f32| slope * (over + half) * (over + half) * compressor.knee_inv;

        assert!(knee(-half).abs() < 1e-5, "the knee does not start at zero");
        assert!(
            (knee(half) - half * slope).abs() < 1e-5,
            "the knee does not meet the hard-knee line: {} vs {}",
            knee(half),
            half * slope
        );
        assert!(knee(0.0) < knee(half), "gain reduction falls inside the knee");
    }

    fn sine(frequency: f32, sample_rate: f32, length: usize, amplitude: f32) -> Vec<f32> {
        (0..length)
            .map(|index| amplitude * (TAU * frequency * index as f32 / sample_rate).sin())
            .collect()
    }

    fn rms(signal: &[f32]) -> f32 {
        if signal.is_empty() {
            return 0.0;
        }
        (signal.iter().map(|value| value * value).sum::<f32>() / signal.len() as f32).sqrt()
    }

    fn run(
        compressor: &mut MidSideCompressor,
        left: &[f32],
        right: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let mut output_left = vec![0.0; left.len()];
        let mut output_right = vec![0.0; right.len()];
        for index in 0..left.len() {
            let (l, r) = compressor.process_sample(left[index], right[index]);
            output_left[index] = l;
            output_right[index] = r;
        }
        (output_left, output_right)
    }

    fn mid_of(left: &[f32], right: &[f32]) -> Vec<f32> {
        left.iter()
            .zip(right)
            .map(|(l, r)| (l + r) * 0.5)
            .collect()
    }

    fn side_of(left: &[f32], right: &[f32]) -> Vec<f32> {
        left.iter()
            .zip(right)
            .map(|(l, r)| (l - r) * 0.5)
            .collect()
    }

    #[test]
    fn silence_stays_silent() {
        let mut compressor = MidSideCompressor::new(48_000.0);
        let (left, right) = run(&mut compressor, &[0.0; 4_096], &[0.0; 4_096]);
        assert!(left.iter().all(|sample| *sample == 0.0));
        assert!(right.iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn a_loud_side_is_compressed_without_touching_the_mid() {
        let sample_rate = 48_000.0;
        let length = 48_000;
        let mid = sine(220.0, sample_rate, length, 0.1);
        let side = sine(3_000.0, sample_rate, length, 0.8);
        let left: Vec<f32> = mid.iter().zip(&side).map(|(m, s)| m + s).collect();
        let right: Vec<f32> = mid.iter().zip(&side).map(|(m, s)| m - s).collect();

        let mut compressor = MidSideCompressor::new(sample_rate);
        compressor.set_all_ratios(1.0);
        compressor.set_side_ratio(10.0);
        compressor.set_side_threshold_db(-30.0);
        compressor.set_side_attack_ms(1.0);
        compressor.set_side_release_ms(50.0);

        let (out_left, out_right) = run(&mut compressor, &left, &right);
        assert!(
            compressor.side_gain_reduction_db() > 6.0,
            "side only reduced by {} dB",
            compressor.side_gain_reduction_db()
        );
        assert!(
            compressor.mid_gain_reduction_db() < 0.5,
            "mid was pulled down by {} dB",
            compressor.mid_gain_reduction_db()
        );

        let input_mid = mid_of(&left, &right);
        let output_mid = mid_of(&out_left, &out_right);
        let input_side = side_of(&left, &right);
        let output_side = side_of(&out_left, &out_right);
        let start = 24_000;
        assert!((rms(&output_mid[start..]) - rms(&input_mid[start..])).abs() < 0.02);
        assert!(rms(&output_side[start..]) < rms(&input_side[start..]) * 0.7);
    }

    #[test]
    fn a_loud_mid_is_compressed_without_touching_the_side() {
        let sample_rate = 48_000.0;
        let length = 48_000;
        let mid = sine(220.0, sample_rate, length, 0.8);
        let side = sine(3_000.0, sample_rate, length, 0.1);
        let left: Vec<f32> = mid.iter().zip(&side).map(|(m, s)| m + s).collect();
        let right: Vec<f32> = mid.iter().zip(&side).map(|(m, s)| m - s).collect();

        let mut compressor = MidSideCompressor::new(sample_rate);
        compressor.set_all_ratios(1.0);
        compressor.set_mid_ratio(10.0);
        compressor.set_mid_threshold_db(-30.0);
        compressor.set_mid_attack_ms(1.0);
        compressor.set_mid_release_ms(50.0);

        let (out_left, out_right) = run(&mut compressor, &left, &right);
        assert!(
            compressor.mid_gain_reduction_db() > 6.0,
            "mid only reduced by {} dB",
            compressor.mid_gain_reduction_db()
        );
        assert!(
            compressor.side_gain_reduction_db() < 0.5,
            "side was pulled down by {} dB",
            compressor.side_gain_reduction_db()
        );

        let input_mid = mid_of(&left, &right);
        let output_mid = mid_of(&out_left, &out_right);
        let input_side = side_of(&left, &right);
        let output_side = side_of(&out_left, &out_right);
        let start = 24_000;
        assert!(rms(&output_mid[start..]) < rms(&input_mid[start..]) * 0.7);
        assert!((rms(&output_side[start..]) - rms(&input_side[start..])).abs() < 0.02);
    }

    #[test]
    fn a_ratio_of_one_is_transparent() {
        let sample_rate = 48_000.0;
        let left = sine(440.0, sample_rate, 4_096, 0.5);
        let right = sine(660.0, sample_rate, 4_096, 0.25);
        let mut compressor = MidSideCompressor::new(sample_rate);
        compressor.set_all_ratios(1.0);
        compressor.set_all_thresholds_db(-60.0);

        let (out_left, out_right) = run(&mut compressor, &left, &right);
        for index in 0..left.len() {
            assert!((out_left[index] - left[index]).abs() < 1e-5);
            assert!((out_right[index] - right[index]).abs() < 1e-5);
        }
    }

    #[test]
    fn makeup_gain_is_applied() {
        let sample_rate = 48_000.0;
        let left = sine(440.0, sample_rate, 8_192, 0.1);
        let right = sine(660.0, sample_rate, 8_192, 0.05);
        let mut compressor = MidSideCompressor::new(sample_rate);
        compressor.set_all_ratios(1.0);
        compressor.set_mid_makeup_db(6.0);
        compressor.set_side_makeup_db(6.0);

        let (out_left, out_right) = run(&mut compressor, &left, &right);
        let start = 1_024;
        assert!(rms(&out_left[start..]) > rms(&left[start..]) * 1.8);
        assert!(rms(&out_right[start..]) > rms(&right[start..]) * 1.8);
    }

    #[test]
    fn a_component_can_be_bypassed() {
        let sample_rate = 48_000.0;
        let left = sine(440.0, sample_rate, 24_000, 0.8);
        let right = sine(660.0, sample_rate, 24_000, 0.8);
        let mut compressor = MidSideCompressor::new(sample_rate);
        compressor.set_all_ratios(10.0);
        compressor.set_all_thresholds_db(-50.0);
        compressor.set_mid_enabled(false);

        let (out_left, out_right) = run(&mut compressor, &left, &right);
        assert_eq!(compressor.mid_gain_reduction_db(), 0.0);
        assert!(compressor.side_gain_reduction_db() > 1.0);
        assert!(out_left.iter().all(|sample| sample.is_finite()));
        assert!(out_right.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn extreme_parameters_stay_finite() {
        let sample_rate = 48_000.0;
        let left: Vec<f32> = (0..8_192)
            .map(|index| {
                let time = index as f32 / sample_rate;
                (TAU * 220.0 * time).sin() * 0.9
                    + ((index as u32).wrapping_mul(2_654_435_761) as f32 * 1e-9).fract() * 0.3
            })
            .collect();
        let right: Vec<f32> = (0..8_192)
            .map(|index| {
                let time = index as f32 / sample_rate;
                (TAU * 330.0 * time).sin() * 0.7
                    - ((index as u32).wrapping_mul(1_103_515_245) as f32 * 1e-9).fract() * 0.2
            })
            .collect();

        let mut compressor = MidSideCompressor::new(sample_rate);
        compressor.set_all_thresholds_db(-120.0);
        compressor.set_all_ratios(100.0);
        compressor.set_all_attack_ms(0.001);
        compressor.set_all_release_ms(0.001);
        compressor.set_mid_knee_db(24.0);
        compressor.set_side_knee_db(24.0);
        compressor.set_mid_makeup_db(24.0);
        compressor.set_side_makeup_db(24.0);
        compressor.set_mid_rms_window_ms(0.001);
        compressor.set_side_rms_window_ms(0.001);

        let (out_left, out_right) = run(&mut compressor, &left, &right);
        assert!(out_left.iter().all(|sample| sample.is_finite()));
        assert!(out_right.iter().all(|sample| sample.is_finite()));
        let peak = out_left
            .iter()
            .fold(0.0f32, |peak, sample| peak.max(sample.abs()));
        assert!(peak < 100.0, "extreme settings ran away to {peak}");
    }

    #[test]
    fn reset_clears_gain_reduction() {
        let sample_rate = 48_000.0;
        let left = sine(440.0, sample_rate, 24_000, 0.9);
        let right = sine(660.0, sample_rate, 24_000, 0.1);
        let mut compressor = MidSideCompressor::new(sample_rate);
        compressor.set_all_thresholds_db(-50.0);
        compressor.set_all_ratios(20.0);
        let _ = run(&mut compressor, &left, &right);
        assert!(compressor.mid_gain_reduction_db() > 1.0);
        compressor.reset();
        assert_eq!(compressor.mid_gain_reduction_db(), 0.0);
        assert_eq!(compressor.side_gain_reduction_db(), 0.0);
    }

    #[test]
    fn the_block_api_matches_the_sample_api() {
        let sample_rate = 48_000.0;
        let left = sine(440.0, sample_rate, 1_024, 0.6);
        let right = sine(660.0, sample_rate, 1_024, 0.2);

        let mut block_compressor = MidSideCompressor::new(sample_rate);
        block_compressor.set_all_thresholds_db(-30.0);
        let mut block_left = left.clone();
        let mut block_right = right.clone();
        block_compressor.process_block(&mut block_left, &mut block_right);

        let mut sample_compressor = MidSideCompressor::new(sample_rate);
        sample_compressor.set_all_thresholds_db(-30.0);
        for index in 0..left.len() {
            let (l, r) = sample_compressor.process_sample(left[index], right[index]);
            assert!((block_left[index] - l).abs() < 1e-6);
            assert!((block_right[index] - r).abs() < 1e-6);
        }
    }
}
