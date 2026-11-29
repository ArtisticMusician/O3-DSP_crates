//! Sidechain compressor: the detector listens to a key, the gain is applied to the main signal.
//!
//! This is the classic ducking processor. The main path is untouched by the detector except for
//! the gain it computes, so a quiet pad can be ducked by a loud kick without the kick itself being
//! compressed. The key can be high-passed or low-passed so only part of the sidechain source
//! triggers the compressor.
//!
//! # Allocation
//!
//! Everything is allocated by the constructor; processing is allocation-free.

use super::sidechain_detector::SidechainDetector;
use crate::synthesis::math_utils::{db_to_linear_approx, linear_to_db_approx};
use crate::synthesis::utils::ParameterSmoother;

/// Stereo sidechain compressor.
#[derive(Debug, Clone)]
pub struct SidechainCompressor {
    detector: SidechainDetector,
    threshold_db: f32,
    ratio_slope: f32,
    knee_half_db: f32,
    knee_inv: f32,
    attack_coef: f32,
    release_coef: f32,
    envelope_db: f32,
    makeup_smoother: ParameterSmoother,
    sample_rate: f32,
}

impl Default for SidechainCompressor {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SidechainCompressor {
    /// Build a compressor with a 10 ms key RMS window and a 6 dB soft knee.
    pub fn new(sample_rate: f32) -> Self {
        let mut compressor = Self {
            detector: SidechainDetector::new(sample_rate),
            threshold_db: -18.0,
            ratio_slope: 0.75,
            knee_half_db: 0.0,
            knee_inv: 0.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            envelope_db: 0.0,
            makeup_smoother: ParameterSmoother::new(sample_rate, 10.0, 1.0),
            sample_rate,
        };
        compressor.set_attack_ms(10.0);
        compressor.set_release_ms(120.0);
        compressor.set_knee_db(6.0);
        compressor
    }

    /// Sample rate.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Set the threshold in dBFS.
    pub fn set_threshold_db(&mut self, threshold_db: f32) {
        self.threshold_db = threshold_db.max(-144.0).min(24.0);
    }

    /// Set the compression ratio (1.0 is bypass).
    pub fn set_ratio(&mut self, ratio: f32) {
        // `f32::clamp` passes NaN through, and one NaN ratio latches the processor to silence;
        // `max`/`min` drop it instead.
        let ratio = ratio.max(1.0).min(100.0);
        self.ratio_slope = 1.0 - 1.0 / ratio;
    }

    /// Set the soft-knee width in dB. Zero gives a hard knee.
    pub fn set_knee_db(&mut self, knee_db: f32) {
        let width = knee_db.max(0.0);
        if width < 1e-5 {
            self.knee_half_db = 0.0;
            self.knee_inv = 0.0;
        } else {
            self.knee_half_db = width * 0.5;
            self.knee_inv = 1.0 / (2.0 * width);
        }
    }

    /// Set the attack time.
    pub fn set_attack_ms(&mut self, ms: f32) {
        self.attack_coef = (-1.0 / ((ms * 0.001).max(1e-5) * self.sample_rate)).exp();
    }

    /// Set the release time.
    pub fn set_release_ms(&mut self, ms: f32) {
        self.release_coef = (-1.0 / ((ms * 0.001).max(1e-5) * self.sample_rate)).exp();
    }

    /// Set the makeup gain.
    pub fn set_makeup_db(&mut self, makeup_db: f32) {
        self.makeup_smoother
            .set_target(db_to_linear_approx(makeup_db.max(-48.0).min(48.0)));
    }

    /// High-pass the key so bass content does not trigger the compressor.
    pub fn set_key_highpass_hz(&mut self, frequency_hz: f32) {
        self.detector.set_highpass_hz(frequency_hz);
    }

    /// Low-pass the key so treble content does not trigger the compressor.
    pub fn set_key_lowpass_hz(&mut self, frequency_hz: f32) {
        self.detector.set_lowpass_hz(frequency_hz);
    }

    /// Set the key detector's RMS averaging window.
    pub fn set_key_rms_window_ms(&mut self, ms: f32) {
        self.detector.set_rms_window_ms(ms);
    }

    /// Current key level in dBFS.
    #[inline(always)]
    pub fn key_level_db(&self) -> f32 {
        self.detector.level_db()
    }

    /// Current gain reduction in positive dB.
    #[inline(always)]
    pub fn gain_reduction_db(&self) -> f32 {
        self.envelope_db
    }

    /// Clear detector and envelope state.
    pub fn reset(&mut self) {
        self.detector.reset();
        self.envelope_db = 0.0;
        self.makeup_smoother.snap();
    }

    /// Process one stereo frame with a stereo key.
    #[inline]
    pub fn process_sample(
        &mut self,
        main_left: f32,
        main_right: f32,
        key_left: f32,
        key_right: f32,
    ) -> (f32, f32) {
        let main_left = if main_left.is_finite() { main_left } else { 0.0 };
        let main_right = if main_right.is_finite() { main_right } else { 0.0 };
        let level_db = self.detector.process_stereo(key_left, key_right);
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
        let gain = db_to_linear_approx(-self.envelope_db) * makeup;
        let out_l = main_left * gain;
        let out_r = main_right * gain;
        (
            if out_l.is_finite() { out_l } else { 0.0 },
            if out_r.is_finite() { out_r } else { 0.0 },
        )
    }

    /// Process one mono frame with a mono key.
    #[inline]
    pub fn process_sample_mono(&mut self, main: f32, key: f32) -> f32 {
        self.process_sample(main, main, key, key).0
    }

    /// Process a stereo block with a stereo key.
    pub fn process_block(
        &mut self,
        main_left: &mut [f32],
        main_right: &mut [f32],
        key_left: &[f32],
        key_right: &[f32],
    ) {
        let frames = main_left
            .len()
            .min(main_right.len())
            .min(key_left.len())
            .min(key_right.len());
        for index in 0..frames {
            let (left, right) = self.process_sample(
                main_left[index],
                main_right[index],
                key_left[index],
                key_right[index],
            );
            main_left[index] = left;
            main_right[index] = right;
        }
    }

    /// Process a stereo block with a mono key.
    pub fn process_block_mono_key(
        &mut self,
        main_left: &mut [f32],
        main_right: &mut [f32],
        key: &[f32],
    ) {
        let frames = main_left.len().min(main_right.len()).min(key.len());
        for index in 0..frames {
            let (left, right) = self.process_sample(
                main_left[index],
                main_right[index],
                key[index],
                key[index],
            );
            main_left[index] = left;
            main_right[index] = right;
        }
    }

    /// Current gain reduction as a linear gain, useful for metering.
    #[inline(always)]
    pub fn gain_reduction_linear(&self) -> f32 {
        db_to_linear_approx(-self.envelope_db)
    }

    /// Current gain reduction in dB, re-exported for symmetry with other dynamics modules.
    #[inline(always)]
    pub fn gain_reduction_db_exact(&self) -> f32 {
        -linear_to_db_approx(self.gain_reduction_linear())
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

    fn rms(signal: &[f32]) -> f32 {
        if signal.is_empty() {
            return 0.0;
        }
        (signal.iter().map(|value| value * value).sum::<f32>() / signal.len() as f32).sqrt()
    }

    fn run(
        compressor: &mut SidechainCompressor,
        main: &[f32],
        key: &[f32],
    ) -> Vec<f32> {
        let mut output = vec![0.0; main.len()];
        for index in 0..main.len() {
            output[index] = compressor.process_sample_mono(main[index], key[index]);
        }
        output
    }

    #[test]
    fn the_default_knee_is_a_six_db_soft_knee() {
        let compressor = SidechainCompressor::new(48_000.0);
        assert_eq!(compressor.knee_half_db, 3.0);
        // The knee needs `1 / (2 * width)` = `1 / (4 * half-width)`. A doubled coefficient makes
        // the gain reduction fall as the key rises through the knee's upper half.
        assert!(
            (compressor.knee_inv - 1.0 / (4.0 * compressor.knee_half_db)).abs() < 1e-7,
            "knee coefficient {} does not match a {} dB knee",
            compressor.knee_inv,
            2.0 * compressor.knee_half_db
        );
    }

    #[test]
    fn the_gain_reduction_curve_is_continuous_across_the_knee() {
        let compressor = SidechainCompressor::new(48_000.0);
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

    #[test]
    fn silence_stays_silent() {
        let mut compressor = SidechainCompressor::new(48_000.0);
        let output = run(&mut compressor, &[0.0; 4_096], &[0.0; 4_096]);
        assert!(output.iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn a_loud_key_compresses_a_quiet_main() {
        let sample_rate = 48_000.0;
        let main = sine(440.0, sample_rate, 48_000, 0.1);
        let key = sine(100.0, sample_rate, 48_000, 0.8);
        let mut compressor = SidechainCompressor::new(sample_rate);
        compressor.set_threshold_db(-30.0);
        compressor.set_ratio(10.0);
        compressor.set_attack_ms(1.0);
        compressor.set_release_ms(50.0);

        let output = run(&mut compressor, &main, &key);
        assert!(
            compressor.gain_reduction_db() > 6.0,
            "only reduced by {} dB",
            compressor.gain_reduction_db()
        );
        assert!(
            rms(&output[24_000..]) < rms(&main[24_000..]) * 0.6,
            "the main signal was not ducked"
        );
    }

    #[test]
    fn a_quiet_key_leaves_the_main_alone() {
        let sample_rate = 48_000.0;
        let main = sine(440.0, sample_rate, 24_000, 0.2);
        let key = sine(440.0, sample_rate, 24_000, 0.005);
        let mut compressor = SidechainCompressor::new(sample_rate);
        compressor.set_threshold_db(-30.0);
        compressor.set_ratio(10.0);

        let output = run(&mut compressor, &main, &key);
        assert!(compressor.gain_reduction_db() < 0.5);
        let start = 4_800;
        assert!(
            (rms(&output[start..]) - rms(&main[start..])).abs() < 0.01,
            "a quiet key changed the main level"
        );
    }

    #[test]
    fn the_key_highpass_can_ignore_bass() {
        let sample_rate = 48_000.0;
        let main = sine(440.0, sample_rate, 48_000, 0.5);

        let bass_key = sine(50.0, sample_rate, 48_000, 0.9);
        let mut bass_triggered = SidechainCompressor::new(sample_rate);
        bass_triggered.set_threshold_db(-30.0);
        bass_triggered.set_ratio(10.0);
        bass_triggered.set_key_highpass_hz(1_000.0);
        let _ = run(&mut bass_triggered, &main, &bass_key);
        assert!(
            bass_triggered.gain_reduction_db() < 1.0,
            "bass key got through: {} dB",
            bass_triggered.gain_reduction_db()
        );

        let treble_key = sine(8_000.0, sample_rate, 48_000, 0.9);
        let mut treble_triggered = SidechainCompressor::new(sample_rate);
        treble_triggered.set_threshold_db(-30.0);
        treble_triggered.set_ratio(10.0);
        treble_triggered.set_key_highpass_hz(1_000.0);
        let _ = run(&mut treble_triggered, &main, &treble_key);
        assert!(
            treble_triggered.gain_reduction_db() > 6.0,
            "treble key did not trigger: {} dB",
            treble_triggered.gain_reduction_db()
        );
    }

    #[test]
    fn makeup_gain_is_applied() {
        let sample_rate = 48_000.0;
        let main = sine(440.0, sample_rate, 8_192, 0.1);
        let key = vec![0.0; main.len()];
        let mut compressor = SidechainCompressor::new(sample_rate);
        compressor.set_threshold_db(0.0);
        compressor.set_ratio(1.0);
        compressor.set_makeup_db(6.0);

        let output = run(&mut compressor, &main, &key);
        let start = 1_024;
        assert!(
            rms(&output[start..]) > rms(&main[start..]) * 1.8,
            "makeup gain was not applied"
        );
    }

    #[test]
    fn both_channels_receive_the_same_gain() {
        let sample_rate = 48_000.0;
        let key = sine(100.0, sample_rate, 24_000, 0.9);
        let left_input = sine(440.0, sample_rate, 24_000, 0.5);
        let right_input = sine(440.0, sample_rate, 24_000, 0.25);

        let mut left = left_input.clone();
        let mut right = right_input.clone();
        let mut compressor = SidechainCompressor::new(sample_rate);
        compressor.set_threshold_db(-30.0);
        compressor.set_ratio(10.0);
        compressor.process_block_mono_key(&mut left, &mut right, &key);

        let start = 12_000;
        let ratio = rms(&left[start..]) / rms(&right[start..]).max(1e-9);
        assert!((ratio - 2.0).abs() < 0.05, "stereo balance moved: {ratio}");
    }

    #[test]
    fn extreme_parameters_stay_finite() {
        let sample_rate = 48_000.0;
        let main: Vec<f32> = (0..8_192)
            .map(|index| {
                let time = index as f32 / sample_rate;
                (TAU * 220.0 * time).sin() * 0.5
                    + ((index as u32).wrapping_mul(2_654_435_761) as f32 * 1e-9).fract() * 0.3
            })
            .collect();
        let key: Vec<f32> = (0..8_192)
            .map(|index| {
                let time = index as f32 / sample_rate;
                (TAU * 70.0 * time).sin() * 0.9
            })
            .collect();

        let mut compressor = SidechainCompressor::new(sample_rate);
        compressor.set_threshold_db(-120.0);
        compressor.set_ratio(100.0);
        compressor.set_attack_ms(0.001);
        compressor.set_release_ms(0.001);
        compressor.set_knee_db(24.0);
        compressor.set_makeup_db(24.0);
        compressor.set_key_highpass_hz(1.0);
        compressor.set_key_lowpass_hz(sample_rate * 0.49);

        let output = run(&mut compressor, &main, &key);
        assert!(output.iter().all(|sample| sample.is_finite()));
        let peak = output.iter().fold(0.0f32, |peak, sample| peak.max(sample.abs()));
        assert!(peak < 100.0, "extreme settings ran away to {peak}");
    }

    #[test]
    fn reset_clears_the_envelope() {
        let sample_rate = 48_000.0;
        let main = sine(440.0, sample_rate, 24_000, 0.5);
        let key = sine(100.0, sample_rate, 24_000, 0.9);
        let mut compressor = SidechainCompressor::new(sample_rate);
        compressor.set_threshold_db(-30.0);
        compressor.set_ratio(10.0);
        let _ = run(&mut compressor, &main, &key);
        assert!(compressor.gain_reduction_db() > 1.0);
        compressor.reset();
        assert_eq!(compressor.gain_reduction_db(), 0.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut comp = SidechainCompressor::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = comp.process_sample(x, -x, r, x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
