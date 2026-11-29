//! Sidechain gate: the key opens the gate, the main signal is gated.
//!
//! A gate is a downward expander with a large range. This one uses the same filtered key detector
//! as [`SidechainCompressor`](super::SidechainCompressor), so the key can be high-passed or
//! low-passed before it reaches the threshold comparator. Hysteresis and hold prevent chatter when
//! the key sits near the threshold.
//!
//! # Allocation
//!
//! Everything is allocated by the constructor; processing is allocation-free.

use super::sidechain_detector::SidechainDetector;
use crate::synthesis::math_utils::{db_to_linear_approx, linear_to_db_approx};

/// Stereo sidechain gate.
#[derive(Debug, Clone)]
pub struct SidechainGate {
    detector: SidechainDetector,
    threshold_db: f32,
    hysteresis_db: f32,
    range_db: f32,
    attack_coef: f32,
    release_coef: f32,
    hold_samples: usize,
    hold_counter: usize,
    is_open: bool,
    gain: f32,
    sample_rate: f32,
}

impl Default for SidechainGate {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SidechainGate {
    /// Build a gate with a 10 ms hold and a 60 dB closed-state attenuation.
    pub fn new(sample_rate: f32) -> Self {
        let mut gate = Self {
            detector: SidechainDetector::new(sample_rate),
            threshold_db: -40.0,
            hysteresis_db: 3.0,
            range_db: 60.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            hold_samples: 0,
            hold_counter: 0,
            is_open: false,
            gain: 0.0,
            sample_rate,
        };
        gate.set_attack_ms(1.0);
        gate.set_release_ms(100.0);
        gate.set_hold_ms(10.0);
        gate.gain = db_to_linear_approx(-gate.range_db);
        gate
    }

    /// Sample rate.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Set the open threshold in dBFS.
    pub fn set_threshold_db(&mut self, threshold_db: f32) {
        self.threshold_db = threshold_db.max(-144.0).min(24.0);
    }

    /// Set the hysteresis in dB. The gate closes `hysteresis_db` below the open threshold.
    pub fn set_hysteresis_db(&mut self, hysteresis_db: f32) {
        self.hysteresis_db = hysteresis_db.max(0.0);
    }

    /// Set the closed-state attenuation in positive dB.
    pub fn set_range_db(&mut self, range_db: f32) {
        // `f32::clamp` passes NaN through; `max`/`min` drop it so a bad value cannot latch the
        // gate's gain to NaN.
        self.range_db = range_db.max(0.0).min(144.0);
        if !self.is_open {
            self.gain = db_to_linear_approx(-self.range_db);
        }
    }

    /// Set the opening time.
    pub fn set_attack_ms(&mut self, ms: f32) {
        self.attack_coef = (-1.0 / ((ms * 0.001).max(1e-5) * self.sample_rate)).exp();
    }

    /// Set the closing time.
    pub fn set_release_ms(&mut self, ms: f32) {
        self.release_coef = (-1.0 / ((ms * 0.001).max(1e-5) * self.sample_rate)).exp();
    }

    /// Set the hold time after the key falls below the close threshold.
    pub fn set_hold_ms(&mut self, ms: f32) {
        self.hold_samples = ((ms.max(0.0) * 0.001 * self.sample_rate).ceil() as usize).max(0);
    }

    /// High-pass the key before the threshold comparator.
    pub fn set_key_highpass_hz(&mut self, frequency_hz: f32) {
        self.detector.set_highpass_hz(frequency_hz);
    }

    /// Low-pass the key before the threshold comparator.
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

    /// Whether the gate is currently open.
    #[inline(always)]
    pub fn is_open(&self) -> bool {
        self.is_open
    }

    /// Current attenuation in positive dB.
    #[inline(always)]
    pub fn gain_reduction_db(&self) -> f32 {
        if self.gain < 1.0 {
            -linear_to_db_approx(self.gain)
        } else {
            0.0
        }
    }

    /// Clear detector, hold counter and gate state. The gate returns to closed.
    pub fn reset(&mut self) {
        self.detector.reset();
        self.is_open = false;
        self.hold_counter = 0;
        self.gain = db_to_linear_approx(-self.range_db);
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
        let open_threshold = self.threshold_db;
        let close_threshold = self.threshold_db - self.hysteresis_db;

        if self.is_open {
            if level_db < close_threshold {
                if self.hold_counter >= self.hold_samples {
                    self.is_open = false;
                    self.hold_counter = 0;
                } else {
                    self.hold_counter += 1;
                }
            } else {
                self.hold_counter = 0;
            }
        } else if level_db >= open_threshold {
            self.is_open = true;
            self.hold_counter = 0;
        }

        let target = if self.is_open {
            1.0
        } else {
            db_to_linear_approx(-self.range_db)
        };
        let coefficient = if target > self.gain {
            self.attack_coef
        } else {
            self.release_coef
        };
        let next_gain = coefficient * self.gain + (1.0 - coefficient) * target;
        self.gain = if !next_gain.is_finite() || next_gain.abs() < 1e-20 {
            0.0
        } else {
            next_gain
        };

        let out_l = main_left * self.gain;
        let out_r = main_right * self.gain;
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

    fn run(gate: &mut SidechainGate, main: &[f32], key: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0; main.len()];
        for index in 0..main.len() {
            output[index] = gate.process_sample_mono(main[index], key[index]);
        }
        output
    }

    #[test]
    fn silence_stays_silent() {
        let mut gate = SidechainGate::new(48_000.0);
        let output = run(&mut gate, &[0.0; 4_096], &[0.0; 4_096]);
        assert!(output.iter().all(|sample| *sample == 0.0));
        assert!(!gate.is_open());
    }

    #[test]
    fn a_loud_key_opens_the_gate() {
        let sample_rate = 48_000.0;
        let main = sine(440.0, sample_rate, 24_000, 0.5);
        let key = sine(100.0, sample_rate, 24_000, 0.8);
        let mut gate = SidechainGate::new(sample_rate);
        gate.set_threshold_db(-30.0);
        gate.set_attack_ms(1.0);

        let output = run(&mut gate, &main, &key);
        assert!(gate.is_open());
        let start = 12_000;
        assert!(
            (rms(&output[start..]) - rms(&main[start..])).abs() < 0.02,
            "the open gate did not pass the main signal"
        );
    }

    #[test]
    fn a_quiet_key_closes_the_gate() {
        let sample_rate = 48_000.0;
        let main = sine(440.0, sample_rate, 24_000, 0.5);
        let key = sine(440.0, sample_rate, 24_000, 0.001);
        let mut gate = SidechainGate::new(sample_rate);
        gate.set_threshold_db(-30.0);
        gate.set_range_db(60.0);

        let output = run(&mut gate, &main, &key);
        assert!(!gate.is_open());
        let start = 12_000;
        assert!(
            rms(&output[start..]) < rms(&main[start..]) * 0.01,
            "the closed gate did not attenuate"
        );
    }

    fn run_gate(hold_ms: f32, silence_samples: usize) -> bool {
        let sample_rate = 48_000.0;
        let loud = sine(100.0, sample_rate, 24_000, 0.8);
        let main = sine(440.0, sample_rate, 24_000, 0.5);
        let mut gate = SidechainGate::new(sample_rate);
        gate.set_threshold_db(-30.0);
        gate.set_hold_ms(hold_ms);
        gate.set_release_ms(1.0);
        // A fast key detector, so the gate's state is decided by the hold rather than by the
        // detector's own decay. With the default 10 ms window the level is still above the close
        // threshold 25 ms after the key stops, and the test would pass with no hold at all.
        gate.set_key_rms_window_ms(0.2);

        for index in 0..loud.len() {
            let _ = gate.process_sample_mono(main[index], loud[index]);
        }
        assert!(gate.is_open());
        for _ in 0..silence_samples {
            let _ = gate.process_sample_mono(0.0, 0.0);
        }
        gate.is_open()
    }

    #[test]
    fn hold_keeps_the_gate_open_after_the_key_stops() {
        // 25 ms of silence with a 50 ms hold: still open.
        assert!(run_gate(50.0, 1_200), "the hold expired too early");
    }

    #[test]
    fn without_hold_the_gate_closes_as_soon_as_the_key_stops() {
        // The control for the test above: with no hold the same 25 ms closes the gate, which is
        // what proves the previous assertion is the hold and not detector lag.
        assert!(!run_gate(0.0, 1_200), "the gate stayed open with no hold");
    }

    #[test]
    fn the_hold_expires_after_its_configured_time() {
        // 50 ms hold, then 100 ms of silence: closed again.
        assert!(!run_gate(50.0, 6_000), "the hold never expired");
    }

    #[test]
    fn the_key_highpass_can_ignore_bass() {
        let sample_rate = 48_000.0;
        let main = sine(440.0, sample_rate, 24_000, 0.5);
        let bass_key = sine(50.0, sample_rate, 24_000, 0.9);
        let mut bass_gate = SidechainGate::new(sample_rate);
        bass_gate.set_threshold_db(-30.0);
        bass_gate.set_key_highpass_hz(1_000.0);
        let _ = run(&mut bass_gate, &main, &bass_key);
        assert!(!bass_gate.is_open(), "bass key opened the gate");

        let treble_key = sine(8_000.0, sample_rate, 24_000, 0.9);
        let mut treble_gate = SidechainGate::new(sample_rate);
        treble_gate.set_threshold_db(-30.0);
        treble_gate.set_key_highpass_hz(1_000.0);
        let _ = run(&mut treble_gate, &main, &treble_key);
        assert!(treble_gate.is_open(), "treble key did not open the gate");
    }

    #[test]
    fn both_channels_receive_the_same_gain() {
        let sample_rate = 48_000.0;
        let key = sine(100.0, sample_rate, 24_000, 0.9);
        let left_input = sine(440.0, sample_rate, 24_000, 0.5);
        let right_input = sine(440.0, sample_rate, 24_000, 0.25);

        let mut left = left_input.clone();
        let mut right = right_input.clone();
        let mut gate = SidechainGate::new(sample_rate);
        gate.set_threshold_db(-30.0);
        gate.process_block_mono_key(&mut left, &mut right, &key);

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

        let mut gate = SidechainGate::new(sample_rate);
        gate.set_threshold_db(-144.0);
        gate.set_hysteresis_db(24.0);
        gate.set_range_db(144.0);
        gate.set_attack_ms(0.001);
        gate.set_release_ms(0.001);
        gate.set_hold_ms(0.0);
        gate.set_key_highpass_hz(1.0);
        gate.set_key_lowpass_hz(sample_rate * 0.49);

        let output = run(&mut gate, &main, &key);
        assert!(output.iter().all(|sample| sample.is_finite()));
        let peak = output.iter().fold(0.0f32, |peak, sample| peak.max(sample.abs()));
        assert!(peak < 2.0, "extreme settings ran away to {peak}");
    }

    #[test]
    fn reset_returns_to_closed() {
        let sample_rate = 48_000.0;
        let main = sine(440.0, sample_rate, 24_000, 0.5);
        let key = sine(100.0, sample_rate, 24_000, 0.9);
        let mut gate = SidechainGate::new(sample_rate);
        gate.set_threshold_db(-30.0);
        let _ = run(&mut gate, &main, &key);
        assert!(gate.is_open());
        gate.reset();
        assert!(!gate.is_open());
        assert!(gate.gain_reduction_db() > 50.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut gate = SidechainGate::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = gate.process_sample(x, -x, r, x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
