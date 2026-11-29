//! Independent mid/side gain and monitoring.
//!
//! [`MidSideProcessor`] encodes a stereo pair, applies a smoothed gain to the mid and side
//! components separately, and decodes again. Because the two gains are independent, it can boost
//! the centre without touching the stereo image, widen the sides without changing the mono sum, or
//! solo either component for inspection.
//!
//! # Allocation
//!
//! The processor is a handful of scalars and two [`ParameterSmoother`]s. Construction performs no
//! allocation and processing is allocation-free.

use super::codec::{MidSideCodec, MidSideFrame};
use crate::synthesis::math_utils::{db_to_linear_approx, linear_to_db_approx};
use crate::synthesis::utils::ParameterSmoother;

/// Independent mid/side gain stage.
#[derive(Debug, Clone, Copy)]
pub struct MidSideProcessor {
    sample_rate: f32,
    mid_gain: ParameterSmoother,
    side_gain: ParameterSmoother,
    mid_solo: bool,
    side_solo: bool,
}

impl Default for MidSideProcessor {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl MidSideProcessor {
    /// Build a processor at unity gain on both components.
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate,
            mid_gain: ParameterSmoother::new(sample_rate, 10.0, 1.0),
            side_gain: ParameterSmoother::new(sample_rate, 10.0, 1.0),
            mid_solo: false,
            side_solo: false,
        }
    }

    /// Sample rate.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Set the mid gain in dB, smoothed over roughly 10 ms.
    pub fn set_mid_gain_db(&mut self, gain_db: f32) {
        self.mid_gain
            .set_target(db_to_linear_approx(gain_db.clamp(-96.0, 24.0)));
    }

    /// Set the side gain in dB, smoothed over roughly 10 ms.
    pub fn set_side_gain_db(&mut self, gain_db: f32) {
        self.side_gain
            .set_target(db_to_linear_approx(gain_db.clamp(-96.0, 24.0)));
    }

    /// Set both gains at once.
    pub fn set_gains_db(&mut self, mid_db: f32, side_db: f32) {
        self.set_mid_gain_db(mid_db);
        self.set_side_gain_db(side_db);
    }

    /// Current mid gain in dB.
    #[inline(always)]
    pub fn mid_gain_db(&self) -> f32 {
        linear_to_db_approx(self.mid_gain.current_value())
    }

    /// Current side gain in dB.
    #[inline(always)]
    pub fn side_gain_db(&self) -> f32 {
        linear_to_db_approx(self.side_gain.current_value())
    }

    /// Solo the mid component, muting the side.
    pub fn set_mid_solo(&mut self, solo: bool) {
        self.mid_solo = solo;
    }

    /// Solo the side component, muting the mid.
    pub fn set_side_solo(&mut self, solo: bool) {
        self.side_solo = solo;
    }

    /// Whether the mid component is audible (not muted by a side solo).
    #[inline(always)]
    pub fn mid_active(&self) -> bool {
        !self.side_solo || self.mid_solo
    }

    /// Whether the side component is audible (not muted by a mid solo).
    #[inline(always)]
    pub fn side_active(&self) -> bool {
        !self.mid_solo || self.side_solo
    }

    /// Clear solo state and return both gains to unity immediately.
    pub fn reset(&mut self) {
        self.mid_solo = false;
        self.side_solo = false;
        self.mid_gain.reset(1.0);
        self.side_gain.reset(1.0);
    }

    /// Process one explicit mid/side frame.
    #[inline]
    pub fn process_frame(&mut self, frame: MidSideFrame) -> MidSideFrame {
        let mid_gain = self.mid_gain.process_sample();
        let side_gain = self.side_gain.process_sample();
        let m_in = if frame.mid.is_finite() { frame.mid } else { 0.0 };
        let s_in = if frame.side.is_finite() { frame.side } else { 0.0 };
        let mid = if self.mid_active() {
            m_in * mid_gain
        } else {
            0.0
        };
        let side = if self.side_active() {
            s_in * side_gain
        } else {
            0.0
        };
        MidSideFrame::new(mid, side)
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let codec = MidSideCodec::new();
        let frame = self.process_frame(codec.encode(left, right));
        frame.decode()
    }

    /// Process a stereo block in place.
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (left_sample, right_sample) in left.iter_mut().zip(right.iter_mut()) {
            let (out_left, out_right) = self.process_stereo(*left_sample, *right_sample);
            *left_sample = out_left;
            *right_sample = out_right;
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

    fn run(
        processor: &mut MidSideProcessor,
        left: &[f32],
        right: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let mut output_left = vec![0.0; left.len()];
        let mut output_right = vec![0.0; right.len()];
        for index in 0..left.len() {
            let (l, r) = processor.process_stereo(left[index], right[index]);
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
    fn unity_gain_is_transparent() {
        let sample_rate = 48_000.0;
        let left = sine(440.0, sample_rate, 4_096, 0.5);
        let right = sine(660.0, sample_rate, 4_096, 0.25);
        let mut processor = MidSideProcessor::new(sample_rate);
        let (out_left, out_right) = run(&mut processor, &left, &right);
        for index in 0..left.len() {
            assert!((out_left[index] - left[index]).abs() < 1e-6);
            assert!((out_right[index] - right[index]).abs() < 1e-6);
        }
    }

    #[test]
    fn mid_gain_only_changes_the_mid_component() {
        let sample_rate = 48_000.0;
        let left = sine(440.0, sample_rate, 24_000, 0.4);
        let right = sine(880.0, sample_rate, 24_000, 0.2);

        let mut plain = MidSideProcessor::new(sample_rate);
        let (plain_left, plain_right) = run(&mut plain, &left, &right);
        let plain_mid = mid_of(&plain_left, &plain_right);
        let plain_side = side_of(&plain_left, &plain_right);

        let mut boosted = MidSideProcessor::new(sample_rate);
        boosted.set_mid_gain_db(6.0);
        let (boosted_left, boosted_right) = run(&mut boosted, &left, &right);
        let boosted_mid = mid_of(&boosted_left, &boosted_right);
        let boosted_side = side_of(&boosted_left, &boosted_right);

        let start = 9_600;
        assert!(rms(&boosted_mid[start..]) > rms(&plain_mid[start..]) * 1.8);
        assert!(
            (rms(&boosted_side[start..]) - rms(&plain_side[start..])).abs() < 1e-4,
            "mid gain leaked into the side"
        );
    }

    #[test]
    fn side_gain_only_changes_the_side_component() {
        let sample_rate = 48_000.0;
        let left = sine(440.0, sample_rate, 24_000, 0.4);
        let right = sine(880.0, sample_rate, 24_000, 0.2);

        let mut plain = MidSideProcessor::new(sample_rate);
        let (plain_left, plain_right) = run(&mut plain, &left, &right);
        let plain_mid = mid_of(&plain_left, &plain_right);
        let plain_side = side_of(&plain_left, &plain_right);

        let mut boosted = MidSideProcessor::new(sample_rate);
        boosted.set_side_gain_db(6.0);
        let (boosted_left, boosted_right) = run(&mut boosted, &left, &right);
        let boosted_mid = mid_of(&boosted_left, &boosted_right);
        let boosted_side = side_of(&boosted_left, &boosted_right);

        let start = 9_600;
        assert!(rms(&boosted_side[start..]) > rms(&plain_side[start..]) * 1.8);
        assert!(
            (rms(&boosted_mid[start..]) - rms(&plain_mid[start..])).abs() < 1e-4,
            "side gain leaked into the mid"
        );
    }

    #[test]
    fn mid_solo_silences_the_side() {
        let sample_rate = 48_000.0;
        let left = sine(440.0, sample_rate, 4_096, 0.4);
        let right = sine(880.0, sample_rate, 4_096, 0.2);
        let mut processor = MidSideProcessor::new(sample_rate);
        processor.set_mid_solo(true);
        let (out_left, out_right) = run(&mut processor, &left, &right);
        assert!(!processor.side_active());
        for index in 0..out_left.len() {
            assert!((out_left[index] - out_right[index]).abs() < 1e-6);
        }
        // The remaining output must be the mid signal, not silence.
        let expected = mid_of(&left, &right);
        assert!(
            (rms(&out_left) - rms(&expected)).abs() < 0.01 * rms(&expected),
            "mid solo lost the mid: {} vs {}",
            rms(&out_left),
            rms(&expected)
        );
    }

    #[test]
    fn side_solo_silences_the_mid() {
        let sample_rate = 48_000.0;
        let left = sine(440.0, sample_rate, 4_096, 0.4);
        let right = sine(880.0, sample_rate, 4_096, 0.2);
        let mut processor = MidSideProcessor::new(sample_rate);
        processor.set_side_solo(true);
        let (out_left, out_right) = run(&mut processor, &left, &right);
        assert!(!processor.mid_active());
        for index in 0..out_left.len() {
            assert!((out_left[index] + out_right[index]).abs() < 1e-6);
        }
        // The remaining output must be the side signal, not silence.
        let expected = side_of(&left, &right);
        assert!(
            (rms(&out_left) - rms(&expected)).abs() < 0.01 * rms(&expected),
            "side solo lost the side: {} vs {}",
            rms(&out_left),
            rms(&expected)
        );
    }

    #[test]
    fn soloing_both_components_is_a_passthrough() {
        let sample_rate = 48_000.0;
        let left = sine(440.0, sample_rate, 4_096, 0.4);
        let right = sine(880.0, sample_rate, 4_096, 0.2);
        let mut processor = MidSideProcessor::new(sample_rate);
        processor.set_mid_solo(true);
        processor.set_side_solo(true);
        let (out_left, out_right) = run(&mut processor, &left, &right);
        for index in 0..left.len() {
            assert!((out_left[index] - left[index]).abs() < 1e-6);
            assert!((out_right[index] - right[index]).abs() < 1e-6);
        }
    }

    #[test]
    fn gain_changes_are_smoothed() {
        let mut processor = MidSideProcessor::new(48_000.0);
        processor.set_mid_gain_db(12.0);
        let _ = processor.process_frame(MidSideFrame::new(1.0, 0.0));
        assert!(
            processor.mid_gain_db() < 1.0,
            "the gain jumped immediately to {} dB",
            processor.mid_gain_db()
        );
    }

    #[test]
    fn the_block_api_matches_the_sample_api() {
        let sample_rate = 48_000.0;
        let left = sine(440.0, sample_rate, 1_024, 0.4);
        let right = sine(660.0, sample_rate, 1_024, 0.2);

        let mut block_processor = MidSideProcessor::new(sample_rate);
        block_processor.set_gains_db(3.0, -3.0);
        let mut block_left = left.clone();
        let mut block_right = right.clone();
        block_processor.process_block(&mut block_left, &mut block_right);

        let mut sample_processor = MidSideProcessor::new(sample_rate);
        sample_processor.set_gains_db(3.0, -3.0);
        for index in 0..left.len() {
            let (l, r) = sample_processor.process_stereo(left[index], right[index]);
            assert!((block_left[index] - l).abs() < 1e-6);
            assert!((block_right[index] - r).abs() < 1e-6);
        }
    }

    #[test]
    fn extreme_gains_stay_finite() {
        let mut processor = MidSideProcessor::new(48_000.0);
        processor.set_gains_db(24.0, 24.0);
        for index in 0..4_096 {
            let value = if index % 2 == 0 { 1e20 } else { -1e20 };
            let (left, right) = processor.process_stereo(value, -value);
            assert!(left.is_finite());
            assert!(right.is_finite());
        }
    }

    #[test]
    fn reset_returns_to_unity_without_solo() {
        let mut processor = MidSideProcessor::new(48_000.0);
        processor.set_mid_gain_db(6.0);
        processor.set_mid_solo(true);
        let _ = processor.process_stereo(0.5, -0.5);
        processor.reset();
        assert!(!processor.mid_solo);
        assert!(!processor.side_solo);
        assert!(processor.mid_active());
        assert!(processor.side_active());
        assert!((processor.mid_gain_db()).abs() < 1e-5);
        assert!((processor.side_gain_db()).abs() < 1e-5);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut proc = MidSideProcessor::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = proc.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
