//! Dual-envelope fast/slow transient splitter.
//!
//! Splits incoming mono or stereo-linked audio into complementary `transient` and
//! `sustain` (residual) output paths using fast and slow asymmetric peak-envelope
//! followers. The raw split obeys `transient + sustain == input` identically at unity
//! gains, while independent smoothed transient and sustain gains allow sculptural
//! shaping or isolated monitoring.

use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::utils::{ParameterSmoother, Processor};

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
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if x.abs() < 1e-20 {
        0.0
    } else {
        x
    }
}

#[inline(always)]
fn time_ms_to_coef(ms: f32, sample_rate: f32) -> f32 {
    if ms <= 0.0 {
        0.0
    } else {
        (-1.0 / (ms * 0.001 * sample_rate)).exp()
    }
}

/// Mono split frame containing complementary transient and sustain samples.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SplitFrame {
    pub transient: f32,
    pub sustain: f32,
}

/// Stereo split frame containing complementary left/right transient and sustain samples.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StereoSplitFrame {
    pub transient_left: f32,
    pub transient_right: f32,
    pub sustain_left: f32,
    pub sustain_right: f32,
}

/// Output routing when [`TransientSplitter`] is driven as a mono [`Processor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SplitterMonitor {
    /// Output `transient * transient_gain + sustain * sustain_gain`.
    #[default]
    Recombined,
    /// Output only `transient * transient_gain`.
    TransientOnly,
    /// Output only `sustain * sustain_gain`.
    SustainOnly,
}

/// Real-time, zero-allocation dual-envelope transient/sustain splitter.
#[derive(Debug, Clone)]
pub struct TransientSplitter {
    sample_rate: f32,

    fast_attack_coef: f32,
    fast_release_coef: f32,
    slow_attack_coef: f32,
    slow_release_coef: f32,
    mask_coef: f32,

    fast_env: f32,
    slow_env: f32,
    mask: f32,

    sensitivity: f32,
    threshold_lin: f32,
    transient_gain: ParameterSmoother,
    sustain_gain: ParameterSmoother,
    monitor: SplitterMonitor,
}

impl Default for TransientSplitter {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl TransientSplitter {
    /// Create a transient splitter with musical defaults (`fast = 0.5/15 ms`, `slow = 15/120 ms`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let mut splitter = Self {
            sample_rate: sr,
            fast_attack_coef: 0.0,
            fast_release_coef: 0.0,
            slow_attack_coef: 0.0,
            slow_release_coef: 0.0,
            mask_coef: 0.0,
            fast_env: 0.0,
            slow_env: 0.0,
            mask: 0.0,
            sensitivity: 1.5,
            threshold_lin: db_to_linear_approx(-60.0),
            transient_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            sustain_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            monitor: SplitterMonitor::Recombined,
        };
        splitter.set_fast_envelope_ms(0.5, 15.0);
        splitter.set_slow_envelope_ms(15.0, 120.0);
        splitter.set_mask_smoothing_ms(1.5);
        splitter
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current smoothed transient mask in `0.0..=1.0`.
    #[inline(always)]
    pub fn current_transient_mask(&self) -> f32 {
        self.mask
    }

    /// Current fast envelope follower value.
    #[inline(always)]
    pub fn fast_envelope(&self) -> f32 {
        self.fast_env
    }

    /// Current slow envelope follower value.
    #[inline(always)]
    pub fn slow_envelope(&self) -> f32 {
        self.slow_env
    }

    /// Set fast envelope attack and release times in ms (`0.01..=500.0`).
    pub fn set_fast_envelope_ms(&mut self, attack_ms: f32, release_ms: f32) {
        let a = sanitize(attack_ms, 0.5, 0.01, 500.0);
        let r = sanitize(release_ms, 15.0, 0.1, 1000.0);
        self.fast_attack_coef = time_ms_to_coef(a, self.sample_rate);
        self.fast_release_coef = time_ms_to_coef(r, self.sample_rate);
    }

    /// Set slow envelope attack and release times in ms (`0.5..=2000.0`).
    pub fn set_slow_envelope_ms(&mut self, attack_ms: f32, release_ms: f32) {
        let a = sanitize(attack_ms, 15.0, 0.5, 2000.0);
        let r = sanitize(release_ms, 120.0, 1.0, 5000.0);
        self.slow_attack_coef = time_ms_to_coef(a, self.sample_rate);
        self.slow_release_coef = time_ms_to_coef(r, self.sample_rate);
    }

    /// Set transient detection sensitivity (`0.1..=10.0`, default `1.5`).
    pub fn set_sensitivity(&mut self, sensitivity: f32) {
        self.sensitivity = sanitize(sensitivity, 1.5, 0.1, 10.0);
    }

    /// Set minimum detector level threshold in dBFS (`-96.0..=0.0`).
    pub fn set_threshold_db(&mut self, db: f32) {
        self.threshold_lin = db_to_linear_approx(sanitize(db, -60.0, -96.0, 0.0));
    }

    /// Set mask smoothing time in ms (`0.0..=30.0`).
    pub fn set_mask_smoothing_ms(&mut self, ms: f32) {
        let m = sanitize(ms, 1.5, 0.0, 30.0);
        self.mask_coef = time_ms_to_coef(m, self.sample_rate);
    }

    /// Set transient path output gain in dB (`-60.0..=24.0`).
    pub fn set_transient_gain_db(&mut self, db: f32) {
        self.transient_gain
            .set_target(db_to_linear_approx(sanitize(db, 0.0, -60.0, 24.0)));
    }

    /// Set sustain path output gain in dB (`-60.0..=24.0`).
    pub fn set_sustain_gain_db(&mut self, db: f32) {
        self.sustain_gain
            .set_target(db_to_linear_approx(sanitize(db, 0.0, -60.0, 24.0)));
    }

    /// Select output routing for [`Processor::process_sample`].
    pub fn set_monitor(&mut self, mode: SplitterMonitor) {
        self.monitor = mode;
    }

    /// Clear all envelope and mask state.
    pub fn reset(&mut self) {
        self.fast_env = 0.0;
        self.slow_env = 0.0;
        self.mask = 0.0;
    }

    #[inline(always)]
    fn step_detector(&mut self, abs_key: f32) -> f32 {
        let fast_coef = if abs_key > self.fast_env {
            self.fast_attack_coef
        } else {
            self.fast_release_coef
        };
        self.fast_env = flush_denormal(abs_key + fast_coef * (self.fast_env - abs_key));

        let slow_coef = if abs_key > self.slow_env {
            self.slow_attack_coef
        } else {
            self.slow_release_coef
        };
        self.slow_env = flush_denormal(abs_key + slow_coef * (self.slow_env - abs_key));

        let raw_mask = if self.fast_env <= self.threshold_lin {
            0.0
        } else {
            let excess = (self.fast_env - self.slow_env).max(0.0);
            let ratio = excess / (self.fast_env + 1e-6);
            (ratio * self.sensitivity).clamp(0.0, 1.0)
        };

        self.mask = flush_denormal(raw_mask + self.mask_coef * (self.mask - raw_mask));
        self.mask
    }

    /// Process one mono sample into complementary `transient` and `sustain` outputs.
    #[inline(always)]
    pub fn process_split(&mut self, sample: f32) -> SplitFrame {
        let x = sanitize_sample(sample);
        let m = self.step_detector(x.abs());
        let tg = self.transient_gain.process_sample();
        let sg = self.sustain_gain.process_sample();
        SplitFrame {
            transient: x * m * tg,
            sustain: x * (1.0 - m) * sg,
        }
    }

    /// Process a mono block into separate `transient_out` and `sustain_out` slices.
    pub fn process_block_split(
        &mut self,
        input: &[f32],
        transient_out: &mut [f32],
        sustain_out: &mut [f32],
    ) {
        let n = input.len().min(transient_out.len()).min(sustain_out.len());
        for i in 0..n {
            let split = self.process_split(input[i]);
            transient_out[i] = split.transient;
            sustain_out[i] = split.sustain;
        }
    }

    /// Process a stereo pair using stereo-linked detection (`max(|L|, |R|)`).
    #[inline(always)]
    pub fn process_stereo_split(&mut self, left: f32, right: f32) -> StereoSplitFrame {
        let l = sanitize_sample(left);
        let r = sanitize_sample(right);
        let m = self.step_detector(l.abs().max(r.abs()));
        let tg = self.transient_gain.process_sample();
        let sg = self.sustain_gain.process_sample();
        StereoSplitFrame {
            transient_left: l * m * tg,
            transient_right: r * m * tg,
            sustain_left: l * (1.0 - m) * sg,
            sustain_right: r * (1.0 - m) * sg,
        }
    }

    /// Process a stereo pair and return the recombined `(left, right)` output.
    #[inline(always)]
    pub fn process_stereo_recombined(&mut self, left: f32, right: f32) -> (f32, f32) {
        let f = self.process_stereo_split(left, right);
        match self.monitor {
            SplitterMonitor::Recombined => (
                f.transient_left + f.sustain_left,
                f.transient_right + f.sustain_right,
            ),
            SplitterMonitor::TransientOnly => (f.transient_left, f.transient_right),
            SplitterMonitor::SustainOnly => (f.sustain_left, f.sustain_right),
        }
    }
}

impl Processor for TransientSplitter {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let f = self.process_split(sample);
        match self.monitor {
            SplitterMonitor::Recombined => f.transient + f.sustain,
            SplitterMonitor::TransientOnly => f.transient,
            SplitterMonitor::SustainOnly => f.sustain,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn rms(xs: &[f32]) -> f32 {
        (xs.iter().map(|&x| x * x).sum::<f32>() / xs.len().max(1) as f32).sqrt()
    }

    #[test]
    fn silence_and_dc_stay_finite_and_dc_settles_to_sustain() {
        let mut ts = TransientSplitter::new(48_000.0);
        for _ in 0..2048 {
            let f = ts.process_split(0.0);
            assert!(f.transient == 0.0 && f.sustain == 0.0);
        }
        ts.reset();
        for i in 0..24_000 {
            let f = ts.process_split(0.5);
            assert!(f.transient.is_finite() && f.sustain.is_finite());
            if i > 20_000 {
                assert!(f.transient.abs() < 0.05 && (f.sustain - 0.5).abs() < 0.05);
            }
        }
    }

    #[test]
    fn unity_gains_reconstruct_input_identically() {
        let sr = 48_000.0;
        let mut ts = TransientSplitter::new(sr);
        for i in 0..4096 {
            let x = (TAU * 330.0 * i as f32 / sr).sin() * if i < 200 { 1.0 } else { 0.3 };
            let f = ts.process_split(x);
            assert!((f.transient + f.sustain - x).abs() < 1e-6);
        }
    }

    #[test]
    fn attack_routes_to_transient_and_steady_tail_to_sustain() {
        let sr = 48_000.0;
        let mut ts = TransientSplitter::new(sr);
        ts.set_sensitivity(2.0);

        let mut trans = Vec::with_capacity(24_000);
        let mut sust = Vec::with_capacity(24_000);
        for i in 0..24_000 {
            let x = if i >= 4000 && i < 4800 {
                (TAU * 1000.0 * i as f32 / sr).sin() * 0.9
            } else if i >= 4800 {
                (TAU * 1000.0 * i as f32 / sr).sin() * 0.3
            } else {
                0.0
            };
            let f = ts.process_split(x);
            trans.push(f.transient);
            sust.push(f.sustain);
        }

        let atk_trans = rms(&trans[4000..4400]);
        let tail_trans = rms(&trans[16_000..24_000]);
        let tail_sust = rms(&sust[16_000..24_000]);
        assert!(atk_trans > tail_trans * 4.0, "attack transient did not stand out");
        assert!(tail_sust > tail_trans * 5.0, "steady tail did not route to sustain");
    }

    #[test]
    fn stereo_linking_preserves_channel_balance() {
        let mut ts = TransientSplitter::new(48_000.0);
        for _ in 0..512 {
            let f = ts.process_stereo_split(0.8, 0.2);
            if f.transient_left.abs() > 1e-4 {
                let ratio = f.transient_left / f.transient_right;
                assert!((ratio - 4.0).abs() < 1e-4, "stereo ratio drifted: {ratio}");
            }
        }
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut ts = TransientSplitter::new(48_000.0);
        ts.set_fast_envelope_ms(f32::NAN, f32::INFINITY);
        ts.set_slow_envelope_ms(f32::NEG_INFINITY, f32::NAN);
        ts.set_sensitivity(f32::NAN);
        ts.set_threshold_db(f32::NAN);
        ts.set_mask_smoothing_ms(f32::NAN);
        ts.set_transient_gain_db(f32::NAN);
        ts.set_sustain_gain_db(f32::NAN);

        let mut seed = 0x3141_5926_5358_9793u64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let s = if i % 137 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            let f = ts.process_split(s);
            assert!(f.transient.is_finite() && f.sustain.is_finite());
        }
    }
}
