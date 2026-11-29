//! Gain staging and automatic loudness/RMS gain compensation utilities.
//!
//! - [`GainStage`]: Click-free smoothed trim stage with polarity invert, mute,
//!   and `calibrate_to_dbfs` helper.
//! - [`AutoGainCompensator`]: Tracks dry and wet RMS levels over a configurable
//!   window and smoothly compensates wet output gain to match dry perceived loudness
//!   (with noise-floor gating and min/max dB clamps).

use crate::synthesis::math_utils::{db_to_linear_approx, linear_to_db_approx};
use crate::synthesis::utils::{ParameterSmoother, Processor};

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

/// Click-free smoothed gain stage with polarity invert and mute.
#[derive(Debug, Clone, Copy)]
pub struct GainStage {
    sample_rate: f32,
    gain_db: f32,
    gain_smoother: ParameterSmoother,
    invert: bool,
    mute: bool,
}

impl Default for GainStage {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl GainStage {
    /// Create a unity-gain stage (`0.0 dB`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        Self {
            sample_rate: sr,
            gain_db: 0.0,
            gain_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
            invert: false,
            mute: false,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current target gain in dB.
    #[inline(always)]
    pub fn gain_db(&self) -> f32 {
        self.gain_db
    }

    /// Set target gain in dB (`-96.0..=36.0`).
    pub fn set_gain_db(&mut self, gain_db: f32) {
        let db = sanitize(gain_db, 0.0, -96.0, 36.0);
        self.gain_db = db;
        self.update_target();
    }

    /// Calibrate gain so a measured signal at `measured_db` lands at `target_db` (e.g. `-18 dBFS`).
    pub fn calibrate_to_dbfs(&mut self, measured_db: f32, target_db: f32) {
        if measured_db.is_finite() && target_db.is_finite() {
            self.set_gain_db(target_db - measured_db);
        }
    }

    /// Invert signal polarity (`180°` phase flip).
    pub fn set_invert(&mut self, invert: bool) {
        self.invert = invert;
        self.update_target();
    }

    /// Mute or unmute output smoothly.
    pub fn set_mute(&mut self, mute: bool) {
        self.mute = mute;
        self.update_target();
    }

    /// Set smoothing time constant in ms (`0.0..=200.0`).
    pub fn set_smoothing_ms(&mut self, ms: f32) {
        self.gain_smoother
            .set_time(self.sample_rate, sanitize(ms, 10.0, 0.0, 200.0));
    }

    /// Reset smoother immediately to the current target gain.
    pub fn reset(&mut self) {
        let target = self.target_linear();
        self.gain_smoother.reset(target);
    }

    #[inline(always)]
    fn target_linear(&self) -> f32 {
        if self.mute || self.gain_db <= -95.9 {
            0.0
        } else {
            let g = db_to_linear_approx(self.gain_db);
            if self.invert { -g } else { g }
        }
    }

    fn update_target(&mut self) {
        self.gain_smoother.set_target(self.target_linear());
    }

    /// Process one mono sample.
    #[inline(always)]
    pub fn process(&mut self, sample: f32) -> f32 {
        let s = if sample.is_finite() { sample } else { 0.0 };
        let g = self.gain_smoother.process_sample();
        s * g
    }

    /// Process one stereo sample pair.
    #[inline(always)]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let l = if left.is_finite() { left } else { 0.0 };
        let r = if right.is_finite() { right } else { 0.0 };
        let g = self.gain_smoother.process_sample();
        (l * g, r * g)
    }

    /// Process a stereo block in place.
    pub fn process_block_stereo(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}

impl Processor for GainStage {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process(sample)
    }
}

/// Real-time, zero-allocation automatic RMS gain compensator.
///
/// Compares dry and wet RMS energy over `window_ms` and smoothly scales the
/// wet signal so perceived loudness matches the dry input, freezing adaptation
/// when the dry level falls below `gate_db`.
#[derive(Debug, Clone, Copy)]
pub struct AutoGainCompensator {
    sample_rate: f32,
    enabled: bool,
    min_gain_db: f32,
    max_gain_db: f32,
    gate_power: f32,
    rms_coef: f32,
    dry_power: f32,
    wet_power: f32,
    comp_gain: ParameterSmoother,
}

impl Default for AutoGainCompensator {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl AutoGainCompensator {
    /// Create a new auto-gain compensator (`150 ms` RMS window, `80 ms` response, `±24 dB` limits).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let gate_lin = db_to_linear_approx(-55.0);
        Self {
            sample_rate: sr,
            enabled: true,
            min_gain_db: -24.0,
            max_gain_db: 24.0,
            gate_power: gate_lin * gate_lin,
            rms_coef: (-1.0 / (0.150 * sr)).exp(),
            dry_power: 0.0,
            wet_power: 0.0,
            comp_gain: ParameterSmoother::new(sr, 80.0, 1.0),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current applied compensation gain in dB.
    #[inline(always)]
    pub fn compensation_db(&self) -> f32 {
        linear_to_db_approx(self.comp_gain.current_value())
    }

    /// Enable or bypass automatic compensation.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.comp_gain.set_target(1.0);
        }
    }

    /// Set compensation gain limits in dB (`-48.0..=48.0`).
    pub fn set_limits_db(&mut self, min_db: f32, max_db: f32) {
        let lo = sanitize(min_db, -24.0, -48.0, 0.0);
        let hi = sanitize(max_db, 24.0, 0.0, 48.0);
        self.min_gain_db = lo;
        self.max_gain_db = hi;
    }

    /// Set silence gate threshold in dBFS (`-96.0..=-10.0`). Below this, compensation freezes.
    pub fn set_gate_db(&mut self, db: f32) {
        let lin = db_to_linear_approx(sanitize(db, -55.0, -96.0, -10.0));
        self.gate_power = lin * lin;
    }

    /// Set RMS averaging window in milliseconds (`5.0..=2000.0`).
    pub fn set_window_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 150.0, 5.0, 2_000.0) * 0.001).max(1e-4);
        self.rms_coef = (-1.0 / (t * self.sample_rate)).exp();
    }

    /// Set gain adjustment smoothing time in milliseconds (`1.0..=1000.0`).
    pub fn set_response_ms(&mut self, ms: f32) {
        self.comp_gain
            .set_time(self.sample_rate, sanitize(ms, 80.0, 1.0, 1_000.0));
    }

    /// Reset RMS integrators and return compensation gain to `0 dB` (`1.0`).
    pub fn reset(&mut self) {
        self.dry_power = 0.0;
        self.wet_power = 0.0;
        self.comp_gain.reset(1.0);
    }

    #[inline(always)]
    fn update_target(&mut self, dry_p: f32, wet_p: f32) -> f32 {
        let c = self.rms_coef;
        self.dry_power = c * self.dry_power + (1.0 - c) * dry_p;
        self.wet_power = c * self.wet_power + (1.0 - c) * wet_p;

        if self.enabled && self.dry_power > self.gate_power && self.wet_power > 1e-18 {
            let ratio = (self.dry_power / self.wet_power).sqrt();
            let db = linear_to_db_approx(ratio).clamp(self.min_gain_db, self.max_gain_db);
            self.comp_gain.set_target(db_to_linear_approx(db));
        }

        self.comp_gain.process_sample()
    }

    /// Compensate a mono `(dry, wet)` pair, returning compensated `wet`.
    #[inline]
    pub fn process_pair(&mut self, dry: f32, wet: f32) -> f32 {
        let d = if dry.is_finite() { dry } else { 0.0 };
        let w = if wet.is_finite() { wet } else { 0.0 };
        let gain = self.update_target(d * d, w * w);
        w * gain
    }

    /// Compensate a stereo `(dry_l, dry_r, wet_l, wet_r)` pair, returning compensated `(wet_l, wet_r)`.
    #[inline]
    pub fn process_pair_stereo(
        &mut self,
        dry_left: f32,
        dry_right: f32,
        wet_left: f32,
        wet_right: f32,
    ) -> (f32, f32) {
        let dl = if dry_left.is_finite() { dry_left } else { 0.0 };
        let dr = if dry_right.is_finite() { dry_right } else { 0.0 };
        let wl = if wet_left.is_finite() { wet_left } else { 0.0 };
        let wr = if wet_right.is_finite() { wet_right } else { 0.0 };
        let dp = 0.5 * (dl * dl + dr * dr);
        let wp = 0.5 * (wl * wl + wr * wr);
        let gain = self.update_target(dp, wp);
        (wl * gain, wr * gain)
    }

    /// Wrap a mono closure `f(input) -> wet` and return loudness-matched output.
    #[inline]
    pub fn process_sample_with<F>(&mut self, input: f32, mut f: F) -> f32
    where
        F: FnMut(f32) -> f32,
    {
        let wet = f(input);
        self.process_pair(input, wet)
    }

    /// Wrap a stereo closure `f(left, right) -> (wet_l, wet_r)` and return loudness-matched output.
    #[inline]
    pub fn process_stereo_with<F>(&mut self, left: f32, right: f32, mut f: F) -> (f32, f32)
    where
        F: FnMut(f32, f32) -> (f32, f32),
    {
        let (wl, wr) = f(left, right);
        self.process_pair_stereo(left, right, wl, wr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|s| s * s).sum::<f32>() / buf.len() as f32).sqrt()
    }

    #[test]
    fn gain_stage_applies_db_invert_and_mute() {
        let mut gs = GainStage::new(48_000.0);
        gs.set_smoothing_ms(0.0);
        gs.set_gain_db(6.0);
        gs.reset();
        let y = gs.process(0.5);
        assert!((y - 0.5 * db_to_linear_approx(6.0)).abs() < 1e-4);

        gs.set_invert(true);
        gs.reset();
        assert!(gs.process(0.5) < 0.0);

        gs.set_mute(true);
        gs.reset();
        assert_eq!(gs.process(0.5), 0.0);
    }

    #[test]
    fn auto_gain_matches_dry_rms_for_boost_and_cut() {
        let sr = 48_000.0;
        for gain_factor in [4.0f32, 0.25f32] {
            let mut agc = AutoGainCompensator::new(sr);
            agc.set_window_ms(50.0);
            agc.set_response_ms(30.0);

            let mut dry_buf = Vec::with_capacity(24_000);
            let mut out_buf = Vec::with_capacity(24_000);
            for i in 0..24_000 {
                let x = (TAU * 440.0 * i as f32 / sr).sin() * 0.25;
                dry_buf.push(x);
                out_buf.push(agc.process_sample_with(x, |s| s * gain_factor));
            }
            let dry_rms = rms(&dry_buf[16_000..]);
            let out_rms = rms(&out_buf[16_000..]);
            let err_db = 20.0 * (out_rms / dry_rms).log10();
            assert!(
                err_db.abs() < 0.5,
                "factor {gain_factor}: RMS mismatch {err_db} dB"
            );
        }
    }

    #[test]
    fn auto_gain_freezes_on_silence() {
        let sr = 48_000.0;
        let mut agc = AutoGainCompensator::new(sr);
        for i in 0..48_000 {
            let x = (TAU * 440.0 * i as f32 / sr).sin() * 0.3;
            agc.process_pair(x, x * 2.0);
        }
        let held_db = agc.compensation_db();
        for _ in 0..24_000 {
            agc.process_pair(0.0, 0.0);
        }
        assert!((agc.compensation_db() - held_db).abs() < 0.1);
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut agc = AutoGainCompensator::new(48_000.0);
        agc.set_limits_db(f32::NAN, f32::INFINITY);
        agc.set_gate_db(f32::NEG_INFINITY);
        agc.set_window_ms(f32::NAN);
        agc.set_response_ms(f32::NAN);

        for _ in 0..256 {
            let (l, r) = agc.process_pair_stereo(f32::NAN, 1e4, f32::INFINITY, -1e4);
            assert!(l.is_finite() && r.is_finite());
        }

        agc.reset();
        assert_eq!(agc.compensation_db(), 0.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut gs = GainStage::new(48_000.0);
        let mut agc = AutoGainCompensator::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (gl, gr) = gs.process_stereo(x, -x);
            let (al, ar) = agc.process_pair_stereo(x, -x, gl, gr);
            assert!(gl.is_finite() && gr.is_finite() && al.is_finite() && ar.is_finite());
        }
    }
}
