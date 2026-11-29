//! Loudness-aware ITU-R BS.1770 K-weighted auto gain stager.
//!
//! Computes momentary (400 ms) and short-term (3000 ms) K-weighted loudness using
//! sample-rate-invariant `f64` biquads and pre-allocated circular power windows.
//! Supports both:
//! - [`GainStageMode::ReferenceMatch`]: matches processed/wet loudness to an
//!   unprocessed/dry reference stream so plugins/chains can be auditioned at equal loudness.
//! - [`GainStageMode::TargetLufs`]: levels an incoming stream toward a configured
//!   target LUFS without pumping, via a silence gate, deadband tolerance, and
//!   asymmetric slew-rate-limited gain smoothing.

use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::utils::Processor;
use std::f64::consts::PI;

const SILENCE_LUFS: f32 = -144.0;
const LOUDNESS_OFFSET: f64 = -0.691;

// ITU-R BS.1770-4 prototype filter parameters
const SHELF_FREQUENCY: f64 = 1681.974_5;
const SHELF_GAIN_DB: f64 = 3.999_84;
const SHELF_Q: f64 = 0.707_175_2;
const HIGHPASS_FREQUENCY: f64 = 38.135_47;
const HIGHPASS_Q: f64 = 0.500_327;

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
fn flush_denormal_f64(x: f64) -> f64 {
    if x.abs() < 1e-30 {
        0.0
    } else {
        x
    }
}

/// Operating mode for [`AutoGainStager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GainStageMode {
    /// Match the processed/wet stream loudness to the dry/reference stream loudness.
    #[default]
    ReferenceMatch,
    /// Match the stream loudness to a fixed target LUFS.
    TargetLufs,
}

/// Loudness integration window used for gain computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoudnessWindow {
    /// 400 ms momentary window.
    Momentary,
    /// 3000 ms short-term window.
    ShortTerm,
    /// Weighted blend (`0.35 * momentary + 0.65 * short_term`) for responsive yet steady tracking.
    #[default]
    Hybrid,
}

#[derive(Debug, Clone, Copy, Default)]
struct Biquad64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad64 {
    fn high_shelf(sample_rate: f64, freq_hz: f64, gain_db: f64, q: f64) -> Self {
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz.clamp(10.0, sample_rate * 0.45) / sample_rate;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0;

        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn high_pass(sample_rate: f64, freq_hz: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * freq_hz.clamp(5.0, sample_rate * 0.45) / sample_rate;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        let b0 = 0.5 * (1.0 + cos_w0) * inv_a0;
        let b1 = -(1.0 + cos_w0) * inv_a0;
        Self {
            b0,
            b1,
            b2: b0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline(always)]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = flush_denormal_f64(self.b1 * x - self.a1 * y + self.z2);
        self.z2 = flush_denormal_f64(self.b2 * x - self.a2 * y);
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Pre-allocated circular sliding mean-square power window with periodic drift resync.
#[derive(Debug, Clone)]
struct SlidingPowerWindow {
    buf: Vec<f64>,
    idx: usize,
    filled: usize,
    sum: f64,
    resync_counter: u32,
}

impl SlidingPowerWindow {
    fn new(len: usize) -> Self {
        let len = len.max(1);
        Self {
            buf: vec![0.0; len],
            idx: 0,
            filled: 0,
            sum: 0.0,
            resync_counter: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, power: f64) -> f64 {
        let old = self.buf[self.idx];
        self.buf[self.idx] = power;
        self.sum = (self.sum - old + power).max(0.0);
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        if self.filled < self.buf.len() {
            self.filled += 1;
        }
        self.resync_counter += 1;
        if self.resync_counter >= 4096 {
            self.resync_counter = 0;
            self.sum = self.buf.iter().sum::<f64>().max(0.0);
        }
        self.sum / (self.filled.max(1) as f64)
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
        self.filled = 0;
        self.sum = 0.0;
        self.resync_counter = 0;
    }
}

#[derive(Debug, Clone)]
struct KWeightedChannelMeter {
    shelf_l: Biquad64,
    shelf_r: Biquad64,
    hp_l: Biquad64,
    hp_r: Biquad64,
    momentary: SlidingPowerWindow,
    short_term: SlidingPowerWindow,
    last_momentary_lufs: f32,
    last_short_term_lufs: f32,
}

impl KWeightedChannelMeter {
    fn new(sample_rate: f32) -> Self {
        let sr = sample_rate as f64;
        let m_len = ((0.400 * sr).round() as usize).max(1);
        let s_len = ((3.000 * sr).round() as usize).max(1);
        Self {
            shelf_l: Biquad64::high_shelf(sr, SHELF_FREQUENCY, SHELF_GAIN_DB, SHELF_Q),
            shelf_r: Biquad64::high_shelf(sr, SHELF_FREQUENCY, SHELF_GAIN_DB, SHELF_Q),
            hp_l: Biquad64::high_pass(sr, HIGHPASS_FREQUENCY, HIGHPASS_Q),
            hp_r: Biquad64::high_pass(sr, HIGHPASS_FREQUENCY, HIGHPASS_Q),
            momentary: SlidingPowerWindow::new(m_len),
            short_term: SlidingPowerWindow::new(s_len),
            last_momentary_lufs: SILENCE_LUFS,
            last_short_term_lufs: SILENCE_LUFS,
        }
    }

    #[inline(always)]
    fn push_stereo(&mut self, left: f32, right: f32) {
        let kl = self.hp_l.process(self.shelf_l.process(left as f64));
        let kr = self.hp_r.process(self.shelf_r.process(right as f64));
        let power = 0.5 * (kl * kl + kr * kr);
        let m_mean = self.momentary.push(power);
        let s_mean = self.short_term.push(power);
        self.last_momentary_lufs = power_to_lufs(m_mean);
        self.last_short_term_lufs = power_to_lufs(s_mean);
    }

    #[inline(always)]
    fn lufs(&self, window: LoudnessWindow) -> f32 {
        match window {
            LoudnessWindow::Momentary => self.last_momentary_lufs,
            LoudnessWindow::ShortTerm => self.last_short_term_lufs,
            LoudnessWindow::Hybrid => {
                if self.last_momentary_lufs <= SILENCE_LUFS + 0.1
                    && self.last_short_term_lufs <= SILENCE_LUFS + 0.1
                {
                    SILENCE_LUFS
                } else {
                    0.35 * self.last_momentary_lufs + 0.65 * self.last_short_term_lufs
                }
            }
        }
    }

    fn reset(&mut self) {
        self.shelf_l.reset();
        self.shelf_r.reset();
        self.hp_l.reset();
        self.hp_r.reset();
        self.momentary.reset();
        self.short_term.reset();
        self.last_momentary_lufs = SILENCE_LUFS;
        self.last_short_term_lufs = SILENCE_LUFS;
    }
}

#[inline(always)]
fn power_to_lufs(mean_power: f64) -> f32 {
    if mean_power <= 1e-14 {
        SILENCE_LUFS
    } else {
        (LOUDNESS_OFFSET + 10.0 * mean_power.log10()) as f32
    }
}

/// Real-time, zero-allocation ITU-R BS.1770 K-weighted loudness-aware auto gain stager.
#[derive(Debug, Clone)]
pub struct AutoGainStager {
    sample_rate: f32,
    mode: GainStageMode,
    window: LoudnessWindow,

    wet_meter: KWeightedChannelMeter,
    ref_meter: KWeightedChannelMeter,

    target_lufs: f32,
    gate_threshold_lufs: f32,
    tolerance_lu: f32,
    max_boost_db: f32,
    max_cut_db: f32,
    max_boost_step_db: f32,
    max_cut_step_db: f32,
    smoothing_coef: f32,

    current_gain_db: f32,
    is_gated: bool,
    freeze: bool,
}

impl Default for AutoGainStager {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl AutoGainStager {
    /// Create an [`AutoGainStager`] in [`GainStageMode::ReferenceMatch`] with anti-pumping defaults.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 768_000.0);
        let mut stager = Self {
            sample_rate: sr,
            mode: GainStageMode::ReferenceMatch,
            window: LoudnessWindow::Hybrid,
            wet_meter: KWeightedChannelMeter::new(sr),
            ref_meter: KWeightedChannelMeter::new(sr),
            target_lufs: -14.0,
            gate_threshold_lufs: -55.0,
            tolerance_lu: 0.5,
            max_boost_db: 18.0,
            max_cut_db: 24.0,
            max_boost_step_db: 0.0,
            max_cut_step_db: 0.0,
            smoothing_coef: 0.0,
            current_gain_db: 0.0,
            is_gated: true,
            freeze: false,
        };
        stager.set_slew_rates_db_per_sec(6.0, 12.0);
        stager.set_smoothing_ms(250.0);
        stager
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current applied gain compensation in dB.
    #[inline(always)]
    pub fn current_gain_db(&self) -> f32 {
        self.current_gain_db
    }

    /// Current momentary (400 ms) K-weighted loudness of the processed stream in LUFS.
    #[inline(always)]
    pub fn momentary_lufs(&self) -> f32 {
        self.wet_meter.last_momentary_lufs
    }

    /// Current short-term (3000 ms) K-weighted loudness of the processed stream in LUFS.
    #[inline(always)]
    pub fn short_term_lufs(&self) -> f32 {
        self.wet_meter.last_short_term_lufs
    }

    /// Current loudness of the dry/reference stream in LUFS (used in `ReferenceMatch` mode).
    #[inline(always)]
    pub fn reference_lufs(&self) -> f32 {
        self.ref_meter.lufs(self.window)
    }

    /// True when input is below the silence gate and gain adjustment is paused.
    #[inline(always)]
    pub fn is_gated(&self) -> bool {
        self.is_gated
    }

    /// Select gain-staging mode (`ReferenceMatch` or `TargetLufs`).
    pub fn set_mode(&mut self, mode: GainStageMode) {
        self.mode = mode;
    }

    /// Select loudness integration window (`Momentary`, `ShortTerm`, or `Hybrid`).
    pub fn set_window(&mut self, window: LoudnessWindow) {
        self.window = window;
    }

    /// Set target loudness in LUFS (`-60.0..=0.0`) for [`GainStageMode::TargetLufs`].
    pub fn set_target_lufs(&mut self, lufs: f32) {
        self.target_lufs = sanitize(lufs, -14.0, -60.0, 0.0);
    }

    /// Set silence gate threshold in LUFS (`-90.0..=-10.0`).
    pub fn set_gate_threshold_lufs(&mut self, lufs: f32) {
        self.gate_threshold_lufs = sanitize(lufs, -55.0, -90.0, -10.0);
    }

    /// Set deadband tolerance in LU (`0.0..=6.0`) within which gain is held steady.
    pub fn set_tolerance_lu(&mut self, lu: f32) {
        self.tolerance_lu = sanitize(lu, 0.5, 0.0, 6.0);
    }

    /// Set maximum boost and cut limits in dB (`0.0..=36.0`).
    pub fn set_gain_limits_db(&mut self, max_boost_db: f32, max_cut_db: f32) {
        self.max_boost_db = sanitize(max_boost_db, 18.0, 0.0, 36.0);
        self.max_cut_db = sanitize(max_cut_db, 24.0, 0.0, 36.0);
    }

    /// Set asymmetric slew-rate limits in dB/sec (`0.1..=60.0`).
    pub fn set_slew_rates_db_per_sec(&mut self, boost_rate: f32, cut_rate: f32) {
        let br = sanitize(boost_rate, 6.0, 0.1, 60.0);
        let cr = sanitize(cut_rate, 12.0, 0.1, 60.0);
        self.max_boost_step_db = br / self.sample_rate;
        self.max_cut_step_db = cr / self.sample_rate;
    }

    /// Set gain smoothing time constant in ms (`10.0..=3000.0`).
    pub fn set_smoothing_ms(&mut self, ms: f32) {
        let clamped = sanitize(ms, 250.0, 10.0, 3000.0);
        self.smoothing_coef = (-1.0 / (clamped * 0.001 * self.sample_rate)).exp();
    }

    /// Freeze or unfreeze the current gain compensation value.
    pub fn set_freeze(&mut self, freeze: bool) {
        self.freeze = freeze;
    }

    /// Clear all K-weighting filter states, sliding windows, and reset gain to `0.0 dB`.
    pub fn reset(&mut self) {
        self.wet_meter.reset();
        self.ref_meter.reset();
        self.current_gain_db = 0.0;
        self.is_gated = true;
    }

    #[inline(always)]
    fn update_gain(&mut self) {
        if self.freeze {
            return;
        }

        let wet_lufs = self.wet_meter.lufs(self.window);
        if wet_lufs < self.gate_threshold_lufs {
            self.is_gated = true;
            return;
        }

        let desired_lufs = match self.mode {
            GainStageMode::ReferenceMatch => {
                let ref_lufs = self.ref_meter.lufs(self.window);
                if ref_lufs < self.gate_threshold_lufs {
                    self.is_gated = true;
                    return;
                }
                ref_lufs
            }
            GainStageMode::TargetLufs => self.target_lufs,
        };

        self.is_gated = false;
        let diff_lu = desired_lufs - wet_lufs;
        if diff_lu.abs() <= self.tolerance_lu {
            return;
        }

        let target_db = diff_lu.clamp(-self.max_cut_db, self.max_boost_db);
        let smoothed_target =
            target_db + self.smoothing_coef * (self.current_gain_db - target_db);
        let delta = smoothed_target - self.current_gain_db;
        let clamped_delta = if delta >= 0.0 {
            delta.min(self.max_boost_step_db)
        } else {
            delta.max(-self.max_cut_step_db)
        };
        self.current_gain_db = (self.current_gain_db + clamped_delta)
            .clamp(-self.max_cut_db, self.max_boost_db);
    }

    /// Process a stereo wet pair `(wet_l, wet_r)` matched against `(ref_l, ref_r)`.
    #[inline(always)]
    pub fn process_matched_stereo(
        &mut self,
        wet_l: f32,
        wet_r: f32,
        ref_l: f32,
        ref_r: f32,
    ) -> (f32, f32) {
        let wl = sanitize_sample(wet_l);
        let wr = sanitize_sample(wet_r);
        let rl = sanitize_sample(ref_l);
        let rr = sanitize_sample(ref_r);

        self.wet_meter.push_stereo(wl, wr);
        self.ref_meter.push_stereo(rl, rr);
        self.update_gain();

        let gain = db_to_linear_approx(self.current_gain_db);
        (wl * gain, wr * gain)
    }

    /// Process a mono wet sample matched against a mono reference sample.
    #[inline(always)]
    pub fn process_matched_sample(&mut self, wet: f32, reference: f32) -> f32 {
        self.process_matched_stereo(wet, wet, reference, reference).0
    }

    /// Process stereo buffers in-place matched against stereo reference buffers.
    pub fn process_matched_stereo_block(
        &mut self,
        wet_l: &mut [f32],
        wet_r: &mut [f32],
        ref_l: &[f32],
        ref_r: &[f32],
    ) {
        let n = wet_l.len().min(wet_r.len()).min(ref_l.len()).min(ref_r.len());
        for i in 0..n {
            let (ol, or) = self.process_matched_stereo(wet_l[i], wet_r[i], ref_l[i], ref_r[i]);
            wet_l[i] = ol;
            wet_r[i] = or;
        }
    }

    /// Process a stereo stream (useful in [`GainStageMode::TargetLufs`]).
    #[inline(always)]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        self.process_matched_stereo(left, right, left, right)
    }
}

impl Processor for AutoGainStager {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process_stereo(sample, sample).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn silence_stays_gated_at_zero_db_and_dc_stays_finite() {
        let mut ags = AutoGainStager::new(48_000.0);
        ags.set_mode(GainStageMode::TargetLufs);
        for _ in 0..24_000 {
            let (l, r) = ags.process_stereo(0.0, 0.0);
            assert_eq!((l, r), (0.0, 0.0));
        }
        assert!(ags.is_gated());
        assert!((ags.current_gain_db()).abs() < 1e-6);

        ags.reset();
        for _ in 0..4096 {
            let (l, r) = ags.process_stereo(0.25, -0.25);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn reference_match_compensates_loudness_offset() {
        let sr = 48_000.0;
        let mut ags = AutoGainStager::new(sr);
        ags.set_mode(GainStageMode::ReferenceMatch);
        ags.set_window(LoudnessWindow::Momentary);
        ags.set_slew_rates_db_per_sec(24.0, 24.0);
        ags.set_smoothing_ms(80.0);

        // Wet is +12 dB hotter (4x) than reference
        for i in 0..144_000 {
            let ref_s = (TAU * 1000.0 * i as f32 / sr).sin() * 0.1;
            let wet_s = ref_s * 4.0;
            let _ = ags.process_matched_sample(wet_s, ref_s);
        }
        let g = ags.current_gain_db();
        assert!(
            (g - (-12.04)).abs() < 1.5,
            "expected ~ -12 dB compensation, got {g} dB"
        );
    }

    #[test]
    fn target_lufs_and_freeze_behave_cleanly() {
        let sr = 48_000.0;
        let mut ags = AutoGainStager::new(sr);
        ags.set_mode(GainStageMode::TargetLufs);
        ags.set_window(LoudnessWindow::Momentary);
        ags.set_target_lufs(-14.0);
        ags.set_slew_rates_db_per_sec(20.0, 20.0);
        ags.set_smoothing_ms(80.0);

        for i in 0..96_000 {
            let s = (TAU * 1000.0 * i as f32 / sr).sin() * 0.05; // ~ -29 LUFS
            let _ = ags.process_sample(s);
        }
        let g_before = ags.current_gain_db();
        assert!(g_before > 8.0, "expected positive boost toward -14 LUFS, got {g_before}");

        ags.set_freeze(true);
        for i in 0..24_000 {
            let s = (TAU * 1000.0 * i as f32 / sr).sin() * 0.8;
            let _ = ags.process_sample(s);
        }
        assert!((ags.current_gain_db() - g_before).abs() < 1e-6);
    }

    #[test]
    fn k_weighting_weights_high_mid_higher_than_sub_bass() {
        let sr = 48_000.0;
        let mut m_low = AutoGainStager::new(sr);
        let mut m_hi = AutoGainStager::new(sr);

        for i in 0..24_000 {
            let low = (TAU * 60.0 * i as f32 / sr).sin() * 0.25;
            let hi = (TAU * 4000.0 * i as f32 / sr).sin() * 0.25;
            let _ = m_low.process_sample(low);
            let _ = m_hi.process_sample(hi);
        }
        assert!(
            m_hi.momentary_lufs() > m_low.momentary_lufs() + 3.0,
            "4 kHz ({}) should read > 3 LU louder than 60 Hz ({})",
            m_hi.momentary_lufs(),
            m_low.momentary_lufs()
        );
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut ags = AutoGainStager::new(48_000.0);
        ags.set_target_lufs(f32::NAN);
        ags.set_gate_threshold_lufs(f32::INFINITY);
        ags.set_tolerance_lu(f32::NEG_INFINITY);
        ags.set_gain_limits_db(f32::NAN, f32::INFINITY);
        ags.set_slew_rates_db_per_sec(f32::NAN, f32::NAN);
        ags.set_smoothing_ms(f32::NAN);

        let mut seed = 0x1357_2468_ABCD_EF01u64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let s = if i % 89 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            let (l, r) = ags.process_matched_stereo(s, -s, s * 0.5, s * 0.5);
            assert!(l.is_finite() && r.is_finite());
        }
    }
}
