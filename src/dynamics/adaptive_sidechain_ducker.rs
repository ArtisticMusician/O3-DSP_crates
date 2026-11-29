//! Adaptive sidechain ducker with SVF key filtering, lookahead delay, and
//! program-dependent release ballistics.
//!
//! Filters the external (or internal) key signal through a zero-delay-feedback TPT SVF
//! (`LowPass`, `BandPass`, `HighPass`, `Notch`, or `Bypass`), delays the main audio path
//! by a pre-allocated lookahead ring buffer so transient peaks are caught cleanly, and
//! computes gain reduction using a soft-knee dB transfer curve with hold and adaptive
//! release time (short transient hits recover quickly; sustained keys release smoothly).

use crate::synthesis::math_utils::{db_to_linear_approx, linear_to_db_approx};
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::PI;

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

/// Key-path filter topology for [`AdaptiveSidechainDucker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeyFilterMode {
    /// Full-band key detection.
    #[default]
    Bypass,
    /// Low-pass key filter (e.g., isolate kick fundamental).
    LowPass,
    /// Band-pass key filter (e.g., isolate vocal/snare presence).
    BandPass,
    /// High-pass key filter (e.g., ignore sub-bass rumble).
    HighPass,
    /// Notch key filter.
    Notch,
}

/// Andrew Simper trapezoidal (TPT) SVF for unconditionally stable key filtering.
#[derive(Debug, Clone, Copy, Default)]
struct KeySvf {
    ic1eq: f32,
    ic2eq: f32,
    g: f32,
    k: f32,
    a1: f32,
    a2: f32,
    a3: f32,
}

impl KeySvf {
    fn update(&mut self, sample_rate: f32, freq_hz: f32, q: f32) {
        let f = freq_hz.clamp(15.0, sample_rate * 0.45);
        self.g = (PI * f / sample_rate).tan();
        self.k = 1.0 / q.clamp(0.3, 12.0);
        self.a1 = 1.0 / (1.0 + self.g * (self.g + self.k));
        self.a2 = self.g * self.a1;
        self.a3 = self.g * self.a2;
    }

    #[inline(always)]
    fn process(&mut self, v0: f32, mode: KeyFilterMode) -> f32 {
        if mode == KeyFilterMode::Bypass {
            return v0;
        }
        let v3 = v0 - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = flush_denormal(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal(2.0 * v2 - self.ic2eq);
        match mode {
            KeyFilterMode::Bypass => v0,
            KeyFilterMode::LowPass => v2,
            KeyFilterMode::BandPass => v1,
            KeyFilterMode::HighPass => v0 - self.k * v1 - v2,
            KeyFilterMode::Notch => v0 - self.k * v1,
        }
    }

    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }
}

/// Real-time, zero-allocation adaptive sidechain ducker with lookahead and SVF key filter.
#[derive(Debug, Clone)]
pub struct AdaptiveSidechainDucker {
    sample_rate: f32,

    // Pre-allocated stereo lookahead delay ring buffer
    delay_l: Vec<f32>,
    delay_r: Vec<f32>,
    delay_mask: usize,
    write_idx: usize,
    max_lookahead_samples: usize,
    lookahead_samples: usize,

    // SVF key filter (stereo)
    key_filter_mode: KeyFilterMode,
    key_freq_hz: f32,
    key_q: f32,
    svf_l: KeySvf,
    svf_r: KeySvf,

    // Soft-knee ducking curve parameters
    threshold_db: f32,
    ratio: f32,
    knee_db: f32,
    knee_inv: f32,
    max_depth_db: f32,

    // Ballistics
    attack_ms: f32,
    attack_coef: f32,
    min_release_ms: f32,
    max_release_ms: f32,
    adaptive_amount: f32,
    hold_samples: usize,
    hold_counter: usize,

    // Envelope states
    fast_key_env: f32,
    slow_key_env: f32,
    fast_key_release_coef: f32,
    slow_key_attack_coef: f32,
    slow_key_release_coef: f32,
    gain_reduction_db: f32,
    effective_release_ms: f32,

    mix: ParameterSmoother,
    listen_key: bool,
}

impl Default for AdaptiveSidechainDucker {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl AdaptiveSidechainDucker {
    /// Create an [`AdaptiveSidechainDucker`] with `20 ms` max lookahead capacity (`2 ms` active).
    pub fn new(sample_rate: f32) -> Self {
        Self::with_max_lookahead_ms(sample_rate, 20.0)
    }

    /// Create an [`AdaptiveSidechainDucker`] with explicit maximum lookahead buffer capacity.
    pub fn with_max_lookahead_ms(sample_rate: f32, max_lookahead_ms: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1_000.0, 768_000.0);
        let max_ms = sanitize(max_lookahead_ms, 20.0, 0.0, 100.0);
        let max_samples = ((max_ms * 0.001 * sr).ceil() as usize).max(1);
        let buf_len = (max_samples + 4).next_power_of_two();

        let mut ducker = Self {
            sample_rate: sr,
            delay_l: vec![0.0; buf_len],
            delay_r: vec![0.0; buf_len],
            delay_mask: buf_len - 1,
            write_idx: 0,
            max_lookahead_samples: max_samples,
            lookahead_samples: 0,
            key_filter_mode: KeyFilterMode::Bypass,
            key_freq_hz: 120.0,
            key_q: 0.707,
            svf_l: KeySvf::default(),
            svf_r: KeySvf::default(),
            threshold_db: -24.0,
            ratio: 4.0,
            knee_db: 6.0,
            knee_inv: 1.0 / 12.0,
            max_depth_db: 24.0,
            attack_ms: 2.0,
            attack_coef: 0.0,
            min_release_ms: 35.0,
            max_release_ms: 400.0,
            adaptive_amount: 0.75,
            hold_samples: 0,
            hold_counter: 0,
            fast_key_env: 0.0,
            slow_key_env: 0.0,
            fast_key_release_coef: time_ms_to_coef(120.0, sr),
            slow_key_attack_coef: time_ms_to_coef(150.0, sr),
            slow_key_release_coef: time_ms_to_coef(120.0, sr),
            gain_reduction_db: 0.0,
            effective_release_ms: 35.0,
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            listen_key: false,
        };
        ducker.svf_l.update(sr, ducker.key_freq_hz, ducker.key_q);
        ducker.svf_r.update(sr, ducker.key_freq_hz, ducker.key_q);
        ducker.set_attack_ms(2.0);
        ducker.set_lookahead_ms(2.0_f32.min(max_ms));
        ducker.set_knee_db(6.0);
        ducker
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Active lookahead latency in samples.
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        self.lookahead_samples
    }

    /// Current gain reduction in dB (`>= 0.0`, positive means ducking).
    #[inline(always)]
    pub fn gain_reduction_db(&self) -> f32 {
        self.gain_reduction_db
    }

    /// Current program-adapted release time in milliseconds.
    #[inline(always)]
    pub fn effective_release_ms(&self) -> f32 {
        self.effective_release_ms
    }

    /// Configure the SVF key filter mode, cutoff frequency (Hz), and Q.
    pub fn set_key_filter(&mut self, mode: KeyFilterMode, freq_hz: f32, q: f32) {
        self.key_filter_mode = mode;
        self.key_freq_hz = sanitize(freq_hz, 120.0, 15.0, self.sample_rate * 0.45);
        self.key_q = sanitize(q, 0.707, 0.3, 12.0);
        self.svf_l.update(self.sample_rate, self.key_freq_hz, self.key_q);
        self.svf_r.update(self.sample_rate, self.key_freq_hz, self.key_q);
    }

    /// Set lookahead delay in ms (clamped to the pre-allocated capacity).
    pub fn set_lookahead_ms(&mut self, ms: f32) {
        let clamped = sanitize(ms, 2.0, 0.0, 100.0);
        let samples = (clamped * 0.001 * self.sample_rate).round() as usize;
        self.lookahead_samples = samples.min(self.max_lookahead_samples);
    }

    /// Set ducking threshold in dBFS (`-60.0..=0.0`).
    pub fn set_threshold_db(&mut self, db: f32) {
        self.threshold_db = sanitize(db, -24.0, -60.0, 0.0);
    }

    /// Set compression/ducking ratio (`1.0..=20.0`).
    pub fn set_ratio(&mut self, ratio: f32) {
        self.ratio = sanitize(ratio, 4.0, 1.0, 20.0);
    }

    /// Set soft knee width in dB (`0.0..=24.0`).
    pub fn set_knee_db(&mut self, knee_db: f32) {
        self.knee_db = sanitize(knee_db, 6.0, 0.0, 24.0);
        self.knee_inv = if self.knee_db > 1e-4 {
            1.0 / (2.0 * self.knee_db)
        } else {
            0.0
        };
    }

    /// Set maximum ducking attenuation depth in dB (`0.0..=60.0`).
    pub fn set_max_depth_db(&mut self, depth_db: f32) {
        self.max_depth_db = sanitize(depth_db, 24.0, 0.0, 60.0);
    }

    /// Set attack time in ms (`0.05..=200.0`).
    pub fn set_attack_ms(&mut self, ms: f32) {
        self.attack_ms = sanitize(ms, 2.0, 0.05, 200.0);
        self.attack_coef = time_ms_to_coef(self.attack_ms, self.sample_rate);
    }

    /// Set adaptive release range `(min_ms, max_ms)` and adaptation sensitivity (`0.0..=1.0`).
    pub fn set_adaptive_release_ms(&mut self, min_ms: f32, max_ms: f32, adaptive_amount: f32) {
        let min_r = sanitize(min_ms, 35.0, 5.0, 2000.0);
        let max_r = sanitize(max_ms, 400.0, min_r, 5000.0);
        self.min_release_ms = min_r;
        self.max_release_ms = max_r;
        self.adaptive_amount = sanitize(adaptive_amount, 0.75, 0.0, 1.0);
    }

    /// Set hold duration in ms (`0.0..=500.0`) before release begins.
    pub fn set_hold_ms(&mut self, ms: f32) {
        let clamped = sanitize(ms, 0.0, 0.0, 500.0);
        self.hold_samples = (clamped * 0.001 * self.sample_rate).round() as usize;
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Monitor the filtered sidechain key signal instead of the ducked main path.
    pub fn set_listen_key(&mut self, listen: bool) {
        self.listen_key = listen;
    }

    /// Clear lookahead buffers, key filters, and envelope state.
    pub fn reset(&mut self) {
        self.delay_l.fill(0.0);
        self.delay_r.fill(0.0);
        self.write_idx = 0;
        self.svf_l.reset();
        self.svf_r.reset();
        self.fast_key_env = 0.0;
        self.slow_key_env = 0.0;
        self.gain_reduction_db = 0.0;
        self.hold_counter = 0;
        self.effective_release_ms = self.min_release_ms;
    }

    #[inline(always)]
    fn compute_target_gr_db(&self, key_db: f32) -> f32 {
        let slope = 1.0 - 1.0 / self.ratio;
        let overshoot = key_db - self.threshold_db;
        let half_knee = 0.5 * self.knee_db;

        let raw_gr = if overshoot <= -half_knee {
            0.0
        } else if self.knee_db > 1e-4 && overshoot < half_knee {
            let x = overshoot + half_knee;
            slope * x * x * self.knee_inv
        } else {
            slope * overshoot
        };
        raw_gr.clamp(0.0, self.max_depth_db)
    }

    /// Process a stereo main pair `(main_l, main_r)` keyed by stereo `(key_l, key_r)`.
    #[inline(always)]
    pub fn process_stereo_with_key(
        &mut self,
        main_l: f32,
        main_r: f32,
        key_l: f32,
        key_r: f32,
    ) -> (f32, f32) {
        let ml = sanitize_sample(main_l);
        let mr = sanitize_sample(main_r);
        let kl_raw = sanitize_sample(key_l);
        let kr_raw = sanitize_sample(key_r);

        // 1. Write main signal into lookahead delay line and read delayed sample
        self.delay_l[self.write_idx] = ml;
        self.delay_r[self.write_idx] = mr;
        let read_idx = (self.write_idx + self.delay_l.len() - self.lookahead_samples) & self.delay_mask;
        let delayed_l = self.delay_l[read_idx];
        let delayed_r = self.delay_r[read_idx];
        self.write_idx = (self.write_idx + 1) & self.delay_mask;

        // 2. Filter key signal with TPT SVF
        let kl = self.svf_l.process(kl_raw, self.key_filter_mode);
        let kr = self.svf_r.process(kr_raw, self.key_filter_mode);
        let key_level = kl.abs().max(kr.abs());

        // 3. Track fast vs slow key energy for program-dependent release
        if key_level > self.fast_key_env {
            self.fast_key_env = key_level;
        } else {
            self.fast_key_env = flush_denormal(
                key_level + self.fast_key_release_coef * (self.fast_key_env - key_level),
            );
        }
        let slow_c = if key_level > self.slow_key_env {
            self.slow_key_attack_coef
        } else {
            self.slow_key_release_coef
        };
        self.slow_key_env = flush_denormal(key_level + slow_c * (self.slow_key_env - key_level));

        let crest_ratio = (self.slow_key_env / (self.fast_key_env + 1e-6)).clamp(0.0, 1.0);
        let release_ms = self.min_release_ms
            + (self.max_release_ms - self.min_release_ms) * (crest_ratio * self.adaptive_amount);
        self.effective_release_ms = release_ms;
        let release_coef = time_ms_to_coef(release_ms, self.sample_rate);

        // 4. Gain computer + hold + attack/adaptive-release ballistics
        let key_db = linear_to_db_approx(key_level);
        let target_gr = self.compute_target_gr_db(key_db);

        if target_gr > self.gain_reduction_db {
            self.gain_reduction_db = flush_denormal(
                target_gr + self.attack_coef * (self.gain_reduction_db - target_gr),
            );
            self.hold_counter = self.hold_samples;
        } else if self.hold_counter > 0 {
            self.hold_counter -= 1;
        } else {
            self.gain_reduction_db = flush_denormal(
                target_gr + release_coef * (self.gain_reduction_db - target_gr),
            );
        }

        let m = self.mix.process_sample();
        if self.listen_key {
            return (kl, kr);
        }

        let gain = db_to_linear_approx(-self.gain_reduction_db);
        let out_l = delayed_l * (1.0 - m) + delayed_l * gain * m;
        let out_r = delayed_r * (1.0 - m) + delayed_r * gain * m;
        (out_l, out_r)
    }

    /// Process a mono sample keyed by a mono sidechain sample.
    #[inline(always)]
    pub fn process_sample_with_key(&mut self, main: f32, key: f32) -> f32 {
        self.process_stereo_with_key(main, main, key, key).0
    }

    /// Process stereo main buffers in-place using stereo key buffers.
    pub fn process_block_with_key(
        &mut self,
        main_l: &mut [f32],
        main_r: &mut [f32],
        key_l: &[f32],
        key_r: &[f32],
    ) {
        let n = main_l.len().min(main_r.len()).min(key_l.len()).min(key_r.len());
        for i in 0..n {
            let (ol, or) = self.process_stereo_with_key(main_l[i], main_r[i], key_l[i], key_r[i]);
            main_l[i] = ol;
            main_r[i] = or;
        }
    }
}

impl Processor for AdaptiveSidechainDucker {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process_sample_with_key(sample, sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn silence_and_dc_stay_finite() {
        let mut d = AdaptiveSidechainDucker::new(48_000.0);
        for _ in 0..2048 {
            let (l, r) = d.process_stereo_with_key(0.0, 0.0, 0.0, 0.0);
            assert_eq!((l, r), (0.0, 0.0));
        }
        d.reset();
        for _ in 0..2048 {
            let (l, r) = d.process_stereo_with_key(0.5, -0.5, 0.5, -0.5);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn key_triggers_ducking_bounded_by_max_depth() {
        let mut d = AdaptiveSidechainDucker::new(48_000.0);
        d.set_threshold_db(-20.0);
        d.set_ratio(10.0);
        d.set_max_depth_db(12.0);
        d.set_attack_ms(0.5);
        d.set_lookahead_ms(2.0);

        let mut last_out = 0.0f32;
        for _ in 0..4096 {
            last_out = d.process_sample_with_key(0.5, 1.0);
        }
        assert!(d.gain_reduction_db() > 9.0 && d.gain_reduction_db() <= 12.05);
        assert!(last_out.abs() < 0.2, "main was not ducked: {last_out}");
    }

    #[test]
    fn svf_key_filter_rejects_out_of_band_key() {
        let sr = 48_000.0;
        let mut d = AdaptiveSidechainDucker::new(sr);
        d.set_key_filter(KeyFilterMode::LowPass, 120.0, 0.707);
        d.set_threshold_db(-20.0);
        d.set_ratio(8.0);

        for i in 0..4096 {
            let high_key = (TAU * 5000.0 * i as f32 / sr).sin() * 0.9;
            let _ = d.process_sample_with_key(0.5, high_key);
        }
        assert!(
            d.gain_reduction_db() < 0.2,
            "lowpass key filter leaked 5 kHz key: {}",
            d.gain_reduction_db()
        );
    }

    #[test]
    fn adaptive_release_is_faster_for_short_hit_than_sustained_key() {
        let sr = 48_000.0;
        let mut d_short = AdaptiveSidechainDucker::new(sr);
        d_short.set_adaptive_release_ms(20.0, 500.0, 1.0);
        d_short.set_threshold_db(-24.0);
        d_short.set_attack_ms(0.2);

        // Short 10 ms pulse then brief release check
        for i in 0..960 {
            let key = if i < 480 { 0.9 } else { 0.0 };
            let _ = d_short.process_sample_with_key(0.5, key);
        }
        let rel_short = d_short.effective_release_ms();

        let mut d_long = AdaptiveSidechainDucker::new(sr);
        d_long.set_adaptive_release_ms(20.0, 500.0, 1.0);
        d_long.set_threshold_db(-24.0);
        d_long.set_attack_ms(0.2);

        // Sustained 500 ms key
        for _ in 0..24_000 {
            let _ = d_long.process_sample_with_key(0.5, 0.9);
        }
        let rel_long = d_long.effective_release_ms();

        assert!(
            rel_long > rel_short + 100.0,
            "adaptive release did not separate short ({rel_short} ms) vs sustained ({rel_long} ms)"
        );
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut d = AdaptiveSidechainDucker::with_max_lookahead_ms(48_000.0, 10.0);
        d.set_key_filter(KeyFilterMode::BandPass, f32::NAN, f32::INFINITY);
        d.set_lookahead_ms(f32::NAN);
        d.set_threshold_db(f32::NEG_INFINITY);
        d.set_ratio(f32::NAN);
        d.set_knee_db(f32::NAN);
        d.set_max_depth_db(f32::INFINITY);
        d.set_attack_ms(f32::NAN);
        d.set_adaptive_release_ms(f32::NAN, f32::INFINITY, f32::NAN);
        d.set_hold_ms(f32::NAN);
        d.set_mix(f32::NAN);

        let mut seed = 0xCAFE_BABE_1234_5678u64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let s = if i % 101 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            let (l, r) = d.process_stereo_with_key(s, -s, s * 0.5, s * 0.5);
            assert!(l.is_finite() && r.is_finite());
        }
    }
}
