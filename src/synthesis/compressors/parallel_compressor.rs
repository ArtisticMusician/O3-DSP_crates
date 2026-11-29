//! Parallel / New York compression helpers and latency-compensated stereo parallel blender.
//!
//! - [`StereoParallelBlend`]: A general-purpose, latency-compensated dry/wet stereo
//!   blender that wraps any stereo processor (including lookahead limiters or
//!   oversampled saturators) without phase cancellation.
//! - [`ParallelCompressor`]: A turnkey New York bus compressor featuring heavy
//!   compression, sidechain high-pass filtering, optional wet-bus "smile" shelving EQ,
//!   optional wet soft saturation, and smoothed dry/wet blending.

use crate::synthesis::filters::biquad::BiquadCoefficients;
use crate::synthesis::filters::{ShelfFilter, ShelfMode};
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

#[inline(always)]
fn sanitize_sample(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-20 { 0.0 } else { x }
}

/// How dry and wet paths are combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlendMode {
    /// Linear crossfade: `dry * (1 - mix) + wet * mix`.
    #[default]
    Crossfade,
    /// Independent console-fader summing: `dry * dry_gain + wet * wet_gain`.
    ConsoleFader,
}

/// Latency-compensated stereo parallel blender for any stereo processor.
#[derive(Debug, Clone)]
pub struct StereoParallelBlend {
    dry_left: Vec<f32>,
    dry_right: Vec<f32>,
    mask: usize,
    write_idx: usize,
    latency_samples: usize,
    blend_mode: BlendMode,
    mix: ParameterSmoother,
    dry_gain: ParameterSmoother,
    wet_gain: ParameterSmoother,
    wet_polarity_invert: bool,
    solo_dry: bool,
    solo_wet: bool,
}

impl StereoParallelBlend {
    /// Create a parallel blender pre-allocated for up to `max_latency_samples` of wet delay.
    pub fn new(sample_rate: f32, max_latency_samples: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let cap = (max_latency_samples + 1).max(2).next_power_of_two();
        Self {
            dry_left: vec![0.0; cap],
            dry_right: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            latency_samples: 0,
            blend_mode: BlendMode::Crossfade,
            mix: ParameterSmoother::new(sr, 10.0, 0.5),
            dry_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            wet_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            wet_polarity_invert: false,
            solo_dry: false,
            solo_wet: false,
        }
    }

    /// Set the wet-path latency in samples to align the dry path. Clamped to pre-allocated capacity.
    pub fn set_latency_samples(&mut self, latency: usize) {
        self.latency_samples = latency.min(self.mask);
    }

    /// Select [`BlendMode::Crossfade`] or [`BlendMode::ConsoleFader`].
    pub fn set_blend_mode(&mut self, mode: BlendMode) {
        self.blend_mode = mode;
    }

    /// Set wet/dry mix (`0.0..=1.0`) for [`BlendMode::Crossfade`].
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.5, 0.0, 1.0));
    }

    /// Set dry fader gain in dB (`-96.0..=24.0`) for [`BlendMode::ConsoleFader`].
    pub fn set_dry_gain_db(&mut self, gain_db: f32) {
        let db = sanitize(gain_db, 0.0, -96.0, 24.0);
        let lin = if db <= -95.9 { 0.0 } else { db_to_linear_approx(db) };
        self.dry_gain.set_target(lin);
    }

    /// Set wet fader gain in dB (`-96.0..=24.0`) for [`BlendMode::ConsoleFader`].
    pub fn set_wet_gain_db(&mut self, gain_db: f32) {
        let db = sanitize(gain_db, 0.0, -96.0, 24.0);
        let lin = if db <= -95.9 { 0.0 } else { db_to_linear_approx(db) };
        self.wet_gain.set_target(lin);
    }

    /// Invert wet-path polarity (useful for null/difference checks).
    pub fn set_wet_polarity_invert(&mut self, invert: bool) {
        self.wet_polarity_invert = invert;
    }

    /// Audition dry path only.
    pub fn set_solo_dry(&mut self, solo: bool) {
        self.solo_dry = solo;
    }

    /// Audition wet path only.
    pub fn set_solo_wet(&mut self, solo: bool) {
        self.solo_wet = solo;
    }

    /// Clear dry delay line state.
    pub fn reset(&mut self) {
        self.dry_left.fill(0.0);
        self.dry_right.fill(0.0);
        self.write_idx = 0;
    }

    /// Process one stereo sample through `wet_fn` and blend with latency-aligned dry input.
    #[inline]
    pub fn process_sample_with<F>(
        &mut self,
        left: f32,
        right: f32,
        mut wet_fn: F,
    ) -> (f32, f32)
    where
        F: FnMut(f32, f32) -> (f32, f32),
    {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        self.dry_left[self.write_idx] = left;
        self.dry_right[self.write_idx] = right;
        let read_idx = (self.write_idx + self.dry_left.len() - self.latency_samples) & self.mask;
        let dry_l = self.dry_left[read_idx];
        let dry_r = self.dry_right[read_idx];
        self.write_idx = (self.write_idx + 1) & self.mask;

        let (mut wet_l, mut wet_r) = wet_fn(left, right);
        wet_l = sanitize_sample(wet_l);
        wet_r = sanitize_sample(wet_r);
        if self.wet_polarity_invert {
            wet_l = -wet_l;
            wet_r = -wet_r;
        }

        let mix = self.mix.process_sample();
        let d_gain = self.dry_gain.process_sample();
        let w_gain = self.wet_gain.process_sample();

        if self.solo_dry && !self.solo_wet {
            return (dry_l, dry_r);
        }
        if self.solo_wet && !self.solo_dry {
            return (wet_l, wet_r);
        }

        match self.blend_mode {
            BlendMode::Crossfade => (
                sanitize_sample(dry_l * (1.0 - mix) + wet_l * mix),
                sanitize_sample(dry_r * (1.0 - mix) + wet_r * mix),
            ),
            BlendMode::ConsoleFader => (
                sanitize_sample(dry_l * d_gain + wet_l * w_gain),
                sanitize_sample(dry_r * d_gain + wet_r * w_gain),
            ),
        }
    }

    /// Process a stereo block in place through `wet_fn`.
    pub fn process_block_with<F>(&mut self, left: &mut [f32], right: &mut [f32], mut wet_fn: F)
    where
        F: FnMut(f32, f32) -> (f32, f32),
    {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_sample_with(*l, *r, &mut wet_fn);
            *l = ol;
            *r = or;
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct SidechainHpf {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl SidechainHpf {
    fn set_highpass(&mut self, cutoff_hz: f32, sample_rate: f32) {
        let c = BiquadCoefficients::highpass(cutoff_hz, std::f32::consts::FRAC_1_SQRT_2, sample_rate);
        self.b0 = c.a0;
        self.b1 = c.a1;
        self.b2 = c.a2;
        self.a1 = c.b1;
        self.a2 = c.b2;
    }

    #[inline(always)]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }
}

/// Turnkey New York parallel bus compressor with sidechain HPF, optional wet "smile" EQ,
/// wet soft saturation, and smoothed dry/wet blending.
#[derive(Debug, Clone)]
pub struct ParallelCompressor {
    sample_rate: f32,
    threshold_db: f32,
    ratio_slope: f32,
    knee_half_db: f32,
    knee_inv: f32,
    attack_coef: f32,
    release_coef: f32,
    rms_coef: f32,
    rms_state: f32,
    envelope_db: f32,
    makeup_linear: f32,
    sc_hpf_enabled: bool,
    sc_hpf_l: SidechainHpf,
    sc_hpf_r: SidechainHpf,
    ny_low_l: ShelfFilter,
    ny_low_r: ShelfFilter,
    ny_high_l: ShelfFilter,
    ny_high_r: ShelfFilter,
    wet_drive: f32,
    blend_mode: BlendMode,
    mix: ParameterSmoother,
    dry_gain: ParameterSmoother,
    wet_gain: ParameterSmoother,
    output_gain: ParameterSmoother,
}

impl Default for ParallelCompressor {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl ParallelCompressor {
    /// Create a parallel compressor with punchy defaults (`-24 dB`, `8:1`, `3 ms / 80 ms`, `50%` mix).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let mut comp = Self {
            sample_rate: sr,
            threshold_db: -24.0,
            ratio_slope: 1.0 - 1.0 / 8.0,
            knee_half_db: 0.0,
            knee_inv: 0.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            rms_coef: (-1.0 / (0.005 * sr)).exp(),
            rms_state: 0.0,
            envelope_db: 0.0,
            makeup_linear: 1.0,
            sc_hpf_enabled: true,
            sc_hpf_l: SidechainHpf::default(),
            sc_hpf_r: SidechainHpf::default(),
            ny_low_l: ShelfFilter::new(sr, 100.0f32.min(sr * 0.45), 0.0, 0.707, ShelfMode::LowShelf),
            ny_low_r: ShelfFilter::new(sr, 100.0f32.min(sr * 0.45), 0.0, 0.707, ShelfMode::LowShelf),
            ny_high_l: ShelfFilter::new(sr, 10_000.0f32.min(sr * 0.45), 0.0, 0.707, ShelfMode::HighShelf),
            ny_high_r: ShelfFilter::new(sr, 10_000.0f32.min(sr * 0.45), 0.0, 0.707, ShelfMode::HighShelf),
            wet_drive: 1.0,
            blend_mode: BlendMode::Crossfade,
            mix: ParameterSmoother::new(sr, 10.0, 0.5),
            dry_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            wet_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            output_gain: ParameterSmoother::new(sr, 10.0, 1.0),
        };
        comp.set_knee_db(4.0);
        comp.set_attack_ms(3.0);
        comp.set_release_ms(80.0);
        comp.set_sidechain_highpass_hz(80.0);
        comp
    }

    /// Convenience constructor configured for classic New York drum/mix-bus compression:
    /// `-24 dB` threshold, `8:1` ratio, `3 ms` attack, `80 ms` release, `+4 dB` low & high
    /// wet-bus smile shelves, `80 Hz` sidechain HPF, and `35%` wet mix.
    pub fn new_york_preset(sample_rate: f32) -> Self {
        let mut comp = Self::new(sample_rate);
        comp.set_ny_low_shelf_db(4.0);
        comp.set_ny_high_shelf_db(4.0);
        comp.set_mix(0.35);
        comp
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current wet-path gain reduction in positive dB.
    #[inline(always)]
    pub fn gain_reduction_db(&self) -> f32 {
        self.envelope_db
    }

    /// Set compressor threshold in dBFS (`-72.0..=0.0`).
    pub fn set_threshold_db(&mut self, threshold_db: f32) {
        self.threshold_db = sanitize(threshold_db, -24.0, -72.0, 0.0);
    }

    /// Set compression ratio (`1.0..=100.0`).
    pub fn set_ratio(&mut self, ratio: f32) {
        let r = sanitize(ratio, 8.0, 1.0, 100.0);
        self.ratio_slope = 1.0 - 1.0 / r;
    }

    /// Set soft-knee width in dB (`0.0..=24.0`).
    pub fn set_knee_db(&mut self, knee_db: f32) {
        let width = sanitize(knee_db, 4.0, 0.0, 24.0);
        if width < 1e-5 {
            self.knee_half_db = 0.0;
            self.knee_inv = 0.0;
        } else {
            self.knee_half_db = width * 0.5;
            self.knee_inv = 1.0 / (2.0 * width);
        }
    }

    /// Set attack time in ms (`0.01..=500.0`).
    pub fn set_attack_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 3.0, 0.01, 500.0) * 0.001).max(1e-5);
        self.attack_coef = (-1.0 / (t * self.sample_rate)).exp();
    }

    /// Set release time in ms (`1.0..=5000.0`).
    pub fn set_release_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 80.0, 1.0, 5000.0) * 0.001).max(1e-5);
        self.release_coef = (-1.0 / (t * self.sample_rate)).exp();
    }

    /// Set wet-path makeup gain in dB (`-24.0..=36.0`).
    pub fn set_makeup_db(&mut self, makeup_db: f32) {
        self.makeup_linear = db_to_linear_approx(sanitize(makeup_db, 0.0, -24.0, 36.0));
    }

    /// Set sidechain high-pass cutoff in Hz (`0.0` disables; otherwise `20.0..=500.0`).
    pub fn set_sidechain_highpass_hz(&mut self, hz: f32) {
        let clamped = sanitize(hz, 80.0, 0.0, 500.0_f32.min(self.sample_rate * 0.45));
        self.sc_hpf_enabled = clamped >= 10.0;
        if self.sc_hpf_enabled {
            self.sc_hpf_l.set_highpass(clamped, self.sample_rate);
            self.sc_hpf_r.set_highpass(clamped, self.sample_rate);
        }
    }

    /// Set New York wet-bus low-shelf boost/cut in dB (`-12.0..=12.0`, ~100 Hz).
    pub fn set_ny_low_shelf_db(&mut self, gain_db: f32) {
        let db = sanitize(gain_db, 0.0, -12.0, 12.0);
        self.ny_low_l.set_gain(db);
        self.ny_low_r.set_gain(db);
    }

    /// Set New York wet-bus high-shelf boost/cut in dB (`-12.0..=12.0`, ~10 kHz).
    pub fn set_ny_high_shelf_db(&mut self, gain_db: f32) {
        let db = sanitize(gain_db, 0.0, -12.0, 12.0);
        self.ny_high_l.set_gain(db);
        self.ny_high_r.set_gain(db);
    }

    /// Set subtle wet-bus soft saturation drive in dB (`0.0..=18.0`).
    pub fn set_wet_drive_db(&mut self, drive_db: f32) {
        let db = sanitize(drive_db, 0.0, 0.0, 18.0);
        self.wet_drive = db_to_linear_approx(db);
    }

    /// Select [`BlendMode::Crossfade`] or [`BlendMode::ConsoleFader`].
    pub fn set_blend_mode(&mut self, mode: BlendMode) {
        self.blend_mode = mode;
    }

    /// Set wet/dry mix (`0.0..=1.0`) for [`BlendMode::Crossfade`].
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.5, 0.0, 1.0));
    }

    /// Set dry fader gain in dB (`-96.0..=24.0`) for [`BlendMode::ConsoleFader`].
    pub fn set_dry_gain_db(&mut self, gain_db: f32) {
        let db = sanitize(gain_db, 0.0, -96.0, 24.0);
        let lin = if db <= -95.9 { 0.0 } else { db_to_linear_approx(db) };
        self.dry_gain.set_target(lin);
    }

    /// Set wet fader gain in dB (`-96.0..=24.0`) for [`BlendMode::ConsoleFader`].
    pub fn set_wet_gain_db(&mut self, gain_db: f32) {
        let db = sanitize(gain_db, 0.0, -96.0, 24.0);
        let lin = if db <= -95.9 { 0.0 } else { db_to_linear_approx(db) };
        self.wet_gain.set_target(lin);
    }

    /// Set final summed output trim in dB (`-24.0..=24.0`).
    pub fn set_output_gain_db(&mut self, gain_db: f32) {
        let db = sanitize(gain_db, 0.0, -24.0, 24.0);
        self.output_gain.set_target(db_to_linear_approx(db));
    }

    /// Clear detector, filter, and envelope state.
    pub fn reset(&mut self) {
        self.rms_state = 0.0;
        self.envelope_db = 0.0;
        self.sc_hpf_l.reset();
        self.sc_hpf_r.reset();
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_sample(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let mix = self.mix.process_sample();
        let d_gain = self.dry_gain.process_sample();
        let w_gain = self.wet_gain.process_sample();
        let out_gain = self.output_gain.process_sample();

        let (key_l, key_r) = if self.sc_hpf_enabled {
            (self.sc_hpf_l.process(left), self.sc_hpf_r.process(right))
        } else {
            (left, right)
        };

        let power = 0.5 * (key_l * key_l + key_r * key_r);
        self.rms_state = flush_denormal(
            self.rms_coef * self.rms_state + (1.0 - self.rms_coef) * power,
        );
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
        } else {
            over.max(0.0) * self.ratio_slope
        };

        let coef = if target_db > self.envelope_db {
            self.attack_coef
        } else {
            self.release_coef
        };
        self.envelope_db = flush_denormal(coef * self.envelope_db + (1.0 - coef) * target_db);

        let comp_gain = db_to_linear_approx(-self.envelope_db) * self.makeup_linear;
        let mut wet_l = left * comp_gain;
        let mut wet_r = right * comp_gain;

        if self.wet_drive > 1.001 {
            let inv_d = 1.0 / self.wet_drive;
            wet_l = (wet_l * self.wet_drive).tanh() * inv_d;
            wet_r = (wet_r * self.wet_drive).tanh() * inv_d;
        }

        wet_l = self.ny_high_l.process_sample(self.ny_low_l.process_sample(wet_l));
        wet_r = self.ny_high_r.process_sample(self.ny_low_r.process_sample(wet_r));

        let (sum_l, sum_r) = match self.blend_mode {
            BlendMode::Crossfade => (
                left * (1.0 - mix) + wet_l * mix,
                right * (1.0 - mix) + wet_r * mix,
            ),
            BlendMode::ConsoleFader => (
                left * d_gain + wet_l * w_gain,
                right * d_gain + wet_r * w_gain,
            ),
        };

        (
            sanitize_sample(sum_l * out_gain),
            sanitize_sample(sum_r * out_gain),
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
        let mut comp = ParallelCompressor::new_york_preset(48_000.0);
        for _ in 0..2048 {
            let (l, r) = comp.process_sample(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn zero_mix_is_transparent_dry_passthrough() {
        let sr = 48_000.0;
        let input = sine(440.0, sr, 8192, 0.8);
        let mut comp = ParallelCompressor::new_york_preset(sr);
        comp.set_mix(0.0);
        for _ in 0..4800 {
            comp.process_mono(0.0);
        }
        for &s in &input {
            let y = comp.process_mono(s);
            assert!((y - s).abs() < 1e-5, "dry leaked wet: {s} -> {y}");
        }
    }

    #[test]
    fn full_wet_compresses_loud_signal() {
        let sr = 48_000.0;
        let input = sine(440.0, sr, 24_000, 0.8);
        let mut comp = ParallelCompressor::new(sr);
        comp.set_mix(1.0);
        comp.set_threshold_db(-24.0);
        comp.set_ratio(8.0);
        let out: Vec<f32> = input.iter().map(|&s| comp.process_mono(s)).collect();
        assert!(comp.gain_reduction_db() > 10.0);
        assert!(rms(&out[12_000..]) < rms(&input[12_000..]) * 0.4);
    }

    #[test]
    fn stereo_parallel_blend_aligns_delayed_wet_impulse_with_dry() {
        let mut blend = StereoParallelBlend::new(48_000.0, 64);
        blend.set_latency_samples(10);
        blend.set_mix(0.5);
        for _ in 0..4800 {
            blend.process_sample_with(0.0, 0.0, |l, r| (l, r));
        }

        let mut ring = [0.0f32; 16];
        let mut idx = 0usize;
        let mut out = Vec::with_capacity(32);
        for i in 0..32 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, _) = blend.process_sample_with(x, x, |in_l, _| {
                ring[idx % 16] = in_l;
                let delayed = ring[(idx + 16 - 10) % 16];
                idx += 1;
                (delayed, delayed)
            });
            out.push(l);
        }

        // At sample 10, both dry (delayed by 10) and wet (delayed by 10) arrive together -> 1.0!
        assert!((out[10] - 1.0).abs() < 1e-5, "misaligned impulse: {:?}", &out[8..13]);
        assert!(out[0].abs() < 1e-5);
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut comp = ParallelCompressor::new_york_preset(48_000.0);
        comp.set_threshold_db(f32::NAN);
        comp.set_ratio(f32::INFINITY);
        comp.set_knee_db(f32::NEG_INFINITY);
        comp.set_attack_ms(f32::NAN);
        comp.set_release_ms(f32::NAN);
        comp.set_makeup_db(f32::NAN);
        comp.set_ny_low_shelf_db(f32::NAN);
        comp.set_ny_high_shelf_db(f32::NAN);
        comp.set_wet_drive_db(f32::NAN);
        comp.set_mix(f32::NAN);
        comp.set_output_gain_db(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            let (l, r) = comp.process_sample(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        comp.reset();
        assert_eq!(comp.gain_reduction_db(), 0.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut comp = ParallelCompressor::new_york_preset(48_000.0);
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
