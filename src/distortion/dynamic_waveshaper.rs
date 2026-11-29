//! Dynamic waveshaper whose transfer curve morphs in real time from an envelope follower
//! or external sidechain modulation input.
//!
//! Smoothly crossfades between any two [`TransferCurve`] shapes (`curve_a` -> `curve_b`)
//! according to:
//! `morph = clamp(base_morph + mod_depth * env_norm, 0.0, 1.0)`
//!
//! Runs inside a zero-allocation polyphase [`Oversampler`] with post-[`DcBlocker`] and
//! latency-aligned parallel dry/wet mix.

use crate::synthesis::effects::oversampler::{Oversampler, OversamplingFactor};
use crate::synthesis::filters::DcBlocker;
use crate::synthesis::math_utils::{db_to_linear_approx, linear_to_db_approx};
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::PI;

const DRY_BUF_LEN: usize = 32;
const DRY_BUF_MASK: usize = DRY_BUF_LEN - 1;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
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

/// Transfer curve endpoint for [`DynamicWaveshaper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TransferCurve {
    /// Clean linear passthrough (`u`).
    #[default]
    Linear,
    /// Smooth hyperbolic tangent saturation (`tanh(u)`).
    SoftTanh,
    /// Warm asymmetric tube-style curve (`tanh(u + 0.25*u^2) - 0`).
    WarmTube,
    /// Hard diode-style clipping (`clamp(u, -1, 1)`).
    HardClip,
    /// Sinusoidal wavefolder (`sin(u * pi/2)`).
    Wavefold,
    /// Full-wave-like asymmetric soft rectifier (`u + 0.35 * (|u| - 0)`).
    SineRectify,
}

/// Source driving dynamic curve morphing in [`DynamicWaveshaper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MorphSource {
    /// Track the internal main input's envelope.
    #[default]
    InternalEnvelope,
    /// Track an external sidechain key input via [`DynamicWaveshaper::process_with_sidechain`].
    ExternalSidechain,
    /// Track `max(|main|, |sidechain|)`.
    Combined,
}

/// Real-time, zero-allocation envelope/sidechain-morphed waveshaper.
#[derive(Debug, Clone)]
pub struct DynamicWaveshaper {
    sample_rate: f32,
    curve_a: TransferCurve,
    curve_b: TransferCurve,
    morph_source: MorphSource,

    base_morph: f32,
    mod_depth: f32,
    threshold_db: f32,
    range_db: f32,

    attack_coef: f32,
    release_coef: f32,
    envelope: f32,
    current_morph: f32,

    drive: ParameterSmoother,
    output_gain: ParameterSmoother,
    mix: ParameterSmoother,

    oversampler: Oversampler,
    dc_blocker: DcBlocker,
    dry_buf: [f32; DRY_BUF_LEN],
    dry_write: usize,
}

impl Default for DynamicWaveshaper {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl DynamicWaveshaper {
    /// Create a dynamic waveshaper morphing from `Linear` to `SoftTanh` with 2x oversampling.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let mut ws = Self {
            sample_rate: sr,
            curve_a: TransferCurve::Linear,
            curve_b: TransferCurve::SoftTanh,
            morph_source: MorphSource::InternalEnvelope,
            base_morph: 0.0,
            mod_depth: 1.0,
            threshold_db: -30.0,
            range_db: 24.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            envelope: 0.0,
            current_morph: 0.0,
            drive: ParameterSmoother::new(sr, 10.0, 1.5),
            output_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            oversampler: Oversampler::new(OversamplingFactor::X2),
            dc_blocker: DcBlocker::new(sr, 20.0),
            dry_buf: [0.0; DRY_BUF_LEN],
            dry_write: 0,
        };
        ws.set_attack_ms(5.0);
        ws.set_release_ms(80.0);
        ws
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current instantaneous morph position (`0.0 = curve_a`, `1.0 = curve_b`).
    #[inline(always)]
    pub fn current_morph(&self) -> f32 {
        self.current_morph
    }

    /// Current smoothed linear envelope detector level.
    #[inline(always)]
    pub fn current_envelope(&self) -> f32 {
        self.envelope
    }

    /// Latency in base-rate samples introduced by oversampling.
    #[inline(always)]
    pub fn latency_samples(&self) -> f32 {
        self.oversampler.latency_samples()
    }

    /// Set endpoint transfer curves (`curve_a` at morph `0.0`, `curve_b` at morph `1.0`).
    pub fn set_curves(&mut self, curve_a: TransferCurve, curve_b: TransferCurve) {
        self.curve_a = curve_a;
        self.curve_b = curve_b;
    }

    /// Select modulation source ([`MorphSource`]).
    pub fn set_morph_source(&mut self, source: MorphSource) {
        self.morph_source = source;
    }

    /// Set resting morph position (`0.0..=1.0`).
    pub fn set_base_morph(&mut self, morph: f32) {
        self.base_morph = sanitize(morph, 0.0, 0.0, 1.0);
    }

    /// Set bipolar envelope modulation depth (`-1.0..=1.0`).
    pub fn set_mod_depth(&mut self, depth: f32) {
        self.mod_depth = sanitize(depth, 1.0, -1.0, 1.0);
    }

    /// Set envelope threshold in dBFS (`-60.0..=0.0`).
    pub fn set_threshold_db(&mut self, db: f32) {
        self.threshold_db = sanitize(db, -30.0, -60.0, 0.0);
    }

    /// Set dynamic range above threshold in dB (`3.0..=60.0`) mapped to full `1.0` envelope deflection.
    pub fn set_range_db(&mut self, db: f32) {
        self.range_db = sanitize(db, 24.0, 3.0, 60.0);
    }

    /// Set envelope attack time in ms (`0.1..=1000.0`).
    pub fn set_attack_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 5.0, 0.1, 1000.0) * 0.001).max(1e-5);
        self.attack_coef = (-1.0 / (t * self.sample_rate)).exp();
    }

    /// Set envelope release time in ms (`1.0..=5000.0`).
    pub fn set_release_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 80.0, 1.0, 5000.0) * 0.001).max(1e-5);
        self.release_coef = (-1.0 / (t * self.sample_rate)).exp();
    }

    /// Set pre-shaper drive in dB (`-12.0..=36.0`).
    pub fn set_drive_db(&mut self, drive_db: f32) {
        let db = sanitize(drive_db, 3.5, -12.0, 36.0);
        self.drive.set_target(db_to_linear_approx(db));
    }

    /// Set output trim in dB (`-24.0..=24.0`).
    pub fn set_output_gain_db(&mut self, gain_db: f32) {
        let db = sanitize(gain_db, 0.0, -24.0, 24.0);
        self.output_gain.set_target(db_to_linear_approx(db));
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Set oversampling factor.
    pub fn set_oversampling(&mut self, factor: OversamplingFactor) {
        if self.oversampler.factor() != factor {
            self.oversampler.set_factor(factor);
            self.dry_buf = [0.0; DRY_BUF_LEN];
            self.dry_write = 0;
        }
    }

    /// Clear envelope, oversampler, DC blocker, and dry alignment state.
    pub fn reset(&mut self) {
        self.envelope = 0.0;
        self.current_morph = self.base_morph;
        self.oversampler.reset();
        self.dc_blocker.reset();
        self.dry_buf = [0.0; DRY_BUF_LEN];
        self.dry_write = 0;
    }

    #[inline(always)]
    fn eval_curve(u: f32, curve: TransferCurve) -> f32 {
        match curve {
            TransferCurve::Linear => u,
            TransferCurve::SoftTanh => u.tanh(),
            TransferCurve::WarmTube => (u + 0.25 * u * u).tanh(),
            TransferCurve::HardClip => u.clamp(-1.0, 1.0),
            TransferCurve::Wavefold => (u * (PI * 0.5)).sin(),
            TransferCurve::SineRectify => u + 0.35 * (u.sin().abs()),
        }
    }

    /// Process one main sample with an external sidechain key sample.
    #[inline]
    pub fn process_with_sidechain(&mut self, input: f32, sidechain: f32) -> f32 {
        let x = if input.is_finite() { input } else { 0.0 };
        let sc = if sidechain.is_finite() { sidechain } else { 0.0 };

        let drive = self.drive.process_sample();
        let out_gain = self.output_gain.process_sample();
        let mix = self.mix.process_sample();

        let key_level = match self.morph_source {
            MorphSource::InternalEnvelope => x.abs(),
            MorphSource::ExternalSidechain => sc.abs(),
            MorphSource::Combined => x.abs().max(sc.abs()),
        };

        let coef = if key_level > self.envelope {
            self.attack_coef
        } else {
            self.release_coef
        };
        self.envelope = flush_denormal(coef * self.envelope + (1.0 - coef) * key_level);

        let env_db = linear_to_db_approx(self.envelope);
        let env_norm = ((env_db - self.threshold_db) / self.range_db).clamp(0.0, 1.0);
        let morph = (self.base_morph + self.mod_depth * env_norm).clamp(0.0, 1.0);
        self.current_morph = morph;

        self.dry_buf[self.dry_write] = x;
        let delay = self.oversampler.latency_samples().round() as usize;
        let read_idx = (self.dry_write + DRY_BUF_LEN - delay) & DRY_BUF_MASK;
        let dry = self.dry_buf[read_idx];
        self.dry_write = (self.dry_write + 1) & DRY_BUF_MASK;

        let ca = self.curve_a;
        let cb = self.curve_b;
        let shaped = self.oversampler.process_sample(x, |s| {
            let u = s * drive;
            let ya = Self::eval_curve(u, ca);
            let yb = Self::eval_curve(u, cb);
            ya * (1.0 - morph) + yb * morph
        });

        let wet = self.dc_blocker.process(shaped) * out_gain;
        dry * (1.0 - mix) + wet * mix
    }

    /// Process one sample using the main input for envelope tracking.
    #[inline(always)]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        self.process_with_sidechain(input, input)
    }

    /// Process a block of samples in-place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for s in buffer.iter_mut() {
            *s = self.process_sample(*s);
        }
    }

    /// Process a block of main samples in-place using a sidechain slice.
    pub fn process_block_with_sidechain(&mut self, buffer: &mut [f32], sidechain: &[f32]) {
        for (i, s) in buffer.iter_mut().enumerate() {
            let sc = sidechain.get(i).copied().unwrap_or(0.0);
            *s = self.process_with_sidechain(*s, sc);
        }
    }
}

impl Processor for DynamicWaveshaper {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process_sample(sample)
    }

    fn process_block(&mut self, buffer: &mut [f32]) {
        self.process_block(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn silence_stays_silent() {
        let mut ws = DynamicWaveshaper::new(48_000.0);
        for _ in 0..2048 {
            assert!(ws.process_sample(0.0).abs() < 1e-6);
        }
    }

    #[test]
    fn internal_envelope_morphs_from_clean_to_saturated() {
        let sr = 48_000.0;
        let mut ws = DynamicWaveshaper::new(sr);
        ws.set_curves(TransferCurve::Linear, TransferCurve::HardClip);
        ws.set_base_morph(0.0);
        ws.set_mod_depth(1.0);
        ws.set_threshold_db(-30.0);
        ws.set_range_db(20.0);

        for i in 0..2048 {
            ws.process_sample(0.005 * (TAU * 440.0 * i as f32 / sr).sin());
        }
        let quiet_morph = ws.current_morph();

        for i in 0..2048 {
            ws.process_sample(0.8 * (TAU * 440.0 * i as f32 / sr).sin());
        }
        let loud_morph = ws.current_morph();

        assert!(quiet_morph < 0.05, "quiet_morph={quiet_morph}");
        assert!(loud_morph > 0.7, "loud_morph={loud_morph}");
    }

    #[test]
    fn external_sidechain_morphs_quiet_carrier() {
        let sr = 48_000.0;
        let mut ws = DynamicWaveshaper::new(sr);
        ws.set_morph_source(MorphSource::ExternalSidechain);
        ws.set_curves(TransferCurve::Linear, TransferCurve::Wavefold);
        ws.set_threshold_db(-30.0);
        ws.set_range_db(20.0);

        for i in 0..2048 {
            let carrier = 0.05 * (TAU * 220.0 * i as f32 / sr).sin();
            ws.process_with_sidechain(carrier, 0.0);
        }
        assert!(ws.current_morph() < 0.05);

        for i in 0..2048 {
            let carrier = 0.05 * (TAU * 220.0 * i as f32 / sr).sin();
            let key = 0.8 * (TAU * 100.0 * i as f32 / sr).sin();
            ws.process_with_sidechain(carrier, key);
        }
        assert!(ws.current_morph() > 0.7);
    }

    #[test]
    fn negative_mod_depth_inverts_morph_direction() {
        let sr = 48_000.0;
        let mut ws = DynamicWaveshaper::new(sr);
        ws.set_base_morph(1.0);
        ws.set_mod_depth(-1.0);
        ws.set_threshold_db(-30.0);
        ws.set_range_db(20.0);

        for i in 0..2048 {
            ws.process_sample(0.8 * (TAU * 440.0 * i as f32 / sr).sin());
        }
        assert!(ws.current_morph() < 0.3, "expected inverted morph < 0.3, got {}", ws.current_morph());
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut ws = DynamicWaveshaper::new(48_000.0);
        ws.set_base_morph(f32::NAN);
        ws.set_mod_depth(f32::INFINITY);
        ws.set_threshold_db(f32::NEG_INFINITY);
        ws.set_range_db(f32::NAN);
        ws.set_mix(f32::NAN);

        let mut seed = 0x5566_7788u32;
        for i in 0..4096 {
            let x = if i % 73 == 0 {
                f32::NAN
            } else if i % 107 == 0 {
                f32::INFINITY
            } else {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0) * 1e4
            };
            let y = ws.process_sample(x);
            assert!(y.is_finite());
        }
    }
}
