//! Adaptive envelope- and spectral-centroid-modulated distortion.
//!
//! Dynamically modulates saturation drive, DC bias, and harmonic asymmetry from:
//! - An attack/release RMS envelope follower.
//! - An O(1) Hjorth-mobility spectral centroid tracker (`sqrt(E[dx^2] / E[x^2])`).
//!
//! Includes zero-allocation polyphase oversampling ([`Oversampler`]), quiescent DC offset
//! subtraction, post-[`DcBlocker`], and latency-aligned parallel dry/wet mix.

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

/// Core saturator curve for [`AdaptiveDistortion`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AdaptiveSatCurve {
    /// Smooth hyperbolic tangent saturation.
    #[default]
    WarmTanh,
    /// Soft cubic polynomial clipper.
    SoftCubic,
    /// Asymmetric vacuum-tube style saturation.
    TubeTriode,
}

/// Real-time, zero-allocation envelope- and centroid-adaptive saturator.
#[derive(Debug, Clone)]
pub struct AdaptiveDistortion {
    sample_rate: f32,
    curve: AdaptiveSatCurve,

    base_drive_db: f32,
    env_drive_mod_db: f32,
    centroid_drive_mod_db: f32,

    base_bias: f32,
    env_bias_mod: f32,

    base_asymmetry: f32,
    centroid_asym_mod: f32,

    threshold_db: f32,
    ref_centroid_hz: f32,

    attack_coef: f32,
    release_coef: f32,
    centroid_coef: f32,

    // Detector states
    rms_power: f32,
    envelope_db: f32,
    prev_key: f32,
    e_x: f32,
    e_dx: f32,
    centroid_hz: f32,

    // Readback
    current_drive_db: f32,
    current_bias: f32,
    current_asymmetry: f32,

    oversampler: Oversampler,
    dc_blocker: DcBlocker,
    output_gain: ParameterSmoother,
    mix: ParameterSmoother,
    dry_buf: [f32; DRY_BUF_LEN],
    dry_write: usize,
}

impl Default for AdaptiveDistortion {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl AdaptiveDistortion {
    /// Create an adaptive distortion processor with 2x oversampling.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let mut d = Self {
            sample_rate: sr,
            curve: AdaptiveSatCurve::WarmTanh,
            base_drive_db: 6.0,
            env_drive_mod_db: 12.0,
            centroid_drive_mod_db: 0.0,
            base_bias: 0.0,
            env_bias_mod: 0.25,
            base_asymmetry: 0.1,
            centroid_asym_mod: 0.35,
            threshold_db: -24.0,
            ref_centroid_hz: 1000.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            centroid_coef: (-1.0 / (0.015 * sr)).exp(),
            rms_power: 0.0,
            envelope_db: -96.0,
            prev_key: 0.0,
            e_x: 0.0,
            e_dx: 0.0,
            centroid_hz: 1000.0,
            current_drive_db: 6.0,
            current_bias: 0.0,
            current_asymmetry: 0.1,
            oversampler: Oversampler::new(OversamplingFactor::X2),
            dc_blocker: DcBlocker::new(sr, 20.0),
            output_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            dry_buf: [0.0; DRY_BUF_LEN],
            dry_write: 0,
        };
        d.set_attack_release_ms(5.0, 80.0);
        d
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current smoothed envelope level in dBFS.
    #[inline(always)]
    pub fn current_envelope_db(&self) -> f32 {
        self.envelope_db
    }

    /// Current estimated spectral centroid in Hz.
    #[inline(always)]
    pub fn current_centroid_hz(&self) -> f32 {
        self.centroid_hz
    }

    /// Current effective drive in dB.
    #[inline(always)]
    pub fn current_drive_db(&self) -> f32 {
        self.current_drive_db
    }

    /// Current effective DC bias.
    #[inline(always)]
    pub fn current_bias(&self) -> f32 {
        self.current_bias
    }

    /// Current effective harmonic asymmetry.
    #[inline(always)]
    pub fn current_asymmetry(&self) -> f32 {
        self.current_asymmetry
    }

    /// Latency in base-rate samples introduced by oversampling.
    #[inline(always)]
    pub fn latency_samples(&self) -> f32 {
        self.oversampler.latency_samples()
    }

    /// Select saturation curve.
    pub fn set_curve(&mut self, curve: AdaptiveSatCurve) {
        self.curve = curve;
    }

    /// Set base drive in dB (`-12.0..=36.0`).
    pub fn set_base_drive_db(&mut self, db: f32) {
        self.base_drive_db = sanitize(db, 6.0, -12.0, 36.0);
    }

    /// Set envelope-driven drive modulation depth in dB (`-24.0..=36.0`).
    pub fn set_env_drive_mod_db(&mut self, db: f32) {
        self.env_drive_mod_db = sanitize(db, 12.0, -24.0, 36.0);
    }

    /// Set spectral-centroid-driven drive modulation in dB per octave (`-18.0..=18.0`).
    pub fn set_centroid_drive_mod_db(&mut self, db_per_oct: f32) {
        self.centroid_drive_mod_db = sanitize(db_per_oct, 0.0, -18.0, 18.0);
    }

    /// Set static DC bias (`-0.6..=0.6`) and envelope bias modulation (`-0.6..=0.6`).
    pub fn set_bias(&mut self, base_bias: f32, env_bias_mod: f32) {
        self.base_bias = sanitize(base_bias, 0.0, -0.6, 0.6);
        self.env_bias_mod = sanitize(env_bias_mod, 0.25, -0.6, 0.6);
    }

    /// Set static asymmetry (`-0.8..=0.8`) and centroid asymmetry modulation (`-0.8..=0.8`).
    pub fn set_asymmetry(&mut self, base_asym: f32, centroid_asym_mod: f32) {
        self.base_asymmetry = sanitize(base_asym, 0.1, -0.8, 0.8);
        self.centroid_asym_mod = sanitize(centroid_asym_mod, 0.35, -0.8, 0.8);
    }

    /// Set envelope threshold in dBFS (`-60.0..=0.0`).
    pub fn set_threshold_db(&mut self, db: f32) {
        self.threshold_db = sanitize(db, -24.0, -60.0, 0.0);
    }

    /// Set reference spectral centroid in Hz (`80.0..=12_000.0`).
    pub fn set_reference_centroid_hz(&mut self, hz: f32) {
        self.ref_centroid_hz = sanitize(hz, 1000.0, 80.0, 12_000.0);
    }

    /// Set envelope attack and release times in ms.
    pub fn set_attack_release_ms(&mut self, attack_ms: f32, release_ms: f32) {
        let atk = (sanitize(attack_ms, 5.0, 0.1, 1000.0) * 0.001).max(1e-5);
        let rel = (sanitize(release_ms, 80.0, 1.0, 5000.0) * 0.001).max(1e-5);
        self.attack_coef = (-1.0 / (atk * self.sample_rate)).exp();
        self.release_coef = (-1.0 / (rel * self.sample_rate)).exp();
    }

    /// Set oversampling factor.
    pub fn set_oversampling(&mut self, factor: OversamplingFactor) {
        if self.oversampler.factor() != factor {
            self.oversampler.set_factor(factor);
            self.dry_buf = [0.0; DRY_BUF_LEN];
            self.dry_write = 0;
        }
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

    /// Reset all detector, oversampler, DC blocker, and dry alignment state.
    pub fn reset(&mut self) {
        self.rms_power = 0.0;
        self.envelope_db = -96.0;
        self.prev_key = 0.0;
        self.e_x = 0.0;
        self.e_dx = 0.0;
        self.centroid_hz = self.ref_centroid_hz;
        self.oversampler.reset();
        self.dc_blocker.reset();
        self.dry_buf = [0.0; DRY_BUF_LEN];
        self.dry_write = 0;
    }

    #[inline(always)]
    fn eval_curve(u: f32, curve: AdaptiveSatCurve, asym: f32) -> f32 {
        let s = if u >= 0.0 {
            u * (1.0 + asym)
        } else {
            u * (1.0 - asym)
        };
        match curve {
            AdaptiveSatCurve::WarmTanh => s.tanh(),
            AdaptiveSatCurve::SoftCubic => {
                if s >= 1.5 {
                    1.0
                } else if s <= -1.5 {
                    -1.0
                } else {
                    s - (4.0 / 27.0) * s * s * s
                }
            }
            AdaptiveSatCurve::TubeTriode => {
                let t = s + 0.3 * asym * s * s;
                t.tanh()
            }
        }
    }

    /// Process one sample using an external sidechain key for envelope/centroid tracking.
    #[inline]
    pub fn process_with_sidechain(&mut self, input: f32, key: f32) -> f32 {
        let x = if input.is_finite() { input } else { 0.0 };
        let k = if key.is_finite() { key } else { 0.0 };

        let out_gain = self.output_gain.process_sample();
        let mix = self.mix.process_sample();

        // Update RMS envelope
        let power = k * k;
        let coef = if power > self.rms_power {
            self.attack_coef
        } else {
            self.release_coef
        };
        self.rms_power = flush_denormal(coef * self.rms_power + (1.0 - coef) * power);
        let rms = self.rms_power.sqrt();
        self.envelope_db = linear_to_db_approx(rms).clamp(-96.0, 12.0);

        let env_norm = if self.envelope_db > self.threshold_db {
            ((self.envelope_db - self.threshold_db) / (-self.threshold_db).max(6.0)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Update O(1) Hjorth-mobility spectral centroid
        let dx = k - self.prev_key;
        self.prev_key = k;
        let cc = self.centroid_coef;
        self.e_x = flush_denormal(cc * self.e_x + (1.0 - cc) * (k * k));
        self.e_dx = flush_denormal(cc * self.e_dx + (1.0 - cc) * (dx * dx));
        if self.e_x > 1e-12 {
            let omega = (self.e_dx / self.e_x).sqrt();
            self.centroid_hz =
                (omega * self.sample_rate / (2.0 * PI)).clamp(20.0, self.sample_rate * 0.45);
        } else {
            self.centroid_hz = self.ref_centroid_hz;
        }

        let oct_offset = (self.centroid_hz / self.ref_centroid_hz.max(20.0))
            .log2()
            .clamp(-3.0, 3.0);
        let centroid_norm = (oct_offset / 3.0).clamp(-1.0, 1.0);

        let drive_db = (self.base_drive_db
            + self.env_drive_mod_db * env_norm
            + self.centroid_drive_mod_db * oct_offset)
            .clamp(-12.0, 42.0);
        let bias = (self.base_bias + self.env_bias_mod * env_norm).clamp(-0.75, 0.75);
        let asym = (self.base_asymmetry + self.centroid_asym_mod * centroid_norm).clamp(-0.9, 0.9);

        self.current_drive_db = drive_db;
        self.current_bias = bias;
        self.current_asymmetry = asym;

        let drive = db_to_linear_approx(drive_db);
        let curve = self.curve;
        let quiescent = Self::eval_curve(bias, curve, asym);

        self.dry_buf[self.dry_write] = x;
        let delay = self.oversampler.latency_samples().round() as usize;
        let read_idx = (self.dry_write + DRY_BUF_LEN - delay) & DRY_BUF_MASK;
        let dry = self.dry_buf[read_idx];
        self.dry_write = (self.dry_write + 1) & DRY_BUF_MASK;

        let shaped = self
            .oversampler
            .process_sample(x, |s| Self::eval_curve(s * drive + bias, curve, asym) - quiescent);
        let wet = self.dc_blocker.process(shaped) * out_gain;

        dry * (1.0 - mix) + wet * mix
    }

    /// Process one sample using the input itself as the adaptive detector key.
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
}

impl Processor for AdaptiveDistortion {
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
        let mut ad = AdaptiveDistortion::new(48_000.0);
        for _ in 0..2048 {
            assert!(ad.process_sample(0.0).abs() < 1e-6);
        }
    }

    #[test]
    fn envelope_modulates_drive_and_bias() {
        let sr = 48_000.0;
        let mut ad = AdaptiveDistortion::new(sr);
        ad.set_base_drive_db(0.0);
        ad.set_env_drive_mod_db(18.0);
        ad.set_bias(0.0, 0.4);
        ad.set_threshold_db(-30.0);

        for i in 0..2048 {
            ad.process_sample(0.01 * (TAU * 440.0 * i as f32 / sr).sin());
        }
        let quiet_drive = ad.current_drive_db();
        let quiet_bias = ad.current_bias();

        for i in 0..2048 {
            ad.process_sample(0.8 * (TAU * 440.0 * i as f32 / sr).sin());
        }
        let loud_drive = ad.current_drive_db();
        let loud_bias = ad.current_bias();

        assert!(loud_drive > quiet_drive + 5.0, "loud={loud_drive}, quiet={quiet_drive}");
        assert!(loud_bias > quiet_bias + 0.1, "loud={loud_bias}, quiet={quiet_bias}");
    }

    #[test]
    fn spectral_centroid_modulates_asymmetry() {
        let sr = 48_000.0;
        let mut ad = AdaptiveDistortion::new(sr);
        ad.set_asymmetry(0.0, 0.6);
        ad.set_reference_centroid_hz(1000.0);

        for i in 0..4096 {
            ad.process_sample(0.5 * (TAU * 200.0 * i as f32 / sr).sin());
        }
        let low_asym = ad.current_asymmetry();

        for i in 0..4096 {
            ad.process_sample(0.5 * (TAU * 5000.0 * i as f32 / sr).sin());
        }
        let high_asym = ad.current_asymmetry();

        assert!(high_asym > low_asym + 0.3, "low={low_asym}, high={high_asym}");
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut ad = AdaptiveDistortion::new(48_000.0);
        ad.set_base_drive_db(f32::NAN);
        ad.set_env_drive_mod_db(f32::INFINITY);
        ad.set_threshold_db(f32::NEG_INFINITY);
        ad.set_reference_centroid_hz(f32::NAN);
        ad.set_mix(f32::NAN);

        let mut seed = 0x7788_99AAu32;
        for i in 0..4096 {
            let x = if i % 67 == 0 {
                f32::NAN
            } else if i % 103 == 0 {
                f32::INFINITY
            } else {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0) * 1e4
            };
            let y = ad.process_sample(x);
            assert!(y.is_finite());
        }
    }
}
