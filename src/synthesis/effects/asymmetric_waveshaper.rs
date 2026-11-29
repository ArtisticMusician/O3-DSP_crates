//! Asymmetric waveshapers for controllable even/odd harmonic generation.
//!
//! Provides four complementary asymmetric shaping curves:
//! - [`AsymmetricCurve::SplitTanh`]: Independent positive/negative drive and hardness.
//! - [`AsymmetricCurve::BiasedSoftClip`]: DC-biased cubic soft clipper with quiescent subtraction.
//! - [`AsymmetricCurve::EvenHarmonicCubic`]: `tanh(u + a * u^2)` even-harmonic generator.
//! - [`AsymmetricCurve::VariableKnee`]: Independent positive/negative soft thresholds.

use crate::synthesis::effects::oversampler::{Oversampler, OversamplingFactor};
use crate::synthesis::filters::DcBlocker;
use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::utils::{ParameterSmoother, Processor};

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
fn sanitize_sample(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

/// Asymmetric transfer-curve family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AsymmetricCurve {
    /// Independent positive and negative `tanh` scaling.
    #[default]
    SplitTanh,
    /// Biased cubic soft clipper with quiescent point subtracted.
    BiasedSoftClip,
    /// `tanh(u + asymmetry * u^2)` normalized to unity small-signal slope.
    EvenHarmonicCubic,
    /// Independent positive and negative soft-clipping thresholds.
    VariableKnee,
}

/// Real-time, zero-allocation asymmetric waveshaper.
#[derive(Debug, Clone)]
pub struct AsymmetricWaveshaper {
    sample_rate: f32,
    curve: AsymmetricCurve,
    pos_drive: ParameterSmoother,
    neg_drive: ParameterSmoother,
    bias: ParameterSmoother,
    asymmetry: ParameterSmoother,
    output_gain: ParameterSmoother,
    mix: ParameterSmoother,
    dc_blocker: DcBlocker,
    oversampler: Oversampler,
    dry_buf: [f32; DRY_BUF_LEN],
    dry_write: usize,
}

impl Default for AsymmetricWaveshaper {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl AsymmetricWaveshaper {
    /// Create a new asymmetric waveshaper with 2x oversampling.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        Self {
            sample_rate: sr,
            curve: AsymmetricCurve::SplitTanh,
            pos_drive: ParameterSmoother::new(sr, 10.0, 1.5),
            neg_drive: ParameterSmoother::new(sr, 10.0, 1.0),
            bias: ParameterSmoother::new(sr, 10.0, 0.0),
            asymmetry: ParameterSmoother::new(sr, 10.0, 0.35),
            output_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            dc_blocker: DcBlocker::new(sr, 20.0),
            oversampler: Oversampler::new(OversamplingFactor::X2),
            dry_buf: [0.0; DRY_BUF_LEN],
            dry_write: 0,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current waveshaper curve.
    #[inline(always)]
    pub fn curve(&self) -> AsymmetricCurve {
        self.curve
    }

    /// Latency in base-rate samples introduced by oversampling.
    #[inline(always)]
    pub fn latency_samples(&self) -> f32 {
        self.oversampler.latency_samples()
    }

    /// Select the asymmetric transfer curve.
    pub fn set_curve(&mut self, curve: AsymmetricCurve) {
        self.curve = curve;
    }

    /// Set positive half-wave drive in dB (`-12.0..=36.0`).
    pub fn set_positive_drive_db(&mut self, drive_db: f32) {
        let db = sanitize(drive_db, 0.0, -12.0, 36.0);
        self.pos_drive.set_target(db_to_linear_approx(db));
    }

    /// Set negative half-wave drive in dB (`-12.0..=36.0`).
    pub fn set_negative_drive_db(&mut self, drive_db: f32) {
        let db = sanitize(drive_db, 0.0, -12.0, 36.0);
        self.neg_drive.set_target(db_to_linear_approx(db));
    }

    /// Set DC bias offset (`-0.75..=0.75`).
    pub fn set_bias(&mut self, bias: f32) {
        self.bias.set_target(sanitize(bias, 0.0, -0.75, 0.75));
    }

    /// Set asymmetry factor (`-1.0..=1.0`).
    pub fn set_asymmetry(&mut self, asymmetry: f32) {
        self.asymmetry
            .set_target(sanitize(asymmetry, 0.35, -1.0, 1.0));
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

    /// Clear DC blocker, oversampling, and dry-alignment state.
    pub fn reset(&mut self) {
        self.dc_blocker.reset();
        self.oversampler.reset();
        self.dry_buf = [0.0; DRY_BUF_LEN];
        self.dry_write = 0;
    }

    #[inline(always)]
    fn soft_cubic(u: f32) -> f32 {
        if u >= 1.5 {
            1.0
        } else if u <= -1.5 {
            -1.0
        } else {
            u - (4.0 / 27.0) * u * u * u
        }
    }

    #[inline(always)]
    fn shape(curve: AsymmetricCurve, x: f32, pos_d: f32, neg_d: f32, bias: f32, asym: f32) -> f32 {
        match curve {
            AsymmetricCurve::SplitTanh => {
                let u = x + bias;
                let eval = |v: f32| {
                    if v >= 0.0 {
                        let scale = (1.0 - 0.4 * asym).max(0.2);
                        scale * (v * pos_d / scale).tanh()
                    } else {
                        let scale = (1.0 + 0.4 * asym).max(0.2);
                        scale * (v * neg_d / scale).tanh()
                    }
                };
                eval(u) - eval(bias)
            }
            AsymmetricCurve::BiasedSoftClip => {
                let drive = 0.5 * (pos_d + neg_d);
                let b = bias + 0.3 * asym;
                Self::soft_cubic(x * drive + b) - Self::soft_cubic(b)
            }
            AsymmetricCurve::EvenHarmonicCubic => {
                let drive = 0.5 * (pos_d + neg_d);
                let u = x * drive + bias;
                let raw = |v: f32| (v + 0.65 * asym * v * v).tanh();
                raw(u) - raw(bias)
            }
            AsymmetricCurve::VariableKnee => {
                let t_pos = (0.75 - 0.4 * asym).clamp(0.2, 1.0);
                let t_neg = (0.75 + 0.4 * asym).clamp(0.2, 1.0);
                let eval = |v: f32| {
                    if v >= 0.0 {
                        let d = v * pos_d;
                        if d <= t_pos {
                            d
                        } else {
                            let span = (1.0 - t_pos).max(1e-3);
                            t_pos + span * ((d - t_pos) / span).tanh()
                        }
                    } else {
                        let d = (-v) * neg_d;
                        if d <= t_neg {
                            -d
                        } else {
                            let span = (1.0 - t_neg).max(1e-3);
                            -(t_neg + span * ((d - t_neg) / span).tanh())
                        }
                    }
                };
                eval(x + bias) - eval(bias)
            }
        }
    }

    /// Process one audio sample.
    #[inline(always)]
    pub fn process(&mut self, input: f32) -> f32 {
        let input = sanitize_sample(input);
        let pos_d = self.pos_drive.process_sample();
        let neg_d = self.neg_drive.process_sample();
        let bias = self.bias.process_sample();
        let asym = self.asymmetry.process_sample();
        let out_gain = self.output_gain.process_sample();
        let mix = self.mix.process_sample();

        let latency = self.oversampler.latency_samples().round() as usize;
        self.dry_buf[self.dry_write] = input;
        let read_idx = (self.dry_write + DRY_BUF_LEN - (latency & DRY_BUF_MASK)) & DRY_BUF_MASK;
        let dry = self.dry_buf[read_idx];
        self.dry_write = (self.dry_write + 1) & DRY_BUF_MASK;

        let curve = self.curve;
        let shaped = self
            .oversampler
            .process_sample(input, |x| Self::shape(curve, x, pos_d, neg_d, bias, asym));

        let wet = self.dc_blocker.process(shaped) * out_gain;
        sanitize_sample(dry * (1.0 - mix) + wet * mix)
    }

    /// Process a block of samples in place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process(*sample);
        }
    }
}

impl Processor for AsymmetricWaveshaper {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn harmonic_mag(buf: &[f32], freq_hz: f32, sr: f32) -> f32 {
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (i, &s) in buf.iter().enumerate() {
            let phase = TAU * freq_hz * i as f32 / sr;
            re += s * phase.cos();
            im -= s * phase.sin();
        }
        (re * re + im * im).sqrt() / buf.len() as f32
    }

    #[test]
    fn silence_stays_zero() {
        for curve in [
            AsymmetricCurve::SplitTanh,
            AsymmetricCurve::BiasedSoftClip,
            AsymmetricCurve::EvenHarmonicCubic,
            AsymmetricCurve::VariableKnee,
        ] {
            let mut ws = AsymmetricWaveshaper::new(48_000.0);
            ws.set_curve(curve);
            for _ in 0..256 {
                assert_eq!(ws.process(0.0), 0.0);
            }
        }
    }

    #[test]
    fn symmetric_settings_produce_negligible_second_harmonic() {
        let sr = 48_000.0;
        let f0 = 200.0;
        let mut ws = AsymmetricWaveshaper::new(sr);
        ws.set_curve(AsymmetricCurve::EvenHarmonicCubic);
        ws.set_positive_drive_db(12.0);
        ws.set_negative_drive_db(12.0);
        ws.set_asymmetry(0.0);
        ws.set_bias(0.0);

        for _ in 0..4_800 {
            ws.process(0.0);
        }
        let mut buf = Vec::with_capacity(4800);
        for i in 0..4800 {
            let x = (TAU * f0 * i as f32 / sr).sin() * 0.7;
            buf.push(ws.process(x));
        }
        let h2 = harmonic_mag(&buf[2400..], f0 * 2.0, sr);
        let h3 = harmonic_mag(&buf[2400..], f0 * 3.0, sr);
        assert!(h2 < 1e-4 && h3 > 1e-2, "h2={h2}, h3={h3}");
    }

    #[test]
    fn asymmetric_curves_generate_second_harmonic_and_block_dc() {
        let sr = 48_000.0;
        let f0 = 200.0;
        for curve in [
            AsymmetricCurve::SplitTanh,
            AsymmetricCurve::BiasedSoftClip,
            AsymmetricCurve::EvenHarmonicCubic,
            AsymmetricCurve::VariableKnee,
        ] {
            let mut ws = AsymmetricWaveshaper::new(sr);
            ws.set_curve(curve);
            ws.set_positive_drive_db(14.0);
            ws.set_negative_drive_db(6.0);
            ws.set_asymmetry(0.6);
            ws.set_bias(0.15);

            let mut buf = Vec::with_capacity(24_000);
            for i in 0..24_000 {
                let x = (TAU * f0 * i as f32 / sr).sin() * 0.7;
                buf.push(ws.process(x));
            }
            let tail = &buf[16_800..];
            let dc = tail.iter().sum::<f32>() / tail.len() as f32;
            let h2 = harmonic_mag(tail, f0 * 2.0, sr);
            assert!(h2 > 5e-3, "{curve:?} failed to generate 2nd harmonic: {h2}");
            assert!(dc.abs() < 0.01, "{curve:?} leaked DC: {dc}");
        }
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut ws = AsymmetricWaveshaper::new(48_000.0);
        ws.set_positive_drive_db(f32::NAN);
        ws.set_negative_drive_db(f32::INFINITY);
        ws.set_bias(f32::NEG_INFINITY);
        ws.set_asymmetry(f32::NAN);
        ws.set_output_gain_db(f32::NAN);
        ws.set_mix(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e6 } else { -1e6 };
            assert!(ws.process(x).is_finite());
        }

        ws.reset();
        assert_eq!(ws.process(0.0), 0.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut ws = AsymmetricWaveshaper::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            assert!(ws.process(x).is_finite());
        }
    }
}
