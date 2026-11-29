//! Multi-stage oversampled waveshaper with pre/post tilt and resonant EQ.
//!
//! Cascades up to [`MAX_SHAPER_STAGES`] (4) independent nonlinear waveshaping stages inside a
//! zero-allocation polyphase halfband [`Oversampler`], bracketed by:
//! - **Pre-EQ:** 1st-order shelving tilt filter + TPT state-variable resonant bell filter.
//! - **Post-EQ:** 1st-order shelving tilt filter + TPT state-variable resonant bell filter.
//!
//! Each active stage supports independent drive, DC bias, odd/even asymmetry, curve family
//! ([`StageCurve`]), and per-stage wet/dry blend, with quiescent DC offset subtraction and a
//! post-oversampling [`DcBlocker`] plus latency-aligned dry blend.

use crate::synthesis::effects::oversampler::{Oversampler, OversamplingFactor};
use crate::synthesis::filters::DcBlocker;
use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::PI;

/// Maximum number of cascaded waveshaper stages in [`MultiStageWaveshaper`].
pub const MAX_SHAPER_STAGES: usize = 4;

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

/// Transfer curve shape for a single stage in [`MultiStageWaveshaper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StageCurve {
    /// Smooth odd-harmonic hyperbolic tangent saturation.
    #[default]
    SoftTanh,
    /// Asymmetric triode-like saturation generating warm even + odd harmonics.
    AsymmetricTriode,
    /// Hard diode-style clipping (`clamp(-1, 1)`).
    HardClip,
    /// Smooth `(2 / pi) * atan(x)` saturation with extended headroom.
    Arctan,
    /// Sinusoidal wavefolder (`sin(x * pi/2)`).
    Foldback,
}

/// Configuration for one stage of [`MultiStageWaveshaper`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageConfig {
    /// Whether this stage processes audio (false = bypassed).
    pub enabled: bool,
    /// Nonlinear transfer function.
    pub curve: StageCurve,
    /// Stage input drive in dB (`-12.0..=36.0`).
    pub drive_db: f32,
    /// Pre-shaper DC bias (`-0.75..=0.75`) for even-harmonic asymmetry.
    pub bias: f32,
    /// Positive/negative slope asymmetry (`-0.8..=0.8`).
    pub asymmetry: f32,
    /// Stage wet/dry blend (`0.0..=1.0`).
    pub mix: f32,
}

impl Default for StageConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            curve: StageCurve::SoftTanh,
            drive_db: 6.0,
            bias: 0.0,
            asymmetry: 0.0,
            mix: 1.0,
        }
    }
}

/// First-order shelving tilt filter + TPT SVF resonant bell filter.
#[derive(Debug, Clone, Copy)]
struct TiltBellEq {
    sample_rate: f32,
    // 1-pole tilt state & gains
    tilt_lp_state: f32,
    tilt_g: f32,
    tilt_low_gain: f32,
    tilt_high_gain: f32,
    // TPT SVF bell state & coefficients
    bell_ic1: f32,
    bell_ic2: f32,
    bell_g: f32,
    bell_k: f32,
    bell_amp: f32,
}

impl TiltBellEq {
    fn new(sample_rate: f32) -> Self {
        let mut eq = Self {
            sample_rate,
            tilt_lp_state: 0.0,
            tilt_g: 0.1,
            tilt_low_gain: 1.0,
            tilt_high_gain: 1.0,
            bell_ic1: 0.0,
            bell_ic2: 0.0,
            bell_g: 0.1,
            bell_k: 1.0,
            bell_amp: 1.0,
        };
        eq.set_tilt(0.0, 1000.0);
        eq.set_bell(1000.0, 1.0, 0.0);
        eq
    }

    fn set_tilt(&mut self, tilt_db: f32, pivot_hz: f32) {
        let db = sanitize(tilt_db, 0.0, -12.0, 12.0);
        let freq = sanitize(pivot_hz, 1000.0, 100.0, (self.sample_rate * 0.45).max(200.0));
        let omega = (2.0 * PI * freq / self.sample_rate).min(2.5);
        self.tilt_g = omega / (1.0 + omega);
        self.tilt_high_gain = db_to_linear_approx(db * 0.5);
        self.tilt_low_gain = db_to_linear_approx(-db * 0.5);
    }

    fn set_bell(&mut self, freq_hz: f32, q: f32, gain_db: f32) {
        let freq = sanitize(freq_hz, 1000.0, 40.0, (self.sample_rate * 0.45).max(200.0));
        let q_val = sanitize(q, 1.0, 0.5, 12.0);
        let db = sanitize(gain_db, 0.0, -18.0, 18.0);
        let a = db_to_linear_approx(db * 0.5).max(0.05);
        self.bell_g = (PI * freq / self.sample_rate).tan();
        self.bell_k = 1.0 / (q_val * a);
        self.bell_amp = a;
    }

    fn reset(&mut self) {
        self.tilt_lp_state = 0.0;
        self.bell_ic1 = 0.0;
        self.bell_ic2 = 0.0;
    }

    #[inline(always)]
    fn process(&mut self, x: f32) -> f32 {
        // 1-pole tilt: split into low + high around pivot
        self.tilt_lp_state = flush_denormal(
            self.tilt_lp_state + self.tilt_g * (x - self.tilt_lp_state),
        );
        let lp = self.tilt_lp_state;
        let hp = x - lp;
        let tilted = lp * self.tilt_low_gain + hp * self.tilt_high_gain;

        // TPT SVF peaking bell
        let g = self.bell_g;
        let k = self.bell_k;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = tilted - self.bell_ic2;
        let v1 = a1 * self.bell_ic1 + a2 * v3;
        let v2 = self.bell_ic2 + a2 * self.bell_ic1 + a3 * v3;
        self.bell_ic1 = flush_denormal(2.0 * v1 - self.bell_ic1);
        self.bell_ic2 = flush_denormal(2.0 * v2 - self.bell_ic2);

        let m1 = k * (self.bell_amp * self.bell_amp - 1.0);
        tilted + m1 * v1
    }
}

/// Real-time, zero-allocation multi-stage oversampled waveshaper.
#[derive(Debug, Clone)]
pub struct MultiStageWaveshaper {
    sample_rate: f32,
    stages: [StageConfig; MAX_SHAPER_STAGES],
    pre_eq: TiltBellEq,
    post_eq: TiltBellEq,
    oversampler: Oversampler,
    dc_blocker: DcBlocker,
    output_gain: ParameterSmoother,
    mix: ParameterSmoother,
    dry_buf: [f32; DRY_BUF_LEN],
    dry_write: usize,
}

impl Default for MultiStageWaveshaper {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl MultiStageWaveshaper {
    /// Create a new 4-stage oversampled waveshaper (`X4` oversampling, stage 0 active).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let mut stages = [StageConfig::default(); MAX_SHAPER_STAGES];
        stages[0] = StageConfig {
            enabled: true,
            curve: StageCurve::SoftTanh,
            drive_db: 8.0,
            bias: 0.0,
            asymmetry: 0.15,
            mix: 1.0,
        };

        Self {
            sample_rate: sr,
            stages,
            pre_eq: TiltBellEq::new(sr),
            post_eq: TiltBellEq::new(sr),
            oversampler: Oversampler::new(OversamplingFactor::X4),
            dc_blocker: DcBlocker::new(sr, 20.0),
            output_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            dry_buf: [0.0; DRY_BUF_LEN],
            dry_write: 0,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Latency in base-rate samples introduced by the active oversampling factor.
    #[inline(always)]
    pub fn latency_samples(&self) -> f32 {
        self.oversampler.latency_samples()
    }

    /// Configure stage `index` (`0..MAX_SHAPER_STAGES`).
    pub fn set_stage(&mut self, index: usize, config: StageConfig) {
        if let Some(slot) = self.stages.get_mut(index) {
            *slot = StageConfig {
                enabled: config.enabled,
                curve: config.curve,
                drive_db: sanitize(config.drive_db, 0.0, -12.0, 36.0),
                bias: sanitize(config.bias, 0.0, -0.75, 0.75),
                asymmetry: sanitize(config.asymmetry, 0.0, -0.8, 0.8),
                mix: sanitize(config.mix, 1.0, 0.0, 1.0),
            };
        }
    }

    /// Read current configuration of stage `index`.
    pub fn stage(&self, index: usize) -> Option<StageConfig> {
        self.stages.get(index).copied()
    }

    /// Configure Pre-EQ shelving tilt (`tilt_db: -12..=12`, `pivot_hz: 100..=10_000`).
    pub fn set_pre_tilt(&mut self, tilt_db: f32, pivot_hz: f32) {
        self.pre_eq.set_tilt(tilt_db, pivot_hz);
    }

    /// Configure Pre-EQ resonant bell (`freq_hz: 40..=16_000`, `q: 0.5..=12.0`, `gain_db: -18..=18`).
    pub fn set_pre_resonant_eq(&mut self, freq_hz: f32, q: f32, gain_db: f32) {
        self.pre_eq.set_bell(freq_hz, q, gain_db);
    }

    /// Configure Post-EQ shelving tilt (`tilt_db: -12..=12`, `pivot_hz: 100..=10_000`).
    pub fn set_post_tilt(&mut self, tilt_db: f32, pivot_hz: f32) {
        self.post_eq.set_tilt(tilt_db, pivot_hz);
    }

    /// Configure Post-EQ resonant bell (`freq_hz: 40..=16_000`, `q: 0.5..=12.0`, `gain_db: -18..=18`).
    pub fn set_post_resonant_eq(&mut self, freq_hz: f32, q: f32, gain_db: f32) {
        self.post_eq.set_bell(freq_hz, q, gain_db);
    }

    /// Set oversampling factor (`None`, `X2`, `X4`, `X8`).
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

    /// Set parallel dry/wet mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear EQ, oversampler, DC blocker, and dry alignment buffers.
    pub fn reset(&mut self) {
        self.pre_eq.reset();
        self.post_eq.reset();
        self.oversampler.reset();
        self.dc_blocker.reset();
        self.dry_buf = [0.0; DRY_BUF_LEN];
        self.dry_write = 0;
    }

    #[inline(always)]
    fn eval_curve(u: f32, curve: StageCurve, asym: f32) -> f32 {
        let scaled = if u >= 0.0 {
            u * (1.0 + asym)
        } else {
            u * (1.0 - asym)
        };
        match curve {
            StageCurve::SoftTanh => scaled.tanh(),
            StageCurve::AsymmetricTriode => {
                let s = scaled + 0.25 * asym * scaled * scaled;
                s.tanh()
            }
            StageCurve::HardClip => scaled.clamp(-1.0, 1.0),
            StageCurve::Arctan => (2.0 / PI) * scaled.atan(),
            StageCurve::Foldback => (scaled * (PI * 0.5)).sin(),
        }
    }

    #[inline(always)]
    fn eval_stages(&self, x: f32) -> f32 {
        let mut sig = x;
        for stage in &self.stages {
            if !stage.enabled {
                continue;
            }
            let drive = db_to_linear_approx(stage.drive_db);
            let u = sig * drive + stage.bias;
            let quiescent = Self::eval_curve(stage.bias, stage.curve, stage.asymmetry);
            let shaped = Self::eval_curve(u, stage.curve, stage.asymmetry) - quiescent;
            sig = sig * (1.0 - stage.mix) + shaped * stage.mix;
        }
        sig
    }

    /// Process one sample through Pre-EQ -> Oversampled Stages -> DC Blocker -> Post-EQ -> Dry/Wet Mix.
    #[inline(always)]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let x = if input.is_finite() { input } else { 0.0 };
        let out_gain = self.output_gain.process_sample();
        let mix = self.mix.process_sample();

        self.dry_buf[self.dry_write] = x;
        let delay = self.oversampler.latency_samples().round() as usize;
        let read_idx = (self.dry_write + DRY_BUF_LEN - delay) & DRY_BUF_MASK;
        let dry = self.dry_buf[read_idx];
        self.dry_write = (self.dry_write + 1) & DRY_BUF_MASK;

        let pre = self.pre_eq.process(x);
        let stages = &self.stages;
        let shaped = self.oversampler.process_sample(pre, |s| {
            let mut sig = s;
            for stage in stages {
                if !stage.enabled {
                    continue;
                }
                let drive = db_to_linear_approx(stage.drive_db);
                let u = sig * drive + stage.bias;
                let quiescent = Self::eval_curve(stage.bias, stage.curve, stage.asymmetry);
                let wet = Self::eval_curve(u, stage.curve, stage.asymmetry) - quiescent;
                sig = sig * (1.0 - stage.mix) + wet * stage.mix;
            }
            sig
        });

        let blocked = self.dc_blocker.process(shaped);
        let post = self.post_eq.process(blocked) * out_gain;
        let _ = Self::eval_stages; // keep helper linked cleanly
        dry * (1.0 - mix) + post * mix
    }

    /// Process a block of samples in-place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for s in buffer.iter_mut() {
            *s = self.process_sample(*s);
        }
    }
}

impl Processor for MultiStageWaveshaper {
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
        let mut ws = MultiStageWaveshaper::new(48_000.0);
        for _ in 0..2048 {
            let y = ws.process_sample(0.0);
            assert!(y.abs() < 1e-6, "non-zero silence output: {y}");
        }
    }

    #[test]
    fn cascading_stages_increase_harmonic_content() {
        let sr = 48_000.0;
        let mut one = MultiStageWaveshaper::new(sr);
        one.set_oversampling(OversamplingFactor::X4);

        let mut two = MultiStageWaveshaper::new(sr);
        two.set_oversampling(OversamplingFactor::X4);
        two.set_stage(
            1,
            StageConfig {
                enabled: true,
                curve: StageCurve::AsymmetricTriode,
                drive_db: 12.0,
                bias: 0.2,
                asymmetry: 0.4,
                mix: 1.0,
            },
        );

        let mut diff_energy = 0.0f32;
        for i in 0..2048 {
            let x = 0.4 * (TAU * 330.0 * i as f32 / sr).sin();
            let y1 = one.process_sample(x);
            let y2 = two.process_sample(x);
            if i > 256 {
                diff_energy += (y2 - y1) * (y2 - y1);
            }
        }
        assert!(diff_energy > 0.5, "second stage had negligible effect: {diff_energy}");
    }

    #[test]
    fn pre_and_post_tilt_eq_shape_frequency_balance() {
        let sr = 48_000.0;
        let mut dark = MultiStageWaveshaper::new(sr);
        dark.set_oversampling(OversamplingFactor::None);
        dark.set_post_tilt(-10.0, 1000.0);

        let mut bright = MultiStageWaveshaper::new(sr);
        bright.set_oversampling(OversamplingFactor::None);
        bright.set_post_tilt(10.0, 1000.0);

        let mut e_dark = 0.0f32;
        let mut e_bright = 0.0f32;
        for i in 0..2048 {
            let x = 0.2 * (TAU * 6000.0 * i as f32 / sr).sin();
            let yd = dark.process_sample(x);
            let yb = bright.process_sample(x);
            if i > 512 {
                e_dark += yd * yd;
                e_bright += yb * yb;
            }
        }
        assert!(e_bright > e_dark * 2.0, "bright={e_bright}, dark={e_dark}");
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut ws = MultiStageWaveshaper::new(48_000.0);
        ws.set_pre_tilt(f32::NAN, f32::INFINITY);
        ws.set_post_resonant_eq(f32::NEG_INFINITY, f32::NAN, f32::INFINITY);
        ws.set_output_gain_db(f32::NAN);
        ws.set_mix(f32::NAN);

        let mut seed = 0x1122_3344u32;
        for i in 0..4096 {
            let x = if i % 71 == 0 {
                f32::NAN
            } else if i % 109 == 0 {
                f32::INFINITY
            } else {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0) * 1e4
            };
            let y = ws.process_sample(x);
            assert!(y.is_finite(), "non-finite sample at {i}: {y}");
        }
    }
}
