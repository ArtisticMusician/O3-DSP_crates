//! Stereo auto-panner with selectable pan laws, LFO shapes, edge smoothing,
//! and stereo width preservation.

use crate::synthesis::utils::ParameterSmoother;
use std::f32::consts::{FRAC_PI_2, TAU};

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

/// Panning law for [`AutoPan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PanLaw {
    /// Constant-power (`cos` / `sin`) law — preserves perceived loudness across center.
    #[default]
    ConstantPower,
    /// Linear balance law (`1 - p` / `1 + p`).
    Linear,
}

/// LFO waveform for [`AutoPan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AutoPanShape {
    /// Smooth sinusoidal sweep.
    #[default]
    Sine,
    /// Linear triangle sweep.
    Triangle,
    /// Hard-edged square (softened via `smoothing_ms`).
    SquareSmooth,
    /// Rising sawtooth sweep (L -> R).
    SawUp,
    /// Falling sawtooth sweep (R -> L).
    SawDown,
}

/// Real-time, zero-allocation stereo auto-panner.
#[derive(Debug, Clone)]
pub struct AutoPan {
    sample_rate: f32,
    pan_law: PanLaw,
    shape: AutoPanShape,
    rate_hz: ParameterSmoother,
    depth: ParameterSmoother,
    width: ParameterSmoother,
    pan_smoother: ParameterSmoother,
    phase: f32,
}

impl Default for AutoPan {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl AutoPan {
    /// Create a new auto-panner (`1.0 Hz`, `75%` depth, `ConstantPower`, `Sine`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        Self {
            sample_rate: sr,
            pan_law: PanLaw::ConstantPower,
            shape: AutoPanShape::Sine,
            rate_hz: ParameterSmoother::new(sr, 10.0, 1.0),
            depth: ParameterSmoother::new(sr, 10.0, 0.75),
            width: ParameterSmoother::new(sr, 10.0, 1.0),
            pan_smoother: ParameterSmoother::new(sr, 5.0, 0.0),
            phase: 0.0,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Select panning law ([`PanLaw`]).
    pub fn set_pan_law(&mut self, law: PanLaw) {
        self.pan_law = law;
    }

    /// Select LFO shape ([`AutoPanShape`]).
    pub fn set_shape(&mut self, shape: AutoPanShape) {
        self.shape = shape;
    }

    /// Set sweep rate in Hz (`0.05..=25.0`).
    pub fn set_rate_hz(&mut self, hz: f32) {
        self.rate_hz.set_target(sanitize(hz, 1.0, 0.05, 25.0));
    }

    /// Set pan excursion depth (`0.0..=1.0`).
    pub fn set_depth(&mut self, depth: f32) {
        self.depth.set_target(sanitize(depth, 0.75, 0.0, 1.0));
    }

    /// Set stereo source preservation width (`0.0` = pan mono sum, `1.0` = stereo balance).
    pub fn set_width(&mut self, width: f32) {
        self.width.set_target(sanitize(width, 1.0, 0.0, 1.0));
    }

    /// Set LFO edge smoothing time in ms (`0.0..=50.0`) for sharp shapes.
    pub fn set_smoothing_ms(&mut self, ms: f32) {
        self.pan_smoother
            .set_time(self.sample_rate, sanitize(ms, 5.0, 0.0, 50.0));
    }

    /// Retrigger LFO phase to `0.0`.
    pub fn retrigger(&mut self) {
        self.phase = 0.0;
    }

    /// Reset LFO phase and pan smoother.
    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.pan_smoother.reset(0.0);
    }

    #[inline(always)]
    fn eval_bipolar(&self, p: f32) -> f32 {
        match self.shape {
            AutoPanShape::Sine => (TAU * p).sin(),
            AutoPanShape::Triangle => {
                if p < 0.25 {
                    4.0 * p
                } else if p < 0.75 {
                    2.0 - 4.0 * p
                } else {
                    4.0 * p - 4.0
                }
            }
            AutoPanShape::SquareSmooth => {
                if p < 0.5 {
                    1.0
                } else {
                    -1.0
                }
            }
            AutoPanShape::SawUp => 2.0 * p - 1.0,
            AutoPanShape::SawDown => 1.0 - 2.0 * p,
        }
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let rate = self.rate_hz.process_sample();
        let depth = self.depth.process_sample();
        let width = self.width.process_sample();

        let raw_pan = self.eval_bipolar(self.phase) * depth;
        self.pan_smoother.set_target(raw_pan);
        let pan = self.pan_smoother.process_sample().clamp(-1.0, 1.0);

        self.phase = (self.phase + rate / self.sample_rate).fract();

        let mono = (left + right) * 0.5;
        let in_l = mono + (left - mono) * width;
        let in_r = mono + (right - mono) * width;

        match self.pan_law {
            PanLaw::ConstantPower => {
                // At pan = 0 -> angle = pi/4 -> cos = sin = 1/sqrt(2); scale by sqrt(2) for unity center.
                let angle = (pan + 1.0) * 0.5 * FRAC_PI_2;
                let (sin_p, cos_p) = angle.sin_cos();
                (in_l * cos_p * 1.4142135, in_r * sin_p * 1.4142135)
            }
            PanLaw::Linear => {
                let g_l = (1.0 - pan).min(1.0);
                let g_r = (1.0 + pan).min(1.0);
                (in_l * g_l, in_r * g_r)
            }
        }
    }

    /// Pan one mono input sample into stereo.
    #[inline(always)]
    pub fn process_mono_to_stereo(&mut self, input: f32) -> (f32, f32) {
        self.process_stereo(input, input)
    }

    /// Process a stereo block in place.
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_stays_silent() {
        let mut ap = AutoPan::new(48_000.0);
        for _ in 0..1024 {
            assert_eq!(ap.process_stereo(0.0, 0.0), (0.0, 0.0));
        }
    }

    #[test]
    fn constant_power_preserves_total_energy_on_mono_input() {
        let sr = 48_000.0;
        let mut ap = AutoPan::new(sr);
        ap.set_pan_law(PanLaw::ConstantPower);
        ap.set_rate_hz(4.0);
        ap.set_depth(1.0);
        for _ in 0..4_800 {
            ap.process_mono_to_stereo(0.0);
        }

        for _ in 0..12_000 {
            let (l, r) = ap.process_mono_to_stereo(0.5);
            // Total power L^2 + R^2 == 2 * 0.5^2 == 0.5
            let total_pow = l * l + r * r;
            assert!((total_pow - 0.5).abs() < 0.02, "power fluctuated: {total_pow}");
        }
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut ap = AutoPan::new(48_000.0);
        ap.set_rate_hz(f32::NAN);
        ap.set_depth(f32::INFINITY);
        ap.set_width(f32::NEG_INFINITY);
        ap.set_smoothing_ms(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e4 } else { -1e4 };
            let (l, r) = ap.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        ap.reset();
        assert_eq!(ap.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut ap = AutoPan::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = ap.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
