//! Oversampling and anti-aliasing utilities.
//!
//! - [`StereoOversampler`]: Wraps two [`Oversampler`] instances for zero-allocation
//!   stereo oversampled nonlinear processing (1x / 2x / 4x / 8x).
//! - [`Adaa1`]: Zero-latency first-order Antiderivative Anti-Aliasing processor for
//!   `HardClip`, `SoftCubic`, `Tanh`, `Arctan`, and custom antiderivative pairs.
//! - [`poly_blep`] and [`poly_blamp`]: Inline polynomial band-limited step and
//!   ramp-corner correction residuals for oscillators and waveshapers.

use crate::synthesis::effects::oversampler::{Oversampler, OversamplingFactor};
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::{FRAC_2_PI, FRAC_PI_2, LN_2};

/// Zero-allocation stereo oversampler for nonlinear stereo closures.
#[derive(Debug, Clone, Copy, Default)]
pub struct StereoOversampler {
    left: Oversampler,
    right: Oversampler,
}

impl StereoOversampler {
    /// Create a new stereo oversampler with the given [`OversamplingFactor`].
    pub fn new(factor: OversamplingFactor) -> Self {
        Self {
            left: Oversampler::new(factor),
            right: Oversampler::new(factor),
        }
    }

    /// Current oversampling factor.
    #[inline(always)]
    pub fn factor(&self) -> OversamplingFactor {
        self.left.factor()
    }

    /// Change oversampling factor. Resets both channels if changed.
    pub fn set_factor(&mut self, factor: OversamplingFactor) {
        self.left.set_factor(factor);
        self.right.set_factor(factor);
    }

    /// Group delay in base-rate samples.
    #[inline(always)]
    pub fn latency_samples(&self) -> f32 {
        self.left.latency_samples()
    }

    /// Clear both channels' FIR delay lines.
    pub fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
    }

    /// Process one stereo frame at the configured oversampled rate through `f`.
    #[inline(always)]
    pub fn process_stereo<F>(&mut self, left: f32, right: f32, mut f: F) -> (f32, f32)
    where
        F: FnMut(f32) -> f32,
    {
        let out_l = self.left.process_sample(left, &mut f);
        let out_r = self.right.process_sample(right, &mut f);
        (out_l, out_r)
    }

    /// Process stereo slices in place through `f`.
    pub fn process_block<F>(&mut self, left: &mut [f32], right: &mut [f32], mut f: F)
    where
        F: FnMut(f32) -> f32,
    {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r, &mut f);
            *l = ol;
            *r = or;
        }
    }
}

/// Built-in shaping curves with exact analytic antiderivatives for [`Adaa1`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AdaaCurve {
    /// Brick-wall hard clip `clamp(x, -1, 1)`.
    HardClip,
    /// C1-continuous cubic soft clip `x - (4/27) * x^3` on `|x| < 1.5`.
    SoftCubic,
    /// Smooth hyperbolic tangent `tanh(x)`.
    #[default]
    Tanh,
    /// Smooth arctangent `(2/pi) * atan((pi/2) * x)`.
    Arctan,
}

/// Zero-latency first-order Antiderivative Anti-Aliasing (ADAA1) waveshaper.
///
/// Evaluates `(F1(x[n]) - F1(x[n-1])) / (x[n] - x[n-1])` (falling back to
/// `f(0.5 * (x[n] + x[n-1]))` when `|x[n] - x[n-1]| < 1e-4`), suppressing
/// aliasing harmonics without oversampling latency.
#[derive(Debug, Clone, Copy)]
pub struct Adaa1 {
    curve: AdaaCurve,
    drive_smoother: ParameterSmoother,
    x_prev: f32,
    f1_prev: f32,
    initialized: bool,
}

impl Default for Adaa1 {
    fn default() -> Self {
        Self::new(AdaaCurve::Tanh)
    }
}

impl Adaa1 {
    /// Create a new ADAA1 processor with `drive = 1.0`.
    pub fn new(curve: AdaaCurve) -> Self {
        Self {
            curve,
            drive_smoother: ParameterSmoother::new(48_000.0, 10.0, 1.0),
            x_prev: 0.0,
            f1_prev: 0.0,
            initialized: false,
        }
    }

    /// Set linear pre-shaper drive (`0.01..=100.0`).
    pub fn set_drive(&mut self, drive: f32) {
        let d = if drive.is_finite() {
            drive.max(0.01).min(100.0)
        } else {
            1.0
        };
        self.drive_smoother.set_target(d);
    }

    /// Select built-in [`AdaaCurve`].
    pub fn set_curve(&mut self, curve: AdaaCurve) {
        self.curve = curve;
        self.initialized = false;
    }

    /// Clear previous sample state and snap parameter smoothers.
    pub fn reset(&mut self) {
        self.drive_smoother.snap();
        self.x_prev = 0.0;
        self.f1_prev = 0.0;
        self.initialized = false;
    }

    #[inline(always)]
    fn eval_f(curve: AdaaCurve, x: f32) -> f32 {
        match curve {
            AdaaCurve::HardClip => x.clamp(-1.0, 1.0),
            AdaaCurve::SoftCubic => {
                if x >= 1.5 {
                    1.0
                } else if x <= -1.5 {
                    -1.0
                } else {
                    x - (4.0 / 27.0) * x * x * x
                }
            }
            AdaaCurve::Tanh => x.tanh(),
            AdaaCurve::Arctan => FRAC_2_PI * (x * FRAC_PI_2).atan(),
        }
    }

    #[inline(always)]
    fn eval_f1(curve: AdaaCurve, x: f32) -> f64 {
        let xd = x as f64;
        match curve {
            AdaaCurve::HardClip => {
                if xd.abs() <= 1.0 {
                    0.5 * xd * xd
                } else {
                    xd.abs() - 0.5
                }
            }
            AdaaCurve::SoftCubic => {
                if xd.abs() < 1.5 {
                    let x2 = xd * xd;
                    0.5 * x2 - (1.0 / 27.0) * x2 * x2
                } else {
                    xd.abs() - (9.0 / 16.0)
                }
            }
            AdaaCurve::Tanh => {
                // Overflow-safe ln(cosh(x)) = |x| + ln(1 + exp(-2|x|)) - ln(2)
                let ax = xd.abs();
                ax + (-2.0 * ax).exp().ln_1p() - (LN_2 as f64)
            }
            AdaaCurve::Arctan => {
                // Integral of (2/pi) * atan((pi/2)*x) = x * (2/pi)*atan((pi/2)*x) - (2/pi^2)*ln(1 + (pi/2 * x)^2)
                let u = (FRAC_PI_2 as f64) * xd;
                let inv_pi2 = (FRAC_2_PI as f64) / std::f64::consts::PI;
                xd * (FRAC_2_PI as f64) * u.atan() - inv_pi2 * (u * u).ln_1p()
            }
        }
    }

    /// Process one sample using the configured [`AdaaCurve`].
    #[inline]
    pub fn process(&mut self, input: f32) -> f32 {
        let drive = self.drive_smoother.process_sample();
        let x = if input.is_finite() {
            (input * drive).clamp(-1e6, 1e6)
        } else {
            0.0
        };
        let f1 = Self::eval_f1(self.curve, x) as f32;

        if !self.initialized {
            self.x_prev = x;
            self.f1_prev = f1;
            self.initialized = true;
            return Self::eval_f(self.curve, x);
        }

        let diff = x - self.x_prev;
        let out = if diff.abs() < 1e-4 {
            Self::eval_f(self.curve, 0.5 * (x + self.x_prev))
        } else {
            (f1 - self.f1_prev) / diff
        };

        self.x_prev = x;
        self.f1_prev = f1;
        out
    }

    /// Process one sample with a caller-supplied `(f, F1)` pair.
    #[inline]
    pub fn process_custom<F, F1>(&mut self, input: f32, f: F, f1_fn: F1) -> f32
    where
        F: FnOnce(f32) -> f32,
        F1: FnOnce(f32) -> f32,
    {
        let x = if input.is_finite() { input } else { 0.0 };
        let f1 = f1_fn(x);
        if !self.initialized {
            self.x_prev = x;
            self.f1_prev = f1;
            self.initialized = true;
            return f(x);
        }

        let diff = x - self.x_prev;
        let out = if diff.abs() < 1e-4 {
            f(0.5 * (x + self.x_prev))
        } else {
            (f1 - self.f1_prev) / diff
        };

        self.x_prev = x;
        self.f1_prev = f1;
        out
    }

    /// Process a buffer in place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process(*sample);
        }
    }
}

impl Processor for Adaa1 {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process(sample)
    }
}

/// Polynomial Band-Limited Step (PolyBLEP) residual for step discontinuities.
///
/// `phase` is normalized in `[0.0, 1.0)` and `dt = freq_hz / sample_rate`.
#[inline(always)]
pub fn poly_blep(phase: f32, dt: f32) -> f32 {
    if dt <= 0.0 || dt >= 0.5 {
        return 0.0;
    }
    if phase < dt {
        let t = phase / dt;
        t + t - t * t - 1.0
    } else if phase > 1.0 - dt {
        let t = (phase - 1.0) / dt;
        t * t + t + t + 1.0
    } else {
        0.0
    }
}

/// Polynomial Band-Limited Ramp (PolyBLAMP) residual for slope discontinuities.
///
/// `phase` is normalized in `[0.0, 1.0)` and `dt = freq_hz / sample_rate`.
#[inline(always)]
pub fn poly_blamp(phase: f32, dt: f32) -> f32 {
    if dt <= 0.0 || dt >= 0.5 {
        return 0.0;
    }
    if phase < dt {
        let t = phase / dt - 1.0;
        -(t * t * t) / 3.0
    } else if phase > 1.0 - dt {
        let t = (phase - 1.0) / dt + 1.0;
        (t * t * t) / 3.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn stereo_oversampler_preserves_dc_and_separation() {
        let mut os = StereoOversampler::new(OversamplingFactor::X4);
        let mut last = (0.0, 0.0);
        for _ in 0..256 {
            last = os.process_stereo(0.8, -0.4, |x| x);
        }
        assert!((last.0 - 0.8).abs() < 1e-4);
        assert!((last.1 + 0.4).abs() < 1e-4);
    }

    #[test]
    fn adaa1_reduces_hard_clip_aliasing_vs_naive() {
        let sr = 48_000.0;
        let f_sig = 9_000.0;
        let f_alias = 3_000.0;
        let n = 4096;

        let measure_alias = |use_adaa: bool| -> f32 {
            let mut adaa = Adaa1::new(AdaaCurve::HardClip);
            adaa.set_drive(3.0);
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for i in 0..n {
                let x = (TAU * f_sig * i as f32 / sr).sin();
                let y = if use_adaa {
                    adaa.process(x)
                } else {
                    (x * 3.0).clamp(-1.0, 1.0)
                };
                if i >= 256 {
                    let phase = TAU * f_alias * i as f32 / sr;
                    re += y * phase.cos();
                    im -= y * phase.sin();
                }
            }
            (re * re + im * im).sqrt() / (n - 256) as f32
        };

        let naive = measure_alias(false);
        let adaa = measure_alias(true);
        assert!(adaa < naive * 0.5, "ADAA1 did not reduce aliasing: naive={naive}, adaa={adaa}");
    }

    #[test]
    fn adaa1_stays_finite_on_extreme_inputs() {
        for curve in [
            AdaaCurve::HardClip,
            AdaaCurve::SoftCubic,
            AdaaCurve::Tanh,
            AdaaCurve::Arctan,
        ] {
            let mut adaa = Adaa1::new(curve);
            for i in 0..256 {
                let x = if i % 2 == 0 { 1e6 } else { -1e6 };
                let y = adaa.process(x);
                assert!(y.is_finite() && y.abs() <= 1.05, "{curve:?} out={y}");
            }
        }
    }

    #[test]
    fn poly_blep_and_blamp_vanish_away_from_discontinuity() {
        assert_eq!(poly_blep(0.5, 0.01), 0.0);
        assert_eq!(poly_blamp(0.5, 0.01), 0.0);
        assert!(poly_blep(0.005, 0.01).abs() > 0.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut os = StereoOversampler::new(crate::synthesis::effects::OversamplingFactor::X4);
        let mut adaa = Adaa1::new(AdaaCurve::Tanh);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 4.0 - 2.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let y = adaa.process(x);
            let (l, r_out) = os.process_stereo(x, -x, |s| s.tanh());
            assert!(y.is_finite() && l.is_finite() && r_out.is_finite());
        }
    }
}
