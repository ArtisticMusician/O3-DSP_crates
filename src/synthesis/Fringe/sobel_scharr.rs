//! 2D Sobel & Scharr Edge Detection Audio Filter.
//!
//! Originating in computer vision for isotropic 2D spatial gradient estimation, the
//! **Sobel** (`[1, 2, 1]` / `[-1, 0, 1]`) and **Scharr** (`[3, 10, 3]` / `[-3, 0, 3]`)
//! operators compute directional derivatives `Gx` and `Gy` across a 3x3 neighborhood.
//!
//! # Audio Mapping (2D Time-Scale & Time-Spatial Patches)
//! - **Mono (`tick` / `Processor`)**: Builds a 3x3 `(time x scale)` surface from 3 temporal
//!   taps (`t-2, t-1, t0`) and 3 smoothing scales (`raw`, `1-pole smoothed`, `2-stage smoothed`).
//!   `Gx` measures temporal attack slope; `-Gy` measures fine-vs-coarse high-frequency detail.
//! - **Stereo (`process_stereo`)**: Builds a 3x3 `(time x spatial)` surface from `[left, mid, right]`
//!   over 3 temporal taps, where `Gx` captures temporal transients and `Gy` captures stereo width
//!   gradients.
//!
//! All state is stack-allocated with zero heap allocations.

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
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if x.abs() < 1e-24 {
        0.0
    } else {
        x
    }
}

/// 2D discrete gradient kernel family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GradientOperator {
    /// Scharr 3x3 operator (`[3, 10, 3]` / `[-3, 0, 3]`, normalized by `1/32`).
    /// Superior rotational isotropy and sharper edge response.
    #[default]
    Scharr,
    /// Sobel 3x3 operator (`[1, 2, 1]` / `[-1, 0, 1]`, normalized by `1/8`).
    Sobel,
}

/// Output mode for [`SobelScharrFilter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EdgeOutputMode {
    /// Adds weighted 2D edge detail (`center + strength * (Gx - Gy)`) to sharpen transients.
    #[default]
    TransientEnhance,
    /// Horizontal (temporal) gradient `Gx` only.
    GradientX,
    /// Vertical (scale or stereo) gradient `Gy` only.
    GradientY,
    /// Euclidean gradient magnitude `sqrt(Gx^2 + Gy^2)`.
    Magnitude,
}

/// Real-time, zero-allocation 2D Sobel & Scharr edge-detection audio filter.
#[derive(Debug, Clone, Copy)]
pub struct SobelScharrFilter {
    sample_rate: f32,
    operator: GradientOperator,
    mode: EdgeOutputMode,

    strength_smoother: ParameterSmoother,
    mix_smoother: ParameterSmoother,
    smoothness: f32,

    // Multi-scale 1-pole cascade states for mono 3x3 (time x scale) patch
    s1: f32,
    s2: f32,
    // patch[scale_row][time_col], col 2 = newest, col 1 = center, col 0 = oldest
    patch: [[f32; 3]; 3],
    // stereo_patch[channel_row: L/M/R][time_col]
    stereo_patch: [[f32; 3]; 3],

    last_gx: f32,
    last_gy: f32,
    last_mag: f32,
    last_angle: f32,
}

impl Default for SobelScharrFilter {
    fn default() -> Self {
        Self::new(48_000.0, GradientOperator::Scharr)
    }
}

impl SobelScharrFilter {
    /// Create a new Sobel/Scharr 2D edge filter.
    pub fn new(sample_rate: f32, operator: GradientOperator) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        Self {
            sample_rate: sr,
            operator,
            mode: EdgeOutputMode::TransientEnhance,
            strength_smoother: ParameterSmoother::new(sr, 5.0, 1.0),
            mix_smoother: ParameterSmoother::new(sr, 5.0, 1.0),
            smoothness: 0.5,
            s1: 0.0,
            s2: 0.0,
            patch: [[0.0; 3]; 3],
            stereo_patch: [[0.0; 3]; 3],
            last_gx: 0.0,
            last_gy: 0.0,
            last_mag: 0.0,
            last_angle: 0.0,
        }
    }

    /// Select [`GradientOperator::Scharr`] or [`GradientOperator::Sobel`].
    pub fn set_operator(&mut self, operator: GradientOperator) {
        self.operator = operator;
    }

    /// Select [`EdgeOutputMode`].
    pub fn set_mode(&mut self, mode: EdgeOutputMode) {
        self.mode = mode;
    }

    /// Set edge enhancement / output gain (`0.0..=8.0`, smoothed).
    pub fn set_strength(&mut self, strength: f32) {
        self.strength_smoother
            .set_target(sanitize(strength, 1.0, 0.0, 8.0));
    }

    /// Set scale-space smoothing factor (`0.01..=0.99`, default `0.5`).
    pub fn set_smoothness(&mut self, smoothness: f32) {
        self.smoothness = sanitize(smoothness, 0.5, 0.01, 0.99);
    }

    /// Set dry/wet mix (`0.0..=1.0`, smoothed).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix_smoother.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Reset internal 3x3 patches and scale states.
    pub fn reset(&mut self) {
        self.s1 = 0.0;
        self.s2 = 0.0;
        self.patch = [[0.0; 3]; 3];
        self.stereo_patch = [[0.0; 3]; 3];
        self.last_gx = 0.0;
        self.last_gy = 0.0;
        self.last_mag = 0.0;
        self.last_angle = 0.0;
    }

    /// Active gradient operator.
    #[inline(always)]
    pub fn operator(&self) -> GradientOperator {
        self.operator
    }

    /// Active output mode.
    #[inline(always)]
    pub fn mode(&self) -> EdgeOutputMode {
        self.mode
    }

    /// Algorithmic latency in samples (`1`, corresponding to the center column of the 3x3 patch).
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        1
    }

    /// Latest horizontal (temporal) gradient `Gx`.
    #[inline(always)]
    pub fn last_gradient_x(&self) -> f32 {
        self.last_gx
    }

    /// Latest vertical (scale or stereo) gradient `Gy`.
    #[inline(always)]
    pub fn last_gradient_y(&self) -> f32 {
        self.last_gy
    }

    /// Latest Euclidean gradient magnitude `sqrt(Gx^2 + Gy^2)`.
    #[inline(always)]
    pub fn last_magnitude(&self) -> f32 {
        self.last_mag
    }

    /// Latest gradient orientation angle `atan2(Gy, Gx)` in radians.
    #[inline(always)]
    pub fn last_angle(&self) -> f32 {
        self.last_angle
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    #[inline(always)]
    fn convolve_patch(patch: &[[f32; 3]; 3], operator: GradientOperator) -> (f32, f32) {
        match operator {
            GradientOperator::Sobel => {
                let gx = ((patch[0][2] - patch[0][0])
                    + 2.0 * (patch[1][2] - patch[1][0])
                    + (patch[2][2] - patch[2][0]))
                    * 0.125;
                let gy = ((patch[2][0] - patch[0][0])
                    + 2.0 * (patch[2][1] - patch[0][1])
                    + (patch[2][2] - patch[0][2]))
                    * 0.125;
                (gx, gy)
            }
            GradientOperator::Scharr => {
                let gx = (3.0 * (patch[0][2] - patch[0][0])
                    + 10.0 * (patch[1][2] - patch[1][0])
                    + 3.0 * (patch[2][2] - patch[2][0]))
                    * (1.0 / 32.0);
                let gy = (3.0 * (patch[2][0] - patch[0][0])
                    + 10.0 * (patch[2][1] - patch[0][1])
                    + 3.0 * (patch[2][2] - patch[0][2]))
                    * (1.0 / 32.0);
                (gx, gy)
            }
        }
    }

    /// Process a single mono sample over the 3x3 `(time x scale)` patch.
    #[inline]
    pub fn tick(&mut self, sample: f32) -> f32 {
        let x = sanitize_sample(sample);
        let a = self.smoothness;
        self.s1 = flush_denormal(self.s1 + a * (x - self.s1));
        self.s2 = flush_denormal(self.s2 + a * (self.s1 - self.s2));

        // Shift 3x3 patch left and insert newest column
        for row in 0..3 {
            self.patch[row][0] = self.patch[row][1];
            self.patch[row][1] = self.patch[row][2];
        }
        self.patch[0][2] = x;
        self.patch[1][2] = self.s1;
        self.patch[2][2] = self.s2;

        let (gx, gy) = Self::convolve_patch(&self.patch, self.operator);
        let mag = (gx * gx + gy * gy).sqrt();
        self.last_gx = flush_denormal(gx);
        self.last_gy = flush_denormal(gy);
        self.last_mag = flush_denormal(mag);
        self.last_angle = gy.atan2(gx);

        let strength = self.strength_smoother.process_sample();
        let mix = self.mix_smoother.process_sample();
        let center = self.patch[0][1];

        let wet = match self.mode {
            EdgeOutputMode::TransientEnhance => center + strength * (gx - gy),
            EdgeOutputMode::GradientX => gx * strength,
            EdgeOutputMode::GradientY => gy * strength,
            EdgeOutputMode::Magnitude => mag * strength,
        };

        flush_denormal(center + mix * (wet - center))
    }

    /// Process a stereo pair over a 3x3 `(time x spatial [L, M, R])` patch.
    ///
    /// `Gx` captures temporal transients; `Gy` captures stereo side energy gradients.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let l = sanitize_sample(left);
        let r = sanitize_sample(right);
        let m = 0.5 * (l + r);

        for row in 0..3 {
            self.stereo_patch[row][0] = self.stereo_patch[row][1];
            self.stereo_patch[row][1] = self.stereo_patch[row][2];
        }
        self.stereo_patch[0][2] = l;
        self.stereo_patch[1][2] = m;
        self.stereo_patch[2][2] = r;

        let (gx, gy) = Self::convolve_patch(&self.stereo_patch, self.operator);
        let mag = (gx * gx + gy * gy).sqrt();
        self.last_gx = flush_denormal(gx);
        self.last_gy = flush_denormal(gy);
        self.last_mag = flush_denormal(mag);
        self.last_angle = gy.atan2(gx);

        let strength = self.strength_smoother.process_sample();
        let mix = self.mix_smoother.process_sample();
        let center_l = self.stereo_patch[0][1];
        let center_r = self.stereo_patch[2][1];

        let (wet_l, wet_r) = match self.mode {
            EdgeOutputMode::TransientEnhance => (
                center_l + strength * (gx - gy),
                center_r + strength * (gx + gy),
            ),
            EdgeOutputMode::GradientX => (gx * strength, gx * strength),
            EdgeOutputMode::GradientY => (-gy * strength, gy * strength),
            EdgeOutputMode::Magnitude => (mag * strength, mag * strength),
        };

        (
            flush_denormal(center_l + mix * (wet_l - center_l)),
            flush_denormal(center_r + mix * (wet_r - center_r)),
        )
    }
}

impl Processor for SobelScharrFilter {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.tick(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_and_dc_produce_zero_gradients() {
        let mut f = SobelScharrFilter::new(48_000.0, GradientOperator::Scharr);
        for _ in 0..64 {
            assert_eq!(f.tick(0.0), 0.0);
        }
        for i in 0..128 {
            let y = f.tick(0.5);
            if i > 64 {
                assert!((y - 0.5).abs() < 1e-5, "DC altered at {i}: {y}");
                assert!(f.last_gradient_x().abs() < 1e-6);
                assert!(f.last_gradient_y().abs() < 1e-6);
                assert!(f.last_magnitude() < 1e-6);
            }
        }
    }

    #[test]
    fn detects_step_edge_and_scharr_differs_from_sobel() {
        let mut scharr = SobelScharrFilter::new(48_000.0, GradientOperator::Scharr);
        let mut sobel = SobelScharrFilter::new(48_000.0, GradientOperator::Sobel);
        scharr.set_mode(EdgeOutputMode::Magnitude);
        sobel.set_mode(EdgeOutputMode::Magnitude);

        let mut max_scharr = 0.0f32;
        let mut max_sobel = 0.0f32;
        for i in 0..32 {
            let x = if i >= 16 { 1.0 } else { 0.0 };
            max_scharr = max_scharr.max(scharr.tick(x));
            max_sobel = max_sobel.max(sobel.tick(x));
        }
        assert!(max_scharr > 0.25 && max_sobel > 0.25);
        assert!(
            (max_scharr - max_sobel).abs() > 1e-3,
            "Scharr and Sobel should yield distinct responses"
        );
    }

    #[test]
    fn magnitude_is_higher_for_high_frequency_than_low_frequency() {
        let mut lf = SobelScharrFilter::new(48_000.0, GradientOperator::Scharr);
        let mut hf = SobelScharrFilter::new(48_000.0, GradientOperator::Scharr);

        let mut lf_mag = 0.0f32;
        let mut hf_mag = 0.0f32;
        for i in 0..512 {
            let s_low = (std::f32::consts::TAU * 60.0 * i as f32 / 48_000.0).sin();
            let s_high = (std::f32::consts::TAU * 8_000.0 * i as f32 / 48_000.0).sin();
            let _ = lf.tick(s_low);
            let _ = hf.tick(s_high);
            if i >= 256 {
                lf_mag = lf_mag.max(lf.last_magnitude());
                hf_mag = hf_mag.max(hf.last_magnitude());
            }
        }
        assert!(
            hf_mag > lf_mag * 5.0,
            "HF magnitude should exceed LF: hf={hf_mag}, lf={lf_mag}"
        );
    }

    #[test]
    fn stereo_gy_is_zero_on_mono_and_nonzero_on_side_signal() {
        let mut f = SobelScharrFilter::new(48_000.0, GradientOperator::Sobel);
        for i in 0..32 {
            let s = (i as f32 * 0.2).sin();
            let _ = f.process_stereo(s, s);
            if i >= 4 {
                assert!(
                    f.last_gradient_y().abs() < 1e-6,
                    "mono had non-zero Gy: {}",
                    f.last_gradient_y()
                );
            }
        }

        f.reset();
        let mut max_gy = 0.0f32;
        for i in 0..32 {
            let s = (i as f32 * 0.2).sin();
            let _ = f.process_stereo(s, -s);
            max_gy = max_gy.max(f.last_gradient_y().abs());
        }
        assert!(max_gy > 0.2, "anti-phase stereo should trigger Gy: {max_gy}");
    }

    #[test]
    fn extreme_and_non_finite_inputs_stay_stable() {
        let mut f = SobelScharrFilter::new(f32::NAN, GradientOperator::Scharr);
        f.set_strength(f32::INFINITY);
        f.set_smoothness(f32::NAN);
        f.set_mix(f32::NEG_INFINITY);

        for i in 0..5_000 {
            let x = match i % 250 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => ((i as f32) * 0.23).sin(),
            };
            let y = f.tick(x);
            let (l, r) = f.process_stereo(x, -x);
            assert!(y.is_finite() && l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut f = SobelScharrFilter::new(48_000.0, GradientOperator::Scharr);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = f.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
