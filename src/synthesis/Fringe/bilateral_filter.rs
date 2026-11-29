//! Edge-Preserving Bilateral Audio Filter.
//!
//! Originating in computer vision for edge-preserving image smoothing, a bilateral filter
//! weights neighboring samples by *both* their temporal distance (`sigma_domain`) and their
//! amplitude similarity (`sigma_range`).
//!
//! # Musical & Sonic Character
//! - **Sharp transients ("edges")** have large amplitude jumps relative to their neighbors,
//!   so range weights collapse and the transient passes through intact.
//! - **Sustained tonal bodies & micro-jitter** have small sample-to-sample amplitude variation,
//!   so both domain and range weights stay high and the sustained region is smoothly dissolved.
//! - **Detail / Transient Enhance modes** extract or boost the edge residual (`center - smooth`),
//!   acting as a zero-pumping, non-linear transient designer.
//!
//! All buffers and domain weights are stack-allocated via `const WINDOW_SIZE: usize` with
//! zero heap allocations.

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

/// Output operating mode for [`BilateralAudioFilter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BilateralMode {
    /// Edge-preserving smoothed signal.
    #[default]
    Smooth,
    /// Extracted transient / edge detail (`center - smooth`).
    Detail,
    /// Transient-enhanced signal (`center + enhance_amount * (center - smooth)`).
    TransientEnhance,
}

/// Real-time, zero-allocation edge-preserving bilateral audio filter.
#[derive(Debug, Clone, Copy)]
pub struct BilateralAudioFilter<const WINDOW_SIZE: usize = 7> {
    buffer: [f32; WINDOW_SIZE],
    domain_weights: [f32; WINDOW_SIZE],
    write_idx: usize,
    sigma_domain: f32,
    sigma_range: f32,
    inv_two_sigma_range_sq: f32,
    mode: BilateralMode,
    enhance_smoother: ParameterSmoother,
    mix_smoother: ParameterSmoother,
}

impl<const WINDOW_SIZE: usize> Default for BilateralAudioFilter<WINDOW_SIZE> {
    fn default() -> Self {
        Self::new(2.0, 0.15)
    }
}

impl<const WINDOW_SIZE: usize> BilateralAudioFilter<WINDOW_SIZE> {
    /// Create a new bilateral audio filter with odd `WINDOW_SIZE`.
    ///
    /// * `sigma_domain`: Temporal Gaussian spread in samples (`0.05..=1000.0`).
    /// * `sigma_range`: Amplitude similarity threshold (`1e-5..=100.0`). Smaller values preserve
    ///   smaller transients/edges; larger values approach a linear Gaussian smoother.
    pub fn new(sigma_domain: f32, sigma_range: f32) -> Self {
        assert!(
            WINDOW_SIZE >= 1 && WINDOW_SIZE % 2 == 1,
            "Window size must be an odd number >= 1."
        );

        let mut filter = Self {
            buffer: [0.0; WINDOW_SIZE],
            domain_weights: [0.0; WINDOW_SIZE],
            write_idx: 0,
            sigma_domain: 2.0,
            sigma_range: 0.15,
            inv_two_sigma_range_sq: -0.5 / (0.15 * 0.15),
            mode: BilateralMode::Smooth,
            enhance_smoother: ParameterSmoother::new(48_000.0, 10.0, 1.0),
            mix_smoother: ParameterSmoother::new(48_000.0, 10.0, 1.0),
        };
        filter.set_sigma_domain(sigma_domain);
        filter.set_sigma_range(sigma_range);
        filter
    }

    /// Update temporal Gaussian spread (`0.05..=1000.0`) and recompute domain weights.
    pub fn set_sigma_domain(&mut self, sigma_domain: f32) {
        let sd = sanitize(sigma_domain, 2.0, 0.05, 1000.0);
        self.sigma_domain = sd;
        let inv = -0.5 / (sd * sd);
        let center_offset = (WINDOW_SIZE / 2) as f32;
        for i in 0..WINDOW_SIZE {
            let d = i as f32 - center_offset;
            let arg = d * d * inv;
            self.domain_weights[i] = if arg < -80.0 { 0.0 } else { arg.exp() };
        }
    }

    /// Update amplitude similarity spread (`1e-5..=100.0`).
    pub fn set_sigma_range(&mut self, sigma_range: f32) {
        let sr = sanitize(sigma_range, 0.15, 1e-5, 100.0);
        self.sigma_range = sr;
        self.inv_two_sigma_range_sq = -0.5 / (sr * sr);
    }

    /// Select output mode ([`BilateralMode`]).
    pub fn set_mode(&mut self, mode: BilateralMode) {
        self.mode = mode;
    }

    /// Set transient enhancement factor (`0.0..=8.0`, default `1.0`) for
    /// [`BilateralMode::TransientEnhance`].
    pub fn set_enhance_amount(&mut self, amount: f32) {
        self.enhance_smoother
            .set_target(sanitize(amount, 1.0, 0.0, 8.0));
    }

    /// Set dry/wet mix (`0.0..=1.0`), phase-aligned to the center tap.
    pub fn set_mix(&mut self, mix: f32) {
        self.mix_smoother.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear delay line history and snap parameter smoothers.
    pub fn reset(&mut self) {
        self.enhance_smoother.snap();
        self.mix_smoother.snap();
        self.buffer = [0.0; WINDOW_SIZE];
        self.write_idx = 0;
    }

    /// Algorithmic group delay in samples (`WINDOW_SIZE / 2`).
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        WINDOW_SIZE / 2
    }

    /// Configured temporal spread `sigma_domain`.
    #[inline(always)]
    pub fn sigma_domain(&self) -> f32 {
        self.sigma_domain
    }

    /// Configured amplitude spread `sigma_range`.
    #[inline(always)]
    pub fn sigma_range(&self) -> f32 {
        self.sigma_range
    }

    /// Active output mode.
    #[inline(always)]
    pub fn mode(&self) -> BilateralMode {
        self.mode
    }

    /// Process a single audio sample through the bilateral window.
    #[inline]
    pub fn tick(&mut self, sample: f32) -> f32 {
        let x = sanitize_sample(sample);
        self.buffer[self.write_idx] = x;

        let center_offset = WINDOW_SIZE / 2;
        let center_idx = (self.write_idx + WINDOW_SIZE - center_offset) % WINDOW_SIZE;
        let center_val = self.buffer[center_idx];

        let mut filtered_val = 0.0f32;
        let mut total_weight = 0.0f32;

        for i in 0..WINDOW_SIZE {
            let buf_idx = (self.write_idx + WINDOW_SIZE - i) % WINDOW_SIZE;
            let current_val = self.buffer[buf_idx];

            let diff = current_val - center_val;
            let arg = diff * diff * self.inv_two_sigma_range_sq;
            let weight_range = if arg < -80.0 { 0.0 } else { arg.exp() };

            let weight = self.domain_weights[i] * weight_range;
            filtered_val += current_val * weight;
            total_weight += weight;
        }

        self.write_idx = (self.write_idx + 1) % WINDOW_SIZE;

        let smooth = if total_weight > 1e-30 {
            filtered_val / total_weight
        } else {
            center_val
        };

        let enhance_amount = self.enhance_smoother.process_sample();
        let mix = self.mix_smoother.process_sample();

        let wet = match self.mode {
            BilateralMode::Smooth => smooth,
            BilateralMode::Detail => center_val - smooth,
            BilateralMode::TransientEnhance => {
                center_val + enhance_amount * (center_val - smooth)
            }
        };

        flush_denormal(center_val + mix * (wet - center_val))
    }
}

impl<const WINDOW_SIZE: usize> Processor for BilateralAudioFilter<WINDOW_SIZE> {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.tick(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_and_dc_are_preserved() {
        let mut bf = BilateralAudioFilter::<7>::new(2.0, 0.1);
        for _ in 0..32 {
            assert_eq!(bf.tick(0.0), 0.0);
        }
        for i in 0..32 {
            let y = bf.tick(0.6);
            if i >= bf.latency_samples() + 4 {
                assert!((y - 0.6).abs() < 1e-6, "DC drifted at {i}: {y}");
            }
        }
    }

    #[test]
    fn narrow_sigma_range_preserves_step_edge_better_than_gaussian() {
        let mut edge_preserving = BilateralAudioFilter::<9>::new(3.0, 0.05);
        let mut linear_like = BilateralAudioFilter::<9>::new(3.0, 50.0);

        let mut out_edge = Vec::with_capacity(32);
        let mut out_lin = Vec::with_capacity(32);
        for i in 0..32 {
            let x = if i < 16 { 0.0 } else { 1.0 };
            out_edge.push(edge_preserving.tick(x));
            out_lin.push(linear_like.tick(x));
        }

        // Latency is 4 samples, so step occurs at output index 16 + 4 = 20.
        let before_edge = out_edge[19];
        let after_edge = out_edge[20];
        let before_lin = out_lin[19];
        let after_lin = out_lin[20];

        assert!(
            before_edge < 0.01 && after_edge > 0.99,
            "bilateral smeared step edge: before={before_edge}, after={after_edge}"
        );
        assert!(
            before_lin > 0.1 && after_lin < 0.9,
            "wide-range should smear like Gaussian: before={before_lin}, after={after_lin}"
        );
    }

    #[test]
    fn smooths_small_jitter_while_preserving_large_transient() {
        let mut bf = BilateralAudioFilter::<7>::new(2.0, 0.08);
        let mut out = Vec::with_capacity(40);
        for i in 0..40 {
            let x = if i == 20 {
                0.9
            } else if i % 2 == 0 {
                0.02
            } else {
                -0.02
            };
            out.push(bf.tick(x));
        }

        // Transient at i=20 appears at 20 + 3 = 23.
        assert!(
            out[23] > 0.85,
            "large transient was attenuated: {}",
            out[23]
        );
        // Small alternating jitter away from the spike is attenuated.
        assert!(
            out[12].abs() < 0.012,
            "small jitter was not smoothed: {}",
            out[12]
        );
    }

    #[test]
    fn detail_and_transient_enhance_modes_work() {
        let mut detail = BilateralAudioFilter::<7>::new(2.0, 1.0);
        detail.set_mode(BilateralMode::Detail);

        let mut enhance = BilateralAudioFilter::<7>::new(2.0, 1.0);
        enhance.set_mode(BilateralMode::TransientEnhance);
        enhance.set_enhance_amount(1.5);

        let mut max_detail = 0.0f32;
        let mut max_enhance = 0.0f32;
        for i in 0..32 {
            let x = if i == 16 { 0.8 } else { 0.0 };
            max_detail = max_detail.max(detail.tick(x));
            max_enhance = max_enhance.max(enhance.tick(x));
        }
        assert!(max_detail > 0.4, "detail mode missed transient: {max_detail}");
        assert!(
            max_enhance > 0.8,
            "transient enhance did not boost above input: {max_enhance}"
        );
    }

    #[test]
    fn various_odd_window_sizes_work() {
        let mut b1 = BilateralAudioFilter::<1>::new(1.0, 0.1);
        assert!((b1.tick(0.42) - 0.42).abs() < 1e-6);

        let mut b3 = BilateralAudioFilter::<3>::new(1.0, 0.1);
        let mut b15 = BilateralAudioFilter::<15>::new(4.0, 0.2);
        for i in 0..64 {
            let x = (i as f32 * 0.1).sin();
            assert!(b3.tick(x).is_finite());
            assert!(b15.tick(x).is_finite());
        }
    }

    #[test]
    fn smooth_mode_respects_convex_hull_and_handles_non_finite_inputs() {
        let mut bf = BilateralAudioFilter::<7>::new(f32::NAN, f32::INFINITY);
        bf.set_sigma_domain(0.0);
        bf.set_sigma_range(1e-9);
        bf.set_mix(f32::NAN);

        let mut state = 0x1234_5678_9abc_def0_u64;
        for i in 0..10_000 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let u = ((state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 / 16_777_216.0)
                * 2.0
                - 1.0;
            let x = match i % 400 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => u,
            };
            let y = bf.tick(x);
            assert!(y.is_finite(), "non-finite output at {i}: {y}");
            assert!(
                (-1.0001..=1.0001).contains(&y),
                "convex hull violated at {i}: {y}"
            );
        }

        bf.reset();
        assert_eq!(bf.tick(0.0), 0.0);
    }
}
