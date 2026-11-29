//! Savitzky-Golay Polynomial Regression Smoother & Differentiator.
//!
//! Originating in analytical chemistry and spectroscopy, a **Savitzky-Golay filter** fits
//! a local polynomial of degree `P` over a sliding window of `W` samples via least-squares
//! regression, evaluating the fitted polynomial (or its `D`-th derivative) at the window's
//! center point (`t = 0`).
//!
//! # Musical & Sonic Character
//! - **Linear-phase geometric smoothing**: Unlike IIR low-pass filters that smear phase and
//!   muddy transients, Savitzky-Golay preserves polynomial peaks, widths, and moments up to
//!   order `P` while stripping high-frequency micro-jitter.
//! - **Hyper-synthetic gloss**: Reshapes the waveform's micro-geometry into smooth parabolic
//!   or cubic arcs.
//! - **Derivative mode (`deriv_order = 1` or `2`)**: Extracts smooth, noise-rejected slope
//!   and curvature contours for transient shaping or FM/waveshaping excitation.
//!
//! Includes both [`SavitzkyGolay7Point`] (hard-coded fast 7-point quadratic/cubic FIR) and
//! [`SavitzkyGolayFilter`] (general zero-allocation analytical least-squares solver for any
//! odd window `5..=25`, polynomial order `2..=5`, and derivative order `0..=2`).

use crate::synthesis::utils::{ParameterSmoother, Processor};

/// Maximum odd window length supported by [`SavitzkyGolayFilter`].
pub const MAX_SG_WINDOW: usize = 25;

/// Maximum polynomial degree supported by [`SavitzkyGolayFilter`].
pub const MAX_SG_ORDER: usize = 5;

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

/// Fast, zero-allocation 7-point quadratic/cubic Savitzky-Golay smoother.
///
/// Evaluates the exact symmetric FIR kernel `[-2, 3, 6, 7, 6, 3, -2] / 21.0` with a
/// 3-sample group delay.
#[derive(Debug, Clone, Copy)]
pub struct SavitzkyGolay7Point {
    buffer: [f32; 7],
    write_idx: usize,
}

impl Default for SavitzkyGolay7Point {
    fn default() -> Self {
        Self::new()
    }
}

impl SavitzkyGolay7Point {
    /// Create a new 7-point Savitzky-Golay filter.
    pub fn new() -> Self {
        Self {
            buffer: [0.0; 7],
            write_idx: 0,
        }
    }

    /// Clear delay history.
    pub fn reset(&mut self) {
        self.buffer = [0.0; 7];
        self.write_idx = 0;
    }

    /// Algorithmic group delay in samples (`3`).
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        3
    }

    /// Process a single sample. Smooths out high-frequency micro-jitter
    /// without the phase-smearing profile of a traditional IIR low-pass.
    #[inline]
    pub fn tick(&mut self, sample: f32) -> f32 {
        self.buffer[self.write_idx] = sanitize_sample(sample);

        // Pre-computed normalized coefficients for a 7-point quadratic/cubic fit:
        // [-2, 3, 6, 7, 6, 3, -2] / 21
        // Evaluated at the center index (t = 0).
        let mut output = 0.0f32;
        output += self.buffer[(self.write_idx + 1) % 7] * -2.0;
        output += self.buffer[(self.write_idx + 2) % 7] * 3.0;
        output += self.buffer[(self.write_idx + 3) % 7] * 6.0;
        output += self.buffer[(self.write_idx + 4) % 7] * 7.0; // Center point
        output += self.buffer[(self.write_idx + 5) % 7] * 6.0;
        output += self.buffer[(self.write_idx + 6) % 7] * 3.0;
        output += self.buffer[self.write_idx] * -2.0;

        self.write_idx = (self.write_idx + 1) % 7;

        flush_denormal(output * (1.0 / 21.0))
    }
}

impl Processor for SavitzkyGolay7Point {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.tick(sample)
    }
}

/// General, zero-allocation Savitzky-Golay polynomial smoother and differentiator.
///
/// Solves the Vandermonde normal equations `(A^T A) c = e_d` in `f64` during
/// configuration and runs a pure stack-allocated FIR convolution on the audio thread.
#[derive(Debug, Clone, Copy)]
pub struct SavitzkyGolayFilter {
    buffer: [f32; MAX_SG_WINDOW],
    coeffs: [f32; MAX_SG_WINDOW],
    window_size: usize,
    poly_order: usize,
    deriv_order: usize,
    write_idx: usize,
    mix_smoother: ParameterSmoother,
}

impl Default for SavitzkyGolayFilter {
    fn default() -> Self {
        Self::new(7, 2)
    }
}

impl SavitzkyGolayFilter {
    /// Create a smoothing (`deriv_order = 0`) Savitzky-Golay filter.
    ///
    /// * `window_size`: Odd integer clamped to `5..=MAX_SG_WINDOW` (even values round up, or down at `MAX_SG_WINDOW`).
    /// * `poly_order`: Polynomial degree clamped to `2..=MAX_SG_ORDER` and `< window_size`.
    pub fn new(window_size: usize, poly_order: usize) -> Self {
        Self::with_derivative(window_size, poly_order, 0)
    }

    /// Create a Savitzky-Golay filter configured for smoothing (`0`), 1st derivative (`1`),
    /// or 2nd derivative (`2`).
    pub fn with_derivative(window_size: usize, poly_order: usize, deriv_order: usize) -> Self {
        let mut filter = Self {
            buffer: [0.0; MAX_SG_WINDOW],
            coeffs: [0.0; MAX_SG_WINDOW],
            window_size: 7,
            poly_order: 2,
            deriv_order: 0,
            write_idx: 0,
            mix_smoother: ParameterSmoother::new(48_000.0, 10.0, 1.0),
        };
        filter.set_config(window_size, poly_order, deriv_order);
        filter
    }

    /// Recompute filter coefficients for a new `(window_size, poly_order, deriv_order)`.
    pub fn set_config(&mut self, window_size: usize, poly_order: usize, deriv_order: usize) {
        let mut w = window_size.clamp(5, MAX_SG_WINDOW);
        if w % 2 == 0 {
            w = if w < MAX_SG_WINDOW { w + 1 } else { w - 1 };
        }
        let p = poly_order.clamp(2, MAX_SG_ORDER).min(w - 1);
        let d = deriv_order.min(2).min(p);

        self.window_size = w;
        self.poly_order = p;
        self.deriv_order = d;
        self.compute_coefficients();
    }

    /// Set dry/wet mix (`0.0..=1.0`), phase-aligned to the center tap.
    pub fn set_mix(&mut self, mix: f32) {
        self.mix_smoother.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear delay history and snap parameter smoothers.
    pub fn reset(&mut self) {
        self.mix_smoother.snap();
        self.buffer = [0.0; MAX_SG_WINDOW];
        self.write_idx = 0;
    }

    /// Algorithmic group delay in samples (`(window_size - 1) / 2`).
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        self.window_size / 2
    }

    /// Active odd window size.
    #[inline(always)]
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    /// Active polynomial order.
    #[inline(always)]
    pub fn poly_order(&self) -> usize {
        self.poly_order
    }

    /// Active derivative order (`0`, `1`, or `2`).
    #[inline(always)]
    pub fn deriv_order(&self) -> usize {
        self.deriv_order
    }

    /// Active FIR coefficients ordered from oldest (`t = -m`) to newest (`t = +m`).
    #[inline(always)]
    pub fn coefficients(&self) -> &[f32] {
        &self.coeffs[..self.window_size]
    }

    /// Compute exact least-squares Savitzky-Golay coefficients in `f64` via normal equations.
    fn compute_coefficients(&mut self) {
        const DIM: usize = MAX_SG_ORDER + 1;
        let w = self.window_size;
        let p = self.poly_order;
        let m = (w / 2) as isize;
        let cols = p + 1;

        // Build normal matrix G = A^T A (cols x cols)
        let mut mat = [[0.0f64; DIM]; DIM];
        for t in -m..=m {
            let tf = t as f64;
            let mut pow_i = 1.0f64;
            for i in 0..cols {
                let mut pow_j = 1.0f64;
                for j in 0..cols {
                    mat[i][j] += pow_i * pow_j;
                    pow_j *= tf;
                }
                pow_i *= tf;
            }
        }

        // Right-hand side: d! * e_d
        let mut rhs = [0.0f64; DIM];
        rhs[self.deriv_order] = match self.deriv_order {
            0 => 1.0,
            1 => 1.0,
            2 => 2.0,
            _ => 1.0,
        };

        // Gauss-Jordan elimination with partial pivoting on small stack matrix.
        for col in 0..cols {
            let mut pivot_row = col;
            let mut max_val = mat[col][col].abs();
            for row in (col + 1)..cols {
                let v = mat[row][col].abs();
                if v > max_val {
                    max_val = v;
                    pivot_row = row;
                }
            }
            if pivot_row != col {
                mat.swap(col, pivot_row);
                rhs.swap(col, pivot_row);
            }

            let pivot = mat[col][col];
            if pivot.abs() < 1e-18 {
                continue;
            }
            let inv_pivot = 1.0 / pivot;
            for j in col..cols {
                mat[col][j] *= inv_pivot;
            }
            rhs[col] *= inv_pivot;

            for row in 0..cols {
                if row == col {
                    continue;
                }
                let factor = mat[row][col];
                if factor != 0.0 {
                    for j in col..cols {
                        mat[row][j] -= factor * mat[col][j];
                    }
                    rhs[row] -= factor * rhs[col];
                }
            }
        }

        self.coeffs = [0.0; MAX_SG_WINDOW];
        for (k, t) in (-m..=m).enumerate() {
            let tf = t as f64;
            let mut pow = 1.0f64;
            let mut c = 0.0f64;
            for j in 0..cols {
                c += rhs[j] * pow;
                pow *= tf;
            }
            self.coeffs[k] = c as f32;
        }
    }

    /// Process a single audio sample through the Savitzky-Golay FIR kernel.
    #[inline]
    pub fn tick(&mut self, sample: f32) -> f32 {
        let x = sanitize_sample(sample);
        let w = self.window_size;
        self.buffer[self.write_idx] = x;

        let center_idx = (self.write_idx + 1 + w / 2) % w;
        let center_val = self.buffer[center_idx];

        let mut acc = 0.0f32;
        for k in 0..w {
            let idx = (self.write_idx + 1 + k) % w;
            acc += self.buffer[idx] * self.coeffs[k];
        }

        self.write_idx = (self.write_idx + 1) % w;
        let mix = self.mix_smoother.process_sample();
        flush_denormal(center_val + mix * (acc - center_val))
    }
}

impl Processor for SavitzkyGolayFilter {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.tick(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seven_point_matches_general_quadratic_filter() {
        let mut fast = SavitzkyGolay7Point::new();
        let mut gen = SavitzkyGolayFilter::new(7, 2);

        let expected = [-2.0 / 21.0, 3.0 / 21.0, 6.0 / 21.0, 7.0 / 21.0, 6.0 / 21.0, 3.0 / 21.0, -2.0 / 21.0];
        for (k, (&c, &e)) in gen.coefficients().iter().zip(&expected).enumerate() {
            assert!((c - e).abs() < 1e-6, "coeff {k}: {c} != {e}");
        }

        for i in 0..256 {
            let x = (i as f32 * 0.19).sin() + 0.3 * (i as f32 * 0.71).cos();
            let y1 = fast.tick(x);
            let y2 = gen.tick(x);
            assert!((y1 - y2).abs() < 1e-5, "mismatch at {i}: {y1} vs {y2}");
        }
    }

    #[test]
    fn preserves_cubic_polynomial_exactly() {
        let mut sg = SavitzkyGolayFilter::new(11, 3);
        let lat = sg.latency_samples();

        let poly = |n: f32| 0.0001 * n * n * n - 0.002 * n * n + 0.03 * n - 0.25;
        for i in 0..40 {
            let y = sg.tick(poly(i as f32));
            if i >= 11 {
                let target = poly((i - lat) as f32);
                assert!(
                    (y - target).abs() < 1e-4,
                    "cubic polynomial altered at {i}: {y} vs {target}"
                );
            }
        }
    }

    #[test]
    fn computes_exact_first_and_second_derivatives() {
        let mut d1 = SavitzkyGolayFilter::with_derivative(9, 2, 1);
        for i in 0..30 {
            let y = d1.tick(0.25 * i as f32 + 1.0);
            if i >= 9 {
                assert!((y - 0.25).abs() < 1e-4, "1st deriv at {i}: {y}");
            }
        }

        let mut d2 = SavitzkyGolayFilter::with_derivative(9, 2, 2);
        for i in 0..30 {
            let n = i as f32;
            // f(n) = 0.05 * n^2 => f''(n) = 0.10
            let y = d2.tick(0.05 * n * n - 0.3 * n + 0.2);
            if i >= 9 {
                assert!((y - 0.10).abs() < 1e-4, "2nd deriv at {i}: {y}");
            }
        }
    }

    #[test]
    fn attenuates_nyquist_alternation_and_preserves_dc() {
        let mut sg = SavitzkyGolayFilter::new(9, 2);
        for _ in 0..32 {
            assert_eq!(sg.tick(0.0), 0.0);
        }
        for i in 0..32 {
            let y = sg.tick(0.8);
            if i >= 9 {
                assert!((y - 0.8).abs() < 1e-5);
            }
        }

        sg.reset();
        let mut peak = 0.0f32;
        for i in 0..64 {
            let nyq = if i % 2 == 0 { 1.0 } else { -1.0 };
            let y = sg.tick(nyq);
            if i >= 16 {
                peak = peak.max(y.abs());
            }
        }
        assert!(peak < 0.35, "Nyquist alternation not attenuated: {peak}");
    }

    #[test]
    fn clamps_invalid_configs_and_handles_non_finite_inputs() {
        let mut sg = SavitzkyGolayFilter::with_derivative(2, 99, 10);
        assert_eq!(sg.window_size(), 5);
        assert_eq!(sg.poly_order(), 4);
        assert_eq!(sg.deriv_order(), 2);

        sg.set_config(24, 3, 0);
        assert_eq!(sg.window_size(), 25);
        sg.set_mix(f32::NAN);

        for i in 0..5_000 {
            let x = match i % 300 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => ((i as f32) * 0.37).sin(),
            };
            let y = sg.tick(x);
            assert!(y.is_finite(), "non-finite output at {i}: {y}");
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut sg = SavitzkyGolayFilter::new(9, 3);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            assert!(sg.tick(x).is_finite());
        }
    }
}
