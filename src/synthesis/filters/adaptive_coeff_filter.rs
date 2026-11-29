//! Real-time adaptive coefficient FIR filter (LMS, NLMS, Leaky-NLMS, Sign-Error, and RLS).
//!
//! # Technical & Musical Behavior
//!
//! Continuously adapts an FIR filter's tap weights `w[0..N]` in real time to minimize
//! the instantaneous error `e[n] = d[n] - y[n]`, where `y[n] = sum(w[i] * x[n - i])`:
//!
//! - **Reference-driven mode (`process_pair(primary_d, reference_x)`)**: Performs
//!   real-time system identification, acoustic echo cancellation, or adaptive noise
//!   cancellation.
//! - **Single-channel ALE mode (`Processor::process_sample(input)`)**: Uses an internal
//!   decorrelation delay (`ale_delay_samples`) so `x[n] = d[n - delay]`, acting as an
//!   Adaptive Line Enhancer (extracting pitched/harmonic content in `Filtered` mode or
//!   whitening/de-resonating in `Error` mode).
//!
//! All tap weights, circular history buffers, and RLS inverse-correlation matrices
//! (`<= MAX_RLS_TAPS`) are pre-allocated at construction for zero-allocation audio processing.

use crate::synthesis::utils::{ParameterSmoother, Processor};

/// Default number of adaptive FIR taps.
pub const DEFAULT_ADAPTIVE_TAPS: usize = 32;
/// Maximum supported FIR taps for LMS/NLMS algorithms.
pub const MAX_ADAPTIVE_TAPS: usize = 256;
/// Maximum supported FIR taps for RLS (`O(N^2)` per sample, bounded for RT safety).
pub const MAX_RLS_TAPS: usize = 32;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

#[inline(always)]
fn sanitize_f64(value: f64, fallback: f64, lo: f64, hi: f64) -> f64 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

#[inline(always)]
fn sanitize_sample(x: f32) -> f64 {
    if x.is_finite() {
        x as f64
    } else {
        0.0
    }
}

#[inline(always)]
fn flush_denormal_f64(x: f64) -> f64 {
    if x.abs() < 1e-24 {
        0.0
    } else {
        x
    }
}

/// Adaptation algorithm for [`AdaptiveCoeffFilter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AdaptiveAlgorithm {
    /// Standard Least Mean Squares.
    Lms,
    /// Normalized LMS (step size normalized by instantaneous input energy).
    #[default]
    Nlms,
    /// Leaky NLMS (weight decay prevents coefficient drift in silent/null spaces).
    LeakyNlms,
    /// Sign-Error NLMS (robust to impulsive outliers).
    SignErrorNlms,
    /// Exponentially weighted Recursive Least Squares (fastest convergence).
    Rls,
}

/// Output selection for [`AdaptiveCoeffFilter`] when used via [`Processor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AdaptiveOutputMode {
    /// Output the adaptive FIR prediction `y[n]` (ALE tonal extractor).
    #[default]
    Filtered,
    /// Output the residual error `e[n] = d[n] - y[n]` (de-resonator / ANC residual).
    Error,
    /// Crossfaded blend `(1 - blend) * d[n] + blend * y[n]`.
    Blend,
}

/// Output pair returned by [`AdaptiveCoeffFilter::process_pair`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AdaptiveFrame {
    /// Adaptive FIR filter output `y[n]`.
    pub output: f32,
    /// Prediction/cancellation error `e[n] = primary_d - y[n]`.
    pub error: f32,
}

/// Real-time, zero-allocation adaptive FIR coefficient filter.
#[derive(Debug, Clone)]
pub struct AdaptiveCoeffFilter {
    taps: usize,
    rls_taps: usize,
    algorithm: AdaptiveAlgorithm,
    output_mode: AdaptiveOutputMode,

    step_size: f64,
    leakage: f64,
    epsilon: f64,
    forgetting_factor: f64,
    max_weight: f64,
    blend_smoother: ParameterSmoother,
    freeze: bool,

    // Pre-allocated FIR weights and circular input history
    weights: Vec<f64>,
    x_ring: Vec<f64>,
    x_write: usize,

    // Pre-allocated ALE decorrelation delay ring
    ale_ring: Vec<f64>,
    ale_write: usize,
    ale_delay_samples: usize,

    // Pre-allocated RLS state (sized to rls_taps <= MAX_RLS_TAPS)
    p_matrix: Vec<f64>,
    px_scratch: Vec<f64>,
    k_gain: Vec<f64>,

    mse_est: f64,
}

impl Default for AdaptiveCoeffFilter {
    fn default() -> Self {
        Self::new(DEFAULT_ADAPTIVE_TAPS)
    }
}

impl AdaptiveCoeffFilter {
    /// Create a new [`AdaptiveCoeffFilter`] with `taps` (`1..=MAX_ADAPTIVE_TAPS`).
    pub fn new(taps: usize) -> Self {
        let t = taps.clamp(1, MAX_ADAPTIVE_TAPS);
        let rls_t = t.min(MAX_RLS_TAPS);
        let ale_cap = 256;

        let mut p_matrix = vec![0.0; rls_t * rls_t];
        for i in 0..rls_t {
            p_matrix[i * rls_t + i] = 10.0;
        }

        Self {
            taps: t,
            rls_taps: rls_t,
            algorithm: AdaptiveAlgorithm::Nlms,
            output_mode: AdaptiveOutputMode::Filtered,
            step_size: 0.25,
            leakage: 0.001,
            epsilon: 1e-4,
            forgetting_factor: 0.995,
            max_weight: 8.0,
            blend_smoother: ParameterSmoother::new(48_000.0, 10.0, 1.0),
            freeze: false,
            weights: vec![0.0; t],
            x_ring: vec![0.0; t],
            x_write: 0,
            ale_ring: vec![0.0; ale_cap],
            ale_write: 0,
            ale_delay_samples: 16,
            p_matrix,
            px_scratch: vec![0.0; rls_t],
            k_gain: vec![0.0; rls_t],
            mse_est: 0.0,
        }
    }

    /// Number of active FIR taps.
    pub fn taps(&self) -> usize {
        self.taps
    }

    /// Select adaptation algorithm (`Lms`, `Nlms`, `LeakyNlms`, `SignErrorNlms`, `Rls`).
    pub fn set_algorithm(&mut self, algorithm: AdaptiveAlgorithm) {
        self.algorithm = algorithm;
    }

    /// Select output mode for [`Processor::process_sample`].
    pub fn set_output_mode(&mut self, mode: AdaptiveOutputMode) {
        self.output_mode = mode;
    }

    /// Set adaptation step size `mu` (`0.0001..=1.5`).
    pub fn set_step_size(&mut self, mu: f32) {
        self.step_size = sanitize_f64(mu as f64, 0.25, 0.0001, 1.5);
    }

    /// Set leaky-NLMS weight decay factor (`0.0..=0.1`).
    pub fn set_leakage(&mut self, leakage: f32) {
        self.leakage = sanitize_f64(leakage as f64, 0.001, 0.0, 0.1);
    }

    /// Set NLMS regularization epsilon (`1e-7..=1.0`).
    pub fn set_epsilon(&mut self, eps: f32) {
        self.epsilon = sanitize_f64(eps as f64, 1e-4, 1e-7, 1.0);
    }

    /// Set RLS exponential forgetting factor `lambda` (`0.9..=0.9999`).
    pub fn set_forgetting_factor(&mut self, lambda: f32) {
        self.forgetting_factor = sanitize_f64(lambda as f64, 0.995, 0.9, 0.9999);
    }

    /// Set maximum absolute tap weight clamp (`0.25..=32.0`).
    pub fn set_max_weight(&mut self, max_w: f32) {
        self.max_weight = sanitize_f64(max_w as f64, 8.0, 0.25, 32.0);
    }

    /// Set ALE decorrelation delay in samples (`1..=255`).
    pub fn set_ale_delay_samples(&mut self, delay: usize) {
        self.ale_delay_samples = delay.clamp(1, self.ale_ring.len() - 1);
    }

    /// Set blend ratio (`0.0..=1.0`) for [`AdaptiveOutputMode::Blend`].
    pub fn set_blend(&mut self, blend: f32) {
        self.blend_smoother
            .set_target(sanitize(blend, 1.0, 0.0, 1.0));
    }

    /// Freeze or unfreeze tap weight adaptation.
    pub fn set_freeze(&mut self, freeze: bool) {
        self.freeze = freeze;
    }

    /// Read-only slice of current FIR tap weights.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Smoothed mean-squared error estimate.
    pub fn mse_estimate(&self) -> f32 {
        self.mse_est as f32
    }

    /// Zero all tap weights and re-initialize the RLS covariance matrix.
    pub fn reset_weights(&mut self) {
        self.weights.fill(0.0);
        self.p_matrix.fill(0.0);
        for i in 0..self.rls_taps {
            self.p_matrix[i * self.rls_taps + i] = 10.0;
        }
        self.mse_est = 0.0;
    }

    /// Clear all delay lines, weights, and RLS state.
    pub fn reset(&mut self) {
        self.blend_smoother.snap();
        self.x_ring.fill(0.0);
        self.x_write = 0;
        self.ale_ring.fill(0.0);
        self.ale_write = 0;
        self.reset_weights();
    }

    #[inline(always)]
    fn x_at(&self, lag: usize) -> f64 {
        let idx = (self.x_write + self.taps - lag) % self.taps;
        self.x_ring[idx]
    }

    /// Process one primary/reference sample pair and adapt filter weights.
    #[inline]
    pub fn process_pair(&mut self, primary_d: f32, reference_x: f32) -> AdaptiveFrame {
        let d = sanitize_sample(primary_d);
        let x = sanitize_sample(reference_x);

        // Push x into circular history
        self.x_write = (self.x_write + 1) % self.taps;
        self.x_ring[self.x_write] = x;

        let active_n = if self.algorithm == AdaptiveAlgorithm::Rls {
            self.rls_taps
        } else {
            self.taps
        };

        // Compute FIR prediction y[n] = sum(w[i] * x[n - i]) and ||x||^2
        let mut y = 0.0f64;
        let mut energy = 0.0f64;
        for i in 0..active_n {
            let xi = self.x_at(i);
            y += self.weights[i] * xi;
            energy += xi * xi;
        }

        let err = d - y;
        self.mse_est = flush_denormal_f64(0.99 * self.mse_est + 0.01 * err * err);

        if !self.freeze {
            let max_w = self.max_weight;
            match self.algorithm {
                AdaptiveAlgorithm::Lms => {
                    let g = self.step_size * err;
                    for i in 0..active_n {
                        let w = self.weights[i] + g * self.x_at(i);
                        self.weights[i] = flush_denormal_f64(w.clamp(-max_w, max_w));
                    }
                }
                AdaptiveAlgorithm::Nlms => {
                    let g = self.step_size * err / (energy + self.epsilon);
                    for i in 0..active_n {
                        let w = self.weights[i] + g * self.x_at(i);
                        self.weights[i] = flush_denormal_f64(w.clamp(-max_w, max_w));
                    }
                }
                AdaptiveAlgorithm::LeakyNlms => {
                    let decay = 1.0 - self.step_size * self.leakage;
                    let g = self.step_size * err / (energy + self.epsilon);
                    for i in 0..active_n {
                        let w = decay * self.weights[i] + g * self.x_at(i);
                        self.weights[i] = flush_denormal_f64(w.clamp(-max_w, max_w));
                    }
                }
                AdaptiveAlgorithm::SignErrorNlms => {
                    let sgn = if err > 0.0 {
                        1.0
                    } else if err < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    let g = self.step_size * sgn / (energy + self.epsilon);
                    for i in 0..active_n {
                        let w = self.weights[i] + g * self.x_at(i);
                        self.weights[i] = flush_denormal_f64(w.clamp(-max_w, max_w));
                    }
                }
                AdaptiveAlgorithm::Rls => {
                    let n = self.rls_taps;
                    let lam = self.forgetting_factor;
                    let inv_lam = 1.0 / lam;

                    // px = P * x
                    let mut x_px = 0.0f64;
                    for r in 0..n {
                        let mut acc = 0.0f64;
                        let row = r * n;
                        for c in 0..n {
                            acc += self.p_matrix[row + c] * self.x_at(c);
                        }
                        self.px_scratch[r] = acc;
                        x_px += self.x_at(r) * acc;
                    }

                    let denom = (lam + x_px + 1e-8).max(1e-8);
                    let inv_denom = 1.0 / denom;
                    for r in 0..n {
                        self.k_gain[r] = self.px_scratch[r] * inv_denom;
                        let w = self.weights[r] + self.k_gain[r] * err;
                        self.weights[r] = flush_denormal_f64(w.clamp(-max_w, max_w));
                    }

                    // P = (P - k * px^T) / lambda, with diagonal floor for numerical PD stability
                    for r in 0..n {
                        let row = r * n;
                        let kr = self.k_gain[r];
                        for c in 0..n {
                            let val = (self.p_matrix[row + c] - kr * self.px_scratch[c]) * inv_lam;
                            self.p_matrix[row + c] = val.clamp(-1e4, 1e4);
                        }
                        let diag = self.p_matrix[row + r];
                        if diag < 1e-6 || !diag.is_finite() {
                            self.p_matrix[row + r] = 1e-3;
                        }
                    }
                }
            }
        }

        AdaptiveFrame {
            output: y as f32,
            error: err as f32,
        }
    }
}

/// Single-channel Adaptive Line Enhancer (ALE) using internal decorrelation delay.
impl Processor for AdaptiveCoeffFilter {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let d = sanitize_sample(sample);
        let ale_len = self.ale_ring.len();
        self.ale_ring[self.ale_write] = d;
        let read_idx = (self.ale_write + ale_len - self.ale_delay_samples) % ale_len;
        let ref_x = self.ale_ring[read_idx] as f32;
        self.ale_write = (self.ale_write + 1) % ale_len;

        let blend = self.blend_smoother.process_sample();
        let frame = self.process_pair(sample, ref_x);
        match self.output_mode {
            AdaptiveOutputMode::Filtered => frame.output,
            AdaptiveOutputMode::Error => frame.error,
            AdaptiveOutputMode::Blend => {
                let s = if sample.is_finite() { sample } else { 0.0 };
                s * (1.0 - blend) + frame.output * blend
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|s| s * s).sum::<f32>() / buf.len().max(1) as f32).sqrt()
    }

    #[test]
    fn silence_in_produces_silence_out() {
        let mut f = AdaptiveCoeffFilter::new(16);
        for _ in 0..256 {
            let frame = f.process_pair(0.0, 0.0);
            assert_eq!(frame.output, 0.0);
            assert_eq!(frame.error, 0.0);
        }
    }

    #[test]
    fn nlms_and_rls_identify_unknown_fir_plant() {
        let plant = [0.5f32, -0.3, 0.25, 0.15, -0.1, 0.08, -0.05, 0.02];

        for algo in [AdaptiveAlgorithm::Nlms, AdaptiveAlgorithm::Rls] {
            let mut flt = AdaptiveCoeffFilter::new(8);
            flt.set_algorithm(algo);
            flt.set_step_size(0.45);

            let mut rng: u64 = 0x1357_2468_ACE0_BDF1;
            let mut x_hist = [0.0f32; 8];
            let mut early_err = Vec::new();
            let mut late_err = Vec::new();

            for i in 0..3000 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let x = ((rng as f32) / (u64::MAX as f32)) * 2.0 - 1.0;

                for k in (1..8).rev() {
                    x_hist[k] = x_hist[k - 1];
                }
                x_hist[0] = x;

                let d: f32 = plant.iter().zip(&x_hist).map(|(a, b)| a * b).sum();
                let res = flt.process_pair(d, x);
                if (50..300).contains(&i) {
                    early_err.push(res.error);
                } else if i >= 2500 {
                    late_err.push(res.error);
                }
            }

            assert!(
                rms(&late_err) < rms(&early_err) * 0.05,
                "{:?} failed to converge: early={}, late={}",
                algo,
                rms(&early_err),
                rms(&late_err)
            );
            for (k, &target_w) in plant.iter().enumerate() {
                assert!(
                    (flt.weights()[k] as f32 - target_w).abs() < 0.02,
                    "{:?} weight[{k}]={}, expected {target_w}",
                    algo,
                    flt.weights()[k]
                );
            }
        }
    }

    #[test]
    fn ale_extracts_periodic_tone_from_noise() {
        let mut ale = AdaptiveCoeffFilter::new(32);
        ale.set_algorithm(AdaptiveAlgorithm::Nlms);
        ale.set_output_mode(AdaptiveOutputMode::Filtered);
        ale.set_ale_delay_samples(12);
        ale.set_step_size(0.2);

        let mut rng: u64 = 0xCAFE_1234_5678_90AB;
        let mut clean_tone = Vec::new();
        let mut filtered = Vec::new();
        for i in 0..4000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let noise = (((rng as f32) / (u64::MAX as f32)) * 2.0 - 1.0) * 0.25;
            let tone = (TAU * 1000.0 * (i as f32) / 48_000.0).sin() * 0.8;
            let y = ale.process_sample(tone + noise);
            if i >= 3000 {
                clean_tone.push(tone);
                filtered.push(y);
            }
        }
        let corr: f32 = clean_tone
            .iter()
            .zip(&filtered)
            .map(|(a, b)| a * b)
            .sum::<f32>()
            / (clean_tone.len() as f32);
        assert!(corr > 0.15, "ALE failed to correlate with tone: {corr}");
    }

    #[test]
    fn freeze_locks_weights_unchanged() {
        let mut flt = AdaptiveCoeffFilter::new(8);
        flt.process_pair(0.8, 0.5);
        let snapshot = flt.weights().to_vec();

        flt.set_freeze(true);
        for i in 0..100 {
            flt.process_pair((i as f32 * 0.1).sin(), 0.7);
        }
        assert_eq!(flt.weights(), snapshot.as_slice());
    }

    #[test]
    fn handles_nan_extreme_params_and_random_inputs() {
        let mut rng: u64 = 0xABCD_EF01_2345_6789;
        for algo in [
            AdaptiveAlgorithm::Lms,
            AdaptiveAlgorithm::Nlms,
            AdaptiveAlgorithm::LeakyNlms,
            AdaptiveAlgorithm::SignErrorNlms,
            AdaptiveAlgorithm::Rls,
        ] {
            let mut flt = AdaptiveCoeffFilter::new(16);
            flt.set_algorithm(algo);
            flt.set_step_size(f32::NAN);
            flt.set_forgetting_factor(f32::INFINITY);
            flt.set_epsilon(f32::NEG_INFINITY);

            for i in 0..1024 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let d = if i % 53 == 0 {
                    f32::NAN
                } else {
                    ((rng as f32) / (u64::MAX as f32)) * 2.0 - 1.0
                };
                let x = if i % 71 == 0 { f32::INFINITY } else { d * 0.7 };
                let res = flt.process_pair(d, x);
                assert!(res.output.is_finite() && res.error.is_finite());
            }
        }
    }
}
