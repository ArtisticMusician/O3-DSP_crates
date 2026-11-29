//! Chebyshev polynomial waveshaper ($T_1$–$T_{12}$) with per-harmonic odd/even weights.
//!
//! Because $T_k(\cos \theta) = \cos(k \theta)$, driving a unit-amplitude cosine wave through the
//! $k$-th Chebyshev polynomial of the first kind produces *exclusively* the $k$-th harmonic.
//! Evaluated in real time via the zero-allocation three-term recurrence:
//! - $T_0(u) = 1$
//! - $T_1(u) = u$
//! - $T_k(u) = 2 u T_{k-1}(u) - T_{k-2}(u)$
//!
//! Even-order polynomials have non-zero value at $u = 0$ ($T_{2m}(0) = (-1)^m$), so quiescent
//! offset subtraction (`T_{2m}(u) - (-1)^m`) is applied automatically to preserve exact
//! zero-input silence, followed by a toggleable [`DcBlocker`] and polyphase [`Oversampler`].

use crate::synthesis::effects::oversampler::{Oversampler, OversamplingFactor};
use crate::synthesis::filters::DcBlocker;
use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::utils::{ParameterSmoother, Processor};

/// Highest Chebyshev polynomial order supported (`T_1` through `T_12`).
pub const MAX_HARMONIC: usize = 12;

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

/// How input amplitudes outside `[-1.0, 1.0]` are bounded before polynomial evaluation.
///
/// Chebyshev polynomials grow rapidly for `|u| > 1`, so bounding is mandatory for stability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InputBoundMode {
    /// Hard clamp to `[-1.0, 1.0]` (preserves exact `T_k(cos(theta)) = cos(k*theta)` up to unity).
    #[default]
    HardClamp,
    /// Smooth `tanh(u)` bounding into `(-1.0, 1.0)` for softer overload behavior.
    SoftTanh,
}

/// Pure recurrence evaluation of weighted Chebyshev polynomials `T_1..=T_12` with quiescent
/// zero-point subtraction (`f(0.0) == 0.0`). Input `x` is clamped to `[-1.0, 1.0]`.
#[inline]
pub fn chebyshev_eval(x: f32, weights: &[f32; MAX_HARMONIC]) -> f32 {
    let u = if x.is_finite() {
        x.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let mut t_prev2 = 1.0f32; // T_0
    let mut t_prev1 = u; // T_1
    let mut acc = weights[0] * t_prev1;

    for k in 2..=MAX_HARMONIC {
        let t_k = 2.0 * u * t_prev1 - t_prev2;
        let w = weights[k - 1];
        if w != 0.0 {
            let dc_offset = if k % 2 == 0 {
                if (k / 2) % 2 == 0 {
                    1.0
                } else {
                    -1.0
                }
            } else {
                0.0
            };
            acc += w * (t_k - dc_offset);
        }
        t_prev2 = t_prev1;
        t_prev1 = t_k;
    }
    acc
}

/// Real-time, zero-allocation Chebyshev polynomial waveshaper (`T_1`–`T_12`).
#[derive(Debug, Clone)]
pub struct ChebyshevWaveshaper {
    sample_rate: f32,
    weights: [f32; MAX_HARMONIC],
    bound_mode: InputBoundMode,
    auto_normalize: bool,
    dc_block_enabled: bool,

    drive: ParameterSmoother,
    odd_gain: ParameterSmoother,
    even_gain: ParameterSmoother,
    output_gain: ParameterSmoother,
    mix: ParameterSmoother,

    oversampler: Oversampler,
    dc_blocker: DcBlocker,
    dry_buf: [f32; DRY_BUF_LEN],
    dry_write: usize,
}

impl Default for ChebyshevWaveshaper {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl ChebyshevWaveshaper {
    /// Create a Chebyshev waveshaper with unity fundamental (`T_1 = 1.0`) and 2x oversampling.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let mut weights = [0.0f32; MAX_HARMONIC];
        weights[0] = 1.0;

        Self {
            sample_rate: sr,
            weights,
            bound_mode: InputBoundMode::HardClamp,
            auto_normalize: true,
            dc_block_enabled: true,
            drive: ParameterSmoother::new(sr, 10.0, 1.0),
            odd_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            even_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            output_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            oversampler: Oversampler::new(OversamplingFactor::X2),
            dc_blocker: DcBlocker::new(sr, 20.0),
            dry_buf: [0.0; DRY_BUF_LEN],
            dry_write: 0,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Latency in base-rate samples introduced by oversampling.
    #[inline(always)]
    pub fn latency_samples(&self) -> f32 {
        self.oversampler.latency_samples()
    }

    /// Set weight for harmonic `order` (`1..=12`, clamped to `-2.0..=2.0`).
    pub fn set_harmonic_weight(&mut self, order: usize, weight: f32) {
        if (1..=MAX_HARMONIC).contains(&order) {
            self.weights[order - 1] = sanitize(weight, 0.0, -2.0, 2.0);
        }
    }

    /// Replace all 12 harmonic weights at once (`T_1..=T_12`).
    pub fn set_weights(&mut self, weights: [f32; MAX_HARMONIC]) {
        for (dst, &src) in self.weights.iter_mut().zip(weights.iter()) {
            *dst = sanitize(src, 0.0, -2.0, 2.0);
        }
    }

    /// Current harmonic weights array (`T_1..=T_12`).
    pub fn weights(&self) -> [f32; MAX_HARMONIC] {
        self.weights
    }

    /// Set macro gain applied to odd harmonics (`T_1, T_3, ..., T_11`, `0.0..=2.0`).
    pub fn set_odd_gain(&mut self, gain: f32) {
        self.odd_gain.set_target(sanitize(gain, 1.0, 0.0, 2.0));
    }

    /// Set macro gain applied to even harmonics (`T_2, T_4, ..., T_12`, `0.0..=2.0`).
    pub fn set_even_gain(&mut self, gain: f32) {
        self.even_gain.set_target(sanitize(gain, 1.0, 0.0, 2.0));
    }

    /// Set input drive in dB (`-12.0..=24.0`).
    pub fn set_drive_db(&mut self, drive_db: f32) {
        let db = sanitize(drive_db, 0.0, -12.0, 24.0);
        self.drive.set_target(db_to_linear_approx(db));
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

    /// Select input bounding mode ([`InputBoundMode::HardClamp`] or [`InputBoundMode::SoftTanh`]).
    pub fn set_bound_mode(&mut self, mode: InputBoundMode) {
        self.bound_mode = mode;
    }

    /// Enable or disable automatic normalization by sum of active harmonic weights.
    pub fn set_auto_normalize(&mut self, enabled: bool) {
        self.auto_normalize = enabled;
    }

    /// Enable or disable post-shaper DC blocking.
    pub fn set_dc_block(&mut self, enabled: bool) {
        self.dc_block_enabled = enabled;
    }

    /// Set oversampling factor.
    pub fn set_oversampling(&mut self, factor: OversamplingFactor) {
        if self.oversampler.factor() != factor {
            self.oversampler.set_factor(factor);
            self.dry_buf = [0.0; DRY_BUF_LEN];
            self.dry_write = 0;
        }
    }

    /// Reset oversampler, DC blocker, and dry alignment buffer.
    pub fn reset(&mut self) {
        self.oversampler.reset();
        self.dc_blocker.reset();
        self.dry_buf = [0.0; DRY_BUF_LEN];
        self.dry_write = 0;
    }

    /// Process a single sample.
    #[inline(always)]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let x = if input.is_finite() { input } else { 0.0 };
        let drive = self.drive.process_sample();
        let odd_g = self.odd_gain.process_sample();
        let even_g = self.even_gain.process_sample();
        let out_gain = self.output_gain.process_sample();
        let mix = self.mix.process_sample();

        let mut eff_weights = [0.0f32; MAX_HARMONIC];
        let mut weight_sum = 0.0f32;
        for i in 0..MAX_HARMONIC {
            let g = if (i + 1) % 2 == 1 { odd_g } else { even_g };
            let w = self.weights[i] * g;
            eff_weights[i] = w;
            weight_sum += w.abs();
        }
        let norm = if self.auto_normalize && weight_sum > 1e-6 {
            1.0 / weight_sum
        } else {
            1.0
        };

        self.dry_buf[self.dry_write] = x;
        let delay = self.oversampler.latency_samples().round() as usize;
        let read_idx = (self.dry_write + DRY_BUF_LEN - delay) & DRY_BUF_MASK;
        let dry = self.dry_buf[read_idx];
        self.dry_write = (self.dry_write + 1) & DRY_BUF_MASK;

        let bound_mode = self.bound_mode;
        let shaped = self.oversampler.process_sample(x, |s| {
            let scaled = s * drive;
            let u = match bound_mode {
                InputBoundMode::HardClamp => scaled.clamp(-1.0, 1.0),
                InputBoundMode::SoftTanh => scaled.tanh(),
            };
            chebyshev_eval(u, &eff_weights) * norm
        });

        let wet_dc = if self.dc_block_enabled {
            self.dc_blocker.process(shaped)
        } else {
            shaped
        };
        let wet = wet_dc * out_gain;

        dry * (1.0 - mix) + wet * mix
    }

    /// Process a block of samples in-place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for s in buffer.iter_mut() {
            *s = self.process_sample(*s);
        }
    }
}

impl Processor for ChebyshevWaveshaper {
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

    fn dft_mag(buf: &[f32], freq_hz: f32, sr: f32) -> f32 {
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (i, &s) in buf.iter().enumerate() {
            let phase = TAU * freq_hz * i as f32 / sr;
            re += s * phase.cos();
            im -= s * phase.sin();
        }
        2.0 * (re * re + im * im).sqrt() / buf.len() as f32
    }

    #[test]
    fn silence_stays_exactly_zero() {
        let mut ws = ChebyshevWaveshaper::new(48_000.0);
        ws.set_weights([1.0, 0.5, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        for _ in 0..1024 {
            assert_eq!(ws.process_sample(0.0), 0.0);
        }
    }

    #[test]
    fn isolates_exact_chebyshev_harmonics() {
        let sr = 48_000.0;
        let f0 = 500.0;
        let n = 960; // integer number of cycles at 500 Hz / 48 kHz (10 cycles)

        for target_order in [2usize, 3, 5] {
            let mut ws = ChebyshevWaveshaper::new(sr);
            ws.set_oversampling(OversamplingFactor::None);
            ws.set_dc_block(false);
            ws.set_weights([0.0; MAX_HARMONIC]);
            ws.set_harmonic_weight(target_order, 1.0);

            let out: Vec<f32> = (0..n)
                .map(|i| ws.process_sample((TAU * f0 * i as f32 / sr).cos()))
                .collect();

            let target_mag = dft_mag(&out, f0 * target_order as f32, sr);
            assert!(
                target_mag > 0.95,
                "T_{target_order} harmonic magnitude was {target_mag}"
            );
            for h in 1..=6 {
                if h != target_order {
                    let spurious = dft_mag(&out, f0 * h as f32, sr);
                    assert!(
                        spurious < 1e-4,
                        "T_{target_order} leaked into harmonic {h}: {spurious}"
                    );
                }
            }
        }
    }

    #[test]
    fn odd_and_even_macro_gains_control_harmonic_families() {
        let sr = 48_000.0;
        let mut ws = ChebyshevWaveshaper::new(sr);
        ws.set_oversampling(OversamplingFactor::None);
        ws.set_dc_block(false);
        ws.set_auto_normalize(false);
        ws.set_weights([0.0; MAX_HARMONIC]);
        ws.set_harmonic_weight(2, 1.0);
        ws.set_harmonic_weight(3, 1.0);
        ws.set_even_gain(0.0);
        for _ in 0..4096 {
            ws.process_sample(0.0);
        }

        let out: Vec<f32> = (0..960)
            .map(|i| ws.process_sample((TAU * 500.0 * i as f32 / sr).cos()))
            .collect();
        assert!(dft_mag(&out, 1000.0, sr) < 1e-3);
        assert!(dft_mag(&out, 1500.0, sr) > 0.9);
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_bounded_and_finite() {
        let mut ws = ChebyshevWaveshaper::new(48_000.0);
        ws.set_harmonic_weight(12, 1.0);
        ws.set_drive_db(f32::NAN);
        ws.set_odd_gain(f32::INFINITY);
        ws.set_even_gain(f32::NEG_INFINITY);
        ws.set_mix(f32::NAN);

        let mut seed = 0x3344_5566u32;
        for i in 0..4096 {
            let x = if i % 79 == 0 {
                f32::NAN
            } else if i % 113 == 0 {
                1e6
            } else {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0) * 1e3
            };
            let y = ws.process_sample(x);
            assert!(y.is_finite() && y.abs() <= 5.0, "out of bounds at {i}: {y}");
        }
    }
}
