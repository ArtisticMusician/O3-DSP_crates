//! Multi-band phase correlation, mid/side balance, and circular Lissajous vectorscope meter.
//!
//! Splits stereo audio into three phase-coherent Linkwitz-Riley 4th-order bands (`low`, `mid`,
//! `high`) alongside broadband correlation and mid/side energy balance. Also maintains a
//! pre-allocated circular Lissajous/goniometer coordinate buffer rotated 45° so mono signals
//! plot vertically (`x == 0`) and anti-phase signals plot horizontally (`y == 0`).

use crate::synthesis::filters::{CrossoverOrder, LinkwitzRileyCrossover};
use crate::synthesis::math_utils::linear_to_db;
use std::f32::consts::FRAC_1_SQRT_2;

const DEFAULT_VECTORSCOPE_CAP: usize = 1024;
const SILENCE_DB: f32 = -144.0;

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

/// 2D goniometer / Lissajous vectorscope point rotated 45° (`x = side`, `y = mid`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VectorscopePoint {
    /// Horizontal stereo width axis `(R - L) / sqrt(2)`.
    pub x: f32,
    /// Vertical mono sum axis `(L + R) / sqrt(2)`.
    pub y: f32,
}

/// Snapshot of multi-band correlation and mid/side metering values.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StereoCorrelationSnapshot {
    pub broadband: f32,
    pub low: f32,
    pub mid: f32,
    pub high: f32,
    pub mid_side_balance: f32,
    pub mid_rms_db: f32,
    pub side_rms_db: f32,
}

#[derive(Debug, Clone, Copy, Default)]
struct BandCorrelator {
    s_lr: f64,
    s_ll: f64,
    s_rr: f64,
}

impl BandCorrelator {
    #[inline(always)]
    fn update(&mut self, l: f32, r: f32, alpha: f64) {
        let lf = l as f64;
        let rf = r as f64;
        let one_minus = 1.0 - alpha;
        self.s_lr = alpha * self.s_lr + one_minus * (lf * rf);
        self.s_ll = alpha * self.s_ll + one_minus * (lf * lf);
        self.s_rr = alpha * self.s_rr + one_minus * (rf * rf);

        if self.s_ll < 1e-24 {
            self.s_ll = 0.0;
        }
        if self.s_rr < 1e-24 {
            self.s_rr = 0.0;
        }
        if self.s_lr.abs() < 1e-24 {
            self.s_lr = 0.0;
        }
    }

    #[inline(always)]
    fn correlation(&self) -> f32 {
        let denom = (self.s_ll * self.s_rr).sqrt();
        if denom < 1e-18 {
            0.0
        } else {
            (self.s_lr / denom).clamp(-1.0, 1.0) as f32
        }
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Real-time, zero-allocation multi-band stereo phase correlation and vectorscope meter.
#[derive(Debug, Clone)]
pub struct StereoCorrelationMeter {
    sample_rate: f32,
    low_crossover_hz: f32,
    high_crossover_hz: f32,
    alpha: f64,

    // Stereo Linkwitz-Riley 4th-order crossovers (2 per channel).
    low_l: LinkwitzRileyCrossover,
    low_r: LinkwitzRileyCrossover,
    high_l: LinkwitzRileyCrossover,
    high_r: LinkwitzRileyCrossover,

    corr_broadband: BandCorrelator,
    corr_low: BandCorrelator,
    corr_mid: BandCorrelator,
    corr_high: BandCorrelator,

    s_mm: f64,
    s_ss: f64,

    vectorscope: Vec<VectorscopePoint>,
    vs_write: usize,
    vs_filled: usize,
    vs_stride: usize,
    vs_stride_counter: usize,
}

impl Default for StereoCorrelationMeter {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl StereoCorrelationMeter {
    /// Create a stereo correlation meter with default `1024`-point vectorscope buffer and
    /// `250 Hz` / `2500 Hz` crossovers.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_vectorscope_capacity(sample_rate, DEFAULT_VECTORSCOPE_CAP)
    }

    /// Create a stereo correlation meter with an explicit circular vectorscope capacity (`16..=65536`).
    pub fn with_vectorscope_capacity(sample_rate: f32, capacity: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 768_000.0);
        let cap = capacity.clamp(16, 65_536);
        let low_hz = 250.0f32.min(sr * 0.2);
        let high_hz = 2_500.0f32.min(sr * 0.4);

        let mut meter = Self {
            sample_rate: sr,
            low_crossover_hz: low_hz,
            high_crossover_hz: high_hz,
            alpha: 0.99,
            low_l: LinkwitzRileyCrossover::new(sr, low_hz, CrossoverOrder::Fourth),
            low_r: LinkwitzRileyCrossover::new(sr, low_hz, CrossoverOrder::Fourth),
            high_l: LinkwitzRileyCrossover::new(sr, high_hz, CrossoverOrder::Fourth),
            high_r: LinkwitzRileyCrossover::new(sr, high_hz, CrossoverOrder::Fourth),
            corr_broadband: BandCorrelator::default(),
            corr_low: BandCorrelator::default(),
            corr_mid: BandCorrelator::default(),
            corr_high: BandCorrelator::default(),
            s_mm: 0.0,
            s_ss: 0.0,
            vectorscope: vec![VectorscopePoint::default(); cap],
            vs_write: 0,
            vs_filled: 0,
            vs_stride: 1,
            vs_stride_counter: 0,
        };
        meter.set_integration_ms(150.0);
        meter
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Set integration time constant in ms (`5.0..=2000.0`, default `150.0`).
    pub fn set_integration_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 150.0, 5.0, 2_000.0) * 0.001) as f64;
        self.alpha = (-1.0 / (t * self.sample_rate as f64)).exp();
    }

    /// Set low/mid and mid/high Linkwitz-Riley crossover frequencies in Hz.
    pub fn set_crossovers(&mut self, low_hz: f32, high_hz: f32) {
        let max_f = self.sample_rate * 0.42;
        let lo = sanitize(low_hz, 250.0, 20.0, max_f * 0.5);
        let hi = sanitize(high_hz, 2_500.0, (lo * 1.25).min(max_f), max_f);
        self.low_crossover_hz = lo;
        self.high_crossover_hz = hi;
        self.low_l.set_frequency(lo);
        self.low_r.set_frequency(lo);
        self.high_l.set_frequency(hi);
        self.high_r.set_frequency(hi);
    }

    /// Set vectorscope decimation stride (`1..=64`, where `1` records every sample).
    pub fn set_vectorscope_stride(&mut self, stride: usize) {
        self.vs_stride = stride.clamp(1, 64);
    }

    /// Clear all correlation accumulators, crossover filter states, and vectorscope history.
    pub fn reset(&mut self) {
        self.low_l.reset();
        self.low_r.reset();
        self.high_l.reset();
        self.high_r.reset();
        self.corr_broadband.reset();
        self.corr_low.reset();
        self.corr_mid.reset();
        self.corr_high.reset();
        self.s_mm = 0.0;
        self.s_ss = 0.0;
        self.vectorscope.fill(VectorscopePoint::default());
        self.vs_write = 0;
        self.vs_filled = 0;
        self.vs_stride_counter = 0;
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) {
        let l = sanitize_sample(left);
        let r = sanitize_sample(right);
        let alpha = self.alpha;

        self.corr_broadband.update(l, r, alpha);

        let (low_band_l, upper_l) = self.low_l.process(l);
        let (low_band_r, upper_r) = self.low_r.process(r);
        let (mid_band_l, high_band_l) = self.high_l.process(upper_l);
        let (mid_band_r, high_band_r) = self.high_r.process(upper_r);

        self.corr_low.update(low_band_l, low_band_r, alpha);
        self.corr_mid.update(mid_band_l, mid_band_r, alpha);
        self.corr_high.update(high_band_l, high_band_r, alpha);

        let mid = 0.5 * (l + r) as f64;
        let side = 0.5 * (l - r) as f64;
        let one_minus = 1.0 - alpha;
        self.s_mm = alpha * self.s_mm + one_minus * (mid * mid);
        self.s_ss = alpha * self.s_ss + one_minus * (side * side);
        if self.s_mm < 1e-24 {
            self.s_mm = 0.0;
        }
        if self.s_ss < 1e-24 {
            self.s_ss = 0.0;
        }

        if self.vs_stride_counter == 0 {
            let pt = VectorscopePoint {
                x: (r - l) * FRAC_1_SQRT_2,
                y: (l + r) * FRAC_1_SQRT_2,
            };
            self.vectorscope[self.vs_write] = pt;
            self.vs_write = (self.vs_write + 1) % self.vectorscope.len();
            if self.vs_filled < self.vectorscope.len() {
                self.vs_filled += 1;
            }
        }
        self.vs_stride_counter = (self.vs_stride_counter + 1) % self.vs_stride;
    }

    /// Process a stereo block.
    pub fn process_block(&mut self, left: &[f32], right: &[f32]) {
        for (&l, &r) in left.iter().zip(right.iter()) {
            self.process_stereo(l, r);
        }
    }

    /// Broadband phase correlation in `-1.0..=1.0`.
    #[inline(always)]
    pub fn broadband_correlation(&self) -> f32 {
        self.corr_broadband.correlation()
    }

    /// Low-band phase correlation in `-1.0..=1.0`.
    #[inline(always)]
    pub fn low_correlation(&self) -> f32 {
        self.corr_low.correlation()
    }

    /// Mid-band phase correlation in `-1.0..=1.0`.
    #[inline(always)]
    pub fn mid_correlation(&self) -> f32 {
        self.corr_mid.correlation()
    }

    /// High-band phase correlation in `-1.0..=1.0`.
    #[inline(always)]
    pub fn high_correlation(&self) -> f32 {
        self.corr_high.correlation()
    }

    /// Mid/Side balance in `-1.0..=1.0` (`-1.0` = pure mono/mid, `+1.0` = pure side).
    #[inline(always)]
    pub fn mid_side_balance(&self) -> f32 {
        let m = self.s_mm.sqrt();
        let s = self.s_ss.sqrt();
        let sum = m + s;
        if sum < 1e-12 {
            0.0
        } else {
            ((s - m) / sum).clamp(-1.0, 1.0) as f32
        }
    }

    /// Smoothed Mid RMS level in dBFS.
    #[inline(always)]
    pub fn mid_rms_db(&self) -> f32 {
        let rms = self.s_mm.sqrt() as f32;
        if rms <= 1e-7 {
            SILENCE_DB
        } else {
            linear_to_db(rms)
        }
    }

    /// Smoothed Side RMS level in dBFS.
    #[inline(always)]
    pub fn side_rms_db(&self) -> f32 {
        let rms = self.s_ss.sqrt() as f32;
        if rms <= 1e-7 {
            SILENCE_DB
        } else {
            linear_to_db(rms)
        }
    }

    /// Read all current metering metrics as a single [`StereoCorrelationSnapshot`].
    pub fn snapshot(&self) -> StereoCorrelationSnapshot {
        StereoCorrelationSnapshot {
            broadband: self.broadband_correlation(),
            low: self.low_correlation(),
            mid: self.mid_correlation(),
            high: self.high_correlation(),
            mid_side_balance: self.mid_side_balance(),
            mid_rms_db: self.mid_rms_db(),
            side_rms_db: self.side_rms_db(),
        }
    }

    /// Number of valid points currently stored in the vectorscope ring.
    #[inline(always)]
    pub fn vectorscope_len(&self) -> usize {
        self.vs_filled
    }

    /// Capacity of the circular vectorscope buffer.
    #[inline(always)]
    pub fn vectorscope_capacity(&self) -> usize {
        self.vectorscope.len()
    }

    /// Copy up to `out.len()` vectorscope points in chronological order (oldest to newest),
    /// returning the number of points written. Zero heap allocations.
    pub fn copy_vectorscope(&self, out: &mut [VectorscopePoint]) -> usize {
        let count = self.vs_filled.min(out.len());
        if count == 0 {
            return 0;
        }
        let cap = self.vectorscope.len();
        let start = (self.vs_write + cap - count) % cap;
        for (i, slot) in out.iter_mut().take(count).enumerate() {
            *slot = self.vectorscope[(start + i) % cap];
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn silence_reads_zero_correlation_and_floor_db() {
        let mut meter = StereoCorrelationMeter::new(48_000.0);
        for _ in 0..512 {
            meter.process_stereo(0.0, 0.0);
        }
        let snap = meter.snapshot();
        assert_eq!(snap.broadband, 0.0);
        assert_eq!(snap.mid_side_balance, 0.0);
        assert_eq!(snap.mid_rms_db, SILENCE_DB);
    }

    #[test]
    fn mono_and_antiphase_correlations_and_vectorscope() {
        let sr = 48_000.0;
        let mut meter = StereoCorrelationMeter::new(sr);
        meter.set_integration_ms(20.0);
        for i in 0..4800 {
            let s = (TAU * 500.0 * i as f32 / sr).sin() * 0.5;
            meter.process_stereo(s, s);
        }
        let snap = meter.snapshot();
        assert!(snap.broadband > 0.99, "mono corr={}", snap.broadband);
        assert!(snap.mid_side_balance < -0.99, "mono ms={}", snap.mid_side_balance);

        let mut pts = [VectorscopePoint::default(); 64];
        let n = meter.copy_vectorscope(&mut pts);
        assert_eq!(n, 64);
        assert!(pts.iter().all(|p| p.x.abs() < 1e-6));

        meter.reset();
        for i in 0..4800 {
            let s = (TAU * 500.0 * i as f32 / sr).sin() * 0.5;
            meter.process_stereo(s, -s);
        }
        let snap = meter.snapshot();
        assert!(snap.broadband < -0.99, "antiphase corr={}", snap.broadband);
        assert!(snap.mid_side_balance > 0.99, "antiphase ms={}", snap.mid_side_balance);
    }

    #[test]
    fn multiband_separates_in_phase_low_and_antiphase_high() {
        let sr = 48_000.0;
        let mut meter = StereoCorrelationMeter::new(sr);
        meter.set_integration_ms(40.0);
        for i in 0..12_000 {
            let t = i as f32 / sr;
            let low = (TAU * 80.0 * t).sin() * 0.5;
            let high = (TAU * 6_000.0 * t).sin() * 0.5;
            meter.process_stereo(low + high, low - high);
        }
        let snap = meter.snapshot();
        assert!(snap.low > 0.85, "low corr={}", snap.low);
        assert!(snap.high < -0.85, "high corr={}", snap.high);
    }

    #[test]
    fn extreme_and_nan_inputs_stay_finite() {
        let mut meter = StereoCorrelationMeter::with_vectorscope_capacity(48_000.0, 32);
        meter.set_crossovers(f32::NAN, f32::INFINITY);
        meter.set_integration_ms(f32::NEG_INFINITY);
        for _ in 0..128 {
            meter.process_stereo(f32::NAN, f32::INFINITY);
        }
        let snap = meter.snapshot();
        assert!(snap.broadband.is_finite() && snap.mid_side_balance.is_finite());
        let mut out = [VectorscopePoint::default(); 32];
        let n = meter.copy_vectorscope(&mut out);
        assert_eq!(n, 32);
        assert!(out.iter().all(|p| p.x.is_finite() && p.y.is_finite()));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut meter = StereoCorrelationMeter::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            meter.process_stereo(x, -x);
        }
        let snap = meter.snapshot();
        assert!(snap.broadband.is_finite() && snap.mid_side_balance.is_finite());
    }
}
