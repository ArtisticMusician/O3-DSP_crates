//! Constant-Q graphic equalizer supporting ISO 1/3-octave (31-band) and 10-band
//! layouts, cascaded or parallel biquad topologies, `f64` state precision, and
//! proportional-Q bandwidth scaling.

use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f64::consts::TAU;

/// Maximum bands supported by [`ConstantQGraphicEq`].
pub const MAX_GRAPHIC_EQ_BANDS: usize = 31;

/// Standard ISO 1/3-octave 31-band center frequencies (20 Hz to 20 kHz).
pub const ISO_31_BAND_FREQS: [f32; 31] = [
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0,
    500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0,
    8000.0, 10000.0, 12500.0, 16000.0, 20000.0,
];

/// Standard ISO 1-octave 10-band center frequencies (31.5 Hz to 16 kHz).
pub const ISO_10_BAND_FREQS: [f32; 10] = [
    31.5, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0,
];

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

#[inline(always)]
fn flush_denormal_f64(x: f64) -> f64 {
    if !x.is_finite() || x.abs() < 1e-30 {
        0.0
    } else {
        x
    }
}

/// Standard ISO frequency layout for [`ConstantQGraphicEq`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GraphicEqLayout {
    /// 31 bands spaced at 1/3-octave intervals (`Q_base ≈ 4.318`).
    #[default]
    Iso31Band,
    /// 10 bands spaced at 1-octave intervals (`Q_base ≈ 1.414`).
    Iso10Band,
}

/// Filter bank topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GraphicEqTopology {
    /// Series cascade of `f64` peaking biquads.
    #[default]
    Cascaded,
    /// Parallel summing of unity-peak `f64` bandpass branches (`x + sum_k ((g_k - 1) * BP_k(x))`).
    Parallel,
}

#[derive(Debug, Clone, Copy, Default)]
struct BiquadF64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
    bp_b0: f64,
    bp_b2: f64,
    bp_a1: f64,
    bp_a2: f64,
    bp_z1: f64,
    bp_z2: f64,
    parallel_weight: f64,
}

impl BiquadF64 {
    fn update(&mut self, sr: f64, freq_hz: f64, q: f64, gain_db: f64) {
        let f = freq_hz.clamp(10.0, sr * 0.45);
        let omega = TAU * f / sr;
        let sinw = omega.sin();
        let cosw = omega.cos();
        let alpha = sinw / (2.0 * q.max(0.2));
        let a = 10.0_f64.powf(gain_db / 40.0);

        // Peaking EQ coefficients (RBJ Audio EQ Cookbook)
        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cosw;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cosw;
        let a2 = 1.0 - alpha / a;

        self.b0 = b0 / a0;
        self.b1 = b1 / a0;
        self.b2 = b2 / a0;
        self.a1 = a1 / a0;
        self.a2 = a2 / a0;

        // Unity-peak bandpass coefficients for parallel topology
        let bp_a0 = 1.0 + alpha;
        self.bp_b0 = alpha / bp_a0;
        self.bp_b2 = -alpha / bp_a0;
        self.bp_a1 = (-2.0 * cosw) / bp_a0;
        self.bp_a2 = (1.0 - alpha) / bp_a0;
        self.parallel_weight = 10.0_f64.powf(gain_db / 20.0) - 1.0;
    }

    #[inline(always)]
    fn process_peaking(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = flush_denormal_f64(self.b1 * x - self.a1 * y + self.z2);
        self.z2 = flush_denormal_f64(self.b2 * x - self.a2 * y);
        y
    }

    #[inline(always)]
    fn process_parallel_branch(&mut self, x: f64) -> f64 {
        let y = self.bp_b0 * x + self.bp_z1;
        self.bp_z1 = flush_denormal_f64(-self.bp_a1 * y + self.bp_z2);
        self.bp_z2 = flush_denormal_f64(self.bp_b2 * x - self.bp_a2 * y);
        y * self.parallel_weight
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
        self.bp_z1 = 0.0;
        self.bp_z2 = 0.0;
    }
}

/// Constant-Q / Proportional-Q 10-band or 31-band ISO graphic equalizer with `f64` state.
#[derive(Debug, Clone)]
pub struct ConstantQGraphicEq {
    sample_rate: f64,
    layout: GraphicEqLayout,
    topology: GraphicEqTopology,
    num_bands: usize,
    freqs: [f32; MAX_GRAPHIC_EQ_BANDS],
    gains_db: [f32; MAX_GRAPHIC_EQ_BANDS],
    gain_smoothers: [ParameterSmoother; MAX_GRAPHIC_EQ_BANDS],
    q_scale_smoother: ParameterSmoother,
    proportional_q_smoother: ParameterSmoother,
    output_gain_smoother: ParameterSmoother,
    bands: [BiquadF64; MAX_GRAPHIC_EQ_BANDS],
}

impl Default for ConstantQGraphicEq {
    fn default() -> Self {
        Self::new(48_000.0, GraphicEqLayout::Iso31Band)
    }
}

impl ConstantQGraphicEq {
    /// Create a new constant-Q graphic equalizer at `sample_rate` with the given `layout`.
    pub fn new(sample_rate: f32, layout: GraphicEqLayout) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0) as f64;
        let mut freqs = [1000.0f32; MAX_GRAPHIC_EQ_BANDS];
        let num_bands = match layout {
            GraphicEqLayout::Iso31Band => {
                freqs.copy_from_slice(&ISO_31_BAND_FREQS);
                31
            }
            GraphicEqLayout::Iso10Band => {
                freqs[..10].copy_from_slice(&ISO_10_BAND_FREQS);
                10
            }
        };

        let sr_f32 = sr as f32;
        let mut eq = Self {
            sample_rate: sr,
            layout,
            topology: GraphicEqTopology::Cascaded,
            num_bands,
            freqs,
            gains_db: [0.0; MAX_GRAPHIC_EQ_BANDS],
            gain_smoothers: [ParameterSmoother::new(sr_f32, 10.0, 0.0); MAX_GRAPHIC_EQ_BANDS],
            q_scale_smoother: ParameterSmoother::new(sr_f32, 10.0, 1.0),
            proportional_q_smoother: ParameterSmoother::new(sr_f32, 10.0, 0.0),
            output_gain_smoother: ParameterSmoother::new(sr_f32, 10.0, 1.0),
            bands: [BiquadF64::default(); MAX_GRAPHIC_EQ_BANDS],
        };
        eq.recompute_all();
        eq
    }

    /// Select cascaded or parallel topology.
    pub fn set_topology(&mut self, topology: GraphicEqTopology) {
        self.topology = topology;
    }

    /// Current topology.
    pub fn topology(&self) -> GraphicEqTopology {
        self.topology
    }

    /// Current ISO layout.
    pub fn layout(&self) -> GraphicEqLayout {
        self.layout
    }

    /// Number of active EQ bands (`10` or `31`).
    pub fn num_bands(&self) -> usize {
        self.num_bands
    }

    /// Center frequency in Hz for band `index`.
    pub fn band_frequency(&self, index: usize) -> Option<f32> {
        if index < self.num_bands {
            Some(self.freqs[index])
        } else {
            None
        }
    }

    /// Gain in dB for band `index`.
    pub fn band_gain_db(&self, index: usize) -> Option<f32> {
        if index < self.num_bands {
            Some(self.gains_db[index])
        } else {
            None
        }
    }

    #[inline(always)]
    fn base_q(&self) -> f64 {
        match self.layout {
            GraphicEqLayout::Iso31Band => 4.318,
            GraphicEqLayout::Iso10Band => std::f64::consts::SQRT_2,
        }
    }

    #[inline(always)]
    fn effective_q(base_q: f64, q_scale: f32, proportional_q: f32, gain_db: f32) -> f64 {
        let base = base_q * q_scale as f64;
        if proportional_q <= 0.0 {
            return base;
        }
        let g_norm = (gain_db.abs() / 12.0).min(1.0) as f64;
        let wide = base * 0.45;
        let prop_q = wide + (base - wide) * g_norm;
        base + (prop_q - base) * proportional_q as f64
    }

    fn recompute_band_with(&mut self, index: usize, q_scale: f32, prop_q: f32, gain_db: f32) {
        let q = Self::effective_q(self.base_q(), q_scale, prop_q, gain_db);
        self.bands[index].update(
            self.sample_rate,
            self.freqs[index] as f64,
            q,
            gain_db as f64,
        );
    }

    fn recompute_all(&mut self) {
        let q_scale = self.q_scale_smoother.current_value();
        let prop_q = self.proportional_q_smoother.current_value();
        for i in 0..self.num_bands {
            let g = self.gain_smoothers[i].current_value();
            self.recompute_band_with(i, q_scale, prop_q, g);
        }
    }

    /// Set gain in dB (`-18.0..=18.0`) for band `index`.
    pub fn set_band_gain_db(&mut self, index: usize, gain_db: f32) {
        if index < self.num_bands {
            let g = sanitize(gain_db, 0.0, -18.0, 18.0);
            self.gains_db[index] = g;
            self.gain_smoothers[index].set_target(g);
        }
    }

    /// Set gains for all bands from a slice.
    pub fn set_all_gains_db(&mut self, gains_db: &[f32]) {
        let n = gains_db.len().min(self.num_bands);
        for i in 0..n {
            let g = sanitize(gains_db[i], 0.0, -18.0, 18.0);
            self.gains_db[i] = g;
            self.gain_smoothers[i].set_target(g);
        }
    }

    /// Scale constant-Q bandwidth (`0.25..=4.0`).
    pub fn set_q_scale(&mut self, scale: f32) {
        self.q_scale_smoother
            .set_target(sanitize(scale, 1.0, 0.25, 4.0));
    }

    /// Blend proportional-Q behavior (`0.0` = pure constant-Q, `1.0` = proportional-Q).
    pub fn set_proportional_q(&mut self, amount: f32) {
        self.proportional_q_smoother
            .set_target(sanitize(amount, 0.0, 0.0, 1.0));
    }

    /// Set master output trim in dB (`-24.0..=24.0`).
    pub fn set_output_gain_db(&mut self, gain_db: f32) {
        let g = sanitize(gain_db, 0.0, -24.0, 24.0) as f64;
        self.output_gain_smoother
            .set_target(10.0_f64.powf(g / 20.0) as f32);
    }

    /// Flatten all band gains to 0 dB.
    pub fn reset_gains(&mut self) {
        self.gains_db.fill(0.0);
        for i in 0..self.num_bands {
            self.gain_smoothers[i].set_target(0.0);
        }
    }

    /// Clear all `f64` filter delay states and snap parameter smoothers to their targets.
    pub fn reset(&mut self) {
        for i in 0..self.num_bands {
            self.gain_smoothers[i].snap();
        }
        self.q_scale_smoother.snap();
        self.proportional_q_smoother.snap();
        self.output_gain_smoother.snap();
        self.recompute_all();
        for b in &mut self.bands {
            b.reset();
        }
    }

    /// Process a single sample.
    #[inline(always)]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let q_dirty =
            self.q_scale_smoother.is_smoothing() || self.proportional_q_smoother.is_smoothing();
        let q_scale = self.q_scale_smoother.process_sample();
        let prop_q = self.proportional_q_smoother.process_sample();
        for i in 0..self.num_bands {
            if q_dirty || self.gain_smoothers[i].is_smoothing() {
                let g = self.gain_smoothers[i].process_sample();
                self.recompute_band_with(i, q_scale, prop_q, g);
            }
        }
        let out_gain = self.output_gain_smoother.process_sample() as f64;

        let x = if input.is_finite() { input as f64 } else { 0.0 };
        let y = match self.topology {
            GraphicEqTopology::Cascaded => {
                let mut acc = x;
                for i in 0..self.num_bands {
                    if self.gain_smoothers[i].current_value().abs() > 1e-4
                        || self.gain_smoothers[i].is_smoothing()
                    {
                        acc = self.bands[i].process_peaking(acc);
                    }
                }
                acc
            }
            GraphicEqTopology::Parallel => {
                let mut sum = x;
                for i in 0..self.num_bands {
                    if self.gain_smoothers[i].current_value().abs() > 1e-4
                        || self.gain_smoothers[i].is_smoothing()
                    {
                        sum += self.bands[i].process_parallel_branch(x);
                    }
                }
                sum
            }
        };
        let out = (y * out_gain) as f32;
        if out.is_finite() { out } else { 0.0 }
    }

    /// Process a block of samples in-place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for s in buffer.iter_mut() {
            *s = self.process_sample(*s);
        }
    }
}

impl Processor for ConstantQGraphicEq {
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
    use std::f32::consts::TAU as TAU_F32;

    fn measure_gain_db(eq: &mut ConstantQGraphicEq, freq_hz: f32, sr: f32) -> f32 {
        eq.reset();
        let n = 4096;
        let mut in_e = 0.0f32;
        let mut out_e = 0.0f32;
        for i in 0..n {
            let x = (TAU_F32 * freq_hz * i as f32 / sr).sin();
            let y = eq.process_sample(x);
            assert!(y.is_finite());
            if i >= 2048 {
                in_e += x * x;
                out_e += y * y;
            }
        }
        10.0 * (out_e / in_e.max(1e-12)).log10()
    }

    #[test]
    fn flat_eq_is_unity_across_layouts_and_topologies() {
        let sr = 48_000.0;
        for layout in [GraphicEqLayout::Iso31Band, GraphicEqLayout::Iso10Band] {
            for topo in [GraphicEqTopology::Cascaded, GraphicEqTopology::Parallel] {
                let mut eq = ConstantQGraphicEq::new(sr, layout);
                eq.set_topology(topo);
                let g = measure_gain_db(&mut eq, 1000.0, sr);
                assert!(g.abs() < 1e-4, "{layout:?} {topo:?} not flat: {g} dB");
            }
        }
    }

    #[test]
    fn boost_1khz_hits_target_with_minimal_spillover() {
        let sr = 48_000.0;
        let mut eq = ConstantQGraphicEq::new(sr, GraphicEqLayout::Iso31Band);
        // Band 17 is 1000 Hz
        assert_eq!(eq.band_frequency(17), Some(1000.0));
        eq.set_band_gain_db(17, 6.0);

        let g_1k = measure_gain_db(&mut eq, 1000.0, sr);
        let g_125 = measure_gain_db(&mut eq, 125.0, sr);
        assert!((g_1k - 6.0).abs() < 0.3, "expected ~+6 dB at 1 kHz, got {g_1k}");
        assert!(g_125.abs() < 0.25, "unexpected spillover at 125 Hz: {g_125}");
    }

    #[test]
    fn ultra_low_band_remains_stable_at_96khz() {
        let sr = 96_000.0;
        let mut eq = ConstantQGraphicEq::new(sr, GraphicEqLayout::Iso31Band);
        eq.set_band_gain_db(0, 12.0); // 20 Hz at 96 kHz
        // Settle 20 Hz Q=4.318 biquad at 96 kHz (~25k samples)
        let n = 32_768;
        let mut in_e = 0.0f32;
        let mut out_e = 0.0f32;
        for i in 0..n {
            let x = (TAU_F32 * 20.0 * i as f32 / sr).sin();
            let y = eq.process_sample(x);
            assert!(y.is_finite());
            if i >= 24_576 {
                in_e += x * x;
                out_e += y * y;
            }
        }
        let g_20 = 10.0 * (out_e / in_e.max(1e-12)).log10();
        assert!(g_20.is_finite() && g_20 > 10.0, "20 Hz gain at 96 kHz: {g_20}");
    }

    #[test]
    fn silence_dc_and_extreme_nan_inputs_stay_finite() {
        let sr = 48_000.0;
        let mut eq = ConstantQGraphicEq::new(sr, GraphicEqLayout::Iso31Band);
        for _ in 0..512 {
            assert_eq!(eq.process_sample(0.0), 0.0);
        }
        eq.set_band_gain_db(0, f32::NAN);
        eq.set_q_scale(f32::INFINITY);
        eq.set_proportional_q(f32::NEG_INFINITY);
        eq.set_output_gain_db(f32::NAN);
        assert!(eq.process_sample(f32::NAN).is_finite());
        assert!(eq.process_sample(f32::INFINITY).is_finite());
        assert!(eq.process_sample(f32::NEG_INFINITY).is_finite());

        eq.reset();
        eq.set_band_gain_db(15, 18.0);
        for _ in 0..4_096 {
            let y = eq.process_sample(1.0);
            assert!(y.is_finite());
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let sr = 48_000.0;
        let mut eq = ConstantQGraphicEq::new(sr, GraphicEqLayout::Iso10Band);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            if i % 256 == 0 {
                let band = (state as usize) % 10;
                eq.set_band_gain_db(band, r * 24.0);
                eq.set_topology(if (state & 1) == 0 {
                    GraphicEqTopology::Cascaded
                } else {
                    GraphicEqTopology::Parallel
                });
            }
            let x = if i % 511 == 17 { f32::NAN } else { r };
            let y = eq.process_sample(x);
            assert!(y.is_finite() && y.abs() < 100.0, "unstable output at {i}: {y}");
        }
    }
}
