//! Scanned Synthesis Wavetable Oscillator.
//!
//! # Technical & Musical Behavior
//!
//! Unlike a standard wavetable oscillator that always reads a cycle with a linear
//! phase ramp `0..1`, a **scanned wavetable oscillator** decouples the oscillator's
//! pitch phase from the trajectory used to scan across the wavetable(s):
//!
//! `u = scan_function(phase, scan_shape, skew, warp, scan_mod) * depth + offset`
//!
//! By driving the table lookup through a modulatable scanning waveform (linear ramp,
//! triangle ping-pong, sine pendulum, stepped window, exponential warp, folded chaos,
//! or custom LUT) and reading across two morphable wavetables with 4-point cubic
//! Hermite interpolation ([`HermiteInterpolator`]), the interaction between scan shape
//! and table harmonics yields rich timbral animation, formant-like sweeps, and
//! wave-folding-adjacent textures.
//!
//! All wavetables and scan LUTs are pre-allocated at construction for zero-allocation
//! real-time audio processing.

use crate::synthesis::filters::DcBlocker;
use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::{PI, TAU};

/// Maximum number of wavetable slots pre-allocated in [`ScannedWavetableOscillator`].
pub const MAX_SCAN_TABLES: usize = 8;
/// Default samples per wavetable frame.
pub const DEFAULT_SCAN_TABLE_SIZE: usize = 512;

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

/// Scanning trajectory function applied to the phase before wavetable lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScanShape {
    /// Standard linear phase ramp `0..1` (classic wavetable playback).
    #[default]
    LinearRamp,
    /// Triangle ping-pong scan (`0 -> 1 -> 0` per cycle), eliminating wrap discontinuities.
    TrianglePingPong,
    /// Smooth sinusoidal pendulum (`0.5 - 0.5 * cos(2*pi*phase)`).
    SinePendulum,
    /// Sample-and-hold quantized stepped scan (controlled by `warp`).
    SteppedWindow,
    /// Exponentially curved phase warp (controlled by `skew` / `warp`).
    ExponentialWarp,
    /// Chaotic/folded phase trajectory (`sin(phase * pi * (1 + warp * 4))`).
    FoldedChaos,
    /// User-supplied normalized LUT (`0.0..=1.0`).
    CustomLut,
}

/// Built-in single-cycle wavetable presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TableWaveform {
    #[default]
    Sine,
    HarmonicRich,
    FormantVowel,
    BellInharmonic,
    SawStack,
    PulseWidth,
    ChebyshevOdd,
}

fn fill_preset(dst: &mut [f32], preset: TableWaveform) {
    let n = dst.len().max(1);
    for (i, sample) in dst.iter_mut().enumerate() {
        let p = i as f32 / n as f32;
        let theta = TAU * p;
        *sample = match preset {
            TableWaveform::Sine => theta.sin(),
            TableWaveform::HarmonicRich => {
                let mut acc = 0.0f32;
                for h in 1..=12 {
                    let hf = h as f32;
                    acc += (hf * theta).sin() / hf.powf(0.85);
                }
                acc * 0.48
            }
            TableWaveform::FormantVowel => {
                // Fundamental + two formant-like harmonic clusters
                let f1 = (theta).sin() * 0.55;
                let f2 = (3.0 * theta).sin() * 0.35 + (4.0 * theta).sin() * 0.25;
                let f3 = (9.0 * theta).sin() * 0.2 + (10.0 * theta).sin() * 0.15;
                (f1 + f2 + f3) * 0.75
            }
            TableWaveform::BellInharmonic => {
                let b1 = theta.sin() * 0.5;
                let b2 = (2.756 * theta).sin() * 0.3;
                let b3 = (5.404 * theta).sin() * 0.2;
                let b4 = (8.93 * theta).sin() * 0.12;
                (b1 + b2 + b3 + b4) * 0.8
            }
            TableWaveform::SawStack => {
                let mut acc = 0.0f32;
                for h in 1..=16 {
                    let sign = if h % 2 == 0 { -1.0 } else { 1.0 };
                    acc += sign * (h as f32 * theta).sin() / (h as f32);
                }
                acc * 0.58
            }
            TableWaveform::PulseWidth => {
                let mut acc = 0.0f32;
                for h in 1..=15 {
                    let hf = h as f32;
                    let w = (hf * PI * 0.28).sin();
                    acc += w * (hf * theta).cos() / hf;
                }
                acc * 0.65
            }
            TableWaveform::ChebyshevOdd => {
                let x = theta.sin();
                let t3 = 4.0 * x * x * x - 3.0 * x;
                let x2 = x * x;
                let t5 = 16.0 * x2 * x2 * x - 20.0 * x2 * x + 5.0 * x;
                0.5 * x + 0.3 * t3 + 0.2 * t5
            }
        };
    }
}

/// Real-time, zero-allocation scanned synthesis wavetable oscillator.
#[derive(Debug, Clone)]
pub struct ScannedWavetableOscillator {
    sample_rate: f32,
    table_size: usize,
    active_tables: usize,

    // Pre-allocated flat wavetable bank: MAX_SCAN_TABLES * table_size
    tables: Vec<f32>,
    // Pre-allocated custom scan LUT: table_size
    scan_lut: Vec<f32>,

    phase: f64,
    scan_lfo_phase: f64,
    scan_rate_ratio: f32,

    scan_shape: ScanShape,
    freq_smoother: ParameterSmoother,
    depth_smoother: ParameterSmoother,
    offset_smoother: ParameterSmoother,
    skew_smoother: ParameterSmoother,
    warp_smoother: ParameterSmoother,
    morph_smoother: ParameterSmoother,

    dc_block_enabled: bool,
    dc_blocker: DcBlocker,
}

impl Default for ScannedWavetableOscillator {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl ScannedWavetableOscillator {
    /// Create a new [`ScannedWavetableOscillator`] with default `512`-sample tables.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_table_size(sample_rate, DEFAULT_SCAN_TABLE_SIZE)
    }

    /// Create a new oscillator with explicit power-of-two table size (`32..=4096`).
    pub fn with_table_size(sample_rate: f32, table_size: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let size = table_size.clamp(32, 4096).next_power_of_two();

        let mut tables = vec![0.0; MAX_SCAN_TABLES * size];
        let presets = [
            TableWaveform::Sine,
            TableWaveform::HarmonicRich,
            TableWaveform::FormantVowel,
            TableWaveform::BellInharmonic,
            TableWaveform::SawStack,
            TableWaveform::PulseWidth,
            TableWaveform::ChebyshevOdd,
            TableWaveform::HarmonicRich,
        ];
        for (slot, preset) in presets.iter().enumerate() {
            let start = slot * size;
            fill_preset(&mut tables[start..start + size], *preset);
        }

        let scan_lut: Vec<f32> = (0..size).map(|i| i as f32 / size as f32).collect();

        Self {
            sample_rate: sr,
            table_size: size,
            active_tables: 4,
            tables,
            scan_lut,
            phase: 0.0,
            scan_lfo_phase: 0.0,
            scan_rate_ratio: 0.0,
            scan_shape: ScanShape::LinearRamp,
            freq_smoother: ParameterSmoother::new(sr, 5.0, 220.0),
            depth_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
            offset_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            skew_smoother: ParameterSmoother::new(sr, 10.0, 0.5),
            warp_smoother: ParameterSmoother::new(sr, 10.0, 0.25),
            morph_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            dc_block_enabled: true,
            dc_blocker: DcBlocker::new(sr, 15.0),
        }
    }

    /// Length of each wavetable slot in samples.
    pub fn table_size(&self) -> usize {
        self.table_size
    }

    /// Set how many table slots (`1..=MAX_SCAN_TABLES`) are active for morphing.
    pub fn set_active_tables(&mut self, count: usize) {
        self.active_tables = count.clamp(1, MAX_SCAN_TABLES);
    }

    /// Populate wavetable `slot` (`0..MAX_SCAN_TABLES`) by resampling `samples`
    /// into the pre-allocated buffer (zero runtime allocations).
    pub fn set_table(&mut self, slot: usize, samples: &[f32]) {
        if slot >= MAX_SCAN_TABLES || samples.is_empty() {
            return;
        }
        let start = slot * self.table_size;
        let dst = &mut self.tables[start..start + self.table_size];
        let src_len = samples.len();
        for (i, out) in dst.iter_mut().enumerate() {
            let pos = (i as f32 / self.table_size as f32) * (src_len as f32);
            let idx = (pos.floor() as usize) % src_len;
            let next = (idx + 1) % src_len;
            let frac = pos - pos.floor();
            let a = sanitize_sample(samples[idx]);
            let b = sanitize_sample(samples[next]);
            *out = (a + (b - a) * frac).clamp(-4.0, 4.0);
        }
    }

    /// Load a built-in waveform preset into `slot` (`0..MAX_SCAN_TABLES`).
    pub fn set_table_preset(&mut self, slot: usize, preset: TableWaveform) {
        if slot >= MAX_SCAN_TABLES {
            return;
        }
        let start = slot * self.table_size;
        fill_preset(&mut self.tables[start..start + self.table_size], preset);
    }

    /// Populate the custom scan LUT (`0.0..=1.0`) without allocating.
    pub fn set_scan_lut(&mut self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        let src_len = samples.len();
        for (i, out) in self.scan_lut.iter_mut().enumerate() {
            let pos = (i as f32 / self.table_size as f32) * (src_len as f32);
            let idx = (pos.floor() as usize) % src_len;
            let next = (idx + 1) % src_len;
            let frac = pos - pos.floor();
            let a = sanitize(samples[idx], 0.0, -2.0, 2.0);
            let b = sanitize(samples[next], 0.0, -2.0, 2.0);
            *out = a + (b - a) * frac;
        }
    }

    /// Set oscillator pitch frequency in Hz (smoothed).
    pub fn set_frequency(&mut self, freq_hz: f32) {
        self.freq_smoother
            .set_target(sanitize(freq_hz, 220.0, 1.0, self.sample_rate * 0.45));
    }

    /// Immediately snap oscillator frequency without smoothing.
    pub fn reset_frequency(&mut self, freq_hz: f32) {
        self.freq_smoother
            .reset(sanitize(freq_hz, 220.0, 1.0, self.sample_rate * 0.45));
    }

    /// Select the scanning trajectory function.
    pub fn set_scan_shape(&mut self, shape: ScanShape) {
        self.scan_shape = shape;
    }

    /// Set scan excursion depth (`0.0..=4.0`, where `1.0` = full table width).
    pub fn set_scan_depth(&mut self, depth: f32) {
        self.depth_smoother.set_target(sanitize(depth, 1.0, 0.0, 4.0));
    }

    /// Set scan starting phase offset (`0.0..=1.0`).
    pub fn set_scan_offset(&mut self, offset: f32) {
        self.offset_smoother.set_target(sanitize(offset, 0.0, -2.0, 2.0));
    }

    /// Set scan symmetry / skew (`0.05..=0.95`, `0.5` = symmetric).
    pub fn set_scan_skew(&mut self, skew: f32) {
        self.skew_smoother.set_target(sanitize(skew, 0.5, 0.05, 0.95));
    }

    /// Set scan curvature / step / fold intensity (`0.0..=1.0`).
    pub fn set_scan_warp(&mut self, warp: f32) {
        self.warp_smoother.set_target(sanitize(warp, 0.25, 0.0, 1.0));
    }

    /// Set internal scan-phase modulation rate ratio relative to fundamental (`0.0..=8.0`).
    pub fn set_scan_rate_ratio(&mut self, ratio: f32) {
        self.scan_rate_ratio = sanitize(ratio, 0.0, 0.0, 8.0);
    }

    /// Set wavetable bank morph position (`0.0..=1.0` across active tables).
    pub fn set_table_morph(&mut self, morph: f32) {
        self.morph_smoother.set_target(sanitize(morph, 0.0, 0.0, 1.0));
    }

    /// Enable or disable the output DC blocker (recommended for asymmetric scans).
    pub fn set_dc_block_enabled(&mut self, enabled: bool) {
        self.dc_block_enabled = enabled;
    }

    /// Reset oscillator phases and DC blocker state.
    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.scan_lfo_phase = 0.0;
        self.dc_blocker.reset();
    }

    #[inline(always)]
    fn read_table_hermite(&self, slot: usize, norm_pos: f32) -> f32 {
        let mask = self.table_size - 1;
        let base = slot * self.table_size;
        let wrapped = norm_pos.rem_euclid(1.0);
        let scaled = wrapped * (self.table_size as f32);
        let idx1 = (scaled.floor() as usize) & mask;
        let frac = scaled - scaled.floor();

        let y0 = self.tables[base + ((idx1 + self.table_size - 1) & mask)];
        let y1 = self.tables[base + idx1];
        let y2 = self.tables[base + ((idx1 + 1) & mask)];
        let y3 = self.tables[base + ((idx1 + 2) & mask)];

        HermiteInterpolator::interpolate(y0, y1, y2, y3, frac)
    }

    #[inline(always)]
    fn read_scan_lut(&self, norm_pos: f32) -> f32 {
        let mask = self.table_size - 1;
        let wrapped = norm_pos.rem_euclid(1.0);
        let scaled = wrapped * (self.table_size as f32);
        let idx1 = (scaled.floor() as usize) & mask;
        let frac = scaled - scaled.floor();

        let y0 = self.scan_lut[(idx1 + self.table_size - 1) & mask];
        let y1 = self.scan_lut[idx1];
        let y2 = self.scan_lut[(idx1 + 1) & mask];
        let y3 = self.scan_lut[(idx1 + 2) & mask];

        HermiteInterpolator::interpolate(y0, y1, y2, y3, frac)
    }

    #[inline(always)]
    fn eval_scan(&self, p: f32, skew: f32, warp: f32) -> f32 {
        match self.scan_shape {
            ScanShape::LinearRamp => {
                // Asymmetric phase-skewed ramp when skew != 0.5
                if (skew - 0.5).abs() < 1e-4 {
                    p
                } else if p < skew {
                    0.5 * (p / skew)
                } else {
                    0.5 + 0.5 * ((p - skew) / (1.0 - skew))
                }
            }
            ScanShape::TrianglePingPong => {
                if p < skew {
                    p / skew
                } else {
                    1.0 - (p - skew) / (1.0 - skew)
                }
            }
            ScanShape::SinePendulum => {
                let s = 0.5 - 0.5 * (TAU * p).cos();
                let exp = 0.5 + warp * 1.5;
                s.powf(exp)
            }
            ScanShape::SteppedWindow => {
                let steps = (2.0 + (1.0 - warp) * 14.0).round().max(2.0);
                (p * steps).floor() / steps
            }
            ScanShape::ExponentialWarp => {
                let k = 1.0 + warp * 6.0;
                if skew >= 0.5 {
                    ((k * p).exp() - 1.0) / (k.exp() - 1.0)
                } else {
                    1.0 - ((k * (1.0 - p)).exp() - 1.0) / (k.exp() - 1.0)
                }
            }
            ScanShape::FoldedChaos => {
                let mult = 1.0 + warp * 4.0;
                let tri = if p < skew {
                    p / skew
                } else {
                    1.0 - (p - skew) / (1.0 - skew)
                };
                0.5 + 0.5 * (PI * mult * tri).sin()
            }
            ScanShape::CustomLut => self.read_scan_lut(p),
        }
    }

    /// Generate one sample with external audio-rate `scan_mod` (`-1.0..=1.0`)
    /// and `morph_mod` (`-1.0..=1.0`).
    #[inline]
    pub fn process_sample_modulated(&mut self, scan_mod: f32, morph_mod: f32) -> f32 {
        let freq = self.freq_smoother.process_sample();
        let depth = self.depth_smoother.process_sample();
        let offset = self.offset_smoother.process_sample();
        let skew = self.skew_smoother.process_sample();
        let warp = self.warp_smoother.process_sample();
        let morph = (self.morph_smoother.process_sample() + sanitize(morph_mod, 0.0, -1.0, 1.0))
            .clamp(0.0, 1.0);

        let smod = sanitize(scan_mod, 0.0, -2.0, 2.0);
        let p = self.phase as f32;

        let internal_lfo = if self.scan_rate_ratio > 0.0 {
            0.15 * (TAU * self.scan_lfo_phase as f32).sin()
        } else {
            0.0
        };

        let scanned = self.eval_scan(p, skew, warp);
        let u = scanned * depth + offset + smod + internal_lfo;

        // Read across two adjacent wavetables with Hermite interpolation
        let max_slot = self.active_tables.saturating_sub(1);
        let out = if max_slot == 0 {
            self.read_table_hermite(0, u)
        } else {
            let scaled_m = morph * (max_slot as f32);
            let idx_a = (scaled_m.floor() as usize).min(max_slot);
            let idx_b = (idx_a + 1).min(max_slot);
            let frac_m = scaled_m - idx_a as f32;
            let a = self.read_table_hermite(idx_a, u);
            let b = self.read_table_hermite(idx_b, u);
            a + (b - a) * frac_m
        };

        // Advance phases
        let inc = (freq as f64) / (self.sample_rate as f64);
        self.phase = (self.phase + inc).fract();
        if self.scan_rate_ratio > 0.0 {
            self.scan_lfo_phase =
                (self.scan_lfo_phase + inc * (self.scan_rate_ratio as f64)).fract();
        }

        if self.dc_block_enabled {
            self.dc_blocker.process(out)
        } else {
            out
        }
    }

    /// Generate the next audio sample using internal parameters.
    #[inline(always)]
    pub fn next_sample(&mut self) -> f32 {
        self.process_sample_modulated(0.0, 0.0)
    }

    /// Fill `output` with generated audio samples.
    pub fn process_block(&mut self, output: &mut [f32]) {
        for out in output.iter_mut() {
            *out = self.next_sample();
        }
    }
}

/// Uses input sample as audio-rate `scan_mod` for FM/PM-like scanned synthesis.
impl Processor for ScannedWavetableOscillator {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process_sample_modulated(sample, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|s| s * s).sum::<f32>() / buf.len().max(1) as f32).sqrt()
    }

    #[test]
    fn linear_ramp_on_sine_table_produces_expected_frequency() {
        let sr = 48_000.0;
        let freq = 440.0;
        let mut osc = ScannedWavetableOscillator::new(sr);
        osc.reset_frequency(freq);
        osc.set_table_preset(0, TableWaveform::Sine);
        osc.set_active_tables(1);
        osc.set_scan_shape(ScanShape::LinearRamp);
        osc.set_dc_block_enabled(false);

        let n = 4800; // 0.1s -> ~44 cycles -> ~88 zero crossings
        let mut buf = vec![0.0; n];
        osc.process_block(&mut buf);

        let mut crossings = 0usize;
        for w in buf.windows(2) {
            if (w[0] < 0.0 && w[1] >= 0.0) || (w[0] >= 0.0 && w[1] < 0.0) {
                crossings += 1;
            }
        }
        let est_freq = (crossings as f32 * 0.5) / (n as f32 / sr);
        assert!(
            (est_freq - freq).abs() < 15.0,
            "expected ~{freq} Hz, estimated {est_freq} Hz"
        );
        assert!((rms(&buf) - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.05);
    }

    #[test]
    fn distinct_scan_shapes_produce_distinct_waveforms() {
        let mut osc_a = ScannedWavetableOscillator::new(48_000.0);
        let mut osc_b = ScannedWavetableOscillator::new(48_000.0);
        osc_a.reset_frequency(220.0);
        osc_b.reset_frequency(220.0);
        osc_a.set_table_preset(0, TableWaveform::HarmonicRich);
        osc_b.set_table_preset(0, TableWaveform::HarmonicRich);
        osc_a.set_scan_shape(ScanShape::LinearRamp);
        osc_b.set_scan_shape(ScanShape::FoldedChaos);
        osc_b.set_scan_warp(0.8);

        let mut diff_energy = 0.0f32;
        for _ in 0..1024 {
            let a = osc_a.next_sample();
            let b = osc_b.next_sample();
            diff_energy += (a - b) * (a - b);
        }
        assert!(diff_energy > 5.0, "scan shapes sounded identical: {diff_energy}");
    }

    #[test]
    fn dc_blocker_removes_offset_from_biased_scan() {
        let mut osc = ScannedWavetableOscillator::new(48_000.0);
        osc.reset_frequency(150.0);
        osc.set_scan_shape(ScanShape::SinePendulum);
        osc.set_scan_depth(0.25);
        osc.set_scan_offset(0.1);
        osc.set_dc_block_enabled(true);

        let mut buf = vec![0.0; 16_384];
        osc.process_block(&mut buf);
        let mean: f32 = buf[8192..].iter().sum::<f32>() / 8192.0;
        assert!(mean.abs() < 0.02, "excess DC offset: {mean}");
    }

    #[test]
    fn table_morph_transitions_between_slots() {
        let mut osc = ScannedWavetableOscillator::new(48_000.0);
        osc.reset_frequency(200.0);
        osc.set_active_tables(2);
        osc.set_table_preset(0, TableWaveform::Sine);
        osc.set_table_preset(1, TableWaveform::SawStack);

        osc.set_table_morph(0.0);
        let mut low = vec![0.0; 512];
        osc.process_block(&mut low);

        osc.reset();
        osc.set_table_morph(1.0);
        let mut high = vec![0.0; 512];
        osc.process_block(&mut high);

        let diff: f32 = low.iter().zip(&high).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 5.0, "table morph did not change output");
    }

    #[test]
    fn handles_nan_extreme_params_and_random_modulation() {
        let mut osc = ScannedWavetableOscillator::with_table_size(f32::NAN, 1000);
        osc.set_frequency(f32::INFINITY);
        osc.set_scan_depth(f32::NAN);
        osc.set_scan_offset(f32::NEG_INFINITY);
        osc.set_scan_skew(f32::NAN);
        osc.set_scan_warp(99.0);
        osc.set_table_morph(f32::NAN);
        osc.set_table(0, &[f32::NAN, 0.5, f32::INFINITY, -0.5]);

        let mut rng: u64 = 0xCAFE_BABE_1337_0001;
        for i in 0..4096 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let sm = if i % 73 == 0 {
                f32::NAN
            } else {
                ((rng as f32) / (u64::MAX as f32)) * 2.0 - 1.0
            };
            let mm = (((rng >> 12) & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
            let y = osc.process_sample_modulated(sm, mm);
            assert!(y.is_finite(), "non-finite output at {i}");
            assert!(y.abs() <= 16.0, "output out of bounds: {y}");
        }
    }
}
