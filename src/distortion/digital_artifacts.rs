//! Intentional digital degradation processor: aliasing sample-rate decimation,
//! bit-depth quantization with dither/truncation modes, and jittered clock hold.
//!
//! Designed for lo-fi crunch, vintage sampler grit, circuit-bent clock instability,
//! and quantized digital artifacts:
//! - **Sample-rate decimator (zero-order hold, no anti-aliasing filter):** intentionally
//!   folds high-frequency harmonics down into the audible band as metallic aliasing.
//! - **Jittered clock hold:** modulates each hold period with a deterministic PRNG to
//!   simulate unstable sample-and-hold clock circuits.
//! - **Bit-depth quantizer:** reduces amplitude resolution from 24-bit down to 1-bit
//!   with selectable `Truncate`, `Round`, `RpdfDither`, or `TpdfDither` modes.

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

/// Deterministic SplitMix64 + Xorshift64 PRNG for zero-allocation dither and clock jitter.
#[derive(Debug, Clone, Copy)]
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self { state: s }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0.0, 1.0)`.
    #[inline(always)]
    fn next_unit(&mut self) -> f32 {
        let bits = self.next_u64() >> 40;
        (bits as f32) * (1.0 / 16_777_216.0)
    }

    /// Uniform bipolar in `[-1.0, 1.0)`.
    #[inline(always)]
    fn next_bipolar(&mut self) -> f32 {
        self.next_unit() * 2.0 - 1.0
    }
}

/// Bit-depth quantization and dithering strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantizeMode {
    /// Asymmetric truncation toward zero (`trunc`). Produces strong odd/even harmonic distortion.
    Truncate,
    /// Nearest-level rounding without dither.
    #[default]
    Round,
    /// Rectangular probability density function (RPDF) dither (`[-0.5, 0.5]` LSB).
    RpdfDither,
    /// Triangular probability density function (TPDF) dither (`[-1.0, 1.0]` LSB),
    /// eliminating quantization noise modulation.
    TpdfDither,
}

/// Real-time, zero-allocation digital artifact and lo-fi degradation processor.
#[derive(Debug, Clone)]
pub struct DigitalArtifactDegrader {
    sample_rate: f32,
    downsample_factor: f32,
    clock_jitter: f32,
    bit_depth: f32,
    quantize_levels: f32,
    quantize_mode: QuantizeMode,

    hold_phase: f32,
    current_hold_period: f32,
    held_sample: f32,
    has_held: bool,

    seed: u64,
    rng: DeterministicRng,
    mix: ParameterSmoother,
}

impl Default for DigitalArtifactDegrader {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl DigitalArtifactDegrader {
    /// Create a new [`DigitalArtifactDegrader`] at `sample_rate` Hz.
    ///
    /// Defaults: `downsample_factor = 1.0` (no decimation), `clock_jitter = 0.0`,
    /// `bit_depth = 24.0`, `quantize_mode = QuantizeMode::Round`, `mix = 1.0`.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let seed = 0xD161_7A15_CAFE_BABEu64;
        let mut proc_inst = Self {
            sample_rate: sr,
            downsample_factor: 1.0,
            clock_jitter: 0.0,
            bit_depth: 24.0,
            quantize_levels: 2.0_f32.powf(23.0),
            quantize_mode: QuantizeMode::Round,
            hold_phase: 0.0,
            current_hold_period: 1.0,
            held_sample: 0.0,
            has_held: false,
            seed,
            rng: DeterministicRng::new(seed),
            mix: ParameterSmoother::new(sr, 5.0, 1.0),
        };
        proc_inst.set_bit_depth(24.0);
        proc_inst
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Set the sample-rate decimation factor (`1.0..=64.0`), where `1.0` is native rate
    /// and `N` holds each latched sample for `N` input samples without anti-alias filtering.
    pub fn set_downsample_factor(&mut self, factor: f32) {
        self.downsample_factor = sanitize(factor, 1.0, 1.0, 64.0);
        if self.clock_jitter <= 0.0 {
            self.current_hold_period = self.downsample_factor;
        }
    }

    /// Set the target virtual sample rate in Hz (`(sample_rate / 64.0)..=sample_rate`).
    pub fn set_target_sample_rate(&mut self, target_hz: f32) {
        let target = sanitize(target_hz, self.sample_rate, self.sample_rate / 64.0, self.sample_rate);
        self.set_downsample_factor(self.sample_rate / target);
    }

    /// Set clock jitter amount (`0.0..=1.0`), randomly perturbing each hold period.
    pub fn set_clock_jitter(&mut self, jitter: f32) {
        self.clock_jitter = sanitize(jitter, 0.0, 0.0, 1.0);
    }

    /// Set quantization bit depth (`1.0..=24.0`). Supports fractional bit depths.
    pub fn set_bit_depth(&mut self, bits: f32) {
        self.bit_depth = sanitize(bits, 24.0, 1.0, 24.0);
        self.quantize_levels = 2.0_f32.powf(self.bit_depth - 1.0);
    }

    /// Set quantization / dithering mode.
    pub fn set_quantize_mode(&mut self, mode: QuantizeMode) {
        self.quantize_mode = mode;
    }

    /// Set dry/wet mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Set deterministic PRNG seed for dither and clock jitter.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
        self.rng = DeterministicRng::new(seed);
    }

    /// Reset hold state, phase, and PRNG to initial deterministic state.
    pub fn reset(&mut self) {
        self.hold_phase = 0.0;
        self.current_hold_period = self.downsample_factor;
        self.held_sample = 0.0;
        self.has_held = false;
        self.rng = DeterministicRng::new(self.seed);
        let target = self.mix.current_value();
        self.mix.reset(target);
    }

    #[inline(always)]
    fn quantize(&mut self, x: f32) -> f32 {
        if self.bit_depth >= 23.99 && matches!(self.quantize_mode, QuantizeMode::Round | QuantizeMode::Truncate) {
            return x;
        }
        let levels = self.quantize_levels;
        let inv_levels = 1.0 / levels;
        let scaled = x * levels;

        let q = match self.quantize_mode {
            QuantizeMode::Truncate => scaled.trunc() * inv_levels,
            QuantizeMode::Round => scaled.round() * inv_levels,
            QuantizeMode::RpdfDither => {
                let dither = self.rng.next_unit() - 0.5;
                (scaled + dither).round() * inv_levels
            }
            QuantizeMode::TpdfDither => {
                let u1 = self.rng.next_unit();
                let u2 = self.rng.next_unit();
                let dither = u1 - u2; // [-1.0, 1.0)
                (scaled + dither).round() * inv_levels
            }
        };
        q.max(-1.0).min(1.0)
    }

    /// Process a single mono sample. Zero heap allocations.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let dry = sanitize_sample(input);

        if !self.has_held {
            self.held_sample = self.quantize(dry);
            self.has_held = true;
            let jitter_mod = if self.clock_jitter > 0.0 {
                1.0 + self.clock_jitter * 0.5 * self.rng.next_bipolar()
            } else {
                1.0
            };
            self.current_hold_period = (self.downsample_factor * jitter_mod).max(1.0);
            self.hold_phase = 1.0;
        } else {
            self.hold_phase += 1.0;
            if self.hold_phase >= self.current_hold_period {
                self.hold_phase -= self.current_hold_period;
                if self.hold_phase >= self.current_hold_period {
                    self.hold_phase = 0.0;
                }
                self.held_sample = self.quantize(dry);
                let jitter_mod = if self.clock_jitter > 0.0 {
                    1.0 + self.clock_jitter * 0.5 * self.rng.next_bipolar()
                } else {
                    1.0
                };
                self.current_hold_period = (self.downsample_factor * jitter_mod).max(1.0);
            }
        }

        let mix = self.mix.process_sample();
        dry + mix * (self.held_sample - dry)
    }

    /// Process a mono block in place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }
}

impl Processor for DigitalArtifactDegrader {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        DigitalArtifactDegrader::process_sample(self, sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn silence_and_dc_smoke_test() {
        let mut proc_inst = DigitalArtifactDegrader::new(48_000.0);
        proc_inst.set_downsample_factor(4.0);
        proc_inst.set_bit_depth(8.0);
        for _ in 0..1024 {
            assert_eq!(proc_inst.process_sample(0.0), 0.0);
        }

        proc_inst.reset();
        proc_inst.set_quantize_mode(QuantizeMode::Round);
        for _ in 0..512 {
            let y = proc_inst.process_sample(0.5);
            assert!((y - 0.5).abs() < 1e-3, "expected ~0.5 DC, got {y}");
        }
    }

    #[test]
    fn bit_depth_quantizer_produces_discrete_levels() {
        let mut proc_inst = DigitalArtifactDegrader::new(48_000.0);
        proc_inst.set_bit_depth(3.0); // levels = 2^2 = 4 -> step 0.25
        proc_inst.set_quantize_mode(QuantizeMode::Round);
        proc_inst.set_mix(1.0);

        for i in 0..500 {
            let x = (i as f32 / 250.0) - 1.0;
            let y = proc_inst.process_sample(x);
            let scaled = y * 4.0;
            assert!(
                (scaled - scaled.round()).abs() < 1e-5,
                "sample {y} is not on 3-bit grid"
            );
        }
    }

    #[test]
    fn intentional_aliasing_folds_high_frequency_energy_down() {
        // 11 kHz sine at 48 kHz, decimated by factor 10 (virtual Fs = 4.8 kHz)
        // folds down to |11000 - 2 * 4800| = 1400 Hz!
        let sr = 48_000.0;
        let mut proc_inst = DigitalArtifactDegrader::new(sr);
        proc_inst.set_downsample_factor(10.0);
        proc_inst.set_bit_depth(24.0);

        let n = 4096;
        let mut output = Vec::with_capacity(n);
        for i in 0..n {
            let x = (TAU * 11_000.0 * i as f32 / sr).sin();
            output.push(proc_inst.process_sample(x));
        }

        // Measure DFT energy at 1400 Hz in the decimated output
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (i, &y) in output.iter().enumerate() {
            let phase = TAU * 1_400.0 * i as f32 / sr;
            re += y * phase.cos();
            im += y * phase.sin();
        }
        let mag = (re * re + im * im).sqrt() / (n as f32 * 0.5);
        assert!(mag > 0.2, "expected strong aliased energy at 1400 Hz, got {mag}");
    }

    #[test]
    fn clock_jitter_is_deterministic_and_seed_sensitive() {
        let mut a = DigitalArtifactDegrader::new(48_000.0);
        a.set_downsample_factor(6.0);
        a.set_clock_jitter(0.75);
        a.set_seed(12345);

        let mut b = a.clone();
        let mut c = a.clone();
        c.set_seed(99999);

        let mut diff_ab = 0.0f32;
        let mut diff_ac = 0.0f32;
        for i in 0..1024 {
            let x = (TAU * 440.0 * i as f32 / 48_000.0).sin();
            let ya = a.process_sample(x);
            let yb = b.process_sample(x);
            let yc = c.process_sample(x);
            diff_ab += (ya - yb).abs();
            diff_ac += (ya - yc).abs();
        }
        assert!(diff_ab < 1e-6, "identical seeds diverged");
        assert!(diff_ac > 1e-2, "different seeds produced identical output");
    }

    #[test]
    fn tpdf_dither_prevents_dead_zone_on_quiet_signal() {
        let mut trunc = DigitalArtifactDegrader::new(48_000.0);
        trunc.set_bit_depth(2.0); // step = 0.5
        trunc.set_quantize_mode(QuantizeMode::Truncate);

        let mut dither = DigitalArtifactDegrader::new(48_000.0);
        dither.set_bit_depth(2.0);
        dither.set_quantize_mode(QuantizeMode::TpdfDither);

        let mut sum_trunc = 0.0f32;
        let mut sum_dither = 0.0f32;
        let n = 4096;
        for _ in 0..n {
            sum_trunc += trunc.process_sample(0.1).abs();
            sum_dither += dither.process_sample(0.1);
        }
        assert_eq!(sum_trunc, 0.0, "truncation should zero out 0.1 at 2-bit");
        let mean_dither = sum_dither / n as f32;
        assert!(
            (mean_dither - 0.1).abs() < 0.05,
            "TPDF dither should preserve mean 0.1, got {mean_dither}"
        );
    }

    #[test]
    fn extreme_and_non_finite_parameters_and_inputs_stay_finite() {
        let mut proc_inst = DigitalArtifactDegrader::new(f32::NAN);
        proc_inst.set_downsample_factor(f32::INFINITY);
        proc_inst.set_target_sample_rate(-10.0);
        proc_inst.set_clock_jitter(f32::NAN);
        proc_inst.set_bit_depth(f32::NEG_INFINITY);
        proc_inst.set_mix(f32::NAN);

        for x in [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 100.0, -100.0] {
            let y = proc_inst.process_sample(x);
            assert!(y.is_finite(), "output became non-finite for input {x}");
        }
    }

    #[test]
    fn randomized_stress_sweep_stays_bounded() {
        let mut proc_inst = DigitalArtifactDegrader::new(44_100.0);
        let mut rng = DeterministicRng::new(0x1357_2468_ABCD_EF01);

        for i in 0..10_000 {
            if i % 250 == 0 {
                proc_inst.set_downsample_factor(1.0 + rng.next_unit() * 63.0);
                proc_inst.set_clock_jitter(rng.next_unit());
                proc_inst.set_bit_depth(1.0 + rng.next_unit() * 23.0);
                let mode = match (rng.next_u64() % 4) as usize {
                    0 => QuantizeMode::Truncate,
                    1 => QuantizeMode::Round,
                    2 => QuantizeMode::RpdfDither,
                    _ => QuantizeMode::TpdfDither,
                };
                proc_inst.set_quantize_mode(mode);
            }
            let x = rng.next_bipolar();
            let y = proc_inst.process_sample(x);
            assert!(y.is_finite() && y.abs() <= 1.001, "out of bounds: {y}");
        }
    }
}
