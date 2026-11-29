//! Multi-stage Serge/Buchla-style West-Coast wave multiplier and extreme wavefolder.
//!
//! # Technical & Musical Behavior
//!
//! Unlike a simple single-stage `sin(gain * x)` folder, classic West-Coast timbre
//! generators (Buchla 259 complex oscillator wavefolder, Serge VCM Wave Multiplier)
//! cascade **multiple staggered nonlinear folding cells** with asymmetry, DC bias,
//! and damped post-stage feedback:
//!
//! - **Staggered multi-stage folding (`1..=8` stages)**: Each stage progressively
//!   engages as amplitude crosses its threshold (`stage_spread`), multiplying
//!   harmonics cleanly from subtle warmth to dense metallic overtones.
//! - **Symmetry & DC offset**: Shifts the operating point into the asymmetric fold
//!   cells, introducing strong even-order harmonics (octave doubling) alongside odd.
//! - **Filtered feedback**: Feeds a 1-pole damped fraction of the folded output back
//!   into stage 1 for growling, vocal, and chaotic self-modulating textures.
//! - **Zero-allocation oversampling & dry latency alignment**: Shares [`Oversampler`]
//!   and a fixed `[f32; 32]` dry ring buffer so `mix` stays phase-coherent up to 8x.

use crate::synthesis::effects::{Oversampler, OversamplingFactor};
use crate::synthesis::filters::DcBlocker;
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::PI;

/// Maximum number of cascaded folding stages in [`SergeWaveMultiplier`].
pub const MAX_FOLD_STAGES: usize = 8;
const DRY_RING_SIZE: usize = 32;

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
    if x.abs() < 1e-20 {
        0.0
    } else {
        x
    }
}

/// West-Coast multi-stage folding topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MultiplierTopology {
    /// Cascaded Buchla 259-style smooth diode-bridge triangle/sine cells.
    #[default]
    Buchla259,
    /// Serge Middle VCM transistor-pair alternating fold cascade.
    SergeMiddle,
    /// Full-wave/half-wave asymmetric rectifier + fold cascade (even-harmonic rich).
    SergeOddEven,
    /// Extreme Lockhart hyperbolic-sine (`sin(c * asinh(g * x))`) fold cascade.
    ExtremeLockhart,
}

#[derive(Debug, Clone, Copy)]
struct MultiplierCore {
    topology: MultiplierTopology,
    stages: usize,
    fb_lp: f32,
    fb_lp_coef: f32,
}

impl MultiplierCore {
    fn new(sample_rate: f32) -> Self {
        let mut core = Self {
            topology: MultiplierTopology::Buchla259,
            stages: 5,
            fb_lp: 0.0,
            fb_lp_coef: 0.0,
        };
        core.set_feedback_damp_hz(sample_rate, 6000.0);
        core
    }

    fn set_feedback_damp_hz(&mut self, sample_rate: f32, hz: f32) {
        let w = (2.0 * PI * hz / sample_rate).clamp(0.01, 2.5);
        self.fb_lp_coef = w / (1.0 + w);
    }

    #[inline(always)]
    fn fold_cell(&self, x: f32, stage_idx: usize, spread: f32) -> f32 {
        let threshold = 0.45 + (stage_idx as f32) * 0.22 * spread;
        match self.topology {
            MultiplierTopology::Buchla259 => {
                // Smooth diode-bridge fold: excess above threshold folds softly back
                let abs_x = x.abs();
                if abs_x <= threshold {
                    x
                } else {
                    let excess = abs_x - threshold;
                    let folded = threshold - 1.65 * (excess * 1.15).sin() * 0.55;
                    x.signum() * folded
                }
            }
            MultiplierTopology::SergeMiddle => {
                // Serge VCM transistor-pair: x minus weighted soft-clipped excess
                let g = 1.0 + (stage_idx as f32) * 0.35 * spread;
                let soft = (x * g).tanh();
                let fold = ((x * g * 1.8).sin()) * 0.65;
                0.45 * soft + 0.55 * fold
            }
            MultiplierTopology::SergeOddEven => {
                // Asymmetric rectifier + odd fold
                let rect = if x >= 0.0 {
                    x
                } else {
                    -0.65 * x + 0.35 * (x * 1.5).tanh()
                };
                ((rect * (1.2 + 0.25 * (stage_idx as f32) * spread)).sin()) * 0.9
            }
            MultiplierTopology::ExtremeLockhart => {
                // Lockhart wavefolder approximation via sin(c * asinh(g * x))
                let g = 1.6 + (stage_idx as f32) * 0.45 * spread;
                let y = (x * g).asinh();
                (2.2 * y).sin() * 0.85
            }
        }
    }

    #[inline(always)]
    fn process_oversampled(
        &mut self,
        x: f32,
        drive: f32,
        symmetry: f32,
        dc_offset: f32,
        feedback: f32,
        spread: f32,
    ) -> f32 {
        let pre = x * drive + symmetry * 0.85 + dc_offset + self.fb_lp * feedback;
        let mut sig = pre.clamp(-32.0, 32.0);

        // Cascade active folding stages and accumulate harmonic taps
        let mut acc = 0.0f32;
        let n = self.stages.clamp(1, MAX_FOLD_STAGES);
        for s in 0..n {
            sig = self.fold_cell(sig, s, spread);
            acc += sig;
        }
        let out = (acc / (n as f32).sqrt()).tanh();
        self.fb_lp = flush_denormal(self.fb_lp + self.fb_lp_coef * (out - self.fb_lp));
        out
    }
}

/// Real-time, zero-allocation multi-stage Serge/Buchla wave multiplier.
#[derive(Debug, Clone)]
pub struct SergeWaveMultiplier {
    sample_rate: f32,
    core: MultiplierCore,
    oversampler: Oversampler,

    drive_smoother: ParameterSmoother,
    symmetry_smoother: ParameterSmoother,
    dc_offset_smoother: ParameterSmoother,
    feedback_smoother: ParameterSmoother,
    spread_smoother: ParameterSmoother,
    mix_smoother: ParameterSmoother,
    gain_smoother: ParameterSmoother,

    feedback_damp_hz: f32,
    dc_block_enabled: bool,
    dc_blocker: DcBlocker,

    dry_ring: [f32; DRY_RING_SIZE],
    dry_write: usize,
}

impl Default for SergeWaveMultiplier {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SergeWaveMultiplier {
    /// Create a new 5-stage [`SergeWaveMultiplier`] (`Buchla259`, 2x oversampling).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let oversampling = OversamplingFactor::X2;
        Self {
            sample_rate: sr,
            core: MultiplierCore::new(sr * oversampling.multiplier() as f32),
            oversampler: Oversampler::new(oversampling),
            drive_smoother: ParameterSmoother::new(sr, 10.0, 2.5),
            symmetry_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            dc_offset_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            feedback_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            spread_smoother: ParameterSmoother::new(sr, 10.0, 0.5),
            mix_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
            gain_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
            feedback_damp_hz: 6000.0,
            dc_block_enabled: true,
            dc_blocker: DcBlocker::new(sr, 15.0),
            dry_ring: [0.0; DRY_RING_SIZE],
            dry_write: 0,
        }
    }

    /// Select the West-Coast folding topology.
    pub fn set_topology(&mut self, topology: MultiplierTopology) {
        self.core.topology = topology;
    }

    /// Set number of cascaded fold stages (`1..=MAX_FOLD_STAGES`).
    pub fn set_stages(&mut self, stages: usize) {
        self.core.stages = stages.clamp(1, MAX_FOLD_STAGES);
    }

    /// Set input drive (`0.1..=24.0`).
    pub fn set_drive(&mut self, drive: f32) {
        self.drive_smoother.set_target(sanitize(drive, 2.5, 0.1, 24.0));
    }

    /// Set folding symmetry bias (`-1.0..=1.0`). Non-zero values add even harmonics.
    pub fn set_symmetry(&mut self, symmetry: f32) {
        self.symmetry_smoother
            .set_target(sanitize(symmetry, 0.0, -1.0, 1.0));
    }

    /// Set pre-fold DC offset (`-1.0..=1.0`).
    pub fn set_dc_offset(&mut self, offset: f32) {
        self.dc_offset_smoother
            .set_target(sanitize(offset, 0.0, -1.0, 1.0));
    }

    /// Set damped post-stage feedback (`-0.95..=0.95`).
    pub fn set_feedback(&mut self, feedback: f32) {
        self.feedback_smoother
            .set_target(sanitize(feedback, 0.0, -0.95, 0.95));
    }

    /// Set feedback low-pass damping cutoff in Hz (`200.0..=20000.0`).
    pub fn set_feedback_damp_hz(&mut self, hz: f32) {
        self.feedback_damp_hz = sanitize(hz, 6000.0, 200.0, 20_000.0);
        let os_sr = self.sample_rate * (self.oversampler.factor().multiplier() as f32);
        self.core.set_feedback_damp_hz(os_sr, self.feedback_damp_hz);
    }

    /// Set stage threshold spread (`0.0..=1.0`).
    pub fn set_stage_spread(&mut self, spread: f32) {
        self.spread_smoother
            .set_target(sanitize(spread, 0.5, 0.0, 1.0));
    }

    /// Set dry/wet mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix_smoother.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Set output gain (`0.0..=4.0`).
    pub fn set_output_gain(&mut self, gain: f32) {
        self.gain_smoother.set_target(sanitize(gain, 1.0, 0.0, 4.0));
    }

    /// Set oversampling factor (`None`, `X2`, `X4`, `X8`).
    pub fn set_oversampling(&mut self, factor: OversamplingFactor) {
        self.oversampler.set_factor(factor);
        let os_sr = self.sample_rate * (factor.multiplier() as f32);
        self.core.set_feedback_damp_hz(os_sr, self.feedback_damp_hz);
    }

    /// Enable or disable post-fold DC removal (default `true`).
    pub fn set_dc_block_enabled(&mut self, enabled: bool) {
        self.dc_block_enabled = enabled;
    }

    /// Latency in base-rate samples introduced by the oversampler.
    pub fn latency_samples(&self) -> f32 {
        self.oversampler.latency_samples()
    }

    /// Clear all filter, feedback, oversampler, and dry-alignment states.
    pub fn reset(&mut self) {
        self.core.fb_lp = 0.0;
        self.oversampler.reset();
        self.dc_blocker.reset();
        self.dry_ring = [0.0; DRY_RING_SIZE];
        self.dry_write = 0;
    }

    /// Process a single mono sample.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let x = sanitize_sample(input);
        let drive = self.drive_smoother.process_sample();
        let sym = self.symmetry_smoother.process_sample();
        let dc_off = self.dc_offset_smoother.process_sample();
        let fb = self.feedback_smoother.process_sample();
        let spread = self.spread_smoother.process_sample();
        let mix = self.mix_smoother.process_sample();
        let gain = self.gain_smoother.process_sample();

        // Dry latency alignment for phase-coherent mix
        let delay = (self.oversampler.latency_samples().round() as usize).min(DRY_RING_SIZE - 1);
        self.dry_ring[self.dry_write] = x;
        let read_idx = (self.dry_write + DRY_RING_SIZE - delay) % DRY_RING_SIZE;
        let dry = self.dry_ring[read_idx];
        self.dry_write = (self.dry_write + 1) % DRY_RING_SIZE;

        let core = &mut self.core;
        let wet_raw = self
            .oversampler
            .process_sample(x, |s| core.process_oversampled(s, drive, sym, dc_off, fb, spread));
        let wet = if self.dc_block_enabled {
            self.dc_blocker.process(wet_raw)
        } else {
            wet_raw
        };

        (dry * (1.0 - mix) + wet * mix) * gain
    }
}

impl Processor for SergeWaveMultiplier {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        SergeWaveMultiplier::process_sample(self, sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|s| s * s).sum::<f32>() / buf.len().max(1) as f32).sqrt()
    }

    fn dft_mag_at(buf: &[f32], bin: usize) -> f32 {
        let n = buf.len() as f32;
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (i, &s) in buf.iter().enumerate() {
            let a = TAU * (bin as f32) * (i as f32) / n;
            re += s * a.cos();
            im -= s * a.sin();
        }
        (re * re + im * im).sqrt() / n
    }

    #[test]
    fn silence_in_produces_silence_out() {
        let mut wm = SergeWaveMultiplier::new(48_000.0);
        for _ in 0..512 {
            assert_eq!(wm.process_sample(0.0), 0.0);
        }
    }

    #[test]
    fn dc_blocker_settles_steady_offset() {
        let mut wm = SergeWaveMultiplier::new(48_000.0);
        wm.set_symmetry(0.7);
        wm.set_dc_offset(0.4);
        wm.set_dc_block_enabled(true);

        let mut y = 0.0;
        for _ in 0..12_000 {
            y = wm.process_sample(0.0);
        }
        assert!(y.abs() < 0.01, "residual DC too high: {y}");
    }

    #[test]
    fn multi_stage_produces_richer_folding_than_single_stage() {
        let mut one = SergeWaveMultiplier::new(48_000.0);
        one.set_stages(1);
        one.set_drive(8.0);
        one.set_oversampling(OversamplingFactor::X4);

        let mut six = SergeWaveMultiplier::new(48_000.0);
        six.set_stages(6);
        six.set_drive(8.0);
        six.set_oversampling(OversamplingFactor::X4);

        let mut diff = 0.0f32;
        for i in 0..2048 {
            let s = (TAU * 220.0 * (i as f32) / 48_000.0).sin();
            let a = one.process_sample(s);
            let b = six.process_sample(s);
            diff += (a - b) * (a - b);
        }
        assert!(diff > 5.0, "multi-stage folding did not differ from 1-stage");
    }

    #[test]
    fn symmetry_introduces_even_harmonics() {
        let n = 1024;
        let sr = 48_000.0;
        // Bin-centered fundamental at bin 8 -> 2nd harmonic at bin 16
        let freq = 8.0 * sr / (n as f32);

        let mut sym0 = SergeWaveMultiplier::new(sr);
        sym0.set_topology(MultiplierTopology::Buchla259);
        sym0.set_oversampling(OversamplingFactor::None);
        sym0.set_symmetry(0.0);
        sym0.set_drive(4.0);

        let mut sym_hi = SergeWaveMultiplier::new(sr);
        sym_hi.set_topology(MultiplierTopology::Buchla259);
        sym_hi.set_oversampling(OversamplingFactor::None);
        sym_hi.set_symmetry(0.65);
        sym_hi.set_drive(4.0);

        let mut buf0 = Vec::with_capacity(n);
        let mut buf_hi = Vec::with_capacity(n);
        for i in 0..(n * 2) {
            let x = (TAU * freq * (i as f32) / sr).sin();
            let y0 = sym0.process_sample(x);
            let yh = sym_hi.process_sample(x);
            if i >= n {
                buf0.push(y0);
                buf_hi.push(yh);
            }
        }
        let h2_sym0 = dft_mag_at(&buf0, 16);
        let h2_sym_hi = dft_mag_at(&buf_hi, 16);
        assert!(
            h2_sym_hi > h2_sym0 * 5.0 && h2_sym_hi > 0.005,
            "expected symmetry to boost 2nd harmonic: sym0={h2_sym0}, sym_hi={h2_sym_hi}"
        );
    }

    #[test]
    fn extreme_feedback_drive_and_all_topologies_stay_finite() {
        let topos = [
            MultiplierTopology::Buchla259,
            MultiplierTopology::SergeMiddle,
            MultiplierTopology::SergeOddEven,
            MultiplierTopology::ExtremeLockhart,
        ];
        let mut rng: u64 = 0x5555_AAAA_1111_9999;
        for topo in topos {
            let mut wm = SergeWaveMultiplier::new(48_000.0);
            wm.set_topology(topo);
            wm.set_stages(8);
            wm.set_drive(24.0);
            wm.set_feedback(0.95);
            wm.set_oversampling(OversamplingFactor::X4);

            let mut out = Vec::with_capacity(1024);
            for i in 0..1024 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let x = if i % 83 == 0 {
                    f32::NAN
                } else {
                    ((rng as f32) / (u64::MAX as f32)) * 2.0 - 1.0
                };
                let y = wm.process_sample(x);
                assert!(y.is_finite());
                out.push(y);
            }
            assert!(rms(&out) > 0.01);
        }
    }
}
