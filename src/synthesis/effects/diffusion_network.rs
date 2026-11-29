//! Unitary 4-channel cascaded Hadamard diffusion network.
//!
//! Each stage delays the 4 channels by distinct mutually-prime intervals, applies
//! per-channel polarity shuffling, and mixes them through an energy-preserving
//! 4×4 Walsh-Hadamard matrix (`* 0.5`). Cascading 4–6 stages transforms a sharp
//! transient into a dense, smooth echo cloud with zero resonant coloration.

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother};

/// Maximum number of cascaded diffusion stages.
pub const MAX_DIFFUSION_STAGES: usize = 6;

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
    if x.is_finite() { x } else { 0.0 }
}

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-20 { 0.0 } else { x }
}

#[derive(Debug, Clone)]
struct DiffDelay {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
    base_samples: f32,
}

impl DiffDelay {
    fn new(sample_rate: f32, base_ms: f32) -> Self {
        let base_samples = (base_ms * 0.001 * sample_rate).max(2.0);
        // Reserve 2x size headroom + Hermite stencil margin.
        let cap = ((base_samples * 2.1).ceil() as usize + 8)
            .max(16)
            .next_power_of_two();
        Self {
            buf: vec![0.0; cap],
            mask: cap - 1,
            write: 0,
            base_samples,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
    }

    #[inline(always)]
    fn process(&mut self, x: f32, size: f32) -> f32 {
        let max_d = (self.buf.len() - 4) as f32;
        let d = (self.base_samples * size).clamp(1.0, max_d);
        let read_pos = (self.write as f32) - d + self.buf.len() as f32;
        let idx1 = read_pos.floor() as usize;
        let frac = read_pos - idx1 as f32;

        let y0 = self.buf[(idx1 + self.buf.len() - 1) & self.mask];
        let y1 = self.buf[idx1 & self.mask];
        let y2 = self.buf[(idx1 + 1) & self.mask];
        let y3 = self.buf[(idx1 + 2) & self.mask];
        let out = HermiteInterpolator::interpolate(y0, y1, y2, y3, frac);

        self.buf[self.write] = x;
        self.write = (self.write + 1) & self.mask;
        out
    }
}

#[derive(Debug, Clone)]
struct DiffusionStage {
    delays: [DiffDelay; 4],
    polarities: [f32; 4],
}

impl DiffusionStage {
    fn new(sample_rate: f32, times_ms: [f32; 4], polarities: [f32; 4]) -> Self {
        Self {
            delays: [
                DiffDelay::new(sample_rate, times_ms[0]),
                DiffDelay::new(sample_rate, times_ms[1]),
                DiffDelay::new(sample_rate, times_ms[2]),
                DiffDelay::new(sample_rate, times_ms[3]),
            ],
            polarities,
        }
    }

    fn reset(&mut self) {
        for d in &mut self.delays {
            d.reset();
        }
    }

    #[inline(always)]
    fn process(&mut self, x: [f32; 4], size: f32) -> [f32; 4] {
        let d0 = self.delays[0].process(x[0], size) * self.polarities[0];
        let d1 = self.delays[1].process(x[1], size) * self.polarities[1];
        let d2 = self.delays[2].process(x[2], size) * self.polarities[2];
        let d3 = self.delays[3].process(x[3], size) * self.polarities[3];

        // Unitary 4x4 Walsh-Hadamard butterfly
        let a0 = d0 + d1;
        let a1 = d0 - d1;
        let a2 = d2 + d3;
        let a3 = d2 - d3;
        [
            (a0 + a2) * 0.5,
            (a1 + a3) * 0.5,
            (a0 - a2) * 0.5,
            (a1 - a3) * 0.5,
        ]
    }
}

/// Real-time, zero-allocation 4-channel Hadamard diffusion network.
#[derive(Debug, Clone)]
pub struct DiffusionNetwork {
    sample_rate: f32,
    stage_count: usize,
    stages: Vec<DiffusionStage>,
    size: ParameterSmoother,
    mix: ParameterSmoother,
}

impl Default for DiffusionNetwork {
    fn default() -> Self {
        Self::new(48_000.0, 4)
    }
}

impl DiffusionNetwork {
    /// Create a new diffusion network with `stages` (`1..=6`) cascaded Hadamard stages.
    pub fn new(sample_rate: f32, stages: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let stage_count = stages.clamp(1, MAX_DIFFUSION_STAGES);

        let stage_times: [[f32; 4]; MAX_DIFFUSION_STAGES] = [
            [1.9, 2.7, 3.8, 5.1],
            [4.3, 6.1, 8.3, 10.7],
            [7.9, 11.3, 14.9, 18.1],
            [12.7, 17.3, 22.9, 27.1],
            [16.3, 21.1, 26.9, 31.7],
            [19.7, 25.3, 30.1, 35.9],
        ];
        let stage_pols: [[f32; 4]; MAX_DIFFUSION_STAGES] = [
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, -1.0],
            [-1.0, 1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0, 1.0],
            [-1.0, -1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, -1.0],
        ];

        let mut vec = Vec::with_capacity(stage_count);
        for i in 0..stage_count {
            vec.push(DiffusionStage::new(sr, stage_times[i], stage_pols[i]));
        }

        Self {
            sample_rate: sr,
            stage_count,
            stages: vec,
            size: ParameterSmoother::new(sr, 15.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Number of active diffusion stages.
    #[inline(always)]
    pub fn stages(&self) -> usize {
        self.stage_count
    }

    /// Set delay-time scale (`0.25..=2.0`).
    pub fn set_size(&mut self, size: f32) {
        self.size.set_target(sanitize(size, 1.0, 0.25, 2.0));
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear all stage delay lines.
    pub fn reset(&mut self) {
        for s in &mut self.stages {
            s.reset();
        }
    }

    /// Process a 4-channel vector directly through the unitary diffusion cascade.
    #[inline]
    pub fn process_quad(&mut self, input: [f32; 4]) -> [f32; 4] {
        let input = [
            sanitize_sample(input[0]),
            sanitize_sample(input[1]),
            sanitize_sample(input[2]),
            sanitize_sample(input[3]),
        ];
        let size = self.size.process_sample();
        let mix = self.mix.process_sample();
        let mut x = input;
        for stage in &mut self.stages {
            x = stage.process(x, size);
        }
        [
            flush_denormal(input[0] * (1.0 - mix) + x[0] * mix),
            flush_denormal(input[1] * (1.0 - mix) + x[1] * mix),
            flush_denormal(input[2] * (1.0 - mix) + x[2] * mix),
            flush_denormal(input[3] * (1.0 - mix) + x[3] * mix),
        ]
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let q = self.process_quad([left, right, left * 0.70710677, -right * 0.70710677]);
        let wet_l = (q[0] + q[2]) * 0.70710677;
        let wet_r = (q[1] - q[3]) * 0.70710677;
        (wet_l, wet_r)
    }

    /// Process a stereo block in place.
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_stays_silent() {
        let mut diff = DiffusionNetwork::new(48_000.0, 4);
        for _ in 0..4_096 {
            let (l, r) = diff.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn quad_cascade_conserves_bandlimited_energy() {
        let mut diff = DiffusionNetwork::new(48_000.0, 4);
        let mut in_energy = 0.0f32;
        let mut out_energy = 0.0f32;
        let mut in_peak = 0.0f32;
        let mut out_peak = 0.0f32;
        for i in 0..8_192 {
            let s = if i < 64 {
                let w = 0.5 * (1.0 - (std::f32::consts::TAU * i as f32 / 64.0).cos());
                w * (std::f32::consts::TAU * 1_000.0 * i as f32 / 48_000.0).sin()
            } else {
                0.0
            };
            in_energy += s * s;
            in_peak = in_peak.max(s.abs());
            let y = diff.process_quad([s, 0.0, 0.0, 0.0]);
            for &v in &y {
                out_energy += v * v;
                out_peak = out_peak.max(v.abs());
            }
        }
        assert!(
            (out_energy - in_energy).abs() < 0.02 * in_energy,
            "unitary energy mismatch: in={in_energy}, out={out_energy}"
        );
        assert!(
            out_peak < in_peak * 0.7,
            "burst was not smeared: in_peak={in_peak}, out_peak={out_peak}"
        );
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut diff = DiffusionNetwork::new(48_000.0, 6);
        diff.set_size(f32::NAN);
        diff.set_mix(f32::INFINITY);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            let (l, r) = diff.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        diff.reset();
        assert_eq!(diff.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut diff = DiffusionNetwork::new(48_000.0, 4);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = diff.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
