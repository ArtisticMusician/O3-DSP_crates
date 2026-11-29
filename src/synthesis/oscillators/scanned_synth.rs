//! Scanned synthesis engine using a closed-loop mass-spring-damper mechanical ring.
//!
//! A slow mechanical network of masses, springs, dampers, and centering springs
//! evolves at a decimated control rate (`update_rate_hz`, typically 100–300 Hz),
//! while an audio-rate circular scanner reads the ring's displacement profile at
//! the requested pitch using 4-point cubic Hermite interpolation and a DC blocker.

use crate::synthesis::filters::DcBlocker;
use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::PI;

/// Default number of masses in the closed-loop mechanical ring.
pub const DEFAULT_SCANNED_NODES: usize = 64;
/// Maximum supported masses in [`ScannedSynth`] (fixed stack allocation).
pub const MAX_SCANNED_NODES: usize = 128;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-20 {
        0.0
    } else {
        x
    }
}

/// Spatial profile of the hammer strike applied to the mechanical ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HammerShape {
    #[default]
    Gaussian,
    RaisedCosine,
    Triangle,
    Impulse,
}

/// Closed-loop mass-spring-damper scanned synthesizer with zero hot-path allocations.
#[derive(Debug, Clone)]
pub struct ScannedSynth {
    sample_rate: f32,
    num_nodes: usize,

    pos: [f32; MAX_SCANNED_NODES],
    vel: [f32; MAX_SCANNED_NODES],
    mass: [f32; MAX_SCANNED_NODES],
    stiffness: [f32; MAX_SCANNED_NODES],
    damping: [f32; MAX_SCANNED_NODES],
    centering: [f32; MAX_SCANNED_NODES],

    global_stiffness: f32,
    global_damping: f32,
    global_centering: f32,
    global_mass: f32,

    update_rate_hz: f32,
    mech_phase: f32,
    scan_phase: f32,

    freq_smoother: ParameterSmoother,
    output_gain_smoother: ParameterSmoother,
    dc_blocker: DcBlocker,
}

impl Default for ScannedSynth {
    fn default() -> Self {
        Self::new(48_000.0, DEFAULT_SCANNED_NODES)
    }
}

impl ScannedSynth {
    /// Create a new scanned synthesizer with `num_nodes` (`8..=MAX_SCANNED_NODES`).
    pub fn new(sample_rate: f32, num_nodes: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let nodes = num_nodes.clamp(8, MAX_SCANNED_NODES);
        Self {
            sample_rate: sr,
            num_nodes: nodes,
            pos: [0.0; MAX_SCANNED_NODES],
            vel: [0.0; MAX_SCANNED_NODES],
            mass: [1.0; MAX_SCANNED_NODES],
            stiffness: [1.0; MAX_SCANNED_NODES],
            damping: [1.0; MAX_SCANNED_NODES],
            centering: [1.0; MAX_SCANNED_NODES],
            global_stiffness: 0.25,
            global_damping: 0.015,
            global_centering: 0.05,
            global_mass: 1.0,
            update_rate_hz: 240.0,
            mech_phase: 0.0,
            scan_phase: 0.0,
            freq_smoother: ParameterSmoother::new(sr, 5.0, 220.0),
            output_gain_smoother: ParameterSmoother::new(sr, 10.0, 0.8),
            dc_blocker: DcBlocker::new(sr, 15.0),
        }
    }

    /// Number of active nodes in the mechanical ring.
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Current displacement profile across active nodes.
    pub fn positions(&self) -> &[f32] {
        &self.pos[..self.num_nodes]
    }

    /// Set scanning pitch frequency in Hz (smoothed).
    pub fn set_frequency(&mut self, freq_hz: f32) {
        self.freq_smoother
            .set_target(sanitize(freq_hz, 220.0, 10.0, self.sample_rate * 0.45));
    }

    /// Instantly set scanning pitch frequency without smoothing.
    pub fn reset_frequency(&mut self, freq_hz: f32) {
        self.freq_smoother
            .reset(sanitize(freq_hz, 220.0, 10.0, self.sample_rate * 0.45));
    }

    /// Set neighbor spring stiffness (`0.0..=0.45`).
    pub fn set_stiffness(&mut self, stiffness: f32) {
        self.global_stiffness = sanitize(stiffness, 0.25, 0.0, 0.45);
    }

    /// Set mechanical velocity damping (`0.0..=0.5`).
    pub fn set_damping(&mut self, damping: f32) {
        self.global_damping = sanitize(damping, 0.015, 0.0, 0.5);
    }

    /// Set restoring centering spring force (`0.0..=0.45`).
    pub fn set_centering(&mut self, centering: f32) {
        self.global_centering = sanitize(centering, 0.05, 0.0, 0.45);
    }

    /// Set global mass scaling (`0.1..=10.0`).
    pub fn set_mass(&mut self, mass: f32) {
        self.global_mass = sanitize(mass, 1.0, 0.1, 10.0);
    }

    /// Set mechanical network update rate in Hz (`10.0..=2000.0`).
    pub fn set_update_rate_hz(&mut self, rate_hz: f32) {
        self.update_rate_hz = sanitize(rate_hz, 240.0, 10.0, 2000.0);
    }

    /// Set output gain (`0.0..=4.0`).
    pub fn set_output_gain(&mut self, gain: f32) {
        self.output_gain_smoother
            .set_target(sanitize(gain, 0.8, 0.0, 4.0));
    }

    /// Customize per-node mechanical weights for node `index`.
    pub fn set_node_profile(
        &mut self,
        index: usize,
        mass: f32,
        stiffness: f32,
        damping: f32,
        centering: f32,
    ) {
        if index < self.num_nodes {
            self.mass[index] = sanitize(mass, 1.0, 0.1, 10.0);
            self.stiffness[index] = sanitize(stiffness, 1.0, 0.0, 2.0);
            self.damping[index] = sanitize(damping, 1.0, 0.0, 4.0);
            self.centering[index] = sanitize(centering, 1.0, 0.0, 2.0);
        }
    }

    /// Strike the mechanical ring with a hammer at normalized `position` (`0..1`).
    pub fn strike(&mut self, position: f32, width: f32, strength: f32, shape: HammerShape) {
        let pos_norm = sanitize(position, 0.25, 0.0, 1.0);
        let w = sanitize(width, 0.15, 0.01, 0.5);
        let amp = sanitize(strength, 0.8, -4.0, 4.0);
        let n = self.num_nodes as f32;

        for i in 0..self.num_nodes {
            let p = i as f32 / n;
            let mut d = (p - pos_norm).abs();
            if d > 0.5 {
                d = 1.0 - d;
            }
            let weight = match shape {
                HammerShape::Gaussian => (-0.5 * (d / w).powi(2)).exp(),
                HammerShape::RaisedCosine => {
                    if d <= w {
                        0.5 * (1.0 + (PI * d / w).cos())
                    } else {
                        0.0
                    }
                }
                HammerShape::Triangle => (1.0 - d / w).max(0.0),
                HammerShape::Impulse => {
                    let target = (pos_norm * n).round() as usize % self.num_nodes;
                    if i == target { 1.0 } else { 0.0 }
                }
            };
            self.vel[i] = (self.vel[i] + amp * weight).clamp(-4.0, 4.0);
        }
    }

    /// Apply a continuous external force at normalized `position` (`0..1`).
    pub fn excite_continuous(&mut self, position: f32, force: f32) {
        let pos_norm = sanitize(position, 0.25, 0.0, 1.0);
        let idx = ((pos_norm * self.num_nodes as f32).floor() as usize) % self.num_nodes;
        let f = sanitize(force, 0.0, -2.0, 2.0);
        self.vel[idx] = (self.vel[idx] + f).clamp(-4.0, 4.0);
    }

    /// Reset all node positions, velocities, scanner phase, and DC blocker.
    pub fn reset(&mut self) {
        self.pos.fill(0.0);
        self.vel.fill(0.0);
        self.mech_phase = 0.0;
        self.scan_phase = 0.0;
        self.dc_blocker.reset();
    }

    #[inline(always)]
    fn step_mechanics(&mut self) {
        let n = self.num_nodes;
        for i in 0..n {
            let left = if i == 0 { n - 1 } else { i - 1 };
            let right = if i + 1 == n { 0 } else { i + 1 };

            let k = (self.global_stiffness * self.stiffness[i]).min(0.45);
            let c = (self.global_centering * self.centering[i]).min(0.45);
            let d = (self.global_damping * self.damping[i]).min(0.9);
            let m = (self.global_mass * self.mass[i]).max(0.1);

            let spring_force = k * (self.pos[left] + self.pos[right] - 2.0 * self.pos[i]);
            let center_force = -c * self.pos[i];
            let acc = (spring_force + center_force) / m;

            let v = ((self.vel[i] + acc) * (1.0 - d)).clamp(-4.0, 4.0);
            self.vel[i] = flush_denormal(v);
        }
        for i in 0..n {
            let p = (self.pos[i] + self.vel[i]).clamp(-4.0, 4.0);
            self.pos[i] = flush_denormal(p);
        }
    }

    /// Compute the next mono sample.
    #[inline(always)]
    pub fn next_sample(&mut self) -> f32 {
        let freq = self.freq_smoother.process_sample();
        let gain = self.output_gain_smoother.process_sample();

        self.mech_phase += self.update_rate_hz / self.sample_rate;
        while self.mech_phase >= 1.0 {
            self.mech_phase -= 1.0;
            self.step_mechanics();
        }

        let n = self.num_nodes;
        let f_idx = self.scan_phase * n as f32;
        let i1 = (f_idx.floor() as usize) % n;
        let frac = f_idx - f_idx.floor();
        let i0 = if i1 == 0 { n - 1 } else { i1 - 1 };
        let i2 = (i1 + 1) % n;
        let i3 = (i1 + 2) % n;

        let raw = HermiteInterpolator::interpolate(
            self.pos[i0],
            self.pos[i1],
            self.pos[i2],
            self.pos[i3],
            frac,
        );

        self.scan_phase += freq / self.sample_rate;
        if self.scan_phase >= 1.0 {
            self.scan_phase -= self.scan_phase.floor();
        }

        self.dc_blocker.process(raw) * gain
    }

    /// Fill an output buffer with scanned samples.
    pub fn process_block(&mut self, output: &mut [f32]) {
        for sample in output.iter_mut() {
            *sample = self.next_sample();
        }
    }
}

impl Processor for ScannedSynth {
    #[inline(always)]
    fn process_sample(&mut self, _sample: f32) -> f32 {
        self.next_sample()
    }

    fn process_block(&mut self, buffer: &mut [f32]) {
        self.process_block(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silent_before_strike_and_rings_at_pitch_after_strike() {
        let sr = 48_000.0;
        let mut synth = ScannedSynth::new(sr, 64);
        synth.reset_frequency(220.0);
        assert_eq!(synth.next_sample(), 0.0);

        synth.strike(0.25, 0.15, 0.9, HammerShape::Gaussian);
        synth.set_damping(0.002);

        // Let initial transient settle for a few ms
        for _ in 0..480 {
            let s = synth.next_sample();
            assert!(s.is_finite());
        }

        let mut crossings = 0usize;
        let mut prev = synth.next_sample();
        for _ in 0..24_000 - 1 {
            let cur = synth.next_sample();
            assert!(cur.is_finite());
            if prev <= 0.0 && cur > 0.0 {
                crossings += 1;
            }
            prev = cur;
        }
        let measured = crossings as f32 * 2.0;
        assert!(
            (measured - 220.0).abs() < 15.0,
            "expected ~220 Hz, measured {measured} Hz"
        );
    }

    #[test]
    fn dc_blocker_removes_asymmetric_strike_offset() {
        let sr = 48_000.0;
        let mut synth = ScannedSynth::new(sr, 32);
        synth.set_stiffness(0.1);
        synth.set_centering(0.02);
        synth.set_damping(0.001);
        synth.strike(0.5, 0.4, 1.0, HammerShape::RaisedCosine);

        for _ in 0..24_000 {
            synth.next_sample();
        }
        let mut sum = 0.0f32;
        for _ in 0..48_000 {
            sum += synth.next_sample();
        }
        let mean = (sum / 48_000.0).abs();
        assert!(mean < 0.05, "residual DC too large: {mean}");
    }

    #[test]
    fn extreme_nan_and_randomized_stress_stay_finite() {
        let sr = 48_000.0;
        let mut synth = ScannedSynth::new(sr, 48);
        synth.set_frequency(f32::NAN);
        synth.set_stiffness(f32::INFINITY);
        synth.set_centering(f32::NEG_INFINITY);
        synth.set_damping(f32::NAN);
        synth.strike(f32::NAN, f32::INFINITY, f32::NAN, HammerShape::Gaussian);

        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0);
            if i % 512 == 0 {
                synth.set_frequency(40.0 + r * 2000.0);
                synth.strike(r, 0.1 + r * 0.4, 0.2 + r * 0.8, HammerShape::Impulse);
            }
            let s = synth.next_sample();
            assert!(s.is_finite() && s.abs() < 16.0, "unstable at {i}: {s}");
        }
    }
}
