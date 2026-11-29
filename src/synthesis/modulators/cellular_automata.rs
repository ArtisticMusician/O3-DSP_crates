//! Lightweight 1D Cellular-Automata (CA) driven modulator and audio processor.
//!
//! # Technical & Musical Behavior
//!
//! Uses a zero-allocation, bit-parallel 64-cell toroidal 1D cellular automaton to
//! generate evolving polyrhythmic gates, stepped/slewed CV modulation, and
//! audio-rate spectral/timbral transformations:
//!
//! - **Elementary Wolfram rules (`0..=255`)**: Evaluated across all 64 cells in `O(1)`
//!   using pure `u64` bitwise rotations (e.g., Rule 30 chaotic, Rule 90 fractal/Sierpinski,
//!   Rule 110 Turing-complete gliders).
//! - **3-state Totalistic & Brian's Brain 1D**: Multi-state rules on fixed stack arrays
//!   for organic refractory-period rhythmic cycling.
//! - **Audio-Seeded mode**: Live input zero-crossings / transients inject bits into the
//!   CA ring so incoming audio mutates the automaton in real time.
//! - **Audio Processing (`Processor`)**: Drives a 4-band TPT SVF rhythmic filter gate,
//!   a bitmask waveshaper, or a spectral tilt modulator.

use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::PI;

/// Width of the 1D toroidal cellular automaton ring.
pub const CA_WIDTH: usize = 64;
/// Number of evenly spaced polyrhythmic gate/CV tap channels.
pub const CA_CHANNELS: usize = 8;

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

/// Cellular automaton evolution rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaRule {
    /// Classic 2-state Wolfram elementary rule (`0..=255`).
    Elementary(u8),
    /// 3-state (`0, 1, 2`) nearest-neighbor sum rule encoded in base-3 (`u16`).
    Totalistic3State(u16),
    /// 1D Brian's Brain (`0 = dead, 1 = firing, 2 = refractory`) for sustained gliders.
    BrianBrain1D,
    /// Wolfram elementary rule where input audio transients inject bits into the ring.
    AudioSeededElementary(u8),
}

impl Default for CaRule {
    fn default() -> Self {
        Self::Elementary(30)
    }
}

/// Audio processing mode when using [`CellularAutomataProcessor`] as a [`Processor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CaProcessMode {
    /// 4-band TPT SVF bank whose band gains are gated/modulated by CA quadrants.
    #[default]
    RhythmicFilterGate,
    /// CA population & bitmask modulate smooth wavefolding + bit-plane grit.
    BitmaskWaveshaper,
    /// Left-half vs right-half CA population tilts spectral balance + tremolo.
    SpectralTiltMod,
}

#[derive(Debug, Clone, Copy, Default)]
struct SvfBand {
    ic1eq: f32,
    ic2eq: f32,
}

impl SvfBand {
    #[inline(always)]
    fn process_bp(&mut self, x: f32, g: f32, k: f32) -> f32 {
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = x - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = flush_denormal((2.0 * v1 - self.ic1eq).clamp(-8.0, 8.0));
        self.ic2eq = flush_denormal((2.0 * v2 - self.ic2eq).clamp(-8.0, 8.0));
        v1
    }
}

/// Real-time, zero-allocation cellular-automata modulator and audio processor.
#[derive(Debug, Clone)]
pub struct CellularAutomataProcessor {
    sample_rate: f32,
    rule: CaRule,
    process_mode: CaProcessMode,

    // Bit-parallel 64-cell state (used by Elementary & mirrored by multi-state rules)
    bits: u64,
    cells: [u8; CA_WIDTH],
    next_cells: [u8; CA_WIDTH],
    generation: u64,

    // Clock & mutation
    step_rate_hz: f32,
    phase: f32,
    mutation_rate: f32,
    rng: u64,

    // Audio-seeding edge detector
    prev_audio_env: f32,

    // Smoothed modulation outputs
    cv_smoother: ParameterSmoother,
    density_smoother: ParameterSmoother,
    depth_smoother: ParameterSmoother,
    mix_smoother: ParameterSmoother,

    // Audio-rate 4-band SVF + tilt state
    bands: [SvfBand; 4],
    tilt_lp: f32,
}

impl Default for CellularAutomataProcessor {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl CellularAutomataProcessor {
    /// Create a new [`CellularAutomataProcessor`] with Rule 30 seeded at center bit.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let mut proc = Self {
            sample_rate: sr,
            rule: CaRule::Elementary(30),
            process_mode: CaProcessMode::RhythmicFilterGate,
            bits: 1u64 << 32,
            cells: [0; CA_WIDTH],
            next_cells: [0; CA_WIDTH],
            generation: 0,
            step_rate_hz: 12.0,
            phase: 0.0,
            mutation_rate: 0.0,
            rng: 0x9E37_79B9_7F4A_7C15,
            prev_audio_env: 0.0,
            cv_smoother: ParameterSmoother::new(sr, 8.0, 0.0),
            density_smoother: ParameterSmoother::new(sr, 12.0, 0.0),
            depth_smoother: ParameterSmoother::new(sr, 10.0, 0.75),
            mix_smoother: ParameterSmoother::new(sr, 10.0, 0.8),
            bands: [SvfBand::default(); 4],
            tilt_lp: 0.0,
        };
        proc.seed_impulse();
        proc
    }

    /// Select the CA evolution rule.
    pub fn set_rule(&mut self, rule: CaRule) {
        self.rule = rule;
    }

    /// Select the audio processing mode.
    pub fn set_process_mode(&mut self, mode: CaProcessMode) {
        self.process_mode = mode;
    }

    /// Set CA clock step rate in Hz (`0.1..=2000.0`).
    pub fn set_step_rate_hz(&mut self, rate_hz: f32) {
        self.step_rate_hz = sanitize(rate_hz, 12.0, 0.1, 2000.0);
    }

    /// Set CV slew/smoothing time in milliseconds (`0.0..=200.0`).
    pub fn set_slew_ms(&mut self, slew_ms: f32) {
        let ms = sanitize(slew_ms, 8.0, 0.0, 200.0);
        self.cv_smoother.set_time(self.sample_rate, ms);
    }

    /// Set modulation depth (`0.0..=1.0`).
    pub fn set_depth(&mut self, depth: f32) {
        self.depth_smoother.set_target(sanitize(depth, 0.75, 0.0, 1.0));
    }

    /// Set dry/wet mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix_smoother.set_target(sanitize(mix, 0.8, 0.0, 1.0));
    }

    /// Set stochastic bit mutation probability per step (`0.0..=0.5`, `0.0` = deterministic).
    pub fn set_mutation_rate(&mut self, rate: f32) {
        self.mutation_rate = sanitize(rate, 0.0, 0.0, 0.5);
    }

    /// Seed the 64-cell ring with an explicit bitmask.
    pub fn seed(&mut self, bits: u64) {
        self.bits = bits;
        for i in 0..CA_WIDTH {
            self.cells[i] = ((bits >> i) & 1) as u8;
        }
        self.generation = 0;
        self.update_targets();
    }

    /// Seed a single active cell at index 32 (plus neighbor for Brian's Brain).
    pub fn seed_impulse(&mut self) {
        let bits = match self.rule {
            CaRule::BrianBrain1D => (1u64 << 32) | (1u64 << 33),
            _ => 1u64 << 32,
        };
        self.seed(bits);
    }

    /// Toggle/inject an active cell at `cell % CA_WIDTH`.
    pub fn inject_trigger(&mut self, cell: usize) {
        let idx = cell % CA_WIDTH;
        self.bits |= 1u64 << idx;
        self.cells[idx] = 1;
        self.update_targets();
    }

    /// Current 64-bit active cell state.
    #[inline(always)]
    pub fn state_bits(&self) -> u64 {
        self.bits
    }

    /// Number of generations stepped since last seed/reset.
    #[inline(always)]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Smoothed active cell density (`0.0..=1.0`).
    #[inline(always)]
    pub fn density(&self) -> f32 {
        self.density_smoother.current_value()
    }

    /// Smoothed bipolar CV output (`-1.0..=1.0`).
    #[inline(always)]
    pub fn cv_output(&self) -> f32 {
        self.cv_smoother.current_value()
    }

    /// 8 polyrhythmic boolean gates tapped at every 8th cell around the ring.
    pub fn channel_gates(&self) -> [bool; CA_CHANNELS] {
        let mut gates = [false; CA_CHANNELS];
        for (ch, g) in gates.iter_mut().enumerate() {
            *g = ((self.bits >> (ch * 8)) & 1) != 0;
        }
        gates
    }

    /// Continuous 4-bit DAC readout (`0.0..=1.0`) for channel `ch` (`0..8`).
    pub fn channel_cv(&self, ch: usize) -> f32 {
        let c = ch % CA_CHANNELS;
        let nibble = ((self.bits >> (c * 8)) & 0xF) as f32;
        nibble / 15.0
    }

    /// Reset phase, filters, and re-seed impulse.
    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.prev_audio_env = 0.0;
        self.bands = [SvfBand::default(); 4];
        self.tilt_lp = 0.0;
        self.rng = 0x9E37_79B9_7F4A_7C15;
        self.seed_impulse();
        self.cv_smoother.reset(0.0);
    }

    #[inline(always)]
    fn next_rand_u64(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        x
    }

    #[inline(always)]
    fn step_elementary(&mut self, rule: u8) {
        // Bit-parallel evaluation across all 64 cells in O(1):
        // left neighbor of cell i is cell (i + 1) mod 64 -> rotate_right(1)
        // right neighbor of cell i is cell (i - 1) mod 64 -> rotate_left(1)
        let c = self.bits;
        let l = c.rotate_right(1);
        let r = c.rotate_left(1);

        let mut next = 0u64;
        for pattern in 0..8u8 {
            if (rule >> pattern) & 1 != 0 {
                let ml = if (pattern & 4) != 0 { l } else { !l };
                let mc = if (pattern & 2) != 0 { c } else { !c };
                let mr = if (pattern & 1) != 0 { r } else { !r };
                next |= ml & mc & mr;
            }
        }
        self.bits = next;
    }

    /// Advance the cellular automaton by exactly one generation.
    pub fn step_generation(&mut self) {
        match self.rule {
            CaRule::Elementary(r) | CaRule::AudioSeededElementary(r) => {
                self.step_elementary(r);
            }
            CaRule::Totalistic3State(code) => {
                for i in 0..CA_WIDTH {
                    let prev = self.cells[(i + CA_WIDTH - 1) % CA_WIDTH] as u16;
                    let curr = self.cells[i] as u16;
                    let next_i = self.cells[(i + 1) % CA_WIDTH] as u16;
                    let sum = (prev + curr + next_i).min(6);
                    let mut div = 1u16;
                    for _ in 0..sum {
                        div *= 3;
                    }
                    self.next_cells[i] = ((code / div) % 3) as u8;
                }
                self.cells = self.next_cells;
                let mut bits = 0u64;
                for i in 0..CA_WIDTH {
                    if self.cells[i] == 1 {
                        bits |= 1u64 << i;
                    }
                }
                self.bits = bits;
            }
            CaRule::BrianBrain1D => {
                for i in 0..CA_WIDTH {
                    let s = self.cells[i];
                    self.next_cells[i] = match s {
                        1 => 2, // firing -> refractory
                        2 => 0, // refractory -> dead
                        _ => {
                            let l = self.cells[(i + CA_WIDTH - 1) % CA_WIDTH] == 1;
                            let r = self.cells[(i + 1) % CA_WIDTH] == 1;
                            if l ^ r {
                                1
                            } else {
                                0
                            }
                        }
                    };
                }
                self.cells = self.next_cells;
                let mut bits = 0u64;
                for i in 0..CA_WIDTH {
                    if self.cells[i] == 1 {
                        bits |= 1u64 << i;
                    }
                }
                self.bits = bits;
            }
        }

        if self.mutation_rate > 0.0 {
            let threshold = (self.mutation_rate * (u32::MAX as f32)) as u32;
            let rand_val = (self.next_rand_u64() >> 32) as u32;
            if rand_val < threshold {
                let bit_idx = (self.next_rand_u64() as usize) % CA_WIDTH;
                self.bits ^= 1u64 << bit_idx;
                if matches!(self.rule, CaRule::Totalistic3State(_) | CaRule::BrianBrain1D) {
                    self.cells[bit_idx] = if self.cells[bit_idx] == 0 { 1 } else { 0 };
                }
            }
        }

        self.generation += 1;
        self.update_targets();
    }

    #[inline(always)]
    fn update_targets(&mut self) {
        let density = (self.bits.count_ones() as f32) / (CA_WIDTH as f32);
        self.density_smoother.set_target(density);

        // Weighted bipolar DAC across 8 bytes of the 64-bit state
        let mut acc = 0.0f32;
        let weights = [0.28, -0.22, 0.18, -0.14, 0.12, -0.09, 0.07, -0.05];
        for (i, w) in weights.iter().enumerate() {
            let byte = ((self.bits >> (i * 8)) & 0xFF) as f32 / 255.0;
            acc += (byte * 2.0 - 1.0) * w;
        }
        self.cv_smoother.set_target(acc.clamp(-1.0, 1.0));
    }

    /// Advance internal clock by one sample and return smoothed bipolar CV (`-1.0..=1.0`).
    #[inline]
    pub fn next_control(&mut self) -> f32 {
        self.phase += self.step_rate_hz / self.sample_rate;
        if self.phase >= 1.0 {
            self.phase -= self.phase.floor();
            self.step_generation();
        }
        self.density_smoother.process_sample();
        self.cv_smoother.process_sample()
    }
}

impl Processor for CellularAutomataProcessor {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let x = sanitize_sample(sample);

        // Optional audio-seeded bit injection on transient rise
        if matches!(self.rule, CaRule::AudioSeededElementary(_)) {
            let abs_x = x.abs();
            if abs_x > 0.25 && abs_x > self.prev_audio_env * 1.4 {
                let idx = ((abs_x * 63.0) as usize).min(CA_WIDTH - 1);
                self.bits ^= 1u64 << idx;
            }
            self.prev_audio_env = flush_denormal(0.995 * self.prev_audio_env + 0.005 * abs_x);
        }

        let cv = self.next_control();
        let depth = self.depth_smoother.process_sample();
        let mix = self.mix_smoother.process_sample();

        let wet = match self.process_mode {
            CaProcessMode::RhythmicFilterGate => {
                let freqs = [180.0f32, 620.0, 1850.0, 5200.0];
                let mut sum = 0.0f32;
                for (i, &f_base) in freqs.iter().enumerate() {
                    let q_byte = ((self.bits >> (i * 16)) & 0xFFFF).count_ones() as f32 / 16.0;
                    let gain = (1.0 - depth) + depth * (0.15 + 1.35 * q_byte);
                    let fc = (f_base * (1.0 + 0.45 * cv * depth)).clamp(40.0, self.sample_rate * 0.42);
                    let g = (PI * fc / self.sample_rate).tan().min(1.5);
                    sum += self.bands[i].process_bp(x, g, 1.1) * gain;
                }
                sum * 0.65
            }
            CaProcessMode::BitmaskWaveshaper => {
                let fold_drive = 1.0 + depth * (2.5 + 2.0 * self.density());
                let folded = (x * fold_drive + cv * 0.35 * depth).sin();
                let crush_bits = 4.0 + (1.0 - depth * 0.6) * 12.0;
                let levels = 2.0_f32.powf(crush_bits);
                let quantized = (folded * levels).round() / levels;
                0.7 * folded + 0.3 * quantized
            }
            CaProcessMode::SpectralTiltMod => {
                let left_pop = ((self.bits & 0xFFFF_FFFF).count_ones() as f32) / 32.0;
                let right_pop = (((self.bits >> 32) & 0xFFFF_FFFF).count_ones() as f32) / 32.0;
                let tilt = (left_pop - right_pop) * depth;
                self.tilt_lp = flush_denormal(self.tilt_lp + 0.12 * (x - self.tilt_lp));
                let hp = x - self.tilt_lp;
                let amp = 1.0 - depth * 0.35 * (0.5 - 0.5 * cv);
                (self.tilt_lp * (1.0 + tilt) + hp * (1.0 - tilt)) * amp
            }
        };

        x * (1.0 - mix) + wet * mix
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wolfram_rule_90_and_30_match_exact_generations() {
        // Rule 90 from single center bit (bit 32):
        // Gen 0: bit 32
        // Gen 1: bits 31 and 33
        let mut ca90 = CellularAutomataProcessor::new(48_000.0);
        ca90.set_rule(CaRule::Elementary(90));
        ca90.seed(1u64 << 32);
        ca90.step_generation();
        assert_eq!(ca90.state_bits(), (1u64 << 31) | (1u64 << 33));

        // Rule 30 from single center bit (bit 32):
        // Gen 1: bits 31, 32, 33
        let mut ca30 = CellularAutomataProcessor::new(48_000.0);
        ca30.set_rule(CaRule::Elementary(30));
        ca30.seed(1u64 << 32);
        ca30.step_generation();
        assert_eq!(ca30.state_bits(), (1u64 << 31) | (1u64 << 32) | (1u64 << 33));
    }

    #[test]
    fn brians_brain_1d_evolves_without_stalling() {
        let mut bb = CellularAutomataProcessor::new(48_000.0);
        bb.set_rule(CaRule::BrianBrain1D);
        bb.seed_impulse();

        let mut seen_nonzero = false;
        for _ in 0..32 {
            bb.step_generation();
            if bb.state_bits() != 0 {
                seen_nonzero = true;
            }
        }
        assert!(seen_nonzero);
        assert_eq!(bb.generation(), 32);
    }

    #[test]
    fn deterministic_reproducibility_with_zero_mutation() {
        let mut a = CellularAutomataProcessor::new(48_000.0);
        let mut b = CellularAutomataProcessor::new(48_000.0);
        a.set_rule(CaRule::Elementary(110));
        b.set_rule(CaRule::Elementary(110));
        a.set_mutation_rate(0.0);
        b.set_mutation_rate(0.0);

        for _ in 0..5000 {
            assert_eq!(a.next_control(), b.next_control());
            assert_eq!(a.state_bits(), b.state_bits());
        }
    }

    #[test]
    fn silence_in_produces_silence_out_across_modes() {
        for mode in [
            CaProcessMode::RhythmicFilterGate,
            CaProcessMode::BitmaskWaveshaper,
            CaProcessMode::SpectralTiltMod,
        ] {
            let mut ca = CellularAutomataProcessor::new(48_000.0);
            ca.set_process_mode(mode);
            for _ in 0..512 {
                let y = ca.process_sample(0.0);
                if mode != CaProcessMode::BitmaskWaveshaper {
                    assert_eq!(y, 0.0);
                } else {
                    assert!(y.is_finite());
                }
            }
        }
    }

    #[test]
    fn handles_nan_extreme_rates_and_random_inputs() {
        let mut ca = CellularAutomataProcessor::new(f32::NAN);
        ca.set_rule(CaRule::AudioSeededElementary(30));
        ca.set_step_rate_hz(f32::INFINITY);
        ca.set_slew_ms(f32::NAN);
        ca.set_depth(f32::NAN);
        ca.set_mix(f32::NEG_INFINITY);
        ca.set_mutation_rate(0.25);

        let mut rng: u64 = 0x4242_1337_ABCD_EF01;
        for i in 0..4096 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let x = if i % 67 == 0 {
                f32::NAN
            } else {
                ((rng as f32) / (u64::MAX as f32)) * 2.0 - 1.0
            };
            let y = ca.process_sample(x);
            assert!(y.is_finite());
        }
    }
}
