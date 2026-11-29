//! 6-operator DX-style Phase Modulation (FM) synthesizer engine.
//!
//! Supports 8 classic DX-style routing topologies ([`FmAlgorithm`]), operator 6
//! self-feedback with a 2-sample averaging stability filter to suppress period-2
//! limit-cycle oscillation at high feedback, per-operator ADSR envelopes, ratios,
//! detune, modulation index, and zero-allocation voice processing.

use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::TAU;

/// Number of operators in [`AdvancedFmSynth`].
pub const NUM_FM_OPERATORS: usize = 6;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

/// Classic 6-operator DX-style routing topologies.
///
/// Operators are indexed `0..6` (corresponding to OP1..OP6). Evaluation runs
/// from operator 5 down to operator 0, so higher-indexed operators can modulate
/// lower-indexed operators without cycle lag, and operator 5 (OP6) carries the
/// stabilized self-feedback loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FmAlgorithm {
    /// Two 3-op stacks in parallel: (5->4->3) + (2->1->0). Carriers: 0, 3.
    #[default]
    Stack2x3,
    /// Two 2-op stacks + 2-op carrier: (5->4->3) + (2->1) + 0? No: (5->4) + (3->2) + (1->0) is TriplePairs.
    /// Dual 3-op/2-op split: (5->4->3) + (2->0) + (1->0). Carriers: 0, 3.
    DualStacks,
    /// Three independent 2-op pairs: (5->4) + (3->2) + (1->0). Carriers: 0, 2, 4.
    TriplePairs,
    /// Three parallel modulators into two carriers: (5->3, 4->3) + (2->0, 1->0). Carriers: 0, 3.
    ParallelModToCarrier,
    /// Branched tree into single carrier 0: (5->4->2->0), (3->1->0). Carrier: 0.
    BranchedTree,
    /// Full 6-op serial stack: 5->4->3->2->1->0. Carrier: 0.
    SixStack,
    /// Pure additive organ: all 6 operators are carriers summed in parallel.
    OrganAdditive,
    /// Electric piano / bell: (5->4->3) + (2->1) + 0. Carriers: 0, 1, 3.
    ElectricPiano,
}

/// Per-operator ADSR envelope parameters in milliseconds and linear sustain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FmEnvelopeParams {
    pub attack_ms: f32,
    pub decay_ms: f32,
    pub sustain: f32,
    pub release_ms: f32,
}

impl Default for FmEnvelopeParams {
    fn default() -> Self {
        Self {
            attack_ms: 5.0,
            decay_ms: 250.0,
            sustain: 0.7,
            release_ms: 150.0,
        }
    }
}

/// Configuration for a single FM operator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FmOperatorParams {
    /// Frequency ratio relative to the note fundamental (when `fixed_freq_hz` is `None`).
    pub ratio: f32,
    /// Linear frequency detune in Hz.
    pub detune_hz: f32,
    /// Output level multiplier (`0.0..=2.0`).
    pub level: f32,
    /// Phase modulation depth in radians when acting as a modulator (`0.0..=12.0`).
    pub mod_index: f32,
    /// Optional fixed frequency in Hz (ignores note pitch when `Some`).
    pub fixed_freq_hz: Option<f32>,
    /// Per-operator ADSR envelope.
    pub envelope: FmEnvelopeParams,
}

impl Default for FmOperatorParams {
    fn default() -> Self {
        Self {
            ratio: 1.0,
            detune_hz: 0.0,
            level: 1.0,
            mod_index: 1.5,
            fixed_freq_hz: None,
            envelope: FmEnvelopeParams::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum EnvStage {
    #[default]
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

#[derive(Debug, Clone, Copy, Default)]
struct OperatorState {
    phase: f32,
    prev_out1: f32,
    prev_out2: f32,
    env_stage: EnvStage,
    env_level: f32,
}

impl OperatorState {
    fn reset(&mut self) {
        self.phase = 0.0;
        self.prev_out1 = 0.0;
        self.prev_out2 = 0.0;
        self.env_stage = EnvStage::Idle;
        self.env_level = 0.0;
    }

    #[inline(always)]
    fn step_envelope(&mut self, env: &FmEnvelopeParams, sample_rate: f32) -> f32 {
        match self.env_stage {
            EnvStage::Idle => {
                self.env_level = 0.0;
            }
            EnvStage::Attack => {
                let atk_samples = (env.attack_ms * 0.001 * sample_rate).max(1.0);
                self.env_level += 1.0 / atk_samples;
                if self.env_level >= 1.0 {
                    self.env_level = 1.0;
                    self.env_stage = EnvStage::Decay;
                }
            }
            EnvStage::Decay => {
                let dec_samples = (env.decay_ms * 0.001 * sample_rate).max(1.0);
                let coef = (-4.6 / dec_samples).exp();
                self.env_level = env.sustain + coef * (self.env_level - env.sustain);
                if (self.env_level - env.sustain).abs() < 1e-4 {
                    self.env_level = env.sustain;
                    self.env_stage = EnvStage::Sustain;
                }
            }
            EnvStage::Sustain => {
                self.env_level = env.sustain;
            }
            EnvStage::Release => {
                let rel_samples = (env.release_ms * 0.001 * sample_rate).max(1.0);
                let coef = (-4.6 / rel_samples).exp();
                self.env_level *= coef;
                if self.env_level < 1e-5 {
                    self.env_level = 0.0;
                    self.env_stage = EnvStage::Idle;
                }
            }
        }
        self.env_level
    }
}

/// 6-operator DX-style FM synthesizer with zero-allocation voice processing.
#[derive(Debug, Clone)]
pub struct AdvancedFmSynth {
    sample_rate: f32,
    algorithm: FmAlgorithm,
    params: [FmOperatorParams; NUM_FM_OPERATORS],
    states: [OperatorState; NUM_FM_OPERATORS],
    freq_smoother: ParameterSmoother,
    feedback_smoother: ParameterSmoother,
    master_level_smoother: ParameterSmoother,
    velocity: f32,
}

impl Default for AdvancedFmSynth {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl AdvancedFmSynth {
    /// Create a new 6-operator FM synthesizer at `sample_rate`.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let mut params = [FmOperatorParams::default(); NUM_FM_OPERATORS];
        // Sensible default ratios for musical DX-style richness
        params[1].ratio = 2.0;
        params[2].ratio = 1.0;
        params[3].ratio = 1.0;
        params[4].ratio = 3.0;
        params[5].ratio = 1.0;
        params[5].mod_index = 2.0;

        Self {
            sample_rate: sr,
            algorithm: FmAlgorithm::Stack2x3,
            params,
            states: [OperatorState::default(); NUM_FM_OPERATORS],
            freq_smoother: ParameterSmoother::new(sr, 5.0, 440.0),
            feedback_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            master_level_smoother: ParameterSmoother::new(sr, 10.0, 0.8),
            velocity: 1.0,
        }
    }

    /// Trigger a note-on event, starting all 6 operator envelopes.
    pub fn note_on(&mut self, freq_hz: f32, velocity: f32) {
        let f = sanitize(freq_hz, 440.0, 1.0, self.sample_rate * 0.45);
        self.freq_smoother.reset(f);
        self.velocity = sanitize(velocity, 1.0, 0.0, 1.0);
        for state in &mut self.states {
            state.phase = 0.0;
            state.prev_out1 = 0.0;
            state.prev_out2 = 0.0;
            state.env_stage = EnvStage::Attack;
            state.env_level = 0.0;
        }
    }

    /// Trigger a note-off event, transitioning active operators to release.
    pub fn note_off(&mut self) {
        for state in &mut self.states {
            if state.env_stage != EnvStage::Idle {
                state.env_stage = EnvStage::Release;
            }
        }
    }

    /// Set fundamental frequency (smoothed).
    pub fn set_frequency(&mut self, freq_hz: f32) {
        self.freq_smoother
            .set_target(sanitize(freq_hz, 440.0, 1.0, self.sample_rate * 0.45));
    }

    /// Instantly set fundamental frequency without smoothing.
    pub fn reset_frequency(&mut self, freq_hz: f32) {
        self.freq_smoother
            .reset(sanitize(freq_hz, 440.0, 1.0, self.sample_rate * 0.45));
    }

    /// Select the 6-operator routing algorithm.
    pub fn set_algorithm(&mut self, algorithm: FmAlgorithm) {
        self.algorithm = algorithm;
    }

    /// Set operator 6 (index 5) self-feedback amount (`0.0..=1.0`).
    pub fn set_feedback(&mut self, feedback: f32) {
        self.feedback_smoother
            .set_target(sanitize(feedback, 0.0, 0.0, 1.0));
    }

    /// Set master output level (`0.0..=2.0`).
    pub fn set_master_level(&mut self, level: f32) {
        self.master_level_smoother
            .set_target(sanitize(level, 0.8, 0.0, 2.0));
    }

    /// Replace all parameters for operator `index` (`0..6`).
    pub fn set_operator(&mut self, index: usize, mut op: FmOperatorParams) {
        if let Some(slot) = self.params.get_mut(index) {
            op.ratio = sanitize(op.ratio, 1.0, 0.0625, 32.0);
            op.detune_hz = sanitize(op.detune_hz, 0.0, -100.0, 100.0);
            op.level = sanitize(op.level, 1.0, 0.0, 2.0);
            op.mod_index = sanitize(op.mod_index, 1.0, 0.0, 12.0);
            op.fixed_freq_hz = op
                .fixed_freq_hz
                .map(|f| sanitize(f, 440.0, 0.5, self.sample_rate * 0.45));
            op.envelope.attack_ms = sanitize(op.envelope.attack_ms, 5.0, 0.1, 10_000.0);
            op.envelope.decay_ms = sanitize(op.envelope.decay_ms, 250.0, 0.1, 10_000.0);
            op.envelope.sustain = sanitize(op.envelope.sustain, 0.7, 0.0, 1.0);
            op.envelope.release_ms = sanitize(op.envelope.release_ms, 150.0, 0.1, 20_000.0);
            *slot = op;
        }
    }

    /// Read parameters for operator `index` (`0..6`).
    pub fn operator(&self, index: usize) -> Option<&FmOperatorParams> {
        self.params.get(index)
    }

    /// Set ratio for operator `index`.
    pub fn set_operator_ratio(&mut self, index: usize, ratio: f32) {
        if let Some(op) = self.params.get_mut(index) {
            op.ratio = sanitize(ratio, 1.0, 0.0625, 32.0);
        }
    }

    /// Set detune in Hz for operator `index`.
    pub fn set_operator_detune(&mut self, index: usize, detune_hz: f32) {
        if let Some(op) = self.params.get_mut(index) {
            op.detune_hz = sanitize(detune_hz, 0.0, -100.0, 100.0);
        }
    }

    /// Set output level for operator `index`.
    pub fn set_operator_level(&mut self, index: usize, level: f32) {
        if let Some(op) = self.params.get_mut(index) {
            op.level = sanitize(level, 1.0, 0.0, 2.0);
        }
    }

    /// Set modulation index (radians) for operator `index`.
    pub fn set_operator_mod_index(&mut self, index: usize, mod_index: f32) {
        if let Some(op) = self.params.get_mut(index) {
            op.mod_index = sanitize(mod_index, 1.0, 0.0, 12.0);
        }
    }

    /// Set ADSR envelope for operator `index`.
    pub fn set_operator_envelope(&mut self, index: usize, mut envelope: FmEnvelopeParams) {
        if let Some(op) = self.params.get_mut(index) {
            envelope.attack_ms = sanitize(envelope.attack_ms, 5.0, 0.1, 10_000.0);
            envelope.decay_ms = sanitize(envelope.decay_ms, 250.0, 0.1, 10_000.0);
            envelope.sustain = sanitize(envelope.sustain, 0.7, 0.0, 1.0);
            envelope.release_ms = sanitize(envelope.release_ms, 150.0, 0.1, 20_000.0);
            op.envelope = envelope;
        }
    }

    /// Returns `true` if any operator envelope is still active.
    pub fn is_active(&self) -> bool {
        self.states
            .iter()
            .any(|s| s.env_stage != EnvStage::Idle)
    }

    /// Reset all operator phases, feedback history, and envelopes.
    pub fn reset(&mut self) {
        for state in &mut self.states {
            state.reset();
        }
    }

    #[inline(always)]
    fn eval_operator(&mut self, idx: usize, base_freq: f32, pm_radians: f32) -> f32 {
        let p = &self.params[idx];
        let sr = self.sample_rate;
        let freq = match p.fixed_freq_hz {
            Some(f) => f + p.detune_hz,
            None => base_freq * p.ratio + p.detune_hz,
        }
        .max(0.1)
        .min(sr * 0.49);

        let st = &mut self.states[idx];
        let env = st.step_envelope(&p.envelope, sr);
        let phase_rad = st.phase * TAU + pm_radians;
        let raw = phase_rad.sin();
        let out = raw * env * p.level;

        st.prev_out2 = st.prev_out1;
        st.prev_out1 = out;

        st.phase += freq / sr;
        if st.phase >= 1.0 {
            st.phase -= st.phase.floor();
        }
        out
    }

    /// Compute the next mono sample.
    #[inline(always)]
    pub fn next_sample(&mut self) -> f32 {
        let base_freq = self.freq_smoother.process_sample();
        let feedback = self.feedback_smoother.process_sample();
        let master = self.master_level_smoother.process_sample();

        // Operator 5 (OP6) self-feedback with 2-sample averaging stability filter
        let fb_avg = 0.5 * (self.states[5].prev_out1 + self.states[5].prev_out2);
        let fb_rad = fb_avg * feedback * 1.5;

        let o5 = self.eval_operator(5, base_freq, fb_rad);
        let m5 = o5 * self.params[5].mod_index;

        let out = match self.algorithm {
            FmAlgorithm::Stack2x3 => {
                let o4 = self.eval_operator(4, base_freq, m5);
                let o3 = self.eval_operator(3, base_freq, o4 * self.params[4].mod_index);
                let o2 = self.eval_operator(2, base_freq, 0.0);
                let o1 = self.eval_operator(1, base_freq, o2 * self.params[2].mod_index);
                let o0 = self.eval_operator(0, base_freq, o1 * self.params[1].mod_index);
                (o0 + o3) * std::f32::consts::FRAC_1_SQRT_2
            }
            FmAlgorithm::DualStacks => {
                let o4 = self.eval_operator(4, base_freq, m5);
                let o3 = self.eval_operator(3, base_freq, o4 * self.params[4].mod_index);
                let o2 = self.eval_operator(2, base_freq, 0.0);
                let o1 = self.eval_operator(1, base_freq, 0.0);
                let pm0 = o2 * self.params[2].mod_index + o1 * self.params[1].mod_index;
                let o0 = self.eval_operator(0, base_freq, pm0);
                (o0 + o3) * std::f32::consts::FRAC_1_SQRT_2
            }
            FmAlgorithm::TriplePairs => {
                let o4 = self.eval_operator(4, base_freq, m5);
                let o3 = self.eval_operator(3, base_freq, 0.0);
                let o2 = self.eval_operator(2, base_freq, o3 * self.params[3].mod_index);
                let o1 = self.eval_operator(1, base_freq, 0.0);
                let o0 = self.eval_operator(0, base_freq, o1 * self.params[1].mod_index);
                (o0 + o2 + o4) * (1.0 / 3.0_f32.sqrt())
            }
            FmAlgorithm::ParallelModToCarrier => {
                let o4 = self.eval_operator(4, base_freq, 0.0);
                let o3 = self.eval_operator(3, base_freq, m5 + o4 * self.params[4].mod_index);
                let o2 = self.eval_operator(2, base_freq, 0.0);
                let o1 = self.eval_operator(1, base_freq, 0.0);
                let o0 = self.eval_operator(
                    0,
                    base_freq,
                    o2 * self.params[2].mod_index + o1 * self.params[1].mod_index,
                );
                (o0 + o3) * std::f32::consts::FRAC_1_SQRT_2
            }
            FmAlgorithm::BranchedTree => {
                let o4 = self.eval_operator(4, base_freq, m5);
                let o3 = self.eval_operator(3, base_freq, 0.0);
                let o2 = self.eval_operator(2, base_freq, o4 * self.params[4].mod_index);
                let o1 = self.eval_operator(1, base_freq, o3 * self.params[3].mod_index);
                self.eval_operator(
                    0,
                    base_freq,
                    o2 * self.params[2].mod_index + o1 * self.params[1].mod_index,
                )
            }
            FmAlgorithm::SixStack => {
                let o4 = self.eval_operator(4, base_freq, m5);
                let o3 = self.eval_operator(3, base_freq, o4 * self.params[4].mod_index);
                let o2 = self.eval_operator(2, base_freq, o3 * self.params[3].mod_index);
                let o1 = self.eval_operator(1, base_freq, o2 * self.params[2].mod_index);
                self.eval_operator(0, base_freq, o1 * self.params[1].mod_index)
            }
            FmAlgorithm::OrganAdditive => {
                let o4 = self.eval_operator(4, base_freq, 0.0);
                let o3 = self.eval_operator(3, base_freq, 0.0);
                let o2 = self.eval_operator(2, base_freq, 0.0);
                let o1 = self.eval_operator(1, base_freq, 0.0);
                let o0 = self.eval_operator(0, base_freq, 0.0);
                (o0 + o1 + o2 + o3 + o4 + o5) * (1.0 / 6.0_f32.sqrt())
            }
            FmAlgorithm::ElectricPiano => {
                let o4 = self.eval_operator(4, base_freq, m5);
                let o3 = self.eval_operator(3, base_freq, o4 * self.params[4].mod_index);
                let o2 = self.eval_operator(2, base_freq, 0.0);
                let o1 = self.eval_operator(1, base_freq, o2 * self.params[2].mod_index);
                let o0 = self.eval_operator(0, base_freq, 0.0);
                (o0 + o1 + o3) * (1.0 / 3.0_f32.sqrt())
            }
        };

        out * self.velocity * master
    }

    /// Fill an output buffer with synthesized FM samples.
    pub fn process_block(&mut self, output: &mut [f32]) {
        for sample in output.iter_mut() {
            *sample = self.next_sample();
        }
    }
}

impl Processor for AdvancedFmSynth {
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
    fn pure_carrier_matches_requested_frequency() {
        let sr = 48_000.0;
        let mut fm = AdvancedFmSynth::new(sr);
        fm.set_algorithm(FmAlgorithm::OrganAdditive);
        for i in 1..NUM_FM_OPERATORS {
            fm.set_operator_level(i, 0.0);
        }
        fm.set_operator_envelope(
            0,
            FmEnvelopeParams {
                attack_ms: 0.1,
                decay_ms: 100.0,
                sustain: 1.0,
                release_ms: 50.0,
            },
        );
        fm.note_on(440.0, 1.0);

        // Skip attack transient
        for _ in 0..480 {
            fm.next_sample();
        }

        let mut crossings = 0usize;
        let mut prev = fm.next_sample();
        for _ in 0..48_000 - 1 {
            let cur = fm.next_sample();
            if prev <= 0.0 && cur > 0.0 {
                crossings += 1;
            }
            prev = cur;
        }
        assert!(
            (crossings as f32 - 440.0).abs() < 3.0,
            "expected ~440 Hz, got {crossings}"
        );
    }

    #[test]
    fn feedback_stays_stable_and_adds_harmonics() {
        let sr = 48_000.0;
        let measure_odd_harmonic = |fb: f32| -> f32 {
            let mut fm = AdvancedFmSynth::new(sr);
            fm.set_algorithm(FmAlgorithm::SixStack);
            for i in 0..5 {
                fm.set_operator_level(i, 1.0);
                fm.set_operator_mod_index(i, 0.0);
            }
            // Route OP6 (idx 5) directly as carrier via OrganAdditive to test self-feedback
            fm.set_algorithm(FmAlgorithm::OrganAdditive);
            for i in 0..5 {
                fm.set_operator_level(i, 0.0);
            }
            fm.set_operator_level(5, 1.0);
            fm.set_feedback(fb);
            fm.note_on(220.0, 1.0);

            for _ in 0..2400 {
                let s = fm.next_sample();
                assert!(s.is_finite());
            }

            let n = 4096;
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for i in 0..n {
                let s = fm.next_sample();
                assert!(s.is_finite() && s.abs() <= 2.0);
                let ang = TAU * 660.0 * i as f32 / sr;
                re += s * ang.cos();
                im -= s * ang.sin();
            }
            (re * re + im * im).sqrt() / n as f32
        };

        let no_fb = measure_odd_harmonic(0.0);
        let max_fb = measure_odd_harmonic(1.0);
        assert!(no_fb < 0.005, "pure sine had unexpected 3rd harmonic {no_fb}");
        assert!(max_fb > 0.015, "feedback=1.0 should enrich harmonics: {max_fb}");
    }

    #[test]
    fn adsr_lifecycle_completes_to_idle() {
        let sr = 48_000.0;
        let mut fm = AdvancedFmSynth::new(sr);
        for i in 0..NUM_FM_OPERATORS {
            fm.set_operator_envelope(
                i,
                FmEnvelopeParams {
                    attack_ms: 2.0,
                    decay_ms: 5.0,
                    sustain: 0.6,
                    release_ms: 5.0,
                },
            );
        }
        assert!(!fm.is_active());
        fm.note_on(330.0, 1.0);
        assert!(fm.is_active());
        for _ in 0..1000 {
            fm.next_sample();
        }
        fm.note_off();
        for _ in 0..4800 {
            fm.next_sample();
        }
        assert!(!fm.is_active(), "voice should return to Idle after release");
        assert_eq!(fm.next_sample(), 0.0);
    }

    #[test]
    fn algorithms_produce_distinct_outputs_and_sanitize_nan() {
        let mut a = AdvancedFmSynth::new(48_000.0);
        let mut b = AdvancedFmSynth::new(48_000.0);
        a.set_algorithm(FmAlgorithm::SixStack);
        b.set_algorithm(FmAlgorithm::OrganAdditive);
        a.set_feedback(f32::NAN);
        a.set_frequency(f32::INFINITY);
        a.note_on(220.0, 1.0);
        b.note_on(220.0, 1.0);

        let mut diff = 0.0f32;
        for _ in 0..1024 {
            let sa = a.next_sample();
            let sb = b.next_sample();
            assert!(sa.is_finite() && sb.is_finite());
            diff += (sa - sb).abs();
        }
        assert!(diff > 1.0, "distinct algorithms should produce different waveforms");
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut fm = AdvancedFmSynth::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        fm.note_on(220.0, 0.9);
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0);
            if i % 512 == 0 {
                fm.set_frequency(55.0 + r * 2000.0);
                fm.set_feedback(r);
            }
            let s = fm.next_sample();
            assert!(s.is_finite() && s.abs() < 32.0, "unstable at {i}: {s}");
        }
    }
}
