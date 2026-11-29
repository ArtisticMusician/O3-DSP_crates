//! Buchla-style Low-Pass Gate (LPG) combining a resonant 2-pole TPT low-pass filter
//! and a nonlinear VCA driven by a shared asymmetric CdS vactrol envelope.
//!
//! # Technical & Musical Behavior
//!
//! Classic West-Coast low-pass gates (such as the Buchla 292) use cadmium-sulfide (CdS)
//! vactrols—an LED optically coupled to a photoresistor—to control both cutoff frequency
//! and amplitude simultaneously. Vactrols exhibit an asymmetric response: a fast LED
//! turn-on followed by a smooth, organic dual-stage decay (an initial rapid drop
//! followed by a lingering resistive tail).
//!
//! Crucially, the filter's resonance **collapses as the gate closes**, preventing
//! infinite high-Q ringing and producing the signature woody, percussive "bongo/plucked"
//! decay when pinged or struck.
//!
//! This module supports both:
//! - **Audio processing** via [`Processor`], [`LowPassGate::process_sample_with_cv`],
//!   and [`LowPassGate::process_block_with_cv`].
//! - **Standalone percussive synthesis** via [`LowPassGate::strike`] /
//!   [`LowPassGate::ping`] and [`LowPassGate::next_sample`].

use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::PI;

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

/// Operating mode of the Buchla-style [`LowPassGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LpgMode {
    /// Filter-only mode: vactrol modulates cutoff and collapsing resonance,
    /// while the VCA stage remains fully open (unity).
    LowPass,
    /// VCA-only mode: filter is bypassed and vactrol drives the nonlinear VCA.
    Vca,
    /// Combined Low-Pass + VCA mode (classic Buchla 292 "Both" behavior).
    #[default]
    Both,
}

/// Preset CdS vactrol response curves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VactrolResponse {
    /// Snappy, tight percussive response (~1.5 ms attack, ~110 ms decay).
    Fast,
    /// Classic Buchla 292-style organic response (~2.5 ms attack, ~260 ms decay).
    #[default]
    Classic292,
    /// Long, syrupy photoresistor tail (~5.0 ms attack, ~650 ms decay).
    SlowOrganic,
}

/// Real-time, zero-allocation Buchla-style Low-Pass Gate.
#[derive(Debug, Clone, Copy)]
pub struct LowPassGate {
    sample_rate: f32,
    mode: LpgMode,

    // Vactrol timing & state
    attack_ms: f32,
    decay_ms: f32,
    attack_coef: f32,
    fast_decay_coef: f32,
    slow_decay_coef: f32,
    vactrol_fast: f32,
    vactrol_slow: f32,
    vactrol_level: f32,

    // Control inputs
    gate_high: bool,
    cv_input: f32,
    offset_smoother: ParameterSmoother,
    ping_impulse: f32,
    ping_decay_coef: f32,

    // Filter & VCA parameters
    min_cutoff_smoother: ParameterSmoother,
    max_cutoff_smoother: ParameterSmoother,
    resonance_smoother: ParameterSmoother,
    resonance_collapse: f32,
    drive_smoother: ParameterSmoother,
    current_cutoff_hz: f32,

    // 2-pole TPT / ZDF SVF integrator states
    ic1eq: f32,
    ic2eq: f32,
}

impl Default for LowPassGate {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl LowPassGate {
    /// Create a new [`LowPassGate`] at `sample_rate` with `Classic292` response in `Both` mode.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let mut lpg = Self {
            sample_rate: sr,
            mode: LpgMode::Both,
            attack_ms: 2.5,
            decay_ms: 260.0,
            attack_coef: 0.0,
            fast_decay_coef: 0.0,
            slow_decay_coef: 0.0,
            vactrol_fast: 0.0,
            vactrol_slow: 0.0,
            vactrol_level: 0.0,
            gate_high: false,
            cv_input: 0.0,
            offset_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            ping_impulse: 0.0,
            ping_decay_coef: (-1.0 / (0.00035 * sr)).exp(),
            min_cutoff_smoother: ParameterSmoother::new(sr, 15.0, 35.0),
            max_cutoff_smoother: ParameterSmoother::new(sr, 15.0, (14_000.0_f32).min(sr * 0.45)),
            resonance_smoother: ParameterSmoother::new(sr, 15.0, 0.45),
            resonance_collapse: 0.88,
            drive_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
            current_cutoff_hz: 35.0,
            ic1eq: 0.0,
            ic2eq: 0.0,
        };
        lpg.update_vactrol_coeffs();
        lpg
    }

    /// Set the operating mode (`LowPass`, `Vca`, or `Both`).
    pub fn set_mode(&mut self, mode: LpgMode) {
        self.mode = mode;
    }

    /// Current operating mode.
    pub fn mode(&self) -> LpgMode {
        self.mode
    }

    /// Apply a preset CdS vactrol timing response.
    pub fn set_vactrol_response(&mut self, response: VactrolResponse) {
        let (atk, dec) = match response {
            VactrolResponse::Fast => (1.5, 110.0),
            VactrolResponse::Classic292 => (2.5, 260.0),
            VactrolResponse::SlowOrganic => (5.0, 650.0),
        };
        self.attack_ms = atk;
        self.decay_ms = dec;
        self.update_vactrol_coeffs();
    }

    /// Set LED attack time in milliseconds (`0.2..=100.0`).
    pub fn set_attack_ms(&mut self, attack_ms: f32) {
        self.attack_ms = sanitize(attack_ms, 2.5, 0.2, 100.0);
        self.update_vactrol_coeffs();
    }

    /// Set CdS decay time in milliseconds (`10.0..=5000.0`).
    pub fn set_decay_ms(&mut self, decay_ms: f32) {
        self.decay_ms = sanitize(decay_ms, 260.0, 10.0, 5000.0);
        self.update_vactrol_coeffs();
    }

    /// Set minimum and maximum cutoff frequencies in Hz (`10.0..=0.45*sr`).
    pub fn set_cutoff_range(&mut self, min_hz: f32, max_hz: f32) {
        let nyquist = self.sample_rate * 0.45;
        let lo = sanitize(min_hz, 35.0, 10.0, nyquist * 0.9);
        let hi = sanitize(max_hz, 14_000.0, lo + 10.0, nyquist);
        self.min_cutoff_smoother.set_target(lo);
        self.max_cutoff_smoother.set_target(hi);
    }

    /// Set filter resonance (`0.0..=0.98`, where higher values approach self-oscillation).
    pub fn set_resonance(&mut self, resonance: f32) {
        self.resonance_smoother
            .set_target(sanitize(resonance, 0.45, 0.0, 0.98));
    }

    /// Set how strongly resonance collapses as the gate closes (`0.0..=1.0`).
    pub fn set_resonance_collapse(&mut self, collapse: f32) {
        self.resonance_collapse = sanitize(collapse, 0.88, 0.0, 1.0);
    }

    /// Set input drive into the resonant filter core (`0.25..=6.0`).
    pub fn set_drive(&mut self, drive: f32) {
        self.drive_smoother
            .set_target(sanitize(drive, 1.0, 0.25, 6.0));
    }

    /// Set baseline vactrol offset / bleed (`0.0..=1.0`).
    pub fn set_offset(&mut self, offset: f32) {
        self.offset_smoother
            .set_target(sanitize(offset, 0.0, 0.0, 1.0));
    }

    /// Set continuous external CV target (`0.0..=1.0`).
    pub fn set_cv(&mut self, cv: f32) {
        self.cv_input = sanitize(cv, 0.0, 0.0, 1.0);
    }

    /// Set gate state (`true` = open, `false` = release through vactrol tail).
    pub fn set_gate(&mut self, high: bool) {
        self.gate_high = high;
    }

    /// Strike / ping the LPG with a percussive velocity (`0.0..=1.5`).
    ///
    /// Opens the vactrol and injects a short internal excitation transient so
    /// [`LowPassGate::next_sample`] can synthesize woody percussive tones directly.
    pub fn strike(&mut self, velocity: f32) {
        let vel = sanitize(velocity, 1.0, 0.0, 1.5);
        self.vactrol_fast = self.vactrol_fast.max(vel.min(1.0));
        self.vactrol_slow = self.vactrol_slow.max((vel * 0.85).min(1.0));
        self.ping_impulse += vel * 1.25;
        self.ping_impulse = self.ping_impulse.min(2.0);
    }

    /// Alias for [`LowPassGate::strike`] following West-Coast "ping" terminology.
    #[inline]
    pub fn ping(&mut self, velocity: f32) {
        self.strike(velocity);
    }

    /// Current combined vactrol control level (`0.0..=1.0`).
    #[inline(always)]
    pub fn vactrol_level(&self) -> f32 {
        self.vactrol_level
    }

    /// Current instantaneous low-pass cutoff frequency in Hz.
    #[inline(always)]
    pub fn current_cutoff_hz(&self) -> f32 {
        self.current_cutoff_hz
    }

    /// Clear all vactrol and filter integrator states.
    pub fn reset(&mut self) {
        self.offset_smoother.snap();
        self.min_cutoff_smoother.snap();
        self.max_cutoff_smoother.snap();
        self.resonance_smoother.snap();
        self.drive_smoother.snap();
        self.vactrol_fast = 0.0;
        self.vactrol_slow = 0.0;
        self.vactrol_level = 0.0;
        self.ping_impulse = 0.0;
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
        self.current_cutoff_hz = self.min_cutoff_smoother.current_value();
    }

    fn update_vactrol_coeffs(&mut self) {
        let atk_sec = (self.attack_ms * 0.001).max(0.0001);
        let dec_sec = (self.decay_ms * 0.001).max(0.005);
        // Fast stage decays ~4x quicker than the long CdS resistive tail.
        let fast_dec_sec = (dec_sec * 0.25).max(0.003);

        self.attack_coef = 1.0 - (-1.0 / (atk_sec * self.sample_rate)).exp();
        self.fast_decay_coef = (-1.0 / (fast_dec_sec * self.sample_rate)).exp();
        self.slow_decay_coef = (-1.0 / (dec_sec * self.sample_rate)).exp();
    }

    #[inline(always)]
    fn step_vactrol(&mut self, ext_cv: f32, offset: f32) -> f32 {
        let gate_cv = if self.gate_high { 1.0 } else { 0.0 };
        let target = (offset + ext_cv.max(gate_cv)).min(1.0);

        if target > self.vactrol_fast {
            self.vactrol_fast += (target - self.vactrol_fast) * self.attack_coef;
        } else {
            self.vactrol_fast =
                target + (self.vactrol_fast - target) * self.fast_decay_coef;
        }

        if target > self.vactrol_slow {
            // Slower secondary photoresistor rise
            self.vactrol_slow += (target - self.vactrol_slow) * (self.attack_coef * 0.45);
        } else {
            self.vactrol_slow =
                target + (self.vactrol_slow - target) * self.slow_decay_coef;
        }

        self.vactrol_fast = flush_denormal(self.vactrol_fast).clamp(0.0, 1.0);
        self.vactrol_slow = flush_denormal(self.vactrol_slow).clamp(0.0, 1.0);

        // Weighted blend of fast LED response and lingering CdS memory tail
        let level = (0.55 * self.vactrol_fast + 0.45 * self.vactrol_slow).clamp(0.0, 1.0);
        self.vactrol_level = level;
        level
    }

    #[inline(always)]
    fn process_core(&mut self, input: f32, ext_cv: f32) -> f32 {
        let offset = self.offset_smoother.process_sample();
        let min_cutoff_hz = self.min_cutoff_smoother.process_sample();
        let max_cutoff_hz = self.max_cutoff_smoother.process_sample().max(min_cutoff_hz + 1.0);
        let resonance = self.resonance_smoother.process_sample();
        let drive = self.drive_smoother.process_sample();

        let level = self.step_vactrol(ext_cv, offset);

        // Consume any active ping transient
        let ping = self.ping_impulse;
        self.ping_impulse = flush_denormal(self.ping_impulse * self.ping_decay_coef);

        let x = sanitize_sample(input) + ping;

        // Exponential cutoff curve from min_cutoff_hz to max_cutoff_hz
        let ratio = (max_cutoff_hz / min_cutoff_hz).max(1.0);
        let cutoff = (min_cutoff_hz * ratio.powf(level))
            .clamp(10.0, self.sample_rate * 0.45);
        self.current_cutoff_hz = cutoff;

        // Nonlinear VCA conductance taper
        let vca_gain = if level < 1e-5 {
            0.0
        } else {
            level.powf(1.35)
        };

        if self.mode == LpgMode::Vca {
            return x * vca_gain;
        }

        // Collapsing resonance: as vactrol closes, Q smoothly drops toward heavily damped (~0.55)
        let collapse_factor = 1.0 - self.resonance_collapse * (1.0 - level.powf(0.75));
        let eff_res = (resonance * collapse_factor).clamp(0.0, 0.96);
        // Map resonance [0..0.96] -> SVF damping k = 2 - 2*res in [2.0..0.08]
        let k = (2.0 * (1.0 - eff_res)).max(0.06);

        let g = (PI * cutoff / self.sample_rate).tan().min(1.8);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;

        // Soft-saturate input drive & bandpass state slightly for warm Buchla character
        let driven = (x * drive).tanh() / drive.max(1.0);
        let v3 = driven - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;

        // Soft feedback limiting prevents blowup at high resonance + drive
        self.ic1eq = flush_denormal((2.0 * v1 - self.ic1eq).clamp(-8.0, 8.0));
        self.ic2eq = flush_denormal((2.0 * v2 - self.ic2eq).clamp(-8.0, 8.0));

        match self.mode {
            LpgMode::LowPass => v2,
            LpgMode::Both => v2 * vca_gain,
            LpgMode::Vca => x * vca_gain,
        }
    }

    /// Process one audio sample using the internal CV/gate state.
    #[inline(always)]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        self.process_core(input, self.cv_input)
    }

    /// Process one audio sample with an explicit per-sample CV value (`0.0..=1.0`).
    #[inline(always)]
    pub fn process_sample_with_cv(&mut self, input: f32, cv: f32) -> f32 {
        let cv_clean = sanitize(cv, 0.0, 0.0, 1.0);
        self.process_core(input, cv_clean.max(self.cv_input))
    }

    /// Process an audio buffer alongside an audio-rate CV buffer in-place.
    pub fn process_block_with_cv(&mut self, audio: &mut [f32], cv: &[f32]) {
        for (i, sample) in audio.iter_mut().enumerate() {
            let c = cv.get(i).copied().unwrap_or(self.cv_input);
            *sample = self.process_sample_with_cv(*sample, c);
        }
    }

    /// Generate one sample when using [`LowPassGate`] as a standalone pinged percussion voice.
    #[inline(always)]
    pub fn next_sample(&mut self) -> f32 {
        self.process_core(0.0, self.cv_input)
    }
}

impl Processor for LowPassGate {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        LowPassGate::process_sample(self, sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|s| s * s).sum::<f32>() / buf.len().max(1) as f32).sqrt()
    }

    #[test]
    fn silence_in_produces_silence_out() {
        let mut lpg = LowPassGate::new(48_000.0);
        for _ in 0..1024 {
            let y = lpg.process_sample(0.0);
            assert_eq!(y, 0.0);
        }
    }

    #[test]
    fn closed_gate_attenuates_audio_in_both_and_vca_modes() {
        for mode in [LpgMode::Both, LpgMode::Vca] {
            let mut lpg = LowPassGate::new(48_000.0);
            lpg.set_mode(mode);
            lpg.set_gate(false);
            lpg.set_offset(0.0);

            let mut out = Vec::with_capacity(512);
            for i in 0..512 {
                let s = (TAU * 440.0 * i as f32 / 48_000.0).sin();
                out.push(lpg.process_sample(s));
            }
            assert!(rms(&out) < 1e-6, "mode {:?} leaked when closed", mode);
        }
    }

    #[test]
    fn lowpass_mode_attenuates_high_frequencies_when_closed() {
        let mut lpg = LowPassGate::new(48_000.0);
        lpg.set_mode(LpgMode::LowPass);
        lpg.set_cutoff_range(40.0, 12_000.0);
        lpg.set_gate(false);

        let mut high_out = Vec::with_capacity(2048);
        for i in 0..2048 {
            let s = (TAU * 6000.0 * i as f32 / 48_000.0).sin();
            high_out.push(lpg.process_sample(s));
        }
        assert!(
            rms(&high_out[512..]) < 0.02,
            "6kHz should be attenuated at 40 Hz cutoff, got rms {}",
            rms(&high_out[512..])
        );

        // Open gate should pass 6kHz cleanly
        lpg.set_gate(true);
        let mut open_out = Vec::with_capacity(2048);
        for i in 0..2048 {
            let s = (TAU * 6000.0 * i as f32 / 48_000.0).sin();
            open_out.push(lpg.process_sample(s));
        }
        assert!(rms(&open_out[512..]) > 0.3);
    }

    #[test]
    fn ping_synthesizes_organic_decaying_percussion() {
        let mut lpg = LowPassGate::new(48_000.0);
        lpg.set_vactrol_response(VactrolResponse::Classic292);
        lpg.set_resonance(0.85);
        lpg.ping(1.0);

        let mut early = Vec::new();
        let mut late = Vec::new();
        for i in 0..24_000 {
            let y = lpg.next_sample();
            assert!(y.is_finite());
            if i < 2400 {
                early.push(y);
            } else if i >= 18_000 {
                late.push(y);
            }
        }
        assert!(rms(&early) > 0.01, "ping produced too little early energy");
        assert!(rms(&late) < rms(&early) * 0.1, "ping failed to decay naturally");
    }

    #[test]
    fn resonance_collapses_as_vactrol_closes() {
        let mut lpg = LowPassGate::new(48_000.0);
        lpg.set_mode(LpgMode::LowPass);
        lpg.set_resonance(0.95);
        lpg.set_resonance_collapse(1.0);
        lpg.set_decay_ms(80.0);
        lpg.strike(1.0);

        let mut early = Vec::new();
        let mut tail = Vec::new();
        for i in 0..16_000 {
            let y = lpg.next_sample();
            if i < 800 {
                early.push(y);
            } else if i >= 12_000 {
                tail.push(y);
            }
        }
        assert!(rms(&early) > 0.01);
        assert!(
            rms(&tail) < 1e-4,
            "collapsed resonance should stop ringing, tail rms={}",
            rms(&tail)
        );
    }

    #[test]
    fn handles_nan_extreme_params_and_random_inputs() {
        let mut lpg = LowPassGate::new(f32::NAN);
        lpg.set_attack_ms(f32::NEG_INFINITY);
        lpg.set_decay_ms(f32::INFINITY);
        lpg.set_cutoff_range(f32::NAN, f32::NAN);
        lpg.set_resonance(999.0);
        lpg.set_resonance_collapse(f32::NAN);
        lpg.set_drive(1000.0);
        lpg.set_cv(f32::NAN);
        lpg.strike(f32::NAN);

        let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
        for i in 0..4096 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let sample = if i % 97 == 0 {
                f32::NAN
            } else if i % 131 == 0 {
                f32::INFINITY
            } else {
                ((rng as f32) / (u64::MAX as f32)) * 4.0 - 2.0
            };
            let cv = ((rng >> 8) & 0xFF) as f32 / 255.0;
            let y = lpg.process_sample_with_cv(sample, cv);
            assert!(y.is_finite(), "non-finite output at sample {i}");
            assert!(y.abs() <= 10.0, "output blew up: {y}");
        }
    }
}
