//! Transient-Gated Tape Drift (`TransientTapeDrift`).
//!
//! Combines a dual-timescale envelope follower (fast vs. slow) with an LFO-modulated
//! fractional delay line ([`FixedDelayLine`]). Sharp musical transients clamp the
//! tape drift modulation toward zero so drum hits, plucks, and consonant attacks stay
//! tight and phase-locked; once the signal settles into sustain, wow/flutter drift
//! blooms organically across the tail.
//!
//! # Technical & Musical Behavior
//! - **Transient Clamp, Sustain Bloom**: `sustain_gate` drops rapidly during attacks
//!   and smoothly reopens during sustained notes, avoiding pitch warble on transients.
//! - **Warm Tape Feedback**: Feedback path includes a 1-pole DC blocker and soft
//!   hyperbolic tape saturation so high feedback stays musical and strictly bounded.
//! - **Zero-Allocation Real-Time Safety**: All delay memory lives inline in `[f32; N]`.

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::TAU;

/// Recommended default delay buffer capacity for [`TransientTapeDrift`] (~170 ms at 48 kHz).
pub const DEFAULT_TAPE_DRIFT_SAMPLES: usize = 8192;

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

/// Fixed-capacity inline circular delay line with linear and cubic Hermite interpolation.
///
/// Safe for any const generic `N` (including `N == 0` or small `N < 6`).
#[derive(Debug, Clone, Copy)]
pub struct FixedDelayLine<const N: usize> {
    buffer: [f32; N],
    write_idx: usize,
}

impl<const N: usize> Default for FixedDelayLine<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> FixedDelayLine<N> {
    /// Creates a new zeroed [`FixedDelayLine`].
    pub const fn new() -> Self {
        Self {
            buffer: [0.0; N],
            write_idx: 0,
        }
    }

    /// Writes a sample into the circular buffer (sanitizing non-finite values and denormals).
    #[inline(always)]
    pub fn write(&mut self, sample: f32) {
        if N == 0 {
            return;
        }
        let clean = sanitize_sample(sample);
        self.buffer[self.write_idx] = flush_denormal(clean);
        self.write_idx = (self.write_idx + 1) % N;
    }

    /// Reads at fractional `delay_samples` using linear interpolation.
    #[inline(always)]
    pub fn read_linear(&self, delay_samples: f32) -> f32 {
        if N == 0 {
            return 0.0;
        }
        if N == 1 {
            return self.buffer[0];
        }
        let max_delay = (N - 2) as f32;
        let clamped = sanitize(delay_samples, 0.0, 0.0, max_delay);
        let int_part = (clamped as usize).min(N - 2);
        let frac = clamped - (int_part as f32);

        let idx_a = (self.write_idx + N - 1 - int_part) % N;
        let idx_b = (idx_a + N - 1) % N;

        let a = self.buffer[idx_a];
        let b = self.buffer[idx_b];
        a + frac * (b - a)
    }

    /// Reads at fractional `delay_samples` using 4-point cubic Hermite interpolation
    /// when `N >= 6` (falling back to [`Self::read_linear`] for smaller `N`).
    #[inline(always)]
    pub fn read_hermite(&self, delay_samples: f32) -> f32 {
        if N < 6 {
            return self.read_linear(delay_samples);
        }
        let max_delay = (N - 4) as f32;
        let clamped = sanitize(delay_samples, 1.0, 1.0, max_delay);
        let int_part = (clamped.floor() as usize).clamp(1, N - 4);
        let frac = clamped - (int_part as f32);

        let idx1 = (self.write_idx + N - 1 - int_part) % N;
        let idx0 = (idx1 + 1) % N;
        let idx2 = (idx1 + N - 1) % N;
        let idx3 = (idx2 + N - 1) % N;

        HermiteInterpolator::interpolate(
            self.buffer[idx0],
            self.buffer[idx1],
            self.buffer[idx2],
            self.buffer[idx3],
            frac,
        )
    }

    /// Clears all delay samples and resets the write pointer.
    pub fn clear(&mut self) {
        self.buffer.fill(0.0);
        self.write_idx = 0;
    }
}

/// Peak envelope follower with independent attack and release time constants.
#[derive(Debug, Clone, Copy)]
pub struct EnvelopeFollower {
    attack_coeff: f32,
    release_coeff: f32,
    envelope: f32,
}

impl Default for EnvelopeFollower {
    fn default() -> Self {
        Self::new(48_000.0, 5.0, 50.0)
    }
}

impl EnvelopeFollower {
    /// Creates an [`EnvelopeFollower`] at `sample_rate` with `attack_ms` and `release_ms`.
    pub fn new(sample_rate: f32, attack_ms: f32, release_ms: f32) -> Self {
        let mut s = Self {
            attack_coeff: 0.0,
            release_coeff: 0.0,
            envelope: 0.0,
        };
        s.set_times(sample_rate, attack_ms, release_ms);
        s
    }

    /// Updates attack and release times in milliseconds.
    pub fn set_times(&mut self, sample_rate: f32, attack_ms: f32, release_ms: f32) {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 384_000.0);
        let atk = sanitize(attack_ms, 5.0, 0.01, 10_000.0);
        let rel = sanitize(release_ms, 50.0, 0.01, 20_000.0);
        self.attack_coeff = (-1.0 / (sr * (atk * 0.001))).exp();
        self.release_coeff = (-1.0 / (sr * (rel * 0.001))).exp();
    }

    /// Returns the current envelope level without advancing state.
    #[inline(always)]
    pub fn value(&self) -> f32 {
        self.envelope
    }

    /// Processes one input sample and returns the updated envelope level.
    #[inline(always)]
    pub fn process(&mut self, input: f32) -> f32 {
        let level = sanitize_sample(input).abs();
        let coeff = if level > self.envelope {
            self.attack_coeff
        } else {
            self.release_coeff
        };
        self.envelope = flush_denormal(level + coeff * (self.envelope - level));
        self.envelope
    }

    /// Resets the envelope level to `0.0`.
    pub fn reset(&mut self) {
        self.envelope = 0.0;
    }
}

/// Phase-accumulating sinusoidal LFO with `f64` phase precision.
#[derive(Debug, Clone, Copy)]
pub struct SineLfo {
    phase: f64,
    phase_inc: f64,
}

impl Default for SineLfo {
    fn default() -> Self {
        Self::new(48_000.0, 0.65)
    }
}

impl SineLfo {
    /// Creates a [`SineLfo`] oscillating at `freq_hz` for `sample_rate`.
    pub fn new(sample_rate: f32, freq_hz: f32) -> Self {
        let mut s = Self {
            phase: 0.0,
            phase_inc: 0.0,
        };
        s.set_frequency(sample_rate, freq_hz);
        s
    }

    /// Updates the LFO rate in Hz (`0.0..=0.45 * sample_rate`).
    pub fn set_frequency(&mut self, sample_rate: f32, freq_hz: f32) {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 384_000.0);
        let f = sanitize(freq_hz, 0.65, 0.0, sr * 0.45);
        self.phase_inc = (f as f64) / (sr as f64);
    }

    /// Advances the LFO by one sample and returns `sin(2 * pi * phase)` in `[-1.0, 1.0]`.
    #[inline(always)]
    pub fn next_sample(&mut self) -> f32 {
        let out = ((self.phase as f32) * TAU).sin();
        self.phase += self.phase_inc;
        if self.phase >= 1.0 {
            self.phase -= self.phase.floor();
        }
        out
    }

    /// Resets the LFO phase to `0.0`.
    pub fn reset(&mut self) {
        self.phase = 0.0;
    }
}

/// Transient-gated tape wow/flutter delay processor.
#[derive(Debug, Clone, Copy)]
pub struct TransientTapeDrift<const MAX_SAMPLES: usize> {
    sample_rate: f32,
    fast_env: EnvelopeFollower,
    slow_env: EnvelopeFollower,
    lfo: SineLfo,
    delay: FixedDelayLine<MAX_SAMPLES>,
    base_delay_samples: ParameterSmoother,
    max_drift_samples: ParameterSmoother,
    gate_smoother: ParameterSmoother,
    feedback: ParameterSmoother,
    mix: ParameterSmoother,
    sensitivity: f32,
    dc_x1: f32,
    dc_y1: f32,
}

impl<const MAX_SAMPLES: usize> Default for TransientTapeDrift<MAX_SAMPLES> {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl<const MAX_SAMPLES: usize> TransientTapeDrift<MAX_SAMPLES> {
    /// Creates a new [`TransientTapeDrift`] at `sample_rate` Hz.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 384_000.0);
        let max_d = MAX_SAMPLES.saturating_sub(4) as f32;
        let init_base = (sr * 0.018).min(max_d);
        let init_drift = (sr * 0.004).min(max_d);
        Self {
            sample_rate: sr,
            fast_env: EnvelopeFollower::new(sr, 1.5, 45.0),
            slow_env: EnvelopeFollower::new(sr, 35.0, 220.0),
            lfo: SineLfo::new(sr, 0.65),
            delay: FixedDelayLine::new(),
            base_delay_samples: ParameterSmoother::new(sr, 5.0, init_base),
            max_drift_samples: ParameterSmoother::new(sr, 5.0, init_drift),
            gate_smoother: ParameterSmoother::new(sr, 1.5, 1.0),
            feedback: ParameterSmoother::new(sr, 5.0, 0.25),
            mix: ParameterSmoother::new(sr, 5.0, 0.5),
            sensitivity: 8.0,
            dc_x1: 0.0,
            dc_y1: 0.0,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current smoothed sustain gate (`0.0` = transient clamped, `1.0` = full drift).
    #[inline(always)]
    pub fn sustain_gate(&self) -> f32 {
        self.gate_smoother.current_value()
    }

    /// Sets base delay time in milliseconds (`1.0..=100.0`).
    pub fn set_base_delay_ms(&mut self, base_delay_ms: f32) {
        let ms = sanitize(base_delay_ms, 18.0, 1.0, 100.0);
        let max_d = MAX_SAMPLES.saturating_sub(4) as f32;
        self.base_delay_samples
            .set_target((ms * 0.001 * self.sample_rate).min(max_d));
    }

    /// Sets maximum LFO drift depth in milliseconds (`0.0..=20.0`).
    pub fn set_drift_depth_ms(&mut self, drift_depth_ms: f32) {
        let ms = sanitize(drift_depth_ms, 4.0, 0.0, 20.0);
        let max_d = MAX_SAMPLES.saturating_sub(4) as f32;
        self.max_drift_samples
            .set_target((ms * 0.001 * self.sample_rate).min(max_d));
    }

    /// Sets LFO wow/flutter rate in Hz (`0.0..=25.0`).
    pub fn set_drift_rate_hz(&mut self, drift_rate_hz: f32) {
        let hz = sanitize(drift_rate_hz, 0.65, 0.0, 25.0);
        self.lfo.set_frequency(self.sample_rate, hz);
    }

    /// Sets how strongly transients clamp pitch drift (`0.0..=32.0`).
    pub fn set_transient_sensitivity(&mut self, transient_sensitivity: f32) {
        self.sensitivity = sanitize(transient_sensitivity, 8.0, 0.0, 32.0);
    }

    /// Sets signed tape feedback (`-0.95..=0.95`).
    pub fn set_feedback(&mut self, feedback: f32) {
        self.feedback
            .set_target(sanitize(feedback, 0.25, -0.95, 0.95));
    }

    /// Sets dry/wet mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.5, 0.0, 1.0));
    }

    /// Updates all parameters in a single call.
    pub fn set_params(
        &mut self,
        base_delay_ms: f32,
        drift_depth_ms: f32,
        drift_rate_hz: f32,
        transient_sensitivity: f32,
        feedback: f32,
        mix: f32,
    ) {
        self.set_base_delay_ms(base_delay_ms);
        self.set_drift_depth_ms(drift_depth_ms);
        self.set_drift_rate_hz(drift_rate_hz);
        self.set_transient_sensitivity(transient_sensitivity);
        self.set_feedback(feedback);
        self.set_mix(mix);
    }

    /// Advances all parameter smoothers to their targets immediately.
    pub fn snap_parameters(&mut self) {
        for _ in 0..4096 {
            self.base_delay_samples.process_sample();
            self.max_drift_samples.process_sample();
            self.feedback.process_sample();
            self.mix.process_sample();
        }
    }

    /// Processes one input sample through the transient-gated tape drift line.
    #[inline(always)]
    pub fn process(&mut self, input: f32) -> f32 {
        let clean_in = sanitize_sample(input);
        let fast = self.fast_env.process(clean_in);
        let slow = self.slow_env.process(clean_in);

        let transient_delta = (fast - slow).max(0.0);
        let target_gate = (1.0 - (transient_delta * self.sensitivity)).clamp(0.0, 1.0);
        self.gate_smoother.set_target(target_gate);
        let sustain_gate = self.gate_smoother.process_sample();

        let base_d = self.base_delay_samples.process_sample();
        let drift_d = self.max_drift_samples.process_sample();
        let fb = self.feedback.process_sample();
        let mix = self.mix.process_sample();

        let mod_offset = (self.lfo.next_sample() * 0.5 + 0.5) * drift_d * sustain_gate;
        let read_pos = base_d + mod_offset;

        let wet = self.delay.read_hermite(read_pos);
        let fb_raw = clean_in + wet * fb;
        let dc = fb_raw - self.dc_x1 + 0.996 * self.dc_y1;
        self.dc_x1 = fb_raw;
        self.dc_y1 = flush_denormal(dc);
        let sat = (dc * 0.5).tanh() * 2.0;
        self.delay.write(sat);

        clean_in * (1.0 - mix) + wet * mix
    }

    /// Processes a mono buffer in place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process(*sample);
        }
    }

    /// Resets envelope followers, LFO phase, delay buffer, and DC blocker.
    pub fn reset(&mut self) {
        self.fast_env.reset();
        self.slow_env.reset();
        self.lfo.reset();
        self.delay.clear();
        self.gate_smoother.reset(1.0);
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
    }
}

impl<const MAX_SAMPLES: usize> Processor for TransientTapeDrift<MAX_SAMPLES> {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process(sample)
    }

    #[inline]
    fn process_block(&mut self, buffer: &mut [f32]) {
        self.process_block(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthesis::utils::rand_utils::Rng;

    #[test]
    fn silence_dc_and_small_delay_sizes() {
        fn check_size<const N: usize>() {
            let mut d = TransientTapeDrift::<N>::new(48_000.0);
            for _ in 0..128 {
                assert_eq!(d.process(0.0), 0.0);
            }
            for _ in 0..256 {
                assert!(d.process(0.3).is_finite());
            }
        }
        check_size::<0>();
        check_size::<1>();
        check_size::<4>();
        check_size::<64>();
    }

    #[test]
    fn transient_clamps_sustain_gate_and_sustain_reopens_it() {
        let sr = 48_000.0;
        let mut d = TransientTapeDrift::<DEFAULT_TAPE_DRIFT_SAMPLES>::new(sr);
        d.set_transient_sensitivity(12.0);
        d.snap_parameters();

        let mut min_gate = 1.0f32;
        for _ in 0..128 {
            d.process(0.8);
            min_gate = min_gate.min(d.sustain_gate());
        }
        assert!(
            min_gate < 0.35,
            "expected sharp transient to clamp sustain_gate below 0.35, got {min_gate}"
        );

        // Decay/sustain tail after the transient: fast_env settles below slow_env so sustain_gate reopens
        for i in 0..16_384 {
            let decay = (-i as f32 / 6000.0).exp();
            let s = (TAU * 220.0 * i as f32 / sr).sin() * 0.25 * decay;
            d.process(s);
        }
        assert!(
            d.sustain_gate() > 0.85,
            "expected sustain_gate to reopen during sustain, got {}",
            d.sustain_gate()
        );
    }

    #[test]
    fn impulse_produces_delayed_feedback_echoes() {
        let sr = 48_000.0;
        let mut d = TransientTapeDrift::<DEFAULT_TAPE_DRIFT_SAMPLES>::new(sr);
        d.set_params(10.0, 0.0, 0.5, 0.0, 0.5, 1.0);
        d.snap_parameters();

        let mut out = Vec::with_capacity(1400);
        for i in 0..1400 {
            let x = if i == 0 { 0.8 } else { 0.0 };
            out.push(d.process(x));
        }

        // 10 ms at 48 kHz = 480 samples; first echo near 480, second near 960
        let first_peak = out[475..490].iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let second_peak = out[955..975].iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        assert!(first_peak > 0.2, "expected echo near 480 samples, got {first_peak}");
        assert!(
            second_peak > 0.05 && second_peak < first_peak,
            "expected decaying second echo near 960: first={first_peak}, second={second_peak}"
        );
    }

    #[test]
    fn drift_modulates_wet_phase_during_sustain() {
        let sr = 48_000.0;
        let mut static_delay = TransientTapeDrift::<DEFAULT_TAPE_DRIFT_SAMPLES>::new(sr);
        static_delay.set_params(12.0, 0.0, 3.0, 0.0, 0.0, 1.0);
        static_delay.snap_parameters();

        let mut drifting = TransientTapeDrift::<DEFAULT_TAPE_DRIFT_SAMPLES>::new(sr);
        drifting.set_params(12.0, 6.0, 3.0, 0.0, 0.0, 1.0);
        drifting.snap_parameters();

        let mut diff_sum = 0.0f32;
        for i in 0..8192 {
            let x = (TAU * 330.0 * i as f32 / sr).sin() * 0.5;
            let a = static_delay.process(x);
            let b = drifting.process(x);
            if i > 2048 {
                diff_sum += (a - b).abs();
            }
        }
        assert!(diff_sum > 20.0, "expected LFO drift to modulate wet output, diff={diff_sum}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut d = TransientTapeDrift::<2048>::new(f32::NAN);
        d.set_params(f32::INFINITY, f32::NAN, -50.0, f32::NAN, f32::INFINITY, f32::NAN);
        d.snap_parameters();

        for i in 0..2048 {
            let x = if i % 37 == 0 { f32::NAN } else { 5.0 };
            let y = d.process(x);
            assert!(y.is_finite());
        }
    }

    #[test]
    fn randomized_robustness() {
        let sr = 44_100.0;
        let mut d = TransientTapeDrift::<DEFAULT_TAPE_DRIFT_SAMPLES>::new(sr);
        let mut rng = Rng::new(0x7A9E_D21F_4567_89AB);

        for i in 0..20_000 {
            if i % 512 == 0 {
                d.set_params(
                    rng.next_f32_range(1.0, 100.0),
                    rng.next_f32_range(0.0, 20.0),
                    rng.next_f32_range(0.0, 15.0),
                    rng.next_f32_range(0.0, 32.0),
                    rng.next_f32_range(-0.95, 0.95),
                    rng.next_f32_range(0.0, 1.0),
                );
            }
            let x = rng.next_f32_range(-1.0, 1.0);
            let y = d.process(x);
            assert!(y.is_finite() && y.abs() < 8.0);
        }
    }
}
