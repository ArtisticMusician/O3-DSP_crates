//! Magnetic tape-style delay with 3 playback heads, wow/flutter transport
//! modulation, and soft feedback saturation.
//!
//! Models classic multi-head tape echo units:
//! - **3 virtual playback heads** at `[1/3, 2/3, 1.0]` of the main delay time.
//! - **Dual-LFO transport modulation**: slow wow (`~0.6 Hz`) + fast flutter (`~6.5 Hz`).
//! - **Nonlinear feedback loop**: soft tape saturation (`tanh`), HF roll-off, and DC blocking
//!   so high feedback (`> 1.0`) self-oscillates musically without numerical blowup.

use crate::synthesis::filters::{DcBlocker, OnePoleFilter};
use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::TAU;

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

/// Real-time, zero-allocation 3-head magnetic tape delay.
#[derive(Debug, Clone)]
pub struct TapeDelay {
    sample_rate: f32,
    max_delay_ms: f32,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    mask: usize,
    write_idx: usize,
    delay_ms: ParameterSmoother,
    feedback: ParameterSmoother,
    head_levels: [f32; 3],
    wow_depth: f32,
    flutter_depth: f32,
    wow_phase: f32,
    flutter_phase: f32,
    drive: f32,
    mix: ParameterSmoother,
    lp_l: OnePoleFilter,
    lp_r: OnePoleFilter,
    dc_l: DcBlocker,
    dc_r: DcBlocker,
}

impl Default for TapeDelay {
    fn default() -> Self {
        Self::new(48_000.0, 2_000.0)
    }
}

impl TapeDelay {
    /// Create a new tape delay pre-allocated up to `max_delay_ms`.
    pub fn new(sample_rate: f32, max_delay_ms: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let max_ms = sanitize(max_delay_ms, 2_000.0, 20.0, 10_000.0);
        // Reserve 10 ms extra headroom for wow/flutter excursion & Hermite stencil.
        let min_samples = ((max_ms + 10.0) * 0.001 * sr).ceil() as usize;
        let cap = min_samples.max(64).next_power_of_two();

        let mut lp_l = OnePoleFilter::new();
        let mut lp_r = OnePoleFilter::new();
        let cut = (4_500.0f32).min(sr * 0.45) / sr;
        lp_l.set_lowpass(cut);
        lp_r.set_lowpass(cut);

        Self {
            sample_rate: sr,
            max_delay_ms: max_ms,
            buf_l: vec![0.0; cap],
            buf_r: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            delay_ms: ParameterSmoother::new(sr, 40.0, 320.0f32.min(max_ms)),
            feedback: ParameterSmoother::new(sr, 10.0, 0.45),
            head_levels: [0.0, 0.0, 1.0],
            wow_depth: 0.25,
            flutter_depth: 0.15,
            wow_phase: 0.0,
            flutter_phase: 0.0,
            drive: 1.5,
            mix: ParameterSmoother::new(sr, 10.0, 0.45),
            lp_l,
            lp_r,
            dc_l: DcBlocker::new(sr, 60.0),
            dc_r: DcBlocker::new(sr, 60.0),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Set main delay time in ms (`5.0..=max_delay_ms`). Smoothed with tape-transport inertia.
    pub fn set_delay_ms(&mut self, ms: f32) {
        self.delay_ms
            .set_target(sanitize(ms, 320.0, 5.0, self.max_delay_ms));
    }

    /// Set feedback (`0.0..=1.15`). Values above `1.0` self-oscillate softly via tape saturation.
    pub fn set_feedback(&mut self, feedback: f32) {
        self.feedback
            .set_target(sanitize(feedback, 0.45, 0.0, 1.15));
    }

    /// Set individual playback head gains (`[1/3, 2/3, 1.0]` of delay time), each `0.0..=1.0`.
    pub fn set_head_levels(&mut self, head1: f32, head2: f32, head3: f32) {
        self.head_levels = [
            sanitize(head1, 0.0, 0.0, 1.0),
            sanitize(head2, 0.0, 0.0, 1.0),
            sanitize(head3, 1.0, 0.0, 1.0),
        ];
    }

    /// Set slow wow modulation depth (`0.0..=1.0`).
    pub fn set_wow_depth(&mut self, depth: f32) {
        self.wow_depth = sanitize(depth, 0.25, 0.0, 1.0);
    }

    /// Set fast flutter modulation depth (`0.0..=1.0`).
    pub fn set_flutter_depth(&mut self, depth: f32) {
        self.flutter_depth = sanitize(depth, 0.15, 0.0, 1.0);
    }

    /// Set feedback tape saturation drive (`0.5..=6.0`).
    pub fn set_saturation_drive(&mut self, drive: f32) {
        self.drive = sanitize(drive, 1.5, 0.5, 6.0);
    }

    /// Set feedback loop low-pass cutoff in Hz (`500.0..=0.45 * sr`).
    pub fn set_tone_hz(&mut self, hz: f32) {
        let cut = sanitize(hz, 4_500.0, 500.0, self.sample_rate * 0.45) / self.sample_rate;
        self.lp_l.set_lowpass(cut);
        self.lp_r.set_lowpass(cut);
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.45, 0.0, 1.0));
    }

    /// Clear delay lines, LFO phases, and feedback filters.
    pub fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.wow_phase = 0.0;
        self.flutter_phase = 0.0;
        self.lp_l.reset();
        self.lp_r.reset();
        self.dc_l.reset();
        self.dc_r.reset();
    }

    #[inline(always)]
    fn read_hermite(&self, buf: &[f32], delay_samples: f32) -> f32 {
        let max_d = (buf.len() - 4) as f32;
        let d = delay_samples.clamp(1.0, max_d);
        let read_pos = (self.write_idx as f32) - d + buf.len() as f32;
        let idx1 = read_pos.floor() as usize;
        let frac = read_pos - idx1 as f32;

        let y0 = buf[(idx1 + buf.len() - 1) & self.mask];
        let y1 = buf[idx1 & self.mask];
        let y2 = buf[(idx1 + 1) & self.mask];
        let y3 = buf[(idx1 + 2) & self.mask];
        HermiteInterpolator::interpolate(y0, y1, y2, y3, frac)
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let base_ms = self.delay_ms.process_sample();
        let fb = self.feedback.process_sample();
        let mix = self.mix.process_sample();

        self.wow_phase = (self.wow_phase + 0.6 / self.sample_rate).fract();
        self.flutter_phase = (self.flutter_phase + 6.5 / self.sample_rate).fract();

        let wow_ms = (TAU * self.wow_phase).sin() * self.wow_depth * 2.5;
        let flutter_ms = (TAU * self.flutter_phase).sin() * self.flutter_depth * 0.4;
        let mod_ms = wow_ms + flutter_ms;
        let ms_to_samp = 0.001 * self.sample_rate;

        let mut wet_l = 0.0f32;
        let mut wet_r = 0.0f32;
        let mut fb_src_l = 0.0f32;
        let mut fb_src_r = 0.0f32;

        let fractions = [1.0 / 3.0, 2.0 / 3.0, 1.0];
        let mut active_sum = 0.0f32;

        for i in 0..3 {
            let level = self.head_levels[i];
            let d_samp = ((base_ms * fractions[i] + mod_ms) * ms_to_samp).max(1.0);
            let hl = self.read_hermite(&self.buf_l, d_samp);
            let hr = self.read_hermite(&self.buf_r, d_samp);
            if level > 1e-6 {
                wet_l += hl * level;
                wet_r += hr * level;
                active_sum += level;
            }
            if i == 2 {
                fb_src_l = hl;
                fb_src_r = hr;
            }
        }

        if active_sum > 1.0 {
            let norm = 1.0 / active_sum;
            wet_l *= norm;
            wet_r *= norm;
        }

        let norm_drive = 1.0 / self.drive.tanh();
        let sat_l = (self.dc_l.process(self.lp_l.process(fb_src_l)) * fb * self.drive).tanh() * norm_drive;
        let sat_r = (self.dc_r.process(self.lp_r.process(fb_src_r)) * fb * self.drive).tanh() * norm_drive;

        self.buf_l[self.write_idx] = flush_denormal(left + sat_l);
        self.buf_r[self.write_idx] = flush_denormal(right + sat_r);
        self.write_idx = (self.write_idx + 1) & self.mask;

        (
            sanitize_sample(left * (1.0 - mix) + wet_l * mix),
            sanitize_sample(right * (1.0 - mix) + wet_r * mix),
        )
    }

    /// Process one mono sample.
    #[inline(always)]
    pub fn process_mono(&mut self, sample: f32) -> f32 {
        self.process_stereo(sample, sample).0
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

impl Processor for TapeDelay {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process_mono(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_stays_silent() {
        let mut tape = TapeDelay::new(48_000.0, 1_000.0);
        for _ in 0..2048 {
            let (l, r) = tape.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn multi_head_produces_three_spaced_echoes() {
        let sr = 48_000.0;
        let mut tape = TapeDelay::new(sr, 500.0);
        tape.set_delay_ms(30.0); // heads at ~10 ms (480), ~20 ms (960), ~30 ms (1440)
        tape.set_head_levels(1.0, 1.0, 1.0);
        tape.set_wow_depth(0.0);
        tape.set_flutter_depth(0.0);
        tape.set_feedback(0.0);
        tape.set_mix(1.0);
        for _ in 0..24_000 {
            tape.process_mono(0.0);
        }

        let mut out = Vec::with_capacity(1600);
        for i in 0..1600 {
            out.push(tape.process_mono(if i == 0 { 1.0 } else { 0.0 }));
        }
        assert!(out[480].abs() > 0.2, "head 1 missing: {}", out[480]);
        assert!(out[960].abs() > 0.2, "head 2 missing: {}", out[960]);
        assert!(out[1440].abs() > 0.2, "head 3 missing: {}", out[1440]);
    }

    #[test]
    fn high_feedback_self_oscillates_without_blowing_up() {
        let sr = 48_000.0;
        let mut tape = TapeDelay::new(sr, 500.0);
        tape.set_delay_ms(20.0);
        tape.set_feedback(1.12);
        tape.set_mix(1.0);
        for _ in 0..4_800 {
            tape.process_mono(0.0);
        }

        tape.process_mono(0.5);
        let mut peak = 0.0f32;
        for i in 0..48_000 {
            let y = tape.process_mono(0.0);
            assert!(y.is_finite());
            if i > 24_000 {
                peak = peak.max(y.abs());
            }
        }
        assert!(peak > 0.05 && peak < 2.0, "unexpected self-oscillation peak: {peak}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut tape = TapeDelay::new(48_000.0, 500.0);
        tape.set_delay_ms(f32::NAN);
        tape.set_feedback(f32::INFINITY);
        tape.set_head_levels(f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
        tape.set_wow_depth(f32::NAN);
        tape.set_flutter_depth(f32::NAN);
        tape.set_saturation_drive(f32::NAN);
        tape.set_tone_hz(f32::NAN);
        tape.set_mix(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            let (l, r) = tape.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        tape.reset();
        assert_eq!(tape.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut tape = TapeDelay::new(48_000.0, 250.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = tape.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
