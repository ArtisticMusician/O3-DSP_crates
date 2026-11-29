//! Dual-head crossfading reverse stereo delay.
//!
//! Two reverse playback heads run 50% out of phase across a configurable window,
//! crossfaded with complementary `sin^2(pi * u)` windows (`w0 + w1 == 1.0`) so
//! continuous audio reverses smoothly without boundary clicks.

use crate::synthesis::filters::{DcBlocker, OnePoleFilter};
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
    if x.is_finite() { x } else { 0.0 }
}

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-20 { 0.0 } else { x }
}

/// Real-time, zero-allocation dual-head reverse stereo delay.
#[derive(Debug, Clone)]
pub struct ReverseDelay {
    sample_rate: f32,
    max_window_ms: f32,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    mask: usize,
    write_idx: usize,
    window_samples: usize,
    head0_phase: f32,
    head1_phase: f32,
    head0_start: usize,
    head1_start: usize,
    feedback: ParameterSmoother,
    mix: ParameterSmoother,
    lp_l: OnePoleFilter,
    lp_r: OnePoleFilter,
    dc_l: DcBlocker,
    dc_r: DcBlocker,
}

impl Default for ReverseDelay {
    fn default() -> Self {
        Self::new(48_000.0, 1_500.0)
    }
}

impl ReverseDelay {
    /// Create a new reverse delay pre-allocated up to `max_window_ms`.
    pub fn new(sample_rate: f32, max_window_ms: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let max_ms = sanitize(max_window_ms, 1_500.0, 20.0, 10_000.0);
        let min_samples = (max_ms * 0.001 * sr).ceil() as usize + 16;
        let cap = min_samples.max(64).next_power_of_two();
        let default_win = ((300.0f32.min(max_ms)) * 0.001 * sr).round() as usize;

        let mut lp_l = OnePoleFilter::new();
        let mut lp_r = OnePoleFilter::new();
        let cut = (10_000.0f32).min(sr * 0.45) / sr;
        lp_l.set_lowpass(cut);
        lp_r.set_lowpass(cut);

        Self {
            sample_rate: sr,
            max_window_ms: max_ms,
            buf_l: vec![0.0; cap],
            buf_r: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            window_samples: default_win.clamp(32, cap - 4),
            head0_phase: 0.0,
            head1_phase: 0.5,
            head0_start: 0,
            head1_start: 0,
            feedback: ParameterSmoother::new(sr, 10.0, 0.35),
            mix: ParameterSmoother::new(sr, 10.0, 0.5),
            lp_l,
            lp_r,
            dc_l: DcBlocker::new(sr, 40.0),
            dc_r: DcBlocker::new(sr, 40.0),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Set reverse window length in ms (`20.0..=max_window_ms`).
    pub fn set_window_ms(&mut self, ms: f32) {
        let clamped_ms = sanitize(ms, 300.0, 20.0, self.max_window_ms);
        let samp = (clamped_ms * 0.001 * self.sample_rate).round() as usize;
        self.window_samples = samp.clamp(32, self.buf_l.len() - 4);
    }

    /// Set feedback amount (`0.0..=0.85`).
    pub fn set_feedback(&mut self, feedback: f32) {
        self.feedback
            .set_target(sanitize(feedback, 0.35, 0.0, 0.85));
    }

    /// Set feedback low-pass cutoff in Hz (`500.0..=0.45 * sr`).
    pub fn set_tone_hz(&mut self, hz: f32) {
        let cut = sanitize(hz, 10_000.0, 500.0, self.sample_rate * 0.45) / self.sample_rate;
        self.lp_l.set_lowpass(cut);
        self.lp_r.set_lowpass(cut);
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.5, 0.0, 1.0));
    }

    /// Clear delay buffers, playhead phases, and filters.
    pub fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.head0_phase = 0.0;
        self.head1_phase = 0.5;
        self.head0_start = 0;
        self.head1_start = 0;
        self.lp_l.reset();
        self.lp_r.reset();
        self.dc_l.reset();
        self.dc_r.reset();
    }

    #[inline(always)]
    fn read_linear(buf: &[f32], mask: usize, start: usize, offset: f32) -> f32 {
        let cap = buf.len();
        let int_off = offset.floor() as usize;
        let frac = offset - int_off as f32;
        let i0 = (start + cap - (int_off & mask)) & mask;
        let i1 = (i0 + cap - 1) & mask;
        buf[i0] + (buf[i1] - buf[i0]) * frac
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let fb = self.feedback.process_sample();
        let mix = self.mix.process_sample();

        let win_len = self.window_samples as f32;
        let inc = 1.0 / win_len;

        let off0 = self.head0_phase * win_len;
        let off1 = self.head1_phase * win_len;

        let s0 = (PI * self.head0_phase).sin();
        let w0 = s0 * s0;
        let w1 = 1.0 - w0;

        let wet_l = Self::read_linear(&self.buf_l, self.mask, self.head0_start, off0) * w0
            + Self::read_linear(&self.buf_l, self.mask, self.head1_start, off1) * w1;
        let wet_r = Self::read_linear(&self.buf_r, self.mask, self.head0_start, off0) * w0
            + Self::read_linear(&self.buf_r, self.mask, self.head1_start, off1) * w1;

        let fb_l = self.dc_l.process(self.lp_l.process(wet_l)) * fb;
        let fb_r = self.dc_r.process(self.lp_r.process(wet_r)) * fb;

        self.buf_l[self.write_idx] = flush_denormal((left + fb_l).clamp(-2.0, 2.0));
        self.buf_r[self.write_idx] = flush_denormal((right + fb_r).clamp(-2.0, 2.0));
        self.write_idx = (self.write_idx + 1) & self.mask;

        self.head0_phase += inc;
        if self.head0_phase >= 1.0 {
            self.head0_phase -= 1.0;
            self.head0_start = (self.write_idx + self.buf_l.len() - 1) & self.mask;
        }
        self.head1_phase += inc;
        if self.head1_phase >= 1.0 {
            self.head1_phase -= 1.0;
            self.head1_start = (self.write_idx + self.buf_l.len() - 1) & self.mask;
        }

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

impl Processor for ReverseDelay {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process_mono(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn silence_stays_silent() {
        let mut rev = ReverseDelay::new(48_000.0, 500.0);
        for _ in 0..2048 {
            let (l, r) = rev.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn steady_tone_passes_without_large_clicks() {
        let sr = 48_000.0;
        let mut rev = ReverseDelay::new(sr, 500.0);
        rev.set_window_ms(50.0);
        rev.set_feedback(0.0);
        rev.set_mix(1.0);
        for _ in 0..4_800 {
            rev.process_mono(0.0);
        }

        let mut prev = 0.0f32;
        let mut max_step = 0.0f32;
        for i in 0..12_000 {
            let x = (TAU * 220.0 * i as f32 / sr).sin() * 0.5;
            let y = rev.process_mono(x);
            if i > 4_800 {
                max_step = max_step.max((y - prev).abs());
            }
            prev = y;
        }
        assert!(max_step < 0.15, "click detected in reverse crossfade: max_step={max_step}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut rev = ReverseDelay::new(48_000.0, 500.0);
        rev.set_window_ms(f32::NAN);
        rev.set_feedback(f32::INFINITY);
        rev.set_tone_hz(f32::NEG_INFINITY);
        rev.set_mix(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            let (l, r) = rev.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        rev.reset();
        assert_eq!(rev.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut rev = ReverseDelay::new(48_000.0, 250.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = rev.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
