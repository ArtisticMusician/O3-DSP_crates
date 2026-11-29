//! Multi-tap stereo and ping-pong delay with damped feedback and Hermite interpolation.
//!
//! Up to [`MAX_DELAY_TAPS`] (8) independent taps share a pre-allocated stereo circular
//! buffer. Each tap has smoothed delay time, gain, and stereo pan, while the feedback
//! loop supports standard stereo or cross-coupled ping-pong routing with low-pass and
//! DC/high-pass damping.

use crate::synthesis::filters::{DcBlocker, OnePoleFilter};
use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother};
use std::f32::consts::FRAC_PI_2;

/// Maximum number of delay taps in [`MultiTapDelay`].
pub const MAX_DELAY_TAPS: usize = 8;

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

/// Feedback routing topology for [`MultiTapDelay`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DelayRouting {
    /// Left feeds back to Left, Right feeds back to Right.
    #[default]
    Stereo,
    /// Cross-coupled ping-pong feedback (`L -> R`, `R -> L`).
    PingPong,
}

/// Configuration for a single delay tap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DelayTap {
    /// Delay time in milliseconds.
    pub delay_ms: f32,
    /// Linear tap amplitude (`0.0..=1.5`).
    pub gain: f32,
    /// Stereo pan position (`-1.0` = left, `0.0` = center, `+1.0` = right).
    pub pan: f32,
    /// Whether this tap is active.
    pub enabled: bool,
}

impl Default for DelayTap {
    fn default() -> Self {
        Self {
            delay_ms: 250.0,
            gain: 0.5,
            pan: 0.0,
            enabled: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct TapSlot {
    enabled: bool,
    delay_ms: ParameterSmoother,
    gain: ParameterSmoother,
    pan: ParameterSmoother,
}

impl TapSlot {
    fn new(sample_rate: f32) -> Self {
        Self {
            enabled: false,
            delay_ms: ParameterSmoother::new(sample_rate, 25.0, 250.0),
            gain: ParameterSmoother::new(sample_rate, 10.0, 0.0),
            pan: ParameterSmoother::new(sample_rate, 10.0, 0.0),
        }
    }
}

/// Real-time, zero-allocation multi-tap & ping-pong stereo delay.
#[derive(Debug, Clone)]
pub struct MultiTapDelay {
    sample_rate: f32,
    max_delay_ms: f32,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    mask: usize,
    write_idx: usize,
    taps: [TapSlot; MAX_DELAY_TAPS],
    routing: DelayRouting,
    feedback: ParameterSmoother,
    feedback_delay_ms: ParameterSmoother,
    mix: ParameterSmoother,
    lp_l: OnePoleFilter,
    lp_r: OnePoleFilter,
    dc_l: DcBlocker,
    dc_r: DcBlocker,
}

impl Default for MultiTapDelay {
    fn default() -> Self {
        Self::new(48_000.0, 2_000.0)
    }
}

impl MultiTapDelay {
    /// Create a multi-tap delay pre-allocated up to `max_delay_ms`.
    ///
    /// Tap 0 is enabled at `250 ms` by default.
    pub fn new(sample_rate: f32, max_delay_ms: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let max_ms = sanitize(max_delay_ms, 2_000.0, 10.0, 10_000.0);
        let min_samples = (max_ms * 0.001 * sr).ceil() as usize + 8;
        let cap = min_samples.max(32).next_power_of_two();

        let mut taps = [TapSlot::new(sr); MAX_DELAY_TAPS];
        taps[0].enabled = true;
        taps[0].delay_ms.reset(250.0f32.min(max_ms));
        taps[0].gain.reset(0.7);

        let mut lp_l = OnePoleFilter::new();
        let mut lp_r = OnePoleFilter::new();
        let cut = (8_000.0f32).min(sr * 0.45) / sr;
        lp_l.set_lowpass(cut);
        lp_r.set_lowpass(cut);

        Self {
            sample_rate: sr,
            max_delay_ms: max_ms,
            buf_l: vec![0.0; cap],
            buf_r: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            taps,
            routing: DelayRouting::Stereo,
            feedback: ParameterSmoother::new(sr, 10.0, 0.35),
            feedback_delay_ms: ParameterSmoother::new(sr, 25.0, 250.0f32.min(max_ms)),
            mix: ParameterSmoother::new(sr, 10.0, 0.5),
            lp_l,
            lp_r,
            dc_l: DcBlocker::new(sr, 40.0),
            dc_r: DcBlocker::new(sr, 40.0),
        }
    }

    /// Convenience constructor configured as a classic ping-pong stereo delay.
    pub fn ping_pong(sample_rate: f32, delay_ms: f32, feedback: f32, mix: f32) -> Self {
        let max_ms = sanitize(delay_ms, 300.0, 10.0, 5_000.0).max(1_000.0);
        let mut d = Self::new(sample_rate, max_ms);
        let delay = sanitize(delay_ms, 300.0, 1.0, d.max_delay_ms);
        d.set_routing(DelayRouting::PingPong);
        d.set_tap(
            0,
            DelayTap {
                delay_ms: delay,
                gain: 1.0,
                pan: 0.0,
                enabled: true,
            },
        );
        d.taps[0].delay_ms.reset(delay);
        d.taps[0].gain.reset(1.0);
        d.taps[0].pan.reset(0.0);
        d.feedback_delay_ms.reset(delay);
        d.set_feedback(feedback);
        d.feedback.reset(sanitize(feedback, 0.4, 0.0, 0.95));
        d.set_mix(mix);
        d.mix.reset(sanitize(mix, 0.5, 0.0, 1.0));
        d
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Configure tap `index` (`0..MAX_DELAY_TAPS`).
    pub fn set_tap(&mut self, index: usize, tap: DelayTap) {
        if let Some(slot) = self.taps.get_mut(index) {
            slot.enabled = tap.enabled;
            slot.delay_ms
                .set_target(sanitize(tap.delay_ms, 250.0, 0.5, self.max_delay_ms));
            slot.gain.set_target(sanitize(tap.gain, 0.5, 0.0, 1.5));
            slot.pan.set_target(sanitize(tap.pan, 0.0, -1.0, 1.0));
            if index == 0 {
                self.feedback_delay_ms
                    .set_target(sanitize(tap.delay_ms, 250.0, 0.5, self.max_delay_ms));
            }
        }
    }

    /// Enable or disable tap `index`.
    pub fn set_tap_enabled(&mut self, index: usize, enabled: bool) {
        if let Some(slot) = self.taps.get_mut(index) {
            slot.enabled = enabled;
        }
    }

    /// Set feedback routing ([`DelayRouting::Stereo`] or [`DelayRouting::PingPong`]).
    pub fn set_routing(&mut self, routing: DelayRouting) {
        self.routing = routing;
    }

    /// Set feedback amount (`0.0..=0.95`).
    pub fn set_feedback(&mut self, feedback: f32) {
        self.feedback
            .set_target(sanitize(feedback, 0.35, 0.0, 0.95));
    }

    /// Set explicit feedback tap delay in ms (`0.5..=max_delay_ms`).
    pub fn set_feedback_delay_ms(&mut self, ms: f32) {
        self.feedback_delay_ms
            .set_target(sanitize(ms, 250.0, 0.5, self.max_delay_ms));
    }

    /// Set feedback loop low-pass cutoff in Hz (`500.0..=0.45 * sr`).
    pub fn set_lowpass_hz(&mut self, hz: f32) {
        let cut = sanitize(hz, 8_000.0, 500.0, self.sample_rate * 0.45) / self.sample_rate;
        self.lp_l.set_lowpass(cut);
        self.lp_r.set_lowpass(cut);
    }

    /// Set feedback loop DC/high-pass cutoff in Hz (`5.0..=1000.0`).
    pub fn set_highpass_hz(&mut self, hz: f32) {
        let cut = sanitize(hz, 40.0, 5.0, 1_000.0_f32.min(self.sample_rate * 0.3));
        self.dc_l.set_cutoff(cut);
        self.dc_r.set_cutoff(cut);
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.5, 0.0, 1.0));
    }

    /// Clear delay buffers and filter state.
    pub fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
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
        let fb = self.feedback.process_sample();
        let fb_ms = self.feedback_delay_ms.process_sample();
        let mix = self.mix.process_sample();
        let ms_to_samp = 0.001 * self.sample_rate;

        let mut wet_l = 0.0f32;
        let mut wet_r = 0.0f32;

        for tap in &mut self.taps {
            let d_ms = tap.delay_ms.process_sample();
            let gain = tap.gain.process_sample();
            let pan = tap.pan.process_sample();
            if !tap.enabled || gain <= 1e-6 {
                continue;
            }
            let d_samp = d_ms * ms_to_samp;
            let tl = Self::read_hermite_raw(&self.buf_l, self.mask, self.write_idx, d_samp);
            let tr = Self::read_hermite_raw(&self.buf_r, self.mask, self.write_idx, d_samp);
            let mono_tap = (tl + tr) * 0.5;

            // Constant-power pan of tap, blended with stereo tap image.
            let angle = (pan + 1.0) * 0.5 * FRAC_PI_2;
            let (sin_p, cos_p) = angle.sin_cos();
            let panned_l = mono_tap * cos_p;
            let panned_r = mono_tap * sin_p;

            // If pan is near 0, preserve true stereo L/R; as |pan| approaches 1, pan toward target side.
            let pan_amt = pan.abs();
            wet_l += (tl * (1.0 - pan_amt) + panned_l * pan_amt * 1.4142135) * gain;
            wet_r += (tr * (1.0 - pan_amt) + panned_r * pan_amt * 1.4142135) * gain;
        }

        let fb_samp = fb_ms * ms_to_samp;
        let fb_read_l = self.read_hermite(&self.buf_l, fb_samp);
        let fb_read_r = self.read_hermite(&self.buf_r, fb_samp);

        let damp_l = self.dc_l.process(self.lp_l.process(fb_read_l));
        let damp_r = self.dc_r.process(self.lp_r.process(fb_read_r));

        let (write_l, write_r) = match self.routing {
            DelayRouting::Stereo => (left + damp_l * fb, right + damp_r * fb),
            DelayRouting::PingPong => {
                // Inject stereo input into L (summed) and cross-feed R <-> L
                let in_mono = (left + right) * 0.5;
                (in_mono + damp_r * fb, damp_l * fb)
            }
        };

        // Soft safety limiter in feedback buffer
        self.buf_l[self.write_idx] = flush_denormal((write_l * 0.5).tanh() * 2.0);
        self.buf_r[self.write_idx] = flush_denormal((write_r * 0.5).tanh() * 2.0);
        self.write_idx = (self.write_idx + 1) & self.mask;

        (
            sanitize_sample(left * (1.0 - mix) + wet_l * mix),
            sanitize_sample(right * (1.0 - mix) + wet_r * mix),
        )
    }

    #[inline(always)]
    fn read_hermite_raw(buf: &[f32], mask: usize, write_idx: usize, delay_samples: f32) -> f32 {
        let max_d = (buf.len() - 4) as f32;
        let d = delay_samples.clamp(1.0, max_d);
        let read_pos = (write_idx as f32) - d + buf.len() as f32;
        let idx1 = read_pos.floor() as usize;
        let frac = read_pos - idx1 as f32;

        let y0 = buf[(idx1 + buf.len() - 1) & mask];
        let y1 = buf[idx1 & mask];
        let y2 = buf[(idx1 + 1) & mask];
        let y3 = buf[(idx1 + 2) & mask];
        HermiteInterpolator::interpolate(y0, y1, y2, y3, frac)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_stays_silent() {
        let mut delay = MultiTapDelay::new(48_000.0, 1_000.0);
        for _ in 0..2048 {
            let (l, r) = delay.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn multi_tap_places_echoes_at_configured_times() {
        let sr = 48_000.0;
        let mut delay = MultiTapDelay::new(sr, 500.0);
        delay.set_feedback(0.0);
        delay.set_mix(1.0);
        delay.set_tap(
            0,
            DelayTap {
                delay_ms: 10.0, // 480 samples
                gain: 0.8,
                pan: -1.0,
                enabled: true,
            },
        );
        delay.set_tap(
            1,
            DelayTap {
                delay_ms: 20.0, // 960 samples
                gain: 0.6,
                pan: 1.0,
                enabled: true,
            },
        );
        for _ in 0..24_000 {
            delay.process_stereo(0.0, 0.0);
        }

        let mut out_l = Vec::with_capacity(1200);
        let mut out_r = Vec::with_capacity(1200);
        for i in 0..1200 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, r) = delay.process_stereo(x, x);
            out_l.push(l);
            out_r.push(r);
        }
        assert!(out_l[480].abs() > 0.5, "tap 0 missing on left: {}", out_l[480]);
        assert!(out_r[960].abs() > 0.4, "tap 1 missing on right: {}", out_r[960]);
    }

    #[test]
    fn ping_pong_alternates_between_channels() {
        let sr = 48_000.0;
        let mut delay = MultiTapDelay::ping_pong(sr, 10.0, 0.7, 1.0);
        delay.set_lowpass_hz(20_000.0);

        // First echo (480 samples): buf_l -> panned left (tap 0 pan = -0.85)
        // Second echo (960 samples): buf_l -> buf_r -> right channel!
        let mut out_l = Vec::with_capacity(1200);
        let mut out_r = Vec::with_capacity(1200);
        for i in 0..1200 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, r) = delay.process_stereo(x, x);
            out_l.push(l);
            out_r.push(r);
        }
        assert!(out_l[480].abs() > out_r[480].abs() * 2.0, "1st echo should be left");
        assert!(out_r[960].abs() > out_l[960].abs() * 2.0, "2nd echo should be right");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut delay = MultiTapDelay::new(48_000.0, 500.0);
        delay.set_feedback(f32::NAN);
        delay.set_lowpass_hz(f32::INFINITY);
        delay.set_highpass_hz(f32::NEG_INFINITY);
        delay.set_mix(f32::NAN);
        delay.set_tap(
            0,
            DelayTap {
                delay_ms: f32::NAN,
                gain: f32::INFINITY,
                pan: f32::NEG_INFINITY,
                enabled: true,
            },
        );

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            let (l, r) = delay.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        delay.reset();
        assert_eq!(delay.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut delay = MultiTapDelay::new(48_000.0, 250.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = delay.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
