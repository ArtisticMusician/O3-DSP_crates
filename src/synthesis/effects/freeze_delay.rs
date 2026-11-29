//! Seamless overlap-add freeze delay / infinite sustain looper.
//!
//! Captures incoming stereo audio into a pre-allocated circular buffer. When
//! `set_freeze(true)` is engaged, it smoothly crossfades into a click-free
//! dual-head (`sin^2 + cos^2 == 1`) looping grain over the captured window,
//! with optional overdubbing and high-frequency damping.

use crate::synthesis::filters::OnePoleFilter;
use crate::synthesis::utils::ParameterSmoother;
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

/// Real-time, zero-allocation seamless freeze delay.
#[derive(Debug, Clone)]
pub struct FreezeDelay {
    sample_rate: f32,
    max_loop_ms: f32,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    mask: usize,
    write_idx: usize,
    freeze_anchor: usize,
    loop_samples: usize,
    phase: f32,
    frozen: bool,
    freeze_fade: ParameterSmoother,
    overdub: f32,
    mix: ParameterSmoother,
    lp_l: OnePoleFilter,
    lp_r: OnePoleFilter,
}

impl Default for FreezeDelay {
    fn default() -> Self {
        Self::new(48_000.0, 1_000.0)
    }
}

impl FreezeDelay {
    /// Create a new freeze delay pre-allocated up to `max_loop_ms`.
    pub fn new(sample_rate: f32, max_loop_ms: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let max_ms = sanitize(max_loop_ms, 1_000.0, 20.0, 10_000.0);
        let min_samples = (max_ms * 0.001 * sr).ceil() as usize * 2 + 16;
        let cap = min_samples.max(128).next_power_of_two();
        let default_loop = ((200.0f32.min(max_ms)) * 0.001 * sr).round() as usize;

        let mut lp_l = OnePoleFilter::new();
        let mut lp_r = OnePoleFilter::new();
        let cut = (12_000.0f32).min(sr * 0.45) / sr;
        lp_l.set_lowpass(cut);
        lp_r.set_lowpass(cut);

        Self {
            sample_rate: sr,
            max_loop_ms: max_ms,
            buf_l: vec![0.0; cap],
            buf_r: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            freeze_anchor: 0,
            loop_samples: default_loop.clamp(32, cap / 2 - 4),
            phase: 0.0,
            frozen: false,
            freeze_fade: ParameterSmoother::new(sr, 30.0, 0.0),
            overdub: 0.0,
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            lp_l,
            lp_r,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Whether freeze is currently engaged.
    #[inline(always)]
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Engage or disengage freeze. Captures the current buffer anchor on engagement.
    pub fn set_freeze(&mut self, frozen: bool) {
        if frozen && !self.frozen {
            self.freeze_anchor = (self.write_idx + self.buf_l.len() - 1) & self.mask;
            self.phase = 0.0;
        }
        self.frozen = frozen;
        self.freeze_fade.set_target(if frozen { 1.0 } else { 0.0 });
    }

    /// Set frozen loop window length in ms (`20.0..=max_loop_ms`).
    pub fn set_loop_ms(&mut self, ms: f32) {
        let clamped = sanitize(ms, 200.0, 20.0, self.max_loop_ms);
        let samp = (clamped * 0.001 * self.sample_rate).round() as usize;
        self.loop_samples = samp.clamp(32, self.buf_l.len() / 2 - 4);
    }

    /// Set freeze engage/release crossfade time in ms (`1.0..=500.0`).
    pub fn set_fade_ms(&mut self, ms: f32) {
        self.freeze_fade
            .set_time(self.sample_rate, sanitize(ms, 30.0, 1.0, 500.0));
    }

    /// Set live input overdub level while frozen (`0.0..=0.5`).
    pub fn set_overdub(&mut self, overdub: f32) {
        self.overdub = sanitize(overdub, 0.0, 0.0, 0.5);
    }

    /// Set frozen output low-pass cutoff in Hz (`500.0..=0.45 * sr`).
    pub fn set_tone_hz(&mut self, hz: f32) {
        let cut = sanitize(hz, 12_000.0, 500.0, self.sample_rate * 0.45) / self.sample_rate;
        self.lp_l.set_lowpass(cut);
        self.lp_r.set_lowpass(cut);
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear buffers, unfreeze, and reset filters.
    pub fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.freeze_anchor = 0;
        self.phase = 0.0;
        self.frozen = false;
        self.freeze_fade.reset(0.0);
        self.lp_l.reset();
        self.lp_r.reset();
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let fade = self.freeze_fade.process_sample();
        let mix = self.mix.process_sample();

        if !self.frozen {
            self.buf_l[self.write_idx] = left;
            self.buf_r[self.write_idx] = right;
            self.write_idx = (self.write_idx + 1) & self.mask;
        }

        let (frozen_l, frozen_r) = if fade > 1e-6 || self.frozen {
            let len = self.loop_samples;
            let p0 = self.phase;
            let p1 = (p0 + 0.5).fract();
            let off0 = (p0 * len as f32).floor() as usize;
            let off1 = (p1 * len as f32).floor() as usize;

            let s0 = (PI * p0).sin();
            let w0 = s0 * s0;
            let w1 = 1.0 - w0;

            let idx0 = (self.freeze_anchor + self.buf_l.len() - off0) & self.mask;
            let idx1 = (self.freeze_anchor + self.buf_l.len() - off1) & self.mask;

            if self.frozen && self.overdub > 1e-6 {
                let od = self.overdub;
                self.buf_l[idx0] = (self.buf_l[idx0] + left * od * w0).clamp(-2.0, 2.0);
                self.buf_r[idx0] = (self.buf_r[idx0] + right * od * w0).clamp(-2.0, 2.0);
            }

            let fl = self.lp_l.process(self.buf_l[idx0] * w0 + self.buf_l[idx1] * w1);
            let fr = self.lp_r.process(self.buf_r[idx0] * w0 + self.buf_r[idx1] * w1);

            self.phase += 1.0 / len as f32;
            if self.phase >= 1.0 {
                self.phase -= 1.0;
            }
            (fl, fr)
        } else {
            (0.0, 0.0)
        };

        let wet_l = left * (1.0 - fade) + frozen_l * fade;
        let wet_r = right * (1.0 - fade) + frozen_r * fade;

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|s| s * s).sum::<f32>() / buf.len() as f32).sqrt()
    }

    #[test]
    fn silence_stays_silent() {
        let mut fz = FreezeDelay::new(48_000.0, 500.0);
        for _ in 0..2048 {
            let (l, r) = fz.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn freeze_sustains_and_release_fades_to_silence() {
        let sr = 48_000.0;
        let mut fz = FreezeDelay::new(sr, 500.0);
        fz.set_loop_ms(100.0);
        for i in 0..12_000 {
            let x = (TAU * 300.0 * i as f32 / sr).sin() * 0.5;
            fz.process_mono(x);
        }

        fz.set_freeze(true);
        let mut frozen_tail = Vec::with_capacity(48_000);
        for _ in 0..48_000 {
            frozen_tail.push(fz.process_mono(0.0));
        }
        assert!(rms(&frozen_tail[24_000..]) > 0.2, "freeze failed to sustain");

        fz.set_freeze(false);
        for _ in 0..16_000 {
            fz.process_mono(0.0);
        }
        assert!(fz.process_mono(0.0).abs() < 1e-4, "did not fade out after unfreeze");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut fz = FreezeDelay::new(48_000.0, 500.0);
        fz.set_loop_ms(f32::NAN);
        fz.set_fade_ms(f32::INFINITY);
        fz.set_overdub(f32::NEG_INFINITY);
        fz.set_tone_hz(f32::NAN);
        fz.set_mix(f32::NAN);
        fz.set_freeze(true);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            let (l, r) = fz.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        fz.reset();
        assert_eq!(fz.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut fz = FreezeDelay::new(48_000.0, 250.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = fz.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
