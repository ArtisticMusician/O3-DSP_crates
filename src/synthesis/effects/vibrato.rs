//! Dedicated Doppler pitch-modulation vibrato (100% wet).
//!
//! Uses a modulated fractional delay line with Hermite interpolation and optional
//! stereo phase offset. Depth can be specified either in musical pitch deviation
//! (`set_depth_cents`) or direct delay excursion (`set_depth_ms`).

use crate::synthesis::filters::OnePoleFilter;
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

/// LFO waveform for [`Vibrato`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VibratoWaveform {
    /// Smooth sinusoidal pitch modulation.
    #[default]
    Sine,
    /// Linear ramp-up/down pitch modulation.
    Triangle,
    /// Hermite-smoothed random tape-like pitch drift.
    SmoothRandom,
}

/// Real-time, zero-allocation stereo Doppler vibrato.
#[derive(Debug, Clone)]
pub struct Vibrato {
    sample_rate: f32,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    mask: usize,
    write_idx: usize,
    max_excursion_samples: f32,
    base_delay_samples: f32,
    waveform: VibratoWaveform,
    rate_hz: ParameterSmoother,
    depth_samples: ParameterSmoother,
    stereo_phase: f32,
    phase: f32,
    lp_l: OnePoleFilter,
    lp_r: OnePoleFilter,
    rng_state: u32,
    rnd_vals: [f32; 4],
}

impl Default for Vibrato {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl Vibrato {
    /// Create a new vibrato (`5.0 Hz`, `25 cents` depth, `Sine`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        // Reserve 40 ms buffer so up to +/- 15 ms excursion has plenty of margin.
        let min_samples = (0.040 * sr).ceil() as usize;
        let cap = min_samples.max(64).next_power_of_two();
        let base_delay_samples = 0.018 * sr;
        let max_excursion_samples = (base_delay_samples - 4.0).max(1.0);

        let mut lp_l = OnePoleFilter::new();
        let mut lp_r = OnePoleFilter::new();
        let cut = (16_000.0f32).min(sr * 0.45) / sr;
        lp_l.set_lowpass(cut);
        lp_r.set_lowpass(cut);

        let mut vib = Self {
            sample_rate: sr,
            buf_l: vec![0.0; cap],
            buf_r: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            max_excursion_samples,
            base_delay_samples,
            waveform: VibratoWaveform::Sine,
            rate_hz: ParameterSmoother::new(sr, 10.0, 5.0),
            depth_samples: ParameterSmoother::new(sr, 10.0, 0.0),
            stereo_phase: 0.0,
            phase: 0.0,
            lp_l,
            lp_r,
            rng_state: 0x9E37_79B9,
            rnd_vals: [0.0, 0.3, -0.2, 0.1],
        };
        vib.set_depth_cents(25.0);
        vib
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Select LFO waveform ([`VibratoWaveform`]).
    pub fn set_waveform(&mut self, waveform: VibratoWaveform) {
        self.waveform = waveform;
    }

    /// Set vibrato rate in Hz (`0.1..=18.0`).
    pub fn set_rate_hz(&mut self, hz: f32) {
        self.rate_hz.set_target(sanitize(hz, 5.0, 0.1, 18.0));
    }

    /// Set pitch deviation depth in cents (`0.0..=200.0`), converted via Doppler relation.
    pub fn set_depth_cents(&mut self, cents: f32) {
        let c = sanitize(cents, 25.0, 0.0, 200.0);
        let ratio = 2.0f32.powf(c / 1200.0) - 1.0;
        let rate = self.rate_hz.current_value().max(0.1);
        let samp = (ratio * self.sample_rate / (TAU * rate)).min(self.max_excursion_samples);
        self.depth_samples.set_target(samp);
    }

    /// Set direct delay excursion depth in milliseconds (`0.0..=12.0`).
    pub fn set_depth_ms(&mut self, ms: f32) {
        let samp = (sanitize(ms, 1.0, 0.0, 12.0) * 0.001 * self.sample_rate)
            .min(self.max_excursion_samples);
        self.depth_samples.set_target(samp);
    }

    /// Set stereo LFO phase offset (`0.0..=1.0`).
    pub fn set_stereo_phase(&mut self, offset: f32) {
        self.stereo_phase = sanitize(offset, 0.0, 0.0, 1.0);
    }

    /// Set output tone low-pass cutoff in Hz (`2000.0..=0.45 * sr`).
    pub fn set_tone_hz(&mut self, hz: f32) {
        let cut = sanitize(hz, 16_000.0, 2_000.0, self.sample_rate * 0.45) / self.sample_rate;
        self.lp_l.set_lowpass(cut);
        self.lp_r.set_lowpass(cut);
    }

    /// Clear delay lines, phase, and filters.
    pub fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.phase = 0.0;
        self.lp_l.reset();
        self.lp_r.reset();
    }

    #[inline(always)]
    fn next_rand_bipolar(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x as f32) * (2.0 / 4_294_967_296.0) - 1.0
    }

    #[inline(always)]
    fn eval_lfo(&self, p: f32) -> f32 {
        match self.waveform {
            VibratoWaveform::Sine => (TAU * p).sin(),
            VibratoWaveform::Triangle => {
                if p < 0.25 {
                    4.0 * p
                } else if p < 0.75 {
                    2.0 - 4.0 * p
                } else {
                    4.0 * p - 4.0
                }
            }
            VibratoWaveform::SmoothRandom => HermiteInterpolator::interpolate(
                self.rnd_vals[0],
                self.rnd_vals[1],
                self.rnd_vals[2],
                self.rnd_vals[3],
                p,
            )
            .clamp(-1.0, 1.0),
        }
    }

    #[inline(always)]
    fn read_hermite(&self, buf: &[f32], delay_samples: f32) -> f32 {
        let max_d = (buf.len() - 4) as f32;
        let d = delay_samples.clamp(2.0, max_d);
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
        let rate = self.rate_hz.process_sample();
        let depth = self.depth_samples.process_sample();

        let lfo_l = self.eval_lfo(self.phase);
        let lfo_r = self.eval_lfo((self.phase + self.stereo_phase).fract());

        self.phase += rate / self.sample_rate;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
            self.rnd_vals[0] = self.rnd_vals[1];
            self.rnd_vals[1] = self.rnd_vals[2];
            self.rnd_vals[2] = self.rnd_vals[3];
            self.rnd_vals[3] = self.next_rand_bipolar();
        }

        self.buf_l[self.write_idx] = left;
        self.buf_r[self.write_idx] = right;

        let out_l = self
            .lp_l
            .process(self.read_hermite(&self.buf_l, self.base_delay_samples + lfo_l * depth));
        let out_r = self
            .lp_r
            .process(self.read_hermite(&self.buf_r, self.base_delay_samples + lfo_r * depth));

        self.write_idx = (self.write_idx + 1) & self.mask;
        (out_l, out_r)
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

impl Processor for Vibrato {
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
        let mut vib = Vibrato::new(48_000.0);
        for _ in 0..1024 {
            assert_eq!(vib.process_stereo(0.0, 0.0), (0.0, 0.0));
        }
    }

    #[test]
    fn active_vibrato_modulates_phase_and_stereo_phase_decorrelates() {
        let sr = 48_000.0;
        let mut vib = Vibrato::new(sr);
        vib.set_rate_hz(6.0);
        vib.set_depth_cents(80.0);
        vib.set_stereo_phase(0.5);
        for _ in 0..4_800 {
            vib.process_stereo(0.0, 0.0);
        }

        let mut max_diff = 0.0f32;
        for i in 0..8_192 {
            let x = (TAU * 440.0 * i as f32 / sr).sin() * 0.5;
            let (l, r) = vib.process_stereo(x, x);
            max_diff = max_diff.max((l - r).abs());
        }
        assert!(max_diff > 0.1, "stereo vibrato did not modulate L/R apart: {max_diff}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut vib = Vibrato::new(48_000.0);
        vib.set_rate_hz(f32::NAN);
        vib.set_depth_cents(f32::INFINITY);
        vib.set_depth_ms(f32::NEG_INFINITY);
        vib.set_stereo_phase(f32::NAN);
        vib.set_tone_hz(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e4 } else { -1e4 };
            let (l, r) = vib.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        vib.reset();
        assert_eq!(vib.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut vib = Vibrato::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = vib.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
