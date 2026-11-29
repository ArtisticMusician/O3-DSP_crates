//! Leslie-style dual-rotor rotary speaker simulation.
//!
//! Models a classic two-way rotating speaker cabinet:
//! - Subtle tube preamp saturation on the input.
//! - 4th-order Linkwitz-Riley crossover at `800 Hz` splitting the signal into
//!   **Horn** (treble) and **Drum** (bass) rotors.
//! - Independent mechanical acceleration/deceleration inertia (the lighter horn
//!   spins up and down noticeably faster than the heavy bass drum).
//! - Stereo dual-mic Doppler pitch shift (`HermiteInterpolator` delay lines),
//!   directional amplitude modulation, and off-axis HF cabinet roll-off.

use crate::synthesis::filters::{CrossoverOrder, LinkwitzRileyCrossover, OnePoleFilter};
use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother};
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

/// Target speed setting for [`RotarySpeaker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RotarySpeed {
    /// Slow chorale speed (~0.8 Hz horn / ~0.7 Hz drum).
    #[default]
    Slow,
    /// Fast tremolo speed (~6.8 Hz horn / ~5.8 Hz drum).
    Fast,
    /// Mechanical brake (rotors coast down to 0 Hz).
    Brake,
}

#[derive(Debug, Clone)]
struct RotorDelay {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
    base_delay: f32,
}

impl RotorDelay {
    fn new(sample_rate: f32) -> Self {
        let base_delay = 0.006 * sample_rate;
        let cap = ((0.020 * sample_rate).ceil() as usize)
            .max(32)
            .next_power_of_two();
        Self {
            buf: vec![0.0; cap],
            mask: cap - 1,
            write: 0,
            base_delay,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
    }

    #[inline(always)]
    fn push_and_read_pair(&mut self, x: f32, d_l: f32, d_r: f32) -> (f32, f32) {
        self.buf[self.write] = x;
        let out_l = self.read_hermite(d_l);
        let out_r = self.read_hermite(d_r);
        self.write = (self.write + 1) & self.mask;
        (out_l, out_r)
    }

    #[inline(always)]
    fn read_hermite(&self, delay_samples: f32) -> f32 {
        let max_d = (self.buf.len() - 4) as f32;
        let d = delay_samples.clamp(2.0, max_d);
        let read_pos = (self.write as f32) - d + self.buf.len() as f32;
        let idx1 = read_pos.floor() as usize;
        let frac = read_pos - idx1 as f32;

        let y0 = self.buf[(idx1 + self.buf.len() - 1) & self.mask];
        let y1 = self.buf[idx1 & self.mask];
        let y2 = self.buf[(idx1 + 1) & self.mask];
        let y3 = self.buf[(idx1 + 2) & self.mask];
        HermiteInterpolator::interpolate(y0, y1, y2, y3, frac)
    }
}

/// Real-time, zero-allocation Leslie dual-rotor speaker simulator.
#[derive(Debug, Clone)]
pub struct RotarySpeaker {
    sample_rate: f32,
    speed: RotarySpeed,
    horn_slow_hz: f32,
    horn_fast_hz: f32,
    drum_slow_hz: f32,
    drum_fast_hz: f32,
    horn_rate: f32,
    drum_rate: f32,
    horn_phase: f32,
    drum_phase: f32,
    horn_up_coef: f32,
    horn_down_coef: f32,
    drum_up_coef: f32,
    drum_down_coef: f32,
    drive: f32,
    horn_balance: f32,
    mic_spread: f32,
    doppler_depth: f32,
    mix: ParameterSmoother,
    xo: LinkwitzRileyCrossover,
    horn_delay: RotorDelay,
    drum_delay: RotorDelay,
    horn_lp_l: OnePoleFilter,
    horn_lp_r: OnePoleFilter,
}

impl Default for RotarySpeaker {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl RotarySpeaker {
    /// Create a new rotary speaker simulator (`Slow` speed, `800 Hz` crossover).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let horn_slow_hz = 0.8;
        let drum_slow_hz = 0.7;

        Self {
            sample_rate: sr,
            speed: RotarySpeed::Slow,
            horn_slow_hz,
            horn_fast_hz: 6.8,
            drum_slow_hz,
            drum_fast_hz: 5.8,
            horn_rate: horn_slow_hz,
            drum_rate: drum_slow_hz,
            horn_phase: 0.0,
            drum_phase: 0.25,
            horn_up_coef: (-1.0 / (0.8 * sr)).exp(),
            horn_down_coef: (-1.0 / (1.1 * sr)).exp(),
            drum_up_coef: (-1.0 / (2.5 * sr)).exp(),
            drum_down_coef: (-1.0 / (3.2 * sr)).exp(),
            drive: 0.15,
            horn_balance: 0.0,
            mic_spread: 0.85,
            doppler_depth: 0.75,
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            xo: LinkwitzRileyCrossover::new(sr, 800.0f32.min(sr * 0.45), CrossoverOrder::Fourth),
            horn_delay: RotorDelay::new(sr),
            drum_delay: RotorDelay::new(sr),
            horn_lp_l: OnePoleFilter::new(),
            horn_lp_r: OnePoleFilter::new(),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current instantaneous horn rotor frequency in Hz.
    #[inline(always)]
    pub fn horn_rate_hz(&self) -> f32 {
        self.horn_rate
    }

    /// Current instantaneous drum rotor frequency in Hz.
    #[inline(always)]
    pub fn drum_rate_hz(&self) -> f32 {
        self.drum_rate
    }

    /// Set target rotor speed ([`RotarySpeed::Slow`], [`RotarySpeed::Fast`], or [`RotarySpeed::Brake`]).
    pub fn set_speed(&mut self, speed: RotarySpeed) {
        self.speed = speed;
    }

    /// Configure slow and fast horn rotor rates in Hz (`0.1..=15.0`).
    pub fn set_horn_rates_hz(&mut self, slow: f32, fast: f32) {
        self.horn_slow_hz = sanitize(slow, 0.8, 0.1, 15.0);
        self.horn_fast_hz = sanitize(fast, 6.8, 0.1, 15.0);
    }

    /// Configure slow and fast drum rotor rates in Hz (`0.1..=15.0`).
    pub fn set_drum_rates_hz(&mut self, slow: f32, fast: f32) {
        self.drum_slow_hz = sanitize(slow, 0.7, 0.1, 15.0);
        self.drum_fast_hz = sanitize(fast, 5.8, 0.1, 15.0);
    }

    /// Set tube preamp saturation drive (`0.0..=1.0`).
    pub fn set_drive(&mut self, drive: f32) {
        self.drive = sanitize(drive, 0.15, 0.0, 1.0);
    }

    /// Set horn-to-drum balance (`-1.0` = drum heavy, `0.0` = balanced, `+1.0` = horn heavy).
    pub fn set_horn_balance(&mut self, balance: f32) {
        self.horn_balance = sanitize(balance, 0.0, -1.0, 1.0);
    }

    /// Set virtual stereo microphone separation (`0.0` = mono, `1.0` = wide stereo).
    pub fn set_mic_spread(&mut self, spread: f32) {
        self.mic_spread = sanitize(spread, 0.85, 0.0, 1.0);
    }

    /// Set Doppler pitch modulation depth (`0.0..=1.0`).
    pub fn set_doppler_depth(&mut self, depth: f32) {
        self.doppler_depth = sanitize(depth, 0.75, 0.0, 1.0);
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear delay lines, crossover, filters, and reset rotor speeds to target.
    pub fn reset(&mut self) {
        self.xo.reset();
        self.horn_delay.reset();
        self.drum_delay.reset();
        self.horn_lp_l.reset();
        self.horn_lp_r.reset();
        self.horn_phase = 0.0;
        self.drum_phase = 0.25;
        let (ht, dt) = self.target_rates();
        self.horn_rate = ht;
        self.drum_rate = dt;
    }

    #[inline(always)]
    fn target_rates(&self) -> (f32, f32) {
        match self.speed {
            RotarySpeed::Slow => (self.horn_slow_hz, self.drum_slow_hz),
            RotarySpeed::Fast => (self.horn_fast_hz, self.drum_fast_hz),
            RotarySpeed::Brake => (0.0, 0.0),
        }
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let mix = self.mix.process_sample();
        let (target_h, target_d) = self.target_rates();

        let hc = if target_h > self.horn_rate {
            self.horn_up_coef
        } else {
            self.horn_down_coef
        };
        let dc = if target_d > self.drum_rate {
            self.drum_up_coef
        } else {
            self.drum_down_coef
        };
        self.horn_rate = flush_denormal(hc * self.horn_rate + (1.0 - hc) * target_h);
        self.drum_rate = flush_denormal(dc * self.drum_rate + (1.0 - dc) * target_d);

        self.horn_phase = (self.horn_phase + self.horn_rate / self.sample_rate).fract();
        self.drum_phase = (self.drum_phase + self.drum_rate / self.sample_rate).fract();

        let mono = (left + right) * 0.5;
        let pre = if self.drive > 0.01 {
            let g = 1.0 + self.drive * 3.0;
            (mono * g).tanh() / g
        } else {
            mono
        };

        let (drum_in, horn_in) = self.xo.process(pre);

        // Stereo mic phase separation (up to 180 degrees)
        let mic_offset = 0.5 * self.mic_spread;
        let h_ang_l = TAU * self.horn_phase;
        let h_ang_r = TAU * (self.horn_phase + mic_offset);
        let d_ang_l = TAU * self.drum_phase;
        let d_ang_r = TAU * (self.drum_phase + mic_offset * 0.8);

        let h_exc = self.doppler_depth * 0.0018 * self.sample_rate;
        let d_exc = self.doppler_depth * 0.0010 * self.sample_rate;

        let (hl_del, hr_del) = self.horn_delay.push_and_read_pair(
            horn_in,
            self.horn_delay.base_delay + h_ang_l.sin() * h_exc,
            self.horn_delay.base_delay + h_ang_r.sin() * h_exc,
        );
        let (dl_del, dr_del) = self.drum_delay.push_and_read_pair(
            drum_in,
            self.drum_delay.base_delay + d_ang_l.sin() * d_exc,
            self.drum_delay.base_delay + d_ang_r.sin() * d_exc,
        );

        // Off-axis HF shading & directional AM
        let h_front_l = 0.5 + 0.5 * h_ang_l.cos();
        let h_front_r = 0.5 + 0.5 * h_ang_r.cos();
        let cut_l = (3_000.0 + h_front_l * 12_000.0).min(self.sample_rate * 0.45) / self.sample_rate;
        let cut_r = (3_000.0 + h_front_r * 12_000.0).min(self.sample_rate * 0.45) / self.sample_rate;
        self.horn_lp_l.set_lowpass(cut_l);
        self.horn_lp_r.set_lowpass(cut_r);

        let horn_gain = 1.0 + self.horn_balance * 0.4;
        let drum_gain = 1.0 - self.horn_balance * 0.4;

        let h_l = self.horn_lp_l.process(hl_del) * (0.65 + 0.35 * h_front_l) * horn_gain;
        let h_r = self.horn_lp_r.process(hr_del) * (0.65 + 0.35 * h_front_r) * horn_gain;
        let d_l = dl_del * (0.78 + 0.22 * d_ang_l.cos()) * drum_gain;
        let d_r = dr_del * (0.78 + 0.22 * d_ang_r.cos()) * drum_gain;

        let wet_l = h_l + d_l;
        let wet_r = h_r + d_r;

        (
            sanitize_sample(left * (1.0 - mix) + wet_l * mix),
            sanitize_sample(right * (1.0 - mix) + wet_r * mix),
        )
    }

    /// Process one mono sample into stereo.
    #[inline(always)]
    pub fn process_mono(&mut self, sample: f32) -> (f32, f32) {
        self.process_stereo(sample, sample)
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
        let mut rot = RotarySpeaker::new(48_000.0);
        for _ in 0..1024 {
            assert_eq!(rot.process_stereo(0.0, 0.0), (0.0, 0.0));
        }
    }

    #[test]
    fn horn_accelerates_faster_than_drum_and_brake_stops() {
        let sr = 48_000.0;
        let mut rot = RotarySpeaker::new(sr);
        rot.set_speed(RotarySpeed::Fast);

        for _ in 0..24_000 {
            rot.process_mono(0.0);
        }
        let horn_frac = (rot.horn_rate_hz() - 0.8) / (6.8 - 0.8);
        let drum_frac = (rot.drum_rate_hz() - 0.7) / (5.8 - 0.7);
        assert!(
            horn_frac > drum_frac + 0.1,
            "expected horn to spin up faster: horn={horn_frac}, drum={drum_frac}"
        );

        rot.set_speed(RotarySpeed::Brake);
        for _ in 0..240_000 {
            rot.process_mono(0.0);
        }
        assert!(rot.horn_rate_hz() < 0.2 && rot.drum_rate_hz() < 0.5);
    }

    #[test]
    fn spinning_rotors_create_stereo_modulation_on_mono_input() {
        let sr = 48_000.0;
        let mut rot = RotarySpeaker::new(sr);
        rot.set_speed(RotarySpeed::Fast);
        for _ in 0..96_000 {
            rot.process_mono(0.0);
        }
        let mut max_diff = 0.0f32;
        for i in 0..8_192 {
            let x = (TAU * 1_200.0 * i as f32 / sr).sin() * 0.5;
            let (l, r) = rot.process_mono(x);
            max_diff = max_diff.max((l - r).abs());
        }
        assert!(max_diff > 0.05, "rotary failed to create stereo image: {max_diff}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut rot = RotarySpeaker::new(48_000.0);
        rot.set_horn_rates_hz(f32::NAN, f32::INFINITY);
        rot.set_drum_rates_hz(f32::NEG_INFINITY, f32::NAN);
        rot.set_drive(f32::NAN);
        rot.set_horn_balance(f32::NAN);
        rot.set_mic_spread(f32::NAN);
        rot.set_doppler_depth(f32::NAN);
        rot.set_mix(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e4 } else { -1e4 };
            let (l, r) = rot.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        rot.reset();
        assert_eq!(rot.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut rot = RotarySpeaker::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = rot.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
