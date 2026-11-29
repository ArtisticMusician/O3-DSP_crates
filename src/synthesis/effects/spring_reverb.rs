//! Physical 3-spring mechanical reverb tank model.
//!
//! Models three coupled helical springs with:
//! - **20-stage cascaded first-order dispersive allpass chains** per spring, producing
//!   authentic frequency-dependent group-delay chirp ("boing" / "drip").
//! - **Mechanical bandpass & damping**: 120 Hz DC/high-pass + configurable HF roll-off.
//! - **Coil saturation** (`tanh`) and subtle tension modulation.
//! - **Inter-spring coupling** (~10% cross-feed) and adjustable stereo width.

use crate::synthesis::effects::mid_side::MidSideCodec;
use crate::synthesis::filters::{DcBlocker, OnePoleFilter};
use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother};
use std::f32::consts::TAU;

const DISPERSION_STAGES: usize = 20;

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

#[derive(Debug, Clone)]
struct SpringUnit {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
    base_delay: f32,
    ap_x1: [f32; DISPERSION_STAGES],
    ap_y1: [f32; DISPERSION_STAGES],
    lp: OnePoleFilter,
    dc: DcBlocker,
    last_out: f32,
    lfo_phase: f32,
    lfo_rate_hz: f32,
}

impl SpringUnit {
    fn new(sample_rate: f32, delay_ms: f32, lfo_rate_hz: f32, phase_init: f32) -> Self {
        let base_delay = (delay_ms * 0.001 * sample_rate).max(16.0);
        let cap = (base_delay.ceil() as usize + 32).next_power_of_two();
        let mut lp = OnePoleFilter::new();
        lp.set_lowpass((4_500.0f32).min(sample_rate * 0.45) / sample_rate);

        Self {
            buf: vec![0.0; cap],
            mask: cap - 1,
            write: 0,
            base_delay,
            ap_x1: [0.0; DISPERSION_STAGES],
            ap_y1: [0.0; DISPERSION_STAGES],
            lp,
            dc: DcBlocker::new(sample_rate, 120.0),
            last_out: 0.0,
            lfo_phase: phase_init,
            lfo_rate_hz,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
        self.ap_x1 = [0.0; DISPERSION_STAGES];
        self.ap_y1 = [0.0; DISPERSION_STAGES];
        self.lp.reset();
        self.dc.reset();
        self.last_out = 0.0;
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

    #[inline]
    fn process(
        &mut self,
        input: f32,
        sample_rate: f32,
        fb: f32,
        ap_coeff: f32,
        drive: f32,
    ) -> f32 {
        self.lfo_phase = (self.lfo_phase + self.lfo_rate_hz / sample_rate).fract();
        let wobble = (TAU * self.lfo_phase).sin() * 1.5;

        let delayed = self.read_hermite(self.base_delay + wobble);

        // 20-stage dispersive allpass chain
        let mut dispersed = delayed;
        for i in 0..DISPERSION_STAGES {
            let x = dispersed;
            let y = flush_denormal(ap_coeff * (x - self.ap_y1[i]) + self.ap_x1[i]);
            self.ap_x1[i] = x;
            self.ap_y1[i] = y;
            dispersed = y;
        }

        let filtered = self.dc.process(self.lp.process(dispersed));
        let saturated = if drive > 0.01 {
            let g = 1.0 + drive * 3.0;
            (filtered * g).tanh() / g
        } else {
            filtered
        };

        self.buf[self.write] = flush_denormal(input + saturated * fb);
        self.write = (self.write + 1) & self.mask;
        self.last_out = flush_denormal(saturated);
        self.last_out
    }
}

/// Real-time, zero-allocation 3-spring mechanical reverb model.
#[derive(Debug, Clone)]
pub struct SpringReverb {
    sample_rate: f32,
    springs: [SpringUnit; 3],
    decay: ParameterSmoother,
    dispersion: f32,
    drive: f32,
    width: ParameterSmoother,
    mix: ParameterSmoother,
}

impl Default for SpringReverb {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SpringReverb {
    /// Create a new 3-spring mechanical reverb tank.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        Self {
            sample_rate: sr,
            springs: [
                SpringUnit::new(sr, 29.3, 0.71, 0.0),
                SpringUnit::new(sr, 37.1, 0.93, 0.33),
                SpringUnit::new(sr, 43.7, 1.17, 0.67),
            ],
            decay: ParameterSmoother::new(sr, 20.0, 0.68),
            dispersion: 0.65,
            drive: 0.25,
            width: ParameterSmoother::new(sr, 10.0, 0.75),
            mix: ParameterSmoother::new(sr, 10.0, 0.35),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Set spring tail decay (`0.0..=1.0`, clamped safely below unity).
    pub fn set_decay(&mut self, decay: f32) {
        let d = sanitize(decay, 0.55, 0.0, 1.0);
        self.decay.set_target(0.20 + d * 0.68);
    }

    /// Set allpass chirp dispersion (`0.0..=1.0`).
    pub fn set_dispersion(&mut self, dispersion: f32) {
        self.dispersion = sanitize(dispersion, 0.65, 0.0, 1.0);
    }

    /// Set spring HF damping (`0.0..=1.0`, higher = darker).
    pub fn set_damping(&mut self, damping: f32) {
        let d = sanitize(damping, 0.4, 0.0, 1.0);
        let hz = 9_500.0 * (1.0 - d * 0.85);
        self.set_tone_hz(hz);
    }

    /// Set spring low-pass tone cutoff in Hz (`1000.0..=10000.0`).
    pub fn set_tone_hz(&mut self, hz: f32) {
        let cut = sanitize(hz, 4_500.0, 1_000.0, 10_000.0_f32.min(self.sample_rate * 0.45))
            / self.sample_rate;
        for spring in &mut self.springs {
            spring.lp.set_lowpass(cut);
        }
    }

    /// Set coil saturation drive (`0.0..=1.0`).
    pub fn set_drive(&mut self, drive: f32) {
        self.drive = sanitize(drive, 0.25, 0.0, 1.0);
    }

    /// Set stereo tank width (`0.0..=1.0`).
    pub fn set_width(&mut self, width: f32) {
        self.width.set_target(sanitize(width, 0.75, 0.0, 1.0));
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.35, 0.0, 1.0));
    }

    /// Clear all spring delay lines, dispersion states, and filters.
    pub fn reset(&mut self) {
        for spring in &mut self.springs {
            spring.reset();
        }
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let fb = self.decay.process_sample();
        let width = self.width.process_sample();
        let mix = self.mix.process_sample();

        let mono_in = (left + right) * 0.5;
        let ap_coeff = self.dispersion * 0.72;

        // Slight 10% inter-spring mechanical coupling
        let prev0 = self.springs[0].last_out;
        let prev1 = self.springs[1].last_out;
        let prev2 = self.springs[2].last_out;

        let in0 = mono_in + 0.05 * (prev1 + prev2);
        let in1 = mono_in + 0.05 * (prev0 + prev2);
        let in2 = mono_in + 0.05 * (prev0 + prev1);

        let s0 = self.springs[0].process(in0, self.sample_rate, fb, ap_coeff, self.drive);
        let s1 = self.springs[1].process(in1, self.sample_rate, fb * 0.98, ap_coeff, self.drive);
        let s2 = self.springs[2].process(in2, self.sample_rate, fb * 0.96, ap_coeff, self.drive);

        // Spread the 3 springs across L / C / R
        let raw_l = (s0 * 0.75 + s1 * 0.5 + s2 * 0.25) * 0.65;
        let raw_r = (s0 * 0.25 + s1 * 0.5 + s2 * 0.75) * 0.65;

        let codec = MidSideCodec::new();
        let frame = codec.encode(raw_l, raw_r);
        let wet_l = frame.mid + frame.side * width;
        let wet_r = frame.mid - frame.side * width;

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

    fn energy(buf: &[f32]) -> f32 {
        buf.iter().map(|s| s * s).sum()
    }

    #[test]
    fn silence_stays_silent() {
        let mut spring = SpringReverb::new(48_000.0);
        for _ in 0..4_096 {
            let (l, r) = spring.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn impulse_chirps_and_decays_cleanly() {
        let mut spring = SpringReverb::new(48_000.0);
        spring.set_decay(0.5);
        spring.set_mix(1.0);
        for _ in 0..4_800 {
            spring.process_stereo(0.0, 0.0);
        }

        let mut out = Vec::with_capacity(96_000);
        for i in 0..96_000 {
            let (l, _) = spring.process_stereo(if i == 0 { 1.0 } else { 0.0 }, 0.0);
            out.push(l);
        }

        let early_e = energy(&out[..24_000]);
        let late_e = energy(&out[72_000..]);
        assert!(early_e > 0.01, "spring produced no tail");
        assert!(late_e < early_e * 0.05, "spring did not decay: early={early_e}, late={late_e}");
    }

    #[test]
    fn dispersion_spreads_impulse_energy() {
        let sr = 48_000.0;
        let run_peak = |disp: f32| -> f32 {
            let mut spring = SpringReverb::new(sr);
            spring.set_decay(0.0);
            spring.set_dispersion(disp);
            spring.set_drive(0.0);
            spring.set_mix(1.0);
            for _ in 0..4_800 {
                spring.process_stereo(0.0, 0.0);
            }
            let mut peak = 0.0f32;
            for i in 0..8_192 {
                let (l, _) = spring.process_stereo(if i == 0 { 1.0 } else { 0.0 }, 0.0);
                peak = peak.max(l.abs());
            }
            peak
        };

        let p_low = run_peak(0.0);
        let p_high = run_peak(1.0);
        assert!(p_high < p_low, "expected high dispersion to smear impulse peak: low={p_low}, high={p_high}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut spring = SpringReverb::new(48_000.0);
        spring.set_decay(f32::NAN);
        spring.set_dispersion(f32::INFINITY);
        spring.set_damping(f32::NEG_INFINITY);
        spring.set_tone_hz(f32::NAN);
        spring.set_drive(f32::NAN);
        spring.set_width(f32::NAN);
        spring.set_mix(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e4 } else { -1e4 };
            let (l, r) = spring.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        spring.reset();
        assert_eq!(spring.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut spring = SpringReverb::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = spring.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
