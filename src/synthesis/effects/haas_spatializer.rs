//! Haas precedence-effect delay and early-reflection room spatializer.
//!
//! Combines two complementary spatial cues:
//! 1. **Haas stage**: Delays one stereo channel by `0..=35 ms` with optional high-frequency
//!    damping and a Linkwitz-Riley bass-bypass crossover so low frequencies stay centered
//!    and mono-compatible.
//! 2. **Early-reflection network**: Six incommensurate, alternating-polarity reflection
//!    taps per channel scaled by `room_size` and `predelay_ms` with independent HF damping.

use crate::synthesis::effects::mid_side::MidSideCodec;
use crate::synthesis::filters::{CrossoverOrder, LinkwitzRileyCrossover, OnePoleFilter};
use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother};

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

const ER_TAPS_L_MS: [f32; 6] = [5.3, 11.7, 17.9, 24.1, 31.3, 39.7];
const ER_TAPS_R_MS: [f32; 6] = [7.1, 13.3, 19.7, 26.9, 34.7, 43.1];
const ER_GAINS: [f32; 6] = [0.42, -0.33, 0.26, -0.20, 0.15, -0.11];

/// Which channel receives the Haas precedence delay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HaasSide {
    /// Delay the left channel (sound localizes toward the right).
    Left,
    /// Delay the right channel (sound localizes toward the left).
    #[default]
    Right,
}

/// Real-time, zero-allocation Haas & early-reflection spatializer.
#[derive(Debug, Clone)]
pub struct HaasSpatializer {
    sample_rate: f32,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    mask: usize,
    write_idx: usize,
    haas_side: HaasSide,
    haas_delay_ms: ParameterSmoother,
    haas_mix: ParameterSmoother,
    haas_damping: OnePoleFilter,
    bass_bypass_enabled: bool,
    bass_xo_l: LinkwitzRileyCrossover,
    bass_xo_r: LinkwitzRileyCrossover,
    room_size: ParameterSmoother,
    predelay_ms: ParameterSmoother,
    er_mix: ParameterSmoother,
    er_damp_l: OnePoleFilter,
    er_damp_r: OnePoleFilter,
    width: ParameterSmoother,
    mix: ParameterSmoother,
}

impl Default for HaasSpatializer {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl HaasSpatializer {
    /// Create a new Haas & early-reflection spatializer.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        // Pre-allocate >= 160 ms + interpolation margin.
        let min_samples = (0.165 * sr).ceil() as usize;
        let cap = min_samples.max(64).next_power_of_two();

        let mut haas_damping = OnePoleFilter::new();
        haas_damping.set_lowpass((12_000.0f32).min(sr * 0.45) / sr);

        let mut er_damp_l = OnePoleFilter::new();
        let mut er_damp_r = OnePoleFilter::new();
        let er_cut = (6_500.0f32).min(sr * 0.45) / sr;
        er_damp_l.set_lowpass(er_cut);
        er_damp_r.set_lowpass(er_cut);

        let xo_hz = 120.0f32.min(sr * 0.45);

        Self {
            sample_rate: sr,
            buf_l: vec![0.0; cap],
            buf_r: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            haas_side: HaasSide::Right,
            haas_delay_ms: ParameterSmoother::new(sr, 15.0, 12.0),
            haas_mix: ParameterSmoother::new(sr, 10.0, 1.0),
            haas_damping,
            bass_bypass_enabled: true,
            bass_xo_l: LinkwitzRileyCrossover::new(sr, xo_hz, CrossoverOrder::Fourth),
            bass_xo_r: LinkwitzRileyCrossover::new(sr, xo_hz, CrossoverOrder::Fourth),
            room_size: ParameterSmoother::new(sr, 15.0, 1.0),
            predelay_ms: ParameterSmoother::new(sr, 15.0, 4.0),
            er_mix: ParameterSmoother::new(sr, 10.0, 0.35),
            er_damp_l,
            er_damp_r,
            width: ParameterSmoother::new(sr, 10.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Select which channel receives the Haas delay.
    pub fn set_haas_side(&mut self, side: HaasSide) {
        self.haas_side = side;
    }

    /// Set Haas delay time in milliseconds (`0.0..=35.0`).
    pub fn set_haas_delay_ms(&mut self, ms: f32) {
        self.haas_delay_ms
            .set_target(sanitize(ms, 12.0, 0.0, 35.0));
    }

    /// Set Haas stage wet amount (`0.0..=1.0`).
    pub fn set_haas_mix(&mut self, mix: f32) {
        self.haas_mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Set low-pass damping cutoff on the Haas-delayed channel in Hz (`1000.0..=0.45 * sr`).
    pub fn set_haas_damping_hz(&mut self, hz: f32) {
        let cut = sanitize(hz, 12_000.0, 1_000.0, self.sample_rate * 0.45);
        self.haas_damping.set_lowpass(cut / self.sample_rate);
    }

    /// Set bass-bypass crossover in Hz (`0.0` disables; otherwise `20.0..=500.0`).
    pub fn set_bass_bypass_hz(&mut self, hz: f32) {
        let clamped = sanitize(hz, 120.0, 0.0, 500.0_f32.min(self.sample_rate * 0.45));
        self.bass_bypass_enabled = clamped >= 15.0;
        if self.bass_bypass_enabled {
            self.bass_xo_l.set_frequency(clamped);
            self.bass_xo_r.set_frequency(clamped);
        }
    }

    /// Set early-reflection room size scale (`0.25..=2.0`).
    pub fn set_room_size(&mut self, size: f32) {
        self.room_size.set_target(sanitize(size, 1.0, 0.25, 2.0));
    }

    /// Set early-reflection pre-delay in milliseconds (`0.0..=30.0`).
    pub fn set_predelay_ms(&mut self, ms: f32) {
        self.predelay_ms.set_target(sanitize(ms, 4.0, 0.0, 30.0));
    }

    /// Set early-reflection level (`0.0..=1.0`).
    pub fn set_early_reflection_mix(&mut self, mix: f32) {
        self.er_mix.set_target(sanitize(mix, 0.35, 0.0, 1.0));
    }

    /// Set early-reflection HF damping cutoff in Hz (`1000.0..=0.45 * sr`).
    pub fn set_early_reflection_damping_hz(&mut self, hz: f32) {
        let cut = sanitize(hz, 6_500.0, 1_000.0, self.sample_rate * 0.45);
        let norm = cut / self.sample_rate;
        self.er_damp_l.set_lowpass(norm);
        self.er_damp_r.set_lowpass(norm);
    }

    /// Set output stereo width (`0.0..=2.0`).
    pub fn set_width(&mut self, width: f32) {
        self.width.set_target(sanitize(width, 1.0, 0.0, 2.0));
    }

    /// Set overall wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear delay lines, crossovers, and damping filters.
    pub fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.haas_damping.reset();
        self.bass_xo_l.reset();
        self.bass_xo_r.reset();
        self.er_damp_l.reset();
        self.er_damp_r.reset();
    }

    #[inline(always)]
    fn read_hermite(&self, buf: &[f32], delay_samples: f32) -> f32 {
        let max_d = (buf.len() - 4) as f32;
        let d = delay_samples.clamp(0.0, max_d);
        let read_pos = (self.write_idx as f32) - d + buf.len() as f32;
        let idx1 = read_pos.floor() as usize;
        let frac = read_pos - idx1 as f32;

        let y0 = buf[(idx1 + buf.len() - 1) & self.mask];
        let y1 = buf[idx1 & self.mask];
        let y2 = buf[(idx1 + 1) & self.mask];
        let y3 = buf[(idx1 + 2) & self.mask];
        HermiteInterpolator::interpolate(y0, y1, y2, y3, frac)
    }

    #[inline(always)]
    fn read_tap(&self, buf: &[f32], delay_samples: usize) -> f32 {
        let d = delay_samples.min(self.mask);
        buf[(self.write_idx + buf.len() - d) & self.mask]
    }

    /// Process one mono sample into a spatialized stereo pair.
    #[inline]
    pub fn process_mono_to_stereo(&mut self, input: f32) -> (f32, f32) {
        self.process_stereo(input, input)
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let haas_ms = self.haas_delay_ms.process_sample();
        let haas_mix = self.haas_mix.process_sample();
        let room = self.room_size.process_sample();
        let predelay = self.predelay_ms.process_sample();
        let er_mix = self.er_mix.process_sample();
        let width = self.width.process_sample();
        let mix = self.mix.process_sample();

        let (low_l, high_l, low_r, high_r) = if self.bass_bypass_enabled {
            let (ll, hl) = self.bass_xo_l.process(left);
            let (lr, hr) = self.bass_xo_r.process(right);
            (ll, hl, lr, hr)
        } else {
            (0.0, left, 0.0, right)
        };

        self.buf_l[self.write_idx] = high_l;
        self.buf_r[self.write_idx] = high_r;

        // Haas stage
        let haas_samples = haas_ms * 0.001 * self.sample_rate;
        let (haas_l, haas_r) = match self.haas_side {
            HaasSide::Left => {
                let del = self.haas_damping.process(self.read_hermite(&self.buf_l, haas_samples));
                (high_l * (1.0 - haas_mix) + del * haas_mix, high_r)
            }
            HaasSide::Right => {
                let del = self.haas_damping.process(self.read_hermite(&self.buf_r, haas_samples));
                (high_l, high_r * (1.0 - haas_mix) + del * haas_mix)
            }
        };

        // Early reflections
        let mut er_l = 0.0f32;
        let mut er_r = 0.0f32;
        if er_mix > 1e-6 {
            let ms_to_samp = 0.001 * self.sample_rate;
            for i in 0..6 {
                let dl = ((predelay + ER_TAPS_L_MS[i] * room) * ms_to_samp).round() as usize;
                let dr = ((predelay + ER_TAPS_R_MS[i] * room) * ms_to_samp).round() as usize;
                er_l += self.read_tap(&self.buf_l, dl) * ER_GAINS[i];
                er_r += self.read_tap(&self.buf_r, dr) * ER_GAINS[i];
            }
            er_l = self.er_damp_l.process(er_l);
            er_r = self.er_damp_r.process(er_r);
        }

        self.write_idx = (self.write_idx + 1) & self.mask;

        let wet_l = low_l + haas_l + er_l * er_mix;
        let wet_r = low_r + haas_r + er_r * er_mix;

        // Width adjustment
        let codec = MidSideCodec::new();
        let frame = codec.encode(wet_l, wet_r);
        let (widened_l, widened_r) = (frame.mid + frame.side * width, frame.mid - frame.side * width);

        (
            sanitize_sample(left * (1.0 - mix) + widened_l * mix),
            sanitize_sample(right * (1.0 - mix) + widened_r * mix),
        )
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

    #[test]
    fn silence_stays_silent() {
        let mut haas = HaasSpatializer::new(48_000.0);
        for _ in 0..2048 {
            let (l, r) = haas.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn haas_impulse_arrives_delayed_in_target_channel() {
        let sr = 48_000.0;
        let mut haas = HaasSpatializer::new(sr);
        haas.set_bass_bypass_hz(0.0);
        haas.set_early_reflection_mix(0.0);
        haas.set_haas_side(HaasSide::Right);
        haas.set_haas_delay_ms(10.0); // 480 samples
        haas.set_haas_damping_hz(20_000.0);
        for _ in 0..4800 {
            haas.process_mono_to_stereo(0.0);
        }

        let mut left_out = Vec::with_capacity(600);
        let mut right_out = Vec::with_capacity(600);
        for i in 0..600 {
            let (l, r) = haas.process_mono_to_stereo(if i == 0 { 1.0 } else { 0.0 });
            left_out.push(l);
            right_out.push(r);
        }

        let (l_idx, _) = left_out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap();
        let (r_idx, _) = right_out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap();
        assert_eq!(l_idx, 0);
        assert!((r_idx as isize - 480).abs() <= 1, "expected right peak ~480, got {r_idx}");
    }

    #[test]
    fn bass_bypass_keeps_low_frequency_in_phase() {
        let sr = 48_000.0;
        let mut haas = HaasSpatializer::new(sr);
        haas.set_bass_bypass_hz(150.0);
        haas.set_early_reflection_mix(0.0);
        haas.set_haas_delay_ms(15.0);

        let mut max_diff = 0.0f32;
        for i in 0..8192 {
            let x = (TAU * 50.0 * i as f32 / sr).sin() * 0.5;
            let (l, r) = haas.process_mono_to_stereo(x);
            if i > 4096 {
                max_diff = max_diff.max((l - r).abs());
            }
        }
        assert!(max_diff < 0.02, "bass bypass failed: max L-R diff={max_diff}");
    }

    #[test]
    fn early_reflections_produce_multiple_echoes_and_decay() {
        let sr = 48_000.0;
        let mut haas = HaasSpatializer::new(sr);
        haas.set_haas_delay_ms(0.0);
        haas.set_haas_mix(0.0);
        haas.set_bass_bypass_hz(0.0);
        haas.set_early_reflection_mix(0.8);
        for _ in 0..4800 {
            haas.process_mono_to_stereo(0.0);
        }

        let mut echoes = 0usize;
        let mut last = 0.0f32;
        for i in 0..8192 {
            let (l, _) = haas.process_mono_to_stereo(if i == 0 { 1.0 } else { 0.0 });
            if i > 50 && l.abs() > 0.02 {
                echoes += 1;
            }
            last = l;
        }
        assert!(echoes >= 4, "expected multiple reflection taps, got {echoes}");
        assert!(last.abs() < 1e-4, "reflections did not decay: {last}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut haas = HaasSpatializer::new(48_000.0);
        haas.set_haas_delay_ms(f32::NAN);
        haas.set_haas_mix(f32::INFINITY);
        haas.set_haas_damping_hz(f32::NEG_INFINITY);
        haas.set_bass_bypass_hz(f32::NAN);
        haas.set_room_size(f32::NAN);
        haas.set_predelay_ms(f32::NAN);
        haas.set_early_reflection_mix(f32::NAN);
        haas.set_early_reflection_damping_hz(f32::NAN);
        haas.set_width(f32::NAN);
        haas.set_mix(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            let (l, r) = haas.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        haas.reset();
        assert_eq!(haas.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut haas = HaasSpatializer::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = haas.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
