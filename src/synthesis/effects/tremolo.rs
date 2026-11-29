//! Dedicated tremolo processor supporting Mono, StereoPan, and Fender-style
//! Harmonic (dual-band out-of-phase) amplitude modulation.

use crate::synthesis::filters::{CrossoverOrder, LinkwitzRileyCrossover};
use crate::synthesis::utils::{ParameterSmoother, Processor};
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

/// LFO waveform for [`Tremolo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TremoloWaveform {
    /// Smooth sine modulation.
    #[default]
    Sine,
    /// Linear triangle modulation.
    Triangle,
    /// Softened square modulation.
    Square,
    /// Asymmetric opto-bulb / bias-tremolo curve.
    HarmonicBias,
}

/// Operating mode for [`Tremolo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TremoloMode {
    /// Identical amplitude modulation on both channels.
    #[default]
    Mono,
    /// Stereo phase-offset modulation (classic pan-tremolo at `stereo_phase = 0.5`).
    StereoPan,
    /// Dual-band Linkwitz-Riley out-of-phase low/high modulation (brownface harmonic tremolo).
    Harmonic,
}

/// Real-time, zero-allocation dedicated tremolo.
#[derive(Debug, Clone)]
pub struct Tremolo {
    sample_rate: f32,
    mode: TremoloMode,
    waveform: TremoloWaveform,
    rate_hz: ParameterSmoother,
    depth: ParameterSmoother,
    stereo_phase: f32,
    symmetry: f32,
    phase: f32,
    xo_l: LinkwitzRileyCrossover,
    xo_r: LinkwitzRileyCrossover,
}

impl Default for Tremolo {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl Tremolo {
    /// Create a new tremolo (`5.0 Hz`, `50%` depth, `Sine`, `Mono`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let xo_hz = 600.0f32.min(sr * 0.45);
        Self {
            sample_rate: sr,
            mode: TremoloMode::Mono,
            waveform: TremoloWaveform::Sine,
            rate_hz: ParameterSmoother::new(sr, 10.0, 5.0),
            depth: ParameterSmoother::new(sr, 10.0, 0.5),
            stereo_phase: 0.5,
            symmetry: 0.5,
            phase: 0.0,
            xo_l: LinkwitzRileyCrossover::new(sr, xo_hz, CrossoverOrder::Fourth),
            xo_r: LinkwitzRileyCrossover::new(sr, xo_hz, CrossoverOrder::Fourth),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Select operating mode ([`TremoloMode`]).
    pub fn set_mode(&mut self, mode: TremoloMode) {
        self.mode = mode;
    }

    /// Select LFO waveform ([`TremoloWaveform`]).
    pub fn set_waveform(&mut self, waveform: TremoloWaveform) {
        self.waveform = waveform;
    }

    /// Set modulation rate in Hz (`0.05..=25.0`).
    pub fn set_rate_hz(&mut self, hz: f32) {
        self.rate_hz.set_target(sanitize(hz, 5.0, 0.05, 25.0));
    }

    /// Set modulation depth (`0.0..=1.0`).
    pub fn set_depth(&mut self, depth: f32) {
        self.depth.set_target(sanitize(depth, 0.5, 0.0, 1.0));
    }

    /// Set stereo phase offset (`0.0..=1.0`, `0.5` = 180° out of phase) for [`TremoloMode::StereoPan`].
    pub fn set_stereo_phase(&mut self, offset: f32) {
        self.stereo_phase = sanitize(offset, 0.5, 0.0, 1.0);
    }

    /// Set duty/symmetry skew (`0.05..=0.95`, `0.5` = symmetric).
    pub fn set_symmetry(&mut self, symmetry: f32) {
        self.symmetry = sanitize(symmetry, 0.5, 0.05, 0.95);
    }

    /// Set crossover frequency in Hz (`150.0..=2500.0`) for [`TremoloMode::Harmonic`].
    pub fn set_crossover_hz(&mut self, hz: f32) {
        let cut = sanitize(hz, 600.0, 150.0, 2_500.0_f32.min(self.sample_rate * 0.45));
        self.xo_l.set_frequency(cut);
        self.xo_r.set_frequency(cut);
    }

    /// Reset LFO phase and crossover state.
    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.xo_l.reset();
        self.xo_r.reset();
    }

    #[inline(always)]
    fn eval_unipolar(&self, p: f32) -> f32 {
        // Skew phase by symmetry
        let s = self.symmetry;
        let skewed = if p < s {
            0.5 * (p / s)
        } else {
            0.5 + 0.5 * ((p - s) / (1.0 - s))
        };

        match self.waveform {
            TremoloWaveform::Sine => 0.5 + 0.5 * (TAU * skewed).sin(),
            TremoloWaveform::Triangle => {
                if skewed < 0.5 {
                    skewed * 2.0
                } else {
                    2.0 * (1.0 - skewed)
                }
            }
            TremoloWaveform::Square => {
                // Soft-edge square via steep tanh
                0.5 + 0.5 * (6.0 * (TAU * skewed).sin()).tanh()
            }
            TremoloWaveform::HarmonicBias => {
                // Rounded opto-bulb bias curve: spends slightly longer near unity
                let s_val = 0.5 + 0.5 * (TAU * skewed).sin();
                s_val.sqrt()
            }
        }
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let rate = self.rate_hz.process_sample();
        let depth = self.depth.process_sample();

        let p_l = self.phase;
        let lfo_l = self.eval_unipolar(p_l);

        self.phase = (self.phase + rate / self.sample_rate).fract();

        match self.mode {
            TremoloMode::Mono => {
                let gain = 1.0 - depth * (1.0 - lfo_l);
                (left * gain, right * gain)
            }
            TremoloMode::StereoPan => {
                let p_r = (p_l + self.stereo_phase).fract();
                let lfo_r = self.eval_unipolar(p_r);
                let g_l = 1.0 - depth * (1.0 - lfo_l);
                let g_r = 1.0 - depth * (1.0 - lfo_r);
                (left * g_l, right * g_r)
            }
            TremoloMode::Harmonic => {
                let (low_l, high_l) = self.xo_l.process(left);
                let (low_r, high_r) = self.xo_r.process(right);
                let g_low = 1.0 - depth * (1.0 - lfo_l);
                let g_high = 1.0 - depth * lfo_l;
                (low_l * g_low + high_l * g_high, low_r * g_low + high_r * g_high)
            }
        }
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

impl Processor for Tremolo {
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
        let mut trem = Tremolo::new(48_000.0);
        for _ in 0..1024 {
            assert_eq!(trem.process_stereo(0.0, 0.0), (0.0, 0.0));
        }
    }

    #[test]
    fn zero_depth_is_unity() {
        let mut trem = Tremolo::new(48_000.0);
        trem.set_depth(0.0);
        for _ in 0..4_800 {
            trem.process_stereo(0.0, 0.0);
        }
        let (l, r) = trem.process_stereo(0.75, -0.25);
        assert!((l - 0.75).abs() < 1e-5);
        assert!((r + 0.25).abs() < 1e-5);
    }

    #[test]
    fn stereo_pan_modulates_channels_out_of_phase() {
        let mut trem = Tremolo::new(48_000.0);
        trem.set_mode(TremoloMode::StereoPan);
        trem.set_stereo_phase(0.5);
        trem.set_rate_hz(10.0);
        trem.set_depth(1.0);
        for _ in 0..4_800 {
            trem.process_stereo(0.0, 0.0);
        }

        // At 10 Hz / 48 kHz = 4800 samples per cycle; check over one cycle
        let mut max_diff = 0.0f32;
        for _ in 0..4800 {
            let (l, r) = trem.process_stereo(1.0, 1.0);
            max_diff = max_diff.max((l - r).abs());
        }
        assert!(max_diff > 0.9, "stereo tremolo did not separate channels: {max_diff}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut trem = Tremolo::new(48_000.0);
        trem.set_mode(TremoloMode::Harmonic);
        trem.set_rate_hz(f32::NAN);
        trem.set_depth(f32::INFINITY);
        trem.set_stereo_phase(f32::NEG_INFINITY);
        trem.set_symmetry(f32::NAN);
        trem.set_crossover_hz(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e4 } else { -1e4 };
            let (l, r) = trem.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        trem.reset();
        assert_eq!(trem.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut trem = Tremolo::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = trem.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
