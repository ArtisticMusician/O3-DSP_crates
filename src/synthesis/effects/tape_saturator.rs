//! Analog magnetic tape saturation model with hysteresis, pre/de-emphasis,
//! low-frequency head bump, high-frequency tape softness, and optional wow/flutter.
//!
//! # Musical Behavior
//!
//! - [`TapeSpeed::Ips7_5`]: Warmest vintage character — pronounced ~65 Hz head bump
//!   and gentle high-frequency roll-off (~9 kHz).
//! - [`TapeSpeed::Ips15`]: Classic studio mastering balance — ~85 Hz head bump and
//!   open ~14 kHz top end.
//! - [`TapeSpeed::Ips30`]: Modern wide-bandwidth mastering tape — subtle ~110 Hz
//!   low-end weight and ~19 kHz HF extension.

use crate::synthesis::effects::oversampler::{Oversampler, OversamplingFactor};
use crate::synthesis::filters::biquad::BiquadCoefficients;
use crate::synthesis::filters::{DcBlocker, OnePoleFilter, ShelfFilter, ShelfMode};
use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::TAU;

const DRY_BUF_LEN: usize = 32;
const DRY_BUF_MASK: usize = DRY_BUF_LEN - 1;
const WOW_BUF_LEN: usize = 256;
const WOW_BUF_MASK: usize = WOW_BUF_LEN - 1;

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

/// Tape transport speed preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TapeSpeed {
    /// 7.5 IPS — warm, thicker low-mid head bump and earlier HF roll-off.
    Ips7_5,
    /// 15 IPS — classic studio tape balance.
    #[default]
    Ips15,
    /// 30 IPS — wide-bandwidth mastering tape.
    Ips30,
}

#[derive(Debug, Clone, Copy, Default)]
struct HeadBumpBiquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl HeadBumpBiquad {
    fn set_peaking(&mut self, freq_hz: f32, q: f32, gain_db: f32, sample_rate: f32) {
        let c = BiquadCoefficients::peaking(freq_hz, q, gain_db, sample_rate);
        self.b0 = c.a0;
        self.b1 = c.a1;
        self.b2 = c.a2;
        self.a1 = c.b1;
        self.a2 = c.b2;
    }

    #[inline(always)]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }
}

/// Real-time, zero-allocation magnetic tape saturator.
#[derive(Debug, Clone)]
pub struct TapeSaturator {
    sample_rate: f32,
    speed: TapeSpeed,
    drive: ParameterSmoother,
    output_gain: ParameterSmoother,
    mix: ParameterSmoother,
    hysteresis: f32,
    m_prev: f32,
    h_prev: f32,
    head_bump_hz: f32,
    head_bump_db: f32,
    head_bump: HeadBumpBiquad,
    hf_rolloff_hz: f32,
    hf_filter: OnePoleFilter,
    pre_emphasis: ShelfFilter,
    de_emphasis: ShelfFilter,
    dc_blocker: DcBlocker,
    wow_depth: f32,
    wow_phase: f32,
    wow_buf: [f32; WOW_BUF_LEN],
    wow_write: usize,
    oversampler: Oversampler,
    dry_buf: [f32; DRY_BUF_LEN],
    dry_write: usize,
}

impl Default for TapeSaturator {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl TapeSaturator {
    /// Create a new tape saturator at 15 IPS with 2x oversampling.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let pre_freq = 3_000.0f32.min(sr * 0.45);
        let mut sat = Self {
            sample_rate: sr,
            speed: TapeSpeed::Ips15,
            drive: ParameterSmoother::new(sr, 10.0, 1.0),
            output_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            hysteresis: 0.35,
            m_prev: 0.0,
            h_prev: 0.0,
            head_bump_hz: 85.0,
            head_bump_db: 2.0,
            head_bump: HeadBumpBiquad::default(),
            hf_rolloff_hz: 14_000.0f32.min(sr * 0.45),
            hf_filter: OnePoleFilter::new(),
            pre_emphasis: ShelfFilter::new(sr, pre_freq, 3.0, 0.707, ShelfMode::HighShelf),
            de_emphasis: ShelfFilter::new(sr, pre_freq, -3.0, 0.707, ShelfMode::HighShelf),
            dc_blocker: DcBlocker::new(sr, 15.0),
            wow_depth: 0.0,
            wow_phase: 0.0,
            wow_buf: [0.0; WOW_BUF_LEN],
            wow_write: 0,
            oversampler: Oversampler::new(OversamplingFactor::X2),
            dry_buf: [0.0; DRY_BUF_LEN],
            dry_write: 0,
        };
        sat.set_speed(TapeSpeed::Ips15);
        sat
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current tape speed preset.
    #[inline(always)]
    pub fn speed(&self) -> TapeSpeed {
        self.speed
    }

    /// Latency in base-rate samples introduced by oversampling.
    #[inline(always)]
    pub fn latency_samples(&self) -> f32 {
        self.oversampler.latency_samples()
    }

    /// Apply a [`TapeSpeed`] preset (configures head-bump frequency/gain and HF roll-off).
    pub fn set_speed(&mut self, speed: TapeSpeed) {
        self.speed = speed;
        let (bump_hz, bump_db, rolloff_hz) = match speed {
            TapeSpeed::Ips7_5 => (65.0, 3.0, 9_000.0),
            TapeSpeed::Ips15 => (85.0, 2.0, 14_000.0),
            TapeSpeed::Ips30 => (110.0, 1.0, 19_000.0),
        };
        self.set_head_bump_hz(bump_hz);
        self.set_head_bump_db(bump_db);
        self.set_hf_rolloff_hz(rolloff_hz);
    }

    /// Set tape input drive in dB (`-12.0..=36.0`).
    pub fn set_drive_db(&mut self, drive_db: f32) {
        let db = sanitize(drive_db, 0.0, -12.0, 36.0);
        self.drive.set_target(db_to_linear_approx(db));
    }

    /// Set magnetic hysteresis amount (`0.0..=1.0`). Zero reduces to memoryless `tanh`.
    pub fn set_hysteresis(&mut self, hysteresis: f32) {
        self.hysteresis = sanitize(hysteresis, 0.35, 0.0, 1.0);
    }

    /// Set head-bump boost in dB (`0.0..=6.0`).
    pub fn set_head_bump_db(&mut self, gain_db: f32) {
        self.head_bump_db = sanitize(gain_db, 2.0, 0.0, 6.0);
        self.head_bump
            .set_peaking(self.head_bump_hz, 1.1, self.head_bump_db, self.sample_rate);
    }

    /// Set head-bump center frequency in Hz (`40.0..=200.0`).
    pub fn set_head_bump_hz(&mut self, hz: f32) {
        self.head_bump_hz = sanitize(hz, 85.0, 40.0, 200.0_f32.min(self.sample_rate * 0.45));
        self.head_bump
            .set_peaking(self.head_bump_hz, 1.1, self.head_bump_db, self.sample_rate);
    }

    /// Set high-frequency tape softness low-pass cutoff in Hz (`2000.0..=0.45 * sample_rate`).
    pub fn set_hf_rolloff_hz(&mut self, hz: f32) {
        self.hf_rolloff_hz = sanitize(hz, 14_000.0, 2_000.0, self.sample_rate * 0.45);
        self.hf_filter
            .set_lowpass(self.hf_rolloff_hz / self.sample_rate);
    }

    /// Set wow/flutter pitch modulation depth (`0.0..=1.0`). Zero bypasses the delay line.
    pub fn set_wow_depth(&mut self, depth: f32) {
        self.wow_depth = sanitize(depth, 0.0, 0.0, 1.0);
    }

    /// Set post-saturation output trim in dB (`-24.0..=24.0`).
    pub fn set_output_gain_db(&mut self, gain_db: f32) {
        let db = sanitize(gain_db, 0.0, -24.0, 24.0);
        self.output_gain.set_target(db_to_linear_approx(db));
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Set oversampling factor.
    pub fn set_oversampling(&mut self, factor: OversamplingFactor) {
        if self.oversampler.factor() != factor {
            self.oversampler.set_factor(factor);
            self.dry_buf = [0.0; DRY_BUF_LEN];
            self.dry_write = 0;
        }
    }

    /// Clear hysteresis, filter, wow/flutter, oversampling, and dry-alignment state.
    pub fn reset(&mut self) {
        self.m_prev = 0.0;
        self.h_prev = 0.0;
        self.head_bump.reset();
        self.hf_filter.reset();
        let pre_freq = 3_000.0f32.min(self.sample_rate * 0.45);
        self.pre_emphasis = ShelfFilter::new(self.sample_rate, pre_freq, 3.0, 0.707, ShelfMode::HighShelf);
        self.de_emphasis = ShelfFilter::new(self.sample_rate, pre_freq, -3.0, 0.707, ShelfMode::HighShelf);
        self.dc_blocker.reset();
        self.wow_phase = 0.0;
        self.wow_buf = [0.0; WOW_BUF_LEN];
        self.wow_write = 0;
        self.oversampler.reset();
        self.dry_buf = [0.0; DRY_BUF_LEN];
        self.dry_write = 0;
    }

    #[inline(always)]
    fn process_wow(&mut self, x: f32) -> f32 {
        if self.wow_depth <= 1e-6 {
            return x;
        }
        self.wow_buf[self.wow_write] = x;
        self.wow_phase = (self.wow_phase + 1.5 / self.sample_rate).fract();
        let lfo = (TAU * self.wow_phase).sin();
        // Nominal center delay of 12 samples, modulated up to +/- 8 samples.
        let delay = 12.0 + lfo * self.wow_depth * 8.0;
        let read_pos = (self.wow_write as f32) - delay + WOW_BUF_LEN as f32;
        let idx1 = read_pos.floor() as usize;
        let frac = read_pos - idx1 as f32;

        let y0 = self.wow_buf[(idx1 + WOW_BUF_LEN - 1) & WOW_BUF_MASK];
        let y1 = self.wow_buf[idx1 & WOW_BUF_MASK];
        let y2 = self.wow_buf[(idx1 + 1) & WOW_BUF_MASK];
        let y3 = self.wow_buf[(idx1 + 2) & WOW_BUF_MASK];
        self.wow_write = (self.wow_write + 1) & WOW_BUF_MASK;
        HermiteInterpolator::interpolate(y0, y1, y2, y3, frac)
    }

    /// Process one audio sample.
    #[inline(always)]
    pub fn process(&mut self, input: f32) -> f32 {
        let input = sanitize_sample(input);
        let drive = self.drive.process_sample();
        let out_gain = self.output_gain.process_sample();
        let mix = self.mix.process_sample();

        let latency = self.oversampler.latency_samples().round() as usize;
        self.dry_buf[self.dry_write] = input;
        let read_idx = (self.dry_write + DRY_BUF_LEN - (latency & DRY_BUF_MASK)) & DRY_BUF_MASK;
        let dry = self.dry_buf[read_idx];
        self.dry_write = (self.dry_write + 1) & DRY_BUF_MASK;

        let wow_sig = self.process_wow(input);
        let pre = self.pre_emphasis.process_sample(wow_sig);

        let hyst = self.hysteresis;
        let mut m_prev = self.m_prev;
        let mut h_prev = self.h_prev;

        let saturated = self.oversampler.process_sample(pre, |x| {
            let h = x * drive;
            if hyst <= 1e-6 {
                m_prev = h.tanh();
                h_prev = h;
                return m_prev;
            }
            let alpha = hyst * 0.55;
            let m_an = (h + alpha * m_prev).tanh();
            let k = (0.25 + 0.75 * (h - h_prev).abs().min(1.0)).min(1.0);
            let m = m_prev + k * (m_an - m_prev);
            m_prev = m;
            h_prev = h;
            m
        });

        self.m_prev = flush_denormal(m_prev);
        self.h_prev = flush_denormal(h_prev);

        let de = self.de_emphasis.process_sample(saturated);
        let bumped = self.head_bump.process(de);
        let rolled = self.hf_filter.process(self.dc_blocker.process(bumped));
        let wet = rolled * out_gain;

        sanitize_sample(dry * (1.0 - mix) + wet * mix)
    }

    /// Process a block of samples in place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process(*sample);
        }
    }
}

impl Processor for TapeSaturator {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|s| s * s).sum::<f32>() / buf.len() as f32).sqrt()
    }

    #[test]
    fn silence_decays_cleanly_to_zero() {
        let mut tape = TapeSaturator::new(48_000.0);
        tape.set_drive_db(12.0);
        tape.set_hysteresis(0.8);
        for i in 0..1024 {
            let x = (TAU * 220.0 * i as f32 / 48_000.0).sin() * 0.8;
            tape.process(x);
        }
        let mut last = 1.0;
        for _ in 0..8192 {
            last = tape.process(0.0);
        }
        assert!(last.abs() < 1e-4, "remanence did not decay: {last}");
    }

    #[test]
    fn hysteresis_produces_distinct_rising_and_falling_paths() {
        let sr = 48_000.0;
        let mut tape = TapeSaturator::new(sr);
        tape.set_oversampling(OversamplingFactor::None);
        tape.set_hysteresis(0.9);
        tape.set_head_bump_db(0.0);
        tape.set_drive_db(6.0);
        for _ in 0..4_800 {
            tape.process(0.0);
        }

        // Sweep up from 0 -> 1 -> 0 and compare output at x = 0.5 on rising vs falling leg.
        let mut rising = 0.0;
        let mut falling = 0.0;
        for step in 0..=100 {
            let x = step as f32 / 100.0;
            let y = tape.process(x);
            if step == 50 {
                rising = y;
            }
        }
        for step in (0..=100).rev() {
            let x = step as f32 / 100.0;
            let y = tape.process(x);
            if step == 50 {
                falling = y;
            }
        }
        assert!(
            (rising - falling).abs() > 0.01,
            "expected hysteresis loop difference: rising={rising}, falling={falling}"
        );
    }

    #[test]
    fn head_bump_boosts_bass_relative_to_midrange() {
        let sr = 48_000.0;
        let measure = |freq: f32, bump_db: f32| -> f32 {
            let mut tape = TapeSaturator::new(sr);
            tape.set_hysteresis(0.0);
            tape.set_head_bump_hz(80.0);
            tape.set_head_bump_db(bump_db);
            let mut buf = Vec::with_capacity(8192);
            for i in 0..8192 {
                let x = (TAU * freq * i as f32 / sr).sin() * 0.1;
                buf.push(tape.process(x));
            }
            rms(&buf[4096..])
        };

        let bass_flat = measure(80.0, 0.0);
        let bass_bump = measure(80.0, 6.0);
        let mid_bump = measure(1_000.0, 6.0);
        assert!(bass_bump > bass_flat * 1.5, "head bump did not boost 80 Hz");
        assert!(bass_bump > mid_bump * 1.4, "head bump boosted midrange too");
    }

    #[test]
    fn slower_tape_speed_attenuates_treble_more() {
        let sr = 48_000.0;
        let measure_treble = |speed: TapeSpeed| -> f32 {
            let mut tape = TapeSaturator::new(sr);
            tape.set_speed(speed);
            let mut buf = Vec::with_capacity(4096);
            for i in 0..4096 {
                let x = (TAU * 15_000.0 * i as f32 / sr).sin() * 0.1;
                buf.push(tape.process(x));
            }
            rms(&buf[2048..])
        };

        let t_7_5 = measure_treble(TapeSpeed::Ips7_5);
        let t_30 = measure_treble(TapeSpeed::Ips30);
        assert!(t_7_5 < t_30 * 0.85, "7.5 IPS={t_7_5}, 30 IPS={t_30}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut tape = TapeSaturator::new(48_000.0);
        tape.set_drive_db(f32::NAN);
        tape.set_hysteresis(f32::INFINITY);
        tape.set_head_bump_db(f32::NEG_INFINITY);
        tape.set_head_bump_hz(f32::NAN);
        tape.set_hf_rolloff_hz(f32::NAN);
        tape.set_wow_depth(1.0);
        tape.set_output_gain_db(f32::NAN);
        tape.set_mix(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            assert!(tape.process(x).is_finite());
        }

        tape.reset();
        assert_eq!(tape.process(0.0), 0.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut tape = TapeSaturator::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            assert!(tape.process(x).is_finite());
        }
    }
}
