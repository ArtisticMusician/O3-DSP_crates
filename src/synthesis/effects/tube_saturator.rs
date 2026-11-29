//! Vacuum tube / triode saturation model with asymmetric grid/plate clipping,
//! dynamic power-supply sag, Miller capacitance high-frequency roll-off, and DC blocking.
//!
//! # Musical Behavior
//!
//! - [`TubeTopology::TriodeWarm`]: Moderate asymmetry producing a balanced blend of 2nd
//!   and 3rd harmonics — ideal for vocals, bass, and mix-bus glue.
//! - [`TubeTopology::TriodeClassA`]: Stronger single-ended triode asymmetry with rich
//!   even-order (2nd harmonic) warmth and smooth compression.
//! - [`TubeTopology::PushPull`]: Matched symmetric output stage dominated by odd-order
//!   harmonics, suited for punchy drums, synths, and guitar power-stage grit.

use crate::synthesis::effects::oversampler::{Oversampler, OversamplingFactor};
use crate::synthesis::filters::{DcBlocker, OnePoleFilter};
use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::utils::{ParameterSmoother, Processor};

const DRY_BUF_LEN: usize = 32;
const DRY_BUF_MASK: usize = DRY_BUF_LEN - 1;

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

/// Tube stage topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TubeTopology {
    /// Gentle single-ended triode warmth (moderate 2nd + 3rd harmonics).
    #[default]
    TriodeWarm,
    /// Stronger single-ended Class-A triode asymmetry (rich even harmonics).
    TriodeClassA,
    /// Matched push-pull output stage (odd-order harmonic saturation).
    PushPull,
}

/// Real-time, zero-allocation vacuum tube / triode saturator.
#[derive(Debug, Clone)]
pub struct TubeSaturator {
    sample_rate: f32,
    topology: TubeTopology,
    drive: ParameterSmoother,
    bias: ParameterSmoother,
    output_gain: ParameterSmoother,
    mix: ParameterSmoother,
    sag_amount: f32,
    sag_env: f32,
    sag_attack_coef: f32,
    sag_release_coef: f32,
    tone_hz: f32,
    tone_filter: OnePoleFilter,
    dc_blocker: DcBlocker,
    oversampler: Oversampler,
    dry_buf: [f32; DRY_BUF_LEN],
    dry_write: usize,
}

impl Default for TubeSaturator {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl TubeSaturator {
    /// Create a new tube saturator with 2x oversampling (`TriodeWarm`, 0 dB drive).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let mut tone_filter = OnePoleFilter::new();
        let tone_hz = (12_000.0f32).min(sr * 0.45);
        tone_filter.set_lowpass(tone_hz / sr);

        Self {
            sample_rate: sr,
            topology: TubeTopology::TriodeWarm,
            drive: ParameterSmoother::new(sr, 10.0, 1.0),
            bias: ParameterSmoother::new(sr, 10.0, 0.0),
            output_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            sag_amount: 0.15,
            sag_env: 0.0,
            sag_attack_coef: (-1.0 / (0.015 * sr)).exp(),
            sag_release_coef: (-1.0 / (0.120 * sr)).exp(),
            tone_hz,
            tone_filter,
            dc_blocker: DcBlocker::new(sr, 20.0),
            oversampler: Oversampler::new(OversamplingFactor::X2),
            dry_buf: [0.0; DRY_BUF_LEN],
            dry_write: 0,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current tube topology.
    #[inline(always)]
    pub fn topology(&self) -> TubeTopology {
        self.topology
    }

    /// Latency in base-rate samples introduced by oversampling.
    #[inline(always)]
    pub fn latency_samples(&self) -> f32 {
        self.oversampler.latency_samples()
    }

    /// Select the tube topology.
    pub fn set_topology(&mut self, topology: TubeTopology) {
        self.topology = topology;
    }

    /// Set input drive in dB (`-12.0..=36.0`).
    pub fn set_drive_db(&mut self, drive_db: f32) {
        let db = sanitize(drive_db, 0.0, -12.0, 36.0);
        self.drive.set_target(db_to_linear_approx(db));
    }

    /// Set grid bias offset (`-0.5..=0.5`), shifting operating point asymmetry.
    pub fn set_bias(&mut self, bias: f32) {
        self.bias.set_target(sanitize(bias, 0.0, -0.5, 0.5));
    }

    /// Set power-supply sag depth (`0.0..=1.0`).
    pub fn set_sag(&mut self, sag: f32) {
        self.sag_amount = sanitize(sag, 0.15, 0.0, 1.0);
    }

    /// Set Miller HF low-pass cutoff in Hz (`1000.0..=0.45 * sample_rate`).
    pub fn set_tone_hz(&mut self, hz: f32) {
        let clamped = sanitize(hz, 12_000.0, 1_000.0, self.sample_rate * 0.45);
        self.tone_hz = clamped;
        self.tone_filter.set_lowpass(clamped / self.sample_rate);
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

    /// Clear filter, sag, oversampling, and dry-alignment state.
    pub fn reset(&mut self) {
        self.sag_env = 0.0;
        self.tone_filter.reset();
        self.dc_blocker.reset();
        self.oversampler.reset();
        self.dry_buf = [0.0; DRY_BUF_LEN];
        self.dry_write = 0;
    }

    #[inline(always)]
    fn shape_triode(u: f32, asym: f32) -> f32 {
        let a_pos = 1.0 - 0.35 * asym;
        let a_neg = 1.0 + 0.35 * asym;
        if u >= 0.0 {
            a_pos * (u / a_pos).tanh()
        } else {
            a_neg * (u / a_neg).tanh()
        }
    }

    #[inline(always)]
    fn transfer(topology: TubeTopology, x: f32, drive: f32, bias: f32, sag_env: f32, sag_amt: f32) -> f32 {
        let headroom_scale = 1.0 - 0.35 * sag_amt * sag_env.min(1.0);
        let effective_bias = bias + 0.12 * sag_amt * sag_env.min(1.0);
        let u = x * drive;

        match topology {
            TubeTopology::TriodeWarm => {
                let q = Self::shape_triode(effective_bias, 0.45);
                headroom_scale * (Self::shape_triode(u + effective_bias, 0.45) - q)
            }
            TubeTopology::TriodeClassA => {
                let q = Self::shape_triode(effective_bias, 0.75);
                headroom_scale * (Self::shape_triode(u + effective_bias, 0.75) - q)
            }
            TubeTopology::PushPull => {
                // Odd-dominant matched push-pull curve, normalized for unity small-signal gain.
                let raw = |v: f32| (v.tanh() + 0.08 * (v * 0.5).tanh()) / 1.04;
                let q = raw(effective_bias * 0.25);
                headroom_scale * (raw(u + effective_bias * 0.25) - q)
            }
        }
    }

    /// Process one audio sample.
    #[inline(always)]
    pub fn process(&mut self, input: f32) -> f32 {
        let input = sanitize_sample(input);
        let drive = self.drive.process_sample();
        let bias = self.bias.process_sample();
        let out_gain = self.output_gain.process_sample();
        let mix = self.mix.process_sample();

        let latency = self.oversampler.latency_samples().round() as usize;
        self.dry_buf[self.dry_write] = input;
        let read_idx = (self.dry_write + DRY_BUF_LEN - (latency & DRY_BUF_MASK)) & DRY_BUF_MASK;
        let dry = self.dry_buf[read_idx];
        self.dry_write = (self.dry_write + 1) & DRY_BUF_MASK;

        let level = (input * drive).abs().min(4.0);
        let coef = if level > self.sag_env {
            self.sag_attack_coef
        } else {
            self.sag_release_coef
        };
        self.sag_env = flush_denormal(coef * self.sag_env + (1.0 - coef) * level);

        let topology = self.topology;
        let sag_env = self.sag_env;
        let sag_amt = self.sag_amount;

        let shaped = self.oversampler.process_sample(input, |x| {
            Self::transfer(topology, x, drive, bias, sag_env, sag_amt)
        });

        let filtered = self.tone_filter.process(self.dc_blocker.process(shaped));
        let wet = filtered * out_gain;

        sanitize_sample(dry * (1.0 - mix) + wet * mix)
    }

    /// Process a block of samples in place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process(*sample);
        }
    }
}

impl Processor for TubeSaturator {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn harmonic_mag(buf: &[f32], freq_hz: f32, sr: f32) -> f32 {
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (i, &s) in buf.iter().enumerate() {
            let phase = TAU * freq_hz * i as f32 / sr;
            re += s * phase.cos();
            im -= s * phase.sin();
        }
        (re * re + im * im).sqrt() / buf.len() as f32
    }

    #[test]
    fn silence_stays_zero() {
        let mut tube = TubeSaturator::new(48_000.0);
        for _ in 0..512 {
            assert_eq!(tube.process(0.0), 0.0);
        }
    }

    #[test]
    fn dc_blocker_removes_asymmetric_dc_offset() {
        let sr = 48_000.0;
        let mut tube = TubeSaturator::new(sr);
        tube.set_topology(TubeTopology::TriodeClassA);
        tube.set_drive_db(18.0);
        tube.set_bias(0.25);

        let mut buf = Vec::with_capacity(24_000);
        for i in 0..24_000 {
            let x = (TAU * 200.0 * i as f32 / sr).sin() * 0.8;
            buf.push(tube.process(x));
        }
        let dc: f32 = buf[16_000..].iter().sum::<f32>() / (buf.len() - 16_000) as f32;
        assert!(dc.abs() < 0.01, "residual DC too high: {dc}");
    }

    #[test]
    fn triode_class_a_generates_stronger_second_harmonic_than_push_pull() {
        let sr = 48_000.0;
        let f0 = 200.0;

        let run_harmonic = |topo: TubeTopology| -> f32 {
            let mut tube = TubeSaturator::new(sr);
            tube.set_topology(topo);
            tube.set_drive_db(12.0);
            tube.set_sag(0.0);
            for _ in 0..4_800 {
                tube.process(0.0);
            }
            let mut buf = Vec::with_capacity(4800);
            for i in 0..4800 {
                let x = (TAU * f0 * i as f32 / sr).sin() * 0.7;
                buf.push(tube.process(x));
            }
            harmonic_mag(&buf[2400..], f0 * 2.0, sr)
        };

        let h2_triode = run_harmonic(TubeTopology::TriodeClassA);
        let h2_pushpull = run_harmonic(TubeTopology::PushPull);
        assert!(
            h2_triode > h2_pushpull * 5.0 && h2_triode > 1e-3,
            "expected strong 2nd harmonic in ClassA: triode={h2_triode}, pushpull={h2_pushpull}"
        );
    }

    #[test]
    fn sag_reduces_sustained_peak_level() {
        let sr = 48_000.0;
        let run = |sag: f32| -> f32 {
            let mut tube = TubeSaturator::new(sr);
            tube.set_drive_db(12.0);
            tube.set_sag(sag);
            for _ in 0..4_800 {
                tube.process(0.0);
            }
            let mut peak = 0.0f32;
            for i in 0..16_000 {
                let x = (TAU * 220.0 * i as f32 / sr).sin() * 0.8;
                let y = tube.process(x);
                if i > 12_000 {
                    peak = peak.max(y.abs());
                }
            }
            peak
        };

        let peak_no_sag = run(0.0);
        let peak_with_sag = run(1.0);
        assert!(
            peak_with_sag < peak_no_sag * 0.85,
            "sag did not compress sustained output: no_sag={peak_no_sag}, sag={peak_with_sag}"
        );
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut tube = TubeSaturator::new(48_000.0);
        tube.set_drive_db(f32::NAN);
        tube.set_bias(f32::INFINITY);
        tube.set_sag(f32::NEG_INFINITY);
        tube.set_tone_hz(f32::NAN);
        tube.set_output_gain_db(f32::NAN);
        tube.set_mix(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            assert!(tube.process(x).is_finite());
        }

        tube.reset();
        assert_eq!(tube.process(0.0), 0.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut tube = TubeSaturator::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            assert!(tube.process(x).is_finite());
        }
    }
}
