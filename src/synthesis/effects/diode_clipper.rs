//! Physical diode clipper using a bounded Shockley diode-equation Newton-Raphson solver.
//!
//! Models anti-parallel clipping diodes in a resistive divider (`R * I_d(v) + v = v_in`),
//! supporting symmetric and asymmetric series configurations across four semiconductor types:
//! - [`DiodeType::Silicon`]: Classic crisp pedal/op-amp clip (~0.65 V knee).
//! - [`DiodeType::Germanium`]: Soft, warm, early-onset compression (~0.28 V knee).
//! - [`DiodeType::Led`]: High-headroom punchy clip (~1.4 V knee).
//! - [`DiodeType::Schottky`]: Very low threshold, smooth saturation (~0.22 V knee).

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

/// Semiconductor diode model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiodeType {
    /// Silicon 1N4148 / 1N914 style (~0.65 V forward knee).
    #[default]
    Silicon,
    /// Germanium 1N34A style (~0.28 V soft knee).
    Germanium,
    /// Red LED (~1.4 V high-headroom knee).
    Led,
    /// Schottky barrier (~0.22 V early knee).
    Schottky,
}

impl DiodeType {
    /// Returns `(v_t, r_is, nominal_vf)` calibrated for normalized audio signals.
    #[inline(always)]
    const fn params(self) -> (f64, f64, f32) {
        match self {
            DiodeType::Silicon => (0.045, 1e-6, 0.65),
            DiodeType::Germanium => (0.026, 1e-4, 0.28),
            DiodeType::Led => (0.085, 1e-7, 1.40),
            DiodeType::Schottky => (0.028, 8e-4, 0.22),
        }
    }
}

/// Anti-parallel diode arrangement.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum DiodeTopology {
    /// Equal number of diodes on positive and negative swings (odd harmonics).
    #[default]
    Symmetric,
    /// Classic 2-vs-1 asymmetric clipping (adds rich even harmonics).
    AsymmetricTwoOne,
    /// Custom effective diode counts `(pos_diodes, neg_diodes)` in `0.5..=4.0`.
    Custom { pos_diodes: f32, neg_diodes: f32 },
}

/// Real-time, zero-allocation physical diode clipper.
#[derive(Debug, Clone)]
pub struct DiodeClipper {
    sample_rate: f32,
    diode_type: DiodeType,
    topology: DiodeTopology,
    auto_makeup: bool,
    drive: ParameterSmoother,
    output_gain: ParameterSmoother,
    mix: ParameterSmoother,
    tone_filter: OnePoleFilter,
    dc_blocker: DcBlocker,
    oversampler: Oversampler,
    dry_buf: [f32; DRY_BUF_LEN],
    dry_write: usize,
}

impl Default for DiodeClipper {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl DiodeClipper {
    /// Create a new silicon symmetric diode clipper with 2x oversampling.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let mut tone_filter = OnePoleFilter::new();
        tone_filter.set_lowpass((10_000.0f32).min(sr * 0.45) / sr);

        Self {
            sample_rate: sr,
            diode_type: DiodeType::Silicon,
            topology: DiodeTopology::Symmetric,
            auto_makeup: true,
            drive: ParameterSmoother::new(sr, 10.0, 1.0),
            output_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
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

    /// Latency in base-rate samples introduced by oversampling.
    #[inline(always)]
    pub fn latency_samples(&self) -> f32 {
        self.oversampler.latency_samples()
    }

    /// Select diode semiconductor model.
    pub fn set_diode_type(&mut self, diode_type: DiodeType) {
        self.diode_type = diode_type;
    }

    /// Select symmetric or asymmetric diode topology.
    pub fn set_topology(&mut self, topology: DiodeTopology) {
        self.topology = topology;
    }

    /// Enable or disable automatic makeup normalization based on diode forward voltage.
    pub fn set_auto_makeup(&mut self, enabled: bool) {
        self.auto_makeup = enabled;
    }

    /// Set input drive in dB (`-12.0..=36.0`).
    pub fn set_drive_db(&mut self, drive_db: f32) {
        let db = sanitize(drive_db, 0.0, -12.0, 36.0);
        self.drive.set_target(db_to_linear_approx(db));
    }

    /// Set post-clipper tone low-pass cutoff in Hz (`1000.0..=0.45 * sample_rate`).
    pub fn set_tone_hz(&mut self, hz: f32) {
        let clamped = sanitize(hz, 10_000.0, 1_000.0, self.sample_rate * 0.45);
        self.tone_filter.set_lowpass(clamped / self.sample_rate);
    }

    /// Set output trim in dB (`-24.0..=24.0`).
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

    /// Clear filter, oversampling, and dry-alignment state.
    pub fn reset(&mut self) {
        self.tone_filter.reset();
        self.dc_blocker.reset();
        self.oversampler.reset();
        self.dry_buf = [0.0; DRY_BUF_LEN];
        self.dry_write = 0;
    }

    #[inline(always)]
    fn diode_counts(&self) -> (f64, f64) {
        match self.topology {
            DiodeTopology::Symmetric => (1.0, 1.0),
            DiodeTopology::AsymmetricTwoOne => (2.0, 1.0),
            DiodeTopology::Custom {
                pos_diodes,
                neg_diodes,
            } => (
                sanitize(pos_diodes, 1.0, 0.5, 4.0) as f64,
                sanitize(neg_diodes, 1.0, 0.5, 4.0) as f64,
            ),
        }
    }

    /// Solve `v + c * (exp(v / v_tp) - 1) - c * (exp(-v / v_tn) - 1) = v_in`
    /// using a bounded Newton-Raphson solver with zero overflow risk.
    ///
    /// `STEPS` is the iteration count. The audio path uses six; fewer steps are measured in
    /// `fewer_steps_change_the_output` and none of them is free.
    #[inline(always)]
    fn solve_shockley_steps<const STEPS: usize>(
        v_in: f32,
        v_t: f64,
        c: f64,
        n_pos: f64,
        n_neg: f64,
    ) -> f32 {
        let vin = (v_in as f64).clamp(-1e4, 1e4);
        if vin == 0.0 {
            return 0.0;
        }

        let (abs_vin, v_tf, v_tr, sign) = if vin > 0.0 {
            (vin, v_t * n_pos, v_t * n_neg, 1.0)
        } else {
            (-vin, v_t * n_neg, v_t * n_pos, -1.0)
        };

        let u_cap = abs_vin.min(v_tf * (1.0 + abs_vin / c).ln());
        let mut v = u_cap;

        for _ in 0..STEPS {
            let e_f = (v / v_tf).exp();
            let e_r = (-v / v_tr).exp();
            let g = v + c * (e_f - 1.0) - c * (e_r - 1.0) - abs_vin;
            let gp = 1.0 + (c / v_tf) * e_f + (c / v_tr) * e_r;
            v = (v - g / gp).clamp(0.0, u_cap);
        }

        (sign * v) as f32
    }

    /// Six Newton steps, the count the audio path uses.
    #[inline(always)]
    fn solve_shockley(v_in: f32, v_t: f64, c: f64, n_pos: f64, n_neg: f64) -> f32 {
        Self::solve_shockley_steps::<6>(v_in, v_t, c, n_pos, n_neg)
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

        let (v_t, c, nominal_vf) = self.diode_type.params();
        let (n_pos, n_neg) = self.diode_counts();
        let makeup = if self.auto_makeup {
            1.0 / (nominal_vf * (0.5 * (n_pos + n_neg)) as f32)
        } else {
            1.0
        };

        let shaped = self.oversampler.process_sample(input, |x| {
            Self::solve_shockley(x * drive, v_t, c, n_pos, n_neg) * makeup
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

impl Processor for DiodeClipper {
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
    fn shockley_solver_meets_equation_residual() {
        for diode in [
            DiodeType::Silicon,
            DiodeType::Germanium,
            DiodeType::Led,
            DiodeType::Schottky,
        ] {
            let (v_t, c, _) = diode.params();
            for &vin in &[0.01f32, 0.25, 1.0, 5.0, 50.0, 100.0] {
                let v = DiodeClipper::solve_shockley(vin, v_t, c, 2.0, 1.0) as f64;
                let lhs = v
                    + c * ((v / (v_t * 2.0)).exp() - 1.0)
                    - c * ((-v / v_t).exp() - 1.0);
                let err = (lhs - vin as f64).abs();
                assert!(
                    err < 1e-4,
                    "{diode:?} residual too large at vin={vin}: err={err}"
                );
            }
        }
    }

    /// Newton step counts, compared against the six the solver was written with.
    fn step_differences(input: f32, v_t: f64, c: f64, n_pos: f64, n_neg: f64) -> (f32, f32, f32) {
        let six = DiodeClipper::solve_shockley_steps::<6>(input, v_t, c, n_pos, n_neg);
        let five = DiodeClipper::solve_shockley_steps::<5>(input, v_t, c, n_pos, n_neg);
        let four = DiodeClipper::solve_shockley_steps::<4>(input, v_t, c, n_pos, n_neg);
        let three = DiodeClipper::solve_shockley_steps::<3>(input, v_t, c, n_pos, n_neg);
        ((five - six).abs(), (four - six).abs(), (three - six).abs())
    }

    /// What dropping Newton steps costs, over every diode, every diode count, and inputs from
    /// silence to far past full scale.
    ///
    /// Measured on this code: five steps differ from six by one unit in the last place of an f32
    /// (about 4.8e-7 on a value of 6), four by 4.3e-4, three by 2.1e-2. The audio path therefore
    /// keeps six steps; the two saved iterations are not free.
    #[test]
    fn fewer_steps_change_the_output() {
        let counts = [(1.0f64, 1.0f64), (2.0, 1.0), (0.5, 4.0), (4.0, 0.5)];
        let diodes = [
            DiodeType::Silicon,
            DiodeType::Germanium,
            DiodeType::Led,
            DiodeType::Schottky,
        ];

        let (mut worst_five, mut worst_four, mut worst_three) = (0.0f32, 0.0f32, 0.0f32);
        let mut worst_at = 0.0f32;

        let mut check = |input: f32, v_t: f64, c: f64, n_pos: f64, n_neg: f64| {
            let (five, four, three) = step_differences(input, v_t, c, n_pos, n_neg);
            if five > worst_five {
                worst_five = five;
                worst_at = input;
            }
            worst_four = worst_four.max(four);
            worst_three = worst_three.max(three);
        };

        for diode in diodes {
            let (v_t, c, _) = diode.params();
            for (n_pos, n_neg) in counts {
                // Silence up to a signal far past full scale: 1e-12 to 1e4.
                for step in 0..=1_200 {
                    let level = 10.0f32.powf(-12.0 + step as f32 * (16.0 / 1_200.0));
                    check(level, v_t, c, n_pos, n_neg);
                    check(-level, v_t, c, n_pos, n_neg);
                }
                // Dense pass across the knee, where the diodes bend hardest.
                for step in 0..=12_000 {
                    let level = step as f32 * 0.001;
                    check(level, v_t, c, n_pos, n_neg);
                    check(-level, v_t, c, n_pos, n_neg);
                }
            }
        }

        println!(
            "against six steps: five differs by {:e}, four by {:e}, three by {:e} (worst at five-steps input {worst_at})",
            worst_five, worst_four, worst_three
        );
        let one_ulp_at_6 = f32::EPSILON * 8.0;
        assert!(
            worst_five <= one_ulp_at_6,
            "five steps land {:e} away from six at input {worst_at}, more than one f32 step",
            worst_five
        );
        assert!(
            worst_four > 1e-5,
            "four steps now match six to {:e}, so this test no longer proves anything",
            worst_four
        );
        assert!(
            worst_three > 1e-2,
            "three steps now match six to {:e}, so this test no longer proves anything",
            worst_three
        );
    }


    #[test]
    fn germanium_clips_earlier_than_silicon_and_led() {
        let test_peak = |diode: DiodeType| -> f32 {
            let (v_t, c, _) = diode.params();
            DiodeClipper::solve_shockley(2.0, v_t, c, 1.0, 1.0)
        };
        let ge = test_peak(DiodeType::Germanium);
        let si = test_peak(DiodeType::Silicon);
        let led = test_peak(DiodeType::Led);
        assert!(ge < si && si < led, "ge={ge}, si={si}, led={led}");
    }

    #[test]
    fn asymmetric_two_one_adds_second_harmonic_and_dc_is_blocked() {
        let sr = 48_000.0;
        let f0 = 200.0;

        let run = |topo: DiodeTopology| -> (f32, f32) {
            let mut dc = DiodeClipper::new(sr);
            dc.set_diode_type(DiodeType::Silicon);
            dc.set_topology(topo);
            dc.set_drive_db(14.0);
            let mut buf = Vec::with_capacity(24_000);
            for i in 0..24_000 {
                let x = (TAU * f0 * i as f32 / sr).sin() * 0.8;
                buf.push(dc.process(x));
            }
            let tail = &buf[16_000..];
            let dc_mean = tail.iter().sum::<f32>() / tail.len() as f32;
            let h2 = harmonic_mag(tail, f0 * 2.0, sr);
            (dc_mean, h2)
        };

        let (_, h2_sym) = run(DiodeTopology::Symmetric);
        let (dc_asym, h2_asym) = run(DiodeTopology::AsymmetricTwoOne);
        assert!(h2_asym > h2_sym * 10.0 && h2_asym > 1e-2, "sym={h2_sym}, asym={h2_asym}");
        assert!(dc_asym.abs() < 0.01, "residual DC too high: {dc_asym}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut dc = DiodeClipper::new(48_000.0);
        dc.set_topology(DiodeTopology::Custom {
            pos_diodes: f32::NAN,
            neg_diodes: f32::INFINITY,
        });
        dc.set_drive_db(f32::NAN);
        dc.set_tone_hz(f32::NEG_INFINITY);
        dc.set_output_gain_db(f32::NAN);
        dc.set_mix(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e6 } else { -1e6 };
            assert!(dc.process(x).is_finite());
        }

        dc.reset();
        assert_eq!(dc.process(0.0), 0.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut dc = DiodeClipper::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            assert!(dc.process(x).is_finite());
        }
    }
}
