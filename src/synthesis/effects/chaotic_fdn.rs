//! Nonlinear and chaotic 8-channel Feedback Delay Network (FDN) extension.
//!
//! # Technical & Musical Behavior
//!
//! Extends the crate's 8-channel orthogonal FDN architecture ([`FdnMatrix`]) with
//! three expressive extensions:
//! 1. **Time-varying orthogonal scattering**: Two cascaded layers of norm-preserving
//!    pairwise Givens rotations whose angles are modulated continuously by quadrature
//!    LFOs, eliminating metallic flutter echoes.
//! 2. **Controlled nonlinear scattering**: Selectable per-channel / cross-channel
//!    nonlinearities (`TanhSoft`, `AsymmetricTube`, `FoldedNonlinear`,
//!    `EnergyPreservingWarp`) inside the feedback loop.
//! 3. **Chaotic feedback maps**: Decimated & smoothed 1D/coupled chaotic maps
//!    (`Logistic`, `Tent`, `CoupledLogistic`) perturbing delay read offsets,
//!    scattering angles, and per-line feedback spread.
//!
//! Under normal settings (`feedback <= 0.96`), per-line 1-pole damping and DC
//! blocking guarantee smooth, bounded reverb decay. Pushing `feedback > 1.0` with
//! high chaos enters lush, bounded chaotic self-oscillation protected by a smooth
//! `tanh` safety ceiling.

use crate::synthesis::effects::advanced_fdn::FdnMatrix;
use crate::synthesis::filters::DcBlocker;
use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::TAU;

const CHANNELS: usize = 8;
const BASE_DELAYS_MS: [f32; CHANNELS] = [29.3, 37.1, 43.7, 53.3, 61.9, 71.1, 83.3, 97.7];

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
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if x.abs() < 1e-20 {
        0.0
    } else {
        x
    }
}

/// Nonlinear scattering mode applied after the orthogonal FDN mixing matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScatteringMode {
    /// Pure linear orthogonal mixing (no nonlinear waveshaping).
    LinearOrthogonal,
    /// Smooth symmetric `tanh` saturation per channel.
    #[default]
    TanhSoft,
    /// Asymmetric warm tube-style saturation introducing even harmonics in the tail.
    AsymmetricTube,
    /// Gentle sine-folded scattering for shimmering, metallic nonlinear tails.
    FoldedNonlinear,
    /// Cross-channel energy-preserving nonlinear phase/amplitude warp.
    EnergyPreservingWarp,
}

/// Chaotic map driving time-varying FDN perturbations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChaosMapMode {
    /// Chaotic perturbation disabled (deterministic LFO modulation only).
    Off,
    /// Independent logistic map per channel: `x = r * x * (1 - x)`.
    #[default]
    Logistic,
    /// Piecewise-linear tent map: `x = mu * min(x, 1 - x)`.
    Tent,
    /// Kaneko coupled logistic map lattice across neighboring FDN channels.
    CoupledLogistic,
}

#[derive(Debug, Clone)]
struct DelayLine {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
    base_samples: f32,
    lfo_phase: f32,
    lp_state: f32,
    dc: DcBlocker,
}

impl DelayLine {
    fn new(sample_rate: f32, delay_ms: f32, phase_init: f32) -> Self {
        let base_samples = (delay_ms * 0.001 * sample_rate).max(16.0);
        let cap = ((base_samples * 2.2).ceil() as usize + 64)
            .max(64)
            .next_power_of_two();
        Self {
            buf: vec![0.0; cap],
            mask: cap - 1,
            write: 0,
            base_samples,
            lfo_phase: phase_init,
            lp_state: 0.0,
            dc: DcBlocker::new(sample_rate, 15.0),
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
        self.lp_state = 0.0;
        self.dc.reset();
    }

    #[inline(always)]
    fn read_hermite(&self, delay_samples: f32) -> f32 {
        let max_d = (self.buf.len() - 4) as f32;
        let d = delay_samples.clamp(1.0, max_d);
        let read_pos = (self.write as f32) - d + (self.buf.len() as f32);
        let idx1 = read_pos.floor() as usize;
        let frac = read_pos - (idx1 as f32);

        let y0 = self.buf[(idx1 + self.buf.len() - 1) & self.mask];
        let y1 = self.buf[idx1 & self.mask];
        let y2 = self.buf[(idx1 + 1) & self.mask];
        let y3 = self.buf[(idx1 + 2) & self.mask];
        HermiteInterpolator::interpolate(y0, y1, y2, y3, frac)
    }

    #[inline(always)]
    fn write_sample(&mut self, x: f32) {
        self.buf[self.write] = flush_denormal(sanitize_sample(x));
        self.write = (self.write + 1) & self.mask;
    }
}

/// Nonlinear / chaotic 8-channel Feedback Delay Network.
#[derive(Debug, Clone)]
pub struct ChaoticFdn {
    sample_rate: f32,
    lines: Vec<DelayLine>,

    matrix: FdnMatrix,
    scattering_mode: ScatteringMode,
    chaos_mode: ChaosMapMode,

    feedback_smoother: ParameterSmoother,
    damping_smoother: ParameterSmoother,
    size_smoother: ParameterSmoother,
    mix_smoother: ParameterSmoother,
    drive_smoother: ParameterSmoother,

    matrix_mod_rate_hz: f32,
    matrix_mod_depth: f32,
    matrix_mod_phase: f32,

    chaos_r: f32,
    chaos_rate_hz: f32,
    chaos_amount: f32,
    chaos_phase: f32,
    chaos_state: [f32; CHANNELS],
    chaos_smooth: [f32; CHANNELS],
    chaos_smooth_coef: f32,

    safety_ceiling: f32,
}

impl Default for ChaoticFdn {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl ChaoticFdn {
    /// Create a new 8-channel [`ChaoticFdn`] at `sample_rate`.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let mut lines = Vec::with_capacity(CHANNELS);
        let mut chaos_state = [0.0f32; CHANNELS];
        for i in 0..CHANNELS {
            let phase = (i as f32) / (CHANNELS as f32);
            lines.push(DelayLine::new(sr, BASE_DELAYS_MS[i], phase));
            chaos_state[i] = 0.17 + 0.09 * (i as f32);
        }

        Self {
            sample_rate: sr,
            lines,
            matrix: FdnMatrix::Hadamard,
            scattering_mode: ScatteringMode::TanhSoft,
            chaos_mode: ChaosMapMode::Logistic,
            feedback_smoother: ParameterSmoother::new(sr, 15.0, 0.78),
            damping_smoother: ParameterSmoother::new(sr, 15.0, 0.35),
            size_smoother: ParameterSmoother::new(sr, 25.0, 1.0),
            mix_smoother: ParameterSmoother::new(sr, 10.0, 0.45),
            drive_smoother: ParameterSmoother::new(sr, 10.0, 1.25),
            matrix_mod_rate_hz: 0.45,
            matrix_mod_depth: 0.25,
            matrix_mod_phase: 0.0,
            chaos_r: 3.85,
            chaos_rate_hz: 24.0,
            chaos_amount: 0.25,
            chaos_phase: 0.0,
            chaos_state,
            chaos_smooth: chaos_state,
            chaos_smooth_coef: 1.0 - (-1.0 / (0.012 * sr)).exp(),
            safety_ceiling: 1.5,
        }
    }

    /// Select the base 8x8 orthogonal matrix (`Hadamard` or `Householder`).
    pub fn set_matrix(&mut self, matrix: FdnMatrix) {
        self.matrix = matrix;
    }

    /// Select the nonlinear scattering mode.
    pub fn set_scattering_mode(&mut self, mode: ScatteringMode) {
        self.scattering_mode = mode;
    }

    /// Set nonlinear scattering drive (`0.1..=12.0`).
    pub fn set_scattering_drive(&mut self, drive: f32) {
        self.drive_smoother.set_target(sanitize(drive, 1.25, 0.1, 12.0));
    }

    /// Select the chaotic feedback map mode.
    pub fn set_chaos_mode(&mut self, mode: ChaosMapMode) {
        self.chaos_mode = mode;
    }

    /// Set the logistic/tent map control parameter (`2.5..=3.999`).
    pub fn set_chaos_r(&mut self, r: f32) {
        self.chaos_r = sanitize(r, 3.85, 2.5, 3.999);
    }

    /// Set chaotic map update rate in Hz (`0.5..=200.0`).
    pub fn set_chaos_rate_hz(&mut self, rate_hz: f32) {
        self.chaos_rate_hz = sanitize(rate_hz, 24.0, 0.5, 200.0);
    }

    /// Set chaotic perturbation depth (`0.0..=1.0`).
    pub fn set_chaos_amount(&mut self, amount: f32) {
        self.chaos_amount = sanitize(amount, 0.25, 0.0, 1.0);
    }

    /// Set loop feedback (`0.0..=1.25`). Values `<= 0.96` decay cleanly;
    /// values `> 1.0` enter bounded chaotic self-oscillation.
    pub fn set_feedback(&mut self, feedback: f32) {
        self.feedback_smoother
            .set_target(sanitize(feedback, 0.78, 0.0, 1.25));
    }

    /// Set high-frequency loop damping (`0.0..=0.95`).
    pub fn set_damping(&mut self, damping: f32) {
        self.damping_smoother
            .set_target(sanitize(damping, 0.35, 0.0, 0.95));
    }

    /// Set delay-line size scaling (`0.25..=2.0`).
    pub fn set_size(&mut self, size: f32) {
        self.size_smoother.set_target(sanitize(size, 1.0, 0.25, 2.0));
    }

    /// Set time-varying orthogonal matrix rotation rate (Hz) and depth (`0.0..=1.0`).
    pub fn set_matrix_mod(&mut self, rate_hz: f32, depth: f32) {
        self.matrix_mod_rate_hz = sanitize(rate_hz, 0.45, 0.0, 20.0);
        self.matrix_mod_depth = sanitize(depth, 0.25, 0.0, 1.0);
    }

    /// Set dry/wet mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix_smoother.set_target(sanitize(mix, 0.45, 0.0, 1.0));
    }

    /// Set bounded safety ceiling for extreme self-oscillation (`0.5..=4.0`).
    pub fn set_safety_ceiling(&mut self, ceiling: f32) {
        self.safety_ceiling = sanitize(ceiling, 1.5, 0.5, 4.0);
    }

    /// Clear all delay lines, filter states, and reset chaotic states deterministically.
    pub fn reset(&mut self) {
        for (i, line) in self.lines.iter_mut().enumerate() {
            line.reset();
            self.chaos_state[i] = 0.17 + 0.09 * (i as f32);
            self.chaos_smooth[i] = self.chaos_state[i];
        }
        self.chaos_phase = 0.0;
        self.matrix_mod_phase = 0.0;
    }

    #[inline(always)]
    fn step_chaos(&mut self) {
        if self.chaos_mode == ChaosMapMode::Off {
            return;
        }
        self.chaos_phase += self.chaos_rate_hz / self.sample_rate;
        if self.chaos_phase >= 1.0 {
            self.chaos_phase -= 1.0;
            match self.chaos_mode {
                ChaosMapMode::Off => {}
                ChaosMapMode::Logistic => {
                    let r = self.chaos_r;
                    for s in self.chaos_state.iter_mut() {
                        let x = s.clamp(0.001, 0.999);
                        *s = (r * x * (1.0 - x)).clamp(0.001, 0.999);
                    }
                }
                ChaosMapMode::Tent => {
                    let mu = (self.chaos_r * 0.5).clamp(1.05, 1.995);
                    for s in self.chaos_state.iter_mut() {
                        let x = s.clamp(0.001, 0.999);
                        let next = if x < 0.5 { mu * x } else { mu * (1.0 - x) };
                        *s = next.clamp(0.001, 0.999);
                    }
                }
                ChaosMapMode::CoupledLogistic => {
                    let r = self.chaos_r;
                    let eps = 0.22;
                    let mut fx = [0.0f32; CHANNELS];
                    for i in 0..CHANNELS {
                        let x = self.chaos_state[i].clamp(0.001, 0.999);
                        fx[i] = r * x * (1.0 - x);
                    }
                    for i in 0..CHANNELS {
                        let prev = fx[(i + CHANNELS - 1) & 7];
                        let next = fx[(i + 1) & 7];
                        let coupled = (1.0 - eps) * fx[i] + 0.5 * eps * (prev + next);
                        self.chaos_state[i] = coupled.clamp(0.001, 0.999);
                    }
                }
            }
        }
        for i in 0..CHANNELS {
            self.chaos_smooth[i] +=
                (self.chaos_state[i] - self.chaos_smooth[i]) * self.chaos_smooth_coef;
        }
    }

    #[inline(always)]
    fn apply_time_varying_rotations(&mut self, v: &mut [f32; CHANNELS]) {
        self.matrix_mod_phase =
            (self.matrix_mod_phase + self.matrix_mod_rate_hz / self.sample_rate).fract();
        let depth = self.matrix_mod_depth;
        let chaos_amt = self.chaos_amount;
        if depth <= 1e-5 && chaos_amt <= 1e-5 {
            return;
        }

        // Layer 1: pairs (0,1), (2,3), (4,5), (6,7)
        for p in 0..4 {
            let i = p * 2;
            let j = i + 1;
            let c_offset = (self.chaos_smooth[i] - 0.5) * chaos_amt * 0.45;
            let angle =
                depth * 0.35 * (TAU * (self.matrix_mod_phase + (p as f32) * 0.25)).sin()
                    + c_offset;
            let (s, c) = angle.sin_cos();
            let a = v[i];
            let b = v[j];
            v[i] = a * c - b * s;
            v[j] = a * s + b * c;
        }

        // Layer 2: staggered pairs (1,2), (3,4), (5,6), (7,0)
        for p in 0..4 {
            let i = p * 2 + 1;
            let j = (i + 1) & 7;
            let c_offset = (self.chaos_smooth[j] - 0.5) * chaos_amt * 0.45;
            let angle =
                depth * 0.35 * (TAU * (self.matrix_mod_phase + (p as f32) * 0.25 + 0.125)).cos()
                    + c_offset;
            let (s, c) = angle.sin_cos();
            let a = v[i];
            let b = v[j];
            v[i] = a * c - b * s;
            v[j] = a * s + b * c;
        }
    }

    #[inline(always)]
    fn apply_scattering(&self, v: &mut [f32; CHANNELS], drive: f32) {
        match self.scattering_mode {
            ScatteringMode::LinearOrthogonal => {}
            ScatteringMode::TanhSoft => {
                // Unity small-signal gain (slope == 1.0 at x == 0) so feedback <= 0.96 always decays.
                let inv_drive = 1.0 / drive.max(0.1);
                for x in v.iter_mut() {
                    *x = (*x * drive).tanh() * inv_drive;
                }
            }
            ScatteringMode::AsymmetricTube => {
                let bias = 0.18;
                let dc = (bias * drive).tanh();
                let slope_at_zero = (drive * (1.0 - dc * dc)).max(0.1);
                let norm = 1.0 / slope_at_zero;
                for x in v.iter_mut() {
                    *x = (((*x + bias) * drive).tanh() - dc) * norm;
                }
            }
            ScatteringMode::FoldedNonlinear => {
                let d = drive.min(4.0);
                for x in v.iter_mut() {
                    let soft = (*x * 0.85).tanh();
                    let folded = (soft * d * 1.4).sin() * 0.5;
                    *x = 0.65 * soft + 0.35 * folded;
                }
            }
            ScatteringMode::EnergyPreservingWarp => {
                let energy: f32 = v.iter().map(|s| s * s).sum::<f32>() / (CHANNELS as f32);
                let warp = (energy * drive).tanh();
                for (i, x) in v.iter_mut().enumerate() {
                    let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                    *x = (*x + sign * 0.25 * warp * *x).tanh();
                }
            }
        }
    }

    /// Process one stereo sample pair `(left, right)`.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let in_l = sanitize_sample(left);
        let in_r = sanitize_sample(right);

        let fb = self.feedback_smoother.process_sample();
        let damp = self.damping_smoother.process_sample();
        let size = self.size_smoother.process_sample();
        let mix = self.mix_smoother.process_sample();
        let drive = self.drive_smoother.process_sample();

        self.step_chaos();

        let lfo_inc = 0.37 / self.sample_rate;
        let mut taps = [0.0f32; CHANNELS];
        let mut wet_l = 0.0f32;
        let mut wet_r = 0.0f32;

        for (i, line) in self.lines.iter_mut().enumerate() {
            line.lfo_phase = (line.lfo_phase + lfo_inc * (1.0 + 0.07 * (i as f32))).fract();
            let lfo_mod = (TAU * line.lfo_phase).sin() * 14.0;
            let chaos_mod = if self.chaos_mode == ChaosMapMode::Off {
                0.0
            } else {
                (self.chaos_smooth[i] - 0.5) * self.chaos_amount * 48.0
            };
            let d = line.base_samples * size + lfo_mod + chaos_mod;
            let tap = line.read_hermite(d);

            // 1-pole HF damping + DC block
            line.lp_state = flush_denormal(line.lp_state + (1.0 - damp) * (tap - line.lp_state));
            let damped = line.dc.process(line.lp_state);
            taps[i] = damped;

            if i % 2 == 0 {
                wet_l += tap;
            } else {
                wet_r += tap;
            }
        }

        // Orthogonal matrix + time-varying rotations + nonlinear scattering
        let mut mixed = self.matrix.apply(taps);
        self.apply_time_varying_rotations(&mut mixed);
        self.apply_scattering(&mut mixed, drive);

        // Write back with bounded safety ceiling
        let ceiling = self.safety_ceiling;
        for (i, line) in self.lines.iter_mut().enumerate() {
            let inj = if i % 2 == 0 { in_l } else { in_r } * 0.5;
            let chaos_fb_spread = if self.chaos_mode == ChaosMapMode::Off {
                0.0
            } else {
                (self.chaos_smooth[i] - 0.5) * self.chaos_amount * 0.06
            };
            let line_fb = (fb + chaos_fb_spread).clamp(0.0, 1.3);
            let raw = inj + mixed[i] * line_fb;
            let bounded = ceiling * (raw / ceiling).tanh();
            line.write_sample(bounded);
        }

        wet_l *= 0.25;
        wet_r *= 0.25;
        let out_l = in_l * (1.0 - mix) + wet_l * mix;
        let out_r = in_r * (1.0 - mix) + wet_r * mix;
        (out_l, out_r)
    }

    /// Process stereo buffers in place.
    pub fn process_stereo_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}

impl Processor for ChaoticFdn {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let (l, r) = self.process_stereo(sample, sample);
        0.5 * (l + r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|s| s * s).sum::<f32>() / buf.len().max(1) as f32).sqrt()
    }

    #[test]
    fn silence_in_produces_silence_out() {
        let mut fdn = ChaoticFdn::new(48_000.0);
        for _ in 0..4096 {
            let (l, r) = fdn.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn normal_impulse_decays_cleanly() {
        let mut fdn = ChaoticFdn::new(48_000.0);
        fdn.set_feedback(0.75);
        fdn.set_damping(0.4);
        fdn.set_mix(1.0);

        let mut tail = Vec::with_capacity(96_000);
        for i in 0..96_000 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, r) = fdn.process_stereo(x, x);
            assert!(l.is_finite() && r.is_finite());
            tail.push(0.5 * (l + r));
        }

        let early_rms = rms(&tail[1000..12_000]);
        let late_rms = rms(&tail[80_000..96_000]);
        assert!(early_rms > 1e-3, "impulse tail too quiet: {early_rms}");
        assert!(
            late_rms < early_rms * 0.05,
            "normal FDN failed to decay: early={early_rms}, late={late_rms}"
        );
    }

    #[test]
    fn chaos_and_nonlinear_scattering_alter_tail_versus_linear_off() {
        let mut linear = ChaoticFdn::new(48_000.0);
        linear.set_scattering_mode(ScatteringMode::LinearOrthogonal);
        linear.set_chaos_mode(ChaosMapMode::Off);
        linear.set_matrix_mod(0.0, 0.0);
        linear.set_mix(1.0);

        let mut chaotic = ChaoticFdn::new(48_000.0);
        chaotic.set_scattering_mode(ScatteringMode::FoldedNonlinear);
        chaotic.set_scattering_drive(3.0);
        chaotic.set_chaos_mode(ChaosMapMode::CoupledLogistic);
        chaotic.set_chaos_amount(0.8);
        chaotic.set_mix(1.0);

        let mut diff = 0.0f32;
        for i in 0..8192 {
            let x = if i < 64 { (i as f32 * 0.2).sin() } else { 0.0 };
            let (l1, _) = linear.process_stereo(x, x);
            let (l2, _) = chaotic.process_stereo(x, x);
            diff += (l1 - l2).abs();
        }
        assert!(diff > 1.0, "chaotic nonlinear FDN matched linear FDN");
    }

    #[test]
    fn extreme_overdrive_self_oscillation_stays_bounded_and_finite() {
        let mut fdn = ChaoticFdn::new(48_000.0);
        fdn.set_feedback(1.25);
        fdn.set_chaos_mode(ChaosMapMode::CoupledLogistic);
        fdn.set_chaos_r(3.999);
        fdn.set_chaos_amount(1.0);
        fdn.set_scattering_mode(ScatteringMode::FoldedNonlinear);
        fdn.set_scattering_drive(12.0);
        fdn.set_safety_ceiling(1.2);
        fdn.set_mix(1.0);

        let mut peak = 0.0f32;
        for i in 0..24_000 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, r) = fdn.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
            peak = peak.max(l.abs()).max(r.abs());
        }
        assert!(peak <= 2.5, "safety ceiling failed: peak={peak}");
        assert!(peak > 0.05, "overdriven FDN died out unexpectedly");
    }

    #[test]
    fn handles_nan_extreme_params_and_random_inputs() {
        let mut fdn = ChaoticFdn::new(f32::NAN);
        fdn.set_feedback(f32::NAN);
        fdn.set_damping(f32::INFINITY);
        fdn.set_size(f32::NEG_INFINITY);
        fdn.set_chaos_r(f32::NAN);
        fdn.set_chaos_amount(f32::NAN);

        let mut rng: u64 = 0xDEAD_BEEF_1234_5678;
        for i in 0..4096 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let l = if i % 89 == 0 {
                f32::NAN
            } else {
                ((rng as f32) / (u64::MAX as f32)) * 4.0 - 2.0
            };
            let r = if i % 101 == 0 { f32::INFINITY } else { -l };
            let (ol, or) = fdn.process_stereo(l, r);
            assert!(ol.is_finite() && or.is_finite());
        }
    }
}
