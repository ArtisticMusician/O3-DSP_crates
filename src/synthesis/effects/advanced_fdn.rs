//! Advanced 8-channel Feedback Delay Network (FDN) reverb with selectable
//! orthogonal mixing matrices, two-band frequency-dependent T60 decay,
//! input diffusion, modulation, and lossless freeze.

use crate::synthesis::effects::diffusion_network::DiffusionNetwork;
use crate::synthesis::filters::DcBlocker;
use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother};
use std::f32::consts::TAU;

const FDN_CHANNELS: usize = 8;
const INV_SQRT_8: f32 = 0.35355338;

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

/// Orthogonal feedback mixing matrix for [`AdvancedFdn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FdnMatrix {
    /// 8×8 normalized Walsh-Hadamard matrix (`||Hx||_2 == ||x||_2`).
    #[default]
    Hadamard,
    /// 8×8 Householder reflection matrix (`y_i = x_i - 0.25 * sum(x)`).
    Householder,
}

impl FdnMatrix {
    /// Apply the orthogonal 8×8 transform in place.
    #[inline]
    pub fn apply(self, x: [f32; FDN_CHANNELS]) -> [f32; FDN_CHANNELS] {
        match self {
            FdnMatrix::Hadamard => {
                // Stage 1 (pairs)
                let a = [
                    x[0] + x[1],
                    x[0] - x[1],
                    x[2] + x[3],
                    x[2] - x[3],
                    x[4] + x[5],
                    x[4] - x[5],
                    x[6] + x[7],
                    x[6] - x[7],
                ];
                // Stage 2 (quads)
                let b = [
                    a[0] + a[2],
                    a[1] + a[3],
                    a[0] - a[2],
                    a[1] - a[3],
                    a[4] + a[6],
                    a[5] + a[7],
                    a[4] - a[6],
                    a[5] - a[7],
                ];
                // Stage 3 (octets)
                [
                    (b[0] + b[4]) * INV_SQRT_8,
                    (b[1] + b[5]) * INV_SQRT_8,
                    (b[2] + b[6]) * INV_SQRT_8,
                    (b[3] + b[7]) * INV_SQRT_8,
                    (b[0] - b[4]) * INV_SQRT_8,
                    (b[1] - b[5]) * INV_SQRT_8,
                    (b[2] - b[6]) * INV_SQRT_8,
                    (b[3] - b[7]) * INV_SQRT_8,
                ]
            }
            FdnMatrix::Householder => {
                let sum: f32 = x.iter().sum();
                let k = sum * 0.25; // 2 / 8
                [
                    x[0] - k,
                    x[1] - k,
                    x[2] - k,
                    x[3] - k,
                    x[4] - k,
                    x[5] - k,
                    x[6] - k,
                    x[7] - k,
                ]
            }
        }
    }
}

#[derive(Debug, Clone)]
struct FdnLine {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
    base_samples: f32,
    lfo_phase: f32,
    lp_state: f32,
    dc: DcBlocker,
}

impl FdnLine {
    fn new(sample_rate: f32, delay_ms: f32, phase_init: f32) -> Self {
        let base_samples = (delay_ms * 0.001 * sample_rate).max(16.0);
        // Reserve 2x size headroom + LFO modulation + Hermite stencil.
        let cap = ((base_samples * 2.1).ceil() as usize + 64)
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
    fn read_modulated(&mut self, mod_samples: f32, size: f32) -> f32 {
        let max_d = (self.buf.len() - 4) as f32;
        let d = (self.base_samples * size + mod_samples).clamp(2.0, max_d);
        let read_pos = (self.write as f32) - d + self.buf.len() as f32;
        let idx1 = read_pos.floor() as usize;
        let frac = read_pos - idx1 as f32;

        let y0 = self.buf[(idx1 + self.buf.len() - 1) & self.mask];
        let y1 = self.buf[idx1 & self.mask];
        let y2 = self.buf[(idx1 + 1) & self.mask];
        let y3 = self.buf[(idx1 + 2) & self.mask];
        HermiteInterpolator::interpolate(y0, y1, y2, y3, frac)
    }

    #[inline(always)]
    fn write(&mut self, x: f32) {
        self.buf[self.write] = x;
        self.write = (self.write + 1) & self.mask;
    }
}

/// Real-time, zero-allocation 8-channel advanced FDN reverb.
#[derive(Debug, Clone)]
pub struct AdvancedFdn {
    sample_rate: f32,
    matrix: FdnMatrix,
    lines: [FdnLine; FDN_CHANNELS],
    diffuser: DiffusionNetwork,
    diffusion_amt: f32,
    predelay_buf_l: Vec<f32>,
    predelay_buf_r: Vec<f32>,
    predelay_mask: usize,
    predelay_write: usize,
    predelay_samples: usize,
    rt60_low_sec: f32,
    rt60_high_sec: f32,
    crossover_alpha: f32,
    g_low: [f32; FDN_CHANNELS],
    g_high: [f32; FDN_CHANNELS],
    mod_depth: f32,
    mod_rate_hz: f32,
    size: ParameterSmoother,
    freeze: bool,
    mix: ParameterSmoother,
}

impl Default for AdvancedFdn {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl AdvancedFdn {
    /// Create a new 8-channel advanced FDN reverb.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        // 8 mutually-prime-inspired delay times (~28 to ~73 ms).
        let times_ms = [28.3, 33.7, 39.1, 45.7, 52.3, 59.9, 66.1, 73.3];
        let lines = [
            FdnLine::new(sr, times_ms[0], 0.000),
            FdnLine::new(sr, times_ms[1], 0.125),
            FdnLine::new(sr, times_ms[2], 0.250),
            FdnLine::new(sr, times_ms[3], 0.375),
            FdnLine::new(sr, times_ms[4], 0.500),
            FdnLine::new(sr, times_ms[5], 0.625),
            FdnLine::new(sr, times_ms[6], 0.750),
            FdnLine::new(sr, times_ms[7], 0.875),
        ];

        let max_pd = (0.205 * sr).ceil() as usize;
        let pd_cap = max_pd.max(16).next_power_of_two();

        let mut fdn = Self {
            sample_rate: sr,
            matrix: FdnMatrix::Hadamard,
            lines,
            diffuser: DiffusionNetwork::new(sr, 4),
            diffusion_amt: 0.7,
            predelay_buf_l: vec![0.0; pd_cap],
            predelay_buf_r: vec![0.0; pd_cap],
            predelay_mask: pd_cap - 1,
            predelay_write: 0,
            predelay_samples: 0,
            rt60_low_sec: 2.2,
            rt60_high_sec: 1.2,
            crossover_alpha: 0.0,
            g_low: [0.0; FDN_CHANNELS],
            g_high: [0.0; FDN_CHANNELS],
            mod_depth: 0.35,
            mod_rate_hz: 0.45,
            size: ParameterSmoother::new(sr, 25.0, 1.0),
            freeze: false,
            mix: ParameterSmoother::new(sr, 10.0, 0.35),
        };
        fdn.set_crossover_hz(2_500.0);
        fdn.recompute_gains();
        fdn
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Select feedback mixing matrix ([`FdnMatrix::Hadamard`] or [`FdnMatrix::Householder`]).
    pub fn set_matrix(&mut self, matrix: FdnMatrix) {
        self.matrix = matrix;
    }

    /// Set low-frequency RT60 decay time in seconds (`0.2..=20.0`).
    pub fn set_rt60_low_sec(&mut self, sec: f32) {
        self.rt60_low_sec = sanitize(sec, 2.2, 0.2, 20.0);
        self.recompute_gains();
    }

    /// Set high-frequency RT60 decay time in seconds (`0.1..=15.0`).
    pub fn set_rt60_high_sec(&mut self, sec: f32) {
        self.rt60_high_sec = sanitize(sec, 1.2, 0.1, 15.0);
        self.recompute_gains();
    }

    /// Set low/high decay crossover frequency in Hz (`200.0..=8000.0`).
    pub fn set_crossover_hz(&mut self, hz: f32) {
        let fc = sanitize(hz, 2_500.0, 200.0, 8_000.0_f32.min(self.sample_rate * 0.45));
        self.crossover_alpha = 1.0 - (-TAU * fc / self.sample_rate).exp();
    }

    /// Set input diffusion blend (`0.0..=1.0`).
    pub fn set_diffusion(&mut self, amount: f32) {
        self.diffusion_amt = sanitize(amount, 0.7, 0.0, 1.0);
        self.diffuser.set_mix(self.diffusion_amt);
    }

    /// Set pre-delay in milliseconds (`0.0..=200.0`).
    pub fn set_predelay_ms(&mut self, ms: f32) {
        let clamped = sanitize(ms, 0.0, 0.0, 200.0);
        let samp = (clamped * 0.001 * self.sample_rate).round() as usize;
        self.predelay_samples = samp.min(self.predelay_mask);
    }

    /// Set tank delay-line LFO modulation depth (`0.0..=1.0`).
    pub fn set_mod_depth(&mut self, depth: f32) {
        self.mod_depth = sanitize(depth, 0.35, 0.0, 1.0);
    }

    /// Set tank LFO modulation rate in Hz (`0.05..=5.0`).
    pub fn set_mod_rate_hz(&mut self, hz: f32) {
        self.mod_rate_hz = sanitize(hz, 0.45, 0.05, 5.0);
    }

    /// Set room size multiplier (`0.5..=2.0`).
    pub fn set_size(&mut self, size: f32) {
        self.size.set_target(sanitize(size, 1.0, 0.5, 2.0));
        self.recompute_gains();
    }

    /// Engage or disengage lossless freeze (mutes new input and holds tank energy).
    pub fn set_freeze(&mut self, freeze: bool) {
        self.freeze = freeze;
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.35, 0.0, 1.0));
    }

    /// Clear all delay lines, diffuser, and filter state.
    pub fn reset(&mut self) {
        for line in &mut self.lines {
            line.reset();
        }
        self.diffuser.reset();
        self.predelay_buf_l.fill(0.0);
        self.predelay_buf_r.fill(0.0);
        self.predelay_write = 0;
    }

    fn recompute_gains(&mut self) {
        let size = self.size.current_value();
        for (i, line) in self.lines.iter().enumerate() {
            let tau = (line.base_samples * size) / self.sample_rate;
            self.g_low[i] = 10.0f32
                .powf(-3.0 * tau / self.rt60_low_sec)
                .clamp(0.0, 0.995);
            self.g_high[i] = 10.0f32
                .powf(-3.0 * tau / self.rt60_high_sec)
                .clamp(0.0, 0.995);
        }
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let size = self.size.process_sample();
        let mix = self.mix.process_sample();

        self.predelay_buf_l[self.predelay_write] = left;
        self.predelay_buf_r[self.predelay_write] = right;
        let pd_idx =
            (self.predelay_write + self.predelay_buf_l.len() - self.predelay_samples) & self.predelay_mask;
        let pd_l = self.predelay_buf_l[pd_idx];
        let pd_r = self.predelay_buf_r[pd_idx];
        self.predelay_write = (self.predelay_write + 1) & self.predelay_mask;

        let (in_l, in_r) = if self.freeze {
            (0.0, 0.0)
        } else if self.diffusion_amt > 1e-4 {
            self.diffuser.process_stereo(pd_l, pd_r)
        } else {
            (pd_l, pd_r)
        };

        let exc = self.mod_depth * 0.0005 * self.sample_rate; // up to +/- 0.5 ms
        let mut outs = [0.0f32; FDN_CHANNELS];
        for (i, line) in self.lines.iter_mut().enumerate() {
            line.lfo_phase = (line.lfo_phase + self.mod_rate_hz / self.sample_rate).fract();
            let mod_samp = (TAU * line.lfo_phase).sin() * exc;
            outs[i] = line.read_modulated(mod_samp, size);
        }

        let mixed = self.matrix.apply(outs);

        let inj_even = in_l * 0.5;
        let inj_odd = in_r * 0.5;
        for (i, line) in self.lines.iter_mut().enumerate() {
            let x = mixed[i];
            let damped = if self.freeze {
                x
            } else {
                line.lp_state = flush_denormal(line.lp_state + self.crossover_alpha * (x - line.lp_state));
                let lp = line.lp_state;
                let hp = x - lp;
                flush_denormal(line.dc.process(self.g_low[i] * lp + self.g_high[i] * hp))
            };
            let inj = if i % 2 == 0 { inj_even } else { inj_odd };
            line.write(flush_denormal(damped + inj));
        }

        let wet_l = (outs[0] + outs[2] + outs[4] + outs[6]) * 0.5;
        let wet_r = (outs[1] + outs[3] + outs[5] + outs[7]) * 0.5;

        (
            sanitize_sample(left * (1.0 - mix) + wet_l * mix),
            sanitize_sample(right * (1.0 - mix) + wet_r * mix),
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

    fn energy(buf: &[f32]) -> f32 {
        buf.iter().map(|s| s * s).sum()
    }

    #[test]
    fn matrices_are_norm_preserving() {
        let v = [0.3, -0.7, 0.1, 0.9, -0.2, 0.5, -0.4, 0.6];
        let norm_in: f32 = v.iter().map(|x| x * x).sum();
        for m in [FdnMatrix::Hadamard, FdnMatrix::Householder] {
            let out = m.apply(v);
            let norm_out: f32 = out.iter().map(|x| x * x).sum();
            assert!(
                (norm_in - norm_out).abs() < 1e-5,
                "{m:?} not orthogonal: {norm_in} vs {norm_out}"
            );
        }
    }

    #[test]
    fn silence_stays_silent() {
        let mut fdn = AdvancedFdn::new(48_000.0);
        for _ in 0..4_096 {
            let (l, r) = fdn.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn impulse_decays_cleanly_in_both_matrices() {
        for m in [FdnMatrix::Hadamard, FdnMatrix::Householder] {
            let mut fdn = AdvancedFdn::new(48_000.0);
            fdn.set_matrix(m);
            fdn.set_rt60_low_sec(0.8);
            fdn.set_rt60_high_sec(0.5);
            fdn.set_mix(1.0);
            for _ in 0..4_800 {
                fdn.process_stereo(0.0, 0.0);
            }

            let mut out = Vec::with_capacity(96_000);
            for i in 0..96_000 {
                let (l, _) = fdn.process_stereo(if i == 0 { 1.0 } else { 0.0 }, 0.0);
                out.push(l);
            }
            let early = energy(&out[..24_000]);
            let late = energy(&out[72_000..]);
            assert!(early > 0.01);
            assert!(late < early * 0.05, "{m:?} did not decay: early={early}, late={late}");
        }
    }

    #[test]
    fn freeze_holds_tail_energy_without_decay() {
        let mut fdn = AdvancedFdn::new(48_000.0);
        fdn.set_mix(1.0);
        for i in 0..8_192 {
            let x = (TAU * 330.0 * i as f32 / 48_000.0).sin() * 0.3;
            fdn.process_stereo(x, x);
        }
        fdn.set_freeze(true);
        let mut mid_e = 0.0f32;
        let mut late_e = 0.0f32;
        for i in 0..48_000 {
            let (l, _) = fdn.process_stereo(0.0, 0.0);
            if i >= 12_000 && i < 24_000 {
                mid_e += l * l;
            } else if i >= 36_000 {
                late_e += l * l;
            }
        }
        assert!(mid_e > 1.0 && (late_e / mid_e) > 0.85, "freeze decayed: mid={mid_e}, late={late_e}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut fdn = AdvancedFdn::new(48_000.0);
        fdn.set_rt60_low_sec(f32::NAN);
        fdn.set_rt60_high_sec(f32::INFINITY);
        fdn.set_crossover_hz(f32::NEG_INFINITY);
        fdn.set_diffusion(f32::NAN);
        fdn.set_predelay_ms(f32::NAN);
        fdn.set_mod_depth(f32::NAN);
        fdn.set_mod_rate_hz(f32::NAN);
        fdn.set_size(f32::NAN);
        fdn.set_mix(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e4 } else { -1e4 };
            let (l, r) = fdn.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        fdn.reset();
        assert_eq!(fdn.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut fdn = AdvancedFdn::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = fdn.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
