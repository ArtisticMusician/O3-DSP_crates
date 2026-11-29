//! Dattorro (1997) figure-eight stereo plate reverb.
//!
//! Architecture:
//! - Pre-delay line (`0..=150 ms`)
//! - Input bandwidth one-pole lowpass
//! - 4 cascaded input allpass diffusers
//! - Cross-coupled stereo figure-8 tank with quadrature-LFO modulated allpasses,
//!   damping filters, DC blockers, and 7-tap decorrelated stereo output extraction.

use crate::synthesis::filters::DcBlocker;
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

#[derive(Debug, Clone)]
struct DelayTapLine {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
    len: usize,
}

impl DelayTapLine {
    fn new(len: usize) -> Self {
        let l = len.max(8);
        let cap = (l + 8).next_power_of_two();
        Self {
            buf: vec![0.0; cap],
            mask: cap - 1,
            write: 0,
            len: l,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
    }

    #[inline(always)]
    fn push(&mut self, x: f32) {
        self.buf[self.write] = flush_denormal(x);
        self.write = (self.write + 1) & self.mask;
    }

    #[inline(always)]
    fn read_tap(&self, tap: usize) -> f32 {
        let d = tap.min(self.len).max(1);
        self.buf[(self.write + self.buf.len() - d) & self.mask]
    }
}

#[derive(Debug, Clone)]
struct FixedAllpass {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
    delay: usize,
}

impl FixedAllpass {
    fn new(delay: usize) -> Self {
        let d = delay.max(2);
        let cap = (d + 4).next_power_of_two();
        Self {
            buf: vec![0.0; cap],
            mask: cap - 1,
            write: 0,
            delay: d,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
    }

    #[inline(always)]
    fn process(&mut self, x: f32, gain: f32) -> f32 {
        let read_idx = (self.write + self.buf.len() - self.delay) & self.mask;
        let delayed = self.buf[read_idx];
        let v = flush_denormal(x - gain * delayed);
        self.buf[self.write] = v;
        self.write = (self.write + 1) & self.mask;
        delayed + gain * v
    }

    #[inline(always)]
    fn read_tap(&self, tap: usize) -> f32 {
        let d = tap.min(self.delay).max(1);
        self.buf[(self.write + self.buf.len() - d) & self.mask]
    }
}

#[derive(Debug, Clone)]
struct ModAllpass {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
    base_delay: f32,
}

impl ModAllpass {
    fn new(base_delay: usize, excursion: usize) -> Self {
        let d = base_delay.max(4);
        let cap = (d + excursion + 8).next_power_of_two();
        Self {
            buf: vec![0.0; cap],
            mask: cap - 1,
            write: 0,
            base_delay: d as f32,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
    }

    #[inline(always)]
    fn process(&mut self, x: f32, gain: f32, mod_samples: f32) -> f32 {
        let d = (self.base_delay + mod_samples).clamp(2.0, (self.buf.len() - 4) as f32);
        let read_pos = (self.write as f32) - d + self.buf.len() as f32;
        let idx1 = read_pos.floor() as usize;
        let frac = read_pos - idx1 as f32;

        let y0 = self.buf[(idx1 + self.buf.len() - 1) & self.mask];
        let y1 = self.buf[idx1 & self.mask];
        let y2 = self.buf[(idx1 + 1) & self.mask];
        let y3 = self.buf[(idx1 + 2) & self.mask];
        let delayed = HermiteInterpolator::interpolate(y0, y1, y2, y3, frac);

        let v = x - gain * delayed;
        self.buf[self.write] = v;
        self.write = (self.write + 1) & self.mask;
        delayed + gain * v
    }
}

/// Real-time, zero-allocation Dattorro stereo plate reverb.
#[derive(Debug, Clone)]
pub struct PlateReverb {
    sample_rate: f32,
    scale: f32,
    predelay_buf: Vec<f32>,
    predelay_mask: usize,
    predelay_write: usize,
    predelay_samples: usize,
    bw_state: f32,
    bandwidth: f32,
    in_ap: [FixedAllpass; 4],
    mod_ap_a: ModAllpass,
    mod_ap_b: ModAllpass,
    d1_a: DelayTapLine,
    d1_b: DelayTapLine,
    ap2_a: FixedAllpass,
    ap2_b: FixedAllpass,
    d2_a: DelayTapLine,
    d2_b: DelayTapLine,
    damp_a: f32,
    damp_b: f32,
    dc_a: DcBlocker,
    dc_b: DcBlocker,
    tank_a: f32,
    tank_b: f32,
    decay: ParameterSmoother,
    damping: ParameterSmoother,
    diffusion: f32,
    mod_depth: f32,
    mod_rate_hz: f32,
    mod_phase: f32,
    mix: ParameterSmoother,
}

impl Default for PlateReverb {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl PlateReverb {
    /// Create a new Dattorro plate reverb scaled to `sample_rate`.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let scale = sr / 29_761.0;
        let sc = |v: usize| ((v as f32) * scale).round().max(2.0) as usize;
        let excursion = sc(16).max(4);
        let max_predelay = (0.155 * sr).ceil() as usize;
        let predelay_cap = max_predelay.max(16).next_power_of_two();

        Self {
            sample_rate: sr,
            scale,
            predelay_buf: vec![0.0; predelay_cap],
            predelay_mask: predelay_cap - 1,
            predelay_write: 0,
            predelay_samples: 0,
            bw_state: 0.0,
            bandwidth: 0.85,
            in_ap: [
                FixedAllpass::new(sc(142)),
                FixedAllpass::new(sc(107)),
                FixedAllpass::new(sc(379)),
                FixedAllpass::new(sc(277)),
            ],
            mod_ap_a: ModAllpass::new(sc(672), excursion),
            mod_ap_b: ModAllpass::new(sc(908), excursion),
            d1_a: DelayTapLine::new(sc(4453)),
            d1_b: DelayTapLine::new(sc(4217)),
            ap2_a: FixedAllpass::new(sc(1800)),
            ap2_b: FixedAllpass::new(sc(2656)),
            d2_a: DelayTapLine::new(sc(3720)),
            d2_b: DelayTapLine::new(sc(3163)),
            damp_a: 0.0,
            damp_b: 0.0,
            dc_a: DcBlocker::new(sr, 15.0),
            dc_b: DcBlocker::new(sr, 15.0),
            tank_a: 0.0,
            tank_b: 0.0,
            decay: ParameterSmoother::new(sr, 20.0, 0.72),
            damping: ParameterSmoother::new(sr, 20.0, 0.35),
            diffusion: 1.0,
            mod_depth: 0.6,
            mod_rate_hz: 0.8,
            mod_phase: 0.0,
            mix: ParameterSmoother::new(sr, 10.0, 0.35),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Set reverb tail decay (`0.0..=1.0`, mapped safely below unity).
    pub fn set_decay(&mut self, decay: f32) {
        let d = sanitize(decay, 0.65, 0.0, 1.0);
        self.decay.set_target(0.25 + d * 0.70);
    }

    /// Set high-frequency tank damping (`0.0..=1.0`, higher = darker tail).
    pub fn set_damping(&mut self, damping: f32) {
        self.damping
            .set_target(sanitize(damping, 0.35, 0.0, 0.92));
    }

    /// Set input bandwidth lowpass (`0.05..=1.0`, 1.0 = full brightness).
    pub fn set_bandwidth(&mut self, bw: f32) {
        self.bandwidth = sanitize(bw, 0.85, 0.05, 1.0);
    }

    /// Set allpass diffusion density (`0.0..=1.0`).
    pub fn set_diffusion(&mut self, diff: f32) {
        self.diffusion = sanitize(diff, 1.0, 0.0, 1.0);
    }

    /// Set pre-delay in milliseconds (`0.0..=150.0`).
    pub fn set_predelay_ms(&mut self, ms: f32) {
        let clamped = sanitize(ms, 0.0, 0.0, 150.0);
        let samp = (clamped * 0.001 * self.sample_rate).round() as usize;
        self.predelay_samples = samp.min(self.predelay_mask);
    }

    /// Set tank LFO modulation depth (`0.0..=1.0`).
    pub fn set_mod_depth(&mut self, depth: f32) {
        self.mod_depth = sanitize(depth, 0.6, 0.0, 1.0);
    }

    /// Set tank LFO modulation rate in Hz (`0.05..=5.0`).
    pub fn set_mod_rate_hz(&mut self, hz: f32) {
        self.mod_rate_hz = sanitize(hz, 0.8, 0.05, 5.0);
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.35, 0.0, 1.0));
    }

    /// Clear all delay lines, allpasses, and filter state.
    pub fn reset(&mut self) {
        self.predelay_buf.fill(0.0);
        self.predelay_write = 0;
        self.bw_state = 0.0;
        for ap in &mut self.in_ap {
            ap.reset();
        }
        self.mod_ap_a.reset();
        self.mod_ap_b.reset();
        self.d1_a.reset();
        self.d1_b.reset();
        self.ap2_a.reset();
        self.ap2_b.reset();
        self.d2_a.reset();
        self.d2_b.reset();
        self.damp_a = 0.0;
        self.damp_b = 0.0;
        self.dc_a.reset();
        self.dc_b.reset();
        self.tank_a = 0.0;
        self.tank_b = 0.0;
        self.mod_phase = 0.0;
    }

    #[inline(always)]
    fn tap_idx(&self, base_29761: usize) -> usize {
        ((base_29761 as f32) * self.scale).round().max(1.0) as usize
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let decay = self.decay.process_sample();
        let damp = self.damping.process_sample();
        let mix = self.mix.process_sample();

        let mono_in = (left + right) * 0.5;
        self.predelay_buf[self.predelay_write] = mono_in;
        let pd_read =
            (self.predelay_write + self.predelay_buf.len() - self.predelay_samples) & self.predelay_mask;
        let pre = self.predelay_buf[pd_read];
        self.predelay_write = (self.predelay_write + 1) & self.predelay_mask;

        // Input bandwidth lowpass
        self.bw_state = flush_denormal(self.bw_state + self.bandwidth * (pre - self.bw_state));

        // 4 input allpass diffusers
        let d1 = 0.75 * self.diffusion;
        let d2 = 0.625 * self.diffusion;
        let mut x = self.in_ap[0].process(self.bw_state, d1);
        x = self.in_ap[1].process(x, d1);
        x = self.in_ap[2].process(x, d2);
        x = self.in_ap[3].process(x, d2);

        // Quadrature LFO for tank allpasses
        self.mod_phase = (self.mod_phase + self.mod_rate_hz / self.sample_rate).fract();
        let (sin_m, cos_m) = (TAU * self.mod_phase).sin_cos();
        let exc = self.mod_depth * 12.0 * self.scale;

        let dd1 = 0.70 * self.diffusion;
        let dd2 = 0.50 * self.diffusion;

        // Tank half A (fed by tank_b + input)
        let mut a = self.mod_ap_a.process(x + self.tank_b, dd1, sin_m * exc);
        self.d1_a.push(a);
        a = self.d1_a.read_tap(self.d1_a.len);
        self.damp_a = flush_denormal((1.0 - damp) * a + damp * self.damp_a);
        a = self.dc_a.process(self.damp_a) * decay;
        a = self.ap2_a.process(a, dd2);
        self.d2_a.push(a);
        let out_a = self.d2_a.read_tap(self.d2_a.len) * decay;

        // Tank half B (fed by tank_a + input)
        let mut b = self.mod_ap_b.process(x + self.tank_a, dd1, cos_m * exc);
        self.d1_b.push(b);
        b = self.d1_b.read_tap(self.d1_b.len);
        self.damp_b = flush_denormal((1.0 - damp) * b + damp * self.damp_b);
        b = self.dc_b.process(self.damp_b) * decay;
        b = self.ap2_b.process(b, dd2);
        self.d2_b.push(b);
        let out_b = self.d2_b.read_tap(self.d2_b.len) * decay;

        self.tank_a = flush_denormal(out_a);
        self.tank_b = flush_denormal(out_b);

        // 7-tap decorrelated stereo output
        let wet_l = (self.d1_b.read_tap(self.tap_idx(266))
            + self.d1_b.read_tap(self.tap_idx(2974))
            - self.ap2_b.read_tap(self.tap_idx(1913))
            + self.d2_b.read_tap(self.tap_idx(1996))
            - self.d1_a.read_tap(self.tap_idx(1990))
            - self.ap2_a.read_tap(self.tap_idx(187))
            - self.d2_a.read_tap(self.tap_idx(1066)))
            * 0.35;

        let wet_r = (self.d1_a.read_tap(self.tap_idx(353))
            + self.d1_a.read_tap(self.tap_idx(3627))
            - self.ap2_a.read_tap(self.tap_idx(1228))
            + self.d2_a.read_tap(self.tap_idx(2673))
            - self.d1_b.read_tap(self.tap_idx(2111))
            - self.ap2_b.read_tap(self.tap_idx(335))
            - self.d2_b.read_tap(self.tap_idx(121)))
            * 0.35;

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
        let mut plate = PlateReverb::new(48_000.0);
        for _ in 0..4_096 {
            let (l, r) = plate.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn impulse_produces_decorrelated_stereo_tail_and_decays() {
        let mut plate = PlateReverb::new(48_000.0);
        plate.set_decay(0.4);
        plate.set_mix(1.0);
        for _ in 0..4_800 {
            plate.process_stereo(0.0, 0.0);
        }

        let mut ls = Vec::with_capacity(96_000);
        let mut rs = Vec::with_capacity(96_000);
        for i in 0..96_000 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, r) = plate.process_stereo(x, x);
            ls.push(l);
            rs.push(r);
        }

        let early_e = energy(&ls[..24_000]);
        let late_e = energy(&ls[72_000..]);
        let diff_e: f32 = ls[..12_000]
            .iter()
            .zip(&rs[..12_000])
            .map(|(a, b)| (a - b) * (a - b))
            .sum();

        assert!(early_e > 0.01, "plate produced no tail");
        assert!(diff_e > 0.005, "plate stereo outputs were identical");
        assert!(late_e < early_e * 0.05, "plate did not decay: early={early_e}, late={late_e}");
    }

    #[test]
    fn higher_decay_produces_more_tail_energy() {
        let measure = |decay: f32| -> f32 {
            let mut plate = PlateReverb::new(48_000.0);
            plate.set_decay(decay);
            plate.set_mix(1.0);
            for _ in 0..4_800 {
                plate.process_stereo(0.0, 0.0);
            }
            let mut e = 0.0f32;
            for i in 0..48_000 {
                let (l, _) = plate.process_stereo(if i == 0 { 1.0 } else { 0.0 }, 0.0);
                if i > 12_000 {
                    e += l * l;
                }
            }
            e
        };

        assert!(measure(0.9) > measure(0.2) * 3.0);
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut plate = PlateReverb::new(48_000.0);
        plate.set_decay(f32::NAN);
        plate.set_damping(f32::INFINITY);
        plate.set_bandwidth(f32::NEG_INFINITY);
        plate.set_diffusion(f32::NAN);
        plate.set_predelay_ms(f32::NAN);
        plate.set_mod_depth(f32::NAN);
        plate.set_mod_rate_hz(f32::NAN);
        plate.set_mix(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e4 } else { -1e4 };
            let (l, r) = plate.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        plate.reset();
        assert_eq!(plate.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut plate = PlateReverb::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = plate.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
