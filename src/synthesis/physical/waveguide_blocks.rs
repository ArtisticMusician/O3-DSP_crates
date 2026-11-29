//! Modular physical modeling waveguide and excitation building blocks.
//!
//! Provides standalone, composable, zero-allocation physical modeling primitives:
//! - [`ScatteringJunction`]: 2-port Kelly-Lochbaum acoustic impedance junction.
//! - [`ThreePortJunction`]: 3-port Kirchhoff admittance junction (string/bridge/fret splits).
//! - [`DispersionAllpassChain`]: Cascaded 1st-order allpass chain modeling stiff string/bar dispersion.
//! - [`BowFrictionTable`]: Pre-allocated 512-entry Friedlander/Smith stick-slip friction LUT.
//! - [`ReedPressureCurve`]: Pre-allocated 512-entry single-reed pressure-reflection LUT.
//! - [`BrassLipResonator`]: 2nd-order damped mass-spring brass lip valve coupled to bore pressure.
//! - [`WaveguideExcitationBlocks`]: Composite bidirectional waveguide combining the blocks above.

use crate::synthesis::filters::DcBlocker;
use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::TAU;

/// Maximum cascaded 1st-order allpass dispersion stages in [`DispersionAllpassChain`].
pub const MAX_DISPERSION_STAGES: usize = 16;
const LUT_LEN: usize = 512;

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

/// 2-port Kelly-Lochbaum scattering junction between two acoustic impedances.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScatteringJunction {
    reflection: f32,
}

impl Default for ScatteringJunction {
    fn default() -> Self {
        Self { reflection: 0.0 }
    }
}

impl ScatteringJunction {
    /// Create a junction with explicit reflection coefficient `k` in `-0.999..=0.999`.
    pub fn new(reflection: f32) -> Self {
        Self {
            reflection: sanitize(reflection, 0.0, -0.999, 0.999),
        }
    }

    /// Create a junction from left and right wave impedances `Z_left`, `Z_right`.
    pub fn from_impedances(z_left: f32, z_right: f32) -> Self {
        let zl = sanitize(z_left, 1.0, 1e-4, 1e6);
        let zr = sanitize(z_right, 1.0, 1e-4, 1e6);
        let k = (zr - zl) / (zr + zl);
        Self::new(k)
    }

    /// Set reflection coefficient `k` in `-0.999..=0.999`.
    pub fn set_reflection(&mut self, reflection: f32) {
        self.reflection = sanitize(reflection, 0.0, -0.999, 0.999);
    }

    /// Current reflection coefficient.
    #[inline(always)]
    pub fn reflection(&self) -> f32 {
        self.reflection
    }

    /// Scatter incoming waves `(left_in, right_in)` into outgoing waves `(left_out, right_out)`.
    #[inline(always)]
    pub fn process(&self, left_in: f32, right_in: f32) -> (f32, f32) {
        let li = sanitize_sample(left_in);
        let ri = sanitize_sample(right_in);
        let k = self.reflection;
        let left_out = ri * (1.0 - k) + li * k;
        let right_out = li * (1.0 + k) - ri * k;
        (left_out, right_out)
    }
}

/// 3-port Kirchhoff admittance junction conserving total acoustic wave power.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThreePortJunction {
    admittances: [f32; 3],
    inv_sum: f32,
}

impl Default for ThreePortJunction {
    fn default() -> Self {
        Self::new(1.0, 1.0, 1.0)
    }
}

impl ThreePortJunction {
    /// Create a 3-port junction from positive port admittances `(y0, y1, y2)`.
    pub fn new(y0: f32, y1: f32, y2: f32) -> Self {
        let mut j = Self {
            admittances: [1.0; 3],
            inv_sum: 1.0 / 3.0,
        };
        j.set_admittances(y0, y1, y2);
        j
    }

    /// Update port admittances (`>= 1e-4`).
    pub fn set_admittances(&mut self, y0: f32, y1: f32, y2: f32) {
        let a = sanitize(y0, 1.0, 1e-4, 1e6);
        let b = sanitize(y1, 1.0, 1e-4, 1e6);
        let c = sanitize(y2, 1.0, 1e-4, 1e6);
        self.admittances = [a, b, c];
        self.inv_sum = 1.0 / (a + b + c);
    }

    /// Scatter three incoming wave pressures `(v0, v1, v2)` into outgoing waves.
    #[inline(always)]
    pub fn process(&self, v0: f32, v1: f32, v2: f32) -> (f32, f32, f32) {
        let a = sanitize_sample(v0);
        let b = sanitize_sample(v1);
        let c = sanitize_sample(v2);
        let v_j = 2.0
            * (self.admittances[0] * a + self.admittances[1] * b + self.admittances[2] * c)
            * self.inv_sum;
        (v_j - a, v_j - b, v_j - c)
    }
}

/// Cascaded 1st-order allpass filter chain modeling stiff-string or bar dispersion.
#[derive(Debug, Clone)]
pub struct DispersionAllpassChain {
    stages: usize,
    coeff: f32,
    x1: [f32; MAX_DISPERSION_STAGES],
    y1: [f32; MAX_DISPERSION_STAGES],
}

impl Default for DispersionAllpassChain {
    fn default() -> Self {
        Self::new(4, 0.25)
    }
}

impl DispersionAllpassChain {
    /// Create a dispersion chain with `stages` (`0..=MAX_DISPERSION_STAGES`) and coefficient `a`.
    pub fn new(stages: usize, coeff: f32) -> Self {
        Self {
            stages: stages.min(MAX_DISPERSION_STAGES),
            coeff: sanitize(coeff, 0.25, -0.98, 0.98),
            x1: [0.0; MAX_DISPERSION_STAGES],
            y1: [0.0; MAX_DISPERSION_STAGES],
        }
    }

    /// Set active stage count (`0..=MAX_DISPERSION_STAGES`).
    pub fn set_stages(&mut self, stages: usize) {
        self.stages = stages.min(MAX_DISPERSION_STAGES);
    }

    /// Set 1st-order allpass coefficient `a` in `-0.98..=0.98`.
    pub fn set_coefficient(&mut self, coeff: f32) {
        self.coeff = sanitize(coeff, 0.25, -0.98, 0.98);
    }

    /// Clear all stage delay histories.
    pub fn reset(&mut self) {
        self.x1 = [0.0; MAX_DISPERSION_STAGES];
        self.y1 = [0.0; MAX_DISPERSION_STAGES];
    }
}

impl Processor for DispersionAllpassChain {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let mut x = sanitize_sample(sample);
        let a = self.coeff;
        for i in 0..self.stages {
            let y = flush_denormal(a * x + self.x1[i] - a * self.y1[i]);
            self.x1[i] = x;
            self.y1[i] = y;
            x = y;
        }
        x
    }
}

/// Pre-allocated 512-entry Friedlander/Smith bow-string stick-slip friction lookup table.
#[derive(Debug, Clone)]
pub struct BowFrictionTable {
    lut: Vec<f32>,
    bow_velocity: f32,
    pressure: f32,
    stick_slope: f32,
}

impl Default for BowFrictionTable {
    fn default() -> Self {
        Self::new()
    }
}

impl BowFrictionTable {
    /// Pre-allocate and populate the 512-entry friction LUT over normalized `dv in [-2.0, 2.0]`.
    pub fn new() -> Self {
        let mut table = Self {
            lut: vec![0.0; LUT_LEN],
            bow_velocity: 0.3,
            pressure: 0.5,
            stick_slope: 4.0,
        };
        table.rebuild_lut();
        table
    }

    /// Set bow velocity in `-2.0..=2.0`.
    pub fn set_velocity(&mut self, velocity: f32) {
        self.bow_velocity = sanitize(velocity, 0.3, -2.0, 2.0);
    }

    /// Set bow pressure in `0.0..=1.0`.
    pub fn set_pressure(&mut self, pressure: f32) {
        self.pressure = sanitize(pressure, 0.5, 0.0, 1.0);
    }

    /// Set stick-region slope (`0.5..=12.0`) and rebuild the LUT.
    pub fn set_stick_slope(&mut self, slope: f32) {
        self.stick_slope = sanitize(slope, 4.0, 0.5, 12.0);
        self.rebuild_lut();
    }

    fn rebuild_lut(&mut self) {
        for i in 0..LUT_LEN {
            let u = (i as f32 / (LUT_LEN - 1) as f32) * 4.0 - 2.0; // [-2, 2]
            // Smooth stick-slip curve: linear near 0, decaying hyperbolically for large |dv|.
            let val = (self.stick_slope * u) / (1.0 + (self.stick_slope * u).powi(2));
            self.lut[i] = val;
        }
    }

    /// Evaluate friction force for a given string velocity (zero allocation, linear LUT lookup).
    #[inline(always)]
    pub fn evaluate(&self, string_velocity: f32) -> f32 {
        let dv = (self.bow_velocity - sanitize_sample(string_velocity)).clamp(-2.0, 2.0);
        let norm = (dv + 2.0) * 0.25 * (LUT_LEN - 1) as f32;
        let idx = (norm as usize).min(LUT_LEN - 2);
        let frac = norm - idx as f32;
        let mu = self.lut[idx] + (self.lut[idx + 1] - self.lut[idx]) * frac;
        self.pressure * mu
    }
}

/// Pre-allocated 512-entry single-reed nonlinear pressure reflection curve.
#[derive(Debug, Clone)]
pub struct ReedPressureCurve {
    lut: Vec<f32>,
    stiffness: f32,
    offset: f32,
}

impl Default for ReedPressureCurve {
    fn default() -> Self {
        Self::new()
    }
}

impl ReedPressureCurve {
    /// Pre-allocate and populate the 512-entry reed reflection LUT over `delta_p in [-1.0, 1.0]`.
    pub fn new() -> Self {
        let mut reed = Self {
            lut: vec![0.0; LUT_LEN],
            stiffness: 0.7,
            offset: 0.6,
        };
        reed.rebuild_lut();
        reed
    }

    /// Set reed stiffness (`0.1..=2.0`) and rebuild the LUT.
    pub fn set_stiffness(&mut self, stiffness: f32) {
        self.stiffness = sanitize(stiffness, 0.7, 0.1, 2.0);
        self.rebuild_lut();
    }

    /// Set reed rest-opening offset (`0.1..=1.2`) and rebuild the LUT.
    pub fn set_offset(&mut self, offset: f32) {
        self.offset = sanitize(offset, 0.6, 0.1, 1.2);
        self.rebuild_lut();
    }

    fn rebuild_lut(&mut self) {
        for i in 0..LUT_LEN {
            let dp = (i as f32 / (LUT_LEN - 1) as f32) * 2.0 - 1.0; // [-1, 1]
            let r = self.offset - self.stiffness * dp;
            self.lut[i] = r.clamp(-1.0, 1.0);
        }
    }

    /// Evaluate reed reflection coefficient in `-1.0..=1.0` for pressure difference `delta_p`.
    #[inline(always)]
    pub fn evaluate(&self, delta_pressure: f32) -> f32 {
        let dp = sanitize_sample(delta_pressure).clamp(-1.0, 1.0);
        let norm = (dp + 1.0) * 0.5 * (LUT_LEN - 1) as f32;
        let idx = (norm as usize).min(LUT_LEN - 2);
        let frac = norm - idx as f32;
        self.lut[idx] + (self.lut[idx + 1] - self.lut[idx]) * frac
    }
}

/// 2nd-order damped mass-spring brass lip-reed resonator coupled to bore pressure.
#[derive(Debug, Clone, Copy)]
pub struct BrassLipResonator {
    sample_rate: f32,
    lip_freq_hz: f32,
    lip_q: f32,
    mouth_pressure: f32,
    pos: f32,
    vel: f32,
}

impl Default for BrassLipResonator {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl BrassLipResonator {
    /// Create a brass lip resonator at `sample_rate`.
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate: sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0),
            lip_freq_hz: 220.0,
            lip_q: 3.0,
            mouth_pressure: 0.0,
            pos: 0.0,
            vel: 0.0,
        }
    }

    /// Set lip resonant frequency in Hz (`20.0..=2000.0`).
    pub fn set_lip_frequency(&mut self, freq_hz: f32) {
        self.lip_freq_hz = sanitize(freq_hz, 220.0, 20.0, (self.sample_rate * 0.25).min(2000.0));
    }

    /// Set lip damping Q (`0.5..=20.0`).
    pub fn set_lip_q(&mut self, q: f32) {
        self.lip_q = sanitize(q, 3.0, 0.5, 20.0);
    }

    /// Set blowing mouth pressure (`0.0..=1.5`).
    pub fn set_mouth_pressure(&mut self, pressure: f32) {
        self.mouth_pressure = sanitize(pressure, 0.0, 0.0, 1.5);
    }

    /// Clear lip displacement and velocity.
    pub fn reset(&mut self) {
        self.pos = 0.0;
        self.vel = 0.0;
    }

    /// Advance the lip valve by one sample given incoming `bore_pressure`, returning bore excitation.
    #[inline(always)]
    pub fn process(&mut self, bore_pressure: f32) -> f32 {
        let bp = sanitize_sample(bore_pressure);
        let w = (TAU * self.lip_freq_hz / self.sample_rate).min(1.2);
        let damp = w / self.lip_q;
        let dp = self.mouth_pressure - bp;
        let accel = -w * w * self.pos - damp * self.vel + w * w * dp;
        self.vel = flush_denormal((self.vel + accel).clamp(-4.0, 4.0));
        self.pos = flush_denormal((self.pos + self.vel).clamp(-1.0, 1.5));

        let opening = self.pos.max(0.0);
        let flow = opening * dp.signum() * dp.abs().sqrt();
        (bp * 0.85 + flow * 0.35).clamp(-1.5, 1.5)
    }
}

/// Excitation mode for [`WaveguideExcitationBlocks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WaveguideExcitationMode {
    /// Continuous bow stick-slip friction excitation.
    #[default]
    Bow,
    /// Single-reed woodwind pressure valve.
    Reed,
    /// Brass lip-reed mass-spring valve.
    BrassLip,
    /// Passive waveguide driven by external audio input.
    External,
}

/// Composite bidirectional waveguide combining scattering, dispersion, and physical exciters.
#[derive(Debug, Clone)]
pub struct WaveguideExcitationBlocks {
    sample_rate: f32,
    mode: WaveguideExcitationMode,
    delay_buf: Vec<f32>,
    delay_mask: usize,
    write_idx: usize,
    freq_smoother: ParameterSmoother,
    feedback_damping: f32,
    lp_state: f32,
    dc_blocker: DcBlocker,

    pub junction: ScatteringJunction,
    pub three_port: ThreePortJunction,
    pub dispersion: DispersionAllpassChain,
    pub bow: BowFrictionTable,
    pub reed: ReedPressureCurve,
    pub brass_lip: BrassLipResonator,
}

impl Default for WaveguideExcitationBlocks {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl WaveguideExcitationBlocks {
    /// Create a pre-allocated waveguide engine supporting pitches down to 20 Hz.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let min_len = ((sr / 20.0).ceil() as usize + 16).next_power_of_two();
        Self {
            sample_rate: sr,
            mode: WaveguideExcitationMode::Bow,
            delay_buf: vec![0.0; min_len],
            delay_mask: min_len - 1,
            write_idx: 0,
            freq_smoother: ParameterSmoother::new(sr, 5.0, 220.0),
            feedback_damping: 0.992,
            lp_state: 0.0,
            dc_blocker: DcBlocker::new(sr, 12.0),
            junction: ScatteringJunction::new(-0.98),
            three_port: ThreePortJunction::default(),
            dispersion: DispersionAllpassChain::new(2, 0.15),
            bow: BowFrictionTable::new(),
            reed: ReedPressureCurve::new(),
            brass_lip: BrassLipResonator::new(sr),
        }
    }

    /// Select active excitation mode.
    pub fn set_mode(&mut self, mode: WaveguideExcitationMode) {
        self.mode = mode;
    }

    /// Set fundamental waveguide frequency in Hz (`20.0..=5000.0`).
    pub fn set_frequency(&mut self, freq_hz: f32) {
        let f = sanitize(freq_hz, 220.0, 20.0, (self.sample_rate * 0.4).min(5000.0));
        self.freq_smoother.set_target(f);
        self.brass_lip.set_lip_frequency(f);
    }

    /// Set loop feedback damping (`0.5..=0.999`).
    pub fn set_feedback_damping(&mut self, damping: f32) {
        self.feedback_damping = sanitize(damping, 0.992, 0.5, 0.999);
    }

    /// Clear delay line and all internal filter/resonator states.
    pub fn reset(&mut self) {
        self.delay_buf.fill(0.0);
        self.write_idx = 0;
        self.lp_state = 0.0;
        self.dc_blocker.reset();
        self.dispersion.reset();
        self.brass_lip.reset();
    }

    #[inline(always)]
    fn read_hermite(&self, delay_samples: f32) -> f32 {
        let max_d = (self.delay_buf.len() - 4) as f32;
        let d = delay_samples.clamp(2.0, max_d);
        let int_d = d.floor() as usize;
        let frac = d - int_d as f32;

        let i0 = (self.write_idx + self.delay_buf.len() - int_d + 1) & self.delay_mask;
        let i1 = (self.write_idx + self.delay_buf.len() - int_d) & self.delay_mask;
        let i2 = (self.write_idx + self.delay_buf.len() - int_d - 1) & self.delay_mask;
        let i3 = (self.write_idx + self.delay_buf.len() - int_d - 2) & self.delay_mask;

        HermiteInterpolator::interpolate(
            self.delay_buf[i0],
            self.delay_buf[i1],
            self.delay_buf[i2],
            self.delay_buf[i3],
            frac,
        )
    }

    /// Advance one sample with external input (used in `External` mode or as perturbation).
    #[inline]
    pub fn process_sample_with_input(&mut self, external: f32) -> f32 {
        let ext = sanitize_sample(external);
        let freq = self.freq_smoother.process_sample();
        let delay_samples = (self.sample_rate / freq - 1.0).max(2.0);
        let delayed = self.read_hermite(delay_samples);

        // 1-pole loop damping + allpass dispersion + 2-port scattering
        self.lp_state = flush_denormal(0.65 * delayed + 0.35 * self.lp_state);
        let dispersed = self.dispersion.process_sample(self.lp_state);
        let (scattered, _) = self.junction.process(dispersed, 0.0);
        let wave = scattered * self.feedback_damping;

        let excited = match self.mode {
            WaveguideExcitationMode::Bow => {
                let f = self.bow.evaluate(wave);
                wave + f * 0.08 + ext
            }
            WaveguideExcitationMode::Reed => {
                let dp = ext - wave;
                let r = self.reed.evaluate(dp);
                (wave + r * dp * 0.25).clamp(-1.5, 1.5)
            }
            WaveguideExcitationMode::BrassLip => self.brass_lip.process(wave) + ext,
            WaveguideExcitationMode::External => wave + ext,
        };

        let clamped = excited.clamp(-2.0, 2.0);
        self.delay_buf[self.write_idx] = clamped;
        self.write_idx = (self.write_idx + 1) & self.delay_mask;

        let out = self.dc_blocker.process(clamped);
        if out.is_finite() {
            out
        } else {
            0.0
        }
    }

    /// Advance one sample with zero external input.
    #[inline]
    pub fn next_sample(&mut self) -> f32 {
        self.process_sample_with_input(0.0)
    }
}

impl Processor for WaveguideExcitationBlocks {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process_sample_with_input(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scattering_junctions_conserve_power() {
        let j2 = ScatteringJunction::from_impedances(1.0, 2.5);
        let zl = 1.0f32;
        let zr = 2.5f32;
        let (li, ri) = (0.7, -0.4);
        let (lo, ro) = j2.process(li, ri);
        let p_in = (li * li) / zl + (ri * ri) / zr;
        let p_out = (lo * lo) / zl + (ro * ro) / zr;
        assert!((p_in - p_out).abs() < 1e-5, "2-port power mismatch: {p_in} vs {p_out}");

        let j3 = ThreePortJunction::new(1.0, 2.0, 0.5);
        let (v0, v1, v2) = (0.8, -0.3, 0.5);
        let (o0, o1, o2) = j3.process(v0, v1, v2);
        let p3_in = 1.0 * v0 * v0 + 2.0 * v1 * v1 + 0.5 * v2 * v2;
        let p3_out = 1.0 * o0 * o0 + 2.0 * o1 * o1 + 0.5 * o2 * o2;
        assert!((p3_in - p3_out).abs() < 1e-4, "3-port power mismatch: {p3_in} vs {p3_out}");
    }

    #[test]
    fn dispersion_allpass_conserves_impulse_energy() {
        let mut ap = DispersionAllpassChain::new(8, 0.45);
        let mut energy = 0.0f32;
        for i in 0..512 {
            let y = ap.process_sample(if i == 0 { 1.0 } else { 0.0 });
            energy += y * y;
        }
        assert!((energy - 1.0).abs() < 1e-4, "allpass energy={energy}");
    }

    #[test]
    fn bow_and_reed_tables_behave_smoothly() {
        let mut bow = BowFrictionTable::new();
        bow.set_velocity(0.0);
        bow.set_pressure(1.0);
        let f_pos = bow.evaluate(0.1);
        let f_neg = bow.evaluate(-0.1);
        assert!((f_pos + f_neg).abs() < 1e-4, "bow odd symmetry broken");

        let reed = ReedPressureCurve::new();
        for i in -20..=20 {
            let r = reed.evaluate(i as f32 * 0.1);
            assert!((-1.0..=1.0).contains(&r));
        }
    }

    #[test]
    fn brass_lip_silence_and_bounded_oscillation() {
        let mut lip = BrassLipResonator::new(48_000.0);
        lip.set_mouth_pressure(0.0);
        for _ in 0..128 {
            assert_eq!(lip.process(0.0), 0.0);
        }
        lip.set_mouth_pressure(0.7);
        for _ in 0..1024 {
            let y = lip.process(0.2);
            assert!(y.is_finite() && y.abs() <= 1.5);
        }
    }

    #[test]
    fn composite_waveguide_silence_dc_and_nan_robustness() {
        let mut wg = WaveguideExcitationBlocks::new(48_000.0);
        wg.set_mode(WaveguideExcitationMode::External);
        for _ in 0..256 {
            assert_eq!(wg.process_sample(0.0), 0.0);
        }
        wg.set_frequency(f32::NAN);
        wg.set_feedback_damping(f32::INFINITY);
        for i in 0..1024 {
            let x = if i % 3 == 0 { f32::NAN } else { 0.5 };
            let y = wg.process_sample(x);
            assert!(y.is_finite() && y.abs() < 5.0);
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut wg = WaveguideExcitationBlocks::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let y = wg.process_sample(x);
            assert!(y.is_finite() && y.abs() < 16.0);
        }
    }
}
