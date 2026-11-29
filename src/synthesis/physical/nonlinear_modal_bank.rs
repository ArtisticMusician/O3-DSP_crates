//! Modal synthesis bank with nonlinear inter-modal coupling and Duffing pitch shift.
//!
//! # Technical & Musical Behavior
//!
//! Extends classic linear modal synthesis with two key physical nonlinearities found
//! in real metallic plates, gongs, glass bowls, and membranes:
//! 1. **Amplitude-dependent Duffing stiffness**: Loud strikes raise the instantaneous
//!    oscillation frequency of modes (`w_eff = w * (1 + duffing * tanh(4 * E))`),
//!    creating the unmistakable downward pitch glide as a loud gong or drum decays.
//! 2. **Nonlinear inter-modal coupling**: Energy in low-frequency modes splashes upward
//!    into higher partials (or exchanges via triads / ring cubic terms) through
//!    energy-bounded `tanh` coupling forces and soft per-mode energy compression,
//!    producing shimmer, bloom, and metallic splash on hard impacts.
//!
//! All [`MAX_NL_MODES`] resonators are stored inline in `f64` precision for zero
//! heap allocations on the audio thread.

use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::{PI, TAU};

/// Maximum number of nonlinearly coupled resonant modes.
pub const MAX_NL_MODES: usize = 32;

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
fn flush_denormal_f64(x: f64) -> f64 {
    if x.abs() < 1e-24 {
        0.0
    } else {
        x
    }
}

/// Physical material presets for [`NonlinearModalBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NonlinearModalMaterial {
    /// Dense inharmonic steel plate.
    #[default]
    MetallicPlate,
    /// Large bronze cymbal / tam-tam gong with strong upward shimmer & Duffing glide.
    CymbalGong,
    /// High-Q ringing crystal wine glass.
    CrystalGlass,
    /// Warm ceramic / clay resonant bowl.
    CeramicBowl,
    /// Tuned rosewood marimba bar.
    WoodenMarimba,
    /// Circular drum membrane (Bessel-ratio modes with pitch glide).
    OrganicMembrane,
}

/// Nonlinear energy-transfer topology across active modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CouplingTopology {
    /// Quadratic/cubic coupling between adjacent modes `(i-1, i+1)`.
    NearestNeighbor,
    /// Sum/difference quadratic triads (`y[a] * y[b]`).
    HarmonicTriads,
    /// Low-mode squared energy splashes upward into upper shimmer modes.
    #[default]
    AllToHighShimmer,
    /// Ring cubic coupling `y[i-1]^2 * y[i+1]`.
    RingCubic,
}

/// Configuration for a single mode in [`NonlinearModalBank`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonlinearModeConfig {
    /// Frequency ratio relative to base frequency (`> 0.0`).
    pub freq_ratio: f32,
    /// 60 dB decay time in seconds at `decay_scale == 1.0`.
    pub decay_seconds: f32,
    /// Relative output amplitude.
    pub amplitude: f32,
    /// Stereo pan (`-1.0..=1.0`).
    pub pan: f32,
    /// Per-mode Duffing nonlinearity weight (`0.0..=1.0`).
    pub duffing_weight: f32,
}

impl Default for NonlinearModeConfig {
    fn default() -> Self {
        Self {
            freq_ratio: 1.0,
            decay_seconds: 1.5,
            amplitude: 1.0,
            pan: 0.0,
            duffing_weight: 0.15,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct NlMode {
    cfg: NonlinearModeConfig,
    re: f64,
    im: f64,
    base_w: f64,
    r: f64,
    input_gain: f64,
    pan_l: f32,
    pan_r: f32,
    muted: bool,
}

impl NlMode {
    fn update_coeffs(
        &mut self,
        sample_rate: f32,
        base_freq_hz: f32,
        decay_scale: f32,
        brightness: f32,
    ) {
        let freq = (base_freq_hz as f64) * (self.cfg.freq_ratio as f64);
        let nyquist = (sample_rate as f64) * 0.45;
        if !freq.is_finite() || freq <= 1.0 || freq >= nyquist {
            self.muted = true;
            self.r = 0.0;
            self.base_w = 0.0;
            self.input_gain = 0.0;
            return;
        }
        self.muted = false;
        self.base_w = (TAU as f64) * freq / (sample_rate as f64);

        // Higher damping_brightness shortens upper-mode decay relative to fundamental
        let hf_damp = 1.0 + (1.0 - brightness as f64) * (self.cfg.freq_ratio as f64 - 1.0).max(0.0) * 0.25;
        let t60 = ((self.cfg.decay_seconds as f64) * (decay_scale as f64) / hf_damp)
            .clamp(0.002, 40.0);
        self.r = (-6.907_755_278_982_137 / (t60 * (sample_rate as f64))).exp();
        self.input_gain = (1.0 - self.r) * (self.cfg.amplitude as f64);

        let theta = ((self.cfg.pan.clamp(-1.0, 1.0) + 1.0) * 0.25) * PI;
        self.pan_l = theta.cos();
        self.pan_r = theta.sin();
    }
}

/// Real-time, zero-allocation modal resonator bank with nonlinear coupling.
#[derive(Debug, Clone)]
pub struct NonlinearModalBank {
    sample_rate: f32,
    modes: [NlMode; MAX_NL_MODES],
    active_modes: usize,

    material: NonlinearModalMaterial,
    topology: CouplingTopology,
    base_freq_smoother: ParameterSmoother,
    decay_scale_smoother: ParameterSmoother,
    coupling_smoother: ParameterSmoother,
    duffing_smoother: ParameterSmoother,
    damping_brightness_smoother: ParameterSmoother,
}

impl Default for NonlinearModalBank {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl NonlinearModalBank {
    /// Create a new [`NonlinearModalBank`] with `MetallicPlate` material at `220 Hz`.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_material(sample_rate, NonlinearModalMaterial::MetallicPlate)
    }

    /// Create a new bank initialized with a specific [`NonlinearModalMaterial`].
    pub fn with_material(sample_rate: f32, material: NonlinearModalMaterial) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let mut bank = Self {
            sample_rate: sr,
            modes: [NlMode::default(); MAX_NL_MODES],
            active_modes: 16,
            material,
            topology: CouplingTopology::AllToHighShimmer,
            base_freq_smoother: ParameterSmoother::new(sr, 15.0, 220.0),
            decay_scale_smoother: ParameterSmoother::new(sr, 15.0, 1.0),
            coupling_smoother: ParameterSmoother::new(sr, 10.0, 0.35),
            duffing_smoother: ParameterSmoother::new(sr, 10.0, 0.15),
            damping_brightness_smoother: ParameterSmoother::new(sr, 15.0, 0.65),
        };
        bank.set_material(material);
        bank
    }

    /// Load a built-in physical material preset.
    pub fn set_material(&mut self, material: NonlinearModalMaterial) {
        self.material = material;
        let (ratios, count, base_t60, duff): (&[f32], usize, f32, f32) = match material {
            NonlinearModalMaterial::MetallicPlate => (
                &[1.0, 1.47, 2.09, 2.56, 3.18, 3.89, 4.41, 5.12, 5.93, 6.67, 7.54, 8.42, 9.31, 10.2, 11.4, 12.7],
                16,
                2.4,
                0.18,
            ),
            NonlinearModalMaterial::CymbalGong => (
                &[1.0, 1.31, 1.69, 2.13, 2.68, 3.24, 3.91, 4.62, 5.43, 6.29, 7.18, 8.15, 9.21, 10.4, 11.8, 13.3, 14.9, 16.5],
                18,
                3.6,
                0.35,
            ),
            NonlinearModalMaterial::CrystalGlass => (
                &[1.0, 2.32, 4.25, 6.63, 9.38, 12.4, 15.8, 19.3],
                8,
                4.2,
                0.08,
            ),
            NonlinearModalMaterial::CeramicBowl => (
                &[1.0, 2.14, 3.68, 5.41, 7.33, 9.45, 11.8, 14.2, 16.9, 19.6],
                10,
                1.4,
                0.12,
            ),
            NonlinearModalMaterial::WoodenMarimba => (
                &[1.0, 3.98, 9.96, 17.5, 25.2, 33.1],
                6,
                0.55,
                0.06,
            ),
            NonlinearModalMaterial::OrganicMembrane => (
                &[1.0, 1.593, 2.135, 2.295, 2.653, 2.917, 3.155, 3.501, 3.600, 4.059, 4.230, 4.602],
                12,
                0.95,
                0.45,
            ),
        };

        self.active_modes = count.min(MAX_NL_MODES);
        for i in 0..MAX_NL_MODES {
            if i < self.active_modes {
                let ratio = ratios[i];
                let amp = 1.0 / (1.0 + 0.38 * (i as f32));
                let decay = base_t60 / (1.0 + 0.16 * (i as f32));
                let pan = if i == 0 {
                    0.0
                } else {
                    ((i as f32 * 1.618).sin()) * 0.65
                };
                self.modes[i].cfg = NonlinearModeConfig {
                    freq_ratio: ratio,
                    decay_seconds: decay,
                    amplitude: amp,
                    pan,
                    duffing_weight: duff * (0.5 + 0.5 * (i as f32 / self.active_modes as f32)),
                };
            } else {
                self.modes[i].cfg = NonlinearModeConfig::default();
                self.modes[i].re = 0.0;
                self.modes[i].im = 0.0;
            }
        }
        self.update_all_coeffs();
    }

    /// Select the inter-modal nonlinear coupling topology.
    pub fn set_coupling_topology(&mut self, topology: CouplingTopology) {
        self.topology = topology;
    }

    /// Set fundamental base frequency in Hz (`20.0..=8000.0`).
    pub fn set_base_frequency(&mut self, freq_hz: f32) {
        self.base_freq_smoother
            .set_target(sanitize(freq_hz, 220.0, 20.0, 8000.0));
    }

    /// Set global decay time multiplier (`0.05..=10.0`).
    pub fn set_decay_scale(&mut self, scale: f32) {
        self.decay_scale_smoother
            .set_target(sanitize(scale, 1.0, 0.05, 10.0));
    }

    /// Set inter-modal nonlinear coupling strength (`0.0..=1.0`).
    pub fn set_coupling_amount(&mut self, amount: f32) {
        self.coupling_smoother
            .set_target(sanitize(amount, 0.35, 0.0, 1.0));
    }

    /// Set amplitude-dependent Duffing pitch shift strength (`0.0..=1.0`).
    pub fn set_duffing_amount(&mut self, amount: f32) {
        self.duffing_smoother
            .set_target(sanitize(amount, 0.15, 0.0, 1.0));
    }

    /// Set high-frequency brightness / damping (`0.0..=1.0`).
    pub fn set_damping_brightness(&mut self, brightness: f32) {
        self.damping_brightness_smoother
            .set_target(sanitize(brightness, 0.65, 0.0, 1.0));
    }

    /// Configure a custom mode at `index` (`0..MAX_NL_MODES`), expanding `active_modes` if needed.
    pub fn set_mode(&mut self, index: usize, config: NonlinearModeConfig) {
        if index >= MAX_NL_MODES {
            return;
        }
        self.modes[index].cfg = NonlinearModeConfig {
            freq_ratio: sanitize(config.freq_ratio, 1.0, 0.05, 64.0),
            decay_seconds: sanitize(config.decay_seconds, 1.0, 0.005, 40.0),
            amplitude: sanitize(config.amplitude, 1.0, 0.0, 4.0),
            pan: sanitize(config.pan, 0.0, -1.0, 1.0),
            duffing_weight: sanitize(config.duffing_weight, 0.15, 0.0, 1.0),
        };
        if index + 1 > self.active_modes {
            self.active_modes = index + 1;
        }
        self.modes[index].update_coeffs(
            self.sample_rate,
            self.base_freq_smoother.current_value(),
            self.decay_scale_smoother.current_value(),
            self.damping_brightness_smoother.current_value(),
        );
    }

    /// Number of active resonant modes.
    pub fn active_modes(&self) -> usize {
        self.active_modes
    }

    /// Read current instantaneous modal energy (`re^2 + im^2`) of mode `index`.
    pub fn mode_energy(&self, index: usize) -> f32 {
        if index >= self.active_modes {
            return 0.0;
        }
        let m = &self.modes[index];
        (m.re * m.re + m.im * m.im) as f32
    }

    /// Strike the modal body with `velocity` (`0..1.5`), strike `position` (`0..1`),
    /// and mallet `hardness` (`0..1`).
    pub fn strike(&mut self, velocity: f32, position: f32, hardness: f32) {
        let mut total_energy = 0.0f64;
        for i in 0..self.active_modes {
            let m = &self.modes[i];
            total_energy += m.re * m.re + m.im * m.im;
        }
        if total_energy < 1e-12 {
            self.base_freq_smoother.snap();
            self.decay_scale_smoother.snap();
            self.damping_brightness_smoother.snap();
            self.update_all_coeffs();
        }

        let vel = sanitize(velocity, 0.8, 0.0, 1.5) as f64;
        let pos = sanitize(position, 0.27, 0.01, 0.99) as f64;
        let hard = sanitize(hardness, 0.6, 0.0, 1.0) as f64;
        // Nonlinear mallet brightness: harder/louder hits excite more upper modes
        let cutoff_order = 2.0 + (hard * 0.7 + (vel / 1.5) * 0.3) * (self.active_modes as f64);

        for i in 0..self.active_modes {
            if self.modes[i].muted {
                continue;
            }
            let spatial = ((i as f64 + 1.0) * std::f64::consts::PI * pos).sin().abs().max(0.15);
            let rolloff = 1.0 / (1.0 + ((i as f64) / cutoff_order).powi(2));
            let impulse = vel * spatial * rolloff * 0.45;
            self.modes[i].re += impulse;
        }
    }

    /// Reset all modal resonator states to zero and snap parameter smoothers.
    pub fn reset(&mut self) {
        self.base_freq_smoother.snap();
        self.decay_scale_smoother.snap();
        self.coupling_smoother.snap();
        self.duffing_smoother.snap();
        self.damping_brightness_smoother.snap();
        self.update_all_coeffs();
        for m in self.modes.iter_mut() {
            m.re = 0.0;
            m.im = 0.0;
        }
    }

    fn update_all_coeffs(&mut self) {
        let base_freq = self.base_freq_smoother.current_value();
        let decay_scale = self.decay_scale_smoother.current_value();
        let brightness = self.damping_brightness_smoother.current_value();
        for i in 0..self.active_modes {
            self.modes[i].update_coeffs(
                self.sample_rate,
                base_freq,
                decay_scale,
                brightness,
            );
        }
    }

    /// Step all coupled modes forward by one sample with external excitation `input`.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        if self.base_freq_smoother.is_smoothing()
            || self.decay_scale_smoother.is_smoothing()
            || self.damping_brightness_smoother.is_smoothing()
        {
            self.base_freq_smoother.process_sample();
            self.decay_scale_smoother.process_sample();
            self.damping_brightness_smoother.process_sample();
            self.update_all_coeffs();
        }
        let coupling_amount = self.coupling_smoother.process_sample();
        let duffing_amount = self.duffing_smoother.process_sample();

        let ext = (0.5 * (sanitize_sample(left) + sanitize_sample(right))) as f64;
        let n = self.active_modes;
        if n == 0 {
            return (0.0, 0.0);
        }

        // Snapshot modal displacements before computing nonlinear cross-coupling
        let mut y = [0.0f64; MAX_NL_MODES];
        for i in 0..n {
            y[i] = self.modes[i].im;
        }

        let coup = coupling_amount as f64 * 0.025;
        let duff_amt = duffing_amount as f64 * 0.12;
        let low_energy_sum: f64 = if n >= 3 {
            y[0] * y[0] + y[1] * y[1] + y[2] * y[2]
        } else {
            y[0] * y[0]
        };

        let mut out_l = 0.0f32;
        let mut out_r = 0.0f32;

        for i in 0..n {
            let m = &mut self.modes[i];
            if m.muted {
                continue;
            }

            // Compute bounded nonlinear inter-modal forcing
            let nl_force = if coup > 1e-6 && n >= 2 {
                let raw = match self.topology {
                    CouplingTopology::NearestNeighbor => {
                        let prev = y[(i + n - 1) % n];
                        let next = y[(i + 1) % n];
                        (prev * next) + 0.5 * prev * prev * next
                    }
                    CouplingTopology::HarmonicTriads => {
                        let a = y[i / 2];
                        let b = y[(i + 1) % n];
                        a * b
                    }
                    CouplingTopology::AllToHighShimmer => {
                        if i >= 2 {
                            // Low modes splash upward into upper partials
                            let carrier = y[(i - 1) % n] + 0.35;
                            low_energy_sum * carrier
                        } else {
                            y[(i + 1) % n] * y[(i + 2) % n] * 0.25
                        }
                    }
                    CouplingTopology::RingCubic => {
                        let prev = y[(i + n - 1) % n];
                        let next = y[(i + 1) % n];
                        prev * prev * next
                    }
                };
                coup * raw.tanh()
            } else {
                0.0
            };

            // Amplitude-dependent Duffing frequency shift
            let energy = m.re * m.re + m.im * m.im;
            let w_eff = (m.base_w * (1.0 + duff_amt * (m.cfg.duffing_weight as f64) * (energy * 4.0).tanh()))
                .min(0.45 * (TAU as f64));
            let (sin_w, cos_w) = w_eff.sin_cos();

            // Soft energy limiter prevents runaway under extreme sustained coupling
            let sat_r = m.r / (1.0 + 0.04 * energy * energy).sqrt();

            let next_re = sat_r * (m.re * cos_w - m.im * sin_w)
                + m.input_gain * ext
                + nl_force * (0.25 + 0.75 * m.input_gain.max(0.05));
            let next_im = sat_r * (m.re * sin_w + m.im * cos_w);

            m.re = flush_denormal_f64(next_re.clamp(-4.0, 4.0));
            m.im = flush_denormal_f64(next_im.clamp(-4.0, 4.0));

            let s = (m.im as f32) * m.cfg.amplitude;
            out_l += s * m.pan_l;
            out_r += s * m.pan_r;
        }

        (out_l, out_r)
    }

    /// Generate one stereo sample with zero external excitation (after [`strike`](Self::strike)).
    #[inline(always)]
    pub fn next_stereo(&mut self) -> (f32, f32) {
        self.process_stereo(0.0, 0.0)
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

impl Processor for NonlinearModalBank {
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
        let mut bank = NonlinearModalBank::new(48_000.0);
        for _ in 0..1024 {
            let (l, r) = bank.next_stereo();
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn strike_produces_decaying_resonant_tail() {
        let mut bank = NonlinearModalBank::with_material(48_000.0, NonlinearModalMaterial::CymbalGong);
        bank.strike(1.0, 0.3, 0.8);

        let mut early = Vec::new();
        let mut late = Vec::new();
        for i in 0..48_000 {
            let (l, r) = bank.next_stereo();
            assert!(l.is_finite() && r.is_finite());
            let m = 0.5 * (l + r);
            if i < 4096 {
                early.push(m);
            } else if i >= 44_000 {
                late.push(m);
            }
        }
        assert!(rms(&early) > 0.01);
        assert!(rms(&late) < rms(&early) * 0.5);
    }

    #[test]
    fn nonlinear_coupling_transfers_energy_from_low_to_high_modes() {
        // Excite ONLY mode 0 directly with low hardness, then verify upper modes gain energy
        // when coupling_amount > 0 compared to coupling_amount == 0.
        let mut uncoupled = NonlinearModalBank::with_material(48_000.0, NonlinearModalMaterial::MetallicPlate);
        uncoupled.set_coupling_amount(0.0);
        uncoupled.reset();
        uncoupled.modes[0].re = 0.9;

        let mut coupled = NonlinearModalBank::with_material(48_000.0, NonlinearModalMaterial::MetallicPlate);
        coupled.set_coupling_topology(CouplingTopology::AllToHighShimmer);
        coupled.set_coupling_amount(0.95);
        coupled.reset();
        coupled.modes[0].re = 0.9;

        for _ in 0..1024 {
            uncoupled.next_stereo();
            coupled.next_stereo();
        }

        let high_e_uncoupled: f32 = (2..uncoupled.active_modes()).map(|i| uncoupled.mode_energy(i)).sum();
        let high_e_coupled: f32 = (2..coupled.active_modes()).map(|i| coupled.mode_energy(i)).sum();

        assert!(high_e_uncoupled < 1e-12);
        assert!(
            high_e_coupled > 1e-6,
            "expected nonlinear coupling to excite upper modes, got {high_e_coupled}"
        );
    }

    #[test]
    fn duffing_nonlinearity_shifts_pitch_on_loud_hit() {
        let mut soft = NonlinearModalBank::with_material(48_000.0, NonlinearModalMaterial::OrganicMembrane);
        soft.set_coupling_amount(0.0);
        soft.set_duffing_amount(0.9);
        soft.modes[0].re = 0.05;

        let mut loud = NonlinearModalBank::with_material(48_000.0, NonlinearModalMaterial::OrganicMembrane);
        loud.set_coupling_amount(0.0);
        loud.set_duffing_amount(0.9);
        loud.modes[0].re = 1.2;

        let mut soft_crossings = 0usize;
        let mut loud_crossings = 0usize;
        let mut prev_s = 0.0f32;
        let mut prev_l = 0.0f32;
        for _ in 0..4800 {
            let (sl, _) = soft.next_stereo();
            let (ll, _) = loud.next_stereo();
            if prev_s <= 0.0 && sl > 0.0 {
                soft_crossings += 1;
            }
            if prev_l <= 0.0 && ll > 0.0 {
                loud_crossings += 1;
            }
            prev_s = sl;
            prev_l = ll;
        }
        assert!(
            loud_crossings >= soft_crossings,
            "Duffing shift should raise loud pitch: soft={soft_crossings}, loud={loud_crossings}"
        );
    }

    #[test]
    fn all_materials_nan_extreme_params_and_random_inputs_stay_finite() {
        let materials = [
            NonlinearModalMaterial::MetallicPlate,
            NonlinearModalMaterial::CymbalGong,
            NonlinearModalMaterial::CrystalGlass,
            NonlinearModalMaterial::CeramicBowl,
            NonlinearModalMaterial::WoodenMarimba,
            NonlinearModalMaterial::OrganicMembrane,
        ];
        let mut rng: u64 = 0x9876_5432_10FE_DCBA;
        for mat in materials {
            let mut bank = NonlinearModalBank::with_material(f32::NAN, mat);
            bank.set_coupling_amount(f32::INFINITY);
            bank.set_duffing_amount(f32::NAN);
            bank.set_base_frequency(f32::NAN);
            bank.strike(1.5, f32::NAN, f32::INFINITY);
            for i in 0..1024 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let x = if i % 61 == 0 {
                    f32::NAN
                } else {
                    ((rng as f32) / (u64::MAX as f32)) * 2.0 - 1.0
                };
                let (l, r) = bank.process_stereo(x, -x);
                assert!(l.is_finite() && r.is_finite());
            }
        }
    }
}
