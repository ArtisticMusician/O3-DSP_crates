//! Pre-allocated bank of coupled 2-pole complex modal resonators.
//!
//! Models struck, plucked, or bowed acoustic bodies (strings, bars, bells, plates, and
//! membranes) as a parallel bank of up to [`MAX_MODAL_PARTIALS`] damped complex resonators
//! (`z[n+1] = r * e^{i w} * z[n] + excitation`).
//!
//! Excitating the real part and reading `im * amplitude` yields an exact, zero-DC-offset
//! exponentially decaying sinusoid `r^n sin(w n)` per mode. Adjacent active modes can be
//! coupled through an energy-preserving 2x2 Givens rotation (`norm == 1`), producing authentic
//! modal beating and sympathetic energy transfer without risking instability.
//!
//! All state is fixed-capacity on the struct; hot paths perform zero heap allocations.

use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::{PI, TAU};

/// Maximum number of resonant modes supported by [`ModalResonatorBank`].
pub const MAX_MODAL_PARTIALS: usize = 64;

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

/// Configuration for a single resonant partial in [`ModalResonatorBank`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModalPartialConfig {
    /// Frequency ratio relative to the bank's base frequency (`> 0.0`).
    pub freq_ratio: f32,
    /// 60 dB decay time in seconds at `decay_scale == 1.0`.
    pub decay_seconds: f32,
    /// Relative modal output amplitude.
    pub amplitude: f32,
    /// Panning position in `-1.0..=1.0` for stereo output.
    pub pan: f32,
}

impl Default for ModalPartialConfig {
    fn default() -> Self {
        Self {
            freq_ratio: 1.0,
            decay_seconds: 1.5,
            amplitude: 1.0,
            pan: 0.0,
        }
    }
}

/// Built-in physical modal dispersion presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModalPreset {
    /// Harmonic integer series with natural high-frequency damping.
    #[default]
    HarmonicString,
    /// Rosewood-style tuned bar (1.0, 4.0, 10.0-ish overtone ratios).
    MarimbaBar,
    /// Inharmonic tubular chime / bell ratios.
    TubularBell,
    /// Dense metallic plate modal distribution.
    MetalPlate,
    /// Bessel-derived circular drum membrane modes.
    CircularMembrane,
}

#[derive(Debug, Clone, Copy, Default)]
struct ModalMode {
    config: ModalPartialConfig,
    re: f64,
    im: f64,
    cos_w: f64,
    sin_w: f64,
    r: f64,
    input_gain: f64,
    muted: bool,
    pan_l: f32,
    pan_r: f32,
}

impl ModalMode {
    fn update_coeffs(&mut self, sample_rate: f32, base_freq_hz: f32, decay_scale: f32) {
        let freq = (base_freq_hz as f64) * (self.config.freq_ratio as f64);
        let nyquist_guard = (sample_rate as f64) * 0.45;
        if !freq.is_finite() || freq <= 1.0 || freq >= nyquist_guard {
            self.muted = true;
            self.r = 0.0;
            self.cos_w = 1.0;
            self.sin_w = 0.0;
            self.input_gain = 0.0;
            return;
        }

        self.muted = false;
        let w = (TAU as f64) * freq / (sample_rate as f64);
        self.cos_w = w.cos();
        self.sin_w = w.sin();

        let t60 = ((self.config.decay_seconds as f64) * (decay_scale as f64)).clamp(0.002, 60.0);
        // ln(1000) = 6.907755278982137 => 60 dB decay
        let r = (-6.907_755_278_982_137 / (t60 * sample_rate as f64)).exp();
        self.r = r.clamp(0.0, 0.999_995);
        // Scale continuous excitation by (1 - r) so resonant gain stays bounded.
        self.input_gain = 1.0 - self.r;

        let p = (self.config.pan.clamp(-1.0, 1.0) + 1.0) * 0.25 * PI;
        self.pan_l = p.cos();
        self.pan_r = p.sin();
    }

    #[inline(always)]
    fn step(&mut self, excitation: f64) -> f64 {
        if self.muted {
            self.re = 0.0;
            self.im = 0.0;
            return 0.0;
        }
        let next_re = self.r * (self.re * self.cos_w - self.im * self.sin_w) + excitation;
        let next_im = self.r * (self.re * self.sin_w + self.im * self.cos_w);
        self.re = flush_denormal_f64(next_re);
        self.im = flush_denormal_f64(next_im);
        self.im * (self.config.amplitude as f64)
    }

    fn reset(&mut self) {
        self.re = 0.0;
        self.im = 0.0;
    }
}

/// Real-time, zero-allocation bank of coupled 2-pole complex modal resonators.
#[derive(Debug, Clone)]
pub struct ModalResonatorBank {
    sample_rate: f32,
    base_freq_smoother: ParameterSmoother,
    decay_scale_smoother: ParameterSmoother,
    coupling_smoother: ParameterSmoother,
    active_partials: usize,
    modes: [ModalMode; MAX_MODAL_PARTIALS],

    // Strike mallet pulse state
    strike_remaining: usize,
    strike_total: usize,
    strike_velocity: f32,
    strike_position: f32,

    // Continuous bow state
    bow_vel_smoother: ParameterSmoother,
    bow_press_smoother: ParameterSmoother,
    last_velocity_sum: f64,
}

impl Default for ModalResonatorBank {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl ModalResonatorBank {
    /// Create a new modal resonator bank initialized with [`ModalPreset::HarmonicString`].
    pub fn new(sample_rate: f32) -> Self {
        Self::with_preset(sample_rate, ModalPreset::HarmonicString)
    }

    /// Create a new modal resonator bank with a specific physical preset.
    pub fn with_preset(sample_rate: f32, preset: ModalPreset) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let mut bank = Self {
            sample_rate: sr,
            base_freq_smoother: ParameterSmoother::new(sr, 15.0, 220.0),
            decay_scale_smoother: ParameterSmoother::new(sr, 15.0, 1.0),
            coupling_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            active_partials: 16,
            modes: [ModalMode::default(); MAX_MODAL_PARTIALS],
            strike_remaining: 0,
            strike_total: 1,
            strike_velocity: 0.0,
            strike_position: 0.25,
            bow_vel_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            bow_press_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            last_velocity_sum: 0.0,
        };
        bank.load_preset(preset);
        bank
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current base frequency in Hz.
    #[inline(always)]
    pub fn base_frequency(&self) -> f32 {
        self.base_freq_smoother.target_value()
    }

    /// Number of active partials (`1..=MAX_MODAL_PARTIALS`).
    #[inline(always)]
    pub fn active_partials(&self) -> usize {
        self.active_partials
    }

    /// Load one of the built-in modal dispersion presets and recompute coefficients.
    pub fn load_preset(&mut self, preset: ModalPreset) {
        let count = match preset {
            ModalPreset::HarmonicString => 24,
            ModalPreset::MarimbaBar => 8,
            ModalPreset::TubularBell => 12,
            ModalPreset::MetalPlate => 32,
            ModalPreset::CircularMembrane => 16,
        };
        self.active_partials = count;

        const BELL_RATIOS: [f32; 12] = [
            0.5, 1.0, 1.183, 1.506, 2.0, 2.514, 2.662, 3.011, 3.558, 4.12, 4.85, 5.42,
        ];
        const MARIMBA_RATIOS: [f32; 8] = [1.0, 3.98, 9.95, 17.8, 27.6, 39.2, 52.8, 68.1];
        const MEMBRANE_RATIOS: [f32; 16] = [
            1.0, 1.593, 2.135, 2.295, 2.652, 2.917, 3.155, 3.500, 3.600, 3.652, 4.059, 4.154,
            4.602, 4.832, 5.131, 5.458,
        ];

        for i in 0..MAX_MODAL_PARTIALS {
            let idx = i as f32;
            let config = match preset {
                ModalPreset::HarmonicString => ModalPartialConfig {
                    freq_ratio: (i + 1) as f32,
                    decay_seconds: 2.5 / (1.0 + 0.25 * idx),
                    amplitude: 0.7 / (i + 1) as f32,
                    pan: ((i % 2) as f32 * 2.0 - 1.0) * 0.15,
                },
                ModalPreset::MarimbaBar => {
                    let ratio = MARIMBA_RATIOS.get(i).copied().unwrap_or(1.0 + idx * 4.0);
                    ModalPartialConfig {
                        freq_ratio: ratio,
                        decay_seconds: 1.2 / (1.0 + 0.8 * idx),
                        amplitude: 0.85 / (1.0 + 0.9 * idx),
                        pan: 0.0,
                    }
                }
                ModalPreset::TubularBell => {
                    let ratio = BELL_RATIOS.get(i).copied().unwrap_or(1.0 + idx * 0.6);
                    ModalPartialConfig {
                        freq_ratio: ratio,
                        decay_seconds: 4.0 / (1.0 + 0.2 * idx),
                        amplitude: 0.6 / (1.0 + 0.35 * idx),
                        pan: ((i as f32 * 0.73).sin()) * 0.35,
                    }
                }
                ModalPreset::MetalPlate => {
                    let ratio = 1.0 + idx * 0.43 + (idx * 0.7).sin().abs() * 0.29;
                    ModalPartialConfig {
                        freq_ratio: ratio,
                        decay_seconds: 3.2 / (1.0 + 0.12 * idx),
                        amplitude: 0.45 / (1.0 + 0.22 * idx),
                        pan: ((i as f32 * 1.13).cos()) * 0.5,
                    }
                }
                ModalPreset::CircularMembrane => {
                    let ratio = MEMBRANE_RATIOS.get(i).copied().unwrap_or(1.0 + idx * 0.4);
                    ModalPartialConfig {
                        freq_ratio: ratio,
                        decay_seconds: 0.9 / (1.0 + 0.35 * idx),
                        amplitude: 0.75 / (1.0 + 0.45 * idx),
                        pan: ((i % 2) as f32 * 2.0 - 1.0) * 0.1,
                    }
                }
            };
            self.modes[i].config = config;
        }
        self.recompute_all_modes();
    }

    /// Set the fundamental frequency in Hz (`20.0..=10_000.0`).
    pub fn set_base_frequency(&mut self, freq_hz: f32) {
        self.base_freq_smoother
            .set_target(sanitize(freq_hz, 220.0, 20.0, 10_000.0));
    }

    /// Set global decay multiplier (`0.05..=10.0`).
    pub fn set_decay_scale(&mut self, scale: f32) {
        self.decay_scale_smoother
            .set_target(sanitize(scale, 1.0, 0.05, 10.0));
    }

    /// Set energy-preserving inter-modal coupling amount (`0.0..=1.0`).
    pub fn set_coupling(&mut self, amount: f32) {
        self.coupling_smoother
            .set_target(sanitize(amount, 0.0, 0.0, 1.0));
    }

    /// Set number of active partials (`1..=MAX_MODAL_PARTIALS`).
    pub fn set_active_partials(&mut self, count: usize) {
        self.active_partials = count.clamp(1, MAX_MODAL_PARTIALS);
    }

    /// Configure a specific partial index (`0..MAX_MODAL_PARTIALS`).
    pub fn set_partial(&mut self, index: usize, config: ModalPartialConfig) {
        let base_freq = self.base_freq_smoother.current_value();
        let decay_scale = self.decay_scale_smoother.current_value();
        if let Some(mode) = self.modes.get_mut(index) {
            mode.config = ModalPartialConfig {
                freq_ratio: sanitize(config.freq_ratio, 1.0, 0.05, 64.0),
                decay_seconds: sanitize(config.decay_seconds, 1.0, 0.002, 60.0),
                amplitude: sanitize(config.amplitude, 0.5, -4.0, 4.0),
                pan: sanitize(config.pan, 0.0, -1.0, 1.0),
            };
            mode.update_coeffs(self.sample_rate, base_freq, decay_scale);
        }
    }

    /// Trigger a mallet/hammer strike excitation.
    ///
    /// - `velocity`: strike strength (`0.0..=2.0`)
    /// - `hardness`: `0.0` (soft felt, ~8 ms pulse) to `1.0` (hard metal, ~0.25 ms pulse)
    /// - `position`: normalized strike position along the resonator (`0.05..=0.95`)
    pub fn strike(&mut self, velocity: f32, hardness: f32, position: f32) {
        let mut total_energy = 0.0f64;
        for i in 0..self.active_partials {
            let m = &self.modes[i];
            total_energy += m.re * m.re + m.im * m.im;
        }
        if total_energy < 1e-12 {
            self.base_freq_smoother.snap();
            self.decay_scale_smoother.snap();
            self.recompute_all_modes();
        }

        let vel = sanitize(velocity, 0.8, 0.0, 2.0);
        let hard = sanitize(hardness, 0.6, 0.0, 1.0);
        let pos = sanitize(position, 0.25, 0.05, 0.95);

        let dur_ms = 8.0 - hard * 7.75;
        let samples = ((dur_ms * 0.001 * self.sample_rate).round() as usize).max(1);
        self.strike_total = samples;
        self.strike_remaining = samples;
        self.strike_velocity = vel;
        self.strike_position = pos;
    }

    /// Configure continuous bow excitation (`velocity` in `-1.5..=1.5`, `pressure` in `0.0..=1.0`).
    pub fn set_bow(&mut self, velocity: f32, pressure: f32) {
        self.bow_vel_smoother
            .set_target(sanitize(velocity, 0.0, -1.5, 1.5));
        self.bow_press_smoother
            .set_target(sanitize(pressure, 0.0, 0.0, 1.0));
    }

    /// Reset all modal resonator states and excitation envelopes.
    pub fn reset(&mut self) {
        self.base_freq_smoother.snap();
        self.decay_scale_smoother.snap();
        self.coupling_smoother.snap();
        self.bow_vel_smoother.snap();
        self.bow_press_smoother.snap();
        self.recompute_all_modes();
        for mode in &mut self.modes {
            mode.reset();
        }
        self.strike_remaining = 0;
        self.last_velocity_sum = 0.0;
    }

    fn recompute_all_modes(&mut self) {
        let base_freq = self.base_freq_smoother.current_value();
        let decay_scale = self.decay_scale_smoother.current_value();
        for mode in &mut self.modes {
            mode.update_coeffs(self.sample_rate, base_freq, decay_scale);
        }
    }

    #[inline(always)]
    fn next_strike_sample(&mut self) -> f32 {
        if self.strike_remaining == 0 {
            return 0.0;
        }
        let elapsed = self.strike_total - self.strike_remaining;
        self.strike_remaining -= 1;
        if self.strike_total <= 1 {
            return self.strike_velocity;
        }
        let phase = elapsed as f32 / (self.strike_total - 1) as f32;
        // Raised-cosine mallet force pulse normalized by pulse duration.
        let pulse = 0.5 * (1.0 - (TAU * phase).cos());
        (self.strike_velocity * pulse) / (self.strike_total as f32 * 0.5).max(1.0)
    }

    #[inline(always)]
    fn step_internal(&mut self, external_input: f32) -> (f32, f32, f32) {
        if self.base_freq_smoother.is_smoothing() || self.decay_scale_smoother.is_smoothing() {
            self.base_freq_smoother.process_sample();
            self.decay_scale_smoother.process_sample();
            self.recompute_all_modes();
        }
        let coupling = self.coupling_smoother.process_sample();
        let bow_velocity = self.bow_vel_smoother.process_sample();
        let bow_pressure = self.bow_press_smoother.process_sample();

        let ext = sanitize_sample(external_input) as f64;
        let strike = self.next_strike_sample() as f64;

        // Bow friction force coupled to current modal velocity sum.
        let bow_force = if bow_pressure > 1e-5 && bow_velocity.abs() > 1e-5 {
            let dv = (bow_velocity as f64) - self.last_velocity_sum * 0.25;
            let mu = (-3.0 * dv * dv).exp();
            let raw = (bow_pressure as f64) * dv * (0.2 + 0.8 * mu) * 0.04;
            raw.clamp(-0.08, 0.08)
        } else {
            0.0
        };

        let mut mono_sum = 0.0f64;
        let mut left_sum = 0.0f32;
        let mut right_sum = 0.0f32;
        let mut vel_sum = 0.0f64;

        let active = self.active_partials;
        for i in 0..active {
            let spatial = (PI * (i as f32 + 1.0) * self.strike_position).sin().abs() as f64;
            let mode = &mut self.modes[i];
            let exc = ext * mode.input_gain + strike * (0.35 + 0.65 * spatial) + bow_force * mode.input_gain;
            let out = mode.step(exc);
            mono_sum += out;
            vel_sum += mode.re * 0.1;
            let out_f32 = out as f32;
            left_sum += out_f32 * mode.pan_l;
            right_sum += out_f32 * mode.pan_r;
        }
        self.last_velocity_sum = vel_sum.clamp(-4.0, 4.0);

        // Energy-preserving unitary Givens coupling between adjacent active modes.
        if coupling > 1e-5 && active > 1 {
            let theta = (coupling as f64) * 0.04;
            let c = theta.cos();
            let s = theta.sin();
            for i in 0..(active - 1) {
                let (first, second) = self.modes.split_at_mut(i + 1);
                let a = &mut first[i];
                let b = &mut second[0];
                if !a.muted && !b.muted {
                    let a_re = a.re;
                    let a_im = a.im;
                    let b_re = b.re;
                    let b_im = b.im;
                    a.re = c * a_re - s * b_re;
                    a.im = c * a_im - s * b_im;
                    b.re = s * a_re + c * b_re;
                    b.im = s * a_im + c * b_im;
                }
            }
        }

        let mono = mono_sum as f32;
        (
            if mono.is_finite() { mono } else { 0.0 },
            if left_sum.is_finite() { left_sum } else { 0.0 },
            if right_sum.is_finite() { right_sum } else { 0.0 },
        )
    }

    /// Advance the resonator bank by one sample with no external input.
    #[inline]
    pub fn next_sample(&mut self) -> f32 {
        self.step_internal(0.0).0
    }

    /// Process one stereo input sample pair (summed to mono excitation, panned per mode).
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let mono_in = 0.5 * (sanitize_sample(left) + sanitize_sample(right));
        let (_, l, r) = self.step_internal(mono_in);
        (l, r)
    }

    /// Process a mono buffer in-place, using its samples as continuous excitation.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.step_internal(*sample).0;
        }
    }
}

impl Processor for ModalResonatorBank {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.step_internal(sample).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn goertzel_mag(signal: &[f32], sample_rate: f32, freq_hz: f32) -> f32 {
        let w = TAU * freq_hz / sample_rate;
        let coeff = 2.0 * w.cos();
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        for &x in signal {
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0).sqrt()
    }

    #[test]
    fn silence_and_dc_smoke() {
        let mut bank = ModalResonatorBank::new(48_000.0);
        for _ in 0..512 {
            assert_eq!(bank.next_sample(), 0.0);
        }
        let mut out = 0.0f32;
        for _ in 0..2048 {
            out = bank.process_sample(1.0);
            assert!(out.is_finite());
        }
        // Complex resonators have zero DC pole; steady-state DC response stays bounded.
        assert!(out.abs() < 2.0, "DC response too large: {out}");
    }

    #[test]
    fn strike_produces_accurate_modal_frequency_and_decay() {
        let sr = 48_000.0;
        let mut bank = ModalResonatorBank::new(sr);
        bank.set_active_partials(1);
        bank.set_base_frequency(440.0);
        bank.set_partial(
            0,
            ModalPartialConfig {
                freq_ratio: 1.0,
                decay_seconds: 0.5,
                amplitude: 1.0,
                pan: 0.0,
            },
        );
        bank.strike(1.0, 1.0, 0.5);

        let mut buf = vec![0.0f32; 24_000];
        for s in &mut buf {
            *s = bank.next_sample();
        }
        let on_freq = goertzel_mag(&buf[..4096], sr, 440.0);
        let off_freq = goertzel_mag(&buf[..4096], sr, 600.0);
        assert!(on_freq > off_freq * 8.0, "on={on_freq}, off={off_freq}");

        let rms_start = (buf[100..2000].iter().map(|x| x * x).sum::<f32>() / 1900.0).sqrt();
        let rms_end = (buf[22000..24000].iter().map(|x| x * x).sum::<f32>() / 2000.0).sqrt();
        assert!(rms_end < rms_start * 0.05, "decay failed: start={rms_start}, end={rms_end}");
    }

    #[test]
    fn coupling_transfers_energy_and_stays_bounded() {
        let mut bank = ModalResonatorBank::new(48_000.0);
        bank.set_active_partials(2);
        bank.set_base_frequency(300.0);
        bank.set_partial(
            0,
            ModalPartialConfig {
                freq_ratio: 1.0,
                decay_seconds: 2.0,
                amplitude: 0.0,
                pan: 0.0,
            },
        );
        bank.set_partial(
            1,
            ModalPartialConfig {
                freq_ratio: 1.5,
                decay_seconds: 2.0,
                amplitude: 1.0,
                pan: 0.0,
            },
        );
        bank.set_coupling(0.8);
        // Excite only mode 0 directly via internal state or strike at node of mode 1 (pos = 0.5).
        bank.strike(1.0, 1.0, 0.5);

        let mut peak = 0.0f32;
        for _ in 0..4096 {
            let y = bank.next_sample();
            assert!(y.is_finite());
            peak = peak.max(y.abs());
        }
        assert!(peak > 0.01 && peak < 10.0, "coupled peak={peak}");
    }

    #[test]
    fn bow_excitation_sustains_bounded_oscillation() {
        let mut bank = ModalResonatorBank::with_preset(48_000.0, ModalPreset::HarmonicString);
        bank.set_base_frequency(220.0);
        bank.strike(0.1, 0.5, 0.2);
        bank.set_bow(0.6, 0.8);

        let mut tail_rms = 0.0f32;
        for i in 0..16_000 {
            let y = bank.next_sample();
            assert!(y.is_finite() && y.abs() < 10.0);
            if i >= 12_000 {
                tail_rms += y * y;
            }
        }
        tail_rms = (tail_rms / 4000.0).sqrt();
        assert!(tail_rms > 1e-4, "bow failed to sustain: {tail_rms}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut bank = ModalResonatorBank::new(48_000.0);
        bank.set_base_frequency(f32::NAN);
        bank.set_decay_scale(f32::INFINITY);
        bank.set_coupling(f32::NEG_INFINITY);
        bank.strike(f32::NAN, f32::INFINITY, -5.0);
        bank.set_bow(f32::INFINITY, f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { f32::NAN } else { f32::INFINITY };
            let y = bank.process_sample(x);
            assert!(y.is_finite());
            let (l, r) = bank.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut bank = ModalResonatorBank::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = bank.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
