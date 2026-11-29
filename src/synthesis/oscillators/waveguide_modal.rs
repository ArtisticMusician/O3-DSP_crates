//! Unified physical modeling engine combining digital waveguides and a multi-mode resonant body.
//!
//! Supports four excitation models ([`ExcitationModel`]):
//! - [`ExcitationModel::PluckedString`]: Filtered pluck burst with pick-position comb shaping.
//! - [`ExcitationModel::BowedString`]: Non-linear Friedlander/Smith bow-string friction curve.
//! - [`ExcitationModel::ReedWind`]: Non-linear single-reed pressure valve coupled to an inverting bore.
//! - [`ExcitationModel::BrassLip`]: Second-order lip mass-spring valve coupled to bore pressure.
//!
//! The waveguide loop features cubic Hermite fractional delay, a 1st-order allpass dispersion
//! filter for string stiffness/inharmonicity, a 1-pole loop damping/brightness filter, and
//! an 8-mode parallel resonant body ([`ModalBodyPreset`]).

use crate::synthesis::filters::DcBlocker;
use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::{PI, TAU};

/// Maximum number of parallel resonant modes in the instrument body.
pub const MAX_RESONANT_MODES: usize = 8;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

/// Physical excitation mechanism coupled into the waveguide.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExcitationModel {
    /// Impulse/noise-burst pluck with comb pick-position filtering.
    #[default]
    PluckedString,
    /// Continuous non-linear bow-string stick-slip friction.
    BowedString,
    /// Continuous single-reed woodwind pressure valve.
    ReedWind,
    /// Continuous brass lip-valve oscillator coupled to bore pressure.
    BrassLip,
}

/// Built-in multi-mode resonant body presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModalBodyPreset {
    #[default]
    AcousticGuitar,
    ViolinBody,
    WoodenMarimba,
    BrassBell,
}

#[derive(Debug, Clone, Copy, Default)]
struct ResonantMode {
    freq_hz: f32,
    q: f32,
    gain: f32,
    b0: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl ResonantMode {
    fn configure(&mut self, sample_rate: f32, freq_hz: f32, q: f32, gain: f32) {
        self.freq_hz = sanitize(freq_hz, 200.0, 20.0, sample_rate * 0.45);
        self.q = sanitize(q, 12.0, 0.5, 200.0);
        self.gain = sanitize(gain, 0.0, -4.0, 4.0);

        let omega = TAU * self.freq_hz / sample_rate;
        let alpha = omega.sin() / (2.0 * self.q);
        let cosw = omega.cos();
        let a0 = 1.0 + alpha;
        // Constant-skirt bandpass scaled by Q so peak gain is 1.0 * gain
        self.b0 = (alpha * self.q) / a0;
        self.b2 = -self.b0;
        self.a1 = (-2.0 * cosw) / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    #[inline(always)]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = -self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        if y.abs() < 1e-18 {
            return 0.0;
        }
        y * self.gain
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Unified waveguide + modal resonator physical modeling instrument.
#[derive(Debug, Clone)]
pub struct WaveguideModalInstrument {
    sample_rate: f32,
    excitation: ExcitationModel,
    body_preset: ModalBodyPreset,

    delay_buf: Vec<f32>,
    delay_mask: usize,
    write_idx: usize,

    // Loop filter & dispersion state
    lp_state: f32,
    ap_x1: f32,
    ap_y1: f32,
    dc_blocker: DcBlocker,

    // Pluck burst generator state
    pluck_remaining: usize,
    pluck_total: usize,
    pluck_amp: f32,
    pick_delay_samples: usize,
    rng_state: u32,

    // Brass lip mass-spring state
    lip_pos: f32,
    lip_vel: f32,

    // Modal body
    modes: [ResonantMode; MAX_RESONANT_MODES],

    // Smoothed controls
    freq_smoother: ParameterSmoother,
    damping_smoother: ParameterSmoother,
    brightness_smoother: ParameterSmoother,
    dispersion_smoother: ParameterSmoother,
    body_mix_smoother: ParameterSmoother,
    bow_pressure_smoother: ParameterSmoother,
    bow_velocity_smoother: ParameterSmoother,
    breath_pressure_smoother: ParameterSmoother,
    lip_tension_smoother: ParameterSmoother,
}

impl Default for WaveguideModalInstrument {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl WaveguideModalInstrument {
    /// Create a new waveguide + modal instrument pre-allocated for pitches down to 20 Hz.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let max_delay = ((sr / 20.0).ceil() as usize + 16).next_power_of_two();
        let mut inst = Self {
            sample_rate: sr,
            excitation: ExcitationModel::PluckedString,
            body_preset: ModalBodyPreset::AcousticGuitar,
            delay_buf: vec![0.0; max_delay],
            delay_mask: max_delay - 1,
            write_idx: 0,
            lp_state: 0.0,
            ap_x1: 0.0,
            ap_y1: 0.0,
            dc_blocker: DcBlocker::new(sr, 12.0),
            pluck_remaining: 0,
            pluck_total: 1,
            pluck_amp: 0.0,
            pick_delay_samples: 8,
            rng_state: 0x9E37_79B9,
            lip_pos: 0.0,
            lip_vel: 0.0,
            modes: [ResonantMode::default(); MAX_RESONANT_MODES],
            freq_smoother: ParameterSmoother::new(sr, 5.0, 220.0),
            damping_smoother: ParameterSmoother::new(sr, 10.0, 0.015),
            brightness_smoother: ParameterSmoother::new(sr, 10.0, 0.7),
            dispersion_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            body_mix_smoother: ParameterSmoother::new(sr, 10.0, 0.35),
            bow_pressure_smoother: ParameterSmoother::new(sr, 10.0, 0.5),
            bow_velocity_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            breath_pressure_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            lip_tension_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
        };
        inst.set_body_preset(ModalBodyPreset::AcousticGuitar);
        inst
    }

    #[inline(always)]
    fn next_rand_bipolar(&mut self) -> f32 {
        self.rng_state ^= self.rng_state << 13;
        self.rng_state ^= self.rng_state >> 17;
        self.rng_state ^= self.rng_state << 5;
        (self.rng_state as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    /// Select the active excitation model.
    pub fn set_excitation_model(&mut self, model: ExcitationModel) {
        self.excitation = model;
    }

    /// Load a built-in 8-mode resonant body preset.
    pub fn set_body_preset(&mut self, preset: ModalBodyPreset) {
        self.body_preset = preset;
        let specs: [(f32, f32, f32); MAX_RESONANT_MODES] = match preset {
            ModalBodyPreset::AcousticGuitar => [
                (98.0, 14.0, 0.35),
                (196.0, 18.0, 0.30),
                (290.0, 20.0, 0.22),
                (415.0, 22.0, 0.18),
                (560.0, 24.0, 0.15),
                (820.0, 26.0, 0.12),
                (1240.0, 28.0, 0.09),
                (2100.0, 30.0, 0.06),
            ],
            ModalBodyPreset::ViolinBody => [
                (275.0, 16.0, 0.32),
                (460.0, 18.0, 0.30),
                (540.0, 20.0, 0.26),
                (980.0, 22.0, 0.20),
                (1520.0, 24.0, 0.16),
                (2250.0, 24.0, 0.18),
                (3100.0, 26.0, 0.12),
                (4400.0, 28.0, 0.08),
            ],
            ModalBodyPreset::WoodenMarimba => [
                (180.0, 35.0, 0.40),
                (715.0, 40.0, 0.28),
                (1480.0, 45.0, 0.18),
                (2350.0, 50.0, 0.12),
                (3100.0, 50.0, 0.08),
                (4200.0, 50.0, 0.05),
                (5300.0, 55.0, 0.03),
                (6800.0, 60.0, 0.02),
            ],
            ModalBodyPreset::BrassBell => [
                (220.0, 60.0, 0.32),
                (440.0, 65.0, 0.28),
                (528.0, 70.0, 0.24),
                (880.0, 75.0, 0.20),
                (1340.0, 80.0, 0.16),
                (1980.0, 85.0, 0.12),
                (2860.0, 90.0, 0.09),
                (4120.0, 95.0, 0.06),
            ],
        };
        for (i, (f, q, g)) in specs.iter().enumerate() {
            self.modes[i].configure(self.sample_rate, *f, *q, *g);
        }
    }

    /// Customize a single resonant body mode (`0..MAX_RESONANT_MODES`).
    pub fn set_mode(&mut self, index: usize, freq_hz: f32, q: f32, gain: f32) {
        if let Some(m) = self.modes.get_mut(index) {
            m.configure(self.sample_rate, freq_hz, q, gain);
        }
    }

    /// Set fundamental frequency in Hz (smoothed).
    pub fn set_frequency(&mut self, freq_hz: f32) {
        self.freq_smoother
            .set_target(sanitize(freq_hz, 220.0, 22.0, self.sample_rate * 0.25));
    }

    /// Instantly set fundamental frequency without smoothing.
    pub fn reset_frequency(&mut self, freq_hz: f32) {
        self.freq_smoother
            .reset(sanitize(freq_hz, 220.0, 22.0, self.sample_rate * 0.25));
    }

    /// Set loop energy loss per cycle (`0.0..=0.5`).
    pub fn set_damping(&mut self, damping: f32) {
        self.damping_smoother
            .set_target(sanitize(damping, 0.015, 0.0, 0.5));
    }

    /// Set loop brightness (`0.0..=1.0`, higher preserves more high frequencies).
    pub fn set_brightness(&mut self, brightness: f32) {
        self.brightness_smoother
            .set_target(sanitize(brightness, 0.7, 0.05, 1.0));
    }

    /// Set allpass dispersion coefficient (`0.0..=0.75`) for string stiffness inharmonicity.
    pub fn set_dispersion(&mut self, dispersion: f32) {
        self.dispersion_smoother
            .set_target(sanitize(dispersion, 0.0, 0.0, 0.75));
    }

    /// Set dry/modal-body blend (`0.0` = pure waveguide, `1.0` = full body resonance).
    pub fn set_body_mix(&mut self, mix: f32) {
        self.body_mix_smoother
            .set_target(sanitize(mix, 0.35, 0.0, 1.0));
    }

    /// Set bow downward pressure (`0.0..=1.0`).
    pub fn set_bow_pressure(&mut self, pressure: f32) {
        self.bow_pressure_smoother
            .set_target(sanitize(pressure, 0.5, 0.0, 1.0));
    }

    /// Set bow velocity (`-1.0..=1.0`; `0.0` stops bowing).
    pub fn set_bow_velocity(&mut self, velocity: f32) {
        self.bow_velocity_smoother
            .set_target(sanitize(velocity, 0.0, -1.0, 1.0));
    }

    /// Set breath pressure for reed/brass wind excitation (`0.0..=1.0`).
    pub fn set_breath_pressure(&mut self, pressure: f32) {
        self.breath_pressure_smoother
            .set_target(sanitize(pressure, 0.0, 0.0, 1.0));
    }

    /// Set brass lip tension multiplier (`0.25..=4.0`, `1.0` tracks fundamental).
    pub fn set_lip_tension(&mut self, tension: f32) {
        self.lip_tension_smoother
            .set_target(sanitize(tension, 1.0, 0.25, 4.0));
    }

    /// Pluck or strike the waveguide with `velocity` (`0..1`) and `pick_position` (`0.05..0.95`).
    pub fn pluck(&mut self, velocity: f32, pick_position: f32) {
        let vel = sanitize(velocity, 0.8, 0.0, 1.0);
        let pos = sanitize(pick_position, 0.25, 0.05, 0.95);
        let period = (self.sample_rate / self.freq_smoother.current_value().max(20.0)).max(4.0);
        self.pluck_total = (period * 0.5).ceil() as usize;
        self.pluck_remaining = self.pluck_total.max(4);
        self.pluck_amp = vel;
        self.pick_delay_samples = ((period * pos) as usize).clamp(1, self.delay_mask.saturating_sub(1));
    }

    /// Stop continuous excitation (sets bow velocity and breath pressure targets to zero).
    pub fn note_off(&mut self) {
        self.bow_velocity_smoother.set_target(0.0);
        self.breath_pressure_smoother.set_target(0.0);
    }

    /// Clear delay memory, filter states, and modal resonators.
    pub fn reset(&mut self) {
        self.delay_buf.fill(0.0);
        self.write_idx = 0;
        self.lp_state = 0.0;
        self.ap_x1 = 0.0;
        self.ap_y1 = 0.0;
        self.lip_pos = 0.0;
        self.lip_vel = 0.0;
        self.pluck_remaining = 0;
        self.dc_blocker.reset();
        for m in &mut self.modes {
            m.reset();
        }
    }

    #[inline(always)]
    fn read_fractional(&self, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(1.0, (self.delay_mask - 3) as f32);
        let int_d = d.floor() as usize;
        let frac = d - int_d as f32;
        let mask = self.delay_mask;
        let i1 = (self.write_idx.wrapping_sub(int_d)) & mask;
        let i0 = i1.wrapping_add(1) & mask;
        let i2 = i1.wrapping_sub(1) & mask;
        let i3 = i1.wrapping_sub(2) & mask;
        HermiteInterpolator::interpolate(
            self.delay_buf[i0],
            self.delay_buf[i1],
            self.delay_buf[i2],
            self.delay_buf[i3],
            frac,
        )
    }

    /// Compute the next mono sample.
    #[inline(always)]
    pub fn next_sample(&mut self) -> f32 {
        let freq = self.freq_smoother.process_sample();
        let damping = self.damping_smoother.process_sample();
        let brightness = self.brightness_smoother.process_sample();
        let dispersion = self.dispersion_smoother.process_sample();
        let body_mix = self.body_mix_smoother.process_sample();
        let bow_pressure = self.bow_pressure_smoother.process_sample();
        let bow_vel = self.bow_velocity_smoother.process_sample();
        let breath = self.breath_pressure_smoother.process_sample();
        let lip_tension = self.lip_tension_smoother.process_sample();

        // Phase compensation for the 1-pole loop lowpass and 1st-order allpass dispersion
        let omega = (TAU * freq / self.sample_rate).min(PI * 0.45);
        let lp_g = 1.0 - brightness * 0.85; // 0.15..0.95
        let lp_delay = lp_g / (1.0 - lp_g).max(0.05) * 0.5;
        let ap_c = dispersion;
        let ap_delay = if ap_c.abs() > 1e-4 {
            (1.0 - ap_c * ap_c) / (1.0 + ap_c * ap_c + 2.0 * ap_c * omega.cos()).max(0.1)
        } else {
            0.0
        };

        let total_period = self.sample_rate / freq;
        let delay_samples = (total_period - lp_delay - ap_delay).max(2.0);
        let delayed = self.read_fractional(delay_samples);

        // 1-pole brightness lowpass + loop damping
        let loss = 1.0 - damping;
        self.lp_state = (1.0 - lp_g) * delayed + lp_g * self.lp_state;
        let filtered = self.lp_state * loss;

        // 1st-order allpass dispersion filter
        let ap_out = ap_c * filtered + self.ap_x1 - ap_c * self.ap_y1;
        self.ap_x1 = filtered;
        self.ap_y1 = ap_out;

        // Excitation injection
        let wg_in = match self.excitation {
            ExcitationModel::PluckedString => {
                let burst = if self.pluck_remaining > 0 {
                    let env = (self.pluck_remaining as f32 / self.pluck_total as f32).powf(0.5);
                    self.pluck_remaining -= 1;
                    let noise = self.next_rand_bipolar() * self.pluck_amp * env;
                    // Comb pick-position shaping
                    let comb_idx = self.write_idx.wrapping_sub(self.pick_delay_samples) & self.delay_mask;
                    noise - 0.5 * self.delay_buf[comb_idx]
                } else {
                    0.0
                };
                ap_out + burst
            }
            ExcitationModel::BowedString => {
                // Smith (1986) non-linear bow-string reflection table with rosin micro-noise
                let rosin = self.next_rand_bipolar() * 0.015 * bow_pressure;
                let dv = bow_vel - ap_out + rosin;
                let slope = 1.5 + 3.0 * bow_pressure;
                let x = (dv * slope).abs() + 0.75;
                let refl = (1.0 / (x * x * x * x)).clamp(0.02, 0.98);
                let bow_force = if bow_vel.abs() > 1e-4 {
                    dv * refl * (0.4 + 0.6 * bow_pressure)
                } else {
                    0.0
                };
                (ap_out + bow_force).tanh()
            }
            ExcitationModel::ReedWind => {
                // Single-reed non-linear reflection coupled to inverting bore
                let breath_p = breath + 0.02 * breath * self.next_rand_bipolar();
                let bore_p = -ap_out;
                let dp = bore_p - breath_p;
                let reed_refl = (0.7 - 0.45 * dp).clamp(-1.0, 1.0);
                let out_p = breath_p + dp * reed_refl;
                out_p.tanh()
            }
            ExcitationModel::BrassLip => {
                // 2nd-order lip mass-spring valve driven by pressure difference
                let lip_omega = (TAU * freq * lip_tension / self.sample_rate).min(1.2);
                let dp = breath - ap_out;
                let k = lip_omega * lip_omega;
                let acc = k * (dp * 1.2 - self.lip_pos) - (0.06 * lip_omega) * self.lip_vel;
                self.lip_vel += acc;
                self.lip_pos = (self.lip_pos + self.lip_vel).clamp(-1.5, 1.5);
                let opening = (self.lip_pos + 0.25).max(0.0).min(1.0);
                let flow = breath * opening * 0.85;
                (ap_out * 0.92 + flow).tanh()
            }
        };

        let clean = self.dc_blocker.process(wg_in);
        let soft = 2.0 * (clean * 0.5).tanh();
        self.delay_buf[self.write_idx] = if soft.is_finite() { soft } else { 0.0 };
        self.write_idx = (self.write_idx + 1) & self.delay_mask;

        // Multi-mode resonant body
        let mut body = 0.0f32;
        for m in &mut self.modes {
            body += m.process(soft);
        }

        soft * (1.0 - body_mix) + body * body_mix
    }

    /// Process a block of samples.
    pub fn process_block(&mut self, output: &mut [f32]) {
        for sample in output.iter_mut() {
            *sample = self.next_sample();
        }
    }
}

impl Processor for WaveguideModalInstrument {
    #[inline(always)]
    fn process_sample(&mut self, _sample: f32) -> f32 {
        self.next_sample()
    }

    fn process_block(&mut self, buffer: &mut [f32]) {
        self.process_block(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plucked_string_rings_at_pitch_and_decays() {
        let sr = 48_000.0;
        let mut inst = WaveguideModalInstrument::new(sr);
        inst.set_excitation_model(ExcitationModel::PluckedString);
        inst.set_body_mix(0.0);
        inst.set_damping(0.01);
        inst.set_brightness(0.85);
        inst.reset_frequency(220.0);
        inst.pluck(1.0, 0.25);

        let mut early_peak = 0.0f32;
        for _ in 0..4_800 {
            let s = inst.next_sample();
            assert!(s.is_finite());
            early_peak = early_peak.max(s.abs());
        }
        for _ in 0..48_000 {
            inst.next_sample();
        }
        let mut late_peak = 0.0f32;
        for _ in 0..4_800 {
            late_peak = late_peak.max(inst.next_sample().abs());
        }
        assert!(early_peak > 0.1, "pluck too quiet: {early_peak}");
        assert!(late_peak < early_peak * 0.5, "pluck did not decay: {early_peak} -> {late_peak}");
    }

    #[test]
    fn bowed_reed_and_brass_sustain_bounded_oscillation() {
        let sr = 48_000.0;
        for model in [
            ExcitationModel::BowedString,
            ExcitationModel::ReedWind,
            ExcitationModel::BrassLip,
        ] {
            let mut inst = WaveguideModalInstrument::new(sr);
            inst.set_excitation_model(model);
            inst.reset_frequency(220.0);
            inst.set_bow_pressure(0.6);
            inst.set_bow_velocity(0.4);
            inst.set_breath_pressure(0.65);
            inst.set_damping(0.02);

            let mut rms = 0.0f32;
            for i in 0..16_000 {
                let s = inst.next_sample();
                assert!(s.is_finite() && s.abs() <= 3.0, "{model:?} unstable: {s}");
                if i >= 8_000 {
                    rms += s * s;
                }
            }
            rms = (rms / 8_000.0).sqrt();
            assert!(rms > 0.02, "{model:?} failed to sustain oscillation: rms={rms}");
        }
    }

    #[test]
    fn modal_body_presets_color_output() {
        let sr = 48_000.0;
        let run_preset = |preset: ModalBodyPreset| -> f32 {
            let mut inst = WaveguideModalInstrument::new(sr);
            inst.set_body_preset(preset);
            inst.set_body_mix(1.0);
            inst.reset_frequency(220.0);
            inst.pluck(1.0, 0.3);
            let mut e = 0.0f32;
            for _ in 0..4_096 {
                let s = inst.next_sample();
                assert!(s.is_finite());
                e += s * s;
            }
            e
        };
        let guitar = run_preset(ModalBodyPreset::AcousticGuitar);
        let bell = run_preset(ModalBodyPreset::BrassBell);
        assert!(guitar > 0.0 && bell > 0.0);
        assert!((guitar - bell).abs() > 1e-2);
    }

    #[test]
    fn extreme_nan_and_randomized_stress_stay_finite() {
        let mut inst = WaveguideModalInstrument::new(48_000.0);
        inst.set_frequency(f32::NAN);
        inst.set_damping(f32::INFINITY);
        inst.set_brightness(f32::NEG_INFINITY);
        inst.pluck(f32::NAN, f32::INFINITY);

        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0);
            if i % 512 == 0 {
                inst.set_frequency(55.0 + r * 1200.0);
                inst.pluck(0.2 + r * 0.8, 0.1 + r * 0.8);
            }
            let s = inst.next_sample();
            assert!(s.is_finite() && s.abs() < 32.0, "unstable at {i}: {s}");
        }
    }
}
