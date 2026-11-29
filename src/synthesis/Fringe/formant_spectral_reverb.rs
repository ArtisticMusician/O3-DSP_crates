//! Formant-Shifted Spectral Reverb.
//!
//! Splits the incoming audio with a 4th-order Linkwitz-Riley crossover to keep sub-bass
//! clean and un-muddied, shifts the mid/high spectral formant envelope up or down by an
//! octave, fifth, or fourth according to envelope velocity, and feeds the shifted signal
//! into a unitary [`DiffusionNetwork`] + 4-channel Hadamard feedback reverb tank.
//!
//! # Musical & Sonic Character
//! - **Dynamic Vocal Swells**: Sudden note attacks or crescendo velocity sweep the
//!   resonances upward or downward, turning dry instruments into breathing, vocal-like
//!   harmonic pads.
//! - **Zero Low-End Mud**: Frequencies below `low_crossover_hz` stay in the dry path and
//!   are attenuated inside the spectral formant stage.
//!
//! All FFT buffers, STFT overlap-add rings, diffusion stages, and reverb tank delay lines
//! are pre-allocated in [`FormantSpectralReverb::new`]. Hot paths are allocation-free.

use crate::synthesis::effects::DiffusionNetwork;
use crate::synthesis::spectral::{Complex, Fft};
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::{PI, TAU};

const MIN_FFT_SIZE: usize = 256;
const MAX_FFT_SIZE: usize = 4096;
const ENVELOPE_RADIUS_BINS: usize = 7;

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

/// Musical interval target for dynamic formant shifting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FormantShiftInterval {
    Fourth,
    Fifth,
    Octave,
    CustomSemitones(f32),
}

impl Default for FormantShiftInterval {
    fn default() -> Self {
        Self::Fifth
    }
}

impl FormantShiftInterval {
    /// Positive frequency ratio (`>= 1.0`).
    #[inline]
    pub fn up_ratio(self) -> f32 {
        let semis = match self {
            FormantShiftInterval::Fourth => 5.0,
            FormantShiftInterval::Fifth => 7.0,
            FormantShiftInterval::Octave => 12.0,
            FormantShiftInterval::CustomSemitones(s) => sanitize(s, 7.0, 0.0, 12.0),
        };
        2.0_f32.powf(semis / 12.0)
    }

    /// Negative frequency ratio (`<= 1.0`).
    #[inline]
    pub fn down_ratio(self) -> f32 {
        1.0 / self.up_ratio()
    }
}

/// How envelope velocity maps to formant shift direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VelocityShiftMode {
    /// Positive attacks shift formants upward; decay relaxes back to `1.0`.
    #[default]
    UpOnAttack,
    /// Positive attacks shift formants downward; decay relaxes back to `1.0`.
    DownOnAttack,
    /// Rising attacks shift upward and falling decays shift downward.
    Bipolar,
}

#[derive(Debug, Clone, Copy, Default)]
struct BiquadSvf {
    ic1eq: f32,
    ic2eq: f32,
    a1: f32,
    a2: f32,
    a3: f32,
}

impl BiquadSvf {
    fn set_butterworth(&mut self, cutoff_hz: f32, sample_rate: f32) {
        let f = sanitize(cutoff_hz, 180.0, 30.0, sample_rate * 0.42);
        let g = (PI * f / sample_rate).tan().min(5.0);
        let k = std::f32::consts::SQRT_2;
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
    }

    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    #[inline(always)]
    fn split(&mut self, x: f32) -> (f32, f32) {
        let v3 = x - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = flush_denormal(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal(2.0 * v2 - self.ic2eq);
        let lp = v2;
        let hp = x - std::f32::consts::SQRT_2 * v1 - v2;
        (lp, hp)
    }
}

/// 4th-order Linkwitz-Riley crossover built from cascaded 2nd-order Butterworth TPT SVFs.
#[derive(Debug, Clone, Copy, Default)]
struct Lr4Crossover {
    lp1: BiquadSvf,
    lp2: BiquadSvf,
    hp1: BiquadSvf,
    hp2: BiquadSvf,
}

impl Lr4Crossover {
    fn set_cutoff(&mut self, cutoff_hz: f32, sample_rate: f32) {
        self.lp1.set_butterworth(cutoff_hz, sample_rate);
        self.lp2.set_butterworth(cutoff_hz, sample_rate);
        self.hp1.set_butterworth(cutoff_hz, sample_rate);
        self.hp2.set_butterworth(cutoff_hz, sample_rate);
    }

    fn reset(&mut self) {
        self.lp1.reset();
        self.lp2.reset();
        self.hp1.reset();
        self.hp2.reset();
    }

    #[inline(always)]
    fn split(&mut self, x: f32) -> (f32, f32) {
        let (lp_a, _) = self.lp1.split(x);
        let (lp_b, _) = self.lp2.split(lp_a);
        let (_, hp_a) = self.hp1.split(x);
        let (_, hp_b) = self.hp2.split(hp_a);
        (lp_b, hp_b)
    }
}

#[derive(Debug, Clone)]
struct StftFormantStage {
    fft: Fft,
    size: usize,
    hop: usize,
    bins: usize,
    window: Vec<f32>,
    input: Vec<f32>,
    read_pos: usize,
    count: usize,
    spectrum: Vec<Complex>,
    ola: Vec<f32>,
    norm: Vec<f32>,
    ola_mask: usize,
    write_abs: u64,
    emit_abs: u64,

    // Pre-allocated spectral envelope scratch
    magnitudes: Vec<f32>,
    log_mag: Vec<f32>,
    smooth_scratch: Vec<f32>,
    prefix: Vec<f32>,
    env: Vec<f32>,
    shifted_env: Vec<f32>,
}

impl StftFormantStage {
    fn new(fft_size: usize) -> Self {
        let size = fft_size
            .clamp(MIN_FFT_SIZE, MAX_FFT_SIZE)
            .next_power_of_two()
            .min(MAX_FFT_SIZE);
        let hop = (size / 4).max(1);
        let bins = size / 2 + 1;
        let window: Vec<f32> = (0..size)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / size as f32).cos())
            .collect();
        let ola_size = (4 * size).next_power_of_two();

        Self {
            fft: Fft::new(size),
            size,
            hop,
            bins,
            window,
            input: vec![0.0; size],
            read_pos: 0,
            count: 0,
            spectrum: vec![Complex::zero(); size],
            ola: vec![0.0; ola_size],
            norm: vec![0.0; ola_size],
            ola_mask: ola_size - 1,
            write_abs: 0,
            emit_abs: 0,
            magnitudes: vec![0.0; bins],
            log_mag: vec![0.0; bins],
            smooth_scratch: vec![0.0; bins],
            prefix: vec![0.0; bins + 1],
            env: vec![1.0; bins],
            shifted_env: vec![1.0; bins],
        }
    }

    fn reset(&mut self) {
        self.input.fill(0.0);
        self.read_pos = 0;
        self.count = 0;
        self.spectrum.fill(Complex::zero());
        self.ola.fill(0.0);
        self.norm.fill(0.0);
        self.write_abs = 0;
        self.emit_abs = 0;
        self.magnitudes.fill(0.0);
        self.env.fill(1.0);
        self.shifted_env.fill(1.0);
    }

    #[inline(always)]
    fn box_smooth(input: &[f32], output: &mut [f32], prefix: &mut [f32], radius: usize) {
        let n = input.len();
        prefix[0] = 0.0;
        for i in 0..n {
            prefix[i + 1] = prefix[i] + input[i];
        }
        for i in 0..n {
            let lo = i.saturating_sub(radius);
            let hi = (i + radius + 1).min(n);
            output[i] = (prefix[hi] - prefix[lo]) / (hi - lo) as f32;
        }
    }

    fn process_sample(&mut self, sample: f32, ratio: f32, crossover_bin: f32) -> f32 {
        if self.count < self.size {
            let idx = (self.read_pos + self.count) & (self.size - 1);
            self.input[idx] = sample;
            self.count += 1;
        }

        if self.count == self.size {
            // Window and forward FFT
            for i in 0..self.size {
                let s = self.input[(self.read_pos + i) & (self.size - 1)];
                self.spectrum[i] = Complex::new(s * self.window[i], 0.0);
            }
            self.fft.forward(&mut self.spectrum);
            self.read_pos = (self.read_pos + self.hop) & (self.size - 1);
            self.count -= self.hop;

            // Compute magnitudes & log-magnitude formant envelope
            let bins = self.bins;
            let mut in_energy = 0.0f32;
            for k in 0..bins {
                let c = self.spectrum[k];
                let m = (c.re * c.re + c.im * c.im).sqrt();
                self.magnitudes[k] = m;
                in_energy += m * m;
                self.log_mag[k] = m.max(1e-9).ln();
            }

            Self::box_smooth(
                &self.log_mag,
                &mut self.smooth_scratch,
                &mut self.prefix,
                ENVELOPE_RADIUS_BINS,
            );
            Self::box_smooth(
                &self.smooth_scratch,
                &mut self.log_mag,
                &mut self.prefix,
                ENVELOPE_RADIUS_BINS,
            );

            for k in 0..bins {
                self.env[k] = self.log_mag[k].exp().max(1e-7);
            }

            // Resample formant envelope at k / ratio
            let safe_ratio = ratio.clamp(0.45, 2.25);
            for k in 0..bins {
                let src = k as f32 / safe_ratio;
                let i0 = (src.floor() as usize).min(bins - 1);
                let i1 = (i0 + 1).min(bins - 1);
                let frac = (src - i0 as f32).clamp(0.0, 1.0);
                let val = self.env[i0] + (self.env[i1] - self.env[i0]) * frac;
                // Keep sub-crossover bins attenuated to prevent low-end mud
                let hp_weight = if (k as f32) < crossover_bin {
                    ((k as f32) / crossover_bin.max(1.0)).powi(2)
                } else {
                    1.0
                };
                self.shifted_env[k] = val * hp_weight;
            }

            // Apply shifted envelope while preserving excitation phase and frame energy
            let mut out_energy = 0.0f32;
            for k in 0..bins {
                let scale = self.shifted_env[k] / self.env[k];
                let new_re = self.spectrum[k].re * scale;
                let new_im = self.spectrum[k].im * scale;
                self.spectrum[k] = Complex::new(new_re, new_im);
                out_energy += new_re * new_re + new_im * new_im;
            }

            let energy_gain = if out_energy > 1e-12 && in_energy > 1e-12 {
                (in_energy / out_energy).sqrt().min(2.0)
            } else {
                1.0
            };

            for k in 0..bins {
                self.spectrum[k].re *= energy_gain;
                self.spectrum[k].im *= energy_gain;
            }

            // Enforce Hermitian symmetry
            self.spectrum[0].im = 0.0;
            self.spectrum[self.size / 2].im = 0.0;
            for k in 1..self.size / 2 {
                let c = self.spectrum[k];
                self.spectrum[self.size - k] = Complex::new(c.re, -c.im);
            }

            // Inverse FFT and overlap-add
            let backlog = self.write_abs.saturating_sub(self.emit_abs);
            if backlog + self.size as u64 + self.hop as u64 <= self.ola.len() as u64 {
                self.fft.inverse(&mut self.spectrum);
                for i in 0..self.size {
                    let slot = ((self.write_abs + i as u64) as usize) & self.ola_mask;
                    let w = self.window[i];
                    self.ola[slot] += self.spectrum[i].re * w;
                    self.norm[slot] += w * w;
                }
                self.write_abs += self.hop as u64;
            }
        }

        if self.emit_abs < self.write_abs {
            let slot = (self.emit_abs as usize) & self.ola_mask;
            let norm = self.norm[slot].max(0.25);
            let out = self.ola[slot] / norm;
            self.ola[slot] = 0.0;
            self.norm[slot] = 0.0;
            self.emit_abs += 1;
            out
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone)]
struct TankDelay {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
    delay_samples: usize,
    damp_state: f32,
    dc_x1: f32,
    dc_y1: f32,
}

impl TankDelay {
    fn new(sample_rate: f32, ms: f32) -> Self {
        let d = ((ms * 0.001 * sample_rate).round() as usize).max(8);
        let cap = (d + 8).next_power_of_two();
        Self {
            buf: vec![0.0; cap],
            mask: cap - 1,
            write: 0,
            delay_samples: d,
            damp_state: 0.0,
            dc_x1: 0.0,
            dc_y1: 0.0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
        self.damp_state = 0.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
    }

    #[inline(always)]
    fn read(&self) -> f32 {
        let idx = (self.write + self.buf.len() - self.delay_samples) & self.mask;
        self.buf[idx]
    }

    #[inline(always)]
    fn write_filtered(&mut self, x: f32, damp_coef: f32) {
        self.damp_state = flush_denormal(x * (1.0 - damp_coef) + self.damp_state * damp_coef);
        let dc = self.damp_state - self.dc_x1 + 0.995 * self.dc_y1;
        self.dc_x1 = self.damp_state;
        self.dc_y1 = flush_denormal(dc);
        self.buf[self.write] = (dc * 0.5).tanh() * 2.0;
        self.write = (self.write + 1) & self.mask;
    }
}

/// Real-time, zero-allocation Formant-Shifted Spectral Reverb.
#[derive(Debug, Clone)]
pub struct FormantSpectralReverb {
    sample_rate: f32,
    crossover_l: Lr4Crossover,
    crossover_r: Lr4Crossover,
    low_crossover_hz: f32,

    stft: StftFormantStage,
    diffusion: DiffusionNetwork,
    tank: [TankDelay; 4],

    // Envelope velocity detector
    fast_env: f32,
    slow_env: f32,
    fast_coef: f32,
    slow_coef: f32,
    current_velocity: f32,
    current_ratio: f32,

    shift_interval: FormantShiftInterval,
    velocity_mode: VelocityShiftMode,
    velocity_sensitivity: f32,
    decay: ParameterSmoother,
    damping_coef: f32,
    swell_feedback: f32,
    mix: ParameterSmoother,
    last_tank_mono: f32,
}

impl Default for FormantSpectralReverb {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl FormantSpectralReverb {
    /// Create a new [`FormantSpectralReverb`] with a `1024`-sample STFT window.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_fft_size(sample_rate, 1024)
    }

    /// Create a new [`FormantSpectralReverb`] with explicit STFT FFT size (`256..=4096`).
    pub fn with_fft_size(sample_rate: f32, fft_size: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let mut crossover_l = Lr4Crossover::default();
        let mut crossover_r = Lr4Crossover::default();
        crossover_l.set_cutoff(180.0, sr);
        crossover_r.set_cutoff(180.0, sr);

        let mut diffusion = DiffusionNetwork::new(sr, 4);
        diffusion.set_mix(1.0);
        diffusion.set_size(1.1);

        let mut rev = Self {
            sample_rate: sr,
            crossover_l,
            crossover_r,
            low_crossover_hz: 180.0,
            stft: StftFormantStage::new(fft_size),
            diffusion,
            tank: [
                TankDelay::new(sr, 29.3),
                TankDelay::new(sr, 37.1),
                TankDelay::new(sr, 43.7),
                TankDelay::new(sr, 53.3),
            ],
            fast_env: 0.0,
            slow_env: 0.0,
            fast_coef: (-1.0 / (0.004 * sr)).exp(),
            slow_coef: (-1.0 / (0.085 * sr)).exp(),
            current_velocity: 0.0,
            current_ratio: 1.0,
            shift_interval: FormantShiftInterval::Fifth,
            velocity_mode: VelocityShiftMode::UpOnAttack,
            velocity_sensitivity: 1.0,
            decay: ParameterSmoother::new(sr, 20.0, 0.72),
            damping_coef: 0.35,
            swell_feedback: 0.15,
            mix: ParameterSmoother::new(sr, 15.0, 0.55),
            last_tank_mono: 0.0,
        };
        rev.set_damping_hz(5_500.0);
        rev
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Algorithmic STFT latency in samples.
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        self.stft.size.saturating_sub(1)
    }

    /// Current smoothed formant shift ratio (`~0.5..=2.0`).
    #[inline(always)]
    pub fn current_formant_ratio(&self) -> f32 {
        self.current_ratio
    }

    /// Current signed envelope velocity (`-1.0..=1.0`).
    #[inline(always)]
    pub fn current_envelope_velocity(&self) -> f32 {
        self.current_velocity
    }

    /// Set the target interval for envelope-driven formant shifting.
    pub fn set_shift_interval(&mut self, interval: FormantShiftInterval) {
        self.shift_interval = interval;
    }

    /// Set how envelope velocity maps to formant shift direction.
    pub fn set_velocity_mode(&mut self, mode: VelocityShiftMode) {
        self.velocity_mode = mode;
    }

    /// Set envelope velocity sensitivity (`0.0..=2.0`).
    pub fn set_velocity_sensitivity(&mut self, sens: f32) {
        self.velocity_sensitivity = sanitize(sens, 1.0, 0.0, 2.0);
    }

    /// Set crossover frequency protecting the low end from reverb mud (`60.0..=500.0` Hz).
    pub fn set_low_crossover_hz(&mut self, hz: f32) {
        let clamped = sanitize(hz, 180.0, 60.0, (500.0_f32).min(self.sample_rate * 0.4));
        self.low_crossover_hz = clamped;
        self.crossover_l.set_cutoff(clamped, self.sample_rate);
        self.crossover_r.set_cutoff(clamped, self.sample_rate);
    }

    /// Set feedback tank decay (`0.0..=0.94`).
    pub fn set_decay(&mut self, decay: f32) {
        self.decay.set_target(sanitize(decay, 0.72, 0.0, 0.94));
    }

    /// Set reverb tank high-frequency damping cutoff in Hz (`500.0..=18000.0`).
    pub fn set_damping_hz(&mut self, hz: f32) {
        let safe_hz = sanitize(hz, 5_500.0, 500.0, (18_000.0_f32).min(self.sample_rate * 0.45));
        let coef = (-TAU * safe_hz / self.sample_rate).exp();
        self.damping_coef = coef.clamp(0.0, 0.98);
    }

    /// Set diffusion network delay scale (`0.25..=2.0`).
    pub fn set_diffusion_size(&mut self, size: f32) {
        self.diffusion.set_size(size);
    }

    /// Set spectral swell feedback from the reverb tank back into the formant stage (`0.0..=0.5`).
    pub fn set_swell_feedback(&mut self, fb: f32) {
        self.swell_feedback = sanitize(fb, 0.15, 0.0, 0.5);
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.55, 0.0, 1.0));
    }

    /// Clear all STFT, diffusion, tank, and envelope states.
    pub fn reset(&mut self) {
        self.crossover_l.reset();
        self.crossover_r.reset();
        self.stft.reset();
        self.diffusion.reset();
        for t in &mut self.tank {
            t.reset();
        }
        self.fast_env = 0.0;
        self.slow_env = 0.0;
        self.current_velocity = 0.0;
        self.current_ratio = 1.0;
        self.last_tank_mono = 0.0;
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let in_l = sanitize_sample(left);
        let in_r = sanitize_sample(right);

        // 1. Split low band (kept clean/dry) and high band (sent to formant reverb).
        let (low_l, high_l) = self.crossover_l.split(in_l);
        let (low_r, high_r) = self.crossover_r.split(in_r);
        let high_mono = 0.5 * (high_l + high_r);

        // 2. Envelope velocity detection on the high band.
        let abs_high = high_mono.abs();
        self.fast_env = flush_denormal(self.fast_coef * self.fast_env + (1.0 - self.fast_coef) * abs_high);
        self.slow_env = flush_denormal(self.slow_coef * self.slow_env + (1.0 - self.slow_coef) * abs_high);

        let raw_vel = ((self.fast_env - self.slow_env) / (self.slow_env + 0.04)).clamp(-1.0, 1.0);
        self.current_velocity = raw_vel;

        let up = self.shift_interval.up_ratio();
        let down = self.shift_interval.down_ratio();
        let sens = self.velocity_sensitivity;
        let target_ratio = match self.velocity_mode {
            VelocityShiftMode::UpOnAttack => {
                let drive = (raw_vel.max(0.0) * sens).clamp(0.0, 1.0);
                1.0 + (up - 1.0) * drive
            }
            VelocityShiftMode::DownOnAttack => {
                let drive = (raw_vel.max(0.0) * sens).clamp(0.0, 1.0);
                1.0 + (down - 1.0) * drive
            }
            VelocityShiftMode::Bipolar => {
                let drive = (raw_vel * sens).clamp(-1.0, 1.0);
                if drive >= 0.0 {
                    1.0 + (up - 1.0) * drive
                } else {
                    1.0 + (down - 1.0) * (-drive)
                }
            }
        };
        self.current_ratio += (target_ratio - self.current_ratio) * 0.015;

        // 3. Spectral formant shift (protecting bins below low_crossover_hz).
        let crossover_bin = self.low_crossover_hz * self.stft.size as f32 / self.sample_rate;
        let spectral_in = high_mono + self.last_tank_mono * self.swell_feedback;
        let shifted = self
            .stft
            .process_sample(spectral_in, self.current_ratio, crossover_bin);

        // 4. Feed shifted signal into the unitary 4-channel diffusion network + Hadamard tank.
        let (diff_l, diff_r) = self.diffusion.process_stereo(shifted + high_l * 0.08, shifted + high_r * 0.08);
        let decay = self.decay.process_sample();

        let t0 = self.tank[0].read();
        let t1 = self.tank[1].read();
        let t2 = self.tank[2].read();
        let t3 = self.tank[3].read();

        // Unitary 4x4 Walsh-Hadamard feedback matrix
        let a0 = t0 + t1;
        let a1 = t0 - t1;
        let a2 = t2 + t3;
        let a3 = t2 - t3;
        let h0 = (a0 + a2) * 0.5;
        let h1 = (a1 + a3) * 0.5;
        let h2 = (a0 - a2) * 0.5;
        let h3 = (a1 - a3) * 0.5;

        self.tank[0].write_filtered(diff_l * 0.5 + h0 * decay, self.damping_coef);
        self.tank[1].write_filtered(diff_r * 0.5 + h1 * decay, self.damping_coef);
        self.tank[2].write_filtered(-diff_l * 0.35 + h2 * decay, self.damping_coef);
        self.tank[3].write_filtered(diff_r * 0.35 + h3 * decay, self.damping_coef);

        let wet_l = (t0 + t2) * 0.5 + diff_l * 0.35;
        let wet_r = (t1 + t3) * 0.5 + diff_r * 0.35;
        self.last_tank_mono = 0.5 * (wet_l + wet_r);

        let mix = self.mix.process_sample();
        // Low band stays clean in the dry signal; wet replaces only according to mix while preserving bass clarity.
        let out_l = low_l * (1.0 - 0.15 * mix) + high_l * (1.0 - mix) + wet_l * mix;
        let out_r = low_r * (1.0 - 0.15 * mix) + high_r * (1.0 - mix) + wet_r * mix;
        (out_l, out_r)
    }

    /// Process a stereo block in place.
    pub fn process_block_stereo(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}

impl Processor for FormantSpectralReverb {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let (l, r) = self.process_stereo(sample, sample);
        0.5 * (l + r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthesis::utils::rand_utils::Rng;

    fn rms(slice: &[f32]) -> f32 {
        (slice.iter().map(|x| x * x).sum::<f32>() / slice.len().max(1) as f32).sqrt()
    }

    #[test]
    fn silence_and_dc_smoke() {
        let mut rev = FormantSpectralReverb::new(48_000.0);
        for _ in 0..4096 {
            let (l, r) = rev.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }

        rev.reset();
        rev.set_mix(1.0);
        for _ in 0..4096 {
            let (l, r) = rev.process_stereo(0.3, 0.3);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn envelope_velocity_drives_formant_shift_ratio() {
        let sr = 48_000.0;
        let mut up_rev = FormantSpectralReverb::new(sr);
        up_rev.set_shift_interval(FormantShiftInterval::Octave);
        up_rev.set_velocity_mode(VelocityShiftMode::UpOnAttack);
        up_rev.set_velocity_sensitivity(1.5);

        // Sudden attack after silence
        for _ in 0..256 {
            up_rev.process_stereo(0.0, 0.0);
        }
        let mut max_up_ratio = 1.0f32;
        for i in 0..1024 {
            let s = (TAU * 660.0 * i as f32 / sr).sin() * 0.8;
            up_rev.process_stereo(s, s);
            max_up_ratio = max_up_ratio.max(up_rev.current_formant_ratio());
        }
        assert!(
            max_up_ratio > 1.15,
            "expected upward formant ratio > 1.15 on attack, got {max_up_ratio}"
        );

        let mut down_rev = FormantSpectralReverb::new(sr);
        down_rev.set_shift_interval(FormantShiftInterval::Octave);
        down_rev.set_velocity_mode(VelocityShiftMode::DownOnAttack);
        down_rev.set_velocity_sensitivity(1.5);

        for _ in 0..256 {
            down_rev.process_stereo(0.0, 0.0);
        }
        let mut min_down_ratio = 1.0f32;
        for i in 0..1024 {
            let s = (TAU * 660.0 * i as f32 / sr).sin() * 0.8;
            down_rev.process_stereo(s, s);
            min_down_ratio = min_down_ratio.min(down_rev.current_formant_ratio());
        }
        assert!(
            min_down_ratio < 0.88,
            "expected downward formant ratio < 0.88 on attack, got {min_down_ratio}"
        );
    }

    #[test]
    fn low_end_stays_clean_in_wet_path() {
        let sr = 48_000.0;
        let mut rev_low = FormantSpectralReverb::new(sr);
        rev_low.set_low_crossover_hz(220.0);
        rev_low.set_mix(1.0);

        let mut rev_high = rev_low.clone();
        let mut low_out = Vec::new();
        let mut high_out = Vec::new();

        for i in 0..4096 {
            let s_low = (TAU * 55.0 * i as f32 / sr).sin() * 0.6;
            let s_high = (TAU * 1000.0 * i as f32 / sr).sin() * 0.6;
            rev_low.process_stereo(s_low, s_low);
            rev_high.process_stereo(s_high, s_high);
        }

        for i in 0..4096 {
            let (ll, lr) = rev_low.process_stereo(0.0, 0.0);
            let (hl, hr) = rev_high.process_stereo(0.0, 0.0);
            // Skip the initial ~32 ms LR4 lowpass ring-down so we measure only the reverb tail.
            if i >= 1536 {
                low_out.push(0.5 * (ll + lr));
                high_out.push(0.5 * (hl + hr));
            }
        }

        assert!(
            rms(&high_out) > rms(&low_out) * 4.0,
            "expected high band reverb tail RMS ({}) >> low band tail ({})",
            rms(&high_out),
            rms(&low_out)
        );
    }

    #[test]
    fn reverb_tail_swells_and_decays_cleanly() {
        let sr = 48_000.0;
        let mut rev = FormantSpectralReverb::new(sr);
        rev.set_decay(0.8);
        rev.set_mix(1.0);

        for i in 0..4096 {
            let s = (TAU * 523.25 * i as f32 / sr).sin() * 0.7;
            rev.process_stereo(s, s);
        }

        let mut early_tail = Vec::new();
        let mut late_tail = Vec::new();
        for i in 0..24_000 {
            let (l, r) = rev.process_stereo(0.0, 0.0);
            let m = 0.5 * (l + r);
            if i < 4000 {
                early_tail.push(m);
            } else if i >= 20_000 {
                late_tail.push(m);
            }
        }

        assert!(rms(&early_tail) > 1e-3, "expected audible reverb tail");
        assert!(
            rms(&late_tail) < rms(&early_tail),
            "tail should decay over time"
        );
    }

    #[test]
    fn extreme_parameters_and_nan_safety() {
        let mut rev = FormantSpectralReverb::new(f32::NAN);
        rev.set_shift_interval(FormantShiftInterval::CustomSemitones(f32::NAN));
        rev.set_velocity_sensitivity(f32::INFINITY);
        rev.set_low_crossover_hz(-50.0);
        rev.set_decay(10.0);
        rev.set_damping_hz(f32::NAN);
        rev.set_diffusion_size(100.0);
        rev.set_swell_feedback(5.0);
        rev.set_mix(f32::NEG_INFINITY);

        for i in 0..4096 {
            let x = if i % 64 == 0 { f32::NAN } else { 5.0 };
            let (l, r) = rev.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn randomized_robustness() {
        let sr = 44_100.0;
        let mut rev = FormantSpectralReverb::new(sr);
        let mut rng = Rng::new(0xF024_A775_9001_CAFE);

        for i in 0..16_000 {
            if i % 512 == 0 {
                rev.set_decay(rng.next_f32_range(0.0, 0.94));
                rev.set_low_crossover_hz(rng.next_f32_range(60.0, 450.0));
                rev.set_mix(rng.next_f32_range(0.0, 1.0));
            }
            let l = rng.next_f32_range(-1.0, 1.0);
            let r = rng.next_f32_range(-1.0, 1.0);
            let (ol, or) = rev.process_stereo(l, r);
            assert!(ol.is_finite() && or.is_finite());
            assert!(ol.abs() < 16.0 && or.abs() < 16.0);
        }
    }
}
