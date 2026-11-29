//! Real-time harmonic/inharmonic additive partial bank using coupled-form
//! recurrence sine oscillators, dynamic spectral tilt/formant shaping, and
//! odd/even harmonic scaling.

use crate::synthesis::math_utils::db_to_linear;
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::TAU;

/// Maximum partials supported by [`AdditivePartialBank`].
pub const MAX_BANK_PARTIALS: usize = 64;
/// Maximum Gaussian formant peaks supported by [`AdditivePartialBank`].
pub const MAX_FORMANT_BANDS: usize = 4;
const CONTROL_STRIDE: usize = 16;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-20 {
        0.0
    } else {
        x
    }
}

/// Gaussian spectral formant peak for shaping partial amplitudes.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FormantBand {
    pub enabled: bool,
    pub center_hz: f32,
    pub bandwidth_hz: f32,
    pub gain_db: f32,
}

/// Real-time harmonic/inharmonic additive partial bank with coupled-form
/// recurrence oscillators and zero hot-path allocations.
#[derive(Debug, Clone)]
pub struct AdditivePartialBank {
    sample_rate: f32,
    num_partials: usize,

    // Coupled-form complex phasor state per partial
    re: [f32; MAX_BANK_PARTIALS],
    im: [f32; MAX_BANK_PARTIALS],
    cos_d: [f32; MAX_BANK_PARTIALS],
    sin_d: [f32; MAX_BANK_PARTIALS],
    base_amps: [f32; MAX_BANK_PARTIALS],
    current_amps: [f32; MAX_BANK_PARTIALS],
    target_amps: [f32; MAX_BANK_PARTIALS],
    active_mask: [bool; MAX_BANK_PARTIALS],

    // Spectral shaping parameters
    inharmonicity: f32,
    stretch: f32,
    spectral_tilt_db: f32,
    odd_scale: f32,
    even_scale: f32,
    formants: [FormantBand; MAX_FORMANT_BANDS],

    freq_smoother: ParameterSmoother,
    level_smoother: ParameterSmoother,
    amp_smooth_coef: f32,
    control_counter: usize,
}

impl Default for AdditivePartialBank {
    fn default() -> Self {
        Self::new(48_000.0, 32)
    }
}

impl AdditivePartialBank {
    /// Create a new additive partial bank with `num_partials` (`1..=MAX_BANK_PARTIALS`),
    /// initialized to a `1/k` harmonic sawtooth spectrum.
    pub fn new(sample_rate: f32, num_partials: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let count = num_partials.clamp(1, MAX_BANK_PARTIALS);

        let mut re = [1.0f32; MAX_BANK_PARTIALS];
        let mut im = [0.0f32; MAX_BANK_PARTIALS];
        let mut base_amps = [0.0f32; MAX_BANK_PARTIALS];
        for k in 0..count {
            base_amps[k] = 0.5 / (k as f32 + 1.0);
        }
        re[..MAX_BANK_PARTIALS].fill(1.0);
        im[..MAX_BANK_PARTIALS].fill(0.0);

        let mut bank = Self {
            sample_rate: sr,
            num_partials: count,
            re,
            im,
            cos_d: [1.0; MAX_BANK_PARTIALS],
            sin_d: [0.0; MAX_BANK_PARTIALS],
            base_amps,
            current_amps: base_amps,
            target_amps: base_amps,
            active_mask: [true; MAX_BANK_PARTIALS],
            inharmonicity: 0.0,
            stretch: 1.0,
            spectral_tilt_db: 0.0,
            odd_scale: 1.0,
            even_scale: 1.0,
            formants: [FormantBand::default(); MAX_FORMANT_BANDS],
            freq_smoother: ParameterSmoother::new(sr, 5.0, 220.0),
            level_smoother: ParameterSmoother::new(sr, 10.0, 0.8),
            amp_smooth_coef: 1.0 - (-1.0 / (0.010 * sr)).exp(),
            control_counter: 0,
        };
        bank.update_control_coefficients(220.0);
        bank
    }

    /// Set fundamental frequency in Hz (smoothed).
    pub fn set_frequency(&mut self, freq_hz: f32) {
        self.freq_smoother
            .set_target(sanitize(freq_hz, 220.0, 10.0, self.sample_rate * 0.45));
    }

    /// Instantly set fundamental frequency without smoothing.
    pub fn reset_frequency(&mut self, freq_hz: f32) {
        let f = sanitize(freq_hz, 220.0, 10.0, self.sample_rate * 0.45);
        self.freq_smoother.reset(f);
        self.update_control_coefficients(f);
    }

    /// Set active partial count (`1..=MAX_BANK_PARTIALS`).
    pub fn set_num_partials(&mut self, count: usize) {
        self.num_partials = count.clamp(1, MAX_BANK_PARTIALS);
    }

    /// Set stiff-string inharmonicity coefficient `B` (`0.0..=0.05`).
    pub fn set_inharmonicity(&mut self, b: f32) {
        self.inharmonicity = sanitize(b, 0.0, 0.0, 0.05);
    }

    /// Set harmonic stretch exponent (`0.5..=2.0`, `1.0` = harmonic).
    pub fn set_stretch(&mut self, stretch: f32) {
        self.stretch = sanitize(stretch, 1.0, 0.5, 2.0);
    }

    /// Set spectral tilt in dB per octave (`-24.0..=12.0`).
    pub fn set_spectral_tilt_db(&mut self, tilt_db_per_oct: f32) {
        self.spectral_tilt_db = sanitize(tilt_db_per_oct, 0.0, -24.0, 12.0);
    }

    /// Scale odd (`1, 3, 5...`) and even (`2, 4, 6...`) harmonics independently (`0.0..=2.0`).
    pub fn set_odd_even_scale(&mut self, odd: f32, even: f32) {
        self.odd_scale = sanitize(odd, 1.0, 0.0, 2.0);
        self.even_scale = sanitize(even, 1.0, 0.0, 2.0);
    }

    /// Configure one of the 4 Gaussian formant shaping bands.
    pub fn set_formant(&mut self, index: usize, center_hz: f32, bandwidth_hz: f32, gain_db: f32) {
        if let Some(f) = self.formants.get_mut(index) {
            f.enabled = true;
            f.center_hz = sanitize(center_hz, 1000.0, 20.0, self.sample_rate * 0.45);
            f.bandwidth_hz = sanitize(bandwidth_hz, 200.0, 20.0, 10_000.0);
            f.gain_db = sanitize(gain_db, 0.0, -24.0, 24.0);
        }
    }

    /// Disable all formant shaping bands.
    pub fn clear_formants(&mut self) {
        for f in &mut self.formants {
            f.enabled = false;
        }
    }

    /// Set base amplitude for partial `index` (`0..MAX_BANK_PARTIALS`).
    pub fn set_partial_amplitude(&mut self, index: usize, amp: f32) {
        if let Some(slot) = self.base_amps.get_mut(index) {
            *slot = sanitize(amp, 0.0, 0.0, 2.0);
        }
    }

    /// Set master output level (`0.0..=2.0`, smoothed).
    pub fn set_level(&mut self, level: f32) {
        self.level_smoother.set_target(sanitize(level, 0.8, 0.0, 2.0));
    }

    /// Reset all phasors to unit cosine/zero sine state.
    pub fn reset(&mut self) {
        self.re.fill(1.0);
        self.im.fill(0.0);
        self.control_counter = 0;
        let f = self.freq_smoother.current_value();
        self.update_control_coefficients(f);
    }

    #[inline(always)]
    fn update_control_coefficients(&mut self, f0: f32) {
        let nyquist = self.sample_rate * 0.48;
        let inv_sr = 1.0 / self.sample_rate;

        for k in 0..self.num_partials {
            let n = (k + 1) as f32;
            let freq = f0 * n.powf(self.stretch) * (1.0 + self.inharmonicity * n * n).sqrt();
            if freq >= nyquist || freq <= 0.0 {
                self.active_mask[k] = false;
                self.target_amps[k] = 0.0;
                continue;
            }
            self.active_mask[k] = true;

            let omega = TAU * freq * inv_sr;
            let (s, c) = omega.sin_cos();
            self.cos_d[k] = c;
            self.sin_d[k] = s;

            // Odd/even scaling (k=0 is harmonic 1 -> odd)
            let parity = if k % 2 == 0 { self.odd_scale } else { self.even_scale };

            // Spectral tilt in dB/oct relative to f0
            let octaves = (freq / f0.max(1.0)).max(1e-3).log2();
            let tilt_lin = db_to_linear(self.spectral_tilt_db * octaves);

            // Formant envelope multiplier
            let mut formant_db = 0.0f32;
            for band in &self.formants {
                if band.enabled {
                    let dist = (freq - band.center_hz) / band.bandwidth_hz;
                    formant_db += band.gain_db * (-0.5 * dist * dist).exp();
                }
            }
            let formant_lin = db_to_linear(formant_db.clamp(-36.0, 36.0));

            self.target_amps[k] = self.base_amps[k] * parity * tilt_lin * formant_lin;
        }
    }

    /// Compute the next mono sample using recurrence oscillators.
    #[inline(always)]
    pub fn next_sample(&mut self) -> f32 {
        let f0 = self.freq_smoother.process_sample();
        let level = self.level_smoother.process_sample();

        if self.control_counter == 0 {
            self.update_control_coefficients(f0);
        }
        self.control_counter = (self.control_counter + 1) & (CONTROL_STRIDE - 1);

        let smooth = self.amp_smooth_coef;
        let mut sum = 0.0f32;

        for k in 0..self.num_partials {
            self.current_amps[k] = flush_denormal(
                self.current_amps[k] + (self.target_amps[k] - self.current_amps[k]) * smooth,
            );
            if !self.active_mask[k] {
                continue;
            }

            let r = self.re[k];
            let i = self.im[k];
            let c = self.cos_d[k];
            let s = self.sin_d[k];

            let next_r = r * c - i * s;
            let next_i = r * s + i * c;

            // Fast Taylor amplitude-preserving renormalization: 1.5 - 0.5 * (r^2 + i^2)
            let norm = 1.5 - 0.5 * (next_r * next_r + next_i * next_i);
            self.re[k] = next_r * norm;
            self.im[k] = next_i * norm;

            sum += self.im[k] * self.current_amps[k];
        }

        sum * level
    }

    /// Fill an output buffer.
    pub fn process_block(&mut self, output: &mut [f32]) {
        for sample in output.iter_mut() {
            *sample = self.next_sample();
        }
    }
}

impl Processor for AdditivePartialBank {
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
    fn recurrence_oscillator_stays_amplitude_stable_over_100k_samples() {
        let sr = 48_000.0;
        let mut bank = AdditivePartialBank::new(sr, 4);
        for k in 1..4 {
            bank.set_partial_amplitude(k, 0.0);
        }
        bank.set_partial_amplitude(0, 1.0);
        bank.set_level(1.0);
        bank.reset_frequency(440.0);
        bank.reset();

        for _ in 0..100_000 {
            let s = bank.next_sample();
            assert!(s.is_finite());
        }

        let mut peak = 0.0f32;
        let mut crossings = 0usize;
        let mut prev = bank.next_sample();
        for _ in 0..48_000 - 1 {
            let cur = bank.next_sample();
            peak = peak.max(cur.abs());
            if prev <= 0.0 && cur > 0.0 {
                crossings += 1;
            }
            prev = cur;
        }
        assert!((peak - 1.0).abs() < 0.02, "amplitude drifted: {peak}");
        assert!((crossings as f32 - 440.0).abs() < 2.0, "pitch: {crossings}");
    }

    #[test]
    fn tilt_and_odd_even_scaling_shape_spectrum() {
        let sr = 48_000.0;
        let measure_energy = |tilt_db: f32, even_scale: f32| -> f32 {
            let mut bank = AdditivePartialBank::new(sr, 16);
            bank.reset_frequency(200.0);
            bank.set_spectral_tilt_db(tilt_db);
            bank.set_odd_even_scale(1.0, even_scale);
            for _ in 0..4_800 {
                bank.next_sample();
            }
            let mut e = 0.0f32;
            for _ in 0..4_096 {
                let s = bank.next_sample();
                e += s * s;
            }
            e
        };
        let flat = measure_energy(0.0, 1.0);
        let dark = measure_energy(-12.0, 1.0);
        let odd_only = measure_energy(0.0, 0.0);
        assert!(dark < flat, "negative tilt should attenuate upper partials: {dark} vs {flat}");
        assert!(odd_only < flat, "muting even partials should reduce energy: {odd_only} vs {flat}");
    }

    #[test]
    fn formant_and_inharmonicity_work_and_stay_nyquist_safe() {
        let sr = 48_000.0;
        let mut bank = AdditivePartialBank::new(sr, 64);
        bank.reset_frequency(440.0);
        bank.set_inharmonicity(0.01);
        bank.set_formant(0, 1_500.0, 250.0, 9.0);
        for _ in 0..8_192 {
            let s = bank.next_sample();
            assert!(s.is_finite());
        }
    }

    #[test]
    fn extreme_nan_and_randomized_stress_stay_finite() {
        let sr = 48_000.0;
        let mut bank = AdditivePartialBank::new(sr, 32);
        bank.set_frequency(f32::NAN);
        bank.set_spectral_tilt_db(f32::INFINITY);
        bank.set_inharmonicity(f32::NEG_INFINITY);
        bank.set_level(f32::NAN);

        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0);
            if i % 256 == 0 {
                bank.set_frequency(50.0 + r * 3000.0);
                bank.set_spectral_tilt_db((r - 0.5) * 36.0);
            }
            let s = bank.next_sample();
            assert!(s.is_finite() && s.abs() < 64.0, "unstable at {i}: {s}");
        }
    }
}
