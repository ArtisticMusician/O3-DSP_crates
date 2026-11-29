//! Per-bin STFT spectral gate and downward expander.
//!
//! Computes normalized per-bin level in dBFS, applies a soft-knee downward
//! expansion curve with hysteresis and floor attenuation, smooths gain changes
//! across time (attack/release) and frequency (optional adjacent-bin boxcar),
//! and supports inverted residual listening.

use crate::synthesis::math_utils::{db_to_linear_approx, linear_to_db_approx};
use crate::synthesis::spectral::{Complex, Fft};
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::TAU;

const MIN_FFT_SIZE: usize = 64;
const MAX_FFT_SIZE: usize = 8192;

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

#[inline(always)]
fn mirror_real_spectrum(spectrum: &mut [Complex]) {
    let size = spectrum.len();
    if size < 4 {
        return;
    }
    spectrum[0].im = 0.0;
    spectrum[size / 2].im = 0.0;
    for bin in 1..size / 2 {
        let lower = spectrum[bin];
        spectrum[size - bin] = Complex::new(lower.re, -lower.im);
    }
}

#[derive(Debug, Clone)]
struct StftOla {
    fft: Fft,
    size: usize,
    hop: usize,
    window: Vec<f32>,
    window_sum: f32,
    input: Vec<f32>,
    read_pos: usize,
    count: usize,
    spectrum: Vec<Complex>,
    ola: Vec<f32>,
    norm: Vec<f32>,
    ola_mask: usize,
    write_abs: u64,
    emit_abs: u64,
}

impl StftOla {
    fn new(fft_size: usize, hop_size: usize) -> Self {
        let size = fft_size
            .clamp(MIN_FFT_SIZE, MAX_FFT_SIZE)
            .next_power_of_two()
            .min(MAX_FFT_SIZE);
        let hop = hop_size.clamp(1, size);
        let window: Vec<f32> = (0..size)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / size as f32).cos())
            .collect();
        let window_sum = window.iter().sum::<f32>().max(1.0);
        let ola_size = (4 * size).next_power_of_two();
        Self {
            fft: Fft::new(size),
            size,
            hop,
            window,
            window_sum,
            input: vec![0.0; size],
            read_pos: 0,
            count: 0,
            spectrum: vec![Complex::zero(); size],
            ola: vec![0.0; ola_size],
            norm: vec![0.0; ola_size],
            ola_mask: ola_size - 1,
            write_abs: 0,
            emit_abs: 0,
        }
    }

    #[inline(always)]
    fn push_sample(&mut self, sample: f32) -> bool {
        if self.count == self.size {
            return false;
        }
        let idx = (self.read_pos + self.count) & (self.size - 1);
        self.input[idx] = sample;
        self.count += 1;
        true
    }

    #[inline(always)]
    fn frame_ready(&self) -> bool {
        self.count == self.size
    }

    #[inline(always)]
    fn can_synthesize(&self, hop: usize) -> bool {
        let backlog = self.write_abs.saturating_sub(self.emit_abs);
        backlog + self.size as u64 + hop as u64 <= self.ola.len() as u64
    }

    fn analyze(&mut self) -> bool {
        if self.count < self.size {
            return false;
        }
        for i in 0..self.size {
            let s = self.input[(self.read_pos + i) & (self.size - 1)];
            self.spectrum[i] = Complex::new(s * self.window[i], 0.0);
        }
        self.fft.forward(&mut self.spectrum);
        self.read_pos = (self.read_pos + self.hop) & (self.size - 1);
        self.count -= self.hop;
        true
    }

    fn synthesize(&mut self) -> bool {
        if !self.can_synthesize(self.hop) {
            return false;
        }
        self.fft.inverse(&mut self.spectrum);
        for i in 0..self.size {
            let slot = ((self.write_abs + i as u64) as usize) & self.ola_mask;
            let w = self.window[i];
            self.ola[slot] += self.spectrum[i].re * w;
            self.norm[slot] += w * w;
        }
        self.write_abs += self.hop as u64;
        true
    }

    #[inline]
    fn pull_output(&mut self) -> Option<f32> {
        if self.emit_abs >= self.write_abs {
            return None;
        }
        let slot = (self.emit_abs as usize) & self.ola_mask;
        let normalizer = self.norm[slot].max(0.25);
        let out = self.ola[slot] / normalizer;
        self.ola[slot] = 0.0;
        self.norm[slot] = 0.0;
        self.emit_abs += 1;
        Some(out)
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
    }
}

/// Real-time, zero-allocation per-bin STFT spectral gate and downward expander.
#[derive(Debug, Clone)]
pub struct SpectralGateExpander {
    sample_rate: f32,
    stft: StftOla,
    num_bins: usize,
    mag_scale: f32,

    threshold_db: f32,
    ratio: f32,
    floor_db: f32,
    knee_half_db: f32,
    knee_inv: f32,
    hysteresis_db: f32,
    attack_coef: f32,
    release_coef: f32,
    freq_smooth_bins: usize,
    invert: bool,

    bin_open: Vec<bool>,
    bin_gain: Vec<f32>,
    work_gain: Vec<f32>,

    mix: ParameterSmoother,
    dry_buf: Vec<f32>,
    dry_mask: usize,
    dry_write: usize,
}

impl Default for SpectralGateExpander {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SpectralGateExpander {
    /// Create a spectral gate/expander (`1024`-sample FFT, `256`-sample hop).
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 1024, 256)
    }

    /// Create a spectral gate/expander with explicit FFT and hop sizes.
    pub fn with_config(sample_rate: f32, fft_size: usize, hop_size: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let stft = StftOla::new(fft_size, hop_size);
        let num_bins = stft.size / 2 + 1;
        let mag_scale = 2.0 / stft.window_sum;
        let dry_cap = (stft.size * 2).next_power_of_two();

        let mut gate = Self {
            sample_rate: sr,
            stft,
            num_bins,
            mag_scale,
            threshold_db: -36.0,
            ratio: 4.0,
            floor_db: -60.0,
            knee_half_db: 0.0,
            knee_inv: 0.0,
            hysteresis_db: 0.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            freq_smooth_bins: 1,
            invert: false,
            bin_open: vec![false; num_bins],
            bin_gain: vec![1.0; num_bins],
            work_gain: vec![1.0; num_bins],
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            dry_buf: vec![0.0; dry_cap],
            dry_mask: dry_cap - 1,
            dry_write: 0,
        };
        gate.set_knee_db(6.0);
        gate.set_attack_ms(5.0);
        gate.set_release_ms(80.0);
        gate
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// FFT frame size in samples.
    #[inline(always)]
    pub fn fft_size(&self) -> usize {
        self.stft.size
    }

    /// Hop size in samples.
    #[inline(always)]
    pub fn hop_size(&self) -> usize {
        self.stft.hop
    }

    /// Algorithmic STFT latency in samples.
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        self.stft.size.saturating_sub(1)
    }

    /// Current smoothed linear gain for `bin` (`0..=fft_size/2`).
    #[inline(always)]
    pub fn bin_gain(&self, bin: usize) -> f32 {
        self.bin_gain.get(bin).copied().unwrap_or(1.0)
    }

    /// Set gate/expander threshold in dBFS (`-120.0..=0.0`).
    pub fn set_threshold_db(&mut self, db: f32) {
        self.threshold_db = sanitize(db, -36.0, -120.0, 0.0);
    }

    /// Set downward expansion ratio (`1.0..=100.0`). Higher values behave like a hard gate.
    pub fn set_ratio(&mut self, ratio: f32) {
        self.ratio = sanitize(ratio, 4.0, 1.0, 100.0);
    }

    /// Set maximum floor attenuation in dB (`-120.0..=0.0`).
    pub fn set_floor_db(&mut self, db: f32) {
        self.floor_db = sanitize(db, -60.0, -120.0, 0.0);
    }

    /// Set soft-knee width in dB (`0.0..=24.0`). Zero gives a hard knee.
    pub fn set_knee_db(&mut self, knee_db: f32) {
        let width = sanitize(knee_db, 6.0, 0.0, 24.0);
        if width < 1e-5 {
            self.knee_half_db = 0.0;
            self.knee_inv = 0.0;
        } else {
            self.knee_half_db = width * 0.5;
            self.knee_inv = 1.0 / (2.0 * width);
        }
    }

    /// Set hysteresis band in dB (`0.0..=24.0`) to prevent chattering around threshold.
    pub fn set_hysteresis_db(&mut self, db: f32) {
        self.hysteresis_db = sanitize(db, 0.0, 0.0, 24.0);
    }

    /// Set bin opening attack time in ms (`0.1..=500.0`).
    pub fn set_attack_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 5.0, 0.1, 500.0) * 0.001).max(1e-4);
        let frame_rate = (self.sample_rate / self.stft.hop as f32).max(1.0);
        self.attack_coef = (-1.0 / (t * frame_rate)).exp();
    }

    /// Set bin closing release time in ms (`1.0..=2000.0`).
    pub fn set_release_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 80.0, 1.0, 2000.0) * 0.001).max(1e-4);
        let frame_rate = (self.sample_rate / self.stft.hop as f32).max(1.0);
        self.release_coef = (-1.0 / (t * frame_rate)).exp();
    }

    /// Set adjacent-bin frequency smoothing half-width (`0..=8`).
    pub fn set_freq_smoothing_bins(&mut self, radius: usize) {
        self.freq_smooth_bins = radius.min(8);
    }

    /// Enable or disable inverted mode (passes only attenuated spectral residual).
    pub fn set_invert(&mut self, invert: bool) {
        self.invert = invert;
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear STFT and per-bin gain state.
    pub fn reset(&mut self) {
        self.stft.reset();
        self.bin_open.fill(false);
        self.bin_gain.fill(1.0);
        self.work_gain.fill(1.0);
        self.dry_buf.fill(0.0);
        self.dry_write = 0;
    }

    #[inline(always)]
    fn compute_gain_db(&self, level_db: f32, thresh_db: f32) -> f32 {
        let slope = 1.0 - self.ratio;
        let diff = level_db - thresh_db;
        let gain_db = if self.knee_half_db <= 0.0 {
            if diff >= 0.0 {
                0.0
            } else {
                (-diff) * slope
            }
        } else if diff >= self.knee_half_db {
            0.0
        } else if diff <= -self.knee_half_db {
            (-diff) * slope
        } else {
            let x = self.knee_half_db - diff;
            x * x * self.knee_inv * slope
        };
        gain_db.max(self.floor_db).min(0.0)
    }

    fn process_frame(&mut self) {
        let bins = self.num_bins;
        for k in 0..bins {
            let mag = self.stft.spectrum[k].magnitude() * self.mag_scale;
            let level_db = linear_to_db_approx(mag);

            let eff_thresh = if self.bin_open[k] {
                self.threshold_db - self.hysteresis_db
            } else {
                self.threshold_db
            };
            self.bin_open[k] = level_db >= eff_thresh;

            let target_gain = db_to_linear_approx(self.compute_gain_db(level_db, eff_thresh));
            let coef = if target_gain > self.bin_gain[k] {
                self.attack_coef
            } else {
                self.release_coef
            };
            self.bin_gain[k] = flush_denormal(target_gain + coef * (self.bin_gain[k] - target_gain));
        }

        if self.freq_smooth_bins == 0 {
            self.work_gain[..bins].copy_from_slice(&self.bin_gain[..bins]);
        } else {
            let r = self.freq_smooth_bins;
            for k in 0..bins {
                let lo = k.saturating_sub(r);
                let hi = (k + r).min(bins - 1);
                let mut sum = 0.0;
                for j in lo..=hi {
                    sum += self.bin_gain[j];
                }
                self.work_gain[k] = sum / (hi - lo + 1) as f32;
            }
        }

        for k in 0..bins {
            let g = if self.invert {
                (1.0 - self.work_gain[k]).max(0.0)
            } else {
                self.work_gain[k]
            };
            self.stft.spectrum[k].re *= g;
            self.stft.spectrum[k].im *= g;
        }
        mirror_real_spectrum(&mut self.stft.spectrum);
    }
}

impl Processor for SpectralGateExpander {
    fn process_sample(&mut self, sample: f32) -> f32 {
        let x = sanitize_sample(sample);
        self.dry_buf[self.dry_write] = x;
        self.dry_write = (self.dry_write + 1) & self.dry_mask;

        let _ = self.stft.push_sample(x);
        while self.stft.frame_ready() {
            if !self.stft.can_synthesize(self.stft.hop) {
                break;
            }
            self.stft.analyze();
            self.process_frame();
            let _ = self.stft.synthesize();
        }

        let wet = self.stft.pull_output().unwrap_or(0.0);
        let delay = self.latency_samples();
        let dry_idx = (self.dry_write + self.dry_buf.len() - 1 - delay) & self.dry_mask;
        let dry = self.dry_buf[dry_idx];
        let mix = self.mix.process_sample();
        let out = dry + mix * (wet - dry);
        if out.is_finite() {
            flush_denormal(out)
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(xs: &[f32]) -> f32 {
        (xs.iter().map(|&x| x * x).sum::<f32>() / xs.len().max(1) as f32).sqrt()
    }

    fn tone_mag(signal: &[f32], sr: f32, freq: f32) -> f32 {
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (i, &s) in signal.iter().enumerate() {
            let angle = TAU * freq * i as f32 / sr;
            re += s * angle.cos();
            im -= s * angle.sin();
        }
        2.0 * (re * re + im * im).sqrt() / signal.len().max(1) as f32
    }

    #[test]
    fn silence_and_dc_stay_finite() {
        let mut gate = SpectralGateExpander::new(48_000.0);
        for _ in 0..4096 {
            let y = gate.process_sample(0.0);
            assert!(y.is_finite() && y.abs() < 1e-12);
        }
        gate.reset();
        for _ in 0..4096 {
            let y = gate.process_sample(0.5);
            assert!(y.is_finite() && y.abs() <= 1.0);
        }
    }

    #[test]
    fn attenuates_quiet_tone_while_preserving_loud_tone() {
        let sr = 48_000.0;
        let mut gate = SpectralGateExpander::with_config(sr, 512, 128);
        gate.set_threshold_db(-20.0);
        gate.set_ratio(16.0);
        gate.set_floor_db(-48.0);
        gate.set_knee_db(2.0);
        gate.set_attack_ms(1.0);
        gate.set_release_ms(10.0);
        gate.set_freq_smoothing_bins(0);

        let f_loud = 1000.0;
        let f_quiet = 5000.0;
        let mut out = Vec::with_capacity(8192);
        for i in 0..8192 {
            let t = i as f32 / sr;
            let x = 0.5 * (TAU * f_loud * t).sin() + 0.02 * (TAU * f_quiet * t).sin();
            out.push(gate.process_sample(x));
        }

        let tail = &out[4096..8192];
        let loud_mag = tone_mag(tail, sr, f_loud);
        let quiet_mag = tone_mag(tail, sr, f_quiet);
        assert!(loud_mag > 0.4, "loud tone was attenuated: {loud_mag}");
        assert!(quiet_mag < 0.005, "quiet tone was not gated: {quiet_mag}");
    }

    #[test]
    fn floor_attenuation_limits_maximum_cut() {
        let sr = 48_000.0;
        let mut gate = SpectralGateExpander::with_config(sr, 512, 128);
        gate.set_threshold_db(-6.0);
        gate.set_ratio(100.0);
        gate.set_floor_db(-12.0);
        gate.set_knee_db(0.0);
        gate.set_release_ms(5.0);

        let mut out = Vec::with_capacity(6144);
        for i in 0..6144 {
            out.push(gate.process_sample(0.05 * (TAU * 1000.0 * i as f32 / sr).sin()));
        }
        let r = rms(&out[3072..6144]);
        let expected_floor = 0.05 * 0.7071 * db_to_linear_approx(-12.0);
        assert!(
            r >= expected_floor * 0.65,
            "gate cut below floor: rms={r}, expected~={expected_floor}"
        );
    }

    #[test]
    fn invert_mode_passes_gated_signal_only() {
        let sr = 48_000.0;
        let mut gate = SpectralGateExpander::with_config(sr, 512, 128);
        gate.set_threshold_db(-30.0);
        gate.set_ratio(20.0);
        gate.set_floor_db(-60.0);
        gate.set_invert(true);
        gate.set_attack_ms(1.0);
        gate.set_release_ms(10.0);
        gate.set_freq_smoothing_bins(0);

        // Bin-centered sine at bin 16 (1500 Hz)
        let freq = 16.0 * sr / 512.0;
        let mut out = Vec::with_capacity(6144);
        for i in 0..6144 {
            out.push(gate.process_sample(0.5 * (TAU * freq * i as f32 / sr).sin()));
        }
        // Loud tone has gain ~1.0, so inverted (1.0 - 1.0) should be near zero.
        let r = rms(&out[3072..6144]);
        assert!(r < 0.02, "invert mode leaked loud tone above threshold: rms={r}");
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut gate = SpectralGateExpander::new(48_000.0);
        gate.set_threshold_db(f32::NAN);
        gate.set_ratio(f32::INFINITY);
        gate.set_floor_db(f32::NEG_INFINITY);
        gate.set_knee_db(f32::NAN);
        gate.set_hysteresis_db(f32::NAN);
        gate.set_attack_ms(f32::NAN);
        gate.set_release_ms(f32::NAN);
        gate.set_mix(f32::NAN);

        let mut seed = 0xCAFE_BABE_1234_5678u64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let s = if i % 199 == 0 {
                f32::INFINITY
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            let y = gate.process_sample(s);
            assert!(y.is_finite(), "non-finite output at {i}: {y}");
        }
    }
}
