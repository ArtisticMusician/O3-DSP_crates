//! STFT spectral noise reduction / spectral subtraction with noise-profile capture.
//!
//! Captures a broadband or tonal noise power profile from a noise-only passage
//! (either streaming via `start_capture()`/`stop_capture()` or offline-style via
//! `capture_noise_block()`), then applies Ephraim-Malah decision-directed SNR
//! estimation combined with over-subtracted spectral subtraction, spectral flooring,
//! and 3-bin musical-noise smoothing.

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
        let window = (0..size)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / size as f32).cos())
            .collect();
        let ola_size = (4 * size).next_power_of_two();
        Self {
            fft: Fft::new(size),
            size,
            hop,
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

/// Real-time, zero-allocation STFT spectral noise reducer.
#[derive(Debug, Clone)]
pub struct SpectralNoiseReducer {
    sample_rate: f32,
    stft: StftOla,
    num_bins: usize,

    capturing: bool,
    captured_frames: usize,
    has_profile: bool,
    noise_power: Vec<f32>,
    noise_profile: Vec<f32>,
    prev_clean_mag: Vec<f32>,
    bin_gain: Vec<f32>,
    work_gain: Vec<f32>,

    oversubtraction: f32,
    spectral_floor: f32,
    reduction_amount: f32,
    smoothing: f32,
    residual_listen: bool,

    mix: ParameterSmoother,
    dry_buf: Vec<f32>,
    dry_mask: usize,
    dry_write: usize,
}

impl Default for SpectralNoiseReducer {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SpectralNoiseReducer {
    /// Create a spectral noise reducer (`1024`-sample FFT, `256`-sample hop).
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 1024, 256)
    }

    /// Create a spectral noise reducer with explicit FFT and hop sizes.
    pub fn with_config(sample_rate: f32, fft_size: usize, hop_size: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let stft = StftOla::new(fft_size, hop_size);
        let num_bins = stft.size / 2 + 1;
        let dry_cap = (stft.size * 2).next_power_of_two();

        Self {
            sample_rate: sr,
            stft,
            num_bins,
            capturing: false,
            captured_frames: 0,
            has_profile: false,
            noise_power: vec![0.0; num_bins],
            noise_profile: vec![0.0; num_bins],
            prev_clean_mag: vec![0.0; num_bins],
            bin_gain: vec![1.0; num_bins],
            work_gain: vec![1.0; num_bins],
            oversubtraction: 2.0,
            spectral_floor: 0.02,
            reduction_amount: 1.0,
            smoothing: 0.8,
            residual_listen: false,
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            dry_buf: vec![0.0; dry_cap],
            dry_mask: dry_cap - 1,
            dry_write: 0,
        }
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

    /// Whether streaming noise profile capture is currently active.
    #[inline(always)]
    pub fn is_capturing(&self) -> bool {
        self.capturing
    }

    /// Number of analysis frames accumulated into the current noise profile.
    #[inline(always)]
    pub fn captured_frames(&self) -> usize {
        self.captured_frames
    }

    /// Whether a valid noise profile is loaded.
    #[inline(always)]
    pub fn has_noise_profile(&self) -> bool {
        self.has_profile
    }

    /// Begin capturing a fresh noise profile from incoming audio.
    pub fn start_capture(&mut self) {
        self.capturing = true;
        self.captured_frames = 0;
        self.has_profile = false;
        self.noise_power.fill(0.0);
        self.noise_profile.fill(0.0);
    }

    /// Finish capturing and lock in the accumulated noise profile.
    pub fn stop_capture(&mut self) {
        self.capturing = false;
        if self.captured_frames > 0 {
            self.has_profile = true;
        }
    }

    /// Capture a noise-only audio slice directly into the noise profile.
    pub fn capture_noise_block(&mut self, noise_samples: &[f32]) {
        self.start_capture();
        self.stft.reset();
        for &sample in noise_samples {
            let _ = self.stft.push_sample(sanitize_sample(sample));
            while self.stft.frame_ready() {
                self.stft.analyze();
                self.accumulate_noise_frame();
            }
        }
        self.stop_capture();
        self.stft.reset();
    }

    /// Load an explicit per-bin magnitude noise profile (`0..=fft_size/2`).
    pub fn set_noise_profile(&mut self, magnitudes: &[f32]) {
        let n = magnitudes.len().min(self.num_bins);
        self.noise_profile.fill(0.0);
        self.noise_power.fill(0.0);
        for k in 0..n {
            let m = sanitize(magnitudes[k], 0.0, 0.0, 1e6);
            self.noise_profile[k] = m;
            self.noise_power[k] = m * m;
        }
        self.captured_frames = if n > 0 { 1 } else { 0 };
        self.has_profile = n > 0;
        self.capturing = false;
    }

    /// Read-only view of the captured per-bin magnitude noise profile.
    pub fn noise_profile(&self) -> &[f32] {
        &self.noise_profile
    }

    /// Clear the captured noise profile.
    pub fn clear_noise_profile(&mut self) {
        self.capturing = false;
        self.captured_frames = 0;
        self.has_profile = false;
        self.noise_power.fill(0.0);
        self.noise_profile.fill(0.0);
    }

    /// Set spectral over-subtraction factor (`0.5..=6.0`, default `2.0`).
    pub fn set_oversubtraction(&mut self, alpha: f32) {
        self.oversubtraction = sanitize(alpha, 2.0, 0.5, 6.0);
    }

    /// Set minimum linear spectral floor (`0.001..=0.5`, default `0.02`).
    pub fn set_spectral_floor(&mut self, beta: f32) {
        self.spectral_floor = sanitize(beta, 0.02, 0.001, 0.5);
    }

    /// Set overall noise reduction strength (`0.0..=1.0`, default `1.0`).
    pub fn set_reduction_amount(&mut self, amount: f32) {
        self.reduction_amount = sanitize(amount, 1.0, 0.0, 1.0);
    }

    /// Set decision-directed / musical-noise smoothing (`0.0..=0.98`, default `0.8`).
    pub fn set_smoothing(&mut self, smoothing: f32) {
        self.smoothing = sanitize(smoothing, 0.8, 0.0, 0.98);
    }

    /// Enable or disable residual-only listening (outputs removed noise).
    pub fn set_residual_listen(&mut self, enabled: bool) {
        self.residual_listen = enabled;
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear STFT and temporal smoothing state (keeps captured noise profile).
    pub fn reset(&mut self) {
        self.stft.reset();
        self.prev_clean_mag.fill(0.0);
        self.bin_gain.fill(1.0);
        self.work_gain.fill(1.0);
        self.dry_buf.fill(0.0);
        self.dry_write = 0;
    }

    fn accumulate_noise_frame(&mut self) {
        self.captured_frames += 1;
        let inv_n = 1.0 / self.captured_frames as f32;
        for k in 0..self.num_bins {
            let c = self.stft.spectrum[k];
            let p = c.re * c.re + c.im * c.im;
            self.noise_power[k] += (p - self.noise_power[k]) * inv_n;
            self.noise_profile[k] = self.noise_power[k].max(0.0).sqrt();
        }
        self.has_profile = true;
    }

    fn process_frame(&mut self) {
        if self.capturing {
            self.accumulate_noise_frame();
            return;
        }
        if !self.has_profile {
            return;
        }

        let bins = self.num_bins;
        let alpha = self.oversubtraction;
        let beta = self.spectral_floor;
        let sm = self.smoothing;

        for k in 0..bins {
            let c = self.stft.spectrum[k];
            let y_pow = c.re * c.re + c.im * c.im;
            let n_pow = self.noise_power[k].max(1e-12);

            let gamma = y_pow / n_pow;
            let prev_snr = (self.prev_clean_mag[k] * self.prev_clean_mag[k]) / n_pow;
            let xi = sm * prev_snr + (1.0 - sm) * (gamma - 1.0).max(0.0);

            let sub_gain = if y_pow > 1e-12 {
                ((y_pow - alpha * n_pow).max(0.0) / y_pow).sqrt()
            } else {
                beta
            };
            let wiener_gain = xi / (xi + alpha.max(0.5));
            let raw_gain = (0.5 * (sub_gain + wiener_gain)).clamp(beta, 1.0);
            self.bin_gain[k] = flush_denormal(raw_gain);
        }

        // Musical-noise suppression via 3-bin spectral gain smoothing.
        if bins >= 3 {
            let f_blend = sm * 0.5;
            self.work_gain[0] = self.bin_gain[0];
            for k in 1..bins - 1 {
                let avg = 0.25 * self.bin_gain[k - 1]
                    + 0.5 * self.bin_gain[k]
                    + 0.25 * self.bin_gain[k + 1];
                self.work_gain[k] = self.bin_gain[k] + f_blend * (avg - self.bin_gain[k]);
            }
            self.work_gain[bins - 1] = self.bin_gain[bins - 1];
        } else {
            self.work_gain[..bins].copy_from_slice(&self.bin_gain[..bins]);
        }

        for k in 0..bins {
            let g_clean = 1.0 - self.reduction_amount * (1.0 - self.work_gain[k]);
            let c = self.stft.spectrum[k];
            self.prev_clean_mag[k] = flush_denormal(c.magnitude() * g_clean);

            let g = if self.residual_listen {
                (1.0 - g_clean).max(0.0)
            } else {
                g_clean
            };
            self.stft.spectrum[k].re *= g;
            self.stft.spectrum[k].im *= g;
        }

        mirror_real_spectrum(&mut self.stft.spectrum);
    }
}

impl Processor for SpectralNoiseReducer {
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

    fn lcg_noise(len: usize, amp: f32) -> Vec<f32> {
        let mut seed = 0x9876_5432_10FE_DCBAu64;
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0;
                u * amp
            })
            .collect()
    }

    #[test]
    fn silence_and_dc_stay_finite() {
        let mut nr = SpectralNoiseReducer::new(48_000.0);
        for _ in 0..4096 {
            let y = nr.process_sample(0.0);
            assert!(y.is_finite() && y.abs() < 1e-12);
        }
    }

    #[test]
    fn suppresses_captured_broadband_noise_and_improves_sine_snr() {
        let sr = 48_000.0;
        let mut nr = SpectralNoiseReducer::with_config(sr, 512, 128);
        let noise_ref = lcg_noise(4096, 0.15);
        nr.capture_noise_block(&noise_ref);
        assert!(nr.has_noise_profile());
        assert!(nr.captured_frames() > 10);

        nr.set_oversubtraction(2.5);
        nr.set_spectral_floor(0.02);
        nr.set_reduction_amount(1.0);

        // Test noise-only suppression
        let noise_test = lcg_noise(4096, 0.15);
        let mut noise_out = vec![0.0; 4096];
        for (i, &x) in noise_test.iter().enumerate() {
            noise_out[i] = nr.process_sample(x);
        }
        let in_noise_rms = rms(&noise_test[1024..]);
        let out_noise_rms = rms(&noise_out[1024..]);
        assert!(
            out_noise_rms < in_noise_rms * 0.25,
            "noise not suppressed enough: in={in_noise_rms}, out={out_noise_rms}"
        );

        // Test noisy sine preservation
        nr.reset();
        let mut noisy_out = vec![0.0; 6144];
        for i in 0..6144 {
            let s = 0.6 * (TAU * 1000.0 * i as f32 / sr).sin() + noise_test[i % noise_test.len()];
            noisy_out[i] = nr.process_sample(s);
        }
        let out_rms = rms(&noisy_out[2048..]);
        assert!(out_rms > 0.35, "tone was overly attenuated: {out_rms}");
    }

    #[test]
    fn spectral_floor_controls_residual_level() {
        let sr = 48_000.0;
        let noise = lcg_noise(4096, 0.2);

        let mut nr_low = SpectralNoiseReducer::with_config(sr, 512, 128);
        nr_low.capture_noise_block(&noise);
        nr_low.set_oversubtraction(4.0);
        nr_low.set_spectral_floor(0.01);

        let mut nr_high = SpectralNoiseReducer::with_config(sr, 512, 128);
        nr_high.capture_noise_block(&noise);
        nr_high.set_oversubtraction(4.0);
        nr_high.set_spectral_floor(0.5);

        let mut out_low = Vec::with_capacity(4096);
        let mut out_high = Vec::with_capacity(4096);
        for &x in &noise {
            out_low.push(nr_low.process_sample(x));
            out_high.push(nr_high.process_sample(x));
        }
        assert!(rms(&out_high[1024..]) > rms(&out_low[1024..]) * 3.0);
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut nr = SpectralNoiseReducer::new(48_000.0);
        nr.set_oversubtraction(f32::NAN);
        nr.set_spectral_floor(f32::INFINITY);
        nr.set_reduction_amount(f32::NEG_INFINITY);
        nr.set_smoothing(f32::NAN);
        nr.set_mix(f32::NAN);

        let mut seed = 0xABCD_1234_5678_90EFu64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let s = if i % 163 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            let y = nr.process_sample(s);
            assert!(y.is_finite(), "non-finite output at {i}: {y}");
        }
    }
}
