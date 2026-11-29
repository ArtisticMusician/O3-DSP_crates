//! Frequency-domain STFT compressor with Per-Bin, Bark, and Logarithmic banding.
//!
//! Computes per-band RMS energy in dBFS, applies a soft-knee downward compression
//! curve with attack/release envelope smoothing, maps band gains back to FFT bins
//! with configurable inter-bin smoothing and spectral tilt, and supports zero-allocation
//! runtime band-mode switching.

use crate::synthesis::math_utils::{db_to_linear_approx, linear_to_db_approx};
use crate::synthesis::spectral::{Complex, Fft};
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::TAU;

const MIN_FFT_SIZE: usize = 64;
const MAX_FFT_SIZE: usize = 8192;
const MAX_LOG_BANDS: usize = 64;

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

/// Frequency banding layout for [`SpectralCompressor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpectralBandMode {
    /// Every FFT bin has an independent detector and gain envelope.
    PerBin,
    /// Psychoacoustic 24-band Bark critical-band grouping.
    #[default]
    Bark,
    /// Geometrically spaced logarithmic bands (`num_log_bands` in `4..=64`).
    Logarithmic,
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

/// Real-time, zero-allocation frequency-domain STFT compressor.
#[derive(Debug, Clone)]
pub struct SpectralCompressor {
    sample_rate: f32,
    stft: StftOla,
    num_bins: usize,
    mag_scale: f32,

    band_mode: SpectralBandMode,
    num_log_bands: usize,
    active_bands: usize,
    band_start: Vec<usize>,
    band_end: Vec<usize>,
    band_env_db: Vec<f32>,

    bin_gain: Vec<f32>,
    work_gain: Vec<f32>,
    tilt_gains: Vec<f32>,

    threshold_db: f32,
    ratio: f32,
    ratio_slope: f32,
    knee_half_db: f32,
    knee_inv: f32,
    attack_coef: f32,
    release_coef: f32,
    makeup_linear: f32,
    inter_bin_smoothing: f32,
    tilt_db_per_octave: f32,
    avg_gr_db: f32,

    mix: ParameterSmoother,
    dry_buf: Vec<f32>,
    dry_mask: usize,
    dry_write: usize,
}

impl Default for SpectralCompressor {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SpectralCompressor {
    /// Create a Bark-banded spectral compressor (`1024`-sample FFT, `256`-sample hop).
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 1024, 256, SpectralBandMode::Bark)
    }

    /// Create a spectral compressor with explicit FFT size, hop size, and banding mode.
    pub fn with_config(
        sample_rate: f32,
        fft_size: usize,
        hop_size: usize,
        band_mode: SpectralBandMode,
    ) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let stft = StftOla::new(fft_size, hop_size);
        let num_bins = stft.size / 2 + 1;
        let mag_scale = 2.0 / stft.window_sum;
        let dry_cap = (stft.size * 2).next_power_of_two();

        let mut comp = Self {
            sample_rate: sr,
            stft,
            num_bins,
            mag_scale,
            band_mode,
            num_log_bands: 24,
            active_bands: 0,
            band_start: vec![0; num_bins],
            band_end: vec![0; num_bins],
            band_env_db: vec![0.0; num_bins],
            bin_gain: vec![1.0; num_bins],
            work_gain: vec![1.0; num_bins],
            tilt_gains: vec![1.0; num_bins],
            threshold_db: -24.0,
            ratio: 4.0,
            ratio_slope: 0.75,
            knee_half_db: 0.0,
            knee_inv: 0.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            makeup_linear: 1.0,
            inter_bin_smoothing: 0.25,
            tilt_db_per_octave: 0.0,
            avg_gr_db: 0.0,
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            dry_buf: vec![0.0; dry_cap],
            dry_mask: dry_cap - 1,
            dry_write: 0,
        };
        comp.set_knee_db(6.0);
        comp.set_attack_ms(10.0);
        comp.set_release_ms(120.0);
        comp.rebuild_bands();
        comp.rebuild_tilt();
        comp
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

    /// Number of active compression bands for the current mode.
    #[inline(always)]
    pub fn active_bands(&self) -> usize {
        self.active_bands
    }

    /// Mean gain reduction across active bands in dB (`<= 0.0`).
    #[inline(always)]
    pub fn average_gain_reduction_db(&self) -> f32 {
        self.avg_gr_db
    }

    /// Switch banding layout (`PerBin`, `Bark`, or `Logarithmic`) without heap allocation.
    pub fn set_band_mode(&mut self, mode: SpectralBandMode) {
        if self.band_mode != mode {
            self.band_mode = mode;
            self.rebuild_bands();
        }
    }

    /// Set number of bands used in [`SpectralBandMode::Logarithmic`] (`4..=64`).
    pub fn set_num_log_bands(&mut self, bands: usize) {
        self.num_log_bands = bands.clamp(4, MAX_LOG_BANDS);
        if self.band_mode == SpectralBandMode::Logarithmic {
            self.rebuild_bands();
        }
    }

    /// Set compression threshold in dBFS (`-96.0..=0.0`).
    pub fn set_threshold_db(&mut self, db: f32) {
        self.threshold_db = sanitize(db, -24.0, -96.0, 0.0);
    }

    /// Set compression ratio (`1.0..=20.0`).
    pub fn set_ratio(&mut self, ratio: f32) {
        let r = sanitize(ratio, 4.0, 1.0, 20.0);
        self.ratio = r;
        self.ratio_slope = 1.0 - 1.0 / r;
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

    /// Set attack time in ms (`0.5..=500.0`).
    pub fn set_attack_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 10.0, 0.5, 500.0) * 0.001).max(1e-4);
        let frame_rate = (self.sample_rate / self.stft.hop as f32).max(1.0);
        self.attack_coef = (-1.0 / (t * frame_rate)).exp();
    }

    /// Set release time in ms (`5.0..=2000.0`).
    pub fn set_release_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 120.0, 5.0, 2000.0) * 0.001).max(1e-4);
        let frame_rate = (self.sample_rate / self.stft.hop as f32).max(1.0);
        self.release_coef = (-1.0 / (t * frame_rate)).exp();
    }

    /// Set output makeup gain in dB (`-24.0..=24.0`).
    pub fn set_makeup_db(&mut self, db: f32) {
        self.makeup_linear = db_to_linear_approx(sanitize(db, 0.0, -24.0, 24.0));
    }

    /// Set inter-bin gain smoothing blend (`0.0..=1.0`).
    pub fn set_inter_bin_smoothing(&mut self, amount: f32) {
        self.inter_bin_smoothing = sanitize(amount, 0.25, 0.0, 1.0);
    }

    /// Set frequency-dependent threshold/output tilt in dB/octave around 1 kHz (`-6.0..=6.0`).
    pub fn set_tilt_db_per_octave(&mut self, tilt: f32) {
        self.tilt_db_per_octave = sanitize(tilt, 0.0, -6.0, 6.0);
        self.rebuild_tilt();
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear STFT and per-band envelope state.
    pub fn reset(&mut self) {
        self.stft.reset();
        self.band_env_db.fill(0.0);
        self.bin_gain.fill(1.0);
        self.work_gain.fill(1.0);
        self.avg_gr_db = 0.0;
        self.dry_buf.fill(0.0);
        self.dry_write = 0;
    }

    fn rebuild_tilt(&mut self) {
        let bin_hz = self.sample_rate / self.stft.size as f32;
        for k in 0..self.num_bins {
            let f = (k as f32 * bin_hz).max(20.0);
            let octaves = (f / 1000.0).log2();
            self.tilt_gains[k] = db_to_linear_approx(self.tilt_db_per_octave * octaves);
        }
    }

    fn rebuild_bands(&mut self) {
        let bins = self.num_bins;
        self.band_env_db.fill(0.0);
        match self.band_mode {
            SpectralBandMode::PerBin => {
                for k in 0..bins {
                    self.band_start[k] = k;
                    self.band_end[k] = k + 1;
                }
                self.active_bands = bins;
            }
            SpectralBandMode::Bark => {
                const BARK_EDGES_HZ: [f32; 25] = [
                    0.0, 100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0, 920.0, 1080.0, 1270.0,
                    1480.0, 1720.0, 2000.0, 2320.0, 2700.0, 3150.0, 3700.0, 4400.0, 5300.0,
                    6400.0, 7700.0, 9500.0, 12000.0, 24000.0,
                ];
                let bin_hz = self.sample_rate / self.stft.size as f32;
                let mut count = 0usize;
                let mut cursor = 0usize;
                for w in BARK_EDGES_HZ.windows(2) {
                    if cursor >= bins {
                        break;
                    }
                    let hi_bin = ((w[1] / bin_hz).round() as usize).clamp(cursor + 1, bins);
                    self.band_start[count] = cursor;
                    self.band_end[count] = hi_bin;
                    cursor = hi_bin;
                    count += 1;
                }
                if cursor < bins && count > 0 {
                    self.band_end[count - 1] = bins;
                }
                self.active_bands = count.max(1);
            }
            SpectralBandMode::Logarithmic => {
                let target_bands = self.num_log_bands.min(bins).max(1);
                let mut count = 0usize;
                let mut cursor = 0usize;
                let ratio = (bins as f32).powf(1.0 / target_bands as f32);
                for b in 0..target_bands {
                    if cursor >= bins {
                        break;
                    }
                    let next = if b + 1 == target_bands {
                        bins
                    } else {
                        (ratio.powi((b + 1) as i32).round() as usize).clamp(cursor + 1, bins)
                    };
                    self.band_start[count] = cursor;
                    self.band_end[count] = next;
                    cursor = next;
                    count += 1;
                }
                if cursor < bins && count > 0 {
                    self.band_end[count - 1] = bins;
                }
                self.active_bands = count.max(1);
            }
        }
    }

    #[inline(always)]
    fn compute_gr_db(&self, level_db: f32) -> f32 {
        let overshoot = level_db - self.threshold_db;
        if self.knee_half_db <= 0.0 {
            if overshoot <= 0.0 {
                0.0
            } else {
                -overshoot * self.ratio_slope
            }
        } else if overshoot <= -self.knee_half_db {
            0.0
        } else if overshoot >= self.knee_half_db {
            -overshoot * self.ratio_slope
        } else {
            let x = overshoot + self.knee_half_db;
            -(x * x) * self.knee_inv * self.ratio_slope
        }
    }

    fn process_frame(&mut self) {
        let bands = self.active_bands;
        let bins = self.num_bins;
        let mut sum_gr = 0.0f32;

        for b in 0..bands {
            let start = self.band_start[b];
            let end = self.band_end[b];
            let len = end.saturating_sub(start).max(1);
            let mut power = 0.0f32;
            for k in start..end {
                let c = self.stft.spectrum[k];
                let m = (c.re * c.re + c.im * c.im) * (self.mag_scale * self.mag_scale);
                power += m;
            }
            let rms_mag = (power / len as f32).sqrt();
            let level_db = linear_to_db_approx(rms_mag);
            let target_gr_db = self.compute_gr_db(level_db);

            let coef = if target_gr_db < self.band_env_db[b] {
                self.attack_coef
            } else {
                self.release_coef
            };
            let env_db = flush_denormal(target_gr_db + coef * (self.band_env_db[b] - target_gr_db));
            self.band_env_db[b] = env_db;
            sum_gr += env_db;

            let g = db_to_linear_approx(env_db);
            for k in start..end {
                self.bin_gain[k] = g;
            }
        }

        self.avg_gr_db = sum_gr / bands.max(1) as f32;

        if self.inter_bin_smoothing <= 1e-4 || bins < 3 {
            self.work_gain[..bins].copy_from_slice(&self.bin_gain[..bins]);
        } else {
            let s = self.inter_bin_smoothing;
            self.work_gain[0] =
                (1.0 - s) * self.bin_gain[0] + s * (0.75 * self.bin_gain[0] + 0.25 * self.bin_gain[1]);
            for k in 1..bins - 1 {
                let smoothed = 0.25 * self.bin_gain[k - 1]
                    + 0.5 * self.bin_gain[k]
                    + 0.25 * self.bin_gain[k + 1];
                self.work_gain[k] = (1.0 - s) * self.bin_gain[k] + s * smoothed;
            }
            self.work_gain[bins - 1] = (1.0 - s) * self.bin_gain[bins - 1]
                + s * (0.25 * self.bin_gain[bins - 2] + 0.75 * self.bin_gain[bins - 1]);
        }

        for k in 0..bins {
            let g = self.work_gain[k] * self.makeup_linear * self.tilt_gains[k];
            self.stft.spectrum[k].re *= g;
            self.stft.spectrum[k].im *= g;
        }
        mirror_real_spectrum(&mut self.stft.spectrum);
    }
}

impl Processor for SpectralCompressor {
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
        let mut comp = SpectralCompressor::new(48_000.0);
        for _ in 0..4096 {
            let y = comp.process_sample(0.0);
            assert!(y.is_finite() && y.abs() < 1e-12);
        }
        comp.reset();
        for _ in 0..4096 {
            let y = comp.process_sample(0.5);
            assert!(y.is_finite() && y.abs() <= 1.0);
        }
    }

    #[test]
    fn compresses_loud_tone_above_threshold() {
        let sr = 48_000.0;
        let mut comp = SpectralCompressor::with_config(sr, 512, 128, SpectralBandMode::PerBin);
        comp.set_threshold_db(-24.0);
        comp.set_ratio(8.0);
        comp.set_attack_ms(2.0);
        comp.set_release_ms(20.0);

        let mut out = Vec::with_capacity(8192);
        for i in 0..8192 {
            out.push(comp.process_sample(0.8 * (TAU * 1000.0 * i as f32 / sr).sin()));
        }
        let r_in = 0.8 * 0.7071;
        let r_out = rms(&out[4096..8192]);
        assert!(r_out < r_in * 0.6, "expected compression: in={r_in}, out={r_out}");
        assert!(comp.average_gain_reduction_db() < 0.0);
    }

    #[test]
    fn bark_band_independence_preserves_quiet_distant_band() {
        let sr = 48_000.0;
        let mut comp = SpectralCompressor::with_config(sr, 512, 128, SpectralBandMode::Bark);
        comp.set_threshold_db(-24.0);
        comp.set_ratio(10.0);
        comp.set_attack_ms(2.0);
        comp.set_inter_bin_smoothing(0.0);

        let f_low = 250.0;
        let f_high = 6000.0;
        let mut out = Vec::with_capacity(8192);
        for i in 0..8192 {
            let t = i as f32 / sr;
            let x = 0.8 * (TAU * f_low * t).sin() + 0.03 * (TAU * f_high * t).sin();
            out.push(comp.process_sample(x));
        }

        let tail = &out[4096..8192];
        let low_mag = tone_mag(tail, sr, f_low);
        let high_mag = tone_mag(tail, sr, f_high);
        assert!(low_mag < 0.35, "low band was not compressed: {low_mag}");
        assert!(high_mag > 0.022, "quiet high band was crushed: {high_mag}");
    }

    #[test]
    fn runtime_band_mode_switching_works_and_is_finite() {
        let sr = 48_000.0;
        let mut comp = SpectralCompressor::new(sr);
        for mode in [
            SpectralBandMode::PerBin,
            SpectralBandMode::Logarithmic,
            SpectralBandMode::Bark,
        ] {
            comp.set_band_mode(mode);
            comp.set_num_log_bands(16);
            assert!(comp.active_bands() >= 1);
            for i in 0..1024 {
                let y = comp.process_sample((TAU * 440.0 * i as f32 / sr).sin() * 0.5);
                assert!(y.is_finite());
            }
        }
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut comp = SpectralCompressor::new(48_000.0);
        comp.set_threshold_db(f32::NAN);
        comp.set_ratio(f32::INFINITY);
        comp.set_knee_db(f32::NAN);
        comp.set_attack_ms(f32::NAN);
        comp.set_release_ms(f32::NAN);
        comp.set_makeup_db(f32::NAN);
        comp.set_inter_bin_smoothing(f32::NAN);
        comp.set_tilt_db_per_octave(f32::NAN);
        comp.set_mix(f32::NAN);

        let mut seed = 0xDEAD_BEEF_9988_7766u64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let s = if i % 151 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            let y = comp.process_sample(s);
            assert!(y.is_finite(), "non-finite output at {i}: {y}");
        }
    }
}
