//! Per-bin STFT spectral delay with frequency-tilted delay times, feedback, and damping.
//!
//! Pre-allocates a circular table of complex STFT frames at construction. Each FFT
//! bin reads from its own fractional frame delay with phase-aligned linear interpolation,
//! feeds back through per-bin feedback and frequency-dependent damping, and blends
//! with a latency-aligned dry path.

use crate::synthesis::spectral::{Complex, Fft};
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::TAU;

const MIN_FFT_SIZE: usize = 64;
const MAX_FFT_SIZE: usize = 8192;
const MAX_DELAY_FRAMES: usize = 512;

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

/// Frequency-axis delay tilt curve for [`SpectralDelay`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DelayTiltCurve {
    /// Delay scales linearly from bin 0 to Nyquist.
    #[default]
    Linear,
    /// Delay concentrates toward higher frequencies (`u^2`).
    Exponential,
    /// Delay rises rapidly in lower octaves (`log2` mapping).
    Logarithmic,
    /// Inverted linear slope (`1 - u`), delaying lows more than highs when `tilt_ms > 0`.
    InverseLinear,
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

/// Real-time, zero-allocation per-bin STFT spectral delay.
#[derive(Debug, Clone)]
pub struct SpectralDelay {
    sample_rate: f32,
    stft: StftOla,
    num_bins: usize,
    max_delay_ms: f32,
    max_frames: usize,

    delay_buf: Vec<Complex>,
    write_frame: usize,

    bin_delay_frames: Vec<f32>,
    bin_feedback: Vec<f32>,
    bin_damp: Vec<f32>,
    phase_rot_re: Vec<f32>,
    phase_rot_im: Vec<f32>,

    base_delay_ms: f32,
    tilt_ms: f32,
    tilt_curve: DelayTiltCurve,
    feedback: f32,
    damping: f32,

    mix: ParameterSmoother,
    dry_buf: Vec<f32>,
    dry_mask: usize,
    dry_write: usize,
}

impl Default for SpectralDelay {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SpectralDelay {
    /// Create a spectral delay (`1024`-sample FFT, `256`-sample hop, `2000 ms` max delay).
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 1024, 256, 2000.0)
    }

    /// Create a spectral delay with explicit FFT size, hop size, and maximum delay in ms.
    pub fn with_config(
        sample_rate: f32,
        fft_size: usize,
        hop_size: usize,
        max_delay_ms: f32,
    ) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let stft = StftOla::new(fft_size, hop_size);
        let num_bins = stft.size / 2 + 1;
        let max_ms = sanitize(max_delay_ms, 2000.0, 20.0, 10_000.0);
        let max_frames = ((max_ms * 0.001 * sr / stft.hop as f32).ceil() as usize + 2)
            .clamp(4, MAX_DELAY_FRAMES);
        let actual_max_ms = (max_frames.saturating_sub(2) as f32 * stft.hop as f32 * 1000.0) / sr;
        let dry_cap = (stft.size * 2).next_power_of_two();

        let mut phase_rot_re = vec![1.0; num_bins];
        let mut phase_rot_im = vec![0.0; num_bins];
        for k in 0..num_bins {
            let adv = TAU * k as f32 * stft.hop as f32 / stft.size as f32;
            phase_rot_re[k] = adv.cos();
            phase_rot_im[k] = adv.sin();
        }

        let mut sd = Self {
            sample_rate: sr,
            stft,
            num_bins,
            max_delay_ms: actual_max_ms.max(20.0),
            max_frames,
            delay_buf: vec![Complex::zero(); max_frames * num_bins],
            write_frame: 0,
            bin_delay_frames: vec![0.0; num_bins],
            bin_feedback: vec![0.45; num_bins],
            bin_damp: vec![1.0; num_bins],
            phase_rot_re,
            phase_rot_im,
            base_delay_ms: 120.0_f32.min(actual_max_ms),
            tilt_ms: 240.0_f32.min(actual_max_ms),
            tilt_curve: DelayTiltCurve::Linear,
            feedback: 0.45,
            damping: 0.25,
            mix: ParameterSmoother::new(sr, 10.0, 0.5),
            dry_buf: vec![0.0; dry_cap],
            dry_mask: dry_cap - 1,
            dry_write: 0,
        };
        sd.rebuild_delays();
        sd.rebuild_damping();
        sd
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

    /// Maximum supported delay time in milliseconds.
    #[inline(always)]
    pub fn max_delay_ms(&self) -> f32 {
        self.max_delay_ms
    }

    /// Algorithmic STFT latency in samples.
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        self.stft.size.saturating_sub(1)
    }

    /// Effective delay time in milliseconds for `bin`.
    #[inline]
    pub fn bin_delay_ms(&self, bin: usize) -> f32 {
        let frames = self.bin_delay_frames.get(bin).copied().unwrap_or(0.0);
        frames * self.stft.hop as f32 * 1000.0 / self.sample_rate
    }

    /// Set base delay time in milliseconds (`0.0..=max_delay_ms`).
    pub fn set_base_delay_ms(&mut self, ms: f32) {
        self.base_delay_ms = sanitize(ms, 120.0, 0.0, self.max_delay_ms);
        self.rebuild_delays();
    }

    /// Set frequency-axis delay tilt offset in milliseconds (`-max_delay_ms..=max_delay_ms`).
    pub fn set_tilt_ms(&mut self, tilt_ms: f32) {
        self.tilt_ms = sanitize(tilt_ms, 0.0, -self.max_delay_ms, self.max_delay_ms);
        self.rebuild_delays();
    }

    /// Set frequency-axis delay tilt curve.
    pub fn set_tilt_curve(&mut self, curve: DelayTiltCurve) {
        self.tilt_curve = curve;
        self.rebuild_delays();
    }

    /// Override delay time in milliseconds for a single FFT bin.
    pub fn set_bin_delay_ms(&mut self, bin: usize, ms: f32) {
        if let Some(slot) = self.bin_delay_frames.get_mut(bin) {
            let clamped = sanitize(ms, 0.0, 0.0, self.max_delay_ms);
            let max_f = (self.max_frames - 2) as f32;
            *slot = (clamped * 0.001 * self.sample_rate / self.stft.hop as f32).clamp(0.0, max_f);
        }
    }

    /// Override feedback for a single FFT bin (`0.0..=0.95`).
    pub fn set_bin_feedback(&mut self, bin: usize, fb: f32) {
        if let Some(slot) = self.bin_feedback.get_mut(bin) {
            *slot = sanitize(fb, self.feedback, 0.0, 0.95);
        }
    }

    /// Set global feedback across all bins (`0.0..=0.95`).
    pub fn set_feedback(&mut self, feedback: f32) {
        self.feedback = sanitize(feedback, 0.45, 0.0, 0.95);
        self.bin_feedback.fill(self.feedback);
    }

    /// Set high-frequency feedback damping (`0.0..=1.0`).
    pub fn set_damping(&mut self, damping: f32) {
        self.damping = sanitize(damping, 0.25, 0.0, 1.0);
        self.rebuild_damping();
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.5, 0.0, 1.0));
    }

    /// Clear STFT and circular spectral delay buffers.
    pub fn reset(&mut self) {
        self.stft.reset();
        self.delay_buf.fill(Complex::zero());
        self.write_frame = 0;
        self.dry_buf.fill(0.0);
        self.dry_write = 0;
    }

    fn rebuild_delays(&mut self) {
        let bins = self.num_bins;
        let denom = (bins - 1).max(1) as f32;
        let max_f = (self.max_frames - 2) as f32;
        let ms_to_frames = 0.001 * self.sample_rate / self.stft.hop as f32;

        for k in 0..bins {
            let u = k as f32 / denom;
            let shaped = match self.tilt_curve {
                DelayTiltCurve::Linear => u,
                DelayTiltCurve::Exponential => u * u,
                DelayTiltCurve::Logarithmic => (1.0 + 31.0 * u).log2() / 5.0,
                DelayTiltCurve::InverseLinear => 1.0 - u,
            };
            let ms = (self.base_delay_ms + self.tilt_ms * shaped).clamp(0.0, self.max_delay_ms);
            self.bin_delay_frames[k] = (ms * ms_to_frames).clamp(0.0, max_f);
        }
    }

    fn rebuild_damping(&mut self) {
        let bins = self.num_bins;
        let denom = (bins - 1).max(1) as f32;
        for k in 0..bins {
            let u = k as f32 / denom;
            self.bin_damp[k] = (1.0 - self.damping * u * 0.85).clamp(0.1, 1.0);
        }
    }

    fn process_frame(&mut self) {
        let bins = self.num_bins;
        let max_frames = self.max_frames;
        let max_mag = self.stft.size as f32 * 4.0;
        let w_base = self.write_frame * bins;

        for k in 0..bins {
            let in_c = self.stft.spectrum[k];
            let d = self.bin_delay_frames[k];

            let delayed = if d < 1e-4 {
                in_c
            } else {
                let d0 = d.floor() as usize;
                let frac = d - d0 as f32;
                let f0 = (self.write_frame + max_frames - d0) % max_frames;
                let f1 = (self.write_frame + max_frames - (d0 + 1)) % max_frames;
                let c0 = self.delay_buf[f0 * bins + k];
                let c1 = self.delay_buf[f1 * bins + k];

                // Phase-align older frame c1 forward by one hop before interpolating.
                let pr = self.phase_rot_re[k];
                let pi = self.phase_rot_im[k];
                let c1_rot = Complex::new(c1.re * pr - c1.im * pi, c1.re * pi + c1.im * pr);
                Complex::new(
                    c0.re + (c1_rot.re - c0.re) * frac,
                    c0.im + (c1_rot.im - c0.im) * frac,
                )
            };

            let fb = self.bin_feedback[k] * self.bin_damp[k];
            let mut next_re = flush_denormal(in_c.re + delayed.re * fb);
            let mut next_im = flush_denormal(in_c.im + delayed.im * fb);
            let mag = (next_re * next_re + next_im * next_im).sqrt();
            if mag > max_mag {
                let s = max_mag / mag;
                next_re *= s;
                next_im *= s;
            }
            self.delay_buf[w_base + k] = Complex::new(next_re, next_im);

            self.stft.spectrum[k] = delayed;
        }

        self.write_frame = (self.write_frame + 1) % max_frames;
        mirror_real_spectrum(&mut self.stft.spectrum);
    }
}

impl Processor for SpectralDelay {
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

    #[test]
    fn silence_and_dc_stay_finite() {
        let mut sd = SpectralDelay::new(48_000.0);
        for _ in 0..4096 {
            let y = sd.process_sample(0.0);
            assert!(y.is_finite() && y.abs() < 1e-12);
        }
        sd.reset();
        for _ in 0..4096 {
            let y = sd.process_sample(0.5);
            assert!(y.is_finite());
        }
    }

    #[test]
    fn frequency_tilted_delay_separates_low_and_high_bursts() {
        let sr = 48_000.0;
        let mut sd = SpectralDelay::with_config(sr, 512, 128, 1000.0);
        sd.set_base_delay_ms(40.0);
        sd.set_tilt_ms(300.0);
        sd.set_tilt_curve(DelayTiltCurve::Linear);
        sd.set_feedback(0.0);
        sd.set_mix(1.0);

        // Low tone at 500 Hz, high tone at 18 kHz
        let mut out_low = vec![0.0f32; 24_000];
        let mut out_high = vec![0.0f32; 24_000];

        for i in 0..24_000 {
            let x_l = if i < 1024 {
                (TAU * 500.0 * i as f32 / sr).sin()
            } else {
                0.0
            };
            out_low[i] = sd.process_sample(x_l);
        }
        sd.reset();
        for i in 0..24_000 {
            let x_h = if i < 1024 {
                (TAU * 18_000.0 * i as f32 / sr).sin()
            } else {
                0.0
            };
            out_high[i] = sd.process_sample(x_h);
        }

        let peak_idx = |buf: &[f32]| -> usize {
            buf.iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
                .unwrap()
                .0
        };
        let low_peak = peak_idx(&out_low);
        let high_peak = peak_idx(&out_high);
        assert!(
            high_peak > low_peak + 4000,
            "expected high freq burst to arrive much later: low={low_peak}, high={high_peak}"
        );
    }

    #[test]
    fn feedback_creates_echo_tail_and_stays_bounded_at_max() {
        let sr = 48_000.0;
        let mut sd = SpectralDelay::with_config(sr, 512, 128, 500.0);
        sd.set_base_delay_ms(60.0);
        sd.set_tilt_ms(0.0);
        sd.set_feedback(0.95);
        sd.set_damping(0.2);
        sd.set_mix(1.0);

        let mut out = Vec::with_capacity(24_000);
        for i in 0..24_000 {
            let x = if i < 512 {
                (TAU * 1000.0 * i as f32 / sr).sin() * 0.5
            } else {
                0.0
            };
            let y = sd.process_sample(x);
            assert!(y.is_finite() && y.abs() < 10.0);
            out.push(y);
        }
        assert!(rms(&out[8000..12_000]) > 0.01, "expected feedback tail");
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut sd = SpectralDelay::new(48_000.0);
        sd.set_base_delay_ms(f32::NAN);
        sd.set_tilt_ms(f32::INFINITY);
        sd.set_feedback(f32::NAN);
        sd.set_damping(f32::NEG_INFINITY);
        sd.set_mix(f32::NAN);

        let mut seed = 0x5555_AAAA_1234_9876u64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let s = if i % 191 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            let y = sd.process_sample(s);
            assert!(y.is_finite(), "non-finite output at {i}: {y}");
        }
    }
}
