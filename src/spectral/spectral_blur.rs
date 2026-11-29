//! STFT spectral blur / smear processor.
//!
//! Performs zero-allocation real-time temporal smoothing of STFT bin magnitudes
//! and phase-advance / complex-spectrum diffusion across neighboring frequency bins
//! using a normalized Gaussian kernel.

use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::spectral::{Complex, Fft};
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::TAU;

const MIN_FFT_SIZE: usize = 64;
const MAX_FFT_SIZE: usize = 8192;
const MAX_FREQ_BLUR_RADIUS: usize = 32;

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
fn wrap_phase(phase: f32) -> f32 {
    phase - TAU * (phase / TAU).round()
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

/// Phase synthesis strategy for [`SpectralBlur`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlurPhaseMode {
    /// Keep the instantaneous analysis phase of each frame.
    PreserveInput,
    /// Smoothly advance synthesis phase using temporally smoothed phase increments.
    #[default]
    SmoothPhaseAdvance,
    /// Blur real/imaginary complex components directly before magnitude/phase recombination.
    DiffuseComplex,
    /// Randomize phase by `phase_blur` amount for lush, reverberant smearing.
    Randomize,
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

/// Real-time, zero-allocation STFT spectral blur / smear processor.
#[derive(Debug, Clone)]
pub struct SpectralBlur {
    sample_rate: f32,
    stft: StftOla,
    num_bins: usize,

    time_blur: f32,
    freq_blur: f32,
    phase_blur: f32,
    phase_mode: BlurPhaseMode,

    kernel: [f32; MAX_FREQ_BLUR_RADIUS + 1],
    kernel_radius: usize,

    smooth_mag: Vec<f32>,
    work_mag: Vec<f32>,
    smooth_complex: Vec<Complex>,
    work_complex: Vec<Complex>,
    prev_ana_phase: Vec<f32>,
    smooth_phase_adv: Vec<f32>,
    synth_phase: Vec<f32>,
    first_frame: bool,

    output_gain: ParameterSmoother,
    mix: ParameterSmoother,
    dry_buf: Vec<f32>,
    dry_mask: usize,
    dry_write: usize,
    rng_state: u64,
}

impl Default for SpectralBlur {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SpectralBlur {
    /// Create a spectral blur processor (`1024`-sample FFT, `256`-sample hop).
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 1024, 256)
    }

    /// Create a spectral blur processor with explicit FFT and hop sizes.
    pub fn with_config(sample_rate: f32, fft_size: usize, hop_size: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let stft = StftOla::new(fft_size, hop_size);
        let num_bins = stft.size / 2 + 1;
        let dry_cap = (stft.size * 2).next_power_of_two();

        let mut blur = Self {
            sample_rate: sr,
            stft,
            num_bins,
            time_blur: 0.5,
            freq_blur: 0.0,
            phase_blur: 0.5,
            phase_mode: BlurPhaseMode::SmoothPhaseAdvance,
            kernel: [0.0; MAX_FREQ_BLUR_RADIUS + 1],
            kernel_radius: 0,
            smooth_mag: vec![0.0; num_bins],
            work_mag: vec![0.0; num_bins],
            smooth_complex: vec![Complex::zero(); num_bins],
            work_complex: vec![Complex::zero(); num_bins],
            prev_ana_phase: vec![0.0; num_bins],
            smooth_phase_adv: vec![0.0; num_bins],
            synth_phase: vec![0.0; num_bins],
            first_frame: true,
            output_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            dry_buf: vec![0.0; dry_cap],
            dry_mask: dry_cap - 1,
            dry_write: 0,
            rng_state: 0x9E37_79B9_7F4A_7C15,
        };
        blur.rebuild_kernel();
        blur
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

    /// Analysis/synthesis hop size in samples.
    #[inline(always)]
    pub fn hop_size(&self) -> usize {
        self.stft.hop
    }

    /// Algorithmic STFT latency in samples.
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        self.stft.size.saturating_sub(1)
    }

    /// Set temporal magnitude smoothing coefficient (`0.0` = no smear, `0.995` = long tail).
    pub fn set_time_blur(&mut self, amount: f32) {
        self.time_blur = sanitize(amount, 0.5, 0.0, 0.995);
    }

    /// Set frequency-axis Gaussian diffusion radius in bins (`0.0..=32.0`).
    pub fn set_freq_blur(&mut self, radius_bins: f32) {
        self.freq_blur = sanitize(radius_bins, 0.0, 0.0, MAX_FREQ_BLUR_RADIUS as f32);
        self.rebuild_kernel();
    }

    /// Set phase blur / randomization depth (`0.0..=1.0`).
    pub fn set_phase_blur(&mut self, amount: f32) {
        self.phase_blur = sanitize(amount, 0.5, 0.0, 1.0);
    }

    /// Select phase synthesis mode.
    pub fn set_phase_mode(&mut self, mode: BlurPhaseMode) {
        self.phase_mode = mode;
    }

    /// Set output makeup gain in dB (`-24.0..=24.0`).
    pub fn set_output_gain_db(&mut self, db: f32) {
        self.output_gain
            .set_target(db_to_linear_approx(sanitize(db, 0.0, -24.0, 24.0)));
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear all STFT and spectral blur state.
    pub fn reset(&mut self) {
        self.stft.reset();
        self.smooth_mag.fill(0.0);
        self.work_mag.fill(0.0);
        self.smooth_complex.fill(Complex::zero());
        self.work_complex.fill(Complex::zero());
        self.prev_ana_phase.fill(0.0);
        self.smooth_phase_adv.fill(0.0);
        self.synth_phase.fill(0.0);
        self.first_frame = true;
        self.dry_buf.fill(0.0);
        self.dry_write = 0;
    }

    fn rebuild_kernel(&mut self) {
        self.kernel.fill(0.0);
        if self.freq_blur <= 1e-4 {
            self.kernel_radius = 0;
            self.kernel[0] = 1.0;
            return;
        }
        let radius = (self.freq_blur.ceil() as usize).clamp(1, MAX_FREQ_BLUR_RADIUS);
        let sigma = (self.freq_blur * 0.5).max(0.35);
        let inv_2sig2 = 1.0 / (2.0 * sigma * sigma);
        let mut sum = 1.0f32;
        self.kernel[0] = 1.0;
        for d in 1..=radius {
            let w = (-((d * d) as f32) * inv_2sig2).exp();
            self.kernel[d] = w;
            sum += 2.0 * w;
        }
        let inv_sum = 1.0 / sum;
        for d in 0..=radius {
            self.kernel[d] *= inv_sum;
        }
        self.kernel_radius = radius;
    }

    #[inline(always)]
    fn next_bipolar(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) * (1.0 / 16_777_216.0);
        u * 2.0 - 1.0
    }

    fn process_frame(&mut self) {
        let bins = self.num_bins;
        let alpha_t = self.time_blur;
        let one_minus_t = 1.0 - alpha_t;
        let phase_alpha = self.phase_blur * 0.98;
        let hop_f = self.stft.hop as f32;
        let size_f = self.stft.size as f32;
        let first = self.first_frame;

        for k in 0..bins {
            let c = self.stft.spectrum[k];
            let mag = c.magnitude();
            let ana_phase = c.im.atan2(c.re);

            if first {
                self.smooth_mag[k] = mag;
                self.smooth_complex[k] = c;
                self.prev_ana_phase[k] = ana_phase;
                self.synth_phase[k] = ana_phase;
                self.smooth_phase_adv[k] = TAU * k as f32 * hop_f / size_f;
            } else {
                self.smooth_mag[k] = flush_denormal(alpha_t * self.smooth_mag[k] + one_minus_t * mag);
                self.smooth_complex[k] = Complex::new(
                    flush_denormal(alpha_t * self.smooth_complex[k].re + one_minus_t * c.re),
                    flush_denormal(alpha_t * self.smooth_complex[k].im + one_minus_t * c.im),
                );
                let expected = TAU * k as f32 * hop_f / size_f;
                let dev = wrap_phase(ana_phase - self.prev_ana_phase[k] - expected);
                let adv = expected + dev;
                self.smooth_phase_adv[k] =
                    phase_alpha * self.smooth_phase_adv[k] + (1.0 - phase_alpha) * adv;
                self.prev_ana_phase[k] = ana_phase;
            }
        }

        // Frequency-axis Gaussian diffusion on magnitudes.
        if self.kernel_radius == 0 {
            self.work_mag[..bins].copy_from_slice(&self.smooth_mag[..bins]);
        } else {
            let r = self.kernel_radius;
            for k in 0..bins {
                let mut acc = self.smooth_mag[k] * self.kernel[0];
                for d in 1..=r {
                    let w = self.kernel[d];
                    let left = if k >= d { self.smooth_mag[k - d] } else { self.smooth_mag[0] };
                    let right = if k + d < bins {
                        self.smooth_mag[k + d]
                    } else {
                        self.smooth_mag[bins - 1]
                    };
                    acc += w * (left + right);
                }
                self.work_mag[k] = acc;
            }
        }

        match self.phase_mode {
            BlurPhaseMode::PreserveInput => {
                for k in 0..bins {
                    let m = self.work_mag[k];
                    let p = self.prev_ana_phase[k];
                    self.stft.spectrum[k] = Complex::new(m * p.cos(), m * p.sin());
                }
            }
            BlurPhaseMode::SmoothPhaseAdvance => {
                for k in 0..bins {
                    let m = self.work_mag[k];
                    let p = if first {
                        self.prev_ana_phase[k]
                    } else {
                        let next_p = wrap_phase(self.synth_phase[k] + self.smooth_phase_adv[k]);
                        self.synth_phase[k] = next_p;
                        next_p
                    };
                    self.stft.spectrum[k] = Complex::new(m * p.cos(), m * p.sin());
                }
            }
            BlurPhaseMode::DiffuseComplex => {
                if self.kernel_radius == 0 {
                    self.work_complex[..bins].copy_from_slice(&self.smooth_complex[..bins]);
                } else {
                    let r = self.kernel_radius;
                    for k in 0..bins {
                        let mut re = self.smooth_complex[k].re * self.kernel[0];
                        let mut im = self.smooth_complex[k].im * self.kernel[0];
                        for d in 1..=r {
                            let w = self.kernel[d];
                            let left = if k >= d {
                                self.smooth_complex[k - d]
                            } else {
                                self.smooth_complex[0]
                            };
                            let right = if k + d < bins {
                                self.smooth_complex[k + d]
                            } else {
                                self.smooth_complex[bins - 1]
                            };
                            re += w * (left.re + right.re);
                            im += w * (left.im + right.im);
                        }
                        self.work_complex[k] = Complex::new(re, im);
                    }
                }
                for k in 0..bins {
                    let c = self.work_complex[k];
                    let cm = c.magnitude();
                    if cm > 1e-12 {
                        let scale = self.work_mag[k] / cm;
                        self.stft.spectrum[k] = Complex::new(c.re * scale, c.im * scale);
                    } else {
                        self.stft.spectrum[k] = Complex::zero();
                    }
                }
            }
            BlurPhaseMode::Randomize => {
                let jitter = self.phase_blur * std::f32::consts::PI;
                for k in 0..bins {
                    let m = self.work_mag[k];
                    let p = if k == 0 || k == bins - 1 {
                        self.prev_ana_phase[k]
                    } else {
                        let base = if first {
                            self.prev_ana_phase[k]
                        } else {
                            let next_p = wrap_phase(self.synth_phase[k] + self.smooth_phase_adv[k]);
                            self.synth_phase[k] = next_p;
                            next_p
                        };
                        wrap_phase(base + self.next_bipolar() * jitter)
                    };
                    self.stft.spectrum[k] = Complex::new(m * p.cos(), m * p.sin());
                }
            }
        }

        self.first_frame = false;
        mirror_real_spectrum(&mut self.stft.spectrum);
    }
}

impl Processor for SpectralBlur {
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

        let wet = self.stft.pull_output().unwrap_or(0.0) * self.output_gain.process_sample();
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
    fn silence_and_dc_stay_finite_and_bounded() {
        let mut blur = SpectralBlur::new(48_000.0);
        for _ in 0..4096 {
            let y = blur.process_sample(0.0);
            assert!(y.is_finite() && y.abs() < 1e-12);
        }
        blur.reset();
        for _ in 0..4096 {
            let y = blur.process_sample(0.5);
            assert!(y.is_finite() && y.abs() <= 1.0);
        }
    }

    #[test]
    fn zero_blur_preserve_phase_reconstructs_sine() {
        let sr = 48_000.0;
        let mut blur = SpectralBlur::with_config(sr, 512, 128);
        blur.set_time_blur(0.0);
        blur.set_freq_blur(0.0);
        blur.set_phase_mode(BlurPhaseMode::PreserveInput);

        let input: Vec<f32> = (0..4096)
            .map(|i| (TAU * 440.0 * i as f32 / sr).sin() * 0.5)
            .collect();
        let mut output = vec![0.0; input.len()];
        for (i, &x) in input.iter().enumerate() {
            output[i] = blur.process_sample(x);
        }

        let latency = blur.latency_samples();
        let mut max_err = 0.0f32;
        for i in (latency + 512)..input.len() {
            max_err = max_err.max((output[i] - input[i - latency]).abs());
        }
        assert!(max_err < 1e-2, "identity reconstruction error {max_err}");
    }

    #[test]
    fn temporal_blur_extends_burst_tail() {
        let sr = 48_000.0;
        let mut dry = SpectralBlur::with_config(sr, 512, 128);
        dry.set_time_blur(0.0);
        dry.set_freq_blur(0.0);

        let mut wet = SpectralBlur::with_config(sr, 512, 128);
        wet.set_time_blur(0.95);
        wet.set_freq_blur(0.0);

        let mut out_dry = Vec::with_capacity(8192);
        let mut out_wet = Vec::with_capacity(8192);
        for i in 0..8192 {
            let x = if i < 1024 {
                (TAU * 660.0 * i as f32 / sr).sin() * 0.7
            } else {
                0.0
            };
            out_dry.push(dry.process_sample(x));
            out_wet.push(wet.process_sample(x));
        }

        let tail_dry = rms(&out_dry[3000..6000]);
        let tail_wet = rms(&out_wet[3000..6000]);
        assert!(
            tail_wet > tail_dry * 5.0 && tail_wet > 0.01,
            "expected temporal blur tail > dry tail: wet={tail_wet}, dry={tail_dry}"
        );
    }

    #[test]
    fn frequency_blur_diffuses_energy_across_adjacent_bins() {
        let sr = 48_000.0;
        let mut blur = SpectralBlur::with_config(sr, 512, 128);
        blur.set_time_blur(0.0);
        blur.set_freq_blur(6.0);
        blur.set_phase_mode(BlurPhaseMode::PreserveInput);

        // Bin 32 exact frequency
        let bin = 32usize;
        let freq = bin as f32 * sr / 512.0;
        let mut out = Vec::with_capacity(4096);
        for i in 0..4096 {
            out.push(blur.process_sample((TAU * freq * i as f32 / sr).sin() * 0.8));
        }

        let fft = Fft::new(512);
        let mut spec = vec![Complex::zero(); 512];
        fft.forward_real(&out[2048..2560], &mut spec);
        let side_ratio = spec[bin + 2].magnitude() / spec[bin].magnitude().max(1e-6);
        assert!(
            side_ratio > 0.12,
            "expected frequency blur to spread energy into bin+2, ratio={side_ratio}"
        );
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut blur = SpectralBlur::new(48_000.0);
        blur.set_time_blur(f32::NAN);
        blur.set_freq_blur(f32::INFINITY);
        blur.set_phase_blur(f32::NEG_INFINITY);
        blur.set_output_gain_db(f32::NAN);
        blur.set_mix(f32::NAN);
        blur.set_phase_mode(BlurPhaseMode::DiffuseComplex);

        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let sample = if i % 257 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 4.0 - 2.0
            };
            let y = blur.process_sample(sample);
            assert!(y.is_finite(), "non-finite output at {i}: {y}");
        }
    }
}
