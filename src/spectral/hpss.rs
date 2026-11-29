//! Real-time Harmonic / Percussive Source Separation (HPSS) via sliding-window median filtering.
//!
//! Buffers a sliding ring of STFT magnitude and complex frames, estimates the
//! harmonic component via median filtering across time (`time_kernel` frames)
//! and the percussive component via median filtering across frequency (`freq_kernel`
//! bins) on the centered frame, and applies soft Wiener masking to synthesize
//! independent harmonic and percussive audio streams.

use crate::synthesis::spectral::{Complex, Fft};
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::TAU;

const MIN_FFT_SIZE: usize = 64;
const MAX_FFT_SIZE: usize = 4096;
const MIN_KERNEL: usize = 3;
const MAX_KERNEL: usize = 31;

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

#[inline]
fn median_stack(buf: &mut [f32; MAX_KERNEL], len: usize) -> f32 {
    for i in 1..len {
        let key = buf[i];
        let mut j = i;
        while j > 0 && buf[j - 1] > key {
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = key;
    }
    buf[len / 2]
}

/// Dual-stream output from [`HpssSeparator::process_sample_split`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HpssOutput {
    /// Isolated harmonic (tonal/sustained) sample.
    pub harmonic: f32,
    /// Isolated percussive (transient/broadband) sample.
    pub percussive: f32,
}

/// Output routing when [`HpssSeparator`] is used as a mono [`Processor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HpssMonitorMode {
    /// Sum `harmonic * harmonic_gain + percussive * percussive_gain`.
    #[default]
    Mix,
    /// Output only `harmonic * harmonic_gain`.
    HarmonicOnly,
    /// Output only `percussive * percussive_gain`.
    PercussiveOnly,
}

/// Real-time, zero-allocation Harmonic/Percussive Source Separator.
#[derive(Debug, Clone)]
pub struct HpssSeparator {
    sample_rate: f32,
    fft: Fft,
    size: usize,
    hop: usize,
    num_bins: usize,
    time_kernel: usize,
    freq_kernel: usize,

    window: Vec<f32>,
    input: Vec<f32>,
    read_pos: usize,
    count: usize,

    ana_spec: Vec<Complex>,
    harm_spec: Vec<Complex>,
    perc_spec: Vec<Complex>,

    mag_ring: Vec<f32>,
    spec_ring: Vec<Complex>,
    ring_write: usize,

    ola_h: Vec<f32>,
    ola_p: Vec<f32>,
    norm: Vec<f32>,
    ola_mask: usize,
    write_abs: u64,
    emit_abs: u64,

    wiener_power: f32,
    separation_margin: f32,
    harmonic_gain_smoother: ParameterSmoother,
    percussive_gain_smoother: ParameterSmoother,
    monitor_mode: HpssMonitorMode,
}

impl Default for HpssSeparator {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl HpssSeparator {
    /// Create an HPSS separator (`1024`-sample FFT, `256`-sample hop, `17x17` median kernels).
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 1024, 256, 17, 17)
    }

    /// Create an HPSS separator with explicit FFT, hop, and median kernel sizes.
    pub fn with_config(
        sample_rate: f32,
        fft_size: usize,
        hop_size: usize,
        time_kernel: usize,
        freq_kernel: usize,
    ) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let size = fft_size
            .clamp(MIN_FFT_SIZE, MAX_FFT_SIZE)
            .next_power_of_two()
            .min(MAX_FFT_SIZE);
        let hop = hop_size.clamp(1, size);
        let num_bins = size / 2 + 1;

        let mut tk = time_kernel.clamp(MIN_KERNEL, MAX_KERNEL);
        if tk % 2 == 0 {
            tk = (tk + 1).min(MAX_KERNEL);
        }
        let mut fk = freq_kernel.clamp(MIN_KERNEL, MAX_KERNEL);
        if fk % 2 == 0 {
            fk = (fk + 1).min(MAX_KERNEL);
        }

        let window = (0..size)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / size as f32).cos())
            .collect();
        let ola_size = (4 * size).next_power_of_two();

        Self {
            sample_rate: sr,
            fft: Fft::new(size),
            size,
            hop,
            num_bins,
            time_kernel: tk,
            freq_kernel: fk,
            window,
            input: vec![0.0; size],
            read_pos: 0,
            count: 0,
            ana_spec: vec![Complex::zero(); size],
            harm_spec: vec![Complex::zero(); size],
            perc_spec: vec![Complex::zero(); size],
            mag_ring: vec![0.0; tk * num_bins],
            spec_ring: vec![Complex::zero(); tk * num_bins],
            ring_write: 0,
            ola_h: vec![0.0; ola_size],
            ola_p: vec![0.0; ola_size],
            norm: vec![0.0; ola_size],
            ola_mask: ola_size - 1,
            write_abs: 0,
            emit_abs: 0,
            wiener_power: 2.0,
            separation_margin: 1.0,
            harmonic_gain_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
            percussive_gain_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
            monitor_mode: HpssMonitorMode::Mix,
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
        self.size
    }

    /// Hop size in samples.
    #[inline(always)]
    pub fn hop_size(&self) -> usize {
        self.hop
    }

    /// Temporal median kernel length in frames.
    #[inline(always)]
    pub fn time_kernel(&self) -> usize {
        self.time_kernel
    }

    /// Frequency median kernel length in bins.
    #[inline(always)]
    pub fn freq_kernel(&self) -> usize {
        self.freq_kernel
    }

    /// Total algorithmic latency in samples (STFT window + centered median half-kernel).
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        self.size.saturating_sub(1) + (self.time_kernel / 2) * self.hop
    }

    /// Set Wiener mask exponent (`1.0..=4.0`, default `2.0`).
    pub fn set_wiener_power(&mut self, power: f32) {
        self.wiener_power = sanitize(power, 2.0, 1.0, 4.0);
    }

    /// Set Driedger separation margin (`1.0..=4.0`, default `1.0`).
    pub fn set_separation_margin(&mut self, margin: f32) {
        self.separation_margin = sanitize(margin, 1.0, 1.0, 4.0);
    }

    /// Set harmonic output gain (`0.0..=4.0`).
    pub fn set_harmonic_gain(&mut self, gain: f32) {
        self.harmonic_gain_smoother
            .set_target(sanitize(gain, 1.0, 0.0, 4.0));
    }

    /// Set percussive output gain (`0.0..=4.0`).
    pub fn set_percussive_gain(&mut self, gain: f32) {
        self.percussive_gain_smoother
            .set_target(sanitize(gain, 1.0, 0.0, 4.0));
    }

    /// Select output routing for [`Processor::process_sample`].
    pub fn set_monitor_mode(&mut self, mode: HpssMonitorMode) {
        self.monitor_mode = mode;
    }

    /// Clear all STFT, median history, and overlap-add buffers.
    pub fn reset(&mut self) {
        self.harmonic_gain_smoother.snap();
        self.percussive_gain_smoother.snap();
        self.input.fill(0.0);
        self.read_pos = 0;
        self.count = 0;
        self.ana_spec.fill(Complex::zero());
        self.harm_spec.fill(Complex::zero());
        self.perc_spec.fill(Complex::zero());
        self.mag_ring.fill(0.0);
        self.spec_ring.fill(Complex::zero());
        self.ring_write = 0;
        self.ola_h.fill(0.0);
        self.ola_p.fill(0.0);
        self.norm.fill(0.0);
        self.write_abs = 0;
        self.emit_abs = 0;
    }

    fn process_frame(&mut self) {
        for i in 0..self.size {
            let s = self.input[(self.read_pos + i) & (self.size - 1)];
            self.ana_spec[i] = Complex::new(s * self.window[i], 0.0);
        }
        self.fft.forward(&mut self.ana_spec);
        self.read_pos = (self.read_pos + self.hop) & (self.size - 1);
        self.count -= self.hop;

        let base = self.ring_write * self.num_bins;
        for k in 0..self.num_bins {
            let c = self.ana_spec[k];
            self.spec_ring[base + k] = c;
            self.mag_ring[base + k] = c.magnitude();
        }
        self.ring_write = (self.ring_write + 1) % self.time_kernel;

        // Centered frame inside the sliding temporal median window.
        let half_t = self.time_kernel / 2;
        let center_frame = (self.ring_write + self.time_kernel - 1 - half_t) % self.time_kernel;
        let center_base = center_frame * self.num_bins;

        let half_f = self.freq_kernel / 2;
        let p = self.wiener_power;
        let m = self.separation_margin;
        let mut stack = [0.0f32; MAX_KERNEL];

        for k in 0..self.num_bins {
            for t in 0..self.time_kernel {
                stack[t] = self.mag_ring[t * self.num_bins + k];
            }
            let h_med = median_stack(&mut stack, self.time_kernel);

            for f_off in 0..self.freq_kernel {
                let idx = k as isize + f_off as isize - half_f as isize;
                let clamped = idx.clamp(0, (self.num_bins - 1) as isize) as usize;
                stack[f_off] = self.mag_ring[center_base + clamped];
            }
            let p_med = median_stack(&mut stack, self.freq_kernel);

            let hp = h_med.powf(p);
            let pp = p_med.powf(p);
            let h_margin = (m * p_med).powf(p);
            let p_margin = (m * h_med).powf(p);

            let mask_h = hp / (hp + h_margin + 1e-12);
            let mask_p = pp / (pp + p_margin + 1e-12);

            let c = self.spec_ring[center_base + k];
            self.harm_spec[k] = Complex::new(c.re * mask_h, c.im * mask_h);
            self.perc_spec[k] = Complex::new(c.re * mask_p, c.im * mask_p);
        }

        mirror_real_spectrum(&mut self.harm_spec);
        mirror_real_spectrum(&mut self.perc_spec);

        self.fft.inverse(&mut self.harm_spec);
        self.fft.inverse(&mut self.perc_spec);

        for i in 0..self.size {
            let slot = ((self.write_abs + i as u64) as usize) & self.ola_mask;
            let w = self.window[i];
            self.ola_h[slot] += self.harm_spec[i].re * w;
            self.ola_p[slot] += self.perc_spec[i].re * w;
            self.norm[slot] += w * w;
        }
        self.write_abs += self.hop as u64;
    }

    /// Process one input sample and return separated `(harmonic, percussive)` outputs.
    #[inline]
    pub fn process_sample_split(&mut self, sample: f32) -> HpssOutput {
        let x = sanitize_sample(sample);
        if self.count < self.size {
            let idx = (self.read_pos + self.count) & (self.size - 1);
            self.input[idx] = x;
            self.count += 1;
        }

        while self.count == self.size {
            let backlog = self.write_abs.saturating_sub(self.emit_abs);
            if backlog + self.size as u64 + self.hop as u64 > self.norm.len() as u64 {
                break;
            }
            self.process_frame();
        }

        let h_gain = self.harmonic_gain_smoother.process_sample();
        let p_gain = self.percussive_gain_smoother.process_sample();

        if self.emit_abs >= self.write_abs {
            return HpssOutput::default();
        }
        let slot = (self.emit_abs as usize) & self.ola_mask;
        let normalizer = self.norm[slot].max(0.25);
        let h = flush_denormal(self.ola_h[slot] / normalizer) * h_gain;
        let p = flush_denormal(self.ola_p[slot] / normalizer) * p_gain;
        self.ola_h[slot] = 0.0;
        self.ola_p[slot] = 0.0;
        self.norm[slot] = 0.0;
        self.emit_abs += 1;
        HpssOutput {
            harmonic: if h.is_finite() { h } else { 0.0 },
            percussive: if p.is_finite() { p } else { 0.0 },
        }
    }

    /// Process a block into separate `harmonic_out` and `percussive_out` slices.
    pub fn process_block_split(
        &mut self,
        input: &[f32],
        harmonic_out: &mut [f32],
        percussive_out: &mut [f32],
    ) {
        let n = input.len().min(harmonic_out.len()).min(percussive_out.len());
        for i in 0..n {
            let out = self.process_sample_split(input[i]);
            harmonic_out[i] = out.harmonic;
            percussive_out[i] = out.percussive;
        }
    }
}

impl Processor for HpssSeparator {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let out = self.process_sample_split(sample);
        match self.monitor_mode {
            HpssMonitorMode::Mix => out.harmonic + out.percussive,
            HpssMonitorMode::HarmonicOnly => out.harmonic,
            HpssMonitorMode::PercussiveOnly => out.percussive,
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
        let mut hpss = HpssSeparator::new(48_000.0);
        for _ in 0..4096 {
            let out = hpss.process_sample_split(0.0);
            assert!(out.harmonic.is_finite() && out.percussive.is_finite());
            assert!(out.harmonic.abs() < 1e-12 && out.percussive.abs() < 1e-12);
        }
    }

    #[test]
    fn steady_sine_routes_to_harmonic_stream() {
        let sr = 48_000.0;
        let mut hpss = HpssSeparator::with_config(sr, 512, 128, 11, 11);
        let mut harm = Vec::with_capacity(8192);
        let mut perc = Vec::with_capacity(8192);
        for i in 0..8192 {
            let out = hpss.process_sample_split(0.6 * (TAU * 440.0 * i as f32 / sr).sin());
            harm.push(out.harmonic);
            perc.push(out.percussive);
        }
        let h_rms = rms(&harm[4096..8192]);
        let p_rms = rms(&perc[4096..8192]);
        assert!(
            h_rms > p_rms * 4.0 && h_rms > 0.25,
            "expected sine in harmonic: h={h_rms}, p={p_rms}"
        );
    }

    #[test]
    fn impulse_train_routes_to_percussive_stream() {
        let sr = 48_000.0;
        let mut hpss = HpssSeparator::with_config(sr, 512, 128, 11, 11);
        let mut harm = Vec::with_capacity(8192);
        let mut perc = Vec::with_capacity(8192);
        for i in 0..8192 {
            let x = if i % 1024 == 200 { 0.9 } else { 0.0 };
            let out = hpss.process_sample_split(x);
            harm.push(out.harmonic);
            perc.push(out.percussive);
        }
        let h_rms = rms(&harm[2048..8192]);
        let p_rms = rms(&perc[2048..8192]);
        assert!(
            p_rms > h_rms * 2.5 && p_rms > 0.01,
            "expected impulses in percussive: h={h_rms}, p={p_rms}"
        );
    }

    #[test]
    fn wiener_sum_preserves_signal_energy_at_unity_margin() {
        let sr = 48_000.0;
        let mut hpss = HpssSeparator::with_config(sr, 512, 128, 9, 9);
        hpss.set_separation_margin(1.0);
        let mut input = Vec::with_capacity(6144);
        let mut sum_out = Vec::with_capacity(6144);
        for i in 0..6144 {
            let t = i as f32 / sr;
            let x = 0.4 * (TAU * 330.0 * t).sin() + if i % 700 == 0 { 0.5 } else { 0.0 };
            input.push(x);
            sum_out.push(hpss.process_sample(x));
        }
        let in_rms = rms(&input[2048..5000]);
        let out_rms = rms(&sum_out[2048..5000]);
        assert!(
            (out_rms - in_rms).abs() < in_rms * 0.15,
            "sum energy drifted: in={in_rms}, out={out_rms}"
        );
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut hpss = HpssSeparator::new(48_000.0);
        hpss.set_wiener_power(f32::NAN);
        hpss.set_separation_margin(f32::INFINITY);
        hpss.set_harmonic_gain(f32::NAN);
        hpss.set_percussive_gain(f32::NEG_INFINITY);

        let mut seed = 0x1357_2468_ABCD_EF01u64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let s = if i % 173 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            let out = hpss.process_sample_split(s);
            assert!(out.harmonic.is_finite() && out.percussive.is_finite());
        }
    }
}
