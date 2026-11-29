//! Phase-locked / Identity Phase-Locking (IPL) transient-preserving phase vocoder.
//!
//! Extends the [`PitchShifter`](crate::synthesis::effects::PitchShifter) and
//! [`TimeStretcher`](crate::synthesis::effects::TimeStretcher) architecture with:
//! - Laroche & Dolson Identity Phase Locking (IPL) and Scaled Phase Locking around
//!   local spectral magnitude peaks to eliminate phasiness.
//! - Spectral-flux transient detection that locks synthesis phases to analysis
//!   phases on sharp attacks so drum hits and plucks stay crisp.
//! - Combined zero-allocation pitch shifting and time stretching with optional
//!   log-magnitude formant preservation.

use crate::synthesis::spectral::{Complex, Fft};
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::TAU;

/// Smallest accepted pitch or time-stretch ratio.
pub const MIN_VOCODER_RATIO: f32 = 0.25;
/// Largest accepted pitch or time-stretch ratio.
pub const MAX_VOCODER_RATIO: f32 = 4.0;
/// Default analysis window in samples.
pub const DEFAULT_VOCODER_FFT_SIZE: usize = 1024;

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
fn wrap_phase(phase: f32) -> f32 {
    phase - TAU * (phase / TAU).round()
}

#[inline(always)]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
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

/// Phase-locking algorithm used by [`PhaseVocoderEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PhaseLockMode {
    /// Independent per-bin phase propagation (classic phase vocoder).
    Classic,
    /// Laroche & Dolson Identity Phase Locking around spectral magnitude peaks.
    #[default]
    IdentityPhaseLocking,
    /// Scaled phase locking for dense polyphonic material.
    ScaledPhaseLocking,
}

/// Result of one [`PhaseVocoderEngine::process_block_stretched`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocoderBlockResult {
    /// Input samples consumed.
    pub consumed: usize,
    /// Output samples written.
    pub produced: usize,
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
    fn output_available(&self) -> usize {
        self.write_abs.saturating_sub(self.emit_abs) as usize
    }

    #[inline(always)]
    fn can_synthesize(&self, hop: usize) -> bool {
        let hop = hop.clamp(1, self.size);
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

    fn synthesize(&mut self, hop: usize) -> bool {
        let hop = hop.clamp(1, self.size);
        if !self.can_synthesize(hop) {
            return false;
        }
        self.fft.inverse(&mut self.spectrum);
        for i in 0..self.size {
            let slot = ((self.write_abs + i as u64) as usize) & self.ola_mask;
            let w = self.window[i];
            self.ola[slot] += self.spectrum[i].re * w;
            self.norm[slot] += w * w;
        }
        self.write_abs += hop as u64;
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

/// Real-time, zero-allocation phase-locked & transient-preserving phase vocoder.
#[derive(Debug, Clone)]
pub struct PhaseVocoderEngine {
    sample_rate: f32,
    stft: StftOla,
    num_bins: usize,

    pitch_ratio: ParameterSmoother,
    target_pitch: f32,
    stretch_ratio: ParameterSmoother,
    target_stretch: f32,
    current_stretch: f32,
    hop_accumulator: f32,

    phase_lock_mode: PhaseLockMode,
    transient_preservation: bool,
    transient_threshold: f32,
    formant_preservation: bool,

    prev_mag: Vec<f32>,
    mag: Vec<f32>,
    ana_phase: Vec<f32>,
    prev_ana_phase: Vec<f32>,
    inst_freq: Vec<f32>,
    synth_phase: Vec<f32>,
    locked_phase: Vec<f32>,
    peaks: Vec<usize>,
    log_mag: Vec<f32>,
    env_buf: Vec<f32>,
    excitation: Vec<f32>,

    mean_flux: f32,
    transient_cooldown: usize,
    last_transient: bool,
    first_frame: bool,
}

impl Default for PhaseVocoderEngine {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl PhaseVocoderEngine {
    /// Create a phase-vocoder engine with the default `1024`-sample FFT window.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_fft_size(sample_rate, DEFAULT_VOCODER_FFT_SIZE)
    }

    /// Create a phase-vocoder engine with an explicit power-of-two FFT size (`64..=8192`).
    pub fn with_fft_size(sample_rate: f32, fft_size: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let size = fft_size
            .clamp(MIN_FFT_SIZE, MAX_FFT_SIZE)
            .next_power_of_two()
            .min(MAX_FFT_SIZE);
        let hop = (size / 4).max(1);
        let stft = StftOla::new(size, hop);
        let num_bins = stft.size / 2 + 1;

        Self {
            sample_rate: sr,
            stft,
            num_bins,
            pitch_ratio: ParameterSmoother::new(sr, 20.0, 1.0),
            target_pitch: 1.0,
            stretch_ratio: ParameterSmoother::new(sr, 30.0, 1.0),
            target_stretch: 1.0,
            current_stretch: 1.0,
            hop_accumulator: 0.0,
            phase_lock_mode: PhaseLockMode::IdentityPhaseLocking,
            transient_preservation: true,
            transient_threshold: 2.5,
            formant_preservation: false,
            prev_mag: vec![0.0; num_bins],
            mag: vec![0.0; num_bins],
            ana_phase: vec![0.0; num_bins],
            prev_ana_phase: vec![0.0; num_bins],
            inst_freq: vec![0.0; num_bins],
            synth_phase: vec![0.0; num_bins],
            locked_phase: vec![0.0; num_bins],
            peaks: vec![0; num_bins],
            log_mag: vec![0.0; num_bins],
            env_buf: vec![1.0; num_bins],
            excitation: vec![0.0; num_bins],
            mean_flux: 0.0,
            transient_cooldown: 0,
            last_transient: false,
            first_frame: true,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Analysis window size in samples.
    #[inline(always)]
    pub fn fft_size(&self) -> usize {
        self.stft.size
    }

    /// Analysis hop size in samples.
    #[inline(always)]
    pub fn hop_size(&self) -> usize {
        self.stft.hop
    }

    /// Algorithmic STFT latency in samples.
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        self.stft.size.saturating_sub(1)
    }

    /// Number of completed output samples waiting to be drained.
    #[inline(always)]
    pub fn output_available(&self) -> usize {
        self.stft.output_available()
    }

    /// Target pitch ratio.
    #[inline(always)]
    pub fn pitch_ratio(&self) -> f32 {
        self.target_pitch
    }

    /// Target time-stretch ratio.
    #[inline(always)]
    pub fn time_stretch(&self) -> f32 {
        self.target_stretch
    }

    /// Whether the most recently processed frame triggered transient phase locking.
    #[inline(always)]
    pub fn last_frame_was_transient(&self) -> bool {
        self.last_transient
    }

    /// Set pitch ratio (`0.25..=4.0`).
    pub fn set_pitch_ratio(&mut self, ratio: f32) {
        self.target_pitch = sanitize(ratio, 1.0, MIN_VOCODER_RATIO, MAX_VOCODER_RATIO);
        self.pitch_ratio.set_target(self.target_pitch);
    }

    /// Set pitch shift in semitones (`-24.0..=24.0`).
    pub fn set_semitones(&mut self, semitones: f32) {
        let st = sanitize(semitones, 0.0, -24.0, 24.0);
        self.set_pitch_ratio(2.0f32.powf(st / 12.0));
    }

    /// Set time-stretch factor (`0.25..=4.0`, where `2.0` doubles duration).
    pub fn set_time_stretch(&mut self, stretch: f32) {
        self.target_stretch = sanitize(stretch, 1.0, MIN_VOCODER_RATIO, MAX_VOCODER_RATIO);
        self.stretch_ratio.set_target(self.target_stretch);
    }

    /// Select phase-locking algorithm.
    pub fn set_phase_lock_mode(&mut self, mode: PhaseLockMode) {
        self.phase_lock_mode = mode;
    }

    /// Enable or disable spectral-flux transient phase reset.
    pub fn set_transient_preservation(&mut self, enabled: bool) {
        self.transient_preservation = enabled;
    }

    /// Set transient flux-to-mean ratio threshold (`1.0..=10.0`, default `2.5`).
    pub fn set_transient_threshold(&mut self, threshold: f32) {
        self.transient_threshold = sanitize(threshold, 2.5, 1.0, 10.0);
    }

    /// Enable or disable log-magnitude spectral envelope formant preservation.
    pub fn set_formant_preservation(&mut self, enabled: bool) {
        self.formant_preservation = enabled;
    }

    /// Clear all STFT, phase, and transient detector state.
    pub fn reset(&mut self) {
        self.stft.reset();
        self.prev_mag.fill(0.0);
        self.mag.fill(0.0);
        self.ana_phase.fill(0.0);
        self.prev_ana_phase.fill(0.0);
        self.inst_freq.fill(0.0);
        self.synth_phase.fill(0.0);
        self.locked_phase.fill(0.0);
        self.peaks.fill(0);
        self.log_mag.fill(0.0);
        self.env_buf.fill(1.0);
        self.excitation.fill(0.0);
        self.mean_flux = 0.0;
        self.transient_cooldown = 0;
        self.last_transient = false;
        self.first_frame = true;
        self.hop_accumulator = 0.0;
        self.current_stretch = self.target_stretch;
        self.pitch_ratio.reset(self.target_pitch);
        self.stretch_ratio.reset(self.target_stretch);
    }

    /// Process a block with combined time-stretching and pitch-shifting.
    pub fn process_block_stretched(&mut self, input: &[f32], output: &mut [f32]) -> VocoderBlockResult {
        let mut consumed = 0;
        let mut produced = self.drain(output, 0);

        while consumed < input.len() && produced < output.len() {
            let stretch = self.stretch_ratio.process_sample();
            self.current_stretch = stretch;

            let sample = sanitize_sample(input[consumed]);
            if !self.stft.push_sample(sample) {
                self.process_frames_stretched();
                if !self.stft.push_sample(sample) {
                    break;
                }
            }
            consumed += 1;
            self.process_frames_stretched();
            produced += self.drain(output, produced);
        }

        self.process_frames_stretched();
        produced += self.drain(output, produced);
        VocoderBlockResult { consumed, produced }
    }

    /// Push one sample in time-stretch mode and emit completed output samples to `emit`.
    pub fn push_sample_stretched(&mut self, sample: f32, mut emit: impl FnMut(f32)) {
        let stretch = self.stretch_ratio.process_sample();
        self.current_stretch = stretch;
        let x = sanitize_sample(sample);

        if !self.stft.push_sample(x) {
            self.process_frames_stretched();
            let _ = self.stft.push_sample(x);
        }
        self.process_frames_stretched();
        while let Some(v) = self.stft.pull_output() {
            emit(flush_denormal(v));
        }
    }

    fn drain(&mut self, output: &mut [f32], start: usize) -> usize {
        let mut written = 0;
        while start + written < output.len() {
            match self.stft.pull_output() {
                Some(s) => {
                    output[start + written] = flush_denormal(s);
                    written += 1;
                }
                None => break,
            }
        }
        written
    }

    fn process_frames_stretched(&mut self) {
        let analysis_hop = self.stft.hop;
        while self.stft.frame_ready() {
            let desired = self.hop_accumulator + analysis_hop as f32 * self.current_stretch;
            let hop = (desired.round().max(1.0) as usize).clamp(1, self.stft.size);
            if !self.stft.can_synthesize(hop) {
                break;
            }
            self.hop_accumulator = desired - hop as f32;
            let pitch = self.pitch_ratio.process_sample();
            self.stft.analyze();
            self.transform(hop, pitch);
            let _ = self.stft.synthesize(hop);
        }
    }

    fn compute_envelope(&mut self) {
        let bins = self.num_bins;
        let radius = (bins / 64).max(2);
        for k in 0..bins {
            self.log_mag[k] = self.mag[k].max(1e-6).ln();
        }
        for k in 0..bins {
            let lo = k.saturating_sub(radius);
            let hi = (k + radius).min(bins - 1);
            let mut sum = 0.0;
            for j in lo..=hi {
                sum += self.log_mag[j];
            }
            let env = (sum / (hi - lo + 1) as f32).exp();
            self.env_buf[k] = env;
            self.excitation[k] = self.mag[k] / env.max(1e-6);
        }
    }

    fn transform(&mut self, synth_hop: usize, pitch_ratio: f32) {
        let size = self.stft.size;
        let bins = self.num_bins;
        let ana_hop_f = self.stft.hop as f32;
        let synth_hop_f = synth_hop as f32;

        let mut flux = 0.0f32;
        let mut frame_energy = 0.0f32;

        for k in 0..bins {
            let c = self.stft.spectrum[k];
            let m = c.magnitude();
            let p = c.im.atan2(c.re);
            self.mag[k] = m;
            self.ana_phase[k] = p;
            frame_energy += m * m;

            let diff = (m - self.prev_mag[k]).max(0.0);
            flux += diff;
            self.prev_mag[k] = m;

            let expected = TAU * k as f32 * ana_hop_f / size as f32;
            let delta = wrap_phase(p - self.prev_ana_phase[k] - expected);
            self.inst_freq[k] = if k == 0 || k == bins - 1 {
                0.0
            } else {
                TAU * k as f32 / size as f32 + delta / ana_hop_f
            };
            self.prev_ana_phase[k] = p;
        }

        let norm_flux = flux / (frame_energy.sqrt() + 1e-6);
        if self.first_frame {
            self.mean_flux = norm_flux;
        } else {
            self.mean_flux = 0.85 * self.mean_flux + 0.15 * norm_flux;
        }

        let is_transient = if self.transient_preservation && !self.first_frame {
            if self.transient_cooldown > 0 {
                self.transient_cooldown -= 1;
                false
            } else if norm_flux > self.mean_flux * self.transient_threshold && norm_flux > 0.25 {
                self.transient_cooldown = 2;
                true
            } else {
                false
            }
        } else {
            false
        };
        self.last_transient = is_transient;

        if self.formant_preservation {
            self.compute_envelope();
        } else {
            self.excitation[..bins].copy_from_slice(&self.mag[..bins]);
        }

        // Step 1: Compute synthesis phases on the analysis bin grid (Classic, IPL, or Scaled).
        let identity_transform =
            synth_hop == self.stft.hop && (pitch_ratio - 1.0).abs() < 1e-5;
        if self.first_frame || is_transient || identity_transform {
            for k in 0..bins {
                self.synth_phase[k] = self.ana_phase[k];
                self.locked_phase[k] = self.ana_phase[k];
            }
        } else {
            match self.phase_lock_mode {
                PhaseLockMode::Classic => {
                    for k in 1..bins - 1 {
                        let next_p = wrap_phase(
                            self.synth_phase[k] + self.inst_freq[k] * synth_hop_f * pitch_ratio,
                        );
                        self.synth_phase[k] = next_p;
                        self.locked_phase[k] = next_p;
                    }
                }
                PhaseLockMode::IdentityPhaseLocking | PhaseLockMode::ScaledPhaseLocking => {
                    let mut num_peaks = 0usize;
                    for k in 1..bins - 1 {
                        if self.mag[k] >= self.mag[k - 1] && self.mag[k] >= self.mag[k + 1] {
                            self.peaks[num_peaks] = k;
                            num_peaks += 1;
                        }
                    }

                    if num_peaks == 0 {
                        for k in 1..bins - 1 {
                            let next_p = wrap_phase(
                                self.synth_phase[k] + self.inst_freq[k] * synth_hop_f * pitch_ratio,
                            );
                            self.synth_phase[k] = next_p;
                            self.locked_phase[k] = next_p;
                        }
                    } else {
                        for idx in 0..num_peaks {
                            let p = self.peaks[idx];
                            let next_p = wrap_phase(
                                self.synth_phase[p] + self.inst_freq[p] * synth_hop_f * pitch_ratio,
                            );
                            self.synth_phase[p] = next_p;
                        }

                        let mut peak_cursor = 0usize;
                        for k in 1..bins - 1 {
                            while peak_cursor + 1 < num_peaks
                                && self.peaks[peak_cursor + 1].abs_diff(k)
                                    < self.peaks[peak_cursor].abs_diff(k)
                            {
                                peak_cursor += 1;
                            }
                            let p = self.peaks[peak_cursor];
                            let rotation = wrap_phase(self.synth_phase[p] - self.ana_phase[p]);
                            let locked = if self.phase_lock_mode == PhaseLockMode::IdentityPhaseLocking {
                                wrap_phase(self.ana_phase[k] + rotation)
                            } else {
                                let bin_diff = wrap_phase(self.ana_phase[k] - self.ana_phase[p]);
                                wrap_phase(self.synth_phase[p] + bin_diff * pitch_ratio)
                            };
                            self.locked_phase[k] = locked;
                            if k != p {
                                self.synth_phase[k] = locked;
                            }
                        }
                    }
                }
            }
        }

        // Step 2: Resample excitation & phases if pitch_ratio != 1.0, preserving energy.
        let dc = self.stft.spectrum[0].re;
        let nyquist = self.stft.spectrum[bins - 1].re;
        self.stft.spectrum[0] = Complex::new(dc, 0.0);
        self.stft.spectrum[bins - 1] = Complex::new(
            if (pitch_ratio - 1.0).abs() < 1e-5 {
                nyquist
            } else {
                0.0
            },
            0.0,
        );

        if (pitch_ratio - 1.0).abs() < 1e-5 {
            for k in 1..bins - 1 {
                let m = self.mag[k];
                let p = self.locked_phase[k];
                self.stft.spectrum[k] = Complex::new(m * p.cos(), m * p.sin());
            }
        } else {
            for k in 1..bins - 1 {
                let src = k as f32 / pitch_ratio;
                if src >= (bins - 1) as f32 {
                    self.stft.spectrum[k] = Complex::zero();
                    continue;
                }
                let lo = src.floor() as usize;
                let frac = src - lo as f32;
                let exc = lerp(self.excitation[lo], self.excitation[lo + 1], frac);
                let m = if self.formant_preservation {
                    exc * self.env_buf[k]
                } else {
                    exc
                };

                // Shortest-arc phase interpolation
                let p0 = self.locked_phase[lo];
                let p1 = self.locked_phase[lo + 1];
                let dp = wrap_phase(p1 - p0);
                let p = wrap_phase(p0 + dp * frac);
                self.stft.spectrum[k] = Complex::new(m * p.cos(), m * p.sin());
            }

            let mut out_energy = 0.0f32;
            for c in self.stft.spectrum.iter().take(bins) {
                out_energy += c.re * c.re + c.im * c.im;
            }
            if out_energy > 1e-12 && frame_energy > 1e-12 {
                let scale = (frame_energy / out_energy).sqrt().clamp(0.25, 4.0);
                for c in self.stft.spectrum.iter_mut().take(bins) {
                    c.re *= scale;
                    c.im *= scale;
                }
            }
        }

        self.first_frame = false;
        mirror_real_spectrum(&mut self.stft.spectrum);
    }
}

impl Processor for PhaseVocoderEngine {
    fn process_sample(&mut self, sample: f32) -> f32 {
        let x = sanitize_sample(sample);
        let pitch = self.pitch_ratio.process_sample();
        let _ = self.stft.push_sample(x);
        let hop = self.stft.hop;

        while self.stft.frame_ready() {
            if !self.stft.can_synthesize(hop) {
                break;
            }
            self.stft.analyze();
            self.transform(hop, pitch);
            let _ = self.stft.synthesize(hop);
        }

        self.stft
            .pull_output()
            .map(flush_denormal)
            .unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mag_at(signal: &[f32], sr: f32, freq: f32) -> f32 {
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (i, &s) in signal.iter().enumerate() {
            let w = 0.5 - 0.5 * (TAU * i as f32 / signal.len() as f32).cos();
            let a = TAU * freq * i as f32 / sr;
            re += s * w * a.cos();
            im -= s * w * a.sin();
        }
        (re * re + im * im).sqrt()
    }

    #[test]
    fn silence_and_dc_stay_finite() {
        let mut pv = PhaseVocoderEngine::new(48_000.0);
        for _ in 0..4096 {
            let y = pv.process_sample(0.0);
            assert!(y.is_finite() && y.abs() < 1e-12);
        }
    }

    #[test]
    fn unity_pitch_and_stretch_reconstructs_sine() {
        let sr = 48_000.0;
        let mut pv = PhaseVocoderEngine::with_fft_size(sr, 512);
        let input: Vec<f32> = (0..4096)
            .map(|i| (TAU * 440.0 * i as f32 / sr).sin() * 0.5)
            .collect();
        let mut out = vec![0.0; 4096];
        for (i, &x) in input.iter().enumerate() {
            out[i] = pv.process_sample(x);
        }
        let lat = pv.latency_samples();
        let mut err = 0.0f32;
        for i in (lat + 512)..4096 {
            err = err.max((out[i] - input[i - lat]).abs());
        }
        assert!(err < 1e-2, "unity vocoder drifted by {err}");
    }

    #[test]
    fn octave_up_pitch_shift_moves_440_to_880() {
        let sr = 48_000.0;
        let mut pv = PhaseVocoderEngine::with_fft_size(sr, 1024);
        pv.set_semitones(12.0);
        let mut out = Vec::with_capacity(12_000);
        for i in 0..12_000 {
            out.push(pv.process_sample((TAU * 440.0 * i as f32 / sr).sin() * 0.5));
        }
        let tail = &out[6000..12_000];
        let m880 = mag_at(tail, sr, 880.0);
        let m440 = mag_at(tail, sr, 440.0);
        assert!(m880 > m440 * 3.0, "expected 880 Hz > 440 Hz: m880={m880}, m440={m440}");
    }

    #[test]
    fn time_stretch_doubles_length_while_preserving_pitch() {
        let sr = 48_000.0;
        let mut pv = PhaseVocoderEngine::with_fft_size(sr, 512);
        pv.set_time_stretch(2.0);
        let input: Vec<f32> = (0..6000)
            .map(|i| (TAU * 440.0 * i as f32 / sr).sin() * 0.5)
            .collect();
        let mut output = vec![0.0; 14_000];
        let res = pv.process_block_stretched(&input, &mut output);
        assert_eq!(res.consumed, input.len());
        assert!(res.produced > 9000, "expected stretched output > 9000, got {}", res.produced);

        let m440 = mag_at(&output[3000..8000], sr, 440.0);
        let m880 = mag_at(&output[3000..8000], sr, 880.0);
        assert!(m440 > m880 * 4.0, "pitch drifted during stretch: m440={m440}, m880={m880}");
    }

    #[test]
    fn transient_detector_triggers_on_sharp_onset() {
        let sr = 48_000.0;
        let mut pv = PhaseVocoderEngine::with_fft_size(sr, 512);
        pv.set_time_stretch(1.5);
        pv.set_transient_preservation(true);
        pv.set_transient_threshold(2.0);

        let mut saw_transient = false;
        for i in 0..4096 {
            let x = if i >= 1500 && i < 1600 { 0.9 } else { 0.01 * (TAU * 200.0 * i as f32 / sr).sin() };
            pv.push_sample_stretched(x, |_| {});
            if pv.last_frame_was_transient() {
                saw_transient = true;
            }
        }
        assert!(saw_transient, "expected transient detector to trigger on sharp onset");
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut pv = PhaseVocoderEngine::new(48_000.0);
        pv.set_pitch_ratio(f32::NAN);
        pv.set_time_stretch(f32::INFINITY);
        pv.set_transient_threshold(f32::NEG_INFINITY);
        pv.set_formant_preservation(true);
        pv.set_phase_lock_mode(PhaseLockMode::ScaledPhaseLocking);

        let mut seed = 0x7777_8888_9999_AAAAu64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let s = if i % 181 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            let y = pv.process_sample(s);
            assert!(y.is_finite(), "non-finite output at {i}: {y}");
        }
    }
}
