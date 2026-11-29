//! Real-time onset / transient detector with adaptive thresholding and refractory lockout.
//!
//! Supports three complementary novelty functions:
//! - [`OnsetMethod::SpectralFlux`]: Half-wave rectified magnitude spectrum difference.
//! - [`OnsetMethod::HighFrequencyContent`]: Frequency-weighted spectral energy (excels at percussive attacks).
//! - [`OnsetMethod::EnergyDerivative`]: Fast-minus-slow time-domain envelope derivative (zero-latency).

use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::spectral::fft::{Complex, Fft};
use std::f32::consts::TAU;

const NOVELTY_HIST_LEN: usize = 16;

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
    if !x.is_finite() || x.abs() < 1e-20 { 0.0 } else { x }
}

/// Novelty detection method for [`OnsetDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnsetMethod {
    /// Half-wave rectified spectral flux.
    #[default]
    SpectralFlux,
    /// High-frequency weighted spectral energy jump.
    HighFrequencyContent,
    /// Time-domain fast/slow RMS energy derivative.
    EnergyDerivative,
}

/// Result returned by [`OnsetDetector::process_sample`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OnsetEvent {
    /// True on the exact sample an onset is detected.
    pub triggered: bool,
    /// Instantaneous novelty strength.
    pub strength: f32,
    /// Current adaptive threshold.
    pub threshold: f32,
}

/// Real-time, zero-allocation onset / transient detector.
#[derive(Debug, Clone)]
pub struct OnsetDetector {
    sample_rate: f32,
    method: OnsetMethod,
    fft: Fft,
    fft_size: usize,
    hop_size: usize,
    window: Vec<f32>,
    ring_buf: Vec<f32>,
    ring_write: usize,
    hop_counter: usize,
    spectrum: Vec<Complex>,
    prev_mag: Vec<f32>,
    prev_hfc: f32,
    novelty_hist: [f32; NOVELTY_HIST_LEN],
    novelty_idx: usize,
    last_novelty: f32,
    fast_env: f32,
    slow_env: f32,
    fast_coef: f32,
    slow_coef: f32,
    sensitivity: f32,
    threshold_offset: f32,
    silence_rms: f32,
    min_interval_samples: usize,
    cooldown: usize,
}

impl Default for OnsetDetector {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl OnsetDetector {
    /// Create an onset detector with default `512`-sample FFT, `128`-sample hop, and [`OnsetMethod::SpectralFlux`].
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 512, 128, OnsetMethod::SpectralFlux)
    }

    /// Create an onset detector with explicit FFT/hop sizes and detection method.
    pub fn with_config(
        sample_rate: f32,
        fft_size: usize,
        hop_size: usize,
        method: OnsetMethod,
    ) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let size = fft_size.clamp(64, 4096).next_power_of_two();
        let hop = hop_size.clamp(1, size);
        let bins = size / 2 + 1;
        let window: Vec<f32> = (0..size)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / size as f32).cos())
            .collect();

        Self {
            sample_rate: sr,
            method,
            fft: Fft::new(size),
            fft_size: size,
            hop_size: hop,
            window,
            ring_buf: vec![0.0; size],
            ring_write: 0,
            hop_counter: 0,
            spectrum: vec![Complex::zero(); size],
            prev_mag: vec![0.0; bins],
            prev_hfc: 0.0,
            novelty_hist: [0.0; NOVELTY_HIST_LEN],
            novelty_idx: 0,
            last_novelty: 0.0,
            fast_env: 0.0,
            slow_env: 0.0,
            fast_coef: (-1.0 / (0.002 * sr)).exp(),
            slow_coef: (-1.0 / (0.040 * sr)).exp(),
            sensitivity: 1.8,
            threshold_offset: 0.02,
            silence_rms: db_to_linear_approx(-50.0),
            min_interval_samples: (0.040 * sr).round() as usize,
            cooldown: 0,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Most recent novelty value.
    #[inline(always)]
    pub fn novelty(&self) -> f32 {
        self.last_novelty
    }

    /// Select detection method ([`OnsetMethod`]).
    pub fn set_method(&mut self, method: OnsetMethod) {
        self.method = method;
    }

    /// Set adaptive threshold multiplier (`1.0..=6.0`, higher = fewer triggers).
    pub fn set_sensitivity(&mut self, sensitivity: f32) {
        self.sensitivity = sanitize(sensitivity, 1.8, 1.0, 6.0);
    }

    /// Set fixed additive threshold floor (`0.0..=10.0`).
    pub fn set_threshold_offset(&mut self, offset: f32) {
        self.threshold_offset = sanitize(offset, 0.02, 0.0, 10.0);
    }

    /// Set minimum refractory lockout between onsets in milliseconds (`5.0..=500.0`).
    pub fn set_min_interval_ms(&mut self, ms: f32) {
        let clamped = sanitize(ms, 40.0, 5.0, 500.0);
        self.min_interval_samples = (clamped * 0.001 * self.sample_rate).round() as usize;
    }

    /// Set silence gate RMS threshold in dBFS (`-96.0..=-10.0`).
    pub fn set_silence_threshold_db(&mut self, db: f32) {
        self.silence_rms = db_to_linear_approx(sanitize(db, -50.0, -96.0, -10.0));
    }

    /// Clear ring buffers, novelty history, and envelope state.
    pub fn reset(&mut self) {
        self.ring_buf.fill(0.0);
        self.ring_write = 0;
        self.hop_counter = 0;
        self.prev_mag.fill(0.0);
        self.prev_hfc = 0.0;
        self.novelty_hist = [0.0; NOVELTY_HIST_LEN];
        self.novelty_idx = 0;
        self.last_novelty = 0.0;
        self.fast_env = 0.0;
        self.slow_env = 0.0;
        self.cooldown = 0;
    }

    #[inline(always)]
    fn adaptive_threshold(&self) -> f32 {
        let mean: f32 = self.novelty_hist.iter().sum::<f32>() / NOVELTY_HIST_LEN as f32;
        mean * self.sensitivity + self.threshold_offset
    }

    #[inline(always)]
    fn push_novelty(&mut self, val: f32) {
        self.novelty_hist[self.novelty_idx] = val;
        self.novelty_idx = (self.novelty_idx + 1) % NOVELTY_HIST_LEN;
        self.last_novelty = val;
    }

    /// Process one streaming audio sample and return an [`OnsetEvent`].
    #[inline]
    pub fn process_sample(&mut self, sample: f32) -> OnsetEvent {
        let s = if sample.is_finite() { sample } else { 0.0 };
        if self.cooldown > 0 {
            self.cooldown -= 1;
        }

        let abs_s = s.abs();
        self.fast_env = flush_denormal(self.fast_coef * self.fast_env + (1.0 - self.fast_coef) * abs_s);
        self.slow_env = flush_denormal(self.slow_coef * self.slow_env + (1.0 - self.slow_coef) * abs_s);

        if self.method == OnsetMethod::EnergyDerivative {
            let nov = (self.fast_env - self.slow_env).max(0.0);
            let thresh = self.adaptive_threshold();
            self.push_novelty(nov);

            let triggered = self.cooldown == 0 && self.fast_env > self.silence_rms && nov > thresh;
            if triggered {
                self.cooldown = self.min_interval_samples;
            }
            return OnsetEvent {
                triggered,
                strength: nov,
                threshold: thresh,
            };
        }

        self.ring_buf[self.ring_write] = s;
        self.ring_write = (self.ring_write + 1) & (self.fft_size - 1);
        self.hop_counter += 1;

        if self.hop_counter < self.hop_size {
            return OnsetEvent {
                triggered: false,
                strength: self.last_novelty,
                threshold: self.adaptive_threshold(),
            };
        }
        self.hop_counter = 0;

        let mask = self.fft_size - 1;
        let mut energy = 0.0f32;
        for i in 0..self.fft_size {
            let v = self.ring_buf[(self.ring_write + i) & mask];
            energy += v * v;
            self.spectrum[i] = Complex::new(v * self.window[i], 0.0);
        }
        let rms = (energy / self.fft_size as f32).sqrt();
        self.fft.forward(&mut self.spectrum);

        let bins = self.prev_mag.len();
        let inv_size = 1.0 / self.fft_size as f32;
        let mut flux = 0.0f32;
        let mut hfc = 0.0f32;
        for k in 0..bins {
            let mag = self.spectrum[k].magnitude() * inv_size;
            let diff = (mag - self.prev_mag[k]).max(0.0);
            flux += diff;
            hfc += (k as f32 + 1.0) * mag;
            self.prev_mag[k] = mag;
        }

        let nov = match self.method {
            OnsetMethod::SpectralFlux => flux,
            OnsetMethod::HighFrequencyContent => (hfc - self.prev_hfc).max(0.0) * (1.0 / bins as f32),
            OnsetMethod::EnergyDerivative => 0.0,
        };
        self.prev_hfc = hfc;

        let thresh = self.adaptive_threshold();
        self.push_novelty(nov);

        let triggered = self.cooldown == 0 && rms > self.silence_rms && nov > thresh;
        if triggered {
            self.cooldown = self.min_interval_samples;
        }

        OnsetEvent {
            triggered,
            strength: nov,
            threshold: thresh,
        }
    }

    /// Process a block of samples, writing per-sample trigger flags into `onsets` and returning total count.
    pub fn process_block(&mut self, input: &[f32], onsets: &mut [bool]) -> usize {
        let len = input.len().min(onsets.len());
        let mut count = 0usize;
        for i in 0..len {
            let ev = self.process_sample(input[i]);
            onsets[i] = ev.triggered;
            if ev.triggered {
                count += 1;
            }
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_triggers_no_onsets() {
        let mut det = OnsetDetector::new(48_000.0);
        let mut flags = vec![false; 8_192];
        let count = det.process_block(&vec![0.0; 8_192], &mut flags);
        assert_eq!(count, 0);
    }

    #[test]
    fn percussive_bursts_trigger_reliably_across_all_methods() {
        let sr = 48_000.0;
        // 4 bursts spaced 250 ms (12,000 samples) apart
        let mut sig = vec![0.0f32; 48_000];
        for b in 0..4 {
            let start = b * 12_000 + 1_000;
            for i in 0..1_200 {
                let env = (-6.0 * i as f32 / 1_200.0).exp();
                sig[start + i] = env * (TAU * 1_200.0 * i as f32 / sr).sin() * 0.8;
            }
        }

        for method in [
            OnsetMethod::SpectralFlux,
            OnsetMethod::HighFrequencyContent,
            OnsetMethod::EnergyDerivative,
        ] {
            let mut det = OnsetDetector::with_config(sr, 512, 128, method);
            let mut flags = vec![false; sig.len()];
            let count = det.process_block(&sig, &mut flags);
            assert!(
                (3..=5).contains(&count),
                "{method:?} detected {count} onsets for 4 bursts"
            );
        }
    }

    #[test]
    fn steady_sine_does_not_retrigger_continuously() {
        let sr = 48_000.0;
        let mut det = OnsetDetector::new(sr);
        let sig: Vec<f32> = (0..48_000)
            .map(|i| (TAU * 440.0 * i as f32 / sr).sin() * 0.5)
            .collect();
        let mut flags = vec![false; sig.len()];
        det.process_block(&sig, &mut flags);
        // After the initial 200 ms attack, steady tone must produce 0 triggers.
        let late_triggers = flags[9_600..].iter().filter(|&&f| f).count();
        assert_eq!(late_triggers, 0, "false triggers on steady sine: {late_triggers}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut det = OnsetDetector::new(48_000.0);
        det.set_sensitivity(f32::NAN);
        det.set_threshold_offset(f32::INFINITY);
        det.set_min_interval_ms(f32::NEG_INFINITY);
        det.set_silence_threshold_db(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { f32::NAN } else { 1e5 };
            let ev = det.process_sample(x);
            assert!(ev.strength.is_finite() && ev.threshold.is_finite());
        }

        det.reset();
        assert_eq!(det.novelty(), 0.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut det = OnsetDetector::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let ev = det.process_sample(x);
            assert!(ev.strength.is_finite() && ev.threshold.is_finite());
        }
    }
}
