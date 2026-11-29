//! Real-time MFCC / spectral-envelope descriptor extractor and live audio similarity matcher.
//!
//! Computes Mel-Frequency Cepstral Coefficients (MFCCs) using a pre-allocated triangular Mel
//! filterbank, log-band energies, orthonormal DCT-II projection, and sinusoidal liftering.
//! Templates are stored in a fixed-capacity bank allocated in [`AudioSimilarityMatcher::new`],
//! allowing zero-allocation cosine or Euclidean distance matching on the audio thread.

use crate::synthesis::spectral::{Complex, Fft};
use std::f32::consts::{PI, TAU};

/// Default number of MFCC coefficients extracted per frame.
pub const DEFAULT_NUM_MFCC: usize = 13;
/// Maximum MFCC coefficients supported in [`AudioDescriptor`].
pub const MAX_MFCC_COEFFS: usize = 20;
/// Default number of triangular Mel filterbank channels.
pub const DEFAULT_MEL_BANDS: usize = 26;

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

#[inline(always)]
fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

#[inline(always)]
fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}

/// Distance metric used by [`AudioSimilarityMatcher`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DistanceMetric {
    /// Cosine distance `1.0 - cos(theta)` in `0.0..=2.0` (scale-invariant).
    #[default]
    Cosine,
    /// L2 Euclidean distance between descriptor vectors.
    Euclidean,
}

/// Compact spectral-envelope MFCC descriptor for one audio frame or template.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioDescriptor {
    /// Liftered MFCC coefficients (`c[0]` is log energy; `c[1..]` capture spectral envelope).
    pub mfcc: [f32; MAX_MFCC_COEFFS],
    /// Active coefficient count (`<= MAX_MFCC_COEFFS`).
    pub num_coeffs: usize,
    /// Frame RMS level in dBFS.
    pub energy_db: f32,
    /// False if the frame was silent/below floor.
    pub valid: bool,
}

impl Default for AudioDescriptor {
    fn default() -> Self {
        Self {
            mfcc: [0.0; MAX_MFCC_COEFFS],
            num_coeffs: DEFAULT_NUM_MFCC,
            energy_db: -144.0,
            valid: false,
        }
    }
}

/// Ranked similarity match against a registered template.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchResult {
    /// Slot index inside the matcher's template bank.
    pub index: usize,
    /// Caller-assigned template identifier.
    pub id: u32,
    /// Distance under the active [`DistanceMetric`] (smaller = closer).
    pub distance: f32,
    /// Normalized similarity score in `0.0..=1.0` (`1.0` = exact match).
    pub similarity: f32,
}

#[derive(Debug, Clone, Copy)]
struct TemplateSlot {
    id: u32,
    descriptor: AudioDescriptor,
}

/// Real-time, zero-allocation MFCC extractor and template similarity matcher.
#[derive(Debug, Clone)]
pub struct AudioSimilarityMatcher {
    sample_rate: f32,
    fft: Fft,
    fft_size: usize,
    hop_size: usize,
    num_mel_bands: usize,
    num_mfcc: usize,
    include_c0: bool,
    metric: DistanceMetric,
    smoothing: f32,

    window: Vec<f32>,
    ring_buf: Vec<f32>,
    ring_write: usize,
    hop_counter: usize,
    spectrum: Vec<Complex>,
    power_spec: Vec<f32>,

    mel_start_bin: Vec<usize>,
    mel_end_bin: Vec<usize>,
    mel_weights: Vec<f32>,
    mel_stride: usize,
    mel_energies: Vec<f32>,

    dct_matrix: Vec<f32>,
    lifter: [f32; MAX_MFCC_COEFFS],

    templates: Vec<TemplateSlot>,
    max_templates: usize,
    latest_desc: AudioDescriptor,
}

impl Default for AudioSimilarityMatcher {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl AudioSimilarityMatcher {
    /// Create a matcher with default `1024`-sample FFT, `256`-sample hop, and `64` template slots.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 1024, 256, 64)
    }

    /// Create a matcher with explicit FFT size, hop size, and fixed template capacity.
    pub fn with_config(
        sample_rate: f32,
        fft_size: usize,
        hop_size: usize,
        max_templates: usize,
    ) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let size = fft_size.clamp(128, 4096).next_power_of_two();
        let hop = hop_size.clamp(1, size);
        let num_mel = DEFAULT_MEL_BANDS;
        let num_mfcc = DEFAULT_NUM_MFCC.min(MAX_MFCC_COEFFS);
        let bins = size / 2 + 1;

        let window: Vec<f32> = (0..size)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / size as f32).cos())
            .collect();

        // Build triangular Mel filterbank over [40 Hz, min(sr*0.45, 16000 Hz)].
        let f_min = 40.0f32;
        let f_max = (sr * 0.45).min(16_000.0).max(f_min + 100.0);
        let mel_min = hz_to_mel(f_min);
        let mel_max = hz_to_mel(f_max);

        let mut mel_points = Vec::with_capacity(num_mel + 2);
        for m in 0..(num_mel + 2) {
            let mel = mel_min + (mel_max - mel_min) * (m as f32 / (num_mel + 1) as f32);
            let hz = mel_to_hz(mel);
            let bin = ((hz / sr) * size as f32).round() as usize;
            mel_points.push(bin.clamp(1, bins - 1));
        }

        let mel_stride = bins;
        let mut mel_weights = vec![0.0f32; num_mel * mel_stride];
        let mut mel_start_bin = vec![0usize; num_mel];
        let mut mel_end_bin = vec![0usize; num_mel];

        for m in 0..num_mel {
            let left = mel_points[m];
            let center = mel_points[m + 1].max(left + 1).min(bins - 1);
            let right = mel_points[m + 2].max(center + 1).min(bins);
            mel_start_bin[m] = left;
            mel_end_bin[m] = right;

            for k in left..center {
                let denom = (center - left).max(1) as f32;
                mel_weights[m * mel_stride + k] = (k - left) as f32 / denom;
            }
            for k in center..right {
                let denom = (right - center).max(1) as f32;
                mel_weights[m * mel_stride + k] = (right - k) as f32 / denom;
            }
        }

        // Precompute orthonormal DCT-II matrix [num_mfcc x num_mel].
        let mut dct_matrix = vec![0.0f32; num_mfcc * num_mel];
        for c in 0..num_mfcc {
            let scale = if c == 0 {
                (1.0 / num_mel as f32).sqrt()
            } else {
                (2.0 / num_mel as f32).sqrt()
            };
            for m in 0..num_mel {
                let angle = PI * (c as f32) * (m as f32 + 0.5) / num_mel as f32;
                dct_matrix[c * num_mel + m] = scale * angle.cos();
            }
        }

        // Standard HTK sinusoidal lifter (L = 22).
        let mut lifter = [1.0f32; MAX_MFCC_COEFFS];
        let lifter_l = 22.0f32;
        for (c, slot) in lifter.iter_mut().enumerate().take(num_mfcc) {
            if c > 0 {
                *slot = 1.0 + 0.5 * lifter_l * (PI * c as f32 / lifter_l).sin();
            }
        }

        let cap = max_templates.max(1);
        Self {
            sample_rate: sr,
            fft: Fft::new(size),
            fft_size: size,
            hop_size: hop,
            num_mel_bands: num_mel,
            num_mfcc,
            include_c0: false,
            metric: DistanceMetric::Cosine,
            smoothing: 0.0,
            window,
            ring_buf: vec![0.0; size],
            ring_write: 0,
            hop_counter: 0,
            spectrum: vec![Complex::zero(); size],
            power_spec: vec![0.0; bins],
            mel_start_bin,
            mel_end_bin,
            mel_weights,
            mel_stride,
            mel_energies: vec![0.0; num_mel],
            dct_matrix,
            lifter,
            templates: Vec::with_capacity(cap),
            max_templates: cap,
            latest_desc: AudioDescriptor::default(),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Number of currently registered templates.
    #[inline(always)]
    pub fn template_count(&self) -> usize {
        self.templates.len()
    }

    /// Maximum pre-allocated template capacity.
    #[inline(always)]
    pub fn template_capacity(&self) -> usize {
        self.max_templates
    }

    /// Most recently extracted streaming descriptor.
    #[inline(always)]
    pub fn latest_descriptor(&self) -> AudioDescriptor {
        self.latest_desc
    }

    /// Select distance metric ([`DistanceMetric::Cosine`] or [`DistanceMetric::Euclidean`]).
    pub fn set_metric(&mut self, metric: DistanceMetric) {
        self.metric = metric;
    }

    /// Set exponential descriptor smoothing across hops (`0.0` = none, `0.95` = heavy).
    pub fn set_smoothing(&mut self, smoothing: f32) {
        self.smoothing = sanitize(smoothing, 0.0, 0.0, 0.98);
    }

    /// Whether to include `c[0]` (overall energy) in distance calculations (default `false` for gain invariance).
    pub fn set_include_c0(&mut self, include: bool) {
        self.include_c0 = include;
    }

    /// Clear all registered templates without releasing allocated capacity.
    pub fn clear_templates(&mut self) {
        self.templates.clear();
    }

    /// Reset streaming ring buffer and smoothed descriptor state (keeps registered templates).
    pub fn reset(&mut self) {
        self.ring_buf.fill(0.0);
        self.ring_write = 0;
        self.hop_counter = 0;
        self.latest_desc = AudioDescriptor::default();
    }

    /// Register a pre-extracted descriptor under `id`. Returns `None` if the bank is at capacity.
    pub fn register_template(&mut self, id: u32, desc: AudioDescriptor) -> Option<usize> {
        if self.templates.len() >= self.max_templates {
            return None;
        }
        let idx = self.templates.len();
        self.templates.push(TemplateSlot {
            id,
            descriptor: desc,
        });
        Some(idx)
    }

    /// Extract an MFCC descriptor from `samples` and register it under `id`.
    /// Returns `None` if the template bank is full.
    pub fn register_template_from_audio(&mut self, id: u32, samples: &[f32]) -> Option<usize> {
        if self.templates.len() >= self.max_templates {
            return None;
        }
        let desc = self.extract_frame(samples);
        self.register_template(id, desc)
    }

    /// Extract an [`AudioDescriptor`] from a contiguous frame without modifying the streaming ring.
    pub fn extract_frame(&mut self, frame: &[f32]) -> AudioDescriptor {
        let n = self.fft_size;
        let len = frame.len().min(n);
        let mut rms_acc = 0.0f64;

        for i in 0..n {
            let x = if i < len && frame[i].is_finite() {
                frame[i]
            } else {
                0.0
            };
            if i < len {
                rms_acc += (x as f64) * (x as f64);
            }
            self.spectrum[i] = Complex::new(x * self.window[i], 0.0);
        }

        let rms = if len > 0 {
            (rms_acc / len as f64).sqrt() as f32
        } else {
            0.0
        };
        self.compute_mfcc_from_spectrum(rms)
    }

    /// Push one streaming sample. Returns `Some(MatchResult)` on completed hops when templates exist.
    #[inline]
    pub fn process_sample(&mut self, sample: f32) -> Option<MatchResult> {
        let s = if sample.is_finite() { sample } else { 0.0 };
        self.ring_buf[self.ring_write] = s;
        self.ring_write = (self.ring_write + 1) % self.fft_size;
        self.hop_counter += 1;

        if self.hop_counter < self.hop_size {
            return None;
        }
        self.hop_counter = 0;

        let n = self.fft_size;
        let mut rms_acc = 0.0f64;
        for i in 0..n {
            let idx = (self.ring_write + i) % n;
            let x = self.ring_buf[idx];
            rms_acc += (x as f64) * (x as f64);
            self.spectrum[i] = Complex::new(x * self.window[i], 0.0);
        }
        let rms = (rms_acc / n as f64).sqrt() as f32;
        let raw_desc = self.compute_mfcc_from_spectrum(rms);

        if self.smoothing > 0.0 && self.latest_desc.valid && raw_desc.valid {
            let a = self.smoothing;
            let b = 1.0 - a;
            for i in 0..self.num_mfcc {
                self.latest_desc.mfcc[i] =
                    flush_denormal(a * self.latest_desc.mfcc[i] + b * raw_desc.mfcc[i]);
            }
            self.latest_desc.energy_db = raw_desc.energy_db;
        } else {
            self.latest_desc = raw_desc;
        }

        self.match_descriptor(&self.latest_desc)
    }

    /// Process a block of samples, returning the latest match result if a hop completed.
    pub fn process_block(&mut self, samples: &[f32]) -> Option<MatchResult> {
        let mut latest_match = None;
        for &s in samples {
            if let Some(m) = self.process_sample(s) {
                latest_match = Some(m);
            }
        }
        latest_match
    }

    /// Find the closest template to `query` without allocating.
    pub fn match_descriptor(&self, query: &AudioDescriptor) -> Option<MatchResult> {
        if !query.valid || self.templates.is_empty() {
            return None;
        }
        let mut best: Option<MatchResult> = None;
        for (idx, slot) in self.templates.iter().enumerate() {
            if !slot.descriptor.valid {
                continue;
            }
            let (dist, sim) = self.distance_between(query, &slot.descriptor);
            match best {
                None => {
                    best = Some(MatchResult {
                        index: idx,
                        id: slot.id,
                        distance: dist,
                        similarity: sim,
                    });
                }
                Some(prev) if dist < prev.distance => {
                    best = Some(MatchResult {
                        index: idx,
                        id: slot.id,
                        distance: dist,
                        similarity: sim,
                    });
                }
                _ => {}
            }
        }
        best
    }

    /// Fill `out` with up to `out.len()` closest matches sorted by ascending distance.
    /// Returns the number of matches written. Zero allocations.
    pub fn top_k_matches(&self, query: &AudioDescriptor, out: &mut [MatchResult]) -> usize {
        if !query.valid || self.templates.is_empty() || out.is_empty() {
            return 0;
        }
        let mut count = 0usize;
        for (idx, slot) in self.templates.iter().enumerate() {
            if !slot.descriptor.valid {
                continue;
            }
            let (dist, sim) = self.distance_between(query, &slot.descriptor);
            let candidate = MatchResult {
                index: idx,
                id: slot.id,
                distance: dist,
                similarity: sim,
            };

            // Insertion sort into caller-supplied `out` slice.
            if count < out.len() {
                out[count] = candidate;
                count += 1;
            } else if dist < out[count - 1].distance {
                out[count - 1] = candidate;
            } else {
                continue;
            }

            let mut pos = count - 1;
            while pos > 0 && out[pos].distance < out[pos - 1].distance {
                out.swap(pos, pos - 1);
                pos -= 1;
            }
        }
        count
    }

    #[inline]
    fn distance_between(&self, a: &AudioDescriptor, b: &AudioDescriptor) -> (f32, f32) {
        let start = if self.include_c0 { 0 } else { 1 };
        let count = a.num_coeffs.min(b.num_coeffs).min(MAX_MFCC_COEFFS);
        if start >= count {
            return (0.0, 1.0);
        }

        match self.metric {
            DistanceMetric::Cosine => {
                let mut dot = 0.0f32;
                let mut na = 0.0f32;
                let mut nb = 0.0f32;
                for i in start..count {
                    let va = a.mfcc[i];
                    let vb = b.mfcc[i];
                    dot += va * vb;
                    na += va * va;
                    nb += vb * vb;
                }
                let denom = (na * nb).sqrt();
                let cos_sim = if denom > 1e-12 {
                    (dot / denom).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let dist = (1.0 - cos_sim).max(0.0);
                let sim = (0.5 * (cos_sim + 1.0)).clamp(0.0, 1.0);
                (dist, sim)
            }
            DistanceMetric::Euclidean => {
                let mut sum_sq = 0.0f32;
                for i in start..count {
                    let d = a.mfcc[i] - b.mfcc[i];
                    sum_sq += d * d;
                }
                let dist = sum_sq.sqrt();
                let sim = 1.0 / (1.0 + dist);
                (dist, sim)
            }
        }
    }

    fn compute_mfcc_from_spectrum(&mut self, rms: f32) -> AudioDescriptor {
        let energy_db = if rms > 1e-12 {
            20.0 * rms.log10()
        } else {
            -144.0
        };

        if rms < 1e-7 {
            return AudioDescriptor {
                mfcc: [0.0; MAX_MFCC_COEFFS],
                num_coeffs: self.num_mfcc,
                energy_db,
                valid: false,
            };
        }

        self.fft.forward(&mut self.spectrum);
        let half = self.fft_size / 2;
        for k in 0..=half {
            let c = self.spectrum[k];
            self.power_spec[k] = c.re * c.re + c.im * c.im;
        }

        for m in 0..self.num_mel_bands {
            let start = self.mel_start_bin[m];
            let end = self.mel_end_bin[m];
            let row = m * self.mel_stride;
            let mut sum = 0.0f32;
            for k in start..end {
                sum += self.power_spec[k] * self.mel_weights[row + k];
            }
            self.mel_energies[m] = sum.max(1e-12).ln();
        }

        let mut mfcc = [0.0f32; MAX_MFCC_COEFFS];
        for c in 0..self.num_mfcc {
            let row = c * self.num_mel_bands;
            let mut acc = 0.0f32;
            for m in 0..self.num_mel_bands {
                acc += self.dct_matrix[row + m] * self.mel_energies[m];
            }
            mfcc[c] = acc * self.lifter[c];
        }

        AudioDescriptor {
            mfcc,
            num_coeffs: self.num_mfcc,
            energy_db,
            valid: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn saw_signal(freq: f32, sr: f32, len: usize, amp: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let phase = (freq * i as f32 / sr).fract();
                amp * (2.0 * phase - 1.0)
            })
            .collect()
    }

    #[test]
    fn silence_returns_invalid_descriptor_and_no_match() {
        let mut matcher = AudioSimilarityMatcher::new(48_000.0);
        let desc = matcher.extract_frame(&vec![0.0; 1024]);
        assert!(!desc.valid);
        assert!(matcher.match_descriptor(&desc).is_none());
    }

    #[test]
    fn discriminates_three_timbre_classes_across_gain_changes() {
        let sr = 48_000.0;
        let mut matcher = AudioSimilarityMatcher::with_config(sr, 1024, 256, 8);

        let low_sine: Vec<f32> = (0..1024)
            .map(|i| (TAU * 220.0 * i as f32 / sr).sin())
            .collect();
        let bright_saw = saw_signal(330.0, sr, 1024, 1.0);
        let mut seed = 0x1357_9BDFu32;
        let noise: Vec<f32> = (0..1024)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
            })
            .collect();

        matcher.register_template_from_audio(1, &low_sine).unwrap();
        matcher.register_template_from_audio(2, &bright_saw).unwrap();
        matcher.register_template_from_audio(3, &noise).unwrap();

        // Self-match exactness
        let q_saw = matcher.extract_frame(&bright_saw);
        let m_saw = matcher.match_descriptor(&q_saw).unwrap();
        assert_eq!(m_saw.id, 2);
        assert!(m_saw.distance < 1e-5);
        assert!(m_saw.similarity > 0.999);

        // Gain-scaled query (0.25x amplitude) still matches class 1 under Cosine and Euclidean
        let quiet_sine: Vec<f32> = low_sine.iter().map(|s| s * 0.25).collect();
        let q_quiet = matcher.extract_frame(&quiet_sine);
        assert_eq!(matcher.match_descriptor(&q_quiet).unwrap().id, 1);

        matcher.set_metric(DistanceMetric::Euclidean);
        assert_eq!(matcher.match_descriptor(&q_quiet).unwrap().id, 1);

        // Top-k ordering
        let mut top = [MatchResult {
            index: 0,
            id: 0,
            distance: 0.0,
            similarity: 0.0,
        }; 3];
        let q_noise = matcher.extract_frame(&noise);
        let written = matcher.top_k_matches(&q_noise, &mut top);
        assert_eq!(written, 3);
        assert_eq!(top[0].id, 3);
        assert!(top[0].distance <= top[1].distance && top[1].distance <= top[2].distance);
    }

    #[test]
    fn template_capacity_saturation_is_safe_and_streaming_works() {
        let sr = 48_000.0;
        let mut matcher = AudioSimilarityMatcher::with_config(sr, 512, 128, 2);
        let tone: Vec<f32> = (0..512)
            .map(|i| (TAU * 440.0 * i as f32 / sr).sin())
            .collect();
        assert_eq!(matcher.register_template_from_audio(10, &tone), Some(0));
        assert_eq!(matcher.register_template_from_audio(20, &tone), Some(1));
        assert_eq!(matcher.register_template_from_audio(30, &tone), None);
        assert_eq!(matcher.template_count(), 2);

        let res = matcher.process_block(&tone);
        assert!(res.is_some());
        assert_eq!(res.unwrap().id, 10);
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut matcher = AudioSimilarityMatcher::new(48_000.0);
        matcher.set_smoothing(f32::NAN);

        let tone: Vec<f32> = (0..1024)
            .map(|i| (TAU * 440.0 * i as f32 / 48_000.0).sin())
            .collect();
        matcher.register_template_from_audio(1, &tone);

        let mut seed = 0xABCD_1234u32;
        for i in 0..4096 {
            let x = if i % 99 == 0 {
                f32::NAN
            } else if i % 131 == 0 {
                f32::NEG_INFINITY
            } else {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0) * 1e3
            };
            if let Some(m) = matcher.process_sample(x) {
                assert!(m.distance.is_finite() && m.similarity.is_finite());
            }
        }
    }
}
