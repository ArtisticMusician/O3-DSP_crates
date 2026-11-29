//! Real-time musical structural boundary detector using a fixed-ring self-similarity matrix
//! and Foote's Gaussian-tapered checkerboard novelty kernel.
//!
//! Each analysis hop extracts a compact 18-dimensional unit-norm feature vector combining:
//! - **12-bin Pitch-Class Profile (Chroma)** capturing harmonic/chordal content.
//! - **6-band Log-Spaced Spectral Timbre Energy** capturing orchestration/brightness shifts.
//!
//! A fixed circular ring of `2 * L` feature frames represents the immediate past (`L` frames)
//! and immediate future/current (`L` frames) around the center point. Evaluating the checkerboard
//! kernel over the cosine self-similarity matrix detects verse/chorus transitions, key changes,
//! and instrumentation drops in real time with zero heap allocations after construction.

use crate::synthesis::spectral::{Complex, Fft};
use std::f32::consts::TAU;

const CHROMA_BINS: usize = 12;
const TIMBRE_BANDS: usize = 6;
const FEAT_DIM: usize = CHROMA_BINS + TIMBRE_BANDS;
const NOVELTY_HIST_LEN: usize = 32;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

/// Structural segmentation event returned by [`StructuralSegmenter::process_sample`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SegmentEvent {
    /// True on the exact sample a structural section boundary is detected.
    pub boundary_detected: bool,
    /// Self-similarity checkerboard novelty score (`0.0..=1.0`).
    pub novelty: f32,
    /// Current adaptive novelty threshold.
    pub threshold: f32,
    /// Monotonically incremented section counter (starts at `0`).
    pub section_index: u32,
    /// Most recent L2-normalized 12-bin chroma vector (`C`..`B`).
    pub chroma: [f32; CHROMA_BINS],
}

/// Real-time, zero-allocation structural section boundary detector.
#[derive(Debug, Clone)]
pub struct StructuralSegmenter {
    sample_rate: f32,
    fft: Fft,
    fft_size: usize,
    hop_size: usize,
    ring_len: usize,

    window: Vec<f32>,
    ring_audio: Vec<f32>,
    audio_write: usize,
    hop_counter: usize,
    spectrum: Vec<Complex>,

    bin_to_chroma: Vec<Option<usize>>,
    bin_to_band: Vec<usize>,
    feature_ring: Vec<[f32; FEAT_DIM]>,
    feature_write: usize,
    frames_filled: usize,

    checker_weights: Vec<f32>,
    novelty_hist: [f32; NOVELTY_HIST_LEN],
    novelty_idx: usize,
    prev_novelty: f32,
    prev2_novelty: f32,

    chroma_weight: f32,
    threshold_mult: f32,
    threshold_offset: f32,
    min_section_frames: usize,
    frames_since_boundary: usize,
    section_index: u32,
    last_chroma: [f32; CHROMA_BINS],
    last_novelty: f32,
}

impl Default for StructuralSegmenter {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl StructuralSegmenter {
    /// Create a structural segmenter with default `2048`-sample FFT, `1024`-sample hop,
    /// and `8`-frame kernel half-width (`16`-frame total window).
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 2048, 1024, 8)
    }

    /// Create a structural segmenter with explicit FFT size, hop size, and checkerboard half-width.
    pub fn with_config(
        sample_rate: f32,
        fft_size: usize,
        hop_size: usize,
        kernel_half_frames: usize,
    ) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let size = fft_size.clamp(256, 8192).next_power_of_two();
        let hop = hop_size.clamp(1, size);
        let half_k = kernel_half_frames.clamp(2, 32);
        let ring_len = half_k * 2;
        let bins = size / 2 + 1;

        let window: Vec<f32> = (0..size)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / size as f32).cos())
            .collect();

        let bin_hz = sr / size as f32;
        let mut bin_to_chroma = Vec::with_capacity(bins);
        let mut bin_to_band = Vec::with_capacity(bins);
        let band_edges = [120.0f32, 300.0, 750.0, 1800.0, 4500.0];

        for k in 0..bins {
            let freq = k as f32 * bin_hz;
            if freq >= 55.0 && freq <= 5000.0 {
                let midi = 69.0 + 12.0 * (freq / 440.0).log2();
                let pc = (midi.round() as i32).rem_euclid(12) as usize;
                bin_to_chroma.push(Some(pc));
            } else {
                bin_to_chroma.push(None);
            }

            let mut band = TIMBRE_BANDS - 1;
            for (b_idx, &edge) in band_edges.iter().enumerate() {
                if freq < edge {
                    band = b_idx;
                    break;
                }
            }
            bin_to_band.push(band);
        }

        // Precompute normalized Gaussian-tapered checkerboard weights over `ring_len x ring_len`.
        let mut checker_weights = vec![0.0f32; ring_len * ring_len];
        let center = (half_k as f32) - 0.5;
        let sigma = (half_k as f32 * 0.5).max(1.0);
        let mut pos_sum = 0.0f32;

        for i in 0..ring_len {
            for j in 0..ring_len {
                let di = i as f32 - center;
                let dj = j as f32 - center;
                let gauss = (-(di * di + dj * dj) / (2.0 * sigma * sigma)).exp();
                let in_a_i = i < half_k;
                let in_a_j = j < half_k;
                let sign = if in_a_i == in_a_j { 1.0 } else { -1.0 };
                let w = sign * gauss;
                checker_weights[i * ring_len + j] = w;
                if sign > 0.0 {
                    pos_sum += gauss;
                }
            }
        }
        let norm = if pos_sum > 1e-9 { 1.0 / pos_sum } else { 1.0 };
        for w in &mut checker_weights {
            *w *= norm;
        }

        let frames_per_sec = sr / hop as f32;
        let min_section_frames = (1.5 * frames_per_sec).round().max(1.0) as usize;

        Self {
            sample_rate: sr,
            fft: Fft::new(size),
            fft_size: size,
            hop_size: hop,
            ring_len,
            window,
            ring_audio: vec![0.0; size],
            audio_write: 0,
            hop_counter: 0,
            spectrum: vec![Complex::zero(); size],
            bin_to_chroma,
            bin_to_band,
            feature_ring: vec![[0.0; FEAT_DIM]; ring_len],
            feature_write: 0,
            frames_filled: 0,
            checker_weights,
            novelty_hist: [0.0; NOVELTY_HIST_LEN],
            novelty_idx: 0,
            prev_novelty: 0.0,
            prev2_novelty: 0.0,
            chroma_weight: 0.65,
            threshold_mult: 1.5,
            threshold_offset: 0.08,
            min_section_frames,
            frames_since_boundary: min_section_frames,
            section_index: 0,
            last_chroma: [0.0; CHROMA_BINS],
            last_novelty: 0.0,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Most recently computed checkerboard novelty value.
    #[inline(always)]
    pub fn current_novelty(&self) -> f32 {
        self.last_novelty
    }

    /// Most recent 12-bin normalized chroma vector.
    #[inline(always)]
    pub fn current_chroma(&self) -> [f32; CHROMA_BINS] {
        self.last_chroma
    }

    /// Number of detected section transitions so far.
    #[inline(always)]
    pub fn section_count(&self) -> u32 {
        self.section_index
    }

    /// Set relative weight of chroma vs timbre bands (`0.0..=1.0`, default `0.65`).
    pub fn set_chroma_weight(&mut self, weight: f32) {
        self.chroma_weight = sanitize(weight, 0.65, 0.0, 1.0);
    }

    /// Set adaptive novelty threshold multiplier (`1.0..=5.0`, default `1.5`).
    pub fn set_threshold_multiplier(&mut self, mult: f32) {
        self.threshold_mult = sanitize(mult, 1.5, 1.0, 5.0);
    }

    /// Set additive novelty threshold floor (`0.0..=0.8`, default `0.08`).
    pub fn set_threshold_offset(&mut self, offset: f32) {
        self.threshold_offset = sanitize(offset, 0.08, 0.0, 0.8);
    }

    /// Set minimum section duration in seconds before another boundary can fire (`0.2..=30.0`).
    pub fn set_min_section_seconds(&mut self, seconds: f32) {
        let sec = sanitize(seconds, 1.5, 0.2, 30.0);
        let frames_per_sec = self.sample_rate / self.hop_size as f32;
        self.min_section_frames = (sec * frames_per_sec).round().max(1.0) as usize;
    }

    /// Reset audio ring, feature history, and section counter.
    pub fn reset(&mut self) {
        self.ring_audio.fill(0.0);
        for f in &mut self.feature_ring {
            *f = [0.0; FEAT_DIM];
        }
        self.audio_write = 0;
        self.hop_counter = 0;
        self.feature_write = 0;
        self.frames_filled = 0;
        self.novelty_hist = [0.0; NOVELTY_HIST_LEN];
        self.novelty_idx = 0;
        self.prev_novelty = 0.0;
        self.prev2_novelty = 0.0;
        self.frames_since_boundary = self.min_section_frames;
        self.section_index = 0;
        self.last_chroma = [0.0; CHROMA_BINS];
        self.last_novelty = 0.0;
    }

    /// Process one streaming audio sample and return the segmentation state.
    #[inline]
    pub fn process_sample(&mut self, sample: f32) -> SegmentEvent {
        let s = if sample.is_finite() { sample } else { 0.0 };
        self.ring_audio[self.audio_write] = s;
        self.audio_write = (self.audio_write + 1) % self.fft_size;
        self.hop_counter += 1;

        if self.hop_counter < self.hop_size {
            return SegmentEvent {
                boundary_detected: false,
                novelty: self.last_novelty,
                threshold: self.current_threshold(),
                section_index: self.section_index,
                chroma: self.last_chroma,
            };
        }
        self.hop_counter = 0;
        self.evaluate_hop()
    }

    /// Process a block of samples, invoking `on_boundary(sample_index, event)` when a boundary fires.
    pub fn process_block<F>(&mut self, samples: &[f32], mut on_boundary: F)
    where
        F: FnMut(usize, SegmentEvent),
    {
        for (idx, &s) in samples.iter().enumerate() {
            let ev = self.process_sample(s);
            if ev.boundary_detected {
                on_boundary(idx, ev);
            }
        }
    }

    #[inline(always)]
    fn current_threshold(&self) -> f32 {
        let mean: f32 =
            self.novelty_hist.iter().copied().sum::<f32>() / NOVELTY_HIST_LEN as f32;
        mean * self.threshold_mult + self.threshold_offset
    }

    fn evaluate_hop(&mut self) -> SegmentEvent {
        let n = self.fft_size;
        let half = n / 2;

        for i in 0..n {
            let idx = (self.audio_write + i) % n;
            self.spectrum[i] = Complex::new(self.ring_audio[idx] * self.window[i], 0.0);
        }
        self.fft.forward(&mut self.spectrum);

        let mut feat = [0.0f32; FEAT_DIM];
        let mut chroma_energy = 0.0f64;
        let mut band_energy = 0.0f64;

        for k in 1..=half {
            let mag = self.spectrum[k].magnitude();
            let pwr = mag * mag;
            if let Some(pc) = self.bin_to_chroma[k] {
                feat[pc] += pwr;
                chroma_energy += pwr as f64;
            }
            let b = self.bin_to_band[k];
            feat[CHROMA_BINS + b] += pwr;
            band_energy += pwr as f64;
        }

        // Log-compress & L2-normalize chroma and timbre subspaces independently.
        let cw = self.chroma_weight;
        let tw = 1.0 - cw;

        if chroma_energy > 1e-18 {
            let mut norm2 = 0.0f32;
            for c in 0..CHROMA_BINS {
                feat[c] = (1.0 + feat[c] * 100.0).ln();
                norm2 += feat[c] * feat[c];
            }
            let inv = if norm2 > 1e-12 { cw / norm2.sqrt() } else { 0.0 };
            for c in 0..CHROMA_BINS {
                let v = feat[c] * inv;
                feat[c] = v;
                self.last_chroma[c] = if cw > 1e-6 { v / cw } else { 0.0 };
            }
        } else {
            self.last_chroma = [0.0; CHROMA_BINS];
        }

        if band_energy > 1e-18 {
            let mut norm2 = 0.0f32;
            for b in 0..TIMBRE_BANDS {
                let idx = CHROMA_BINS + b;
                feat[idx] = (1.0 + feat[idx] * 100.0).ln();
                norm2 += feat[idx] * feat[idx];
            }
            let inv = if norm2 > 1e-12 { tw / norm2.sqrt() } else { 0.0 };
            for b in 0..TIMBRE_BANDS {
                feat[CHROMA_BINS + b] *= inv;
            }
        }

        self.feature_ring[self.feature_write] = feat;
        self.feature_write = (self.feature_write + 1) % self.ring_len;
        self.frames_filled = (self.frames_filled + 1).min(self.ring_len);
        self.frames_since_boundary += 1;

        let mut novelty = 0.0f32;
        if self.frames_filled == self.ring_len {
            let rlen = self.ring_len;
            let mut acc = 0.0f32;
            for i in 0..rlen {
                let fi = &self.feature_ring[(self.feature_write + i) % rlen];
                let norm_i: f32 = fi.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm_i <= 1e-9 {
                    continue;
                }
                for j in 0..rlen {
                    let fj = &self.feature_ring[(self.feature_write + j) % rlen];
                    let norm_j: f32 = fj.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if norm_j <= 1e-9 {
                        continue;
                    }
                    let dot: f32 = fi.iter().zip(fj.iter()).map(|(a, b)| a * b).sum();
                    let sim = (dot / (norm_i * norm_j)).clamp(0.0, 1.0);
                    acc += self.checker_weights[i * rlen + j] * sim;
                }
            }
            novelty = acc.clamp(0.0, 1.0);
        }

        let threshold = self.current_threshold();
        self.novelty_hist[self.novelty_idx] = novelty;
        self.novelty_idx = (self.novelty_idx + 1) % NOVELTY_HIST_LEN;

        // Peak-pick: `prev_novelty` is a local maximum above threshold outside refractory cooldown.
        let is_peak = self.frames_filled == self.ring_len
            && self.prev_novelty > self.prev2_novelty
            && self.prev_novelty >= novelty
            && self.prev_novelty > threshold
            && self.frames_since_boundary >= self.min_section_frames;

        let boundary_detected = if is_peak {
            self.frames_since_boundary = 0;
            self.section_index = self.section_index.saturating_add(1);
            true
        } else {
            false
        };

        self.prev2_novelty = self.prev_novelty;
        self.prev_novelty = novelty;
        self.last_novelty = novelty;

        SegmentEvent {
            boundary_detected,
            novelty,
            threshold,
            section_index: self.section_index,
            chroma: self.last_chroma,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_and_steady_chord_produce_zero_boundaries() {
        let sr = 48_000.0;
        let mut seg = StructuralSegmenter::with_config(sr, 1024, 512, 6);

        for _ in 0..24_000 {
            let ev = seg.process_sample(0.0);
            assert!(!ev.boundary_detected);
        }
        assert_eq!(seg.section_count(), 0);

        // Warm up with the steady chord so the ring is full of the same section.
        seg.reset();
        for i in 0..32_000 {
            let t = i as f32 / sr;
            let chord = 0.4 * (TAU * 261.63 * t).sin()
                + 0.3 * (TAU * 329.63 * t).sin()
                + 0.3 * (TAU * 392.0 * t).sin();
            let ev = seg.process_sample(chord);
            if i >= 12_288 {
                assert!(!ev.boundary_detected, "steady chord triggered at sample {i}");
            }
        }
        assert_eq!(seg.section_count(), 0);
    }

    #[test]
    fn detects_verse_to_chorus_transition_and_a_b_a_sections() {
        let sr = 48_000.0;
        let mut seg = StructuralSegmenter::with_config(sr, 1024, 512, 6);
        seg.set_min_section_seconds(0.5);
        seg.set_threshold_offset(0.06);

        let mut boundaries = Vec::new();
        let total = 96_000; // 2.0 seconds: A (0..0.7s), B (0.7..1.4s), A (1.4..2.0s)
        for i in 0..total {
            let t = i as f32 / sr;
            let s = if t < 0.7 || t >= 1.4 {
                // Section A: warm low C major triad
                0.5 * (TAU * 130.81 * t).sin()
                    + 0.3 * (TAU * 164.81 * t).sin()
                    + 0.2 * (TAU * 196.00 * t).sin()
            } else {
                // Section B: bright high F# minor / fifths
                0.35 * (TAU * 739.99 * t).sin()
                    + 0.35 * (TAU * 1108.73 * t).sin()
                    + 0.30 * (TAU * 2217.46 * t).sin()
            };
            let ev = seg.process_sample(s);
            if ev.boundary_detected {
                boundaries.push(i);
            }
        }

        assert!(
            boundaries.len() >= 2,
            "expected >= 2 structural boundaries for A->B->A, got {:?}",
            boundaries
        );
        assert_eq!(seg.section_count() as usize, boundaries.len());
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut seg = StructuralSegmenter::new(48_000.0);
        seg.set_chroma_weight(f32::NAN);
        seg.set_threshold_multiplier(f32::INFINITY);
        seg.set_threshold_offset(f32::NEG_INFINITY);
        seg.set_min_section_seconds(f32::NAN);

        let mut seed = 0x55AA_33CCu32;
        for i in 0..16_384 {
            let x = if i % 251 == 0 {
                f32::NAN
            } else {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0) * 10.0
            };
            let ev = seg.process_sample(x);
            assert!(ev.novelty.is_finite() && ev.threshold.is_finite());
            assert!(ev.chroma.iter().all(|c| c.is_finite()));
        }
    }
}
