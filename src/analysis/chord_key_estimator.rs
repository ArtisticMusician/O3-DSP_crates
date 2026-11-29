//! Real-time STFT-to-12-bin chromagram extractor, Krumhansl-Schmuckler key detector,
//! and template-matched chord recognizer.
//!
//! Pre-allocates the FFT, Hann window, bin-to-chroma fractional mapping table, 24 normalized
//! Krumhansl-Schmuckler major/minor key profiles, and 108 normalized triad/seventh chord
//! templates in [`ChordKeyEstimator::new`]. Hot-path sample/block processing performs zero
//! heap allocations.

use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::spectral::{Complex, Fft};
use std::f32::consts::TAU;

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

/// Twelve equal-temperament pitch classes (`C = 0` .. `B = 11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(usize)]
pub enum PitchClass {
    #[default]
    C = 0,
    CSharp = 1,
    D = 2,
    DSharp = 3,
    E = 4,
    F = 5,
    FSharp = 6,
    G = 7,
    GSharp = 8,
    A = 9,
    ASharp = 10,
    B = 11,
}

impl PitchClass {
    /// Convert `0..12` (wrapping modulo 12) to [`PitchClass`].
    pub const fn from_index(idx: usize) -> Self {
        match idx % 12 {
            0 => Self::C,
            1 => Self::CSharp,
            2 => Self::D,
            3 => Self::DSharp,
            4 => Self::E,
            5 => Self::F,
            6 => Self::FSharp,
            7 => Self::G,
            8 => Self::GSharp,
            9 => Self::A,
            10 => Self::ASharp,
            _ => Self::B,
        }
    }
}

/// Musical key mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeyMode {
    #[default]
    Major,
    Minor,
}

/// Estimated musical key and confidence score.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct KeyEstimate {
    pub tonic: PitchClass,
    pub mode: KeyMode,
    /// Confidence in `0.0..=1.0`.
    pub confidence: f32,
    /// Pearson correlation with the winning Krumhansl-Schmuckler profile (`-1.0..=1.0`).
    pub correlation: f32,
}

/// Recognized chord quality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChordQuality {
    #[default]
    NoChord,
    Major,
    Minor,
    Diminished,
    Augmented,
    Major7,
    Minor7,
    Dominant7,
    Sus2,
    Sus4,
}

const CHORD_QUALITIES: [ChordQuality; 9] = [
    ChordQuality::Major,
    ChordQuality::Minor,
    ChordQuality::Diminished,
    ChordQuality::Augmented,
    ChordQuality::Major7,
    ChordQuality::Minor7,
    ChordQuality::Dominant7,
    ChordQuality::Sus2,
    ChordQuality::Sus4,
];

/// Estimated chord and confidence score.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ChordEstimate {
    pub root: PitchClass,
    pub quality: ChordQuality,
    /// Confidence in `0.0..=1.0`.
    pub confidence: f32,
    /// Cosine similarity with the winning template (`0.0..=1.0`).
    pub score: f32,
}

#[derive(Debug, Clone, Copy)]
struct ChordTemplate {
    root: PitchClass,
    quality: ChordQuality,
    weights: [f32; 12],
}

#[derive(Debug, Clone, Copy)]
struct KeyProfile {
    tonic: PitchClass,
    mode: KeyMode,
    weights: [f32; 12],
}

#[derive(Debug, Clone, Copy, Default)]
struct BinChromaMap {
    active: bool,
    bin_lo: usize,
    bin_hi: usize,
    w_lo: f32,
    w_hi: f32,
}

const KS_MAJOR: [f32; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];
const KS_MINOR: [f32; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];

fn normalize_l2(v: &mut [f32; 12]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-9 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn center_and_normalize(src: &[f32; 12]) -> [f32; 12] {
    let mean = src.iter().sum::<f32>() / 12.0;
    let mut out = [0.0f32; 12];
    for i in 0..12 {
        out[i] = src[i] - mean;
    }
    normalize_l2(&mut out);
    out
}

fn build_key_profiles() -> Vec<KeyProfile> {
    let mut profiles = Vec::with_capacity(24);
    let maj_base = center_and_normalize(&KS_MAJOR);
    let min_base = center_and_normalize(&KS_MINOR);
    for tonic_idx in 0..12 {
        let tonic = PitchClass::from_index(tonic_idx);
        let mut maj = [0.0f32; 12];
        let mut min = [0.0f32; 12];
        for pc in 0..12 {
            let rel = (pc + 12 - tonic_idx) % 12;
            maj[pc] = maj_base[rel];
            min[pc] = min_base[rel];
        }
        profiles.push(KeyProfile {
            tonic,
            mode: KeyMode::Major,
            weights: maj,
        });
        profiles.push(KeyProfile {
            tonic,
            mode: KeyMode::Minor,
            weights: min,
        });
    }
    profiles
}

fn build_chord_templates() -> Vec<ChordTemplate> {
    let mut templates = Vec::with_capacity(12 * 9);
    for root_idx in 0..12 {
        let root = PitchClass::from_index(root_idx);
        for &quality in &CHORD_QUALITIES {
            let mut w = [0.0f32; 12];
            let intervals: &[usize] = match quality {
                ChordQuality::Major => &[0, 4, 7],
                ChordQuality::Minor => &[0, 3, 7],
                ChordQuality::Diminished => &[0, 3, 6],
                ChordQuality::Augmented => &[0, 4, 8],
                ChordQuality::Major7 => &[0, 4, 7, 11],
                ChordQuality::Minor7 => &[0, 3, 7, 10],
                ChordQuality::Dominant7 => &[0, 4, 7, 10],
                ChordQuality::Sus2 => &[0, 2, 7],
                ChordQuality::Sus4 => &[0, 5, 7],
                ChordQuality::NoChord => &[],
            };
            for (pos, &iv) in intervals.iter().enumerate() {
                let pc = (root_idx + iv) % 12;
                w[pc] = if pos == 0 { 1.15 } else { 1.0 };
            }
            normalize_l2(&mut w);
            templates.push(ChordTemplate {
                root,
                quality,
                weights: w,
            });
        }
    }
    templates
}

/// Real-time, zero-allocation chromagram, chord, and key estimator.
#[derive(Debug, Clone)]
pub struct ChordKeyEstimator {
    sample_rate: f32,
    fft: Fft,
    fft_size: usize,
    hop_size: usize,
    tuning_hz: f32,
    silence_rms: f32,

    window: Vec<f32>,
    ring_buf: Vec<f32>,
    ring_write: usize,
    hop_counter: usize,
    spectrum: Vec<Complex>,
    bin_map: Vec<BinChromaMap>,

    chroma_short: [f32; 12],
    chroma_long: [f32; 12],
    short_alpha: f32,
    long_alpha: f32,

    chord_templates: Vec<ChordTemplate>,
    key_profiles: Vec<KeyProfile>,

    current_chord: ChordEstimate,
    current_key: KeyEstimate,
}

impl Default for ChordKeyEstimator {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl ChordKeyEstimator {
    /// Create an estimator with default `4096`-sample FFT and `1024`-sample hop.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 4096, 1024)
    }

    /// Create an estimator with explicit FFT and hop sizes (`fft_size` clamped to `1024..=8192`).
    pub fn with_config(sample_rate: f32, fft_size: usize, hop_size: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let size = fft_size.clamp(1024, 8192).next_power_of_two();
        let hop = hop_size.clamp(128, size);
        let bins = size / 2 + 1;

        let window: Vec<f32> = (0..size)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / size as f32).cos())
            .collect();

        let hop_sec = hop as f32 / sr;
        let short_alpha = (-hop_sec / 0.12).exp();
        let long_alpha = (-hop_sec / 2.5).exp();

        let mut est = Self {
            sample_rate: sr,
            fft: Fft::new(size),
            fft_size: size,
            hop_size: hop,
            tuning_hz: 440.0,
            silence_rms: db_to_linear_approx(-55.0),
            window,
            ring_buf: vec![0.0; size],
            ring_write: 0,
            hop_counter: 0,
            spectrum: vec![Complex::zero(); size],
            bin_map: vec![BinChromaMap::default(); bins],
            chroma_short: [0.0; 12],
            chroma_long: [0.0; 12],
            short_alpha,
            long_alpha,
            chord_templates: build_chord_templates(),
            key_profiles: build_key_profiles(),
            current_chord: ChordEstimate::default(),
            current_key: KeyEstimate::default(),
        };
        est.rebuild_bin_map();
        est
    }

    /// Set A4 reference tuning in Hz (`415.0..=466.0`, default `440.0`).
    pub fn set_tuning_hz(&mut self, a4_hz: f32) {
        self.tuning_hz = sanitize(a4_hz, 440.0, 415.0, 466.0);
        self.rebuild_bin_map();
    }

    /// Set silence gate threshold in dBFS (`-96.0..=-12.0`, default `-55.0`).
    pub fn set_silence_threshold_db(&mut self, db: f32) {
        self.silence_rms = db_to_linear_approx(sanitize(db, -55.0, -96.0, -12.0));
    }

    /// Current short-term normalized 12-bin chromagram (`C..B`).
    #[inline(always)]
    pub fn chroma(&self) -> &[f32; 12] {
        &self.chroma_short
    }

    /// Current long-term normalized 12-bin key chromagram (`C..B`).
    #[inline(always)]
    pub fn key_chroma(&self) -> &[f32; 12] {
        &self.chroma_long
    }

    /// Most recently estimated chord.
    #[inline(always)]
    pub fn current_chord(&self) -> ChordEstimate {
        self.current_chord
    }

    /// Most recently estimated musical key.
    #[inline(always)]
    pub fn current_key(&self) -> KeyEstimate {
        self.current_key
    }

    /// Reset ring buffers, chroma accumulators, and current estimates.
    pub fn reset(&mut self) {
        self.ring_buf.fill(0.0);
        self.ring_write = 0;
        self.hop_counter = 0;
        self.chroma_short = [0.0; 12];
        self.chroma_long = [0.0; 12];
        self.current_chord = ChordEstimate::default();
        self.current_key = KeyEstimate::default();
    }

    fn rebuild_bin_map(&mut self) {
        let bins = self.fft_size / 2 + 1;
        let bin_hz = self.sample_rate / self.fft_size as f32;
        for k in 0..bins {
            let freq = k as f32 * bin_hz;
            if freq < 55.0 || freq > 4000.0 {
                self.bin_map[k] = BinChromaMap::default();
                continue;
            }
            let midi = 69.0 + 12.0 * (freq / self.tuning_hz).log2();
            let pc_float = midi.rem_euclid(12.0);
            let b0 = (pc_float.floor() as usize) % 12;
            let b1 = (b0 + 1) % 12;
            let frac = pc_float - pc_float.floor();
            self.bin_map[k] = BinChromaMap {
                active: true,
                bin_lo: b0,
                bin_hi: b1,
                w_lo: 1.0 - frac,
                w_hi: frac,
            };
        }
    }

    /// Push one audio sample. Returns `true` when a hop frame was analyzed.
    #[inline]
    pub fn process_sample(&mut self, sample: f32) -> bool {
        let s = if sample.is_finite() { sample } else { 0.0 };
        self.ring_buf[self.ring_write] = s;
        self.ring_write = (self.ring_write + 1) % self.fft_size;
        self.hop_counter += 1;

        if self.hop_counter >= self.hop_size {
            self.hop_counter = 0;
            self.analyze_frame();
            true
        } else {
            false
        }
    }

    /// Process a block of audio samples. Returns `true` if at least one hop frame ran.
    pub fn process_block(&mut self, samples: &[f32]) -> bool {
        let mut updated = false;
        for &s in samples {
            if self.process_sample(s) {
                updated = true;
            }
        }
        updated
    }

    fn analyze_frame(&mut self) {
        let n = self.fft_size;
        let mut energy = 0.0f32;
        for i in 0..n {
            let x = self.ring_buf[(self.ring_write + i) % n];
            energy += x * x;
            self.spectrum[i] = Complex::new(x * self.window[i], 0.0);
        }
        let rms = (energy / n as f32).sqrt();
        if rms < self.silence_rms {
            self.current_chord = ChordEstimate {
                root: PitchClass::C,
                quality: ChordQuality::NoChord,
                confidence: 0.0,
                score: 0.0,
            };
            return;
        }

        self.fft.forward(&mut self.spectrum);

        let mut frame_chroma = [0.0f32; 12];
        let bins = n / 2 + 1;
        for k in 1..bins {
            let map = self.bin_map[k];
            if !map.active {
                continue;
            }
            let mag_sq = self.spectrum[k].re * self.spectrum[k].re
                + self.spectrum[k].im * self.spectrum[k].im;
            let mag = mag_sq.sqrt();
            frame_chroma[map.bin_lo] += mag * map.w_lo;
            frame_chroma[map.bin_hi] += mag * map.w_hi;
        }
        normalize_l2(&mut frame_chroma);

        for i in 0..12 {
            self.chroma_short[i] = flush_denormal(
                self.short_alpha * self.chroma_short[i]
                    + (1.0 - self.short_alpha) * frame_chroma[i],
            );
            self.chroma_long[i] = flush_denormal(
                self.long_alpha * self.chroma_long[i] + (1.0 - self.long_alpha) * frame_chroma[i],
            );
        }

        let mut short_norm = self.chroma_short;
        normalize_l2(&mut short_norm);

        let mut best_score = -1.0f32;
        let mut second_score = -1.0f32;
        let mut best_idx = 0usize;
        for (idx, tpl) in self.chord_templates.iter().enumerate() {
            let mut dot = 0.0f32;
            for i in 0..12 {
                dot += short_norm[i] * tpl.weights[i];
            }
            if dot > best_score {
                second_score = best_score;
                best_score = dot;
                best_idx = idx;
            } else if dot > second_score {
                second_score = dot;
            }
        }
        let winner = self.chord_templates[best_idx];
        let margin = (best_score - second_score).max(0.0);
        let chord_conf = (0.65 * best_score.clamp(0.0, 1.0) + 0.35 * (margin * 4.0).clamp(0.0, 1.0))
            .clamp(0.0, 1.0);
        self.current_chord = ChordEstimate {
            root: winner.root,
            quality: winner.quality,
            confidence: chord_conf,
            score: best_score.clamp(0.0, 1.0),
        };

        let long_centered = center_and_normalize(&self.chroma_long);
        let mut best_corr = -2.0f32;
        let mut second_corr = -2.0f32;
        let mut best_key_idx = 0usize;
        for (idx, prof) in self.key_profiles.iter().enumerate() {
            let mut dot = 0.0f32;
            for i in 0..12 {
                dot += long_centered[i] * prof.weights[i];
            }
            if dot > best_corr {
                second_corr = best_corr;
                best_corr = dot;
                best_key_idx = idx;
            } else if dot > second_corr {
                second_corr = dot;
            }
        }
        let key_winner = self.key_profiles[best_key_idx];
        let key_margin = (best_corr - second_corr).max(0.0);
        let key_conf = (0.6 * best_corr.clamp(0.0, 1.0) + 0.4 * (key_margin * 3.0).clamp(0.0, 1.0))
            .clamp(0.0, 1.0);
        self.current_key = KeyEstimate {
            tonic: key_winner.tonic,
            mode: key_winner.mode,
            confidence: key_conf,
            correlation: best_corr.clamp(-1.0, 1.0),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_chord(sr: f32, freqs: &[f32], len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let t = i as f32 / sr;
                let mut sum = 0.0f32;
                for &f in freqs {
                    sum += (TAU * f * t).sin() + 0.3 * (TAU * 2.0 * f * t).sin();
                }
                sum / freqs.len() as f32 * 0.4
            })
            .collect()
    }

    #[test]
    fn silence_reports_no_chord() {
        let mut est = ChordKeyEstimator::new(48_000.0);
        let silence = vec![0.0f32; 8192];
        est.process_block(&silence);
        assert_eq!(est.current_chord().quality, ChordQuality::NoChord);
    }

    #[test]
    fn recognizes_c_major_a_minor_and_g7_chords() {
        let sr = 48_000.0;
        let mut est = ChordKeyEstimator::new(sr);

        let cmaj = synth_chord(sr, &[261.63, 329.63, 392.00], 24_000);
        est.process_block(&cmaj);
        let c = est.current_chord();
        assert_eq!(c.root, PitchClass::C);
        assert_eq!(c.quality, ChordQuality::Major);
        assert!(c.confidence > 0.5);

        est.reset();
        let amin = synth_chord(sr, &[220.00, 261.63, 329.63], 24_000);
        est.process_block(&amin);
        let am = est.current_chord();
        assert_eq!(am.root, PitchClass::A);
        assert_eq!(am.quality, ChordQuality::Minor);

        est.reset();
        let g7 = synth_chord(sr, &[196.00, 246.94, 293.66, 349.23], 24_000);
        est.process_block(&g7);
        let g = est.current_chord();
        assert_eq!(g.root, PitchClass::G);
        assert_eq!(g.quality, ChordQuality::Dominant7);
    }

    #[test]
    fn recognizes_c_major_key_from_progression() {
        let sr = 48_000.0;
        let mut est = ChordKeyEstimator::new(sr);
        let chords = [
            &[261.63, 329.63, 392.00][..], // C
            &[174.61, 220.00, 261.63][..], // F
            &[196.00, 246.94, 293.66][..], // G
            &[261.63, 329.63, 392.00][..], // C
        ];
        for _ in 0..3 {
            for freqs in &chords {
                let buf = synth_chord(sr, freqs, 24_000);
                est.process_block(&buf);
            }
        }
        let key = est.current_key();
        assert_eq!(key.tonic, PitchClass::C);
        assert_eq!(key.mode, KeyMode::Major);
        assert!(key.correlation > 0.5);
    }

    #[test]
    fn extreme_and_nan_inputs_stay_finite() {
        let mut est = ChordKeyEstimator::new(48_000.0);
        est.set_tuning_hz(f32::NAN);
        est.set_silence_threshold_db(f32::INFINITY);
        for i in 0..8192 {
            let x = if i % 2 == 0 { f32::NAN } else { f32::INFINITY };
            est.process_sample(x);
        }
        assert!(est.current_chord().confidence.is_finite());
        assert!(est.current_key().confidence.is_finite());
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut est = ChordKeyEstimator::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            est.process_sample(x);
        }
        assert!(est.current_chord().confidence.is_finite());
        assert!(est.current_key().confidence.is_finite());
    }
}
