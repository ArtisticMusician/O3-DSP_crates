//! Harmonic-summation / salience-function polyphonic predominant F0 melody tracker
//! with voicing confidence and online Viterbi continuity smoothing.
//!
//! Computes an STFT magnitude spectrum, extracts up to [`MAX_SPECTRAL_PEAKS`] parabolically
//! interpolated spectral peaks, projects each peak across 8 harmonic sub-multiples onto a
//! 288-bin log-frequency salience grid (`20 cents/bin`, `C2..A6`), and tracks the optimal
//! continuous melody contour via fixed-memory online Viterbi dynamic programming.
//!
//! All buffers are pre-allocated in [`PredominantMelodyTracker::new`] /
//! [`PredominantMelodyTracker::with_config`]; hot paths perform zero heap allocations.

use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::spectral::{Complex, Fft};
use std::f32::consts::TAU;

/// Number of log-frequency salience bins (`20 cents/bin` = 5 bins per semitone).
pub const NUM_PITCH_BINS: usize = 288;
const MAX_SPECTRAL_PEAKS: usize = 64;
const NUM_HARMONICS: usize = 8;
const BASE_FMIN_HZ: f32 = 65.40639; // C2
const BINS_PER_OCTAVE: f32 = 60.0; // 1200 cents / 20 cents

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

/// Predominant melody estimate for the latest analysis hop.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MelodyEstimate {
    /// True when a pitched melody is detected above the voicing threshold.
    pub voiced: bool,
    /// Estimated fundamental frequency in Hz (`0.0` when unvoiced).
    pub frequency_hz: f32,
    /// Continuous MIDI note number (`0.0` when unvoiced).
    pub midi_note: f32,
    /// Voicing confidence in `0.0..=1.0`.
    pub voicing_confidence: f32,
}

/// Real-time, zero-allocation polyphonic predominant melody tracker.
#[derive(Debug, Clone)]
pub struct PredominantMelodyTracker {
    sample_rate: f32,
    fft: Fft,
    fft_size: usize,
    hop_size: usize,

    window: Vec<f32>,
    ring_buf: Vec<f32>,
    ring_write: usize,
    hop_counter: usize,
    spectrum: Vec<Complex>,
    magnitudes: Vec<f32>,

    peaks: [(f32, f32); MAX_SPECTRAL_PEAKS],
    salience: [f32; NUM_PITCH_BINS],
    prev_dp: [f32; NUM_PITCH_BINS],
    curr_dp: [f32; NUM_PITCH_BINS],

    active_min_bin: usize,
    active_max_bin: usize,
    voicing_threshold: f32,
    continuity_weight: f32,
    silence_rms: f32,

    voiced_state: bool,
    latest: MelodyEstimate,
}

impl Default for PredominantMelodyTracker {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl PredominantMelodyTracker {
    /// Create a melody tracker with default `2048`-sample FFT and `512`-sample hop.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 2048, 512)
    }

    /// Create a melody tracker with explicit FFT and hop sizes.
    pub fn with_config(sample_rate: f32, fft_size: usize, hop_size: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let size = fft_size.clamp(512, 8192).next_power_of_two();
        let hop = hop_size.clamp(64, size);
        let bins = size / 2 + 1;

        let window: Vec<f32> = (0..size)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / size as f32).cos())
            .collect();

        Self {
            sample_rate: sr,
            fft: Fft::new(size),
            fft_size: size,
            hop_size: hop,
            window,
            ring_buf: vec![0.0; size],
            ring_write: 0,
            hop_counter: 0,
            spectrum: vec![Complex::zero(); size],
            magnitudes: vec![0.0; bins],
            peaks: [(0.0, 0.0); MAX_SPECTRAL_PEAKS],
            salience: [0.0; NUM_PITCH_BINS],
            prev_dp: [0.0; NUM_PITCH_BINS],
            curr_dp: [0.0; NUM_PITCH_BINS],
            active_min_bin: 0,
            active_max_bin: NUM_PITCH_BINS - 1,
            voicing_threshold: 0.35,
            continuity_weight: 0.008,
            silence_rms: db_to_linear_approx(-55.0),
            voiced_state: false,
            latest: MelodyEstimate::default(),
        }
    }

    /// Restrict melody search range in Hz (`65.41..=1760.0`).
    pub fn set_freq_range(&mut self, min_hz: f32, max_hz: f32) {
        let lo_hz = sanitize(min_hz, BASE_FMIN_HZ, BASE_FMIN_HZ, 1600.0);
        let hi_hz = sanitize(max_hz, 1760.0, (lo_hz * 1.1).min(1760.0), 1760.0);
        let b_min = (BINS_PER_OCTAVE * (lo_hz / BASE_FMIN_HZ).log2())
            .floor()
            .clamp(0.0, (NUM_PITCH_BINS - 2) as f32) as usize;
        let b_max = (BINS_PER_OCTAVE * (hi_hz / BASE_FMIN_HZ).log2())
            .ceil()
            .clamp((b_min + 1) as f32, (NUM_PITCH_BINS - 1) as f32) as usize;
        self.active_min_bin = b_min;
        self.active_max_bin = b_max;
    }

    /// Set voicing confidence threshold (`0.05..=0.95`, default `0.35`).
    pub fn set_voicing_threshold(&mut self, threshold: f32) {
        self.voicing_threshold = sanitize(threshold, 0.35, 0.05, 0.95);
    }

    /// Set Viterbi pitch continuity penalty weight (`0.0..=0.05`, default `0.008`).
    pub fn set_continuity_weight(&mut self, weight: f32) {
        self.continuity_weight = sanitize(weight, 0.008, 0.0, 0.05);
    }

    /// Latest melody estimate.
    #[inline(always)]
    pub fn current_estimate(&self) -> MelodyEstimate {
        self.latest
    }

    /// Read-only view of the latest 288-bin harmonic salience spectrum.
    #[inline(always)]
    pub fn salience_spectrum(&self) -> &[f32] {
        &self.salience
    }

    /// Clear ring buffer, DP state, and latest estimate.
    pub fn reset(&mut self) {
        self.ring_buf.fill(0.0);
        self.ring_write = 0;
        self.hop_counter = 0;
        self.magnitudes.fill(0.0);
        self.salience = [0.0; NUM_PITCH_BINS];
        self.prev_dp = [0.0; NUM_PITCH_BINS];
        self.curr_dp = [0.0; NUM_PITCH_BINS];
        self.voiced_state = false;
        self.latest = MelodyEstimate::default();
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
            self.analyze_hop();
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

    #[inline(always)]
    fn bin_to_freq(bin: f32) -> f32 {
        BASE_FMIN_HZ * (bin / BINS_PER_OCTAVE).exp2()
    }

    fn analyze_hop(&mut self) {
        let n = self.fft_size;
        let mut energy = 0.0f32;
        for i in 0..n {
            let x = self.ring_buf[(self.ring_write + i) % n];
            energy += x * x;
            self.spectrum[i] = Complex::new(x * self.window[i], 0.0);
        }
        let rms = (energy / n as f32).sqrt();
        if rms < self.silence_rms {
            self.salience.fill(0.0);
            self.voiced_state = false;
            self.latest = MelodyEstimate::default();
            return;
        }

        self.fft.forward(&mut self.spectrum);
        let bins = n / 2 + 1;
        for k in 0..bins {
            self.magnitudes[k] = self.spectrum[k].magnitude();
        }

        // Extract top spectral peaks with parabolic refinement (zero allocation).
        let bin_hz = self.sample_rate / n as f32;
        let mut peak_count = 0usize;
        for k in 2..(bins - 2) {
            let m = self.magnitudes[k];
            if m > self.magnitudes[k - 1] && m >= self.magnitudes[k + 1] && m > 1e-4 {
                let y0 = self.magnitudes[k - 1];
                let y1 = m;
                let y2 = self.magnitudes[k + 1];
                let denom = y0 - 2.0 * y1 + y2;
                let delta = if denom.abs() > 1e-9 {
                    (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                let freq = (k as f32 + delta) * bin_hz;
                if freq < BASE_FMIN_HZ || freq > 12_000.0 {
                    continue;
                }
                if peak_count < MAX_SPECTRAL_PEAKS {
                    self.peaks[peak_count] = (freq, y1);
                    peak_count += 1;
                } else {
                    let mut min_i = 0usize;
                    let mut min_m = self.peaks[0].1;
                    for (pi, &(_, pm)) in self.peaks.iter().enumerate().skip(1) {
                        if pm < min_m {
                            min_m = pm;
                            min_i = pi;
                        }
                    }
                    if y1 > min_m {
                        self.peaks[min_i] = (freq, y1);
                    }
                }
            }
        }

        // Harmonic summation onto log-frequency salience grid.
        self.salience.fill(0.0);
        for &(freq, mag) in self.peaks.iter().take(peak_count) {
            let w_mag = mag.sqrt();
            let mut h_weight = 1.0f32;
            for h in 1..=NUM_HARMONICS {
                let f0 = freq / h as f32;
                if f0 >= BASE_FMIN_HZ && f0 <= 1760.0 {
                    let b_float = BINS_PER_OCTAVE * (f0 / BASE_FMIN_HZ).log2();
                    let center = b_float.round() as isize;
                    for offset in -2..=2 {
                        let b = center + offset;
                        if b >= 0 && (b as usize) < NUM_PITCH_BINS {
                            let dist = (b as f32 - b_float).abs();
                            let kernel = (1.0 - dist * 0.45).max(0.0);
                            self.salience[b as usize] += w_mag * h_weight * kernel;
                        }
                    }
                }
                h_weight *= 0.8;
            }
        }

        let b_lo = self.active_min_bin;
        let b_hi = self.active_max_bin;
        let mut sal_max = 0.0f32;
        let mut sal_sum = 0.0f32;
        for b in b_lo..=b_hi {
            let s = self.salience[b];
            sal_max = sal_max.max(s);
            sal_sum += s;
        }
        let active_len = (b_hi - b_lo + 1) as f32;
        let sal_mean = sal_sum / active_len;

        // Voicing confidence from salience peak-to-mean ratio.
        let ratio = if sal_mean > 1e-6 {
            sal_max / sal_mean
        } else {
            0.0
        };
        let conf = ((ratio - 2.0) / 14.0).clamp(0.0, 1.0);

        if sal_max > 1e-6 {
            let inv = 1.0 / sal_max;
            for b in b_lo..=b_hi {
                self.salience[b] *= inv;
            }
        }

        // Online Viterbi continuity DP.
        let mut global_prev_max = f32::NEG_INFINITY;
        for b in b_lo..=b_hi {
            global_prev_max = global_prev_max.max(self.prev_dp[b]);
        }
        if !global_prev_max.is_finite() {
            global_prev_max = 0.0;
        }
        let global_jump = global_prev_max - 1.25;

        let mut best_bin = b_lo;
        let mut best_dp = f32::NEG_INFINITY;
        for b in b_lo..=b_hi {
            let start = b.saturating_sub(15).max(b_lo);
            let end = (b + 15).min(b_hi);
            let mut best_trans = global_jump;
            for pb in start..=end {
                let db = (b as f32) - (pb as f32);
                let score = self.prev_dp[pb] - self.continuity_weight * db * db;
                if score > best_trans {
                    best_trans = score;
                }
            }
            let dp = best_trans + self.salience[b];
            self.curr_dp[b] = dp;
            if dp > best_dp {
                best_dp = dp;
                best_bin = b;
            }
        }

        for b in b_lo..=b_hi {
            self.prev_dp[b] = self.curr_dp[b] - best_dp;
        }

        // Hysteresis voicing decision.
        if self.voiced_state {
            if conf < self.voicing_threshold * 0.65 {
                self.voiced_state = false;
            }
        } else if conf >= self.voicing_threshold {
            self.voiced_state = true;
        }

        let mut refined_bin = best_bin as f32;
        if best_bin > b_lo && best_bin < b_hi {
            let y0 = self.salience[best_bin - 1];
            let y1 = self.salience[best_bin];
            let y2 = self.salience[best_bin + 1];
            let denom = y0 - 2.0 * y1 + y2;
            if denom.abs() > 1e-6 {
                refined_bin += (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
            }
        }

        if self.voiced_state {
            let freq = Self::bin_to_freq(refined_bin);
            let midi = 69.0 + 12.0 * (freq / 440.0).log2();
            self.latest = MelodyEstimate {
                voiced: true,
                frequency_hz: freq,
                midi_note: midi,
                voicing_confidence: conf,
            };
        } else {
            self.latest = MelodyEstimate {
                voiced: false,
                frequency_hz: 0.0,
                midi_note: 0.0,
                voicing_confidence: conf,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_harmonic(sr: f32, f0: f32, amp: f32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let t = i as f32 / sr;
                let mut s = 0.0f32;
                for h in 1..=5 {
                    s += ((TAU * f0 * h as f32 * t).sin()) / (h as f32);
                }
                s * amp
            })
            .collect()
    }

    #[test]
    fn silence_is_unvoiced() {
        let mut tracker = PredominantMelodyTracker::new(48_000.0);
        let silence = vec![0.0f32; 8192];
        tracker.process_block(&silence);
        assert!(!tracker.current_estimate().voiced);
    }

    #[test]
    fn tracks_predominant_melody_in_polyphonic_mix() {
        let sr = 48_000.0;
        let mut tracker = PredominantMelodyTracker::new(sr);
        let lead = synth_harmonic(sr, 523.25, 0.45, 16_384); // C5
        let bass = synth_harmonic(sr, 130.81, 0.15, 16_384); // C3
        let mix: Vec<f32> = lead.iter().zip(&bass).map(|(a, b)| a + b).collect();

        tracker.process_block(&mix);
        let est = tracker.current_estimate();
        assert!(est.voiced, "expected voiced melody, conf={}", est.voicing_confidence);
        let cents = 1200.0 * (est.frequency_hz / 523.25).log2().abs();
        assert!(cents < 35.0, "expected ~523.25 Hz, got {} Hz ({cents} cents)", est.frequency_hz);
    }

    #[test]
    fn extreme_and_nan_inputs_stay_finite() {
        let mut tracker = PredominantMelodyTracker::new(48_000.0);
        tracker.set_freq_range(f32::NAN, f32::INFINITY);
        tracker.set_voicing_threshold(f32::NEG_INFINITY);
        tracker.set_continuity_weight(f32::NAN);

        for i in 0..4096 {
            let x = if i % 2 == 0 { f32::NAN } else { f32::INFINITY };
            tracker.process_sample(x);
        }
        let est = tracker.current_estimate();
        assert!(est.frequency_hz.is_finite() && est.voicing_confidence.is_finite());
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut tracker = PredominantMelodyTracker::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            tracker.process_sample(x);
        }
        let est = tracker.current_estimate();
        assert!(est.frequency_hz.is_finite() && est.voicing_confidence.is_finite());
    }
}
