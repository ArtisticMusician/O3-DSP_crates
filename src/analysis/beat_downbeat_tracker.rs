//! Real-time spectral-flux onset strength, comb/autocorrelation BPM estimator, and
//! phase-locked beat/downbeat pulse tracker.
//!
//! Computes a log-compressed half-wave rectified spectral flux onset strength function (OSF),
//! estimates tempo across `[min_bpm, max_bpm]` using a harmonic-comb-weighted autocorrelation
//! over a pre-allocated 6-second OSF ring buffer, and locks an internal beat phase accumulator
//! via a bounded phase-locked loop (PLL). Downbeats are inferred by accumulating per-beat-slot
//! onset + low-frequency bass accents over the bar.
//!
//! All buffers are pre-allocated in [`BeatDownbeatTracker::new`] /
//! [`BeatDownbeatTracker::with_config`]; hot paths perform zero heap allocations.

use crate::synthesis::spectral::{Complex, Fft};
use std::f32::consts::TAU;

const MAX_BEATS_PER_BAR: usize = 12;
const LOCAL_MEAN_LEN: usize = 16;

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
fn wrap_signed_phase(phase: f32) -> f32 {
    let mut p = phase - phase.floor();
    if p >= 0.5 {
        p -= 1.0;
    }
    p
}

/// Per-sample output event emitted by [`BeatDownbeatTracker::process_sample`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BeatEvent {
    /// True on the exact sample a beat boundary crosses.
    pub is_beat: bool,
    /// True on the exact sample a bar downbeat crosses.
    pub is_downbeat: bool,
    /// Zero-based beat index within the bar (`0..beats_per_bar`).
    pub beat_index: usize,
    /// Continuous beat phase in `0.0..1.0`.
    pub beat_phase: f32,
    /// Current smoothed tempo estimate in BPM.
    pub bpm: f32,
    /// Tempo / phase-lock confidence in `0.0..=1.0`.
    pub confidence: f32,
}

/// Real-time, zero-allocation beat, tempo, and downbeat tracker.
#[derive(Debug, Clone)]
pub struct BeatDownbeatTracker {
    sample_rate: f32,
    fft: Fft,
    fft_size: usize,
    hop_size: usize,
    fps: f32,
    bass_max_bin: usize,

    min_bpm: f32,
    max_bpm: f32,
    beats_per_bar: usize,
    pll_gain: f32,

    window: Vec<f32>,
    ring_buf: Vec<f32>,
    ring_write: usize,
    hop_counter: usize,
    spectrum: Vec<Complex>,
    prev_log_mag: Vec<f32>,

    flux_hist: [f32; LOCAL_MEAN_LEN],
    flux_idx: usize,
    osf_ring: Vec<f32>,
    osf_write: usize,
    osf_filled: usize,
    acf_scratch: Vec<f32>,
    tempo_hop_ctr: usize,

    estimated_bpm: f32,
    confidence: f32,
    beat_phase: f32,
    beat_index: usize,
    downbeat_slot: usize,
    slot_accents: [f32; MAX_BEATS_PER_BAR],
    recent_osf_peak: f32,
    recent_bass_peak: f32,
}

impl Default for BeatDownbeatTracker {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl BeatDownbeatTracker {
    /// Create a tracker with default `1024`-sample FFT, `256`-sample hop, and `4` beats/bar.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 1024, 256, 4)
    }

    /// Create a tracker with explicit FFT size, hop size, and time-signature numerator.
    pub fn with_config(
        sample_rate: f32,
        fft_size: usize,
        hop_size: usize,
        beats_per_bar: usize,
    ) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let size = fft_size.clamp(256, 4096).next_power_of_two();
        let hop = hop_size.clamp(64, size);
        let fps = sr / hop as f32;
        let bins = size / 2 + 1;
        let bass_max_bin = ((200.0 * size as f32 / sr).round() as usize).clamp(2, bins - 1);

        let window: Vec<f32> = (0..size)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / size as f32).cos())
            .collect();

        // 6 seconds of OSF history, pre-allocated once.
        let osf_cap = ((6.0 * fps).ceil() as usize).max(128);
        let max_lag = ((60.0 / 40.0 * fps).ceil() as usize + 4).min(osf_cap);

        Self {
            sample_rate: sr,
            fft: Fft::new(size),
            fft_size: size,
            hop_size: hop,
            fps,
            bass_max_bin,
            min_bpm: 60.0,
            max_bpm: 180.0,
            beats_per_bar: beats_per_bar.clamp(1, MAX_BEATS_PER_BAR),
            pll_gain: 0.28,
            window,
            ring_buf: vec![0.0; size],
            ring_write: 0,
            hop_counter: 0,
            spectrum: vec![Complex::zero(); size],
            prev_log_mag: vec![0.0; bins],
            flux_hist: [0.0; LOCAL_MEAN_LEN],
            flux_idx: 0,
            osf_ring: vec![0.0; osf_cap],
            osf_write: 0,
            osf_filled: 0,
            acf_scratch: vec![0.0; max_lag],
            tempo_hop_ctr: 0,
            estimated_bpm: 120.0,
            confidence: 0.0,
            beat_phase: 0.0,
            beat_index: 0,
            downbeat_slot: 0,
            slot_accents: [0.0; MAX_BEATS_PER_BAR],
            recent_osf_peak: 0.0,
            recent_bass_peak: 0.0,
        }
    }

    /// Set allowable tempo search range in BPM (`40.0..=240.0`).
    pub fn set_bpm_range(&mut self, min_bpm: f32, max_bpm: f32) {
        let lo = sanitize(min_bpm, 60.0, 40.0, 220.0);
        let hi = sanitize(max_bpm, 180.0, (lo + 10.0).min(240.0), 240.0);
        self.min_bpm = lo;
        self.max_bpm = hi;
        self.estimated_bpm = self.estimated_bpm.clamp(lo, hi);
    }

    /// Set beats per bar (`1..=12`, e.g. `4` for 4/4 or `3` for 3/4).
    pub fn set_beats_per_bar(&mut self, beats: usize) {
        self.beats_per_bar = beats.clamp(1, MAX_BEATS_PER_BAR);
        self.beat_index %= self.beats_per_bar;
        self.downbeat_slot %= self.beats_per_bar;
    }

    /// Set PLL phase-lock correction gain (`0.0..=1.0`, default `0.28`).
    pub fn set_pll_gain(&mut self, gain: f32) {
        self.pll_gain = sanitize(gain, 0.28, 0.0, 1.0);
    }

    /// Current estimated tempo in BPM.
    #[inline(always)]
    pub fn bpm(&self) -> f32 {
        self.estimated_bpm
    }

    /// Current continuous beat phase in `0.0..1.0`.
    #[inline(always)]
    pub fn beat_phase(&self) -> f32 {
        self.beat_phase
    }

    /// Current tempo estimation confidence in `0.0..=1.0`.
    #[inline(always)]
    pub fn confidence(&self) -> f32 {
        self.confidence
    }

    /// Reset all analysis buffers, phase accumulators, and accent history.
    pub fn reset(&mut self) {
        self.ring_buf.fill(0.0);
        self.ring_write = 0;
        self.hop_counter = 0;
        self.prev_log_mag.fill(0.0);
        self.flux_hist = [0.0; LOCAL_MEAN_LEN];
        self.flux_idx = 0;
        self.osf_ring.fill(0.0);
        self.osf_write = 0;
        self.osf_filled = 0;
        self.acf_scratch.fill(0.0);
        self.tempo_hop_ctr = 0;
        self.estimated_bpm = 120.0f32.clamp(self.min_bpm, self.max_bpm);
        self.confidence = 0.0;
        self.beat_phase = 0.0;
        self.beat_index = 0;
        self.downbeat_slot = 0;
        self.slot_accents = [0.0; MAX_BEATS_PER_BAR];
        self.recent_osf_peak = 0.0;
        self.recent_bass_peak = 0.0;
    }

    /// Process one audio sample, returning a [`BeatEvent`].
    #[inline]
    pub fn process_sample(&mut self, sample: f32) -> BeatEvent {
        let s = if sample.is_finite() { sample } else { 0.0 };
        self.ring_buf[self.ring_write] = s;
        self.ring_write = (self.ring_write + 1) % self.fft_size;
        self.hop_counter += 1;

        if self.hop_counter >= self.hop_size {
            self.hop_counter = 0;
            self.analyze_hop();
        }

        self.beat_phase += (self.estimated_bpm / 60.0) / self.sample_rate;
        let mut is_beat = false;
        let mut is_downbeat = false;
        if self.beat_phase >= 1.0 {
            self.beat_phase -= self.beat_phase.floor();
            is_beat = true;
            self.beat_index = (self.beat_index + 1) % self.beats_per_bar;

            // Update bar-slot accent profile and pick strongest slot as downbeat.
            let accent = self.recent_osf_peak + 1.5 * self.recent_bass_peak;
            for (slot_i, acc) in self.slot_accents.iter_mut().enumerate().take(self.beats_per_bar) {
                if slot_i == self.beat_index {
                    *acc = 0.75 * *acc + 0.25 * accent;
                } else {
                    *acc *= 0.995;
                }
            }
            self.recent_osf_peak = 0.0;
            self.recent_bass_peak = 0.0;

            let mut best_slot = 0usize;
            let mut best_val = -1.0f32;
            for (slot_i, &acc) in self.slot_accents.iter().enumerate().take(self.beats_per_bar) {
                if acc > best_val {
                    best_val = acc;
                    best_slot = slot_i;
                }
            }
            self.downbeat_slot = best_slot;
            is_downbeat = self.beat_index == self.downbeat_slot;
        }

        BeatEvent {
            is_beat,
            is_downbeat,
            beat_index: self.beat_index,
            beat_phase: self.beat_phase,
            bpm: self.estimated_bpm,
            confidence: self.confidence,
        }
    }

    /// Process a block of audio samples, returning the first beat/downbeat event triggered if any.
    pub fn process_block(&mut self, samples: &[f32]) -> Option<BeatEvent> {
        let mut hit: Option<BeatEvent> = None;
        for &s in samples {
            let ev = self.process_sample(s);
            if ev.is_beat && hit.is_none() {
                hit = Some(ev);
            }
        }
        hit
    }

    fn analyze_hop(&mut self) {
        let n = self.fft_size;
        for i in 0..n {
            let x = self.ring_buf[(self.ring_write + i) % n];
            self.spectrum[i] = Complex::new(x * self.window[i], 0.0);
        }
        self.fft.forward(&mut self.spectrum);

        let bins = n / 2 + 1;
        let mut flux = 0.0f32;
        let mut bass_flux = 0.0f32;
        for k in 1..bins {
            let mag = self.spectrum[k].magnitude();
            let log_mag = (1.0 + 10.0 * mag).ln();
            let diff = (log_mag - self.prev_log_mag[k]).max(0.0);
            self.prev_log_mag[k] = log_mag;
            flux += diff;
            if k <= self.bass_max_bin {
                bass_flux += diff;
            }
        }

        let mean = self.flux_hist.iter().sum::<f32>() / LOCAL_MEAN_LEN as f32;
        self.flux_hist[self.flux_idx] = flux;
        self.flux_idx = (self.flux_idx + 1) % LOCAL_MEAN_LEN;

        let osf = (flux - mean).max(0.0);
        self.recent_osf_peak = self.recent_osf_peak.max(osf);
        self.recent_bass_peak = self.recent_bass_peak.max(bass_flux);

        let cap = self.osf_ring.len();
        self.osf_ring[self.osf_write] = osf;
        self.osf_write = (self.osf_write + 1) % cap;
        if self.osf_filled < cap {
            self.osf_filled += 1;
        }

        // PLL phase correction on strong onset peaks.
        if osf > (mean * 0.65 + 0.5) {
            let err = wrap_signed_phase(self.beat_phase);
            self.beat_phase = (self.beat_phase - self.pll_gain * err).rem_euclid(1.0);
        }

        self.tempo_hop_ctr += 1;
        if self.tempo_hop_ctr >= 8 && self.osf_filled >= 32 {
            self.tempo_hop_ctr = 0;
            self.update_tempo();
        }
    }

    fn update_tempo(&mut self) {
        let cap = self.osf_ring.len();
        let len = self.osf_filled;
        let min_lag = ((60.0 / self.max_bpm * self.fps).floor() as usize).max(2);
        let max_lag = ((60.0 / self.min_bpm * self.fps).ceil() as usize)
            .min(len / 2)
            .min(self.acf_scratch.len() - 1);
        if max_lag <= min_lag + 2 {
            return;
        }

        let mut energy = 0.0f32;
        for i in 0..len {
            let idx = (self.osf_write + cap - len + i) % cap;
            let v = self.osf_ring[idx];
            energy += v * v;
        }
        if energy < 1e-6 {
            self.confidence *= 0.9;
            return;
        }
        let inv_energy = 1.0 / energy;

        for lag in 1..=max_lag {
            let mut sum = 0.0f32;
            for i in lag..len {
                let a = self.osf_ring[(self.osf_write + cap - len + i) % cap];
                let b = self.osf_ring[(self.osf_write + cap - len + i - lag) % cap];
                sum += a * b;
            }
            self.acf_scratch[lag] = sum * inv_energy;
        }

        let mut best_lag = min_lag;
        let mut best_score = -1.0f32;
        for lag in min_lag..=max_lag {
            let bpm = 60.0 * self.fps / lag as f32;
            let log_ratio = (bpm / 120.0).log2();
            let prior = (-0.5 * (log_ratio / 0.85).powi(2)).exp();
            let double_lag = (lag * 2).min(max_lag);
            let half_lag = (lag / 2).max(1);
            let comb = self.acf_scratch[lag]
                + 0.45 * self.acf_scratch[double_lag]
                + 0.25 * self.acf_scratch[half_lag];
            let score = comb * (0.75 + 0.25 * prior);
            if score > best_score {
                best_score = score;
                best_lag = lag;
            }
        }

        // Parabolic refinement around best_lag.
        let mut refined_lag = best_lag as f32;
        if best_lag > min_lag && best_lag < max_lag {
            let y0 = self.acf_scratch[best_lag - 1];
            let y1 = self.acf_scratch[best_lag];
            let y2 = self.acf_scratch[best_lag + 1];
            let denom = y0 - 2.0 * y1 + y2;
            if denom.abs() > 1e-9 {
                let delta = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
                refined_lag += delta;
            }
        }

        let raw_bpm = (60.0 * self.fps / refined_lag).clamp(self.min_bpm, self.max_bpm);
        let conf = self.acf_scratch[best_lag].clamp(0.0, 1.0);
        self.confidence = flush_denormal(0.7 * self.confidence + 0.3 * conf);
        if conf > 0.08 {
            self.estimated_bpm =
                (0.85 * self.estimated_bpm + 0.15 * raw_bpm).clamp(self.min_bpm, self.max_bpm);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_beat_track(sr: f32, bpm: f32, seconds: f32) -> Vec<f32> {
        let total = (sr * seconds) as usize;
        let beat_period = (60.0 / bpm * sr).round() as usize;
        let mut out = vec![0.0f32; total];
        let mut beat_num = 0usize;
        let mut pos = 0usize;
        while pos < total {
            let is_downbeat = beat_num % 4 == 0;
            let burst_len = (0.04 * sr) as usize;
            for i in 0..burst_len.min(total - pos) {
                let env = (-(i as f32) / (0.012 * sr)).exp();
                let click = (TAU * 1200.0 * i as f32 / sr).sin() * 0.4;
                let kick = if is_downbeat {
                    (TAU * 65.0 * i as f32 / sr).sin() * 0.8
                } else {
                    0.0
                };
                out[pos + i] += (click + kick) * env;
            }
            beat_num += 1;
            pos += beat_period;
        }
        out
    }

    #[test]
    fn silence_stays_stable_and_finite() {
        let mut tracker = BeatDownbeatTracker::new(48_000.0);
        for _ in 0..48_000 {
            let ev = tracker.process_sample(0.0);
            assert!(ev.bpm.is_finite() && ev.beat_phase.is_finite());
        }
    }

    #[test]
    fn tracks_120_bpm_and_95_bpm_tracks() {
        let sr = 48_000.0;
        let mut tracker = BeatDownbeatTracker::new(sr);
        let track120 = synth_beat_track(sr, 120.0, 6.0);
        let mut downbeats = 0usize;
        for &s in &track120 {
            let ev = tracker.process_sample(s);
            if ev.is_downbeat {
                downbeats += 1;
            }
        }
        assert!(
            (tracker.bpm() - 120.0).abs() < 4.0,
            "expected ~120 BPM, got {}",
            tracker.bpm()
        );
        assert!(downbeats >= 2, "expected downbeat events, got {downbeats}");

        let mut tracker95 = BeatDownbeatTracker::new(sr);
        let track95 = synth_beat_track(sr, 95.0, 7.0);
        tracker95.process_block(&track95);
        assert!(
            (tracker95.bpm() - 95.0).abs() < 4.0,
            "expected ~95 BPM, got {}",
            tracker95.bpm()
        );
    }

    #[test]
    fn extreme_and_nan_inputs_stay_finite() {
        let mut tracker = BeatDownbeatTracker::new(48_000.0);
        tracker.set_bpm_range(f32::NAN, f32::INFINITY);
        tracker.set_pll_gain(f32::NEG_INFINITY);
        for i in 0..4096 {
            let x = if i % 2 == 0 { f32::NAN } else { f32::INFINITY };
            let ev = tracker.process_sample(x);
            assert!(ev.bpm.is_finite() && ev.beat_phase.is_finite());
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut tracker = BeatDownbeatTracker::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let ev = tracker.process_sample(x);
            assert!(ev.bpm.is_finite() && ev.beat_phase.is_finite() && ev.confidence.is_finite());
        }
    }
}
