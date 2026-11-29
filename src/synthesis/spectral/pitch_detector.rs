//! FFT-accelerated YIN pitch detector with parabolic lag refinement and confidence.
//!
//! Implements de Cheveigné & Kawahara (2002) using the crate's existing radix-2
//! [`Fft`] to compute exact difference functions in `O(N log N)` time with zero
//! heap allocations after construction.

use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::spectral::fft::{Complex, Fft};

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

/// Output of [`YinPitchDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PitchEstimate {
    /// Estimated fundamental frequency in Hz (`0.0` if unpitched).
    pub frequency_hz: f32,
    /// Periodicity confidence in `[0.0, 1.0]` (`1.0 - min_cmndf`).
    pub confidence: f32,
    /// Estimated period in samples (`0.0` if unpitched).
    pub period_samples: f32,
    /// Whether a pitched signal above the silence gate and below the YIN threshold was found.
    pub pitched: bool,
}

/// Real-time, zero-allocation YIN pitch detector.
#[derive(Debug, Clone)]
pub struct YinPitchDetector {
    sample_rate: f32,
    fft: Fft,
    window_size: usize,
    half_window: usize,
    hop_size: usize,
    min_hz: f32,
    max_hz: f32,
    threshold: f32,
    silence_rms: f32,
    ring_buf: Vec<f32>,
    ring_write: usize,
    hop_counter: usize,
    frame_buf: Vec<f32>,
    prefix_sq: Vec<f32>,
    spec_a: Vec<Complex>,
    spec_b: Vec<Complex>,
    cmndf: Vec<f32>,
    last_estimate: PitchEstimate,
}

impl Default for YinPitchDetector {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl YinPitchDetector {
    /// Create a YIN pitch detector with default `2048`-sample window and `512`-sample hop.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 2048, 512)
    }

    /// Create a YIN pitch detector with explicit `window_size` (`256..=8192`, power of two)
    /// and `hop_size` (`1..=window_size`).
    pub fn with_config(sample_rate: f32, window_size: usize, hop_size: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let win = window_size.clamp(256, 8192).next_power_of_two();
        let half = win / 2;
        let hop = hop_size.clamp(1, win);

        Self {
            sample_rate: sr,
            fft: Fft::new(win),
            window_size: win,
            half_window: half,
            hop_size: hop,
            min_hz: 50.0,
            max_hz: 2_000.0f32.min(sr * 0.45),
            threshold: 0.15,
            silence_rms: db_to_linear_approx(-55.0),
            ring_buf: vec![0.0; win],
            ring_write: 0,
            hop_counter: 0,
            frame_buf: vec![0.0; win],
            prefix_sq: vec![0.0; win + 1],
            spec_a: vec![Complex::zero(); win],
            spec_b: vec![Complex::zero(); win],
            cmndf: vec![0.0; half],
            last_estimate: PitchEstimate::default(),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Analysis window size in samples.
    #[inline(always)]
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    /// Most recent pitch estimate.
    #[inline(always)]
    pub fn last_estimate(&self) -> PitchEstimate {
        self.last_estimate
    }

    /// Set searchable pitch range in Hz (`20.0..=0.45 * sample_rate`).
    pub fn set_frequency_range(&mut self, min_hz: f32, max_hz: f32) {
        let lo = sanitize(min_hz, 50.0, 20.0, self.sample_rate * 0.40);
        let hi = sanitize(
            max_hz,
            2_000.0,
            (lo + 10.0).min(self.sample_rate * 0.45),
            self.sample_rate * 0.45,
        );
        self.min_hz = lo;
        self.max_hz = hi;
    }

    /// Set YIN CMNDF acceptance threshold (`0.01..=0.5`, lower = stricter).
    pub fn set_threshold(&mut self, threshold: f32) {
        self.threshold = sanitize(threshold, 0.15, 0.01, 0.5);
    }

    /// Set silence gate RMS threshold in dBFS (`-96.0..=-10.0`).
    pub fn set_silence_threshold_db(&mut self, db: f32) {
        let clamped = sanitize(db, -55.0, -96.0, -10.0);
        self.silence_rms = db_to_linear_approx(clamped);
    }

    /// Clear internal ring buffers and reset last estimate.
    pub fn reset(&mut self) {
        self.ring_buf.fill(0.0);
        self.ring_write = 0;
        self.hop_counter = 0;
        self.last_estimate = PitchEstimate::default();
    }

    /// Push one streaming audio sample. Returns `Some(PitchEstimate)` every `hop_size` samples.
    #[inline]
    pub fn push_sample(&mut self, sample: f32) -> Option<PitchEstimate> {
        let s = if sample.is_finite() { sample } else { 0.0 };
        self.ring_buf[self.ring_write] = s;
        self.ring_write = (self.ring_write + 1) & (self.window_size - 1);
        self.hop_counter += 1;

        if self.hop_counter >= self.hop_size {
            self.hop_counter = 0;
            let mask = self.window_size - 1;
            for i in 0..self.window_size {
                self.frame_buf[i] = self.ring_buf[(self.ring_write + i) & mask];
            }
            let est = self.run_yin();
            self.last_estimate = est;
            Some(est)
        } else {
            None
        }
    }

    /// Analyze a single audio frame directly (uses up to `window_size` samples, zero-padded if shorter).
    pub fn analyze_frame(&mut self, frame: &[f32]) -> PitchEstimate {
        let copy_len = frame.len().min(self.window_size);
        for i in 0..copy_len {
            let v = frame[i];
            self.frame_buf[i] = if v.is_finite() { v } else { 0.0 };
        }
        for i in copy_len..self.window_size {
            self.frame_buf[i] = 0.0;
        }
        let est = self.run_yin();
        self.last_estimate = est;
        est
    }

    fn run_yin(&mut self) -> PitchEstimate {
        let w = self.half_window;
        let n = self.window_size;

        // 1. Prefix sum of squares for O(1) window energy and silence gate
        self.prefix_sq[0] = 0.0;
        for i in 0..n {
            let x = self.frame_buf[i];
            self.prefix_sq[i + 1] = self.prefix_sq[i] + x * x;
        }
        let e0 = self.prefix_sq[w];
        let rms = (e0 / w as f32).sqrt();
        if rms < self.silence_rms || e0 <= 1e-12 {
            return PitchEstimate::default();
        }

        // 2. Exact cross-correlation r(tau) = IFFT(conj(FFT(a)) * FFT(b)) * N
        for i in 0..w {
            self.spec_a[i] = Complex::new(self.frame_buf[i], 0.0);
        }
        for i in w..n {
            self.spec_a[i] = Complex::zero();
        }
        for i in 0..n {
            self.spec_b[i] = Complex::new(self.frame_buf[i], 0.0);
        }

        self.fft.forward(&mut self.spec_a);
        self.fft.forward(&mut self.spec_b);

        for i in 0..n {
            let a = self.spec_a[i];
            let b = self.spec_b[i];
            // conj(a) * b = (a.re*b.re + a.im*b.im) + j(a.re*b.im - a.im*b.re)
            self.spec_a[i] = Complex::new(a.re * b.re + a.im * b.im, a.re * b.im - a.im * b.re);
        }
        self.fft.inverse(&mut self.spec_a);

        // 3. Difference function + CMNDF
        self.cmndf[0] = 1.0;
        let mut running_sum = 0.0f32;
        for tau in 1..w {
            let r_tau = self.spec_a[tau].re;
            let e_tau = self.prefix_sq[tau + w] - self.prefix_sq[tau];
            let d = (e0 + e_tau - 2.0 * r_tau).max(0.0);
            running_sum += d;
            self.cmndf[tau] = if running_sum > 1e-12 {
                d * (tau as f32) / running_sum
            } else {
                1.0
            };
        }

        // 4. Lag search within [min_lag, max_lag]
        let min_lag = (self.sample_rate / self.max_hz).floor().max(2.0) as usize;
        let max_lag = ((self.sample_rate / self.min_hz).ceil() as usize).min(w - 2);
        if min_lag >= max_lag {
            return PitchEstimate::default();
        }

        let mut chosen_tau = 0usize;
        for tau in min_lag..=max_lag {
            if self.cmndf[tau] < self.threshold {
                let mut t = tau;
                while t + 1 <= max_lag && self.cmndf[t + 1] < self.cmndf[t] {
                    t += 1;
                }
                chosen_tau = t;
                break;
            }
        }

        let pitched = chosen_tau != 0;
        if chosen_tau == 0 {
            let mut best_val = f32::INFINITY;
            for tau in min_lag..=max_lag {
                if self.cmndf[tau] < best_val {
                    best_val = self.cmndf[tau];
                    chosen_tau = tau;
                }
            }
        }

        if chosen_tau == 0 {
            return PitchEstimate::default();
        }

        // 5. Parabolic interpolation
        let y0 = self.cmndf[chosen_tau - 1];
        let y1 = self.cmndf[chosen_tau];
        let y2 = self.cmndf[chosen_tau + 1];
        let denom = 2.0 * (y0 - 2.0 * y1 + y2);
        let shift = if denom.abs() > 1e-12 {
            ((y0 - y2) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let period = (chosen_tau as f32 + shift).max(1.0);
        let freq = self.sample_rate / period;
        let confidence = (1.0 - y1).clamp(0.0, 1.0);

        PitchEstimate {
            frequency_hz: if pitched { freq } else { 0.0 },
            confidence,
            period_samples: if pitched { period } else { 0.0 },
            pitched,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn silence_is_unpitched() {
        let mut yin = YinPitchDetector::new(48_000.0);
        let est = yin.analyze_frame(&vec![0.0; 2048]);
        assert!(!est.pitched);
        assert_eq!(est.frequency_hz, 0.0);
        assert_eq!(est.confidence, 0.0);
    }

    #[test]
    fn detects_pure_sines_accurately() {
        let sr = 48_000.0;
        let mut yin = YinPitchDetector::new(sr);
        for &target_hz in &[110.0f32, 440.0, 880.0] {
            let frame: Vec<f32> = (0..2048)
                .map(|i| (TAU * target_hz * i as f32 / sr).sin() * 0.5)
                .collect();
            let est = yin.analyze_frame(&frame);
            assert!(est.pitched, "failed to pitch {target_hz} Hz");
            assert!(est.confidence > 0.9, "low confidence for {target_hz}: {}", est.confidence);
            assert!(
                (est.frequency_hz - target_hz).abs() < 1.0,
                "expected {target_hz} Hz, got {} Hz",
                est.frequency_hz
            );
        }
    }

    #[test]
    fn detects_fundamental_of_harmonic_sawtooth() {
        let sr = 48_000.0;
        let f0 = 146.83f32;
        let frame: Vec<f32> = (0..2048)
            .map(|i| {
                let mut s = 0.0f32;
                for h in 1..=8 {
                    s += (TAU * f0 * h as f32 * i as f32 / sr).sin() / h as f32;
                }
                s * 0.4
            })
            .collect();
        let mut yin = YinPitchDetector::new(sr);
        let est = yin.analyze_frame(&frame);
        assert!(est.pitched);
        assert!(
            (est.frequency_hz - f0).abs() < 1.5,
            "expected {f0} Hz, got {} Hz",
            est.frequency_hz
        );
    }

    #[test]
    fn streaming_push_sample_triggers_every_hop() {
        let sr = 48_000.0;
        let mut yin = YinPitchDetector::with_config(sr, 2048, 512);
        let mut last = None;
        for i in 0..4096 {
            let x = (TAU * 330.0 * i as f32 / sr).sin() * 0.5;
            if let Some(est) = yin.push_sample(x) {
                last = Some(est);
            }
        }
        let est = last.expect("expected streaming estimate");
        assert!(est.pitched && (est.frequency_hz - 330.0).abs() < 1.0);
    }

    #[test]
    fn extreme_and_nan_inputs_stay_finite() {
        let mut yin = YinPitchDetector::new(48_000.0);
        yin.set_frequency_range(f32::NAN, f32::INFINITY);
        yin.set_threshold(f32::NEG_INFINITY);
        yin.set_silence_threshold_db(f32::NAN);

        let bad = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e10];
        let est = yin.analyze_frame(&bad);
        assert!(est.frequency_hz.is_finite() && est.confidence.is_finite());

        yin.reset();
        assert!(!yin.last_estimate().pitched);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut yin = YinPitchDetector::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            if let Some(est) = yin.push_sample(x) {
                assert!(est.frequency_hz.is_finite() && est.confidence.is_finite());
            }
        }
    }
}
