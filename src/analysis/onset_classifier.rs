//! High-frequency content (HFC) + complex-domain onset detector and attack classifier.
//!
//! Combines two complementary novelty functions:
//! - **High-Frequency Content (HFC):** `sum_k (k * |X_k|^2)` half-wave rectified difference,
//!   highly sensitive to crisp percussive attacks and broadband transients.
//! - **Complex-Domain Novelty:** `sum_k |X_k - |X_{k,n-1}| * exp(j * (2*phi_{n-1} - phi_{n-2}))|`,
//!   sensitive to phase deviations as well as amplitude jumps, catching soft/pitched bowed attacks.
//!
//! When novelty crosses an adaptive mean+offset threshold outside the refractory lockout window,
//! the detected attack is classified into [`OnsetType::HardPercussive`], [`OnsetType::SoftBowed`],
//! or [`OnsetType::BroadbandTransient`] using spectral flatness, normalized RMS attack slope, and
//! high-frequency energy ratio.

use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::spectral::{Complex, Fft};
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

/// Classification of a detected musical onset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnsetType {
    /// No onset triggered on the current sample/frame.
    #[default]
    None,
    /// Sharp, tonal/pitched transient (e.g. drum strike, plucked string, piano hammer).
    HardPercussive,
    /// Gradual, phase-coherent tonal swell (e.g. bowed strings, wind/pad attack).
    SoftBowed,
    /// Noise-dominated, high-flatness transient (e.g. hi-hat, snare rattle, consonant).
    BroadbandTransient,
}

/// Output event produced by [`OnsetClassifier::process_sample`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ClassifiedOnset {
    /// True on the exact sample an onset is triggered.
    pub triggered: bool,
    /// Classified attack type when `triggered` is true.
    pub onset_type: OnsetType,
    /// Classification confidence in `0.0..=1.0`.
    pub confidence: f32,
    /// Normalized HFC novelty value.
    pub hfc_novelty: f32,
    /// Normalized complex-domain novelty value.
    pub complex_novelty: f32,
    /// Combined weighted novelty value.
    pub combined_novelty: f32,
    /// Current adaptive detection threshold.
    pub threshold: f32,
    /// Normalized RMS rise rate across the attack.
    pub attack_slope: f32,
    /// Wiener spectral flatness at the onset frame (`0.0..=1.0`).
    pub spectral_flatness: f32,
}

/// Real-time, zero-allocation HFC + complex-domain onset detector and classifier.
#[derive(Debug, Clone)]
pub struct OnsetClassifier {
    sample_rate: f32,
    fft: Fft,
    fft_size: usize,
    hop_size: usize,
    window: Vec<f32>,
    ring_buf: Vec<f32>,
    ring_write: usize,
    hop_counter: usize,
    spectrum: Vec<Complex>,

    prev_mag: Vec<f32>,
    prev_phase: Vec<f32>,
    prev2_phase: Vec<f32>,
    prev_hfc: f32,
    prev_rms: f32,

    novelty_hist: [f32; NOVELTY_HIST_LEN],
    novelty_idx: usize,
    last_event: ClassifiedOnset,

    // Tunable parameters
    sensitivity: f32,
    threshold_offset: f32,
    hfc_weight: f32,
    silence_rms: f32,
    broadband_flatness_thresh: f32,
    percussive_slope_thresh: f32,
    min_interval_samples: usize,
    cooldown: usize,
}

impl Default for OnsetClassifier {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl OnsetClassifier {
    /// Create an onset classifier with default `512`-sample FFT and `128`-sample hop.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 512, 128)
    }

    /// Create an onset classifier with explicit FFT and hop sizes.
    pub fn with_config(sample_rate: f32, fft_size: usize, hop_size: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let size = fft_size.clamp(64, 4096).next_power_of_two();
        let hop = hop_size.clamp(1, size);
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
            prev_mag: vec![0.0; bins],
            prev_phase: vec![0.0; bins],
            prev2_phase: vec![0.0; bins],
            prev_hfc: 0.0,
            prev_rms: 0.0,
            novelty_hist: [0.0; NOVELTY_HIST_LEN],
            novelty_idx: 0,
            last_event: ClassifiedOnset::default(),
            sensitivity: 1.7,
            threshold_offset: 0.03,
            hfc_weight: 0.5,
            silence_rms: db_to_linear_approx(-52.0),
            broadband_flatness_thresh: 0.25,
            percussive_slope_thresh: 0.25,
            min_interval_samples: (0.045 * sr).round() as usize,
            cooldown: 0,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Most recent onset classification snapshot.
    #[inline(always)]
    pub fn last_event(&self) -> ClassifiedOnset {
        self.last_event
    }

    /// Set adaptive threshold multiplier (`1.0..=6.0`, default `1.7`).
    pub fn set_sensitivity(&mut self, sensitivity: f32) {
        self.sensitivity = sanitize(sensitivity, 1.7, 1.0, 6.0);
    }

    /// Set additive threshold floor (`0.0..=5.0`, default `0.03`).
    pub fn set_threshold_offset(&mut self, offset: f32) {
        self.threshold_offset = sanitize(offset, 0.03, 0.0, 5.0);
    }

    /// Set refractory lockout between consecutive onsets in ms (`5.0..=500.0`, default `45.0`).
    pub fn set_min_interval_ms(&mut self, ms: f32) {
        let clamped = sanitize(ms, 45.0, 5.0, 500.0);
        self.min_interval_samples = (clamped * 0.001 * self.sample_rate).round() as usize;
    }

    /// Set blend weight between HFC (`1.0`) and complex-domain (`0.0`) novelty (`0.0..=1.0`).
    pub fn set_hfc_weight(&mut self, weight: f32) {
        self.hfc_weight = sanitize(weight, 0.5, 0.0, 1.0);
    }

    /// Set silence gate threshold in dBFS (`-96.0..=-12.0`, default `-52.0`).
    pub fn set_silence_threshold_db(&mut self, db: f32) {
        self.silence_rms = db_to_linear_approx(sanitize(db, -52.0, -96.0, -12.0));
    }

    /// Set spectral flatness threshold above which an onset is classified as broadband (`0.05..=0.95`).
    pub fn set_broadband_flatness_threshold(&mut self, thresh: f32) {
        self.broadband_flatness_thresh = sanitize(thresh, 0.25, 0.05, 0.95);
    }

    /// Set normalized RMS attack slope threshold separating hard percussive from soft bowed (`0.02..=0.95`).
    pub fn set_percussive_slope_threshold(&mut self, thresh: f32) {
        self.percussive_slope_thresh = sanitize(thresh, 0.25, 0.02, 0.95);
    }

    /// Reset all spectral history, ring buffers, and cooldown counters.
    pub fn reset(&mut self) {
        self.ring_buf.fill(0.0);
        self.prev_mag.fill(0.0);
        self.prev_phase.fill(0.0);
        self.prev2_phase.fill(0.0);
        self.novelty_hist = [0.0; NOVELTY_HIST_LEN];
        self.novelty_idx = 0;
        self.ring_write = 0;
        self.hop_counter = 0;
        self.prev_hfc = 0.0;
        self.prev_rms = 0.0;
        self.cooldown = 0;
        self.last_event = ClassifiedOnset::default();
    }

    /// Process one streaming sample and return the onset classification event.
    #[inline]
    pub fn process_sample(&mut self, sample: f32) -> ClassifiedOnset {
        let s = if sample.is_finite() { sample } else { 0.0 };
        self.ring_buf[self.ring_write] = s;
        self.ring_write = (self.ring_write + 1) % self.fft_size;

        if self.cooldown > 0 {
            self.cooldown -= 1;
        }

        self.hop_counter += 1;
        if self.hop_counter < self.hop_size {
            return ClassifiedOnset {
                triggered: false,
                onset_type: OnsetType::None,
                confidence: 0.0,
                ..self.last_event
            };
        }
        self.hop_counter = 0;
        self.evaluate_hop()
    }

    /// Process a block of samples, invoking `on_onset(sample_index, event)` for each detected onset.
    pub fn process_block<F>(&mut self, samples: &[f32], mut on_onset: F)
    where
        F: FnMut(usize, ClassifiedOnset),
    {
        for (idx, &s) in samples.iter().enumerate() {
            let ev = self.process_sample(s);
            if ev.triggered {
                on_onset(idx, ev);
            }
        }
    }

    fn evaluate_hop(&mut self) -> ClassifiedOnset {
        let n = self.fft_size;
        let half = n / 2;

        let mut rms_acc = 0.0f64;
        for i in 0..n {
            let idx = (self.ring_write + i) % n;
            let x = self.ring_buf[idx];
            rms_acc += (x as f64) * (x as f64);
            self.spectrum[i] = Complex::new(x * self.window[i], 0.0);
        }
        let rms = (rms_acc / n as f64).sqrt() as f32;

        self.fft.forward(&mut self.spectrum);

        let mut hfc_acc = 0.0f64;
        let mut complex_acc = 0.0f64;
        let mut power_sum = 0.0f64;
        let mut log_power_sum = 0.0f64;
        let mut hf_power_sum = 0.0f64;
        let hf_start_bin = (half / 3).max(1);

        for k in 1..=half {
            let c = self.spectrum[k];
            let mag = c.magnitude();
            let phase = c.im.atan2(c.re);

            // Predicted target spectrum from previous magnitude and constant-velocity phase.
            let pred_phase = 2.0 * self.prev_phase[k] - self.prev2_phase[k];
            let pred_re = self.prev_mag[k] * pred_phase.cos();
            let pred_im = self.prev_mag[k] * pred_phase.sin();
            let dr = c.re - pred_re;
            let di = c.im - pred_im;
            complex_acc += ((dr * dr + di * di) as f64).sqrt();

            let pwr = (mag as f64) * (mag as f64);
            hfc_acc += (k as f64) * pwr;
            power_sum += pwr;
            log_power_sum += pwr.max(1e-24).ln();
            if k >= hf_start_bin {
                hf_power_sum += pwr;
            }

            self.prev2_phase[k] = self.prev_phase[k];
            self.prev_phase[k] = phase;
            self.prev_mag[k] = mag;
        }

        let hfc_norm = (hfc_acc / (half as f64 * half as f64).max(1.0)).sqrt() as f32;
        let hfc_novelty = (hfc_norm - self.prev_hfc).max(0.0);
        self.prev_hfc = hfc_norm;

        let complex_novelty = (complex_acc / half as f64) as f32;
        let combined =
            self.hfc_weight * hfc_novelty + (1.0 - self.hfc_weight) * complex_novelty;

        let mean_hist: f32 =
            self.novelty_hist.iter().copied().sum::<f32>() / NOVELTY_HIST_LEN as f32;
        let threshold = mean_hist * self.sensitivity + self.threshold_offset;

        self.novelty_hist[self.novelty_idx] = combined;
        self.novelty_idx = (self.novelty_idx + 1) % NOVELTY_HIST_LEN;

        let arith = power_sum / half.max(1) as f64;
        let geom = (log_power_sum / half.max(1) as f64).exp();
        let flatness = if arith > 1e-24 {
            (geom / arith).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };

        let attack_slope = if rms > 1e-9 {
            ((rms - self.prev_rms).max(0.0)) / rms.max(self.prev_rms).max(1e-9)
        } else {
            0.0
        };
        let hf_ratio = if power_sum > 1e-24 {
            (hf_power_sum / power_sum) as f32
        } else {
            0.0
        };
        self.prev_rms = rms;

        let triggered = rms >= self.silence_rms && combined > threshold && self.cooldown == 0;
        let (onset_type, confidence) = if triggered {
            self.cooldown = self.min_interval_samples;
            self.classify_attack(flatness, attack_slope, hf_ratio)
        } else {
            (OnsetType::None, 0.0)
        };

        let event = ClassifiedOnset {
            triggered,
            onset_type,
            confidence,
            hfc_novelty,
            complex_novelty,
            combined_novelty: combined,
            threshold,
            attack_slope,
            spectral_flatness: flatness,
        };
        self.last_event = event;
        event
    }

    fn classify_attack(&self, flatness: f32, attack_slope: f32, hf_ratio: f32) -> (OnsetType, f32) {
        if flatness >= self.broadband_flatness_thresh && hf_ratio >= 0.2 {
            let conf = ((flatness - self.broadband_flatness_thresh)
                / (1.0 - self.broadband_flatness_thresh).max(1e-5))
            .clamp(0.5, 1.0);
            (OnsetType::BroadbandTransient, conf)
        } else if attack_slope >= self.percussive_slope_thresh {
            let conf = ((attack_slope - self.percussive_slope_thresh)
                / (1.0 - self.percussive_slope_thresh).max(1e-5))
            .clamp(0.5, 1.0);
            (OnsetType::HardPercussive, conf)
        } else {
            let conf = (1.0 - attack_slope / self.percussive_slope_thresh.max(1e-5)).clamp(0.5, 1.0);
            (OnsetType::SoftBowed, conf)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_and_dc_never_trigger() {
        let mut clf = OnsetClassifier::new(48_000.0);
        for _ in 0..4800 {
            assert!(!clf.process_sample(0.0).triggered);
        }
        clf.reset();
        for i in 0..4800 {
            let ev = clf.process_sample(0.25);
            if i >= 1024 {
                assert!(!ev.triggered, "steady DC triggered at sample {i}");
            }
        }
    }

    #[test]
    fn classifies_hard_percussive_broadband_and_soft_bowed() {
        let sr = 48_000.0;
        let mut clf = OnsetClassifier::with_config(sr, 512, 128);

        // 1. Hard percussive pitched strike: instantaneous 440 Hz tone from silence.
        let mut hard_type = OnsetType::None;
        for i in 0..2048 {
            let s = if i < 600 {
                0.0
            } else {
                let env = (-(i - 600) as f32 / 1200.0).exp();
                env * (TAU * 440.0 * i as f32 / sr).sin()
            };
            let ev = clf.process_sample(s);
            if ev.triggered {
                hard_type = ev.onset_type;
                break;
            }
        }
        assert_eq!(hard_type, OnsetType::HardPercussive);

        // 2. Broadband transient: sudden white noise burst.
        clf.reset();
        let mut seed = 0x9E37_79B9u32;
        let mut bb_type = OnsetType::None;
        for i in 0..2048 {
            let s = if i < 600 {
                0.0
            } else {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            let ev = clf.process_sample(s);
            if ev.triggered {
                bb_type = ev.onset_type;
                break;
            }
        }
        assert_eq!(bb_type, OnsetType::BroadbandTransient);

        // 3. Soft bowed swell: steady 330 Hz tone, then pitch transition to 440 Hz after cooldown.
        clf.reset();
        clf.set_sensitivity(1.2);
        clf.set_threshold_offset(0.01);
        clf.set_min_interval_ms(20.0);
        let mut soft_type = OnsetType::None;
        for i in 0..6000 {
            let freq = if i < 3000 { 330.0 } else { 440.0 };
            let s = 0.6 * (TAU * freq * i as f32 / sr).sin();
            let ev = clf.process_sample(s);
            if ev.triggered && i >= 3000 {
                soft_type = ev.onset_type;
                break;
            }
        }
        assert_eq!(soft_type, OnsetType::SoftBowed);
    }

    #[test]
    fn refractory_lockout_prevents_double_triggers() {
        let sr = 48_000.0;
        let mut clf = OnsetClassifier::with_config(sr, 256, 64);
        clf.set_min_interval_ms(100.0);

        let mut triggers = 0usize;
        for i in 0..4800 {
            let s = if i >= 500 && i < 600 {
                (TAU * 1000.0 * i as f32 / sr).sin()
            } else if i >= 700 && i < 800 {
                (TAU * 1000.0 * i as f32 / sr).sin()
            } else {
                0.0
            };
            if clf.process_sample(s).triggered {
                triggers += 1;
            }
        }
        assert!(triggers <= 1, "expected at most 1 trigger inside 100 ms lockout, got {triggers}");
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut clf = OnsetClassifier::new(48_000.0);
        clf.set_sensitivity(f32::NAN);
        clf.set_threshold_offset(f32::INFINITY);
        clf.set_min_interval_ms(f32::NEG_INFINITY);
        clf.set_hfc_weight(f32::NAN);

        let mut seed = 0xCAFE_BABEu32;
        for i in 0..4096 {
            let x = if i % 83 == 0 {
                f32::NAN
            } else if i % 101 == 0 {
                f32::INFINITY
            } else {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0) * 100.0
            };
            let ev = clf.process_sample(x);
            assert!(
                ev.confidence.is_finite()
                    && ev.hfc_novelty.is_finite()
                    && ev.complex_novelty.is_finite()
                    && ev.combined_novelty.is_finite()
                    && ev.threshold.is_finite()
                    && ev.spectral_flatness.is_finite()
            );
        }
    }
}
