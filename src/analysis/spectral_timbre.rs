//! Real-time spectral timbre and time-domain feature extractor.
//!
//! Extends [`crate::synthesis::spectral::analysis::SpectralAnalyser`] with a zero-allocation
//! streaming feature extractor computing:
//! - Spectral centroid (Hz)
//! - Spectral spread (standard deviation around centroid, Hz)
//! - Spectral skewness (dimensionless 3rd standardized central moment)
//! - Spectral flatness (Wiener entropy / geometric-to-arithmetic mean ratio, `0.0..=1.0`)
//! - Spectral rolloff (Hz below which `rolloff_percent` of spectral energy lies)
//! - Half-wave rectified spectral flux (L2 frame-to-frame magnitude change)
//! - Zero-crossing rate (`0.0..=1.0` crossings per sample) and RMS amplitude
//!
//! All FFT scratch, Hann window weights, ring buffers, and frequency tables are allocated once
//! in [`SpectralTimbreExtractor::new`] / [`SpectralTimbreExtractor::with_config`].

use crate::synthesis::spectral::{Complex, Fft, Partial};
use std::f32::consts::TAU;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

/// Extracted spectral and temporal timbre descriptors for one analysis frame.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TimbreFeatures {
    /// Center of mass of the magnitude spectrum in Hz.
    pub centroid_hz: f32,
    /// Spectral standard deviation around the centroid in Hz.
    pub spread_hz: f32,
    /// Standardized third central moment (asymmetry of the spectrum around its centroid).
    pub skewness: f32,
    /// Wiener spectral flatness in `0.0..=1.0` (`0` = tonal, `1` = white noise).
    pub flatness: f32,
    /// Frequency in Hz below which the configured rolloff fraction of energy accumulates.
    pub rolloff_hz: f32,
    /// Half-wave rectified L2 spectral flux relative to the previous frame.
    pub flux: f32,
    /// Time-domain zero-crossing rate in crossings per sample (`0.0..=1.0`).
    pub zcr: f32,
    /// Frame root-mean-square amplitude.
    pub rms: f32,
}

/// Real-time, zero-allocation streaming spectral timbre extractor.
#[derive(Debug, Clone)]
pub struct SpectralTimbreExtractor {
    sample_rate: f32,
    fft: Fft,
    fft_size: usize,
    hop_size: usize,
    rolloff_percent: f32,

    window: Vec<f32>,
    ring_buf: Vec<f32>,
    ring_write: usize,
    hop_counter: usize,
    samples_seen: usize,

    spectrum: Vec<Complex>,
    magnitudes: Vec<f32>,
    prev_magnitudes: Vec<f32>,
    bin_freqs: Vec<f32>,

    latest: TimbreFeatures,
}

impl Default for SpectralTimbreExtractor {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SpectralTimbreExtractor {
    /// Create a timbre extractor with default `1024`-sample FFT and `256`-sample hop.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 1024, 256)
    }

    /// Create a timbre extractor with explicit FFT size and hop size.
    pub fn with_config(sample_rate: f32, fft_size: usize, hop_size: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let size = fft_size.clamp(64, 8192).next_power_of_two();
        let hop = hop_size.clamp(1, size);
        let bins = size / 2 + 1;

        let window: Vec<f32> = (0..size)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / size as f32).cos())
            .collect();

        let bin_hz = sr / size as f32;
        let bin_freqs: Vec<f32> = (0..bins).map(|k| k as f32 * bin_hz).collect();

        Self {
            sample_rate: sr,
            fft: Fft::new(size),
            fft_size: size,
            hop_size: hop,
            rolloff_percent: 0.85,
            window,
            ring_buf: vec![0.0; size],
            ring_write: 0,
            hop_counter: 0,
            samples_seen: 0,
            spectrum: vec![Complex::zero(); size],
            magnitudes: vec![0.0; bins],
            prev_magnitudes: vec![0.0; bins],
            bin_freqs,
            latest: TimbreFeatures::default(),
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
        self.fft_size
    }

    /// Hop size in samples between streaming updates.
    #[inline(always)]
    pub fn hop_size(&self) -> usize {
        self.hop_size
    }

    /// Most recently computed [`TimbreFeatures`].
    #[inline(always)]
    pub fn latest_features(&self) -> TimbreFeatures {
        self.latest
    }

    /// Set spectral rolloff energy threshold fraction (`0.05..=0.99`, default `0.85`).
    pub fn set_rolloff_percent(&mut self, percent: f32) {
        self.rolloff_percent = sanitize(percent, 0.85, 0.05, 0.99);
    }

    /// Clear ring buffer, previous magnitudes, and latest feature state.
    pub fn reset(&mut self) {
        self.ring_buf.fill(0.0);
        self.prev_magnitudes.fill(0.0);
        self.magnitudes.fill(0.0);
        self.ring_write = 0;
        self.hop_counter = 0;
        self.samples_seen = 0;
        self.latest = TimbreFeatures::default();
    }

    /// Push one streaming audio sample. Returns `true` when a new hop frame was analyzed.
    #[inline]
    pub fn process_sample(&mut self, sample: f32) -> bool {
        let s = if sample.is_finite() { sample } else { 0.0 };
        self.ring_buf[self.ring_write] = s;
        self.ring_write = (self.ring_write + 1) % self.fft_size;
        self.samples_seen = (self.samples_seen + 1).min(self.fft_size);
        self.hop_counter += 1;

        if self.hop_counter >= self.hop_size {
            self.hop_counter = 0;
            self.compute_from_ring();
            true
        } else {
            false
        }
    }

    /// Process a block of streaming samples. Returns `true` if at least one hop frame completed.
    pub fn process_block(&mut self, samples: &[f32]) -> bool {
        let mut updated = false;
        for &s in samples {
            if self.process_sample(s) {
                updated = true;
            }
        }
        updated
    }

    /// Analyze an explicit contiguous slice of audio without modifying the streaming ring cursor.
    ///
    /// Frames shorter than `fft_size` are zero-padded; longer slices use the first `fft_size` samples.
    pub fn analyze_frame(&mut self, frame: &[f32]) -> TimbreFeatures {
        let n = self.fft_size;
        let len = frame.len().min(n);

        let mut rms_acc = 0.0f64;
        let mut zc_count = 0usize;
        let mut prev_sign: i8 = 0;

        for i in 0..n {
            let x = if i < len {
                let v = frame[i];
                if v.is_finite() {
                    v
                } else {
                    0.0
                }
            } else {
                0.0
            };

            if i < len {
                rms_acc += (x as f64) * (x as f64);
                let sign = if x > 1e-12 {
                    1
                } else if x < -1e-12 {
                    -1
                } else {
                    0
                };
                if sign != 0 {
                    if prev_sign != 0 && sign != prev_sign {
                        zc_count += 1;
                    }
                    prev_sign = sign;
                }
            }

            self.spectrum[i] = Complex::new(x * self.window[i], 0.0);
        }

        let rms = if len > 0 {
            (rms_acc / len as f64).sqrt() as f32
        } else {
            0.0
        };
        let zcr = if len > 1 {
            zc_count as f32 / (len - 1) as f32
        } else {
            0.0
        };

        self.compute_spectral_features(rms, zcr);
        self.latest
    }

    /// Compute spectral timbre features directly from a slice of [`Partial`] peaks
    /// produced by [`crate::synthesis::spectral::SpectralAnalyser`].
    ///
    /// Note: time-domain `zcr` and `flux` cannot be inferred from a single partial list and are `0.0`.
    pub fn extract_from_partials(partials: &[Partial], rolloff_percent: f32) -> TimbreFeatures {
        if partials.is_empty() {
            return TimbreFeatures::default();
        }
        let rolloff_frac = sanitize(rolloff_percent, 0.85, 0.05, 0.99) as f64;

        let mut mag_sum = 0.0f64;
        let mut weighted_freq = 0.0f64;
        let mut power_sum = 0.0f64;
        let mut log_power_sum = 0.0f64;
        let mut valid_count = 0usize;

        for p in partials {
            let amp = if p.amplitude.is_finite() {
                p.amplitude.max(0.0) as f64
            } else {
                0.0
            };
            let freq = if p.frequency.is_finite() {
                p.frequency.max(0.0) as f64
            } else {
                0.0
            };
            if amp > 0.0 {
                mag_sum += amp;
                weighted_freq += freq * amp;
                let pwr = amp * amp;
                power_sum += pwr;
                log_power_sum += pwr.max(1e-24).ln();
                valid_count += 1;
            }
        }

        if mag_sum <= 1e-18 || valid_count == 0 {
            return TimbreFeatures::default();
        }

        let centroid = weighted_freq / mag_sum;
        let mut m2 = 0.0f64;
        let mut m3 = 0.0f64;
        for p in partials {
            let amp = if p.amplitude.is_finite() {
                p.amplitude.max(0.0) as f64
            } else {
                0.0
            };
            let freq = if p.frequency.is_finite() {
                p.frequency.max(0.0) as f64
            } else {
                0.0
            };
            let diff = freq - centroid;
            let diff2 = diff * diff;
            m2 += amp * diff2;
            m3 += amp * diff2 * diff;
        }

        let variance = (m2 / mag_sum).max(0.0);
        let spread = variance.sqrt();
        let skewness = if spread > 1e-9 {
            (m3 / mag_sum) / (spread * spread * spread)
        } else {
            0.0
        };

        let arith_mean = power_sum / valid_count as f64;
        let geom_mean = (log_power_sum / valid_count as f64).exp();
        let flatness = if arith_mean > 1e-24 {
            (geom_mean / arith_mean).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Compute rolloff assuming partials are ordered or by scanning up to threshold.
        let target_energy = power_sum * rolloff_frac;
        let mut cum_energy = 0.0f64;
        let mut rolloff = 0.0f64;
        for p in partials {
            let amp = if p.amplitude.is_finite() {
                p.amplitude.max(0.0) as f64
            } else {
                0.0
            };
            let freq = if p.frequency.is_finite() {
                p.frequency.max(0.0) as f64
            } else {
                0.0
            };
            cum_energy += amp * amp;
            rolloff = freq;
            if cum_energy >= target_energy {
                break;
            }
        }

        TimbreFeatures {
            centroid_hz: centroid as f32,
            spread_hz: spread as f32,
            skewness: skewness as f32,
            flatness: flatness as f32,
            rolloff_hz: rolloff as f32,
            flux: 0.0,
            zcr: 0.0,
            rms: (power_sum * 0.5).sqrt() as f32,
        }
    }

    fn compute_from_ring(&mut self) {
        let n = self.fft_size;
        let mut rms_acc = 0.0f64;
        let mut zc_count = 0usize;
        let mut prev_sign: i8 = 0;

        for i in 0..n {
            let idx = (self.ring_write + i) % n;
            let x = self.ring_buf[idx];
            rms_acc += (x as f64) * (x as f64);

            let sign = if x > 1e-12 {
                1
            } else if x < -1e-12 {
                -1
            } else {
                0
            };
            if sign != 0 {
                if prev_sign != 0 && sign != prev_sign {
                    zc_count += 1;
                }
                prev_sign = sign;
            }

            self.spectrum[i] = Complex::new(x * self.window[i], 0.0);
        }

        let denom = self.samples_seen.max(1);
        let rms = (rms_acc / denom as f64).sqrt() as f32;
        let zcr = if n > 1 {
            zc_count as f32 / (n - 1) as f32
        } else {
            0.0
        };

        self.compute_spectral_features(rms, zcr);
    }

    fn compute_spectral_features(&mut self, rms: f32, zcr: f32) {
        self.fft.forward(&mut self.spectrum);
        let half = self.fft_size / 2;

        let mut mag_sum = 0.0f64;
        let mut weighted_freq = 0.0f64;
        let mut power_sum = 0.0f64;
        let mut log_power_sum = 0.0f64;
        let mut flux_acc = 0.0f64;

        // Skip bin 0 (DC) for spectral shape descriptors so DC offsets don't bias centroid/flatness.
        self.magnitudes[0] = self.spectrum[0].magnitude();
        self.prev_magnitudes[0] = self.magnitudes[0];

        for k in 1..=half {
            let mag = self.spectrum[k].magnitude();
            self.magnitudes[k] = mag;

            let mag64 = mag as f64;
            let freq = self.bin_freqs[k] as f64;
            mag_sum += mag64;
            weighted_freq += freq * mag64;

            let pwr = mag64 * mag64;
            power_sum += pwr;
            log_power_sum += pwr.max(1e-24).ln();

            let diff = (mag - self.prev_magnitudes[k]).max(0.0) as f64;
            flux_acc += diff * diff;
            self.prev_magnitudes[k] = mag;
        }

        if mag_sum <= 1e-12 || power_sum <= 1e-24 {
            self.latest = TimbreFeatures {
                centroid_hz: 0.0,
                spread_hz: 0.0,
                skewness: 0.0,
                flatness: 0.0,
                rolloff_hz: 0.0,
                flux: 0.0,
                zcr,
                rms,
            };
            return;
        }

        let centroid = weighted_freq / mag_sum;
        let mut m2 = 0.0f64;
        let mut m3 = 0.0f64;
        for k in 1..=half {
            let mag64 = self.magnitudes[k] as f64;
            let diff = self.bin_freqs[k] as f64 - centroid;
            let diff2 = diff * diff;
            m2 += mag64 * diff2;
            m3 += mag64 * diff2 * diff;
        }

        let variance = (m2 / mag_sum).max(0.0);
        let spread = variance.sqrt();
        let skewness = if spread > 1e-6 {
            (m3 / mag_sum) / (spread * spread * spread)
        } else {
            0.0
        };

        let arith_mean = power_sum / half as f64;
        let geom_mean = (log_power_sum / half as f64).exp();
        let flatness = (geom_mean / arith_mean.max(1e-24)).clamp(0.0, 1.0);

        let target_energy = power_sum * self.rolloff_percent as f64;
        let mut cum_energy = 0.0f64;
        let mut rolloff = self.bin_freqs[half];
        for k in 1..=half {
            let mag64 = self.magnitudes[k] as f64;
            cum_energy += mag64 * mag64;
            if cum_energy >= target_energy {
                rolloff = self.bin_freqs[k];
                break;
            }
        }

        let flux = (flux_acc.sqrt() / (half as f64).sqrt()) as f32;

        self.latest = TimbreFeatures {
            centroid_hz: centroid as f32,
            spread_hz: spread as f32,
            skewness: skewness as f32,
            flatness: flatness as f32,
            rolloff_hz: rolloff,
            flux,
            zcr,
            rms,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthesis::spectral::SpectralAnalyser;

    #[test]
    fn silence_and_dc_yield_zero_spectral_shape() {
        let mut ext = SpectralTimbreExtractor::new(48_000.0);
        let silence = vec![0.0f32; 2048];
        ext.process_block(&silence);
        let f = ext.latest_features();
        assert_eq!(f.centroid_hz, 0.0);
        assert_eq!(f.spread_hz, 0.0);
        assert_eq!(f.flatness, 0.0);
        assert_eq!(f.zcr, 0.0);
        assert_eq!(f.rms, 0.0);

        let dc = vec![0.5f32; 2048];
        let f_dc = ext.analyze_frame(&dc);
        assert_eq!(f_dc.zcr, 0.0);
        assert!((f_dc.rms - 0.5).abs() < 1e-4);
        assert!(f_dc.centroid_hz.is_finite());
    }

    #[test]
    fn sine_centroid_flatness_and_zcr_match_physics() {
        let sr = 48_000.0;
        let mut ext = SpectralTimbreExtractor::with_config(sr, 1024, 256);

        let low_sine: Vec<f32> = (0..1024)
            .map(|i| (TAU * 440.0 * i as f32 / sr).sin())
            .collect();
        let f_low = ext.analyze_frame(&low_sine);

        let high_sine: Vec<f32> = (0..1024)
            .map(|i| (TAU * 4000.0 * i as f32 / sr).sin())
            .collect();
        let f_high = ext.analyze_frame(&high_sine);

        assert!(
            (f_low.centroid_hz - 440.0).abs() < 40.0,
            "440 Hz centroid was {}",
            f_low.centroid_hz
        );
        assert!(
            (f_high.centroid_hz - 4000.0).abs() < 80.0,
            "4000 Hz centroid was {}",
            f_high.centroid_hz
        );
        assert!(f_low.flatness < 0.05, "sine should have low flatness: {}", f_low.flatness);
        assert!(f_high.zcr > f_low.zcr * 5.0);
    }

    #[test]
    fn white_noise_has_high_flatness_spread_and_rolloff() {
        let sr = 48_000.0;
        let mut ext = SpectralTimbreExtractor::with_config(sr, 1024, 256);

        let mut seed = 0x1234_5678u32;
        let noise: Vec<f32> = (0..1024)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
            })
            .collect();

        let f = ext.analyze_frame(&noise);
        assert!(f.flatness > 0.45, "noise flatness was {}", f.flatness);
        assert!(f.spread_hz > 3000.0, "noise spread was {}", f.spread_hz);
        assert!(f.rolloff_hz > 15_000.0, "noise rolloff was {}", f.rolloff_hz);
    }

    #[test]
    fn spectral_flux_spikes_on_transient_onset() {
        let sr = 48_000.0;
        let mut ext = SpectralTimbreExtractor::with_config(sr, 512, 128);
        let silence = vec![0.0f32; 512];
        let f0 = ext.analyze_frame(&silence);
        assert_eq!(f0.flux, 0.0);

        let burst: Vec<f32> = (0..512)
            .map(|i| (TAU * 2000.0 * i as f32 / sr).sin())
            .collect();
        let f1 = ext.analyze_frame(&burst);
        assert!(f1.flux > 0.1, "expected flux spike on onset, got {}", f1.flux);
    }

    #[test]
    fn integrates_with_spectral_analyser_partials() {
        let sr = 48_000.0;
        let mut analyser = SpectralAnalyser::new(1024, 16);
        let frame: Vec<f32> = (0..1024)
            .map(|i| {
                let t = i as f32 / sr;
                0.7 * (TAU * 500.0 * t).sin() + 0.3 * (TAU * 1500.0 * t).sin()
            })
            .collect();
        let partials = analyser.analyse(&frame, sr);
        let f = SpectralTimbreExtractor::extract_from_partials(&partials, 0.85);
        assert!(f.centroid_hz > 600.0 && f.centroid_hz < 1000.0);
        assert!(f.spread_hz > 100.0);
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut ext = SpectralTimbreExtractor::new(48_000.0);
        ext.set_rolloff_percent(f32::NAN);

        let mut seed = 0xDEAD_BEEFu32;
        for i in 0..4096 {
            let x = if i % 97 == 0 {
                f32::NAN
            } else if i % 113 == 0 {
                f32::INFINITY
            } else {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0) * 1e4
            };
            ext.process_sample(x);
            let f = ext.latest_features();
            assert!(
                f.centroid_hz.is_finite()
                    && f.spread_hz.is_finite()
                    && f.skewness.is_finite()
                    && f.flatness.is_finite()
                    && f.rolloff_hz.is_finite()
                    && f.flux.is_finite()
                    && f.zcr.is_finite()
                    && f.rms.is_finite()
            );
        }
    }
}
