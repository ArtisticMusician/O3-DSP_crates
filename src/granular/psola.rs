//! Pitch-synchronous overlap-add (TD-PSOLA) processor for formant-preserving
//! pitch shifting and time scaling.
//!
//! Tracks fundamental pitch period `T0` via a pre-allocated autocorrelation / normalized
//! difference pitch detector, locates pitch-synchronous analysis marks at local energy
//! peaks, and overlap-adds Hann-windowed `2 * T0` grains at unity (`1.0x`) readback
//! speed—preserving vocal/instrument formant structure while shifting fundamental pitch
//! (`pitch_semitones`) or scaling time (`time_scale`). Falls back smoothly to fixed
//! unvoiced grain spacing when periodicity confidence is low.

use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::TAU;

/// Maximum simultaneous active PSOLA synthesis grains.
pub const MAX_PSOLA_GRAINS: usize = 16;
/// Maximum tracked pitch marks retained in history.
pub const MAX_PITCH_MARKS: usize = 64;

const ANALYSIS_BUF_LEN: usize = 8192;
const ANALYSIS_MASK: usize = ANALYSIS_BUF_LEN - 1;
const OLA_BUF_LEN: usize = 16384;
const OLA_MASK: usize = OLA_BUF_LEN - 1;
const WINDOW_LUT_LEN: usize = 512;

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

fn build_hann_lut() -> [f32; WINDOW_LUT_LEN] {
    let mut lut = [0.0f32; WINDOW_LUT_LEN];
    let n = (WINDOW_LUT_LEN - 1) as f32;
    for i in 0..WINDOW_LUT_LEN {
        lut[i] = 0.5 - 0.5 * (TAU * i as f32 / n).cos();
    }
    lut
}

#[inline(always)]
fn lookup_hann(lut: &[f32; WINDOW_LUT_LEN], phase: f32) -> f32 {
    let p = phase.clamp(0.0, 1.0) * (WINDOW_LUT_LEN - 1) as f32;
    let i0 = (p as usize).min(WINDOW_LUT_LEN - 2);
    let frac = p - i0 as f32;
    lut[i0] + (lut[i0 + 1] - lut[i0]) * frac
}

/// Real-time, zero-allocation TD-PSOLA pitch-synchronous granular processor.
#[derive(Debug, Clone)]
pub struct PsolaProcessor {
    sample_rate: f32,

    // Pre-allocated input analysis buffer
    analysis_buf: Vec<f32>,
    write_abs: u64,

    // Pre-allocated OLA output & normalizer rings
    ola_buf: Vec<f32>,
    norm_buf: Vec<f32>,
    emit_abs: u64,

    // Pitch-mark history (absolute sample indices)
    pitch_marks: [u64; MAX_PITCH_MARKS],
    mark_count: usize,
    next_expected_mark: u64,

    // Window LUT
    hann_lut: [f32; WINDOW_LUT_LEN],

    // Pitch tracker state
    min_freq_hz: f32,
    max_freq_hz: f32,
    detected_pitch_hz: f32,
    detected_period_samples: f32,
    voicing_confidence: f32,
    pitch_override_hz: Option<f32>,
    pitch_update_countdown: usize,
    pitch_update_interval: usize,

    // Synthesis parameters
    pitch_ratio_smoother: ParameterSmoother,
    time_scale_smoother: ParameterSmoother,
    mix_smoother: ParameterSmoother,

    // Synthesis scheduler
    synth_countdown: f32,
    read_center_abs: f64,
    latency_samples: usize,
}

impl Default for PsolaProcessor {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl PsolaProcessor {
    /// Create a [`PsolaProcessor`] at `sample_rate` Hz (`60..=600 Hz` default pitch range).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 768_000.0);
        let default_period = (sr / 150.0).clamp(16.0, 1200.0);
        let latency = ((sr / 60.0) * 2.0).ceil() as usize;

        Self {
            sample_rate: sr,
            analysis_buf: vec![0.0; ANALYSIS_BUF_LEN],
            write_abs: 0,
            ola_buf: vec![0.0; OLA_BUF_LEN],
            norm_buf: vec![0.0; OLA_BUF_LEN],
            emit_abs: 0,
            pitch_marks: [0; MAX_PITCH_MARKS],
            mark_count: 0,
            next_expected_mark: 0,
            hann_lut: build_hann_lut(),
            min_freq_hz: 60.0,
            max_freq_hz: 600.0,
            detected_pitch_hz: 150.0,
            detected_period_samples: default_period,
            voicing_confidence: 0.0,
            pitch_override_hz: None,
            pitch_update_countdown: 0,
            pitch_update_interval: 128,
            pitch_ratio_smoother: ParameterSmoother::new(sr, 15.0, 1.0),
            time_scale_smoother: ParameterSmoother::new(sr, 15.0, 1.0),
            mix_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
            synth_countdown: 0.0,
            read_center_abs: 0.0,
            latency_samples: latency.min(ANALYSIS_BUF_LEN / 2),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Algorithmic latency in samples.
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        self.latency_samples
    }

    /// Most recently estimated fundamental frequency in Hz.
    #[inline(always)]
    pub fn detected_pitch_hz(&self) -> f32 {
        self.detected_pitch_hz
    }

    /// Periodicity confidence in `0.0..=1.0`.
    #[inline(always)]
    pub fn voicing_confidence(&self) -> f32 {
        self.voicing_confidence
    }

    /// Set pitch shift in semitones (`-12.0..=12.0`).
    pub fn set_pitch_semitones(&mut self, semitones: f32) {
        let st = sanitize(semitones, 0.0, -12.0, 12.0);
        self.pitch_ratio_smoother
            .set_target(2.0_f32.powf(st / 12.0));
    }

    /// Set time-scale factor for [`Self::process_time_scale`] (`0.25..=4.0`).
    pub fn set_time_scale(&mut self, scale: f32) {
        self.time_scale_smoother
            .set_target(sanitize(scale, 1.0, 0.25, 4.0));
    }

    /// Set pitch search range in Hz (`30.0..=1500.0`).
    pub fn set_pitch_range_hz(&mut self, min_hz: f32, max_hz: f32) {
        let lo = sanitize(min_hz, 60.0, 30.0, 800.0);
        let hi = sanitize(max_hz, 600.0, lo + 10.0, 1500.0);
        self.min_freq_hz = lo;
        self.max_freq_hz = hi;
    }

    /// Optionally force a known fundamental frequency (or `None` for automatic tracking).
    pub fn set_pitch_override_hz(&mut self, hz: Option<f32>) {
        self.pitch_override_hz = hz.map(|f| sanitize(f, 150.0, 30.0, 1500.0));
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix_smoother.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear all analysis/synthesis buffers and pitch-mark history.
    pub fn reset(&mut self) {
        self.pitch_ratio_smoother.snap();
        self.time_scale_smoother.snap();
        self.mix_smoother.snap();
        self.analysis_buf.fill(0.0);
        self.ola_buf.fill(0.0);
        self.norm_buf.fill(0.0);
        self.write_abs = 0;
        self.emit_abs = 0;
        self.pitch_marks = [0; MAX_PITCH_MARKS];
        self.mark_count = 0;
        self.next_expected_mark = 0;
        self.synth_countdown = 0.0;
        self.read_center_abs = 0.0;
        self.voicing_confidence = 0.0;
        self.pitch_update_countdown = 0;
    }

    fn estimate_pitch(&mut self) {
        if let Some(f) = self.pitch_override_hz {
            self.detected_pitch_hz = f;
            self.detected_period_samples = (self.sample_rate / f).clamp(8.0, 2000.0);
            self.voicing_confidence = 1.0;
            return;
        }

        let min_lag = ((self.sample_rate / self.max_freq_hz).floor() as usize).max(8);
        let max_lag = ((self.sample_rate / self.min_freq_hz).ceil() as usize)
            .min(ANALYSIS_BUF_LEN / 4)
            .max(min_lag + 2);
        let win = max_lag.min(1024);

        if self.write_abs < (max_lag + win) as u64 {
            return;
        }

        let end = self.write_abs;
        let mut best_lag = min_lag;
        let mut best_corr = -1.0f32;
        let mut first_peak_lag = None;
        let mut first_peak_corr = 0.0f32;
        let mut first_peak_prev = 0.0f32;
        let mut first_peak_next = 0.0f32;
        let mut prev_corr = 0.0f32;
        let mut cur_corr = 0.0f32;
        let mut capture_best_next = false;
        let mut capture_first_next = false;
        let mut corr_at_best_minus_1 = 0.0f32;
        let mut corr_at_best_plus_1 = 0.0f32;

        // Pass 1: find global max correlation
        for lag in min_lag..=max_lag {
            let mut num = 0.0f32;
            let mut e1 = 0.0f32;
            let mut e2 = 0.0f32;
            for k in 0..win {
                let x1 = self.analysis_buf[((end - 1 - k as u64) as usize) & ANALYSIS_MASK];
                let x2 =
                    self.analysis_buf[((end - 1 - k as u64 - lag as u64) as usize) & ANALYSIS_MASK];
                num += x1 * x2;
                e1 += x1 * x1;
                e2 += x2 * x2;
            }
            let denom = (e1 * e2).sqrt();
            let corr = if denom > 1e-7 { num / denom } else { 0.0 };

            if capture_best_next {
                corr_at_best_plus_1 = corr;
                capture_best_next = false;
            }
            if corr > best_corr {
                best_corr = corr;
                best_lag = lag;
                corr_at_best_minus_1 = prev_corr;
                capture_best_next = true;
            }
            prev_corr = cur_corr;
            cur_corr = corr;
        }

        // Pass 2: select the shortest-lag local peak >= 0.92 * best_corr to avoid octave-down errors
        if best_corr > 0.35 {
            prev_corr = 0.0;
            cur_corr = 0.0;
            let threshold = best_corr * 0.92;
            for lag in min_lag..=max_lag {
                let mut num = 0.0f32;
                let mut e1 = 0.0f32;
                let mut e2 = 0.0f32;
                for k in 0..win {
                    let x1 = self.analysis_buf[((end - 1 - k as u64) as usize) & ANALYSIS_MASK];
                    let x2 = self.analysis_buf
                        [((end - 1 - k as u64 - lag as u64) as usize) & ANALYSIS_MASK];
                    num += x1 * x2;
                    e1 += x1 * x1;
                    e2 += x2 * x2;
                }
                let denom = (e1 * e2).sqrt();
                let corr = if denom > 1e-7 { num / denom } else { 0.0 };

                if capture_first_next {
                    first_peak_next = corr;
                    break;
                }
                if lag > min_lag + 1 && cur_corr >= prev_corr && cur_corr >= corr && cur_corr >= threshold {
                    first_peak_lag = Some(lag - 1);
                    first_peak_corr = cur_corr;
                    first_peak_prev = prev_corr;
                    first_peak_next = corr;
                    capture_first_next = true;
                }
                prev_corr = cur_corr;
                cur_corr = corr;
            }
        }

        let (chosen_lag, chosen_corr, c_minus, c_plus) = if let Some(fl) = first_peak_lag {
            (fl, first_peak_corr, first_peak_prev, first_peak_next)
        } else {
            (best_lag, best_corr, corr_at_best_minus_1, corr_at_best_plus_1)
        };

        self.voicing_confidence = chosen_corr.clamp(0.0, 1.0);
        let mut refined_lag = chosen_lag as f32;
        if chosen_lag > min_lag && chosen_lag < max_lag {
            let denom = 2.0 * (c_minus - 2.0 * chosen_corr + c_plus);
            if denom.abs() > 1e-6 {
                let delta = ((c_minus - c_plus) / denom).clamp(-0.5, 0.5);
                refined_lag += delta;
            }
        }

        if self.voicing_confidence > 0.35 && refined_lag > 4.0 {
            self.detected_period_samples = refined_lag;
            self.detected_pitch_hz = (self.sample_rate / refined_lag)
                .clamp(self.min_freq_hz, self.max_freq_hz);
        }
    }

    fn record_pitch_mark(&mut self, mark_abs: u64) {
        if self.mark_count < MAX_PITCH_MARKS {
            self.pitch_marks[self.mark_count] = mark_abs;
            self.mark_count += 1;
        } else {
            self.pitch_marks.copy_within(1..MAX_PITCH_MARKS, 0);
            self.pitch_marks[MAX_PITCH_MARKS - 1] = mark_abs;
        }
    }

    fn update_pitch_marks(&mut self) {
        let t0 = self.detected_period_samples.round().max(8.0) as u64;
        if self.write_abs < t0 * 2 {
            return;
        }
        if self.next_expected_mark == 0 {
            self.next_expected_mark = self.write_abs.saturating_sub(t0);
        }
        if self.write_abs >= self.next_expected_mark + t0 / 2 {
            let half = (t0 / 4).max(2);
            let search_start = self.next_expected_mark.saturating_sub(half);
            let search_end = (self.next_expected_mark + half).min(self.write_abs - 1);
            let mut best_pos = self.next_expected_mark;
            let mut best_abs = -1.0f32;
            for pos in search_start..=search_end {
                let v = self.analysis_buf[(pos as usize) & ANALYSIS_MASK].abs();
                if v > best_abs {
                    best_abs = v;
                    best_pos = pos;
                }
            }
            self.record_pitch_mark(best_pos);
            self.next_expected_mark = best_pos + t0;
        }
    }

    fn nearest_pitch_mark(&self, target_abs: u64) -> u64 {
        if self.mark_count == 0 {
            return target_abs;
        }
        let mut best = self.pitch_marks[0];
        let mut best_dist = best.abs_diff(target_abs);
        for &m in &self.pitch_marks[1..self.mark_count] {
            let d = m.abs_diff(target_abs);
            if d < best_dist {
                best_dist = d;
                best = m;
            }
        }
        best
    }

    /// Overlap-add one Hann-windowed grain of length `2 * T0` centered at `center_abs`.
    fn schedule_grain(&mut self, center_abs: u64, write_center_abs: u64) {
        let half_len = self.detected_period_samples.round().clamp(8.0, 1200.0) as usize;
        let full_len = (half_len * 2).min(OLA_BUF_LEN / 4);
        let denom = (full_len - 1).max(1) as f32;

        for k in 0..full_len {
            let phase = k as f32 / denom;
            let w = lookup_hann(&self.hann_lut, phase);
            let src_abs = center_abs
                .saturating_add(k as u64)
                .saturating_sub(half_len as u64);
            let dst_abs = write_center_abs
                .saturating_add(k as u64)
                .saturating_sub(half_len as u64);

            // Only write to future / active OLA slots
            if dst_abs >= self.emit_abs {
                let sample = self.analysis_buf[(src_abs as usize) & ANALYSIS_MASK];
                let slot = (dst_abs as usize) & OLA_MASK;
                self.ola_buf[slot] += sample * w;
                self.norm_buf[slot] += w;
            }
        }
    }

    /// Process one mono sample with pitch shifting (preserving formants).
    #[inline(always)]
    pub fn process_sample_psola(&mut self, input: f32) -> f32 {
        let dry = sanitize_sample(input);
        self.analysis_buf[(self.write_abs as usize) & ANALYSIS_MASK] = dry;
        self.write_abs += 1;

        if self.pitch_update_countdown == 0 {
            self.estimate_pitch();
            self.pitch_update_countdown = self.pitch_update_interval;
        } else {
            self.pitch_update_countdown -= 1;
        }
        self.update_pitch_marks();

        let pitch_ratio = self.pitch_ratio_smoother.process_sample();
        let mix = self.mix_smoother.process_sample();

        let synth_period = (self.detected_period_samples / pitch_ratio).clamp(4.0, 2000.0);
        if self.write_abs >= self.latency_samples as u64 && self.synth_countdown <= 0.0 {
            let target_center = self.write_abs - (self.latency_samples as u64 / 2);
            let mark = if self.voicing_confidence > 0.35 {
                self.nearest_pitch_mark(target_center)
            } else {
                target_center
            };
            let write_center = self.emit_abs + (self.detected_period_samples as u64).max(16);
            self.schedule_grain(mark, write_center);
            self.synth_countdown += synth_period;
        }
        self.synth_countdown -= 1.0;

        let slot = (self.emit_abs as usize) & OLA_MASK;
        let norm = self.norm_buf[slot];
        let wet = if norm > 1e-4 {
            self.ola_buf[slot] / norm
        } else {
            0.0
        };
        self.ola_buf[slot] = 0.0;
        self.norm_buf[slot] = 0.0;
        self.emit_abs += 1;

        dry * (1.0 - mix) + wet * mix
    }

    /// Zero-allocation block time-scaling + pitch-shifting.
    ///
    /// Reads `input` and writes up to `output.len()` time-scaled samples, returning the number
    /// of samples written.
    pub fn process_time_scale(&mut self, input: &[f32], output: &mut [f32]) -> usize {
        if input.is_empty() || output.is_empty() {
            return 0;
        }
        self.reset();

        let time_scale = self.time_scale_smoother.current_value();
        let pitch_ratio = self.pitch_ratio_smoother.current_value();
        let expected_out = ((input.len() as f32 * time_scale).round() as usize)
            .min(output.len())
            .max(1);

        // Pre-fill analysis buffer up to ANALYSIS_BUF_LEN
        let feed_len = input.len().min(ANALYSIS_BUF_LEN - 16);
        for &s in &input[..feed_len] {
            self.analysis_buf[(self.write_abs as usize) & ANALYSIS_MASK] = sanitize_sample(s);
            self.write_abs += 1;
            if self.pitch_update_countdown == 0 {
                self.estimate_pitch();
                self.pitch_update_countdown = self.pitch_update_interval;
            } else {
                self.pitch_update_countdown -= 1;
            }
            self.update_pitch_marks();
        }

        let synth_period = (self.detected_period_samples / pitch_ratio).clamp(4.0, 2000.0);
        let analysis_advance = (synth_period as f64) / (time_scale as f64);

        let mut next_synth_pos = self.detected_period_samples as f64;
        self.read_center_abs = self.detected_period_samples as f64;

        for out_idx in 0..expected_out {
            while (out_idx as f64) + (self.detected_period_samples as f64) >= next_synth_pos {
                let target = (self.read_center_abs.round() as u64).min(feed_len.saturating_sub(1) as u64);
                let mark = if self.voicing_confidence > 0.35 {
                    self.nearest_pitch_mark(target)
                } else {
                    target
                };
                self.schedule_grain(mark, next_synth_pos.round() as u64);
                next_synth_pos += synth_period as f64;
                self.read_center_abs += analysis_advance;
            }

            let slot = (self.emit_abs as usize) & OLA_MASK;
            let norm = self.norm_buf[slot];
            let wet = if norm > 1e-4 {
                self.ola_buf[slot] / norm
            } else {
                0.0
            };
            self.ola_buf[slot] = 0.0;
            self.norm_buf[slot] = 0.0;
            self.emit_abs += 1;
            output[out_idx] = wet;
        }

        expected_out
    }
}

impl Processor for PsolaProcessor {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process_sample_psola(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthesis::spectral::{Complex, Fft};

    #[test]
    fn silence_and_dc_stay_finite() {
        let mut p = PsolaProcessor::new(48_000.0);
        for _ in 0..4096 {
            assert_eq!(p.process_sample(0.0), 0.0);
        }
        p.reset();
        for _ in 0..4096 {
            assert!(p.process_sample(0.25).is_finite());
        }
    }

    #[test]
    fn pitch_tracker_tracks_200hz_periodic_signal() {
        let sr = 48_000.0;
        let mut p = PsolaProcessor::new(sr);
        for i in 0..8192 {
            let s = (TAU * 200.0 * i as f32 / sr).sin() * 0.6
                + (TAU * 400.0 * i as f32 / sr).sin() * 0.3;
            let _ = p.process_sample(s);
        }
        assert!(
            (p.detected_pitch_hz() - 200.0).abs() < 6.0,
            "expected ~200 Hz, got {} Hz",
            p.detected_pitch_hz()
        );
        assert!(p.voicing_confidence() > 0.8);
    }

    #[test]
    fn pitch_shift_up_one_octave_preserves_formant_envelope() {
        let sr = 48_000.0;
        let n = 4096;
        // Synthetic vowel-like harmonic signal: F0=150 Hz, formant peak around 900 Hz (6th harmonic)
        let input: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr;
                let mut sum = 0.0f32;
                for h in 1..=14 {
                    let f = h as f32 * 150.0;
                    let env = (-((f - 900.0) / 220.0).powi(2)).exp();
                    sum += env * (TAU * f * t).sin();
                }
                sum * 0.3
            })
            .collect();

        let mut p = PsolaProcessor::new(sr);
        p.set_pitch_override_hz(Some(150.0));
        p.set_pitch_semitones(12.0);
        p.set_time_scale(1.0);
        let mut out = vec![0.0f32; n];
        let written = p.process_time_scale(&input, &mut out);
        assert_eq!(written, n);

        // Verify spectral peak stays near 900 Hz (not doubled to 1800 Hz)
        let fft_size = 2048;
        let fft = Fft::new(fft_size);
        let mut spec = vec![Complex::zero(); fft_size];
        fft.forward_real(&out[1024..1024 + fft_size], &mut spec);
        let mut peak_bin = 1usize;
        let mut peak_mag = 0.0f32;
        for b in 1..(fft_size / 2) {
            let m = spec[b].magnitude();
            if m > peak_mag {
                peak_mag = m;
                peak_bin = b;
            }
        }
        let peak_hz = peak_bin as f32 * sr / fft_size as f32;
        assert!(
            (peak_hz - 900.0).abs() < 250.0,
            "formant peak shifted away from 900 Hz to {peak_hz} Hz"
        );
    }

    #[test]
    fn time_scale_changes_output_length_accurately() {
        let sr = 48_000.0;
        let input: Vec<f32> = (0..2400)
            .map(|i| (TAU * 200.0 * i as f32 / sr).sin() * 0.5)
            .collect();

        let mut p = PsolaProcessor::new(sr);
        p.set_time_scale(2.0);
        let mut out = vec![0.0f32; 4800];
        let written = p.process_time_scale(&input, &mut out);
        assert_eq!(written, 4800);
        assert!(out.iter().any(|&s| s.abs() > 0.05));
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut p = PsolaProcessor::new(48_000.0);
        p.set_pitch_semitones(f32::NAN);
        p.set_time_scale(f32::INFINITY);
        p.set_pitch_range_hz(f32::NAN, f32::NEG_INFINITY);
        p.set_mix(f32::NAN);

        let mut seed = 0x1122_3344_5566_7788u64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let s = if i % 67 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            assert!(p.process_sample(s).is_finite());
        }
    }
}
