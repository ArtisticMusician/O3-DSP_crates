//! ITU-R BS.1770-4 style 4x oversampled True Peak meter (dBTP).
//!
//! Uses a precomputed 4-phase × 12-tap Blackman-Harris windowed sinc FIR
//! interpolator on fixed stack shift registers (zero heap allocations) to detect
//! inter-sample peaks between discrete digital samples.

use crate::synthesis::math_utils::linear_to_db;

const TAPS_PER_PHASE: usize = 12;
const PHASES: usize = 4;
const SILENCE_DBTP: f32 = -144.0;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

/// Precompute 4-phase × 12-tap 4x polyphase sinc FIR normalized per phase to unity DC gain.
fn compute_polyphase_4x() -> [[f32; TAPS_PER_PHASE]; PHASES] {
    let mut table = [[0.0f32; TAPS_PER_PHASE]; PHASES];
    table[0][5] = 1.0;

    let pi = std::f64::consts::PI;
    for p in 1..PHASES {
        let mu = p as f64 * 0.25;
        let mut raw = [0.0f64; TAPS_PER_PHASE];
        let mut sum = 0.0f64;

        for k in 0..TAPS_PER_PHASE {
            let t = (k as f64 - 5.0) - mu;
            let sinc = if t.abs() < 1e-12 {
                1.0
            } else {
                (pi * t).sin() / (pi * t)
            };
            let u = (t + 6.0) / 12.0;
            let win = 0.35875
                - 0.48829 * (2.0 * pi * u).cos()
                + 0.14128 * (4.0 * pi * u).cos()
                - 0.01168 * (6.0 * pi * u).cos();
            let val = sinc * win;
            raw[k] = val;
            sum += val;
        }

        let inv = 1.0 / sum;
        for k in 0..TAPS_PER_PHASE {
            table[p][k] = (raw[k] * inv) as f32;
        }
    }
    table
}

#[derive(Debug, Clone, Copy)]
struct TruePeakChannel {
    hist: [f32; TAPS_PER_PHASE],
    true_peak_lin: f32,
    sample_peak_lin: f32,
    hold_lin: f32,
    hold_counter: usize,
    max_hold_lin: f32,
}

impl Default for TruePeakChannel {
    fn default() -> Self {
        Self {
            hist: [0.0; TAPS_PER_PHASE],
            true_peak_lin: 0.0,
            sample_peak_lin: 0.0,
            hold_lin: 0.0,
            hold_counter: 0,
            max_hold_lin: 0.0,
        }
    }
}

impl TruePeakChannel {
    fn reset(&mut self) {
        *self = Self::default();
    }

    #[inline(always)]
    fn push_and_peak(&mut self, sample: f32, coeffs: &[[f32; TAPS_PER_PHASE]; PHASES]) -> f32 {
        for i in (1..TAPS_PER_PHASE).rev() {
            self.hist[i] = self.hist[i - 1];
        }
        self.hist[0] = sample;

        let mut tp = self.hist[5].abs();
        for p in 1..PHASES {
            let mut acc = 0.0f32;
            let c = &coeffs[p];
            for k in 0..TAPS_PER_PHASE {
                acc += self.hist[k] * c[k];
            }
            tp = tp.max(acc.abs());
        }
        tp
    }
}

/// Real-time, zero-allocation stereo True Peak meter (4x oversampled dBTP).
#[derive(Debug, Clone)]
pub struct TruePeakMeter {
    sample_rate: f32,
    coeffs: [[f32; TAPS_PER_PHASE]; PHASES],
    left: TruePeakChannel,
    right: TruePeakChannel,
    decay_factor: f32,
    hold_samples: usize,
    ceiling_lin: f32,
    over_count: u64,
}

impl Default for TruePeakMeter {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl TruePeakMeter {
    /// Create a new True Peak meter (`20 dB/s` decay, `1500 ms` hold, `-1.0 dBTP` ceiling).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let mut meter = Self {
            sample_rate: sr,
            coeffs: compute_polyphase_4x(),
            left: TruePeakChannel::default(),
            right: TruePeakChannel::default(),
            decay_factor: 1.0,
            hold_samples: 0,
            ceiling_lin: 10.0f32.powf(-1.0 / 20.0),
            over_count: 0,
        };
        meter.set_decay_rate(20.0);
        meter.set_hold_ms(1_500.0);
        meter
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Set meter decay rate in dB per second (`0.0..=120.0`).
    pub fn set_decay_rate(&mut self, db_per_sec: f32) {
        let r = sanitize(db_per_sec, 20.0, 0.0, 120.0);
        self.decay_factor = 10.0f32.powf(-r / (20.0 * self.sample_rate));
    }

    /// Set peak-hold duration in milliseconds (`0.0..=10_000.0`).
    pub fn set_hold_ms(&mut self, ms: f32) {
        let m = sanitize(ms, 1_500.0, 0.0, 10_000.0);
        self.hold_samples = (m * 0.001 * self.sample_rate).round() as usize;
    }

    /// Set over-ceiling threshold in dBTP (`-24.0..=6.0`, default `-1.0 dBTP`).
    pub fn set_ceiling_dbtp(&mut self, dbtp: f32) {
        let db = sanitize(dbtp, -1.0, -24.0, 6.0);
        self.ceiling_lin = 10.0f32.powf(db / 20.0);
    }

    /// Reset all meter readings, history, and over-ceiling count.
    pub fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
        self.over_count = 0;
    }

    /// Reset only the all-time maximum hold and over-ceiling counter.
    pub fn reset_max_hold(&mut self) {
        self.left.max_hold_lin = 0.0;
        self.right.max_hold_lin = 0.0;
        self.over_count = 0;
    }

    #[inline(always)]
    fn update_channel(
        ch: &mut TruePeakChannel,
        sample: f32,
        coeffs: &[[f32; TAPS_PER_PHASE]; PHASES],
        decay_factor: f32,
        hold_samples: usize,
        ceiling_lin: f32,
    ) -> bool {
        let s = if sample.is_finite() { sample } else { 0.0 };
        let abs_s = s.abs();
        if abs_s >= ch.sample_peak_lin {
            ch.sample_peak_lin = abs_s;
        } else {
            ch.sample_peak_lin *= decay_factor;
            if ch.sample_peak_lin < 1e-7 {
                ch.sample_peak_lin = 0.0;
            }
        }

        let tp = ch.push_and_peak(s, coeffs);
        if tp >= ch.true_peak_lin {
            ch.true_peak_lin = tp;
        } else {
            ch.true_peak_lin *= decay_factor;
            if ch.true_peak_lin < 1e-7 {
                ch.true_peak_lin = 0.0;
            }
        }

        if tp >= ch.hold_lin {
            ch.hold_lin = tp;
            ch.hold_counter = hold_samples;
        } else if ch.hold_counter > 0 {
            ch.hold_counter -= 1;
        } else {
            ch.hold_lin *= decay_factor;
            if ch.hold_lin < 1e-7 {
                ch.hold_lin = 0.0;
            }
        }

        if tp > ch.max_hold_lin {
            ch.max_hold_lin = tp;
        }

        tp > ceiling_lin
    }

    /// Process one mono sample (updates both channels symmetrically).
    #[inline]
    pub fn process_sample(&mut self, sample: f32) {
        self.process_stereo(sample, sample);
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) {
        let over_l = Self::update_channel(
            &mut self.left,
            left,
            &self.coeffs,
            self.decay_factor,
            self.hold_samples,
            self.ceiling_lin,
        );
        let over_r = Self::update_channel(
            &mut self.right,
            right,
            &self.coeffs,
            self.decay_factor,
            self.hold_samples,
            self.ceiling_lin,
        );
        if over_l || over_r {
            self.over_count += 1;
        }
    }

    /// Process a stereo block.
    pub fn process_block(&mut self, left: &[f32], right: &[f32]) {
        for (&l, &r) in left.iter().zip(right.iter()) {
            self.process_stereo(l, r);
        }
    }

    #[inline(always)]
    fn lin_to_dbtp(lin: f32) -> f32 {
        if lin <= 1e-7 {
            SILENCE_DBTP
        } else {
            linear_to_db(lin)
        }
    }

    /// Current decaying true peak for the left channel in dBTP.
    #[inline(always)]
    pub fn left_dbtp(&self) -> f32 {
        Self::lin_to_dbtp(self.left.true_peak_lin)
    }

    /// Current decaying true peak for the right channel in dBTP.
    #[inline(always)]
    pub fn right_dbtp(&self) -> f32 {
        Self::lin_to_dbtp(self.right.true_peak_lin)
    }

    /// Maximum of left and right decaying true peaks in dBTP.
    #[inline(always)]
    pub fn max_dbtp(&self) -> f32 {
        Self::lin_to_dbtp(self.left.true_peak_lin.max(self.right.true_peak_lin))
    }

    /// Current peak-hold value in dBTP.
    #[inline(always)]
    pub fn hold_dbtp(&self) -> f32 {
        Self::lin_to_dbtp(self.left.hold_lin.max(self.right.hold_lin))
    }

    /// All-time maximum true peak observed since construction or [`Self::reset_max_hold`] in dBTP.
    #[inline(always)]
    pub fn max_hold_dbtp(&self) -> f32 {
        Self::lin_to_dbtp(self.left.max_hold_lin.max(self.right.max_hold_lin))
    }

    /// Current raw sample peak in dBFS.
    #[inline(always)]
    pub fn sample_peak_db(&self) -> f32 {
        Self::lin_to_dbtp(self.left.sample_peak_lin.max(self.right.sample_peak_lin))
    }

    /// Inter-sample overshoot (`max_dbtp - sample_peak_db`, `>= 0.0`).
    #[inline(always)]
    pub fn isp_overshoot_db(&self) -> f32 {
        (self.max_dbtp() - self.sample_peak_db()).max(0.0)
    }

    /// Number of frames where true peak exceeded the configured ceiling.
    #[inline(always)]
    pub fn over_count(&self) -> u64 {
        self.over_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_reads_floor() {
        let mut meter = TruePeakMeter::new(48_000.0);
        for _ in 0..256 {
            meter.process_sample(0.0);
        }
        assert_eq!(meter.max_dbtp(), SILENCE_DBTP);
        assert_eq!(meter.over_count(), 0);
    }

    #[test]
    fn unity_dc_reads_zero_dbtp() {
        let mut meter = TruePeakMeter::new(48_000.0);
        // Ramp smoothly into unity DC to avoid step-edge Gibbs overshoot on the 12-tap sinc FIR.
        for i in 1..=32 {
            meter.process_sample((i as f32 / 32.0).min(1.0));
        }
        for _ in 0..64 {
            meter.process_sample(1.0);
        }
        assert!((meter.max_dbtp() - 0.0).abs() < 0.02, "dc dbtp={}", meter.max_dbtp());
    }

    #[test]
    fn fs_quarter_shifted_sine_detects_intersample_peak() {
        // Classic Fs/4 sine sampled at 45°: [0.7071, 0.7071, -0.7071, -0.7071]
        // Sample peak is -3.01 dBFS, true peak is ~0.0 dBTP!
        let mut meter = TruePeakMeter::new(48_000.0);
        meter.set_decay_rate(0.0);
        meter.set_ceiling_dbtp(-1.0);
        let s = std::f32::consts::FRAC_1_SQRT_2;
        for i in 0..256 {
            let x = match i % 4 {
                0 | 1 => s,
                _ => -s,
            };
            meter.process_sample(x);
        }
        assert!(
            (meter.sample_peak_db() - (-3.01)).abs() < 0.05,
            "sample peak={}",
            meter.sample_peak_db()
        );
        assert!(
            meter.max_dbtp().abs() < 0.25,
            "expected ~0.0 dBTP true peak, got {}",
            meter.max_dbtp()
        );
        assert!(meter.isp_overshoot_db() > 2.5);
        assert!(meter.over_count() > 0);
    }

    #[test]
    fn decay_rate_matches_db_per_sec() {
        let mut meter = TruePeakMeter::new(48_000.0);
        meter.set_decay_rate(20.0);
        for i in 1..=128 {
            meter.process_sample(i as f32 / 128.0);
        }
        for i in (0..128).rev() {
            meter.process_sample(i as f32 / 128.0);
        }
        let start_db = meter.max_dbtp();
        for _ in 0..48_000 {
            meter.process_sample(0.0);
        }
        let drop_db = start_db - meter.max_dbtp();
        assert!(
            (drop_db - 20.0).abs() < 0.5,
            "expected ~20 dB decay, got {drop_db} dB (start={start_db}, end={})",
            meter.max_dbtp()
        );
    }

    #[test]
    fn extreme_and_nan_inputs_stay_finite() {
        let mut meter = TruePeakMeter::new(48_000.0);
        meter.set_decay_rate(f32::NAN);
        meter.set_hold_ms(f32::INFINITY);
        meter.set_ceiling_dbtp(f32::NEG_INFINITY);

        for _ in 0..64 {
            meter.process_stereo(f32::NAN, f32::INFINITY);
        }
        assert!(meter.max_dbtp().is_finite());

        meter.reset();
        assert_eq!(meter.max_dbtp(), SILENCE_DBTP);
        assert_eq!(meter.over_count(), 0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut meter = TruePeakMeter::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            meter.process_stereo(x, -x);
            assert!(meter.max_dbtp().is_finite());
        }
    }
}
