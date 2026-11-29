//! 4x oversampled lookahead True Inter-Sample Peak (ISP) protector.
//!
//! Built atop the 4-phase × 12-tap Blackman-Harris windowed sinc polyphase FIR
//! architecture from [`crate::synthesis::metering::true_peak_meter`]. By evaluating
//! 4x inter-sample peaks ahead of a latency-aligned stereo delay line, computing a
//! monotonic sliding-window minimum gain across the full 12-tap FIR neighborhood, and
//! smoothing attack transitions with a causal moving average over the lookahead window,
//! inter-sample overshoots (such as `+3 dB` `Fs/4` 45°-shifted sines) are prevented
//! from clipping the DAC reconstruction filter.

use crate::synthesis::math_utils::{db_to_linear_approx, linear_to_db_approx};
use crate::synthesis::metering::TruePeakMeter;
use crate::synthesis::utils::{ParameterSmoother, Processor};

const TAPS_PER_PHASE: usize = 12;
const PHASES: usize = 4;
const FIR_CENTER_DELAY: usize = 5;
const FIR_HOLD_SAMPLES: usize = 12;
const FIR_HALF_HOLD: usize = 6;
const MAX_LOOKAHEAD_MS: f32 = 10.0;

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

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-20 {
        0.0
    } else {
        x
    }
}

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
struct PolyphaseDetector {
    hist: [f32; TAPS_PER_PHASE],
}

impl Default for PolyphaseDetector {
    fn default() -> Self {
        Self {
            hist: [0.0; TAPS_PER_PHASE],
        }
    }
}

impl PolyphaseDetector {
    fn reset(&mut self) {
        self.hist = [0.0; TAPS_PER_PHASE];
    }

    #[inline(always)]
    fn push_and_peak(&mut self, sample: f32, coeffs: &[[f32; TAPS_PER_PHASE]; PHASES]) -> f32 {
        for i in (1..TAPS_PER_PHASE).rev() {
            self.hist[i] = self.hist[i - 1];
        }
        self.hist[0] = sample;

        let mut tp = self.hist[FIR_CENTER_DELAY].abs();
        for c in coeffs.iter().skip(1) {
            let mut acc = 0.0f32;
            for k in 0..TAPS_PER_PHASE {
                acc += self.hist[k] * c[k];
            }
            tp = tp.max(acc.abs());
        }
        tp
    }
}

/// Real-time, zero-allocation 4x oversampled lookahead True Inter-Sample Peak protector.
#[derive(Debug, Clone)]
pub struct TrueIspProtector {
    sample_rate: f32,
    coeffs: [[f32; TAPS_PER_PHASE]; PHASES],
    det_l: PolyphaseDetector,
    det_r: PolyphaseDetector,

    ceiling_dbtp: f32,
    ceiling_lin: f32,
    input_gain_smoother: ParameterSmoother,
    lookahead_ms: f32,
    lookahead_samples: usize,
    max_lookahead_samples: usize,
    release_coef: f32,

    // Latency-aligned audio ring buffer.
    delay_l: Vec<f32>,
    delay_r: Vec<f32>,
    delay_write: usize,

    // Pre-allocated monotonic deque for O(1) amortized sliding-window minimum gain.
    deque_idx: Vec<u64>,
    deque_val: Vec<f32>,
    deque_head: usize,
    deque_tail: usize,
    deque_len: usize,
    deque_cap: usize,
    sample_counter: u64,

    // Release envelope & causal moving-average gain smoother.
    env_gain: f32,
    ma_ring: Vec<f32>,
    ma_write: usize,
    ma_sum: f64,
    ma_recompute_ctr: usize,
    applied_gain: f32,

    output_meter: TruePeakMeter,
}

impl Default for TrueIspProtector {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl TrueIspProtector {
    /// Create a new ISP protector (`-1.0 dBTP` ceiling, `2.0 ms` lookahead, `60.0 ms` release).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let max_la = ((MAX_LOOKAHEAD_MS * 0.001 * sr).ceil() as usize).max(4);
        let total_delay_cap = max_la + FIR_CENTER_DELAY + FIR_HOLD_SAMPLES + 4;
        let deque_cap = max_la + FIR_HOLD_SAMPLES + 4;

        let mut protector = Self {
            sample_rate: sr,
            coeffs: compute_polyphase_4x(),
            det_l: PolyphaseDetector::default(),
            det_r: PolyphaseDetector::default(),
            ceiling_dbtp: -1.0,
            ceiling_lin: 10.0f32.powf(-1.0 / 20.0),
            input_gain_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
            lookahead_ms: 2.0,
            lookahead_samples: 0,
            max_lookahead_samples: max_la,
            release_coef: 0.99,
            delay_l: vec![0.0; total_delay_cap],
            delay_r: vec![0.0; total_delay_cap],
            delay_write: 0,
            deque_idx: vec![0; deque_cap],
            deque_val: vec![1.0; deque_cap],
            deque_head: 0,
            deque_tail: 0,
            deque_len: 0,
            deque_cap,
            sample_counter: 0,
            env_gain: 1.0,
            ma_ring: vec![1.0; max_la + 1],
            ma_write: 0,
            ma_sum: 0.0,
            ma_recompute_ctr: 0,
            applied_gain: 1.0,
            output_meter: TruePeakMeter::new(sr),
        };
        protector.set_lookahead_ms(2.0);
        protector.set_release_ms(60.0);
        protector.set_ceiling_dbtp(-1.0);
        protector
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Total lookahead + FIR alignment latency in samples.
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        self.lookahead_samples + FIR_CENTER_DELAY + FIR_HALF_HOLD
    }

    /// Current gain reduction in dB (`>= 0.0`).
    #[inline(always)]
    pub fn gain_reduction_db(&self) -> f32 {
        if self.applied_gain < 1.0 {
            -linear_to_db_approx(self.applied_gain.max(1e-6))
        } else {
            0.0
        }
    }

    /// Output true peak reading in dBTP from the integrated [`TruePeakMeter`].
    #[inline(always)]
    pub fn output_true_peak_dbtp(&self) -> f32 {
        self.output_meter.max_dbtp()
    }

    /// Set true-peak ceiling in dBTP (`-24.0..=0.0`, default `-1.0 dBTP`).
    pub fn set_ceiling_dbtp(&mut self, dbtp: f32) {
        let db = sanitize(dbtp, -1.0, -24.0, 0.0);
        self.ceiling_dbtp = db;
        self.ceiling_lin = 10.0f32.powf(db / 20.0);
        self.output_meter.set_ceiling_dbtp(db);
    }

    /// Set lookahead duration in milliseconds (`0.5..=10.0`, default `2.0`).
    pub fn set_lookahead_ms(&mut self, ms: f32) {
        let clamped = sanitize(ms, 2.0, 0.5, MAX_LOOKAHEAD_MS);
        self.lookahead_ms = clamped;
        let la = ((clamped * 0.001 * self.sample_rate).round() as usize)
            .clamp(1, self.max_lookahead_samples);
        self.lookahead_samples = la;
        self.ma_ring.fill(1.0);
        self.ma_write = 0;
        self.ma_sum = la as f64;
    }

    /// Set release time in milliseconds (`5.0..=2000.0`, default `60.0`).
    pub fn set_release_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 60.0, 5.0, 2_000.0) * 0.001).max(1e-4);
        self.release_coef = (-1.0 / (t * self.sample_rate)).exp();
    }

    /// Set pre-limiter input drive/gain in dB (`-24.0..=24.0`, default `0.0`).
    pub fn set_input_gain_db(&mut self, db: f32) {
        let g = sanitize(db, 0.0, -24.0, 24.0);
        self.input_gain_smoother
            .set_target(db_to_linear_approx(g));
    }

    /// Clear all delay lines, detector histories, and envelope state.
    pub fn reset(&mut self) {
        self.input_gain_smoother.snap();
        self.det_l.reset();
        self.det_r.reset();
        self.delay_l.fill(0.0);
        self.delay_r.fill(0.0);
        self.delay_write = 0;
        self.deque_head = 0;
        self.deque_tail = 0;
        self.deque_len = 0;
        self.sample_counter = 0;
        self.env_gain = 1.0;
        self.ma_ring.fill(1.0);
        self.ma_write = 0;
        self.ma_sum = self.lookahead_samples as f64;
        self.ma_recompute_ctr = 0;
        self.applied_gain = 1.0;
        self.output_meter.reset();
    }

    #[inline(always)]
    fn push_min_deque(&mut self, idx: u64, val: f32, window_len: u64) {
        let cap = self.deque_cap;
        // Pop expired front elements.
        while self.deque_len > 0 {
            let front_idx = self.deque_idx[self.deque_head];
            if idx.saturating_sub(front_idx) >= window_len {
                self.deque_head = (self.deque_head + 1) % cap;
                self.deque_len -= 1;
            } else {
                break;
            }
        }
        // Pop larger back elements to keep deque monotonically non-decreasing.
        while self.deque_len > 0 {
            let back = (self.deque_tail + cap - 1) % cap;
            if self.deque_val[back] >= val {
                self.deque_tail = back;
                self.deque_len -= 1;
            } else {
                break;
            }
        }
        if self.deque_len < cap {
            self.deque_idx[self.deque_tail] = idx;
            self.deque_val[self.deque_tail] = val;
            self.deque_tail = (self.deque_tail + 1) % cap;
            self.deque_len += 1;
        }
    }

    /// Process one stereo sample pair with zero heap allocations.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let input_gain = self.input_gain_smoother.process_sample();
        let in_l = sanitize_sample(left) * input_gain;
        let in_r = sanitize_sample(right) * input_gain;

        let delay_len = self.delay_l.len();
        self.delay_l[self.delay_write] = in_l;
        self.delay_r[self.delay_write] = in_r;

        // 4x polyphase true-peak evaluation at FIR center.
        let tp_l = self.det_l.push_and_peak(in_l, &self.coeffs);
        let tp_r = self.det_r.push_and_peak(in_r, &self.coeffs);
        let tp = tp_l.max(tp_r);

        let req_gain = if tp > self.ceiling_lin && tp > 1e-9 {
            (self.ceiling_lin / tp).clamp(0.0, 1.0)
        } else {
            1.0
        };

        let win_len = (self.lookahead_samples + FIR_HOLD_SAMPLES) as u64;
        let idx = self.sample_counter;
        self.sample_counter += 1;
        self.push_min_deque(idx, req_gain, win_len);
        let min_gain = if self.deque_len > 0 {
            self.deque_val[self.deque_head]
        } else {
            1.0
        };

        // Instant attack to window minimum, exponential release.
        if min_gain < self.env_gain {
            self.env_gain = min_gain;
        } else {
            self.env_gain = flush_denormal(
                self.release_coef * self.env_gain + (1.0 - self.release_coef) * min_gain,
            );
        }

        // Causal moving-average smoothing over lookahead_samples.
        let la = self.lookahead_samples;
        let oldest = self.ma_ring[self.ma_write];
        self.ma_ring[self.ma_write] = self.env_gain;
        self.ma_sum += (self.env_gain as f64) - (oldest as f64);
        self.ma_write = (self.ma_write + 1) % la;

        self.ma_recompute_ctr += 1;
        if self.ma_recompute_ctr >= 4096 {
            self.ma_recompute_ctr = 0;
            let mut sum = 0.0f64;
            for i in 0..la {
                sum += self.ma_ring[i] as f64;
            }
            self.ma_sum = sum;
        }

        let smooth_gain = ((self.ma_sum / la as f64) as f32).clamp(0.0, 1.0);
        // Guarantee we never exceed the instantaneous minimum gain at the aligned sample.
        let gain = smooth_gain.min(min_gain);
        self.applied_gain = gain;

        let total_latency = self.latency_samples();
        let read_idx = (self.delay_write + delay_len - total_latency) % delay_len;
        let out_l = self.delay_l[read_idx] * gain;
        let out_r = self.delay_r[read_idx] * gain;

        self.delay_write = (self.delay_write + 1) % delay_len;
        self.output_meter.process_stereo(out_l, out_r);
        (out_l, out_r)
    }

    /// Process a stereo block in-place.
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}

impl Processor for TrueIspProtector {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process_stereo(sample, sample).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_and_below_ceiling_pass_cleanly() {
        let mut lim = TrueIspProtector::new(48_000.0);
        for _ in 0..512 {
            assert_eq!(lim.process_stereo(0.0, 0.0), (0.0, 0.0));
        }
        assert_eq!(lim.gain_reduction_db(), 0.0);

        let mut max_out = 0.0f32;
        for i in 0..1024 {
            let s = (std::f32::consts::TAU * 440.0 * i as f32 / 48_000.0).sin() * 0.25;
            let (l, r) = lim.process_stereo(s, -s);
            assert!(l.is_finite() && r.is_finite());
            max_out = max_out.max(l.abs());
        }
        assert!((max_out - 0.25).abs() < 0.02, "below ceiling attenuated: {max_out}");
    }

    #[test]
    fn fs_quarter_intersample_peak_is_protected() {
        let sr = 48_000.0;
        let mut lim = TrueIspProtector::new(sr);
        lim.set_ceiling_dbtp(-1.0);
        lim.set_lookahead_ms(2.0);

        let mut verify_meter = TruePeakMeter::new(sr);
        verify_meter.set_decay_rate(0.0);

        // Classic Fs/4 45°-shifted sine at 0.95 sample peak -> ~+2.55 dBTP true peak!
        let amp = 0.95f32;
        for i in 0..2048 {
            let x = match i % 4 {
                0 | 1 => amp,
                _ => -amp,
            };
            let (ol, or) = lim.process_stereo(x, -x);
            verify_meter.process_stereo(ol, or);
        }

        let max_dbtp = verify_meter.max_hold_dbtp();
        assert!(
            max_dbtp <= -0.9,
            "ISP leaked above -1.0 dBTP ceiling: {max_dbtp} dBTP"
        );
        assert!(lim.gain_reduction_db() > 2.0);
    }

    #[test]
    fn hot_impulse_burst_and_nan_inputs_stay_bounded() {
        let mut lim = TrueIspProtector::new(48_000.0);
        lim.set_ceiling_dbtp(-1.0);

        let mut meter = TruePeakMeter::new(48_000.0);
        for i in 0..1024 {
            let x = if i == 200 { 2.5 } else { 0.0 };
            let (ol, or) = lim.process_stereo(x, x);
            assert!(ol.is_finite() && or.is_finite());
            meter.process_stereo(ol, or);
        }
        assert!(meter.max_hold_dbtp() <= -0.85, "impulse dbtp={}", meter.max_hold_dbtp());

        lim.set_ceiling_dbtp(f32::NAN);
        lim.set_lookahead_ms(f32::INFINITY);
        lim.set_release_ms(f32::NEG_INFINITY);
        for _ in 0..256 {
            let (l, r) = lim.process_stereo(f32::NAN, f32::INFINITY);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut lim = TrueIspProtector::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r * 2.0 };
            let (l, r_out) = lim.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
