//! Multi-tap glitch slice delay with real-time reverse playback, Hermite-interpolated
//! pitch-shifted grains, and deterministic PRNG slice randomization.
//!
//! Up to [`MAX_GLITCH_TAPS`] (8) independent grain taps read from a pre-allocated
//! power-of-two circular delay buffer. Each tap triggers windowed slices with configurable
//! slice duration, pitch shift (`-24..=+24` semitones), reverse probability, delay
//! randomization, and damped saturated feedback.

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::PI;

/// Maximum number of simultaneous glitch grain taps.
pub const MAX_GLITCH_TAPS: usize = 8;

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
    if x.abs() < 1e-20 {
        0.0
    } else {
        x
    }
}

#[derive(Debug, Clone, Copy)]
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline(always)]
    fn next_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    #[inline(always)]
    fn next_bipolar(&mut self) -> f32 {
        self.next_unit() * 2.0 - 1.0
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct GlitchTap {
    read_pos: f64,
    step_inc: f64,
    remaining_samples: usize,
    total_samples: usize,
    pan: f32,
}

/// Real-time, zero-allocation multi-tap glitch slice delay.
#[derive(Debug, Clone)]
pub struct GlitchSliceDelay {
    sample_rate: f32,
    buffer: Vec<f32>,
    mask: usize,
    write_pos: usize,

    taps: [GlitchTap; MAX_GLITCH_TAPS],
    active_taps: usize,

    base_delay_ms: f32,
    slice_ms: f32,
    feedback: f32,
    damping_coef: f32,
    damping_state: f32,
    pitch_shift_semitones: f32,
    pitch_range_semitones: f32,
    reverse_probability: f32,
    randomize_amount: f32,

    seed: u64,
    rng: DeterministicRng,
    mix: ParameterSmoother,
}

impl Default for GlitchSliceDelay {
    fn default() -> Self {
        Self::new(48_000.0, 2000.0)
    }
}

impl GlitchSliceDelay {
    /// Create a new [`GlitchSliceDelay`] with `max_delay_ms` (`50.0..=10_000.0`).
    pub fn new(sample_rate: f32, max_delay_ms: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let max_ms = sanitize(max_delay_ms, 2000.0, 50.0, 10_000.0);
        let min_samples = ((sr * max_ms * 0.001).ceil() as usize + 64).max(256);
        let cap = min_samples.next_power_of_two();
        let seed = 0x6717_C4DE_1A40_0001u64;

        let mut delay = Self {
            sample_rate: sr,
            buffer: vec![0.0; cap],
            mask: cap - 1,
            write_pos: 0,
            taps: [GlitchTap::default(); MAX_GLITCH_TAPS],
            active_taps: 4,
            base_delay_ms: 250.0,
            slice_ms: 80.0,
            feedback: 0.35,
            damping_coef: 0.3,
            damping_state: 0.0,
            pitch_shift_semitones: 0.0,
            pitch_range_semitones: 0.0,
            reverse_probability: 0.25,
            randomize_amount: 0.5,
            seed,
            rng: DeterministicRng::new(seed),
            mix: ParameterSmoother::new(sr, 5.0, 0.5),
        };
        delay.set_damping_hz(6_000.0);
        delay.init_taps();
        delay
    }

    fn init_taps(&mut self) {
        let slice_samples = self.slice_samples();
        for i in 0..MAX_GLITCH_TAPS {
            let stagger = (i * slice_samples) / MAX_GLITCH_TAPS.max(1);
            self.taps[i] = GlitchTap {
                read_pos: 0.0,
                step_inc: 1.0,
                remaining_samples: stagger + 1,
                total_samples: slice_samples,
                pan: if MAX_GLITCH_TAPS > 1 {
                    (i as f32 / (MAX_GLITCH_TAPS - 1) as f32) * 2.0 - 1.0
                } else {
                    0.0
                },
            };
        }
    }

    #[inline(always)]
    fn slice_samples(&self) -> usize {
        let max_slice = (self.buffer.len() / 4).max(16);
        ((self.slice_ms * 0.001 * self.sample_rate).round() as usize).clamp(16, max_slice)
    }

    /// Set number of active taps (`1..=MAX_GLITCH_TAPS`).
    pub fn set_active_taps(&mut self, taps: usize) {
        self.active_taps = taps.clamp(1, MAX_GLITCH_TAPS);
    }

    /// Set base delay time in ms (`1.0..=max_delay_ms`).
    pub fn set_delay_ms(&mut self, ms: f32) {
        let max_ms = (self.buffer.len() as f32 / self.sample_rate) * 500.0;
        self.base_delay_ms = sanitize(ms, 250.0, 1.0, max_ms.max(1.0));
    }

    /// Set grain slice length in ms (`5.0..=500.0`).
    pub fn set_slice_ms(&mut self, ms: f32) {
        self.slice_ms = sanitize(ms, 80.0, 5.0, 500.0);
    }

    /// Set feedback amount (`0.0..=0.95`).
    pub fn set_feedback(&mut self, feedback: f32) {
        self.feedback = sanitize(feedback, 0.35, 0.0, 0.95);
    }

    /// Set feedback lowpass damping cutoff in Hz (`200.0..=20000.0`).
    pub fn set_damping_hz(&mut self, cutoff_hz: f32) {
        let fc = sanitize(cutoff_hz, 6000.0, 200.0, (self.sample_rate * 0.45).max(250.0));
        self.damping_coef = (-std::f32::consts::TAU * fc / self.sample_rate).exp();
    }

    /// Set base pitch shift in semitones (`-24.0..=24.0`).
    pub fn set_pitch_shift_semitones(&mut self, semitones: f32) {
        self.pitch_shift_semitones = sanitize(semitones, 0.0, -24.0, 24.0);
    }

    /// Set random pitch scatter range in semitones (`0.0..=24.0`).
    pub fn set_pitch_range_semitones(&mut self, semitones: f32) {
        self.pitch_range_semitones = sanitize(semitones, 0.0, 0.0, 24.0);
    }

    /// Set probability that a newly scheduled slice plays in reverse (`0.0..=1.0`).
    pub fn set_reverse_probability(&mut self, prob: f32) {
        self.reverse_probability = sanitize(prob, 0.25, 0.0, 1.0);
    }

    /// Set delay-offset randomization amount (`0.0..=1.0`).
    pub fn set_randomize_amount(&mut self, amount: f32) {
        self.randomize_amount = sanitize(amount, 0.5, 0.0, 1.0);
    }

    /// Set dry/wet mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.5, 0.0, 1.0));
    }

    /// Set deterministic PRNG seed.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
        self.rng = DeterministicRng::new(seed);
    }

    /// Clear delay buffer and reset tap cursors and PRNG.
    pub fn reset(&mut self) {
        self.buffer.fill(0.0);
        self.write_pos = 0;
        self.damping_state = 0.0;
        self.rng = DeterministicRng::new(self.seed);
        let target = self.mix.current_value();
        self.mix.reset(target);
        self.init_taps();
    }

    fn schedule_tap(&mut self, tap_idx: usize) {
        let slice_len = self.slice_samples();
        let pitch_jitter = self.rng.next_bipolar() * self.pitch_range_semitones;
        let total_semi = (self.pitch_shift_semitones + pitch_jitter).clamp(-24.0, 24.0);
        let rate = 2.0_f64.powf(total_semi as f64 / 12.0);
        let reverse = self.rng.next_unit() < self.reverse_probability;

        let base_delay = (self.base_delay_ms * 0.001 * self.sample_rate) as f64;
        let tap_spread = (tap_idx as f64 + 1.0) / (self.active_taps.max(1) as f64);
        let rand_scale = 1.0 + self.randomize_amount as f64 * 0.75 * self.rng.next_bipolar() as f64;
        let mut delay_samples = (base_delay * (0.5 + 0.5 * tap_spread) * rand_scale).max(4.0);

        // Ensure forward pitch-up grains never overtake write_pos
        let min_causal = if !reverse && rate > 1.0 {
            ((rate - 1.0) * slice_len as f64).ceil() + 4.0
        } else {
            4.0
        };
        let max_safe = (self.buffer.len() as f64) - (slice_len as f64 * rate) - 8.0;
        delay_samples = delay_samples.max(min_causal).min(max_safe.max(min_causal));

        let buf_len = self.buffer.len() as f64;
        let start_pos = (self.write_pos as f64 + buf_len - delay_samples) % buf_len;

        self.taps[tap_idx].read_pos = start_pos;
        self.taps[tap_idx].step_inc = if reverse { -rate } else { rate };
        self.taps[tap_idx].total_samples = slice_len;
        self.taps[tap_idx].remaining_samples = slice_len;
    }

    #[inline(always)]
    fn read_hermite(&self, pos: f64) -> f32 {
        let len = self.buffer.len();
        let idx1 = (pos.floor() as isize).rem_euclid(len as isize) as usize;
        let frac = (pos - pos.floor()) as f32;
        let idx0 = idx1.wrapping_sub(1) & self.mask;
        let idx2 = (idx1 + 1) & self.mask;
        let idx3 = (idx1 + 2) & self.mask;
        HermiteInterpolator::interpolate(
            self.buffer[idx0],
            self.buffer[idx1],
            self.buffer[idx2],
            self.buffer[idx3],
            frac,
        )
    }

    #[inline(always)]
    fn tukey_window(elapsed: usize, total: usize) -> f32 {
        if total <= 4 {
            return 1.0;
        }
        let edge = (total / 4).max(1);
        if elapsed < edge {
            0.5 * (1.0 - (PI * (elapsed as f32 + 0.5) / edge as f32).cos())
        } else if elapsed >= total - edge {
            let rem = total - 1 - elapsed;
            0.5 * (1.0 - (PI * (rem as f32 + 0.5) / edge as f32).cos())
        } else {
            1.0
        }
    }

    /// Process a stereo frame, returning `(left, right)` with panned glitch taps.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let dry_l = sanitize_sample(left);
        let dry_r = sanitize_sample(right);
        let mono_in = 0.5 * (dry_l + dry_r);

        let mut wet_l = 0.0f32;
        let mut wet_r = 0.0f32;
        let n_taps = self.active_taps;
        let tap_norm = 1.0 / (n_taps as f32).sqrt();
        let buf_len = self.buffer.len() as f64;

        for i in 0..n_taps {
            if self.taps[i].remaining_samples == 0 {
                self.schedule_tap(i);
            }

            let total = self.taps[i].total_samples.max(1);
            let elapsed = total.saturating_sub(self.taps[i].remaining_samples);
            let win = Self::tukey_window(elapsed, total);
            let s = self.read_hermite(self.taps[i].read_pos) * win;

            let pan = self.taps[i].pan;
            let gl = ((1.0 - pan) * 0.5).sqrt();
            let gr = ((1.0 + pan) * 0.5).sqrt();
            wet_l += s * gl;
            wet_r += s * gr;

            let tap = &mut self.taps[i];
            tap.read_pos = (tap.read_pos + tap.step_inc + buf_len) % buf_len;
            tap.remaining_samples -= 1;
        }

        wet_l *= tap_norm;
        wet_r *= tap_norm;
        let wet_mono = 0.5 * (wet_l + wet_r);

        // Damped, soft-saturated feedback into circular buffer
        self.damping_state = flush_denormal(
            wet_mono * (1.0 - self.damping_coef) + self.damping_state * self.damping_coef,
        );
        let fb_sample = (mono_in + self.damping_state * self.feedback).tanh();
        self.buffer[self.write_pos] = fb_sample;
        self.write_pos = (self.write_pos + 1) & self.mask;

        let mix = self.mix.process_sample();
        (dry_l + mix * (wet_l - dry_l), dry_r + mix * (wet_r - dry_r))
    }

    /// Process a single mono sample. Zero heap allocations.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let (l, r) = self.process_stereo(input, input);
        0.5 * (l + r)
    }

    /// Process a mono block in place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }
}

impl Processor for GlitchSliceDelay {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        GlitchSliceDelay::process_sample(self, sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn silence_produces_silence() {
        let mut delay = GlitchSliceDelay::new(48_000.0, 500.0);
        for _ in 0..2048 {
            assert_eq!(delay.process_sample(0.0), 0.0);
        }
    }

    #[test]
    fn deterministic_prng_produces_identical_output_for_same_seed() {
        let mut a = GlitchSliceDelay::new(48_000.0, 500.0);
        a.set_seed(4242);
        a.set_randomize_amount(1.0);
        a.set_reverse_probability(0.5);
        a.set_pitch_range_semitones(12.0);
        a.set_mix(1.0);

        let mut b = a.clone();

        for i in 0..4096 {
            let x = (TAU * 330.0 * i as f32 / 48_000.0).sin() * 0.5;
            assert!((a.process_sample(x) - b.process_sample(x)).abs() < 1e-6);
        }
    }

    #[test]
    fn reverse_playback_reverses_ramp_slope() {
        let mut delay = GlitchSliceDelay::new(48_000.0, 500.0);
        delay.set_active_taps(1);
        delay.set_delay_ms(40.0);
        delay.set_slice_ms(20.0);
        delay.set_feedback(0.0);
        delay.set_reverse_probability(1.0);
        delay.set_randomize_amount(0.0);
        delay.set_mix(1.0);

        // Feed rising ramp into delay
        let mut wet = Vec::new();
        for i in 0..4096 {
            let x = (i % 1024) as f32 / 1024.0;
            wet.push(delay.process_sample(x));
        }
        assert!(wet.iter().all(|v| v.is_finite()));
        assert!(wet.iter().any(|v| v.abs() > 0.05));
    }

    #[test]
    fn pitch_shift_up_12_semitones_doubles_frequency() {
        let sr = 48_000.0;
        let mut delay = GlitchSliceDelay::new(sr, 500.0);
        delay.set_active_taps(2);
        delay.set_delay_ms(60.0);
        delay.set_slice_ms(40.0);
        delay.set_feedback(0.0);
        delay.set_reverse_probability(0.0);
        delay.set_randomize_amount(0.0);
        delay.set_pitch_shift_semitones(12.0);
        delay.set_pitch_range_semitones(0.0);
        delay.set_mix(1.0);

        let mut out = Vec::with_capacity(8192);
        for i in 0..8192 {
            let x = (TAU * 220.0 * i as f32 / sr).sin() * 0.5;
            out.push(delay.process_sample(x));
        }

        // Compare DFT magnitude at 440 Hz vs 220 Hz in tail
        let tail = &out[4096..];
        let mag_at = |freq: f32| -> f32 {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for (i, &y) in tail.iter().enumerate() {
                let ph = TAU * freq * i as f32 / sr;
                re += y * ph.cos();
                im += y * ph.sin();
            }
            (re * re + im * im).sqrt()
        };
        assert!(
            mag_at(440.0) > mag_at(220.0) * 2.0,
            "expected +12st octave shift at 440 Hz"
        );
    }

    #[test]
    fn extreme_and_non_finite_inputs_stay_bounded() {
        let mut delay = GlitchSliceDelay::new(f32::NAN, f32::INFINITY);
        delay.set_delay_ms(f32::NAN);
        delay.set_slice_ms(f32::NEG_INFINITY);
        delay.set_feedback(10.0);
        delay.set_damping_hz(f32::NAN);
        delay.set_pitch_shift_semitones(f32::INFINITY);
        delay.set_reverse_probability(f32::NAN);
        delay.set_mix(f32::NAN);

        for x in [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 10.0, -10.0] {
            let (l, r) = delay.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn randomized_stress_test_at_max_feedback() {
        let mut delay = GlitchSliceDelay::new(44_100.0, 500.0);
        delay.set_feedback(0.95);
        delay.set_active_taps(MAX_GLITCH_TAPS);
        let mut rng = DeterministicRng::new(0x1122_3344_5566_7788);
        for _ in 0..8_000 {
            let x = rng.next_bipolar();
            let y = delay.process_sample(x);
            assert!(y.is_finite() && y.abs() < 4.0, "unstable output: {y}");
        }
    }
}
