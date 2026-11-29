//! Real-time, zero-allocation granular delay with pitch shifting, reverse grains,
//! time spray, stereo spread, and buffer freeze.
//!
//! Spawns up to [`MAX_GRAIN_VOICES`] (16) Hann-windowed grains on a pre-allocated
//! stereo circular buffer, reading with cubic Hermite interpolation.

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother};
use std::f32::consts::{FRAC_PI_2, TAU};

/// Maximum simultaneous grain voices.
pub const MAX_GRAIN_VOICES: usize = 16;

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
    if x.is_finite() { x } else { 0.0 }
}

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-20 { 0.0 } else { x }
}

#[derive(Debug, Clone, Copy, Default)]
struct Grain {
    active: bool,
    read_pos: f32,
    rate: f32,
    phase: f32,
    phase_inc: f32,
    gain_l: f32,
    gain_r: f32,
}

/// Real-time, zero-allocation granular stereo delay.
#[derive(Debug, Clone)]
pub struct GranularDelay {
    sample_rate: f32,
    max_delay_ms: f32,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    mask: usize,
    write_idx: usize,
    grains: [Grain; MAX_GRAIN_VOICES],
    grain_timer: f32,
    delay_ms: f32,
    grain_size_ms: f32,
    density_hz: f32,
    pitch_semitones: f32,
    reverse_prob: f32,
    spray_ms: f32,
    spread: f32,
    feedback: f32,
    freeze: bool,
    mix: ParameterSmoother,
    rng_state: u32,
}

impl Default for GranularDelay {
    fn default() -> Self {
        Self::new(48_000.0, 2_000.0)
    }
}

impl GranularDelay {
    /// Create a new granular delay pre-allocated up to `max_delay_ms`.
    pub fn new(sample_rate: f32, max_delay_ms: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let max_ms = sanitize(max_delay_ms, 2_000.0, 50.0, 10_000.0);
        let min_samples = (max_ms * 0.001 * sr).ceil() as usize + 64;
        let cap = min_samples.max(256).next_power_of_two();

        Self {
            sample_rate: sr,
            max_delay_ms: max_ms,
            buf_l: vec![0.0; cap],
            buf_r: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            grains: [Grain::default(); MAX_GRAIN_VOICES],
            grain_timer: 1.0,
            delay_ms: 150.0f32.min(max_ms * 0.5),
            grain_size_ms: 80.0,
            density_hz: 20.0,
            pitch_semitones: 0.0,
            reverse_prob: 0.0,
            spray_ms: 25.0,
            spread: 0.5,
            feedback: 0.25,
            freeze: false,
            mix: ParameterSmoother::new(sr, 10.0, 0.5),
            rng_state: 0x1234_5678,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Whether buffer freeze is currently active.
    #[inline(always)]
    pub fn is_frozen(&self) -> bool {
        self.freeze
    }

    /// Set base grain read delay in ms (`5.0..=max_delay_ms`).
    pub fn set_delay_ms(&mut self, ms: f32) {
        self.delay_ms = sanitize(ms, 150.0, 5.0, self.max_delay_ms);
    }

    /// Set grain window duration in ms (`10.0..=400.0`).
    pub fn set_grain_size_ms(&mut self, ms: f32) {
        self.grain_size_ms = sanitize(ms, 80.0, 10.0, 400.0);
    }

    /// Set grain spawn density in grains per second (`1.0..=60.0`).
    pub fn set_density(&mut self, grains_per_sec: f32) {
        self.density_hz = sanitize(grains_per_sec, 20.0, 1.0, 60.0);
    }

    /// Set grain pitch shift in semitones (`-24.0..=24.0`).
    pub fn set_pitch_semitones(&mut self, semitones: f32) {
        self.pitch_semitones = sanitize(semitones, 0.0, -24.0, 24.0);
    }

    /// Set probability that a spawned grain plays in reverse (`0.0..=1.0`).
    pub fn set_reverse_probability(&mut self, prob: f32) {
        self.reverse_prob = sanitize(prob, 0.0, 0.0, 1.0);
    }

    /// Set random time jitter (spray) in ms (`0.0..=250.0`).
    pub fn set_spray_ms(&mut self, ms: f32) {
        self.spray_ms = sanitize(ms, 25.0, 0.0, 250.0);
    }

    /// Set stereo pan randomization width (`0.0..=1.0`).
    pub fn set_spread(&mut self, spread: f32) {
        self.spread = sanitize(spread, 0.5, 0.0, 1.0);
    }

    /// Set feedback amount (`0.0..=0.85`).
    pub fn set_feedback(&mut self, feedback: f32) {
        self.feedback = sanitize(feedback, 0.25, 0.0, 0.85);
    }

    /// Freeze or unfreeze the input buffer. When frozen, grains continue reading the captured buffer.
    pub fn set_freeze(&mut self, freeze: bool) {
        self.freeze = freeze;
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.5, 0.0, 1.0));
    }

    /// Clear circular buffers and active grains.
    pub fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.grains = [Grain::default(); MAX_GRAIN_VOICES];
        self.grain_timer = 1.0;
    }

    #[inline(always)]
    fn next_rand_01(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x as f32) * (1.0 / 4_294_967_296.0)
    }

    fn spawn_grain(&mut self) {
        let slot = match self.grains.iter().position(|g| !g.active) {
            Some(idx) => idx,
            None => return,
        };

        let grain_samples = (self.grain_size_ms * 0.001 * self.sample_rate).max(16.0);
        let pitch_ratio = 2.0f32.powf(self.pitch_semitones / 12.0);
        let is_rev = self.next_rand_01() < self.reverse_prob;
        let rate = if is_rev { -pitch_ratio } else { pitch_ratio };

        let spray_samp = self.next_rand_01() * self.spray_ms * 0.001 * self.sample_rate;
        let base_delay = self.delay_ms * 0.001 * self.sample_rate;
        let safety = if rate > 1.0 {
            (rate - 1.0) * grain_samples + 4.0
        } else {
            4.0
        };
        let max_d = (self.buf_l.len() - 8) as f32;
        let effective_delay = (base_delay + spray_samp).max(safety).min(max_d);

        let cap_f = self.buf_l.len() as f32;
        let mut read_pos = (self.write_idx as f32) - effective_delay;
        while read_pos < 0.0 {
            read_pos += cap_f;
        }

        let pan = (self.next_rand_01() * 2.0 - 1.0) * self.spread;
        let angle = (pan + 1.0) * 0.5 * FRAC_PI_2;
        let (sin_p, cos_p) = angle.sin_cos();

        self.grains[slot] = Grain {
            active: true,
            read_pos,
            rate,
            phase: 0.0,
            phase_inc: 1.0 / grain_samples,
            gain_l: cos_p * 1.4142135,
            gain_r: sin_p * 1.4142135,
        };
    }

    #[inline(always)]
    fn read_hermite(buf: &[f32], mask: usize, pos: f32) -> f32 {
        let cap = buf.len();
        let idx1 = pos.floor() as usize;
        let frac = pos - idx1 as f32;
        let y0 = buf[(idx1 + cap - 1) & mask];
        let y1 = buf[idx1 & mask];
        let y2 = buf[(idx1 + 1) & mask];
        let y3 = buf[(idx1 + 2) & mask];
        HermiteInterpolator::interpolate(y0, y1, y2, y3, frac)
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let mix = self.mix.process_sample();

        self.grain_timer += self.density_hz / self.sample_rate;
        if self.grain_timer >= 1.0 {
            self.grain_timer -= 1.0;
            self.spawn_grain();
        }

        let cap_f = self.buf_l.len() as f32;
        let mut sum_l = 0.0f32;
        let mut sum_r = 0.0f32;

        for grain in &mut self.grains {
            if !grain.active {
                continue;
            }
            let win = 0.5 * (1.0 - (TAU * grain.phase).cos());
            let sl = Self::read_hermite(&self.buf_l, self.mask, grain.read_pos);
            let sr = Self::read_hermite(&self.buf_r, self.mask, grain.read_pos);

            sum_l += sl * win * grain.gain_l;
            sum_r += sr * win * grain.gain_r;

            grain.read_pos += grain.rate;
            if grain.read_pos >= cap_f {
                grain.read_pos -= cap_f;
            } else if grain.read_pos < 0.0 {
                grain.read_pos += cap_f;
            }

            grain.phase += grain.phase_inc;
            if grain.phase >= 1.0 {
                grain.active = false;
            }
        }

        let overlap = (self.density_hz * (self.grain_size_ms * 0.001) * 0.5).max(1.0);
        let norm = 1.0 / overlap.sqrt();
        let wet_l = (sum_l * norm).tanh();
        let wet_r = (sum_r * norm).tanh();

        if !self.freeze {
            self.buf_l[self.write_idx] =
                flush_denormal((left + wet_l * self.feedback).clamp(-2.0, 2.0));
            self.buf_r[self.write_idx] =
                flush_denormal((right + wet_r * self.feedback).clamp(-2.0, 2.0));
            self.write_idx = (self.write_idx + 1) & self.mask;
        }

        (
            sanitize_sample(left * (1.0 - mix) + wet_l * mix),
            sanitize_sample(right * (1.0 - mix) + wet_r * mix),
        )
    }

    /// Process one mono sample.
    #[inline(always)]
    pub fn process_mono(&mut self, sample: f32) -> f32 {
        self.process_stereo(sample, sample).0
    }

    /// Process a stereo block in place.
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|s| s * s).sum::<f32>() / buf.len() as f32).sqrt()
    }

    #[test]
    fn silence_stays_silent() {
        let mut gran = GranularDelay::new(48_000.0, 1_000.0);
        for _ in 0..4_096 {
            let (l, r) = gran.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn freeze_sustains_captured_audio_with_zero_input() {
        let sr = 48_000.0;
        let mut gran = GranularDelay::new(sr, 1_000.0);
        gran.set_delay_ms(50.0);
        gran.set_grain_size_ms(60.0);
        gran.set_density(30.0);
        gran.set_mix(1.0);

        for i in 0..16_000 {
            let x = (TAU * 330.0 * i as f32 / sr).sin() * 0.5;
            gran.process_mono(x);
        }

        gran.set_freeze(true);
        let mut tail = Vec::with_capacity(24_000);
        for _ in 0..24_000 {
            tail.push(gran.process_mono(0.0));
        }
        assert!(rms(&tail[12_000..]) > 0.05, "freeze died out: {}", rms(&tail[12_000..]));
    }

    #[test]
    fn pitch_up_raises_zero_crossing_rate() {
        let sr = 48_000.0;
        let run_zcr = |semitones: f32| -> usize {
            let mut gran = GranularDelay::new(sr, 1_000.0);
            gran.set_delay_ms(100.0);
            gran.set_grain_size_ms(80.0);
            gran.set_density(25.0);
            gran.set_spray_ms(0.0);
            gran.set_pitch_semitones(semitones);
            gran.set_mix(1.0);
            for _ in 0..4_800 {
                gran.process_mono(0.0);
            }
            let mut prev = 0.0f32;
            let mut zcr = 0usize;
            for i in 0..24_000 {
                let x = (TAU * 220.0 * i as f32 / sr).sin() * 0.5;
                let y = gran.process_mono(x);
                if i > 12_000 && ((prev < 0.0 && y >= 0.0) || (prev >= 0.0 && y < 0.0)) {
                    zcr += 1;
                }
                prev = y;
            }
            zcr
        };

        let z_0 = run_zcr(0.0);
        let z_up = run_zcr(12.0);
        assert!(z_up > (z_0 as f32 * 1.6) as usize, "z_0={z_0}, z_up={z_up}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut gran = GranularDelay::new(48_000.0, 500.0);
        gran.set_delay_ms(f32::NAN);
        gran.set_grain_size_ms(f32::INFINITY);
        gran.set_density(f32::NEG_INFINITY);
        gran.set_pitch_semitones(f32::NAN);
        gran.set_reverse_probability(f32::NAN);
        gran.set_spray_ms(f32::NAN);
        gran.set_spread(f32::NAN);
        gran.set_feedback(f32::NAN);
        gran.set_mix(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            let (l, r) = gran.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        gran.reset();
        assert_eq!(gran.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut gran = GranularDelay::new(48_000.0, 250.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = gran.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
