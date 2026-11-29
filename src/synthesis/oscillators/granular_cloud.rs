//! Pre-allocated granular cloud engine with synchronous/asynchronous scheduling,
//! freeze mode, jittered position/pitch/pan/duration clouds, and precomputed window LUTs.

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::{FRAC_PI_2, TAU};

/// Maximum simultaneous grains in [`GranularCloudEngine`].
pub const MAX_CLOUD_GRAINS: usize = 32;
const WINDOW_LUT_LEN: usize = 512;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

/// Grain scheduling mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GrainScheduleMode {
    /// Fixed inter-onset intervals determined by `density_hz`.
    #[default]
    Synchronous,
    /// Randomized inter-onset intervals (Poisson-like cloud).
    Asynchronous,
}

/// Precomputed grain window shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GrainWindow {
    #[default]
    Hann,
    Tukey,
    Gaussian,
}

#[derive(Debug, Clone, Copy, Default)]
struct CloudGrain {
    active: bool,
    read_pos: f32,
    rate: f32,
    phase: f32,
    phase_inc: f32,
    gain_l: f32,
    gain_r: f32,
}

fn build_window_luts() -> [[f32; WINDOW_LUT_LEN]; 3] {
    let mut hann = [0.0f32; WINDOW_LUT_LEN];
    let mut tukey = [0.0f32; WINDOW_LUT_LEN];
    let mut gauss = [0.0f32; WINDOW_LUT_LEN];

    let n = (WINDOW_LUT_LEN - 1) as f32;
    let alpha = 0.5f32;
    let sigma = 0.4f32;
    let edge_val = (-0.5 * (1.0 / sigma).powi(2)).exp();

    for i in 0..WINDOW_LUT_LEN {
        let t = i as f32 / n;
        hann[i] = 0.5 - 0.5 * (TAU * t).cos();

        tukey[i] = if t < alpha * 0.5 {
            0.5 * (1.0 + (std::f32::consts::PI * (2.0 * t / alpha - 1.0)).cos())
        } else if t > 1.0 - alpha * 0.5 {
            0.5 * (1.0 + (std::f32::consts::PI * (2.0 * (1.0 - t) / alpha - 1.0)).cos())
        } else {
            1.0
        };

        let x = 2.0 * t - 1.0;
        let g = ((-0.5 * (x / sigma).powi(2)).exp() - edge_val) / (1.0 - edge_val);
        gauss[i] = g.max(0.0);
    }

    [hann, tukey, gauss]
}

#[inline(always)]
fn lookup_window(lut: &[f32; WINDOW_LUT_LEN], phase: f32) -> f32 {
    let p = phase.clamp(0.0, 1.0) * (WINDOW_LUT_LEN - 1) as f32;
    let i0 = (p as usize).min(WINDOW_LUT_LEN - 2);
    let frac = p - i0 as f32;
    lut[i0] + (lut[i0 + 1] - lut[i0]) * frac
}

/// Real-time, zero-allocation granular cloud synthesizer and buffer processor.
#[derive(Debug, Clone)]
pub struct GranularCloudEngine {
    sample_rate: f32,
    buf: Vec<f32>,
    mask: usize,
    write_idx: usize,
    grains: [CloudGrain; MAX_CLOUD_GRAINS],
    luts: [[f32; WINDOW_LUT_LEN]; 3],

    schedule_mode: GrainScheduleMode,
    window: GrainWindow,
    freeze: bool,

    position: f32,
    position_jitter: f32,
    density_hz: f32,
    duration_ms: f32,
    duration_jitter: f32,
    pitch_semitones: f32,
    pitch_jitter_semitones: f32,
    pan: f32,
    pan_jitter: f32,
    reverse_prob: f32,

    grain_timer: f32,
    rng_state: u32,
    mix_smoother: ParameterSmoother,
}

impl Default for GranularCloudEngine {
    fn default() -> Self {
        Self::new(48_000.0, 2_000.0)
    }
}

impl GranularCloudEngine {
    /// Create a new granular cloud engine pre-allocated up to `max_buffer_ms`.
    pub fn new(sample_rate: f32, max_buffer_ms: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let max_ms = sanitize(max_buffer_ms, 2_000.0, 50.0, 10_000.0);
        let min_samples = (max_ms * 0.001 * sr).ceil() as usize + 64;
        let cap = min_samples.max(256).next_power_of_two();

        Self {
            sample_rate: sr,
            buf: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            grains: [CloudGrain::default(); MAX_CLOUD_GRAINS],
            luts: build_window_luts(),
            schedule_mode: GrainScheduleMode::Synchronous,
            window: GrainWindow::Hann,
            freeze: false,
            position: 0.25,
            position_jitter: 0.05,
            density_hz: 24.0,
            duration_ms: 80.0,
            duration_jitter: 0.1,
            pitch_semitones: 0.0,
            pitch_jitter_semitones: 0.0,
            pan: 0.0,
            pan_jitter: 0.25,
            reverse_prob: 0.0,
            grain_timer: 1.0,
            rng_state: 0x243F_6A88,
            mix_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
        }
    }

    #[inline(always)]
    fn rand_unipolar(&mut self) -> f32 {
        self.rng_state ^= self.rng_state << 13;
        self.rng_state ^= self.rng_state >> 17;
        self.rng_state ^= self.rng_state << 5;
        self.rng_state as f32 / u32::MAX as f32
    }

    #[inline(always)]
    fn rand_bipolar(&mut self) -> f32 {
        self.rand_unipolar() * 2.0 - 1.0
    }

    /// Pre-load audio samples into the circular source buffer (no allocation).
    pub fn load_buffer(&mut self, samples: &[f32]) {
        self.buf.fill(0.0);
        let len = samples.len().min(self.buf.len());
        self.buf[..len].copy_from_slice(&samples[..len]);
        self.write_idx = len & self.mask;
    }

    /// Set synchronous or asynchronous grain scheduling.
    pub fn set_schedule_mode(&mut self, mode: GrainScheduleMode) {
        self.schedule_mode = mode;
    }

    /// Set grain envelope window shape (`Hann`, `Tukey`, `Gaussian`).
    pub fn set_window(&mut self, window: GrainWindow) {
        self.window = window;
    }

    /// Enable or disable buffer freeze mode.
    pub fn set_freeze(&mut self, freeze: bool) {
        self.freeze = freeze;
    }

    /// Returns `true` if buffer freeze is enabled.
    pub fn is_frozen(&self) -> bool {
        self.freeze
    }

    /// Set normalized read offset behind write head (`0.0..=1.0`).
    pub fn set_position(&mut self, pos: f32) {
        self.position = sanitize(pos, 0.25, 0.0, 1.0);
    }

    /// Set normalized position jitter (`0.0..=0.5`).
    pub fn set_position_jitter(&mut self, jitter: f32) {
        self.position_jitter = sanitize(jitter, 0.05, 0.0, 0.5);
    }

    /// Set grain spawn density in grains per second (`1.0..=120.0`).
    pub fn set_density_hz(&mut self, density_hz: f32) {
        self.density_hz = sanitize(density_hz, 24.0, 1.0, 120.0);
    }

    /// Set base grain duration in ms (`5.0..=500.0`).
    pub fn set_duration_ms(&mut self, duration_ms: f32) {
        self.duration_ms = sanitize(duration_ms, 80.0, 5.0, 500.0);
    }

    /// Set fractional duration jitter (`0.0..=0.8`).
    pub fn set_duration_jitter(&mut self, jitter: f32) {
        self.duration_jitter = sanitize(jitter, 0.1, 0.0, 0.8);
    }

    /// Set base grain pitch shift in semitones (`-24.0..=24.0`).
    pub fn set_pitch_semitones(&mut self, semitones: f32) {
        self.pitch_semitones = sanitize(semitones, 0.0, -24.0, 24.0);
    }

    /// Set pitch jitter in semitones (`0.0..=12.0`).
    pub fn set_pitch_jitter_semitones(&mut self, semitones: f32) {
        self.pitch_jitter_semitones = sanitize(semitones, 0.0, 0.0, 12.0);
    }

    /// Set center stereo pan (`-1.0..=1.0`).
    pub fn set_pan(&mut self, pan: f32) {
        self.pan = sanitize(pan, 0.0, -1.0, 1.0);
    }

    /// Set stereo pan jitter (`0.0..=1.0`).
    pub fn set_pan_jitter(&mut self, jitter: f32) {
        self.pan_jitter = sanitize(jitter, 0.25, 0.0, 1.0);
    }

    /// Set probability of spawning reverse grains (`0.0..=1.0`).
    pub fn set_reverse_probability(&mut self, prob: f32) {
        self.reverse_prob = sanitize(prob, 0.0, 0.0, 1.0);
    }

    /// Set dry/wet mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix_smoother.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Seed the internal deterministic PRNG.
    pub fn set_seed(&mut self, seed: u32) {
        self.rng_state = if seed == 0 { 0x1357_9BDF } else { seed };
    }

    /// Number of currently active grains.
    pub fn active_grain_count(&self) -> usize {
        self.grains.iter().filter(|g| g.active).count()
    }

    /// Reset buffer and all active grains.
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
        for g in &mut self.grains {
            g.active = false;
        }
        self.grain_timer = 1.0;
    }

    fn spawn_grain(&mut self) {
        let Some(slot) = self.grains.iter().position(|g| !g.active) else {
            return;
        };

        let dur_scale = (1.0 + self.rand_bipolar() * self.duration_jitter).max(0.2);
        let dur_samples = (self.duration_ms * 0.001 * self.sample_rate * dur_scale).max(16.0);
        let phase_inc = 1.0 / dur_samples;

        let semi = self.pitch_semitones + self.rand_bipolar() * self.pitch_jitter_semitones;
        let speed = (2.0_f32).powf(semi / 12.0);
        let reverse = self.rand_unipolar() < self.reverse_prob;
        let rate = if reverse { -speed } else { speed };

        let max_offset = (self.buf.len() as f32) * 0.85;
        let jittered_pos = (self.position + self.rand_bipolar() * self.position_jitter).clamp(0.01, 0.99);
        let offset = jittered_pos * max_offset;
        let read_pos = (self.write_idx as f32 - offset).rem_euclid(self.buf.len() as f32);

        let p = (self.pan + self.rand_bipolar() * self.pan_jitter).clamp(-1.0, 1.0);
        let angle = (p * 0.5 + 0.5) * FRAC_PI_2;

        self.grains[slot] = CloudGrain {
            active: true,
            read_pos,
            rate,
            phase: 0.0,
            phase_inc,
            gain_l: angle.cos(),
            gain_r: angle.sin(),
        };
    }

    #[inline(always)]
    fn read_buf_hermite(&self, pos: f32) -> f32 {
        let len = self.buf.len();
        let mask = self.mask;
        let i1 = (pos.floor() as usize) & mask;
        let frac = pos - pos.floor();
        let i0 = i1.wrapping_sub(1) & mask;
        let i2 = (i1 + 1) & mask;
        let i3 = (i1 + 2) & mask;
        let _ = len;
        HermiteInterpolator::interpolate(self.buf[i0], self.buf[i1], self.buf[i2], self.buf[i3], frac)
    }

    /// Process one mono input sample and produce a stereo cloud frame.
    #[inline(always)]
    pub fn process_stereo(&mut self, input: f32) -> (f32, f32) {
        let clean = if input.is_finite() { input } else { 0.0 };
        if !self.freeze {
            self.buf[self.write_idx] = clean;
            self.write_idx = (self.write_idx + 1) & self.mask;
        }

        self.grain_timer -= 1.0;
        if self.grain_timer <= 0.0 {
            self.spawn_grain();
            let base_interval = self.sample_rate / self.density_hz;
            self.grain_timer = match self.schedule_mode {
                GrainScheduleMode::Synchronous => base_interval,
                GrainScheduleMode::Asynchronous => base_interval * (0.25 + 1.5 * self.rand_unipolar()),
            };
        }

        let lut_idx = match self.window {
            GrainWindow::Hann => 0,
            GrainWindow::Tukey => 1,
            GrainWindow::Gaussian => 2,
        };
        let lut = self.luts[lut_idx];
        let buf_len = self.buf.len() as f32;

        let mut sum_l = 0.0f32;
        let mut sum_r = 0.0f32;
        let mut win_energy = 0.0f32;

        for idx in 0..MAX_CLOUD_GRAINS {
            if !self.grains[idx].active {
                continue;
            }
            let sample = self.read_buf_hermite(self.grains[idx].read_pos);
            let g = &mut self.grains[idx];
            let w = lookup_window(&lut, g.phase);

            sum_l += sample * w * g.gain_l;
            sum_r += sample * w * g.gain_r;
            win_energy += w * w;

            g.read_pos = (g.read_pos + g.rate).rem_euclid(buf_len);
            g.phase += g.phase_inc;
            if g.phase >= 1.0 {
                g.active = false;
            }
        }

        let norm = if win_energy > 1e-6 {
            1.0 / win_energy.sqrt().max(1.0)
        } else {
            1.0
        };
        let wet_l = sum_l * norm;
        let wet_r = sum_r * norm;
        let mix = self.mix_smoother.process_sample();
        (
            clean * (1.0 - mix) + wet_l * mix,
            clean * (1.0 - mix) + wet_r * mix,
        )
    }

    /// Process mono input slice into stereo output slices.
    pub fn process_block_stereo(&mut self, input: &[f32], left: &mut [f32], right: &mut [f32]) {
        let n = input.len().min(left.len()).min(right.len());
        for i in 0..n {
            let (l, r) = self.process_stereo(input[i]);
            left[i] = l;
            right[i] = r;
        }
    }
}

impl Processor for GranularCloudEngine {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let (l, r) = self.process_stereo(sample);
        0.5 * (l + r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freeze_sustains_audio_with_zero_input() {
        let sr = 48_000.0;
        let mut engine = GranularCloudEngine::new(sr, 500.0);
        let source: Vec<f32> = (0..16_384)
            .map(|i| (TAU * 220.0 * i as f32 / sr).sin())
            .collect();
        engine.load_buffer(&source);
        engine.set_freeze(true);
        engine.set_density_hz(40.0);
        engine.set_duration_ms(60.0);

        let mut energy = 0.0f32;
        for _ in 0..8_192 {
            let (l, r) = engine.process_stereo(0.0);
            assert!(l.is_finite() && r.is_finite());
            energy += l * l + r * r;
        }
        assert!(energy > 1.0, "freeze mode should sustain grains: energy={energy}");
    }

    #[test]
    fn window_luts_start_and_end_at_zero_with_unity_peak() {
        let luts = build_window_luts();
        for lut in &luts {
            assert!(lut[0].abs() < 1e-4, "start {}", lut[0]);
            assert!(lut[WINDOW_LUT_LEN - 1].abs() < 1e-4, "end {}", lut[WINDOW_LUT_LEN - 1]);
            let peak = lut.iter().fold(0.0f32, |a, &b| a.max(b));
            assert!((peak - 1.0).abs() < 1e-2, "peak {peak}");
        }
    }

    #[test]
    fn pan_jitter_decorrelates_stereo_channels() {
        let sr = 48_000.0;
        let mut engine = GranularCloudEngine::new(sr, 500.0);
        let source: Vec<f32> = (0..16_384)
            .map(|i| (TAU * 330.0 * i as f32 / sr).sin())
            .collect();
        engine.load_buffer(&source);
        engine.set_freeze(true);
        engine.set_schedule_mode(GrainScheduleMode::Asynchronous);
        engine.set_pan(0.0);
        engine.set_pan_jitter(1.0);
        engine.set_density_hz(50.0);

        let mut diff = 0.0f32;
        for _ in 0..4_096 {
            let (l, r) = engine.process_stereo(0.0);
            diff += (l - r).abs();
        }
        assert!(diff > 1.0, "pan jitter should produce stereo difference: {diff}");
    }

    #[test]
    fn extreme_nan_and_randomized_stress_stay_finite() {
        let sr = 48_000.0;
        let mut engine = GranularCloudEngine::new(sr, 250.0);
        engine.set_duration_ms(f32::NAN);
        engine.set_density_hz(f32::INFINITY);
        engine.set_pitch_semitones(f32::NEG_INFINITY);
        engine.set_pan(f32::NAN);
        engine.set_pan_jitter(f32::INFINITY);

        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = engine.process_stereo(x);
            assert!(l.is_finite() && r_out.is_finite() && l.abs() < 32.0 && r_out.abs() < 32.0);
        }
    }
}
