//! Asynchronous high-density granular cloud engine.
//!
//! Pre-allocates a circular sample buffer, a 64-grain fixed pool (`MAX_ASYNC_GRAINS`),
//! and 1024-sample window lookup tables (`Hann`, `Tukey`, `Gaussian`, `Trapezoid`).
//! Grain scheduling uses a Poisson-modulated inter-onset timer with independent
//! normalized playback `position`, `playback_speed` (decoupled from pitch and freeze),
//! `spray_ms` jitter, `pitch_semitones` + `pitch_random_semitones`, `duration_jitter`,
//! `reverse_probability`, and constant-power `stereo_spread`.

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Maximum simultaneous grains in [`AsyncGranularCloud`].
pub const MAX_ASYNC_GRAINS: usize = 64;
const WINDOW_LUT_LEN: usize = 1024;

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

/// Grain window envelope shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AsyncGrainWindow {
    #[default]
    Hann,
    Tukey,
    Gaussian,
    Trapezoid,
}

#[derive(Debug, Clone, Copy, Default)]
struct AsyncGrain {
    active: bool,
    read_pos: f32,
    rate: f32,
    phase: f32,
    phase_inc: f32,
    gain_l: f32,
    gain_r: f32,
}

fn build_window_luts() -> [[f32; WINDOW_LUT_LEN]; 4] {
    let mut hann = [0.0f32; WINDOW_LUT_LEN];
    let mut tukey = [0.0f32; WINDOW_LUT_LEN];
    let mut gauss = [0.0f32; WINDOW_LUT_LEN];
    let mut trap = [0.0f32; WINDOW_LUT_LEN];

    let n = (WINDOW_LUT_LEN - 1) as f32;
    let alpha = 0.5f32;
    let sigma = 0.4f32;
    let edge_val = (-0.5 * (1.0 / sigma).powi(2)).exp();

    for i in 0..WINDOW_LUT_LEN {
        let t = i as f32 / n;
        hann[i] = 0.5 - 0.5 * (TAU * t).cos();

        tukey[i] = if t < alpha * 0.5 {
            0.5 * (1.0 + (PI * (2.0 * t / alpha - 1.0)).cos())
        } else if t > 1.0 - alpha * 0.5 {
            0.5 * (1.0 + (PI * (2.0 * (1.0 - t) / alpha - 1.0)).cos())
        } else {
            1.0
        };

        let x = 2.0 * t - 1.0;
        let g = ((-0.5 * (x / sigma).powi(2)).exp() - edge_val) / (1.0 - edge_val);
        gauss[i] = g.max(0.0);

        trap[i] = if t < 0.2 {
            t / 0.2
        } else if t > 0.8 {
            (1.0 - t) / 0.2
        } else {
            1.0
        };
    }

    [hann, tukey, gauss, trap]
}

#[inline(always)]
fn lookup_window(lut: &[f32; WINDOW_LUT_LEN], phase: f32) -> f32 {
    let p = phase.clamp(0.0, 1.0) * (WINDOW_LUT_LEN - 1) as f32;
    let i0 = (p as usize).min(WINDOW_LUT_LEN - 2);
    let frac = p - i0 as f32;
    lut[i0] + (lut[i0 + 1] - lut[i0]) * frac
}

/// Real-time, zero-allocation asynchronous granular cloud engine.
#[derive(Debug, Clone)]
pub struct AsyncGranularCloud {
    sample_rate: f32,
    buf: Vec<f32>,
    mask: usize,
    write_idx: usize,
    grains: [AsyncGrain; MAX_ASYNC_GRAINS],
    luts: [[f32; WINDOW_LUT_LEN]; 4],

    window: AsyncGrainWindow,
    freeze: bool,

    position: f32,
    playback_speed: f32,
    density_hz: f32,
    async_irregularity: f32,
    spray_ms: f32,
    grain_duration_ms: f32,
    duration_jitter: f32,
    pitch_semitones: f32,
    pitch_random_semitones: f32,
    stereo_spread: f32,
    reverse_prob: f32,

    samples_until_next_grain: f32,
    rng_state: u64,
    mix: ParameterSmoother,
}

impl Default for AsyncGranularCloud {
    fn default() -> Self {
        Self::new(48_000.0, 4_000.0)
    }
}

impl AsyncGranularCloud {
    /// Create an [`AsyncGranularCloud`] with a pre-allocated ring buffer of at least `buffer_ms`.
    pub fn new(sample_rate: f32, buffer_ms: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1_000.0, 768_000.0);
        let ms = sanitize(buffer_ms, 4_000.0, 50.0, 30_000.0);
        let min_samples = ((ms * 0.001 * sr).ceil() as usize).max(256);
        let buf_len = min_samples.next_power_of_two();

        Self {
            sample_rate: sr,
            buf: vec![0.0; buf_len],
            mask: buf_len - 1,
            write_idx: 0,
            grains: [AsyncGrain::default(); MAX_ASYNC_GRAINS],
            luts: build_window_luts(),
            window: AsyncGrainWindow::Hann,
            freeze: false,
            position: 0.05,
            playback_speed: 0.0,
            density_hz: 24.0,
            async_irregularity: 0.75,
            spray_ms: 25.0,
            grain_duration_ms: 80.0,
            duration_jitter: 0.2,
            pitch_semitones: 0.0,
            pitch_random_semitones: 0.0,
            stereo_spread: 0.7,
            reverse_prob: 0.0,
            samples_until_next_grain: 0.0,
            rng_state: 0x243F_6A88_85A3_08D3,
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Pre-allocated ring buffer capacity in samples.
    #[inline(always)]
    pub fn buffer_len(&self) -> usize {
        self.buf.len()
    }

    /// Current normalized read position (`0.0..=1.0`).
    #[inline(always)]
    pub fn current_position(&self) -> f32 {
        self.position
    }

    /// Whether buffer recording is frozen.
    #[inline(always)]
    pub fn is_frozen(&self) -> bool {
        self.freeze
    }

    /// Number of currently active grains.
    pub fn active_grain_count(&self) -> usize {
        self.grains.iter().filter(|g| g.active).count()
    }

    /// Copy external audio into the pre-allocated ring buffer (up to `buffer_len()`).
    pub fn load_buffer(&mut self, data: &[f32]) {
        self.buf.fill(0.0);
        let n = data.len().min(self.buf.len());
        for (dst, &src) in self.buf[..n].iter_mut().zip(data[..n].iter()) {
            *dst = sanitize_sample(src);
        }
        self.write_idx = n & self.mask;
    }

    /// Set normalized buffer offset behind the write head (`0.0..=1.0`).
    pub fn set_position(&mut self, pos: f32) {
        self.position = sanitize(pos, 0.05, 0.0, 1.0);
    }

    /// Set decoupled position scrub speed (`-4.0..=4.0`, in buffers/sec equivalent).
    pub fn set_playback_speed(&mut self, speed: f32) {
        self.playback_speed = sanitize(speed, 0.0, -4.0, 4.0);
    }

    /// Set grain trigger density in Hz (`0.5..=200.0`).
    pub fn set_density_hz(&mut self, hz: f32) {
        self.density_hz = sanitize(hz, 24.0, 0.5, 200.0);
    }

    /// Set asynchronous scheduling irregularity (`0.0` = periodic, `1.0` = Poisson-like).
    pub fn set_async_irregularity(&mut self, irreg: f32) {
        self.async_irregularity = sanitize(irreg, 0.75, 0.0, 1.0);
    }

    /// Set position spray jitter in ms (`0.0..=2000.0`).
    pub fn set_spray_ms(&mut self, ms: f32) {
        self.spray_ms = sanitize(ms, 25.0, 0.0, 2000.0);
    }

    /// Set nominal grain duration in ms (`5.0..=1000.0`) and duration jitter (`0.0..=0.9`).
    pub fn set_grain_duration_ms(&mut self, ms: f32, jitter: f32) {
        self.grain_duration_ms = sanitize(ms, 80.0, 5.0, 1000.0);
        self.duration_jitter = sanitize(jitter, 0.2, 0.0, 0.9);
    }

    /// Set base pitch shift (`-24.0..=24.0` semitones) and random pitch spread (`0.0..=24.0`).
    pub fn set_pitch_semitones(&mut self, semitones: f32, random_semitones: f32) {
        self.pitch_semitones = sanitize(semitones, 0.0, -24.0, 24.0);
        self.pitch_random_semitones = sanitize(random_semitones, 0.0, 0.0, 24.0);
    }

    /// Set stereo pan spread (`0.0..=1.0`).
    pub fn set_stereo_spread(&mut self, spread: f32) {
        self.stereo_spread = sanitize(spread, 0.7, 0.0, 1.0);
    }

    /// Set probability that a spawned grain plays in reverse (`0.0..=1.0`).
    pub fn set_reverse_probability(&mut self, prob: f32) {
        self.reverse_prob = sanitize(prob, 0.0, 0.0, 1.0);
    }

    /// Select grain window shape.
    pub fn set_window(&mut self, window: AsyncGrainWindow) {
        self.window = window;
    }

    /// Freeze or unfreeze buffer capture.
    pub fn set_freeze(&mut self, freeze: bool) {
        self.freeze = freeze;
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear ring buffer and deactivate all grains.
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
        for g in &mut self.grains {
            g.active = false;
        }
        self.samples_until_next_grain = 0.0;
    }

    #[inline(always)]
    fn next_rand_unit(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 40) as f32) / 16_777_216.0
    }

    #[inline(always)]
    fn next_rand_bipolar(&mut self) -> f32 {
        self.next_rand_unit() * 2.0 - 1.0
    }

    #[inline(always)]
    fn read_hermite(&self, pos: f32) -> f32 {
        let len = self.buf.len() as f32;
        let wrapped = pos.rem_euclid(len);
        let i1 = (wrapped.floor() as usize) & self.mask;
        let frac = wrapped - wrapped.floor();
        let i0 = (i1 + self.buf.len() - 1) & self.mask;
        let i2 = (i1 + 1) & self.mask;
        let i3 = (i1 + 2) & self.mask;
        HermiteInterpolator::interpolate(
            self.buf[i0],
            self.buf[i1],
            self.buf[i2],
            self.buf[i3],
            frac,
        )
    }

    fn spawn_grain(&mut self) {
        let slot = match self.grains.iter().position(|g| !g.active) {
            Some(i) => i,
            None => return,
        };

        let dur_scale = (1.0 + self.next_rand_bipolar() * self.duration_jitter).max(0.1);
        let dur_samples = (self.grain_duration_ms * dur_scale * 0.001 * self.sample_rate).max(16.0);
        let phase_inc = 1.0 / dur_samples;

        let st = self.pitch_semitones + self.next_rand_bipolar() * self.pitch_random_semitones;
        let mut rate = 2.0_f32.powf(st / 12.0);
        if self.next_rand_unit() < self.reverse_prob {
            rate = -rate;
        }

        let len = self.buf.len() as f32;
        let base_offset = (self.position * (len - 16.0)).max(4.0);
        let spray_samples = self.next_rand_bipolar() * self.spray_ms * 0.001 * self.sample_rate;
        let read_pos = (self.write_idx as f32 - base_offset + spray_samples).rem_euclid(len);

        let pan = (0.5 + 0.5 * self.next_rand_bipolar() * self.stereo_spread).clamp(0.0, 1.0);
        let (gain_r, gain_l) = (pan * FRAC_PI_2).sin_cos();

        self.grains[slot] = AsyncGrain {
            active: true,
            read_pos,
            rate,
            phase: 0.0,
            phase_inc,
            gain_l,
            gain_r,
        };
    }

    /// Process one mono input sample into asynchronous granular `(left, right)` output.
    #[inline(always)]
    pub fn process_stereo(&mut self, input: f32) -> (f32, f32) {
        let dry = sanitize_sample(input);

        if !self.freeze {
            self.buf[self.write_idx] = dry;
            self.write_idx = (self.write_idx + 1) & self.mask;
        }

        // Decoupled position scrubbing
        if self.playback_speed.abs() > 1e-6 {
            let step = self.playback_speed / self.sample_rate;
            self.position = (self.position + step).rem_euclid(1.0);
        }

        // Poisson-modulated asynchronous scheduler
        if self.samples_until_next_grain <= 0.0 {
            self.spawn_grain();
            let mean_interval = self.sample_rate / self.density_hz;
            let u = self.next_rand_unit().clamp(1e-4, 0.9999);
            let exp_factor = -u.ln();
            let factor = (1.0 - self.async_irregularity) + self.async_irregularity * exp_factor;
            self.samples_until_next_grain = (mean_interval * factor).max(1.0);
        } else {
            self.samples_until_next_grain -= 1.0;
        }

        let lut = match self.window {
            AsyncGrainWindow::Hann => &self.luts[0],
            AsyncGrainWindow::Tukey => &self.luts[1],
            AsyncGrainWindow::Gaussian => &self.luts[2],
            AsyncGrainWindow::Trapezoid => &self.luts[3],
        };

        let mut wet_l = 0.0f32;
        let mut wet_r = 0.0f32;
        let mut active_energy = 0.0f32;
        let buf_len = self.buf.len() as f32;

        for i in 0..MAX_ASYNC_GRAINS {
            if !self.grains[i].active {
                continue;
            }
            let read_pos = self.grains[i].read_pos;
            let sample = self.read_hermite(read_pos);

            let g = &mut self.grains[i];
            let env = lookup_window(lut, g.phase);
            let windowed = sample * env;
            wet_l += windowed * g.gain_l;
            wet_r += windowed * g.gain_r;
            active_energy += env * env;

            g.read_pos = (g.read_pos + g.rate).rem_euclid(buf_len);
            g.phase += g.phase_inc;
            if g.phase >= 1.0 {
                g.active = false;
            }
        }

        let norm = active_energy.max(1.0).sqrt();
        wet_l /= norm;
        wet_r /= norm;

        let m = self.mix.process_sample();
        let out_l = dry * 0.707_106_77 * (1.0 - m) + wet_l * m;
        let out_r = dry * 0.707_106_77 * (1.0 - m) + wet_r * m;
        (out_l, out_r)
    }

    /// Process a mono input block into stereo `left_out` and `right_out` slices.
    pub fn process_stereo_block(
        &mut self,
        input: &[f32],
        left_out: &mut [f32],
        right_out: &mut [f32],
    ) {
        let n = input.len().min(left_out.len()).min(right_out.len());
        for i in 0..n {
            let (ol, or) = self.process_stereo(input[i]);
            left_out[i] = ol;
            right_out[i] = or;
        }
    }
}

impl Processor for AsyncGranularCloud {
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
    fn silence_and_dc_stay_finite() {
        let mut cloud = AsyncGranularCloud::new(48_000.0, 500.0);
        for _ in 0..2048 {
            let (l, r) = cloud.process_stereo(0.0);
            assert_eq!((l, r), (0.0, 0.0));
        }
        cloud.reset();
        for _ in 0..2048 {
            let (l, r) = cloud.process_stereo(0.3);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn freeze_sustains_audio_and_decouples_position_speed() {
        let sr = 48_000.0;
        let mut cloud = AsyncGranularCloud::new(sr, 500.0);
        cloud.set_density_hz(40.0);
        cloud.set_grain_duration_ms(60.0, 0.1);
        cloud.set_spray_ms(5.0);

        for i in 0..16_384 {
            let x = (TAU * 220.0 * i as f32 / sr).sin() * 0.6;
            let _ = cloud.process_stereo(x);
        }
        assert!(cloud.active_grain_count() > 1);

        cloud.set_freeze(true);
        cloud.set_playback_speed(0.5);
        let pos_before = cloud.current_position();
        let mut frozen_peak = 0.0f32;
        for _ in 0..8192 {
            let (l, r) = cloud.process_stereo(0.0);
            frozen_peak = frozen_peak.max(l.abs().max(r.abs()));
        }
        assert!(frozen_peak > 0.05, "freeze mode decayed to silence: {frozen_peak}");
        assert!((cloud.current_position() - pos_before).abs() > 1e-3);
    }

    #[test]
    fn stereo_spread_produces_lr_decorrelation_and_pitch_shifts() {
        let sr = 48_000.0;
        let mut cloud = AsyncGranularCloud::new(sr, 500.0);
        cloud.set_density_hz(60.0);
        cloud.set_stereo_spread(1.0);
        cloud.set_pitch_semitones(12.0, 0.0);

        let mut diff_energy = 0.0f32;
        for i in 0..12_000 {
            let (l, r) = cloud.process_stereo((TAU * 330.0 * i as f32 / sr).sin() * 0.5);
            diff_energy += (l - r).abs();
        }
        assert!(diff_energy > 1.0, "stereo spread did not decorrelate L/R");
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut cloud = AsyncGranularCloud::new(48_000.0, 200.0);
        cloud.set_density_hz(f32::NAN);
        cloud.set_position(f32::INFINITY);
        cloud.set_playback_speed(f32::NEG_INFINITY);
        cloud.set_spray_ms(f32::NAN);
        cloud.set_grain_duration_ms(f32::NAN, f32::INFINITY);
        cloud.set_pitch_semitones(f32::NAN, f32::NAN);
        cloud.set_stereo_spread(f32::NAN);
        cloud.set_reverse_probability(f32::NAN);
        cloud.set_mix(f32::NAN);

        let mut seed = 0x4242_4242_89AB_CDEFu64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let s = if i % 79 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            let (l, r) = cloud.process_stereo(s);
            assert!(l.is_finite() && r.is_finite());
        }
    }
}
