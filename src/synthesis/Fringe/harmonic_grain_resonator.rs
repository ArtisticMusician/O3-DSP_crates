//! Pitch-locked Harmonic Grain Resonator.
//!
//! Tracks the incoming fundamental period via [`YinPitchDetector`] and locks granular
//! delay lengths to an integer multiple of that pitch period, then routes each grain
//! through a dedicated 2-pole TPT bandpass resonator quantized to a musical scale.
//!
//! # Musical & Sonic Character
//! - **Pitch-Locked Grains**: Because grain duration is an exact multiple of the detected
//!   fundamental period, grain boundaries align with waveform periodicity, minimizing
//!   incoherent grain-rate buzz and creating pitched harmonic clouds.
//! - **Transient Chimes**: A fast/slow envelope transient detector immediately spawns
//!   shimmering bandpass-filtered grains when percussive attacks hit the input, turning
//!   drums, plucks, or vocals into pitched, chime-like textures.
//!
//! All delay lines, window LUTs, FFT scratch, and the 16-grain resonator pool are
//! pre-allocated in [`HarmonicGrainResonator::new`]. Hot processing paths perform zero
//! heap allocations.

use crate::synthesis::spectral::YinPitchDetector;
use crate::synthesis::utils::{rand_utils::Rng, HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::{PI, TAU};

/// Maximum number of simultaneous active grains in [`HarmonicGrainResonator`].
pub const MAX_HARMONIC_GRAINS: usize = 16;

const WINDOW_LUT_LEN: usize = 512;
const MAX_DELAY_SECONDS: f32 = 1.25;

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

/// Musical scale used to quantize grain bandpass resonator frequencies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MusicalScale {
    Chromatic,
    Major,
    Minor,
    #[default]
    PentatonicMajor,
    PentatonicMinor,
    Dorian,
    Lydian,
    WholeTone,
    HarmonicMinor,
    JustFifths,
}

impl MusicalScale {
    fn intervals(self) -> &'static [i32] {
        match self {
            MusicalScale::Chromatic => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            MusicalScale::Major => &[0, 2, 4, 5, 7, 9, 11],
            MusicalScale::Minor => &[0, 2, 3, 5, 7, 8, 10],
            MusicalScale::PentatonicMajor => &[0, 2, 4, 7, 9],
            MusicalScale::PentatonicMinor => &[0, 3, 5, 7, 10],
            MusicalScale::Dorian => &[0, 2, 3, 5, 7, 9, 10],
            MusicalScale::Lydian => &[0, 2, 4, 6, 7, 9, 11],
            MusicalScale::WholeTone => &[0, 2, 4, 6, 8, 10],
            MusicalScale::HarmonicMinor => &[0, 2, 3, 5, 7, 8, 11],
            MusicalScale::JustFifths => &[0, 7],
        }
    }
}

/// Quantize a frequency `hz` to the nearest degree in `scale` rooted at `root_midi`,
/// optionally shifting by `degree_offset` scale steps.
///
/// Non-finite or non-positive inputs safely fall back to the root frequency.
pub fn quantize_hz_to_scale(
    hz: f32,
    root_midi: f32,
    scale: MusicalScale,
    degree_offset: i32,
) -> f32 {
    let root = sanitize(root_midi, 60.0, 12.0, 108.0);
    let safe_hz = if hz.is_finite() && hz > 1.0 {
        hz.clamp(20.0, 18_000.0)
    } else {
        440.0 * 2.0_f32.powf((root - 69.0) / 12.0)
    };

    let midi = 69.0 + 12.0 * (safe_hz / 440.0).log2();
    let intervals = scale.intervals();
    let len = intervals.len() as i32;

    let rel = midi - root;
    let octave = (rel / 12.0).floor() as i32;
    let rem = rel - (octave as f32) * 12.0;

    let mut best_idx = 0usize;
    let mut best_dist = f32::INFINITY;
    let mut best_oct = octave;

    for oct_shift in -1..=1 {
        for (idx, &iv) in intervals.iter().enumerate() {
            let candidate = iv as f32 + (oct_shift as f32) * 12.0;
            let dist = (rem - candidate).abs();
            if dist < best_dist {
                best_dist = dist;
                best_idx = idx;
                best_oct = octave + oct_shift;
            }
        }
    }

    let total_degree = best_oct * len + best_idx as i32 + degree_offset;
    let shifted_oct = total_degree.div_euclid(len);
    let shifted_idx = total_degree.rem_euclid(len) as usize;
    let quantized_midi = (root + (shifted_oct as f32) * 12.0 + intervals[shifted_idx] as f32)
        .clamp(24.0, 124.0);

    440.0 * 2.0_f32.powf((quantized_midi - 69.0) / 12.0)
}

#[derive(Debug, Clone, Copy, Default)]
struct HarmonicGrain {
    active: bool,
    read_pos: f32,
    read_inc: f32,
    age: usize,
    length: usize,
    pan_l: f32,
    pan_r: f32,
    gain: f32,
    // 2-pole TPT bandpass SVF state
    ic1eq: f32,
    ic2eq: f32,
    g: f32,
    k: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    bp_gain: f32,
}

impl HarmonicGrain {
    fn reset(&mut self) {
        self.active = false;
        self.age = 0;
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    #[inline(always)]
    fn configure_bandpass(&mut self, center_hz: f32, q: f32, sample_rate: f32) {
        let f = sanitize(center_hz, 440.0, 30.0, sample_rate * 0.44);
        let safe_q = sanitize(q, 8.0, 0.7, 36.0);
        let g = (PI * f / sample_rate).tan().min(5.0);
        let k = 1.0 / safe_q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        self.g = g;
        self.k = k;
        self.a1 = a1;
        self.a2 = a2;
        self.a3 = a3;
        // Compensate bandpass gain so high-Q chime resonators stay musical without clipping.
        self.bp_gain = (0.35 * safe_q.sqrt()).min(2.5);
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    #[inline(always)]
    fn process_bandpass(&mut self, x: f32) -> f32 {
        let v3 = x - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = flush_denormal(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal(2.0 * v2 - self.ic2eq);
        v1 * self.bp_gain
    }
}

/// Real-time, zero-allocation pitch-locked Harmonic Grain Resonator.
#[derive(Debug, Clone)]
pub struct HarmonicGrainResonator {
    sample_rate: f32,
    delay_buf: Vec<f32>,
    delay_mask: usize,
    write_pos: usize,

    window_lut: [f32; WINDOW_LUT_LEN],
    grains: [HarmonicGrain; MAX_HARMONIC_GRAINS],
    pitch_detector: YinPitchDetector,
    rng: Rng,

    // Pitch & transient tracking state
    pitch_lock: bool,
    locked_pitch_hz: f32,
    locked_period_samples: f32,
    period_multiplier: f32,
    scale: MusicalScale,
    root_midi: f32,

    density: f32,
    transient_sensitivity: f32,
    samples_until_next_grain: f32,
    transient_cooldown: usize,
    fast_env: f32,
    slow_env: f32,
    fast_coef: f32,
    slow_coef: f32,

    // Smoothed controls
    delay_ms_smoother: ParameterSmoother,
    feedback_smoother: ParameterSmoother,
    resonance_q_smoother: ParameterSmoother,
    stereo_spread_smoother: ParameterSmoother,
    mix_smoother: ParameterSmoother,

    // Feedback DC blocker
    fb_dc_x1: f32,
    fb_dc_y1: f32,
    last_wet_mono: f32,
}

impl Default for HarmonicGrainResonator {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl HarmonicGrainResonator {
    /// Create a new [`HarmonicGrainResonator`] at `sample_rate` Hz.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let min_cap = (sr * MAX_DELAY_SECONDS).ceil() as usize + 16;
        let cap = min_cap.max(4096).next_power_of_two();

        let mut window_lut = [0.0f32; WINDOW_LUT_LEN];
        for (i, slot) in window_lut.iter_mut().enumerate() {
            let phase = i as f32 / (WINDOW_LUT_LEN - 1) as f32;
            *slot = 0.5 - 0.5 * (TAU * phase).cos();
        }

        let default_pitch = 220.0;
        let mut pitch_detector = YinPitchDetector::with_config(sr, 1024, 256);
        pitch_detector.set_frequency_range(55.0, (2_200.0_f32).min(sr * 0.42));
        pitch_detector.set_threshold(0.18);

        Self {
            sample_rate: sr,
            delay_buf: vec![0.0; cap],
            delay_mask: cap - 1,
            write_pos: 0,
            window_lut,
            grains: [HarmonicGrain::default(); MAX_HARMONIC_GRAINS],
            pitch_detector,
            rng: Rng::new(0x4847_5245_534F_4E31),
            pitch_lock: true,
            locked_pitch_hz: default_pitch,
            locked_period_samples: sr / default_pitch,
            period_multiplier: 4.0,
            scale: MusicalScale::PentatonicMajor,
            root_midi: 60.0,
            density: 0.65,
            transient_sensitivity: 0.6,
            samples_until_next_grain: 0.0,
            transient_cooldown: 0,
            fast_env: 0.0,
            slow_env: 0.0,
            fast_coef: (-1.0 / (0.002 * sr)).exp(),
            slow_coef: (-1.0 / (0.045 * sr)).exp(),
            delay_ms_smoother: ParameterSmoother::new(sr, 20.0, 120.0),
            feedback_smoother: ParameterSmoother::new(sr, 15.0, 0.35),
            resonance_q_smoother: ParameterSmoother::new(sr, 15.0, 10.0),
            stereo_spread_smoother: ParameterSmoother::new(sr, 15.0, 0.75),
            mix_smoother: ParameterSmoother::new(sr, 15.0, 0.55),
            fb_dc_x1: 0.0,
            fb_dc_y1: 0.0,
            last_wet_mono: 0.0,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current locked pitch frequency in Hz.
    #[inline(always)]
    pub fn locked_pitch_hz(&self) -> f32 {
        self.locked_pitch_hz
    }

    /// Current locked pitch period in samples.
    #[inline(always)]
    pub fn locked_period_samples(&self) -> f32 {
        self.locked_period_samples
    }

    /// Number of currently active chime grains.
    pub fn active_grain_count(&self) -> usize {
        self.grains.iter().filter(|g| g.active).count()
    }

    /// Select the musical scale used to quantize grain bandpass resonators.
    pub fn set_scale(&mut self, scale: MusicalScale) {
        self.scale = scale;
    }

    /// Set the scale root note in MIDI note numbers (`12.0..=108.0`, default `60.0` = C4).
    pub fn set_root_midi(&mut self, root_midi: f32) {
        self.root_midi = sanitize(root_midi, 60.0, 12.0, 108.0);
    }

    /// Set the scale root frequency in Hz (`20.0..=4000.0`).
    pub fn set_root_hz(&mut self, root_hz: f32) {
        let hz = sanitize(root_hz, 261.6256, 20.0, 4000.0);
        self.root_midi = (69.0 + 12.0 * (hz / 440.0).log2()).clamp(12.0, 108.0);
    }

    /// Set grain length as a multiple of the locked pitch period (`1.0..=16.0`, default `4.0`).
    pub fn set_period_multiplier(&mut self, mult: f32) {
        self.period_multiplier = sanitize(mult, 4.0, 1.0, 16.0);
    }

    /// Enable or disable automatic pitch-period locking (`true` by default).
    pub fn set_pitch_lock(&mut self, enabled: bool) {
        self.pitch_lock = enabled;
    }

    /// Set base delay tap offset in milliseconds (`5.0..=900.0`).
    pub fn set_delay_ms(&mut self, ms: f32) {
        self.delay_ms_smoother
            .set_target(sanitize(ms, 120.0, 5.0, 900.0));
    }

    /// Set feedback amount (`0.0..=0.88`).
    pub fn set_feedback(&mut self, feedback: f32) {
        self.feedback_smoother
            .set_target(sanitize(feedback, 0.35, 0.0, 0.88));
    }

    /// Set bandpass resonator Q (`0.7..=36.0`, default `10.0`).
    pub fn set_resonance_q(&mut self, q: f32) {
        self.resonance_q_smoother
            .set_target(sanitize(q, 10.0, 0.7, 36.0));
    }

    /// Set continuous grain spawn density (`0.0..=1.0`).
    pub fn set_density(&mut self, density: f32) {
        self.density = sanitize(density, 0.65, 0.0, 1.0);
    }

    /// Set sensitivity to transient attacks (`0.0..=1.0`).
    pub fn set_transient_sensitivity(&mut self, sens: f32) {
        self.transient_sensitivity = sanitize(sens, 0.6, 0.0, 1.0);
    }

    /// Set stereo pan spread across grains (`0.0..=1.0`).
    pub fn set_stereo_spread(&mut self, spread: f32) {
        self.stereo_spread_smoother
            .set_target(sanitize(spread, 0.75, 0.0, 1.0));
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix_smoother
            .set_target(sanitize(mix, 0.55, 0.0, 1.0));
    }

    /// Clear delay memory, active grains, and detector state.
    pub fn reset(&mut self) {
        self.delay_buf.fill(0.0);
        self.write_pos = 0;
        for g in &mut self.grains {
            g.reset();
        }
        self.pitch_detector.reset();
        self.locked_pitch_hz = 220.0;
        self.locked_period_samples = self.sample_rate / 220.0;
        self.samples_until_next_grain = 0.0;
        self.transient_cooldown = 0;
        self.fast_env = 0.0;
        self.slow_env = 0.0;
        self.fb_dc_x1 = 0.0;
        self.fb_dc_y1 = 0.0;
        self.last_wet_mono = 0.0;
    }

    #[inline(always)]
    fn lookup_window(&self, norm_phase: f32) -> f32 {
        let p = norm_phase.clamp(0.0, 1.0) * (WINDOW_LUT_LEN - 1) as f32;
        let idx = (p as usize).min(WINDOW_LUT_LEN - 2);
        let frac = p - idx as f32;
        self.window_lut[idx] + (self.window_lut[idx + 1] - self.window_lut[idx]) * frac
    }

    #[inline(always)]
    fn read_delay_hermite(&self, pos: f32) -> f32 {
        let len = self.delay_buf.len() as isize;
        let idx1 = pos.floor() as isize;
        let frac = pos - idx1 as f32;

        let i0 = ((idx1 - 1).rem_euclid(len)) as usize;
        let i1 = (idx1.rem_euclid(len)) as usize;
        let i2 = ((idx1 + 1).rem_euclid(len)) as usize;
        let i3 = ((idx1 + 2).rem_euclid(len)) as usize;

        HermiteInterpolator::interpolate(
            self.delay_buf[i0],
            self.delay_buf[i1],
            self.delay_buf[i2],
            self.delay_buf[i3],
            frac,
        )
    }

    fn spawn_grain(&mut self, delay_samples: f32, q: f32, spread: f32, is_transient: bool) {
        let slot = if let Some(idx) = self.grains.iter().position(|g| !g.active) {
            idx
        } else {
            // Steal the oldest grain when the pool is full.
            let mut oldest_idx = 0usize;
            let mut oldest_age = 0usize;
            for (i, g) in self.grains.iter().enumerate() {
                if g.age >= oldest_age {
                    oldest_age = g.age;
                    oldest_idx = i;
                }
            }
            oldest_idx
        };

        let max_grain = ((self.delay_buf.len() / 2).max(128)) as f32;
        let grain_len = (self.locked_period_samples * self.period_multiplier)
            .clamp(32.0, max_grain.min(self.sample_rate * 0.4)) as usize;

        let jitter = if is_transient {
            self.rng.next_f32_range(0.0, 4.0)
        } else {
            self.rng.next_f32_range(0.0, self.locked_period_samples * 0.5)
        };
        let d = (delay_samples + jitter).clamp(2.0, (self.delay_buf.len() - 8) as f32);
        let start_pos = self.write_pos as f32 - d + self.delay_buf.len() as f32;

        // Quantize resonator center frequency to the musical scale, with harmonic shimmer offsets.
        let degree_choices: [i32; 6] = [0, 1, 2, 3, 5, 7];
        let deg_idx = (self.rng.next_below(degree_choices.len() as u32)) as usize;
        let degree_offset = degree_choices[deg_idx];
        let base_hz = if self.pitch_lock {
            self.locked_pitch_hz
        } else {
            440.0 * 2.0_f32.powf((self.root_midi - 69.0) / 12.0)
        };
        let target_hz = quantize_hz_to_scale(base_hz, self.root_midi, self.scale, degree_offset);

        // Pan across stereo image
        let pan = 0.5 + self.rng.next_f32_range(-0.5, 0.5) * spread;
        let angle = pan.clamp(0.0, 1.0) * (PI * 0.5);

        let g = &mut self.grains[slot];
        g.active = true;
        g.read_pos = start_pos;
        g.read_inc = 1.0;
        g.age = 0;
        g.length = grain_len;
        g.pan_l = angle.cos();
        g.pan_r = angle.sin();
        g.gain = if is_transient { 0.85 } else { 0.55 };
        g.configure_bandpass(target_hz, q, self.sample_rate);
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let in_l = sanitize_sample(left);
        let in_r = sanitize_sample(right);
        let mono_in = 0.5 * (in_l + in_r);

        let delay_ms = self.delay_ms_smoother.process_sample();
        let feedback = self.feedback_smoother.process_sample();
        let res_q = self.resonance_q_smoother.process_sample();
        let spread = self.stereo_spread_smoother.process_sample();
        let mix = self.mix_smoother.process_sample();

        // 1. Update pitch-period tracker.
        if let Some(est) = self.pitch_detector.push_sample(mono_in) {
            if self.pitch_lock && est.pitched && est.confidence >= 0.40 && est.frequency_hz > 25.0
            {
                let target_hz = est.frequency_hz.clamp(40.0, self.sample_rate * 0.40);
                let target_period = (self.sample_rate / target_hz).clamp(8.0, self.sample_rate * 0.05);
                self.locked_pitch_hz += (target_hz - self.locked_pitch_hz) * 0.45;
                self.locked_period_samples += (target_period - self.locked_period_samples) * 0.45;
            }
        }

        // 2. Write input + DC-blocked, soft-saturated feedback into the circular delay buffer.
        let fb_raw = self.last_wet_mono * feedback;
        let dc_y = fb_raw - self.fb_dc_x1 + 0.995 * self.fb_dc_y1;
        self.fb_dc_x1 = fb_raw;
        self.fb_dc_y1 = flush_denormal(dc_y);
        let delayed_in = (mono_in + dc_y).tanh();
        self.delay_buf[self.write_pos] = delayed_in;

        // 3. Transient detection for immediate chime triggering.
        let abs_in = mono_in.abs();
        self.fast_env = self.fast_coef * self.fast_env + (1.0 - self.fast_coef) * abs_in;
        self.slow_env = self.slow_coef * self.slow_env + (1.0 - self.slow_coef) * abs_in;
        self.fast_env = flush_denormal(self.fast_env);
        self.slow_env = flush_denormal(self.slow_env);

        if self.transient_cooldown > 0 {
            self.transient_cooldown -= 1;
        }
        let transient_ratio = self.fast_env / (self.slow_env + 0.008);
        let threshold = 2.6 - 1.5 * self.transient_sensitivity;
        let delay_samples = delay_ms * 0.001 * self.sample_rate;

        if self.transient_sensitivity > 0.01
            && self.transient_cooldown == 0
            && self.fast_env > 0.015
            && transient_ratio > threshold
        {
            self.spawn_grain(16.0, res_q, spread, true);
            self.transient_cooldown = (0.018 * self.sample_rate) as usize;
        }

        // 4. Period-synchronized continuous grain scheduler.
        self.samples_until_next_grain -= 1.0;
        if self.samples_until_next_grain <= 0.0 {
            if self.density > 0.01 {
                self.spawn_grain(delay_samples, res_q, spread, false);
            }
            let grain_len = (self.locked_period_samples * self.period_multiplier).max(32.0);
            let overlap = 1.0 + self.density * 3.0;
            self.samples_until_next_grain = (grain_len / overlap).max(16.0);
        }

        // 5. Render and filter all active grains.
        let mut wet_l = 0.0f32;
        let mut wet_r = 0.0f32;

        for idx in 0..MAX_HARMONIC_GRAINS {
            if !self.grains[idx].active {
                continue;
            }
            let read_pos = self.grains[idx].read_pos;
            let raw_sample = self.read_delay_hermite(read_pos);

            let age = self.grains[idx].age;
            let length = self.grains[idx].length.max(1);
            let env = self.lookup_window(age as f32 / length as f32);

            let g = &mut self.grains[idx];
            let filtered = g.process_bandpass(raw_sample * env) * g.gain;
            wet_l += filtered * g.pan_l;
            wet_r += filtered * g.pan_r;

            g.read_pos += g.read_inc;
            g.age += 1;
            if g.age >= g.length {
                g.active = false;
            }
        }

        wet_l *= 0.45;
        wet_r *= 0.45;
        self.last_wet_mono = 0.5 * (wet_l + wet_r);

        self.write_pos = (self.write_pos + 1) & self.delay_mask;

        let out_l = in_l * (1.0 - mix) + wet_l * mix;
        let out_r = in_r * (1.0 - mix) + wet_r * mix;
        (out_l, out_r)
    }

    /// Process a stereo block in place.
    pub fn process_block_stereo(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}

impl Processor for HarmonicGrainResonator {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let (l, r) = self.process_stereo(sample, sample);
        0.5 * (l + r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dft_mag(signal: &[f32], freq_hz: f32, sample_rate: f32) -> f32 {
        let n = signal.len() as f32;
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (i, &x) in signal.iter().enumerate() {
            let phase = TAU * freq_hz * i as f32 / sample_rate;
            re += x * phase.cos();
            im -= x * phase.sin();
        }
        (re * re + im * im).sqrt() / n.max(1.0)
    }

    #[test]
    fn silence_and_dc_smoke() {
        let mut res = HarmonicGrainResonator::new(48_000.0);
        for _ in 0..2048 {
            let (l, r) = res.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }

        res.reset();
        res.set_mix(1.0);
        for _ in 0..4096 {
            let (l, r) = res.process_stereo(0.25, 0.25);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn pitch_period_locks_to_incoming_sine() {
        let sr = 48_000.0;
        let mut res = HarmonicGrainResonator::new(sr);
        let target_hz = 440.0;

        for i in 0..8192 {
            let s = (TAU * target_hz * i as f32 / sr).sin() * 0.6;
            let (l, r) = res.process_stereo(s, s);
            assert!(l.is_finite() && r.is_finite());
        }

        let detected = res.locked_pitch_hz();
        let expected_period = sr / target_hz;
        assert!(
            (detected - target_hz).abs() < 15.0,
            "expected ~{target_hz} Hz, got {detected} Hz"
        );
        assert!(
            (res.locked_period_samples() - expected_period).abs() < 4.0,
            "expected period ~{expected_period}, got {}",
            res.locked_period_samples()
        );
    }

    #[test]
    fn scale_quantizer_snaps_to_expected_notes() {
        // Root = A4 (MIDI 69 = 440 Hz), PentatonicMajor -> {A, B, C#, E, F#}
        let q = quantize_hz_to_scale(450.0, 69.0, MusicalScale::PentatonicMajor, 0);
        assert!((q - 440.0).abs() < 1.0, "450 Hz should snap to A4 440 Hz, got {q}");

        // One scale step up in A Pentatonic Major is B4 (~493.88 Hz)
        let q_up = quantize_hz_to_scale(440.0, 69.0, MusicalScale::PentatonicMajor, 1);
        assert!((q_up - 493.8833).abs() < 1.0, "expected B4, got {q_up}");

        // Non-finite input must not produce NaN
        let q_nan = quantize_hz_to_scale(f32::NAN, f32::INFINITY, MusicalScale::Major, 0);
        assert!(q_nan.is_finite() && q_nan > 20.0);
    }

    #[test]
    fn transient_produces_pitched_chime_resonance() {
        let sr = 48_000.0;
        let mut res = HarmonicGrainResonator::new(sr);
        res.set_scale(MusicalScale::JustFifths);
        res.set_root_hz(440.0);
        res.set_pitch_lock(false);
        res.set_resonance_q(22.0);
        res.set_feedback(0.5);
        res.set_mix(1.0);
        res.set_transient_sensitivity(1.0);

        let mut tail = Vec::with_capacity(6144);
        for i in 0..6144 {
            let inp = if i < 32 { 0.9 } else { 0.0 };
            let (l, r) = res.process_stereo(inp, inp);
            assert!(l.is_finite() && r.is_finite());
            tail.push(0.5 * (l + r));
        }

        let rms = (tail.iter().map(|x| x * x).sum::<f32>() / tail.len() as f32).sqrt();
        assert!(rms > 1e-3, "expected audible chime tail, got RMS {rms}");

        // With JustFifths rooted at 440 Hz, energy at scale octaves/fifths should exceed an off-scale tritone.
        let scale_energy = dft_mag(&tail, 440.0, sr)
            + dft_mag(&tail, 659.255, sr)
            + dft_mag(&tail, 880.0, sr)
            + dft_mag(&tail, 1318.51, sr);
        let tritone_energy = dft_mag(&tail, 622.25, sr);
        assert!(
            scale_energy > tritone_energy * 1.5,
            "scale energy ({scale_energy}) should dominate off-scale ({tritone_energy})"
        );
    }

    #[test]
    fn extreme_parameters_and_nan_safety() {
        let mut res = HarmonicGrainResonator::new(f32::NAN);
        res.set_root_midi(f32::INFINITY);
        res.set_root_hz(-100.0);
        res.set_period_multiplier(f32::NAN);
        res.set_delay_ms(10_000.0);
        res.set_feedback(5.0);
        res.set_resonance_q(500.0);
        res.set_density(f32::NEG_INFINITY);
        res.set_transient_sensitivity(f32::NAN);
        res.set_stereo_spread(99.0);
        res.set_mix(f32::NAN);

        for i in 0..4096 {
            let x = if i % 100 == 0 { f32::NAN } else { 10.0 };
            let (l, r) = res.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite(), "non-finite at {i}: ({l}, {r})");
        }
    }

    #[test]
    fn randomized_robustness() {
        let sr = 44_100.0;
        let mut res = HarmonicGrainResonator::new(sr);
        let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);

        for i in 0..20_000 {
            if i % 512 == 0 {
                res.set_resonance_q(rng.next_f32_range(0.5, 40.0));
                res.set_feedback(rng.next_f32_range(0.0, 0.9));
                res.set_delay_ms(rng.next_f32_range(5.0, 500.0));
                res.set_mix(rng.next_f32_range(0.0, 1.0));
            }
            let l = rng.next_f32_range(-1.0, 1.0);
            let r = rng.next_f32_range(-1.0, 1.0);
            let (ol, or) = res.process_stereo(l, r);
            assert!(ol.is_finite() && or.is_finite());
            assert!(ol.abs() < 16.0 && or.abs() < 16.0);
        }
    }
}
