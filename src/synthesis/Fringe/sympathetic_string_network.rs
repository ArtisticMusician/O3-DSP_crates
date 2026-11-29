//! Sympathetic String Network.
//!
//! A bank of `6..=12` short, fractionally tuned Karplus-Strong delay lines arranged
//! in chordal intervals. Each string has a dedicated high-Q bandpass sympathetic
//! exciter so matching frequencies in the input gently bloom into natural acoustic
//! resonance while non-matching notes remain restrained.
//!
//! # Musical & Sonic Character
//! - **Acoustic Sympathetic Resonance**: Similar to a sitar's *taraf* strings or a
//!   piano's undamped upper strings with the sustain pedal held down.
//! - **Subtle Soundboard Coupling**: Neighboring strings share a gentle bridge
//!   coupling term so resonant energy spreads organically across the stereo field.
//!
//! All 12 string delay lines and filter states are pre-allocated in
//! [`SympatheticStringNetwork::new`]. Hot processing paths perform zero heap allocations.

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::PI;

/// Minimum number of active sympathetic strings.
pub const MIN_SYMPATHETIC_STRINGS: usize = 6;
/// Maximum number of active sympathetic strings.
pub const MAX_SYMPATHETIC_STRINGS: usize = 12;

const MIN_STRING_HZ: f32 = 40.0;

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

/// Chord voicing presets for the sympathetic string bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChordVoicing {
    #[default]
    Major,
    Minor,
    Major7,
    Minor7,
    Sus2,
    Sus4,
    Major9,
    Minor9,
    OpenFifths,
    SitarSympathetic,
    Custom,
}

impl ChordVoicing {
    fn semitones(self) -> [f32; MAX_SYMPATHETIC_STRINGS] {
        match self {
            ChordVoicing::Major => [0.0, 7.0, 12.0, 16.0, 19.0, 24.0, 28.0, 31.0, 36.0, 40.0, 43.0, 48.0],
            ChordVoicing::Minor => [0.0, 7.0, 12.0, 15.0, 19.0, 24.0, 27.0, 31.0, 36.0, 39.0, 43.0, 48.0],
            ChordVoicing::Major7 => [0.0, 7.0, 11.0, 16.0, 19.0, 23.0, 24.0, 28.0, 31.0, 35.0, 36.0, 43.0],
            ChordVoicing::Minor7 => [0.0, 7.0, 10.0, 15.0, 19.0, 22.0, 24.0, 27.0, 31.0, 34.0, 36.0, 43.0],
            ChordVoicing::Sus2 => [0.0, 2.0, 7.0, 12.0, 14.0, 19.0, 24.0, 26.0, 31.0, 36.0, 38.0, 43.0],
            ChordVoicing::Sus4 => [0.0, 5.0, 7.0, 12.0, 17.0, 19.0, 24.0, 29.0, 31.0, 36.0, 41.0, 43.0],
            ChordVoicing::Major9 => [0.0, 7.0, 11.0, 14.0, 16.0, 19.0, 23.0, 26.0, 28.0, 31.0, 38.0, 43.0],
            ChordVoicing::Minor9 => [0.0, 7.0, 10.0, 14.0, 15.0, 19.0, 22.0, 26.0, 27.0, 31.0, 38.0, 43.0],
            ChordVoicing::OpenFifths => [0.0, 7.0, 12.0, 19.0, 24.0, 31.0, 36.0, 43.0, 48.0, 55.0, 60.0, 67.0],
            ChordVoicing::SitarSympathetic => [0.0, 2.0, 4.0, 5.0, 7.0, 9.0, 11.0, 12.0, 14.0, 16.0, 19.0, 24.0],
            ChordVoicing::Custom => [0.0, 7.0, 12.0, 16.0, 19.0, 24.0, 28.0, 31.0, 36.0, 40.0, 43.0, 48.0],
        }
    }
}

#[derive(Debug, Clone)]
struct SympatheticString {
    delay_line: Vec<f32>,
    mask: usize,
    write_idx: usize,
    freq_hz: f32,
    delay_samples: f32,
    decay_gain: f32,
    prev_loop: f32,
    dc_x1: f32,
    dc_y1: f32,

    // Sympathetic bandpass detector (TPT SVF)
    ic1eq: f32,
    ic2eq: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    k: f32,
    band_env: f32,
    string_env: f32,
    pan_l: f32,
    pan_r: f32,
}

impl SympatheticString {
    fn new(sample_rate: f32) -> Self {
        let cap = ((sample_rate / MIN_STRING_HZ).ceil() as usize + 16)
            .max(128)
            .next_power_of_two();
        Self {
            delay_line: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            freq_hz: 220.0,
            delay_samples: (sample_rate / 220.0 - 0.5).max(2.0),
            decay_gain: 0.99,
            prev_loop: 0.0,
            dc_x1: 0.0,
            dc_y1: 0.0,
            ic1eq: 0.0,
            ic2eq: 0.0,
            a1: 0.0,
            a2: 0.0,
            a3: 0.0,
            k: 0.1,
            band_env: 0.0,
            string_env: 0.0,
            pan_l: 0.707,
            pan_r: 0.707,
        }
    }

    fn reset(&mut self) {
        self.delay_line.fill(0.0);
        self.write_idx = 0;
        self.prev_loop = 0.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
        self.band_env = 0.0;
        self.string_env = 0.0;
    }

    fn configure(&mut self, freq_hz: f32, decay_s: f32, sample_rate: f32, pan: f32) {
        let safe_hz = sanitize(freq_hz, 220.0, MIN_STRING_HZ, sample_rate * 0.42);
        self.freq_hz = safe_hz;

        let max_d = (self.delay_line.len() - 6) as f32;
        // Compensate 0.5-sample group delay of the 2-point Karplus-Strong average.
        self.delay_samples = (sample_rate / safe_hz - 0.5).clamp(2.0, max_d);

        let safe_decay = sanitize(decay_s, 1.8, 0.08, 12.0);
        self.decay_gain = 10.0_f32.powf(-3.0 / (safe_decay * safe_hz)).clamp(0.85, 0.9992);

        // High-Q sympathetic resonance detector tuned to string fundamental
        let g = (PI * safe_hz / sample_rate).tan().min(5.0);
        let k = 1.0 / 14.0;
        self.k = k;
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;

        let angle = pan.clamp(0.0, 1.0) * (PI * 0.5);
        self.pan_l = angle.cos();
        self.pan_r = angle.sin();
    }

    #[inline(always)]
    fn read_hermite(&self) -> f32 {
        let len = self.delay_line.len();
        let read_pos = self.write_idx as f32 - self.delay_samples + len as f32;
        let idx1 = read_pos.floor() as usize;
        let frac = read_pos - idx1 as f32;

        let y0 = self.delay_line[(idx1 + len - 1) & self.mask];
        let y1 = self.delay_line[idx1 & self.mask];
        let y2 = self.delay_line[(idx1 + 1) & self.mask];
        let y3 = self.delay_line[(idx1 + 2) & self.mask];
        HermiteInterpolator::interpolate(y0, y1, y2, y3, frac)
    }

    #[inline(always)]
    fn tick(
        &mut self,
        mono_in: f32,
        broadband_env: f32,
        bridge_feed: f32,
        brightness: f32,
        selectivity: f32,
        excitation_gain: f32,
        env_coef: f32,
    ) -> f32 {
        // 1. Sympathetic bandpass detector
        let v3 = mono_in - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = flush_denormal(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal(2.0 * v2 - self.ic2eq);
        let bp_out = v1;

        self.band_env = flush_denormal(env_coef * self.band_env + (1.0 - env_coef) * bp_out.abs());
        let gate = (self.band_env / (broadband_env + 0.015)).clamp(0.0, 1.0);

        // 2. Read fractional Karplus-Strong delay line
        let delayed = self.read_hermite();
        let lp = 0.5 * (1.0 + brightness) * delayed + 0.5 * (1.0 - brightness) * self.prev_loop;
        self.prev_loop = flush_denormal(delayed);

        let dc = lp - self.dc_x1 + 0.996 * self.dc_y1;
        self.dc_x1 = lp;
        self.dc_y1 = flush_denormal(dc);

        let excited_src = mono_in + (bp_out - mono_in) * selectivity;
        let drive = 0.035 * excitation_gain * (0.12 + 0.88 * gate);
        let next_sample = (dc * self.decay_gain + excited_src * drive + bridge_feed) * 0.25;
        let bounded = next_sample.tanh() * 4.0;

        self.delay_line[self.write_idx] = flush_denormal(bounded);
        self.write_idx = (self.write_idx + 1) & self.mask;

        self.string_env = flush_denormal(0.995 * self.string_env + 0.005 * delayed.abs());
        delayed
    }
}

/// Real-time, zero-allocation Sympathetic String Network (`6..=12` Karplus-Strong strings).
#[derive(Debug, Clone)]
pub struct SympatheticStringNetwork {
    sample_rate: f32,
    strings: Vec<SympatheticString>,
    string_count: usize,

    root_hz: f32,
    voicing: ChordVoicing,
    custom_semitones: [f32; MAX_SYMPATHETIC_STRINGS],
    decay_seconds: f32,
    selectivity: f32,
    detune_cents: f32,

    broadband_env: f32,
    env_coef: f32,
    last_bridge_sum: f32,

    brightness: ParameterSmoother,
    excitation_gain: ParameterSmoother,
    stereo_width: ParameterSmoother,
    mix: ParameterSmoother,
}

impl Default for SympatheticStringNetwork {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SympatheticStringNetwork {
    /// Create a new [`SympatheticStringNetwork`] at `sample_rate` Hz (8 strings, A3 Major).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let mut strings = Vec::with_capacity(MAX_SYMPATHETIC_STRINGS);
        for _ in 0..MAX_SYMPATHETIC_STRINGS {
            strings.push(SympatheticString::new(sr));
        }

        let mut net = Self {
            sample_rate: sr,
            strings,
            string_count: 8,
            root_hz: 220.0,
            voicing: ChordVoicing::Major,
            custom_semitones: ChordVoicing::Major.semitones(),
            decay_seconds: 1.8,
            selectivity: 0.78,
            detune_cents: 4.0,
            broadband_env: 0.0,
            env_coef: (-1.0 / (0.012 * sr)).exp(),
            last_bridge_sum: 0.0,
            brightness: ParameterSmoother::new(sr, 15.0, 0.72),
            excitation_gain: ParameterSmoother::new(sr, 15.0, 0.85),
            stereo_width: ParameterSmoother::new(sr, 15.0, 0.8),
            mix: ParameterSmoother::new(sr, 15.0, 0.45),
        };
        net.retune_strings();
        net
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Number of active sympathetic strings (`6..=12`).
    #[inline(always)]
    pub fn string_count(&self) -> usize {
        self.string_count
    }

    /// Tuned frequency of string `index` in Hz, or `None` if `index >= string_count()`.
    pub fn string_frequency_hz(&self, index: usize) -> Option<f32> {
        if index < self.string_count {
            Some(self.strings[index].freq_hz)
        } else {
            None
        }
    }

    /// Current resonant amplitude envelope of string `index` (`0.0` if out of range).
    pub fn string_energy(&self, index: usize) -> f32 {
        if index < self.string_count {
            self.strings[index].string_env
        } else {
            0.0
        }
    }

    /// Set the number of active strings (`6..=12`).
    pub fn set_string_count(&mut self, count: usize) {
        self.string_count = count.clamp(MIN_SYMPATHETIC_STRINGS, MAX_SYMPATHETIC_STRINGS);
        self.retune_strings();
    }

    /// Set the chord root frequency in Hz (`40.0..=2000.0`).
    pub fn set_root_hz(&mut self, root_hz: f32) {
        self.root_hz = sanitize(root_hz, 220.0, 40.0, (2_000.0_f32).min(self.sample_rate * 0.35));
        self.retune_strings();
    }

    /// Set the chord root from a MIDI note number (`28.0..=96.0`).
    pub fn set_root_midi(&mut self, midi: f32) {
        let safe_midi = sanitize(midi, 57.0, 28.0, 96.0);
        self.root_hz = 440.0 * 2.0_f32.powf((safe_midi - 69.0) / 12.0);
        self.retune_strings();
    }

    /// Select a chord voicing preset.
    pub fn set_chord(&mut self, voicing: ChordVoicing) {
        self.voicing = voicing;
        self.retune_strings();
    }

    /// Provide custom chord intervals in semitones relative to root and switch to [`ChordVoicing::Custom`].
    pub fn set_custom_intervals_semitones(&mut self, intervals: &[f32]) {
        self.voicing = ChordVoicing::Custom;
        for (i, slot) in self.custom_semitones.iter_mut().enumerate() {
            let val = if intervals.is_empty() {
                0.0
            } else {
                intervals[i % intervals.len()]
            };
            *slot = sanitize(val, 0.0, -24.0, 72.0);
        }
        self.retune_strings();
    }

    /// Set sympathetic decay time in seconds (`0.08..=12.0`).
    pub fn set_decay_seconds(&mut self, seconds: f32) {
        self.decay_seconds = sanitize(seconds, 1.8, 0.08, 12.0);
        self.retune_strings();
    }

    /// Set loop filter brightness (`0.0..=0.98`).
    pub fn set_brightness(&mut self, brightness: f32) {
        self.brightness
            .set_target(sanitize(brightness, 0.72, 0.0, 0.98));
    }

    /// Set frequency selectivity of sympathetic excitation (`0.0..=1.0`, default `0.78`).
    pub fn set_selectivity(&mut self, selectivity: f32) {
        self.selectivity = sanitize(selectivity, 0.78, 0.0, 1.0);
    }

    /// Set sympathetic excitation drive (`0.0..=2.5`).
    pub fn set_excitation_gain(&mut self, gain: f32) {
        self.excitation_gain
            .set_target(sanitize(gain, 0.85, 0.0, 2.5));
    }

    /// Set gentle alternating detune spread across strings in cents (`0.0..=30.0`).
    pub fn set_detune_cents(&mut self, cents: f32) {
        self.detune_cents = sanitize(cents, 4.0, 0.0, 30.0);
        self.retune_strings();
    }

    /// Set stereo pan spread across the string bank (`0.0..=1.0`).
    pub fn set_stereo_width(&mut self, width: f32) {
        self.stereo_width
            .set_target(sanitize(width, 0.8, 0.0, 1.0));
        self.retune_strings();
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.45, 0.0, 1.0));
    }

    /// Clear all string delay lines and detector state.
    pub fn reset(&mut self) {
        for s in &mut self.strings {
            s.reset();
        }
        self.broadband_env = 0.0;
        self.last_bridge_sum = 0.0;
    }

    fn retune_strings(&mut self) {
        let semis = if self.voicing == ChordVoicing::Custom {
            self.custom_semitones
        } else {
            self.voicing.semitones()
        };
        let count = self.string_count;
        let width = self.stereo_width.current_value();

        for i in 0..count {
            let detune_sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let detune = detune_sign * self.detune_cents * (i as f32 / count as f32);
            let total_semi = semis[i] + detune * 0.01;
            let freq = self.root_hz * 2.0_f32.powf(total_semi / 12.0);
            let norm_idx = if count > 1 {
                i as f32 / (count - 1) as f32
            } else {
                0.5
            };
            let pan = 0.5 + (norm_idx - 0.5) * width;
            self.strings[i].configure(freq, self.decay_seconds, self.sample_rate, pan);
        }
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let in_l = sanitize_sample(left);
        let in_r = sanitize_sample(right);
        let mono = 0.5 * (in_l + in_r);

        self.broadband_env = flush_denormal(
            self.env_coef * self.broadband_env + (1.0 - self.env_coef) * mono.abs(),
        );

        let brightness = self.brightness.process_sample();
        let exc_gain = self.excitation_gain.process_sample();
        let _width = self.stereo_width.process_sample();
        let mix = self.mix.process_sample();

        let count = self.string_count;
        let bridge_feed = self.last_bridge_sum * (0.008 / count as f32);

        let mut wet_l = 0.0f32;
        let mut wet_r = 0.0f32;
        let mut sum = 0.0f32;

        for s in self.strings.iter_mut().take(count) {
            let out = s.tick(
                mono,
                self.broadband_env,
                bridge_feed,
                brightness,
                self.selectivity,
                exc_gain,
                self.env_coef,
            );
            sum += out;
            wet_l += out * s.pan_l;
            wet_r += out * s.pan_r;
        }

        let norm = 1.0 / (count as f32).sqrt();
        wet_l *= norm;
        wet_r *= norm;
        self.last_bridge_sum = sum;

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

impl Processor for SympatheticStringNetwork {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let (l, r) = self.process_stereo(sample, sample);
        0.5 * (l + r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthesis::utils::rand_utils::Rng;
    use std::f32::consts::TAU;

    fn rms(slice: &[f32]) -> f32 {
        (slice.iter().map(|x| x * x).sum::<f32>() / slice.len().max(1) as f32).sqrt()
    }

    #[test]
    fn silence_and_dc_smoke() {
        let mut net = SympatheticStringNetwork::new(48_000.0);
        for _ in 0..2048 {
            let (l, r) = net.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }

        net.reset();
        net.set_mix(1.0);
        for _ in 0..4096 {
            let (l, r) = net.process_stereo(0.3, 0.3);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn matching_frequency_excites_tuned_string_over_dissonant_frequency() {
        let sr = 48_000.0;
        let mut net_match = SympatheticStringNetwork::new(sr);
        net_match.set_root_hz(220.0);
        net_match.set_chord(ChordVoicing::OpenFifths);
        net_match.set_detune_cents(0.0);
        net_match.set_selectivity(0.95);
        net_match.set_mix(1.0);

        let mut net_miss = net_match.clone();
        let mut out_match = Vec::new();
        let mut out_miss = Vec::new();

        for i in 0..8192 {
            // 220 Hz matches string 0; 246.94 Hz (B3) is between all open fifths
            let s_match = (TAU * 220.0 * i as f32 / sr).sin() * 0.5;
            let s_miss = (TAU * 246.94 * i as f32 / sr).sin() * 0.5;
            let (lm, rm) = net_match.process_stereo(s_match, s_match);
            let (lx, rx) = net_miss.process_stereo(s_miss, s_miss);
            if i >= 2048 {
                out_match.push(0.5 * (lm + rm));
                out_miss.push(0.5 * (lx + rx));
            }
        }

        assert!(
            rms(&out_match) > rms(&out_miss) * 1.5,
            "tuned frequency RMS ({}) should exceed non-chord frequency RMS ({})",
            rms(&out_match),
            rms(&out_miss)
        );
        assert!(
            net_match.string_energy(0) > net_miss.string_energy(0) * 2.0,
            "string 0 energy should respond strongly to matching 220 Hz"
        );
    }

    #[test]
    fn resonance_sustains_and_decays_after_input_stops() {
        let sr = 48_000.0;
        let mut net = SympatheticStringNetwork::new(sr);
        net.set_root_hz(220.0);
        net.set_decay_seconds(2.5);
        net.set_mix(1.0);

        for i in 0..4096 {
            let s = (TAU * 220.0 * i as f32 / sr).sin() * 0.6;
            net.process_stereo(s, s);
        }

        let mut early = Vec::new();
        let mut late = Vec::new();
        for i in 0..24_000 {
            let (l, r) = net.process_stereo(0.0, 0.0);
            let m = 0.5 * (l + r);
            if i < 4096 {
                early.push(m);
            } else if i >= 20_000 {
                late.push(m);
            }
        }

        assert!(rms(&early) > 1e-3, "expected audible sympathetic ring");
        assert!(rms(&late) < rms(&early), "ring should decay over time");
    }

    #[test]
    fn string_count_clamping_and_custom_intervals() {
        let mut net = SympatheticStringNetwork::new(48_000.0);
        net.set_string_count(2);
        assert_eq!(net.string_count(), MIN_SYMPATHETIC_STRINGS);

        net.set_string_count(64);
        assert_eq!(net.string_count(), MAX_SYMPATHETIC_STRINGS);

        net.set_root_hz(200.0);
        net.set_detune_cents(0.0);
        net.set_custom_intervals_semitones(&[0.0, 12.0]);
        assert!((net.string_frequency_hz(0).unwrap() - 200.0).abs() < 0.5);
        assert!((net.string_frequency_hz(1).unwrap() - 400.0).abs() < 0.5);
        assert!(net.string_frequency_hz(99).is_none());
    }

    #[test]
    fn extreme_parameters_and_nan_safety() {
        let mut net = SympatheticStringNetwork::new(f32::NAN);
        net.set_root_hz(f32::INFINITY);
        net.set_root_midi(-50.0);
        net.set_decay_seconds(1000.0);
        net.set_brightness(f32::NAN);
        net.set_selectivity(5.0);
        net.set_excitation_gain(100.0);
        net.set_detune_cents(f32::NEG_INFINITY);
        net.set_stereo_width(f32::NAN);
        net.set_mix(f32::NAN);

        for i in 0..4096 {
            let x = if i % 64 == 0 { f32::NAN } else { 6.0 };
            let (l, r) = net.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn randomized_robustness() {
        let sr = 44_100.0;
        let mut net = SympatheticStringNetwork::new(sr);
        let mut rng = Rng::new(0x5721_96AB_CDEF_0123);

        for i in 0..16_000 {
            if i % 512 == 0 {
                net.set_brightness(rng.next_f32_range(0.0, 0.98));
                net.set_excitation_gain(rng.next_f32_range(0.0, 2.5));
                net.set_mix(rng.next_f32_range(0.0, 1.0));
            }
            let l = rng.next_f32_range(-1.0, 1.0);
            let r = rng.next_f32_range(-1.0, 1.0);
            let (ol, or) = net.process_stereo(l, r);
            assert!(ol.is_finite() && or.is_finite());
            assert!(ol.abs() < 16.0 && or.abs() < 16.0);
        }
    }
}
