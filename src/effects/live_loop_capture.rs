//! Pre-allocated multi-layer live loop capture & overdub engine with click-free
//! crossfaded boundaries, feedback overdubbing, half/double speed, and reverse playback.
//!
//! All layer memory is pre-allocated once as a single flat buffer (`max_layers * max_loop_samples`)
//! in [`LiveLoopLooper::new`], ensuring zero heap allocations during recording, overdubbing,
//! undo/redo, and playback.

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::PI;

/// Maximum number of overdub layers supported by [`LiveLoopLooper`].
pub const MAX_LOOP_LAYERS: usize = 8;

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

/// Transport state of [`LiveLoopLooper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LooperState {
    /// No loop recorded yet.
    #[default]
    Empty,
    /// Recording the base loop length.
    Recording,
    /// Playing back recorded layers.
    Playing,
    /// Playing back while overdubbing onto the active layer with feedback.
    Overdubbing,
    /// Transport stopped (loop retained in memory).
    Stopped,
}

/// Playback speed multiplier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoopSpeed {
    /// Half-speed playback (`0.5x`, -1 octave).
    Half,
    /// Normal 1:1 playback (`1.0x`).
    #[default]
    Normal,
    /// Double-speed playback (`2.0x`, +1 octave).
    Double,
}

impl LoopSpeed {
    #[inline(always)]
    fn rate(self) -> f64 {
        match self {
            LoopSpeed::Half => 0.5,
            LoopSpeed::Normal => 1.0,
            LoopSpeed::Double => 2.0,
        }
    }
}

/// Real-time, zero-allocation multi-layer live audio looper.
#[derive(Debug, Clone)]
pub struct LiveLoopLooper {
    sample_rate: f32,
    layers: Vec<f32>,
    max_layers: usize,
    max_loop_samples: usize,

    state: LooperState,
    loop_len: usize,
    active_layers: usize,
    max_recorded_layers: usize,
    playhead: f64,

    speed: LoopSpeed,
    reverse: bool,
    overdub_feedback: f32,
    crossfade_samples: usize,

    loop_level: ParameterSmoother,
    input_monitor: ParameterSmoother,
}

impl Default for LiveLoopLooper {
    fn default() -> Self {
        Self::new(48_000.0, 8.0)
    }
}

impl LiveLoopLooper {
    /// Create a new [`LiveLoopLooper`] with 4 pre-allocated layers and `max_loop_seconds` capacity.
    pub fn new(sample_rate: f32, max_loop_seconds: f32) -> Self {
        Self::with_layers(sample_rate, max_loop_seconds, 4)
    }

    /// Create a new [`LiveLoopLooper`] with explicit `max_layers` (`1..=MAX_LOOP_LAYERS`).
    pub fn with_layers(sample_rate: f32, max_loop_seconds: f32, max_layers: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let secs = sanitize(max_loop_seconds, 8.0, 0.1, 60.0);
        let layers_count = max_layers.clamp(1, MAX_LOOP_LAYERS);
        let max_loop_samples = ((sr * secs).round() as usize).max(64);

        let mut looper = Self {
            sample_rate: sr,
            layers: vec![0.0; layers_count * max_loop_samples],
            max_layers: layers_count,
            max_loop_samples,
            state: LooperState::Empty,
            loop_len: 0,
            active_layers: 0,
            max_recorded_layers: 0,
            playhead: 0.0,
            speed: LoopSpeed::Normal,
            reverse: false,
            overdub_feedback: 0.95,
            crossfade_samples: 0,
            loop_level: ParameterSmoother::new(sr, 5.0, 1.0),
            input_monitor: ParameterSmoother::new(sr, 5.0, 1.0),
        };
        looper.set_crossfade_ms(5.0);
        looper
    }

    /// Current transport state.
    #[inline(always)]
    pub fn state(&self) -> LooperState {
        self.state
    }

    /// Recorded loop length in samples (`0` when empty).
    #[inline(always)]
    pub fn loop_length_samples(&self) -> usize {
        self.loop_len
    }

    /// Number of currently active (audible) layers.
    #[inline(always)]
    pub fn active_layers(&self) -> usize {
        self.active_layers
    }

    /// Set playback speed (`Half`, `Normal`, `Double`).
    pub fn set_speed(&mut self, speed: LoopSpeed) {
        self.speed = speed;
    }

    /// Enable or disable reverse playback.
    pub fn set_reverse(&mut self, reverse: bool) {
        self.reverse = reverse;
    }

    /// Set feedback retention factor (`0.0..=1.0`) when overdubbing over existing material.
    pub fn set_overdub_feedback(&mut self, feedback: f32) {
        self.overdub_feedback = sanitize(feedback, 0.95, 0.0, 1.0);
    }

    /// Set loop boundary crossfade time in ms (`0.0..=50.0`).
    pub fn set_crossfade_ms(&mut self, ms: f32) {
        let clamped = sanitize(ms, 5.0, 0.0, 50.0);
        self.crossfade_samples = (clamped * 0.001 * self.sample_rate).round() as usize;
    }

    /// Set loop playback output level (`0.0..=2.0`).
    pub fn set_loop_level(&mut self, level: f32) {
        self.loop_level.set_target(sanitize(level, 1.0, 0.0, 2.0));
    }

    /// Set live input monitor level (`0.0..=2.0`).
    pub fn set_input_monitor(&mut self, level: f32) {
        self.input_monitor.set_target(sanitize(level, 1.0, 0.0, 2.0));
    }

    /// Clear all layers and reset to `Empty`.
    pub fn clear(&mut self) {
        self.layers.fill(0.0);
        self.state = LooperState::Empty;
        self.loop_len = 0;
        self.active_layers = 0;
        self.max_recorded_layers = 0;
        self.playhead = 0.0;
    }

    /// Reset transport and clear all layers.
    pub fn reset(&mut self) {
        self.clear();
        let ll = self.loop_level.current_value();
        let im = self.input_monitor.current_value();
        self.loop_level.reset(ll);
        self.input_monitor.reset(im);
    }

    /// Begin recording the base loop on layer 0.
    pub fn start_recording(&mut self) {
        self.clear();
        self.state = LooperState::Recording;
        self.active_layers = 1;
        self.max_recorded_layers = 1;
        self.loop_len = 0;
        self.playhead = 0.0;
    }

    /// Finish recording and transition to `Playing` (or `Empty` if < 4 samples recorded).
    pub fn stop_recording(&mut self) {
        if self.state == LooperState::Recording {
            if self.loop_len < 4 {
                self.clear();
            } else {
                self.state = LooperState::Playing;
                self.playhead = 0.0;
            }
        }
    }

    /// Begin overdubbing onto the next available layer (or top layer if full).
    pub fn start_overdub(&mut self) {
        if self.loop_len < 4 {
            return;
        }
        if self.active_layers < self.max_layers {
            let new_layer = self.active_layers;
            let base = new_layer * self.max_loop_samples;
            self.layers[base..base + self.loop_len].fill(0.0);
            self.active_layers += 1;
            self.max_recorded_layers = self.active_layers;
        }
        self.state = LooperState::Overdubbing;
    }

    /// Stop overdubbing and continue playing.
    pub fn stop_overdub(&mut self) {
        if self.state == LooperState::Overdubbing {
            self.state = LooperState::Playing;
        }
    }

    /// Resume playback from stopped state (if a loop exists).
    pub fn play(&mut self) {
        if self.loop_len >= 4 {
            self.state = LooperState::Playing;
        }
    }

    /// Stop playback without clearing recorded layers.
    pub fn stop(&mut self) {
        if self.loop_len >= 4 {
            self.state = LooperState::Stopped;
        }
    }

    /// Undo the most recent overdub layer (`false` if at base layer).
    pub fn undo_layer(&mut self) -> bool {
        if self.active_layers > 1 {
            self.active_layers -= 1;
            if self.state == LooperState::Overdubbing {
                self.state = LooperState::Playing;
            }
            true
        } else {
            false
        }
    }

    /// Redo a previously undone layer.
    pub fn redo_layer(&mut self) -> bool {
        if self.active_layers < self.max_recorded_layers {
            self.active_layers += 1;
            true
        } else {
            false
        }
    }

    #[inline(always)]
    fn read_layer_hermite(&self, layer_base: usize, pos: f64) -> f32 {
        let len = self.loop_len;
        let i1 = (pos.floor() as isize).rem_euclid(len as isize) as usize;
        let frac = (pos - pos.floor()) as f32;
        let i0 = if i1 == 0 { len - 1 } else { i1 - 1 };
        let i2 = if i1 + 1 >= len { 0 } else { i1 + 1 };
        let i3 = if i2 + 1 >= len { 0 } else { i2 + 1 };

        HermiteInterpolator::interpolate(
            self.layers[layer_base + i0],
            self.layers[layer_base + i1],
            self.layers[layer_base + i2],
            self.layers[layer_base + i3],
            frac,
        )
    }

    #[inline(always)]
    fn read_all_layers(&self, pos: f64) -> f32 {
        let mut sum = 0.0f32;
        for layer in 0..self.active_layers {
            let base = layer * self.max_loop_samples;
            sum += self.read_layer_hermite(base, pos);
        }

        let xfade = self.crossfade_samples.min(self.loop_len / 4);
        if xfade > 1 && pos >= (self.loop_len - xfade) as f64 {
            let into = pos - (self.loop_len - xfade) as f64;
            let t = (into / xfade as f64).clamp(0.0, 1.0) as f32;
            let w_head = 0.5 * (1.0 - (PI * t).cos());
            let w_tail = 1.0 - w_head;
            let head_pos = (pos - (self.loop_len - xfade) as f64).clamp(0.0, (self.loop_len - 1) as f64);
            let mut head_sum = 0.0f32;
            for layer in 0..self.active_layers {
                let base = layer * self.max_loop_samples;
                head_sum += self.read_layer_hermite(base, head_pos);
            }
            sum * w_tail + head_sum * w_head
        } else {
            sum
        }
    }

    /// Process a single mono sample. Zero heap allocations.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let dry = sanitize_sample(input);
        let mon_gain = self.input_monitor.process_sample();
        let loop_gain = self.loop_level.process_sample();

        let loop_out = match self.state {
            LooperState::Empty | LooperState::Stopped => 0.0,
            LooperState::Recording => {
                if self.loop_len < self.max_loop_samples {
                    self.layers[self.loop_len] = dry;
                    self.loop_len += 1;
                }
                if self.loop_len >= self.max_loop_samples {
                    self.state = LooperState::Playing;
                    self.playhead = 0.0;
                }
                0.0
            }
            LooperState::Playing | LooperState::Overdubbing => {
                if self.loop_len < 4 {
                    0.0
                } else {
                    let out = self.read_all_layers(self.playhead);

                    if self.state == LooperState::Overdubbing && self.active_layers > 0 {
                        let target_layer = self.active_layers - 1;
                        let write_idx = (self.playhead.round() as usize) % self.loop_len;
                        let idx = target_layer * self.max_loop_samples + write_idx;
                        let updated = flush_denormal(
                            self.layers[idx] * self.overdub_feedback + dry,
                        );
                        self.layers[idx] = updated.max(-4.0).min(4.0);
                    }

                    let step = if self.reverse {
                        -self.speed.rate()
                    } else {
                        self.speed.rate()
                    };
                    let len_f = self.loop_len as f64;
                    self.playhead = (self.playhead + step).rem_euclid(len_f);
                    out
                }
            }
        };

        dry * mon_gain + loop_out * loop_gain
    }

    /// Process a mono block in place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }
}

impl Processor for LiveLoopLooper {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        LiveLoopLooper::process_sample(self, sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn silence_and_dc_unity_across_loop_boundary() {
        let mut looper = LiveLoopLooper::new(48_000.0, 1.0);
        for _ in 0..512 {
            assert_eq!(looper.process_sample(0.0), 0.0);
        }

        looper.set_input_monitor(0.0);
        looper.start_recording();
        for _ in 0..256 {
            looper.process_sample(0.5);
        }
        looper.stop_recording();

        for _ in 0..1024 {
            let y = looper.process_sample(0.0);
            assert!((y - 0.5).abs() < 1e-4, "DC drifted at boundary: {y}");
        }
    }

    #[test]
    fn multi_layer_overdub_undo_and_redo_work_without_allocating() {
        let mut looper = LiveLoopLooper::new(48_000.0, 1.0);
        looper.set_input_monitor(0.0);
        looper.set_crossfade_ms(0.0);

        looper.start_recording();
        for _ in 0..100 {
            looper.process_sample(0.25);
        }
        looper.stop_recording();
        assert_eq!(looper.active_layers(), 1);

        looper.start_overdub();
        assert_eq!(looper.active_layers(), 2);
        for _ in 0..100 {
            looper.process_sample(0.5);
        }
        looper.stop_overdub();

        let combined = looper.process_sample(0.0);
        assert!((combined - 0.75).abs() < 1e-3, "expected ~0.75, got {combined}");

        assert!(looper.undo_layer());
        assert_eq!(looper.active_layers(), 1);
        let undone = looper.process_sample(0.0);
        assert!((undone - 0.25).abs() < 1e-3, "expected ~0.25, got {undone}");

        assert!(looper.redo_layer());
        assert_eq!(looper.active_layers(), 2);
        let redone = looper.process_sample(0.0);
        assert!((redone - 0.75).abs() < 1e-3, "expected ~0.75, got {redone}");
    }

    #[test]
    fn half_and_double_speed_scale_playback_frequency() {
        let sr = 48_000.0;
        let mut looper = LiveLoopLooper::new(sr, 1.0);
        looper.set_input_monitor(0.0);
        looper.set_crossfade_ms(0.0);

        // Record 480 samples (10 ms) of 400 Hz sine (4 full cycles)
        looper.start_recording();
        for i in 0..480 {
            looper.process_sample((TAU * 400.0 * i as f32 / sr).sin());
        }
        looper.stop_recording();

        let zcr = |l: &mut LiveLoopLooper| -> usize {
            let mut prev = 0.0f32;
            let mut count = 0;
            for i in 0..960 {
                let y = l.process_sample(0.0);
                if i > 0 && (prev >= 0.0) != (y >= 0.0) {
                    count += 1;
                }
                prev = y;
            }
            count
        };

        looper.set_speed(LoopSpeed::Half);
        let z_half = zcr(&mut looper);
        looper.set_speed(LoopSpeed::Normal);
        let z_norm = zcr(&mut looper);
        looper.set_speed(LoopSpeed::Double);
        let z_dbl = zcr(&mut looper);

        assert!(z_half < z_norm && z_norm < z_dbl, "zcr {z_half} < {z_norm} < {z_dbl}");
    }

    #[test]
    fn reverse_mode_reverses_recorded_sequence() {
        let mut looper = LiveLoopLooper::new(48_000.0, 1.0);
        looper.set_input_monitor(0.0);
        looper.set_crossfade_ms(0.0);

        looper.start_recording();
        for i in 0..100 {
            looper.process_sample(i as f32 / 100.0);
        }
        looper.stop_recording();
        looper.set_reverse(true);

        // Step backwards from 0 -> 99 -> 98 -> 97...
        looper.process_sample(0.0);
        let a = looper.process_sample(0.0);
        let b = looper.process_sample(0.0);
        assert!(a > b, "reverse ramp should descend: {a} -> {b}");
    }

    #[test]
    fn extreme_and_non_finite_inputs_stay_finite() {
        let mut looper = LiveLoopLooper::new(f32::NAN, f32::INFINITY);
        looper.set_overdub_feedback(f32::NAN);
        looper.set_crossfade_ms(f32::INFINITY);
        looper.set_loop_level(f32::NAN);
        looper.set_input_monitor(f32::NEG_INFINITY);

        looper.start_recording();
        for x in [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0] {
            assert!(looper.process_sample(x).is_finite());
        }
        looper.stop_recording();
        looper.start_overdub();
        for x in [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0] {
            assert!(looper.process_sample(x).is_finite());
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut looper = LiveLoopLooper::new(48_000.0, 0.5);
        looper.start_recording();
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            if i == 1024 {
                looper.stop_recording();
                looper.start_overdub();
            }
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            assert!(looper.process_sample(x).is_finite());
        }
    }
}
