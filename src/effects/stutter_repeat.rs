//! Pre-allocated stutter / buffer-repeat engine with beat-synced or sample-accurate
//! slice lengths, probabilistic retriggering, per-repeat decay, and click-free
//! crossfaded loop boundaries.
//!
//! While idle, incoming audio continuously streams into a circular capture ring buffer.
//! Triggering a stutter freezes the capture buffer on the most recent slice and repeats it
//! with raised-cosine boundary crossfading, optional exponential decay per repeat, and
//! deterministic PRNG grid retriggering.

use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::PI;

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

#[derive(Debug, Clone, Copy)]
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0xA5A5_5A5A_1234_5678 } else { seed },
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
}

/// Real-time, zero-allocation stutter and buffer-repeat processor.
#[derive(Debug, Clone)]
pub struct StutterRepeatEngine {
    sample_rate: f32,
    capture_buf: Vec<f32>,
    cap_len: usize,
    max_slice_samples: usize,
    max_xfade_samples: usize,

    write_pos: usize,
    slice_len: usize,
    xfade_len: usize,
    tempo_bpm: f32,
    beat_division: f32,

    trigger_probability: f32,
    retrigger_decay: f32,
    max_repeats: usize,

    stuttering: bool,
    freeze_start: usize,
    read_offset: usize,
    repeat_count: usize,
    current_repeat_gain: f32,
    gate_env: f32,
    gate_step: f32,
    grid_counter: usize,

    seed: u64,
    rng: DeterministicRng,
    mix: ParameterSmoother,
}

impl Default for StutterRepeatEngine {
    fn default() -> Self {
        Self::new(48_000.0, 2.0)
    }
}

impl StutterRepeatEngine {
    /// Create a new [`StutterRepeatEngine`] pre-allocating `max_buffer_seconds` (`0.05..=10.0` s).
    pub fn new(sample_rate: f32, max_buffer_seconds: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let secs = sanitize(max_buffer_seconds, 2.0, 0.05, 10.0);
        let max_slice_samples = ((sr * secs).round() as usize).max(64);
        let max_xfade_samples = ((sr * 0.05).round() as usize).clamp(16, max_slice_samples / 2);
        let cap_len = max_slice_samples + max_xfade_samples + 16;
        let seed = 0x5707_7E21_BEEF_F00Du64;

        let mut engine = Self {
            sample_rate: sr,
            capture_buf: vec![0.0; cap_len],
            cap_len,
            max_slice_samples,
            max_xfade_samples,
            write_pos: 0,
            slice_len: (sr * 0.125).round() as usize,
            xfade_len: (sr * 0.004).round() as usize,
            tempo_bpm: 120.0,
            beat_division: 0.25,
            trigger_probability: 0.0,
            retrigger_decay: 0.9,
            max_repeats: 8,
            stuttering: false,
            freeze_start: 0,
            read_offset: 0,
            repeat_count: 0,
            current_repeat_gain: 1.0,
            gate_env: 0.0,
            gate_step: 1.0 / (sr * 0.005).max(1.0),
            grid_counter: 0,
            seed,
            rng: DeterministicRng::new(seed),
            mix: ParameterSmoother::new(sr, 5.0, 1.0),
        };
        engine.set_slice_samples(engine.slice_len);
        engine.set_crossfade_ms(4.0);
        engine
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Whether the engine is currently repeating a frozen slice.
    #[inline(always)]
    pub fn is_stuttering(&self) -> bool {
        self.stuttering
    }

    /// Current repeat index (`0` on first repeat).
    #[inline(always)]
    pub fn current_repeat(&self) -> usize {
        self.repeat_count
    }

    /// Configured slice length in samples.
    #[inline(always)]
    pub fn slice_samples(&self) -> usize {
        self.slice_len
    }

    /// Set slice length directly in samples (`16..=max_slice_samples`).
    pub fn set_slice_samples(&mut self, samples: usize) {
        self.slice_len = samples.clamp(16, self.max_slice_samples);
        self.xfade_len = self.xfade_len.min(self.slice_len / 2).min(self.max_xfade_samples);
        if self.read_offset >= self.slice_len {
            self.read_offset %= self.slice_len;
        }
    }

    /// Set tempo in BPM (`20.0..=300.0`) and recompute the beat-synced slice length.
    pub fn set_tempo_bpm(&mut self, bpm: f32) {
        self.tempo_bpm = sanitize(bpm, 120.0, 20.0, 300.0);
        self.update_beat_slice();
    }

    /// Set beat division (`0.03125..=16.0`, e.g. `0.25` = 16th note) and recompute slice length.
    pub fn set_beat_division(&mut self, beats: f32) {
        self.beat_division = sanitize(beats, 0.25, 0.03125, 16.0);
        self.update_beat_slice();
    }

    fn update_beat_slice(&mut self) {
        let samples = ((60.0 / self.tempo_bpm) * self.beat_division * self.sample_rate).round() as usize;
        self.set_slice_samples(samples);
    }

    /// Set boundary crossfade time in ms (`0.0..=50.0`), clamped to `<= slice_len / 2`.
    pub fn set_crossfade_ms(&mut self, ms: f32) {
        let clamped_ms = sanitize(ms, 4.0, 0.0, 50.0);
        let samples = (clamped_ms * 0.001 * self.sample_rate).round() as usize;
        self.xfade_len = samples.min(self.slice_len / 2).min(self.max_xfade_samples);
    }

    /// Set automatic probabilistic grid retrigger probability (`0.0..=1.0`).
    pub fn set_trigger_probability(&mut self, prob: f32) {
        self.trigger_probability = sanitize(prob, 0.0, 0.0, 1.0);
    }

    /// Set amplitude decay multiplier per repeat (`0.0..=1.0`).
    pub fn set_retrigger_decay(&mut self, decay: f32) {
        self.retrigger_decay = sanitize(decay, 0.9, 0.0, 1.0);
    }

    /// Set maximum repeats for probabilistic auto-stutter (`1..=128`).
    pub fn set_max_repeats(&mut self, max_repeats: usize) {
        self.max_repeats = max_repeats.clamp(1, 128);
    }

    /// Set dry/wet mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Set deterministic PRNG seed for probabilistic triggering.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
        self.rng = DeterministicRng::new(seed);
    }

    /// Manually trigger a stutter freeze on the most recently captured slice.
    pub fn trigger(&mut self) {
        self.stuttering = true;
        self.freeze_start = (self.write_pos + self.cap_len - self.slice_len) % self.cap_len;
        self.read_offset = 0;
        self.repeat_count = 0;
        self.current_repeat_gain = 1.0;
    }

    /// Release manual or automatic stutter and return to live passthrough.
    pub fn release(&mut self) {
        self.stuttering = false;
        self.repeat_count = 0;
        self.current_repeat_gain = 1.0;
    }

    /// Clear capture buffer and reset stutter state.
    pub fn reset(&mut self) {
        self.capture_buf.fill(0.0);
        self.write_pos = 0;
        self.stuttering = false;
        self.freeze_start = 0;
        self.read_offset = 0;
        self.repeat_count = 0;
        self.current_repeat_gain = 1.0;
        self.gate_env = 0.0;
        self.grid_counter = 0;
        self.rng = DeterministicRng::new(self.seed);
        let target = self.mix.current_value();
        self.mix.reset(target);
    }

    #[inline(always)]
    fn read_stutter_sample(&self) -> f32 {
        let idx = (self.freeze_start + self.read_offset) % self.cap_len;
        let main = self.capture_buf[idx];

        let xfade = self.xfade_len.min(self.slice_len / 2);
        if xfade > 0 && self.read_offset >= self.slice_len - xfade {
            let pos_in_xfade = (self.read_offset - (self.slice_len - xfade)).min(xfade - 1);
            // Raised-cosine blend: t from 0..1 across xfade samples
            let t = (pos_in_xfade as f32 + 0.5) / xfade as f32;
            let w_pre = 0.5 * (1.0 - (PI * t).cos());
            let w_main = 1.0 - w_pre;

            // Pre-head samples immediately preceding freeze_start
            let pre_offset = xfade - pos_in_xfade;
            let pre_idx = (self.freeze_start + self.cap_len - pre_offset) % self.cap_len;
            let pre = self.capture_buf[pre_idx];
            (main * w_main + pre * w_pre) * self.current_repeat_gain
        } else {
            main * self.current_repeat_gain
        }
    }

    /// Process one mono sample. Zero heap allocations.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let dry = sanitize_sample(input);

        // Always advance grid counter for probabilistic auto-triggering when idle
        if !self.stuttering {
            self.capture_buf[self.write_pos] = dry;
            self.write_pos = (self.write_pos + 1) % self.cap_len;

            self.grid_counter += 1;
            if self.grid_counter >= self.slice_len {
                self.grid_counter = 0;
                if self.trigger_probability > 0.0 && self.rng.next_unit() < self.trigger_probability {
                    self.trigger();
                }
            }
        }

        let stutter_out = if self.stuttering {
            let s = self.read_stutter_sample();
            self.read_offset += 1;
            if self.read_offset >= self.slice_len {
                self.read_offset = 0;
                self.repeat_count += 1;
                self.current_repeat_gain =
                    flush_denormal(self.current_repeat_gain * self.retrigger_decay);
                if self.trigger_probability > 0.0 && self.repeat_count >= self.max_repeats {
                    self.stuttering = false;
                }
            }
            self.gate_env = (self.gate_env + self.gate_step).min(1.0);
            s
        } else {
            self.gate_env = (self.gate_env - self.gate_step).max(0.0);
            dry
        };

        let wet = dry + self.gate_env * (stutter_out - dry);
        let mix = self.mix.process_sample();
        dry + mix * (wet - dry)
    }

    /// Process a mono block in place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }
}

impl Processor for StutterRepeatEngine {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        StutterRepeatEngine::process_sample(self, sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_and_dc_unity_across_loop_boundary() {
        let mut eng = StutterRepeatEngine::new(48_000.0, 1.0);
        eng.set_slice_samples(128);
        eng.set_crossfade_ms(2.0);
        eng.set_retrigger_decay(1.0);

        for _ in 0..256 {
            assert_eq!(eng.process_sample(0.0), 0.0);
        }

        eng.reset();
        for _ in 0..256 {
            let y = eng.process_sample(0.75);
            assert!((y - 0.75).abs() < 1e-5);
        }
        eng.trigger();
        for _ in 0..1024 {
            let y = eng.process_sample(0.75);
            assert!((y - 0.75).abs() < 1e-4, "DC drifted across boundary: {y}");
        }
    }

    #[test]
    fn manual_trigger_repeats_impulse_at_exact_slice_period_with_decay() {
        let mut eng = StutterRepeatEngine::new(48_000.0, 1.0);
        eng.set_slice_samples(100);
        eng.set_crossfade_ms(0.0);
        eng.set_retrigger_decay(0.5);

        // Feed 100 samples with an impulse at offset 20
        for i in 0..100 {
            let x = if i == 20 { 1.0 } else { 0.0 };
            eng.process_sample(x);
        }
        eng.trigger();

        // Warm gate envelope (0.005s = 240 samples, so check repeats 3 and 4)
        let mut out = Vec::with_capacity(500);
        for _ in 0..500 {
            out.push(eng.process_sample(0.0));
        }

        // Repeat 3 is at 3*100 + 20 = 320, Repeat 4 is at 420
        let p3 = out[320];
        let p4 = out[420];
        assert!(p3 > 0.1, "expected impulse on repeat 3, got {p3}");
        assert!((p4 / p3 - 0.5).abs() < 0.05, "expected 0.5x decay, got p3={p3}, p4={p4}");
    }

    #[test]
    fn trigger_probability_zero_never_auto_triggers_and_one_auto_triggers() {
        let mut never = StutterRepeatEngine::new(48_000.0, 1.0);
        never.set_slice_samples(64);
        never.set_trigger_probability(0.0);
        for _ in 0..512 {
            never.process_sample(0.2);
            assert!(!never.is_stuttering());
        }

        let mut always = StutterRepeatEngine::new(48_000.0, 1.0);
        always.set_slice_samples(64);
        always.set_trigger_probability(1.0);
        let mut triggered = false;
        for _ in 0..128 {
            always.process_sample(0.2);
            if always.is_stuttering() {
                triggered = true;
                break;
            }
        }
        assert!(triggered, "probability 1.0 should auto-trigger on grid boundary");
    }

    #[test]
    fn extreme_and_non_finite_inputs_stay_finite() {
        let mut eng = StutterRepeatEngine::new(f32::NAN, f32::INFINITY);
        eng.set_tempo_bpm(f32::NAN);
        eng.set_beat_division(f32::NEG_INFINITY);
        eng.set_crossfade_ms(f32::NAN);
        eng.set_trigger_probability(f32::INFINITY);
        eng.set_retrigger_decay(f32::NAN);
        eng.set_mix(f32::NAN);

        for x in [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0] {
            let y = eng.process_sample(x);
            assert!(y.is_finite(), "non-finite output for {x}");
        }
    }

    #[test]
    fn randomized_stress_test_remains_bounded() {
        let mut eng = StutterRepeatEngine::new(44_100.0, 1.0);
        let mut rng = DeterministicRng::new(0xCAFE_1234_5678_9ABC);
        for i in 0..8_000 {
            if i % 300 == 0 {
                eng.set_slice_samples(16 + (rng.next_u64() as usize % 2048));
                eng.set_crossfade_ms(rng.next_unit() * 20.0);
                eng.set_retrigger_decay(rng.next_unit());
                eng.set_trigger_probability(rng.next_unit() * 0.5);
                if rng.next_unit() > 0.7 {
                    eng.trigger();
                } else if rng.next_unit() > 0.8 {
                    eng.release();
                }
            }
            let x = rng.next_unit() * 2.0 - 1.0;
            let y = eng.process_sample(x);
            assert!(y.is_finite() && y.abs() <= 2.0, "out of bounds: {y}");
        }
    }
}
