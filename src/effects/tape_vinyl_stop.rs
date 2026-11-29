//! Hermite-interpolated tape-stop and vinyl spin-down processor with configurable
//! braking/spin-up inertia curves and subtle motor wow & flutter.
//!
//! Continuously records incoming audio into a pre-allocated power-of-two circular
//! tape buffer. Triggering a stop decelerates the virtual platter/capstan speed from
//! `1.0` down to `0.0` along the selected [`InertiaCurve`], dropping pitch and slowing
//! time naturally before micro-fading to clean silence when stopped. Triggering start
//! spins the platter back up to `1.0x` and smoothly catches up to live input.

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::TAU;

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

/// Platter / capstan transport state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TransportState {
    /// Normal 1.0x playback (with optional motor wow/flutter).
    #[default]
    Running,
    /// Decelerating from 1.0x toward 0.0x.
    Stopping,
    /// Platter halted (`speed == 0.0`, silent output).
    Stopped,
    /// Accelerating from 0.0x back to 1.0x.
    Starting,
}

/// Braking and spin-up inertia curve shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InertiaCurve {
    /// Constant deceleration / acceleration.
    Linear,
    /// Fast initial drop with long low-speed tail (`(1 - t)^2`).
    Exponential,
    /// Heavy direct-drive vinyl platter inertia (`1 - t^2.2`).
    #[default]
    VinylPlatter,
    /// Magnetic tape capstan brake (`(1 - t)^1.5` stop, S-curve start).
    TapeBrake,
}

/// Real-time, zero-allocation tape-stop and vinyl spin-down processor.
#[derive(Debug, Clone)]
pub struct TapeVinylStop {
    sample_rate: f32,
    buffer: Vec<f32>,
    mask: usize,
    write_pos: usize,
    read_pos: f64,

    state: TransportState,
    curve: InertiaCurve,
    stop_time_ms: f32,
    start_time_ms: f32,
    progress: f32,
    current_speed: f32,

    wow_rate_hz: f32,
    wow_depth: f32,
    wow_phase: f32,
    flutter_rate_hz: f32,
    flutter_depth: f32,
    flutter_phase: f32,

    mix: ParameterSmoother,
}

impl Default for TapeVinylStop {
    fn default() -> Self {
        Self::new(48_000.0, 4.0)
    }
}

impl TapeVinylStop {
    const NOMINAL_LAG: f64 = 32.0;

    /// Create a new [`TapeVinylStop`] pre-allocating `max_buffer_seconds` (`0.25..=16.0` s).
    pub fn new(sample_rate: f32, max_buffer_seconds: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let secs = sanitize(max_buffer_seconds, 4.0, 0.25, 16.0);
        let cap = ((sr * secs).ceil() as usize + 128).next_power_of_two();
        let init_read = (cap as f64) - Self::NOMINAL_LAG;

        Self {
            sample_rate: sr,
            buffer: vec![0.0; cap],
            mask: cap - 1,
            write_pos: 0,
            read_pos: init_read,
            state: TransportState::Running,
            curve: InertiaCurve::VinylPlatter,
            stop_time_ms: 450.0,
            start_time_ms: 300.0,
            progress: 0.0,
            current_speed: 1.0,
            wow_rate_hz: 1.1,
            wow_depth: 0.002,
            wow_phase: 0.0,
            flutter_rate_hz: 7.8,
            flutter_depth: 0.0008,
            flutter_phase: 0.0,
            mix: ParameterSmoother::new(sr, 5.0, 1.0),
        }
    }

    /// Current transport state.
    #[inline(always)]
    pub fn state(&self) -> TransportState {
        self.state
    }

    /// Current playback speed (`0.0..=1.0`).
    #[inline(always)]
    pub fn current_speed(&self) -> f32 {
        self.current_speed
    }

    /// Set braking / spin-up inertia curve.
    pub fn set_inertia_curve(&mut self, curve: InertiaCurve) {
        self.curve = curve;
    }

    /// Set brake-to-stop duration in ms (`10.0..=4000.0`).
    pub fn set_stop_time_ms(&mut self, ms: f32) {
        self.stop_time_ms = sanitize(ms, 450.0, 10.0, 4000.0);
    }

    /// Set spin-up duration in ms (`10.0..=4000.0`).
    pub fn set_start_time_ms(&mut self, ms: f32) {
        self.start_time_ms = sanitize(ms, 300.0, 10.0, 4000.0);
    }

    /// Set motor wow rate in Hz (`0.1..=5.0`).
    pub fn set_wow_rate_hz(&mut self, hz: f32) {
        self.wow_rate_hz = sanitize(hz, 1.1, 0.1, 5.0);
    }

    /// Set motor wow depth (`0.0..=0.05`).
    pub fn set_wow_depth(&mut self, depth: f32) {
        self.wow_depth = sanitize(depth, 0.002, 0.0, 0.05);
    }

    /// Set motor flutter rate in Hz (`3.0..=25.0`).
    pub fn set_flutter_rate_hz(&mut self, hz: f32) {
        self.flutter_rate_hz = sanitize(hz, 7.8, 3.0, 25.0);
    }

    /// Set motor flutter depth (`0.0..=0.02`).
    pub fn set_flutter_depth(&mut self, depth: f32) {
        self.flutter_depth = sanitize(depth, 0.0008, 0.0, 0.02);
    }

    /// Set dry/wet mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Trigger tape/vinyl braking from current speed down to `0.0`.
    pub fn trigger_stop(&mut self) {
        if matches!(self.state, TransportState::Running | TransportState::Starting) {
            self.progress = (1.0 - self.current_speed).clamp(0.0, 1.0);
            self.state = TransportState::Stopping;
        }
    }

    /// Trigger spin-up from `0.0` (or current speed) back to `1.0`.
    pub fn trigger_start(&mut self) {
        if matches!(self.state, TransportState::Stopped | TransportState::Stopping) {
            self.progress = self.current_speed.clamp(0.0, 1.0);
            self.state = TransportState::Starting;
        }
    }

    /// Clear tape buffer and return to `Running` at `1.0x`.
    pub fn reset(&mut self) {
        self.buffer.fill(0.0);
        self.write_pos = 0;
        self.read_pos = (self.buffer.len() as f64) - Self::NOMINAL_LAG;
        self.state = TransportState::Running;
        self.progress = 0.0;
        self.current_speed = 1.0;
        self.wow_phase = 0.0;
        self.flutter_phase = 0.0;
        let target = self.mix.current_value();
        self.mix.reset(target);
    }

    #[inline(always)]
    fn eval_stop_speed(&self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self.curve {
            InertiaCurve::Linear => 1.0 - t,
            InertiaCurve::Exponential => (1.0 - t) * (1.0 - t),
            InertiaCurve::VinylPlatter => 1.0 - t.powf(2.2),
            InertiaCurve::TapeBrake => (1.0 - t).powf(1.5),
        }
    }

    #[inline(always)]
    fn eval_start_speed(&self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self.curve {
            InertiaCurve::Linear => t,
            InertiaCurve::Exponential => 1.0 - (1.0 - t) * (1.0 - t),
            InertiaCurve::VinylPlatter => 1.0 - (1.0 - t).powf(2.5),
            InertiaCurve::TapeBrake => t * t * (3.0 - 2.0 * t),
        }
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

    /// Process a single mono sample. Zero heap allocations.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let dry = sanitize_sample(input);

        // Write incoming audio into circular tape buffer
        self.buffer[self.write_pos] = dry;
        self.write_pos = (self.write_pos + 1) & self.mask;

        // Update transport speed curve
        match self.state {
            TransportState::Running => {
                self.current_speed = 1.0;
            }
            TransportState::Stopping => {
                let step = 1.0 / (self.stop_time_ms * 0.001 * self.sample_rate).max(1.0);
                self.progress = (self.progress + step).min(1.0);
                self.current_speed = self.eval_stop_speed(self.progress);
                if self.progress >= 1.0 {
                    self.current_speed = 0.0;
                    self.state = TransportState::Stopped;
                }
            }
            TransportState::Stopped => {
                self.current_speed = 0.0;
            }
            TransportState::Starting => {
                let step = 1.0 / (self.start_time_ms * 0.001 * self.sample_rate).max(1.0);
                self.progress = (self.progress + step).min(1.0);
                self.current_speed = self.eval_start_speed(self.progress);
                if self.progress >= 1.0 {
                    self.current_speed = 1.0;
                    self.state = TransportState::Running;
                }
            }
        }

        // Motor wow & flutter scaled by active speed
        self.wow_phase += self.wow_rate_hz / self.sample_rate;
        if self.wow_phase >= 1.0 {
            self.wow_phase -= 1.0;
        }
        self.flutter_phase += self.flutter_rate_hz / self.sample_rate;
        if self.flutter_phase >= 1.0 {
            self.flutter_phase -= 1.0;
        }

        let wf = self.wow_depth * (TAU * self.wow_phase).sin()
            + self.flutter_depth * (TAU * self.flutter_phase).sin();
        let eff_speed = (self.current_speed * (1.0 + wf)).max(0.0) as f64;

        let len = self.buffer.len() as f64;
        if matches!(self.state, TransportState::Running) {
            // Gently keep read_pos near write_pos - NOMINAL_LAG so wow/flutter never crosses write_pos
            let target_read = (self.write_pos as f64 + len - Self::NOMINAL_LAG) % len;
            let mut diff = target_read - self.read_pos;
            if diff > len * 0.5 {
                diff -= len;
            } else if diff < -len * 0.5 {
                diff += len;
            }
            self.read_pos = (self.read_pos + eff_speed + diff * 0.002 + len) % len;
        } else {
            self.read_pos = (self.read_pos + eff_speed + len) % len;
        }

        // Micro-fade to clean silence as speed reaches 0
        let amp = if self.current_speed < 0.02 {
            (self.current_speed / 0.02).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let wet = self.read_hermite(self.read_pos) * amp;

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

impl Processor for TapeVinylStop {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        TapeVinylStop::process_sample(self, sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_produces_silence() {
        let mut tape = TapeVinylStop::new(48_000.0, 2.0);
        for _ in 0..1024 {
            assert_eq!(tape.process_sample(0.0), 0.0);
        }
    }

    #[test]
    fn stop_and_start_transitions_monotonically_and_halts_silently() {
        let mut tape = TapeVinylStop::new(48_000.0, 2.0);
        tape.set_stop_time_ms(50.0);
        tape.set_start_time_ms(50.0);
        tape.set_wow_depth(0.0);
        tape.set_flutter_depth(0.0);
        tape.set_mix(1.0);

        for _ in 0..256 {
            tape.process_sample(0.5);
        }
        tape.trigger_stop();
        assert_eq!(tape.state(), TransportState::Stopping);

        let mut prev_speed = 1.0;
        for _ in 0..3000 {
            tape.process_sample(0.5);
            let s = tape.current_speed();
            assert!(s <= prev_speed + 1e-6, "speed increased during stop");
            prev_speed = s;
        }
        assert_eq!(tape.state(), TransportState::Stopped);
        assert_eq!(tape.current_speed(), 0.0);
        assert_eq!(tape.process_sample(0.5), 0.0);

        tape.trigger_start();
        assert_eq!(tape.state(), TransportState::Starting);
        let mut prev_start = 0.0;
        for _ in 0..3000 {
            tape.process_sample(0.5);
            let s = tape.current_speed();
            assert!(s + 1e-6 >= prev_start, "speed decreased during start");
            prev_start = s;
        }
        assert_eq!(tape.state(), TransportState::Running);
        assert!((tape.current_speed() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn braking_drops_pitch_of_sine_wave() {
        let sr = 48_000.0;
        let mut tape = TapeVinylStop::new(sr, 2.0);
        tape.set_stop_time_ms(200.0);
        tape.set_wow_depth(0.0);
        tape.set_flutter_depth(0.0);

        let mut phase = 0.0f32;
        for _ in 0..1024 {
            let x = (TAU * 1000.0 * phase / sr).sin();
            tape.process_sample(x);
            phase += 1.0;
        }

        tape.trigger_stop();
        let mut early = Vec::with_capacity(2000);
        let mut late = Vec::with_capacity(2000);
        for i in 0..4000 {
            let x = (TAU * 1000.0 * phase / sr).sin();
            let y = tape.process_sample(x);
            phase += 1.0;
            if i < 2000 {
                early.push(y);
            } else {
                late.push(y);
            }
        }
        let zcr = |buf: &[f32]| -> usize {
            buf.windows(2).filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0)).count()
        };
        assert!(zcr(&late) < zcr(&early), "expected pitch drop during braking");
    }

    #[test]
    fn all_inertia_curves_remain_bounded() {
        for curve in [
            InertiaCurve::Linear,
            InertiaCurve::Exponential,
            InertiaCurve::VinylPlatter,
            InertiaCurve::TapeBrake,
        ] {
            let mut tape = TapeVinylStop::new(48_000.0, 1.0);
            tape.set_inertia_curve(curve);
            tape.set_stop_time_ms(20.0);
            tape.trigger_stop();
            for i in 0..1500 {
                let y = tape.process_sample((i as f32 * 0.1).sin());
                assert!(y.is_finite() && y.abs() <= 1.5);
            }
            assert_eq!(tape.state(), TransportState::Stopped);
        }
    }

    #[test]
    fn extreme_and_non_finite_inputs_stay_finite() {
        let mut tape = TapeVinylStop::new(f32::NAN, f32::INFINITY);
        tape.set_stop_time_ms(f32::NAN);
        tape.set_start_time_ms(f32::NEG_INFINITY);
        tape.set_wow_rate_hz(f32::NAN);
        tape.set_wow_depth(f32::INFINITY);
        tape.set_flutter_rate_hz(f32::NAN);
        tape.set_flutter_depth(f32::INFINITY);
        tape.set_mix(f32::NAN);

        for x in [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0] {
            let y = tape.process_sample(x);
            assert!(y.is_finite());
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut tape = TapeVinylStop::new(48_000.0, 0.5);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            if i == 1024 {
                tape.trigger_stop();
            } else if i == 2048 {
                tape.trigger_start();
            }
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            assert!(tape.process_sample(x).is_finite());
        }
    }
}
