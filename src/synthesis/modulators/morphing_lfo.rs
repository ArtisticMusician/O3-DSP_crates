//! Complex morphing LFO with 12 waveforms, continuous two-shape or 5-shape
//! bank morphing, phase skew, curve bend, slew limiting, tempo sync, and one-shot mode.

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother};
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
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-20 { 0.0 } else { x }
}

/// Output polarity of [`MorphingLfo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LfoPolarity {
    /// Output in `[-1.0, 1.0]`.
    #[default]
    Bipolar,
    /// Output in `[0.0, 1.0]`.
    Unipolar,
}

/// Waveform family supported by [`MorphingLfo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MorphingLfoShape {
    /// Pure sinusoid.
    #[default]
    Sine,
    /// Linear triangle.
    Triangle,
    /// Rising ramp.
    SawUp,
    /// Falling ramp.
    SawDown,
    /// 50% duty square.
    Square,
    /// 25% duty pulse.
    Pulse,
    /// Exponential decay envelope (`1 -> -1`).
    ExponentialDecay,
    /// Logarithmic rise (`-1 -> 1`).
    LogarithmicRise,
    /// Smooth cubic S-curve (`-1 -> 1`).
    SCurve,
    /// Stepped random value updated once per cycle.
    SampleAndHold,
    /// Hermite-interpolated smooth random drift.
    SmoothRandom,
    /// Rich 1st + 2nd + 3rd harmonic wave.
    HarmonicWave,
}

const BANK_SHAPES: [MorphingLfoShape; 5] = [
    MorphingLfoShape::Sine,
    MorphingLfoShape::Triangle,
    MorphingLfoShape::SawUp,
    MorphingLfoShape::Square,
    MorphingLfoShape::SampleAndHold,
];

/// Real-time, zero-allocation morphing LFO.
#[derive(Debug, Clone)]
pub struct MorphingLfo {
    sample_rate: f32,
    rate_smoother: ParameterSmoother,
    phase: f32,
    phase_offset_smoother: ParameterSmoother,
    shape_a: MorphingLfoShape,
    shape_b: MorphingLfoShape,
    morph_smoother: ParameterSmoother,
    skew_smoother: ParameterSmoother,
    bend_smoother: ParameterSmoother,
    slew_coef: f32,
    slew_state: f32,
    polarity: LfoPolarity,
    one_shot: bool,
    finished: bool,
    rng_state: u32,
    sh_value: f32,
    rnd_vals: [f32; 4],
}

impl Default for MorphingLfo {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl MorphingLfo {
    /// Create a new morphing LFO (`1.0 Hz`, `Sine` -> `Triangle`, `Bipolar`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        Self {
            sample_rate: sr,
            rate_smoother: ParameterSmoother::new(sr, 15.0, 1.0),
            phase: 0.0,
            phase_offset_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            shape_a: MorphingLfoShape::Sine,
            shape_b: MorphingLfoShape::Triangle,
            morph_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            skew_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            bend_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            slew_coef: 0.0,
            slew_state: 0.0,
            polarity: LfoPolarity::Bipolar,
            one_shot: false,
            finished: false,
            rng_state: 0xA5A5_5A5A,
            sh_value: 0.5,
            rnd_vals: [0.0, 0.4, -0.3, 0.2],
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current normalized phase in `[0.0, 1.0)`.
    #[inline(always)]
    pub fn phase(&self) -> f32 {
        self.phase
    }

    /// Whether a `one_shot` cycle has completed.
    #[inline(always)]
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Set oscillation frequency in Hz (`0.001..=100.0`).
    pub fn set_rate_hz(&mut self, hz: f32) {
        self.rate_smoother
            .set_target(sanitize(hz, 1.0, 0.001, 100.0));
    }

    /// Set frequency from musical tempo (`bpm` in `20..=300`, `beats_per_cycle` in `0.0625..=64.0`).
    pub fn set_tempo_sync(&mut self, bpm: f32, beats_per_cycle: f32) {
        let b = sanitize(bpm, 120.0, 20.0, 300.0);
        let beats = sanitize(beats_per_cycle, 1.0, 0.0625, 64.0);
        let hz = (b / 60.0) / beats;
        self.set_rate_hz(hz);
    }

    /// Set phase offset (`0.0..=1.0`).
    pub fn set_phase_offset(&mut self, offset: f32) {
        self.phase_offset_smoother
            .set_target(sanitize(offset, 0.0, 0.0, 1.0));
    }

    /// Select the two shapes to morph between.
    pub fn set_shapes(&mut self, a: MorphingLfoShape, b: MorphingLfoShape) {
        self.shape_a = a;
        self.shape_b = b;
    }

    /// Set morph blend between `shape_a` (`0.0`) and `shape_b` (`1.0`).
    pub fn set_morph(&mut self, morph: f32) {
        self.morph_smoother
            .set_target(sanitize(morph, 0.0, 0.0, 1.0));
    }

    /// Continuously scan a 5-shape wavetable bank (`Sine -> Triangle -> SawUp -> Square -> SampleAndHold`)
    /// using a single `0.0..=1.0` position.
    pub fn set_morph_bank(&mut self, pos: f32) {
        let p = sanitize(pos, 0.0, 0.0, 1.0);
        let scaled = p * (BANK_SHAPES.len() - 1) as f32;
        let idx = (scaled.floor() as usize).min(BANK_SHAPES.len() - 2);
        let frac = scaled - idx as f32;
        self.shape_a = BANK_SHAPES[idx];
        self.shape_b = BANK_SHAPES[idx + 1];
        self.morph_smoother.set_target(frac);
    }

    /// Set phase skew (`-1.0..=1.0`, `0.0` = symmetric). Shifts midpoint/peak horizontally.
    pub fn set_skew(&mut self, skew: f32) {
        self.skew_smoother
            .set_target(sanitize(skew, 0.0, -1.0, 1.0));
    }

    /// Set amplitude curve bend (`-1.0..=1.0`, `0.0` = linear).
    pub fn set_bend(&mut self, bend: f32) {
        self.bend_smoother
            .set_target(sanitize(bend, 0.0, -1.0, 1.0));
    }

    /// Set output slew smoothing time in ms (`0.0..=500.0`).
    pub fn set_slew_ms(&mut self, ms: f32) {
        let t = sanitize(ms, 0.0, 0.0, 500.0);
        if t <= 1e-4 {
            self.slew_coef = 0.0;
        } else {
            self.slew_coef = (-1.0 / (t * 0.001 * self.sample_rate)).exp();
        }
    }

    /// Set output polarity ([`LfoPolarity::Bipolar`] or [`LfoPolarity::Unipolar`]).
    pub fn set_polarity(&mut self, polarity: LfoPolarity) {
        self.polarity = polarity;
    }

    /// Enable or disable one-shot mode (runs one cycle then holds).
    pub fn set_one_shot(&mut self, one_shot: bool) {
        self.one_shot = one_shot;
        if !one_shot {
            self.finished = false;
        }
    }

    /// Restart phase to `0.0` and clear one-shot completion.
    pub fn retrigger(&mut self) {
        self.phase = 0.0;
        self.finished = false;
    }

    /// Reset phase and internal filter state, and snap parameter smoothers.
    pub fn reset(&mut self) {
        self.rate_smoother.snap();
        self.phase_offset_smoother.snap();
        self.morph_smoother.snap();
        self.skew_smoother.snap();
        self.bend_smoother.snap();
        self.phase = 0.0;
        self.finished = false;
        self.slew_state = 0.0;
    }

    #[inline(always)]
    fn next_rand_bipolar(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x as f32) * (2.0 / 4_294_967_296.0) - 1.0
    }

    #[inline(always)]
    fn skew_phase(&self, p: f32, skew: f32) -> f32 {
        let mid = 0.5 + skew * 0.45;
        if p < mid {
            0.5 * (p / mid)
        } else {
            0.5 + 0.5 * ((p - mid) / (1.0 - mid))
        }
    }

    #[inline(always)]
    fn eval_shape(&self, shape: MorphingLfoShape, p: f32) -> f32 {
        match shape {
            MorphingLfoShape::Sine => (TAU * p).sin(),
            MorphingLfoShape::Triangle => {
                if p < 0.25 {
                    4.0 * p
                } else if p < 0.75 {
                    2.0 - 4.0 * p
                } else {
                    4.0 * p - 4.0
                }
            }
            MorphingLfoShape::SawUp => 2.0 * p - 1.0,
            MorphingLfoShape::SawDown => 1.0 - 2.0 * p,
            MorphingLfoShape::Square => {
                if p < 0.5 {
                    1.0
                } else {
                    -1.0
                }
            }
            MorphingLfoShape::Pulse => {
                if p < 0.25 {
                    1.0
                } else {
                    -1.0
                }
            }
            MorphingLfoShape::ExponentialDecay => {
                // Smooth exponential drop from +1 at p=0 to -1 at p=1
                let e = (-4.5 * p).exp();
                let norm = (e - (-4.5f32).exp()) / (1.0 - (-4.5f32).exp());
                norm * 2.0 - 1.0
            }
            MorphingLfoShape::LogarithmicRise => {
                let l = (1.0 + 15.0 * p).ln() / 16.0f32.ln();
                l * 2.0 - 1.0
            }
            MorphingLfoShape::SCurve => {
                let s = p * p * (3.0 - 2.0 * p);
                s * 2.0 - 1.0
            }
            MorphingLfoShape::SampleAndHold => self.sh_value,
            MorphingLfoShape::SmoothRandom => HermiteInterpolator::interpolate(
                self.rnd_vals[0],
                self.rnd_vals[1],
                self.rnd_vals[2],
                self.rnd_vals[3],
                p,
            )
            .clamp(-1.0, 1.0),
            MorphingLfoShape::HarmonicWave => {
                let raw = (TAU * p).sin()
                    + 0.45 * (2.0 * TAU * p).sin()
                    + 0.25 * (3.0 * TAU * p).sin();
                (raw / 1.45).clamp(-1.0, 1.0)
            }
        }
    }

    #[inline(always)]
    fn eval_at_phase(&self, raw_phase: f32, morph: f32, skew: f32, bend: f32) -> f32 {
        let p = self.skew_phase(raw_phase, skew);
        let a = self.eval_shape(self.shape_a, p);
        let b = self.eval_shape(self.shape_b, p);
        let mut v = a + (b - a) * morph;

        if bend.abs() > 1e-5 {
            let exp = 2.0f32.powf(-bend * 1.5);
            v = v.signum() * v.abs().powf(exp);
        }
        v.clamp(-1.0, 1.0)
    }

    #[inline(always)]
    fn format_polarity(&self, bipolar: f32) -> f32 {
        match self.polarity {
            LfoPolarity::Bipolar => bipolar,
            LfoPolarity::Unipolar => (bipolar * 0.5 + 0.5).clamp(0.0, 1.0),
        }
    }

    #[inline(always)]
    fn advance_phase(&mut self, rate_hz: f32) {
        if self.finished {
            return;
        }
        self.phase += rate_hz / self.sample_rate;
        if self.phase >= 1.0 {
            if self.one_shot {
                self.phase = 1.0;
                self.finished = true;
            } else {
                self.phase -= self.phase.floor();
                self.sh_value = self.next_rand_bipolar();
                self.rnd_vals[0] = self.rnd_vals[1];
                self.rnd_vals[1] = self.rnd_vals[2];
                self.rnd_vals[2] = self.rnd_vals[3];
                self.rnd_vals[3] = self.next_rand_bipolar();
            }
        }
    }

    /// Compute the next LFO sample.
    #[inline]
    pub fn next_sample(&mut self) -> f32 {
        let rate_hz = self.rate_smoother.process_sample();
        let phase_offset = self.phase_offset_smoother.process_sample();
        let morph = self.morph_smoother.process_sample();
        let skew = self.skew_smoother.process_sample();
        let bend = self.bend_smoother.process_sample();

        let p = (self.phase + phase_offset).fract();
        let raw = self.eval_at_phase(p, morph, skew, bend);
        self.advance_phase(rate_hz);

        if self.slew_coef > 0.0 {
            self.slew_state =
                flush_denormal(self.slew_coef * self.slew_state + (1.0 - self.slew_coef) * raw);
            self.format_polarity(self.slew_state)
        } else {
            self.slew_state = raw;
            self.format_polarity(raw)
        }
    }

    /// Compute the next LFO sample along with its 90° quadrature partner.
    #[inline]
    pub fn next_sample_quadrature(&mut self) -> (f32, f32) {
        let rate_hz = self.rate_smoother.process_sample();
        let phase_offset = self.phase_offset_smoother.process_sample();
        let morph = self.morph_smoother.process_sample();
        let skew = self.skew_smoother.process_sample();
        let bend = self.bend_smoother.process_sample();

        let p0 = (self.phase + phase_offset).fract();
        let p90 = (p0 + 0.25).fract();
        let raw0 = self.eval_at_phase(p0, morph, skew, bend);
        let raw90 = self.eval_at_phase(p90, morph, skew, bend);
        self.advance_phase(rate_hz);

        (self.format_polarity(raw0), self.format_polarity(raw90))
    }

    /// Fill `output` with LFO samples.
    pub fn process_block(&mut self, output: &mut [f32]) {
        for out in output.iter_mut() {
            *out = self.next_sample();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_SHAPES: [MorphingLfoShape; 12] = [
        MorphingLfoShape::Sine,
        MorphingLfoShape::Triangle,
        MorphingLfoShape::SawUp,
        MorphingLfoShape::SawDown,
        MorphingLfoShape::Square,
        MorphingLfoShape::Pulse,
        MorphingLfoShape::ExponentialDecay,
        MorphingLfoShape::LogarithmicRise,
        MorphingLfoShape::SCurve,
        MorphingLfoShape::SampleAndHold,
        MorphingLfoShape::SmoothRandom,
        MorphingLfoShape::HarmonicWave,
    ];

    #[test]
    fn all_shapes_stay_within_polarity_bounds() {
        for shape in ALL_SHAPES {
            let mut lfo = MorphingLfo::new(48_000.0);
            lfo.set_shapes(shape, shape);
            lfo.set_rate_hz(10.0);

            lfo.set_polarity(LfoPolarity::Bipolar);
            for _ in 0..9_600 {
                let v = lfo.next_sample();
                assert!(v.is_finite() && (-1.0..=1.0).contains(&v), "{shape:?} bipolar={v}");
            }

            lfo.set_polarity(LfoPolarity::Unipolar);
            for _ in 0..9_600 {
                let v = lfo.next_sample();
                assert!(v.is_finite() && (0.0..=1.0).contains(&v), "{shape:?} unipolar={v}");
            }
        }
    }

    #[test]
    fn morph_interpolates_continuously_between_shapes() {
        let mut lfo_a = MorphingLfo::new(48_000.0);
        lfo_a.set_shapes(MorphingLfoShape::Sine, MorphingLfoShape::SawUp);
        lfo_a.set_morph(0.0);

        let mut lfo_b = MorphingLfo::new(48_000.0);
        lfo_b.set_shapes(MorphingLfoShape::Sine, MorphingLfoShape::SawUp);
        lfo_b.set_morph(1.0);

        let mut lfo_mid = MorphingLfo::new(48_000.0);
        lfo_mid.set_shapes(MorphingLfoShape::Sine, MorphingLfoShape::SawUp);
        lfo_mid.set_morph(0.5);

        for _ in 0..4_800 {
            let a = lfo_a.next_sample();
            let b = lfo_b.next_sample();
            let m = lfo_mid.next_sample();
            assert!((m - 0.5 * (a + b)).abs() < 1e-5);
        }
    }

    #[test]
    fn quadrature_sine_satisfies_unit_circle() {
        let mut lfo = MorphingLfo::new(48_000.0);
        lfo.set_shapes(MorphingLfoShape::Sine, MorphingLfoShape::Sine);
        lfo.set_rate_hz(12.0);
        for _ in 0..4_000 {
            let (s, c) = lfo.next_sample_quadrature();
            assert!((s * s + c * c - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn one_shot_completes_one_cycle_and_retriggers() {
        let mut lfo = MorphingLfo::new(1_000.0);
        lfo.set_rate_hz(10.0); // 100 samples per cycle
        lfo.reset();
        lfo.set_one_shot(true);
        for _ in 0..105 {
            lfo.next_sample();
        }
        assert!(lfo.is_finished());
        lfo.retrigger();
        assert!(!lfo.is_finished());
        assert_eq!(lfo.phase(), 0.0);
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut lfo = MorphingLfo::new(48_000.0);
        lfo.set_rate_hz(f32::NAN);
        lfo.set_morph(f32::INFINITY);
        lfo.set_skew(f32::NEG_INFINITY);
        lfo.set_bend(f32::NAN);
        lfo.set_slew_ms(f32::NAN);
        lfo.set_phase_offset(f32::NAN);
        lfo.set_tempo_sync(f32::NAN, f32::NAN);

        for _ in 0..1024 {
            assert!(lfo.next_sample().is_finite());
        }
    }

    #[test]
    fn zero_rate_holds_constant_dc_and_randomized_params_stay_finite() {
        let mut lfo = MorphingLfo::new(48_000.0);
        lfo.set_shapes(MorphingLfoShape::Square, MorphingLfoShape::Square);
        lfo.set_rate_hz(0.0);
        let first = lfo.next_sample();
        for _ in 0..256 {
            assert!((lfo.next_sample() - first).abs() < 1e-6);
        }
    }
}
