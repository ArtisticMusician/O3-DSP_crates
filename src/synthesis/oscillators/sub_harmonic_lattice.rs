//! Subharmonic Lattice Synthesizer (`SubHarmonicLattice`).
//!
//! Drives four integer edge-toggling [`ClockDivider`] voices from a single high-rate
//! master clock running at `4 * f0` (clamped safely below Nyquist). Because each
//! divider toggles its bipolar square output every `divisor` rising master edges, a
//! full cycle takes `2 * divisor` master ticks, yielding exact subharmonic frequencies:
//!
//! `f_voice = (4 * f0) / (2 * divisor) = (2 / divisor) * f0`
//!
//! With the default divisors `[2, 3, 4, 6]`:
//! - Voice 0 (`÷2`): `1/1 * f0` (fundamental)
//! - Voice 1 (`÷3`): `2/3 * f0` (sub-fifth)
//! - Voice 2 (`÷4`): `1/2 * f0` (sub-octave)
//! - Voice 3 (`÷6`): `1/3 * f0` (sub-twelfth)
//!
//! The weighted sum is softly saturated via [`soft_saturate`] for warm, phase-locked
//! subharmonic organ/bass textures with zero heap allocations.

use crate::synthesis::utils::{ParameterSmoother, Processor};

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

/// Soft rational saturator `x * drive / (1 + |x * drive|)`.
///
/// Always returns a finite value in `(-1.0, 1.0)` (or `0.0` for non-finite inputs).
#[inline(always)]
pub fn soft_saturate(x: f32, drive: f32) -> f32 {
    if !x.is_finite() || !drive.is_finite() {
        return 0.0;
    }
    let d = drive.max(0.0);
    let v = x * d;
    if !v.is_finite() {
        return x.signum();
    }
    v / (1.0 + v.abs())
}

/// Edge-triggered bipolar frequency divider (`+1.0` / `-1.0`).
#[derive(Debug, Clone, Copy)]
pub struct ClockDivider {
    counter: u32,
    divisor: u32,
    state: f32,
}

impl Default for ClockDivider {
    fn default() -> Self {
        Self::new(2)
    }
}

impl ClockDivider {
    /// Creates a new divider with `divisor.max(1)` edges per half-cycle.
    pub const fn new(divisor: u32) -> Self {
        Self {
            counter: 0,
            divisor: if divisor == 0 { 1 } else { divisor },
            state: 1.0,
        }
    }

    /// Configured integer divisor (`>= 1`).
    #[inline(always)]
    pub const fn divisor(&self) -> u32 {
        self.divisor
    }

    /// Current bipolar state (`+1.0` or `-1.0`).
    #[inline(always)]
    pub const fn state(&self) -> f32 {
        self.state
    }

    /// Updates the divisor (`>= 1`) without resetting phase state.
    pub fn set_divisor(&mut self, divisor: u32) {
        self.divisor = divisor.max(1);
        if self.counter >= self.divisor {
            self.counter = 0;
        }
    }

    /// Advances the divider when `rising_edge` is true and returns its bipolar state.
    #[inline(always)]
    pub fn tick(&mut self, rising_edge: bool) -> f32 {
        if rising_edge {
            self.counter += 1;
            if self.counter >= self.divisor {
                self.counter = 0;
                self.state = -self.state;
            }
        }
        self.state
    }

    /// Resets counter to `0` and state to `+1.0`.
    pub fn reset(&mut self) {
        self.counter = 0;
        self.state = 1.0;
    }
}

/// Four-voice phase-locked subharmonic clock-divider lattice synthesizer.
#[derive(Debug, Clone, Copy)]
pub struct SubHarmonicLattice {
    sample_rate: f32,
    pitch_hz: f32,
    master_phase: f64,
    master_inc: f64,
    div_oct1: ClockDivider,
    div_fifth: ClockDivider,
    div_oct2: ClockDivider,
    div_sub_fifth: ClockDivider,
    weights: [f32; 4],
    saturate_drive: ParameterSmoother,
}

impl Default for SubHarmonicLattice {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SubHarmonicLattice {
    /// Creates a new [`SubHarmonicLattice`] at `sample_rate` Hz (`110 Hz`, drive `1.8`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8.0, 384_000.0);
        let mut lattice = Self {
            sample_rate: sr,
            pitch_hz: 110.0,
            master_phase: 0.0,
            master_inc: 0.0,
            div_oct1: ClockDivider::new(2),
            div_fifth: ClockDivider::new(3),
            div_oct2: ClockDivider::new(4),
            div_sub_fifth: ClockDivider::new(6),
            weights: [0.8, 0.6, 0.7, 0.5],
            saturate_drive: ParameterSmoother::new(sr, 5.0, 1.8),
        };
        lattice.set_pitch_hz(110.0);
        lattice
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Fundamental pitch in Hz (clamped so `4 * pitch_hz < sample_rate`).
    #[inline(always)]
    pub fn pitch_hz(&self) -> f32 {
        self.pitch_hz
    }

    /// Exact output frequencies `[Hz; 4]` of the four divider voices.
    pub fn voice_frequencies_hz(&self) -> [f32; 4] {
        [
            self.pitch_hz * (2.0 / self.div_oct1.divisor() as f32),
            self.pitch_hz * (2.0 / self.div_fifth.divisor() as f32),
            self.pitch_hz * (2.0 / self.div_oct2.divisor() as f32),
            self.pitch_hz * (2.0 / self.div_sub_fifth.divisor() as f32),
        ]
    }

    /// Sets fundamental pitch in Hz, clamping safely so the `4x` master clock stays below `0.96 * Fs`.
    pub fn set_pitch_hz(&mut self, pitch_hz: f32) {
        let max_pitch = (self.sample_rate * 0.24).max(1.0);
        let p = sanitize(pitch_hz, 110.0, 1.0, max_pitch);
        self.pitch_hz = p;
        self.master_inc = ((p as f64) * 4.0) / (self.sample_rate as f64);
    }

    /// Sets soft-saturation drive (`0.5..=8.0`).
    pub fn set_drive(&mut self, drive: f32) {
        self.saturate_drive
            .set_target(sanitize(drive, 1.8, 0.5, 8.0));
    }

    /// Sets fundamental pitch and saturation drive together.
    pub fn set_params(&mut self, pitch_hz: f32, drive: f32) {
        self.set_pitch_hz(pitch_hz);
        self.set_drive(drive);
    }

    /// Sets default voice mix weights used by [`Processor::process_sample`] and [`Self::process_block`].
    pub fn set_weights(&mut self, weights: [f32; 4]) {
        for (slot, &w) in self.weights.iter_mut().zip(weights.iter()) {
            *slot = sanitize(w, 0.0, -4.0, 4.0);
        }
    }

    /// Sets custom integer clock divisors (`>= 1`) for the four voices.
    pub fn set_divisors(&mut self, divisors: [u32; 4]) {
        self.div_oct1.set_divisor(divisors[0]);
        self.div_fifth.set_divisor(divisors[1]);
        self.div_oct2.set_divisor(divisors[2]);
        self.div_sub_fifth.set_divisor(divisors[3]);
    }

    /// Advances the lattice by one sample using explicit per-voice `weights`.
    #[inline(always)]
    pub fn next_sample(&mut self, weights: [f32; 4]) -> f32 {
        self.master_phase += self.master_inc;
        let edge = if self.master_phase >= 1.0 {
            self.master_phase -= self.master_phase.floor();
            true
        } else {
            false
        };

        let w0 = sanitize(weights[0], 0.0, -4.0, 4.0);
        let w1 = sanitize(weights[1], 0.0, -4.0, 4.0);
        let w2 = sanitize(weights[2], 0.0, -4.0, 4.0);
        let w3 = sanitize(weights[3], 0.0, -4.0, 4.0);

        let s0 = self.div_oct1.tick(edge) * w0;
        let s1 = self.div_fifth.tick(edge) * w1;
        let s2 = self.div_oct2.tick(edge) * w2;
        let s3 = self.div_sub_fifth.tick(edge) * w3;

        let drive = self.saturate_drive.process_sample();
        soft_saturate((s0 + s1 + s2 + s3) * 0.35, drive)
    }

    /// Resets master clock phase and all four dividers.
    pub fn reset(&mut self) {
        self.master_phase = 0.0;
        self.div_oct1.reset();
        self.div_fifth.reset();
        self.div_oct2.reset();
        self.div_sub_fifth.reset();
    }

    /// Fills `buffer` using the stored `weights`.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        let w = self.weights;
        for sample in buffer.iter_mut() {
            *sample = self.next_sample(w);
        }
    }
}

impl Processor for SubHarmonicLattice {
    #[inline(always)]
    fn process_sample(&mut self, _sample: f32) -> f32 {
        self.next_sample(self.weights)
    }

    #[inline]
    fn process_block(&mut self, buffer: &mut [f32]) {
        self.process_block(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthesis::utils::rand_utils::Rng;
    use std::f32::consts::TAU;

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
    fn clock_divider_exact_periods_and_zero_divisor_safety() {
        let zero = ClockDivider::new(0);
        assert_eq!(zero.divisor(), 1);

        let mut div = ClockDivider::new(3);
        let states: Vec<f32> = (0..6).map(|_| div.tick(true)).collect();
        assert_eq!(states, vec![1.0, 1.0, -1.0, -1.0, -1.0, 1.0]);
    }

    #[test]
    fn soft_saturate_bounds_symmetry_and_nan_safety() {
        assert_eq!(soft_saturate(0.0, 2.0), 0.0);
        assert!((soft_saturate(0.5, 2.0) + soft_saturate(-0.5, 2.0)).abs() < 1e-6);
        assert!(soft_saturate(1e6, 8.0) < 1.0);
        assert!(soft_saturate(-1e6, 8.0) > -1.0);
        assert_eq!(soft_saturate(f32::NAN, 1.0), 0.0);
        assert_eq!(soft_saturate(0.5, f32::NAN), 0.0);
    }

    #[test]
    fn silence_with_zero_weights_and_exact_subharmonic_frequencies() {
        let sr = 48_000.0;
        let mut lat = SubHarmonicLattice::new(sr);
        lat.set_params(240.0, 1.0);

        for _ in 0..512 {
            assert_eq!(lat.next_sample([0.0; 4]), 0.0);
        }

        let expected_freqs = [240.0f32, 160.0, 120.0, 80.0];
        assert_eq!(lat.voice_frequencies_hz(), expected_freqs);

        for (voice_idx, &target_hz) in expected_freqs.iter().enumerate() {
            lat.reset();
            let mut w = [0.0f32; 4];
            w[voice_idx] = 1.0;
            let buf: Vec<f32> = (0..4096).map(|_| lat.next_sample(w)).collect();
            let target_mag = dft_mag(&buf, target_hz, sr);
            let off_mag = dft_mag(&buf, target_hz * 1.25, sr);
            assert!(
                target_mag > off_mag * 5.0 && target_mag > 0.1,
                "voice {voice_idx} expected peak at {target_hz} Hz ({target_mag} vs {off_mag})"
            );
        }
    }

    #[test]
    fn high_pitch_clamped_below_nyquist_without_phase_runaway() {
        let sr = 48_000.0;
        let mut lat = SubHarmonicLattice::new(sr);
        lat.set_params(40_000.0, 2.0);
        assert!(lat.pitch_hz() <= sr * 0.24 + 1e-3);
        for _ in 0..4096 {
            let s = lat.next_sample([1.0, 1.0, 1.0, 1.0]);
            assert!(s.is_finite() && s.abs() < 1.0);
        }
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut lat = SubHarmonicLattice::new(f32::NAN);
        lat.set_params(f32::INFINITY, f32::NAN);
        lat.set_divisors([0, 0, 1, 100]);
        for _ in 0..2048 {
            let s = lat.next_sample([f32::NAN, f32::INFINITY, -100.0, 100.0]);
            assert!(s.is_finite() && s.abs() <= 1.0);
        }
    }

    #[test]
    fn randomized_robustness() {
        let sr = 44_100.0;
        let mut lat = SubHarmonicLattice::new(sr);
        let mut rng = Rng::new(0x50B4_4A77_1CE0_9999);

        for i in 0..20_000 {
            if i % 512 == 0 {
                lat.set_params(
                    rng.next_f32_range(30.0, 5_000.0),
                    rng.next_f32_range(0.5, 8.0),
                );
            }
            let w = [
                rng.next_f32_range(-1.0, 1.0),
                rng.next_f32_range(-1.0, 1.0),
                rng.next_f32_range(-1.0, 1.0),
                rng.next_f32_range(-1.0, 1.0),
            ];
            let s = lat.next_sample(w);
            assert!(s.is_finite() && s.abs() <= 1.0);
        }
    }
}
