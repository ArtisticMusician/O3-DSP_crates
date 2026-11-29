//! Sympathetic Waveguide Cross-Coupling (`SympatheticWaveguide`).
//!
//! Models four fractionally tuned Karplus-Strong waveguide strings ([`WaveguideString`])
//! coupled at a shared bridge via a strictly passive Householder-blended scattering matrix:
//!
//! `S(c) = (1 - 2c) * I + (2c / 4) * 1 * 1^T`, `c in [0.0, 1.0]`
//!
//! Because `S(c)` has eigenvalues `1` and `1 - 2c in [-1, 1]`, it is norm-preserving at
//! `c = 1.0` (exact lossless Householder reflection) and strictly passive for all `c in [0, 1]`,
//! preventing exponential blow-up even under maximum damping and strong cross-coupling.
//!
//! # Musical & Sonic Character
//! - **Chordal Sympathetic Resonance**: Striking string 0 transfers vibrational energy
//!   across the bridge into strings 1..3 tuned to harmonic intervals.
//! - **Dead-In-Tune Intonation**: Uses 4-point cubic Hermite interpolation
//!   ([`HermiteInterpolator`]) with 0.5-sample group-delay compensation for the 2-point
//!   Karplus-Strong loop filter.
//! - **Zero-Allocation Real-Time Safety**: All delay buffers live inline in `[f32; N]`.

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};

/// Recommended default delay buffer capacity for [`SympatheticWaveguide`] (~23 Hz at 48 kHz).
pub const DEFAULT_WAVEGUIDE_MAX_DELAY: usize = 2048;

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

/// Single Karplus-Strong fractional waveguide string with inline delay buffer `[f32; N]`.
///
/// Safe for any const generic `N` (including `N == 0` or small `N < 6`, where it gracefully
/// falls back without panicking or underflowing).
#[derive(Debug, Clone, Copy)]
pub struct WaveguideString<const N: usize> {
    buf: [f32; N],
    idx: usize,
    lp_state: f32,
    dc_x1: f32,
    dc_y1: f32,
    delay_smoother: ParameterSmoother,
    damping_smoother: ParameterSmoother,
}

impl<const N: usize> Default for WaveguideString<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> WaveguideString<N> {
    /// Creates a new cleared waveguide string tuned to a safe default delay.
    pub const fn new() -> Self {
        let default_delay = if N > 6 {
            let max_d = (N - 4) as f32;
            if 64.0 < max_d { 64.0 } else { max_d }
        } else if N > 1 {
            (N - 1) as f32
        } else {
            0.0
        };
        Self {
            buf: [0.0; N],
            idx: 0,
            lp_state: 0.0,
            dc_x1: 0.0,
            dc_y1: 0.0,
            delay_smoother: ParameterSmoother::new_with_coef(0.002_081_16, default_delay),
            damping_smoother: ParameterSmoother::new_with_coef(0.002_081_16, 0.992),
        }
    }

    /// Tunes the string to `freq_hz` at `sample_rate` with loop `damping` (`0.85..=0.9995`).
    pub fn tune(&mut self, sample_rate: f32, freq_hz: f32, damping: f32) {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 384_000.0);
        let f = sanitize(freq_hz, 220.0, 20.0, sr * 0.45);
        let damp = sanitize(damping, 0.992, 0.85, 0.9995);

        let delay = if N >= 6 {
            let max_d = (N - 4) as f32;
            // Compensate 0.5-sample group delay of the 2-point Karplus-Strong average.
            (sr / f - 0.5).clamp(2.0, max_d)
        } else if N >= 2 {
            (sr / f).clamp(1.0, (N - 1) as f32)
        } else {
            0.0
        };

        self.delay_smoother.set_time(sr, 10.0);
        self.damping_smoother.set_time(sr, 10.0);
        self.delay_smoother.set_target(delay);
        self.damping_smoother.set_target(damp);
        if self.lp_state == 0.0 && self.dc_y1 == 0.0 {
            self.delay_smoother.snap();
            self.damping_smoother.snap();
        }
    }

    #[inline(always)]
    fn read_delay_raw(&self, delay_samples: f32) -> f32 {
        if N == 0 {
            return 0.0;
        }
        if N < 6 {
            let int_d = (delay_samples as usize).min(N - 1);
            let read_idx = (self.idx + N - int_d) % N;
            return self.buf[read_idx];
        }

        let d = delay_samples.clamp(2.0, (N - 4) as f32);
        let int_d = d.floor() as usize;
        let frac = d - (int_d as f32);

        let idx1 = (self.idx + N - int_d) % N;
        let idx0 = (idx1 + 1) % N;
        let idx2 = (idx1 + N - 1) % N;
        let idx3 = (idx2 + N - 1) % N;

        HermiteInterpolator::interpolate(
            self.buf[idx0],
            self.buf[idx1],
            self.buf[idx2],
            self.buf[idx3],
            frac,
        )
    }

    /// Reads the next damped, DC-blocked string output without advancing the write pointer.
    #[inline(always)]
    pub fn read_filtered(&mut self) -> f32 {
        if N == 0 {
            return 0.0;
        }
        let delay_samples = self.delay_smoother.process_sample();
        let damping = self.damping_smoother.process_sample();
        let delayed = self.read_delay_raw(delay_samples);
        self.lp_state = flush_denormal(0.5 * (delayed + self.lp_state));
        let dc = self.lp_state - self.dc_x1 + 0.996 * self.dc_y1;
        self.dc_x1 = self.lp_state;
        self.dc_y1 = flush_denormal(dc);
        dc * damping
    }

    /// Writes `feedback_plus_excite` into the delay line (soft-limited) and advances index.
    #[inline(always)]
    pub fn write_feedback(&mut self, feedback_plus_excite: f32) {
        if N == 0 {
            return;
        }
        let clean = sanitize_sample(feedback_plus_excite);
        let bounded = (clean * 0.25).tanh() * 4.0;
        self.buf[self.idx] = flush_denormal(bounded);
        self.idx = (self.idx + 1) % N;
    }

    /// Advances the string by one sample with `excite` and returns the damped string output.
    #[inline(always)]
    pub fn step(&mut self, excite: f32) -> f32 {
        let out = self.read_filtered();
        self.write_feedback(out + sanitize_sample(excite));
        out
    }

    /// Clears the delay buffer and all filter states.
    pub fn clear(&mut self) {
        self.delay_smoother.snap();
        self.damping_smoother.snap();
        self.buf.fill(0.0);
        self.idx = 0;
        self.lp_state = 0.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
    }
}

/// Four-string sympathetic waveguide bank with passive Householder bridge coupling.
#[derive(Debug, Clone, Copy)]
pub struct SympatheticWaveguide<const MAX_DELAY: usize> {
    strings: [WaveguideString<MAX_DELAY>; 4],
    last_outputs: [f32; 4],
    coupling_smoother: ParameterSmoother,
}

impl<const MAX_DELAY: usize> Default for SympatheticWaveguide<MAX_DELAY> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_DELAY: usize> SympatheticWaveguide<MAX_DELAY> {
    /// Creates a new four-string [`SympatheticWaveguide`] with default coupling `0.04`.
    pub const fn new() -> Self {
        Self {
            strings: [WaveguideString::new(); 4],
            last_outputs: [0.0; 4],
            coupling_smoother: ParameterSmoother::new_with_coef(0.002_081_16, 0.04),
        }
    }

    /// Tunes the four strings to `root_hz * ratios[i]` at `sample_rate`, setting `damping`
    /// (`0.85..=0.9995`) and passive bridge `coupling` (`0.0..=1.0`).
    pub fn tune_chord(
        &mut self,
        sample_rate: f32,
        root_hz: f32,
        ratios: [f32; 4],
        damping: f32,
        coupling: f32,
    ) {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 384_000.0);
        self.coupling_smoother.set_time(sr, 10.0);
        let root = sanitize(root_hz, 220.0, 20.0, 10_000.0);
        for i in 0..4 {
            let r = sanitize(ratios[i], 1.0, 0.1, 16.0);
            self.strings[i].tune(sample_rate, root * r, damping);
        }
        self.set_coupling(coupling);
    }

    /// Sets passive bridge cross-coupling (`0.0..=1.0`).
    ///
    /// `0.0` isolates the four strings completely; `1.0` applies a full lossless
    /// Householder reflection across the bridge.
    pub fn set_coupling(&mut self, coupling: f32) {
        self.coupling_smoother
            .set_target(sanitize(coupling, 0.04, 0.0, 1.0));
    }

    /// Returns the most recent output of each of the four strings.
    #[inline(always)]
    pub fn string_outputs(&self) -> [f32; 4] {
        self.last_outputs
    }

    /// Processes one excitation sample injected into string 0 and returns the mixed chord output.
    #[inline(always)]
    pub fn process(&mut self, impulse: f32) -> f32 {
        self.process_excite([impulse, 0.0, 0.0, 0.0])
    }

    /// Processes per-string excitation `[f32; 4]` through the passive bridge scattering matrix.
    #[inline(always)]
    pub fn process_excite(&mut self, excite: [f32; 4]) -> f32 {
        let mut outs = [0.0f32; 4];
        for i in 0..4 {
            outs[i] = self.strings[i].read_filtered();
        }

        // Strictly passive Householder-blended scattering:
        // scattered_i = out_i + 2 * c * (mean - out_i), c in [0, 1]
        let mean = 0.25 * (outs[0] + outs[1] + outs[2] + outs[3]);
        let coupling = self.coupling_smoother.process_sample();
        let k = 2.0 * coupling;

        let mut mix = 0.0f32;
        for i in 0..4 {
            let scattered = outs[i] + k * (mean - outs[i]);
            self.strings[i].write_feedback(scattered + sanitize_sample(excite[i]));
            self.last_outputs[i] = outs[i];
            mix += outs[i];
        }
        mix * 0.35
    }

    /// Processes a mono block in place (exciting string 0).
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process(*sample);
        }
    }

    /// Clears all string delay lines and outputs.
    pub fn reset(&mut self) {
        self.coupling_smoother.snap();
        for s in &mut self.strings {
            s.clear();
        }
        self.last_outputs = [0.0; 4];
    }
}

impl<const MAX_DELAY: usize> Processor for SympatheticWaveguide<MAX_DELAY> {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process(sample)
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

    fn rms(slice: &[f32]) -> f32 {
        (slice.iter().map(|x| x * x).sum::<f32>() / slice.len().max(1) as f32).sqrt()
    }

    #[test]
    fn silence_and_small_const_generic_sizes_never_panic() {
        fn check_size<const N: usize>() {
            let mut wg = SympatheticWaveguide::<N>::new();
            wg.tune_chord(48_000.0, 220.0, [1.0, 1.25, 1.5, 2.0], 0.99, 0.2);
            for _ in 0..64 {
                assert_eq!(wg.process(0.0), 0.0);
            }
            assert!(wg.process(1.0).is_finite());
        }
        check_size::<0>();
        check_size::<1>();
        check_size::<2>();
        check_size::<4>();
        check_size::<32>();
        check_size::<1024>();
    }

    #[test]
    fn passive_stability_under_maximum_damping_and_coupling() {
        let sr = 48_000.0;
        for &coupling in &[0.25_f32, 1.0_f32] {
            let mut wg = SympatheticWaveguide::<1024>::new();
            wg.tune_chord(sr, 220.0, [1.0, 1.25, 1.5, 2.0], 0.9995, coupling);

            let mut early = Vec::new();
            let mut late = Vec::new();
            for i in 0..48_000 {
                let excite = if i == 0 { 1.0 } else { 0.0 };
                let y = wg.process(excite);
                assert!(y.is_finite() && y.abs() <= 4.0, "unstable output {y}");
                if (128..4096).contains(&i) {
                    early.push(y);
                } else if i >= 40_000 {
                    late.push(y);
                }
            }
            assert!(rms(&early) > 1e-3, "expected audible ring for coupling={coupling}");
            assert!(
                rms(&late) < rms(&early),
                "expected monotonic passive decay for coupling={coupling}: early={} late={}",
                rms(&early),
                rms(&late)
            );
        }
    }

    #[test]
    fn sympathetic_cross_coupling_transfers_energy_to_unplucked_strings() {
        let sr = 48_000.0;
        let mut coupled = SympatheticWaveguide::<1024>::new();
        coupled.tune_chord(sr, 220.0, [1.0, 1.5, 2.0, 2.5], 0.995, 0.15);

        let mut isolated = coupled;
        isolated.set_coupling(0.0);
        isolated.reset();

        let mut max_coupled_s1 = 0.0f32;
        let mut max_isolated_s1 = 0.0f32;
        for i in 0..2048 {
            let imp = if i < 16 { 0.5 } else { 0.0 };
            coupled.process(imp);
            isolated.process(imp);
            max_coupled_s1 = max_coupled_s1.max(coupled.string_outputs()[1].abs());
            max_isolated_s1 = max_isolated_s1.max(isolated.string_outputs()[1].abs());
        }

        assert_eq!(max_isolated_s1, 0.0);
        assert!(
            max_coupled_s1 > 1e-3,
            "expected sympathetic transfer to unplucked string 1, got {max_coupled_s1}"
        );
    }

    #[test]
    fn fractional_hermite_tuning_accuracy() {
        let sr = 48_000.0;
        let mut s = WaveguideString::<1024>::new();
        s.tune(sr, 440.0, 0.996);

        let mut buf = Vec::with_capacity(4096);
        let mut rng = Rng::new(0x1234_5678);
        for i in 0..4096 {
            let burst = if i < 96 { rng.next_f32_range(-0.5, 0.5) } else { 0.0 };
            buf.push(s.step(burst));
        }
        let peak_440 = dft_mag(&buf[256..], 440.0, sr);
        let off_390 = dft_mag(&buf[256..], 390.0, sr);
        let off_490 = dft_mag(&buf[256..], 490.0, sr);
        assert!(
            peak_440 > off_390 * 3.0 && peak_440 > off_490 * 3.0,
            "expected 440 Hz tuning peak ({peak_440} vs 390:{off_390}, 490:{off_490})"
        );
    }

    #[test]
    fn dc_impulse_decays_without_dc_lockup() {
        let mut wg = SympatheticWaveguide::<1024>::new();
        wg.tune_chord(48_000.0, 220.0, [1.0, 1.25, 1.5, 2.0], 0.99, 0.1);
        for _ in 0..4096 {
            let y = wg.process(0.5);
            assert!(y.is_finite());
        }
        let mut tail = Vec::with_capacity(4096);
        for _ in 0..16_384 {
            let y = wg.process(0.0);
            tail.push(y);
        }
        let mean_tail = (tail[12_288..].iter().sum::<f32>() / 4096.0).abs();
        assert!(mean_tail < 1e-3, "DC lockup detected: mean_tail={mean_tail}");
    }

    #[test]
    fn extreme_and_nan_parameters_and_randomized_robustness() {
        let sr = 44_100.0;
        let mut wg = SympatheticWaveguide::<1024>::new();
        wg.tune_chord(f32::NAN, f32::INFINITY, [f32::NAN, -5.0, 0.0, 999.0], f32::NAN, f32::INFINITY);

        let mut rng = Rng::new(0x57AA_9988_7766_5544);
        for i in 0..20_000 {
            if i % 1024 == 0 {
                wg.tune_chord(
                    sr,
                    rng.next_f32_range(60.0, 1_200.0),
                    [1.0, 1.25, 1.5, 2.0],
                    rng.next_f32_range(0.85, 0.9995),
                    rng.next_f32_range(0.0, 1.0),
                );
            }
            let x = if i % 100 == 0 {
                f32::NAN
            } else {
                rng.next_f32_range(-1.0, 1.0)
            };
            let y = wg.process(x);
            assert!(y.is_finite() && y.abs() < 16.0);
        }
    }
}
