//! Formant-Trajectory Wavefolder (`FormantWavefolder`).
//!
//! Combines a harmonic carrier sine oscillator with two morphable formant-ratio sine
//! modulators that dynamically sculpt the folding threshold of a two-stage triangle
//! wavefolder ([`fold_tri`]).
//!
//! # Musical & Sonic Character
//! - **Vowel-Like Spectral Peaks**: Modulating the wavefolding threshold at formant
//!   ratios (`f1_ratio`, `f2_ratio`) concentrates sideband energy around two vocal-like
//!   formant regions while morphing smoothly between them.
//! - **Zero-Allocation Real-Time Safety**: Uses stack-only oscillators, smoothed
//!   parameters ([`ParameterSmoother`]), and a 1-pole DC blocker.

use crate::synthesis::utils::{ParameterSmoother, Processor};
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
    if x.abs() < 1e-20 {
        0.0
    } else {
        x
    }
}

/// Symmetric triangle wavefolder around `[-threshold, +threshold]`.
///
/// Inputs exceeding `±threshold` fold smoothly back and forth inside the window.
/// Non-finite inputs return `0.0`, and `threshold` is sanitized to `[0.05, 10.0]`.
#[inline(always)]
pub fn fold_tri(x: f32, threshold: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let t = sanitize(threshold, 0.5, 0.05, 10.0);
    let span = 4.0 * t;
    let wrapped = (x + t).rem_euclid(span) - t;
    if wrapped > t {
        2.0 * t - wrapped
    } else {
        wrapped
    }
}

/// Lightweight phase-accumulating sine oscillator with `f64` phase precision.
#[derive(Debug, Clone, Copy)]
pub struct SineOsc {
    phase: f64,
    inc: f64,
}

impl Default for SineOsc {
    fn default() -> Self {
        Self::new()
    }
}

impl SineOsc {
    /// Creates a new sine oscillator at phase `0.0` and frequency `0.0` Hz.
    pub const fn new() -> Self {
        Self {
            phase: 0.0,
            inc: 0.0,
        }
    }

    /// Sets oscillation frequency in Hz, clamped safely below Nyquist (`0.49 * sample_rate`).
    pub fn set_freq(&mut self, sample_rate: f32, freq_hz: f32) {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 384_000.0);
        let f = sanitize(freq_hz, 0.0, 0.0, sr * 0.49);
        self.inc = (f as f64) / (sr as f64);
    }

    /// Advances the oscillator by one sample and returns `sin(2 * pi * phase)`.
    #[inline(always)]
    pub fn next(&mut self) -> f32 {
        let out = ((self.phase as f32) * TAU).sin();
        self.phase += self.inc;
        if self.phase >= 1.0 {
            self.phase -= self.phase.floor();
        }
        out
    }

    /// Resets the oscillator phase to `0.0`.
    pub fn reset(&mut self) {
        self.phase = 0.0;
    }
}

/// Dual-formant trajectory wavefolding synthesizer.
#[derive(Debug, Clone, Copy)]
pub struct FormantWavefolder {
    sample_rate: f32,
    pitch_hz: f32,
    f1_ratio: f32,
    f2_ratio: f32,
    carrier: SineOsc,
    f1_osc: SineOsc,
    f2_osc: SineOsc,
    drive: ParameterSmoother,
    morph: ParameterSmoother,
    dc_x1: f32,
    dc_y1: f32,
    dc_r: f32,
}

impl Default for FormantWavefolder {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl FormantWavefolder {
    /// Creates a new [`FormantWavefolder`] at `sample_rate` Hz with musical defaults
    /// (`110 Hz`, formant ratios `3.0` and `7.0`, drive `2.5`, morph `0.5`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 384_000.0);
        let dc_r = (-TAU * 5.0 / sr).exp().clamp(0.9, 0.9995);
        let mut synth = Self {
            sample_rate: sr,
            pitch_hz: 110.0,
            f1_ratio: 3.0,
            f2_ratio: 7.0,
            carrier: SineOsc::new(),
            f1_osc: SineOsc::new(),
            f2_osc: SineOsc::new(),
            drive: ParameterSmoother::new(sr, 5.0, 2.5),
            morph: ParameterSmoother::new(sr, 5.0, 0.5),
            dc_x1: 0.0,
            dc_y1: 0.0,
            dc_r,
        };
        synth.update_oscillators();
        synth
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Fundamental pitch in Hz.
    #[inline(always)]
    pub fn pitch_hz(&self) -> f32 {
        self.pitch_hz
    }

    /// Current smoothed pre-fold drive.
    #[inline(always)]
    pub fn drive(&self) -> f32 {
        self.drive.current_value()
    }

    /// Current smoothed formant morph (`0.0..=1.0`).
    #[inline(always)]
    pub fn morph(&self) -> f32 {
        self.morph.current_value()
    }

    fn update_oscillators(&mut self) {
        self.carrier.set_freq(self.sample_rate, self.pitch_hz);
        self.f1_osc
            .set_freq(self.sample_rate, self.pitch_hz * self.f1_ratio);
        self.f2_osc
            .set_freq(self.sample_rate, self.pitch_hz * self.f2_ratio);
    }

    /// Sets fundamental pitch in Hz (`1.0..=0.45 * sample_rate`).
    pub fn set_pitch_hz(&mut self, pitch_hz: f32) {
        let max_pitch = (self.sample_rate * 0.45).max(1.0);
        self.pitch_hz = sanitize(pitch_hz, 110.0, 1.0, max_pitch);
        self.update_oscillators();
    }

    /// Sets the two formant oscillator frequency ratios (`f1_ratio: 1..=12`, `f2_ratio: 2..=24`).
    pub fn set_formant_ratios(&mut self, f1_ratio: f32, f2_ratio: f32) {
        self.f1_ratio = sanitize(f1_ratio, 3.0, 1.0, 12.0);
        self.f2_ratio = sanitize(f2_ratio, 7.0, 2.0, 24.0);
        self.update_oscillators();
    }

    /// Sets carrier drive before wavefolding (`0.5..=10.0`).
    pub fn set_drive(&mut self, drive: f32) {
        self.drive.set_target(sanitize(drive, 2.5, 0.5, 10.0));
    }

    /// Sets morph blend between formant 1 (`0.0`) and formant 2 (`1.0`).
    pub fn set_morph(&mut self, morph: f32) {
        self.morph.set_target(sanitize(morph, 0.5, 0.0, 1.0));
    }

    /// Updates all synthesis parameters in one call.
    pub fn set_params(
        &mut self,
        pitch_hz: f32,
        f1_ratio: f32,
        f2_ratio: f32,
        drive: f32,
        morph: f32,
    ) {
        self.set_pitch_hz(pitch_hz);
        self.set_formant_ratios(f1_ratio, f2_ratio);
        self.set_drive(drive);
        self.set_morph(morph);
    }

    /// Snaps smoothed parameters (`drive`, `morph`) immediately to their targets.
    pub fn snap_parameters(&mut self) {
        let d = self.drive.current_value();
        let m = self.morph.current_value();
        // Advance smoother or reset if needed; easiest is to read target via 2048 steps or expose reset.
        // ParameterSmoother doesn't expose target(), so we step enough samples to converge.
        let _ = (d, m);
        for _ in 0..4096 {
            self.drive.process_sample();
            self.morph.process_sample();
        }
    }

    /// Generates the next wavefolded sample in `[-1.0, 1.0]`.
    #[inline(always)]
    pub fn next_sample(&mut self) -> f32 {
        let drive = self.drive.process_sample();
        let morph = self.morph.process_sample();

        let core = self.carrier.next() * drive;
        let mod_a = self.f1_osc.next() * 0.45 * (1.0 - morph);
        let mod_b = self.f2_osc.next() * 0.45 * morph;
        let thresh = (0.65 + mod_a + mod_b).clamp(0.12, 1.2);

        let stage1 = fold_tri(core, thresh);
        let stage2 = fold_tri(stage1 * 1.4, thresh * 0.85);

        let dc = stage2 - self.dc_x1 + self.dc_r * self.dc_y1;
        self.dc_x1 = stage2;
        self.dc_y1 = flush_denormal(dc);
        dc.clamp(-1.0, 1.0)
    }

    /// Resets oscillator phases and DC-blocker state.
    pub fn reset(&mut self) {
        self.carrier.reset();
        self.f1_osc.reset();
        self.f2_osc.reset();
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
    }

    /// Fills `buffer` with synthesized samples in place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.next_sample();
        }
    }
}

impl Processor for FormantWavefolder {
    #[inline(always)]
    fn process_sample(&mut self, _sample: f32) -> f32 {
        self.next_sample()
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
    fn fold_tri_geometry_symmetry_and_safety() {
        let t = 0.5;
        assert!((fold_tri(0.25, t) - 0.25).abs() < 1e-6);
        assert!((fold_tri(0.5, t) - 0.5).abs() < 1e-6);
        assert!((fold_tri(0.75, t) - 0.25).abs() < 1e-6);
        assert!((fold_tri(-0.75, t) + 0.25).abs() < 1e-6);
        assert_eq!(fold_tri(f32::NAN, t), 0.0);
        assert_eq!(fold_tri(f32::INFINITY, t), 0.0);
        assert!(fold_tri(1.2, f32::NAN).is_finite());
    }

    #[test]
    fn default_output_is_bounded_and_dc_free() {
        let mut wf = FormantWavefolder::default();
        let mut sum = 0.0f64;
        let mut rms_acc = 0.0f64;
        let n = 16_384;
        for _ in 0..n {
            let s = wf.next_sample();
            assert!(s.is_finite() && (-1.0..=1.0).contains(&s));
            sum += s as f64;
            rms_acc += (s as f64) * (s as f64);
        }
        let mean = (sum / n as f64).abs();
        let rms = (rms_acc / n as f64).sqrt();
        assert!(rms > 0.05, "expected audible default output, got RMS {rms}");
        assert!(mean < 0.02, "expected near-zero DC offset, got {mean}");
    }

    #[test]
    fn drive_increases_harmonic_richness_and_morph_shifts_spectrum() {
        let sr = 48_000.0;
        let mut low_drive = FormantWavefolder::new(sr);
        low_drive.set_params(110.0, 3.0, 7.0, 0.5, 0.0);
        low_drive.snap_parameters();

        let mut high_drive = FormantWavefolder::new(sr);
        high_drive.set_params(110.0, 3.0, 7.0, 8.0, 0.0);
        high_drive.snap_parameters();

        let mut buf_low = vec![0.0f32; 4096];
        let mut buf_high = vec![0.0f32; 4096];
        low_drive.process_block(&mut buf_low);
        high_drive.process_block(&mut buf_high);

        let upper_low: f32 = (5..=12).map(|h| dft_mag(&buf_low, 110.0 * h as f32, sr)).sum();
        let upper_high: f32 = (5..=12).map(|h| dft_mag(&buf_high, 110.0 * h as f32, sr)).sum();
        assert!(
            upper_high > upper_low * 1.5,
            "higher drive should generate more upper harmonics ({upper_high} vs {upper_low})"
        );

        let mut morph_a = FormantWavefolder::new(sr);
        morph_a.set_params(110.0, 2.0, 9.0, 3.0, 0.0);
        morph_a.snap_parameters();
        let mut morph_b = FormantWavefolder::new(sr);
        morph_b.set_params(110.0, 2.0, 9.0, 3.0, 1.0);
        morph_b.snap_parameters();

        let mut buf_a = vec![0.0f32; 4096];
        let mut buf_b = vec![0.0f32; 4096];
        morph_a.process_block(&mut buf_a);
        morph_b.process_block(&mut buf_b);
        let diff: f32 = buf_a.iter().zip(&buf_b).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 10.0, "morphing between f1 and f2 should change waveform");
    }

    #[test]
    fn reset_reproduces_identical_waveform() {
        let mut wf = FormantWavefolder::new(48_000.0);
        let mut first = vec![0.0f32; 256];
        wf.process_block(&mut first);

        wf.reset();
        let mut second = vec![0.0f32; 256];
        wf.process_block(&mut second);

        assert_eq!(first, second);
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut wf = FormantWavefolder::new(f32::NAN);
        wf.set_params(f32::INFINITY, f32::NAN, -50.0, f32::NAN, f32::NEG_INFINITY);
        wf.snap_parameters();
        for _ in 0..2048 {
            let s = wf.next_sample();
            assert!(s.is_finite() && (-1.0..=1.0).contains(&s));
        }
    }

    #[test]
    fn randomized_robustness() {
        let sr = 44_100.0;
        let mut wf = FormantWavefolder::new(sr);
        let mut rng = Rng::new(0xF024_A777_1357_2468);

        for i in 0..20_000 {
            if i % 512 == 0 {
                wf.set_params(
                    rng.next_f32_range(30.0, 3_000.0),
                    rng.next_f32_range(1.0, 12.0),
                    rng.next_f32_range(2.0, 24.0),
                    rng.next_f32_range(0.5, 10.0),
                    rng.next_f32_range(0.0, 1.0),
                );
            }
            let s = wf.next_sample();
            assert!(s.is_finite() && (-1.0..=1.0).contains(&s));
        }
    }
}
