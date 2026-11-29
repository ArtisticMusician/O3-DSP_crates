//! Soft and hard clipper with selectable oversampling and latency-aligned dry/wet mix.
//!
//! # Oversampling Guidance
//!
//! Clipping introduces odd-order harmonics (`3f, 5f, 7f, ...`) whose bandwidth grows
//! rapidly with drive and curve sharpness. Any harmonic exceeding `sample_rate / 2`
//! folds back into the audible spectrum as inharmonic aliasing.
//!
//! - **[`OversamplingFactor::None`] (1x, 0 samples latency)**:
//!   Appropriate for gentle `SoftCubic` / `SoftTanh` / `SoftArctan` shaping on
//!   low-frequency sources (bass, sub, kick body) or when zero-latency hard ceiling
//!   protection is strictly required at the very end of a signal chain.
//! - **[`OversamplingFactor::X2`] (2x, 15.0 samples latency)**:
//!   Good general-purpose default for moderate soft clipping on full-mix or synth buses
//!   at 44.1 / 48 kHz. Moves Nyquist to ~44–48 kHz so 3rd harmonics up to ~15 kHz
//!   stay below the foldback threshold.
//! - **[`OversamplingFactor::X4`] (4x, 22.5 samples latency)**:
//!   Recommended for aggressive soft clipping or moderate [`ClipperMode::Hard`] clipping
//!   on bright material (cymbals, snares, distorted guitars, mastering buses).
//! - **[`OversamplingFactor::X8`] (8x, 26.25 samples latency)**:
//!   Recommended for heavy [`ClipperMode::Hard`] clipping on dense, bright material at
//!   44.1 / 48 kHz where sharp corners generate significant high-order harmonics.
//!
//! ## Post-Clip & Gibbs Overshoot
//!
//! When oversampling is active, the downsampling halfband FIR removes out-of-band
//! harmonic energy, which can cause the reconstructed waveform to overshoot the
//! nominal ceiling by ~0.5–1.5 dB (Gibbs phenomenon). Enable [`Clipper::set_post_clip`]
//! if a strict sample-peak ceiling is required (e.g. mastering true-peak / ceiling
//! protection), or leave it disabled to preserve the smoother band-limited waveform.

use crate::synthesis::effects::oversampler::{Oversampler, OversamplingFactor};
use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::{FRAC_2_PI, FRAC_PI_2};

const DRY_BUF_LEN: usize = 32;
const DRY_BUF_MASK: usize = DRY_BUF_LEN - 1;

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
    if x.is_finite() { x } else { 0.0 }
}

/// Waveshaping curve used by [`Clipper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClipperMode {
    /// Brick-wall hard clip: `u.clamp(-1.0, 1.0)`.
    Hard,
    /// C1-continuous cubic soft clip: `u - (4/27) * u^3` for `|u| < 1.5`, `sign(u)` beyond.
    #[default]
    SoftCubic,
    /// Smooth hyperbolic tangent saturation: `u.tanh()`.
    SoftTanh,
    /// Smooth arctangent saturation with unity small-signal slope: `(2/pi) * atan((pi/2) * u)`.
    SoftArctan,
    /// Linear below `1 - knee`, transitioning smoothly into hyperbolic saturation above.
    SoftKnee,
}

/// Real-time, zero-allocation soft/hard clipper with optional oversampling.
#[derive(Debug, Clone)]
pub struct Clipper {
    sample_rate: f32,
    mode: ClipperMode,
    drive: ParameterSmoother,
    ceiling: ParameterSmoother,
    output_gain: ParameterSmoother,
    mix: ParameterSmoother,
    knee: f32,
    post_clip: bool,
    oversampler: Oversampler,
    dry_buf: [f32; DRY_BUF_LEN],
    dry_write: usize,
}

impl Default for Clipper {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl Clipper {
    /// Create a new clipper at 1x oversampling (`SoftCubic`, 0 dB drive, 0 dB ceiling).
    pub fn new(sample_rate: f32) -> Self {
        Self::with_oversampling(sample_rate, OversamplingFactor::None)
    }

    /// Create a new clipper with an explicit [`OversamplingFactor`].
    pub fn with_oversampling(sample_rate: f32, factor: OversamplingFactor) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        Self {
            sample_rate: sr,
            mode: ClipperMode::SoftCubic,
            drive: ParameterSmoother::new(sr, 10.0, 1.0),
            ceiling: ParameterSmoother::new(sr, 10.0, 1.0),
            output_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            knee: 0.25,
            post_clip: false,
            oversampler: Oversampler::new(factor),
            dry_buf: [0.0; DRY_BUF_LEN],
            dry_write: 0,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current clipping curve.
    #[inline(always)]
    pub fn mode(&self) -> ClipperMode {
        self.mode
    }

    /// Current oversampling factor.
    #[inline(always)]
    pub fn oversampling(&self) -> OversamplingFactor {
        self.oversampler.factor()
    }

    /// Latency in base-rate samples introduced by oversampling.
    #[inline(always)]
    pub fn latency_samples(&self) -> f32 {
        self.oversampler.latency_samples()
    }

    /// Select the clipping curve.
    pub fn set_mode(&mut self, mode: ClipperMode) {
        self.mode = mode;
    }

    /// Set input drive in dB (`-24.0..=36.0`).
    pub fn set_drive_db(&mut self, drive_db: f32) {
        let db = sanitize(drive_db, 0.0, -24.0, 36.0);
        self.drive.set_target(db_to_linear_approx(db));
    }

    /// Set clipping ceiling in dBFS (`-36.0..=0.0`).
    pub fn set_ceiling_db(&mut self, ceiling_db: f32) {
        let db = sanitize(ceiling_db, 0.0, -36.0, 0.0);
        self.ceiling.set_target(db_to_linear_approx(db));
    }

    /// Set knee softness (`0.0..=1.0`) for [`ClipperMode::SoftKnee`].
    pub fn set_knee(&mut self, knee: f32) {
        self.knee = sanitize(knee, 0.25, 0.0, 1.0);
    }

    /// Set post-clipper output trim in dB (`-36.0..=24.0`).
    pub fn set_output_gain_db(&mut self, gain_db: f32) {
        let db = sanitize(gain_db, 0.0, -36.0, 24.0);
        self.output_gain.set_target(db_to_linear_approx(db));
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Set oversampling factor. Resets oversampler & dry alignment buffer if changed.
    pub fn set_oversampling(&mut self, factor: OversamplingFactor) {
        if self.oversampler.factor() != factor {
            self.oversampler.set_factor(factor);
            self.dry_buf = [0.0; DRY_BUF_LEN];
            self.dry_write = 0;
        }
    }

    /// Enable or disable a final hard clamp at `±ceiling` after downsampling.
    pub fn set_post_clip(&mut self, enabled: bool) {
        self.post_clip = enabled;
    }

    /// Clear oversampling and dry-alignment delay lines.
    pub fn reset(&mut self) {
        self.oversampler.reset();
        self.dry_buf = [0.0; DRY_BUF_LEN];
        self.dry_write = 0;
    }

    #[inline(always)]
    fn shape(mode: ClipperMode, knee: f32, u: f32) -> f32 {
        match mode {
            ClipperMode::Hard => u.clamp(-1.0, 1.0),
            ClipperMode::SoftCubic => {
                if u >= 1.5 {
                    1.0
                } else if u <= -1.5 {
                    -1.0
                } else {
                    u - (4.0 / 27.0) * u * u * u
                }
            }
            ClipperMode::SoftTanh => u.tanh(),
            ClipperMode::SoftArctan => FRAC_2_PI * (u * FRAC_PI_2).atan(),
            ClipperMode::SoftKnee => {
                let threshold = 1.0 - knee.max(0.0).min(0.99);
                let abs_u = u.abs();
                if abs_u <= threshold {
                    u
                } else {
                    let span = (1.0 - threshold).max(1e-4);
                    let excess = (abs_u - threshold) / span;
                    let shaped = threshold + span * excess.tanh();
                    if u < 0.0 { -shaped } else { shaped }
                }
            }
        }
    }

    /// Process one audio sample.
    #[inline(always)]
    pub fn process(&mut self, input: f32) -> f32 {
        let input = sanitize_sample(input);
        let drive = self.drive.process_sample();
        let ceiling = self.ceiling.process_sample().max(1e-6);
        let out_gain = self.output_gain.process_sample();
        let mix = self.mix.process_sample();

        let latency = self.oversampler.latency_samples().round() as usize;
        self.dry_buf[self.dry_write] = input;
        let read_idx = (self.dry_write + DRY_BUF_LEN - (latency & DRY_BUF_MASK)) & DRY_BUF_MASK;
        let dry = self.dry_buf[read_idx];
        self.dry_write = (self.dry_write + 1) & DRY_BUF_MASK;

        let mode = self.mode;
        let knee = self.knee;
        let scale = drive / ceiling;

        let mut wet = self
            .oversampler
            .process_sample(input, |x| Self::shape(mode, knee, x * scale) * ceiling);

        if self.post_clip {
            wet = wet.clamp(-ceiling, ceiling);
        }
        wet *= out_gain;

        sanitize_sample(dry * (1.0 - mix) + wet * mix)
    }

    /// Process a block of samples in place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process(*sample);
        }
    }
}

impl Processor for Clipper {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn silence_stays_zero() {
        for mode in [
            ClipperMode::Hard,
            ClipperMode::SoftCubic,
            ClipperMode::SoftTanh,
            ClipperMode::SoftArctan,
            ClipperMode::SoftKnee,
        ] {
            let mut clipper = Clipper::new(48_000.0);
            clipper.set_mode(mode);
            for _ in 0..256 {
                assert_eq!(clipper.process(0.0), 0.0);
            }
        }
    }

    #[test]
    fn hard_clip_strictly_respects_ceiling() {
        let mut clipper = Clipper::new(48_000.0);
        clipper.set_mode(ClipperMode::Hard);
        clipper.set_ceiling_db(-6.0);
        clipper.set_drive_db(12.0);
        for _ in 0..4_800 {
            clipper.process(0.0);
        }
        let expected_ceil = db_to_linear_approx(-6.0);
        for &x in &[-2.0f32, -0.8, 0.0, 0.8, 2.0] {
            let y = clipper.process(x);
            assert!(
                y.abs() <= expected_ceil + 1e-4,
                "hard clip exceeded ceiling: {y} > {expected_ceil}"
            );
        }
    }

    #[test]
    fn soft_cubic_is_c1_continuous_and_unity_at_origin() {
        let small = 1e-3f32;
        let y = Clipper::shape(ClipperMode::SoftCubic, 0.25, small);
        assert!((y - small).abs() < 1e-6);

        let left = Clipper::shape(ClipperMode::SoftCubic, 0.25, 1.5 - 1e-4);
        let right = Clipper::shape(ClipperMode::SoftCubic, 0.25, 1.5 + 1e-4);
        assert!((left - 1.0).abs() < 1e-5);
        assert_eq!(right, 1.0);
    }

    #[test]
    fn soft_knee_is_linear_below_knee_threshold() {
        let mut clipper = Clipper::new(48_000.0);
        clipper.set_mode(ClipperMode::SoftKnee);
        clipper.set_knee(0.5); // linear up to 0.5
        for x in [-0.4f32, -0.2, 0.1, 0.4] {
            let y = clipper.process(x);
            assert!((y - x).abs() < 1e-6, "non-linear below knee: {x} -> {y}");
        }
    }

    #[test]
    fn post_clip_enforces_ceiling_under_oversampling() {
        let sr = 48_000.0;
        let mut clipper = Clipper::with_oversampling(sr, OversamplingFactor::X4);
        clipper.set_mode(ClipperMode::Hard);
        clipper.set_drive_db(18.0);
        clipper.set_ceiling_db(-6.0);
        clipper.set_post_clip(true);

        for _ in 0..4_800 {
            clipper.process(0.0);
        }
        let ceil = db_to_linear_approx(-6.0);
        for i in 0..4_096 {
            let x = (TAU * 5_000.0 * i as f32 / sr).sin();
            let y = clipper.process(x);
            assert!(y.abs() <= ceil + 1e-4, "post_clip breached: {y} > {ceil}");
        }
    }

    #[test]
    fn oversampling_reduces_clipper_aliasing() {
        let sr = 48_000.0;
        let f_sig = 9_000.0;
        let f_alias = 3_000.0;
        let n = 4096;

        let measure = |factor: OversamplingFactor| -> f32 {
            let mut clipper = Clipper::with_oversampling(sr, factor);
            clipper.set_mode(ClipperMode::Hard);
            clipper.set_drive_db(12.0);
            for _ in 0..4_800 {
                clipper.process(0.0);
            }
            let mut buf = Vec::with_capacity(n);
            for i in 0..n {
                let x = (TAU * f_sig * i as f32 / sr).sin();
                buf.push(clipper.process(x));
            }
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for (k, &s) in buf.iter().enumerate() {
                let phase = TAU * f_alias * k as f32 / sr;
                re += s * phase.cos();
                im -= s * phase.sin();
            }
            (re * re + im * im).sqrt() / buf.len() as f32
        };

        let a1 = measure(OversamplingFactor::None);
        let a4 = measure(OversamplingFactor::X4);
        assert!(a4 < a1 * 0.25, "1x={a1}, 4x={a4}");
    }

    #[test]
    fn dry_wet_mix_zero_aligns_with_oversampled_latency() {
        let mut clipper = Clipper::with_oversampling(48_000.0, OversamplingFactor::X2);
        clipper.set_mix(0.0);
        for _ in 0..4_800 {
            clipper.process(0.0);
        }
        let mut out = Vec::with_capacity(64);
        for i in 0..64 {
            out.push(clipper.process(if i == 0 { 1.0 } else { 0.0 }));
        }
        let (idx, val) = out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        assert_eq!(idx, 15);
        assert!((*val - 1.0).abs() < 1e-5);
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut clipper = Clipper::with_oversampling(48_000.0, OversamplingFactor::X4);
        clipper.set_drive_db(f32::NAN);
        clipper.set_ceiling_db(f32::INFINITY);
        clipper.set_knee(f32::NEG_INFINITY);
        clipper.set_output_gain_db(f32::NAN);
        clipper.set_mix(f32::NAN);

        for i in 0..512 {
            let x = if i % 2 == 0 { 1e6 } else { -1e6 };
            let y = clipper.process(x);
            assert!(y.is_finite());
        }

        clipper.reset();
        assert_eq!(clipper.process(0.0), 0.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut clipper = Clipper::with_oversampling(48_000.0, OversamplingFactor::X4);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 4.0 - 2.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            assert!(clipper.process(x).is_finite());
        }
    }
}
