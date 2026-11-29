//! Unified Fringe DSP Rig.
//!
//! Combines all five unconventional Fringe filters ([`KalmanAudioFilter`],
//! [`BilateralAudioFilter`], [`SavitzkyGolay7Point`], [`ParticleAudioFilter`], and
//! [`SobelScharrFilter`]) into a single zero-allocation, real-time-safe rig with both
//! typed ([`FringeFilterSelect`]) and numeric (`usize`) dispatch.

use super::bilateral_filter::BilateralAudioFilter;
use super::kalman_filter::KalmanAudioFilter;
use super::particle_filter::ParticleAudioFilter;
use super::savitzky_golay::SavitzkyGolay7Point;
use super::sobel_scharr::{GradientOperator, SobelScharrFilter};

/// Typed selector for [`UniqueDspRig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FringeFilterSelect {
    #[default]
    Kalman = 0,
    Bilateral = 1,
    SavitzkyGolay = 2,
    Particle = 3,
    SobelScharr = 4,
    Bypass = 5,
}

/// Real-time, zero-allocation multi-mode Fringe DSP rig.
#[derive(Debug, Clone)]
pub struct UniqueDspRig {
    pub kalman: KalmanAudioFilter,
    pub bilateral: BilateralAudioFilter<7>,
    pub sg_smooth: SavitzkyGolay7Point,
    pub particle: ParticleAudioFilter<64>,
    pub sobel_scharr: SobelScharrFilter,
}

impl Default for UniqueDspRig {
    fn default() -> Self {
        Self::new()
    }
}

impl UniqueDspRig {
    /// Construct a rig at `48_000.0` Hz with musical default parameters.
    pub fn new() -> Self {
        Self::with_sample_rate(48_000.0)
    }

    /// Construct a rig with an explicit sample rate.
    pub fn with_sample_rate(sample_rate: f32) -> Self {
        Self {
            kalman: KalmanAudioFilter::with_sample_rate(sample_rate, 0.01, 0.5),
            bilateral: BilateralAudioFilter::new(3.0, 0.1),
            sg_smooth: SavitzkyGolay7Point::new(),
            particle: ParticleAudioFilter::new(0.05, 0.08),
            sobel_scharr: SobelScharrFilter::new(sample_rate, GradientOperator::Scharr),
        }
    }

    /// Reset internal state across all five filters.
    pub fn reset(&mut self) {
        self.kalman.reset();
        self.bilateral.reset();
        self.sg_smooth.reset();
        self.particle.reset();
        self.sobel_scharr.reset();
    }

    /// Process one sample through the selected [`FringeFilterSelect`].
    #[inline]
    pub fn process_sample(&mut self, sample: f32, filter: FringeFilterSelect) -> f32 {
        match filter {
            FringeFilterSelect::Kalman => self.kalman.tick(sample),
            FringeFilterSelect::Bilateral => self.bilateral.tick(sample),
            FringeFilterSelect::SavitzkyGolay => self.sg_smooth.tick(sample),
            FringeFilterSelect::Particle => self.particle.tick(sample),
            FringeFilterSelect::SobelScharr => self.sobel_scharr.tick(sample),
            FringeFilterSelect::Bypass => {
                if sample.is_finite() {
                    sample
                } else {
                    0.0
                }
            }
        }
    }

    /// Process an entire block of mono audio data in place using a numeric selector:
    /// - `0`: [`KalmanAudioFilter`]
    /// - `1`: [`BilateralAudioFilter`]
    /// - `2`: [`SavitzkyGolay7Point`]
    /// - `3`: [`ParticleAudioFilter`]
    /// - `4`: [`SobelScharrFilter`]
    /// - `_`: Passthrough (sanitized)
    pub fn process_block(&mut self, buffer: &mut [f32], use_filter: usize) {
        let selector = match use_filter {
            0 => FringeFilterSelect::Kalman,
            1 => FringeFilterSelect::Bilateral,
            2 => FringeFilterSelect::SavitzkyGolay,
            3 => FringeFilterSelect::Particle,
            4 => FringeFilterSelect::SobelScharr,
            _ => FringeFilterSelect::Bypass,
        };
        self.process_block_selected(buffer, selector);
    }

    /// Process an entire block of mono audio data in place using [`FringeFilterSelect`].
    pub fn process_block_selected(&mut self, buffer: &mut [f32], filter: FringeFilterSelect) {
        for sample in buffer.iter_mut() {
            *sample = self.process_sample(*sample, filter);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn all_selectors_process_audio_cleanly() {
        let mut rig = UniqueDspRig::new();

        for mode in 0..=5usize {
            rig.reset();
            let mut buf: Vec<f32> = (0..512)
                .map(|i| (TAU * 330.0 * i as f32 / 48_000.0).sin() * 0.5)
                .collect();
            rig.process_block(&mut buf, mode);

            assert!(
                buf.iter().all(|s| s.is_finite()),
                "mode {mode} produced non-finite output"
            );
            let rms = (buf.iter().map(|s| s * s).sum::<f32>() / buf.len() as f32).sqrt();
            assert!(rms > 0.05, "mode {mode} produced near-silence: {rms}");
        }
    }

    #[test]
    fn handles_non_finite_samples_across_all_modes() {
        let mut rig = UniqueDspRig::new();
        for filter in [
            FringeFilterSelect::Kalman,
            FringeFilterSelect::Bilateral,
            FringeFilterSelect::SavitzkyGolay,
            FringeFilterSelect::Particle,
            FringeFilterSelect::SobelScharr,
            FringeFilterSelect::Bypass,
        ] {
            for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.25] {
                let y = rig.process_sample(x, filter);
                assert!(y.is_finite(), "non-finite output for {filter:?}");
            }
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut rig = UniqueDspRig::new();
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..2_048 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 251 == 7 { f32::NAN } else { r };
            assert!(rig.process_sample(x, FringeFilterSelect::Kalman).is_finite());
            assert!(rig.process_sample(x, FringeFilterSelect::Particle).is_finite());
        }
    }
}
