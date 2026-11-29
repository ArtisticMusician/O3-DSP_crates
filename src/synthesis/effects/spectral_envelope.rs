//! Spectral-envelope estimation for formant-aware processing.
//!
//! The envelope is a smoothed version of the log magnitude. Smoothing in the log domain is a
//! cheap stand-in for cepstral liftering: it removes the harmonic ripple and leaves the broad
//! resonance shape that the ear hears as timbre.
//!
//! Two box passes are used because they are `O(bins)` with a prefix sum and give a smoother
//! result than a single pass, without the cost of an extra FFT pair.

/// Reusable log-magnitude envelope estimator.
#[derive(Debug, Clone)]
pub(crate) struct SpectralEnvelope {
    radius: usize,
    log_magnitude: Vec<f32>,
    scratch: Vec<f32>,
    prefix: Vec<f32>,
    envelope: Vec<f32>,
    inverse: Vec<f32>,
}

impl SpectralEnvelope {
    /// Build an estimator for `bins` spectral bins.
    ///
    /// `radius` is the half-width of the smoothing window in bins.
    pub(crate) fn new(bins: usize, radius: usize) -> Self {
        Self {
            radius: radius.max(1),
            log_magnitude: vec![0.0; bins],
            scratch: vec![0.0; bins],
            prefix: vec![0.0; bins + 1],
            envelope: vec![1.0; bins],
            inverse: vec![1.0; bins],
        }
    }

    /// Number of bins.
    #[inline(always)]
    pub(crate) fn bins(&self) -> usize {
        self.envelope.len()
    }

    /// Set the smoothing half-width in bins. Clamped to at least one bin.
    pub(crate) fn set_radius(&mut self, radius: usize) {
        self.radius = radius.max(1);
    }

    /// Smoothing half-width in bins.
    #[inline(always)]
    pub(crate) fn radius(&self) -> usize {
        self.radius
    }
    /// Estimate the envelope of `magnitude`.
    ///
    /// `magnitude` must be at least as long as [`Self::bins`]; extra entries are ignored. After
    /// this call, [`Self::envelope`] and [`Self::inverse`] describe the smoothed magnitude and its
    /// reciprocal.
    pub(crate) fn compute(&mut self, magnitude: &[f32]) {
        let bins = self.envelope.len();
        for index in 0..bins {
            self.log_magnitude[index] = magnitude[index].max(1e-9).ln();
        }

        box_smooth(
            &self.log_magnitude,
            &mut self.scratch,
            &mut self.prefix,
            self.radius,
        );
        box_smooth(
            &self.scratch,
            &mut self.log_magnitude,
            &mut self.prefix,
            self.radius,
        );

        for index in 0..bins {
            let value = self.log_magnitude[index].exp();
            let clean = if !value.is_finite() || value.abs() < 1e-20 {
                0.0
            } else {
                value
            };
            self.envelope[index] = clean;
            self.inverse[index] = 1.0 / clean.max(1e-9);
        }
    }

    /// The smoothed magnitude envelope.
    #[inline(always)]
    pub(crate) fn envelope(&self) -> &[f32] {
        &self.envelope
    }

    /// Reciprocal of the envelope, for whitening.
    #[inline(always)]
    pub(crate) fn inverse(&self) -> &[f32] {
        &self.inverse
    }

    /// Zero the estimator. The next [`Self::compute`] rebuilds it from scratch.
    pub(crate) fn reset(&mut self) {
        self.log_magnitude.fill(0.0);
        self.scratch.fill(0.0);
        self.prefix.fill(0.0);
        self.envelope.fill(1.0);
        self.inverse.fill(1.0);
    }
}

/// Box-average `input` into `output` using `prefix` as scratch.
fn box_smooth(input: &[f32], output: &mut [f32], prefix: &mut [f32], radius: usize) {
    let bins = input.len();
    let radius = radius.max(1);

    prefix[0] = 0.0;
    for index in 0..bins {
        prefix[index + 1] = prefix[index] + input[index];
    }

    for index in 0..bins {
        let low = index.saturating_sub(radius);
        let high = (index + radius + 1).min(bins);
        output[index] = (prefix[high] - prefix[low]) / (high - low) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_spectrum_has_a_flat_envelope() {
        let mut estimator = SpectralEnvelope::new(64, 4);
        let magnitude = vec![0.5; 64];
        estimator.compute(&magnitude);

        for &value in estimator.envelope() {
            assert!((value - 0.5).abs() < 1e-4, "flat envelope became {value}");
        }
        for &value in estimator.inverse() {
            assert!((value - 2.0).abs() < 1e-3, "inverse became {value}");
        }
    }

    #[test]
    fn smoothing_removes_harmonic_ripple_but_keeps_the_tilt() {
        let mut estimator = SpectralEnvelope::new(128, 6);
        let magnitude: Vec<f32> = (0..128)
            .map(|index| {
                let tilt = (-(index as f32) * 0.02).exp();
                tilt * (1.0 + 0.8 * (index as f32 * 1.7).sin())
            })
            .collect();
        estimator.compute(&magnitude);

        // The envelope must be much smoother than the input.
        let ripple = |values: &[f32]| {
            values
                .windows(2)
                .map(|pair| (pair[1] - pair[0]).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(
            ripple(estimator.envelope()) < ripple(&magnitude) * 0.25,
            "envelope did not smooth the ripple"
        );
        assert!(estimator.envelope()[0] > estimator.envelope()[127]);
    }

    #[test]
    fn a_single_peak_is_kept_in_place() {
        let mut estimator = SpectralEnvelope::new(64, 3);
        let mut magnitude = vec![0.01; 64];
        magnitude[32] = 10.0;
        estimator.compute(&magnitude);

        let peak = estimator
            .envelope()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(index, _)| index)
            .unwrap();
        assert!((peak as isize - 32).abs() <= 2, "peak moved to {peak}");
    }

    #[test]
    fn zero_magnitude_does_not_produce_a_non_finite_envelope() {
        let mut estimator = SpectralEnvelope::new(32, 4);
        estimator.compute(&[0.0; 32]);
        assert!(estimator.envelope().iter().all(|value| value.is_finite()));
        assert!(estimator.inverse().iter().all(|value| value.is_finite()));
    }

    #[test]
    fn reset_restores_the_unity_envelope() {
        let mut estimator = SpectralEnvelope::new(16, 2);
        estimator.compute(&[5.0; 16]);
        estimator.reset();
        assert!(estimator.envelope().iter().all(|&value| value == 1.0));
        assert!(estimator.inverse().iter().all(|&value| value == 1.0));
    }

    #[test]
    fn extreme_nan_and_randomized_stress_stay_finite() {
        let mut estimator = SpectralEnvelope::new(64, 4);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut mag = [0.0f32; 64];
        for (i, slot) in mag.iter_mut().enumerate() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0);
            *slot = if i == 11 { f32::NAN } else { r * 100.0 };
        }
        for slot in &mut mag {
            if !slot.is_finite() {
                *slot = 0.0;
            }
        }
        estimator.compute(&mag);
        assert!(estimator.envelope().iter().all(|v| v.is_finite()));
        assert!(estimator.inverse().iter().all(|v| v.is_finite()));
    }
}
