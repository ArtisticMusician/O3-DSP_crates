//! Control-thread impulse-response preparation.

use super::ConvolverError;

/// An owned impulse response with the usual preparation helpers.
///
/// A convolver only needs a slice. This type exists for the control thread: load a file, trim the
/// silent head and tail, normalise the peak, fade the edges, then hand [`Self::samples`] to a
/// convolver. Every transform works in place on the existing `Vec`, so it does not allocate after
/// construction.
///
/// # Musical notes
///
/// - Trimming removes leading silence, which reduces the convolver's latency budget and CPU cost
///   without changing the audible response.
/// - Peak normalisation is the safe default for IRs; energy normalisation is often better for
///   reverb tails, but is left to the caller because it changes the perceived level.
/// - A short fade at both ends prevents a click when the IR is truncated or looped.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImpulseResponse {
    samples: Vec<f32>,
}

impl ImpulseResponse {
    /// Wrap an existing sample vector.
    pub fn new(samples: Vec<f32>) -> Self {
        Self { samples }
    }

    /// Copy a slice into a new impulse response.
    pub fn from_slice(samples: &[f32]) -> Self {
        Self {
            samples: samples.to_vec(),
        }
    }

    /// An all-zero IR of `len` samples.
    pub fn silence(len: usize) -> Self {
        Self {
            samples: vec![0.0; len],
        }
    }

    /// A unit impulse at `index`, with all other samples zero.
    ///
    /// An out-of-range `index` leaves the IR silent; an empty IR stays empty.
    pub fn delta(len: usize, index: usize, amplitude: f32) -> Self {
        let mut samples = vec![0.0; len];
        if let Some(slot) = samples.get_mut(index) {
            *slot = amplitude;
        }
        Self { samples }
    }

    /// Build an IR by calling `generator` for every sample index.
    pub fn from_fn(len: usize, mut generator: impl FnMut(usize) -> f32) -> Self {
        Self {
            samples: (0..len).map(&mut generator).collect(),
        }
    }

    /// Number of samples.
    #[inline]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Whether the IR has no samples.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Read-only access, ready to pass to a convolver.
    #[inline]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Mutable access for custom preparation.
    #[inline]
    pub fn samples_mut(&mut self) -> &mut [f32] {
        &mut self.samples
    }

    /// Consume the wrapper and return the underlying vector.
    #[inline]
    pub fn into_vec(self) -> Vec<f32> {
        self.samples
    }

    /// Largest absolute sample, or zero for an empty IR.
    pub fn peak(&self) -> f32 {
        self.samples
            .iter()
            .fold(0.0f32, |peak, &sample| peak.max(sample.abs()))
    }

    /// Sum of squared samples.
    pub fn energy(&self) -> f32 {
        self.samples.iter().map(|&sample| sample * sample).sum()
    }

    /// Root-mean-square level, or zero for an empty IR.
    pub fn rms(&self) -> f32 {
        if self.samples.is_empty() {
            0.0
        } else {
            (self.energy() / self.samples.len() as f32).sqrt()
        }
    }

    /// Length in seconds at `sample_rate`.
    pub fn duration_seconds(&self, sample_rate: f32) -> f32 {
        if sample_rate > 0.0 {
            self.samples.len() as f32 / sample_rate
        } else {
            0.0
        }
    }

    /// Scale so the largest absolute sample equals `target_peak`.
    ///
    /// Returns the gain that was applied. A silent IR is left unchanged and reports a gain of
    /// `1.0`. A non-finite target is ignored for the same reason.
    pub fn normalize_peak(&mut self, target_peak: f32) -> f32 {
        let peak = self.peak();
        if peak <= 0.0 || !target_peak.is_finite() {
            return 1.0;
        }

        let gain = target_peak.max(0.0) / peak;
        for sample in self.samples.iter_mut() {
            *sample *= gain;
        }
        gain
    }

    /// Remove leading and trailing samples whose absolute value is at or below `threshold`.
    ///
    /// Returns the number of samples removed. If every sample is below the threshold the IR
    /// becomes empty. Non-finite samples are treated as signal rather than silence, so a NaN is
    /// not quietly trimmed away before [`Self::validate`] can report it.
    pub fn trim_silence(&mut self, threshold: f32) -> usize {
        let threshold = threshold.max(0.0);
        let original_len = self.samples.len();

        // A non-finite sample is not silence. Keeping it means `validate` can still catch it
        // instead of `trim_silence` quietly deleting the evidence.
        let first = self
            .samples
            .iter()
            .position(|&sample| !sample.is_finite() || sample.abs() > threshold);
        let Some(first) = first else {
            self.samples.clear();
            return original_len;
        };

        let last = self
            .samples
            .iter()
            .rposition(|&sample| !sample.is_finite() || sample.abs() > threshold)
            .unwrap_or(first);
        let new_len = last - first + 1;

        if first > 0 {
            self.samples.copy_within(first..(last + 1), 0);
        }
        self.samples.truncate(new_len);

        original_len - new_len
    }

    /// Apply a linear fade-in over the first `samples` samples.
    ///
    /// `samples` is clamped to the IR length. A one-sample fade silences that sample.
    pub fn fade_in(&mut self, samples: usize) {
        let length = samples.min(self.samples.len());
        if length == 0 {
            return;
        }
        if length == 1 {
            self.samples[0] = 0.0;
            return;
        }

        let denominator = (length - 1) as f32;
        for (index, sample) in self.samples[..length].iter_mut().enumerate() {
            *sample *= index as f32 / denominator;
        }
    }

    /// Apply a linear fade-out over the last `samples` samples.
    ///
    /// `samples` is clamped to the IR length. A one-sample fade silences that sample.
    pub fn fade_out(&mut self, samples: usize) {
        let length = samples.min(self.samples.len());
        if length == 0 {
            return;
        }
        if length == 1 {
            if let Some(last) = self.samples.last_mut() {
                *last = 0.0;
            }
            return;
        }

        let denominator = (length - 1) as f32;
        let start = self.samples.len() - length;
        for (offset, sample) in self.samples[start..].iter_mut().enumerate() {
            *sample *= (length - 1 - offset) as f32 / denominator;
        }
    }

    /// Subtract the mean, removing any DC offset.
    pub fn remove_dc(&mut self) {
        if self.samples.is_empty() {
            return;
        }

        let mean = self.samples.iter().sum::<f32>() / self.samples.len() as f32;
        for sample in self.samples.iter_mut() {
            *sample -= mean;
        }
    }

    /// Check that every sample is finite.
    ///
    /// Convolvers assume finite coefficients; a NaN in the IR would poison every later output.
    /// Call this after loading or generating an IR.
    pub fn validate(&self) -> Result<(), ConvolverError> {
        for (index, &sample) in self.samples.iter().enumerate() {
            if !sample.is_finite() {
                return Err(ConvolverError::NonFiniteSample { index });
            }
        }
        Ok(())
    }

    /// Whether every sample is finite.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.validate().is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32, tolerance: f32, context: &str) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{context}: {actual} vs {expected}"
        );
    }

    #[test]
    fn peak_energy_and_rms_are_measured_correctly() {
        let ir = ImpulseResponse::from_slice(&[0.5, -1.0, 0.25, -0.5]);
        assert_close(ir.peak(), 1.0, 1e-6, "peak");
        assert_close(ir.energy(), 1.5625, 1e-6, "energy");
        assert_close(ir.rms(), (1.5625f32 / 4.0).sqrt(), 1e-6, "rms");
    }

    #[test]
    fn an_empty_ir_reports_zero_levels() {
        let ir = ImpulseResponse::default();
        assert!(ir.is_empty());
        assert_eq!(ir.peak(), 0.0);
        assert_eq!(ir.energy(), 0.0);
        assert_eq!(ir.rms(), 0.0);
        assert_eq!(ir.duration_seconds(48_000.0), 0.0);
    }

    #[test]
    fn normalize_peak_scales_the_ir() {
        let mut ir = ImpulseResponse::from_slice(&[0.25, -0.5, 0.125]);
        let gain = ir.normalize_peak(1.0);
        assert_close(gain, 2.0, 1e-6, "gain");
        assert_close(ir.peak(), 1.0, 1e-6, "normalised peak");
        assert_close(ir.samples()[0], 0.5, 1e-6, "scaled sample");
    }

    #[test]
    fn normalizing_silence_is_a_no_op() {
        let mut ir = ImpulseResponse::silence(8);
        let gain = ir.normalize_peak(1.0);
        assert_eq!(gain, 1.0);
        assert!(ir.samples().iter().all(|&sample| sample == 0.0));
    }

    #[test]
    fn a_non_finite_normalisation_target_is_ignored() {
        let mut ir = ImpulseResponse::from_slice(&[0.5]);
        let gain = ir.normalize_peak(f32::NAN);
        assert_eq!(gain, 1.0);
        assert_eq!(ir.samples()[0], 0.5);
    }

    #[test]
    fn trim_silence_removes_both_edges() {
        let mut ir = ImpulseResponse::from_slice(&[0.0, 0.0, 0.5, -0.25, 0.0, 0.0]);
        let removed = ir.trim_silence(1e-6);
        assert_eq!(removed, 4);
        assert_eq!(ir.samples(), &[0.5, -0.25]);
    }

    #[test]
    fn trimming_an_all_silent_ir_empties_it() {
        let mut ir = ImpulseResponse::silence(16);
        let removed = ir.trim_silence(1e-6);
        assert_eq!(removed, 16);
        assert!(ir.is_empty());
    }

    #[test]
    fn trimming_does_not_hide_a_non_finite_sample() {
        let mut ir = ImpulseResponse::from_slice(&[0.0, f32::NAN, 0.0]);
        let removed = ir.trim_silence(1e-6);
        assert_eq!(removed, 2);
        assert_eq!(ir.len(), 1);
        assert!(ir.samples()[0].is_nan());
        assert!(ir.validate().is_err());
    }

    #[test]
    fn trimming_keeps_a_single_non_silent_sample() {
        let mut ir = ImpulseResponse::from_slice(&[0.0, 0.0, 0.75, 0.0]);
        let removed = ir.trim_silence(1e-6);
        assert_eq!(removed, 3);
        assert_eq!(ir.samples(), &[0.75]);
    }

    #[test]
    fn fade_in_starts_at_zero_and_reaches_unity() {
        let mut ir = ImpulseResponse::from_slice(&[1.0, 1.0, 1.0, 1.0, 1.0]);
        ir.fade_in(3);
        assert_eq!(ir.samples()[0], 0.0);
        assert_close(ir.samples()[1], 0.5, 1e-6, "middle");
        assert_close(ir.samples()[2], 1.0, 1e-6, "end of fade");
        assert_eq!(ir.samples()[3], 1.0);
        assert_eq!(ir.samples()[4], 1.0);
    }

    #[test]
    fn fade_out_ends_at_zero() {
        let mut ir = ImpulseResponse::from_slice(&[1.0, 1.0, 1.0, 1.0, 1.0]);
        ir.fade_out(3);
        assert_eq!(ir.samples()[0], 1.0);
        assert_eq!(ir.samples()[1], 1.0);
        assert_close(ir.samples()[2], 1.0, 1e-6, "start of fade");
        assert_close(ir.samples()[3], 0.5, 1e-6, "middle");
        assert_eq!(ir.samples()[4], 0.0);
    }

    #[test]
    fn fades_are_clamped_to_the_ir_length() {
        let mut ir = ImpulseResponse::from_slice(&[1.0, 1.0]);
        ir.fade_in(100);
        assert_eq!(ir.samples()[0], 0.0);
        assert_close(ir.samples()[1], 1.0, 1e-6, "last");

        let mut ir = ImpulseResponse::from_slice(&[1.0, 1.0]);
        ir.fade_out(100);
        assert_close(ir.samples()[0], 1.0, 1e-6, "first");
        assert_eq!(ir.samples()[1], 0.0);
    }

    #[test]
    fn remove_dc_centres_the_ir() {
        let mut ir = ImpulseResponse::from_slice(&[1.0, 2.0, 3.0, 4.0]);
        ir.remove_dc();
        let mean = ir.samples().iter().sum::<f32>() / ir.samples().len() as f32;
        assert!(mean.abs() < 1e-6, "mean after DC removal is {mean}");
    }

    #[test]
    fn validate_rejects_non_finite_samples() {
        let ir = ImpulseResponse::from_slice(&[0.0, f32::INFINITY, 0.0]);
        assert_eq!(
            ir.validate(),
            Err(ConvolverError::NonFiniteSample { index: 1 })
        );
        assert!(!ir.is_finite());

        let clean = ImpulseResponse::from_slice(&[0.0, 1.0, -1.0]);
        assert!(clean.validate().is_ok());
        assert!(clean.is_finite());
    }

    #[test]
    fn duration_uses_the_sample_rate() {
        let ir = ImpulseResponse::silence(48_000);
        assert_close(ir.duration_seconds(48_000.0), 1.0, 1e-6, "duration");
        assert_eq!(ir.duration_seconds(0.0), 0.0);
    }

    #[test]
    fn delta_places_one_non_zero_sample() {
        let ir = ImpulseResponse::delta(8, 3, 0.75);
        assert_eq!(ir.len(), 8);
        assert_eq!(ir.samples()[3], 0.75);
        assert_eq!(ir.energy(), 0.5625);

        let clamped = ImpulseResponse::delta(4, 100, 1.0);
        assert!(clamped.samples().iter().all(|&sample| sample == 0.0));
    }

    #[test]
    fn from_fn_builds_the_expected_ir() {
        let ir = ImpulseResponse::from_fn(5, |index| index as f32 * 0.5);
        assert_eq!(ir.samples(), &[0.0, 0.5, 1.0, 1.5, 2.0]);
    }

    #[test]
    fn samples_mut_allows_custom_editing() {
        let mut ir = ImpulseResponse::from_slice(&[0.0, 0.0]);
        ir.samples_mut()[1] = 1.0;
        assert_eq!(ir.samples(), &[0.0, 1.0]);
        assert_eq!(ir.into_vec(), vec![0.0, 1.0]);
    }

    #[test]
    fn randomized_ir_metrics_stay_finite() {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let ir = ImpulseResponse::from_fn(256, |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0
        });
        assert!(ir.validate().is_ok());
        assert!(ir.peak().is_finite() && ir.rms().is_finite() && ir.energy().is_finite());
    }
}
