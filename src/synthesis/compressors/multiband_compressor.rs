//! Multiband compressor built on the existing Linkwitz-Riley crossover.
//!
//! The input is split into two to four bands with a serial Linkwitz-Riley cascade. Each band has
//! its own stereo-linked compressor, so a loud kick only ducks the low band while a bright snare
//! only touches the high bands. Summing the processed bands reconstructs the signal with the
//! dynamics applied per band.
//!
//! # Stereo
//!
//! Each band's detector uses both channels and the same gain is applied to both, so the stereo
//! image does not wander when one channel is louder.
//!
//! # Allocation
//!
//! Crossovers and band state are allocated by the constructor.
//! [`MultibandCompressor::process_sample`] and [`MultibandCompressor::process_block`] are
//! allocation-free.

use crate::synthesis::filters::{CrossoverOrder, LinkwitzRileyCrossover};
use crate::synthesis::utils::ParameterSmoother;

#[inline(always)]
fn sanitize_sample(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-20 { 0.0 } else { x }
}
use crate::synthesis::math_utils::{
    db_to_linear_approx, linear_to_db_approx,
};

/// Maximum number of bands.
pub const MAX_MULTIBAND_BANDS: usize = 4;
/// Minimum number of bands.
pub const MIN_MULTIBAND_BANDS: usize = 2;

/// One band's feed-forward compressor.
#[derive(Debug, Clone)]
struct BandCompressor {
    threshold_db: f32,
    ratio_slope: f32,
    knee_half_db: f32,
    knee_inv: f32,
    attack_coef: f32,
    release_coef: f32,
    rms_coef: f32,
    rms_state: f32,
    envelope_db: f32,
    makeup_smoother: ParameterSmoother,
    enabled: bool,
}

impl BandCompressor {
    fn new(sample_rate: f32) -> Self {
        let mut compressor = Self {
            threshold_db: -18.0,
            ratio_slope: 0.75,
            knee_half_db: 0.0,
            knee_inv: 0.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            rms_coef: 0.0,
            rms_state: 0.0,
            envelope_db: 0.0,
            makeup_smoother: ParameterSmoother::new(sample_rate, 10.0, 1.0),
            enabled: true,
        };
        compressor.set_attack_ms(sample_rate, 10.0);
        compressor.set_release_ms(sample_rate, 120.0);
        compressor.set_rms_window_ms(sample_rate, 10.0);
        compressor.set_knee_db(6.0);
        compressor
    }

    fn set_attack_ms(&mut self, sample_rate: f32, ms: f32) {
        self.attack_coef = (-1.0 / ((ms * 0.001).max(1e-5) * sample_rate)).exp();
    }

    fn set_release_ms(&mut self, sample_rate: f32, ms: f32) {
        self.release_coef = (-1.0 / ((ms * 0.001).max(1e-5) * sample_rate)).exp();
    }

    fn set_rms_window_ms(&mut self, sample_rate: f32, ms: f32) {
        self.rms_coef = (-1.0 / ((ms * 0.001).max(1e-5) * sample_rate)).exp();
    }

    fn set_ratio(&mut self, ratio: f32) {
        // `f32::clamp` passes NaN through, and one NaN ratio latches the band to silence;
        // `max`/`min` drop it instead.
        let ratio = ratio.max(1.0).min(100.0);
        self.ratio_slope = 1.0 - 1.0 / ratio;
    }

    fn set_knee_db(&mut self, knee_db: f32) {
        let width = knee_db.max(0.0);
        if width < 1e-5 {
            self.knee_half_db = 0.0;
            self.knee_inv = 0.0;
        } else {
            self.knee_half_db = width * 0.5;
            self.knee_inv = 1.0 / (2.0 * width);
        }
    }

    fn reset(&mut self) {
        self.rms_state = 0.0;
        self.envelope_db = 0.0;
        self.makeup_smoother.snap();
    }

    #[inline(always)]
    fn gain_reduction_db(&self) -> f32 {
        self.envelope_db
    }

    #[inline(always)]
    fn process(&mut self, left: f32, right: f32) -> (f32, f32) {
        if !self.enabled {
            return (left, right);
        }

        let power = 0.5 * (left * left + right * right);
        self.rms_state =
            flush_denormal(self.rms_coef * self.rms_state + (1.0 - self.rms_coef) * power);
        let level_db = linear_to_db_approx(self.rms_state.sqrt());
        let over = level_db - self.threshold_db;

        let target_db = if self.knee_half_db > 0.0 {
            if over > self.knee_half_db {
                over * self.ratio_slope
            } else if over > -self.knee_half_db {
                let x = over + self.knee_half_db;
                self.ratio_slope * x * x * self.knee_inv
            } else {
                0.0
            }
        } else if over > 0.0 {
            over * self.ratio_slope
        } else {
            0.0
        };

        let coefficient = if target_db > self.envelope_db {
            self.attack_coef
        } else {
            self.release_coef
        };
        self.envelope_db = flush_denormal(
            coefficient * self.envelope_db + (1.0 - coefficient) * target_db,
        );

        let makeup = self.makeup_smoother.process_sample();
        let gain = db_to_linear_approx(-self.envelope_db) * makeup;
        (left * gain, right * gain)
    }
}

/// One channel's serial Linkwitz-Riley band splitter.
#[derive(Debug, Clone)]
struct BandSplitter {
    crossovers: Vec<LinkwitzRileyCrossover>,
}

impl BandSplitter {
    fn new(sample_rate: f32, frequencies: &[f32]) -> Self {
        let crossovers = frequencies
            .iter()
            .map(|&frequency| {
                LinkwitzRileyCrossover::new(sample_rate, frequency, CrossoverOrder::Fourth)
            })
            .collect();
        Self { crossovers }
    }

    #[inline(always)]
    fn split_into(&mut self, input: f32, output: &mut [f32; MAX_MULTIBAND_BANDS]) {
        let mut rest = input;
        for (index, crossover) in self.crossovers.iter_mut().enumerate() {
            let (low, high) = crossover.process(rest);
            output[index] = low;
            rest = high;
        }
        output[self.crossovers.len()] = rest;
    }

    fn reset(&mut self) {
        for crossover in &mut self.crossovers {
            crossover.reset();
        }
    }
}

/// A two- to four-band stereo compressor.
#[derive(Debug, Clone)]
pub struct MultibandCompressor {
    sample_rate: f32,
    band_count: usize,
    left: BandSplitter,
    right: BandSplitter,
    bands: [BandCompressor; MAX_MULTIBAND_BANDS],
}

impl Default for MultibandCompressor {
    fn default() -> Self {
        Self::new(48_000.0, 3)
    }
}

impl MultibandCompressor {
    /// Build a compressor with `band_count` bands and default crossovers.
    ///
    /// `band_count` is clamped to `2..=4`.
    pub fn new(sample_rate: f32, band_count: usize) -> Self {
        let band_count = band_count.clamp(MIN_MULTIBAND_BANDS, MAX_MULTIBAND_BANDS);
        let frequencies = default_crossovers(band_count);
        Self::with_crossovers(sample_rate, &frequencies[..band_count - 1])
    }

    /// Build a compressor from explicit crossover frequencies.
    ///
    /// The number of bands is `frequencies.len() + 1`, clamped to `2..=4`. Frequencies should be
    /// increasing; each crossover clamps itself to a safe range.
    pub fn with_crossovers(sample_rate: f32, frequencies: &[f32]) -> Self {
        // A band needs a crossover below it. With no frequencies the default two-band split is
        // used, so the reported band count always matches the bands that actually receive audio.
        let defaults = default_crossovers(MIN_MULTIBAND_BANDS);
        let frequencies = if frequencies.is_empty() {
            &defaults[..MIN_MULTIBAND_BANDS - 1]
        } else {
            frequencies
        };
        let band_count = (frequencies.len() + 1).clamp(MIN_MULTIBAND_BANDS, MAX_MULTIBAND_BANDS);
        let usable = &frequencies[..(band_count - 1).min(frequencies.len())];
        let mut bands = [
            BandCompressor::new(sample_rate),
            BandCompressor::new(sample_rate),
            BandCompressor::new(sample_rate),
            BandCompressor::new(sample_rate),
        ];
        for band in bands.iter_mut().take(band_count) {
            band.set_ratio(3.0);
        }

        Self {
            sample_rate,
            band_count,
            left: BandSplitter::new(sample_rate, usable),
            right: BandSplitter::new(sample_rate, usable),
            bands,
        }
    }

    /// Number of bands.
    #[inline(always)]
    pub fn band_count(&self) -> usize {
        self.band_count
    }

    /// Sample rate.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current crossover frequency for crossover `index`.
    pub fn crossover_frequency(&self, index: usize) -> Option<f32> {
        self.left
            .crossovers
            .get(index)
            .map(|crossover| crossover.frequency())
    }

    /// Set a crossover frequency (smoothed by the underlying crossover).
    pub fn set_crossover_frequency(&mut self, index: usize, frequency_hz: f32) {
        if let Some(crossover) = self.left.crossovers.get_mut(index) {
            crossover.set_frequency(frequency_hz);
        }
        if let Some(crossover) = self.right.crossovers.get_mut(index) {
            crossover.set_frequency(frequency_hz);
        }
    }

    /// Set the threshold for one band.
    pub fn set_band_threshold_db(&mut self, band: usize, threshold_db: f32) {
        if let Some(compressor) = self.bands.get_mut(band) {
            compressor.threshold_db = threshold_db.max(-144.0).min(24.0);
        }
    }

    /// Set the ratio for one band.
    pub fn set_band_ratio(&mut self, band: usize, ratio: f32) {
        if let Some(compressor) = self.bands.get_mut(band) {
            compressor.set_ratio(ratio);
        }
    }

    /// Set the attack time for one band.
    pub fn set_band_attack_ms(&mut self, band: usize, ms: f32) {
        if let Some(compressor) = self.bands.get_mut(band) {
            compressor.set_attack_ms(self.sample_rate, ms);
        }
    }

    /// Set the release time for one band.
    pub fn set_band_release_ms(&mut self, band: usize, ms: f32) {
        if let Some(compressor) = self.bands.get_mut(band) {
            compressor.set_release_ms(self.sample_rate, ms);
        }
    }

    /// Set the soft-knee width for one band.
    pub fn set_band_knee_db(&mut self, band: usize, knee_db: f32) {
        if let Some(compressor) = self.bands.get_mut(band) {
            compressor.set_knee_db(knee_db);
        }
    }

    /// Set the makeup gain for one band.
    pub fn set_band_makeup_db(&mut self, band: usize, makeup_db: f32) {
        if let Some(compressor) = self.bands.get_mut(band) {
            compressor
                .makeup_smoother
                .set_target(db_to_linear_approx(makeup_db.max(-48.0).min(48.0)));
        }
    }

    /// Enable or bypass one band.
    pub fn set_band_enabled(&mut self, band: usize, enabled: bool) {
        if let Some(compressor) = self.bands.get_mut(band) {
            compressor.enabled = enabled;
        }
    }

    /// Set the threshold for every band.
    pub fn set_all_thresholds_db(&mut self, threshold_db: f32) {
        for band in 0..self.band_count {
            self.set_band_threshold_db(band, threshold_db);
        }
    }

    /// Set the ratio for every band.
    pub fn set_all_ratios(&mut self, ratio: f32) {
        for band in 0..self.band_count {
            self.set_band_ratio(band, ratio);
        }
    }

    /// Set the attack time for every band.
    pub fn set_all_attack_ms(&mut self, ms: f32) {
        for band in 0..self.band_count {
            self.set_band_attack_ms(band, ms);
        }
    }

    /// Set the release time for every band.
    pub fn set_all_release_ms(&mut self, ms: f32) {
        for band in 0..self.band_count {
            self.set_band_release_ms(band, ms);
        }
    }

    /// Current gain reduction for one band, in positive dB.
    pub fn band_gain_reduction_db(&self, band: usize) -> f32 {
        self.bands
            .get(band)
            .map(BandCompressor::gain_reduction_db)
            .unwrap_or(0.0)
    }

    /// Clear crossover and detector state.
    pub fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
        for band in &mut self.bands {
            band.reset();
        }
    }

    /// Process one stereo sample.
    #[inline]
    pub fn process_sample(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let mut left_bands = [0.0; MAX_MULTIBAND_BANDS];
        let mut right_bands = [0.0; MAX_MULTIBAND_BANDS];
        self.left.split_into(left, &mut left_bands);
        self.right.split_into(right, &mut right_bands);

        let mut output_left = 0.0;
        let mut output_right = 0.0;
        for band in 0..self.band_count {
            let (band_left, band_right) =
                self.bands[band].process(left_bands[band], right_bands[band]);
            output_left += band_left;
            output_right += band_right;
        }
        (sanitize_sample(output_left), sanitize_sample(output_right))
    }

    /// Process a stereo block in place.
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (left_sample, right_sample) in left.iter_mut().zip(right.iter_mut()) {
            let (out_left, out_right) = self.process_sample(*left_sample, *right_sample);
            *left_sample = out_left;
            *right_sample = out_right;
        }
    }
}

fn default_crossovers(band_count: usize) -> [f32; MAX_MULTIBAND_BANDS - 1] {
    match band_count {
        2 => [1_000.0, 0.0, 0.0],
        3 => [300.0, 3_000.0, 0.0],
        _ => [200.0, 1_000.0, 5_000.0],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn sine(frequency: f32, sample_rate: f32, length: usize, amplitude: f32) -> Vec<f32> {
        (0..length)
            .map(|index| amplitude * (TAU * frequency * index as f32 / sample_rate).sin())
            .collect()
    }

    fn rms(signal: &[f32]) -> f32 {
        if signal.is_empty() {
            return 0.0;
        }
        (signal.iter().map(|value| value * value).sum::<f32>() / signal.len() as f32).sqrt()
    }

    fn run(
        compressor: &mut MultibandCompressor,
        left: &[f32],
        right: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let mut output_left = vec![0.0; left.len()];
        let mut output_right = vec![0.0; right.len()];
        for index in 0..left.len() {
            let (l, r) = compressor.process_sample(left[index], right[index]);
            output_left[index] = l;
            output_right[index] = r;
        }
        (output_left, output_right)
    }

    #[test]
    fn the_default_knee_is_a_six_db_soft_knee() {
        let compressor = BandCompressor::new(48_000.0);
        assert_eq!(compressor.knee_half_db, 3.0);
        // The knee curve needs `1 / (2 * width)`, i.e. `1 / (4 * half-width)`. A doubled
        // coefficient makes the gain reduction *fall* as the level rises through the knee's upper
        // half, which is a 2 dB gain step on a signal hovering at threshold + 3 dB.
        assert!(
            (compressor.knee_inv - 1.0 / (4.0 * compressor.knee_half_db)).abs() < 1e-7,
            "knee coefficient {} does not match a {} dB knee",
            compressor.knee_inv,
            2.0 * compressor.knee_half_db
        );
    }

    #[test]
    fn the_gain_reduction_curve_is_continuous_across_the_knee() {
        let compressor = BandCompressor::new(48_000.0);
        let slope = compressor.ratio_slope;
        let half = compressor.knee_half_db;
        let knee = |over: f32| slope * (over + half) * (over + half) * compressor.knee_inv;

        assert!(knee(-half).abs() < 1e-5, "the knee does not start at zero");
        assert!(
            (knee(half) - half * slope).abs() < 1e-5,
            "the knee does not meet the hard-knee line: {} vs {}",
            knee(half),
            half * slope
        );
        assert!(knee(0.0) < knee(half), "gain reduction falls inside the knee");
    }

    #[test]
    fn an_empty_crossover_list_still_splits_into_live_bands() {
        let sample_rate = 48_000.0;
        let input = sine(100.0, sample_rate, 8_192, 0.5);
        let mut compressor = MultibandCompressor::with_crossovers(sample_rate, &[]);
        compressor.set_all_ratios(1.0);

        assert_eq!(compressor.band_count(), 2);
        assert!(
            compressor.crossover_frequency(0).is_some(),
            "the second band has no crossover and receives no audio"
        );
        let (left, _) = run(&mut compressor, &input, &input);
        assert!(
            (rms(&left[1_024..]) - rms(&input[1_024..])).abs() < 0.02,
            "the second band is silent: {} vs {}",
            rms(&left[1_024..]),
            rms(&input[1_024..])
        );
    }

    #[test]
    fn silence_stays_silent() {
        let mut compressor = MultibandCompressor::new(48_000.0, 3);
        let (left, right) = run(&mut compressor, &[0.0; 4_096], &[0.0; 4_096]);
        assert!(left.iter().all(|sample| *sample == 0.0));
        assert!(right.iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn a_bypassed_compressor_reconstructs_the_signal() {
        let sample_rate = 48_000.0;
        let input = sine(440.0, sample_rate, 8_192, 0.25);
        let mut compressor = MultibandCompressor::new(sample_rate, 3);
        compressor.set_all_ratios(1.0);
        compressor.set_all_thresholds_db(0.0);

        let (left, right) = run(&mut compressor, &input, &input);
        let start = 1_024;
        assert!(
            (rms(&left[start..]) - rms(&input[start..])).abs() < 0.02,
            "bypass changed the level: {} vs {}",
            rms(&left[start..]),
            rms(&input[start..])
        );
        assert!(
            (rms(&right[start..]) - rms(&input[start..])).abs() < 0.02,
            "bypass changed the right level"
        );
        assert!(left.iter().all(|sample| sample.is_finite()));
        assert!(right.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn a_loud_low_tone_is_compressed_in_the_low_band() {
        let sample_rate = 48_000.0;
        let input = sine(100.0, sample_rate, 48_000, 0.8);
        let mut compressor = MultibandCompressor::new(sample_rate, 3);
        compressor.set_all_ratios(1.0);
        compressor.set_band_ratio(0, 10.0);
        compressor.set_band_threshold_db(0, -30.0);
        compressor.set_band_attack_ms(0, 1.0);
        compressor.set_band_release_ms(0, 50.0);

        let (left, _) = run(&mut compressor, &input, &input);
        assert!(
            compressor.band_gain_reduction_db(0) > 6.0,
            "low band only reduced by {} dB",
            compressor.band_gain_reduction_db(0)
        );
        assert!(
            compressor.band_gain_reduction_db(2) < 0.5,
            "high band was pulled down by {} dB",
            compressor.band_gain_reduction_db(2)
        );
        assert!(rms(&left[24_000..]) < rms(&input[24_000..]) * 0.9);
    }

    #[test]
    fn a_loud_high_tone_is_compressed_in_the_high_band() {
        let sample_rate = 48_000.0;
        let input = sine(8_000.0, sample_rate, 48_000, 0.8);
        let mut compressor = MultibandCompressor::new(sample_rate, 3);
        compressor.set_all_ratios(1.0);
        compressor.set_band_ratio(2, 10.0);
        compressor.set_band_threshold_db(2, -30.0);
        compressor.set_band_attack_ms(2, 1.0);
        compressor.set_band_release_ms(2, 50.0);

        let (left, _) = run(&mut compressor, &input, &input);
        assert!(
            compressor.band_gain_reduction_db(2) > 6.0,
            "high band only reduced by {} dB",
            compressor.band_gain_reduction_db(2)
        );
        assert!(
            compressor.band_gain_reduction_db(0) < 0.5,
            "low band was pulled down by {} dB",
            compressor.band_gain_reduction_db(0)
        );
        assert!(rms(&left[24_000..]) < rms(&input[24_000..]) * 0.9);
    }

    #[test]
    fn makeup_gain_raises_the_band() {
        let sample_rate = 48_000.0;
        let input = sine(440.0, sample_rate, 8_192, 0.1);
        let mut plain = MultibandCompressor::new(sample_rate, 2);
        plain.set_all_ratios(1.0);
        let (plain_output, _) = run(&mut plain, &input, &input);

        let mut boosted = MultibandCompressor::new(sample_rate, 2);
        boosted.set_all_ratios(1.0);
        for band in 0..boosted.band_count() {
            boosted.set_band_makeup_db(band, 6.0);
        }
        let (boosted_output, _) = run(&mut boosted, &input, &input);

        let start = 1_024;
        assert!(rms(&boosted_output[start..]) > rms(&plain_output[start..]) * 1.8);
    }

    #[test]
    fn extreme_parameters_stay_finite() {
        let sample_rate = 48_000.0;
        let input: Vec<f32> = (0..8_192)
            .map(|index| {
                let time = index as f32 / sample_rate;
                (TAU * 80.0 * time).sin() * 0.9
                    + (TAU * 7_000.0 * time).sin() * 0.4
                    + ((index as u32).wrapping_mul(2_654_435_761) as f32 * 1e-9).fract() * 0.2
            })
            .collect();

        let mut compressor = MultibandCompressor::with_crossovers(sample_rate, &[120.0, 900.0, 6_000.0]);
        for band in 0..compressor.band_count() {
            compressor.set_band_threshold_db(band, -120.0);
            compressor.set_band_ratio(band, 100.0);
            compressor.set_band_attack_ms(band, 0.001);
            compressor.set_band_release_ms(band, 0.001);
            compressor.set_band_knee_db(band, 24.0);
            compressor.set_band_makeup_db(band, 24.0);
        }

        let (left, right) = run(&mut compressor, &input, &input);
        assert!(left.iter().all(|sample| sample.is_finite()));
        assert!(right.iter().all(|sample| sample.is_finite()));
        let peak = left.iter().fold(0.0f32, |peak, sample| peak.max(sample.abs()));
        assert!(peak < 50.0, "extreme settings ran away to {peak}");
    }

    #[test]
    fn the_band_count_is_clamped() {
        assert_eq!(MultibandCompressor::new(48_000.0, 0).band_count(), 2);
        assert_eq!(MultibandCompressor::new(48_000.0, 10).band_count(), 4);
        assert_eq!(
            MultibandCompressor::with_crossovers(48_000.0, &[500.0]).band_count(),
            2
        );
        assert_eq!(
            MultibandCompressor::with_crossovers(
                48_000.0,
                &[100.0, 500.0, 2_000.0, 8_000.0]
            )
            .band_count(),
            4
        );
    }

    #[test]
    fn crossover_frequencies_are_readable_and_settable() {
        let mut compressor = MultibandCompressor::new(48_000.0, 3);
        assert!(compressor.crossover_frequency(0).is_some());
        compressor.set_crossover_frequency(0, 250.0);
        for _ in 0..4_800 {
            let _ = compressor.process_sample(0.0, 0.0);
        }
        let frequency = compressor.crossover_frequency(0).unwrap();
        assert!((frequency - 250.0).abs() < 2.0, "frequency {frequency}");
        assert!(compressor.crossover_frequency(9).is_none());
    }

    #[test]
    fn reset_clears_gain_reduction() {
        let sample_rate = 48_000.0;
        let input = sine(100.0, sample_rate, 24_000, 0.9);
        let mut compressor = MultibandCompressor::new(sample_rate, 2);
        compressor.set_band_threshold_db(0, -40.0);
        compressor.set_band_ratio(0, 20.0);
        let _ = run(&mut compressor, &input, &input);
        assert!(compressor.band_gain_reduction_db(0) > 1.0);
        compressor.reset();
        assert_eq!(compressor.band_gain_reduction_db(0), 0.0);
    }
}
