//! Dynamic / adaptive resonant filter modulated by an envelope follower and/or
//! an O(1) spectral centroid estimator (auto-wah, dynamic EQ, resonance tamer).

use crate::synthesis::math_utils::{db_to_linear, linear_to_db};
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::PI;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

/// Modulation source driving [`DynamicAdaptiveFilter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AdaptiveModSource {
    #[default]
    Envelope,
    SpectralCentroid,
    Combined,
}

/// Filter parameter(s) modulated by the adaptive detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AdaptiveTarget {
    #[default]
    Cutoff,
    Gain,
    Both,
}

/// Core TPT state-variable filter mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AdaptiveFilterMode {
    #[default]
    LowPass,
    BandPass,
    HighPass,
    Notch,
    Bell,
}

/// Envelope-follower and spectral-centroid modulated TPT SVF filter.
#[derive(Debug, Clone, Copy)]
pub struct DynamicAdaptiveFilter {
    sample_rate: f32,
    mode: AdaptiveFilterMode,
    mod_source: AdaptiveModSource,
    target: AdaptiveTarget,

    base_cutoff_smoother: ParameterSmoother,
    q_smoother: ParameterSmoother,
    static_gain_smoother: ParameterSmoother,
    threshold_db: f32,
    cutoff_mod_smoother: ParameterSmoother,
    gain_mod_smoother: ParameterSmoother,
    source_blend_smoother: ParameterSmoother,
    mix_smoother: ParameterSmoother,

    attack_coef: f32,
    release_coef: f32,
    centroid_coef: f32,

    // Detector states
    envelope: f32,
    prev_key: f32,
    e_x: f32,
    e_dx: f32,
    centroid_hz: f32,

    // Readback states
    current_cutoff_hz: f32,
    current_gain_db: f32,

    // TPT SVF states
    ic1eq: f32,
    ic2eq: f32,
}

impl Default for DynamicAdaptiveFilter {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl DynamicAdaptiveFilter {
    /// Create a new dynamic adaptive filter at `sample_rate`.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let mut f = Self {
            sample_rate: sr,
            mode: AdaptiveFilterMode::LowPass,
            mod_source: AdaptiveModSource::Envelope,
            target: AdaptiveTarget::Cutoff,
            base_cutoff_smoother: ParameterSmoother::new(sr, 15.0, 600.0),
            q_smoother: ParameterSmoother::new(sr, 15.0, 2.0),
            static_gain_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            threshold_db: -24.0,
            cutoff_mod_smoother: ParameterSmoother::new(sr, 10.0, 2.0),
            gain_mod_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            source_blend_smoother: ParameterSmoother::new(sr, 10.0, 0.5),
            mix_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
            attack_coef: 0.0,
            release_coef: 0.0,
            centroid_coef: (-1.0 / (0.015 * sr)).exp(),
            envelope: 0.0,
            prev_key: 0.0,
            e_x: 0.0,
            e_dx: 0.0,
            centroid_hz: 600.0,
            current_cutoff_hz: 600.0,
            current_gain_db: 0.0,
            ic1eq: 0.0,
            ic2eq: 0.0,
        };
        f.set_attack_release_ms(5.0, 80.0);
        f
    }

    /// Set core TPT SVF filter mode.
    pub fn set_mode(&mut self, mode: AdaptiveFilterMode) {
        self.mode = mode;
    }

    /// Set modulation source (`Envelope`, `SpectralCentroid`, `Combined`).
    pub fn set_mod_source(&mut self, source: AdaptiveModSource) {
        self.mod_source = source;
    }

    /// Set modulation target (`Cutoff`, `Gain`, `Both`).
    pub fn set_target(&mut self, target: AdaptiveTarget) {
        self.target = target;
    }

    /// Set resting base cutoff frequency in Hz (`20.0..=nyquist*0.45`).
    pub fn set_base_cutoff_hz(&mut self, freq_hz: f32) {
        self.base_cutoff_smoother
            .set_target(sanitize(freq_hz, 600.0, 20.0, self.sample_rate * 0.45));
    }

    /// Set filter resonance Q (`0.5..=20.0`).
    pub fn set_q(&mut self, q: f32) {
        self.q_smoother.set_target(sanitize(q, 2.0, 0.5, 20.0));
    }

    /// Set static Bell gain in dB (`-24.0..=24.0`).
    pub fn set_static_gain_db(&mut self, gain_db: f32) {
        self.static_gain_smoother
            .set_target(sanitize(gain_db, 0.0, -24.0, 24.0));
    }

    /// Set detector threshold in dB (`-60.0..=0.0`).
    pub fn set_threshold_db(&mut self, threshold_db: f32) {
        self.threshold_db = sanitize(threshold_db, -24.0, -60.0, 0.0);
    }

    /// Set detector attack (`0.1..=500 ms`) and release (`1.0..=2000 ms`) ballistics.
    pub fn set_attack_release_ms(&mut self, attack_ms: f32, release_ms: f32) {
        let atk = sanitize(attack_ms, 5.0, 0.1, 500.0);
        let rel = sanitize(release_ms, 80.0, 1.0, 2000.0);
        self.attack_coef = (-1.0 / (atk * 0.001 * self.sample_rate)).exp();
        self.release_coef = (-1.0 / (rel * 0.001 * self.sample_rate)).exp();
    }

    /// Set bidirectional cutoff modulation depth in octaves (`-4.0..=4.0`).
    pub fn set_cutoff_mod_octaves(&mut self, octaves: f32) {
        self.cutoff_mod_smoother
            .set_target(sanitize(octaves, 2.0, -4.0, 4.0));
    }

    /// Set bidirectional Bell gain modulation depth in dB (`-24.0..=24.0`).
    pub fn set_gain_mod_db(&mut self, gain_db: f32) {
        self.gain_mod_smoother
            .set_target(sanitize(gain_db, 0.0, -24.0, 24.0));
    }

    /// Set blend between envelope (0.0) and centroid (1.0) in `Combined` mode.
    pub fn set_source_blend(&mut self, blend: f32) {
        self.source_blend_smoother
            .set_target(sanitize(blend, 0.5, 0.0, 1.0));
    }

    /// Set dry/wet mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix_smoother.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Current tracked envelope level (linear).
    pub fn current_envelope(&self) -> f32 {
        self.envelope
    }

    /// Current estimated spectral centroid in Hz.
    pub fn current_centroid_hz(&self) -> f32 {
        self.centroid_hz
    }

    /// Current modulated cutoff frequency in Hz.
    pub fn current_cutoff_hz(&self) -> f32 {
        self.current_cutoff_hz
    }

    /// Current modulated Bell gain in dB.
    pub fn current_gain_db(&self) -> f32 {
        self.current_gain_db
    }

    /// Reset all detector and SVF states.
    pub fn reset(&mut self) {
        self.base_cutoff_smoother.snap();
        self.q_smoother.snap();
        self.static_gain_smoother.snap();
        self.cutoff_mod_smoother.snap();
        self.gain_mod_smoother.snap();
        self.source_blend_smoother.snap();
        self.mix_smoother.snap();
        self.envelope = 0.0;
        self.prev_key = 0.0;
        self.e_x = 0.0;
        self.e_dx = 0.0;
        self.centroid_hz = self.base_cutoff_smoother.current_value();
        self.current_cutoff_hz = self.base_cutoff_smoother.current_value();
        self.current_gain_db = self.static_gain_smoother.current_value();
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    /// Process `input` using an external `sidechain_key` signal for detection.
    #[inline(always)]
    pub fn process_with_sidechain(&mut self, input: f32, sidechain_key: f32) -> f32 {
        let base_cutoff_hz = self.base_cutoff_smoother.process_sample();
        let q = self.q_smoother.process_sample();
        let static_gain_db = self.static_gain_smoother.process_sample();
        let cutoff_mod_octaves = self.cutoff_mod_smoother.process_sample();
        let gain_mod_db = self.gain_mod_smoother.process_sample();
        let source_blend = self.source_blend_smoother.process_sample();
        let mix = self.mix_smoother.process_sample();

        let x = if input.is_finite() { input } else { 0.0 };
        let key = if sidechain_key.is_finite() { sidechain_key } else { 0.0 };

        // 1. Attack/release envelope follower
        let abs_k = key.abs();
        let coef = if abs_k > self.envelope {
            self.attack_coef
        } else {
            self.release_coef
        };
        self.envelope = abs_k + coef * (self.envelope - abs_k);
        if self.envelope < 1e-15 {
            self.envelope = 0.0;
        }

        // 2. O(1) Hjorth-mobility spectral centroid estimator
        let dx = key - self.prev_key;
        self.prev_key = key;
        self.e_x = (1.0 - self.centroid_coef) * (key * key) + self.centroid_coef * self.e_x;
        self.e_dx = (1.0 - self.centroid_coef) * (dx * dx) + self.centroid_coef * self.e_dx;

        if self.e_x > 1e-12 {
            let ratio = 0.5 * (self.e_dx / self.e_x).sqrt();
            self.centroid_hz = (self.sample_rate / PI) * ratio.min(1.0).asin();
        }

        // 3. Normalized control signal in [0, 1]
        let env_db = linear_to_db(self.envelope);
        let span = (-self.threshold_db).max(6.0);
        let env_norm = ((env_db - self.threshold_db) / span).clamp(0.0, 1.0);
        let cent_norm = ((self.centroid_hz.max(20.0) / 20.0).log2() / 10.0).clamp(0.0, 1.0);

        let mod_val = match self.mod_source {
            AdaptiveModSource::Envelope => env_norm,
            AdaptiveModSource::SpectralCentroid => cent_norm,
            AdaptiveModSource::Combined => {
                env_norm * (1.0 - source_blend) + cent_norm * source_blend
            }
        };

        // 4. Compute modulated cutoff & gain
        let cutoff = match self.target {
            AdaptiveTarget::Cutoff | AdaptiveTarget::Both => (base_cutoff_hz
                * 2.0_f32.powf(cutoff_mod_octaves * mod_val))
            .clamp(20.0, self.sample_rate * 0.45),
            AdaptiveTarget::Gain => base_cutoff_hz,
        };
        let gain_db = match self.target {
            AdaptiveTarget::Gain | AdaptiveTarget::Both => {
                (static_gain_db + gain_mod_db * mod_val).clamp(-24.0, 24.0)
            }
            AdaptiveTarget::Cutoff => static_gain_db,
        };
        self.current_cutoff_hz = cutoff;
        self.current_gain_db = gain_db;

        // 5. Zero-delay-feedback TPT SVF
        let g = (PI * cutoff / self.sample_rate).tan();
        let (k, m0, m1, m2) = match self.mode {
            AdaptiveFilterMode::LowPass => (1.0 / q, 0.0, 0.0, 1.0),
            AdaptiveFilterMode::BandPass => {
                let k = 1.0 / q;
                (k, 0.0, k, 0.0)
            }
            AdaptiveFilterMode::HighPass => {
                let k = 1.0 / q;
                (k, 1.0, -k, -1.0)
            }
            AdaptiveFilterMode::Notch => {
                let k = 1.0 / q;
                (k, 1.0, -k, 0.0)
            }
            AdaptiveFilterMode::Bell => {
                let a = db_to_linear(gain_db * 0.5).max(1e-4);
                let k = 1.0 / (q * a);
                (k, 1.0, k * (a * a - 1.0), 0.0)
            }
        };

        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;

        let v3 = x - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;

        let wet = m0 * x + m1 * v1 + m2 * v2;
        x * (1.0 - mix) + wet * mix
    }

    /// Process a single sample using internal self-detection.
    #[inline(always)]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        self.process_with_sidechain(input, input)
    }

    /// Process a block of samples in-place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for s in buffer.iter_mut() {
            *s = self.process_sample(*s);
        }
    }
}

impl Processor for DynamicAdaptiveFilter {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process_sample(sample)
    }

    fn process_block(&mut self, buffer: &mut [f32]) {
        self.process_block(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn auto_wah_modulates_cutoff_up_and_down() {
        let sr = 48_000.0;
        let mut up = DynamicAdaptiveFilter::new(sr);
        up.set_base_cutoff_hz(400.0);
        up.set_threshold_db(-30.0);
        up.set_cutoff_mod_octaves(2.5);

        let mut down = DynamicAdaptiveFilter::new(sr);
        down.set_base_cutoff_hz(2000.0);
        down.set_threshold_db(-30.0);
        down.set_cutoff_mod_octaves(-2.0);

        for i in 0..4_800 {
            let x = 0.8 * (TAU * 300.0 * i as f32 / sr).sin();
            assert!(up.process_sample(x).is_finite());
            assert!(down.process_sample(x).is_finite());
        }
        assert!(up.current_cutoff_hz() > 800.0, "up cutoff: {}", up.current_cutoff_hz());
        assert!(down.current_cutoff_hz() < 1200.0, "down cutoff: {}", down.current_cutoff_hz());
    }

    #[test]
    fn dynamic_bell_tames_loud_resonance() {
        let sr = 48_000.0;
        let mut tamer = DynamicAdaptiveFilter::new(sr);
        tamer.set_mode(AdaptiveFilterMode::Bell);
        tamer.set_target(AdaptiveTarget::Gain);
        tamer.set_base_cutoff_hz(1000.0);
        tamer.set_q(3.0);
        tamer.set_threshold_db(-24.0);
        tamer.set_gain_mod_db(-12.0);

        for i in 0..4_800 {
            let x = 0.9 * (TAU * 1000.0 * i as f32 / sr).sin();
            tamer.process_sample(x);
        }
        assert!(tamer.current_gain_db() < -6.0, "gain={}", tamer.current_gain_db());
    }

    #[test]
    fn spectral_centroid_distinguishes_low_and_high_tones() {
        let sr = 48_000.0;
        let mut low = DynamicAdaptiveFilter::new(sr);
        low.set_mod_source(AdaptiveModSource::SpectralCentroid);
        let mut high = DynamicAdaptiveFilter::new(sr);
        high.set_mod_source(AdaptiveModSource::SpectralCentroid);

        for i in 0..4_800 {
            low.process_sample((TAU * 300.0 * i as f32 / sr).sin());
            high.process_sample((TAU * 4000.0 * i as f32 / sr).sin());
        }
        assert!((low.current_centroid_hz() - 300.0).abs() < 30.0);
        assert!((high.current_centroid_hz() - 4000.0).abs() < 150.0);
    }

    #[test]
    fn silence_extreme_nan_and_randomized_stress_stay_finite() {
        let sr = 48_000.0;
        let mut filter = DynamicAdaptiveFilter::new(sr);
        for _ in 0..256 {
            assert_eq!(filter.process_sample(0.0), 0.0);
        }
        filter.set_base_cutoff_hz(f32::NAN);
        filter.set_q(f32::INFINITY);
        filter.set_threshold_db(f32::NEG_INFINITY);
        filter.set_gain_mod_db(f32::NAN);

        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 499 == 7 { f32::NAN } else { r };
            let y = filter.process_sample(x);
            assert!(y.is_finite() && y.abs() < 100.0, "unstable at {i}: {y}");
        }
    }
}
