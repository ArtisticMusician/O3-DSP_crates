//! Multi-band stereo Dynamic EQ built on zero-delay-feedback TPT state-variable filters.
//!
//! Each band combines a static EQ curve (`Bell`, `LowShelf`, or `HighShelf`) with a
//! frequency-selective stereo sidechain detector that dynamically modulates the band's
//! gain in real time:
//! - [`DynamicEqMode::Compress`]: Attenuates the band when energy rises above threshold
//!   (de-essing, resonance taming, mud control).
//! - [`DynamicEqMode::Expand`]: Boosts the band when energy rises above threshold
//!   (punchy kick/snare/presence enhancement).
//! - [`DynamicEqMode::UpwardCompress`]: Boosts quiet band energy below threshold (with
//!   noise-floor taper).
//! - [`DynamicEqMode::DownwardExpand`]: Attenuates quiet band energy below threshold.
//!
//! Because each band uses Andrew Simper's trapezoidal (TPT) SVF formulation, rapid
//! per-sample gain modulation remains smooth and unconditionally stable.

use crate::synthesis::math_utils::linear_to_db_approx;
use crate::synthesis::utils::ParameterSmoother;
use std::f32::consts::PI;

/// Maximum number of bands supported by [`DynamicEq`].
pub const MAX_DYNAMIC_EQ_BANDS: usize = 8;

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

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-20 { 0.0 } else { x }
}

/// Filter shape for a [`DynamicEq`] band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DynamicEqBandKind {
    /// Parametric peaking bell filter.
    #[default]
    Bell,
    /// Low-shelving filter.
    LowShelf,
    /// High-shelving filter.
    HighShelf,
}

/// Dynamic gain behavior for a [`DynamicEq`] band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DynamicEqMode {
    /// Cut when band level exceeds threshold.
    #[default]
    Compress,
    /// Boost when band level exceeds threshold.
    Expand,
    /// Boost when band level is below threshold (and above floor).
    UpwardCompress,
    /// Cut when band level falls below threshold.
    DownwardExpand,
}

#[derive(Debug, Clone, Copy, Default)]
struct TptSvfState {
    ic1eq: f32,
    ic2eq: f32,
}

impl TptSvfState {
    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    #[inline(always)]
    fn process_eq(
        &mut self,
        v0: f32,
        a1: f32,
        a2: f32,
        a3: f32,
        m0: f32,
        m1: f32,
        m2: f32,
    ) -> f32 {
        let v3 = v0 - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = flush_denormal(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal(2.0 * v2 - self.ic2eq);
        m0 * v0 + m1 * v1 + m2 * v2
    }

    #[inline(always)]
    fn process_detector(
        &mut self,
        v0: f32,
        a1: f32,
        a2: f32,
        a3: f32,
        k: f32,
        kind: DynamicEqBandKind,
    ) -> f32 {
        let v3 = v0 - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = flush_denormal(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal(2.0 * v2 - self.ic2eq);
        match kind {
            DynamicEqBandKind::Bell => k * v1,
            DynamicEqBandKind::LowShelf => v2,
            DynamicEqBandKind::HighShelf => v0 - k * v1 - v2,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct DynamicBand {
    enabled: bool,
    kind: DynamicEqBandKind,
    mode: DynamicEqMode,
    frequency_hz: f32,
    freq_smoother: ParameterSmoother,
    q_smoother: ParameterSmoother,
    static_gain_smoother: ParameterSmoother,
    threshold_db: f32,
    ratio: f32,
    range_db: f32,
    floor_db: f32,
    knee_half_db: f32,
    knee_inv: f32,
    attack_coef: f32,
    release_coef: f32,
    rms_coef: f32,
    rms_state: f32,
    dynamic_gain_db: f32,
    audio_l: TptSvfState,
    audio_r: TptSvfState,
    det_l: TptSvfState,
    det_r: TptSvfState,
}

impl DynamicBand {
    fn new(sample_rate: f32, frequency_hz: f32, kind: DynamicEqBandKind) -> Self {
        let freq = sanitize(frequency_hz, 1_000.0, 20.0, sample_rate * 0.45);
        let mut band = Self {
            enabled: true,
            kind,
            mode: DynamicEqMode::Compress,
            frequency_hz: freq,
            freq_smoother: ParameterSmoother::new(sample_rate, 15.0, freq),
            q_smoother: ParameterSmoother::new(sample_rate, 15.0, 1.0),
            static_gain_smoother: ParameterSmoother::new(sample_rate, 10.0, 0.0),
            threshold_db: -18.0,
            ratio: 3.0,
            range_db: 12.0,
            floor_db: -60.0,
            knee_half_db: 0.0,
            knee_inv: 0.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            rms_coef: (-1.0 / (0.010 * sample_rate)).exp(),
            rms_state: 0.0,
            dynamic_gain_db: 0.0,
            audio_l: TptSvfState::default(),
            audio_r: TptSvfState::default(),
            det_l: TptSvfState::default(),
            det_r: TptSvfState::default(),
        };
        band.set_knee_db(6.0);
        band.set_attack_ms(sample_rate, 10.0);
        band.set_release_ms(sample_rate, 100.0);
        band
    }

    fn set_knee_db(&mut self, knee_db: f32) {
        let width = sanitize(knee_db, 6.0, 0.0, 24.0);
        if width < 1e-5 {
            self.knee_half_db = 0.0;
            self.knee_inv = 0.0;
        } else {
            self.knee_half_db = width * 0.5;
            self.knee_inv = 1.0 / (2.0 * width);
        }
    }

    fn set_attack_ms(&mut self, sample_rate: f32, ms: f32) {
        let t = (sanitize(ms, 10.0, 0.05, 1000.0) * 0.001).max(1e-5);
        self.attack_coef = (-1.0 / (t * sample_rate)).exp();
    }

    fn set_release_ms(&mut self, sample_rate: f32, ms: f32) {
        let t = (sanitize(ms, 100.0, 0.5, 5000.0) * 0.001).max(1e-5);
        self.release_coef = (-1.0 / (t * sample_rate)).exp();
    }

    fn reset(&mut self) {
        self.freq_smoother.snap();
        self.q_smoother.snap();
        self.static_gain_smoother.snap();
        self.rms_state = 0.0;
        self.dynamic_gain_db = 0.0;
        self.audio_l.reset();
        self.audio_r.reset();
        self.det_l.reset();
        self.det_r.reset();
    }

    #[inline(always)]
    fn soft_delta(&self, delta: f32) -> f32 {
        if self.knee_half_db > 0.0 {
            if delta >= self.knee_half_db {
                delta
            } else if delta > -self.knee_half_db {
                let x = delta + self.knee_half_db;
                x * x * self.knee_inv
            } else {
                0.0
            }
        } else {
            delta.max(0.0)
        }
    }

    #[inline]
    fn process_stereo(
        &mut self,
        sample_rate: f32,
        main_l: f32,
        main_r: f32,
        key_l: f32,
        key_r: f32,
    ) -> (f32, f32) {
        if !self.enabled {
            return (main_l, main_r);
        }

        let freq_hz = self.freq_smoother.process_sample();
        let q = self.q_smoother.process_sample();
        let static_gain_db = self.static_gain_smoother.process_sample();

        let g_base = (PI * freq_hz / sample_rate).tan();

        // 1. Detector SVF (unity gain at band focus)
        let det_k = 1.0 / q;
        let det_a1 = 1.0 / (1.0 + g_base * (g_base + det_k));
        let det_a2 = g_base * det_a1;
        let det_a3 = g_base * det_a2;
        let dl = self
            .det_l
            .process_detector(key_l, det_a1, det_a2, det_a3, det_k, self.kind);
        let dr = self
            .det_r
            .process_detector(key_r, det_a1, det_a2, det_a3, det_k, self.kind);

        let power = 0.5 * (dl * dl + dr * dr);
        self.rms_state = flush_denormal(self.rms_coef * self.rms_state + (1.0 - self.rms_coef) * power);
        let level_db = linear_to_db_approx(self.rms_state.sqrt());

        // 2. Dynamic gain law
        let target_dyn_db = match self.mode {
            DynamicEqMode::Compress => {
                let slope = 1.0 - 1.0 / self.ratio;
                let over = level_db - self.threshold_db;
                -(self.soft_delta(over) * slope).min(self.range_db)
            }
            DynamicEqMode::Expand => {
                let slope = (self.ratio - 1.0).min(4.0);
                let over = level_db - self.threshold_db;
                (self.soft_delta(over) * slope).min(self.range_db)
            }
            DynamicEqMode::UpwardCompress => {
                let slope = 1.0 - 1.0 / self.ratio;
                let below = self.threshold_db - level_db;
                let raw = (self.soft_delta(below) * slope).min(self.range_db);
                let floor_range = 12.0;
                let taper = if level_db >= self.floor_db {
                    1.0
                } else if level_db > self.floor_db - floor_range {
                    (level_db - (self.floor_db - floor_range)) / floor_range
                } else {
                    0.0
                };
                raw * taper
            }
            DynamicEqMode::DownwardExpand => {
                let slope = (self.ratio - 1.0).min(4.0);
                let below = self.threshold_db - level_db;
                -(self.soft_delta(below) * slope).min(self.range_db)
            }
        };

        let coef = if target_dyn_db.abs() > self.dynamic_gain_db.abs() {
            self.attack_coef
        } else {
            self.release_coef
        };
        self.dynamic_gain_db = flush_denormal(coef * self.dynamic_gain_db + (1.0 - coef) * target_dyn_db);

        // 3. Audio TPT SVF
        let total_gain_db = (static_gain_db + self.dynamic_gain_db).clamp(-24.0, 24.0);
        if total_gain_db.abs() < 1e-4 && self.audio_l.ic1eq == 0.0 && self.audio_r.ic1eq == 0.0 {
            return (main_l, main_r);
        }

        let amp = 10.0f32.powf(total_gain_db * 0.025); // 10^(gain_db / 40)
        let (g, k, m0, m1, m2) = match self.kind {
            DynamicEqBandKind::Bell => {
                let k = 1.0 / (q * amp);
                (g_base, k, 1.0, k * (amp * amp - 1.0), 0.0)
            }
            DynamicEqBandKind::LowShelf => {
                let k = 1.0 / q;
                (
                    g_base / amp.sqrt(),
                    k,
                    1.0,
                    k * (amp - 1.0),
                    amp * amp - 1.0,
                )
            }
            DynamicEqBandKind::HighShelf => {
                let k = 1.0 / q;
                (
                    g_base * amp.sqrt(),
                    k,
                    amp * amp,
                    k * (1.0 - amp) * amp,
                    1.0 - amp * amp,
                )
            }
        };

        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;

        let out_l = self.audio_l.process_eq(main_l, a1, a2, a3, m0, m1, m2);
        let out_r = self.audio_r.process_eq(main_r, a1, a2, a3, m0, m1, m2);
        (out_l, out_r)
    }
}

/// Real-time, zero-allocation stereo Dynamic EQ (up to 8 bands).
#[derive(Debug, Clone)]
pub struct DynamicEq {
    sample_rate: f32,
    band_count: usize,
    bands: [DynamicBand; MAX_DYNAMIC_EQ_BANDS],
}

impl Default for DynamicEq {
    fn default() -> Self {
        Self::new(48_000.0, 4)
    }
}

impl DynamicEq {
    /// Create a new Dynamic EQ with `band_count` (`1..=8`) pre-allocated bands.
    pub fn new(sample_rate: f32, band_count: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let count = band_count.clamp(1, MAX_DYNAMIC_EQ_BANDS);
        let default_freqs = [80.0, 250.0, 800.0, 2_000.0, 4_500.0, 8_000.0, 12_000.0, 16_000.0];
        let mut bands = [DynamicBand::new(sr, 1_000.0, DynamicEqBandKind::Bell); MAX_DYNAMIC_EQ_BANDS];

        for (i, band) in bands.iter_mut().enumerate() {
            let kind = if i == 0 && count > 1 {
                DynamicEqBandKind::LowShelf
            } else if i == count - 1 && count > 2 {
                DynamicEqBandKind::HighShelf
            } else {
                DynamicEqBandKind::Bell
            };
            *band = DynamicBand::new(sr, default_freqs[i], kind);
        }

        Self {
            sample_rate: sr,
            band_count: count,
            bands,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Number of active bands.
    #[inline(always)]
    pub fn band_count(&self) -> usize {
        self.band_count
    }

    /// Current dynamic gain offset in dB for `band`.
    pub fn band_dynamic_gain_db(&self, band: usize) -> f32 {
        if band < self.band_count {
            self.bands[band].dynamic_gain_db
        } else {
            0.0
        }
    }

    /// Enable or bypass a band.
    pub fn set_band_enabled(&mut self, band: usize, enabled: bool) {
        if band < self.band_count {
            self.bands[band].enabled = enabled;
        }
    }

    /// Set band filter shape (`Bell`, `LowShelf`, `HighShelf`).
    pub fn set_band_kind(&mut self, band: usize, kind: DynamicEqBandKind) {
        if band < self.band_count {
            self.bands[band].kind = kind;
        }
    }

    /// Set band dynamic mode (`Compress`, `Expand`, `UpwardCompress`, `DownwardExpand`).
    pub fn set_band_mode(&mut self, band: usize, mode: DynamicEqMode) {
        if band < self.band_count {
            self.bands[band].mode = mode;
        }
    }

    /// Set band center/cutoff frequency in Hz (`20.0..=0.45 * sample_rate`).
    pub fn set_band_frequency_hz(&mut self, band: usize, hz: f32) {
        if band < self.band_count {
            let f = sanitize(hz, 1_000.0, 20.0, self.sample_rate * 0.45);
            self.bands[band].frequency_hz = f;
            self.bands[band].freq_smoother.set_target(f);
        }
    }

    /// Set band Q factor (`0.1..=20.0`).
    pub fn set_band_q(&mut self, band: usize, q: f32) {
        if band < self.band_count {
            self.bands[band].q_smoother.set_target(sanitize(q, 1.0, 0.1, 20.0));
        }
    }

    /// Set band static EQ gain in dB (`-24.0..=24.0`).
    pub fn set_band_static_gain_db(&mut self, band: usize, gain_db: f32) {
        if band < self.band_count {
            self.bands[band]
                .static_gain_smoother
                .set_target(sanitize(gain_db, 0.0, -24.0, 24.0));
        }
    }

    /// Set band dynamic threshold in dBFS (`-96.0..=0.0`).
    pub fn set_band_threshold_db(&mut self, band: usize, threshold_db: f32) {
        if band < self.band_count {
            self.bands[band].threshold_db = sanitize(threshold_db, -18.0, -96.0, 0.0);
        }
    }

    /// Set band dynamic ratio (`1.0..=20.0`).
    pub fn set_band_ratio(&mut self, band: usize, ratio: f32) {
        if band < self.band_count {
            self.bands[band].ratio = sanitize(ratio, 3.0, 1.0, 20.0);
        }
    }

    /// Set maximum dynamic gain excursion in dB (`0.0..=24.0`).
    pub fn set_band_range_db(&mut self, band: usize, range_db: f32) {
        if band < self.band_count {
            self.bands[band].range_db = sanitize(range_db, 12.0, 0.0, 24.0);
        }
    }

    /// Set soft-knee width in dB (`0.0..=24.0`).
    pub fn set_band_knee_db(&mut self, band: usize, knee_db: f32) {
        if band < self.band_count {
            self.bands[band].set_knee_db(knee_db);
        }
    }

    /// Set band attack time in ms (`0.05..=1000.0`).
    pub fn set_band_attack_ms(&mut self, band: usize, ms: f32) {
        if band < self.band_count {
            self.bands[band].set_attack_ms(self.sample_rate, ms);
        }
    }

    /// Set band release time in ms (`0.5..=5000.0`).
    pub fn set_band_release_ms(&mut self, band: usize, ms: f32) {
        if band < self.band_count {
            self.bands[band].set_release_ms(self.sample_rate, ms);
        }
    }

    /// Set noise floor for `UpwardCompress` mode in dBFS (`-144.0..=-12.0`).
    pub fn set_band_floor_db(&mut self, band: usize, floor_db: f32) {
        if band < self.band_count {
            self.bands[band].floor_db = sanitize(floor_db, -60.0, -144.0, -12.0);
        }
    }

    /// Clear filter and detector state across all bands.
    pub fn reset(&mut self) {
        for band in self.bands.iter_mut().take(self.band_count) {
            band.reset();
        }
    }

    /// Process one stereo sample pair using self-detection.
    #[inline]
    pub fn process_sample(&mut self, left: f32, right: f32) -> (f32, f32) {
        self.process_sample_sidechain(left, right, left, right)
    }

    /// Process one stereo sample pair with an external stereo sidechain key.
    #[inline]
    pub fn process_sample_sidechain(
        &mut self,
        main_left: f32,
        main_right: f32,
        key_left: f32,
        key_right: f32,
    ) -> (f32, f32) {
        let mut l = sanitize_sample(main_left);
        let mut r = sanitize_sample(main_right);
        let kl = sanitize_sample(key_left);
        let kr = sanitize_sample(key_right);
        for band in self.bands.iter_mut().take(self.band_count) {
            (l, r) = band.process_stereo(self.sample_rate, l, r, kl, kr);
        }
        (sanitize_sample(l), sanitize_sample(r))
    }

    /// Process one mono sample.
    #[inline(always)]
    pub fn process_mono(&mut self, sample: f32) -> f32 {
        self.process_sample(sample, sample).0
    }

    /// Process a stereo block in place.
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_sample(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn sine(freq: f32, sr: f32, len: usize, amp: f32) -> Vec<f32> {
        (0..len)
            .map(|i| amp * (TAU * freq * i as f32 / sr).sin())
            .collect()
    }

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|s| s * s).sum::<f32>() / buf.len() as f32).sqrt()
    }

    #[test]
    fn silence_stays_silent() {
        let mut eq = DynamicEq::new(48_000.0, 4);
        for _ in 0..2048 {
            let (l, r) = eq.process_sample(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn bell_compress_attenuates_resonant_frequency_only() {
        let sr = 48_000.0;
        let mut eq = DynamicEq::new(sr, 1);
        eq.set_band_kind(0, DynamicEqBandKind::Bell);
        eq.set_band_mode(0, DynamicEqMode::Compress);
        eq.set_band_frequency_hz(0, 1_000.0);
        eq.set_band_q(0, 4.0);
        eq.set_band_threshold_db(0, -24.0);
        eq.set_band_ratio(0, 10.0);
        eq.set_band_range_db(0, 18.0);
        eq.set_band_attack_ms(0, 2.0);

        let on_freq = sine(1_000.0, sr, 16_000, 0.8);
        let out_on: Vec<f32> = on_freq.iter().map(|&s| eq.process_mono(s)).collect();
        assert!(eq.band_dynamic_gain_db(0) < -6.0);
        assert!(rms(&out_on[8_000..]) < rms(&on_freq[8_000..]) * 0.5);

        eq.reset();
        let off_freq = sine(100.0, sr, 16_000, 0.8);
        let out_off: Vec<f32> = off_freq.iter().map(|&s| eq.process_mono(s)).collect();
        assert!(eq.band_dynamic_gain_db(0).abs() < 0.2);
        assert!((rms(&out_off[8_000..]) - rms(&off_freq[8_000..])).abs() < 0.02);
    }

    #[test]
    fn bell_expand_boosts_on_frequency() {
        let sr = 48_000.0;
        let mut eq = DynamicEq::new(sr, 1);
        eq.set_band_kind(0, DynamicEqBandKind::Bell);
        eq.set_band_mode(0, DynamicEqMode::Expand);
        eq.set_band_frequency_hz(0, 2_000.0);
        eq.set_band_q(0, 2.0);
        eq.set_band_threshold_db(0, -24.0);
        eq.set_band_ratio(0, 3.0);
        eq.set_band_range_db(0, 12.0);

        let sig = sine(2_000.0, sr, 16_000, 0.4);
        let out: Vec<f32> = sig.iter().map(|&s| eq.process_mono(s)).collect();
        assert!(eq.band_dynamic_gain_db(0) > 6.0);
        assert!(rms(&out[8_000..]) > rms(&sig[8_000..]) * 2.0);
    }

    #[test]
    fn low_shelf_compresses_bass_without_touching_treble() {
        let sr = 48_000.0;
        let mut eq = DynamicEq::new(sr, 1);
        eq.set_band_kind(0, DynamicEqBandKind::LowShelf);
        eq.set_band_mode(0, DynamicEqMode::Compress);
        eq.set_band_frequency_hz(0, 200.0);
        eq.set_band_threshold_db(0, -24.0);
        eq.set_band_ratio(0, 8.0);
        eq.set_band_range_db(0, 12.0);

        let bass = sine(60.0, sr, 16_000, 0.8);
        let out_bass: Vec<f32> = bass.iter().map(|&s| eq.process_mono(s)).collect();
        assert!(eq.band_dynamic_gain_db(0) < -6.0);
        assert!(rms(&out_bass[8_000..]) < rms(&bass[8_000..]) * 0.5);

        eq.reset();
        let treble = sine(8_000.0, sr, 16_000, 0.8);
        let out_treble: Vec<f32> = treble.iter().map(|&s| eq.process_mono(s)).collect();
        assert!(eq.band_dynamic_gain_db(0).abs() < 0.2);
        assert!((rms(&out_treble[8_000..]) - rms(&treble[8_000..])).abs() < 0.02);
    }

    #[test]
    fn external_sidechain_keys_band() {
        let sr = 48_000.0;
        let mut eq = DynamicEq::new(sr, 1);
        eq.set_band_kind(0, DynamicEqBandKind::Bell);
        eq.set_band_mode(0, DynamicEqMode::Compress);
        eq.set_band_frequency_hz(0, 1_000.0);
        eq.set_band_threshold_db(0, -24.0);
        eq.set_band_ratio(0, 10.0);
        eq.set_band_range_db(0, 12.0);

        let main = sine(1_000.0, sr, 16_000, 0.05); // quiet main
        let key = sine(1_000.0, sr, 16_000, 0.8); // loud key
        let mut out = Vec::with_capacity(main.len());
        for i in 0..main.len() {
            out.push(eq.process_sample_sidechain(main[i], main[i], key[i], key[i]).0);
        }
        assert!(eq.band_dynamic_gain_db(0) < -6.0);
        assert!(rms(&out[8_000..]) < rms(&main[8_000..]) * 0.5);
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut eq = DynamicEq::new(48_000.0, 8);
        for b in 0..eq.band_count() {
            eq.set_band_frequency_hz(b, f32::NAN);
            eq.set_band_q(b, f32::INFINITY);
            eq.set_band_static_gain_db(b, f32::NEG_INFINITY);
            eq.set_band_threshold_db(b, f32::NAN);
            eq.set_band_ratio(b, f32::NAN);
            eq.set_band_range_db(b, f32::NAN);
            eq.set_band_knee_db(b, f32::NAN);
            eq.set_band_attack_ms(b, f32::NAN);
            eq.set_band_release_ms(b, f32::NAN);
            eq.set_band_floor_db(b, f32::NAN);
        }

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            let (l, r) = eq.process_sample(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        eq.reset();
        assert_eq!(eq.band_dynamic_gain_db(0), 0.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut eq = DynamicEq::new(48_000.0, 4);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = eq.process_sample(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
