//! Sub-Harmonic Phase-Locked Saturator.
//!
//! Extracts the incoming fundamental frequency using a pre-filtering bandpass,
//! [`YinPitchDetector`], and a hysteresis zero-crossing phase-locked loop (PLL),
//! synthesizes a clean PolyBLEP/PolyBLAMP sub-octave or sub-fifth waveform locked to
//! input zero-crossings, and waveshapes it dynamically using the dry signal's
//! mid-range energy.
//!
//! # Musical & Sonic Character
//! - **Zero-Crossing Phase Lock**: Unlike free-running sub-oscillators, the sub wave
//!   locks directly to the input's zero-crossings with a pitch-aware refractory gate,
//!   preventing beat-frequency phase cancellation on bass, synths, and vocals.
//! - **Dynamic Mid-Driven Saturation**: As mid-range pick attack or vocal presence
//!   increases, asymmetric hyperbolic saturation smoothly thickens the sub-harmonic
//!   with warm even/odd overtones.
//!
//! All state, filters, and pitch-detection scratch are pre-allocated in
//! [`SubHarmonicSaturator::new`]. Hot paths are 100% allocation-free.

use crate::synthesis::spectral::YinPitchDetector;
use crate::synthesis::utils::{poly_blamp, poly_blep, ParameterSmoother, Processor};
use std::f32::consts::PI;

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

/// Rational sub-harmonic interval relative to the tracked fundamental.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SubInterval {
    /// One octave below (`1/2 * f0`).
    #[default]
    SubOctave,
    /// Perfect fifth below (`2/3 * f0`).
    SubFifth,
    /// Octave + fifth below (`1/3 * f0`).
    SubTwelfth,
    /// Two octaves below (`1/4 * f0`).
    SubTwoOctaves,
}

impl SubInterval {
    #[inline(always)]
    fn rational(self) -> (u32, u32) {
        match self {
            SubInterval::SubOctave => (1, 2),
            SubInterval::SubFifth => (2, 3),
            SubInterval::SubTwelfth => (1, 3),
            SubInterval::SubTwoOctaves => (1, 4),
        }
    }

    #[inline(always)]
    fn ratio_f32(self) -> f32 {
        let (num, den) = self.rational();
        num as f32 / den as f32
    }
}

/// Anti-aliased sub-harmonic oscillator waveform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SubWaveform {
    #[default]
    Square,
    Triangle,
}

#[derive(Debug, Clone, Copy, Default)]
struct TptSvf {
    ic1eq: f32,
    ic2eq: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    k: f32,
}

impl TptSvf {
    fn set(&mut self, cutoff_hz: f32, q: f32, sample_rate: f32) {
        let f = sanitize(cutoff_hz, 400.0, 20.0, sample_rate * 0.44);
        let safe_q = sanitize(q, 0.707, 0.4, 12.0);
        let g = (PI * f / sample_rate).tan().min(5.0);
        let k = 1.0 / safe_q;
        self.k = k;
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
    }

    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    #[inline(always)]
    fn process(&mut self, x: f32) -> (f32, f32, f32) {
        let v3 = x - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = flush_denormal(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal(2.0 * v2 - self.ic2eq);
        let lp = v2;
        let bp = v1;
        let hp = x - self.k * v1 - v2;
        (lp, bp, hp)
    }
}

/// Real-time, zero-allocation Sub-Harmonic Phase-Locked Saturator.
#[derive(Debug, Clone)]
pub struct SubHarmonicSaturator {
    sample_rate: f32,
    pitch_detector: YinPitchDetector,

    // Fundamental isolation filters & mid-range energy filter
    track_hp: TptSvf,
    track_lp: TptSvf,
    mid_bp: TptSvf,
    tone_lp: TptSvf,

    // Phase-locked loop & zero-crossing tracker
    tracked_f0_hz: f32,
    is_locked: bool,
    sub_phase: f64,
    prev_track: f32,
    refractory_samples: usize,
    zc_count: u32,
    pll_strength: f32,

    // Envelopes
    fund_env: f32,
    mid_env: f32,
    atk_coef: f32,
    rel_coef: f32,

    // Tone DC blocker
    dc_x1: f32,
    dc_y1: f32,

    // Parameters
    interval: SubInterval,
    waveform: SubWaveform,
    sub_level: ParameterSmoother,
    drive: ParameterSmoother,
    mid_energy_depth: f32,
    mix: ParameterSmoother,
}

impl Default for SubHarmonicSaturator {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SubHarmonicSaturator {
    /// Create a new [`SubHarmonicSaturator`] at `sample_rate` Hz.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let mut pitch_detector = YinPitchDetector::with_config(sr, 1024, 256);
        pitch_detector.set_frequency_range(40.0, (1_200.0_f32).min(sr * 0.40));
        pitch_detector.set_threshold(0.18);

        let mut track_hp = TptSvf::default();
        track_hp.set(42.0, 0.707, sr);
        let mut track_lp = TptSvf::default();
        track_lp.set(950.0, 0.707, sr);
        let mut mid_bp = TptSvf::default();
        mid_bp.set(1_100.0, 0.85, sr);
        let mut tone_lp = TptSvf::default();
        tone_lp.set(480.0, 0.707, sr);

        Self {
            sample_rate: sr,
            pitch_detector,
            track_hp,
            track_lp,
            mid_bp,
            tone_lp,
            tracked_f0_hz: 110.0,
            is_locked: false,
            sub_phase: 0.0,
            prev_track: 0.0,
            refractory_samples: 0,
            zc_count: 0,
            pll_strength: 0.35,
            fund_env: 0.0,
            mid_env: 0.0,
            atk_coef: (-1.0 / (0.005 * sr)).exp(),
            rel_coef: (-1.0 / (0.055 * sr)).exp(),
            dc_x1: 0.0,
            dc_y1: 0.0,
            interval: SubInterval::SubOctave,
            waveform: SubWaveform::Square,
            sub_level: ParameterSmoother::new(sr, 15.0, 0.75),
            drive: ParameterSmoother::new(sr, 15.0, 2.2),
            mid_energy_depth: 1.5,
            mix: ParameterSmoother::new(sr, 15.0, 0.5),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Tracked fundamental frequency in Hz.
    #[inline(always)]
    pub fn tracked_fundamental_hz(&self) -> f32 {
        self.tracked_f0_hz
    }

    /// Generated sub-harmonic frequency in Hz.
    #[inline(always)]
    pub fn sub_frequency_hz(&self) -> f32 {
        self.tracked_f0_hz * self.interval.ratio_f32()
    }

    /// Smoothed dry mid-range energy envelope (`>= 0.0`).
    #[inline(always)]
    pub fn mid_energy(&self) -> f32 {
        self.mid_env
    }

    /// True when the pitch tracker has a confident fundamental lock.
    #[inline(always)]
    pub fn is_locked(&self) -> bool {
        self.is_locked
    }

    /// Select the sub-harmonic interval (`SubOctave`, `SubFifth`, `SubTwelfth`, `SubTwoOctaves`).
    pub fn set_interval(&mut self, interval: SubInterval) {
        self.interval = interval;
    }

    /// Select the sub-harmonic oscillator waveform (`Square` or `Triangle`).
    pub fn set_waveform(&mut self, waveform: SubWaveform) {
        self.waveform = waveform;
    }

    /// Set sub-harmonic output level (`0.0..=2.0`).
    pub fn set_sub_level(&mut self, level: f32) {
        self.sub_level
            .set_target(sanitize(level, 0.75, 0.0, 2.0));
    }

    /// Set base waveshaper drive (`0.5..=10.0`).
    pub fn set_drive(&mut self, drive: f32) {
        self.drive.set_target(sanitize(drive, 2.2, 0.5, 10.0));
    }

    /// Set how strongly dry mid-range energy modulates sub-harmonic saturation (`0.0..=4.0`).
    pub fn set_mid_energy_depth(&mut self, depth: f32) {
        self.mid_energy_depth = sanitize(depth, 1.5, 0.0, 4.0);
    }

    /// Set center frequency of the dry mid-range energy detector in Hz (`300.0..=4500.0`).
    pub fn set_mid_band_hz(&mut self, hz: f32) {
        let safe = sanitize(hz, 1_100.0, 300.0, (4_500.0_f32).min(self.sample_rate * 0.42));
        self.mid_bp.set(safe, 0.85, self.sample_rate);
    }

    /// Set post-saturation low-pass tone cutoff in Hz (`80.0..=4000.0`).
    pub fn set_tone_hz(&mut self, hz: f32) {
        let safe = sanitize(hz, 480.0, 80.0, (4_000.0_f32).min(self.sample_rate * 0.42));
        self.tone_lp.set(safe, 0.707, self.sample_rate);
    }

    /// Set zero-crossing PLL phase-correction strength (`0.0..=1.0`, default `0.35`).
    pub fn set_pll_strength(&mut self, strength: f32) {
        self.pll_strength = sanitize(strength, 0.35, 0.0, 1.0);
    }

    /// Set wet/dry blend (`0.0..=1.0`, where `1.0` outputs pure saturated sub-harmonic).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.5, 0.0, 1.0));
    }

    /// Reset all filters, envelopes, pitch detector, and PLL phase.
    pub fn reset(&mut self) {
        self.pitch_detector.reset();
        self.track_hp.reset();
        self.track_lp.reset();
        self.mid_bp.reset();
        self.tone_lp.reset();
        self.tracked_f0_hz = 110.0;
        self.is_locked = false;
        self.sub_phase = 0.0;
        self.prev_track = 0.0;
        self.refractory_samples = 0;
        self.zc_count = 0;
        self.fund_env = 0.0;
        self.mid_env = 0.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
    }

    #[inline(always)]
    fn wrap_unit_signed(x: f64) -> f64 {
        x - x.round()
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let in_l = sanitize_sample(left);
        let in_r = sanitize_sample(right);
        let mono = 0.5 * (in_l + in_r);

        // 1. Track fundamental frequency with YIN and isolate fundamental band for zero-crossings.
        if let Some(est) = self.pitch_detector.push_sample(mono) {
            if est.pitched && est.confidence >= 0.42 && est.frequency_hz > 25.0 {
                let target_f0 = est.frequency_hz.clamp(35.0, 1_400.0);
                self.tracked_f0_hz += (target_f0 - self.tracked_f0_hz) * 0.55;
                self.is_locked = true;
            } else if !est.pitched {
                self.is_locked = false;
            }
        }

        let (_, _, hp_sig) = self.track_hp.process(mono);
        let (track_sig, _, _) = self.track_lp.process(hp_sig);

        // Update fundamental and mid-range envelopes
        let abs_track = track_sig.abs();
        let coef_f = if abs_track > self.fund_env {
            self.atk_coef
        } else {
            self.rel_coef
        };
        self.fund_env = flush_denormal(coef_f * self.fund_env + (1.0 - coef_f) * abs_track);

        let (_, mid_sig, _) = self.mid_bp.process(mono);
        let abs_mid = mid_sig.abs();
        let coef_m = if abs_mid > self.mid_env {
            self.atk_coef
        } else {
            self.rel_coef
        };
        self.mid_env = flush_denormal(coef_m * self.mid_env + (1.0 - coef_m) * abs_mid);

        // 2. Zero-crossing PLL phase lock.
        if self.refractory_samples > 0 {
            self.refractory_samples -= 1;
        }
        let hyst = 0.0025;
        let (num, den) = self.interval.rational();
        if self.refractory_samples == 0 && self.prev_track < -hyst && track_sig >= hyst {
            self.zc_count = (self.zc_count + 1) % den;
            let expected_phase = ((self.zc_count * num) % den) as f64 / den as f64;
            let phase_err = Self::wrap_unit_signed(expected_phase - self.sub_phase);
            self.sub_phase = (self.sub_phase + phase_err * self.pll_strength as f64).rem_euclid(1.0);
            let min_period = (0.68 * self.sample_rate / self.tracked_f0_hz.max(30.0)) as usize;
            self.refractory_samples = min_period.max(4);
        }
        self.prev_track = track_sig;

        // 3. Advance anti-aliased sub-harmonic oscillator.
        let sub_hz = self.sub_frequency_hz().clamp(15.0, self.sample_rate * 0.40);
        let dt = sub_hz / self.sample_rate;
        let p = self.sub_phase as f32;

        let raw_sub = match self.waveform {
            SubWaveform::Square => {
                let naive = if p < 0.5 { 1.0 } else { -1.0 };
                let p_half = if p + 0.5 >= 1.0 { p - 0.5 } else { p + 0.5 };
                naive + poly_blep(p, dt) - poly_blep(p_half, dt)
            }
            SubWaveform::Triangle => {
                // 0.0 -> 0.0, 0.25 -> +1.0, 0.75 -> -1.0, 1.0 -> 0.0
                let naive = if p < 0.25 {
                    4.0 * p
                } else if p < 0.75 {
                    2.0 - 4.0 * p
                } else {
                    4.0 * p - 4.0
                };
                let p_peak = (p + 0.75).rem_euclid(1.0);
                let p_trough = (p + 0.25).rem_euclid(1.0);
                naive - 4.0 * dt * poly_blamp(p_peak, dt) + 4.0 * dt * poly_blamp(p_trough, dt)
            }
        };

        self.sub_phase = (self.sub_phase + dt as f64).rem_euclid(1.0);

        // Smooth gate when signal is silent
        let env_gate = (self.fund_env * 2.2).min(1.2);
        let sub_scaled = raw_sub * env_gate;

        // 4. Dynamic waveshaping modulated by dry mid-range energy.
        let base_drive = self.drive.process_sample();
        let sub_lvl = self.sub_level.process_sample();
        let mix = self.mix.process_sample();

        let eff_drive = (base_drive * (1.0 + self.mid_energy_depth * (self.mid_env * 5.0).min(4.0)))
            .clamp(0.5, 18.0);
        let bias = 0.14 * (self.mid_env * 3.0).min(1.0);
        let norm = base_drive.tanh().max(0.25);
        let shaped = ((sub_scaled * eff_drive + bias).tanh() - bias.tanh()) / norm;

        let (toned, _, _) = self.tone_lp.process(shaped * sub_lvl);
        let dc_out = toned - self.dc_x1 + 0.995 * self.dc_y1;
        self.dc_x1 = toned;
        self.dc_y1 = flush_denormal(dc_out);

        // 5. Blend dry + saturated sub-harmonic
        let out_l = in_l * (1.0 - 0.35 * mix) + dc_out * mix;
        let out_r = in_r * (1.0 - 0.35 * mix) + dc_out * mix;
        (out_l, out_r)
    }

    /// Process a stereo block in place.
    pub fn process_block_stereo(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}

impl Processor for SubHarmonicSaturator {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let (l, r) = self.process_stereo(sample, sample);
        0.5 * (l + r)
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
    fn silence_and_dc_smoke() {
        let mut sat = SubHarmonicSaturator::new(48_000.0);
        for _ in 0..2048 {
            let (l, r) = sat.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }

        sat.reset();
        sat.set_mix(1.0);
        for _ in 0..4096 {
            let (l, r) = sat.process_stereo(0.4, 0.4);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn locks_to_fundamental_and_generates_sub_octave() {
        let sr = 48_000.0;
        let mut sat = SubHarmonicSaturator::new(sr);
        sat.set_interval(SubInterval::SubOctave);
        sat.set_waveform(SubWaveform::Triangle);
        sat.set_mix(1.0);

        let mut wet = Vec::with_capacity(8192);
        for i in 0..12_288 {
            let s = (TAU * 220.0 * i as f32 / sr).sin() * 0.6;
            let (l, r) = sat.process_stereo(s, s);
            if i >= 4096 {
                wet.push(0.5 * (l + r));
            }
        }

        assert!(sat.is_locked(), "expected pitch lock on 220 Hz sine");
        assert!(
            (sat.tracked_fundamental_hz() - 220.0).abs() < 12.0,
            "expected ~220 Hz, got {}",
            sat.tracked_fundamental_hz()
        );

        let sub_mag = dft_mag(&wet, 110.0, sr);
        assert!(sub_mag > 0.1, "expected strong 110 Hz sub-octave, got {sub_mag}");
    }

    #[test]
    fn sub_fifth_interval_tracks_two_thirds_frequency() {
        let sr = 48_000.0;
        let mut sat = SubHarmonicSaturator::new(sr);
        sat.set_interval(SubInterval::SubFifth);
        sat.set_waveform(SubWaveform::Triangle);
        sat.set_mix(1.0);

        let mut wet = Vec::with_capacity(8192);
        for i in 0..12_288 {
            let s = (TAU * 300.0 * i as f32 / sr).sin() * 0.6;
            let (l, r) = sat.process_stereo(s, s);
            if i >= 4096 {
                wet.push(0.5 * (l + r));
            }
        }

        let fifth_mag = dft_mag(&wet, 200.0, sr);
        let oct_mag = dft_mag(&wet, 150.0, sr);
        assert!(
            fifth_mag > oct_mag * 2.0 && fifth_mag > 0.08,
            "expected strong 200 Hz sub-fifth ({fifth_mag}) > 150 Hz ({oct_mag})"
        );
    }

    #[test]
    fn mid_range_energy_modulates_sub_saturation() {
        let sr = 48_000.0;
        let mut sat_low_only = SubHarmonicSaturator::new(sr);
        sat_low_only.set_waveform(SubWaveform::Triangle);
        sat_low_only.set_tone_hz(2000.0);
        sat_low_only.set_drive(1.5);
        sat_low_only.set_mid_energy_depth(3.0);
        sat_low_only.set_mix(1.0);

        let mut sat_with_mid = sat_low_only.clone();
        let mut out_a = Vec::new();
        let mut out_b = Vec::new();

        for i in 0..8192 {
            let fund = (TAU * 160.0 * i as f32 / sr).sin() * 0.5;
            let mid = (TAU * 1100.0 * i as f32 / sr).sin() * 0.45;
            let (la, _) = sat_low_only.process_stereo(fund, fund);
            let (lb, _) = sat_with_mid.process_stereo(fund + mid, fund + mid);
            if i >= 4096 {
                out_a.push(la);
                out_b.push(lb);
            }
        }

        assert!(
            sat_with_mid.mid_energy() > sat_low_only.mid_energy() * 3.0,
            "mid_energy should track mid-range energy"
        );
        // Upper harmonic (3rd harmonic of 80 Hz sub = 240 Hz, 5th = 400 Hz) increases with saturation drive
        let harm_a = dft_mag(&out_a, 240.0, sr) + dft_mag(&out_a, 400.0, sr);
        let harm_b = dft_mag(&out_b, 240.0, sr) + dft_mag(&out_b, 400.0, sr);
        assert!(
            harm_b > harm_a * 1.2,
            "mid-driven saturation should increase sub harmonics ({harm_b} vs {harm_a})"
        );
    }

    #[test]
    fn square_and_triangle_modes_differ_harmonically() {
        let sr = 48_000.0;
        let mut sq = SubHarmonicSaturator::new(sr);
        sq.set_waveform(SubWaveform::Square);
        sq.set_tone_hz(2500.0);
        sq.set_drive(1.0);
        sq.set_mix(1.0);

        let mut tri = sq.clone();
        tri.set_waveform(SubWaveform::Triangle);

        let mut out_sq = Vec::new();
        let mut out_tri = Vec::new();
        for i in 0..8192 {
            let s = (TAU * 200.0 * i as f32 / sr).sin() * 0.6;
            let (ls, _) = sq.process_stereo(s, s);
            let (lt, _) = tri.process_stereo(s, s);
            if i >= 4096 {
                out_sq.push(ls);
                out_tri.push(lt);
            }
        }

        let sq_3rd = dft_mag(&out_sq, 300.0, sr);
        let tri_3rd = dft_mag(&out_tri, 300.0, sr);
        assert!(
            sq_3rd > tri_3rd * 1.5,
            "square 3rd harmonic ({sq_3rd}) should exceed triangle ({tri_3rd})"
        );
    }

    #[test]
    fn extreme_parameters_and_nan_safety() {
        let mut sat = SubHarmonicSaturator::new(f32::NAN);
        sat.set_sub_level(f32::INFINITY);
        sat.set_drive(f32::NAN);
        sat.set_mid_energy_depth(-10.0);
        sat.set_mid_band_hz(f32::NAN);
        sat.set_tone_hz(100_000.0);
        sat.set_pll_strength(f32::NEG_INFINITY);
        sat.set_mix(f32::NAN);

        for i in 0..4096 {
            let x = if i % 50 == 0 { f32::NAN } else { 8.0 };
            let (l, r) = sat.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn randomized_robustness() {
        let sr = 44_100.0;
        let mut sat = SubHarmonicSaturator::new(sr);
        let mut rng = Rng::new(0x50B0_FA57_1234_ABCD);

        for i in 0..20_000 {
            if i % 512 == 0 {
                sat.set_drive(rng.next_f32_range(0.5, 10.0));
                sat.set_tone_hz(rng.next_f32_range(80.0, 4000.0));
                sat.set_mix(rng.next_f32_range(0.0, 1.0));
            }
            let l = rng.next_f32_range(-1.0, 1.0);
            let r = rng.next_f32_range(-1.0, 1.0);
            let (ol, or) = sat.process_stereo(l, r);
            assert!(ol.is_finite() && or.is_finite());
            assert!(ol.abs() < 16.0 && or.abs() < 16.0);
        }
    }
}
