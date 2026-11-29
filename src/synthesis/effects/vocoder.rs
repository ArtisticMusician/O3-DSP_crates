//! Classic multi-band channel vocoder with formant shifting and sibilance pass-through.
//!
//! Splits both modulator (voice/percussion) and carrier (synth/pad) through a
//! logarithmically spaced 4th-order TPT SVF bandpass filterbank (`4..=32` bands),
//! extracts per-band envelopes with configurable attack/release, and imparts the
//! modulator's spectral envelope onto the stereo carrier.

use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::utils::ParameterSmoother;
use std::f32::consts::PI;

/// Maximum number of vocoder analysis/synthesis bands.
pub const MAX_VOCODER_BANDS: usize = 32;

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
    if !x.is_finite() || x.abs() < 1e-20 { 0.0 } else { x }
}

#[derive(Debug, Clone, Copy, Default)]
struct SvfBandpass2 {
    ic1eq: f32,
    ic2eq: f32,
}

impl SvfBandpass2 {
    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    #[inline(always)]
    fn process_bp(&mut self, v0: f32, a1: f32, a2: f32, a3: f32, k: f32) -> f32 {
        let v3 = v0 - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = flush_denormal(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal(2.0 * v2 - self.ic2eq);
        k * v1
    }

    #[inline(always)]
    fn process_hp(&mut self, v0: f32, a1: f32, a2: f32, a3: f32, k: f32) -> f32 {
        let v3 = v0 - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = flush_denormal(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal(2.0 * v2 - self.ic2eq);
        v0 - k * v1 - v2
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct VocoderBand {
    mod_bp1: SvfBandpass2,
    mod_bp2: SvfBandpass2,
    car_l1: SvfBandpass2,
    car_l2: SvfBandpass2,
    car_r1: SvfBandpass2,
    car_r2: SvfBandpass2,
    envelope: f32,
}

impl VocoderBand {
    fn reset(&mut self) {
        self.mod_bp1.reset();
        self.mod_bp2.reset();
        self.car_l1.reset();
        self.car_l2.reset();
        self.car_r1.reset();
        self.car_r2.reset();
        self.envelope = 0.0;
    }
}

/// Real-time, zero-allocation multi-band channel vocoder.
#[derive(Debug, Clone)]
pub struct Vocoder {
    sample_rate: f32,
    band_count: usize,
    min_hz: f32,
    max_hz: f32,
    q: f32,
    formant_shift_st: f32,
    attack_coef: f32,
    release_coef: f32,
    sibilance_mix: f32,
    output_gain: ParameterSmoother,
    mix: ParameterSmoother,
    bands: [VocoderBand; MAX_VOCODER_BANDS],
    mod_freqs: [f32; MAX_VOCODER_BANDS],
    car_freqs: [f32; MAX_VOCODER_BANDS],
    sib_hp: SvfBandpass2,
}

impl Default for Vocoder {
    fn default() -> Self {
        Self::new(48_000.0, 16)
    }
}

impl Vocoder {
    /// Create a new channel vocoder with `num_bands` (`4..=32`) logarithmically spaced bands.
    pub fn new(sample_rate: f32, num_bands: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let count = num_bands.clamp(4, MAX_VOCODER_BANDS);
        let mut voc = Self {
            sample_rate: sr,
            band_count: count,
            min_hz: 80.0,
            max_hz: 10_000.0f32.min(sr * 0.42),
            q: 5.0,
            formant_shift_st: 0.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            sibilance_mix: 0.0,
            output_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            bands: [VocoderBand::default(); MAX_VOCODER_BANDS],
            mod_freqs: [440.0; MAX_VOCODER_BANDS],
            car_freqs: [440.0; MAX_VOCODER_BANDS],
            sib_hp: SvfBandpass2::default(),
        };
        voc.set_attack_ms(5.0);
        voc.set_release_ms(35.0);
        voc.recompute_frequencies();
        voc
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Number of active vocoder bands.
    #[inline(always)]
    pub fn band_count(&self) -> usize {
        self.band_count
    }

    /// Current envelope value for band `index`.
    pub fn band_envelope(&self, index: usize) -> f32 {
        if index < self.band_count {
            self.bands[index].envelope
        } else {
            0.0
        }
    }

    /// Set filterbank frequency span in Hz (`40.0..=0.45 * sample_rate`).
    pub fn set_frequency_range(&mut self, min_hz: f32, max_hz: f32) {
        let lo = sanitize(min_hz, 80.0, 40.0, self.sample_rate * 0.35);
        let hi = sanitize(
            max_hz,
            10_000.0,
            (lo * 1.5).min(self.sample_rate * 0.45),
            self.sample_rate * 0.45,
        );
        self.min_hz = lo;
        self.max_hz = hi;
        self.recompute_frequencies();
    }

    /// Set bandpass Q factor (`1.0..=16.0`).
    pub fn set_q(&mut self, q: f32) {
        self.q = sanitize(q, 5.0, 1.0, 16.0);
    }

    /// Set modulator envelope attack time in ms (`0.2..=200.0`).
    pub fn set_attack_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 5.0, 0.2, 200.0) * 0.001).max(1e-5);
        self.attack_coef = (-1.0 / (t * self.sample_rate)).exp();
    }

    /// Set modulator envelope release time in ms (`1.0..=1000.0`).
    pub fn set_release_ms(&mut self, ms: f32) {
        let t = (sanitize(ms, 35.0, 1.0, 1_000.0) * 0.001).max(1e-5);
        self.release_coef = (-1.0 / (t * self.sample_rate)).exp();
    }

    /// Shift carrier filterbank center frequencies relative to modulator in semitones (`-12.0..=12.0`).
    pub fn set_formant_shift_semitones(&mut self, semitones: f32) {
        self.formant_shift_st = sanitize(semitones, 0.0, -12.0, 12.0);
        self.recompute_frequencies();
    }

    /// Set high-pass modulator sibilance pass-through level (`0.0..=1.0`).
    pub fn set_sibilance_mix(&mut self, mix: f32) {
        self.sibilance_mix = sanitize(mix, 0.0, 0.0, 1.0);
    }

    /// Set output trim in dB (`-24.0..=24.0`).
    pub fn set_output_gain_db(&mut self, gain_db: f32) {
        let db = sanitize(gain_db, 0.0, -24.0, 24.0);
        self.output_gain.set_target(db_to_linear_approx(db));
    }

    /// Set wet/dry carrier mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear all filter and envelope state.
    pub fn reset(&mut self) {
        for b in self.bands.iter_mut().take(self.band_count) {
            b.reset();
        }
        self.sib_hp.reset();
    }

    fn recompute_frequencies(&mut self) {
        let ratio = (self.max_hz / self.min_hz).max(1.01);
        let shift_mul = 2.0f32.powf(self.formant_shift_st / 12.0);
        let max_nyq = self.sample_rate * 0.45;
        let denom = (self.band_count - 1).max(1) as f32;

        for i in 0..self.band_count {
            let t = i as f32 / denom;
            let mf = (self.min_hz * ratio.powf(t)).clamp(20.0, max_nyq);
            let cf = (mf * shift_mul).clamp(20.0, max_nyq);
            self.mod_freqs[i] = mf;
            self.car_freqs[i] = cf;
        }
    }

    #[inline(always)]
    fn svf_coeffs(fc: f32, q: f32, sr: f32) -> (f32, f32, f32, f32) {
        let g = (PI * fc / sr).tan();
        let k = 1.0 / q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        (a1, a2, a3, k)
    }

    /// Process one stereo carrier pair with a mono modulator sample.
    #[inline]
    pub fn process_stereo(
        &mut self,
        carrier_left: f32,
        carrier_right: f32,
        modulator: f32,
    ) -> (f32, f32) {
        let out_gain = self.output_gain.process_sample();
        let mix = self.mix.process_sample();

        let cl = if carrier_left.is_finite() { carrier_left } else { 0.0 };
        let cr = if carrier_right.is_finite() { carrier_right } else { 0.0 };
        let m = if modulator.is_finite() { modulator } else { 0.0 };

        let mut sum_l = 0.0f32;
        let mut sum_r = 0.0f32;
        let sr = self.sample_rate;
        let q = self.q;

        for i in 0..self.band_count {
            let (ma1, ma2, ma3, mk) = Self::svf_coeffs(self.mod_freqs[i], q, sr);
            let (ca1, ca2, ca3, ck) = Self::svf_coeffs(self.car_freqs[i], q, sr);

            let band = &mut self.bands[i];
            let m1 = band.mod_bp1.process_bp(m, ma1, ma2, ma3, mk);
            let m2 = band.mod_bp2.process_bp(m1, ma1, ma2, ma3, mk);
            let rect = m2.abs();
            let coef = if rect > band.envelope {
                self.attack_coef
            } else {
                self.release_coef
            };
            band.envelope = flush_denormal(coef * band.envelope + (1.0 - coef) * rect);

            let c_l1 = band.car_l1.process_bp(cl, ca1, ca2, ca3, ck);
            let c_l2 = band.car_l2.process_bp(c_l1, ca1, ca2, ca3, ck);

            let c_r1 = band.car_r1.process_bp(cr, ca1, ca2, ca3, ck);
            let c_r2 = band.car_r2.process_bp(c_r1, ca1, ca2, ca3, ck);

            let env = band.envelope * 2.5;
            sum_l += c_l2 * env;
            sum_r += c_r2 * env;
        }

        if self.sibilance_mix > 1e-5 {
            let (sa1, sa2, sa3, sk) = Self::svf_coeffs(4_500.0f32.min(sr * 0.45), 0.707, sr);
            let sib = self.sib_hp.process_hp(m, sa1, sa2, sa3, sk) * self.sibilance_mix;
            sum_l += sib;
            sum_r += sib;
        }

        let wet_l = (sum_l * out_gain).tanh();
        let wet_r = (sum_r * out_gain).tanh();

        (
            cl * (1.0 - mix) + wet_l * mix,
            cr * (1.0 - mix) + wet_r * mix,
        )
    }

    /// Process one mono `(carrier, modulator)` pair.
    #[inline(always)]
    pub fn process_sample(&mut self, carrier: f32, modulator: f32) -> f32 {
        self.process_stereo(carrier, carrier, modulator).0
    }

    /// Process mono carrier and modulator slices into `output`.
    pub fn process_block(&mut self, carrier: &[f32], modulator: &[f32], output: &mut [f32]) {
        let len = carrier.len().min(modulator.len()).min(output.len());
        for i in 0..len {
            output[i] = self.process_sample(carrier[i], modulator[i]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn tone_mag(buf: &[f32], freq_hz: f32, sr: f32) -> f32 {
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (i, &s) in buf.iter().enumerate() {
            let phase = TAU * freq_hz * i as f32 / sr;
            re += s * phase.cos();
            im -= s * phase.sin();
        }
        (re * re + im * im).sqrt() / buf.len() as f32
    }

    #[test]
    fn silent_modulator_yields_silence_even_with_loud_carrier() {
        let sr = 48_000.0;
        let mut voc = Vocoder::new(sr, 16);
        for i in 0..4_096 {
            let car = (TAU * 220.0 * i as f32 / sr).sin() * 0.8;
            let y = voc.process_sample(car, 0.0);
            assert!(y.abs() < 1e-6);
        }
    }

    #[test]
    fn modulator_shapes_broadband_carrier_spectrum() {
        let sr = 48_000.0;
        let mut voc = Vocoder::new(sr, 16);
        let mut out = Vec::with_capacity(16_000);
        for i in 0..16_000 {
            let mod_sig = (TAU * 1_000.0 * i as f32 / sr).sin() * 0.6;
            // Rich harmonic carrier (200 Hz saw-like sum)
            let mut car = 0.0f32;
            for h in 1..=10 {
                car += (TAU * 200.0 * h as f32 * i as f32 / sr).sin() / h as f32;
            }
            out.push(voc.process_sample(car * 0.3, mod_sig));
        }

        let tail = &out[8_000..];
        let e_1000 = tone_mag(tail, 1_000.0, sr);
        let e_200 = tone_mag(tail, 200.0, sr);
        assert!(
            e_1000 > e_200 * 3.0 && e_1000 > 1e-3,
            "vocoder did not imprint 1 kHz formant: 1k={e_1000}, 200={e_200}"
        );
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut voc = Vocoder::new(48_000.0, 32);
        voc.set_frequency_range(f32::NAN, f32::INFINITY);
        voc.set_q(f32::NEG_INFINITY);
        voc.set_attack_ms(f32::NAN);
        voc.set_release_ms(f32::NAN);
        voc.set_formant_shift_semitones(f32::NAN);
        voc.set_sibilance_mix(f32::NAN);
        voc.set_output_gain_db(f32::NAN);
        voc.set_mix(f32::NAN);

        for i in 0..1024 {
            let (l, r) = voc.process_stereo(
                if i % 2 == 0 { 1e4 } else { -1e4 },
                f32::NAN,
                1e4,
            );
            assert!(l.is_finite() && r.is_finite());
        }

        voc.reset();
        assert_eq!(voc.process_sample(1.0, 0.0), 0.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut voc = Vocoder::new(48_000.0, 16);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = voc.process_stereo(x, -x, r);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
