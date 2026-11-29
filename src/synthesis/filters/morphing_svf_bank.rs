//! Zero-delay feedback (TPT) state-variable filter bank with continuous
//! LP -> BP -> HP -> Notch response morphing, serial/parallel routing, and
//! per-band logarithmic frequency spread.

use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::PI;

/// Maximum SVF bands supported by [`MorphingSvfBank`].
pub const MAX_SVF_BANK_BANDS: usize = 8;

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
    if !x.is_finite() || x.abs() < 1e-20 {
        0.0
    } else {
        x
    }
}

/// Signal routing across active bands in [`MorphingSvfBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SvfBankRouting {
    #[default]
    Parallel,
    Serial,
}

#[derive(Debug, Clone, Copy, Default)]
struct TptSvfBand {
    ic1eq: f32,
    ic2eq: f32,
    gain: f32,
    morph_offset: f32,
}

impl TptSvfBand {
    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    #[inline(always)]
    fn process(&mut self, x: f32, g: f32, k: f32, morph: f32) -> f32 {
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;

        let v3 = x - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = flush_denormal(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal(2.0 * v2 - self.ic2eq);

        let lp = v2;
        let bp = k * v1; // Unity-gain at resonance
        let hp = x - k * v1 - v2;
        let notch = lp + hp;

        let m = (morph + self.morph_offset).clamp(0.0, 3.0);
        let out = if m < 1.0 {
            lp + (bp - lp) * m
        } else if m < 2.0 {
            bp + (hp - bp) * (m - 1.0)
        } else {
            hp + (notch - hp) * (m - 2.0)
        };
        out * self.gain
    }
}

/// Multi-band TPT SVF bank with continuous LP -> BP -> HP -> Notch morphing.
#[derive(Debug, Clone)]
pub struct MorphingSvfBank {
    sample_rate: f32,
    num_bands: usize,
    routing: SvfBankRouting,
    bands: [TptSvfBand; MAX_SVF_BANK_BANDS],

    cutoff_smoother: ParameterSmoother,
    q_smoother: ParameterSmoother,
    morph_smoother: ParameterSmoother,
    spread_smoother: ParameterSmoother,
    mix_smoother: ParameterSmoother,
}

impl Default for MorphingSvfBank {
    fn default() -> Self {
        Self::new(48_000.0, 4)
    }
}

impl MorphingSvfBank {
    /// Create a new morphing SVF bank with `num_bands` (`1..=MAX_SVF_BANK_BANDS`).
    pub fn new(sample_rate: f32, num_bands: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let mut bands = [TptSvfBand::default(); MAX_SVF_BANK_BANDS];
        for b in &mut bands {
            b.gain = 1.0;
        }
        Self {
            sample_rate: sr,
            num_bands: num_bands.clamp(1, MAX_SVF_BANK_BANDS),
            routing: SvfBankRouting::Parallel,
            bands,
            cutoff_smoother: ParameterSmoother::new(sr, 10.0, 1000.0),
            q_smoother: ParameterSmoother::new(sr, 10.0, 0.707),
            morph_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            spread_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            mix_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
        }
    }

    /// Set parallel or serial routing across active bands.
    pub fn set_routing(&mut self, routing: SvfBankRouting) {
        self.routing = routing;
    }

    /// Current routing mode.
    pub fn routing(&self) -> SvfBankRouting {
        self.routing
    }

    /// Active band count (`1..=MAX_SVF_BANK_BANDS`).
    pub fn num_bands(&self) -> usize {
        self.num_bands
    }

    /// Set active band count (`1..=MAX_SVF_BANK_BANDS`).
    pub fn set_num_bands(&mut self, count: usize) {
        self.num_bands = count.clamp(1, MAX_SVF_BANK_BANDS);
    }

    /// Set base center/cutoff frequency in Hz (smoothed).
    pub fn set_cutoff_hz(&mut self, freq_hz: f32) {
        self.cutoff_smoother
            .set_target(sanitize(freq_hz, 1000.0, 20.0, self.sample_rate * 0.45));
    }

    /// Instantly set base center/cutoff frequency without smoothing.
    pub fn reset_cutoff_hz(&mut self, freq_hz: f32) {
        self.cutoff_smoother
            .reset(sanitize(freq_hz, 1000.0, 20.0, self.sample_rate * 0.45));
    }

    /// Set resonance Q (`0.5..=20.0`, smoothed).
    pub fn set_q(&mut self, q: f32) {
        self.q_smoother.set_target(sanitize(q, 0.707, 0.5, 20.0));
    }

    /// Set response morph (`0.0 = LP`, `1.0 = BP`, `2.0 = HP`, `3.0 = Notch`).
    pub fn set_morph(&mut self, morph: f32) {
        self.morph_smoother
            .set_target(sanitize(morph, 0.0, 0.0, 3.0));
    }

    /// Set normalized response morph (`0.0..=1.0`, maps to `0.0..=3.0`).
    pub fn set_morph_normalized(&mut self, norm: f32) {
        self.set_morph(sanitize(norm, 0.0, 0.0, 1.0) * 3.0);
    }

    /// Set total logarithmic frequency spread across bands in octaves (`0.0..=6.0`).
    pub fn set_spread_octaves(&mut self, octaves: f32) {
        self.spread_smoother
            .set_target(sanitize(octaves, 0.0, 0.0, 6.0));
    }

    /// Set output gain multiplier (`0.0..=2.0`) for band `index`.
    pub fn set_band_gain(&mut self, index: usize, gain: f32) {
        if let Some(b) = self.bands.get_mut(index) {
            b.gain = sanitize(gain, 1.0, 0.0, 2.0);
        }
    }

    /// Set per-band morph offset (`-3.0..=3.0`) for band `index`.
    pub fn set_band_morph_offset(&mut self, index: usize, offset: f32) {
        if let Some(b) = self.bands.get_mut(index) {
            b.morph_offset = sanitize(offset, 0.0, -3.0, 3.0);
        }
    }

    /// Compute the current center frequency in Hz for band `index`.
    pub fn band_frequency(&self, index: usize) -> Option<f32> {
        if index >= self.num_bands {
            return None;
        }
        let base = self.cutoff_smoother.current_value();
        let spread = self.spread_smoother.current_value();
        if self.num_bands <= 1 || spread <= 0.0 {
            return Some(base);
        }
        let pos = index as f32 / (self.num_bands - 1) as f32 - 0.5;
        Some((base * 2.0_f32.powf(pos * spread)).clamp(20.0, self.sample_rate * 0.45))
    }

    /// Set dry/wet mix (`0.0..=1.0`, smoothed).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix_smoother.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Reset all band integrator states.
    pub fn reset(&mut self) {
        for b in &mut self.bands {
            b.reset();
        }
    }

    /// Process a single sample.
    #[inline(always)]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let x = if input.is_finite() { input } else { 0.0 };
        let base_cutoff = self.cutoff_smoother.process_sample();
        let q = self.q_smoother.process_sample();
        let morph = self.morph_smoother.process_sample();
        let spread = self.spread_smoother.process_sample();
        let mix = self.mix_smoother.process_sample();

        let k = 1.0 / q;
        let max_f = self.sample_rate * 0.45;
        let n = self.num_bands;

        let wet = match self.routing {
            SvfBankRouting::Parallel => {
                let mut sum = 0.0f32;
                for i in 0..n {
                    let pos = if n <= 1 { 0.0 } else { i as f32 / (n - 1) as f32 - 0.5 };
                    let fc = (base_cutoff * 2.0_f32.powf(pos * spread)).clamp(20.0, max_f);
                    let g = (PI * fc / self.sample_rate).tan();
                    sum += self.bands[i].process(x, g, k, morph);
                }
                sum / n as f32
            }
            SvfBankRouting::Serial => {
                let mut acc = x;
                for i in 0..n {
                    let pos = if n <= 1 { 0.0 } else { i as f32 / (n - 1) as f32 - 0.5 };
                    let fc = (base_cutoff * 2.0_f32.powf(pos * spread)).clamp(20.0, max_f);
                    let g = (PI * fc / self.sample_rate).tan();
                    acc = self.bands[i].process(acc, g, k, morph);
                }
                acc
            }
        };

        x * (1.0 - mix) + wet * mix
    }

    /// Process a block of samples in-place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for s in buffer.iter_mut() {
            *s = self.process_sample(*s);
        }
    }
}

impl Processor for MorphingSvfBank {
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

    fn gain_at(bank: &mut MorphingSvfBank, freq_hz: f32, sr: f32) -> f32 {
        bank.reset();
        let n = 4096;
        let mut in_e = 0.0f32;
        let mut out_e = 0.0f32;
        for i in 0..n {
            let x = (TAU * freq_hz * i as f32 / sr).sin();
            let y = bank.process_sample(x);
            assert!(y.is_finite());
            if i >= 2048 {
                in_e += x * x;
                out_e += y * y;
            }
        }
        (out_e / in_e.max(1e-12)).sqrt()
    }

    #[test]
    fn lp_bp_hp_notch_morph_responses_match_expectations() {
        let sr = 48_000.0;
        let mut bank = MorphingSvfBank::new(sr, 1);
        bank.reset_cutoff_hz(1000.0);

        // 0.0 = LP
        bank.set_morph(0.0);
        for _ in 0..4096 { bank.process_sample(0.0); }
        assert!(gain_at(&mut bank, 100.0, sr) > 0.9);
        assert!(gain_at(&mut bank, 10_000.0, sr) < 0.1);

        // 1.0 = BP
        bank.set_morph(1.0);
        for _ in 0..4096 { bank.process_sample(0.0); }
        assert!(gain_at(&mut bank, 1000.0, sr) > 0.85);
        assert!(gain_at(&mut bank, 100.0, sr) < 0.2);

        // 2.0 = HP
        bank.set_morph(2.0);
        for _ in 0..4096 { bank.process_sample(0.0); }
        assert!(gain_at(&mut bank, 10_000.0, sr) > 0.9);
        assert!(gain_at(&mut bank, 100.0, sr) < 0.1);

        // 3.0 = Notch
        bank.set_morph(3.0);
        for _ in 0..4096 { bank.process_sample(0.0); }
        assert!(gain_at(&mut bank, 100.0, sr) > 0.9);
        assert!(gain_at(&mut bank, 1000.0, sr) < 0.15);
    }

    #[test]
    fn serial_routing_steepens_rolloff_and_spread_distributes_bands() {
        let sr = 48_000.0;
        let mut bank1 = MorphingSvfBank::new(sr, 1);
        let mut bank4 = MorphingSvfBank::new(sr, 4);
        bank4.set_routing(SvfBankRouting::Serial);
        bank1.reset_cutoff_hz(500.0);
        bank4.reset_cutoff_hz(500.0);

        let g1 = gain_at(&mut bank1, 4000.0, sr);
        let g4 = gain_at(&mut bank4, 4000.0, sr);
        assert!(g4 < g1 * 0.1, "serial 4-band should roll off much steeper: g1={g1}, g4={g4}");

        bank4.set_spread_octaves(2.0);
        for _ in 0..4096 { bank4.process_sample(0.0); }
        let f0 = bank4.band_frequency(0).unwrap();
        let f3 = bank4.band_frequency(3).unwrap();
        assert!((f3 / f0 - 4.0).abs() < 0.2, "expected 2-octave spread: {f0}..{f3}");
    }

    #[test]
    fn silence_dc_and_extreme_nan_stay_finite() {
        let sr = 48_000.0;
        let mut bank = MorphingSvfBank::new(sr, 4);
        for _ in 0..256 {
            assert_eq!(bank.process_sample(0.0), 0.0);
        }
        bank.set_cutoff_hz(f32::NAN);
        bank.set_q(f32::INFINITY);
        bank.set_morph(f32::NEG_INFINITY);
        bank.set_spread_octaves(f32::NAN);
        assert!(bank.process_sample(f32::NAN).is_finite());
        assert!(bank.process_sample(f32::INFINITY).is_finite());
        for _ in 0..1024 {
            assert!(bank.process_sample(1.0).is_finite());
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let sr = 48_000.0;
        let mut bank = MorphingSvfBank::new(sr, 8);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            if i % 256 == 0 {
                bank.set_cutoff_hz(200.0 + (r + 1.0) * 4000.0);
                bank.set_morph((r + 1.0) * 1.5);
                bank.set_q(0.5 + (r + 1.0) * 4.0);
                bank.set_routing(if (state & 1) == 0 {
                    SvfBankRouting::Parallel
                } else {
                    SvfBankRouting::Serial
                });
            }
            let x = if i % 509 == 13 { f32::NAN } else { r };
            let y = bank.process_sample(x);
            assert!(y.is_finite(), "non-finite at {i}: {y}");
        }
    }
}
