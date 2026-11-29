//! Three-band stereo imager with bass-mono summing, real-time phase correlation
//! metering, and an automatic mono-compatibility safety guard.
//!
//! Splits the stereo pair into Low, Mid, and High bands using 4th-order Linkwitz-Riley
//! crossovers, applies independent smoothed Mid/Side width per band, and optionally
//! attenuates excessive side energy when phase correlation drops below a target floor.

use crate::synthesis::effects::mid_side::MidSideCodec;
use crate::synthesis::filters::{CrossoverOrder, LinkwitzRileyCrossover};
use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::utils::ParameterSmoother;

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

/// Real-time, zero-allocation 3-band stereo imager with mono compatibility.
#[derive(Debug, Clone)]
pub struct StereoImager {
    sample_rate: f32,
    low_xo_l: LinkwitzRileyCrossover,
    low_xo_r: LinkwitzRileyCrossover,
    high_xo_l: LinkwitzRileyCrossover,
    high_xo_r: LinkwitzRileyCrossover,
    widths: [ParameterSmoother; 3],
    bass_mono: bool,
    mono_safe: bool,
    min_correlation: f32,
    mono_check: bool,
    balance: ParameterSmoother,
    output_gain: ParameterSmoother,
    corr_coef: f32,
    pow_ll: f32,
    pow_rr: f32,
    pow_lr: f32,
    correlation: f32,
    safety_attack_coef: f32,
    safety_release_coef: f32,
    side_safety_gain: f32,
}

impl Default for StereoImager {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl StereoImager {
    /// Create a new 3-band stereo imager (`150 Hz` / `2.5 kHz` crossovers, unity widths).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let low_hz = 150.0f32.min(sr * 0.45);
        let high_hz = 2_500.0f32.min(sr * 0.45);
        Self {
            sample_rate: sr,
            low_xo_l: LinkwitzRileyCrossover::new(sr, low_hz, CrossoverOrder::Fourth),
            low_xo_r: LinkwitzRileyCrossover::new(sr, low_hz, CrossoverOrder::Fourth),
            high_xo_l: LinkwitzRileyCrossover::new(sr, high_hz, CrossoverOrder::Fourth),
            high_xo_r: LinkwitzRileyCrossover::new(sr, high_hz, CrossoverOrder::Fourth),
            widths: [
                ParameterSmoother::new(sr, 10.0, 1.0),
                ParameterSmoother::new(sr, 10.0, 1.0),
                ParameterSmoother::new(sr, 10.0, 1.0),
            ],
            bass_mono: false,
            mono_safe: false,
            min_correlation: 0.0,
            mono_check: false,
            balance: ParameterSmoother::new(sr, 10.0, 0.0),
            output_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            corr_coef: (-1.0 / (0.050 * sr)).exp(),
            pow_ll: 0.0,
            pow_rr: 0.0,
            pow_lr: 0.0,
            correlation: 1.0,
            safety_attack_coef: (-1.0 / (0.005 * sr)).exp(),
            safety_release_coef: (-1.0 / (0.080 * sr)).exp(),
            side_safety_gain: 1.0,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current phase correlation in `[-1.0, +1.0]` (`+1.0` = mono, `0.0` = decorrelated, `-1.0` = anti-phase).
    #[inline(always)]
    pub fn correlation(&self) -> f32 {
        self.correlation
    }

    /// Current automatic mono-safety side multiplier in `[0.0, 1.0]`.
    #[inline(always)]
    pub fn side_safety_gain(&self) -> f32 {
        self.side_safety_gain
    }

    /// Set low and high crossover frequencies in Hz.
    pub fn set_crossovers(&mut self, low_hz: f32, high_hz: f32) {
        let lo = sanitize(low_hz, 150.0, 20.0, self.sample_rate * 0.40);
        let hi = sanitize(high_hz, 2_500.0, (lo + 20.0).min(self.sample_rate * 0.45), self.sample_rate * 0.45);
        self.low_xo_l.set_frequency(lo);
        self.low_xo_r.set_frequency(lo);
        self.high_xo_l.set_frequency(hi);
        self.high_xo_r.set_frequency(hi);
    }

    /// Set stereo width for band `0` (low), `1` (mid), or `2` (high) in `0.0..=2.0`.
    pub fn set_band_width(&mut self, band: usize, width: f32) {
        if let Some(smoother) = self.widths.get_mut(band) {
            smoother.set_target(sanitize(width, 1.0, 0.0, 2.0));
        }
    }

    /// Set stereo width for all three bands at once (`0.0..=2.0`).
    pub fn set_all_widths(&mut self, width: f32) {
        let w = sanitize(width, 1.0, 0.0, 2.0);
        for smoother in &mut self.widths {
            smoother.set_target(w);
        }
    }

    /// Collapse the low band to mono (`side = 0`) when enabled.
    pub fn set_bass_mono(&mut self, enabled: bool) {
        self.bass_mono = enabled;
    }

    /// Enable or disable the automatic mono-compatibility side limiter.
    pub fn set_mono_safe(&mut self, enabled: bool) {
        self.mono_safe = enabled;
    }

    /// Set minimum allowed phase correlation (`-0.5..=0.8`) when `mono_safe` is enabled.
    pub fn set_min_correlation(&mut self, min_corr: f32) {
        self.min_correlation = sanitize(min_corr, 0.0, -0.5, 0.8);
    }

    /// Set stereo balance (`-1.0` = hard left, `0.0` = center, `+1.0` = hard right).
    pub fn set_balance(&mut self, balance: f32) {
        self.balance.set_target(sanitize(balance, 0.0, -1.0, 1.0));
    }

    /// Audition mono sum (`(L + R) * 0.5` on both channels).
    pub fn set_mono_check(&mut self, enabled: bool) {
        self.mono_check = enabled;
    }

    /// Set output trim in dB (`-24.0..=24.0`).
    pub fn set_output_gain_db(&mut self, gain_db: f32) {
        let db = sanitize(gain_db, 0.0, -24.0, 24.0);
        self.output_gain.set_target(db_to_linear_approx(db));
    }

    /// Clear crossover, correlation meter, and safety-guard state.
    pub fn reset(&mut self) {
        self.low_xo_l.reset();
        self.low_xo_r.reset();
        self.high_xo_l.reset();
        self.high_xo_r.reset();
        self.pow_ll = 0.0;
        self.pow_rr = 0.0;
        self.pow_lr = 0.0;
        self.correlation = 1.0;
        self.side_safety_gain = 1.0;
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let w0 = if self.bass_mono {
            let _ = self.widths[0].process_sample();
            0.0
        } else {
            self.widths[0].process_sample()
        };
        let w1 = self.widths[1].process_sample();
        let w2 = self.widths[2].process_sample();
        let bal = self.balance.process_sample();
        let out_gain = self.output_gain.process_sample();

        let (low_l, rest_l) = self.low_xo_l.process(left);
        let (low_r, rest_r) = self.low_xo_r.process(right);
        let (mid_l, high_l) = self.high_xo_l.process(rest_l);
        let (mid_r, high_r) = self.high_xo_r.process(rest_r);

        let codec = MidSideCodec::new();
        let f0 = codec.encode(low_l, low_r);
        let f1 = codec.encode(mid_l, mid_r);
        let f2 = codec.encode(high_l, high_r);

        let sum_mid = f0.mid + f1.mid + f2.mid;
        let raw_side = f0.side * w0 + f1.side * w1 + f2.side * w2;

        // Pre-guard correlation estimate for mono_safe feedback-free stability, or post-guard:
        // Measuring post-guard output allows the guard to settle smoothly at min_correlation
        // when mid > 0, and duck anti-phase side when mid == 0.
        let safety = self.side_safety_gain;
        let mut out_l = sum_mid + raw_side * safety;
        let mut out_r = sum_mid - raw_side * safety;

        // Update correlation meter on processed stereo image
        let c = self.corr_coef;
        self.pow_ll = flush_denormal(c * self.pow_ll + (1.0 - c) * (out_l * out_l));
        self.pow_rr = flush_denormal(c * self.pow_rr + (1.0 - c) * (out_r * out_r));
        self.pow_lr = flush_denormal(c * self.pow_lr + (1.0 - c) * (out_l * out_r));

        let denom = (self.pow_ll * self.pow_rr).sqrt();
        self.correlation = if denom > 1e-12 {
            (self.pow_lr / denom).clamp(-1.0, 1.0)
        } else {
            1.0
        };

        if self.mono_safe {
            let target_safety = if self.correlation < self.min_correlation {
                let span = (1.0 - self.min_correlation).max(0.1);
                let deficit = ((self.min_correlation - self.correlation) / span).clamp(0.0, 1.0);
                (1.0 - deficit).max(0.0)
            } else {
                1.0
            };
            let sc = if target_safety < self.side_safety_gain {
                self.safety_attack_coef
            } else {
                self.safety_release_coef
            };
            self.side_safety_gain =
                flush_denormal(sc * self.side_safety_gain + (1.0 - sc) * target_safety);
        } else {
            self.side_safety_gain = 1.0;
        }

        // Balance
        if bal < 0.0 {
            out_r *= 1.0 + bal;
        } else if bal > 0.0 {
            out_l *= 1.0 - bal;
        }

        if self.mono_check {
            let mono = sanitize_sample((out_l + out_r) * 0.5 * out_gain);
            return (mono, mono);
        }

        (sanitize_sample(out_l * out_gain), sanitize_sample(out_r * out_gain))
    }

    /// Process a stereo block in place.
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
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
        let mut imager = StereoImager::new(48_000.0);
        for _ in 0..2048 {
            let (l, r) = imager.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn unity_startup_preserves_signal_rms() {
        let sr = 48_000.0;
        let l_in = sine(440.0, sr, 8192, 0.5);
        let r_in = sine(660.0, sr, 8192, 0.4);
        let mut imager = StereoImager::new(sr);

        let mut l_out = l_in.clone();
        let mut r_out = r_in.clone();
        imager.process_block(&mut l_out, &mut r_out);

        assert!((rms(&l_out[2048..]) - rms(&l_in[2048..])).abs() < 0.02);
        assert!((rms(&r_out[2048..]) - rms(&r_in[2048..])).abs() < 0.02);
    }

    #[test]
    fn bass_mono_collapses_low_side_but_keeps_high_width() {
        let sr = 48_000.0;
        let mut imager = StereoImager::new(sr);
        imager.set_bass_mono(true);

        // 60 Hz anti-phase stereo -> should collapse to near zero
        let mut low_side = Vec::with_capacity(8192);
        for i in 0..8192 {
            let x = (TAU * 60.0 * i as f32 / sr).sin() * 0.5;
            let (l, r) = imager.process_stereo(x, -x);
            low_side.push((l - r) * 0.5);
        }
        assert!(rms(&low_side[4096..]) < 0.01, "bass side leaked: {}", rms(&low_side[4096..]));

        imager.reset();
        // 4 kHz anti-phase stereo -> should remain wide
        let mut high_side = Vec::with_capacity(8192);
        for i in 0..8192 {
            let x = (TAU * 4_000.0 * i as f32 / sr).sin() * 0.5;
            let (l, r) = imager.process_stereo(x, -x);
            high_side.push((l - r) * 0.5);
        }
        assert!(rms(&high_side[4096..]) > 0.3, "high side collapsed: {}", rms(&high_side[4096..]));
    }

    #[test]
    fn correlation_meter_reads_expected_values() {
        let sr = 48_000.0;
        let mut imager = StereoImager::new(sr);
        for i in 0..8192 {
            let x = (TAU * 440.0 * i as f32 / sr).sin() * 0.5;
            imager.process_stereo(x, x);
        }
        assert!((imager.correlation() - 1.0).abs() < 0.02, "mono corr={}", imager.correlation());

        imager.reset();
        for i in 0..8192 {
            let x = (TAU * 440.0 * i as f32 / sr).sin() * 0.5;
            imager.process_stereo(x, -x);
        }
        assert!((imager.correlation() + 1.0).abs() < 0.02, "antiphase corr={}", imager.correlation());
    }

    #[test]
    fn mono_safe_guard_attenuates_antiphase_side() {
        let sr = 48_000.0;
        let mut imager = StereoImager::new(sr);
        imager.set_mono_safe(true);
        imager.set_min_correlation(0.2);

        for i in 0..16_000 {
            let x = (TAU * 440.0 * i as f32 / sr).sin() * 0.5;
            imager.process_stereo(x, -x);
        }
        assert!(
            imager.side_safety_gain() < 0.2,
            "mono_safe did not pull down anti-phase side: {}",
            imager.side_safety_gain()
        );
    }

    #[test]
    fn mono_check_produces_identical_channels() {
        let sr = 48_000.0;
        let mut imager = StereoImager::new(sr);
        imager.set_mono_check(true);
        for i in 0..1024 {
            let l = (TAU * 300.0 * i as f32 / sr).sin() * 0.5;
            let r = (TAU * 700.0 * i as f32 / sr).cos() * 0.3;
            let (ol, or) = imager.process_stereo(l, r);
            assert!((ol - or).abs() < 1e-6);
        }
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut imager = StereoImager::new(48_000.0);
        imager.set_crossovers(f32::NAN, f32::INFINITY);
        imager.set_band_width(0, f32::NAN);
        imager.set_all_widths(f32::NEG_INFINITY);
        imager.set_min_correlation(f32::NAN);
        imager.set_balance(f32::NAN);
        imager.set_output_gain_db(f32::NAN);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            let (l, r) = imager.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        imager.reset();
        assert_eq!(imager.correlation(), 1.0);
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut imager = StereoImager::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = imager.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
