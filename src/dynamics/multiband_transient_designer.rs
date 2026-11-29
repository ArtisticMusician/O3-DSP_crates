//! Multiband 3/4-band phase-coherent Linkwitz-Riley transient designer.
//!
//! Splits stereo or mono audio into 3 or 4 phase-aligned bands using 4th-order
//! Linkwitz-Riley (`LR4`) crossovers in `f64` DF2T biquads with exact 2nd-order
//! allpass phase-compensation networks so the neutral band sum has 0 dB magnitude
//! ripple. Each band applies a stereo-linked dual-envelope (fast/slow) transient
//! designer with independent attack, sustain, gain, mute, and solo controls.

use crate::synthesis::math_utils::db_to_linear_approx;
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f64::consts::{PI, SQRT_2};

/// Maximum number of frequency bands supported by [`MultibandTransientDesigner`].
pub const MAX_BANDS: usize = 4;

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

#[inline(always)]
fn flush_denormal_f64(x: f64) -> f64 {
    if x.abs() < 1e-30 {
        0.0
    } else {
        x
    }
}

#[inline(always)]
fn time_ms_to_coef(ms: f32, sample_rate: f32) -> f32 {
    if ms <= 0.0 {
        0.0
    } else {
        (-1.0 / (ms * 0.001 * sample_rate)).exp()
    }
}

/// Number of active crossover bands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BandCount {
    /// Three bands split at `f1` and `f2` (e.g., 250 Hz and 2.5 kHz).
    #[default]
    Three,
    /// Four bands split at `f1`, `f2`, and `f3` (e.g., 150 Hz, 800 Hz, 4 kHz).
    Four,
}

/// Minimal `f64` DF2T biquad section for `LR4` crossovers and phase-compensation allpasses.
#[derive(Debug, Clone, Copy, Default)]
struct Biquad64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad64 {
    fn lowpass_butterworth(sample_rate: f64, freq_hz: f64) -> Self {
        let f = freq_hz.clamp(10.0, sample_rate * 0.45);
        let w0 = 2.0 * PI * f / sample_rate;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * (1.0 / SQRT_2));
        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        let b1 = (1.0 - cos_w0) * inv_a0;
        let b0 = 0.5 * b1;
        Self {
            b0,
            b1,
            b2: b0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn highpass_butterworth(sample_rate: f64, freq_hz: f64) -> Self {
        let f = freq_hz.clamp(10.0, sample_rate * 0.45);
        let w0 = 2.0 * PI * f / sample_rate;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * (1.0 / SQRT_2));
        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        let b0 = 0.5 * (1.0 + cos_w0) * inv_a0;
        let b1 = -(1.0 + cos_w0) * inv_a0;
        Self {
            b0,
            b1,
            b2: b0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Second-order allpass matching the phase response of an LR4 split (`Q = 1/sqrt(2)`).
    fn allpass_lr4(sample_rate: f64, freq_hz: f64) -> Self {
        let f = freq_hz.clamp(10.0, sample_rate * 0.45);
        let w0 = 2.0 * PI * f / sample_rate;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * (1.0 / SQRT_2));
        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        let a1 = (-2.0 * cos_w0) * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;
        Self {
            b0: a2,
            b1: a1,
            b2: 1.0,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn set_lowpass(&mut self, sample_rate: f64, freq_hz: f64) {
        let z1 = self.z1;
        let z2 = self.z2;
        *self = Self::lowpass_butterworth(sample_rate, freq_hz);
        self.z1 = z1;
        self.z2 = z2;
    }

    fn set_highpass(&mut self, sample_rate: f64, freq_hz: f64) {
        let z1 = self.z1;
        let z2 = self.z2;
        *self = Self::highpass_butterworth(sample_rate, freq_hz);
        self.z1 = z1;
        self.z2 = z2;
    }

    fn set_allpass(&mut self, sample_rate: f64, freq_hz: f64) {
        let z1 = self.z1;
        let z2 = self.z2;
        *self = Self::allpass_lr4(sample_rate, freq_hz);
        self.z1 = z1;
        self.z2 = z2;
    }

    #[inline(always)]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = flush_denormal_f64(self.b1 * x - self.a1 * y + self.z2);
        self.z2 = flush_denormal_f64(self.b2 * x - self.a2 * y);
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// 4th-order Linkwitz-Riley two-way splitter (two cascaded 2nd-order Butterworth sections).
#[derive(Debug, Clone, Copy, Default)]
struct Lr4Split {
    lp1: Biquad64,
    lp2: Biquad64,
    hp1: Biquad64,
    hp2: Biquad64,
}

impl Lr4Split {
    fn new(sample_rate: f64, freq_hz: f64) -> Self {
        Self {
            lp1: Biquad64::lowpass_butterworth(sample_rate, freq_hz),
            lp2: Biquad64::lowpass_butterworth(sample_rate, freq_hz),
            hp1: Biquad64::highpass_butterworth(sample_rate, freq_hz),
            hp2: Biquad64::highpass_butterworth(sample_rate, freq_hz),
        }
    }

    fn set_frequency(&mut self, sample_rate: f64, freq_hz: f64) {
        self.lp1.set_lowpass(sample_rate, freq_hz);
        self.lp2.set_lowpass(sample_rate, freq_hz);
        self.hp1.set_highpass(sample_rate, freq_hz);
        self.hp2.set_highpass(sample_rate, freq_hz);
    }

    #[inline(always)]
    fn process(&mut self, x: f64) -> (f64, f64) {
        let lo = self.lp2.process(self.lp1.process(x));
        let hi = self.hp2.process(self.hp1.process(x));
        (lo, hi)
    }

    fn reset(&mut self) {
        self.lp1.reset();
        self.lp2.reset();
        self.hp1.reset();
        self.hp2.reset();
    }
}

/// Per-channel crossover state supporting 3- and 4-band phase-coherent splitting.
#[derive(Debug, Clone, Copy)]
struct CrossoverChannel {
    split1: Lr4Split,
    split2: Lr4Split,
    split3: Lr4Split,
    ap_low: Biquad64,
    ap_high: Biquad64,
}

impl CrossoverChannel {
    fn new(sample_rate: f64, f1: f64, f2: f64, f3: f64, band_count: BandCount) -> Self {
        let mut ch = Self {
            split1: Lr4Split::new(sample_rate, f1),
            split2: Lr4Split::new(sample_rate, f2),
            split3: Lr4Split::new(sample_rate, f3),
            ap_low: Biquad64::allpass_lr4(sample_rate, f2),
            ap_high: Biquad64::allpass_lr4(sample_rate, f1),
        };
        ch.update(sample_rate, f1, f2, f3, band_count);
        ch
    }

    fn update(&mut self, sample_rate: f64, f1: f64, f2: f64, f3: f64, band_count: BandCount) {
        self.split1.set_frequency(sample_rate, f1);
        self.split2.set_frequency(sample_rate, f2);
        self.split3.set_frequency(sample_rate, f3);
        match band_count {
            BandCount::Three => {
                // 3-band: split1 at f1 -> (lo, mh), split2 at f2 on mh -> (mid, hi),
                // lo passes through allpass at f2 so lo + mid + hi is exact allpass.
                self.ap_low.set_allpass(sample_rate, f2);
            }
            BandCount::Four => {
                // 4-band: split2 at f2 -> (lo_half, hi_half),
                // split1 at f1 on lo_half -> (b0, b1), then allpass f3;
                // split3 at f3 on hi_half -> (b2, b3), then allpass f1.
                self.ap_low.set_allpass(sample_rate, f3);
                self.ap_high.set_allpass(sample_rate, f1);
            }
        }
    }

    #[inline(always)]
    fn split(&mut self, input: f32, band_count: BandCount) -> [f32; MAX_BANDS] {
        let x = input as f64;
        match band_count {
            BandCount::Three => {
                let (lo_raw, mh) = self.split1.process(x);
                let lo = self.ap_low.process(lo_raw);
                let (mid, hi) = self.split2.process(mh);
                [lo as f32, mid as f32, hi as f32, 0.0]
            }
            BandCount::Four => {
                let (lo_half, hi_half) = self.split2.process(x);
                let lo_aligned = self.ap_low.process(lo_half);
                let hi_aligned = self.ap_high.process(hi_half);
                let (b0, b1) = self.split1.process(lo_aligned);
                let (b2, b3) = self.split3.process(hi_aligned);
                [b0 as f32, b1 as f32, b2 as f32, b3 as f32]
            }
        }
    }

    fn reset(&mut self) {
        self.split1.reset();
        self.split2.reset();
        self.split3.reset();
        self.ap_low.reset();
        self.ap_high.reset();
    }
}

/// Per-band dual-envelope transient shaper state.
#[derive(Debug, Clone)]
struct BandShaper {
    fast_attack_coef: f32,
    fast_release_coef: f32,
    slow_attack_coef: f32,
    slow_release_coef: f32,
    gain_smooth_coef: f32,

    fast_env: f32,
    slow_env: f32,
    current_shaper_gain: f32,

    attack_amount: ParameterSmoother,
    sustain_amount: ParameterSmoother,
    band_gain: ParameterSmoother,
    sensitivity: f32,
    mute: bool,
    solo: bool,
}

impl BandShaper {
    fn new(sample_rate: f32) -> Self {
        Self {
            fast_attack_coef: time_ms_to_coef(0.5, sample_rate),
            fast_release_coef: time_ms_to_coef(18.0, sample_rate),
            slow_attack_coef: time_ms_to_coef(15.0, sample_rate),
            slow_release_coef: time_ms_to_coef(140.0, sample_rate),
            gain_smooth_coef: time_ms_to_coef(2.0, sample_rate),
            fast_env: 0.0,
            slow_env: 0.0,
            current_shaper_gain: 1.0,
            attack_amount: ParameterSmoother::new(sample_rate, 10.0, 0.0),
            sustain_amount: ParameterSmoother::new(sample_rate, 10.0, 0.0),
            band_gain: ParameterSmoother::new(sample_rate, 10.0, 1.0),
            sensitivity: 1.5,
            mute: false,
            solo: false,
        }
    }

    fn reset(&mut self) {
        self.fast_env = 0.0;
        self.slow_env = 0.0;
        self.current_shaper_gain = 1.0;
    }

    #[inline(always)]
    fn step_gain(&mut self, abs_key: f32) -> f32 {
        let fc = if abs_key > self.fast_env {
            self.fast_attack_coef
        } else {
            self.fast_release_coef
        };
        self.fast_env = flush_denormal(abs_key + fc * (self.fast_env - abs_key));

        let sc = if abs_key > self.slow_env {
            self.slow_attack_coef
        } else {
            self.slow_release_coef
        };
        self.slow_env = flush_denormal(abs_key + sc * (self.slow_env - abs_key));

        let atk = self.attack_amount.process_sample();
        let sus = self.sustain_amount.process_sample();
        let trim = self.band_gain.process_sample();

        let target_gain = if self.fast_env < 1e-6 && self.slow_env < 1e-6 {
            1.0
        } else {
            let denom = self.fast_env.max(self.slow_env) + 1e-6;
            let trans_mask = (((self.fast_env - self.slow_env).max(0.0)) / denom * self.sensitivity)
                .clamp(0.0, 1.0);
            let sust_mask = (((self.slow_env - self.fast_env).max(0.0)) / denom * self.sensitivity)
                .clamp(0.0, 1.0);

            // Up to +12 dB (4x) boost or -24 dB (0.0625x) cut per component.
            let atk_gain = if atk >= 0.0 {
                1.0 + 3.0 * atk * trans_mask
            } else {
                (1.0 + 0.9375 * atk * trans_mask).max(0.0625)
            };
            let sus_gain = if sus >= 0.0 {
                1.0 + 3.0 * sus * sust_mask
            } else {
                (1.0 + 0.9375 * sus * sust_mask).max(0.0625)
            };
            atk_gain * sus_gain
        };

        self.current_shaper_gain = flush_denormal(
            target_gain + self.gain_smooth_coef * (self.current_shaper_gain - target_gain),
        );
        self.current_shaper_gain * trim
    }
}

/// Real-time, zero-allocation 3/4-band Linkwitz-Riley multiband transient designer.
#[derive(Debug, Clone)]
pub struct MultibandTransientDesigner {
    sample_rate: f32,
    band_count: BandCount,
    crossovers_hz: [f32; 3],
    xover_l: CrossoverChannel,
    xover_r: CrossoverChannel,
    bands: [BandShaper; MAX_BANDS],
    output_gain: ParameterSmoother,
    mix: ParameterSmoother,
}

impl Default for MultibandTransientDesigner {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl MultibandTransientDesigner {
    /// Create a 3-band [`MultibandTransientDesigner`] with default crossovers `(250 Hz, 2500 Hz)`.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_band_count(sample_rate, BandCount::Three)
    }

    /// Create a [`MultibandTransientDesigner`] with explicit 3- or 4-band layout.
    pub fn with_band_count(sample_rate: f32, band_count: BandCount) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1_000.0, 768_000.0);
        let crossovers_hz = match band_count {
            BandCount::Three => [250.0, 2500.0, 6000.0],
            BandCount::Four => [150.0, 800.0, 4000.0],
        };
        let xover_l = CrossoverChannel::new(
            sr as f64,
            crossovers_hz[0] as f64,
            crossovers_hz[1] as f64,
            crossovers_hz[2] as f64,
            band_count,
        );
        let xover_r = xover_l;
        Self {
            sample_rate: sr,
            band_count,
            crossovers_hz,
            xover_l,
            xover_r,
            bands: [
                BandShaper::new(sr),
                BandShaper::new(sr),
                BandShaper::new(sr),
                BandShaper::new(sr),
            ],
            output_gain: ParameterSmoother::new(sr, 10.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Number of active bands (`3` or `4`).
    #[inline(always)]
    pub fn num_bands(&self) -> usize {
        match self.band_count {
            BandCount::Three => 3,
            BandCount::Four => 4,
        }
    }

    /// Active band layout.
    #[inline(always)]
    pub fn band_count(&self) -> BandCount {
        self.band_count
    }

    /// Switch between 3-band and 4-band mode and reset filter states.
    pub fn set_band_count(&mut self, band_count: BandCount) {
        if self.band_count != band_count {
            self.band_count = band_count;
            self.refresh_crossovers();
            self.reset();
        }
    }

    /// Set 3-band crossover frequencies in Hz (enforces monotonic spacing).
    pub fn set_three_band_crossovers(&mut self, low_mid_hz: f32, mid_high_hz: f32) {
        let f1 = sanitize(low_mid_hz, 250.0, 20.0, self.sample_rate * 0.40);
        let f2 = sanitize(mid_high_hz, 2500.0, (f1 * 1.25).min(self.sample_rate * 0.44), self.sample_rate * 0.45);
        self.crossovers_hz[0] = f1;
        self.crossovers_hz[1] = f2;
        self.refresh_crossovers();
    }

    /// Set 4-band crossover frequencies in Hz (enforces monotonic spacing).
    pub fn set_four_band_crossovers(&mut self, f1_hz: f32, f2_hz: f32, f3_hz: f32) {
        let nyq = self.sample_rate * 0.45;
        let f1 = sanitize(f1_hz, 150.0, 20.0, nyq * 0.6);
        let f2 = sanitize(f2_hz, 800.0, (f1 * 1.25).min(nyq * 0.8), nyq * 0.85);
        let f3 = sanitize(f3_hz, 4000.0, (f2 * 1.25).min(nyq), nyq);
        self.crossovers_hz = [f1, f2, f3];
        self.refresh_crossovers();
    }

    fn refresh_crossovers(&mut self) {
        let [f1, f2, f3] = self.crossovers_hz;
        self.xover_l
            .update(self.sample_rate as f64, f1 as f64, f2 as f64, f3 as f64, self.band_count);
        self.xover_r
            .update(self.sample_rate as f64, f1 as f64, f2 as f64, f3 as f64, self.band_count);
    }

    /// Set per-band attack amount (`-1.0..=1.0`, `0.0` = neutral).
    pub fn set_band_attack(&mut self, band: usize, amount: f32) {
        if band < MAX_BANDS {
            self.bands[band]
                .attack_amount
                .set_target(sanitize(amount, 0.0, -1.0, 1.0));
        }
    }

    /// Set per-band sustain amount (`-1.0..=1.0`, `0.0` = neutral).
    pub fn set_band_sustain(&mut self, band: usize, amount: f32) {
        if band < MAX_BANDS {
            self.bands[band]
                .sustain_amount
                .set_target(sanitize(amount, 0.0, -1.0, 1.0));
        }
    }

    /// Set per-band output trim in dB (`-24.0..=24.0`).
    pub fn set_band_gain_db(&mut self, band: usize, db: f32) {
        if band < MAX_BANDS {
            self.bands[band]
                .band_gain
                .set_target(db_to_linear_approx(sanitize(db, 0.0, -24.0, 24.0)));
        }
    }

    /// Set per-band detector sensitivity (`0.2..=6.0`, default `1.5`).
    pub fn set_band_sensitivity(&mut self, band: usize, sensitivity: f32) {
        if band < MAX_BANDS {
            self.bands[band].sensitivity = sanitize(sensitivity, 1.5, 0.2, 6.0);
        }
    }

    /// Set per-band fast/slow envelope timing in ms.
    pub fn set_band_envelope_ms(
        &mut self,
        band: usize,
        fast_attack_ms: f32,
        fast_release_ms: f32,
        slow_attack_ms: f32,
        slow_release_ms: f32,
    ) {
        if band < MAX_BANDS {
            let sr = self.sample_rate;
            let b = &mut self.bands[band];
            b.fast_attack_coef = time_ms_to_coef(sanitize(fast_attack_ms, 0.5, 0.05, 50.0), sr);
            b.fast_release_coef = time_ms_to_coef(sanitize(fast_release_ms, 18.0, 1.0, 250.0), sr);
            b.slow_attack_coef = time_ms_to_coef(sanitize(slow_attack_ms, 15.0, 1.0, 200.0), sr);
            b.slow_release_coef = time_ms_to_coef(sanitize(slow_release_ms, 140.0, 5.0, 2000.0), sr);
        }
    }

    /// Mute or unmute a band.
    pub fn set_band_mute(&mut self, band: usize, muted: bool) {
        if band < MAX_BANDS {
            self.bands[band].mute = muted;
        }
    }

    /// Solo or unsolo a band (when any band is soloed, non-soloed bands are silenced).
    pub fn set_band_solo(&mut self, band: usize, soloed: bool) {
        if band < MAX_BANDS {
            self.bands[band].solo = soloed;
        }
    }

    /// Set master output gain in dB (`-24.0..=24.0`).
    pub fn set_output_gain_db(&mut self, db: f32) {
        self.output_gain
            .set_target(db_to_linear_approx(sanitize(db, 0.0, -24.0, 24.0)));
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Current instantaneous shaper gain applied to `band`.
    #[inline(always)]
    pub fn band_current_gain(&self, band: usize) -> f32 {
        if band < MAX_BANDS {
            self.bands[band].current_shaper_gain
        } else {
            1.0
        }
    }

    /// Reset all crossover filter states and envelope followers.
    pub fn reset(&mut self) {
        self.xover_l.reset();
        self.xover_r.reset();
        for b in &mut self.bands {
            b.reset();
        }
    }

    /// Process a stereo sample pair `(left, right)` in real time.
    #[inline(always)]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let dry_l = sanitize_sample(left);
        let dry_r = sanitize_sample(right);

        let n = self.num_bands();
        let bands_l = self.xover_l.split(dry_l, self.band_count);
        let bands_r = self.xover_r.split(dry_r, self.band_count);

        let mut any_solo = false;
        for b in &self.bands[..n] {
            if b.solo {
                any_solo = true;
                break;
            }
        }

        let mut wet_l = 0.0f32;
        let mut wet_r = 0.0f32;

        for i in 0..n {
            let bl = bands_l[i];
            let br = bands_r[i];
            let key = bl.abs().max(br.abs());
            let g = self.bands[i].step_gain(key);
            let active = !self.bands[i].mute && (!any_solo || self.bands[i].solo);
            if active {
                wet_l += bl * g;
                wet_r += br * g;
            }
        }

        let out_g = self.output_gain.process_sample();
        let m = self.mix.process_sample();
        let out_l = (dry_l * (1.0 - m) + wet_l * m) * out_g;
        let out_r = (dry_r * (1.0 - m) + wet_r * m) * out_g;
        (out_l, out_r)
    }

    /// Process stereo buffers in-place.
    pub fn process_stereo_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        let len = left.len().min(right.len());
        for i in 0..len {
            let (ol, or) = self.process_stereo(left[i], right[i]);
            left[i] = ol;
            right[i] = or;
        }
    }
}

impl Processor for MultibandTransientDesigner {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process_stereo(sample, sample).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn rms(xs: &[f32]) -> f32 {
        (xs.iter().map(|&x| x * x).sum::<f32>() / xs.len().max(1) as f32).sqrt()
    }

    #[test]
    fn silence_and_dc_stay_finite() {
        let mut mtd = MultibandTransientDesigner::new(48_000.0);
        for _ in 0..2048 {
            let (l, r) = mtd.process_stereo(0.0, 0.0);
            assert_eq!((l, r), (0.0, 0.0));
        }
        mtd.reset();
        for _ in 0..4096 {
            let (l, r) = mtd.process_stereo(0.25, -0.25);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn neutral_crossover_sums_flat_for_3_and_4_bands() {
        let sr = 48_000.0;
        for layout in [BandCount::Three, BandCount::Four] {
            let mut mtd = MultibandTransientDesigner::with_band_count(sr, layout);
            for freq in [60.0f32, 250.0, 800.0, 2500.0, 6000.0] {
                mtd.reset();
                let mut out = Vec::with_capacity(4096);
                for i in 0..4096 {
                    let x = (TAU * freq * i as f32 / sr).sin() * 0.5;
                    out.push(mtd.process_sample(x));
                }
                let out_rms = rms(&out[2048..]);
                let expected_rms = 0.5 * std::f32::consts::FRAC_1_SQRT_2;
                let err_db = 20.0 * (out_rms / expected_rms).log10();
                assert!(
                    err_db.abs() < 0.25,
                    "layout {:?} freq {freq} Hz drifted by {err_db} dB",
                    layout
                );
            }
        }
    }

    #[test]
    fn band_attack_boost_enhances_high_transient_without_boosting_low_band() {
        let sr = 48_000.0;
        let mut mtd = MultibandTransientDesigner::with_band_count(sr, BandCount::Three);
        mtd.set_three_band_crossovers(250.0, 2500.0);
        mtd.set_band_attack(2, 1.0); // boost high band (> 2.5 kHz) attack only

        let mut low_out = Vec::with_capacity(8192);
        for i in 0..8192 {
            // Smooth 10 ms ramp so the 80 Hz tone has no broadband step click above 2.5 kHz
            let env = if i < 2000 {
                0.05
            } else if i < 2480 {
                0.05 + 0.75 * ((i - 2000) as f32 / 480.0)
            } else if i < 2800 {
                0.8
            } else {
                0.05
            };
            let low = (TAU * 80.0 * i as f32 / sr).sin() * env;
            low_out.push(mtd.process_sample(low));
        }
        let low_peak = low_out[2000..2800].iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(low_peak < 1.0, "high-band attack boosted 80 Hz low band: {low_peak}");

        mtd.reset();
        let mut high_out = Vec::with_capacity(8192);
        for i in 0..8192 {
            let env = if (2000..2300).contains(&i) { 0.4 } else { 0.02 };
            let high = (TAU * 6000.0 * i as f32 / sr).sin() * env;
            high_out.push(mtd.process_sample(high));
        }
        let high_peak = high_out[2000..2300].iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(high_peak > 0.55, "high-band attack did not boost 6 kHz transient: {high_peak}");
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut mtd = MultibandTransientDesigner::with_band_count(48_000.0, BandCount::Four);
        mtd.set_four_band_crossovers(f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
        mtd.set_band_attack(0, f32::NAN);
        mtd.set_band_sustain(1, f32::INFINITY);
        mtd.set_band_gain_db(2, f32::NEG_INFINITY);
        mtd.set_output_gain_db(f32::NAN);
        mtd.set_mix(f32::NAN);

        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let s = if i % 97 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            let (l, r) = mtd.process_stereo(s, -s);
            assert!(l.is_finite() && r.is_finite());
        }
    }
}
