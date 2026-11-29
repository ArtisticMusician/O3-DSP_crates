//! Zero-allocation polyphase halfband FIR oversampler.
//!
//! Provides 1x, 2x, 4x, and 8x oversampling using cascaded 31-tap linear-phase
//! Blackman-Harris windowed halfband FIR stages. All delay lines are fixed-size
//! stack arrays so construction and processing are completely allocation-free.
//!
//! # Latency
//!
//! Each active 2x stage introduces 15.0 samples of group delay at its own output
//! rate, giving total input-to-output latency at the base sample rate of:
//! - [`OversamplingFactor::None`]: `0.0` samples
//! - [`OversamplingFactor::X2`]: `15.0` samples
//! - [`OversamplingFactor::X4`]: `22.5` samples
//! - [`OversamplingFactor::X8`]: `26.25` samples

use std::f32::consts::PI;

const HALF_TAPS: usize = 8;

#[inline(always)]
fn sanitize_sample(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

/// Compute the 8 positive odd-indexed halfband FIR coefficients (`k = 1, 3, ..., 15`)
/// using a 4-term Blackman-Harris window over `[-16, +16]`, normalized so their sum
/// is exactly `0.5` (ensuring unity DC gain and zero Nyquist gain).
fn compute_halfband_coeffs() -> [f32; HALF_TAPS] {
    let mut coeffs = [0.0f64; HALF_TAPS];
    let mut sum = 0.0f64;
    let pi = std::f64::consts::PI;
    let half_len = 16.0f64;

    for (i, c) in coeffs.iter_mut().enumerate() {
        let k = (2 * i + 1) as f64;
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        let ideal = sign / (pi * k);
        let arg = pi * k / half_len;
        let window = 0.35875
            + 0.48829 * arg.cos()
            + 0.14128 * (2.0 * arg).cos()
            + 0.01168 * (3.0 * arg).cos();
        let val = ideal * window;
        *c = val;
        sum += val;
    }

    let scale = 0.5 / sum;
    let mut out = [0.0f32; HALF_TAPS];
    for i in 0..HALF_TAPS {
        out[i] = (coeffs[i] * scale) as f32;
    }
    out
}

/// Supported oversampling factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OversamplingFactor {
    /// Bypass oversampling (1x, zero latency).
    #[default]
    None,
    /// 2x oversampling (15.0 base-rate samples latency).
    X2,
    /// 4x oversampling (22.5 base-rate samples latency).
    X4,
    /// 8x oversampling (26.25 base-rate samples latency).
    X8,
}

impl OversamplingFactor {
    /// Integer multiplier (`1`, `2`, `4`, or `8`).
    #[inline(always)]
    pub const fn multiplier(self) -> usize {
        match self {
            OversamplingFactor::None => 1,
            OversamplingFactor::X2 => 2,
            OversamplingFactor::X4 => 4,
            OversamplingFactor::X8 => 8,
        }
    }

    /// Group delay in samples at the base sample rate.
    #[inline(always)]
    pub const fn latency_samples(self) -> f32 {
        match self {
            OversamplingFactor::None => 0.0,
            OversamplingFactor::X2 => 15.0,
            OversamplingFactor::X4 => 22.5,
            OversamplingFactor::X8 => 26.25,
        }
    }
}

/// One 2x polyphase halfband upsample/downsample stage.
#[derive(Debug, Clone, Copy)]
struct HalfbandStage {
    coeffs: [f32; HALF_TAPS],
    up_hist: [f32; 16],
    down_even: [f32; 16],
    down_odd: [f32; 9],
}

impl Default for HalfbandStage {
    fn default() -> Self {
        Self::new()
    }
}

impl HalfbandStage {
    fn new() -> Self {
        Self {
            coeffs: compute_halfband_coeffs(),
            up_hist: [0.0; 16],
            down_even: [0.0; 16],
            down_odd: [0.0; 9],
        }
    }

    fn reset(&mut self) {
        self.up_hist = [0.0; 16];
        self.down_even = [0.0; 16];
        self.down_odd = [0.0; 9];
    }

    /// Upsample one input sample into an `(even, odd)` 2x pair.
    ///
    /// Note that `even` represents the half-sample interpolated value at `n - 7.5`
    /// and `odd` represents the exact sample at `n - 7.0`, so `even` precedes `odd`
    /// in time by half a base-rate sample.
    #[inline(always)]
    fn upsample(&mut self, x: f32) -> (f32, f32) {
        for i in (1..16).rev() {
            self.up_hist[i] = self.up_hist[i - 1];
        }
        self.up_hist[0] = x;

        let mut even = 0.0f32;
        for i in 0..HALF_TAPS {
            even += self.coeffs[i] * (self.up_hist[7 - i] + self.up_hist[8 + i]);
        }
        let odd = self.up_hist[7];
        (even, odd)
    }

    /// Downsample an `(even, odd)` 2x pair back to 1x.
    #[inline(always)]
    fn downsample(&mut self, even: f32, odd: f32) -> f32 {
        for i in (1..16).rev() {
            self.down_even[i] = self.down_even[i - 1];
        }
        self.down_even[0] = even;

        for i in (1..9).rev() {
            self.down_odd[i] = self.down_odd[i - 1];
        }
        self.down_odd[0] = odd;

        let mut acc = 0.0f32;
        for i in 0..HALF_TAPS {
            acc += self.coeffs[i] * (self.down_even[7 - i] + self.down_even[8 + i]);
        }
        0.5 * self.down_odd[8] + 0.5 * acc
    }
}

/// Zero-allocation 1x / 2x / 4x / 8x oversampler for nonlinear per-sample processors.
#[derive(Debug, Clone, Copy)]
pub struct Oversampler {
    factor: OversamplingFactor,
    stage_2x: HalfbandStage,
    stage_4x: HalfbandStage,
    stage_8x: HalfbandStage,
}

impl Default for Oversampler {
    fn default() -> Self {
        Self::new(OversamplingFactor::None)
    }
}

impl Oversampler {
    /// Create a new oversampler with the given [`OversamplingFactor`].
    pub fn new(factor: OversamplingFactor) -> Self {
        Self {
            factor,
            stage_2x: HalfbandStage::new(),
            stage_4x: HalfbandStage::new(),
            stage_8x: HalfbandStage::new(),
        }
    }

    /// Current oversampling factor.
    #[inline(always)]
    pub fn factor(&self) -> OversamplingFactor {
        self.factor
    }

    /// Change the oversampling factor. Resets internal filter state if the factor changes.
    pub fn set_factor(&mut self, factor: OversamplingFactor) {
        if self.factor != factor {
            self.factor = factor;
            self.reset();
        }
    }

    /// Total group delay in samples at the base sample rate.
    #[inline(always)]
    pub fn latency_samples(&self) -> f32 {
        self.factor.latency_samples()
    }

    /// Clear all internal FIR delay lines.
    pub fn reset(&mut self) {
        self.stage_2x.reset();
        self.stage_4x.reset();
        self.stage_8x.reset();
    }

    /// Process one base-rate sample through `f` at the configured oversampled rate.
    #[inline(always)]
    pub fn process_sample<F>(&mut self, input: f32, mut f: F) -> f32
    where
        F: FnMut(f32) -> f32,
    {
        let input = sanitize_sample(input);
        match self.factor {
            OversamplingFactor::None => f(input),
            OversamplingFactor::X2 => {
                let (e, o) = self.stage_2x.upsample(input);
                let pe = f(e);
                let po = f(o);
                self.stage_2x.downsample(pe, po)
            }
            OversamplingFactor::X4 => {
                let (e2, o2) = self.stage_2x.upsample(input);

                let (e4_0, o4_0) = self.stage_4x.upsample(e2);
                let pe4_0 = f(e4_0);
                let po4_0 = f(o4_0);
                let pe2 = self.stage_4x.downsample(pe4_0, po4_0);

                let (e4_1, o4_1) = self.stage_4x.upsample(o2);
                let pe4_1 = f(e4_1);
                let po4_1 = f(o4_1);
                let po2 = self.stage_4x.downsample(pe4_1, po4_1);

                self.stage_2x.downsample(pe2, po2)
            }
            OversamplingFactor::X8 => {
                let (e2, o2) = self.stage_2x.upsample(input);

                let pe2 = self.process_4x_pair(e2, &mut f);
                let po2 = self.process_4x_pair(o2, &mut f);

                self.stage_2x.downsample(pe2, po2)
            }
        }
    }

    #[inline(always)]
    fn process_4x_pair<F>(&mut self, x: f32, f: &mut F) -> f32
    where
        F: FnMut(f32) -> f32,
    {
        let (e4, o4) = self.stage_4x.upsample(x);

        let (e8_0, o8_0) = self.stage_8x.upsample(e4);
        let pe8_0 = f(e8_0);
        let po8_0 = f(o8_0);
        let pe4 = self.stage_8x.downsample(pe8_0, po8_0);

        let (e8_1, o8_1) = self.stage_8x.upsample(o4);
        let pe8_1 = f(e8_1);
        let po8_1 = f(o8_1);
        let po4 = self.stage_8x.downsample(pe8_1, po8_1);

        self.stage_4x.downsample(pe4, po4)
    }

    /// Process a buffer of base-rate samples in place.
    #[inline]
    pub fn process_block<F>(&mut self, buffer: &mut [f32], mut f: F)
    where
        F: FnMut(f32) -> f32,
    {
        for sample in buffer.iter_mut() {
            *sample = self.process_sample(*sample, &mut f);
        }
    }
}

/// Unused PI import guard for callers referencing `PI` via halfband utilities if needed.
const _: f32 = PI;

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
    }

    #[test]
    fn silence_stays_zero() {
        for factor in [
            OversamplingFactor::None,
            OversamplingFactor::X2,
            OversamplingFactor::X4,
            OversamplingFactor::X8,
        ] {
            let mut os = Oversampler::new(factor);
            for _ in 0..256 {
                let y = os.process_sample(0.0, |x| x);
                assert_eq!(y, 0.0);
            }
        }
    }

    #[test]
    fn dc_passes_through_at_unity_for_all_factors() {
        for factor in [
            OversamplingFactor::None,
            OversamplingFactor::X2,
            OversamplingFactor::X4,
            OversamplingFactor::X8,
        ] {
            let mut os = Oversampler::new(factor);
            let mut y = 0.0;
            for _ in 0..256 {
                y = os.process_sample(1.0, |x| x);
            }
            assert!(
                (y - 1.0).abs() < 1e-5,
                "DC gain mismatch for {factor:?}: {y}"
            );
        }
    }

    #[test]
    fn impulse_peak_aligns_with_reported_latency() {
        let mut os2 = Oversampler::new(OversamplingFactor::X2);
        let mut out = Vec::with_capacity(64);
        for i in 0..64 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            out.push(os2.process_sample(x, |s| s));
        }
        let (peak_idx, peak_val) = out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        assert_eq!(peak_idx, os2.latency_samples() as usize);
        assert!(
            (*peak_val - 0.923).abs() < 0.02,
            "unexpected halfband cascade impulse peak: {peak_val}"
        );
    }

    #[test]
    fn passband_sines_are_flat() {
        let sr = 48_000.0;
        for factor in [
            OversamplingFactor::X2,
            OversamplingFactor::X4,
            OversamplingFactor::X8,
        ] {
            for freq in [1_000.0f32, 10_000.0f32] {
                let mut os = Oversampler::new(factor);
                let mut input = Vec::with_capacity(2048);
                let mut output = Vec::with_capacity(2048);
                for i in 0..2048 {
                    let x = (TAU * freq * i as f32 / sr).sin();
                    input.push(x);
                    output.push(os.process_sample(x, |s| s));
                }
                let in_rms = rms(&input[512..]);
                let out_rms = rms(&output[512..]);
                let db_err = 20.0 * (out_rms / in_rms).log10();
                assert!(
                    db_err.abs() < 0.15,
                    "{factor:?} at {freq} Hz had passband error {db_err} dB"
                );
            }
        }
    }

    #[test]
    fn halfband_rejects_nyquist_images_by_over_60_db() {
        // Inject a 2x-domain Nyquist signal (+1, -1, +1, -1, ...) into the downsampler
        // (constant +1 on even phase, -1 on odd phase) and verify > 60 dB rejection.
        let mut stage = HalfbandStage::new();
        let mut out = Vec::with_capacity(512);
        for _ in 0..512 {
            out.push(stage.downsample(1.0, -1.0));
        }
        let residual = rms(&out[128..]);
        let atten_db = -20.0 * residual.max(1e-12).log10();
        assert!(
            atten_db > 60.0,
            "expected > 60 dB stopband attenuation, got {atten_db} dB"
        );
    }

    #[test]
    fn oversampling_reduces_hard_clip_aliasing() {
        // A 9 kHz sine hard-clipped generates odd harmonics: 27 kHz (aliases to 21 kHz at 48k),
        // 45 kHz (aliases to 3 kHz at 48k!), 63 kHz (aliases to 15 kHz at 48k).
        // Measure energy at the 3 kHz alias bin via single-bin DFT.
        let sr = 48_000.0;
        let f_sig = 9_000.0;
        let f_alias = 3_000.0;
        let n = 4096;

        let measure_alias = |factor: OversamplingFactor| -> f32 {
            let mut os = Oversampler::new(factor);
            let mut buf = Vec::with_capacity(n);
            for i in 0..n {
                let x = (TAU * f_sig * i as f32 / sr).sin() * 3.0;
                buf.push(os.process_sample(x, |s| s.clamp(-1.0, 1.0)));
            }
            let tail = &buf[512..];
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for (k, &s) in tail.iter().enumerate() {
                let phase = TAU * f_alias * k as f32 / sr;
                re += s * phase.cos();
                im -= s * phase.sin();
            }
            (re * re + im * im).sqrt() / tail.len() as f32
        };

        let alias_1x = measure_alias(OversamplingFactor::None);
        let alias_4x = measure_alias(OversamplingFactor::X4);
        assert!(
            alias_4x < alias_1x * 0.25,
            "4x oversampling should strongly suppress 3 kHz alias: 1x={alias_1x}, 4x={alias_4x}"
        );
    }

    #[test]
    fn extreme_inputs_stay_finite() {
        for factor in [
            OversamplingFactor::None,
            OversamplingFactor::X2,
            OversamplingFactor::X4,
            OversamplingFactor::X8,
        ] {
            let mut os = Oversampler::new(factor);
            for i in 0..256 {
                let x = if i % 2 == 0 { 1e12 } else { -1e12 };
                let y = os.process_sample(x, |s| s.tanh());
                assert!(y.is_finite());
            }
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut os = Oversampler::new(OversamplingFactor::X4);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            assert!(os.process_sample(x, |s| s.tanh()).is_finite());
        }
    }
}
