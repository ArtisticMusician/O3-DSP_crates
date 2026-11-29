//! Frequency-dependent delay (allpass dispersion network).
//!
//! # Technical & Musical Behavior
//!
//! A dispersion network cascades many unitary allpass stages (`1..=64`) to create
//! **frequency-dependent group delay** while preserving flat unity magnitude (`|H(w)| == 1`).
//! Transient impulses stretch into characteristic downward or upward laser-like chirps
//! (classic Kilohearts Disperser / physical spring-tank dispersion), thickening kicks,
//! basslines, and percussive hits without altering their steady-state spectrum.
//!
//! All [`MAX_DISPERSION_STAGES`] allpass states and coefficients are stored inline in
//! `f64` precision for numerical stability at low frequencies across 64 cascaded stages,
//! with zero heap allocations on the audio thread.

use crate::synthesis::filters::DcBlocker;
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f64::consts::PI;

/// Maximum number of cascaded allpass dispersion stages.
pub const MAX_DISPERSION_STAGES: usize = 64;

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
fn flush_denormal_f64(x: f64) -> f64 {
    if x.abs() < 1e-24 {
        0.0
    } else {
        x
    }
}

/// Allpass dispersion topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DispersionTopology {
    /// Cascaded 1st-order allpass sections (smooth monotonic group delay).
    FirstOrderCascade,
    /// Cascaded 2nd-order resonant allpass biquads (deep, focused phase chirp).
    #[default]
    SecondOrderBiquad,
    /// Alternating 1st-order and staggered 2nd-order spring-style dispersion.
    StaggeredSpring,
}

#[derive(Debug, Clone, Copy, Default)]
struct AllpassSection {
    is_second_order: bool,
    // 1st-order coeff: y[n] = a*x[n] + x[n-1] - a*y[n-1]
    a1_coeff: f64,
    x1: f64,
    y1: f64,
    // 2nd-order Direct Form II Transposed coefficients (b0=a2, b1=a1, b2=1, a1, a2)
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl AllpassSection {
    fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    fn set_first_order(&mut self, freq_hz: f64, sample_rate: f64) {
        self.is_second_order = false;
        let fc = freq_hz.clamp(10.0, sample_rate * 0.45);
        let t = (PI * fc / sample_rate).tan();
        self.a1_coeff = ((t - 1.0) / (t + 1.0)).clamp(-0.9999, 0.9999);
    }

    fn set_second_order(&mut self, freq_hz: f64, q: f64, sample_rate: f64) {
        self.is_second_order = true;
        let fc = freq_hz.clamp(10.0, sample_rate * 0.45);
        let w0 = 2.0 * PI * fc / sample_rate;
        let alpha = w0.sin() / (2.0 * q.clamp(0.25, 16.0));
        let cos_w0 = w0.cos();
        let a0_inv = 1.0 / (1.0 + alpha);

        self.b0 = (1.0 - alpha) * a0_inv;
        self.b1 = (-2.0 * cos_w0) * a0_inv;
        self.b2 = (1.0 + alpha) * a0_inv; // = 1.0
        self.a1 = self.b1;
        self.a2 = self.b0;
    }

    #[inline(always)]
    fn process(&mut self, x: f64) -> f64 {
        if self.is_second_order {
            let y = self.b0 * x + self.z1;
            self.z1 = flush_denormal_f64(self.b1 * x - self.a1 * y + self.z2);
            self.z2 = flush_denormal_f64(self.b2 * x - self.a2 * y);
            y
        } else {
            let y = self.a1_coeff * x + self.x1 - self.a1_coeff * self.y1;
            self.x1 = flush_denormal_f64(x);
            self.y1 = flush_denormal_f64(y);
            y
        }
    }

    /// Analytical group delay in samples at normalized angular frequency `w` (`0..pi`).
    fn group_delay_at(&self, w: f64) -> f64 {
        let (sin_w, cos_w) = w.sin_cos();
        let (sin_2w, cos_2w) = (2.0 * w).sin_cos();
        if self.is_second_order {
            // H(z) = (a2 + a1 z^-1 + z^-2) / (1 + a1 z^-1 + a2 z^-2)
            // Group delay = 2 * Re( (a1 e^{-jw} + 2 a2 e^{-j2w}) / (1 + a1 e^{-jw} + a2 e^{-j2w}) ) + ...
            // Evaluate directly via denominator D(e^{jw}) = 1 + a1 e^{-jw} + a2 e^{-j2w}
            let d_re = 1.0 + self.a1 * cos_w + self.a2 * cos_2w;
            let d_im = -self.a1 * sin_w - self.a2 * sin_2w;
            let d_mag2 = (d_re * d_re + d_im * d_im).max(1e-18);
            // Derivative -j d/dw D = a1 e^{-jw} + 2 a2 e^{-j2w}
            let dp_re = self.a1 * cos_w + 2.0 * self.a2 * cos_2w;
            let dp_im = -self.a1 * sin_w - 2.0 * self.a2 * sin_2w;
            let term = (dp_re * d_re + dp_im * d_im) / d_mag2;
            (2.0 - 2.0 * term).max(0.0)
        } else {
            let a = self.a1_coeff;
            (1.0 - a * a) / (1.0 + 2.0 * a * cos_w + a * a).max(1e-12)
        }
    }
}

/// Real-time, zero-allocation stereo allpass dispersion network.
#[derive(Debug, Clone)]
pub struct DispersionNetwork {
    sample_rate: f32,
    topology: DispersionTopology,
    stages: usize,

    center_freq_hz: f32,
    q: f32,
    spread: f32,
    stereo_offset: f32,

    feedback_smoother: ParameterSmoother,
    mix_smoother: ParameterSmoother,

    left_sections: [AllpassSection; MAX_DISPERSION_STAGES],
    right_sections: [AllpassSection; MAX_DISPERSION_STAGES],
    fb_l: f32,
    fb_r: f32,
    dc_l: DcBlocker,
    dc_r: DcBlocker,
}

impl Default for DispersionNetwork {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl DispersionNetwork {
    /// Create a new 16-stage [`DispersionNetwork`] centered at `400 Hz`.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let mut net = Self {
            sample_rate: sr,
            topology: DispersionTopology::SecondOrderBiquad,
            stages: 16,
            center_freq_hz: 400.0,
            q: 1.5,
            spread: 0.35,
            stereo_offset: 0.0,
            feedback_smoother: ParameterSmoother::new(sr, 10.0, 0.0),
            mix_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
            left_sections: [AllpassSection::default(); MAX_DISPERSION_STAGES],
            right_sections: [AllpassSection::default(); MAX_DISPERSION_STAGES],
            fb_l: 0.0,
            fb_r: 0.0,
            dc_l: DcBlocker::new(sr, 15.0),
            dc_r: DcBlocker::new(sr, 15.0),
        };
        net.update_coefficients();
        net
    }

    /// Select the allpass dispersion topology.
    pub fn set_topology(&mut self, topology: DispersionTopology) {
        self.topology = topology;
        self.update_coefficients();
    }

    /// Set number of active cascaded stages (`1..=MAX_DISPERSION_STAGES`).
    pub fn set_stages(&mut self, stages: usize) {
        self.stages = stages.clamp(1, MAX_DISPERSION_STAGES);
        self.update_coefficients();
    }

    /// Set center frequency in Hz (`20.0..=0.4*sample_rate`).
    pub fn set_center_freq_hz(&mut self, freq_hz: f32) {
        self.center_freq_hz = sanitize(freq_hz, 400.0, 20.0, self.sample_rate * 0.4);
        self.update_coefficients();
    }

    /// Set stage Q factor (`0.3..=12.0`). Higher Q concentrates group delay at `center_freq_hz`.
    pub fn set_q(&mut self, q: f32) {
        self.q = sanitize(q, 1.5, 0.3, 12.0);
        self.update_coefficients();
    }

    /// Set logarithmic frequency spread across stages (`0.0..=1.0`).
    pub fn set_spread(&mut self, spread: f32) {
        self.spread = sanitize(spread, 0.35, 0.0, 1.0);
        self.update_coefficients();
    }

    /// Set dispersive feedback (`-0.85..=0.85`).
    pub fn set_feedback(&mut self, feedback: f32) {
        self.feedback_smoother
            .set_target(sanitize(feedback, 0.0, -0.85, 0.85));
    }

    /// Set stereo frequency offset (`-0.5..=0.5` octaves between L and R).
    pub fn set_stereo_offset(&mut self, offset: f32) {
        self.stereo_offset = sanitize(offset, 0.0, -0.5, 0.5);
        self.update_coefficients();
    }

    /// Set dry/wet mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix_smoother.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear all filter and feedback states.
    pub fn reset(&mut self) {
        for s in self.left_sections.iter_mut() {
            s.reset();
        }
        for s in self.right_sections.iter_mut() {
            s.reset();
        }
        self.fb_l = 0.0;
        self.fb_r = 0.0;
        self.dc_l.reset();
        self.dc_r.reset();
    }

    /// Analytical total group delay (in samples) of the left channel at `freq_hz`.
    pub fn group_delay_samples_at(&self, freq_hz: f32) -> f32 {
        let fc = sanitize(freq_hz, self.center_freq_hz, 5.0, self.sample_rate * 0.48);
        let w = 2.0 * PI * (fc as f64) / (self.sample_rate as f64);
        let mut total = 0.0f64;
        for i in 0..self.stages {
            total += self.left_sections[i].group_delay_at(w);
        }
        total as f32
    }

    fn update_coefficients(&mut self) {
        let sr = self.sample_rate as f64;
        let base = self.center_freq_hz as f64;
        let q = self.q as f64;
        let spread_oct = (self.spread as f64) * 2.5;
        let n = self.stages.max(1);

        for i in 0..n {
            let norm = if n == 1 {
                0.0
            } else {
                (i as f64) / ((n - 1) as f64) - 0.5
            };
            let f_l = (base * 2.0_f64.powf(norm * spread_oct)).clamp(15.0, sr * 0.44);
            let f_r = (f_l * 2.0_f64.powf(self.stereo_offset as f64)).clamp(15.0, sr * 0.44);

            match self.topology {
                DispersionTopology::FirstOrderCascade => {
                    self.left_sections[i].set_first_order(f_l, sr);
                    self.right_sections[i].set_first_order(f_r, sr);
                }
                DispersionTopology::SecondOrderBiquad => {
                    self.left_sections[i].set_second_order(f_l, q, sr);
                    self.right_sections[i].set_second_order(f_r, q, sr);
                }
                DispersionTopology::StaggeredSpring => {
                    if i % 2 == 0 {
                        self.left_sections[i].set_first_order(f_l, sr);
                        self.right_sections[i].set_first_order(f_r, sr);
                    } else {
                        self.left_sections[i].set_second_order(f_l, q, sr);
                        self.right_sections[i].set_second_order(f_r, q, sr);
                    }
                }
            }
        }
    }

    /// Process one stereo sample pair `(left, right)`.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let in_l = sanitize_sample(left);
        let in_r = sanitize_sample(right);
        let fb = self.feedback_smoother.process_sample();
        let mix = self.mix_smoother.process_sample();

        let mut acc_l = (in_l + (self.fb_l * fb).tanh()) as f64;
        let mut acc_r = (in_r + (self.fb_r * fb).tanh()) as f64;

        for i in 0..self.stages {
            acc_l = self.left_sections[i].process(acc_l);
            acc_r = self.right_sections[i].process(acc_r);
        }

        let wet_l = acc_l as f32;
        let wet_r = acc_r as f32;

        if fb.abs() > 1e-5 {
            self.fb_l = self.dc_l.process(wet_l);
            self.fb_r = self.dc_r.process(wet_r);
        } else {
            self.fb_l = 0.0;
            self.fb_r = 0.0;
        }

        (
            in_l * (1.0 - mix) + wet_l * mix,
            in_r * (1.0 - mix) + wet_r * mix,
        )
    }

    /// Process stereo buffers in place.
    pub fn process_stereo_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}

impl Processor for DispersionNetwork {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let (l, _) = self.process_stereo(sample, sample);
        l
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|s| s * s).sum::<f32>() / buf.len().max(1) as f32).sqrt()
    }

    #[test]
    fn silence_in_produces_silence_out() {
        let mut net = DispersionNetwork::new(48_000.0);
        for _ in 0..512 {
            let (l, r) = net.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn allpass_preserves_unity_magnitude_across_frequencies() {
        let sr = 48_000.0;
        for freq in [120.0, 400.0, 2500.0, 8000.0] {
            let mut net = DispersionNetwork::new(sr);
            net.set_stages(32);
            net.set_center_freq_hz(400.0);
            net.set_q(2.0);
            net.set_feedback(0.0);
            net.set_mix(1.0);

            let mut input_tail = Vec::new();
            let mut output_tail = Vec::new();
            for i in 0..8192 {
                let x = (TAU * freq * (i as f32) / sr).sin();
                let (y, _) = net.process_stereo(x, x);
                if i >= 4096 {
                    input_tail.push(x);
                    output_tail.push(y);
                }
            }
            let ratio = rms(&output_tail) / rms(&input_tail);
            assert!(
                (ratio - 1.0).abs() < 0.02,
                "allpass magnitude drifted at {freq} Hz: ratio={ratio}"
            );
        }
    }

    #[test]
    fn group_delay_is_frequency_dependent_and_stretches_impulse() {
        let mut net = DispersionNetwork::new(48_000.0);
        net.set_stages(48);
        net.set_center_freq_hz(450.0);
        net.set_q(3.0);
        net.set_spread(0.15);

        let gd_center = net.group_delay_samples_at(450.0);
        let gd_high = net.group_delay_samples_at(10_000.0);
        assert!(
            gd_center > gd_high * 3.0,
            "expected frequency-dependent delay peak at center: center={gd_center}, high={gd_high}"
        );

        let mut ir = Vec::with_capacity(4096);
        for i in 0..4096 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, _) = net.process_stereo(x, x);
            ir.push(l);
        }
        // Energy around 450 Hz should be dispersed well past sample 100
        let late_energy: f32 = ir[100..2000].iter().map(|s| s * s).sum();
        assert!(late_energy > 0.01, "impulse did not disperse: {late_energy}");
    }

    #[test]
    fn feedback_and_extreme_64_stages_stay_finite() {
        let mut rng: u64 = 0x1122_3344_5566_7788;
        for topo in [
            DispersionTopology::FirstOrderCascade,
            DispersionTopology::SecondOrderBiquad,
            DispersionTopology::StaggeredSpring,
        ] {
            let mut net = DispersionNetwork::new(f32::NAN);
            net.set_topology(topo);
            net.set_stages(64);
            net.set_center_freq_hz(f32::NAN);
            net.set_q(12.0);
            net.set_feedback(0.85);
            net.set_stereo_offset(0.5);

            for i in 0..2048 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let x = if i % 79 == 0 {
                    f32::NAN
                } else {
                    ((rng as f32) / (u64::MAX as f32)) * 2.0 - 1.0
                };
                let (l, r) = net.process_stereo(x, -x);
                assert!(l.is_finite() && r.is_finite());
            }
        }
    }
}
