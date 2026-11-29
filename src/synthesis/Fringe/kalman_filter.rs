//! Adaptive 1D & 2D Kinematic Kalman Audio Filter.
//!
//! Originating in aerospace guidance, robotics, and navigation systems, a Kalman filter
//! recursively estimates the hidden state of a dynamical system from noisy observations by
//! balancing its internal predictive model (process noise covariance `Q`) against incoming
//! measurements (measurement noise covariance `R`).
//!
//! # Musical & Sonic Character
//! - **Low `Q`, High `R`**: The filter distrusts rapid waveform excursions, stripping sharp
//!   transients as "noise" and synthesizing an eerie, predictive, smoothed harmonic contour.
//! - **High `Q`, Low `R`**: Tightly tracks the incoming audio with minimal phase lag.
//! - **Velocity Model (`KalmanModel::Velocity`)**: Tracks both sample amplitude and slope
//!   (`dx/dt`), improving sine/ramp tracking at higher frequencies.
//! - **Innovation Mode (`KalmanOutputMode::Innovation`)**: Outputs the prediction residual
//!   (`z - x_pred`), isolating transients and unexpected harmonic events.
//!
//! All state is stack-allocated with zero heap allocations on construction or audio processing.

use crate::synthesis::utils::{ParameterSmoother, Processor};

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
    if x.abs() < 1e-24 {
        0.0
    } else {
        x
    }
}

/// State-space motion model used by [`KalmanAudioFilter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KalmanModel {
    /// 1st-order random-walk amplitude model (`x[n+1] = x[n] + w`).
    #[default]
    Scalar,
    /// 2nd-order damped position-velocity kinematic model (`[x, v]`).
    Velocity,
}

/// Output tap selected by [`KalmanAudioFilter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KalmanOutputMode {
    /// Filtered state estimate `x[n|n]`.
    #[default]
    Estimate,
    /// Prediction residual `z[n] - x[n|n-1]` (isolates transients & unpredicted detail).
    Innovation,
}

/// Real-time, zero-allocation Kalman audio filter.
#[derive(Debug, Clone, Copy)]
pub struct KalmanAudioFilter {
    sample_rate: f32,
    x: f32,
    v: f32,
    p: f32,
    p01: f32,
    p11: f32,

    q_smoother: ParameterSmoother,
    r_smoother: ParameterSmoother,
    mix_smoother: ParameterSmoother,

    k: f32,
    k_v: f32,
    last_innovation: f32,
    velocity_damping: f32,

    model: KalmanModel,
    output_mode: KalmanOutputMode,
}

impl Default for KalmanAudioFilter {
    fn default() -> Self {
        Self::new(0.01, 0.5)
    }
}

impl KalmanAudioFilter {
    /// Creates a new Kalman filter for audio at `48_000.0` Hz.
    ///
    /// * `process_noise` (`Q`): Low values (`1e-4..=0.05`) make tracking rigid/predictive.
    /// * `measurement_noise` (`R`): High values (`0.1..=10.0`) distrust the input, creating
    ///   eerie, smoothed predictive tracking artifacts.
    pub fn new(process_noise: f32, measurement_noise: f32) -> Self {
        Self::with_sample_rate(48_000.0, process_noise, measurement_noise)
    }

    /// Creates a new Kalman filter with an explicit sample rate for parameter smoothing.
    pub fn with_sample_rate(
        sample_rate: f32,
        process_noise: f32,
        measurement_noise: f32,
    ) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        let q = sanitize(process_noise, 0.01, 1e-9, 1e4);
        let r = sanitize(measurement_noise, 0.5, 1e-9, 1e4);

        Self {
            sample_rate: sr,
            x: 0.0,
            v: 0.0,
            p: 1.0,
            p01: 0.0,
            p11: 1.0,
            q_smoother: ParameterSmoother::new(sr, 5.0, q),
            r_smoother: ParameterSmoother::new(sr, 5.0, r),
            mix_smoother: ParameterSmoother::new(sr, 5.0, 1.0),
            k: 0.0,
            k_v: 0.0,
            last_innovation: 0.0,
            velocity_damping: 0.85,
            model: KalmanModel::Scalar,
            output_mode: KalmanOutputMode::Estimate,
        }
    }

    /// Update process noise covariance `Q` (`1e-9..=1e4`, smoothed).
    pub fn set_process_noise(&mut self, process_noise: f32) {
        self.q_smoother
            .set_target(sanitize(process_noise, 0.01, 1e-9, 1e4));
    }

    /// Update measurement noise covariance `R` (`1e-9..=1e4`, smoothed).
    pub fn set_measurement_noise(&mut self, measurement_noise: f32) {
        self.r_smoother
            .set_target(sanitize(measurement_noise, 0.5, 1e-9, 1e4));
    }

    /// Select 1D [`KalmanModel::Scalar`] or 2D [`KalmanModel::Velocity`] state model.
    pub fn set_model(&mut self, model: KalmanModel) {
        self.model = model;
    }

    /// Select [`KalmanOutputMode::Estimate`] or [`KalmanOutputMode::Innovation`].
    pub fn set_output_mode(&mut self, mode: KalmanOutputMode) {
        self.output_mode = mode;
    }

    /// Set velocity damping factor (`0.0..=0.999`, default `0.85`) for [`KalmanModel::Velocity`].
    pub fn set_velocity_damping(&mut self, damping: f32) {
        self.velocity_damping = sanitize(damping, 0.85, 0.0, 0.999);
    }

    /// Set dry/wet mix (`0.0..=1.0`, smoothed).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix_smoother.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Current primary Kalman gain `K` in `0.0..=1.0`.
    #[inline(always)]
    pub fn kalman_gain(&self) -> f32 {
        self.k
    }

    /// Current estimated amplitude state `x`.
    #[inline(always)]
    pub fn estimate(&self) -> f32 {
        self.x
    }

    /// Current estimated slope/velocity state `v` (used in [`KalmanModel::Velocity`]).
    #[inline(always)]
    pub fn velocity(&self) -> f32 {
        self.v
    }

    /// Current position error covariance `P`.
    #[inline(always)]
    pub fn covariance(&self) -> f32 {
        self.p
    }

    /// Most recent prediction residual `z - x_pred`.
    #[inline(always)]
    pub fn innovation(&self) -> f32 {
        self.last_innovation
    }

    /// Active state-space model.
    #[inline(always)]
    pub fn model(&self) -> KalmanModel {
        self.model
    }

    /// Active output mode.
    #[inline(always)]
    pub fn output_mode(&self) -> KalmanOutputMode {
        self.output_mode
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Reset internal state and covariance.
    pub fn reset(&mut self) {
        self.x = 0.0;
        self.v = 0.0;
        self.p = 1.0;
        self.p01 = 0.0;
        self.p11 = 1.0;
        self.k = 0.0;
        self.k_v = 0.0;
        self.last_innovation = 0.0;
    }

    /// Process a single audio sample through the prediction-correction loop.
    #[inline]
    pub fn tick(&mut self, measurement: f32) -> f32 {
        let z = sanitize_sample(measurement);
        let q = self.q_smoother.process_sample().max(1e-9);
        let r = self.r_smoother.process_sample().max(1e-9);
        let mix = self.mix_smoother.process_sample();

        match self.model {
            KalmanModel::Scalar => {
                // Prediction update
                let p_pred = (self.p + q).min(1e6);

                // Measurement update (Kalman gain)
                let denom = (p_pred + r).max(1e-12);
                let k = (p_pred / denom).clamp(0.0, 1.0);
                let innov = z - self.x;

                self.k = k;
                self.k_v = 0.0;
                self.last_innovation = flush_denormal(innov);
                self.x = flush_denormal(self.x + k * innov);
                self.p = flush_denormal(((1.0 - k) * p_pred).max(0.0));
            }
            KalmanModel::Velocity => {
                let d = self.velocity_damping;

                // State prediction: F = [[1, 1], [0, d]]
                let x_pred = self.x + self.v;
                let v_pred = d * self.v;

                // Covariance prediction: P_pred = F * P * F^T + Q_mat
                let p00_pred = (self.p + 2.0 * self.p01 + self.p11 + q * 0.25).min(1e6);
                let p01_pred = (d * (self.p01 + self.p11)).clamp(-1e6, 1e6);
                let p11_pred = (d * d * self.p11 + q).min(1e6);

                // Measurement update: H = [1, 0]
                let s = (p00_pred + r).max(1e-12);
                let k0 = (p00_pred / s).clamp(0.0, 1.0);
                let k1 = (p01_pred / s).clamp(-2.0, 2.0);
                let innov = z - x_pred;

                self.k = k0;
                self.k_v = k1;
                self.last_innovation = flush_denormal(innov);
                self.x = flush_denormal(x_pred + k0 * innov);
                self.v = flush_denormal((v_pred + k1 * innov).clamp(-16.0, 16.0));

                self.p = flush_denormal(((1.0 - k0) * p00_pred).max(0.0));
                self.p01 = flush_denormal(((1.0 - k0) * p01_pred).clamp(-1e6, 1e6));
                self.p11 = flush_denormal((p11_pred - k1 * p01_pred).max(0.0));
            }
        }

        let wet = match self.output_mode {
            KalmanOutputMode::Estimate => self.x,
            KalmanOutputMode::Innovation => self.last_innovation,
        };
        flush_denormal(z + mix * (wet - z))
    }
}

impl Processor for KalmanAudioFilter {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.tick(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn silence_and_dc_converge_cleanly() {
        let mut kf = KalmanAudioFilter::new(0.01, 0.5);
        for _ in 0..512 {
            let out = kf.tick(0.0);
            assert!(out.is_finite());
            assert_eq!(out, 0.0);
        }

        let mut dc_out = 0.0;
        for _ in 0..1_024 {
            dc_out = kf.tick(0.75);
        }
        assert!(
            (dc_out - 0.75).abs() < 1e-4,
            "DC did not converge: {dc_out}"
        );
    }

    #[test]
    fn scalar_kalman_gain_converges_to_analytical_riccati_steady_state() {
        let q = 0.02_f32;
        let r = 0.5_f32;
        let mut kf = KalmanAudioFilter::new(q, r);

        for i in 0..2_000 {
            let s = (i as f32 * 0.05).sin();
            let _ = kf.tick(s);
        }

        // Steady-state algebraic Riccati solution:
        // P_pred = (q + sqrt(q^2 + 4*q*r)) / 2, K = P_pred / (P_pred + r)
        let p_pred_exact = 0.5 * (q + (q * q + 4.0 * q * r).sqrt());
        let k_exact = p_pred_exact / (p_pred_exact + r);

        assert!(
            (kf.kalman_gain() - k_exact).abs() < 1e-4,
            "K={} != analytical K={}",
            kf.kalman_gain(),
            k_exact
        );
    }

    #[test]
    fn high_r_attenuates_sharp_transients_more_than_low_r() {
        let mut smooth_kf = KalmanAudioFilter::new(0.001, 5.0);
        let mut fast_kf = KalmanAudioFilter::new(0.5, 0.01);

        let mut peak_smooth = 0.0f32;
        let mut peak_fast = 0.0f32;
        for i in 0..256 {
            let impulse = if i == 32 { 1.0 } else { 0.0 };
            peak_smooth = peak_smooth.max(smooth_kf.tick(impulse).abs());
            peak_fast = peak_fast.max(fast_kf.tick(impulse).abs());
        }

        assert!(
            peak_smooth < peak_fast * 0.25,
            "high R should suppress impulse: smooth={peak_smooth}, fast={peak_fast}"
        );
    }

    #[test]
    fn velocity_model_tracks_ramp_with_lower_lag_than_scalar() {
        let mut scalar = KalmanAudioFilter::new(0.01, 0.5);
        let mut vel = KalmanAudioFilter::new(0.01, 0.5);
        vel.set_model(KalmanModel::Velocity);
        vel.set_velocity_damping(0.99);

        let mut err_scalar = 0.0f32;
        let mut err_vel = 0.0f32;
        for i in 0..400 {
            let target = (TAU * 500.0 * i as f32 / 48_000.0).sin() * 0.5;
            let y_s = scalar.tick(target);
            let y_v = vel.tick(target);
            if i >= 200 {
                err_scalar += (y_s - target).abs();
                err_vel += (y_v - target).abs();
            }
        }

        assert!(
            err_vel < err_scalar,
            "velocity model should track sine with less lag: vel={err_vel}, scalar={err_scalar}"
        );
    }

    #[test]
    fn innovation_mode_isolates_spikes_and_rejects_steady_dc() {
        let mut kf = KalmanAudioFilter::new(0.01, 0.5);
        kf.set_output_mode(KalmanOutputMode::Innovation);

        for _ in 0..500 {
            let _ = kf.tick(0.5);
        }
        let steady = kf.tick(0.5);
        assert!(steady.abs() < 1e-4, "steady DC innovation was {steady}");

        let spike = kf.tick(1.5);
        assert!(spike > 0.5, "spike innovation was too small: {spike}");
    }

    #[test]
    fn extreme_and_non_finite_inputs_stay_stable() {
        let mut kf = KalmanAudioFilter::new(f32::NAN, f32::INFINITY);
        kf.set_model(KalmanModel::Velocity);
        kf.set_process_noise(f32::NEG_INFINITY);
        kf.set_measurement_noise(0.0);
        kf.set_velocity_damping(f32::NAN);
        kf.set_mix(f32::NAN);

        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for i in 0..10_000 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let u = ((state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 / 16_777_216.0)
                * 2.0
                - 1.0;
            let x = match i % 500 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => 1e-39,
                _ => u,
            };
            let y = kf.tick(x);
            assert!(y.is_finite(), "non-finite output at {i}: {y}");
            assert!(kf.covariance().is_finite() && kf.covariance() >= 0.0);
        }

        kf.reset();
        assert_eq!(kf.estimate(), 0.0);
        assert_eq!(kf.velocity(), 0.0);
    }
}
