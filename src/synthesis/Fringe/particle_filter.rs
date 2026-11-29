//! Sequential Monte Carlo (Particle) Audio Filter.
//!
//! Originating in AI, robotics, and Bayesian target tracking, a **Particle Filter** maintains
//! a swarm of `NUM_PARTICLES` hypotheses `(position, velocity)` that evolve stochastically,
//! score their likelihood against each incoming audio sample, and undergo low-variance
//! systematic resampling when the Effective Sample Size (ESS) drops.
//!
//! # Musical & Sonic Character
//! - **Organic granular tracking**: Rather than hard quantization or static filtering, a swarm
//!   of stochastic agents chases the waveform in real time.
//! - **Dynamic complexity response**: Steady tones are tracked cleanly; rapid transients and
//!   dense harmonics scatter the swarm, yielding an organic, acoustic-insect-like textural
//!   degradation.
//! - **Zero heap allocations**: All particle states, weights, log-weights, CDFs, and
//!   resampling scratch buffers live in fixed-size stack arrays `[f32; NUM_PARTICLES]`.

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

/// Output estimator for [`ParticleAudioFilter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ParticleEstimateMode {
    /// Posterior weighted mean `sum(w_i * x_i)`.
    #[default]
    WeightedMean,
    /// Maximum a posteriori (highest-weight) particle `x_{argmax w_i}`.
    MapParticle,
    /// Instantaneous swarm standard deviation (measures tracking uncertainty / transient scatter).
    SwarmSpread,
}

/// Real-time, zero-allocation Sequential Monte Carlo particle audio filter.
#[derive(Debug, Clone)]
pub struct ParticleAudioFilter<const NUM_PARTICLES: usize = 64> {
    particles_x: [f32; NUM_PARTICLES],
    particles_v: [f32; NUM_PARTICLES],
    weights: [f32; NUM_PARTICLES],
    log_weights: [f32; NUM_PARTICLES],
    cdf: [f32; NUM_PARTICLES],
    scratch_x: [f32; NUM_PARTICLES],
    scratch_v: [f32; NUM_PARTICLES],

    process_noise: f32,
    observation_noise: f32,
    velocity_coupling: f32,
    velocity_damping: f32,
    resample_threshold: f32,
    roughening: f32,
    mix_smoother: ParameterSmoother,

    mode: ParticleEstimateMode,
    rng_state: u64,
    initial_seed: u64,

    last_ess: f32,
    last_variance: f32,
    last_estimate: f32,
}

impl<const NUM_PARTICLES: usize> Default for ParticleAudioFilter<NUM_PARTICLES> {
    fn default() -> Self {
        Self::new(0.05, 0.08)
    }
}

impl<const NUM_PARTICLES: usize> ParticleAudioFilter<NUM_PARTICLES> {
    /// Create a new particle filter with `NUM_PARTICLES >= 4`.
    ///
    /// * `process_noise`: Exploration jitter per sample (`1e-5..=2.0`, default `0.05`).
    /// * `observation_noise`: Likelihood width `R` (`1e-4..=5.0`, default `0.08`).
    pub fn new(process_noise: f32, observation_noise: f32) -> Self {
        assert!(
            NUM_PARTICLES >= 4,
            "Particle count must be at least 4."
        );

        let inv_n = 1.0 / NUM_PARTICLES as f32;
        let log_inv_n = inv_n.ln();
        let seed = 0x9e37_79b9_7f4a_7c15_u64;

        Self {
            particles_x: [0.0; NUM_PARTICLES],
            particles_v: [0.0; NUM_PARTICLES],
            weights: [inv_n; NUM_PARTICLES],
            log_weights: [log_inv_n; NUM_PARTICLES],
            cdf: [0.0; NUM_PARTICLES],
            scratch_x: [0.0; NUM_PARTICLES],
            scratch_v: [0.0; NUM_PARTICLES],
            process_noise: sanitize(process_noise, 0.05, 1e-5, 2.0),
            observation_noise: sanitize(observation_noise, 0.08, 1e-4, 5.0),
            velocity_coupling: 0.45,
            velocity_damping: 0.75,
            resample_threshold: 0.5,
            roughening: 0.05,
            mix_smoother: ParameterSmoother::new(48_000.0, 10.0, 1.0),
            mode: ParticleEstimateMode::WeightedMean,
            rng_state: seed,
            initial_seed: seed,
            last_ess: NUM_PARTICLES as f32,
            last_variance: 0.0,
            last_estimate: 0.0,
        }
    }

    /// Set process exploration noise (`1e-5..=2.0`).
    pub fn set_process_noise(&mut self, process_noise: f32) {
        self.process_noise = sanitize(process_noise, 0.05, 1e-5, 2.0);
    }

    /// Set observation likelihood noise (`1e-4..=5.0`).
    pub fn set_observation_noise(&mut self, observation_noise: f32) {
        self.observation_noise = sanitize(observation_noise, 0.08, 1e-4, 5.0);
    }

    /// Set velocity coupling (`0.0..=1.0`, default `0.45`).
    pub fn set_velocity_coupling(&mut self, coupling: f32) {
        self.velocity_coupling = sanitize(coupling, 0.45, 0.0, 1.0);
    }

    /// Set velocity damping (`0.0..=0.98`, default `0.75`).
    pub fn set_velocity_damping(&mut self, damping: f32) {
        self.velocity_damping = sanitize(damping, 0.75, 0.0, 0.98);
    }

    /// Set systematic resampling ESS threshold ratio (`0.05..=1.0`, default `0.5`).
    pub fn set_resample_threshold(&mut self, threshold: f32) {
        self.resample_threshold = sanitize(threshold, 0.5, 0.05, 1.0);
    }

    /// Set post-resampling roughening scale (`0.0..=1.0`, default `0.05`).
    pub fn set_roughening(&mut self, roughening: f32) {
        self.roughening = sanitize(roughening, 0.05, 0.0, 1.0);
    }

    /// Select output estimator ([`ParticleEstimateMode`]).
    pub fn set_mode(&mut self, mode: ParticleEstimateMode) {
        self.mode = mode;
    }

    /// Set dry/wet mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix_smoother.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Set deterministic PRNG seed (non-zero; `0` is mapped to a fixed non-zero constant).
    pub fn set_seed(&mut self, seed: u64) {
        let s = if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        };
        self.initial_seed = s;
        self.rng_state = s;
    }

    /// Reset particles, weights, and PRNG to initial deterministic state.
    pub fn reset(&mut self) {
        self.mix_smoother.snap();
        let inv_n = 1.0 / NUM_PARTICLES as f32;
        let log_inv_n = inv_n.ln();
        self.particles_x = [0.0; NUM_PARTICLES];
        self.particles_v = [0.0; NUM_PARTICLES];
        self.weights = [inv_n; NUM_PARTICLES];
        self.log_weights = [log_inv_n; NUM_PARTICLES];
        self.cdf = [0.0; NUM_PARTICLES];
        self.scratch_x = [0.0; NUM_PARTICLES];
        self.scratch_v = [0.0; NUM_PARTICLES];
        self.rng_state = self.initial_seed;
        self.last_ess = NUM_PARTICLES as f32;
        self.last_variance = 0.0;
        self.last_estimate = 0.0;
    }

    /// Effective Sample Size (`1.0..=NUM_PARTICLES as f32`).
    #[inline(always)]
    pub fn effective_sample_size(&self) -> f32 {
        self.last_ess
    }

    /// Current weighted particle variance.
    #[inline(always)]
    pub fn particle_variance(&self) -> f32 {
        self.last_variance
    }

    /// Latest posterior weighted mean estimate.
    #[inline(always)]
    pub fn estimate(&self) -> f32 {
        self.last_estimate
    }

    /// Read-only slice of current particle positions.
    #[inline(always)]
    pub fn particles(&self) -> &[f32; NUM_PARTICLES] {
        &self.particles_x
    }

    /// Read-only slice of current normalized particle weights.
    #[inline(always)]
    pub fn weights(&self) -> &[f32; NUM_PARTICLES] {
        &self.weights
    }

    #[inline(always)]
    fn next_uniform(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let bits = x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40;
        (bits as f32) * (1.0 / 16_777_216.0)
    }

    /// Bounded zero-mean unit-variance CLT Gaussian approximation (`4` uniforms).
    #[inline(always)]
    fn next_gaussian(&mut self) -> f32 {
        let sum = self.next_uniform()
            + self.next_uniform()
            + self.next_uniform()
            + self.next_uniform();
        1.732_050_8 * (sum - 2.0)
    }

    /// Process a single audio sample through particle propagation, weighting, and resampling.
    #[inline]
    pub fn tick(&mut self, measurement: f32) -> f32 {
        let z = sanitize_sample(measurement).clamp(-16.0, 16.0);
        let inv_r2 = 0.5 / (self.observation_noise * self.observation_noise);
        let q = self.process_noise;
        let q_vel = q * 0.5;
        let vc = self.velocity_coupling;
        let vd = self.velocity_damping;

        // 1. Propagate particles and accumulate unnormalized log-weights.
        let mut max_log_w = f32::NEG_INFINITY;
        for i in 0..NUM_PARTICLES {
            let v_next = (vd * self.particles_v[i] + q_vel * self.next_gaussian()).clamp(-8.0, 8.0);
            let x_next = (self.particles_x[i] + vc * v_next + q * self.next_gaussian())
                .clamp(-16.0, 16.0);

            self.particles_v[i] = v_next;
            self.particles_x[i] = x_next;

            let err = z - x_next;
            let lw = self.log_weights[i] - err * err * inv_r2;
            self.log_weights[i] = lw;
            if lw > max_log_w {
                max_log_w = lw;
            }
        }

        // 2. Log-sum-exp weight normalization with underflow guard.
        let mut sum_w = 0.0f32;
        if max_log_w.is_finite() {
            for i in 0..NUM_PARTICLES {
                let shifted = self.log_weights[i] - max_log_w;
                let w = if shifted < -80.0 { 0.0 } else { shifted.exp() };
                self.weights[i] = w;
                sum_w += w;
            }
        }

        let inv_n = 1.0 / NUM_PARTICLES as f32;
        if sum_w > 1e-30 && sum_w.is_finite() {
            let inv_sum = 1.0 / sum_w;
            for i in 0..NUM_PARTICLES {
                let w = self.weights[i] * inv_sum;
                self.weights[i] = w;
                self.log_weights[i] = if w > 1e-35 { w.ln() } else { -80.0 };
            }
        } else {
            let log_inv_n = inv_n.ln();
            for i in 0..NUM_PARTICLES {
                self.weights[i] = inv_n;
                self.log_weights[i] = log_inv_n;
            }
        }

        // 3. Posterior statistics: weighted mean, MAP particle, variance, ESS.
        let mut mean = 0.0f32;
        let mut map_idx = 0usize;
        let mut max_w = -1.0f32;
        let mut sum_w2 = 0.0f32;

        for i in 0..NUM_PARTICLES {
            let w = self.weights[i];
            mean += w * self.particles_x[i];
            sum_w2 += w * w;
            if w > max_w {
                max_w = w;
                map_idx = i;
            }
        }

        let mut var = 0.0f32;
        for i in 0..NUM_PARTICLES {
            let d = self.particles_x[i] - mean;
            var += self.weights[i] * d * d;
        }

        let ess = if sum_w2 > 1e-30 {
            (1.0 / sum_w2).clamp(1.0, NUM_PARTICLES as f32)
        } else {
            NUM_PARTICLES as f32
        };

        self.last_estimate = flush_denormal(mean);
        self.last_variance = flush_denormal(var);
        self.last_ess = ess;
        let map_val = self.particles_x[map_idx];

        // 4. Low-variance O(N) systematic resampling when ESS falls below threshold.
        if ess < self.resample_threshold * NUM_PARTICLES as f32 {
            let mut acc = 0.0f32;
            for i in 0..NUM_PARTICLES {
                acc += self.weights[i];
                self.cdf[i] = acc;
            }
            self.cdf[NUM_PARTICLES - 1] = 1.0;

            let u0 = self.next_uniform() * inv_n;
            let mut j = 0usize;
            let rough = self.roughening * q;

            for i in 0..NUM_PARTICLES {
                let target = u0 + (i as f32) * inv_n;
                while j + 1 < NUM_PARTICLES && self.cdf[j] < target {
                    j += 1;
                }
                let jitter = if rough > 0.0 {
                    rough * self.next_gaussian()
                } else {
                    0.0
                };
                self.scratch_x[i] = (self.particles_x[j] + jitter).clamp(-16.0, 16.0);
                self.scratch_v[i] = self.particles_v[j];
            }

            let log_inv_n = inv_n.ln();
            for i in 0..NUM_PARTICLES {
                self.particles_x[i] = self.scratch_x[i];
                self.particles_v[i] = self.scratch_v[i];
                self.weights[i] = inv_n;
                self.log_weights[i] = log_inv_n;
            }
        }

        let wet = match self.mode {
            ParticleEstimateMode::WeightedMean => self.last_estimate,
            ParticleEstimateMode::MapParticle => map_val,
            ParticleEstimateMode::SwarmSpread => self.last_variance.sqrt(),
        };

        let mix = self.mix_smoother.process_sample();
        flush_denormal(z + mix * (wet - z))
    }
}

impl<const NUM_PARTICLES: usize> Processor for ParticleAudioFilter<NUM_PARTICLES> {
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
    fn silence_remains_bounded_and_finite() {
        let mut pf = ParticleAudioFilter::<64>::new(0.01, 0.05);
        for _ in 0..512 {
            let y = pf.tick(0.0);
            assert!(y.is_finite());
            assert!(y.abs() < 0.05, "silence drifted: {y}");
        }
    }

    #[test]
    fn tracks_sine_wave_with_high_correlation() {
        let mut pf = ParticleAudioFilter::<64>::new(0.08, 0.05);
        let mut num = 0.0f32;
        let mut den_x = 0.0f32;
        let mut den_y = 0.0f32;
        let mut sq_err = 0.0f32;
        let n = 1_000usize;

        for i in 0..n {
            let x = (TAU * 220.0 * i as f32 / 48_000.0).sin() * 0.7;
            let y = pf.tick(x);
            if i >= 100 {
                num += x * y;
                den_x += x * x;
                den_y += y * y;
                sq_err += (x - y) * (x - y);
            }
        }

        let corr = num / (den_x * den_y).sqrt().max(1e-12);
        let rmse = (sq_err / (n - 100) as f32).sqrt();
        assert!(corr > 0.85, "poor sine tracking correlation: {corr}");
        assert!(rmse < 0.25, "high sine tracking RMSE: {rmse}");
    }

    #[test]
    fn converges_to_dc_step() {
        let mut pf = ParticleAudioFilter::<64>::new(0.05, 0.05);
        let mut avg = 0.0f32;
        for i in 0..400 {
            let y = pf.tick(0.6);
            if i >= 300 {
                avg += y;
            }
        }
        avg /= 100.0;
        assert!((avg - 0.6).abs() < 0.05, "step mean = {avg}");
    }

    #[test]
    fn deterministic_reproducibility_with_seed_and_reset() {
        let mut a = ParticleAudioFilter::<32>::new(0.05, 0.08);
        let mut b = ParticleAudioFilter::<32>::new(0.05, 0.08);
        a.set_seed(0xdead_beef_cafe_babe);
        b.set_seed(0xdead_beef_cafe_babe);

        let mut first_run = Vec::with_capacity(128);
        for i in 0..128 {
            let x = (i as f32 * 0.09).sin() * 0.5;
            let ya = a.tick(x);
            let yb = b.tick(x);
            assert_eq!(ya, yb, "seeded filters diverged at {i}");
            first_run.push(ya);
        }

        a.reset();
        for (i, &expected) in first_run.iter().enumerate() {
            let x = (i as f32 * 0.09).sin() * 0.5;
            assert_eq!(a.tick(x), expected, "reset did not reproduce sample {i}");
        }
    }

    #[test]
    fn weights_normalize_and_ess_stays_bounded() {
        let mut pf = ParticleAudioFilter::<64>::new(0.05, 0.08);
        pf.set_resample_threshold(0.05); // Allow ESS to vary before resampling

        for i in 0..300 {
            let x = ((i as f32) * 0.13).sin();
            let _ = pf.tick(x);
            let sum_w: f32 = pf.weights().iter().sum();
            assert!((sum_w - 1.0).abs() < 1e-4, "weights summed to {sum_w}");
            let ess = pf.effective_sample_size();
            assert!((1.0..=64.0).contains(&ess), "ESS out of range: {ess}");
        }
    }

    #[test]
    fn map_and_swarm_spread_modes_work() {
        let mut map_pf = ParticleAudioFilter::<32>::new(0.05, 0.05);
        map_pf.set_mode(ParticleEstimateMode::MapParticle);
        let mut spread_pf = ParticleAudioFilter::<32>::new(0.1, 0.05);
        spread_pf.set_mode(ParticleEstimateMode::SwarmSpread);

        let mut max_spread = 0.0f32;
        for i in 0..200 {
            let x = if i == 100 { 1.0 } else { 0.0 };
            assert!(map_pf.tick(x).is_finite());
            let s = spread_pf.tick(x);
            assert!(s >= 0.0 && s.is_finite());
            max_spread = max_spread.max(s);
        }
        assert!(max_spread > 0.0);
    }

    #[test]
    fn extreme_and_non_finite_inputs_stay_stable() {
        let mut pf = ParticleAudioFilter::<16>::new(f32::NAN, f32::INFINITY);
        pf.set_process_noise(100.0);
        pf.set_observation_noise(0.0);
        pf.set_velocity_coupling(f32::NAN);
        pf.set_velocity_damping(5.0);
        pf.set_resample_threshold(f32::NAN);
        pf.set_roughening(f32::INFINITY);
        pf.set_mix(f32::NAN);

        let mut state = 0xfeed_face_cafe_1234_u64;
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
                _ => u,
            };
            let y = pf.tick(x);
            assert!(y.is_finite(), "non-finite output at {i}: {y}");
            assert!((-16.0001..=16.0001).contains(&y));
        }
    }
}
