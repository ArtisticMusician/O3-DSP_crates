//! Doppler and 2D motion spatialization processor.
//!
//! Models a moving sound source in 2D space relative to a listener using:
//! - A pre-allocated power-of-two fractional delay line read via [`HermiteInterpolator`]
//!   for smooth, artifact-free Doppler pitch shifts (`delay = distance / speed_of_sound`)
//! - Physical inverse-square / configurable distance attenuation (`(ref_dist / d)^rolloff`)
//! - Distance-dependent 1-pole air-absorption high-frequency lowpass filtering
//! - Constant-power stereo azimuth panning
//! - Built-in `Manual`, `LinearPassBy`, and `CircularOrbit` trajectory generators

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::{FRAC_PI_2, TAU};

const SPEED_OF_SOUND: f32 = 343.0;
const MAX_RADIAL_MACH: f32 = 0.85;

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

/// Trajectory mode for [`DopplerMotionProcessor`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MotionMode {
    /// Source position and velocity are controlled directly via setters.
    Manual,
    /// Constant-velocity linear pass-by that loops every `loop_duration_s` seconds.
    LinearPassBy {
        start_x: f32,
        start_y: f32,
        vx: f32,
        vy: f32,
        loop_duration_s: f32,
    },
    /// Circular orbit around `(center_x, center_y)` at `radius_m` and `angular_vel_rad_s`.
    CircularOrbit {
        radius_m: f32,
        angular_vel_rad_s: f32,
        center_x: f32,
        center_y: f32,
    },
}

impl Default for MotionMode {
    fn default() -> Self {
        Self::Manual
    }
}

/// Real-time, zero-allocation 2D Doppler motion spatializer.
#[derive(Debug, Clone)]
pub struct DopplerMotionProcessor {
    sample_rate: f32,
    dt: f32,

    // Pre-allocated delay buffer
    delay_buf: Vec<f32>,
    mask: usize,
    write_idx: usize,
    max_distance_m: f32,

    // 2D kinematics
    motion_mode: MotionMode,
    source_pos: [f32; 2],
    source_vel: [f32; 2],
    listener_pos: [f32; 2],
    trajectory_time_s: f32,

    // Acoustic parameters
    reference_distance_m: f32,
    rolloff: f32,
    air_absorption: f32,

    // State & smoothing
    smoothed_delay_samples: f32,
    delay_smooth_coef: f32,
    air_lp_state: f32,
    mix: ParameterSmoother,

    // Telemetry
    last_distance_m: f32,
    last_radial_vel_mps: f32,
    last_doppler_ratio: f32,
    last_azimuth_rad: f32,
}

impl Default for DopplerMotionProcessor {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl DopplerMotionProcessor {
    /// Create a [`DopplerMotionProcessor`] with `150.0 m` maximum delay distance.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_max_distance(sample_rate, 150.0)
    }

    /// Create a [`DopplerMotionProcessor`] with explicit maximum delay distance in meters.
    pub fn with_max_distance(sample_rate: f32, max_distance_m: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1_000.0, 768_000.0);
        let max_d = sanitize(max_distance_m, 150.0, 5.0, 1000.0);
        let max_samples = ((max_d / SPEED_OF_SOUND) * sr).ceil() as usize + 8;
        let buf_len = max_samples.next_power_of_two();
        let init_delay = (1.0 / SPEED_OF_SOUND) * sr;

        Self {
            sample_rate: sr,
            dt: 1.0 / sr,
            delay_buf: vec![0.0; buf_len],
            mask: buf_len - 1,
            write_idx: 0,
            max_distance_m: max_d,
            motion_mode: MotionMode::Manual,
            source_pos: [0.0, 1.0],
            source_vel: [0.0, 0.0],
            listener_pos: [0.0, 0.0],
            trajectory_time_s: 0.0,
            reference_distance_m: 1.0,
            rolloff: 1.0,
            air_absorption: 0.5,
            smoothed_delay_samples: init_delay,
            delay_smooth_coef: 1.0 - (-1.0 / (0.002 * sr)).exp(),
            air_lp_state: 0.0,
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            last_distance_m: 1.0,
            last_radial_vel_mps: 0.0,
            last_doppler_ratio: 1.0,
            last_azimuth_rad: 0.0,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Current source-to-listener distance in meters.
    #[inline(always)]
    pub fn current_distance(&self) -> f32 {
        self.last_distance_m
    }

    /// Current radial velocity in m/s (positive = receding, negative = approaching).
    #[inline(always)]
    pub fn current_radial_velocity(&self) -> f32 {
        self.last_radial_vel_mps
    }

    /// Current instantaneous Doppler pitch ratio (`> 1.0` approaching, `< 1.0` receding).
    #[inline(always)]
    pub fn current_doppler_ratio(&self) -> f32 {
        self.last_doppler_ratio
    }

    /// Current azimuth angle in radians (`0.0` = front, `+PI/2` = right, `-PI/2` = left).
    #[inline(always)]
    pub fn current_azimuth_rad(&self) -> f32 {
        self.last_azimuth_rad
    }

    /// Select trajectory mode and reset trajectory clock.
    pub fn set_motion_mode(&mut self, mode: MotionMode) {
        self.motion_mode = match mode {
            MotionMode::Manual => MotionMode::Manual,
            MotionMode::LinearPassBy {
                start_x,
                start_y,
                vx,
                vy,
                loop_duration_s,
            } => MotionMode::LinearPassBy {
                start_x: sanitize(start_x, -20.0, -500.0, 500.0),
                start_y: sanitize(start_y, 2.0, -500.0, 500.0),
                vx: sanitize(vx, 20.0, -290.0, 290.0),
                vy: sanitize(vy, 0.0, -290.0, 290.0),
                loop_duration_s: sanitize(loop_duration_s, 4.0, 0.05, 120.0),
            },
            MotionMode::CircularOrbit {
                radius_m,
                angular_vel_rad_s,
                center_x,
                center_y,
            } => MotionMode::CircularOrbit {
                radius_m: sanitize(radius_m, 5.0, 0.1, 200.0),
                angular_vel_rad_s: sanitize(angular_vel_rad_s, 1.5, -50.0, 50.0),
                center_x: sanitize(center_x, 0.0, -500.0, 500.0),
                center_y: sanitize(center_y, 0.0, -500.0, 500.0),
            },
        };
        self.trajectory_time_s = 0.0;
    }

    /// Set manual 2D source position `(x, y)` in meters.
    pub fn set_source_position(&mut self, x_m: f32, y_m: f32) {
        self.source_pos[0] = sanitize(x_m, 0.0, -500.0, 500.0);
        self.source_pos[1] = sanitize(y_m, 1.0, -500.0, 500.0);
    }

    /// Set manual 2D source velocity `(vx, vy)` in m/s.
    pub fn set_source_velocity(&mut self, vx_mps: f32, vy_mps: f32) {
        self.source_vel[0] = sanitize(vx_mps, 0.0, -290.0, 290.0);
        self.source_vel[1] = sanitize(vy_mps, 0.0, -290.0, 290.0);
    }

    /// Set 2D listener position `(x, y)` in meters.
    pub fn set_listener_position(&mut self, x_m: f32, y_m: f32) {
        self.listener_pos[0] = sanitize(x_m, 0.0, -500.0, 500.0);
        self.listener_pos[1] = sanitize(y_m, 0.0, -500.0, 500.0);
    }

    /// Set reference distance in meters where attenuation is unity (`0.1..=50.0`).
    pub fn set_reference_distance(&mut self, meters: f32) {
        self.reference_distance_m = sanitize(meters, 1.0, 0.1, 50.0);
    }

    /// Set distance rolloff exponent (`1.0` = physical inverse-distance `-6 dB/doubling`).
    pub fn set_distance_rolloff(&mut self, rolloff: f32) {
        self.rolloff = sanitize(rolloff, 1.0, 0.0, 3.0);
    }

    /// Set air-absorption lowpass intensity (`0.0..=1.0`).
    pub fn set_air_absorption(&mut self, amount: f32) {
        self.air_absorption = sanitize(amount, 0.5, 0.0, 1.0);
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear delay line, air filter state, and reset trajectory timer.
    pub fn reset(&mut self) {
        self.delay_buf.fill(0.0);
        self.write_idx = 0;
        self.air_lp_state = 0.0;
        self.trajectory_time_s = 0.0;
        let d = ((self.source_pos[0] - self.listener_pos[0]).hypot(
            self.source_pos[1] - self.listener_pos[1],
        ))
        .clamp(0.1, self.max_distance_m);
        self.smoothed_delay_samples = (d / SPEED_OF_SOUND) * self.sample_rate;
    }

    #[inline(always)]
    fn step_kinematics(&mut self) {
        match self.motion_mode {
            MotionMode::Manual => {
                self.source_pos[0] =
                    (self.source_pos[0] + self.source_vel[0] * self.dt).clamp(-500.0, 500.0);
                self.source_pos[1] =
                    (self.source_pos[1] + self.source_vel[1] * self.dt).clamp(-500.0, 500.0);
            }
            MotionMode::LinearPassBy {
                start_x,
                start_y,
                vx,
                vy,
                loop_duration_s,
            } => {
                self.trajectory_time_s += self.dt;
                if self.trajectory_time_s >= loop_duration_s {
                    self.trajectory_time_s -= loop_duration_s;
                }
                self.source_pos[0] = start_x + vx * self.trajectory_time_s;
                self.source_pos[1] = start_y + vy * self.trajectory_time_s;
                self.source_vel = [vx, vy];
            }
            MotionMode::CircularOrbit {
                radius_m,
                angular_vel_rad_s,
                center_x,
                center_y,
            } => {
                self.trajectory_time_s += self.dt;
                let theta = angular_vel_rad_s * self.trajectory_time_s;
                let (sin_t, cos_t) = theta.sin_cos();
                self.source_pos[0] = center_x + radius_m * cos_t;
                self.source_pos[1] = center_y + radius_m * sin_t;
                self.source_vel[0] = -radius_m * angular_vel_rad_s * sin_t;
                self.source_vel[1] = radius_m * angular_vel_rad_s * cos_t;
            }
        }
    }

    #[inline(always)]
    fn read_hermite(&self, delay_samples: f32) -> f32 {
        let max_delay = (self.delay_buf.len() - 4) as f32;
        let d = delay_samples.clamp(1.0, max_delay);
        let int_d = d.floor() as usize;
        let frac = d - int_d as f32;
        let len = self.delay_buf.len();
        let i1 = (self.write_idx + len - int_d) & self.mask;
        let i0 = (i1 + 1) & self.mask;
        let i2 = (i1 + len - 1) & self.mask;
        let i3 = (i1 + len - 2) & self.mask;
        HermiteInterpolator::interpolate(
            self.delay_buf[i0],
            self.delay_buf[i1],
            self.delay_buf[i2],
            self.delay_buf[i3],
            frac,
        )
    }

    /// Process one mono input sample into spatialized `(left, right)` stereo output.
    #[inline(always)]
    pub fn process_stereo(&mut self, input: f32) -> (f32, f32) {
        let dry = sanitize_sample(input);

        self.delay_buf[self.write_idx] = dry;

        self.step_kinematics();
        let dx = self.source_pos[0] - self.listener_pos[0];
        let dy = self.source_pos[1] - self.listener_pos[1];
        let dist = dx.hypot(dy).clamp(0.1, self.max_distance_m);
        self.last_distance_m = dist;

        let radial_vel = ((dx * self.source_vel[0] + dy * self.source_vel[1]) / dist)
            .clamp(-MAX_RADIAL_MACH * SPEED_OF_SOUND, MAX_RADIAL_MACH * SPEED_OF_SOUND);
        self.last_radial_vel_mps = radial_vel;
        self.last_doppler_ratio = SPEED_OF_SOUND / (SPEED_OF_SOUND + radial_vel);

        let target_delay = (dist / SPEED_OF_SOUND) * self.sample_rate;
        self.smoothed_delay_samples +=
            (target_delay - self.smoothed_delay_samples) * self.delay_smooth_coef;

        let delayed = self.read_hermite(self.smoothed_delay_samples);
        self.write_idx = (self.write_idx + 1) & self.mask;

        // Air absorption 1-pole lowpass (stronger damping with distance)
        let cutoff_hz =
            (20_000.0 * (-0.03 * self.air_absorption * dist).exp()).clamp(400.0, 20_000.0);
        let lp_coef = (-TAU * cutoff_hz / self.sample_rate).exp();
        self.air_lp_state = flush_denormal(delayed + lp_coef * (self.air_lp_state - delayed));

        // Distance attenuation
        let atten = (self.reference_distance_m / dist.max(self.reference_distance_m))
            .powf(self.rolloff)
            .clamp(0.0, 1.0);
        let wet_mono = self.air_lp_state * atten;

        // Constant-power azimuth panner: -PI/2 = full left, 0 = center, +PI/2 = full right
        let az = dx.atan2(dy.abs().max(0.05));
        self.last_azimuth_rad = az;
        let pan_angle = (az / std::f32::consts::PI + 0.5).clamp(0.0, 1.0) * FRAC_PI_2;
        let (gain_r, gain_l) = pan_angle.sin_cos();

        let m = self.mix.process_sample();
        let out_l = dry * 0.707_106_77 * (1.0 - m) + wet_mono * gain_l * m;
        let out_r = dry * 0.707_106_77 * (1.0 - m) + wet_mono * gain_r * m;
        (out_l, out_r)
    }

    /// Process a mono input block into stereo `left_out` and `right_out` slices.
    pub fn process_stereo_block(
        &mut self,
        input: &[f32],
        left_out: &mut [f32],
        right_out: &mut [f32],
    ) {
        let n = input.len().min(left_out.len()).min(right_out.len());
        for i in 0..n {
            let (ol, or) = self.process_stereo(input[i]);
            left_out[i] = ol;
            right_out[i] = or;
        }
    }
}

impl Processor for DopplerMotionProcessor {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let (l, r) = self.process_stereo(sample);
        0.5 * (l + r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zero_crossings(xs: &[f32]) -> usize {
        xs.windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count()
    }

    #[test]
    fn silence_and_dc_stay_finite() {
        let mut dp = DopplerMotionProcessor::new(48_000.0);
        for _ in 0..2048 {
            let (l, r) = dp.process_stereo(0.0);
            assert_eq!((l, r), (0.0, 0.0));
        }
        dp.reset();
        for _ in 0..2048 {
            let (l, r) = dp.process_stereo(0.5);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn approaching_source_shifts_pitch_up_and_receding_shifts_down() {
        let sr = 48_000.0;
        let freq = 440.0;

        let mut app = DopplerMotionProcessor::new(sr);
        app.set_source_position(0.0, 80.0);
        app.set_source_velocity(0.0, -50.0); // approaching at 50 m/s
        app.set_distance_rolloff(0.0);
        app.set_air_absorption(0.0);

        let mut app_out = Vec::with_capacity(24_000);
        for i in 0..24_000 {
            let x = (TAU * freq * i as f32 / sr).sin();
            app_out.push(app.process_sample(x));
        }
        let zc_app = zero_crossings(&app_out[12_000..]);

        let mut rec = DopplerMotionProcessor::new(sr);
        rec.set_source_position(0.0, 10.0);
        rec.set_source_velocity(0.0, 50.0); // receding at 50 m/s
        rec.set_distance_rolloff(0.0);
        rec.set_air_absorption(0.0);

        let mut rec_out = Vec::with_capacity(24_000);
        for i in 0..24_000 {
            let x = (TAU * freq * i as f32 / sr).sin();
            rec_out.push(rec.process_sample(x));
        }
        let zc_rec = zero_crossings(&rec_out[12_000..]);

        assert!(
            zc_app > zc_rec + 20,
            "approaching ({zc_app}) did not shift pitch higher than receding ({zc_rec})"
        );
    }

    #[test]
    fn distance_doubling_halves_amplitude_and_azimuth_pans() {
        let sr = 48_000.0;
        let mut near = DopplerMotionProcessor::new(sr);
        near.set_source_position(0.0, 2.0);
        near.set_reference_distance(1.0);
        near.set_distance_rolloff(1.0);
        near.set_air_absorption(0.0);

        let mut far = DopplerMotionProcessor::new(sr);
        far.set_source_position(0.0, 4.0);
        far.set_reference_distance(1.0);
        far.set_distance_rolloff(1.0);
        far.set_air_absorption(0.0);

        let mut near_peak = 0.0f32;
        let mut far_peak = 0.0f32;
        for i in 0..4096 {
            let x = (TAU * 300.0 * i as f32 / sr).sin();
            let (nl, _) = near.process_stereo(x);
            let (fl, _) = far.process_stereo(x);
            if i > 2048 {
                near_peak = near_peak.max(nl.abs());
                far_peak = far_peak.max(fl.abs());
            }
        }
        let ratio = near_peak / far_peak.max(1e-6);
        assert!((ratio - 2.0).abs() < 0.1, "expected 2:1 attenuation ratio, got {ratio}");

        // Right-side source should be louder in right channel
        let mut pan_r = DopplerMotionProcessor::new(sr);
        pan_r.set_source_position(5.0, 1.0);
        let mut sum_l = 0.0f32;
        let mut sum_r = 0.0f32;
        for i in 0..2048 {
            let (l, r) = pan_r.process_stereo((TAU * 300.0 * i as f32 / sr).sin());
            if i > 1024 {
                sum_l += l.abs();
                sum_r += r.abs();
            }
        }
        assert!(sum_r > sum_l * 2.0);
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut dp = DopplerMotionProcessor::new(48_000.0);
        dp.set_source_position(f32::NAN, f32::INFINITY);
        dp.set_source_velocity(f32::INFINITY, f32::NEG_INFINITY);
        dp.set_reference_distance(f32::NAN);
        dp.set_distance_rolloff(f32::NAN);
        dp.set_air_absorption(f32::NAN);
        dp.set_mix(f32::NAN);
        dp.set_motion_mode(MotionMode::CircularOrbit {
            radius_m: f32::NAN,
            angular_vel_rad_s: f32::INFINITY,
            center_x: 0.0,
            center_y: 0.0,
        });

        let mut seed = 0x9876_5432_10FE_DCBAu64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let s = if i % 73 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            let (l, r) = dp.process_stereo(s);
            assert!(l.is_finite() && r.is_finite());
        }
    }
}
