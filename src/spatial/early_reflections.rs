//! Standalone shoebox image-source early-reflection generator.
//!
//! Computes 1st- through 3rd-order geometric image-source reflections (up to
//! [`MAX_EARLY_REFLECTIONS`] = 64 taps) from room dimensions, source position,
//! listener position, and independent 6-wall absorption coefficients. Each tap is
//! read via [`HermiteInterpolator`], filtered by a bounce-order-scaled 1-pole
//! high-frequency wall absorption filter, panned in stereo, and shaped by an
//! M/S stereo width stage—completely standalone from any late reverberation tail.

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::{FRAC_PI_2, TAU};

/// Maximum number of geometric early-reflection taps stored in [`EarlyReflectionGenerator`].
pub const MAX_EARLY_REFLECTIONS: usize = 64;

const SPEED_OF_SOUND: f32 = 343.0;
const MAX_ROOM_DIM_M: f32 = 60.0;
const MAX_PRE_DELAY_MS: f32 = 150.0;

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

#[derive(Debug, Clone, Copy, Default)]
struct ReflectionTap {
    active: bool,
    delay_samples: f32,
    gain_l: f32,
    gain_r: f32,
    lp_coef: f32,
    lp_state: f32,
}

/// Real-time, zero-allocation Allen-Berkley shoebox early-reflection generator.
#[derive(Debug, Clone)]
pub struct EarlyReflectionGenerator {
    sample_rate: f32,

    // Pre-allocated input delay ring buffer
    buf: Vec<f32>,
    mask: usize,
    write_idx: usize,

    // Pre-allocated fixed tap array (no heap allocation on geometry changes)
    taps: [ReflectionTap; MAX_EARLY_REFLECTIONS],
    active_taps: usize,

    // Room geometry & acoustics
    room_dims: [f32; 3],
    source_pos: [f32; 3],
    listener_pos: [f32; 3],
    /// [left(-x), right(+x), front(-y), back(+y), floor(-z), ceiling(+z)]
    wall_absorptions: [f32; 6],
    reflection_order: u8,
    hf_damping: f32,
    pre_delay_samples: f32,
    direct_dist_m: f32,

    stereo_width: ParameterSmoother,
    mix: ParameterSmoother,
}

impl Default for EarlyReflectionGenerator {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl EarlyReflectionGenerator {
    /// Create an [`EarlyReflectionGenerator`] with a medium room (`8 x 6 x 3.2 m`, order 2).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1_000.0, 768_000.0);
        // Worst-case 3rd-order diagonal in 60m cube + 150ms pre-delay
        let max_delay_s = (MAX_ROOM_DIM_M * 4.0 * 1.75) / SPEED_OF_SOUND + MAX_PRE_DELAY_MS * 0.001;
        let max_samples = (max_delay_s * sr).ceil() as usize + 16;
        let buf_len = max_samples.next_power_of_two();

        let mut er = Self {
            sample_rate: sr,
            buf: vec![0.0; buf_len],
            mask: buf_len - 1,
            write_idx: 0,
            taps: [ReflectionTap::default(); MAX_EARLY_REFLECTIONS],
            active_taps: 0,
            room_dims: [8.0, 6.0, 3.2],
            source_pos: [3.2, 4.2, 1.5],
            listener_pos: [4.0, 2.0, 1.5],
            wall_absorptions: [0.25; 6],
            reflection_order: 2,
            hf_damping: 0.45,
            pre_delay_samples: 0.0,
            direct_dist_m: 2.34,
            stereo_width: ParameterSmoother::new(sr, 15.0, 1.0),
            mix: ParameterSmoother::new(sr, 10.0, 0.5),
        };
        er.recompute_taps();
        er
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Number of active geometric reflection taps.
    #[inline(always)]
    pub fn active_tap_count(&self) -> usize {
        self.active_taps
    }

    /// Direct-path distance between source and listener in meters.
    #[inline(always)]
    pub fn direct_distance_m(&self) -> f32 {
        self.direct_dist_m
    }

    /// Delay of tap `idx` in milliseconds, or `None` if inactive.
    pub fn tap_delay_ms(&self, idx: usize) -> Option<f32> {
        if idx < self.active_taps && self.taps[idx].active {
            Some(self.taps[idx].delay_samples * 1000.0 / self.sample_rate)
        } else {
            None
        }
    }

    /// Set shoebox room dimensions `(width_x, length_y, height_z)` in meters (`1.5..=60.0`).
    pub fn set_room_dimensions(&mut self, width_x: f32, length_y: f32, height_z: f32) {
        self.room_dims[0] = sanitize(width_x, 8.0, 1.5, MAX_ROOM_DIM_M);
        self.room_dims[1] = sanitize(length_y, 6.0, 1.5, MAX_ROOM_DIM_M);
        self.room_dims[2] = sanitize(height_z, 3.2, 1.5, MAX_ROOM_DIM_M);
        self.clamp_positions();
        self.recompute_taps();
    }

    /// Set 3D source position `(x, y, z)` in meters inside the room.
    pub fn set_source_position(&mut self, x: f32, y: f32, z: f32) {
        self.source_pos[0] = sanitize(x, self.room_dims[0] * 0.4, 0.1, self.room_dims[0] - 0.1);
        self.source_pos[1] = sanitize(y, self.room_dims[1] * 0.7, 0.1, self.room_dims[1] - 0.1);
        self.source_pos[2] = sanitize(z, self.room_dims[2] * 0.5, 0.1, self.room_dims[2] - 0.1);
        self.recompute_taps();
    }

    /// Set 3D listener position `(x, y, z)` in meters inside the room.
    pub fn set_listener_position(&mut self, x: f32, y: f32, z: f32) {
        self.listener_pos[0] = sanitize(x, self.room_dims[0] * 0.5, 0.1, self.room_dims[0] - 0.1);
        self.listener_pos[1] = sanitize(y, self.room_dims[1] * 0.3, 0.1, self.room_dims[1] - 0.1);
        self.listener_pos[2] = sanitize(z, self.room_dims[2] * 0.5, 0.1, self.room_dims[2] - 0.1);
        self.recompute_taps();
    }

    /// Set image-source reflection order (`1..=3`).
    pub fn set_reflection_order(&mut self, order: u8) {
        self.reflection_order = order.clamp(1, 3);
        self.recompute_taps();
    }

    /// Set uniform wall absorption (`0.0` = mirror, `0.98` = heavily damped).
    pub fn set_wall_absorption(&mut self, absorption: f32) {
        let a = sanitize(absorption, 0.25, 0.0, 0.98);
        self.wall_absorptions = [a; 6];
        self.recompute_taps();
    }

    /// Set independent absorption `[left, right, front, back, floor, ceiling]` (`0.0..=0.98`).
    pub fn set_wall_absorptions(&mut self, absorptions: [f32; 6]) {
        for (dst, &src) in self.wall_absorptions.iter_mut().zip(absorptions.iter()) {
            *dst = sanitize(src, 0.25, 0.0, 0.98);
        }
        self.recompute_taps();
    }

    /// Set high-frequency wall absorption damping (`0.0..=1.0`).
    pub fn set_hf_damping(&mut self, damping: f32) {
        self.hf_damping = sanitize(damping, 0.45, 0.0, 1.0);
        self.recompute_taps();
    }

    /// Set M/S stereo width (`0.0` = mono, `1.0` = natural, `2.0` = wide).
    pub fn set_stereo_width(&mut self, width: f32) {
        self.stereo_width.set_target(sanitize(width, 1.0, 0.0, 2.0));
    }

    /// Set early-reflection pre-delay in ms (`0.0..=150.0`).
    pub fn set_pre_delay_ms(&mut self, ms: f32) {
        self.pre_delay_samples = sanitize(ms, 0.0, 0.0, MAX_PRE_DELAY_MS) * 0.001 * self.sample_rate;
        self.recompute_taps();
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 0.5, 0.0, 1.0));
    }

    fn clamp_positions(&mut self) {
        for axis in 0..3 {
            let hi = (self.room_dims[axis] - 0.1).max(0.1);
            self.source_pos[axis] = self.source_pos[axis].clamp(0.1, hi);
            self.listener_pos[axis] = self.listener_pos[axis].clamp(0.1, hi);
        }
    }

    /// Allen-Berkley image-source enumeration without heap allocations.
    fn recompute_taps(&mut self) {
        let [lx, ly, lz] = self.room_dims;
        let [sx, sy, sz] = self.source_pos;
        let [rx, ry, rz] = self.listener_pos;

        self.direct_dist_m = ((sx - rx).powi(2) + (sy - ry).powi(2) + (sz - rz).powi(2))
            .sqrt()
            .max(0.1);

        for t in &mut self.taps {
            t.active = false;
        }
        let mut count = 0usize;
        let ord = self.reflection_order as i32;
        let max_delay = (self.buf.len() - 4) as f32;

        // Enumerate lattice (mx, my, mz) with 1 <= |mx|+|my|+|mz| <= ord
        for mx in -ord..=ord {
            for my in -ord..=ord {
                for mz in -ord..=ord {
                    let bounce_order = mx.abs() + my.abs() + mz.abs();
                    if bounce_order == 0 || bounce_order > ord {
                        continue;
                    }
                    if count >= MAX_EARLY_REFLECTIONS {
                        break;
                    }

                    // Image source coordinates in shoebox
                    let ix = if mx & 1 == 0 {
                        mx as f32 * lx + sx
                    } else {
                        (mx + 1) as f32 * lx - sx
                    };
                    let iy = if my & 1 == 0 {
                        my as f32 * ly + sy
                    } else {
                        (my + 1) as f32 * ly - sy
                    };
                    let iz = if mz & 1 == 0 {
                        mz as f32 * lz + sz
                    } else {
                        (mz + 1) as f32 * lz - sz
                    };

                    let dx = ix - rx;
                    let dy = iy - ry;
                    let dz = iz - rz;
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.1);

                    // Relative delay after direct arrival + pre-delay
                    let rel_delay_s = ((dist - self.direct_dist_m).max(0.0)) / SPEED_OF_SOUND;
                    let delay_samples =
                        (rel_delay_s * self.sample_rate + self.pre_delay_samples).clamp(1.0, max_delay);

                    // Wall reflection attenuation
                    let refl_x = if mx < 0 {
                        1.0 - self.wall_absorptions[0]
                    } else {
                        1.0 - self.wall_absorptions[1]
                    };
                    let refl_y = if my < 0 {
                        1.0 - self.wall_absorptions[2]
                    } else {
                        1.0 - self.wall_absorptions[3]
                    };
                    let refl_z = if mz < 0 {
                        1.0 - self.wall_absorptions[4]
                    } else {
                        1.0 - self.wall_absorptions[5]
                    };
                    let wall_gain = refl_x.powi(mx.abs())
                        * refl_y.powi(my.abs())
                        * refl_z.powi(mz.abs());
                    let dist_gain = (self.direct_dist_m / dist).min(1.0);
                    let amp = wall_gain * dist_gain * 0.35;

                    // Constant-power azimuth pan
                    let az = dx.atan2(dy.abs().max(0.05));
                    let pan_angle =
                        (az / std::f32::consts::PI + 0.5).clamp(0.0, 1.0) * FRAC_PI_2;
                    let (pan_r, pan_l) = pan_angle.sin_cos();

                    // Bounce-scaled HF lowpass coefficient
                    let cutoff = (18_000.0
                        * (-self.hf_damping * 0.65 * bounce_order as f32).exp())
                    .clamp(800.0, 18_000.0);
                    let lp_coef = (-TAU * cutoff / self.sample_rate).exp();

                    self.taps[count] = ReflectionTap {
                        active: true,
                        delay_samples,
                        gain_l: amp * pan_l,
                        gain_r: amp * pan_r,
                        lp_coef,
                        lp_state: self.taps[count].lp_state,
                    };
                    count += 1;
                }
            }
        }
        self.active_taps = count;
    }

    #[inline(always)]
    fn read_hermite(&self, delay_samples: f32) -> f32 {
        let max_d = (self.buf.len() - 4) as f32;
        let d = delay_samples.clamp(1.0, max_d);
        let int_d = d.floor() as usize;
        let frac = d - int_d as f32;
        let len = self.buf.len();
        let i1 = (self.write_idx + len - int_d) & self.mask;
        let i0 = (i1 + 1) & self.mask;
        let i2 = (i1 + len - 1) & self.mask;
        let i3 = (i1 + len - 2) & self.mask;
        HermiteInterpolator::interpolate(
            self.buf[i0],
            self.buf[i1],
            self.buf[i2],
            self.buf[i3],
            frac,
        )
    }

    /// Clear delay buffer and all tap lowpass filter states.
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
        for t in &mut self.taps {
            t.lp_state = 0.0;
        }
    }

    /// Process one mono sample into early-reflection stereo `(left, right)`.
    #[inline(always)]
    pub fn process_mono_to_stereo(&mut self, input: f32) -> (f32, f32) {
        let dry = sanitize_sample(input);
        self.buf[self.write_idx] = dry;

        let mut wet_l = 0.0f32;
        let mut wet_r = 0.0f32;

        for i in 0..self.active_taps {
            let delay = self.taps[i].delay_samples;
            let raw_tap = self.read_hermite(delay);
            let tap = &mut self.taps[i];
            tap.lp_state = flush_denormal(raw_tap + tap.lp_coef * (tap.lp_state - raw_tap));
            wet_l += tap.lp_state * tap.gain_l;
            wet_r += tap.lp_state * tap.gain_r;
        }

        self.write_idx = (self.write_idx + 1) & self.mask;

        // M/S stereo width shaping on early reflections
        let w = self.stereo_width.process_sample();
        let mid = 0.5 * (wet_l + wet_r);
        let side = 0.5 * (wet_l - wet_r) * w;
        let shaped_l = mid + side;
        let shaped_r = mid - side;

        let m = self.mix.process_sample();
        (dry * (1.0 - m) + shaped_l * m, dry * (1.0 - m) + shaped_r * m)
    }

    /// Process a stereo pair `(left, right)` into early-reflection stereo output.
    #[inline(always)]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let dl = sanitize_sample(left);
        let dr = sanitize_sample(right);
        let mono = 0.5 * (dl + dr);
        self.buf[self.write_idx] = mono;

        let mut wet_l = 0.0f32;
        let mut wet_r = 0.0f32;

        for i in 0..self.active_taps {
            let delay = self.taps[i].delay_samples;
            let raw_tap = self.read_hermite(delay);
            let tap = &mut self.taps[i];
            tap.lp_state = flush_denormal(raw_tap + tap.lp_coef * (tap.lp_state - raw_tap));
            wet_l += tap.lp_state * tap.gain_l;
            wet_r += tap.lp_state * tap.gain_r;
        }

        self.write_idx = (self.write_idx + 1) & self.mask;

        let w = self.stereo_width.process_sample();
        let mid = 0.5 * (wet_l + wet_r);
        let side = 0.5 * (wet_l - wet_r) * w;
        let shaped_l = mid + side;
        let shaped_r = mid - side;

        let m = self.mix.process_sample();
        (dl * (1.0 - m) + shaped_l * m, dr * (1.0 - m) + shaped_r * m)
    }

    /// Process stereo buffers in-place.
    pub fn process_stereo_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        for i in 0..n {
            let (ol, or) = self.process_stereo(left[i], right[i]);
            left[i] = ol;
            right[i] = or;
        }
    }
}

impl Processor for EarlyReflectionGenerator {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let (l, r) = self.process_mono_to_stereo(sample);
        0.5 * (l + r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_and_dc_stay_finite() {
        let mut er = EarlyReflectionGenerator::new(48_000.0);
        for _ in 0..2048 {
            let (l, r) = er.process_stereo(0.0, 0.0);
            assert_eq!((l, r), (0.0, 0.0));
        }
        er.reset();
        for _ in 0..2048 {
            let (l, r) = er.process_stereo(0.4, -0.4);
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn impulse_produces_finite_discrete_reflections_without_late_tail() {
        let mut er = EarlyReflectionGenerator::new(48_000.0);
        er.set_mix(1.0);
        er.set_hf_damping(0.0);
        er.set_reflection_order(2);
        assert!(er.active_tap_count() > 0);

        let mut energy = 0.0f32;
        let mut tail_peak = 0.0f32;
        for i in 0..24_000 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, r) = er.process_mono_to_stereo(x);
            if i < 12_000 {
                energy += l * l + r * r;
            } else {
                tail_peak = tail_peak.max(l.abs().max(r.abs()));
            }
        }
        assert!(energy > 1e-3, "early reflections produced no energy");
        assert!(tail_peak < 1e-6, "early reflections should have no late tail: {tail_peak}");
    }

    #[test]
    fn larger_room_has_longer_delays_and_zero_width_is_mono() {
        let mut small = EarlyReflectionGenerator::new(48_000.0);
        small.set_room_dimensions(4.0, 4.0, 2.5);
        let mut large = EarlyReflectionGenerator::new(48_000.0);
        large.set_room_dimensions(20.0, 20.0, 8.0);

        let avg_small: f32 = (0..small.active_tap_count())
            .filter_map(|i| small.tap_delay_ms(i))
            .sum::<f32>()
            / small.active_tap_count() as f32;
        let avg_large: f32 = (0..large.active_tap_count())
            .filter_map(|i| large.tap_delay_ms(i))
            .sum::<f32>()
            / large.active_tap_count() as f32;
        assert!(avg_large > avg_small * 2.0);

        let mut mono_er = EarlyReflectionGenerator::new(48_000.0);
        mono_er.set_mix(1.0);
        mono_er.set_stereo_width(0.0);
        for _ in 0..8192 {
            let _ = mono_er.process_mono_to_stereo(0.0);
        }
        for i in 0..2048 {
            let (l, r) = mono_er.process_mono_to_stereo(if i == 0 { 1.0 } else { 0.0 });
            assert!((l - r).abs() < 1e-6, "width 0 should be mono: {l} vs {r}");
        }
    }

    #[test]
    fn extreme_nan_and_randomized_inputs_stay_finite() {
        let mut er = EarlyReflectionGenerator::new(48_000.0);
        er.set_room_dimensions(f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
        er.set_source_position(f32::NAN, f32::NAN, f32::NAN);
        er.set_listener_position(f32::INFINITY, f32::NEG_INFINITY, 0.0);
        er.set_wall_absorption(f32::NAN);
        er.set_hf_damping(f32::NAN);
        er.set_stereo_width(f32::NAN);
        er.set_pre_delay_ms(f32::NAN);
        er.set_mix(f32::NAN);

        let mut seed = 0x5555_AAAA_1234_9876u64;
        for i in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let s = if i % 83 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            let (l, r) = er.process_stereo(s, -s);
            assert!(l.is_finite() && r.is_finite());
        }
    }
}
