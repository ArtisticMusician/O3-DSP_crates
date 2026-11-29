//! Dual-stage room simulator separating configurable geometric early reflections
//! from an 8-channel Walsh-Hadamard FDN late reverberation tail with independent
//! pre-delay, damping, and wet routing.
//!
//! - **Early reflections stage:** Shoebox image-source model (6 first-order + 6 second-order
//!   taps) derived from room dimensions, source position, listener position, and wall
//!   absorption, fed through an independent early pre-delay and 1-pole damping filter.
//! - **Late reverberation stage:** 8-channel unitary Walsh-Hadamard FDN with mutually prime
//!   delay lines, per-line RT60 feedback, 1-pole high-frequency damping, gentle sinusoidal
//!   delay modulation via [`HermiteInterpolator`], and an independent late pre-delay.
//! - **Independent routing:** `early_to_late_feed` crossfades the FDN input between direct
//!   pre-delayed audio and the early reflection stage, with smoothed `dry_level`,
//!   `early_level`, and `late_level` outputs.

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother, Processor};
use std::f32::consts::TAU;

/// Number of geometric early-reflection taps computed from the shoebox model.
pub const NUM_EARLY_TAPS: usize = 12;

const FDN_CHANNELS: usize = 8;
const SPEED_OF_SOUND: f32 = 343.0;
const MAX_PRE_DELAY_MS: f32 = 250.0;
const BASE_PRIME_DELAYS_48K: [usize; FDN_CHANNELS] = [1499, 1787, 2111, 2473, 2861, 3259, 3697, 4153];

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
struct EarlyTap {
    delay_samples: usize,
    gain_l: f32,
    gain_r: f32,
}

/// Real-time, zero-allocation dual-stage geometric early-reflection + FDN late room simulator.
#[derive(Debug, Clone)]
pub struct RoomSimulator {
    sample_rate: f32,

    // Pre-delay stereo ring buffers
    pre_delay_l: Vec<f32>,
    pre_delay_r: Vec<f32>,
    pre_delay_mask: usize,
    pre_delay_write: usize,
    early_pre_delay_samples: usize,
    late_pre_delay_samples: usize,

    // Early reflection stereo delay buffers + taps
    early_buf_l: Vec<f32>,
    early_buf_r: Vec<f32>,
    early_mask: usize,
    early_write: usize,
    early_taps: [EarlyTap; NUM_EARLY_TAPS],
    early_lp_l: f32,
    early_lp_r: f32,
    early_damp_coef: f32,

    // Room geometry
    room_dims: [f32; 3],
    source_pos: [f32; 3],
    listener_pos: [f32; 3],
    wall_absorption: f32,

    // 8-channel FDN late tail
    fdn_bufs: [Vec<f32>; FDN_CHANNELS],
    fdn_masks: [usize; FDN_CHANNELS],
    fdn_writes: [usize; FDN_CHANNELS],
    fdn_delays: [f32; FDN_CHANNELS],
    fdn_gains: [f32; FDN_CHANNELS],
    fdn_lp: [f32; FDN_CHANNELS],
    late_damp_coef: f32,
    rt60_seconds: f32,
    room_size: f32,
    mod_phase: f32,
    mod_depth_samples: f32,

    // Routing & output levels
    early_to_late_feed: f32,
    dry_target: f32,
    early_target: f32,
    late_target: f32,
    dry_level: ParameterSmoother,
    early_level: ParameterSmoother,
    late_level: ParameterSmoother,
}

impl Default for RoomSimulator {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl RoomSimulator {
    /// Create a new [`RoomSimulator`] at `sample_rate` Hz with all buffers pre-allocated.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let pre_cap = (((MAX_PRE_DELAY_MS * 0.001 * sr).ceil() as usize) + 64).next_power_of_two();
        let early_cap = (((0.5 * sr).ceil() as usize) + 64).next_power_of_two();
        let scale = sr / 48_000.0;

        let fdn_bufs: [Vec<f32>; FDN_CHANNELS] = std::array::from_fn(|i| {
            // Allocate enough for max room_size = 2.0
            let max_len = ((BASE_PRIME_DELAYS_48K[i] as f32 * scale * 2.2).ceil() as usize + 64)
                .next_power_of_two();
            vec![0.0; max_len]
        });
        let fdn_masks: [usize; FDN_CHANNELS] = std::array::from_fn(|i| fdn_bufs[i].len() - 1);

        let mut sim = Self {
            sample_rate: sr,
            pre_delay_l: vec![0.0; pre_cap],
            pre_delay_r: vec![0.0; pre_cap],
            pre_delay_mask: pre_cap - 1,
            pre_delay_write: 0,
            early_pre_delay_samples: 0,
            late_pre_delay_samples: (0.020 * sr).round() as usize,
            early_buf_l: vec![0.0; early_cap],
            early_buf_r: vec![0.0; early_cap],
            early_mask: early_cap - 1,
            early_write: 0,
            early_taps: [EarlyTap::default(); NUM_EARLY_TAPS],
            early_lp_l: 0.0,
            early_lp_r: 0.0,
            early_damp_coef: 0.2,
            room_dims: [10.0, 12.0, 4.0],
            source_pos: [5.0, 8.0, 1.7],
            listener_pos: [5.0, 3.5, 1.7],
            wall_absorption: 0.25,
            fdn_bufs,
            fdn_masks,
            fdn_writes: [0; FDN_CHANNELS],
            fdn_delays: [1000.0; FDN_CHANNELS],
            fdn_gains: [0.8; FDN_CHANNELS],
            fdn_lp: [0.0; FDN_CHANNELS],
            late_damp_coef: 0.3,
            rt60_seconds: 1.8,
            room_size: 1.0,
            mod_phase: 0.0,
            mod_depth_samples: 3.0,
            early_to_late_feed: 0.5,
            dry_target: 0.7,
            early_target: 0.4,
            late_target: 0.35,
            dry_level: ParameterSmoother::new(sr, 5.0, 0.7),
            early_level: ParameterSmoother::new(sr, 5.0, 0.4),
            late_level: ParameterSmoother::new(sr, 5.0, 0.35),
        };
        sim.set_early_damping_hz(8_000.0);
        sim.set_late_damping_hz(5_000.0);
        sim.recompute_early_taps();
        sim.recompute_fdn_params();
        sim
    }

    /// Set independent early-reflection pre-delay in ms (`0.0..=250.0`).
    pub fn set_early_pre_delay_ms(&mut self, ms: f32) {
        let clamped = sanitize(ms, 0.0, 0.0, MAX_PRE_DELAY_MS);
        let max_s = self.pre_delay_l.len().saturating_sub(2);
        self.early_pre_delay_samples = ((clamped * 0.001 * self.sample_rate).round() as usize).min(max_s);
    }

    /// Set independent late-tail pre-delay in ms (`0.0..=250.0`).
    pub fn set_late_pre_delay_ms(&mut self, ms: f32) {
        let clamped = sanitize(ms, 20.0, 0.0, MAX_PRE_DELAY_MS);
        let max_s = self.pre_delay_l.len().saturating_sub(2);
        self.late_pre_delay_samples = ((clamped * 0.001 * self.sample_rate).round() as usize).min(max_s);
    }

    /// Configure shoebox room dimensions `(width, depth, height)` in meters (`3.0..=50.0`).
    pub fn set_room_dimensions(&mut self, width_m: f32, depth_m: f32, height_m: f32) {
        self.room_dims = [
            sanitize(width_m, 10.0, 3.0, 50.0),
            sanitize(depth_m, 12.0, 3.0, 50.0),
            sanitize(height_m, 4.0, 2.2, 30.0),
        ];
        self.recompute_early_taps();
    }

    /// Configure sound source position `(x, y, z)` in meters inside the room.
    pub fn set_source_position(&mut self, x_m: f32, y_m: f32, z_m: f32) {
        self.source_pos = [
            sanitize(x_m, 5.0, 0.2, self.room_dims[0] - 0.2),
            sanitize(y_m, 8.0, 0.2, self.room_dims[1] - 0.2),
            sanitize(z_m, 1.7, 0.2, self.room_dims[2] - 0.2),
        ];
        self.recompute_early_taps();
    }

    /// Configure listener position `(x, y, z)` in meters inside the room.
    pub fn set_listener_position(&mut self, x_m: f32, y_m: f32, z_m: f32) {
        self.listener_pos = [
            sanitize(x_m, 5.0, 0.2, self.room_dims[0] - 0.2),
            sanitize(y_m, 3.5, 0.2, self.room_dims[1] - 0.2),
            sanitize(z_m, 1.7, 0.2, self.room_dims[2] - 0.2),
        ];
        self.recompute_early_taps();
    }

    /// Set wall absorption coefficient (`0.05..=0.95`) for geometric early reflections.
    pub fn set_wall_absorption(&mut self, absorption: f32) {
        self.wall_absorption = sanitize(absorption, 0.25, 0.05, 0.95);
        self.recompute_early_taps();
    }

    /// Set early-reflection lowpass damping cutoff in Hz (`500.0..=20000.0`).
    pub fn set_early_damping_hz(&mut self, cutoff_hz: f32) {
        let fc = sanitize(cutoff_hz, 8000.0, 500.0, (self.sample_rate * 0.45).max(600.0));
        self.early_damp_coef = (-TAU * fc / self.sample_rate).exp();
    }

    /// Set late-tail lowpass damping cutoff in Hz (`500.0..=20000.0`).
    pub fn set_late_damping_hz(&mut self, cutoff_hz: f32) {
        let fc = sanitize(cutoff_hz, 5000.0, 500.0, (self.sample_rate * 0.45).max(600.0));
        self.late_damp_coef = (-TAU * fc / self.sample_rate).exp();
    }

    /// Set late-tail RT60 decay time in seconds (`0.1..=20.0`).
    pub fn set_rt60_seconds(&mut self, rt60: f32) {
        self.rt60_seconds = sanitize(rt60, 1.8, 0.1, 20.0);
        self.recompute_fdn_params();
    }

    /// Set late-tail FDN room size multiplier (`0.4..=2.0`).
    pub fn set_room_size(&mut self, size: f32) {
        self.room_size = sanitize(size, 1.0, 0.4, 2.0);
        self.recompute_fdn_params();
    }

    /// Set fraction of early reflections routed into the late FDN (`0.0..=1.0`, `0` = parallel, `1` = series).
    pub fn set_early_to_late_feed(&mut self, feed: f32) {
        self.early_to_late_feed = sanitize(feed, 0.5, 0.0, 1.0);
    }

    /// Set dry output level (`0.0..=2.0`).
    pub fn set_dry_level(&mut self, level: f32) {
        self.dry_target = sanitize(level, 0.7, 0.0, 2.0);
        self.dry_level.set_target(self.dry_target);
    }

    /// Set early reflections output level (`0.0..=2.0`).
    pub fn set_early_level(&mut self, level: f32) {
        self.early_target = sanitize(level, 0.4, 0.0, 2.0);
        self.early_level.set_target(self.early_target);
    }

    /// Set late reverberation tail output level (`0.0..=2.0`).
    pub fn set_late_level(&mut self, level: f32) {
        self.late_target = sanitize(level, 0.35, 0.0, 2.0);
        self.late_level.set_target(self.late_target);
    }

    /// Clear all delay lines and filter states, snapping output levels to their targets.
    pub fn reset(&mut self) {
        self.pre_delay_l.fill(0.0);
        self.pre_delay_r.fill(0.0);
        self.pre_delay_write = 0;
        self.early_buf_l.fill(0.0);
        self.early_buf_r.fill(0.0);
        self.early_write = 0;
        self.early_lp_l = 0.0;
        self.early_lp_r = 0.0;
        for buf in &mut self.fdn_bufs {
            buf.fill(0.0);
        }
        self.fdn_writes = [0; FDN_CHANNELS];
        self.fdn_lp = [0.0; FDN_CHANNELS];
        self.mod_phase = 0.0;

        self.dry_level.reset(self.dry_target);
        self.early_level.reset(self.early_target);
        self.late_level.reset(self.late_target);
    }

    fn recompute_early_taps(&mut self) {
        let [w, d, h] = self.room_dims;
        let [sx, sy, sz] = self.source_pos;
        let [lx, ly, lz] = self.listener_pos;
        let refl = (1.0 - self.wall_absorption).sqrt();

        let dx_direct = sx - lx;
        let dy_direct = sy - ly;
        let dz_direct = sz - lz;
        let direct_dist = (dx_direct * dx_direct + dy_direct * dy_direct + dz_direct * dz_direct)
            .sqrt()
            .max(0.25);

        // 6 first-order + 6 second-order image sources
        let images: [([f32; 3], i32); NUM_EARLY_TAPS] = [
            ([-sx, sy, sz], 1),
            ([2.0 * w - sx, sy, sz], 1),
            ([sx, -sy, sz], 1),
            ([sx, 2.0 * d - sy, sz], 1),
            ([sx, sy, -sz], 1),
            ([sx, sy, 2.0 * h - sz], 1),
            ([-sx, -sy, sz], 2),
            ([2.0 * w - sx, -sy, sz], 2),
            ([-sx, 2.0 * d - sy, sz], 2),
            ([2.0 * w - sx, 2.0 * d - sy, sz], 2),
            ([-sx, sy, 2.0 * h - sz], 2),
            ([2.0 * w - sx, sy, 2.0 * h - sz], 2),
        ];

        let max_early_idx = self.early_buf_l.len().saturating_sub(2);
        let norm = 1.0 / (NUM_EARLY_TAPS as f32).sqrt();

        for (i, (img, order)) in images.iter().enumerate() {
            let vx = img[0] - lx;
            let vy = img[1] - ly;
            let vz = img[2] - lz;
            let dist = (vx * vx + vy * vy + vz * vz).sqrt().max(direct_dist);
            let delta_dist = (dist - direct_dist).max(0.0);
            let delay_s = ((delta_dist / SPEED_OF_SOUND) * self.sample_rate).round() as usize;

            let amp = refl.powi(*order) * (direct_dist / dist) * norm;
            let pan = (vx / dist).clamp(-1.0, 1.0); // -1 = left, +1 = right
            let gl = ((1.0 - pan) * 0.5).sqrt();
            let gr = ((1.0 + pan) * 0.5).sqrt();

            self.early_taps[i] = EarlyTap {
                delay_samples: delay_s.clamp(1, max_early_idx),
                gain_l: amp * gl,
                gain_r: amp * gr,
            };
        }
    }

    fn recompute_fdn_params(&mut self) {
        let sr_scale = self.sample_rate / 48_000.0;
        for i in 0..FDN_CHANNELS {
            let max_d = (self.fdn_bufs[i].len() as f32) - 8.0;
            let d = (BASE_PRIME_DELAYS_48K[i] as f32 * sr_scale * self.room_size).clamp(16.0, max_d);
            self.fdn_delays[i] = d;
            // RT60 gain: 10^(-3 * delay / (rt60 * sr))
            let g = 10.0_f32.powf((-3.0 * d) / (self.rt60_seconds * self.sample_rate));
            self.fdn_gains[i] = g.min(0.9995);
        }
    }

    #[inline(always)]
    fn hadamard8(x: &mut [f32; FDN_CHANNELS]) {
        const INV_SQRT_8: f32 = 0.35355338;
        // Stage 1 (stride 1)
        for i in (0..8).step_by(2) {
            let a = x[i];
            let b = x[i + 1];
            x[i] = a + b;
            x[i + 1] = a - b;
        }
        // Stage 2 (stride 2)
        for i in [0, 1, 4, 5] {
            let a = x[i];
            let b = x[i + 2];
            x[i] = a + b;
            x[i + 2] = a - b;
        }
        // Stage 3 (stride 4)
        for i in 0..4 {
            let a = x[i];
            let b = x[i + 4];
            x[i] = (a + b) * INV_SQRT_8;
            x[i + 4] = (a - b) * INV_SQRT_8;
        }
    }

    /// Process a stereo frame `(left, right)`, returning `(out_left, out_right)`. Zero heap allocations.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let dry_l = sanitize_sample(left);
        let dry_r = sanitize_sample(right);

        // 1. Pre-delay write + independent early/late reads
        self.pre_delay_l[self.pre_delay_write] = dry_l;
        self.pre_delay_r[self.pre_delay_write] = dry_r;

        let e_idx = self.pre_delay_write.wrapping_sub(self.early_pre_delay_samples) & self.pre_delay_mask;
        let l_idx = self.pre_delay_write.wrapping_sub(self.late_pre_delay_samples) & self.pre_delay_mask;
        let pre_early_l = self.pre_delay_l[e_idx];
        let pre_early_r = self.pre_delay_r[e_idx];
        let pre_late_l = self.pre_delay_l[l_idx];
        let pre_late_r = self.pre_delay_r[l_idx];

        self.pre_delay_write = (self.pre_delay_write + 1) & self.pre_delay_mask;

        // 2. Geometric early reflections
        self.early_buf_l[self.early_write] = pre_early_l;
        self.early_buf_r[self.early_write] = pre_early_r;

        let mut early_sum_l = 0.0f32;
        let mut early_sum_r = 0.0f32;
        for tap in &self.early_taps {
            let idx = self.early_write.wrapping_sub(tap.delay_samples) & self.early_mask;
            early_sum_l += self.early_buf_l[idx] * tap.gain_l;
            early_sum_r += self.early_buf_r[idx] * tap.gain_r;
        }
        self.early_write = (self.early_write + 1) & self.early_mask;

        self.early_lp_l = flush_denormal(
            early_sum_l * (1.0 - self.early_damp_coef) + self.early_lp_l * self.early_damp_coef,
        );
        self.early_lp_r = flush_denormal(
            early_sum_r * (1.0 - self.early_damp_coef) + self.early_lp_r * self.early_damp_coef,
        );
        let early_l = self.early_lp_l;
        let early_r = self.early_lp_r;

        // 3. FDN late tail
        let feed_l = pre_late_l * (1.0 - self.early_to_late_feed) + early_l * self.early_to_late_feed;
        let feed_r = pre_late_r * (1.0 - self.early_to_late_feed) + early_r * self.early_to_late_feed;

        self.mod_phase += 0.65 / self.sample_rate;
        if self.mod_phase >= 1.0 {
            self.mod_phase -= 1.0;
        }

        let mut fdn_out = [0.0f32; FDN_CHANNELS];
        for ch in 0..FDN_CHANNELS {
            let mask = self.fdn_masks[ch];
            let len = mask + 1;
            let lfo = (TAU * self.mod_phase + ch as f32 * (TAU / FDN_CHANNELS as f32)).sin();
            let delay = (self.fdn_delays[ch] + self.mod_depth_samples * lfo).max(4.0);
            let read_pos = (self.fdn_writes[ch] as f32 + len as f32 - delay) % len as f32;
            let i1 = read_pos.floor() as usize & mask;
            let frac = read_pos - read_pos.floor();
            let i0 = i1.wrapping_sub(1) & mask;
            let i2 = (i1 + 1) & mask;
            let i3 = (i1 + 2) & mask;

            let raw = HermiteInterpolator::interpolate(
                self.fdn_bufs[ch][i0],
                self.fdn_bufs[ch][i1],
                self.fdn_bufs[ch][i2],
                self.fdn_bufs[ch][i3],
                frac,
            );
            self.fdn_lp[ch] = flush_denormal(
                raw * (1.0 - self.late_damp_coef) + self.fdn_lp[ch] * self.late_damp_coef,
            );
            fdn_out[ch] = self.fdn_lp[ch] * self.fdn_gains[ch];
        }

        let late_l = (fdn_out[0] + fdn_out[2] + fdn_out[4] + fdn_out[6]) * 0.5;
        let late_r = (fdn_out[1] + fdn_out[3] + fdn_out[5] + fdn_out[7]) * 0.5;

        Self::hadamard8(&mut fdn_out);
        for ch in 0..FDN_CHANNELS {
            let inj = if ch % 2 == 0 { feed_l } else { feed_r } * 0.35;
            let w = self.fdn_writes[ch];
            self.fdn_bufs[ch][w] = flush_denormal(fdn_out[ch] + inj);
            self.fdn_writes[ch] = (w + 1) & self.fdn_masks[ch];
        }

        let g_dry = self.dry_level.process_sample();
        let g_early = self.early_level.process_sample();
        let g_late = self.late_level.process_sample();

        (
            dry_l * g_dry + early_l * g_early + late_l * g_late,
            dry_r * g_dry + early_r * g_early + late_r * g_late,
        )
    }

    /// Process stereo slices in place.
    pub fn process_stereo_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}

impl Processor for RoomSimulator {
    #[inline]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let (l, r) = self.process_stereo(sample, sample);
        0.5 * (l + r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_produces_silence() {
        let mut room = RoomSimulator::new(48_000.0);
        for _ in 0..2048 {
            let (l, r) = room.process_stereo(0.0, 0.0);
            assert_eq!((l, r), (0.0, 0.0));
        }
    }

    #[test]
    fn late_pre_delay_delays_tail_onset() {
        let sr = 48_000.0;
        let mut room = RoomSimulator::new(sr);
        room.set_dry_level(0.0);
        room.set_early_level(0.0);
        room.set_late_level(1.0);
        room.set_early_to_late_feed(0.0);
        room.set_late_pre_delay_ms(50.0); // 2400 samples + min FDN line (~1499)
        room.reset();

        let mut first_nonzero = None;
        for i in 0..8000 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, r) = room.process_stereo(x, x);
            if first_nonzero.is_none() && (l.abs() > 1e-5 || r.abs() > 1e-5) {
                first_nonzero = Some(i);
            }
        }
        let onset = first_nonzero.expect("late tail never arrived");
        assert!(onset >= 2400, "late tail arrived before 50 ms pre-delay: {onset}");
    }

    #[test]
    fn room_dimensions_change_early_reflection_arrival_times() {
        let mut small = RoomSimulator::new(48_000.0);
        small.set_room_dimensions(4.0, 5.0, 3.0);
        small.set_source_position(2.0, 3.0, 1.5);
        small.set_listener_position(2.0, 2.0, 1.5);

        let mut large = RoomSimulator::new(48_000.0);
        large.set_room_dimensions(30.0, 30.0, 10.0);
        large.set_source_position(15.0, 16.0, 5.0);
        large.set_listener_position(15.0, 15.0, 5.0);

        assert!(
            large.early_taps[0].delay_samples > small.early_taps[0].delay_samples * 3,
            "larger room should have much longer early reflection delays"
        );
    }

    #[test]
    fn late_damping_attenuates_high_frequencies_faster_than_low_frequencies() {
        let sr = 48_000.0;
        let mut room = RoomSimulator::new(sr);
        room.set_dry_level(0.0);
        room.set_early_level(0.0);
        room.set_late_level(1.0);
        room.set_late_damping_hz(1000.0);
        room.set_rt60_seconds(2.0);
        room.reset();

        let run_tone = |r: &mut RoomSimulator, freq: f32| -> f32 {
            r.reset();
            for i in 0..4800 {
                let x = (TAU * freq * i as f32 / sr).sin() * 0.5;
                r.process_stereo(x, x);
            }
            let mut tail_e = 0.0f32;
            for _ in 0..9600 {
                let (l, r_ch) = r.process_stereo(0.0, 0.0);
                tail_e += l * l + r_ch * r_ch;
            }
            tail_e
        };

        let low_e = run_tone(&mut room, 200.0);
        let high_e = run_tone(&mut room, 8000.0);
        assert!(low_e > high_e * 2.0, "expected low freq tail ({low_e}) > high freq tail ({high_e})");
    }

    #[test]
    fn long_rt60_and_non_finite_inputs_stay_bounded() {
        let mut room = RoomSimulator::new(f32::NAN);
        room.set_rt60_seconds(20.0);
        room.set_room_size(f32::INFINITY);
        room.set_wall_absorption(f32::NAN);
        room.set_early_pre_delay_ms(f32::NAN);
        room.set_late_pre_delay_ms(f32::INFINITY);

        for x in [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0] {
            let (l, r) = room.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }
        for _ in 0..8000 {
            let (l, r) = room.process_stereo(0.0, 0.0);
            assert!(l.is_finite() && r.is_finite() && l.abs() < 10.0 && r.abs() < 10.0);
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut room = RoomSimulator::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = room.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
