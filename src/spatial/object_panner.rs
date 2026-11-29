//! Object-based 3D spatial panner supporting azimuth, elevation, distance attenuation,
//! air-absorption high-frequency rolloff, LFE send, and apparent source width (spread)
//! across Stereo, 5.1, and 7.1.4 speaker layouts.
//!
//! Computes exact constant-power pairwise VBAP gains on horizontal and height speaker
//! rings, blends spread energy while strictly preserving unit total power across full-range
//! channels (`sum(g_k^2) == 1.0`), and smooths every channel gain via [`ParameterSmoother`].

use crate::synthesis::utils::ParameterSmoother;
use std::f32::consts::{FRAC_PI_2, TAU};

/// Maximum output channels (`Atmos714` = 12 channels).
pub const MAX_LAYOUT_CHANNELS: usize = 12;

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
fn wrap_angle_deg(deg: f32) -> f32 {
    let mut a = deg % 360.0;
    if a > 180.0 {
        a -= 360.0;
    } else if a <= -180.0 {
        a += 360.0;
    }
    a
}

/// Target speaker layout for [`ObjectSpatialPanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpeakerLayout {
    /// 2 channels: `[L(+30°), R(-30°)]`.
    #[default]
    Stereo,
    /// 6 channels: `[L(+30°), R(-30°), C(0°), LFE, Ls(+110°), Rs(-110°)]`.
    Surround51,
    /// 12 channels: `[L, R, C, LFE, Ls, Rs, Lrs, Rrs, Ltf, Rtf, Ltr, Rtr]`.
    Atmos714,
}

impl SpeakerLayout {
    /// Number of channels in this layout (`2`, `6`, or `12`).
    #[inline(always)]
    pub const fn channel_count(self) -> usize {
        match self {
            SpeakerLayout::Stereo => 2,
            SpeakerLayout::Surround51 => 6,
            SpeakerLayout::Atmos714 => 12,
        }
    }
}

/// Real-time, zero-allocation 3D object spatial panner.
#[derive(Debug, Clone)]
pub struct ObjectSpatialPanner {
    sample_rate: f32,
    layout: SpeakerLayout,

    azimuth_deg: f32,
    elevation_deg: f32,
    distance: f32,
    spread: f32,
    lfe_send: f32,
    reference_distance: f32,
    rolloff_factor: f32,
    air_absorption: f32,

    channel_gains: [ParameterSmoother; MAX_LAYOUT_CHANNELS],
    distance_gain: ParameterSmoother,
    air_lp_state: f32,
    air_lp_coef: f32,
}

impl Default for ObjectSpatialPanner {
    fn default() -> Self {
        Self::new(48_000.0, SpeakerLayout::Stereo)
    }
}

impl ObjectSpatialPanner {
    /// Create a new [`ObjectSpatialPanner`] for `layout` at `sample_rate` Hz.
    pub fn new(sample_rate: f32, layout: SpeakerLayout) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let mut panner = Self {
            sample_rate: sr,
            layout,
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            distance: 1.0,
            spread: 0.0,
            lfe_send: 0.0,
            reference_distance: 1.0,
            rolloff_factor: 1.0,
            air_absorption: 0.3,
            channel_gains: [ParameterSmoother::new(sr, 5.0, 0.0); MAX_LAYOUT_CHANNELS],
            distance_gain: ParameterSmoother::new(sr, 5.0, 1.0),
            air_lp_state: 0.0,
            air_lp_coef: 0.0,
        };
        panner.recompute_targets();
        panner.snap_parameters();
        panner
    }

    /// Configured speaker layout.
    #[inline(always)]
    pub fn layout(&self) -> SpeakerLayout {
        self.layout
    }

    /// Active channel count (`2`, `6`, or `12`).
    #[inline(always)]
    pub fn channel_count(&self) -> usize {
        self.layout.channel_count()
    }

    /// Set azimuth in degrees (`0°` = front, `+90°` = left, `-90°` = right, `±180°` = rear).
    pub fn set_azimuth_deg(&mut self, azimuth_deg: f32) {
        self.azimuth_deg = wrap_angle_deg(sanitize(azimuth_deg, 0.0, -3600.0, 3600.0));
        self.recompute_targets();
    }

    /// Set elevation in degrees (`-90.0..=90.0`, where `0°` = horizon, `+90°` = zenith).
    pub fn set_elevation_deg(&mut self, elevation_deg: f32) {
        self.elevation_deg = sanitize(elevation_deg, 0.0, -90.0, 90.0);
        self.recompute_targets();
    }

    /// Set distance from listener (`0.1..=100.0` meters).
    pub fn set_distance(&mut self, distance: f32) {
        self.distance = sanitize(distance, 1.0, 0.1, 100.0);
        self.recompute_targets();
    }

    /// Set apparent source width / spread (`0.0..=1.0`, `0` = point source, `1` = diffuse/omnidirectional).
    pub fn set_spread(&mut self, spread: f32) {
        self.spread = sanitize(spread, 0.0, 0.0, 1.0);
        self.recompute_targets();
    }

    /// Set LFE send level (`0.0..=1.0`) for `Surround51` and `Atmos714`.
    pub fn set_lfe_send(&mut self, lfe: f32) {
        self.lfe_send = sanitize(lfe, 0.0, 0.0, 1.0);
        self.recompute_targets();
    }

    /// Set inverse-distance reference distance (`0.1..=20.0` m).
    pub fn set_reference_distance(&mut self, ref_dist: f32) {
        self.reference_distance = sanitize(ref_dist, 1.0, 0.1, 20.0);
        self.recompute_targets();
    }

    /// Set distance rolloff factor (`0.0..=4.0`).
    pub fn set_rolloff_factor(&mut self, rolloff: f32) {
        self.rolloff_factor = sanitize(rolloff, 1.0, 0.0, 4.0);
        self.recompute_targets();
    }

    /// Set air-absorption high-frequency damping strength (`0.0..=1.0`).
    pub fn set_air_absorption(&mut self, amount: f32) {
        self.air_absorption = sanitize(amount, 0.3, 0.0, 1.0);
        self.recompute_targets();
    }

    /// Snap all smoothed gains immediately to their targets (useful on initialization or hard cuts).
    pub fn snap_parameters(&mut self) {
        for s in &mut self.channel_gains {
            let t = s.current_value();
            s.reset(t);
        }
        // Force current = target via process_sample? ParameterSmoother exposes reset(val),
        // so recompute directly into reset:
        let gains = self.compute_gains();
        for (i, &g) in gains.iter().enumerate() {
            self.channel_gains[i].reset(g);
        }
        let d = self.compute_distance_atten();
        self.distance_gain.reset(d);
    }

    /// Reset filter state and snap smoothers.
    pub fn reset(&mut self) {
        self.air_lp_state = 0.0;
        self.snap_parameters();
    }

    fn compute_distance_atten(&self) -> f32 {
        let extra = (self.distance - self.reference_distance).max(0.0);
        self.reference_distance / (self.reference_distance + self.rolloff_factor * extra)
    }

    fn recompute_targets(&mut self) {
        let gains = self.compute_gains();
        for (i, &g) in gains.iter().enumerate() {
            self.channel_gains[i].set_target(g);
        }
        self.distance_gain.set_target(self.compute_distance_atten());

        let extra = (self.distance - self.reference_distance).max(0.0);
        let cutoff = (20_000.0 / (1.0 + self.air_absorption * extra * 0.25))
            .clamp(500.0, (self.sample_rate * 0.45).max(600.0));
        self.air_lp_coef = (-TAU * cutoff / self.sample_rate).exp();
    }

    /// Constant-power 2D pairwise VBAP on a closed ring of speakers sorted/indexed by `(channel_idx, az_deg)`.
    fn vbap_ring(az_deg: f32, ring: &[(usize, f32)], gains: &mut [f32; MAX_LAYOUT_CHANNELS]) {
        // Find surrounding pair in circular azimuth order
        let n = ring.len();
        let mut best_a = 0;
        let mut best_b = 1 % n;
        let mut best_span = 360.0f32;

        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let az_i = ring[i].1;
                let az_j = ring[j].1;
                // Check if az_deg lies in counter-clockwise arc from az_j to az_i
                let span = (az_i - az_j).rem_euclid(360.0);
                let rel = (az_deg - az_j).rem_euclid(360.0);
                if rel <= span + 1e-4 && span < best_span {
                    best_span = span;
                    best_a = j;
                    best_b = i;
                }
            }
        }

        let rel = (az_deg - ring[best_a].1).rem_euclid(360.0);
        let t = if best_span > 1e-4 {
            (rel / best_span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let angle = t * FRAC_PI_2;
        gains[ring[best_a].0] += angle.cos();
        gains[ring[best_b].0] += angle.sin();
    }

    fn compute_gains(&self) -> [f32; MAX_LAYOUT_CHANNELS] {
        let mut g = [0.0f32; MAX_LAYOUT_CHANNELS];

        match self.layout {
            SpeakerLayout::Stereo => {
                // Clamp azimuth to front [-90, 90] for stereo foldback
                let az = self.azimuth_deg.clamp(-90.0, 90.0);
                let t = ((30.0 - az) / 60.0).clamp(0.0, 1.0); // +30 (L) -> 0.0, -30 (R) -> 1.0
                let angle = t * FRAC_PI_2;
                g[0] = angle.cos();
                g[1] = angle.sin();
                Self::apply_spread(&mut g, &[0, 1], self.spread);
            }
            SpeakerLayout::Surround51 => {
                // [L(+30), R(-30), C(0), LFE, Ls(+110), Rs(-110)]
                let ring = [(0, 30.0), (2, 0.0), (1, -30.0), (5, -110.0), (4, 110.0)];
                Self::vbap_ring(self.azimuth_deg, &ring, &mut g);
                Self::apply_spread(&mut g, &[0, 1, 2, 4, 5], self.spread);
                g[3] = self.lfe_send;
            }
            SpeakerLayout::Atmos714 => {
                // Bed: L(0,+30), C(2,0), R(1,-30), Rs(5,-90), Rrs(7,-135), Lrs(6,+135), Ls(4,+90)
                let bed_ring = [
                    (0, 30.0),
                    (2, 0.0),
                    (1, -30.0),
                    (5, -90.0),
                    (7, -135.0),
                    (6, 135.0),
                    (4, 90.0),
                ];
                // Height: Ltf(8,+45), Rtf(9,-45), Rtr(11,-135), Ltr(10,+135)
                let height_ring = [(8, 45.0), (9, -45.0), (11, -135.0), (10, 135.0)];

                let mut bed_g = [0.0f32; MAX_LAYOUT_CHANNELS];
                let mut height_g = [0.0f32; MAX_LAYOUT_CHANNELS];
                Self::vbap_ring(self.azimuth_deg, &bed_ring, &mut bed_g);
                Self::vbap_ring(self.azimuth_deg, &height_ring, &mut height_g);

                let el = self.elevation_deg.max(0.0);
                if el <= 45.0 {
                    let t = (el / 45.0).clamp(0.0, 1.0);
                    let w_bed = (t * FRAC_PI_2).cos();
                    let w_h = (t * FRAC_PI_2).sin();
                    for ch in [0, 1, 2, 4, 5, 6, 7] {
                        g[ch] = bed_g[ch] * w_bed;
                    }
                    for ch in [8, 9, 10, 11] {
                        g[ch] = height_g[ch] * w_h;
                    }
                } else {
                    // Blend from directional height ring at 45° to uniform zenith across all 4 heights at 90°
                    let t = ((el - 45.0) / 45.0).clamp(0.0, 1.0);
                    let w_dir = (t * FRAC_PI_2).cos();
                    let w_zen = (t * FRAC_PI_2).sin() * 0.5; // 4 * 0.5^2 = 1.0
                    for ch in [8, 9, 10, 11] {
                        g[ch] = height_g[ch] * w_dir + w_zen;
                    }
                }

                Self::apply_spread(&mut g, &[0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], self.spread);
                g[3] = self.lfe_send;
            }
        }

        g
    }

    fn apply_spread(
        gains: &mut [f32; MAX_LAYOUT_CHANNELS],
        full_range_indices: &[usize],
        spread: f32,
    ) {
        let n = full_range_indices.len();
        if n == 0 {
            return;
        }
        let uniform = 1.0 / (n as f32).sqrt();
        for &idx in full_range_indices {
            gains[idx] = gains[idx] * (1.0 - spread) + uniform * spread;
        }
        let energy: f32 = full_range_indices.iter().map(|&i| gains[i] * gains[i]).sum();
        if energy > 1e-12 {
            let norm = 1.0 / energy.sqrt();
            for &idx in full_range_indices {
                gains[idx] *= norm;
            }
        }
    }

    /// Process one mono input sample into `output[..channel_count]`. Zero heap allocations.
    #[inline]
    pub fn process_sample(&mut self, input: f32, output: &mut [f32]) {
        let x = sanitize_sample(input);
        self.air_lp_state = flush_denormal(
            x * (1.0 - self.air_lp_coef) + self.air_lp_state * self.air_lp_coef,
        );
        let filtered = if self.air_absorption > 0.0 && self.distance > self.reference_distance {
            self.air_lp_state
        } else {
            x
        };

        let dist = self.distance_gain.process_sample();
        let conditioned = filtered * dist;

        let n = self.channel_count().min(output.len());
        for ch in 0..n {
            output[ch] = conditioned * self.channel_gains[ch].process_sample();
        }
        for ch in n..MAX_LAYOUT_CHANNELS {
            let _ = self.channel_gains[ch].process_sample();
        }
    }

    /// Process one mono input sample and return a fixed `[f32; MAX_LAYOUT_CHANNELS]` frame.
    #[inline]
    pub fn process_frame(&mut self, input: f32) -> [f32; MAX_LAYOUT_CHANNELS] {
        let mut out = [0.0f32; MAX_LAYOUT_CHANNELS];
        let n = self.channel_count();
        self.process_sample(input, &mut out[..n]);
        out
    }

    /// Process a mono block into channel-major output slices.
    pub fn process_block(&mut self, input: &[f32], outputs: &mut [&mut [f32]]) {
        let n_ch = self.channel_count().min(outputs.len());
        for (idx, &sample) in input.iter().enumerate() {
            let frame = self.process_frame(sample);
            for ch in 0..n_ch {
                if idx < outputs[ch].len() {
                    outputs[ch][idx] = frame[ch];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn constant_power_energy_is_conserved_across_all_layouts() {
        for layout in [
            SpeakerLayout::Stereo,
            SpeakerLayout::Surround51,
            SpeakerLayout::Atmos714,
        ] {
            let mut panner = ObjectSpatialPanner::new(48_000.0, layout);
            for az in (-180..=180).step_by(30) {
                for el in [0.0, 22.5, 45.0, 90.0] {
                    for spread in [0.0, 0.5, 1.0] {
                        panner.set_azimuth_deg(az as f32);
                        panner.set_elevation_deg(el);
                        panner.set_spread(spread);
                        panner.snap_parameters();

                        let frame = panner.process_frame(1.0);
                        let n = layout.channel_count();
                        let energy: f32 = (0..n)
                            .filter(|&c| layout == SpeakerLayout::Stereo || c != 3)
                            .map(|c| frame[c] * frame[c])
                            .sum();
                        assert!(
                            (energy - 1.0).abs() < 1e-4,
                            "layout {:?} az={} el={} spread={} energy={}",
                            layout,
                            az,
                            el,
                            spread,
                            energy
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exact_speaker_localization_for_51_and_714() {
        let mut p51 = ObjectSpatialPanner::new(48_000.0, SpeakerLayout::Surround51);
        p51.set_azimuth_deg(0.0);
        p51.snap_parameters();
        let f = p51.process_frame(1.0);
        assert!((f[2] - 1.0).abs() < 1e-4, "center channel should be 1.0, got {}", f[2]);

        let mut p714 = ObjectSpatialPanner::new(48_000.0, SpeakerLayout::Atmos714);
        p714.set_azimuth_deg(45.0);
        p714.set_elevation_deg(45.0);
        p714.snap_parameters();
        let f_top = p714.process_frame(1.0);
        assert!((f_top[8] - 1.0).abs() < 1e-4, "Ltf channel should be 1.0, got {}", f_top[8]);
    }

    #[test]
    fn distance_attenuates_amplitude_and_rolls_off_high_frequencies() {
        let sr = 48_000.0;
        let mut near = ObjectSpatialPanner::new(sr, SpeakerLayout::Stereo);
        near.set_distance(1.0);
        near.snap_parameters();

        let mut far = ObjectSpatialPanner::new(sr, SpeakerLayout::Stereo);
        far.set_distance(15.0);
        far.set_air_absorption(1.0);
        far.snap_parameters();

        let mut near_energy = 0.0f32;
        let mut far_energy = 0.0f32;
        for i in 0..1024 {
            let x = (TAU * 12_000.0 * i as f32 / sr).sin();
            let nf = near.process_frame(x);
            let ff = far.process_frame(x);
            near_energy += nf[0] * nf[0] + nf[1] * nf[1];
            far_energy += ff[0] * ff[0] + ff[1] * ff[1];
        }
        assert!(far_energy < near_energy * 0.05, "expected strong distance + air-absorption attenuation");
    }

    #[test]
    fn silence_and_non_finite_inputs_stay_finite() {
        let mut panner = ObjectSpatialPanner::new(f32::NAN, SpeakerLayout::Atmos714);
        panner.set_azimuth_deg(f32::NAN);
        panner.set_elevation_deg(f32::INFINITY);
        panner.set_distance(f32::NEG_INFINITY);
        panner.set_spread(f32::NAN);
        panner.set_lfe_send(f32::INFINITY);

        let f0 = panner.process_frame(0.0);
        assert!(f0.iter().all(|&v| v == 0.0));

        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0] {
            let f = panner.process_frame(x);
            assert!(f.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut panner = ObjectSpatialPanner::new(48_000.0, SpeakerLayout::Atmos714);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..2_048 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            if i % 256 == 0 {
                panner.set_azimuth_deg(r * 180.0);
                panner.set_elevation_deg(r * 90.0);
            }
            let x = if i % 251 == 7 { f32::NAN } else { r };
            let f = panner.process_frame(x);
            assert!(f.iter().all(|v| v.is_finite()));
        }
    }
}
