//! Structural binaural / HRTF panner based on the Brown & Duda (1998) spherical-head model.
//!
//! Models three primary spatialization cues without external HRTF datasets:
//! 1. **ITD (Interaural Time Difference)**: Woodworth spherical-head path-length delay
//!    via Hermite fractional interpolation.
//! 2. **ILD (Interaural Level Difference)**: Frequency-dependent spherical head-shadowing
//!    first-order bilinear filter per ear.
//! 3. **Pinna & Front/Back cues** (optional): Elevation-dependent high-frequency pinna
//!    notch (`6.5..=11.5 kHz`) and smooth rear-hemisphere high-shelf attenuation.
//!
//! Azimuth is smoothed in `(sin, cos)` vector space so panning across the `±180°` rear
//! boundary is completely click-free.

use crate::synthesis::utils::{HermiteInterpolator, ParameterSmoother};
use std::f32::consts::PI;

const HEAD_RADIUS_M: f32 = 0.0875;
const SPEED_OF_SOUND_MS: f32 = 343.0;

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

#[derive(Debug, Clone, Copy, Default)]
struct HeadShadowFilter {
    x1: f32,
    y1: f32,
}

impl HeadShadowFilter {
    #[inline(always)]
    fn process(&mut self, x: f32, k: f32, alpha: f32) -> f32 {
        let inv_denom = 1.0 / (1.0 + k);
        let b0 = (1.0 + alpha * k) * inv_denom;
        let b1 = (1.0 - alpha * k) * inv_denom;
        let a1 = (1.0 - k) * inv_denom;
        let y = b0 * x + b1 * self.x1 - a1 * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct PinnaSvf {
    ic1eq: f32,
    ic2eq: f32,
}

impl PinnaSvf {
    #[inline(always)]
    fn process_bell(&mut self, v0: f32, freq_hz: f32, q: f32, gain_db: f32, sr: f32) -> f32 {
        let fc = freq_hz.min(sr * 0.45);
        let g = (PI * fc / sr).tan();
        let amp = 10.0f32.powf(gain_db * 0.025);
        let k = 1.0 / (q * amp);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let m1 = k * (amp * amp - 1.0);

        let v3 = v0 - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = flush_denormal(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal(2.0 * v2 - self.ic2eq);
        v0 + m1 * v1
    }

    #[inline(always)]
    fn process_high_shelf(&mut self, v0: f32, freq_hz: f32, q: f32, gain_db: f32, sr: f32) -> f32 {
        if gain_db.abs() < 1e-4 && self.ic1eq == 0.0 && self.ic2eq == 0.0 {
            return v0;
        }
        let fc = freq_hz.min(sr * 0.45);
        let amp = 10.0f32.powf(gain_db * 0.025);
        let g = (PI * fc / sr).tan() * amp.sqrt();
        let k = 1.0 / q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let m0 = amp * amp;
        let m1 = k * (1.0 - amp) * amp;
        let m2 = 1.0 - m0;

        let v3 = v0 - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = flush_denormal(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal(2.0 * v2 - self.ic2eq);
        m0 * v0 + m1 * v1 + m2 * v2
    }

    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }
}

/// Real-time, zero-allocation binaural / HRTF panner.
#[derive(Debug, Clone)]
pub struct BinauralPanner {
    sample_rate: f32,
    delay_buf: Vec<f32>,
    mask: usize,
    write_idx: usize,
    az_sin: ParameterSmoother,
    az_cos: ParameterSmoother,
    elevation_rad: ParameterSmoother,
    distance_m: ParameterSmoother,
    pinna_enabled: bool,
    shadow_k: f32,
    shadow_l: HeadShadowFilter,
    shadow_r: HeadShadowFilter,
    pinna_notch_l: PinnaSvf,
    pinna_notch_r: PinnaSvf,
    rear_shelf_l: PinnaSvf,
    rear_shelf_r: PinnaSvf,
}

impl Default for BinauralPanner {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl BinauralPanner {
    /// Create a new binaural panner centered at `(azimuth = 0°, elevation = 0°, distance = 1.0 m)`.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        // Max Woodworth delay is < 1 ms; allocate >= 8 ms for generous interpolation margin.
        let min_samples = (0.008 * sr).ceil() as usize;
        let cap = min_samples.max(32).next_power_of_two();
        let w0 = SPEED_OF_SOUND_MS / HEAD_RADIUS_M;
        let shadow_k = 1.0 / (w0 / (2.0 * sr)).tan();

        Self {
            sample_rate: sr,
            delay_buf: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            az_sin: ParameterSmoother::new(sr, 15.0, 0.0),
            az_cos: ParameterSmoother::new(sr, 15.0, 1.0),
            elevation_rad: ParameterSmoother::new(sr, 15.0, 0.0),
            distance_m: ParameterSmoother::new(sr, 15.0, 1.0),
            pinna_enabled: true,
            shadow_k,
            shadow_l: HeadShadowFilter::default(),
            shadow_r: HeadShadowFilter::default(),
            pinna_notch_l: PinnaSvf::default(),
            pinna_notch_r: PinnaSvf::default(),
            rear_shelf_l: PinnaSvf::default(),
            rear_shelf_r: PinnaSvf::default(),
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Set horizontal azimuth in degrees (`0°` = front, `+90°` = right, `-90°` = left, `±180°` = rear).
    pub fn set_azimuth_deg(&mut self, deg: f32) {
        let d = sanitize(deg, 0.0, -3600.0, 3600.0);
        let rad = d.to_radians();
        self.az_sin.set_target(rad.sin());
        self.az_cos.set_target(rad.cos());
    }

    /// Set vertical elevation in degrees (`-45.0..=90.0`).
    pub fn set_elevation_deg(&mut self, deg: f32) {
        let clamped = sanitize(deg, 0.0, -45.0, 90.0);
        self.elevation_rad.set_target(clamped.to_radians());
    }

    /// Set source distance in meters (`0.2..=20.0`, unity gain at `1.0 m`).
    pub fn set_distance(&mut self, meters: f32) {
        self.distance_m
            .set_target(sanitize(meters, 1.0, 0.2, 20.0));
    }

    /// Enable or disable pinna elevation notch and rear-hemisphere shelf cues.
    pub fn set_pinna_enabled(&mut self, enabled: bool) {
        self.pinna_enabled = enabled;
    }

    /// Clear delay line and filter states.
    pub fn reset(&mut self) {
        self.delay_buf.fill(0.0);
        self.write_idx = 0;
        self.shadow_l.reset();
        self.shadow_r.reset();
        self.pinna_notch_l.reset();
        self.pinna_notch_r.reset();
        self.rear_shelf_l.reset();
        self.rear_shelf_r.reset();
    }

    #[inline(always)]
    fn read_hermite(&self, delay_samples: f32) -> f32 {
        let max_d = (self.delay_buf.len() - 4) as f32;
        let d = delay_samples.clamp(0.0, max_d);
        let read_pos = (self.write_idx as f32) - d + self.delay_buf.len() as f32;
        let idx1 = read_pos.floor() as usize;
        let frac = read_pos - idx1 as f32;

        let y0 = self.delay_buf[(idx1 + self.delay_buf.len() - 1) & self.mask];
        let y1 = self.delay_buf[idx1 & self.mask];
        let y2 = self.delay_buf[(idx1 + 1) & self.mask];
        let y3 = self.delay_buf[(idx1 + 2) & self.mask];
        HermiteInterpolator::interpolate(y0, y1, y2, y3, frac)
    }

    /// Spatialize one mono input sample into a binaural `(left, right)` pair.
    #[inline]
    pub fn process_mono(&mut self, input: f32) -> (f32, f32) {
        let sx = self.az_sin.process_sample();
        let cx = self.az_cos.process_sample();
        let el = self.elevation_rad.process_sample();
        let dist = self.distance_m.process_sample().max(0.2);

        let norm = (sx * sx + cx * cx).sqrt().max(1e-6);
        let sin_az = sx / norm;
        let cos_az = cx / norm;

        let s = (sin_az * el.cos()).clamp(-1.0, 1.0);
        let theta = s.asin();
        let tau_head = HEAD_RADIUS_M / SPEED_OF_SOUND_MS;

        let (delay_l_sec, delay_r_sec) = if theta >= 0.0 {
            (tau_head * (1.0 + theta), tau_head * (1.0 - s))
        } else {
            (tau_head * (1.0 + s), tau_head * (1.0 - theta))
        };

        self.delay_buf[self.write_idx] = input;
        let raw_l = self.read_hermite(delay_l_sec * self.sample_rate);
        let raw_r = self.read_hermite(delay_r_sec * self.sample_rate);
        self.write_idx = (self.write_idx + 1) & self.mask;

        // Brown-Duda head shadowing ILD
        let alpha_l = 1.05 + 0.95 * (-s);
        let alpha_r = 1.05 + 0.95 * s;
        let mut out_l = self.shadow_l.process(raw_l, self.shadow_k, alpha_l);
        let mut out_r = self.shadow_r.process(raw_r, self.shadow_k, alpha_r);

        if self.pinna_enabled {
            // Elevation pinna notch: -45 deg -> 6.5 kHz, 0 deg -> 8.0 kHz, +90 deg -> 11.5 kHz
            let el_norm = ((el.to_degrees() + 45.0) / 135.0).clamp(0.0, 1.0);
            let notch_hz = 6_500.0 + el_norm * 5_000.0;
            out_l = self
                .pinna_notch_l
                .process_bell(out_l, notch_hz, 3.5, -6.0, self.sample_rate);
            out_r = self
                .pinna_notch_r
                .process_bell(out_r, notch_hz, 3.5, -6.0, self.sample_rate);

            // Rear-hemisphere subtle HF attenuation (-3 dB at 4 kHz when directly behind)
            let rear_db = -3.0 * (-cos_az).max(0.0);
            out_l = self
                .rear_shelf_l
                .process_high_shelf(out_l, 4_000.0, 0.707, rear_db, self.sample_rate);
            out_r = self
                .rear_shelf_r
                .process_high_shelf(out_r, 4_000.0, 0.707, rear_db, self.sample_rate);
        }

        let atten = 1.0 / dist;
        (sanitize_sample(out_l * atten), sanitize_sample(out_r * atten))
    }

    /// Sum a stereo pair to mono and position it in 3D binaural space.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        self.process_mono((sanitize_sample(left) + sanitize_sample(right)) * 0.5)
    }

    /// Process a mono input slice into separate binaural left/right output slices.
    pub fn process_block_mono(&mut self, input: &[f32], out_left: &mut [f32], out_right: &mut [f32]) {
        let len = input.len().min(out_left.len()).min(out_right.len());
        for i in 0..len {
            let (l, r) = self.process_mono(input[i]);
            out_left[i] = l;
            out_right[i] = r;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|s| s * s).sum::<f32>() / buf.len() as f32).sqrt()
    }

    #[test]
    fn silence_stays_silent() {
        let mut panner = BinauralPanner::new(48_000.0);
        for _ in 0..1024 {
            let (l, r) = panner.process_mono(0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn center_panning_produces_identical_channels() {
        let sr = 48_000.0;
        let mut panner = BinauralPanner::new(sr);
        panner.set_azimuth_deg(0.0);
        panner.set_elevation_deg(0.0);
        for i in 0..4096 {
            let x = (TAU * 1_000.0 * i as f32 / sr).sin() * 0.5;
            let (l, r) = panner.process_mono(x);
            assert!((l - r).abs() < 1e-6, "center imbalance: l={l}, r={r}");
        }
    }

    #[test]
    fn hard_right_gives_itd_lead_and_higher_hf_ild_in_right_ear() {
        let sr = 48_000.0;
        let mut panner = BinauralPanner::new(sr);
        panner.set_pinna_enabled(false);
        panner.set_azimuth_deg(90.0);
        for _ in 0..4800 {
            panner.process_mono(0.0);
        }

        // Check ITD on an impulse
        let mut l_imp = Vec::with_capacity(128);
        let mut r_imp = Vec::with_capacity(128);
        for i in 0..128 {
            let (l, r) = panner.process_mono(if i == 0 { 1.0 } else { 0.0 });
            l_imp.push(l);
            r_imp.push(r);
        }
        let r_peak_idx = r_imp
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap()
            .0;
        let l_peak_idx = l_imp
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap()
            .0;
        assert!(
            l_peak_idx > r_peak_idx + 20,
            "expected ~31-sample ITD lead for right ear: r={r_peak_idx}, l={l_peak_idx}"
        );

        // Check ILD at 4 kHz
        let mut l_hf = Vec::with_capacity(4096);
        let mut r_hf = Vec::with_capacity(4096);
        for i in 0..4096 {
            let x = (TAU * 4_000.0 * i as f32 / sr).sin() * 0.5;
            let (l, r) = panner.process_mono(x);
            l_hf.push(l);
            r_hf.push(r);
        }
        assert!(
            rms(&r_hf[1024..]) > rms(&l_hf[1024..]) * 2.0,
            "expected strong HF ILD on right ear: r={}, l={}",
            rms(&r_hf[1024..]),
            rms(&l_hf[1024..])
        );
    }

    #[test]
    fn rear_boundary_wraparound_is_smooth() {
        let sr = 48_000.0;
        let mut panner = BinauralPanner::new(sr);
        panner.set_azimuth_deg(179.0);
        for _ in 0..4800 {
            panner.process_mono(0.3);
        }
        let (prev_l, prev_r) = panner.process_mono(0.3);
        panner.set_azimuth_deg(-179.0);
        let (next_l, next_r) = panner.process_mono(0.3);
        assert!((next_l - prev_l).abs() < 0.02);
        assert!((next_r - prev_r).abs() < 0.02);
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut panner = BinauralPanner::new(48_000.0);
        panner.set_azimuth_deg(f32::NAN);
        panner.set_elevation_deg(f32::INFINITY);
        panner.set_distance(f32::NEG_INFINITY);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            let (l, r) = panner.process_mono(x);
            assert!(l.is_finite() && r.is_finite());
        }

        panner.reset();
        assert_eq!(panner.process_mono(0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut panner = BinauralPanner::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = panner.process_mono(x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
