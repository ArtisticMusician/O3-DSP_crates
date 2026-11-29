//! 2D X/Y bilinear 4-corner wavetable morphing oscillator with band-limited mipmaps
//! and smoothed X/Y trajectory modulation.

use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::{PI, TAU};

const TABLE_LEN: usize = 256;
const TABLE_MASK: usize = TABLE_LEN - 1;
const MIP_LEVELS: usize = 8;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

/// Built-in band-limited corner waveforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CornerWaveform {
    #[default]
    Sine,
    Triangle,
    Sawtooth,
    Square,
    Pulse25,
    Organ,
    Formant,
    Custom,
}

/// Automated 2D X/Y trajectory modulation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrajectoryMode {
    /// Use user-supplied `(x, y)` targets directly.
    #[default]
    Manual,
    /// Continuous Lissajous / circular orbit around `(0.5, 0.5)`.
    Orbit,
    /// Smoothly loop across 4 user-defined `(x, y)` waypoints.
    WaypointLoop,
}

#[derive(Debug, Clone)]
struct CornerMipTable {
    levels: [[f32; TABLE_LEN]; MIP_LEVELS],
}

impl CornerMipTable {
    fn from_waveform(kind: CornerWaveform) -> Self {
        let mut levels = [[0.0f32; TABLE_LEN]; MIP_LEVELS];
        let max_harmonics_per_level = [128usize, 64, 32, 16, 8, 4, 2, 1];

        for (lvl, &max_h) in max_harmonics_per_level.iter().enumerate() {
            let table = &mut levels[lvl];
            for (i, slot) in table.iter_mut().enumerate() {
                let phase = i as f32 / TABLE_LEN as f32;
                let mut sum = 0.0f32;
                match kind {
                    CornerWaveform::Sine => {
                        sum = (TAU * phase).sin();
                    }
                    CornerWaveform::Triangle => {
                        for k in (1..=max_h).step_by(2) {
                            let kf = k as f32;
                            let sign = if ((k - 1) / 2) % 2 == 0 { 1.0 } else { -1.0 };
                            let sigma = lanczos_sigma(k, max_h);
                            sum += sign * (8.0 / (PI * PI)) * (1.0 / (kf * kf)) * sigma * (TAU * kf * phase).sin();
                        }
                    }
                    CornerWaveform::Sawtooth => {
                        for k in 1..=max_h {
                            let kf = k as f32;
                            let sigma = lanczos_sigma(k, max_h);
                            sum += (2.0 / PI) * (1.0 / kf) * sigma * (TAU * kf * phase).sin();
                        }
                    }
                    CornerWaveform::Square => {
                        for k in (1..=max_h).step_by(2) {
                            let kf = k as f32;
                            let sigma = lanczos_sigma(k, max_h);
                            sum += (4.0 / PI) * (1.0 / kf) * sigma * (TAU * kf * phase).sin();
                        }
                    }
                    CornerWaveform::Pulse25 => {
                        for k in 1..=max_h {
                            let kf = k as f32;
                            let sigma = lanczos_sigma(k, max_h);
                            let amp = (2.0 / (PI * kf)) * (PI * 0.25 * kf).sin();
                            sum += amp * sigma * (TAU * kf * phase).cos();
                        }
                    }
                    CornerWaveform::Organ => {
                        let drawbars: [(usize, f32); 6] = [
                            (1, 0.55),
                            (2, 0.45),
                            (3, 0.35),
                            (4, 0.25),
                            (6, 0.18),
                            (8, 0.14),
                        ];
                        for &(h, amp) in &drawbars {
                            if h <= max_h {
                                sum += amp * (TAU * h as f32 * phase).sin();
                            }
                        }
                        sum *= 0.65;
                    }
                    CornerWaveform::Formant => {
                        for k in 1..=max_h.min(24) {
                            let kf = k as f32;
                            let env = (-0.5 * ((kf - 5.0) / 2.2).powi(2)).exp()
                                + 0.6 * (-0.5 * ((kf - 12.0) / 3.0).powi(2)).exp();
                            sum += 0.55 * env * (TAU * kf * phase).sin();
                        }
                    }
                    CornerWaveform::Custom => {
                        sum = (TAU * phase).sin();
                    }
                }
                *slot = sum;
            }
        }
        Self { levels }
    }

    fn from_custom(samples: &[f32]) -> Self {
        let mut base = [0.0f32; TABLE_LEN];
        if !samples.is_empty() {
            for (i, slot) in base.iter_mut().enumerate() {
                let pos = (i as f32 / TABLE_LEN as f32) * samples.len() as f32;
                let idx0 = (pos as usize) % samples.len();
                let idx1 = (idx0 + 1) % samples.len();
                let frac = pos - pos.floor();
                let s0 = if samples[idx0].is_finite() { samples[idx0] } else { 0.0 };
                let s1 = if samples[idx1].is_finite() { samples[idx1] } else { 0.0 };
                *slot = s0 + (s1 - s0) * frac;
            }
        }

        // Compute DFT coefficients once at setup to build exact band-limited mipmaps
        let max_k = TABLE_LEN / 2;
        let mut re = [0.0f32; TABLE_LEN / 2 + 1];
        let mut im = [0.0f32; TABLE_LEN / 2 + 1];
        let inv_n = 2.0 / TABLE_LEN as f32;
        for k in 1..=max_k {
            let mut r = 0.0f32;
            let mut m = 0.0f32;
            for (n, &s) in base.iter().enumerate() {
                let ang = TAU * k as f32 * n as f32 / TABLE_LEN as f32;
                r += s * ang.cos();
                m -= s * ang.sin();
            }
            re[k] = r * inv_n;
            im[k] = m * inv_n;
        }

        let mut levels = [[0.0f32; TABLE_LEN]; MIP_LEVELS];
        let max_harmonics_per_level = [128usize, 64, 32, 16, 8, 4, 2, 1];
        for (lvl, &max_h) in max_harmonics_per_level.iter().enumerate() {
            let table = &mut levels[lvl];
            for (n, slot) in table.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for k in 1..=max_h.min(max_k) {
                    let ang = TAU * k as f32 * n as f32 / TABLE_LEN as f32;
                    let nyq_scale = if k == max_k { 0.5 } else { 1.0 };
                    sum += nyq_scale * (re[k] * ang.cos() - im[k] * ang.sin());
                }
                *slot = sum;
            }
        }
        Self { levels }
    }

    #[inline(always)]
    fn read(&self, phase: f32, mip_float: f32) -> f32 {
        let lvl0 = (mip_float.floor() as usize).min(MIP_LEVELS - 1);
        let lvl1 = (lvl0 + 1).min(MIP_LEVELS - 1);
        let mip_frac = mip_float - lvl0 as f32;

        let pos = phase * TABLE_LEN as f32;
        let i0 = pos as usize;
        let frac = pos - i0 as f32;
        let idx0 = i0 & TABLE_MASK;
        let idx1 = (i0 + 1) & TABLE_MASK;

        let a = self.levels[lvl0][idx0] + (self.levels[lvl0][idx1] - self.levels[lvl0][idx0]) * frac;
        let b = self.levels[lvl1][idx0] + (self.levels[lvl1][idx1] - self.levels[lvl1][idx0]) * frac;
        a + (b - a) * mip_frac
    }
}

#[inline(always)]
fn lanczos_sigma(k: usize, max_h: usize) -> f32 {
    if max_h <= 2 || k >= max_h {
        return 1.0;
    }
    let x = PI * k as f32 / max_h as f32;
    if x.abs() < 1e-6 { 1.0 } else { x.sin() / x }
}

/// 2D X/Y bilinear 4-corner wavetable morphing oscillator.
#[derive(Debug, Clone)]
pub struct VectorMorphOscillator {
    sample_rate: f32,
    corners: [CornerMipTable; 4], // 0=SW(0,0), 1=SE(1,0), 2=NW(0,1), 3=NE(1,1)
    phase: f32,

    freq_smoother: ParameterSmoother,
    x_smoother: ParameterSmoother,
    y_smoother: ParameterSmoother,
    amp_smoother: ParameterSmoother,

    trajectory_mode: TrajectoryMode,
    traj_phase: f32,
    orbit_rate_hz: f32,
    orbit_radius: f32,
    orbit_ratio_y: f32,
    waypoints: [(f32, f32); 4],
    waypoint_rate_hz: f32,
}

impl Default for VectorMorphOscillator {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl VectorMorphOscillator {
    /// Create a new 4-corner vector morphing oscillator (`Sine`, `Triangle`, `Sawtooth`, `Square`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 384_000.0);
        Self {
            sample_rate: sr,
            corners: [
                CornerMipTable::from_waveform(CornerWaveform::Sine),
                CornerMipTable::from_waveform(CornerWaveform::Triangle),
                CornerMipTable::from_waveform(CornerWaveform::Sawtooth),
                CornerMipTable::from_waveform(CornerWaveform::Square),
            ],
            phase: 0.0,
            freq_smoother: ParameterSmoother::new(sr, 5.0, 220.0),
            x_smoother: ParameterSmoother::new(sr, 10.0, 0.5),
            y_smoother: ParameterSmoother::new(sr, 10.0, 0.5),
            amp_smoother: ParameterSmoother::new(sr, 10.0, 1.0),
            trajectory_mode: TrajectoryMode::Manual,
            traj_phase: 0.0,
            orbit_rate_hz: 0.5,
            orbit_radius: 0.45,
            orbit_ratio_y: 1.0,
            waypoints: [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
            waypoint_rate_hz: 0.25,
        }
    }

    /// Set a single corner (`0=SW, 1=SE, 2=NW, 3=NE`) to a built-in waveform.
    pub fn set_corner_waveform(&mut self, corner: usize, waveform: CornerWaveform) {
        if corner < 4 {
            self.corners[corner] = CornerMipTable::from_waveform(waveform);
        }
    }

    /// Set all four corners at once: `(sw, se, nw, ne)`.
    pub fn set_corners(
        &mut self,
        sw: CornerWaveform,
        se: CornerWaveform,
        nw: CornerWaveform,
        ne: CornerWaveform,
    ) {
        self.corners[0] = CornerMipTable::from_waveform(sw);
        self.corners[1] = CornerMipTable::from_waveform(se);
        self.corners[2] = CornerMipTable::from_waveform(nw);
        self.corners[3] = CornerMipTable::from_waveform(ne);
    }

    /// Load a custom single-cycle waveform into corner `0..4` with DFT band-limited mipmaps.
    pub fn set_corner_custom_table(&mut self, corner: usize, samples: &[f32]) {
        if corner < 4 {
            self.corners[corner] = CornerMipTable::from_custom(samples);
        }
    }

    /// Set oscillator frequency in Hz (smoothed).
    pub fn set_frequency(&mut self, freq_hz: f32) {
        self.freq_smoother
            .set_target(sanitize(freq_hz, 220.0, 1.0, self.sample_rate * 0.45));
    }

    /// Instantly set oscillator frequency without smoothing.
    pub fn reset_frequency(&mut self, freq_hz: f32) {
        self.freq_smoother
            .reset(sanitize(freq_hz, 220.0, 1.0, self.sample_rate * 0.45));
    }

    /// Set manual X/Y morph coordinates (`0.0..=1.0`, smoothed).
    pub fn set_xy(&mut self, x: f32, y: f32) {
        self.x_smoother.set_target(sanitize(x, 0.5, 0.0, 1.0));
        self.y_smoother.set_target(sanitize(y, 0.5, 0.0, 1.0));
    }

    /// Instantly set X/Y coordinates without smoothing.
    pub fn reset_xy(&mut self, x: f32, y: f32) {
        self.x_smoother.reset(sanitize(x, 0.5, 0.0, 1.0));
        self.y_smoother.reset(sanitize(y, 0.5, 0.0, 1.0));
    }

    /// Set X morph coordinate (`0.0..=1.0`, smoothed).
    pub fn set_x(&mut self, x: f32) {
        self.x_smoother.set_target(sanitize(x, 0.5, 0.0, 1.0));
    }

    /// Set Y morph coordinate (`0.0..=1.0`, smoothed).
    pub fn set_y(&mut self, y: f32) {
        self.y_smoother.set_target(sanitize(y, 0.5, 0.0, 1.0));
    }

    /// Set output amplitude (`0.0..=2.0`, smoothed).
    pub fn set_amplitude(&mut self, amp: f32) {
        self.amp_smoother.set_target(sanitize(amp, 1.0, 0.0, 2.0));
    }

    /// Select X/Y trajectory modulation mode.
    pub fn set_trajectory_mode(&mut self, mode: TrajectoryMode) {
        self.trajectory_mode = mode;
    }

    /// Configure orbit trajectory (`rate_hz`, `radius`, `ratio_y` Lissajous multiplier).
    pub fn set_orbit(&mut self, rate_hz: f32, radius: f32, ratio_y: f32) {
        self.orbit_rate_hz = sanitize(rate_hz, 0.5, 0.0, 50.0);
        self.orbit_radius = sanitize(radius, 0.45, 0.0, 0.5);
        self.orbit_ratio_y = sanitize(ratio_y, 1.0, 0.1, 8.0);
    }

    /// Configure 4-point waypoint loop trajectory.
    pub fn set_waypoints(&mut self, points: [(f32, f32); 4], rate_hz: f32) {
        for (i, &(px, py)) in points.iter().enumerate() {
            self.waypoints[i] = (sanitize(px, 0.5, 0.0, 1.0), sanitize(py, 0.5, 0.0, 1.0));
        }
        self.waypoint_rate_hz = sanitize(rate_hz, 0.25, 0.0, 50.0);
    }

    /// Current smoothed `(x, y)` coordinates.
    pub fn current_xy(&self) -> (f32, f32) {
        (self.x_smoother.current_value(), self.y_smoother.current_value())
    }

    /// Reset oscillator and trajectory phase.
    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.traj_phase = 0.0;
    }

    /// Compute the next mono sample.
    #[inline(always)]
    pub fn next_sample(&mut self) -> f32 {
        let freq = self.freq_smoother.process_sample();
        let amp = self.amp_smoother.process_sample();

        match self.trajectory_mode {
            TrajectoryMode::Manual => {}
            TrajectoryMode::Orbit => {
                self.traj_phase += self.orbit_rate_hz / self.sample_rate;
                if self.traj_phase >= 1.0 {
                    self.traj_phase -= self.traj_phase.floor();
                }
                let tx = 0.5 + self.orbit_radius * (TAU * self.traj_phase).cos();
                let ty = 0.5 + self.orbit_radius * (TAU * self.traj_phase * self.orbit_ratio_y).sin();
                self.x_smoother.set_target(tx.clamp(0.0, 1.0));
                self.y_smoother.set_target(ty.clamp(0.0, 1.0));
            }
            TrajectoryMode::WaypointLoop => {
                self.traj_phase += self.waypoint_rate_hz / self.sample_rate;
                if self.traj_phase >= 1.0 {
                    self.traj_phase -= self.traj_phase.floor();
                }
                let seg_pos = self.traj_phase * 4.0;
                let idx0 = (seg_pos.floor() as usize) & 3;
                let idx1 = (idx0 + 1) & 3;
                let frac = seg_pos - seg_pos.floor();
                let (x0, y0) = self.waypoints[idx0];
                let (x1, y1) = self.waypoints[idx1];
                self.x_smoother.set_target(x0 + (x1 - x0) * frac);
                self.y_smoother.set_target(y0 + (y1 - y0) * frac);
            }
        }

        let x = self.x_smoother.process_sample().clamp(0.0, 1.0);
        let y = self.y_smoother.process_sample().clamp(0.0, 1.0);

        // Select band-limited mip level from current frequency vs Nyquist
        let max_harm = (self.sample_rate * 0.45 / freq).max(1.0);
        let mip_float = (7.0 - max_harm.log2()).clamp(0.0, (MIP_LEVELS - 1) as f32);

        let sw = self.corners[0].read(self.phase, mip_float);
        let se = self.corners[1].read(self.phase, mip_float);
        let nw = self.corners[2].read(self.phase, mip_float);
        let ne = self.corners[3].read(self.phase, mip_float);

        let bottom = sw + (se - sw) * x;
        let top = nw + (ne - nw) * x;
        let morphed = bottom + (top - bottom) * y;

        self.phase += freq / self.sample_rate;
        if self.phase >= 1.0 {
            self.phase -= self.phase.floor();
        }

        morphed * amp
    }

    /// Fill an output buffer.
    pub fn process_block(&mut self, output: &mut [f32]) {
        for sample in output.iter_mut() {
            *sample = self.next_sample();
        }
    }
}

impl Processor for VectorMorphOscillator {
    #[inline(always)]
    fn process_sample(&mut self, _sample: f32) -> f32 {
        self.next_sample()
    }

    fn process_block(&mut self, buffer: &mut [f32]) {
        self.process_block(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn center_bilinear_morph_equals_four_corner_average() {
        let sr = 48_000.0;
        let mut center = VectorMorphOscillator::new(sr);
        center.reset_frequency(220.0);
        center.reset_xy(0.5, 0.5);

        let mut corners = [
            VectorMorphOscillator::new(sr),
            VectorMorphOscillator::new(sr),
            VectorMorphOscillator::new(sr),
            VectorMorphOscillator::new(sr),
        ];
        let coords = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)];
        for (c, &(x, y)) in corners.iter_mut().zip(&coords) {
            c.reset_frequency(220.0);
            c.reset_xy(x, y);
        }

        for _ in 0..512 {
            let mc = center.next_sample();
            let avg = 0.25 * corners.iter_mut().map(|c| c.next_sample()).sum::<f32>();
            assert!((mc - avg).abs() < 1e-5, "bilinear mismatch: {mc} vs {avg}");
        }
    }

    #[test]
    fn bandlimited_sawtooth_reduces_aliasing_vs_naive() {
        let sr = 48_000.0;
        let f_sig = 4_100.0;
        // 12 * 4100 = 49200 -> folds to 1200 Hz!
        let f_alias = 1_200.0;

        let mut osc = VectorMorphOscillator::new(sr);
        osc.set_corners(
            CornerWaveform::Sawtooth,
            CornerWaveform::Sawtooth,
            CornerWaveform::Sawtooth,
            CornerWaveform::Sawtooth,
        );
        osc.reset_frequency(f_sig);
        osc.reset_xy(0.0, 0.0);

        let n = 4096;
        let (mut re_bl, mut im_bl) = (0.0f32, 0.0f32);
        let (mut re_na, mut im_na) = (0.0f32, 0.0f32);
        let mut naive_phase = 0.0f32;
        for i in 0..n {
            let bl = osc.next_sample();
            let na = 2.0 * naive_phase - 1.0;
            naive_phase = (naive_phase + f_sig / sr).fract();

            let ang = TAU * f_alias * i as f32 / sr;
            re_bl += bl * ang.cos();
            im_bl -= bl * ang.sin();
            re_na += na * ang.cos();
            im_na -= na * ang.sin();
        }
        let mag_bl = (re_bl * re_bl + im_bl * im_bl).sqrt() / n as f32;
        let mag_na = (re_na * re_na + im_na * im_na).sqrt() / n as f32;
        assert!(mag_bl < mag_na * 0.2, "expected band-limited alias reduction: bl={mag_bl}, naive={mag_na}");
    }

    #[test]
    fn orbit_and_waypoint_trajectories_stay_bounded() {
        let mut osc = VectorMorphOscillator::new(48_000.0);
        osc.set_trajectory_mode(TrajectoryMode::Orbit);
        osc.set_orbit(5.0, 0.45, 2.0);
        for _ in 0..4_800 {
            let s = osc.next_sample();
            let (x, y) = osc.current_xy();
            assert!(s.is_finite() && x >= 0.0 && x <= 1.0 && y >= 0.0 && y <= 1.0);
        }

        osc.set_trajectory_mode(TrajectoryMode::WaypointLoop);
        for _ in 0..4_800 {
            let s = osc.next_sample();
            let (x, y) = osc.current_xy();
            assert!(s.is_finite() && x >= 0.0 && x <= 1.0 && y >= 0.0 && y <= 1.0);
        }
    }

    #[test]
    fn silence_extreme_nan_and_randomized_stress_stay_finite() {
        let mut osc = VectorMorphOscillator::new(48_000.0);
        osc.set_frequency(f32::NAN);
        osc.set_xy(f32::INFINITY, f32::NEG_INFINITY);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0);
            if i % 256 == 0 {
                osc.set_frequency(30.0 + r * 4000.0);
                osc.set_xy(r, 1.0 - r);
            }
            let s = osc.next_sample();
            assert!(s.is_finite() && s.abs() < 16.0, "unstable at {i}: {s}");
        }
    }
}
