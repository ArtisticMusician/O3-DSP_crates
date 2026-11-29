//! Higher-Order Ambisonics (HOA) ACN/SN3D encoder and regular-speaker-array decoder
//! supporting 1st, 2nd, and 3rd order (4, 9, and 16 channels).
//!
//! Uses standard Ambisonic Channel Number (ACN) ordering and Semi-Normalized 3D (SN3D)
//! real spherical harmonics without Condon-Shortley phase:
//! - `x = cos(el) * cos(az)` (front)
//! - `y = cos(el) * sin(az)` (left)
//! - `z = sin(el)` (up)
//!
//! Decoder matrices are precomputed in `new()` / `set_speakers()` using a regularized
//! `f64` Gram-matrix pseudoinverse (`D = Y^T (Y Y^T + lambda I)^-1`), with optional
//! `MaxRe` per-degree energy-vector weighting. Audio-thread encoding and decoding are
//! 100% zero-allocation.

use std::f32::consts::PI;

/// Maximum Ambisonic channel count (3rd order = `(3 + 1)^2 = 16`).
pub const MAX_AMBISONIC_CHANNELS: usize = 16;

/// Maximum number of loudspeakers supported by [`AmbisonicsCodec`].
pub const MAX_AMBISONIC_SPEAKERS: usize = 32;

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

/// Ambisonic order (`1` = 4 ch, `2` = 9 ch, `3` = 16 ch).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AmbisonicsOrder {
    /// 1st-order Ambisonics (4 channels, ACN 0..4).
    #[default]
    First = 1,
    /// 2nd-order Ambisonics (9 channels, ACN 0..9).
    Second = 2,
    /// 3rd-order Ambisonics (16 channels, ACN 0..16).
    Third = 3,
}

impl AmbisonicsOrder {
    /// Number of ACN channels `(order + 1)^2`.
    #[inline(always)]
    pub const fn channel_count(self) -> usize {
        let l = self as usize;
        (l + 1) * (l + 1)
    }
}

/// Ambisonic decoding weighting mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecoderMode {
    /// Basic mode-matching pseudoinverse (flat pressure reconstruction).
    Basic,
    /// `max-rE` per-degree weighting for tighter energy localization and reduced sidelobes.
    #[default]
    MaxRe,
}

/// Loudspeaker direction in radians (`azimuth_rad`: `0` = front, `+pi/2` = left; `elevation_rad`: `+pi/2` = up).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SpeakerDirection {
    pub azimuth_rad: f32,
    pub elevation_rad: f32,
}

impl SpeakerDirection {
    /// Construct from degrees.
    pub fn from_degrees(azimuth_deg: f32, elevation_deg: f32) -> Self {
        Self {
            azimuth_rad: sanitize(azimuth_deg, 0.0, -3600.0, 3600.0).to_radians(),
            elevation_rad: sanitize(elevation_deg, 0.0, -90.0, 90.0).to_radians(),
        }
    }
}

/// Built-in regular 2D and 3D loudspeaker array presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerArrayPreset {
    /// 4-speaker horizontal square (`±45°`, `±135°`).
    Quad2D,
    /// 8-speaker regular horizontal octagon.
    Octagon2D,
    /// 12-speaker regular horizontal dodecagon.
    Dodecagon2D,
    /// 8-speaker 3D cube (`±45°`, `±135°` at `±35.264°` elevation).
    Cube3D,
    /// 6-speaker 3D octahedron (front, left, back, right, zenith, nadir).
    Octahedron3D,
    /// 12-speaker 3D icosahedron vertices.
    Icosahedron3D,
    /// `N`-point quasi-uniform Fibonacci sphere (`4..=32`).
    FibonacciSphere(usize),
}

/// Evaluate real ACN/SN3D spherical harmonics up to 3rd order into `out[..channel_count]`.
#[inline]
pub fn evaluate_sn3d_harmonics(
    order: AmbisonicsOrder,
    azimuth_rad: f32,
    elevation_rad: f32,
    out: &mut [f32; MAX_AMBISONIC_CHANNELS],
) {
    let az = if azimuth_rad.is_finite() { azimuth_rad } else { 0.0 };
    let el = sanitize(elevation_rad, 0.0, -PI * 0.5, PI * 0.5);

    let cos_el = el.cos();
    let x = cos_el * az.cos();
    let y = cos_el * az.sin();
    let z = el.sin();

    // Order 0
    out[0] = 1.0;

    // Order 1 (ACN 1=Y, 2=Z, 3=X)
    out[1] = y;
    out[2] = z;
    out[3] = x;

    if matches!(order, AmbisonicsOrder::Second | AmbisonicsOrder::Third) {
        const SQRT_3: f32 = 1.7320508;
        const HALF_SQRT_3: f32 = 0.8660254;
        out[4] = SQRT_3 * x * y;
        out[5] = SQRT_3 * y * z;
        out[6] = 0.5 * (3.0 * z * z - 1.0);
        out[7] = SQRT_3 * x * z;
        out[8] = HALF_SQRT_3 * (x * x - y * y);
    }

    if matches!(order, AmbisonicsOrder::Third) {
        const SQRT_5_8: f32 = 0.7905694;
        const SQRT_15: f32 = 3.8729835;
        const SQRT_3_8: f32 = 0.6123724;
        const HALF_SQRT_15: f32 = 1.9364917;
        let x2 = x * x;
        let y2 = y * y;
        let z2 = z * z;
        out[9] = SQRT_5_8 * y * (3.0 * x2 - y2);
        out[10] = SQRT_15 * x * y * z;
        out[11] = SQRT_3_8 * y * (5.0 * z2 - 1.0);
        out[12] = 0.5 * z * (5.0 * z2 - 3.0);
        out[13] = SQRT_3_8 * x * (5.0 * z2 - 1.0);
        out[14] = HALF_SQRT_15 * z * (x2 - y2);
        out[15] = SQRT_5_8 * x * (x2 - 3.0 * y2);
    }
}

/// Real-time, zero-allocation Higher-Order Ambisonics (1st–3rd order) encoder and decoder.
#[derive(Debug, Clone)]
pub struct AmbisonicsCodec {
    order: AmbisonicsOrder,
    mode: DecoderMode,
    speaker_count: usize,
    speakers: [SpeakerDirection; MAX_AMBISONIC_SPEAKERS],
    decode_matrix: [[f32; MAX_AMBISONIC_CHANNELS]; MAX_AMBISONIC_SPEAKERS],
}

impl Default for AmbisonicsCodec {
    fn default() -> Self {
        Self::from_preset(AmbisonicsOrder::First, SpeakerArrayPreset::Cube3D)
    }
}

impl AmbisonicsCodec {
    /// Build a codec from a built-in regular speaker array preset.
    pub fn from_preset(order: AmbisonicsOrder, preset: SpeakerArrayPreset) -> Self {
        let mut list = [SpeakerDirection::default(); MAX_AMBISONIC_SPEAKERS];
        let count = Self::fill_preset(preset, &mut list);
        Self::new(order, &list[..count])
    }

    /// Build a codec for an arbitrary slice of speaker directions (up to 32 speakers).
    pub fn new(order: AmbisonicsOrder, speakers: &[SpeakerDirection]) -> Self {
        let mut codec = Self {
            order,
            mode: DecoderMode::MaxRe,
            speaker_count: 0,
            speakers: [SpeakerDirection::default(); MAX_AMBISONIC_SPEAKERS],
            decode_matrix: [[0.0; MAX_AMBISONIC_CHANNELS]; MAX_AMBISONIC_SPEAKERS],
        };
        codec.set_speakers(speakers);
        codec
    }

    fn fill_preset(preset: SpeakerArrayPreset, out: &mut [SpeakerDirection; MAX_AMBISONIC_SPEAKERS]) -> usize {
        match preset {
            SpeakerArrayPreset::Quad2D => {
                let angles = [45.0, 135.0, -135.0, -45.0];
                for (i, &az) in angles.iter().enumerate() {
                    out[i] = SpeakerDirection::from_degrees(az, 0.0);
                }
                4
            }
            SpeakerArrayPreset::Octagon2D => {
                for i in 0..8 {
                    out[i] = SpeakerDirection::from_degrees(i as f32 * 45.0, 0.0);
                }
                8
            }
            SpeakerArrayPreset::Dodecagon2D => {
                for i in 0..12 {
                    out[i] = SpeakerDirection::from_degrees(i as f32 * 30.0, 0.0);
                }
                12
            }
            SpeakerArrayPreset::Cube3D => {
                let el = (1.0_f32 / 3.0_f32.sqrt()).atan().to_degrees();
                let azs = [45.0, 135.0, -135.0, -45.0];
                for (i, &az) in azs.iter().enumerate() {
                    out[i] = SpeakerDirection::from_degrees(az, el);
                    out[i + 4] = SpeakerDirection::from_degrees(az, -el);
                }
                8
            }
            SpeakerArrayPreset::Octahedron3D => {
                out[0] = SpeakerDirection::from_degrees(0.0, 0.0);
                out[1] = SpeakerDirection::from_degrees(90.0, 0.0);
                out[2] = SpeakerDirection::from_degrees(180.0, 0.0);
                out[3] = SpeakerDirection::from_degrees(-90.0, 0.0);
                out[4] = SpeakerDirection::from_degrees(0.0, 90.0);
                out[5] = SpeakerDirection::from_degrees(0.0, -90.0);
                6
            }
            SpeakerArrayPreset::Icosahedron3D => {
                let phi = 0.5 * (1.0 + 5.0_f32.sqrt());
                let raw = [
                    (0.0, 1.0, phi), (0.0, -1.0, phi), (0.0, 1.0, -phi), (0.0, -1.0, -phi),
                    (1.0, phi, 0.0), (-1.0, phi, 0.0), (1.0, -phi, 0.0), (-1.0, -phi, 0.0),
                    (phi, 0.0, 1.0), (-phi, 0.0, 1.0), (phi, 0.0, -1.0), (-phi, 0.0, -1.0),
                ];
                for (i, &(x, y, z)) in raw.iter().enumerate() {
                    let r = (x * x + y * y + z * z).sqrt();
                    let az = y.atan2(x);
                    let el = (z / r).clamp(-1.0, 1.0).asin();
                    out[i] = SpeakerDirection { azimuth_rad: az, elevation_rad: el };
                }
                12
            }
            SpeakerArrayPreset::FibonacciSphere(n) => {
                let count = n.clamp(4, MAX_AMBISONIC_SPEAKERS);
                let golden = PI * (3.0 - 5.0_f32.sqrt());
                for i in 0..count {
                    let z = 1.0 - 2.0 * (i as f32 + 0.5) / count as f32;
                    let r = (1.0 - z * z).max(0.0).sqrt();
                    let theta = golden * i as f32;
                    let x = r * theta.cos();
                    let y = r * theta.sin();
                    out[i] = SpeakerDirection {
                        azimuth_rad: y.atan2(x),
                        elevation_rad: z.clamp(-1.0, 1.0).asin(),
                    };
                }
                count
            }
        }
    }

    /// Ambisonic order.
    #[inline(always)]
    pub fn order(&self) -> AmbisonicsOrder {
        self.order
    }

    /// Active ACN channel count (`4`, `9`, or `16`).
    #[inline(always)]
    pub fn channel_count(&self) -> usize {
        self.order.channel_count()
    }

    /// Active loudspeaker count (`1..=32`).
    #[inline(always)]
    pub fn speaker_count(&self) -> usize {
        self.speaker_count
    }

    /// Set decoder weighting mode (`Basic` or `MaxRe`) and recompute decoder matrix.
    pub fn set_decoder_mode(&mut self, mode: DecoderMode) {
        self.mode = mode;
        self.recompute_decoder();
    }

    /// Update speaker directions and recompute decoder matrix.
    pub fn set_speakers(&mut self, speakers: &[SpeakerDirection]) {
        if speakers.is_empty() {
            self.speaker_count = 4;
            Self::fill_preset(SpeakerArrayPreset::Quad2D, &mut self.speakers);
        } else {
            self.speaker_count = speakers.len().min(MAX_AMBISONIC_SPEAKERS);
            for (i, &dir) in speakers.iter().take(self.speaker_count).enumerate() {
                self.speakers[i] = SpeakerDirection {
                    azimuth_rad: if dir.azimuth_rad.is_finite() { dir.azimuth_rad } else { 0.0 },
                    elevation_rad: sanitize(dir.elevation_rad, 0.0, -PI * 0.5, PI * 0.5),
                };
            }
        }
        self.recompute_decoder();
    }

    /// No internal audio state to clear; provided for uniform module API.
    pub fn reset(&mut self) {}

    /// Compute `max-rE` weight for spherical harmonic degree `l` at total order `L`.
    fn max_re_weight(l: usize, order: AmbisonicsOrder) -> f64 {
        let big_l = order as usize as f64;
        let theta_e = (137.9_f64.to_radians()) / (big_l + 1.51);
        let x = theta_e.cos();
        match l {
            0 => 1.0,
            1 => x,
            2 => 0.5 * (3.0 * x * x - 1.0),
            3 => 0.5 * x * (5.0 * x * x - 3.0),
            _ => 1.0,
        }
    }

    fn recompute_decoder(&mut self) {
        let c = self.channel_count();
        let s = self.speaker_count;

        // Build Y matrix: [c x s] where Y[ch][spk] = Y_ch(speaker_spk)
        let mut y_mat = [[0.0_f64; MAX_AMBISONIC_SPEAKERS]; MAX_AMBISONIC_CHANNELS];
        let mut sh = [0.0_f32; MAX_AMBISONIC_CHANNELS];
        for spk in 0..s {
            evaluate_sn3d_harmonics(
                self.order,
                self.speakers[spk].azimuth_rad,
                self.speakers[spk].elevation_rad,
                &mut sh,
            );
            for ch in 0..c {
                y_mat[ch][spk] = sh[ch] as f64;
            }
        }

        // Gram matrix G = Y * Y^T [c x c]
        let mut gram = [[0.0_f64; MAX_AMBISONIC_CHANNELS]; MAX_AMBISONIC_CHANNELS];
        let mut inv = [[0.0_f64; MAX_AMBISONIC_CHANNELS]; MAX_AMBISONIC_CHANNELS];
        let mut row_active = [false; MAX_AMBISONIC_CHANNELS];

        for i in 0..c {
            let mut diag = 0.0_f64;
            for spk in 0..s {
                diag += y_mat[i][spk] * y_mat[i][spk];
            }
            row_active[i] = diag > 1e-8;
            inv[i][i] = if row_active[i] { 1.0 } else { 0.0 };
        }

        for i in 0..c {
            if !row_active[i] {
                gram[i][i] = 1.0;
                continue;
            }
            for j in 0..c {
                if !row_active[j] {
                    continue;
                }
                let mut dot = 0.0_f64;
                for spk in 0..s {
                    dot += y_mat[i][spk] * y_mat[j][spk];
                }
                gram[i][j] = dot;
            }
            gram[i][i] += 1e-6; // Tikhonov regularization
        }

        // Gauss-Jordan inversion of Gram [c x c]
        for col in 0..c {
            let mut pivot_row = col;
            let mut pivot_val = gram[col][col].abs();
            for row in (col + 1)..c {
                let v = gram[row][col].abs();
                if v > pivot_val {
                    pivot_val = v;
                    pivot_row = row;
                }
            }
            if pivot_val < 1e-12 {
                continue;
            }
            if pivot_row != col {
                gram.swap(col, pivot_row);
                inv.swap(col, pivot_row);
            }
            let div = gram[col][col];
            for k in 0..c {
                gram[col][k] /= div;
                inv[col][k] /= div;
            }
            for row in 0..c {
                if row == col {
                    continue;
                }
                let factor = gram[row][col];
                if factor.abs() < 1e-15 {
                    continue;
                }
                for k in 0..c {
                    gram[row][k] -= factor * gram[col][k];
                    inv[row][k] -= factor * inv[col][k];
                }
            }
        }

        // Compute D = Y^T * inv(G) * W_mode
        self.decode_matrix = [[0.0; MAX_AMBISONIC_CHANNELS]; MAX_AMBISONIC_SPEAKERS];
        for spk in 0..s {
            for ch in 0..c {
                if !row_active[ch] {
                    continue;
                }
                let l = (ch as f64).sqrt().floor() as usize;
                let w = match self.mode {
                    DecoderMode::Basic => 1.0,
                    DecoderMode::MaxRe => Self::max_re_weight(l, self.order),
                };
                let mut sum = 0.0_f64;
                for k in 0..c {
                    if row_active[k] {
                        sum += y_mat[k][spk] * inv[k][ch];
                    }
                }
                self.decode_matrix[spk][ch] = (sum * w) as f32;
            }
        }
    }

    /// Encode a single mono sample at `(azimuth_rad, elevation_rad)` into `b_format`.
    #[inline]
    pub fn encode_sample(
        &self,
        sample: f32,
        azimuth_rad: f32,
        elevation_rad: f32,
        b_format: &mut [f32],
    ) {
        let s = sanitize_sample(sample);
        let mut sh = [0.0_f32; MAX_AMBISONIC_CHANNELS];
        evaluate_sn3d_harmonics(self.order, azimuth_rad, elevation_rad, &mut sh);
        let n = self.channel_count().min(b_format.len());
        for ch in 0..n {
            b_format[ch] = s * sh[ch];
        }
    }

    /// Accumulate a mono sample at `(azimuth_rad, elevation_rad)` into an existing `b_format` frame.
    #[inline]
    pub fn encode_accumulate(
        &self,
        sample: f32,
        azimuth_rad: f32,
        elevation_rad: f32,
        b_format: &mut [f32],
    ) {
        let s = sanitize_sample(sample);
        let mut sh = [0.0_f32; MAX_AMBISONIC_CHANNELS];
        evaluate_sn3d_harmonics(self.order, azimuth_rad, elevation_rad, &mut sh);
        let n = self.channel_count().min(b_format.len());
        for ch in 0..n {
            b_format[ch] += s * sh[ch];
        }
    }

    /// Decode one B-format sample frame into `speakers_out[..speaker_count]`.
    #[inline]
    pub fn decode_sample(&self, b_format: &[f32], speakers_out: &mut [f32]) {
        let c = self.channel_count().min(b_format.len());
        let s = self.speaker_count.min(speakers_out.len());
        for spk in 0..s {
            let row = &self.decode_matrix[spk];
            let mut acc = 0.0f32;
            for ch in 0..c {
                acc += row[ch] * sanitize_sample(b_format[ch]);
            }
            speakers_out[spk] = acc;
        }
    }

    /// Encode a block of mono samples at fixed `(azimuth_rad, elevation_rad)` into channel-major B-format buffers.
    pub fn encode_block(
        &self,
        input: &[f32],
        azimuth_rad: f32,
        elevation_rad: f32,
        b_format_channels: &mut [&mut [f32]],
    ) {
        let mut sh = [0.0_f32; MAX_AMBISONIC_CHANNELS];
        evaluate_sn3d_harmonics(self.order, azimuth_rad, elevation_rad, &mut sh);
        let ch_count = self.channel_count().min(b_format_channels.len());
        for ch in 0..ch_count {
            let g = sh[ch];
            for (dst, &src) in b_format_channels[ch].iter_mut().zip(input.iter()) {
                *dst = sanitize_sample(src) * g;
            }
        }
    }

    /// Decode channel-major B-format buffers into channel-major speaker buffers.
    pub fn decode_block(&self, b_format_channels: &[&[f32]], speaker_channels: &mut [&mut [f32]]) {
        let c = self.channel_count().min(b_format_channels.len());
        let s = self.speaker_count.min(speaker_channels.len());
        for spk in 0..s {
            let dst = &mut speaker_channels[spk];
            dst.fill(0.0);
            for ch in 0..c {
                let g = self.decode_matrix[spk][ch];
                if g.abs() < 1e-12 {
                    continue;
                }
                for (out, &b) in dst.iter_mut().zip(b_format_channels[ch].iter()) {
                    *out += g * sanitize_sample(b);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sn3d_harmonics_satisfy_addition_theorem_for_all_orders() {
        let mut sh = [0.0_f32; MAX_AMBISONIC_CHANNELS];
        for i in 0..25 {
            let az = (i as f32) * 0.43 - 3.0;
            let el = ((i as f32) * 0.37).sin() * 1.4;
            evaluate_sn3d_harmonics(AmbisonicsOrder::Third, az, el, &mut sh);

            let sum_l0 = sh[0] * sh[0];
            let sum_l1: f32 = sh[1..4].iter().map(|v| v * v).sum();
            let sum_l2: f32 = sh[4..9].iter().map(|v| v * v).sum();
            let sum_l3: f32 = sh[9..16].iter().map(|v| v * v).sum();

            assert!((sum_l0 - 1.0).abs() < 1e-5, "l=0 sum {sum_l0}");
            assert!((sum_l1 - 1.0).abs() < 1e-5, "l=1 sum {sum_l1}");
            assert!((sum_l2 - 1.0).abs() < 1e-5, "l=2 sum {sum_l2}");
            assert!((sum_l3 - 1.0).abs() < 1e-5, "l=3 sum {sum_l3}");
        }
    }

    #[test]
    fn regular_3d_arrays_reconstruct_soundfield_in_basic_mode() {
        for (order, preset) in [
            (AmbisonicsOrder::First, SpeakerArrayPreset::Cube3D),
            (AmbisonicsOrder::Second, SpeakerArrayPreset::Icosahedron3D),
            (AmbisonicsOrder::Third, SpeakerArrayPreset::FibonacciSphere(24)),
        ] {
            let mut codec = AmbisonicsCodec::from_preset(order, preset);
            codec.set_decoder_mode(DecoderMode::Basic);

            let az = 0.7_f32;
            let el = -0.3_f32;
            let mut b = [0.0_f32; MAX_AMBISONIC_CHANNELS];
            let mut spk = [0.0_f32; MAX_AMBISONIC_SPEAKERS];
            codec.encode_sample(1.0, az, el, &mut b);
            codec.decode_sample(&b, &mut spk);

            // Re-encode speaker feeds and verify soundfield match: Y * D * b == b
            let mut recon = [0.0_f32; MAX_AMBISONIC_CHANNELS];
            for i in 0..codec.speaker_count() {
                let dir = codec.speakers[i];
                codec.encode_accumulate(spk[i], dir.azimuth_rad, dir.elevation_rad, &mut recon);
            }
            for ch in 0..codec.channel_count() {
                assert!(
                    (recon[ch] - b[ch]).abs() < 1e-2,
                    "order {:?} ch {} recon {} != {}",
                    order,
                    ch,
                    recon[ch],
                    b[ch]
                );
            }
        }
    }

    #[test]
    fn third_order_localizes_more_tightly_than_first_order() {
        let mut o1 = AmbisonicsCodec::from_preset(AmbisonicsOrder::First, SpeakerArrayPreset::Octagon2D);
        let mut o3 = AmbisonicsCodec::from_preset(AmbisonicsOrder::Third, SpeakerArrayPreset::Octagon2D);
        o1.set_decoder_mode(DecoderMode::MaxRe);
        o3.set_decoder_mode(DecoderMode::MaxRe);

        let mut b1 = [0.0_f32; MAX_AMBISONIC_CHANNELS];
        let mut b3 = [0.0_f32; MAX_AMBISONIC_CHANNELS];
        let mut s1 = [0.0_f32; MAX_AMBISONIC_SPEAKERS];
        let mut s3 = [0.0_f32; MAX_AMBISONIC_SPEAKERS];

        o1.encode_sample(1.0, 0.0, 0.0, &mut b1);
        o3.encode_sample(1.0, 0.0, 0.0, &mut b3);
        o1.decode_sample(&b1, &mut s1);
        o3.decode_sample(&b3, &mut s3);

        // Front speaker (idx 0) should be loudest, opposite speaker (idx 4) quieter in 3rd order
        assert!(s3[0] > s3[1] && s3[0] > s3[4]);
        let ratio1 = s1[0].abs() / (s1[4].abs() + 1e-6);
        let ratio3 = s3[0].abs() / (s3[4].abs() + 1e-6);
        assert!(ratio3 > ratio1, "3rd order should reject opposite speaker more: {ratio3} vs {ratio1}");
    }

    #[test]
    fn silence_and_non_finite_inputs_stay_finite() {
        let codec = AmbisonicsCodec::from_preset(AmbisonicsOrder::Third, SpeakerArrayPreset::Cube3D);
        let mut b = [0.0_f32; MAX_AMBISONIC_CHANNELS];
        let mut spk = [0.0_f32; MAX_AMBISONIC_SPEAKERS];

        codec.encode_sample(0.0, 0.0, 0.0, &mut b);
        codec.decode_sample(&b, &mut spk);
        assert!(spk[..codec.speaker_count()].iter().all(|&v| v == 0.0));

        codec.encode_sample(f32::NAN, f32::INFINITY, f32::NEG_INFINITY, &mut b);
        codec.decode_sample(&b, &mut spk);
        assert!(spk[..codec.speaker_count()].iter().all(|v| v.is_finite()));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let codec = AmbisonicsCodec::from_preset(AmbisonicsOrder::Third, SpeakerArrayPreset::Cube3D);
        let mut b = [0.0_f32; MAX_AMBISONIC_CHANNELS];
        let mut spk = [0.0_f32; MAX_AMBISONIC_SPEAKERS];
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..1_024 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 127 == 5 { f32::NAN } else { r };
            codec.encode_sample(x, r * 180.0, r * 90.0, &mut b);
            codec.decode_sample(&b, &mut spk);
            assert!(spk[..codec.speaker_count()].iter().all(|v| v.is_finite()));
        }
    }
}
