//! Explicit mid/side encode and decode.
//!
//! The mid signal is the mono sum and the side signal is the stereo difference:
//!
//! ```text
//! mid  = (left + right) * 0.5
//! side = (left - right) * 0.5
//! left  = mid + side
//! right = mid - side
//! ```
//!
//! The half scaling keeps the transform unity-gain, so encoding and decoding without touching
//! either component is bit-exact apart from floating-point rounding. A signal that is identical in
//! both channels produces `side = 0`; an anti-phase pair produces `mid = 0`.

/// One mid/side frame.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MidSideFrame {
    /// Mono sum of the stereo pair.
    pub mid: f32,
    /// Stereo difference of the stereo pair.
    pub side: f32,
}

impl MidSideFrame {
    /// Build a frame from an explicit mid and side value.
    #[inline(always)]
    pub const fn new(mid: f32, side: f32) -> Self {
        Self { mid, side }
    }

    /// Decode the frame back to a left/right pair.
    #[inline(always)]
    pub fn decode(self) -> (f32, f32) {
        let m = if self.mid.is_finite() { self.mid } else { 0.0 };
        let s = if self.side.is_finite() { self.side } else { 0.0 };
        let l = m + s;
        let r = m - s;
        (if l.is_finite() { l } else { 0.0 }, if r.is_finite() { r } else { 0.0 })
    }
}

/// Stateless mid/side matrix.
///
/// The codec holds no state, so it is `Copy` and can be embedded anywhere. Its methods are all
/// `#[inline]` and allocation-free.
#[derive(Debug, Clone, Copy, Default)]
pub struct MidSideCodec;

impl MidSideCodec {
    /// Create a codec.
    #[inline(always)]
    pub const fn new() -> Self {
        Self
    }

    /// Encode a stereo pair to mid/side.
    #[inline(always)]
    pub fn encode(&self, left: f32, right: f32) -> MidSideFrame {
        let l = if left.is_finite() { left } else { 0.0 };
        let r = if right.is_finite() { right } else { 0.0 };
        let m = (l + r) * 0.5;
        let s = (l - r) * 0.5;
        MidSideFrame {
            mid: if m.is_finite() { m } else { 0.0 },
            side: if s.is_finite() { s } else { 0.0 },
        }
    }

    /// Decode a mid/side frame to a stereo pair.
    #[inline(always)]
    pub fn decode(&self, frame: MidSideFrame) -> (f32, f32) {
        frame.decode()
    }

    /// Extract only the mid signal.
    #[inline(always)]
    pub fn mid(&self, left: f32, right: f32) -> f32 {
        (left + right) * 0.5
    }

    /// Extract only the side signal.
    #[inline(always)]
    pub fn side(&self, left: f32, right: f32) -> f32 {
        (left - right) * 0.5
    }

    /// Encode a whole stereo block into separate mid and side buffers.
    ///
    /// All three slices are processed for their common length.
    pub fn encode_block(&self, left: &[f32], right: &[f32], mid: &mut [f32], side: &mut [f32]) {
        let frames = left.len().min(right.len()).min(mid.len()).min(side.len());
        for index in 0..frames {
            mid[index] = (left[index] + right[index]) * 0.5;
            side[index] = (left[index] - right[index]) * 0.5;
        }
    }

    /// Decode separate mid and side buffers back into left and right.
    ///
    /// All four slices are processed for their common length.
    pub fn decode_block(&self, mid: &[f32], side: &[f32], left: &mut [f32], right: &mut [f32]) {
        let frames = mid.len().min(side.len()).min(left.len()).min(right.len());
        for index in 0..frames {
            left[index] = mid[index] + side[index];
            right[index] = mid[index] - side[index];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(index: usize) -> f32 {
        ((index as u32).wrapping_mul(2_654_435_761) as f32 * 1e-9).fract() * 2.0 - 1.0
    }

    #[test]
    fn known_values_encode_and_decode() {
        let codec = MidSideCodec::new();
        let frame = codec.encode(0.75, 0.25);
        assert!((frame.mid - 0.5).abs() < 1e-6);
        assert!((frame.side - 0.25).abs() < 1e-6);
        let (left, right) = codec.decode(frame);
        assert!((left - 0.75).abs() < 1e-6);
        assert!((right - 0.25).abs() < 1e-6);
    }

    #[test]
    fn a_mono_pair_has_no_side() {
        let codec = MidSideCodec::new();
        for index in 0..1_024 {
            let value = signal(index);
            let frame = codec.encode(value, value);
            assert!((frame.mid - value).abs() < 1e-6);
            assert_eq!(frame.side, 0.0);
        }
    }

    #[test]
    fn an_anti_phase_pair_has_no_mid() {
        let codec = MidSideCodec::new();
        for index in 0..1_024 {
            let value = signal(index);
            let frame = codec.encode(value, -value);
            assert_eq!(frame.mid, 0.0);
            assert!((frame.side - value).abs() < 1e-6);
        }
    }

    #[test]
    fn encode_then_decode_is_transparent() {
        let codec = MidSideCodec::new();
        for index in 0..10_000 {
            let left = signal(index);
            let right = signal(index + 7);
            let (out_left, out_right) = codec.decode(codec.encode(left, right));
            assert!((out_left - left).abs() < 1e-6);
            assert!((out_right - right).abs() < 1e-6);
        }
    }

    #[test]
    fn extreme_values_stay_finite() {
        let codec = MidSideCodec::new();
        for (left, right) in [(1e20, -1e20), (-1e20, 1e20), (1e30, 1e30)] {
            let frame = codec.encode(left, right);
            assert!(frame.mid.is_finite());
            assert!(frame.side.is_finite());
            let (out_left, out_right) = codec.decode(frame);
            assert!(out_left.is_finite());
            assert!(out_right.is_finite());
        }
    }

    #[test]
    fn the_block_api_matches_the_sample_api() {
        let codec = MidSideCodec::new();
        let count = 2_048;
        let left: Vec<f32> = (0..count).map(signal).collect();
        let right: Vec<f32> = (0..count).map(|index| signal(index + 11)).collect();

        let mut mid = vec![0.0; count];
        let mut side = vec![0.0; count];
        codec.encode_block(&left, &right, &mut mid, &mut side);
        for index in 0..count {
            let frame = codec.encode(left[index], right[index]);
            assert!((mid[index] - frame.mid).abs() < 1e-6);
            assert!((side[index] - frame.side).abs() < 1e-6);
        }

        let mut out_left = vec![0.0; count];
        let mut out_right = vec![0.0; count];
        codec.decode_block(&mid, &side, &mut out_left, &mut out_right);
        for index in 0..count {
            assert!((out_left[index] - left[index]).abs() < 1e-6);
            assert!((out_right[index] - right[index]).abs() < 1e-6);
        }
    }

    #[test]
    fn silence_dc_and_nan_inputs_stay_finite() {
        let codec = MidSideCodec::new();
        assert_eq!(codec.decode(codec.encode(0.0, 0.0)), (0.0, 0.0));
        assert_eq!(codec.decode(codec.encode(1.0, 1.0)), (1.0, 1.0));
        let (l, r) = codec.decode(codec.encode(f32::NAN, f32::INFINITY));
        assert!(l.is_finite() && r.is_finite());
    }
}
