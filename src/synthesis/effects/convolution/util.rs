//! Small shared helpers for the convolution modules.

/// Smallest supported partition / block size.
///
/// A block of 16 gives a 32-point FFT and enough headroom for the direct head in the hybrid
/// engine without making the FFT overhead dominate.
pub(crate) const MIN_BLOCK_SIZE: usize = 16;

/// Largest supported partition / block size.
///
/// This caps the FFT scratch at 32,768 complex points. Larger blocks trade latency for throughput
/// and are rarely useful in a real-time audio path.
pub(crate) const MAX_BLOCK_SIZE: usize = 1 << 14;

/// Round a requested block size to a power of two within the supported range.
///
/// Zero and tiny requests become [`MIN_BLOCK_SIZE`]; oversized requests become
/// [`MAX_BLOCK_SIZE`]. The result is always a power of two, which is what the radix-2 FFT and the
/// circular history buffers require.
#[inline]
pub(crate) fn normalize_block_size(requested: usize) -> usize {
    requested
        .clamp(MIN_BLOCK_SIZE, MAX_BLOCK_SIZE)
        .next_power_of_two()
}

/// Dot product with eight independent accumulators.
///
/// The independent accumulators break the dependency chain, which lets LLVM vectorise the loop
/// without `-ffast-math` or unstable SIMD features. The crate's `SimdArrayProcessor` is a channel
/// mixer rather than a dot product, so this loop is the portable equivalent. The tail is handled
/// scalar. Both slices are truncated to the shorter one.
#[inline]
pub(crate) fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut acc4 = 0.0f32;
    let mut acc5 = 0.0f32;
    let mut acc6 = 0.0f32;
    let mut acc7 = 0.0f32;

    let mut index = 0usize;
    while index + 8 <= len {
        acc0 += a[index] * b[index];
        acc1 += a[index + 1] * b[index + 1];
        acc2 += a[index + 2] * b[index + 2];
        acc3 += a[index + 3] * b[index + 3];
        acc4 += a[index + 4] * b[index + 4];
        acc5 += a[index + 5] * b[index + 5];
        acc6 += a[index + 6] * b[index + 6];
        acc7 += a[index + 7] * b[index + 7];
        index += 8;
    }

    while index < len {
        acc0 += a[index] * b[index];
        index += 1;
    }

    ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_sizes_are_powers_of_two_inside_the_supported_range() {
        assert_eq!(normalize_block_size(0), MIN_BLOCK_SIZE);
        assert_eq!(normalize_block_size(1), MIN_BLOCK_SIZE);
        assert_eq!(normalize_block_size(16), 16);
        assert_eq!(normalize_block_size(17), 32);
        assert_eq!(normalize_block_size(100), 128);
        assert_eq!(normalize_block_size(1024), 1024);
        assert_eq!(normalize_block_size(100_000), MAX_BLOCK_SIZE);
        assert!(normalize_block_size(100_000).is_power_of_two());
    }

    #[test]
    fn dot_product_matches_the_naive_sum() {
        let a: Vec<f32> = (0..37).map(|i| (i as f32 * 0.31).sin()).collect();
        let b: Vec<f32> = (0..37).map(|i| (i as f32 * 0.17).cos()).collect();
        let expected: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let actual = dot_product(&a, &b);
        assert!((actual - expected).abs() < 1e-4, "{actual} vs {expected}");
    }

    #[test]
    fn dot_product_handles_short_and_mismatched_slices() {
        assert_eq!(dot_product(&[], &[1.0, 2.0]), 0.0);
        assert_eq!(dot_product(&[2.0], &[3.0, 100.0]), 6.0);
        assert_eq!(dot_product(&[1.0, 2.0, 3.0], &[4.0, 5.0]), 14.0);
    }

    #[test]
    fn dot_product_is_symmetric() {
        let a: Vec<f32> = (0..65).map(|i| (i as f32 * 0.07).sin()).collect();
        let b: Vec<f32> = (0..65).map(|i| (i as f32 * 0.13).cos()).collect();
        assert!((dot_product(&a, &b) - dot_product(&b, &a)).abs() < 1e-5);
    }
}
