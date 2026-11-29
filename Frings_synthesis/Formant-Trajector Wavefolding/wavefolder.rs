#[inline(always)]
pub fn fold_tri(mut x: f32, threshold: f32) -> f32 {
    let t = threshold.max(0.05);
    let span = 4.0 * t;
    x = ((x + t) % span + span) % span - t;
    if x > t {
        2.0 * t - x
    } else {
        x
    }
}