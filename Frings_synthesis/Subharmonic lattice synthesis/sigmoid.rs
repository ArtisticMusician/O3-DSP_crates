#[inline(always)]
pub fn soft_saturate(x: f32, drive: f32) -> f32 {
    let v = x * drive;
    v / (1.0 + v.abs())
}