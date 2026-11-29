#[derive(Debug, Clone, Copy)]
pub struct FixedDelayLine<const N: usize> {
    buffer: [f32; N],
    write_idx: usize,
}

impl<const N: usize> FixedDelayLine<N> {
    pub const fn new() -> Self {
        Self {
            buffer: [0.0; N],
            write_idx: 0,
        }
    }

    #[inline(always)]
    pub fn write(&mut self, sample: f32) {
        let clean = if sample.is_finite() && sample.abs() >= 1.0e-15 {
            sample
        } else {
            0.0
        };
        self.buffer[self.write_idx] = clean;
        self.write_idx = (self.write_idx + 1) % N;
    }

    #[inline(always)]
    pub fn read_linear(&self, delay_samples: f32) -> f32 {
        let max_delay = (N.saturating_sub(2)) as f32;
        let clamped = delay_samples.clamp(0.0, max_delay);
        let int_part = clamped as usize;
        let frac = clamped - (int_part as f32);

        let idx_a = (self.write_idx + N - 1 - int_part) % N;
        let idx_b = (idx_a + N - 1) % N;

        let a = self.buffer[idx_a];
        let b = self.buffer[idx_b];
        a + frac * (b - a)
    }

    pub fn clear(&mut self) {
        self.buffer.fill(0.0);
        self.write_idx = 0;
    }
}