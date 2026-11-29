#[derive(Debug, Clone, Copy)]
pub struct WaveguideString<const N: usize> {
    buf: [f32; N],
    idx: usize,
    lp_state: f32,
    delay_len: usize,
    damping: f32,
}

impl<const N: usize> WaveguideString<N> {
    pub const fn new() -> Self {
        Self {
            buf: [0.0; N],
            idx: 0,
            lp_state: 0.0,
            delay_len: 64,
            damping: 0.992,
        }
    }

    pub fn tune(&mut self, sample_rate: f32, freq_hz: f32, damping: f32) {
        let len = (sample_rate.max(1.0) / freq_hz.max(20.0)) as usize;
        self.delay_len = len.clamp(2, N - 1);
        self.damping = damping.clamp(0.85, 0.9995);
    }

    #[inline(always)]
    pub fn step(&mut self, excite: f32) -> f32 {
        let read_idx = (self.idx + N - self.delay_len) % N;
        let delayed = self.buf[read_idx];
        self.lp_state = 0.5 * (delayed + self.lp_state);
        let out = self.lp_state * self.damping;

        let write_val = out + excite;
        self.buf[self.idx] = if write_val.abs() < 1.0e-15 { 0.0 } else { write_val };
        self.idx = (self.idx + 1) % N;
        out
    }

    pub fn clear(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
        self.lp_state = 0.0;
    }
}