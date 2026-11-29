use core::f32::consts::TAU;

#[derive(Debug, Clone, Copy)]
pub struct SineOsc {
    phase: f32,
    inc: f32,
}

impl SineOsc {
    pub const fn new() -> Self {
        Self { phase: 0.0, inc: 0.0 }
    }

    pub fn set_freq(&mut self, sample_rate: f32, freq_hz: f32) {
        self.inc = freq_hz.max(0.0) / sample_rate.max(1.0);
    }

    #[inline(always)]
    pub fn next(&mut self) -> f32 {
        let out = (self.phase * TAU).sin();
        self.phase += self.inc;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        out
    }

    pub fn reset(&mut self) {
        self.phase = 0.0;
    }
}