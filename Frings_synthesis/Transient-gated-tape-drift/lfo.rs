use core::f32::consts::TAU;

#[derive(Debug, Clone, Copy)]
pub struct SineLfo {
    phase: f32,
    phase_inc: f32,
}

impl SineLfo {
    pub fn new(sample_rate: f32, freq_hz: f32) -> Self {
        let mut s = Self {
            phase: 0.0,
            phase_inc: 0.0,
        };
        s.set_frequency(sample_rate, freq_hz);
        s
    }

    pub fn set_frequency(&mut self, sample_rate: f32, freq_hz: f32) {
        self.phase_inc = freq_hz.max(0.0) / sample_rate.max(1.0);
    }

    #[inline(always)]
    pub fn next_sample(&mut self) -> f32 {
        let out = (self.phase * TAU).sin();
        self.phase += self.phase_inc;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        out
    }

    pub fn reset(&mut self) {
        self.phase = 0.0;
    }
}