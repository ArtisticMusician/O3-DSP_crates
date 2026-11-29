use super::clock_divider::ClockDivider;
use super::sigmoid::soft_saturate;

#[derive(Debug, Clone, Copy)]
pub struct SubHarmonicLattice {
    sample_rate: f32,
    master_phase: f32,
    master_inc: f32,
    div_oct1: ClockDivider,
    div_fifth: ClockDivider,
    div_oct2: ClockDivider,
    div_sub_fifth: ClockDivider,
    saturate_drive: f32,
}

impl SubHarmonicLattice {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate: sample_rate.max(1.0),
            master_phase: 0.0,
            master_inc: 0.0,
            div_oct1: ClockDivider::new(2),
            div_fifth: ClockDivider::new(3),
            div_oct2: ClockDivider::new(4),
            div_sub_fifth: ClockDivider::new(6),
            saturate_drive: 1.8,
        }
    }

    pub fn set_params(&mut self, pitch_hz: f32, drive: f32) {
        // Master clock runs at 4x fundamental so divisors 2, 3, 4, 6 yield musical sub-harmonics
        self.master_inc = (pitch_hz.max(1.0) * 4.0) / self.sample_rate;
        self.saturate_drive = drive.clamp(0.5, 8.0);
    }

    #[inline(always)]
    pub fn next_sample(&mut self, weights: [f32; 4]) -> f32 {
        self.master_phase += self.master_inc;
        let edge = if self.master_phase >= 1.0 {
            self.master_phase -= 1.0;
            true
        } else {
            false
        };

        let s0 = self.div_oct1.tick(edge) * weights[0];
        let s1 = self.div_fifth.tick(edge) * weights[1];
        let s2 = self.div_oct2.tick(edge) * weights[2];
        let s3 = self.div_sub_fifth.tick(edge) * weights[3];

        soft_saturate((s0 + s1 + s2 + s3) * 0.35, self.saturate_drive)
    }

    pub fn reset(&mut self) {
        self.master_phase = 0.0;
        self.div_oct1.reset();
        self.div_fifth.reset();
        self.div_oct2.reset();
        self.div_sub_fifth.reset();
    }
}