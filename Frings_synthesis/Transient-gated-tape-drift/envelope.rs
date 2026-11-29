#[derive(Debug, Clone, Copy)]
pub struct EnvelopeFollower {
    attack_coeff: f32,
    release_coeff: f32,
    envelope: f32,
}

impl EnvelopeFollower {
    pub fn new(sample_rate: f32, attack_ms: f32, release_ms: f32) -> Self {
        let mut s = Self {
            attack_coeff: 0.0,
            release_coeff: 0.0,
            envelope: 0.0,
        };
        s.set_times(sample_rate, attack_ms, release_ms);
        s
    }

    pub fn set_times(&mut self, sample_rate: f32, attack_ms: f32, release_ms: f32) {
        let sr = sample_rate.max(1.0);
        self.attack_coeff = (-1.0 / (sr * (attack_ms.max(0.01) * 0.001))).exp();
        self.release_coeff = (-1.0 / (sr * (release_ms.max(0.01) * 0.001))).exp();
    }

    #[inline(always)]
    pub fn process(&mut self, input: f32) -> f32 {
        let level = input.abs();
        let coeff = if level > self.envelope {
            self.attack_coeff
        } else {
            self.release_coeff
        };
        self.envelope = level + coeff * (self.envelope - level);
        if self.envelope < 1.0e-15 {
            self.envelope = 0.0;
        }
        self.envelope
    }

    pub fn reset(&mut self) {
        self.envelope = 0.0;
    }
}