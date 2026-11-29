#[derive(Debug, Clone, Copy)]
pub struct PartialEnvelope {
    value: f32,
    attack_coeff: f32,
    decay_coeff: f32,
    sustain: f32,
    in_attack: bool,
}

impl PartialEnvelope {
    pub const fn new() -> Self {
        Self {
            value: 0.0,
            attack_coeff: 0.99,
            decay_coeff: 0.999,
            sustain: 0.5,
            in_attack: false,
        }
    }

    pub fn trigger(&mut self, sample_rate: f32, attack_ms: f32, decay_ms: f32, sustain: f32) {
        let sr = sample_rate.max(1.0);
        self.attack_coeff = (-1.0 / (sr * (attack_ms.max(0.2) * 0.001))).exp();
        self.decay_coeff = (-1.0 / (sr * (decay_ms.max(1.0) * 0.001))).exp();
        self.sustain = sustain.clamp(0.0, 1.0);
        self.in_attack = true;
    }

    #[inline(always)]
    pub fn next(&mut self) -> f32 {
        if self.in_attack {
            self.value = 1.0 + self.attack_coeff * (self.value - 1.0);
            if self.value >= 0.99 {
                self.value = 1.0;
                self.in_attack = false;
            }
        } else {
            self.value = self.sustain + self.decay_coeff * (self.value - self.sustain);
        }
        self.value
    }
}