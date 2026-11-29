use core::f32::consts::TAU;
use super::partial_env::PartialEnvelope;

#[derive(Debug, Clone, Copy)]
pub struct EdsmVoice<const HARMONICS: usize> {
    sample_rate: f32,
    phase: f32,
    inc: f32,
    envs: [PartialEnvelope; HARMONICS],
    phase_skew: [f32; HARMONICS],
}

impl<const HARMONICS: usize> EdsmVoice<HARMONICS> {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate: sample_rate.max(1.0),
            phase: 0.0,
            inc: 0.0,
            envs: [PartialEnvelope::new(); HARMONICS],
            phase_skew: [0.0; HARMONICS],
        }
    }

    pub fn note_on(&mut self, pitch_hz: f32, brightness_skew: f32) {
        self.inc = pitch_hz.max(1.0) / self.sample_rate;
        for h in 0..HARMONICS {
            let ratio = (h + 1) as f32;
            // Higher partials snap fast and decay short; lower partials bloom slowly
            let atk = 2.0 + (HARMONICS - h) as f32 * 4.5;
            let dec = 45.0 + (HARMONICS - h) as f32 * 90.0;
            let sus = (1.0 / ratio).powf(1.2 - brightness_skew.clamp(0.0, 0.8));
            self.envs[h].trigger(self.sample_rate, atk, dec, sus);
            self.phase_skew[h] = (h as f32) * 0.35;
        }
    }

    #[inline(always)]
    pub fn next_sample(&mut self) -> f32 {
        let base = self.phase * TAU;
        self.phase += self.inc;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }

        let mut out = 0.0;
        let norm = 1.0 / (HARMONICS as f32).sqrt();
        for h in 0..HARMONICS {
            let env = self.envs[h].next();
            let harmonic_num = (h + 1) as f32;
            let phase_offset = self.phase_skew[h] * (1.0 - env);
            out += ((base * harmonic_num) + phase_offset).sin() * env;
        }
        out * norm
    }
}