use super::phase_osc::SineOsc;
use super::wavefolder::fold_tri;

#[derive(Debug, Clone, Copy)]
pub struct FormantWavefolder {
    sample_rate: f32,
    carrier: SineOsc,
    f1_osc: SineOsc,
    f2_osc: SineOsc,
    drive: f32,
    morph: f32,
}

impl FormantWavefolder {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate: sample_rate.max(1.0),
            carrier: SineOsc::new(),
            f1_osc: SineOsc::new(),
            f2_osc: SineOsc::new(),
            drive: 2.5,
            morph: 0.5,
        }
    }

    pub fn set_params(&mut self, pitch_hz: f32, f1_ratio: f32, f2_ratio: f32, drive: f32, morph: f32) {
        let p = pitch_hz.max(1.0);
        self.carrier.set_freq(self.sample_rate, p);
        self.f1_osc.set_freq(self.sample_rate, p * f1_ratio.clamp(1.0, 12.0));
        self.f2_osc.set_freq(self.sample_rate, p * f2_ratio.clamp(2.0, 24.0));
        self.drive = drive.clamp(0.5, 10.0);
        self.morph = morph.clamp(0.0, 1.0);
    }

    #[inline(always)]
    pub fn next_sample(&mut self) -> f32 {
        let core = self.carrier.next() * self.drive;
        let mod_a = self.f1_osc.next() * 0.45 * (1.0 - self.morph);
        let mod_b = self.f2_osc.next() * 0.45 * self.morph;
        let thresh = (0.65 + mod_a + mod_b).clamp(0.12, 1.2);

        let stage1 = fold_tri(core, thresh);
        let stage2 = fold_tri(stage1 * 1.4, thresh * 0.85);
        stage2.clamp(-1.0, 1.0)
    }

    pub fn reset(&mut self) {
        self.carrier.reset();
        self.f1_osc.reset();
        self.f2_osc.reset();
    }
}