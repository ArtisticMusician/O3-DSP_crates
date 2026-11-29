use super::waveguide_string::WaveguideString;

#[derive(Debug, Clone, Copy)]
pub struct SympatheticWaveguide<const MAX_DELAY: usize> {
    strings: [WaveguideString<MAX_DELAY>; 4],
    last_outputs: [f32; 4],
    coupling: f32,
}

impl<const MAX_DELAY: usize> SympatheticWaveguide<MAX_DELAY> {
    pub const fn new() -> Self {
        Self {
            strings: [WaveguideString::new(); 4],
            last_outputs: [0.0; 4],
            coupling: 0.04,
        }
    }

    pub fn tune_chord(&mut self, sample_rate: f32, root_hz: f32, ratios: [f32; 4], damping: f32, coupling: f32) {
        for i in 0..4 {
            self.strings[i].tune(sample_rate, root_hz * ratios[i], damping);
        }
        self.coupling = coupling.clamp(0.0, 0.25);
    }

    #[inline(always)]
    pub fn process(&mut self, impulse: f32) -> f32 {
        // Energy-preserving Householder-style scattering average
        let sum = self.last_outputs[0] + self.last_outputs[1] + self.last_outputs[2] + self.last_outputs[3];
        let scatter_avg = sum * 0.5;

        let mut mix = 0.0;
        for i in 0..4 {
            let scatter = (scatter_avg - self.last_outputs[i]) * self.coupling;
            let excite = if i == 0 { impulse + scatter } else { scatter };
            let out = self.strings[i].step(excite);
            self.last_outputs[i] = out;
            mix += out;
        }
        mix * 0.35
    }

    pub fn reset(&mut self) {
        for s in &mut self.strings {
            s.clear();
        }
        self.last_outputs = [0.0; 4];
    }
}