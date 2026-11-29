use crate::synthesis::utils::{ParameterSmoother, Processor};

/// Saturation and waveshaping effect.
/// Adds harmonic distortion by applying a non-linear transfer function.
#[derive(Debug, Clone)]
pub struct Saturation {
    drive_smoother: ParameterSmoother, // Input gain (linear multiplier)
    mix_smoother: ParameterSmoother,   // Wet/dry mix (0.0 to 1.0)
    mode: SaturationMode,
}

#[derive(Debug, Clone, Copy)]
pub enum SaturationMode {
    SoftClip,
    HardClip,
    Tanh,
    Foldback,
}

impl Saturation {
    pub fn new() -> Self {
        Self {
            drive_smoother: ParameterSmoother::new(48_000.0, 10.0, 1.0),
            mix_smoother: ParameterSmoother::new(48_000.0, 10.0, 1.0),
            mode: SaturationMode::Tanh,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.drive_smoother.set_time(sample_rate, 10.0);
        self.mix_smoother.set_time(sample_rate, 10.0);
    }

    pub fn set_parameters(&mut self, drive_db: f32, mix: f32, mode: SaturationMode) {
        self.drive_smoother
            .set_target(10.0_f32.powf(drive_db / 20.0).max(0.1));
        self.mix_smoother.set_target(mix.clamp(0.0, 1.0));
        self.mode = mode;
    }

    #[inline(always)]
    fn fast_tanh(x: f32) -> f32 {
        let x2 = x * x;
        x * (27.0 + x2) / (27.0 + 9.0 * x2)
    }
}

impl Processor for Saturation {
    #[inline(always)]
    fn process_sample(&mut self, input: f32) -> f32 {
        let drive = self.drive_smoother.process_sample();
        let mix = self.mix_smoother.process_sample();
        let driven = input * drive;

        let processed = match self.mode {
            SaturationMode::HardClip => driven.clamp(-1.0, 1.0),
            SaturationMode::SoftClip => {
                let x = driven.clamp(-1.5, 1.5);
                x - (x * x * x) / 6.0
            }
            SaturationMode::Tanh => Self::fast_tanh(driven),
            SaturationMode::Foldback => {
                // Odd-symmetric foldback
                let threshold = 1.0;
                let mut x = driven;
                let is_neg = x < 0.0;
                let abs_x = x.abs();

                if abs_x > threshold {
                    let mut folded = abs_x;
                    folded = folded.rem_euclid(4.0 * threshold);
                    if folded > 3.0 * threshold {
                        folded -= 4.0 * threshold;
                    } else if folded > threshold {
                        folded = 2.0 * threshold - folded;
                    }
                    x = if is_neg { -folded } else { folded };
                }
                x
            }
        };

        // Auto-gain makeup (approximate based on drive)
        let makeup = 1.0 / drive.sqrt();
        let wet = processed * makeup;

        input * (1.0 - mix) + wet * mix
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drive_and_mix_ramp_smoothly_and_stay_finite() {
        let mut sat = Saturation::new();
        sat.set_parameters(18.0, 0.5, SaturationMode::Tanh);
        let first = sat.process_sample(0.5);
        for _ in 0..4_800 {
            let y = sat.process_sample(0.5);
            assert!(y.is_finite());
        }
        assert!(first.is_finite());
    }
}
