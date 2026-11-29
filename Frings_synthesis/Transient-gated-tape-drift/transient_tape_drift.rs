use super::delay_line::FixedDelayLine;
use super::envelope::EnvelopeFollower;
use super::lfo::SineLfo;

#[derive(Debug, Clone, Copy)]
pub struct TransientTapeDrift<const MAX_SAMPLES: usize> {
    sample_rate: f32,
    fast_env: EnvelopeFollower,
    slow_env: EnvelopeFollower,
    lfo: SineLfo,
    delay: FixedDelayLine<MAX_SAMPLES>,
    base_delay_samples: f32,
    max_drift_samples: f32,
    sensitivity: f32,
    feedback: f32,
    mix: f32,
}

impl<const MAX_SAMPLES: usize> TransientTapeDrift<MAX_SAMPLES> {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(1.0);
        Self {
            sample_rate: sr,
            fast_env: EnvelopeFollower::new(sr, 1.5, 45.0),
            slow_env: EnvelopeFollower::new(sr, 35.0, 220.0),
            lfo: SineLfo::new(sr, 0.65),
            delay: FixedDelayLine::new(),
            base_delay_samples: sr * 0.018,
            max_drift_samples: sr * 0.004,
            sensitivity: 8.0,
            feedback: 0.25,
            mix: 0.5,
        }
    }

    pub fn set_params(
        &mut self,
        base_delay_ms: f32,
        drift_depth_ms: f32,
        drift_rate_hz: f32,
        transient_sensitivity: f32,
        feedback: f32,
        mix: f32,
    ) {
        self.base_delay_samples = (base_delay_ms.clamp(1.0, 100.0) * 0.001) * self.sample_rate;
        self.max_drift_samples = (drift_depth_ms.clamp(0.0, 20.0) * 0.001) * self.sample_rate;
        self.lfo.set_frequency(self.sample_rate, drift_rate_hz);
        self.sensitivity = transient_sensitivity.clamp(0.0, 32.0);
        self.feedback = feedback.clamp(-0.95, 0.95);
        self.mix = mix.clamp(0.0, 1.0);
    }

    #[inline(always)]
    pub fn process(&mut self, input: f32) -> f32 {
        let fast = self.fast_env.process(input);
        let slow = self.slow_env.process(input);

        let transient_delta = (fast - slow).max(0.0);
        let sustain_gate = (1.0 - (transient_delta * self.sensitivity)).clamp(0.0, 1.0);

        let mod_offset = (self.lfo.next_sample() * 0.5 + 0.5) * self.max_drift_samples * sustain_gate;
        let read_pos = self.base_delay_samples + mod_offset;

        let wet = self.delay.read_linear(read_pos);
        self.delay.write(input + wet * self.feedback);

        input * (1.0 - self.mix) + wet * self.mix
    }

    pub fn reset(&mut self) {
        self.fast_env.reset();
        self.slow_env.reset();
        self.lfo.reset();
        self.delay.clear();
    }
}