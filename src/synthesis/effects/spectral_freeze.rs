//! STFT-based spectral freeze and scrub processor.
//!
//! Continuously records spectral magnitude and unwrapped phase-advance frames
//! into a pre-allocated circular history buffer. When `set_freeze(true)` is
//! engaged, incoming audio stops overwriting the history and the engine
//! resynthesizes continuously from `scrub_position` (`0.0..=1.0`), with
//! optional spectral blur, phase randomization, and brightness tilt.

use crate::synthesis::effects::stft_engine::{mirror_real_spectrum, wrap_phase, StftEngine};
use crate::synthesis::spectral::fft::Complex;
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::TAU;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

/// Real-time, zero-allocation spectral freeze-and-scrub processor.
#[derive(Debug, Clone)]
pub struct SpectralFreeze {
    sample_rate: f32,
    engine: StftEngine,
    num_bins: usize,
    history_frames: usize,
    hist_mag: Vec<f32>,
    hist_phase_adv: Vec<f32>,
    hist_write: usize,
    prev_ana_phase: Vec<f32>,
    synth_phase: Vec<f32>,
    work_mag: Vec<f32>,
    frozen: bool,
    scrub_pos: ParameterSmoother,
    blur: f32,
    phase_rand: f32,
    brightness: f32,
    mix: ParameterSmoother,
    dry_buf: Vec<f32>,
    dry_mask: usize,
    dry_write: usize,
    rng_state: u32,
}

impl Default for SpectralFreeze {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SpectralFreeze {
    /// Create a spectral freeze processor (`1024`-point FFT, `256`-sample hop, `64` history frames).
    pub fn new(sample_rate: f32) -> Self {
        Self::with_config(sample_rate, 1024, 256, 64)
    }

    /// Create a spectral freeze processor with explicit FFT size, hop size, and history frame count.
    pub fn with_config(
        sample_rate: f32,
        fft_size: usize,
        hop_size: usize,
        history_frames: usize,
    ) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let engine = StftEngine::new(fft_size, hop_size);
        let num_bins = engine.size() / 2 + 1;
        let frames = history_frames.clamp(4, 256);
        let dry_cap = (engine.size() * 2).next_power_of_two();

        Self {
            sample_rate: sr,
            engine,
            num_bins,
            history_frames: frames,
            hist_mag: vec![0.0; frames * num_bins],
            hist_phase_adv: vec![0.0; frames * num_bins],
            hist_write: 0,
            prev_ana_phase: vec![0.0; num_bins],
            synth_phase: vec![0.0; num_bins],
            work_mag: vec![0.0; num_bins],
            frozen: false,
            scrub_pos: ParameterSmoother::new(sr, 20.0, 1.0),
            blur: 0.0,
            phase_rand: 0.05,
            brightness: 0.5,
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            dry_buf: vec![0.0; dry_cap],
            dry_mask: dry_cap - 1,
            dry_write: 0,
            rng_state: 0x2468_ACE1,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Algorithmic STFT latency in samples.
    #[inline(always)]
    pub fn latency_samples(&self) -> usize {
        self.engine.latency_samples()
    }

    /// Whether spectral freeze is currently active.
    #[inline(always)]
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Engage or disengage spectral freeze.
    pub fn set_freeze(&mut self, frozen: bool) {
        if frozen && !self.frozen {
            self.synth_phase.copy_from_slice(&self.prev_ana_phase);
        }
        self.frozen = frozen;
    }

    /// Set scrub position across the captured spectral history (`0.0` = oldest, `1.0` = newest).
    pub fn set_scrub_position(&mut self, pos: f32) {
        self.scrub_pos.set_target(sanitize(pos, 1.0, 0.0, 1.0));
    }

    /// Set neighboring-bin spectral magnitude blur (`0.0..=1.0`).
    pub fn set_blur(&mut self, blur: f32) {
        self.blur = sanitize(blur, 0.0, 0.0, 1.0);
    }

    /// Set synthesis phase randomization (`0.0..=1.0`, adds organic shimmer while frozen).
    pub fn set_phase_randomization(&mut self, amount: f32) {
        self.phase_rand = sanitize(amount, 0.05, 0.0, 1.0);
    }

    /// Set frozen spectral tilt (`0.0` = dark, `0.5` = flat, `1.0` = bright).
    pub fn set_brightness(&mut self, brightness: f32) {
        self.brightness = sanitize(brightness, 0.5, 0.0, 1.0);
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear STFT buffers and captured spectral history.
    pub fn reset(&mut self) {
        self.engine.reset();
        self.hist_mag.fill(0.0);
        self.hist_phase_adv.fill(0.0);
        self.hist_write = 0;
        self.prev_ana_phase.fill(0.0);
        self.synth_phase.fill(0.0);
        self.work_mag.fill(0.0);
        self.frozen = false;
        self.dry_buf.fill(0.0);
        self.dry_write = 0;
    }

    #[inline(always)]
    fn next_rand_bipolar(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x as f32) * (2.0 / 4_294_967_296.0) - 1.0
    }

    fn process_frame(&mut self, scrub: f32) {
        let hop = self.engine.hop();
        if !self.engine.analyze() {
            return;
        }

        let bins = self.num_bins;
        if !self.frozen {
            let base = self.hist_write * bins;
            {
                let spec = self.engine.spectrum();
                for k in 0..bins {
                    let c = spec[k];
                    let mag = c.magnitude();
                    let phase = c.im.atan2(c.re);
                    let adv = wrap_phase(phase - self.prev_ana_phase[k]);
                    self.prev_ana_phase[k] = phase;
                    self.hist_mag[base + k] = mag;
                    self.hist_phase_adv[base + k] = adv;
                }
            }
            self.hist_write = (self.hist_write + 1) % self.history_frames;
        } else {
            // Read interpolated frame from history ring at `scrub` (0 = oldest, 1 = newest)
            let max_f = (self.history_frames - 1) as f32;
            let pos = scrub * max_f;
            let f0_rel = pos.floor() as usize;
            let f1_rel = (f0_rel + 1).min(self.history_frames - 1);
            let frac = pos - f0_rel as f32;

            // Oldest frame is at hist_write
            let idx0 = ((self.hist_write + f0_rel) % self.history_frames) * bins;
            let idx1 = ((self.hist_write + f1_rel) % self.history_frames) * bins;

            let tilt = (self.brightness - 0.5) * 2.0; // -1..+1
            let inv_bins = 1.0 / (bins - 1).max(1) as f32;

            for k in 0..bins {
                let m0 = self.hist_mag[idx0 + k];
                let m1 = self.hist_mag[idx1 + k];
                let mut mag = m0 + (m1 - m0) * frac;
                if tilt.abs() > 1e-4 {
                    let norm_f = k as f32 * inv_bins;
                    let gain = if tilt >= 0.0 {
                        1.0 + tilt * norm_f * 1.5
                    } else {
                        (1.0 + tilt * norm_f * 0.9).max(0.05)
                    };
                    mag *= gain;
                }
                self.work_mag[k] = mag;
            }

            if self.blur > 1e-4 {
                let b = self.blur * 0.5;
                let mut prev = self.work_mag[0];
                for k in 1..(bins - 1) {
                    let cur = self.work_mag[k];
                    let next = self.work_mag[k + 1];
                    self.work_mag[k] = cur * (1.0 - b) + (prev + next) * 0.5 * b;
                    prev = cur;
                }
            }

            let rand_amt = self.phase_rand * 0.35 * TAU;
            let mut prng_val = 0.0f32;
            for k in 0..bins {
                let a0 = self.hist_phase_adv[idx0 + k];
                let a1 = self.hist_phase_adv[idx1 + k];
                let adv = a0 + (a1 - a0) * frac;
                if rand_amt > 1e-5 {
                    prng_val = self.next_rand_bipolar() * rand_amt;
                }
                self.synth_phase[k] = wrap_phase(self.synth_phase[k] + adv + prng_val);
            }

            let spec = self.engine.spectrum_mut();
            for k in 0..bins {
                let (sin_p, cos_p) = self.synth_phase[k].sin_cos();
                let m = self.work_mag[k];
                spec[k] = Complex::new(m * cos_p, m * sin_p);
            }
            mirror_real_spectrum(spec);
        }

        self.engine.synthesize(hop);
    }

    /// Process one audio sample.
    #[inline]
    pub fn process(&mut self, input: f32) -> f32 {
        let s = if input.is_finite() { input } else { 0.0 };
        let scrub = self.scrub_pos.process_sample();
        let mix = self.mix.process_sample();

        let lat = self.engine.latency_samples();
        self.dry_buf[self.dry_write] = s;
        let dry_idx = (self.dry_write + self.dry_buf.len() - (lat & self.dry_mask)) & self.dry_mask;
        let dry = self.dry_buf[dry_idx];
        self.dry_write = (self.dry_write + 1) & self.dry_mask;

        if !self.engine.push_sample(s) {
            self.process_frame(scrub);
            let _ = self.engine.push_sample(s);
        }
        if self.engine.frame_ready() {
            self.process_frame(scrub);
        }

        let wet = self.engine.pull_output().unwrap_or(0.0);
        dry * (1.0 - mix) + wet * mix
    }

    /// Process a buffer of samples in place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process(*sample);
        }
    }
}

impl Processor for SpectralFreeze {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|s| s * s).sum::<f32>() / buf.len() as f32).sqrt()
    }

    #[test]
    fn silence_stays_silent() {
        let mut sf = SpectralFreeze::new(48_000.0);
        for _ in 0..4_096 {
            assert_eq!(sf.process(0.0), 0.0);
        }
    }

    #[test]
    fn freeze_sustains_audio_while_input_is_zero() {
        let sr = 48_000.0;
        let mut sf = SpectralFreeze::new(sr);
        for i in 0..8_192 {
            let x = (TAU * 440.0 * i as f32 / sr).sin() * 0.5;
            sf.process(x);
        }

        sf.set_freeze(true);
        let mut tail = Vec::with_capacity(16_384);
        for _ in 0..16_384 {
            tail.push(sf.process(0.0));
        }
        assert!(rms(&tail[4_096..]) > 0.1, "frozen tail died: {}", rms(&tail[4_096..]));
    }

    #[test]
    fn scrubbing_between_low_and_high_regions_changes_centroid() {
        let sr = 48_000.0;
        let mut sf = SpectralFreeze::with_config(sr, 512, 128, 32);

        // First half of history: 250 Hz; second half: 2500 Hz
        for i in 0..2_048 {
            sf.process((TAU * 250.0 * i as f32 / sr).sin() * 0.5);
        }
        for i in 0..2_048 {
            sf.process((TAU * 2_500.0 * i as f32 / sr).sin() * 0.5);
        }

        sf.set_freeze(true);
        sf.set_phase_randomization(0.0);

        let measure_zcr = |sf: &mut SpectralFreeze, pos: f32| -> usize {
            sf.set_scrub_position(pos);
            for _ in 0..4_096 {
                sf.process(0.0);
            }
            let mut prev = 0.0f32;
            let mut zcr = 0usize;
            for _ in 0..4_096 {
                let y = sf.process(0.0);
                if (prev < 0.0 && y >= 0.0) || (prev >= 0.0 && y < 0.0) {
                    zcr += 1;
                }
                prev = y;
            }
            zcr
        };

        let z_low = measure_zcr(&mut sf, 0.15);
        let z_high = measure_zcr(&mut sf, 0.90);
        assert!(z_high > z_low * 3, "scrubbing did not shift frequency: low={z_low}, high={z_high}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut sf = SpectralFreeze::new(48_000.0);
        sf.set_scrub_position(f32::NAN);
        sf.set_blur(f32::INFINITY);
        sf.set_phase_randomization(f32::NEG_INFINITY);
        sf.set_brightness(f32::NAN);
        sf.set_mix(f32::NAN);
        sf.set_freeze(true);

        for i in 0..2_048 {
            let x = if i % 2 == 0 { f32::NAN } else { 1e4 };
            assert!(sf.process(x).is_finite());
        }

        sf.reset();
        assert_eq!(sf.process(0.0), 0.0);
    }
}
