//! Envelope-Driven Spectral Morphing (`EdsmVoice`).
//!
//! Additive harmonic voice where every partial owns an independent attack/decay/sustain/release
//! envelope ([`PartialEnvelope`]) and a dynamic phase-skew trajectory. Higher partials snap in
//! rapidly and decay quickly while lower partials bloom more slowly, yielding organic brass,
//! bowed-string, and evolving spectral-pad timbres with zero heap allocations.
//!
//! All partial states are stored inline in fixed-size arrays (`[T; HARMONICS]`) so
//! [`EdsmVoice`] is `Copy`, stack-allocated, and 100% real-time safe.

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

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if x.abs() < 1e-20 {
        0.0
    } else {
        x
    }
}

/// Per-partial exponential Attack-Decay-Sustain-Release envelope.
///
/// Designed for inline storage inside [`EdsmVoice`]. All coefficients are finite,
/// clamped against extreme sample rates/times, and denormal-flushed during decay and release.
#[derive(Debug, Clone, Copy)]
pub struct PartialEnvelope {
    value: f32,
    attack_coeff: f32,
    decay_coeff: f32,
    release_coeff: f32,
    sustain: f32,
    in_attack: bool,
    releasing: bool,
}

impl Default for PartialEnvelope {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEnvelope {
    /// Creates an idle envelope initialized to `0.0`.
    pub const fn new() -> Self {
        Self {
            value: 0.0,
            attack_coeff: 0.99,
            decay_coeff: 0.999,
            release_coeff: 0.999,
            sustain: 0.5,
            in_attack: false,
            releasing: false,
        }
    }

    /// Triggers the attack-decay-sustain cycle with sanitized times in milliseconds.
    pub fn trigger(&mut self, sample_rate: f32, attack_ms: f32, decay_ms: f32, sustain: f32) {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 384_000.0);
        let atk = sanitize(attack_ms, 10.0, 0.2, 10_000.0);
        let dec = sanitize(decay_ms, 200.0, 1.0, 30_000.0);
        self.attack_coeff = (-1.0 / (sr * (atk * 0.001))).exp();
        self.decay_coeff = (-1.0 / (sr * (dec * 0.001))).exp();
        self.sustain = sanitize(sustain, 0.5, 0.0, 1.0);
        self.in_attack = true;
        self.releasing = false;
    }

    /// Enters the release stage toward `0.0`.
    pub fn release(&mut self, sample_rate: f32, release_ms: f32) {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 384_000.0);
        let rel = sanitize(release_ms, 120.0, 1.0, 30_000.0);
        self.release_coeff = (-1.0 / (sr * (rel * 0.001))).exp();
        self.in_attack = false;
        self.releasing = true;
    }

    /// Resets envelope amplitude and stage flags to idle `0.0`.
    pub fn reset(&mut self) {
        self.value = 0.0;
        self.in_attack = false;
        self.releasing = false;
    }

    /// Returns the current envelope amplitude without advancing state.
    #[inline(always)]
    pub fn value(&self) -> f32 {
        self.value
    }

    /// Advances the envelope by one sample and returns the new amplitude.
    #[inline(always)]
    pub fn next(&mut self) -> f32 {
        if self.in_attack {
            self.value = 1.0 + self.attack_coeff * (self.value - 1.0);
            if self.value >= 0.99 {
                self.value = 1.0;
                self.in_attack = false;
            }
        } else if self.releasing {
            self.value = flush_denormal(self.release_coeff * self.value);
        } else {
            let next_val = self.sustain + self.decay_coeff * (self.value - self.sustain);
            self.value = flush_denormal(next_val);
        }
        self.value
    }
}

/// Envelope-Driven Spectral Morphing additive voice with `HARMONICS` partials.
///
/// # Musical & Technical Behavior
/// - Each harmonic partial `h` (`1..=HARMONICS`) has a staggered attack and decay time:
///   upper partials enter crisply and decay sooner, while lower partials bloom and sustain.
/// - `brightness_skew` (`0.0..=0.8`) flattens the `1 / h` spectral roll-off for brighter
///   sustained spectra.
/// - Partials above `0.49 * sample_rate` are automatically muted to prevent Nyquist aliasing.
#[derive(Debug, Clone, Copy)]
pub struct EdsmVoice<const HARMONICS: usize> {
    sample_rate: f32,
    pitch_hz: f32,
    pitch_smoother: ParameterSmoother,
    phase: f64,
    inc: f64,
    active_harmonics: usize,
    envs: [PartialEnvelope; HARMONICS],
    phase_skew: [f32; HARMONICS],
}

impl<const HARMONICS: usize> Default for EdsmVoice<HARMONICS> {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl<const HARMONICS: usize> EdsmVoice<HARMONICS> {
    /// Creates a new [`EdsmVoice`] at `sample_rate` Hz in an idle state.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 384_000.0);
        Self {
            sample_rate: sr,
            pitch_hz: 220.0,
            pitch_smoother: ParameterSmoother::new(sr, 10.0, 220.0),
            phase: 0.0,
            inc: 0.0,
            active_harmonics: 0,
            envs: [PartialEnvelope::new(); HARMONICS],
            phase_skew: [0.0; HARMONICS],
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Number of band-limited harmonics currently active below Nyquist.
    #[inline(always)]
    pub fn active_harmonics(&self) -> usize {
        self.active_harmonics
    }

    /// Current amplitude of partial `index`, or `None` if `index >= HARMONICS`.
    pub fn partial_envelope(&self, index: usize) -> Option<f32> {
        self.envs.get(index).map(|env| env.value())
    }

    #[inline(always)]
    fn apply_pitch_hz(&mut self, p: f32) {
        self.pitch_hz = p;
        self.inc = (p as f64) / (self.sample_rate as f64);

        let nyquist_cap = ((self.sample_rate * 0.49) / p).floor().max(0.0) as usize;
        self.active_harmonics = HARMONICS.min(nyquist_cap);
        for h in self.active_harmonics..HARMONICS {
            self.envs[h].reset();
        }
    }

    /// Updates fundamental pitch in Hz without re-triggering envelopes, updating Nyquist masking.
    pub fn set_pitch_hz(&mut self, pitch_hz: f32) {
        let max_pitch = (self.sample_rate * 0.45).max(1.0);
        let p = sanitize(pitch_hz, 220.0, 1.0, max_pitch);
        self.pitch_smoother.set_target(p);
    }

    /// Triggers a note at `pitch_hz` with spectral `brightness_skew` (`0.0..=0.8`).
    pub fn note_on(&mut self, pitch_hz: f32, brightness_skew: f32) {
        let max_pitch = (self.sample_rate * 0.45).max(1.0);
        let p = sanitize(pitch_hz, 220.0, 1.0, max_pitch);
        self.pitch_smoother.reset(p);
        self.apply_pitch_hz(p);
        let skew = sanitize(brightness_skew, 0.3, 0.0, 0.8);

        for h in 0..self.active_harmonics {
            let ratio = (h + 1) as f32;
            // Higher partials snap fast and decay short; lower partials bloom slowly.
            let atk = 2.0 + (HARMONICS - h) as f32 * 4.5;
            let dec = 45.0 + (HARMONICS - h) as f32 * 90.0;
            let sus = (1.0 / ratio).powf(1.2 - skew);
            self.envs[h].trigger(self.sample_rate, atk, dec, sus);
            self.phase_skew[h] = (h as f32) * 0.35;
        }
        for h in self.active_harmonics..HARMONICS {
            self.envs[h].reset();
            self.phase_skew[h] = 0.0;
        }
    }

    /// Releases all active partials smoothly toward silence (upper partials release faster).
    pub fn note_off(&mut self) {
        for h in 0..HARMONICS {
            let rel = 25.0 + (HARMONICS - h) as f32 * 40.0;
            self.envs[h].release(self.sample_rate, rel);
        }
    }

    /// Resets oscillator phase and all partial envelopes to idle `0.0`.
    pub fn reset(&mut self) {
        self.pitch_smoother.snap();
        self.phase = 0.0;
        self.inc = 0.0;
        self.active_harmonics = 0;
        for env in &mut self.envs {
            env.reset();
        }
        self.phase_skew = [0.0; HARMONICS];
    }

    /// Generates the next synthesized sample.
    #[inline(always)]
    pub fn next_sample(&mut self) -> f32 {
        if self.pitch_smoother.is_smoothing() {
            let p = self.pitch_smoother.process_sample();
            self.apply_pitch_hz(p);
        }
        if HARMONICS == 0 || self.active_harmonics == 0 {
            return 0.0;
        }

        let base = (self.phase as f32) * TAU;
        self.phase += self.inc;
        if self.phase >= 1.0 {
            self.phase -= self.phase.floor();
        }

        let mut out = 0.0f32;
        let norm = 1.0 / (HARMONICS as f32).sqrt();
        for h in 0..self.active_harmonics {
            let env = self.envs[h].next();
            if env > 0.0 {
                let harmonic_num = (h + 1) as f32;
                let phase_offset = self.phase_skew[h] * (1.0 - env);
                out += ((base * harmonic_num) + phase_offset).sin() * env;
            }
        }
        out * norm
    }

    /// Fills `buffer` with synthesized samples in place.
    pub fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.next_sample();
        }
    }
}

impl<const HARMONICS: usize> Processor for EdsmVoice<HARMONICS> {
    #[inline(always)]
    fn process_sample(&mut self, _sample: f32) -> f32 {
        self.next_sample()
    }

    #[inline]
    fn process_block(&mut self, buffer: &mut [f32]) {
        self.process_block(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthesis::utils::rand_utils::Rng;

    fn dft_mag(signal: &[f32], freq_hz: f32, sample_rate: f32) -> f32 {
        let n = signal.len() as f32;
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (i, &x) in signal.iter().enumerate() {
            let phase = TAU * freq_hz * i as f32 / sample_rate;
            re += x * phase.cos();
            im -= x * phase.sin();
        }
        (re * re + im * im).sqrt() / n.max(1.0)
    }

    #[test]
    fn silence_before_note_on_and_zero_harmonics_safe() {
        let mut voice = EdsmVoice::<8>::new(48_000.0);
        for _ in 0..512 {
            assert_eq!(voice.next_sample(), 0.0);
        }

        let mut zero = EdsmVoice::<0>::new(48_000.0);
        zero.note_on(220.0, 0.5);
        assert_eq!(zero.active_harmonics(), 0);
        assert_eq!(zero.next_sample(), 0.0);
        assert!(zero.partial_envelope(0).is_none());
    }

    #[test]
    fn fundamental_pitch_and_envelope_morphing() {
        let sr = 48_000.0;
        let mut dark = EdsmVoice::<8>::new(sr);
        dark.note_on(220.0, 0.0);

        let mut bright = EdsmVoice::<8>::new(sr);
        bright.note_on(220.0, 0.8);

        // After 10 ms (480 samples), top partial (h=7, fast attack) should exceed bottom partial (h=0, slow attack)
        for _ in 0..480 {
            dark.next_sample();
            bright.next_sample();
        }
        let env0_early = dark.partial_envelope(0).unwrap();
        let env7_early = dark.partial_envelope(7).unwrap();
        assert!(
            env7_early > env0_early,
            "upper partial ({env7_early}) should bloom faster than fundamental ({env0_early})"
        );

        // Higher brightness_skew yields higher sustained upper partial
        for _ in 0..24_000 {
            dark.next_sample();
            bright.next_sample();
        }
        assert!(
            bright.partial_envelope(6).unwrap() > dark.partial_envelope(6).unwrap(),
            "brightness_skew should boost sustained upper partials"
        );

        let mut buf = vec![0.0f32; 4096];
        bright.process_block(&mut buf);
        let fund_mag = dft_mag(&buf, 220.0, sr);
        let off_mag = dft_mag(&buf, 275.0, sr);
        assert!(fund_mag > off_mag * 5.0, "expected strong 220 Hz fundamental ({fund_mag} vs {off_mag})");
    }

    #[test]
    fn nyquist_band_limiting_suppresses_aliasing() {
        let sr = 48_000.0;
        let mut voice = EdsmVoice::<16>::new(sr);
        voice.note_on(6_000.0, 0.5);
        // 0.49 * 48000 / 6000 = 3.92 -> 3 active harmonics (6, 12, 18 kHz)
        assert_eq!(voice.active_harmonics(), 3);
        for h in 3..16 {
            assert_eq!(voice.partial_envelope(h).unwrap(), 0.0);
        }
    }

    #[test]
    fn note_off_releases_to_silence_without_denormals() {
        let sr = 48_000.0;
        let mut voice = EdsmVoice::<8>::new(sr);
        voice.note_on(220.0, 0.5);
        for _ in 0..4096 {
            voice.next_sample();
        }
        voice.note_off();
        for _ in 0..300_000 {
            let s = voice.next_sample();
            assert!(s.is_finite());
        }
        let tail = voice.next_sample();
        assert!(tail.abs() < 1e-6, "expected silence after release, got {tail}");
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut voice = EdsmVoice::<8>::new(f32::NAN);
        assert_eq!(voice.sample_rate(), 48_000.0);
        voice.note_on(f32::INFINITY, f32::NAN);
        for _ in 0..1024 {
            assert!(voice.next_sample().is_finite());
        }
        voice.set_pitch_hz(-500.0);
        voice.note_on(0.0, 100.0);
        for _ in 0..1024 {
            assert!(voice.next_sample().is_finite());
        }

        let mut env = PartialEnvelope::new();
        env.trigger(f32::NAN, f32::NEG_INFINITY, f32::INFINITY, f32::NAN);
        for _ in 0..512 {
            let v = env.next();
            assert!(v.is_finite() && (0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn randomized_robustness() {
        let sr = 44_100.0;
        let mut voice = EdsmVoice::<12>::new(sr);
        let mut rng = Rng::new(0xED50_1234_5678_9ABC);
        voice.note_on(110.0, 0.4);

        for i in 0..20_000 {
            if i % 1024 == 0 {
                let p = rng.next_f32_range(40.0, 4_000.0);
                let skew = rng.next_f32_range(0.0, 0.8);
                voice.note_on(p, skew);
            } else if i % 1024 == 768 {
                voice.note_off();
            }
            let s = voice.next_sample();
            assert!(s.is_finite());
            assert!(s.abs() <= 4.0, "output out of expected bounds: {s}");
        }
    }
}
