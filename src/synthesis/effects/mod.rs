pub mod advanced_fdn;
pub mod asymmetric_waveshaper;
pub mod auto_pan;
pub mod binaural_panner;
pub mod bitcrusher;
pub mod chorus;
pub mod chorus_flanger;
pub mod clipper;
pub mod convolution;
pub mod delay;
pub mod diffusion_network;
pub mod diode_clipper;
pub mod formant_shifter;
pub mod freeze_delay;
pub mod frequency_shifter;
pub mod granular_delay;
pub mod haas_spatializer;
pub mod mid_side;
pub mod multitap_delay;
pub mod oversampler;
pub mod phase_shifter;
pub mod pitch_shifter;
pub mod plate_reverb;
pub mod reverb_fdn;
pub mod reverse_delay;
pub mod ring_modulator;
pub mod rotary_speaker;
pub mod saturation;
pub mod schroeder_reverb;
pub mod spectral_freeze;
pub mod spring_reverb;
pub mod stereo_imager;
pub mod stereo_width;
pub mod tape_delay;
pub mod tape_saturator;
pub mod time_stretcher;
pub mod tremolo;
pub mod tube_saturator;
pub mod vibrato;
pub mod vocoder;
pub mod wavefolder;

mod spectral_envelope;
mod stft_engine;

pub use advanced_fdn::{AdvancedFdn, FdnMatrix};
pub use asymmetric_waveshaper::{AsymmetricCurve, AsymmetricWaveshaper};
pub use auto_pan::{AutoPan, AutoPanShape, PanLaw};
pub use binaural_panner::BinauralPanner;
pub use bitcrusher::Bitcrusher;
pub use chorus::Chorus;
pub use chorus_flanger::ChorusFlanger;
pub use clipper::{Clipper, ClipperMode};
pub use convolution::{
    Convolver, ConvolverConfig, ConvolverError, ConvolverKind, ConvolverMode, DirectConvolver,
    HybridConvolver, ImpulseResponse, PartitionedConvolver, StereoConvolver, TrueStereoConvolver,
};
pub use delay::MonoFeedbackDelay;
pub use diffusion_network::{DiffusionNetwork, MAX_DIFFUSION_STAGES};
pub use diode_clipper::{DiodeClipper, DiodeTopology, DiodeType};
pub use formant_shifter::FormantShifter;
pub use freeze_delay::FreezeDelay;
pub use frequency_shifter::{FrequencyShifter, SidebandMode};
pub use granular_delay::{GranularDelay, MAX_GRAIN_VOICES};
pub use haas_spatializer::{HaasSide, HaasSpatializer};
pub use mid_side::{MidSideCodec, MidSideCompressor, MidSideFrame, MidSideProcessor};
pub use multitap_delay::{DelayRouting, DelayTap, MultiTapDelay, MAX_DELAY_TAPS};
pub use oversampler::{Oversampler, OversamplingFactor};
pub use phase_shifter::{Phaser, PhaserModulation};
pub use pitch_shifter::PitchShifter;
pub use plate_reverb::PlateReverb;
pub use reverb_fdn::ReverbFdn;
pub use reverse_delay::ReverseDelay;
pub use ring_modulator::{CarrierShape, RingModulator};
pub use rotary_speaker::{RotarySpeaker, RotarySpeed};
pub use saturation::{Saturation, SaturationMode};
pub use schroeder_reverb::SchroederReverb;
pub use spectral_freeze::SpectralFreeze;
pub use spring_reverb::SpringReverb;
pub use stereo_imager::StereoImager;
pub use stereo_width::StereoWidth;
pub use tape_delay::TapeDelay;
pub use tape_saturator::{TapeSaturator, TapeSpeed};
pub use time_stretcher::{StretchBlock, TimeStretcher};
pub use tremolo::{Tremolo, TremoloMode, TremoloWaveform};
pub use tube_saturator::{TubeSaturator, TubeTopology};
pub use vibrato::{Vibrato, VibratoWaveform};
pub use vocoder::{Vocoder, MAX_VOCODER_BANDS};
pub use wavefolder::{Wavefolder, WavefolderType};

use crate::synthesis::utils::Processor;

/// One mono effect, selected at runtime.
///
/// The same role `FilterModule` and `OscillatorModule` play for their families: one type the
/// routing code can hold without knowing which effect it is. Every effect here takes and returns a
/// single sample, which is what lets two of them sit behind a stereo stage.
///
/// The stereo-only effects (`ReverbFdn`, `ChorusFlanger`, `StereoWidth`) are not variants here
/// because they need both channels at once; they have [`StereoEffectModule`].
#[derive(Debug, Clone)]
pub enum EffectModule {
    Bitcrusher(Bitcrusher),
    Chorus(Chorus),
    Delay(MonoFeedbackDelay),
    Phaser(Phaser),
    RingModulator(RingModulator),
    Saturation(Saturation),
    SchroederReverb(SchroederReverb),
    Wavefolder(Wavefolder),
}

impl Processor for EffectModule {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        match self {
            EffectModule::Bitcrusher(effect) => effect.process(sample),
            EffectModule::Chorus(effect) => effect.process_sample(sample),
            EffectModule::Delay(effect) => effect.process_sample(sample),
            EffectModule::Phaser(effect) => effect.process_sample(sample),
            EffectModule::RingModulator(effect) => effect.process(sample),
            EffectModule::Saturation(effect) => effect.process_sample(sample),
            EffectModule::SchroederReverb(effect) => effect.process_sample(sample),
            EffectModule::Wavefolder(effect) => effect.process_sample(sample),
        }
    }
}

/// One effect that only exists as a stereo pair.
#[derive(Debug, Clone)]
pub enum StereoEffectModule {
    ChorusFlanger(ChorusFlanger),
    ReverbFdn(ReverbFdn),
    StereoWidth(StereoWidth),
}

impl StereoEffectModule {
    #[inline(always)]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        match self {
            StereoEffectModule::ChorusFlanger(effect) => effect.process(left, right),
            StereoEffectModule::ReverbFdn(effect) => effect.process(left, right),
            StereoEffectModule::StereoWidth(effect) => effect.process_stereo(left, right),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(buffer: &[f32]) -> f32 {
        (buffer.iter().map(|s| s * s).sum::<f32>() / buffer.len() as f32).sqrt()
    }

    fn drive(effect: &mut EffectModule, samples: usize) -> Vec<f32> {
        (0..samples)
            .map(|index| {
                let t = index as f32 / 48_000.0;
                effect.process_sample((std::f32::consts::TAU * 220.0 * t).sin() * 0.5)
            })
            .collect()
    }

    #[test]
    fn every_mono_variant_passes_audio_without_producing_silence_or_nan() {
        let modules = || {
            vec![
                EffectModule::Bitcrusher(Bitcrusher::new(48_000.0)),
                EffectModule::Chorus(Chorus::new(48_000.0)),
                EffectModule::Delay(MonoFeedbackDelay::new(48_000.0, 250.0)),
                EffectModule::Phaser(Phaser::new(48_000.0, 4)),
                EffectModule::RingModulator(RingModulator::new(48_000.0)),
                EffectModule::Saturation(Saturation::new()),
                EffectModule::SchroederReverb(SchroederReverb::new(48_000.0)),
                EffectModule::Wavefolder(Wavefolder::new(48_000.0, 2.0, WavefolderType::Sine)),
            ]
        };

        for mut effect in modules() {
            let output = drive(&mut effect, 4_800);

            assert!(
                output.iter().all(|sample| sample.is_finite()),
                "an effect variant produced a non-finite sample"
            );
            assert!(rms(&output) > 1e-4, "an effect variant produced silence");
        }
    }

    #[test]
    fn every_stereo_variant_takes_and_returns_two_channels() {
        let mut modules = vec![
            StereoEffectModule::ChorusFlanger(ChorusFlanger::new(48_000.0)),
            StereoEffectModule::ReverbFdn(ReverbFdn::new(48_000.0)),
            StereoEffectModule::StereoWidth(StereoWidth::new(48_000.0)),
        ];

        for effect in modules.iter_mut() {
            let (left, right) = effect.process_stereo(0.5, -0.5);
            assert!(left.is_finite() && right.is_finite(), "non-finite stereo output");
        }
    }
}
pub mod chaotic_fdn;
pub mod dispersion_network;

pub mod transient_tape_drift;
