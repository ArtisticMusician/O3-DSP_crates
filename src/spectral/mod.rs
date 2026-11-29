//! Real-time, zero-allocation STFT spectral processors, source separation, and phase vocoding.

pub mod hpss;
pub mod phase_vocoder;
pub mod spectral_blur;
pub mod spectral_compressor;
pub mod spectral_delay;
pub mod spectral_gate_expander;
pub mod spectral_noise_reducer;

pub use hpss::{HpssMonitorMode, HpssOutput, HpssSeparator};
pub use phase_vocoder::{
    PhaseLockMode, PhaseVocoderEngine, VocoderBlockResult, DEFAULT_VOCODER_FFT_SIZE,
    MAX_VOCODER_RATIO, MIN_VOCODER_RATIO,
};
pub use spectral_blur::{BlurPhaseMode, SpectralBlur};
pub use spectral_compressor::{SpectralBandMode, SpectralCompressor};
pub use spectral_delay::{DelayTiltCurve, SpectralDelay};
pub use spectral_gate_expander::SpectralGateExpander;
pub use spectral_noise_reducer::SpectralNoiseReducer;
