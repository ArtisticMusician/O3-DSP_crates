//! Real-time, zero-allocation nonlinear distortion and waveshaping processors.

pub mod adaptive_distortion;
pub mod chebyshev_waveshaper;
pub mod digital_artifacts;
pub mod dynamic_waveshaper;
pub mod multi_stage_waveshaper;

pub use adaptive_distortion::{AdaptiveDistortion, AdaptiveSatCurve};
pub use chebyshev_waveshaper::{
    chebyshev_eval, ChebyshevWaveshaper, InputBoundMode, MAX_HARMONIC,
};
pub use dynamic_waveshaper::{DynamicWaveshaper, MorphSource, TransferCurve};
pub use multi_stage_waveshaper::{
    MultiStageWaveshaper, StageConfig, StageCurve, MAX_SHAPER_STAGES,
};
pub mod serge_wave_multiplier;
