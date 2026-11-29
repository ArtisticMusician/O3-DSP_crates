//! Unconventional "Fringe" DSP filters inspired by aerospace, computer vision,
//! Bayesian target tracking, and analytical spectroscopy.

pub mod bilateral_filter;
pub mod kalman_filter;
pub mod particle_filter;
pub mod savitzky_golay;
pub mod sobel_scharr;
pub mod unique_dsp_rig;

pub use bilateral_filter::{BilateralAudioFilter, BilateralMode};
pub use kalman_filter::{KalmanAudioFilter, KalmanModel, KalmanOutputMode};
pub use particle_filter::{ParticleAudioFilter, ParticleEstimateMode};
pub use savitzky_golay::{
    SavitzkyGolay7Point, SavitzkyGolayFilter, MAX_SG_ORDER, MAX_SG_WINDOW,
};
pub use sobel_scharr::{EdgeOutputMode, GradientOperator, SobelScharrFilter};
pub use unique_dsp_rig::{FringeFilterSelect, UniqueDspRig};
pub mod harmonic_grain_resonator;
pub mod formant_spectral_reverb;
pub mod sub_harmonic_saturator;
pub mod sympathetic_string_network;
