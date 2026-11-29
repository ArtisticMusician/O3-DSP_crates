//! Real-time, zero-allocation granular synthesis and pitch-synchronous overlap-add (PSOLA).

pub mod async_granular_cloud;
pub mod psola;

pub use async_granular_cloud::{AsyncGrainWindow, AsyncGranularCloud, MAX_ASYNC_GRAINS};
pub use psola::{PsolaProcessor, MAX_PITCH_MARKS, MAX_PSOLA_GRAINS};
