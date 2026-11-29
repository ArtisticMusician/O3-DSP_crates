//! Real-time, zero-allocation 3D spatial audio, Ambisonics, and room simulation processors.

pub mod ambisonics;
pub mod object_panner;
pub mod room_simulator;

pub use ambisonics::{
    evaluate_sn3d_harmonics, AmbisonicsCodec, AmbisonicsOrder, DecoderMode, SpeakerArrayPreset,
    SpeakerDirection, MAX_AMBISONIC_CHANNELS, MAX_AMBISONIC_SPEAKERS,
};
pub use object_panner::{ObjectSpatialPanner, SpeakerLayout, MAX_LAYOUT_CHANNELS};
pub use room_simulator::{RoomSimulator, NUM_EARLY_TAPS};
pub mod doppler_motion;
pub mod early_reflections;
