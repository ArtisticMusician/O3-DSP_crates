pub mod lfo;
pub mod morphing_lfo;
pub mod sample_and_hold;
pub mod audio_rate;
pub mod step_sequencer;
pub mod chaos;
pub mod xy_pad;

pub use lfo::LowFrequencyOscillator;
pub use morphing_lfo::{LfoPolarity, MorphingLfo, MorphingLfoShape};
pub use chaos::{ChaosGenerator, ChaosType};
pub use xy_pad::{XYPad, XYPadOutput};
pub use sample_and_hold::SampleAndHold;
pub use audio_rate::{AudioRateModulator, AudioRateWaveform};
pub use step_sequencer::StepSequencer;
pub mod cellular_automata;