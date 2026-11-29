//! Real-time, zero-allocation time-based, glitch, stutter, and live-looping effects.

pub mod glitch_delay;
pub mod live_loop_capture;
pub mod stutter_repeat;
pub mod tape_vinyl_stop;

pub use glitch_delay::{GlitchSliceDelay, MAX_GLITCH_TAPS};
pub use live_loop_capture::{LiveLoopLooper, LoopSpeed, LooperState, MAX_LOOP_LAYERS};
pub use stutter_repeat::StutterRepeatEngine;
pub use tape_vinyl_stop::{InertiaCurve, TapeVinylStop, TransportState};
