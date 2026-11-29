//! Real-time, zero-allocation modulation routing and control matrices.

pub mod mod_matrix;

pub use mod_matrix::{
    eval_curve, DestinationConfig, ModCurve, ModPolarity, ModRate, ModSlot, ModulationMatrix,
    MAX_MOD_DESTINATIONS, MAX_MOD_SLOTS, MAX_MOD_SOURCES,
};
