//! Physical modeling building blocks: modal resonator banks and bidirectional waveguides.

pub mod modal_resonator_bank;
pub mod waveguide_blocks;

pub use modal_resonator_bank::{
    ModalPartialConfig, ModalPreset, ModalResonatorBank, MAX_MODAL_PARTIALS,
};
pub use waveguide_blocks::{
    BowFrictionTable, BrassLipResonator, DispersionAllpassChain, ReedPressureCurve,
    ScatteringJunction, ThreePortJunction, WaveguideExcitationBlocks, WaveguideExcitationMode,
    MAX_DISPERSION_STAGES,
};
pub mod nonlinear_modal_bank;

pub mod sympathetic_waveguide;
