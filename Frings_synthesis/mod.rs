pub mod clock_divider;
pub mod edsm_voice;
pub mod formant_wavefolder;
pub mod partial_env;
pub mod phase_osc;
pub mod sigmoid;
pub mod sub_lattice;
pub mod sympathetic_matrix;
pub mod wavefolder;
pub mod waveguide_string;

pub use edsm_voice::EdsmVoice;
pub use formant_wavefolder::FormantWavefolder;
pub use sub_lattice::SubHarmonicLattice;
pub use sympathetic_matrix::SympatheticWaveguide;