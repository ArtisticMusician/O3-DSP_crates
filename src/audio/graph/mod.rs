//! Audio routing graph utilities including Plugin Delay Compensation (PDC).

pub mod pdc_graph_walker;

pub use pdc_graph_walker::{
    GraphLatencyCompensator, PdcCompilationReport, PdcEdgePlan, PdcGraphError, StereoPdcDelayLine,
    MAX_PDC_INPUT_SLOTS,
};
