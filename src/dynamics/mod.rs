//! Real-time, zero-allocation dynamics and transient separation processors.

pub mod transient_splitter;

pub use transient_splitter::{SplitFrame, SplitterMonitor, StereoSplitFrame, TransientSplitter};
pub mod multiband_transient_designer;
pub mod adaptive_sidechain_ducker;
pub mod auto_gain_stager;
pub mod true_isp_protector;
