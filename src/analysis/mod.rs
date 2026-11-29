//! Real-time audio analysis, feature extraction, onset classification, structural segmentation,
//! and audio similarity matching.

pub mod audio_similarity;
pub mod onset_classifier;
pub mod spectral_timbre;
pub mod structural_segmenter;

pub use audio_similarity::{
    AudioDescriptor, AudioSimilarityMatcher, DistanceMetric, MatchResult, DEFAULT_MEL_BANDS,
    DEFAULT_NUM_MFCC, MAX_MFCC_COEFFS,
};
pub use onset_classifier::{ClassifiedOnset, OnsetClassifier, OnsetType};
pub use spectral_timbre::{SpectralTimbreExtractor, TimbreFeatures};
pub use structural_segmenter::{SegmentEvent, StructuralSegmenter};
pub mod chord_key_estimator;
pub mod beat_downbeat_tracker;
pub mod predominant_melody;
