//! Sample-by-sample processing and chains of processors.
//!
//! A chain is built with [`Processor::then`], which places the next stage after the one it is
//! called on: `saturation.then(clipper).then(delay)`. The stages are held by type, so the whole
//! chain is one value that runs in order with no trait objects, no heap allocation while playing,
//! and no sample carried between stages by hand.
//!
//! ```
//! use o3dsp::synthesis::effects::{Clipper, MonoFeedbackDelay, Saturation};
//! use o3dsp::synthesis::utils::Processor;
//!
//! let mut chain = Saturation::new()
//!     .then(Clipper::new(48_000.0))
//!     .then(MonoFeedbackDelay::new(48_000.0, 20.0));
//!
//! let mut buffer = vec![0.0f32; 256];
//! chain.process_block(&mut buffer);
//! ```

/// A trait for processing audio sample-by-sample and block-by-block.
pub trait Processor {
    /// Process a single sample.
    fn process_sample(&mut self, sample: f32) -> f32;

    /// Process a block of samples in-place.
    fn process_block(&mut self, buffer: &mut [f32]) {
        for sample in buffer.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }

    /// Put `next` after `self`, returning the pair as one processor.
    ///
    /// Repeat this to build a longer chain: each call adds one stage and keeps the whole chain a
    /// single value, so a finished chain is driven with one `process_sample` or `process_block`
    /// call instead of a sample variable passed stage to stage. The stages keep their own types,
    /// so nothing is reached through a trait object and nothing is allocated while playing.
    #[inline(always)]
    fn then<N: Processor>(self, next: N) -> ProcessorChain<Self, N>
    where
        Self: Sized,
    {
        ProcessorChain::new(self, next)
    }
}

/// A sequential chain of processors.
pub struct ProcessorChain<P1: Processor, P2: Processor> {
    pub p1: P1,
    pub p2: P2,
}

impl<P1: Processor, P2: Processor> ProcessorChain<P1, P2> {
    pub fn new(p1: P1, p2: P2) -> Self {
        Self { p1, p2 }
    }
}

impl<P1: Processor, P2: Processor> Processor for ProcessorChain<P1, P2> {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let intermediate = self.p1.process_sample(sample);
        self.p2.process_sample(intermediate)
    }

    #[inline]
    fn process_block(&mut self, buffer: &mut [f32]) {
        self.p1.process_block(buffer);
        self.p2.process_block(buffer);
    }
}

/// A parallel combination of processors (mixes their outputs).
pub struct ParallelProcessor<P1: Processor, P2: Processor> {
    pub p1: P1,
    pub p2: P2,
    pub mix: f32, // 0.0 to 1.0 mix factor? Or just sum. Let's do simple sum.
}

impl<P1: Processor, P2: Processor> ParallelProcessor<P1, P2> {
    pub fn new(p1: P1, p2: P2) -> Self {
        Self { p1, p2, mix: 0.5 }
    }
}

impl<P1: Processor, P2: Processor> Processor for ParallelProcessor<P1, P2> {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        let out1 = self.p1.process_sample(sample);
        let out2 = self.p2.process_sample(sample);
        out1 * self.mix + out2 * (1.0 - self.mix)
    }

    // Default process_block will fall back to process_sample which is okay,
    // but we can optimize it if we want.
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthesis::effects::{
        AsymmetricWaveshaper, Bitcrusher, Clipper, DiodeClipper, FrequencyShifter,
        MonoFeedbackDelay, Phaser, RingModulator, Saturation, SchroederReverb, TapeSaturator,
        WavefolderType,
        Tremolo, TubeSaturator, Vibrato, Wavefolder,
    };

    const SAMPLE_RATE: f32 = 48_000.0;

    /// Gain stage written outside the crate's own effects, to prove any processor can join.
    struct Gain(f32);

    impl Processor for Gain {
        fn process_sample(&mut self, sample: f32) -> f32 {
            sample * self.0
        }
    }

    /// Offset stage, also written here rather than taken from the crate.
    struct Offset(f32);

    impl Processor for Offset {
        fn process_sample(&mut self, sample: f32) -> f32 {
            sample + self.0
        }
    }

    #[test]
    fn stages_run_in_the_order_they_were_added() {
        let mut gained_first = Gain(2.0).then(Offset(1.0));
        assert_eq!(gained_first.process_sample(1.0), 3.0, "expected (1 * 2) + 1");

        let mut offset_first = Offset(1.0).then(Gain(2.0));
        assert_eq!(offset_first.process_sample(1.0), 4.0, "expected (1 + 1) * 2");
    }

    #[test]
    fn ten_effects_chain_with_no_manual_buffers() {
        let mut chain = Saturation::new()
            .then(Clipper::new(SAMPLE_RATE))
            .then(TubeSaturator::new(SAMPLE_RATE))
            .then(TapeSaturator::new(SAMPLE_RATE))
            .then(DiodeClipper::new(SAMPLE_RATE))
            .then(AsymmetricWaveshaper::new(SAMPLE_RATE))
            .then(Tremolo::new(SAMPLE_RATE))
            .then(Vibrato::new(SAMPLE_RATE))
            .then(FrequencyShifter::new(SAMPLE_RATE))
            .then(MonoFeedbackDelay::new(SAMPLE_RATE, 20.0))
            .then(SchroederReverb::new(SAMPLE_RATE));

        let mut buffer: Vec<f32> = (0..SAMPLE_RATE as usize)
            .map(|index| {
                let phase = index as f32 / SAMPLE_RATE * 440.0 * crate::TWO_PI;
                phase.sin() * 0.5
            })
            .collect();

        chain.process_block(&mut buffer);

        assert!(
            buffer.iter().all(|sample| sample.is_finite()),
            "a chained stage produced a non-finite sample"
        );
        assert!(
            buffer.iter().any(|sample| sample.abs() > 1e-6),
            "ten chained effects silenced the signal completely"
        );
    }

    #[test]
    fn a_chain_can_hold_processors_from_outside_the_crate() {
        let mut chain = Gain(0.5)
            .then(Saturation::new())
            .then(Offset(-0.25))
            .then(Clipper::new(SAMPLE_RATE));

        let output = chain.process_sample(0.8);
        assert!(output.is_finite());
        assert!(output.abs() <= 1.0, "the clipper stage let {output} through");
    }

    #[test]
    fn mono_effects_that_only_had_their_own_method_also_chain() {
        let mut chain = Wavefolder::new(SAMPLE_RATE, 0.4, WavefolderType::Sine)
            .then(Bitcrusher::new(SAMPLE_RATE))
            .then(RingModulator::new(SAMPLE_RATE))
            .then(Phaser::new(SAMPLE_RATE, 6));

        let mut buffer: Vec<f32> = (0..1_000)
            .map(|index| ((index as f32) * 0.02).sin() * 0.5)
            .collect();
        chain.process_block(&mut buffer);

        assert!(buffer.iter().all(|sample| sample.is_finite()));
        assert!(buffer.iter().any(|sample| sample.abs() > 1e-6));
    }

    #[test]
    fn the_block_path_matches_the_sample_path() {
        let build = || {
            Saturation::new()
                .then(Tremolo::new(SAMPLE_RATE))
                .then(MonoFeedbackDelay::new(SAMPLE_RATE, 15.0))
        };

        let input: Vec<f32> = (0..2_000)
            .map(|index| ((index as f32) * 0.01).sin() * 0.4)
            .collect();

        let mut by_block = build();
        let mut block_output = input.clone();
        by_block.process_block(&mut block_output);

        let mut by_sample = build();
        let sample_output: Vec<f32> = input
            .iter()
            .map(|&sample| by_sample.process_sample(sample))
            .collect();

        for (index, (block, sample)) in block_output.iter().zip(&sample_output).enumerate() {
            assert_eq!(
                block, sample,
                "block and sample paths disagreed at sample {index}"
            );
        }
    }
}
