//! Proof that the new spectral, multiband, sidechain and mid/side hot paths are allocation-free.
//!
//! The crate promises zero allocation after construction. This test installs the same counting
//! allocator used by `tests/no_alloc.rs` and drives every new processor long enough to cross many
//! internal block and frame boundaries.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use o3dsp::synthesis::compressors::{MultibandCompressor, SidechainCompressor, SidechainGate};
use o3dsp::synthesis::effects::{
    FormantShifter, MidSideCodec, MidSideCompressor, MidSideProcessor, PitchShifter, TimeStretcher,
};
use o3dsp::synthesis::utils::Processor;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during<T>(body: impl FnOnce() -> T) -> (T, usize) {
    ALLOCATIONS.with(|count| count.set(0));
    let value = body();
    (value, ALLOCATIONS.with(|count| count.get()))
}

fn input(length: usize) -> Vec<f32> {
    (0..length)
        .map(|index| {
            let time = index as f32 / 48_000.0;
            (std::f32::consts::TAU * 220.0 * time).sin() * 0.5
                + (std::f32::consts::TAU * 3_000.0 * time).sin() * 0.2
        })
        .collect()
}

#[test]
fn pitch_shifter_allocates_nothing_while_processing() {
    let samples = input(16_384);
    let mut shifter = PitchShifter::new(48_000.0);
    shifter.set_semitones(7.0);

    for &sample in &samples {
        shifter.process_sample(sample);
    }

    let ((), allocations) = allocations_during(|| {
        let mut peak = 0.0f32;
        for &sample in &samples {
            peak = peak.max(shifter.process_sample(sample).abs());
        }
        assert!(peak.is_finite());
    });

    assert_eq!(
        allocations, 0,
        "PitchShifter hit the heap {allocations} times on the audio path"
    );
}

#[test]
fn formant_shifter_allocates_nothing_while_processing() {
    let samples = input(16_384);
    let mut shifter = FormantShifter::new(48_000.0);
    shifter.set_shift(1.5);

    for &sample in &samples {
        shifter.process_sample(sample);
    }

    let ((), allocations) = allocations_during(|| {
        let mut peak = 0.0f32;
        for &sample in &samples {
            peak = peak.max(shifter.process_sample(sample).abs());
        }
        assert!(peak.is_finite());
    });

    assert_eq!(
        allocations, 0,
        "FormantShifter hit the heap {allocations} times on the audio path"
    );
}

#[test]
fn time_stretcher_allocates_nothing_while_processing() {
    let samples = input(8_192);
    let mut output = vec![0.0; 16_384];
    let mut stretcher = TimeStretcher::new(48_000.0);
    stretcher.set_stretch(1.5);

    // Warm the engine up so the measured call starts with full internal history.
    let _ = stretcher.process_block(&samples, &mut output);
    let _ = stretcher.process_block(&samples, &mut output);

    let ((), allocations) = allocations_during(|| {
        let mut consumed = 0;
        for _ in 0..64 {
            let block = stretcher.process_block(&samples[consumed..], &mut output);
            consumed = (consumed + block.consumed).min(samples.len());
            assert!(output.iter().all(|sample| sample.is_finite()));
        }
    });

    assert_eq!(
        allocations, 0,
        "TimeStretcher hit the heap {allocations} times on the audio path"
    );
}

#[test]
fn multiband_compressor_allocates_nothing_while_processing() {
    let left = input(8_192);
    let right = input(8_192);
    let mut compressor = MultibandCompressor::new(48_000.0, 4);

    for index in 0..left.len() {
        compressor.process_sample(left[index], right[index]);
    }

    let ((), allocations) = allocations_during(|| {
        for index in 0..left.len() {
            let (l, r) = compressor.process_sample(left[index], right[index]);
            assert!(l.is_finite() && r.is_finite());
        }
    });

    assert_eq!(
        allocations, 0,
        "MultibandCompressor hit the heap {allocations} times on the audio path"
    );
}

#[test]
fn sidechain_processors_allocate_nothing_while_processing() {
    let main = input(8_192);
    let key = input(8_192);
    let mut compressor = SidechainCompressor::new(48_000.0);
    let mut gate = SidechainGate::new(48_000.0);

    for index in 0..main.len() {
        compressor.process_sample_mono(main[index], key[index]);
        gate.process_sample_mono(main[index], key[index]);
    }

    let ((), allocations) = allocations_during(|| {
        for index in 0..main.len() {
            let compressed = compressor.process_sample_mono(main[index], key[index]);
            let gated = gate.process_sample_mono(main[index], key[index]);
            assert!(compressed.is_finite() && gated.is_finite());
        }
    });

    assert_eq!(
        allocations, 0,
        "sidechain processors hit the heap {allocations} times on the audio path"
    );
}

#[test]
fn mid_side_layers_allocate_nothing_while_processing() {
    let left = input(8_192);
    let right = input(8_192);
    let mut mid = vec![0.0; left.len()];
    let mut side = vec![0.0; left.len()];
    let mut decoded_left = vec![0.0; left.len()];
    let mut decoded_right = vec![0.0; left.len()];
    let codec = MidSideCodec::new();

    let mut processor = MidSideProcessor::new(48_000.0);
    processor.set_gains_db(3.0, -3.0);
    let mut compressor = MidSideCompressor::new(48_000.0);
    compressor.set_all_thresholds_db(-30.0);

    for index in 0..left.len() {
        processor.process_stereo(left[index], right[index]);
        compressor.process_sample(left[index], right[index]);
    }

    let ((), allocations) = allocations_during(|| {
        codec.encode_block(&left, &right, &mut mid, &mut side);
        for index in 0..left.len() {
            let (l, r) = processor.process_stereo(left[index], right[index]);
            assert!(l.is_finite() && r.is_finite());
            let (l, r) = compressor.process_sample(left[index], right[index]);
            assert!(l.is_finite() && r.is_finite());
        }
        codec.decode_block(&mid, &side, &mut decoded_left, &mut decoded_right);
    });

    assert_eq!(
        allocations, 0,
        "the mid/side layers hit the heap {allocations} times on the audio path"
    );
}
