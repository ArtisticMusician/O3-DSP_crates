//! Proof that the convolution hot paths do not touch the heap.
//!
//! The crate promises zero allocation after construction. This test installs the same counting
//! allocator used by `tests/no_alloc.rs` and drives every convolution engine for long enough to
//! cross many block boundaries.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use o3dsp::synthesis::effects::convolution::{
    Convolver, ConvolverConfig, ConvolverMode, DirectConvolver, HybridConvolver, ImpulseResponse,
    PartitionedConvolver, StereoConvolver, TrueStereoConvolver,
};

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

fn test_ir(len: usize) -> Vec<f32> {
    (0..len)
        .map(|index| (index as f32 * 0.07).sin() * 0.25)
        .collect()
}

#[test]
fn direct_convolver_allocates_nothing_while_processing() {
    let ir = test_ir(128);
    let input: Vec<f32> = (0..4_096).map(|index| (index as f32 * 0.11).sin()).collect();
    let mut output = vec![0.0; input.len()];
    let mut convolver = DirectConvolver::new(&ir);

    for index in 0..input.len() {
        convolver.process_sample(input[index]);
    }

    let ((), allocations) = allocations_during(|| {
        convolver.process_block(&input, &mut output);
    });

    assert!(output.iter().all(|sample| sample.is_finite()));
    assert_eq!(
        allocations, 0,
        "DirectConvolver hit the heap {allocations} times on the audio path"
    );
}

#[test]
fn partitioned_convolver_allocates_nothing_while_processing() {
    let ir = test_ir(1_024);
    let input: Vec<f32> = (0..8_192).map(|index| (index as f32 * 0.05).sin()).collect();
    let mut output = vec![0.0; input.len()];
    let mut convolver = PartitionedConvolver::new(&ir, 128);

    for index in 0..input.len() {
        convolver.process_sample(input[index]);
    }

    let ((), allocations) = allocations_during(|| {
        convolver.process_block(&input, &mut output);
    });

    assert!(output.iter().all(|sample| sample.is_finite()));
    assert_eq!(
        allocations, 0,
        "PartitionedConvolver hit the heap {allocations} times on the audio path"
    );
}

#[test]
fn hybrid_convolver_allocates_nothing_while_processing() {
    let ir = test_ir(2_000);
    let input: Vec<f32> = (0..8_192).map(|index| (index as f32 * 0.09).sin()).collect();
    let mut output = vec![0.0; input.len()];
    let mut convolver = HybridConvolver::new(&ir, 128);

    for index in 0..input.len() {
        convolver.process_sample(input[index]);
    }

    let ((), allocations) = allocations_during(|| {
        convolver.process_block(&input, &mut output);
    });

    assert!(output.iter().all(|sample| sample.is_finite()));
    assert_eq!(
        allocations, 0,
        "HybridConvolver hit the heap {allocations} times on the audio path"
    );
}

#[test]
fn convolver_facade_allocates_nothing_while_processing() {
    let ir = test_ir(1_500);
    let input: Vec<f32> = (0..4_096).map(|index| (index as f32 * 0.13).sin()).collect();
    let mut output = vec![0.0; input.len()];
    let mut convolver = Convolver::with_mode(
        &ir,
        ConvolverMode::ZeroLatency { block_size: 256 },
    );

    for index in 0..input.len() {
        convolver.process_sample(input[index]);
    }

    let ((), allocations) = allocations_during(|| {
        convolver.process_block(&input, &mut output);
    });

    assert!(output.iter().all(|sample| sample.is_finite()));
    assert_eq!(
        allocations, 0,
        "Convolver hit the heap {allocations} times on the audio path"
    );
}

#[test]
fn stereo_convolvers_allocate_nothing_while_processing() {
    let left_ir = test_ir(300);
    let right_ir = test_ir(300);
    let left_input: Vec<f32> = (0..2_048).map(|index| (index as f32 * 0.07).sin()).collect();
    let right_input: Vec<f32> = (0..2_048).map(|index| (index as f32 * 0.11).cos()).collect();
    let mut left_output = vec![0.0; left_input.len()];
    let mut right_output = vec![0.0; right_input.len()];

    let config = ConvolverConfig {
        mode: ConvolverMode::ZeroLatency { block_size: 128 },
        ..ConvolverConfig::default()
    };
    let mut stereo = StereoConvolver::with_config(&left_ir, &right_ir, config);

    for index in 0..left_input.len() {
        stereo.process_stereo(left_input[index], right_input[index]);
    }

    let ((), allocations) = allocations_during(|| {
        stereo.process_block(
            &left_input,
            &right_input,
            &mut left_output,
            &mut right_output,
        );
    });

    assert!(left_output.iter().all(|sample| sample.is_finite()));
    assert!(right_output.iter().all(|sample| sample.is_finite()));
    assert_eq!(
        allocations, 0,
        "StereoConvolver hit the heap {allocations} times on the audio path"
    );

    let mut true_stereo = TrueStereoConvolver::with_config(
        &left_ir,
        &right_ir,
        &right_ir,
        &left_ir,
        config,
    );

    for index in 0..left_input.len() {
        true_stereo.process_stereo(left_input[index], right_input[index]);
    }

    let ((), allocations) = allocations_during(|| {
        true_stereo.process_block(
            &left_input,
            &right_input,
            &mut left_output,
            &mut right_output,
        );
    });

    assert_eq!(
        allocations, 0,
        "TrueStereoConvolver hit the heap {allocations} times on the audio path"
    );
}

#[test]
fn same_length_ir_replacement_allocates_nothing() {
    let ir = test_ir(512);
    let replacement = test_ir(512);
    let mut convolver = PartitionedConvolver::new(&ir, 128);

    let (result, allocations) = allocations_during(|| convolver.set_ir(&replacement));

    assert!(result.is_ok());
    assert_eq!(
        allocations, 0,
        "set_ir reallocated {allocations} times for a same-length IR"
    );
}

#[test]
fn impulse_response_preparation_allocates_nothing() {
    let mut ir = ImpulseResponse::from_slice(&test_ir(1_024));

    let ((), allocations) = allocations_during(|| {
        ir.normalize_peak(1.0);
        ir.trim_silence(1e-6);
        ir.fade_in(32);
        ir.fade_out(32);
        ir.remove_dc();
        let _ = ir.peak();
        let _ = ir.energy();
        let _ = ir.rms();
        let _ = ir.validate();
    });

    assert_eq!(
        allocations, 0,
        "ImpulseResponse preparation hit the heap {allocations} times"
    );
}
