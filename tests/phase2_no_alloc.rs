//! Proof that all Phase 2 saturation, dynamics, dynamic EQ, and spatial hot paths
//! perform zero heap allocations after construction.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use o3dsp::synthesis::compressors::{
    Expander, ExpanderMode, ParallelCompressor, StereoParallelBlend, UpwardCompressor,
};
use o3dsp::synthesis::effects::{
    AsymmetricWaveshaper, BinauralPanner, Clipper, DiodeClipper, HaasSpatializer, Oversampler,
    OversamplingFactor, StereoImager, TapeSaturator, TubeSaturator,
};
use o3dsp::synthesis::filters::DynamicEq;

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
fn saturation_and_clipper_hot_paths_allocate_nothing() {
    let samples = input(4_096);
    let mut os = Oversampler::new(OversamplingFactor::X8);
    let mut clipper = Clipper::with_oversampling(48_000.0, OversamplingFactor::X4);
    let mut tube = TubeSaturator::new(48_000.0);
    let mut tape = TapeSaturator::new(48_000.0);
    tape.set_wow_depth(0.5);
    let mut diode = DiodeClipper::new(48_000.0);
    let mut asym = AsymmetricWaveshaper::new(48_000.0);

    let ((), allocations) = allocations_during(|| {
        for &s in &samples {
            assert!(os.process_sample(s, |x| x.tanh()).is_finite());
            assert!(clipper.process(s).is_finite());
            assert!(tube.process(s).is_finite());
            assert!(tape.process(s).is_finite());
            assert!(diode.process(s).is_finite());
            assert!(asym.process(s).is_finite());
        }
    });

    assert_eq!(allocations, 0, "saturation hot paths allocated {allocations} times");
}

#[test]
fn dynamics_and_dynamic_eq_hot_paths_allocate_nothing() {
    let left = input(4_096);
    let right = input(4_096);
    let mut upward = UpwardCompressor::new(48_000.0);
    let mut expander = Expander::new(48_000.0, ExpanderMode::Upward);
    let mut parallel = ParallelCompressor::new_york_preset(48_000.0);
    let mut blend = StereoParallelBlend::new(48_000.0, 64);
    blend.set_latency_samples(16);
    let mut eq = DynamicEq::new(48_000.0, 8);

    let ((), allocations) = allocations_during(|| {
        for i in 0..left.len() {
            let (l, r) = (left[i], right[i]);
            let (ul, ur) = upward.process_sample(l, r);
            let (el, er) = expander.process_sample(ul, ur);
            let (pl, pr) = parallel.process_sample(el, er);
            let (bl, br) = blend.process_sample_with(pl, pr, |a, b| (a * 0.8, b * 0.8));
            let (ql, qr) = eq.process_sample(bl, br);
            assert!(ql.is_finite() && qr.is_finite());
        }
    });

    assert_eq!(allocations, 0, "dynamics/EQ hot paths allocated {allocations} times");
}

#[test]
fn spatial_hot_paths_allocate_nothing() {
    let left = input(4_096);
    let right = input(4_096);
    let mut imager = StereoImager::new(48_000.0);
    imager.set_mono_safe(true);
    let mut haas = HaasSpatializer::new(48_000.0);
    let mut panner = BinauralPanner::new(48_000.0);
    panner.set_azimuth_deg(45.0);
    panner.set_elevation_deg(15.0);

    let ((), allocations) = allocations_during(|| {
        for i in 0..left.len() {
            let (il, ir) = imager.process_stereo(left[i], right[i]);
            let (hl, hr) = haas.process_stereo(il, ir);
            let (bl, br) = panner.process_stereo(hl, hr);
            assert!(bl.is_finite() && br.is_finite());
        }
    });

    assert_eq!(allocations, 0, "spatial hot paths allocated {allocations} times");
}
