//! Proof that all Phase 5 synthesis and filter hot paths perform zero heap
//! allocations after construction.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use o3dsp::synthesis::filters::{
    ConstantQGraphicEq, DynamicAdaptiveFilter, GraphicEqLayout, MorphingSvfBank,
};
use o3dsp::synthesis::oscillators::{
    AdvancedFmSynth, GranularCloudEngine, HammerShape, ScannedSynth, VectorMorphOscillator,
    WaveguideModalInstrument,
};
use o3dsp::synthesis::spectral::AdditivePartialBank;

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

#[test]
fn phase5_synthesis_hot_paths_allocate_nothing() {
    let sr = 48_000.0;
    let mut fm = AdvancedFmSynth::new(sr);
    let mut wg = WaveguideModalInstrument::new(sr);
    let mut scanned = ScannedSynth::new(sr, 64);
    let mut cloud = GranularCloudEngine::new(sr, 500.0);
    let mut vec_osc = VectorMorphOscillator::new(sr);
    let mut additive = AdditivePartialBank::new(sr, 32);

    let seed: Vec<f32> = (0..4_096)
        .map(|i| (std::f32::consts::TAU * 220.0 * i as f32 / sr).sin())
        .collect();
    cloud.load_buffer(&seed);

    let ((), allocations) = allocations_during(|| {
        fm.note_on(220.0, 0.9);
        wg.pluck(0.9, 0.25);
        scanned.strike(0.25, 0.15, 0.8, HammerShape::Gaussian);
        cloud.set_freeze(true);

        for i in 0..2_048 {
            if i == 1_024 {
                fm.note_off();
            }
            let a = fm.next_sample();
            let b = wg.next_sample();
            let c = scanned.next_sample();
            let (dl, dr) = cloud.process_stereo(a * 0.25);
            let e = vec_osc.next_sample();
            let f = additive.next_sample();
            assert!(
                a.is_finite()
                    && b.is_finite()
                    && c.is_finite()
                    && dl.is_finite()
                    && dr.is_finite()
                    && e.is_finite()
                    && f.is_finite()
            );
        }
    });

    assert_eq!(allocations, 0, "Phase 5 synthesis hot paths allocated {allocations} times");
}

#[test]
fn phase5_filter_hot_paths_allocate_nothing() {
    let sr = 48_000.0;
    let mut geq = ConstantQGraphicEq::new(sr, GraphicEqLayout::Iso31Band);
    geq.set_band_gain_db(17, 6.0);
    let mut adaptive = DynamicAdaptiveFilter::new(sr);
    let mut svf_bank = MorphingSvfBank::new(sr, 8);

    let ((), allocations) = allocations_during(|| {
        for i in 0..4_096 {
            let x = (std::f32::consts::TAU * 440.0 * i as f32 / sr).sin();
            let y1 = geq.process_sample(x);
            let y2 = adaptive.process_sample(y1);
            let y3 = svf_bank.process_sample(y2);
            assert!(y3.is_finite());
        }
    });

    assert_eq!(allocations, 0, "Phase 5 filter hot paths allocated {allocations} times");
}
