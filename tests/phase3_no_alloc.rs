//! Proof that all Phase 3 delay, reverb, and modulation hot paths perform zero
//! heap allocations after construction.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use o3dsp::synthesis::effects::{
    AdvancedFdn, AutoPan, DiffusionNetwork, FreezeDelay, GranularDelay, MultiTapDelay,
    PlateReverb, ReverseDelay, RotarySpeaker, SpringReverb, TapeDelay, Tremolo, Vibrato,
};
use o3dsp::synthesis::modulators::MorphingLfo;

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
fn delay_hot_paths_allocate_nothing() {
    let left = input(4_096);
    let right = input(4_096);
    let mut multitap = MultiTapDelay::ping_pong(48_000.0, 120.0, 0.4, 0.5);
    let mut tape = TapeDelay::new(48_000.0, 500.0);
    let mut granular = GranularDelay::new(48_000.0, 500.0);
    let mut reverse = ReverseDelay::new(48_000.0, 500.0);
    let mut freeze = FreezeDelay::new(48_000.0, 500.0);
    freeze.set_freeze(true);

    let ((), allocations) = allocations_during(|| {
        for i in 0..left.len() {
            let (l, r) = (left[i], right[i]);
            let (ml, mr) = multitap.process_stereo(l, r);
            let (tl, tr) = tape.process_stereo(ml, mr);
            let (gl, gr) = granular.process_stereo(tl, tr);
            let (rl, rr) = reverse.process_stereo(gl, gr);
            let (fl, fr) = freeze.process_stereo(rl, rr);
            assert!(fl.is_finite() && fr.is_finite());
        }
    });

    assert_eq!(allocations, 0, "delay hot paths allocated {allocations} times");
}

#[test]
fn reverb_and_diffusion_hot_paths_allocate_nothing() {
    let left = input(4_096);
    let right = input(4_096);
    let mut plate = PlateReverb::new(48_000.0);
    let mut spring = SpringReverb::new(48_000.0);
    let mut diff = DiffusionNetwork::new(48_000.0, 4);
    let mut fdn = AdvancedFdn::new(48_000.0);

    let ((), allocations) = allocations_during(|| {
        for i in 0..left.len() {
            let (l, r) = (left[i], right[i]);
            let (pl, pr) = plate.process_stereo(l, r);
            let (sl, sr) = spring.process_stereo(pl, pr);
            let (dl, dr) = diff.process_stereo(sl, sr);
            let (fl, fr) = fdn.process_stereo(dl, dr);
            assert!(fl.is_finite() && fr.is_finite());
        }
    });

    assert_eq!(allocations, 0, "reverb hot paths allocated {allocations} times");
}

#[test]
fn modulation_hot_paths_allocate_nothing() {
    let left = input(4_096);
    let right = input(4_096);
    let mut tremolo = Tremolo::new(48_000.0);
    let mut vibrato = Vibrato::new(48_000.0);
    let mut autopan = AutoPan::new(48_000.0);
    let mut rotary = RotarySpeaker::new(48_000.0);
    let mut lfo = MorphingLfo::new(48_000.0);
    lfo.set_morph_bank(0.35);

    let ((), allocations) = allocations_during(|| {
        for i in 0..left.len() {
            let (l, r) = (left[i], right[i]);
            let _m = lfo.next_sample();
            let (tl, tr) = tremolo.process_stereo(l, r);
            let (vl, vr) = vibrato.process_stereo(tl, tr);
            let (al, ar) = autopan.process_stereo(vl, vr);
            let (rl, rr) = rotary.process_stereo(al, ar);
            assert!(rl.is_finite() && rr.is_finite());
        }
    });

    assert_eq!(allocations, 0, "modulation hot paths allocated {allocations} times");
}
