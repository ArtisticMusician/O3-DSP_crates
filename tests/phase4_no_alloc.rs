//! Proof that all Phase 4 analysis, detection, metering, and utility hot paths
//! perform zero heap allocations after construction.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use o3dsp::synthesis::effects::{
    FrequencyShifter, OversamplingFactor, SpectralFreeze, Vocoder,
};
use o3dsp::synthesis::metering::TruePeakMeter;
use o3dsp::synthesis::spectral::{OnsetDetector, YinPitchDetector};
use o3dsp::synthesis::utils::{
    Adaa1, AdaaCurve, AutoGainCompensator, GainStage, StereoOversampler,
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
fn analysis_and_detection_hot_paths_allocate_nothing() {
    let samples = input(4_096);
    let mut yin = YinPitchDetector::new(48_000.0);
    let mut onset = OnsetDetector::new(48_000.0);
    let mut tp = TruePeakMeter::new(48_000.0);

    let ((), allocations) = allocations_during(|| {
        for &s in &samples {
            let _ = yin.push_sample(s);
            let _ = onset.process_sample(s);
            tp.process_stereo(s, -s);
        }
    });

    assert_eq!(allocations, 0, "analysis hot paths allocated {allocations} times");
}

#[test]
fn spectral_freeze_frequency_shifter_and_vocoder_allocate_nothing() {
    let samples = input(4_096);
    let mut sf = SpectralFreeze::new(48_000.0);
    let mut fs = FrequencyShifter::new(48_000.0);
    fs.set_shift_hz(120.0);
    let mut voc = Vocoder::new(48_000.0, 16);

    for i in 0..2_048 {
        sf.process(samples[i]);
    }
    sf.set_freeze(true);

    let ((), allocations) = allocations_during(|| {
        for &s in &samples {
            let f = sf.process(s);
            let (sl, sr) = fs.process_stereo(f, -f);
            let (vl, vr) = voc.process_stereo(sl, sr, s);
            assert!(vl.is_finite() && vr.is_finite());
        }
    });

    assert_eq!(allocations, 0, "spectral/vocoder hot paths allocated {allocations} times");
}

#[test]
fn anti_aliasing_and_gain_staging_allocate_nothing() {
    let samples = input(4_096);
    let mut os = StereoOversampler::new(OversamplingFactor::X4);
    let mut adaa = Adaa1::new(AdaaCurve::Tanh);
    let mut gain = GainStage::new(48_000.0);
    gain.set_gain_db(-3.0);
    let mut agc = AutoGainCompensator::new(48_000.0);

    let ((), allocations) = allocations_during(|| {
        for &s in &samples {
            let (ol, or) = os.process_stereo(s, -s, |x| x.tanh());
            let a = adaa.process(ol);
            let (gl, gr) = gain.process_stereo(a, or);
            let (cl, cr) = agc.process_pair_stereo(s, -s, gl, gr);
            assert!(cl.is_finite() && cr.is_finite());
        }
    });

    assert_eq!(allocations, 0, "utility hot paths allocated {allocations} times");
}
