//! Timings at 64 and 512-sample blocks, 48 kHz, 440 Hz sine at half scale.
//!
//! 64 is the block size most plugins are called with; 512 is a larger streaming size. Both are
//! measured because fixed per-block costs hide at 512 and show at 64.
//!
//! Every benchmark builds its processor once, outside the timed loop, and refills the working
//! buffer from the source block before each iteration. The refill keeps the input at a realistic
//! level: running a delay or reverb for thousands of iterations on its own decaying output would
//! drive the values into the denormal range and time something no real signal does.
//!
//! The number to read: a 64-sample block at 48 kHz is 1.333 ms of audio, a 512-sample block is
//! 10.667 ms. Divide the reported time by that budget to get the share the effect uses.
//!
//! Run with `cargo bench`. Criterion builds the release profile itself; never run this with
//! `cargo test`.

use std::hint::black_box;
use std::time::Duration;

use criterion::measurement::WallTime;
use criterion::{
    criterion_group, criterion_main, BenchmarkGroup, BenchmarkId, Criterion, Throughput,
};

use o3dsp::core::simd_processor::SimdArrayProcessor;
use o3dsp::synthesis::effects::{
    AsymmetricWaveshaper, Bitcrusher, ChorusFlanger, Clipper, DiodeClipper, FrequencyShifter,
    MonoFeedbackDelay, Phaser, PlateReverb, ReverbFdn, RingModulator, Saturation, SchroederReverb,
    TapeSaturator, Tremolo, TubeSaturator, Vibrato, Wavefolder, WavefolderType,
};
use o3dsp::synthesis::filters::{
    BiquadFilter, BiquadType, FilterModule, MoogLadderFilter, OnePoleFilter,
};
use o3dsp::synthesis::metering::LufsMeter;
use o3dsp::synthesis::utils::graph::{AudioGraph, GraphNode, MathOp};
use o3dsp::synthesis::utils::Processor;

const SAMPLE_RATE: f32 = 48_000.0;

/// The plugin callback size first, then a larger streaming size.
const BLOCK_SIZES: [usize; 2] = [64, 512];

fn source_block(block: usize) -> Vec<f32> {
    (0..block)
        .map(|index| (index as f32 * 440.0 * std::f32::consts::TAU / SAMPLE_RATE).sin() * 0.5)
        .collect()
}

/// Time one mono processor running `process_block` over one block of `block` samples.
fn bench_mono<P, F>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    block: usize,
    make: F,
) where
    P: Processor,
    F: Fn() -> P,
{
    let mut processor = make();
    let source = source_block(block);
    let mut working = source.clone();

    group.throughput(Throughput::Elements(block as u64));
    group.bench_function(BenchmarkId::new(name, block), |bencher| {
        bencher.iter(|| {
            working.copy_from_slice(&source);
            processor.process_block(black_box(&mut working));
            black_box(working[0]);
        });
    });
}

fn mono_effects(c: &mut Criterion) {
    let mut group = c.benchmark_group("mono effect");

    for block in BLOCK_SIZES {
        bench_mono(&mut group, "saturation", block, Saturation::new);
        bench_mono(&mut group, "clipper", block, || Clipper::new(SAMPLE_RATE));
        bench_mono(&mut group, "tube_saturator", block, || {
            TubeSaturator::new(SAMPLE_RATE)
        });
        bench_mono(&mut group, "tape_saturator", block, || {
            TapeSaturator::new(SAMPLE_RATE)
        });
        bench_mono(&mut group, "diode_clipper", block, || {
            DiodeClipper::new(SAMPLE_RATE)
        });
        bench_mono(&mut group, "asymmetric_waveshaper", block, || {
            AsymmetricWaveshaper::new(SAMPLE_RATE)
        });
        bench_mono(&mut group, "tremolo", block, || Tremolo::new(SAMPLE_RATE));
        bench_mono(&mut group, "vibrato", block, || Vibrato::new(SAMPLE_RATE));
        bench_mono(&mut group, "frequency_shifter", block, || {
            FrequencyShifter::new(SAMPLE_RATE)
        });
        bench_mono(&mut group, "wavefolder", block, || {
            Wavefolder::new(SAMPLE_RATE, 0.4, WavefolderType::Sine)
        });
        bench_mono(&mut group, "bitcrusher", block, || {
            Bitcrusher::new(SAMPLE_RATE)
        });
        bench_mono(&mut group, "ring_modulator", block, || {
            RingModulator::new(SAMPLE_RATE)
        });
        bench_mono(&mut group, "phaser_6_stage", block, || {
            Phaser::new(SAMPLE_RATE, 6)
        });
        bench_mono(&mut group, "mono_feedback_delay_20ms", block, || {
            MonoFeedbackDelay::new(SAMPLE_RATE, 20.0)
        });
        bench_mono(&mut group, "schroeder_reverb", block, || {
            SchroederReverb::new(SAMPLE_RATE)
        });
    }

    group.finish();
}

fn filters(c: &mut Criterion) {
    let mut group = c.benchmark_group("filter");

    for block in BLOCK_SIZES {
        // `OnePoleFilter` takes one sample through `process`, so time it that way.
        {
            let mut filter = OnePoleFilter::new();
            filter.set_lowpass(0.1);
            let source = source_block(block);

            group.throughput(Throughput::Elements(block as u64));
            group.bench_function(BenchmarkId::new("one_pole", block), |bencher| {
                bencher.iter(|| {
                    let mut last = 0.0;
                    for &sample in &source {
                        last = filter.process(black_box(sample));
                    }
                    black_box(last);
                });
            });
        }

        bench_mono(&mut group, "biquad_low_pass_1khz", block, || {
            let mut filter = BiquadFilter::new(SAMPLE_RATE, BiquadType::LowPass);
            filter.set_parameters(1_000.0, 0.707, 0.0);
            filter
        });
        bench_mono(&mut group, "moog_ladder_1khz", block, || {
            let mut filter = MoogLadderFilter::new(SAMPLE_RATE);
            filter.set_parameters(1_000.0, 0.3, 0.5);
            filter
        });
    }

    group.finish();
}

fn meter(c: &mut Criterion) {
    let mut group = c.benchmark_group("meter");

    for block in BLOCK_SIZES {
        let mut meter = LufsMeter::new(SAMPLE_RATE);
        let source = source_block(block);
        // Fill the gating windows first, so the measured block is not the first two seconds.
        for _ in 0..(SAMPLE_RATE as usize * 2) {
            meter.process_sample(0.25);
        }

        group.throughput(Throughput::Elements(block as u64));
        group.bench_function(BenchmarkId::new("lufs_meter", block), |bencher| {
            bencher.iter(|| {
                for sample in &source {
                    meter.process_sample(black_box(*sample));
                }
                black_box(meter.integrated());
            });
        });
    }

    group.finish();
}

fn stereo_effects(c: &mut Criterion) {
    let mut group = c.benchmark_group("stereo effect");

    for block in BLOCK_SIZES {
        // Feedback delay network reverb: separate input and output slices.
        {
            let mut reverb = ReverbFdn::new(SAMPLE_RATE);
            let source = source_block(block);
            let right_source: Vec<f32> = source.iter().map(|sample| sample * 0.8).collect();
            let (mut left, mut right) = (vec![0.0f32; block], vec![0.0f32; block]);

            group.throughput(Throughput::Elements(block as u64));
            group.bench_function(BenchmarkId::new("reverb_fdn", block), |bencher| {
                bencher.iter(|| {
                    reverb.process_block(
                        black_box(&source),
                        black_box(&right_source),
                        &mut left,
                        &mut right,
                    );
                    black_box(left[0]);
                });
            });
        }

        // Plate reverb: in-place stereo block.
        {
            let mut plate = PlateReverb::new(SAMPLE_RATE);
            let mut left = source_block(block);
            let mut right = source_block(block);
            let left_source = left.clone();
            let right_source = right.clone();

            group.throughput(Throughput::Elements(block as u64));
            group.bench_function(BenchmarkId::new("plate_reverb", block), |bencher| {
                bencher.iter(|| {
                    left.copy_from_slice(&left_source);
                    right.copy_from_slice(&right_source);
                    plate.process_block(black_box(&mut left), black_box(&mut right));
                    black_box(left[0]);
                });
            });
        }

        // Chorus/flanger only exists as a stereo pair, processed one frame at a time.
        {
            let mut flanger = ChorusFlanger::new(SAMPLE_RATE);
            let source = source_block(block);

            group.throughput(Throughput::Elements(block as u64));
            group.bench_function(BenchmarkId::new("chorus_flanger", block), |bencher| {
                bencher.iter(|| {
                    let mut last = (0.0f32, 0.0f32);
                    for &sample in &source {
                        last = flanger.process(black_box(sample), black_box(sample));
                    }
                    black_box(last);
                });
            });
        }
    }

    group.finish();
}

fn chain_and_graph(c: &mut Criterion) {
    let mut group = c.benchmark_group("chain and graph");

    for block in BLOCK_SIZES {
        // Ten effects joined with `then`, driven by one call per block.
        {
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
            let source = source_block(block);
            let mut working = source.clone();

            group.throughput(Throughput::Elements(block as u64));
            group.bench_function(BenchmarkId::new("ten_effect_chain", block), |bencher| {
                bencher.iter(|| {
                    working.copy_from_slice(&source);
                    chain.process_block(black_box(&mut working));
                    black_box(working[0]);
                });
            });
        }

        // Three-node graph: input -> one-pole -> multiply by 0.5.
        {
            let mut graph = AudioGraph::new();
            let input = graph.add_node(GraphNode::Input);
            let mut lowpass = OnePoleFilter::new();
            lowpass.set_lowpass(0.1);
            let filter = graph.add_node(GraphNode::filter(FilterModule::OnePole(lowpass)));
            let gain = graph.add_node(GraphNode::Constant(0.5));
            let mix = graph.add_node(GraphNode::Math(MathOp::Multiply));
            graph.connect(input, filter, 0);
            graph.connect(filter, mix, 0);
            graph.connect(gain, mix, 1);
            graph.set_output_node(mix);
            graph.compile();

            let source = source_block(block);

            group.throughput(Throughput::Elements(block as u64));
            group.bench_function(BenchmarkId::new("audio_graph_3_nodes", block), |bencher| {
                bencher.iter(|| {
                    let mut last = 0.0f32;
                    for &sample in &source {
                        last = graph.process_sample(black_box(sample));
                    }
                    black_box(last);
                });
            });
        }
    }

    group.finish();
}

fn simd_path(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd channel mix");

    for block in BLOCK_SIZES {
        let source = source_block(block);
        let right = source.clone();
        let mut left = vec![0.0f32; block];

        // No refill here: the mix is in place and stateless, so repeating it keeps a fair
        // comparison between the two paths without adding a copy to either.
        group.throughput(Throughput::Elements(block as u64));
        group.bench_function(BenchmarkId::new("scalar", block), |bencher| {
            bencher.iter(|| {
                SimdArrayProcessor::mix_channels_fallback(black_box(&mut left), &right, 0.37);
                black_box(left[0]);
            });
        });

        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            group.bench_function(BenchmarkId::new("avx2_fma", block), |bencher| {
                bencher.iter(|| {
                    // Safety: both features were checked immediately above.
                    unsafe {
                        SimdArrayProcessor::mix_channels_avx2_fma(black_box(&mut left), &right, 0.37);
                    }
                    black_box(left[0]);
                });
            });
        }
    }

    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2))
        .sample_size(50);
    targets = mono_effects, filters, meter, stereo_effects, chain_and_graph, simd_path
}

criterion_main!(benches);
