//! Proof that all 63 Fringe1 and Fringe2 DSP modules perform zero heap
//! allocations on their audio-thread hot paths after construction.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use o3dsp::analysis::beat_downbeat_tracker::BeatDownbeatTracker;
use o3dsp::analysis::chord_key_estimator::ChordKeyEstimator;
use o3dsp::analysis::predominant_melody::PredominantMelodyTracker;
use o3dsp::analysis::{
    AudioSimilarityMatcher, OnsetClassifier, SpectralTimbreExtractor, StructuralSegmenter,
};
use o3dsp::audio::graph::{GraphLatencyCompensator, StereoPdcDelayLine};
use o3dsp::distortion::digital_artifacts::DigitalArtifactDegrader;
use o3dsp::distortion::serge_wave_multiplier::SergeWaveMultiplier;
use o3dsp::distortion::{
    AdaptiveDistortion, ChebyshevWaveshaper, DynamicWaveshaper, MultiStageWaveshaper,
};
use o3dsp::dynamics::adaptive_sidechain_ducker::AdaptiveSidechainDucker;
use o3dsp::dynamics::auto_gain_stager::AutoGainStager;
use o3dsp::dynamics::multiband_transient_designer::MultibandTransientDesigner;
use o3dsp::dynamics::true_isp_protector::TrueIspProtector;
use o3dsp::dynamics::TransientSplitter;
use o3dsp::effects::{GlitchSliceDelay, LiveLoopLooper, StutterRepeatEngine, TapeVinylStop};
use o3dsp::granular::{AsyncGranularCloud, PsolaProcessor};
use o3dsp::modulation::ModulationMatrix;
use o3dsp::spatial::doppler_motion::DopplerMotionProcessor;
use o3dsp::spatial::early_reflections::EarlyReflectionGenerator;
use o3dsp::spatial::{
    AmbisonicsCodec, AmbisonicsOrder, ObjectSpatialPanner, RoomSimulator, SpeakerArrayPreset,
    SpeakerLayout, MAX_AMBISONIC_CHANNELS, MAX_AMBISONIC_SPEAKERS,
};
use o3dsp::spectral::{
    HpssSeparator, PhaseVocoderEngine, SpectralBlur, SpectralCompressor, SpectralDelay,
    SpectralGateExpander, SpectralNoiseReducer,
};
use o3dsp::synthesis::effects::chaotic_fdn::ChaoticFdn;
use o3dsp::synthesis::effects::dispersion_network::DispersionNetwork;
use o3dsp::synthesis::effects::transient_tape_drift::{
    TransientTapeDrift, DEFAULT_TAPE_DRIFT_SAMPLES,
};
use o3dsp::synthesis::filters::adaptive_coeff_filter::AdaptiveCoeffFilter;
use o3dsp::synthesis::filters::low_pass_gate::LowPassGate;
use o3dsp::synthesis::fringe::formant_spectral_reverb::FormantSpectralReverb;
use o3dsp::synthesis::fringe::harmonic_grain_resonator::HarmonicGrainResonator;
use o3dsp::synthesis::fringe::sub_harmonic_saturator::SubHarmonicSaturator;
use o3dsp::synthesis::fringe::sympathetic_string_network::SympatheticStringNetwork;
use o3dsp::synthesis::fringe::{
    BilateralAudioFilter, FringeFilterSelect, GradientOperator, KalmanAudioFilter,
    ParticleAudioFilter, SavitzkyGolayFilter, SobelScharrFilter, UniqueDspRig,
};
use o3dsp::synthesis::metering::stereo_correlation::StereoCorrelationMeter;
use o3dsp::synthesis::modulators::cellular_automata::CellularAutomataProcessor;
use o3dsp::synthesis::oscillators::formant_wavefolder::FormantWavefolder;
use o3dsp::synthesis::oscillators::scanned_wavetable_osc::ScannedWavetableOscillator;
use o3dsp::synthesis::oscillators::sub_harmonic_lattice::SubHarmonicLattice;
use o3dsp::synthesis::physical::nonlinear_modal_bank::NonlinearModalBank;
use o3dsp::synthesis::physical::sympathetic_waveguide::{
    SympatheticWaveguide, DEFAULT_WAVEGUIDE_MAX_DELAY,
};
use o3dsp::synthesis::physical::{
    DispersionAllpassChain, ModalResonatorBank, ScatteringJunction, ThreePortJunction,
    WaveguideExcitationBlocks,
};
use o3dsp::synthesis::spectral::edsm_voice::EdsmVoice;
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

#[test]
fn fringe_analysis_and_graph_hot_paths_allocate_nothing() {
    let sr = 48_000.0;
    let mut sim = AudioSimilarityMatcher::new(sr);
    let mut beat = BeatDownbeatTracker::new(sr);
    let mut chord = ChordKeyEstimator::new(sr);
    let mut onset = OnsetClassifier::new(sr);
    let mut melody = PredominantMelodyTracker::new(sr);
    let mut timbre = SpectralTimbreExtractor::new(sr);
    let mut seg = StructuralSegmenter::new(sr);

    let mut pdc = GraphLatencyCompensator::with_max_pdc_samples(256);
    let n0 = pdc.add_node(16);
    let n1 = pdc.add_node(0);
    let _ = pdc.connect(n0, n1, 0);
    let _ = pdc.set_output_node(n1);
    let _ = pdc.compile().unwrap();
    let mut pdc_line = StereoPdcDelayLine::new(pdc.edge_compensation_samples(0).unwrap_or(0));

    let ((), allocations) = allocations_during(|| {
        for i in 0..2_048 {
            let x = (std::f32::consts::TAU * 440.0 * i as f32 / sr).sin() * 0.5;
            let _ = sim.process_sample(x);
            let _ = beat.process_sample(x);
            let _ = chord.process_sample(x);
            let _ = onset.process_sample(x);
            let _ = melody.process_sample(x);
            let _ = timbre.process_sample(x);
            let _ = seg.process_sample(x);
            let (dl, dr) = pdc_line.process((x, -x));
            assert!(dl.is_finite() && dr.is_finite());
        }
    });

    assert_eq!(allocations, 0, "analysis/graph hot paths allocated {allocations} times");
}

#[test]
fn fringe_distortion_and_dynamics_hot_paths_allocate_nothing() {
    let sr = 48_000.0;
    let mut ad = AdaptiveDistortion::new(sr);
    let mut cheb = ChebyshevWaveshaper::new(sr);
    let mut dig = DigitalArtifactDegrader::new(sr);
    let mut dyn_ws = DynamicWaveshaper::new(sr);
    let mut multi = MultiStageWaveshaper::new(sr);
    let mut serge = SergeWaveMultiplier::new(sr);

    let mut ducker = AdaptiveSidechainDucker::new(sr);
    let mut stager = AutoGainStager::new(sr);
    let mut mb_td = MultibandTransientDesigner::new(sr);
    let mut splitter = TransientSplitter::new(sr);
    let mut isp = TrueIspProtector::new(sr);

    let ((), allocations) = allocations_during(|| {
        for i in 0..1_024 {
            let x = (std::f32::consts::TAU * 220.0 * i as f32 / sr).sin() * 0.6;
            let a = ad.process_sample(x);
            let b = cheb.process_sample(a);
            let c = dig.process_sample(b);
            let d = dyn_ws.process_sample(c);
            let e = multi.process_sample(d);
            let f = serge.process_sample(e);
            let (dl, dr) = ducker.process_stereo_with_key(f, -f, x, x);
            let (sl, sr_out) = stager.process_stereo(dl, dr);
            let (ml, mr) = mb_td.process_stereo(sl, sr_out);
            let sf = splitter.process_split(ml);
            let (il, ir) = isp.process_stereo(sf.transient + sf.sustain, mr);
            assert!(il.is_finite() && ir.is_finite());
        }
    });

    assert_eq!(allocations, 0, "distortion/dynamics hot paths allocated {allocations} times");
}

#[test]
fn fringe_effects_granular_mod_spatial_hot_paths_allocate_nothing() {
    let sr = 48_000.0;
    let mut glitch = GlitchSliceDelay::new(sr, 250.0);
    let mut looper = LiveLoopLooper::new(sr, 0.5);
    looper.start_recording();
    let mut stutter = StutterRepeatEngine::new(sr, 0.5);
    let mut stop = TapeVinylStop::new(sr, 0.5);

    let mut cloud = AsyncGranularCloud::new(sr, 250.0);
    let mut psola = PsolaProcessor::new(sr);
    let mut matrix = ModulationMatrix::new(sr);

    let ambi = AmbisonicsCodec::from_preset(AmbisonicsOrder::First, SpeakerArrayPreset::Quad2D);
    let mut b_fmt = [0.0f32; MAX_AMBISONIC_CHANNELS];
    let mut spk = [0.0f32; MAX_AMBISONIC_SPEAKERS];
    let mut doppler = DopplerMotionProcessor::new(sr);
    let mut er = EarlyReflectionGenerator::new(sr);
    let mut obj = ObjectSpatialPanner::new(sr, SpeakerLayout::Stereo);
    let mut room = RoomSimulator::new(sr);

    let ((), allocations) = allocations_during(|| {
        for i in 0..1_024 {
            let x = (std::f32::consts::TAU * 330.0 * i as f32 / sr).sin() * 0.5;
            let (gl, gr) = glitch.process_stereo(x, -x);
            let l1 = looper.process_sample(gl);
            let s1 = stutter.process_sample(l1);
            let t1 = stop.process_sample(s1);
            let (cl, cr) = cloud.process_stereo(t1);
            let p1 = psola.process_sample_psola(cl);
            matrix.process_sample();
            ambi.encode_sample(p1, 0.25, 0.0, &mut b_fmt);
            ambi.decode_sample(&b_fmt, &mut spk);
            let (dl, dr) = doppler.process_stereo(cr);
            let (el, er_out) = er.process_stereo(dl, dr);
            let _ = obj.process_frame(el);
            let (rl, rr) = room.process_stereo(el, er_out);
            assert!(rl.is_finite() && rr.is_finite() && gr.is_finite());
        }
    });

    assert_eq!(allocations, 0, "effects/granular/mod/spatial hot paths allocated {allocations} times");
}

#[test]
fn fringe_spectral_hot_paths_allocate_nothing() {
    let sr = 48_000.0;
    let mut hpss = HpssSeparator::new(sr);
    let mut pv = PhaseVocoderEngine::new(sr);
    let mut blur = SpectralBlur::new(sr);
    let mut comp = SpectralCompressor::new(sr);
    let mut delay = SpectralDelay::new(sr);
    let mut gate = SpectralGateExpander::new(sr);
    let mut nr = SpectralNoiseReducer::new(sr);

    let input = [0.25f32; 256];
    let mut stretched = [0.0f32; 256];

    let ((), allocations) = allocations_during(|| {
        let _ = pv.process_block_stretched(&input, &mut stretched);
        for i in 0..1_024 {
            let x = (std::f32::consts::TAU * 440.0 * i as f32 / sr).sin() * 0.4;
            let h = hpss.process_sample_split(x);
            let b = blur.process_sample(h.harmonic);
            let c = comp.process_sample(b);
            let d = delay.process_sample(c);
            let g = gate.process_sample(d);
            let n = nr.process_sample(g);
            assert!(n.is_finite());
        }
    });

    assert_eq!(allocations, 0, "spectral hot paths allocated {allocations} times");
}

#[test]
fn fringe_synthesis_physical_and_fringe_hot_paths_allocate_nothing() {
    let sr = 48_000.0;
    let mut bilat = BilateralAudioFilter::<7>::new(2.0, 0.15);
    let mut f_rev = FormantSpectralReverb::new(sr);
    let mut h_grain = HarmonicGrainResonator::new(sr);
    let mut kalman = KalmanAudioFilter::with_sample_rate(sr, 0.01, 0.5);
    let mut particle = ParticleAudioFilter::<32>::new(0.05, 0.08);
    let mut sg = SavitzkyGolayFilter::new(9, 3);
    let mut sobel = SobelScharrFilter::new(sr, GradientOperator::Scharr);
    let mut sub_sat = SubHarmonicSaturator::new(sr);
    let mut symp_net = SympatheticStringNetwork::new(sr);
    let mut rig = UniqueDspRig::with_sample_rate(sr);

    let mut chaotic = ChaoticFdn::new(sr);
    let mut disp = DispersionNetwork::new(sr);
    let mut tape_drift = TransientTapeDrift::<DEFAULT_TAPE_DRIFT_SAMPLES>::new(sr);
    let mut lms = AdaptiveCoeffFilter::new(16);
    let mut lpg = LowPassGate::new(sr);
    let mut corr = StereoCorrelationMeter::new(sr);
    let mut ca = CellularAutomataProcessor::new(sr);

    let mut wt = ScannedWavetableOscillator::new(sr);
    let mut fw = FormantWavefolder::new(sr);
    let mut sub_lat = SubHarmonicLattice::new(sr);
    let mut edsm = EdsmVoice::<16>::new(sr);
    edsm.note_on(220.0, 0.3);

    let mut modal = ModalResonatorBank::new(sr);
    let mut nl_modal = NonlinearModalBank::new(sr);
    let mut symp_wg = SympatheticWaveguide::<DEFAULT_WAVEGUIDE_MAX_DELAY>::new();
    let mut wg_blocks = WaveguideExcitationBlocks::new(sr);
    let j2 = ScatteringJunction::new(0.5);
    let j3 = ThreePortJunction::new(1.0, 1.0, 1.0);
    let mut disp_chain = DispersionAllpassChain::new(4, 0.3);

    let ((), allocations) = allocations_during(|| {
        lpg.strike(0.8);
        modal.strike(0.8, 0.5, 0.25);
        nl_modal.strike(0.8, 0.25, 0.5);

        for i in 0..1_024 {
            let x = (std::f32::consts::TAU * 220.0 * i as f32 / sr).sin() * 0.5;
            let y1 = bilat.tick(x);
            let (frl, frr) = f_rev.process_stereo(y1, -y1);
            let (hgl, hgr) = h_grain.process_stereo(frl, frr);
            let k1 = kalman.tick(hgl);
            let p1 = particle.tick(k1);
            let sg1 = sg.tick(p1);
            let (sl, sr_out) = sobel.process_stereo(sg1, hgr);
            let (ssl, ssr) = sub_sat.process_stereo(sl, sr_out);
            let (snl, snr) = symp_net.process_stereo(ssl, ssr);
            let r1 = rig.process_sample(snl, FringeFilterSelect::Kalman);

            let (cl, cr) = chaotic.process_stereo(r1, snr);
            let (dl, dr) = disp.process_stereo(cl, cr);
            let td = tape_drift.process(dl);
            let af = lms.process_pair(td, x);
            let lg = lpg.process_sample(af.error);
            corr.process_stereo(lg, dr);
            let _ = ca.next_control();

            let o1 = wt.next_sample();
            let o2 = fw.next_sample();
            let o3 = sub_lat.process_sample(0.0);
            let o4 = edsm.next_sample();
            let m1 = modal.process_sample(o1);
            let (nm1, _) = nl_modal.process_stereo(o2, o3);
            let sw1 = symp_wg.process(o4);
            let wb1 = wg_blocks.process_sample(sw1);
            let (jl, jr) = j2.process(m1, nm1);
            let _ = j3.process(jl, jr, wb1);
            let dc1 = disp_chain.process_sample(wb1);
            assert!(dc1.is_finite());
        }
    });

    assert_eq!(allocations, 0, "synthesis/fringe/physical hot paths allocated {allocations} times");
}
