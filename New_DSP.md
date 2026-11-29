# New DSP Modules

Modules added without modifying existing implementations. Existing `mod.rs` files received only
the declaration / re-export lines required by Rust's module system.

## Convolution

| Module | Path |
|---|---|
| Convolution engine overview and re-exports | `src/synthesis/effects/convolution/mod.rs` |
| Shared convolution error type | `src/synthesis/effects/convolution/error.rs` |
| Shared block-size normalisation and SIMD-friendly dot product | `src/synthesis/effects/convolution/util.rs` |
| Direct (zero-latency, time-domain FIR) convolver | `src/synthesis/effects/convolution/direct.rs` |
| Uniform partitioned overlap-add FFT convolver | `src/synthesis/effects/convolution/partitioned.rs` |
| Zero-latency hybrid convolver (direct head + partitioned tail) | `src/synthesis/effects/convolution/hybrid.rs` |
| Convolver facade, mode and configuration | `src/synthesis/effects/convolution/convolver.rs` |
| Independent left/right stereo convolver | `src/synthesis/effects/convolution/stereo.rs` |
| Four-IR true-stereo convolver | `src/synthesis/effects/convolution/true_stereo.rs` |
| Impulse-response preparation utilities | `src/synthesis/effects/convolution/ir.rs` |
| Allocation-free hot-path verification for convolution | `tests/convolution_no_alloc.rs` |

## Pitch, formant and time

| Module | Path |
|---|---|
| Streaming STFT / overlap-add engine shared by the spectral effects | `src/synthesis/effects/stft_engine.rs` |
| Log-magnitude spectral envelope estimator | `src/synthesis/effects/spectral_envelope.rs` |
| Phase-vocoder pitch shifter with optional formant preservation | `src/synthesis/effects/pitch_shifter.rs` |
| Spectral-envelope (formant) shifter | `src/synthesis/effects/formant_shifter.rs` |
| Phase-vocoder time stretcher and `StretchBlock` | `src/synthesis/effects/time_stretcher.rs` |

## Multiband and sidechain dynamics

| Module | Path |
|---|---|
| Two- to four-band stereo compressor on the Linkwitz-Riley crossover | `src/synthesis/compressors/multiband_compressor.rs` |
| Shared filtered sidechain key detector | `src/synthesis/compressors/sidechain_detector.rs` |
| Sidechain compressor (key input, main path ducked) | `src/synthesis/compressors/sidechain_compressor.rs` |
| Sidechain gate (key input, hysteresis, hold) | `src/synthesis/compressors/sidechain_gate.rs` |

## Mid/side suite

| Module | Path |
|---|---|
| Stateless mid/side codec, `MidSideFrame`, block encode/decode | `src/synthesis/effects/mid_side/codec.rs` |
| Independent smoothed mid/side gains and solo monitoring | `src/synthesis/effects/mid_side/processor.rs` |
| Independent mid/side compressor | `src/synthesis/effects/mid_side/compressor.rs` |
| Mid/side suite overview and re-exports | `src/synthesis/effects/mid_side/mod.rs` |
| Allocation-free hot-path verification for the new processors | `tests/effects_no_alloc.rs` |

## Integration

The public API is reachable through:

- `o3dsp::synthesis::effects::convolution::*`
- `o3dsp::synthesis::effects::{Convolver, DirectConvolver, PartitionedConvolver, HybridConvolver, StereoConvolver, TrueStereoConvolver, ImpulseResponse, ...}`
- `o3dsp::synthesis::effects::{PitchShifter, FormantShifter, TimeStretcher, StretchBlock}`
- `o3dsp::synthesis::effects::mid_side::*`
- `o3dsp::synthesis::effects::{MidSideCodec, MidSideFrame, MidSideProcessor, MidSideCompressor}`
- `o3dsp::synthesis::compressors::{MultibandCompressor, SidechainCompressor, SidechainGate}`

The only existing-file changes are additive:

- `src/synthesis/effects/mod.rs`: new module declarations plus re-exports.
- `src/synthesis/compressors/mod.rs`: new module declarations plus re-exports.

No existing implementation, API or behaviour was changed.

## Design notes

- The spectral effects share one private streaming `StftEngine`. Overlap-add is normalised by the
  running sum of squared synthesis windows, and the start of a stream is capped so the first frame
  cannot be amplified by an almost-empty normaliser.
- `PitchShifter`, `FormantShifter` and `TimeStretcher` keep their synthesis phase accumulator inside
  one period (`wrap_phase` is a single reduction step, not repeated subtraction). Only `sin`/`cos`
  of the accumulator are used, and an unreduced f32 accumulator reaches hundreds of thousands of
  radians within a second of audio, which destroys its resolution.
- `PitchShifter` and `FormantShifter` match the edited frame's energy back to the analysis frame, so
  bin remapping and envelope edits do not create or destroy broadband energy.
- `FormantShifter` whitens the frame, shifts only the envelope, keeps the excitation phase, and
  normalises frame energy.
- `TimeStretcher` keeps a fixed analysis hop and scales the synthesis hop. It cannot implement the
  one-in-one-out `Processor` trait; use `process_block` or the callback-based `push_sample`.
- `MultibandCompressor` splits with serial Linkwitz-Riley crossovers and runs a stereo-linked
  compressor per band.
- `SidechainCompressor` and `SidechainGate` share a biquad-filtered RMS key detector, so the key
  can be high-passed or low-passed before it reaches the threshold comparator. A stereo key is
  filtered per channel and detected as mean power, so an anti-phase key still triggers.
- Every compressor's soft knee keeps the invariant `knee_inv = 1 / (2 * knee_width)` that
  `set_knee_db` maintains; the constructors call the setter rather than repeating the pair. With a
  doubled coefficient the knee applies twice the correct gain reduction and then *drops* by half as
  the level crosses `threshold + width / 2`, which is an audible gain step.
- Parameter setters clamp with `max`/`min`, not `f32::clamp`: `clamp` passes `NaN` straight through
  and a single `NaN` ratio or makeup value would latch a compressor to silence until `reset()`.
- The mid/side codec, processor and compressor all use the same unity-gain convention
  (`mid = (l + r) / 2`, `side = (l - r) / 2`), so they chain without level bookkeeping.

## Verification

- `cargo test`: 480 library tests passed, 7 convolution no-allocation integration tests passed,
  6 new-effect no-allocation integration tests passed, the 5 existing no-allocation tests passed,
  and both doctests passed.
- `cargo test --features dasp_support`: 481 library tests passed; the optional adapter feature is
  unaffected.
- `cargo test --release`: 468 library tests and all integration tests passed.
- `cargo build --release`: clean.
- `cargo doc --no-deps`: clean, no warnings.
- `cargo check --all-targets`: clean, no warnings.
- `Cargo.toml` and `Cargo.lock` were not modified, so the dependency graph is unchanged.
- The hot paths are measured, not assumed: `tests/convolution_no_alloc.rs` and
  `tests/effects_no_alloc.rs` install a counting allocator and assert zero allocations across
  convolution, the spectral effects, multiband compression, sidechain dynamics and the mid/side
  suite.

---

# Phase 2 – Dynamics, Saturation & Spatial

Modules added without modifying existing implementations. Existing `mod.rs` files received only
additive `pub mod` and `pub use` declarations.

## Saturation & Clipping

| Module | Path |
|---|---|
| Shared zero-allocation polyphase halfband FIR oversampler (1x/2x/4x/8x) | `src/synthesis/effects/oversampler.rs` |
| Soft / hard clipper with oversampling guidance and dry latency alignment | `src/synthesis/effects/clipper.rs` |
| Vacuum tube / triode saturator (TriodeWarm, TriodeClassA, PushPull, sag) | `src/synthesis/effects/tube_saturator.rs` |
| Magnetic tape saturator (hysteresis, pre/de-emphasis, head bump, HF roll-off, wow) | `src/synthesis/effects/tape_saturator.rs` |
| Physical diode clipper (Shockley Newton-Raphson solver: Si/Ge/LED/Schottky) | `src/synthesis/effects/diode_clipper.rs` |
| Asymmetric waveshapers (SplitTanh, BiasedSoftClip, EvenHarmonicCubic, VariableKnee) | `src/synthesis/effects/asymmetric_waveshaper.rs` |

## Dynamics & Dynamic EQ

| Module | Path |
|---|---|
| Stereo-linked upward compressor with soft knee and noise-floor taper | `src/synthesis/compressors/upward_compressor.rs` |
| Stereo-linked upward / downward expander with soft knee and range clamp | `src/synthesis/compressors/expander.rs` |
| Parallel / New York bus compressor and latency-compensated `StereoParallelBlend` | `src/synthesis/compressors/parallel_compressor.rs` |
| Multi-band stereo Dynamic EQ (TPT SVF bands + frequency-selective detectors) | `src/synthesis/filters/dynamic_eq.rs` |

## Spatial & Stereo Imaging

| Module | Path |
|---|---|
| 3-band stereo imager with bass-mono, correlation meter, and mono-safe guard | `src/synthesis/effects/stereo_imager.rs` |
| Haas precedence-effect delay and 6-tap early-reflection spatializer | `src/synthesis/effects/haas_spatializer.rs` |
| Structural binaural / HRTF panner (Woodworth ITD, Brown-Duda ILD, pinna cues) | `src/synthesis/effects/binaural_panner.rs` |
| Allocation-free hot-path verification for all Phase 2 processors | `tests/phase2_no_alloc.rs` |

## Phase 2 Integration

The new public API is reachable through:

- `o3dsp::synthesis::effects::{Oversampler, OversamplingFactor, Clipper, ClipperMode}`
- `o3dsp::synthesis::effects::{TubeSaturator, TubeTopology, TapeSaturator, TapeSpeed}`
- `o3dsp::synthesis::effects::{DiodeClipper, DiodeType, DiodeTopology, AsymmetricWaveshaper, AsymmetricCurve}`
- `o3dsp::synthesis::effects::{StereoImager, HaasSpatializer, HaasSide, BinauralPanner}`
- `o3dsp::synthesis::compressors::{UpwardCompressor, DetectorMode, Expander, ExpanderMode, ParallelCompressor, StereoParallelBlend, BlendMode}`
- `o3dsp::synthesis::filters::{DynamicEq, DynamicEqBandKind, DynamicEqMode, MAX_DYNAMIC_EQ_BANDS}`

Additive `mod.rs` edits:

- `src/synthesis/effects/mod.rs`
- `src/synthesis/compressors/mod.rs`
- `src/synthesis/filters/mod.rs`

## Phase 2 Design Notes

- `Oversampler` uses cascaded 31-tap 4-term Blackman-Harris windowed halfband FIR stages on fixed
  stack shift registers (`[f32; 16]` / `[f32; 9]`), achieving > 60 dB Nyquist-image rejection and
  exact unity DC gain with zero heap allocations. Nonlinear processors (`Clipper`, `TubeSaturator`,
  `TapeSaturator`, `DiodeClipper`, `AsymmetricWaveshaper`) include a fixed `[f32; 32]` dry
  latency-alignment ring buffer so `mix` stays phase-coherent under 2x/4x/8x oversampling.
- `DiodeClipper` solves the Shockley diode resistor-divider equation with a bounded 6-iteration
  Newton-Raphson solver clamped to the analytical logarithmic upper bound `u_cap`, preventing
  `exp()` overflow at extreme inputs.
- `DynamicEq` uses Andrew Simper's trapezoidal (TPT) SVF topology for both audio filtering and
  per-band sidechain detection, keeping rapid gain modulation smooth and unconditionally stable.
- `BinauralPanner` smooths azimuth in `(sin, cos)` vector space so panning across the `±180°` rear
  boundary is click-free.
- All Phase 2 parameter setters sanitize `NaN` / `±Inf` inputs before clamping so non-finite inputs
  cannot latch internal state.

## Phase 2 Verification

- `cargo test`: 553 library tests passed, 7 convolution no-alloc tests passed, 6 effects no-alloc
  tests passed, 5 existing no-alloc tests passed, 3 Phase 2 no-alloc tests passed, and 2 doctests
  passed.
- `cargo test --features dasp_support`: all tests passed.
- `cargo test --release`: all tests passed.
- `cargo check --all-targets`: clean, 0 warnings.
- `cargo doc --no-deps`: clean, 0 warnings.

---

# Phase 3 – Delay, Reverb & Modulation

Modules added without modifying existing implementations. Existing `mod.rs` files received only
additive `pub mod` and `pub use` declarations.

## Delay & Time-Based Effects

| Module | Path |
|---|---|
| Multi-tap & ping-pong stereo delay with damped feedback | `src/synthesis/effects/multitap_delay.rs` |
| 3-head magnetic tape delay (wow, flutter, feedback saturation) | `src/synthesis/effects/tape_delay.rs` |
| 16-voice granular delay (pitch shift, reverse, spray, spread, freeze) | `src/synthesis/effects/granular_delay.rs` |
| Dual-head crossfading reverse stereo delay | `src/synthesis/effects/reverse_delay.rs` |
| Seamless overlap-add freeze delay / infinite sustain looper | `src/synthesis/effects/freeze_delay.rs` |

## Reverb & Diffusion

| Module | Path |
|---|---|
| Dattorro (1997) figure-eight stereo plate reverb | `src/synthesis/effects/plate_reverb.rs` |
| Physical 3-spring mechanical reverb tank with 20-stage dispersion | `src/synthesis/effects/spring_reverb.rs` |
| Unitary 4-channel cascaded Walsh-Hadamard diffusion network | `src/synthesis/effects/diffusion_network.rs` |
| 8-channel advanced FDN (Hadamard/Householder, 2-band T60, freeze) | `src/synthesis/effects/advanced_fdn.rs` |

## Modulation & LFOs

| Module | Path |
|---|---|
| Dedicated tremolo (Mono, StereoPan, Harmonic dual-band) | `src/synthesis/effects/tremolo.rs` |
| Dedicated Doppler pitch-modulation vibrato | `src/synthesis/effects/vibrato.rs` |
| Stereo auto-panner (ConstantPower / Linear, 5 shapes) | `src/synthesis/effects/auto_pan.rs` |
| Leslie-style dual-rotor rotary speaker simulation | `src/synthesis/effects/rotary_speaker.rs` |
| 12-shape morphing LFO (bank scan, skew, bend, slew, tempo sync, one-shot) | `src/synthesis/modulators/morphing_lfo.rs` |
| Allocation-free hot-path verification for all Phase 3 processors | `tests/phase3_no_alloc.rs` |

## Phase 3 Integration

The new public API is reachable through:

- `o3dsp::synthesis::effects::{MultiTapDelay, DelayTap, DelayRouting, MAX_DELAY_TAPS, TapeDelay}`
- `o3dsp::synthesis::effects::{GranularDelay, MAX_GRAIN_VOICES, ReverseDelay, FreezeDelay}`
- `o3dsp::synthesis::effects::{PlateReverb, SpringReverb, DiffusionNetwork, MAX_DIFFUSION_STAGES, AdvancedFdn, FdnMatrix}`
- `o3dsp::synthesis::effects::{Tremolo, TremoloMode, TremoloWaveform, Vibrato, VibratoWaveform}`
- `o3dsp::synthesis::effects::{AutoPan, AutoPanShape, PanLaw, RotarySpeaker, RotarySpeed}`
- `o3dsp::synthesis::modulators::{MorphingLfo, MorphingLfoShape, LfoPolarity}`

Additive `mod.rs` edits:

- `src/synthesis/effects/mod.rs`
- `src/synthesis/modulators/mod.rs`

## Phase 3 Design Notes

- `ReverseDelay` and `FreezeDelay` use complementary `sin^2(pi * phase)` / `cos^2(pi * phase)`
  dual-head crossfades so continuous reverse playback and freeze looping remain click-free without
  runtime allocations.
- `AdvancedFdn` uses a 1-pole crossover (`lp` + `hp`) inside each of its 8 modulated delay lines
  to achieve independent low- and high-frequency T60 decay times (`g_low * lp + g_high * hp`),
  staying unconditionally stable (`|g| < 1`) and switching to a lossless unitary loop when frozen.
- `RotarySpeaker` models independent horn (`0.8 s` / `1.1 s`) and drum (`2.5 s` / `3.2 s`)
  mechanical inertia over an 800 Hz 4th-order Linkwitz-Riley crossover with dual-mic Doppler
  delay lines and off-axis HF shading.
- `MorphingLfo` supports continuous 2-shape morphing as well as single-knob 5-shape bank scanning
  (`Sine -> Triangle -> SawUp -> Square -> SampleAndHold`) with phase skew, curve bend, slew
  limiting, tempo sync, quadrature output, and one-shot mode.

## Phase 3 Verification

- `cargo test`: 606 library tests passed, 7 convolution no-alloc tests passed, 6 effects no-alloc
  tests passed, 5 existing no-alloc tests passed, 3 Phase 2 no-alloc tests passed, 3 Phase 3
  no-alloc tests passed, and 2 doctests passed.
- `cargo test --features dasp_support`: 607 library tests and all integration/doctests passed.
- `cargo test --release`: 606 library tests and all integration/doctests passed.
- `cargo check --all-targets`: clean, 0 warnings.
- `cargo doc --no-deps`: clean, 0 warnings.

---

# Phase 4 – Analysis, Detection & Utilities

Modules added without modifying existing implementations. Existing `mod.rs` files received only
additive `pub mod` and `pub use` declarations.

## Analysis, Detection & Metering

| Module | Path |
|---|---|
| FFT-accelerated YIN pitch detector with parabolic lag refinement | `src/synthesis/spectral/pitch_detector.rs` |
| Adaptive onset / transient detector (SpectralFlux, HFC, EnergyDerivative) | `src/synthesis/spectral/onset_detector.rs` |
| 4x oversampled ITU-R BS.1770-4 style True Peak meter (dBTP) | `src/synthesis/metering/true_peak_meter.rs` |

## Spectral, Frequency Shifting & Vocoder

| Module | Path |
|---|---|
| STFT spectral freeze-and-scrub processor with blur and phase randomization | `src/synthesis/effects/spectral_freeze.rs` |
| Bode-style SSB frequency shifter (4+4 Hilbert allpass network) | `src/synthesis/effects/frequency_shifter.rs` |
| Multi-band channel vocoder (4–32 TPT SVF bands, formant shift, sibilance) | `src/synthesis/effects/vocoder.rs` |

## Anti-Aliasing & Gain Staging Utilities

| Module | Path |
|---|---|
| `StereoOversampler`, `Adaa1` (ADAA1 waveshaper), `poly_blep`, `poly_blamp` | `src/synthesis/utils/anti_aliasing.rs` |
| `GainStage` and `AutoGainCompensator` (gated RMS loudness matching) | `src/synthesis/utils/gain_staging.rs` |
| Allocation-free hot-path verification for all Phase 4 modules | `tests/phase4_no_alloc.rs` |

## Phase 4 Integration

The new public API is reachable through:

- `o3dsp::synthesis::spectral::{YinPitchDetector, PitchEstimate, OnsetDetector, OnsetMethod, OnsetEvent}`
- `o3dsp::synthesis::effects::{SpectralFreeze, FrequencyShifter, SidebandMode, Vocoder, MAX_VOCODER_BANDS}`
- `o3dsp::synthesis::metering::TruePeakMeter`
- `o3dsp::synthesis::utils::{StereoOversampler, Adaa1, AdaaCurve, poly_blep, poly_blamp, GainStage, AutoGainCompensator}`

Additive `mod.rs` edits:

- `src/synthesis/spectral/mod.rs`
- `src/synthesis/effects/mod.rs`
- `src/synthesis/metering/mod.rs`
- `src/synthesis/utils/mod.rs`

## Phase 4 Design Notes

- `YinPitchDetector` computes exact cross-correlations via `IFFT(conj(FFT(a)) * FFT(b))` combined
  with `O(1)` prefix-sum window energies, reducing complexity from `O(W^2)` to `O(N log N)` with
  zero hot-path allocations.
- `FrequencyShifter` uses Olli Niemitalo's 4+4 cascaded 2nd-order Hilbert allpass pair for
  zero-latency ~30 dB sideband rejection.
- `TruePeakMeter` uses a 4-phase × 12-tap Blackman-Harris windowed sinc FIR interpolator on fixed
  stack shift registers to detect inter-sample peaks (including the classic `+3 dB` `Fs/4`
  45°-shifted sine overshoot).
- `Adaa1` evaluates overflow-safe analytic antiderivatives `F1(x)` (in `f64` internally for
  numerical precision) to suppress aliasing at zero latency.

## Phase 4 Verification

- `cargo test`: 639 library tests passed, 7 convolution no-alloc tests passed, 6 effects no-alloc
  tests passed, 5 existing no-alloc tests passed, 3 Phase 2 no-alloc tests passed, 3 Phase 3
  no-alloc tests passed, 3 Phase 4 no-alloc tests passed, and 2 doctests passed.
- `cargo test --features dasp_support`: 640 library tests and all integration/doctests passed.
- `cargo test --release`: 639 library tests and all integration/doctests passed.
- `cargo check --all-targets`: clean, 0 warnings.
- `cargo doc --no-deps`: clean, 0 warnings.

---

# Phase 5 – Advanced Synthesis & Filter Extensions

Modules added without modifying existing implementations. Existing `mod.rs` files received only
additive `pub mod` and `pub use` declarations.

## Advanced Synthesis

| Module | Path |
|---|---|
| 6-operator DX-style FM engine (`AdvancedFmSynth`) | `src/synthesis/oscillators/advanced_fm.rs` |
| Unified waveguide + modal resonator instrument (`WaveguideModalInstrument`) | `src/synthesis/oscillators/waveguide_modal.rs` |
| Closed-loop mass-spring-damper scanned synth (`ScannedSynth`) | `src/synthesis/oscillators/scanned_synth.rs` |
| Pre-allocated granular cloud engine (`GranularCloudEngine`) | `src/synthesis/oscillators/granular_cloud.rs` |
| 2D X/Y bilinear 4-corner wavetable morphing oscillator (`VectorMorphOscillator`) | `src/synthesis/oscillators/vector_morph.rs` |
| Real-time recurrence-oscillator additive partial bank (`AdditivePartialBank`) | `src/synthesis/spectral/partial_bank.rs` |

## Filter Extensions

| Module | Path |
|---|---|
| ISO 10/31-band Constant-Q / Proportional-Q Graphic EQ (`ConstantQGraphicEq`) | `src/synthesis/filters/constant_q_graphic_eq.rs` |
| Envelope & spectral-centroid modulated adaptive filter (`DynamicAdaptiveFilter`) | `src/synthesis/filters/dynamic_adaptive_filter.rs` |
| Multi-band TPT SVF bank with continuous LP->BP->HP->Notch morph (`MorphingSvfBank`) | `src/synthesis/filters/morphing_svf_bank.rs` |
| Allocation-free hot-path verification for all Phase 5 modules | `tests/phase5_no_alloc.rs` |

## Phase 5 Integration

The new public API is reachable through:

- `o3dsp::synthesis::oscillators::{AdvancedFmSynth, FmAlgorithm, FmEnvelopeParams, FmOperatorParams, NUM_FM_OPERATORS}`
- `o3dsp::synthesis::oscillators::{WaveguideModalInstrument, ExcitationModel, ModalBodyPreset, MAX_RESONANT_MODES}`
- `o3dsp::synthesis::oscillators::{ScannedSynth, HammerShape, DEFAULT_SCANNED_NODES, MAX_SCANNED_NODES}`
- `o3dsp::synthesis::oscillators::{GranularCloudEngine, GrainScheduleMode, GrainWindow, MAX_CLOUD_GRAINS}`
- `o3dsp::synthesis::oscillators::{VectorMorphOscillator, CornerWaveform, TrajectoryMode}`
- `o3dsp::synthesis::spectral::{AdditivePartialBank, FormantBand, MAX_BANK_PARTIALS, MAX_FORMANT_BANDS}`
- `o3dsp::synthesis::filters::{ConstantQGraphicEq, GraphicEqLayout, GraphicEqTopology, ISO_10_BAND_FREQS, ISO_31_BAND_FREQS, MAX_GRAPHIC_EQ_BANDS}`
- `o3dsp::synthesis::filters::{DynamicAdaptiveFilter, AdaptiveModSource, AdaptiveTarget, AdaptiveFilterMode}`
- `o3dsp::synthesis::filters::{MorphingSvfBank, SvfBankRouting, MAX_SVF_BANK_BANDS}`

Additive `mod.rs` edits:

- `src/synthesis/oscillators/mod.rs`
- `src/synthesis/spectral/mod.rs`
- `src/synthesis/filters/mod.rs`

## Phase 5 Design Notes

- `AdvancedFmSynth` evaluates 8 classic DX-style DAGs in descending operator order and stabilizes
  operator 6 self-feedback with a 2-sample averaging filter (`0.5 * (y[n-1] + y[n-2])`) to prevent
  period-2 oscillation at maximum feedback.
- `WaveguideModalInstrument` combines cubic Hermite fractional delay, 1st-order allpass dispersion,
  and four physical excitation models (`PluckedString`, `BowedString`, `ReedWind`, `BrassLip`) with
  an 8-mode parallel resonant body.
- `ScannedSynth` runs a decimated symplectic mass-spring-damper ring on fixed stack arrays, scanned
  at audio pitch via 4-point Hermite interpolation and DC-blocked.
- `GranularCloudEngine` pre-allocates a 32-grain pool and 512-sample Hann/Tukey/Gaussian window
  LUTs with zero hot-path trig or allocations.
- `VectorMorphOscillator` builds 8-level band-limited mipmaps per corner (Lanczos-windowed harmonics
  and DFT band-limiting for custom tables) and performs trilinear mip + bilinear X/Y morphing.
- `AdditivePartialBank` uses coupled-form complex-phasor recurrence oscillators with fast
  amplitude-preserving renormalization (`1.5 - 0.5 * r^2`) and control-stride coefficient updates.
- `ConstantQGraphicEq` uses `f64` biquad states/coefficients for numerical stability at 20 Hz / 96 kHz
  and supports both cascaded peaking and parallel unity-peak bandpass summing with proportional-Q.
- `DynamicAdaptiveFilter` uses an O(1) Hjorth-mobility spectral centroid estimator alongside an
  attack/release envelope follower to modulate a zero-delay-feedback TPT SVF.
- `MorphingSvfBank` stacks up to 8 TPT SVF bands in parallel or serial routing with continuous
  `LP -> BP -> HP -> Notch` morphing and logarithmic octave frequency spread.

## Phase 5 Verification

- `cargo test --workspace`: 665 library tests passed, 7 convolution no-alloc tests passed, 6 effects
  no-alloc tests passed, 5 existing no-alloc tests passed, 3 Phase 2 no-alloc tests passed, 3 Phase 3
  no-alloc tests passed, 3 Phase 4 no-alloc tests passed, 2 Phase 5 no-alloc tests passed, and 2
  doctests passed (0 warnings).


SpectralTimbreExtractor - src/analysis/spectral_timbre.rs
OnsetClassifier - src/analysis/onset_classifier.rs
StructuralSegmenter - src/analysis/structural_segmenter.rs
AudioSimilarityMatcher - src/analysis/audio_similarity.rs
MultiStageWaveshaper - src/distortion/multi_stage_waveshaper.rs
AdaptiveDistortion - src/distortion/adaptive_distortion.rs
ChebyshevWaveshaper - src/distortion/chebyshev_waveshaper.rs
DynamicWaveshaper - src/distortion/dynamic_waveshaper.rs

DigitalArtifactDegrader - src/distortion/digital_artifacts.rs
StutterRepeatEngine - src/effects/stutter_repeat.rs
GlitchSliceDelay - src/effects/glitch_delay.rs
TapeVinylStop - src/effects/tape_vinyl_stop.rs
LiveLoopLooper - src/effects/live_loop_capture.rs
AmbisonicsCodec - src/spatial/ambisonics.rs
ObjectSpatialPanner - src/spatial/object_panner.rs
RoomSimulator - src/spatial/room_simulator.rs
SpectralBlur - src/spectral/spectral_blur.rs
SpectralGateExpander - src/spectral/spectral_gate_expander.rs
SpectralCompressor - src/spectral/spectral_compressor.rs
HpssSeparator - src/spectral/hpss.rs
SpectralDelay - src/spectral/spectral_delay.rs
SpectralNoiseReducer - src/spectral/spectral_noise_reducer.rs
PhaseVocoderEngine - src/spectral/phase_vocoder.rs
TransientSplitter - src/dynamics/transient_splitter.rs

MultibandTransientDesigner - src/dynamics/multiband_transient_designer.rs
AdaptiveSidechainDucker - src/dynamics/adaptive_sidechain_ducker.rs
AutoGainStager - src/dynamics/auto_gain_stager.rs
ModulationMatrix - src/modulation/mod_matrix.rs
DopplerMotionProcessor - src/spatial/doppler_motion.rs
EarlyReflectionGenerator - src/spatial/early_reflections.rs
AsyncGranularCloud - src/granular/async_granular_cloud.rs
PsolaProcessor - src/granular/psola.rs

ModalResonatorBank - src/synthesis/physical/modal_resonator_bank.rs
WaveguideExcitationBlocks - src/synthesis/physical/waveguide_blocks.rs
StereoCorrelationMeter - src/synthesis/metering/stereo_correlation.rs
GraphLatencyCompensator - src/audio/graph/pdc_graph_walker.rs
TrueIspProtector - src/dynamics/true_isp_protector.rs
ChordKeyEstimator - src/analysis/chord_key_estimator.rs
BeatDownbeatTracker - src/analysis/beat_downbeat_tracker.rs
PredominantMelodyTracker - src/analysis/predominant_melody.rs
KalmanAudioFilter - src/synthesis/Fringe/kalman_filter.rs
BilateralAudioFilter - src/synthesis/Fringe/bilateral_filter.rs
ParticleAudioFilter - src/synthesis/Fringe/particle_filter.rs
SavitzkyGolayFilter - src/synthesis/Fringe/savitzky_golay.rs
SobelScharrFilter - src/synthesis/Fringe/sobel_scharr.rs
UniqueDspRig - src/synthesis/Fringe/unique_dsp_rig.rs
LowPassGate - src/synthesis/filters/low_pass_gate.rs
ScannedWavetableOscillator - src/synthesis/oscillators/scanned_wavetable_osc.rs
ChaoticFdn - src/synthesis/effects/chaotic_fdn.rs
NonlinearModalBank - src/synthesis/physical/nonlinear_modal_bank.rs
SergeWaveMultiplier - src/distortion/serge_wave_multiplier.rs
DispersionNetwork - src/synthesis/effects/dispersion_network.rs
CellularAutomataProcessor - src/synthesis/modulators/cellular_automata.rs
AdaptiveCoeffFilter - src/synthesis/filters/adaptive_coeff_filter.rs
HarmonicGrainResonator - src/synthesis/Fringe/harmonic_grain_resonator.rs
FormantSpectralReverb - src/synthesis/Fringe/formant_spectral_reverb.rs
SubHarmonicSaturator - src/synthesis/Fringe/sub_harmonic_saturator.rs
SympatheticStringNetwork - src/synthesis/Fringe/sympathetic_string_network.rs

EdsmVoice - src/synthesis/spectral/edsm_voice.rs
FormantWavefolder - src/synthesis/oscillators/formant_wavefolder.rs
SubHarmonicLattice - src/synthesis/oscillators/sub_harmonic_lattice.rs
SympatheticWaveguide - src/synthesis/physical/sympathetic_waveguide.rs
TransientTapeDrift - src/synthesis/effects/transient_tape_drift.rs

## Normalized Module Index (Phases 1–5 & Tests)

Expander - src/synthesis/compressors/expander.rs
MultibandCompressor - src/synthesis/compressors/multiband_compressor.rs
ParallelCompressor - src/synthesis/compressors/parallel_compressor.rs
SidechainCompressor - src/synthesis/compressors/sidechain_compressor.rs
SidechainDetector - src/synthesis/compressors/sidechain_detector.rs
SidechainGate - src/synthesis/compressors/sidechain_gate.rs
UpwardCompressor - src/synthesis/compressors/upward_compressor.rs
AdvancedFdn - src/synthesis/effects/advanced_fdn.rs
AsymmetricWaveshaper - src/synthesis/effects/asymmetric_waveshaper.rs
AutoPan - src/synthesis/effects/auto_pan.rs
BinauralPanner - src/synthesis/effects/binaural_panner.rs
Clipper - src/synthesis/effects/clipper.rs
ConvolverConfig - src/synthesis/effects/convolution/convolver.rs
DirectConvolver - src/synthesis/effects/convolution/direct.rs
Error - src/synthesis/effects/convolution/error.rs
HybridConvolver - src/synthesis/effects/convolution/hybrid.rs
ImpulseResponse - src/synthesis/effects/convolution/ir.rs
PartitionedConvolver - src/synthesis/effects/convolution/partitioned.rs
StereoConvolver - src/synthesis/effects/convolution/stereo.rs
TrueStereoConvolver - src/synthesis/effects/convolution/true_stereo.rs
Util - src/synthesis/effects/convolution/util.rs
DiffusionNetwork - src/synthesis/effects/diffusion_network.rs
DiodeClipper - src/synthesis/effects/diode_clipper.rs
FormantShifter - src/synthesis/effects/formant_shifter.rs
FreezeDelay - src/synthesis/effects/freeze_delay.rs
FrequencyShifter - src/synthesis/effects/frequency_shifter.rs
GranularDelay - src/synthesis/effects/granular_delay.rs
HaasSpatializer - src/synthesis/effects/haas_spatializer.rs
MidSideCodec - src/synthesis/effects/mid_side/codec.rs
MidSideCompressor - src/synthesis/effects/mid_side/compressor.rs
MidSideProcessor - src/synthesis/effects/mid_side/processor.rs
MultiTapDelay - src/synthesis/effects/multitap_delay.rs
Oversampler - src/synthesis/effects/oversampler.rs
PitchShifter - src/synthesis/effects/pitch_shifter.rs
PlateReverb - src/synthesis/effects/plate_reverb.rs
ReverseDelay - src/synthesis/effects/reverse_delay.rs
RotarySpeaker - src/synthesis/effects/rotary_speaker.rs
SpectralEnvelope - src/synthesis/effects/spectral_envelope.rs
SpectralFreeze - src/synthesis/effects/spectral_freeze.rs
SpringReverb - src/synthesis/effects/spring_reverb.rs
StereoImager - src/synthesis/effects/stereo_imager.rs
StftEngine - src/synthesis/effects/stft_engine.rs
TapeDelay - src/synthesis/effects/tape_delay.rs
TapeSaturator - src/synthesis/effects/tape_saturator.rs
TimeStretcher - src/synthesis/effects/time_stretcher.rs
Tremolo - src/synthesis/effects/tremolo.rs
TubeSaturator - src/synthesis/effects/tube_saturator.rs
Vibrato - src/synthesis/effects/vibrato.rs
Vocoder - src/synthesis/effects/vocoder.rs
ConstantQGraphicEq - src/synthesis/filters/constant_q_graphic_eq.rs
DynamicAdaptiveFilter - src/synthesis/filters/dynamic_adaptive_filter.rs
DynamicEq - src/synthesis/filters/dynamic_eq.rs
MorphingSvfBank - src/synthesis/filters/morphing_svf_bank.rs
TruePeakMeter - src/synthesis/metering/true_peak_meter.rs
MorphingLfo - src/synthesis/modulators/morphing_lfo.rs
AdvancedFmSynth - src/synthesis/oscillators/advanced_fm.rs
GranularCloudEngine - src/synthesis/oscillators/granular_cloud.rs
ScannedSynth - src/synthesis/oscillators/scanned_synth.rs
VectorMorphOscillator - src/synthesis/oscillators/vector_morph.rs
WaveguideModalInstrument - src/synthesis/oscillators/waveguide_modal.rs
OnsetDetector - src/synthesis/spectral/onset_detector.rs
AdditivePartialBank - src/synthesis/spectral/partial_bank.rs
YinPitchDetector - src/synthesis/spectral/pitch_detector.rs
Adaa1 - src/synthesis/utils/anti_aliasing.rs
AutoGainCompensator - src/synthesis/utils/gain_staging.rs
ConvolutionNoAllocTests - tests/convolution_no_alloc.rs
EffectsNoAllocTests - tests/effects_no_alloc.rs
Phase2NoAllocTests - tests/phase2_no_alloc.rs
Phase3NoAllocTests - tests/phase3_no_alloc.rs
Phase4NoAllocTests - tests/phase4_no_alloc.rs
Phase5NoAllocTests - tests/phase5_no_alloc.rs
FringeNoAllocTests - tests/fringe_no_alloc.rs
