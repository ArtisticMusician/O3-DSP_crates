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
