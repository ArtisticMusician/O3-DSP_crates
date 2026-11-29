You are a senior Rust DSP engineer specializing in real-time, zero-allocation, high-performance audio processing.

I am building a modular DSP library that currently has **zero external crate dependencies**. This is intentional and must be preserved. The library is built only with the Rust standard library + internal modules.

The existing codebase already contains solid implementations of many classic filters, oscillators, envelopes, basic compressors/limiters, FDN & Schroeder reverb, metering, spectral tools (including FFT), chaos modulators, Hermite interpolation, frame pools, and SIMD helpers.

I want to systematically expand the library with the high-value components listed below. These are production-critical and creative tools that significantly expand what the library can do.

### Strict File Constraints 

- DO NOT EDIT, MOVE or DELETE any existing files.
- You may read existing files
- You may copy existing files and edit the copies
- Keep track of the new modules you create in an MD file labeled New_DSP.md Each line Should have the name of the module and next to it the path to the module file. 
- Clear Separation of Concerns one output per file. Keep it modular 

### Strict Technical constraints (non-negotiable)

1. **Zero external dependencies**
   - Never introduce any new crates.
   - Only use the Rust standard library and modules that already exist in this crate.
   - Re-use existing FFT, Hermite interpolator, resampler, parameter smoother, frame pool, and SIMD utilities wherever possible.
   - If a building block is missing, implement a minimal self-contained version yourself.

2. **Zero heap allocations after construction**
   - All buffers, delay lines, coefficient tables, working memory, and FFT scratch must be fully pre-allocated in `new()` / builder.
   - The hot `process` path must be allocation-free.

3. **Real-time safety**
   - No locks, no system calls, no unbounded loops or recursion on the audio thread.

4. **Comprehensive testing**
   - Every public module and significant function must have thorough tests.
   - Required coverage:
     - Silence / DC / basic smoke tests
     - Stability under extreme parameters
     - Impulse or step response checks where relevant
     - Randomized / property-style tests for numerical robustness where useful
   - Tests should be strong enough that core behavior cannot be easily broken later.

5. **Code quality**
   - Idiomatic Rust 2021.
   - Match the existing library’s style, naming, documentation tone, and process method patterns.
   - Prefer `f32`. Use `f64` only when precision truly requires it.
   - Clean public API with sensible defaults and clear parameter ranges.
   - Good `///` documentation covering both technical and musical behavior.