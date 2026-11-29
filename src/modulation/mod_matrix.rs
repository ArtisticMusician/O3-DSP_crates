//! Fixed-capacity, zero-allocation audio-rate and control-rate modulation matrix.
//!
//! Pre-allocates all source registers, destination accumulators, and routing slots
//! on the stack (`MAX_MOD_SOURCES = 32`, `MAX_MOD_DESTINATIONS = 32`, `MAX_MOD_SLOTS = 64`),
//! guaranteeing zero heap allocations during both construction and audio-thread evaluation.
//!
//! Supports:
//! - Source-to-destination routing with optional secondary `via_source` depth scaling
//! - Four response curves (`Linear`, `Exponential`, `Logarithmic`, `SCurve`)
//! - `Bipolar` (`-1..=1`) and `Unipolar` (`0..=1`) polarity modes
//! - Dual-rate evaluation: `Control` (updated once per block or via `process_control`) and
//!   `Audio` (evaluated per sample with optional destination smoothing)

use crate::synthesis::utils::ParameterSmoother;

/// Maximum number of modulation sources.
pub const MAX_MOD_SOURCES: usize = 32;
/// Maximum number of modulation destinations.
pub const MAX_MOD_DESTINATIONS: usize = 32;
/// Maximum number of simultaneous routing slots.
pub const MAX_MOD_SLOTS: usize = 64;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

#[inline(always)]
fn sanitize_unbounded(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        fallback
    }
}

/// Transfer curve applied to a modulation source before depth scaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModCurve {
    /// Identity mapping (`y = x`).
    #[default]
    Linear,
    /// Concave-up exponential mapping (`x^p` preserving sign).
    Exponential,
    /// Concave-down logarithmic-like mapping (`sign(x) * (1 - (1 - |x|)^p)`).
    Logarithmic,
    /// Smoothstep S-curve (`3x^2 - 2x^3` blended by `curve_amount`).
    SCurve,
}

/// Polarity interpretation of a modulation slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModPolarity {
    /// Source is treated in `[-1.0, 1.0]`.
    #[default]
    Bipolar,
    /// Source is mapped/clamped to `[0.0, 1.0]`.
    Unipolar,
}

/// Evaluation rate of a modulation slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModRate {
    /// Evaluated once per control update / block.
    #[default]
    Control,
    /// Evaluated every audio sample.
    Audio,
}

/// Evaluate a modulation response curve on `input` (`-1.0..=1.0`) with `amount` (`0.0..=1.0`).
#[inline(always)]
pub fn eval_curve(input: f32, curve: ModCurve, amount: f32, polarity: ModPolarity) -> f32 {
    let raw = sanitize(input, 0.0, -1.0, 1.0);
    let x = match polarity {
        ModPolarity::Bipolar => raw,
        ModPolarity::Unipolar => (0.5 * (raw + 1.0)).clamp(0.0, 1.0),
    };
    let amt = sanitize(amount, 0.5, 0.0, 1.0);

    match curve {
        ModCurve::Linear => x,
        ModCurve::Exponential => {
            let p = 1.0 + 3.0 * amt;
            let mag = x.abs().powf(p);
            if x < 0.0 {
                -mag
            } else {
                mag
            }
        }
        ModCurve::Logarithmic => {
            let p = 1.0 + 3.0 * amt;
            let mag = 1.0 - (1.0 - x.abs()).clamp(0.0, 1.0).powf(p);
            if x < 0.0 {
                -mag
            } else {
                mag
            }
        }
        ModCurve::SCurve => {
            let mag = x.abs();
            let smooth = mag * mag * (3.0 - 2.0 * mag);
            let blended = mag + (smooth - mag) * amt;
            if x < 0.0 {
                -blended
            } else {
                blended
            }
        }
    }
}

/// A single modulation routing slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModSlot {
    pub active: bool,
    pub source: usize,
    pub destination: usize,
    pub via_source: Option<usize>,
    pub depth: f32,
    pub curve: ModCurve,
    pub curve_amount: f32,
    pub polarity: ModPolarity,
    pub rate: ModRate,
}

impl Default for ModSlot {
    fn default() -> Self {
        Self {
            active: false,
            source: 0,
            destination: 0,
            via_source: None,
            depth: 0.0,
            curve: ModCurve::Linear,
            curve_amount: 0.5,
            polarity: ModPolarity::Bipolar,
            rate: ModRate::Control,
        }
    }
}

/// Configuration for one modulation destination channel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DestinationConfig {
    pub base_value: f32,
    pub min_value: f32,
    pub max_value: f32,
    pub smoothing_ms: f32,
}

impl Default for DestinationConfig {
    fn default() -> Self {
        Self {
            base_value: 0.0,
            min_value: -1.0,
            max_value: 1.0,
            smoothing_ms: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct DestinationState {
    config: DestinationConfig,
    control_offset: f32,
    audio_offset: f32,
    current_value: f32,
    smoother: ParameterSmoother,
}

/// Real-time, zero-allocation modulation routing matrix.
#[derive(Debug, Clone)]
pub struct ModulationMatrix {
    sample_rate: f32,
    sources: [f32; MAX_MOD_SOURCES],
    slots: [ModSlot; MAX_MOD_SLOTS],
    destinations: [DestinationState; MAX_MOD_DESTINATIONS],
}

impl Default for ModulationMatrix {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl ModulationMatrix {
    /// Create a new [`ModulationMatrix`] with all slots inactive and zeroed states.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1_000.0, 768_000.0);
        let default_dest = DestinationState {
            config: DestinationConfig::default(),
            control_offset: 0.0,
            audio_offset: 0.0,
            current_value: 0.0,
            smoother: ParameterSmoother::new(sr, 0.0, 0.0),
        };
        Self {
            sample_rate: sr,
            sources: [0.0; MAX_MOD_SOURCES],
            slots: [ModSlot::default(); MAX_MOD_SLOTS],
            destinations: [default_dest; MAX_MOD_DESTINATIONS],
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Set a source register value (clamped to `-1.0..=1.0`, `NaN` becomes `0.0`).
    #[inline(always)]
    pub fn set_source(&mut self, source_idx: usize, value: f32) {
        if source_idx < MAX_MOD_SOURCES {
            self.sources[source_idx] = sanitize(value, 0.0, -1.0, 1.0);
        }
    }

    /// Read a source register value.
    #[inline(always)]
    pub fn source(&self, source_idx: usize) -> f32 {
        if source_idx < MAX_MOD_SOURCES {
            self.sources[source_idx]
        } else {
            0.0
        }
    }

    /// Configure a destination's base value, bounds, and smoothing time.
    pub fn set_destination_config(&mut self, dest_idx: usize, config: DestinationConfig) {
        if dest_idx < MAX_MOD_DESTINATIONS {
            let min_v = sanitize_unbounded(config.min_value, -1.0);
            let max_v = sanitize_unbounded(config.max_value, 1.0).max(min_v);
            let base_v = sanitize(config.base_value, 0.0, min_v, max_v);
            let smooth_ms = sanitize(config.smoothing_ms, 0.0, 0.0, 1000.0);

            let d = &mut self.destinations[dest_idx];
            d.config = DestinationConfig {
                base_value: base_v,
                min_value: min_v,
                max_value: max_v,
                smoothing_ms: smooth_ms,
            };
            d.smoother.set_time(self.sample_rate, smooth_ms);
            d.smoother.reset(base_v);
            d.current_value = base_v;
        }
    }

    /// Update only a destination's base value, preserving its bounds and smoothing.
    #[inline(always)]
    pub fn set_destination_base(&mut self, dest_idx: usize, base_value: f32) {
        if dest_idx < MAX_MOD_DESTINATIONS {
            let d = &mut self.destinations[dest_idx];
            d.config.base_value = sanitize(
                base_value,
                d.config.base_value,
                d.config.min_value,
                d.config.max_value,
            );
        }
    }

    /// Add a routing slot into the first free slot index. Returns `Some(slot_idx)` or `None` if full.
    pub fn add_slot(&mut self, mut slot: ModSlot) -> Option<usize> {
        if slot.source >= MAX_MOD_SOURCES || slot.destination >= MAX_MOD_DESTINATIONS {
            return None;
        }
        slot.active = true;
        slot.depth = sanitize_unbounded(slot.depth, 0.0);
        slot.curve_amount = sanitize(slot.curve_amount, 0.5, 0.0, 1.0);
        if let Some(via) = slot.via_source {
            if via >= MAX_MOD_SOURCES {
                slot.via_source = None;
            }
        }
        for (idx, s) in self.slots.iter_mut().enumerate() {
            if !s.active {
                *s = slot;
                return Some(idx);
            }
        }
        None
    }

    /// Overwrite a specific slot index.
    pub fn set_slot(&mut self, slot_idx: usize, mut slot: ModSlot) -> bool {
        if slot_idx >= MAX_MOD_SLOTS
            || slot.source >= MAX_MOD_SOURCES
            || slot.destination >= MAX_MOD_DESTINATIONS
        {
            return false;
        }
        slot.depth = sanitize_unbounded(slot.depth, 0.0);
        slot.curve_amount = sanitize(slot.curve_amount, 0.5, 0.0, 1.0);
        if let Some(via) = slot.via_source {
            if via >= MAX_MOD_SOURCES {
                slot.via_source = None;
            }
        }
        self.slots[slot_idx] = slot;
        true
    }

    /// Deactivate a slot.
    pub fn remove_slot(&mut self, slot_idx: usize) {
        if slot_idx < MAX_MOD_SLOTS {
            self.slots[slot_idx].active = false;
        }
    }

    /// Deactivate all routing slots.
    pub fn clear_slots(&mut self) {
        for s in &mut self.slots {
            s.active = false;
        }
    }

    /// Update the depth of an existing slot.
    #[inline(always)]
    pub fn set_slot_depth(&mut self, slot_idx: usize, depth: f32) {
        if slot_idx < MAX_MOD_SLOTS {
            self.slots[slot_idx].depth = sanitize_unbounded(depth, 0.0);
        }
    }

    /// Count of currently active routing slots.
    pub fn active_slot_count(&self) -> usize {
        self.slots.iter().filter(|s| s.active).count()
    }

    #[inline(always)]
    fn eval_slot(&self, slot: &ModSlot) -> f32 {
        let src_val = self.sources[slot.source];
        let shaped = eval_curve(src_val, slot.curve, slot.curve_amount, slot.polarity);
        let via_scale = match slot.via_source {
            Some(v) => 0.5 * (self.sources[v] + 1.0),
            None => 1.0,
        };
        shaped * slot.depth * via_scale
    }

    /// Evaluate all [`ModRate::Control`] slots once and update destination control offsets.
    pub fn process_control(&mut self) {
        for d in &mut self.destinations {
            d.control_offset = 0.0;
        }
        for i in 0..MAX_MOD_SLOTS {
            let slot = self.slots[i];
            if slot.active && slot.rate == ModRate::Control {
                let contrib = self.eval_slot(&slot);
                self.destinations[slot.destination].control_offset += contrib;
            }
        }
    }

    /// Evaluate all [`ModRate::Audio`] slots for one sample and update destination values.
    #[inline(always)]
    pub fn process_sample(&mut self) {
        for d in &mut self.destinations {
            d.audio_offset = 0.0;
        }
        for i in 0..MAX_MOD_SLOTS {
            let slot = self.slots[i];
            if slot.active && slot.rate == ModRate::Audio {
                let contrib = self.eval_slot(&slot);
                self.destinations[slot.destination].audio_offset += contrib;
            }
        }
        for d in &mut self.destinations {
            let raw = d.config.base_value + d.control_offset + d.audio_offset;
            let clamped = raw.clamp(d.config.min_value, d.config.max_value);
            if d.config.smoothing_ms > 0.0 {
                d.smoother.set_target(clamped);
                d.current_value = d.smoother.process_sample();
            } else {
                d.current_value = clamped;
            }
        }
    }

    /// Evaluate control-rate slots once, then step audio-rate slots `num_samples` times.
    pub fn process_block(&mut self, num_samples: usize) {
        self.process_control();
        for _ in 0..num_samples {
            self.process_sample();
        }
    }

    /// Current clamped & smoothed value of `dest_idx`.
    #[inline(always)]
    pub fn destination_value(&self, dest_idx: usize) -> f32 {
        if dest_idx < MAX_MOD_DESTINATIONS {
            self.destinations[dest_idx].current_value
        } else {
            0.0
        }
    }

    /// Current un-clamped modulation offset (`control_offset + audio_offset`) of `dest_idx`.
    #[inline(always)]
    pub fn destination_offset(&self, dest_idx: usize) -> f32 {
        if dest_idx < MAX_MOD_DESTINATIONS {
            let d = &self.destinations[dest_idx];
            d.control_offset + d.audio_offset
        } else {
            0.0
        }
    }

    /// Reset all sources and destination accumulators (preserves slot routing & configs).
    pub fn reset(&mut self) {
        self.sources.fill(0.0);
        for d in &mut self.destinations {
            d.control_offset = 0.0;
            d.audio_offset = 0.0;
            d.current_value = d.config.base_value;
            d.smoother.reset(d.config.base_value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_sources_yield_base_values_and_oob_is_safe() {
        let mut mx = ModulationMatrix::new(48_000.0);
        mx.set_destination_config(
            0,
            DestinationConfig {
                base_value: 0.42,
                min_value: 0.0,
                max_value: 1.0,
                smoothing_ms: 0.0,
            },
        );
        mx.process_block(64);
        assert!((mx.destination_value(0) - 0.42).abs() < 1e-6);
        assert_eq!(mx.destination_value(999), 0.0);
        mx.set_source(999, 1.0);
        assert!(mx.add_slot(ModSlot {
            source: 999,
            destination: 0,
            ..Default::default()
        }).is_none());
    }

    #[test]
    fn curve_shapes_and_polarity_obey_mathematical_ordering() {
        let lin = eval_curve(0.5, ModCurve::Linear, 1.0, ModPolarity::Bipolar);
        let exp = eval_curve(0.5, ModCurve::Exponential, 1.0, ModPolarity::Bipolar);
        let log = eval_curve(0.5, ModCurve::Logarithmic, 1.0, ModPolarity::Bipolar);
        assert!((lin - 0.5).abs() < 1e-6);
        assert!(exp < lin && lin < log, "expected exp ({exp}) < lin ({lin}) < log ({log})");

        let s_mid = eval_curve(0.5, ModCurve::SCurve, 1.0, ModPolarity::Bipolar);
        assert!((s_mid - 0.5).abs() < 1e-6);

        let uni_neg = eval_curve(-1.0, ModCurve::Linear, 1.0, ModPolarity::Unipolar);
        let uni_zero = eval_curve(0.0, ModCurve::Linear, 1.0, ModPolarity::Unipolar);
        assert!((uni_neg - 0.0).abs() < 1e-6);
        assert!((uni_zero - 0.5).abs() < 1e-6);
    }

    #[test]
    fn via_source_and_dual_rate_routing_work() {
        let mut mx = ModulationMatrix::new(48_000.0);
        mx.set_destination_config(
            0,
            DestinationConfig {
                base_value: 100.0,
                min_value: 20.0,
                max_value: 20_000.0,
                smoothing_ms: 0.0,
            },
        );
        mx.add_slot(ModSlot {
            active: true,
            source: 0,
            destination: 0,
            via_source: Some(1),
            depth: 100.0,
            curve: ModCurve::Linear,
            curve_amount: 0.0,
            polarity: ModPolarity::Bipolar,
            rate: ModRate::Audio,
        }).unwrap();

        mx.set_source(0, 1.0);
        mx.set_source(1, -1.0); // via unipolar = 0.0
        mx.process_sample();
        assert!((mx.destination_value(0) - 100.0).abs() < 1e-4);

        mx.set_source(1, 1.0); // via unipolar = 1.0
        mx.process_sample();
        assert!((mx.destination_value(0) - 200.0).abs() < 1e-4);
    }

    #[test]
    fn slot_capacity_extreme_nan_and_randomized_stay_finite() {
        let mut mx = ModulationMatrix::new(48_000.0);
        for i in 0..MAX_MOD_SLOTS {
            assert!(mx.add_slot(ModSlot {
                source: i % MAX_MOD_SOURCES,
                destination: i % MAX_MOD_DESTINATIONS,
                depth: if i % 2 == 0 { 0.5 } else { f32::NAN },
                rate: if i % 3 == 0 { ModRate::Control } else { ModRate::Audio },
                ..Default::default()
            }).is_some());
        }
        assert!(mx.add_slot(ModSlot::default()).is_none());

        let mut seed = 0xDEAD_BEEF_F00D_1234u64;
        for i in 0..1024 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let val = if i % 41 == 0 {
                f32::NAN
            } else {
                ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            mx.set_source(i % MAX_MOD_SOURCES, val);
            if i % 64 == 0 {
                mx.process_control();
            }
            mx.process_sample();
            for d in 0..MAX_MOD_DESTINATIONS {
                assert!(mx.destination_value(d).is_finite());
            }
        }
    }
}
