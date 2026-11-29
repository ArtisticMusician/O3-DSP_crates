/// A generic parameter smoother to avoid zipper noise when modulating parameters.
#[derive(Debug, Clone, Copy)]
pub struct ParameterSmoother {
    target: f32,
    current: f32,
    coef: f32,
}

impl ParameterSmoother {
    /// Creates a new parameter smoother.
    /// `time_ms` is the time it takes to reach approximately 63% of the target value.
    pub fn new(sample_rate: f32, time_ms: f32, initial_value: f32) -> Self {
        let init = if initial_value.is_finite() {
            initial_value
        } else {
            0.0
        };
        let mut smoother = Self {
            target: init,
            current: init,
            coef: 0.0,
        };
        smoother.set_time(sample_rate, time_ms);
        smoother
    }

    /// Const-friendly constructor using a precomputed smoothing coefficient in `0.0..=1.0`.
    pub const fn new_with_coef(coef: f32, initial_value: f32) -> Self {
        let c = if !(coef == coef) {
            1.0
        } else if coef < 0.0 {
            0.0
        } else if coef > 1.0 {
            1.0
        } else {
            coef
        };
        let init = if initial_value == initial_value && initial_value > -f32::INFINITY && initial_value < f32::INFINITY {
            initial_value
        } else {
            0.0
        };
        Self {
            target: init,
            current: init,
            coef: c,
        }
    }

    /// Update the smoothing time.
    pub fn set_time(&mut self, sample_rate: f32, time_ms: f32) {
        if !time_ms.is_finite()
            || time_ms <= 0.0
            || !sample_rate.is_finite()
            || sample_rate <= 0.0
        {
            self.coef = 1.0;
        } else {
            self.coef = 1.0 - (-1.0 / (time_ms * 0.001 * sample_rate)).exp();
        }
    }

    /// Set a new target value. Non-finite values are ignored.
    #[inline(always)]
    pub fn set_target(&mut self, target: f32) {
        if target.is_finite() {
            self.target = target;
        }
    }

    /// Instantly set the current value (e.g. for hard resets). Non-finite values are ignored.
    #[inline(always)]
    pub fn reset(&mut self, value: f32) {
        if value.is_finite() {
            self.target = value;
            self.current = value;
        }
    }

    /// Process one sample of smoothing. Returns the smoothed value.
    #[inline(always)]
    pub fn process_sample(&mut self) -> f32 {
        let diff = self.target - self.current;
        let next = self.current + diff * self.coef;
        if next == self.current || diff.abs() < 1e-12 {
            self.current = self.target;
        } else {
            self.current = next;
        }
        self.current
    }

    /// Process a block of smoothing, writing into the output buffer.
    #[inline]
    pub fn process_block(&mut self, output: &mut [f32]) {
        for out in output.iter_mut() {
            *out = self.process_sample();
        }
    }

    /// Get the current value without updating.
    #[inline(always)]
    pub fn current_value(&self) -> f32 {
        self.current
    }

    /// Get the target value.
    #[inline(always)]
    pub fn target_value(&self) -> f32 {
        self.target
    }

    /// Returns `true` while `current` has not yet converged to `target`.
    #[inline(always)]
    pub fn is_smoothing(&self) -> bool {
        self.current != self.target
    }

    /// Instantly snap `current` to `target`.
    #[inline(always)]
    pub fn snap(&mut self) {
        self.current = self.target;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_convergence_without_zipper_jump_and_exact_arrival() {
        let mut s = ParameterSmoother::new(48_000.0, 10.0, 0.0);
        assert!(!s.is_smoothing());
        s.set_target(1.0);
        assert!(s.is_smoothing());
        assert_eq!(s.target_value(), 1.0);

        let first = s.process_sample();
        assert!(first > 0.0 && first < 0.05, "first step should be small: {first}");

        let mut prev = first;
        for _ in 0..20_000 {
            let cur = s.process_sample();
            assert!(cur >= prev && cur <= 1.0 && cur.is_finite());
            prev = cur;
        }
        assert!(!s.is_smoothing());
        assert_eq!(s.current_value(), 1.0);
    }

    #[test]
    fn zero_convergence_avoids_denormals() {
        let mut s = ParameterSmoother::new(48_000.0, 5.0, 1.0);
        s.set_target(0.0);
        for _ in 0..20_000 {
            let v = s.process_sample();
            assert!(!v.is_subnormal(), "subnormal value produced: {v:e}");
        }
        assert_eq!(s.current_value(), 0.0);
        assert!(!s.is_smoothing());
    }

    #[test]
    fn nan_and_inf_are_rejected_and_const_ctor_works() {
        let mut s = ParameterSmoother::new_with_coef(0.01, 0.5);
        assert_eq!(s.current_value(), 0.5);
        s.set_target(f32::NAN);
        s.set_target(f32::INFINITY);
        assert_eq!(s.target_value(), 0.5);
        s.reset(f32::NEG_INFINITY);
        assert_eq!(s.current_value(), 0.5);

        s.set_time(f32::NAN, 10.0);
        s.set_target(0.9);
        assert_eq!(s.process_sample(), 0.9);

        let mut s2 = ParameterSmoother::new(48_000.0, 10.0, 0.0);
        s2.set_target(1.0);
        s2.snap();
        assert_eq!(s2.current_value(), 1.0);
        assert!(!s2.is_smoothing());
    }
}
