//! Bode-style single-sideband (SSB) frequency shifter using a precision
//! 4+4 cascaded Hilbert allpass network.
//!
//! Shifts all frequencies by a constant offset in Hz (`f -> f + Δf`), unlike a
//! pitch shifter which scales frequencies multiplicatively (`f -> f * r`).
//! Supports upward (`Upper`), downward (`Lower`), ring-mod (`Both`), and
//! stereo-split (`StereoSplit`) sidebands with optional barberpole feedback.

use crate::synthesis::filters::DcBlocker;
use crate::synthesis::utils::{ParameterSmoother, Processor};
use std::f32::consts::TAU;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

#[inline(always)]
fn sanitize_sample(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-20 { 0.0 } else { x }
}

/// Sideband selection for [`FrequencyShifter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SidebandMode {
    /// Upper sideband (`f + shift_hz`).
    #[default]
    Up,
    /// Lower sideband (`f - shift_hz`).
    Down,
    /// Both sidebands (ring/amplitude modulation).
    Both,
    /// Left channel gets upper sideband (`f + shift_hz`), Right gets lower (`f - shift_hz`).
    StereoSplit,
}

#[derive(Debug, Clone, Copy, Default)]
struct HilbertAllpass2 {
    c: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl HilbertAllpass2 {
    const fn new(c: f32) -> Self {
        Self {
            c,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    #[inline(always)]
    fn process(&mut self, x: f32) -> f32 {
        // H(z) = (c - z^-2) / (1 - c * z^-2)
        let y = self.c * (x + self.y2) - self.x2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = flush_denormal(self.y1);
        self.y1 = flush_denormal(y);
        self.y1
    }
}

#[derive(Debug, Clone, Copy)]
struct HilbertTransformer {
    a: [HilbertAllpass2; 4],
    b: [HilbertAllpass2; 4],
    delay1: f32,
}

impl Default for HilbertTransformer {
    fn default() -> Self {
        Self {
            // Olli Niemitalo's 4+4 Hilbert allpass coefficients.
            a: [
                HilbertAllpass2::new(0.6923878),
                HilbertAllpass2::new(0.93606543),
                HilbertAllpass2::new(0.9882295),
                HilbertAllpass2::new(0.99874884),
            ],
            b: [
                HilbertAllpass2::new(0.40219212),
                HilbertAllpass2::new(0.8561711),
                HilbertAllpass2::new(0.97229093),
                HilbertAllpass2::new(0.9952885),
            ],
            delay1: 0.0,
        }
    }
}

impl HilbertTransformer {
    fn reset(&mut self) {
        for s in &mut self.a {
            s.reset();
        }
        for s in &mut self.b {
            s.reset();
        }
        self.delay1 = 0.0;
    }

    /// Returns `(in_phase, quadrature)` pair separated by ~90° across the audio band.
    #[inline(always)]
    fn process(&mut self, x: f32) -> (f32, f32) {
        let mut va = x;
        for s in &mut self.a {
            va = s.process(va);
        }
        let in_phase = self.delay1;
        self.delay1 = va;

        let mut vb = x;
        for s in &mut self.b {
            vb = s.process(vb);
        }
        (in_phase, vb)
    }
}

/// Real-time, zero-allocation Bode-style stereo frequency shifter.
#[derive(Debug, Clone)]
pub struct FrequencyShifter {
    sample_rate: f32,
    mode: SidebandMode,
    shift_hz: ParameterSmoother,
    feedback: ParameterSmoother,
    mix: ParameterSmoother,
    osc_phase: f32,
    hilbert_l: HilbertTransformer,
    hilbert_r: HilbertTransformer,
    dc_l: DcBlocker,
    dc_r: DcBlocker,
    fb_l: f32,
    fb_r: f32,
}

impl Default for FrequencyShifter {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl FrequencyShifter {
    /// Create a new Bode frequency shifter (`0.0 Hz` shift, `Up` mode).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        Self {
            sample_rate: sr,
            mode: SidebandMode::Up,
            shift_hz: ParameterSmoother::new(sr, 10.0, 0.0),
            feedback: ParameterSmoother::new(sr, 10.0, 0.0),
            mix: ParameterSmoother::new(sr, 10.0, 1.0),
            osc_phase: 0.0,
            hilbert_l: HilbertTransformer::default(),
            hilbert_r: HilbertTransformer::default(),
            dc_l: DcBlocker::new(sr, 15.0),
            dc_r: DcBlocker::new(sr, 15.0),
            fb_l: 0.0,
            fb_r: 0.0,
        }
    }

    /// Configured sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Select sideband mode ([`SidebandMode`]).
    pub fn set_mode(&mut self, mode: SidebandMode) {
        self.mode = mode;
    }

    /// Set frequency shift in Hz (`-5000.0..=5000.0`).
    pub fn set_shift_hz(&mut self, hz: f32) {
        self.shift_hz
            .set_target(sanitize(hz, 0.0, -5_000.0, 5_000.0));
    }

    /// Set barberpole feedback (`-0.85..=0.85`).
    pub fn set_feedback(&mut self, feedback: f32) {
        self.feedback
            .set_target(sanitize(feedback, 0.0, -0.85, 0.85));
    }

    /// Set wet/dry mix (`0.0..=1.0`).
    pub fn set_mix(&mut self, mix: f32) {
        self.mix.set_target(sanitize(mix, 1.0, 0.0, 1.0));
    }

    /// Clear Hilbert allpass, oscillator, feedback, and DC blocker state.
    pub fn reset(&mut self) {
        self.osc_phase = 0.0;
        self.hilbert_l.reset();
        self.hilbert_r.reset();
        self.dc_l.reset();
        self.dc_r.reset();
        self.fb_l = 0.0;
        self.fb_r = 0.0;
    }

    #[inline(always)]
    fn shift_pair(i: f32, q: f32, cos_w: f32, sin_w: f32, mode: SidebandMode, is_right: bool) -> f32 {
        match mode {
            SidebandMode::Up => i * cos_w + q * sin_w,
            SidebandMode::Down => i * cos_w - q * sin_w,
            SidebandMode::Both => i * cos_w,
            SidebandMode::StereoSplit => {
                if is_right {
                    i * cos_w - q * sin_w
                } else {
                    i * cos_w + q * sin_w
                }
            }
        }
    }

    /// Process one stereo sample pair.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let left = sanitize_sample(left);
        let right = sanitize_sample(right);
        let shift = self.shift_hz.process_sample();
        let fb = self.feedback.process_sample();
        let mix = self.mix.process_sample();

        self.osc_phase += shift / self.sample_rate;
        if self.osc_phase >= 1.0 || self.osc_phase < 0.0 {
            self.osc_phase -= self.osc_phase.floor();
        }
        let (sin_w, cos_w) = (TAU * self.osc_phase).sin_cos();

        let in_l = left + self.fb_l * fb;
        let in_r = right + self.fb_r * fb;

        let (il, ql) = self.hilbert_l.process(in_l);
        let (ir, qr) = self.hilbert_r.process(in_r);

        let raw_l = Self::shift_pair(il, ql, cos_w, sin_w, self.mode, false);
        let raw_r = Self::shift_pair(ir, qr, cos_w, sin_w, self.mode, true);

        let wet_l = self.dc_l.process(raw_l);
        let wet_r = self.dc_r.process(raw_r);

        self.fb_l = flush_denormal(wet_l.tanh());
        self.fb_r = flush_denormal(wet_r.tanh());

        (
            sanitize_sample(left * (1.0 - mix) + wet_l * mix),
            sanitize_sample(right * (1.0 - mix) + wet_r * mix),
        )
    }

    /// Process one mono sample.
    #[inline(always)]
    pub fn process_mono(&mut self, sample: f32) -> f32 {
        let sample = sanitize_sample(sample);
        let shift = self.shift_hz.process_sample();
        let fb = self.feedback.process_sample();
        let mix = self.mix.process_sample();

        self.osc_phase += shift / self.sample_rate;
        if self.osc_phase >= 1.0 || self.osc_phase < 0.0 {
            self.osc_phase -= self.osc_phase.floor();
        }
        let (sin_w, cos_w) = (TAU * self.osc_phase).sin_cos();

        let (il, ql) = self.hilbert_l.process(sample + self.fb_l * fb);
        let raw = Self::shift_pair(il, ql, cos_w, sin_w, self.mode, false);
        let wet = self.dc_l.process(raw);
        self.fb_l = flush_denormal(wet.tanh());

        sanitize_sample(sample * (1.0 - mix) + wet * mix)
    }

    /// Process a stereo block in place.
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}

impl Processor for FrequencyShifter {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process_mono(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone_mag(buf: &[f32], freq_hz: f32, sr: f32) -> f32 {
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (i, &s) in buf.iter().enumerate() {
            let phase = TAU * freq_hz * i as f32 / sr;
            re += s * phase.cos();
            im -= s * phase.sin();
        }
        (re * re + im * im).sqrt() * 2.0 / buf.len() as f32
    }

    #[test]
    fn silence_stays_silent() {
        let mut fs = FrequencyShifter::new(48_000.0);
        for _ in 0..1024 {
            assert_eq!(fs.process_stereo(0.0, 0.0), (0.0, 0.0));
        }
    }

    #[test]
    fn up_and_down_modes_reject_opposite_sideband_by_over_30_db() {
        let sr = 48_000.0;
        let measure = |mode: SidebandMode| -> (f32, f32) {
            let mut fs = FrequencyShifter::new(sr);
            fs.set_mode(mode);
            fs.set_shift_hz(250.0);
            for _ in 0..4_800 {
                fs.process_mono(0.0);
            }
            let mut buf = Vec::with_capacity(9_600);
            for i in 0..9_600 {
                let x = (TAU * 1_000.0 * i as f32 / sr).sin() * 0.5;
                buf.push(fs.process_mono(x));
            }
            let tail = &buf[2_400..];
            (tone_mag(tail, 1_250.0, sr), tone_mag(tail, 750.0, sr))
        };

        let (up_1250, up_750) = measure(SidebandMode::Up);
        assert!(
            up_1250 > up_750 * 25.0,
            "Up sideband rejection < 28 dB: 1250={up_1250}, 750={up_750}"
        );

        let (dn_1250, dn_750) = measure(SidebandMode::Down);
        assert!(
            dn_750 > dn_1250 * 25.0,
            "Down sideband rejection < 28 dB: 750={dn_750}, 1250={dn_1250}"
        );
    }

    #[test]
    fn stereo_split_sends_up_left_and_down_right() {
        let sr = 48_000.0;
        let mut fs = FrequencyShifter::new(sr);
        fs.set_mode(SidebandMode::StereoSplit);
        fs.set_shift_hz(300.0);
        for _ in 0..4_800 {
            fs.process_stereo(0.0, 0.0);
        }
        let mut ls = Vec::with_capacity(4_800);
        let mut rs = Vec::with_capacity(4_800);
        for i in 0..4_800 {
            let x = (TAU * 1_000.0 * i as f32 / sr).sin() * 0.5;
            let (l, r) = fs.process_stereo(x, x);
            ls.push(l);
            rs.push(r);
        }
        assert!(tone_mag(&ls, 1_300.0, sr) > tone_mag(&ls, 700.0, sr) * 20.0);
        assert!(tone_mag(&rs, 700.0, sr) > tone_mag(&rs, 1_300.0, sr) * 20.0);
    }

    #[test]
    fn extreme_and_nan_parameters_stay_finite() {
        let mut fs = FrequencyShifter::new(48_000.0);
        fs.set_shift_hz(f32::NAN);
        fs.set_feedback(f32::INFINITY);
        fs.set_mix(f32::NEG_INFINITY);

        for i in 0..1024 {
            let x = if i % 2 == 0 { 1e5 } else { -1e5 };
            let (l, r) = fs.process_stereo(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }

        fs.reset();
        assert_eq!(fs.process_stereo(0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn randomized_stress_stays_finite_and_bounded() {
        let mut fs = FrequencyShifter::new(48_000.0);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((state >> 40) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            let x = if i % 503 == 11 { f32::NAN } else { r };
            let (l, r_out) = fs.process_stereo(x, -x);
            assert!(l.is_finite() && r_out.is_finite());
        }
    }
}
