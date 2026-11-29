//! Run two independent copies of a mono stage, one per channel.

use crate::synthesis::utils::Processor;

/// A mono processor turned into a stereo one by keeping a second instance for the right channel.
///
/// This is the honest way to put a mono effect or filter in a stereo path: each channel needs its
/// own delay lines and filter state, and sharing one instance would smear the two channels
/// together. Both instances are built from the same prototype, so they are configured identically.
#[derive(Debug, Clone)]
pub struct StereoStage<S> {
    left: S,
    right: S,
}

impl<S: Clone> StereoStage<S> {
    /// Build both channels from the same configured stage.
    pub fn new(stage: S) -> Self {
        Self {
            left: stage.clone(),
            right: stage,
        }
    }

    /// Reach the left instance, for setting parameters on both at once.
    pub fn left_mut(&mut self) -> &mut S {
        &mut self.left
    }

    /// Reach the right instance.
    pub fn right_mut(&mut self) -> &mut S {
        &mut self.right
    }

    /// Reconfigure both channels with the same call.
    pub fn configure(&mut self, apply: impl Fn(&mut S)) {
        apply(&mut self.left);
        apply(&mut self.right);
    }
}

impl<S: Processor> StereoStage<S> {
    #[inline(always)]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        (
            self.left.process_sample(left),
            self.right.process_sample(right),
        )
    }
}

/// Copy a mono signal into both channels.
///
/// The same sample goes to left and right, so the image sits exactly in the centre and each
/// channel keeps the level it had in mono. That is the right default after a mono chain feeding a
/// stereo effect: no level has to be matched on the way in. The same content played on both
/// speakers is 3 dB louder in total than it was in mono, which is what any centre-panned track
/// already is.
///
/// The converter holds no state, so it is `Copy` and every method takes `&self`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MonoToStereo;

impl MonoToStereo {
    pub const fn new() -> Self {
        Self
    }

    /// Send one mono sample to both channels. A non-finite sample becomes silence.
    #[inline(always)]
    pub fn process_mono_to_stereo(&self, mono: f32) -> (f32, f32) {
        let sample = if mono.is_finite() { mono } else { 0.0 };
        (sample, sample)
    }

    /// Send a mono block to both output channels. Stops at the shortest slice and clears the
    /// rest of both output slices.
    pub fn process_block(&self, mono: &[f32], left: &mut [f32], right: &mut [f32]) {
        let length = mono.len().min(left.len()).min(right.len());
        for index in 0..length {
            let (sample_left, sample_right) = self.process_mono_to_stereo(mono[index]);
            left[index] = sample_left;
            right[index] = sample_right;
        }
        for slot in left[length..].iter_mut() {
            *slot = 0.0;
        }
        for slot in right[length..].iter_mut() {
            *slot = 0.0;
        }
    }
}

/// Average a stereo pair down to one channel.
///
/// Mono fold-down is the average of the two channels, not their sum: material that is identical in
/// both channels keeps its own level, so a stereo effect followed by a mono chain does not gain
/// 6 dB and clip on the way in. Material that is anti-phase between the channels cancels, which is
/// what a real mono fold-down does.
///
/// The converter holds no state, so it is `Copy` and every method takes `&self`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StereoToMono;

impl StereoToMono {
    pub const fn new() -> Self {
        Self
    }

    /// Average one stereo pair into one sample. A non-finite channel becomes silence.
    #[inline(always)]
    pub fn process_stereo_to_mono(&self, left: f32, right: f32) -> f32 {
        let left = if left.is_finite() { left } else { 0.0 };
        let right = if right.is_finite() { right } else { 0.0 };
        (left + right) * 0.5
    }

    /// Average a stereo block into one mono block. Stops at the shortest slice and clears the
    /// rest of the output slice.
    pub fn process_block(&self, left: &[f32], right: &[f32], mono: &mut [f32]) {
        let length = left.len().min(right.len()).min(mono.len());
        for index in 0..length {
            mono[index] = self.process_stereo_to_mono(left[index], right[index]);
        }
        for slot in mono[length..].iter_mut() {
            *slot = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-pole-ish leaky integrator, enough to prove the two instances keep separate state.
    struct Leak {
        state: f32,
    }

    impl Processor for Leak {
        fn process_sample(&mut self, sample: f32) -> f32 {
            self.state = (self.state + sample) * 0.5;
            self.state
        }
    }

    impl Clone for Leak {
        fn clone(&self) -> Self {
            Self { state: self.state }
        }
    }

    #[test]
    fn the_two_channels_do_not_share_state() {
        let mut stage = StereoStage::new(Leak { state: 0.0 });

        let (left, right) = stage.process_stereo(1.0, 0.0);
        assert_eq!((left, right), (0.5, 0.0), "the right channel saw the left input");

        let (left, right) = stage.process_stereo(0.0, 1.0);
        assert_eq!(left, 0.25, "left state was disturbed by the right channel");
        assert_eq!(right, 0.5);
    }

    #[test]
    fn configure_reaches_both_instances() {
        let mut stage = StereoStage::new(Leak { state: 0.0 });
        stage.configure(|leak| leak.state = 2.0);

        assert_eq!(stage.left_mut().state, 2.0);
        assert_eq!(stage.right_mut().state, 2.0);
    }

    #[test]
    fn a_mono_sample_reaches_both_channels_unchanged() {
        let converter = MonoToStereo::new();
        assert_eq!(converter.process_mono_to_stereo(0.25), (0.25, 0.25));
        assert_eq!(converter.process_mono_to_stereo(-1.5), (-1.5, -1.5));
    }

    #[test]
    fn a_stereo_pair_averages_to_one_channel() {
        let converter = StereoToMono::new();
        // Identical channels keep their own level instead of doubling.
        assert_eq!(converter.process_stereo_to_mono(0.5, 0.5), 0.5);
        // Anti-phase content cancels, as a real fold-down does.
        assert_eq!(converter.process_stereo_to_mono(1.0, -1.0), 0.0);
        // One-sided content lands half way.
        assert_eq!(converter.process_stereo_to_mono(0.0, 0.8), 0.4);
    }

    #[test]
    fn a_non_finite_sample_becomes_silence() {
        let up = MonoToStereo::new();
        let down = StereoToMono::new();
        assert_eq!(up.process_mono_to_stereo(f32::NAN), (0.0, 0.0));
        assert_eq!(down.process_stereo_to_mono(f32::INFINITY, 0.5), 0.25);
    }

    #[test]
    fn mono_through_stereo_and_back_is_the_mid_signal() {
        let up = MonoToStereo::new();
        let down = StereoToMono::new();

        for mono in [-1.0, -0.25, 0.0, 0.3, 0.9] {
            let (left, right) = up.process_mono_to_stereo(mono);
            assert_eq!(down.process_stereo_to_mono(left, right), mono);
        }
    }

    #[test]
    fn block_paths_match_the_sample_paths() {
        let up = MonoToStereo::new();
        let down = StereoToMono::new();

        let mono: Vec<f32> = (0..64).map(|index| index as f32 * 0.01).collect();

        let mut left = vec![9.0; 64];
        let mut right = vec![9.0; 64];
        up.process_block(&mono, &mut left, &mut right);

        for (index, &sample) in mono.iter().enumerate() {
            assert_eq!((left[index], right[index]), (sample, sample));
        }

        let mut folded = vec![9.0; 64];
        down.process_block(&left, &right, &mut folded);
        assert_eq!(folded, mono);
    }

    #[test]
    fn a_short_slice_stops_the_block_and_clears_the_rest() {
        let up = MonoToStereo::new();
        let down = StereoToMono::new();

        let mono = [1.0, 2.0];
        let mut left = vec![9.0; 4];
        let mut right = vec![9.0; 4];
        up.process_block(&mono, &mut left, &mut right);
        assert_eq!(left, vec![1.0, 2.0, 0.0, 0.0]);
        assert_eq!(right, vec![1.0, 2.0, 0.0, 0.0]);

        let left_in = [0.0, 0.0, 0.0, 0.0];
        let right_in = [1.0, 1.0, 1.0, 1.0];
        let mut folded = vec![9.0; 3];
        down.process_block(&left_in[..2], &right_in[..2], &mut folded);
        assert_eq!(folded, vec![0.5, 0.5, 0.0]);
    }
}
