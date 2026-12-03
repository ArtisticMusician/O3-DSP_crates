use std::f64::consts::TAU;

/// Double-precision complex number for high-dynamic-range spectral analysis.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    #[inline(always)]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline(always)]
    pub const fn zero() -> Self {
        Self { re: 0.0, im: 0.0 }
    }

    #[inline(always)]
    pub fn magnitude(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline(always)]
    pub fn phase(self) -> f64 {
        self.im.atan2(self.re)
    }

    #[inline(always)]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline(always)]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self::new(self.re + other.re, self.im + other.im)
    }

    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self::new(self.re - other.re, self.im - other.im)
    }

    #[inline(always)]
    pub fn mul(self, other: Self) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowType {
    Rectangular,
    Hann,
    BlackmanHarris,
}

/// Generates a periodic `f64` analysis window of length `size`.
pub fn make_window_f64(size: usize, kind: WindowType) -> Vec<f64> {
    if size == 0 {
        return Vec::new();
    }
    let n = size as f64;
    match kind {
        WindowType::Rectangular => vec![1.0; size],
        WindowType::Hann => (0..size)
            .map(|i| {
                let a = TAU * i as f64 / n;
                0.5 - 0.5 * a.cos()
            })
            .collect(),
        WindowType::BlackmanHarris => (0..size)
            .map(|i| {
                let a = TAU * i as f64 / n;
                0.35875 - 0.48829 * a.cos() + 0.14128 * (2.0 * a).cos() - 0.01168 * (3.0 * a).cos()
            })
            .collect(),
    }
}

/// Double-precision radix-2 Cooley-Tukey FFT.
///
/// Zero external dependencies and allocation-free after construction.
/// Sizes are rounded up to a power of two (minimum 4).
#[derive(Debug, Clone)]
pub struct Fft64 {
    size: usize,
    cos_table: Vec<f64>,
    sin_table: Vec<f64>,
    reversed: Vec<usize>,
}

impl Fft64 {
    pub fn new(size: usize) -> Self {
        let size = size.max(4).next_power_of_two();
        let bits = size.trailing_zeros();

        let mut cos_table = Vec::with_capacity(size);
        let mut sin_table = Vec::with_capacity(size);
        for k in 0..size {
            let angle = TAU * k as f64 / size as f64;
            cos_table.push(angle.cos());
            sin_table.push(angle.sin());
        }

        let reversed = (0..size)
            .map(|index| ((index as u32).reverse_bits() >> (32 - bits)) as usize)
            .collect();

        Self {
            size,
            cos_table,
            sin_table,
            reversed,
        }
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn forward(&self, buffer: &mut [Complex64]) {
        self.transform(buffer, false);
    }

    pub fn inverse(&self, buffer: &mut [Complex64]) {
        self.transform(buffer, true);
    }

    pub fn forward_real(&self, input: &[f64], output: &mut [Complex64]) {
        for (slot, &sample) in output.iter_mut().zip(input) {
            *slot = Complex64::new(sample, 0.0);
        }
        for slot in output.iter_mut().skip(input.len()) {
            *slot = Complex64::zero();
        }
        self.transform(output, false);
    }

    fn transform(&self, buffer: &mut [Complex64], inverse: bool) {
        let size = self.size;
        if buffer.len() != size {
            return;
        }

        for index in 0..size {
            let target = self.reversed[index];
            if target > index {
                buffer.swap(index, target);
            }
        }

        let mut block = 2;
        while block <= size {
            let half = block / 2;
            let stride = size / block;

            for start in (0..size).step_by(block) {
                let mut twiddle_index = 0;

                for offset in 0..half {
                    let cos = self.cos_table[twiddle_index];
                    let sin = self.sin_table[twiddle_index];
                    let twiddle = if inverse {
                        Complex64::new(cos, sin)
                    } else {
                        Complex64::new(cos, -sin)
                    };

                    let even = buffer[start + offset];
                    let odd = buffer[start + offset + half].mul(twiddle);

                    buffer[start + offset] = even.add(odd);
                    buffer[start + offset + half] = even.sub(odd);

                    twiddle_index += stride;
                }
            }

            block <<= 1;
        }

        if inverse {
            let scale = 1.0 / size as f64;
            for value in buffer.iter_mut() {
                value.re *= scale;
                value.im *= scale;
            }
        }
    }
}

/// Overlapping windowed `f64` cross-spectral Welch averager for transfer function analysis.
#[derive(Debug, Clone)]
pub struct StftAnalyzer64 {
    fft: Fft64,
    size: usize,
    hop: usize,
    window: Vec<f64>,
    buf_x: Vec<f64>,
    buf_y: Vec<f64>,
    spec_x: Vec<Complex64>,
    spec_y: Vec<Complex64>,
    s_xx: Vec<f64>,
    s_xy: Vec<Complex64>,
    frame_count: usize,
}

impl StftAnalyzer64 {
    pub fn new(fft_size: usize, hop: usize, window_kind: WindowType) -> Self {
        let fft = Fft64::new(fft_size);
        let size = fft.size();
        let hop = hop.clamp(1, size);
        let bins = size / 2 + 1;

        Self {
            fft,
            size,
            hop,
            window: make_window_f64(size, window_kind),
            buf_x: vec![0.0; size],
            buf_y: vec![0.0; size],
            spec_x: vec![Complex64::zero(); size],
            spec_y: vec![Complex64::zero(); size],
            s_xx: vec![0.0; bins],
            s_xy: vec![Complex64::zero(); bins],
            frame_count: 0,
        }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn frame_count(&self) -> usize {
        self.frame_count
    }

    pub fn reset(&mut self) {
        self.s_xx.fill(0.0);
        self.s_xy.fill(Complex64::zero());
        self.frame_count = 0;
    }

    pub fn accumulate_signals(&mut self, input: &[f64], output: &[f64]) {
        let len = input.len().min(output.len());
        if len == 0 {
            return;
        }

        if len < self.size {
            self.buf_x.fill(0.0);
            self.buf_y.fill(0.0);
            for i in 0..len {
                self.buf_x[i] = input[i] * self.window[i];
                self.buf_y[i] = output[i] * self.window[i];
            }
            self.accumulate_current_frame();
            return;
        }

        let mut pos = 0;
        while pos + self.size <= len {
            for i in 0..self.size {
                self.buf_x[i] = input[pos + i] * self.window[i];
                self.buf_y[i] = output[pos + i] * self.window[i];
            }
            self.accumulate_current_frame();
            pos += self.hop;
        }
    }

    fn accumulate_current_frame(&mut self) {
        self.fft.forward_real(&self.buf_x, &mut self.spec_x);
        self.fft.forward_real(&self.buf_y, &mut self.spec_y);
        let bins = self.size / 2 + 1;
        for k in 0..bins {
            let x = self.spec_x[k];
            let y = self.spec_y[k];
            self.s_xx[k] += x.norm_sq();
            let xy = y.mul(x.conj());
            self.s_xy[k] = self.s_xy[k].add(xy);
        }
        self.frame_count += 1;
    }

    /// Returns `(magnitude_db, phase_rad)` for bins `0..=size/2` from `H[k] = S_xy[k] / S_xx[k]`.
    pub fn transfer_function(&self) -> (Vec<f64>, Vec<f64>) {
        let bins = self.size / 2 + 1;
        let mut mag_db = Vec::with_capacity(bins);
        let mut phase_rad = Vec::with_capacity(bins);
        for k in 0..bins {
            let denom = self.s_xx[k];
            if denom > 1e-24 {
                let h = Complex64::new(self.s_xy[k].re / denom, self.s_xy[k].im / denom);
                mag_db.push(20.0 * h.magnitude().max(1e-12).log10());
                phase_rad.push(h.phase());
            } else {
                mag_db.push(0.0);
                phase_rad.push(0.0);
            }
        }
        (mag_db, phase_rad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_f64_preserves_machine_precision() {
        for size in [8, 64, 1024] {
            let fft = Fft64::new(size);
            let original: Vec<f64> = (0..size)
                .map(|i| {
                    let t = i as f64 / size as f64;
                    (TAU * t * 3.0).sin() * 0.5 + (TAU * t * 11.0).cos() * 0.25
                })
                .collect();
            let mut buf: Vec<Complex64> = original.iter().map(|&s| Complex64::new(s, 0.0)).collect();
            fft.forward(&mut buf);
            fft.inverse(&mut buf);

            let worst = buf
                .iter()
                .zip(&original)
                .map(|(c, &o)| (c.re - o).abs())
                .fold(0.0_f64, f64::max);
            assert!(worst < 1e-12, "size {size} round trip error {worst}");
        }
    }

    #[test]
    fn blackman_harris_achieves_deep_sidelobe_rejection() {
        let size = 1024;
        let fft = Fft64::new(size);
        let win = make_window_f64(size, WindowType::BlackmanHarris);
        let bin = 32.0;
        let signal: Vec<f64> = (0..size)
            .map(|i| (TAU * bin * i as f64 / size as f64).sin() * win[i])
            .collect();
        let mut spec = vec![Complex64::zero(); size];
        fft.forward_real(&signal, &mut spec);
        let peak = spec[32].magnitude();
        // Far from main lobe (>= 10 bins away), sidelobes must be < -90 dB.
        for k in 50..(size / 2) {
            let db = 20.0 * (spec[k].magnitude() / peak).max(1e-15).log10();
            assert!(db < -90.0, "bin {k} sidelobe {db} dB too high");
        }
    }

    #[test]
    fn stft_transfer_function_tracks_gain_accurately() {
        let n = 4096;
        let bin_freq = 21.0;
        let input: Vec<f64> = (0..n)
            .map(|i| (TAU * bin_freq * i as f64 / 1024.0).sin() * 0.5)
            .collect();
        let gain = 2.0; // +6.0206 dB
        let output: Vec<f64> = input.iter().map(|&s| s * gain).collect();

        let mut stft = StftAnalyzer64::new(1024, 512, WindowType::Hann);
        stft.accumulate_signals(&input, &output);
        assert!(stft.frame_count() >= 7);
        let (mag_db, phase_rad) = stft.transfer_function();
        let expected_db = 20.0 * gain.log10();
        assert!((mag_db[21] - expected_db).abs() < 1e-9);
        assert!(phase_rad[21].abs() < 1e-9);
    }
}
