use std::f32::consts::PI;

/// Number of logarithmically spaced frequency bands published from DSP to UI.
pub const SPECTRUM_BANDS: usize = 64;
/// Lowest frequency represented by band 0 (Hz).
pub const SPECTRUM_MIN_HZ: f32 = 25.0;
/// Highest frequency represented by band `SPECTRUM_BANDS - 1` (Hz).
pub const SPECTRUM_MAX_HZ: f32 = 18_000.0;
/// Dynamic range floor in dBFS mapped to 0.0 (top = 0.0 dBFS -> 1.0).
pub const SPECTRUM_FLOOR_DB: f32 = -84.0;

/// Zero-allocation real-time FFT spectrum analyzer (25 Hz .. 18 kHz, 64 log-spaced bands).
///
/// Runs a Hann-windowed Radix-2 FFT once every `hop = N / 2` samples (~21 ms at 48 kHz / 96 kHz)
/// and quantizes each band into `0..=255` for lock-free atomic publishing to the UI.
pub struct SpectrumAnalyzer {
    n: usize,
    hop: usize,
    sr: f32,
    window: Vec<f32>,
    window_norm: f32,
    bit_rev: Vec<usize>,
    twiddles_re: Vec<f32>,
    twiddles_im: Vec<f32>,

    ring: Vec<f32>,
    hop_pos: usize,

    fft_re: Vec<f32>,
    fft_im: Vec<f32>,
    band_edges_hz: [f32; SPECTRUM_BANDS + 1],
    latest_u8: [u8; SPECTRUM_BANDS],
    updated: bool,
}

impl SpectrumAnalyzer {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        // ~23.4 Hz bin resolution & ~21.3 ms update interval at both 48 kHz and 96 kHz
        let n: usize = if sr > 56_000.0 { 4096 } else { 2048 };
        let hop = n / 2;

        // Standard Hann window with coherent gain compensation (sum(w) = N / 2)
        let mut window = vec![0.0_f32; n];
        let mut w_sum = 0.0_f32;
        for (i, w) in window.iter_mut().enumerate() {
            let val = 0.5 * (1.0 - (2.0 * PI * i as f32 / n as f32).cos());
            *w = val;
            w_sum += val;
        }
        // Factor 2.0 accounts for single-sided real spectrum energy
        let window_norm = 2.0 / w_sum.max(1.0);

        let bits = n.trailing_zeros();
        let mut bit_rev = vec![0usize; n];
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS - bits);
        }

        let mut twiddles_re = Vec::with_capacity(n / 2);
        let mut twiddles_im = Vec::with_capacity(n / 2);
        for k in 0..(n / 2) {
            let ang = -2.0 * PI * (k as f32) / (n as f32);
            twiddles_re.push(ang.cos());
            twiddles_im.push(ang.sin());
        }

        // Precompute logarithmic band edge frequencies
        let log_min = SPECTRUM_MIN_HZ.ln();
        let log_max = SPECTRUM_MAX_HZ.ln();
        let mut band_edges_hz = [0.0_f32; SPECTRUM_BANDS + 1];
        for (i, edge) in band_edges_hz.iter_mut().enumerate() {
            let t = i as f32 / SPECTRUM_BANDS as f32;
            *edge = (log_min + t * (log_max - log_min)).exp();
        }

        Self {
            n,
            hop,
            sr,
            window,
            window_norm,
            bit_rev,
            twiddles_re,
            twiddles_im,
            ring: vec![0.0; n],
            hop_pos: 0,
            fft_re: vec![0.0; n],
            fft_im: vec![0.0; n],
            band_edges_hz,
            latest_u8: [0; SPECTRUM_BANDS],
            updated: false,
        }
    }

    /// Push one stereo output sample (zero allocations).
    #[inline]
    pub fn push_stereo(&mut self, stereo: [f32; 2]) {
        let mono = 0.5 * (stereo[0] + stereo[1]);
        let idx = self.hop + self.hop_pos;
        self.ring[idx] = if mono.is_finite() { mono } else { 0.0 };
        self.hop_pos += 1;
        if self.hop_pos >= self.hop {
            self.compute_frame();
            self.hop_pos = 0;
            self.updated = true;
        }
    }

    /// Returns `Some(&[u8; SPECTRUM_BANDS])` if a fresh FFT frame finished since the last check.
    #[inline]
    pub fn take_latest(&mut self) -> Option<&[u8; SPECTRUM_BANDS]> {
        if self.updated {
            self.updated = false;
            Some(&self.latest_u8)
        } else {
            None
        }
    }

    fn compute_frame(&mut self) {
        let n = self.n;
        let hop = self.hop;

        for i in 0..n {
            self.fft_re[i] = self.ring[i] * self.window[i];
            self.fft_im[i] = 0.0;
        }
        self.ring.copy_within(hop..n, 0);

        // In-place iterative Radix-2 Cooley-Tukey FFT
        for (i, &j) in self.bit_rev.iter().enumerate() {
            if i < j {
                self.fft_re.swap(i, j);
                self.fft_im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            let mut base = 0;
            while base < n {
                for j in 0..half {
                    let tw_idx = j * step;
                    let wr = self.twiddles_re[tw_idx];
                    let wi = self.twiddles_im[tw_idx];
                    let idx_a = base + j;
                    let idx_b = idx_a + half;
                    let br = self.fft_re[idx_b];
                    let bi = self.fft_im[idx_b];
                    let tr = wr * br - wi * bi;
                    let ti = wr * bi + wi * br;
                    self.fft_re[idx_b] = self.fft_re[idx_a] - tr;
                    self.fft_im[idx_b] = self.fft_im[idx_a] - ti;
                    self.fft_re[idx_a] += tr;
                    self.fft_im[idx_a] += ti;
                }
                base += len;
            }
            len <<= 1;
        }

        // Map FFT bins into 64 log-spaced bands (peak-preserving + linear interpolation for low bass)
        let max_bin = n / 2;
        let bin_hz = self.sr / n as f32;
        let norm = self.window_norm;
        let inv_floor = 1.0 / (-SPECTRUM_FLOOR_DB);

        for b in 0..SPECTRUM_BANDS {
            let f_lo = self.band_edges_hz[b];
            let f_hi = self.band_edges_hz[b + 1];
            let k_lo_f = (f_lo / bin_hz).clamp(1.0, (max_bin - 1) as f32);
            let k_hi_f = (f_hi / bin_hz).clamp(k_lo_f, (max_bin - 1) as f32);

            let k_start = k_lo_f.floor() as usize;
            let k_end = k_hi_f.ceil() as usize;

            let mag = if k_end <= k_start + 1 {
                // Narrow low-frequency band: interpolate between adjacent bins for smooth bass curve
                let k_mid = 0.5 * (k_lo_f + k_hi_f);
                let k0 = (k_mid.floor() as usize).min(max_bin - 1);
                let k1 = (k0 + 1).min(max_bin);
                let frac = k_mid - k0 as f32;
                let m0 = (self.fft_re[k0] * self.fft_re[k0] + self.fft_im[k0] * self.fft_im[k0])
                    .sqrt();
                let m1 = (self.fft_re[k1] * self.fft_re[k1] + self.fft_im[k1] * self.fft_im[k1])
                    .sqrt();
                (m0 + (m1 - m0) * frac) * norm
            } else {
                let mut peak_sq = 0.0_f32;
                for k in k_start..=k_end.min(max_bin) {
                    let sq = self.fft_re[k] * self.fft_re[k] + self.fft_im[k] * self.fft_im[k];
                    if sq > peak_sq {
                        peak_sq = sq;
                    }
                }
                peak_sq.sqrt() * norm
            };

            let db = if mag <= 1e-6 {
                SPECTRUM_FLOOR_DB
            } else {
                (20.0 * mag.log10()).clamp(SPECTRUM_FLOOR_DB, 0.0)
            };
            let normalized = ((db - SPECTRUM_FLOOR_DB) * inv_floor).clamp(0.0, 1.0);
            self.latest_u8[b] = (normalized * 255.0).round() as u8;
        }
    }
}

/// Center frequency (Hz) of log-spaced spectrum band `idx` in `0..SPECTRUM_BANDS`.
#[inline]
pub fn spectrum_band_freq_hz(idx: usize) -> f32 {
    let t = (idx as f32 + 0.5) / SPECTRUM_BANDS as f32;
    (SPECTRUM_MIN_HZ.ln() + t * (SPECTRUM_MAX_HZ.ln() - SPECTRUM_MIN_HZ.ln())).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectrum_analyzer_detects_1khz_sine_peak_in_correct_band() {
        let sr = 48_000.0;
        let mut rta = SpectrumAnalyzer::new(sr);
        let mut latest = [0u8; SPECTRUM_BANDS];
        for i in 0..4096 {
            let s = (2.0 * PI * 1000.0 * i as f32 / sr).sin() * 0.5;
            rta.push_stereo([s, s]);
            if let Some(bands) = rta.take_latest() {
                latest = *bands;
            }
        }
        let (peak_idx, &peak_val) = latest
            .iter()
            .enumerate()
            .max_by_key(|(_, &v)| v)
            .unwrap();
        let peak_hz = spectrum_band_freq_hz(peak_idx);
        assert!(
            (peak_hz - 1000.0).abs() < 120.0,
            "expected peak near 1000 Hz, got {peak_hz:.1} Hz (band {peak_idx})"
        );
        assert!(
            peak_val > 200,
            "expected strong peak (>200/255 for -6 dBFS sine), got {peak_val}"
        );
    }
}
