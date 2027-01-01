use std::f32::consts::PI;

use crate::dsp::db_to_linear;

/// Zero-allocation, stereo-linked STFT Wiener / Spectral Denoiser with one-click noise profile learning.
///
/// Uses a sqrt-Hann 50% overlap-add window (`w[n]^2 + w[n + N/2]^2 == 1.0` exact perfect reconstruction),
/// ~5.3 ms algorithmic latency (N=512 @ 48 kHz, N=1024 @ 96 kHz), frequency + temporal gain smoothing
/// to eliminate musical noise, and identical real-valued gain masks on L & R to preserve Ambisonic phase.
pub struct StereoSpectralDenoiser {
    n: usize,
    hop: usize,
    bins: usize,
    window: Vec<f32>,
    bit_rev: Vec<usize>,
    twiddles_re: Vec<f32>,
    twiddles_im: Vec<f32>,

    // Input/output overlap-add ring buffers (pre-allocated)
    in_buf_l: Vec<f32>,
    in_buf_r: Vec<f32>,
    out_buf_l: Vec<f32>,
    out_buf_r: Vec<f32>,
    hop_pos: usize,

    // Scratch FFT buffers (pre-allocated)
    fft_l_re: Vec<f32>,
    fft_l_im: Vec<f32>,
    fft_r_re: Vec<f32>,
    fft_r_im: Vec<f32>,

    // Noise profile & smoothed gain mask
    noise_psd: Vec<f32>,
    learn_acc: Vec<f32>,
    raw_gain: Vec<f32>,
    smooth_gain: Vec<f32>,

    learn_delay_frames: u32,
    learn_delay_left: u32,
    learn_frames_total: u32,
    learn_frames_done: u32,
    learning: bool,
    has_profile: bool,
    last_learn_seq: u32,
}

impl StereoSpectralDenoiser {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        // ~5.3 ms hop at both 48 kHz (512/256) and 96 kHz (1024/512)
        let n: usize = if sr > 56_000.0 { 1024 } else { 512 };
        let hop = n / 2;
        let bins = n / 2 + 1;

        // Square-root Hann window for exact 50% OLA perfect reconstruction
        let mut window = vec![0.0_f32; n];
        for (i, w) in window.iter_mut().enumerate() {
            *w = (PI * (i as f32 + 0.5) / n as f32).sin();
        }

        // Precompute bit-reversal table
        let bits = n.trailing_zeros();
        let mut bit_rev = vec![0usize; n];
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS - bits);
        }

        // Precompute radix-2 twiddle factors for each stage
        let mut twiddles_re = Vec::with_capacity(n / 2);
        let mut twiddles_im = Vec::with_capacity(n / 2);
        for k in 0..(n / 2) {
            let ang = -2.0 * PI * (k as f32) / (n as f32);
            twiddles_re.push(ang.cos());
            twiddles_im.push(ang.sin());
        }

        // ~350 ms pre-roll after mouse button release so click/desk transient dies out before learning
        let learn_delay_frames = ((0.35 * sr / hop as f32).round() as u32).clamp(8, 120);
        // ~1.5 seconds of noise profile capture
        let learn_frames_total = ((1.5 * sr / hop as f32).round() as u32).clamp(40, 400);

        Self {
            n,
            hop,
            bins,
            window,
            bit_rev,
            twiddles_re,
            twiddles_im,
            in_buf_l: vec![0.0; n],
            in_buf_r: vec![0.0; n],
            out_buf_l: vec![0.0; n],
            out_buf_r: vec![0.0; n],
            hop_pos: 0,
            fft_l_re: vec![0.0; n],
            fft_l_im: vec![0.0; n],
            fft_r_re: vec![0.0; n],
            fft_r_im: vec![0.0; n],
            noise_psd: vec![0.0; bins],
            learn_acc: vec![0.0; bins],
            raw_gain: vec![1.0; bins],
            smooth_gain: vec![1.0; bins],
            learn_delay_frames,
            learn_delay_left: 0,
            learn_frames_total,
            learn_frames_done: 0,
            learning: false,
            has_profile: false,
            last_learn_seq: 0,
        }
    }

    /// Current learning status for UI telemetry:
    /// `0` = not learned yet, `1` = waiting 350 ms click-skip delay,
    /// `2..=100` = learning progress %, `101` = profile ready.
    #[inline]
    pub fn status_code(&self) -> u8 {
        if self.learning {
            if self.learn_delay_left > 0 {
                return 1;
            }
            let pct = ((self.learn_frames_done as f32 / self.learn_frames_total.max(1) as f32)
                * 98.0)
                .round() as u8;
            (pct + 2).clamp(2, 100)
        } else if self.has_profile {
            101
        } else {
            0
        }
    }

    /// Trigger a fresh 1.5s noise profile capture after a 350 ms click-avoidance delay.
    #[inline]
    fn start_learning(&mut self) {
        self.learning = true;
        self.learn_delay_left = self.learn_delay_frames;
        self.learn_frames_done = 0;
        self.learn_acc.fill(0.0);
    }

    /// Process one stereo sample (zero allocations).
    #[inline]
    pub fn process(
        &mut self,
        stereo: [f32; 2],
        enabled: bool,
        strength: f32,
        max_cut_db: f32,
        learn_seq: u32,
    ) -> [f32; 2] {
        if learn_seq != self.last_learn_seq {
            self.last_learn_seq = learn_seq;
            self.start_learning();
        }

        if !enabled && !self.learning {
            return stereo;
        }

        // Write incoming sample into second half of analysis buffer
        let write_idx = self.hop + self.hop_pos;
        self.in_buf_l[write_idx] = stereo[0];
        self.in_buf_r[write_idx] = stereo[1];

        // Read previously synthesized OLA sample from first half of output buffer
        let out = [self.out_buf_l[self.hop_pos], self.out_buf_r[self.hop_pos]];

        self.hop_pos += 1;
        if self.hop_pos >= self.hop {
            self.process_frame(strength, max_cut_db);
            self.hop_pos = 0;
        }

        if enabled && self.has_profile && !self.learning {
            out
        } else {
            // During learning or before profile exists, pass dry audio cleanly
            stereo
        }
    }

    fn process_frame(&mut self, strength: f32, max_cut_db: f32) {
        let n = self.n;
        let hop = self.hop;
        let bins = self.bins;

        // 1. Apply analysis sqrt-Hann window and copy into FFT scratch buffers
        for i in 0..n {
            let w = self.window[i];
            self.fft_l_re[i] = self.in_buf_l[i] * w;
            self.fft_l_im[i] = 0.0;
            self.fft_r_re[i] = self.in_buf_r[i] * w;
            self.fft_r_im[i] = 0.0;
        }

        // Shift analysis input buffer left by `hop`
        self.in_buf_l.copy_within(hop..n, 0);
        self.in_buf_r.copy_within(hop..n, 0);

        // 2. Forward FFT on both channels
        Self::fft_in_place(
            &mut self.fft_l_re,
            &mut self.fft_l_im,
            &self.bit_rev,
            &self.twiddles_re,
            &self.twiddles_im,
            false,
        );
        Self::fft_in_place(
            &mut self.fft_r_re,
            &mut self.fft_r_im,
            &self.bit_rev,
            &self.twiddles_re,
            &self.twiddles_im,
            false,
        );

        // 3. Either accumulate noise profile OR compute stereo-linked Wiener gain mask
        if self.learning {
            if self.learn_delay_left > 0 {
                // Wait out mouse-click release transient before accumulating noise spectrum
                self.learn_delay_left -= 1;
            } else {
                for k in 0..bins {
                    let p_l =
                        self.fft_l_re[k] * self.fft_l_re[k] + self.fft_l_im[k] * self.fft_l_im[k];
                    let p_r =
                        self.fft_r_re[k] * self.fft_r_re[k] + self.fft_r_im[k] * self.fft_r_im[k];
                    self.learn_acc[k] += p_l.max(p_r);
                }
                self.learn_frames_done += 1;
                if self.learn_frames_done >= self.learn_frames_total {
                    let inv = 1.25 / (self.learn_frames_done.max(1) as f32);
                    for k in 0..bins {
                        self.noise_psd[k] = self.learn_acc[k] * inv;
                        self.smooth_gain[k] = 1.0;
                    }
                    self.learning = false;
                    self.has_profile = true;
                }
            }
        } else if self.has_profile {
            let strength = strength.clamp(0.0, 1.0);
            // Over-subtraction factor alpha in [0.6, 2.8]
            let alpha = 0.6 + strength * 2.2;
            let floor_gain = db_to_linear(-max_cut_db.clamp(0.0, 30.0));

            for k in 0..bins {
                let p_l = self.fft_l_re[k] * self.fft_l_re[k] + self.fft_l_im[k] * self.fft_l_im[k];
                let p_r = self.fft_r_re[k] * self.fft_r_re[k] + self.fft_r_im[k] * self.fft_r_im[k];
                // Use max(L, R) so panned sound sources are never mistakenly suppressed
                let p = p_l.max(p_r);
                let n_psd = self.noise_psd[k];
                let g = if p <= 1e-18 {
                    floor_gain
                } else {
                    ((p - alpha * n_psd) / p).clamp(floor_gain, 1.0)
                };
                self.raw_gain[k] = g;
            }

            // 3-tap frequency smoothing + asymmetric temporal smoothing (prevents musical noise)
            for k in 0..bins {
                let g_prev = if k > 0 { self.raw_gain[k - 1] } else { self.raw_gain[k] };
                let g_curr = self.raw_gain[k];
                let g_next = if k + 1 < bins {
                    self.raw_gain[k + 1]
                } else {
                    self.raw_gain[k]
                };
                let g_freq = 0.20 * g_prev + 0.60 * g_curr + 0.20 * g_next;

                let prev = self.smooth_gain[k];
                // Fast attack (0.68) for instant voice onset, smooth release (0.20) for clean tail
                let coeff = if g_freq > prev { 0.68 } else { 0.20 };
                let g_final = prev + (g_freq - prev) * coeff;
                self.smooth_gain[k] = g_final;

                // Apply identical real gain to L & R (and conjugate mirror) -> 0 deg phase shift!
                self.fft_l_re[k] *= g_final;
                self.fft_l_im[k] *= g_final;
                self.fft_r_re[k] *= g_final;
                self.fft_r_im[k] *= g_final;
                if k > 0 && k < n / 2 {
                    let mirror = n - k;
                    self.fft_l_re[mirror] *= g_final;
                    self.fft_l_im[mirror] *= g_final;
                    self.fft_r_re[mirror] *= g_final;
                    self.fft_r_im[mirror] *= g_final;
                }
            }
        }

        // 4. Inverse FFT on both channels
        Self::fft_in_place(
            &mut self.fft_l_re,
            &mut self.fft_l_im,
            &self.bit_rev,
            &self.twiddles_re,
            &self.twiddles_im,
            true,
        );
        Self::fft_in_place(
            &mut self.fft_r_re,
            &mut self.fft_r_im,
            &self.bit_rev,
            &self.twiddles_re,
            &self.twiddles_im,
            true,
        );

        // 5. Shift output OLA buffer left by `hop`, zero new tail, and overlap-add synthesis window
        self.out_buf_l.copy_within(hop..n, 0);
        self.out_buf_r.copy_within(hop..n, 0);
        for i in hop..n {
            self.out_buf_l[i] = 0.0;
            self.out_buf_r[i] = 0.0;
        }
        for i in 0..n {
            let w = self.window[i];
            let yl = self.fft_l_re[i] * w;
            let yr = self.fft_r_re[i] * w;
            self.out_buf_l[i] += if yl.is_finite() { yl } else { 0.0 };
            self.out_buf_r[i] += if yr.is_finite() { yr } else { 0.0 };
        }
    }

    /// In-place iterative Radix-2 Cooley-Tukey FFT (zero allocations).
    fn fft_in_place(
        re: &mut [f32],
        im: &mut [f32],
        bit_rev: &[usize],
        tw_re: &[f32],
        tw_im: &[f32],
        inverse: bool,
    ) {
        let n = re.len();
        for (i, &j) in bit_rev.iter().enumerate() {
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let sign = if inverse { -1.0_f32 } else { 1.0_f32 };
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            let mut base = 0;
            while base < n {
                for j in 0..half {
                    let tw_idx = j * step;
                    let wr = tw_re[tw_idx];
                    let wi = tw_im[tw_idx] * sign;
                    let idx_a = base + j;
                    let idx_b = idx_a + half;
                    let br = re[idx_b];
                    let bi = im[idx_b];
                    let tr = wr * br - wi * bi;
                    let ti = wr * bi + wi * br;
                    re[idx_b] = re[idx_a] - tr;
                    im[idx_b] = im[idx_a] - ti;
                    re[idx_a] += tr;
                    im[idx_a] += ti;
                }
                base += len;
            }
            len <<= 1;
        }

        if inverse {
            let inv_n = 1.0 / (n as f32);
            for i in 0..n {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }
}

/// Zero-allocation, 4-channel spatially-linked B-Format (ACN `[W, Y, Z, X]`) STFT Wiener Denoiser.
///
/// Computes rotation-invariant total B-Format energy per bin (`|W|^2 + |Y|^2 + |Z|^2 + |X|^2`)
/// and applies ONE identical real-valued Wiener gain mask to all 4 channels, preserving 100% of
/// inter-channel directional ratios and phase while keeping the 3D DOA compass & Spatial Focus
/// rock-steady under stationary fan/AC noise.
pub struct BFormatSpectralDenoiser {
    n: usize,
    hop: usize,
    bins: usize,
    window: Vec<f32>,
    bit_rev: Vec<usize>,
    twiddles_re: Vec<f32>,
    twiddles_im: Vec<f32>,

    in_buf: [Vec<f32>; 4],
    out_buf: [Vec<f32>; 4],
    hop_pos: usize,

    fft_re: [Vec<f32>; 4],
    fft_im: [Vec<f32>; 4],

    noise_psd: Vec<f32>,
    learn_acc: Vec<f32>,
    raw_gain: Vec<f32>,
    smooth_gain: Vec<f32>,

    learn_delay_frames: u32,
    learn_delay_left: u32,
    learn_frames_total: u32,
    learn_frames_done: u32,
    learning: bool,
    has_profile: bool,
    last_learn_seq: u32,
}

impl BFormatSpectralDenoiser {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let n: usize = if sr > 56_000.0 { 1024 } else { 512 };
        let hop = n / 2;
        let bins = n / 2 + 1;

        let mut window = vec![0.0_f32; n];
        for (i, w) in window.iter_mut().enumerate() {
            *w = (PI * (i as f32 + 0.5) / n as f32).sin();
        }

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

        let learn_delay_frames = ((0.35 * sr / hop as f32).round() as u32).clamp(8, 120);
        let learn_frames_total = ((1.5 * sr / hop as f32).round() as u32).clamp(40, 400);

        Self {
            n,
            hop,
            bins,
            window,
            bit_rev,
            twiddles_re,
            twiddles_im,
            in_buf: std::array::from_fn(|_| vec![0.0; n]),
            out_buf: std::array::from_fn(|_| vec![0.0; n]),
            hop_pos: 0,
            fft_re: std::array::from_fn(|_| vec![0.0; n]),
            fft_im: std::array::from_fn(|_| vec![0.0; n]),
            noise_psd: vec![0.0; bins],
            learn_acc: vec![0.0; bins],
            raw_gain: vec![1.0; bins],
            smooth_gain: vec![1.0; bins],
            learn_delay_frames,
            learn_delay_left: 0,
            learn_frames_total,
            learn_frames_done: 0,
            learning: false,
            has_profile: false,
            last_learn_seq: 0,
        }
    }

    #[inline]
    pub fn status_code(&self) -> u8 {
        if self.learning {
            if self.learn_delay_left > 0 {
                return 1;
            }
            let pct = ((self.learn_frames_done as f32 / self.learn_frames_total.max(1) as f32)
                * 98.0)
                .round() as u8;
            (pct + 2).clamp(2, 100)
        } else if self.has_profile {
            101
        } else {
            0
        }
    }

    #[inline]
    fn start_learning(&mut self) {
        self.learning = true;
        self.learn_delay_left = self.learn_delay_frames;
        self.learn_frames_done = 0;
        self.learn_acc.fill(0.0);
    }

    /// Process one B-Format `[W, Y, Z, X]` sample frame (zero allocations).
    #[inline]
    pub fn process(
        &mut self,
        b: [f32; 4],
        enabled: bool,
        strength: f32,
        max_cut_db: f32,
        learn_seq: u32,
    ) -> [f32; 4] {
        if learn_seq != self.last_learn_seq {
            self.last_learn_seq = learn_seq;
            self.start_learning();
        }

        if !enabled && !self.learning {
            return b;
        }

        let write_idx = self.hop + self.hop_pos;
        let mut out = [0.0_f32; 4];
        for ch in 0..4 {
            self.in_buf[ch][write_idx] = b[ch];
            out[ch] = self.out_buf[ch][self.hop_pos];
        }

        self.hop_pos += 1;
        if self.hop_pos >= self.hop {
            self.process_frame(strength, max_cut_db);
            self.hop_pos = 0;
        }

        if enabled && self.has_profile && !self.learning {
            out
        } else {
            b
        }
    }

    fn process_frame(&mut self, strength: f32, max_cut_db: f32) {
        let n = self.n;
        let hop = self.hop;
        let bins = self.bins;

        for ch in 0..4 {
            for i in 0..n {
                self.fft_re[ch][i] = self.in_buf[ch][i] * self.window[i];
                self.fft_im[ch][i] = 0.0;
            }
            self.in_buf[ch].copy_within(hop..n, 0);
            StereoSpectralDenoiser::fft_in_place(
                &mut self.fft_re[ch],
                &mut self.fft_im[ch],
                &self.bit_rev,
                &self.twiddles_re,
                &self.twiddles_im,
                false,
            );
        }

        if self.learning {
            if self.learn_delay_left > 0 {
                self.learn_delay_left -= 1;
            } else {
                for k in 0..bins {
                    let mut p = 0.0_f32;
                    for ch in 0..4 {
                        let re = self.fft_re[ch][k];
                        let im = self.fft_im[ch][k];
                        p += re * re + im * im;
                    }
                    self.learn_acc[k] += p;
                }
                self.learn_frames_done += 1;
                if self.learn_frames_done >= self.learn_frames_total {
                    let inv = 1.25 / (self.learn_frames_done.max(1) as f32);
                    for k in 0..bins {
                        self.noise_psd[k] = self.learn_acc[k] * inv;
                        self.smooth_gain[k] = 1.0;
                    }
                    self.learning = false;
                    self.has_profile = true;
                }
            }
        } else if self.has_profile {
            let strength = strength.clamp(0.0, 1.0);
            let alpha = 0.6 + strength * 2.2;
            let floor_gain = db_to_linear(-max_cut_db.clamp(0.0, 30.0));

            for k in 0..bins {
                let mut p = 0.0_f32;
                for ch in 0..4 {
                    let re = self.fft_re[ch][k];
                    let im = self.fft_im[ch][k];
                    p += re * re + im * im;
                }
                let n_psd = self.noise_psd[k];
                let g = if p <= 1e-18 {
                    floor_gain
                } else {
                    ((p - alpha * n_psd) / p).clamp(floor_gain, 1.0)
                };
                self.raw_gain[k] = g;
            }

            for k in 0..bins {
                let g_prev = if k > 0 {
                    self.raw_gain[k - 1]
                } else {
                    self.raw_gain[k]
                };
                let g_curr = self.raw_gain[k];
                let g_next = if k + 1 < bins {
                    self.raw_gain[k + 1]
                } else {
                    self.raw_gain[k]
                };
                let g_freq = 0.20 * g_prev + 0.60 * g_curr + 0.20 * g_next;

                let prev = self.smooth_gain[k];
                let coeff = if g_freq > prev { 0.68 } else { 0.20 };
                let g_final = prev + (g_freq - prev) * coeff;
                self.smooth_gain[k] = g_final;

                // Multiply all 4 B-Format channels by the EXACT same scalar gain -> 100% spatial preservation
                for ch in 0..4 {
                    self.fft_re[ch][k] *= g_final;
                    self.fft_im[ch][k] *= g_final;
                    if k > 0 && k < n / 2 {
                        let mirror = n - k;
                        self.fft_re[ch][mirror] *= g_final;
                        self.fft_im[ch][mirror] *= g_final;
                    }
                }
            }
        }

        for ch in 0..4 {
            StereoSpectralDenoiser::fft_in_place(
                &mut self.fft_re[ch],
                &mut self.fft_im[ch],
                &self.bit_rev,
                &self.twiddles_re,
                &self.twiddles_im,
                true,
            );
            self.out_buf[ch].copy_within(hop..n, 0);
            self.out_buf[ch][hop..n].fill(0.0);
            for i in 0..n {
                let y = self.fft_re[ch][i] * self.window[i];
                self.out_buf[ch][i] += if y.is_finite() { y } else { 0.0 };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectral_denoiser_learns_stationary_noise_and_suppresses_it_while_keeping_voice() {
        let sr = 48_000.0;
        let mut den = StereoSpectralDenoiser::new(sr);

        // Deterministic pseudo-white noise (fan/AC) via LCG
        let mut seed: u32 = 0x1234_5678;
        let mut next_noise = || -> f32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let u = ((seed >> 8) as f32) / 16_777_216.0;
            (u * 2.0 - 1.0) * 0.015
        };

        // 1. Trigger learn (learn_seq = 1): inject a loud mouse click in the first 100 ms,
        //    then feed 2.0s of stationary noise (350 ms click-skip delay + 1.5s capture).
        for i in 0..96_000 {
            let click = if i < 2_400 { 0.9 } else { 0.0 };
            let n = next_noise() + click;
            let _ = den.process([n, n * 0.8], true, 0.8, 20.0, 1);
        }
        assert_eq!(den.status_code(), 101, "noise profile should be learned");

        // 2. Measure residual noise RMS after learning
        let mut noise_sq_in = 0.0_f32;
        let mut noise_sq_out = 0.0_f32;
        for i in 0..16_000 {
            let n = next_noise();
            let y = den.process([n, n * 0.8], true, 0.8, 20.0, 1);
            assert!(y[0].is_finite() && y[1].is_finite());
            if i >= 4_000 {
                noise_sq_in += n * n;
                noise_sq_out += y[0] * y[0];
            }
        }
        let reduction_db = 10.0 * (noise_sq_in / noise_sq_out.max(1e-12)).log10();
        assert!(
            reduction_db > 10.0,
            "expected >10 dB stationary noise suppression, got {reduction_db:.1} dB"
        );

        // 3. Feed a loud 440 Hz voice tone + noise, verify voice passes cleanly & stereo ratio preserved
        let mut voice_sq_l = 0.0_f32;
        let mut voice_sq_r = 0.0_f32;
        for i in 0..12_000 {
            let v = (2.0 * PI * 440.0 * i as f32 / sr).sin() * 0.35;
            let n = next_noise();
            let y = den.process([v + n, 0.5 * v + n * 0.8], true, 0.8, 20.0, 1);
            if i >= 4_000 {
                voice_sq_l += y[0] * y[0];
                voice_sq_r += y[1] * y[1];
            }
        }
        let rms_l = (voice_sq_l / 8_000.0).sqrt();
        let rms_r = (voice_sq_r / 8_000.0).sqrt();
        assert!(rms_l > 0.20, "expected voice to pass cleanly, got rms_l={rms_l}");
        assert!(
            (rms_l / rms_r - 2.0).abs() < 0.15,
            "expected stereo L/R ratio ~2.0 preserved, got {}",
            rms_l / rms_r
        );
    }

    #[test]
    fn bformat_denoiser_suppresses_noise_and_preserves_doa_ratio() {
        let sr = 48_000.0;
        let mut den = BFormatSpectralDenoiser::new(sr);

        let mut seed: u32 = 0x9E37_79B9;
        let mut next_noise = || -> f32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let u = ((seed >> 8) as f32) / 16_777_216.0;
            (u * 2.0 - 1.0) * 0.015
        };

        // Learn directional fan noise coming from +Y (left)
        for _ in 0..96_000 {
            let n = next_noise();
            let _ = den.process([n, n, 0.2 * n, -0.3 * n], true, 0.85, 20.0, 1);
        }
        assert_eq!(den.status_code(), 101);

        // Verify stationary noise reduction on W
        let mut in_sq = 0.0_f32;
        let mut out_sq = 0.0_f32;
        for i in 0..16_000 {
            let n = next_noise();
            let y = den.process([n, n, 0.2 * n, -0.3 * n], true, 0.85, 20.0, 1);
            if i >= 4_000 {
                in_sq += n * n;
                out_sq += y[0] * y[0];
            }
        }
        let red_db = 10.0 * (in_sq / out_sq.max(1e-12)).log10();
        assert!(red_db > 10.0, "expected >10 dB B-format noise cut, got {red_db:.1} dB");

        // Verify a voice plane wave from (+X, +0.5Y) preserves X/Y directional ratio
        let mut x_sq = 0.0_f32;
        let mut y_sq = 0.0_f32;
        for i in 0..12_000 {
            let v = (2.0 * PI * 500.0 * i as f32 / sr).sin() * 0.35;
            let n = next_noise();
            let out = den.process([v + n, 0.5 * v + n, 0.2 * n, v - 0.3 * n], true, 0.85, 20.0, 1);
            if i >= 4_000 {
                y_sq += out[1] * out[1];
                x_sq += out[3] * out[3];
            }
        }
        let ratio = (x_sq / y_sq.max(1e-12)).sqrt();
        assert!(
            (ratio - 2.0).abs() < 0.15,
            "expected B-Format X/Y ratio ~2.0 preserved, got {ratio:.2}"
        );
    }
}
