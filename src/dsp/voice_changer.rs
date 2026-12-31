use std::f32::consts::PI;

/// Zero-allocation RoVee-style real-time Voice Changer:
/// - Stereo dual-tap Hann-crossfaded Pitch Shifter (`-12..+12` semitones)
/// - Independent STFT Spectral-Envelope Formant Warper (`-12..+12` semitones)
/// - Classic Phase-Locked Robotizer mode (`Robot`)
///
/// Preserves Ambisonic stereo imaging by applying identical delay taps and real-valued
/// formant gain masks to both L and R channels. Zero heap allocations during `process()`.
pub struct StereoVoiceChanger {
    sr: f32,
    // 1. Stereo dual-tap pitch shifter (pre-allocated)
    shift_buf: Vec<[f32; 2]>,
    shift_write: usize,
    grain_len: f32,
    phase: f32,
    smooth_pitch_ratio: f32,

    // 2. STFT spectral-envelope formant warper + robotizer (pre-allocated)
    n: usize,
    hop: usize,
    bins: usize,
    env_half_win: usize,
    window: Vec<f32>,
    bit_rev: Vec<usize>,
    twiddles_re: Vec<f32>,
    twiddles_im: Vec<f32>,
    in_buf_l: Vec<f32>,
    in_buf_r: Vec<f32>,
    out_buf_l: Vec<f32>,
    out_buf_r: Vec<f32>,
    hop_pos: usize,
    fft_l_re: Vec<f32>,
    fft_l_im: Vec<f32>,
    fft_r_re: Vec<f32>,
    fft_r_im: Vec<f32>,
    log_mag: Vec<f32>,
    env_tmp: Vec<f32>,
    env_log: Vec<f32>,
}

impl StereoVoiceChanger {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let grain_len = (sr * 0.026).clamp(256.0, 2600.0);
        let shift_cap = ((grain_len as usize) * 4).max(4096);

        // ~5.3 ms STFT hop at 48 kHz (512/256) and 96 kHz (1024/512)
        let n: usize = if sr > 56_000.0 { 1024 } else { 512 };
        let hop = n / 2;
        let bins = n / 2 + 1;
        // ~320 Hz half-window extracts smooth vocal tract formant envelope without tracking pitch harmonics
        let bin_hz = sr / n as f32;
        let env_half_win = ((320.0 / bin_hz).round() as usize).clamp(2, 10);

        // Square-root Hann window for exact 50% OLA perfect reconstruction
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

        Self {
            sr,
            shift_buf: vec![[0.0; 2]; shift_cap],
            shift_write: 0,
            grain_len,
            phase: 0.0,
            smooth_pitch_ratio: 1.0,
            n,
            hop,
            bins,
            env_half_win,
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
            log_mag: vec![0.0; bins],
            env_tmp: vec![0.0; bins],
            env_log: vec![0.0; bins],
        }
    }

    #[inline]
    pub fn process(
        &mut self,
        stereo: [f32; 2],
        enabled: bool,
        pitch_semi: f32,
        formant_semi: f32,
        robot: bool,
        mix: f32,
    ) -> [f32; 2] {
        if !enabled {
            self.smooth_pitch_ratio = 1.0;
            return stereo;
        }

        let target_pitch = 2.0_f32.powf(pitch_semi.clamp(-12.0, 12.0) / 12.0);
        let formant_ratio = 2.0_f32.powf(formant_semi.clamp(-12.0, 12.0) / 12.0);
        // Smooth pitch transitions (~12 ms) so turning Pitch knob never clicks
        let alpha = 1.0 - (-1.0 / (0.012 * self.sr)).exp();
        self.smooth_pitch_ratio += (target_pitch - self.smooth_pitch_ratio) * alpha;

        // 1. Time-domain stereo pitch shift (shifts both pitch and formants by smooth_pitch_ratio)
        let pitched = if (self.smooth_pitch_ratio - 1.0).abs() > 1e-4 {
            self.process_pitch_shift(stereo, self.smooth_pitch_ratio)
        } else {
            let cap = self.shift_buf.len();
            self.shift_buf[self.shift_write] = stereo;
            self.shift_write = (self.shift_write + 1) % cap;
            stereo
        };

        // 2. STFT spectral-envelope formant warp (corrects formants to exact `formant_ratio`) + Robotizer
        let env_warp = (formant_ratio / self.smooth_pitch_ratio).clamp(0.45, 2.25);
        let needs_stft = robot || (env_warp - 1.0).abs() > 0.015;
        let wet = if needs_stft {
            self.process_stft_formant(pitched, env_warp, robot)
        } else {
            pitched
        };

        let m = mix.clamp(0.0, 1.0);
        [
            stereo[0] * (1.0 - m) + wet[0] * m,
            stereo[1] * (1.0 - m) + wet[1] * m,
        ]
    }

    #[inline]
    fn process_pitch_shift(&mut self, stereo: [f32; 2], ratio: f32) -> [f32; 2] {
        let cap = self.shift_buf.len();
        self.shift_buf[self.shift_write] = stereo;

        let step = (1.0 - ratio) / self.grain_len;
        self.phase = (self.phase + step).rem_euclid(1.0);
        let p0 = self.phase;
        let p1 = (self.phase + 0.5).rem_euclid(1.0);

        let s0 = self.read_interpolated(2.0 + p0 * self.grain_len);
        let s1 = self.read_interpolated(2.0 + p1 * self.grain_len);

        let w0 = 0.5 - 0.5 * (2.0 * PI * p0).cos();
        let w1 = 1.0 - w0;
        let out = [s0[0] * w0 + s1[0] * w1, s0[1] * w0 + s1[1] * w1];

        self.shift_write += 1;
        if self.shift_write >= cap {
            self.shift_write = 0;
        }
        out
    }

    #[inline]
    fn read_interpolated(&self, delay_samples: f32) -> [f32; 2] {
        let cap = self.shift_buf.len();
        let d = delay_samples.clamp(1.0, (cap - 3) as f32);
        let d_int = d.floor() as usize;
        let frac = d - d_int as f32;
        let idx0 = (self.shift_write + cap - d_int) % cap;
        let idx1 = (idx0 + cap - 1) % cap;
        let a = self.shift_buf[idx0];
        let b = self.shift_buf[idx1];
        [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac]
    }

    #[inline]
    fn process_stft_formant(&mut self, stereo: [f32; 2], env_warp: f32, robot: bool) -> [f32; 2] {
        let write_idx = self.hop + self.hop_pos;
        self.in_buf_l[write_idx] = if stereo[0].is_finite() { stereo[0] } else { 0.0 };
        self.in_buf_r[write_idx] = if stereo[1].is_finite() { stereo[1] } else { 0.0 };

        let out = [self.out_buf_l[self.hop_pos], self.out_buf_r[self.hop_pos]];

        self.hop_pos += 1;
        if self.hop_pos >= self.hop {
            self.process_stft_frame(env_warp, robot);
            self.hop_pos = 0;
        }
        out
    }

    fn process_stft_frame(&mut self, env_warp: f32, robot: bool) {
        let n = self.n;
        let hop = self.hop;
        let bins = self.bins;

        for i in 0..n {
            let w = self.window[i];
            self.fft_l_re[i] = self.in_buf_l[i] * w;
            self.fft_l_im[i] = 0.0;
            self.fft_r_re[i] = self.in_buf_r[i] * w;
            self.fft_r_im[i] = 0.0;
        }
        self.in_buf_l.copy_within(hop..n, 0);
        self.in_buf_r.copy_within(hop..n, 0);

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

        // Extract stereo-linked log magnitude spectrum
        for k in 0..bins {
            let m_l = (self.fft_l_re[k] * self.fft_l_re[k] + self.fft_l_im[k] * self.fft_l_im[k])
                .sqrt();
            let m_r = (self.fft_r_re[k] * self.fft_r_re[k] + self.fft_r_im[k] * self.fft_r_im[k])
                .sqrt();
            let m = 0.5 * (m_l + m_r);
            self.log_mag[k] = (m + 1e-6).ln();
        }

        // 2-pass moving average approximates a Gaussian smoother -> clean formant envelope
        let hw = self.env_half_win;
        for k in 0..bins {
            let lo = k.saturating_sub(hw);
            let hi = (k + hw).min(bins - 1);
            let sum: f32 = self.log_mag[lo..=hi].iter().sum();
            self.env_tmp[k] = sum / (hi - lo + 1) as f32;
        }
        for k in 0..bins {
            let lo = k.saturating_sub(hw);
            let hi = (k + hw).min(bins - 1);
            let sum: f32 = self.env_tmp[lo..=hi].iter().sum();
            self.env_log[k] = sum / (hi - lo + 1) as f32;
        }

        // Apply formant warp gain (and optional zero-phase robotization) identically to L & R
        let max_bin_f = (bins - 1) as f32;
        for k in 0..bins {
            let gain = if (env_warp - 1.0).abs() > 0.015 {
                let src_k = (k as f32 / env_warp).clamp(0.0, max_bin_f);
                let k0 = src_k.floor() as usize;
                let k1 = (k0 + 1).min(bins - 1);
                let frac = src_k - k0 as f32;
                let warped_env = self.env_log[k0] + (self.env_log[k1] - self.env_log[k0]) * frac;
                (warped_env - self.env_log[k]).exp().clamp(0.18, 4.5)
            } else {
                1.0
            };

            if robot {
                // Phase-locked robotization: lock bin phase to 0 while keeping magnitude + formant warp
                let mag_l = (self.fft_l_re[k] * self.fft_l_re[k]
                    + self.fft_l_im[k] * self.fft_l_im[k])
                    .sqrt()
                    * gain;
                let mag_r = (self.fft_r_re[k] * self.fft_r_re[k]
                    + self.fft_r_im[k] * self.fft_r_im[k])
                    .sqrt()
                    * gain;
                self.fft_l_re[k] = mag_l;
                self.fft_l_im[k] = 0.0;
                self.fft_r_re[k] = mag_r;
                self.fft_r_im[k] = 0.0;
                if k > 0 && k < n / 2 {
                    let mirror = n - k;
                    self.fft_l_re[mirror] = mag_l;
                    self.fft_l_im[mirror] = 0.0;
                    self.fft_r_re[mirror] = mag_r;
                    self.fft_r_im[mirror] = 0.0;
                }
            } else {
                self.fft_l_re[k] *= gain;
                self.fft_l_im[k] *= gain;
                self.fft_r_re[k] *= gain;
                self.fft_r_im[k] *= gain;
                if k > 0 && k < n / 2 {
                    let mirror = n - k;
                    self.fft_l_re[mirror] *= gain;
                    self.fft_l_im[mirror] *= gain;
                    self.fft_r_re[mirror] *= gain;
                    self.fft_r_im[mirror] *= gain;
                }
            }
        }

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

        self.out_buf_l.copy_within(hop..n, 0);
        self.out_buf_r.copy_within(hop..n, 0);
        self.out_buf_l[hop..n].fill(0.0);
        self.out_buf_r[hop..n].fill(0.0);
        for i in 0..n {
            let w = self.window[i];
            let yl = self.fft_l_re[i] * w;
            let yr = self.fft_r_re[i] * w;
            self.out_buf_l[i] += if yl.is_finite() { yl } else { 0.0 };
            self.out_buf_r[i] += if yr.is_finite() { yr } else { 0.0 };
        }
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_changer_pitch_formant_and_robot_are_finite_and_preserve_stereo() {
        let sr = 48_000.0;
        let mut vc = StereoVoiceChanger::new(sr);
        let mut sq_l = 0.0_f32;
        let mut sq_r = 0.0_f32;
        for i in 0..8_000 {
            let t = i as f32 / sr;
            let sig = (2.0 * PI * 220.0 * t).sin() * 0.3 + (2.0 * PI * 660.0 * t).sin() * 0.15;
            let y = vc.process([sig, sig * 0.5], true, 5.0, 3.5, false, 1.0);
            assert!(y[0].is_finite() && y[1].is_finite());
            if i >= 2_000 {
                sq_l += y[0] * y[0];
                sq_r += y[1] * y[1];
            }
        }
        let rms_l = (sq_l / 6_000.0).sqrt();
        let rms_r = (sq_r / 6_000.0).sqrt();
        assert!(rms_l > 0.1, "expected audible shifted voice, got {rms_l}");
        assert!(
            (rms_l / rms_r - 2.0).abs() < 0.05,
            "expected exact 2:1 stereo ratio preserved, got {}",
            rms_l / rms_r
        );

        // Also verify robot mode stays finite and audible
        let mut rob_peak = 0.0_f32;
        for i in 0..4_000 {
            let t = i as f32 / sr;
            let sig = (2.0 * PI * 180.0 * t).sin() * 0.35;
            let y = vc.process([sig, sig], true, 0.0, -2.0, true, 1.0);
            assert!(y[0].is_finite() && y[1].is_finite());
            if i >= 1_500 {
                rob_peak = rob_peak.max(y[0].abs());
            }
        }
        assert!(rob_peak > 0.05, "expected audible robot voice, got {rob_peak}");
    }
}
