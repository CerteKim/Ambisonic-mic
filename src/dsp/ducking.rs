use std::f32::consts::PI;

use crate::dsp::db_to_linear;

/// Sidechain ducking strategy applied to captured application audio when the microphone is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum DuckingMode {
    /// Ducks the entire frequency spectrum of the captured app audio uniformly.
    #[default]
    FullBand = 0,
    /// Carves a smooth dynamic vocal pocket around `freq_hz` (Trackspacer-style),
    /// keeping the music's sub-bass and high-frequency sparkle intact.
    FreqBand = 1,
}

impl DuckingMode {
    pub const ALL: [DuckingMode; 2] = [DuckingMode::FullBand, DuckingMode::FreqBand];

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::FreqBand,
            _ => Self::FullBand,
        }
    }
}

#[inline]
fn linear_to_db(x: f32) -> f32 {
    if x <= 1e-5 {
        -100.0
    } else {
        20.0 * x.log10()
    }
}

/// Zero-allocation stereo sidechain ducker for captured application audio.
/// Triggered by the processed microphone signal (`mic_stereo`); supports both
/// Full-Band ducking and surgical Frequency-Band dynamic carving.
pub struct AppSidechainDucker {
    sr: f32,
    env: [f32; 2],
    gain: [f32; 2],
    env_attack: f32,
    env_release: f32,
    gain_attack: f32,

    // Constant 0 dB-peak band-pass biquad for Freq-Band vocal-pocket carving
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: [f32; 2],
    z2: [f32; 2],
    last_freq_hz: f32,
}

impl AppSidechainDucker {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let mut d = Self {
            sr,
            env: [0.0; 2],
            gain: [1.0; 2],
            env_attack: 1.0 - (-1.0 / (0.006 * sr)).exp(),
            env_release: 1.0 - (-1.0 / (0.090 * sr)).exp(),
            gain_attack: 1.0 - (-1.0 / (0.010 * sr)).exp(),
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: [0.0; 2],
            z2: [0.0; 2],
            last_freq_hz: -1.0,
        };
        d.set_bandpass(1000.0);
        d
    }

    fn set_bandpass(&mut self, freq_hz: f32) {
        let f = freq_hz.clamp(250.0, (self.sr * 0.42).min(4000.0));
        // Wide musical vocal pocket (Q = 0.75 -> ~1.8 octaves)
        let w0 = 2.0 * PI * (f / self.sr);
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / (2.0 * 0.75);
        let inv_a0 = 1.0 / (1.0 + alpha);
        self.b0 = alpha * inv_a0;
        self.b1 = 0.0;
        self.b2 = -alpha * inv_a0;
        self.a1 = (-2.0 * cos_w) * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
        self.last_freq_hz = f;
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn process(
        &mut self,
        app_stereo: [f32; 2],
        mic_stereo: [f32; 2],
        enabled: bool,
        mode: DuckingMode,
        stereo_linked: bool,
        threshold_db: f32,
        depth_db: f32,
        release_ms: f32,
        freq_hz: f32,
    ) -> [f32; 2] {
        if !enabled || depth_db <= 0.1 {
            self.gain = [1.0; 2];
            return app_stereo;
        }

        let max_cut = depth_db.clamp(0.0, 24.0);
        let rel_sec = (release_ms.clamp(80.0, 1200.0)) * 0.001;
        let gain_release = 1.0 - (-1.0 / (rel_sec * self.sr)).exp();

        let keys = if stereo_linked {
            let peak = mic_stereo[0].abs().max(mic_stereo[1].abs());
            [peak, peak]
        } else {
            [mic_stereo[0].abs(), mic_stereo[1].abs()]
        };

        for ch in 0..2 {
            let ea = if keys[ch] > self.env[ch] {
                self.env_attack
            } else {
                self.env_release
            };
            self.env[ch] += (keys[ch] - self.env[ch]) * ea;

            let mic_db = linear_to_db(self.env[ch]);
            let over = mic_db - threshold_db;
            let cut_db = if over <= 0.0 {
                0.0
            } else {
                ((over / 10.0).min(1.0)) * max_cut
            };
            let target_gain = db_to_linear(-cut_db);

            let ga = if target_gain < self.gain[ch] {
                self.gain_attack
            } else {
                gain_release
            };
            self.gain[ch] += (target_gain - self.gain[ch]) * ga;
        }

        match mode {
            DuckingMode::FullBand => [
                app_stereo[0] * self.gain[0],
                app_stereo[1] * self.gain[1],
            ],
            DuckingMode::FreqBand => {
                if (freq_hz - self.last_freq_hz).abs() > 2.0 {
                    self.set_bandpass(freq_hz);
                }
                let mut out = [0.0_f32; 2];
                for ch in 0..2 {
                    let x = app_stereo[ch];
                    let band = self.b0 * x + self.z1[ch];
                    self.z1[ch] = self.b1 * x - self.a1 * band + self.z2[ch];
                    self.z2[ch] = self.b2 * x - self.a2 * band;
                    out[ch] = x - band * (1.0 - self.gain[ch]);
                }
                out
            }
        }
    }
}

/// High-quality zero-allocation 75%-overlap Stereo Phase Vocoder pitch shifter
/// for polyphonic music / captured application audio (`-12..+12` semitones).
///
/// Uses a 2048-point (48 kHz) / 4096-point (96 kHz) 4x-overlapped Hann STFT with
/// true instantaneous-frequency estimation and inter-channel stereo phase preservation
/// (dramatically cleaner than time-domain granular shifting for chords & vocals).
/// Bit-exact 0-latency bypass when `pitch_semi == 0.0`.
pub struct StereoPitchShifter {
    n: usize,
    hop: usize,
    bins: usize,
    window: Vec<f32>,
    bit_rev: Vec<usize>,
    twiddles_re: Vec<f32>,
    twiddles_im: Vec<f32>,

    // OLA ring buffers
    in_buf_l: Vec<f32>,
    in_buf_r: Vec<f32>,
    out_buf_l: Vec<f32>,
    out_buf_r: Vec<f32>,
    hop_pos: usize,

    // Scratch FFT buffers
    fft_l_re: Vec<f32>,
    fft_l_im: Vec<f32>,
    fft_r_re: Vec<f32>,
    fft_r_im: Vec<f32>,

    // Phase vocoder analysis / synthesis state
    ana_mag_l: Vec<f32>,
    ana_mag_r: Vec<f32>,
    ana_freq: Vec<f32>,
    ana_lr_dphi: Vec<f32>,
    prev_phase: Vec<f32>,
    syn_mag_l: Vec<f32>,
    syn_mag_r: Vec<f32>,
    syn_freq: Vec<f32>,
    syn_lr_dphi: Vec<f32>,
    syn_phase: Vec<f32>,

    active_prev: bool,
}

impl StereoPitchShifter {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        // 2048 @ 48 kHz (42.7 ms window, 10.7 ms hop), 4096 @ 96 kHz (42.7 ms window, 10.7 ms hop)
        let n: usize = if sr > 56_000.0 { 4096 } else { 2048 };
        let hop = n / 4;
        let bins = n / 2 + 1;

        let mut window = vec![0.0_f32; n];
        for (i, w) in window.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (2.0 * PI * i as f32 / n as f32).cos());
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
            ana_mag_l: vec![0.0; bins],
            ana_mag_r: vec![0.0; bins],
            ana_freq: vec![0.0; bins],
            ana_lr_dphi: vec![0.0; bins],
            prev_phase: vec![0.0; bins],
            syn_mag_l: vec![0.0; bins],
            syn_mag_r: vec![0.0; bins],
            syn_freq: vec![0.0; bins],
            syn_lr_dphi: vec![0.0; bins],
            syn_phase: vec![0.0; bins],
            active_prev: false,
        }
    }

    #[inline]
    fn wrap_phase(mut x: f32) -> f32 {
        let two_pi = 2.0 * PI;
        x -= (x / two_pi).round() * two_pi;
        x
    }

    #[inline]
    pub fn process(&mut self, stereo: [f32; 2], pitch_semi: f32) -> [f32; 2] {
        if pitch_semi.abs() < 0.01 {
            if self.active_prev {
                self.prev_phase.fill(0.0);
                self.syn_phase.fill(0.0);
                self.out_buf_l.fill(0.0);
                self.out_buf_r.fill(0.0);
                self.active_prev = false;
            }
            return stereo;
        }
        self.active_prev = true;

        let ratio = 2.0_f32.powf(pitch_semi.clamp(-12.0, 12.0) / 12.0);
        let write_idx = self.n - self.hop + self.hop_pos;
        self.in_buf_l[write_idx] = if stereo[0].is_finite() { stereo[0] } else { 0.0 };
        self.in_buf_r[write_idx] = if stereo[1].is_finite() { stereo[1] } else { 0.0 };

        let out = [self.out_buf_l[self.hop_pos], self.out_buf_r[self.hop_pos]];

        self.hop_pos += 1;
        if self.hop_pos >= self.hop {
            self.process_frame(ratio);
            self.hop_pos = 0;
        }
        out
    }

    fn process_frame(&mut self, ratio: f32) {
        let n = self.n;
        let hop = self.hop;
        let bins = self.bins;

        // 1. Apply Hann analysis window
        for i in 0..n {
            let w = self.window[i];
            self.fft_l_re[i] = self.in_buf_l[i] * w;
            self.fft_l_im[i] = 0.0;
            self.fft_r_re[i] = self.in_buf_r[i] * w;
            self.fft_r_im[i] = 0.0;
        }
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

        // 3. Stereo-coherent Phase Vocoder analysis
        // Expected phase advance per hop for bin k: 2*pi*k*(hop/n) = k * (pi/2)
        let exp_step = 2.0 * PI * (hop as f32) / (n as f32);
        let inv_exp_step = 1.0 / exp_step;

        for k in 0..bins {
            let re_l = self.fft_l_re[k];
            let im_l = self.fft_l_im[k];
            let re_r = self.fft_r_re[k];
            let im_r = self.fft_r_im[k];

            let mag_l = (re_l * re_l + im_l * im_l).sqrt();
            let mag_r = (re_r * re_r + im_r * im_r).sqrt();
            let ph_l = im_l.atan2(re_l);
            let ph_r = im_r.atan2(re_r);

            // Track master phase on the stronger channel (or L when equal) for rock-solid stereo coherence
            let master_ph = if mag_l >= mag_r { ph_l } else { ph_r };
            let dphi = Self::wrap_phase(master_ph - self.prev_phase[k] - (k as f32) * exp_step);
            self.prev_phase[k] = master_ph;

            self.ana_mag_l[k] = mag_l;
            self.ana_mag_r[k] = mag_r;
            self.ana_freq[k] = (k as f32) + dphi * inv_exp_step;
            self.ana_lr_dphi[k] = Self::wrap_phase(ph_r - ph_l);
        }

        // 4. Pitch-scale bins cleanly
        self.syn_mag_l.fill(0.0);
        self.syn_mag_r.fill(0.0);
        self.syn_freq.fill(0.0);
        self.syn_lr_dphi.fill(0.0);

        for k in 0..bins {
            let dst = ((k as f32) * ratio).round() as usize;
            if dst < bins {
                let src_energy = self.ana_mag_l[k] + self.ana_mag_r[k];
                let dst_energy = self.syn_mag_l[dst] + self.syn_mag_r[dst];
                self.syn_mag_l[dst] += self.ana_mag_l[k];
                self.syn_mag_r[dst] += self.ana_mag_r[k];
                // Dominant contributing bin owns the synthesized frequency & L/R phase offset
                if src_energy >= dst_energy {
                    self.syn_freq[dst] = self.ana_freq[k] * ratio;
                    self.syn_lr_dphi[dst] = self.ana_lr_dphi[k];
                }
            }
        }

        // 5. Phase synthesis + conjugate symmetry reconstruction
        for k in 0..bins {
            let step_ph = self.syn_freq[k] * exp_step;
            let ph_l = Self::wrap_phase(self.syn_phase[k] + step_ph);
            self.syn_phase[k] = ph_l;
            let ph_r = ph_l + self.syn_lr_dphi[k];

            let (sin_l, cos_l) = ph_l.sin_cos();
            let (sin_r, cos_r) = ph_r.sin_cos();
            let re_l = self.syn_mag_l[k] * cos_l;
            let im_l = self.syn_mag_l[k] * sin_l;
            let re_r = self.syn_mag_r[k] * cos_r;
            let im_r = self.syn_mag_r[k] * sin_r;

            self.fft_l_re[k] = re_l;
            self.fft_l_im[k] = im_l;
            self.fft_r_re[k] = re_r;
            self.fft_r_im[k] = im_r;
            if k > 0 && k < n / 2 {
                let mirror = n - k;
                self.fft_l_re[mirror] = re_l;
                self.fft_l_im[mirror] = -im_l;
                self.fft_r_re[mirror] = re_r;
                self.fft_r_im[mirror] = -im_r;
            }
        }

        // 6. Inverse FFT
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

        // 7. 75%-overlap Hann synthesis OLA (sum of w^2 across 4 overlapping hops = 1.5 exactly)
        self.out_buf_l.copy_within(hop..n, 0);
        self.out_buf_r.copy_within(hop..n, 0);
        self.out_buf_l[(n - hop)..n].fill(0.0);
        self.out_buf_r[(n - hop)..n].fill(0.0);

        let ola_norm = 1.0 / 1.5_f32;
        for i in 0..n {
            let w = self.window[i] * ola_norm;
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
    fn full_band_ducker_lowers_music_when_mic_speaks() {
        let mut ducker = AppSidechainDucker::new(48_000.0);
        let mut out = [0.0; 2];
        for _ in 0..4_000 {
            out = ducker.process(
                [0.6, 0.3],
                [0.25, 0.25], // ~ -12 dBFS voice
                true,
                DuckingMode::FullBand,
                true,
                -30.0,
                12.0,
                250.0,
                1000.0,
            );
        }
        // -12 dB attenuation -> ~0.25x amplitude
        assert!(out[0] < 0.20, "expected full-band ducking, got {out:?}");
        assert!((out[0] / out[1] - 2.0).abs() < 1e-3);
    }

    #[test]
    fn unlinked_ducker_ducks_only_active_mic_side() {
        let mut ducker = AppSidechainDucker::new(48_000.0);
        let mut out = [0.0; 2];
        for _ in 0..4_000 {
            out = ducker.process(
                [0.6, 0.6],
                [0.3, 0.0], // Voice strictly on Left
                true,
                DuckingMode::FullBand,
                false,
                -30.0,
                12.0,
                250.0,
                1000.0,
            );
        }
        assert!(out[0] < 0.20, "expected Left channel ducked, got {out:?}");
        assert!((out[1] - 0.6).abs() < 1e-4, "expected Right untouched, got {out:?}");
    }

    #[test]
    fn freq_band_ducker_carves_target_band_while_preserving_sub_bass() {
        let sr = 48_000.0;
        let mut ducker = AppSidechainDucker::new(sr);

        // 1. Feed 1 kHz tone (inside ducking band) with loud mic
        let mut mid_peak = 0.0_f32;
        for i in 0..5_000 {
            let sig = (2.0 * PI * 1000.0 * i as f32 / sr).sin() * 0.5;
            let y = ducker.process(
                [sig, sig],
                [0.3, 0.3],
                true,
                DuckingMode::FreqBand,
                true,
                -30.0,
                14.0,
                250.0,
                1000.0,
            );
            if i > 3_500 {
                mid_peak = mid_peak.max(y[0].abs());
            }
        }
        assert!(
            mid_peak < 0.20,
            "expected 1 kHz band to be carved, got {mid_peak}"
        );

        // 2. Feed 60 Hz sub-bass (far below 1 kHz band) with same loud mic
        let mut bass_peak = 0.0_f32;
        for i in 0..5_000 {
            let sig = (2.0 * PI * 60.0 * i as f32 / sr).sin() * 0.5;
            let y = ducker.process(
                [sig, sig],
                [0.3, 0.3],
                true,
                DuckingMode::FreqBand,
                true,
                -30.0,
                14.0,
                250.0,
                1000.0,
            );
            if i > 3_500 {
                bass_peak = bass_peak.max(y[0].abs());
            }
        }
        assert!(
            bass_peak > 0.42,
            "expected 60 Hz sub-bass preserved, got {bass_peak}"
        );
    }

    #[test]
    fn app_pitch_shifter_bypasses_at_zero_and_preserves_stereo_when_shifted() {
        let sr = 48_000.0;
        let mut ps = StereoPitchShifter::new(sr);
        let dry = ps.process([0.4, -0.2], 0.0);
        assert!((dry[0] - 0.4).abs() < 1e-6 && (dry[1] + 0.2).abs() < 1e-6);

        let mut sq_l = 0.0_f32;
        let mut sq_r = 0.0_f32;
        for i in 0..8_000 {
            let s = (2.0 * PI * 330.0 * i as f32 / sr).sin() * 0.4;
            let y = ps.process([s, s * 0.5], 3.0);
            assert!(y[0].is_finite() && y[1].is_finite());
            if i >= 2_500 {
                sq_l += y[0] * y[0];
                sq_r += y[1] * y[1];
            }
        }
        let rms_l = (sq_l / 5_500.0).sqrt();
        let rms_r = (sq_r / 5_500.0).sqrt();
        assert!(rms_l > 0.15);
        assert!((rms_l / rms_r - 2.0).abs() < 0.05);
    }
}
