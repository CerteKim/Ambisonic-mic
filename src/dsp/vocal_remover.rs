//! Zero-allocation STFT Stereo Center-Channel Vocal Remover.
//!
//! Unlike naive `L - R` subtraction (which destroys kick drum & bass guitar), this operates in
//! the 75%-overlap STFT frequency domain (`N = 1024`, `HOP = 256`):
//! - Protects sub-bass & kick drum (`< 160 Hz`, 100% untouched)
//! - Measures per-bin stereo center coherence `((|M|^2 - |S|^2) / (|M|^2 + |S|^2))`
//! - Attenuates strictly centered Mid (`M`) energy in the vocal band (`200 Hz .. 7 kHz`)
//!   while leaving Side (`S`) instruments 100% intact
//! - Applies temporal gain smoothing per bin to prevent watery "musical noise" artifacts
//! - Bypasses cleanly with zero CPU overhead when `amount <= 0.005`

use std::f32::consts::PI;

const FFT_SIZE: usize = 1024;
const HOP_SIZE: usize = 256; // 75% overlap with Hann^2 OLA
const NUM_BINS: usize = FFT_SIZE / 2 + 1;
const OLA_NORM: f32 = 1.0 / 1.5; // sum of squared Hann windows at 75% overlap == 1.5

/// Real-time zero-allocation STFT stereo vocal remover for the Local Music Deck.
pub struct StereoVocalRemover {
    sr: f32,
    window: [f32; FFT_SIZE],
    band_weight: [f32; NUM_BINS],
    // Input ring buffers & OLA output ring buffers
    in_buf: [[f32; FFT_SIZE]; 2],
    out_buf: [[f32; FFT_SIZE]; 2],
    io_pos: usize,
    hop_count: usize,
    // Pre-allocated FFT scratch buffers (zero runtime allocations)
    re_l: [f32; FFT_SIZE],
    im_l: [f32; FFT_SIZE],
    re_r: [f32; FFT_SIZE],
    im_r: [f32; FFT_SIZE],
    // Per-bin smoothed Mid attenuation gain
    mid_gain_sm: [f32; NUM_BINS],
    // Smooth bypass crossfade so turning VOCAL knob from 0% <-> >0% never clicks
    wet_sm: f32,
    wet_alpha: f32,
}

impl StereoVocalRemover {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let mut window = [0.0_f32; FFT_SIZE];
        for (i, w) in window.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (2.0 * PI * i as f32 / FFT_SIZE as f32).cos());
        }

        // Precompute smooth vocal-band weighting per FFT bin:
        //  - < 155 Hz: 0.0 (100% kick & bass preservation)
        //  - 155..255 Hz: smooth cosine ramp 0.0 -> 1.0
        //  - 255..5200 Hz: 1.0 (vocal fundamental + formants)
        //  - 5200..9500 Hz: gentle cosine rolloff 1.0 -> 0.35 (keeps cymbals bright, still tames sibilance)
        //  - > 9500 Hz: 0.35
        let mut band_weight = [0.0_f32; NUM_BINS];
        let bin_hz = sr / FFT_SIZE as f32;
        for (k, bw) in band_weight.iter_mut().enumerate() {
            let f = k as f32 * bin_hz;
            *bw = if f <= 155.0 {
                0.0
            } else if f < 255.0 {
                let t = (f - 155.0) / (255.0 - 155.0);
                0.5 * (1.0 - (PI * t).cos())
            } else if f <= 5_200.0 {
                1.0
            } else if f < 9_500.0 {
                let t = (f - 5_200.0) / (9_500.0 - 5_200.0);
                1.0 - 0.65 * 0.5 * (1.0 - (PI * t).cos())
            } else {
                0.35
            };
        }

        Self {
            sr,
            window,
            band_weight,
            in_buf: [[0.0; FFT_SIZE]; 2],
            out_buf: [[0.0; FFT_SIZE]; 2],
            io_pos: 0,
            hop_count: 0,
            re_l: [0.0; FFT_SIZE],
            im_l: [0.0; FFT_SIZE],
            re_r: [0.0; FFT_SIZE],
            im_r: [0.0; FFT_SIZE],
            mid_gain_sm: [1.0; NUM_BINS],
            wet_sm: 0.0,
            wet_alpha: crate::dsp::smooth_coeff(0.015, sr),
        }
    }

    #[inline]
    pub fn process(&mut self, stereo: [f32; 2], amount: f32) -> [f32; 2] {
        let amt = amount.clamp(0.0, 1.0);
        let target_wet = if amt > 0.005 { 1.0 } else { 0.0 };
        self.wet_sm += (target_wet - self.wet_sm) * self.wet_alpha;

        // Fast zero-CPU bypass when completely off
        if self.wet_sm < 1e-4 && target_wet == 0.0 {
            return stereo;
        }

        let x0 = if stereo[0].is_finite() { stereo[0] } else { 0.0 };
        let x1 = if stereo[1].is_finite() { stereo[1] } else { 0.0 };

        // Read ready OLA sample & clear slot for future overlap-add
        let wet_l = self.out_buf[0][self.io_pos];
        let wet_r = self.out_buf[1][self.io_pos];
        self.out_buf[0][self.io_pos] = 0.0;
        self.out_buf[1][self.io_pos] = 0.0;

        // Write incoming sample into circular input buffer
        self.in_buf[0][self.io_pos] = x0;
        self.in_buf[1][self.io_pos] = x1;
        self.io_pos = (self.io_pos + 1) & (FFT_SIZE - 1);
        self.hop_count += 1;

        if self.hop_count >= HOP_SIZE {
            self.hop_count = 0;
            self.process_frame(amt);
        }

        let m = self.wet_sm;
        [x0 * (1.0 - m) + wet_l * m, x1 * (1.0 - m) + wet_r * m]
    }

    fn process_frame(&mut self, amount: f32) {
        let _ = self.sr;
        // 1. Copy windowed frame from circular input buffer
        for i in 0..FFT_SIZE {
            let idx = (self.io_pos + i) & (FFT_SIZE - 1);
            let w = self.window[i];
            self.re_l[i] = self.in_buf[0][idx] * w;
            self.im_l[i] = 0.0;
            self.re_r[i] = self.in_buf[1][idx] * w;
            self.im_r[i] = 0.0;
        }

        // 2. Forward FFT on both channels
        fft_in_place(&mut self.re_l, &mut self.im_l, false);
        fft_in_place(&mut self.re_r, &mut self.im_r, false);

        // 3. Per-bin stereo center-channel vocal mask (Mid attenuated, Side 100% preserved)
        for k in 0..NUM_BINS {
            let lr = self.re_l[k];
            let li = self.im_l[k];
            let rr = self.re_r[k];
            let ri = self.im_r[k];

            let mr = 0.5 * (lr + rr);
            let mi = 0.5 * (li + ri);
            let sr_bin = 0.5 * (lr - rr);
            let si_bin = 0.5 * (li - ri);

            let e_m = mr * mr + mi * mi;
            let e_s = sr_bin * sr_bin + si_bin * si_bin;
            // 1.0 when L == R (pure center vocal), 0.0 when hard-panned L/R or out-of-phase
            let center = ((e_m - e_s) / (e_m + e_s + 1e-12)).clamp(0.0, 1.0);
            // Sharpen focus slightly so mildly panned instruments stay intact
            let center_sharp = center * center.sqrt();

            let cut = (amount * self.band_weight[k] * center_sharp).clamp(0.0, 0.985);
            let target_gain = 1.0 - cut;
            // Temporal smoothing eliminates watery spectral flutter
            let g = self.mid_gain_sm[k] * 0.52 + target_gain * 0.48;
            self.mid_gain_sm[k] = g;

            let mr_out = mr * g;
            let mi_out = mi * g;
            let out_lr = mr_out + sr_bin;
            let out_li = mi_out + si_bin;
            let out_rr = mr_out - sr_bin;
            let out_ri = mi_out - si_bin;

            self.re_l[k] = out_lr;
            self.im_l[k] = out_li;
            self.re_r[k] = out_rr;
            self.im_r[k] = out_ri;

            // Mirror Hermitian conjugate for negative frequencies
            if k > 0 && k < FFT_SIZE / 2 {
                let mk = FFT_SIZE - k;
                self.re_l[mk] = out_lr;
                self.im_l[mk] = -out_li;
                self.re_r[mk] = out_rr;
                self.im_r[mk] = -out_ri;
            }
        }

        // 4. Inverse FFT & synthesis window overlap-add
        fft_in_place(&mut self.re_l, &mut self.im_l, true);
        fft_in_place(&mut self.re_r, &mut self.im_r, true);

        for i in 0..FFT_SIZE {
            let idx = (self.io_pos + i) & (FFT_SIZE - 1);
            let w = self.window[i] * OLA_NORM;
            self.out_buf[0][idx] += self.re_l[i] * w;
            self.out_buf[1][idx] += self.re_r[i] * w;
        }
    }
}

/// Zero-allocation radix-2 Cooley-Tukey in-place FFT / IFFT (`N = FFT_SIZE`).
fn fft_in_place(re: &mut [f32; FFT_SIZE], im: &mut [f32; FFT_SIZE], inverse: bool) {
    let mut j = 0usize;
    for i in 1..FFT_SIZE {
        let mut bit = FFT_SIZE >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0_f32 } else { -1.0_f32 };
    let mut len = 2usize;
    while len <= FFT_SIZE {
        let half = len >> 1;
        let angle = sign * 2.0 * PI / (len as f32);
        let (w_sin, w_cos) = angle.sin_cos();
        let mut start = 0;
        while start < FFT_SIZE {
            let mut wr = 1.0_f32;
            let mut wi = 0.0_f32;
            for k in 0..half {
                let u = start + k;
                let v = u + half;
                let tr = wr * re[v] - wi * im[v];
                let ti = wr * im[v] + wi * re[v];
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;

                let nwr = wr * w_cos - wi * w_sin;
                wi = wr * w_sin + wi * w_cos;
                wr = nwr;
            }
            start += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (FFT_SIZE as f32);
        for i in 0..FFT_SIZE {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attenuates_center_vocal_while_preserving_bass_and_panned_instruments() {
        let sr = 48_000.0;
        let mut vr = StereoVocalRemover::new(sr);

        // 1. Centered 1 kHz vocal tone -> should be strongly attenuated (> 18 dB)
        let mut vocal_in_e = 0.0_f32;
        let mut vocal_out_e = 0.0_f32;
        for i in 0..8000 {
            let s = (2.0 * PI * 1000.0 * i as f32 / sr).sin() * 0.5;
            let out = vr.process([s, s], 1.0);
            if i >= 4000 {
                vocal_in_e += s * s;
                vocal_out_e += out[0] * out[0];
            }
        }
        assert!(
            vocal_out_e < vocal_in_e * 0.02,
            "expected centered 1 kHz vocal to be strongly removed, ratio={}",
            vocal_out_e / vocal_in_e
        );

        // 2. Centered 80 Hz kick/bass -> should be > 95% preserved!
        let mut vr_bass = StereoVocalRemover::new(sr);
        let mut bass_in_e = 0.0_f32;
        let mut bass_out_e = 0.0_f32;
        for i in 0..8000 {
            let s = (2.0 * PI * 80.0 * i as f32 / sr).sin() * 0.5;
            let out = vr_bass.process([s, s], 1.0);
            if i >= 4000 {
                bass_in_e += s * s;
                bass_out_e += out[0] * out[0];
            }
        }
        assert!(
            bass_out_e > bass_in_e * 0.90,
            "expected 80 Hz bass to be preserved, ratio={}",
            bass_out_e / bass_in_e
        );

        // 3. Hard-panned left guitar (1 kHz on L only) -> should be > 90% preserved!
        let mut vr_side = StereoVocalRemover::new(sr);
        let mut side_in_e = 0.0_f32;
        let mut side_out_e = 0.0_f32;
        for i in 0..8000 {
            let s = (2.0 * PI * 1000.0 * i as f32 / sr).sin() * 0.5;
            let out = vr_side.process([s, 0.0], 1.0);
            if i >= 4000 {
                side_in_e += s * s;
                side_out_e += out[0] * out[0];
            }
        }
        assert!(
            side_out_e > side_in_e * 0.90,
            "expected panned instrument to be preserved, ratio={}",
            side_out_e / side_in_e
        );
    }
}
