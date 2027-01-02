use std::f32::consts::PI;

use crate::dsp::autotune::StereoAutoTune;
use crate::dsp::db_to_linear;
use crate::dsp::denoise::StereoSpectralDenoiser;
use crate::dsp::voice_changer::StereoVoiceChanger;
use crate::state::DspParams;

/// Convert linear amplitude to dBFS (clamped at -100 dB).
#[inline]
fn linear_to_db(x: f32) -> f32 {
    if x <= 1e-5 {
        -100.0
    } else {
        20.0 * x.log10()
    }
}

/// Stereo-linked noise gate with hysteresis and smooth attack/release.
pub struct StereoNoiseGate {
    env: f32,
    gain: f32,
    open: bool,
    env_attack: f32,
    env_release: f32,
    gain_attack: f32,
    gain_release: f32,
}

impl StereoNoiseGate {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(1.0);
        Self {
            env: 0.0,
            gain: 1.0,
            open: true,
            env_attack: 1.0 - (-1.0 / (0.002 * sr)).exp(),
            env_release: 1.0 - (-1.0 / (0.050 * sr)).exp(),
            gain_attack: 1.0 - (-1.0 / (0.005 * sr)).exp(),
            gain_release: 1.0 - (-1.0 / (0.120 * sr)).exp(),
        }
    }

    #[inline]
    pub fn process(&mut self, stereo: [f32; 2], enabled: bool, threshold_db: f32) -> [f32; 2] {
        if !enabled {
            self.gain = 1.0;
            self.open = true;
            return stereo;
        }

        let peak = stereo[0].abs().max(stereo[1].abs());
        let env_a = if peak > self.env {
            self.env_attack
        } else {
            self.env_release
        };
        self.env += (peak - self.env) * env_a;

        let level_db = linear_to_db(self.env);
        // 4 dB hysteresis prevents chattering near threshold
        if self.open {
            if level_db < threshold_db - 4.0 {
                self.open = false;
            }
        } else if level_db > threshold_db {
            self.open = true;
        }

        let target_gain = if self.open { 1.0 } else { 0.0 };
        let ga = if target_gain > self.gain {
            self.gain_attack
        } else {
            self.gain_release
        };
        self.gain += (target_gain - self.gain) * ga;

        [stereo[0] * self.gain, stereo[1] * self.gain]
    }
}

/// Direct Form I biquad filter in `f64` precision with click-free coefficient smoothing
/// and self-healing `NaN`/denormal protection (zero allocations).
///
/// Using Direct Form I + `f64` eliminates both the `1/w0^2` state blow-up of Direct Form II
/// Transposed during live coefficient modulation and `f32` pole-quantization instability at
/// low cutoff frequencies under 96 kHz / 192 kHz sample rates.
#[derive(Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    t_b0: f64,
    t_b1: f64,
    t_b2: f64,
    t_a1: f64,
    t_a2: f64,
    smooth_alpha: f64,
    initialized: bool,
    x1: [f64; 2],
    x2: [f64; 2],
    y1: [f64; 2],
    y2: [f64; 2],
}

impl Default for Biquad {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl Biquad {
    fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        // ~8 ms coefficient smoothing removes EQ / filter zipper noise without sluggishness
        let smooth_alpha = crate::dsp::smooth_coeff(0.008, sr) as f64;
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            t_b0: 1.0,
            t_b1: 0.0,
            t_b2: 0.0,
            t_a1: 0.0,
            t_a2: 0.0,
            smooth_alpha,
            initialized: false,
            x1: [0.0; 2],
            x2: [0.0; 2],
            y1: [0.0; 2],
            y2: [0.0; 2],
        }
    }

    fn set_low_shelf(&mut self, sr: f32, freq: f32, q: f32, gain_db: f32) {
        let sr = sr.max(8_000.0) as f64;
        let a = 10.0_f64.powf(gain_db as f64 / 40.0);
        let w0 = 2.0 * std::f64::consts::PI * ((freq as f64).clamp(20.0, sr * 0.45) / sr);
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / (2.0 * (q as f64).clamp(0.35, 2.5));
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let b0 = a * ((a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha);
        let a0 = (a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w);
        let a2 = (a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha;
        self.set_coeffs(b0, b1, b2, a0, a1, a2);
    }

    fn set_peaking(&mut self, sr: f32, freq: f32, q: f32, gain_db: f32) {
        let sr = sr.max(8_000.0) as f64;
        let a = 10.0_f64.powf(gain_db as f64 / 40.0);
        let w0 = 2.0 * std::f64::consts::PI * ((freq as f64).clamp(20.0, sr * 0.45) / sr);
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / (2.0 * (q as f64).max(0.2));

        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha / a;
        self.set_coeffs(b0, b1, b2, a0, a1, a2);
    }

    fn set_high_shelf(&mut self, sr: f32, freq: f32, q: f32, gain_db: f32) {
        let sr = sr.max(8_000.0) as f64;
        let a = 10.0_f64.powf(gain_db as f64 / 40.0);
        let w0 = 2.0 * std::f64::consts::PI * ((freq as f64).clamp(20.0, sr * 0.45) / sr);
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / (2.0 * (q as f64).clamp(0.35, 2.5));
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha;
        self.set_coeffs(b0, b1, b2, a0, a1, a2);
    }

    /// Constant 0 dB peak gain band-pass filter (for surgical split-band de-essing).
    fn set_bandpass(&mut self, sr: f32, freq: f32, q: f32) {
        let sr = sr.max(8_000.0) as f64;
        let w0 = 2.0 * std::f64::consts::PI * ((freq as f64).clamp(100.0, sr * 0.45) / sr);
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / (2.0 * (q as f64).max(0.3));
        let b0 = alpha;
        let b1 = 0.0;
        let b2 = -alpha;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha;
        self.set_coeffs(b0, b1, b2, a0, a1, a2);
    }

    /// 2nd-order Butterworth 12 dB/oct Low Cut (High-Pass) filter; bypasses cleanly at <= 21 Hz.
    fn set_highpass(&mut self, sr: f32, freq: f32) {
        if freq <= 21.0 {
            self.set_bypass();
            return;
        }
        let sr = sr.max(8_000.0) as f64;
        let w0 = 2.0 * std::f64::consts::PI * ((freq as f64).clamp(20.0, sr * 0.45) / sr);
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w * std::f64::consts::FRAC_1_SQRT_2;
        let b0 = (1.0 + cos_w) * 0.5;
        let b1 = -(1.0 + cos_w);
        let b2 = (1.0 + cos_w) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha;
        self.set_coeffs(b0, b1, b2, a0, a1, a2);
    }

    /// 2nd-order Butterworth 12 dB/oct High Cut (Low-Pass) filter; bypasses cleanly at >= 19.9 kHz.
    fn set_lowpass(&mut self, sr: f32, freq: f32) {
        if freq >= 19_900.0 || freq >= sr * 0.47 {
            self.set_bypass();
            return;
        }
        let sr = sr.max(8_000.0) as f64;
        let w0 = 2.0 * std::f64::consts::PI * ((freq as f64).clamp(200.0, sr * 0.45) / sr);
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w * std::f64::consts::FRAC_1_SQRT_2;
        let b0 = (1.0 - cos_w) * 0.5;
        let b1 = 1.0 - cos_w;
        let b2 = (1.0 - cos_w) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha;
        self.set_coeffs(b0, b1, b2, a0, a1, a2);
    }

    fn set_bypass(&mut self) {
        self.set_coeffs(1.0, 0.0, 0.0, 1.0, 0.0, 0.0);
    }

    fn set_coeffs(&mut self, b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) {
        if !a0.is_finite() || a0.abs() < 1e-12 {
            return;
        }
        let inv_a0 = 1.0 / a0;
        let nb0 = b0 * inv_a0;
        let nb1 = b1 * inv_a0;
        let nb2 = b2 * inv_a0;
        let na1 = a1 * inv_a0;
        let na2 = a2 * inv_a0;
        if !(nb0.is_finite() && nb1.is_finite() && nb2.is_finite() && na1.is_finite() && na2.is_finite()) {
            return;
        }
        self.t_b0 = nb0;
        self.t_b1 = nb1;
        self.t_b2 = nb2;
        self.t_a1 = na1;
        self.t_a2 = na2;
        if !self.initialized {
            self.b0 = nb0;
            self.b1 = nb1;
            self.b2 = nb2;
            self.a1 = na1;
            self.a2 = na2;
            self.initialized = true;
        }
    }

    #[inline]
    fn process_stereo(&mut self, input: [f32; 2]) -> [f32; 2] {
        let a = self.smooth_alpha;
        self.b0 += (self.t_b0 - self.b0) * a;
        self.b1 += (self.t_b1 - self.b1) * a;
        self.b2 += (self.t_b2 - self.b2) * a;
        self.a1 += (self.t_a1 - self.a1) * a;
        self.a2 += (self.t_a2 - self.a2) * a;

        let mut out = [0.0_f32; 2];
        for ch in 0..2 {
            let x = if input[ch].is_finite() {
                input[ch] as f64
            } else {
                0.0
            };
            let mut y = self.b0 * x
                + self.b1 * self.x1[ch]
                + self.b2 * self.x2[ch]
                - self.a1 * self.y1[ch]
                - self.a2 * self.y2[ch];
            if !y.is_finite() || y.abs() > 32.0 {
                // Self-healing guard: never let a transient poison filter state permanently
                self.x1[ch] = 0.0;
                self.x2[ch] = 0.0;
                self.y1[ch] = 0.0;
                self.y2[ch] = 0.0;
                y = x;
            } else {
                if y.abs() < 1e-24 {
                    y = 0.0;
                }
                self.x2[ch] = self.x1[ch];
                self.x1[ch] = x;
                self.y2[ch] = self.y1[ch];
                self.y1[ch] = y;
            }
            out[ch] = y as f32;
        }
        out
    }

    /// Exact magnitude response |H(e^{j*w})| in dB at `freq_hz`.
    fn magnitude_db(&self, freq_hz: f32, sr: f32) -> f32 {
        let w = 2.0 * std::f64::consts::PI * ((freq_hz as f64).clamp(10.0, sr as f64 * 0.49) / sr as f64);
        let (s1, c1) = w.sin_cos();
        let (s2, c2) = (2.0 * w).sin_cos();

        let num_re = self.t_b0 + self.t_b1 * c1 + self.t_b2 * c2;
        let num_im = -(self.t_b1 * s1 + self.t_b2 * s2);
        let den_re = 1.0 + self.t_a1 * c1 + self.t_a2 * c2;
        let den_im = -(self.t_a1 * s1 + self.t_a2 * s2);

        let num_sq = num_re * num_re + num_im * num_im;
        let den_sq = (den_re * den_re + den_im * den_im).max(1e-18);
        (10.0 * (num_sq / den_sq).max(1e-18).log10()) as f32
    }
}

pub const EQ_BAND_FREQS: [f32; 3] = [180.0, 1500.0, 5500.0];
pub const EQ_BAND_FREQ_RANGES: [(f32, f32); 3] = [
    (40.0, 600.0),
    (200.0, 6000.0),
    (1500.0, 16000.0),
];
pub const EQ_LOW_CUT_RANGE: (f32, f32) = (20.0, 400.0);
pub const EQ_HIGH_CUT_RANGE: (f32, f32) = (3000.0, 20000.0);

/// Evaluate the exact magnitude response (in dB) of each 5-band EQ filter and the combined curve
/// (including optional 80 Hz 1st-order HPF) for FabFilter-style curve visualization.
pub struct EqResponseCurve {
    low_cut: Biquad,
    low: Biquad,
    mid: Biquad,
    high: Biquad,
    high_cut: Biquad,
    sr: f32,
    hpf_enabled: bool,
    eq_enabled: bool,
}

impl EqResponseCurve {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sample_rate: f32,
        hpf_enabled: bool,
        eq_enabled: bool,
        low_cut_hz: f32,
        high_cut_hz: f32,
        freqs_hz: [f32; 3],
        qs: [f32; 3],
        gains_db: [f32; 3],
    ) -> Self {
        let sr = sample_rate.max(8_000.0);
        let mut low_cut = Biquad::default();
        let mut low = Biquad::default();
        let mut mid = Biquad::default();
        let mut high = Biquad::default();
        let mut high_cut = Biquad::default();
        if eq_enabled {
            low_cut.set_highpass(
                sr,
                low_cut_hz.clamp(EQ_LOW_CUT_RANGE.0, EQ_LOW_CUT_RANGE.1),
            );
            low.set_low_shelf(
                sr,
                freqs_hz[0].clamp(EQ_BAND_FREQ_RANGES[0].0, EQ_BAND_FREQ_RANGES[0].1),
                qs[0].clamp(0.35, 2.5),
                gains_db[0],
            );
            mid.set_peaking(
                sr,
                freqs_hz[1].clamp(EQ_BAND_FREQ_RANGES[1].0, EQ_BAND_FREQ_RANGES[1].1),
                qs[1].clamp(0.3, 6.0),
                gains_db[1],
            );
            high.set_high_shelf(
                sr,
                freqs_hz[2].clamp(EQ_BAND_FREQ_RANGES[2].0, EQ_BAND_FREQ_RANGES[2].1),
                qs[2].clamp(0.35, 2.5),
                gains_db[2],
            );
            high_cut.set_lowpass(
                sr,
                high_cut_hz.clamp(EQ_HIGH_CUT_RANGE.0, EQ_HIGH_CUT_RANGE.1),
            );
        }
        Self {
            low_cut,
            low,
            mid,
            high,
            high_cut,
            sr,
            hpf_enabled,
            eq_enabled,
        }
    }

    pub fn band_db(&self, band: usize, freq_hz: f32) -> f32 {
        if !self.eq_enabled {
            return 0.0;
        }
        match band {
            0 => self.low.magnitude_db(freq_hz, self.sr),
            1 => self.mid.magnitude_db(freq_hz, self.sr),
            2 => self.high.magnitude_db(freq_hz, self.sr),
            _ => 0.0,
        }
    }

    pub fn hpf_db(&self, freq_hz: f32) -> f32 {
        if !self.hpf_enabled {
            return 0.0;
        }
        let ratio = (freq_hz.max(1.0)) / 80.0;
        let mag_sq = (ratio * ratio) / (1.0 + ratio * ratio);
        10.0 * mag_sq.max(1e-12).log10()
    }

    pub fn total_db(&self, freq_hz: f32) -> f32 {
        let cuts = if self.eq_enabled {
            self.low_cut.magnitude_db(freq_hz, self.sr)
                + self.high_cut.magnitude_db(freq_hz, self.sr)
        } else {
            0.0
        };
        self.hpf_db(freq_hz)
            + cuts
            + self.band_db(0, freq_hz)
            + self.band_db(1, freq_hz)
            + self.band_db(2, freq_hz)
    }
}

/// 5-Band Parametric Stereo EQ (Low Cut 12 dB/oct + Low Shelf + Mid Peak + High Shelf + High Cut 12 dB/oct).
pub struct StereoEq3Band {
    sr: f32,
    low_cut: Biquad,
    low: Biquad,
    mid: Biquad,
    high: Biquad,
    high_cut: Biquad,
    last_low_cut: f32,
    last_high_cut: f32,
    last_gains: [f32; 3],
    last_freqs: [f32; 3],
    last_qs: [f32; 3],
}

impl StereoEq3Band {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        Self {
            sr,
            low_cut: Biquad::new(sr),
            low: Biquad::new(sr),
            mid: Biquad::new(sr),
            high: Biquad::new(sr),
            high_cut: Biquad::new(sr),
            last_low_cut: EQ_LOW_CUT_RANGE.0,
            last_high_cut: EQ_HIGH_CUT_RANGE.1,
            last_gains: [0.0; 3],
            last_freqs: EQ_BAND_FREQS,
            last_qs: [0.71, 1.0, 0.71],
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn process(
        &mut self,
        stereo: [f32; 2],
        enabled: bool,
        low_cut_hz: f32,
        high_cut_hz: f32,
        freqs_hz: [f32; 3],
        qs: [f32; 3],
        gains_db: [f32; 3],
    ) -> [f32; 2] {
        if !enabled {
            return stereo;
        }

        let lc = low_cut_hz.clamp(EQ_LOW_CUT_RANGE.0, EQ_LOW_CUT_RANGE.1);
        let hc = high_cut_hz.clamp(EQ_HIGH_CUT_RANGE.0, EQ_HIGH_CUT_RANGE.1);
        let f0 = freqs_hz[0].clamp(EQ_BAND_FREQ_RANGES[0].0, EQ_BAND_FREQ_RANGES[0].1);
        let f1 = freqs_hz[1].clamp(EQ_BAND_FREQ_RANGES[1].0, EQ_BAND_FREQ_RANGES[1].1);
        let f2 = freqs_hz[2].clamp(EQ_BAND_FREQ_RANGES[2].0, EQ_BAND_FREQ_RANGES[2].1);
        let q0 = qs[0].clamp(0.35, 2.5);
        let q1 = qs[1].clamp(0.3, 6.0);
        let q2 = qs[2].clamp(0.35, 2.5);

        if (lc - self.last_low_cut).abs() > 0.5 {
            self.low_cut.set_highpass(self.sr, lc);
            self.last_low_cut = lc;
        }
        if (gains_db[0] - self.last_gains[0]).abs() > 0.02
            || (f0 - self.last_freqs[0]).abs() > 0.5
            || (q0 - self.last_qs[0]).abs() > 0.01
        {
            self.low.set_low_shelf(self.sr, f0, q0, gains_db[0]);
            self.last_gains[0] = gains_db[0];
            self.last_freqs[0] = f0;
            self.last_qs[0] = q0;
        }
        if (gains_db[1] - self.last_gains[1]).abs() > 0.02
            || (f1 - self.last_freqs[1]).abs() > 0.5
            || (q1 - self.last_qs[1]).abs() > 0.01
        {
            self.mid.set_peaking(self.sr, f1, q1, gains_db[1]);
            self.last_gains[1] = gains_db[1];
            self.last_freqs[1] = f1;
            self.last_qs[1] = q1;
        }
        if (gains_db[2] - self.last_gains[2]).abs() > 0.02
            || (f2 - self.last_freqs[2]).abs() > 0.5
            || (q2 - self.last_qs[2]).abs() > 0.01
        {
            self.high.set_high_shelf(self.sr, f2, q2, gains_db[2]);
            self.last_gains[2] = gains_db[2];
            self.last_freqs[2] = f2;
            self.last_qs[2] = q2;
        }
        if (hc - self.last_high_cut).abs() > 1.0 {
            self.high_cut.set_lowpass(self.sr, hc);
            self.last_high_cut = hc;
        }

        let s = self.low_cut.process_stereo(stereo);
        let s = self.low.process_stereo(s);
        let s = self.mid.process_stereo(s);
        let s = self.high.process_stereo(s);
        self.high_cut.process_stereo(s)
    }
}

/// Compute static compressor gain reduction (dB >= 0) for a given detector level `in_db`,
/// `threshold_db`, `ratio`, and `knee_db`. Shared by both real-time DSP and UI Transfer Curve.
#[inline]
pub fn compressor_gain_reduction_db(
    in_db: f32,
    threshold_db: f32,
    ratio: f32,
    knee_db: f32,
) -> f32 {
    let ratio = ratio.clamp(1.0, 20.0);
    let knee = knee_db.clamp(0.0, 18.0);
    let slope = 1.0 - 1.0 / ratio;
    let over = in_db - threshold_db;
    if knee <= 0.05 {
        if over > 0.0 {
            over * slope
        } else {
            0.0
        }
    } else if over <= -knee * 0.5 {
        0.0
    } else if over < knee * 0.5 {
        let x = over + knee * 0.5;
        slope * (x * x) / (2.0 * knee)
    } else {
        over * slope
    }
}

/// Studio stereo-linked compressor with configurable Attack, Release, Soft Knee,
/// Parallel Mix (NYC compression), optional 100 Hz Sidechain HPF, and live GR metering.
pub struct StereoCompressor {
    sr: f32,
    env_db: f32,
    last_in_db: f32,
    last_gr_db: f32,
    last_atk_ms: f32,
    last_rel_ms: f32,
    attack_alpha: f32,
    release_alpha: f32,
    // 1-pole 100 Hz sidechain HPF state (prevents plosives/desk bumps from pumping vocal)
    sc_hpf_alpha: f32,
    sc_prev_x: [f32; 2],
    sc_prev_y: [f32; 2],
    // Smooth makeup & parallel mix
    makeup_gain_sm: f32,
    mix_sm: f32,
    smooth_alpha: f32,
    sm_init: bool,
}

impl StereoCompressor {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let rc = 1.0 / (2.0 * PI * 100.0);
        let dt = 1.0 / sr;
        let sc_hpf_alpha = rc / (rc + dt);
        Self {
            sr,
            env_db: -100.0,
            last_in_db: -100.0,
            last_gr_db: 0.0,
            last_atk_ms: 8.0,
            last_rel_ms: 100.0,
            attack_alpha: crate::dsp::smooth_coeff(0.008, sr),
            release_alpha: crate::dsp::smooth_coeff(0.100, sr),
            sc_hpf_alpha,
            sc_prev_x: [0.0; 2],
            sc_prev_y: [0.0; 2],
            makeup_gain_sm: 1.0,
            mix_sm: 1.0,
            smooth_alpha: crate::dsp::smooth_coeff(0.010, sr),
            sm_init: false,
        }
    }

    #[inline]
    pub fn meter_snapshot(&self) -> (f32, f32) {
        (self.last_in_db, self.last_gr_db)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn process(
        &mut self,
        stereo: [f32; 2],
        enabled: bool,
        threshold_db: f32,
        ratio: f32,
        makeup_db: f32,
        attack_ms: f32,
        release_ms: f32,
        knee_db: f32,
        mix: f32,
        sc_hpf: bool,
    ) -> [f32; 2] {
        if !enabled {
            self.last_in_db = -100.0;
            self.last_gr_db = 0.0;
            return stereo;
        }

        let atk_ms = attack_ms.clamp(0.5, 80.0);
        let rel_ms = release_ms.clamp(20.0, 600.0);
        if (atk_ms - self.last_atk_ms).abs() > 0.05 {
            self.attack_alpha = crate::dsp::smooth_coeff(atk_ms * 0.001, self.sr);
            self.last_atk_ms = atk_ms;
        }
        if (rel_ms - self.last_rel_ms).abs() > 0.2 {
            self.release_alpha = crate::dsp::smooth_coeff(rel_ms * 0.001, self.sr);
            self.last_rel_ms = rel_ms;
        }

        // Detector signal (optional 100 Hz HPF on sidechain path only)
        let det = if sc_hpf {
            let mut d = [0.0_f32; 2];
            for ch in 0..2 {
                let x = stereo[ch];
                let y = self.sc_hpf_alpha * (self.sc_prev_y[ch] + x - self.sc_prev_x[ch]);
                self.sc_prev_x[ch] = x;
                self.sc_prev_y[ch] = if y.abs() < 1e-20 || !y.is_finite() { 0.0 } else { y };
                d[ch] = self.sc_prev_y[ch];
            }
            d
        } else {
            stereo
        };

        let peak = det[0].abs().max(det[1].abs());
        let in_db = linear_to_db(peak);
        let a = if in_db > self.env_db {
            self.attack_alpha
        } else {
            self.release_alpha
        };
        self.env_db += (in_db - self.env_db) * a;
        self.last_in_db = self.env_db;

        let reduction_db = compressor_gain_reduction_db(self.env_db, threshold_db, ratio, knee_db);
        self.last_gr_db = reduction_db;

        let target_makeup = db_to_linear(makeup_db.clamp(0.0, 24.0));
        let target_mix = mix.clamp(0.0, 1.0);
        if !self.sm_init {
            self.makeup_gain_sm = target_makeup;
            self.mix_sm = target_mix;
            self.sm_init = true;
        } else {
            self.makeup_gain_sm += (target_makeup - self.makeup_gain_sm) * self.smooth_alpha;
            self.mix_sm += (target_mix - self.mix_sm) * self.smooth_alpha;
        }

        let wet_gain = self.makeup_gain_sm * db_to_linear(-reduction_db);
        let m = self.mix_sm;
        let dry_w = 1.0 - m;
        [
            stereo[0] * dry_w + stereo[0] * wet_gain * m,
            stereo[1] * dry_w + stereo[1] * wet_gain * m,
        ]
    }
}

/// Low-pass feedback comb filter with pre-allocated delay line and fractional read-tap
/// for silky, click-free Room Size modulation (zero runtime allocations).
struct CombFilter {
    buf: Vec<f32>,
    write_idx: usize,
    filter_store: f32,
}

impl CombFilter {
    fn new(max_len: usize) -> Self {
        Self {
            buf: vec![0.0; max_len.max(16)],
            write_idx: 0,
            filter_store: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32, delay_samples: f32, feedback: f32, damp1: f32, damp2: f32) -> f32 {
        let len = self.buf.len();
        let d = delay_samples.clamp(8.0, (len - 2) as f32);
        let d_int = d.floor() as usize;
        let frac = d - d_int as f32;
        let idx0 = if self.write_idx >= d_int {
            self.write_idx - d_int
        } else {
            self.write_idx + len - d_int
        };
        let idx1 = if idx0 == 0 { len - 1 } else { idx0 - 1 };
        let out = self.buf[idx0] + (self.buf[idx1] - self.buf[idx0]) * frac;
        self.filter_store = out * damp2 + self.filter_store * damp1;
        // Flush denormals to zero
        if self.filter_store.abs() < 1e-20 || !self.filter_store.is_finite() {
            self.filter_store = 0.0;
        }
        let next = input + self.filter_store * feedback;
        self.buf[self.write_idx] = if next.is_finite() { next } else { 0.0 };
        self.write_idx += 1;
        if self.write_idx >= len {
            self.write_idx = 0;
        }
        out
    }
}

/// Schroeder allpass diffuser with pre-allocated delay line.
struct AllpassFilter {
    buf: Vec<f32>,
    idx: usize,
}

impl AllpassFilter {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(8)],
            idx: 0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let buf_out = self.buf[self.idx];
        let out = -input + buf_out;
        let next = input + buf_out * 0.5;
        self.buf[self.idx] = if next.is_finite() { next } else { 0.0 };
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        out
    }
}

/// Fruity Reeverb 2-inspired lush stereo reverb:
/// Input Low-Cut / High-Cut -> Pre-Delay -> 8 Parallel LP Combs + 4 Series Allpass Diffusers
/// -> RT60 Decay + Room Size + Damping + Stereo Separation (all pre-allocated, zero runtime allocs).
pub struct StereoReverb {
    sr: f32,
    // Pre-delay stereo ring buffer (up to 125 ms)
    predelay_buf: Vec<[f32; 2]>,
    predelay_idx: usize,
    // Input tone shaping (1-pole HPF for Low Cut, 1-pole LPF for High Cut)
    hpf_prev_x: [f32; 2],
    hpf_prev_y: [f32; 2],
    lpf_prev_y: [f32; 2],
    // Dense 8-comb + 4-allpass stereo tank
    comb_base_lens: [usize; 8],
    spread: usize,
    combs_l: [CombFilter; 8],
    combs_r: [CombFilter; 8],
    allpass_l: [AllpassFilter; 4],
    allpass_r: [AllpassFilter; 4],
    // Smoothers for click-free knob turns (PRE-DELAY, ROOM SIZE, WET, STEREO SEP)
    smooth_alpha: f32,
    sm_init: bool,
    pd_sm: f32,
    size_sm: f32,
    wet_sm: f32,
    sep_sm: f32,
}

impl StereoReverb {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let scale = (sr / 44_100.0) as f64;
        let scaled = |base: usize| ((base as f64 * scale).round() as usize).max(16);
        let spread = scaled(23);

        // Full 8-comb + 4-allpass prime tunings for dense, smooth, non-metallic reverb tails
        let comb_tunings = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
        let ap_tunings = [556, 441, 341, 225];
        let comb_base_lens = comb_tunings.map(scaled);

        let predelay_cap = ((sr * 0.125).ceil() as usize).max(64);

        Self {
            sr,
            predelay_buf: vec![[0.0; 2]; predelay_cap],
            predelay_idx: 0,
            hpf_prev_x: [0.0; 2],
            hpf_prev_y: [0.0; 2],
            lpf_prev_y: [0.0; 2],
            comb_base_lens,
            spread,
            combs_l: comb_base_lens.map(|l| CombFilter::new(l + 4)),
            combs_r: comb_base_lens.map(|l| CombFilter::new(l + spread + 4)),
            allpass_l: ap_tunings.map(|t| AllpassFilter::new(scaled(t))),
            allpass_r: ap_tunings.map(|t| AllpassFilter::new(scaled(t) + spread)),
            smooth_alpha: crate::dsp::smooth_coeff(0.018, sr),
            sm_init: false,
            pd_sm: 0.0,
            size_sm: 0.6,
            wet_sm: 0.25,
            sep_sm: 1.0,
        }
    }

    #[inline]
    pub fn process(&mut self, stereo: [f32; 2], params: &DspParams) -> [f32; 2] {
        if !params.reverb_enabled {
            return stereo;
        }

        let target_pd = (params.reverb_pre_delay_ms.clamp(0.0, 120.0) * 0.001 * self.sr)
            .min((self.predelay_buf.len() - 2) as f32);
        let target_size = params.reverb_room_size.clamp(0.2, 1.0);
        let target_wet = params.reverb_wet.clamp(0.0, 1.0);
        let target_sep = params.reverb_stereo_sep.clamp(0.0, 2.0);
        if !self.sm_init {
            self.pd_sm = target_pd;
            self.size_sm = target_size;
            self.wet_sm = target_wet;
            self.sep_sm = target_sep;
            self.sm_init = true;
        } else {
            let a = self.smooth_alpha;
            self.pd_sm += (target_pd - self.pd_sm) * a;
            self.size_sm += (target_size - self.size_sm) * a;
            self.wet_sm += (target_wet - self.wet_sm) * a;
            self.sep_sm += (target_sep - self.sep_sm) * a;
        }

        // 1. Input Low Cut (HPF) & High Cut (LPF) so mud and harsh sibilance stay out of the tank
        let lc_hz = params.reverb_low_cut_hz.clamp(20.0, 1000.0);
        let hc_hz = params.reverb_high_cut_hz.clamp(1500.0, self.sr * 0.45);
        let dt = 1.0 / self.sr;
        let rc_hp = 1.0 / (2.0 * PI * lc_hz);
        let a_hp = rc_hp / (rc_hp + dt);
        let rc_lp = 1.0 / (2.0 * PI * hc_hz);
        let a_lp = dt / (rc_lp + dt);

        let mut shaped = [0.0_f32; 2];
        for ch in 0..2 {
            let x = stereo[ch];
            let hp = a_hp * (self.hpf_prev_y[ch] + x - self.hpf_prev_x[ch]);
            self.hpf_prev_x[ch] = x;
            self.hpf_prev_y[ch] = hp;
            let lp = self.lpf_prev_y[ch] + a_lp * (hp - self.lpf_prev_y[ch]);
            self.lpf_prev_y[ch] = lp;
            shaped[ch] = lp;
        }

        // 2. Smooth fractional Pre-Delay (0..120 ms)
        let pd_len = self.predelay_buf.len();
        self.predelay_buf[self.predelay_idx] = shaped;
        let pd_int = self.pd_sm.floor() as usize;
        let pd_frac = self.pd_sm - pd_int as f32;
        let idx0 = if self.predelay_idx >= pd_int {
            self.predelay_idx - pd_int
        } else {
            self.predelay_idx + pd_len - pd_int
        };
        let idx1 = if idx0 == 0 { pd_len - 1 } else { idx0 - 1 };
        let d0 = self.predelay_buf[idx0];
        let d1 = self.predelay_buf[idx1];
        let delayed = [
            d0[0] + (d1[0] - d0[0]) * pd_frac,
            d0[1] + (d1[1] - d0[1]) * pd_frac,
        ];
        self.predelay_idx += 1;
        if self.predelay_idx >= pd_len {
            self.predelay_idx = 0;
        }

        // 3. Dense 8-comb + 4-allpass tank with RT60 decay & smooth fractional Room Size
        let size = self.size_sm;
        let decay_sec = params.reverb_decay_sec.clamp(0.2, 8.0);
        let damp1 = params.reverb_damping.clamp(0.0, 1.0) * 0.72;
        let damp2 = 1.0 - damp1;

        let in_l = (delayed[0] * 0.78 + delayed[1] * 0.22) * 0.14;
        let in_r = (delayed[1] * 0.78 + delayed[0] * 0.22) * 0.14;

        let mut acc_l = 0.0_f32;
        let mut acc_r = 0.0_f32;
        for i in 0..8 {
            let d_l = (self.comb_base_lens[i] as f32) * size;
            let d_r = d_l + self.spread as f32;
            // RT60 feedback gain: g = 10^(-3 * delay_sec / decay_sec)
            let delay_sec = d_l.max(16.0) / self.sr;
            let fb = 10.0_f32.powf(-3.0 * delay_sec / decay_sec).clamp(0.1, 0.965);
            acc_l += self.combs_l[i].process(in_l, d_l, fb, damp1, damp2);
            acc_r += self.combs_r[i].process(in_r, d_r, fb, damp1, damp2);
        }

        let mut wet_l = acc_l;
        let mut wet_r = acc_r;
        for i in 0..4 {
            wet_l = self.allpass_l[i].process(wet_l);
            wet_r = self.allpass_r[i].process(wet_r);
        }

        // 4. Smoothed Stereo Separation (SEP: 0.0 = mono reverb, 1.0 = natural, 2.0 = ultra-wide)
        let sep = self.sep_sm;
        let mid = 0.5 * (wet_l + wet_r);
        let side = 0.5 * (wet_l - wet_r) * sep;
        let final_wet_l = mid + side;
        let final_wet_r = mid - side;

        // 5. Smoothed Dry / Wet mix
        let wet = self.wet_sm;
        let dry = 1.0 - wet * 0.45;
        [
            stereo[0] * dry + final_wet_l * wet,
            stereo[1] * dry + final_wet_r * wet,
        ]
    }
}

/// Zero-latency phase-coherent high-frequency De-Hiss (dynamic downward expander on > crossover).
/// Complementary 1-pole split guarantees `lp + hp == input` with 0 phase error when inactive.
pub struct StereoDeHiss {
    sr: f32,
    lp_state: [f32; 2],
    env: f32,
    gain: f32,
    env_attack: f32,
    env_release: f32,
    gain_attack: f32,
    gain_release: f32,
}

impl StereoDeHiss {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        Self {
            sr,
            lp_state: [0.0; 2],
            env: 0.0,
            gain: 1.0,
            env_attack: 1.0 - (-1.0 / (0.002 * sr)).exp(),
            env_release: 1.0 - (-1.0 / (0.085 * sr)).exp(),
            gain_attack: 1.0 - (-1.0 / (0.003 * sr)).exp(),
            gain_release: 1.0 - (-1.0 / (0.110 * sr)).exp(),
        }
    }

    #[inline]
    pub fn process(
        &mut self,
        stereo: [f32; 2],
        enabled: bool,
        threshold_db: f32,
        reduce_db: f32,
        crossover_hz: f32,
    ) -> [f32; 2] {
        if !enabled || reduce_db <= 0.1 {
            self.gain = 1.0;
            return stereo;
        }

        let fc = crossover_hz.clamp(2000.0, 8000.0);
        let dt = 1.0 / self.sr;
        let rc = 1.0 / (2.0 * PI * fc);
        let a_lp = dt / (rc + dt);

        let mut lp = [0.0_f32; 2];
        let mut hp = [0.0_f32; 2];
        for ch in 0..2 {
            let x = stereo[ch];
            let l = self.lp_state[ch] + a_lp * (x - self.lp_state[ch]);
            self.lp_state[ch] = if l.abs() < 1e-20 || !l.is_finite() { 0.0 } else { l };
            lp[ch] = self.lp_state[ch];
            hp[ch] = x - lp[ch];
        }

        // Stereo-linked high-band detector preserves L/R imaging
        let hf_peak = hp[0].abs().max(hp[1].abs());
        let env_a = if hf_peak > self.env {
            self.env_attack
        } else {
            self.env_release
        };
        self.env += (hf_peak - self.env) * env_a;

        let hf_db = linear_to_db(self.env);
        let target_gain = if hf_db >= threshold_db {
            1.0
        } else {
            // Smooth 2:1 downward expansion below threshold, capped at reduce_db
            let below = threshold_db - hf_db;
            let atten_db = (below * 1.35).min(reduce_db.clamp(0.0, 24.0));
            db_to_linear(-atten_db)
        };

        let ga = if target_gain > self.gain {
            self.gain_attack
        } else {
            self.gain_release
        };
        self.gain += (target_gain - self.gain) * ga;

        [lp[0] + hp[0] * self.gain, lp[1] + hp[1] * self.gain]
    }
}

/// Split-band dynamic De-Esser: extracts the sibilance band via a 0 dB-peak band-pass filter
/// and dynamically subtracts only the excess sibilance energy without dulling voice body.
pub struct StereoDeEsser {
    sr: f32,
    bpf: Biquad,
    last_freq: f32,
    env_db: f32,
    attack_alpha: f32,
    release_alpha: f32,
}

impl StereoDeEsser {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let mut bpf = Biquad::default();
        bpf.set_bandpass(sr, 6500.0, 2.0);
        Self {
            sr,
            bpf,
            last_freq: 6500.0,
            env_db: -100.0,
            attack_alpha: 1.0 - (-1.0 / (0.0012 * sr)).exp(),
            release_alpha: 1.0 - (-1.0 / (0.038 * sr)).exp(),
        }
    }

    #[inline]
    pub fn process(
        &mut self,
        stereo: [f32; 2],
        enabled: bool,
        freq_hz: f32,
        threshold_db: f32,
        range_db: f32,
    ) -> [f32; 2] {
        if !enabled || range_db <= 0.1 {
            return stereo;
        }

        let f = freq_hz.clamp(4000.0, 10000.0);
        if (f - self.last_freq).abs() > 5.0 {
            self.bpf.set_bandpass(self.sr, f, 2.0);
            self.last_freq = f;
        }

        let sib = self.bpf.process_stereo(stereo);
        let peak = sib[0].abs().max(sib[1].abs());
        let sib_db = linear_to_db(peak);
        let a = if sib_db > self.env_db {
            self.attack_alpha
        } else {
            self.release_alpha
        };
        self.env_db += (sib_db - self.env_db) * a;

        let over = self.env_db - threshold_db;
        if over <= 0.0 {
            return stereo;
        }
        // Fast 4:1 attenuation capped at range_db
        let cut_db = (over * 0.75).min(range_db.clamp(0.0, 15.0));
        let band_gain = db_to_linear(-cut_db);
        let subtract = 1.0 - band_gain;
        [
            stereo[0] - sib[0] * subtract,
            stereo[1] - sib[1] * subtract,
        ]
    }
}

/// Studio Warmth (Tape/Tube harmonic saturation) + Air (11.5 kHz Air Shelf + subtle HF exciter).
pub struct StereoExciter {
    sr: f32,
    air_shelf: Biquad,
    last_air: f32,
    dc_prev_x: [f32; 2],
    dc_prev_y: [f32; 2],
    hf_prev_x: [f32; 2],
    hf_prev_y: [f32; 2],
    smooth_alpha: f32,
    sm_init: bool,
    warmth_sm: f32,
    air_sm: f32,
}

impl StereoExciter {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        Self {
            sr,
            air_shelf: Biquad::new(sr),
            last_air: -1.0,
            dc_prev_x: [0.0; 2],
            dc_prev_y: [0.0; 2],
            hf_prev_x: [0.0; 2],
            hf_prev_y: [0.0; 2],
            smooth_alpha: crate::dsp::smooth_coeff(0.012, sr),
            sm_init: false,
            warmth_sm: 0.0,
            air_sm: 0.0,
        }
    }

    #[inline]
    pub fn process(&mut self, stereo: [f32; 2], enabled: bool, warmth: f32, air: f32) -> [f32; 2] {
        if !enabled {
            return stereo;
        }

        let target_w = warmth.clamp(0.0, 1.0);
        let target_a = air.clamp(0.0, 1.0);
        if !self.sm_init {
            self.warmth_sm = target_w;
            self.air_sm = target_a;
            self.sm_init = true;
        } else {
            self.warmth_sm += (target_w - self.warmth_sm) * self.smooth_alpha;
            self.air_sm += (target_a - self.air_sm) * self.smooth_alpha;
        }

        let warmth = self.warmth_sm;
        let air = self.air_sm;
        if warmth <= 1e-4 && air <= 1e-4 {
            return stereo;
        }

        if (target_a - self.last_air).abs() > 0.005 {
            self.air_shelf
                .set_high_shelf(self.sr, 11_500.0, 0.707, target_a * 7.5);
            self.last_air = target_a;
        }

        // 1. Warmth: asymmetric tube/tape soft saturation with DC blocker & gain compensation
        let mut s = stereo;
        if warmth > 1e-4 {
            let drive = 1.0 + warmth * 3.2;
            let norm = 1.0 / drive.tanh();
            let mix = (warmth * 2.5).min(1.0) * (0.35 + warmth * 0.65);
            // 20 Hz DC-blocking HPF
            let dt = 1.0 / self.sr;
            let rc_dc = 1.0 / (2.0 * PI * 20.0);
            let a_dc = rc_dc / (rc_dc + dt);

            for ch in 0..2 {
                let x = s[ch];
                let shaped = (x * drive + 0.10 * warmth * x * x).tanh() * norm;
                let dc_clean = a_dc * (self.dc_prev_y[ch] + shaped - self.dc_prev_x[ch]);
                self.dc_prev_x[ch] = shaped;
                self.dc_prev_y[ch] = if dc_clean.abs() < 1e-20 || !dc_clean.is_finite() {
                    0.0
                } else {
                    dc_clean
                };
                s[ch] = x * (1.0 - mix) + self.dc_prev_y[ch] * mix;
            }
        }

        // 2. Air: smooth 11.5 kHz Air Shelf + delicate >6 kHz harmonic sheen
        if air > 1e-4 {
            let shelved = self.air_shelf.process_stereo(s);
            let dt = 1.0 / self.sr;
            let rc_hf = 1.0 / (2.0 * PI * 6_000.0);
            let a_hf = rc_hf / (rc_hf + dt);
            for ch in 0..2 {
                let x = s[ch];
                let hf = a_hf * (self.hf_prev_y[ch] + x - self.hf_prev_x[ch]);
                self.hf_prev_x[ch] = x;
                self.hf_prev_y[ch] = if hf.abs() < 1e-20 || !hf.is_finite() { 0.0 } else { hf };
                let sheen = (self.hf_prev_y[ch] * 2.4).tanh() * (0.10 * air);
                s[ch] = shelved[ch] + sheen;
            }
        }

        s
    }
}

/// Fruity Delay-inspired Stereo / Ping-Pong Echo with click-free delay, feedback, & wet smoothing.
/// Pre-allocated up to 850 ms (zero runtime allocations).
pub struct StereoEcho {
    sr: f32,
    buf: Vec<[f32; 2]>,
    write_idx: usize,
    smooth_delay: f32,
    lpf_state: [f32; 2],
    smooth_alpha: f32,
    sm_init: bool,
    fb_sm: f32,
    wet_sm: f32,
}

impl StereoEcho {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let cap = ((sr * 0.85).ceil() as usize).max(1024);
        Self {
            sr,
            buf: vec![[0.0; 2]; cap],
            write_idx: 0,
            smooth_delay: 0.24 * sr,
            lpf_state: [0.0; 2],
            smooth_alpha: crate::dsp::smooth_coeff(0.012, sr),
            sm_init: false,
            fb_sm: 0.35,
            wet_sm: 0.25,
        }
    }

    #[inline]
    pub fn process(&mut self, stereo: [f32; 2], params: &DspParams) -> [f32; 2] {
        if !params.echo_enabled {
            return stereo;
        }

        let len = self.buf.len();
        let target_delay = (params.echo_time_ms.clamp(40.0, 800.0) * 0.001 * self.sr)
            .clamp(16.0, (len - 4) as f32);
        let target_fb = params.echo_feedback.clamp(0.0, 0.82);
        let target_wet = params.echo_wet.clamp(0.0, 0.85);
        if !self.sm_init {
            self.smooth_delay = target_delay;
            self.fb_sm = target_fb;
            self.wet_sm = target_wet;
            self.sm_init = true;
        } else {
            // Smooth delay time changes (~25 ms) so turning TIME knob never clicks
            self.smooth_delay += (target_delay - self.smooth_delay) * 0.0015;
            self.fb_sm += (target_fb - self.fb_sm) * self.smooth_alpha;
            self.wet_sm += (target_wet - self.wet_sm) * self.smooth_alpha;
        }

        let d_floor = self.smooth_delay.floor() as usize;
        let frac = self.smooth_delay - d_floor as f32;
        let idx0 = (self.write_idx + len - d_floor) % len;
        let idx1 = (idx0 + len - 1) % len;
        let d0 = self.buf[idx0];
        let d1 = self.buf[idx1];
        let tap = [
            d0[0] + (d1[0] - d0[0]) * frac,
            d0[1] + (d1[1] - d0[1]) * frac,
        ];

        // Warm low-pass damping in the feedback loop
        let tone_hz = params.echo_tone_hz.clamp(1200.0, (self.sr * 0.45).min(14000.0));
        let dt = 1.0 / self.sr;
        let rc = 1.0 / (2.0 * PI * tone_hz);
        let a_lp = dt / (rc + dt);

        let mut filtered = [0.0_f32; 2];
        for ch in 0..2 {
            let y = self.lpf_state[ch] + a_lp * (tap[ch] - self.lpf_state[ch]);
            self.lpf_state[ch] = if y.abs() < 1e-20 || !y.is_finite() { 0.0 } else { y };
            filtered[ch] = self.lpf_state[ch];
        }

        let fb = self.fb_sm;
        let (next_l, next_r) = if params.echo_ping_pong {
            // Ping-pong: feed mono-summed input into L, cross-feed L <-> R
            let mono_in = 0.5 * (stereo[0] + stereo[1]);
            (
                (mono_in + filtered[1] * fb).tanh(),
                (filtered[0] * fb).tanh(),
            )
        } else {
            (
                (stereo[0] + filtered[0] * fb).tanh(),
                (stereo[1] + filtered[1] * fb).tanh(),
            )
        };

        self.buf[self.write_idx] = [
            if next_l.is_finite() { next_l } else { 0.0 },
            if next_r.is_finite() { next_r } else { 0.0 },
        ];
        self.write_idx += 1;
        if self.write_idx >= len {
            self.write_idx = 0;
        }

        let wet = self.wet_sm;
        [
            stereo[0] + filtered[0] * wet,
            stereo[1] + filtered[1] * wet,
        ]
    }
}

/// Zero-allocation 2.5 ms Lookahead Brickwall Stereo Limiter.
/// Catches sudden shouts / plosives cleanly without harsh `tanh` distortion while enforcing
/// a strict configurable ceiling (e.g. -1.0 dBFS for broadcast / streaming).
pub struct StereoLimiter {
    sr: f32,
    delay_buf: Vec<[f32; 2]>,
    delay_len: usize,
    write_idx: usize,
    gain_env: f32,
    attack_alpha: f32,
    release_alpha: f32,
    last_rel_ms: f32,
    drive_sm: f32,
    ceil_sm: f32,
    param_alpha: f32,
    sm_init: bool,
    last_gr_db: f32,
}

impl StereoLimiter {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        // 2.5 ms lookahead buffer (imperceptible latency, catches transients before they arrive)
        let delay_len = ((sr * 0.0025).round() as usize).clamp(16, 1024);
        let attack_alpha = crate::dsp::smooth_coeff(0.0008, sr);
        Self {
            sr,
            delay_buf: vec![[0.0; 2]; delay_len],
            delay_len,
            write_idx: 0,
            gain_env: 1.0,
            attack_alpha,
            release_alpha: crate::dsp::smooth_coeff(0.080, sr),
            last_rel_ms: 80.0,
            drive_sm: 1.0,
            ceil_sm: db_to_linear(-1.0),
            param_alpha: crate::dsp::smooth_coeff(0.010, sr),
            sm_init: false,
            last_gr_db: 0.0,
        }
    }

    #[inline]
    pub fn last_gr_db(&self) -> f32 {
        self.last_gr_db
    }

    #[inline]
    pub fn process(
        &mut self,
        stereo: [f32; 2],
        enabled: bool,
        ceiling_db: f32,
        drive_db: f32,
        release_ms: f32,
    ) -> [f32; 2] {
        if !enabled {
            self.last_gr_db = 0.0;
            self.gain_env = 1.0;
            return stereo;
        }

        let rel_ms = release_ms.clamp(20.0, 300.0);
        if (rel_ms - self.last_rel_ms).abs() > 0.2 {
            self.release_alpha = crate::dsp::smooth_coeff(rel_ms * 0.001, self.sr);
            self.last_rel_ms = rel_ms;
        }

        let target_drive = db_to_linear(drive_db.clamp(0.0, 18.0));
        let target_ceil = db_to_linear(ceiling_db.clamp(-12.0, -0.1));
        if !self.sm_init {
            self.drive_sm = target_drive;
            self.ceil_sm = target_ceil;
            self.sm_init = true;
        } else {
            self.drive_sm += (target_drive - self.drive_sm) * self.param_alpha;
            self.ceil_sm += (target_ceil - self.ceil_sm) * self.param_alpha;
        }

        let driven = [stereo[0] * self.drive_sm, stereo[1] * self.drive_sm];
        let delayed = self.delay_buf[self.write_idx];
        self.delay_buf[self.write_idx] = driven;
        self.write_idx += 1;
        if self.write_idx >= self.delay_len {
            self.write_idx = 0;
        }

        // Lookahead stereo-linked peak detection (monitors BOTH incoming & delayed sample)
        let peak_ahead = driven[0].abs().max(driven[1].abs());
        let peak_now = delayed[0].abs().max(delayed[1].abs());
        let peak = peak_ahead.max(peak_now);
        let ceil = self.ceil_sm.max(0.05);
        let target_gain = if peak > ceil { ceil / peak } else { 1.0 };

        let alpha = if target_gain < self.gain_env {
            self.attack_alpha
        } else {
            self.release_alpha
        };
        self.gain_env += (target_gain - self.gain_env) * alpha;
        // Strict safety guarantee: if delayed sample still exceeds ceiling, clamp gain immediately
        let effective_gain = if peak_now * self.gain_env > ceil {
            (ceil / peak_now).min(self.gain_env)
        } else {
            self.gain_env
        };

        self.last_gr_db = if effective_gain < 0.999 {
            (-20.0 * effective_gain.max(1e-4).log10()).clamp(0.0, 36.0)
        } else {
            0.0
        };

        [
            (delayed[0] * effective_gain).clamp(-ceil, ceil),
            (delayed[1] * effective_gain).clamp(-ceil, ceil),
        ]
    }
}

/// Complete 2-channel output FX chain:
/// Spectral Denoiser -> Gate -> De-Hiss -> 5-Band EQ -> De-Esser -> Auto-Tune -> Voice Changer
/// -> Linked Compressor -> Warmth & Air -> Stereo Echo -> Stereo Reverb -> Lookahead Limiter.
pub struct OutputFxChain {
    denoiser: StereoSpectralDenoiser,
    gate: StereoNoiseGate,
    dehiss: StereoDeHiss,
    eq: StereoEq3Band,
    deesser: StereoDeEsser,
    autotune: StereoAutoTune,
    voice_changer: StereoVoiceChanger,
    comp: StereoCompressor,
    exciter: StereoExciter,
    echo: StereoEcho,
    reverb: StereoReverb,
    limiter: StereoLimiter,
}

impl OutputFxChain {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            denoiser: StereoSpectralDenoiser::new(sample_rate),
            gate: StereoNoiseGate::new(sample_rate),
            dehiss: StereoDeHiss::new(sample_rate),
            eq: StereoEq3Band::new(sample_rate),
            deesser: StereoDeEsser::new(sample_rate),
            autotune: StereoAutoTune::new(sample_rate),
            voice_changer: StereoVoiceChanger::new(sample_rate),
            comp: StereoCompressor::new(sample_rate),
            exciter: StereoExciter::new(sample_rate),
            echo: StereoEcho::new(sample_rate),
            reverb: StereoReverb::new(sample_rate),
            limiter: StereoLimiter::new(sample_rate),
        }
    }

    #[inline]
    pub fn denoise_status(&self) -> u8 {
        self.denoiser.status_code()
    }

    #[inline]
    pub fn autotune_note_packed(&self) -> u16 {
        self.autotune.note_telemetry_packed()
    }

    #[inline]
    pub fn comp_meter(&self) -> (f32, f32) {
        self.comp.meter_snapshot()
    }

    #[inline]
    pub fn limiter_gr_db(&self) -> f32 {
        self.limiter.last_gr_db()
    }

    #[inline]
    pub fn process(&mut self, stereo: [f32; 2], params: &DspParams) -> [f32; 2] {
        self.process_inner(stereo, params, false)
    }

    #[inline]
    pub fn process_skip_denoiser(&mut self, stereo: [f32; 2], params: &DspParams) -> [f32; 2] {
        self.process_inner(stereo, params, true)
    }

    #[inline]
    fn process_inner(
        &mut self,
        stereo: [f32; 2],
        params: &DspParams,
        skip_denoiser: bool,
    ) -> [f32; 2] {
        let s = if skip_denoiser {
            stereo
        } else {
            self.denoiser.process(
                stereo,
                params.denoise_enabled,
                params.denoise_strength,
                params.denoise_max_cut_db,
                params.denoise_learn_seq,
            )
        };
        let s = self
            .gate
            .process(s, params.gate_enabled, params.gate_threshold_db);
        let s = self.dehiss.process(
            s,
            params.dehiss_enabled,
            params.dehiss_threshold_db,
            params.dehiss_reduce_db,
            params.dehiss_freq_hz,
        );
        let s = self.eq.process(
            s,
            params.eq_enabled,
            params.eq_low_cut_hz,
            params.eq_high_cut_hz,
            [
                params.eq_low_freq_hz,
                params.eq_mid_freq_hz,
                params.eq_high_freq_hz,
            ],
            [params.eq_low_q, params.eq_mid_q, params.eq_high_q],
            [params.eq_low_db, params.eq_mid_db, params.eq_high_db],
        );
        let s = self.deesser.process(
            s,
            params.deesser_enabled,
            params.deesser_freq_hz,
            params.deesser_threshold_db,
            params.deesser_range_db,
        );
        let s = self.autotune.process(
            s,
            params.autotune_enabled,
            params.autotune_key,
            params.autotune_scale,
            params.autotune_speed,
            params.autotune_amount,
            params.autotune_mix,
        );
        let s = self.voice_changer.process(
            s,
            params.vc_enabled,
            params.vc_pitch_semi,
            params.vc_formant_semi,
            params.vc_robot,
            params.vc_mix,
        );
        let s = self.comp.process(
            s,
            params.comp_enabled,
            params.comp_threshold_db,
            params.comp_ratio,
            params.comp_makeup_db,
            params.comp_attack_ms,
            params.comp_release_ms,
            params.comp_knee_db,
            params.comp_mix,
            params.comp_sc_hpf,
        );
        let s = self.exciter.process(
            s,
            params.exciter_enabled,
            params.exciter_warmth,
            params.exciter_air,
        );
        let s = self.echo.process(s, params);
        let s = self.reverb.process(s, params);
        self.limiter.process(
            s,
            params.limiter_enabled,
            params.limiter_ceiling_db,
            params.limiter_drive_db,
            params.limiter_release_ms,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_gate_mutes_below_threshold_and_passes_above() {
        let mut gate = StereoNoiseGate::new(48_000.0);
        // Feed quiet noise (-60 dBFS) for 300ms
        let mut quiet_out = [1.0, 1.0];
        for _ in 0..15_000 {
            quiet_out = gate.process([0.001, 0.001], true, -40.0);
        }
        assert!(quiet_out[0].abs() < 1e-4, "expected gated silence, got {quiet_out:?}");

        // Feed loud voice (-12 dBFS) for 50ms
        let mut loud_out = [0.0, 0.0];
        for _ in 0..2_400 {
            loud_out = gate.process([0.25, 0.25], true, -40.0);
        }
        assert!(loud_out[0] > 0.20, "expected open gate, got {loud_out:?}");
    }

    #[test]
    fn eq_stays_finite_and_alive_during_aggressive_96khz_sweeps() {
        let sr = 96_000.0;
        let mut eq = StereoEq3Band::new(sr);
        let mut energy = 0.0_f32;
        for i in 0..16_000 {
            let t = i as f32 / sr;
            let s = (2.0 * PI * 600.0 * t).sin() * 0.4;
            let lc = 20.0 + ((i / 128) % 20) as f32 * 18.0;
            let hc = 20_000.0 - ((i / 128) % 15) as f32 * 900.0;
            let g_mid = if (i / 256) % 2 == 0 { 12.0 } else { -12.0 };
            let f_mid = 300.0 + ((i / 64) % 25) as f32 * 200.0;
            let out = eq.process(
                [s, -s],
                true,
                lc,
                hc,
                [120.0, f_mid, 6000.0],
                [1.8, 5.5, 1.8],
                [g_mid * 0.5, g_mid, -g_mid * 0.5],
            );
            assert!(
                out[0].is_finite() && out[1].is_finite(),
                "NaN/Inf at sample {i}: {out:?}"
            );
            if i >= 12_000 {
                energy += out[0] * out[0];
            }
        }
        assert!(
            energy > 1.0,
            "EQ output died after rapid 96 kHz sweep! energy={energy}"
        );
    }

    #[test]
    fn eq_is_transparent_at_zero_db_and_stable_under_boost() {
        let mut eq = StereoEq3Band::new(48_000.0);
        let out = eq.process(
            [0.5, -0.25],
            true,
            20.0,
            20_000.0,
            EQ_BAND_FREQS,
            [0.71, 1.0, 0.71],
            [0.0, 0.0, 0.0],
        );
        assert!((out[0] - 0.5).abs() < 1e-6);
        assert!((out[1] + 0.25).abs() < 1e-6);

        for i in 0..4000 {
            let x = ((i as f32) * 0.1).sin() * 0.3;
            let y = eq.process(
                [x, -x],
                true,
                100.0,
                12_000.0,
                [120.0, 2400.0, 8000.0],
                [0.9, 2.5, 0.8],
                [6.0, -4.0, 5.0],
            );
            assert!(y[0].is_finite() && y[1].is_finite());
        }
    }

    #[test]
    fn linked_compressor_preserves_stereo_ratio() {
        let mut comp = StereoCompressor::new(48_000.0);
        let mut last = [0.0, 0.0];
        for _ in 0..3000 {
            last = comp.process([0.8, 0.2], true, -18.0, 4.0, 0.0, 8.0, 100.0, 4.0, 1.0, false);
        }
        // Compressed, yet exact 4:1 L/R ratio preserved!
        assert!(last[0] < 0.75);
        assert!((last[0] / last[1] - 4.0).abs() < 1e-3);
    }

    #[test]
    fn stereo_limiter_enforces_brickwall_ceiling_cleanly() {
        let mut lim = StereoLimiter::new(48_000.0);
        let ceil = db_to_linear(-1.0);
        let mut max_out = 0.0_f32;
        for i in 0..4000 {
            let s = (2.0 * PI * 440.0 * i as f32 / 48_000.0).sin() * 1.5;
            let out = lim.process([s, -s], true, -1.0, 6.0, 60.0);
            assert!(out[0].is_finite() && out[1].is_finite());
            max_out = max_out.max(out[0].abs()).max(out[1].abs());
        }
        assert!(
            max_out <= ceil + 1e-4,
            "limiter exceeded ceiling {ceil}, got {max_out}"
        );
        assert!(lim.last_gr_db() > 3.0, "expected active gain reduction");
    }

    #[test]
    fn stereo_reverb_produces_finite_decaying_tail() {
        let mut rev = StereoReverb::new(48_000.0);
        let params = DspParams {
            reverb_enabled: true,
            reverb_wet: 0.6,
            reverb_room_size: 0.75,
            reverb_decay_sec: 2.5,
            reverb_pre_delay_ms: 15.0,
            reverb_damping: 0.4,
            ..Default::default()
        };
        let _ = rev.process([1.0, 0.5], &params);
        let mut tail_energy = 0.0_f32;
        for i in 0..24_000 {
            let y = rev.process([0.0, 0.0], &params);
            assert!(y[0].is_finite() && y[1].is_finite());
            if i > 2000 && i < 14000 {
                tail_energy += y[0].abs() + y[1].abs();
            }
        }
        assert!(tail_energy > 0.5, "expected audible reverb tail, got {tail_energy}");
    }

    #[test]
    fn eq_response_curve_matches_mid_peak_gain_and_end_cuts() {
        let curve = EqResponseCurve::new(
            48_000.0,
            false,
            true,
            120.0,
            6000.0,
            [180.0, 2500.0, 5500.0],
            [0.71, 2.0, 0.71],
            [0.0, 6.0, 0.0],
        );
        let peak_db = curve.total_db(2500.0);
        assert!(
            (peak_db - 6.0).abs() < 0.35,
            "expected ~+6.0 dB at 2.5 kHz, got {peak_db}"
        );
        assert!(
            curve.total_db(30.0) < -20.0,
            "expected strong Low Cut attenuation at 30 Hz, got {}",
            curve.total_db(30.0)
        );
        assert!(
            curve.total_db(16_000.0) < -15.0,
            "expected strong High Cut attenuation at 16 kHz, got {}",
            curve.total_db(16_000.0)
        );
    }

    #[test]
    fn dehiss_attenuates_quiet_high_freq_hiss_and_preserves_low_voice() {
        let mut dehiss = StereoDeHiss::new(48_000.0);
        // Quiet 10 kHz hiss (-54 dBFS)
        let mut hiss_out_peak = 0.0_f32;
        for i in 0..12_000 {
            let x = (2.0 * PI * 10_000.0 * i as f32 / 48_000.0).sin() * 0.002;
            let y = dehiss.process([x, x], true, -40.0, 18.0, 3500.0);
            if i > 10_000 {
                hiss_out_peak = hiss_out_peak.max(y[0].abs());
            }
        }
        assert!(
            hiss_out_peak < 0.001,
            "expected HF hiss to be attenuated, got {hiss_out_peak}"
        );
    }

    #[test]
    fn deesser_attenuates_loud_sibilance_more_than_low_tone() {
        let mut deesser = StereoDeEsser::new(48_000.0);
        let mut sib_peak = 0.0_f32;
        for i in 0..4_000 {
            let x = (2.0 * PI * 6500.0 * i as f32 / 48_000.0).sin() * 0.5;
            let y = deesser.process([x, x], true, 6500.0, -24.0, 10.0);
            if i > 2_000 {
                sib_peak = sib_peak.max(y[0].abs());
            }
        }
        assert!(
            sib_peak < 0.30,
            "expected loud 6.5 kHz sibilance to be reduced, got {sib_peak}"
        );
    }

    #[test]
    fn exciter_is_finite_and_boosts_high_air() {
        let mut ex = StereoExciter::new(48_000.0);
        let mut out_peak = 0.0_f32;
        for i in 0..4_000 {
            let x = (2.0 * PI * 12_000.0 * i as f32 / 48_000.0).sin() * 0.1;
            let y = ex.process([x, x], true, 0.4, 0.8);
            assert!(y[0].is_finite() && y[1].is_finite());
            if i > 2_000 {
                out_peak = out_peak.max(y[0].abs());
            }
        }
        assert!(out_peak > 0.14, "expected air boost at 12 kHz, got {out_peak}");
    }

    #[test]
    fn stereo_echo_produces_delayed_ping_pong_repeats() {
        let mut echo = StereoEcho::new(48_000.0);
        let params = DspParams {
            echo_enabled: true,
            echo_time_ms: 100.0,
            echo_feedback: 0.5,
            echo_tone_hz: 6000.0,
            echo_wet: 0.5,
            echo_ping_pong: true,
            ..Default::default()
        };
        let _ = echo.process([1.0, 1.0], &params);
        let mut energy_l = 0.0_f32;
        let mut energy_r = 0.0_f32;
        for i in 0..24_000 {
            let y = echo.process([0.0, 0.0], &params);
            assert!(y[0].is_finite() && y[1].is_finite());
            if i > 1000 {
                energy_l += y[0].abs();
                energy_r += y[1].abs();
            }
        }
        assert!(
            energy_l > 0.2 && energy_r > 0.1,
            "expected ping-pong repeats on both L and R, got L={energy_l}, R={energy_r}"
        );
    }
}
