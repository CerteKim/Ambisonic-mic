use std::f32::consts::PI;

/// Musical scale for Auto-Tune pitch quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AutoTuneScale {
    #[default]
    Chromatic = 0,
    Major = 1,
    Minor = 2,
    Pentatonic = 3,
}

impl AutoTuneScale {
    pub const ALL: [AutoTuneScale; 4] = [
        AutoTuneScale::Chromatic,
        AutoTuneScale::Major,
        AutoTuneScale::Minor,
        AutoTuneScale::Pentatonic,
    ];

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Major,
            2 => Self::Minor,
            3 => Self::Pentatonic,
            _ => Self::Chromatic,
        }
    }

    /// Semitone offsets (0..12) permitted in this scale relative to root key.
    pub fn intervals(self) -> &'static [i32] {
        match self {
            Self::Chromatic => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            Self::Major => &[0, 2, 4, 5, 7, 9, 11],
            Self::Minor => &[0, 2, 3, 5, 7, 8, 10],
            Self::Pentatonic => &[0, 2, 4, 7, 9],
        }
    }
}

pub const NOTE_NAMES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

/// Format a MIDI note number (e.g. 69 -> "A4").
pub fn format_midi_note(midi: i32) -> String {
    if !(12..=120).contains(&midi) {
        return "--".to_string();
    }
    let pc = midi.rem_euclid(12) as usize;
    let octave = midi.div_euclid(12) - 1;
    format!("{}{}", NOTE_NAMES[pc], octave)
}

/// Quantize a continuous MIDI note to the nearest allowed pitch in `(key, scale)`.
#[inline]
pub fn quantize_midi(midi: f32, key: u8, scale: AutoTuneScale) -> f32 {
    let root = (key % 12) as i32;
    let base_oct = ((midi.floor() as i32) - root).div_euclid(12);
    let intervals = scale.intervals();

    let mut best_note = midi.round();
    let mut best_dist = f32::MAX;
    for oct_offset in -1..=1 {
        let oct_base = (base_oct + oct_offset) * 12 + root;
        for &iv in intervals {
            let cand = (oct_base + iv) as f32;
            let dist = (cand - midi).abs();
            if dist < best_dist {
                best_dist = dist;
                best_note = cand;
            }
        }
    }
    best_note
}

/// Zero-allocation real-time vocal Auto-Tune:
/// Decimated YIN (CMND) pitch detector -> musical scale quantizer -> stereo Hann-crossfaded
/// dual-tap delay pitch shifter (preserves Ambisonic stereo phase & L/R balance).
pub struct StereoAutoTune {
    sr: f32,
    decim: usize,
    det_sr: f32,
    decim_acc: f32,
    decim_cnt: usize,

    // YIN pitch detector buffers (pre-allocated)
    det_buf: Vec<f32>,
    det_write: usize,
    det_hop_cnt: usize,
    det_hop: usize,
    det_win: usize,
    min_lag: usize,
    max_lag: usize,
    yin_diff: Vec<f32>,

    // Detected / quantized pitch state
    detected_midi: f32,
    target_midi: f32,
    voiced: bool,
    target_ratio: f32,
    smooth_ratio: f32,

    // Stereo dual-tap crossfaded pitch shifter (pre-allocated)
    shift_buf: Vec<[f32; 2]>,
    shift_write: usize,
    grain_len: f32,
    phase: f32,
}

impl StereoAutoTune {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        // Decimate detector to ~24 kHz for ultra-low CPU at both 48 kHz and 96 kHz
        let decim = ((sr / 24_000.0).round() as usize).max(1);
        let det_sr = sr / decim as f32;

        let min_lag = ((det_sr / 900.0).floor() as usize).max(12);
        let max_lag = ((det_sr / 75.0).ceil() as usize).max(min_lag + 16);
        let det_win = max_lag;
        let det_buf_len = det_win + max_lag + 8;
        let det_hop = ((det_sr * 0.006).round() as usize).max(32); // ~6 ms pitch update

        let grain_len = (sr * 0.024).clamp(256.0, 2400.0);
        let shift_cap = ((grain_len as usize) * 4).max(4096);

        Self {
            sr,
            decim,
            det_sr,
            decim_acc: 0.0,
            decim_cnt: 0,
            det_buf: vec![0.0; det_buf_len],
            det_write: 0,
            det_hop_cnt: 0,
            det_hop,
            det_win,
            min_lag,
            max_lag,
            yin_diff: vec![0.0; max_lag + 1],
            detected_midi: 0.0,
            target_midi: 0.0,
            voiced: false,
            target_ratio: 1.0,
            smooth_ratio: 1.0,
            shift_buf: vec![[0.0; 2]; shift_cap],
            shift_write: 0,
            grain_len,
            phase: 0.0,
        }
    }

    /// Compact packed telemetry for UI readout:
    /// `0` = unvoiced / idle, otherwise `(detected_midi_u8, target_midi_u8)` packed into `u16`.
    #[inline]
    pub fn note_telemetry_packed(&self) -> u16 {
        if !self.voiced {
            return 0;
        }
        let d = self.detected_midi.round().clamp(12.0, 120.0) as u16;
        let t = self.target_midi.round().clamp(12.0, 120.0) as u16;
        (d << 8) | t
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn process(
        &mut self,
        stereo: [f32; 2],
        enabled: bool,
        key: u8,
        scale: AutoTuneScale,
        retune_speed: f32,
        amount: f32,
        mix: f32,
    ) -> [f32; 2] {
        if !enabled {
            self.voiced = false;
            self.smooth_ratio = 1.0;
            return stereo;
        }

        // 1. Feed decimated mono signal into YIN pitch detector
        let mono = 0.5 * (stereo[0] + stereo[1]);
        self.decim_acc += if mono.is_finite() { mono } else { 0.0 };
        self.decim_cnt += 1;
        if self.decim_cnt >= self.decim {
            let sample = self.decim_acc / self.decim as f32;
            self.decim_acc = 0.0;
            self.decim_cnt = 0;

            let dlen = self.det_buf.len();
            self.det_buf[self.det_write] = sample;
            self.det_write += 1;
            if self.det_write >= dlen {
                self.det_write = 0;
            }
            self.det_hop_cnt += 1;
            if self.det_hop_cnt >= self.det_hop {
                self.det_hop_cnt = 0;
                self.update_pitch(key, scale, amount);
            }
        }

        // 2. Smooth pitch ratio according to Retune Speed (1.0 = instant robotic snap, 0.0 = slow ~120 ms glide)
        let speed = retune_speed.clamp(0.0, 1.0);
        let tau_sec = 0.002 + (1.0 - speed) * (1.0 - speed) * 0.120;
        let alpha = 1.0 - (-1.0 / (tau_sec * self.sr)).exp();
        self.smooth_ratio += (self.target_ratio - self.smooth_ratio) * alpha;

        // 3. Stereo dual-tap Hann-crossfaded pitch shifter (identical offsets on L & R -> preserves stereo!)
        let cap = self.shift_buf.len();
        self.shift_buf[self.shift_write] = stereo;

        // Phase advances at rate (1.0 - ratio) / grain_len
        let step = (1.0 - self.smooth_ratio) / self.grain_len;
        self.phase = (self.phase + step).rem_euclid(1.0);
        let p0 = self.phase;
        let p1 = (self.phase + 0.5).rem_euclid(1.0);

        let d0 = 2.0 + p0 * self.grain_len;
        let d1 = 2.0 + p1 * self.grain_len;
        let s0 = self.read_interpolated(d0);
        let s1 = self.read_interpolated(d1);

        // Complementary Hann crossfade weights: w0 + w1 == 1.0 identically
        let w0 = 0.5 - 0.5 * (2.0 * PI * p0).cos();
        let w1 = 1.0 - w0;
        let wet_l = s0[0] * w0 + s1[0] * w1;
        let wet_r = s0[1] * w0 + s1[1] * w1;

        self.shift_write += 1;
        if self.shift_write >= cap {
            self.shift_write = 0;
        }

        let m = mix.clamp(0.0, 1.0);
        [
            stereo[0] * (1.0 - m) + wet_l * m,
            stereo[1] * (1.0 - m) + wet_r * m,
        ]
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

    fn update_pitch(&mut self, key: u8, scale: AutoTuneScale, amount: f32) {
        let dlen = self.det_buf.len();
        let win = self.det_win;
        let min_lag = self.min_lag;
        let max_lag = self.max_lag;

        // Check signal RMS over recent window so silence/consonants relax smoothly to ratio 1.0
        let start_idx = (self.det_write + dlen - win) % dlen;
        let mut energy = 0.0_f32;
        for i in 0..win {
            let s = self.det_buf[(start_idx + i) % dlen];
            energy += s * s;
        }
        let rms = (energy / win as f32).sqrt();
        if rms < 0.005 {
            self.voiced = false;
            self.target_ratio = 1.0;
            return;
        }

        // YIN squared difference + Cumulative Mean Normalized Difference (CMND)
        // Step by 2 samples in the inner sum to halve CPU while preserving full pitch accuracy
        let mut running_sum = 0.0_f32;
        self.yin_diff[0] = 1.0;
        for tau in 1..=max_lag {
            let mut sum = 0.0_f32;
            let lag_start = (start_idx + dlen - tau) % dlen;
            let mut i = 0;
            while i < win {
                let a = self.det_buf[(start_idx + i) % dlen];
                let b = self.det_buf[(lag_start + i) % dlen];
                let d = a - b;
                sum += d * d;
                i += 2;
            }
            running_sum += sum;
            self.yin_diff[tau] = if running_sum > 1e-12 {
                sum * (tau as f32) / running_sum
            } else {
                1.0
            };
        }

        // Find first local minimum below YIN threshold (0.20) to avoid octave-down errors
        let mut best_tau = None;
        let mut tau = min_lag;
        while tau < max_lag {
            if self.yin_diff[tau] < 0.20 {
                while tau + 1 < max_lag && self.yin_diff[tau + 1] < self.yin_diff[tau] {
                    tau += 1;
                }
                best_tau = Some(tau);
                break;
            }
            tau += 1;
        }

        let Some(tau_idx) = best_tau else {
            self.voiced = false;
            self.target_ratio = 1.0;
            return;
        };

        // Parabolic interpolation for sub-sample frequency precision
        let refined_tau = if tau_idx > min_lag && tau_idx < max_lag {
            let s0 = self.yin_diff[tau_idx - 1];
            let s1 = self.yin_diff[tau_idx];
            let s2 = self.yin_diff[tau_idx + 1];
            let denom = 2.0 * (s0 - 2.0 * s1 + s2);
            if denom.abs() > 1e-9 {
                (tau_idx as f32 + (s0 - s2) / denom).clamp(min_lag as f32, max_lag as f32)
            } else {
                tau_idx as f32
            }
        } else {
            tau_idx as f32
        };

        let f0 = self.det_sr / refined_tau;
        if !(75.0..=920.0).contains(&f0) {
            self.voiced = false;
            self.target_ratio = 1.0;
            return;
        }

        let midi = 69.0 + 12.0 * (f0 / 440.0).log2();
        let quant = quantize_midi(midi, key, scale);
        let corrected_midi = midi + (quant - midi) * amount.clamp(0.0, 1.0);
        let ratio = 2.0_f32.powf((corrected_midi - midi) / 12.0).clamp(0.5, 2.0);

        self.detected_midi = midi;
        self.target_midi = quant;
        self.voiced = true;
        self.target_ratio = ratio;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_midi_snaps_to_c_major_notes() {
        // C#4 (61.2) -> D4 (62) or C4 (60); 61.6 is closer to D4 (62)
        assert_eq!(quantize_midi(61.6, 0, AutoTuneScale::Major), 62.0);
        // F#4 (66.1) -> G4 (67) or F4 (65); 65.4 -> F4 (65)
        assert_eq!(quantize_midi(65.4, 0, AutoTuneScale::Major), 65.0);
        assert_eq!(format_midi_note(69), "A4");
    }

    #[test]
    fn autotune_detects_flat_a4_and_shifts_up_toward_a4() {
        let sr = 48_000.0;
        let mut at = StereoAutoTune::new(sr);
        // Feed a slightly flat A4 (428 Hz, ~48 cents flat of 440 Hz)
        for i in 0..8_000 {
            let x = (2.0 * PI * 428.0 * i as f32 / sr).sin() * 0.4;
            let y = at.process([x, x * 0.5], true, 0, AutoTuneScale::Major, 1.0, 1.0, 1.0);
            assert!(y[0].is_finite() && y[1].is_finite());
        }
        let packed = at.note_telemetry_packed();
        assert_ne!(packed, 0, "expected voiced pitch detection");
        let target = (packed & 0xFF) as i32;
        assert_eq!(target, 69, "expected snap to A4 (MIDI 69), got {target}");
        assert!(
            at.smooth_ratio > 1.015 && at.smooth_ratio < 1.05,
            "expected upward shift ratio ~1.028, got {}",
            at.smooth_ratio
        );
    }
}
