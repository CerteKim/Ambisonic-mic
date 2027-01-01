//! Zero-allocation psychoacoustic Mono -> Binaural stereo spatializer.
//!
//! Models a 2D top-down acoustic stage in standard Ambisonic horizontal coordinates
//! (`+X` = Front, `+Y` = Left, meters) with configurable listener head position,
//! head yaw, ear spacing, and sound source position:
//! - True geometric Interaural Time Difference (ITD) via fractional circular delay lines
//! - Interaural Level Difference (ILD) + spherical head-shadow low-pass filtering
//! - Subtle front/back pinna high-frequency cue
//! - Optional 4-tap early reflections for natural out-of-head stereo air

use std::f32::consts::PI;

const SPEED_OF_SOUND_MPS: f32 = 343.0;
const MAX_DELAY_SAMPLES: usize = 4096; // > 42 ms at 96 kHz (handles up to ~14 m + early reflections)

#[derive(Debug, Clone, Copy)]
pub struct BinauralParams {
    pub src_x: f32,
    pub src_y: f32,
    pub head_x: f32,
    pub head_y: f32,
    pub head_yaw_deg: f32,
    pub ear_spacing_m: f32,
    pub room_amount: f32,
}

impl Default for BinauralParams {
    fn default() -> Self {
        Self {
            src_x: 0.75,
            src_y: 0.0,
            head_x: 0.0,
            head_y: 0.0,
            head_yaw_deg: 0.0,
            ear_spacing_m: 0.18,
            room_amount: 0.20,
        }
    }
}

/// Computed geometric & psychoacoustic metrics for UI readout (ITD / ILD).
#[derive(Debug, Clone, Copy)]
pub struct BinauralGeometry {
    pub ear_l: [f32; 2],
    pub ear_r: [f32; 2],
    /// Positive means Left ear receives sound earlier (source is to the left).
    pub itd_ms: f32,
    /// Positive means Left ear is louder (source is to the left).
    pub ild_db: f32,
}

/// Compute exact ear world coordinates and acoustic ITD / ILD for both DSP and UI display.
pub fn compute_binaural_geometry(p: BinauralParams) -> BinauralGeometry {
    let yaw = p.head_yaw_deg.to_radians();
    let (sy, cy) = yaw.sin_cos();
    let fwd = [cy, sy];
    let left = [-sy, cy];
    let half_ear = (p.ear_spacing_m.clamp(0.10, 0.36)) * 0.5;

    let ear_l = [p.head_x + left[0] * half_ear, p.head_y + left[1] * half_ear];
    let ear_r = [p.head_x - left[0] * half_ear, p.head_y - left[1] * half_ear];

    let dl = ((p.src_x - ear_l[0]).hypot(p.src_y - ear_l[1])).max(0.08);
    let dr = ((p.src_x - ear_r[0]).hypot(p.src_y - ear_r[1])).max(0.08);

    // Direction from head center to source for head-shadow wraparound
    let dx = p.src_x - p.head_x;
    let dy = p.src_y - p.head_y;
    let d_center = dx.hypot(dy).max(0.08);
    let dir = [dx / d_center, dy / d_center];
    // +1.0 = directly left, -1.0 = directly right
    let sin_az = (dir[0] * left[0] + dir[1] * left[1]).clamp(-1.0, 1.0);
    let _cos_front = (dir[0] * fwd[0] + dir[1] * fwd[1]).clamp(-1.0, 1.0);

    // Woodworth-inspired acoustic wraparound adds subtle extra delay around the cranium
    let woodworth_extra_m = half_ear * 0.35 * sin_az.abs();
    let eff_dl = if sin_az < 0.0 { dl + woodworth_extra_m } else { dl };
    let eff_dr = if sin_az > 0.0 { dr + woodworth_extra_m } else { dr };

    let itd_ms = ((eff_dr - eff_dl) / SPEED_OF_SOUND_MPS) * 1000.0;

    let gain_l = ear_gain(dl, sin_az);
    let gain_r = ear_gain(dr, -sin_az);
    let ild_db = 20.0 * (gain_l.max(1e-4) / gain_r.max(1e-4)).log10();

    BinauralGeometry {
        ear_l,
        ear_r,
        itd_ms,
        ild_db,
    }
}

#[inline]
fn ear_gain(dist_m: f32, side_cos: f32) -> f32 {
    // Gentle distance law normalized so ~0.8 m sits near unity gain
    let dist_atten = 1.48 / (0.68 + dist_m.max(0.08));
    // Head-shadow level difference: near ear (+1) slightly boosted, far ear (-1) attenuated ~-7.5 dB
    let shadow = if side_cos >= 0.0 {
        1.0 + 0.14 * side_cos
    } else {
        1.0 + 0.56 * side_cos // at -1.0 -> 0.44 (~-7.1 dB)
    };
    (dist_atten * shadow).clamp(0.08, 1.8)
}

#[inline]
fn ear_lpf_cutoff_hz(side_cos: f32, front_cos: f32) -> f32 {
    // Near ear stays bright (~18 kHz); shadowed far ear rolls off down to ~2.1 kHz
    let base = if side_cos >= 0.0 {
        18_000.0
    } else {
        let t = (-side_cos).clamp(0.0, 1.0);
        // Log interpolation from 18 kHz down to 2.1 kHz
        18_000.0 * (2_100.0_f32 / 18_000.0).powf(t)
    };
    // Subtle pinna front/back cue: sources behind the head soften slightly above ~6.5 kHz
    if front_cos < 0.0 {
        let back_t = (-front_cos).clamp(0.0, 1.0);
        let back_cap = 18_000.0 * (6_200.0_f32 / 18_000.0).powf(back_t);
        base.min(back_cap)
    } else {
        base
    }
}

/// Real-time zero-allocation mono-to-binaural stereo spatializer.
pub struct MonoBinauralSpatializer {
    sr: f32,
    delay_buf: [f32; MAX_DELAY_SAMPLES],
    write_idx: usize,
    // Smoothed per-ear delay (samples), gain, LPF coefficients, room mix, and filter states
    initialized: bool,
    delay_l_sm: f32,
    delay_r_sm: f32,
    gain_l_sm: f32,
    gain_r_sm: f32,
    alpha_l_sm: f32,
    alpha_r_sm: f32,
    room_sm: f32,
    lpf_l: f32,
    lpf_r: f32,
    er_lpf_l: f32,
    er_lpf_r: f32,
    er_alpha: f32,
    smooth_alpha: f32,
}

impl MonoBinauralSpatializer {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        // ~18 ms smoothing time constant for silky, click-free live dragging on the 2D stage
        let smooth_alpha = 1.0 - (-1.0 / (0.018 * sr)).exp();
        let er_alpha = 1.0 - (-2.0 * PI * 3_600.0 / sr).exp();
        Self {
            sr,
            delay_buf: [0.0; MAX_DELAY_SAMPLES],
            write_idx: 0,
            initialized: false,
            delay_l_sm: 0.0,
            delay_r_sm: 0.0,
            gain_l_sm: 1.0,
            gain_r_sm: 1.0,
            alpha_l_sm: 1.0,
            alpha_r_sm: 1.0,
            room_sm: 0.0,
            lpf_l: 0.0,
            lpf_r: 0.0,
            er_lpf_l: 0.0,
            er_lpf_r: 0.0,
            er_alpha,
            smooth_alpha,
        }
    }

    #[inline]
    fn read_delay(&self, delay_samples: f32) -> f32 {
        let max_d = (MAX_DELAY_SAMPLES - 3) as f32;
        let d = delay_samples.clamp(0.0, max_d);
        let d_int = d.floor() as usize;
        let frac = d - d_int as f32;
        let idx0 = (self.write_idx + MAX_DELAY_SAMPLES - d_int) % MAX_DELAY_SAMPLES;
        let idx1 = (idx0 + MAX_DELAY_SAMPLES - 1) % MAX_DELAY_SAMPLES;
        let s0 = self.delay_buf[idx0];
        let s1 = self.delay_buf[idx1];
        s0 + (s1 - s0) * frac
    }

    #[inline]
    pub fn process(&mut self, mono: f32, p: BinauralParams) -> [f32; 2] {
        let x = if mono.is_finite() { mono } else { 0.0 };
        self.delay_buf[self.write_idx] = x;

        let yaw = p.head_yaw_deg.to_radians();
        let (sy, cy) = yaw.sin_cos();
        let fwd = [cy, sy];
        let left = [-sy, cy];
        let half_ear = p.ear_spacing_m.clamp(0.10, 0.36) * 0.5;

        let ear_l = [p.head_x + left[0] * half_ear, p.head_y + left[1] * half_ear];
        let ear_r = [p.head_x - left[0] * half_ear, p.head_y - left[1] * half_ear];

        let dl = ((p.src_x - ear_l[0]).hypot(p.src_y - ear_l[1])).max(0.08);
        let dr = ((p.src_x - ear_r[0]).hypot(p.src_y - ear_r[1])).max(0.08);

        let dx = p.src_x - p.head_x;
        let dy = p.src_y - p.head_y;
        let d_center = dx.hypot(dy).max(0.08);
        let dir = [dx / d_center, dy / d_center];
        let sin_az = (dir[0] * left[0] + dir[1] * left[1]).clamp(-1.0, 1.0);
        let cos_front = (dir[0] * fwd[0] + dir[1] * fwd[1]).clamp(-1.0, 1.0);

        let woodworth_extra_m = half_ear * 0.35 * sin_az.abs();
        let eff_dl = if sin_az < 0.0 { dl + woodworth_extra_m } else { dl };
        let eff_dr = if sin_az > 0.0 { dr + woodworth_extra_m } else { dr };

        // Relative ITD delay (keeps latency near 0 ms on the near ear!)
        let d_min = eff_dl.min(eff_dr);
        let target_delay_l = ((eff_dl - d_min) / SPEED_OF_SOUND_MPS) * self.sr;
        let target_delay_r = ((eff_dr - d_min) / SPEED_OF_SOUND_MPS) * self.sr;

        let target_gain_l = ear_gain(dl, sin_az);
        let target_gain_r = ear_gain(dr, -sin_az);

        let fc_l = ear_lpf_cutoff_hz(sin_az, cos_front).min(self.sr * 0.45);
        let fc_r = ear_lpf_cutoff_hz(-sin_az, cos_front).min(self.sr * 0.45);
        let target_alpha_l = 1.0 - (-2.0 * PI * fc_l / self.sr).exp();
        let target_alpha_r = 1.0 - (-2.0 * PI * fc_r / self.sr).exp();
        let target_room = p.room_amount.clamp(0.0, 1.0);

        if !self.initialized {
            self.delay_l_sm = target_delay_l;
            self.delay_r_sm = target_delay_r;
            self.gain_l_sm = target_gain_l;
            self.gain_r_sm = target_gain_r;
            self.alpha_l_sm = target_alpha_l;
            self.alpha_r_sm = target_alpha_r;
            self.room_sm = target_room;
            self.initialized = true;
        } else {
            let a = self.smooth_alpha;
            self.delay_l_sm += (target_delay_l - self.delay_l_sm) * a;
            self.delay_r_sm += (target_delay_r - self.delay_r_sm) * a;
            self.gain_l_sm += (target_gain_l - self.gain_l_sm) * a;
            self.gain_r_sm += (target_gain_r - self.gain_r_sm) * a;
            self.alpha_l_sm += (target_alpha_l - self.alpha_l_sm) * a;
            self.alpha_r_sm += (target_alpha_r - self.alpha_r_sm) * a;
            self.room_sm += (target_room - self.room_sm) * a;
        }

        let raw_l = self.read_delay(self.delay_l_sm) * self.gain_l_sm;
        let raw_r = self.read_delay(self.delay_r_sm) * self.gain_r_sm;

        // 1-pole head-shadow + pinna LPF per ear (smoothed cutoff coefficients)
        self.lpf_l += (raw_l - self.lpf_l) * self.alpha_l_sm;
        self.lpf_r += (raw_r - self.lpf_r) * self.alpha_r_sm;

        let mut out_l = self.lpf_l;
        let mut out_r = self.lpf_r;

        // Optional subtle stereo early reflections for out-of-head realism (smoothed mix)
        if self.room_sm > 1e-4 || target_room > 1e-4 {
            let t1 = self.read_delay(0.0073 * self.sr);
            let t2 = self.read_delay(0.0117 * self.sr);
            let t3 = self.read_delay(0.0169 * self.sr);
            let t4 = self.read_delay(0.0231 * self.sr);
            let er_l_in = t1 * 0.45 - t3 * 0.32 + t4 * 0.20;
            let er_r_in = t2 * 0.45 + t3 * 0.28 - t4 * 0.24;
            self.er_lpf_l += (er_l_in - self.er_lpf_l) * self.er_alpha;
            self.er_lpf_r += (er_r_in - self.er_lpf_r) * self.er_alpha;
            let er_mix = self.room_sm * 0.26;
            out_l += self.er_lpf_l * er_mix;
            out_r += self.er_lpf_r * er_mix;
        }

        self.write_idx = (self.write_idx + 1) % MAX_DELAY_SAMPLES;
        [out_l, out_r]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centered_source_produces_symmetric_stereo() {
        let mut sp = MonoBinauralSpatializer::new(48_000.0);
        let p = BinauralParams {
            src_x: 0.8,
            src_y: 0.0,
            room_amount: 0.0,
            ..Default::default()
        };
        let mut max_diff = 0.0_f32;
        for i in 0..2000 {
            let s = (2.0 * PI * 800.0 * i as f32 / 48_000.0).sin() * 0.5;
            let [l, r] = sp.process(s, p);
            if i > 1000 {
                max_diff = max_diff.max((l - r).abs());
            }
        }
        assert!(max_diff < 1e-4, "expected L==R for centered source, got diff={max_diff}");
    }

    #[test]
    fn left_source_is_louder_and_brighter_in_left_ear() {
        let mut sp = MonoBinauralSpatializer::new(48_000.0);
        let p = BinauralParams {
            src_x: 0.0,
            src_y: 1.0, // directly to the left (+Y)
            room_amount: 0.0,
            ..Default::default()
        };
        let geo = compute_binaural_geometry(p);
        assert!(geo.itd_ms > 0.35, "expected positive ITD for left source, got {}", geo.itd_ms);
        assert!(geo.ild_db > 4.0, "expected positive ILD for left source, got {}", geo.ild_db);

        let mut energy_l = 0.0_f32;
        let mut energy_r = 0.0_f32;
        for i in 0..3000 {
            let s = (2.0 * PI * 4000.0 * i as f32 / 48_000.0).sin() * 0.5;
            let [l, r] = sp.process(s, p);
            assert!(l.is_finite() && r.is_finite());
            if i >= 1500 {
                energy_l += l * l;
                energy_r += r * r;
            }
        }
        assert!(
            energy_l > energy_r * 4.0,
            "left ear should be much louder/brighter at 4 kHz: L={energy_l}, R={energy_r}"
        );
    }
}
