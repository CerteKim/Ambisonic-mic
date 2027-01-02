pub mod autotune;
pub mod binaural;
pub mod denoise;
pub mod ducking;
pub mod fx;
pub mod spectrum;
pub mod vocal_remover;
pub mod voice_changer;

use std::f32::consts::{FRAC_1_SQRT_2, PI};

use glam::{Quat, Vec3};

use crate::dsp::binaural::{BinauralParams, MonoBinauralSpatializer};
use crate::dsp::denoise::BFormatSpectralDenoiser;
use crate::dsp::fx::OutputFxChain;
use crate::state::{DecodeMode, DspParams, InputMode, MountOrientation, Telemetry};

const INV_SQRT_3: f32 = 0.577_350_26;
const SQRT_3: f32 = 1.732_050_8;

/// Saramonic SR-VRMIC physical capsule unit vectors in upright acoustic space
/// (+X = Front, +Y = Left, +Z = Up).
///
/// - Ch 0 (Label 1): FLU (+1, +1, +1) / sqrt(3)
/// - Ch 1 (Label 2): FRD (+1, -1, -1) / sqrt(3)
/// - Ch 2 (Label 3): BLD (-1, +1, -1) / sqrt(3)
/// - Ch 3 (Label 4): BRU (-1, -1, +1) / sqrt(3)
pub const CAPSULE_DIRS: [Vec3; 4] = [
    Vec3::new(INV_SQRT_3, INV_SQRT_3, INV_SQRT_3),
    Vec3::new(INV_SQRT_3, -INV_SQRT_3, -INV_SQRT_3),
    Vec3::new(-INV_SQRT_3, INV_SQRT_3, -INV_SQRT_3),
    Vec3::new(-INV_SQRT_3, -INV_SQRT_3, INV_SQRT_3),
];

pub const CAPSULE_LABELS: [&str; 4] = ["1: FLU", "2: FRD", "3: BLD", "4: BRU"];

/// Convert dB to linear amplitude.
#[inline]
pub fn db_to_linear(db: f32) -> f32 {
    10.0_f32.powf(db * 0.05)
}

/// Convert 4-channel A-format `[FLU, FRD, BLD, BRU]` to AmbiX B-format (ACN `[W, Y, Z, X]`, SN3D).
///
/// Assumes ideal coincident cardioid capsules:
/// `c_i(u) = 0.5 * (1 + dot(d_i, u))`.
#[inline]
pub fn a_to_b_ambix(a: [f32; 4]) -> [f32; 4] {
    let [flu, frd, bld, bru] = a;
    let w = 0.5 * (flu + frd + bld + bru);
    let y = 0.5 * SQRT_3 * (flu - frd + bld - bru);
    let z = 0.5 * SQRT_3 * (flu - frd - bld + bru);
    let x = 0.5 * SQRT_3 * (flu + frd - bld - bru);
    [w, y, z, x]
}

/// Base quaternion mapping microphone body frame to acoustic world frame for each mount preset.
#[inline]
pub fn mount_quaternion(mount: MountOrientation) -> Quat {
    match mount {
        MountOrientation::Upright => Quat::IDENTITY,
        // Upside down: roll 180 deg around Front (+X) axis so +Z -> -Z and +Y -> -Y.
        MountOrientation::Inverted => Quat::from_rotation_x(PI),
        // End-fire: tilt mic tip (+Z) forward to +X (+90 deg pitch around +Y).
        MountOrientation::EndFire => Quat::from_rotation_y(PI * 0.5),
    }
}

/// Combined rotation quaternion from microphone space into user-aligned acoustic world space.
#[inline]
pub fn total_rotation_quat(
    mount: MountOrientation,
    yaw_deg: f32,
    pitch_deg: f32,
    roll_deg: f32,
) -> Quat {
    let user_rot = Quat::from_rotation_z(yaw_deg.to_radians())
        * Quat::from_rotation_y(pitch_deg.to_radians())
        * Quat::from_rotation_x(roll_deg.to_radians());
    user_rot * mount_quaternion(mount)
}

/// Convert spherical azimuth/elevation angles (degrees) into a unit vector in standard
/// Ambisonic acoustic coordinates (+X Front, +Y Left, +Z Up).
#[inline]
pub fn az_el_to_acoustic_dir(az_deg: f32, el_deg: f32) -> Vec3 {
    let az = az_deg.to_radians();
    let el = el_deg.clamp(-90.0, 90.0).to_radians();
    let cos_el = el.cos();
    Vec3::new(cos_el * az.cos(), cos_el * az.sin(), el.sin())
}

/// Apply 0-latency B-format 3D spatial processing (AmbiX ACN `[W, Y, Z, X]` SN3D):
/// 1. Spatial Null (Anti-Noise Shield): physically cancels a plane wave from `(null_az, null_el)`.
/// 2. Directional Focus (Ambisonic Dominance transform): boosts target direction, attenuates off-axis.
/// 3. Vertical Z-Suppress: attenuates ceiling & desk vertical reflections.
/// 4. Directivity / Vector balance: scales `(X, Y, Z)` vs `W` with loudness compensation.
#[inline]
pub fn apply_b_format_spatial_fx(b: [f32; 4], params: &DspParams) -> [f32; 4] {
    let mut w = b[0];
    let mut v = Vec3::new(b[3], b[1], b[2]); // (X, Y, Z)

    // 1. Spatial Null (Anti-Noise Shield)
    if params.ambi_null_enabled && params.ambi_null_depth > 0.005 {
        let u_null = az_el_to_acoustic_dir(params.ambi_null_az_deg, params.ambi_null_el_deg);
        let k = params.ambi_null_depth.clamp(0.0, 1.0);
        let s_null = 0.5 * (w + v.dot(u_null));
        w -= k * s_null;
        v -= u_null * (k * s_null);
    }

    // 2. Directional Focus (1st-order Ambisonic Dominance transform)
    if params.ambi_focus_enabled && params.ambi_focus_amount > 0.005 {
        let u_focus = az_el_to_acoustic_dir(params.ambi_focus_az_deg, params.ambi_focus_el_deg);
        let lambda = 1.0 + params.ambi_focus_amount.clamp(0.0, 1.0) * 1.6;
        let inv_lambda = 1.0 / lambda;
        let g_plus = 0.5 * (lambda + inv_lambda);
        let g_minus = 0.5 * (lambda - inv_lambda);

        let v_par = v.dot(u_focus);
        let v_perp = v - u_focus * v_par;

        let new_w = (g_plus * w + g_minus * v_par) * inv_lambda;
        let new_v_par = (g_minus * w + g_plus * v_par) * inv_lambda;
        w = new_w;
        v = u_focus * new_v_par + v_perp * inv_lambda;
    }

    // 3. Vertical Z-axis suppression (reduces ceiling & desk bounce)
    if params.ambi_z_suppress > 0.005 {
        v.z *= 1.0 - params.ambi_z_suppress.clamp(0.0, 1.0);
    }

    // 4. Directivity / Vector gain balance (X,Y,Z vs W)
    let vg = params.ambi_vector_gain.clamp(0.5, 1.8);
    if (vg - 1.0).abs() > 0.005 {
        let norm = 1.0 / (0.65 + 0.35 * vg);
        w *= norm;
        v *= vg * norm;
    }

    [w, v.y, v.z, v.x]
}

/// Rotate an AmbiX FOA B-format frame `[W, Y, Z, X]` by `rot`.
#[inline]
pub fn rotate_b_format(b: [f32; 4], rot: Quat) -> [f32; 4] {
    let [w, y, z, x] = b;
    let rotated = rot * Vec3::new(x, y, z);
    [w, rotated.y, rotated.z, rotated.x]
}

/// Return the unit pickup directions `(left_dir, right_dir)` in acoustic space for the current mode.
#[inline]
pub fn virtual_mic_directions(mode: DecodeMode, stereo_angle_deg: f32) -> (Vec3, Vec3) {
    let half_rad = match mode {
        DecodeMode::MidSide => 45.0_f32.to_radians(),
        DecodeMode::XYCardioid | DecodeMode::DualVirtual | DecodeMode::SpatialFocus => {
            (stereo_angle_deg.clamp(10.0, 180.0) * 0.5).to_radians()
        }
    };
    let (s, c) = half_rad.sin_cos();
    // +Y is Left, -Y is Right, +X is Front.
    (Vec3::new(c, s, 0.0), Vec3::new(c, -s, 0.0))
}

/// Compute non-negative L/R spatial focus gains from horizontal DOA `pan_y` (+1=Left, -1=Right).
/// Never flips phase negative, avoiding the hollow cancellation artifacts of over-widened M/S.
#[inline]
pub fn spatial_focus_gains(pan_y: f32, doa_strength: f32, focus_amount: f32) -> [f32; 2] {
    let focus = ((focus_amount - 0.5) * 0.5).clamp(0.0, 1.0);
    let p = (pan_y * doa_strength * focus).clamp(-0.92, 0.92);
    if p >= 0.0 {
        let g_l = 1.0 + 0.15 * p;
        let g_r = (1.0 - p).powf(1.8);
        [g_l, g_r]
    } else {
        let q = -p;
        let g_l = (1.0 - q).powf(1.8);
        let g_r = 1.0 + 0.15 * q;
        [g_l, g_r]
    }
}

/// Decode AmbiX B-format `[W, Y, Z, X]` into 2-channel stereo `[L, R]`
/// with optional Mid-Side `stereo_width` scaling (1.0 = neutral, >1.0 = wider L/R separation).
#[inline]
pub fn decode_b_to_stereo(
    b: [f32; 4],
    mode: DecodeMode,
    stereo_angle_deg: f32,
    directivity: f32,
    stereo_width: f32,
) -> [f32; 2] {
    let [w, y, z, x] = b;
    let xyz = Vec3::new(x, y, z);

    let [l, r] = match mode {
        DecodeMode::MidSide => {
            let alpha = directivity.clamp(0.0, 1.0);
            let mid = (1.0 - alpha) * w + alpha * x;
            let side = y;
            [FRAC_1_SQRT_2 * (mid + side), FRAC_1_SQRT_2 * (mid - side)]
        }
        DecodeMode::XYCardioid | DecodeMode::SpatialFocus => {
            let (l_dir, r_dir) = virtual_mic_directions(mode, stereo_angle_deg);
            let l = 0.5 * (w + xyz.dot(l_dir));
            let r = 0.5 * (w + xyz.dot(r_dir));
            [l, r]
        }
        DecodeMode::DualVirtual => {
            let alpha = directivity.clamp(0.0, 1.0);
            let (l_dir, r_dir) = virtual_mic_directions(mode, stereo_angle_deg);
            let l = (1.0 - alpha) * w + alpha * xyz.dot(l_dir);
            let r = (1.0 - alpha) * w + alpha * xyz.dot(r_dir);
            [l, r]
        }
    };

    if mode == DecodeMode::SpatialFocus {
        return [l, r];
    }

    let width = stereo_width.clamp(0.0, 3.0);
    let mid = 0.5 * (l + r);
    let side = 0.5 * (l - r) * width;
    [mid + side, mid - side]
}

/// Simple first-order DC/high-pass filter (allocation-free).
#[derive(Debug, Clone, Copy, Default)]
pub struct OnePoleHpf {
    prev_x: f32,
    prev_y: f32,
    alpha: f32,
}

impl OnePoleHpf {
    pub fn new(cutoff_hz: f32, sample_rate: f32) -> Self {
        let rc = 1.0 / (2.0 * PI * cutoff_hz.max(1.0));
        let dt = 1.0 / sample_rate.max(1.0);
        let alpha = rc / (rc + dt);
        Self {
            prev_x: 0.0,
            prev_y: 0.0,
            alpha,
        }
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.alpha * (self.prev_y + x - self.prev_x);
        self.prev_x = x;
        self.prev_y = y;
        y
    }
}

/// Gentle soft limiter to prevent harsh digital clipping.
#[inline]
pub fn soft_limit(x: f32) -> f32 {
    let threshold = 0.9;
    let abs_x = x.abs();
    if abs_x <= threshold {
        x
    } else {
        x.signum() * (threshold + (1.0 - threshold) * ((abs_x - threshold) / (1.0 - threshold)).tanh())
    }
}

/// One-pole exponential smoothing coefficient for a given time constant (seconds).
#[inline]
pub fn smooth_coeff(time_sec: f32, sample_rate: f32) -> f32 {
    (1.0 - (-1.0 / (time_sec.max(1e-4) * sample_rate.max(1.0))).exp()).clamp(1e-5, 1.0)
}

/// Real-time Ambisonic DSP processor (zero heap allocations).
pub struct DspProcessor {
    hpf: [OnePoleHpf; 2],
    b_denoiser: BFormatSpectralDenoiser,
    binaural: MonoBinauralSpatializer,
    fx: OutputFxChain,
    last_denoise_status: u8,
    doa_smooth: Vec3,
    energy_smooth: f32,
    doa_alpha: f32,
    focus_gain_smooth: [f32; 2],
    gain_alpha: f32,
    // Parameter smoothers to eliminate zipper noise & toggle pops
    param_alpha: f32,
    sm_initialized: bool,
    trim_gain_sm: [f32; 4],
    yaw_sm: f32,
    pitch_sm: f32,
    roll_sm: f32,
    angle_sm: f32,
    directivity_sm: f32,
    width_sm: f32,
    binaural_mix_sm: f32,
    out_gain_lr_sm: [f32; 2],
}

impl DspProcessor {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(1.0);
        // ~80 ms exponential smoothing time constant for stable, jitter-free DOA tracking.
        let doa_alpha = (1.0 - (-1.0 / (0.08 * sr)).exp()).clamp(1e-5, 0.05);
        // ~25 ms gain smoothing for click-free Spatial Focus panning.
        let gain_alpha = (1.0 - (-1.0 / (0.025 * sr)).exp()).clamp(1e-5, 0.1);
        // ~12 ms parameter smoothing for click-free knob turns & mode toggles.
        let param_alpha = smooth_coeff(0.012, sr);
        Self {
            hpf: [OnePoleHpf::new(80.0, sr), OnePoleHpf::new(80.0, sr)],
            b_denoiser: BFormatSpectralDenoiser::new(sr),
            binaural: MonoBinauralSpatializer::new(sr),
            fx: OutputFxChain::new(sr),
            last_denoise_status: 0,
            doa_smooth: Vec3::ZERO,
            energy_smooth: 0.0,
            doa_alpha,
            focus_gain_smooth: [1.0, 1.0],
            gain_alpha,
            param_alpha,
            sm_initialized: false,
            trim_gain_sm: [1.0; 4],
            yaw_sm: 0.0,
            pitch_sm: 0.0,
            roll_sm: 0.0,
            angle_sm: 90.0,
            directivity_sm: 0.5,
            width_sm: 1.0,
            binaural_mix_sm: 0.0,
            out_gain_lr_sm: [1.0; 2],
        }
    }

    /// Process one up-to-4-channel input sample frame and return 2-channel stereo `[L, R]`.
    #[inline]
    pub fn process_frame(&mut self, input: [f32; 4], params: &DspParams) -> [f32; 2] {
        // 0. Smooth continuous parameters & toggles (snap on first frame for zero startup transient)
        let target_trims = [
            db_to_linear(params.channel_trim_db[0]),
            db_to_linear(params.channel_trim_db[1]),
            db_to_linear(params.channel_trim_db[2]),
            db_to_linear(params.channel_trim_db[3]),
        ];
        let target_bin_mix = if params.mono_spatial_enabled { 1.0 } else { 0.0 };
        let base_out = if params.muted {
            0.0
        } else {
            db_to_linear(params.output_gain_db)
        };
        let target_out_lr = [
            base_out * db_to_linear(params.output_lr_trim_db[0]),
            base_out * db_to_linear(params.output_lr_trim_db[1]),
        ];

        if !self.sm_initialized {
            self.trim_gain_sm = target_trims;
            self.yaw_sm = params.yaw_deg;
            self.pitch_sm = params.pitch_deg;
            self.roll_sm = params.roll_deg;
            self.angle_sm = params.stereo_angle_deg;
            self.directivity_sm = params.directivity;
            self.width_sm = params.stereo_width;
            self.binaural_mix_sm = target_bin_mix;
            self.out_gain_lr_sm = target_out_lr;
            self.sm_initialized = true;
        } else {
            let pa = self.param_alpha;
            for i in 0..4 {
                self.trim_gain_sm[i] += (target_trims[i] - self.trim_gain_sm[i]) * pa;
            }
            self.yaw_sm += (params.yaw_deg - self.yaw_sm) * pa;
            self.pitch_sm += (params.pitch_deg - self.pitch_sm) * pa;
            self.roll_sm += (params.roll_deg - self.roll_sm) * pa;
            self.angle_sm += (params.stereo_angle_deg - self.angle_sm) * pa;
            self.directivity_sm += (params.directivity - self.directivity_sm) * pa;
            self.width_sm += (params.stereo_width - self.width_sm) * pa;
            self.binaural_mix_sm += (target_bin_mix - self.binaural_mix_sm) * pa;
            self.out_gain_lr_sm[0] += (target_out_lr[0] - self.out_gain_lr_sm[0]) * pa;
            self.out_gain_lr_sm[1] += (target_out_lr[1] - self.out_gain_lr_sm[1]) * pa;
        }

        // 1. Per-channel smoothed trim + NaN guard
        let mut trimmed = [0.0_f32; 4];
        for i in 0..4 {
            let s = if input[i].is_finite() { input[i] } else { 0.0 };
            trimmed[i] = s * self.trim_gain_sm[i];
        }

        let mut stereo = match params.input_mode {
            InputMode::Ambisonic4ch => {
                // 2. A-format -> B-format (AmbiX ACN/SN3D)
                let b_raw = a_to_b_ambix(trimmed);

                // 3. Apply mount + smoothed user 3D rotation
                let rot = total_rotation_quat(
                    params.mount,
                    self.yaw_sm,
                    self.pitch_sm,
                    self.roll_sm,
                );
                let b_rot = rotate_b_format(b_raw, rot);
                // 3b. B-Format 4-channel linked stationary denoiser BEFORE DOA & Spatial FX
                // so fan/AC noise never pulls the 3D DOA arrow or Spatial Focus off-target.
                let b_rot = self.b_denoiser.process(
                    b_rot,
                    params.denoise_enabled,
                    params.denoise_strength,
                    params.denoise_max_cut_db,
                    params.denoise_learn_seq,
                );
                let b_rot = apply_b_format_spatial_fx(b_rot, params);

                // 4. Update smoothed pseudo-intensity DOA vector: I = W * (X, Y, Z)
                let intensity = Vec3::new(b_rot[3], b_rot[1], b_rot[2]) * b_rot[0];
                let a = self.doa_alpha;
                self.doa_smooth = self.doa_smooth * (1.0 - a) + intensity * a;
                let inst_energy = b_rot[0] * b_rot[0];
                self.energy_smooth = self.energy_smooth * (1.0 - a) + inst_energy * a;

                // 5. Decode B-format to 2ch stereo
                let mut s = decode_b_to_stereo(
                    b_rot,
                    params.decode_mode,
                    self.angle_sm,
                    self.directivity_sm,
                    self.width_sm,
                );

                // 5b. Smooth non-inverting DOA spatial focus in SpatialFocus mode
                let target_focus_gains = if params.decode_mode == DecodeMode::SpatialFocus {
                    let (doa_dir, doa_strength) = self.doa_telemetry();
                    spatial_focus_gains(doa_dir.y, doa_strength, self.width_sm)
                } else {
                    [1.0, 1.0]
                };
                let ga = self.gain_alpha;
                for ch in 0..2 {
                    self.focus_gain_smooth[ch] =
                        self.focus_gain_smooth[ch] * (1.0 - ga) + target_focus_gains[ch] * ga;
                    s[ch] *= self.focus_gain_smooth[ch];
                }
                s
            }
            InputMode::DirectStereo => {
                // Bypass Ambisonic A->B & 3D decode; pass [Ch 1, Ch 2] straight into 2ch FX chain
                let a = self.doa_alpha;
                self.doa_smooth *= 1.0 - a;
                self.energy_smooth *= 1.0 - a;
                [trimmed[0], trimmed[1]]
            }
            InputMode::DirectMono => {
                // Bypass Ambisonic A->B & 3D decode; duplicate Ch 1 (binaural crossfades below)
                let a = self.doa_alpha;
                self.doa_smooth *= 1.0 - a;
                self.energy_smooth *= 1.0 - a;
                [trimmed[0], trimmed[0]]
            }
        };

        // Smooth click-free crossfade into Mono -> Binaural spatializer when enabled or fading out
        if self.binaural_mix_sm > 1e-4 || params.mono_spatial_enabled {
            let mono_mix = if params.input_mode == InputMode::DirectMono {
                trimmed[0]
            } else {
                0.5 * (stereo[0] + stereo[1])
            };
            let bin = self.binaural.process(
                mono_mix,
                BinauralParams {
                    src_x: params.mono_src_x,
                    src_y: params.mono_src_y,
                    head_x: params.mono_head_x,
                    head_y: params.mono_head_y,
                    head_yaw_deg: params.mono_head_yaw_deg,
                    ear_spacing_m: params.mono_ear_spacing_m,
                    room_amount: params.mono_room_amount,
                },
            );
            let m = self.binaural_mix_sm;
            stereo = [
                stereo[0] * (1.0 - m) + bin[0] * m,
                stereo[1] * (1.0 - m) + bin[1] * m,
            ];
        }

        // 6. Optional 80 Hz HPF -> 2ch Output FX Chain (skip 2ch denoiser in Ambisonic mode
        // because B-Format 4ch linked denoiser already ran before DOA & decoding)
        if params.hpf_enabled {
            stereo[0] = self.hpf[0].process(stereo[0]);
            stereo[1] = self.hpf[1].process(stereo[1]);
        }
        let used_bformat_denoiser = params.input_mode == InputMode::Ambisonic4ch;
        stereo = if used_bformat_denoiser {
            self.fx.process_skip_denoiser(stereo, params)
        } else {
            self.fx.process(stereo, params)
        };
        self.last_denoise_status = if used_bformat_denoiser {
            self.b_denoiser.status_code()
        } else {
            self.fx.denoise_status()
        };

        // 7. Smoothed output gain + L/R trim + mute + soft limiter (with NaN guard)
        let l = stereo[0] * self.out_gain_lr_sm[0];
        let r = stereo[1] * self.out_gain_lr_sm[1];
        stereo[0] = if l.is_finite() { soft_limit(l) } else { 0.0 };
        stereo[1] = if r.is_finite() { soft_limit(r) } else { 0.0 };

        stereo
    }

    /// Current spectral denoiser learning status (0=unlearned, 1..=100=learning%, 101=ready).
    #[inline]
    pub fn denoise_status(&self) -> u8 {
        self.last_denoise_status
    }

    /// Packed live Auto-Tune detected/target MIDI note `(det << 8) | target` (0 = unvoiced).
    #[inline]
    pub fn autotune_note_packed(&self) -> u16 {
        self.fx.autotune_note_packed()
    }

    #[inline]
    pub fn comp_meter(&self) -> (f32, f32) {
        self.fx.comp_meter()
    }

    #[inline]
    pub fn limiter_gr_db(&self) -> f32 {
        self.fx.limiter_gr_db()
    }

    /// Snapshot current smoothed DOA telemetry with a noise-floor gate to prevent jitter in silence.
    pub fn doa_telemetry(&self) -> (Vec3, f32) {
        // Gate out low-level room noise (~ -42 dBFS RMS) so DOA stays calm when nobody is speaking.
        let noise_floor_energy = 6e-5;
        if self.energy_smooth < noise_floor_energy {
            return (Vec3::X, 0.0);
        }
        let len = self.doa_smooth.length();
        if len > 1e-6 {
            let coherence = (len / (self.energy_smooth + 1e-6)).clamp(0.0, 1.0);
            let level_gate = ((self.energy_smooth - noise_floor_energy) / (noise_floor_energy * 8.0))
                .clamp(0.0, 1.0);
            (self.doa_smooth / len, coherence * level_gate)
        } else {
            (Vec3::X, 0.0)
        }
    }
}

/// Synthesize ideal 4-channel A-format capsule samples for a plane wave from `source_dir`
/// (used for unit tests and UI 3D demo simulation).
pub fn simulate_plane_wave(source_dir: Vec3, signal: f32) -> [f32; 4] {
    let dir = source_dir.normalize_or_zero();
    [
        0.5 * (1.0 + CAPSULE_DIRS[0].dot(dir)) * signal,
        0.5 * (1.0 + CAPSULE_DIRS[1].dot(dir)) * signal,
        0.5 * (1.0 + CAPSULE_DIRS[2].dot(dir)) * signal,
        0.5 * (1.0 + CAPSULE_DIRS[3].dot(dir)) * signal,
    ]
}

/// Update telemetry snapshot for demo/testing mode.
pub fn simulate_demo_telemetry(time_sec: f32, params: &DspParams) -> Telemetry {
    let az = time_sec * 0.9;
    let el = (time_sec * 0.45).sin() * 0.45;
    let src_dir = Vec3::new(az.cos() * el.cos(), az.sin() * el.cos(), el.sin()).normalize();

    let sig = 0.65;
    let a = simulate_plane_wave(src_dir, sig);
    let mut trimmed = [0.0_f32; 4];
    for i in 0..4 {
        trimmed[i] = a[i] * db_to_linear(params.channel_trim_db[i]);
    }
    let b = a_to_b_ambix(trimmed);
    let rot = total_rotation_quat(params.mount, params.yaw_deg, params.pitch_deg, params.roll_deg);
    let b_rot = rotate_b_format(b, rot);
    let mut stereo = decode_b_to_stereo(
        b_rot,
        params.decode_mode,
        params.stereo_angle_deg,
        params.directivity,
        params.stereo_width,
    );
    let rotated_doa = (rot * src_dir).normalize_or_zero();
    if params.decode_mode == DecodeMode::SpatialFocus {
        let g = spatial_focus_gains(rotated_doa.y, 0.9, params.stereo_width);
        stereo[0] *= g[0];
        stereo[1] *= g[1];
    }
    let gain = if params.muted {
        0.0
    } else {
        db_to_linear(params.output_gain_db)
    };

    Telemetry {
        input_peaks: [
            trimmed[0].abs().min(1.0),
            trimmed[1].abs().min(1.0),
            trimmed[2].abs().min(1.0),
            trimmed[3].abs().min(1.0),
        ],
        output_peaks: [
            (stereo[0] * gain).abs().min(1.0),
            (stereo[1] * gain).abs().min(1.0),
        ],
        doa_dir: rotated_doa,
        doa_strength: 0.9,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_approx(a: f32, b: f32, eps: f32) {
        assert!(
            (a - b).abs() < eps,
            "expected {b}, got {a} (diff = {})",
            (a - b).abs()
        );
    }

    #[test]
    fn a_to_b_recovers_cardinal_directions() {
        // Sound from +X (Front)
        let b_front = a_to_b_ambix(simulate_plane_wave(Vec3::X, 1.0));
        assert_approx(b_front[0], 1.0, 1e-5); // W
        assert_approx(b_front[1], 0.0, 1e-5); // Y
        assert_approx(b_front[2], 0.0, 1e-5); // Z
        assert_approx(b_front[3], 1.0, 1e-5); // X

        // Sound from +Y (Left)
        let b_left = a_to_b_ambix(simulate_plane_wave(Vec3::Y, 1.0));
        assert_approx(b_left[0], 1.0, 1e-5);
        assert_approx(b_left[1], 1.0, 1e-5);
        assert_approx(b_left[2], 0.0, 1e-5);
        assert_approx(b_left[3], 0.0, 1e-5);

        // Sound from +Z (Up)
        let b_up = a_to_b_ambix(simulate_plane_wave(Vec3::Z, 1.0));
        assert_approx(b_up[0], 1.0, 1e-5);
        assert_approx(b_up[1], 0.0, 1e-5);
        assert_approx(b_up[2], 1.0, 1e-5);
        assert_approx(b_up[3], 0.0, 1e-5);
    }

    #[test]
    fn yaw_rotation_turns_front_into_left() {
        let b_front = a_to_b_ambix(simulate_plane_wave(Vec3::X, 1.0));
        let rot = total_rotation_quat(MountOrientation::Upright, 90.0, 0.0, 0.0);
        let b_rot = rotate_b_format(b_front, rot);

        assert_approx(b_rot[0], 1.0, 1e-5);
        assert_approx(b_rot[1], 1.0, 1e-5); // +Y (Left)
        assert_approx(b_rot[2], 0.0, 1e-5);
        assert_approx(b_rot[3], 0.0, 1e-5);
    }

    #[test]
    fn xy_stereo_pans_left_and_centers_front() {
        let b_front = a_to_b_ambix(simulate_plane_wave(Vec3::X, 1.0));
        let [l_f, r_f] = decode_b_to_stereo(b_front, DecodeMode::XYCardioid, 90.0, 0.5, 1.0);
        assert_approx(l_f, r_f, 1e-5);

        let b_left = a_to_b_ambix(simulate_plane_wave(Vec3::Y, 1.0));
        let [l_l, r_l] = decode_b_to_stereo(b_left, DecodeMode::XYCardioid, 90.0, 0.5, 1.0);
        assert!(l_l > r_l + 0.5, "expected Left ({l_l}) >> Right ({r_l})");
    }

    #[test]
    fn doa_tracks_simulated_source() {
        let mut proc = DspProcessor::new(48_000.0);
        let params = DspParams::default();
        let target = Vec3::new(0.6, 0.8, 0.0).normalize();

        for i in 0..2000 {
            let sig = ((i as f32) * 0.15).sin();
            let frame = simulate_plane_wave(target, sig);
            let _ = proc.process_frame(frame, &params);
        }

        let (doa, strength) = proc.doa_telemetry();
        assert!(strength > 0.5, "expected strong DOA, got {strength}");
        assert!(
            doa.dot(target) > 0.98,
            "expected DOA {doa:?} to align with {target:?}"
        );
    }

    #[test]
    fn spatial_focus_gives_strong_positive_phase_separation() {
        let mut proc = DspProcessor::new(48_000.0);
        let params = DspParams {
            decode_mode: DecodeMode::SpatialFocus,
            stereo_angle_deg: 120.0,
            stereo_width: 2.2,
            hpf_enabled: false,
            ..Default::default()
        };

        let mut peak_l = 0.0_f32;
        let mut peak_r = 0.0_f32;
        for i in 0..8000 {
            let sig = ((i as f32) * 0.12).sin() * 0.5;
            let frame = simulate_plane_wave(Vec3::Y, sig); // Pure Left
            let [l, r] = proc.process_frame(frame, &params);
            if i > 6000 {
                peak_l = peak_l.max(l.abs());
                peak_r = peak_r.max(r.abs());
            }
        }
        assert!(
            peak_l > peak_r * 6.0,
            "expected >15 dB L/R separation, got L={peak_l}, R={peak_r}"
        );
    }

    #[test]
    fn direct_mono_and_stereo_bypass_ambisonic_into_fx_pipeline() {
        let mut proc = DspProcessor::new(48_000.0);

        let stereo_params = DspParams {
            input_mode: InputMode::DirectStereo,
            hpf_enabled: false,
            ..Default::default()
        };
        let out_s = proc.process_frame([0.4, -0.25, 0.9, 0.9], &stereo_params);
        assert_approx(out_s[0], 0.4, 1e-5);
        assert_approx(out_s[1], -0.25, 1e-5);

        let mono_params = DspParams {
            input_mode: InputMode::DirectMono,
            hpf_enabled: false,
            ..Default::default()
        };
        let out_m = proc.process_frame([0.35, -0.8, 0.9, 0.9], &mono_params);
        assert_approx(out_m[0], 0.35, 1e-5);
        assert_approx(out_m[1], 0.35, 1e-5);
    }

    #[test]
    fn b_format_directional_focus_and_spatial_null_behave_accurately() {
        // 1. Directional Focus at Front (+X): Front stays at unity (1.0), Back (-X) strongly attenuated
        let focus_params = DspParams {
            ambi_focus_enabled: true,
            ambi_focus_az_deg: 0.0,
            ambi_focus_el_deg: 0.0,
            ambi_focus_amount: 1.0,
            ..Default::default()
        };
        let b_front = apply_b_format_spatial_fx(a_to_b_ambix(simulate_plane_wave(Vec3::X, 1.0)), &focus_params);
        let b_back = apply_b_format_spatial_fx(a_to_b_ambix(simulate_plane_wave(-Vec3::X, 1.0)), &focus_params);
        assert_approx(b_front[0], 1.0, 1e-4);
        assert!(
            b_back[0] < 0.20,
            "expected rear plane wave attenuated >14 dB, got W={}",
            b_back[0]
        );

        // 2. Spatial Null aimed at Right (-Y, az = -90 deg): Right wave cancels to ~0, Left (+Y) untouched
        let null_params = DspParams {
            ambi_null_enabled: true,
            ambi_null_az_deg: -90.0,
            ambi_null_el_deg: 0.0,
            ambi_null_depth: 1.0,
            ..Default::default()
        };
        let b_noise = apply_b_format_spatial_fx(a_to_b_ambix(simulate_plane_wave(-Vec3::Y, 1.0)), &null_params);
        let b_voice = apply_b_format_spatial_fx(a_to_b_ambix(simulate_plane_wave(Vec3::Y, 1.0)), &null_params);
        assert!(b_noise[0].abs() < 1e-4 && b_noise[1].abs() < 1e-4);
        assert_approx(b_voice[0], 1.0, 1e-4);

        // 3. Z-Suppress removes pure +Z vertical reflection while keeping +X intact
        let z_params = DspParams {
            ambi_z_suppress: 1.0,
            ..Default::default()
        };
        let b_top = apply_b_format_spatial_fx(a_to_b_ambix(simulate_plane_wave(Vec3::Z, 1.0)), &z_params);
        assert!(b_top[2].abs() < 1e-5, "expected Z component zeroed, got {}", b_top[2]);
    }
}
