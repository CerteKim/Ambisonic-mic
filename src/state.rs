use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering};

use glam::Vec3;

use crate::audio::deck::DeckPitchMode;
use crate::dsp::autotune::AutoTuneScale;
use crate::dsp::ducking::DuckingMode;
use crate::dsp::spectrum::SPECTRUM_BANDS;

/// Input signal format fed into the processing pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum InputMode {
    /// 4-channel tetrahedral A-format Ambisonic mic (e.g. Saramonic SR-VRMIC).
    #[default]
    Ambisonic4ch = 0,
    /// Standard 2-channel stereo mic/line input routed directly into the 2ch FX chain.
    DirectStereo = 1,
    /// Standard 1-channel mono mic (Ch 1 duplicated to L/R) routed directly into the 2ch FX chain.
    DirectMono = 2,
}

impl InputMode {
    pub const ALL: [InputMode; 3] = [
        InputMode::Ambisonic4ch,
        InputMode::DirectStereo,
        InputMode::DirectMono,
    ];

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::DirectStereo,
            2 => Self::DirectMono,
            _ => Self::Ambisonic4ch,
        }
    }

    pub fn required_channels(self) -> u16 {
        match self {
            Self::Ambisonic4ch => 4,
            Self::DirectStereo => 2,
            Self::DirectMono => 1,
        }
    }
}

/// Physical mounting orientation of the Saramonic SR-VRMIC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MountOrientation {
    /// Body pointing down, capsules pointing up (standard stand mount).
    Upright = 0,
    /// Hanging upside down from a boom/ceiling.
    Inverted = 1,
    /// Pointed horizontally forward toward the speaker (end-fire).
    EndFire = 2,
}

impl MountOrientation {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Inverted,
            2 => Self::EndFire,
            _ => Self::Upright,
        }
    }
}

/// B-format to 2-channel stereo decoding strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DecodeMode {
    /// Coincident X/Y virtual cardioids.
    XYCardioid = 0,
    /// Mid-Side decoded to stereo (M = Front, S = Left).
    MidSide = 1,
    /// Customizable dual virtual microphones (angle + directivity).
    DualVirtual = 2,
    /// X/Y stereo enhanced with smooth, zero-phase-inversion DOA spatial panning.
    SpatialFocus = 3,
}

impl DecodeMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::MidSide,
            2 => Self::DualVirtual,
            3 => Self::SpatialFocus,
            _ => Self::XYCardioid,
        }
    }
}

/// User-controlled DSP & spatial parameters shared between UI and audio engine.
#[derive(Debug, Clone)]
pub struct DspParams {
    pub input_mode: InputMode,
    pub channel_trim_db: [f32; 4],
    pub mount: MountOrientation,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    // Ambisonic B-Format 3D Spatial FX (pre-decode)
    pub ambi_focus_enabled: bool,
    pub ambi_focus_az_deg: f32,
    pub ambi_focus_el_deg: f32,
    pub ambi_focus_amount: f32,
    pub ambi_null_enabled: bool,
    pub ambi_null_az_deg: f32,
    pub ambi_null_el_deg: f32,
    pub ambi_null_depth: f32,
    pub ambi_z_suppress: f32,
    pub ambi_vector_gain: f32,
    pub decode_mode: DecodeMode,
    /// Included angle between virtual Left and Right mics (degrees).
    pub stereo_angle_deg: f32,
    /// Directivity coefficient alpha in [0.0, 1.0]:
    /// 0.0 = Omni, 0.5 = Cardioid, 0.75 = Supercardioid, 1.0 = Figure-8.
    pub directivity: f32,
    /// Mid-Side stereo separation / width multiplier (1.0 = neutral, >1.0 = wider L/R separation).
    pub stereo_width: f32,
    pub hpf_enabled: bool,
    pub output_gain_db: f32,
    pub output_lr_trim_db: [f32; 2],
    pub muted: bool,
    pub monitor_enabled: bool,
    pub monitor_gain_db: f32,
    // Per-application audio capture (Process Loopback — bypasses mic FX chain)
    pub app_capture_enabled: bool,
    pub app_capture_gain_db: f32,
    pub app_pitch_semi: f32,
    pub app_vocal_remove: f32,
    pub app_route_to_monitor: bool,
    // Mic -> App Audio Sidechain Ducking
    pub duck_enabled: bool,
    pub duck_mode: DuckingMode,
    pub duck_stereo_link: bool,
    pub duck_threshold_db: f32,
    pub duck_depth_db: f32,
    pub duck_release_ms: f32,
    pub duck_freq_hz: f32,
    // Local Music Deck (VirtualDJ-style player — bypasses mic FX chain)
    pub deck_gain_db: f32,
    pub deck_pitch_semi: f32,
    pub deck_vocal_remove: f32,
    pub deck_pitch_mode: DeckPitchMode,
    pub deck_route_to_monitor: bool,
    pub deck_route_to_main: bool,

    // Mono -> Binaural Virtual Stereo Spatializer (configurable ears & source on 2D stage)
    pub mono_spatial_enabled: bool,
    pub mono_src_x: f32,
    pub mono_src_y: f32,
    pub mono_head_x: f32,
    pub mono_head_y: f32,
    pub mono_head_yaw_deg: f32,
    pub mono_ear_spacing_m: f32,
    pub mono_room_amount: f32,

    // 2-channel output FX chain
    pub denoise_enabled: bool,
    pub denoise_strength: f32,
    pub denoise_max_cut_db: f32,
    pub denoise_learn_seq: u32,
    pub gate_enabled: bool,
    pub gate_threshold_db: f32,
    pub dehiss_enabled: bool,
    pub dehiss_threshold_db: f32,
    pub dehiss_reduce_db: f32,
    pub dehiss_freq_hz: f32,
    pub eq_enabled: bool,
    pub eq_low_cut_hz: f32,
    pub eq_low_db: f32,
    pub eq_mid_db: f32,
    pub eq_high_db: f32,
    pub eq_low_freq_hz: f32,
    pub eq_mid_freq_hz: f32,
    pub eq_high_freq_hz: f32,
    pub eq_low_q: f32,
    pub eq_mid_q: f32,
    pub eq_high_q: f32,
    pub eq_high_cut_hz: f32,
    pub deesser_enabled: bool,
    pub deesser_freq_hz: f32,
    pub deesser_threshold_db: f32,
    pub deesser_range_db: f32,
    pub autotune_enabled: bool,
    pub autotune_key: u8,
    pub autotune_scale: AutoTuneScale,
    pub autotune_speed: f32,
    pub autotune_amount: f32,
    pub autotune_mix: f32,
    pub vc_enabled: bool,
    pub vc_pitch_semi: f32,
    pub vc_formant_semi: f32,
    pub vc_robot: bool,
    pub vc_mix: f32,
    pub comp_enabled: bool,
    pub comp_threshold_db: f32,
    pub comp_ratio: f32,
    pub comp_makeup_db: f32,
    pub comp_attack_ms: f32,
    pub comp_release_ms: f32,
    pub comp_knee_db: f32,
    pub comp_mix: f32,
    pub comp_sc_hpf: bool,
    pub exciter_enabled: bool,
    pub exciter_warmth: f32,
    pub exciter_air: f32,
    pub echo_enabled: bool,
    pub echo_time_ms: f32,
    pub echo_feedback: f32,
    pub echo_tone_hz: f32,
    pub echo_wet: f32,
    pub echo_ping_pong: bool,
    pub reverb_enabled: bool,
    pub reverb_wet: f32,
    pub reverb_room_size: f32,
    pub reverb_decay_sec: f32,
    pub reverb_pre_delay_ms: f32,
    pub reverb_damping: f32,
    pub reverb_low_cut_hz: f32,
    pub reverb_high_cut_hz: f32,
    pub reverb_stereo_sep: f32,
    pub limiter_enabled: bool,
    pub limiter_ceiling_db: f32,
    pub limiter_drive_db: f32,
    pub limiter_release_ms: f32,
}

impl Default for DspParams {
    fn default() -> Self {
        Self {
            input_mode: InputMode::Ambisonic4ch,
            channel_trim_db: [0.0; 4],
            mount: MountOrientation::Upright,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            ambi_focus_enabled: false,
            ambi_focus_az_deg: 0.0,
            ambi_focus_el_deg: 0.0,
            ambi_focus_amount: 0.55,
            ambi_null_enabled: false,
            ambi_null_az_deg: 180.0,
            ambi_null_el_deg: 0.0,
            ambi_null_depth: 0.85,
            ambi_z_suppress: 0.0,
            ambi_vector_gain: 1.0,
            decode_mode: DecodeMode::XYCardioid,
            stereo_angle_deg: 90.0,
            directivity: 0.5,
            stereo_width: 1.25,
            hpf_enabled: true,
            output_gain_db: 0.0,
            output_lr_trim_db: [0.0; 2],
            muted: false,
            monitor_enabled: false,
            monitor_gain_db: -6.0,
            app_capture_enabled: false,
            app_capture_gain_db: -6.0,
            app_pitch_semi: 0.0,
            app_vocal_remove: 0.0,
            app_route_to_monitor: false,
            duck_enabled: false,
            duck_mode: DuckingMode::FullBand,
            duck_stereo_link: true,
            duck_threshold_db: -30.0,
            duck_depth_db: 10.0,
            duck_release_ms: 300.0,
            duck_freq_hz: 1000.0,
            deck_gain_db: -6.0,
            deck_pitch_semi: 0.0,
            deck_vocal_remove: 0.0,
            deck_pitch_mode: DeckPitchMode::ResampleMul,
            deck_route_to_monitor: true,
            deck_route_to_main: true,
            mono_spatial_enabled: false,
            mono_src_x: 0.75,
            mono_src_y: 0.0,
            mono_head_x: 0.0,
            mono_head_y: 0.0,
            mono_head_yaw_deg: 0.0,
            mono_ear_spacing_m: 0.18,
            mono_room_amount: 0.20,
            denoise_enabled: false,
            denoise_strength: 0.75,
            denoise_max_cut_db: 18.0,
            denoise_learn_seq: 0,
            gate_enabled: false,
            gate_threshold_db: -45.0,
            dehiss_enabled: false,
            dehiss_threshold_db: -48.0,
            dehiss_reduce_db: 12.0,
            dehiss_freq_hz: 3800.0,
            eq_enabled: false,
            eq_low_cut_hz: 20.0,
            eq_low_db: 0.0,
            eq_mid_db: 0.0,
            eq_high_db: 0.0,
            eq_low_freq_hz: 180.0,
            eq_mid_freq_hz: 1500.0,
            eq_high_freq_hz: 5500.0,
            eq_low_q: 0.71,
            eq_mid_q: 1.0,
            eq_high_q: 0.71,
            eq_high_cut_hz: 20_000.0,
            deesser_enabled: false,
            deesser_freq_hz: 6500.0,
            deesser_threshold_db: -26.0,
            deesser_range_db: 8.0,
            autotune_enabled: false,
            autotune_key: 0,
            autotune_scale: AutoTuneScale::Major,
            autotune_speed: 0.85,
            autotune_amount: 1.0,
            autotune_mix: 1.0,
            vc_enabled: false,
            vc_pitch_semi: 0.0,
            vc_formant_semi: 0.0,
            vc_robot: false,
            vc_mix: 1.0,
            comp_enabled: false,
            comp_threshold_db: -18.0,
            comp_ratio: 3.0,
            comp_makeup_db: 0.0,
            comp_attack_ms: 8.0,
            comp_release_ms: 100.0,
            comp_knee_db: 6.0,
            comp_mix: 1.0,
            comp_sc_hpf: true,
            exciter_enabled: false,
            exciter_warmth: 0.30,
            exciter_air: 0.35,
            echo_enabled: false,
            echo_time_ms: 240.0,
            echo_feedback: 0.35,
            echo_tone_hz: 4500.0,
            echo_wet: 0.22,
            echo_ping_pong: true,
            reverb_enabled: false,
            reverb_wet: 0.25,
            reverb_room_size: 0.60,
            reverb_decay_sec: 1.8,
            reverb_pre_delay_ms: 18.0,
            reverb_damping: 0.45,
            reverb_low_cut_hz: 180.0,
            reverb_high_cut_hz: 8000.0,
            reverb_stereo_sep: 1.2,
            limiter_enabled: false,
            limiter_ceiling_db: -1.0,
            limiter_drive_db: 0.0,
            limiter_release_ms: 80.0,
        }
    }
}

/// Lock-free atomic parameter bank read by the real-time audio callback and written by the UI.
pub struct AtomicDspParams {
    input_mode: AtomicU8,
    channel_trim_db: [AtomicU32; 4],
    mount: AtomicU8,
    yaw_deg: AtomicU32,
    pitch_deg: AtomicU32,
    roll_deg: AtomicU32,
    ambi_focus_enabled: AtomicBool,
    ambi_focus_az_deg: AtomicU32,
    ambi_focus_el_deg: AtomicU32,
    ambi_focus_amount: AtomicU32,
    ambi_null_enabled: AtomicBool,
    ambi_null_az_deg: AtomicU32,
    ambi_null_el_deg: AtomicU32,
    ambi_null_depth: AtomicU32,
    ambi_z_suppress: AtomicU32,
    ambi_vector_gain: AtomicU32,
    decode_mode: AtomicU8,
    stereo_angle_deg: AtomicU32,
    directivity: AtomicU32,
    stereo_width: AtomicU32,
    hpf_enabled: AtomicBool,
    output_gain_db: AtomicU32,
    output_lr_trim_db: [AtomicU32; 2],
    muted: AtomicBool,
    monitor_enabled: AtomicBool,
    monitor_gain_db: AtomicU32,
    app_capture_enabled: AtomicBool,
    app_capture_gain_db: AtomicU32,
    app_pitch_semi: AtomicU32,
    app_vocal_remove: AtomicU32,
    app_route_to_monitor: AtomicBool,
    duck_enabled: AtomicBool,
    duck_mode: AtomicU8,
    duck_stereo_link: AtomicBool,
    duck_threshold_db: AtomicU32,
    duck_depth_db: AtomicU32,
    duck_release_ms: AtomicU32,
    duck_freq_hz: AtomicU32,
    deck_gain_db: AtomicU32,
    deck_pitch_semi: AtomicU32,
    deck_vocal_remove: AtomicU32,
    deck_pitch_mode: AtomicU8,
    deck_route_to_monitor: AtomicBool,
    deck_route_to_main: AtomicBool,
    mono_spatial_enabled: AtomicBool,
    mono_src_x: AtomicU32,
    mono_src_y: AtomicU32,
    mono_head_x: AtomicU32,
    mono_head_y: AtomicU32,
    mono_head_yaw_deg: AtomicU32,
    mono_ear_spacing_m: AtomicU32,
    mono_room_amount: AtomicU32,
    denoise_enabled: AtomicBool,
    denoise_strength: AtomicU32,
    denoise_max_cut_db: AtomicU32,
    denoise_learn_seq: AtomicU32,
    gate_enabled: AtomicBool,
    gate_threshold_db: AtomicU32,
    dehiss_enabled: AtomicBool,
    dehiss_threshold_db: AtomicU32,
    dehiss_reduce_db: AtomicU32,
    dehiss_freq_hz: AtomicU32,
    eq_enabled: AtomicBool,
    eq_low_cut_hz: AtomicU32,
    eq_low_db: AtomicU32,
    eq_mid_db: AtomicU32,
    eq_high_db: AtomicU32,
    eq_low_freq_hz: AtomicU32,
    eq_mid_freq_hz: AtomicU32,
    eq_high_freq_hz: AtomicU32,
    eq_low_q: AtomicU32,
    eq_mid_q: AtomicU32,
    eq_high_q: AtomicU32,
    eq_high_cut_hz: AtomicU32,
    deesser_enabled: AtomicBool,
    deesser_freq_hz: AtomicU32,
    deesser_threshold_db: AtomicU32,
    deesser_range_db: AtomicU32,
    autotune_enabled: AtomicBool,
    autotune_key: AtomicU8,
    autotune_scale: AtomicU8,
    autotune_speed: AtomicU32,
    autotune_amount: AtomicU32,
    autotune_mix: AtomicU32,
    vc_enabled: AtomicBool,
    vc_pitch_semi: AtomicU32,
    vc_formant_semi: AtomicU32,
    vc_robot: AtomicBool,
    vc_mix: AtomicU32,
    comp_enabled: AtomicBool,
    comp_threshold_db: AtomicU32,
    comp_ratio: AtomicU32,
    comp_makeup_db: AtomicU32,
    comp_attack_ms: AtomicU32,
    comp_release_ms: AtomicU32,
    comp_knee_db: AtomicU32,
    comp_mix: AtomicU32,
    comp_sc_hpf: AtomicBool,
    exciter_enabled: AtomicBool,
    exciter_warmth: AtomicU32,
    exciter_air: AtomicU32,
    echo_enabled: AtomicBool,
    echo_time_ms: AtomicU32,
    echo_feedback: AtomicU32,
    echo_tone_hz: AtomicU32,
    echo_wet: AtomicU32,
    echo_ping_pong: AtomicBool,
    reverb_enabled: AtomicBool,
    reverb_wet: AtomicU32,
    reverb_room_size: AtomicU32,
    reverb_decay_sec: AtomicU32,
    reverb_pre_delay_ms: AtomicU32,
    reverb_damping: AtomicU32,
    reverb_low_cut_hz: AtomicU32,
    reverb_high_cut_hz: AtomicU32,
    reverb_stereo_sep: AtomicU32,
    limiter_enabled: AtomicBool,
    limiter_ceiling_db: AtomicU32,
    limiter_drive_db: AtomicU32,
    limiter_release_ms: AtomicU32,
}

impl AtomicDspParams {
    pub fn new(params: &DspParams) -> Self {
        Self {
            input_mode: AtomicU8::new(params.input_mode as u8),
            channel_trim_db: [
                AtomicU32::new(params.channel_trim_db[0].to_bits()),
                AtomicU32::new(params.channel_trim_db[1].to_bits()),
                AtomicU32::new(params.channel_trim_db[2].to_bits()),
                AtomicU32::new(params.channel_trim_db[3].to_bits()),
            ],
            mount: AtomicU8::new(params.mount as u8),
            yaw_deg: AtomicU32::new(params.yaw_deg.to_bits()),
            pitch_deg: AtomicU32::new(params.pitch_deg.to_bits()),
            roll_deg: AtomicU32::new(params.roll_deg.to_bits()),
            ambi_focus_enabled: AtomicBool::new(params.ambi_focus_enabled),
            ambi_focus_az_deg: AtomicU32::new(params.ambi_focus_az_deg.to_bits()),
            ambi_focus_el_deg: AtomicU32::new(params.ambi_focus_el_deg.to_bits()),
            ambi_focus_amount: AtomicU32::new(params.ambi_focus_amount.to_bits()),
            ambi_null_enabled: AtomicBool::new(params.ambi_null_enabled),
            ambi_null_az_deg: AtomicU32::new(params.ambi_null_az_deg.to_bits()),
            ambi_null_el_deg: AtomicU32::new(params.ambi_null_el_deg.to_bits()),
            ambi_null_depth: AtomicU32::new(params.ambi_null_depth.to_bits()),
            ambi_z_suppress: AtomicU32::new(params.ambi_z_suppress.to_bits()),
            ambi_vector_gain: AtomicU32::new(params.ambi_vector_gain.to_bits()),
            decode_mode: AtomicU8::new(params.decode_mode as u8),
            stereo_angle_deg: AtomicU32::new(params.stereo_angle_deg.to_bits()),
            directivity: AtomicU32::new(params.directivity.to_bits()),
            stereo_width: AtomicU32::new(params.stereo_width.to_bits()),
            hpf_enabled: AtomicBool::new(params.hpf_enabled),
            output_gain_db: AtomicU32::new(params.output_gain_db.to_bits()),
            output_lr_trim_db: [
                AtomicU32::new(params.output_lr_trim_db[0].to_bits()),
                AtomicU32::new(params.output_lr_trim_db[1].to_bits()),
            ],
            muted: AtomicBool::new(params.muted),
            monitor_enabled: AtomicBool::new(params.monitor_enabled),
            monitor_gain_db: AtomicU32::new(params.monitor_gain_db.to_bits()),
            app_capture_enabled: AtomicBool::new(params.app_capture_enabled),
            app_capture_gain_db: AtomicU32::new(params.app_capture_gain_db.to_bits()),
            app_pitch_semi: AtomicU32::new(params.app_pitch_semi.to_bits()),
            app_vocal_remove: AtomicU32::new(params.app_vocal_remove.to_bits()),
            app_route_to_monitor: AtomicBool::new(params.app_route_to_monitor),
            duck_enabled: AtomicBool::new(params.duck_enabled),
            duck_mode: AtomicU8::new(params.duck_mode as u8),
            duck_stereo_link: AtomicBool::new(params.duck_stereo_link),
            duck_threshold_db: AtomicU32::new(params.duck_threshold_db.to_bits()),
            duck_depth_db: AtomicU32::new(params.duck_depth_db.to_bits()),
            duck_release_ms: AtomicU32::new(params.duck_release_ms.to_bits()),
            duck_freq_hz: AtomicU32::new(params.duck_freq_hz.to_bits()),
            deck_gain_db: AtomicU32::new(params.deck_gain_db.to_bits()),
            deck_pitch_semi: AtomicU32::new(params.deck_pitch_semi.to_bits()),
            deck_vocal_remove: AtomicU32::new(params.deck_vocal_remove.to_bits()),
            deck_pitch_mode: AtomicU8::new(params.deck_pitch_mode as u8),
            deck_route_to_monitor: AtomicBool::new(params.deck_route_to_monitor),
            deck_route_to_main: AtomicBool::new(params.deck_route_to_main),
            mono_spatial_enabled: AtomicBool::new(params.mono_spatial_enabled),
            mono_src_x: AtomicU32::new(params.mono_src_x.to_bits()),
            mono_src_y: AtomicU32::new(params.mono_src_y.to_bits()),
            mono_head_x: AtomicU32::new(params.mono_head_x.to_bits()),
            mono_head_y: AtomicU32::new(params.mono_head_y.to_bits()),
            mono_head_yaw_deg: AtomicU32::new(params.mono_head_yaw_deg.to_bits()),
            mono_ear_spacing_m: AtomicU32::new(params.mono_ear_spacing_m.to_bits()),
            mono_room_amount: AtomicU32::new(params.mono_room_amount.to_bits()),
            denoise_enabled: AtomicBool::new(params.denoise_enabled),
            denoise_strength: AtomicU32::new(params.denoise_strength.to_bits()),
            denoise_max_cut_db: AtomicU32::new(params.denoise_max_cut_db.to_bits()),
            denoise_learn_seq: AtomicU32::new(params.denoise_learn_seq),
            gate_enabled: AtomicBool::new(params.gate_enabled),
            gate_threshold_db: AtomicU32::new(params.gate_threshold_db.to_bits()),
            dehiss_enabled: AtomicBool::new(params.dehiss_enabled),
            dehiss_threshold_db: AtomicU32::new(params.dehiss_threshold_db.to_bits()),
            dehiss_reduce_db: AtomicU32::new(params.dehiss_reduce_db.to_bits()),
            dehiss_freq_hz: AtomicU32::new(params.dehiss_freq_hz.to_bits()),
            eq_enabled: AtomicBool::new(params.eq_enabled),
            eq_low_cut_hz: AtomicU32::new(params.eq_low_cut_hz.to_bits()),
            eq_low_db: AtomicU32::new(params.eq_low_db.to_bits()),
            eq_mid_db: AtomicU32::new(params.eq_mid_db.to_bits()),
            eq_high_db: AtomicU32::new(params.eq_high_db.to_bits()),
            eq_low_freq_hz: AtomicU32::new(params.eq_low_freq_hz.to_bits()),
            eq_mid_freq_hz: AtomicU32::new(params.eq_mid_freq_hz.to_bits()),
            eq_high_freq_hz: AtomicU32::new(params.eq_high_freq_hz.to_bits()),
            eq_low_q: AtomicU32::new(params.eq_low_q.to_bits()),
            eq_mid_q: AtomicU32::new(params.eq_mid_q.to_bits()),
            eq_high_q: AtomicU32::new(params.eq_high_q.to_bits()),
            eq_high_cut_hz: AtomicU32::new(params.eq_high_cut_hz.to_bits()),
            deesser_enabled: AtomicBool::new(params.deesser_enabled),
            deesser_freq_hz: AtomicU32::new(params.deesser_freq_hz.to_bits()),
            deesser_threshold_db: AtomicU32::new(params.deesser_threshold_db.to_bits()),
            deesser_range_db: AtomicU32::new(params.deesser_range_db.to_bits()),
            autotune_enabled: AtomicBool::new(params.autotune_enabled),
            autotune_key: AtomicU8::new(params.autotune_key),
            autotune_scale: AtomicU8::new(params.autotune_scale as u8),
            autotune_speed: AtomicU32::new(params.autotune_speed.to_bits()),
            autotune_amount: AtomicU32::new(params.autotune_amount.to_bits()),
            autotune_mix: AtomicU32::new(params.autotune_mix.to_bits()),
            vc_enabled: AtomicBool::new(params.vc_enabled),
            vc_pitch_semi: AtomicU32::new(params.vc_pitch_semi.to_bits()),
            vc_formant_semi: AtomicU32::new(params.vc_formant_semi.to_bits()),
            vc_robot: AtomicBool::new(params.vc_robot),
            vc_mix: AtomicU32::new(params.vc_mix.to_bits()),
            comp_enabled: AtomicBool::new(params.comp_enabled),
            comp_threshold_db: AtomicU32::new(params.comp_threshold_db.to_bits()),
            comp_ratio: AtomicU32::new(params.comp_ratio.to_bits()),
            comp_makeup_db: AtomicU32::new(params.comp_makeup_db.to_bits()),
            comp_attack_ms: AtomicU32::new(params.comp_attack_ms.to_bits()),
            comp_release_ms: AtomicU32::new(params.comp_release_ms.to_bits()),
            comp_knee_db: AtomicU32::new(params.comp_knee_db.to_bits()),
            comp_mix: AtomicU32::new(params.comp_mix.to_bits()),
            comp_sc_hpf: AtomicBool::new(params.comp_sc_hpf),
            exciter_enabled: AtomicBool::new(params.exciter_enabled),
            exciter_warmth: AtomicU32::new(params.exciter_warmth.to_bits()),
            exciter_air: AtomicU32::new(params.exciter_air.to_bits()),
            echo_enabled: AtomicBool::new(params.echo_enabled),
            echo_time_ms: AtomicU32::new(params.echo_time_ms.to_bits()),
            echo_feedback: AtomicU32::new(params.echo_feedback.to_bits()),
            echo_tone_hz: AtomicU32::new(params.echo_tone_hz.to_bits()),
            echo_wet: AtomicU32::new(params.echo_wet.to_bits()),
            echo_ping_pong: AtomicBool::new(params.echo_ping_pong),
            reverb_enabled: AtomicBool::new(params.reverb_enabled),
            reverb_wet: AtomicU32::new(params.reverb_wet.to_bits()),
            reverb_room_size: AtomicU32::new(params.reverb_room_size.to_bits()),
            reverb_decay_sec: AtomicU32::new(params.reverb_decay_sec.to_bits()),
            reverb_pre_delay_ms: AtomicU32::new(params.reverb_pre_delay_ms.to_bits()),
            reverb_damping: AtomicU32::new(params.reverb_damping.to_bits()),
            reverb_low_cut_hz: AtomicU32::new(params.reverb_low_cut_hz.to_bits()),
            reverb_high_cut_hz: AtomicU32::new(params.reverb_high_cut_hz.to_bits()),
            reverb_stereo_sep: AtomicU32::new(params.reverb_stereo_sep.to_bits()),
            limiter_enabled: AtomicBool::new(params.limiter_enabled),
            limiter_ceiling_db: AtomicU32::new(params.limiter_ceiling_db.to_bits()),
            limiter_drive_db: AtomicU32::new(params.limiter_drive_db.to_bits()),
            limiter_release_ms: AtomicU32::new(params.limiter_release_ms.to_bits()),
        }
    }

    /// Write latest UI parameters (lock-free).
    pub fn store(&self, p: &DspParams) {
        self.input_mode.store(p.input_mode as u8, Ordering::Relaxed);
        for i in 0..4 {
            self.channel_trim_db[i].store(p.channel_trim_db[i].to_bits(), Ordering::Relaxed);
        }
        self.mount.store(p.mount as u8, Ordering::Relaxed);
        self.yaw_deg.store(p.yaw_deg.to_bits(), Ordering::Relaxed);
        self.pitch_deg.store(p.pitch_deg.to_bits(), Ordering::Relaxed);
        self.roll_deg.store(p.roll_deg.to_bits(), Ordering::Relaxed);
        self.ambi_focus_enabled
            .store(p.ambi_focus_enabled, Ordering::Relaxed);
        self.ambi_focus_az_deg
            .store(p.ambi_focus_az_deg.to_bits(), Ordering::Relaxed);
        self.ambi_focus_el_deg
            .store(p.ambi_focus_el_deg.to_bits(), Ordering::Relaxed);
        self.ambi_focus_amount
            .store(p.ambi_focus_amount.to_bits(), Ordering::Relaxed);
        self.ambi_null_enabled
            .store(p.ambi_null_enabled, Ordering::Relaxed);
        self.ambi_null_az_deg
            .store(p.ambi_null_az_deg.to_bits(), Ordering::Relaxed);
        self.ambi_null_el_deg
            .store(p.ambi_null_el_deg.to_bits(), Ordering::Relaxed);
        self.ambi_null_depth
            .store(p.ambi_null_depth.to_bits(), Ordering::Relaxed);
        self.ambi_z_suppress
            .store(p.ambi_z_suppress.to_bits(), Ordering::Relaxed);
        self.ambi_vector_gain
            .store(p.ambi_vector_gain.to_bits(), Ordering::Relaxed);
        self.decode_mode.store(p.decode_mode as u8, Ordering::Relaxed);
        self.stereo_angle_deg
            .store(p.stereo_angle_deg.to_bits(), Ordering::Relaxed);
        self.directivity
            .store(p.directivity.to_bits(), Ordering::Relaxed);
        self.stereo_width
            .store(p.stereo_width.to_bits(), Ordering::Relaxed);
        self.hpf_enabled.store(p.hpf_enabled, Ordering::Relaxed);
        self.output_gain_db
            .store(p.output_gain_db.to_bits(), Ordering::Relaxed);
        self.output_lr_trim_db[0].store(p.output_lr_trim_db[0].to_bits(), Ordering::Relaxed);
        self.output_lr_trim_db[1].store(p.output_lr_trim_db[1].to_bits(), Ordering::Relaxed);
        self.muted.store(p.muted, Ordering::Relaxed);
        self.monitor_enabled
            .store(p.monitor_enabled, Ordering::Relaxed);
        self.monitor_gain_db
            .store(p.monitor_gain_db.to_bits(), Ordering::Relaxed);
        self.app_capture_enabled
            .store(p.app_capture_enabled, Ordering::Relaxed);
        self.app_capture_gain_db
            .store(p.app_capture_gain_db.to_bits(), Ordering::Relaxed);
        self.app_pitch_semi
            .store(p.app_pitch_semi.to_bits(), Ordering::Relaxed);
        self.app_vocal_remove
            .store(p.app_vocal_remove.to_bits(), Ordering::Relaxed);
        self.app_route_to_monitor
            .store(p.app_route_to_monitor, Ordering::Relaxed);
        self.duck_enabled.store(p.duck_enabled, Ordering::Relaxed);
        self.duck_mode.store(p.duck_mode as u8, Ordering::Relaxed);
        self.duck_stereo_link
            .store(p.duck_stereo_link, Ordering::Relaxed);
        self.duck_threshold_db
            .store(p.duck_threshold_db.to_bits(), Ordering::Relaxed);
        self.duck_depth_db
            .store(p.duck_depth_db.to_bits(), Ordering::Relaxed);
        self.duck_release_ms
            .store(p.duck_release_ms.to_bits(), Ordering::Relaxed);
        self.duck_freq_hz
            .store(p.duck_freq_hz.to_bits(), Ordering::Relaxed);
        self.deck_gain_db
            .store(p.deck_gain_db.to_bits(), Ordering::Relaxed);
        self.deck_pitch_semi
            .store(p.deck_pitch_semi.to_bits(), Ordering::Relaxed);
        self.deck_vocal_remove
            .store(p.deck_vocal_remove.to_bits(), Ordering::Relaxed);
        self.deck_pitch_mode
            .store(p.deck_pitch_mode as u8, Ordering::Relaxed);
        self.deck_route_to_monitor
            .store(p.deck_route_to_monitor, Ordering::Relaxed);
        self.deck_route_to_main
            .store(p.deck_route_to_main, Ordering::Relaxed);
        self.mono_spatial_enabled
            .store(p.mono_spatial_enabled, Ordering::Relaxed);
        self.mono_src_x
            .store(p.mono_src_x.to_bits(), Ordering::Relaxed);
        self.mono_src_y
            .store(p.mono_src_y.to_bits(), Ordering::Relaxed);
        self.mono_head_x
            .store(p.mono_head_x.to_bits(), Ordering::Relaxed);
        self.mono_head_y
            .store(p.mono_head_y.to_bits(), Ordering::Relaxed);
        self.mono_head_yaw_deg
            .store(p.mono_head_yaw_deg.to_bits(), Ordering::Relaxed);
        self.mono_ear_spacing_m
            .store(p.mono_ear_spacing_m.to_bits(), Ordering::Relaxed);
        self.mono_room_amount
            .store(p.mono_room_amount.to_bits(), Ordering::Relaxed);
        self.denoise_enabled
            .store(p.denoise_enabled, Ordering::Relaxed);
        self.denoise_strength
            .store(p.denoise_strength.to_bits(), Ordering::Relaxed);
        self.denoise_max_cut_db
            .store(p.denoise_max_cut_db.to_bits(), Ordering::Relaxed);
        self.denoise_learn_seq
            .store(p.denoise_learn_seq, Ordering::Relaxed);
        self.gate_enabled.store(p.gate_enabled, Ordering::Relaxed);
        self.gate_threshold_db
            .store(p.gate_threshold_db.to_bits(), Ordering::Relaxed);
        self.dehiss_enabled
            .store(p.dehiss_enabled, Ordering::Relaxed);
        self.dehiss_threshold_db
            .store(p.dehiss_threshold_db.to_bits(), Ordering::Relaxed);
        self.dehiss_reduce_db
            .store(p.dehiss_reduce_db.to_bits(), Ordering::Relaxed);
        self.dehiss_freq_hz
            .store(p.dehiss_freq_hz.to_bits(), Ordering::Relaxed);
        self.eq_enabled.store(p.eq_enabled, Ordering::Relaxed);
        self.eq_low_cut_hz
            .store(p.eq_low_cut_hz.to_bits(), Ordering::Relaxed);
        self.eq_low_db.store(p.eq_low_db.to_bits(), Ordering::Relaxed);
        self.eq_mid_db.store(p.eq_mid_db.to_bits(), Ordering::Relaxed);
        self.eq_high_db.store(p.eq_high_db.to_bits(), Ordering::Relaxed);
        self.eq_low_freq_hz
            .store(p.eq_low_freq_hz.to_bits(), Ordering::Relaxed);
        self.eq_mid_freq_hz
            .store(p.eq_mid_freq_hz.to_bits(), Ordering::Relaxed);
        self.eq_high_freq_hz
            .store(p.eq_high_freq_hz.to_bits(), Ordering::Relaxed);
        self.eq_low_q.store(p.eq_low_q.to_bits(), Ordering::Relaxed);
        self.eq_mid_q.store(p.eq_mid_q.to_bits(), Ordering::Relaxed);
        self.eq_high_q
            .store(p.eq_high_q.to_bits(), Ordering::Relaxed);
        self.eq_high_cut_hz
            .store(p.eq_high_cut_hz.to_bits(), Ordering::Relaxed);
        self.deesser_enabled
            .store(p.deesser_enabled, Ordering::Relaxed);
        self.deesser_freq_hz
            .store(p.deesser_freq_hz.to_bits(), Ordering::Relaxed);
        self.deesser_threshold_db
            .store(p.deesser_threshold_db.to_bits(), Ordering::Relaxed);
        self.deesser_range_db
            .store(p.deesser_range_db.to_bits(), Ordering::Relaxed);
        self.autotune_enabled
            .store(p.autotune_enabled, Ordering::Relaxed);
        self.autotune_key
            .store(p.autotune_key % 12, Ordering::Relaxed);
        self.autotune_scale
            .store(p.autotune_scale as u8, Ordering::Relaxed);
        self.autotune_speed
            .store(p.autotune_speed.to_bits(), Ordering::Relaxed);
        self.autotune_amount
            .store(p.autotune_amount.to_bits(), Ordering::Relaxed);
        self.autotune_mix
            .store(p.autotune_mix.to_bits(), Ordering::Relaxed);
        self.vc_enabled.store(p.vc_enabled, Ordering::Relaxed);
        self.vc_pitch_semi
            .store(p.vc_pitch_semi.to_bits(), Ordering::Relaxed);
        self.vc_formant_semi
            .store(p.vc_formant_semi.to_bits(), Ordering::Relaxed);
        self.vc_robot.store(p.vc_robot, Ordering::Relaxed);
        self.vc_mix.store(p.vc_mix.to_bits(), Ordering::Relaxed);
        self.comp_enabled.store(p.comp_enabled, Ordering::Relaxed);
        self.comp_threshold_db
            .store(p.comp_threshold_db.to_bits(), Ordering::Relaxed);
        self.comp_ratio.store(p.comp_ratio.to_bits(), Ordering::Relaxed);
        self.comp_makeup_db
            .store(p.comp_makeup_db.to_bits(), Ordering::Relaxed);
        self.comp_attack_ms
            .store(p.comp_attack_ms.to_bits(), Ordering::Relaxed);
        self.comp_release_ms
            .store(p.comp_release_ms.to_bits(), Ordering::Relaxed);
        self.comp_knee_db
            .store(p.comp_knee_db.to_bits(), Ordering::Relaxed);
        self.comp_mix
            .store(p.comp_mix.to_bits(), Ordering::Relaxed);
        self.comp_sc_hpf
            .store(p.comp_sc_hpf, Ordering::Relaxed);
        self.exciter_enabled
            .store(p.exciter_enabled, Ordering::Relaxed);
        self.exciter_warmth
            .store(p.exciter_warmth.to_bits(), Ordering::Relaxed);
        self.exciter_air
            .store(p.exciter_air.to_bits(), Ordering::Relaxed);
        self.echo_enabled.store(p.echo_enabled, Ordering::Relaxed);
        self.echo_time_ms
            .store(p.echo_time_ms.to_bits(), Ordering::Relaxed);
        self.echo_feedback
            .store(p.echo_feedback.to_bits(), Ordering::Relaxed);
        self.echo_tone_hz
            .store(p.echo_tone_hz.to_bits(), Ordering::Relaxed);
        self.echo_wet.store(p.echo_wet.to_bits(), Ordering::Relaxed);
        self.echo_ping_pong
            .store(p.echo_ping_pong, Ordering::Relaxed);
        self.reverb_enabled.store(p.reverb_enabled, Ordering::Relaxed);
        self.reverb_wet.store(p.reverb_wet.to_bits(), Ordering::Relaxed);
        self.reverb_room_size
            .store(p.reverb_room_size.to_bits(), Ordering::Relaxed);
        self.reverb_decay_sec
            .store(p.reverb_decay_sec.to_bits(), Ordering::Relaxed);
        self.reverb_pre_delay_ms
            .store(p.reverb_pre_delay_ms.to_bits(), Ordering::Relaxed);
        self.reverb_damping
            .store(p.reverb_damping.to_bits(), Ordering::Relaxed);
        self.reverb_low_cut_hz
            .store(p.reverb_low_cut_hz.to_bits(), Ordering::Relaxed);
        self.reverb_high_cut_hz
            .store(p.reverb_high_cut_hz.to_bits(), Ordering::Relaxed);
        self.reverb_stereo_sep
            .store(p.reverb_stereo_sep.to_bits(), Ordering::Relaxed);
        self.limiter_enabled
            .store(p.limiter_enabled, Ordering::Relaxed);
        self.limiter_ceiling_db
            .store(p.limiter_ceiling_db.to_bits(), Ordering::Relaxed);
        self.limiter_drive_db
            .store(p.limiter_drive_db.to_bits(), Ordering::Relaxed);
        self.limiter_release_ms
            .store(p.limiter_release_ms.to_bits(), Ordering::Relaxed);
    }

    /// Snapshot parameters inside the real-time audio callback (wait-free, zero allocations).
    #[inline]
    pub fn load(&self) -> DspParams {
        DspParams {
            input_mode: InputMode::from_u8(self.input_mode.load(Ordering::Relaxed)),
            channel_trim_db: [
                f32::from_bits(self.channel_trim_db[0].load(Ordering::Relaxed)),
                f32::from_bits(self.channel_trim_db[1].load(Ordering::Relaxed)),
                f32::from_bits(self.channel_trim_db[2].load(Ordering::Relaxed)),
                f32::from_bits(self.channel_trim_db[3].load(Ordering::Relaxed)),
            ],
            mount: MountOrientation::from_u8(self.mount.load(Ordering::Relaxed)),
            yaw_deg: f32::from_bits(self.yaw_deg.load(Ordering::Relaxed)),
            pitch_deg: f32::from_bits(self.pitch_deg.load(Ordering::Relaxed)),
            roll_deg: f32::from_bits(self.roll_deg.load(Ordering::Relaxed)),
            ambi_focus_enabled: self.ambi_focus_enabled.load(Ordering::Relaxed),
            ambi_focus_az_deg: f32::from_bits(self.ambi_focus_az_deg.load(Ordering::Relaxed)),
            ambi_focus_el_deg: f32::from_bits(self.ambi_focus_el_deg.load(Ordering::Relaxed)),
            ambi_focus_amount: f32::from_bits(self.ambi_focus_amount.load(Ordering::Relaxed)),
            ambi_null_enabled: self.ambi_null_enabled.load(Ordering::Relaxed),
            ambi_null_az_deg: f32::from_bits(self.ambi_null_az_deg.load(Ordering::Relaxed)),
            ambi_null_el_deg: f32::from_bits(self.ambi_null_el_deg.load(Ordering::Relaxed)),
            ambi_null_depth: f32::from_bits(self.ambi_null_depth.load(Ordering::Relaxed)),
            ambi_z_suppress: f32::from_bits(self.ambi_z_suppress.load(Ordering::Relaxed)),
            ambi_vector_gain: f32::from_bits(self.ambi_vector_gain.load(Ordering::Relaxed)),
            decode_mode: DecodeMode::from_u8(self.decode_mode.load(Ordering::Relaxed)),
            stereo_angle_deg: f32::from_bits(self.stereo_angle_deg.load(Ordering::Relaxed)),
            directivity: f32::from_bits(self.directivity.load(Ordering::Relaxed)),
            stereo_width: f32::from_bits(self.stereo_width.load(Ordering::Relaxed)),
            hpf_enabled: self.hpf_enabled.load(Ordering::Relaxed),
            output_gain_db: f32::from_bits(self.output_gain_db.load(Ordering::Relaxed)),
            output_lr_trim_db: [
                f32::from_bits(self.output_lr_trim_db[0].load(Ordering::Relaxed)),
                f32::from_bits(self.output_lr_trim_db[1].load(Ordering::Relaxed)),
            ],
            muted: self.muted.load(Ordering::Relaxed),
            monitor_enabled: self.monitor_enabled.load(Ordering::Relaxed),
            monitor_gain_db: f32::from_bits(self.monitor_gain_db.load(Ordering::Relaxed)),
            app_capture_enabled: self.app_capture_enabled.load(Ordering::Relaxed),
            app_capture_gain_db: f32::from_bits(self.app_capture_gain_db.load(Ordering::Relaxed)),
            app_pitch_semi: f32::from_bits(self.app_pitch_semi.load(Ordering::Relaxed)),
            app_vocal_remove: f32::from_bits(self.app_vocal_remove.load(Ordering::Relaxed)),
            app_route_to_monitor: self.app_route_to_monitor.load(Ordering::Relaxed),
            duck_enabled: self.duck_enabled.load(Ordering::Relaxed),
            duck_mode: DuckingMode::from_u8(self.duck_mode.load(Ordering::Relaxed)),
            duck_stereo_link: self.duck_stereo_link.load(Ordering::Relaxed),
            duck_threshold_db: f32::from_bits(self.duck_threshold_db.load(Ordering::Relaxed)),
            duck_depth_db: f32::from_bits(self.duck_depth_db.load(Ordering::Relaxed)),
            duck_release_ms: f32::from_bits(self.duck_release_ms.load(Ordering::Relaxed)),
            duck_freq_hz: f32::from_bits(self.duck_freq_hz.load(Ordering::Relaxed)),
            deck_gain_db: f32::from_bits(self.deck_gain_db.load(Ordering::Relaxed)),
            deck_pitch_semi: f32::from_bits(self.deck_pitch_semi.load(Ordering::Relaxed)),
            deck_vocal_remove: f32::from_bits(self.deck_vocal_remove.load(Ordering::Relaxed)),
            deck_pitch_mode: DeckPitchMode::from_u8(self.deck_pitch_mode.load(Ordering::Relaxed)),
            deck_route_to_monitor: self.deck_route_to_monitor.load(Ordering::Relaxed),
            deck_route_to_main: self.deck_route_to_main.load(Ordering::Relaxed),
            mono_spatial_enabled: self.mono_spatial_enabled.load(Ordering::Relaxed),
            mono_src_x: f32::from_bits(self.mono_src_x.load(Ordering::Relaxed)),
            mono_src_y: f32::from_bits(self.mono_src_y.load(Ordering::Relaxed)),
            mono_head_x: f32::from_bits(self.mono_head_x.load(Ordering::Relaxed)),
            mono_head_y: f32::from_bits(self.mono_head_y.load(Ordering::Relaxed)),
            mono_head_yaw_deg: f32::from_bits(self.mono_head_yaw_deg.load(Ordering::Relaxed)),
            mono_ear_spacing_m: f32::from_bits(self.mono_ear_spacing_m.load(Ordering::Relaxed)),
            mono_room_amount: f32::from_bits(self.mono_room_amount.load(Ordering::Relaxed)),
            denoise_enabled: self.denoise_enabled.load(Ordering::Relaxed),
            denoise_strength: f32::from_bits(self.denoise_strength.load(Ordering::Relaxed)),
            denoise_max_cut_db: f32::from_bits(self.denoise_max_cut_db.load(Ordering::Relaxed)),
            denoise_learn_seq: self.denoise_learn_seq.load(Ordering::Relaxed),
            gate_enabled: self.gate_enabled.load(Ordering::Relaxed),
            gate_threshold_db: f32::from_bits(self.gate_threshold_db.load(Ordering::Relaxed)),
            dehiss_enabled: self.dehiss_enabled.load(Ordering::Relaxed),
            dehiss_threshold_db: f32::from_bits(self.dehiss_threshold_db.load(Ordering::Relaxed)),
            dehiss_reduce_db: f32::from_bits(self.dehiss_reduce_db.load(Ordering::Relaxed)),
            dehiss_freq_hz: f32::from_bits(self.dehiss_freq_hz.load(Ordering::Relaxed)),
            eq_enabled: self.eq_enabled.load(Ordering::Relaxed),
            eq_low_cut_hz: f32::from_bits(self.eq_low_cut_hz.load(Ordering::Relaxed)),
            eq_low_db: f32::from_bits(self.eq_low_db.load(Ordering::Relaxed)),
            eq_mid_db: f32::from_bits(self.eq_mid_db.load(Ordering::Relaxed)),
            eq_high_db: f32::from_bits(self.eq_high_db.load(Ordering::Relaxed)),
            eq_low_freq_hz: f32::from_bits(self.eq_low_freq_hz.load(Ordering::Relaxed)),
            eq_mid_freq_hz: f32::from_bits(self.eq_mid_freq_hz.load(Ordering::Relaxed)),
            eq_high_freq_hz: f32::from_bits(self.eq_high_freq_hz.load(Ordering::Relaxed)),
            eq_low_q: f32::from_bits(self.eq_low_q.load(Ordering::Relaxed)),
            eq_mid_q: f32::from_bits(self.eq_mid_q.load(Ordering::Relaxed)),
            eq_high_q: f32::from_bits(self.eq_high_q.load(Ordering::Relaxed)),
            eq_high_cut_hz: f32::from_bits(self.eq_high_cut_hz.load(Ordering::Relaxed)),
            deesser_enabled: self.deesser_enabled.load(Ordering::Relaxed),
            deesser_freq_hz: f32::from_bits(self.deesser_freq_hz.load(Ordering::Relaxed)),
            deesser_threshold_db: f32::from_bits(self.deesser_threshold_db.load(Ordering::Relaxed)),
            deesser_range_db: f32::from_bits(self.deesser_range_db.load(Ordering::Relaxed)),
            autotune_enabled: self.autotune_enabled.load(Ordering::Relaxed),
            autotune_key: self.autotune_key.load(Ordering::Relaxed),
            autotune_scale: AutoTuneScale::from_u8(self.autotune_scale.load(Ordering::Relaxed)),
            autotune_speed: f32::from_bits(self.autotune_speed.load(Ordering::Relaxed)),
            autotune_amount: f32::from_bits(self.autotune_amount.load(Ordering::Relaxed)),
            autotune_mix: f32::from_bits(self.autotune_mix.load(Ordering::Relaxed)),
            vc_enabled: self.vc_enabled.load(Ordering::Relaxed),
            vc_pitch_semi: f32::from_bits(self.vc_pitch_semi.load(Ordering::Relaxed)),
            vc_formant_semi: f32::from_bits(self.vc_formant_semi.load(Ordering::Relaxed)),
            vc_robot: self.vc_robot.load(Ordering::Relaxed),
            vc_mix: f32::from_bits(self.vc_mix.load(Ordering::Relaxed)),
            comp_enabled: self.comp_enabled.load(Ordering::Relaxed),
            comp_threshold_db: f32::from_bits(self.comp_threshold_db.load(Ordering::Relaxed)),
            comp_ratio: f32::from_bits(self.comp_ratio.load(Ordering::Relaxed)),
            comp_makeup_db: f32::from_bits(self.comp_makeup_db.load(Ordering::Relaxed)),
            comp_attack_ms: f32::from_bits(self.comp_attack_ms.load(Ordering::Relaxed)),
            comp_release_ms: f32::from_bits(self.comp_release_ms.load(Ordering::Relaxed)),
            comp_knee_db: f32::from_bits(self.comp_knee_db.load(Ordering::Relaxed)),
            comp_mix: f32::from_bits(self.comp_mix.load(Ordering::Relaxed)),
            comp_sc_hpf: self.comp_sc_hpf.load(Ordering::Relaxed),
            exciter_enabled: self.exciter_enabled.load(Ordering::Relaxed),
            exciter_warmth: f32::from_bits(self.exciter_warmth.load(Ordering::Relaxed)),
            exciter_air: f32::from_bits(self.exciter_air.load(Ordering::Relaxed)),
            echo_enabled: self.echo_enabled.load(Ordering::Relaxed),
            echo_time_ms: f32::from_bits(self.echo_time_ms.load(Ordering::Relaxed)),
            echo_feedback: f32::from_bits(self.echo_feedback.load(Ordering::Relaxed)),
            echo_tone_hz: f32::from_bits(self.echo_tone_hz.load(Ordering::Relaxed)),
            echo_wet: f32::from_bits(self.echo_wet.load(Ordering::Relaxed)),
            echo_ping_pong: self.echo_ping_pong.load(Ordering::Relaxed),
            reverb_enabled: self.reverb_enabled.load(Ordering::Relaxed),
            reverb_wet: f32::from_bits(self.reverb_wet.load(Ordering::Relaxed)),
            reverb_room_size: f32::from_bits(self.reverb_room_size.load(Ordering::Relaxed)),
            reverb_decay_sec: f32::from_bits(self.reverb_decay_sec.load(Ordering::Relaxed)),
            reverb_pre_delay_ms: f32::from_bits(self.reverb_pre_delay_ms.load(Ordering::Relaxed)),
            reverb_damping: f32::from_bits(self.reverb_damping.load(Ordering::Relaxed)),
            reverb_low_cut_hz: f32::from_bits(self.reverb_low_cut_hz.load(Ordering::Relaxed)),
            reverb_high_cut_hz: f32::from_bits(self.reverb_high_cut_hz.load(Ordering::Relaxed)),
            reverb_stereo_sep: f32::from_bits(self.reverb_stereo_sep.load(Ordering::Relaxed)),
            limiter_enabled: self.limiter_enabled.load(Ordering::Relaxed),
            limiter_ceiling_db: f32::from_bits(self.limiter_ceiling_db.load(Ordering::Relaxed)),
            limiter_drive_db: f32::from_bits(self.limiter_drive_db.load(Ordering::Relaxed)),
            limiter_release_ms: f32::from_bits(self.limiter_release_ms.load(Ordering::Relaxed)),
        }
    }
}

/// Real-time telemetry published from DSP to UI/3D renderer.
#[derive(Debug, Clone, Copy, Default)]
pub struct Telemetry {
    pub input_peaks: [f32; 4],
    pub output_peaks: [f32; 2],
    /// Estimated Direction-of-Arrival unit vector in acoustic space (+X front, +Y left, +Z up).
    pub doa_dir: Vec3,
    /// Smoothed confidence / energy in [0.0, 1.0].
    pub doa_strength: f32,
    /// Current ring buffer fill in stereo frames.
    pub buffer_frames: u32,
    pub underruns: u64,
    pub overruns: u64,
    /// Denoiser profile status: 0 = unlearned, 1..=100 = learning %, 101 = ready.
    pub denoise_status: u8,
    /// Packed live Auto-Tune MIDI note: `(detected << 8) | target` (0 = unvoiced).
    pub autotune_note_packed: u16,
    /// Live compressor detector input level (dBFS) and gain reduction (dB >= 0).
    pub comp_in_db: f32,
    pub comp_gr_db: f32,
    /// Live brickwall limiter gain reduction (dB >= 0).
    pub limiter_gr_db: f32,
}

/// Lock-free atomic telemetry written by audio callbacks and read by UI.
pub struct AtomicTelemetry {
    input_peaks: [AtomicU32; 4],
    output_peaks: [AtomicU32; 2],
    doa_x: AtomicU32,
    doa_y: AtomicU32,
    doa_z: AtomicU32,
    doa_strength: AtomicU32,
    buffer_frames: AtomicU32,
    underruns: AtomicU64,
    overruns: AtomicU64,
    denoise_status: AtomicU8,
    autotune_note_packed: AtomicU16,
    comp_in_db: AtomicU32,
    comp_gr_db: AtomicU32,
    limiter_gr_db: AtomicU32,
    spectrum_u8: [AtomicU8; SPECTRUM_BANDS],
    mic_spectrum_u8: [AtomicU8; SPECTRUM_BANDS],
    input_callbacks: AtomicU64,
    output_callbacks: AtomicU64,
    /// Bitmask: 1 = input stream error, 2 = output stream error, 4 = monitor stream error.
    stream_errors: AtomicU8,
}

impl Default for AtomicTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl AtomicTelemetry {
    pub fn new() -> Self {
        Self {
            input_peaks: [
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
            ],
            output_peaks: [AtomicU32::new(0), AtomicU32::new(0)],
            doa_x: AtomicU32::new(1.0_f32.to_bits()),
            doa_y: AtomicU32::new(0.0_f32.to_bits()),
            doa_z: AtomicU32::new(0.0_f32.to_bits()),
            doa_strength: AtomicU32::new(0.0_f32.to_bits()),
            buffer_frames: AtomicU32::new(0),
            underruns: AtomicU64::new(0),
            overruns: AtomicU64::new(0),
            denoise_status: AtomicU8::new(0),
            autotune_note_packed: AtomicU16::new(0),
            comp_in_db: AtomicU32::new((-100.0_f32).to_bits()),
            comp_gr_db: AtomicU32::new(0.0_f32.to_bits()),
            limiter_gr_db: AtomicU32::new(0.0_f32.to_bits()),
            spectrum_u8: std::array::from_fn(|_| AtomicU8::new(0)),
            mic_spectrum_u8: std::array::from_fn(|_| AtomicU8::new(0)),
            input_callbacks: AtomicU64::new(0),
            output_callbacks: AtomicU64::new(0),
            stream_errors: AtomicU8::new(0),
        }
    }

    pub fn reset(&self) {
        for p in &self.input_peaks {
            p.store(0, Ordering::Relaxed);
        }
        for p in &self.output_peaks {
            p.store(0, Ordering::Relaxed);
        }
        self.doa_strength.store(0.0_f32.to_bits(), Ordering::Relaxed);
        self.buffer_frames.store(0, Ordering::Relaxed);
        self.underruns.store(0, Ordering::Relaxed);
        self.overruns.store(0, Ordering::Relaxed);
        self.denoise_status.store(0, Ordering::Relaxed);
        self.autotune_note_packed.store(0, Ordering::Relaxed);
        self.comp_in_db.store((-100.0_f32).to_bits(), Ordering::Relaxed);
        self.comp_gr_db.store(0.0_f32.to_bits(), Ordering::Relaxed);
        self.limiter_gr_db.store(0.0_f32.to_bits(), Ordering::Relaxed);
        for b in &self.spectrum_u8 {
            b.store(0, Ordering::Relaxed);
        }
        for b in &self.mic_spectrum_u8 {
            b.store(0, Ordering::Relaxed);
        }
        self.input_callbacks.store(0, Ordering::Relaxed);
        self.output_callbacks.store(0, Ordering::Relaxed);
        self.stream_errors.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub fn tick_input(&self) {
        self.input_callbacks.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn tick_output(&self) {
        self.output_callbacks.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn flag_stream_error(&self, mask: u8) {
        self.stream_errors.fetch_or(mask, Ordering::Relaxed);
    }

    pub fn health_snapshot(&self) -> (u64, u64, u8) {
        (
            self.input_callbacks.load(Ordering::Relaxed),
            self.output_callbacks.load(Ordering::Relaxed),
            self.stream_errors.load(Ordering::Relaxed),
        )
    }

    #[inline]
    pub fn publish_input_block(
        &self,
        in_peaks: [f32; 4],
        out_peaks: [f32; 2],
        doa_dir: Vec3,
        doa_strength: f32,
    ) {
        for i in 0..4 {
            self.input_peaks[i].store(in_peaks[i].to_bits(), Ordering::Relaxed);
        }
        for i in 0..2 {
            self.output_peaks[i].store(out_peaks[i].to_bits(), Ordering::Relaxed);
        }
        self.doa_x.store(doa_dir.x.to_bits(), Ordering::Relaxed);
        self.doa_y.store(doa_dir.y.to_bits(), Ordering::Relaxed);
        self.doa_z.store(doa_dir.z.to_bits(), Ordering::Relaxed);
        self.doa_strength
            .store(doa_strength.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn set_buffer_frames(&self, frames: u32) {
        self.buffer_frames.store(frames, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_underrun(&self) {
        self.underruns.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_overrun(&self) {
        self.overruns.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn set_denoise_status(&self, status: u8) {
        self.denoise_status.store(status, Ordering::Relaxed);
    }

    #[inline]
    pub fn set_autotune_note(&self, packed: u16) {
        self.autotune_note_packed.store(packed, Ordering::Relaxed);
    }

    #[inline]
    pub fn set_comp_meter(&self, in_db: f32, gr_db: f32) {
        self.comp_in_db.store(in_db.to_bits(), Ordering::Relaxed);
        self.comp_gr_db.store(gr_db.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn set_limiter_gr(&self, gr_db: f32) {
        self.limiter_gr_db.store(gr_db.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn publish_spectrum(&self, bands: &[u8; SPECTRUM_BANDS]) {
        for (slot, &val) in self.spectrum_u8.iter().zip(bands.iter()) {
            slot.store(val, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn publish_mic_spectrum(&self, bands: &[u8; SPECTRUM_BANDS]) {
        for (slot, &val) in self.mic_spectrum_u8.iter().zip(bands.iter()) {
            slot.store(val, Ordering::Relaxed);
        }
    }

    pub fn load_spectrum(&self) -> [f32; SPECTRUM_BANDS] {
        let mut out = [0.0_f32; SPECTRUM_BANDS];
        for (dst, src) in out.iter_mut().zip(self.spectrum_u8.iter()) {
            *dst = src.load(Ordering::Relaxed) as f32 / 255.0;
        }
        out
    }

    pub fn load_mic_spectrum(&self) -> [f32; SPECTRUM_BANDS] {
        let mut out = [0.0_f32; SPECTRUM_BANDS];
        for (dst, src) in out.iter_mut().zip(self.mic_spectrum_u8.iter()) {
            *dst = src.load(Ordering::Relaxed) as f32 / 255.0;
        }
        out
    }

    pub fn load(&self) -> Telemetry {
        Telemetry {
            input_peaks: [
                f32::from_bits(self.input_peaks[0].load(Ordering::Relaxed)),
                f32::from_bits(self.input_peaks[1].load(Ordering::Relaxed)),
                f32::from_bits(self.input_peaks[2].load(Ordering::Relaxed)),
                f32::from_bits(self.input_peaks[3].load(Ordering::Relaxed)),
            ],
            output_peaks: [
                f32::from_bits(self.output_peaks[0].load(Ordering::Relaxed)),
                f32::from_bits(self.output_peaks[1].load(Ordering::Relaxed)),
            ],
            doa_dir: Vec3::new(
                f32::from_bits(self.doa_x.load(Ordering::Relaxed)),
                f32::from_bits(self.doa_y.load(Ordering::Relaxed)),
                f32::from_bits(self.doa_z.load(Ordering::Relaxed)),
            ),
            doa_strength: f32::from_bits(self.doa_strength.load(Ordering::Relaxed)),
            buffer_frames: self.buffer_frames.load(Ordering::Relaxed),
            underruns: self.underruns.load(Ordering::Relaxed),
            overruns: self.overruns.load(Ordering::Relaxed),
            denoise_status: self.denoise_status.load(Ordering::Relaxed),
            autotune_note_packed: self.autotune_note_packed.load(Ordering::Relaxed),
            comp_in_db: f32::from_bits(self.comp_in_db.load(Ordering::Relaxed)),
            comp_gr_db: f32::from_bits(self.comp_gr_db.load(Ordering::Relaxed)),
            limiter_gr_db: f32::from_bits(self.limiter_gr_db.load(Ordering::Relaxed)),
        }
    }
}
