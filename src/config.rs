use std::fs;
use std::path::PathBuf;

use crate::audio::deck::{DeckPitchMode, DeckPlayMode};
use crate::audio::{AudioBackend, AudioBufferMode};
use crate::dsp::autotune::AutoTuneScale;
use crate::dsp::ducking::DuckingMode;
use crate::i18n::Language;
use crate::render::OrbitCamera;
use crate::state::{DecodeMode, DspParams, InputMode, MountOrientation};

/// Application color theme preference (persisted in `config.cfg`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AppTheme {
    #[default]
    Dark,
    Light,
    System,
}

impl AppTheme {
    pub const ALL: [AppTheme; 3] = [AppTheme::Dark, AppTheme::Light, AppTheme::System];

    pub fn code(self) -> &'static str {
        match self {
            AppTheme::Dark => "dark",
            AppTheme::Light => "light",
            AppTheme::System => "system",
        }
    }

    pub fn from_code(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "light" => AppTheme::Light,
            "system" => AppTheme::System,
            _ => AppTheme::Dark,
        }
    }

    pub fn to_egui(self) -> eframe::egui::ThemePreference {
        match self {
            AppTheme::Dark => eframe::egui::ThemePreference::Dark,
            AppTheme::Light => eframe::egui::ThemePreference::Light,
            AppTheme::System => eframe::egui::ThemePreference::System,
        }
    }
}

/// Persisted user configuration stored as a clean, human-readable `key=value` file.
#[derive(Debug, Clone)]
pub struct AppConfig {
    pub language: Language,
    pub theme: AppTheme,
    pub backend: AudioBackend,
    pub buffer_mode: AudioBufferMode,
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    /// `Some("")` means explicitly disabled ("None"), `None` means auto-pick default.
    pub monitor_device: Option<String>,
    /// Optional dedicated output device for the Local Music Deck (`None`/empty = Follow Monitor).
    pub deck_output_device: Option<String>,
    pub params: DspParams,
    pub show_3d: bool,
    pub show_spectrum: bool,
    pub show_deck: bool,
    pub obs_black_mode: bool,
    pub wf_edge_fade: bool,
    pub wf_edge_fade_width: f32,
    pub osc_enabled: bool,
    pub osc_port: u16,
    pub osc_mappings: Vec<crate::osc::OscMapping>,
    pub deck_play_mode: DeckPlayMode,
    pub deck_brake_sec: f32,
    pub deck_last_folder: Option<String>,
    pub deck_expanded_dirs: Vec<String>,
    pub window_width: f32,
    pub window_height: f32,
    pub window_maximized: bool,
    pub core_collapsed: [bool; 5],
    pub fx_collapsed: [bool; 12],
    pub camera: OrbitCamera,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            language: Language::default(),
            theme: AppTheme::default(),
            backend: AudioBackend::default(),
            buffer_mode: AudioBufferMode::default(),
            input_device: None,
            output_device: None,
            monitor_device: None,
            deck_output_device: None,
            params: DspParams::default(),
            show_3d: true,
            show_spectrum: true,
            show_deck: true,
            obs_black_mode: false,
            wf_edge_fade: false,
            wf_edge_fade_width: 0.18,
            osc_enabled: false,
            osc_port: crate::osc::DEFAULT_OSC_PORT,
            osc_mappings: Vec::new(),
            deck_play_mode: DeckPlayMode::default(),
            deck_brake_sec: 1.15,
            deck_last_folder: None,
            deck_expanded_dirs: Vec::new(),
            window_width: 1180.0,
            window_height: 760.0,
            window_maximized: false,
            core_collapsed: [false; 5],
            fx_collapsed: [false; 12],
            camera: OrbitCamera::default(),
        }
    }
}

pub fn config_file_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    if let Ok(appdata) = std::env::var("APPDATA") {
        return PathBuf::from(appdata)
            .join("AmbisonicVirtualMic")
            .join("config.cfg");
    }

    #[cfg(not(target_os = "windows"))]
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".config")
            .join("ambisonic-virtual-mic")
            .join("config.cfg");
    }

    PathBuf::from("ambisonic_config.cfg")
}

impl AppConfig {
    pub fn load() -> Self {
        let path = config_file_path();
        match fs::read_to_string(&path) {
            Ok(text) => Self::parse(&text),
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) {
        let path = config_file_path();
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(&path, self.serialize());
    }

    pub fn serialize(&self) -> String {
        let mut out = String::with_capacity(512);
        let p = &self.params;

        out.push_str(&format!("language={}\n", self.language.code()));
        out.push_str(&format!("theme={}\n", self.theme.code()));
        out.push_str(&format!("backend={}\n", self.backend.code()));
        out.push_str(&format!("buffer_mode={}\n", self.buffer_mode.code()));
        if let Some(name) = &self.input_device {
            out.push_str(&format!("input_device={name}\n"));
        }
        if let Some(name) = &self.output_device {
            out.push_str(&format!("output_device={name}\n"));
        }
        if let Some(name) = &self.monitor_device {
            out.push_str(&format!("monitor_device={name}\n"));
        }
        if let Some(name) = &self.deck_output_device {
            out.push_str(&format!("deck_output_device={name}\n"));
        }

        out.push_str(&format!("input_mode={}\n", p.input_mode as u8));
        out.push_str(&format!("trim0={}\n", p.channel_trim_db[0]));
        out.push_str(&format!("trim1={}\n", p.channel_trim_db[1]));
        out.push_str(&format!("trim2={}\n", p.channel_trim_db[2]));
        out.push_str(&format!("trim3={}\n", p.channel_trim_db[3]));
        out.push_str(&format!("mount={}\n", p.mount as u8));
        out.push_str(&format!("yaw_deg={}\n", p.yaw_deg));
        out.push_str(&format!("pitch_deg={}\n", p.pitch_deg));
        out.push_str(&format!("roll_deg={}\n", p.roll_deg));
        out.push_str(&format!("ambi_focus_enabled={}\n", p.ambi_focus_enabled));
        out.push_str(&format!("ambi_focus_az_deg={}\n", p.ambi_focus_az_deg));
        out.push_str(&format!("ambi_focus_el_deg={}\n", p.ambi_focus_el_deg));
        out.push_str(&format!("ambi_focus_amount={}\n", p.ambi_focus_amount));
        out.push_str(&format!("ambi_null_enabled={}\n", p.ambi_null_enabled));
        out.push_str(&format!("ambi_null_az_deg={}\n", p.ambi_null_az_deg));
        out.push_str(&format!("ambi_null_el_deg={}\n", p.ambi_null_el_deg));
        out.push_str(&format!("ambi_null_depth={}\n", p.ambi_null_depth));
        out.push_str(&format!("ambi_z_suppress={}\n", p.ambi_z_suppress));
        out.push_str(&format!("ambi_vector_gain={}\n", p.ambi_vector_gain));
        out.push_str(&format!("decode_mode={}\n", p.decode_mode as u8));
        out.push_str(&format!("stereo_angle_deg={}\n", p.stereo_angle_deg));
        out.push_str(&format!("directivity={}\n", p.directivity));
        out.push_str(&format!("stereo_width={}\n", p.stereo_width));
        out.push_str(&format!("hpf_enabled={}\n", p.hpf_enabled));
        out.push_str(&format!("output_gain_db={}\n", p.output_gain_db));
        out.push_str(&format!("out_trim_l={}\n", p.output_lr_trim_db[0]));
        out.push_str(&format!("out_trim_r={}\n", p.output_lr_trim_db[1]));
        out.push_str(&format!("muted={}\n", p.muted));
        out.push_str(&format!("monitor_enabled={}\n", p.monitor_enabled));
        out.push_str(&format!("monitor_gain_db={}\n", p.monitor_gain_db));
        out.push_str(&format!("app_capture_gain_db={}\n", p.app_capture_gain_db));
        out.push_str(&format!("app_pitch_semi={}\n", p.app_pitch_semi));
        out.push_str(&format!("app_vocal_remove={}\n", p.app_vocal_remove));
        out.push_str(&format!("app_route_to_monitor={}\n", p.app_route_to_monitor));
        out.push_str(&format!("duck_enabled={}\n", p.duck_enabled));
        out.push_str(&format!("duck_mode={}\n", p.duck_mode as u8));
        out.push_str(&format!("duck_stereo_link={}\n", p.duck_stereo_link));
        out.push_str(&format!("duck_threshold_db={}\n", p.duck_threshold_db));
        out.push_str(&format!("duck_depth_db={}\n", p.duck_depth_db));
        out.push_str(&format!("duck_release_ms={}\n", p.duck_release_ms));
        out.push_str(&format!("duck_freq_hz={}\n", p.duck_freq_hz));
        out.push_str(&format!("deck_gain_db={}\n", p.deck_gain_db));
        out.push_str(&format!("osc_enabled={}\n", self.osc_enabled));
        out.push_str(&format!("wf_edge_fade={}\n", self.wf_edge_fade));
        out.push_str(&format!("wf_edge_fade_width={}\n", self.wf_edge_fade_width));
        out.push_str(&format!("osc_port={}\n", self.osc_port));
        for m in &self.osc_mappings {
            out.push_str(&format!("osc_map={}\n", m.serialize_line()));
        }
        out.push_str(&format!("deck_pitch_semi={}\n", p.deck_pitch_semi));
        out.push_str(&format!("deck_vocal_remove={}\n", p.deck_vocal_remove));
        out.push_str(&format!("deck_pitch_mode={}\n", p.deck_pitch_mode as u8));
        out.push_str(&format!(
            "deck_route_to_monitor={}\n",
            p.deck_route_to_monitor
        ));
        out.push_str(&format!("deck_route_to_main={}\n", p.deck_route_to_main));
        out.push_str(&format!("mono_spatial_enabled={}\n", p.mono_spatial_enabled));
        out.push_str(&format!("mono_src_x={}\n", p.mono_src_x));
        out.push_str(&format!("mono_src_y={}\n", p.mono_src_y));
        out.push_str(&format!("mono_head_x={}\n", p.mono_head_x));
        out.push_str(&format!("mono_head_y={}\n", p.mono_head_y));
        out.push_str(&format!("mono_head_yaw_deg={}\n", p.mono_head_yaw_deg));
        out.push_str(&format!("mono_ear_spacing_m={}\n", p.mono_ear_spacing_m));
        out.push_str(&format!("mono_room_amount={}\n", p.mono_room_amount));

        out.push_str(&format!("denoise_enabled={}\n", p.denoise_enabled));
        out.push_str(&format!("denoise_strength={}\n", p.denoise_strength));
        out.push_str(&format!("denoise_max_cut_db={}\n", p.denoise_max_cut_db));
        out.push_str(&format!("gate_enabled={}\n", p.gate_enabled));
        out.push_str(&format!("gate_threshold_db={}\n", p.gate_threshold_db));
        out.push_str(&format!("dehiss_enabled={}\n", p.dehiss_enabled));
        out.push_str(&format!("dehiss_threshold_db={}\n", p.dehiss_threshold_db));
        out.push_str(&format!("dehiss_reduce_db={}\n", p.dehiss_reduce_db));
        out.push_str(&format!("dehiss_freq_hz={}\n", p.dehiss_freq_hz));
        out.push_str(&format!("eq_enabled={}\n", p.eq_enabled));
        out.push_str(&format!("eq_low_cut_hz={}\n", p.eq_low_cut_hz));
        out.push_str(&format!("eq_low_db={}\n", p.eq_low_db));
        out.push_str(&format!("eq_mid_db={}\n", p.eq_mid_db));
        out.push_str(&format!("eq_high_db={}\n", p.eq_high_db));
        out.push_str(&format!("eq_low_freq_hz={}\n", p.eq_low_freq_hz));
        out.push_str(&format!("eq_mid_freq_hz={}\n", p.eq_mid_freq_hz));
        out.push_str(&format!("eq_high_freq_hz={}\n", p.eq_high_freq_hz));
        out.push_str(&format!("eq_low_q={}\n", p.eq_low_q));
        out.push_str(&format!("eq_mid_q={}\n", p.eq_mid_q));
        out.push_str(&format!("eq_high_q={}\n", p.eq_high_q));
        out.push_str(&format!("eq_high_cut_hz={}\n", p.eq_high_cut_hz));
        out.push_str(&format!("deesser_enabled={}\n", p.deesser_enabled));
        out.push_str(&format!("deesser_freq_hz={}\n", p.deesser_freq_hz));
        out.push_str(&format!("deesser_threshold_db={}\n", p.deesser_threshold_db));
        out.push_str(&format!("deesser_range_db={}\n", p.deesser_range_db));
        out.push_str(&format!("autotune_enabled={}\n", p.autotune_enabled));
        out.push_str(&format!("autotune_key={}\n", p.autotune_key));
        out.push_str(&format!("autotune_scale={}\n", p.autotune_scale as u8));
        out.push_str(&format!("autotune_speed={}\n", p.autotune_speed));
        out.push_str(&format!("autotune_amount={}\n", p.autotune_amount));
        out.push_str(&format!("autotune_mix={}\n", p.autotune_mix));
        out.push_str(&format!("vc_enabled={}\n", p.vc_enabled));
        out.push_str(&format!("vc_pitch_semi={}\n", p.vc_pitch_semi));
        out.push_str(&format!("vc_formant_semi={}\n", p.vc_formant_semi));
        out.push_str(&format!("vc_robot={}\n", p.vc_robot));
        out.push_str(&format!("vc_mix={}\n", p.vc_mix));
        out.push_str(&format!("comp_enabled={}\n", p.comp_enabled));
        out.push_str(&format!("comp_threshold_db={}\n", p.comp_threshold_db));
        out.push_str(&format!("comp_ratio={}\n", p.comp_ratio));
        out.push_str(&format!("comp_makeup_db={}\n", p.comp_makeup_db));
        out.push_str(&format!("comp_attack_ms={}\n", p.comp_attack_ms));
        out.push_str(&format!("comp_release_ms={}\n", p.comp_release_ms));
        out.push_str(&format!("comp_knee_db={}\n", p.comp_knee_db));
        out.push_str(&format!("comp_mix={}\n", p.comp_mix));
        out.push_str(&format!("comp_sc_hpf={}\n", p.comp_sc_hpf));
        out.push_str(&format!("exciter_enabled={}\n", p.exciter_enabled));
        out.push_str(&format!("exciter_warmth={}\n", p.exciter_warmth));
        out.push_str(&format!("exciter_air={}\n", p.exciter_air));
        out.push_str(&format!("echo_enabled={}\n", p.echo_enabled));
        out.push_str(&format!("echo_time_ms={}\n", p.echo_time_ms));
        out.push_str(&format!("echo_feedback={}\n", p.echo_feedback));
        out.push_str(&format!("echo_tone_hz={}\n", p.echo_tone_hz));
        out.push_str(&format!("echo_wet={}\n", p.echo_wet));
        out.push_str(&format!("echo_ping_pong={}\n", p.echo_ping_pong));
        out.push_str(&format!("reverb_enabled={}\n", p.reverb_enabled));
        out.push_str(&format!("reverb_wet={}\n", p.reverb_wet));
        out.push_str(&format!("reverb_room_size={}\n", p.reverb_room_size));
        out.push_str(&format!("reverb_decay_sec={}\n", p.reverb_decay_sec));
        out.push_str(&format!("reverb_pre_delay_ms={}\n", p.reverb_pre_delay_ms));
        out.push_str(&format!("reverb_damping={}\n", p.reverb_damping));
        out.push_str(&format!("reverb_low_cut_hz={}\n", p.reverb_low_cut_hz));
        out.push_str(&format!("reverb_high_cut_hz={}\n", p.reverb_high_cut_hz));
        out.push_str(&format!("reverb_stereo_sep={}\n", p.reverb_stereo_sep));
        out.push_str(&format!("limiter_enabled={}\n", p.limiter_enabled));
        out.push_str(&format!("limiter_ceiling_db={}\n", p.limiter_ceiling_db));
        out.push_str(&format!("limiter_drive_db={}\n", p.limiter_drive_db));
        out.push_str(&format!("limiter_release_ms={}\n", p.limiter_release_ms));

        out.push_str(&format!("show_3d={}\n", self.show_3d));
        out.push_str(&format!("show_spectrum={}\n", self.show_spectrum));
        out.push_str(&format!("show_deck={}\n", self.show_deck));
        out.push_str(&format!("obs_black_mode={}\n", self.obs_black_mode));
        out.push_str(&format!("deck_play_mode={}\n", self.deck_play_mode as u8));
        out.push_str(&format!("deck_brake_sec={}\n", self.deck_brake_sec));
        if let Some(folder) = &self.deck_last_folder {
            out.push_str(&format!("deck_last_folder={folder}\n"));
        }
        let mut sorted_expanded = self.deck_expanded_dirs.clone();
        sorted_expanded.sort();
        sorted_expanded.dedup();
        for dir in sorted_expanded {
            out.push_str(&format!("deck_expanded_dir={dir}\n"));
        }
        out.push_str(&format!("window_width={}\n", self.window_width));
        out.push_str(&format!("window_height={}\n", self.window_height));
        out.push_str(&format!("window_maximized={}\n", self.window_maximized));
        let core_bits: String = self
            .core_collapsed
            .iter()
            .map(|&b| if b { '1' } else { '0' })
            .collect();
        let fx_bits: String = self
            .fx_collapsed
            .iter()
            .map(|&b| if b { '1' } else { '0' })
            .collect();
        out.push_str(&format!("core_collapsed={core_bits}\n"));
        out.push_str(&format!("fx_collapsed={fx_bits}\n"));
        out.push_str(&format!("camera_yaw={}\n", self.camera.yaw));
        out.push_str(&format!("camera_pitch={}\n", self.camera.pitch));
        out.push_str(&format!("camera_distance={}\n", self.camera.distance));
        out
    }

    pub fn parse(text: &str) -> Self {
        let mut cfg = Self::default();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, val)) = line.split_once('=') else {
                continue;
            };
            match key.trim() {
                "language" => cfg.language = Language::from_code(val),
                "theme" => cfg.theme = AppTheme::from_code(val),
                "backend" => cfg.backend = AudioBackend::from_code(val),
                "buffer_mode" => cfg.buffer_mode = AudioBufferMode::from_code(val),
                "input_device" => cfg.input_device = Some(val.to_string()),
                "output_device" => cfg.output_device = Some(val.to_string()),
                "monitor_device" => cfg.monitor_device = Some(val.to_string()),
                "deck_output_device" => {
                    if !val.is_empty() {
                        cfg.deck_output_device = Some(val.to_string());
                    }
                }
                "input_mode" => {
                    if let Ok(v) = val.parse::<u8>() {
                        cfg.params.input_mode = InputMode::from_u8(v);
                    }
                }
                "trim0" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.channel_trim_db[0] = v.clamp(-12.0, 12.0);
                    }
                }
                "trim1" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.channel_trim_db[1] = v.clamp(-12.0, 12.0);
                    }
                }
                "trim2" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.channel_trim_db[2] = v.clamp(-12.0, 12.0);
                    }
                }
                "trim3" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.channel_trim_db[3] = v.clamp(-12.0, 12.0);
                    }
                }
                "mount" => {
                    if let Ok(v) = val.parse::<u8>() {
                        cfg.params.mount = MountOrientation::from_u8(v);
                    }
                }
                "yaw_deg" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.yaw_deg = v.clamp(-180.0, 180.0);
                    }
                }
                "pitch_deg" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.pitch_deg = v.clamp(-90.0, 90.0);
                    }
                }
                "roll_deg" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.roll_deg = v.clamp(-180.0, 180.0);
                    }
                }
                "ambi_focus_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.ambi_focus_enabled = v;
                    }
                }
                "ambi_focus_az_deg" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.ambi_focus_az_deg = v.clamp(-180.0, 180.0);
                    }
                }
                "ambi_focus_el_deg" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.ambi_focus_el_deg = v.clamp(-90.0, 90.0);
                    }
                }
                "ambi_focus_amount" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.ambi_focus_amount = v.clamp(0.0, 1.0);
                    }
                }
                "ambi_null_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.ambi_null_enabled = v;
                    }
                }
                "ambi_null_az_deg" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.ambi_null_az_deg = v.clamp(-180.0, 180.0);
                    }
                }
                "ambi_null_el_deg" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.ambi_null_el_deg = v.clamp(-90.0, 90.0);
                    }
                }
                "ambi_null_depth" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.ambi_null_depth = v.clamp(0.0, 1.0);
                    }
                }
                "ambi_z_suppress" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.ambi_z_suppress = v.clamp(0.0, 1.0);
                    }
                }
                "ambi_vector_gain" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.ambi_vector_gain = v.clamp(0.5, 1.8);
                    }
                }
                "decode_mode" => {
                    if let Ok(v) = val.parse::<u8>() {
                        cfg.params.decode_mode = DecodeMode::from_u8(v);
                    }
                }
                "stereo_angle_deg" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.stereo_angle_deg = v.clamp(30.0, 180.0);
                    }
                }
                "directivity" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.directivity = v.clamp(0.0, 1.0);
                    }
                }
                "stereo_width" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.stereo_width = v.clamp(0.5, 2.5);
                    }
                }
                "hpf_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.hpf_enabled = v;
                    }
                }
                "output_gain_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.output_gain_db = v.clamp(-24.0, 24.0);
                    }
                }
                "out_trim_l" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.output_lr_trim_db[0] = v.clamp(-24.0, 12.0);
                    }
                }
                "out_trim_r" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.output_lr_trim_db[1] = v.clamp(-24.0, 12.0);
                    }
                }
                "muted" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.muted = v;
                    }
                }
                "monitor_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.monitor_enabled = v;
                    }
                }
                "monitor_gain_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.monitor_gain_db = v.clamp(-36.0, 12.0);
                    }
                }
                "app_capture_gain_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.app_capture_gain_db = v.clamp(-60.0, 6.0);
                    }
                }
                "app_pitch_semi" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.app_pitch_semi = v.clamp(-12.0, 12.0);
                    }
                }
                "app_vocal_remove" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.app_vocal_remove = v.clamp(0.0, 1.0);
                    }
                }
                "app_route_to_monitor" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.app_route_to_monitor = v;
                    }
                }
                "duck_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.duck_enabled = v;
                    }
                }
                "duck_mode" => {
                    if let Ok(v) = val.parse::<u8>() {
                        cfg.params.duck_mode = DuckingMode::from_u8(v);
                    }
                }
                "duck_stereo_link" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.duck_stereo_link = v;
                    }
                }
                "duck_threshold_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.duck_threshold_db = v.clamp(-50.0, -6.0);
                    }
                }
                "duck_depth_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.duck_depth_db = v.clamp(0.0, 24.0);
                    }
                }
                "duck_release_ms" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.duck_release_ms = v.clamp(80.0, 1200.0);
                    }
                }
                "duck_freq_hz" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.duck_freq_hz = v.clamp(250.0, 4000.0);
                    }
                }
                "deck_gain_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.deck_gain_db = v.clamp(-60.0, 6.0);
                    }
                }
                "osc_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.osc_enabled = v;
                    }
                }
                "wf_edge_fade" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.wf_edge_fade = v;
                    }
                }
                "wf_edge_fade_width" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if v.is_finite() {
                            cfg.wf_edge_fade_width = v.clamp(0.05, 0.45);
                        }
                    }
                }
                "osc_port" => {
                    if let Ok(v) = val.parse::<u16>() {
                        if v >= 1024 {
                            cfg.osc_port = v;
                        }
                    }
                }
                "osc_map" => {
                    if let Some(m) = crate::osc::OscMapping::parse_line(val) {
                        cfg.osc_mappings.push(m);
                    }
                }
                "deck_pitch_semi" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.deck_pitch_semi = v.clamp(-12.0, 12.0);
                    }
                }
                "deck_vocal_remove" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.deck_vocal_remove = v.clamp(0.0, 1.0);
                    }
                }
                "deck_pitch_mode" => {
                    if let Ok(v) = val.parse::<u8>() {
                        cfg.params.deck_pitch_mode = DeckPitchMode::from_u8(v);
                    }
                }
                "deck_route_to_monitor" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.deck_route_to_monitor = v;
                    }
                }
                "deck_route_to_main" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.deck_route_to_main = v;
                    }
                }
                "mono_spatial_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.mono_spatial_enabled = v;
                    }
                }
                "mono_src_x" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if v.is_finite() {
                            cfg.params.mono_src_x = v.clamp(-2.5, 2.5);
                        }
                    }
                }
                "mono_src_y" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if v.is_finite() {
                            cfg.params.mono_src_y = v.clamp(-2.5, 2.5);
                        }
                    }
                }
                "mono_head_x" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if v.is_finite() {
                            cfg.params.mono_head_x = v.clamp(-1.5, 1.5);
                        }
                    }
                }
                "mono_head_y" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if v.is_finite() {
                            cfg.params.mono_head_y = v.clamp(-1.5, 1.5);
                        }
                    }
                }
                "mono_head_yaw_deg" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if v.is_finite() {
                            cfg.params.mono_head_yaw_deg = v.clamp(-180.0, 180.0);
                        }
                    }
                }
                "mono_ear_spacing_m" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if v.is_finite() {
                            cfg.params.mono_ear_spacing_m = v.clamp(0.10, 0.36);
                        }
                    }
                }
                "mono_room_amount" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if v.is_finite() {
                            cfg.params.mono_room_amount = v.clamp(0.0, 1.0);
                        }
                    }
                }
                "denoise_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.denoise_enabled = v;
                    }
                }
                "denoise_strength" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.denoise_strength = v.clamp(0.0, 1.0);
                    }
                }
                "denoise_max_cut_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.denoise_max_cut_db = v.clamp(0.0, 30.0);
                    }
                }
                "gate_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.gate_enabled = v;
                    }
                }
                "gate_threshold_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.gate_threshold_db = v.clamp(-70.0, -10.0);
                    }
                }
                "dehiss_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.dehiss_enabled = v;
                    }
                }
                "dehiss_threshold_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.dehiss_threshold_db = v.clamp(-70.0, -20.0);
                    }
                }
                "dehiss_reduce_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.dehiss_reduce_db = v.clamp(0.0, 24.0);
                    }
                }
                "dehiss_freq_hz" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.dehiss_freq_hz = v.clamp(2000.0, 8000.0);
                    }
                }
                "eq_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.eq_enabled = v;
                    }
                }
                "eq_low_cut_hz" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.eq_low_cut_hz = v.clamp(20.0, 400.0);
                    }
                }
                "eq_low_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.eq_low_db = v.clamp(-12.0, 12.0);
                    }
                }
                "eq_mid_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.eq_mid_db = v.clamp(-12.0, 12.0);
                    }
                }
                "eq_high_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.eq_high_db = v.clamp(-12.0, 12.0);
                    }
                }
                "eq_low_freq_hz" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.eq_low_freq_hz = v.clamp(40.0, 600.0);
                    }
                }
                "eq_mid_freq_hz" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.eq_mid_freq_hz = v.clamp(200.0, 6000.0);
                    }
                }
                "eq_high_freq_hz" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.eq_high_freq_hz = v.clamp(1500.0, 16000.0);
                    }
                }
                "eq_low_q" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.eq_low_q = v.clamp(0.35, 2.5);
                    }
                }
                "eq_mid_q" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.eq_mid_q = v.clamp(0.3, 6.0);
                    }
                }
                "eq_high_q" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.eq_high_q = v.clamp(0.35, 2.5);
                    }
                }
                "eq_high_cut_hz" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.eq_high_cut_hz = v.clamp(3000.0, 20000.0);
                    }
                }
                "deesser_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.deesser_enabled = v;
                    }
                }
                "deesser_freq_hz" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.deesser_freq_hz = v.clamp(4000.0, 10000.0);
                    }
                }
                "deesser_threshold_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.deesser_threshold_db = v.clamp(-50.0, -6.0);
                    }
                }
                "deesser_range_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.deesser_range_db = v.clamp(0.0, 15.0);
                    }
                }
                "autotune_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.autotune_enabled = v;
                    }
                }
                "autotune_key" => {
                    if let Ok(v) = val.parse::<u8>() {
                        cfg.params.autotune_key = v % 12;
                    }
                }
                "autotune_scale" => {
                    if let Ok(v) = val.parse::<u8>() {
                        cfg.params.autotune_scale = AutoTuneScale::from_u8(v);
                    }
                }
                "autotune_speed" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.autotune_speed = v.clamp(0.0, 1.0);
                    }
                }
                "autotune_amount" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.autotune_amount = v.clamp(0.0, 1.0);
                    }
                }
                "autotune_mix" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.autotune_mix = v.clamp(0.0, 1.0);
                    }
                }
                "vc_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.vc_enabled = v;
                    }
                }
                "vc_pitch_semi" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.vc_pitch_semi = v.clamp(-12.0, 12.0);
                    }
                }
                "vc_formant_semi" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.vc_formant_semi = v.clamp(-12.0, 12.0);
                    }
                }
                "vc_robot" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.vc_robot = v;
                    }
                }
                "vc_mix" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.vc_mix = v.clamp(0.0, 1.0);
                    }
                }
                "comp_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.comp_enabled = v;
                    }
                }
                "comp_threshold_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.comp_threshold_db = v.clamp(-40.0, 0.0);
                    }
                }
                "comp_ratio" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.comp_ratio = v.clamp(1.0, 12.0);
                    }
                }
                "comp_makeup_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.comp_makeup_db = v.clamp(0.0, 24.0);
                    }
                }
                "comp_attack_ms" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.comp_attack_ms = v.clamp(0.5, 80.0);
                    }
                }
                "comp_release_ms" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.comp_release_ms = v.clamp(20.0, 600.0);
                    }
                }
                "comp_knee_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.comp_knee_db = v.clamp(0.0, 18.0);
                    }
                }
                "comp_mix" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.comp_mix = v.clamp(0.0, 1.0);
                    }
                }
                "comp_sc_hpf" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.comp_sc_hpf = v;
                    }
                }
                "exciter_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.exciter_enabled = v;
                    }
                }
                "exciter_warmth" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.exciter_warmth = v.clamp(0.0, 1.0);
                    }
                }
                "exciter_air" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.exciter_air = v.clamp(0.0, 1.0);
                    }
                }
                "echo_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.echo_enabled = v;
                    }
                }
                "echo_time_ms" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.echo_time_ms = v.clamp(40.0, 800.0);
                    }
                }
                "echo_feedback" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.echo_feedback = v.clamp(0.0, 0.82);
                    }
                }
                "echo_tone_hz" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.echo_tone_hz = v.clamp(1200.0, 14000.0);
                    }
                }
                "echo_wet" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.echo_wet = v.clamp(0.0, 0.85);
                    }
                }
                "echo_ping_pong" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.echo_ping_pong = v;
                    }
                }
                "reverb_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.reverb_enabled = v;
                    }
                }
                "reverb_wet" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.reverb_wet = v.clamp(0.0, 1.0);
                    }
                }
                "reverb_room_size" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.reverb_room_size = v.clamp(0.2, 1.0);
                    }
                }
                "reverb_decay_sec" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.reverb_decay_sec = v.clamp(0.2, 8.0);
                    }
                }
                "reverb_pre_delay_ms" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.reverb_pre_delay_ms = v.clamp(0.0, 120.0);
                    }
                }
                "reverb_damping" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.reverb_damping = v.clamp(0.0, 1.0);
                    }
                }
                "reverb_low_cut_hz" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.reverb_low_cut_hz = v.clamp(20.0, 1000.0);
                    }
                }
                "reverb_high_cut_hz" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.reverb_high_cut_hz = v.clamp(1500.0, 18000.0);
                    }
                }
                "reverb_stereo_sep" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.reverb_stereo_sep = v.clamp(0.0, 2.0);
                    }
                }
                "limiter_enabled" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.params.limiter_enabled = v;
                    }
                }
                "limiter_ceiling_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.limiter_ceiling_db = v.clamp(-12.0, -0.1);
                    }
                }
                "limiter_drive_db" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.limiter_drive_db = v.clamp(0.0, 18.0);
                    }
                }
                "limiter_release_ms" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cfg.params.limiter_release_ms = v.clamp(20.0, 300.0);
                    }
                }
                "show_3d" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.show_3d = v;
                    }
                }
                "show_spectrum" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.show_spectrum = v;
                    }
                }
                "show_deck" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.show_deck = v;
                    }
                }
                "obs_black_mode" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.obs_black_mode = v;
                    }
                }
                "deck_play_mode" => {
                    if let Ok(v) = val.parse::<u8>() {
                        cfg.deck_play_mode = DeckPlayMode::from_u8(v);
                    }
                }
                "deck_brake_sec" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if v.is_finite() {
                            cfg.deck_brake_sec = v.clamp(0.2, 4.0);
                        }
                    }
                }
                "deck_last_folder" => {
                    if !val.is_empty() {
                        cfg.deck_last_folder = Some(val.to_string());
                    }
                }
                "deck_expanded_dir" => {
                    if !val.is_empty() {
                        cfg.deck_expanded_dirs.push(val.to_string());
                    }
                }
                "window_width" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if v.is_finite() {
                            cfg.window_width = v.clamp(360.0, 7680.0);
                        }
                    }
                }
                "window_height" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if v.is_finite() {
                            cfg.window_height = v.clamp(540.0, 4320.0);
                        }
                    }
                }
                "window_maximized" => {
                    if let Ok(v) = val.parse::<bool>() {
                        cfg.window_maximized = v;
                    }
                }
                "core_collapsed" => {
                    for (dst, ch) in cfg.core_collapsed.iter_mut().zip(val.chars()) {
                        *dst = ch == '1';
                    }
                }
                "fx_collapsed" => {
                    for (dst, ch) in cfg.fx_collapsed.iter_mut().zip(val.chars()) {
                        *dst = ch == '1';
                    }
                }
                "camera_yaw" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if v.is_finite() {
                            cfg.camera.yaw = v;
                        }
                    }
                }
                "camera_pitch" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if v.is_finite() {
                            cfg.camera.pitch = v.clamp(-1.45, 1.45);
                        }
                    }
                }
                "camera_distance" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if v.is_finite() {
                            cfg.camera.distance = v.clamp(1.2, 8.0);
                        }
                    }
                }
                _ => {}
            }
        }
        cfg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_round_trip_preserves_fields() {
        let mut cfg = AppConfig {
            language: Language::ZhHant,
            input_device: Some("线路 (ZOOM AMS-44 Audio)".to_string()),
            output_device: Some("CABLE Input (VB-Audio Virtual Cable)".to_string()),
            monitor_device: Some("耳机".to_string()),
            show_3d: false,
            ..Default::default()
        };
        cfg.params.mount = MountOrientation::EndFire;
        cfg.params.decode_mode = DecodeMode::SpatialFocus;
        cfg.params.yaw_deg = 35.0;
        cfg.params.stereo_angle_deg = 135.0;
        cfg.params.stereo_width = 1.9;
        cfg.params.monitor_enabled = true;
        cfg.params.monitor_gain_db = -3.5;

        let parsed = AppConfig::parse(&cfg.serialize());
        assert_eq!(parsed.language, Language::ZhHant);
        assert_eq!(parsed.input_device, cfg.input_device);
        assert_eq!(parsed.output_device, cfg.output_device);
        assert_eq!(parsed.monitor_device, cfg.monitor_device);
        assert_eq!(parsed.params.mount, MountOrientation::EndFire);
        assert_eq!(parsed.params.decode_mode, DecodeMode::SpatialFocus);
        assert!((parsed.params.yaw_deg - 35.0).abs() < 1e-4);
        assert!((parsed.params.stereo_angle_deg - 135.0).abs() < 1e-4);
        assert!((parsed.params.stereo_width - 1.9).abs() < 1e-4);
        assert!(parsed.params.monitor_enabled);
        assert!((parsed.params.monitor_gain_db - (-3.5)).abs() < 1e-4);
        assert!(!parsed.show_3d);
    }
}
