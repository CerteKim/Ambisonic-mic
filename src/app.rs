use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui;
use eframe::egui_wgpu;

use crate::audio::deck::{
    discover_root_folders, list_subdirectories, reveal_in_file_manager, scan_audio_tracks,
    DeckPitchMode, DeckPlayMode, TrackEntry, WAVEFORM_COLS_PER_SEC,
};
use crate::audio::{AudioBackend, AudioEngine};
use crate::config::{AppConfig, AppTheme};
use crate::dsp::autotune::{format_midi_note, AutoTuneScale, NOTE_NAMES};
use crate::dsp::ducking::DuckingMode;
use crate::dsp::fx::{
    EqResponseCurve, EQ_BAND_FREQS, EQ_BAND_FREQ_RANGES, EQ_HIGH_CUT_RANGE, EQ_LOW_CUT_RANGE,
};
use crate::dsp::spectrum::{
    spectrum_band_freq_hz, SPECTRUM_BANDS, SPECTRUM_FLOOR_DB, SPECTRUM_MAX_HZ, SPECTRUM_MIN_HZ,
};
use crate::dsp::{simulate_demo_telemetry, CAPSULE_LABELS};
use crate::i18n::Language;
use crate::render::{OrbitCamera, Viewport3DCallback, Viewport3DResources};
use crate::state::{
    AtomicDspParams, AtomicTelemetry, DecodeMode, DspParams, InputMode, MountOrientation, Telemetry,
};
use crate::tray::TrayController;

/// FL Studio-style damped meter channel with smooth attack/release and peak-hold marker.
#[derive(Debug, Clone, Copy, Default)]
struct MeterBallistics {
    /// Smoothed visual level in [0.0, 1.0].
    level: f32,
    /// Peak-hold tick position in [0.0, 1.0].
    peak_hold: f32,
    /// Remaining hold time (seconds) before peak-hold glides down.
    hold_timer: f32,
}

impl MeterBallistics {
    fn update(&mut self, target: f32, dt: f32) {
        let dt = dt.clamp(0.001, 0.1);
        let t = target.clamp(0.0, 1.0);

        // Weighted attack (~25 ms) + silky FL Studio-like release (~320 ms)
        if t > self.level {
            let attack = 1.0 - (-dt / 0.025).exp();
            self.level += (t - self.level) * attack;
        } else {
            let release = (-dt / 0.32).exp();
            self.level = t + (self.level - t) * release;
        }

        // Peak-hold: latch new peak, hold for 0.75 s, then glide down smoothly
        if self.level >= self.peak_hold {
            self.peak_hold = self.level;
            self.hold_timer = 0.75;
        } else if self.hold_timer > 0.0 {
            self.hold_timer = (self.hold_timer - dt).max(0.0);
        } else {
            let peak_decay = (-dt / 0.45).exp();
            self.peak_hold *= peak_decay;
            if self.peak_hold < self.level {
                self.peak_hold = self.level;
            }
        }
    }
}

pub struct AmbisonicApp {
    audio: AudioEngine,
    params: DspParams,
    shared_params: Arc<AtomicDspParams>,
    shared_telemetry: Arc<AtomicTelemetry>,
    telemetry: Telemetry,
    in_meters: [MeterBallistics; 4],
    out_meters: [MeterBallistics; 2],
    lr_diff_db_smooth: f32,
    spectrum_smooth: [f32; SPECTRUM_BANDS],
    spectrum_peak: [f32; SPECTRUM_BANDS],
    mic_spectrum_smooth: [f32; SPECTRUM_BANDS],
    buf_frames_sum: u64,
    buf_frames_samples: u32,
    last_buf_sample_time: Instant,
    language: Language,
    theme: AppTheme,
    tray: TrayController,
    hidden_in_tray: bool,
    camera: OrbitCamera,
    dragging_eq_band: Option<usize>,
    dragging_stage_item: Option<u8>,
    core_collapsed: [bool; 5],
    fx_collapsed: [bool; 12],
    show_3d: bool,
    show_spectrum: bool,
    show_deck: bool,
    obs_black_mode: bool,
    wf_edge_fade: bool,
    wf_edge_fade_width: f32,
    osc_enabled: bool,
    osc_port: u16,
    osc_mappings: Vec<crate::osc::OscMapping>,
    osc_offsets: crate::osc::OscOffsets,
    osc_debug_filter: String,
    effective_params: DspParams,
    osc: crate::osc::OscServer,
    show_settings: bool,
    deck_roots: Vec<(String, PathBuf)>,
    deck_expanded_dirs: HashSet<PathBuf>,
    deck_subdir_cache: HashMap<PathBuf, Vec<PathBuf>>,
    deck_selected_dir: Option<PathBuf>,
    deck_tracks: Vec<TrackEntry>,
    deck_search: String,
    deck_play_mode: DeckPlayMode,
    deck_brake_sec: f32,
    deck_wf_window_sec: f32,
    deck_queued_next: Option<TrackEntry>,
    deck_shuffle_next: Option<PathBuf>,
    deck_rng_state: u64,
    last_show_3d: bool,
    window_width: f32,
    window_height: f32,
    window_maximized: bool,
    pending_win_w: f32,
    pending_win_h: f32,
    startup_trimmed: bool,
    start_time: Instant,
    last_frame_time: Instant,
    last_saved_cfg: String,
    last_save_check: Instant,
}

impl AmbisonicApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self::configure_cjk_fonts(&cc.egui_ctx);
        // Use a slim solid (non-floating) scrollbar globally so it never covers right-aligned buttons/arrows
        cc.egui_ctx.style_mut(|style| {
            let mut scroll = egui::style::ScrollStyle::solid();
            scroll.bar_width = 7.0;
            scroll.bar_inner_margin = 4.0;
            scroll.bar_outer_margin = 2.0;
            style.spacing.scroll = scroll;
        });

        let cfg = AppConfig::load();
        cc.egui_ctx.set_theme(cfg.theme.to_egui());
        if cfg.show_3d {
            if let Some(render_state) = cc.wgpu_render_state.as_ref() {
                Viewport3DResources::ensure_init(render_state);
            }
        }
        let mut audio = AudioEngine::new(cfg.backend);
        audio.buffer_mode = cfg.buffer_mode;
        audio.apply_saved_devices(
            cfg.input_device.as_deref(),
            cfg.output_device.as_deref(),
            cfg.monitor_device.as_deref(),
        );
        if let Some(deck_out_name) = cfg.deck_output_device.as_deref() {
            if let Some(idx) = audio
                .output_devices
                .iter()
                .position(|d| d.name == deck_out_name)
            {
                audio.selected_deck_output = Some(idx);
            }
        }

        let shared_params = Arc::new(AtomicDspParams::new(&cfg.params));
        let shared_telemetry = Arc::new(AtomicTelemetry::new());
        let now = Instant::now();
        let initial_serialized = cfg.serialize();
        let tray = TrayController::new(cc.egui_ctx.clone(), cfg.language);
        let deck_roots = discover_root_folders();
        let deck_selected_dir = cfg
            .deck_last_folder
            .as_deref()
            .map(PathBuf::from)
            .filter(|p| p.is_dir())
            .or_else(|| deck_roots.first().map(|(_, p)| p.clone()));
        let deck_tracks = deck_selected_dir
            .as_deref()
            .map(scan_audio_tracks)
            .unwrap_or_default();

        // Restore saved expanded folders & auto-expand ancestors of the last opened folder
        let mut deck_expanded_dirs: HashSet<PathBuf> = cfg
            .deck_expanded_dirs
            .iter()
            .map(PathBuf::from)
            .filter(|p| p.is_dir())
            .collect();
        if let Some(sel) = deck_selected_dir.as_deref() {
            let mut cur = sel.parent();
            while let Some(anc) = cur {
                if anc.is_dir() {
                    deck_expanded_dirs.insert(anc.to_path_buf());
                }
                cur = anc.parent();
            }
        }

        Self {
            audio,
            params: cfg.params,
            shared_params,
            shared_telemetry,
            telemetry: Telemetry::default(),
            in_meters: [MeterBallistics::default(); 4],
            out_meters: [MeterBallistics::default(); 2],
            lr_diff_db_smooth: 0.0,
            spectrum_smooth: [0.0; SPECTRUM_BANDS],
            spectrum_peak: [0.0; SPECTRUM_BANDS],
            mic_spectrum_smooth: [0.0; SPECTRUM_BANDS],
            buf_frames_sum: 0,
            buf_frames_samples: 0,
            last_buf_sample_time: now,
            language: cfg.language,
            theme: cfg.theme,
            tray,
            hidden_in_tray: false,
            camera: cfg.camera,
            dragging_eq_band: None,
            dragging_stage_item: None,
            core_collapsed: cfg.core_collapsed,
            fx_collapsed: cfg.fx_collapsed,
            show_3d: cfg.show_3d,
            show_spectrum: cfg.show_spectrum,
            show_deck: cfg.show_deck,
            obs_black_mode: cfg.obs_black_mode,
            wf_edge_fade: cfg.wf_edge_fade,
            wf_edge_fade_width: cfg.wf_edge_fade_width,
            osc_enabled: cfg.osc_enabled,
            osc_port: cfg.osc_port,
            osc_mappings: cfg.osc_mappings,
            osc_offsets: crate::osc::OscOffsets::default(),
            osc_debug_filter: String::new(),
            effective_params: DspParams::default(),
            osc: crate::osc::OscServer::new(),
            show_settings: false,
            deck_roots,
            deck_expanded_dirs,
            deck_subdir_cache: HashMap::new(),
            deck_selected_dir,
            deck_tracks,
            deck_search: String::new(),
            deck_play_mode: cfg.deck_play_mode,
            deck_brake_sec: cfg.deck_brake_sec,
            deck_wf_window_sec: 10.0,
            deck_queued_next: None,
            deck_shuffle_next: None,
            deck_rng_state: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64 | 1)
                .unwrap_or(0x9E37_79B9_7F4A_7C15),
            last_show_3d: cfg.show_3d,
            window_width: cfg.window_width,
            window_height: cfg.window_height,
            window_maximized: cfg.window_maximized,
            pending_win_w: cfg.window_width,
            pending_win_h: cfg.window_height,
            startup_trimmed: false,
            start_time: now,
            last_frame_time: now,
            last_saved_cfg: initial_serialized,
            last_save_check: now,
        }
    }

    fn snapshot_config(&self) -> AppConfig {
        let input_device = self
            .audio
            .selected_input
            .and_then(|i| self.audio.input_devices.get(i))
            .map(|d| d.name.clone());
        let output_device = self
            .audio
            .selected_output
            .and_then(|i| self.audio.output_devices.get(i))
            .map(|d| d.name.clone());
        let monitor_device = match self.audio.selected_monitor {
            Some(i) => self
                .audio
                .output_devices
                .get(i)
                .map(|d| d.name.clone()),
            None => Some(String::new()),
        };

            let deck_output_device = self
                .audio
                .selected_deck_output
                .and_then(|i| self.audio.output_devices.get(i))
                .map(|d| d.name.clone());

            AppConfig {
                language: self.language,
                theme: self.theme,
                backend: self.audio.backend,
                buffer_mode: self.audio.buffer_mode,
                input_device,
                output_device,
                monitor_device,
                deck_output_device,
            params: self.params.clone(),
            show_3d: self.show_3d,
            show_spectrum: self.show_spectrum,
            show_deck: self.show_deck,
            obs_black_mode: self.obs_black_mode,
            wf_edge_fade: self.wf_edge_fade,
            wf_edge_fade_width: self.wf_edge_fade_width,
            osc_enabled: self.osc_enabled,
            osc_port: self.osc_port,
            osc_mappings: self.osc_mappings.clone(),
            deck_play_mode: self.deck_play_mode,
            deck_brake_sec: self.deck_brake_sec,
            deck_last_folder: self
                .deck_selected_dir
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            deck_expanded_dirs: self
                .deck_expanded_dirs
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            window_width: self.window_width,
            window_height: self.window_height,
            window_maximized: self.window_maximized,
            core_collapsed: self.core_collapsed,
            fx_collapsed: self.fx_collapsed,
            camera: self.camera,
        }
    }

    fn save_config_if_changed(&mut self) {
        let cfg = self.snapshot_config();
        let serialized = cfg.serialize();
        if serialized != self.last_saved_cfg {
            cfg.save();
            self.last_saved_cfg = serialized;
        }
    }

    /// Load a platform system CJK font as fallback so Chinese device names and UI labels render cleanly.
    fn configure_cjk_fonts(ctx: &egui::Context) {
        #[cfg(target_os = "windows")]
        let candidates: &[&str] = &[
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyh.ttf",
            r"C:\Windows\Fonts\Deng.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
        ];

        #[cfg(target_os = "macos")]
        let candidates: &[&str] = &[
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ];

        #[cfg(target_os = "linux")]
        let candidates: &[&str] = &[
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/TTF/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/wenquanyi/wqy-zenhei/wqy-zenhei.ttc",
        ];

        #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
        let candidates: &[&str] = &[];

        let mut fonts = egui::FontDefinitions::default();
        if let Some(font_bytes) = candidates.iter().find_map(|p| std::fs::read(p).ok()) {
            fonts.font_data.insert(
                "cjk_fallback".to_owned(),
                Arc::new(egui::FontData::from_owned(font_bytes)),
            );
            if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
                family.push("cjk_fallback".to_owned());
            }
            if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
                family.push("cjk_fallback".to_owned());
            }
        }

        // Extra symbol / math-alphanumeric / Hangul fallbacks for styled Unicode titles
        // (e.g. Bilibili "𝐇𝐢-𝐑𝐞𝐬" math-bold letters, music symbols, Korean/special song tags).
        #[cfg(target_os = "windows")]
        let extra_fallbacks: &[(&str, &str)] = &[
            ("win_symbol_fallback", r"C:\Windows\Fonts\seguisym.ttf"),
            ("win_math_fallback", r"C:\Windows\Fonts\cambria.ttc"),
            ("win_hangul_fallback", r"C:\Windows\Fonts\malgun.ttf"),
        ];
        #[cfg(not(target_os = "windows"))]
        let extra_fallbacks: &[(&str, &str)] = &[];

        for &(name, path) in extra_fallbacks {
            if let Ok(bytes) = std::fs::read(path) {
                fonts
                    .font_data
                    .insert(name.to_owned(), Arc::new(egui::FontData::from_owned(bytes)));
                if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
                    family.push(name.to_owned());
                }
                if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
                    family.push(name.to_owned());
                }
            }
        }

        ctx.set_fonts(fonts);
    }

    fn linear_to_dbfs_str(level: f32) -> String {
        if level < 1e-4 {
            "  -∞ dB".to_string()
        } else {
            let db = 20.0 * level.log10();
            format!("{db:5.1} dB")
        }
    }

    fn draw_eq_curve(&mut self, ui: &mut egui::Ui) {
        let width = ui.available_width().max(180.0);
        let height = 130.0;
        let (rect, response) =
            ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::click_and_drag());
        let painter = ui.painter_at(rect);

        // Dark studio canvas in Dark Mode; FL Studio soft slate-gray in Light Mode
        let dark = ui.visuals().dark_mode;
        painter.rect_filled(
            rect,
            6.0,
            if dark {
                egui::Color32::from_rgb(16, 19, 26)
            } else {
                egui::Color32::from_rgb(56, 63, 74)
            },
        );
        painter.rect_stroke(
            rect,
            6.0,
            egui::Stroke::new(
                1.0_f32,
                if dark {
                    egui::Color32::from_gray(48)
                } else {
                    egui::Color32::from_rgb(145, 154, 168)
                },
            ),
            egui::StrokeKind::Inside,
        );

        let f_min = 20.0_f32;
        let f_max = 20_000.0_f32;
        let log_min = f_min.ln();
        let log_max = f_max.ln();
        let db_range = 15.0_f32; // -15 dB .. +15 dB

        let freq_to_x = |f: f32| -> f32 {
            let t = ((f.clamp(f_min, f_max).ln() - log_min) / (log_max - log_min)).clamp(0.0, 1.0);
            rect.left() + t * rect.width()
        };
        let db_to_y = |db: f32| -> f32 {
            let t = (0.5 - (db.clamp(-db_range, db_range) / (2.0 * db_range))).clamp(0.0, 1.0);
            rect.top() + t * rect.height()
        };
        let y_to_db = |y: f32| -> f32 {
            let t = ((y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
            ((0.5 - t) * 2.0 * db_range).clamp(-12.0, 12.0)
        };
        let x_to_freq = |x: f32| -> f32 {
            let t = ((x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
            (log_min + t * (log_max - log_min)).exp()
        };

        // Vertical log-frequency grid lines
        let grid_freqs = [50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0];
        for f in grid_freqs {
            let x = freq_to_x(f);
            painter.line_segment(
                [egui::pos2(x, rect.top() + 2.0), egui::pos2(x, rect.bottom() - 14.0)],
                egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(90, 100, 120, 32)),
            );
        }
        for (f, lbl) in [(100.0, "100"), (1000.0, "1k"), (10000.0, "10k")] {
            painter.text(
                egui::pos2(freq_to_x(f), rect.bottom() - 3.0),
                egui::Align2::CENTER_BOTTOM,
                lbl,
                egui::FontId::monospace(9.5),
                egui::Color32::from_gray(115),
            );
        }

        // Horizontal dB grid lines
        for db in [-12.0, -6.0, 0.0, 6.0, 12.0] {
            let y = db_to_y(db);
            let col = if db == 0.0 {
                egui::Color32::from_rgba_unmultiplied(150, 160, 180, 90)
            } else {
                egui::Color32::from_rgba_unmultiplied(90, 100, 120, 32)
            };
            painter.line_segment(
                [egui::pos2(rect.left() + 2.0, y), egui::pos2(rect.right() - 2.0, y)],
                egui::Stroke::new(1.0_f32, col),
            );
        }

        let sr = self.audio.active_sample_rate.max(48_000) as f32;
        let freqs = [
            self.params.eq_low_freq_hz,
            self.params.eq_mid_freq_hz,
            self.params.eq_high_freq_hz,
        ];
        let gains = [
            self.params.eq_low_db,
            self.params.eq_mid_db,
            self.params.eq_high_db,
        ];
        let qs = [
            self.params.eq_low_q,
            self.params.eq_mid_q,
            self.params.eq_high_q,
        ];
        let curve = EqResponseCurve::new(
            sr,
            self.params.hpf_enabled,
            self.params.eq_enabled,
            self.params.eq_low_cut_hz,
            self.params.eq_high_cut_hz,
            freqs,
            qs,
            gains,
        );

        let samples = 72;
        let zero_y = db_to_y(0.0);
        let band_colors = [
            egui::Color32::from_rgb(255, 130, 85),  // Low (coral-orange)
            egui::Color32::from_rgb(70, 220, 235),  // Mid (cyan)
            egui::Color32::from_rgb(150, 145, 255), // High (violet-blue)
        ];

        // FabFilter Pro-Q style live real-time spectrum silhouette behind the EQ curve
        if self.audio.is_running {
            let mut spec_pts = Vec::with_capacity(SPECTRUM_BANDS);
            let mut spec_mesh = egui::Mesh::default();
            let top_col = egui::Color32::from_rgba_unmultiplied(70, 195, 235, 50);
            let bot_col = egui::Color32::from_rgba_unmultiplied(40, 110, 180, 8);
            let bottom_y = rect.bottom() - 2.0;
            for (i, &band_val) in self.mic_spectrum_smooth.iter().enumerate() {
                let f = spectrum_band_freq_hz(i);
                let x = freq_to_x(f);
                let v = band_val.clamp(0.0, 1.0);
                let y = bottom_y - v * (rect.height() - 10.0);
                spec_pts.push(egui::pos2(x, y));
                spec_mesh.colored_vertex(egui::pos2(x, bottom_y), bot_col);
                spec_mesh.colored_vertex(egui::pos2(x, y), top_col);
                if i > 0 {
                    let base = (i * 2) as u32;
                    spec_mesh.add_triangle(base - 2, base - 1, base);
                    spec_mesh.add_triangle(base - 1, base + 1, base);
                }
            }
            painter.add(egui::Shape::mesh(spec_mesh));
            painter.add(egui::Shape::line(
                spec_pts,
                egui::Stroke::new(
                    1.0_f32,
                    egui::Color32::from_rgba_unmultiplied(95, 215, 245, 95),
                ),
            ));
        }

        // Subtle per-band translucent fills
        for (b, &col) in band_colors.iter().enumerate() {
            if gains[b].abs() < 0.05 {
                continue;
            }
            let fill_col = egui::Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 28);
            let mut mesh = egui::Mesh::default();
            for i in 0..=samples {
                let t = i as f32 / samples as f32;
                let f = (log_min + t * (log_max - log_min)).exp();
                let x = rect.left() + t * rect.width();
                let y = db_to_y(curve.band_db(b, f));
                mesh.colored_vertex(egui::pos2(x, zero_y), fill_col);
                mesh.colored_vertex(egui::pos2(x, y), fill_col);
                if i > 0 {
                    let base = (i * 2) as u32;
                    mesh.add_triangle(base - 2, base - 1, base);
                    mesh.add_triangle(base - 1, base + 1, base);
                }
            }
            painter.add(egui::Shape::mesh(mesh));
        }

        // Composite EQ curve glow fill + crisp gold line
        let mut total_pts = Vec::with_capacity(samples + 1);
        let mut total_mesh = egui::Mesh::default();
        let gold_fill = egui::Color32::from_rgba_unmultiplied(255, 200, 70, 36);
        for i in 0..=samples {
            let t = i as f32 / samples as f32;
            let f = (log_min + t * (log_max - log_min)).exp();
            let x = rect.left() + t * rect.width();
            let y = db_to_y(curve.total_db(f));
            total_pts.push(egui::pos2(x, y));
            total_mesh.colored_vertex(egui::pos2(x, zero_y), egui::Color32::TRANSPARENT);
            total_mesh.colored_vertex(egui::pos2(x, y), gold_fill);
            if i > 0 {
                let base = (i * 2) as u32;
                total_mesh.add_triangle(base - 2, base - 1, base);
                total_mesh.add_triangle(base - 1, base + 1, base);
            }
        }
        painter.add(egui::Shape::mesh(total_mesh));
        painter.add(egui::Shape::line(
            total_pts,
            egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(255, 204, 72)),
        ));

        // 5 draggable FabFilter-style band nodes:
        // 0 = Low Cut (HPF, X-only), 1..=3 = Low/Mid/High (X=Freq, Y=Gain), 4 = High Cut (LPF, X-only)
        let lc_hz = self.params.eq_low_cut_hz;
        let hc_hz = self.params.eq_high_cut_hz;
        let node_positions: [egui::Pos2; 5] = [
            egui::pos2(freq_to_x(lc_hz), db_to_y(if lc_hz <= 21.0 { 0.0 } else { -3.0 })),
            egui::pos2(freq_to_x(freqs[0]), db_to_y(gains[0])),
            egui::pos2(freq_to_x(freqs[1]), db_to_y(gains[1])),
            egui::pos2(freq_to_x(freqs[2]), db_to_y(gains[2])),
            egui::pos2(
                freq_to_x(hc_hz),
                db_to_y(if hc_hz >= 19_900.0 { 0.0 } else { -3.0 }),
            ),
        ];
        let node_colors: [egui::Color32; 5] = [
            egui::Color32::from_rgb(255, 95, 95),   // Low Cut
            band_colors[0],                         // Low Shelf
            band_colors[1],                         // Mid Peak
            band_colors[2],                         // High Shelf
            egui::Color32::from_rgb(245, 115, 205), // High Cut
        ];

        // Handle drag start / move / end and double-click reset
        if response.drag_started() {
            if let Some(pos) = response.interact_pointer_pos() {
                self.dragging_eq_band = node_positions
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        a.distance_sq(pos)
                            .partial_cmp(&b.distance_sq(pos))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .filter(|(_, p)| p.distance(pos) < 28.0)
                    .map(|(idx, _)| idx);
            }
        }
        if response.dragged() {
            if let (Some(band), Some(pos)) = (self.dragging_eq_band, response.interact_pointer_pos())
            {
                let new_db = (y_to_db(pos.y) * 10.0).round() * 0.1;
                match band {
                    0 => {
                        self.params.eq_low_cut_hz = x_to_freq(pos.x)
                            .clamp(EQ_LOW_CUT_RANGE.0, EQ_LOW_CUT_RANGE.1)
                            .round();
                    }
                    1 => {
                        let (f_lo, f_hi) = EQ_BAND_FREQ_RANGES[0];
                        self.params.eq_low_db = new_db;
                        self.params.eq_low_freq_hz = x_to_freq(pos.x).clamp(f_lo, f_hi).round();
                    }
                    2 => {
                        let (f_lo, f_hi) = EQ_BAND_FREQ_RANGES[1];
                        self.params.eq_mid_db = new_db;
                        self.params.eq_mid_freq_hz = x_to_freq(pos.x).clamp(f_lo, f_hi).round();
                    }
                    3 => {
                        let (f_lo, f_hi) = EQ_BAND_FREQ_RANGES[2];
                        self.params.eq_high_db = new_db;
                        self.params.eq_high_freq_hz = x_to_freq(pos.x).clamp(f_lo, f_hi).round();
                    }
                    4 => {
                        self.params.eq_high_cut_hz = x_to_freq(pos.x)
                            .clamp(EQ_HIGH_CUT_RANGE.0, EQ_HIGH_CUT_RANGE.1)
                            .round();
                    }
                    _ => {}
                }
            }
        }
        if response.drag_stopped() {
            self.dragging_eq_band = None;
        }
        if response.double_clicked() {
            if let Some(pos) = response.interact_pointer_pos() {
                if let Some((band, _)) = node_positions
                    .iter()
                    .enumerate()
                    .find(|(_, p)| p.distance(pos) < 20.0)
                {
                    match band {
                        0 => self.params.eq_low_cut_hz = EQ_LOW_CUT_RANGE.0,
                        1 => {
                            self.params.eq_low_db = 0.0;
                            self.params.eq_low_freq_hz = EQ_BAND_FREQS[0];
                            self.params.eq_low_q = 0.71;
                        }
                        2 => {
                            self.params.eq_mid_db = 0.0;
                            self.params.eq_mid_freq_hz = EQ_BAND_FREQS[1];
                            self.params.eq_mid_q = 1.0;
                        }
                        3 => {
                            self.params.eq_high_db = 0.0;
                            self.params.eq_high_freq_hz = EQ_BAND_FREQS[2];
                            self.params.eq_high_q = 0.71;
                        }
                        4 => self.params.eq_high_cut_hz = EQ_HIGH_CUT_RANGE.1,
                        _ => {}
                    }
                }
            }
        }

        let hover_pos = response.hover_pos();
        // Mouse wheel while hovering a Low/Mid/High node adjusts its Q / Bandwidth (FL / FabFilter style)
        if let Some(hp) = hover_pos {
            let scroll_y = ui.input(|i| i.raw_scroll_delta.y);
            if scroll_y.abs() > 0.1 {
                if let Some((band, _)) = node_positions
                    .iter()
                    .enumerate()
                    .find(|(_, p)| p.distance(hp) < 16.0)
                {
                    let factor = if scroll_y > 0.0 { 1.12 } else { 1.0 / 1.12 };
                    match band {
                        1 => self.params.eq_low_q = (self.params.eq_low_q * factor).clamp(0.35, 2.5),
                        2 => self.params.eq_mid_q = (self.params.eq_mid_q * factor).clamp(0.3, 6.0),
                        3 => self.params.eq_high_q = (self.params.eq_high_q * factor).clamp(0.35, 2.5),
                        _ => {}
                    }
                }
            }
        }

        for (i, &pos) in node_positions.iter().enumerate() {
            let col = node_colors[i];
            let is_active = self.dragging_eq_band == Some(i)
                || hover_pos.is_some_and(|hp| hp.distance(pos) < 14.0);
            if is_active {
                painter.circle_filled(
                    pos,
                    10.0,
                    egui::Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 60),
                );
            }
            painter.circle_filled(pos, if is_active { 6.0 } else { 4.8 }, col);
            painter.circle_stroke(
                pos,
                if is_active { 6.0 } else { 4.8 },
                egui::Stroke::new(1.2_f32, egui::Color32::from_rgb(20, 22, 28)),
            );
            if is_active {
                let lbl = match i {
                    0 => format!("LC {}", Self::format_freq_hz(lc_hz)),
                    1 => format!(
                        "{} {:+.1}dB Q{:.2}",
                        Self::format_freq_hz(freqs[0]),
                        gains[0],
                        qs[0]
                    ),
                    2 => format!(
                        "{} {:+.1}dB Q{:.2}",
                        Self::format_freq_hz(freqs[1]),
                        gains[1],
                        qs[1]
                    ),
                    3 => format!(
                        "{} {:+.1}dB Q{:.2}",
                        Self::format_freq_hz(freqs[2]),
                        gains[2],
                        qs[2]
                    ),
                    4 => format!("HC {}", Self::format_freq_hz(hc_hz)),
                    _ => String::new(),
                };
                let text_x = pos.x.clamp(rect.left() + 44.0, rect.right() - 44.0);
                painter.text(
                    egui::pos2(text_x, (pos.y - 12.0).max(rect.top() + 12.0)),
                    egui::Align2::CENTER_BOTTOM,
                    lbl,
                    egui::FontId::monospace(10.0),
                    egui::Color32::WHITE,
                );
            }
        }
    }

    fn format_mm_ss(sec: f32) -> String {
        let s = sec.max(0.0).round() as u64;
        format!("{:02}:{:02}", s / 60, s % 60)
    }

    fn format_file_size(bytes: u64) -> String {
        if bytes >= 1_048_576 {
            format!("{:.1} MB", bytes as f64 / 1_048_576.0)
        } else {
            format!("{} KB", bytes / 1024)
        }
    }

    fn deck_select_folder(&mut self, dir: PathBuf) {
        self.deck_tracks = scan_audio_tracks(&dir);
        self.deck_selected_dir = Some(dir);
        self.deck_shuffle_next = None;
        self.deck_ensure_shuffle_next();
    }

    fn deck_next_rand(&mut self) -> u64 {
        let mut x = self.deck_rng_state;
        if x == 0 {
            x = 0x9E37_79B9_7F4A_7C15;
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.deck_rng_state = x;
        x
    }

    fn deck_ensure_shuffle_next(&mut self) {
        if self.deck_play_mode != DeckPlayMode::Shuffle || self.deck_tracks.is_empty() {
            return;
        }
        let cur_path = self.audio.deck.current_path();
        let valid = self.deck_shuffle_next.as_deref().is_some_and(|p| {
            self.deck_tracks.iter().any(|t| t.path == p)
                && (self.deck_tracks.len() <= 1 || cur_path.as_deref() != Some(p))
        });
        if valid {
            return;
        }
        let len = self.deck_tracks.len();
        if len == 1 {
            self.deck_shuffle_next = Some(self.deck_tracks[0].path.clone());
            return;
        }
        for _ in 0..8 {
            let idx = (self.deck_next_rand() as usize) % len;
            let cand = &self.deck_tracks[idx].path;
            if cur_path.as_deref() != Some(cand.as_path()) {
                self.deck_shuffle_next = Some(cand.clone());
                return;
            }
        }
        self.deck_shuffle_next = Some(self.deck_tracks[0].path.clone());
    }

    /// Preview the upcoming track for `"Up Next: Artist - Title"` display.
    /// Returns `(display_label, is_manually_queued)`.
    fn deck_peek_next_display(&self) -> Option<(String, bool)> {
        if let Some(q) = &self.deck_queued_next {
            return Some((q.display_artist_title(), true));
        }
        if self.deck_tracks.is_empty() {
            return None;
        }
        let cur_path = self.audio.deck.current_path();
        let cur_idx = cur_path
            .as_deref()
            .and_then(|cp| self.deck_tracks.iter().position(|t| t.path == cp));

        let next_entry = match self.deck_play_mode {
            DeckPlayMode::Single => None,
            DeckPlayMode::RepeatOne => cur_idx.and_then(|i| self.deck_tracks.get(i)),
            DeckPlayMode::Sequential => match cur_idx {
                Some(i) => self.deck_tracks.get(i + 1),
                None => self.deck_tracks.first(),
            },
            DeckPlayMode::RepeatList => {
                let idx = cur_idx.map(|i| (i + 1) % self.deck_tracks.len()).unwrap_or(0);
                self.deck_tracks.get(idx)
            }
            DeckPlayMode::Shuffle => self
                .deck_shuffle_next
                .as_deref()
                .and_then(|p| self.deck_tracks.iter().find(|t| t.path == p)),
        };
        next_entry.map(|t| (t.display_artist_title(), false))
    }

    fn deck_advance_on_end(&mut self) {
        if let Some(queued) = self.deck_queued_next.take() {
            self.audio.deck.load_and_play(queued.path);
            self.deck_shuffle_next = None;
            self.deck_ensure_shuffle_next();
            return;
        }
        if self.deck_tracks.is_empty() {
            return;
        }
        let cur_path = self.audio.deck.current_path();
        let cur_idx = cur_path
            .as_deref()
            .and_then(|cp| self.deck_tracks.iter().position(|t| t.path == cp))
            .unwrap_or(0);

        let next_path = match self.deck_play_mode {
            DeckPlayMode::Single | DeckPlayMode::RepeatOne => None,
            DeckPlayMode::Sequential => self.deck_tracks.get(cur_idx + 1).map(|t| t.path.clone()),
            DeckPlayMode::RepeatList => {
                let idx = (cur_idx + 1) % self.deck_tracks.len();
                Some(self.deck_tracks[idx].path.clone())
            }
            DeckPlayMode::Shuffle => {
                self.deck_ensure_shuffle_next();
                self.deck_shuffle_next.take()
            }
        };

        if let Some(p) = next_path {
            self.audio.deck.load_and_play(p);
            self.deck_ensure_shuffle_next();
        }
    }

    fn deck_step_track(&mut self, delta: isize, auto_play: bool) {
        if delta > 0 {
            if let Some(queued) = self.deck_queued_next.take() {
                if auto_play {
                    self.audio.deck.load_and_play(queued.path);
                } else {
                    self.audio.deck.load_paused(queued.path);
                }
                self.deck_shuffle_next = None;
                self.deck_ensure_shuffle_next();
                return;
            }
        }
        if self.deck_tracks.is_empty() {
            return;
        }
        let next_path = if delta > 0 && self.deck_play_mode == DeckPlayMode::Shuffle {
            self.deck_ensure_shuffle_next();
            self.deck_shuffle_next
                .take()
                .unwrap_or_else(|| self.deck_tracks[0].path.clone())
        } else {
            let cur_path = self.audio.deck.current_path();
            let cur_idx = cur_path
                .as_deref()
                .and_then(|cp| self.deck_tracks.iter().position(|t| t.path == cp))
                .unwrap_or(0);
            let len = self.deck_tracks.len() as isize;
            let next_idx = (cur_idx as isize + delta).rem_euclid(len) as usize;
            self.deck_tracks[next_idx].path.clone()
        };
        if auto_play {
            self.audio.deck.load_and_play(next_path);
        } else {
            self.audio.deck.load_paused(next_path);
        }
        self.deck_ensure_shuffle_next();
    }

    /// VirtualDJ-style 3-band RGB scrolling waveform (centered playhead) + full-track overview seek bar.
    fn draw_deck_waveform(&mut self, ui: &mut egui::Ui) {
        let s = self.language.strings();
        let width = ui.available_width().max(240.0);
        let pos_sec = self.audio.deck.position_sec();
        let wf_opt = self.audio.deck.waveform();
        let dur_sec = wf_opt
            .as_ref()
            .map(|w| w.duration_sec)
            .unwrap_or_else(|| self.audio.deck.duration_sec())
            .max(0.1);

        // 1. Zoomed scrolling RGB waveform (mouse-wheel zoomable, centered on playhead)
        let scroll_h = 52.0;
        let (rect, resp) =
            ui.allocate_exact_size(egui::vec2(width, scroll_h), egui::Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        let dark = ui.visuals().dark_mode;
        let obs_blk = self.obs_black_mode;
        let wf_bg = if obs_blk {
            egui::Color32::BLACK
        } else if dark {
            egui::Color32::from_rgb(10, 12, 16)
        } else {
            egui::Color32::from_rgb(54, 61, 72)
        };
        painter.rect_filled(rect, if obs_blk { 0.0 } else { 4.0 }, wf_bg);
        if !obs_blk {
            painter.rect_stroke(
                rect,
                4.0,
                egui::Stroke::new(
                    1.0_f32,
                    if dark {
                        egui::Color32::from_gray(42)
                    } else {
                        egui::Color32::from_rgb(145, 154, 168)
                    },
                ),
                egui::StrokeKind::Inside,
            );
        }

        // Mouse-wheel zoom over the scrolling waveform (1.5 s .. 30.0 s); double-click resets to 10.0 s
        if resp.double_clicked() {
            self.deck_wf_window_sec = 10.0;
        }
        if resp.hovered() {
            let scroll_y = ui.input(|i| i.raw_scroll_delta.y);
            if scroll_y.abs() > 0.01 {
                let factor = if scroll_y > 0.0 { 0.86 } else { 1.0 / 0.86 };
                self.deck_wf_window_sec = (self.deck_wf_window_sec * factor).clamp(1.5, 30.0);
                ui.ctx().request_repaint();
            }
        }
        let window_sec = self.deck_wf_window_sec.clamp(1.5, 30.0);
        if resp.dragged() && dur_sec > 0.1 {
            let delta_sec = -(resp.drag_delta().x / rect.width().max(1.0)) * window_sec;
            let new_frac = ((pos_sec + delta_sec) / dur_sec).clamp(0.0, 0.999);
            self.audio.deck.seek_fraction(new_frac);
        }

        let mid_y = rect.center().y;
        let half_h = (rect.height() * 0.46).max(6.0);
        let cx = rect.center().x;

        if let Some(wf) = wf_opt.as_ref() {
            if !wf.cols.is_empty() {
                let start_sec = pos_sec - window_sec * 0.5;
                let inner_w = (rect.width() - 4.0).max(4.0);
                let n_pts = (inner_w.ceil() as usize).clamp(2, 2048);
                let cols_len = wf.cols.len();
                let sec_per_px = window_sec / (n_pts - 1) as f32;

                // Single GPU triangle-strip Mesh with linear interpolation (zoomed in)
                // and peak/color pooling (zoomed out) -> silky-smooth, zero stair-stepping!
                let mut mesh = egui::Mesh::default();
                let mut top_outline = Vec::with_capacity(n_pts);
                let mut bot_outline = Vec::with_capacity(n_pts);
                let mut prev_valid = false;

                for i in 0..n_pts {
                    let frac_x = i as f32 / (n_pts - 1) as f32;
                    let x = rect.left() + 2.0 + frac_x * inner_w;
                    let t = start_sec + frac_x * window_sec;
                    if t < 0.0 || t > wf.duration_sec {
                        prev_valid = false;
                        continue;
                    }

                    let col_f = t * WAVEFORM_COLS_PER_SEC;
                    let span_cols = sec_per_px * WAVEFORM_COLS_PER_SEC;
                    let (peak_norm, r, g, b) = if span_cols <= 1.2 {
                        // Zoomed in: smooth linear interpolation between adjacent 10 ms columns
                        let idx0 = (col_f.floor() as usize).min(cols_len - 1);
                        let idx1 = (idx0 + 1).min(cols_len - 1);
                        let f = (col_f - idx0 as f32).clamp(0.0, 1.0);
                        let c0 = wf.cols[idx0];
                        let c1 = wf.cols[idx1];
                        let p = (c0.peak as f32 + (c1.peak as f32 - c0.peak as f32) * f) / 255.0;
                        let cr = c0.r as f32 + (c1.r as f32 - c0.r as f32) * f;
                        let cg = c0.g as f32 + (c1.g as f32 - c0.g as f32) * f;
                        let cb = c0.b as f32 + (c1.b as f32 - c0.b as f32) * f;
                        (p, cr as u8, cg as u8, cb as u8)
                    } else {
                        // Zoomed out: pool max peak & average RGB across the pixel's time span
                        let half_span = span_cols * 0.5;
                        let lo = ((col_f - half_span).floor().max(0.0) as usize).min(cols_len - 1);
                        let hi = ((col_f + half_span).ceil().max(0.0) as usize).min(cols_len - 1);
                        let mut max_p = 0u8;
                        let mut sum_r = 0u32;
                        let mut sum_g = 0u32;
                        let mut sum_b = 0u32;
                        let mut cnt = 0u32;
                        for c in &wf.cols[lo..=hi] {
                            if c.peak > max_p {
                                max_p = c.peak;
                            }
                            sum_r += c.r as u32;
                            sum_g += c.g as u32;
                            sum_b += c.b as u32;
                            cnt += 1;
                        }
                        let cnt = cnt.max(1);
                        (
                            max_p as f32 / 255.0,
                            (sum_r / cnt) as u8,
                            (sum_g / cnt) as u8,
                            (sum_b / cnt) as u8,
                        )
                    };

                    let amp = (peak_norm * half_h).max(0.6);
                    let alpha = if x < cx { 175 } else { 245 };
                    let color = egui::Color32::from_rgba_unmultiplied(r, g, b, alpha);
                    let top_p = egui::pos2(x, mid_y - amp);
                    let bot_p = egui::pos2(x, mid_y + amp);
                    top_outline.push(top_p);
                    bot_outline.push(bot_p);

                    let v_base = mesh.vertices.len() as u32;
                    mesh.colored_vertex(top_p, color);
                    mesh.colored_vertex(bot_p, color);
                    if prev_valid && v_base >= 2 {
                        mesh.add_triangle(v_base - 2, v_base - 1, v_base);
                        mesh.add_triangle(v_base - 1, v_base + 1, v_base);
                    }
                    prev_valid = true;
                }
                painter.add(egui::Shape::mesh(mesh));
                if top_outline.len() >= 2 {
                    let edge_col = egui::Color32::from_rgba_unmultiplied(255, 255, 255, 38);
                    painter.add(egui::Shape::line(top_outline, egui::Stroke::new(0.8_f32, edge_col)));
                    painter.add(egui::Shape::line(bot_outline, egui::Stroke::new(0.8_f32, edge_col)));
                }

                // 1-second ruler ticks & zoom badge (hidden in OBS Pure-Black mode for clean keying)
                if !obs_blk {
                    let first_tick = start_sec.floor().max(0.0) as i32;
                    let last_tick = (start_sec + window_sec).ceil().min(wf.duration_sec) as i32;
                    for sec in first_tick..=last_tick {
                        let frac = (sec as f32 - start_sec) / window_sec;
                        let tx = rect.left() + 2.0 + frac * (rect.width() - 4.0);
                        let tick_h = if sec % 4 == 0 { 6.0 } else { 3.0 };
                        let tick_col = if sec % 4 == 0 {
                            egui::Color32::from_rgb(70, 195, 235)
                        } else {
                            egui::Color32::from_gray(85)
                        };
                        painter.line_segment(
                            [
                                egui::pos2(tx, rect.top() + 1.0),
                                egui::pos2(tx, rect.top() + 1.0 + tick_h),
                            ],
                            egui::Stroke::new(1.5_f32, tick_col),
                        );
                        painter.line_segment(
                            [
                                egui::pos2(tx, rect.bottom() - 1.0 - tick_h),
                                egui::pos2(tx, rect.bottom() - 1.0),
                            ],
                            egui::Stroke::new(1.5_f32, tick_col),
                        );
                    }

                    // Subtle zoom window badge in top-right corner
                    painter.text(
                        egui::pos2(rect.right() - 5.0, rect.top() + 3.0),
                        egui::Align2::RIGHT_TOP,
                        format!("{:.1}s", window_sec),
                        egui::FontId::monospace(9.0),
                        egui::Color32::from_rgba_unmultiplied(200, 215, 235, 130),
                    );
                }
            }
        } else {
            let msg = if self.audio.deck.current_path().is_some() {
                s.deck_scanning_wf
            } else {
                s.deck_no_track
            };
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                msg,
                egui::FontId::proportional(11.5),
                egui::Color32::from_gray(125),
            );
        }

        // Optional silky left/right edge fade-in / fade-out gradient mask
        if self.wf_edge_fade {
            let fade_w = (rect.width() * self.wf_edge_fade_width.clamp(0.05, 0.45))
                .min(rect.width() * 0.46);
            if fade_w >= 4.0 {
                let [br, bg, bb, _] = wf_bg.to_array();
                let c_solid = egui::Color32::from_rgba_unmultiplied(br, bg, bb, 255);
                let c_mid = egui::Color32::from_rgba_unmultiplied(br, bg, bb, 105);
                let c_clear = egui::Color32::from_rgba_unmultiplied(br, bg, bb, 0);
                let y0 = rect.top();
                let y1 = rect.bottom();
                let mut fade_mesh = egui::Mesh::default();

                let push_h_grad = |m: &mut egui::Mesh,
                                   x_a: f32,
                                   x_b: f32,
                                   col_a: egui::Color32,
                                   col_b: egui::Color32| {
                    let base = m.vertices.len() as u32;
                    m.vertices.push(egui::epaint::Vertex {
                        pos: egui::pos2(x_a, y0),
                        uv: egui::epaint::WHITE_UV,
                        color: col_a,
                    });
                    m.vertices.push(egui::epaint::Vertex {
                        pos: egui::pos2(x_b, y0),
                        uv: egui::epaint::WHITE_UV,
                        color: col_b,
                    });
                    m.vertices.push(egui::epaint::Vertex {
                        pos: egui::pos2(x_b, y1),
                        uv: egui::epaint::WHITE_UV,
                        color: col_b,
                    });
                    m.vertices.push(egui::epaint::Vertex {
                        pos: egui::pos2(x_a, y1),
                        uv: egui::epaint::WHITE_UV,
                        color: col_a,
                    });
                    m.indices.extend_from_slice(&[
                        base,
                        base + 1,
                        base + 2,
                        base,
                        base + 2,
                        base + 3,
                    ]);
                };

                // Left fade-out (solid -> mid -> clear)
                let lx0 = rect.left();
                let lxm = lx0 + fade_w * 0.45;
                let lx1 = lx0 + fade_w;
                push_h_grad(&mut fade_mesh, lx0, lxm, c_solid, c_mid);
                push_h_grad(&mut fade_mesh, lxm, lx1, c_mid, c_clear);

                // Right fade-in (clear -> mid -> solid)
                let rx1 = rect.right();
                let rxm = rx1 - fade_w * 0.45;
                let rx0 = rx1 - fade_w;
                push_h_grad(&mut fade_mesh, rx0, rxm, c_clear, c_mid);
                push_h_grad(&mut fade_mesh, rxm, rx1, c_mid, c_solid);

                painter.add(egui::Shape::mesh(fade_mesh));
            }
        }

        // Center VirtualDJ white playhead needle + triangle caret
        painter.line_segment(
            [egui::pos2(cx, rect.top()), egui::pos2(cx, rect.bottom())],
            egui::Stroke::new(1.6_f32, egui::Color32::from_rgb(245, 248, 255)),
        );
        painter.add(egui::Shape::convex_polygon(
            vec![
                egui::pos2(cx - 4.5, rect.bottom()),
                egui::pos2(cx + 4.5, rect.bottom()),
                egui::pos2(cx, rect.bottom() - 6.0),
            ],
            egui::Color32::from_rgb(245, 248, 255),
            egui::Stroke::NONE,
        ));

        ui.add_space(2.0);

        // 2. Full-track RGB overview seek bar
        let ov_h = 15.0;
        let (ov_rect, ov_resp) =
            ui.allocate_exact_size(egui::vec2(width, ov_h), egui::Sense::click_and_drag());
        let ov_painter = ui.painter_at(ov_rect);
        ov_painter.rect_filled(
            ov_rect,
            if obs_blk { 0.0 } else { 3.0 },
            if obs_blk {
                egui::Color32::BLACK
            } else if dark {
                egui::Color32::from_rgb(14, 17, 22)
            } else {
                egui::Color32::from_rgb(60, 67, 79)
            },
        );
        if !obs_blk {
            ov_painter.rect_stroke(
                ov_rect,
                3.0,
                egui::Stroke::new(
                    1.0_f32,
                    if dark {
                        egui::Color32::from_gray(38)
                    } else {
                        egui::Color32::from_rgb(145, 154, 168)
                    },
                ),
                egui::StrokeKind::Inside,
            );
        }

        if (ov_resp.clicked() || ov_resp.dragged()) && dur_sec > 0.1 {
            if let Some(p) = ov_resp.interact_pointer_pos() {
                let frac = ((p.x - ov_rect.left()) / ov_rect.width().max(1.0)).clamp(0.0, 0.999);
                self.audio.deck.seek_fraction(frac);
            }
        }

        if let Some(wf) = wf_opt.as_ref() {
            if !wf.cols.is_empty() {
                let bins = ((ov_rect.width() - 2.0) / 2.0).floor().max(1.0) as usize;
                let cols_len = wf.cols.len();
                let ov_mid = ov_rect.center().y;
                let ov_half = (ov_rect.height() * 0.44).max(2.0);
                for i in 0..bins {
                    let c_idx = (i * cols_len / bins).min(cols_len - 1);
                    let c = wf.cols[c_idx];
                    let amp = (c.peak as f32 / 255.0) * ov_half;
                    let x = ov_rect.left() + 1.0 + i as f32 * 2.0;
                    ov_painter.line_segment(
                        [egui::pos2(x, ov_mid - amp), egui::pos2(x, ov_mid + amp)],
                        egui::Stroke::new(
                            1.6_f32,
                            egui::Color32::from_rgba_unmultiplied(c.r, c.g, c.b, 195),
                        ),
                    );
                }
            }
        }

        let play_frac = (pos_sec / dur_sec).clamp(0.0, 1.0);
        let px = ov_rect.left() + play_frac * ov_rect.width();
        ov_painter.line_segment(
            [egui::pos2(px, ov_rect.top()), egui::pos2(px, ov_rect.bottom())],
            egui::Stroke::new(2.0_f32, egui::Color32::WHITE),
        );
    }

    fn draw_folder_tree_node(&mut self, ui: &mut egui::Ui, label: &str, path: &Path, depth: usize) {
        if depth > 6 {
            return;
        }
        let path_buf = path.to_path_buf();
        let expanded = self.deck_expanded_dirs.contains(&path_buf);
        let is_selected = self.deck_selected_dir.as_deref() == Some(path);

        ui.horizontal(|ui| {
            ui.add_space(depth as f32 * 10.0);
            let toggle_txt = if expanded { "-" } else { "+" };
            if ui
                .add(egui::Button::new(egui::RichText::new(toggle_txt).monospace().size(10.0)).frame(false))
                .clicked()
            {
                if expanded {
                    self.deck_expanded_dirs.remove(&path_buf);
                } else {
                    self.deck_expanded_dirs.insert(path_buf.clone());
                    self.deck_subdir_cache
                        .entry(path_buf.clone())
                        .or_insert_with(|| list_subdirectories(&path_buf));
                }
            }
            let dark = ui.visuals().dark_mode;
            let text_col = if is_selected {
                if dark {
                    egui::Color32::from_rgb(75, 225, 240)
                } else {
                    egui::Color32::from_rgb(12, 105, 185)
                }
            } else if dark {
                egui::Color32::from_gray(205)
            } else {
                egui::Color32::from_gray(36)
            };
            let btn = egui::SelectableLabel::new(
                is_selected,
                egui::RichText::new(label).size(11.5).color(text_col),
            );
            if ui.add(btn).clicked() {
                self.deck_select_folder(path_buf.clone());
            }
        });

        if expanded {
            let children = self
                .deck_subdir_cache
                .entry(path_buf)
                .or_insert_with(|| list_subdirectories(path))
                .clone();
            for child in children {
                let name = child
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                self.draw_folder_tree_node(ui, &name, &child, depth + 1);
            }
        }
    }

    /// Sleek bottom VirtualDJ Deck strip: Left (RGB waveform + transport) | Right (VOL & PITCH FL knobs + mode/monitor).
    fn draw_deck_waveform_bar(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        let s = lang.strings();
        let playing = self.audio.deck.is_playing();
        let cur_title = self.audio.deck.current_title();
        let pos_sec = self.audio.deck.position_sec();
        let dur_sec = self.audio.deck.duration_sec();

        let total_w = ui.available_width();
        let right_w = 310.0_f32;
        let left_w = (total_w - right_w - 22.0).max(200.0);

        ui.horizontal_top(|ui| {
            // Left: Full RGB 3-Band Scrolling Waveform + Overview Seek Bar + Transport Row
            ui.allocate_ui_with_layout(
                egui::vec2(left_w, 92.0),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    ui.set_width(left_w);
                    self.draw_deck_waveform(ui);
                    ui.add_space(4.0);

                    ui.horizontal_wrapped(|ui| {
                        if ui.small_button("|<").clicked() {
                            self.deck_step_track(-1, playing);
                        }
                        if ui.small_button(if playing { "||" } else { ">" }).clicked() {
                            if self.audio.deck.current_path().is_none() {
                                if let Some(first) = self.deck_tracks.first() {
                                    let p = first.path.clone();
                                    self.audio.deck.load_and_play(p);
                                }
                            } else {
                                self.audio.deck.toggle_play_pause();
                            }
                        }
                        if ui.small_button("[]").clicked() {
                            self.audio.deck.stop();
                        }
                        let braking = self.audio.deck.is_braking();
                        let has_track = self.audio.deck.current_path().is_some();
                        let brake_label = if playing {
                            s.deck_btn_brake
                        } else {
                            s.deck_btn_spinup
                        };
                        let brake_col = if braking {
                            egui::Color32::from_rgb(255, 165, 75)
                        } else if !playing && has_track {
                            egui::Color32::from_rgb(100, 225, 245)
                        } else {
                            ui.visuals().text_color()
                        };
                        let brake_btn =
                            egui::Button::new(egui::RichText::new(brake_label).size(11.0).color(brake_col))
                                .small();
                        if ui
                            .add_enabled(has_track && !braking, brake_btn)
                            .on_hover_text(s.deck_btn_brake_tip)
                            .clicked()
                        {
                            if playing {
                                self.audio.deck.trigger_vinyl_brake(self.deck_brake_sec);
                            } else {
                                self.audio.deck.trigger_vinyl_spin_up(self.deck_brake_sec);
                            }
                        }
                        ui.scope(|ui| {
                            ui.spacing_mut().slider_width = 54.0;
                            ui.add(
                                egui::Slider::new(&mut self.deck_brake_sec, 0.2..=4.0)
                                    .suffix("s")
                                    .fixed_decimals(1),
                            )
                            .on_hover_text(s.deck_brake_sec_tip);
                        });
                        if ui.small_button(">|").clicked() {
                            self.deck_step_track(1, playing);
                        }
                        let prev_mode = self.deck_play_mode;
                        egui::ComboBox::from_id_salt("deck_play_mode_cb")
                            .selected_text(lang.deck_play_mode_label(self.deck_play_mode))
                            .width(78.0)
                            .truncate()
                            .show_ui(ui, |ui| {
                                for m in DeckPlayMode::ALL {
                                    ui.selectable_value(
                                        &mut self.deck_play_mode,
                                        m,
                                        lang.deck_play_mode_label(m),
                                    );
                                }
                            });
                        if self.deck_play_mode != prev_mode {
                            self.deck_shuffle_next = None;
                            self.deck_ensure_shuffle_next();
                        }

                        ui.separator();
                        let title_disp = if cur_title.is_empty() {
                            "--".to_string()
                        } else if cur_title.chars().count() > 26 {
                            let mut t: String = cur_title.chars().take(25).collect();
                            t.push('…');
                            t
                        } else {
                            cur_title
                        };
                        let dark = ui.visuals().dark_mode;
                        ui.label(
                            egui::RichText::new(title_disp)
                                .strong()
                                .size(11.5)
                                .color(if dark {
                                    egui::Color32::from_rgb(90, 230, 245)
                                } else {
                                    egui::Color32::from_rgb(12, 105, 185)
                                }),
                        );
                        ui.label(
                            egui::RichText::new(format!(
                                "{} / {}",
                                Self::format_mm_ss(pos_sec),
                                Self::format_mm_ss(dur_sec)
                            ))
                            .monospace()
                            .size(11.0)
                            .color(if dark {
                                egui::Color32::from_gray(175)
                            } else {
                                egui::Color32::from_gray(70)
                            }),
                        );

                        if let Some((next_label, is_manual)) = self.deck_peek_next_display() {
                            let next_short = if next_label.chars().count() > 30 {
                                let mut t: String = next_label.chars().take(29).collect();
                                t.push('…');
                                t
                            } else {
                                next_label
                            };
                            let col = if is_manual {
                                if dark {
                                    egui::Color32::from_rgb(255, 205, 85)
                                } else {
                                    egui::Color32::from_rgb(190, 100, 10)
                                }
                            } else if dark {
                                egui::Color32::from_gray(155)
                            } else {
                                egui::Color32::from_gray(85)
                            };
                            ui.label(
                                egui::RichText::new(format!("{}: {}", s.deck_next_up, next_short))
                                    .size(11.0)
                                    .color(col),
                            );
                            if is_manual && ui.small_button("x").clicked() {
                                self.deck_queued_next = None;
                            }
                        }

                        if !self.audio.is_running {
                            ui.label(
                                egui::RichText::new(s.deck_need_start_hint)
                                    .small()
                                    .color(egui::Color32::from_rgb(245, 195, 80)),
                            );
                        } else {
                            let err = self.audio.deck.status_text();
                            if !err.is_empty() {
                                ui.label(
                                    egui::RichText::new(err)
                                        .small()
                                        .color(egui::Color32::from_rgb(245, 110, 100)),
                                );
                            }
                        }
                    });
                },
            );

            // Fixed-height vertical divider (avoid ui.separator() inside TopBottomPanel, which stretches to full window height)
            let (sep_rect, _) =
                ui.allocate_exact_size(egui::vec2(6.0, 86.0), egui::Sense::hover());
            ui.painter().line_segment(
                [
                    egui::pos2(sep_rect.center().x, sep_rect.top() + 2.0),
                    egui::pos2(sep_rect.center().x, sep_rect.bottom() - 2.0),
                ],
                egui::Stroke::new(1.0_f32, egui::Color32::from_gray(52)),
            );

            // Right: Dedicated FL Studio-style VOL & PITCH rotary knobs + Mode/Monitor + Deck Output Device selector
            ui.allocate_ui_with_layout(
                egui::vec2(right_w, 96.0),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    ui.horizontal_top(|ui| {
                        ui.allocate_ui_with_layout(
                            egui::vec2(50.0, 68.0),
                            egui::Layout::top_down(egui::Align::Center),
                            |ui| {
                                let vol_txt = if self.params.deck_gain_db <= -59.9 {
                                    "-∞ dB".to_string()
                                } else {
                                    format!("{:+.1}dB", self.params.deck_gain_db)
                                };
                                Self::draw_fl_knob(
                                    ui,
                                    "VOL",
                                    s.sld_app_gain,
                                    &mut self.params.deck_gain_db,
                                    -60.0,
                                    6.0,
                                    -6.0,
                                    false,
                                    false,
                                    32.0,
                                    egui::Color32::from_rgb(95, 220, 155),
                                    vol_txt,
                                );
                            },
                        );

                        ui.allocate_ui_with_layout(
                            egui::vec2(50.0, 68.0),
                            egui::Layout::top_down(egui::Align::Center),
                            |ui| {
                                let pitch_txt = format!("{:+.1}st", self.params.deck_pitch_semi);
                                Self::draw_fl_knob(
                                    ui,
                                    "PITCH",
                                    s.sld_app_pitch,
                                    &mut self.params.deck_pitch_semi,
                                    -12.0,
                                    12.0,
                                    0.0,
                                    false,
                                    true,
                                    32.0,
                                    egui::Color32::from_rgb(195, 130, 255),
                                    pitch_txt,
                                );
                            },
                        );

                        ui.allocate_ui_with_layout(
                            egui::vec2(50.0, 68.0),
                            egui::Layout::top_down(egui::Align::Center),
                            |ui| {
                                let vr_txt =
                                    format!("{:.0}%", self.params.deck_vocal_remove * 100.0);
                                Self::draw_fl_knob(
                                    ui,
                                    "VOCAL-",
                                    s.deck_vocal_remove_tip,
                                    &mut self.params.deck_vocal_remove,
                                    0.0,
                                    1.0,
                                    0.0,
                                    false,
                                    false,
                                    32.0,
                                    egui::Color32::from_rgb(255, 115, 145),
                                    vr_txt,
                                );
                            },
                        );

                        ui.add_space(2.0);

                        ui.vertical(|ui| {
                            ui.add_space(2.0);
                            egui::ComboBox::from_id_salt("deck_pitch_mode_cb")
                                .selected_text(lang.deck_pitch_mode_label(self.params.deck_pitch_mode))
                                .width(124.0)
                                .truncate()
                                .show_ui(ui, |ui| {
                                    for m in DeckPitchMode::ALL {
                                        ui.selectable_value(
                                            &mut self.params.deck_pitch_mode,
                                            m,
                                            lang.deck_pitch_mode_label(m),
                                        );
                                    }
                                });
                            ui.add_space(3.0);
                            ui.checkbox(&mut self.params.deck_route_to_main, s.deck_to_main);
                            ui.checkbox(&mut self.params.deck_route_to_monitor, s.deck_to_monitor);
                        });
                    });

                    // Dedicated Local Music Deck Output Device selector (placed right below the knobs)
                    let cur_deck_out = self
                        .audio
                        .selected_deck_output
                        .and_then(|i| self.audio.output_devices.get(i))
                        .map(|d| format!("{} ({}ch)", d.name, d.max_channels))
                        .unwrap_or_else(|| s.deck_out_follow_monitor.to_string());

                    ui.add_enabled_ui(!self.audio.is_running, |ui| {
                        egui::ComboBox::from_id_salt("deck_output_dev_cb")
                            .selected_text(cur_deck_out)
                            .width((right_w - 8.0).max(160.0))
                            .truncate()
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut self.audio.selected_deck_output,
                                    None,
                                    s.deck_out_follow_monitor,
                                );
                                for (idx, dev) in self.audio.output_devices.iter().enumerate() {
                                    let label = format!("{} ({}ch)", dev.name, dev.max_channels);
                                    ui.selectable_value(
                                        &mut self.audio.selected_deck_output,
                                        Some(idx),
                                        label,
                                    );
                                }
                            });
                    });
                },
            );
        });
    }

    /// Vertical left-side VirtualDJ Music Library column: Top Folder Tree + Bottom Searchable Track List.
    fn draw_deck_library_panel(&mut self, ui: &mut egui::Ui) {
        let s = self.language.strings();
        let playing = self.audio.deck.is_playing();
        let total_h = ui.available_height().max(260.0);
        let folder_h = (total_h * 0.36).clamp(120.0, 260.0);

        let dark = ui.visuals().dark_mode;
        let folder_bg = if dark {
            egui::Color32::from_rgb(14, 16, 20)
        } else {
            egui::Color32::from_rgb(244, 246, 250)
        };
        let list_bg = if dark {
            egui::Color32::from_rgb(16, 18, 23)
        } else {
            egui::Color32::from_rgb(248, 250, 253)
        };

        // Top: Expandable Folder Tree (strictly vertical rows)
        egui::Frame::group(ui.style())
            .fill(folder_bg)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.set_height(folder_h);
                egui::ScrollArea::both()
                    .id_salt("deck_folder_tree_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.vertical(|ui| {
                            let roots = self.deck_roots.clone();
                            for (label, path) in roots {
                                self.draw_folder_tree_node(ui, &label, &path, 0);
                            }
                        });
                    });
            });

        ui.add_space(4.0);

        // Bottom: Search Bar + Virtualized Track Table
        let remaining_h = (ui.available_height() - 4.0).max(120.0);
        egui::Frame::group(ui.style())
            .fill(list_bg)
            .show(ui, |ui| {
                let inner_w = ui.available_width().max(160.0);
                ui.set_width(inner_w);
                ui.set_height(remaining_h);

                let q = self.deck_search.trim().to_ascii_lowercase();
                let filtered_indices: Vec<usize> = self
                    .deck_tracks
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| {
                        q.is_empty()
                            || t.title.to_ascii_lowercase().contains(&q)
                            || t.artist.to_ascii_lowercase().contains(&q)
                    })
                    .map(|(idx, _)| idx)
                    .collect();

                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.deck_search)
                            .hint_text(s.deck_search_hint)
                            .desired_width((inner_w - 64.0).max(80.0)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "{} {}",
                                filtered_indices.len(),
                                s.deck_tracks_suffix
                            ))
                            .small()
                            .color(egui::Color32::from_gray(150)),
                        );
                    });
                });

                // VirtualDJ-style 3-column header: Title | Artist | Format
                let show_size = inner_w >= 290.0;
                let meta_w = if show_size { 74.0 } else { 36.0 };
                let text_w = (inner_w - meta_w - 14.0).max(100.0);
                let title_col_w = (text_w * 0.56).max(60.0);
                let artist_x_off = title_col_w + 6.0;

                let (hdr_rect, _) =
                    ui.allocate_exact_size(egui::vec2(ui.available_width(), 16.0), egui::Sense::hover());
                let hdr_p = ui.painter_at(hdr_rect);
                let hdr_col_main = if dark {
                    egui::Color32::from_gray(155)
                } else {
                    egui::Color32::from_gray(65)
                };
                let hdr_col_sub = if dark {
                    egui::Color32::from_gray(140)
                } else {
                    egui::Color32::from_gray(85)
                };
                hdr_p.text(
                    egui::pos2(hdr_rect.left() + 6.0, hdr_rect.center().y),
                    egui::Align2::LEFT_CENTER,
                    s.deck_col_title,
                    egui::FontId::proportional(10.5),
                    hdr_col_main,
                );
                hdr_p.text(
                    egui::pos2(hdr_rect.left() + artist_x_off, hdr_rect.center().y),
                    egui::Align2::LEFT_CENTER,
                    s.deck_col_artist,
                    egui::FontId::proportional(10.5),
                    hdr_col_sub,
                );
                hdr_p.text(
                    egui::pos2(hdr_rect.right() - 5.0, hdr_rect.center().y),
                    egui::Align2::RIGHT_CENTER,
                    if show_size {
                        format!("{}  {}", s.deck_col_format, s.deck_col_size)
                    } else {
                        s.deck_col_format.to_string()
                    },
                    egui::FontId::monospace(10.0),
                    hdr_col_sub,
                );
                ui.separator();

                let row_h = 21.0;
                let cur_path = self.audio.deck.current_path();
                let mut load_clicked: Option<PathBuf> = None;
                let mut queue_clicked: Option<TrackEntry> = None;

                egui::ScrollArea::vertical()
                    .id_salt("deck_track_list_scroll")
                    .auto_shrink([false, false])
                    .show_rows(ui, row_h, filtered_indices.len(), |ui, row_range| {
                        for row_i in row_range {
                            let track = &self.deck_tracks[filtered_indices[row_i]];
                            let is_cur = cur_path.as_deref() == Some(track.path.as_path());
                            let bg = if is_cur {
                                if dark {
                                    egui::Color32::from_rgba_unmultiplied(45, 130, 165, 95)
                                } else {
                                    egui::Color32::from_rgba_unmultiplied(25, 130, 215, 45)
                                }
                            } else if row_i % 2 == 1 {
                                if dark {
                                    egui::Color32::from_rgb(21, 24, 30)
                                } else {
                                    egui::Color32::from_rgb(238, 242, 248)
                                }
                            } else {
                                egui::Color32::TRANSPARENT
                            };

                            let (row_rect, row_resp) = ui.allocate_exact_size(
                                egui::vec2(ui.available_width(), row_h),
                                egui::Sense::click(),
                            );
                            ui.painter().rect_filled(row_rect, 2.0, bg);

                            if row_resp.double_clicked() {
                                load_clicked = Some(track.path.clone());
                            }
                            let track_clone = track.clone();
                            row_resp.context_menu(|ui| {
                                if ui.button(s.deck_ctx_load).clicked() {
                                    load_clicked = Some(track_clone.path.clone());
                                    ui.close_menu();
                                }
                                if ui.button(s.deck_ctx_play_next).clicked() {
                                    queue_clicked = Some(track_clone.clone());
                                    ui.close_menu();
                                }
                                ui.separator();
                                if ui.button(s.deck_ctx_reveal).clicked() {
                                    reveal_in_file_manager(&track_clone.path);
                                    ui.close_menu();
                                }
                            });
                            let hover_txt = if track.artist.is_empty() {
                                format!(
                                    "{} ({}, {})",
                                    track.title,
                                    track.ext,
                                    Self::format_file_size(track.size_bytes)
                                )
                            } else {
                                format!(
                                    "{} — {} ({}, {})",
                                    track.artist,
                                    track.title,
                                    track.ext,
                                    Self::format_file_size(track.size_bytes)
                                )
                            };
                            let _ = row_resp.on_hover_text(hover_txt);

                            let title_col = if is_cur {
                                if dark {
                                    egui::Color32::from_rgb(105, 240, 255)
                                } else {
                                    egui::Color32::from_rgb(10, 95, 175)
                                }
                            } else if dark {
                                egui::Color32::from_gray(225)
                            } else {
                                egui::Color32::from_gray(28)
                            };
                            let artist_col = if is_cur {
                                if dark {
                                    egui::Color32::from_rgb(160, 220, 235)
                                } else {
                                    egui::Color32::from_rgb(25, 115, 185)
                                }
                            } else if dark {
                                egui::Color32::from_gray(155)
                            } else {
                                egui::Color32::from_gray(95)
                            };

                            // Small status dot / vector play triangle on left
                            let text_left = if is_cur && playing {
                                let cx = row_rect.left() + 8.0;
                                let cy = row_rect.center().y;
                                ui.painter().add(egui::Shape::convex_polygon(
                                    vec![
                                        egui::pos2(cx - 2.5, cy - 3.5),
                                        egui::pos2(cx + 3.5, cy),
                                        egui::pos2(cx - 2.5, cy + 3.5),
                                    ],
                                    title_col,
                                    egui::Stroke::NONE,
                                ));
                                row_rect.left() + 16.0
                            } else {
                                row_rect.left() + 6.0
                            };

                            let title_right =
                                (row_rect.left() + artist_x_off - 4.0).max(text_left + 30.0);
                            let title_clip = egui::Rect::from_min_max(
                                egui::pos2(text_left, row_rect.top()),
                                egui::pos2(title_right, row_rect.bottom()),
                            );
                            ui.painter().with_clip_rect(title_clip).text(
                                egui::pos2(text_left, row_rect.center().y),
                                egui::Align2::LEFT_CENTER,
                                &track.title,
                                egui::FontId::proportional(11.5),
                                title_col,
                            );

                            let artist_left = row_rect.left() + artist_x_off;
                            let artist_right =
                                (row_rect.right() - meta_w - 4.0).max(artist_left + 20.0);
                            if !track.artist.is_empty() && artist_right > artist_left + 12.0 {
                                let artist_clip = egui::Rect::from_min_max(
                                    egui::pos2(artist_left, row_rect.top()),
                                    egui::pos2(artist_right, row_rect.bottom()),
                                );
                                ui.painter().with_clip_rect(artist_clip).text(
                                    egui::pos2(artist_left, row_rect.center().y),
                                    egui::Align2::LEFT_CENTER,
                                    &track.artist,
                                    egui::FontId::proportional(11.0),
                                    artist_col,
                                );
                            }

                            let meta_txt = if show_size {
                                format!(
                                    "{:>4} {:>5}",
                                    track.ext,
                                    Self::format_file_size(track.size_bytes)
                                )
                            } else {
                                track.ext.clone()
                            };
                            ui.painter().text(
                                egui::pos2(row_rect.right() - 5.0, row_rect.center().y),
                                egui::Align2::RIGHT_CENTER,
                                meta_txt,
                                egui::FontId::monospace(10.0),
                                egui::Color32::from_gray(135),
                            );
                        }
                    });

                if let Some(p) = load_clicked {
                    self.audio.deck.load_paused(p);
                    self.deck_shuffle_next = None;
                    self.deck_ensure_shuffle_next();
                }
                if let Some(q) = queue_clicked {
                    self.deck_queued_next = Some(q);
                }
            });
    }

    /// Studio-grade 64-band logarithmic Real-Time Spectrum Analyzer (RTA) with peak-hold & hover readout.
    fn draw_spectrum_analyzer(&self, ui: &mut egui::Ui) {
        let width = ui.available_width().max(220.0);
        let height = 84.0;
        let (rect, response) =
            ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
        let painter = ui.painter_at(rect);

        let dark = ui.visuals().dark_mode;
        let obs_blk = self.obs_black_mode;
        painter.rect_filled(
            rect,
            if obs_blk { 0.0 } else { 5.0 },
            if obs_blk {
                egui::Color32::BLACK
            } else if dark {
                egui::Color32::from_rgb(13, 16, 22)
            } else {
                egui::Color32::from_rgb(56, 63, 74)
            },
        );
        if !obs_blk {
            painter.rect_stroke(
                rect,
                5.0,
                egui::Stroke::new(
                    1.0_f32,
                    if dark {
                        egui::Color32::from_gray(44)
                    } else {
                        egui::Color32::from_rgb(145, 154, 168)
                    },
                ),
                egui::StrokeKind::Inside,
            );
        }

        let log_min = SPECTRUM_MIN_HZ.ln();
        let log_max = SPECTRUM_MAX_HZ.ln();
        let plot_top = if obs_blk { rect.top() + 3.0 } else { rect.top() + 6.0 };
        let plot_bot = if obs_blk { rect.bottom() - 2.0 } else { rect.bottom() - 15.0 };
        let plot_h = (plot_bot - plot_top).max(10.0);

        let freq_to_x = |f: f32| -> f32 {
            let t = ((f.clamp(SPECTRUM_MIN_HZ, SPECTRUM_MAX_HZ).ln() - log_min)
                / (log_max - log_min))
                .clamp(0.0, 1.0);
            rect.left() + 4.0 + t * (rect.width() - 8.0)
        };
        let norm_to_y = |v: f32| -> f32 { plot_bot - v.clamp(0.0, 1.0) * plot_h };

        if !obs_blk {
            // Horizontal dB grid lines (-12, -24, -48, -72 dBFS)
            for db in [-12.0_f32, -24.0, -48.0, -72.0] {
                let norm = ((db - SPECTRUM_FLOOR_DB) / (-SPECTRUM_FLOOR_DB)).clamp(0.0, 1.0);
                let y = norm_to_y(norm);
                painter.line_segment(
                    [
                        egui::pos2(rect.left() + 3.0, y),
                        egui::pos2(rect.right() - 3.0, y),
                    ],
                    egui::Stroke::new(
                        1.0_f32,
                        egui::Color32::from_rgba_unmultiplied(85, 95, 115, 28),
                    ),
                );
                painter.text(
                    egui::pos2(rect.right() - 5.0, y - 1.0),
                    egui::Align2::RIGHT_BOTTOM,
                    format!("{db:.0}"),
                    egui::FontId::monospace(8.5),
                    egui::Color32::from_gray(85),
                );
            }

            // Vertical log-frequency grid lines & labels
            for (f, lbl) in [
                (50.0, "50"),
                (100.0, "100"),
                (200.0, "200"),
                (500.0, "500"),
                (1000.0, "1k"),
                (2000.0, "2k"),
                (5000.0, "5k"),
                (10000.0, "10k"),
            ] {
                let x = freq_to_x(f);
                painter.line_segment(
                    [egui::pos2(x, plot_top), egui::pos2(x, plot_bot)],
                    egui::Stroke::new(
                        1.0_f32,
                        egui::Color32::from_rgba_unmultiplied(85, 95, 115, 28),
                    ),
                );
                painter.text(
                    egui::pos2(x, rect.bottom() - 2.0),
                    egui::Align2::CENTER_BOTTOM,
                    lbl,
                    egui::FontId::monospace(9.0),
                    egui::Color32::from_gray(115),
                );
            }
        }

        // Smooth filled RTA curve + peak-hold envelope
        let mut pts = Vec::with_capacity(SPECTRUM_BANDS);
        let mut peak_pts = Vec::with_capacity(SPECTRUM_BANDS);
        let mut mesh = egui::Mesh::default();
        for i in 0..SPECTRUM_BANDS {
            let f = spectrum_band_freq_hz(i);
            let x = freq_to_x(f);
            let v = self.spectrum_smooth[i].clamp(0.0, 1.0);
            let p = self.spectrum_peak[i].clamp(0.0, 1.0);
            let y = norm_to_y(v);
            pts.push(egui::pos2(x, y));
            peak_pts.push(egui::pos2(x, norm_to_y(p)));

            // Gradient color from warm teal/cyan (low) -> electric cyan (mid) -> violet-pink (high)
            let t = i as f32 / (SPECTRUM_BANDS - 1) as f32;
            let r = (55.0 + t * 145.0) as u8;
            let g = (225.0 - t * 85.0) as u8;
            let b = (210.0 + t * 40.0) as u8;
            let top_col = egui::Color32::from_rgba_unmultiplied(r, g, b, 115);
            let bot_col = egui::Color32::from_rgba_unmultiplied(r / 2, g / 2, b / 2, 12);

            mesh.colored_vertex(egui::pos2(x, plot_bot), bot_col);
            mesh.colored_vertex(egui::pos2(x, y), top_col);
            if i > 0 {
                let base = (i * 2) as u32;
                mesh.add_triangle(base - 2, base - 1, base);
                mesh.add_triangle(base - 1, base + 1, base);
            }
        }
        painter.add(egui::Shape::mesh(mesh));
        painter.add(egui::Shape::line(
            peak_pts,
            egui::Stroke::new(
                1.0_f32,
                egui::Color32::from_rgba_unmultiplied(255, 210, 95, 110),
            ),
        ));
        painter.add(egui::Shape::line(
            pts,
            egui::Stroke::new(1.6_f32, egui::Color32::from_rgb(95, 232, 248)),
        ));

        // Interactive hover crosshair + exact Hz / dBFS readout
        if let Some(hp) = response.hover_pos() {
            if rect.contains(hp) {
                let tx = ((hp.x - (rect.left() + 4.0)) / (rect.width() - 8.0).max(1.0))
                    .clamp(0.0, 1.0);
                let hover_hz = (log_min + tx * (log_max - log_min)).exp();
                let band_idx = ((tx * SPECTRUM_BANDS as f32).floor() as usize)
                    .min(SPECTRUM_BANDS - 1);
                let band_db =
                    SPECTRUM_FLOOR_DB + self.spectrum_smooth[band_idx] * (-SPECTRUM_FLOOR_DB);

                painter.line_segment(
                    [egui::pos2(hp.x, plot_top), egui::pos2(hp.x, plot_bot)],
                    egui::Stroke::new(
                        1.0_f32,
                        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 70),
                    ),
                );
                let badge = format!("{}  {:+.1} dB", Self::format_freq_hz(hover_hz), band_db);
                let tx_pos = hp.x.clamp(rect.left() + 58.0, rect.right() - 58.0);
                painter.text(
                    egui::pos2(tx_pos, rect.top() + 4.0),
                    egui::Align2::CENTER_TOP,
                    badge,
                    egui::FontId::monospace(9.5),
                    egui::Color32::from_rgb(245, 248, 255),
                );
            }
        }
    }

    /// Fruity Reeverb 2-style visual panel: 3D perspective room box (left) + Pre-Delay & RT60 Decay curve (right).
    fn draw_reverb_view(&self, ui: &mut egui::Ui) {
        let width = ui.available_width().max(200.0);
        let height = 96.0;
        let (rect, _) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
        let painter = ui.painter_at(rect);

        let dark = ui.visuals().dark_mode;
        painter.rect_filled(
            rect,
            6.0,
            if dark {
                egui::Color32::from_rgb(16, 19, 26)
            } else {
                egui::Color32::from_rgb(56, 63, 74)
            },
        );
        painter.rect_stroke(
            rect,
            6.0,
            egui::Stroke::new(
                1.0_f32,
                if dark {
                    egui::Color32::from_gray(48)
                } else {
                    egui::Color32::from_rgb(145, 154, 168)
                },
            ),
            egui::StrokeKind::Inside,
        );

        let split_x = rect.left() + rect.width() * 0.42;
        painter.line_segment(
            [
                egui::pos2(split_x, rect.top() + 6.0),
                egui::pos2(split_x, rect.bottom() - 6.0),
            ],
            egui::Stroke::new(1.0_f32, egui::Color32::from_gray(40)),
        );

        // Left half: Fruity Reeverb-style 3D perspective wireframe room scaled by Room Size & Stereo Sep
        let room_cx = (rect.left() + split_x) * 0.5;
        let room_cy = rect.center().y;
        let size = self.params.reverb_room_size.clamp(0.2, 1.0);
        let wet = self.params.reverb_wet.clamp(0.0, 1.0);
        let sep = self.params.reverb_stereo_sep.clamp(0.0, 2.0);

        let outer_w = (split_x - rect.left() - 22.0) * (0.45 + 0.55 * size);
        let outer_h = (rect.height() - 20.0) * (0.45 + 0.55 * size);
        let inner_scale = 0.52;
        let inner_w = outer_w * inner_scale;
        let inner_h = outer_h * inner_scale;

        let front = egui::Rect::from_center_size(
            egui::pos2(room_cx, room_cy),
            egui::vec2(outer_w, outer_h),
        );
        let back = egui::Rect::from_center_size(
            egui::pos2(room_cx, room_cy - 3.0),
            egui::vec2(inner_w, inner_h),
        );

        let glow_alpha = (25.0 + wet * 75.0) as u8;
        painter.rect_filled(
            back,
            2.0,
            egui::Color32::from_rgba_unmultiplied(65, 210, 235, glow_alpha / 2),
        );
        let edge_col = egui::Color32::from_rgba_unmultiplied(
            95,
            215,
            235,
            (110.0 + wet * 130.0).min(245.0) as u8,
        );
        let back_col = egui::Color32::from_rgba_unmultiplied(95, 215, 235, 95);

        painter.rect_stroke(
            back,
            1.0,
            egui::Stroke::new(1.0_f32, back_col),
            egui::StrokeKind::Inside,
        );
        for (a, b) in [
            (front.left_top(), back.left_top()),
            (front.right_top(), back.right_top()),
            (front.left_bottom(), back.left_bottom()),
            (front.right_bottom(), back.right_bottom()),
        ] {
            painter.line_segment([a, b], egui::Stroke::new(1.0_f32, back_col));
        }
        painter.rect_stroke(
            front,
            2.0,
            egui::Stroke::new(1.4_f32, edge_col),
            egui::StrokeKind::Inside,
        );

        // Stereo separation reflection dots inside room
        let spread_px = (outer_w * 0.28 * (sep * 0.5)).min(outer_w * 0.42);
        painter.circle_filled(
            egui::pos2(room_cx - spread_px, room_cy),
            3.0,
            egui::Color32::from_rgb(65, 220, 235),
        );
        painter.circle_filled(
            egui::pos2(room_cx + spread_px, room_cy),
            3.0,
            egui::Color32::from_rgb(245, 115, 205),
        );

        // Right half: Pre-Delay bar + Exponential RT60 Decay & High-Freq Damping envelope
        let env_rect = egui::Rect::from_min_max(
            egui::pos2(split_x + 10.0, rect.top() + 12.0),
            egui::pos2(rect.right() - 10.0, rect.bottom() - 16.0),
        );
        let total_sec = 4.0_f32;
        let pd_sec = self.params.reverb_pre_delay_ms * 0.001;
        let pd_x = env_rect.left() + (pd_sec / total_sec).clamp(0.0, 0.25) * env_rect.width();

        // Dry impulse vertical spike at t=0
        painter.line_segment(
            [
                egui::pos2(env_rect.left(), env_rect.bottom()),
                egui::pos2(env_rect.left(), env_rect.top()),
            ],
            egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(245, 248, 255)),
        );

        // Pre-delay gap highlight
        if pd_x > env_rect.left() + 1.5 {
            painter.rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(env_rect.left() + 1.0, env_rect.bottom() - 4.0),
                    egui::pos2(pd_x, env_rect.bottom()),
                ),
                1.0,
                egui::Color32::from_rgb(255, 200, 72),
            );
        }

        let decay = self.params.reverb_decay_sec.clamp(0.2, 8.0);
        let damp = self.params.reverb_damping.clamp(0.0, 1.0);
        let steps = 40;
        let mut low_pts = Vec::with_capacity(steps + 1);
        let mut high_pts = Vec::with_capacity(steps + 1);
        let mut fill_mesh = egui::Mesh::default();
        let tail_w = (env_rect.right() - pd_x).max(1.0);
        let fill_col = egui::Color32::from_rgba_unmultiplied(65, 210, 235, (30.0 + wet * 60.0) as u8);

        for i in 0..=steps {
            let frac = i as f32 / steps as f32;
            let t_sec = frac * (total_sec - pd_sec).max(0.5);
            let amp_low = (-3.0 * t_sec / decay).exp().clamp(0.0, 1.0) * (0.25 + 0.75 * wet);
            let amp_high =
                (-3.0 * t_sec / (decay * (1.0 - damp * 0.65).max(0.15))).exp().clamp(0.0, 1.0)
                    * (0.25 + 0.75 * wet);
            let x = pd_x + frac * tail_w;
            let y_low = env_rect.bottom() - amp_low * env_rect.height();
            let y_high = env_rect.bottom() - amp_high * env_rect.height();
            low_pts.push(egui::pos2(x, y_low));
            high_pts.push(egui::pos2(x, y_high));

            fill_mesh.colored_vertex(egui::pos2(x, env_rect.bottom()), egui::Color32::TRANSPARENT);
            fill_mesh.colored_vertex(egui::pos2(x, y_low), fill_col);
            if i > 0 {
                let base = (i * 2) as u32;
                fill_mesh.add_triangle(base - 2, base - 1, base);
                fill_mesh.add_triangle(base - 1, base + 1, base);
            }
        }
        painter.add(egui::Shape::mesh(fill_mesh));
        painter.add(egui::Shape::line(
            low_pts,
            egui::Stroke::new(1.8_f32, egui::Color32::from_rgb(75, 220, 240)),
        ));
        painter.add(egui::Shape::line(
            high_pts,
            egui::Stroke::new(1.2_f32, egui::Color32::from_rgba_unmultiplied(255, 200, 72, 175)),
        ));

        painter.text(
            egui::pos2(env_rect.right(), rect.bottom() - 3.0),
            egui::Align2::RIGHT_BOTTOM,
            format!(
                "PD {:.0}ms | DEC {:.1}s",
                self.params.reverb_pre_delay_ms, self.params.reverb_decay_sec
            ),
            egui::FontId::monospace(9.5),
            egui::Color32::from_gray(140),
        );
    }

    /// Audio Routing & Window Size Presets rendered inside the Settings dialog.
    fn draw_audio_routing_settings(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let lang = self.language;
        let s = lang.strings();

        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    !self.audio.is_running,
                    egui::Button::new(s.btn_refresh_devices),
                )
                .clicked()
            {
                self.audio.refresh_devices();
            }
            let btn_label = if self.audio.is_running {
                s.btn_stop
            } else {
                s.btn_start
            };
            if ui.button(btn_label).clicked() {
                self.audio.toggle_stream(
                    Arc::clone(&self.shared_params),
                    Arc::clone(&self.shared_telemetry),
                );
            }
            #[cfg(target_os = "windows")]
            if self.audio.backend == AudioBackend::Asio && ui.button(s.btn_asio_panel).clicked() {
                self.audio.open_asio_control_panel();
            }
        });

        ui.add_space(4.0);
        let combo_w = (ui.available_width() - 92.0).clamp(180.0, 260.0);

        let cur_in = self
            .audio
            .selected_input
            .and_then(|i| self.audio.input_devices.get(i))
            .map(|d| format!("{} ({}ch)", d.name, d.max_channels))
            .unwrap_or_else(|| s.no_input_device.to_string());

        ui.add_enabled_ui(!self.audio.is_running, |ui| {
            if AudioBackend::all().len() > 1 {
                let mut chosen_backend = self.audio.backend;
                egui::ComboBox::from_label(s.lbl_backend)
                    .selected_text(chosen_backend.label())
                    .width(combo_w)
                    .truncate()
                    .show_ui(ui, |ui| {
                        for &b in AudioBackend::all() {
                            ui.selectable_value(&mut chosen_backend, b, b.label());
                        }
                    });
                if chosen_backend != self.audio.backend {
                    self.audio.set_backend(chosen_backend);
                }
            }

            let prev_in = self.audio.selected_input;
            egui::ComboBox::from_label(s.lbl_input_4ch)
                .selected_text(cur_in)
                .width(combo_w)
                .truncate()
                .show_ui(ui, |ui| {
                    for (idx, dev) in self.audio.input_devices.iter().enumerate() {
                        let label = format!("{} ({}ch)", dev.name, dev.max_channels);
                        ui.selectable_value(&mut self.audio.selected_input, Some(idx), label);
                    }
                });
            if self.audio.selected_input != prev_in {
                if let Some(dev) = self
                    .audio
                    .selected_input
                    .and_then(|i| self.audio.input_devices.get(i))
                {
                    if dev.max_channels == 1 && self.params.input_mode != InputMode::DirectMono {
                        self.params.input_mode = InputMode::DirectMono;
                    } else if dev.max_channels == 2
                        && self.params.input_mode == InputMode::Ambisonic4ch
                    {
                        self.params.input_mode = InputMode::DirectStereo;
                    }
                }
            }

            egui::ComboBox::from_label(s.lbl_input_mode)
                .selected_text(lang.input_mode_label(self.params.input_mode))
                .width(combo_w)
                .truncate()
                .show_ui(ui, |ui| {
                    for mode in InputMode::ALL {
                        ui.selectable_value(
                            &mut self.params.input_mode,
                            mode,
                            lang.input_mode_label(mode),
                        );
                    }
                });

            let cur_out = self
                .audio
                .selected_output
                .and_then(|i| self.audio.output_devices.get(i))
                .map(|d| format!("{} ({}ch)", d.name, d.max_channels))
                .unwrap_or_else(|| s.no_output_device.to_string());

            egui::ComboBox::from_label(s.lbl_output_2ch)
                .selected_text(cur_out)
                .width(combo_w)
                .truncate()
                .show_ui(ui, |ui| {
                    for (idx, dev) in self.audio.output_devices.iter().enumerate() {
                        let label = format!("{} ({}ch)", dev.name, dev.max_channels);
                        ui.selectable_value(&mut self.audio.selected_output, Some(idx), label);
                    }
                });

            let cur_mon = self
                .audio
                .selected_monitor
                .and_then(|i| self.audio.output_devices.get(i))
                .map(|d| format!("{} ({}ch)", d.name, d.max_channels))
                .unwrap_or_else(|| s.monitor_none.to_string());

            egui::ComboBox::from_label(s.lbl_monitor)
                .selected_text(cur_mon)
                .width(combo_w)
                .truncate()
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.audio.selected_monitor, None, s.monitor_none);
                    for (idx, dev) in self.audio.output_devices.iter().enumerate() {
                        let label = format!("{} ({}ch)", dev.name, dev.max_channels);
                        ui.selectable_value(&mut self.audio.selected_monitor, Some(idx), label);
                    }
                });

            let buf_label = |m: crate::audio::AudioBufferMode| match m {
                crate::audio::AudioBufferMode::LowLatency => s.buf_mode_low,
                crate::audio::AudioBufferMode::Balanced => s.buf_mode_balanced,
                crate::audio::AudioBufferMode::HighLoad => s.buf_mode_high,
            };
            egui::ComboBox::from_label(s.lbl_buffer_mode)
                .selected_text(buf_label(self.audio.buffer_mode))
                .width(combo_w)
                .show_ui(ui, |ui| {
                    for m in crate::audio::AudioBufferMode::ALL {
                        ui.selectable_value(&mut self.audio.buffer_mode, m, buf_label(m));
                    }
                });
        });

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);

        // Theme selector (Dark / Light / Follow System)
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(s.lbl_theme).strong());
            ui.add_space(8.0);
            for t in AppTheme::ALL {
                if ui
                    .selectable_label(self.theme == t, lang.theme_label(t))
                    .clicked()
                {
                    self.theme = t;
                    ctx.set_theme(t.to_egui());
                }
            }
        });

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);

        // Window aspect-ratio / physical-pixel resolution presets for exact OBS Window Capture
        let ppp = ctx.pixels_per_point().max(1.0);
        let cur_phys_w = (self.window_width * ppp).round();
        let cur_phys_h = (self.window_height * ppp).round();
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(s.sec_window_presets).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "{}: {:.0}×{:.0}px ({:.0}%)",
                        s.lbl_window_current,
                        cur_phys_w,
                        cur_phys_h,
                        ppp * 100.0
                    ))
                    .monospace()
                    .small()
                    .color(egui::Color32::from_gray(150)),
                );
            });
        });
        ui.add_space(4.0);

        const PRESETS: &[(&str, f32, f32)] = &[
            ("16:9  1280×720 (720p)", 1280.0, 720.0),
            ("16:9  1600×900 (900p)", 1600.0, 900.0),
            ("16:9  1920×1080 (1080p)", 1920.0, 1080.0),
            ("16:9  2560×1440 (2K QHD)", 2560.0, 1440.0),
            ("16:10 1280×800", 1280.0, 800.0),
            ("16:10 1440×900", 1440.0, 900.0),
            ("16:10 1920×1200", 1920.0, 1200.0),
            ("16:10 2560×1600 (2K+)", 2560.0, 1600.0),
            ("4:3   1024×768", 1024.0, 768.0),
            ("4:3   1200×900", 1200.0, 900.0),
            ("4:3   1600×1200", 1600.0, 1200.0),
            ("4:3   1920×1440 (2K)", 1920.0, 1440.0),
            ("18:9  1440×720", 1440.0, 720.0),
            ("18:9  2160×1080", 2160.0, 1080.0),
            ("18:9  2880×1440 (2K)", 2880.0, 1440.0),
            ("9:18  540×1080", 540.0, 1080.0),
            ("9:16  720×1280", 720.0, 1280.0),
            ("9:16  1080×1920", 1080.0, 1920.0),
        ];

        let cur_preset_label = PRESETS
            .iter()
            .find(|&&(_, w, h)| {
                (self.pending_win_w - w).abs() < 1.0 && (self.pending_win_h - h).abs() < 1.0
            })
            .map(|&(lbl, _, _)| lbl.to_string())
            .unwrap_or_else(|| {
                format!("{:.0}×{:.0}", self.pending_win_w, self.pending_win_h)
            });

        egui::ComboBox::from_id_salt("win_size_preset_cb")
            .selected_text(cur_preset_label)
            .width(ui.available_width() - 8.0)
            .show_ui(ui, |ui| {
                for &(label, w, h) in PRESETS {
                    let selected = (self.pending_win_w - w).abs() < 1.0
                        && (self.pending_win_h - h).abs() < 1.0;
                    if ui
                        .selectable_label(selected, egui::RichText::new(label).monospace())
                        .clicked()
                    {
                        self.pending_win_w = w;
                        self.pending_win_h = h;
                    }
                }
            });

        ui.add_space(6.0);
        let dark = ui.visuals().dark_mode;
        ui.horizontal(|ui| {
            ui.add(
                egui::DragValue::new(&mut self.pending_win_w)
                    .range(360.0..=3840.0)
                    .speed(4.0)
                    .prefix("W ")
                    .fixed_decimals(0),
            );
            ui.label("×");
            ui.add(
                egui::DragValue::new(&mut self.pending_win_h)
                    .range(540.0..=2160.0)
                    .speed(4.0)
                    .prefix("H ")
                    .fixed_decimals(0),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .button(
                        egui::RichText::new(s.btn_apply_window_size)
                            .strong()
                            .color(if dark {
                                egui::Color32::from_rgb(100, 230, 165)
                            } else {
                                egui::Color32::from_rgb(16, 132, 68)
                            }),
                    )
                    .clicked()
                {
                    let phys_w = self.pending_win_w.round().clamp(360.0, 3840.0);
                    let phys_h = self.pending_win_h.round().clamp(540.0, 2160.0);
                    // Convert physical pixels to logical points so Windows HiDPI scaling
                    // yields the EXACT physical pixel size for OBS Window Capture!
                    let log_w = (phys_w / ppp).round().max(360.0);
                    let log_h = (phys_h / ppp).round().max(540.0);
                    self.window_maximized = false;
                    self.window_width = log_w;
                    self.window_height = log_h;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(false));
                    ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(
                        log_w, log_h,
                    )));
                }
            });
        });

        ui.add_space(6.0);
        ui.checkbox(&mut self.obs_black_mode, s.chk_obs_black_mode);
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.wf_edge_fade, s.chk_wf_edge_fade);
            if self.wf_edge_fade {
                let mut pct = self.wf_edge_fade_width * 100.0;
                if ui
                    .add(
                        egui::Slider::new(&mut pct, 5.0..=45.0)
                            .suffix("%")
                            .fixed_decimals(0)
                            .text(s.sld_wf_edge_fade_width),
                    )
                    .changed()
                {
                    self.wf_edge_fade_width = (pct / 100.0).clamp(0.05, 0.45);
                }
            }
        });
    }

    /// Dedicated second column inside the Settings window: OSC UDP Receiver + Live Per-Address Debug Monitor.
    fn draw_osc_settings_column(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let s = self.language.strings();
        let dark = ui.visuals().dark_mode;

        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(s.sec_osc).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (status_txt, status_col) = match &self.osc.status {
                    crate::osc::OscStatus::Listening(p) => (
                        format!("● {} :{p}", s.osc_listening),
                        if dark {
                            egui::Color32::from_rgb(95, 225, 145)
                        } else {
                            egui::Color32::from_rgb(16, 132, 68)
                        },
                    ),
                    crate::osc::OscStatus::Error(err) => (
                        err.clone(),
                        if dark {
                            egui::Color32::from_rgb(255, 115, 115)
                        } else {
                            egui::Color32::from_rgb(190, 35, 35)
                        },
                    ),
                    crate::osc::OscStatus::Stopped => (
                        s.osc_stopped.to_string(),
                        if dark {
                            egui::Color32::from_gray(145)
                        } else {
                            egui::Color32::from_gray(110)
                        },
                    ),
                };
                ui.label(egui::RichText::new(status_txt).small().color(status_col));
            });
        });

        ui.add_space(4.0);
        ui.checkbox(&mut self.osc_enabled, s.chk_osc_enabled);
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.label(s.lbl_osc_port);
            let mut port_i32 = self.osc_port as i32;
            if ui
                .add(
                    egui::DragValue::new(&mut port_i32)
                        .range(1024..=65535)
                        .speed(1.0),
                )
                .changed()
            {
                self.osc_port = port_i32.clamp(1024, 65535) as u16;
            }
            ui.add_space(8.0);
            ui.label(
                egui::RichText::new(format!("{}: {}", s.osc_rx_count, self.osc.rx_count))
                    .small()
                    .monospace()
                    .color(if dark {
                        egui::Color32::from_gray(165)
                    } else {
                        egui::Color32::from_gray(90)
                    }),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button(s.osc_debug_clear).clicked() {
                    self.osc.clear_debug();
                    self.osc_offsets.reset();
                }
                let pause_lbl = if self.osc.debug_paused {
                    s.osc_debug_resume
                } else {
                    s.osc_debug_pause
                };
                if ui
                    .selectable_label(self.osc.debug_paused, egui::RichText::new(pause_lbl).small())
                    .clicked()
                {
                    self.osc.debug_paused = !self.osc.debug_paused;
                }
            });
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(s.osc_debug_title)
                    .small()
                    .color(if dark {
                        egui::Color32::from_gray(160)
                    } else {
                        egui::Color32::from_gray(90)
                    }),
            );
        });
        ui.add(
            egui::TextEdit::singleline(&mut self.osc_debug_filter)
                .hint_text(s.osc_filter_hint)
                .desired_width(ui.available_width() - 4.0),
        );
        ui.add_space(2.0);

        let dbg_bg = if dark {
            egui::Color32::from_rgb(14, 17, 22)
        } else {
            egui::Color32::from_rgb(244, 246, 250)
        };
        let filter_q = self.osc_debug_filter.trim().to_ascii_lowercase();
        egui::Frame::group(ui.style()).fill(dbg_bg).show(ui, |ui| {
            let table_w = ui.available_width();
            ui.set_width(table_w);
            egui::ScrollArea::vertical()
                .id_salt("osc_debug_table_scroll")
                .min_scrolled_height(145.0)
                .max_height(185.0)
                .show(ui, |ui| {
                    if self.osc.debug_table.is_empty() {
                        ui.label(
                            egui::RichText::new(s.osc_debug_empty)
                                .small()
                                .color(egui::Color32::from_gray(130)),
                        );
                    } else {
                        let matched_col = if dark {
                            egui::Color32::from_rgb(95, 225, 145)
                        } else {
                            egui::Color32::from_rgb(16, 132, 68)
                        };
                        let unmapped_col = if dark {
                            egui::Color32::from_rgb(235, 175, 85)
                        } else {
                            egui::Color32::from_rgb(175, 110, 15)
                        };
                        let val_col = if dark {
                            egui::Color32::from_rgb(140, 210, 255)
                        } else {
                            egui::Color32::from_rgb(25, 95, 165)
                        };

                        let right_cols_w = 136.0_f32;
                        let addr_col_w = (ui.available_width() - right_cols_w - 22.0).max(90.0);

                        let mut add_map_addr: Option<String> = None;
                        for (addr, entry) in &self.osc.debug_table {
                            if !filter_q.is_empty()
                                && !addr.to_ascii_lowercase().contains(&filter_q)
                            {
                                continue;
                            }
                            ui.horizontal(|ui| {
                                let (dot, col) = if entry.matched {
                                    ("●", matched_col)
                                } else {
                                    ("○", unmapped_col)
                                };
                                ui.label(egui::RichText::new(dot).small().color(col));

                                // Fixed-width truncated address column so long paths NEVER overlap values
                                ui.allocate_ui_with_layout(
                                    egui::vec2(addr_col_w, 18.0),
                                    egui::Layout::left_to_right(egui::Align::Center),
                                    |ui| {
                                        let resp = ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(addr).small().monospace(),
                                            )
                                            .truncate()
                                            .sense(egui::Sense::click()),
                                        );
                                        if resp.clicked() {
                                            ctx.copy_text(addr.clone());
                                        }
                                    },
                                );

                                // Non-overlapping right-aligned value + count + +Map strip
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .small_button(
                                                egui::RichText::new(s.osc_map_btn).small(),
                                            )
                                            .clicked()
                                        {
                                            add_map_addr = Some(addr.clone());
                                        }
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(format!("×{}", entry.count))
                                                    .small()
                                                    .monospace()
                                                    .color(egui::Color32::from_gray(120)),
                                            )
                                            .truncate(),
                                        );
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(&entry.value)
                                                    .small()
                                                    .monospace()
                                                    .color(val_col),
                                            )
                                            .truncate(),
                                        );
                                    },
                                );
                            });
                        }
                        if let Some(addr) = add_map_addr {
                            self.osc_mappings.push(crate::osc::OscMapping {
                                source_addr: addr,
                                target: crate::osc::OscTarget::AmbiYaw,
                                in_min: -1.0,
                                in_max: 1.0,
                                damping: 0.35,
                                smoothed_unit: None,
                            });
                        }
                    }
                });
        });

        // Custom OSC Address Mappings (for fixed-address senders like Data OSC / head trackers)
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(s.osc_map_title)
                .small()
                .color(if dark {
                    egui::Color32::from_gray(160)
                } else {
                    egui::Color32::from_gray(90)
                }),
        );
        ui.add_space(2.0);
        egui::Frame::group(ui.style()).fill(dbg_bg).show(ui, |ui| {
            ui.set_width(ui.available_width());
            egui::ScrollArea::vertical()
                .id_salt("osc_mappings_scroll")
                .max_height(130.0)
                .show(ui, |ui| {
                    if self.osc_mappings.is_empty() {
                        ui.label(
                            egui::RichText::new(s.osc_map_empty)
                                .small()
                                .color(egui::Color32::from_gray(130)),
                        );
                    } else {
                        let mut remove_idx: Option<usize> = None;
                        for (idx, m) in self.osc_mappings.iter_mut().enumerate() {
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut m.source_addr)
                                        .desired_width(135.0)
                                        .font(egui::TextStyle::Monospace),
                                );
                                ui.label("→");
                                egui::ComboBox::from_id_salt(("osc_map_tgt", idx))
                                    .selected_text(m.target.label())
                                    .width(126.0)
                                    .truncate()
                                    .show_ui(ui, |ui| {
                                        for t in crate::osc::OscTarget::ALL {
                                            ui.selectable_value(&mut m.target, t, t.label());
                                        }
                                    });
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.small_button("×").clicked() {
                                            remove_idx = Some(idx);
                                        }
                                    },
                                );
                            });
                            ui.horizontal(|ui| {
                                ui.add_space(10.0);
                                ui.label(
                                    egui::RichText::new("In:")
                                        .small()
                                        .color(egui::Color32::from_gray(140)),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut m.in_min)
                                        .speed(0.05)
                                        .fixed_decimals(2),
                                );
                                ui.label("~");
                                ui.add(
                                    egui::DragValue::new(&mut m.in_max)
                                        .speed(0.05)
                                        .fixed_decimals(2),
                                );
                                ui.add_space(8.0);
                                ui.label(
                                    egui::RichText::new(s.osc_damping_lbl)
                                        .small()
                                        .color(egui::Color32::from_gray(140)),
                                );
                                let mut damp_pct = m.damping * 100.0;
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut damp_pct)
                                            .range(0.0..=95.0)
                                            .speed(1.0)
                                            .suffix("%")
                                            .fixed_decimals(0),
                                    )
                                    .changed()
                                {
                                    m.damping = (damp_pct / 100.0).clamp(0.0, 0.95);
                                }
                            });
                            ui.add_space(2.0);
                        }
                        if let Some(idx) = remove_idx {
                            self.osc_mappings.remove(idx);
                            self.osc_offsets.reset();
                        }
                    }
                });
        });

        ui.add_space(6.0);
        ui.collapsing(s.osc_help_title, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("osc_addr_ref_scroll")
                .max_height(130.0)
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(
                            "/mic/gain (-24..24) | /mic/mute (bool) | /mic/hpf (bool)\n\
                             /mic/trim/1..4 (-18..18) | /mic/trim_l, /mic/trim_r (-24..12)\n\
                             /monitor/enabled (bool) | /monitor/gain (-36..12)\n\
                             /app/enabled | /app/gain (-60..6) | /app/pitch (-12..12) | /app/vocal_remove (0..1) | /app/monitor\n\
                             /ambisonic/yaw, pitch, roll | /ambisonic/orientation (y,p,r)\n\
                             /ambisonic/angle, directivity, width, z_suppress\n\
                             /ambisonic/focus/{enabled,az,el,amount}\n\
                             /ambisonic/null/{enabled,az,el,depth}\n\
                             /binaural/enabled | /binaural/src_xy (x,y) | /binaural/src_x, src_y\n\
                             /binaural/head_x, head_y, head_yaw, ear_spacing, room\n\
                             /fx/denoise{,/learn,/strength} | /fx/gate{,/threshold} | /fx/dehiss\n\
                             /fx/eq{,/low,/mid,/high,/low_cut,/high_cut} | /fx/deesser\n\
                             /fx/autotune{,/speed,/mix} | /fx/voice_changer{,/pitch,/formant,/robot}\n\
                             /fx/comp{,/threshold,/makeup} | /fx/exciter{,/warmth,/air}\n\
                             /fx/echo{,/wet,/time,/feedback} | /fx/reverb{,/wet,/size,/decay}\n\
                             /fx/limiter{,/ceiling,/drive} | /fx/ducking{,/depth}\n\
                             /deck/play, pause, toggle, stop, next, prev, brake\n\
                             /deck/gain (-60..6) | /deck/pitch (-12..12) | /deck/vocal_remove (0..1)\n\
                             /deck/seek (0..1) | /deck/main_out | /deck/monitor",
                        )
                        .small()
                        .monospace(),
                    );
                });
        });
    }

    /// Dispatch a single incoming OSC 1.0 message as a non-destructive offset on top of base `self.params`.
    /// Returns `true` if the address matched a supported parameter or command.
    fn apply_osc_message(&mut self, msg: &crate::osc::OscMessage) -> bool {
        let o = &mut self.osc_offsets;
        match msg.addr.as_str() {
            // --- Mic & Mixer (additive offsets / temporary overrides) ---
            "/mic/gain" => {
                if let Some(v) = msg.f32(0) {
                    o.output_gain_db = v.clamp(-24.0, 24.0);
                }
            }
            "/mic/mute" => {
                if let Some(b) = msg.bool(0) {
                    o.muted = Some(b);
                } else {
                    let cur = o.muted.unwrap_or(self.params.muted);
                    o.muted = Some(!cur);
                }
            }
            "/mic/hpf" => {
                if let Some(b) = msg.bool(0) {
                    o.hpf_enabled = Some(b);
                }
            }
            "/mic/trim/1" => {
                if let Some(v) = msg.f32(0) {
                    o.channel_trim_db[0] = v.clamp(-18.0, 18.0);
                }
            }
            "/mic/trim/2" => {
                if let Some(v) = msg.f32(0) {
                    o.channel_trim_db[1] = v.clamp(-18.0, 18.0);
                }
            }
            "/mic/trim/3" => {
                if let Some(v) = msg.f32(0) {
                    o.channel_trim_db[2] = v.clamp(-18.0, 18.0);
                }
            }
            "/mic/trim/4" => {
                if let Some(v) = msg.f32(0) {
                    o.channel_trim_db[3] = v.clamp(-18.0, 18.0);
                }
            }
            "/mic/trim_l" => {
                if let Some(v) = msg.f32(0) {
                    o.output_lr_trim_db[0] = v.clamp(-24.0, 12.0);
                }
            }
            "/mic/trim_r" => {
                if let Some(v) = msg.f32(0) {
                    o.output_lr_trim_db[1] = v.clamp(-24.0, 12.0);
                }
            }
            "/monitor/enabled" => {
                if let Some(b) = msg.bool(0) {
                    o.monitor_enabled = Some(b);
                } else {
                    let cur = o.monitor_enabled.unwrap_or(self.params.monitor_enabled);
                    o.monitor_enabled = Some(!cur);
                }
            }
            "/monitor/gain" => {
                if let Some(v) = msg.f32(0) {
                    o.monitor_gain_db = v.clamp(-36.0, 12.0);
                }
            }
            "/app/enabled" => {
                if let Some(b) = msg.bool(0) {
                    o.app_capture_enabled = Some(b);
                }
            }
            "/app/gain" => {
                if let Some(v) = msg.f32(0) {
                    o.app_capture_gain_db = v.clamp(-60.0, 6.0);
                }
            }
            "/app/pitch" => {
                if let Some(v) = msg.f32(0) {
                    o.app_pitch_semi = v.clamp(-12.0, 12.0);
                }
            }
            "/app/vocal_remove" => {
                if let Some(v) = msg.f32(0) {
                    o.app_vocal_remove = v.clamp(-1.0, 1.0);
                }
            }
            "/app/monitor" => {
                if let Some(b) = msg.bool(0) {
                    o.app_route_to_monitor = Some(b);
                }
            }

            // --- Ambisonic 3D Orientation & Spatial FX (additive offsets) ---
            "/ambisonic/yaw" => {
                if let Some(v) = msg.f32(0) {
                    o.yaw_deg = v.clamp(-180.0, 180.0);
                }
            }
            "/ambisonic/pitch" => {
                if let Some(v) = msg.f32(0) {
                    o.pitch_deg = v.clamp(-90.0, 90.0);
                }
            }
            "/ambisonic/roll" => {
                if let Some(v) = msg.f32(0) {
                    o.roll_deg = v.clamp(-180.0, 180.0);
                }
            }
            "/ambisonic/orientation" => {
                if let Some(y) = msg.f32(0) {
                    o.yaw_deg = y.clamp(-180.0, 180.0);
                }
                if let Some(pt) = msg.f32(1) {
                    o.pitch_deg = pt.clamp(-90.0, 90.0);
                }
                if let Some(r) = msg.f32(2) {
                    o.roll_deg = r.clamp(-180.0, 180.0);
                }
            }
            "/ambisonic/angle" => {
                if let Some(v) = msg.f32(0) {
                    o.stereo_angle_deg = v.clamp(-180.0, 180.0);
                }
            }
            "/ambisonic/directivity" => {
                if let Some(v) = msg.f32(0) {
                    o.directivity = v.clamp(-1.0, 1.0);
                }
            }
            "/ambisonic/width" => {
                if let Some(v) = msg.f32(0) {
                    o.stereo_width = v.clamp(-3.0, 3.0);
                }
            }
            "/ambisonic/z_suppress" => {
                if let Some(v) = msg.f32(0) {
                    o.ambi_z_suppress = v.clamp(-1.0, 1.0);
                }
            }
            "/ambisonic/focus/enabled" => {
                if let Some(b) = msg.bool(0) {
                    o.ambi_focus_enabled = Some(b);
                }
            }
            "/ambisonic/focus/az" => {
                if let Some(v) = msg.f32(0) {
                    o.ambi_focus_az_deg = v.clamp(-180.0, 180.0);
                }
            }
            "/ambisonic/focus/el" => {
                if let Some(v) = msg.f32(0) {
                    o.ambi_focus_el_deg = v.clamp(-90.0, 90.0);
                }
            }
            "/ambisonic/focus/amount" => {
                if let Some(v) = msg.f32(0) {
                    o.ambi_focus_amount = v.clamp(-1.0, 1.0);
                }
            }
            "/ambisonic/null/enabled" => {
                if let Some(b) = msg.bool(0) {
                    o.ambi_null_enabled = Some(b);
                }
            }
            "/ambisonic/null/az" => {
                if let Some(v) = msg.f32(0) {
                    o.ambi_null_az_deg = v.clamp(-180.0, 180.0);
                }
            }
            "/ambisonic/null/el" => {
                if let Some(v) = msg.f32(0) {
                    o.ambi_null_el_deg = v.clamp(-90.0, 90.0);
                }
            }
            "/ambisonic/null/depth" => {
                if let Some(v) = msg.f32(0) {
                    o.ambi_null_depth = v.clamp(-1.0, 1.0);
                }
            }

            // --- Mono -> Binaural 2D Spatializer (additive offsets) ---
            "/binaural/enabled" => {
                if let Some(b) = msg.bool(0) {
                    o.mono_spatial_enabled = Some(b);
                } else {
                    let cur = o
                        .mono_spatial_enabled
                        .unwrap_or(self.params.mono_spatial_enabled);
                    o.mono_spatial_enabled = Some(!cur);
                }
            }
            "/binaural/src_x" => {
                if let Some(v) = msg.f32(0) {
                    o.mono_src_x = v.clamp(-2.5, 2.5);
                }
            }
            "/binaural/src_y" => {
                if let Some(v) = msg.f32(0) {
                    o.mono_src_y = v.clamp(-2.5, 2.5);
                }
            }
            "/binaural/src_xy" => {
                if let Some(x) = msg.f32(0) {
                    o.mono_src_x = x.clamp(-2.5, 2.5);
                }
                if let Some(y) = msg.f32(1) {
                    o.mono_src_y = y.clamp(-2.5, 2.5);
                }
            }
            "/binaural/head_x" => {
                if let Some(v) = msg.f32(0) {
                    o.mono_head_x = v.clamp(-1.5, 1.5);
                }
            }
            "/binaural/head_y" => {
                if let Some(v) = msg.f32(0) {
                    o.mono_head_y = v.clamp(-1.5, 1.5);
                }
            }
            "/binaural/head_yaw" => {
                if let Some(v) = msg.f32(0) {
                    o.mono_head_yaw_deg = v.clamp(-180.0, 180.0);
                }
            }
            "/binaural/ear_spacing" => {
                if let Some(v) = msg.f32(0) {
                    o.mono_ear_spacing_m = v.clamp(-0.26, 0.26);
                }
            }
            "/binaural/room" => {
                if let Some(v) = msg.f32(0) {
                    o.mono_room_amount = v.clamp(-1.0, 1.0);
                }
            }

            // --- Output FX Toggles & Core Params (additive offsets) ---
            "/fx/denoise" => {
                if let Some(b) = msg.bool(0) {
                    o.denoise_enabled = Some(b);
                }
            }
            "/fx/denoise/learn" => {
                if msg.is_trigger() {
                    self.params.denoise_enabled = true;
                    self.params.denoise_learn_seq = self.params.denoise_learn_seq.wrapping_add(1);
                }
            }
            "/fx/denoise/strength" => {
                if let Some(v) = msg.f32(0) {
                    o.denoise_strength = v.clamp(-1.0, 1.0);
                }
            }
            "/fx/gate" => {
                if let Some(b) = msg.bool(0) {
                    o.gate_enabled = Some(b);
                }
            }
            "/fx/gate/threshold" => {
                if let Some(v) = msg.f32(0) {
                    o.gate_threshold_db = v.clamp(-70.0, 70.0);
                }
            }
            "/fx/dehiss" => {
                if let Some(b) = msg.bool(0) {
                    o.dehiss_enabled = Some(b);
                }
            }
            "/fx/eq" => {
                if let Some(b) = msg.bool(0) {
                    o.eq_enabled = Some(b);
                }
            }
            "/fx/eq/low" => {
                if let Some(v) = msg.f32(0) {
                    o.eq_low_db = v.clamp(-12.0, 12.0);
                }
            }
            "/fx/eq/mid" => {
                if let Some(v) = msg.f32(0) {
                    o.eq_mid_db = v.clamp(-12.0, 12.0);
                }
            }
            "/fx/eq/high" => {
                if let Some(v) = msg.f32(0) {
                    o.eq_high_db = v.clamp(-12.0, 12.0);
                }
            }
            "/fx/eq/low_cut" => {
                if let Some(v) = msg.f32(0) {
                    o.eq_low_cut_hz = v.clamp(-380.0, 380.0);
                }
            }
            "/fx/eq/high_cut" => {
                if let Some(v) = msg.f32(0) {
                    o.eq_high_cut_hz = v.clamp(-17000.0, 17000.0);
                }
            }
            "/fx/deesser" => {
                if let Some(b) = msg.bool(0) {
                    o.deesser_enabled = Some(b);
                }
            }
            "/fx/autotune" => {
                if let Some(b) = msg.bool(0) {
                    o.autotune_enabled = Some(b);
                }
            }
            "/fx/autotune/speed" => {
                if let Some(v) = msg.f32(0) {
                    o.autotune_speed = v.clamp(-1.0, 1.0);
                }
            }
            "/fx/autotune/mix" => {
                if let Some(v) = msg.f32(0) {
                    o.autotune_mix = v.clamp(-1.0, 1.0);
                }
            }
            "/fx/voice_changer" => {
                if let Some(b) = msg.bool(0) {
                    o.vc_enabled = Some(b);
                }
            }
            "/fx/voice_changer/pitch" => {
                if let Some(v) = msg.f32(0) {
                    o.vc_pitch_semi = v.clamp(-12.0, 12.0);
                }
            }
            "/fx/voice_changer/formant" => {
                if let Some(v) = msg.f32(0) {
                    o.vc_formant_semi = v.clamp(-12.0, 12.0);
                }
            }
            "/fx/voice_changer/robot" => {
                if let Some(b) = msg.bool(0) {
                    o.vc_robot = Some(b);
                }
            }
            "/fx/comp" => {
                if let Some(b) = msg.bool(0) {
                    o.comp_enabled = Some(b);
                }
            }
            "/fx/comp/threshold" => {
                if let Some(v) = msg.f32(0) {
                    o.comp_threshold_db = v.clamp(-48.0, 48.0);
                }
            }
            "/fx/comp/makeup" => {
                if let Some(v) = msg.f32(0) {
                    o.comp_makeup_db = v.clamp(-18.0, 18.0);
                }
            }
            "/fx/exciter" => {
                if let Some(b) = msg.bool(0) {
                    o.exciter_enabled = Some(b);
                }
            }
            "/fx/exciter/warmth" => {
                if let Some(v) = msg.f32(0) {
                    o.exciter_warmth = v.clamp(-1.0, 1.0);
                }
            }
            "/fx/exciter/air" => {
                if let Some(v) = msg.f32(0) {
                    o.exciter_air = v.clamp(-1.0, 1.0);
                }
            }
            "/fx/echo" => {
                if let Some(b) = msg.bool(0) {
                    o.echo_enabled = Some(b);
                }
            }
            "/fx/echo/wet" => {
                if let Some(v) = msg.f32(0) {
                    o.echo_wet = v.clamp(-0.85, 0.85);
                }
            }
            "/fx/echo/time" => {
                if let Some(v) = msg.f32(0) {
                    o.echo_time_ms = v.clamp(-760.0, 760.0);
                }
            }
            "/fx/echo/feedback" => {
                if let Some(v) = msg.f32(0) {
                    o.echo_feedback = v.clamp(-0.82, 0.82);
                }
            }
            "/fx/reverb" => {
                if let Some(b) = msg.bool(0) {
                    o.reverb_enabled = Some(b);
                }
            }
            "/fx/reverb/wet" => {
                if let Some(v) = msg.f32(0) {
                    o.reverb_wet = v.clamp(-1.0, 1.0);
                }
            }
            "/fx/reverb/size" => {
                if let Some(v) = msg.f32(0) {
                    o.reverb_room_size = v.clamp(-0.8, 0.8);
                }
            }
            "/fx/reverb/decay" => {
                if let Some(v) = msg.f32(0) {
                    o.reverb_decay_sec = v.clamp(-7.8, 7.8);
                }
            }
            "/fx/limiter" => {
                if let Some(b) = msg.bool(0) {
                    o.limiter_enabled = Some(b);
                }
            }
            "/fx/limiter/ceiling" => {
                if let Some(v) = msg.f32(0) {
                    o.limiter_ceiling_db = v.clamp(-12.0, 12.0);
                }
            }
            "/fx/limiter/drive" => {
                if let Some(v) = msg.f32(0) {
                    o.limiter_drive_db = v.clamp(-18.0, 18.0);
                }
            }
            "/fx/ducking" => {
                if let Some(b) = msg.bool(0) {
                    o.duck_enabled = Some(b);
                }
            }
            "/fx/ducking/depth" => {
                if let Some(v) = msg.f32(0) {
                    o.duck_depth_db = v.clamp(-24.0, 24.0);
                }
            }

            // --- Local Music Deck (offsets + one-shot transport triggers) ---
            "/deck/gain" => {
                if let Some(v) = msg.f32(0) {
                    o.deck_gain_db = v.clamp(-60.0, 60.0);
                }
            }
            "/deck/pitch" => {
                if let Some(v) = msg.f32(0) {
                    o.deck_pitch_semi = v.clamp(-12.0, 12.0);
                }
            }
            "/deck/vocal_remove" => {
                if let Some(v) = msg.f32(0) {
                    o.deck_vocal_remove = v.clamp(-1.0, 1.0);
                }
            }
            "/deck/monitor" => {
                if let Some(b) = msg.bool(0) {
                    o.deck_route_to_monitor = Some(b);
                }
            }
            "/deck/main_out" => {
                if let Some(b) = msg.bool(0) {
                    o.deck_route_to_main = Some(b);
                }
            }
            "/deck/play" => {
                if msg.is_trigger() && !self.audio.deck.is_playing() {
                    if self.audio.deck.current_path().is_none() {
                        if let Some(first) = self.deck_tracks.first() {
                            self.audio.deck.load_and_play(first.path.clone());
                        }
                    } else {
                        self.audio.deck.toggle_play_pause();
                    }
                }
            }
            "/deck/pause" => {
                if msg.is_trigger() && self.audio.deck.is_playing() {
                    self.audio.deck.toggle_play_pause();
                }
            }
            "/deck/toggle" => {
                if msg.is_trigger() {
                    if self.audio.deck.current_path().is_none() {
                        if let Some(first) = self.deck_tracks.first() {
                            self.audio.deck.load_and_play(first.path.clone());
                        }
                    } else {
                        self.audio.deck.toggle_play_pause();
                    }
                }
            }
            "/deck/stop" => {
                if msg.is_trigger() {
                    self.audio.deck.stop();
                }
            }
            "/deck/next" => {
                if msg.is_trigger() {
                    self.deck_step_track(1, true);
                }
            }
            "/deck/prev" => {
                if msg.is_trigger() {
                    self.deck_step_track(-1, true);
                }
            }
            "/deck/brake" => {
                if msg.is_trigger() {
                    if self.audio.deck.is_playing() {
                        self.audio.deck.trigger_vinyl_brake(self.deck_brake_sec);
                    } else {
                        self.audio.deck.trigger_vinyl_spin_up(self.deck_brake_sec);
                    }
                }
            }
            "/deck/seek" => {
                if let Some(v) = msg.f32(0) {
                    self.audio.deck.seek_fraction(v.clamp(0.0, 1.0));
                }
            }
            _ => return false,
        }
        true
    }

    /// Apply any user-defined custom OSC address mappings (`osc_mappings`) as live damped offsets.
    fn apply_custom_osc_mappings(&mut self, msg: &crate::osc::OscMessage) -> bool {
        use crate::osc::OscTarget;
        let mut any_matched = false;
        let mut deck_toggle = false;
        let mut deck_brake = false;
        for m in &mut self.osc_mappings {
            if m.source_addr != msg.addr {
                continue;
            }
            any_matched = true;
            match m.target {
                OscTarget::AmbiYaw => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.yaw_deg = m.damped_offset_unit(raw) * 180.0;
                    }
                }
                OscTarget::AmbiPitch => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.pitch_deg = m.damped_offset_unit(raw) * 90.0;
                    }
                }
                OscTarget::AmbiRoll => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.roll_deg = m.damped_offset_unit(raw) * 180.0;
                    }
                }
                OscTarget::BinauralSrcX => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.mono_src_x = m.damped_offset_unit(raw) * 2.0;
                    }
                }
                OscTarget::BinauralSrcY => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.mono_src_y = m.damped_offset_unit(raw) * 2.0;
                    }
                }
                OscTarget::BinauralHeadYaw => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.mono_head_yaw_deg = m.damped_offset_unit(raw) * 180.0;
                    }
                }
                OscTarget::BinauralRoom => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.mono_room_amount = m.damped_offset_unit(raw);
                    }
                }
                OscTarget::MicGain => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.output_gain_db = m.damped_offset_unit(raw) * 24.0;
                    }
                }
                OscTarget::MicMute => {
                    if let Some(b) = msg.bool(0) {
                        self.osc_offsets.muted = Some(b);
                    }
                }
                OscTarget::MonitorGain => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.monitor_gain_db = m.damped_offset_unit(raw) * 24.0;
                    }
                }
                OscTarget::DeckGain => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.deck_gain_db = m.damped_offset_unit(raw) * 24.0;
                    }
                }
                OscTarget::DeckPitch => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.deck_pitch_semi = m.damped_offset_unit(raw) * 12.0;
                    }
                }
                OscTarget::DeckVocalRemove => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.deck_vocal_remove = m.damped_offset_unit(raw);
                    }
                }
                OscTarget::DeckTogglePlay => {
                    if msg.is_trigger() {
                        deck_toggle = true;
                    }
                }
                OscTarget::DeckBrake => {
                    if msg.is_trigger() {
                        deck_brake = true;
                    }
                }
                OscTarget::ReverbWet => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.reverb_wet = m.damped_offset_unit(raw);
                    }
                }
                OscTarget::EchoWet => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.echo_wet = m.damped_offset_unit(raw) * 0.85;
                    }
                }
                OscTarget::VcPitch => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.vc_pitch_semi = m.damped_offset_unit(raw) * 12.0;
                    }
                }
                OscTarget::VcFormant => {
                    if let Some(raw) = msg.f32(0) {
                        self.osc_offsets.vc_formant_semi = m.damped_offset_unit(raw) * 12.0;
                    }
                }
            }
        }
        if deck_toggle {
            if self.audio.deck.current_path().is_none() {
                if let Some(first) = self.deck_tracks.first() {
                    self.audio.deck.load_and_play(first.path.clone());
                }
            } else {
                self.audio.deck.toggle_play_pause();
            }
        }
        if deck_brake {
            if self.audio.deck.is_playing() {
                self.audio.deck.trigger_vinyl_brake(self.deck_brake_sec);
            } else {
                self.audio.deck.trigger_vinyl_spin_up(self.deck_brake_sec);
            }
        }
        any_matched
    }

    /// Large tactile hardware-style circular Power button (`⏻`) for Start/Stop audio engine.
    fn draw_power_button(ui: &mut egui::Ui, is_running: bool, tooltip: &str) -> egui::Response {
        let size = 46.0_f32;
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::click());
        if resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        let painter = ui.painter_at(rect);
        let center = rect.center();
        let radius = size * 0.45;
        let hovered = resp.hovered();

        let (bg, ring_col, icon_col, glow_col) = if is_running {
            (
                egui::Color32::from_rgb(20, 46, 35),
                egui::Color32::from_rgb(68, 232, 145),
                egui::Color32::from_rgb(105, 250, 170),
                egui::Color32::from_rgba_unmultiplied(55, 230, 135, if hovered { 68 } else { 42 }),
            )
        } else {
            (
                if hovered {
                    egui::Color32::from_rgb(38, 43, 54)
                } else {
                    egui::Color32::from_rgb(26, 30, 38)
                },
                if hovered {
                    egui::Color32::from_rgb(165, 180, 200)
                } else {
                    egui::Color32::from_gray(88)
                },
                if hovered {
                    egui::Color32::from_rgb(235, 240, 250)
                } else {
                    egui::Color32::from_gray(165)
                },
                egui::Color32::TRANSPARENT,
            )
        };

        if is_running {
            painter.circle_filled(center, radius + 3.0, glow_col);
        }
        painter.circle_filled(center, radius, bg);
        painter.circle_stroke(center, radius, egui::Stroke::new(1.8_f32, ring_col));

        // Draw crisp `⏻` power symbol: 270° open arc (gap at 12 o'clock) + top vertical stem
        let sym_r = radius * 0.48;
        let gap_half = 0.56_f32; // radians on each side of -PI/2 (12 o'clock)
        let start_a = -std::f32::consts::FRAC_PI_2 + gap_half;
        let end_a = 1.5 * std::f32::consts::PI - gap_half;
        let segs = 24usize;
        let mut pts = Vec::with_capacity(segs + 1);
        for i in 0..=segs {
            let a = start_a + (end_a - start_a) * (i as f32 / segs as f32);
            pts.push(egui::pos2(center.x + sym_r * a.cos(), center.y + sym_r * a.sin()));
        }
        painter.add(egui::Shape::line(pts, egui::Stroke::new(2.4_f32, icon_col)));
        painter.line_segment(
            [
                egui::pos2(center.x, center.y - sym_r * 1.18),
                egui::pos2(center.x, center.y - sym_r * 0.12),
            ],
            egui::Stroke::new(2.4_f32, icon_col),
        );

        resp.on_hover_text(tooltip)
    }

    fn draw_core_controls(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        let s = lang.strings();
        let combo_w = (ui.available_width() - 86.0).clamp(150.0, 220.0);

        // Top block: Monitor controls on left + large tactile Power button (`⏻`) on right
        let row_w = ui.available_width();
        let left_w = (row_w - 56.0).max(150.0);
        ui.allocate_ui_with_layout(
            egui::vec2(row_w, 50.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.allocate_ui_with_layout(
                    egui::vec2(left_w, 50.0),
                    egui::Layout::top_down(egui::Align::LEFT),
                    |ui| {
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut self.params.monitor_enabled, s.chk_enable_monitor);
                            if self.audio.is_running
                                && !self.audio.monitor_active
                                && self.params.monitor_enabled
                            {
                                ui.label(
                                    egui::RichText::new(s.monitor_restart_hint)
                                        .small()
                                        .color(egui::Color32::from_rgb(245, 190, 80)),
                                );
                            }
                        });
                        if self.params.monitor_enabled {
                            ui.add(
                                egui::Slider::new(&mut self.params.monitor_gain_db, -36.0..=12.0)
                                    .text(s.sld_monitor_gain),
                            );
                        }
                    },
                );

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let tip = if self.audio.is_running {
                        s.btn_stop
                    } else {
                        s.btn_start
                    };
                    if Self::draw_power_button(ui, self.audio.is_running, tip).clicked() {
                        self.audio.toggle_stream(
                            Arc::clone(&self.shared_params),
                            Arc::clone(&self.shared_telemetry),
                        );
                    }
                });
            },
        );
        if self.params.monitor_enabled {
            ui.label(
                egui::RichText::new(s.monitor_feedback_tip)
                    .small()
                    .color(egui::Color32::from_gray(150)),
            );
        }

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.params.app_capture_enabled, s.chk_app_capture);
            if self.params.app_capture_enabled {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button(s.btn_refresh_windows).clicked() {
                        self.audio.refresh_app_windows();
                    }
                });
            }
        });
        if self.params.app_capture_enabled {
            let cur_app = self
                .audio
                .selected_app_pid
                .and_then(|pid| self.audio.app_windows.iter().find(|w| w.pid == pid))
                .map(|w| w.display_label())
                .unwrap_or_else(|| s.no_app_selected.to_string());

            egui::ComboBox::from_label(s.lbl_app_window)
                .selected_text(cur_app)
                .width(combo_w)
                .truncate()
                .show_ui(ui, |ui| {
                    for win in &self.audio.app_windows {
                        ui.selectable_value(
                            &mut self.audio.selected_app_pid,
                            Some(win.pid),
                            win.display_label(),
                        );
                    }
                });
            ui.add_space(4.0);
            ui.columns(3, |cols| {
                let g_txt = if self.params.app_capture_gain_db <= -59.9 {
                    "-∞ dB".to_string()
                } else {
                    format!("{:+.1}dB", self.params.app_capture_gain_db)
                };
                Self::draw_fl_knob(
                    &mut cols[0],
                    "GAIN",
                    s.sld_app_gain,
                    &mut self.params.app_capture_gain_db,
                    -60.0,
                    6.0,
                    -6.0,
                    false,
                    false,
                    32.0,
                    egui::Color32::from_rgb(95, 220, 155),
                    g_txt,
                );
                let p_txt = format!("{:+.1}st", self.params.app_pitch_semi);
                Self::draw_fl_knob(
                    &mut cols[1],
                    "PITCH",
                    s.sld_app_pitch,
                    &mut self.params.app_pitch_semi,
                    -12.0,
                    12.0,
                    0.0,
                    false,
                    true,
                    32.0,
                    egui::Color32::from_rgb(195, 130, 255),
                    p_txt,
                );
                let vr_txt = format!("{:.0}%", self.params.app_vocal_remove * 100.0);
                Self::draw_fl_knob(
                    &mut cols[2],
                    "VOCAL-",
                    s.deck_vocal_remove_tip,
                    &mut self.params.app_vocal_remove,
                    0.0,
                    1.0,
                    0.0,
                    false,
                    false,
                    32.0,
                    egui::Color32::from_rgb(255, 115, 145),
                    vr_txt,
                );
            });
            ui.checkbox(&mut self.params.app_route_to_monitor, s.chk_app_to_monitor);
            if let Some(status) = self.audio.app_capture_status() {
                ui.label(
                    egui::RichText::new(status)
                        .small()
                        .color(egui::Color32::from_rgb(105, 225, 165)),
                );
            } else {
                ui.label(
                    egui::RichText::new(s.app_capture_bypass_tip)
                        .small()
                        .color(egui::Color32::from_gray(145)),
                );
            }
        }

        // Always visible: Sidechain Ducking applies to both Local Music Deck & Captured App Audio
        ui.add_space(2.0);
        ui.checkbox(&mut self.params.duck_enabled, s.chk_ducking);
        if self.params.duck_enabled {
                ui.checkbox(&mut self.params.duck_stereo_link, s.chk_duck_stereo_link);
                egui::ComboBox::from_label(s.lbl_duck_mode)
                    .selected_text(lang.duck_mode_label(self.params.duck_mode))
                    .width(combo_w)
                    .truncate()
                    .show_ui(ui, |ui| {
                        for m in DuckingMode::ALL {
                            ui.selectable_value(
                                &mut self.params.duck_mode,
                                m,
                                lang.duck_mode_label(m),
                            );
                        }
                    });
                ui.add_space(4.0);
                let duck_col = egui::Color32::from_rgb(255, 165, 70);
                let freq_col = egui::Color32::from_rgb(75, 220, 240);
                if self.params.duck_mode == DuckingMode::FreqBand {
                    ui.columns(4, |cols| {
                        let th_txt = format!("{:.0}dB", self.params.duck_threshold_db);
                        Self::draw_fl_knob(
                            &mut cols[0],
                            "THRESH",
                            s.sld_duck_thresh,
                            &mut self.params.duck_threshold_db,
                            -50.0,
                            -6.0,
                            -30.0,
                            false,
                            false,
                            30.0,
                            duck_col,
                            th_txt,
                        );
                        let dp_txt = format!("-{:.0}dB", self.params.duck_depth_db);
                        Self::draw_fl_knob(
                            &mut cols[1],
                            "DEPTH",
                            s.sld_duck_depth,
                            &mut self.params.duck_depth_db,
                            0.0,
                            24.0,
                            10.0,
                            false,
                            false,
                            30.0,
                            duck_col,
                            dp_txt,
                        );
                        let rl_txt = format!("{:.0}ms", self.params.duck_release_ms);
                        Self::draw_fl_knob(
                            &mut cols[2],
                            "REL",
                            s.sld_duck_release,
                            &mut self.params.duck_release_ms,
                            80.0,
                            1200.0,
                            300.0,
                            false,
                            false,
                            30.0,
                            duck_col,
                            rl_txt,
                        );
                        let fr_txt = Self::format_freq_hz(self.params.duck_freq_hz);
                        Self::draw_fl_knob(
                            &mut cols[3],
                            "FREQ",
                            s.sld_duck_freq,
                            &mut self.params.duck_freq_hz,
                            250.0,
                            4000.0,
                            1000.0,
                            true,
                            false,
                            30.0,
                            freq_col,
                            fr_txt,
                        );
                    });
                } else {
                    ui.columns(3, |cols| {
                        let th_txt = format!("{:.0}dB", self.params.duck_threshold_db);
                        Self::draw_fl_knob(
                            &mut cols[0],
                            "THRESH",
                            s.sld_duck_thresh,
                            &mut self.params.duck_threshold_db,
                            -50.0,
                            -6.0,
                            -30.0,
                            false,
                            false,
                            32.0,
                            duck_col,
                            th_txt,
                        );
                        let dp_txt = format!("-{:.0}dB", self.params.duck_depth_db);
                        Self::draw_fl_knob(
                            &mut cols[1],
                            "DEPTH",
                            s.sld_duck_depth,
                            &mut self.params.duck_depth_db,
                            0.0,
                            24.0,
                            10.0,
                            false,
                            false,
                            32.0,
                            duck_col,
                            dp_txt,
                        );
                        let rl_txt = format!("{:.0}ms", self.params.duck_release_ms);
                        Self::draw_fl_knob(
                            &mut cols[2],
                            "REL",
                            s.sld_duck_release,
                            &mut self.params.duck_release_ms,
                            80.0,
                            1200.0,
                            300.0,
                            false,
                            false,
                            32.0,
                            duck_col,
                            rl_txt,
                        );
                    });
                }
        }

        if self.params.input_mode == InputMode::Ambisonic4ch {
            ui.separator();
            ui.horizontal(|ui| {
                ui.heading(s.sec_orientation);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    Self::draw_fx_collapse_btn(ui, &mut self.core_collapsed[0]);
                });
            });
            if !self.core_collapsed[0] {
                egui::ComboBox::from_label(s.lbl_mount)
                    .selected_text(lang.mount_label(self.params.mount))
                    .width(combo_w)
                    .truncate()
                    .show_ui(ui, |ui| {
                        for m in [
                            MountOrientation::Upright,
                            MountOrientation::Inverted,
                            MountOrientation::EndFire,
                        ] {
                            ui.selectable_value(&mut self.params.mount, m, lang.mount_label(m));
                        }
                    });

                ui.add(egui::Slider::new(&mut self.params.yaw_deg, -180.0..=180.0).text(s.sld_yaw));
                ui.add(egui::Slider::new(&mut self.params.pitch_deg, -90.0..=90.0).text(s.sld_pitch));
                ui.add(egui::Slider::new(&mut self.params.roll_deg, -180.0..=180.0).text(s.sld_roll));
                if ui.button(s.btn_reset_orientation).clicked() {
                    self.params.yaw_deg = 0.0;
                    self.params.pitch_deg = 0.0;
                    self.params.roll_deg = 0.0;
                }
            }

            ui.separator();
            ui.horizontal(|ui| {
                ui.heading(s.sec_ambi_spatial_fx);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    Self::draw_fx_collapse_btn(ui, &mut self.core_collapsed[1]);
                });
            });
            if !self.core_collapsed[1] {
                ui.checkbox(&mut self.params.ambi_focus_enabled, s.chk_ambi_focus);
                if self.params.ambi_focus_enabled {
                    let col = egui::Color32::from_rgb(56, 235, 140);
                    ui.columns(3, |cols| {
                        let az_txt = format!("{:+.0}°", self.params.ambi_focus_az_deg);
                        Self::draw_fl_knob(
                            &mut cols[0],
                            "AZ",
                            s.sld_ambi_az,
                            &mut self.params.ambi_focus_az_deg,
                            -180.0,
                            180.0,
                            0.0,
                            false,
                            true,
                            32.0,
                            col,
                            az_txt,
                        );
                        let el_txt = format!("{:+.0}°", self.params.ambi_focus_el_deg);
                        Self::draw_fl_knob(
                            &mut cols[1],
                            "EL",
                            s.sld_ambi_el,
                            &mut self.params.ambi_focus_el_deg,
                            -90.0,
                            90.0,
                            0.0,
                            false,
                            true,
                            32.0,
                            col,
                            el_txt,
                        );
                        let amt_txt = format!("{:.0}%", self.params.ambi_focus_amount * 100.0);
                        Self::draw_fl_knob(
                            &mut cols[2],
                            "FOCUS",
                            s.sld_ambi_focus_amt,
                            &mut self.params.ambi_focus_amount,
                            0.0,
                            1.0,
                            0.55,
                            false,
                            false,
                            32.0,
                            col,
                            amt_txt,
                        );
                    });
                }
                ui.checkbox(&mut self.params.ambi_null_enabled, s.chk_ambi_null);
                if self.params.ambi_null_enabled {
                    let col = egui::Color32::from_rgb(255, 85, 95);
                    ui.columns(3, |cols| {
                        let az_txt = format!("{:+.0}°", self.params.ambi_null_az_deg);
                        Self::draw_fl_knob(
                            &mut cols[0],
                            "AZ",
                            s.sld_ambi_az,
                            &mut self.params.ambi_null_az_deg,
                            -180.0,
                            180.0,
                            180.0,
                            false,
                            true,
                            32.0,
                            col,
                            az_txt,
                        );
                        let el_txt = format!("{:+.0}°", self.params.ambi_null_el_deg);
                        Self::draw_fl_knob(
                            &mut cols[1],
                            "EL",
                            s.sld_ambi_el,
                            &mut self.params.ambi_null_el_deg,
                            -90.0,
                            90.0,
                            0.0,
                            false,
                            true,
                            32.0,
                            col,
                            el_txt,
                        );
                        let dep_txt = format!("{:.0}%", self.params.ambi_null_depth * 100.0);
                        Self::draw_fl_knob(
                            &mut cols[2],
                            "NULL",
                            s.sld_ambi_null_depth,
                            &mut self.params.ambi_null_depth,
                            0.0,
                            1.0,
                            0.85,
                            false,
                            false,
                            32.0,
                            col,
                            dep_txt,
                        );
                    });
                }
                ui.add_space(4.0);
                ui.columns(2, |cols| {
                    let z_txt = format!("{:.0}%", self.params.ambi_z_suppress * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "Z-CUT",
                        s.sld_ambi_z_suppress,
                        &mut self.params.ambi_z_suppress,
                        0.0,
                        1.0,
                        0.0,
                        false,
                        false,
                        32.0,
                        egui::Color32::from_rgb(100, 175, 255),
                        z_txt,
                    );
                    let dir_txt = format!("{:.2}x", self.params.ambi_vector_gain);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "DIR",
                        s.sld_ambi_vec_gain,
                        &mut self.params.ambi_vector_gain,
                        0.5,
                        1.8,
                        1.0,
                        false,
                        true,
                        32.0,
                        egui::Color32::from_rgb(245, 200, 85),
                        dir_txt,
                    );
                });
            }

            ui.separator();
            ui.horizontal(|ui| {
                ui.heading(s.sec_decoder);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    Self::draw_fx_collapse_btn(ui, &mut self.core_collapsed[2]);
                });
            });
            if !self.core_collapsed[2] {
                egui::ComboBox::from_label(s.lbl_mode)
                    .selected_text(lang.decode_mode_label(self.params.decode_mode))
                    .width(combo_w)
                    .truncate()
                    .show_ui(ui, |ui| {
                        for mode in [
                            DecodeMode::XYCardioid,
                            DecodeMode::SpatialFocus,
                            DecodeMode::MidSide,
                            DecodeMode::DualVirtual,
                        ] {
                            ui.selectable_value(
                                &mut self.params.decode_mode,
                                mode,
                                lang.decode_mode_label(mode),
                            );
                        }
                    });

                if self.params.decode_mode != DecodeMode::MidSide {
                    ui.add(
                        egui::Slider::new(&mut self.params.stereo_angle_deg, 30.0..=180.0)
                            .text(s.sld_angle),
                    );
                }
                if matches!(
                    self.params.decode_mode,
                    DecodeMode::MidSide | DecodeMode::DualVirtual
                ) {
                    let pat_name = if self.params.directivity < 0.15 {
                        s.pat_omni
                    } else if self.params.directivity < 0.58 {
                        s.pat_cardioid
                    } else if self.params.directivity < 0.85 {
                        s.pat_supercardioid
                    } else {
                        s.pat_figure8
                    };
                    ui.add(
                        egui::Slider::new(&mut self.params.directivity, 0.0..=1.0).text(pat_name),
                    );
                    if self.params.decode_mode == DecodeMode::DualVirtual
                        && self.params.stereo_angle_deg > 155.0
                        && self.params.directivity > 0.85
                    {
                        ui.label(
                            egui::RichText::new(s.hint_figure8_180)
                                .small()
                                .color(egui::Color32::from_rgb(245, 190, 80)),
                        );
                    }
                }

                let width_label = if self.params.decode_mode == DecodeMode::SpatialFocus {
                    s.sld_focus
                } else {
                    s.sld_width
                };
                ui.add(
                    egui::Slider::new(&mut self.params.stereo_width, 0.5..=2.5).text(width_label),
                );
            }
        }

        ui.separator();
        ui.horizontal(|ui| {
            ui.heading(s.sec_output_trim);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                Self::draw_fx_collapse_btn(ui, &mut self.core_collapsed[3]);
            });
        });
        if !self.core_collapsed[3] {
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.hpf_enabled, s.chk_hpf);
                ui.checkbox(&mut self.params.muted, s.chk_mute);
            });
            ui.add(
                egui::Slider::new(&mut self.params.output_gain_db, -24.0..=24.0)
                    .text(s.sld_output_gain),
            );

            ui.collapsing(s.grp_capsule_trim, |ui| {
                for i in 0..4 {
                    ui.add(
                        egui::Slider::new(&mut self.params.channel_trim_db[i], -12.0..=12.0)
                            .text(CAPSULE_LABELS[i]),
                    );
                }
                if ui.button(s.btn_reset_trim).clicked() {
                    self.params.channel_trim_db = [0.0; 4];
                }
            });
        }

        // Mono -> Binaural Virtual Stereo Stage (draggable Ears & Mic Source canvas)
        ui.separator();
        ui.horizontal(|ui| {
            ui.heading(s.sec_mono_binaural);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                Self::draw_fx_collapse_btn(ui, &mut self.core_collapsed[4]);
            });
        });
        if !self.core_collapsed[4] {
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.mono_spatial_enabled, s.chk_mono_binaural);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button(s.btn_reset_stage).clicked() {
                        self.params.mono_src_x = 0.75;
                        self.params.mono_src_y = 0.0;
                        self.params.mono_head_x = 0.0;
                        self.params.mono_head_y = 0.0;
                        self.params.mono_head_yaw_deg = 0.0;
                        self.params.mono_ear_spacing_m = 0.18;
                        self.params.mono_room_amount = 0.20;
                    }
                });
            });
            if self.params.mono_spatial_enabled && !self.show_3d {
                ui.label(
                    egui::RichText::new(s.mono_binaural_hint)
                        .small()
                        .color(egui::Color32::from_gray(145)),
                );
                ui.add_space(4.0);
                let w = ui.available_width().clamp(210.0, 320.0);
                let h = (w * 0.86).clamp(185.0, 245.0);
                self.draw_mono_binaural_canvas(ui, egui::vec2(w, h));
            }
            ui.add_space(4.0);
            ui.columns(3, |cols| {
                let yaw_txt = format!("{:+.0}°", self.params.mono_head_yaw_deg);
                Self::draw_fl_knob(
                    &mut cols[0],
                    "YAW",
                    s.sld_mono_yaw,
                    &mut self.params.mono_head_yaw_deg,
                    -180.0,
                    180.0,
                    0.0,
                    false,
                    true,
                    32.0,
                    egui::Color32::from_rgb(95, 220, 245),
                    yaw_txt,
                );
                let mut ear_cm = self.params.mono_ear_spacing_m * 100.0;
                let ear_txt = format!("{:.0}cm", ear_cm);
                Self::draw_fl_knob(
                    &mut cols[1],
                    "EARS",
                    s.sld_mono_ears,
                    &mut ear_cm,
                    10.0,
                    36.0,
                    18.0,
                    false,
                    false,
                    32.0,
                    egui::Color32::from_rgb(245, 130, 210),
                    ear_txt,
                );
                self.params.mono_ear_spacing_m = (ear_cm * 0.01).clamp(0.10, 0.36);

                let room_txt = format!("{:.0}%", self.params.mono_room_amount * 100.0);
                Self::draw_fl_knob(
                    &mut cols[2],
                    "ROOM",
                    s.sld_mono_room,
                    &mut self.params.mono_room_amount,
                    0.0,
                    1.0,
                    0.20,
                    false,
                    false,
                    32.0,
                    egui::Color32::from_rgb(255, 185, 80),
                    room_txt,
                );
            });
        }
    }

    /// Interactive 2D top-down acoustic stage for Mono -> Binaural stereo spatialization.
    /// Drag the Mic source, Listener Head, or Left/Right Ears directly on the canvas.
    fn draw_mono_binaural_canvas(&mut self, ui: &mut egui::Ui, desired_size: egui::Vec2) {
        use crate::dsp::binaural::{compute_binaural_geometry, BinauralParams};

        let size = egui::vec2(desired_size.x.max(180.0), desired_size.y.max(160.0));
        let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
        let painter = ui.painter_at(rect);

        // Dark studio stage canvas in Dark Mode; FL Studio soft slate-gray in Light Mode
        let dark = ui.visuals().dark_mode;
        painter.rect_filled(
            rect,
            6.0,
            if dark {
                egui::Color32::from_rgb(13, 16, 22)
            } else {
                egui::Color32::from_rgb(56, 63, 74)
            },
        );
        painter.rect_stroke(
            rect,
            6.0,
            egui::Stroke::new(
                1.0_f32,
                if self.params.mono_spatial_enabled {
                    egui::Color32::from_rgb(65, 165, 195)
                } else if dark {
                    egui::Color32::from_gray(46)
                } else {
                    egui::Color32::from_rgb(145, 154, 168)
                },
            ),
            egui::StrokeKind::Inside,
        );

        let center = rect.center();
        let stage_radius_m = 2.0_f32;
        let px_per_m = (rect.width().min(rect.height()) * 0.44) / stage_radius_m;

        // Acoustic (+X Front = screen Up, +Y Left = screen Left) <-> Canvas Pos
        let world_to_screen = |wx: f32, wy: f32| -> egui::Pos2 {
            egui::pos2(center.x - wy * px_per_m, center.y - wx * px_per_m)
        };
        let screen_to_world = |p: egui::Pos2| -> (f32, f32) {
            let wx = (center.y - p.y) / px_per_m;
            let wy = (center.x - p.x) / px_per_m;
            (wx, wy)
        };

        // Concentric distance rings (0.5 m, 1.0 m, 1.5 m, 2.0 m)
        for r_m in [0.5_f32, 1.0, 1.5, 2.0] {
            painter.circle_stroke(
                center,
                r_m * px_per_m,
                egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(85, 100, 125, 38)),
            );
        }
        // Subtle crosshair axes
        painter.line_segment(
            [egui::pos2(rect.left() + 6.0, center.y), egui::pos2(rect.right() - 6.0, center.y)],
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(85, 100, 125, 32)),
        );
        painter.line_segment(
            [egui::pos2(center.x, rect.top() + 6.0), egui::pos2(center.x, rect.bottom() - 6.0)],
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(85, 100, 125, 32)),
        );
        painter.text(
            egui::pos2(center.x, rect.top() + 4.0),
            egui::Align2::CENTER_TOP,
            "FRONT",
            egui::FontId::monospace(8.5),
            egui::Color32::from_gray(95),
        );
        painter.text(
            egui::pos2(rect.left() + 6.0, center.y - 2.0),
            egui::Align2::LEFT_BOTTOM,
            "L",
            egui::FontId::monospace(9.0),
            egui::Color32::from_rgba_unmultiplied(65, 220, 235, 140),
        );
        painter.text(
            egui::pos2(rect.right() - 6.0, center.y - 2.0),
            egui::Align2::RIGHT_BOTTOM,
            "R",
            egui::FontId::monospace(9.0),
            egui::Color32::from_rgba_unmultiplied(245, 115, 205, 140),
        );

        let cur_params = BinauralParams {
            src_x: self.params.mono_src_x,
            src_y: self.params.mono_src_y,
            head_x: self.params.mono_head_x,
            head_y: self.params.mono_head_y,
            head_yaw_deg: self.params.mono_head_yaw_deg,
            ear_spacing_m: self.params.mono_ear_spacing_m,
            room_amount: self.params.mono_room_amount,
        };
        let geo = compute_binaural_geometry(cur_params);

        let head_pos = world_to_screen(self.params.mono_head_x, self.params.mono_head_y);
        let src_pos = world_to_screen(self.params.mono_src_x, self.params.mono_src_y);
        // Scale ear visual handles slightly for easy grabbing while preserving exact orientation & ratio
        let ear_vis_scale = 2.4_f32;
        let ear_l_vis = world_to_screen(
            self.params.mono_head_x + (geo.ear_l[0] - self.params.mono_head_x) * ear_vis_scale,
            self.params.mono_head_y + (geo.ear_l[1] - self.params.mono_head_y) * ear_vis_scale,
        );
        let ear_r_vis = world_to_screen(
            self.params.mono_head_x + (geo.ear_r[0] - self.params.mono_head_x) * ear_vis_scale,
            self.params.mono_head_y + (geo.ear_r[1] - self.params.mono_head_y) * ear_vis_scale,
        );

        // Hit-testing & live dragging: 0=Mic Source, 1=Head, 2=Left Ear, 3=Right Ear
        if resp.drag_started() {
            if let Some(p) = resp.interact_pointer_pos() {
                let d_src = p.distance(src_pos);
                let d_el = p.distance(ear_l_vis);
                let d_er = p.distance(ear_r_vis);
                let d_head = p.distance(head_pos);
                if d_src <= 18.0 {
                    self.dragging_stage_item = Some(0);
                } else if d_el <= 13.0 {
                    self.dragging_stage_item = Some(2);
                } else if d_er <= 13.0 {
                    self.dragging_stage_item = Some(3);
                } else if d_head <= 22.0 {
                    self.dragging_stage_item = Some(1);
                } else {
                    // Clicking empty space moves the Mic source directly there
                    self.dragging_stage_item = Some(0);
                }
            }
        }
        if resp.dragged() || resp.clicked() {
            if let Some(p) = resp.interact_pointer_pos() {
                let (wx, wy) = screen_to_world(p);
                let target = self.dragging_stage_item.unwrap_or(0);
                match target {
                    0 => {
                        self.params.mono_src_x = wx.clamp(-2.2, 2.2);
                        self.params.mono_src_y = wy.clamp(-2.2, 2.2);
                    }
                    1 => {
                        self.params.mono_head_x = wx.clamp(-1.4, 1.4);
                        self.params.mono_head_y = wy.clamp(-1.4, 1.4);
                    }
                    2 | 3 => {
                        // Dragging Left or Right Ear rotates head yaw and adjusts ear spacing
                        let dx = wx - self.params.mono_head_x;
                        let dy = wy - self.params.mono_head_y;
                        let dist_vis = dx.hypot(dy);
                        if dist_vis > 0.05 {
                            // Left ear direction is (-sin(yaw), cos(yaw)), so yaw = atan2(-dx, dy)
                            let (lx, ly) = if target == 2 { (dx, dy) } else { (-dx, -dy) };
                            self.params.mono_head_yaw_deg = (-lx).atan2(ly).to_degrees();
                            let spacing = (dist_vis / ear_vis_scale) * 2.0;
                            self.params.mono_ear_spacing_m = spacing.clamp(0.10, 0.36);
                        }
                    }
                    _ => {}
                }
            }
        }
        if resp.drag_stopped() {
            self.dragging_stage_item = None;
        }

        // Recompute visual positions using live effective params (Base + OSC Offset) for zero-lag feedback
        let eff = if self.osc_enabled {
            self.osc_offsets.apply_to(&self.params)
        } else {
            self.params.clone()
        };
        let geo = compute_binaural_geometry(BinauralParams {
            src_x: eff.mono_src_x,
            src_y: eff.mono_src_y,
            head_x: eff.mono_head_x,
            head_y: eff.mono_head_y,
            head_yaw_deg: eff.mono_head_yaw_deg,
            ear_spacing_m: eff.mono_ear_spacing_m,
            room_amount: eff.mono_room_amount,
        });
        let head_pos = world_to_screen(eff.mono_head_x, eff.mono_head_y);
        let src_pos = world_to_screen(eff.mono_src_x, eff.mono_src_y);
        let ear_l_vis = world_to_screen(
            eff.mono_head_x + (geo.ear_l[0] - eff.mono_head_x) * ear_vis_scale,
            eff.mono_head_y + (geo.ear_l[1] - eff.mono_head_y) * ear_vis_scale,
        );
        let ear_r_vis = world_to_screen(
            eff.mono_head_x + (geo.ear_r[0] - eff.mono_head_x) * ear_vis_scale,
            eff.mono_head_y + (geo.ear_r[1] - eff.mono_head_y) * ear_vis_scale,
        );

        let cyan = egui::Color32::from_rgb(65, 220, 235);
        let magenta = egui::Color32::from_rgb(245, 115, 205);
        let mic_col = egui::Color32::from_rgb(255, 200, 75);

        // Acoustic rays from Mic Source -> Left Ear & Right Ear
        painter.line_segment(
            [src_pos, ear_l_vis],
            egui::Stroke::new(1.3_f32, egui::Color32::from_rgba_unmultiplied(65, 220, 235, 125)),
        );
        painter.line_segment(
            [src_pos, ear_r_vis],
            egui::Stroke::new(1.3_f32, egui::Color32::from_rgba_unmultiplied(245, 115, 205, 125)),
        );

        // Interaural axis bar connecting Left & Right ears
        painter.line_segment(
            [ear_l_vis, ear_r_vis],
            egui::Stroke::new(2.0_f32, egui::Color32::from_gray(95)),
        );

        // Listener Head circle + forward nose indicator
        let head_r = (ear_l_vis.distance(head_pos) * 0.72).clamp(11.0, 20.0);
        let yaw_rad = self.params.mono_head_yaw_deg.to_radians();
        let nose_tip = world_to_screen(
            self.params.mono_head_x + yaw_rad.cos() * (self.params.mono_ear_spacing_m * 1.65),
            self.params.mono_head_y + yaw_rad.sin() * (self.params.mono_ear_spacing_m * 1.65),
        );
        painter.line_segment(
            [head_pos, nose_tip],
            egui::Stroke::new(2.2_f32, egui::Color32::from_rgb(180, 215, 240)),
        );
        painter.circle_filled(head_pos, head_r, egui::Color32::from_rgb(34, 40, 52));
        painter.circle_stroke(
            head_pos,
            head_r,
            egui::Stroke::new(1.6_f32, egui::Color32::from_gray(165)),
        );

        // Left Ear (Cyan) & Right Ear (Magenta) draggable handles
        painter.circle_filled(ear_l_vis, 7.0, cyan);
        painter.circle_stroke(ear_l_vis, 7.0, egui::Stroke::new(1.2_f32, egui::Color32::WHITE));
        painter.text(
            ear_l_vis,
            egui::Align2::CENTER_CENTER,
            "L",
            egui::FontId::monospace(9.0),
            egui::Color32::from_rgb(12, 16, 22),
        );

        painter.circle_filled(ear_r_vis, 7.0, magenta);
        painter.circle_stroke(ear_r_vis, 7.0, egui::Stroke::new(1.2_f32, egui::Color32::WHITE));
        painter.text(
            ear_r_vis,
            egui::Align2::CENTER_CENTER,
            "R",
            egui::FontId::monospace(9.0),
            egui::Color32::from_rgb(12, 16, 22),
        );

        // Sound Source (Mic) with concentric wave glow
        painter.circle_stroke(
            src_pos,
            16.0,
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(255, 200, 75, 55)),
        );
        painter.circle_stroke(
            src_pos,
            11.5,
            egui::Stroke::new(1.2_f32, egui::Color32::from_rgba_unmultiplied(255, 200, 75, 110)),
        );
        painter.circle_filled(src_pos, 7.5, mic_col);
        painter.circle_stroke(src_pos, 7.5, egui::Stroke::new(1.2_f32, egui::Color32::WHITE));
        painter.text(
            egui::pos2(src_pos.x, src_pos.y - 12.0),
            egui::Align2::CENTER_BOTTOM,
            "MIC",
            egui::FontId::monospace(9.0),
            mic_col,
        );

        // Live psychoacoustic ITD & ILD readout at bottom of canvas
        painter.text(
            egui::pos2(rect.left() + 6.0, rect.bottom() - 4.0),
            egui::Align2::LEFT_BOTTOM,
            format!("ITD {:+.2}ms", geo.itd_ms),
            egui::FontId::monospace(9.5),
            egui::Color32::from_gray(165),
        );
        painter.text(
            egui::pos2(rect.right() - 6.0, rect.bottom() - 4.0),
            egui::Align2::RIGHT_BOTTOM,
            format!("ILD {:+.1}dB", geo.ild_db),
            egui::FontId::monospace(9.5),
            egui::Color32::from_gray(165),
        );
    }

    fn format_freq_hz(hz: f32) -> String {
        if hz >= 10_000.0 {
            format!("{:.1}kHz", hz / 1000.0)
        } else if hz >= 1_000.0 {
            format!("{:.2}kHz", hz / 1000.0)
        } else {
            format!("{:.0}Hz", hz)
        }
    }

    /// FL Studio-style rotary knob: vertical drag (Shift = fine), double-click or right-click to reset.
    #[allow(clippy::too_many_arguments)]
    fn draw_fl_knob(
        ui: &mut egui::Ui,
        label: &str,
        tooltip_title: &str,
        value: &mut f32,
        min: f32,
        max: f32,
        default_val: f32,
        logarithmic: bool,
        bipolar: bool,
        diameter: f32,
        accent: egui::Color32,
        value_text: String,
    ) {
        let val_to_t = |v: f32| -> f32 {
            let vc = v.clamp(min, max);
            if logarithmic && min > 0.0 {
                ((vc.ln() - min.ln()) / (max.ln() - min.ln()).max(1e-6)).clamp(0.0, 1.0)
            } else {
                ((vc - min) / (max - min).max(1e-6)).clamp(0.0, 1.0)
            }
        };
        let t_to_val = |t: f32| -> f32 {
            let tc = t.clamp(0.0, 1.0);
            if logarithmic && min > 0.0 {
                (min.ln() + tc * (max.ln() - min.ln())).exp().clamp(min, max)
            } else {
                (min + tc * (max - min)).clamp(min, max)
            }
        };

        let dark = ui.visuals().dark_mode;
        ui.vertical_centered(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(
                egui::RichText::new(label)
                    .size(10.0)
                    .strong()
                    .color(if dark {
                        egui::Color32::from_gray(175)
                    } else {
                        egui::Color32::from_gray(65)
                    }),
            );

            let (rect, response) =
                ui.allocate_exact_size(egui::vec2(diameter, diameter), egui::Sense::click_and_drag());

            if response.double_clicked() || response.secondary_clicked() {
                *value = default_val;
            } else if response.dragged() {
                let fine = ui.input(|i| i.modifiers.shift);
                let sens = if fine { 0.0014 } else { 0.0058 };
                let dy = -response.drag_delta().y;
                if dy.abs() > 0.0 {
                    let next_t = (val_to_t(*value) + dy * sens).clamp(0.0, 1.0);
                    *value = t_to_val(next_t);
                }
            }

            let active = response.dragged() || response.hovered();
            if active {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
            }

            let painter = ui.painter();
            let center = rect.center();
            let r = diameter * 0.5;
            let r_arc = r - 2.0;
            let r_cap = (r - 5.2).max(6.0);

            // Standard 270-degree audio knob sweep: 7:30 (135 deg) clockwise to 4:30 (405 deg)
            let start_ang = std::f32::consts::FRAC_PI_4 * 3.0;
            let sweep_ang = std::f32::consts::FRAC_PI_2 * 3.0;
            let t_cur = val_to_t(*value);
            let cur_ang = start_ang + t_cur * sweep_ang;

            // Background arc track
            let track_steps = 28;
            let mut track_pts = Vec::with_capacity(track_steps + 1);
            for i in 0..=track_steps {
                let a = start_ang + (i as f32 / track_steps as f32) * sweep_ang;
                track_pts.push(egui::pos2(
                    center.x + a.cos() * r_arc,
                    center.y + a.sin() * r_arc,
                ));
            }
            painter.add(egui::Shape::line(
                track_pts,
                egui::Stroke::new(2.8_f32, egui::Color32::from_rgb(36, 40, 48)),
            ));

            // Active colored arc (from center if bipolar, or from min if unipolar)
            let (arc_t0, arc_t1) = if bipolar {
                let tc = val_to_t(default_val);
                if t_cur >= tc {
                    (tc, t_cur)
                } else {
                    (t_cur, tc)
                }
            } else {
                (0.0, t_cur)
            };
            if (arc_t1 - arc_t0) > 0.004 {
                let segs = (((arc_t1 - arc_t0) * 28.0).ceil() as usize).max(3);
                let mut arc_pts = Vec::with_capacity(segs + 1);
                for i in 0..=segs {
                    let frac = i as f32 / segs as f32;
                    let a = start_ang + (arc_t0 + frac * (arc_t1 - arc_t0)) * sweep_ang;
                    arc_pts.push(egui::pos2(
                        center.x + a.cos() * r_arc,
                        center.y + a.sin() * r_arc,
                    ));
                }
                if active {
                    painter.add(egui::Shape::line(
                        arc_pts.clone(),
                        egui::Stroke::new(
                            4.6_f32,
                            egui::Color32::from_rgba_unmultiplied(
                                accent.r(),
                                accent.g(),
                                accent.b(),
                                55,
                            ),
                        ),
                    ));
                }
                painter.add(egui::Shape::line(arc_pts, egui::Stroke::new(2.8_f32, accent)));
            }

            // Center 12 o'clock notch tick for bipolar knobs
            if bipolar {
                let top_ang = start_ang + val_to_t(default_val) * sweep_ang;
                painter.line_segment(
                    [
                        egui::pos2(
                            center.x + top_ang.cos() * (r_arc - 2.0),
                            center.y + top_ang.sin() * (r_arc - 2.0),
                        ),
                        egui::pos2(
                            center.x + top_ang.cos() * (r_arc + 1.8),
                            center.y + top_ang.sin() * (r_arc + 1.8),
                        ),
                    ],
                    egui::Stroke::new(1.2_f32, egui::Color32::from_gray(120)),
                );
            }

            // Metallic FL-style knob cap
            let cap_fill = if active {
                egui::Color32::from_rgb(56, 62, 74)
            } else {
                egui::Color32::from_rgb(44, 49, 58)
            };
            painter.circle_filled(center, r_cap, cap_fill);
            painter.circle_stroke(
                center,
                r_cap,
                egui::Stroke::new(1.2_f32, egui::Color32::from_rgb(18, 20, 26)),
            );
            painter.circle_stroke(
                center,
                (r_cap - 1.4).max(3.0),
                egui::Stroke::new(
                    1.0_f32,
                    egui::Color32::from_rgba_unmultiplied(255, 255, 255, if active { 32 } else { 18 }),
                ),
            );

            // Pointer line on cap
            let ptr_col = if active {
                egui::Color32::WHITE
            } else {
                egui::Color32::from_rgb(230, 236, 246)
            };
            painter.line_segment(
                [
                    egui::pos2(
                        center.x + cur_ang.cos() * (r_cap * 0.25),
                        center.y + cur_ang.sin() * (r_cap * 0.25),
                    ),
                    egui::pos2(
                        center.x + cur_ang.cos() * (r_cap * 0.86),
                        center.y + cur_ang.sin() * (r_cap * 0.86),
                    ),
                ],
                egui::Stroke::new(2.0_f32, ptr_col),
            );

            let readout_col = if active {
                accent
            } else if dark {
                egui::Color32::from_gray(165)
            } else {
                egui::Color32::from_gray(65)
            };
            ui.label(
                egui::RichText::new(&value_text)
                    .monospace()
                    .size(10.0)
                    .color(readout_col),
            );

            response.on_hover_text(format!(
                "{tooltip_title}: {value_text}\nDrag up/down | Shift: Fine | Double-click / Right-click: Reset"
            ));
        });
    }

    /// Vector-drawn chevron collapse button (never relies on system Unicode triangle glyphs).
    fn draw_fx_collapse_btn(ui: &mut egui::Ui, collapsed: &mut bool) {
        let (rect, resp) =
            ui.allocate_exact_size(egui::vec2(18.0, 18.0), egui::Sense::click());
        if resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        if resp.clicked() {
            *collapsed = !*collapsed;
        }
        let painter = ui.painter_at(rect);
        let dark = ui.visuals().dark_mode;
        let fill = if dark {
            if resp.hovered() {
                egui::Color32::from_rgb(52, 58, 70)
            } else {
                egui::Color32::from_rgb(34, 38, 46)
            }
        } else if resp.hovered() {
            egui::Color32::from_rgb(208, 214, 224)
        } else {
            egui::Color32::from_rgb(226, 230, 236)
        };
        painter.rect_filled(rect, 3.0, fill);
        painter.rect_stroke(
            rect,
            3.0,
            egui::Stroke::new(
                1.0_f32,
                if dark {
                    egui::Color32::from_gray(64)
                } else {
                    egui::Color32::from_gray(170)
                },
            ),
            egui::StrokeKind::Inside,
        );
        let c = rect.center();
        let arrow_col = if dark {
            if resp.hovered() {
                egui::Color32::from_gray(235)
            } else {
                egui::Color32::from_gray(175)
            }
        } else if resp.hovered() {
            egui::Color32::from_gray(25)
        } else {
            egui::Color32::from_gray(75)
        };
        let pts = if *collapsed {
            // Right-pointing vector triangle `>`
            vec![
                egui::pos2(c.x - 2.5, c.y - 4.0),
                egui::pos2(c.x + 3.5, c.y),
                egui::pos2(c.x - 2.5, c.y + 4.0),
            ]
        } else {
            // Down-pointing vector triangle `v`
            vec![
                egui::pos2(c.x - 4.0, c.y - 2.0),
                egui::pos2(c.x + 4.0, c.y - 2.0),
                egui::pos2(c.x, c.y + 3.5),
            ]
        };
        painter.add(egui::Shape::convex_polygon(
            pts,
            arrow_col,
            egui::Stroke::NONE,
        ));
    }

    fn draw_fx_denoise_card(&mut self, ui: &mut egui::Ui) {
        let s = self.language.strings();
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.denoise_enabled, s.chk_denoise);
                if self.params.denoise_enabled {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        Self::draw_fx_collapse_btn(ui, &mut self.fx_collapsed[0]);
                        if !self.fx_collapsed[0] {
                            let can_learn = self.audio.is_running;
                            if ui
                                .add_enabled(
                                    can_learn,
                                    egui::Button::new(s.btn_denoise_learn).small(),
                                )
                                .clicked()
                            {
                                self.params.denoise_learn_seq =
                                    self.params.denoise_learn_seq.wrapping_add(1).max(1);
                            }
                        }
                    });
                }
            });
            if self.params.denoise_enabled && !self.fx_collapsed[0] {
                let dark = ui.visuals().dark_mode;
                let status = self.telemetry.denoise_status;
                let (status_text, status_color) = if status == 1 {
                    (
                        s.denoise_status_waiting.to_string(),
                        if dark {
                            egui::Color32::from_rgb(255, 205, 85)
                        } else {
                            egui::Color32::from_rgb(185, 110, 10)
                        },
                    )
                } else if (2..=100).contains(&status) {
                    (
                        format!("{} {}%", s.denoise_status_learning, status),
                        if dark {
                            egui::Color32::from_rgb(75, 220, 240)
                        } else {
                            egui::Color32::from_rgb(12, 115, 185)
                        },
                    )
                } else if status >= 101 {
                    (
                        s.denoise_status_ready.to_string(),
                        if dark {
                            egui::Color32::from_rgb(105, 225, 145)
                        } else {
                            egui::Color32::from_rgb(18, 138, 68)
                        },
                    )
                } else {
                    (
                        s.denoise_status_unlearned.to_string(),
                        if dark {
                            egui::Color32::from_rgb(245, 195, 80)
                        } else {
                            egui::Color32::from_rgb(180, 105, 10)
                        },
                    )
                };
                ui.horizontal(|ui| {
                    if status >= 101 {
                        // Crisp vector-drawn green checkmark (avoids missing Unicode glyph boxes)
                        let (ck_rect, _) =
                            ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
                        let p = ui.painter_at(ck_rect);
                        let stroke = egui::Stroke::new(1.8_f32, status_color);
                        p.line_segment(
                            [
                                egui::pos2(ck_rect.left() + 1.5, ck_rect.center().y),
                                egui::pos2(ck_rect.center().x - 1.0, ck_rect.bottom() - 2.0),
                            ],
                            stroke,
                        );
                        p.line_segment(
                            [
                                egui::pos2(ck_rect.center().x - 1.0, ck_rect.bottom() - 2.0),
                                egui::pos2(ck_rect.right() - 1.0, ck_rect.top() + 2.0),
                            ],
                            stroke,
                        );
                    }
                    ui.label(egui::RichText::new(status_text).small().color(status_color));
                });
                ui.add_space(4.0);
                let col = egui::Color32::from_rgb(70, 215, 245);
                ui.columns(2, |cols| {
                    let str_txt = format!("{:.0}%", self.params.denoise_strength * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "STRENGTH",
                        s.sld_denoise_strength,
                        &mut self.params.denoise_strength,
                        0.0,
                        1.0,
                        0.75,
                        false,
                        false,
                        36.0,
                        col,
                        str_txt,
                    );
                    let cut_txt = format!("-{:.0}dB", self.params.denoise_max_cut_db);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "MAX CUT",
                        s.sld_denoise_max_cut,
                        &mut self.params.denoise_max_cut_db,
                        6.0,
                        30.0,
                        18.0,
                        false,
                        false,
                        36.0,
                        col,
                        cut_txt,
                    );
                });
            }
        });
    }

    fn draw_fx_gate_card(&mut self, ui: &mut egui::Ui) {
        let s = self.language.strings();
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.gate_enabled, s.chk_gate);
                if self.params.gate_enabled {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        Self::draw_fx_collapse_btn(ui, &mut self.fx_collapsed[1]);
                    });
                }
            });
            if self.params.gate_enabled && !self.fx_collapsed[1] {
                ui.add_space(4.0);
                let txt = format!("{:.1}dB", self.params.gate_threshold_db);
                Self::draw_fl_knob(
                    ui,
                    "THRESH",
                    s.sld_gate_thresh,
                    &mut self.params.gate_threshold_db,
                    -70.0,
                    -10.0,
                    -45.0,
                    false,
                    false,
                    38.0,
                    egui::Color32::from_rgb(80, 210, 145),
                    txt,
                );
            }
        });
    }

    fn draw_fx_eq_card(&mut self, ui: &mut egui::Ui) {
        let s = self.language.strings();
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.eq_enabled, s.chk_eq);
                if self.params.eq_enabled {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        Self::draw_fx_collapse_btn(ui, &mut self.fx_collapsed[3]);
                        if !self.fx_collapsed[3] && ui.small_button(s.btn_reset_eq).clicked() {
                            self.params.eq_low_cut_hz = EQ_LOW_CUT_RANGE.0;
                            self.params.eq_low_db = 0.0;
                            self.params.eq_mid_db = 0.0;
                            self.params.eq_high_db = 0.0;
                            self.params.eq_low_freq_hz = EQ_BAND_FREQS[0];
                            self.params.eq_mid_freq_hz = EQ_BAND_FREQS[1];
                            self.params.eq_high_freq_hz = EQ_BAND_FREQS[2];
                            self.params.eq_low_q = 0.71;
                            self.params.eq_mid_q = 1.0;
                            self.params.eq_high_q = 0.71;
                            self.params.eq_high_cut_hz = EQ_HIGH_CUT_RANGE.1;
                        }
                    });
                }
            });
            if self.params.eq_enabled && !self.fx_collapsed[3] {
                self.draw_eq_curve(ui);
                ui.add_space(6.0);
                let lc_col = egui::Color32::from_rgb(255, 95, 95);
                let low_col = egui::Color32::from_rgb(255, 130, 85);
                let mid_col = egui::Color32::from_rgb(70, 220, 235);
                let high_col = egui::Color32::from_rgb(150, 145, 255);
                let hc_col = egui::Color32::from_rgb(245, 115, 205);
                ui.columns(5, |cols| {
                    // Band 1: Low Cut (HPF)
                    let lc_txt = if self.params.eq_low_cut_hz <= 21.0 {
                        "OFF".to_string()
                    } else {
                        Self::format_freq_hz(self.params.eq_low_cut_hz)
                    };
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "L.CUT",
                        s.sld_eq_low_cut,
                        &mut self.params.eq_low_cut_hz,
                        EQ_LOW_CUT_RANGE.0,
                        EQ_LOW_CUT_RANGE.1,
                        EQ_LOW_CUT_RANGE.0,
                        true,
                        false,
                        32.0,
                        lc_col,
                        lc_txt,
                    );

                    // Band 2: Low Shelf (Gain + Freq)
                    let low_db_txt = format!("{:+.1}dB", self.params.eq_low_db);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "LOW",
                        s.sld_eq_low,
                        &mut self.params.eq_low_db,
                        -12.0,
                        12.0,
                        0.0,
                        false,
                        true,
                        32.0,
                        low_col,
                        low_db_txt,
                    );
                    cols[1].add_space(4.0);
                    let low_f_txt = Self::format_freq_hz(self.params.eq_low_freq_hz);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        s.lbl_eq_freq,
                        s.lbl_eq_freq,
                        &mut self.params.eq_low_freq_hz,
                        EQ_BAND_FREQ_RANGES[0].0,
                        EQ_BAND_FREQ_RANGES[0].1,
                        EQ_BAND_FREQS[0],
                        true,
                        false,
                        28.0,
                        low_col,
                        low_f_txt,
                    );
                    cols[1].add_space(4.0);
                    let low_q_txt = format!("{:.2}", self.params.eq_low_q);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "BW",
                        s.lbl_eq_bw,
                        &mut self.params.eq_low_q,
                        0.35,
                        2.5,
                        0.71,
                        true,
                        false,
                        26.0,
                        low_col,
                        low_q_txt,
                    );

                    // Band 3: Mid Peak (Gain + Freq + BW)
                    let mid_db_txt = format!("{:+.1}dB", self.params.eq_mid_db);
                    Self::draw_fl_knob(
                        &mut cols[2],
                        "MID",
                        s.sld_eq_mid,
                        &mut self.params.eq_mid_db,
                        -12.0,
                        12.0,
                        0.0,
                        false,
                        true,
                        32.0,
                        mid_col,
                        mid_db_txt,
                    );
                    cols[2].add_space(4.0);
                    let mid_f_txt = Self::format_freq_hz(self.params.eq_mid_freq_hz);
                    Self::draw_fl_knob(
                        &mut cols[2],
                        s.lbl_eq_freq,
                        s.lbl_eq_freq,
                        &mut self.params.eq_mid_freq_hz,
                        EQ_BAND_FREQ_RANGES[1].0,
                        EQ_BAND_FREQ_RANGES[1].1,
                        EQ_BAND_FREQS[1],
                        true,
                        false,
                        28.0,
                        mid_col,
                        mid_f_txt,
                    );
                    cols[2].add_space(4.0);
                    let mid_q_txt = format!("{:.2}", self.params.eq_mid_q);
                    Self::draw_fl_knob(
                        &mut cols[2],
                        "BW",
                        s.lbl_eq_bw,
                        &mut self.params.eq_mid_q,
                        0.3,
                        6.0,
                        1.0,
                        true,
                        false,
                        26.0,
                        mid_col,
                        mid_q_txt,
                    );

                    // Band 4: High Shelf (Gain + Freq + BW)
                    let high_db_txt = format!("{:+.1}dB", self.params.eq_high_db);
                    Self::draw_fl_knob(
                        &mut cols[3],
                        "HIGH",
                        s.sld_eq_high,
                        &mut self.params.eq_high_db,
                        -12.0,
                        12.0,
                        0.0,
                        false,
                        true,
                        32.0,
                        high_col,
                        high_db_txt,
                    );
                    cols[3].add_space(4.0);
                    let high_f_txt = Self::format_freq_hz(self.params.eq_high_freq_hz);
                    Self::draw_fl_knob(
                        &mut cols[3],
                        s.lbl_eq_freq,
                        s.lbl_eq_freq,
                        &mut self.params.eq_high_freq_hz,
                        EQ_BAND_FREQ_RANGES[2].0,
                        EQ_BAND_FREQ_RANGES[2].1,
                        EQ_BAND_FREQS[2],
                        true,
                        false,
                        28.0,
                        high_col,
                        high_f_txt,
                    );
                    cols[3].add_space(4.0);
                    let high_q_txt = format!("{:.2}", self.params.eq_high_q);
                    Self::draw_fl_knob(
                        &mut cols[3],
                        "BW",
                        s.lbl_eq_bw,
                        &mut self.params.eq_high_q,
                        0.35,
                        2.5,
                        0.71,
                        true,
                        false,
                        26.0,
                        high_col,
                        high_q_txt,
                    );

                    // Band 5: High Cut (LPF)
                    let hc_txt = if self.params.eq_high_cut_hz >= 19_900.0 {
                        "OFF".to_string()
                    } else {
                        Self::format_freq_hz(self.params.eq_high_cut_hz)
                    };
                    Self::draw_fl_knob(
                        &mut cols[4],
                        "H.CUT",
                        s.sld_eq_high_cut,
                        &mut self.params.eq_high_cut_hz,
                        EQ_HIGH_CUT_RANGE.0,
                        EQ_HIGH_CUT_RANGE.1,
                        EQ_HIGH_CUT_RANGE.1,
                        true,
                        false,
                        32.0,
                        hc_col,
                        hc_txt,
                    );
                });
            }
        });
    }

    fn draw_fx_autotune_card(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        let s = lang.strings();
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.autotune_enabled, s.chk_autotune);
                if self.params.autotune_enabled {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        Self::draw_fx_collapse_btn(ui, &mut self.fx_collapsed[5]);
                        let packed = self.telemetry.autotune_note_packed;
                        let (note_lbl, note_col) = if packed != 0 {
                            let det = (packed >> 8) as i32;
                            let tgt = (packed & 0xFF) as i32;
                            (
                                format!("{} -> {}", format_midi_note(det), format_midi_note(tgt)),
                                egui::Color32::from_rgb(105, 240, 175),
                            )
                        } else {
                            ("-- -> --".to_string(), egui::Color32::from_gray(120))
                        };
                        ui.label(
                            egui::RichText::new(note_lbl)
                                .monospace()
                                .small()
                                .strong()
                                .color(note_col),
                        );
                    });
                }
            });
            if self.params.autotune_enabled && !self.fx_collapsed[5] {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    let key_idx = (self.params.autotune_key as usize) % 12;
                    egui::ComboBox::from_id_salt("autotune_key_cb")
                        .selected_text(NOTE_NAMES[key_idx])
                        .width(44.0)
                        .show_ui(ui, |ui| {
                            for (idx, &name) in NOTE_NAMES.iter().enumerate() {
                                ui.selectable_value(&mut self.params.autotune_key, idx as u8, name);
                            }
                        });
                    egui::ComboBox::from_id_salt("autotune_scale_cb")
                        .selected_text(lang.autotune_scale_label(self.params.autotune_scale))
                        .width(128.0)
                        .show_ui(ui, |ui| {
                            for sc in AutoTuneScale::ALL {
                                ui.selectable_value(
                                    &mut self.params.autotune_scale,
                                    sc,
                                    lang.autotune_scale_label(sc),
                                );
                            }
                        });
                });
                ui.add_space(6.0);
                let col = egui::Color32::from_rgb(190, 125, 255);
                ui.columns(3, |cols| {
                    let spd_txt = format!("{:.0}%", self.params.autotune_speed * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "SPEED",
                        s.sld_autotune_speed,
                        &mut self.params.autotune_speed,
                        0.0,
                        1.0,
                        0.85,
                        false,
                        false,
                        36.0,
                        col,
                        spd_txt,
                    );
                    let amt_txt = format!("{:.0}%", self.params.autotune_amount * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "AMT",
                        s.sld_autotune_amount,
                        &mut self.params.autotune_amount,
                        0.0,
                        1.0,
                        1.0,
                        false,
                        false,
                        36.0,
                        col,
                        amt_txt,
                    );
                    let mix_txt = format!("{:.0}%", self.params.autotune_mix * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[2],
                        "MIX",
                        s.sld_autotune_mix,
                        &mut self.params.autotune_mix,
                        0.0,
                        1.0,
                        1.0,
                        false,
                        false,
                        36.0,
                        egui::Color32::from_rgb(245, 130, 210),
                        mix_txt,
                    );
                });
            }
        });
    }

    fn draw_fx_voice_changer_card(&mut self, ui: &mut egui::Ui) {
        let s = self.language.strings();
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.vc_enabled, s.chk_vc);
                if self.params.vc_enabled {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        Self::draw_fx_collapse_btn(ui, &mut self.fx_collapsed[6]);
                        if !self.fx_collapsed[6] {
                            ui.checkbox(&mut self.params.vc_robot, s.chk_vc_robot);
                        }
                    });
                }
            });
            if self.params.vc_enabled && !self.fx_collapsed[6] {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui.small_button(s.vc_preset_female).clicked() {
                        self.params.vc_pitch_semi = 5.0;
                        self.params.vc_formant_semi = 3.5;
                        self.params.vc_robot = false;
                        self.params.vc_mix = 1.0;
                    }
                    if ui.small_button(s.vc_preset_cute).clicked() {
                        self.params.vc_pitch_semi = 8.0;
                        self.params.vc_formant_semi = 6.0;
                        self.params.vc_robot = false;
                        self.params.vc_mix = 1.0;
                    }
                    if ui.small_button(s.vc_preset_deep).clicked() {
                        self.params.vc_pitch_semi = -5.0;
                        self.params.vc_formant_semi = -4.0;
                        self.params.vc_robot = false;
                        self.params.vc_mix = 1.0;
                    }
                    if ui.small_button(s.vc_preset_robot).clicked() {
                        self.params.vc_pitch_semi = 0.0;
                        self.params.vc_formant_semi = -2.0;
                        self.params.vc_robot = true;
                        self.params.vc_mix = 1.0;
                    }
                });
                ui.add_space(6.0);
                let pitch_col = egui::Color32::from_rgb(255, 115, 175);
                let form_col = egui::Color32::from_rgb(95, 225, 240);
                let mix_col = egui::Color32::from_rgb(245, 130, 210);
                ui.columns(3, |cols| {
                    let p_txt = format!("{:+.1}st", self.params.vc_pitch_semi);
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "PITCH",
                        s.sld_vc_pitch,
                        &mut self.params.vc_pitch_semi,
                        -12.0,
                        12.0,
                        0.0,
                        false,
                        true,
                        36.0,
                        pitch_col,
                        p_txt,
                    );
                    let f_txt = format!("{:+.1}st", self.params.vc_formant_semi);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "FORMANT",
                        s.sld_vc_formant,
                        &mut self.params.vc_formant_semi,
                        -12.0,
                        12.0,
                        0.0,
                        false,
                        true,
                        36.0,
                        form_col,
                        f_txt,
                    );
                    let m_txt = format!("{:.0}%", self.params.vc_mix * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[2],
                        "MIX",
                        s.sld_vc_mix,
                        &mut self.params.vc_mix,
                        0.0,
                        1.0,
                        1.0,
                        false,
                        false,
                        36.0,
                        mix_col,
                        m_txt,
                    );
                });
            }
        });
    }

    fn draw_fx_comp_card(&mut self, ui: &mut egui::Ui) {
        let s = self.language.strings();
        let dark = ui.visuals().dark_mode;
        let gr_db = self.telemetry.comp_gr_db.clamp(0.0, 36.0);
        let in_db = self.telemetry.comp_in_db;

        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.comp_enabled, s.chk_comp);
                if self.params.comp_enabled {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        Self::draw_fx_collapse_btn(ui, &mut self.fx_collapsed[7]);
                        if gr_db > 0.1 {
                            ui.label(
                                egui::RichText::new(format!("GR -{gr_db:.1}dB"))
                                    .small()
                                    .monospace()
                                    .color(egui::Color32::from_rgb(255, 130, 75)),
                            );
                        }
                    });
                }
            });
            if self.params.comp_enabled && !self.fx_collapsed[7] {
                ui.add_space(4.0);

                // 1. Live Transfer Curve (Left) + Vertical GR Meter (Right)
                let avail_w = ui.available_width().max(180.0);
                let vis_h = 68.0_f32;
                let (rect, _) =
                    ui.allocate_exact_size(egui::vec2(avail_w, vis_h), egui::Sense::hover());
                let painter = ui.painter_at(rect);
                let bg = if dark {
                    egui::Color32::from_rgb(13, 16, 22)
                } else {
                    egui::Color32::from_rgb(54, 61, 72)
                };
                painter.rect_filled(rect, 4.0, bg);
                painter.rect_stroke(
                    rect,
                    4.0,
                    egui::Stroke::new(
                        1.0_f32,
                        if dark {
                            egui::Color32::from_gray(42)
                        } else {
                            egui::Color32::from_rgb(145, 154, 168)
                        },
                    ),
                    egui::StrokeKind::Inside,
                );

                let gr_area_w = 54.0_f32;
                let curve_rect = egui::Rect::from_min_max(
                    egui::pos2(rect.left() + 6.0, rect.top() + 5.0),
                    egui::pos2((rect.right() - gr_area_w - 6.0).max(rect.left() + 40.0), rect.bottom() - 5.0),
                );
                let db_min = -48.0_f32;
                let db_max = 0.0_f32;
                let db_to_x = |db: f32| {
                    let t = ((db - db_min) / (db_max - db_min)).clamp(0.0, 1.0);
                    curve_rect.left() + t * curve_rect.width()
                };
                let db_to_y = |db: f32| {
                    let t = ((db - db_min) / (db_max - db_min)).clamp(0.0, 1.0);
                    curve_rect.bottom() - t * curve_rect.height()
                };

                // Subtle 12 dB grid + 1:1 unity diagonal
                let grid_col = egui::Color32::from_rgba_unmultiplied(150, 165, 185, 30);
                for g_db in [-36.0, -24.0, -12.0] {
                    let gx = db_to_x(g_db);
                    let gy = db_to_y(g_db);
                    painter.line_segment(
                        [egui::pos2(gx, curve_rect.top()), egui::pos2(gx, curve_rect.bottom())],
                        egui::Stroke::new(0.8_f32, grid_col),
                    );
                    painter.line_segment(
                        [egui::pos2(curve_rect.left(), gy), egui::pos2(curve_rect.right(), gy)],
                        egui::Stroke::new(0.8_f32, grid_col),
                    );
                }
                painter.line_segment(
                    [curve_rect.left_bottom(), curve_rect.right_top()],
                    egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(170, 185, 205, 55)),
                );

                // Threshold vertical guide
                let th_x = db_to_x(self.params.comp_threshold_db);
                painter.line_segment(
                    [egui::pos2(th_x, curve_rect.top()), egui::pos2(th_x, curve_rect.bottom())],
                    egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(255, 195, 75, 95)),
                );

                // Static compression transfer curve (with parallel mix reflected visually)
                let steps = 48;
                let mut pts = Vec::with_capacity(steps + 1);
                let mix = self.params.comp_mix.clamp(0.0, 1.0);
                for i in 0..=steps {
                    let x_db = db_min + (i as f32 / steps as f32) * (db_max - db_min);
                    let red = crate::dsp::fx::compressor_gain_reduction_db(
                        x_db,
                        self.params.comp_threshold_db,
                        self.params.comp_ratio,
                        self.params.comp_knee_db,
                    );
                    let y_db = (x_db - red * mix).clamp(db_min, db_max);
                    pts.push(egui::pos2(db_to_x(x_db), db_to_y(y_db)));
                }
                painter.add(egui::Shape::line(
                    pts,
                    egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(255, 195, 75)),
                ));

                // Live input/output operating point dot
                if in_db > db_min + 0.5 {
                    let live_out_db = (in_db - gr_db * mix).clamp(db_min, db_max);
                    let dot_p = egui::pos2(db_to_x(in_db), db_to_y(live_out_db));
                    let dot_col = if gr_db > 0.5 {
                        egui::Color32::from_rgb(255, 120, 70)
                    } else {
                        egui::Color32::from_rgb(90, 225, 175)
                    };
                    painter.circle_filled(
                        dot_p,
                        5.0,
                        egui::Color32::from_rgba_unmultiplied(dot_col.r(), dot_col.g(), dot_col.b(), 70),
                    );
                    painter.circle_filled(dot_p, 2.8, dot_col);
                }

                // Right vertical GR bar (drops from top down, 0..-24 dB scale)
                let gr_bar_x = rect.right() - gr_area_w + 4.0;
                let gr_bar_rect = egui::Rect::from_min_max(
                    egui::pos2(gr_bar_x, rect.top() + 16.0),
                    egui::pos2(gr_bar_x + 10.0, rect.bottom() - 6.0),
                );
                painter.rect_filled(gr_bar_rect, 2.0, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 18));
                let gr_frac = (gr_db / 24.0).clamp(0.0, 1.0);
                if gr_frac > 0.005 {
                    let fill_h = gr_bar_rect.height() * gr_frac;
                    let fill_rect = egui::Rect::from_min_max(
                        gr_bar_rect.left_top(),
                        egui::pos2(gr_bar_rect.right(), gr_bar_rect.top() + fill_h),
                    );
                    painter.rect_filled(fill_rect, 2.0, egui::Color32::from_rgb(255, 115, 65));
                }
                painter.text(
                    egui::pos2(gr_bar_x, rect.top() + 4.0),
                    egui::Align2::LEFT_TOP,
                    "GR",
                    egui::FontId::monospace(9.5),
                    egui::Color32::from_gray(165),
                );
                painter.text(
                    egui::pos2(rect.right() - 4.0, rect.center().y + 4.0),
                    egui::Align2::RIGHT_CENTER,
                    format!("-{gr_db:.1}"),
                    egui::FontId::monospace(10.0),
                    if gr_db > 0.2 {
                        egui::Color32::from_rgb(255, 145, 85)
                    } else {
                        egui::Color32::from_gray(145)
                    },
                );

                ui.add_space(4.0);

                // 2. One-click vocal compressor presets + Sidechain HPF toggle
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button(s.comp_preset_talk).clicked() {
                        self.params.comp_threshold_db = -20.0;
                        self.params.comp_ratio = 2.8;
                        self.params.comp_makeup_db = 2.5;
                        self.params.comp_attack_ms = 12.0;
                        self.params.comp_release_ms = 120.0;
                        self.params.comp_knee_db = 8.0;
                        self.params.comp_mix = 1.0;
                        self.params.comp_sc_hpf = true;
                    }
                    if ui.small_button(s.comp_preset_radio).clicked() {
                        self.params.comp_threshold_db = -24.0;
                        self.params.comp_ratio = 4.5;
                        self.params.comp_makeup_db = 5.5;
                        self.params.comp_attack_ms = 6.0;
                        self.params.comp_release_ms = 90.0;
                        self.params.comp_knee_db = 6.0;
                        self.params.comp_mix = 1.0;
                        self.params.comp_sc_hpf = true;
                    }
                    if ui.small_button(s.comp_preset_limit).clicked() {
                        self.params.comp_threshold_db = -10.0;
                        self.params.comp_ratio = 20.0;
                        self.params.comp_makeup_db = 1.5;
                        self.params.comp_attack_ms = 0.8;
                        self.params.comp_release_ms = 65.0;
                        self.params.comp_knee_db = 1.5;
                        self.params.comp_mix = 1.0;
                        self.params.comp_sc_hpf = false;
                    }
                    if ui.small_button(s.comp_preset_parallel).clicked() {
                        self.params.comp_threshold_db = -30.0;
                        self.params.comp_ratio = 8.0;
                        self.params.comp_makeup_db = 9.0;
                        self.params.comp_attack_ms = 3.0;
                        self.params.comp_release_ms = 80.0;
                        self.params.comp_knee_db = 4.0;
                        self.params.comp_mix = 0.45;
                        self.params.comp_sc_hpf = true;
                    }
                });
                ui.checkbox(&mut self.params.comp_sc_hpf, s.chk_comp_sc_hpf);

                ui.add_space(4.0);
                let comp_col = egui::Color32::from_rgb(255, 195, 75);
                let time_col = egui::Color32::from_rgb(105, 210, 240);
                let mix_col = egui::Color32::from_rgb(130, 225, 155);

                // Row 1: THRESH | RATIO | GAIN
                ui.columns(3, |cols| {
                    let th_txt = format!("{:.1}dB", self.params.comp_threshold_db);
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "THRESH",
                        s.sld_comp_thresh,
                        &mut self.params.comp_threshold_db,
                        -48.0,
                        0.0,
                        -18.0,
                        false,
                        false,
                        36.0,
                        comp_col,
                        th_txt,
                    );
                    let rat_txt = if self.params.comp_ratio >= 19.5 {
                        "∞:1".to_string()
                    } else {
                        format!("{:.1}:1", self.params.comp_ratio)
                    };
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "RATIO",
                        s.sld_comp_ratio,
                        &mut self.params.comp_ratio,
                        1.0,
                        20.0,
                        3.0,
                        true,
                        false,
                        36.0,
                        comp_col,
                        rat_txt,
                    );
                    let mk_txt = format!("+{:.1}dB", self.params.comp_makeup_db);
                    Self::draw_fl_knob(
                        &mut cols[2],
                        "GAIN",
                        s.sld_comp_makeup,
                        &mut self.params.comp_makeup_db,
                        0.0,
                        24.0,
                        0.0,
                        false,
                        false,
                        36.0,
                        comp_col,
                        mk_txt,
                    );
                });

                ui.add_space(4.0);
                // Row 2: ATK | REL | KNEE | MIX
                ui.columns(4, |cols| {
                    let atk_txt = format!("{:.1}ms", self.params.comp_attack_ms);
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "ATK",
                        s.sld_comp_attack,
                        &mut self.params.comp_attack_ms,
                        0.5,
                        80.0,
                        8.0,
                        true,
                        false,
                        32.0,
                        time_col,
                        atk_txt,
                    );
                    let rel_txt = format!("{:.0}ms", self.params.comp_release_ms);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "REL",
                        s.sld_comp_release,
                        &mut self.params.comp_release_ms,
                        20.0,
                        600.0,
                        100.0,
                        true,
                        false,
                        32.0,
                        time_col,
                        rel_txt,
                    );
                    let kn_txt = format!("{:.1}dB", self.params.comp_knee_db);
                    Self::draw_fl_knob(
                        &mut cols[2],
                        "KNEE",
                        s.sld_comp_knee,
                        &mut self.params.comp_knee_db,
                        0.0,
                        18.0,
                        6.0,
                        false,
                        false,
                        32.0,
                        comp_col,
                        kn_txt,
                    );
                    let mx_txt = format!("{:.0}%", self.params.comp_mix * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[3],
                        "MIX",
                        s.sld_comp_mix,
                        &mut self.params.comp_mix,
                        0.0,
                        1.0,
                        1.0,
                        false,
                        false,
                        32.0,
                        mix_col,
                        mx_txt,
                    );
                });
            }
        });
    }

    fn draw_fx_reverb_card(&mut self, ui: &mut egui::Ui) {
        let s = self.language.strings();
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.reverb_enabled, s.chk_reverb);
                if self.params.reverb_enabled {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        Self::draw_fx_collapse_btn(ui, &mut self.fx_collapsed[10]);
                    });
                }
            });
            if self.params.reverb_enabled && !self.fx_collapsed[10] {
                self.draw_reverb_view(ui);
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui.small_button(s.rev_preset_room).clicked() {
                        self.params.reverb_pre_delay_ms = 14.0;
                        self.params.reverb_decay_sec = 1.2;
                        self.params.reverb_room_size = 0.45;
                        self.params.reverb_damping = 0.55;
                        self.params.reverb_low_cut_hz = 200.0;
                        self.params.reverb_high_cut_hz = 7500.0;
                        self.params.reverb_stereo_sep = 1.1;
                        self.params.reverb_wet = 0.22;
                    }
                    if ui.small_button(s.rev_preset_plate).clicked() {
                        self.params.reverb_pre_delay_ms = 24.0;
                        self.params.reverb_decay_sec = 2.0;
                        self.params.reverb_room_size = 0.65;
                        self.params.reverb_damping = 0.30;
                        self.params.reverb_low_cut_hz = 260.0;
                        self.params.reverb_high_cut_hz = 11000.0;
                        self.params.reverb_stereo_sep = 1.4;
                        self.params.reverb_wet = 0.28;
                    }
                    if ui.small_button(s.rev_preset_hall).clicked() {
                        self.params.reverb_pre_delay_ms = 42.0;
                        self.params.reverb_decay_sec = 4.8;
                        self.params.reverb_room_size = 0.95;
                        self.params.reverb_damping = 0.42;
                        self.params.reverb_low_cut_hz = 150.0;
                        self.params.reverb_high_cut_hz = 6500.0;
                        self.params.reverb_stereo_sep = 1.6;
                        self.params.reverb_wet = 0.38;
                    }
                });
                ui.add_space(6.0);
                let tone_col = egui::Color32::from_rgb(120, 185, 255);
                let space_col = egui::Color32::from_rgb(70, 220, 235);
                let wet_col = egui::Color32::from_rgb(245, 130, 210);
                // Row 1: L.CUT | H.CUT | PDEL | SIZE (Fruity Reeverb 2 layout)
                ui.columns(4, |cols| {
                    let lc_txt = Self::format_freq_hz(self.params.reverb_low_cut_hz);
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "L.CUT",
                        s.sld_reverb_lowcut,
                        &mut self.params.reverb_low_cut_hz,
                        20.0,
                        1000.0,
                        180.0,
                        true,
                        false,
                        35.0,
                        tone_col,
                        lc_txt,
                    );
                    let hc_txt = Self::format_freq_hz(self.params.reverb_high_cut_hz);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "H.CUT",
                        s.sld_reverb_highcut,
                        &mut self.params.reverb_high_cut_hz,
                        1500.0,
                        18000.0,
                        8000.0,
                        true,
                        false,
                        35.0,
                        tone_col,
                        hc_txt,
                    );
                    let pd_txt = format!("{:.0}ms", self.params.reverb_pre_delay_ms);
                    Self::draw_fl_knob(
                        &mut cols[2],
                        "PDEL",
                        s.sld_reverb_predelay,
                        &mut self.params.reverb_pre_delay_ms,
                        0.0,
                        120.0,
                        18.0,
                        false,
                        false,
                        35.0,
                        space_col,
                        pd_txt,
                    );
                    let sz_txt = format!("{:.0}%", self.params.reverb_room_size * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[3],
                        "SIZE",
                        s.sld_reverb_size,
                        &mut self.params.reverb_room_size,
                        0.2,
                        1.0,
                        0.60,
                        false,
                        false,
                        35.0,
                        space_col,
                        sz_txt,
                    );
                });
                ui.add_space(6.0);
                // Row 2: DEC | DAMP | SEP | WET
                ui.columns(4, |cols| {
                    let dec_txt = format!("{:.1}s", self.params.reverb_decay_sec);
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "DEC",
                        s.sld_reverb_decay,
                        &mut self.params.reverb_decay_sec,
                        0.2,
                        8.0,
                        1.8,
                        false,
                        false,
                        35.0,
                        space_col,
                        dec_txt,
                    );
                    let damp_txt = format!("{:.0}%", self.params.reverb_damping * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "DAMP",
                        s.sld_reverb_damp,
                        &mut self.params.reverb_damping,
                        0.0,
                        1.0,
                        0.45,
                        false,
                        false,
                        35.0,
                        tone_col,
                        damp_txt,
                    );
                    let sep_txt = format!("{:.0}%", (self.params.reverb_stereo_sep - 1.0) * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[2],
                        "SEP",
                        s.sld_reverb_sep,
                        &mut self.params.reverb_stereo_sep,
                        0.0,
                        2.0,
                        1.0,
                        false,
                        true,
                        35.0,
                        wet_col,
                        sep_txt,
                    );
                    let wet_txt = format!("{:.0}%", self.params.reverb_wet * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[3],
                        "WET",
                        s.sld_reverb_wet,
                        &mut self.params.reverb_wet,
                        0.0,
                        1.0,
                        0.25,
                        false,
                        false,
                        35.0,
                        wet_col,
                        wet_txt,
                    );
                });
            }
        });
    }

    fn draw_fx_dehiss_card(&mut self, ui: &mut egui::Ui) {
        let s = self.language.strings();
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.dehiss_enabled, s.chk_dehiss);
                if self.params.dehiss_enabled {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        Self::draw_fx_collapse_btn(ui, &mut self.fx_collapsed[2]);
                    });
                }
            });
            if self.params.dehiss_enabled && !self.fx_collapsed[2] {
                ui.add_space(4.0);
                let col = egui::Color32::from_rgb(90, 215, 195);
                ui.columns(3, |cols| {
                    let th_txt = format!("{:.0}dB", self.params.dehiss_threshold_db);
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "THRESH",
                        s.sld_dehiss_thresh,
                        &mut self.params.dehiss_threshold_db,
                        -70.0,
                        -20.0,
                        -48.0,
                        false,
                        false,
                        36.0,
                        col,
                        th_txt,
                    );
                    let red_txt = format!("-{:.0}dB", self.params.dehiss_reduce_db);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "REDUCE",
                        s.sld_dehiss_reduce,
                        &mut self.params.dehiss_reduce_db,
                        0.0,
                        24.0,
                        12.0,
                        false,
                        false,
                        36.0,
                        col,
                        red_txt,
                    );
                    let f_txt = Self::format_freq_hz(self.params.dehiss_freq_hz);
                    Self::draw_fl_knob(
                        &mut cols[2],
                        "FREQ",
                        s.sld_dehiss_freq,
                        &mut self.params.dehiss_freq_hz,
                        2000.0,
                        8000.0,
                        3800.0,
                        true,
                        false,
                        36.0,
                        col,
                        f_txt,
                    );
                });
            }
        });
    }

    fn draw_fx_deesser_card(&mut self, ui: &mut egui::Ui) {
        let s = self.language.strings();
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.deesser_enabled, s.chk_deesser);
                if self.params.deesser_enabled {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        Self::draw_fx_collapse_btn(ui, &mut self.fx_collapsed[4]);
                    });
                }
            });
            if self.params.deesser_enabled && !self.fx_collapsed[4] {
                ui.add_space(4.0);
                let col = egui::Color32::from_rgb(245, 115, 130);
                ui.columns(3, |cols| {
                    let f_txt = Self::format_freq_hz(self.params.deesser_freq_hz);
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "FREQ",
                        s.sld_deesser_freq,
                        &mut self.params.deesser_freq_hz,
                        4000.0,
                        10000.0,
                        6500.0,
                        true,
                        false,
                        36.0,
                        col,
                        f_txt,
                    );
                    let th_txt = format!("{:.0}dB", self.params.deesser_threshold_db);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "THRESH",
                        s.sld_deesser_thresh,
                        &mut self.params.deesser_threshold_db,
                        -50.0,
                        -6.0,
                        -26.0,
                        false,
                        false,
                        36.0,
                        col,
                        th_txt,
                    );
                    let rng_txt = format!("-{:.1}dB", self.params.deesser_range_db);
                    Self::draw_fl_knob(
                        &mut cols[2],
                        "RANGE",
                        s.sld_deesser_range,
                        &mut self.params.deesser_range_db,
                        0.0,
                        15.0,
                        8.0,
                        false,
                        false,
                        36.0,
                        col,
                        rng_txt,
                    );
                });
            }
        });
    }

    fn draw_fx_exciter_card(&mut self, ui: &mut egui::Ui) {
        let s = self.language.strings();
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.exciter_enabled, s.chk_exciter);
                if self.params.exciter_enabled {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        Self::draw_fx_collapse_btn(ui, &mut self.fx_collapsed[8]);
                    });
                }
            });
            if self.params.exciter_enabled && !self.fx_collapsed[8] {
                ui.add_space(4.0);
                ui.columns(2, |cols| {
                    let warm_txt = format!("{:.0}%", self.params.exciter_warmth * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "WARM",
                        s.sld_exciter_warmth,
                        &mut self.params.exciter_warmth,
                        0.0,
                        1.0,
                        0.30,
                        false,
                        false,
                        38.0,
                        egui::Color32::from_rgb(255, 145, 70),
                        warm_txt,
                    );
                    let air_txt = format!("{:.0}%", self.params.exciter_air * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "AIR",
                        s.sld_exciter_air,
                        &mut self.params.exciter_air,
                        0.0,
                        1.0,
                        0.35,
                        false,
                        false,
                        38.0,
                        egui::Color32::from_rgb(130, 225, 255),
                        air_txt,
                    );
                });
            }
        });
    }

    fn draw_fx_echo_card(&mut self, ui: &mut egui::Ui) {
        let s = self.language.strings();
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.echo_enabled, s.chk_echo);
                if self.params.echo_enabled {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        Self::draw_fx_collapse_btn(ui, &mut self.fx_collapsed[9]);
                        if !self.fx_collapsed[9] {
                            ui.checkbox(&mut self.params.echo_ping_pong, s.chk_echo_pingpong);
                        }
                    });
                }
            });
            if self.params.echo_enabled && !self.fx_collapsed[9] {
                ui.add_space(4.0);
                let time_col = egui::Color32::from_rgb(175, 145, 255);
                let wet_col = egui::Color32::from_rgb(245, 130, 210);
                ui.columns(4, |cols| {
                    let t_txt = format!("{:.0}ms", self.params.echo_time_ms);
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "TIME",
                        s.sld_echo_time,
                        &mut self.params.echo_time_ms,
                        40.0,
                        800.0,
                        240.0,
                        false,
                        false,
                        35.0,
                        time_col,
                        t_txt,
                    );
                    let fb_txt = format!("{:.0}%", self.params.echo_feedback * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "FB",
                        s.sld_echo_fb,
                        &mut self.params.echo_feedback,
                        0.0,
                        0.82,
                        0.35,
                        false,
                        false,
                        35.0,
                        time_col,
                        fb_txt,
                    );
                    let tone_txt = Self::format_freq_hz(self.params.echo_tone_hz);
                    Self::draw_fl_knob(
                        &mut cols[2],
                        "TONE",
                        s.sld_echo_tone,
                        &mut self.params.echo_tone_hz,
                        1200.0,
                        14000.0,
                        4500.0,
                        true,
                        false,
                        35.0,
                        egui::Color32::from_rgb(120, 185, 255),
                        tone_txt,
                    );
                    let wet_txt = format!("{:.0}%", self.params.echo_wet * 100.0);
                    Self::draw_fl_knob(
                        &mut cols[3],
                        "WET",
                        s.sld_echo_wet,
                        &mut self.params.echo_wet,
                        0.0,
                        0.85,
                        0.22,
                        false,
                        false,
                        35.0,
                        wet_col,
                        wet_txt,
                    );
                });
            }
        });
    }

    /// Render the Output FX Chain; automatically splits into 2 or 3 columns when wide enough.
    fn draw_fx_rack(&mut self, ui: &mut egui::Ui) {
        let s = self.language.strings();
        ui.heading(s.sec_fx_chain);
        ui.add_space(4.0);
        let avail_w = ui.available_width();
        if avail_w >= 860.0 {
            ui.columns(3, |cols| {
                // Column 1: Denoise, Cleanup & EQ
                self.draw_fx_denoise_card(&mut cols[0]);
                cols[0].add_space(6.0);
                self.draw_fx_gate_card(&mut cols[0]);
                cols[0].add_space(6.0);
                self.draw_fx_dehiss_card(&mut cols[0]);
                cols[0].add_space(6.0);
                self.draw_fx_eq_card(&mut cols[0]);

                // Column 2: Pitch, Voice Changer, Dynamics & Color
                self.draw_fx_deesser_card(&mut cols[1]);
                cols[1].add_space(6.0);
                self.draw_fx_autotune_card(&mut cols[1]);
                cols[1].add_space(6.0);
                self.draw_fx_voice_changer_card(&mut cols[1]);
                cols[1].add_space(6.0);
                self.draw_fx_comp_card(&mut cols[1]);
                cols[1].add_space(6.0);
                self.draw_fx_exciter_card(&mut cols[1]);

                // Column 3: Time, Space & Final Brickwall Limiter
                self.draw_fx_echo_card(&mut cols[2]);
                cols[2].add_space(6.0);
                self.draw_fx_reverb_card(&mut cols[2]);
                cols[2].add_space(6.0);
                self.draw_fx_limiter_card(&mut cols[2]);
            });
        } else if avail_w >= 560.0 {
            ui.columns(2, |cols| {
                // Column 1: Cleanup & Tone (Denoiser -> Gate -> De-Hiss -> 3-Band EQ -> De-Esser)
                self.draw_fx_denoise_card(&mut cols[0]);
                cols[0].add_space(6.0);
                self.draw_fx_gate_card(&mut cols[0]);
                cols[0].add_space(6.0);
                self.draw_fx_dehiss_card(&mut cols[0]);
                cols[0].add_space(6.0);
                self.draw_fx_eq_card(&mut cols[0]);
                cols[0].add_space(6.0);
                self.draw_fx_deesser_card(&mut cols[0]);

                // Column 2: Pitch, Dynamics, Color, Space & Limiter
                self.draw_fx_autotune_card(&mut cols[1]);
                cols[1].add_space(6.0);
                self.draw_fx_voice_changer_card(&mut cols[1]);
                cols[1].add_space(6.0);
                self.draw_fx_comp_card(&mut cols[1]);
                cols[1].add_space(6.0);
                self.draw_fx_exciter_card(&mut cols[1]);
                cols[1].add_space(6.0);
                self.draw_fx_echo_card(&mut cols[1]);
                cols[1].add_space(6.0);
                self.draw_fx_reverb_card(&mut cols[1]);
                cols[1].add_space(6.0);
                self.draw_fx_limiter_card(&mut cols[1]);
            });
        } else {
            self.draw_fx_denoise_card(ui);
            ui.add_space(6.0);
            self.draw_fx_gate_card(ui);
            ui.add_space(6.0);
            self.draw_fx_dehiss_card(ui);
            ui.add_space(6.0);
            self.draw_fx_eq_card(ui);
            ui.add_space(6.0);
            self.draw_fx_deesser_card(ui);
            ui.add_space(6.0);
            self.draw_fx_autotune_card(ui);
            ui.add_space(6.0);
            self.draw_fx_voice_changer_card(ui);
            ui.add_space(6.0);
            self.draw_fx_comp_card(ui);
            ui.add_space(6.0);
            self.draw_fx_exciter_card(ui);
            ui.add_space(6.0);
            self.draw_fx_echo_card(ui);
            ui.add_space(6.0);
            self.draw_fx_reverb_card(ui);
            ui.add_space(6.0);
            self.draw_fx_limiter_card(ui);
        }
    }

    fn draw_fx_limiter_card(&mut self, ui: &mut egui::Ui) {
        let s = self.language.strings();
        let dark = ui.visuals().dark_mode;
        let gr_db = self.telemetry.limiter_gr_db.clamp(0.0, 36.0);

        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.limiter_enabled, s.chk_limiter);
                if self.params.limiter_enabled {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        Self::draw_fx_collapse_btn(ui, &mut self.fx_collapsed[11]);
                        if gr_db > 0.05 {
                            ui.label(
                                egui::RichText::new(format!("-{gr_db:.1}dB"))
                                    .small()
                                    .monospace()
                                    .color(egui::Color32::from_rgb(255, 95, 95)),
                            );
                        }
                    });
                }
            });
            if self.params.limiter_enabled && !self.fx_collapsed[11] {
                ui.add_space(4.0);

                // Compact live Brickwall Gain Reduction bar (right-to-left red meter, 0..-18 dB)
                let bar_w = ui.available_width().max(120.0);
                let (rect, _) =
                    ui.allocate_exact_size(egui::vec2(bar_w, 12.0), egui::Sense::hover());
                let painter = ui.painter_at(rect);
                painter.rect_filled(
                    rect,
                    3.0,
                    if dark {
                        egui::Color32::from_rgb(16, 19, 25)
                    } else {
                        egui::Color32::from_rgb(54, 61, 72)
                    },
                );
                let frac = (gr_db / 18.0).clamp(0.0, 1.0);
                if frac > 0.005 {
                    let fill_w = rect.width() * frac;
                    let fill_rect = egui::Rect::from_min_max(
                        egui::pos2(rect.right() - fill_w, rect.top()),
                        rect.right_bottom(),
                    );
                    painter.rect_filled(fill_rect, 3.0, egui::Color32::from_rgb(245, 78, 88));
                }
                painter.text(
                    egui::pos2(rect.left() + 5.0, rect.center().y),
                    egui::Align2::LEFT_CENTER,
                    "LIMIT GR",
                    egui::FontId::monospace(8.5),
                    egui::Color32::from_rgba_unmultiplied(210, 220, 235, 165),
                );
                painter.text(
                    egui::pos2(rect.right() - 5.0, rect.center().y),
                    egui::Align2::RIGHT_CENTER,
                    format!("-{gr_db:.1} dB"),
                    egui::FontId::monospace(8.5),
                    if gr_db > 0.1 {
                        egui::Color32::WHITE
                    } else {
                        egui::Color32::from_gray(165)
                    },
                );

                ui.add_space(5.0);
                let lim_col = egui::Color32::from_rgb(248, 96, 106);
                let rel_col = egui::Color32::from_rgb(115, 205, 240);
                ui.columns(3, |cols| {
                    let ceil_txt = format!("{:.1}dB", self.params.limiter_ceiling_db);
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "CEIL",
                        s.sld_limiter_ceiling,
                        &mut self.params.limiter_ceiling_db,
                        -12.0,
                        -0.1,
                        -1.0,
                        false,
                        false,
                        36.0,
                        lim_col,
                        ceil_txt,
                    );
                    let drv_txt = format!("+{:.1}dB", self.params.limiter_drive_db);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "DRIVE",
                        s.sld_limiter_drive,
                        &mut self.params.limiter_drive_db,
                        0.0,
                        18.0,
                        0.0,
                        false,
                        false,
                        36.0,
                        egui::Color32::from_rgb(255, 175, 75),
                        drv_txt,
                    );
                    let rel_txt = format!("{:.0}ms", self.params.limiter_release_ms);
                    Self::draw_fl_knob(
                        &mut cols[2],
                        "REL",
                        s.sld_limiter_release,
                        &mut self.params.limiter_release_ms,
                        20.0,
                        300.0,
                        80.0,
                        true,
                        false,
                        36.0,
                        rel_col,
                        rel_txt,
                    );
                });
            }
        });
    }

    fn draw_controls(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            self.draw_core_controls(ui);
            ui.separator();
            self.draw_fx_rack(ui);
        });
    }

    /// Combined FL Studio-style damped level meter + interactive horizontal mixer fader handle.
    /// Drag left/right on the bar to adjust channel trim in dB; double-click to reset to 0.0 dB.
    fn draw_meter_fader(
        ui: &mut egui::Ui,
        label: &str,
        meter: MeterBallistics,
        color: egui::Color32,
        gain_db: &mut f32,
        min_db: f32,
        max_db: f32,
    ) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(label).monospace().size(12.0));
            let db_reserve = 64.0;
            let bar_w = (ui.available_width() - db_reserve).max(60.0);
            let (rect, response) =
                ui.allocate_exact_size(egui::vec2(bar_w, 15.0), egui::Sense::click_and_drag());

            let span = (max_db - min_db).max(1.0);
            if response.double_clicked() {
                *gain_db = 0.0;
            } else if response.dragged() || response.clicked() {
                if let Some(pos) = response.interact_pointer_pos() {
                    let t = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                    let raw = min_db + t * span;
                    // Gentle snap to 0.0 dB within +/-0.35 dB
                    let snapped = if raw.abs() < 0.35 {
                        0.0
                    } else {
                        (raw * 10.0).round() * 0.1
                    };
                    *gain_db = snapped.clamp(min_db, max_db);
                }
            }

            if response.dragged() || response.hovered() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }

            let dark = ui.visuals().dark_mode;
            let painter = ui.painter();
            let track_rect = rect.shrink2(egui::vec2(0.0, 2.0));
            painter.rect_filled(
                track_rect,
                3.0,
                if dark {
                    egui::Color32::from_gray(32)
                } else {
                    egui::Color32::from_rgb(218, 224, 234)
                },
            );

            // 1. Live damped level bar
            let visual = meter.level.clamp(0.0, 1.0).sqrt();
            let fill_w = track_rect.width() * visual;
            if fill_w > 0.5 {
                let fill_rect = egui::Rect::from_min_size(
                    track_rect.min,
                    egui::vec2(fill_w, track_rect.height()),
                );
                painter.rect_filled(fill_rect, 3.0, color);
            }

            // 2. Subtle 0 dB unity reference tick on track
            let zero_t = ((0.0 - min_db) / span).clamp(0.0, 1.0);
            let zero_x = track_rect.left() + track_rect.width() * zero_t;
            painter.line_segment(
                [
                    egui::pos2(zero_x, track_rect.top()),
                    egui::pos2(zero_x, track_rect.bottom()),
                ],
                egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 65)),
            );

            // 3. FL Studio-style peak-hold tick
            let peak_vis = meter.peak_hold.clamp(0.0, 1.0).sqrt();
            if peak_vis > 0.015 {
                let tick_x =
                    (track_rect.min.x + track_rect.width() * peak_vis).min(track_rect.max.x - 2.0);
                let tick_rect = egui::Rect::from_min_size(
                    egui::pos2(tick_x, track_rect.min.y),
                    egui::vec2(2.0, track_rect.height()),
                );
                let tick_color = if meter.peak_hold > 0.88 {
                    egui::Color32::from_rgb(255, 95, 85)
                } else {
                    egui::Color32::from_rgb(245, 248, 255)
                };
                painter.rect_filled(tick_rect, 1.0, tick_color);
            }

            // 4. Tactile studio mixer fader handle overlaid on the bar
            let fader_t = ((*gain_db - min_db) / span).clamp(0.0, 1.0);
            let fader_x = rect.left() + 3.0 + (rect.width() - 6.0) * fader_t;
            let active = response.dragged() || response.hovered();
            let handle_w = if active { 7.0 } else { 5.5 };
            let handle_rect = egui::Rect::from_center_size(
                egui::pos2(fader_x, rect.center().y),
                egui::vec2(handle_w, rect.height()),
            );
            let handle_fill = if active {
                egui::Color32::from_rgb(255, 212, 92)
            } else if gain_db.abs() > 0.05 {
                egui::Color32::from_rgb(235, 240, 248)
            } else {
                egui::Color32::from_rgb(190, 196, 208)
            };
            painter.rect_filled(handle_rect, 2.0, handle_fill);
            painter.rect_stroke(
                handle_rect,
                2.0,
                egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(20, 22, 28)),
                egui::StrokeKind::Outside,
            );
            // Center notch line on the fader cap
            painter.line_segment(
                [
                    egui::pos2(fader_x, handle_rect.top() + 2.5),
                    egui::pos2(fader_x, handle_rect.bottom() - 2.5),
                ],
                egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(30, 34, 42)),
            );

            // Show live trim dB while hovering/dragging, otherwise show peak dBFS readout
            let readout = if active {
                format!("{:+5.1} dB", *gain_db)
            } else {
                Self::linear_to_dbfs_str(meter.peak_hold.max(meter.level))
            };
            let readout_color = if active {
                if dark {
                    egui::Color32::from_rgb(255, 212, 92)
                } else {
                    egui::Color32::from_rgb(190, 105, 10)
                }
            } else if dark {
                egui::Color32::from_gray(180)
            } else {
                egui::Color32::from_gray(55)
            };
            ui.label(
                egui::RichText::new(readout)
                    .monospace()
                    .size(11.0)
                    .color(readout_color),
            );
        });
    }
    /// VS Code-style flat, borderless top-bar menu button with subtle rounded hover/active highlight.
    fn vscode_menu_btn(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
        let dark = ui.visuals().dark_mode;
        let text_col = if active {
            if dark {
                egui::Color32::from_rgb(135, 225, 255)
            } else {
                egui::Color32::from_rgb(14, 105, 185)
            }
        } else if dark {
            egui::Color32::from_gray(215)
        } else {
            egui::Color32::from_gray(38)
        };
        let fill = if active {
            if dark {
                egui::Color32::from_rgba_unmultiplied(70, 170, 230, 38)
            } else {
                egui::Color32::from_rgba_unmultiplied(25, 130, 220, 36)
            }
        } else {
            egui::Color32::TRANSPARENT
        };
        ui.add(
            egui::Button::new(egui::RichText::new(label).size(12.5).color(text_col))
                .fill(fill)
                .stroke(egui::Stroke::NONE)
                .corner_radius(4.0),
        )
    }

    fn hide_to_tray(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if !self.tray.is_available() {
            return;
        }
        self.hidden_in_tray = true;
        if let Some(render_state) = frame.wgpu_render_state() {
            Viewport3DResources::release_offscreen(render_state);
        }
        crate::tray::win32_hide_window();
        ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
        crate::tray::win32_trim_working_set();
    }

    fn show_from_tray(&mut self, ctx: &egui::Context) {
        self.hidden_in_tray = false;
        crate::tray::win32_show_window();
        ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
        ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        ctx.request_repaint();
    }
}

impl eframe::App for AmbisonicApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        // Handle pending system tray actions
        if self.tray.signals.take_toggle_mute() {
            self.params.muted = !self.params.muted;
        }
        if self.tray.signals.take_force_show() {
            self.show_from_tray(ctx);
        } else if self.tray.signals.take_toggle_show() {
            if self.hidden_in_tray {
                self.show_from_tray(ctx);
            } else {
                self.hide_to_tray(ctx, frame);
            }
        }

        // Intercept window Close (X) -> minimize to system tray unless Quit was requested from tray
        if ctx.input(|i| i.viewport().close_requested())
            && self.tray.is_available()
            && !self.tray.signals.is_quit_requested()
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.hide_to_tray(ctx, frame);
        }

        let now = Instant::now();
        let dt = now.duration_since(self.last_frame_time).as_secs_f32().clamp(0.001, 0.1);
        self.last_frame_time = now;

        // Sync OSC UDP listener & apply any incoming remote control messages as non-destructive offsets!
        self.osc.sync(self.osc_enabled, self.osc_port, Some(ctx.clone()));
        if self.osc_enabled {
            for msg in self.osc.poll_messages() {
                let mut matched = self.apply_osc_message(&msg);
                if self.apply_custom_osc_mappings(&msg) {
                    matched = true;
                }
                self.osc.record_debug(&msg, matched);
            }
            self.effective_params = self.osc_offsets.apply_to(&self.params);
        } else {
            self.osc_offsets.reset();
            self.effective_params = self.params.clone();
        }

        // Publish latest effective DSP parameters (Base + OSC Offset) atomically for the real-time audio thread.
        self.shared_params.store(&self.effective_params);
        // Keep live per-app Process Loopback capture in sync with UI toggle & selected window.
        self.audio
            .sync_app_capture(self.effective_params.app_capture_enabled);
        // Keep Local Music Deck MUL resampling ratio in sync & handle auto-advance.
        let deck_mul = if self.effective_params.deck_pitch_mode == DeckPitchMode::ResampleMul {
            2.0_f32.powf(self.effective_params.deck_pitch_semi.clamp(-12.0, 12.0) / 12.0)
        } else {
            1.0
        };
        self.audio.deck.set_mul_ratio(deck_mul);
        self.audio
            .deck
            .set_loop(self.deck_play_mode == DeckPlayMode::RepeatOne && self.deck_queued_next.is_none());
        self.deck_ensure_shuffle_next();
        if self.audio.deck.take_track_ended() {
            self.deck_advance_on_end();
        }
        // Spacebar shortcut for Local Music Deck Play/Pause (ignored while typing in search/text fields)
        if self.show_deck
            && !self.hidden_in_tray
            && !ctx.wants_keyboard_input()
            && ctx.input(|i| i.key_pressed(egui::Key::Space))
        {
            if self.audio.deck.current_path().is_none() {
                if let Some(first) = self.deck_tracks.first() {
                    let p = first.path.clone();
                    self.audio.deck.load_and_play(p);
                }
            } else {
                self.audio.deck.toggle_play_pause();
            }
        }

        // When hidden in tray, skip all UI/3D work and only poll audio stream health slowly.
        if self.hidden_in_tray {
            if self.audio.is_running {
                self.audio.poll_health(
                    Arc::clone(&self.shared_params),
                    Arc::clone(&self.shared_telemetry),
                );
                ctx.request_repaint_after(Duration::from_millis(500));
            }
            return;
        }

        let raw_in: [f32; 4];
        let raw_out: [f32; 2];
        let raw_spectrum: [f32; SPECTRUM_BANDS];
        let raw_mic_spectrum: [f32; SPECTRUM_BANDS];

        let deck_animating = self.show_deck && self.audio.deck.is_playing();
        let repaint_interval = if self.show_3d {
            Duration::from_millis(12)
        } else if deck_animating {
            // Smooth ~60 Hz scrolling for VirtualDJ RGB waveform
            Duration::from_millis(16)
        } else {
            // Low-power meter-only refresh (~30 Hz) when 3D view is disabled
            Duration::from_millis(33)
        };

        if self.audio.is_running {
            self.audio.poll_health(
                Arc::clone(&self.shared_params),
                Arc::clone(&self.shared_telemetry),
            );
            let live = self.shared_telemetry.load();
            raw_in = live.input_peaks;
            raw_out = live.output_peaks;
            raw_spectrum = self.shared_telemetry.load_spectrum();
            raw_mic_spectrum = self.shared_telemetry.load_mic_spectrum();

            // Frame-rate-independent damped DOA compass needle (~140 ms direction, ~260 ms decay)
            let dir_alpha = 1.0 - (-dt / 0.14).exp();
            if live.doa_strength > 0.05 {
                let blended = self.telemetry.doa_dir.lerp(live.doa_dir, dir_alpha);
                if blended.length_squared() > 1e-6 {
                    self.telemetry.doa_dir = blended.normalize();
                }
            }
            let str_tau = if live.doa_strength > self.telemetry.doa_strength {
                0.08
            } else {
                0.28
            };
            let str_alpha = 1.0 - (-dt / str_tau).exp();
            self.telemetry.doa_strength +=
                (live.doa_strength - self.telemetry.doa_strength) * str_alpha;

            // Windowed average over 500 ms so the buffer readout stays steady and readable
            self.buf_frames_sum += live.buffer_frames as u64;
            self.buf_frames_samples += 1;
            if self.telemetry.buffer_frames == 0 && live.buffer_frames > 0 {
                self.telemetry.buffer_frames = live.buffer_frames;
                self.last_buf_sample_time = now;
            } else if now.duration_since(self.last_buf_sample_time) >= Duration::from_millis(500) {
                self.telemetry.buffer_frames =
                    (self.buf_frames_sum / self.buf_frames_samples.max(1) as u64) as u32;
                self.buf_frames_sum = 0;
                self.buf_frames_samples = 0;
                self.last_buf_sample_time = now;
            }
            self.telemetry.underruns = live.underruns;
            self.telemetry.overruns = live.overruns;
            self.telemetry.denoise_status = live.denoise_status;
            self.telemetry.autotune_note_packed = live.autotune_note_packed;
            ctx.request_repaint_after(repaint_interval);
        } else {
            raw_in = [0.0; 4];
            raw_out = [0.0; 2];
            raw_spectrum = [0.0; SPECTRUM_BANDS];
            raw_mic_spectrum = [0.0; SPECTRUM_BANDS];
            self.telemetry.buffer_frames = 0;
            self.telemetry.denoise_status = 0;
            self.telemetry.autotune_note_packed = 0;
            self.buf_frames_sum = 0;
            self.buf_frames_samples = 0;

            if self.show_3d && !self.params.mono_spatial_enabled {
                // Gentle 3D orbital DOA idle animation while audio engine is stopped
                let t = self.start_time.elapsed().as_secs_f32();
                let demo = simulate_demo_telemetry(t, &self.params);
                self.telemetry.doa_dir = demo.doa_dir;
                self.telemetry.doa_strength = demo.doa_strength;
                ctx.request_repaint_after(Duration::from_millis(33));
            } else {
                self.telemetry.doa_strength *= (-dt / 0.25).exp();
                if deck_animating {
                    ctx.request_repaint_after(repaint_interval);
                }
            }
        }

        // Apply FL Studio / SPAN damped ballistics to all 64 spectrum bands + peak-hold envelope
        let spec_att = 1.0 - (-dt / 0.030).exp();
        let spec_rel = (-dt / 0.19).exp();
        let peak_rel = (-dt / 0.65).exp();
        for i in 0..SPECTRUM_BANDS {
            let target = raw_spectrum[i].clamp(0.0, 1.0);
            if target > self.spectrum_smooth[i] {
                self.spectrum_smooth[i] += (target - self.spectrum_smooth[i]) * spec_att;
            } else {
                self.spectrum_smooth[i] = target + (self.spectrum_smooth[i] - target) * spec_rel;
            }
            if self.spectrum_smooth[i] >= self.spectrum_peak[i] {
                self.spectrum_peak[i] = self.spectrum_smooth[i];
            } else {
                self.spectrum_peak[i] =
                    self.spectrum_smooth[i] + (self.spectrum_peak[i] - self.spectrum_smooth[i]) * peak_rel;
            }
            let mic_t = raw_mic_spectrum[i].clamp(0.0, 1.0);
            if mic_t > self.mic_spectrum_smooth[i] {
                self.mic_spectrum_smooth[i] += (mic_t - self.mic_spectrum_smooth[i]) * spec_att;
            } else {
                self.mic_spectrum_smooth[i] =
                    mic_t + (self.mic_spectrum_smooth[i] - mic_t) * spec_rel;
            }
        }

        // Apply FL Studio-style damped ballistics to all 4 input + 2 output meters
        for i in 0..4 {
            self.in_meters[i].update(raw_in[i], dt);
            self.telemetry.input_peaks[i] = self.in_meters[i].level;
        }
        for i in 0..2 {
            self.out_meters[i].update(raw_out[i], dt);
            self.telemetry.output_peaks[i] = self.out_meters[i].level;
        }

        // Smooth L-R dB difference readout (~160 ms damping)
        let l = self.out_meters[0].level;
        let r = self.out_meters[1].level;
        let target_diff = if l > 1e-4 || r > 1e-4 {
            20.0 * (l.max(1e-5) / r.max(1e-5)).log10()
        } else {
            0.0
        };
        let diff_alpha = 1.0 - (-dt / 0.16).exp();
        self.lr_diff_db_smooth += (target_diff - self.lr_diff_db_smooth) * diff_alpha;

        // Track native window size & maximized state so next launch restores the exact geometry
        let (inner_size, is_maximized, is_minimized) = ctx.input(|i| {
            let vp = i.viewport();
            (
                vp.inner_rect.map(|r| r.size()),
                vp.maximized.unwrap_or(false),
                vp.minimized.unwrap_or(false),
            )
        });
        if !is_minimized {
            self.window_maximized = is_maximized;
            if !is_maximized {
                if let Some(sz) = inner_size {
                    if sz.x >= 360.0 && sz.y >= 540.0 {
                        self.window_width = sz.x.round();
                        self.window_height = sz.y.round();
                    }
                }
            }
        }
        // Release offscreen 3D GPU textures when 3D view is turned off, without altering window size
        if self.show_3d != self.last_show_3d {
            if !self.show_3d {
                if let Some(render_state) = frame.wgpu_render_state() {
                    Viewport3DResources::release_offscreen(render_state);
                }
            }
            self.last_show_3d = self.show_3d;
        }

        let lang = self.language;
        let s = lang.strings();

        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            let avail_w = ui.available_width();
            ui.spacing_mut().item_spacing.x = 4.0;
            if avail_w >= 540.0 {
                ui.horizontal(|ui| {
                    // VS Code-style flat menu bar on the left
                    if Self::vscode_menu_btn(ui, s.btn_settings, self.show_settings).clicked() {
                        self.show_settings = !self.show_settings;
                    }
                    if Self::vscode_menu_btn(ui, s.toggle_3d_view, self.show_3d).clicked() {
                        self.show_3d = !self.show_3d;
                    }
                    if Self::vscode_menu_btn(ui, s.toggle_spectrum, self.show_spectrum).clicked() {
                        self.show_spectrum = !self.show_spectrum;
                    }
                    if Self::vscode_menu_btn(ui, s.toggle_deck, self.show_deck).clicked() {
                        self.show_deck = !self.show_deck;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let prev_lang = self.language;
                        egui::ComboBox::from_id_salt("lang_selector")
                            .selected_text(self.language.display_name())
                            .width(80.0)
                            .show_ui(ui, |ui| {
                                for candidate in Language::ALL {
                                    ui.selectable_value(
                                        &mut self.language,
                                        candidate,
                                        candidate.display_name(),
                                    );
                                }
                            });
                        if self.language != prev_lang {
                            self.tray.update_language(self.language);
                        }
                    });
                });
            } else {
                // Compact 2-row VS Code menu header for narrow window widths
                ui.horizontal(|ui| {
                    if Self::vscode_menu_btn(ui, s.btn_settings, self.show_settings).clicked() {
                        self.show_settings = !self.show_settings;
                    }
                    if Self::vscode_menu_btn(ui, s.toggle_3d_view, self.show_3d).clicked() {
                        self.show_3d = !self.show_3d;
                    }
                    if Self::vscode_menu_btn(ui, s.toggle_spectrum, self.show_spectrum).clicked() {
                        self.show_spectrum = !self.show_spectrum;
                    }
                    if Self::vscode_menu_btn(ui, s.toggle_deck, self.show_deck).clicked() {
                        self.show_deck = !self.show_deck;
                    }
                });
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let prev_lang = self.language;
                        egui::ComboBox::from_id_salt("lang_selector")
                            .selected_text(self.language.display_name())
                            .width(80.0)
                            .show_ui(ui, |ui| {
                                for candidate in Language::ALL {
                                    ui.selectable_value(
                                        &mut self.language,
                                        candidate,
                                        candidate.display_name(),
                                    );
                                }
                            });
                        if self.language != prev_lang {
                            self.tray.update_language(self.language);
                        }
                    });
                });
            }
        });

        let wide_layout = inner_size.map(|sz| sz.x >= 720.0).unwrap_or(self.show_3d);
        let has_right_visuals = self.show_deck || self.show_spectrum;
        let ka_layout = has_right_visuals && inner_size.map(|sz| sz.x >= 860.0).unwrap_or(true);

        // Unified bottom dock ("咔" layout on wide windows: Left Meters | Right Stacked Waveform + RTA)
        let dock_h = if ka_layout {
            if self.show_deck && self.show_spectrum {
                192.0
            } else {
                118.0
            }
        } else {
            0.0
        };

        let bottom_panel = egui::TopBottomPanel::bottom("meters_bar");
        let bottom_panel = if ka_layout {
            bottom_panel.exact_height(dock_h)
        } else {
            bottom_panel
        };

        bottom_panel.show(ctx, |ui| {
            ui.add_space(4.0);
            if ka_layout {
                let avail_w = ui.available_width();
                let left_w = (avail_w * 0.34).clamp(320.0, 460.0);
                let right_w = (avail_w - left_w - 14.0).max(360.0);
                let inner_h = (dock_h - 10.0).max(96.0);

                ui.horizontal_top(|ui| {
                    // Left ("口"): Input 4ch + Output 2ch Meters & Live Status
                    ui.allocate_ui_with_layout(
                        egui::vec2(left_w, inner_h),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            ui.set_width(left_w);
                            let dark_m = ui.visuals().dark_mode;
                            ui.columns(2, |cols| {
                                cols[0].label(egui::RichText::new(s.hdr_input_meters).strong());
                                for i in 0..4 {
                                    Self::draw_meter_fader(
                                        &mut cols[0],
                                        CAPSULE_LABELS[i],
                                        self.in_meters[i],
                                        egui::Color32::from_rgb(80, 195, 130),
                                        &mut self.params.channel_trim_db[i],
                                        -12.0,
                                        12.0,
                                    );
                                }

                                cols[1].horizontal(|ui| {
                                    ui.label(egui::RichText::new(s.hdr_output_meters).strong());
                                    if self.out_meters[0].level > 1e-4
                                        || self.out_meters[1].level > 1e-4
                                    {
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "L-R:{:+.1}",
                                                self.lr_diff_db_smooth
                                            ))
                                            .monospace()
                                            .small()
                                            .color(if dark_m {
                                                egui::Color32::from_rgb(245, 220, 110)
                                            } else {
                                                egui::Color32::from_rgb(180, 105, 10)
                                            }),
                                        );
                                    }
                                });
                                Self::draw_meter_fader(
                                    &mut cols[1],
                                    s.lbl_out_l,
                                    self.out_meters[0],
                                    egui::Color32::from_rgb(65, 220, 235),
                                    &mut self.params.output_lr_trim_db[0],
                                    -24.0,
                                    12.0,
                                );
                                Self::draw_meter_fader(
                                    &mut cols[1],
                                    s.lbl_out_r,
                                    self.out_meters[1],
                                    egui::Color32::from_rgb(245, 115, 205),
                                    &mut self.params.output_lr_trim_db[1],
                                    -24.0,
                                    12.0,
                                );

                                // Live status & buffer telemetry tucked right beneath Output 2ch
                                // so they remain 100% visible even when Spectrum is hidden!
                                cols[1].add_space(3.0);
                                let status_col = if self.audio.is_running {
                                    if dark_m {
                                        egui::Color32::from_rgb(110, 225, 150)
                                    } else {
                                        egui::Color32::from_rgb(18, 138, 68)
                                    }
                                } else if dark_m {
                                    egui::Color32::from_gray(170)
                                } else {
                                    egui::Color32::from_gray(80)
                                };
                                cols[1].add(
                                    egui::Label::new(
                                        egui::RichText::new(&self.audio.status_message)
                                            .small()
                                            .color(status_col),
                                    )
                                    .truncate(),
                                );

                                if self.audio.is_running {
                                    let sr = self.audio.active_sample_rate.max(1) as f32;
                                    let buf_ms = (self.telemetry.buffer_frames as f32 / sr) * 1000.0;
                                    let buf_txt = format!(
                                        "{}:{:.1}ms({}) {}:{}/{}",
                                        s.lbl_buffer,
                                        buf_ms,
                                        self.telemetry.buffer_frames,
                                        s.lbl_underruns,
                                        self.telemetry.underruns,
                                        self.telemetry.overruns
                                    );
                                    let buf_tip = format!(
                                        "{}: {:.1} ms ({} {}) | {}: {} | {}: {}",
                                        s.lbl_buffer,
                                        buf_ms,
                                        self.telemetry.buffer_frames,
                                        s.lbl_frames,
                                        s.lbl_underruns,
                                        self.telemetry.underruns,
                                        s.lbl_overruns,
                                        self.telemetry.overruns
                                    );
                                    cols[1]
                                        .add(
                                            egui::Label::new(
                                                egui::RichText::new(buf_txt)
                                                    .small()
                                                    .monospace()
                                                    .color(if dark_m {
                                                        egui::Color32::from_gray(155)
                                                    } else {
                                                        egui::Color32::from_gray(75)
                                                    }),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(buf_tip);
                                }
                            });
                        },
                    );

                    // Fixed-height vertical divider between Left Meters and Right Visualizers
                    let (sep_rect, _) =
                        ui.allocate_exact_size(egui::vec2(6.0, inner_h), egui::Sense::hover());
                    ui.painter().line_segment(
                        [
                            egui::pos2(sep_rect.center().x, sep_rect.top() + 2.0),
                            egui::pos2(sep_rect.center().x, sep_rect.bottom() - 2.0),
                        ],
                        egui::Stroke::new(
                            1.0_f32,
                            if ui.visuals().dark_mode {
                                egui::Color32::from_gray(52)
                            } else {
                                egui::Color32::from_gray(195)
                            },
                        ),
                    );

                    // Right ("上 + 下"): Stacked RGB Waveform Deck (top) + 64-Band RTA Spectrum (bottom)
                    ui.allocate_ui_with_layout(
                        egui::vec2(right_w, inner_h),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            ui.set_width(right_w);
                            if self.show_deck {
                                self.draw_deck_waveform_bar(ui);
                                if self.show_spectrum {
                                    ui.add_space(4.0);
                                }
                            }
                            if self.show_spectrum {
                                self.draw_spectrum_analyzer(ui);
                            }
                        },
                    );
                });
            } else {
                // Narrow window or visuals-hidden fallback: clean vertical stack
                if self.show_deck {
                    self.draw_deck_waveform_bar(ui);
                    ui.add_space(4.0);
                }
                if self.show_spectrum {
                    self.draw_spectrum_analyzer(ui);
                    ui.add_space(6.0);
                }
                if self.show_3d || wide_layout {
                    ui.columns(2, |cols| {
                        cols[0].label(egui::RichText::new(s.hdr_input_meters).strong());
                        for i in 0..4 {
                            Self::draw_meter_fader(
                                &mut cols[0],
                                CAPSULE_LABELS[i],
                                self.in_meters[i],
                                egui::Color32::from_rgb(80, 195, 130),
                                &mut self.params.channel_trim_db[i],
                                -12.0,
                                12.0,
                            );
                        }

                        let dark_m = cols[1].visuals().dark_mode;
                        cols[1].horizontal(|ui| {
                            ui.label(egui::RichText::new(s.hdr_output_meters).strong());
                            if self.out_meters[0].level > 1e-4 || self.out_meters[1].level > 1e-4 {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "L-R: {:+.1} dB",
                                        self.lr_diff_db_smooth
                                    ))
                                    .monospace()
                                    .small()
                                    .color(if dark_m {
                                        egui::Color32::from_rgb(245, 220, 110)
                                    } else {
                                        egui::Color32::from_rgb(180, 105, 10)
                                    }),
                                );
                            }
                        });
                        Self::draw_meter_fader(
                            &mut cols[1],
                            s.lbl_out_l,
                            self.out_meters[0],
                            egui::Color32::from_rgb(65, 220, 235),
                            &mut self.params.output_lr_trim_db[0],
                            -24.0,
                            12.0,
                        );
                        Self::draw_meter_fader(
                            &mut cols[1],
                            s.lbl_out_r,
                            self.out_meters[1],
                            egui::Color32::from_rgb(245, 115, 205),
                            &mut self.params.output_lr_trim_db[1],
                            -24.0,
                            12.0,
                        );
                        cols[1].add_space(4.0);
                        cols[1].label(
                            egui::RichText::new(&self.audio.status_message)
                                .small()
                                .color(if self.audio.is_running {
                                    if dark_m {
                                        egui::Color32::from_rgb(110, 225, 150)
                                    } else {
                                        egui::Color32::from_rgb(18, 138, 68)
                                    }
                                } else if dark_m {
                                    egui::Color32::from_gray(170)
                                } else {
                                    egui::Color32::from_gray(80)
                                }),
                        );
                        if self.audio.is_running {
                            let sr = self.audio.active_sample_rate.max(1) as f32;
                            let buf_ms = (self.telemetry.buffer_frames as f32 / sr) * 1000.0;
                            cols[1].label(
                                egui::RichText::new(format!(
                                    "{}: {:5.1} ms ({:4} {}) | {}: {:4} | {}: {:4}",
                                    s.lbl_buffer,
                                    buf_ms,
                                    self.telemetry.buffer_frames,
                                    s.lbl_frames,
                                    s.lbl_underruns,
                                    self.telemetry.underruns,
                                    s.lbl_overruns,
                                    self.telemetry.overruns
                                ))
                                .small()
                                .monospace()
                                .color(if dark_m {
                                    egui::Color32::from_gray(155)
                                } else {
                                    egui::Color32::from_gray(75)
                                }),
                            );
                        }
                    });
                } else {
                    // Compact single-column meters (both Input and Output) on narrow windows
                    ui.label(egui::RichText::new(s.hdr_input_meters).strong());
                    let active_in_ch = match self.params.input_mode {
                        InputMode::Ambisonic4ch => 4,
                        InputMode::DirectStereo => 2,
                        InputMode::DirectMono => 1,
                    };
                    for i in 0..active_in_ch {
                        let lbl = match self.params.input_mode {
                            InputMode::Ambisonic4ch => CAPSULE_LABELS[i],
                            InputMode::DirectStereo => {
                                if i == 0 {
                                    "In L  "
                                } else {
                                    "In R  "
                                }
                            }
                            InputMode::DirectMono => "In 1  ",
                        };
                        Self::draw_meter_fader(
                            ui,
                            lbl,
                            self.in_meters[i],
                            egui::Color32::from_rgb(80, 195, 130),
                            &mut self.params.channel_trim_db[i],
                            -12.0,
                            12.0,
                        );
                    }
                    ui.separator();
                    let dark_m = ui.visuals().dark_mode;
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(s.hdr_output_meters).strong());
                        if self.out_meters[0].level > 1e-4 || self.out_meters[1].level > 1e-4 {
                            ui.label(
                                egui::RichText::new(format!(
                                    "L-R: {:+.1} dB",
                                    self.lr_diff_db_smooth
                                ))
                                .monospace()
                                .small()
                                .color(if dark_m {
                                    egui::Color32::from_rgb(245, 220, 110)
                                } else {
                                    egui::Color32::from_rgb(180, 105, 10)
                                }),
                            );
                        }
                    });
                    Self::draw_meter_fader(
                        ui,
                        s.lbl_out_l,
                        self.out_meters[0],
                        egui::Color32::from_rgb(65, 220, 235),
                        &mut self.params.output_lr_trim_db[0],
                        -24.0,
                        12.0,
                    );
                    Self::draw_meter_fader(
                        ui,
                        s.lbl_out_r,
                        self.out_meters[1],
                        egui::Color32::from_rgb(245, 115, 205),
                        &mut self.params.output_lr_trim_db[1],
                        -24.0,
                        12.0,
                    );
                    ui.add_space(2.0);
                    ui.label(
                        egui::RichText::new(&self.audio.status_message)
                            .small()
                            .color(if self.audio.is_running {
                                if dark_m {
                                    egui::Color32::from_rgb(110, 225, 150)
                                } else {
                                    egui::Color32::from_rgb(18, 138, 68)
                                }
                            } else if dark_m {
                                egui::Color32::from_gray(170)
                            } else {
                                egui::Color32::from_gray(80)
                            }),
                    );
                }
            }
            ui.add_space(4.0);
        });

        if self.show_deck {
            // Left-most vertical Music Library column (Folder Tree top + Track List bottom),
            // positioned directly to the left of the Core Controls column.
            egui::SidePanel::left("deck_library_panel")
                .resizable(true)
                .default_width(250.0)
                .min_width(195.0)
                .max_width(440.0)
                .show(ctx, |ui| {
                    ui.add_space(4.0);
                    self.draw_deck_library_panel(ui);
                    ui.add_space(4.0);
                });
        }

        if self.show_3d {
            if let Some(render_state) = frame.wgpu_render_state() {
                if self.params.mono_spatial_enabled {
                    Viewport3DResources::release_offscreen(render_state);
                } else {
                    Viewport3DResources::ensure_init(render_state);
                }
            }
            let deck_w = if self.show_deck { 255.0 } else { 0.0 };
            let three_pane_3d = inner_size
                .map(|sz| sz.x - deck_w >= 1050.0)
                .unwrap_or(true);
            if three_pane_3d {
                let win_w = inner_size.map(|sz| sz.x).unwrap_or(1180.0);
                let win_h = inner_size.map(|sz| sz.y).unwrap_or(760.0);
                let bottom_h = if ka_layout { dock_h + 12.0 } else { 160.0 };
                let mid_h = (win_h - bottom_h).max(240.0);
                // Keep the center 3D viewport near-square (~1.18:1 max) and give extra width to the FX rack
                let max_3d_w = (mid_h * 1.18).clamp(380.0, 760.0);
                let fx_max_w = (win_w - deck_w - 315.0 - 360.0).max(290.0);
                let fx_min_w = (win_w - deck_w - 315.0 - max_3d_w).clamp(290.0, fx_max_w);

                // Wide 3-pane studio layout: Left Core Controls | Center Near-Square 3D View | Right FX Rack
                egui::SidePanel::left("controls_panel")
                    .resizable(true)
                    .default_width(315.0)
                    .min_width(275.0)
                    .show(ctx, |ui| {
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            self.draw_core_controls(ui);
                        });
                    });

                egui::SidePanel::right("fx_rack_panel")
                    .resizable(true)
                    .default_width(fx_min_w.max(350.0))
                    .min_width(fx_min_w)
                    .max_width(fx_max_w)
                    .show(ctx, |ui| {
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            self.draw_fx_rack(ui);
                        });
                    });
            } else {
                egui::SidePanel::left("controls_panel")
                    .resizable(true)
                    .default_width(305.0)
                    .show(ctx, |ui| {
                        self.draw_controls(ui);
                    });
            }

            egui::CentralPanel::default().show(ctx, |ui| {
                if self.params.mono_spatial_enabled {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(s.sec_mono_binaural).strong());
                        if ui.button(s.btn_reset_stage).clicked() {
                            self.params.mono_src_x = 0.75;
                            self.params.mono_src_y = 0.0;
                            self.params.mono_head_x = 0.0;
                            self.params.mono_head_y = 0.0;
                            self.params.mono_head_yaw_deg = 0.0;
                            self.params.mono_ear_spacing_m = 0.18;
                            self.params.mono_room_amount = 0.20;
                        }
                        ui.separator();
                        ui.label(
                            egui::RichText::new(s.mono_binaural_hint)
                                .small()
                                .color(egui::Color32::from_gray(155)),
                        );
                    });
                    ui.add_space(4.0);
                    let avail = ui.available_size();
                    self.draw_mono_binaural_canvas(ui, avail);
                } else {
                    ui.horizontal(|ui| {
                        ui.label(s.hdr_3d_view);
                        if ui.button(s.btn_reset_view).clicked() {
                            self.camera = OrbitCamera::default();
                        }
                        ui.separator();
                        ui.label(
                            egui::RichText::new(format!(
                                "DOA: ({:+.2}, {:+.2}, {:+.2})",
                                self.telemetry.doa_dir.x,
                                self.telemetry.doa_dir.y,
                                self.telemetry.doa_dir.z
                            ))
                            .monospace(),
                        );
                    });

                    let avail = ui.available_size();
                    let (rect, response) = ui.allocate_exact_size(avail, egui::Sense::drag());

                    if response.dragged() {
                        ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
                        let delta = response.drag_delta();
                        if delta.length_sq() > 0.0 {
                            self.camera.yaw -= delta.x * 0.008;
                            self.camera.pitch =
                                (self.camera.pitch + delta.y * 0.008).clamp(-1.45, 1.45);
                            ctx.request_repaint();
                        }
                    } else if response.hovered() {
                        ctx.set_cursor_icon(egui::CursorIcon::Grab);
                    }
                    if response.hovered() {
                        let scroll = ctx.input(|i| i.raw_scroll_delta.y);
                        if scroll.abs() > 0.0 {
                            self.camera.distance =
                                (self.camera.distance - scroll * 0.003).clamp(1.2, 8.0);
                            ctx.request_repaint();
                        }
                    }

                    let dark_3d = ui.visuals().dark_mode;
                    ui.painter().rect_filled(
                        rect,
                        4.0,
                        if dark_3d {
                            egui::Color32::from_rgb(18, 20, 26)
                        } else {
                            egui::Color32::from_rgb(208, 213, 222)
                        },
                    );

                    let ppp = ctx.pixels_per_point();
                    let width_px = (rect.width() * ppp).round().max(1.0) as u32;
                    let height_px = (rect.height() * ppp).round().max(1.0) as u32;
                    let cb = egui_wgpu::Callback::new_paint_callback(
                        rect,
                        Viewport3DCallback {
                            camera: self.camera,
                            width_px,
                            height_px,
                            dark_mode: dark_3d,
                            params: self.effective_params.clone(),
                            telemetry: self.telemetry,
                        },
                    );
                    ui.painter().add(cb);
                }
            });
        } else if wide_layout {
            // Wide studio rack mode (3D off): core controls on the left, multi-column FX rack on the right!
            egui::SidePanel::left("core_controls_panel")
                .resizable(true)
                .default_width(340.0)
                .min_width(290.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        self.draw_core_controls(ui);
                    });
                });

            egui::CentralPanel::default().show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.draw_fx_rack(ui);
                });
            });
        } else {
            // Compact narrow console mode: single-column scrollable controls + FX
            egui::CentralPanel::default().show(ctx, |ui| {
                self.draw_controls(ui);
            });
        }

        // Audio Routing & Monitor Settings dialog
        if self.show_settings {
            if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.show_settings = false;
            }
            let mut open = self.show_settings;
            let screen_c = ctx.screen_rect().center();
            let default_pos = egui::pos2((screen_c.x - 385.0).max(16.0), (screen_c.y - 260.0).max(28.0));
            egui::Window::new(s.win_audio_settings)
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .movable(true)
                .default_pos(default_pos)
                .default_width(770.0)
                .show(ctx, |ui| {
                    ui.horizontal_top(|ui| {
                        ui.vertical(|ui| {
                            ui.set_width(355.0);
                            self.draw_audio_routing_settings(ctx, ui);
                        });
                        ui.separator();
                        ui.vertical(|ui| {
                            ui.set_width(390.0);
                            self.draw_osc_settings_column(ctx, ui);
                        });
                    });
                });
            self.show_settings = open;
        }

        // One-shot working-set trim right after startup settles so cold init/font pages don't linger
        if !self.startup_trimmed {
            if self.start_time.elapsed() >= Duration::from_millis(600) {
                self.startup_trimmed = true;
                crate::tray::win32_trim_working_set();
            } else {
                ctx.request_repaint_after(Duration::from_millis(250));
            }
        }

        // Debounced auto-save every 0.8s if any setting changed
        if now.duration_since(self.last_save_check) >= Duration::from_millis(800) {
            self.last_save_check = now;
            self.save_config_if_changed();
        }
    }

    fn on_exit(&mut self) {
        self.save_config_if_changed();
    }
}
