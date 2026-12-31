use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui;
use eframe::egui_wgpu;

use crate::audio::{AudioBackend, AudioEngine};
use crate::config::AppConfig;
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
    tray: TrayController,
    hidden_in_tray: bool,
    camera: OrbitCamera,
    dragging_eq_band: Option<usize>,
    fx_collapsed: [bool; 11],
    show_3d: bool,
    show_spectrum: bool,
    last_show_3d: bool,
    expanded_width: f32,
    demo_mode: bool,
    startup_trimmed: bool,
    start_time: Instant,
    last_frame_time: Instant,
    last_saved_cfg: String,
    last_save_check: Instant,
}

impl AmbisonicApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self::configure_cjk_fonts(&cc.egui_ctx);

        let cfg = AppConfig::load();
        if cfg.show_3d {
            if let Some(render_state) = cc.wgpu_render_state.as_ref() {
                Viewport3DResources::ensure_init(render_state);
            }
        }
        let mut audio = AudioEngine::new(cfg.backend);
        audio.apply_saved_devices(
            cfg.input_device.as_deref(),
            cfg.output_device.as_deref(),
            cfg.monitor_device.as_deref(),
        );

        let shared_params = Arc::new(AtomicDspParams::new(&cfg.params));
        let shared_telemetry = Arc::new(AtomicTelemetry::new());
        let now = Instant::now();
        let initial_serialized = cfg.serialize();
        let tray = TrayController::new(cc.egui_ctx.clone(), cfg.language);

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
            tray,
            hidden_in_tray: false,
            camera: cfg.camera,
            dragging_eq_band: None,
            fx_collapsed: [false; 11],
            show_3d: cfg.show_3d,
            show_spectrum: cfg.show_spectrum,
            last_show_3d: true,
            expanded_width: 1180.0,
            demo_mode: false,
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

        AppConfig {
            language: self.language,
            backend: self.audio.backend,
            input_device,
            output_device,
            monitor_device,
            params: self.params.clone(),
            show_3d: self.show_3d,
            show_spectrum: self.show_spectrum,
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

        let Some(font_bytes) = candidates.iter().find_map(|p| std::fs::read(p).ok()) else {
            return;
        };

        let mut fonts = egui::FontDefinitions::default();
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

        // Dark FabFilter Pro-Q style canvas
        painter.rect_filled(rect, 6.0, egui::Color32::from_rgb(16, 19, 26));
        painter.rect_stroke(
            rect,
            6.0,
            egui::Stroke::new(1.0_f32, egui::Color32::from_gray(48)),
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
        if self.audio.is_running || self.demo_mode {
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

    /// Studio-grade 64-band logarithmic Real-Time Spectrum Analyzer (RTA) with peak-hold & hover readout.
    fn draw_spectrum_analyzer(&self, ui: &mut egui::Ui) {
        let width = ui.available_width().max(220.0);
        let height = 84.0;
        let (rect, response) =
            ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
        let painter = ui.painter_at(rect);

        painter.rect_filled(rect, 5.0, egui::Color32::from_rgb(13, 16, 22));
        painter.rect_stroke(
            rect,
            5.0,
            egui::Stroke::new(1.0_f32, egui::Color32::from_gray(44)),
            egui::StrokeKind::Inside,
        );

        let log_min = SPECTRUM_MIN_HZ.ln();
        let log_max = SPECTRUM_MAX_HZ.ln();
        let plot_top = rect.top() + 6.0;
        let plot_bot = rect.bottom() - 15.0;
        let plot_h = (plot_bot - plot_top).max(10.0);

        let freq_to_x = |f: f32| -> f32 {
            let t = ((f.clamp(SPECTRUM_MIN_HZ, SPECTRUM_MAX_HZ).ln() - log_min)
                / (log_max - log_min))
                .clamp(0.0, 1.0);
            rect.left() + 4.0 + t * (rect.width() - 8.0)
        };
        let norm_to_y = |v: f32| -> f32 { plot_bot - v.clamp(0.0, 1.0) * plot_h };

        // Horizontal dB grid lines (-12, -24, -48, -72 dBFS)
        for db in [-12.0_f32, -24.0, -48.0, -72.0] {
            let norm = ((db - SPECTRUM_FLOOR_DB) / (-SPECTRUM_FLOOR_DB)).clamp(0.0, 1.0);
            let y = norm_to_y(norm);
            painter.line_segment(
                [egui::pos2(rect.left() + 3.0, y), egui::pos2(rect.right() - 3.0, y)],
                egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(85, 95, 115, 28)),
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
                egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(85, 95, 115, 28)),
            );
            painter.text(
                egui::pos2(x, rect.bottom() - 2.0),
                egui::Align2::CENTER_BOTTOM,
                lbl,
                egui::FontId::monospace(9.0),
                egui::Color32::from_gray(115),
            );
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

        painter.rect_filled(rect, 6.0, egui::Color32::from_rgb(16, 19, 26));
        painter.rect_stroke(
            rect,
            6.0,
            egui::Stroke::new(1.0_f32, egui::Color32::from_gray(48)),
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

    fn draw_core_controls(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        let s = lang.strings();

        ui.heading(s.sec_audio_routing);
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
                let was_running = self.audio.is_running;
                self.audio.toggle_stream(
                    Arc::clone(&self.shared_params),
                    Arc::clone(&self.shared_telemetry),
                );
                if !was_running && self.audio.is_running {
                    self.demo_mode = false;
                }
            }
            #[cfg(target_os = "windows")]
            if self.audio.backend == AudioBackend::Asio && ui.button(s.btn_asio_panel).clicked() {
                self.audio.open_asio_control_panel();
            }
        });

        let combo_w = (ui.available_width() - 86.0).clamp(150.0, 220.0);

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
        });

        ui.horizontal(|ui| {
            ui.checkbox(&mut self.params.monitor_enabled, s.chk_enable_monitor);
            if self.audio.is_running && !self.audio.monitor_active && self.params.monitor_enabled {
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
            ui.columns(2, |cols| {
                let g_txt = format!("{:+.1}dB", self.params.app_capture_gain_db);
                Self::draw_fl_knob(
                    &mut cols[0],
                    "GAIN",
                    s.sld_app_gain,
                    &mut self.params.app_capture_gain_db,
                    -36.0,
                    12.0,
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
            });
            ui.checkbox(&mut self.params.app_route_to_monitor, s.chk_app_to_monitor);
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

        if self.params.input_mode == InputMode::Ambisonic4ch {
            ui.separator();
            ui.heading(s.sec_orientation);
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

            ui.separator();
            ui.heading(s.sec_ambi_spatial_fx);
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

            ui.separator();
            ui.heading(s.sec_decoder);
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
                ui.add(egui::Slider::new(&mut self.params.directivity, 0.0..=1.0).text(pat_name));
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

        ui.separator();
        ui.heading(s.sec_output_trim);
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

        ui.vertical_centered(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(
                egui::RichText::new(label)
                    .size(10.0)
                    .strong()
                    .color(egui::Color32::from_gray(175)),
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
            } else {
                egui::Color32::from_gray(165)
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

    fn draw_fx_collapse_btn(ui: &mut egui::Ui, collapsed: &mut bool) {
        let icon = if *collapsed { "▸" } else { "▾" };
        if ui.small_button(icon).clicked() {
            *collapsed = !*collapsed;
        }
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
                let status = self.telemetry.denoise_status;
                let (status_text, status_color) = if status == 1 {
                    (
                        s.denoise_status_waiting.to_string(),
                        egui::Color32::from_rgb(255, 205, 85),
                    )
                } else if (2..=100).contains(&status) {
                    (
                        format!("{} {}%", s.denoise_status_learning, status),
                        egui::Color32::from_rgb(75, 220, 240),
                    )
                } else if status >= 101 {
                    (
                        s.denoise_status_ready.to_string(),
                        egui::Color32::from_rgb(105, 225, 145),
                    )
                } else {
                    (
                        s.denoise_status_unlearned.to_string(),
                        egui::Color32::from_rgb(245, 195, 80),
                    )
                };
                ui.label(egui::RichText::new(status_text).small().color(status_color));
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
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.params.comp_enabled, s.chk_comp);
                if self.params.comp_enabled {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        Self::draw_fx_collapse_btn(ui, &mut self.fx_collapsed[7]);
                    });
                }
            });
            if self.params.comp_enabled && !self.fx_collapsed[7] {
                ui.add_space(4.0);
                let comp_col = egui::Color32::from_rgb(255, 195, 75);
                ui.columns(3, |cols| {
                    let th_txt = format!("{:.1}dB", self.params.comp_threshold_db);
                    Self::draw_fl_knob(
                        &mut cols[0],
                        "THRESH",
                        s.sld_comp_thresh,
                        &mut self.params.comp_threshold_db,
                        -40.0,
                        0.0,
                        -18.0,
                        false,
                        false,
                        38.0,
                        comp_col,
                        th_txt,
                    );
                    let rat_txt = format!("{:.1}:1", self.params.comp_ratio);
                    Self::draw_fl_knob(
                        &mut cols[1],
                        "RATIO",
                        s.sld_comp_ratio,
                        &mut self.params.comp_ratio,
                        1.0,
                        12.0,
                        3.0,
                        false,
                        false,
                        38.0,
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
                        18.0,
                        0.0,
                        false,
                        false,
                        38.0,
                        comp_col,
                        mk_txt,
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

                // Column 3: Time & Space
                self.draw_fx_echo_card(&mut cols[2]);
                cols[2].add_space(6.0);
                self.draw_fx_reverb_card(&mut cols[2]);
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

                // Column 2: Pitch, Dynamics, Color & Space (Auto-Tune -> Voice Changer -> Comp -> Warmth & Air -> Echo -> Reeverb)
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
        }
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

            let painter = ui.painter();
            let track_rect = rect.shrink2(egui::vec2(0.0, 2.0));
            painter.rect_filled(track_rect, 3.0, egui::Color32::from_gray(32));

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
                egui::Color32::from_rgb(255, 212, 92)
            } else {
                egui::Color32::from_gray(180)
            };
            ui.label(
                egui::RichText::new(readout)
                    .monospace()
                    .size(11.0)
                    .color(readout_color),
            );
        });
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

        // Publish latest DSP parameters atomically for the real-time audio thread.
        self.shared_params.store(&self.params);
        // Keep live per-app Process Loopback capture in sync with UI toggle & selected window.
        self.audio.sync_app_capture(self.params.app_capture_enabled);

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

        let repaint_interval = if self.show_3d {
            Duration::from_millis(12)
        } else {
            // Low-power meter-only refresh (~30 Hz) when 3D view is disabled
            Duration::from_millis(33)
        };

        if self.demo_mode {
            let t = self.start_time.elapsed().as_secs_f32();
            let demo = simulate_demo_telemetry(t, &self.params);
            raw_in = demo.input_peaks;
            raw_out = demo.output_peaks;
            self.telemetry.doa_dir = demo.doa_dir;
            self.telemetry.doa_strength = demo.doa_strength;
            let mut spec = [0.0_f32; SPECTRUM_BANDS];
            for (i, slot) in spec.iter_mut().enumerate() {
                let frac = i as f32 / (SPECTRUM_BANDS - 1) as f32;
                let formant1 = (-((frac - 0.28) * 7.0).powi(2)).exp() * 0.72;
                let formant2 = (-((frac - 0.56) * 8.5).powi(2)).exp() * 0.55;
                let wave = 0.5 + 0.5 * (t * 3.1 + frac * 11.0).sin();
                *slot = ((formant1 + formant2) * (0.65 + 0.35 * wave) + 0.08 * (1.0 - frac))
                    .clamp(0.0, 0.95);
            }
            raw_spectrum = spec;
            raw_mic_spectrum = spec;
            ctx.request_repaint_after(repaint_interval);
        } else if self.audio.is_running {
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
            self.telemetry.doa_strength *= (-dt / 0.25).exp();
            self.telemetry.buffer_frames = 0;
            self.telemetry.denoise_status = 0;
            self.telemetry.autotune_note_packed = 0;
            self.buf_frames_sum = 0;
            self.buf_frames_samples = 0;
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

        // Automatically collapse or expand native window width when toggling 3D display
        let inner_size = ctx.input(|i| i.viewport().inner_rect.map(|r| r.size()));
        if self.show_3d && self.last_show_3d {
            if let Some(sz) = inner_size {
                if sz.x > 700.0 {
                    self.expanded_width = sz.x;
                }
            }
        }
        if self.show_3d != self.last_show_3d {
            let cur_h = inner_size.map(|s| s.y).unwrap_or(760.0).max(540.0);
            if self.show_3d {
                let target_w = self.expanded_width.max(960.0);
                ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(
                    target_w, cur_h,
                )));
            } else {
                if let Some(sz) = inner_size {
                    if sz.x > 700.0 {
                        self.expanded_width = sz.x;
                    }
                }
                if let Some(render_state) = frame.wgpu_render_state() {
                    Viewport3DResources::release_offscreen(render_state);
                }
                ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(420.0, cur_h)));
            }
            self.last_show_3d = self.show_3d;
        }

        let lang = self.language;
        let s = lang.strings();

        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            let avail_w = ui.available_width();
            if avail_w >= 520.0 {
                ui.horizontal(|ui| {
                    ui.heading(s.app_title);
                    if self.show_3d && avail_w >= 960.0 {
                        ui.separator();
                        ui.label(s.app_subtitle);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if self.tray.is_available() && ui.button(s.btn_hide_to_tray).clicked() {
                            self.hide_to_tray(ctx, frame);
                        }
                        let prev_lang = self.language;
                        egui::ComboBox::from_id_salt("lang_selector")
                            .selected_text(self.language.display_name())
                            .width(82.0)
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
                        if self.show_3d {
                            ui.separator();
                            ui.checkbox(&mut self.demo_mode, s.toggle_demo_source);
                        }
                        ui.separator();
                        ui.checkbox(&mut self.show_spectrum, s.toggle_spectrum);
                        ui.separator();
                        ui.checkbox(&mut self.show_3d, s.toggle_3d_view);
                    });
                });
            } else {
                // Compact 2-row header for narrow window widths so controls never overlap the title
                ui.horizontal(|ui| {
                    ui.heading(s.app_title);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if self.tray.is_available() && ui.button(s.btn_hide_to_tray).clicked() {
                            self.hide_to_tray(ctx, frame);
                        }
                    });
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.show_3d, s.toggle_3d_view);
                    ui.checkbox(&mut self.show_spectrum, s.toggle_spectrum);
                    if self.show_3d {
                        ui.checkbox(&mut self.demo_mode, s.toggle_demo_source);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let prev_lang = self.language;
                        egui::ComboBox::from_id_salt("lang_selector")
                            .selected_text(self.language.display_name())
                            .width(82.0)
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

        egui::TopBottomPanel::bottom("meters_bar").show(ctx, |ui| {
            ui.add_space(4.0);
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
                                .color(egui::Color32::from_rgb(245, 220, 110)),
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
                                egui::Color32::from_rgb(110, 225, 150)
                            } else {
                                egui::Color32::from_gray(170)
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
                            .color(egui::Color32::from_gray(155)),
                        );
                    }
                });
            } else {
                // Compact single-column meters (both Input and Output) when 3D panel is collapsed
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
                            .color(egui::Color32::from_rgb(245, 220, 110)),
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
                            egui::Color32::from_rgb(110, 225, 150)
                        } else {
                            egui::Color32::from_gray(170)
                        }),
                );
            }
            ui.add_space(4.0);
        });

        if self.show_3d {
            if let Some(render_state) = frame.wgpu_render_state() {
                Viewport3DResources::ensure_init(render_state);
            }
            let three_pane_3d = inner_size.map(|sz| sz.x >= 1050.0).unwrap_or(true);
            if three_pane_3d {
                let win_w = inner_size.map(|sz| sz.x).unwrap_or(1180.0);
                let win_h = inner_size.map(|sz| sz.y).unwrap_or(760.0);
                let bottom_h = if self.show_spectrum { 245.0 } else { 155.0 };
                let mid_h = (win_h - bottom_h).max(280.0);
                // Keep the center 3D viewport near-square (~1.18:1 max) and give extra width to the FX rack
                let max_3d_w = (mid_h * 1.18).clamp(380.0, 760.0);
                let fx_max_w = (win_w - 315.0 - 360.0).max(290.0);
                let fx_min_w = (win_w - 315.0 - max_3d_w).clamp(290.0, fx_max_w);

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
                        self.camera.pitch = (self.camera.pitch + delta.y * 0.008).clamp(-1.45, 1.45);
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

                ui.painter()
                    .rect_filled(rect, 4.0, egui::Color32::from_rgb(18, 20, 26));

                let ppp = ctx.pixels_per_point();
                let width_px = (rect.width() * ppp).round().max(1.0) as u32;
                let height_px = (rect.height() * ppp).round().max(1.0) as u32;
                let cb = egui_wgpu::Callback::new_paint_callback(
                    rect,
                    Viewport3DCallback {
                        camera: self.camera,
                        width_px,
                        height_px,
                        params: self.params.clone(),
                        telemetry: self.telemetry,
                    },
                );
                ui.painter().add(cb);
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
