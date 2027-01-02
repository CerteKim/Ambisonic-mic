//! Zero-dependency OSC 1.0 (Open Sound Control) UDP receiver.
//!
//! Runs a lightweight background UDP listener thread (only when enabled) that parses
//! incoming OSC messages & `#bundle` packets and forwards them over an `mpsc` channel
//! to the UI thread, waking `egui` immediately even while minimized to tray.
//! Never touches or allocates on the real-time audio thread.

use std::collections::BTreeMap;
use std::net::UdpSocket;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use eframe::egui;

pub const DEFAULT_OSC_PORT: u16 = 9000;

/// Supported OSC 1.0 argument types.
#[derive(Debug, Clone, PartialEq)]
pub enum OscArg {
    Float(f32),
    Int(i32),
    Bool(bool),
    String(String),
}

impl OscArg {
    #[inline]
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            OscArg::Float(v) if v.is_finite() => Some(v),
            OscArg::Int(v) => Some(v as f32),
            OscArg::Bool(b) => Some(if b { 1.0 } else { 0.0 }),
            OscArg::String(ref s) => s.trim().parse::<f32>().ok().filter(|v| v.is_finite()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            OscArg::Bool(b) => Some(b),
            OscArg::Int(v) => Some(v != 0),
            OscArg::Float(v) if v.is_finite() => Some(v >= 0.5),
            OscArg::String(ref s) => match s.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => Some(true),
                "0" | "false" | "off" | "no" => Some(false),
                _ => None,
            },
            _ => None,
        }
    }
}

/// A parsed OSC 1.0 message (`address` + typed arguments).
#[derive(Debug, Clone, PartialEq)]
pub struct OscMessage {
    pub addr: String,
    pub args: Vec<OscArg>,
}

impl OscMessage {
    #[inline]
    pub fn f32(&self, idx: usize) -> Option<f32> {
        self.args.get(idx).and_then(OscArg::as_f32)
    }

    #[inline]
    pub fn bool(&self, idx: usize) -> Option<bool> {
        self.args.get(idx).and_then(OscArg::as_bool)
    }

    /// True if this is a trigger / button press (no args, or first arg evaluates to true / > 0.5).
    #[inline]
    pub fn is_trigger(&self) -> bool {
        self.args.is_empty() || self.bool(0).unwrap_or(false)
    }

    /// Format arguments only (for the live OSC Debug key-value table).
    pub fn format_args(&self) -> String {
        if self.args.is_empty() {
            return "(trigger)".to_string();
        }
        let mut s = String::new();
        for (i, a) in self.args.iter().take(4).enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            match a {
                OscArg::Float(v) => s.push_str(&format!("{v:+.3}")),
                OscArg::Int(v) => s.push_str(&format!("{v}")),
                OscArg::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
                OscArg::String(t) => s.push_str(t),
            }
        }
        s
    }
}

/// Parse an OSC 1.0 UDP packet (single message or `#bundle`) into zero or more messages.
pub fn parse_osc_packet(buf: &[u8]) -> Vec<OscMessage> {
    let mut out = Vec::new();
    parse_osc_packet_into(buf, &mut out, 0);
    out
}

fn parse_osc_packet_into(buf: &[u8], out: &mut Vec<OscMessage>, depth: u8) {
    if buf.len() < 4 || depth > 8 {
        return;
    }
    if buf.starts_with(b"#bundle\0") {
        // #bundle\0 (8 bytes) + 8-byte timetag = 16 bytes header
        let mut pos = 16;
        while pos + 4 <= buf.len() {
            let elem_len = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
                as usize;
            pos += 4;
            if elem_len == 0 || pos + elem_len > buf.len() {
                break;
            }
            parse_osc_packet_into(&buf[pos..pos + elem_len], out, depth + 1);
            pos += elem_len;
        }
        return;
    }

    if let Some(msg) = parse_osc_message(buf) {
        out.push(msg);
    }
}

fn read_osc_string(buf: &[u8], pos: &mut usize) -> Option<String> {
    if *pos >= buf.len() {
        return None;
    }
    let slice = &buf[*pos..];
    let nul = slice.iter().position(|&b| b == 0)?;
    let text = std::str::from_utf8(&slice[..nul]).ok()?.to_string();
    // Advance past null terminator and pad to 4-byte boundary
    let next = (*pos + nul + 4) & !3;
    *pos = next.min(buf.len());
    Some(text)
}

fn parse_osc_message(buf: &[u8]) -> Option<OscMessage> {
    let mut pos = 0;
    let addr = read_osc_string(buf, &mut pos)?;
    if !addr.starts_with('/') {
        return None;
    }

    let mut args = Vec::new();
    if pos < buf.len() && buf[pos] == b',' {
        let tags = read_osc_string(buf, &mut pos)?;
        for tag in tags.bytes().skip(1) {
            match tag {
                b'f' => {
                    if pos + 4 > buf.len() {
                        break;
                    }
                    let v = f32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
                    pos += 4;
                    args.push(OscArg::Float(v));
                }
                b'd' => {
                    if pos + 8 > buf.len() {
                        break;
                    }
                    let v = f64::from_be_bytes([
                        buf[pos],
                        buf[pos + 1],
                        buf[pos + 2],
                        buf[pos + 3],
                        buf[pos + 4],
                        buf[pos + 5],
                        buf[pos + 6],
                        buf[pos + 7],
                    ]);
                    pos += 8;
                    args.push(OscArg::Float(v as f32));
                }
                b'i' | b'r' => {
                    if pos + 4 > buf.len() {
                        break;
                    }
                    let v = i32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
                    pos += 4;
                    args.push(OscArg::Int(v));
                }
                b'h' => {
                    if pos + 8 > buf.len() {
                        break;
                    }
                    let v = i64::from_be_bytes([
                        buf[pos],
                        buf[pos + 1],
                        buf[pos + 2],
                        buf[pos + 3],
                        buf[pos + 4],
                        buf[pos + 5],
                        buf[pos + 6],
                        buf[pos + 7],
                    ]);
                    pos += 8;
                    args.push(OscArg::Int(v.clamp(i32::MIN as i64, i32::MAX as i64) as i32));
                }
                b's' | b'S' => {
                    if let Some(s) = read_osc_string(buf, &mut pos) {
                        args.push(OscArg::String(s));
                    } else {
                        break;
                    }
                }
                b'T' => args.push(OscArg::Bool(true)),
                b'F' => args.push(OscArg::Bool(false)),
                b'N' | b'I' => {}
                b'b' => {
                    // OSC blob: 4-byte length + padded payload (skip cleanly)
                    if pos + 4 > buf.len() {
                        break;
                    }
                    let blen = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
                        as usize;
                    pos += 4;
                    let padded = (blen + 3) & !3;
                    if pos + padded > buf.len() {
                        break;
                    }
                    pos += padded;
                }
                _ => break,
            }
        }
    }

    Some(OscMessage { addr, args })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OscStatus {
    Stopped,
    Listening(u16),
    Error(String),
}

#[derive(Debug, Clone)]
pub struct OscDebugEntry {
    pub value: String,
    pub count: u64,
    pub matched: bool,
}

/// Target DSP parameter or transport action for custom OSC address mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum OscTarget {
    AmbiYaw = 0,
    AmbiPitch = 1,
    AmbiRoll = 2,
    BinauralSrcX = 3,
    BinauralSrcY = 4,
    BinauralHeadYaw = 5,
    BinauralRoom = 6,
    MicGain = 7,
    MicMute = 8,
    MonitorGain = 9,
    DeckGain = 10,
    DeckPitch = 11,
    DeckVocalRemove = 12,
    DeckTogglePlay = 13,
    DeckBrake = 14,
    ReverbWet = 15,
    EchoWet = 16,
    VcPitch = 17,
    VcFormant = 18,
}

impl OscTarget {
    pub const ALL: [OscTarget; 19] = [
        OscTarget::AmbiYaw,
        OscTarget::AmbiPitch,
        OscTarget::AmbiRoll,
        OscTarget::BinauralSrcX,
        OscTarget::BinauralSrcY,
        OscTarget::BinauralHeadYaw,
        OscTarget::BinauralRoom,
        OscTarget::MicGain,
        OscTarget::MicMute,
        OscTarget::MonitorGain,
        OscTarget::DeckGain,
        OscTarget::DeckPitch,
        OscTarget::DeckVocalRemove,
        OscTarget::DeckTogglePlay,
        OscTarget::DeckBrake,
        OscTarget::ReverbWet,
        OscTarget::EchoWet,
        OscTarget::VcPitch,
        OscTarget::VcFormant,
    ];

    pub fn from_u8(v: u8) -> Self {
        Self::ALL.get(v as usize).copied().unwrap_or(OscTarget::AmbiYaw)
    }

    pub fn label(self) -> &'static str {
        match self {
            OscTarget::AmbiYaw => "3D Yaw (-180..180°)",
            OscTarget::AmbiPitch => "3D Pitch (-90..90°)",
            OscTarget::AmbiRoll => "3D Roll (-180..180°)",
            OscTarget::BinauralSrcX => "Binaural X (-2.5..2.5m)",
            OscTarget::BinauralSrcY => "Binaural Y (-2.5..2.5m)",
            OscTarget::BinauralHeadYaw => "Binaural Yaw (-180..180°)",
            OscTarget::BinauralRoom => "Binaural Room (0..1)",
            OscTarget::MicGain => "Mic Gain (-24..+24dB)",
            OscTarget::MicMute => "Mic Mute (bool)",
            OscTarget::MonitorGain => "Monitor Gain (-36..+12dB)",
            OscTarget::DeckGain => "Deck VOL (-60..+6dB)",
            OscTarget::DeckPitch => "Deck PITCH (-12..+12st)",
            OscTarget::DeckVocalRemove => "Deck VOCAL- (0..100%)",
            OscTarget::DeckTogglePlay => "Deck Play/Pause",
            OscTarget::DeckBrake => "Deck Brake/Spin-Up",
            OscTarget::ReverbWet => "Reverb Wet (0..1)",
            OscTarget::EchoWet => "Echo Wet (0..0.85)",
            OscTarget::VcPitch => "Voice Pitch (-12..+12st)",
            OscTarget::VcFormant => "Voice Formant (-12..+12st)",
        }
    }
}

/// Custom user mapping from an arbitrary incoming OSC address (e.g. Data OSC `/data/motion/...`)
/// to an internal Ambisonic / Binaural / Mixer / Deck parameter with linear range remapping
/// and optional sensor damping (anti-jitter low-pass smoothing).
#[derive(Debug, Clone, PartialEq)]
pub struct OscMapping {
    pub source_addr: String,
    pub target: OscTarget,
    pub in_min: f32,
    pub in_max: f32,
    /// Sensor damping / anti-jitter strength (`0.0` = instant, `0.95` = heavy silky smoothing).
    pub damping: f32,
    /// Runtime smoothed offset unit value (not persisted).
    pub smoothed_unit: Option<f32>,
}

impl OscMapping {
    /// Remap a raw incoming float from `[in_min, in_max]` to normalized `[0.0, 1.0]`.
    /// Supports inverted ranges (`in_min > in_max`) for axis flipping.
    #[inline]
    pub fn normalize(&self, raw: f32) -> f32 {
        let span = self.in_max - self.in_min;
        if span.abs() < 1e-6 {
            return 0.0;
        }
        ((raw - self.in_min) / span).clamp(0.0, 1.0)
    }

    /// Offset-friendly normalized value:
    /// - Bipolar input range (crosses 0, e.g. `-1..1` or `-3.14..3.14`) -> `[-1.0, +1.0]` (`0` => `0` offset)
    /// - Unipolar input range (e.g. `0..1`) -> `[0.0, 1.0]` (`in_min` => `0` offset)
    #[inline]
    pub fn offset_unit(&self, raw: f32) -> f32 {
        let n = self.normalize(raw);
        let bipolar = (self.in_min < 0.0 && self.in_max > 0.0)
            || (self.in_min > 0.0 && self.in_max < 0.0);
        if bipolar {
            (n - 0.5) * 2.0
        } else {
            n
        }
    }

    /// Apply exponential sensor damping (anti-jitter) to the raw incoming value.
    #[inline]
    pub fn damped_offset_unit(&mut self, raw: f32) -> f32 {
        let target = self.offset_unit(raw);
        let d = self.damping.clamp(0.0, 0.98);
        if d <= 0.005 {
            self.smoothed_unit = Some(target);
            return target;
        }
        let next = match self.smoothed_unit {
            Some(prev) => {
                // Micro deadband suppresses 1-LSB sensor jitter when held still
                if (target - prev).abs() < 0.0015 * d {
                    prev
                } else {
                    // Exponential low-pass: higher damping -> smaller alpha
                    let alpha = (1.0 - d).powf(1.4).clamp(0.012, 1.0);
                    prev + (target - prev) * alpha
                }
            }
            None => target,
        };
        self.smoothed_unit = Some(next);
        next
    }

    pub fn serialize_line(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}",
            self.source_addr.replace('|', ""),
            self.target as u8,
            self.in_min,
            self.in_max,
            self.damping
        )
    }

    pub fn parse_line(s: &str) -> Option<Self> {
        let mut parts = s.split('|');
        let addr = parts.next()?.trim();
        if addr.is_empty() {
            return None;
        }
        let target = OscTarget::from_u8(parts.next()?.trim().parse::<u8>().ok()?);
        let in_min = parts.next()?.trim().parse::<f32>().ok()?;
        let in_max = parts.next()?.trim().parse::<f32>().ok()?;
        let damping = parts
            .next()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.35)
            .clamp(0.0, 0.98);
        if !in_min.is_finite() || !in_max.is_finite() {
            return None;
        }
        Some(Self {
            source_addr: addr.to_string(),
            target,
            in_min,
            in_max,
            damping,
            smoothed_unit: None,
        })
    }
}

/// Manages the optional background OSC UDP listener thread.
pub struct OscServer {
    stop_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    rx: Option<mpsc::Receiver<OscMessage>>,
    active_port: Option<u16>,
    pub status: OscStatus,
    pub rx_count: u64,
    pub debug_paused: bool,
    pub debug_table: BTreeMap<String, OscDebugEntry>,
}

impl OscServer {
    pub fn new() -> Self {
        Self {
            stop_flag: Arc::new(AtomicBool::new(false)),
            handle: None,
            rx: None,
            active_port: None,
            status: OscStatus::Stopped,
            rx_count: 0,
            debug_paused: false,
            debug_table: BTreeMap::new(),
        }
    }

    /// Ensure the UDP listener matches `(enabled, port)`.
    pub fn sync(&mut self, enabled: bool, port: u16, ctx: Option<egui::Context>) {
        if !enabled {
            if self.handle.is_some() || self.status != OscStatus::Stopped {
                self.stop();
            }
            return;
        }

        if self.active_port == Some(port) && self.handle.is_some() {
            return;
        }

        self.stop();
        let bind_addr = format!("0.0.0.0:{port}");
        match UdpSocket::bind(&bind_addr) {
            Ok(sock) => {
                let _ = sock.set_read_timeout(Some(Duration::from_millis(120)));
                let stop_flag = Arc::new(AtomicBool::new(false));
                let stop_clone = Arc::clone(&stop_flag);
                let (tx, rx) = mpsc::channel::<OscMessage>();

                let handle = thread::Builder::new()
                    .name(format!("osc-udp-{port}"))
                    .spawn(move || {
                        let mut buf = [0u8; 4096];
                        while !stop_clone.load(Ordering::Relaxed) {
                            match sock.recv_from(&mut buf) {
                                Ok((n, _peer)) if n >= 4 => {
                                    let msgs = parse_osc_packet(&buf[..n]);
                                    if !msgs.is_empty() {
                                        for m in msgs {
                                            if tx.send(m).is_err() {
                                                return;
                                            }
                                        }
                                        if let Some(c) = ctx.as_ref() {
                                            c.request_repaint();
                                        }
                                    }
                                }
                                Ok(_) => {}
                                Err(ref e)
                                    if e.kind() == std::io::ErrorKind::WouldBlock
                                        || e.kind() == std::io::ErrorKind::TimedOut => {}
                                Err(_) => {
                                    thread::sleep(Duration::from_millis(50));
                                }
                            }
                        }
                    });

                match handle {
                    Ok(h) => {
                        self.stop_flag = stop_flag;
                        self.handle = Some(h);
                        self.rx = Some(rx);
                        self.active_port = Some(port);
                        self.status = OscStatus::Listening(port);
                    }
                    Err(e) => {
                        self.status = OscStatus::Error(format!("Thread error: {e}"));
                    }
                }
            }
            Err(e) => {
                self.status = OscStatus::Error(format!("UDP :{port} bind failed ({e})"));
            }
        }
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.rx = None;
        self.active_port = None;
        self.status = OscStatus::Stopped;
    }

    /// Drain all pending OSC messages received since the last UI frame.
    pub fn poll_messages(&mut self) -> Vec<OscMessage> {
        let mut out = Vec::new();
        if let Some(rx) = self.rx.as_ref() {
            while let Ok(msg) = rx.try_recv() {
                self.rx_count = self.rx_count.saturating_add(1);
                out.push(msg);
            }
        }
        out
    }

    /// Record a message into the per-address live debug table (unless paused).
    pub fn record_debug(&mut self, msg: &OscMessage, matched: bool) {
        if self.debug_paused {
            return;
        }
        if let Some(entry) = self.debug_table.get_mut(&msg.addr) {
            entry.value = msg.format_args();
            entry.count = entry.count.saturating_add(1);
            entry.matched = matched;
        } else if self.debug_table.len() < 128 {
            self.debug_table.insert(
                msg.addr.clone(),
                OscDebugEntry {
                    value: msg.format_args(),
                    count: 1,
                    matched,
                },
            );
        }
    }

    pub fn clear_debug(&mut self) {
        self.debug_table.clear();
        self.rx_count = 0;
    }
}

/// Non-destructive live modulation offsets applied ON TOP of the user's base `DspParams`
/// while OSC is enabled. Turning OSC off (or clearing offsets) cleanly restores all original
/// base parameters without ever overwriting saved user settings.
#[derive(Debug, Clone, Default)]
pub struct OscOffsets {
    // Mixer & Routing offsets
    pub output_gain_db: f32,
    pub muted: Option<bool>,
    pub hpf_enabled: Option<bool>,
    pub channel_trim_db: [f32; 4],
    pub output_lr_trim_db: [f32; 2],
    pub monitor_enabled: Option<bool>,
    pub monitor_gain_db: f32,
    pub app_capture_enabled: Option<bool>,
    pub app_capture_gain_db: f32,
    pub app_pitch_semi: f32,
    pub app_vocal_remove: f32,
    pub app_route_to_monitor: Option<bool>,

    // Ambisonic 3D orientation & spatial offsets
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub stereo_angle_deg: f32,
    pub directivity: f32,
    pub stereo_width: f32,
    pub ambi_z_suppress: f32,
    pub ambi_focus_enabled: Option<bool>,
    pub ambi_focus_az_deg: f32,
    pub ambi_focus_el_deg: f32,
    pub ambi_focus_amount: f32,
    pub ambi_null_enabled: Option<bool>,
    pub ambi_null_az_deg: f32,
    pub ambi_null_el_deg: f32,
    pub ambi_null_depth: f32,

    // Mono -> Binaural 2D stage offsets
    pub mono_spatial_enabled: Option<bool>,
    pub mono_src_x: f32,
    pub mono_src_y: f32,
    pub mono_head_x: f32,
    pub mono_head_y: f32,
    pub mono_head_yaw_deg: f32,
    pub mono_ear_spacing_m: f32,
    pub mono_room_amount: f32,

    // Output FX offsets & overrides
    pub denoise_enabled: Option<bool>,
    pub denoise_strength: f32,
    pub gate_enabled: Option<bool>,
    pub gate_threshold_db: f32,
    pub dehiss_enabled: Option<bool>,
    pub eq_enabled: Option<bool>,
    pub eq_low_db: f32,
    pub eq_mid_db: f32,
    pub eq_high_db: f32,
    pub eq_low_cut_hz: f32,
    pub eq_high_cut_hz: f32,
    pub deesser_enabled: Option<bool>,
    pub autotune_enabled: Option<bool>,
    pub autotune_speed: f32,
    pub autotune_mix: f32,
    pub vc_enabled: Option<bool>,
    pub vc_pitch_semi: f32,
    pub vc_formant_semi: f32,
    pub vc_robot: Option<bool>,
    pub comp_enabled: Option<bool>,
    pub comp_threshold_db: f32,
    pub comp_makeup_db: f32,
    pub exciter_enabled: Option<bool>,
    pub exciter_warmth: f32,
    pub exciter_air: f32,
    pub echo_enabled: Option<bool>,
    pub echo_wet: f32,
    pub echo_time_ms: f32,
    pub echo_feedback: f32,
    pub reverb_enabled: Option<bool>,
    pub reverb_wet: f32,
    pub reverb_room_size: f32,
    pub reverb_decay_sec: f32,
    pub limiter_enabled: Option<bool>,
    pub limiter_ceiling_db: f32,
    pub limiter_drive_db: f32,
    pub duck_enabled: Option<bool>,
    pub duck_depth_db: f32,

    // Local Music Deck offsets
    pub deck_gain_db: f32,
    pub deck_pitch_semi: f32,
    pub deck_vocal_remove: f32,
    pub deck_route_to_monitor: Option<bool>,
    pub deck_route_to_main: Option<bool>,
}

impl OscOffsets {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Combine user's base `DspParams` with live OSC offsets (clamped safely to valid ranges).
    pub fn apply_to(&self, base: &crate::state::DspParams) -> crate::state::DspParams {
        let mut p = base.clone();

        p.output_gain_db = (p.output_gain_db + self.output_gain_db).clamp(-24.0, 24.0);
        if let Some(b) = self.muted {
            p.muted = b;
        }
        if let Some(b) = self.hpf_enabled {
            p.hpf_enabled = b;
        }
        for i in 0..4 {
            p.channel_trim_db[i] = (p.channel_trim_db[i] + self.channel_trim_db[i]).clamp(-18.0, 18.0);
        }
        for i in 0..2 {
            p.output_lr_trim_db[i] =
                (p.output_lr_trim_db[i] + self.output_lr_trim_db[i]).clamp(-24.0, 12.0);
        }
        if let Some(b) = self.monitor_enabled {
            p.monitor_enabled = b;
        }
        p.monitor_gain_db = (p.monitor_gain_db + self.monitor_gain_db).clamp(-36.0, 12.0);
        if let Some(b) = self.app_capture_enabled {
            p.app_capture_enabled = b;
        }
        p.app_capture_gain_db = (p.app_capture_gain_db + self.app_capture_gain_db).clamp(-60.0, 6.0);
        p.app_pitch_semi = (p.app_pitch_semi + self.app_pitch_semi).clamp(-12.0, 12.0);
        p.app_vocal_remove = (p.app_vocal_remove + self.app_vocal_remove).clamp(0.0, 1.0);
        if let Some(b) = self.app_route_to_monitor {
            p.app_route_to_monitor = b;
        }

        // Wrap yaw/roll nicely into [-180, 180] so offset rotation feels natural
        let wrap_180 = |deg: f32| {
            let mut d = (deg + 180.0).rem_euclid(360.0) - 180.0;
            if d == -180.0 && deg > 0.0 {
                d = 180.0;
            }
            d
        };
        p.yaw_deg = wrap_180(p.yaw_deg + self.yaw_deg);
        p.pitch_deg = (p.pitch_deg + self.pitch_deg).clamp(-90.0, 90.0);
        p.roll_deg = wrap_180(p.roll_deg + self.roll_deg);
        p.stereo_angle_deg = (p.stereo_angle_deg + self.stereo_angle_deg).clamp(10.0, 180.0);
        p.directivity = (p.directivity + self.directivity).clamp(0.0, 1.0);
        p.stereo_width = (p.stereo_width + self.stereo_width).clamp(0.0, 3.0);
        p.ambi_z_suppress = (p.ambi_z_suppress + self.ambi_z_suppress).clamp(0.0, 1.0);
        if let Some(b) = self.ambi_focus_enabled {
            p.ambi_focus_enabled = b;
        }
        p.ambi_focus_az_deg = wrap_180(p.ambi_focus_az_deg + self.ambi_focus_az_deg);
        p.ambi_focus_el_deg = (p.ambi_focus_el_deg + self.ambi_focus_el_deg).clamp(-90.0, 90.0);
        p.ambi_focus_amount = (p.ambi_focus_amount + self.ambi_focus_amount).clamp(0.0, 1.0);
        if let Some(b) = self.ambi_null_enabled {
            p.ambi_null_enabled = b;
        }
        p.ambi_null_az_deg = wrap_180(p.ambi_null_az_deg + self.ambi_null_az_deg);
        p.ambi_null_el_deg = (p.ambi_null_el_deg + self.ambi_null_el_deg).clamp(-90.0, 90.0);
        p.ambi_null_depth = (p.ambi_null_depth + self.ambi_null_depth).clamp(0.0, 1.0);

        if let Some(b) = self.mono_spatial_enabled {
            p.mono_spatial_enabled = b;
        }
        p.mono_src_x = (p.mono_src_x + self.mono_src_x).clamp(-2.5, 2.5);
        p.mono_src_y = (p.mono_src_y + self.mono_src_y).clamp(-2.5, 2.5);
        p.mono_head_x = (p.mono_head_x + self.mono_head_x).clamp(-1.5, 1.5);
        p.mono_head_y = (p.mono_head_y + self.mono_head_y).clamp(-1.5, 1.5);
        p.mono_head_yaw_deg = wrap_180(p.mono_head_yaw_deg + self.mono_head_yaw_deg);
        p.mono_ear_spacing_m = (p.mono_ear_spacing_m + self.mono_ear_spacing_m).clamp(0.10, 0.36);
        p.mono_room_amount = (p.mono_room_amount + self.mono_room_amount).clamp(0.0, 1.0);

        if let Some(b) = self.denoise_enabled {
            p.denoise_enabled = b;
        }
        p.denoise_strength = (p.denoise_strength + self.denoise_strength).clamp(0.0, 1.0);
        if let Some(b) = self.gate_enabled {
            p.gate_enabled = b;
        }
        p.gate_threshold_db = (p.gate_threshold_db + self.gate_threshold_db).clamp(-80.0, -10.0);
        if let Some(b) = self.dehiss_enabled {
            p.dehiss_enabled = b;
        }
        if let Some(b) = self.eq_enabled {
            p.eq_enabled = b;
        }
        p.eq_low_db = (p.eq_low_db + self.eq_low_db).clamp(-12.0, 12.0);
        p.eq_mid_db = (p.eq_mid_db + self.eq_mid_db).clamp(-12.0, 12.0);
        p.eq_high_db = (p.eq_high_db + self.eq_high_db).clamp(-12.0, 12.0);
        p.eq_low_cut_hz = (p.eq_low_cut_hz + self.eq_low_cut_hz).clamp(20.0, 400.0);
        p.eq_high_cut_hz = (p.eq_high_cut_hz + self.eq_high_cut_hz).clamp(3000.0, 20000.0);
        if let Some(b) = self.deesser_enabled {
            p.deesser_enabled = b;
        }
        if let Some(b) = self.autotune_enabled {
            p.autotune_enabled = b;
        }
        p.autotune_speed = (p.autotune_speed + self.autotune_speed).clamp(0.0, 1.0);
        p.autotune_mix = (p.autotune_mix + self.autotune_mix).clamp(0.0, 1.0);
        if let Some(b) = self.vc_enabled {
            p.vc_enabled = b;
        }
        p.vc_pitch_semi = (p.vc_pitch_semi + self.vc_pitch_semi).clamp(-12.0, 12.0);
        p.vc_formant_semi = (p.vc_formant_semi + self.vc_formant_semi).clamp(-12.0, 12.0);
        if let Some(b) = self.vc_robot {
            p.vc_robot = b;
        }
        if let Some(b) = self.comp_enabled {
            p.comp_enabled = b;
        }
        p.comp_threshold_db = (p.comp_threshold_db + self.comp_threshold_db).clamp(-48.0, 0.0);
        p.comp_makeup_db = (p.comp_makeup_db + self.comp_makeup_db).clamp(0.0, 18.0);
        if let Some(b) = self.exciter_enabled {
            p.exciter_enabled = b;
        }
        p.exciter_warmth = (p.exciter_warmth + self.exciter_warmth).clamp(0.0, 1.0);
        p.exciter_air = (p.exciter_air + self.exciter_air).clamp(0.0, 1.0);
        if let Some(b) = self.echo_enabled {
            p.echo_enabled = b;
        }
        p.echo_wet = (p.echo_wet + self.echo_wet).clamp(0.0, 0.85);
        p.echo_time_ms = (p.echo_time_ms + self.echo_time_ms).clamp(40.0, 800.0);
        p.echo_feedback = (p.echo_feedback + self.echo_feedback).clamp(0.0, 0.82);
        if let Some(b) = self.reverb_enabled {
            p.reverb_enabled = b;
        }
        p.reverb_wet = (p.reverb_wet + self.reverb_wet).clamp(0.0, 1.0);
        p.reverb_room_size = (p.reverb_room_size + self.reverb_room_size).clamp(0.2, 1.0);
        p.reverb_decay_sec = (p.reverb_decay_sec + self.reverb_decay_sec).clamp(0.2, 8.0);
        if let Some(b) = self.limiter_enabled {
            p.limiter_enabled = b;
        }
        p.limiter_ceiling_db = (p.limiter_ceiling_db + self.limiter_ceiling_db).clamp(-12.0, -0.1);
        p.limiter_drive_db = (p.limiter_drive_db + self.limiter_drive_db).clamp(0.0, 18.0);
        if let Some(b) = self.duck_enabled {
            p.duck_enabled = b;
        }
        p.duck_depth_db = (p.duck_depth_db + self.duck_depth_db).clamp(0.0, 24.0);

        p.deck_gain_db = (p.deck_gain_db + self.deck_gain_db).clamp(-60.0, 6.0);
        p.deck_pitch_semi = (p.deck_pitch_semi + self.deck_pitch_semi).clamp(-12.0, 12.0);
        p.deck_vocal_remove = (p.deck_vocal_remove + self.deck_vocal_remove).clamp(0.0, 1.0);
        if let Some(b) = self.deck_route_to_monitor {
            p.deck_route_to_monitor = b;
        }
        if let Some(b) = self.deck_route_to_main {
            p.deck_route_to_main = b;
        }

        p
    }
}

impl Drop for OscServer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_osc_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(s.as_bytes());
        out.push(0);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }

    #[test]
    fn parses_single_float_and_bool_osc_messages() {
        let mut pkt = Vec::new();
        encode_osc_str(&mut pkt, "/ambisonic/yaw");
        encode_osc_str(&mut pkt, ",f");
        pkt.extend_from_slice(&45.5_f32.to_be_bytes());

        let msgs = parse_osc_packet(&pkt);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].addr, "/ambisonic/yaw");
        assert!((msgs[0].f32(0).unwrap() - 45.5).abs() < 1e-5);

        let mut pkt2 = Vec::new();
        encode_osc_str(&mut pkt2, "/mic/mute");
        encode_osc_str(&mut pkt2, ",T");
        let msgs2 = parse_osc_packet(&pkt2);
        assert_eq!(msgs2.len(), 1);
        assert_eq!(msgs2[0].bool(0), Some(true));
    }

    #[test]
    fn parses_osc_bundle_with_multiple_messages() {
        let mut m1 = Vec::new();
        encode_osc_str(&mut m1, "/binaural/src_xy");
        encode_osc_str(&mut m1, ",ff");
        m1.extend_from_slice(&0.8_f32.to_be_bytes());
        m1.extend_from_slice(&(-0.4_f32).to_be_bytes());

        let mut m2 = Vec::new();
        encode_osc_str(&mut m2, "/deck/brake");
        encode_osc_str(&mut m2, ",i");
        m2.extend_from_slice(&1_i32.to_be_bytes());

        let mut bundle = Vec::new();
        bundle.extend_from_slice(b"#bundle\0");
        bundle.extend_from_slice(&[0u8; 8]); // immediate timetag
        bundle.extend_from_slice(&(m1.len() as u32).to_be_bytes());
        bundle.extend_from_slice(&m1);
        bundle.extend_from_slice(&(m2.len() as u32).to_be_bytes());
        bundle.extend_from_slice(&m2);

        let msgs = parse_osc_packet(&bundle);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].addr, "/binaural/src_xy");
        assert!((msgs[0].f32(0).unwrap() - 0.8).abs() < 1e-5);
        assert!((msgs[0].f32(1).unwrap() + 0.4).abs() < 1e-5);
        assert_eq!(msgs[1].addr, "/deck/brake");
        assert!(msgs[1].is_trigger());
    }
}
