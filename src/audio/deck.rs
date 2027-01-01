//! VirtualDJ-inspired streaming local audio deck (MP3, FLAC, WAV, OGG/Vorbis, M4A/AAC)
//! with async 3-band RGB colored waveform analysis and lossless MUL / Key-Lock pitch modes.

use std::f32::consts::PI;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use rtrb::Producer;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphError;
use symphonia::core::formats::{FormatOptions, SeekMode, SeekTo};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use symphonia::core::units::Time;

/// Target sample rate pushed by the local music deck into the lock-free ring buffer.
pub const DECK_OUTPUT_SR_HZ: u32 = 48_000;
/// Waveform columns per second (~10 ms per bar -> ~96 KB for a 4-minute song).
pub const WAVEFORM_COLS_PER_SEC: f32 = 100.0;

/// Playback progression mode for the Local Music Deck.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum DeckPlayMode {
    /// Play the loaded track once and stop (no auto-advance).
    Single = 0,
    /// Loop the current track continuously.
    RepeatOne = 1,
    /// Play tracks in order and stop at the end of the list.
    #[default]
    Sequential = 2,
    /// Play tracks in order and wrap back to the first track.
    RepeatList = 3,
    /// Pick random tracks without immediate repetition.
    Shuffle = 4,
}

impl DeckPlayMode {
    pub const ALL: [DeckPlayMode; 5] = [
        DeckPlayMode::Single,
        DeckPlayMode::RepeatOne,
        DeckPlayMode::Sequential,
        DeckPlayMode::RepeatList,
        DeckPlayMode::Shuffle,
    ];

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => DeckPlayMode::Single,
            1 => DeckPlayMode::RepeatOne,
            3 => DeckPlayMode::RepeatList,
            4 => DeckPlayMode::Shuffle,
            _ => DeckPlayMode::Sequential,
        }
    }
}

/// Pitch shifting strategy for the local music deck.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum DeckPitchMode {
    /// True lossless resampling (like FL Studio `MUL` / vinyl turntable: changes pitch & tempo together).
    #[default]
    ResampleMul = 0,
    /// Keeps original song tempo while shifting pitch via 75%-overlap Stereo Phase Vocoder.
    KeyLock = 1,
}

impl DeckPitchMode {
    pub const ALL: [DeckPitchMode; 2] = [DeckPitchMode::ResampleMul, DeckPitchMode::KeyLock];

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::KeyLock,
            _ => Self::ResampleMul,
        }
    }
}

/// One 10 ms slice of the VirtualDJ-style 3-band RGB waveform (4 bytes total).
#[derive(Debug, Clone, Copy, Default)]
pub struct WaveformColumn {
    /// Normalized peak amplitude in `0..=255`.
    pub peak: u8,
    /// Low-frequency (< 250 Hz, kick/bass) color channel.
    pub r: u8,
    /// Mid-frequency (250 Hz – 2.4 kHz, vocals/melody) color channel.
    pub g: u8,
    /// High-frequency (> 2.4 kHz, hi-hats/air) color channel.
    pub b: u8,
}

/// Precomputed RGB waveform summary for a loaded track.
#[derive(Debug, Clone)]
pub struct WaveformData {
    pub cols: Vec<WaveformColumn>,
    pub duration_sec: f32,
}

/// One audio file entry shown in the VirtualDJ-style track browser.
#[derive(Debug, Clone)]
pub struct TrackEntry {
    pub path: PathBuf,
    pub artist: String,
    pub title: String,
    pub ext: String,
    pub size_bytes: u64,
}

impl TrackEntry {
    pub fn display_artist_title(&self) -> String {
        if self.artist.is_empty() {
            self.title.clone()
        } else {
            format!("{} - {}", self.artist, self.title)
        }
    }
}

/// Split common `"Artist - Title"` filenames into `(artist, title)` like VirtualDJ.
pub fn split_artist_title(stem: &str) -> (String, String) {
    for sep in [" - ", " – ", " — "] {
        if let Some((left, right)) = stem.split_once(sep) {
            let a = left.trim();
            let t = right.trim();
            if !a.is_empty() && !t.is_empty() {
                return (a.to_string(), t.to_string());
            }
        }
    }
    (String::new(), stem.trim().to_string())
}

const AUDIO_EXTS: &[&str] = &["mp3", "flac", "wav", "ogg", "m4a", "aac"];

pub fn is_supported_audio_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| AUDIO_EXTS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// Discover OS drive roots + user Music directory for the folder tree browser.
pub fn discover_root_folders() -> Vec<(String, PathBuf)> {
    let mut roots = Vec::new();

    #[cfg(target_os = "windows")]
    {
        if let Ok(profile) = std::env::var("USERPROFILE") {
            let music = PathBuf::from(&profile).join("Music");
            if music.is_dir() {
                roots.push(("Music".to_string(), music));
            }
        }
        for drive in b'A'..=b'Z' {
            let s = format!("{}:\\", drive as char);
            let p = PathBuf::from(&s);
            if p.is_dir() {
                roots.push((format!("({}:)", drive as char), p));
            }
        }
    }

    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let music = PathBuf::from(&home).join("Music");
            if music.is_dir() {
                roots.push(("Music".to_string(), music));
            }
            roots.push(("Home".to_string(), PathBuf::from(home)));
        }
        roots.push(("/".to_string(), PathBuf::from("/")));
    }

    roots
}

/// List immediate subdirectories of `dir`, sorted case-insensitively.
pub fn list_subdirectories(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| !n.starts_with('.') && !n.starts_with('$'))
                    .unwrap_or(false)
        })
        .collect();
    dirs.sort_by(|a, b| {
        a.file_name()
            .unwrap_or_default()
            .to_ascii_lowercase()
            .cmp(&b.file_name().unwrap_or_default().to_ascii_lowercase())
    });
    dirs
}

/// Open the OS file manager and highlight `path`.
pub fn reveal_in_file_manager(path: &Path) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;

        // Normalize to backslashes and strip any `\\?\` verbatim prefix that `explorer.exe` rejects.
        let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let raw = resolved.to_string_lossy();
        let clean = raw
            .strip_prefix(r"\\?\")
            .unwrap_or(&raw)
            .replace('/', "\\");
        // `explorer.exe` requires `/select,"<path>"` (NOT `"/select,<path>"`, which Rust's
        // `.arg()` produces whenever the path contains spaces and causes Explorer to fall back to Documents).
        let _ = std::process::Command::new("explorer.exe")
            .raw_arg(format!("/select,\"{clean}\""))
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open")
            .arg("-R")
            .arg(path)
            .spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(parent) = path.parent() {
            let _ = std::process::Command::new("xdg-open").arg(parent).spawn();
        }
    }
}

/// Fast non-recursive scan of audio files inside `dir`.
pub fn scan_audio_tracks(dir: &Path) -> Vec<TrackEntry> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut tracks: Vec<TrackEntry> = entries
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            if !path.is_file() || !is_supported_audio_file(&path) {
                return None;
            }
            let stem = path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let (artist, title) = split_artist_title(&stem);
            let ext = path
                .extension()
                .map(|s| s.to_string_lossy().to_ascii_uppercase())
                .unwrap_or_default();
            let size_bytes = e.metadata().map(|m| m.len()).unwrap_or(0);
            Some(TrackEntry {
                path,
                artist,
                title,
                ext,
                size_bytes,
            })
        })
        .collect();

    tracks.sort_by_key(|a| a.title.to_lowercase());
    tracks
}

/// Compute a 3-band RGB waveform summary (Red=Bass, Green=Mid, Blue=High) for `path`.
pub fn compute_rgb_waveform(path: &Path) -> Result<WaveformData, String> {
    let file = File::open(path).map_err(|e| format!("Open failed: {e}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("Probe failed: {e}"))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| "No audio track found".to_string())?;
    let track_id = track.id;
    let sr = track.codec_params.sample_rate.unwrap_or(44_100) as f32;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("Decoder init failed: {e}"))?;

    let samples_per_col = (sr / WAVEFORM_COLS_PER_SEC).round().max(64.0) as usize;
    let dt = 1.0 / sr.max(8_000.0);
    let a_low = dt / (1.0 / (2.0 * PI * 250.0) + dt);
    let a_mid = dt / (1.0 / (2.0 * PI * 2400.0) + dt);

    let mut lp_low = 0.0_f32;
    let mut lp_mid = 0.0_f32;

    let mut cols = Vec::with_capacity(24_000);
    let mut bucket_cnt = 0usize;
    let mut bucket_peak = 0.0_f32;
    let mut e_low = 0.0_f32;
    let mut e_mid = 0.0_f32;
    let mut e_high = 0.0_f32;
    let mut total_frames = 0u64;
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphError::DecodeError(_)) => continue,
            Err(_) => break,
        };

        let spec = *decoded.spec();
        let ch = spec.channels.count().max(1);
        let frames = decoded.frames();
        if sample_buf
            .as_ref()
            .is_none_or(|b| b.capacity() < frames * ch)
        {
            sample_buf = Some(SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
        }
        let sbuf = sample_buf.as_mut().unwrap();
        sbuf.copy_interleaved_ref(decoded);
        let samples = sbuf.samples();

        for frame in samples.chunks_exact(ch) {
            let mono = if ch >= 2 {
                0.5 * (frame[0] + frame[1])
            } else {
                frame[0]
            };
            let mono = if mono.is_finite() { mono } else { 0.0 };
            lp_low += a_low * (mono - lp_low);
            lp_mid += a_mid * (mono - lp_mid);
            let low = lp_low;
            let mid = lp_mid - lp_low;
            let high = mono - lp_mid;

            bucket_peak = bucket_peak.max(mono.abs());
            e_low += low * low;
            e_mid += mid * mid;
            e_high += high * high;
            bucket_cnt += 1;
            total_frames += 1;

            if bucket_cnt >= samples_per_col {
                cols.push(pack_rgb_column(bucket_peak, e_low, e_mid, e_high));
                bucket_cnt = 0;
                bucket_peak = 0.0;
                e_low = 0.0;
                e_mid = 0.0;
                e_high = 0.0;
            }
        }
    }

    if bucket_cnt > 0 {
        cols.push(pack_rgb_column(bucket_peak, e_low, e_mid, e_high));
    }

    Ok(WaveformData {
        cols,
        duration_sec: (total_frames as f32 / sr.max(1.0)).max(0.1),
    })
}

#[inline]
fn pack_rgb_column(peak: f32, e_low: f32, e_mid: f32, e_high: f32) -> WaveformColumn {
    // Boost mid/high perceptual weighting so RGB matches VirtualDJ's vibrant color palette
    let rl = e_low.sqrt() * 1.15;
    let gm = e_mid.sqrt() * 1.35;
    let bh = e_high.sqrt() * 2.40;
    let max_c = rl.max(gm).max(bh).max(1e-6);

    let r = ((rl / max_c).powf(0.85) * 255.0).clamp(25.0, 255.0) as u8;
    let g = ((gm / max_c).powf(0.85) * 255.0).clamp(25.0, 255.0) as u8;
    let b = ((bh / max_c).powf(0.85) * 255.0).clamp(25.0, 255.0) as u8;
    let p = (peak.clamp(0.0, 1.0).powf(0.75) * 255.0).round() as u8;
    WaveformColumn { peak: p, r, g, b }
}

enum DeckCommand {
    Load { path: PathBuf, auto_play: bool },
    SetPlaying(bool),
    VinylBrake { duration_sec: f32 },
    VinylSpinUp { duration_sec: f32 },
    Stop,
    SeekSec(f64),
    Shutdown,
}

/// Streaming background local music player bridged via a lock-free `rtrb::Producer`.
pub struct LocalDeckEngine {
    cmd_tx: mpsc::Sender<DeckCommand>,
    producer_slot: Arc<Mutex<Option<Producer<[f32; 2]>>>>,
    is_playing: Arc<AtomicBool>,
    is_braking: Arc<AtomicBool>,
    loop_enabled: Arc<AtomicBool>,
    mul_ratio_bits: Arc<AtomicU32>,
    flush_epoch: Arc<AtomicU32>,
    pos_ms: Arc<AtomicU64>,
    dur_ms: Arc<AtomicU64>,
    track_ended: Arc<AtomicBool>,
    waveform: Arc<Mutex<Option<Arc<WaveformData>>>>,
    waveform_gen: Arc<AtomicU64>,
    current_title: Arc<Mutex<String>>,
    current_path: Arc<Mutex<Option<PathBuf>>>,
    status: Arc<Mutex<String>>,
    worker: Option<JoinHandle<()>>,
}

impl LocalDeckEngine {
    pub fn new() -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let producer_slot: Arc<Mutex<Option<Producer<[f32; 2]>>>> = Arc::new(Mutex::new(None));
        let is_playing = Arc::new(AtomicBool::new(false));
        let is_braking = Arc::new(AtomicBool::new(false));
        let loop_enabled = Arc::new(AtomicBool::new(false));
        let mul_ratio_bits = Arc::new(AtomicU32::new(1.0_f32.to_bits()));
        let flush_epoch = Arc::new(AtomicU32::new(0));
        let pos_ms = Arc::new(AtomicU64::new(0));
        let dur_ms = Arc::new(AtomicU64::new(0));
        let track_ended = Arc::new(AtomicBool::new(false));
        let waveform = Arc::new(Mutex::new(None));
        let waveform_gen = Arc::new(AtomicU64::new(0));
        let current_title = Arc::new(Mutex::new(String::new()));
        let current_path = Arc::new(Mutex::new(None));
        let status = Arc::new(Mutex::new(String::new()));

        let prod_c = Arc::clone(&producer_slot);
        let play_c = Arc::clone(&is_playing);
        let brake_c = Arc::clone(&is_braking);
        let loop_c = Arc::clone(&loop_enabled);
        let mul_c = Arc::clone(&mul_ratio_bits);
        let flush_c = Arc::clone(&flush_epoch);
        let pos_c = Arc::clone(&pos_ms);
        let dur_c = Arc::clone(&dur_ms);
        let end_c = Arc::clone(&track_ended);
        let stat_c = Arc::clone(&status);

        let worker = thread::Builder::new()
            .name("local-music-deck".to_string())
            .spawn(move || {
                run_deck_worker(
                    cmd_rx, prod_c, play_c, brake_c, loop_c, mul_c, flush_c, pos_c, dur_c, end_c,
                    stat_c,
                );
            })
            .expect("failed to spawn local music deck thread");

        Self {
            cmd_tx,
            producer_slot,
            is_playing,
            is_braking,
            loop_enabled,
            mul_ratio_bits,
            flush_epoch,
            pos_ms,
            dur_ms,
            track_ended,
            waveform,
            waveform_gen,
            current_title,
            current_path,
            status,
            worker: Some(worker),
        }
    }

    pub fn flush_epoch(&self) -> Arc<AtomicU32> {
        Arc::clone(&self.flush_epoch)
    }

    pub fn attach_producer(&self, producer: Producer<[f32; 2]>) {
        if let Ok(mut g) = self.producer_slot.lock() {
            *g = Some(producer);
        }
    }

    pub fn detach_producer(&self) {
        if let Ok(mut g) = self.producer_slot.lock() {
            *g = None;
        }
    }

    pub fn load_and_play(&self, path: PathBuf) {
        self.load_track(path, true);
    }

    pub fn load_paused(&self, path: PathBuf) {
        self.load_track(path, false);
    }

    fn load_track(&self, path: PathBuf, auto_play: bool) {
        let title = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        if let Ok(mut g) = self.current_title.lock() {
            *g = title;
        }
        if let Ok(mut g) = self.current_path.lock() {
            *g = Some(path.clone());
        }
        if let Ok(mut g) = self.waveform.lock() {
            *g = None;
        }

        // Kick off async RGB waveform analysis on a lightweight background thread
        let gen = self.waveform_gen.fetch_add(1, Ordering::SeqCst) + 1;
        let gen_ref = Arc::clone(&self.waveform_gen);
        let wf_ref = Arc::clone(&self.waveform);
        let path_wf = path.clone();
        let _ = thread::Builder::new()
            .name("deck-waveform-scan".to_string())
            .spawn(move || {
                if let Ok(data) = compute_rgb_waveform(&path_wf) {
                    if gen_ref.load(Ordering::SeqCst) == gen {
                        if let Ok(mut g) = wf_ref.lock() {
                            *g = Some(Arc::new(data));
                        }
                    }
                }
            });

        let _ = self.cmd_tx.send(DeckCommand::Load { path, auto_play });
    }

    pub fn toggle_play_pause(&self) {
        let next = !self.is_playing.load(Ordering::Relaxed);
        let _ = self.cmd_tx.send(DeckCommand::SetPlaying(next));
    }

    pub fn stop(&self) {
        let _ = self.cmd_tx.send(DeckCommand::Stop);
    }

    /// Trigger a DJ turntable Vinyl Brake (smooth pitch+tempo spin-down to pause).
    pub fn trigger_vinyl_brake(&self, duration_sec: f32) {
        if self.is_playing.load(Ordering::Relaxed) {
            let _ = self.cmd_tx.send(DeckCommand::VinylBrake {
                duration_sec: duration_sec.clamp(0.2, 4.0),
            });
        }
    }

    /// Trigger a DJ turntable Spin-Up (smooth pitch+tempo acceleration from 0x to normal speed).
    pub fn trigger_vinyl_spin_up(&self, duration_sec: f32) {
        if !self.is_playing.load(Ordering::Relaxed) {
            let _ = self.cmd_tx.send(DeckCommand::VinylSpinUp {
                duration_sec: duration_sec.clamp(0.2, 4.0),
            });
        }
    }

    pub fn is_braking(&self) -> bool {
        self.is_braking.load(Ordering::Relaxed)
    }

    pub fn seek_fraction(&self, frac: f32) {
        let dur_sec = self.duration_sec() as f64;
        if dur_sec > 0.1 {
            let target = (frac.clamp(0.0, 0.999) as f64) * dur_sec;
            let _ = self.cmd_tx.send(DeckCommand::SeekSec(target));
        }
    }

    pub fn set_loop(&self, enabled: bool) {
        self.loop_enabled.store(enabled, Ordering::Relaxed);
    }

    /// Set true resampling speed/pitch multiplier (`1.0` in Key-Lock mode, `2^(semi/12)` in MUL mode).
    pub fn set_mul_ratio(&self, ratio: f32) {
        self.mul_ratio_bits
            .store(ratio.clamp(0.5, 2.0).to_bits(), Ordering::Relaxed);
    }

    pub fn is_playing(&self) -> bool {
        self.is_playing.load(Ordering::Relaxed)
    }

    pub fn position_sec(&self) -> f32 {
        self.pos_ms.load(Ordering::Relaxed) as f32 * 0.001
    }

    pub fn duration_sec(&self) -> f32 {
        self.dur_ms.load(Ordering::Relaxed) as f32 * 0.001
    }

    pub fn take_track_ended(&self) -> bool {
        self.track_ended.swap(false, Ordering::Relaxed)
    }

    pub fn waveform(&self) -> Option<Arc<WaveformData>> {
        self.waveform.lock().ok().and_then(|g| g.clone())
    }

    pub fn current_title(&self) -> String {
        self.current_title
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn current_path(&self) -> Option<PathBuf> {
        self.current_path.lock().ok().and_then(|g| g.clone())
    }

    pub fn status_text(&self) -> String {
        self.status.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

impl Default for LocalDeckEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for LocalDeckEngine {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(DeckCommand::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

struct OpenedTrack {
    format: Box<dyn symphonia::core::formats::FormatReader>,
    decoder: Box<dyn symphonia::core::codecs::Decoder>,
    track_id: u32,
    src_sr: f64,
    duration_sec: f64,
    decoded_frames: Vec<[f32; 2]>,
    read_pos: f64,
    played_src_frames: f64,
    sample_buf: Option<SampleBuffer<f32>>,
}

impl OpenedTrack {
    fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("Open failed: {e}"))?;
        let mss = MediaSourceStream::new(Box::new(file), Default::default());
        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }
        let probed = symphonia::default::get_probe()
            .format(
                &hint,
                mss,
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .map_err(|e| format!("Unsupported format: {e}"))?;

        let format = probed.format;
        let track = format
            .default_track()
            .ok_or_else(|| "No audio track found".to_string())?;
        let track_id = track.id;
        let src_sr = track.codec_params.sample_rate.unwrap_or(44_100) as f64;
        let duration_sec = track
            .codec_params
            .n_frames
            .map(|n| n as f64 / src_sr.max(1.0))
            .unwrap_or(0.0);

        let decoder = symphonia::default::get_codecs()
            .make(&track.codec_params, &DecoderOptions::default())
            .map_err(|e| format!("Codec error: {e}"))?;

        Ok(Self {
            format,
            decoder,
            track_id,
            src_sr,
            duration_sec,
            decoded_frames: Vec::with_capacity(4096),
            read_pos: 0.0,
            played_src_frames: 0.0,
            sample_buf: None,
        })
    }

    fn seek_sec(&mut self, sec: f64) {
        let sec = sec.max(0.0);
        let whole = sec.floor() as u64;
        let frac = sec - whole as f64;
        if self
            .format
            .seek(
                SeekMode::Coarse,
                SeekTo::Time {
                    time: Time::new(whole, frac),
                    track_id: Some(self.track_id),
                },
            )
            .is_ok()
        {
            self.decoder.reset();
            self.decoded_frames.clear();
            self.read_pos = 0.0;
            self.played_src_frames = sec * self.src_sr;
        }
    }

    /// Decode next packet into `decoded_frames`. Returns `false` on EOF.
    fn decode_next_packet(&mut self) -> bool {
        // Trim already-consumed prefix while keeping 2 lookahead frames for interpolation
        let consumed = self.read_pos.floor() as usize;
        if consumed > 0 && consumed <= self.decoded_frames.len() {
            self.decoded_frames.drain(0..consumed);
            self.read_pos -= consumed as f64;
        }

        loop {
            let packet = match self.format.next_packet() {
                Ok(p) => p,
                Err(_) => return false,
            };
            if packet.track_id() != self.track_id {
                continue;
            }
            let decoded = match self.decoder.decode(&packet) {
                Ok(d) => d,
                Err(SymphError::DecodeError(_)) => continue,
                Err(_) => return false,
            };
            let spec = *decoded.spec();
            if spec.rate > 0 {
                self.src_sr = spec.rate as f64;
            }
            let ch = spec.channels.count().max(1);
            let frames = decoded.frames();
            if self
                .sample_buf
                .as_ref()
                .is_none_or(|b| b.capacity() < frames * ch)
            {
                self.sample_buf = Some(SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
            }
            let sbuf = self.sample_buf.as_mut().unwrap();
            sbuf.copy_interleaved_ref(decoded);
            let samples = sbuf.samples();
            for frame in samples.chunks_exact(ch) {
                let l = if frame[0].is_finite() { frame[0] } else { 0.0 };
                let r = if ch >= 2 {
                    if frame[1].is_finite() { frame[1] } else { 0.0 }
                } else {
                    l
                };
                self.decoded_frames.push([l, r]);
            }
            return true;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RampMode {
    None,
    BrakeDown,
    SpinUp,
}

#[allow(clippy::too_many_arguments)]
fn run_deck_worker(
    cmd_rx: mpsc::Receiver<DeckCommand>,
    producer_slot: Arc<Mutex<Option<Producer<[f32; 2]>>>>,
    is_playing: Arc<AtomicBool>,
    is_braking: Arc<AtomicBool>,
    loop_enabled: Arc<AtomicBool>,
    mul_ratio_bits: Arc<AtomicU32>,
    flush_epoch: Arc<AtomicU32>,
    pos_ms: Arc<AtomicU64>,
    dur_ms: Arc<AtomicU64>,
    track_ended: Arc<AtomicBool>,
    status: Arc<Mutex<String>>,
) {
    let mut track: Option<OpenedTrack> = None;
    let mut playing = false;
    let mut ramp_mode = RampMode::None;
    let mut ramp_frames_done: u32 = 0;
    let mut ramp_total_frames: u32 = (DECK_OUTPUT_SR_HZ as f32 * 1.15) as u32;

    loop {
        // Drain all pending UI commands without blocking when playing
        let recv_res = if playing {
            cmd_rx.try_recv().ok()
        } else {
            match cmd_rx.recv_timeout(Duration::from_millis(25)) {
                Ok(c) => Some(c),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        };

        if let Some(cmd) = recv_res {
            match cmd {
                DeckCommand::Shutdown => break,
                DeckCommand::Load { path, auto_play } => match OpenedTrack::open(&path) {
                    Ok(t) => {
                        flush_epoch.fetch_add(1, Ordering::Release);
                        dur_ms.store((t.duration_sec * 1000.0).round() as u64, Ordering::Relaxed);
                        pos_ms.store(0, Ordering::Relaxed);
                        track_ended.store(false, Ordering::Relaxed);
                        track = Some(t);
                        playing = auto_play;
                        ramp_mode = RampMode::None;
                        ramp_frames_done = 0;
                        is_playing.store(auto_play, Ordering::Relaxed);
                        is_braking.store(false, Ordering::Relaxed);
                        if let Ok(mut g) = status.lock() {
                            g.clear();
                        }
                    }
                    Err(e) => {
                        playing = false;
                        ramp_mode = RampMode::None;
                        is_playing.store(false, Ordering::Relaxed);
                        is_braking.store(false, Ordering::Relaxed);
                        if let Ok(mut g) = status.lock() {
                            *g = e;
                        }
                    }
                },
                DeckCommand::SetPlaying(p) => {
                    if track.is_some() {
                        playing = p;
                        ramp_mode = RampMode::None;
                        ramp_frames_done = 0;
                        is_playing.store(p, Ordering::Relaxed);
                        is_braking.store(false, Ordering::Relaxed);
                    }
                }
                DeckCommand::VinylBrake { duration_sec } => {
                    if playing && track.is_some() {
                        ramp_mode = RampMode::BrakeDown;
                        ramp_frames_done = 0;
                        ramp_total_frames =
                            ((DECK_OUTPUT_SR_HZ as f32) * duration_sec.clamp(0.2, 4.0)).round()
                                as u32;
                        is_braking.store(true, Ordering::Relaxed);
                    }
                }
                DeckCommand::VinylSpinUp { duration_sec } => {
                    if !playing && track.is_some() {
                        playing = true;
                        ramp_mode = RampMode::SpinUp;
                        ramp_frames_done = 0;
                        ramp_total_frames =
                            ((DECK_OUTPUT_SR_HZ as f32) * duration_sec.clamp(0.2, 4.0)).round()
                                as u32;
                        is_playing.store(true, Ordering::Relaxed);
                        is_braking.store(true, Ordering::Relaxed);
                    }
                }
                DeckCommand::Stop => {
                    playing = false;
                    ramp_mode = RampMode::None;
                    ramp_frames_done = 0;
                    is_playing.store(false, Ordering::Relaxed);
                    is_braking.store(false, Ordering::Relaxed);
                    flush_epoch.fetch_add(1, Ordering::Release);
                    if let Some(t) = track.as_mut() {
                        t.seek_sec(0.0);
                    }
                    pos_ms.store(0, Ordering::Relaxed);
                }
                DeckCommand::SeekSec(sec) => {
                    ramp_mode = RampMode::None;
                    ramp_frames_done = 0;
                    is_braking.store(false, Ordering::Relaxed);
                    flush_epoch.fetch_add(1, Ordering::Release);
                    if let Some(t) = track.as_mut() {
                        t.seek_sec(sec);
                        pos_ms.store((sec * 1000.0).round() as u64, Ordering::Relaxed);
                    }
                }
            }
            continue;
        }

        if !playing {
            continue;
        }

        let Some(t) = track.as_mut() else {
            playing = false;
            ramp_mode = RampMode::None;
            is_playing.store(false, Ordering::Relaxed);
            is_braking.store(false, Ordering::Relaxed);
            continue;
        };

        // Keep ring buffer topped up to ~2048 frames (~42 ms) for zero underruns + snappy seek/pause
        let mut pushed_any = false;
        let mut buffered_after = 0usize;
        let mul = f32::from_bits(mul_ratio_bits.load(Ordering::Relaxed)).clamp(0.5, 2.0) as f64;
        let base_step = (t.src_sr / DECK_OUTPUT_SR_HZ as f64) * mul;
        let mut last_step = base_step;

        if let Ok(mut guard) = producer_slot.lock() {
            if let Some(prod) = guard.as_mut() {
                let free = prod.slots();
                let cap = prod.buffer().capacity();
                let filled = cap.saturating_sub(free);
                let to_push = 2048usize.saturating_sub(filled).min(free).min(512);
                let mut pushed = 0usize;

                for _ in 0..to_push {
                    while (t.read_pos.floor() as usize) + 2 >= t.decoded_frames.len() {
                        if !t.decode_next_packet() {
                            if loop_enabled.load(Ordering::Relaxed) {
                                t.seek_sec(0.0);
                                if !t.decode_next_packet() {
                                    playing = false;
                                    ramp_mode = RampMode::None;
                                    is_playing.store(false, Ordering::Relaxed);
                                    is_braking.store(false, Ordering::Relaxed);
                                    break;
                                }
                            } else {
                                playing = false;
                                ramp_mode = RampMode::None;
                                is_playing.store(false, Ordering::Relaxed);
                                is_braking.store(false, Ordering::Relaxed);
                                track_ended.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                    }
                    if !playing || (t.read_pos.floor() as usize) + 1 >= t.decoded_frames.len() {
                        break;
                    }

                    // Turntable vinyl-brake (1 -> 0) & spin-up (0 -> 1) curves
                    let (step, gain) = match ramp_mode {
                        RampMode::BrakeDown => {
                            let total = ramp_total_frames.max(1) as f32;
                            let p = (ramp_frames_done as f32 / total).clamp(0.0, 1.0);
                            let speed_mult = ((1.0 - p) * (1.0 - p)) as f64;
                            let fade = if p > 0.86 {
                                ((1.0 - p) / 0.14).clamp(0.0, 1.0)
                            } else {
                                1.0
                            };
                            ramp_frames_done += 1;
                            if ramp_frames_done >= ramp_total_frames {
                                playing = false;
                                ramp_mode = RampMode::None;
                                is_playing.store(false, Ordering::Relaxed);
                                is_braking.store(false, Ordering::Relaxed);
                            }
                            (base_step * speed_mult, fade)
                        }
                        RampMode::SpinUp => {
                            let total = ramp_total_frames.max(1) as f32;
                            let p = (ramp_frames_done as f32 / total).clamp(0.0, 1.0);
                            // Ease-out motor torque curve: rises smoothly from 0.0 -> 1.0
                            let inv = 1.0 - p;
                            let speed_mult = (1.0 - inv * inv) as f64;
                            let fade = if p < 0.06 {
                                (p / 0.06).clamp(0.0, 1.0)
                            } else {
                                1.0
                            };
                            ramp_frames_done += 1;
                            if ramp_frames_done >= ramp_total_frames {
                                ramp_mode = RampMode::None;
                                is_braking.store(false, Ordering::Relaxed);
                            }
                            (base_step * speed_mult, fade)
                        }
                        RampMode::None => (base_step, 1.0),
                    };
                    last_step = step;

                    let idx = t.read_pos.floor() as usize;
                    let frac = (t.read_pos - idx as f64) as f32;
                    let a = t.decoded_frames[idx];
                    let b = t.decoded_frames[idx + 1];
                    let sample = [
                        (a[0] + (b[0] - a[0]) * frac) * gain,
                        (a[1] + (b[1] - a[1]) * frac) * gain,
                    ];
                    if prod.push(sample).is_err() {
                        break;
                    }
                    t.read_pos += step;
                    t.played_src_frames += step;
                    pushed += 1;
                    pushed_any = true;
                    if !playing {
                        break;
                    }
                }
                buffered_after = filled + pushed;
            }
        }

        // Report heard playhead position (subtract queued ring buffer latency)
        let queued_src_frames = (buffered_after as f64) * last_step;
        let heard_src_frames = (t.played_src_frames - queued_src_frames).max(0.0);
        let cur_sec = heard_src_frames / t.src_sr.max(1.0);
        pos_ms.store((cur_sec * 1000.0).round() as u64, Ordering::Relaxed);
        if t.duration_sec <= 0.1 && cur_sec > 0.1 {
            dur_ms.store((cur_sec * 1000.0).round() as u64, Ordering::Relaxed);
        }

        if !pushed_any {
            thread::sleep(Duration::from_millis(4));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb_column_colors_bass_red_and_treble_blue() {
        let bass = pack_rgb_column(0.8, 1.0, 0.01, 0.01);
        assert!(bass.r > bass.g && bass.r > bass.b);

        let treble = pack_rgb_column(0.6, 0.01, 0.01, 1.0);
        assert!(treble.b > treble.r && treble.b > treble.g);
    }

    #[test]
    fn supported_audio_extensions_match_common_formats() {
        assert!(is_supported_audio_file(Path::new("song.mp3")));
        assert!(is_supported_audio_file(Path::new("track.FLAC")));
        assert!(is_supported_audio_file(Path::new("clip.wav")));
        assert!(!is_supported_audio_file(Path::new("notes.txt")));
    }

    #[test]
    fn split_artist_title_parses_standard_dash_separator() {
        assert_eq!(
            split_artist_title("VESK GREEN 青菜 - 鬼新娘"),
            ("VESK GREEN 青菜".to_string(), "鬼新娘".to_string())
        );
        assert_eq!(
            split_artist_title("SoloTrackName"),
            (String::new(), "SoloTrackName".to_string())
        );
    }
}
