pub mod deck;
pub mod process_loopback;

use std::sync::Arc;
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SampleRate, SizedSample, Stream, StreamConfig};
use rtrb::{Consumer, Producer, RingBuffer};

use crate::audio::deck::{DeckPitchMode, LocalDeckEngine};
use crate::audio::process_loopback::{
    enumerate_audio_windows, AppWindowInfo, ProcessLoopbackCapture, PROCESS_LOOPBACK_SR_HZ,
};
use crate::dsp::{db_to_linear, soft_limit, DspProcessor};
use crate::state::{AtomicDspParams, AtomicTelemetry, InputMode};

/// Input audio driver backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AudioBackend {
    /// Default OS host (WASAPI on Windows, CoreAudio on macOS, ALSA on Linux).
    #[default]
    Wasapi,
    /// Steinberg ASIO driver on Windows (direct hardware access, bypasses Windows mixer).
    #[cfg(target_os = "windows")]
    Asio,
}

impl AudioBackend {
    pub fn code(self) -> &'static str {
        match self {
            Self::Wasapi => "wasapi",
            #[cfg(target_os = "windows")]
            Self::Asio => "asio",
        }
    }

    pub fn from_code(code: &str) -> Self {
        match code.trim().to_ascii_lowercase().as_str() {
            #[cfg(target_os = "windows")]
            "asio" => Self::Asio,
            _ => Self::Wasapi,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Wasapi => {
                #[cfg(target_os = "windows")]
                {
                    "WASAPI"
                }
                #[cfg(target_os = "macos")]
                {
                    "CoreAudio"
                }
                #[cfg(not(any(target_os = "windows", target_os = "macos")))]
                {
                    "ALSA / PipeWire"
                }
            }
            #[cfg(target_os = "windows")]
            Self::Asio => "ASIO (Direct)",
        }
    }

    pub fn all() -> &'static [AudioBackend] {
        #[cfg(target_os = "windows")]
        {
            &[AudioBackend::Wasapi, AudioBackend::Asio]
        }
        #[cfg(not(target_os = "windows"))]
        {
            &[AudioBackend::Wasapi]
        }
    }
}

/// Summary of an audio endpoint discovered via `cpal`.
#[derive(Debug, Clone)]
pub struct AudioDeviceInfo {
    pub name: String,
    pub max_channels: u16,
    pub is_recommended: bool,
}

struct ActiveStreams {
    _input: Stream,
    _output: Stream,
    _monitor: Option<Stream>,
    _deck_output: Option<Stream>,
}

/// Configurable internal ring-buffer headroom for trading latency vs. high-load underrun immunity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AudioBufferMode {
    /// ~16 ms target cushion (snappiest monitoring when CPU load is light).
    LowLatency = 0,
    /// ~28 ms target cushion (recommended default for streaming & everyday use).
    #[default]
    Balanced = 1,
    /// ~45 ms target cushion (rock-solid anti-pop headroom during heavy gaming / OBS encoding).
    HighLoad = 2,
}

impl AudioBufferMode {
    pub const ALL: [AudioBufferMode; 3] = [
        AudioBufferMode::LowLatency,
        AudioBufferMode::Balanced,
        AudioBufferMode::HighLoad,
    ];

    pub fn code(self) -> &'static str {
        match self {
            AudioBufferMode::LowLatency => "low",
            AudioBufferMode::Balanced => "balanced",
            AudioBufferMode::HighLoad => "high_load",
        }
    }

    pub fn from_code(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "low" | "low_latency" => AudioBufferMode::LowLatency,
            "high" | "high_load" => AudioBufferMode::HighLoad,
            _ => AudioBufferMode::Balanced,
        }
    }

    pub fn target_ms(self) -> usize {
        match self {
            AudioBufferMode::LowLatency => 16,
            AudioBufferMode::Balanced => 28,
            AudioBufferMode::HighLoad => 45,
        }
    }

    pub fn high_water_ms(self) -> usize {
        match self {
            AudioBufferMode::LowLatency => 75,
            AudioBufferMode::Balanced => 115,
            AudioBufferMode::HighLoad => 165,
        }
    }

    pub fn target_frames(self, sr_hz: u32) -> usize {
        ((sr_hz as usize) * self.target_ms() / 1000).clamp(192, 16_384)
    }

    pub fn high_water_frames(self, sr_hz: u32) -> usize {
        ((sr_hz as usize) * self.high_water_ms() / 1000).clamp(1024, 32_768)
    }

    pub fn ring_capacity(self, sr_hz: u32) -> usize {
        let needed = ((sr_hz as usize) * (self.high_water_ms() + 40) / 1000).max(4096);
        needed.next_power_of_two().clamp(4096, 65_536)
    }
}

/// Promote the current OS audio callback thread to Windows MMCSS "Pro Audio" real-time priority
/// (once per thread, zero allocations on subsequent callbacks). Prevents OS scheduler preemptions
/// and buffer underrun pops when CPU load spikes during gaming, OBS encoding, or compiling.
#[inline]
fn ensure_realtime_audio_thread() {
    #[cfg(target_os = "windows")]
    {
        use std::cell::Cell;
        thread_local! {
            static PROMOTED: Cell<bool> = const { Cell::new(false) };
        }
        PROMOTED.with(|flag| {
            if flag.get() {
                return;
            }
            flag.set(true);
            promote_win32_pro_audio();
        });
    }
}

#[cfg(target_os = "windows")]
fn promote_win32_pro_audio() {
    use std::ffi::c_void;

    type HModule = *mut c_void;
    type Handle = *mut c_void;
    type AvSetMmThreadCharacteristicsWFn =
        unsafe extern "system" fn(*const u16, *mut u32) -> Handle;
    type AvSetMmThreadPriorityFn = unsafe extern "system" fn(Handle, i32) -> i32;

    const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;
    const AVRT_PRIORITY_CRITICAL: i32 = 2;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const i8) -> HModule;
        fn GetProcAddress(module: HModule, name: *const i8) -> *const c_void;
        fn GetCurrentThread() -> Handle;
        fn SetThreadPriority(thread: Handle, priority: i32) -> i32;
    }

    // SAFETY: Standard Win32 MMCSS + thread priority calls on the current audio thread.
    unsafe {
        let mut mmcss_ok = false;
        let avrt = LoadLibraryA(c"avrt.dll".as_ptr());
        if !avrt.is_null() {
            let p_set = GetProcAddress(avrt, c"AvSetMmThreadCharacteristicsW".as_ptr());
            if !p_set.is_null() {
                let set_fn: AvSetMmThreadCharacteristicsWFn = std::mem::transmute(p_set);
                // UTF-16 "Pro Audio\0"
                let task_name: [u16; 10] = [
                    b'P' as u16,
                    b'r' as u16,
                    b'o' as u16,
                    b' ' as u16,
                    b'A' as u16,
                    b'u' as u16,
                    b'd' as u16,
                    b'i' as u16,
                    b'o' as u16,
                    0,
                ];
                let mut task_idx: u32 = 0;
                let h = set_fn(task_name.as_ptr(), &mut task_idx);
                if !h.is_null() {
                    mmcss_ok = true;
                    let p_prio = GetProcAddress(avrt, c"AvSetMmThreadPriority".as_ptr());
                    if !p_prio.is_null() {
                        let prio_fn: AvSetMmThreadPriorityFn = std::mem::transmute(p_prio);
                        let _ = prio_fn(h, AVRT_PRIORITY_CRITICAL);
                    }
                }
            }
        }
        if !mmcss_ok {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
        }
    }
}

/// Manages host device enumeration and the real-time 4ch A-format -> 2ch Stereo (+ optional Monitor) bridge.
pub struct AudioEngine {
    pub backend: AudioBackend,
    pub buffer_mode: AudioBufferMode,
    pub input_devices: Vec<AudioDeviceInfo>,
    pub output_devices: Vec<AudioDeviceInfo>,
    pub selected_input: Option<usize>,
    pub selected_output: Option<usize>,
    pub selected_monitor: Option<usize>,
    /// Optional dedicated output device for the Local Music Deck (`None` = Follow Monitor Output).
    pub selected_deck_output: Option<usize>,
    pub app_windows: Vec<AppWindowInfo>,
    pub selected_app_pid: Option<u32>,
    pub deck: LocalDeckEngine,
    pub is_running: bool,
    pub monitor_active: bool,
    pub active_sample_rate: u32,
    pub status_message: String,
    streams: Option<ActiveStreams>,
    app_capture: Option<ProcessLoopbackCapture>,
    idle_app_producer: Option<Producer<[f32; 2]>>,
    last_in_ticks: u64,
    last_out_ticks: u64,
    last_progress_time: Instant,
    last_recover_attempt: Instant,
    recover_count: u32,
}

impl AudioEngine {
    pub fn new(backend: AudioBackend) -> Self {
        let now = Instant::now();
        let mut engine = Self {
            backend,
            buffer_mode: AudioBufferMode::default(),
            input_devices: Vec::new(),
            output_devices: Vec::new(),
            selected_input: None,
            selected_output: None,
            selected_monitor: None,
            selected_deck_output: None,
            app_windows: Vec::new(),
            selected_app_pid: None,
            deck: LocalDeckEngine::new(),
            is_running: false,
            monitor_active: false,
            active_sample_rate: 48_000,
            status_message: "Idle — select 4ch Input & VB-CABLE Output, then click Start".to_string(),
            streams: None,
            app_capture: None,
            idle_app_producer: None,
            last_in_ticks: 0,
            last_out_ticks: 0,
            last_progress_time: now,
            last_recover_attempt: now,
            recover_count: 0,
        };
        engine.refresh_devices();
        engine.refresh_app_windows();
        engine
    }

    pub fn refresh_app_windows(&mut self) {
        self.app_windows = enumerate_audio_windows();
        if let Some(pid) = self.selected_app_pid {
            if !self.app_windows.iter().any(|w| w.pid == pid) {
                self.selected_app_pid = None;
            }
        }
    }

    pub fn app_capture_status(&self) -> Option<String> {
        self.app_capture.as_ref().map(|c| c.status_text())
    }

    /// Synchronize live Process Loopback capture with UI toggle & selected window PID
    /// without restarting the main microphone/ASIO audio stream.
    pub fn sync_app_capture(&mut self, enabled: bool) {
        let want_pid = if self.is_running && enabled {
            self.selected_app_pid
        } else {
            None
        };

        let cur_pid = self.app_capture.as_ref().map(|c| c.target_pid);
        if cur_pid == want_pid {
            return;
        }

        // Stop any previous capture and reclaim its lock-free producer
        if let Some(cap) = self.app_capture.take() {
            let prod = cap.stop();
            self.idle_app_producer = Some(prod);
        }

        // Start capture for the new target PID if requested
        if let Some(pid) = want_pid {
            if let Some(prod) = self.idle_app_producer.take() {
                self.app_capture = Some(ProcessLoopbackCapture::start(pid, prod));
            }
        }
    }

    pub fn set_backend(&mut self, backend: AudioBackend) {
        if self.backend != backend {
            self.stop();
            self.backend = backend;
            self.refresh_devices();
        }
    }

    /// Open the native ASIO driver's Control Panel dialog (e.g. ZOOM AMS-44 ASIO / ASIO4ALL).
    #[cfg(target_os = "windows")]
    pub fn open_asio_control_panel(&mut self) {
        use std::sync::atomic::{AtomicBool, Ordering};
        use windows::Win32::System::Com::{
            CoInitializeEx, CoUninitialize, COINIT_APARTMENTTHREADED,
        };

        unsafe extern "C" {
            fn ASIOControlPanel() -> i32;
        }

        static PANEL_OPENING: AtomicBool = AtomicBool::new(false);

        if self.backend != AudioBackend::Asio {
            return;
        }
        if PANEL_OPENING.swap(true, Ordering::SeqCst) {
            return;
        }

        let is_running = self.is_running;
        let selected_name = self
            .selected_input
            .and_then(|i| self.input_devices.get(i))
            .map(|d| d.name.clone());

        if !is_running && selected_name.is_none() {
            PANEL_OPENING.store(false, Ordering::SeqCst);
            self.status_message = "Select an ASIO device first".to_string();
            return;
        }

        std::thread::Builder::new()
            .name("asio-control-panel".to_string())
            .spawn(move || {
                unsafe {
                    let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
                }

                // If stream is already running, the driver is loaded globally in `theAsioDriver`.
                // Otherwise load the selected ASIO device temporarily for the duration of the dialog.
                let _temp_dev = if !is_running {
                    selected_name.and_then(|name| {
                        let host = cpal::host_from_id(cpal::HostId::Asio).ok()?;
                        let mut devs = host.input_devices().ok()?;
                        devs.find(|d| d.name().ok().as_deref() == Some(name.as_str()))
                    })
                } else {
                    None
                };

                unsafe {
                    let _ = ASIOControlPanel();
                }

                drop(_temp_dev);
                unsafe {
                    CoUninitialize();
                }
                PANEL_OPENING.store(false, Ordering::SeqCst);
            })
            .ok();
    }

    fn input_host(&self) -> Result<cpal::Host, String> {
        match self.backend {
            AudioBackend::Wasapi => Ok(cpal::default_host()),
            #[cfg(target_os = "windows")]
            AudioBackend::Asio => cpal::host_from_id(cpal::HostId::Asio)
                .map_err(|e| format!("ASIO host unavailable: {e}")),
        }
    }

    /// Enumerate input devices from the selected backend (WASAPI or ASIO)
    /// and output devices from the OS default host (WASAPI, where VB-CABLE lives).
    ///
    /// Note: Device handles are intentionally NOT retained across enumeration because
    /// Steinberg ASIO only allows one loaded driver instance per process at a time.
    pub fn refresh_devices(&mut self) {
        self.input_devices.clear();
        self.output_devices.clear();
        self.selected_input = None;
        self.selected_output = None;
        self.selected_monitor = None;

        match self.input_host() {
            Ok(in_host) => {
                #[cfg(target_os = "windows")]
                let is_asio = self.backend == AudioBackend::Asio;
                #[cfg(not(target_os = "windows"))]
                let is_asio = false;

                if is_asio {
                    // Iterate all registered ASIO drivers and drop each handle immediately
                    // so the next ASIO driver can be queried without DriverAlreadyLoaded errors.
                    if let Ok(devs) = in_host.devices() {
                        for dev in devs {
                            let name = dev.name().unwrap_or_else(|_| "Unknown ASIO".to_string());
                            let max_channels = dev
                                .supported_input_configs()
                                .ok()
                                .and_then(|cfgs| cfgs.map(|c| c.channels()).max())
                                .unwrap_or(0);
                            let lower = name.to_ascii_lowercase();
                            let is_recommended = lower.contains("ams-44")
                                || lower.contains("zoom")
                                || max_channels >= 4;
                            self.input_devices.push(AudioDeviceInfo {
                                name,
                                max_channels,
                                is_recommended,
                            });
                            drop(dev);
                        }
                    }
                } else if let Ok(inputs) = in_host.input_devices() {
                    for dev in inputs {
                        let name = dev.name().unwrap_or_else(|_| "Unknown Input".to_string());
                        let max_channels = dev
                            .supported_input_configs()
                            .ok()
                            .and_then(|cfgs| cfgs.map(|c| c.channels()).max())
                            .unwrap_or(0);
                        let lower = name.to_ascii_lowercase();
                        let is_recommended =
                            max_channels >= 4 || lower.contains("ams-44") || lower.contains("zoom");
                        self.input_devices.push(AudioDeviceInfo {
                            name,
                            max_channels,
                            is_recommended,
                        });
                    }
                }
            }
            Err(err) => {
                self.status_message = err;
            }
        }

        // Virtual mic output (VB-CABLE) always lives on the OS default host (WASAPI on Windows)
        let out_host = cpal::default_host();
        if let Ok(outputs) = out_host.output_devices() {
            for dev in outputs {
                let name = dev.name().unwrap_or_else(|_| "Unknown Output".to_string());
                let max_channels = dev
                    .supported_output_configs()
                    .ok()
                    .and_then(|cfgs| cfgs.map(|c| c.channels()).max())
                    .unwrap_or(0);
                let lower = name.to_ascii_lowercase();
                let is_recommended = lower.contains("cable input")
                    || lower.contains("vb-audio")
                    || lower.contains("blackhole")
                    || lower.contains("virtual");
                self.output_devices.push(AudioDeviceInfo {
                    name,
                    max_channels,
                    is_recommended,
                });
            }
        }

        self.selected_input = self
            .input_devices
            .iter()
            .position(|d| d.is_recommended)
            .or_else(|| (!self.input_devices.is_empty()).then_some(0));

        self.selected_output = self
            .output_devices
            .iter()
            .position(|d| d.is_recommended)
            .or_else(|| (!self.output_devices.is_empty()).then_some(0));

        self.selected_monitor = self
            .output_devices
            .iter()
            .enumerate()
            .find(|(idx, d)| Some(*idx) != self.selected_output && !d.is_recommended)
            .map(|(idx, _)| idx)
            .or(self.selected_output);
    }

    /// Restore previously saved input/output/monitor device selections by device name.
    pub fn apply_saved_devices(
        &mut self,
        input_name: Option<&str>,
        output_name: Option<&str>,
        monitor_name: Option<&str>,
    ) {
        if let Some(name) = input_name {
            if let Some(idx) = self.input_devices.iter().position(|d| d.name == name) {
                self.selected_input = Some(idx);
            }
        }
        if let Some(name) = output_name {
            if let Some(idx) = self.output_devices.iter().position(|d| d.name == name) {
                self.selected_output = Some(idx);
            }
        }
        if let Some(name) = monitor_name {
            if name.is_empty() {
                self.selected_monitor = None;
            } else if let Some(idx) = self.output_devices.iter().position(|d| d.name == name) {
                self.selected_monitor = Some(idx);
            }
        }
    }

    pub fn stop(&mut self) {
        if let Some(cap) = self.app_capture.take() {
            let _ = cap.stop();
        }
        self.deck.detach_producer();
        self.idle_app_producer = None;
        self.streams = None;
        self.is_running = false;
        self.monitor_active = false;
        self.status_message = "Stopped".to_string();
    }

    pub fn start(
        &mut self,
        params: Arc<AtomicDspParams>,
        telemetry: Arc<AtomicTelemetry>,
    ) -> Result<(), String> {
        self.stop();
        telemetry.reset();

        let in_idx = self
            .selected_input
            .ok_or_else(|| "No input device selected".to_string())?;
        let out_idx = self
            .selected_output
            .ok_or_else(|| "No output device selected".to_string())?;

        let in_name = self
            .input_devices
            .get(in_idx)
            .map(|d| d.name.clone())
            .ok_or_else(|| "Invalid input device index".to_string())?;
        let out_name = self
            .output_devices
            .get(out_idx)
            .map(|d| d.name.clone())
            .ok_or_else(|| "Invalid output device index".to_string())?;

        let in_host = self.input_host()?;
        #[cfg(target_os = "windows")]
        let is_asio = self.backend == AudioBackend::Asio;
        #[cfg(not(target_os = "windows"))]
        let is_asio = false;

        let in_dev = if is_asio {
            in_host
                .devices()
                .map_err(|e| format!("Failed to query ASIO devices: {e}"))?
                .find(|d| d.name().ok().as_deref() == Some(in_name.as_str()))
                .ok_or_else(|| format!("Input device not found: {in_name}"))?
        } else {
            // Use `input_devices()` on WASAPI so we never accidentally match an output endpoint
            // with the exact same name (e.g. "线路 (ZOOM AMS-44 Audio)" exists as both 2ch out and 4ch in).
            in_host
                .input_devices()
                .map_err(|e| format!("Failed to query input devices: {e}"))?
                .find(|d| d.name().ok().as_deref() == Some(in_name.as_str()))
                .ok_or_else(|| format!("Input device not found: {in_name}"))?
        };

        let out_host = cpal::default_host();
        let out_dev = out_host
            .output_devices()
            .map_err(|e| format!("Failed to query output devices: {e}"))?
            .find(|d| d.name().ok().as_deref() == Some(out_name.as_str()))
            .ok_or_else(|| format!("Output device not found: {out_name}"))?;

        let input_mode = params.load().input_mode;
        let (in_cfg, in_fmt) = pick_input_config(&in_dev, input_mode)?;
        let target_sr = in_cfg.sample_rate;
        let (out_cfg, out_fmt) = pick_output_config(&out_dev, target_sr)?;

        let sr_hz = in_cfg.sample_rate.0;
        let out_sr_hz = out_cfg.sample_rate.0;
        self.active_sample_rate = out_sr_hz;
        let buf_mode = self.buffer_mode;

        let (mut producer, consumer) = RingBuffer::<[f32; 2]>::new(buf_mode.ring_capacity(out_sr_hz));
        // Pre-prime main output buffer so startup never hits underruns.
        let main_target_fill = buf_mode.target_frames(out_sr_hz);
        for _ in 0..main_target_fill {
            let _ = producer.push([0.0, 0.0]);
        }

        let (mon_producer, mon_sr_hz, mon_same_clock, monitor_stream, mon_label) =
            if let Some(mon_idx) = self.selected_monitor {
                if let Some(mon_info) = self.output_devices.get(mon_idx) {
                    let mon_name = mon_info.name.clone();
                    // When using ASIO input, avoid opening a conflicting WASAPI stream on the
                    // SAME physical hardware (e.g. ZOOM AMS-44 ASIO + ZOOM AMS-44 WASAPI).
                    // Instead, open the monitor output directly on the ASIO device itself.
                    #[cfg(target_os = "windows")]
                    let same_hw_asio = self.backend == AudioBackend::Asio
                        && shares_hardware_family(&in_name, &mon_name);
                    #[cfg(not(target_os = "windows"))]
                    let same_hw_asio = false;

                    if same_hw_asio {
                        match pick_output_config(&in_dev, target_sr) {
                            Ok((mon_cfg, mon_fmt)) => {
                                let mon_sr = mon_cfg.sample_rate.0;
                                let (mut mp, mc) =
                                    RingBuffer::<[f32; 2]>::new(buf_mode.ring_capacity(mon_sr));
                                let mon_prime = ((mon_sr as usize)
                                    * (buf_mode.target_ms().saturating_sub(4).max(12))
                                    / 1000)
                                    .clamp(128, 12_000);
                                for _ in 0..mon_prime {
                                    let _ = mp.push([0.0, 0.0]);
                                }
                                match build_monitor_stream(
                                    &in_dev,
                                    &mon_cfg,
                                    mon_fmt,
                                    mc,
                                    Arc::clone(&params),
                                    Arc::clone(&telemetry),
                                    mon_sr,
                                    buf_mode,
                                ) {
                                    Ok(ms) => (
                                        Some(mp),
                                        mon_sr,
                                        true,
                                        Some(ms),
                                        Some(format!("{in_name} [ASIO]")),
                                    ),
                                    Err(_) => (None, sr_hz, false, None, None),
                                }
                            }
                            Err(_) => (None, sr_hz, false, None, None),
                        }
                    } else {
                        let mon_dev_opt = out_host.output_devices().ok().and_then(|mut ds| {
                            ds.find(|d| d.name().ok().as_deref() == Some(mon_name.as_str()))
                        });
                        if let Some(mon_dev) = mon_dev_opt {
                            match pick_output_config(&mon_dev, target_sr) {
                                Ok((mon_cfg, mon_fmt)) => {
                                    let mon_sr = mon_cfg.sample_rate.0;
                                    let (mut mp, mc) =
                                        RingBuffer::<[f32; 2]>::new(buf_mode.ring_capacity(mon_sr));
                                    let mon_prime = buf_mode.target_frames(mon_sr);
                                    for _ in 0..mon_prime {
                                        let _ = mp.push([0.0, 0.0]);
                                    }
                                    match build_monitor_stream(
                                        &mon_dev,
                                        &mon_cfg,
                                        mon_fmt,
                                        mc,
                                        Arc::clone(&params),
                                        Arc::clone(&telemetry),
                                        mon_sr,
                                        buf_mode,
                                    ) {
                                        Ok(ms) => {
                                            (Some(mp), mon_sr, false, Some(ms), Some(mon_name))
                                        }
                                        Err(_) => (None, sr_hz, false, None, None),
                                    }
                                }
                                Err(_) => (None, sr_hz, false, None, None),
                            }
                        } else {
                            (None, sr_hz, false, None, None)
                        }
                    }
                } else {
                    (None, sr_hz, false, None, None)
                }
            } else {
                (None, sr_hz, false, None, None)
            };

        // Lock-free SPSC ring buffer for per-application loopback audio (48 kHz stereo, ~170 ms capacity)
        let (app_producer, app_consumer) = RingBuffer::<[f32; 2]>::new(8192);
        self.idle_app_producer = Some(app_producer);

        // Lock-free SPSC ring buffer for Local Music Deck (48 kHz stereo, ~170 ms capacity)
        let (deck_producer, deck_consumer) = RingBuffer::<[f32; 2]>::new(8192);
        self.deck.attach_producer(deck_producer);
        let deck_flush_epoch = self.deck.flush_epoch();

        // Optional dedicated output device for Local Music Deck (`None` = Follow Monitor Output)
        let (deck_out_producer, deck_out_sr_hz, deck_output_stream) =
            if let Some(deck_out_idx) = self.selected_deck_output {
                if let Some(dev_info) = self.output_devices.get(deck_out_idx) {
                    let deck_out_name = dev_info.name.clone();
                    if let Ok(mut devs) = out_host.output_devices() {
                        if let Some(deck_dev) =
                            devs.find(|d| d.name().ok().as_deref() == Some(deck_out_name.as_str()))
                        {
                            match pick_output_config(&deck_dev, target_sr) {
                                Ok((d_cfg, d_fmt)) => {
                                    let d_sr = d_cfg.sample_rate.0;
                                    let (mut dp, dc) =
                                        RingBuffer::<[f32; 2]>::new(buf_mode.ring_capacity(d_sr));
                                    let d_prime = buf_mode.target_frames(d_sr);
                                    for _ in 0..d_prime {
                                        let _ = dp.push([0.0, 0.0]);
                                    }
                                    match build_deck_output_stream(
                                        &deck_dev,
                                        &d_cfg,
                                        d_fmt,
                                        dc,
                                        Arc::clone(&params),
                                        d_sr,
                                        buf_mode,
                                    ) {
                                        Ok(ds) => (Some(dp), d_sr, Some(ds)),
                                        Err(_) => (None, sr_hz, None),
                                    }
                                }
                                Err(_) => (None, sr_hz, None),
                            }
                        } else {
                            (None, sr_hz, None)
                        }
                    } else {
                        (None, sr_hz, None)
                    }
                } else {
                    (None, sr_hz, None)
                }
            } else {
                (None, sr_hz, None)
            };

        let input_stream = build_input_stream(
            &in_dev,
            &in_cfg,
            in_fmt,
            producer,
            out_sr_hz,
            mon_producer,
            mon_sr_hz,
            mon_same_clock,
            deck_out_producer,
            deck_out_sr_hz,
            buf_mode,
            app_consumer,
            deck_consumer,
            deck_flush_epoch,
            params,
            Arc::clone(&telemetry),
        )?;

        let output_stream = build_output_stream(
            &out_dev,
            &out_cfg,
            out_fmt,
            consumer,
            telemetry,
            out_sr_hz,
            buf_mode,
        )?;

        input_stream
            .play()
            .map_err(|e| format!("Failed to start input stream: {e}"))?;
        output_stream
            .play()
            .map_err(|e| format!("Failed to start output stream: {e}"))?;
        if let Some(ms) = monitor_stream.as_ref() {
            let _ = ms.play();
        }
        if let Some(ds) = deck_output_stream.as_ref() {
            let _ = ds.play();
        }

        self.monitor_active = monitor_stream.is_some();
        self.streams = Some(ActiveStreams {
            _input: input_stream,
            _output: output_stream,
            _monitor: monitor_stream,
            _deck_output: deck_output_stream,
        });
        self.is_running = true;
        self.last_in_ticks = 0;
        self.last_out_ticks = 0;
        self.last_progress_time = Instant::now();

        let in_name = &self.input_devices[in_idx].name;
        let out_name = &self.output_devices[out_idx].name;
        let backend_tag = self.backend.label();
        let mon_suffix = mon_label
            .as_deref()
            .map(|n| format!(" | Monitor: {n} ({mon_sr_hz} Hz)"))
            .unwrap_or_default();

        if sr_hz == out_sr_hz {
            self.status_message = format!(
                "Live [{}] ({} Hz, {}ch -> {}ch): {} -> {}{}",
                backend_tag, sr_hz, in_cfg.channels, out_cfg.channels, in_name, out_name, mon_suffix
            );
        } else {
            self.status_message = format!(
                "Live [{}] (Auto-Resample {} Hz -> {} Hz): {} -> {}{}",
                backend_tag, sr_hz, out_sr_hz, in_name, out_name, mon_suffix
            );
        }

        Ok(())
    }

    pub fn toggle_stream(
        &mut self,
        params: Arc<AtomicDspParams>,
        telemetry: Arc<AtomicTelemetry>,
    ) {
        if self.is_running {
            self.stop();
        } else {
            self.recover_count = 0;
            if let Err(err) = self.start(params, telemetry) {
                self.status_message = format!("Error: {err}");
            }
        }
    }

    /// Watchdog called periodically from the UI thread while running.
    /// Automatically recovers if an ASIO reset, USB hiccup, or WASAPI stream error stalls audio.
    pub fn poll_health(
        &mut self,
        params: Arc<AtomicDspParams>,
        telemetry: Arc<AtomicTelemetry>,
    ) {
        if !self.is_running {
            return;
        }
        let now = Instant::now();
        let (in_ticks, out_ticks, err_mask) = telemetry.health_snapshot();

        if in_ticks > self.last_in_ticks && out_ticks > self.last_out_ticks {
            self.last_in_ticks = in_ticks;
            self.last_out_ticks = out_ticks;
            self.last_progress_time = now;
        }

        let critical_err = (err_mask & 0b11) != 0;
        let stalled = now.duration_since(self.last_progress_time) >= Duration::from_millis(2500);

        if (critical_err || stalled)
            && now.duration_since(self.last_recover_attempt) >= Duration::from_secs(3)
        {
            self.last_recover_attempt = now;
            self.recover_count += 1;
            let reason = if critical_err {
                "driver error"
            } else {
                "stream stall"
            };
            match self.start(params, telemetry) {
                Ok(()) => {
                    self.status_message = format!(
                        "{} (auto-recovered #{}, {})",
                        self.status_message, self.recover_count, reason
                    );
                }
                Err(err) => {
                    self.status_message = format!("Stream stopped ({reason}); reconnect failed: {err}");
                }
            }
        }
    }
}

#[cfg(target_os = "windows")]
fn shares_hardware_family(asio_name: &str, wasapi_name: &str) -> bool {
    let a = asio_name.to_ascii_lowercase();
    let w = wasapi_name.to_ascii_lowercase();
    for token in ["ams-44", "zoom", "realtek", "focusrite", "scarlett", "steinberg"] {
        if a.contains(token) && w.contains(token) {
            return true;
        }
    }
    false
}

fn pick_input_config(
    device: &cpal::Device,
    input_mode: InputMode,
) -> Result<(StreamConfig, SampleFormat), String> {
    let default_sr = device
        .default_input_config()
        .map(|c| c.sample_rate())
        .unwrap_or(SampleRate(48_000));

    let configs: Vec<_> = device
        .supported_input_configs()
        .map_err(|e| format!("Failed to query input configs: {e}"))?
        .collect();

    let req_ch = input_mode.required_channels();
    let chosen = configs
        .iter()
        .filter(|c| c.channels() == req_ch)
        .max_by_key(|c| format_priority(c.sample_format()))
        .or_else(|| {
            configs
                .iter()
                .filter(|c| c.channels() >= req_ch)
                .min_by_key(|c| c.channels())
        })
        .ok_or_else(|| {
            let max_ch = configs.iter().map(|c| c.channels()).max().unwrap_or(0);
            format!(
                "Input device only supports {max_ch}ch; selected mode requires {req_ch}ch"
            )
        })?;

    let preferred_sr = if chosen.min_sample_rate() <= SampleRate(48_000)
        && SampleRate(48_000) <= chosen.max_sample_rate()
    {
        SampleRate(48_000)
    } else if chosen.min_sample_rate() <= default_sr && default_sr <= chosen.max_sample_rate() {
        default_sr
    } else {
        chosen.max_sample_rate()
    };

    let fmt = chosen.sample_format();
    let cfg: StreamConfig = chosen.with_sample_rate(preferred_sr).into();
    Ok((cfg, fmt))
}

fn pick_output_config(
    device: &cpal::Device,
    target_sr: SampleRate,
) -> Result<(StreamConfig, SampleFormat), String> {
    let default_sr = device
        .default_output_config()
        .map(|c| c.sample_rate())
        .unwrap_or(target_sr);

    let configs: Vec<_> = device
        .supported_output_configs()
        .map_err(|e| format!("Failed to query output configs: {e}"))?
        .collect();

    let chosen = configs
        .iter()
        .filter(|c| c.channels() == 2)
        .max_by_key(|c| format_priority(c.sample_format()))
        .or_else(|| {
            configs
                .iter()
                .filter(|c| c.channels() >= 2)
                .min_by_key(|c| c.channels())
        })
        .ok_or_else(|| "Output device does not support 2-channel stereo".to_string())?;

    let preferred_sr = if chosen.min_sample_rate() <= target_sr && target_sr <= chosen.max_sample_rate() {
        target_sr
    } else if chosen.min_sample_rate() <= default_sr && default_sr <= chosen.max_sample_rate() {
        default_sr
    } else {
        chosen.max_sample_rate()
    };

    let fmt = chosen.sample_format();
    let cfg: StreamConfig = chosen.with_sample_rate(preferred_sr).into();
    Ok((cfg, fmt))
}

fn format_priority(fmt: SampleFormat) -> u8 {
    match fmt {
        SampleFormat::F32 => 5,
        SampleFormat::I32 => 4,
        SampleFormat::F64 => 3,
        SampleFormat::I16 => 2,
        SampleFormat::U16 => 1,
        _ => 0,
    }
}

/// Allocation-free adaptive stereo linear resampler with smooth clock-drift correction.
///
/// Continuously nudges the resampling ratio by up to +/-0.25% (imperceptible pitch shift)
/// based on the ring buffer fill level, keeping latency locked near `target_fill` forever
/// with zero abrupt frame drops or underruns even across mismatched hardware/virtual clocks.
struct StereoResampler {
    passthrough: bool,
    base_ratio: f64,
    current_ratio: f64,
    target_fill: f64,
    phase: f64,
    prev: [f32; 2],
}

impl StereoResampler {
    fn new(in_sr: u32, out_sr: u32, same_clock: bool, buf_mode: AudioBufferMode) -> Self {
        let passthrough = same_clock && in_sr == out_sr;
        let base_ratio = if in_sr == 0 || out_sr == 0 {
            1.0
        } else {
            in_sr as f64 / out_sr as f64
        };
        let target_fill = buf_mode.target_frames(out_sr) as f64;
        Self {
            passthrough,
            base_ratio,
            current_ratio: base_ratio,
            target_fill,
            phase: 0.0,
            prev: [0.0; 2],
        }
    }

    /// Gently update drift-correction ratio once per input callback block based on buffer fill.
    #[inline]
    fn update_drift(&mut self, current_fill_frames: usize) {
        if self.passthrough {
            return;
        }
        // Positive error => buffer is fuller than target => increase ratio slightly to emit fewer samples.
        let err = (current_fill_frames as f64 - self.target_fill) / self.target_fill.max(1.0);
        let correction = (err * 0.0012).clamp(-0.0025, 0.0025);
        let target_ratio = self.base_ratio * (1.0 + correction);
        // Smooth ratio updates so pitch never warbles
        self.current_ratio = self.current_ratio * 0.96 + target_ratio * 0.04;
    }

    #[inline]
    fn push_sample<F: FnMut([f32; 2])>(&mut self, curr: [f32; 2], mut emit: F) {
        if self.passthrough {
            emit(curr);
            return;
        }
        while self.phase < 1.0 {
            let t = self.phase as f32;
            let out = [
                self.prev[0] + (curr[0] - self.prev[0]) * t,
                self.prev[1] + (curr[1] - self.prev[1]) * t,
            ];
            emit(out);
            self.phase += self.current_ratio;
        }
        self.phase -= 1.0;
        self.prev = curr;
    }
}

/// Lock-free pull-side linear resampler that reads 48 kHz app loopback audio from `Consumer`
/// and produces samples at the mic input sample rate (`in_sr_hz`) with gentle drift tracking.
struct AppPullResampler {
    base_step: f64,
    step: f64,
    phase: f64,
    prev: [f32; 2],
    curr: [f32; 2],
    primed: bool,
}

impl AppPullResampler {
    fn new(in_sr_hz: u32) -> Self {
        let base_step = PROCESS_LOOPBACK_SR_HZ as f64 / in_sr_hz.max(8_000) as f64;
        Self {
            base_step,
            step: base_step,
            phase: 0.0,
            prev: [0.0; 2],
            curr: [0.0; 2],
            primed: false,
        }
    }

    #[inline]
    fn update_drift(&mut self, consumer: &mut Consumer<[f32; 2]>, enabled: bool) {
        if !enabled {
            // Drain stale samples while disabled so re-enabling starts fresh
            while consumer.pop().is_ok() {}
            self.primed = false;
            self.prev = [0.0; 2];
            self.curr = [0.0; 2];
            return;
        }
        let avail = consumer.slots();
        // Target ~18 ms (~864 frames at 48 kHz) of jitter cushion
        let target = 864.0_f64;
        if avail > 3200 {
            // Excess buildup (e.g. pause/resume): trim down near target cleanly
            let drop_n = avail.saturating_sub(960);
            for _ in 0..drop_n {
                if consumer.pop().is_err() {
                    break;
                }
            }
        }
        let err = (avail as f64 - target) / target;
        let adj = (err * 0.002).clamp(-0.003, 0.003);
        self.step = self.base_step * (1.0 + adj);
    }

    #[inline]
    fn next_sample(&mut self, consumer: &mut Consumer<[f32; 2]>) -> [f32; 2] {
        if !self.primed {
            if consumer.slots() < 256 {
                return [0.0; 2];
            }
            self.prev = consumer.pop().unwrap_or([0.0; 2]);
            self.curr = consumer.pop().unwrap_or(self.prev);
            self.phase = 0.0;
            self.primed = true;
        }

        let t = self.phase as f32;
        let out = [
            self.prev[0] + (self.curr[0] - self.prev[0]) * t,
            self.prev[1] + (self.curr[1] - self.prev[1]) * t,
        ];
        self.phase += self.step;
        while self.phase >= 1.0 {
            self.phase -= 1.0;
            self.prev = self.curr;
            match consumer.pop() {
                Ok(s) => self.curr = s,
                Err(_) => {
                    // Gently decay to silence on underrun (e.g. target app paused playback)
                    self.curr = [self.curr[0] * 0.9, self.curr[1] * 0.9];
                }
            }
        }
        out
    }
}

/// Exact-rate pull-side linear resampler for the Local Music Deck (48 kHz -> `in_sr_hz`).
/// Unlike `AppPullResampler`, it never drops samples for clock-drift trimming because local file
/// decoding is driven directly by the audio callback's pull rate.
struct DeckPullResampler {
    step: f64,
    phase: f64,
    prev: [f32; 2],
    curr: [f32; 2],
    primed: bool,
    last_flush_epoch: u32,
}

impl DeckPullResampler {
    fn new(in_sr_hz: u32, initial_epoch: u32) -> Self {
        Self {
            step: crate::audio::deck::DECK_OUTPUT_SR_HZ as f64 / in_sr_hz.max(8_000) as f64,
            phase: 0.0,
            prev: [0.0; 2],
            curr: [0.0; 2],
            primed: false,
            last_flush_epoch: initial_epoch,
        }
    }

    #[inline]
    fn check_flush(&mut self, consumer: &mut Consumer<[f32; 2]>, epoch: u32) {
        if epoch != self.last_flush_epoch {
            self.last_flush_epoch = epoch;
            while consumer.pop().is_ok() {}
            self.primed = false;
            self.phase = 0.0;
            self.prev = [0.0; 2];
            self.curr = [0.0; 2];
        }
    }

    #[inline]
    fn next_sample(&mut self, consumer: &mut Consumer<[f32; 2]>) -> [f32; 2] {
        if !self.primed {
            if consumer.slots() < 64 {
                return [0.0; 2];
            }
            self.prev = consumer.pop().unwrap_or([0.0; 2]);
            self.curr = consumer.pop().unwrap_or(self.prev);
            self.phase = 0.0;
            self.primed = true;
        }

        let t = self.phase as f32;
        let out = [
            self.prev[0] + (self.curr[0] - self.prev[0]) * t,
            self.prev[1] + (self.curr[1] - self.prev[1]) * t,
        ];
        self.phase += self.step;
        while self.phase >= 1.0 {
            self.phase -= 1.0;
            self.prev = self.curr;
            match consumer.pop() {
                Ok(s) => self.curr = s,
                Err(_) => {
                    self.curr = [self.curr[0] * 0.9, self.curr[1] * 0.9];
                    if self.curr[0].abs() < 1e-5 && self.curr[1].abs() < 1e-5 {
                        self.primed = false;
                    }
                }
            }
        }
        out
    }
}

#[allow(clippy::too_many_arguments)]
fn build_input_stream(
    device: &cpal::Device,
    config: &StreamConfig,
    format: SampleFormat,
    producer: Producer<[f32; 2]>,
    out_sr_hz: u32,
    monitor_producer: Option<Producer<[f32; 2]>>,
    mon_sr_hz: u32,
    mon_same_clock: bool,
    deck_out_producer: Option<Producer<[f32; 2]>>,
    deck_out_sr_hz: u32,
    buf_mode: AudioBufferMode,
    app_consumer: Consumer<[f32; 2]>,
    deck_consumer: Consumer<[f32; 2]>,
    deck_flush_epoch: Arc<std::sync::atomic::AtomicU32>,
    params: Arc<AtomicDspParams>,
    telemetry: Arc<AtomicTelemetry>,
) -> Result<Stream, String> {
    match format {
        SampleFormat::F32 => build_input_stream_typed::<f32>(
            device,
            config,
            producer,
            out_sr_hz,
            monitor_producer,
            mon_sr_hz,
            mon_same_clock,
            deck_out_producer,
            deck_out_sr_hz,
            buf_mode,
            app_consumer,
            deck_consumer,
            deck_flush_epoch,
            params,
            telemetry,
        ),
        SampleFormat::I32 => build_input_stream_typed::<i32>(
            device,
            config,
            producer,
            out_sr_hz,
            monitor_producer,
            mon_sr_hz,
            mon_same_clock,
            deck_out_producer,
            deck_out_sr_hz,
            buf_mode,
            app_consumer,
            deck_consumer,
            deck_flush_epoch,
            params,
            telemetry,
        ),
        SampleFormat::F64 => build_input_stream_typed::<f64>(
            device,
            config,
            producer,
            out_sr_hz,
            monitor_producer,
            mon_sr_hz,
            mon_same_clock,
            deck_out_producer,
            deck_out_sr_hz,
            buf_mode,
            app_consumer,
            deck_consumer,
            deck_flush_epoch,
            params,
            telemetry,
        ),
        SampleFormat::I16 => build_input_stream_typed::<i16>(
            device,
            config,
            producer,
            out_sr_hz,
            monitor_producer,
            mon_sr_hz,
            mon_same_clock,
            deck_out_producer,
            deck_out_sr_hz,
            buf_mode,
            app_consumer,
            deck_consumer,
            deck_flush_epoch,
            params,
            telemetry,
        ),
        SampleFormat::U16 => build_input_stream_typed::<u16>(
            device,
            config,
            producer,
            out_sr_hz,
            monitor_producer,
            mon_sr_hz,
            mon_same_clock,
            deck_out_producer,
            deck_out_sr_hz,
            buf_mode,
            app_consumer,
            deck_consumer,
            deck_flush_epoch,
            params,
            telemetry,
        ),
        other => Err(format!("Unsupported input sample format: {other:?}")),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_input_stream_typed<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    mut producer: Producer<[f32; 2]>,
    out_sr_hz: u32,
    mut monitor_producer: Option<Producer<[f32; 2]>>,
    mon_sr_hz: u32,
    mon_same_clock: bool,
    mut deck_out_producer: Option<Producer<[f32; 2]>>,
    deck_out_sr_hz: u32,
    buf_mode: AudioBufferMode,
    mut app_consumer: Consumer<[f32; 2]>,
    mut deck_consumer: Consumer<[f32; 2]>,
    deck_flush_epoch: Arc<std::sync::atomic::AtomicU32>,
    params: Arc<AtomicDspParams>,
    telemetry: Arc<AtomicTelemetry>,
) -> Result<Stream, String>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = config.channels as usize;
    let in_sr_hz = config.sample_rate.0;
    let mut dsp = DspProcessor::new(in_sr_hz as f32);
    let mut rta = crate::dsp::spectrum::SpectrumAnalyzer::new(in_sr_hz as f32);
    let mut mic_rta = crate::dsp::spectrum::SpectrumAnalyzer::new(in_sr_hz as f32);
    // Main output (VB-CABLE) always has an independent virtual clock -> enable drift correction.
    let mut main_resampler = StereoResampler::new(in_sr_hz, out_sr_hz, false, buf_mode);
    let mut mon_resampler = StereoResampler::new(in_sr_hz, mon_sr_hz, mon_same_clock, buf_mode);
    let mut deck_out_resampler = StereoResampler::new(in_sr_hz, deck_out_sr_hz, false, buf_mode);
    let mut app_resampler = AppPullResampler::new(in_sr_hz);
    let mut app_pitch = crate::dsp::ducking::StereoPitchShifter::new(in_sr_hz as f32);
    let mut app_vocal_remover = crate::dsp::vocal_remover::StereoVocalRemover::new(in_sr_hz as f32);
    let mut app_ducker = crate::dsp::ducking::AppSidechainDucker::new(in_sr_hz as f32);
    let init_flush = deck_flush_epoch.load(std::sync::atomic::Ordering::Acquire);
    let mut deck_resampler = DeckPullResampler::new(in_sr_hz, init_flush);
    let mut deck_pitch = crate::dsp::ducking::StereoPitchShifter::new(in_sr_hz as f32);
    let mut deck_vocal_remover = crate::dsp::vocal_remover::StereoVocalRemover::new(in_sr_hz as f32);
    let mut deck_ducker = crate::dsp::ducking::AppSidechainDucker::new(in_sr_hz as f32);
    let ring_cap = producer.buffer().capacity();
    // Per-sample gain & routing smoothers (~10 ms) to eliminate zipper noise & toggle clicks
    let mix_alpha = crate::dsp::smooth_coeff(0.010, in_sr_hz as f32);
    let mut mix_sm_init = false;
    let mut app_gain_sm = 0.0_f32;
    let mut deck_gain_sm = 0.0_f32;
    let mut mon_mic_sm = 0.0_f32;
    let mut mon_app_sm = 0.0_f32;
    let mut mon_deck_sm = 0.0_f32;
    let mut deck_main_sm = 1.0_f32;
    let mut deck_ded_sm = 0.0_f32;

    let err_telemetry = Arc::clone(&telemetry);
    device
        .build_input_stream(
            config,
            move |data: &[T], _: &cpal::InputCallbackInfo| {
                // Real-time audio callback: zero allocations, zero locks, no panics.
                ensure_realtime_audio_thread();
                telemetry.tick_input();
                if channels == 0 {
                    return;
                }

                // Smoothly adjust resampler ratios to absorb any hardware/virtual clock drift.
                let main_fill = ring_cap.saturating_sub(producer.slots());
                main_resampler.update_drift(main_fill);
                if let Some(mp) = monitor_producer.as_ref() {
                    let mon_fill = mp.buffer().capacity().saturating_sub(mp.slots());
                    mon_resampler.update_drift(mon_fill);
                }
                if let Some(dp) = deck_out_producer.as_ref() {
                    let d_fill = dp.buffer().capacity().saturating_sub(dp.slots());
                    deck_out_resampler.update_drift(d_fill);
                }

                let p = params.load();
                app_resampler.update_drift(&mut app_consumer, p.app_capture_enabled);
                deck_resampler.check_flush(
                    &mut deck_consumer,
                    deck_flush_epoch.load(std::sync::atomic::Ordering::Acquire),
                );
                let deck_has_audio = deck_consumer.slots() > 0 || deck_resampler.primed;
                let target_app_gain = if p.app_capture_enabled && p.app_capture_gain_db > -59.9 {
                    db_to_linear(p.app_capture_gain_db)
                } else {
                    0.0
                };
                let target_deck_gain = if p.deck_gain_db > -59.9 {
                    db_to_linear(p.deck_gain_db)
                } else {
                    0.0
                };
                let has_dedicated_deck_out = deck_out_producer.is_some();
                let target_mon_mic = if p.monitor_enabled { 1.0 } else { 0.0 };
                let target_mon_app = if p.app_capture_enabled && p.app_route_to_monitor {
                    1.0
                } else {
                    0.0
                };
                let target_mon_deck = if p.deck_route_to_monitor && !has_dedicated_deck_out {
                    1.0
                } else {
                    0.0
                };
                let target_deck_main = if p.deck_route_to_main { 1.0 } else { 0.0 };
                let target_deck_ded = if p.deck_route_to_monitor { 1.0 } else { 0.0 };
                if !mix_sm_init {
                    app_gain_sm = target_app_gain;
                    deck_gain_sm = target_deck_gain;
                    mon_mic_sm = target_mon_mic;
                    mon_app_sm = target_mon_app;
                    mon_deck_sm = target_mon_deck;
                    deck_main_sm = target_deck_main;
                    deck_ded_sm = target_deck_ded;
                    mix_sm_init = true;
                }
                let deck_keylock_semi = if p.deck_pitch_mode == DeckPitchMode::KeyLock {
                    p.deck_pitch_semi
                } else {
                    0.0
                };
                let mut in_peaks = [0.0_f32; 4];
                let mut out_peaks = [0.0_f32; 2];

                for frame in data.chunks_exact(channels) {
                    app_gain_sm += (target_app_gain - app_gain_sm) * mix_alpha;
                    deck_gain_sm += (target_deck_gain - deck_gain_sm) * mix_alpha;
                    mon_mic_sm += (target_mon_mic - mon_mic_sm) * mix_alpha;
                    mon_app_sm += (target_mon_app - mon_app_sm) * mix_alpha;
                    mon_deck_sm += (target_mon_deck - mon_deck_sm) * mix_alpha;
                    deck_main_sm += (target_deck_main - deck_main_sm) * mix_alpha;
                    deck_ded_sm += (target_deck_ded - deck_ded_sm) * mix_alpha;

                    let mut a = [0.0_f32; 4];
                    let limit = channels.min(4);
                    for ch in 0..limit {
                        let s = f32::from_sample(frame[ch]);
                        a[ch] = s;
                        let abs_s = s.abs();
                        if abs_s > in_peaks[ch] {
                            in_peaks[ch] = abs_s;
                        }
                    }

                    // 1. Microphone signal goes through full Ambisonic + 2ch FX chain
                    let mic_stereo = dsp.process_frame(a, &p);

                    // 2. Captured App Audio (bypasses mic FX chain; Pitch + Vocal Remover + Ducking)
                    let app_contrib = if p.app_capture_enabled {
                        let app_raw = app_resampler.next_sample(&mut app_consumer);
                        let app_shifted = app_pitch.process(
                            [app_raw[0] * app_gain_sm, app_raw[1] * app_gain_sm],
                            p.app_pitch_semi,
                        );
                        let app_vremoved =
                            app_vocal_remover.process(app_shifted, p.app_vocal_remove);
                        app_ducker.process(
                            app_vremoved,
                            mic_stereo,
                            p.duck_enabled,
                            p.duck_mode,
                            p.duck_stereo_link,
                            p.duck_threshold_db,
                            p.duck_depth_db,
                            p.duck_release_ms,
                            p.duck_freq_hz,
                        )
                    } else {
                        [0.0, 0.0]
                    };

                    // 3. Local Music Deck Audio (bypasses mic FX chain; MUL/Key-Lock + Vocal Remover + Ducking)
                    let deck_contrib = if deck_has_audio {
                        let deck_raw = deck_resampler.next_sample(&mut deck_consumer);
                        let deck_shifted = deck_pitch.process(
                            [deck_raw[0] * deck_gain_sm, deck_raw[1] * deck_gain_sm],
                            deck_keylock_semi,
                        );
                        let deck_vremoved =
                            deck_vocal_remover.process(deck_shifted, p.deck_vocal_remove);
                        deck_ducker.process(
                            deck_vremoved,
                            mic_stereo,
                            p.duck_enabled,
                            p.duck_mode,
                            p.duck_stereo_link,
                            p.duck_threshold_db,
                            p.duck_depth_db,
                            p.duck_release_ms,
                            p.duck_freq_hz,
                        )
                    } else {
                        [0.0, 0.0]
                    };

                    let main_stereo = [
                        soft_limit(
                            mic_stereo[0] + app_contrib[0] + deck_contrib[0] * deck_main_sm,
                        ),
                        soft_limit(
                            mic_stereo[1] + app_contrib[1] + deck_contrib[1] * deck_main_sm,
                        ),
                    ];

                    // 4. Three independent smoothed monitor feeds (zero toggle pops):
                    let mon_stereo = [
                        soft_limit(
                            mic_stereo[0] * mon_mic_sm
                                + app_contrib[0] * mon_app_sm
                                + deck_contrib[0] * mon_deck_sm,
                        ),
                        soft_limit(
                            mic_stereo[1] * mon_mic_sm
                                + app_contrib[1] * mon_app_sm
                                + deck_contrib[1] * mon_deck_sm,
                        ),
                    ];

                    rta.push_stereo(main_stereo);
                    mic_rta.push_stereo(mic_stereo);
                    out_peaks[0] = out_peaks[0].max(main_stereo[0].abs());
                    out_peaks[1] = out_peaks[1].max(main_stereo[1].abs());

                    main_resampler.push_sample(main_stereo, |s| {
                        if producer.push(s).is_err() {
                            telemetry.add_overrun();
                        }
                    });
                    if let Some(mp) = monitor_producer.as_mut() {
                        mon_resampler.push_sample(mon_stereo, |s| {
                            let _ = mp.push(s);
                        });
                    }
                    if let Some(dp) = deck_out_producer.as_mut() {
                        let deck_dedicated = [
                            soft_limit(deck_contrib[0] * deck_ded_sm),
                            soft_limit(deck_contrib[1] * deck_ded_sm),
                        ];
                        deck_out_resampler.push_sample(deck_dedicated, |s| {
                            let _ = dp.push(s);
                        });
                    }
                }

                let (doa_dir, doa_strength) = dsp.doa_telemetry();
                telemetry.publish_input_block(in_peaks, out_peaks, doa_dir, doa_strength);
                telemetry.set_denoise_status(dsp.denoise_status());
                telemetry.set_autotune_note(dsp.autotune_note_packed());
                let (c_in, c_gr) = dsp.comp_meter();
                telemetry.set_comp_meter(c_in, c_gr);
                telemetry.set_limiter_gr(dsp.limiter_gr_db());
                if let Some(bands) = rta.take_latest() {
                    telemetry.publish_spectrum(bands);
                }
                if let Some(bands) = mic_rta.take_latest() {
                    telemetry.publish_mic_spectrum(bands);
                }
            },
            move |_err| {
                err_telemetry.flag_stream_error(1);
            },
            None,
        )
        .map_err(|e| format!("Failed to build input stream: {e}"))
}

fn build_output_stream(
    device: &cpal::Device,
    config: &StreamConfig,
    format: SampleFormat,
    consumer: Consumer<[f32; 2]>,
    telemetry: Arc<AtomicTelemetry>,
    sample_rate_hz: u32,
    buf_mode: AudioBufferMode,
) -> Result<Stream, String> {
    match format {
        SampleFormat::F32 => build_output_stream_typed::<f32>(
            device,
            config,
            consumer,
            telemetry,
            sample_rate_hz,
            buf_mode,
        ),
        SampleFormat::I32 => build_output_stream_typed::<i32>(
            device,
            config,
            consumer,
            telemetry,
            sample_rate_hz,
            buf_mode,
        ),
        SampleFormat::F64 => build_output_stream_typed::<f64>(
            device,
            config,
            consumer,
            telemetry,
            sample_rate_hz,
            buf_mode,
        ),
        SampleFormat::I16 => build_output_stream_typed::<i16>(
            device,
            config,
            consumer,
            telemetry,
            sample_rate_hz,
            buf_mode,
        ),
        SampleFormat::U16 => build_output_stream_typed::<u16>(
            device,
            config,
            consumer,
            telemetry,
            sample_rate_hz,
            buf_mode,
        ),
        other => Err(format!("Unsupported output sample format: {other:?}")),
    }
}

fn build_output_stream_typed<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    mut consumer: Consumer<[f32; 2]>,
    telemetry: Arc<AtomicTelemetry>,
    sample_rate_hz: u32,
    buf_mode: AudioBufferMode,
) -> Result<Stream, String>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels as usize;
    let high_water = buf_mode.high_water_frames(sample_rate_hz);
    let target_fill = buf_mode.target_frames(sample_rate_hz).min(high_water / 2);
    let mut last_frame = [0.0_f32; 2];

    let err_telemetry = Arc::clone(&telemetry);
    device
        .build_output_stream(
            config,
            move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                ensure_realtime_audio_thread();
                telemetry.tick_output();
                if channels == 0 {
                    return;
                }

                let avail = consumer.slots();
                if avail > high_water {
                    let drop_n = avail - target_fill;
                    for _ in 0..drop_n {
                        let _ = consumer.pop();
                    }
                    telemetry.add_overrun();
                }

                let mut had_underrun = false;
                for frame in data.chunks_exact_mut(channels) {
                    let sample = match consumer.pop() {
                        Ok(s) => {
                            last_frame = s;
                            s
                        }
                        Err(_) => {
                            had_underrun = true;
                            last_frame[0] *= 0.95;
                            last_frame[1] *= 0.95;
                            last_frame
                        }
                    };

                    frame[0] = T::from_sample(sample[0]);
                    if channels >= 2 {
                        frame[1] = T::from_sample(sample[1]);
                    }
                    for ch in frame.iter_mut().skip(2) {
                        *ch = T::from_sample(0.0);
                    }
                }

                if had_underrun {
                    telemetry.add_underrun();
                }
                telemetry.set_buffer_frames(consumer.slots() as u32);
            },
            move |_err| {
                err_telemetry.flag_stream_error(2);
            },
            None,
        )
        .map_err(|e| format!("Failed to build output stream: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn build_monitor_stream(
    device: &cpal::Device,
    config: &StreamConfig,
    format: SampleFormat,
    consumer: Consumer<[f32; 2]>,
    params: Arc<AtomicDspParams>,
    telemetry: Arc<AtomicTelemetry>,
    sample_rate_hz: u32,
    buf_mode: AudioBufferMode,
) -> Result<Stream, String> {
    match format {
        SampleFormat::F32 => build_monitor_stream_typed::<f32>(
            device,
            config,
            consumer,
            params,
            telemetry,
            sample_rate_hz,
            buf_mode,
        ),
        SampleFormat::I32 => build_monitor_stream_typed::<i32>(
            device,
            config,
            consumer,
            params,
            telemetry,
            sample_rate_hz,
            buf_mode,
        ),
        SampleFormat::F64 => build_monitor_stream_typed::<f64>(
            device,
            config,
            consumer,
            params,
            telemetry,
            sample_rate_hz,
            buf_mode,
        ),
        SampleFormat::I16 => build_monitor_stream_typed::<i16>(
            device,
            config,
            consumer,
            params,
            telemetry,
            sample_rate_hz,
            buf_mode,
        ),
        SampleFormat::U16 => build_monitor_stream_typed::<u16>(
            device,
            config,
            consumer,
            params,
            telemetry,
            sample_rate_hz,
            buf_mode,
        ),
        other => Err(format!("Unsupported monitor sample format: {other:?}")),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_monitor_stream_typed<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    mut consumer: Consumer<[f32; 2]>,
    params: Arc<AtomicDspParams>,
    telemetry: Arc<AtomicTelemetry>,
    sample_rate_hz: u32,
    buf_mode: AudioBufferMode,
) -> Result<Stream, String>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels as usize;
    let high_water = buf_mode.high_water_frames(sample_rate_hz);
    let target_fill = buf_mode.target_frames(sample_rate_hz).min(high_water / 2);
    let mut last_frame = [0.0_f32; 2];
    let mon_alpha = crate::dsp::smooth_coeff(0.010, sample_rate_hz as f32);
    let mut mon_gain_sm = 0.0_f32;
    let mut mon_sm_init = false;

    device
        .build_output_stream(
            config,
            move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                ensure_realtime_audio_thread();
                if channels == 0 {
                    return;
                }

                let avail = consumer.slots();
                if avail > high_water {
                    let drop_n = avail - target_fill;
                    for _ in 0..drop_n {
                        let _ = consumer.pop();
                    }
                }

                let p = params.load();
                let any_mon = p.monitor_enabled
                    || (p.app_capture_enabled && p.app_route_to_monitor)
                    || p.deck_route_to_monitor;
                let target_mon_gain = if any_mon {
                    db_to_linear(p.monitor_gain_db)
                } else {
                    0.0
                };
                if !mon_sm_init {
                    mon_gain_sm = target_mon_gain;
                    mon_sm_init = true;
                }

                for frame in data.chunks_exact_mut(channels) {
                    mon_gain_sm += (target_mon_gain - mon_gain_sm) * mon_alpha;
                    let sample = match consumer.pop() {
                        Ok(s) => {
                            last_frame = s;
                            s
                        }
                        Err(_) => {
                            last_frame[0] *= 0.95;
                            last_frame[1] *= 0.95;
                            last_frame
                        }
                    };

                    let l = soft_limit(sample[0] * mon_gain_sm);
                    let r = soft_limit(sample[1] * mon_gain_sm);
                frame[0] = T::from_sample(l);
                if channels >= 2 {
                    frame[1] = T::from_sample(r);
                }
                for ch in frame.iter_mut().skip(2) {
                    *ch = T::from_sample(0.0);
                }
            }
        },
        move |_err| {
            telemetry.flag_stream_error(4);
        },
        None,
    )
    .map_err(|e| format!("Failed to build monitor stream: {e}"))
}

fn build_deck_output_stream(
    device: &cpal::Device,
    config: &StreamConfig,
    format: SampleFormat,
    consumer: Consumer<[f32; 2]>,
    params: Arc<AtomicDspParams>,
    sample_rate_hz: u32,
    buf_mode: AudioBufferMode,
) -> Result<Stream, String> {
    match format {
        SampleFormat::F32 => build_deck_output_stream_typed::<f32>(
            device,
            config,
            consumer,
            params,
            sample_rate_hz,
            buf_mode,
        ),
        SampleFormat::I32 => build_deck_output_stream_typed::<i32>(
            device,
            config,
            consumer,
            params,
            sample_rate_hz,
            buf_mode,
        ),
        SampleFormat::F64 => build_deck_output_stream_typed::<f64>(
            device,
            config,
            consumer,
            params,
            sample_rate_hz,
            buf_mode,
        ),
        SampleFormat::I16 => build_deck_output_stream_typed::<i16>(
            device,
            config,
            consumer,
            params,
            sample_rate_hz,
            buf_mode,
        ),
        SampleFormat::U16 => build_deck_output_stream_typed::<u16>(
            device,
            config,
            consumer,
            params,
            sample_rate_hz,
            buf_mode,
        ),
        other => Err(format!("Unsupported deck output sample format: {other:?}")),
    }
}

fn build_deck_output_stream_typed<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    mut consumer: Consumer<[f32; 2]>,
    params: Arc<AtomicDspParams>,
    sample_rate_hz: u32,
    buf_mode: AudioBufferMode,
) -> Result<Stream, String>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels as usize;
    let high_water = buf_mode.high_water_frames(sample_rate_hz);
    let target_fill = buf_mode.target_frames(sample_rate_hz).min(high_water / 2);
    let mut last_frame = [0.0_f32; 2];

    device
        .build_output_stream(
            config,
            move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                ensure_realtime_audio_thread();
                if channels == 0 {
                    return;
                }
                let avail = consumer.slots();
                if avail > high_water {
                    let drop_n = avail - target_fill;
                    for _ in 0..drop_n {
                        if consumer.pop().is_err() {
                            break;
                        }
                    }
                }
                let p = params.load();
                let gain = if p.deck_route_to_monitor { 1.0_f32 } else { 0.0_f32 };
                for frame in data.chunks_exact_mut(channels) {
                    let sample = match consumer.pop() {
                        Ok(s) => {
                            last_frame = s;
                            s
                        }
                        Err(_) => {
                            last_frame[0] *= 0.95;
                            last_frame[1] *= 0.95;
                            last_frame
                        }
                    };
                    frame[0] = T::from_sample(soft_limit(sample[0] * gain));
                    if channels >= 2 {
                        frame[1] = T::from_sample(soft_limit(sample[1] * gain));
                    }
                    for ch in frame.iter_mut().skip(2) {
                        *ch = T::from_sample(0.0);
                    }
                }
            },
            move |_err| {},
            None,
        )
        .map_err(|e| format!("Failed to build deck output stream: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_resampler_absorbs_clock_drift_both_directions() {
        // Simulate 96 kHz input -> 48 kHz output
        let mut r = StereoResampler::new(96_000, 48_000, false, AudioBufferMode::LowLatency);

        // When buffer is too low (approaching underrun), ratio decreases -> emits MORE samples
        for _ in 0..50 {
            r.update_drift(100);
        }
        let mut emitted_low = 0usize;
        for _ in 0..2000 {
            r.push_sample([0.5, 0.5], |_| emitted_low += 1);
        }
        assert!(
            emitted_low > 1000,
            "expected >1000 samples when refilling low buffer, got {emitted_low}"
        );

        // When buffer is too full (approaching overrun), ratio increases -> emits FEWER samples
        let mut r2 = StereoResampler::new(96_000, 48_000, false, AudioBufferMode::LowLatency);
        for _ in 0..50 {
            r2.update_drift(2000);
        }
        let mut emitted_high = 0usize;
        for _ in 0..2000 {
            r2.push_sample([0.5, 0.5], |_| emitted_high += 1);
        }
        assert!(
            emitted_high < 1000,
            "expected <1000 samples when draining high buffer, got {emitted_high}"
        );
    }
}
