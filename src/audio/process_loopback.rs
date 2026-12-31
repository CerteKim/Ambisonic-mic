//! OBS-style per-application audio capture via Windows 10 (2004+) / Windows 11
//! WASAPI Process Loopback (`VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK`).
//! Captures a target process tree's audio stream directly from the Windows mixer
//! without requiring any extra virtual playback device.

/// Sample rate requested from Windows Process Loopback (auto-converted by WASAPI).
pub const PROCESS_LOOPBACK_SR_HZ: u32 = 48_000;

/// Metadata for a top-level application window eligible for per-app audio capture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppWindowInfo {
    pub pid: u32,
    pub title: String,
    pub exe_name: String,
}

impl AppWindowInfo {
    pub fn display_label(&self) -> String {
        let short_title: String = if self.title.chars().count() > 28 {
            let mut s: String = self.title.chars().take(27).collect();
            s.push('…');
            s
        } else {
            self.title.clone()
        };
        if self.exe_name.is_empty() {
            short_title
        } else {
            format!("{short_title} ({})", self.exe_name)
        }
    }
}

#[cfg(target_os = "windows")]
mod imp {
    use std::collections::HashMap;
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};

    use rtrb::Producer;
    use windows::core::{implement, IUnknown, Interface, HRESULT, PROPVARIANT, PWSTR};
    use windows::Win32::Foundation::{CloseHandle, BOOL, HANDLE, HWND, LPARAM};
    use windows::Win32::Media::Audio::{
        ActivateAudioInterfaceAsync, IActivateAudioInterfaceAsyncOperation,
        IActivateAudioInterfaceCompletionHandler, IActivateAudioInterfaceCompletionHandler_Impl,
        IAudioCaptureClient, IAudioClient, AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED,
        AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
        AUDCLNT_STREAMFLAGS_LOOPBACK, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
        AUDIOCLIENT_ACTIVATION_PARAMS, AUDIOCLIENT_ACTIVATION_PARAMS_0,
        AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK, AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS,
        PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE, VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
        WAVEFORMATEX,
    };
    use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_MULTITHREADED};
    use windows::Win32::System::Threading::{
        CreateEventW, GetCurrentProcessId, OpenProcess, QueryFullProcessImageNameW, SetEvent,
        WaitForSingleObject, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::System::Variant::VT_BLOB;
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId,
        IsWindowVisible,
    };

    #[repr(C)]
    struct RawBlobPropVariant {
        vt: u16,
        reserved1: u16,
        reserved2: u16,
        reserved3: u16,
        cb_size: u32,
        p_blob_data: *mut u8,
    }

    const _: () = assert!(
        std::mem::size_of::<RawBlobPropVariant>() == std::mem::size_of::<PROPVARIANT>()
    );

    use super::{AppWindowInfo, PROCESS_LOOPBACK_SR_HZ};

    const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;

    fn process_exe_name(pid: u32) -> String {
        unsafe {
            let Ok(handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else {
                return String::new();
            };
            let mut buf = [0u16; 512];
            let mut len = buf.len() as u32;
            let ok = QueryFullProcessImageNameW(
                handle,
                PROCESS_NAME_WIN32,
                PWSTR(buf.as_mut_ptr()),
                &mut len,
            )
            .is_ok();
            let _ = CloseHandle(handle);
            if !ok || len == 0 {
                return String::new();
            }
            let full = OsString::from_wide(&buf[..len as usize])
                .to_string_lossy()
                .into_owned();
            std::path::Path::new(&full)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or(full)
        }
    }

    pub fn enumerate_audio_windows() -> Vec<AppWindowInfo> {
        let self_pid = unsafe { GetCurrentProcessId() };
        let mut by_pid: HashMap<u32, AppWindowInfo> = HashMap::new();

        struct EnumCtx<'a> {
            self_pid: u32,
            by_pid: &'a mut HashMap<u32, AppWindowInfo>,
        }

        unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
            if !IsWindowVisible(hwnd).as_bool() {
                return BOOL(1);
            }
            let text_len = GetWindowTextLengthW(hwnd);
            if text_len <= 0 {
                return BOOL(1);
            }
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            let ctx = &mut *(lparam.0 as *mut EnumCtx<'_>);
            if pid == 0 || pid == ctx.self_pid {
                return BOOL(1);
            }

            let mut buf = vec![0u16; (text_len + 1) as usize];
            let copied = GetWindowTextW(hwnd, &mut buf);
            if copied <= 0 {
                return BOOL(1);
            }
            let title = String::from_utf16_lossy(&buf[..copied as usize])
                .trim()
                .to_string();
            if title.is_empty() {
                return BOOL(1);
            }

            let replace = match ctx.by_pid.get(&pid) {
                None => true,
                Some(existing) => title.len() > existing.title.len(),
            };
            if replace {
                let exe_name = process_exe_name(pid);
                if exe_name.eq_ignore_ascii_case("TextInputHost.exe")
                    || exe_name.eq_ignore_ascii_case("ApplicationFrameHost.exe")
                {
                    return BOOL(1);
                }
                ctx.by_pid.insert(
                    pid,
                    AppWindowInfo {
                        pid,
                        title,
                        exe_name,
                    },
                );
            }
            BOOL(1)
        }

        let mut ctx = EnumCtx {
            self_pid,
            by_pid: &mut by_pid,
        };
        unsafe {
            let _ = EnumWindows(Some(enum_proc), LPARAM(&mut ctx as *mut EnumCtx<'_> as isize));
        }

        let mut list: Vec<AppWindowInfo> = by_pid.into_values().collect();
        list.sort_by(|a, b| {
            a.title
                .to_lowercase()
                .cmp(&b.title.to_lowercase())
                .then_with(|| a.pid.cmp(&b.pid))
        });
        list
    }

    struct SendAudioClient(IAudioClient);
    // SAFETY: Both the capture thread and ActivateAudioInterfaceAsync callback run in COM MTA.
    unsafe impl Send for SendAudioClient {}

    #[implement(IActivateAudioInterfaceCompletionHandler)]
    struct ActivationHandler {
        event: HANDLE,
        result: Arc<Mutex<Option<Result<SendAudioClient, String>>>>,
    }

    impl IActivateAudioInterfaceCompletionHandler_Impl for ActivationHandler_Impl {
        fn ActivateCompleted(
            &self,
            activateoperation: Option<&IActivateAudioInterfaceAsyncOperation>,
        ) -> windows::core::Result<()> {
            let outcome = match activateoperation {
                Some(op) => unsafe {
                    let mut hr = HRESULT(0);
                    let mut unk: Option<IUnknown> = None;
                    match op.GetActivateResult(&mut hr, &mut unk) {
                        Ok(()) if hr.is_ok() => match unk {
                            Some(u) => u
                                .cast::<IAudioClient>()
                                .map(SendAudioClient)
                                .map_err(|e| format!("Cast IAudioClient failed: {e}")),
                            None => Err("Process loopback returned null interface".to_string()),
                        },
                        Ok(()) => Err(format!(
                            "Process loopback activation failed (HRESULT 0x{:08X})",
                            hr.0 as u32
                        )),
                        Err(e) => Err(format!("GetActivateResult failed: {e}")),
                    }
                },
                None => Err("Missing activation operation".to_string()),
            };
            if let Ok(mut guard) = self.result.lock() {
                *guard = Some(outcome);
            }
            unsafe {
                let _ = SetEvent(self.event);
            }
            Ok(())
        }
    }

    pub struct ProcessLoopbackCapture {
        stop_flag: Arc<AtomicBool>,
        handle: Option<JoinHandle<Producer<[f32; 2]>>>,
        pub target_pid: u32,
        pub status: Arc<Mutex<String>>,
    }

    impl ProcessLoopbackCapture {
        pub fn start(pid: u32, producer: Producer<[f32; 2]>) -> Self {
            let stop_flag = Arc::new(AtomicBool::new(false));
            let stop_clone = Arc::clone(&stop_flag);
            let status = Arc::new(Mutex::new("Starting app capture...".to_string()));
            let status_clone = Arc::clone(&status);

            let handle = thread::Builder::new()
                .name("app-process-loopback".to_string())
                .spawn(move || run_capture_loop(pid, producer, stop_clone, status_clone))
                .expect("failed to spawn process loopback thread");

            Self {
                stop_flag,
                handle: Some(handle),
                target_pid: pid,
                status,
            }
        }

        pub fn stop(mut self) -> Producer<[f32; 2]> {
            self.stop_flag.store(true, Ordering::Relaxed);
            self.handle
                .take()
                .expect("capture handle missing")
                .join()
                .expect("process loopback thread panicked")
        }

        pub fn status_text(&self) -> String {
            self.status
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default()
        }
    }

    impl Drop for ProcessLoopbackCapture {
        fn drop(&mut self) {
            self.stop_flag.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn set_status(status: &Arc<Mutex<String>>, msg: impl Into<String>) {
        if let Ok(mut g) = status.lock() {
            *g = msg.into();
        }
    }

    fn run_capture_loop(
        pid: u32,
        mut producer: Producer<[f32; 2]>,
        stop_flag: Arc<AtomicBool>,
        status: Arc<Mutex<String>>,
    ) -> Producer<[f32; 2]> {
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        }

        if let Err(err) = run_capture_inner(pid, &mut producer, &stop_flag, &status) {
            set_status(&status, format!("App capture error: {err}"));
        }

        unsafe {
            CoUninitialize();
        }
        producer
    }

    fn run_capture_inner(
        pid: u32,
        producer: &mut Producer<[f32; 2]>,
        stop_flag: &Arc<AtomicBool>,
        status: &Arc<Mutex<String>>,
    ) -> Result<(), String> {
        let act_event = unsafe { CreateEventW(None, false, false, None) }
            .map_err(|e| format!("CreateEventW failed: {e}"))?;

        let mut act_params = AUDIOCLIENT_ACTIVATION_PARAMS {
            ActivationType: AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
            Anonymous: AUDIOCLIENT_ACTIVATION_PARAMS_0 {
                ProcessLoopbackParams: AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS {
                    TargetProcessId: pid,
                    ProcessLoopbackMode: PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
                },
            },
        };

        // Stack-allocated VT_BLOB PROPVARIANT (never calls PropVariantClear on stack memory).
        let raw_pv = RawBlobPropVariant {
            vt: VT_BLOB.0,
            reserved1: 0,
            reserved2: 0,
            reserved3: 0,
            cb_size: std::mem::size_of::<AUDIOCLIENT_ACTIVATION_PARAMS>() as u32,
            p_blob_data: (&mut act_params as *mut AUDIOCLIENT_ACTIVATION_PARAMS).cast::<u8>(),
        };

        let result_slot: Arc<Mutex<Option<Result<SendAudioClient, String>>>> =
            Arc::new(Mutex::new(None));
        let handler: IActivateAudioInterfaceCompletionHandler = ActivationHandler {
            event: act_event,
            result: Arc::clone(&result_slot),
        }
        .into();

        let _async_op = unsafe {
            ActivateAudioInterfaceAsync(
                VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
                &IAudioClient::IID,
                Some((&raw_pv as *const RawBlobPropVariant).cast::<PROPVARIANT>()),
                &handler,
            )
        }
        .map_err(|e| {
            unsafe {
                let _ = CloseHandle(act_event);
            }
            format!("ActivateAudioInterfaceAsync failed (requires Windows 10 2004+ / Win11): {e}")
        })?;

        unsafe {
            WaitForSingleObject(act_event, 3000);
            let _ = CloseHandle(act_event);
        }

        let audio_client = result_slot
            .lock()
            .ok()
            .and_then(|mut g| g.take())
            .ok_or_else(|| "Timed out waiting for process loopback activation".to_string())??
            .0;

        let wfx = WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_IEEE_FLOAT,
            nChannels: 2,
            nSamplesPerSec: PROCESS_LOOPBACK_SR_HZ,
            nAvgBytesPerSec: PROCESS_LOOPBACK_SR_HZ * 8,
            nBlockAlign: 8,
            wBitsPerSample: 32,
            cbSize: 0,
        };

        let flags = AUDCLNT_STREAMFLAGS_LOOPBACK
            | AUDCLNT_STREAMFLAGS_EVENTCALLBACK
            | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
            | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;

        unsafe {
            // 20 ms buffer duration (in 100-ns units)
            audio_client
                .Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 200_000, 0, &wfx, None)
                .map_err(|e| format!("IAudioClient::Initialize failed: {e}"))?;
        }

        let sample_event = unsafe { CreateEventW(None, false, false, None) }
            .map_err(|e| format!("CreateEventW (sample) failed: {e}"))?;

        unsafe {
            audio_client
                .SetEventHandle(sample_event)
                .map_err(|e| format!("SetEventHandle failed: {e}"))?;
        }

        let capture_client: IAudioCaptureClient = unsafe { audio_client.GetService() }
            .map_err(|e| format!("GetService(IAudioCaptureClient) failed: {e}"))?;

        unsafe {
            audio_client
                .Start()
                .map_err(|e| format!("IAudioClient::Start failed: {e}"))?;
        }

        set_status(status, format!("Capturing PID {pid} (48 kHz stereo)"));

        while !stop_flag.load(Ordering::Relaxed) {
            unsafe {
                WaitForSingleObject(sample_event, 40);
            }
            if stop_flag.load(Ordering::Relaxed) {
                break;
            }
            loop {
                let packet_frames = match unsafe { capture_client.GetNextPacketSize() } {
                    Ok(n) => n,
                    Err(_) => break,
                };
                if packet_frames == 0 {
                    break;
                }
                let mut data_ptr = std::ptr::null_mut();
                let mut num_frames = 0u32;
                let mut buf_flags = 0u32;
                if unsafe {
                    capture_client.GetBuffer(
                        &mut data_ptr,
                        &mut num_frames,
                        &mut buf_flags,
                        None,
                        None,
                    )
                }
                .is_err()
                {
                    break;
                }

                let is_silent = (buf_flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32) != 0;
                if is_silent || data_ptr.is_null() {
                    for _ in 0..num_frames {
                        if producer.push([0.0, 0.0]).is_err() {
                            break;
                        }
                    }
                } else {
                    let samples = unsafe {
                        std::slice::from_raw_parts(
                            data_ptr.cast::<f32>(),
                            (num_frames as usize) * 2,
                        )
                    };
                    for &[raw_l, raw_r] in samples.as_chunks::<2>().0 {
                        let l = if raw_l.is_finite() { raw_l } else { 0.0 };
                        let r = if raw_r.is_finite() { raw_r } else { 0.0 };
                        if producer.push([l, r]).is_err() {
                            break;
                        }
                    }
                }

                let _ = unsafe { capture_client.ReleaseBuffer(num_frames) };
            }
        }

        unsafe {
            let _ = audio_client.Stop();
            let _ = CloseHandle(sample_event);
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use std::io::Read;
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};

    use rtrb::Producer;

    use super::{AppWindowInfo, PROCESS_LOOPBACK_SR_HZ};

    /// Enumerate active audio-playing applications via `pactl list sink-inputs`
    /// (works natively on both PipeWire via `pipewire-pulse` and PulseAudio).
    /// `AppWindowInfo.pid` stores the PulseAudio/PipeWire sink-input index.
    pub fn enumerate_audio_windows() -> Vec<AppWindowInfo> {
        let Ok(out) = Command::new("pactl")
            .args(["list", "sink-inputs"])
            .output()
        else {
            return Vec::new();
        };
        if !out.status.success() {
            return Vec::new();
        }

        let text = String::from_utf8_lossy(&out.stdout);
        let mut apps = Vec::new();
        let mut cur_idx: Option<u32> = None;
        let mut cur_name = String::new();
        let mut cur_bin = String::new();

        let flush = |apps: &mut Vec<AppWindowInfo>,
                     idx: &mut Option<u32>,
                     name: &mut String,
                     bin: &mut String| {
            if let Some(id) = idx.take() {
                if !name.is_empty() || !bin.is_empty() {
                    apps.push(AppWindowInfo {
                        pid: id,
                        title: if name.is_empty() {
                            bin.clone()
                        } else {
                            name.clone()
                        },
                        exe_name: bin.clone(),
                    });
                }
            }
            name.clear();
            bin.clear();
        };

        for line in text.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("Sink Input #") {
                flush(&mut apps, &mut cur_idx, &mut cur_name, &mut cur_bin);
                cur_idx = rest.trim().parse::<u32>().ok();
            } else if let Some(val) = trimmed.strip_prefix("application.name = ") {
                cur_name = val.trim_matches('"').to_string();
            } else if let Some(val) = trimmed.strip_prefix("application.process.binary = ") {
                cur_bin = val.trim_matches('"').to_string();
            }
        }
        flush(&mut apps, &mut cur_idx, &mut cur_name, &mut cur_bin);
        apps
    }

    pub struct ProcessLoopbackCapture {
        stop_flag: Arc<AtomicBool>,
        handle: Option<JoinHandle<Producer<[f32; 2]>>>,
        pub target_pid: u32,
        pub status: Arc<Mutex<String>>,
    }

    impl ProcessLoopbackCapture {
        /// Starts per-app capture on PipeWire / PulseAudio via `parec --monitor-stream=<sink_input_id>`.
        pub fn start(sink_input_id: u32, producer: Producer<[f32; 2]>) -> Self {
            let stop_flag = Arc::new(AtomicBool::new(false));
            let stop_clone = Arc::clone(&stop_flag);
            let status = Arc::new(Mutex::new("Starting PipeWire/PulseAudio capture...".to_string()));
            let status_clone = Arc::clone(&status);

            let handle = thread::Builder::new()
                .name("linux-app-loopback".to_string())
                .spawn(move || {
                    let mut producer = producer;
                    let child = Command::new("parec")
                        .args([
                            "--format=float32le",
                            &format!("--rate={PROCESS_LOOPBACK_SR_HZ}"),
                            "--channels=2",
                            "--latency-msec=15",
                            &format!("--monitor-stream={sink_input_id}"),
                        ])
                        .stdout(Stdio::piped())
                        .stderr(Stdio::null())
                        .spawn();

                    let mut child = match child {
                        Ok(c) => c,
                        Err(e) => {
                            if let Ok(mut g) = status_clone.lock() {
                                *g = format!("parec not available (PipeWire/PulseAudio): {e}");
                            }
                            return producer;
                        }
                    };

                    if let Ok(mut g) = status_clone.lock() {
                        *g = format!("Capturing PipeWire/Pulse stream #{sink_input_id} (48 kHz)");
                    }

                    if let Some(mut stdout) = child.stdout.take() {
                        let mut buf = [0u8; 2048]; // 256 stereo f32 frames
                        while !stop_clone.load(Ordering::Relaxed) {
                            match stdout.read(&mut buf) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    for chunk in buf[..n].chunks_exact(8) {
                                        let l = f32::from_le_bytes([
                                            chunk[0], chunk[1], chunk[2], chunk[3],
                                        ]);
                                        let r = f32::from_le_bytes([
                                            chunk[4], chunk[5], chunk[6], chunk[7],
                                        ]);
                                        let l = if l.is_finite() { l } else { 0.0 };
                                        let r = if r.is_finite() { r } else { 0.0 };
                                        let _ = producer.push([l, r]);
                                    }
                                }
                            }
                        }
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                    producer
                })
                .expect("failed to spawn linux app capture thread");

            Self {
                stop_flag,
                handle: Some(handle),
                target_pid: sink_input_id,
                status,
            }
        }

        pub fn stop(mut self) -> Producer<[f32; 2]> {
            self.stop_flag.store(true, Ordering::Relaxed);
            self.handle
                .take()
                .expect("capture handle missing")
                .join()
                .expect("linux app capture thread panicked")
        }

        pub fn status_text(&self) -> String {
            self.status.lock().map(|g| g.clone()).unwrap_or_default()
        }
    }

    impl Drop for ProcessLoopbackCapture {
        fn drop(&mut self) {
            self.stop_flag.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
mod imp {
    use rtrb::Producer;
    use super::AppWindowInfo;

    /// macOS (14.2+ CoreAudio Process Tap / ScreenCaptureKit) placeholder:
    /// requires macOS System Audio Recording TCC permission & CoreAudio FFI.
    pub fn enumerate_audio_windows() -> Vec<AppWindowInfo> {
        Vec::new()
    }

    pub struct ProcessLoopbackCapture {
        producer: Option<Producer<[f32; 2]>>,
        pub target_pid: u32,
    }

    impl ProcessLoopbackCapture {
        pub fn start(pid: u32, producer: Producer<[f32; 2]>) -> Self {
            Self {
                producer: Some(producer),
                target_pid: pid,
            }
        }

        pub fn stop(mut self) -> Producer<[f32; 2]> {
            self.producer.take().expect("producer missing")
        }

        pub fn status_text(&self) -> String {
            "macOS: use BlackHole virtual input or macOS 14.2+ CoreAudio Process Tap".to_string()
        }
    }
}

pub use imp::{enumerate_audio_windows, ProcessLoopbackCapture};
