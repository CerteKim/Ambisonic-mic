use std::sync::atomic::{AtomicBool, Ordering};

/// Pending actions triggered from the native system tray icon or menu.
#[derive(Debug, Default)]
pub struct TraySignals {
    pub toggle_show: AtomicBool,
    pub force_show: AtomicBool,
    pub toggle_mute: AtomicBool,
    pub quit: AtomicBool,
}

#[cfg(target_os = "windows")]
mod imp {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{mpsc, Arc};

    use eframe::egui;
    use tray_icon::menu::{Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem};
    use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};

    use super::TraySignals;
    use crate::i18n::Language;
    use crate::WINDOW_TITLE;

    type Hwnd = *mut std::ffi::c_void;
    const SW_HIDE: i32 = 0;
    const SW_SHOW: i32 = 5;
    const SW_RESTORE: i32 = 9;
    const WM_CLOSE: u32 = 0x0010;
    const WM_QUIT: u32 = 0x0012;
    const WM_APP_UPDATE_LANG: u32 = 0x8001;

    #[repr(C)]
    #[derive(Default)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Msg {
        hwnd: Hwnd,
        message: u32,
        wparam: usize,
        lparam: isize,
        time: u32,
        pt: Point,
        lprivate: u32,
    }

    #[link(name = "user32")]
    extern "system" {
        fn FindWindowW(lp_class_name: *const u16, lp_window_name: *const u16) -> Hwnd;
        fn ShowWindow(hwnd: Hwnd, n_cmd_show: i32) -> i32;
        fn SetForegroundWindow(hwnd: Hwnd) -> i32;
        fn IsWindowVisible(hwnd: Hwnd) -> i32;
        fn PostMessageW(hwnd: Hwnd, msg: u32, wparam: usize, lparam: isize) -> i32;
        fn PostThreadMessageW(id_thread: u32, msg: u32, wparam: usize, lparam: isize) -> i32;
        fn GetMessageW(lp_msg: *mut Msg, hwnd: Hwnd, msg_min: u32, msg_max: u32) -> i32;
        fn TranslateMessage(lp_msg: *const Msg) -> i32;
        fn DispatchMessageW(lp_msg: *const Msg) -> isize;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> Hwnd;
        fn GetCurrentThreadId() -> u32;
        fn SetProcessWorkingSetSize(
            h_process: Hwnd,
            dw_minimum_working_set_size: usize,
            dw_maximum_working_set_size: usize,
        ) -> i32;
    }

    /// Ask Windows to trim unused UI/font/GPU-staging pages from the active working set
    /// when minimized to tray. Hot real-time audio buffers stay resident.
    pub fn win32_trim_working_set() {
        // SAFETY: Passing (usize::MAX, usize::MAX) i.e. (-1, -1) is the documented Win32 API
        // for trimming the current process's working set safely.
        unsafe {
            let proc = GetCurrentProcess();
            SetProcessWorkingSetSize(proc, usize::MAX, usize::MAX);
        }
    }

    fn find_app_hwnd() -> Hwnd {
        let wide: Vec<u16> = OsStr::new(WINDOW_TITLE)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is NUL-terminated UTF-16, and null class name matches any window class.
        unsafe { FindWindowW(std::ptr::null(), wide.as_ptr()) }
    }

    /// Directly restore and focus the native Win32 window so hidden windows wake up immediately
    /// even when `winit` is not delivering `RedrawRequested` to a hidden `HWND`.
    pub fn win32_show_window() {
        let hwnd = find_app_hwnd();
        if !hwnd.is_null() {
            // SAFETY: Valid HWND returned by FindWindowW.
            unsafe {
                ShowWindow(hwnd, SW_SHOW);
                ShowWindow(hwnd, SW_RESTORE);
                SetForegroundWindow(hwnd);
            }
        }
    }

    pub fn win32_hide_window() {
        let hwnd = find_app_hwnd();
        if !hwnd.is_null() {
            // SAFETY: Valid HWND returned by FindWindowW.
            unsafe {
                ShowWindow(hwnd, SW_HIDE);
            }
        }
    }

    fn win32_is_visible() -> bool {
        let hwnd = find_app_hwnd();
        if hwnd.is_null() {
            false
        } else {
            // SAFETY: Valid HWND returned by FindWindowW.
            unsafe { IsWindowVisible(hwnd) != 0 }
        }
    }

    fn win32_post_close() {
        let hwnd = find_app_hwnd();
        if !hwnd.is_null() {
            // SAFETY: Valid HWND returned by FindWindowW.
            unsafe {
                ShowWindow(hwnd, SW_SHOW);
                PostMessageW(hwnd, WM_CLOSE, 0, 0);
            }
        }
    }

    pub struct TrayController {
        available: Arc<AtomicBool>,
        tray_thread_id: Arc<AtomicU32>,
        lang_tx: mpsc::Sender<Language>,
        pub signals: Arc<TraySignals>,
    }

    impl TrayController {
        pub fn new(ctx: egui::Context, lang: Language) -> Self {
            let signals = Arc::new(TraySignals::default());
            let available = Arc::new(AtomicBool::new(false));
            let tray_thread_id = Arc::new(AtomicU32::new(0));
            let (lang_tx, lang_rx) = mpsc::channel::<Language>();

            let avail_c = Arc::clone(&available);
            let tid_c = Arc::clone(&tray_thread_id);
            let sig_c = Arc::clone(&signals);
            let ctx_c = ctx;

            // Spawn a dedicated Win32 message-pump thread for the TrayIcon so right-clicking
            // the tray (`TrackPopupMenu` modal loop) NEVER blocks the main eframe/wgpu UI thread!
            let _ = std::thread::Builder::new()
                .name("tray-ui-pump".to_string())
                .spawn(move || {
                    // SAFETY: Pure Win32 query returning current OS thread ID.
                    let tid = unsafe { GetCurrentThreadId() };
                    tid_c.store(tid, Ordering::Release);

                    let s = lang.strings();
                    let id_show = MenuId::new("ambisonic_show_hide");
                    let id_mute = MenuId::new("ambisonic_toggle_mute");
                    let id_quit = MenuId::new("ambisonic_quit");

                    let item_show =
                        MenuItem::with_id(id_show.clone(), s.tray_show_hide, true, None);
                    let item_mute =
                        MenuItem::with_id(id_mute.clone(), s.tray_toggle_mute, true, None);
                    let item_quit = MenuItem::with_id(id_quit.clone(), s.tray_quit, true, None);

                    let menu = Menu::new();
                    let _ = menu.append(&item_show);
                    let _ = menu.append(&item_mute);
                    let _ = menu.append(&PredefinedMenuItem::separator());
                    let _ = menu.append(&item_quit);

                    let icon = build_tray_icon_rgba();
                    let tray = TrayIconBuilder::new()
                        .with_menu(Box::new(menu))
                        .with_tooltip("Ambisonic Virtual Mic")
                        .with_icon(icon)
                        .build()
                        .ok();

                    if tray.is_none() {
                        return;
                    }
                    avail_c.store(true, Ordering::Release);

                    // Listener thread 1: tray icon left click / double-click
                    let sig_click = Arc::clone(&sig_c);
                    let ctx_click = ctx_c.clone();
                    std::thread::spawn(move || {
                        let rx = TrayIconEvent::receiver();
                        while let Ok(ev) = rx.recv() {
                            let should_show = matches!(
                                ev,
                                TrayIconEvent::Click {
                                    button: MouseButton::Left,
                                    button_state: MouseButtonState::Up,
                                    ..
                                } | TrayIconEvent::DoubleClick {
                                    button: MouseButton::Left,
                                    ..
                                }
                            );
                            if should_show {
                                sig_click.force_show.store(true, Ordering::Relaxed);
                                win32_show_window();
                                ctx_click.request_repaint();
                            }
                        }
                    });

                    // Listener thread 2: tray context menu events
                    let sig_menu = Arc::clone(&sig_c);
                    let ctx_menu = ctx_c;
                    std::thread::spawn(move || {
                        let rx = MenuEvent::receiver();
                        while let Ok(ev) = rx.recv() {
                            if ev.id == id_show {
                                if win32_is_visible() {
                                    sig_menu.toggle_show.store(true, Ordering::Relaxed);
                                    ctx_menu.request_repaint();
                                } else {
                                    sig_menu.force_show.store(true, Ordering::Relaxed);
                                    win32_show_window();
                                    ctx_menu.request_repaint();
                                }
                            } else if ev.id == id_mute {
                                sig_menu.toggle_mute.store(true, Ordering::Relaxed);
                                ctx_menu.request_repaint();
                            } else if ev.id == id_quit {
                                sig_menu.quit.store(true, Ordering::Relaxed);
                                win32_post_close();
                                ctx_menu.request_repaint();
                            }
                        }
                    });

                    // Dedicated Win32 message loop for the tray HWND
                    let mut msg = Msg {
                        hwnd: std::ptr::null_mut(),
                        message: 0,
                        wparam: 0,
                        lparam: 0,
                        time: 0,
                        pt: Point::default(),
                        lprivate: 0,
                    };
                    // SAFETY: Standard Win32 GetMessageW/TranslateMessage/DispatchMessageW loop
                    // on this thread's own message queue; exits cleanly on WM_QUIT.
                    unsafe {
                        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                            if msg.message == WM_APP_UPDATE_LANG {
                                while let Ok(new_lang) = lang_rx.try_recv() {
                                    let st = new_lang.strings();
                                    item_show.set_text(st.tray_show_hide);
                                    item_mute.set_text(st.tray_toggle_mute);
                                    item_quit.set_text(st.tray_quit);
                                }
                            } else {
                                TranslateMessage(&msg);
                                DispatchMessageW(&msg);
                            }
                        }
                    }
                    drop(tray);
                });

            Self {
                available,
                tray_thread_id,
                lang_tx,
                signals,
            }
        }

        pub fn is_available(&self) -> bool {
            self.available.load(Ordering::Acquire)
        }

        pub fn update_language(&self, lang: Language) {
            let _ = self.lang_tx.send(lang);
            let tid = self.tray_thread_id.load(Ordering::Acquire);
            if tid != 0 {
                // SAFETY: Valid Win32 thread ID for our tray pump thread.
                unsafe {
                    PostThreadMessageW(tid, WM_APP_UPDATE_LANG, 0, 0);
                }
            }
        }
    }

    impl Drop for TrayController {
        fn drop(&mut self) {
            let tid = self.tray_thread_id.load(Ordering::Acquire);
            if tid != 0 {
                // SAFETY: Posting WM_QUIT exits the tray thread's GetMessageW loop cleanly.
                unsafe {
                    PostThreadMessageW(tid, WM_QUIT, 0, 0);
                }
            }
        }
    }

    /// Render Variant B monochrome Ambisonic silhouette icon at 32x32 RGBA for the system tray.
    fn build_tray_icon_rgba() -> Icon {
        let rgba = crate::icon::render_app_icon_rgba(32);
        Icon::from_rgba(rgba, 32, 32).expect("valid 32x32 RGBA tray icon")
    }
}

#[cfg(not(target_os = "windows"))]
mod imp {
    use std::sync::Arc;

    use eframe::egui;

    use super::TraySignals;
    use crate::i18n::Language;

    pub fn win32_show_window() {}
    pub fn win32_hide_window() {}
    pub fn win32_trim_working_set() {}

    pub struct TrayController {
        pub signals: Arc<TraySignals>,
    }

    impl TrayController {
        pub fn new(_ctx: egui::Context, _lang: Language) -> Self {
            Self {
                signals: Arc::new(TraySignals::default()),
            }
        }

        pub fn is_available(&self) -> bool {
            false
        }

        pub fn update_language(&self, _lang: Language) {}
    }
}

pub use imp::{win32_hide_window, win32_show_window, win32_trim_working_set, TrayController};

impl TraySignals {
    pub fn take_toggle_show(&self) -> bool {
        self.toggle_show.swap(false, Ordering::Relaxed)
    }

    pub fn take_force_show(&self) -> bool {
        self.force_show.swap(false, Ordering::Relaxed)
    }

    pub fn take_toggle_mute(&self) -> bool {
        self.toggle_mute.swap(false, Ordering::Relaxed)
    }

    pub fn is_quit_requested(&self) -> bool {
        self.quit.load(Ordering::Relaxed)
    }
}
