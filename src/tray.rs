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
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    use eframe::egui;
    use tray_icon::menu::{Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem};
    use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};

    use super::TraySignals;
    use crate::i18n::Language;
    use crate::WINDOW_TITLE;

    type Hwnd = *mut std::ffi::c_void;
    const SW_HIDE: i32 = 0;
    const SW_SHOW: i32 = 5;
    const SW_RESTORE: i32 = 9;
    const WM_CLOSE: u32 = 0x0010;

    #[link(name = "user32")]
    extern "system" {
        fn FindWindowW(lp_class_name: *const u16, lp_window_name: *const u16) -> Hwnd;
        fn ShowWindow(hwnd: Hwnd, n_cmd_show: i32) -> i32;
        fn SetForegroundWindow(hwnd: Hwnd) -> i32;
        fn IsWindowVisible(hwnd: Hwnd) -> i32;
        fn PostMessageW(hwnd: Hwnd, msg: u32, wparam: usize, lparam: isize) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> Hwnd;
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
        _tray: Option<TrayIcon>,
        item_show: Option<MenuItem>,
        item_mute: Option<MenuItem>,
        item_quit: Option<MenuItem>,
        pub signals: Arc<TraySignals>,
    }

    impl TrayController {
        pub fn new(ctx: egui::Context, lang: Language) -> Self {
            let signals = Arc::new(TraySignals::default());
            let s = lang.strings();

            let id_show = MenuId::new("ambisonic_show_hide");
            let id_mute = MenuId::new("ambisonic_toggle_mute");
            let id_quit = MenuId::new("ambisonic_quit");

            let item_show = MenuItem::with_id(id_show.clone(), s.tray_show_hide, true, None);
            let item_mute = MenuItem::with_id(id_mute.clone(), s.tray_toggle_mute, true, None);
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

            if tray.is_some() {
                // Listener thread 1: tray icon left click / double-click
                let sig_click = Arc::clone(&signals);
                let ctx_click = ctx.clone();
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
                let sig_menu = Arc::clone(&signals);
                let ctx_menu = ctx;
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
            }

            Self {
                _tray: tray,
                item_show: Some(item_show),
                item_mute: Some(item_mute),
                item_quit: Some(item_quit),
                signals,
            }
        }

        pub fn is_available(&self) -> bool {
            self._tray.is_some()
        }

        pub fn update_language(&self, lang: Language) {
            let s = lang.strings();
            if let Some(item) = &self.item_show {
                item.set_text(s.tray_show_hide);
            }
            if let Some(item) = &self.item_mute {
                item.set_text(s.tray_toggle_mute);
            }
            if let Some(item) = &self.item_quit {
                item.set_text(s.tray_quit);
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
