#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod audio;
mod config;
mod dsp;
mod i18n;
mod icon;
mod osc;
mod render;
mod state;
mod tray;

use std::sync::Arc;

use eframe::egui;
use eframe::egui_wgpu;
use eframe::wgpu;

pub const WINDOW_TITLE: &str = "Ambisonic Virtual Mic — Saramonic SR-VRMIC";

fn main() -> eframe::Result<()> {
    let wgpu_setup = egui_wgpu::WgpuSetup::CreateNew(egui_wgpu::WgpuSetupCreateNew {
        power_preference: wgpu::PowerPreference::LowPower,
        device_descriptor: Arc::new(|adapter| {
            let base_limits = if adapter.get_info().backend == wgpu::Backend::Gl {
                wgpu::Limits::downlevel_webgl2_defaults()
            } else {
                wgpu::Limits::default()
            };
            wgpu::DeviceDescriptor {
                label: Some("ambisonic wgpu device"),
                required_features: wgpu::Features::default(),
                required_limits: wgpu::Limits {
                    max_texture_dimension_2d: 4096,
                    ..base_limits
                },
                // Prefer compact GPU/RAM memory blocks over large pre-allocated slabs.
                memory_hints: wgpu::MemoryHints::MemoryUsage,
            }
        }),
        ..Default::default()
    });

    let window_icon = egui::IconData {
        rgba: icon::render_app_icon_rgba(64),
        width: 64,
        height: 64,
    };

    let startup_cfg = config::AppConfig::load();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(WINDOW_TITLE)
            .with_icon(Arc::new(window_icon))
            .with_inner_size([startup_cfg.window_width, startup_cfg.window_height])
            .with_maximized(startup_cfg.window_maximized)
            .with_min_inner_size([360.0, 540.0]),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: egui_wgpu::WgpuConfiguration {
            // AutoNoVsync prefers Mailbox (non-blocking triple-buffered) on Windows DX12/Vulkan,
            // preventing VSync Present() from stalling Windows' modal window-drag message loop.
            present_mode: wgpu::PresentMode::AutoNoVsync,
            desired_maximum_frame_latency: Some(1),
            wgpu_setup,
            ..Default::default()
        },
        ..Default::default()
    };

    eframe::run_native(
        "Ambisonic Virtual Mic",
        options,
        Box::new(|cc| Ok(Box::new(app::AmbisonicApp::new(cc)))),
    )
}
