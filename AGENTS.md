# AGENTS.md

Guidelines and technical invariants for AI coding agents working in this repository.

## Project Overview

A native high-performance Ambisonic virtual microphone and real-time vocal studio application written in **Rust (`eframe` = `egui` + `wgpu`)**.
- **Hardware target**: **Saramonic SR-VRMIC** (4-channel tetrahedral A-format mic) connected 1:1 to **Zoom AMS-44** (4-channel interface), plus Direct Stereo (2ch) and Direct Mono (1ch) bypass input modes.
- **Audio backends**: Windows **ASIO (Direct)** (with native `ASIOControlPanel()` launcher) and **WASAPI**, plus CoreAudio (macOS) and ALSA/PipeWire (Linux) via `cpal`.
- **Per-app audio capture**: OBS-style per-application audio capture (`src/audio/process_loopback.rs`: Windows WASAPI Process Loopback, Linux PipeWire/PulseAudio `pactl` + `parec`) that **bypasses the mic Output FX chain**, passes through dedicated app `GAIN`, 75%-overlap Phase Vocoder `PITCH`, and Mic → App `Sidechain Ducking` (Full-Band or Freq-Band, Stereo-Linked or Dual-Mono), and mixes into the final main output (with an optional route-to-monitor toggle).
- **Output target**: 2-channel stereo audio routed to a virtual audio device (e.g. **VB-CABLE** `CABLE Input` → system mic `CABLE Output`) + optional low-latency headphone monitor.
- **Visualization**: Hardware-accelerated `wgpu` 3D viewport (`mic.stl`, capsule axes, virtual stereo pickup vectors & polar lobes, real-time DOA, B-Format Focus cone & Spatial Null shield), plus dual 64-band log-frequency FFT spectrum analyzers (mic-only in 5-Band EQ, master output in bottom RTA).

See `docs/PLAN.md` for roadmap milestones.

---

## Architecture & Module Boundaries

- `src/dsp/`: **Pure, allocation-free DSP math.** No UI, no audio I/O, no GPU types. Thoroughly unit-tested.
  - `mod.rs`: SR-VRMIC A→B (AmbiX ACN/SN3D), quaternion orientation, B-Format 3D Spatial FX (Directional Focus, Spatial Null, Z-Suppress, Directivity), stereo decoding, HPF, DOA.
  - `fx.rs`: Output FX chain (`NoiseGate`, `DeHiss`, 5-Band parametric `EQ` with Low/High Cut + Q/BW, `DeEsser`, `StereoCompressor`, `Warmth & Air`, `StereoEcho`, `StereoReverb`).
  - `denoise.rs`: Zero-allocation STFT Wiener stationary denoiser with 350 ms post-click pre-roll noise learning.
  - `spectrum.rs`: Zero-allocation 64-band log-frequency FFT spectrum analyzer (`SPECTRUM_BANDS = 64`).
  - `autotune.rs`: Zero-allocation decimated YIN pitch detector + musical scale quantizer + stereo pitch shifter.
  - `voice_changer.rs`: Zero-allocation RoVee-style Pitch + STFT Spectral-Envelope Formant + Robotizer.
  - `ducking.rs`: Zero-allocation Mic → App sidechain ducker (Full-Band / Freq-Band, Stereo-Linked / Dual-Mono) and 75%-overlap Stereo Phase Vocoder pitch shifter for captured app audio.
- `src/state.rs`: **Shared parameter & telemetry structures** (`DspParams`, `AtomicDspParams`, `Telemetry`, `AtomicTelemetry`). Must remain lock-free / wait-free on all paths touched by the audio thread.
- `src/audio/`: **Device enumeration, Process Loopback capture, and real-time audio I/O (`cpal` + `rtrb`).** Owns audio callbacks, adaptive clock-drift resampling, ASIO control panel launching, and stream health watchdog.
- `src/render/`: **`wgpu` 3D rendering resources, `stl.rs`, and WGSL shaders** embedded into `egui` via `egui_wgpu::CallbackTrait`. Lazy-initialized via `ensure_init()` when 3D view is enabled.
- `src/app.rs`: **`egui` UI layout and user controls** (FL Studio rotary knobs, interactive 5-band EQ curve, RTA visualizer, damped mixer meter-faders, responsive 1/2/3-column layout, collapsible FX cards).
- `src/config.rs`, `src/i18n.rs`, `src/icon.rs`, `src/tray.rs`: Zero-dependency `key=value` persistence, compile-time tri-lingual translations (`ZhHans`, `ZhHant`, `En`), supersampled icon rasterizer, and Windows system tray + working-set trim.
- `src/main.rs`: Entry point configuring `eframe::NativeOptions` (`LowPower`, `MemoryUsage`, `AutoNoVsync`, window icon).

---

## Critical Technical Invariants

### 1. Acoustic Coordinate System (Ambisonic Standard — Right-Handed, Z-Up)
All DSP math in `src/dsp/` uses the standard Ambisonic coordinate convention:
- **+X**: Front (0° azimuth, 0° elevation)
- **+Y**: Left (+90° azimuth)
- **+Z**: Up (+90° elevation)

### 2. Saramonic SR-VRMIC A-Format Capsule Mapping (Upright)
Channels are 0-indexed in code (`[ch0, ch1, ch2, ch3]` corresponding to physical labels `1, 2, 3, 4`):
- `ch0` (Label **1**, **FLU**): `(+1, +1, +1) / √3`
- `ch1` (Label **2**, **FRD**): `(+1, -1, -1) / √3`
- `ch2` (Label **3**, **BLD**): `(-1, +1, -1) / √3`
- `ch3` (Label **4**, **BRU**): `(-1, -1, +1) / √3`

### 3. B-Format Convention (AmbiX: ACN + SN3D)
Channel order is strictly **ACN**: `[W, Y, Z, X]`.
For ideal coincident cardioid capsules converted to SN3D:
- `W = 0.5 * (FLU + FRD + BLD + BRU)`
- `Y = 0.5 * √3 * (FLU - FRD + BLD - BRU)`
- `Z = 0.5 * √3 * (FLU - FRD - BLD + BRU)`
- `X = 0.5 * √3 * (FLU + FRD - BLD - BRU)`

### 4. Rendering Coordinate Mapping (`wgpu` / Camera Space — Right-Handed, Y-Up)
`src/render/` uses standard graphics Y-up space (`+X_gfx` = Right, `+Y_gfx` = Up, `+Z_gfx` = Toward Viewer/Back).
**Always convert explicitly via `acoustic_to_gfx(v: Vec3) -> Vec3`:**
- `gfx.x = -acoustic.y` (Acoustic Left `+Y` → Screen Left `-X_gfx`)
- `gfx.y =  acoustic.z` (Acoustic Up `+Z` → Screen Up `+Y_gfx`)
- `gfx.z = -acoustic.x` (Acoustic Front `+X` → Into Screen / Forward `-Z_gfx`)

Never mix acoustic coordinates and graphics coordinates ad hoc.

### 5. Real-Time Audio Thread Rules
Inside any audio callback (`src/audio/` and hot paths in `src/dsp/`):
- **NEVER** allocate on the heap (`Vec::push`, `String`, `Box`, `format!`).
- **NEVER** acquire blocking mutexes (`std::sync::Mutex`), perform file/network I/O, or log/print.
- **NEVER** panic on NaN/Inf or unusual channel counts; sanitize or bypass safely.
- Exchange parameters/meters/spectrum with UI via atomics or lock-free ring buffers (`rtrb`).

### 6. Signal Routing & Spectrum Separation Invariants
- **App Audio Bypass**: Captured application audio (`process_loopback.rs`) must **never** enter the microphone Output FX chain (`DspProcessor::process_frame`). It only passes through app `GAIN` → `StereoPitchShifter` → `AppSidechainDucker` before summing with `mic_stereo` at the final main output.
- **Monitor Routing**: Monitor output defaults to `mic_stereo` only; captured app audio is mixed into monitor only when `params.app_route_to_monitor` is enabled.
- **Dual Spectrum Separation**: The 5-Band EQ backdrop spectrum must strictly display `mic_stereo` (`mic_spectrum_u8`), while the bottom master RTA displays `main_stereo` (`spectrum_u8`).

### 7. Windows ASIO & WASAPI Driver Rules
- **ASIO single-instance rule**: Steinberg ASIO allows only one loaded driver instance per process. During ASIO enumeration, drop each `cpal::Device` immediately before querying the next.
- **WASAPI input lookup rule**: Always use `host.input_devices()` (never `host.devices()`) when opening a WASAPI input endpoint, because hardware like Zoom AMS-44 shares the exact same endpoint name for both its 2ch output and 4ch input.
- **Proprietary SDK rule**: Never commit `vendor/` (Steinberg ASIO SDK) into git.

### 8. Background / Idle Performance
- Keep the 3D renderer lightweight and lazy-initialized (`Viewport3DResources::ensure_init`); when minimized to tray or 3D is disabled, release offscreen textures (`release_offscreen`), skip redraws so GPU usage drops to ~0%, and trim idle working set via `win32_trim_working_set()`.

---

## Verification Commands

Always run these after code changes:

```powershell
cargo test
cargo check --all-targets
```

Before finalizing major changes, also run:

```powershell
cargo clippy --all-targets -- -D warnings
```
