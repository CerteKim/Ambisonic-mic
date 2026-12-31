# Ambisonic Virtual Mic

![](./docs/Ambisonic-mic.png)

基于 **Rust + egui + wgpu** 的高性能原生 Ambisonic 虚拟麦克风与实时人声效果器软件。  
专为 **Saramonic SR-VRMIC（4 通道正四面体 A-Format 麦克风）+ Zoom AMS-44（4 路声卡）** 打造，同时支持标准单声道 / 立体声麦克风直通输入，以及 **OBS 同款按应用音频采集（Process Loopback）与人声侧链闪避**。

---

## 核心特性

### 1. 空间音频与实时低延迟引擎
- **多驱动与多输入模式**：
  - Windows 支持 **ASIO (Direct)**（内置一键呼出 **ASIO 控制面板**）与 **WASAPI**，跨平台支持 CoreAudio / ALSA / PipeWire。
  - 支持 **Ambisonic 4ch (A-Format)**、**立体声直通 (2ch → FX)**、**单声道直通 (1ch → FX)**。
  - 自适应时钟漂移重采样器（无缝桥接 96 kHz ASIO 输入与 48 kHz VB-CABLE 虚拟输出，长时间运行零断音）+ 断流自动看门狗恢复。
- **AmbiX 3D 声场解码与塑形（0 延迟 B-Format 处理）**：
  - 标准 **A-Format → B-Format（AmbiX：ACN `[W, Y, Z, X]` + SN3D）** 转换。
  - 安装朝向预设（竖放 Upright / 倒挂 Inverted / 前指 End-Fire）+ 自由 **Yaw / Pitch / Roll** 3D 旋转。
  - **B-Format 3D 声场塑形**：**定向强化（Directional Focus）**、**定向消音黑洞（Spatial Null，精准屏蔽机箱/空调方向）**、**上下反射抑制（Z-Cut）**、**声场指向性调节**。
  - 多种立体声解码：X/Y 立体声、Spatial Focus (DOA 聚焦)、Mid-Side、双虚拟指向（可调张角、指向性与立体声分离度）。

### 2. 11 级零分配专业人声输出 FX 链（全 FL Studio 风格旋钮）
全部效果器在音频回调内 **零堆分配、无锁运行**，支持单卡勾选启停与右侧折叠收起：
1. **稳态降噪（Steady Denoiser）**：5.3 ms STFT 维纳谱减 + 立体声同相掩码 + **松手后 0.35 秒防鼠标点击延迟**采样底噪指纹（专治风扇/空调白噪）。
2. **噪声门（Noise Gate）**：立体声联动 + 4 dB 迟滞防抖。
3. **嘶声消除（De-Hiss）**：零相位互补分频高频动态向下扩展器。
4. **5 段参量均衡（5-Band EQ）**：**低切 `L.CUT` + 低/中/高频（可调频率、增益与带宽 `BW/Q`）+ 高切 `H.CUT`**，带 **FabFilter Pro-Q 风格 5 节点交互曲线**（支持曲线拖拽 + 滚轮调 Q + 纯麦克风实时频谱背景）。
5. **齿音消除（De-Esser）**：分频侧链动态衰减，不发闷。
6. **电音修音（Auto-Tune）**：实时 YIN 基频检测 + 12 调 × 4 音阶量化 + 实时音高显示（`G#4 -> A4`）。
7. **变声器（RoVee 风格）**：独立音高移调（Pitch）+ STFT 频谱包络共振峰（Formant）+ 机器人模式（Robot），内置女声/萝莉/大叔/机器人预设。
8. **立体声联动压缩（Stereo-Linked Comp）**：软拐点压缩，完整保留立体声声像。
9. **饱和度 & 空气感（Warmth & Air）**：模拟磁带/电子管软饱和 + 11.5 kHz 空气感高频激励。
10. **立体声回音（Stereo Echo）**：支持 Ping-Pong 乒乓立体声与暗度滤波。
11. **立体声混响（Fruity Reeverb 风格）**：8 路低通梳状 + 4 路全通扩散，带 3D 房间透视与 RT60 衰减包络可视化及 3 套空间预设。

### 3. 应用音频采集（伴奏旁路混音）+ 人声侧链压缩
- **无需额外虚拟播放设备**：
  - **Windows (Win10 2004+ / Win11)**：原生 WASAPI Process Loopback 按进程树采集（如网易云音乐、Chrome、游戏等），运行中可热切换目标窗口。
  - **Linux**：支持 PipeWire（`pipewire-pulse`）与 PulseAudio（`pactl` + `parec --monitor-stream`）。
- **专业旁路路由**：
  - 采集到的应用音频**完全绕过麦克风 FX 链**，仅经过专属的 **伴奏音量 (`GAIN`)**、**75% 重叠相位声码器变调 (`PITCH`)** 与 **人声侧链压缩 (`Sidechain Ducking`，支持全域压低 / Trackspacer 风格人声频段挖空，以及双声道联动/独立开关)**，最后混入主输出。
  - 独立 **「伴奏送入侦听 (Monitor)」** 开关：默认侦听只听麦克风效果，避免与系统原声重音。

### 4. 硬件加速 3D 视图、频谱仪与低占用设计
- **`wgpu` 3D 空间视口**：渲染真实 `mic.stl` 麦克风模型、四面体振膜轴、立体声极坐标拾音瓣、实时 DOA 声源指示、绿色聚焦光锥与红色消音盾。
- **实时 64 段对数频谱仪（RTA）**：支持峰值保持线与鼠标悬停十字准星精确 `Hz / dB` 读数；EQ 内嵌纯麦克风频谱，底部显示主输出频谱。
- **FL Studio 风格阻尼电平表 + 一体化混音台推子**、响应式 1/2/3 列宽屏布局、**系统托盘后台常驻 + 工作集自动瘦身**、3D 懒加载、配置自动保存与**简/繁/英三语切换**。

---

## 信号流向

```text
[麦克风 4ch / 2ch / 1ch]
       │
       ▼
[3D B-Format 声场塑形 (Focus / Null / Z-Cut) → 立体声解码 → 80 Hz HPF → 11 级输出 FX 链]
       │
       ├────────────────────────────────────────────► [侦听输出 (耳机)]
       │                                                     ▲
       ▼                                                     │ (可选: 伴奏送入侦听)
     (+) ◄── [应用音频采集 → 伴奏 GAIN → Phase Vocoder 变调 → 人声侧链闪避]
       │         (完全绕过麦克风输出 FX 链)
       ▼
[主输出 (例如 VB-CABLE Input → 系统虚拟麦克风 CABLE Output)]
```

---

## 硬件连接与前置准备

### 1. 麦克风与声卡接线
将 **Saramonic SR-VRMIC** 的 4 路 XLR 按编号接入 **Zoom AMS-44**（1→1, 2→2, 3→3, 4→4）：

| 声卡通道 | 麦克风编号 | 空间方位（竖放 Upright） | 单位方向向量 $(x, y, z)$ |
| :---: | :---: | :--- | :--- |
| Ch 1 | **1** | **FLU**（前-左-上） | $(+1, +1, +1) / \sqrt{3}$ |
| Ch 2 | **2** | **FRD**（前-右-下） | $(+1, -1, -1) / \sqrt{3}$ |
| Ch 3 | **3** | **BLD**（后-左-下） | $(-1, +1, -1) / \sqrt{3}$ |
| Ch 4 | **4** | **BRU**（后-右-上） | $(-1, -1, +1) / \sqrt{3}$ |

- 声卡 4 路开启 **48V 幻象供电**，4 个硬件增益旋钮尽量拧到相同刻度（细微差异可在软件底部电平推子逐通道微调）。

### 2. 安装虚拟麦克风管道（Windows）
1. 从 https://vb-audio.com/Cable/ 下载并安装免费的 **VB-CABLE**。
2. 运行本软件时，输出设备选 **`CABLE Input`**；在 OBS / 微信 / Discord / Zoom 里将麦克风选为 **`CABLE Output`** 即可。

---

## 构建与运行

### 基础环境
- Rust 工具链（`rustup`），Windows 需安装 Visual Studio Build Tools (MSVC)。

### Windows ASIO 支持（可选）
Windows 构建默认启用了 `cpal` 的 `asio` 特性，需要本地准备：
1. 安装 **LLVM**（用于 `bindgen` 解析头文件，默认路径 `C:/Program Files/LLVM/bin`）。
2. 从 [Steinberg 官网](https://www.steinberg.net/developers/) 下载 **ASIO SDK**，解压到仓库根目录的 `vendor/asiosdk/ASIOSDK`（`vendor/` 已加入 `.gitignore`，不会提交到 Git）。

*(若不需要 ASIO，可移除 `Cargo.toml` 中 Windows `cpal` 的 `features = ["asio"]`，即可纯 WASAPI 零额外依赖构建。)*

```powershell
# 运行全部 30 项单元测试（覆盖 A→B、旋转、3D 声场塑形、全套 FX、频谱仪、变调、侧链闪避等）
cargo test

# 检查与 Clippy 静态检查
cargo clippy --all-targets

# Release 模式编译运行（最佳实时性能）
cargo run --release
```

---

## 项目结构

```text
src/
├── main.rs                    # 程序入口、eframe/wgpu 低功耗与窗口图标配置
├── app.rs                     # egui 工作室界面（FL 旋钮、5 段 EQ 曲线、频谱仪、推子、自适应布局）
├── state.rs                   # 音频/UI 线程无锁原子参数与实时遥测状态
├── config.rs                  # 零依赖 key=value 配置持久化
├── i18n.rs                    # 编译期校验的简/繁/英三语翻译表
├── icon.rs                    # 矢量超采样应用/托盘图标光栅化器
├── tray.rs                    # Windows 系统托盘控制与工作集内存裁剪
├── dsp/
│   ├── mod.rs                 # A→B (AmbiX)、四元数旋转、B-Format 3D 塑形、立体声解码、DOA
│   ├── fx.rs                  # 噪声门、De-Hiss、5 段参量 EQ、De-Esser、压缩、饱和空气感、回音、混响
│   ├── denoise.rs             # STFT 维纳稳态降噪（含 0.35s 避点击声采样）
│   ├── spectrum.rs            # 64 段对数实时 FFT 频谱分析器
│   ├── autotune.rs            # YIN 实时基频检测与音阶量化 Auto-Tune
│   ├── voice_changer.rs       # RoVee 风格 Pitch + Formant + Robot 变声器
│   └── ducking.rs             # 人声侧链闪避（全域/频段/联动）与 75% 重叠 Phase Vocoder 变调器
├── audio/
│   ├── mod.rs                 # WASAPI / ASIO 设备枚举、自适应重采样、看门狗与实时混音回调
│   └── process_loopback.rs    # 跨平台应用音频采集（Win Process Loopback / Linux PipeWire & PulseAudio）
└── render/
    ├── mod.rs                 # wgpu 3D 渲染管线、轨道相机、深度箭矢、极坐标瓣与 Focus/Null 可视化
    ├── stl.rs                 # 嵌入式 assets/mic.stl 二进制网格解析
    └── *.wgsl                 # 3D 网格、线框与离屏 Blit 着色器
assets/
├── icon.svg                   # 矢量应用/托盘图标
├── mic.stl                    # Saramonic SR-VRMIC 3D 模型（编译期嵌入）
└── mic.blend                  # Blender 源模型文件
```

---

## 许可证与第三方声明

本项目源码基于 **[MIT License](LICENSE)** 开源。

- **3D 麦克风模型（`assets/mic.stl` / `assets/mic.blend`）**：源自 Thingiverse 模型 https://www.thingiverse.com/thing:2568132 ，遵循原模型的相应许可协议。
- **Steinberg ASIO SDK**：属于 Steinberg Media Technologies GmbH 专有许可协议，本仓库不包含也不分发 ASIO SDK 源码，仅在本地构建时由用户自行放置于 `vendor/` 目录。
