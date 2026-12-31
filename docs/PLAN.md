# Ambisonic Virtual Mic 开发计划

本项目旨在将 **Saramonic SR-VRMIC（4 通道 A-format Ambisonic 麦克风）** + **Zoom AMS-44（4 路声卡）** 转换为一个高性能、低延迟的 **2 声道虚拟麦克风软件**，并提供精确的 **3D 空间状态与声场可视化**。

---

## 技术选型

- **语言**：Rust（零 GC、实时音频确定性延迟、内存安全）
- **UI & 3D 渲染**：`eframe`（`egui` + `wgpu`，原生 DX12/Vulkan 硬件加速，后台最小化可做到 GPU 0% 占用）
- **数学库**：`glam`（四元数姿态旋转、3D 投影、向量计算）
- **音频 I/O**：`cpal`（WASAPI 优先，后续按需开启 ASIO feature）+ `rtrb`（无锁环形缓冲区）
- **虚拟麦克风通道**：VB-CABLE（输出到 `CABLE Input`，系统应用选择 `CABLE Output`）

---

## 分阶段里程碑

### Phase 0：文档与工程骨架（已完成）
- [x] 确认 SR-VRMIC 振膜物理编号与几何朝向（1=FLU, 2=FRD, 3=BLD, 4=BRU）
- [x] 编写 `docs/PLAN.md`、`README.md`、`AGENTS.md`
- [x] 搭建 Rust + `eframe` (`egui` + `wgpu`) 模块化工程骨架
- [x] 实现核心 DSP 数学模块（A→B AmbiX SN3D、3D 旋转、B→Stereo 虚拟指向解码、DOA 强度向量）并通过单元测试
- [x] 跑通 `wgpu` 3D 视口基础渲染（四面体振膜朝向、XYZ 声学坐标轴、虚拟立体声指向方向、轨道相机）

### Phase 1：实时音频链路打通（已完成）
- [x] 枚举本机音频输入/输出设备，识别 Zoom AMS-44（4 通道）与 VB-CABLE（2 通道）
- [x] 4 通道同步采集 → 无锁环形缓冲区（`rtrb`）→ DSP 处理 → 2 通道输出到 VB-CABLE
- [x] 时钟漂移监测与轻量缓冲保护（防止 AMS-44 硬件时钟与 VB-CABLE 系统时钟长时间运行产生爆音）
- [x] 可选耳机监听直通输出（不经过 VB-CABLE 额外缓冲，独立侦听音量与实时开关）
- [x] 每通道独立增益微调（±12 dB）与 80Hz 高通滤波、防爆音软限幅

### Phase 2：高精度 3D 空间可视化
- [ ] 在 `wgpu` 中渲染半透明 **3D 指向性曲面（Polar Pattern Mesh）**，实时反映 X/Y、M/S、ORTF、双心形张角与指向系数变化
- [ ] 实时绘制 **DOA（Direction of Arrival）声源主方向向量与能量热区**
- [ ] 麦克风安装姿态可视化（竖放 Upright / 倒挂 Inverted / 前指 End-fire + Yaw/Pitch/Roll 实时同步）
- [ ] 1/2/3/4 振膜独立电平颜色/脉冲反馈，辅助肉眼核对物理接线顺序

### Phase 3：类驱动体验与稳定性打磨
- [x] 系统托盘常驻与“关闭窗口最小化到托盘（暂停 3D 渲染、GPU 0%）”
- [x] 可手动关闭 3D 显示进入低功耗模式（0 GPU 3D 渲染开销，窗体自动收起）
- [x] 配置自动保存与恢复（设备选择、增益微调、姿态、解码模式、侦听、FX 链与 3D 视角）
- [x] 采样率自动重采样与声道数异常提示（如检测到非 4 通道输入或 96k/48k 不匹配）
- [ ] 交互式校准向导（依次轻触/对 1/2/3/4 振膜说话验证通道顺序与极性）

### Phase 4：进阶扩展（可选）
- [x] ASIO 低延迟采集后端支持（通过 `cpal` 的 `asio` feature，支持 WASAPI / ASIO 热切换）
- [ ] HRTF 双耳 3D 模式（基于 KU100/SOFA HRIR 卷积，适合耳机沉浸听感）
- [ ] A-format 振膜非重合高频补偿滤波器
- [ ] Windows 原生虚拟音频驱动调研（基于微软 `SysVAD`）
