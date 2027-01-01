pub mod stl;

use std::f32::consts::TAU;

use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu;
use eframe::wgpu;
use eframe::wgpu::util::DeviceExt;
use glam::{Mat4, Quat, Vec3, Vec4};

use crate::dsp::{
    az_el_to_acoustic_dir, total_rotation_quat, virtual_mic_directions, CAPSULE_DIRS,
};
use crate::render::stl::{load_mic_stl_vertices, MeshVertex, MIC_STL_BYTES};
use crate::state::{DspParams, Telemetry};

/// Explicit coordinate conversion from Ambisonic acoustic space (+X Front, +Y Left, +Z Up)
/// to wgpu right-handed graphics space (+X Right, +Y Up, -Z Forward).
#[inline]
pub fn acoustic_to_gfx(v: Vec3) -> Vec3 {
    Vec3::new(-v.y, v.z, -v.x)
}

/// Convert a rotation quaternion defined in Ambisonic acoustic space into an equivalent
/// 4x4 rotation matrix in wgpu graphics space (`R_gfx = P * R_acoustic * P^T`).
#[inline]
pub fn acoustic_rot_to_gfx_mat4(rot: Quat) -> Mat4 {
    let p = Mat4::from_cols(
        Vec4::new(0.0, 0.0, -1.0, 0.0), // +X_acoustic -> -Z_gfx
        Vec4::new(-1.0, 0.0, 0.0, 0.0), // +Y_acoustic -> -X_gfx
        Vec4::new(0.0, 1.0, 0.0, 0.0),  // +Z_acoustic -> +Y_gfx
        Vec4::W,
    );
    p * Mat4::from_quat(rot) * p.transpose()
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColorVertex {
    position: [f32; 3],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshUniforms {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
}

/// Interactive orbit camera for the 3D spatial viewport.
#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw: 0.65,
            pitch: 0.42,
            distance: 3.4,
        }
    }
}

impl OrbitCamera {
    pub fn eye_pos(&self) -> Vec3 {
        let cp = self.pitch.cos();
        Vec3::new(
            self.distance * cp * self.yaw.sin(),
            self.distance * self.pitch.sin(),
            self.distance * cp * self.yaw.cos(),
        )
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let eye = self.eye_pos();
        let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh(45.0_f32.to_radians(), aspect.max(0.1), 0.05, 100.0);
        proj * view
    }
}

struct OffscreenTargets {
    width: u32,
    height: u32,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    blit_bind_group: wgpu::BindGroup,
}

/// GPU resources stored in `egui_wgpu::RenderState::renderer`.
pub struct Viewport3DResources {
    color_format: wgpu::TextureFormat,
    line_pipeline: wgpu::RenderPipeline,
    tri_solid_pipeline: wgpu::RenderPipeline,
    tri_alpha_pipeline: wgpu::RenderPipeline,
    line_bind_group: wgpu::BindGroup,
    line_uniform_buffer: wgpu::Buffer,
    line_vertex_buffer: wgpu::Buffer,
    line_vertex_capacity: usize,
    line_scratch: Vec<ColorVertex>,

    solid_tri_vertex_buffer: wgpu::Buffer,
    solid_tri_vertex_capacity: usize,
    solid_tri_scratch: Vec<ColorVertex>,

    tri_vertex_buffer: wgpu::Buffer,
    tri_vertex_capacity: usize,
    tri_scratch: Vec<ColorVertex>,

    mesh_pipeline: wgpu::RenderPipeline,
    mesh_bind_group: wgpu::BindGroup,
    mesh_uniform_buffer: wgpu::Buffer,
    mesh_vertex_buffer: wgpu::Buffer,
    mesh_vertex_count: u32,

    blit_pipeline: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    targets: Option<OffscreenTargets>,
}

impl Viewport3DResources {
    /// Free offscreen 3D color/depth textures and temporary vertex buffers when 3D view is disabled.
    pub fn release_offscreen(render_state: &egui_wgpu::RenderState) {
        if let Some(res) = render_state
            .renderer
            .write()
            .callback_resources
            .get_mut::<Self>()
        {
            res.targets = None;
            res.line_scratch.clear();
            res.line_scratch.shrink_to_fit();
            res.solid_tri_scratch.clear();
            res.solid_tri_scratch.shrink_to_fit();
            res.tri_scratch.clear();
            res.tri_scratch.shrink_to_fit();
        }
        render_state.device.poll(wgpu::Maintain::Wait);
    }

    fn create_targets(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        blit_bgl: &wgpu::BindGroupLayout,
        blit_sampler: &wgpu::Sampler,
        width: u32,
        height: u32,
    ) -> OffscreenTargets {
        let w = width.max(1);
        let h = height.max(1);

        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ambisonic_3d_offscreen_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ambisonic_3d_offscreen_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let blit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ambisonic_3d_blit_bg"),
            layout: blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(blit_sampler),
                },
            ],
        });

        OffscreenTargets {
            width: w,
            height: h,
            color_view,
            depth_view,
            blit_bind_group,
        }
    }

    /// Initialize 3D GPU resources lazily on first use (no-op if already initialized).
    pub fn ensure_init(render_state: &egui_wgpu::RenderState) {
        if render_state
            .renderer
            .read()
            .callback_resources
            .contains::<Self>()
        {
            return;
        }
        Self::init(render_state);
    }

    pub fn init(render_state: &egui_wgpu::RenderState) {
        let device = &render_state.device;
        let color_format = render_state.target_format;

        // 1. Depth-cued Line & Translucent Surface pipelines (sharing shader + uniforms)
        let line_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ambisonic_3d_line_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let line_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ambisonic_3d_line_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let line_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ambisonic_3d_line_pl"),
            bind_group_layouts: &[&line_bgl],
            push_constant_ranges: &[],
        });

        let color_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ColorVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4],
        };

        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ambisonic_3d_line_pipeline"),
            layout: Some(&line_pl),
            vertex: wgpu::VertexState {
                module: &line_shader,
                entry_point: Some("vs_main"),
                buffers: std::slice::from_ref(&color_vbl),
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &line_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let tri_solid_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ambisonic_3d_tri_solid_pipeline"),
            layout: Some(&line_pl),
            vertex: wgpu::VertexState {
                module: &line_shader,
                entry_point: Some("vs_main"),
                buffers: std::slice::from_ref(&color_vbl),
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &line_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let tri_alpha_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ambisonic_3d_tri_alpha_pipeline"),
            layout: Some(&line_pl),
            vertex: wgpu::VertexState {
                module: &line_shader,
                entry_point: Some("vs_main"),
                buffers: &[color_vbl],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &line_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let line_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ambisonic_3d_line_uniforms"),
            contents: bytemuck::bytes_of(&LineUniforms {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                camera_pos: [0.0, 0.0, 3.0, 1.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let line_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ambisonic_3d_line_bg"),
            layout: &line_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: line_uniform_buffer.as_entire_binding(),
            }],
        });

        let line_vertex_capacity = 4096;
        let line_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ambisonic_3d_line_vertices"),
            size: (line_vertex_capacity * std::mem::size_of::<ColorVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let solid_tri_vertex_capacity = 4096;
        let solid_tri_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ambisonic_3d_solid_tri_vertices"),
            size: (solid_tri_vertex_capacity * std::mem::size_of::<ColorVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let tri_vertex_capacity = 4096;
        let tri_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ambisonic_3d_tri_vertices"),
            size: (tri_vertex_capacity * std::mem::size_of::<ColorVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // 2. Lit 3D mesh pipeline (mic.stl with hardware Z-buffer)
        let mesh_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ambisonic_3d_mesh_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("mesh_shader.wgsl").into()),
        });
        let mesh_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ambisonic_3d_mesh_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let mesh_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ambisonic_3d_mesh_pl"),
            bind_group_layouts: &[&mesh_bgl],
            push_constant_ranges: &[],
        });
        let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ambisonic_3d_mesh_pipeline"),
            layout: Some(&mesh_pl),
            vertex: wgpu::VertexState {
                module: &mesh_shader,
                entry_point: Some("vs_main"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<MeshVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &mesh_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let mesh_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ambisonic_3d_mesh_uniforms"),
            contents: bytemuck::bytes_of(&MeshUniforms {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                model: Mat4::IDENTITY.to_cols_array_2d(),
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let mesh_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ambisonic_3d_mesh_bg"),
            layout: &mesh_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: mesh_uniform_buffer.as_entire_binding(),
            }],
        });

        let mesh_vertices = load_mic_stl_vertices(MIC_STL_BYTES);
        let mesh_vertex_count = mesh_vertices.len() as u32;
        let mesh_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ambisonic_3d_mic_stl_vb"),
            contents: bytemuck::cast_slice(&mesh_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        // 3. Blit pipeline (draws offscreen 3D texture into egui's color-only render pass)
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ambisonic_3d_blit_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("blit_shader.wgsl").into()),
        });
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ambisonic_3d_blit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let blit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ambisonic_3d_blit_pl"),
            bind_group_layouts: &[&blit_bgl],
            push_constant_ranges: &[],
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ambisonic_3d_blit_pipeline"),
            layout: Some(&blit_pl),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ambisonic_3d_blit_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        render_state
            .renderer
            .write()
            .callback_resources
            .insert(Self {
                color_format,
                line_pipeline,
                tri_solid_pipeline,
                tri_alpha_pipeline,
                line_bind_group,
                line_uniform_buffer,
                line_vertex_buffer,
                line_vertex_capacity,
                line_scratch: Vec::with_capacity(1024),
                solid_tri_vertex_buffer,
                solid_tri_vertex_capacity,
                solid_tri_scratch: Vec::with_capacity(2048),
                tri_vertex_buffer,
                tri_vertex_capacity,
                tri_scratch: Vec::with_capacity(1024),
                mesh_pipeline,
                mesh_bind_group,
                mesh_uniform_buffer,
                mesh_vertex_buffer,
                mesh_vertex_count,
                blit_pipeline,
                blit_bgl,
                blit_sampler,
                targets: None,
            });
    }
}

/// Per-frame paint callback passed into `egui::Painter`.
pub struct Viewport3DCallback {
    pub camera: OrbitCamera,
    pub width_px: u32,
    pub height_px: u32,
    pub dark_mode: bool,
    pub params: DspParams,
    pub telemetry: Telemetry,
}

fn push_line(verts: &mut Vec<ColorVertex>, a: Vec3, b: Vec3, color: [f32; 4]) {
    verts.push(ColorVertex {
        position: acoustic_to_gfx(a).to_array(),
        color,
    });
    verts.push(ColorVertex {
        position: acoustic_to_gfx(b).to_array(),
        color,
    });
}

fn push_tri(verts: &mut Vec<ColorVertex>, a: Vec3, b: Vec3, c: Vec3, color: [f32; 4]) {
    verts.push(ColorVertex {
        position: acoustic_to_gfx(a).to_array(),
        color,
    });
    verts.push(ColorVertex {
        position: acoustic_to_gfx(b).to_array(),
        color,
    });
    verts.push(ColorVertex {
        position: acoustic_to_gfx(c).to_array(),
        color,
    });
}

/// Add a true 3D volumetric arrow (hexagonal cylinder shaft + cone head) from `start` to `end`.
/// Naturally obeys perspective foreshortening ("近大远小") and includes subtle directional shading.
fn push_arrow_3d(
    tris: &mut Vec<ColorVertex>,
    start: Vec3,
    end: Vec3,
    shaft_radius: f32,
    head_length: f32,
    head_radius: f32,
    color: [f32; 4],
) {
    let span = end - start;
    let total_len = span.length();
    if total_len < 1e-4 {
        return;
    }
    let d = span / total_len;
    let actual_head_len = head_length.min(total_len * 0.45);
    let neck = end - d * actual_head_len;

    let up_ref = if d.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let u = d.cross(up_ref).normalize();
    let v = d.cross(u).normalize();
    let light_dir = Vec3::new(0.45, 0.35, 0.82).normalize();

    let sides = 6;
    for i in 0..sides {
        let a0 = (i as f32 / sides as f32) * TAU;
        let a1 = ((i + 1) as f32 / sides as f32) * TAU;
        let n0 = u * a0.cos() + v * a0.sin();
        let n1 = u * a1.cos() + v * a1.sin();
        let face_n = (n0 + n1).normalize_or_zero();
        let shade = 0.68 + 0.32 * face_n.dot(light_dir).max(0.0);
        let shaded = [
            (color[0] * shade).min(1.0),
            (color[1] * shade).min(1.0),
            (color[2] * shade).min(1.0),
            color[3],
        ];

        // 3D cylindrical shaft quad (2 triangles)
        let s0 = start + n0 * shaft_radius;
        let s1 = start + n1 * shaft_radius;
        let k0 = neck + n0 * shaft_radius;
        let k1 = neck + n1 * shaft_radius;
        push_tri(tris, s0, s1, k1, shaded);
        push_tri(tris, s0, k1, k0, shaded);

        // 3D cone head side triangle
        let h0 = neck + n0 * head_radius;
        let h1 = neck + n1 * head_radius;
        let cone_shade = (shade * 1.08).min(1.0);
        let head_col = [
            (color[0] * cone_shade).min(1.0),
            (color[1] * cone_shade).min(1.0),
            (color[2] * cone_shade).min(1.0),
            color[3],
        ];
        push_tri(tris, end, h0, h1, head_col);
    }
}

/// Draw a dashed vertical drop-line from `p` to `(p.x, p.y, z_plane)` with a cross marker on the plane.
fn push_drop_line(lines: &mut Vec<ColorVertex>, p: Vec3, z_plane: f32, color: [f32; 4]) {
    let proj = Vec3::new(p.x, p.y, z_plane);
    let dz = p.z - z_plane;
    if dz.abs() > 0.03 {
        let segs = 6;
        for i in 0..segs {
            if i % 2 == 0 {
                let t0 = i as f32 / segs as f32;
                let t1 = (i + 1) as f32 / segs as f32;
                push_line(lines, p.lerp(proj, t0), p.lerp(proj, t1), color);
            }
        }
    }
    // Small cross marker on the horizontal plane
    let m = 0.055;
    push_line(
        lines,
        proj - Vec3::X * m,
        proj + Vec3::X * m,
        [color[0], color[1], color[2], (color[3] * 1.3).min(1.0)],
    );
    push_line(
        lines,
        proj - Vec3::Y * m,
        proj + Vec3::Y * m,
        [color[0], color[1], color[2], (color[3] * 1.3).min(1.0)],
    );
}

impl Viewport3DCallback {
    fn fill_geometry(
        &self,
        rot: Quat,
        lines: &mut Vec<ColorVertex>,
        solid_tris: &mut Vec<ColorVertex>,
        alpha_tris: &mut Vec<ColorVertex>,
    ) {
        lines.clear();
        solid_tris.clear();
        alpha_tris.clear();

        // 1. Subtle floor reference grid (z = -1.2)
        let grid_color = if self.dark_mode {
            [0.22, 0.25, 0.30, 0.40]
        } else {
            [0.38, 0.42, 0.48, 0.45]
        };
        let z_floor = -1.2;
        for i in -4..=4 {
            let t = i as f32 * 0.45;
            push_line(lines, Vec3::new(-1.8, t, z_floor), Vec3::new(1.8, t, z_floor), grid_color);
            push_line(lines, Vec3::new(t, -1.8, z_floor), Vec3::new(t, 1.8, z_floor), grid_color);
        }

        // 2. Translucent equatorial XY plane disc + concentric range rings (r = 0.55, 1.1)
        let (disc_col, outer_ring, inner_ring) = if self.dark_mode {
            (
                [0.16, 0.20, 0.28, 0.10],
                [0.42, 0.48, 0.58, 0.55],
                [0.30, 0.35, 0.44, 0.30],
            )
        } else {
            (
                [0.28, 0.34, 0.42, 0.08],
                [0.30, 0.35, 0.44, 0.55],
                [0.42, 0.46, 0.54, 0.38],
            )
        };
        let ring_segments = 64;
        for i in 0..ring_segments {
            let a0 = (i as f32 / ring_segments as f32) * TAU;
            let a1 = ((i + 1) as f32 / ring_segments as f32) * TAU;
            let p0 = Vec3::new(a0.cos(), a0.sin(), 0.0);
            let p1 = Vec3::new(a1.cos(), a1.sin(), 0.0);
            push_tri(alpha_tris, Vec3::ZERO, p0 * 1.1, p1 * 1.1, disc_col);
            push_line(lines, p0 * 1.1, p1 * 1.1, outer_ring);
            push_line(lines, p0 * 0.55, p1 * 0.55, inner_ring);
        }

        // Solid "Front (+X)" chevron on the outer azimuth ring
        push_tri(
            solid_tris,
            Vec3::new(1.28, 0.0, 0.0),
            Vec3::new(1.10, 0.08, 0.0),
            Vec3::new(1.10, -0.08, 0.0),
            [0.95, 0.38, 0.32, 1.0],
        );

        // 3. Acoustic world axes (+X Front, +Y Left, +Z Up) as volumetric 3D arrows
        let ax_x = [0.95, 0.35, 0.30, 1.0];
        let ax_y = [0.30, 0.85, 0.45, 1.0];
        let ax_z = [0.30, 0.60, 0.95, 1.0];
        push_arrow_3d(solid_tris, Vec3::ZERO, Vec3::X * 1.50, 0.011, 0.13, 0.036, ax_x);
        push_arrow_3d(solid_tris, Vec3::ZERO, Vec3::Y * 1.50, 0.011, 0.13, 0.036, ax_y);
        push_arrow_3d(solid_tris, Vec3::ZERO, Vec3::Z * 1.50, 0.011, 0.13, 0.036, ax_z);

        // 4. Capsule normal 3D arrows (1-FLU, 2-FRD, 3-BLD, 4-BRU) with XY drop-lines
        let cap_colors = [
            [1.00, 0.42, 0.38, 1.0], // 1: FLU
            [1.00, 0.78, 0.25, 1.0], // 2: FRD
            [0.32, 0.85, 0.65, 1.0], // 3: BLD
            [0.45, 0.68, 1.00, 1.0], // 4: BRU
        ];
        for i in 0..4 {
            let dir = rot * CAPSULE_DIRS[i];
            let level_boost = 1.0 + self.telemetry.input_peaks[i] * 0.45;
            let tip = dir * (0.92 * level_boost);
            let c = cap_colors[i];
            push_arrow_3d(solid_tris, dir * 0.34, tip, 0.012, 0.10, 0.032, c);
            push_drop_line(lines, tip, 0.0, [c[0], c[1], c[2], 0.38]);
        }

        // 5. Virtual Stereo L/R pickup 3D arrows + translucent filled polar lobes
        let (l_dir, r_dir) =
            virtual_mic_directions(self.params.decode_mode, self.params.stereo_angle_deg);
        let alpha = match self.params.decode_mode {
            crate::state::DecodeMode::XYCardioid | crate::state::DecodeMode::SpatialFocus => 0.5,
            _ => self.params.directivity.clamp(0.0, 1.0),
        };
        let l_line = [0.25, 0.92, 0.95, 1.0];
        let r_line = [0.98, 0.45, 0.82, 1.0];
        let l_fill = [0.25, 0.92, 0.95, 0.15];
        let r_fill = [0.98, 0.45, 0.82, 0.15];

        push_arrow_3d(solid_tris, Vec3::ZERO, l_dir * 1.32, 0.013, 0.12, 0.036, l_line);
        push_arrow_3d(solid_tris, Vec3::ZERO, r_dir * 1.32, 0.013, 0.12, 0.036, r_line);

        for (dir, outline, fill) in [(l_dir, l_line, l_fill), (r_dir, r_line, r_fill)] {
            let steps = 64;
            for i in 0..steps {
                let a0 = (i as f32 / steps as f32) * TAU;
                let a1 = ((i + 1) as f32 / steps as f32) * TAU;
                let u0 = Vec3::new(a0.cos(), a0.sin(), 0.0);
                let u1 = Vec3::new(a1.cos(), a1.sin(), 0.0);
                let r0 = ((1.0 - alpha) + alpha * u0.dot(dir)).abs() * 1.05;
                let r1 = ((1.0 - alpha) + alpha * u1.dot(dir)).abs() * 1.05;
                let p0 = u0 * r0;
                let p1 = u1 * r1;
                push_tri(alpha_tris, Vec3::ZERO, p0, p1, fill);
                push_line(lines, p0, p1, [outline[0], outline[1], outline[2], 0.72]);
            }
        }

        // 6. Real-time DOA bold 3D arrow with XY azimuth shadow ray & vertical drop-line
        if self.telemetry.doa_strength > 0.02 {
            let dir = self.telemetry.doa_dir.normalize_or_zero();
            let doa_len = 0.60 + self.telemetry.doa_strength * 0.95;
            let doa_tip = dir * doa_len;
            let (doa_col, doa_shadow, doa_ray) = if self.dark_mode {
                (
                    [1.0, 0.92, 0.20, 1.0],
                    [1.0, 0.85, 0.20, 0.55],
                    [1.0, 0.85, 0.20, 0.40],
                )
            } else {
                (
                    [0.92, 0.56, 0.04, 1.0],
                    [0.85, 0.50, 0.04, 0.60],
                    [0.85, 0.50, 0.04, 0.45],
                )
            };

            push_arrow_3d(solid_tris, Vec3::ZERO, doa_tip, 0.020, 0.16, 0.052, doa_col);
            push_drop_line(lines, doa_tip, 0.0, doa_shadow);
            push_line(
                lines,
                Vec3::ZERO,
                Vec3::new(doa_tip.x, doa_tip.y, 0.0),
                doa_ray,
            );
        }

        // 7. Ambisonic B-Format 3D Spatial FX indicators (Focus beam + Spatial Null shield)
        if self.params.ambi_focus_enabled && self.params.ambi_focus_amount > 0.01 {
            let dir = az_el_to_acoustic_dir(
                self.params.ambi_focus_az_deg,
                self.params.ambi_focus_el_deg,
            );
            let len = 1.15 + self.params.ambi_focus_amount * 0.45;
            let tip = dir * len;
            let focus_col = [0.22, 0.96, 0.56, 1.0];
            push_arrow_3d(solid_tris, Vec3::ZERO, tip, 0.014, 0.13, 0.042, focus_col);
            push_drop_line(lines, tip, 0.0, [0.22, 0.96, 0.56, 0.45]);

            // Translucent focus beam cone around the target axis
            let up_ref = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            let t1 = dir.cross(up_ref).normalize();
            let t2 = dir.cross(t1).normalize();
            let cone_r = 0.26 + (1.0 - self.params.ambi_focus_amount) * 0.20;
            let cone_seg = 24;
            for i in 0..cone_seg {
                let a0 = (i as f32 / cone_seg as f32) * TAU;
                let a1 = ((i + 1) as f32 / cone_seg as f32) * TAU;
                let rim0 = tip + (t1 * a0.cos() + t2 * a0.sin()) * cone_r;
                let rim1 = tip + (t1 * a1.cos() + t2 * a1.sin()) * cone_r;
                push_tri(alpha_tris, Vec3::ZERO, rim0, rim1, [0.22, 0.96, 0.56, 0.14]);
                push_line(lines, rim0, rim1, [0.22, 0.96, 0.56, 0.65]);
            }
        }

        if self.params.ambi_null_enabled && self.params.ambi_null_depth > 0.01 {
            let dir = az_el_to_acoustic_dir(
                self.params.ambi_null_az_deg,
                self.params.ambi_null_el_deg,
            );
            let len = 1.25;
            let tip = dir * len;
            let null_col = [1.0, 0.26, 0.30, 1.0];
            push_arrow_3d(solid_tris, Vec3::ZERO, tip, 0.013, 0.11, 0.036, null_col);
            push_drop_line(lines, tip, 0.0, [1.0, 0.26, 0.30, 0.45]);

            // Crimson X-shield disc perpendicular to the nulled noise direction
            let up_ref = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            let t1 = dir.cross(up_ref).normalize();
            let t2 = dir.cross(t1).normalize();
            let shield_r = 0.18 + self.params.ambi_null_depth * 0.14;
            let segs = 20;
            for i in 0..segs {
                let a0 = (i as f32 / segs as f32) * TAU;
                let a1 = ((i + 1) as f32 / segs as f32) * TAU;
                let p0 = tip + (t1 * a0.cos() + t2 * a0.sin()) * shield_r;
                let p1 = tip + (t1 * a1.cos() + t2 * a1.sin()) * shield_r;
                push_tri(alpha_tris, tip, p0, p1, [1.0, 0.22, 0.26, 0.22]);
                push_line(lines, p0, p1, [1.0, 0.30, 0.34, 0.85]);
            }
            push_line(lines, tip - (t1 + t2) * (shield_r * 0.65), tip + (t1 + t2) * (shield_r * 0.65), null_col);
            push_line(lines, tip - (t1 - t2) * (shield_r * 0.65), tip + (t1 - t2) * (shield_r * 0.65), null_col);
        }
    }
}

impl egui_wgpu::CallbackTrait for Viewport3DCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<Viewport3DResources>() else {
            return Vec::new();
        };

        let w = self.width_px.max(1);
        let h = self.height_px.max(1);
        let need_resize = res
            .targets
            .as_ref()
            .is_none_or(|t| t.width != w || t.height != h);
        if need_resize {
            res.targets = Some(Viewport3DResources::create_targets(
                device,
                res.color_format,
                &res.blit_bgl,
                &res.blit_sampler,
                w,
                h,
            ));
        }

        let aspect = (w as f32 / h as f32).max(0.1);
        let view_proj = self.camera.view_proj(aspect);
        let eye = self.camera.eye_pos();
        let rot = total_rotation_quat(
            self.params.mount,
            self.params.yaw_deg,
            self.params.pitch_deg,
            self.params.roll_deg,
        );
        let model = acoustic_rot_to_gfx_mat4(rot);

        queue.write_buffer(
            &res.mesh_uniform_buffer,
            0,
            bytemuck::bytes_of(&MeshUniforms {
                view_proj: view_proj.to_cols_array_2d(),
                model: model.to_cols_array_2d(),
            }),
        );
        queue.write_buffer(
            &res.line_uniform_buffer,
            0,
            bytemuck::bytes_of(&LineUniforms {
                view_proj: view_proj.to_cols_array_2d(),
                camera_pos: [eye.x, eye.y, eye.z, 1.0],
            }),
        );

        self.fill_geometry(
            rot,
            &mut res.line_scratch,
            &mut res.solid_tri_scratch,
            &mut res.tri_scratch,
        );

        let line_count = res.line_scratch.len();
        if line_count > res.line_vertex_capacity {
            res.line_vertex_capacity = line_count.next_power_of_two();
            res.line_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ambisonic_3d_line_vertices"),
                size: (res.line_vertex_capacity * std::mem::size_of::<ColorVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if line_count > 0 {
            queue.write_buffer(
                &res.line_vertex_buffer,
                0,
                bytemuck::cast_slice(&res.line_scratch),
            );
        }

        let solid_tri_count = res.solid_tri_scratch.len();
        if solid_tri_count > res.solid_tri_vertex_capacity {
            res.solid_tri_vertex_capacity = solid_tri_count.next_power_of_two();
            res.solid_tri_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ambisonic_3d_solid_tri_vertices"),
                size: (res.solid_tri_vertex_capacity * std::mem::size_of::<ColorVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if solid_tri_count > 0 {
            queue.write_buffer(
                &res.solid_tri_vertex_buffer,
                0,
                bytemuck::cast_slice(&res.solid_tri_scratch),
            );
        }

        let tri_count = res.tri_scratch.len();
        if tri_count > res.tri_vertex_capacity {
            res.tri_vertex_capacity = tri_count.next_power_of_two();
            res.tri_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ambisonic_3d_tri_vertices"),
                size: (res.tri_vertex_capacity * std::mem::size_of::<ColorVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if tri_count > 0 {
            queue.write_buffer(
                &res.tri_vertex_buffer,
                0,
                bytemuck::cast_slice(&res.tri_scratch),
            );
        }

        if let Some(targets) = res.targets.as_ref() {
            let clear_col = if self.dark_mode {
                wgpu::Color {
                    r: 0.025,
                    g: 0.030,
                    b: 0.045,
                    a: 1.0,
                }
            } else {
                // Soft CAD studio light-gray backdrop in Light Mode
                wgpu::Color {
                    r: 0.64,
                    g: 0.67,
                    b: 0.72,
                    a: 1.0,
                }
            };
            let mut rpass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ambisonic_3d_offscreen_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_col),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            // 1. Draw opaque lit SR-VRMIC 3D STL model with hardware depth write
            if res.mesh_vertex_count > 0 {
                rpass.set_pipeline(&res.mesh_pipeline);
                rpass.set_bind_group(0, &res.mesh_bind_group, &[]);
                rpass.set_vertex_buffer(0, res.mesh_vertex_buffer.slice(..));
                rpass.draw(0..res.mesh_vertex_count, 0..1);
            }

            // 2. Draw solid volumetric 3D arrows (axes, capsules, virtual L/R, DOA) with depth write
            if solid_tri_count > 0 {
                rpass.set_pipeline(&res.tri_solid_pipeline);
                rpass.set_bind_group(0, &res.line_bind_group, &[]);
                rpass.set_vertex_buffer(0, res.solid_tri_vertex_buffer.slice(..));
                rpass.draw(0..solid_tri_count as u32, 0..1);
            }

            // 3. Draw translucent polar petals & equatorial reference plane
            if tri_count > 0 {
                rpass.set_pipeline(&res.tri_alpha_pipeline);
                rpass.set_bind_group(0, &res.line_bind_group, &[]);
                rpass.set_vertex_buffer(0, res.tri_vertex_buffer.slice(..));
                rpass.draw(0..tri_count as u32, 0..1);
            }

            // 4. Draw depth-cued lines, drop-lines & polar outlines
            if line_count > 0 {
                rpass.set_pipeline(&res.line_pipeline);
                rpass.set_bind_group(0, &res.line_bind_group, &[]);
                rpass.set_vertex_buffer(0, res.line_vertex_buffer.slice(..));
                rpass.draw(0..line_count as u32, 0..1);
            }
        }

        Vec::new()
    }

    fn paint(
        &self,
        _info: eframe::egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<Viewport3DResources>() else {
            return;
        };
        let Some(targets) = res.targets.as_ref() else {
            return;
        };
        render_pass.set_pipeline(&res.blit_pipeline);
        render_pass.set_bind_group(0, &targets.blit_bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}
