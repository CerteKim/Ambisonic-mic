struct Uniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) depth_factor: f32,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.clip_position = uniforms.view_proj * vec4<f32>(in.position, 1.0);
    out.color = in.color;

    // Distance-based depth cueing: closer lines stay bright, farther lines soften cleanly.
    let dist = distance(in.position, uniforms.camera_pos.xyz);
    let cam_dist = max(length(uniforms.camera_pos.xyz), 0.5);
    let rel = (dist - (cam_dist - 1.5)) / 3.2;
    out.depth_factor = clamp(1.0 - rel * 0.58, 0.32, 1.0);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let fog_tint = vec3<f32>(0.05, 0.06, 0.09);
    let rgb = mix(fog_tint, in.color.rgb, in.depth_factor);
    let alpha = in.color.a * mix(0.45, 1.0, in.depth_factor);
    return vec4<f32>(rgb, alpha);
}
