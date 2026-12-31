struct MeshUniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: MeshUniforms;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) world_pos: vec3<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    let world_pos = (uniforms.model * vec4<f32>(in.position, 1.0)).xyz;
    out.clip_position = uniforms.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_normal = normalize((uniforms.model * vec4<f32>(in.normal, 0.0)).xyz);
    out.world_pos = world_pos;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);

    // Studio key light + cool fill light + subtle ambient
    let key_dir = normalize(vec3<f32>(0.6, 0.9, 0.7));
    let fill_dir = normalize(vec3<f32>(-0.8, 0.3, -0.5));

    let diff_key = max(dot(n, key_dir), 0.0);
    let diff_fill = max(dot(n, fill_dir), 0.0);

    // Metallic dark-champagne/gunmetal finish matching SR-VRMIC hardware
    let base_color = vec3<f32>(0.54, 0.50, 0.42);
    let lit = base_color * (0.24 + 0.72 * diff_key) + vec3<f32>(0.18, 0.24, 0.32) * (0.35 * diff_fill);

    return vec4<f32>(lit, 1.0);
}
