use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};

use crate::render::acoustic_to_gfx;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

/// Embedded Saramonic SR-VRMIC binary STL mesh (2,370 triangles).
pub const MIC_STL_BYTES: &[u8] = include_bytes!("../../assets/mic.stl");

/// Parse a binary STL buffer into GPU-ready vertices aligned to our acoustic space
/// (tetrahedral head centered at origin, capsules aligned to FLU/FRD/BLD/BRU),
/// then converted to wgpu graphics coordinates via `acoustic_to_gfx`.
pub fn load_mic_stl_vertices(bytes: &[u8]) -> Vec<MeshVertex> {
    if bytes.len() < 84 {
        return Vec::new();
    }

    let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    let expected_len = 84 + tri_count * 50;
    if bytes.len() < expected_len {
        return Vec::new();
    }

    // Calibration transform for mic.stl:
    // - Head center is at Z = +10.0 mm in STL space.
    // - Scale mm -> scene units (35 mm diameter -> ~0.875 units).
    // - Rotate +45 deg around acoustic +Z so the two UP capsules align with 1:FLU & 4:BRU
    //   and the two DOWN capsules align with 2:FRD & 3:BLD.
    let center_offset = Vec3::new(0.0, 0.0, 10.0);
    let scale = 0.025;
    let align_rot = Quat::from_rotation_z(45.0_f32.to_radians());

    let mut vertices = Vec::with_capacity(tri_count * 3);

    let read_vec3 = |offset: usize| -> Vec3 {
        let x = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        let y = f32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap());
        let z = f32::from_le_bytes(bytes[offset + 8..offset + 12].try_into().unwrap());
        Vec3::new(x, y, z)
    };

    for i in 0..tri_count {
        let base = 84 + i * 50;
        let raw = [
            read_vec3(base + 12),
            read_vec3(base + 24),
            read_vec3(base + 36),
        ];

        let mut pts_gfx = [Vec3::ZERO; 3];
        for (idx, p) in raw.iter().enumerate() {
            let acoustic = align_rot * ((*p - center_offset) * scale);
            pts_gfx[idx] = acoustic_to_gfx(acoustic);
        }

        // Compute geometric face normal in graphics space for crisp shading.
        let e1 = pts_gfx[1] - pts_gfx[0];
        let e2 = pts_gfx[2] - pts_gfx[0];
        let normal = e1.cross(e2).normalize_or_zero();

        for p in pts_gfx {
            vertices.push(MeshVertex {
                position: p.to_array(),
                normal: normal.to_array(),
            });
        }
    }

    vertices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_embedded_mic_stl() {
        let verts = load_mic_stl_vertices(MIC_STL_BYTES);
        assert_eq!(verts.len(), 2370 * 3);
        assert!(verts.iter().all(|v| {
            v.position.iter().all(|c| c.is_finite()) && v.normal.iter().all(|c| c.is_finite())
        }));
    }
}
