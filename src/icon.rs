/// Procedural 4x4 supersampled rasterizer for our Variant B monochrome Ambisonic silhouette icon
/// (matches `assets/icon.svg` at 512x512 coordinate space).
pub fn render_app_icon_rgba(size: u32) -> Vec<u8> {
    let mut rgba = vec![0_u8; (size * size * 4) as usize];
    let scale = 512.0 / size as f32;

    for py in 0..size {
        for px in 0..size {
            let mut acc = [0.0_f32; 4];
            // 4x4 supersampling for crisp anti-aliased edges at 16px, 32px, and 64px
            for sy in 0..4 {
                for sx in 0..4 {
                    let x = (px as f32 + (sx as f32 + 0.5) * 0.25) * scale;
                    let y = (py as f32 + (sy as f32 + 0.5) * 0.25) * scale;
                    let c = sample_icon_b(x, y);
                    for k in 0..4 {
                        acc[k] += c[k];
                    }
                }
            }
            let idx = ((py * size + px) * 4) as usize;
            for k in 0..4 {
                rgba[idx + k] = (acc[k] * (255.0 / 16.0)).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    rgba
}

#[inline]
fn sd_rounded_box(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = (px - cx).abs() - hx + r;
    let qy = (py - cy).abs() - hy + r;
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r
}

#[inline]
fn sd_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let pax = px - ax;
    let pay = py - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let h = ((pax * bax + pay * bay) / (bax * bax + bay * bay).max(1e-6)).clamp(0.0, 1.0);
    let dx = pax - bax * h;
    let dy = pay - bay * h;
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn sample_icon_b(x: f32, y: f32) -> [f32; 4] {
    // 1. Rounded squircle base: rect(16, 16, 480, 480, rx=112)
    let base_sd = sd_rounded_box(x, y, 256.0, 256.0, 240.0, 240.0, 112.0);
    if base_sd > 0.0 {
        return [0.0, 0.0, 0.0, 0.0];
    }

    // Subtle dark gradient (#1E222B -> #0C0E14)
    let g = ((x + y) / 1024.0).clamp(0.0, 1.0);
    let bg_r = (30.0 + (12.0 - 30.0) * g) / 255.0;
    let bg_g = (34.0 + (14.0 - 34.0) * g) / 255.0;
    let bg_b = (43.0 + (20.0 - 43.0) * g) / 255.0;
    let mut col = [bg_r, bg_g, bg_b, 1.0];

    // Subtle inner border (4px, 16% white)
    let border_sd = (sd_rounded_box(x, y, 256.0, 256.0, 236.0, 236.0, 108.0)).abs();
    if border_sd <= 2.5 {
        let a = 0.16;
        col[0] = col[0] * (1.0 - a) + a;
        col[1] = col[1] * (1.0 - a) + a;
        col[2] = col[2] * (1.0 - a) + a;
    }

    let fg = [243.0 / 255.0, 245.0 / 255.0, 249.0 / 255.0];
    let hole = [18.0 / 255.0, 21.0 / 255.0, 29.0 / 255.0];

    // 2. Minimal left & right soundwave arcs (radius ~168 around (256, 200))
    let adx = x - 256.0;
    let ady = y - 202.0;
    let ar = (adx * adx + ady * ady).sqrt();
    if (ar - 168.0).abs() <= 6.5 && (116.0..=268.0).contains(&y) && adx.abs() > 115.0 {
        let a = 0.50;
        col[0] = col[0] * (1.0 - a) + fg[0] * a;
        col[1] = col[1] * (1.0 - a) + fg[1] * a;
        col[2] = col[2] * (1.0 - a) + fg[2] * a;
    }

    // 3. Mic handle stem, collar, and neck post
    let stem = sd_rounded_box(x, y, 256.0, 425.0, 52.0, 51.0, 18.0) <= 0.0
        || sd_rounded_box(x, y, 256.0, 352.0, 36.0, 16.0, 8.0) <= 0.0
        || sd_rounded_box(x, y, 256.0, 317.0, 12.0, 23.0, 6.0) <= 0.0;

    // 4. Tetrahedral cage struts
    let cage = sd_segment(x, y, 164.0, 218.0, 256.0, 106.0) <= 13.0
        || sd_segment(x, y, 256.0, 106.0, 348.0, 218.0) <= 13.0
        || sd_segment(x, y, 348.0, 218.0, 256.0, 308.0) <= 13.0
        || sd_segment(x, y, 256.0, 308.0, 164.0, 218.0) <= 13.0;

    if stem || cage {
        col[0] = fg[0];
        col[1] = fg[1];
        col[2] = fg[2];
    }

    // 5. Four tetrahedral capsules with negative-space inner rings & center dots
    let capsules = [
        (256.0_f32, 126.0_f32, 46.0_f32, 24.0_f32, 10.0_f32), // Top
        (168.0_f32, 214.0_f32, 50.0_f32, 27.0_f32, 12.0_f32), // Left
        (344.0_f32, 214.0_f32, 50.0_f32, 27.0_f32, 12.0_f32), // Right
        (256.0_f32, 282.0_f32, 42.0_f32, 21.0_f32, 9.0_f32),  // Bottom
    ];

    for (cx, cy, r_out, r_hole, r_dot) in capsules {
        let d = ((x - cx) * (x - cx) + (y - cy) * (y - cy)).sqrt();
        if d <= r_out {
            if d <= r_dot {
                col[0] = fg[0];
                col[1] = fg[1];
                col[2] = fg[2];
            } else if d <= r_hole {
                col[0] = hole[0];
                col[1] = hole[1];
                col[2] = hole[2];
            } else {
                col[0] = fg[0];
                col[1] = fg[1];
                col[2] = fg[2];
            }
        }
    }

    col
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_valid_rgba_icon_sizes() {
        let icon32 = render_app_icon_rgba(32);
        assert_eq!(icon32.len(), 32 * 32 * 4);
        // Corner pixel outside squircle is transparent; center is opaque
        assert_eq!(icon32[3], 0);
        let center_idx = ((16 * 32 + 16) * 4) as usize;
        assert_eq!(icon32[center_idx + 3], 255);
    }
}
