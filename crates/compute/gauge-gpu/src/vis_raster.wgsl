// Pass 1 of the 3D mesh rasterizer: the visibility buffer. Each pixel walks its screen tile's
// list of triangles (`raster_bin.wgsl`) once and keeps, for each of its 2x2 subsamples, the
// number of the triangle nearest there, or `VIS_EMPTY`. Shading (`shade_pbr` in depth.wgsl), the
// guide passes (`raster_guide.wgsl`) and the lossless AOVs (`vis_emit.wgsl`) read that and walk no
// list.
//
// Determinism: a subsample keeps the triangle with the least `ahead`, and of those as near the
// least number (`ahead < cur_z || (ahead == cur_z && ti < best_tri)`), so the order in which
// `raster_bin` linked them, which its atomics leave to chance, changes nothing. A part with
// `alphaMode=MASK` is not seen where its alpha is under its cutoff.

struct VisU {
    size: vec4<u32>, // canvas w, h, tiles across, floats per triangle
    walk: vec4<u32>, // most steps along a list, a tile's width in pixels as a shift, part materials' offset, their count
    band: vec4<u32>, // the first row `raster_vis` holds (depth.rs bands a frame one binding cannot hold), unused x3
};

@group(0) @binding(0) var<uniform> u: VisU;
@group(0) @binding(1) var<storage, read> raster_tris: array<f32>;
@group(0) @binding(2) var<storage, read> raster_heads: array<u32>;
@group(0) @binding(3) var<storage, read> raster_nodes: array<u32>;
@group(0) @binding(4) var<storage, read> raster_tex: array<u32>;
@group(0) @binding(5) var<storage, read_write> raster_vis: array<u32>;

// Whether parts with `alphaMode=MASK` are among the triangles (`vis_raster_masked` in depth.rs).
// Reading the alpha of a part's picture while walking a list costs every pixel that walks one.
const MASKED: bool = false;
const NO_DEPTH: f32 = 1e30;

// Whether a part with `alphaMode=MASK` shows at a subsample: its alpha there, its picture's times
// its factor, at least its cutoff.
fn mask_keeps(t: RasterTri, base: u32, hit: Covers) -> bool {
    let m_slot = t.owns >> 4u;
    if m_slot == 0u || m_slot > u.walk.w {
        return true;
    }
    let m_off = u.walk.z + (m_slot - 1u) * 28u;
    let m_flags = u32(raster_tris[m_off + 7u] + 0.5);
    if (m_flags & 4u) == 0u {
        return true;
    }
    let stride = u.size.w;
    let has_albedo = stride == 40u || stride == 52u;
    let albedo_off = select(24u, 36u, stride == 52u);
    var alpha_m = raster_tris[m_off + 15u];
    let tri_alb_s = (u32(raster_tris[base + 21u] + 0.5) & 1u) != 0u;
    if has_albedo && tri_alb_s {
        let tp1 = u32(raster_tris[base + 18u] + 0.5);
        if tp1 > 0u {
            let tf = tp1 - 1u;
            let ab_m = base + albedo_off;
            let uv0_m = vec2(raster_tris[ab_m + 9u], raster_tris[ab_m + 10u]);
            let uv1_m = vec2(raster_tris[ab_m + 11u], raster_tris[ab_m + 12u]);
            let uv2_m = vec2(raster_tris[ab_m + 13u], raster_tris[ab_m + 14u]);
            let b0_s = hit.b0;
            let b1_s = hit.b1;
            let b2_s = 1.0 - b0_s - b1_s;
            let uv_m = uv0_m * b0_s + uv1_m * b1_s + uv2_m * b2_s;
            var lod_m = raster_tris[ab_m + 15u];
            let area = t.area;
            let ahead = hit.ahead;
            if area > 1e-12 && ahead > 0.0 {
                let ax = t.a.x;
                let ay = t.a.y;
                let iz0 = t.a.z;
                let bx = t.b.x;
                let by = t.b.y;
                let iz1 = t.b.z;
                let cx = t.c.x;
                let cy = t.c.y;
                let iz2 = t.c.z;
                let inv_s_m = (2.0 * ahead) / area;
                let du0_m = uv0_m - uv_m;
                let du1_m = uv1_m - uv_m;
                let du2_m = uv2_m - uv_m;
                let dx_m = (
                    du0_m * ((by - cy) * iz0)
                    + du1_m * ((cy - ay) * iz1)
                    + du2_m * ((ay - by) * iz2)
                ) * inv_s_m;
                let dy_m = (
                    du0_m * ((cx - bx) * iz0)
                    + du1_m * ((ax - cx) * iz1)
                    + du2_m * ((bx - ax) * iz2)
                ) * inv_s_m;
                lod_m = raster_lod(tf, dx_m, dy_m);
            }
            let wb_m = u32(raster_tris[base + 19u] + 0.5);
            alpha_m *= raster_sample_tex_alpha(tf, uv_m, lod_m, wb_m);
        }
    }
    let alpha_c = select(-1.0, clamp(alpha_m, 0.0, 1.0), alpha_m >= 0.0 || alpha_m < 0.0);
    return alpha_c >= raster_tris[m_off + 16u];
}

@compute @workgroup_size(16, 16)
fn vis_raster(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = vec3<u32>(gid.x, gid.y + u.band.x, gid.z);
    if id.x >= u.size.x || id.y >= u.size.y {
        return;
    }
    let seen_at = (gid.y * u.size.x + id.x) * 4u;
    let tx = id.x >> u.walk.y;
    let ty = id.y >> u.walk.y;
    var node = raster_heads[ty * u.size.z + tx];

    let stride = u.size.w;
    let max_steps = u.walk.x;
    let sx_base = f32(id.x * 2u) + 0.5;
    let sy_base = f32(id.y * 2u) + 0.5;
    let sub_x = array<f32, 4>(sx_base, sx_base + 1.0, sx_base, sx_base + 1.0);
    let sub_y = array<f32, 4>(sy_base, sy_base, sy_base + 1.0, sy_base + 1.0);

    var best_tri = array<u32, 4>(VIS_EMPTY, VIS_EMPTY, VIS_EMPTY, VIS_EMPTY);
    var best_z = array<f32, 4>(NO_DEPTH, NO_DEPTH, NO_DEPTH, NO_DEPTH);

    var steps = 0u;
    while node != 0u && steps < max_steps {
        steps += 1u;
        let slot = node - 1u;
        let ti = raster_nodes[slot * 2u];
        node = raster_nodes[slot * 2u + 1u];
        let base = ti * stride;
        let t = raster_tri(base);

        let min_x = min(min(t.a.x, t.b.x), t.c.x);
        let max_x = max(max(t.a.x, t.b.x), t.c.x);
        let min_y = min(min(t.a.y, t.b.y), t.c.y);
        let max_y = max(max(t.a.y, t.b.y), t.c.y);
        if max_x < sx_base || min_x > sx_base + 1.0 || max_y < sy_base || min_y > sy_base + 1.0 {
            continue;
        }

        for (var s = 0u; s < 4u; s++) {
            let hit = covers(t, sub_x[s], sub_y[s]);
            if !hit.ok {
                continue;
            }
            let ahead = hit.ahead;
            let cur_z = best_z[s];
            if ahead < cur_z || (ahead == cur_z && ti < best_tri[s]) {
                if MASKED && !mask_keeps(t, base, hit) {
                    continue;
                }
                best_z[s] = ahead;
                best_tri[s] = ti;
            }
        }
    }
    for (var s = 0u; s < 4u; s++) {
        raster_vis[seen_at + s] = best_tri[s];
    }
}
