// Pass 2b of the 3D mesh rasterizer: every lossless AOV of a frame's meshes from one read of the
// visibility buffer `vis_raster.wgsl` made, in 32-bit numbers, with nothing clamped or encoded.
//
// A pixel stands for one of its 2x2 subsamples: the nearest one covered, the first of those as
// near, where as near is to within a ten-thousandth (`PICK_NEARER`): the subsamples of a surface
// that faces the camera are as far ahead as each other but for rounding, which differs between
// devices and must not choose among them. Every number of the pixel is that subsample's, so they
// all describe one point of one surface; which subsamples are covered is said alongside. `SURFACE_AOV_WORDS` in
// `gauge-raster/src/zbuf.rs` says what each word of a pixel is, and `surface_aovs` there makes
// the same numbers on the CPU.

struct EmitU {
    size: vec4<u32>,  // canvas w, h, floats per triangle, bit 0: next-frame corners, bit 1: canonical corners
    cam_r: vec4<f32>, // camera right.xyz, focal in pixels
    cam_d: vec4<f32>, // camera down.xyz, center x in pixels
    cam_f: vec4<f32>, // camera forward.xyz, center y in pixels
    eye: vec4<f32>,   // the eye in the world, in frame heights; one over a frame height in pixels
    next: vec4<f32>,  // next frame's focal, center x, center y, and how near it sees, in pixels
    band: vec4<u32>,  // the first row `raster_vis` holds, the first row `aovs` holds, unused x2
};

@group(0) @binding(0) var<uniform> u: EmitU;
@group(0) @binding(1) var<storage, read> raster_tris: array<f32>;
@group(0) @binding(2) var<storage, read> raster_vis: array<u32>;
@group(0) @binding(3) var<storage, read> canonical: array<f32>;
@group(0) @binding(4) var<storage, read_write> aovs: array<u32>;

const WORDS: u32 = 16u;
// Floats per triangle of `canonical`: each corner's rest-pose place, then its source triangle.
const CANON_FLOATS: u32 = 10u;
// Set in a triangle's source number where its mesh has no rest pose to place it in
// (`CANON_REST_UNKNOWN` in zbuf.rs).
const REST_UNKNOWN: u32 = 0x80000000u;
// A later subsample stands for the pixel only where it is nearer than the one that does by more
// than this (`SURFACE_PICK_NEARER` in zbuf.rs).
const PICK_NEARER: f32 = 0.9999;

fn unit3(v: vec3<f32>) -> vec3<f32> {
    let l = sqrt(dot(v, v));
    return select(v, v / l, l > 1e-12);
}

// A corner from the canvas's center in pixels, and 1, each times how far ahead it is.
fn on_canvas(at: u32, center: vec2<f32>) -> vec3<f32> {
    let place = vec2(raster_tris[at], raster_tris[at + 1u]) * 0.5 - center;
    return vec3(place, 1.0) / raster_tris[at + 2u];
}

@compute @workgroup_size(16, 16)
fn vis_emit_aovs(@builtin(global_invocation_id) gid: vec3<u32>) {
    // depth.rs bands a frame one binding cannot hold: these rows of it start at `u.band.y`.
    let id = vec3<u32>(gid.x, gid.y + u.band.y, gid.z);
    if id.x >= u.size.x || id.y >= u.size.y {
        return;
    }
    let out = (gid.y * u.size.x + id.x) * WORDS;
    let seen_at = ((id.y - u.band.x) * u.size.x + id.x) * 4u;
    let stride = u.size.z;

    var covered = 0u;
    var pick = 0u;
    var pick_tri = VIS_EMPTY;
    var pick_hit = Covers(false, 0.0, 0.0, 0.0);
    for (var s = 0u; s < 4u; s++) {
        let ti = raster_vis[seen_at + s];
        if ti == VIS_EMPTY {
            continue;
        }
        covered |= 1u << s;
        let hit = locate(raster_tri(ti * stride), subsample_x(id.xy, s), subsample_y(id.xy, s));
        if pick_tri == VIS_EMPTY || hit.ahead < pick_hit.ahead * PICK_NEARER {
            pick = s;
            pick_tri = ti;
            pick_hit = hit;
        }
    }
    if pick_tri == VIS_EMPTY {
        for (var k = 0u; k < 12u; k++) {
            aovs[out + k] = 0u;
        }
        aovs[out + 12u] = VIS_EMPTY;
        aovs[out + 13u] = VIS_EMPTY;
        aovs[out + 14u] = 0u;
        aovs[out + 15u] = VIS_EMPTY;
        return;
    }

    let base = pick_tri * stride;
    let b0 = pick_hit.b0;
    let b1 = pick_hit.b1;
    let b2 = 1.0 - b0 - b1;
    let ahead = pick_hit.ahead;
    let sx = subsample_x(id.xy, pick) * 0.5;
    let sy = subsample_y(id.xy, pick) * 0.5;
    // The place hit, from the eye, in pixels along the world's axes.
    let ray = u.cam_r.xyz * (sx - u.cam_d.w) + u.cam_d.xyz * (sy - u.cam_f.w) + u.cam_f.xyz * u.cam_r.w;
    let hit = ray * (ahead / max(u.cam_r.w, 1e-12));
    let inv_height = u.eye.w;

    let n0 = vec3(raster_tris[base + 9u], raster_tris[base + 10u], raster_tris[base + 11u]);
    let n1 = vec3(raster_tris[base + 12u], raster_tris[base + 13u], raster_tris[base + 14u]);
    let n2 = vec3(raster_tris[base + 15u], raster_tris[base + 16u], raster_tris[base + 17u]);
    var n = unit3(n0 * b0 + n1 * b1 + n2 * b2);
    if dot(-hit, n) < 0.0 {
        n = -n;
    }

    var flags = covered | (pick << 4u);
    var motion = vec2<f32>(0.0);
    if (u.size.w & 1u) != 0u {
        let l0 = vec3(raster_tris[base + 24u], raster_tris[base + 25u], raster_tris[base + 26u]);
        let l1 = vec3(raster_tris[base + 27u], raster_tris[base + 28u], raster_tris[base + 29u]);
        let l2 = vec3(raster_tris[base + 30u], raster_tris[base + 31u], raster_tris[base + 32u]);
        let later = l0 * b0 + l1 * b1 + l2 * b2;
        if later.z > u.next.w {
            // Where the same weights put it on this canvas, not the subsample: what they are off
            // by, on a triangle that comes near the camera, is not motion.
            let center = vec2(u.cam_d.w, u.cam_f.w);
            let here = on_canvas(base, center) * b0
                + on_canvas(base + 3u, center) * b1
                + on_canvas(base + 6u, center) * b2;
            motion = (u.next.yz - center) + (later.xy * (u.next.x / later.z) - here.xy / here.z);
            flags |= 1u << 8u;
        }
    }
    var rest = vec3<f32>(0.0);
    var primitive = VIS_EMPTY;
    if (u.size.w & 2u) != 0u {
        let cb = pick_tri * CANON_FLOATS;
        let source = bitcast<u32>(canonical[cb + 9u]);
        primitive = source & (REST_UNKNOWN - 1u);
        if (source & REST_UNKNOWN) == 0u {
            let c0 = vec3(canonical[cb], canonical[cb + 1u], canonical[cb + 2u]);
            let c1 = vec3(canonical[cb + 3u], canonical[cb + 4u], canonical[cb + 5u]);
            let c2 = vec3(canonical[cb + 6u], canonical[cb + 7u], canonical[cb + 8u]);
            rest = c0 * b0 + c1 * b1 + c2 * b2;
            flags |= 1u << 9u;
        }
    }
    let world = u.eye.xyz + hit * inv_height;
    let entity = u32(raster_tris[base + 21u] + 0.5) >> 1u;

    aovs[out] = bitcast<u32>(ahead * inv_height);
    aovs[out + 1u] = bitcast<u32>(dot(n, u.cam_r.xyz));
    aovs[out + 2u] = bitcast<u32>(dot(n, u.cam_d.xyz));
    aovs[out + 3u] = bitcast<u32>(dot(n, u.cam_f.xyz));
    aovs[out + 4u] = bitcast<u32>(motion.x);
    aovs[out + 5u] = bitcast<u32>(motion.y);
    aovs[out + 6u] = bitcast<u32>(world.x);
    aovs[out + 7u] = bitcast<u32>(world.y);
    aovs[out + 8u] = bitcast<u32>(world.z);
    aovs[out + 9u] = bitcast<u32>(rest.x);
    aovs[out + 10u] = bitcast<u32>(rest.y);
    aovs[out + 11u] = bitcast<u32>(rest.z);
    aovs[out + 12u] = entity;
    aovs[out + 13u] = primitive;
    aovs[out + 14u] = flags;
    aovs[out + 15u] = pick_tri;
}
