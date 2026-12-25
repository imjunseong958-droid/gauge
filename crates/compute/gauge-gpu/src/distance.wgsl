// How far each pixel of a picture is from the outline of its alpha, by jump flooding, for a solid's
// bevel: the passes of `gauge-compose/src/draw/bevel.rs`, the CPU reference. A kernel cannot read what it
// writes, so each pass reads the last one's places.

struct U {
    size: vec4<i32>, // w, h, how far this pass jumps
    crop: vec4<f32>, // left, top, right, bottom
    far: vec4<f32>,  // how far counts; what is left of the outline taken in by this; how big a pixel is
                     // across and down, for a clip scaled unevenly
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var picture: texture_2d<f32>;
@group(0) @binding(2) var read_in: texture_2d<f32>;
@group(0) @binding(3) var places: texture_storage_2d<rg32float, write>;
@group(0) @binding(4) var distance: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var taken_in: texture_storage_2d<rgba32float, write>;

const NOWHERE: vec2<f32> = vec2(-1e6, -1e6);

fn alpha(x: i32, y: i32) -> f32 {
    if x < 0 || y < 0 || x >= u.size.x || y >= u.size.y {
        return 0.0;
    }
    let cx = f32(x) + 0.5;
    let cy = f32(y) + 0.5;
    if cx < u.crop.x || cy < u.crop.y || cx > u.crop.z || cy > u.crop.w {
        return 0.0;
    }
    return textureLoad(picture, vec2(x, y), 0).a;
}

fn gap(a: vec2<f32>, b: vec2<f32>) -> f32 {
    let d = (a - b) * u.far.zw;
    return dot(d, d);
}

@compute @workgroup_size(16, 16)
fn outline(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = i32(id.x);
    let y = i32(id.y);
    if x >= u.size.x || y >= u.size.y {
        return;
    }
    let at = vec2<f32>(id.xy) + 0.5;
    let here = alpha(x, y);
    var seed = NOWHERE;
    let ways = array<vec2<i32>, 4>(vec2(1, 0), vec2(-1, 0), vec2(0, 1), vec2(0, -1));
    for (var way = 0; way < 4; way++) {
        let there = alpha(x + ways[way].x, y + ways[way].y);
        if (here >= 0.5) == (there >= 0.5) {
            continue;
        }
        let along = (here - 0.5) / (here - there);
        let met = at + along * vec2<f32>(ways[way]);
        if gap(met, at) < gap(seed, at) {
            seed = met;
        }
    }
    textureStore(places, vec2(x, y), vec4(seed, 0.0, 0.0));
}

@compute @workgroup_size(16, 16)
fn jump(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = i32(id.x);
    let y = i32(id.y);
    if x >= u.size.x || y >= u.size.y {
        return;
    }
    let at = vec2<f32>(id.xy) + 0.5;
    let step = u.size.z;
    var best = textureLoad(read_in, vec2(x, y), 0).rg;
    for (var dy = -step; dy <= step; dy += step) {
        for (var dx = -step; dx <= step; dx += step) {
            let nx = x + dx;
            let ny = y + dy;
            if nx < 0 || ny < 0 || nx >= u.size.x || ny >= u.size.y {
                continue;
            }
            let there = textureLoad(read_in, vec2(nx, ny), 0).rg;
            if gap(there, at) < gap(best, at) {
                best = there;
            }
        }
    }
    textureStore(places, vec2(x, y), vec4(best, 0.0, 0.0));
}

@compute @workgroup_size(16, 16)
fn signed_distance(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = i32(id.x);
    let y = i32(id.y);
    if x >= u.size.x || y >= u.size.y {
        return;
    }
    let at = vec2<f32>(id.xy) + 0.5;
    let seed = textureLoad(read_in, vec2(x, y), 0).rg;
    let reach = min(sqrt(gap(seed, at)), u.far.x);
    let value = select(-reach, reach, alpha(x, y) >= 0.5);
    textureStore(distance, vec2(x, y), vec4(value, 0.0, 0.0, 0.0));
}

// A picture with its outline taken in (`bevel::eroded`).
@compute @workgroup_size(16, 16)
fn eroded(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = i32(id.x);
    let y = i32(id.y);
    if x >= u.size.x || y >= u.size.y {
        return;
    }
    let left = clamp(textureLoad(read_in, vec2(x, y), 0).r - u.far.y + 0.5, 0.0, 1.0);
    textureStore(taken_in, vec2(x, y), textureLoad(picture, vec2(x, y), 0) * left);
}

// Mask-aware EDF contour border (`ready::bordered_outline`): wraps `picture`'s alpha outline
// with an anti-aliased outer contour of width `u.far.y` and premultiplied linear color `u.crop`.
@compute @workgroup_size(16, 16)
fn outline_border(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = i32(id.x);
    let y = i32(id.y);
    if x >= u.size.x || y >= u.size.y {
        return;
    }
    let p = vec2(x, y);
    let pic = textureLoad(picture, p, 0);
    let d = textureLoad(read_in, p, 0).r;
    let cov = clamp(u.far.y + d + 0.5, 0.0, 1.0);
    let bg = u.crop * cov;
    let inv_a = max(1.0 - pic.a, 0.0);
    textureStore(taken_in, p, pic + bg * inv_a);
}

fn lin_to_srgb1(x: f32) -> f32 {
    let c = clamp(x, 0.0, 1.0);
    if c <= 0.0031308 {
        return 12.92 * c;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn decode_normal(p: vec4<f32>) -> vec3<f32> {
    let inv_a = 1.0 / max(p.a, 1e-6);
    return vec3<f32>(
        lin_to_srgb1(p.r * inv_a) * 2.0 - 1.0,
        lin_to_srgb1(p.g * inv_a) * 2.0 - 1.0,
        lin_to_srgb1(p.b * inv_a) * 2.0 - 1.0,
    );
}

// Native 3D anime ink pass (`three_d::mesh::apply_ink_contour`):
// 1. Interior differential-geometry crease & suggestive-contour ink from camera-space `Normals`
//    (`read_in`), detecting dihedral normal jumps (`||∇n||`) and grazing radial curvature.
// 2. Anti-aliased outer silhouette contour of pixel radius `u.far.y` in premultiplied linear
//    `u.crop`, composited cleanly under the inked foreground.
@compute @workgroup_size(16, 16)
fn ink_contour(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = i32(id.x);
    let y = i32(id.y);
    if x >= u.size.x || y >= u.size.y {
        return;
    }
    let p = vec2(x, y);
    let pic = textureLoad(picture, p, 0);
    let ink_px = u.far.y;
    let ink_color = u.crop;
    let ink_a = ink_color.a;
    if ink_px <= 0.0 || ink_a <= 0.0 {
        textureStore(taken_in, p, pic);
        return;
    }
    let ink_straight = ink_color.rgb / max(ink_a, 1e-6);
    var inked = pic;

    if pic.a >= 0.5 && u.size.z != 0 {
        let nc_raw = textureLoad(read_in, p, 0);
        if nc_raw.a >= 0.5 {
            let nc = decode_normal(nc_raw);
            let step_i = clamp(i32(floor(ink_px * 0.35 + 0.5)), 1, 2);
            var dn = 0.0;
            var gz = 0.0;
            let offs = array<vec2<i32>, 4>(
                vec2(-step_i, 0),
                vec2(step_i, 0),
                vec2(0, -step_i),
                vec2(0, step_i),
            );
            for (var k = 0; k < 4; k++) {
                let nx = clamp(x + offs[k].x, 0, u.size.x - 1);
                let ny = clamp(y + offs[k].y, 0, u.size.y - 1);
                let nb_raw = textureLoad(read_in, vec2(nx, ny), 0);
                if nb_raw.a >= 0.5 {
                    let nn = decode_normal(nb_raw);
                    dn = max(dn, length(nc - nn));
                    gz = max(gz, abs(nc.z - nn.z));
                }
            }
            let edge = dn + 0.65 * gz * (1.0 - clamp(nc.z, 0.0, 1.0));
            let ue = clamp((edge - 0.55) / 0.40, 0.0, 1.0);
            let interior = ue * ue * (3.0 - 2.0 * ue) * clamp(ink_px / 1.5, 0.0, 1.0) * 0.78;
            let t = interior * ink_a;
            inked = vec4<f32>(mix(pic.rgb, ink_straight * pic.a, t), pic.a);
        }
    }

    var out_col = inked;
    if inked.a < 0.999 {
        let limit = ink_px + 0.5;
        let limit2 = limit * limit;
        let r_max = clamp(i32(ceil(ink_px)) + 1, 1, 12);
        var sil_cov = 0.0;
        for (var dy = -r_max; dy <= r_max; dy++) {
            let ny = y + dy;
            if ny < 0 || ny >= u.size.y {
                continue;
            }
            for (var dx = -r_max; dx <= r_max; dx++) {
                let r2 = f32(dx * dx + dy * dy);
                if r2 > limit2 {
                    continue;
                }
                let nx = x + dx;
                if nx < 0 || nx >= u.size.x {
                    continue;
                }
                let na = textureLoad(picture, vec2(nx, ny), 0).a;
                if na > 0.0 {
                    let cov = na * clamp(limit - sqrt(r2), 0.0, 1.0);
                    sil_cov = max(sil_cov, cov);
                }
            }
        }
        let bg = ink_color * sil_cov;
        let inv_a = max(1.0 - inked.a, 0.0);
        out_col = inked + bg * inv_a;
    }
    textureStore(taken_in, p, out_col);
}

// Dilate foreground depth by `u.far.y` pixels so outer 3D ink silhouettes participate accurately
// in multi-layer `by_depth` occlusion (e.g. an inked character sitting in front of a 3D chair).
@compute @workgroup_size(16, 16)
fn dilate_depth(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = i32(id.x);
    let y = i32(id.y);
    if x >= u.size.x || y >= u.size.y {
        return;
    }
    let dst_off = vec2<i32>(i32(u.crop.x + 0.5), i32(u.crop.y + 0.5));
    let src_off = vec2<i32>(i32(u.crop.z + 0.5), i32(u.crop.w + 0.5));
    let d0 = textureLoad(read_in, vec2(x, y) + src_off, 0).r;
    if d0 < 1e29 {
        textureStore(distance, vec2(x, y) + dst_off, vec4(d0, 0.0, 0.0, 0.0));
        return;
    }
    let ink_px = u.far.y;
    let limit = ink_px + 0.5;
    let limit2 = limit * limit;
    let r_max = clamp(i32(ceil(ink_px)) + 1, 1, 12);
    var best = 1e30;
    for (var dy = -r_max; dy <= r_max; dy++) {
        let ny = y + dy;
        if ny < 0 || ny >= u.size.y {
            continue;
        }
        for (var dx = -r_max; dx <= r_max; dx++) {
            let r2 = f32(dx * dx + dy * dy);
            if r2 > limit2 {
                continue;
            }
            let nx = x + dx;
            if nx < 0 || nx >= u.size.x {
                continue;
            }
            let dn = textureLoad(read_in, vec2(nx, ny) + src_off, 0).r;
            if dn < best {
                best = dn;
            }
        }
    }
    textureStore(distance, vec2(x, y) + dst_off, vec4(best, 0.0, 0.0, 0.0));
}
