// Analytic SDF + exact polygon winding-number mask kernel matching `gauge_draw::mask::coverage`.
// Evaluates Rect (exact box SDF), Ellipse (Eberly safeguarded Newton-Bisection exact SDF), and
// Polygon (exact winding number + edge distance + optional per-corner variable feather) directly
// on the GPU, eliminating per-frame CPU mask rasterization and full-frame R32Float uploads.

struct MaskUniforms {
    count: u32,
    start_one: u32,
    width: u32,
    height: u32,
};

struct MaskHeader {
    // x: kind (bits 0..2) | (mode << 2, bits 2..6) | (flags << 6: bit0=inverted, bit1=has_soft)
    // y: vert_start, z: vert_count, w: unused
    info: vec4<u32>,
    // feather, expansion, opacity, band
    params: vec4<f32>,
    // expanded AABB: min_x - band, min_y - band, max_x + band, max_y + band
    bounds: vec4<f32>,
    // Rect: [min_x, min_y, max_x, max_y]; Ellipse: [cx, cy, |rx|, |ry|]
    geom: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: MaskUniforms;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var<storage, read> masks: array<MaskHeader>;
@group(0) @binding(4) var<storage, read> verts: array<vec4<f32>>;

const KIND_RECT: u32 = 0u;
const KIND_ELLIPSE: u32 = 1u;
const KIND_POLYGON: u32 = 2u;

const MODE_ADD: u32 = 0u;
const MODE_SUBTRACT: u32 = 1u;
const MODE_INTERSECT: u32 = 2u;
const MODE_LIGHTEN: u32 = 3u;
const MODE_DARKEN: u32 = 4u;
const MODE_DIFFERENCE: u32 = 5u;

fn falloff(s: f32, feather: f32) -> f32 {
    let w = max(feather, 1.0);
    let t = clamp(s / w + 0.5, 0.0, 1.0);
    let cubic = t * t * (3.0 - 2.0 * t);
    return t + (cubic - t) * min(feather, 1.0);
}

fn rect_sdf(p: vec2<f32>, geom: vec4<f32>) -> f32 {
    let bmin = geom.xy;
    let bmax = geom.zw;
    let half = 0.5 * (bmax - bmin);
    let center = 0.5 * (bmin + bmax);
    let q = abs(p - center) - half;
    let outside = length(max(q, vec2(0.0)));
    let inside = min(max(q.x, q.y), 0.0);
    return -(outside + inside);
}

// Exact Euclidean signed distance (positive inside) to an axis-aligned ellipse via David Eberly's
// safeguarded Newton-Bisection on the strictly decreasing convex Lagrange multiplier equation.
fn ellipse_sdf(p: vec2<f32>, c: vec2<f32>, rad: vec2<f32>) -> f32 {
    var q = abs(p - c);
    var a = rad.x;
    var b = rad.y;
    if a <= 1e-6 || b <= 1e-6 {
        let d = max(q - vec2(a, b), vec2(0.0));
        return -length(d);
    }
    if abs(a - b) <= 1e-5 * max(a, b) {
        return a - length(q);
    }
    if b > a {
        let tmp_r = a;
        a = b;
        b = tmp_r;
        let tmp_q = q.x;
        q.x = q.y;
        q.y = tmp_q;
    }
    let z0 = q.x / a;
    let z1 = q.y / b;
    let g = z0 * z0 + z1 * z1 - 1.0;
    if abs(g) <= 1e-7 {
        return 0.0;
    }
    var ex = 0.0;
    var ey = 0.0;
    if q.y <= 1e-7 * b {
        let numer = a * q.x;
        let denom = a * a - b * b;
        if numer < denom {
            let xde = numer / denom;
            ex = a * xde;
            ey = b * sqrt(max(1.0 - xde * xde, 0.0));
        } else {
            ex = a;
            ey = 0.0;
        }
    } else if q.x <= 1e-7 * a {
        ex = 0.0;
        ey = b;
    } else {
        let r = (a / b) * (a / b);
        let rz0 = r * z0;
        var lo = z1 - 1.0;
        var hi = select(0.0, sqrt(rz0 * rz0 + z1 * z1) - 1.0, g > 0.0);
        var t = 0.5 * (lo + hi);
        for (var it = 0u; it < 12u; it++) {
            let d0 = t + r;
            let d1 = t + 1.0;
            let q0 = rz0 / d0;
            let q1 = z1 / d1;
            let f = q0 * q0 + q1 * q1 - 1.0;
            if f > 0.0 {
                lo = t;
            } else {
                hi = t;
            }
            let df = -2.0 * (q0 * q0 / d0 + q1 * q1 / d1);
            var next = t - f / df;
            if !(next > lo && next < hi) {
                next = 0.5 * (lo + hi);
            }
            t = next;
        }
        ex = (r * a * z0) / (t + r);
        ey = (b * z1) / (t + 1.0);
    }
    let dist = length(q - vec2(ex, ey));
    return select(dist, -dist, g > 0.0);
}

fn eval_polygon(p: vec2<f32>, header: MaskHeader, has_soft: bool) -> f32 {
    let feather = header.params.x;
    let expansion = header.params.y;
    let band = header.params.w;
    let vert_start = header.info.y;
    let vert_count = header.info.z;
    if vert_count < 3u
        || p.x < header.bounds.x
        || p.x > header.bounds.z
        || p.y < header.bounds.y
        || p.y > header.bounds.w
    {
        return falloff(-band + expansion, feather);
    }
    let band2 = band * band;
    var winding = 0;
    if !has_soft {
        var dist2 = band2;
        for (var i = 0u; i < vert_count; i++) {
            let j = select(i + 1u, 0u, i + 1u == vert_count);
            let a = verts[vert_start + i].xy;
            let b = verts[vert_start + j].xy;
            if (a.y <= p.y) != (b.y <= p.y) {
                let cx = a.x + (b.x - a.x) * ((p.y - a.y) / (b.y - a.y));
                if cx < p.x {
                    winding += select(-1, 1, b.y > a.y);
                }
            }
            if p.y >= min(a.y, b.y) - band
                && p.y <= max(a.y, b.y) + band
                && p.x >= min(a.x, b.x) - band
                && p.x <= max(a.x, b.x) + band
            {
                let dx = b.x - a.x;
                let dy = b.y - a.y;
                let qx = p.x - a.x;
                let qy = p.y - a.y;
                let len2 = dx * dx + dy * dy;
                let along = select(0.0, clamp((qx * dx + qy * dy) / len2, 0.0, 1.0), len2 > 0.0);
                let ex = qx - dx * along;
                let ey = qy - dy * along;
                dist2 = min(dist2, ex * ex + ey * ey);
            }
        }
        let dist = sqrt(dist2);
        let signed_d = select(-dist, dist, winding != 0);
        return falloff(signed_d + expansion, feather);
    }

    for (var i = 0u; i < vert_count; i++) {
        let j = select(i + 1u, 0u, i + 1u == vert_count);
        let a = verts[vert_start + i].xy;
        let b = verts[vert_start + j].xy;
        if (a.y <= p.y) != (b.y <= p.y) {
            let cx = a.x + (b.x - a.x) * ((p.y - a.y) / (b.y - a.y));
            if cx < p.x {
                winding += select(-1, 1, b.y > a.y);
            }
        }
    }
    let inside = winding != 0;
    var covered = select(0.0, 1.0, inside);
    for (var i = 0u; i < vert_count; i++) {
        let j = select(i + 1u, 0u, i + 1u == vert_count);
        let va = verts[vert_start + i];
        let vb = verts[vert_start + j];
        let a = va.xy;
        let b = vb.xy;
        if p.y >= min(a.y, b.y) - band
            && p.y <= max(a.y, b.y) + band
            && p.x >= min(a.x, b.x) - band
            && p.x <= max(a.x, b.x) + band
        {
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let qx = p.x - a.x;
            let qy = p.y - a.y;
            let len2 = dx * dx + dy * dy;
            let along = select(0.0, clamp((qx * dx + qy * dy) / len2, 0.0, 1.0), len2 > 0.0);
            let ex = qx - dx * along;
            let ey = qy - dy * along;
            let dist = sqrt(min(ex * ex + ey * ey, band2));
            let wide = feather + va.z + (vb.z - va.z) * along;
            let signed_d = select(-dist, dist, inside);
            let here = falloff(signed_d + expansion, wide);
            covered = select(max(covered, here), min(covered, here), inside);
        }
    }
    return covered;
}

fn combine_mask(mode: u32, kept: f32, covered: f32) -> f32 {
    switch mode {
        case MODE_ADD: { return kept + covered - kept * covered; }
        case MODE_SUBTRACT: { return kept * (1.0 - covered); }
        case MODE_INTERSECT: { return kept * covered; }
        case MODE_LIGHTEN: { return max(kept, covered); }
        case MODE_DARKEN: { return min(kept, covered); }
        case MODE_DIFFERENCE: { return abs(kept - covered); }
        default: { return kept; }
    }
}

@compute @workgroup_size(16, 16)
fn apply_masks(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.width || id.y >= u.height {
        return;
    }
    let p = vec2<f32>(f32(id.x) + 0.5, f32(id.y) + 0.5);
    var kept = select(0.0, 1.0, u.start_one != 0u);
    for (var idx = 0u; idx < u.count; idx++) {
        let header = masks[idx];
        let packed = header.info.x;
        let kind = packed & 3u;
        let mode = (packed >> 2u) & 15u;
        let inverted = ((packed >> 6u) & 1u) != 0u;
        let has_soft = ((packed >> 7u) & 1u) != 0u;
        let feather = header.params.x;
        let expansion = header.params.y;
        let opacity = header.params.z;

        var raw = 0.0;
        if kind == KIND_RECT {
            raw = falloff(rect_sdf(p, header.geom) + expansion, feather);
        } else if kind == KIND_ELLIPSE {
            raw = falloff(ellipse_sdf(p, header.geom.xy, header.geom.zw) + expansion, feather);
        } else {
            raw = eval_polygon(p, header, has_soft);
        }
        let covered = opacity * select(raw, 1.0 - raw, inverted);
        kept = clamp(combine_mask(mode, kept, covered), 0.0, 1.0);
    }
    let px = vec2<i32>(id.xy);
    textureStore(dst, px, textureLoad(src, px, 0) * kept);
}
