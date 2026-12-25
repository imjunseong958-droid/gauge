// GPU-native `gen=shape@1` vector rasterizer matching `gauge_motion::Shape::draw`:
// - Fill: exact 4-subpixel-scanline even-odd polygon coverage over 16-row Y-band-binned edges
//   (handles arbitrary figures, boolean outlines, offsets, holes, and self-intersections).
// - Paint: all 6 `Paint` modes (Solid, Linear, Radial, Corners, Checker, Grid) in exact sRGB/linear.
// - Stroke: 16x16 tile-binned trimmed + tapered capsule SDF coverage composited over fill.

struct ShapeUniforms {
    // x: width, y: height, z: tiles_x, w: flags (bit0=has_fill, bit1=has_stroke, bits8..11=paint_kind)
    dims: vec4<u32>,
    // Exclusive pixel bounding box of fill: [x0, y0, x1, y1]
    fill_bbox: vec4<u32>,
    // x: center.x, y: center.y, z: cell (checker/grid), w: line (grid)
    center_pat: vec4<f32>,
    // [from.x, from.y, to.x, to.y] in center-relative pixels
    paint_pts: vec4<f32>,
    // Shape center-relative bounds [left, top, right, bottom] for Paint::Corners
    around: vec4<f32>,
    // Paint colors: pre-encoded premul sRGB for Linear/Radial/Corners; premul linear for Solid/Checker/Grid
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    c3: vec4<f32>,
    // Premultiplied linear stroke color
    stroke_color: vec4<f32>,
};

struct StrokeSeg {
    ab: vec4<f32>,     // ax, ay, bx, by
    halves: vec4<f32>, // half_a, half_b, 0, 0
};

@group(0) @binding(0) var<uniform> u: ShapeUniforms;
@group(0) @binding(1) var dst: texture_storage_2d<rgba32float, write>;
// Fill edges oriented with y_lo < y_hi: (x_at_y_lo, y_lo, y_hi, dx_over_dy)
@group(0) @binding(2) var<storage, read> fill_edges: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> fill_band_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> fill_band_refs: array<u32>;
@group(0) @binding(5) var<storage, read> stroke_segs: array<StrokeSeg>;
@group(0) @binding(6) var<storage, read> stroke_tile_offsets: array<u32>;
@group(0) @binding(7) var<storage, read> stroke_tile_refs: array<u32>;

const PAINT_SOLID: u32 = 0u;
const PAINT_LINEAR: u32 = 1u;
const PAINT_RADIAL: u32 = 2u;
const PAINT_CORNERS: u32 = 3u;
const PAINT_CHECKER: u32 = 4u;
const PAINT_GRID: u32 = 5u;
const PAINT_DOTS: u32 = 6u;
const PAINT_TRIANGLES: u32 = 7u;

fn tile_hash(ix: i32, iy: i32) -> u32 {
    var h = bitcast<u32>(ix) * 374761393u + bitcast<u32>(iy) * 668265263u;
    h = h ^ (h >> 13u);
    h = h * 1274126177u;
    return h ^ (h >> 16u);
}

fn rotl32(v: u32, s: u32) -> u32 {
    return (v << s) | (v >> (32u - s));
}

fn hash_unit(h: u32) -> f32 {
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn sd_equilateral_triangle(px: f32, py: f32, angle: f32, r: f32) -> f32 {
    if r <= 0.0 {
        return 1e6;
    }
    let s = sin(angle);
    let c = cos(angle);
    let rx = (px * c + py * s) / r;
    let ry = (-px * s + py * c) / r;
    let k = 1.7320508;
    var x = abs(rx) - 1.0;
    var y = ry + 1.0 / k;
    if x + k * y > 0.0 {
        let nx = (x - k * y) * 0.5;
        let ny = (-k * x - y) * 0.5;
        x = nx;
        y = ny;
    }
    x = x - clamp(x, -2.0, 0.0);
    let len = length(vec2<f32>(x, y));
    let sgn = select(-1.0, 1.0, y >= 0.0);
    return -len * sgn * r;
}

fn srgb_to_linear_scalar(v: f32) -> f32 {
    let x = clamp(v, 0.0, 1.0);
    if x <= 0.04045 {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn decode_premul_srgb(c: vec4<f32>) -> vec4<f32> {
    let a = c.a;
    if a <= 0.0 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(
        srgb_to_linear_scalar(c.r / a) * a,
        srgb_to_linear_scalar(c.g / a) * a,
        srgb_to_linear_scalar(c.b / a) * a,
        a,
    );
}

fn rem_euclid_pos(a: f32, b: f32) -> f32 {
    let r = a - floor(a / b) * b;
    return select(max(r, 0.0), 0.0, r >= b);
}

fn eval_paint(x: f32, y: f32, kind: u32) -> vec4<f32> {
    if kind == PAINT_SOLID {
        return u.c0;
    }
    if kind == PAINT_LINEAR {
        let p_from = u.paint_pts.xy;
        let p_to = u.paint_pts.zw;
        let d = p_to - p_from;
        let len2 = dot(d, d);
        var along = 1.0;
        if len2 > 0.0 {
            along = clamp(((x - p_from.x) * d.x + (y - p_from.y) * d.y) / len2, 0.0, 1.0);
        }
        return decode_premul_srgb(mix(u.c0, u.c1, along));
    }
    if kind == PAINT_RADIAL {
        let p_from = u.paint_pts.xy;
        let p_to = u.paint_pts.zw;
        let reach = length(p_to - p_from);
        var out_t = 1.0;
        if reach > 0.0 {
            out_t = clamp(length(vec2<f32>(x - p_from.x, y - p_from.y)) / reach, 0.0, 1.0);
        }
        return decode_premul_srgb(mix(u.c0, u.c1, out_t));
    }
    if kind == PAINT_CORNERS {
        let low_x = u.around.x;
        let high_x = u.around.z;
        let low_y = u.around.y;
        let high_y = u.around.w;
        var across = 0.5;
        if high_x > low_x {
            across = clamp((x - low_x) / (high_x - low_x), 0.0, 1.0);
        }
        var down = 0.5;
        if high_y > low_y {
            down = clamp((y - low_y) / (high_y - low_y), 0.0, 1.0);
        }
        let top_c = mix(u.c0, u.c1, across);
        let bot_c = mix(u.c2, u.c3, across);
        return decode_premul_srgb(mix(top_c, bot_c, down));
    }
    if kind == PAINT_CHECKER {
        let cell = max(u.center_pat.z, 1.0);
        let p_from = u.paint_pts.xy;
        let sq = floor((x - p_from.x) / cell) + floor((y - p_from.y) / cell);
        let odd = rem_euclid_pos(sq, 2.0) >= 1.0;
        return select(u.c0, u.c1, odd);
    }
    if kind == PAINT_GRID {
        let cell = max(u.center_pat.z, 1.0);
        let line_w = u.center_pat.w;
        let p_from = u.paint_pts.xy;
        let ix = rem_euclid_pos(x - p_from.x, cell);
        let iy = rem_euclid_pos(y - p_from.y, cell);
        let dx = min(ix, cell - ix);
        let dy = min(iy, cell - iy);
        let cx = clamp(line_w * 0.5 - dx + 0.5, 0.0, 1.0);
        let cy = clamp(line_w * 0.5 - dy + 0.5, 0.0, 1.0);
        let on = max(cx, cy);
        return mix(u.c1, u.c0, on);
    }
    if kind == PAINT_DOTS {
        let cell = max(u.center_pat.z, 1.0);
        let radius = u.center_pat.w;
        let row_h = max(cell * 0.72, 1.0);
        let p_from = u.paint_pts.xy;
        let dx = x - p_from.x;
        let dy = y - p_from.y;
        let r_base = floor(dy / row_h);
        var min_d = 1e30;
        for (var dr = -1; dr <= 2; dr++) {
            let row = r_base + f32(dr);
            let odd = rem_euclid_pos(row, 2.0) >= 1.0;
            let ox = select(0.0, cell * 0.5, odd);
            let cx = floor((dx - ox) / cell + 0.5) * cell + ox;
            let cy = row * row_h;
            min_d = min(min_d, length(vec2<f32>(dx - cx, dy - cy)));
        }
        let on = clamp(radius - min_d + 0.5, 0.0, 1.0);
        return mix(u.c1, u.c0, on);
    }
    // PAINT_TRIANGLES
    let cell = max(u.center_pat.z, 1.0);
    let radius = u.center_pat.w;
    let p_from = u.paint_pts.xy;
    let dx = x - p_from.x;
    let dy = y - p_from.y;
    let c0x = i32(floor(dx / cell));
    let c0y = i32(floor(dy / cell));
    var best_cov = 0.0;
    var best_col = u.c0;
    for (var oy = -1; oy <= 1; oy++) {
        for (var ox = -1; ox <= 1; ox++) {
            let ix = c0x + ox;
            let iy = c0y + oy;
            let h0 = tile_hash(ix, iy);
            let h1 = tile_hash(ix + 17, iy - 31);
            let jx = 0.22 + 0.56 * hash_unit(h0);
            let jy = 0.22 + 0.56 * hash_unit(rotl32(h0, 13u));
            let ang = 6.283185307179586 * hash_unit(h1);
            let rad = radius * (0.65 + 0.50 * hash_unit(rotl32(h1, 11u)));
            let cx = (f32(ix) + jx) * cell;
            let cy = (f32(iy) + jy) * cell;
            let sd = sd_equilateral_triangle(dx - cx, dy - cy, ang, rad);
            let cov = clamp(-sd + 0.5, 0.0, 1.0);
            if cov > best_cov {
                best_cov = cov;
                if ((h1 & 1u) == 1u) && (u.c2.a > 0.0) {
                    best_col = u.c2;
                } else {
                    best_col = u.c0;
                }
            }
        }
    }
    return mix(u.c1, best_col, best_cov);
}

@compute @workgroup_size(16, 16)
fn shape_draw(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if id.x >= w || id.y >= h {
        return;
    }
    let flags = u.dims.w;
    let has_fill = (flags & 1u) != 0u;
    let has_stroke = (flags & 2u) != 0u;
    let paint_kind = (flags >> 8u) & 15u;

    var pixel = vec4<f32>(0.0);

    if has_fill
        && id.x >= u.fill_bbox.x
        && id.x < u.fill_bbox.z
        && id.y >= u.fill_bbox.y
        && id.y < u.fill_bbox.w
    {
        let band = id.y >> 4u;
        let band_start = fill_band_offsets[band];
        let band_end = fill_band_offsets[band + 1u];
        if band_start < band_end {
            let px0 = f32(id.x);
            let px1 = px0 + 1.0;
            let py0 = f32(id.y);
            var fill_cov = 0.0;
            for (var line = 0u; line < 4u; line++) {
                let sy = py0 + (f32(line) + 0.5) * 0.25;
                var inside_left = 0u;
                var xs: array<f32, 16>;
                var n_xs = 0u;
                for (var ei = band_start; ei < band_end; ei++) {
                    let e = fill_edges[fill_band_refs[ei]];
                    if sy < e.y || sy >= e.z {
                        continue;
                    }
                    let xc = e.x + (sy - e.y) * e.w;
                    if xc <= px0 {
                        inside_left ^= 1u;
                    } else if xc < px1 && n_xs < 16u {
                        var k = n_xs;
                        while k > 0u && xs[k - 1u] > xc {
                            xs[k] = xs[k - 1u];
                            k--;
                        }
                        xs[k] = xc;
                        n_xs++;
                    }
                }
                if n_xs == 0u {
                    if inside_left != 0u {
                        fill_cov += 0.25;
                    }
                } else {
                    var span_cov = 0.0;
                    var cur = px0;
                    var inside = inside_left;
                    for (var k = 0u; k < n_xs; k++) {
                        if inside != 0u {
                            span_cov += xs[k] - cur;
                        }
                        cur = xs[k];
                        inside ^= 1u;
                    }
                    if inside != 0u {
                        span_cov += px1 - cur;
                    }
                    fill_cov += span_cov * 0.25;
                }
            }
            if fill_cov > 0.0 {
                let cov = min(fill_cov, 1.0);
                let lx = f32(id.x) + 0.5 - u.center_pat.x;
                let ly = f32(id.y) + 0.5 - u.center_pat.y;
                let paint = eval_paint(lx, ly, paint_kind);
                pixel = paint * cov;
            }
        }
    }

    if has_stroke {
        let tx = id.x >> 4u;
        let ty = id.y >> 4u;
        let tile_idx = ty * u.dims.z + tx;
        let t_start = stroke_tile_offsets[tile_idx];
        let t_end = stroke_tile_offsets[tile_idx + 1u];
        if t_start < t_end {
            let p = vec2<f32>(f32(id.x) + 0.5, f32(id.y) + 0.5);
            var stroke_cov = 0.0;
            for (var si = t_start; si < t_end; si++) {
                let s = stroke_segs[stroke_tile_refs[si]];
                let a = s.ab.xy;
                let b = s.ab.zw;
                let ab = b - a;
                let along = dot(ab, ab);
                var t = 0.0;
                if along > 0.0 {
                    t = clamp(dot(p - a, ab) / along, 0.0, 1.0);
                }
                let d = length(p - a - ab * t);
                let half_w = s.halves.x + (s.halves.y - s.halves.x) * t;
                stroke_cov = max(stroke_cov, clamp(half_w - d + 0.5, 0.0, 1.0));
            }
            if stroke_cov > 0.0 {
                let keep = 1.0 - u.stroke_color.a * stroke_cov;
                pixel = u.stroke_color * stroke_cov + pixel * keep;
            }
        }
    }

    textureStore(dst, vec2<i32>(id.xy), pixel);
}
