// A camera's blur of a clip in depth: the passes of `gauge-compose/src/draw/focus.rs`, the CPU reference.
// A picture is gathered at a few radii and each pixel mixes the two around its own, which it has from
// how far off its plane is there. What radii those are depends on what was drawn, and a kernel cannot
// make textures, so `find_reach` and `find_range` say what is needed for the frame to ask for it.

struct Span {
    dy: i32,
    // Where the span's ends are from the pixel, in whole sums past `room`, and the rest of the way.
    high: i32,
    low: i32,
    unused: i32,
    parts: vec4<f32>, // high's, low's
};

struct U {
    size: vec4<i32>,     // w, h of what is read; how many sums each row has either side; depth's first row
    area: vec4<i32>,     // left, top, right, bottom it is needed in, of this picture, all included
    focus: vec4<f32>,    // focus, aperture, most, no_depth_radius
    margin: vec4<f32>,   // a blur's reach past what it has: by the radius, and more
    gather: vec4<f32>,   // the disc's area, the least and most radius that read this level, how many spans
    levels: array<vec4<f32>, 7>, // radius, how much smaller it is gathered, w, h
    counts: vec4<i32>,   // how many levels, how much smaller this one is gathered
    spans: array<Span, 17>,
};

// As `found` has them: where what has alpha is, as far as its radius, and the radii around that.
const LEFT: u32 = 0u;
const TOP: u32 = 1u;
const RIGHT: u32 = 2u;
const BOTTOM: u32 = 3u;
const REACH: u32 = 4u;
const LEAST: u32 = 5u;
const MOST: u32 = 6u;

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var depths: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> found: array<atomic<u32>>;
@group(0) @binding(5) var level0: texture_2d<f32>;
@group(0) @binding(6) var level1: texture_2d<f32>;
@group(0) @binding(7) var level2: texture_2d<f32>;
@group(0) @binding(8) var level3: texture_2d<f32>;
@group(0) @binding(9) var level4: texture_2d<f32>;
@group(0) @binding(10) var level5: texture_2d<f32>;
@group(0) @binding(11) var level6: texture_2d<f32>;

const TILE: i32 = 16;
// `INFINITY` on the CPU, as `depth.wgsl` writes it.
const NOT_THERE: f32 = 1e29;

// `focus::radius_at`, using `u.focus.w` (`no_depth_radius`) where `depths` holds `NO_DEPTH`.
fn radius_at(x: i32, y: i32) -> f32 {
    let depth = textureLoad(depths, vec2(x, y + u.size.w), 0).r;
    if depth >= NOT_THERE {
        return u.focus.w;
    }
    if depth <= 0.0 {
        return u.focus.z;
    }
    return min(u.focus.y * abs(depth - u.focus.x) / depth, u.focus.z);
}

// Workgroup-shared scratch for parallel tile reductions (`find_reach`, `find_range`) and tiled
// Hillis-Steele prefix scans (`row_sums`). Each entry point only reserves what it references.
var<workgroup> wg_left: array<u32, 256>;
var<workgroup> wg_top: array<u32, 256>;
var<workgroup> wg_right: array<u32, 256>;
var<workgroup> wg_bottom: array<u32, 256>;
var<workgroup> wg_reach: array<u32, 256>;
var<workgroup> scan_a: array<vec4<f32>, 256>;
var<workgroup> scan_b: array<vec4<f32>, 256>;

// A 16x16 tile at a time, one thread per pixel across full Wave64 wavefronts, reducing in LDS so
// `found` is touched once per non-empty tile and not once per pixel. A radius is never negative,
// so its IEEE-754 bits are in the same order as its float value.
@compute @workgroup_size(16, 16)
fn find_reach(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let x = i32(id.x);
    let y = i32(id.y);
    var lx = 0xffffffffu;
    var ly = 0xffffffffu;
    var hx = 0u;
    var hy = 0u;
    var r = 0u;
    if x < u.size.x && y < u.size.y {
        if textureLoad(src, vec2(x, y), 0).a > 0.0 {
            lx = id.x;
            ly = id.y;
            hx = id.x;
            hy = id.y;
            r = bitcast<u32>(max(radius_at(x, y), 0.0));
        }
    }
    wg_left[lid] = lx;
    wg_top[lid] = ly;
    wg_right[lid] = hx;
    wg_bottom[lid] = hy;
    wg_reach[lid] = r;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if lid < stride {
            wg_left[lid] = min(wg_left[lid], wg_left[lid + stride]);
            wg_top[lid] = min(wg_top[lid], wg_top[lid + stride]);
            wg_right[lid] = max(wg_right[lid], wg_right[lid + stride]);
            wg_bottom[lid] = max(wg_bottom[lid], wg_bottom[lid + stride]);
            wg_reach[lid] = max(wg_reach[lid], wg_reach[lid + stride]);
        }
        workgroupBarrier();
    }
    if lid == 0u && wg_left[0u] != 0xffffffffu {
        atomicMin(&found[LEFT], wg_left[0u]);
        atomicMin(&found[TOP], wg_top[0u]);
        atomicMax(&found[RIGHT], wg_right[0u]);
        atomicMax(&found[BOTTOM], wg_bottom[0u]);
        atomicMax(&found[REACH], wg_reach[0u]);
    }
}

@compute @workgroup_size(16, 16)
fn find_range(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let reach = bitcast<f32>(atomicLoad(&found[REACH]));
    let margin = i32(ceil(reach * u.margin.x) + u.margin.y);
    let area_low = max(vec2(i32(atomicLoad(&found[LEFT])), i32(atomicLoad(&found[TOP]))) - margin, vec2(0));
    let area_high = min(
        vec2(i32(atomicLoad(&found[RIGHT])), i32(atomicLoad(&found[BOTTOM]))) + margin,
        u.size.xy - 1,
    );
    let x = i32(id.x);
    let y = i32(id.y);
    var lo = 0x7f7fffffu;
    var hi = 0u;
    var has_any = 0u;
    if x >= area_low.x && x <= area_high.x && y >= area_low.y && y <= area_high.y {
        let bits = bitcast<u32>(max(radius_at(x, y), 0.0));
        lo = bits;
        hi = bits;
        has_any = 1u;
    }
    wg_left[lid] = lo;
    wg_right[lid] = hi;
    wg_top[lid] = has_any;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if lid < stride {
            wg_left[lid] = min(wg_left[lid], wg_left[lid + stride]);
            wg_right[lid] = max(wg_right[lid], wg_right[lid + stride]);
            wg_top[lid] = wg_top[lid] | wg_top[lid + stride];
        }
        workgroupBarrier();
    }
    if lid == 0u && wg_top[0u] != 0u {
        atomicMin(&found[LEAST], wg_left[0u]);
        atomicMax(&found[MOST], wg_right[0u]);
    }
}

// `focus::shrunk`, over what a gather reads.
@compute @workgroup_size(16, 16)
fn shrink(@builtin(global_invocation_id) id: vec3<u32>) {
    let by = u.counts.y;
    let at = vec2<i32>(id.xy);
    if any(at < u.area.xy) || any(at > u.area.zw) {
        return;
    }
    let end = min((at + 1) * by, u.size.xy);
    var sum = vec4(0.0);
    var count = 0.0;
    for (var y = at.y * by; y < end.y; y++) {
        for (var x = at.x * by; x < end.x; x++) {
            sum += textureLoad(src, vec2(x, y), 0);
            count += 1.0;
        }
    }
    textureStore(dst, at, sum / count);
}

// `focus::running_sums` over what a gather reads, one 256-thread workgroup per row using coalesced
// tiled Hillis-Steele inclusive prefix scans (8 LDS barriers per 256-pixel tile, full Wave64
// occupancy, and O(log 256 + W/256) rounding error).
@compute @workgroup_size(256)
fn row_sums(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let y = i32(wid.x) + u.area.y;
    let w = u.size.x;
    let room = u.size.z;
    let start = u.area.x;
    let end = u.area.z;
    if lid == 0u {
        textureStore(dst, vec2(room + start, y), vec4(0.0));
    }
    if start == 0 {
        let first = textureLoad(src, vec2(0, y), 0);
        for (var index = i32(lid); index < room; index += 256) {
            textureStore(dst, vec2(index, y), -first * f32(room - index));
        }
    }
    var carry = vec4(0.0);
    for (var base = start; base <= end; base += 256) {
        let x = base + i32(lid);
        var v = vec4(0.0);
        if x <= end {
            v = textureLoad(src, vec2(x, y), 0);
        }
        scan_a[lid] = v;
        workgroupBarrier();
        for (var s = 0u; s < 4u; s++) {
            let o1 = 1u << (s * 2u);
            var t1 = scan_a[lid];
            if lid >= o1 {
                t1 += scan_a[lid - o1];
            }
            scan_b[lid] = t1;
            workgroupBarrier();

            let o2 = o1 << 1u;
            var t2 = scan_b[lid];
            if lid >= o2 {
                t2 += scan_b[lid - o2];
            }
            scan_a[lid] = t2;
            workgroupBarrier();
        }
        let tile_sum = scan_a[lid];
        let tile_total = scan_a[255u];
        if x <= end {
            textureStore(dst, vec2(room + x + 1, y), carry + tile_sum);
        }
        carry += tile_total;
        workgroupBarrier();
    }
    if end == w - 1 {
        let last = textureLoad(src, vec2(w - 1, y), 0);
        for (var k = i32(lid); k < room; k += 256) {
            textureStore(dst, vec2(room + w + 1 + k, y), carry + last * f32(k + 1));
        }
    }
}

// `focus::gathered`, from `row_sums`. At its own size a pixel reads only the levels around its radius,
// so the rest of the frame need not have them.
@compute @workgroup_size(16, 16)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = vec2<i32>(id.xy);
    if any(at < u.area.xy) || any(at > u.area.zw) {
        return;
    }
    if u.counts.y == 1 {
        let radius = radius_at(at.x, at.y);
        if radius < u.gather.y || radius > u.gather.z {
            return;
        }
    }
    let spans = i32(u.gather.w);
    var sum = vec4(0.0);
    for (var index = 0; index < spans; index++) {
        let span = u.spans[index];
        let line = clamp(at.y + span.dy, 0, u.size.y - 1);
        let a = textureLoad(src, vec2(span.high + at.x, line), 0);
        let b = textureLoad(src, vec2(span.high + at.x + 1, line), 0);
        let c = textureLoad(src, vec2(span.low + at.x, line), 0);
        let d = textureLoad(src, vec2(span.low + at.x + 1, line), 0);
        sum += a + (b - a) * span.parts.x - c - (d - c) * span.parts.y;
    }
    textureStore(dst, at, sum / u.gather.x);
}

fn level_at(level: i32, at: vec2<i32>) -> vec4<f32> {
    switch level {
        case 0: { return textureLoad(level0, at, 0); }
        case 1: { return textureLoad(level1, at, 0); }
        case 2: { return textureLoad(level2, at, 0); }
        case 3: { return textureLoad(level3, at, 0); }
        case 4: { return textureLoad(level4, at, 0); }
        case 5: { return textureLoad(level5, at, 0); }
        default: { return textureLoad(level6, at, 0); }
    }
}

// `Image::sample_bilinear_clamped` at a pixel of the frame, on what was gathered smaller.
fn read(level: i32, x: i32, y: i32) -> vec4<f32> {
    let info = u.levels[level];
    let by = info.y;
    if by == 1.0 {
        return level_at(level, vec2(x, y));
    }
    let size = info.zw;
    let f = clamp((vec2(f32(x), f32(y)) + 0.5) / by - 0.5, vec2(0.0), size - 1.0);
    let p0 = vec2<i32>(floor(f));
    let p1 = min(p0 + 1, vec2<i32>(size) - 1);
    let t = f - vec2<f32>(p0);
    let a = level_at(level, p0);
    let b = level_at(level, vec2(p1.x, p0.y));
    let c = level_at(level, vec2(p0.x, p1.y));
    let d = level_at(level, p1);
    let top = a + (b - a) * t.x;
    let bottom = c + (d - c) * t.x;
    return top + (bottom - top) * t.y;
}

// The end of `focus::blurred`.
@compute @workgroup_size(16, 16)
fn focused(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = vec2<i32>(id.xy);
    if any(at >= u.size.xy) {
        return;
    }
    if any(at < u.area.xy) || any(at > u.area.zw) {
        textureStore(dst, at, vec4(0.0));
        return;
    }
    let own = radius_at(at.x, at.y);
    let count = u.counts.x;
    var next = 0;
    while next < count && u.levels[next].x < own {
        next++;
    }
    var pixel: vec4<f32>;
    if next == 0 {
        pixel = read(0, at.x, at.y);
    } else if next == count {
        pixel = read(count - 1, at.x, at.y);
    } else {
        let low = u.levels[next - 1].x;
        let along = (own - low) / (u.levels[next].x - low);
        let a = read(next - 1, at.x, at.y);
        pixel = a + (read(next, at.x, at.y) - a) * along;
    }
    textureStore(dst, at, pixel);
}
