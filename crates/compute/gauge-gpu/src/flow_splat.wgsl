// Lock-free deterministic Baker et al. forward splatting for GPU optical flow (`flow::flow_at`).
// Reads packed dual-luma (`ab.rg`) and dual-flow (`dual_flow = (f01.xy, f10.xy)`), handling both
// `0->1` and `1->0` directions in each atomicMin pass (4 dispatches total, zero CAS, zero races).

struct SplatU {
    // x: w, y: h, z..w: unused
    a: vec4<u32>,
    // x: t, y..w: unused
    p: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SplatU;
@group(0) @binding(1) var ab_luma: texture_2d<f32>;
@group(0) @binding(2) var dual_flow: texture_2d<f32>;

@group(1) @binding(0) var<storage, read_write> best_score: array<atomic<u32>>;
@group(1) @binding(1) var<storage, read_write> best_id: array<atomic<u32>>;

// Read-only / gather group for `splat_min_id` (reads `ro_score`, updates `rw_id`) and `splat_gather`.
@group(2) @binding(0) var<storage, read> ro_score: array<u32>;
@group(2) @binding(1) var<storage, read> ro_id: array<u32>;
@group(2) @binding(2) var dst_flow: texture_storage_2d<rgba32float, write>;

const FB_WEIGHT: f32 = 0.05;

fn is_finite_f32(v: f32) -> bool {
    return v == v && abs(v) < 1e30;
}

fn load_clamped(t: texture_2d<f32>, x: i32, y: i32, w: i32, h: i32) -> vec4<f32> {
    return textureLoad(t, vec2<i32>(clamp(x, 0, w - 1), clamp(y, 0, h - 1)), 0);
}

fn sample_grid(t: texture_2d<f32>, x_in: f32, y_in: f32, w: i32, h: i32) -> vec4<f32> {
    let x = select(0.0, x_in, is_finite_f32(x_in));
    let y = select(0.0, y_in, is_finite_f32(y_in));
    let x0f = floor(x);
    let y0f = floor(y);
    let fx = x - x0f;
    let fy = y - y0f;
    let x0 = i32(x0f);
    let y0 = i32(y0f);
    let a = load_clamped(t, x0, y0, w, h);
    let b = load_clamped(t, x0 + 1, y0, w, h);
    let c = load_clamped(t, x0, y0 + 1, w, h);
    let d = load_clamped(t, x0 + 1, y0 + 1, w, h);
    let top = a + (b - a) * fx;
    let bot = c + (d - c) * fx;
    return top + (bot - top) * fy;
}

fn splat_score_quad(tx: f32, ty: f32, bits: u32, w: i32, h: i32, uw: u32) {
    if !(tx > -1.0 && ty > -1.0 && tx < f32(w) && ty < f32(h)) {
        return;
    }
    let x0 = i32(floor(tx));
    let y0 = i32(floor(ty));
    if x0 >= 0 && x0 < w && y0 >= 0 && y0 < h {
        atomicMin(&best_score[u32(y0) * uw + u32(x0)], bits);
    }
    if x0 + 1 >= 0 && x0 + 1 < w && y0 >= 0 && y0 < h {
        atomicMin(&best_score[u32(y0) * uw + u32(x0 + 1)], bits);
    }
    if x0 >= 0 && x0 < w && y0 + 1 >= 0 && y0 + 1 < h {
        atomicMin(&best_score[u32(y0 + 1) * uw + u32(x0)], bits);
    }
    if x0 + 1 >= 0 && x0 + 1 < w && y0 + 1 >= 0 && y0 + 1 < h {
        atomicMin(&best_score[u32(y0 + 1) * uw + u32(x0 + 1)], bits);
    }
}

fn splat_id_quad(tx: f32, ty: f32, bits: u32, key: u32, w: i32, h: i32, uw: u32) {
    if !(tx > -1.0 && ty > -1.0 && tx < f32(w) && ty < f32(h)) {
        return;
    }
    let x0 = i32(floor(tx));
    let y0 = i32(floor(ty));
    if x0 >= 0 && x0 < w && y0 >= 0 && y0 < h {
        let j = u32(y0) * uw + u32(x0);
        if ro_score[j] == bits {
            atomicMin(&best_id[j], key);
        }
    }
    if x0 + 1 >= 0 && x0 + 1 < w && y0 >= 0 && y0 < h {
        let j = u32(y0) * uw + u32(x0 + 1);
        if ro_score[j] == bits {
            atomicMin(&best_id[j], key);
        }
    }
    if x0 >= 0 && x0 < w && y0 + 1 >= 0 && y0 + 1 < h {
        let j = u32(y0 + 1) * uw + u32(x0);
        if ro_score[j] == bits {
            atomicMin(&best_id[j], key);
        }
    }
    if x0 + 1 >= 0 && x0 + 1 < w && y0 + 1 >= 0 && y0 + 1 < h {
        let j = u32(y0 + 1) * uw + u32(x0 + 1);
        if ro_score[j] == bits {
            atomicMin(&best_id[j], key);
        }
    }
}

@compute @workgroup_size(64)
fn splat_clear(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = u.a.x * u.a.y;
    if id.x >= n {
        return;
    }
    atomicStore(&best_score[id.x], 0xffffffffu);
    atomicStore(&best_id[id.x], 0xffffffffu);
}

@compute @workgroup_size(16, 16)
fn splat_min_score(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let w = i32(u.a.x);
    let h = i32(u.a.y);
    let uw = u.a.x;
    let p = vec2<i32>(id.xy);
    let ab = textureLoad(ab_luma, p, 0).rg;
    let fl = textureLoad(dual_flow, p, 0);
    let t = u.p.x;

    // Direction 0: 0 -> 1
    let f0 = fl.xy;
    let q0x = f32(id.x) + f0.x;
    let q0y = f32(id.y) + f0.y;
    let photo0 = abs(ab.x - sample_grid(ab_luma, q0x, q0y, w, h).g);
    let rev0 = sample_grid(dual_flow, q0x, q0y, w, h).zw;
    let score0 = photo0 + FB_WEIGHT * min(length(f0 + rev0), 100.0);
    if score0 >= 0.0 && score0 < 1e30 {
        splat_score_quad(f32(id.x) + t * f0.x, f32(id.y) + t * f0.y, bitcast<u32>(score0), w, h, uw);
    }

    // Direction 1: 1 -> 0
    let f1 = fl.zw;
    let q1x = f32(id.x) + f1.x;
    let q1y = f32(id.y) + f1.y;
    let photo1 = abs(ab.y - sample_grid(ab_luma, q1x, q1y, w, h).r);
    let rev1 = sample_grid(dual_flow, q1x, q1y, w, h).xy;
    let score1 = photo1 + FB_WEIGHT * min(length(f1 + rev1), 100.0);
    if score1 >= 0.0 && score1 < 1e30 {
        let t1 = 1.0 - t;
        splat_score_quad(f32(id.x) + t1 * f1.x, f32(id.y) + t1 * f1.y, bitcast<u32>(score1), w, h, uw);
    }
}

@compute @workgroup_size(16, 16)
fn splat_min_id(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let w = i32(u.a.x);
    let h = i32(u.a.y);
    let uw = u.a.x;
    let p = vec2<i32>(id.xy);
    let ab = textureLoad(ab_luma, p, 0).rg;
    let fl = textureLoad(dual_flow, p, 0);
    let t = u.p.x;
    let idx = id.y * uw + id.x;

    // Direction 0: 0 -> 1 (key has dir=0 in bit 24)
    let f0 = fl.xy;
    let q0x = f32(id.x) + f0.x;
    let q0y = f32(id.y) + f0.y;
    let photo0 = abs(ab.x - sample_grid(ab_luma, q0x, q0y, w, h).g);
    let rev0 = sample_grid(dual_flow, q0x, q0y, w, h).zw;
    let score0 = photo0 + FB_WEIGHT * min(length(f0 + rev0), 100.0);
    if score0 >= 0.0 && score0 < 1e30 {
        splat_id_quad(f32(id.x) + t * f0.x, f32(id.y) + t * f0.y, bitcast<u32>(score0), idx, w, h, uw);
    }

    // Direction 1: 1 -> 0 (key has dir=1 in bit 24)
    let f1 = fl.zw;
    let q1x = f32(id.x) + f1.x;
    let q1y = f32(id.y) + f1.y;
    let photo1 = abs(ab.y - sample_grid(ab_luma, q1x, q1y, w, h).r);
    let rev1 = sample_grid(dual_flow, q1x, q1y, w, h).xy;
    let score1 = photo1 + FB_WEIGHT * min(length(f1 + rev1), 100.0);
    if score1 >= 0.0 && score1 < 1e30 {
        let t1 = 1.0 - t;
        splat_id_quad(
            f32(id.x) + t1 * f1.x,
            f32(id.y) + t1 * f1.y,
            bitcast<u32>(score1),
            (1u << 24u) | idx,
            w,
            h,
            uw,
        );
    }
}

// Coalesced gather of winning splat flow from packed `dual_flow = (f01.xy, f10.xy)`.
@compute @workgroup_size(16, 16)
fn splat_gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.a.x || id.y >= u.a.y {
        return;
    }
    let uw = u.a.x;
    let key = ro_id[id.y * uw + id.x];
    let p = vec2<i32>(id.xy);
    if key == 0xffffffffu {
        textureStore(dst_flow, p, vec4(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let dir = key >> 24u;
    let src_i = key & 0xffffffu;
    let sp = vec2<i32>(i32(src_i % uw), i32(src_i / uw));
    let both = textureLoad(dual_flow, sp, 0);
    let fl = select(-both.zw, both.xy, dir == 0u);
    textureStore(dst_flow, p, vec4(fl, 1.0, 1.0));
}
