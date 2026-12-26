// Clips in depth: the arithmetic of `gauge-compose/src/draw/three_d.rs`, the CPU reference, with the
// world measured from the eye so that 32 bits are enough. Each pixel's ray meets a clip's plane, reads
// its picture there, and is lit, with what stands in a light's way read from buffers made ahead
// (`depth_prep.wgsl`), since a kernel cannot take a varying number of textures.

struct U {
    size: vec4<u32>,   // output w, h, picture w, h
    what: vec4<u32>,   // this clip's number, write depth, depth's first row, its own table is summed
    crop: vec4<f32>,   // left, top, right, bottom
    origin: vec4<f32>, // the plane's first pixel; w: how much of its size the picture is read at
    back: vec4<f32>,   // the same of the plane behind it, for a solid
    normal: vec4<f32>,
    across: vec4<f32>, // a unit long, for a solid's sides; w: the least steps its bevel asks of a ray
    down: vec4<f32>,   // a unit long, for a solid's sides
    to_u: vec4<f32>,
    to_v: vec4<f32>,
    bevel: vec4<f32>,  // how wide its bevel is and how deep the solid, in the pixels the picture is read at; 1 if round; `Plane::stretch`
    depth_at: vec4<u32>, // depth tile x origin (`first_col`), `part_mat_off`, `part_mat_count`, the first row `raster_vis` holds
};

struct Light {
    place: vec4<f32>, // a point's place or the way back along a directional's light; w: shadow
    color: vec4<f32>, // w: a point's radius or a directional's spread
    what: vec4<u32>,  // kind, irradiance offset in `floats`, has table, unconvolved radiance offset
};

struct Scene {
    right: vec4<f32>,   // w: focal
    down: vec4<f32>,    // w: center x
    forward: vec4<f32>, // w: center y
    counts: vec4<u32>,  // lights, stand-ins, mesh casters, mesh table start
    tlas: vec4<u32>,    // mesh TLAS table start, TLAS node count, unused, unused
    near: vec4<f32>,    // how near is seen, each ray's share of a light
    spiral: array<vec2<f32>, 32>,
    lights: array<Light>,
};

struct Caster {
    what: vec4<u32>,   // clip, opaque all over, where its alpha is, where its table is
    size: vec4<u32>,   // picture w, h, it has a table
    crop: vec4<f32>,
    origin: vec4<f32>, // w: opacity
    normal: vec4<f32>,
    to_u: vec4<f32>,
    to_v: vec4<f32>,
    across: vec4<f32>, // a unit long; w: how many of its pixels a pixel of the world is
    down: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var depth_out: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var<storage, read> scene: Scene;
@group(0) @binding(5) var<storage, read> casters: array<Caster>;
@group(0) @binding(6) var<storage, read> floats: array<f32>;
@group(0) @binding(7) var<storage, read> tables: array<u32>;
@group(0) @binding(8) var<storage, read> own_table: array<u32>;
@group(0) @binding(9) var distance: texture_2d<f32>;

// The 3D mesh rasterizer's triangles and materials, the visibility buffer `vis_raster` made of
// them, and their pictures, which `shade_pbr` reads.
@group(1) @binding(0) var<storage, read> raster_tris: array<f32>;
@group(1) @binding(1) var<storage, read> raster_vis: array<u32>;
@group(1) @binding(2) var<storage, read> raster_tex: array<u32>;

const RAYS: u32 = 32u;
const MOST_STEPS: u32 = 1024u;
const SIDE_REACH: f32 = 2.0;
const FAR: f32 = 1e30;
// `INFINITY` on the CPU, which a kernel cannot be sure to compute with.
// Whether `raster_lit` reads baked specular pictures. The host builds it a second time with
// this true, for triangles that have one among their materials (`baked_depth_source` in
// depth.rs): reading a second picture in the kernel makes every lit pixel of every mesh slower
// on the MI250, whether or not its part has one (a 1280x720 PBR frame 21 ms to 31 ms).
const BAKED_SPECULAR: bool = false;
// Whether `raster_lit` reads extended glTF 2.0 PBR maps (`normal`, `metallicRoughness`,
// `emissive`, `occlusion`) or runs `alphaMode=MASK` discard (`extended_depth_source` in depth.rs).
const EXTENDED_MAT: bool = false;
const NO_DEPTH: f32 = 1e30;
const TAU: f32 = 6.283185307179586;
const PI: f32 = 3.141592653589793;
const ACROSS: i32 = 32;
const DOWN: i32 = 16;

const AMBIENT: u32 = 0u;
const POINT: u32 = 1u;
const DIRECTIONAL: u32 = 2u;
const SH: u32 = 4u;
const SPOT: u32 = 5u;

const TAKES_NOTHING: f32 = 0.0;
const TAKES_SOME: f32 = 1.0;
const TAKES_ALL: f32 = 2.0;

fn unit(a: vec3<f32>) -> vec3<f32> {
    let length = sqrt(dot(a, a));
    return select(a, a / length, length > 1e-12);
}

struct Met {
    ok: bool,
    hit: vec3<f32>,
    ahead: f32,
};

// `Scene::meets`.
fn meets(origin: vec3<f32>, place: vec2<f32>) -> Met {
    let ray = scene.right.xyz * (place.x - scene.down.w)
        + scene.down.xyz * (place.y - scene.forward.w)
        + scene.forward.xyz * scene.right.w;
    let toward = dot(ray, u.normal.xyz);
    if abs(toward) < 1e-12 {
        return Met(false, vec3(0.0), 0.0);
    }
    let along = dot(origin, u.normal.xyz) / toward;
    let ahead = along * dot(ray, scene.forward.xyz);
    if ahead < scene.near.x {
        return Met(false, vec3(0.0), 0.0);
    }
    return Met(true, ray * along, ahead);
}

fn at_plane(origin: vec3<f32>, hit: vec3<f32>) -> vec2<f32> {
    let start = hit - origin;
    return vec2(dot(start, u.to_u.xyz), dot(start, u.to_v.xyz));
}

// A pixel of the picture, transparent outside it.
fn pixel(x: i32, y: i32) -> vec4<f32> {
    if x < 0 || y < 0 || x >= i32(u.size.z) || y >= i32(u.size.w) {
        return vec4(0.0);
    }
    return textureLoad(src, vec2(x, y), 0);
}

// `Image::sample_bilinear`.
fn sample(x: f32, y: f32) -> vec4<f32> {
    let f = vec2(x, y) - 0.5;
    let whole = floor(f);
    let t = f - whole;
    let x0 = i32(whole.x);
    let y0 = i32(whole.y);
    let a = pixel(x0, y0);
    let b = pixel(x0 + 1, y0);
    let c = pixel(x0, y0 + 1);
    let d = pixel(x0 + 1, y0 + 1);
    let top = a + (b - a) * t.x;
    let bottom = c + (d - c) * t.x;
    return top + (bottom - top) * t.y;
}

// `Held::over` on a caster's table.
fn caster_holds(index: u32, summed: bool, area: vec4<f32>) -> vec2<u32> {
    let w = casters[index].size.x;
    let h = casters[index].size.y;
    let x0 = min(u32(max(area.x, 0.0)), w);
    let x1 = min(u32(max(area.z, 0.0)), w);
    let y0 = min(u32(max(area.y, 0.0)), h);
    let y1 = min(u32(max(area.w, 0.0)), h);
    let whole = (x1 - min(x0, x1)) * (y1 - min(y0, y1)) * 255u;
    if !summed {
        return vec2(whole, whole);
    }
    let stride = w + 1u;
    let start = casters[index].what.w;
    let held = tables[start + y1 * stride + x1]
        + tables[start + y0 * stride + x0]
        - tables[start + y1 * stride + x0]
        - tables[start + y0 * stride + x1];
    return vec2(held, whole);
}

// Whether a caster goes by its table: not one found to be opaque all over.
fn is_summed(index: u32) -> bool {
    if casters[index].size.z == 0u {
        return false;
    }
    let w = casters[index].size.x;
    let h = casters[index].size.y;
    let last = casters[index].what.w + h * (w + 1u) + w;
    return tables[last] != w * h * 255u;
}

fn caster_alpha(index: u32, x: i32, y: i32) -> f32 {
    let w = i32(casters[index].size.x);
    let h = i32(casters[index].size.y);
    if x < 0 || y < 0 || x >= w || y >= h {
        return 0.0;
    }
    if casters[index].what.y != 0u {
        return 1.0;
    }
    return floats[casters[index].what.z + u32(y) * u32(w) + u32(x)];
}

// `Caster::lets_through`.
fn lets_through(index: u32, start: vec3<f32>, way: vec3<f32>, reach: f32) -> f32 {
    let normal = casters[index].normal.xyz;
    let toward = dot(way, normal);
    if abs(toward) < 1e-9 {
        return 1.0;
    }
    let to_it = casters[index].origin.xyz - start;
    let along = dot(to_it, normal) / toward;
    if along < 1.0 || along > reach - 1.0 {
        return 1.0;
    }
    let hit = way * along - to_it;
    let at = vec2(dot(hit, casters[index].to_u.xyz), dot(hit, casters[index].to_v.xyz));
    let crop = casters[index].crop;
    if at.x < crop.x || at.y < crop.y || at.x > crop.z || at.y > crop.w {
        return 1.0;
    }
    let f = at - 0.5;
    let whole = floor(f);
    let t = f - whole;
    let x0 = i32(whole.x);
    let y0 = i32(whole.y);
    let a = caster_alpha(index, x0, y0);
    let b = caster_alpha(index, x0 + 1, y0);
    let c = caster_alpha(index, x0, y0 + 1);
    let d = caster_alpha(index, x0 + 1, y0 + 1);
    let top = a + (b - a) * t.x;
    let bottom = c + (d - c) * t.x;
    return 1.0 - (top + (bottom - top) * t.y) * casters[index].origin.w;
}

// Stackless BVH ray-triangle intersection for a GPU mesh shadow caster (`mesh::Standing`).
fn mesh_ray_hit(m: u32, start: vec3<f32>, way: vec3<f32>, reach: f32) -> bool {
    let base = scene.counts.w + m * 4u;
    let box_start = tables[base + 1u];
    let box_count = tables[base + 2u];
    if box_count == 0u {
        return false;
    }
    let inv = vec3(
        1.0 / select(way.x, 1e-20, abs(way.x) < 1e-20),
        1.0 / select(way.y, 1e-20, abs(way.y) < 1e-20),
        1.0 / select(way.z, 1e-20, abs(way.z) < 1e-20),
    );
    let t_min = 1e-4;
    let t_max = reach;
    var node = 0u;
    while node < box_count {
        let nb = box_start + node * 4u;
        let bi = tables[nb];
        let least = vec3(floats[bi], floats[bi + 1u], floats[bi + 2u]);
        let most = vec3(floats[bi + 3u], floats[bi + 4u], floats[bi + 5u]);
        let t0 = (least - start) * inv;
        let t1 = (most - start) * inv;
        let enters = max(
            t_min,
            max(min(t0.x, t1.x), max(min(t0.y, t1.y), min(t0.z, t1.z))),
        );
        let leaves = min(
            t_max,
            min(max(t0.x, t1.x), min(max(t0.y, t1.y), max(t0.z, t1.z))),
        );
        if enters > leaves {
            node = tables[nb + 3u];
            continue;
        }
        let tri_count = tables[nb + 2u];
        if tri_count > 0u {
            let tri_base = tables[nb + 1u];
            for (var k = 0u; k < tri_count; k++) {
                let tf = tri_base + k * 9u;
                let corner = vec3(floats[tf], floats[tf + 1u], floats[tf + 2u]);
                let e1 = vec3(floats[tf + 3u], floats[tf + 4u], floats[tf + 5u]);
                let e2 = vec3(floats[tf + 6u], floats[tf + 7u], floats[tf + 8u]);
                let across = cross(way, e2);
                let facing = dot(e1, across);
                if abs(facing) < 1e-12 {
                    continue;
                }
                let from_c = start - corner;
                let u_b = dot(from_c, across) / facing;
                if u_b < 0.0 || u_b > 1.0 {
                    continue;
                }
                let beside = cross(from_c, e1);
                let v_b = dot(way, beside) / facing;
                if v_b < 0.0 || u_b + v_b > 1.0 {
                    continue;
                }
                let t_hit = dot(e2, beside) / facing;
                if t_hit > t_min && t_hit < t_max {
                    return true;
                }
            }
        }
        node += 1u;
    }
    return false;
}

// `Scene::gets_through`. Supports intra-GLB mesh self-shadowing via slope-scaled normal offset
// (`at_self = at + n * self_bias`) so multi-object Python-authored `.glb` worlds cast shadows cleanly
// onto their own floors and limbs without self-intersection acne.
fn gets_through(
    at: vec3<f32>,
    n: vec3<f32>,
    way: vec3<f32>,
    reach: f32,
    shadow: f32,
    clip_id: u32,
    self_bias: f32,
) -> f32 {
    if shadow <= 0.0 {
        return 1.0;
    }
    var through = 1.0;
    for (var index = 0u; index < scene.counts.y; index++) {
        if casters[index].what.x != clip_id {
            through *= lets_through(index, at, way, reach);
            if through <= 0.0 {
                return 1.0 - shadow;
            }
        }
    }
    let tlas_count = scene.tlas.y;
    if tlas_count > 0u {
        let tlas_start = scene.tlas.x;
        let inv = vec3(
            1.0 / select(way.x, 1e-20, abs(way.x) < 1e-20),
            1.0 / select(way.y, 1e-20, abs(way.y) < 1e-20),
            1.0 / select(way.z, 1e-20, abs(way.z) < 1e-20),
        );
        let at_self = at + n * self_bias;
        let reach_self = select(max(reach - dot(n, way) * self_bias, 0.0), FAR, reach >= FAR * 0.5);
        let t_min = 1e-4;
        var node = 0u;
        while node < tlas_count {
            let nb = tlas_start + node * 4u;
            let bi = tables[nb];
            let least = vec3(floats[bi], floats[bi + 1u], floats[bi + 2u]);
            let most = vec3(floats[bi + 3u], floats[bi + 4u], floats[bi + 5u]);
            let t0 = (least - at) * inv;
            let t1 = (most - at) * inv;
            let enters = max(
                t_min,
                max(min(t0.x, t1.x), max(min(t0.y, t1.y), min(t0.z, t1.z))),
            );
            let leaves = min(
                reach,
                min(max(t0.x, t1.x), min(max(t0.y, t1.y), max(t0.z, t1.z))),
            );
            if enters > leaves {
                node = tables[nb + 3u];
                continue;
            }
            if tables[nb + 2u] != 0u {
                let m = tables[nb + 1u];
                let base = scene.counts.w + m * 4u;
                let is_self = tables[base] == clip_id;
                var hit = false;
                if is_self {
                    hit = reach_self > 1e-4 && mesh_ray_hit(m, at_self, way, reach_self);
                } else {
                    hit = mesh_ray_hit(m, at, way, reach);
                }
                if hit {
                    through *= 1.0 - floats[tables[base + 3u]];
                    if through <= 0.0 {
                        return 1.0 - shadow;
                    }
                }
            }
            node += 1u;
        }
    }
    return 1.0 - shadow * (1.0 - through);
}

// `Caster::takes`: x says what it does to the rays, and y how much of each it lets through if all.
fn takes(index: u32, summed: bool, start: vec3<f32>, around: array<vec4<f32>, 4>) -> vec2<f32> {
    let normal = casters[index].normal.xyz;
    let to_it = casters[index].origin.xyz - start;
    let off_plane = dot(to_it, normal);
    var left = FAR;
    var top = FAR;
    var right = -FAR;
    var bottom = -FAR;
    var crossing = 0;
    for (var ray = 0; ray < 4; ray++) {
        let way = around[ray].xyz;
        let toward = dot(way, normal);
        if toward == 0.0 {
            continue;
        }
        let along = off_plane / toward;
        if along > 0.0 && along <= around[ray].w {
            crossing += 1;
            let hit = way * along - to_it;
            let u_at = dot(hit, casters[index].to_u.xyz);
            let v_at = dot(hit, casters[index].to_v.xyz);
            left = min(left, u_at);
            right = max(right, u_at);
            top = min(top, v_at);
            bottom = max(bottom, v_at);
        }
    }
    if crossing == 0 {
        return vec2(TAKES_NOTHING, 0.0);
    }
    if crossing < 4 {
        return vec2(TAKES_SOME, 0.0);
    }
    let crop = casters[index].crop;
    let x0 = max(left, crop.x);
    let x1 = min(right, crop.z);
    let y0 = max(top, crop.y);
    let y1 = min(bottom, crop.w);
    if x0 > x1 || y0 > y1 {
        return vec2(TAKES_NOTHING, 0.0);
    }
    var hides = abs(off_plane) > 1.0
        && left >= crop.x + 1.0
        && right <= crop.z - 1.0
        && top >= crop.y + 1.0
        && bottom <= crop.w - 1.0;
    if summed {
        let area = vec4(floor(x0) - 1.0, floor(y0) - 1.0, ceil(x1) + 1.0, ceil(y1) + 1.0);
        let held = caster_holds(index, true, area);
        if held.x == 0u {
            return vec2(TAKES_NOTHING, 0.0);
        }
        hides = hides && held.x == held.y;
    }
    if hides {
        return vec2(TAKES_ALL, 1.0 - casters[index].origin.w);
    }
    return vec2(TAKES_SOME, 0.0);
}

// Half of how far a ray's share of a light goes along an axis, laid on a plane it leans to.
fn half_along(axis: vec4<f32>, way: vec3<f32>, toward: f32, spread: f32) -> f32 {
    let lean = dot(way, axis.xyz) / toward;
    return max(spread * axis.w * sqrt(1.0 + lean * lean), 0.5);
}

// `Caster::lets_some_through`, of a caster read once for all its rays: a read of a buffer is checked.
fn lets_some_through(c: Caster, summed: bool, index: u32, start: vec3<f32>, ray: vec4<f32>, grows: f32) -> f32 {
    let way = ray.xyz;
    let toward = dot(way, c.normal.xyz);
    if abs(toward) < 1e-9 {
        return 1.0;
    }
    let to_it = c.origin.xyz - start;
    let along = dot(to_it, c.normal.xyz) / toward;
    if along < 1.0 || along > ray.w - 1.0 {
        return 1.0;
    }
    let hit = way * along - to_it;
    let u_at = dot(hit, c.to_u.xyz);
    let v_at = dot(hit, c.to_v.xyz);
    let half_u = half_along(c.across, way, toward, grows * along);
    let half_v = half_along(c.down, way, toward, grows * along);
    let left = max(u_at - half_u, c.crop.x);
    let right = min(u_at + half_u, c.crop.z);
    let top = max(v_at - half_v, c.crop.y);
    let bottom = min(v_at + half_v, c.crop.w);
    if left >= right || top >= bottom {
        return 1.0;
    }
    var covered: f32;
    if !summed {
        covered = (right - left) * (bottom - top) / (4.0 * half_u * half_v);
    } else {
        // On whole pixels of a picture, those of all of it as well as those left within the crop.
        let width = max(floor(u_at + half_u + 0.5) - floor(u_at - half_u + 0.5), 1.0);
        let height = max(floor(v_at + half_v + 0.5) - floor(v_at - half_v + 0.5), 1.0);
        let area = vec4(floor(left + 0.5), floor(top + 0.5), floor(right + 0.5), floor(bottom + 0.5));
        covered = f32(caster_holds(index, true, area).x) / 255.0 / (width * height);
    }
    return 1.0 - min(covered, 1.0) * c.origin.w;
}

// `square_to`: the two ways square to `way`, each a unit long.
fn side_of(way: vec3<f32>) -> mat2x3<f32> {
    let x = -way.x;
    let y = -way.y;
    let z = -way.z;
    if z < -0.999999 {
        return mat2x3(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0));
    }
    let by = -1.0 / (1.0 + z);
    let both = x * y * by;
    return mat2x3(vec3(1.0 + x * x * by, both, -x), vec3(both, 1.0 + y * y * by, -y));
}

// A ray to a light from what lies toward it: a point's way ends at it, a directional's goes on for ever.
fn ray_to(point: bool, toward: vec3<f32>, off: vec3<f32>) -> vec4<f32> {
    let to = toward + off;
    if point {
        let reach = sqrt(dot(to, to));
        return vec4(to / max(reach, 1e-12), reach);
    }
    return vec4(unit(to), FAR);
}

// What goes to a light with a size, for `gets_through_across`: where the rays around it go from, how
// far they spread, and how each is made.
struct Across {
    at: vec3<f32>,
    side: vec3<f32>,
    other: vec3<f32>,
    toward: vec3<f32>,
    radius: f32,
    grows: f32,
    point: bool,
};

fn nth_ray(a: Across, ray: u32) -> vec4<f32> {
    let on = scene.spiral[ray];
    return ray_to(a.point, a.toward, a.side * (on.x * a.radius) + a.other * (on.y * a.radius));
}

// The mean of what one caster lets through of each ray, which is all there is to know where only one
// is in the way.
fn mean_through(a: Across, index: u32, summed: bool) -> f32 {
    let caster = casters[index];
    var sum = 0.0;
    for (var ray = 0u; ray < RAYS; ray++) {
        sum += lets_some_through(caster, summed, index, a.at, nth_ray(a, ray), a.grows);
    }
    return sum / f32(RAYS);
}

// The mean of what gets past several casters along each ray. The room for this many numbers costs
// enough at each pixel that it is made only where it is needed.
fn mean_through_all(a: Across, around: array<vec4<f32>, 4>, clip_id: u32) -> f32 {
    var through: array<f32, 32>;
    for (var ray = 0u; ray < RAYS; ray++) {
        through[ray] = 1.0;
    }
    for (var index = 0u; index < scene.counts.y; index++) {
        if casters[index].what.x == clip_id {
            continue;
        }
        let summed = is_summed(index);
        if takes(index, summed, a.at, around).x != TAKES_SOME {
            continue;
        }
        let caster = casters[index];
        for (var ray = 0u; ray < RAYS; ray++) {
            through[ray] *= lets_some_through(caster, summed, index, a.at, nth_ray(a, ray), a.grows);
        }
    }
    var sum = 0.0;
    for (var ray = 0u; ray < RAYS; ray++) {
        sum += through[ray];
    }
    return sum / f32(RAYS);
}

// `Scene::gets_through_across`.
fn gets_through_across(
    at: vec3<f32>,
    n: vec3<f32>,
    way: vec3<f32>,
    radius: f32,
    spread: f32,
    shadow: f32,
    point: bool,
    toward: vec3<f32>,
    clip_id: u32,
    self_bias: f32,
) -> f32 {
    if shadow <= 0.0 {
        return 1.0;
    }
    let sides = side_of(way);
    let out = radius * (1.0 + scene.near.y / 2.0);
    let around = array<vec4<f32>, 4>(
        ray_to(point, toward, sides[0] * -out + sides[1] * -out),
        ray_to(point, toward, sides[0] * out + sides[1] * -out),
        ray_to(point, toward, sides[0] * out + sides[1] * out),
        ray_to(point, toward, sides[0] * -out + sides[1] * out),
    );
    var all_alike = 1.0;
    var some = 0u;
    var one = 0u;
    var one_summed = false;
    for (var index = 0u; index < scene.counts.y; index++) {
        if casters[index].what.x == clip_id {
            continue;
        }
        let summed = is_summed(index);
        let what = takes(index, summed, at, around);
        if what.x == TAKES_ALL {
            all_alike *= what.y;
            if all_alike <= 0.0 {
                return 1.0 - shadow;
            }
        } else if what.x == TAKES_SOME {
            some += 1u;
            one = index;
            one_summed = summed;
        }
    }
    var through = 1.0;
    if scene.tlas.y > 0u {
        let a = Across(at, sides[0], sides[1], toward, radius, spread * scene.near.y / 2.0, point);
        var per_ray: array<f32, 32>;
        for (var ray = 0u; ray < RAYS; ray++) {
            per_ray[ray] = 1.0;
        }
        var active_mask = 0xffffffffu;
        if some > 0u {
            for (var index = 0u; index < scene.counts.y; index++) {
                if casters[index].what.x == clip_id {
                    continue;
                }
                let summed = is_summed(index);
                if takes(index, summed, a.at, around).x != TAKES_SOME {
                    continue;
                }
                let caster = casters[index];
                for (var ray = 0u; ray < RAYS; ray++) {
                    let bit = 1u << ray;
                    if (active_mask & bit) == 0u {
                        continue;
                    }
                    let next = per_ray[ray] * lets_some_through(caster, summed, index, a.at, nth_ray(a, ray), a.grows);
                    per_ray[ray] = next;
                    if next <= 0.0 {
                        active_mask &= ~bit;
                    }
                }
                if active_mask == 0u {
                    break;
                }
            }
        }
        if active_mask != 0u {
            // 2-level SAH TLAS with conservative 4-plane light beam frustum culling: skips whole
            // subtrees of meshes outside the circumscribed square cone of the light in O(log M),
            // and breaks immediately once `active_mask == 0u` (full umbra saturation).
            var n0 = cross(around[0].xyz, around[1].xyz);
            if dot(way, n0) < 0.0 { n0 = -n0; }
            var n1 = cross(around[1].xyz, around[2].xyz);
            if dot(way, n1) < 0.0 { n1 = -n1; }
            var n2 = cross(around[2].xyz, around[3].xyz);
            if dot(way, n2) < 0.0 { n2 = -n2; }
            var n3 = cross(around[3].xyz, around[0].xyz);
            if dot(way, n3) < 0.0 { n3 = -n3; }
            let beam_ok = dot(way, n0) > 1e-5
                && dot(way, n1) > 1e-5
                && dot(way, n2) > 1e-5
                && dot(way, n3) > 1e-5;
            let max_reach = max(max(around[0].w, around[1].w), max(around[2].w, around[3].w));
            let max_reach2 = max_reach * max_reach;
            let tlas_start = scene.tlas.x;
            let tlas_count = scene.tlas.y;
            var node = 0u;
            while node < tlas_count {
                let nb = tlas_start + node * 4u;
                if beam_ok || point {
                    let bi = tables[nb];
                    let least = vec3(floats[bi], floats[bi + 1u], floats[bi + 2u]);
                    let most = vec3(floats[bi + 3u], floats[bi + 4u], floats[bi + 5u]);
                    if beam_ok {
                        let far_w = select(least, most, way >= vec3(0.0)) - a.at;
                        if dot(far_w, way) < -1e-4 {
                            node = tables[nb + 3u];
                            continue;
                        }
                        let far0 = select(least, most, n0 >= vec3(0.0)) - a.at;
                        if dot(far0, n0) < -1e-4 {
                            node = tables[nb + 3u];
                            continue;
                        }
                        let far1 = select(least, most, n1 >= vec3(0.0)) - a.at;
                        if dot(far1, n1) < -1e-4 {
                            node = tables[nb + 3u];
                            continue;
                        }
                        let far2 = select(least, most, n2 >= vec3(0.0)) - a.at;
                        if dot(far2, n2) < -1e-4 {
                            node = tables[nb + 3u];
                            continue;
                        }
                        let far3 = select(least, most, n3 >= vec3(0.0)) - a.at;
                        if dot(far3, n3) < -1e-4 {
                            node = tables[nb + 3u];
                            continue;
                        }
                    }
                    if point {
                        let near_p = clamp(a.at, least, most) - a.at;
                        if dot(near_p, near_p) > max_reach2 {
                            node = tables[nb + 3u];
                            continue;
                        }
                    }
                }
                if tables[nb + 2u] != 0u {
                    let m = tables[nb + 1u];
                    let base = scene.counts.w + m * 4u;
                    let is_self = tables[base] == clip_id;
                    let at_self = a.at + n * self_bias;
                    let keep_m = 1.0 - floats[tables[base + 3u]];
                    for (var ray = 0u; ray < RAYS; ray++) {
                        let bit = 1u << ray;
                        if (active_mask & bit) == 0u {
                            continue;
                        }
                        let r = nth_ray(a, ray);
                        var hit = false;
                        if is_self {
                            let rn = dot(r.xyz, n);
                            if rn > 0.05 {
                                let r_reach = select(max(r.w - rn * self_bias, 0.0), FAR, r.w >= FAR * 0.5);
                                hit = r_reach > 1e-4 && mesh_ray_hit(m, at_self, r.xyz, r_reach);
                            }
                        } else {
                            hit = mesh_ray_hit(m, a.at, r.xyz, r.w);
                        }
                        if hit {
                            let next = per_ray[ray] * keep_m;
                            per_ray[ray] = next;
                            if next <= 0.0 {
                                active_mask &= ~bit;
                                if active_mask == 0u {
                                    break;
                                }
                            }
                        }
                    }
                    if active_mask == 0u {
                        break;
                    }
                }
                node += 1u;
            }
        }
        if active_mask == 0u {
            through = 0.0;
        } else {
            var sum_r = 0.0;
            for (var ray = 0u; ray < RAYS; ray++) {
                sum_r += per_ray[ray];
            }
            through = sum_r / f32(RAYS);
        }
    } else if some > 0u {
        let a = Across(at, sides[0], sides[1], toward, radius, spread * scene.near.y / 2.0, point);
        if some == 1u {
            through = mean_through(a, one, one_summed);
        } else {
            through = mean_through_all(a, around, clip_id);
        }
    }
    return 1.0 - shadow * (1.0 - all_alike * through);
}

// `Irradiance::toward`.
fn table_at(start: u32, column: i32, row: i32) -> vec3<f32> {
    let c = ((column % ACROSS) + ACROSS) % ACROSS;
    let r = min(max(row, 0), DOWN - 1);
    let at = start + u32(r * ACROSS + c) * 4u;
    return vec3(floats[at], floats[at + 1u], floats[at + 2u]);
}

fn table_toward(start: u32, normal: vec3<f32>) -> vec3<f32> {
    // Straight up or down, a kernel's arc tangent of nothing may be anything.
    var around = 0.5;
    if normal.x != 0.0 || normal.z != 0.0 {
        around = atan2(normal.x, normal.z) / TAU + 0.5;
    }
    let from_up = acos(clamp(-normal.y, -1.0, 1.0)) / PI;
    let x = around * f32(ACROSS) - 0.5;
    let y = from_up * f32(DOWN) - 0.5;
    let left = floor(x);
    let up = floor(y);
    let right_part = x - left;
    let lower_part = y - up;
    let column = i32(left);
    let row = i32(up);
    let top = mix(table_at(start, column, row), table_at(start, column + 1, row), right_part);
    let bottom = mix(table_at(start, column, row + 1), table_at(start, column + 1, row + 1), right_part);
    return mix(top, bottom, lower_part);
}

// Order-2 real Spherical Harmonics irradiance `E(n)` for unit world normal `normal = (x, y, z)`.
// Exact unnormalized 9-term polynomial basis matching `three_d.rs::eval_sh_order2`:
// `B(n) = [1.0, ny, nz, nx, nx*ny, ny*nz, 3*nz*nz - 1.0, nx*nz, nx*nx - ny*ny]`.
fn sh_eval(off: u32, normal: vec3<f32>) -> vec3<f32> {
    let x = normal.x;
    let y = normal.y;
    let z = normal.z;
    let b0 = 1.0;
    let b1 = y;
    let b2 = z;
    let b3 = x;
    let b4 = x * y;
    let b5 = y * z;
    let b6 = 3.0 * z * z - 1.0;
    let b7 = x * z;
    let b8 = x * x - y * y;
    let r = floats[off] * b0
        + floats[off + 1u] * b1
        + floats[off + 2u] * b2
        + floats[off + 3u] * b3
        + floats[off + 4u] * b4
        + floats[off + 5u] * b5
        + floats[off + 6u] * b6
        + floats[off + 7u] * b7
        + floats[off + 8u] * b8;
    let g_off = off + 9u;
    let g = floats[g_off] * b0
        + floats[g_off + 1u] * b1
        + floats[g_off + 2u] * b2
        + floats[g_off + 3u] * b3
        + floats[g_off + 4u] * b4
        + floats[g_off + 5u] * b5
        + floats[g_off + 6u] * b6
        + floats[g_off + 7u] * b7
        + floats[g_off + 8u] * b8;
    let b_off = off + 18u;
    let b = floats[b_off] * b0
        + floats[b_off + 1u] * b1
        + floats[b_off + 2u] * b2
        + floats[b_off + 3u] * b3
        + floats[b_off + 4u] * b4
        + floats[b_off + 5u] * b5
        + floats[b_off + 6u] * b6
        + floats[b_off + 7u] * b7
        + floats[b_off + 8u] * b8;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

// Per-clip PBR material `[roughness, metallic, emissive, 0.0]`, defaulting to legacy matte.
fn clip_material(clip_id: u32) -> vec4<f32> {
    if clip_id < scene.tlas.w {
        let base = scene.tlas.z + clip_id * 4u;
        return vec4(
            floats[base],
            floats[base + 1u],
            floats[base + 2u],
            floats[base + 3u],
        );
    }
    return vec4(1.0, 0.0, 0.0, 0.0);
}

fn is_legacy_material(mat: vec4<f32>) -> bool {
    return mat.x >= 0.9999 && mat.y <= 0.0001 && mat.z <= 0.0001 && mat.w < 1.5;
}

// C¹-continuous cel-shading quantizer matching `gauge-compose/src/draw/three_d.rs::cel_quantize`.
fn cel_quantize(x: f32, bands: f32) -> f32 {
    let steps = max(bands - 1.0, 1.0);
    let s = clamp(x, 0.0, 1.0) * steps;
    let band = floor(s);
    let frac = s - band;
    let u = clamp((frac - 0.42) / 0.16, 0.0, 1.0);
    let sm = u * u * (3.0 - 2.0 * u);
    return clamp((band + sm) / steps, 0.0, 1.0);
}

// Analytical Karis/Lazarov directional-albedo split-sum approximation `(scale, bias)` for GGX.
fn env_brdf_approx(roughness: f32, n_dot_v: f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * n_dot_v)) * r.x + r.y;
    return clamp(vec2<f32>(-1.04, 1.04) * a004 + r.zw, vec2<f32>(0.0), vec2<f32>(1.0));
}

// Energy-conserving Cook-Torrance GGX PBR + Turquin (2019) multi-scattering compensation + HDR
// emissive, matching `gauge-compose/src/draw/three_d.rs::Scene::shade`. Unified with legacy
// Lambertian shading (`roughness == 1, metallic == 0, emissive == 0`) inside a single light loop
// with ONE `gets_through` / `gets_through_across` call site to minimize shader compilation time
// and register pressure across Vulkan, Metal, DX12, and software lavapipe/OpenCL drivers.
fn shade(albedo: vec3<f32>, at: vec3<f32>, normal: vec3<f32>, outside: bool, clip_id: u32) -> vec3<f32> {
    return shade_with(albedo, at, normal, outside, clip_id, clip_material(clip_id), vec3<f32>(0.0), false, 1.0);
}

fn shade_with(
    albedo: vec3<f32>,
    at: vec3<f32>,
    normal: vec3<f32>,
    outside: bool,
    clip_id: u32,
    mat: vec4<f32>,
    emissive_in: vec3<f32>,
    explicit_pbr: bool,
    occ_in: f32,
) -> vec3<f32> {
    let occ = select(1.0, clamp(occ_in, 0.0, 1.0), occ_in >= 0.0 || occ_in < 0.0);
    let emissive_rgb = max(emissive_in, vec3<f32>(0.0));
    let has_emissive_rgb = emissive_rgb.x > 0.0001 || emissive_rgb.y > 0.0001 || emissive_rgb.z > 0.0001;
    let legacy = !explicit_pbr && is_legacy_material(mat) && !has_emissive_rgb && occ >= 0.9999;
    let emissive = select(max(mat.z, 0.0), 0.0, legacy);
    if scene.counts.x == 0u {
        return albedo * (1.0 + emissive) + emissive_rgb;
    }
    let v = unit(-at);
    let seen = outside || dot(-at, normal) >= 0.0;
    let n = select(-normal, normal, seen);

    var roughness = 1.0;
    var alpha = 1.0;
    var n_dot_v = 1.0;
    var f0 = vec3<f32>(0.04);
    var diffuse_albedo = albedo;
    var f_ms = vec3<f32>(1.0);
    var r_spec_ibl = vec3<f32>(0.0);
    var k_d_ibl = albedo;
    var refl = n;
    if !legacy {
        roughness = clamp(mat.x, 0.045, 1.0);
        let metallic = clamp(mat.y, 0.0, 1.0);
        n_dot_v = max(dot(n, v), 1e-4);
        alpha = roughness * roughness;
        f0 = clamp(mix(vec3<f32>(0.04), albedo, metallic), vec3<f32>(0.0), vec3<f32>(1.0));
        diffuse_albedo = albedo * (1.0 - metallic);
        let ab = env_brdf_approx(roughness, n_dot_v);
        let e_ss = clamp(ab.x + ab.y, 0.05, 1.0);
        // Turquin (2019) multi-scattering compensation restoring white-furnace energy conservation.
        f_ms = vec3<f32>(1.0) + f0 * ((1.0 - e_ss) / e_ss);
        r_spec_ibl = (f0 * ab.x + vec3<f32>(ab.y)) * f_ms;
        k_d_ibl = diffuse_albedo * clamp(vec3<f32>(1.0) - r_spec_ibl, vec3<f32>(0.0), vec3<f32>(1.0));
        let refl_dir = 2.0 * dot(v, n) * n - v;
        refl = unit(mix(refl_dir, n, alpha));
    }

    var sum = vec3<f32>(0.0);
    for (var index = 0u; index < scene.counts.x; index++) {
        let kind = scene.lights[index].what.x;
        let color = scene.lights[index].color.xyz;
        if kind == AMBIENT {
            sum += select(k_d_ibl + r_spec_ibl, albedo, legacy) * color * occ;
        } else if kind == POINT || kind == DIRECTIONAL || kind == SPOT {
            let is_point = kind == POINT || kind == SPOT;
            let place = scene.lights[index].place.xyz;
            let shadow = scene.lights[index].place.w;
            let wide = scene.lights[index].color.w;
            let to = select(place, place - at, is_point);
            let way = select(place, unit(to), is_point);
            var cone = 1.0;
            if kind == SPOT && scene.lights[index].what.z != 0u {
                let s_off = scene.lights[index].what.y;
                let aim = vec3<f32>(floats[s_off], floats[s_off + 1u], floats[s_off + 2u]);
                let cos_in = floats[s_off + 3u];
                let cos_out = floats[s_off + 4u];
                let ct = -dot(way, aim);
                if ct <= cos_out {
                    continue;
                }
                let u = clamp((ct - cos_out) / max(cos_in - cos_out, 1e-5), 0.0, 1.0);
                cone = u * u * (3.0 - 2.0 * u);
            }
            let lit_color = color * cone;
            let cosine = dot(way, select(n, normal, legacy));
            let facing = select(
                max(cosine, 0.0),
                select(abs(cosine), max(cosine, 0.0), outside),
                legacy
            );
            if facing <= 0.0 {
                continue;
            }
            let reach = select(FAR, sqrt(dot(to, to)), is_point);
            let shadow_n = select(n, select(-normal, normal, cosine >= 0.0), legacy);
            let self_bias = (0.003 + 0.006 * (1.0 - clamp(facing, 0.0, 1.0))) * scene.right.w;
            var through: f32;
            if wide > 0.0 {
                let spread = select(wide, wide / max(reach, 1e-12), is_point);
                through = gets_through_across(at, shadow_n, way, wide, spread, shadow, is_point, to, clip_id, self_bias);
            } else {
                through = gets_through(at, shadow_n, way, reach, shadow, clip_id, self_bias);
            }
            if legacy {
                sum += albedo * lit_color * facing * through;
            } else {
                let alpha_eff = select(
                    alpha,
                    min(1.0, alpha + select(wide * 0.5, wide / (2.0 * max(reach, 1e-3)), is_point)),
                    wide > 0.0
                );
                let n_dot_l = max(facing, 1e-4);
                let h = unit(v + way);
                let n_dot_h = max(dot(n, h), 0.0);
                let v_dot_h = max(dot(v, h), 0.0);
                let a2 = alpha_eff * alpha_eff;
                let norm_area = (alpha / alpha_eff) * (alpha / alpha_eff);
                // π-scaled GGX NDF (matching Gauge's π-normalized light irradiance units).
                let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
                let d_pi = a2 / max(denom * denom, 1e-7);
                // Smith height-correlated masking-shadowing visibility term V = G2 / (4 * n_dot_v * n_dot_l).
                let ggx_v = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
                let ggx_l = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
                let vis = 0.5 / max(ggx_v + ggx_l, 1e-5);
                let om = 1.0 - v_dot_h;
                let om2 = om * om;
                let fresnel = f0 + (vec3<f32>(1.0) - f0) * (om2 * om2 * om);
                let spec = (d_pi * vis * norm_area) * fresnel * f_ms;
                let diff = diffuse_albedo * max(vec3<f32>(1.0) - fresnel, vec3<f32>(0.0));
                let raw_scale = n_dot_l * through;
                let scale = select(raw_scale, cel_quantize(raw_scale, mat.w), mat.w >= 1.5);
                sum += (diff + spec) * lit_color * scale;
            }
        } else if kind == SH {
            if scene.lights[index].what.z != 0u {
                let sh_off = scene.lights[index].what.y;
                let diff_sh = sh_eval(sh_off, n) * color;
                if legacy {
                    sum += albedo * diff_sh * occ;
                } else {
                    let spec_sh = sh_eval(sh_off, refl) * color;
                    sum += (k_d_ibl * diff_sh + r_spec_ibl * spec_sh) * occ;
                }
            }
        } else if scene.lights[index].what.z != 0u {
            let table_idx = scene.lights[index].what.y;
            let diff_env = table_toward(table_idx, n) * color;
            if legacy {
                sum += albedo * diff_env * occ;
            } else {
                let rad_idx = scene.lights[index].what.w;
                let spec_sharp = table_toward(rad_idx, refl);
                let spec_diff = table_toward(table_idx, refl);
                let spec_env = mix(spec_sharp, spec_diff, alpha) * color;
                sum += (k_d_ibl * diff_env + r_spec_ibl * spec_env) * occ;
            }
        }
    }
    return sum + albedo * emissive + emissive_rgb;
}

fn put(id: vec2<u32>, color: vec4<f32>, depth: f32) {
    let p = vec2<i32>(id);
    textureStore(dst, p, color);
    if u.what.y != 0u {
        textureStore(depth_out, p + vec2(i32(u.depth_at.x), i32(u.what.z)), vec4(depth, 0.0, 0.0, 0.0));
    }
}

// A clip with no depth (`three_d::projected`).
@compute @workgroup_size(16, 16)
fn flat(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.size.x || id.y >= u.size.y {
        return;
    }
    let met = meets(u.origin.xyz, vec2<f32>(id.xy) + 0.5);
    if !met.ok {
        put(id.xy, vec4(0.0), NO_DEPTH);
        return;
    }
    let at = at_plane(u.origin.xyz, met.hit);
    if at.x < u.crop.x || at.y < u.crop.y || at.x > u.crop.z || at.y > u.crop.w {
        put(id.xy, vec4(0.0), met.ahead);
        return;
    }
    var color = sample(at.x * u.origin.w, at.y * u.origin.w);
    if color.a <= 0.0 {
        put(id.xy, vec4(0.0), met.ahead);
        return;
    }
    let straight = color.rgb / color.a;
    let shaded = shade(straight, met.hit, u.normal.xyz, false, u.what.x);
    color = vec4(shaded * color.a, color.a);
    put(id.xy, color, met.ahead);
}

// `Held::over` on this clip's own picture.
fn own_holds(area: vec4<f32>) -> u32 {
    let w = u.size.z;
    let h = u.size.w;
    let x0 = min(u32(max(area.x, 0.0)), w);
    let x1 = min(u32(max(area.z, 0.0)), w);
    let y0 = min(u32(max(area.y, 0.0)), h);
    let y1 = min(u32(max(area.w, 0.0)), h);
    if u.what.w == 0u {
        return (x1 - min(x0, x1)) * (y1 - min(y0, y1)) * 255u;
    }
    let stride = w + 1u;
    return own_table[y1 * stride + x1]
        + own_table[y0 * stride + x0]
        - own_table[y1 * stride + x0]
        - own_table[y0 * stride + x1];
}

// `Solid::side_facing`, with nothing to say as all zeros.
fn side_facing(at: vec2<f32>) -> vec3<f32> {
    let x = at.x * u.origin.w;
    let y = at.y * u.origin.w;
    let across = sample(x + SIDE_REACH, y).a - sample(x - SIDE_REACH, y).a;
    let down = sample(x, y + SIDE_REACH).a - sample(x, y - SIDE_REACH).a;
    if across == 0.0 && down == 0.0 {
        return vec3(0.0);
    }
    return unit(u.across.xyz * -across + u.down.xyz * -down);
}

// `bevel::distance_at`.
fn distance_at(x: f32, y: f32) -> f32 {
    let size = vec2<i32>(textureDimensions(distance));
    let f = clamp(vec2(x, y) - 0.5, vec2(0.0), vec2<f32>(size - 1));
    let p0 = vec2<i32>(floor(f));
    let p1 = min(p0 + 1, size - 1);
    let t = f - vec2<f32>(p0);
    let a = textureLoad(distance, p0, 0).r;
    let b = textureLoad(distance, vec2(p1.x, p0.y), 0).r;
    let c = textureLoad(distance, vec2(p0.x, p1.y), 0).r;
    let d = textureLoad(distance, p1, 0).r;
    let top = a + (b - a) * t.x;
    let bottom = c + (d - c) * t.x;
    return top + (bottom - top) * t.y;
}

// `Solid::bevel_facing`.
fn bevel_facing(at: vec2<f32>, from_front: bool) -> vec3<f32> {
    let x = at.x * u.origin.w;
    let y = at.y * u.origin.w;
    let across = distance_at(x + SIDE_REACH, y) - distance_at(x - SIDE_REACH, y);
    let down = distance_at(x, y + SIDE_REACH) - distance_at(x, y - SIDE_REACH);
    let out = unit(u.across.xyz * (-across / u.bevel.w) + u.down.xyz * (-down * u.bevel.w));
    let face = select(u.normal.xyz, -u.normal.xyz, from_front);
    if u.bevel.z == 0.0 {
        return unit(out + face);
    }
    let toward_side = 1.0 - clamp(distance_at(x, y) / u.bevel.x, 0.0, 1.0);
    let toward_face = sqrt(max(1.0 - toward_side * toward_side, 0.0));
    return unit(out * toward_side + face * toward_face);
}

// `inset_at`.
fn bevel_inset(in_depth: f32) -> f32 {
    let width = u.bevel.x;
    if u.bevel.z == 0.0 {
        return max(max(width - in_depth, width - (u.bevel.y - in_depth)), 0.0);
    }
    let from_face = min(in_depth, u.bevel.y - in_depth);
    if from_face >= width {
        return 0.0;
    }
    let toward_face = (width - from_face) / width;
    return width * (1.0 - sqrt(max(1.0 - toward_face * toward_face, 0.0)));
}

// A clip with a depth (`Solid::draw_row`).
@compute @workgroup_size(16, 16)
fn solid(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.size.x || id.y >= u.size.y {
        return;
    }
    let place = vec2<f32>(id.xy) + 0.5;
    let front = meets(u.origin.xyz, place);
    let back = meets(u.back.xyz, place);
    if !front.ok && !back.ok {
        put(id.xy, vec4(0.0), NO_DEPTH);
        return;
    }
    // Behind the camera or edge on, what is left of it is the plane that can be seen.
    var near = front;
    var far = back;
    var near_origin = u.origin.xyz;
    var far_origin = u.back.xyz;
    var near_front = true;
    if !back.ok {
        far = front;
        far_origin = u.origin.xyz;
    } else if !front.ok || front.ahead > back.ahead {
        near = back;
        near_origin = u.back.xyz;
        near_front = false;
        if front.ok {
            far = front;
            far_origin = u.origin.xyz;
        } else {
            far = back;
            far_origin = u.back.xyz;
        }
    }
    let start = at_plane(near_origin, near.hit);
    let to = at_plane(far_origin, far.hit);
    let left = max(min(start.x, to.x), u.crop.x);
    let right = min(max(start.x, to.x), u.crop.z);
    let top = max(min(start.y, to.y), u.crop.y);
    let bottom = min(max(start.y, to.y), u.crop.w);
    if left - 1.0 > right || top - 1.0 > bottom {
        put(id.xy, vec4(0.0), near.ahead);
        return;
    }
    let by = u.origin.w;
    let area = vec4(
        floor((left - 1.0) * by),
        floor((top - 1.0) * by),
        ceil((right + 1.0) * by) + 1.0,
        ceil((bottom + 1.0) * by) + 1.0,
    );
    if own_holds(area) == 0u {
        put(id.xy, vec4(0.0), near.ahead);
        return;
    }
    // A bevel changes as the ray goes in, however little it goes across. How many steps that takes comes
    // worked out in 64 bits, since a solid's depth in pixels is often all but a whole number.
    let beveled = u.bevel.x > 0.0;
    let across = max(abs(to.x - start.x), abs(to.y - start.y)) * by;
    let steps = clamp(max(u32(ceil(across * 2.0)), u32(u.across.w)), 1u, MOST_STEPS);
    // Out of the side it comes in by.
    let flat_way = select(u.normal.xyz, -u.normal.xyz, near_front);
    var sum = vec3(0.0);
    var covered = 0.0;
    var first = -1.0;
    for (var step = 0u; step <= steps; step++) {
        let along = f32(step) / f32(steps);
        let at = start + (to - start) * along;
        if at.x < u.crop.x || at.y < u.crop.y || at.x > u.crop.z || at.y > u.crop.w {
            continue;
        }
        let color = sample(at.x * by, at.y * by);
        // What a bevel leaves of it this far in, and whether the ray is on the bevel.
        var reached = color.a;
        var on_bevel = false;
        var from_front = false;
        if beveled {
            let in_depth = select(1.0 - along, along, near_front) * u.bevel.y;
            let inset = bevel_inset(in_depth);
            let inside = distance_at(at.x * by, at.y * by);
            reached = min(reached, clamp(inside - inset + 0.5, 0.0, 1.0));
            on_bevel = inset > 0.0 && inside - inset < 1.5;
            from_front = in_depth < u.bevel.y / 2.0;
        }
        if reached <= covered {
            continue;
        }
        let more = reached - covered;
        let hit = near.hit + (far.hit - near.hit) * along;
        var facing = flat_way;
        if on_bevel {
            facing = bevel_facing(at, from_front);
        } else if step != 0u {
            let side = side_facing(at);
            if any(side != vec3(0.0)) {
                facing = side;
            }
        }
        let straight = color.rgb / color.a;
        sum += shade(straight, hit, facing, true, u.what.x) * more;
        covered = reached;
        if first < 0.0 && covered >= 0.5 {
            first = near.ahead + (far.ahead - near.ahead) * along;
        }
        if covered >= 0.995 {
            break;
        }
    }
    if covered <= 0.0 {
        put(id.xy, vec4(0.0), near.ahead);
        return;
    }
    put(id.xy, vec4(sum, covered), select(near.ahead, first, first >= 0.0));
}

// Deferred G-buffer lighting, soft/hard shadows (planes + mesh BVHs), and environment IBL for 3D
// meshes. `src` holds tight-cropped premultiplied linear albedo (RGBA32F); `distance` holds
// tight-cropped `(nx, ny, nz, tag)` in RGBA32F (`tag >= NO_DEPTH * 0.5` for background, `tag > 0`
// for lit pixel at depth `tag`, `tag < 0` for unlit/own-color pixel at depth `-tag`), anchored at
// canvas origin `(u.crop.x, u.crop.y)` with crop extent `(u.size.z, u.size.w)`.
// When `u.what.x == 0xffffffffu`, multiple opaque meshes are batched into a single Z-buffered
// G-buffer where `src.a` packs `(clip_id << 3) | hits` (`hits` in `1..=4`, `alpha = hits * 0.25`).
@compute @workgroup_size(16, 16)
fn gbuffer(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.size.x || id.y >= u.size.y {
        return;
    }
    let lx = i32(id.x) - i32(u.crop.x);
    let ly = i32(id.y) - i32(u.crop.y);
    if lx < 0 || ly < 0 || lx >= i32(u.size.z) || ly >= i32(u.size.w) {
        put(id.xy, vec4(0.0), NO_DEPTH);
        return;
    }
    let lp = vec2<i32>(lx, ly);
    var color = textureLoad(src, lp, 0);
    let g = textureLoad(distance, lp, 0);
    let ahead = abs(g.w);
    var clip_id = u.what.x;
    var alpha = color.a;
    if u.what.x == 0xffffffffu {
        let packed = u32(floor(color.a + 0.5));
        if packed == 0u || ahead >= NO_DEPTH * 0.5 {
            put(id.xy, vec4(0.0), NO_DEPTH);
            return;
        }
        clip_id = packed >> 3u;
        alpha = f32(packed & 7u) * 0.25;
    } else if alpha <= 0.0 || ahead >= NO_DEPTH * 0.5 {
        put(id.xy, vec4(0.0), NO_DEPTH);
        return;
    }
    var rgb = color.rgb;
    if g.w > 0.0 && (scene.counts.x > 0u || !is_legacy_material(clip_material(clip_id))) {
        let place = vec2<f32>(id.xy) + 0.5;
        let ray = scene.right.xyz * (place.x - scene.down.w)
            + scene.down.xyz * (place.y - scene.forward.w)
            + scene.forward.xyz * scene.right.w;
        let hit = ray * (ahead / max(scene.right.w, 1e-12));
        let normal = unit(g.xyz);
        let straight = rgb / max(alpha, 1e-6);
        rgb = shade(straight, hit, normal, true, clip_id) * alpha;
    }
    put(id.xy, vec4(rgb, alpha), ahead);
}

fn unproject_subpx(sx: f32, sy: f32, iz: f32, inv_focal: f32) -> vec3<f32> {
    let ray = scene.right.xyz * (sx * 0.5 - scene.down.w)
        + scene.down.xyz * (sy * 0.5 - scene.forward.w)
        + scene.forward.xyz * scene.right.w;
    return ray * (inv_focal / max(iz, 1e-12));
}

// Perturb unit world shading normal `n` using a glTF 2.0 §3.9.3 tangent-space normal map
// (OpenGL convention: +X = +dp/du, +Y = -dp/dv since image v grows downward). Matches CPU
// `perturb_normal` in `mesh.rs` including mirrored UVs and flipped double-sided backfaces.
fn apply_normal_map(
    n: vec3<f32>,
    p0: vec3<f32>,
    p1: vec3<f32>,
    p2: vec3<f32>,
    uv0: vec2<f32>,
    uv1: vec2<f32>,
    uv2: vec2<f32>,
    map_rgb: vec3<f32>,
    scale: f32,
) -> vec3<f32> {
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let du1 = uv1.x - uv0.x;
    let dv1 = uv1.y - uv0.y;
    let du2 = uv2.x - uv0.x;
    let dv2 = uv2.y - uv0.y;
    let det = du1 * dv2 - du2 * dv1;
    if !(abs(det) > 1e-12) {
        return n;
    }
    let det_sign = select(-1.0, 1.0, det > 0.0);
    let dp_du = (e1 * dv2 - e2 * dv1) * det_sign;
    let dp_dv = (e2 * du1 - e1 * du2) * det_sign;
    let t_raw = dp_du - n * dot(n, dp_du);
    let t_len = sqrt(dot(t_raw, t_raw));
    if !(t_len > 1e-8) {
        return n;
    }
    let t = t_raw / t_len;
    let b_ref = cross(n, t);
    let b_sign = select(1.0, -1.0, dot(b_ref, -dp_dv) < 0.0);
    let b = b_ref * b_sign;
    let m = map_rgb * 2.0 - vec3<f32>(1.0);
    let mx = m.x * scale;
    let my = m.y * scale;
    let mz = m.z;
    let peak = max(abs(mx), max(abs(my), abs(mz)));
    if !(peak > 1e-8) {
        return n;
    }
    let inv_peak = 1.0 / peak;
    let perturbed = t * (mx * inv_peak) + b * (my * inv_peak) + n * (mz * inv_peak);
    let p_len = sqrt(dot(perturbed, perturbed));
    return select(n, perturbed / p_len, p_len > 1e-8);
}

// Pass 2a of the 3D mesh rasterizer: shades what `vis_raster.wgsl` found each of a pixel's 2x2
// subsamples to see, with direct lighting, hard/soft BVH shadows, environment IBL, and unlit glTF
// vertex-color / mipmapped albedo textures. No tile list is walked here: the visibility buffer
// says which triangle a subsample sees, and `locate` makes again where on it. A pixel whose
// subsamples all see one flat-albedo triangle is shaded once, multi-mesh silhouettes and textured
// pixels per subsample. Built three ways (`shade_pbr_{basic,baked,ext}` in depth.rs), so that what
// only some materials read costs only the frames that have them.
@compute @workgroup_size(16, 16)
fn shade_pbr(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = vec3<u32>(gid.x, gid.y + u.depth_at.w, gid.z);
    if id.x >= u.size.x || id.y >= u.size.y {
        return;
    }
    let stride = u.size.w;
    let has_albedo = stride == 40u || stride == 52u;
    let albedo_off = select(24u, 36u, stride == 52u);
    let sx_base = f32(id.x * 2u) + 0.5;
    let sy_base = f32(id.y * 2u) + 0.5;
    let sub_x = array<f32, 4>(sx_base, sx_base + 1.0, sx_base, sx_base + 1.0);
    let sub_y = array<f32, 4>(sy_base, sy_base, sy_base + 1.0, sy_base + 1.0);

    var best_tri = array<u32, 4>(VIS_EMPTY, VIS_EMPTY, VIS_EMPTY, VIS_EMPTY);
    var best_z = array<f32, 4>(NO_DEPTH, NO_DEPTH, NO_DEPTH, NO_DEPTH);
    var best_b0 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var best_b1 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    let seen_at = (gid.y * u.size.x + id.x) * 4u;
    for (var s = 0u; s < 4u; s++) {
        let ti = raster_vis[seen_at + s];
        if ti != VIS_EMPTY {
            let hit = locate(raster_tri(ti * stride), sub_x[s], sub_y[s]);
            best_tri[s] = ti;
            best_z[s] = hit.ahead;
            best_b0[s] = hit.b0;
            best_b1[s] = hit.b1;
        }
    }

    var hits = 0u;
    var first_s = 0u;
    var first_tri = 0xffffffffu;
    var same_tri = true;
    var min_z = NO_DEPTH;
    for (var s = 0u; s < 4u; s++) {
        let ti = best_tri[s];
        if ti != 0xffffffffu {
            if first_tri == 0xffffffffu {
                first_tri = ti;
                first_s = s;
            } else if ti != first_tri {
                same_tri = false;
            }
            hits += 1u;
            min_z = min(min_z, best_z[s]);
        }
    }
    if hits == 0u {
        put(id.xy, vec4(0.0), NO_DEPTH);
        return;
    }

    let inv_focal = 1.0 / max(scene.right.w, 1e-12);
    let first_has_albedo = (u32(raster_tris[first_tri * stride + 21u] + 0.5) & 1u) != 0u;
    let shade_once = same_tri && !(first_has_albedo && has_albedo);

    // Unified shading loop with ONE single `shade_with()` call site and dynamic iteration bound
    // (`1` when all hit subsamples share one flat-albedo triangle — >95% of lit pixels — and `4`
    // for triangle creases, multi-mesh silhouettes, and textured/vertex-colored glTF surfaces
    // whose albedo or PBR maps vary across subsamples). Supports unlit glTF surfaces (`is_unlit`)
    // and full per-part Cook-Torrance PBR textured/normal/metallicRoughness/emissive/occlusion.
    var rgb = vec3(0.0);
    var shaded = array<vec3<f32>, 4>(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0));
    let shade_iters = select(4u, 1u, shade_once);
    let weight = select(0.25, f32(hits) * 0.25, shade_once);
    for (var iter = 0u; iter < shade_iters; iter++) {
        let s = select(iter, first_s, shade_once);
        let ti = best_tri[s];
        if ti == 0xffffffffu {
            continue;
        }
        let base = ti * stride;
        let tag = u32(raster_tris[base + 21u] + 0.5);
        let clip_id = tag >> 1u;
        let tri_has_albedo = (tag & 1u) != 0u;
        let owns_packed = u32(raster_tris[base + 23u] + 0.5);
        let is_unlit = (owns_packed & 8u) != 0u;
        let mat_slot = owns_packed >> 4u;
        var reused = false;
        if !shade_once && !(tri_has_albedo && has_albedo) {
            for (var prev = 0u; prev < s; prev++) {
                if best_tri[prev] == ti {
                    shaded[s] = shaded[prev];
                    reused = true;
                    break;
                }
            }
        }
        if reused {
            rgb += shaded[s] * weight;
            continue;
        }
        let has_slot = mat_slot > 0u && mat_slot <= u.depth_at.z;
        var has_ext_maps = false;
        var has_baked_spec = false;
        if has_slot {
            let mo_pre = u.depth_at.y + (mat_slot - 1u) * 28u;
            if EXTENDED_MAT {
                has_ext_maps = (u32(raster_tris[mo_pre + 7u] + 0.5) & 8u) != 0u;
            }
            if BAKED_SPECULAR {
                has_baked_spec = u32(raster_tris[mo_pre + 8u] + 0.5) > 0u;
            }
        }
        let b0 = best_b0[s];
        let b1 = best_b1[s];
        let b2 = 1.0 - b0 - b1;
        var col: vec3<f32>;
        // Where this subsample reads the part's picture and how that moves across the screen,
        // reused across baseColor, baked specular, and extended glTF 2.0 PBR maps.
        var has_uv = false;
        var uv0 = vec2<f32>(0.0);
        var uv1 = vec2<f32>(0.0);
        var uv2 = vec2<f32>(0.0);
        var uv = vec2<f32>(0.0);
        var tri_lod = 0.0;
        var has_duv = false;
        var duv_dx = vec2<f32>(0.0);
        var duv_dy = vec2<f32>(0.0);
        if tri_has_albedo && has_albedo {
            let ab = base + albedo_off;
            let vc0 = vec3(raster_tris[ab], raster_tris[ab + 1u], raster_tris[ab + 2u]);
            let vc1 = vec3(raster_tris[ab + 3u], raster_tris[ab + 4u], raster_tris[ab + 5u]);
            let vc2 = vec3(raster_tris[ab + 6u], raster_tris[ab + 7u], raster_tris[ab + 8u]);
            col = vc0 * b0 + vc1 * b1 + vc2 * b2;
            let tex_plus_1 = u32(raster_tris[base + 18u] + 0.5);
            if tex_plus_1 > 0u || has_ext_maps || has_baked_spec {
                uv0 = vec2(raster_tris[ab + 9u], raster_tris[ab + 10u]);
                uv1 = vec2(raster_tris[ab + 11u], raster_tris[ab + 12u]);
                uv2 = vec2(raster_tris[ab + 13u], raster_tris[ab + 14u]);
                uv = uv0 * b0 + uv1 * b1 + uv2 * b2;
                has_uv = true;
                // Per-pixel analytical perspective-correct screen-space UV Jacobian:
                // vertex coordinates are in 2x2 MSAA subpixels (1 full output pixel = 2.0 units)
                // and `s_sum = area / ahead`, so `duv/dpx = (2.0 * ahead / area) * sum_i (ds_i/dsx)(uv_i - uv)`.
                tri_lod = raster_tris[ab + 15u];
                let area_tri = raster_tris[base + 22u];
                if area_tri > 1e-12 && best_z[s] > 0.0 {
                    let ax_t = raster_tris[base];
                    let ay_t = raster_tris[base + 1u];
                    let iz0_t = raster_tris[base + 2u];
                    let bx_t = raster_tris[base + 3u];
                    let by_t = raster_tris[base + 4u];
                    let iz1_t = raster_tris[base + 5u];
                    let cx_t = raster_tris[base + 6u];
                    let cy_t = raster_tris[base + 7u];
                    let iz2_t = raster_tris[base + 8u];
                    let inv_s_px = (2.0 * best_z[s]) / area_tri;
                    let du0 = uv0 - uv;
                    let du1 = uv1 - uv;
                    let du2 = uv2 - uv;
                    duv_dx = (
                        du0 * ((by_t - cy_t) * iz0_t)
                        + du1 * ((cy_t - ay_t) * iz1_t)
                        + du2 * ((ay_t - by_t) * iz2_t)
                    ) * inv_s_px;
                    duv_dy = (
                        du0 * ((cx_t - bx_t) * iz0_t)
                        + du1 * ((ax_t - cx_t) * iz1_t)
                        + du2 * ((bx_t - ax_t) * iz2_t)
                    ) * inv_s_px;
                    has_duv = true;
                }
                if tex_plus_1 > 0u {
                    let tex_first = tex_plus_1 - 1u;
                    var lod = tri_lod;
                    if has_duv {
                        lod = raster_lod(tex_first, duv_dx, duv_dy);
                    }
                    let wrap_bits = u32(raster_tris[base + 19u] + 0.5);
                    col = col * raster_sample_tex(tex_first, uv, lod, wrap_bits);
                }
            }
        } else {
            col = vec3(
                raster_tris[base + 18u],
                raster_tris[base + 19u],
                raster_tris[base + 20u],
            );
        }
        // The part's material slot, 28 floats (`RASTER_MATERIAL_FLOATS` in depth.rs lays them
        // out): 0..8 base PBR + flags, 8..15 baked specular, 15..17 alpha factor/cutoff, 17..27
        // extended glTF 2.0 PBR maps (`normal`, `metallicRoughness`, `emissive`, `occlusion`).
        var mo = 0u;
        if has_slot {
            mo = u.depth_at.y + (mat_slot - 1u) * 28u;
        }
        var spec_plus_1 = 0u;
        if BAKED_SPECULAR && has_slot && has_uv {
            spec_plus_1 = u32(raster_tris[mo + 8u] + 0.5);
        }
        var lit = false;
        var mat = vec4<f32>(0.0);
        var emissive_rgb = vec3<f32>(0.0);
        var explicit_pbr = false;
        var single_sided = false;
        if !is_unlit {
            mat = clip_material(clip_id);
            if has_slot {
                mat = vec4(
                    raster_tris[mo],
                    raster_tris[mo + 1u],
                    raster_tris[mo + 2u],
                    raster_tris[mo + 3u],
                );
                emissive_rgb = vec3(
                    raster_tris[mo + 4u],
                    raster_tris[mo + 5u],
                    raster_tris[mo + 6u],
                );
                let mat_flags = u32(raster_tris[mo + 7u] + 0.5);
                explicit_pbr = (mat_flags & 1u) != 0u;
                single_sided = (mat_flags & 2u) != 0u;
            }
            let has_emissive_rgb = emissive_rgb.x > 0.0001 || emissive_rgb.y > 0.0001 || emissive_rgb.z > 0.0001;
            lit = scene.counts.x > 0u || explicit_pbr || !is_legacy_material(mat) || has_emissive_rgb;
        }
        if lit || spec_plus_1 > 0u {
            let n0 = vec3(raster_tris[base + 9u], raster_tris[base + 10u], raster_tris[base + 11u]);
            let n1 = vec3(raster_tris[base + 12u], raster_tris[base + 13u], raster_tris[base + 14u]);
            let n2 = vec3(raster_tris[base + 15u], raster_tris[base + 16u], raster_tris[base + 17u]);
            let n_face = unit(n0 * b0 + n1 * b1 + n2 * b2);
            let ray_s = scene.right.xyz * (sub_x[s] * 0.5 - scene.down.w)
                + scene.down.xyz * (sub_y[s] * 0.5 - scene.forward.w)
                + scene.forward.xyz * scene.right.w;
            let hit_s = ray_s * (best_z[s] * inv_focal);
            if lit {
                var n = n_face;
                if !single_sided && dot(-hit_s, n) < 0.0 {
                    n = -n;
                }
                var occ = 1.0;
                if has_ext_maps && has_uv {
                    let norm_plus_1 = u32(raster_tris[mo + 17u] + 0.5);
                    if norm_plus_1 > 0u {
                        let nf = norm_plus_1 - 1u;
                        var n_lod = tri_lod;
                        if has_duv {
                            n_lod = raster_lod(nf, duv_dx, duv_dy);
                        }
                        let n_wrap = u32(raster_tris[mo + 18u] + 0.5);
                        let n_scale = raster_tris[mo + 19u];
                        let map_rgb = raster_sample_tex_linear(nf, uv, n_lod, n_wrap).xyz;
                        let p0 = unproject_subpx(raster_tris[base], raster_tris[base + 1u], raster_tris[base + 2u], inv_focal);
                        let p1 = unproject_subpx(raster_tris[base + 3u], raster_tris[base + 4u], raster_tris[base + 5u], inv_focal);
                        let p2 = unproject_subpx(raster_tris[base + 6u], raster_tris[base + 7u], raster_tris[base + 8u], inv_focal);
                        n = apply_normal_map(n, p0, p1, p2, uv0, uv1, uv2, map_rgb, n_scale);
                    }
                    let mr_plus_1 = u32(raster_tris[mo + 20u] + 0.5);
                    if mr_plus_1 > 0u {
                        let mf = mr_plus_1 - 1u;
                        var m_lod = tri_lod;
                        if has_duv {
                            m_lod = raster_lod(mf, duv_dx, duv_dy);
                        }
                        let m_wrap = u32(raster_tris[mo + 21u] + 0.5);
                        let mr = raster_sample_tex_linear(mf, uv, m_lod, m_wrap);
                        mat.x = clamp(mat.x * mr.y, 0.045, 1.0);
                        mat.y = clamp(mat.y * mr.z, 0.0, 1.0);
                    }
                    let em_plus_1 = u32(raster_tris[mo + 22u] + 0.5);
                    if em_plus_1 > 0u {
                        let ef = em_plus_1 - 1u;
                        var e_lod = tri_lod;
                        if has_duv {
                            e_lod = raster_lod(ef, duv_dx, duv_dy);
                        }
                        let e_wrap = u32(raster_tris[mo + 23u] + 0.5);
                        emissive_rgb = emissive_rgb * raster_sample_tex(ef, uv, e_lod, e_wrap);
                    }
                    let oc_plus_1 = u32(raster_tris[mo + 24u] + 0.5);
                    if oc_plus_1 > 0u {
                        let of_lvl = oc_plus_1 - 1u;
                        var o_lod = tri_lod;
                        if has_duv {
                            o_lod = raster_lod(of_lvl, duv_dx, duv_dy);
                        }
                        let o_wrap = u32(raster_tris[mo + 25u] + 0.5);
                        let o_str = clamp(raster_tris[mo + 26u], 0.0, 1.0);
                        let occ_r = raster_sample_tex_linear(of_lvl, uv, o_lod, o_wrap).x;
                        occ = 1.0 + o_str * (occ_r - 1.0);
                    }
                }
                col = shade_with(col, hit_s, n, true, clip_id, mat, emissive_rgb, explicit_pbr, occ);
            }
            if spec_plus_1 > 0u {
                // The baked specular picture is light caught leaving the surface, so
                // it is added after the lighting, neither lit again nor shadowed:
                // `gain * S(uv) * max(n.h, 0)^exponent`, `h` halfway between the way to the eye
                // and the world-fixed way to the light, `n` turned to the eye whichever side shows.
                let toward_eye = unit(-hit_s);
                var n_eye = n_face;
                if dot(n_eye, toward_eye) < 0.0 {
                    n_eye = -n_eye;
                }
                let halfway = toward_eye
                    + vec3(raster_tris[mo + 12u], raster_tris[mo + 13u], raster_tris[mo + 14u]);
                let half_len = length(halfway);
                if half_len > 1e-9 {
                    let toward_half = max(dot(n_eye, halfway) / half_len, 0.0);
                    if toward_half > 0.0 {
                        let spec_first = spec_plus_1 - 1u;
                        var spec_lod = tri_lod;
                        if has_duv {
                            spec_lod = raster_lod(spec_first, duv_dx, duv_dy);
                        }
                        let lobe = pow(toward_half, raster_tris[mo + 11u]) * raster_tris[mo + 10u];
                        let spec_wrap = u32(raster_tris[mo + 9u] + 0.5);
                        col += raster_sample_tex(spec_first, uv, spec_lod, spec_wrap) * lobe;
                    }
                }
            }
        }
        shaded[s] = col;
        rgb += col * weight;
    }
    put(id.xy, vec4(rgb, f32(hits) * 0.25), min_z);
}
