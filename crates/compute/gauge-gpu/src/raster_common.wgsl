// What the passes of the 3D mesh rasterizer share: a triangle as `Frame::bin_meshes` lays it out,
// and where it covers a subsample. A module that takes this in binds the triangles as
// `raster_tris`.
//
// `vis_raster.wgsl` walks each screen tile's list of triangles once and keeps, for each of a
// pixel's four subsamples, the number of the triangle it sees (the visibility buffer). Every pass
// that reads that buffer works out where the subsample is on its triangle with `locate`, the same
// sums `covers` decided with in `vis_raster`, so what it reads back is what was decided, to the
// bit, and never a rejection: a reader does not judge the edges again.

// A subsample no triangle covers.
const VIS_EMPTY: u32 = 0xffffffffu;

// Exact antisymmetric Pineda half-space edge function: ordering endpoints lexicographically
// guarantees adjacent triangles sharing an edge evaluate the exact same IEEE-754 expression
// with opposite signs, eliminating floating-point pinhole cracks on curved meshes.
fn canon_edge(px: f32, py: f32, qx: f32, qy: f32, sx: f32, sy: f32) -> f32 {
    if py < qy || (py == qy && px < qx) {
        return (qx - px) * (sy - py) - (qy - py) * (sx - px);
    }
    return -((px - qx) * (sy - qy) - (py - qy) * (sx - qx));
}

// A triangle's corners in subsamples with one over how far ahead each is (`z`), its doubled area,
// and which of its edges it owns (bits 0..3 of float 23).
struct RasterTri {
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
    area: f32,
    owns: u32,
};

fn raster_tri(base: u32) -> RasterTri {
    return RasterTri(
        vec3(raster_tris[base], raster_tris[base + 1u], raster_tris[base + 2u]),
        vec3(raster_tris[base + 3u], raster_tris[base + 4u], raster_tris[base + 5u]),
        vec3(raster_tris[base + 6u], raster_tris[base + 7u], raster_tris[base + 8u]),
        raster_tris[base + 22u],
        u32(raster_tris[base + 23u] + 0.5),
    );
}

// Where a triangle covers the subsample at `(px, py)`: how far ahead along the camera's way, and
// the perspective-correct weights of its first two corners. `ok` is false where it does not.
struct Covers {
    ok: bool,
    ahead: f32,
    b0: f32,
    b1: f32,
};

fn covers(t: RasterTri, px: f32, py: f32) -> Covers {
    let e0 = canon_edge(t.b.x, t.b.y, t.c.x, t.c.y, px, py);
    if !(e0 > 0.0 || (e0 == 0.0 && (t.owns & 1u) != 0u)) {
        return Covers(false, 0.0, 0.0, 0.0);
    }
    let e1 = canon_edge(t.c.x, t.c.y, t.a.x, t.a.y, px, py);
    if !(e1 > 0.0 || (e1 == 0.0 && (t.owns & 2u) != 0u)) {
        return Covers(false, 0.0, 0.0, 0.0);
    }
    let e2 = canon_edge(t.a.x, t.a.y, t.b.x, t.b.y, px, py);
    if !(e2 > 0.0 || (e2 == 0.0 && (t.owns & 4u) != 0u)) {
        return Covers(false, 0.0, 0.0, 0.0);
    }
    let s0 = e0 * t.a.z;
    let s1 = e1 * t.b.z;
    let s2 = e2 * t.c.z;
    let s_sum = s0 + s1 + s2;
    if s_sum <= 0.0 {
        return Covers(false, 0.0, 0.0, 0.0);
    }
    return Covers(true, t.area / s_sum, s0 / s_sum, s1 / s_sum);
}

// What `covers` says of a subsample the visibility buffer already gave to `t`, without asking
// again whether `t` covers it: the same sums, so the same numbers wherever `covers` took it.
fn locate(t: RasterTri, px: f32, py: f32) -> Covers {
    let s0 = canon_edge(t.b.x, t.b.y, t.c.x, t.c.y, px, py) * t.a.z;
    let s1 = canon_edge(t.c.x, t.c.y, t.a.x, t.a.y, px, py) * t.b.z;
    let s2 = canon_edge(t.a.x, t.a.y, t.b.x, t.b.y, px, py) * t.c.z;
    let s_sum = s0 + s1 + s2;
    return Covers(true, t.area / s_sum, s0 / s_sum, s1 / s_sum);
}

// The subsamples of output pixel `id`, in subsample units (two to a pixel), in the order the
// visibility buffer keeps them: top left, top right, bottom left, bottom right.
fn subsample_x(id: vec2<u32>, s: u32) -> f32 {
    return f32(id.x * 2u) + 0.5 + f32(s & 1u);
}

fn subsample_y(id: vec2<u32>, s: u32) -> f32 {
    return f32(id.y * 2u) + 0.5 + f32(s >> 1u);
}
