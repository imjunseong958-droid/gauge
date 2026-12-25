//! Canonical perspective-correct incremental software Z-buffer rasterizer.
//!
//! Used by both `gauge-world` (multi-frame camera projection self-occlusion on authored meshes)
//! and `gauge-solve` (Reynolds adjoint visibility and visible-surface interior flow), so every
//! depth buffer shares one exact, incremental edge-function implementation.

/// Sentinel triangle index for uncovered background pixels.
pub const NO_TRI: u32 = u32::MAX;

/// Configuration for [`rasterize_depth_tris`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthRasterConfig {
    /// Minimum absolute signed 2D screen-space area (2x triangle area in px^2)
    /// below which degenerate triangles are skipped.
    pub min_area: f64,
    /// Barycentric inside tolerance (`w_i >= -edge_eps`).
    pub edge_eps: f64,
    /// Offset added to integer pixel indices `(px, py)` when evaluating edge
    /// functions (`0.5` for pixel-center screen coords, `0.0` when projected
    /// coordinates are already shifted by `-0.5`).
    pub pixel_center_offset: f64,
}

impl DepthRasterConfig {
    /// Default pixel-center configuration used by 4D inverse solvers.
    pub const DEFAULT: Self = Self {
        min_area: 1e-6,
        edge_eps: 1e-6,
        pixel_center_offset: 0.5,
    };

    /// Conservative tolerance configuration used for projection self-occlusion Z-buffers
    /// where projected coordinates are pre-shifted to integer pixel centers.
    pub const ATLAS: Self = Self {
        min_area: 1e-8,
        edge_eps: 1e-6,
        pixel_center_offset: 0.0,
    };
}

impl Default for DepthRasterConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Rasterize projected triangles (`[screen_x, screen_y, camera_z]`) into `zbuf`
/// (length `>= width * height`, typically pre-filled with `f64::INFINITY`) and
/// optional winning triangle index buffer `tbuf` (length `>= width * height`,
/// typically pre-filled with [`NO_TRI`]).
///
/// Uses incremental edge-function stepping and perspective-correct reciprocal
/// depth (`1 / z`) interpolation.
pub fn rasterize_depth_tris(
    projected: &[Option<[f64; 3]>],
    triangles: &[[u32; 3]],
    width: usize,
    height: usize,
    cfg: DepthRasterConfig,
    zbuf: &mut [f64],
    mut tbuf: Option<&mut [u32]>,
) {
    if width == 0 || height == 0 {
        return;
    }
    let wh = width.saturating_mul(height);
    if zbuf.len() < wh {
        return;
    }
    if let Some(tb) = tbuf.as_deref()
        && tb.len() < wh
    {
        return;
    }

    let w_f = width as f64;
    let h_f = height as f64;
    let max_px = (width - 1) as f64;
    let max_py = (height - 1) as f64;
    let neg_eps = -cfg.edge_eps;

    for (ti, &[ia, ib, ic]) in triangles.iter().enumerate() {
        let (Some(a), Some(b), Some(c)) = (
            projected.get(ia as usize).copied().flatten(),
            projected.get(ib as usize).copied().flatten(),
            projected.get(ic as usize).copied().flatten(),
        ) else {
            continue;
        };
        if !(a[2] > 0.0 && b[2] > 0.0 && c[2] > 0.0) {
            continue;
        }
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if !area.is_finite() || area.abs() < cfg.min_area {
            continue;
        }

        let min_x_f = a[0].min(b[0]).min(c[0]);
        let max_x_f = a[0].max(b[0]).max(c[0]);
        let min_y_f = a[1].min(b[1]).min(c[1]);
        let max_y_f = a[1].max(b[1]).max(c[1]);
        if !min_x_f.is_finite()
            || !max_x_f.is_finite()
            || !min_y_f.is_finite()
            || !max_y_f.is_finite()
            || max_x_f < 0.0
            || min_x_f >= w_f
            || max_y_f < 0.0
            || min_y_f >= h_f
        {
            continue;
        }

        let min_x = min_x_f.floor().max(0.0) as usize;
        let max_x = max_x_f.ceil().min(max_px) as usize;
        let min_y = min_y_f.floor().max(0.0) as usize;
        let max_y = max_y_f.ceil().min(max_py) as usize;
        if min_x > max_x || min_y > max_y {
            continue;
        }

        let inv_area = 1.0 / area;
        let iz0 = 1.0 / a[2];
        let iz1 = 1.0 / b[2];
        let iz2 = 1.0 / c[2];

        let dw0_dx = -(c[1] - b[1]) * inv_area;
        let dw0_dy = (c[0] - b[0]) * inv_area;
        let dw1_dx = -(a[1] - c[1]) * inv_area;
        let dw1_dy = (a[0] - c[0]) * inv_area;

        let sx0 = min_x as f64 + cfg.pixel_center_offset;
        let sy0 = min_y as f64 + cfg.pixel_center_offset;
        let mut w0_row = ((c[0] - b[0]) * (sy0 - b[1]) - (c[1] - b[1]) * (sx0 - b[0])) * inv_area;
        let mut w1_row = ((a[0] - c[0]) * (sy0 - c[1]) - (a[1] - c[1]) * (sx0 - c[0])) * inv_area;
        let tri_id = ti as u32;

        if let Some(tb) = tbuf.as_deref_mut() {
            for py in min_y..=max_y {
                let row = py * width;
                let mut w0 = w0_row;
                let mut w1 = w1_row;
                for px in min_x..=max_x {
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= neg_eps && w1 >= neg_eps && w2 >= neg_eps {
                        let iz = w0 * iz0 + w1 * iz1 + w2 * iz2;
                        if iz > 1e-9 {
                            let z = 1.0 / iz;
                            let idx = row + px;
                            if z < zbuf[idx] {
                                zbuf[idx] = z;
                                tb[idx] = tri_id;
                            }
                        }
                    }
                    w0 += dw0_dx;
                    w1 += dw1_dx;
                }
                w0_row += dw0_dy;
                w1_row += dw1_dy;
            }
        } else {
            for py in min_y..=max_y {
                let row = py * width;
                let mut w0 = w0_row;
                let mut w1 = w1_row;
                for px in min_x..=max_x {
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= neg_eps && w1 >= neg_eps && w2 >= neg_eps {
                        let iz = w0 * iz0 + w1 * iz1 + w2 * iz2;
                        if iz > 1e-9 {
                            let z = 1.0 / iz;
                            let idx = row + px;
                            if z < zbuf[idx] {
                                zbuf[idx] = z;
                            }
                        }
                    }
                    w0 += dw0_dx;
                    w1 += dw1_dx;
                }
                w0_row += dw0_dy;
                w1_row += dw1_dy;
            }
        }
    }
}

/// Allocate and rasterize a `f64` depth buffer using [`DepthRasterConfig::DEFAULT`].
pub fn rasterize_zbuf_f64(
    projected: &[Option<[f64; 3]>],
    triangles: &[[u32; 3]],
    width: usize,
    height: usize,
) -> Vec<f64> {
    let wh = (width * height).max(1);
    let mut zbuf = vec![f64::INFINITY; wh];
    rasterize_depth_tris(
        projected,
        triangles,
        width,
        height,
        DepthRasterConfig::DEFAULT,
        &mut zbuf,
        None,
    );
    zbuf
}

/// Allocate and rasterize both the `f64` depth buffer and winning triangle ID buffer
/// using [`DepthRasterConfig::DEFAULT`].
pub fn rasterize_zbuf_with_tri_id(
    projected: &[Option<[f64; 3]>],
    triangles: &[[u32; 3]],
    width: usize,
    height: usize,
) -> (Vec<f64>, Vec<u32>) {
    let wh = (width * height).max(1);
    let mut zbuf = vec![f64::INFINITY; wh];
    let mut tbuf = vec![NO_TRI; wh];
    rasterize_depth_tris(
        projected,
        triangles,
        width,
        height,
        DepthRasterConfig::DEFAULT,
        &mut zbuf,
        Some(&mut tbuf),
    );
    (zbuf, tbuf)
}

/// Allocate and rasterize an `f32` depth buffer with an explicit [`DepthRasterConfig`].
pub fn rasterize_zbuf_f32_with_config(
    projected: &[Option<[f64; 3]>],
    triangles: &[[u32; 3]],
    width: usize,
    height: usize,
    cfg: DepthRasterConfig,
) -> Vec<f32> {
    let Some(wh) = width.checked_mul(height) else {
        return Vec::new();
    };
    if wh == 0 {
        return Vec::new();
    }
    let mut zbuf = vec![f64::INFINITY; wh];
    rasterize_depth_tris(projected, triangles, width, height, cfg, &mut zbuf, None);
    zbuf.into_iter().map(|z| z as f32).collect()
}

/// What `gauge-gpu`'s 3D mesh rasterizer is handed, as it lays it out: triangles projected into
/// subsamples (two to an output pixel each way), `stride` floats each, then the part materials
/// they name, [`MATERIAL_FLOATS`] each, and the parts' pictures.
///
/// Of a triangle, floats `0..9` are its corners `(x, y, 1 / ahead)`, `9..18` its corners' unit
/// normals in the world's axes, `21` its clip's number times two plus one where it reads its
/// part's colors and picture (`22..` then holds them), `22` its doubled area, and `23` which edges
/// it owns (bits 0..3), whether it is unlit (bit 3), and its part material's 1-based slot (from bit
/// 4). With a `stride` of 36 or 52, floats `24..33` are its corners as the next frame's camera sees
/// them, in pixels; with 40 or 52, `stride - 16..` are its corners' colors, their places on the
/// picture, and a mip level, and floats `18, 19` the picture's first level plus one and its wrap.
#[derive(Clone, Copy, Debug)]
pub struct RasterTris<'a> {
    pub tris: &'a [f32],
    pub stride: usize,
    /// Part materials, [`MATERIAL_FLOATS`] each; of these the rasterizer reads float 7 (bit 2:
    /// `alphaMode=MASK`), 15 (the alpha factor) and 16 (the cutoff).
    pub materials: &'a [f32],
    /// Mipmapped RGBA8 pictures: level `k`'s `[offset, width, height, levels after it]` at words
    /// `4k..4k + 4`, its texels from `offset`, row by row, red in the low byte.
    pub textures: &'a [u32],
}

/// Floats a part material takes in [`RasterTris::materials`].
pub const MATERIAL_FLOATS: usize = 28;
/// A subsample no triangle covers, in a visibility buffer.
pub const VIS_EMPTY: u32 = u32::MAX;
/// Floats a triangle takes in the canonical stream [`surface_aovs`] reads: its corners'
/// canonical places (see [`SurfacePixel::canonical`]), then its triangle's number in its own
/// mesh as the bits of a float, with [`CANON_REST_UNKNOWN`] set where its mesh has no rest pose to
/// place it in (and its places then unread).
pub const CANON_FLOATS: usize = 10;
/// Set in a triangle's number in the canonical stream where its mesh has no rest pose to place
/// it in: its pixels' [`SurfacePixel::canonical`] are `None`, their primitives still known.
pub const CANON_REST_UNKNOWN: u32 = 1 << 31;
/// Words a pixel takes in [`SurfaceAovs::words`].
///
/// | words | what |
/// |---|---|
/// | 0 | depth, `f32` |
/// | 1..4 | camera-space unit normal, `f32 x 3` |
/// | 4..6 | motion to the other frame, `f32 x 2` |
/// | 6..9 | world place, `f32 x 3` |
/// | 9..12 | canonical place, `f32 x 3` |
/// | 12 | entity |
/// | 13 | primitive |
/// | 14 | which subsamples are covered (bits 0..4), which stands for the pixel (bits 4..6), motion (bit 8) and canonical place (bit 9) known |
/// | 15 | the triangle the visibility buffer has there |
///
/// [`SurfacePixel`] says what each is.
pub const SURFACE_AOV_WORDS: usize = 16;

/// How the camera that [`surface_aovs`] measures by sees, as `gauge-gpu`'s rasterizer has it: its
/// axes in the world's, its focal length and center in pixels of the canvas drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceCamera {
    pub right: [f32; 3],
    pub down: [f32; 3],
    pub forward: [f32; 3],
    pub focal: f32,
    pub center: [f32; 2],
    /// The eye in the world, in frame heights.
    pub eye: [f32; 3],
    /// A frame's height, in pixels of the canvas drawn.
    pub height: f32,
    /// The camera of the other frame that motion is to, the one after or the one before: its
    /// focal length and center in pixels, and how near it sees.
    pub next: Option<NextCamera>,
}

/// The camera of the frame motion is to, as [`SurfaceCamera::next`] has it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NextCamera {
    pub focal: f32,
    pub center: [f32; 2],
    pub near: f32,
}

/// Lossless AOVs of 3D meshes: [`SURFACE_AOV_WORDS`] words a pixel, row by row.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceAovs {
    pub w: usize,
    pub h: usize,
    pub words: Vec<u32>,
}

/// A later subsample stands for a pixel only where it is nearer than the one that does by more
/// than this. The subsamples of a surface that faces the camera are as far ahead as each other
/// but for rounding, which a GPU does its own way: without the margin, which of them a pixel
/// stands for, and so every number of the pixel, would differ from device to device.
pub const SURFACE_PICK_NEARER: f32 = 0.9999;

/// One pixel of [`SurfaceAovs`].
///
/// A pixel stands for one of its 2x2 subsamples: the nearest of those covered, the first in
/// reading order of those as near, where as near is to within a ten-thousandth
/// ([`SURFACE_PICK_NEARER`]). Every number is that subsample's, so they all describe the
/// same point of the same surface. Where no subsample is covered every number is zero, and
/// `entity`, `primitive` and `triangle` are `None`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfacePixel {
    /// How far ahead of the eye the point is along the camera's forward axis, in frame heights:
    /// linear depth, not one over it and not a distance along the ray.
    pub depth: f32,
    /// The surface's unit normal there in the camera's axes (`+x` right, `+y` down, `+z` forward,
    /// away from the eye), turned toward the eye: interpolated from the triangle's corners, and
    /// not bent by a normal map.
    pub normal: [f32; 3],
    /// Where the point is on the canvas of the frame [`SurfaceCamera::next`] sees less where it is
    /// on this one, in pixels of the canvas drawn, with nothing clamped. `None` where the triangles
    /// carry no corners of that frame, or the point is no nearer than its camera sees.
    pub motion: Option<[f32; 2]>,
    /// The point in the world now, in frame heights: the frame of [`SurfaceCamera::eye`], in which
    /// the default camera looks along `+z` with `+x` right and `+y` down. It is the eye plus the
    /// ray through the subsample to `depth`, so it lands on its own subsample and reproduces
    /// `depth` through the camera.
    pub world: [f32; 3],
    /// The same point of the same surface at rest: where it is in its mesh's own frame, in frame
    /// heights, before the mesh is placed, moved, turned, parented, skinned, morphed or simulated,
    /// and so the same at every frame for as long as the point is on the surface (the VFX "Pref").
    /// What rest is for each kind of mesh is the caller's ([`CANON_FLOATS`]); `None` where no
    /// canonical stream was given, or the mesh has no rest pose ([`CANON_REST_UNKNOWN`]).
    pub canonical: Option<[f32; 3]>,
    /// The number of the clip whose mesh it is, as the caller numbered them.
    pub entity: Option<u32>,
    /// The triangle of that mesh, by its number among the mesh's own triangles, before any are
    /// cut at the near plane. `None` where no canonical stream was given.
    pub primitive: Option<u32>,
    /// Which of the pixel's subsamples are covered: bit `s` for subsample `s`, in reading order.
    pub covered: u8,
    /// Which subsample the pixel stands for.
    pub sample: u8,
    /// The triangle of the stream the visibility buffer has at that subsample.
    pub triangle: Option<u32>,
}

impl SurfaceAovs {
    /// The pixel at `(x, y)`.
    pub fn at(&self, x: usize, y: usize) -> SurfacePixel {
        let p = &self.words[(y * self.w + x) * SURFACE_AOV_WORDS..][..SURFACE_AOV_WORDS];
        let f = |k: usize| f32::from_bits(p[k]);
        let some = |word: u32| (word != VIS_EMPTY).then_some(word);
        let flags = p[14];
        SurfacePixel {
            depth: f(0),
            normal: [f(1), f(2), f(3)],
            motion: (flags & (1 << 8) != 0).then(|| [f(4), f(5)]),
            world: [f(6), f(7), f(8)],
            canonical: (flags & (1 << 9) != 0).then(|| [f(9), f(10), f(11)]),
            entity: some(p[12]),
            primitive: some(p[13]),
            covered: (flags & 15) as u8,
            sample: ((flags >> 4) & 3) as u8,
            triangle: some(p[15]),
        }
    }
}

/// `canon_edge` of `raster_common.wgsl`: an edge's side of a subsample, the same to the bit on
/// either triangle that shares the edge.
fn canon_edge(px: f32, py: f32, qx: f32, qy: f32, sx: f32, sy: f32) -> f32 {
    if py < qy || (py == qy && px < qx) {
        return (qx - px) * (sy - py) - (qy - py) * (sx - px);
    }
    -((px - qx) * (sy - qy) - (py - qy) * (sx - qx))
}

/// `covers` of `raster_common.wgsl`: how far ahead and where on triangle `t` (its first 24
/// floats) the subsample at `(px, py)` is, if it covers it.
fn covers(t: &[f32], px: f32, py: f32) -> Option<(f32, f32, f32)> {
    let owns = (t[23] + 0.5) as u32;
    let (ax, ay, iz0) = (t[0], t[1], t[2]);
    let (bx, by, iz1) = (t[3], t[4], t[5]);
    let (cx, cy, iz2) = (t[6], t[7], t[8]);
    let e0 = canon_edge(bx, by, cx, cy, px, py);
    if !(e0 > 0.0 || (e0 == 0.0 && owns & 1 != 0)) {
        return None;
    }
    let e1 = canon_edge(cx, cy, ax, ay, px, py);
    if !(e1 > 0.0 || (e1 == 0.0 && owns & 2 != 0)) {
        return None;
    }
    let e2 = canon_edge(ax, ay, bx, by, px, py);
    if !(e2 > 0.0 || (e2 == 0.0 && owns & 4 != 0)) {
        return None;
    }
    let (s0, s1, s2) = (e0 * iz0, e1 * iz1, e2 * iz2);
    let s_sum = s0 + s1 + s2;
    if s_sum <= 0.0 {
        return None;
    }
    Some((t[22] / s_sum, s0 / s_sum, s1 / s_sum))
}

/// `locate` of `raster_common.wgsl`: what [`covers`] says of a subsample the visibility buffer
/// already gave to `t`, without judging its edges again.
fn locate(t: &[f32], px: f32, py: f32) -> (f32, f32, f32) {
    let s0 = canon_edge(t[3], t[4], t[6], t[7], px, py) * t[2];
    let s1 = canon_edge(t[6], t[7], t[0], t[1], px, py) * t[5];
    let s2 = canon_edge(t[0], t[1], t[3], t[4], px, py) * t[8];
    let s_sum = s0 + s1 + s2;
    (t[22] / s_sum, s0 / s_sum, s1 / s_sum)
}

/// `raster_wrap` of `raster_tex.wgsl`.
fn wrap(at: i32, size: i32, mode: u32) -> i32 {
    if mode == 2 {
        return at.clamp(0, size - 1);
    }
    if mode == 1 {
        let twice = size * 2;
        let t = at.rem_euclid(twice);
        return if t < size { t } else { twice - 1 - t };
    }
    at.rem_euclid(size)
}

impl RasterTris<'_> {
    fn word(&self, at: usize) -> u32 {
        self.textures.get(at).copied().unwrap_or(0)
    }

    /// `raster_sample_level_alpha` of `raster_tex.wgsl`.
    fn level_alpha(&self, entry: u32, [u, v]: [f32; 2], wrap_u: u32, wrap_v: u32) -> f32 {
        let at = entry as usize * 4;
        let off = self.word(at) as usize;
        let (w, h) = (self.word(at + 1) as i32, self.word(at + 2) as i32);
        if w <= 0 || h <= 0 {
            return 0.0;
        }
        let x = u * w as f32 - 0.5;
        let y = v * h as f32 - 0.5;
        let (fl_x, fl_y) = (x.floor(), y.floor());
        let (rs, bs) = (x - fl_x, y - fl_y);
        let (left, top) = (fl_x as i32, fl_y as i32);
        let c0 = wrap(left, w, wrap_u);
        let c1 = wrap(left + 1, w, wrap_u);
        let r0 = wrap(top, h, wrap_v);
        let r1 = wrap(top + 1, h, wrap_v);
        let alpha = |r: i32, c: i32| {
            ((self.word(off + (r * w + c) as usize) >> 24) & 255) as f32 * (1.0 / 255.0)
        };
        let (a, b, c, d) = (alpha(r0, c0), alpha(r0, c1), alpha(r1, c0), alpha(r1, c1));
        let upper = a + (b - a) * rs;
        let lower = c + (d - c) * rs;
        upper + (lower - upper) * bs
    }

    /// `raster_sample_tex_alpha` of `raster_tex.wgsl`.
    fn picture_alpha(&self, first: u32, uv: [f32; 2], lod_in: f32, wrap_bits: u32) -> f32 {
        let max_lvl = self.word(first as usize * 4 + 3);
        let lod = if lod_in >= 0.0 {
            lod_in.clamp(0.0, max_lvl as f32)
        } else {
            0.0
        };
        let finer = (lod.floor() as u32).min(max_lvl);
        let share = lod - finer as f32;
        let (wrap_u, wrap_v) = (wrap_bits & 3, (wrap_bits >> 2) & 3);
        let fine = self.level_alpha(first + finer, uv, wrap_u, wrap_v);
        if share.is_nan() || share <= 0.0 || finer >= max_lvl {
            return fine;
        }
        let coarse = self.level_alpha(first + finer + 1, uv, wrap_u, wrap_v);
        fine + (coarse - fine) * share
    }

    /// `raster_lod` of `raster_tex.wgsl`.
    fn lod(&self, first: u32, dx: [f32; 2], dy: [f32; 2]) -> f32 {
        let at = first as usize * 4;
        let (tw, th) = (self.word(at + 1) as f32, self.word(at + 2) as f32);
        let length = |[u, v]: [f32; 2]| ((u * tw) * (u * tw) + (v * th) * (v * th)).sqrt();
        length(dx).max(length(dy)).max(1.0).log2()
    }

    /// `mask_keeps` of `vis_raster.wgsl`: whether a part with `alphaMode=MASK` shows at a
    /// subsample `ahead` of the eye, `b0` and `b1` of the way to its first two corners.
    fn mask_keeps(&self, t: &[f32], (ahead, b0, b1): (f32, f32, f32)) -> bool {
        let owns = (t[23] + 0.5) as u32;
        let slot = (owns >> 4) as usize;
        let Some(material) = slot.checked_sub(1).and_then(|k| {
            self.materials
                .get(k * MATERIAL_FLOATS..(k + 1) * MATERIAL_FLOATS)
        }) else {
            return true;
        };
        if (material[7] + 0.5) as u32 & 4 == 0 {
            return true;
        }
        let mut alpha = material[15];
        let has_albedo = self.stride == 40 || self.stride == 52;
        let tex_plus_1 = (t[18] + 0.5) as u32;
        if has_albedo && (t[21] + 0.5) as u32 & 1 != 0 && tex_plus_1 > 0 {
            let first = tex_plus_1 - 1;
            let ab = if self.stride == 52 { 36 } else { 24 };
            let uv = |k: usize| [t[ab + 9 + 2 * k], t[ab + 10 + 2 * k]];
            let (uv0, uv1, uv2) = (uv(0), uv(1), uv(2));
            let b2 = 1.0 - b0 - b1;
            let at = [0, 1].map(|k| uv0[k] * b0 + uv1[k] * b1 + uv2[k] * b2);
            let mut lod = t[ab + 15];
            let area = t[22];
            if area > 1e-12 && ahead > 0.0 {
                let (ax, ay, iz0) = (t[0], t[1], t[2]);
                let (bx, by, iz1) = (t[3], t[4], t[5]);
                let (cx, cy, iz2) = (t[6], t[7], t[8]);
                let inv_s = (2.0 * ahead) / area;
                let d = [0, 1].map(|k| [uv0[k] - at[k], uv1[k] - at[k], uv2[k] - at[k]]);
                let along = |w: [f32; 3]| {
                    [0, 1].map(|k| (d[k][0] * w[0] + d[k][1] * w[1] + d[k][2] * w[2]) * inv_s)
                };
                let dx = along([(by - cy) * iz0, (cy - ay) * iz1, (ay - by) * iz2]);
                let dy = along([(cx - bx) * iz0, (ax - cx) * iz1, (bx - ax) * iz2]);
                lod = self.lod(first, dx, dy);
            }
            alpha *= self.picture_alpha(first, at, lod, (t[19] + 0.5) as u32);
        }
        let alpha = if alpha.is_nan() {
            -1.0
        } else {
            alpha.clamp(0.0, 1.0)
        };
        alpha >= material[16]
    }

    fn triangle(&self, ti: u32) -> &[f32] {
        &self.tris[ti as usize * self.stride..][..self.stride]
    }

    fn count(&self) -> usize {
        self.tris.len() / self.stride.max(1)
    }
}

/// The visibility buffer of `tris` on a canvas `w` by `h`, as `gauge-gpu`'s `vis_raster` makes it:
/// for each pixel, row by row, the triangle each of its four subsamples sees, in reading order,
/// or [`VIS_EMPTY`].
///
/// A subsample sees the triangle that covers it nearest, and of those as near the one with the
/// least number, so the order triangles come in changes nothing. A part with `alphaMode=MASK` is
/// not seen where its alpha is under its cutoff. Triangles of no area are not seen, as the GPU
/// does not bin them.
pub fn visibility(tris: &RasterTris<'_>, (w, h): (usize, usize)) -> Vec<u32> {
    use rayon::prelude::*;
    let mut seen = vec![VIS_EMPTY; w * h * 4];
    if w == 0 || h == 0 || tris.stride < 24 {
        return seen;
    }
    let (sub_w, sub_h) = ((w * 2) as f32, (h * 2) as f32);
    // Each triangle's subsample rows and columns, as `raster_bin` clamps them.
    let reach: Vec<Option<[usize; 4]>> = (0..tris.count())
        .map(|ti| {
            let t = tris.triangle(ti as u32);
            if t[22] <= 1e-12 {
                return None;
            }
            let min_x = t[0].min(t[3]).min(t[6]);
            let max_x = t[0].max(t[3]).max(t[6]);
            let min_y = t[1].min(t[4]).min(t[7]);
            let max_y = t[1].max(t[4]).max(t[7]);
            if !(max_x >= 0.5 && max_y >= 0.5 && min_x < sub_w && min_y < sub_h) {
                return None;
            }
            let x0 = (min_x - 0.5).floor().max(0.0) as usize;
            let x1 = ((max_x - 0.5).ceil().max(0.0) as usize).min(w * 2 - 1);
            let y0 = (min_y - 0.5).floor().max(0.0) as usize;
            let y1 = ((max_y - 0.5).ceil().max(0.0) as usize).min(h * 2 - 1);
            (x0 <= x1 && y0 <= y1).then_some([x0, x1, y0, y1])
        })
        .collect();
    // The triangles that reach each pixel row.
    let mut by_row = vec![Vec::new(); h];
    for (ti, reach) in reach.iter().enumerate() {
        if let Some([_, _, y0, y1]) = *reach {
            for row in &mut by_row[y0 / 2..=y1 / 2] {
                row.push(ti as u32);
            }
        }
    }
    seen.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        // As far as a subsample starts, as `vis_raster` has it: nothing as far or farther is seen.
        let mut best = vec![(1e30f32, VIS_EMPTY); w * 4];
        for &ti in &by_row[y] {
            let Some([x0, x1, y0, y1]) = reach[ti as usize] else {
                continue;
            };
            let t = tris.triangle(ti);
            for sy in (y * 2).max(y0)..=(y * 2 + 1).min(y1) {
                for sx in x0..=x1 {
                    let Some(hit) = covers(t, sx as f32 + 0.5, sy as f32 + 0.5) else {
                        continue;
                    };
                    let slot = &mut best[(sx / 2) * 4 + (sy % 2) * 2 + sx % 2];
                    let nearer = hit.0 < slot.0 || (hit.0 == slot.0 && ti < slot.1);
                    if nearer && tris.mask_keeps(t, hit) {
                        *slot = (hit.0, ti);
                    }
                }
            }
        }
        for (out, (_, ti)) in row.iter_mut().zip(best) {
            *out = ti;
        }
    });
    seen
}

/// The lossless AOVs of `tris` from their visibility buffer `vis` (as [`visibility`] makes it),
/// measured by `camera`, as `gauge-gpu`'s `vis_emit_aovs` makes them. `canonical` holds
/// [`CANON_FLOATS`] floats a triangle, or nothing (`None` or empty) to leave canonical places and
/// primitives unknown.
pub fn surface_aovs(
    tris: &RasterTris<'_>,
    canonical: Option<&[f32]>,
    vis: &[u32],
    (w, h): (usize, usize),
    camera: &SurfaceCamera,
) -> SurfaceAovs {
    use rayon::prelude::*;
    let mut words = vec![0u32; w * h * SURFACE_AOV_WORDS];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mix = |t: &[f32], at: usize, (b0, b1, b2): (f32, f32, f32)| {
        [0, 1, 2].map(|k| t[at + k] * b0 + t[at + 3 + k] * b1 + t[at + 6 + k] * b2)
    };
    let inv_height = 1.0 / camera.height;
    let motion = tris.stride == 36 || tris.stride == 52;
    let canonical = canonical.filter(|c| !c.is_empty());
    words
        .par_chunks_mut(SURFACE_AOV_WORDS)
        .enumerate()
        .for_each(|(at, out)| {
            let (x, y) = (at % w, at / w);
            let sub = |s: usize| {
                (
                    (x * 2 + (s & 1)) as f32 + 0.5,
                    (y * 2 + (s >> 1)) as f32 + 0.5,
                )
            };
            let mut pick: Option<(usize, u32, (f32, f32, f32))> = None;
            let mut covered = 0u32;
            for s in 0..4 {
                let ti = vis[at * 4 + s];
                if ti == VIS_EMPTY {
                    continue;
                }
                covered |= 1 << s;
                let (px, py) = sub(s);
                // A subsample the buffer has a triangle at is covered by it, by `visibility`.
                let hit = locate(tris.triangle(ti), px, py);
                if pick.is_none_or(|(_, _, best)| hit.0 < best.0 * SURFACE_PICK_NEARER) {
                    pick = Some((s, ti, hit));
                }
            }
            let Some((s, ti, (ahead, b0, b1))) = pick else {
                out[12] = VIS_EMPTY;
                out[13] = VIS_EMPTY;
                out[15] = VIS_EMPTY;
                return;
            };
            let t = tris.triangle(ti);
            let b = (b0, b1, 1.0 - b0 - b1);
            let (px, py) = sub(s);
            let (sx, sy) = (px * 0.5, py * 0.5);
            let ray = [0, 1, 2].map(|k| {
                camera.right[k] * (sx - camera.center[0])
                    + camera.down[k] * (sy - camera.center[1])
                    + camera.forward[k] * camera.focal
            });
            let along = ahead / camera.focal.max(1e-12);
            let hit = ray.map(|r| r * along);
            let n = mix(t, 9, b);
            let length = dot(n, n).sqrt();
            let mut n = if length > 1e-12 {
                n.map(|v| v / length)
            } else {
                n
            };
            if dot(hit.map(|v| -v), n) < 0.0 {
                n = n.map(|v| -v);
            }
            let mut flags = covered | (s as u32) << 4;
            let mut moved = [0.0f32; 2];
            if let (true, Some(next)) = (motion, camera.next) {
                let later = mix(t, 24, b);
                if later[2] > next.near {
                    let by = next.focal / later[2];
                    // Where the same weights put it on this canvas, not the subsample: what they
                    // are off by, on a triangle that comes near the camera, is not motion.
                    let corners: [f32; 9] = std::array::from_fn(|at| {
                        let (corner, k) = (at / 3 * 3, at % 3);
                        let from = camera.center.get(k).map(|c| t[at] * 0.5 - c);
                        from.unwrap_or(1.0) / t[corner + 2]
                    });
                    let here = mix(&corners, 0, b);
                    moved = [0, 1].map(|k| {
                        (next.center[k] - camera.center[k]) + (later[k] * by - here[k] / here[2])
                    });
                    flags |= 1 << 8;
                }
            }
            let mut rest = [0.0f32; 3];
            let mut primitive = VIS_EMPTY;
            if let Some(c) = canonical.and_then(|c| c.get(ti as usize * CANON_FLOATS..)) {
                let source = c[9].to_bits();
                primitive = source & !CANON_REST_UNKNOWN;
                if source & CANON_REST_UNKNOWN == 0 {
                    rest = mix(c, 0, b);
                    flags |= 1 << 9;
                }
            }
            let world = [0, 1, 2].map(|k| camera.eye[k] + hit[k] * inv_height);
            let floats = [
                ahead * inv_height,
                dot(n, camera.right),
                dot(n, camera.down),
                dot(n, camera.forward),
                moved[0],
                moved[1],
                world[0],
                world[1],
                world[2],
                rest[0],
                rest[1],
                rest[2],
            ];
            for (word, value) in out.iter_mut().zip(floats) {
                *word = value.to_bits();
            }
            out[12] = (t[21] + 0.5) as u32 >> 1;
            out[13] = primitive;
            out[14] = flags;
            out[15] = ti;
        });
    SurfaceAovs { w, h, words }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closer_triangle_occludes_farther_and_records_tri_id() {
        let proj = vec![
            // Far triangle at z = 4.0 covering [2, 14] x [2, 14]
            Some([2.0, 2.0, 4.0]),
            Some([14.0, 2.0, 4.0]),
            Some([2.0, 14.0, 4.0]),
            // Near triangle at z = 2.0 covering [4, 10] x [4, 10]
            Some([4.0, 4.0, 2.0]),
            Some([10.0, 4.0, 2.0]),
            Some([4.0, 10.0, 2.0]),
        ];
        let tris = vec![[0, 1, 2], [3, 4, 5]];
        let (zbuf, tbuf) = rasterize_zbuf_with_tri_id(&proj, &tris, 16, 16);

        // Inside near triangle -> z = 2.0, tri 1
        let idx_near = 5 * 16 + 5;
        assert!((zbuf[idx_near] - 2.0).abs() < 1e-12);
        assert_eq!(tbuf[idx_near], 1);

        // Inside far only -> z = 4.0, tri 0
        let idx_far = 3 * 16 + 3;
        assert!((zbuf[idx_far] - 4.0).abs() < 1e-12);
        assert_eq!(tbuf[idx_far], 0);

        // Outside both -> infinity, NO_TRI
        let idx_bg = 15 * 16 + 15;
        assert!(zbuf[idx_bg].is_infinite());
        assert_eq!(tbuf[idx_bg], NO_TRI);
    }

    #[test]
    fn perspective_correct_depth_matches_harmonic_interpolation() {
        // Right triangle with z0 = 1.0, z1 = 3.0, z2 = 1.0.
        // At centroid (w0 = w1 = w2 = 1/3), 1/z = (1 + 1/3 + 1)/3 = 7/9 => z = 9/7.
        let proj = vec![
            Some([0.0, 0.0, 1.0]),
            Some([9.0, 0.0, 3.0]),
            Some([0.0, 9.0, 1.0]),
        ];
        let zbuf = rasterize_zbuf_f64(&proj, &[[0, 1, 2]], 10, 10);
        // Pixel (2, 2) has center (2.5, 2.5): w1 = 2.5/9, w2 = 2.5/9, w0 = 4/9.
        let expected_iz = (4.0 / 9.0) * 1.0 + (2.5 / 9.0) * (1.0 / 3.0) + (2.5 / 9.0) * 1.0;
        let expected_z = 1.0 / expected_iz;
        assert!((zbuf[2 * 10 + 2] - expected_z).abs() < 1e-12);
    }

    #[test]
    fn a_mesh_with_no_rest_has_no_places_at_rest_and_an_empty_stream_is_none() {
        // A 4 by 4 canvas, 8 by 8 subsamples, halved along a diagonal by two triangles a frame
        // height ahead: the first of a mesh with a rest pose, the second of one without.
        let mut tris = Vec::new();
        for corners in [
            [(0.0, 0.0), (8.0, 0.0), (0.0, 8.0)],
            [(8.0, 0.0), (8.0, 8.0), (0.0, 8.0)],
        ] {
            for (x, y) in corners {
                tris.extend([x, y, 1.0]);
            }
            tris.extend([0.0, 0.0, -1.0].repeat(3));
            tris.extend([1.0, 1.0, 1.0, 0.0, 64.0, 7.0]);
        }
        let raster = RasterTris {
            tris: &tris,
            stride: 24,
            materials: &[],
            textures: &[],
        };
        let size = (4, 4);
        let vis = visibility(&raster, size);
        let camera = SurfaceCamera {
            right: [1.0, 0.0, 0.0],
            down: [0.0, 1.0, 0.0],
            forward: [0.0, 0.0, 1.0],
            focal: 4.0,
            center: [2.0, 2.0],
            eye: [0.0; 3],
            height: 4.0,
            next: None,
        };
        let mut canonical = vec![0.5; 9];
        canonical.push(f32::from_bits(0));
        canonical.extend([0.0; 9]);
        canonical.push(f32::from_bits(1 | CANON_REST_UNKNOWN));
        let aovs = surface_aovs(&raster, Some(&canonical), &vis, size, &camera);
        let mut seen = [false; 2];
        for (x, y) in (0..4).flat_map(|y| (0..4).map(move |x| (x, y))) {
            let pixel = aovs.at(x, y);
            let triangle = pixel.triangle.expect("every pixel is covered");
            seen[triangle as usize] = true;
            assert_eq!(pixel.primitive, Some(triangle));
            match pixel.canonical {
                Some(at) => assert!(triangle == 0 && at.iter().all(|v| (v - 0.5).abs() < 1e-6)),
                None => assert_eq!(triangle, 1, "at {x} {y}"),
            }
        }
        assert_eq!(seen, [true; 2]);
        assert_eq!(
            surface_aovs(&raster, Some(&[]), &vis, size, &camera),
            surface_aovs(&raster, None, &vis, size, &camera)
        );
    }
}
