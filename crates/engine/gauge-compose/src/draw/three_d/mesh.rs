//! A clip whose picture is a mesh: a thing with more than one side, for a guide.
//!
//! A clip in depth is a plane, or with a `depth` its outline pushed straight back, and each output
//! pixel's ray meets it where the plane says. That does not do for a mesh, which wants triangles
//! and a depth for each pixel. So a mesh is rasterised, without materials: triangles are cut where they
//! come nearer than the camera sees, put on the screen, and scanned with edge functions (pixel
//! centers, the top and left edges a triangle's own), keeping at each place the nearest, with
//! weights that are right in perspective. What comes of it is what a plane's rays give, a picture
//! and how far along the camera's way each pixel is, so that a mesh goes down among the other
//! clips in depth, and into the ids and depth passes, as they do.
//!
//! A part in one flat color is lit by the scene's lights by the way each place faces. A part
//! with colors of its own, a picture its file lays over it or a color at each corner, is drawn in
//! them as they are, with no light: they are what the thing is, and a set rebuilt from a shot
//! has the shot's light in them already. Its triangles are drawn on the CPU, and where the
//! rest of a frame is the GPU's the picture and how far off it is are handed over to be laid
//! with it (`Drawing::gpu_crossing`), but for a frame whose lights cast shadows or shine
//! from a picture.
//!
//! Its clip's masks, effects, and wipe are done to that picture, the mesh as the camera sees
//! it on the canvas (`Drawing::mesh`), there being no flat picture of it before that.
//!
//! It stands in a light's way as a clip in depth does ([`Standing`]): a ray from a place to a
//! light is stopped by the first of its triangles it meets, found through a tree of boxes
//! about them, and not by the mesh the place is on. The meshes of a scene are in such a tree
//! themselves ([`InTheWay`]), so that a ray asks the few it comes to. A light with a size
//! sends many rays from each place, and a mesh is asked for them only where one of its
//! triangles is between the four rays around the light ([`Beam`]): a place in plain light
//! walks the trees once and sends no ray.
//!
//! It is an inline procedural `geo` DAG ([`gauge_geom::graph::GeoGraphSpec`]), an external asset
//! (`file` `.glb`/`.gltf`/`.usda`/`.gvdb`), or one of the 5 procedural mesh seeds (`box`,
//! `grid`, `sphere`, `tube`, `line`) generated through [`gauge_geom::sop`].
//!
//! A mesh stands where its clip's 2D geometry puts the middle of the frame, turned and pushed back
//! by `z`, `rotate_x`, and `rotate_y` as a plane is. Its own space runs x right, y down, and z away
//! from the viewer, in frame heights.

use super::texture::Wrap;
pub(in crate::draw) mod indirect;

use super::*;
use indirect::{LightPart, Spread};

/// How many places across and down a pixel are read, for an edge that is not jagged.
const SAMPLES: usize = 2;
/// No triangle.
const NONE: u32 = u32::MAX;
/// How many rows of the places read one core scans at a time.
const BAND: usize = 16;

/// Triangles, with the way each corner faces, in runs of one color.
pub(in crate::draw) struct Mesh {
    points: Vec<Vector>,
    normals: Vec<Vector>,
    /// Per-vertex `[u, v]` coordinates in `[0, 1]²` for procedural meshes (`file.is_none()`).
    uvs: Vec<[f32; 2]>,
    triangles: Vec<[u32; 3]>,
    parts: Vec<Part>,
    /// The file it was read from, which has its parts' pictures and its corners' colors and
    /// places on them, corner for corner.
    file: Option<Arc<super::gltf::Read>>,
    /// True for open procedural surfaces (`kind=grid`) that never enclose a convex solid volume.
    open_sheet: bool,
}

/// A run of triangles of one material.
#[derive(Debug, PartialEq)]
struct Part {
    /// The triangle after its last.
    end: usize,
    /// Its color, in linear light.
    color: [f32; 3],
    /// Linear base-color alpha factor (`baseColorFactor[3]`, default `1.0`).
    alpha: f32,
    /// glTF 2.0 `alphaMode` (`OPAQUE`, `MASK`, or `BLEND`).
    alpha_mode: super::gltf::AlphaMode,
    /// glTF 2.0 `alphaCutoff` used when `alpha_mode == AlphaMode::Mask` (default `0.5`).
    alpha_cutoff: f32,
    /// The picture laid over it: which of its file's, and what it does past its edges.
    texture: Option<(usize, [Wrap; 2])>,
    /// Linear tangent-space normal map `(tex_idx, wrap, scale)`.
    normal_texture: Option<(usize, [Wrap; 2], f32)>,
    /// Linear metallic-roughness map `(tex_idx, wrap)` (`G = roughness`, `B = metallic`).
    metallic_roughness_texture: Option<(usize, [Wrap; 2])>,
    /// sRGB emissive map `(tex_idx, wrap)` multiplying `emissive` factor.
    emissive_texture: Option<(usize, [Wrap; 2])>,
    /// Linear occlusion map `(tex_idx, wrap, strength)` (`R = occlusion`, indirect lights only).
    occlusion_texture: Option<(usize, [Wrap; 2], f32)>,
    /// Whether it carries per-vertex colors and/or a baseColor texture.
    has_albedo: bool,
    /// Whether this part's `COLOR_0` attribute carries non-opaque vertex alpha.
    has_vertex_alpha: bool,
    /// Explicit glTF `metallicFactor`, if authored.
    metallic: Option<f32>,
    /// Explicit glTF `roughnessFactor`, if authored.
    roughness: Option<f32>,
    /// Explicit glTF `emissiveFactor` RGB in linear light, if non-zero.
    emissive: Option<[f32; 3]>,
    /// Explicit glTF `doubleSided` (`Some(false)` enables back-face culling).
    double_sided: Option<bool>,
    /// `true` when glTF `KHR_materials_unlit` is present.
    unlit_ext: bool,
    /// Declarative clip-level `unlit=auto|true|false` override (`Some(true)` forces 1:1 unlit
    /// footage, `Some(false)` forces Cook–Torrance PBR without rewriting the glTF).
    unlit_override: Option<bool>,
    /// The specular picture its file carries with it ([`Mesh::specular_at`]).
    specular: Option<super::gltf::SpecularMap>,
}

impl Part {
    #[inline]
    fn has_pbr_maps(&self) -> bool {
        self.normal_texture.is_some()
            || self.metallic_roughness_texture.is_some()
            || self.emissive_texture.is_some()
            || self.occlusion_texture.is_some()
    }

    #[inline]
    fn has_any_texture(&self) -> bool {
        self.texture.is_some() || self.has_pbr_maps() || self.specular.is_some()
    }

    #[inline]
    fn needs_uv_stream(&self) -> bool {
        self.has_albedo || self.has_pbr_maps()
    }

    #[inline]
    fn primary_texture(&self) -> Option<usize> {
        self.texture
            .map(|(t, _)| t)
            .or_else(|| self.normal_texture.map(|(t, _, _)| t))
            .or_else(|| self.metallic_roughness_texture.map(|(t, _)| t))
            .or_else(|| self.emissive_texture.map(|(t, _)| t))
            .or_else(|| self.occlusion_texture.map(|(t, _, _)| t))
    }

    #[inline]
    fn has_part_override(&self) -> bool {
        self.metallic.is_some()
            || self.roughness.is_some()
            || self.emissive.is_some()
            || self.has_pbr_maps()
    }

    /// Backward-compatible unlit rule with declarative `unlit=auto|true|false` override:
    /// - `unlit=true` always forces 1:1 unlit albedo (no lighting).
    /// - `unlit=false` always enables relightable Cook–Torrance PBR (even on `KHR_materials_unlit`).
    /// - `unlit=auto` (`None`):
    ///   - `KHR_materials_unlit` is unlit (1:1 albedo / baked scans).
    ///   - Legacy textured/vertex-colored glTFs with NO explicit PBR factors or PBR maps on a
    ///     legacy clip remain unlit (preserving baked scans and existing tests).
    ///   - Any glTF authoring `metallicFactor`/`roughnessFactor`/`emissiveFactor` or extended PBR
    ///     maps (`normal`/`metallicRoughness`/`emissive`/`occlusion`), or any clip with explicit
    ///     PBR/cel props, shades through Cook–Torrance GGX PBR.
    #[inline]
    fn is_unlit(&self, clip_mat: Material) -> bool {
        match self.unlit_override {
            Some(forced) => forced,
            None => {
                self.unlit_ext
                    || (self.has_albedo && !self.has_part_override() && clip_mat.is_legacy())
            }
        }
    }

    /// Resolve final per-part PBR material combining glTF factors with clip-level overrides.
    #[inline]
    fn resolved_material(&self, clip_mat: Material) -> PartMaterial {
        let roughness = if clip_mat.roughness < 0.9999 {
            clip_mat.roughness
        } else {
            self.roughness.unwrap_or(1.0)
        };
        // Per glTF 2.0 §3.9.2, omitted `metallicFactor` defaults to 1.0 when a
        // `metallicRoughnessTexture` supplies per-texel metalness in B, while preserving Gauge's
        // legacy dielectric 0.0 default for untextured materials.
        let metallic = if clip_mat.metallic > 0.0001 {
            clip_mat.metallic
        } else {
            self.metallic
                .unwrap_or(if self.metallic_roughness_texture.is_some() {
                    1.0
                } else {
                    0.0
                })
        };
        PartMaterial {
            roughness,
            metallic,
            clip_emissive: clip_mat.emissive,
            cel_bands: clip_mat.cel_bands,
            emissive_rgb: self.emissive.unwrap_or([0.0; 3]),
            occlusion: 1.0,
            explicit_pbr: self.has_part_override()
                || !clip_mat.is_legacy()
                || self.unlit_override == Some(false),
            single_sided: self.double_sided == Some(false),
        }
    }
}

/// What a mesh is drawn as.
pub(in crate::draw) enum Shade<'a> {
    /// Its colors, lit as the clip `0` is.
    Lit(&'a Id),
    /// One color all over, as an ids pass has it, with a hard edge.
    Flat([f32; 3]),
    /// As grey as it is near, as a depth pass has it.
    Near,
    /// Colored by the way each place faces, as a normals pass has it.
    Facing,
    /// Untextured neutral grey studio-shaded clay pass.
    Clay,
    /// Domain-invariant symbolic RGB cue pass: identity color modulated by facing + rim.
    Cue([f32; 3]),
    /// Colored by how far each place goes on the screen in a frame, as a motion pass has it,
    /// normalized by a frame `0` tall.
    Moving(f64),
}

impl Mesh {
    fn new() -> Self {
        Self {
            points: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            triangles: Vec::new(),
            parts: Vec::new(),
            file: None,
            open_sheet: false,
        }
    }

    /// Convert a right-handed Y-up [`gauge_geom::geo::GeoTable`] into a render-ready [`Mesh`] in
    /// Gauge's Y-down / Z-away frame (exact 180° X rotation, preserving outward winding).
    ///
    /// Curve-only geometries (e.g. `kind=line`) are swept with a thin closed circular profile
    /// through [`gauge_geom::sop::sweep`] so 1D curves rasterize cleanly across all passes.
    pub(super) fn from_geo_table(
        geo: &gauge_geom::geo::GeoTable,
        color: [f32; 3],
        unlit_override: Option<bool>,
        open_sheet: bool,
    ) -> Self {
        let render_geo_owned;
        let render_geo = if geo.polygon_count() == 0 && geo.prim_count() > 0 {
            let span = geo
                .bounds()
                .map(|(lo, hi)| {
                    (hi[0] - lo[0])
                        .abs()
                        .max((hi[1] - lo[1]).abs())
                        .max((hi[2] - lo[2]).abs())
                })
                .unwrap_or(0.25);
            let r = (span * 0.03).clamp(0.002, 0.05);
            match gauge_geom::sop::seed_line([0.0; 3], [0.0; 3], 6, true, Some(r))
                .and_then(|profile| gauge_geom::sop::sweep(geo, &profile, 0.0, 1.0, 1.0, true))
            {
                Ok(swept) => {
                    render_geo_owned = swept;
                    &render_geo_owned
                }
                Err(_) => geo,
            }
        } else {
            geo
        };

        let Ok(indexed) = render_geo.to_indexed_triangles() else {
            return Self::new();
        };
        let mut mesh = Self::new();
        mesh.open_sheet = open_sheet;
        mesh.points = indexed
            .positions
            .into_iter()
            .map(|[x, y, z]| [x, -y, -z])
            .collect();
        mesh.normals = indexed
            .normals
            .into_iter()
            .map(|[nx, ny, nz]| unit([nx, -ny, -nz]))
            .collect();
        mesh.uvs = indexed
            .uvs
            .into_iter()
            .map(|[u, v]| [u as f32, v as f32])
            .collect();
        mesh.triangles = indexed.indices.as_chunks::<3>().0.to_vec();
        let mut out = mesh.finished(color);
        if let Some(forced) = unlit_override {
            for part in &mut out.parts {
                part.unlit_override = Some(forced);
            }
        }
        out
    }

    /// Build one of the 5 canonical atomic seeds (`box`, `grid`, `sphere`, `tube`, `line`) via
    /// [`gauge_geom::sop`] scaled to `size` (`[width, height, length]`).
    #[cfg(test)]
    fn atomic_seed_geo(kind: &str, [w, h, l]: Vector) -> (gauge_geom::geo::GeoTable, bool) {
        let degenerate = w <= 0.0 || h <= 0.0 || l <= 0.0;
        let sx = w.max(1e-6);
        let sy = h.max(1e-6);
        let sz = l.max(1e-6);
        match kind {
            "grid" => {
                // 16x16 subdivided planar grid oriented to face camera (-Z in Gauge frame).
                let geo = gauge_geom::sop::seed_grid(sx, sy, 16, 16)
                    .and_then(|g| {
                        gauge_geom::sop::transform(&g, [0.0; 3], [90.0, 0.0, 0.0], [1.0; 3])
                    })
                    .unwrap_or_default();
                (geo, true)
            }
            "sphere" => {
                let geo = gauge_geom::sop::seed_sphere(0.5, 3)
                    .and_then(|g| gauge_geom::sop::transform(&g, [0.0; 3], [0.0; 3], [sx, sy, sz]))
                    .unwrap_or_default();
                (geo, degenerate)
            }
            "tube" => {
                let geo = gauge_geom::sop::seed_tube(0.5, 0.5, 1.0, 32, 1, true)
                    .and_then(|g| gauge_geom::sop::transform(&g, [0.0; 3], [0.0; 3], [sx, sy, sz]))
                    .unwrap_or_default();
                (geo, degenerate)
            }
            "line" => {
                let (start, end) = if sx >= sy {
                    ([-sx * 0.5, 0.0, 0.0], [sx * 0.5, 0.0, 0.0])
                } else {
                    ([0.0, -sy * 0.5, 0.0], [0.0, sy * 0.5, 0.0])
                };
                let geo =
                    gauge_geom::sop::seed_line(start, end, 16, false, None).unwrap_or_default();
                (geo, false)
            }
            _ => {
                let geo = gauge_geom::sop::seed_box([sx, sy, sz], [1, 1, 1]).unwrap_or_default();
                (geo, degenerate)
            }
        }
    }

    fn finished(mut self, color: [f32; 3]) -> Self {
        self.parts.push(Part {
            end: self.triangles.len(),
            color,
            alpha: 1.0,
            alpha_mode: super::gltf::AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            emissive_texture: None,
            occlusion_texture: None,
            has_albedo: false,
            has_vertex_alpha: false,
            metallic: None,
            roughness: None,
            emissive: None,
            double_sided: None,
            unlit_ext: false,
            unlit_override: None,
            specular: None,
        });
        self
    }

    pub(super) fn from_gltf_parts(
        read: &Arc<super::gltf::Read>,
        points: Vec<Vector>,
        normals: Vec<Vector>,
        color: [f32; 3],
        unlit_override: Option<bool>,
    ) -> Self {
        Self {
            points,
            normals,
            // Borrow `read.uvs` and `read.triangles` with zero per-frame allocation/clone.
            uvs: Vec::new(),
            triangles: Vec::new(),
            parts: read
                .parts
                .iter()
                .map(|part| Part {
                    end: part.end,
                    // A picture or a corner's colors with no material are as they are.
                    color: part
                        .color
                        .unwrap_or(if part.texture.is_some() || part.colored {
                            [1.0; 3]
                        } else {
                            color
                        }),
                    alpha: part.alpha,
                    alpha_mode: part.alpha_mode,
                    alpha_cutoff: part.alpha_cutoff,
                    texture: part.texture,
                    normal_texture: part.normal_texture,
                    metallic_roughness_texture: part.metallic_roughness_texture,
                    emissive_texture: part.emissive_texture,
                    occlusion_texture: part.occlusion_texture,
                    has_albedo: part.texture.is_some() || part.colored,
                    has_vertex_alpha: part.has_vertex_alpha,
                    metallic: part.metallic,
                    roughness: part.roughness,
                    emissive: part.emissive,
                    double_sided: part.double_sided,
                    unlit_ext: part.unlit,
                    unlit_override,
                    specular: part.specular,
                })
                .collect(),
            file: Some(read.clone()),
            open_sheet: false,
        }
    }

    /// What was read of a file, about the middle of the box it fills at rest and `height` tall
    /// there, with `color` where a part has no material: at rest, or posed under [`super::gltf::PoseControl`].
    pub(super) fn fitted(
        read: &Arc<super::gltf::Read>,
        height: f64,
        color: [f32; 3],
        ctrl: Option<&super::gltf::PoseControl>,
        unlit_override: Option<bool>,
    ) -> Self {
        let (middle, _, tall) = fit(read);
        let (mut points, normals) = ctrl.map_or_else(
            || (read.points.clone(), read.normals.clone()),
            |c| read.posed_controlled(c),
        );
        let scale = height / tall;
        points
            .iter_mut()
            .for_each(|p| *p = times(minus(*p, middle), scale));
        Self::from_gltf_parts(read, points, normals, color, unlit_override)
    }

    /// Whether its surface closes round it: a file's mesh none of whose edges is open, or a
    /// procedural solid mesh (all seeds except open `grid`), unless degenerate along an axis.
    pub(super) fn closed(&self) -> bool {
        if self.open_sheet {
            return false;
        }
        match &self.file {
            Some(read) => read.closed(),
            None => (0..3).all(|axis| {
                let along = self.points.iter().map(|point| point[axis]);
                along.clone().fold(f64::NEG_INFINITY, f64::max)
                    > along.fold(f64::INFINITY, f64::min)
            }),
        }
    }

    pub(super) fn is_convex_primitive(&self) -> bool {
        self.file.is_none() && !self.open_sheet
    }

    /// Triangle index slice, borrowing `file.triangles` without cloning when backed by a glTF.
    #[inline]
    pub(super) fn tris(&self) -> &[[u32; 3]] {
        self.file
            .as_deref()
            .map_or(self.triangles.as_slice(), |file| file.triangles.as_slice())
    }

    /// Seed per-vertex `(base_color_rgba, roughness, metallic, uv)` attributes from each vertex's
    /// owning [`Part`] and resolved PBR material for [`super::surface::evaluate_mesh_surface`].
    pub(super) fn surface_vertex_seeds(
        &self,
        clip_mat: Material,
    ) -> Vec<([f32; 4], f32, f32, [f32; 2])> {
        let n = self.points.len();
        let mut seeds = Vec::with_capacity(n);
        for v in 0..n {
            let uv = self
                .file
                .as_ref()
                .and_then(|f| f.uvs.get(v).copied())
                .or_else(|| self.uvs.get(v).copied())
                .unwrap_or([0.0, 0.0]);
            seeds.push((
                [1.0, 1.0, 1.0, 1.0],
                clip_mat.roughness,
                clip_mat.metallic,
                uv,
            ));
        }
        let mut assigned = vec![false; n];
        let tris = self.tris();
        let mut start = 0usize;
        for part in &self.parts {
            let end = part.end.min(tris.len());
            let pm = part.resolved_material(clip_mat);
            for tri in &tris[start..end] {
                for &vi in tri {
                    let v = vi as usize;
                    if v < n && !assigned[v] {
                        assigned[v] = true;
                        let vc = self
                            .file
                            .as_ref()
                            .and_then(|f| f.colors.get(v).copied())
                            .unwrap_or([1.0; 3]);
                        let va = if part.has_vertex_alpha {
                            self.file
                                .as_ref()
                                .and_then(|f| f.alphas.get(v).copied())
                                .unwrap_or(1.0)
                        } else {
                            1.0
                        };
                        seeds[v].0 = [
                            part.color[0] * vc[0],
                            part.color[1] * vc[1],
                            part.color[2] * vc[2],
                            (part.alpha * va).clamp(0.0, 1.0),
                        ];
                        seeds[v].1 = pm.roughness;
                        seeds[v].2 = pm.metallic;
                    }
                }
            }
            start = end;
        }
        seeds
    }

    fn part_index_of(&self, triangle: usize) -> Option<usize> {
        let part = self.parts.partition_point(|part| part.end <= triangle);
        (part < self.parts.len()).then_some(part)
    }

    fn part_of(&self, triangle: usize) -> Option<&Part> {
        self.part_index_of(triangle).map(|i| &self.parts[i])
    }

    /// Interpolated per-vertex `KernelDomain::Surface` linear RGB color at barycentric `shares`
    /// of `triangle`, multiplied by `part`'s baseColor texture when present (matching GPU
    /// `depth.wgsl` `shade_pbr` interpolation).
    fn surface_color(
        &self,
        part: &Part,
        triangle: usize,
        shares: [f64; 3],
        (ahead, screen, sizes): (f32, Option<&OnScreen>, &[f32]),
        surface_colors: &[[f32; 3]],
    ) -> [f32; 3] {
        let corners = self.tris()[triangle];
        let mut color = [0.0f32; 3];
        for (corner, share) in corners.iter().zip(shares) {
            let vc = surface_colors[*corner as usize];
            let s = share as f32;
            color[0] += vc[0] * s;
            color[1] += vc[1] * s;
            color[2] += vc[2] * s;
        }
        if let (Some(file), Some((texture, wrap))) = (&self.file, part.texture) {
            let places = self.places(triangle);
            let place = [0, 1].map(|axis| {
                (0..3)
                    .map(|corner| shares[corner] * places[corner][axis])
                    .sum::<f64>()
            });
            let tex = &file.textures[texture];
            let size = screen
                .and_then(|tri| analytical_mip_lod(tri, places, place, ahead, tex.size()))
                .unwrap_or_else(|| sizes.get(triangle).copied().unwrap_or(0.0));
            let read = tex.at(place, size, wrap);
            for (c, r) in color.iter_mut().zip(read) {
                *c *= r;
            }
        }
        color
    }

    /// The color of `part` where its `triangle` is `shares` of each of its corners: its picture
    /// there, at the analytical per-pixel mip LOD (falling back to `sizes[triangle]` when
    /// degenerate), times its corners' colors and its own.
    fn own_color(
        &self,
        part: &Part,
        triangle: usize,
        shares: [f64; 3],
        ahead: f32,
        screen: Option<&OnScreen>,
        sizes: &[f32],
    ) -> [f32; 3] {
        let Some(file) = &self.file else {
            return part.color;
        };
        let mut color = part.color;
        let corners = self.tris()[triangle];
        for (channel, color) in color.iter_mut().enumerate() {
            *color *= corners
                .iter()
                .zip(shares)
                .map(|(corner, share)| file.colors[*corner as usize][channel] * share as f32)
                .sum::<f32>();
        }
        if let Some((texture, wrap)) = part.texture {
            let places = self.places(triangle);
            let place = [0, 1].map(|axis| {
                (0..3)
                    .map(|corner| shares[corner] * places[corner][axis])
                    .sum::<f64>()
            });
            let tex = &file.textures[texture];
            let size = screen
                .and_then(|tri| analytical_mip_lod(tri, places, place, ahead, tex.size()))
                .unwrap_or_else(|| sizes.get(triangle).copied().unwrap_or(0.0));
            let read = tex.at(place, size, wrap);
            for (color, read) in color.iter_mut().zip(read) {
                *color *= read;
            }
        }
        color
    }

    /// Effective linear alpha `[0, 1]` at barycentric `shares` of `triangle`:
    /// `baseColorFactor[3] * COLOR_0.a * baseColorTexture.a`.
    fn alpha_at(
        &self,
        part: &Part,
        triangle: usize,
        shares: [f64; 3],
        ahead: f32,
        screen: Option<&OnScreen>,
        sizes: &[f32],
    ) -> f32 {
        let mut alpha = part.alpha;
        if let Some(file) = &self.file {
            if part.has_vertex_alpha && !file.alphas.is_empty() {
                let corners = self.tris()[triangle];
                let va: f32 = corners
                    .iter()
                    .zip(shares)
                    .map(|(corner, share)| file.alphas[*corner as usize] * share as f32)
                    .sum();
                alpha *= va.clamp(0.0, 1.0);
            }
            if let Some((texture, wrap)) = part.texture {
                let places = self.places(triangle);
                let place = [0, 1].map(|axis| {
                    (0..3)
                        .map(|corner| shares[corner] * places[corner][axis])
                        .sum::<f64>()
                });
                let tex = &file.textures[texture];
                let size = screen
                    .and_then(|tri| analytical_mip_lod(tri, places, place, ahead, tex.size()))
                    .unwrap_or_else(|| sizes.get(triangle).copied().unwrap_or(0.0));
                alpha *= tex.at_rgba(place, size, wrap)[3];
            }
        }
        if alpha.is_finite() {
            alpha.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Sample an extended glTF 2.0 texture at interpolated UV `place` with analytical LOD.
    fn sample_lod(
        &self,
        texture: usize,
        places: [[f64; 2]; 3],
        place: [f64; 2],
        ahead: f32,
        screen: Option<&OnScreen>,
        fallback_lod: f32,
    ) -> Option<(&super::texture::Texture, f32)> {
        let tex = self.file.as_ref()?.textures.get(texture)?;
        let size = screen
            .and_then(|tri| analytical_mip_lod(tri, places, place, ahead, tex.size()))
            .unwrap_or(fallback_lod);
        Some((tex, size))
    }

    /// Where on its part's picture each corner of `triangle` is.
    fn places(&self, triangle: usize) -> [[f64; 2]; 3] {
        self.tris()[triangle].map(|corner| match &self.file {
            Some(file) => file.uvs[corner as usize].map(f64::from),
            None => self
                .uvs
                .get(corner as usize)
                .copied()
                .unwrap_or([0.0; 2])
                .map(f64::from),
        })
    }
}

/// Perturb unit world shading normal `n` using a glTF 2.0 §3.9.3 tangent-space normal map
/// (OpenGL convention: `+X = +dp/du`, `+Y = -dp/dv` since image `v` increases downward).
/// Matches GPU `apply_normal_map` in `depth.wgsl`, including mirrored UVs and flipped
/// double-sided backfaces.
fn perturb_normal(
    n: Vector,
    p: [Vector; 3],
    uv: [[f64; 2]; 3],
    map_rgb: [f32; 3],
    scale: f32,
) -> Vector {
    let e1 = minus(p[1], p[0]);
    let e2 = minus(p[2], p[0]);
    let du1 = uv[1][0] - uv[0][0];
    let dv1 = uv[1][1] - uv[0][1];
    let du2 = uv[2][0] - uv[0][0];
    let dv2 = uv[2][1] - uv[0][1];
    let det = du1 * dv2 - du2 * dv1;
    if !det.is_finite() || det.abs() <= 1e-12 {
        return n;
    }
    let det_sign = if det > 0.0 { 1.0 } else { -1.0 };
    let dp_du = times(minus(times(e1, dv2), times(e2, dv1)), det_sign);
    let dp_dv = times(minus(times(e2, du1), times(e1, du2)), det_sign);
    let t_raw = minus(dp_du, times(n, dot(n, dp_du)));
    let t_len = dot(t_raw, t_raw).sqrt();
    if !t_len.is_finite() || t_len <= 1e-8 {
        return n;
    }
    let t = times(t_raw, 1.0 / t_len);
    let b_ref = cross(n, t);
    let b_sign = if dot(b_ref, times(dp_dv, -1.0)) < 0.0 {
        -1.0
    } else {
        1.0
    };
    let b = times(b_ref, b_sign);
    let mx = (f64::from(map_rgb[0]) * 2.0 - 1.0) * f64::from(scale);
    let my = (f64::from(map_rgb[1]) * 2.0 - 1.0) * f64::from(scale);
    let mz = f64::from(map_rgb[2]) * 2.0 - 1.0;
    let peak = mx.abs().max(my.abs()).max(mz.abs());
    if !peak.is_finite() || peak <= 1e-8 {
        return n;
    }
    let inv_peak = 1.0 / peak;
    let perturbed = add(
        add(times(t, mx * inv_peak), times(b, my * inv_peak)),
        times(n, mz * inv_peak),
    );
    let p_len = dot(perturbed, perturbed).sqrt();
    if p_len.is_finite() && p_len > 1e-8 {
        times(perturbed, 1.0 / p_len)
    } else {
        n
    }
}

/// A mesh as one draw of it sees it, for the specular pictures its file carries with its parts
/// ([`super::gltf::SpecularMap`]): its corners and the ways they face in the world, where the
/// eye is there, and the size of its own picture each triangle reads (`sizes`, as
/// [`Mesh::own_color`] has them).
struct BakedSpecular<'a> {
    mesh: &'a Mesh,
    points: &'a [Vector],
    normals: &'a [Vector],
    eye: Vector,
    sizes: &'a [f32],
}

impl BakedSpecular<'_> {
    /// The light the specular picture of `part` sends the eye from where its `triangle` is
    /// `shares` of each of its corners: `gain * S(uv) * max(n.h, 0)^exponent`, as its file says
    /// it, `h` halfway
    /// between the way to the eye and the lobe's way to its light, and `n` the way the place
    /// faces, turned toward the eye. None where the part has no such picture or the lobe sends
    /// nothing. It is the shot's own light: what draws the part adds it to the part's color
    /// after the scene's lights, and as it is where the part takes none (`depth.wgsl`'s
    /// `shade_pbr` does the same).
    ///
    /// The picture is read where the part's own is, at the size its own texels ask
    /// ([`analytical_mip_lod`]); where a triangle has no area on the screen to ask by, at the
    /// size the part's own picture is read at, the two taken to be one size.
    fn at(
        &self,
        part: &Part,
        triangle: usize,
        shares: [f64; 3],
        ahead: f32,
        screen: Option<&OnScreen>,
    ) -> Option<[f32; 3]> {
        let specular = part.specular?;
        let picture = self.mesh.file.as_ref()?.textures.get(specular.texture)?;
        let corners = self.mesh.tris()[triangle];
        let mixed = |all: &[Vector]| {
            let mut sum = [0.0; 3];
            for (corner, share) in corners.iter().zip(shares) {
                sum = add(sum, times(all[*corner as usize], share));
            }
            sum
        };
        let toward_eye = unit(minus(self.eye, mixed(self.points)));
        let mut facing = unit(mixed(self.normals));
        if dot(facing, toward_eye) < 0.0 {
            facing = times(facing, -1.0);
        }
        let halfway = add(toward_eye, specular.dir_world);
        let length = dot(halfway, halfway).sqrt();
        if length <= 1e-9 {
            return None;
        }
        let toward_half = (dot(facing, halfway) / length).max(0.0);
        let lobe = (toward_half.powf(specular.exponent) * specular.gain) as f32;
        if lobe <= 0.0 {
            return None;
        }
        let places = self.mesh.places(triangle);
        let place = [0, 1].map(|axis| {
            (0..3)
                .map(|corner| shares[corner] * places[corner][axis])
                .sum::<f64>()
        });
        let size = screen
            .and_then(|tri| analytical_mip_lod(tri, places, place, ahead, picture.size()))
            .unwrap_or_else(|| self.sizes.get(triangle).copied().unwrap_or(0.0));
        Some(
            picture
                .at(place, size, specular.wrap)
                .map(|channel| channel * lobe),
        )
    }
}

/// `color`, and the baked specular light of the place with it, where it has any.
fn with_baked(color: [f32; 3], baked: Option<[f32; 3]>) -> [f32; 3] {
    match baked {
        Some(more) => [0, 1, 2].map(|channel| color[channel] + more[channel]),
        None => color,
    }
}

/// The box a file's mesh fills at rest: its middle, its size, and how tall it is taken to be.
pub(super) fn fit(read: &super::gltf::Read) -> (Vector, Vector, f64) {
    read.fit_bounds()
}

/// The declarative skin/cage handle overrides of a `handles` text, as the model reads one
/// ([`gauge_model::handles::read`]: `index_or_name:dx,dy,dz[,rx,ry,rz]`, space- or
/// semicolon-separated, a keyframed one blended to its time before it comes here), from Gauge
/// frame-height units into glTF local coordinates:
/// - Translation `(dx, dy, dz)` is scaled by `inv_scale = tall / height` and conjugated `[dx, -dy, -dz]`.
/// - Rotation `(rx, ry, rz)` (Gauge YXZ Euler degrees) is conjugated via `C * R * C` into glTF
///   Y-up quaternion `[qx, -qy, -qz, qw]`.
pub(super) fn parse_handles(text: &str, inv_scale: f64) -> Vec<super::gltf::HandleOverride> {
    gauge_model::handles::read(text)
        .into_iter()
        .map(|handle| {
            let [dx, dy, dz] = handle.by;
            let delta_rot = match handle.turn {
                Some([rx, ry, rz]) => gauge_geom::lie::Quat::from_euler_yxz_deg(rx, ry, rz)
                    .conjugate_gltf_world()
                    .to_xyzw(),
                None => [0.0, 0.0, 0.0, 1.0],
            };
            super::gltf::HandleOverride {
                target: handle.target,
                delta_trans: gauge_geom::space::flip_yz([
                    dx * inv_scale,
                    dy * inv_scale,
                    dz * inv_scale,
                ]),
                delta_rot,
            }
        })
        .collect()
}

/// What a file holds, read once for as long as the file is what it was.
pub(super) fn loaded(path: &str) -> std::result::Result<Arc<super::gltf::Read>, String> {
    type Kept = (u64, Option<std::time::SystemTime>, Arc<super::gltf::Read>);
    static FILES: std::sync::Mutex<Vec<(String, Kept)>> = std::sync::Mutex::new(Vec::new());
    let file = std::fs::metadata(path).map_err(|error| error.to_string())?;
    let now = (file.len(), file.modified().ok());
    {
        let files = FILES
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((_, (length, modified, read))) = files.iter().find(|(kept, _)| kept == path)
            && (*length, *modified) == now
        {
            return Ok(read.clone());
        }
    }
    let read = Arc::new(super::gltf::read(std::path::Path::new(path))?);
    let mut files = FILES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((_, (length, modified, existing))) = files.iter().find(|(kept, _)| kept == path)
        && (*length, *modified) == now
    {
        return Ok(existing.clone());
    }
    files.retain(|(kept, _)| kept != path);
    files.push((path.to_owned(), (now.0, now.1, read.clone())));
    Ok(read)
}

/// A corner of a triangle cut by what the camera sees: where it is before the camera, and how much
/// of each of the triangle's own corners it is.
#[derive(Clone, Copy)]
struct Cut {
    seen: Vector,
    of: [f64; 3],
}

/// `corners`, less what of them is nearer than `near` along the camera's way.
fn cut_near(corners: &[Cut], near: f64) -> Vec<Cut> {
    let mut out = Vec::with_capacity(corners.len() + 1);
    for (index, a) in corners.iter().enumerate() {
        let b = &corners[(index + 1) % corners.len()];
        let (ahead_a, ahead_b) = (a.seen[2] - near, b.seen[2] - near);
        if ahead_a >= 0.0 {
            out.push(*a);
        }
        if (ahead_a >= 0.0) != (ahead_b >= 0.0) {
            let along = ahead_a / (ahead_a - ahead_b);
            let between = |a: f64, b: f64| a + (b - a) * along;
            out.push(Cut {
                seen: [0, 1, 2].map(|axis| between(a.seen[axis], b.seen[axis])),
                of: [0, 1, 2].map(|corner| between(a.of[corner], b.of[corner])),
            });
        }
    }
    out
}

/// A triangle on the screen: each corner's place among the places read, and what it is of the
/// triangle it was cut from.
type OnScreen = [(f64, f64, Cut); 3];

/// The places read that a triangle on the screen can be the nearest at, of `across` of them by
/// `down`: from the left, to the right, from the top, and to the bottom. None for one with
/// no area, which is nowhere.
fn reach(corners: &OnScreen, (across, down): (usize, usize)) -> Option<[usize; 4]> {
    let [(ax, ay, _), (bx, by, _), (cx, cy, _)] = *corners;
    let area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if area == 0.0 || !area.is_finite() {
        return None;
    }
    let reach = |least: f64, most: f64, size: usize| {
        let from = least.floor().max(0.0) as usize;
        let to = (most.ceil().max(0.0) as usize).min(size);
        (from, to)
    };
    let (left, right) = reach(ax.min(bx).min(cx), ax.max(bx).max(cx), across);
    let (top, bottom) = reach(ay.min(by).min(cy), ay.max(by).max(cy), down);
    Some([left, right, top, bottom])
}

/// Exact per-pixel perspective-correct screen-space UV Jacobian mipmap LOD matching
/// `gauge-gpu/src/raster_tex.wgsl::raster_lod` (`1 output pixel = SAMPLES = 2.0 subpixel units`).
fn analytical_mip_lod(
    screen: &OnScreen,
    tri_uvs: [[f64; 2]; 3],
    uv: [f64; 2],
    ahead: f32,
    tex_size: (usize, usize),
) -> Option<f32> {
    let [(ax, ay, a), (mut bx, mut by, mut b), (mut cx, mut cy, mut c)] = *screen;
    let mut area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if !area.is_finite() || area.abs() <= 1e-12 || ahead <= 0.0 {
        return None;
    }
    if area < 0.0 {
        std::mem::swap(&mut bx, &mut cx);
        std::mem::swap(&mut by, &mut cy);
        std::mem::swap(&mut b, &mut c);
        area = -area;
    }
    let mix_uv = |of: [f64; 3]| -> [f64; 2] {
        [
            tri_uvs[0][0] * of[0] + tri_uvs[1][0] * of[1] + tri_uvs[2][0] * of[2],
            tri_uvs[0][1] * of[0] + tri_uvs[1][1] * of[1] + tri_uvs[2][1] * of[2],
        ]
    };
    let uv0 = mix_uv(a.of);
    let uv1 = mix_uv(b.of);
    let uv2 = mix_uv(c.of);
    let iz0 = 1.0 / a.seen[2];
    let iz1 = 1.0 / b.seen[2];
    let iz2 = 1.0 / c.seen[2];
    let inv_s_px = (SAMPLES as f64 * f64::from(ahead)) / area;
    let du0 = [uv0[0] - uv[0], uv0[1] - uv[1]];
    let du1 = [uv1[0] - uv[0], uv1[1] - uv[1]];
    let du2 = [uv2[0] - uv[0], uv2[1] - uv[1]];
    let d0x = (by - cy) * iz0;
    let d1x = (cy - ay) * iz1;
    let d2x = (ay - by) * iz2;
    let duv_dx = [
        (du0[0] * d0x + du1[0] * d1x + du2[0] * d2x) * inv_s_px,
        (du0[1] * d0x + du1[1] * d1x + du2[1] * d2x) * inv_s_px,
    ];
    let d0y = (cx - bx) * iz0;
    let d1y = (ax - cx) * iz1;
    let d2y = (bx - ax) * iz2;
    let duv_dy = [
        (du0[0] * d0y + du1[0] * d1y + du2[0] * d2y) * inv_s_px,
        (du0[1] * d0y + du1[1] * d1y + du2[1] * d2y) * inv_s_px,
    ];
    let (tw, th) = (tex_size.0 as f64, tex_size.1 as f64);
    let len_x = (duv_dx[0] * tw).hypot(duv_dx[1] * th);
    let len_y = (duv_dy[0] * tw).hypot(duv_dy[1] * th);
    let rho = len_x.max(len_y);
    let lod = rho.max(1.0).log2() as f32;
    lod.is_finite().then_some(lod)
}

/// What is nearest at each place read: its triangle, how far ahead it is, and how much of the
/// triangle's first two corners it is. It holds only the places its triangles reach, whole
/// pixels of them: a mesh is seldom all over the frame, and nothing is nearest anywhere else.
struct Nearest {
    /// The places read it holds, of all there are: from `left` for `across`, and from `top`.
    left: usize,
    top: usize,
    across: usize,
    /// How many places are read across the frame and down it.
    frame: (usize, usize),
    triangle: Vec<u32>,
    /// Index into `on_screen` for exact per-pixel analytical UV derivatives (only allocated for
    /// textured meshes).
    screen_tri: Vec<u32>,
    ahead: Vec<f32>,
    of: Vec<[f32; 2]>,
}

impl Nearest {
    fn over_union(
        triangles: &[(u32, OnScreen)],
        extra: &[(u32, OnScreen)],
        (w, h): (usize, usize),
        track_screen_tri: bool,
    ) -> (Self, std::ops::Range<usize>, std::ops::Range<usize>) {
        let frame = (w * SAMPLES, h * SAMPLES);
        let mut reached: Option<[usize; 4]> = None;
        for (_, corners) in triangles.iter().chain(extra.iter()) {
            let Some([left, right, top, bottom]) = reach(corners, frame) else {
                continue;
            };
            reached = Some(match reached {
                Some([l, r, t, b]) => [l.min(left), r.max(right), t.min(top), b.max(bottom)],
                None => [left, right, top, bottom],
            });
        }
        // Out to whole pixels, so that each pixel it holds has every place read of it.
        let [left, right, top, bottom] = reached.unwrap_or([0; 4]);
        let columns = left / SAMPLES..right.div_ceil(SAMPLES).max(left / SAMPLES);
        let rows = top / SAMPLES..bottom.div_ceil(SAMPLES).max(top / SAMPLES);
        let (across, down) = (columns.len() * SAMPLES, rows.len() * SAMPLES);
        let nearest = Self {
            left: columns.start * SAMPLES,
            top: rows.start * SAMPLES,
            across,
            frame,
            triangle: vec![NONE; across * down],
            screen_tri: if track_screen_tri {
                vec![NONE; across * down]
            } else {
                Vec::new()
            },
            ahead: vec![f32::INFINITY; across * down],
            of: vec![[0.0; 2]; across * down],
        };
        (nearest, columns, rows)
    }

    /// Where the place read at (`x`, `y`) of the frame's is kept, which is one it holds.
    fn at(&self, x: usize, y: usize) -> usize {
        (y - self.top) * self.across + (x - self.left)
    }

    /// Each of `triangles` kept where it is the nearest yet, in their order: one as near as
    /// another that came before it leaves the place to that one. Its rows are scanned a band at
    /// a time, each band by one core, and a band takes the triangles that reach it in that same
    /// order, so every place is asked about the same triangles one after another as it would be
    /// were they scanned whole.
    fn take_all(&mut self, triangles: &[(u32, OnScreen)]) {
        self.take_all_with(triangles, |_, _, _, _| true);
    }

    /// Like [`Self::take_all`], retaining a candidate hit only when `accept(tri_idx, of, ahead, screen_idx)` holds.
    fn take_all_with<F>(&mut self, triangles: &[(u32, OnScreen)], accept: F)
    where
        F: Fn(u32, [f32; 2], f32, u32) -> bool + Sync,
    {
        let per_band = self.across * BAND;
        if per_band == 0 || self.triangle.is_empty() {
            return;
        }
        let bands = self.triangle.len().div_ceil(per_band);
        let mut reaching: Vec<Vec<u32>> = vec![Vec::new(); bands];
        for (which, (_, corners)) in triangles.iter().enumerate() {
            let Some([_, _, top, bottom]) = reach(corners, self.frame) else {
                continue;
            };
            if top < bottom {
                for band in &mut reaching[(top - self.top) / BAND..=(bottom - 1 - self.top) / BAND]
                {
                    band.push(which as u32);
                }
            }
        }
        let (left, top, across, frame) = (self.left, self.top, self.across, self.frame);
        let screen_chunks: Vec<Option<&mut [u32]>> = if self.screen_tri.is_empty() {
            (0..bands).map(|_| None).collect()
        } else {
            self.screen_tri.chunks_mut(per_band).map(Some).collect()
        };
        let accept = &accept;
        self.triangle
            .par_chunks_mut(per_band)
            .zip(self.ahead.par_chunks_mut(per_band))
            .zip(self.of.par_chunks_mut(per_band))
            .zip(screen_chunks.into_par_iter())
            .zip(reaching)
            .enumerate()
            .for_each(
                |(band, ((((triangle, ahead), of), screen_tri), reaching))| {
                    let from = top + band * BAND;
                    let mut band = Band {
                        left,
                        across,
                        rows: from..from + triangle.len() / across,
                        frame,
                        triangle,
                        screen_tri,
                        ahead,
                        of,
                    };
                    for which in reaching {
                        let (index, corners) = triangles[which as usize];
                        band.take_with(index, which, corners, accept);
                    }
                },
            );
    }

    /// Collect all translucent (`alphaMode=BLEND`) subsample hits strictly in front of the
    /// winning opaque/masked depth buffer, sorted deterministically back-to-front per subsample.
    fn collect_blend<F>(&self, triangles: &[(u32, OnScreen)], alpha_of: F) -> Vec<Vec<BlendHit>>
    where
        F: Fn(u32, [f32; 2], f32, u32) -> f32 + Sync,
    {
        let per_band = self.across * BAND;
        if triangles.is_empty() || per_band == 0 || self.triangle.is_empty() {
            return Vec::new();
        }
        let bands = self.triangle.len().div_ceil(per_band);
        let mut reaching: Vec<Vec<u32>> = vec![Vec::new(); bands];
        for (which, (_, corners)) in triangles.iter().enumerate() {
            let Some([_, _, top, bottom]) = reach(corners, self.frame) else {
                continue;
            };
            if top < bottom {
                for band in &mut reaching[(top - self.top) / BAND..=(bottom - 1 - self.top) / BAND]
                {
                    band.push(which as u32);
                }
            }
        }
        let (left, top, across, frame) = (self.left, self.top, self.across, self.frame);
        let mut lists: Vec<Vec<BlendHit>> = vec![Vec::new(); self.triangle.len()];
        let alpha_of = &alpha_of;
        lists
            .par_chunks_mut(per_band)
            .zip(self.ahead.par_chunks(per_band))
            .zip(reaching)
            .enumerate()
            .for_each(|(band, ((out_band, opaque_ahead), reaching))| {
                if reaching.is_empty() {
                    return;
                }
                let from = top + band * BAND;
                let rows = from..from + out_band.len() / across;
                for which in reaching {
                    let (index, corners) = triangles[which as usize];
                    let Some([t_left, t_right, t_top, t_bottom]) = reach(&corners, frame) else {
                        continue;
                    };
                    let (t_top, t_bottom) = (t_top.max(rows.start), t_bottom.min(rows.end));
                    let [(ax, ay, a), (bx, by, b), (cx, cy, c)] = corners;
                    let area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
                    let [(bx, by, b), (cx, cy, c)] = if area < 0.0 {
                        [(cx, cy, c), (bx, by, b)]
                    } else {
                        [(bx, by, b), (cx, cy, c)]
                    };
                    let area = area.abs();
                    let own = |(px, py): (f64, f64), (qx, qy): (f64, f64)| {
                        let (dx, dy) = (qx - px, qy - py);
                        dy < 0.0 || (dy == 0.0 && dx > 0.0)
                    };
                    let owns = [
                        own((bx, by), (cx, cy)),
                        own((cx, cy), (ax, ay)),
                        own((ax, ay), (bx, by)),
                    ];
                    let inverse = [1.0 / a.seen[2], 1.0 / b.seen[2], 1.0 / c.seen[2]];
                    for y in t_top..t_bottom {
                        let py = y as f64 + 0.5;
                        for x in t_left..t_right {
                            let px = x as f64 + 0.5;
                            let edges = [
                                (cx - bx) * (py - by) - (cy - by) * (px - bx),
                                (ax - cx) * (py - cy) - (ay - cy) * (px - cx),
                                (bx - ax) * (py - ay) - (by - ay) * (px - ax),
                            ];
                            let inside = edges
                                .iter()
                                .zip(owns)
                                .all(|(edge, own)| *edge > 0.0 || (*edge == 0.0 && own));
                            if !inside {
                                continue;
                            }
                            let shares =
                                [0, 1, 2].map(|corner| edges[corner] / area * inverse[corner]);
                            let sum = shares[0] + shares[1] + shares[2];
                            if sum <= 0.0 {
                                continue;
                            }
                            let ahead = (1.0 / sum) as f32;
                            let at = (y - rows.start) * across + (x - left);
                            if ahead >= opaque_ahead[at] {
                                continue;
                            }
                            let shares = shares.map(|share| share / sum);
                            let of = [0, 1].map(|corner| {
                                (shares[0] * a.of[corner]
                                    + shares[1] * b.of[corner]
                                    + shares[2] * c.of[corner])
                                    as f32
                            });
                            let alpha = alpha_of(index, of, ahead, which);
                            if !alpha.is_finite() || alpha <= 1e-4 {
                                continue;
                            }
                            out_band[at].push(BlendHit {
                                ahead,
                                triangle: index,
                                screen_idx: which,
                                of,
                                alpha,
                            });
                        }
                    }
                }
                for cell in out_band.iter_mut() {
                    if cell.len() > 1 {
                        cell.sort_by(|a, b| {
                            b.ahead
                                .total_cmp(&a.ahead)
                                .then_with(|| b.triangle.cmp(&a.triangle))
                        });
                    }
                }
            });
        lists
    }
}

/// One translucent (`alphaMode=BLEND`) subsample hit queued for back-to-front compositing.
#[derive(Clone, Copy)]
struct BlendHit {
    ahead: f32,
    triangle: u32,
    screen_idx: u32,
    of: [f32; 2],
    alpha: f32,
}

/// Some rows of what is nearest ([`Nearest`]), for one core to scan.
struct Band<'a> {
    left: usize,
    across: usize,
    /// The rows of the places read that it holds.
    rows: std::ops::Range<usize>,
    frame: (usize, usize),
    triangle: &'a mut [u32],
    screen_tri: Option<&'a mut [u32]>,
    ahead: &'a mut [f32],
    of: &'a mut [[f32; 2]],
}

impl Band<'_> {
    /// The triangle `corners` on the screen, each a place and how far ahead it is, kept where it is
    /// the nearest yet and satisfies `accept`, in the rows held here.
    fn take_with<F>(&mut self, index: u32, screen_idx: u32, corners: OnScreen, accept: &F)
    where
        F: Fn(u32, [f32; 2], f32, u32) -> bool,
    {
        let Some([left, right, top, bottom]) = reach(&corners, self.frame) else {
            return;
        };
        let (top, bottom) = (top.max(self.rows.start), bottom.min(self.rows.end));
        let [(ax, ay, a), (bx, by, b), (cx, cy, c)] = corners;
        let area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        // Wound one way round, so that inside is where every edge is positive.
        let [(bx, by, b), (cx, cy, c)] = if area < 0.0 {
            [(cx, cy, c), (bx, by, b)]
        } else {
            [(bx, by, b), (cx, cy, c)]
        };
        let area = area.abs();
        // An edge is a triangle's own when it is its top, or its left.
        let own = |(px, py): (f64, f64), (qx, qy): (f64, f64)| {
            let (dx, dy) = (qx - px, qy - py);
            dy < 0.0 || (dy == 0.0 && dx > 0.0)
        };
        let owns = [
            own((bx, by), (cx, cy)),
            own((cx, cy), (ax, ay)),
            own((ax, ay), (bx, by)),
        ];
        let inverse = [1.0 / a.seen[2], 1.0 / b.seen[2], 1.0 / c.seen[2]];
        for y in top..bottom {
            let py = y as f64 + 0.5;
            for x in left..right {
                let px = x as f64 + 0.5;
                let edges = [
                    (cx - bx) * (py - by) - (cy - by) * (px - bx),
                    (ax - cx) * (py - cy) - (ay - cy) * (px - cx),
                    (bx - ax) * (py - ay) - (by - ay) * (px - ax),
                ];
                let inside = edges
                    .iter()
                    .zip(owns)
                    .all(|(edge, own)| *edge > 0.0 || (*edge == 0.0 && own));
                if !inside {
                    continue;
                }
                // One over the distance goes evenly across the screen, and so do a corner's
                // shares over it.
                let shares = [0, 1, 2].map(|corner| edges[corner] / area * inverse[corner]);
                let sum = shares[0] + shares[1] + shares[2];
                if sum <= 0.0 {
                    continue;
                }
                let ahead = (1.0 / sum) as f32;
                let at = (y - self.rows.start) * self.across + (x - self.left);
                if ahead >= self.ahead[at] {
                    continue;
                }
                let shares = shares.map(|share| share / sum);
                let of = [0, 1].map(|corner| {
                    (shares[0] * a.of[corner] + shares[1] * b.of[corner] + shares[2] * c.of[corner])
                        as f32
                });
                if !accept(index, of, ahead, screen_idx) {
                    continue;
                }
                self.triangle[at] = index;
                if let Some(screen_tri) = self.screen_tri.as_deref_mut() {
                    screen_tri[at] = screen_idx;
                }
                self.ahead[at] = ahead;
                self.of[at] = of;
            }
        }
    }
}

/// The corners of `mesh` in the world, its own space being `space` there.
pub(super) fn in_world(mesh: &Mesh, space: &Affine3) -> Vec<Vector> {
    mesh.points
        .iter()
        .map(|point| space.apply(*point))
        .collect()
}

/// The way each corner of `mesh` faces in the world, a unit long.
pub(super) fn normals_in_world(mesh: &Mesh, space: &Affine3) -> Vec<Vector> {
    // The ways are square to each other, so a side faces along each by its length less.
    let ways = [space.x, space.y, space.z];
    mesh.normals
        .iter()
        .map(|normal| {
            let along = |axis: usize| {
                times(
                    ways[axis],
                    normal[axis] / dot(ways[axis], ways[axis]).max(1e-18),
                )
            };
            unit(add(add(along(0), along(1)), along(2)))
        })
        .collect()
}

/// A mesh as what may stand in a light's way: its triangles in the world, in a tree of boxes
/// so that a ray asks few of them.
pub(in crate::draw) struct Standing {
    pub clip: Id,
    opacity: f32,
    /// Each triangle as a corner and the two sides from it, in the order of the tree's boxes.
    triangles: Vec<[Vector; 3]>,
    tree: Tree,
}

use gauge_geom::bvh::{Node as Boxed, Tree};

/// The most triangles a box of a mesh's tree holds without being halved.
const LEAF: usize = 8;

/// How far along a ray to a light a triangle starts being in its way: not from the very place
/// the ray starts, which may be on a triangle of another clip touching this one, but a
/// ten-thousandth of a pixel on, the world being in pixels.
const STARTS: f64 = 1e-4;

/// The tree of boxes over `things`, which it puts in the order of its boxes, each box halved
/// along its longest side while it holds more than `few` of them. `about` is the box about a
/// thing, and `middle` where along an axis the thing is taken to be, which says the half it
/// goes in.
fn tree_over<T>(
    things: &mut [T],
    few: usize,
    about: impl Fn(&T) -> (Vector, Vector),
    middle: impl Fn(&T, usize) -> f64,
) -> Tree {
    let few = few.max(1);
    // The second half is walked before the first, as it was when a walk kept a list and took
    // the last thing put on it: which of two triangles met equally far off is the first met
    // stays as it was.
    Tree::build(
        things,
        true,
        Some(&about),
        &mut |things, (from, to), boxed| {
            if to - from <= few {
                return None;
            }
            let axis = (0..3)
                .max_by(|a, b| {
                    (boxed.max[*a] - boxed.min[*a]).total_cmp(&(boxed.max[*b] - boxed.min[*b]))
                })
                .unwrap_or(0);
            let half = from + (to - from) / 2;
            things[from..to].select_nth_unstable_by(half - from, |a, b| {
                middle(a, axis).total_cmp(&middle(b, axis))
            });
            Some(half)
        },
    )
}

/// Whether a ray from `at` is in `boxed` anywhere from `from` to `to` along itself, `over`
/// being one over how far the ray goes along each axis ([`over`]).
#[inline]
fn crossed(boxed: &Boxed, at: &Vector, over: &Vector, from: f64, to: f64) -> bool {
    let (mut enters, mut leaves) = (from, to);
    for axis in 0..3 {
        let (one, other) = (
            (boxed.min[axis] - at[axis]) * over[axis],
            (boxed.max[axis] - at[axis]) * over[axis],
        );
        enters = enters.max(one.min(other));
        leaves = leaves.min(one.max(other));
    }
    enters <= leaves
}

/// One over how far a ray along `way` goes along each axis, and a great deal where it does not.
#[inline]
fn over(way: Vector) -> Vector {
    way.map(|side| 1.0 / if side.abs() < 1e-300 { 1e-300 } else { side })
}

/// How far along `way` from `at` a line meets a triangle, a corner and the two sides from it:
/// before `at` as well as after it, and not at all where it passes the triangle or runs along it.
#[inline]
fn along(at: Vector, way: Vector, [corner, one, other]: &[Vector; 3]) -> Option<f64> {
    let across = cross(way, *other);
    let facing = dot(*one, across);
    if facing.abs() < 1e-18 {
        return None;
    }
    let from = minus(at, *corner);
    let u = dot(from, across) / facing;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let beside = cross(from, *one);
    let v = dot(way, beside) / facing;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    Some(dot(*other, beside) / facing)
}

/// Where the rays from a place to a light with a size go: ahead of the place, between the
/// four rays around the light, and no further than the light. What is nowhere in it, none of
/// them can meet.
pub(in crate::draw) struct Beam {
    from: Vector,
    /// The ways of the four rays around the light, in order round it.
    around: [Vector; 4],
    /// The way into it across each of its four sides, the planes those rays lie in by twos,
    /// and the way ahead from where it starts.
    inward: [Vector; 5],
    /// How far ahead the light is.
    reach: f64,
}

impl Beam {
    /// The beam from `from` toward a light whose middle lies along `way`, a unit long, which
    /// the rays `around` go around, each a way and a reach, in order round it.
    pub fn between(from: Vector, way: Vector, around: &[(Vector, f64); 4]) -> Self {
        let mut inward = [way; 5];
        let mut reach = 0.0f64;
        for (corner, (ray, length)) in around.iter().enumerate() {
            // Square to the plane two neighbors lie in, toward the side the middle is on.
            let side = cross(*ray, around[(corner + 1) % 4].0);
            inward[corner] = if dot(side, way) < 0.0 {
                times(side, -1.0)
            } else {
                side
            };
            reach = reach.max(length * dot(*ray, way));
        }
        Self {
            from,
            around: around.map(|(ray, _)| ray),
            inward,
            reach,
        }
    }

    /// Whether the box from `least` to `most` is wholly outside it: past one of its sides,
    /// behind where it starts, or beyond the light. A box that is not may still be met by none
    /// of its rays.
    #[inline]
    fn clears_box(&self, least: &Vector, most: &Vector) -> bool {
        let (least, most) = (minus(*least, self.from), minus(*most, self.from));
        // How far along a way the box reaches at the most, or with `nearest` at the least: its
        // corner there is of `least` or of `most` along each axis, whichever goes further.
        let furthest = |way: &Vector, nearest: bool| {
            let mut sum = 0.0;
            for axis in 0..3 {
                let (one, other) = (least[axis] * way[axis], most[axis] * way[axis]);
                sum += if (one > other) != nearest { one } else { other };
            }
            sum
        };
        self.inward.iter().any(|way| furthest(way, false) < 0.0)
            || furthest(&self.inward[4], true) > self.reach
    }

    /// Whether a triangle, a corner and the two sides from it, is wholly outside it: past one
    /// of its sides, behind where it starts, or beyond the light, as a box is, or on the far
    /// side of one of its own edges from every ray around the light, as a large triangle
    /// lying askew of a narrow beam is of no side of the beam.
    #[inline]
    fn clears_triangle(&self, [corner, one, other]: &[Vector; 3]) -> bool {
        let first = minus(*corner, self.from);
        let corners = [first, add(first, *one), add(first, *other)];
        let along = |way: &Vector| corners.map(|corner| dot(corner, *way));
        let ahead = along(&self.inward[4]);
        if ahead.iter().all(|ahead| *ahead < 0.0)
            || ahead.iter().all(|ahead| *ahead > self.reach)
            || self.inward[..4]
                .iter()
                .any(|way| along(way).iter().all(|along| *along < 0.0))
        {
            return true;
        }
        // The plane an edge lies in with where the beam starts has the triangle on one side
        // of it. With the four rays around the light all on the other, no ray comes to it.
        (0..3).any(|edge| {
            let side = cross(corners[edge], corners[(edge + 1) % 3]);
            let third = dot(corners[(edge + 2) % 3], side);
            let rays = self.around.map(|ray| dot(ray, side));
            (third >= 0.0 && rays.iter().all(|ray| *ray < 0.0))
                || (third <= 0.0 && rays.iter().all(|ray| *ray > 0.0))
        })
    }
}

impl Standing {
    /// Build a shadow-caster BVH directly from an evaluated `mesh` and its world `points`.
    pub(super) fn of_mesh(id: Id, mesh: &Mesh, points: &[Vector], opacity: f32) -> Self {
        let corners = mesh
            .tris()
            .iter()
            .enumerate()
            .filter(|(ti, _)| {
                let Some(part) = mesh.part_of(*ti) else {
                    return true;
                };
                match part.alpha_mode {
                    super::gltf::AlphaMode::Opaque => true,
                    super::gltf::AlphaMode::Blend => part.alpha > 1e-4,
                    super::gltf::AlphaMode::Mask => {
                        part.texture.is_some()
                            || part.has_vertex_alpha
                            || part.alpha >= part.alpha_cutoff
                    }
                }
            })
            .map(|(_, triangle)| triangle.map(|corner| points[corner as usize]))
            .collect();
        Self::over(id, opacity, corners)
    }

    /// `corners`, triangles in the world, whichever clip they are of: a mesh's, or the two
    /// of a flat clip.
    pub fn over(clip: Id, opacity: f32, mut corners: Vec<[Vector; 3]>) -> Self {
        let tree = tree_over(
            &mut corners,
            LEAF,
            |triangle| {
                let (mut least, mut most) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                for corner in triangle {
                    for axis in 0..3 {
                        least[axis] = least[axis].min(corner[axis]);
                        most[axis] = most[axis].max(corner[axis]);
                    }
                }
                (least, most)
            },
            |triangle, axis| triangle[0][axis] + triangle[1][axis] + triangle[2][axis],
        );
        Self {
            clip,
            opacity,
            triangles: corners
                .into_iter()
                .map(|[a, b, c]| [a, minus(b, a), minus(c, a)])
                .collect(),
            tree,
        }
    }

    /// The box about all of it: nowhere, for a mesh of no triangles.
    fn about(&self) -> (Vector, Vector) {
        self.tree
            .nodes
            .first()
            .map_or(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |boxed| {
                (boxed.min, boxed.max)
            })
    }

    /// How much of a light gets past it to `at`, going along `way`, a unit long, for `reach`,
    /// `over` being [`over`] of the way.
    #[inline]
    fn lets_through(&self, at: Vector, way: Vector, over: &Vector, reach: f64) -> f32 {
        match self.meets(at, way, over, reach) {
            Some(_) => 1.0 - self.opacity,
            None => 1.0,
        }
    }

    /// How much of a light gets past it to `at`, going along `way`, a unit long, for `reach`,
    /// for one ray after another from one place toward one light, as the rays to a light
    /// with a size are. `met` is the triangle that stopped the last of them to be stopped,
    /// and is asked first: where a mesh hides all of a light it mostly stops the next ray
    /// too, and the tree is not walked.
    pub fn lets_through_after(
        &self,
        at: Vector,
        way: Vector,
        reach: f64,
        met: &mut Option<usize>,
    ) -> f32 {
        let again = met.is_some_and(|triangle| self.stops(triangle, at, way, reach));
        if !again {
            *met = self.meets(at, way, &over(way), reach);
        }
        match met {
            Some(_) => 1.0 - self.opacity,
            None => 1.0,
        }
    }

    /// Whether the triangle `which` is in the way of a ray from `at` along `way` within `reach`.
    #[inline]
    fn stops(&self, which: usize, at: Vector, way: Vector, reach: f64) -> bool {
        along(at, way, &self.triangles[which]).is_some_and(|along| along > STARTS && along < reach)
    }

    /// The first triangle found in the way of a ray from `at` along `way` within `reach`,
    /// which need not be the nearest.
    #[inline]
    fn meets(&self, at: Vector, way: Vector, over: &Vector, reach: f64) -> Option<usize> {
        let mut met = None;
        self.tree.walk(
            |boxed| crossed(boxed, &at, over, STARTS, reach),
            |from, to| {
                met = (from..to).find(|which| self.stops(*which, at, way, reach));
                met.is_some()
            },
        );
        met
    }

    /// Whether any ray of `beam` may meet it: whether a triangle of it is not wholly outside
    /// the beam, which one walk of its tree says for all of the beam's rays.
    fn reached_by(&self, beam: &Beam) -> bool {
        self.tree.walk(
            |boxed| !beam.clears_box(&boxed.min, &boxed.max),
            |from, to| {
                self.triangles[from..to]
                    .iter()
                    .any(|triangle| !beam.clears_triangle(triangle))
            },
        )
    }

    /// How far along `way`, a unit long, a ray from `at` first meets a triangle, no further
    /// than `reach`, and the way that triangle faces, a unit long. From the very place it
    /// starts on: one who measures how far off a surface is wants a surface touched said.
    pub fn first(&self, at: Vector, way: Vector, reach: f64) -> Option<(f64, Vector)> {
        let over = over(way);
        // Read by the one who says which boxes are gone into, and set by the one given their
        // triangles.
        let nearest: std::cell::Cell<Option<(f64, Vector)>> = std::cell::Cell::new(None);
        self.tree.walk(
            |boxed| {
                let within = nearest.get().map_or(reach, |(along, _)| along);
                crossed(boxed, &at, &over, 0.0, within)
            },
            |from, to| {
                for triangle in &self.triangles[from..to] {
                    let Some(along) = along(at, way, triangle) else {
                        continue;
                    };
                    if along >= 0.0
                        && along <= reach
                        && nearest.get().is_none_or(|(least, _)| along < least)
                    {
                        let [_, one, other] = triangle;
                        nearest.set(Some((along, unit(cross(*one, *other)))));
                    }
                }
                false
            },
        );
        nearest.get()
    }
}

/// The meshes that may stand in a light's way, in a tree of the boxes about them, so that a
/// ray asks those it comes to and not every mesh of the scene.
#[derive(Default)]
pub(in crate::draw) struct InTheWay {
    /// In the order of the tree's boxes.
    meshes: Vec<Standing>,
    tree: Tree,
}

impl InTheWay {
    /// `meshes`, each in a box of the tree by itself.
    pub fn of(mut meshes: Vec<Standing>) -> Self {
        let tree = tree_over(
            &mut meshes,
            1,
            |mesh| mesh.about(),
            |mesh, axis| {
                let (least, most) = mesh.about();
                least[axis] + most[axis]
            },
        );
        Self { meshes, tree }
    }

    pub fn is_empty(&self) -> bool {
        self.meshes.is_empty()
    }

    /// How much of a light gets past all meshes to `at` (and to `at_self` with `reach_self`
    /// for intra-GLB self-shadowing when `mesh.clip == *receiver`), going along `way`.
    pub fn lets_through(
        &self,
        receiver: &Id,
        at: Vector,
        at_self: Vector,
        way: Vector,
        reach: f64,
        reach_self: f64,
    ) -> f32 {
        let over = over(way);
        let mut through = 1.0f32;
        self.tree.walk(
            |boxed| crossed(boxed, &at, &over, STARTS, reach),
            |from, to| {
                for mesh in &self.meshes[from..to] {
                    if mesh.clip == *receiver {
                        if reach_self > STARTS {
                            through *= mesh.lets_through(at_self, way, &over, reach_self);
                        }
                    } else {
                        through *= mesh.lets_through(at, way, &over, reach);
                    }
                }
                // Past one that lets nothing by, the rest take nothing more.
                through == 0.0
            },
        );
        through
    }

    /// Give `each` every mesh (including the receiver's own mesh for intra-GLB self-shadowing)
    /// that a ray of `beam` may meet, until it says that no more are wanted.
    pub fn reached(&self, beam: &Beam, mut each: impl FnMut(&Standing) -> bool) {
        self.tree.walk(
            |boxed| !beam.clears_box(&boxed.min, &boxed.max),
            |from, to| {
                self.meshes[from..to]
                    .iter()
                    .any(|mesh| mesh.reached_by(beam) && each(mesh))
            },
        );
    }
}

/// Pre-evaluated mesh geometry and optional motion/SSS state for direct clip-less rasterization.
pub(super) struct DirectMesh<'a> {
    pub mesh: &'a Mesh,
    pub space: &'a Affine3,
    pub points: &'a [Vector],
    pub normals: &'a [Vector],
    pub surface_colors: Option<&'a [[f32; 3]]>,
    pub later: Option<(&'a Scene, &'a [Vector])>,
    pub analytical_motion: Option<(gauge_geom::lie::Twist, f64, Vector, Vector, Vector, f64)>,
    pub spread: Option<Spread>,
}

pub(super) fn draw_direct(
    scene: &Scene,
    input: DirectMesh<'_>,
    (w, h): (usize, usize),
    shade: Shade,
    ink: Option<(f32, [f32; 4])>,
) -> (Image, Vec<f32>, Within, Option<Image>) {
    let want_normals = ink.is_some();
    let DirectMesh {
        mesh,
        space,
        points,
        normals,
        surface_colors,
        later: then,
        analytical_motion,
        spread,
    } = input;
    let space_flipped = dot(cross(space.x, space.y), space.z) < 0.0;
    let seen: Vec<Vector> = points
        .iter()
        .map(|point| {
            let from = minus(*point, scene.camera.eye);
            [
                dot(from, scene.camera.right),
                dot(from, scene.camera.down),
                dot(from, scene.camera.forward),
            ]
        })
        .collect();

    let near = NEAR * scene.camera.height;
    let onto = |cut: Cut| {
        let by = scene.camera.focal / cut.seen[2] * SAMPLES as f64;
        (
            scene.camera.center.0 * SAMPLES as f64 + cut.seen[0] * by,
            scene.camera.center.1 * SAMPLES as f64 + cut.seen[1] * by,
            cut,
        )
    };
    // Which size of its part's picture each triangle reads, where it has one: the size at which
    // a texel is as large as a place read, by how much of the picture and of the screen the
    // triangle covers.
    let pictured = mesh.parts.iter().any(Part::has_any_texture);
    let is_lit_pass = matches!(shade, Shade::Lit(_));
    let has_mask = mesh
        .parts
        .iter()
        .any(|p| p.alpha_mode == super::gltf::AlphaMode::Mask);
    let has_blend = mesh
        .parts
        .iter()
        .any(|p| p.alpha_mode == super::gltf::AlphaMode::Blend);
    let mesh_tris = mesh.tris();
    let mut sizes = vec![0.0f32; if pictured { mesh_tris.len() } else { 0 }];
    // Its triangles on the screen, in their order: one that is the nearest at a place keeps it
    // from another as near that comes after.
    let mut on_screen: Vec<(u32, OnScreen)> = Vec::with_capacity(mesh_tris.len());
    let mut blend_screen: Vec<(u32, OnScreen)> = Vec::new();
    for (index, triangle) in mesh_tris.iter().enumerate() {
        let corners = [0, 1, 2].map(|corner| Cut {
            seen: seen[triangle[corner] as usize],
            of: [0, 1, 2].map(|other| if other == corner { 1.0 } else { 0.0 }),
        });
        let cut = cut_near(&corners, near);
        let part = mesh.part_of(index);
        let cull_back = part.is_some_and(|p| p.double_sided == Some(false));
        let is_blend_tri =
            is_lit_pass && part.is_some_and(|p| p.alpha_mode == super::gltf::AlphaMode::Blend);
        for last in 2..cut.len() {
            let tri_screen = [onto(cut[0]), onto(cut[last - 1]), onto(cut[last])];
            if cull_back {
                let [(ax, ay, _), (bx, by, _), (cx, cy, _)] = tri_screen;
                let signed = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
                if (!space_flipped && signed > 0.0) || (space_flipped && signed < 0.0) {
                    continue;
                }
            }
            if is_blend_tri {
                blend_screen.push((index as u32, tri_screen));
            } else {
                on_screen.push((index as u32, tri_screen));
            }
        }
        let texture = part
            .and_then(Part::primary_texture)
            .and_then(|texture| mesh.file.as_ref()?.textures.get(texture));
        if let (Some(texture), true) = (texture, cut.len() >= 3) {
            let places = mesh.places(index);
            let on = [cut[0], cut[1], cut[2]].map(|cut| {
                let (x, y, _) = onto(cut);
                let place = [0, 1].map(|axis| {
                    (0..3)
                        .map(|corner| cut.of[corner] * places[corner][axis])
                        .sum::<f64>()
                });
                ((x, y), place)
            });
            let area = |[a, b, c]: [(f64, f64); 3]| {
                ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs()
            };
            let (wide, tall) = texture.size();
            let texels = area(on.map(|(_, place)| (place[0], place[1]))) * (wide * tall) as f64;
            let read = area(on.map(|(screen, _)| screen));
            if texels > 0.0 && read > 0.0 {
                sizes[index] = (0.5 * (texels / read).log2()).max(0.0) as f32;
            }
        }
    }

    let (mut nearest, columns, rows) =
        Nearest::over_union(&on_screen, &blend_screen, (w, h), pictured);
    if has_mask || (has_blend && !is_lit_pass) {
        nearest.take_all_with(&on_screen, |tri_idx, of, ahead, screen_idx| {
            let Some(part) = mesh.part_of(tri_idx as usize) else {
                return true;
            };
            match part.alpha_mode {
                super::gltf::AlphaMode::Opaque => true,
                super::gltf::AlphaMode::Mask => {
                    let shares = [
                        f64::from(of[0]),
                        f64::from(of[1]),
                        f64::from(1.0 - of[0] - of[1]),
                    ];
                    let screen_tri = on_screen.get(screen_idx as usize).map(|(_, s)| s);
                    mesh.alpha_at(part, tri_idx as usize, shares, ahead, screen_tri, &sizes)
                        >= part.alpha_cutoff
                }
                super::gltf::AlphaMode::Blend => {
                    // Non-lit guide passes keep non-invisible translucent surfaces.
                    let shares = [
                        f64::from(of[0]),
                        f64::from(of[1]),
                        f64::from(1.0 - of[0] - of[1]),
                    ];
                    let screen_tri = on_screen.get(screen_idx as usize).map(|(_, s)| s);
                    mesh.alpha_at(part, tri_idx as usize, shares, ahead, screen_tri, &sizes) > 1e-4
                }
            }
        });
    } else {
        nearest.take_all(&on_screen);
    }
    let blend_hits = if !blend_screen.is_empty() {
        nearest.collect_blend(&blend_screen, |tri_idx, of, ahead, screen_idx| {
            let Some(part) = mesh.part_of(tri_idx as usize) else {
                return 0.0;
            };
            let shares = [
                f64::from(of[0]),
                f64::from(of[1]),
                f64::from(1.0 - of[0] - of[1]),
            ];
            let screen_tri = blend_screen.get(screen_idx as usize).map(|(_, s)| s);
            mesh.alpha_at(part, tri_idx as usize, shares, ahead, screen_tri, &sizes)
        })
    } else {
        Vec::new()
    };

    // A place of a triangle among `all`, the points of the mesh, by its shares of two corners.
    let place = |triangle: u32, of: [f32; 2], all: &[Vector]| -> Vector {
        let corners = mesh_tris[triangle as usize];
        let shares = [
            f64::from(of[0]),
            f64::from(of[1]),
            f64::from(1.0 - of[0] - of[1]),
        ];
        let mut sum = [0.0; 3];
        for (corner, share) in corners.iter().zip(shares) {
            sum = add(sum, times(all[*corner as usize], share));
        }
        sum
    };

    let part_drawn = scene.indirect.part;
    let baked = BakedSpecular {
        mesh,
        points,
        normals,
        eye: scene.camera.eye,
        sizes: &sizes,
    };
    let colored = |triangle: u32,
                   of: [f32; 2],
                   ahead: f32,
                   screen_tri: Option<&OnScreen>|
     -> [f32; 3] {
        match &shade {
            Shade::Flat(color) => *color,
            Shade::Moving(height) => {
                let moved = if let Some((cam_twist, focal_dot, center_px, vel_px, omega, dt)) =
                    analytical_motion
                {
                    let world_p = place(triangle, of, points);
                    let world_v = add(vel_px, cross(omega, minus(world_p, center_px)));
                    gauge_geom::lie::screen_velocity_with_zoom(
                        &scene.camera,
                        cam_twist,
                        focal_dot,
                        world_p,
                        world_v,
                    )
                    .map(|(du, dv)| (du * dt, dv * dt))
                } else {
                    then.as_ref().and_then(|(next, later)| {
                        let from = scene.on_screen(place(triangle, of, points))?;
                        let to = next.on_screen(place(triangle, of, later))?;
                        Some((to.0 - from.0, to.1 - from.1))
                    })
                };
                motion_color(moved.unwrap_or((0.0, 0.0)), *height)
            }
            Shade::Near => [gauge_draw::color::to_linear(scene.nearness(f64::from(ahead))); 3],
            Shade::Facing | Shade::Clay | Shade::Cue(_) => {
                let corners = mesh_tris[triangle as usize];
                let shares = [
                    f64::from(of[0]),
                    f64::from(of[1]),
                    f64::from(1.0 - of[0] - of[1]),
                ];
                let mixed = |all: &[Vector]| {
                    let mut sum = [0.0; 3];
                    for (corner, share) in corners.iter().zip(shares) {
                        sum = add(sum, times(all[*corner as usize], share));
                    }
                    sum
                };
                match shade {
                    Shade::Clay => scene.clay(mixed(points), unit(mixed(normals))),
                    Shade::Cue(id_linear) => {
                        scene.cue(mixed(points), unit(mixed(normals)), id_linear)
                    }
                    _ => scene.facing(mixed(points), unit(mixed(normals))),
                }
            }
            Shade::Lit(receiver) => {
                let corners = mesh_tris[triangle as usize];
                let shares = [
                    f64::from(of[0]),
                    f64::from(of[1]),
                    f64::from(1.0 - of[0] - of[1]),
                ];
                let Some(part) = mesh.part_of(triangle as usize) else {
                    return [1.0; 3];
                };
                let clip_mat = scene.material(receiver);
                let base_color = if let Some(sc) = surface_colors {
                    mesh.surface_color(
                        part,
                        triangle as usize,
                        shares,
                        (ahead, screen_tri, &sizes),
                        sc,
                    )
                } else if part.has_albedo {
                    mesh.own_color(part, triangle as usize, shares, ahead, screen_tri, &sizes)
                } else {
                    part.color
                };
                let own = part_drawn.has(LightPart::Direct);
                let specular = own
                    .then(|| baked.at(part, triangle as usize, shares, ahead, screen_tri))
                    .flatten();
                if part.is_unlit(clip_mat) {
                    let mat = part.resolved_material(clip_mat);
                    if let Some(is) = part_drawn.of_surface(&mat, base_color, true) {
                        return is;
                    }
                    let color = if own { base_color } else { [0.0; 3] };
                    return with_baked(color, specular);
                }
                let mixed = |all: &[Vector]| {
                    let mut sum = [0.0; 3];
                    for (corner, share) in corners.iter().zip(shares) {
                        sum = add(sum, times(all[*corner as usize], share));
                    }
                    sum
                };
                let at = mixed(points);
                let mut normal = unit(mixed(normals));
                // Seen from behind, a two-sided face flips toward whoever sees it; single-sided
                // glTF meshes (`doubleSided: false`) keep their outward shading normal.
                if part.double_sided != Some(false)
                    && dot(minus(scene.camera.eye, at), normal) < 0.0
                {
                    normal = times(normal, -1.0);
                }
                let mut mat = part.resolved_material(clip_mat);
                if part.has_pbr_maps() {
                    let places = mesh.places(triangle as usize);
                    let uv = [0, 1].map(|axis| {
                        (0..3)
                            .map(|corner| shares[corner] * places[corner][axis])
                            .sum::<f64>()
                    });
                    let fallback_lod = sizes.get(triangle as usize).copied().unwrap_or(0.0);
                    if let Some((tex_idx, wrap, scale)) = part.normal_texture
                        && let Some((tex, lod)) =
                            mesh.sample_lod(tex_idx, places, uv, ahead, screen_tri, fallback_lod)
                    {
                        let raw = tex.at_linear(uv, lod, wrap);
                        let tri_pts = corners.map(|c| points[c as usize]);
                        normal = perturb_normal(
                            normal,
                            tri_pts,
                            places,
                            [raw[0], raw[1], raw[2]],
                            scale,
                        );
                    }
                    if let Some((tex_idx, wrap)) = part.metallic_roughness_texture
                        && let Some((tex, lod)) =
                            mesh.sample_lod(tex_idx, places, uv, ahead, screen_tri, fallback_lod)
                    {
                        let mr = tex.at_linear(uv, lod, wrap);
                        mat.roughness = (mat.roughness * mr[1]).clamp(0.045, 1.0);
                        mat.metallic = (mat.metallic * mr[2]).clamp(0.0, 1.0);
                    }
                    if let Some((tex_idx, wrap)) = part.emissive_texture
                        && let Some((tex, lod)) =
                            mesh.sample_lod(tex_idx, places, uv, ahead, screen_tri, fallback_lod)
                    {
                        let em = tex.at(uv, lod, wrap);
                        for c in 0..3 {
                            mat.emissive_rgb[c] *= em[c];
                        }
                    }
                    if let Some((tex_idx, wrap, strength)) = part.occlusion_texture
                        && let Some((tex, lod)) =
                            mesh.sample_lod(tex_idx, places, uv, ahead, screen_tri, fallback_lod)
                    {
                        let occ_r = tex.at_linear(uv, lod, wrap)[0];
                        mat.occlusion = 1.0 + strength.clamp(0.0, 1.0) * (occ_r - 1.0);
                    }
                }
                if let Some(is) = part_drawn.of_surface(&mat, base_color, false) {
                    return is;
                }
                let mut lit = scene.shade_as(
                    (part_drawn, spread.is_none()),
                    scene.camera.eye,
                    receiver,
                    (mat, base_color),
                    (at, normal),
                    true,
                );
                if let Some(spread) = &spread {
                    let light = spread.at(corners, shares);
                    let matt = (1.0 - mat.metallic) * part_drawn.share(LightPart::Subsurface);
                    for c in 0..3 {
                        lit[c] += base_color[c] * matt * light[c];
                    }
                }
                with_baked(lit, specular)
            }
        }
    };
    let facing_at = |triangle: u32, of: [f32; 2]| -> [f32; 3] {
        let corners = mesh_tris[triangle as usize];
        let shares = [
            f64::from(of[0]),
            f64::from(of[1]),
            f64::from(1.0 - of[0] - of[1]),
        ];
        let mixed = |all: &[Vector]| {
            let mut sum = [0.0; 3];
            for (corner, share) in corners.iter().zip(shares) {
                sum = add(sum, times(all[*corner as usize], share));
            }
            sum
        };
        scene.facing(mixed(points), unit(mixed(normals)))
    };
    let mut out = Image::new(w, h);
    let mut normals_img = want_normals.then(|| Image::new(w, h));
    // Infinitely far all over, written by every core: one writing it all took longer than a
    // small mesh takes to draw.
    let mut depth = vec![0.0f32; w * h];
    depth
        .par_chunks_mut(w.max(1))
        .for_each(|row| row.fill(f32::INFINITY));
    let share = 1.0 / (SAMPLES * SAMPLES) as f32;
    let has_blend_hits = !blend_hits.is_empty();
    let shade_pixel =
        |x: usize, y: usize, depth_slot: &mut f32, want_n: bool| -> ([f32; 4], [f32; 4]) {
            let mut sum = [0.0f32; 4];
            let mut n_sum = [0.0f32; 4];
            let mut last: Option<(u32, [f32; 3])> = None;
            for place in 0..SAMPLES * SAMPLES {
                let at = nearest.at(x * SAMPLES + place % SAMPLES, y * SAMPLES + place / SAMPLES);
                let triangle = nearest.triangle[at];
                let hits_b: &[BlendHit] = if has_blend_hits { &blend_hits[at] } else { &[] };
                if triangle == NONE && hits_b.is_empty() {
                    continue;
                }
                let (mut sub_rgb, mut sub_a) = if triangle != NONE {
                    let ahead = nearest.ahead[at];
                    *depth_slot = depth_slot.min(ahead);
                    let once = match shade {
                        Shade::Near
                        | Shade::Facing
                        | Shade::Clay
                        | Shade::Cue(_)
                        | Shade::Moving(..) => false,
                        Shade::Flat(_) => true,
                        Shade::Lit(_) => {
                            surface_colors.is_none()
                                && !mesh
                                    .part_of(triangle as usize)
                                    .is_some_and(Part::needs_uv_stream)
                        }
                    };
                    let screen_tri = nearest
                        .screen_tri
                        .get(at)
                        .copied()
                        .filter(|&si| si != NONE)
                        .and_then(|si| on_screen.get(si as usize).map(|(_, s)| s));
                    let color = match last {
                        Some((lit, color)) if lit == triangle && once => color,
                        _ => colored(triangle, nearest.of[at], ahead, screen_tri),
                    };
                    last = Some((triangle, color));
                    (color, 1.0f32)
                } else {
                    ([0.0; 3], 0.0f32)
                };
                for hit in hits_b {
                    if triangle == NONE || hit.alpha >= 0.5 {
                        *depth_slot = depth_slot.min(hit.ahead);
                    }
                    let screen_tri = blend_screen.get(hit.screen_idx as usize).map(|(_, s)| s);
                    let c = colored(hit.triangle, hit.of, hit.ahead, screen_tri);
                    let inv = 1.0 - hit.alpha;
                    for ch in 0..3 {
                        sub_rgb[ch] = c[ch] * hit.alpha + sub_rgb[ch] * inv;
                    }
                    sub_a = hit.alpha + sub_a * inv;
                }
                for ch in 0..3 {
                    sum[ch] += sub_rgb[ch] * share;
                }
                sum[3] += sub_a * share;
                if want_n
                    && let Some((n_tri, n_of)) = hits_b
                        .iter()
                        .rev()
                        .find(|h| h.alpha >= 0.5)
                        .map(|h| (h.triangle, h.of))
                        .or_else(|| (triangle != NONE).then(|| (triangle, nearest.of[at])))
                {
                    let nf = facing_at(n_tri, n_of);
                    for (ns, ch) in n_sum.iter_mut().zip(nf) {
                        *ns += ch * share;
                    }
                    n_sum[3] += share;
                }
            }
            if let Shade::Flat(color) = &shade {
                sum = if sum[3] >= 0.5 {
                    [color[0], color[1], color[2], 1.0]
                } else {
                    *depth_slot = f32::INFINITY;
                    [0.0; 4]
                };
            }
            (sum, n_sum)
        };
    // Only the pixels its triangles reach: every other is clear and infinitely far, as made.
    if let Some(ref mut n_img) = normals_img {
        out.px
            .par_chunks_mut(w.max(1) * 4)
            .zip(depth.par_chunks_mut(w.max(1)))
            .zip(n_img.px.par_chunks_mut(w.max(1) * 4))
            .enumerate()
            .skip(rows.start)
            .take(rows.len())
            .for_each(|(y, ((row, depth), n_row))| {
                for x in columns.clone() {
                    let (sum, n_sum) = shade_pixel(x, y, &mut depth[x], true);
                    row[x * 4..x * 4 + 4].copy_from_slice(&sum);
                    n_row[x * 4..x * 4 + 4].copy_from_slice(&n_sum);
                }
            });
    } else {
        out.px
            .par_chunks_mut(w.max(1) * 4)
            .zip(depth.par_chunks_mut(w.max(1)))
            .enumerate()
            .skip(rows.start)
            .take(rows.len())
            .for_each(|(y, (row, depth))| {
                for x in columns.clone() {
                    let (sum, _) = shade_pixel(x, y, &mut depth[x], false);
                    row[x * 4..x * 4 + 4].copy_from_slice(&sum);
                }
            });
    }
    let mut within = Within { columns, rows };
    if let Some((ink_px, ink_color)) = ink {
        apply_ink_contour(
            &mut out,
            normals_img.as_ref(),
            &mut depth,
            &within,
            ink_px,
            ink_color,
        );
        let pad = ink_px.ceil() as usize + 1;
        within.columns =
            within.columns.start.saturating_sub(pad)..(within.columns.end + pad).min(w);
        within.rows = within.rows.start.saturating_sub(pad)..(within.rows.end + pad).min(h);
    }
    if scene.aperture > 0.0 {
        let mut radii = scene.blur_radii(&depth);
        for (radius, depth) in radii.iter_mut().zip(&depth) {
            if !depth.is_finite() {
                *radius = 0.0;
            }
        }
        out = super::super::focus::blurred(&out, &radii);
        // Blurred, it reaches past where its triangles do.
        return (out, depth, Within::all((w, h)), normals_img);
    }
    (out, depth, within, normals_img)
}

/// Packed mipmapped glTF albedo textures for a GPU mesh raster batch.
///
/// Both single-glTF scenes and multi-glTF scenes share a cached `Arc<GpuTextureAtlas>` with a
/// stable non-zero `cache_key` for zero CPU copy and GPU buffer reuse across frames.
pub(in crate::draw) struct PackedRasterTextures(Arc<super::gltf::GpuTextureAtlas>);

impl PackedRasterTextures {
    pub fn words(&self) -> &[u32] {
        &self.0.words
    }

    pub fn cache_key(&self) -> u64 {
        self.0.cache_key
    }
}

type MergedAtlas = (Arc<super::gltf::GpuTextureAtlas>, Vec<u32>);

fn merged_gpu_atlas(unique_atlases: &[Arc<super::gltf::GpuTextureAtlas>]) -> MergedAtlas {
    const MAX_MERGED: usize = 16;
    static CACHE: std::sync::Mutex<gauge_model::Recent<Vec<u64>, MergedAtlas>> =
        std::sync::Mutex::new(gauge_model::Recent::holding(MAX_MERGED));
    let cache = || {
        CACHE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    };

    let all_keyed = unique_atlases.iter().all(|a| a.cache_key != 0);
    let keys: Vec<u64> = unique_atlases.iter().map(|a| a.cache_key).collect();
    if all_keyed && let Some(hit) = cache().get(&keys) {
        return hit.clone();
    }

    let total_meta_words: usize = unique_atlases.iter().map(|a| a.meta_words).sum();
    let total_texel_words: usize = unique_atlases
        .iter()
        .map(|a| a.words.len() - a.meta_words)
        .sum();
    let mut merged = Vec::with_capacity(total_meta_words + total_texel_words);
    let mut atlas_level_base = Vec::with_capacity(unique_atlases.len());
    let mut running_meta = 0u32;
    let mut running_texel = total_meta_words as u32;
    for atlas in unique_atlases {
        atlas_level_base.push(running_meta / 4);
        let old_meta = atlas.meta_words as u32;
        for entry in atlas.words[..atlas.meta_words].as_chunks::<4>().0 {
            merged.push((entry[0] - old_meta) + running_texel);
            merged.push(entry[1]);
            merged.push(entry[2]);
            merged.push(entry[3]);
        }
        running_meta += old_meta;
        running_texel += (atlas.words.len() - atlas.meta_words) as u32;
    }
    for atlas in unique_atlases {
        merged.extend_from_slice(&atlas.words[atlas.meta_words..]);
    }
    let cache_key = if all_keyed {
        super::gltf::next_atlas_cache_key()
    } else {
        0
    };
    let atlas = Arc::new(super::gltf::GpuTextureAtlas {
        first_levels: Vec::new(),
        meta_words: total_meta_words,
        words: merged,
        cache_key,
    });
    if all_keyed {
        // One merged meanwhile by another thread stays: its key is what the GPU keeps it by.
        let mut cache = cache();
        if !cache.holds(&keys) {
            cache.insert(keys, (atlas.clone(), atlas_level_base.clone()));
        }
    }
    (atlas, atlas_level_base)
}

/// Projected 3D triangles packed for lock-free GPU tile binning (`gauge_gpu::depth::bin_meshes`).
pub(in crate::draw) struct PackedMeshTris {
    /// Flat `f32` triangle stream (`stride` floats per triangle).
    pub tris: Vec<f32>,
    /// Floats per triangle (`RASTER_STRIDE`, `RASTER_MOTION_STRIDE`, `RASTER_ALBEDO_STRIDE`, or
    /// `RASTER_ALBEDO_MOTION_STRIDE`).
    pub stride: u32,
    /// How wide a tile these are binned into, in pixels, as a shift: the one of
    /// `gauge_gpu::depth::RASTER_TILE_SHIFTS` they draw soonest at
    /// (`gauge_gpu::depth::raster_tile_shift`).
    pub tile_shift: u32,
    /// Exact upper bound on tile-triangle overlap nodes, in tiles that wide, so `raster_bin`
    /// cannot overflow.
    pub max_nodes: u32,
    /// Optional packed mipmapped albedo textures for textured glTF parts in this batch.
    pub textures: Option<PackedRasterTextures>,
    /// Per-part material table referenced via 1-based `mat_slot = owns >> 4` by the rasterizer:
    /// a lit part's own PBR numbers and any part's baked specular picture, laid out as
    /// [`gauge_gpu::depth::RASTER_MATERIAL_FLOATS`] says.
    pub part_materials: Vec<[f32; gauge_gpu::depth::RASTER_MATERIAL_FLOATS]>,
    /// Where asked for, [`gauge_raster::zbuf::CANON_FLOATS`] floats for each triangle of `tris`:
    /// its corners' places on its mesh at rest ([`Mesh::at_rest`]) in the mesh's own space (x
    /// right, y down, z away, in frame heights, about the middle of its box), then the number of
    /// the mesh's own triangle it is of, as the bits of a float. A mesh whose rest has other
    /// corners than it has then has zero places and
    /// [`gauge_raster::zbuf::CANON_REST_UNKNOWN`] set in that number. Empty where not asked for.
    pub canonical: Vec<f32>,
}

/// Pre-evaluated mesh entry for clip-less GPU/AOV triangle stream packing.
pub(super) struct DirectPackSpec<'a> {
    pub mesh: &'a Mesh,
    pub space: &'a Affine3,
    pub points: &'a [Vector],
    pub normals: &'a [Vector],
    pub rest_points: Option<&'a [Vector]>,
    pub surface_colors: Option<&'a [[f32; 3]]>,
    pub later_points: Option<&'a [Vector]>,
    pub clip_mat: Material,
    pub clip_id: u32,
}

/// Pack pre-evaluated [`DirectPackSpec`] meshes into a compact GPU/AOV triangle stream.
pub(super) fn pack_gpu_tris_direct(
    scene: &Scene,
    specs: &[DirectPackSpec<'_>],
    (w, h): (usize, usize),
    next_scene: Option<&Scene>,
    canonical: bool,
) -> PackedMeshTris {
    let has_motion = next_scene.is_some();
    if specs.is_empty() || w == 0 || h == 0 {
        let stride = if has_motion {
            gauge_gpu::depth::RASTER_MOTION_STRIDE
        } else {
            gauge_gpu::depth::RASTER_STRIDE
        };
        return PackedMeshTris {
            tris: Vec::new(),
            stride,
            tile_shift: gauge_gpu::depth::RASTER_TILE_SHIFTS[0],
            max_nodes: 0,
            textures: None,
            part_materials: Vec::new(),
            canonical: Vec::new(),
        };
    }
    let has_albedo = specs
        .iter()
        .any(|s| s.mesh.parts.iter().any(Part::needs_uv_stream) || s.surface_colors.is_some());
    let stride = match (has_albedo, has_motion) {
        (false, false) => gauge_gpu::depth::RASTER_STRIDE,
        (false, true) => gauge_gpu::depth::RASTER_MOTION_STRIDE,
        (true, false) => gauge_gpu::depth::RASTER_ALBEDO_STRIDE,
        (true, true) => gauge_gpu::depth::RASTER_ALBEDO_MOTION_STRIDE,
    };

    // Collect distinct textured glTF atlases across the batch. Single-glTF scenes share the cached
    // `Arc<GpuTextureAtlas>` directly with zero CPU copy; multi-glTF batches merge cleanly.
    let mut unique_atlases: Vec<Arc<super::gltf::GpuTextureAtlas>> = Vec::new();
    let mut spec_atlas_idx: Vec<Option<usize>> = vec![None; specs.len()];
    for (i, spec) in specs.iter().enumerate() {
        if !spec.mesh.parts.iter().any(Part::has_any_texture) {
            continue;
        }
        let Some(file) = &spec.mesh.file else {
            continue;
        };
        let atlas = file.gpu_textures();
        if atlas.words.is_empty() {
            continue;
        }
        let pos = if let Some(pos) = unique_atlases
            .iter()
            .position(|a| a.cache_key == atlas.cache_key && atlas.cache_key != 0)
        {
            pos
        } else {
            unique_atlases.push(atlas.clone());
            unique_atlases.len() - 1
        };
        spec_atlas_idx[i] = Some(pos);
    }
    let (textures, atlas_level_base) = match unique_atlases.len() {
        0 => (None, Vec::new()),
        1 => (
            Some(PackedRasterTextures(unique_atlases[0].clone())),
            vec![0],
        ),
        _ => {
            let (merged, bases) = merged_gpu_atlas(&unique_atlases);
            (Some(PackedRasterTextures(merged)), bases)
        }
    };

    // Build compact deduplicated 28-float per-part material slots (1-based; 0 = the clip's
    // material with no baked specular, no extended PBR maps, and `alphaMode=OPAQUE`).
    let mut part_materials: Vec<[f32; gauge_gpu::depth::RASTER_MATERIAL_FLOATS]> = Vec::new();
    let mut spec_part_slots: Vec<Vec<(u32, bool)>> = Vec::with_capacity(specs.len());
    for (spec_i, spec) in specs.iter().enumerate() {
        let clip_mat = spec.clip_mat;
        let mesh = spec.mesh;
        let spec_atlas =
            spec_atlas_idx[spec_i].map(|idx| (&unique_atlases[idx], atlas_level_base[idx]));
        let mut slots = Vec::with_capacity(mesh.parts.len());
        for part in &mesh.parts {
            let unlit = part.is_unlit(clip_mat);
            let is_mask = part.alpha_mode == super::gltf::AlphaMode::Mask;
            let has_pbr_maps = !unlit && part.has_pbr_maps();
            let own = !unlit
                && (part.has_part_override()
                    || part.double_sided == Some(false)
                    || part.unlit_override == Some(false));
            let in_atlas = part.specular.zip(spec_atlas);
            let baked = in_atlas.and_then(|(specular, (atlas, level_base))| {
                let first = atlas.first_levels.get(specular.texture)?;
                Some([
                    (level_base + first + 1) as f32,
                    super::texture::wrap_bits(specular.wrap) as f32,
                    specular.gain as f32,
                    specular.exponent as f32,
                    specular.dir_world[0] as f32,
                    specular.dir_world[1] as f32,
                    specular.dir_world[2] as f32,
                ])
            });
            let slot = if own || baked.is_some() || is_mask {
                let mut entry = [0.0; gauge_gpu::depth::RASTER_MATERIAL_FLOATS];
                entry[..8].copy_from_slice(&part.resolved_material(clip_mat).to_gpu_slot());
                let mut flags = (entry[7] + 0.5) as u32;
                if is_mask {
                    flags |= 4;
                }
                if let Some(baked) = baked {
                    entry[8..15].copy_from_slice(&baked);
                }
                entry[15] = part.alpha;
                entry[16] = part.alpha_cutoff;
                if has_pbr_maps && let Some((atlas, level_base)) = spec_atlas {
                    let mut any_packed_map = false;
                    if let Some((t, wrap, scale)) = part.normal_texture
                        && let Some(&first) = atlas.first_levels.get(t)
                    {
                        entry[17] = (level_base + first + 1) as f32;
                        entry[18] = super::texture::wrap_bits(wrap) as f32;
                        entry[19] = scale;
                        any_packed_map = true;
                    }
                    if let Some((t, wrap)) = part.metallic_roughness_texture
                        && let Some(&first) = atlas.first_levels.get(t)
                    {
                        entry[20] = (level_base + first + 1) as f32;
                        entry[21] = super::texture::wrap_bits(wrap) as f32;
                        any_packed_map = true;
                    }
                    if let Some((t, wrap)) = part.emissive_texture
                        && let Some(&first) = atlas.first_levels.get(t)
                    {
                        entry[22] = (level_base + first + 1) as f32;
                        entry[23] = super::texture::wrap_bits(wrap) as f32;
                        any_packed_map = true;
                    }
                    if let Some((t, wrap, strength)) = part.occlusion_texture
                        && let Some(&first) = atlas.first_levels.get(t)
                    {
                        entry[24] = (level_base + first + 1) as f32;
                        entry[25] = super::texture::wrap_bits(wrap) as f32;
                        entry[26] = strength;
                        any_packed_map = true;
                    }
                    if any_packed_map {
                        flags |= 8;
                    }
                }
                entry[7] = flags as f32;
                if let Some(pos) = part_materials.iter().position(|m| {
                    m.iter()
                        .zip(&entry)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                }) {
                    (pos + 1) as u32
                } else {
                    part_materials.push(entry);
                    part_materials.len() as u32
                }
            } else {
                0
            };
            slots.push((slot, unlit));
        }
        spec_part_slots.push(slots);
    }

    let near = NEAR * scene.camera.height;
    let sub_w = (w * SAMPLES) as f64;
    let sub_h = (h * SAMPLES) as f64;
    let max_sx = (w * SAMPLES - 1) as u32;
    let max_sy = (h * SAMPLES - 1) as u32;
    // The tiles across and down at each width a tile may have, and a width's shift in subsamples.
    let tile_grids = gauge_gpu::depth::RASTER_TILE_SHIFTS.map(|shift| {
        (
            shift + SAMPLES.trailing_zeros(),
            (w as u32).div_ceil(1 << shift),
            (h as u32).div_ceil(1 << shift),
        )
    });
    let no_nodes = [0u64; gauge_gpu::depth::RASTER_TILE_SHIFTS.len()];
    let summed = |mut a: [u64; 3], b: [u64; 3]| {
        a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
        a
    };
    let own_edge = |(px, py): (f64, f64), (qx, qy): (f64, f64)| {
        let (dx, dy) = (qx - px, qy - py);
        dy < 0.0 || (dy == 0.0 && dx > 0.0)
    };

    let chunks: Vec<(Vec<f32>, Vec<f32>, [u64; 3])> = specs
        .par_iter()
        .enumerate()
        .map(|(spec_i, spec)| {
            let &DirectPackSpec {
                mesh,
                space,
                points,
                normals,
                rest_points: spec_rest,
                surface_colors: spec_surface,
                later_points,
                clip_id,
                ..
            } = spec;
            let mesh_tris = mesh.tris();
            let par_inner = specs.len() == 1 && mesh_tris.len() >= 1_024;
            let space_flipped = dot(cross(space.x, space.y), space.z) < 0.0;
            let to_seen = |point: &Vector| -> Vector {
                let from = minus(*point, scene.camera.eye);
                [
                    dot(from, scene.camera.right),
                    dot(from, scene.camera.down),
                    dot(from, scene.camera.forward),
                ]
            };
            let seen: Vec<Vector> = if par_inner {
                points.par_iter().map(to_seen).collect()
            } else {
                points.iter().map(to_seen).collect()
            };
            let later_seen: Option<Vec<Vector>> = next_scene
                .zip(later_points)
                .filter(|(_, later)| later.len() == points.len())
                .map(|(next, later)| {
                    later
                        .iter()
                        .map(|point| {
                            let from = minus(*point, next.camera.eye);
                            [
                                dot(from, next.camera.right),
                                dot(from, next.camera.down),
                                dot(from, next.camera.forward),
                            ]
                        })
                        .collect()
                });
            let onto = |cut: Cut| {
                let by = scene.camera.focal / cut.seen[2] * SAMPLES as f64;
                (
                    scene.camera.center.0 * SAMPLES as f64 + cut.seen[0] * by,
                    scene.camera.center.1 * SAMPLES as f64 + cut.seen[1] * by,
                    cut,
                )
            };
            let spec_atlas =
                spec_atlas_idx[spec_i].map(|idx| (&unique_atlases[idx], atlas_level_base[idx]));
            let part_slots = &spec_part_slots[spec_i];

            let pack_range = |start: usize,
                              tris_slice: &[[u32; 3]]|
             -> (Vec<f32>, Vec<f32>, [u64; 3]) {
                let mut out = Vec::with_capacity(tris_slice.len() * stride as usize);
                let mut canon = Vec::new();
                let mut node_budget = no_nodes;
                for (offset, tri) in tris_slice.iter().enumerate() {
                    let tri_i = start + offset;
                    let corners = [0, 1, 2].map(|corner| Cut {
                        seen: seen[tri[corner] as usize],
                        of: [0, 1, 2].map(|other| if other == corner { 1.0 } else { 0.0 }),
                    });
                    let cut = cut_near(&corners, near);
                    if cut.len() < 3 {
                        continue;
                    }
                    let part_idx = mesh.part_index_of(tri_i);
                    let part = part_idx.map(|pi| &mesh.parts[pi]);
                    let color = part.map_or([1.0; 3], |p| p.color);
                    let part_has_albedo =
                        part.is_some_and(Part::needs_uv_stream) || spec_surface.is_some();
                    let (mat_slot, part_unlit) = part_idx
                        .and_then(|pi| part_slots.get(pi).copied())
                        .unwrap_or((0, false));
                    let cull_back = part.is_some_and(|p| p.double_sided == Some(false));
                    let tag_f32 = ((clip_id << 1) | u32::from(part_has_albedo)) as f32;
                    let tri_n = [
                        normals[tri[0] as usize],
                        normals[tri[1] as usize],
                        normals[tri[2] as usize],
                    ];
                    let tri_later = later_seen.as_ref().map(|ls| {
                        [
                            ls[tri[0] as usize],
                            ls[tri[1] as usize],
                            ls[tri[2] as usize],
                        ]
                    });
                    let mix3 = |arr: &[Vector; 3], of: [f64; 3]| -> Vector {
                        add(
                            add(times(arr[0], of[0]), times(arr[1], of[1])),
                            times(arr[2], of[2]),
                        )
                    };

                    // Pre-compute per-triangle albedo/PBR UV metadata (vertex colors, UVs,
                    // fallback mipmap LOD, baseColor texture index, wrap bits).
                    let (base_c0, base_c1, base_c2, tri_vc, tri_uv, tri_lod) = if part_has_albedo
                        && has_albedo
                    {
                        let vc = if let Some(sc) = spec_surface {
                            [0, 1, 2].map(|corner| {
                                let c = sc[tri[corner] as usize];
                                [f64::from(c[0]), f64::from(c[1]), f64::from(c[2])]
                            })
                        } else {
                            [0, 1, 2].map(|corner| {
                                let raw = mesh
                                    .file
                                    .as_ref()
                                    .map_or([1.0; 3], |file| file.colors[tri[corner] as usize]);
                                [
                                    f64::from(color[0] * raw[0]),
                                    f64::from(color[1] * raw[1]),
                                    f64::from(color[2] * raw[2]),
                                ]
                            })
                        };
                        let places = mesh.places(tri_i);
                        let lod = part
                            .and_then(Part::primary_texture)
                            .and_then(|tex_idx| mesh.file.as_ref()?.textures.get(tex_idx))
                            .map_or(0.0f32, |tex| {
                                let on = [cut[0], cut[1], cut[2]].map(|c| {
                                    let (x, y, _) = onto(c);
                                    let place = [0, 1].map(|axis| {
                                        (0..3)
                                            .map(|corner| c.of[corner] * places[corner][axis])
                                            .sum::<f64>()
                                    });
                                    ((x, y), place)
                                });
                                let tri_area = |[a, b, c]: [(f64, f64); 3]| {
                                    ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs()
                                };
                                let (wide, tall) = tex.size();
                                let texels = tri_area(on.map(|(_, place)| (place[0], place[1])))
                                    * (wide * tall) as f64;
                                let read = tri_area(on.map(|(screen, _)| screen));
                                if texels > 0.0 && read > 0.0 {
                                    (0.5 * (texels / read).log2()).max(0.0) as f32
                                } else {
                                    0.0
                                }
                            });
                        let (tex_plus_1, wrap_bits) =
                            match (part.and_then(|p| p.texture), spec_atlas) {
                                (Some((tex_idx, wrap)), Some((atlas, level_base))) => {
                                    if let Some(&first) = atlas.first_levels.get(tex_idx) {
                                        let entry = level_base + first + 1;
                                        (entry as f32, super::texture::wrap_bits(wrap) as f32)
                                    } else {
                                        (0.0, 0.0)
                                    }
                                }
                                _ => (0.0, 0.0),
                            };
                        (tex_plus_1, wrap_bits, 0.0, vc, places, lod)
                    } else {
                        (
                            color[0],
                            color[1],
                            color[2],
                            [[0.0; 3]; 3],
                            [[0.0; 2]; 3],
                            0.0,
                        )
                    };

                    let v0 = onto(cut[0]);
                    for last in 2..cut.len() {
                        let mut v1 = onto(cut[last - 1]);
                        let mut v2 = onto(cut[last]);
                        // Compute winding, area, and top-left edge ownership on the exact f32
                        // vertex coordinates the GPU rasterizer evaluates, so sliver silhouette
                        // triangles never flip sign when rounded from f64 to f32.
                        let (ax, ay) = (f64::from(v0.0 as f32), f64::from(v0.1 as f32));
                        let (mut bx, mut by) = (f64::from(v1.0 as f32), f64::from(v1.1 as f32));
                        let (mut cx, mut cy) = (f64::from(v2.0 as f32), f64::from(v2.1 as f32));
                        let mut area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
                        if area.abs() <= 1e-12 {
                            continue;
                        }
                        if cull_back
                            && ((!space_flipped && area > 0.0) || (space_flipped && area < 0.0))
                        {
                            continue;
                        }
                        if area < 0.0 {
                            std::mem::swap(&mut v1, &mut v2);
                            std::mem::swap(&mut bx, &mut cx);
                            std::mem::swap(&mut by, &mut cy);
                            area = -area;
                        }
                        let min_x = ax.min(bx).min(cx);
                        let max_x = ax.max(bx).max(cx);
                        let min_y = ay.min(by).min(cy);
                        let max_y = ay.max(by).max(cy);
                        if max_x < 0.5 || max_y < 0.5 || min_x >= sub_w || min_y >= sub_h {
                            continue;
                        }
                        let sx0 = (min_x - 0.5).floor().max(0.0) as u32;
                        let sx1 = ((max_x - 0.5).ceil().max(0.0) as u32).min(max_sx);
                        let sy0 = (min_y - 0.5).floor().max(0.0) as u32;
                        let sy1 = ((max_y - 0.5).ceil().max(0.0) as u32).min(max_sy);
                        if sx0 > sx1 || sy0 > sy1 {
                            continue;
                        }
                        for (budget, (sub_shift, tiles_x, tiles_y)) in
                            node_budget.iter_mut().zip(tile_grids)
                        {
                            let tx0 = sx0 >> sub_shift;
                            let tx1 = (sx1 >> sub_shift).min(tiles_x - 1);
                            let ty0 = sy0 >> sub_shift;
                            let ty1 = (sy1 >> sub_shift).min(tiles_y - 1);
                            *budget += u64::from(tx1 - tx0 + 1) * u64::from(ty1 - ty0 + 1);
                        }

                        let own0 = own_edge((bx, by), (cx, cy));
                        let own1 = own_edge((cx, cy), (ax, ay));
                        let own2 = own_edge((ax, ay), (bx, by));
                        let owns_f32 = (u32::from(own0)
                            | (u32::from(own1) << 1)
                            | (u32::from(own2) << 2)
                            | (u32::from(part_unlit) << 3)
                            | (mat_slot << 4)) as f32;

                        let n0 = unit(mix3(&tri_n, v0.2.of));
                        let n1 = unit(mix3(&tri_n, v1.2.of));
                        let n2 = unit(mix3(&tri_n, v2.2.of));

                        out.extend_from_slice(&[
                            v0.0 as f32,
                            v0.1 as f32,
                            (1.0 / v0.2.seen[2]) as f32,
                            v1.0 as f32,
                            v1.1 as f32,
                            (1.0 / v1.2.seen[2]) as f32,
                            v2.0 as f32,
                            v2.1 as f32,
                            (1.0 / v2.2.seen[2]) as f32,
                            n0[0] as f32,
                            n0[1] as f32,
                            n0[2] as f32,
                            n1[0] as f32,
                            n1[1] as f32,
                            n1[2] as f32,
                            n2[0] as f32,
                            n2[1] as f32,
                            n2[2] as f32,
                            base_c0,
                            base_c1,
                            base_c2,
                            tag_f32,
                            area as f32,
                            owns_f32,
                        ]);
                        if canonical {
                            for v in [&v0, &v1, &v2] {
                                let at = spec_rest.map_or([0.0; 3], |rest| {
                                    mix3(&tri.map(|corner| rest[corner as usize]), v.2.of)
                                });
                                canon.extend(at.map(|value| value as f32));
                            }
                            let unknown = if spec_rest.is_some() {
                                0
                            } else {
                                gauge_raster::zbuf::CANON_REST_UNKNOWN
                            };
                            canon.push(f32::from_bits(tri_i as u32 | unknown));
                        }
                        if has_motion {
                            if let Some(ref tl) = tri_later {
                                let l0 = mix3(tl, v0.2.of);
                                let l1 = mix3(tl, v1.2.of);
                                let l2 = mix3(tl, v2.2.of);
                                out.extend_from_slice(&[
                                    l0[0] as f32,
                                    l0[1] as f32,
                                    l0[2] as f32,
                                    l1[0] as f32,
                                    l1[1] as f32,
                                    l1[2] as f32,
                                    l2[0] as f32,
                                    l2[1] as f32,
                                    l2[2] as f32,
                                    0.0,
                                    0.0,
                                    0.0,
                                ]);
                            } else {
                                out.extend_from_slice(&[0.0; 12]);
                            }
                        }
                        if has_albedo {
                            if part_has_albedo {
                                let c0 = mix3(&tri_vc, v0.2.of);
                                let c1 = mix3(&tri_vc, v1.2.of);
                                let c2 = mix3(&tri_vc, v2.2.of);
                                let mix2 = |of: [f64; 3]| -> [f32; 2] {
                                    [
                                        (tri_uv[0][0] * of[0]
                                            + tri_uv[1][0] * of[1]
                                            + tri_uv[2][0] * of[2])
                                            as f32,
                                        (tri_uv[0][1] * of[0]
                                            + tri_uv[1][1] * of[1]
                                            + tri_uv[2][1] * of[2])
                                            as f32,
                                    ]
                                };
                                let uv0 = mix2(v0.2.of);
                                let uv1 = mix2(v1.2.of);
                                let uv2 = mix2(v2.2.of);
                                out.extend_from_slice(&[
                                    c0[0] as f32,
                                    c0[1] as f32,
                                    c0[2] as f32,
                                    c1[0] as f32,
                                    c1[1] as f32,
                                    c1[2] as f32,
                                    c2[0] as f32,
                                    c2[1] as f32,
                                    c2[2] as f32,
                                    uv0[0],
                                    uv0[1],
                                    uv1[0],
                                    uv1[1],
                                    uv2[0],
                                    uv2[1],
                                    tri_lod,
                                ]);
                            } else {
                                out.extend_from_slice(&[0.0; 16]);
                            }
                        }
                    }
                }
                (out, canon, node_budget)
            };

            if par_inner {
                const CHUNK: usize = 512;
                let sub_chunks: Vec<(Vec<f32>, Vec<f32>, [u64; 3])> = mesh_tris
                    .par_chunks(CHUNK)
                    .enumerate()
                    .map(|(chunk_i, slice)| pack_range(chunk_i * CHUNK, slice))
                    .collect();
                let total_f: usize = sub_chunks.iter().map(|(v, _, _)| v.len()).sum();
                let total_n = sub_chunks
                    .iter()
                    .fold(no_nodes, |all, (_, _, n)| summed(all, *n));
                let mut out = Vec::with_capacity(total_f);
                let mut canon = Vec::new();
                for (sub, sub_canon, _) in sub_chunks {
                    out.extend_from_slice(&sub);
                    canon.extend_from_slice(&sub_canon);
                }
                (out, canon, total_n)
            } else {
                pack_range(0, mesh_tris)
            }
        })
        .collect();

    let total_floats: usize = chunks.iter().map(|(v, _, _)| v.len()).sum();
    let nodes = chunks
        .iter()
        .fold(no_nodes, |all, (_, _, n)| summed(all, *n));
    let tile_shift = gauge_gpu::depth::raster_tile_shift(nodes);
    let total_nodes = gauge_gpu::depth::RASTER_TILE_SHIFTS
        .iter()
        .zip(nodes)
        .find_map(|(shift, nodes)| (*shift == tile_shift).then_some(nodes))
        .unwrap_or(0);
    let mut tris = Vec::with_capacity(total_floats);
    let mut canon = Vec::new();
    for (chunk, chunk_canon, _) in chunks {
        tris.extend_from_slice(&chunk);
        canon.extend_from_slice(&chunk_canon);
    }
    PackedMeshTris {
        tris,
        stride,
        tile_shift,
        max_nodes: u32::try_from(total_nodes).unwrap_or(u32::MAX),
        textures,
        part_materials,
        canonical: canon,
    }
}

#[inline]
fn lin_to_srgb1(x: f32) -> f32 {
    let c = x.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn decode_normal_rgba(p: [f32; 4]) -> [f32; 3] {
    let inv_a = 1.0 / p[3].max(1e-6);
    [
        lin_to_srgb1(p[0] * inv_a) * 2.0 - 1.0,
        lin_to_srgb1(p[1] * inv_a) * 2.0 - 1.0,
        lin_to_srgb1(p[2] * inv_a) * 2.0 - 1.0,
    ]
}

/// CPU reference implementation of native 3D anime ink contours matching `distance.wgsl::ink_contour`
/// and `distance.wgsl::dilate_depth`:
/// 1. Interior differential-geometry crease & suggestive-contour ink from camera-space `normals`.
/// 2. Anti-aliased outer silhouette contour composited under the foreground, plus depth dilation so
///    multi-layer `by_depth` occlusion treats outer ink at the mesh's own foreground depth.
///
/// Uses an exact $O(\text{roi\_w} \cdot \text{roi\_h})$ separable morphological presence pre-filter
/// restricted to `within` expanded by `r_max` so empty background pixels take $O(1)$ time with
/// bit-identical results to the full-frame disk search.
pub(in crate::draw) fn apply_ink_contour(
    picture: &mut Image,
    normals: Option<&Image>,
    depth: &mut [f32],
    within: &Within,
    ink_px: f32,
    ink_color: [f32; 4],
) {
    let ink_a = ink_color[3];
    if !ink_px.is_finite() || ink_px <= 0.0 || ink_a <= 0.0 {
        return;
    }
    let w = picture.w;
    let h = picture.h;
    if w == 0 || h == 0 || within.columns.is_empty() || within.rows.is_empty() {
        return;
    }
    let step_i = ((ink_px * 0.35 + 0.5).floor() as isize).clamp(1, 2);
    let limit = ink_px + 0.5;
    let limit2 = limit * limit;
    let r_max = (ink_px.ceil() as isize + 1).clamp(1, 12);
    let pad = r_max as usize;
    let y0 = within.rows.start.saturating_sub(pad);
    let y1 = (within.rows.end + pad).min(h);
    let x0 = within.columns.start.saturating_sub(pad);
    let x1 = (within.columns.end + pad).min(w);
    let roi_w = x1.saturating_sub(x0);
    let roi_h = y1.saturating_sub(y0);
    if roi_w == 0 || roi_h == 0 {
        return;
    }

    // Clone only the active vertical strip `[y0..y1]` instead of the full canvas.
    let src_strip = picture.px[y0 * w * 4..y1 * w * 4].to_vec();
    let depth_strip = depth[y0 * w..y1 * w].to_vec();

    // Exact separable 1D sliding-window morphological dilation of `(alpha > 0 || depth < 1e29)`
    // over `±r_max`: skips the disk search on ~97% of background pixels with zero approximation.
    let mut row_has = vec![0u8; roi_h * roi_w];
    row_has
        .par_chunks_mut(roi_w)
        .enumerate()
        .for_each(|(ry, out_rh)| {
            let y_abs = y0 + ry;
            let row_px_off = (y_abs - y0) * w * 4;
            let row_d_off = (y_abs - y0) * w;
            let is_fg = |x_abs: usize| -> i32 {
                i32::from(
                    src_strip[row_px_off + x_abs * 4 + 3] > 0.0
                        || depth_strip[row_d_off + x_abs] < 1e29,
                )
            };
            let mut cnt = 0i32;
            let init_lo = x0.saturating_sub(pad);
            let init_hi = (x0 + pad).min(w - 1);
            for cx in init_lo..=init_hi {
                cnt += is_fg(cx);
            }
            for (rx, slot) in out_rh.iter_mut().enumerate() {
                let x_abs = x0 + rx;
                *slot = u8::from(cnt > 0);
                if x_abs >= pad {
                    cnt -= is_fg(x_abs - pad);
                }
                let next_hi = x_abs + pad + 1;
                if next_hi < w {
                    cnt += is_fg(next_hi);
                }
            }
        });
    let mut box_has = vec![0u8; roi_h * roi_w];
    for rx in 0..roi_w {
        let mut cnt = 0i32;
        let init_hi = pad.min(roi_h - 1);
        for ry in 0..=init_hi {
            cnt += i32::from(row_has[ry * roi_w + rx]);
        }
        for ry in 0..roi_h {
            box_has[ry * roi_w + rx] = u8::from(cnt > 0);
            if ry >= pad {
                cnt -= i32::from(row_has[(ry - pad) * roi_w + rx]);
            }
            let next_hi = ry + pad + 1;
            if next_hi < roi_h {
                cnt += i32::from(row_has[next_hi * roi_w + rx]);
            }
        }
    }

    let ink_straight = [
        ink_color[0] / ink_a.max(1e-6),
        ink_color[1] / ink_a.max(1e-6),
        ink_color[2] / ink_a.max(1e-6),
    ];
    let scale_interior = (ink_px / 1.5).clamp(0.0, 1.0) * 0.78;
    let w_i = w as isize;
    let h_i = h as isize;

    let read_strip = |x: isize, y: isize| -> [f32; 4] {
        let idx = (((y as usize) - y0) * w + (x as usize)) * 4;
        [
            src_strip[idx],
            src_strip[idx + 1],
            src_strip[idx + 2],
            src_strip[idx + 3],
        ]
    };
    let read_norm = |buf: &[f32], x: isize, y: isize| -> [f32; 4] {
        let idx = ((y as usize) * w + (x as usize)) * 4;
        [buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3]]
    };

    picture.px[y0 * w * 4..y1 * w * 4]
        .par_chunks_mut(w * 4)
        .zip(depth[y0 * w..y1 * w].par_chunks_mut(w))
        .enumerate()
        .for_each(|(ry, (out_row, out_depth_row))| {
            let y_u = y0 + ry;
            let y = y_u as isize;
            for rx in 0..roi_w {
                let x_u = x0 + rx;
                if box_has[ry * roi_w + rx] == 0 {
                    continue;
                }
                let x = x_u as isize;
                let pic = read_strip(x, y);
                let mut inked = pic;

                if pic[3] >= 0.5
                    && let Some(n_img) = normals
                {
                    let nc_raw = read_norm(&n_img.px, x, y);
                    if nc_raw[3] >= 0.5 {
                        let nc = decode_normal_rgba(nc_raw);
                        let mut dn = 0.0f32;
                        let mut gz = 0.0f32;
                        for (ox, oy) in [(-step_i, 0), (step_i, 0), (0, -step_i), (0, step_i)] {
                            let nx = (x + ox).clamp(0, w_i - 1);
                            let ny = (y + oy).clamp(0, h_i - 1);
                            let nb_raw = read_norm(&n_img.px, nx, ny);
                            if nb_raw[3] >= 0.5 {
                                let nn = decode_normal_rgba(nb_raw);
                                let diff = [nc[0] - nn[0], nc[1] - nn[1], nc[2] - nn[2]];
                                let len =
                                    (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])
                                        .sqrt();
                                dn = dn.max(len);
                                gz = gz.max((nc[2] - nn[2]).abs());
                            }
                        }
                        let edge = dn + 0.65 * gz * (1.0 - nc[2].clamp(0.0, 1.0));
                        let ue = ((edge - 0.55) / 0.40).clamp(0.0, 1.0);
                        let interior = ue * ue * (3.0 - 2.0 * ue) * scale_interior;
                        let t = interior * ink_a;
                        for c in 0..3 {
                            inked[c] = pic[c] * (1.0 - t) + (ink_straight[c] * pic[3]) * t;
                        }
                    }
                }

                let d0 = depth_strip[ry * w + x_u];
                let need_sil = inked[3] < 0.999;
                let need_depth = d0 >= 1e29;
                let mut out_col = inked;
                if need_sil || need_depth {
                    let mut sil_cov = 0.0f32;
                    let mut best_d = f32::INFINITY;
                    let dy_lo = (-r_max).max(y0 as isize - y);
                    let dy_hi = r_max.min(y1 as isize - 1 - y);
                    for dy in dy_lo..=dy_hi {
                        let ny = y + dy;
                        if ny < 0 || ny >= h_i {
                            continue;
                        }
                        let ny_rel = (ny as usize) - y0;
                        let dy2 = (dy * dy) as f32;
                        for dx in -r_max..=r_max {
                            let r2 = dy2 + (dx * dx) as f32;
                            if r2 > limit2 {
                                continue;
                            }
                            let nx = x + dx;
                            if nx < 0 || nx >= w_i {
                                continue;
                            }
                            let nx_u = nx as usize;
                            if need_sil {
                                let na = src_strip[(ny_rel * w + nx_u) * 4 + 3];
                                if na > 0.0 {
                                    let cov = na * (limit - r2.sqrt()).clamp(0.0, 1.0);
                                    sil_cov = sil_cov.max(cov);
                                }
                            }
                            if need_depth {
                                let dn = depth_strip[ny_rel * w + nx_u];
                                if dn < best_d {
                                    best_d = dn;
                                }
                            }
                        }
                    }
                    if need_sil {
                        let inv_a = (1.0 - inked[3]).max(0.0);
                        for c in 0..4 {
                            out_col[c] = inked[c] + (ink_color[c] * sil_cov) * inv_a;
                        }
                    }
                    if need_depth {
                        out_depth_row[x_u] = best_d;
                    }
                }
                let base = x_u * 4;
                out_row[base..base + 4].copy_from_slice(&out_col);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solids_are_closed_and_face_outward() {
        let build = |kind: &str, size: Vector| {
            let (geo, open) = Mesh::atomic_seed_geo(kind, size);
            Mesh::from_geo_table(&geo, [1.0; 3], None, open)
        };
        for mesh in [
            build("box", [1.0, 2.0, 3.0]),
            build("sphere", [1.0, 2.0, 3.0]),
            build("tube", [1.0, 2.0, 3.0]),
        ] {
            assert_eq!(mesh.parts.len(), 1);
            assert_eq!(mesh.parts[0].end, mesh.triangles.len());
            // Every corner faces away from the middle, and is within the box it was asked to fill.
            for (point, normal) in mesh.points.iter().zip(&mesh.normals) {
                assert!((dot(*normal, *normal) - 1.0).abs() < 1e-9);
                assert!(dot(*point, *normal) >= -1e-9, "{point:?} faces {normal:?}");
                assert!(
                    point[0].abs() <= 0.5 + 1e-9
                        && point[1].abs() <= 1.0 + 1e-9
                        && point[2].abs() <= 1.5 + 1e-9
                );
            }
            // Closed: every edge between two different places is one of two triangles, counted by
            // where its ends are, since a corner is told again for each way it faces.
            assert!(
                super::super::gltf::closes(&mesh.points, &mesh.triangles),
                "an edge is open"
            );
            assert!(mesh.closed());
        }
        // One with no size one way has nothing inside it, and one with a side taken off is open.
        assert!(!build("box", [1.0, 0.0, 3.0]).closed());
        let mut open = build("box", [1.0, 2.0, 3.0]);
        open.triangles.truncate(open.triangles.len() - 2);
        assert!(!super::super::gltf::closes(&open.points, &open.triangles));
        assert!(!super::super::gltf::closes(&[], &[]));
    }

    /// The triangles of `mesh` in a world of pixels, turned `turn` degrees about the way down
    /// and with its middle at `place`, as what stands in a light's way.
    fn standing(clip: &str, opacity: f32, mesh: &Mesh, turn: f64, place: Vector) -> Standing {
        let (sin, cos) = turn.to_radians().sin_cos();
        let corners = mesh
            .triangles
            .iter()
            .map(|triangle| {
                triangle.map(|corner| {
                    let [x, y, z] = mesh.points[corner as usize];
                    add([x * cos + z * sin, y, z * cos - x * sin], place)
                })
            })
            .collect();
        Standing::over(Id::new(clip).unwrap(), opacity, corners)
    }

    #[test]
    fn a_ray_through_the_tree_meets_what_it_meets_of_every_triangle() {
        // A sphere has triangles enough for a tree some levels deep.
        let (geo, open) = Mesh::atomic_seed_geo("sphere", [100.0, 140.0, 80.0]);
        let sphere = Mesh::from_geo_table(&geo, [1.0; 3], None, open);
        let sphere = standing("sphere", 1.0, &sphere, 0.0, [10.0, -20.0, 30.0]);
        assert!(sphere.tree.nodes.len() > 100);
        let (mut met, mut passed) = (0, 0);
        for step in 0..400 {
            // From all around it, toward it and beside it.
            let turn = f64::from(step) * 0.7;
            let at = [
                150.0 * turn.cos(),
                120.0 * (turn * 0.37).sin(),
                150.0 * turn.sin(),
            ];
            let toward = [
                10.0 + 70.0 * (turn * 1.3).sin(),
                -20.0 + 90.0 * (turn * 0.9).cos(),
                30.0 + 60.0 * (turn * 0.53).sin(),
            ];
            let way = unit(minus(toward, at));
            for reach in [f64::INFINITY, 140.0] {
                let every =
                    (0..sphere.triangles.len()).any(|which| sphere.stops(which, at, way, reach));
                let found = sphere.meets(at, way, &over(way), reach);
                assert_eq!(found.is_some(), every, "from {at:?} along {way:?}");
                if every {
                    met += 1;
                } else {
                    passed += 1;
                }
                // And the first it meets is the nearest of them all.
                let nearest = sphere
                    .triangles
                    .iter()
                    .filter_map(|triangle| along(at, way, triangle))
                    .filter(|along| *along >= 0.0 && *along <= reach)
                    .min_by(f64::total_cmp);
                let first = sphere.first(at, way, reach).map(|(along, _)| along);
                assert_eq!(first, nearest, "from {at:?} along {way:?}");
            }
        }
        assert!(met > 100 && passed > 100, "{met} {passed}");
    }

    #[test]
    fn a_camera_looking_straight_up_or_down_is_all_pan_and_no_roll() {
        use gauge_geom::lie::Quat;
        let off = |a: Vector, b: Vector| dot(minus(a, b), minus(a, b)).sqrt();
        // How far apart two turns are, in degrees, the nearer way round.
        let apart = |a: f64, b: f64| {
            let around = (a - b).rem_euclid(360.0);
            around.min(360.0 - around)
        };
        for up in [1.0, -1.0] {
            for (heading, rolled) in [(0.0, 0.0), (17.0, 0.0), (135.0, 25.0), (-60.0, -140.0)] {
                // Straight up or down, and short of it by degrees too few for a tilt to tell.
                for short in [0.0, 1e-9, 1e-7, 1e-5, 1e-3] {
                    let asked = Quat::from_euler_yxz_deg(up * (90.0 - short), heading, rolled);
                    let [right, _, forward] = asked.to_basis();
                    let (tilt, pan, roll) = super::world::turns_of(right, forward);
                    // A camera turned as it says is the camera it was asked of.
                    let [right_again, _, forward_again] =
                        Quat::from_euler_yxz_deg(tilt, pan, roll).to_basis();
                    assert!(
                        off(right_again, right) < 1e-6 && off(forward_again, forward) < 1e-6,
                        "{up} {heading} {rolled} {short}: {tilt} {pan} {roll}"
                    );
                    // What rounding leaves of where it looks, across and away, does not say
                    // how much of its turn is pan and how much is roll.
                    for [across, away] in [[1e-16, 0.0], [0.0, 1e-16], [-1e-16, 1e-16]] {
                        let rounded = [forward[0] + across, forward[1], forward[2] + away];
                        let (_, pan_rounded, roll_rounded) = super::world::turns_of(right, rounded);
                        assert!(
                            apart(pan_rounded, pan) < 1e-5 && apart(roll_rounded, roll) < 1e-5,
                            "{up} {heading} {rolled} {short}: {pan} {roll} and {pan_rounded} {roll_rounded}"
                        );
                    }
                    if short == 0.0 {
                        assert_eq!(roll, 0.0, "{up} {heading} {rolled}: {pan}");
                    }
                }
            }
        }
    }

    #[test]
    fn builtin_procedural_meshes_carry_valid_nondegenerate_uvs() {
        let size = [1.2, 1.8, 2.4];
        for name in ["box", "grid", "sphere", "tube", "line"] {
            let (geo, open) = Mesh::atomic_seed_geo(name, size);
            let mesh = Mesh::from_geo_table(&geo, [1.0; 3], None, open);
            assert_eq!(mesh.uvs.len(), mesh.points.len(), "{name}: uv count");
            assert!(!mesh.triangles.is_empty(), "{name}: empty triangles");
            for (i, &[u, v]) in mesh.uvs.iter().enumerate() {
                assert!(
                    u.is_finite()
                        && v.is_finite()
                        && (-1e-6..=1.0 + 1e-6).contains(&u)
                        && (-1e-6..=1.0 + 1e-6).contains(&v),
                    "{name}: uv[{i}] = [{u}, {v}] out of [0, 1]^2"
                );
            }
            if name != "line" {
                for ti in 0..mesh.triangles.len() {
                    let [a, b, c] = mesh.places(ti);
                    let area2 =
                        ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs();
                    assert!(
                        area2 > 1e-8,
                        "{name}: triangle {ti} has degenerate UV area2={area2} ({a:?}, {b:?}, {c:?})"
                    );
                }
            }
        }
    }

    /// A box as it was kept before the shared tree kept it: about what, the run it holds where
    /// it is not halved, and the box after it and all in it.
    type BoxedBefore = (Vector, Vector, Option<(usize, usize)>, usize);

    /// The tree as it was halved here before [`Tree`] built it, written out, kept to hold what
    /// is built now to its boxes and its order.
    fn halved_before<T>(
        things: &mut [T],
        (from, to): (usize, usize),
        few: usize,
        about: &impl Fn(&T) -> (Vector, Vector),
        middle: &impl Fn(&T, usize) -> f64,
        boxes: &mut Vec<BoxedBefore>,
    ) {
        let (mut least, mut most) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for thing in &things[from..to] {
            let (low, high) = about(thing);
            for axis in 0..3 {
                least[axis] = least[axis].min(low[axis]);
                most[axis] = most[axis].max(high[axis]);
            }
        }
        let own = boxes.len();
        boxes.push((least, most, Some((from, to)), 0));
        if to - from > few {
            let axis = (0..3)
                .max_by(|a, b| (most[*a] - least[*a]).total_cmp(&(most[*b] - least[*b])))
                .unwrap_or(0);
            let half = from + (to - from) / 2;
            things[from..to].select_nth_unstable_by(half - from, |a, b| {
                middle(a, axis).total_cmp(&middle(b, axis))
            });
            halved_before(things, (half, to), few, about, middle, boxes);
            halved_before(things, (from, half), few, about, middle, boxes);
            boxes[own].2 = None;
        }
        boxes[own].3 = boxes.len();
    }

    fn box_bits(
        least: Vector,
        most: Vector,
        run: Option<(usize, usize)>,
        after: usize,
    ) -> [u64; 9] {
        let (from, to) = run.map_or((u64::MAX, u64::MAX), |(from, to)| (from as u64, to as u64));
        let (least, most) = (least.map(f64::to_bits), most.map(f64::to_bits));
        [
            least[0],
            least[1],
            least[2],
            most[0],
            most[1],
            most[2],
            from,
            to,
            after as u64,
        ]
    }

    fn tree_bits(tree: &Tree) -> Vec<[u64; 9]> {
        tree.nodes
            .iter()
            .map(|boxed| box_bits(boxed.min, boxed.max, boxed.leaf, boxed.skip))
            .collect()
    }

    fn before_bits(boxes: &[BoxedBefore]) -> Vec<[u64; 9]> {
        boxes
            .iter()
            .map(|(least, most, run, after)| box_bits(*least, *most, *run, *after))
            .collect()
    }

    struct Seeded(u64);

    impl Seeded {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn within(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (self.next() >> 11) as f64 / (1u64 << 53) as f64 * (hi - lo)
        }

        /// `count` small triangles anywhere within `scale` of the middle.
        fn soup(&mut self, count: usize, scale: f64) -> Vec<[Vector; 3]> {
            (0..count)
                .map(|_| {
                    let middle = [0, 1, 2].map(|_| self.within(-scale, scale));
                    [0, 1, 2].map(|_| middle.map(|at| at + self.within(-0.3, 0.3)))
                })
                .collect()
        }
    }

    /// Whether what stands over `corners` has, to the bit, the boxes and the order of its
    /// triangles that halving them as before gives.
    fn stands_as_before(name: &str, corners: &[[Vector; 3]]) {
        let stands = Standing::over(Id::new("a").unwrap(), 1.0, corners.to_vec());
        let mut before = corners.to_vec();
        let mut boxes = Vec::new();
        let all = (0, before.len());
        halved_before(
            &mut before,
            all,
            LEAF,
            &|triangle: &[Vector; 3]| {
                let (mut least, mut most) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                for corner in triangle {
                    for axis in 0..3 {
                        least[axis] = least[axis].min(corner[axis]);
                        most[axis] = most[axis].max(corner[axis]);
                    }
                }
                (least, most)
            },
            &|triangle: &[Vector; 3], axis| {
                triangle[0][axis] + triangle[1][axis] + triangle[2][axis]
            },
            &mut boxes,
        );
        assert_eq!(
            tree_bits(&stands.tree),
            before_bits(&boxes),
            "{name}: the boxes"
        );
        let bits = |triangles: &[[Vector; 3]]| -> Vec<u64> {
            triangles
                .iter()
                .flatten()
                .flatten()
                .map(|x| x.to_bits())
                .collect()
        };
        let before: Vec<[Vector; 3]> = before
            .into_iter()
            .map(|[a, b, c]| [a, minus(b, a), minus(c, a)])
            .collect();
        assert_eq!(
            bits(&stands.triangles),
            bits(&before),
            "{name}: the order of the triangles"
        );
    }

    #[test]
    fn the_shared_tree_halves_triangles_as_they_were_halved_here() {
        let mut rng = Seeded(0x2545_f491_4f6c_dd1d);
        // Soups of every size across a leaf and well past it.
        for count in (0..=40).chain([63, 64, 65, 127, 128, 129, 300, 1000, 5000, 30_000]) {
            for rep in 0..(if count <= 300 { 20 } else { 3 }) {
                stands_as_before(&format!("soup {count}/{rep}"), &rng.soup(count, 5.0));
            }
        }
        // The meshes the generators make, turned and placed.
        for kind in ["box", "grid", "sphere", "tube", "line"] {
            for (turn, place) in [
                (0.0, [0.0; 3]),
                (33.0, [10.0, -20.0, 30.0]),
                (90.0, [0.5, 0.25, -7.0]),
            ] {
                let (geo, open) = Mesh::atomic_seed_geo(kind, [100.0, 140.0, 80.0]);
                let mesh = Mesh::from_geo_table(&geo, [1.0; 3], None, open);
                let (sin, cos) = f64::to_radians(turn).sin_cos();
                let corners: Vec<[Vector; 3]> = mesh
                    .triangles
                    .iter()
                    .map(|triangle| {
                        triangle.map(|corner| {
                            let [x, y, z] = mesh.points[corner as usize];
                            add([x * cos + z * sin, y, z * cos - x * sin], place)
                        })
                    })
                    .collect();
                stands_as_before(&format!("{kind} turned {turn}"), &corners);
            }
        }
        // A flat grid: no extent along one axis, and whole rows of equal middles at every cut.
        for n in [1usize, 2, 3, 5, 8, 16, 64] {
            let corners: Vec<[Vector; 3]> = (0..n)
                .flat_map(|iy| (0..n).map(move |ix| (ix as f64, iy as f64)))
                .flat_map(|(x, y)| {
                    [
                        [[x, y, 0.0], [x + 1.0, y, 0.0], [x, y + 1.0, 0.0]],
                        [
                            [x + 1.0, y, 0.0],
                            [x + 1.0, y + 1.0, 0.0],
                            [x, y + 1.0, 0.0],
                        ],
                    ]
                })
                .collect();
            stands_as_before(&format!("flat grid {n}"), &corners);
        }
        // One triangle many times over; triangles of no area; all at one place; zeros of either
        // sign, which are equal as numbers and not as the comparison has them.
        for count in [1usize, 2, 8, 9, 16, 17, 33, 100, 1000] {
            let each = |make: &dyn Fn(usize) -> [Vector; 3]| -> Vec<[Vector; 3]> {
                (0..count).map(make).collect()
            };
            stands_as_before(
                &format!("copies {count}"),
                &each(&|_| [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            );
            stands_as_before(
                &format!("points {count}"),
                &each(&|k| [[k as f64, 1.0, 2.0]; 3]),
            );
            stands_as_before(
                &format!("lines {count}"),
                &each(&|k| {
                    let k = (k % 5) as f64;
                    [[k, 0.0, 0.0], [k + 1.0, 0.0, 0.0], [k + 2.0, 0.0, 0.0]]
                }),
            );
            stands_as_before(&format!("one place {count}"), &each(&|_| [[3.0; 3]; 3]));
            stands_as_before(
                &format!("signed zeros {count}"),
                &each(&|k| {
                    if k % 2 == 0 {
                        [[0.0, -0.0, 0.0]; 3]
                    } else {
                        [[-0.0, 0.0, -0.0]; 3]
                    }
                }),
            );
            stands_as_before(
                &format!("mixed zeros {count}"),
                &each(&|k| {
                    let z = if k % 3 == 0 { -0.0 } else { 0.0 };
                    [[z, k as f64 % 2.0, z], [z, 1.0, z], [z, 0.0, -z]]
                }),
            );
        }
        // What is not a number or has no end among the corners, which nothing here leaves out.
        for count in [3usize, 9, 40, 400, 4000] {
            for rep in 0..5 {
                let mut corners = rng.soup(count, 5.0);
                for (k, triangle) in corners.iter_mut().enumerate() {
                    match (k + rep) % 6 {
                        0 => triangle[k % 3][k % 3] = f64::NAN,
                        2 => triangle[k % 3][(k + 1) % 3] = f64::INFINITY,
                        4 => triangle[(k + 1) % 3][k % 3] = f64::NEG_INFINITY,
                        5 if rep > 2 => triangle[0] = [-f64::NAN, f64::NAN, f64::MAX],
                        _ => {}
                    }
                }
                stands_as_before(&format!("not finite {count}/{rep}"), &corners);
            }
        }
    }

    #[test]
    fn the_shared_tree_halves_a_scenes_meshes_as_they_were_halved_here() {
        let mut rng = Seeded(0x9e37_79b9_7f4a_7c15);
        for count in (0..=40).chain([100, 1000]) {
            for rep in 0..10 {
                let made: Vec<(String, Vec<[Vector; 3]>)> = (0..count)
                    .map(|k| {
                        // The last five on a lattice, so that many boxes have the same middles;
                        // the very last with meshes of no triangles, whose boxes are nowhere.
                        let place = if rep < 5 {
                            [0, 1, 2].map(|_| rng.within(-50.0, 50.0))
                        } else {
                            [
                                (rng.next() % 3) as f64 * 10.0,
                                (rng.next() % 2) as f64 * 10.0,
                                0.0,
                            ]
                        };
                        let triangles = if rep == 9 {
                            0
                        } else {
                            1 + (rng.next() % 12) as usize
                        };
                        let corners = if rep < 5 {
                            rng.soup(triangles, 1.0)
                        } else {
                            vec![[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]; triangles]
                        };
                        let corners = corners
                            .into_iter()
                            .map(|triangle| triangle.map(|corner| add(corner, place)))
                            .collect();
                        (format!("m{k}"), corners)
                    })
                    .collect();
                let list = || -> Vec<Standing> {
                    made.iter()
                        .map(|(id, corners)| {
                            Standing::over(Id::new(id).unwrap(), 0.5, corners.clone())
                        })
                        .collect()
                };
                let in_the_way = InTheWay::of(list());
                let mut before = list();
                let mut boxes = Vec::new();
                let all = (0, before.len());
                halved_before(
                    &mut before,
                    all,
                    1,
                    &|mesh: &Standing| mesh.about(),
                    &|mesh: &Standing, axis| {
                        let (least, most) = mesh.about();
                        least[axis] + most[axis]
                    },
                    &mut boxes,
                );
                let name = format!("scene of {count}/{rep}");
                assert_eq!(
                    tree_bits(&in_the_way.tree),
                    before_bits(&boxes),
                    "{name}: the boxes"
                );
                let clips = |meshes: &[Standing]| {
                    meshes
                        .iter()
                        .map(|mesh| mesh.clip.to_string())
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    clips(&in_the_way.meshes),
                    clips(&before),
                    "{name}: the order of the meshes"
                );
            }
        }
    }
}
