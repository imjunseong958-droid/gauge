//! Sparse narrow-band Signed Distance Field (`SparseSdf`) with $8^3$ leaf blocks and Surface Nets
//! iso-surface extraction.
//!
//! Inspired by OpenVDB (Museth 2013):
//! - Space is partitioned into $8 \times 8 \times 8 = 512$-voxel leaves keyed by integer leaf
//!   coordinates `[lx, ly, lz]` inside a deterministic [`BTreeMap`].
//! - Exterior space is implicit (`+band`); completely interior leaves are tile-compressed as
//!   [`LeafState::Inside`] (`-band`, zero dense allocation); only narrow-band leaves near the
//!   zero level set allocate `[f32; 512]`.
//! - Supports exact mesh-to-SDF conversion (exact triangle distance + robust inside/outside test),
//!   analytic SDF construction, exact and $C^1$ polynomial-smooth CSG booleans (`union`,
//!   `subtract`, `intersect`), morphological `offset`, mean-curvature level-set smoothing, and
//!   watertight quad-manifold Surface Nets meshing (`to_geo_surface_nets`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::bvh::{try_unit3, TriangleBvh};
use crate::geo::{AttrColumn, GeoError, GeoTable};

/// Log2 of the $8 \times 8 \times 8$ leaf dimension.
const LEAF_SHIFT: i32 = 3;
/// Side length of one sparse leaf block ($8$ voxels).
pub const LEAF_DIM: i32 = 1 << LEAF_SHIFT;
const LEAF_MASK: i32 = LEAF_DIM - 1;
/// Voxel count in one dense leaf block ($8^3 = 512$).
pub const LEAF_VOXELS: usize = (LEAF_DIM * LEAF_DIM * LEAF_DIM) as usize;
/// Safety cap on total dense leaf allocations to guard against mistyped tiny voxel sizes.
const MAX_DENSE_LEAVES: usize = 65_536;

/// One sparse $8^3$ tile in [`SparseSdf`].
#[derive(Clone, Debug, PartialEq)]
enum LeafState {
    /// Every voxel in this $8^3$ block lies deep inside the solid (`-band`).
    Inside,
    /// Narrow-band block storing signed distance values in `[x + 8*y + 64*z]` order.
    Dense(Box<[f32; LEAF_VOXELS]>),
}

/// Sparse narrow-band 3D Signed Distance Field (negative inside, zero on surface, positive outside).
#[derive(Clone, Debug, PartialEq)]
pub struct SparseSdf {
    voxel_size: f64,
    half_width_voxels: f64,
    leaves: BTreeMap<[i32; 3], LeafState>,
}

/// CSG Boolean operator between two [`SparseSdf`] volumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BooleanOp {
    Union,
    Subtract,
    Intersect,
}

#[inline]
fn leaf_and_local(ix: i32, iy: i32, iz: i32) -> ([i32; 3], usize) {
    let lx = ix.div_euclid(LEAF_DIM);
    let ly = iy.div_euclid(LEAF_DIM);
    let lz = iz.div_euclid(LEAF_DIM);
    let ox = (ix & LEAF_MASK) as usize;
    let oy = (iy & LEAF_MASK) as usize;
    let oz = (iz & LEAF_MASK) as usize;
    ([lx, ly, lz], ox + (oy << 3) + (oz << 6))
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn mul3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

impl SparseSdf {
    /// Create an empty exterior-only sparse SDF with the given voxel size and narrow-band width.
    pub fn new(voxel_size: f64, half_width_voxels: f64) -> Result<Self, GeoError> {
        if !voxel_size.is_finite() || voxel_size <= 0.0 {
            return Err(GeoError::InvalidParameter {
                op: "SparseSdf::new",
                reason: format!("voxel_size must be finite and > 0, got {voxel_size}"),
            });
        }
        if !half_width_voxels.is_finite() || half_width_voxels < 1.5 {
            return Err(GeoError::InvalidParameter {
                op: "SparseSdf::new",
                reason: format!(
                    "half_width_voxels must be finite and >= 1.5, got {half_width_voxels}"
                ),
            });
        }
        Ok(Self {
            voxel_size,
            half_width_voxels,
            leaves: BTreeMap::new(),
        })
    }

    #[inline]
    pub fn voxel_size(&self) -> f64 {
        self.voxel_size
    }

    #[inline]
    pub fn half_width_voxels(&self) -> f64 {
        self.half_width_voxels
    }

    /// World-space narrow-band clamp distance `half_width_voxels * voxel_size`.
    #[inline]
    pub fn background(&self) -> f64 {
        self.half_width_voxels * self.voxel_size
    }

    /// Number of dense narrow-band $8^3$ leaves currently allocated.
    pub fn dense_leaf_count(&self) -> usize {
        self.leaves
            .values()
            .filter(|l| matches!(l, LeafState::Dense(_)))
            .count()
    }

    /// Number of compressed all-inside $8^3$ leaves.
    pub fn inside_leaf_count(&self) -> usize {
        self.leaves
            .values()
            .filter(|l| matches!(l, LeafState::Inside))
            .count()
    }

    /// Tight world-space bounding box `(min, max)` enclosing all active $8^3$ leaves, or `None`
    /// if the sparse SDF is completely empty.
    pub fn world_bounds(&self) -> Option<([f64; 3], [f64; 3])> {
        if self.leaves.is_empty() {
            return None;
        }
        let mut lo = [i32::MAX; 3];
        let mut hi = [i32::MIN; 3];
        for &[lx, ly, lz] in self.leaves.keys() {
            lo[0] = lo[0].min(lx);
            lo[1] = lo[1].min(ly);
            lo[2] = lo[2].min(lz);
            hi[0] = hi[0].max(lx + 1);
            hi[1] = hi[1].max(ly + 1);
            hi[2] = hi[2].max(lz + 1);
        }
        let step = LEAF_DIM as f64 * self.voxel_size;
        Some((
            [
                lo[0] as f64 * step,
                lo[1] as f64 * step,
                lo[2] as f64 * step,
            ],
            [
                hi[0] as f64 * step,
                hi[1] as f64 * step,
                hi[2] as f64 * step,
            ],
        ))
    }

    /// World-space coordinate of grid node `(ix, iy, iz)`.
    #[inline]
    pub fn index_to_world(&self, ix: i32, iy: i32, iz: i32) -> [f64; 3] {
        [
            ix as f64 * self.voxel_size,
            iy as f64 * self.voxel_size,
            iz as f64 * self.voxel_size,
        ]
    }

    /// Read exact grid-node signed distance at integer index `(ix, iy, iz)`.
    #[inline]
    pub fn get(&self, ix: i32, iy: i32, iz: i32) -> f64 {
        let (leaf_key, local) = leaf_and_local(ix, iy, iz);
        match self.leaves.get(&leaf_key) {
            None => self.background(),
            Some(LeafState::Inside) => -self.background(),
            Some(LeafState::Dense(vals)) => vals[local] as f64,
        }
    }

    /// Set grid-node signed distance at `(ix, iy, iz)` (clamped to `[-band, +band]`).
    pub fn set(&mut self, ix: i32, iy: i32, iz: i32, value: f64) -> Result<(), GeoError> {
        let band = self.background();
        let clamped = value.clamp(-band, band) as f32;
        let (leaf_key, local) = leaf_and_local(ix, iy, iz);
        let init_bg = band as f32;
        if !self.leaves.contains_key(&leaf_key) && self.dense_leaf_count() >= MAX_DENSE_LEAVES {
            return Err(GeoError::InvalidParameter {
                op: "SparseSdf::set",
                reason: format!("sparse grid exceeded limit of {MAX_DENSE_LEAVES} dense leaves"),
            });
        }
        let entry = self
            .leaves
            .entry(leaf_key)
            .or_insert_with(|| LeafState::Dense(Box::new([init_bg; LEAF_VOXELS])));
        match entry {
            LeafState::Dense(vals) => {
                vals[local] = clamped;
            }
            LeafState::Inside => {
                let mut vals = Box::new([-init_bg; LEAF_VOXELS]);
                vals[local] = clamped;
                *entry = LeafState::Dense(vals);
            }
        }
        Ok(())
    }

    /// Collapse uniform dense leaves back to implicit exterior or compressed [`LeafState::Inside`].
    pub fn prune(&mut self) {
        let band = self.background() as f32;
        let eps = 1e-6 * band.max(1.0);
        let mut to_remove = Vec::new();
        for (&key, leaf) in &mut self.leaves {
            if let LeafState::Dense(vals) = leaf {
                if vals.iter().all(|&v| v >= band - eps) {
                    to_remove.push(key);
                } else if vals.iter().all(|&v| v <= -band + eps) {
                    *leaf = LeafState::Inside;
                }
            }
        }
        for key in to_remove {
            self.leaves.remove(&key);
        }
    }

    /// Trilinearly interpolate the signed distance field at arbitrary world coordinate `p`.
    pub fn sample(&self, p: [f64; 3]) -> f64 {
        let inv = 1.0 / self.voxel_size;
        let fx = p[0] * inv;
        let fy = p[1] * inv;
        let fz = p[2] * inv;
        let ix = fx.floor() as i32;
        let iy = fy.floor() as i32;
        let iz = fz.floor() as i32;
        let tx = fx - ix as f64;
        let ty = fy - iy as f64;
        let tz = fz - iz as f64;

        let c000 = self.get(ix, iy, iz);
        let c100 = self.get(ix + 1, iy, iz);
        let c010 = self.get(ix, iy + 1, iz);
        let c110 = self.get(ix + 1, iy + 1, iz);
        let c001 = self.get(ix, iy, iz + 1);
        let c101 = self.get(ix + 1, iy, iz + 1);
        let c011 = self.get(ix, iy + 1, iz + 1);
        let c111 = self.get(ix + 1, iy + 1, iz + 1);

        let c00 = c000 + (c100 - c000) * tx;
        let c10 = c010 + (c110 - c010) * tx;
        let c01 = c001 + (c101 - c001) * tx;
        let c11 = c011 + (c111 - c011) * tx;
        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;
        c0 + (c1 - c0) * tz
    }

    /// Central-difference gradient $\nabla \phi(p)$ evaluated at world coordinate `p`.
    pub fn gradient(&self, p: [f64; 3]) -> [f64; 3] {
        let h = 0.5 * self.voxel_size;
        let inv = 1.0 / (2.0 * h);
        let gx = (self.sample([p[0] + h, p[1], p[2]]) - self.sample([p[0] - h, p[1], p[2]])) * inv;
        let gy = (self.sample([p[0], p[1] + h, p[2]]) - self.sample([p[0], p[1] - h, p[2]])) * inv;
        let gz = (self.sample([p[0], p[1], p[2] + h]) - self.sample([p[0], p[1], p[2] - h])) * inv;
        [gx, gy, gz]
    }

    /// Build a narrow-band [`SparseSdf`] from an analytic SDF closure over `bounds = (min, max)`.
    pub fn from_analytic<F>(
        bounds: ([f64; 3], [f64; 3]),
        voxel_size: f64,
        half_width_voxels: f64,
        f: F,
    ) -> Result<Self, GeoError>
    where
        F: Fn([f64; 3]) -> f64,
    {
        let mut sdf = Self::new(voxel_size, half_width_voxels)?;
        let band = sdf.background();
        let (lo, hi) = bounds;
        let min_i = [
            ((lo[0] - band) / voxel_size).floor() as i32,
            ((lo[1] - band) / voxel_size).floor() as i32,
            ((lo[2] - band) / voxel_size).floor() as i32,
        ];
        let max_i = [
            ((hi[0] + band) / voxel_size).ceil() as i32,
            ((hi[1] + band) / voxel_size).ceil() as i32,
            ((hi[2] + band) / voxel_size).ceil() as i32,
        ];
        let leaf_min = [
            min_i[0].div_euclid(LEAF_DIM),
            min_i[1].div_euclid(LEAF_DIM),
            min_i[2].div_euclid(LEAF_DIM),
        ];
        let leaf_max = [
            max_i[0].div_euclid(LEAF_DIM),
            max_i[1].div_euclid(LEAF_DIM),
            max_i[2].div_euclid(LEAF_DIM),
        ];
        let total_leaves = ((leaf_max[0] - leaf_min[0] + 1) as i64)
            .saturating_mul((leaf_max[1] - leaf_min[1] + 1) as i64)
            .saturating_mul((leaf_max[2] - leaf_min[2] + 1) as i64);
        if total_leaves > (MAX_DENSE_LEAVES as i64) * 8 {
            return Err(GeoError::InvalidParameter {
                op: "SparseSdf::from_analytic",
                reason: format!(
                    "grid domain too large ({total_leaves} candidate leaves); increase voxel_size"
                ),
            });
        }
        let leaf_half_diag = 0.5 * (3.0f64).sqrt() * (LEAF_DIM as f64) * voxel_size;
        let band_f32 = band as f32;

        for lz in leaf_min[2]..=leaf_max[2] {
            for ly in leaf_min[1]..=leaf_max[1] {
                for lx in leaf_min[0]..=leaf_max[0] {
                    // Quick leaf-level cull using Lipschitz bound |f(x) - f(c)| <= |x - c|
                    // when f is a true SDF; conservative factor avoids false culls on stretched fields.
                    let center =
                        sdf.index_to_world(lx * LEAF_DIM + 4, ly * LEAF_DIM + 4, lz * LEAF_DIM + 4);
                    let fc = f(center);
                    if fc > band + leaf_half_diag * 1.25 {
                        continue;
                    }
                    if fc < -(band + leaf_half_diag * 1.25) {
                        sdf.leaves.insert([lx, ly, lz], LeafState::Inside);
                        continue;
                    }
                    let mut vals = Box::new([band_f32; LEAF_VOXELS]);
                    let mut all_out = true;
                    let mut all_in = true;
                    for oz in 0..LEAF_DIM {
                        for oy in 0..LEAF_DIM {
                            for ox in 0..LEAF_DIM {
                                let p = sdf.index_to_world(
                                    lx * LEAF_DIM + ox,
                                    ly * LEAF_DIM + oy,
                                    lz * LEAF_DIM + oz,
                                );
                                let v = f(p).clamp(-band, band) as f32;
                                let idx =
                                    (ox as usize) + ((oy as usize) << 3) + ((oz as usize) << 6);
                                vals[idx] = v;
                                if v < band_f32 {
                                    all_out = false;
                                }
                                if v > -band_f32 {
                                    all_in = false;
                                }
                            }
                        }
                    }
                    if all_in {
                        sdf.leaves.insert([lx, ly, lz], LeafState::Inside);
                    } else if !all_out {
                        if sdf.dense_leaf_count() >= MAX_DENSE_LEAVES {
                            return Err(GeoError::InvalidParameter {
                                op: "SparseSdf::from_analytic",
                                reason: format!(
                                    "sparse grid exceeded limit of {MAX_DENSE_LEAVES} dense leaves"
                                ),
                            });
                        }
                        sdf.leaves.insert([lx, ly, lz], LeafState::Dense(vals));
                    }
                }
            }
        }
        Ok(sdf)
    }

    /// Convert any closed/polygonal [`GeoTable`] into a narrow-band [`SparseSdf`].
    ///
    /// Computes exact point-to-triangle Euclidean distances within the narrow band via triangle AABB
    /// splatting (visiting only $O(\text{surface area} / h^2)$ voxels), signs active voxels using
    /// exact Van Oosterom–Strackee solid-angle winding numbers (for $\le 512$ triangles) or
    /// 3-ray majority-vote parity through [`TriangleBvh`], and tile-compresses deep-interior leaves.
    pub fn from_geo(
        geo: &GeoTable,
        voxel_size: f64,
        half_width_voxels: f64,
    ) -> Result<Self, GeoError> {
        geo.validate()?;
        let tris = geo.triangulate_point_indices();
        if tris.is_empty() {
            return Err(GeoError::EmptyGeometry {
                op: "SparseSdf::from_geo",
            });
        }
        let mut sdf = Self::new(voxel_size, half_width_voxels)?;
        let band = sdf.background();
        let band_sq = band * band;
        let inv = 1.0 / voxel_size;

        // Pass 1: splat exact unsigned distance^2 into narrow-band voxels touched by triangle AABBs.
        let mut dist_sq_leaves: BTreeMap<[i32; 3], Box<[f32; LEAF_VOXELS]>> = BTreeMap::new();
        let band_sq_f32 = band_sq as f32;

        for &[i0, i1, i2] in &tris {
            let a = geo.positions[i0 as usize];
            let b = geo.positions[i1 as usize];
            let c = geo.positions[i2 as usize];
            let t_min = [
                a[0].min(b[0]).min(c[0]) - band,
                a[1].min(b[1]).min(c[1]) - band,
                a[2].min(b[2]).min(c[2]) - band,
            ];
            let t_max = [
                a[0].max(b[0]).max(c[0]) + band,
                a[1].max(b[1]).max(c[1]) + band,
                a[2].max(b[2]).max(c[2]) + band,
            ];
            let ix0 = (t_min[0] * inv).floor() as i32;
            let iy0 = (t_min[1] * inv).floor() as i32;
            let iz0 = (t_min[2] * inv).floor() as i32;
            let ix1 = (t_max[0] * inv).ceil() as i32;
            let iy1 = (t_max[1] * inv).ceil() as i32;
            let iz1 = (t_max[2] * inv).ceil() as i32;

            for iz in iz0..=iz1 {
                for iy in iy0..=iy1 {
                    for ix in ix0..=ix1 {
                        let p = sdf.index_to_world(ix, iy, iz);
                        let d2 = point_triangle_dist_sq(p, a, b, c);
                        if d2 < band_sq {
                            let (leaf_key, local) = leaf_and_local(ix, iy, iz);
                            if !dist_sq_leaves.contains_key(&leaf_key)
                                && dist_sq_leaves.len() >= MAX_DENSE_LEAVES
                            {
                                return Err(GeoError::InvalidParameter {
                                    op: "SparseSdf::from_geo",
                                    reason: format!(
                                        "narrow band exceeded limit of {MAX_DENSE_LEAVES} dense leaves; increase voxel_size"
                                    ),
                                });
                            }
                            let leaf = dist_sq_leaves
                                .entry(leaf_key)
                                .or_insert_with(|| Box::new([band_sq_f32; LEAF_VOXELS]));
                            let d2_f32 = d2 as f32;
                            if d2_f32 < leaf[local] {
                                leaf[local] = d2_f32;
                            }
                        }
                    }
                }
            }
        }

        // Build BVH for fast sign classification on larger meshes.
        let use_winding = tris.len() <= 512;
        let bvh = (!use_winding).then(|| TriangleBvh::build(&geo.positions, &tris));
        let classify_inside = |p: [f64; 3]| -> bool {
            if use_winding {
                generalized_winding_number(p, &geo.positions, &tris) > 0.5
            } else if let Some(bvh) = &bvh {
                bvh_point_inside_majority(bvh, p)
            } else {
                false
            }
        };

        // Pass 2: sign every voxel inside narrow-band leaves.
        let band_f32 = band as f32;
        for (leaf_key, d2_vals) in dist_sq_leaves {
            let [lx, ly, lz] = leaf_key;
            let mut signed = Box::new([band_f32; LEAF_VOXELS]);
            for oz in 0..LEAF_DIM {
                for oy in 0..LEAF_DIM {
                    for ox in 0..LEAF_DIM {
                        let local = (ox as usize) + ((oy as usize) << 3) + ((oz as usize) << 6);
                        let p = sdf.index_to_world(
                            lx * LEAF_DIM + ox,
                            ly * LEAF_DIM + oy,
                            lz * LEAF_DIM + oz,
                        );
                        let dist = (d2_vals[local] as f64).sqrt().min(band);
                        let inside = classify_inside(p);
                        signed[local] = (if inside { -dist } else { dist }) as f32;
                    }
                }
            }
            sdf.leaves.insert(leaf_key, LeafState::Dense(signed));
        }

        // Pass 3: classify completely-interior non-band leaves inside the mesh's AABB so CSG works
        // even when one solid is deeply embedded inside another.
        if let Some((lo, hi)) = geo.bounds() {
            let lmin = [
                (lo[0] * inv).floor() as i32,
                (lo[1] * inv).floor() as i32,
                (lo[2] * inv).floor() as i32,
            ]
            .map(|c| c.div_euclid(LEAF_DIM));
            let lmax = [
                (hi[0] * inv).ceil() as i32,
                (hi[1] * inv).ceil() as i32,
                (hi[2] * inv).ceil() as i32,
            ]
            .map(|c| c.div_euclid(LEAF_DIM));
            for lz in lmin[2]..=lmax[2] {
                for ly in lmin[1]..=lmax[1] {
                    for lx in lmin[0]..=lmax[0] {
                        let key = [lx, ly, lz];
                        if sdf.leaves.contains_key(&key) {
                            continue;
                        }
                        let center = sdf.index_to_world(
                            lx * LEAF_DIM + 4,
                            ly * LEAF_DIM + 4,
                            lz * LEAF_DIM + 4,
                        );
                        if classify_inside(center) {
                            sdf.leaves.insert(key, LeafState::Inside);
                        }
                    }
                }
            }
        }

        sdf.prune();
        Ok(sdf)
    }

    /// CSG Boolean combination (`Union`, `Subtract`, `Intersect`) with optional $C^1$ polynomial
    /// smooth blend radius `blend_radius >= 0.0`.
    pub fn boolean(
        &self,
        other: &Self,
        op: BooleanOp,
        blend_radius: f64,
    ) -> Result<Self, GeoError> {
        if !blend_radius.is_finite() || blend_radius < 0.0 {
            return Err(GeoError::InvalidParameter {
                op: "SparseSdf::boolean",
                reason: format!("blend_radius must be finite and >= 0, got {blend_radius}"),
            });
        }
        let voxel_size = self.voxel_size;
        let half_width = self.half_width_voxels.max(other.half_width_voxels);
        let mut out = Self::new(voxel_size, half_width)?;
        let band = out.background();
        let band_f32 = band as f32;

        // Collect all candidate leaves from self and mapped leaves from other.
        let mut candidate_leaves: BTreeSet<[i32; 3]> = BTreeSet::new();
        for &k in self.leaves.keys() {
            candidate_leaves.insert(k);
        }
        let ratio = other.voxel_size / voxel_size;
        let pad_leaves = ((blend_radius / voxel_size) / LEAF_DIM as f64).ceil() as i32 + 1;
        for &[olx, oly, olz] in other.leaves.keys() {
            let lo = [
                ((olx * LEAF_DIM) as f64 * ratio).floor() as i32,
                ((oly * LEAF_DIM) as f64 * ratio).floor() as i32,
                ((olz * LEAF_DIM) as f64 * ratio).floor() as i32,
            ]
            .map(|c| c.div_euclid(LEAF_DIM) - pad_leaves);
            let hi = [
                (((olx + 1) * LEAF_DIM) as f64 * ratio).ceil() as i32,
                (((oly + 1) * LEAF_DIM) as f64 * ratio).ceil() as i32,
                (((olz + 1) * LEAF_DIM) as f64 * ratio).ceil() as i32,
            ]
            .map(|c| c.div_euclid(LEAF_DIM) + pad_leaves);
            for lz in lo[2]..=hi[2] {
                for ly in lo[1]..=hi[1] {
                    for lx in lo[0]..=hi[0] {
                        candidate_leaves.insert([lx, ly, lz]);
                    }
                }
            }
        }

        let same_grid = (self.voxel_size - other.voxel_size).abs() <= 1e-12;

        for leaf_key in candidate_leaves {
            let [lx, ly, lz] = leaf_key;
            // Fast uniform-leaf path when grids match and blend == 0.
            if same_grid && blend_radius == 0.0 {
                match (self.leaves.get(&leaf_key), other.leaves.get(&leaf_key)) {
                    (None, None) => continue,
                    (Some(LeafState::Inside), Some(LeafState::Inside)) => {
                        match op {
                            BooleanOp::Union | BooleanOp::Intersect => {
                                out.leaves.insert(leaf_key, LeafState::Inside);
                            }
                            BooleanOp::Subtract => {}
                        }
                        continue;
                    }
                    (Some(LeafState::Inside), None) => {
                        match op {
                            BooleanOp::Union | BooleanOp::Subtract => {
                                out.leaves.insert(leaf_key, LeafState::Inside);
                            }
                            BooleanOp::Intersect => {}
                        }
                        continue;
                    }
                    (None, Some(LeafState::Inside)) => {
                        if op == BooleanOp::Union {
                            out.leaves.insert(leaf_key, LeafState::Inside);
                        }
                        continue;
                    }
                    _ => {}
                }
            }

            let mut vals = Box::new([band_f32; LEAF_VOXELS]);
            let mut all_out = true;
            let mut all_in = true;
            for oz in 0..LEAF_DIM {
                for oy in 0..LEAF_DIM {
                    for ox in 0..LEAF_DIM {
                        let ix = lx * LEAF_DIM + ox;
                        let iy = ly * LEAF_DIM + oy;
                        let iz = lz * LEAF_DIM + oz;
                        let a = self.get(ix, iy, iz);
                        let b = if same_grid {
                            other.get(ix, iy, iz)
                        } else {
                            other.sample(out.index_to_world(ix, iy, iz))
                        };
                        let res = match op {
                            BooleanOp::Union => smooth_min(a, b, blend_radius),
                            BooleanOp::Intersect => smooth_max(a, b, blend_radius),
                            BooleanOp::Subtract => smooth_max(a, -b, blend_radius),
                        };
                        let v = res.clamp(-band, band) as f32;
                        let local = (ox as usize) + ((oy as usize) << 3) + ((oz as usize) << 6);
                        vals[local] = v;
                        if v < band_f32 {
                            all_out = false;
                        }
                        if v > -band_f32 {
                            all_in = false;
                        }
                    }
                }
            }
            if all_in {
                out.leaves.insert(leaf_key, LeafState::Inside);
            } else if !all_out {
                if out.dense_leaf_count() >= MAX_DENSE_LEAVES {
                    return Err(GeoError::InvalidParameter {
                        op: "SparseSdf::boolean",
                        reason: format!(
                            "boolean result exceeded limit of {MAX_DENSE_LEAVES} dense leaves"
                        ),
                    });
                }
                out.leaves.insert(leaf_key, LeafState::Dense(vals));
            }
        }
        out.prune();
        Ok(out)
    }

    /// Morphological level-set offset (`delta > 0` dilates outward, `delta < 0` erodes inward).
    pub fn offset(&self, delta: f64) -> Result<Self, GeoError> {
        if !delta.is_finite() {
            return Err(GeoError::InvalidParameter {
                op: "SparseSdf::offset",
                reason: "delta must be finite".to_owned(),
            });
        }
        let mut out = self.clone();
        let band = out.background();
        for leaf in out.leaves.values_mut() {
            if let LeafState::Dense(vals) = leaf {
                for v in vals.iter_mut() {
                    *v = ((*v as f64) - delta).clamp(-band, band) as f32;
                }
            }
        }
        out.prune();
        Ok(out)
    }

    /// Explicit Laplacian/mean-curvature diffusion smoothing of the level set.
    ///
    /// Uses CFL-clamped step weight `alpha <= 0.125` per iteration so the discrete stencil
    /// $\phi^{k+1} = (1 - 6\alpha)\phi^k + \alpha \sum_{6\text{-nbrs}} \phi^k$ obeys the discrete
    /// maximum principle without oscillation.
    pub fn smooth(&self, iterations: usize, strength: f64) -> Result<Self, GeoError> {
        if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
            return Err(GeoError::InvalidParameter {
                op: "SparseSdf::smooth",
                reason: format!("strength must be in [0, 1], got {strength}"),
            });
        }
        let mut cur = self.clone();
        if iterations == 0 || strength == 0.0 {
            return Ok(cur);
        }
        let alpha = 0.125 * strength;
        let band = cur.background();

        for _ in 0..iterations {
            let mut next = cur.clone();
            let dense_keys: Vec<[i32; 3]> = cur
                .leaves
                .iter()
                .filter_map(|(&k, v)| matches!(v, LeafState::Dense(_)).then_some(k))
                .collect();
            for leaf_key in dense_keys {
                let [lx, ly, lz] = leaf_key;
                let mut vals = Box::new([band as f32; LEAF_VOXELS]);
                for oz in 0..LEAF_DIM {
                    for oy in 0..LEAF_DIM {
                        for ox in 0..LEAF_DIM {
                            let ix = lx * LEAF_DIM + ox;
                            let iy = ly * LEAF_DIM + oy;
                            let iz = lz * LEAF_DIM + oz;
                            let c = cur.get(ix, iy, iz);
                            let sum = cur.get(ix - 1, iy, iz)
                                + cur.get(ix + 1, iy, iz)
                                + cur.get(ix, iy - 1, iz)
                                + cur.get(ix, iy + 1, iz)
                                + cur.get(ix, iy, iz - 1)
                                + cur.get(ix, iy, iz + 1);
                            let updated = (1.0 - 6.0 * alpha) * c + alpha * sum;
                            let local = (ox as usize) + ((oy as usize) << 3) + ((oz as usize) << 6);
                            vals[local] = updated.clamp(-band, band) as f32;
                        }
                    }
                }
                next.leaves.insert(leaf_key, LeafState::Dense(vals));
            }
            cur = next;
        }
        cur.prune();
        Ok(cur)
    }

    /// Extract a watertight quad-dominant manifold [`GeoTable`] from the zero level set
    /// $\phi(x) = 0$ via Dual Surface Nets (Gibson 1998) with Newton iso-surface projection.
    pub fn to_geo_surface_nets(&self) -> Result<GeoTable, GeoError> {
        let mut geo = GeoTable::new();
        let mut cube_to_point: HashMap<[i32; 3], u32> = HashMap::new();

        // Collect all candidate cubes touching any dense leaf (including 1-voxel boundary halo).
        let mut candidate_cubes: BTreeSet<[i32; 3]> = BTreeSet::new();
        for (&[lx, ly, lz], state) in &self.leaves {
            if !matches!(state, LeafState::Dense(_)) {
                continue;
            }
            let x0 = lx * LEAF_DIM - 1;
            let y0 = ly * LEAF_DIM - 1;
            let z0 = lz * LEAF_DIM - 1;
            for dz in 0..=LEAF_DIM {
                for dy in 0..=LEAF_DIM {
                    for dx in 0..=LEAF_DIM {
                        candidate_cubes.insert([x0 + dx, y0 + dy, z0 + dz]);
                    }
                }
            }
        }

        const CORNERS: [[i32; 3]; 8] = [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
        ];
        const EDGES: [[usize; 2]; 12] = [
            [0, 1],
            [2, 3],
            [4, 5],
            [6, 7],
            [0, 2],
            [1, 3],
            [4, 6],
            [5, 7],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ];

        let mut normals = Vec::new();

        // Pass 1: place one dual vertex inside every sign-changing cube.
        for &[ix, iy, iz] in &candidate_cubes {
            let mut vals = [0.0f64; 8];
            let mut neg_count = 0u32;
            for (c, off) in CORNERS.iter().enumerate() {
                let v = self.get(ix + off[0], iy + off[1], iz + off[2]);
                vals[c] = v;
                if v < 0.0 {
                    neg_count += 1;
                }
            }
            if neg_count == 0 || neg_count == 8 {
                continue;
            }

            let mut sum = [0.0; 3];
            let mut count = 0.0;
            for [a, b] in EDGES {
                let va = vals[a];
                let vb = vals[b];
                if (va < 0.0) != (vb < 0.0) {
                    let denom = va - vb;
                    let t = if denom.abs() > 1e-12 {
                        (va / denom).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let ca = CORNERS[a];
                    let cb = CORNERS[b];
                    sum[0] += (ca[0] as f64) * (1.0 - t) + (cb[0] as f64) * t;
                    sum[1] += (ca[1] as f64) * (1.0 - t) + (cb[1] as f64) * t;
                    sum[2] += (ca[2] as f64) * (1.0 - t) + (cb[2] as f64) * t;
                    count += 1.0;
                }
            }
            let local_avg = [sum[0] / count, sum[1] / count, sum[2] / count];
            let cell_min = self.index_to_world(ix, iy, iz);
            let cell_max = self.index_to_world(ix + 1, iy + 1, iz + 1);
            let mut p = [
                cell_min[0] + local_avg[0] * self.voxel_size,
                cell_min[1] + local_avg[1] * self.voxel_size,
                cell_min[2] + local_avg[2] * self.voxel_size,
            ];

            // Two clamped Newton projection steps onto phi(p) = 0.
            for _ in 0..2 {
                let phi = self.sample(p);
                let g = self.gradient(p);
                let g2 = dot3(g, g);
                if g2 > 1e-12 {
                    let step = mul3(g, phi / g2);
                    p = [
                        (p[0] - step[0]).clamp(cell_min[0], cell_max[0]),
                        (p[1] - step[1]).clamp(cell_min[1], cell_max[1]),
                        (p[2] - step[2]).clamp(cell_min[2], cell_max[2]),
                    ];
                }
            }

            let pid = geo.add_point(p)?;
            cube_to_point.insert([ix, iy, iz], pid);
            let n = try_unit3(self.gradient(p)).unwrap_or([0.0, 1.0, 0.0]);
            normals.push(n);
        }

        // Pass 2: emit one outward-wound quad per sign-changing grid edge (X, Y, Z).
        let mut active_cubes: Vec<[i32; 3]> = cube_to_point.keys().copied().collect();
        active_cubes.sort_unstable();

        for [ix, iy, iz] in active_cubes {
            let v0 = self.get(ix, iy, iz);

            // X-edge: (ix, iy, iz) -> (ix + 1, iy, iz), shared by cubes (ix, iy-{1,0}, iz-{1,0}).
            let vx = self.get(ix + 1, iy, iz);
            if (v0 < 0.0) != (vx < 0.0)
                && let (Some(&c00), Some(&c10), Some(&c11), Some(&c01)) = (
                    cube_to_point.get(&[ix, iy - 1, iz - 1]),
                    cube_to_point.get(&[ix, iy, iz - 1]),
                    cube_to_point.get(&[ix, iy, iz]),
                    cube_to_point.get(&[ix, iy - 1, iz]),
                )
            {
                if v0 < 0.0 {
                    geo.add_polygon(&[c00, c10, c11, c01])?;
                } else {
                    geo.add_polygon(&[c00, c01, c11, c10])?;
                }
            }

            // Y-edge: (ix, iy, iz) -> (ix, iy + 1, iz), shared by cubes (ix-{1,0}, iy, iz-{1,0}).
            let vy = self.get(ix, iy + 1, iz);
            if (v0 < 0.0) != (vy < 0.0)
                && let (Some(&c00), Some(&c01), Some(&c11), Some(&c10)) = (
                    cube_to_point.get(&[ix - 1, iy, iz - 1]),
                    cube_to_point.get(&[ix - 1, iy, iz]),
                    cube_to_point.get(&[ix, iy, iz]),
                    cube_to_point.get(&[ix, iy, iz - 1]),
                )
            {
                if v0 < 0.0 {
                    geo.add_polygon(&[c00, c01, c11, c10])?;
                } else {
                    geo.add_polygon(&[c00, c10, c11, c01])?;
                }
            }

            // Z-edge: (ix, iy, iz) -> (ix, iy, iz + 1), shared by cubes (ix-{1,0}, iy-{1,0}, iz).
            let vz = self.get(ix, iy, iz + 1);
            if (v0 < 0.0) != (vz < 0.0)
                && let (Some(&c00), Some(&c10), Some(&c11), Some(&c01)) = (
                    cube_to_point.get(&[ix - 1, iy - 1, iz]),
                    cube_to_point.get(&[ix, iy - 1, iz]),
                    cube_to_point.get(&[ix, iy, iz]),
                    cube_to_point.get(&[ix - 1, iy, iz]),
                )
            {
                if v0 < 0.0 {
                    geo.add_polygon(&[c00, c10, c11, c01])?;
                } else {
                    geo.add_polygon(&[c00, c01, c11, c10])?;
                }
            }
        }

        if geo.point_count() > 0 {
            geo.set_point_attr("N", AttrColumn::Vec3(normals))?;
        }
        Ok(geo)
    }
}

/// $C^1$ quadratic polynomial smooth minimum (Quilez) reducing to `min(a, b)` when `k == 0`.
#[inline]
pub fn smooth_min(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - 0.25 * h * h * k
}

/// $C^1$ quadratic polynomial smooth maximum reducing to `max(a, b)` when `k == 0`.
#[inline]
pub fn smooth_max(a: f64, b: f64, k: f64) -> f64 {
    -smooth_min(-a, -b, k)
}

/// Exact squared Euclidean distance from point `p` to triangle `(a, b, c)` (Ericson 2004).
fn point_triangle_dist_sq(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return dot3(ap, ap);
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return dot3(bp, bp);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = add3(a, mul3(ab, v));
        let d = sub3(p, q);
        return dot3(d, d);
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return dot3(cp, cp);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = add3(a, mul3(ac, w));
        let d = sub3(p, q);
        return dot3(d, d);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let q = add3(b, mul3(sub3(c, b), w));
        let d = sub3(p, q);
        return dot3(d, d);
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let q = add3(a, add3(mul3(ab, v), mul3(ac, w)));
    let d = sub3(p, q);
    dot3(d, d)
}

/// Exact generalized winding number $w(p) = \frac{1}{4\pi}\sum_T \Omega_T(p)$ via the
/// Van Oosterom–Strackee (1983) solid-angle formula (Jacobson et al. 2013).
fn generalized_winding_number(p: [f64; 3], positions: &[[f64; 3]], tris: &[[u32; 3]]) -> f64 {
    let mut solid_angle = 0.0;
    for &[i0, i1, i2] in tris {
        let a = sub3(positions[i0 as usize], p);
        let b = sub3(positions[i1 as usize], p);
        let c = sub3(positions[i2 as usize], p);
        let la = dot3(a, a).sqrt();
        let lb = dot3(b, b).sqrt();
        let lc = dot3(c, c).sqrt();
        if la < 1e-12 || lb < 1e-12 || lc < 1e-12 {
            continue;
        }
        let num = dot3(a, cross3(b, c));
        let den = la * lb * lc + dot3(a, b) * lc + dot3(b, c) * la + dot3(c, a) * lb;
        solid_angle += 2.0 * num.atan2(den);
    }
    solid_angle / (4.0 * std::f64::consts::PI)
}

/// Fast 3-ray irrational-direction parity majority vote using [`TriangleBvh`].
fn bvh_point_inside_majority(bvh: &TriangleBvh, p: [f64; 3]) -> bool {
    const DIRS: [[f64; 3]; 3] = [
        [
            0.832_050_294_337_843_7,
            0.416_025_147_168_921_86,
            0.366_899_692_685_251_4,
        ],
        [
            -0.312_347_523_777_212_1,
            0.874_573_066_576_193_9,
            0.371_390_676_354_103_7,
        ],
        [
            0.267_261_241_912_424_4,
            -0.534_522_483_824_848_8,
            0.801_783_725_737_273_2,
        ],
    ];
    let mut inside_votes = 0u32;
    for dir in DIRS {
        let mut hits = 0u32;
        let mut t_cur = 1e-6;
        let mut last_tri = u32::MAX;
        for _ in 0..64 {
            let hit = bvh.first_hit_filtered(p, dir, t_cur, 1e9, |tri, _| tri != last_tri);
            let Some(h) = hit else {
                break;
            };
            hits += 1;
            last_tri = h.tri_index;
            t_cur = h.t + 1e-6;
        }
        if hits % 2 == 1 {
            inside_votes += 1;
        }
    }
    inside_votes >= 2
}

/// Sentinel indicating an empty (pruned) $8^3$ block in [`SparseVolume::block_index`].
pub const EMPTY_VOLUME_BLOCK: u32 = u32::MAX;

/// Canonical sparse $8^3$-blocked 3D scalar volume shared across geometry, physics, interchange
/// (`.kvdb`), and volumetric compositing/raymarching.
///
/// Empty $8^3$ tiles are pruned completely; active tiles are stored contiguously in `blocks` and
/// indexed in $O(1)$ (zero hashing) via the flat occupancy lookup `block_index`.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseVolume {
    pub voxel_size: f32,
    pub origin: [f32; 3],
    pub dims: [usize; 3],
    /// Number of $8^3$ macro-blocks along `[bx, by, bz]`.
    pub block_dims: [usize; 3],
    /// Flat lookup `[bx + block_dims[0] * (by + block_dims[1] * bz)]` -> slot in `blocks`, or
    /// [`EMPTY_VOLUME_BLOCK`] if the entire $8^3$ block equals `background`.
    pub block_index: Vec<u32>,
    /// Contiguous active $8^3$ voxel tiles in `x + 8*y + 64*z` order.
    pub blocks: Vec<[f32; LEAF_VOXELS]>,
    /// Background value returned outside the domain or inside empty blocks.
    pub background: f32,
}

/// Ray–AABB slab intersection in `f32`, returning `(t_enter, t_exit)` when the ray intersects
/// `[lo, hi]` with `t_exit > t_enter >= 0`.
#[inline]
pub fn intersect_aabb_f32(
    o: [f32; 3],
    inv_d: [f32; 3],
    lo: [f32; 3],
    hi: [f32; 3],
) -> Option<(f32, f32)> {
    let mut tmin = 0.0f32;
    let mut tmax = f32::INFINITY;
    for a in 0..3 {
        let t0 = (lo[a] - o[a]) * inv_d[a];
        let t1 = (hi[a] - o[a]) * inv_d[a];
        let (near, far) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
        tmin = tmin.max(near);
        tmax = tmax.min(far);
        if tmax <= tmin {
            return None;
        }
    }
    Some((tmin, tmax))
}

/// One $8^3$ macro-block span crossed by a ray in [`DdaBlockIter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DdaBlockSpan {
    pub bx: usize,
    pub by: usize,
    pub bz: usize,
    pub t_enter: f32,
    pub t_exit: f32,
}

/// Zero-allocation Amanatides–Woo 3D DDA iterator walking a ray across the $8^3$ macro-blocks of
/// a [`SparseVolume`].
#[derive(Clone, Debug)]
pub struct DdaBlockIter {
    bdims: [usize; 3],
    bx: isize,
    by: isize,
    bz: isize,
    step_x: isize,
    step_y: isize,
    step_z: isize,
    t_max_x: f32,
    t_max_y: f32,
    t_max_z: f32,
    t_delta_x: f32,
    t_delta_y: f32,
    t_delta_z: f32,
    t_cur: f32,
    t_end: f32,
    remaining_steps: usize,
    done: bool,
}

impl DdaBlockIter {
    /// Construct a 3D DDA iterator over `volume`'s macro-blocks for ray `origin + t * dir`
    /// clamped to `[t_min, t_max]`. Returns `None` if the ray misses the volume domain.
    pub fn new(
        volume: &SparseVolume,
        ray_origin: [f32; 3],
        ray_dir: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> Option<Self> {
        let inv_dir = [
            if ray_dir[0].abs() > 1e-8 {
                1.0 / ray_dir[0]
            } else {
                f32::copysign(1e12, ray_dir[0])
            },
            if ray_dir[1].abs() > 1e-8 {
                1.0 / ray_dir[1]
            } else {
                f32::copysign(1e12, ray_dir[1])
            },
            if ray_dir[2].abs() > 1e-8 {
                1.0 / ray_dir[2]
            } else {
                f32::copysign(1e12, ray_dir[2])
            },
        ];
        let (lo, hi) = volume.world_bounds();
        let (hit_enter, hit_exit) = intersect_aabb_f32(ray_origin, inv_dir, lo, hi)?;
        let t_start = hit_enter.max(t_min) + 1e-5;
        let t_end = hit_exit.min(t_max);
        if t_start >= t_end {
            return None;
        }
        let bdims = volume.block_dims;
        if bdims[0] == 0 || bdims[1] == 0 || bdims[2] == 0 {
            return None;
        }
        let block_world = volume.voxel_size * LEAF_DIM as f32;
        let inv_block_world = 1.0 / block_world;
        let p0 = [
            ray_origin[0] + ray_dir[0] * t_start,
            ray_origin[1] + ray_dir[1] * t_start,
            ray_origin[2] + ray_dir[2] * t_start,
        ];
        let bx =
            (((p0[0] - lo[0]) * inv_block_world).floor() as isize).clamp(0, bdims[0] as isize - 1);
        let by =
            (((p0[1] - lo[1]) * inv_block_world).floor() as isize).clamp(0, bdims[1] as isize - 1);
        let bz =
            (((p0[2] - lo[2]) * inv_block_world).floor() as isize).clamp(0, bdims[2] as isize - 1);

        let step_x: isize = if ray_dir[0] >= 0.0 { 1 } else { -1 };
        let step_y: isize = if ray_dir[1] >= 0.0 { 1 } else { -1 };
        let step_z: isize = if ray_dir[2] >= 0.0 { 1 } else { -1 };

        let next_x = lo[0] + (bx + if step_x > 0 { 1 } else { 0 }) as f32 * block_world;
        let next_y = lo[1] + (by + if step_y > 0 { 1 } else { 0 }) as f32 * block_world;
        let next_z = lo[2] + (bz + if step_z > 0 { 1 } else { 0 }) as f32 * block_world;

        let t_max_x = if ray_dir[0].abs() > 1e-8 {
            (next_x - ray_origin[0]) * inv_dir[0]
        } else {
            f32::INFINITY
        };
        let t_max_y = if ray_dir[1].abs() > 1e-8 {
            (next_y - ray_origin[1]) * inv_dir[1]
        } else {
            f32::INFINITY
        };
        let t_max_z = if ray_dir[2].abs() > 1e-8 {
            (next_z - ray_origin[2]) * inv_dir[2]
        } else {
            f32::INFINITY
        };

        Some(Self {
            bdims,
            bx,
            by,
            bz,
            step_x,
            step_y,
            step_z,
            t_max_x,
            t_max_y,
            t_max_z,
            t_delta_x: (block_world * inv_dir[0]).abs(),
            t_delta_y: (block_world * inv_dir[1]).abs(),
            t_delta_z: (block_world * inv_dir[2]).abs(),
            t_cur: t_start,
            t_end,
            remaining_steps: bdims[0] + bdims[1] + bdims[2] + 4,
            done: false,
        })
    }
}

impl Iterator for DdaBlockIter {
    type Item = DdaBlockSpan;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.remaining_steps == 0 || self.t_cur >= self.t_end {
            return None;
        }
        self.remaining_steps -= 1;
        let t_next = self
            .t_max_x
            .min(self.t_max_y)
            .min(self.t_max_z)
            .min(self.t_end);
        let span = DdaBlockSpan {
            bx: self.bx as usize,
            by: self.by as usize,
            bz: self.bz as usize,
            t_enter: self.t_cur,
            t_exit: t_next,
        };
        self.t_cur = t_next;
        if self.t_max_x <= self.t_max_y && self.t_max_x <= self.t_max_z {
            self.bx += self.step_x;
            self.t_max_x += self.t_delta_x;
            if self.bx < 0 || self.bx >= self.bdims[0] as isize {
                self.done = true;
            }
        } else if self.t_max_y <= self.t_max_z {
            self.by += self.step_y;
            self.t_max_y += self.t_delta_y;
            if self.by < 0 || self.by >= self.bdims[1] as isize {
                self.done = true;
            }
        } else {
            self.bz += self.step_z;
            self.t_max_z += self.t_delta_z;
            if self.bz < 0 || self.bz >= self.bdims[2] as isize {
                self.done = true;
            }
        }
        Some(span)
    }
}

impl SparseVolume {
    /// Pack a dense cell-centered `[nx, ny, nz]` scalar field (`i + nx * (j + ny * k)` order)
    /// into a pruned sparse $8^3$ [`SparseVolume`], dropping blocks within `threshold` of
    /// `background`.
    pub fn from_dense(
        dims: [usize; 3],
        voxel_size: f32,
        origin: [f32; 3],
        field: &[f32],
        background: f32,
        threshold: f32,
    ) -> Self {
        let [nx, ny, nz] = dims;
        let block_dim = LEAF_DIM as usize;
        let bx_n = nx.div_ceil(block_dim);
        let by_n = ny.div_ceil(block_dim);
        let bz_n = nz.div_ceil(block_dim);
        let mut block_index = vec![EMPTY_VOLUME_BLOCK; bx_n * by_n * bz_n];
        let mut blocks = Vec::new();

        for bz in 0..bz_n {
            for by in 0..by_n {
                for bx in 0..bx_n {
                    let mut tile = [background; LEAF_VOXELS];
                    let mut active = false;
                    for oz in 0..block_dim {
                        let k = bz * block_dim + oz;
                        if k >= nz {
                            break;
                        }
                        for oy in 0..block_dim {
                            let j = by * block_dim + oy;
                            if j >= ny {
                                break;
                            }
                            for ox in 0..block_dim {
                                let i = bx * block_dim + ox;
                                if i >= nx {
                                    break;
                                }
                                let val = field[i + nx * (j + ny * k)];
                                tile[ox + (oy << 3) + (oz << 6)] = val;
                                if (val - background).abs() > threshold {
                                    active = true;
                                }
                            }
                        }
                    }
                    if active {
                        let slot = blocks.len() as u32;
                        block_index[bx + bx_n * (by + by_n * bz)] = slot;
                        blocks.push(tile);
                    }
                }
            }
        }

        Self {
            voxel_size,
            origin,
            dims,
            block_dims: [bx_n, by_n, bz_n],
            block_index,
            blocks,
            background,
        }
    }

    /// Reconstruct a [`SparseVolume`] directly from sparse `(bx, by, bz, tile)` blocks (used by
    /// `.kvdb` binary deserialization).
    pub fn from_sparse_blocks(
        dims: [usize; 3],
        voxel_size: f32,
        origin: [f32; 3],
        background: f32,
        entries: Vec<([u32; 3], [f32; LEAF_VOXELS])>,
    ) -> Result<Self, GeoError> {
        if !(voxel_size.is_finite() && voxel_size > 0.0) {
            return Err(GeoError::InvalidParameter {
                op: "SparseVolume::from_sparse_blocks",
                reason: format!("voxel_size must be finite and > 0, got {voxel_size}"),
            });
        }
        let block_dim = LEAF_DIM as usize;
        let bx_n = dims[0].div_ceil(block_dim);
        let by_n = dims[1].div_ceil(block_dim);
        let bz_n = dims[2].div_ceil(block_dim);
        let mut block_index = vec![EMPTY_VOLUME_BLOCK; bx_n * by_n * bz_n];
        let mut blocks = Vec::with_capacity(entries.len());
        for ([bx, by, bz], tile) in entries {
            let (ux, uy, uz) = (bx as usize, by as usize, bz as usize);
            if ux >= bx_n || uy >= by_n || uz >= bz_n {
                return Err(GeoError::InvalidParameter {
                    op: "SparseVolume::from_sparse_blocks",
                    reason: format!(
                        "block [{bx},{by},{bz}] out of bounds {:?}",
                        [bx_n, by_n, bz_n]
                    ),
                });
            }
            let slot = blocks.len() as u32;
            block_index[ux + bx_n * (uy + by_n * uz)] = slot;
            blocks.push(tile);
        }
        Ok(Self {
            voxel_size,
            origin,
            dims,
            block_dims: [bx_n, by_n, bz_n],
            block_index,
            blocks,
            background,
        })
    }

    /// World-space axis-aligned bounding box `(min, max)` of the volume domain.
    #[inline]
    pub fn world_bounds(&self) -> ([f32; 3], [f32; 3]) {
        let hi = [
            self.origin[0] + self.dims[0] as f32 * self.voxel_size,
            self.origin[1] + self.dims[1] as f32 * self.voxel_size,
            self.origin[2] + self.dims[2] as f32 * self.voxel_size,
        ];
        (self.origin, hi)
    }

    /// Number of active (allocated) $8^3$ blocks.
    #[inline]
    pub fn active_block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Total number of macro-blocks covering `dims`.
    #[inline]
    pub fn total_block_count(&self) -> usize {
        self.block_dims[0] * self.block_dims[1] * self.block_dims[2]
    }

    /// Check in $O(1)$ whether macro-block `(bx, by, bz)` contains active voxels.
    #[inline]
    pub fn is_block_active(&self, bx: usize, by: usize, bz: usize) -> bool {
        if bx >= self.block_dims[0] || by >= self.block_dims[1] || bz >= self.block_dims[2] {
            return false;
        }
        let bidx = bx + self.block_dims[0] * (by + self.block_dims[1] * bz);
        self.block_index[bidx] != EMPTY_VOLUME_BLOCK
    }

    /// Iterate over all active `(bx, by, bz, &tile)` blocks in deterministic `z -> y -> x` order.
    pub fn iter_active_blocks(&self) -> impl Iterator<Item = ([u32; 3], &[f32; LEAF_VOXELS])> {
        let [bx_n, by_n, bz_n] = self.block_dims;
        (0..bz_n).flat_map(move |bz| {
            (0..by_n).flat_map(move |by| {
                (0..bx_n).filter_map(move |bx| {
                    let slot = self.block_index[bx + bx_n * (by + by_n * bz)];
                    if slot == EMPTY_VOLUME_BLOCK {
                        None
                    } else {
                        Some((
                            [bx as u32, by as u32, bz as u32],
                            &self.blocks[slot as usize],
                        ))
                    }
                })
            })
        })
    }

    /// Read integer voxel `(ix, iy, iz)` in $O(1)$ with zero hashing.
    #[inline]
    pub fn get_voxel(&self, ix: i32, iy: i32, iz: i32) -> f32 {
        if ix < 0
            || iy < 0
            || iz < 0
            || (ix as usize) >= self.dims[0]
            || (iy as usize) >= self.dims[1]
            || (iz as usize) >= self.dims[2]
        {
            return self.background;
        }
        let ux = ix as usize;
        let uy = iy as usize;
        let uz = iz as usize;
        let bx = ux >> 3;
        let by = uy >> 3;
        let bz = uz >> 3;
        let slot = self.block_index[bx + self.block_dims[0] * (by + self.block_dims[1] * bz)];
        if slot == EMPTY_VOLUME_BLOCK {
            return self.background;
        }
        let local = (ux & 7) + ((uy & 7) << 3) + ((uz & 7) << 6);
        self.blocks[slot as usize][local]
    }

    /// Trilinearly sample the sparse volume at world position `p`.
    #[inline]
    pub fn sample_world(&self, p: [f32; 3]) -> f32 {
        let inv = 1.0 / self.voxel_size;
        let fx = (p[0] - self.origin[0]) * inv - 0.5;
        let fy = (p[1] - self.origin[1]) * inv - 0.5;
        let fz = (p[2] - self.origin[2]) * inv - 0.5;
        let ix = fx.floor() as i32;
        let iy = fy.floor() as i32;
        let iz = fz.floor() as i32;
        let tx = fx - ix as f32;
        let ty = fy - iy as f32;
        let tz = fz - iz as f32;

        let c000 = self.get_voxel(ix, iy, iz);
        let c100 = self.get_voxel(ix + 1, iy, iz);
        let c010 = self.get_voxel(ix, iy + 1, iz);
        let c110 = self.get_voxel(ix + 1, iy + 1, iz);
        let c001 = self.get_voxel(ix, iy, iz + 1);
        let c101 = self.get_voxel(ix + 1, iy, iz + 1);
        let c011 = self.get_voxel(ix, iy + 1, iz + 1);
        let c111 = self.get_voxel(ix + 1, iy + 1, iz + 1);

        let c00 = c000 + (c100 - c000) * tx;
        let c10 = c010 + (c110 - c010) * tx;
        let c01 = c001 + (c101 - c001) * tx;
        let c11 = c011 + (c111 - c011) * tx;
        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;
        c0 + (c1 - c0) * tz
    }

    /// Walk macro-blocks along ray `origin + t * dir` within `[t_min, t_max]` via Amanatides–Woo 3D DDA.
    #[inline]
    pub fn dda_blocks(
        &self,
        ray_origin: [f32; 3],
        ray_dir: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> Option<DdaBlockIter> {
        DdaBlockIter::new(self, ray_origin, ray_dir, t_min, t_max)
    }
}
