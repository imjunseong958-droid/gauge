//! Stackless pre-order triangle BVH, Möller–Trumbore ray-triangle intersection, and deterministic
//! golden-angle (Vogel) low-discrepancy disk/cone sampling.
//!
//! Designed for zero-allocation traversal and strict panic freedom across `kerf-geom`,
//! `kerf-world` (on-the-fly VDTM camera projection, soft-shadow BVH visibility separation), and
//! solvers. AABB slab tests handle exact zero and subnormal ray directions without `0 * inf = NaN`,
//! guard large-coordinate subtraction overflow, pad leaf bounds for watertight `BARY_EPS` edges,
//! and apply Ize (2013) conservative rounding factors so axis-grazing rays cannot slip between
//! sibling boxes.

/// Golden angle on the circle: $\pi (3 - \sqrt{5}) \approx 2.3999632297286535$ rad.
pub const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653_5;

/// Maximum triangles stored inside one unsplit BVH leaf.
const LEAF_CAPACITY: usize = 8;

/// Conservative slab rounding factor (slightly above Ize 2013's $\gamma_3$) preventing false
/// AABB slab misses from IEEE-754 rounding in `(b - o) * inv_d`.
const SLAB_ROUND_PAD: f64 = 1.0 + 4.0 * f64::EPSILON;

/// Watertight edge tolerance for Möller–Trumbore barycentric coordinates.
const BARY_EPS: f64 = 1e-9;

/// Closest ray-triangle intersection returned by [`TriangleBvh::first_hit`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    /// Distance parameter along the input ray (`origin + t * dir`).
    pub t: f64,
    /// Original index into the `triangles` slice passed to [`TriangleBvh::build`].
    pub tri_index: u32,
    /// Clamped barycentric coordinates `[b0, b1, b2]` summing to `1.0` for triangle `[i0, i1, i2]`.
    pub bary: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BvhTri {
    tri_index: u32,
    p0: [f64; 3],
    e1: [f64; 3],
    e2: [f64; 3],
    min: [f64; 3],
    max: [f64; 3],
    centroid: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BvhNode {
    min: [f64; 3],
    max: [f64; 3],
    /// Leaf triangle slice `[start..end)`; `None` for internal nodes whose left child is `idx + 1`.
    leaf: Option<(usize, usize)>,
    /// Index of the next node in pre-order *after* this entire subtree.
    skip: usize,
}

/// Compact 32-byte GPU-ready stackless BVH node matching WebGPU / OpenCL `vec4` alignment.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuBvhNode {
    pub aabb_min: [f32; 3],
    /// For leaves (`count > 0`): start index in the reordered triangle array.
    /// For internal nodes (`count == 0`): left child node index (`idx + 1`).
    pub left_or_start: u32,
    pub aabb_max: [f32; 3],
    /// High bit 0 (`count > 0`): leaf triangle count in bits `[0..31]`, skip is `idx + 1`.
    /// High bit 1 (`skip_flag`): pre-order skip index encoded as `0x8000_0000 | skip`.
    pub skip_or_count: u32,
}

/// Flat stackless pre-order AABB bounding volume hierarchy over a triangle mesh.
///
/// Uses Karras (2012) 30-bit Morton Z-curve LBVH construction for $O(N \log N)$ build and
/// reverse-preorder bottom-up $O(N)$ zero-allocation [`TriangleBvh::refit`] for deforming meshes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriangleBvh {
    tris: Vec<BvhTri>,
    nodes: Vec<BvhNode>,
}

/// Canonical unified Linear BVH shared across physics broadphase, optical AOV rendering, LiDAR,
/// and 4D acoustics.
pub type UnifiedLBVH = TriangleBvh;

#[inline]
fn finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn max_abs3(v: [f64; 3]) -> f64 {
    v[0].abs().max(v[1].abs()).max(v[2].abs())
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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

/// Scale-invariant unit vector helper safe for both near-`f64::MAX` and subnormal inputs.
#[inline]
pub fn try_unit3(v: [f64; 3]) -> Option<[f64; 3]> {
    if !finite3(v) {
        return None;
    }
    let m = max_abs3(v);
    if !(m > 0.0 && m.is_finite()) {
        return None;
    }
    let x = v[0] / m;
    let y = v[1] / m;
    let z = v[2] / m;
    let inv_len = 1.0 / (x * x + y * y + z * z).sqrt();
    if inv_len.is_finite() {
        Some([x * inv_len, y * inv_len, z * inv_len])
    } else {
        None
    }
}

/// Prescaled Möller–Trumbore double-sided ray-triangle intersection against
/// `(p0, e1 = p1 - p0, e2 = p2 - p0)`.
///
/// Prescales `dir`, `(e1, e2)`, and `origin - p0` so the determinant threshold is scale-invariant
/// and extreme finite coordinates do not overflow or produce `NaN` barycentrics. Returns
/// `Some((t, [b0, b1, b2]))` when `origin + t * dir` hits within `[t_min, t_max]`.
#[inline]
pub fn ray_triangle_hit(
    origin: [f64; 3],
    dir: [f64; 3],
    p0: [f64; 3],
    e1: [f64; 3],
    e2: [f64; 3],
    t_min: f64,
    t_max: f64,
) -> Option<(f64, [f64; 3])> {
    if !(t_min.is_finite() && t_min <= t_max)
        || !(finite3(origin) && finite3(dir) && finite3(p0) && finite3(e1) && finite3(e2))
    {
        return None;
    }
    let sd = max_abs3(dir);
    let se = max_abs3(e1).max(max_abs3(e2));
    if !(sd > 0.0 && se > 0.0) {
        return None;
    }
    let d_s = [dir[0] / sd, dir[1] / sd, dir[2] / sd];
    let e1_s = [e1[0] / se, e1[1] / se, e1[2] / se];
    let e2_s = [e2[0] / se, e2[1] / se, e2[2] / se];

    let h_s = cross3(d_s, e2_s);
    let det_s = dot3(e1_s, h_s);
    if !det_s.is_finite() || det_s.abs() <= 1e-18 {
        return None;
    }
    let inv_det_s = 1.0 / det_s;
    if !inv_det_s.is_finite() {
        return None;
    }

    // Overflow-safe `origin - p0` (falls back to half-scaled difference near `f64::MAX`).
    let mut s = sub3(origin, p0);
    let s_extra = if finite3(s) {
        1.0
    } else {
        s = [
            0.5 * origin[0] - 0.5 * p0[0],
            0.5 * origin[1] - 0.5 * p0[1],
            0.5 * origin[2] - 0.5 * p0[2],
        ];
        if !finite3(s) {
            return None;
        }
        2.0
    };
    let ss_raw = max_abs3(s);
    if ss_raw == 0.0 {
        // Ray starts identically at vertex `p0`: barycentric `(1, 0, 0)` at `t = 0`.
        return (0.0 >= t_min && 0.0 <= t_max).then_some((0.0, [1.0, 0.0, 0.0]));
    }
    let s_s = [s[0] / ss_raw, s[1] / ss_raw, s[2] / ss_raw];

    let raw_b1 = dot3(s_s, h_s) * inv_det_s;
    let b1 = (raw_b1 * (ss_raw / se)) * s_extra;
    if !(-BARY_EPS..=1.0 + BARY_EPS).contains(&b1) {
        return None;
    }
    let q_s = cross3(s_s, e1_s);
    let raw_b2 = dot3(d_s, q_s) * inv_det_s;
    let b2 = (raw_b2 * (ss_raw / se)) * s_extra;
    // Negated predicate strictly rejects `NaN` in `b2` or `b1 + b2`.
    if !((-BARY_EPS..=1.0 + BARY_EPS).contains(&b2) && b1 + b2 <= 1.0 + BARY_EPS) {
        return None;
    }
    let raw_t = dot3(e2_s, q_s) * inv_det_s;
    let t = if (ss_raw / sd).is_finite() {
        (raw_t * (ss_raw / sd)) * s_extra
    } else {
        ((raw_t * ss_raw) / sd) * s_extra
    };
    if !(t.is_finite() && t >= t_min && t <= t_max) {
        return None;
    }
    let u = b1.clamp(0.0, 1.0);
    let v = b2.clamp(0.0, 1.0 - u);
    let w = (1.0 - u - v).max(0.0);
    Some((t, [w, u, v]))
}

#[inline]
fn slab_bound_t(bound: f64, origin: f64, dir: f64, inv: Option<f64>) -> f64 {
    let diff = bound - origin;
    if diff == 0.0 {
        return 0.0;
    }
    if diff.is_finite() {
        if let Some(inv_d) = inv {
            diff * inv_d
        } else {
            diff / dir
        }
    } else {
        (0.5 * bound - 0.5 * origin) / (0.5 * dir)
    }
}

#[inline]
fn slab_intersects(
    min: [f64; 3],
    max: [f64; 3],
    origin: [f64; 3],
    dir: [f64; 3],
    inv_dir: [Option<f64>; 3],
    t_min: f64,
    t_max: f64,
) -> bool {
    let mut enter = t_min;
    let mut leave = t_max;
    for axis in 0..3 {
        let d = dir[axis];
        if d == 0.0 {
            if origin[axis] < min[axis] || origin[axis] > max[axis] {
                return false;
            }
            continue;
        }
        let t0 = slab_bound_t(min[axis], origin[axis], d, inv_dir[axis]);
        let t1 = slab_bound_t(max[axis], origin[axis], d, inv_dir[axis]);
        if t0.is_nan() || t1.is_nan() {
            // Stay conservative on degenerate extreme-scale divisions rather than false-missing.
            continue;
        }
        let (lo, hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
        let hi_pad = if hi.is_infinite() {
            hi
        } else if hi > 0.0 {
            hi * SLAB_ROUND_PAD
        } else {
            hi / SLAB_ROUND_PAD
        };
        let lo_pad = if lo.is_infinite() {
            lo
        } else if lo < 0.0 {
            lo * SLAB_ROUND_PAD
        } else {
            lo / SLAB_ROUND_PAD
        };
        if lo_pad > enter {
            enter = lo_pad;
        }
        if hi_pad < leave {
            leave = hi_pad;
        }
        if enter > leave {
            return false;
        }
    }
    enter <= leave
}

#[inline]
fn safe_inv_dir(dir: [f64; 3]) -> [Option<f64>; 3] {
    [0, 1, 2].map(|a| {
        let d = dir[a];
        if d == 0.0 {
            None
        } else {
            let inv = 1.0 / d;
            (inv.is_finite() && inv.abs() >= f64::MIN_POSITIVE).then_some(inv)
        }
    })
}

#[inline]
fn expand_bits_10(mut v: u32) -> u32 {
    v = (v.wrapping_mul(0x0001_0001)) & 0xFF00_00FF;
    v = (v.wrapping_mul(0x0000_0101)) & 0x0F00_F00F;
    v = (v.wrapping_mul(0x0000_0011)) & 0xC30C_30C3;
    v = (v.wrapping_mul(0x0000_0005)) & 0x4924_9249;
    v
}

#[inline]
fn morton3d_30(nx: f64, ny: f64, nz: f64) -> u32 {
    let x = (nx.clamp(0.0, 1.0) * 1023.0).min(1023.0) as u32;
    let y = (ny.clamp(0.0, 1.0) * 1023.0).min(1023.0) as u32;
    let z = (nz.clamp(0.0, 1.0) * 1023.0).min(1023.0) as u32;
    (expand_bits_10(x) << 2) | (expand_bits_10(y) << 1) | expand_bits_10(z)
}

impl TriangleBvh {
    /// Build a stackless pre-order AABB BVH over `positions` and `triangles`.
    ///
    /// Triangles with out-of-range vertex indices, duplicate indices, non-finite coordinates, or
    /// indices exceeding `u32::MAX` are safely omitted so traversal never panics. Each leaf
    /// triangle's AABB is padded by `2 * BARY_EPS * span` to remain strictly conservative with
    /// [`ray_triangle_hit`]'s watertight edge tolerance.
    pub fn build(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Self {
        let mut tris = Vec::with_capacity(triangles.len());
        for (idx, &[i0, i1, i2]) in triangles.iter().enumerate() {
            let Ok(tri_index) = u32::try_from(idx) else {
                break;
            };
            if i0 == i1 || i1 == i2 || i2 == i0 {
                continue;
            }
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                positions.get(i0 as usize),
                positions.get(i1 as usize),
                positions.get(i2 as usize),
            ) else {
                continue;
            };
            if !(finite3(p0) && finite3(p1) && finite3(p2)) {
                continue;
            }
            let e1 = sub3(p1, p0);
            let e2 = sub3(p2, p0);
            if !(finite3(e1) && finite3(e2)) {
                continue;
            }
            let raw_min = [0, 1, 2].map(|a| p0[a].min(p1[a]).min(p2[a]));
            let raw_max = [0, 1, 2].map(|a| p0[a].max(p1[a]).max(p2[a]));
            let mut min = [0.0f64; 3];
            let mut max = [0.0f64; 3];
            for a in 0..3 {
                let half_span = 0.5 * raw_max[a] - 0.5 * raw_min[a];
                let pad = (4.0 * BARY_EPS * half_span).max(0.0);
                let lo = raw_min[a] - pad;
                let hi = raw_max[a] + pad;
                min[a] = if lo.is_finite() { lo } else { -f64::MAX };
                max[a] = if hi.is_finite() { hi } else { f64::MAX };
            }
            // Split division before summation so edges > 0.5 * f64::MAX cannot overflow.
            let centroid = [0, 1, 2].map(|a| p0[a] + e1[a] / 3.0 + e2[a] / 3.0);
            if !finite3(centroid) {
                continue;
            }
            tris.push(BvhTri {
                tri_index,
                p0,
                e1,
                e2,
                min,
                max,
                centroid,
            });
        }
        if tris.is_empty() {
            return Self::default();
        }
        Self::build_from_tris(tris)
    }

    /// Alias of [`Self::build`] emphasizing the Karras (2012) Morton-code Linear BVH path.
    #[inline]
    pub fn build_lbvh(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Self {
        Self::build(positions, triangles)
    }

    fn build_from_tris(mut tris: Vec<BvhTri>) -> Self {
        let len = tris.len();
        let est_nodes = (len / LEAF_CAPACITY.max(1)) * 2 + 4;
        let mut nodes = Vec::with_capacity(est_nodes);

        // Compute global centroid bounds for 30-bit Morton quantization.
        let mut cmin = [f64::INFINITY; 3];
        let mut cmax = [f64::NEG_INFINITY; 3];
        for t in &tris {
            for a in 0..3 {
                cmin[a] = cmin[a].min(t.centroid[a]);
                cmax[a] = cmax[a].max(t.centroid[a]);
            }
        }
        let span = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
        if len > LEAF_CAPACITY && finite3(span) {
            let inv_span = [
                if span[0] > 0.0 { 1.0 / span[0] } else { 0.0 },
                if span[1] > 0.0 { 1.0 / span[1] } else { 0.0 },
                if span[2] > 0.0 { 1.0 / span[2] } else { 0.0 },
            ];
            let mut keyed: Vec<(u64, BvhTri)> = tris
                .into_iter()
                .map(|t| {
                    let nx = ((t.centroid[0] - cmin[0]) * inv_span[0]).clamp(0.0, 1.0);
                    let ny = ((t.centroid[1] - cmin[1]) * inv_span[1]).clamp(0.0, 1.0);
                    let nz = ((t.centroid[2] - cmin[2]) * inv_span[2]).clamp(0.0, 1.0);
                    let morton = morton3d_30(nx, ny, nz);
                    let key = (u64::from(morton) << 32) | u64::from(t.tri_index);
                    (key, t)
                })
                .collect();
            keyed.sort_unstable_by_key(|(k, _)| *k);
            let keys: Vec<u64> = keyed.iter().map(|(k, _)| *k).collect();
            let sorted_tris: Vec<BvhTri> = keyed.into_iter().map(|(_, t)| t).collect();
            Self::build_karras_subtree(&keys, 0, len, &mut nodes);
            let mut bvh = Self {
                tris: sorted_tris,
                nodes,
            };
            bvh.refit_bounds_bottom_up();
            return bvh;
        }

        Self::build_node(&mut tris, 0, len, &mut nodes);
        Self { tris, nodes }
    }

    /// Karras (2012) binary radix tree split over strictly increasing 64-bit `(morton30 << 32) | id`
    /// keys, emitted directly in cache-friendly pre-order with skip links.
    fn build_karras_subtree(keys: &[u64], start: usize, end: usize, nodes: &mut Vec<BvhNode>) {
        let own = nodes.len();
        let count = end - start;
        nodes.push(BvhNode {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
            leaf: Some((start, end)),
            skip: 0,
        });
        if count > LEAF_CAPACITY {
            let first_code = keys[start];
            let last_code = keys[end - 1];
            let mid = if first_code == last_code {
                start + count / 2
            } else {
                let common_prefix = (first_code ^ last_code).leading_zeros();
                let mut split = start;
                let mut step = count;
                loop {
                    step = (step + 1) >> 1;
                    let new_split = split + step;
                    if new_split < end - 1 {
                        let split_prefix = (first_code ^ keys[new_split]).leading_zeros();
                        if split_prefix > common_prefix {
                            split = new_split;
                        }
                    }
                    if step <= 1 {
                        break;
                    }
                }
                split + 1
            };
            Self::build_karras_subtree(keys, start, mid, nodes);
            Self::build_karras_subtree(keys, mid, end, nodes);
            if let Some(node) = nodes.get_mut(own) {
                node.leaf = None;
            }
        }
        let after = nodes.len();
        if let Some(node) = nodes.get_mut(own) {
            node.skip = after;
        }
    }

    /// Fallback median-split builder for extreme near-`f64::MAX` coordinates whose centroid span
    /// overflows `f64`.
    fn build_node(tris: &mut [BvhTri], start: usize, end: usize, nodes: &mut Vec<BvhNode>) {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        let mut cmin = [f64::INFINITY; 3];
        let mut cmax = [f64::NEG_INFINITY; 3];
        for t in &tris[start..end] {
            for a in 0..3 {
                min[a] = min[a].min(t.min[a]);
                max[a] = max[a].max(t.max[a]);
                cmin[a] = cmin[a].min(t.centroid[a]);
                cmax[a] = cmax[a].max(t.centroid[a]);
            }
        }
        let own = nodes.len();
        nodes.push(BvhNode {
            min,
            max,
            leaf: Some((start, end)),
            skip: 0,
        });
        let count = end - start;
        if count > LEAF_CAPACITY {
            let mut axis = 0usize;
            let mut best_half_span = 0.5 * cmax[0] - 0.5 * cmin[0];
            for a in 1..3 {
                let half_span = 0.5 * cmax[a] - 0.5 * cmin[a];
                if half_span > best_half_span {
                    best_half_span = half_span;
                    axis = a;
                }
            }
            if best_half_span > 0.0 && best_half_span.is_finite() {
                let mid = start + count / 2;
                let rel_mid = mid - start;
                tris[start..end].select_nth_unstable_by(rel_mid, |a, b| {
                    a.centroid[axis]
                        .total_cmp(&b.centroid[axis])
                        .then_with(|| a.tri_index.cmp(&b.tri_index))
                });
                Self::build_node(tris, start, mid, nodes);
                Self::build_node(tris, mid, end, nodes);
                if let Some(node) = nodes.get_mut(own) {
                    node.leaf = None;
                }
            }
        }
        let after = nodes.len();
        if let Some(node) = nodes.get_mut(own) {
            node.skip = after;
        }
    }

    /// Recompute all node AABBs bottom-up in $O(N)$ with zero heap allocation using reverse
    /// pre-order traversal (`left = idx + 1`, `right = nodes[idx + 1].skip`).
    fn refit_bounds_bottom_up(&mut self) {
        for idx in (0..self.nodes.len()).rev() {
            if let Some((start, end)) = self.nodes[idx].leaf {
                let mut min = [f64::INFINITY; 3];
                let mut max = [f64::NEG_INFINITY; 3];
                for t in &self.tris[start..end] {
                    for a in 0..3 {
                        min[a] = min[a].min(t.min[a]);
                        max[a] = max[a].max(t.max[a]);
                    }
                }
                self.nodes[idx].min = min;
                self.nodes[idx].max = max;
            } else {
                let left = idx + 1;
                let right = self.nodes[left].skip;
                let (lmin, lmax) = (self.nodes[left].min, self.nodes[left].max);
                let (rmin, rmax) = (self.nodes[right].min, self.nodes[right].max);
                self.nodes[idx].min = [
                    lmin[0].min(rmin[0]),
                    lmin[1].min(rmin[1]),
                    lmin[2].min(rmin[2]),
                ];
                self.nodes[idx].max = [
                    lmax[0].max(rmax[0]),
                    lmax[1].max(rmax[1]),
                    lmax[2].max(rmax[2]),
                ];
            }
        }
    }

    /// Fast $O(N)$ zero-allocation in-place BVH refit for deforming meshes (skinned characters,
    /// cloth, MPM isosurfaces) whose triangle topology is unchanged.
    ///
    /// Returns `false` if any triangle index is out of bounds or non-finite, leaving the caller
    /// free to invoke a full [`Self::build`].
    pub fn refit(&mut self, positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> bool {
        if self.nodes.is_empty() {
            return triangles.is_empty();
        }
        for tri in &mut self.tris {
            let Some(&[i0, i1, i2]) = triangles.get(tri.tri_index as usize) else {
                return false;
            };
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                positions.get(i0 as usize),
                positions.get(i1 as usize),
                positions.get(i2 as usize),
            ) else {
                return false;
            };
            if !(finite3(p0) && finite3(p1) && finite3(p2)) {
                return false;
            }
            let e1 = sub3(p1, p0);
            let e2 = sub3(p2, p0);
            if !(finite3(e1) && finite3(e2)) {
                return false;
            }
            let raw_min = [0, 1, 2].map(|a| p0[a].min(p1[a]).min(p2[a]));
            let raw_max = [0, 1, 2].map(|a| p0[a].max(p1[a]).max(p2[a]));
            let mut min = [0.0f64; 3];
            let mut max = [0.0f64; 3];
            for a in 0..3 {
                let half_span = 0.5 * raw_max[a] - 0.5 * raw_min[a];
                let pad = (4.0 * BARY_EPS * half_span).max(0.0);
                let lo = raw_min[a] - pad;
                let hi = raw_max[a] + pad;
                min[a] = if lo.is_finite() { lo } else { -f64::MAX };
                max[a] = if hi.is_finite() { hi } else { f64::MAX };
            }
            let centroid = [0, 1, 2].map(|a| p0[a] + e1[a] / 3.0 + e2[a] / 3.0);
            if !finite3(centroid) {
                return false;
            }
            tri.p0 = p0;
            tri.e1 = e1;
            tri.e2 = e2;
            tri.min = min;
            tri.max = max;
            tri.centroid = centroid;
        }
        self.refit_bounds_bottom_up();
        true
    }

    /// Visit every original `tri_index` whose leaf AABB overlaps `[min, max]` in $O(\log T + k)$
    /// time with zero heap allocation (stackless pre-order traversal).
    pub fn query_aabb(&self, min: [f64; 3], max: [f64; 3], mut visit: impl FnMut(u32)) {
        if self.nodes.is_empty() || !finite3(min) || !finite3(max) {
            return;
        }
        let mut idx = 0usize;
        while let Some(node) = self.nodes.get(idx) {
            let overlaps = min[0] <= node.max[0]
                && max[0] >= node.min[0]
                && min[1] <= node.max[1]
                && max[1] >= node.min[1]
                && min[2] <= node.max[2]
                && max[2] >= node.min[2];
            if !overlaps {
                idx = node.skip;
                continue;
            }
            if let Some((start, end)) = node.leaf {
                for tri in &self.tris[start..end] {
                    if min[0] <= tri.max[0]
                        && max[0] >= tri.min[0]
                        && min[1] <= tri.max[1]
                        && max[1] >= tri.min[1]
                        && min[2] <= tri.max[2]
                        && max[2] >= tri.min[2]
                    {
                        visit(tri.tri_index);
                    }
                }
                idx = node.skip;
            } else {
                idx += 1;
            }
        }
    }

    /// Export this stackless hierarchy into 32-byte `f32` GPU nodes plus the reordered original
    /// triangle indices (`tri_order`) for WebGPU / OpenCL ray and contact traversal.
    pub fn to_gpu_nodes(&self) -> (Vec<GpuBvhNode>, Vec<u32>) {
        let gpu_nodes = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let aabb_min = [n.min[0] as f32, n.min[1] as f32, n.min[2] as f32];
                let aabb_max = [n.max[0] as f32, n.max[1] as f32, n.max[2] as f32];
                match n.leaf {
                    Some((start, end)) => GpuBvhNode {
                        aabb_min,
                        left_or_start: start as u32,
                        aabb_max,
                        skip_or_count: ((end - start) as u32) & 0x7fff_ffff,
                    },
                    None => GpuBvhNode {
                        aabb_min,
                        left_or_start: (i + 1) as u32,
                        aabb_max,
                        skip_or_count: 0x8000_0000 | ((n.skip as u32) & 0x7fff_ffff),
                    },
                }
            })
            .collect();
        let tri_order = self.tris.iter().map(|t| t.tri_index).collect();
        (gpu_nodes, tri_order)
    }

    /// True if no valid triangles are stored in this BVH.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    /// Number of valid triangles indexed in this BVH.
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// Root world-space AABB `(min, max)`, or `None` if empty.
    #[inline]
    pub fn bounds(&self) -> Option<([f64; 3], [f64; 3])> {
        self.nodes.first().map(|n| (n.min, n.max))
    }

    /// Find the closest hit along `origin + t * dir` with `t in [t_min, t_max]`.
    ///
    /// Equal-distance ties break deterministically toward the smaller `tri_index`.
    pub fn first_hit(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        t_max: f64,
    ) -> Option<RayHit> {
        if self.nodes.is_empty()
            || !finite3(origin)
            || !finite3(dir)
            || !(t_min.is_finite() && t_min <= t_max)
            || (dir[0] == 0.0 && dir[1] == 0.0 && dir[2] == 0.0)
        {
            return None;
        }
        let inv_dir = safe_inv_dir(dir);
        let mut best_t = t_max;
        let mut best: Option<RayHit> = None;
        let mut idx = 0usize;
        while let Some(node) = self.nodes.get(idx) {
            if !slab_intersects(node.min, node.max, origin, dir, inv_dir, t_min, best_t) {
                idx = node.skip;
                continue;
            }
            if let Some((start, end)) = node.leaf {
                for tri in &self.tris[start..end] {
                    if let Some((t, bary)) =
                        ray_triangle_hit(origin, dir, tri.p0, tri.e1, tri.e2, t_min, best_t)
                    {
                        let better = match best {
                            None => true,
                            Some(prev) => {
                                t < prev.t || (t == prev.t && tri.tri_index < prev.tri_index)
                            }
                        };
                        if better {
                            best_t = t;
                            best = Some(RayHit {
                                t,
                                tri_index: tri.tri_index,
                                bary,
                            });
                        }
                    }
                }
                idx = node.skip;
            } else {
                idx += 1;
            }
        }
        best
    }

    /// Find the closest hit passing `accept(tri_index, bary)` (e.g. single-sided back-face culling)
    /// along `origin + t * dir` with `t in [t_min, t_max]`.
    pub fn first_hit_filtered(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        t_max: f64,
        mut accept: impl FnMut(u32, [f64; 3]) -> bool,
    ) -> Option<RayHit> {
        if self.nodes.is_empty()
            || !finite3(origin)
            || !finite3(dir)
            || !(t_min.is_finite() && t_min <= t_max)
            || (dir[0] == 0.0 && dir[1] == 0.0 && dir[2] == 0.0)
        {
            return None;
        }
        let inv_dir = safe_inv_dir(dir);
        let mut best_t = t_max;
        let mut best: Option<RayHit> = None;
        let mut idx = 0usize;
        while let Some(node) = self.nodes.get(idx) {
            if !slab_intersects(node.min, node.max, origin, dir, inv_dir, t_min, best_t) {
                idx = node.skip;
                continue;
            }
            if let Some((start, end)) = node.leaf {
                for tri in &self.tris[start..end] {
                    if let Some((t, bary)) =
                        ray_triangle_hit(origin, dir, tri.p0, tri.e1, tri.e2, t_min, best_t)
                    {
                        if !accept(tri.tri_index, bary) {
                            continue;
                        }
                        let better = match best {
                            None => true,
                            Some(prev) => {
                                t < prev.t || (t == prev.t && tri.tri_index < prev.tri_index)
                            }
                        };
                        if better {
                            best_t = t;
                            best = Some(RayHit {
                                t,
                                tri_index: tri.tri_index,
                                bary,
                            });
                        }
                    }
                }
                idx = node.skip;
            } else {
                idx += 1;
            }
        }
        best
    }

    /// Return `true` if *any* triangle intersects `origin + t * dir` for `t in [t_min, t_max]`.
    ///
    /// Exits on the first hit for fast shadow / visibility queries.
    #[inline]
    pub fn any_hit(&self, origin: [f64; 3], dir: [f64; 3], t_min: f64, t_max: f64) -> bool {
        self.any_hit_ignoring(origin, dir, t_min, t_max, None)
    }

    /// Same as [`Self::any_hit`], optionally skipping the owning triangle `ignore_tri` so shadow
    /// rays near smooth-normal terminators or grazing cones cannot self-intersect their own facet.
    pub fn any_hit_ignoring(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        t_max: f64,
        ignore_tri: Option<u32>,
    ) -> bool {
        if self.nodes.is_empty()
            || !finite3(origin)
            || !finite3(dir)
            || !(t_min.is_finite() && t_min <= t_max)
            || (dir[0] == 0.0 && dir[1] == 0.0 && dir[2] == 0.0)
        {
            return false;
        }
        let inv_dir = safe_inv_dir(dir);
        let mut idx = 0usize;
        while let Some(node) = self.nodes.get(idx) {
            if !slab_intersects(node.min, node.max, origin, dir, inv_dir, t_min, t_max) {
                idx = node.skip;
                continue;
            }
            if let Some((start, end)) = node.leaf {
                for tri in &self.tris[start..end] {
                    if ignore_tri == Some(tri.tri_index) {
                        continue;
                    }
                    if ray_triangle_hit(origin, dir, tri.p0, tri.e1, tri.e2, t_min, t_max).is_some()
                    {
                        return true;
                    }
                }
                idx = node.skip;
            } else {
                idx += 1;
            }
        }
        false
    }

    /// Estimate fractional soft-shadow visibility `V(origin) in [0, 1]` toward an area light
    /// centered along `to_light` with angular half-angle `half_angle_rad` (clamped to `[0, pi/2]`)
    /// using `ray_count` deterministic golden-angle (Vogel) solid-angle cone rays.
    ///
    /// `bias_normal` is oriented into `shading_normal`'s hemisphere automatically before
    /// offsetting `origin` by `bias`. Rays dipping below `shading_normal`'s horizon count as
    /// self-occluded.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit bias vs shading normals prevent smooth-normal self-shadow acne on curved proxies"
    )]
    #[inline]
    pub fn cone_visibility(
        &self,
        origin: [f64; 3],
        bias_normal: [f64; 3],
        shading_normal: [f64; 3],
        to_light: [f64; 3],
        half_angle_rad: f64,
        ray_count: usize,
        bias: f64,
    ) -> f64 {
        self.cone_visibility_ignoring(
            origin,
            bias_normal,
            shading_normal,
            to_light,
            half_angle_rad,
            ray_count,
            bias,
            None,
        )
    }

    /// Same as [`Self::cone_visibility`], optionally excluding `ignore_tri` (the emitting triangle)
    /// to eliminate false self-intersection across curved smooth-normal terminators and wide cones.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit bias/shading normals and ignore_tri prevent curved-mesh shadow-terminator acne"
    )]
    pub fn cone_visibility_ignoring(
        &self,
        origin: [f64; 3],
        bias_normal: [f64; 3],
        shading_normal: [f64; 3],
        to_light: [f64; 3],
        half_angle_rad: f64,
        ray_count: usize,
        bias: f64,
        ignore_tri: Option<u32>,
    ) -> f64 {
        if ray_count == 0
            || !finite3(origin)
            || !half_angle_rad.is_finite()
            || !bias.is_finite()
            || bias < 0.0
        {
            return 0.0;
        }
        let Some(light_axis) = try_unit3(to_light) else {
            return 0.0;
        };
        let Some(n_shade) = try_unit3(shading_normal) else {
            return 0.0;
        };
        let mut n_bias = try_unit3(bias_normal).unwrap_or(n_shade);
        if dot3(n_bias, n_shade) < 0.0 {
            n_bias = [-n_bias[0], -n_bias[1], -n_bias[2]];
        }
        let alpha = half_angle_rad.clamp(0.0, std::f64::consts::FRAC_PI_2);
        let start = [
            origin[0] + n_bias[0] * bias,
            origin[1] + n_bias[1] * bias,
            origin[2] + n_bias[2] * bias,
        ];
        if !finite3(start) {
            return 0.0;
        }
        let coord_floor = 1e-12 * max_abs3(origin).max(1.0);
        let t_min = if bias > 0.0 {
            (bias * 0.25).max(coord_floor)
        } else {
            coord_floor
        };
        if ray_count == 1 || alpha == 0.0 {
            if dot3(light_axis, n_shade) <= 0.0 {
                return 0.0;
            }
            return if self.any_hit_ignoring(start, light_axis, t_min, f64::INFINITY, ignore_tri) {
                0.0
            } else {
                1.0
            };
        }
        let (t1, t2, axis) = orthonormal_basis_duff(light_axis);
        let mut unoccluded = 0usize;
        for k in 0..ray_count {
            let dir = golden_angle_cone_ray_in_basis(k, ray_count, alpha, t1, t2, axis);
            if dot3(dir, n_shade) <= 0.0 {
                continue;
            }
            if !self.any_hit_ignoring(start, dir, t_min, f64::INFINITY, ignore_tri) {
                unoccluded += 1;
            }
        }
        unoccluded as f64 / ray_count as f64
    }
}

/// Branchless right-handed orthonormal basis `(b1, b2, n)` from Duff et al. (2017). Smooth across
/// both poles (including `axis = [0, 0, -1]`), with the standard single hemisphere switch at
/// `z = 0`.
#[inline]
pub fn orthonormal_basis_duff(axis: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let n = try_unit3(axis).unwrap_or([0.0, 0.0, 1.0]);
    let sign = if n[2] < 0.0 { -1.0 } else { 1.0 };
    let a = -1.0 / (sign + n[2]);
    let b = n[0] * n[1] * a;
    let b1 = [1.0 + sign * n[0] * n[0] * a, sign * b, -sign * n[0]];
    let b2 = [b, sign + n[1] * n[1] * a, -n[1]];
    (b1, b2, n)
}

/// Generate `count` equal-area stratified `(x, y)` samples inside the unit disk using the
/// deterministic golden-angle (Vogel) phyllotaxis spiral.
pub fn golden_angle_disk_samples(count: usize) -> Vec<[f64; 2]> {
    if count == 0 {
        return Vec::new();
    }
    let inv_n = 1.0 / count as f64;
    (0..count)
        .map(|k| {
            let r = ((k as f64 + 0.5) * inv_n).sqrt();
            let theta = k as f64 * GOLDEN_ANGLE;
            let (s, c) = theta.sin_cos();
            [r * c, r * s]
        })
        .collect()
}

#[inline]
fn golden_angle_cone_ray_in_basis(
    k: usize,
    count: usize,
    half_angle_rad: f64,
    t1: [f64; 3],
    t2: [f64; 3],
    axis: [f64; 3],
) -> [f64; 3] {
    let u = (k as f64 + 0.5) / count.max(1) as f64;
    // Uniform solid-angle spherical cap map: `cos(theta) = 1 - u * (1 - cos(alpha))`,
    // computing `sin(theta) = sqrt(d * (2 - d))` to avoid cancellation for tiny `half_angle_rad`.
    let one_minus_cos = 2.0 * (0.5 * half_angle_rad).sin().powi(2);
    let d = (u * one_minus_cos).clamp(0.0, 2.0);
    let cos_theta = 1.0 - d;
    let sin_theta = (d * (2.0 - d)).max(0.0).sqrt();
    let phi = k as f64 * GOLDEN_ANGLE;
    let (s, c) = phi.sin_cos();
    let w1 = sin_theta * c;
    let w2 = sin_theta * s;
    [
        w1 * t1[0] + w2 * t2[0] + cos_theta * axis[0],
        w1 * t1[1] + w2 * t2[1] + cos_theta * axis[1],
        w1 * t1[2] + w2 * t2[2] + cos_theta * axis[2],
    ]
}

/// Deterministic `k`-th unit direction (`k` clamped to `0..count`) sampled uniformly in solid
/// angle inside the cone of half-angle `half_angle_rad` around `axis`.
pub fn golden_angle_cone_ray(
    k: usize,
    count: usize,
    axis: [f64; 3],
    half_angle_rad: f64,
) -> [f64; 3] {
    let (t1, t2, unit_axis) = orthonormal_basis_duff(axis);
    if count <= 1 || !(half_angle_rad > 0.0 && half_angle_rad.is_finite()) {
        return unit_axis;
    }
    let idx = k.min(count - 1);
    let alpha = half_angle_rad.clamp(0.0, std::f64::consts::PI);
    golden_angle_cone_ray_in_basis(idx, count, alpha, t1, t2, unit_axis)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn norm3(v: [f64; 3]) -> f64 {
        let m = max_abs3(v);
        if m == 0.0 || !m.is_finite() {
            return 0.0;
        }
        let (x, y, z) = (v[0] / m, v[1] / m, v[2] / m);
        m * (x * x + y * y + z * z).sqrt()
    }

    fn brute_first_hit(
        positions: &[[f64; 3]],
        triangles: &[[u32; 3]],
        origin: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        t_max: f64,
    ) -> Option<RayHit> {
        let mut best: Option<RayHit> = None;
        for (idx, &[i0, i1, i2]) in triangles.iter().enumerate() {
            if i0 == i1 || i1 == i2 || i2 == i0 {
                continue;
            }
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                positions.get(i0 as usize),
                positions.get(i1 as usize),
                positions.get(i2 as usize),
            ) else {
                continue;
            };
            let e1 = sub3(p1, p0);
            let e2 = sub3(p2, p0);
            let limit = best.map_or(t_max, |b| b.t);
            if let Some((t, bary)) = ray_triangle_hit(origin, dir, p0, e1, e2, t_min, limit) {
                let tri_index = idx as u32;
                let better = match best {
                    None => true,
                    Some(prev) => t < prev.t || (t == prev.t && tri_index < prev.tri_index),
                };
                if better {
                    best = Some(RayHit { t, tri_index, bary });
                }
            }
        }
        best
    }

    #[test]
    fn duff_basis_is_right_handed_orthonormal_including_south_pole() {
        for axis in [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.3, -0.7, 0.648],
            [-1e-9, 2e-9, -1.0],
            [1.5e308, 1.5e308, 1.5e308],
            [5e-324, 5e-324, 0.0],
        ] {
            let (b1, b2, n) = orthonormal_basis_duff(axis);
            assert!((norm3(b1) - 1.0).abs() < 1e-12);
            assert!((norm3(b2) - 1.0).abs() < 1e-12);
            assert!((norm3(n) - 1.0).abs() < 1e-12);
            assert!(dot3(b1, b2).abs() < 1e-12);
            assert!(dot3(b1, n).abs() < 1e-12);
            assert!(dot3(b2, n).abs() < 1e-12);
            assert!((dot3(cross3(b1, b2), n) - 1.0).abs() < 1e-12, "{axis:?}");
        }
    }

    #[test]
    fn golden_angle_disk_and_cone_stratification_invariants() {
        let pts = golden_angle_disk_samples(32);
        assert_eq!(pts.len(), 32);
        let mut cx = 0.0;
        let mut cy = 0.0;
        let mut r2_sum = 0.0;
        for &[x, y] in &pts {
            let r2 = x * x + y * y;
            assert!(r2 > 0.0 && r2 < 1.0);
            cx += x;
            cy += y;
            r2_sum += r2;
        }
        assert!((r2_sum / 32.0 - 0.5).abs() < 1e-12);
        assert!(cx.abs() / 32.0 < 0.08 && cy.abs() / 32.0 < 0.08);

        let alpha = 15.0f64.to_radians();
        let axis = try_unit3([0.4, -0.8, -0.44]).unwrap();
        let cos_limit = alpha.cos();
        for k in 0..32 {
            let d = golden_angle_cone_ray(k, 32, axis, alpha);
            assert!((norm3(d) - 1.0).abs() < 1e-12);
            assert!(dot3(d, axis) >= cos_limit - 1e-12);
        }
        // Small-angle cone preserves non-zero transverse component without cancellation.
        let tiny = golden_angle_cone_ray(0, 2, [0.0, 0.0, 1.0], 1e-8);
        assert!(tiny[0].hypot(tiny[1]) > 4e-9, "tiny={tiny:?}");
        // Out-of-range `k` clamps inside cone.
        let clamped = golden_angle_cone_ray(999, 32, axis, alpha);
        assert!(dot3(clamped, axis) >= cos_limit - 1e-12);
    }

    #[test]
    fn bvh_rejects_nan_barycentric_and_handles_subnormal_and_edge_eps_rays() {
        // Extreme finite counterexample that previously yielded `b2 = NaN`.
        assert!(ray_triangle_hit(
            [0.0, 0.5, 0.7e308],
            [10.0, 10.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 0.0],
            [0.0, 0.0, 1.0],
            0.0,
            1.0
        )
        .is_none());

        // Subnormal ray component must not be misclassified as parallel `dir[0] == 0`.
        let sub_pos = vec![
            [0.005, -1.0, 1e308],
            [0.02, -1.0, 1e308],
            [0.01, 1.0, 1e308],
        ];
        let sub_tris = vec![[0, 1, 2]];
        let sub_bvh = TriangleBvh::build(&sub_pos, &sub_tris);
        let sub_hit = sub_bvh.first_hit([0.0, 0.0, 0.0], [1e-310, 0.0, 1.0], 0.0, f64::INFINITY);
        let sub_brute = brute_first_hit(
            &sub_pos,
            &sub_tris,
            [0.0, 0.0, 0.0],
            [1e-310, 0.0, 1.0],
            0.0,
            f64::INFINITY,
        );
        assert_eq!(sub_hit.is_some(), sub_brute.is_some());

        // Watertight `BARY_EPS` edge ray must match brute-force linear scan.
        let edge_pos = vec![[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 1.0, 2.0]];
        let edge_tris = vec![[0, 1, 2]];
        let edge_bvh = TriangleBvh::build(&edge_pos, &edge_tris);
        let h_bvh = edge_bvh.first_hit([-5e-10, 0.5, 0.0], [0.0, 0.0, 1.0], 0.0, 10.0);
        let h_brute = brute_first_hit(
            &edge_pos,
            &edge_tris,
            [-5e-10, 0.5, 0.0],
            [0.0, 0.0, 1.0],
            0.0,
            10.0,
        );
        assert!(h_brute.is_some());
        assert_eq!(h_bvh, h_brute);

        // Micro-scale triangle (`edge = 1e-12`) hits cleanly via scale-invariant prescaling.
        let micro_pos = vec![[0.0, 0.0, 1.0], [1e-12, 0.0, 1.0], [0.0, 1e-12, 1.0]];
        let micro_bvh = TriangleBvh::build(&micro_pos, &[[0, 1, 2]]);
        assert!(micro_bvh
            .first_hit([2e-13, 2e-13, 0.0], [0.0, 0.0, 1.0], 0.0, 10.0)
            .is_some());
    }

    #[test]
    fn bvh_handles_degenerate_out_of_range_nonfinite_and_axis_aligned_rays() {
        let positions = vec![
            [-1.0, -1.0, 2.0],
            [1.0, -1.0, 2.0],
            [1.0, 1.0, 2.0],
            [-1.0, 1.0, 2.0],
            [f64::NAN, 0.0, 1.0],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3], [0, 0, 1], [0, 1, 4], [0, 1, 99]];
        let bvh = TriangleBvh::build(&positions, &triangles);
        assert_eq!(bvh.triangle_count(), 2);
        let hit = bvh
            .first_hit([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1e-4, 100.0)
            .expect("axis-aligned hit");
        assert!((hit.t - 2.0).abs() < 1e-12);
        assert_eq!(hit.tri_index, 0);
        assert!(bvh
            .first_hit([f64::NAN, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0, 10.0)
            .is_none());
        assert!(!bvh.any_hit([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0, 10.0));
        assert!(!bvh.any_hit([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 5.0, 1.0));
    }

    #[test]
    fn cone_visibility_recovers_exact_umbra_penumbra_lit_and_avoids_terminator_self_hit() {
        let positions = vec![
            [-4.0, 0.0, -4.0],
            [4.0, 0.0, -4.0],
            [4.0, 0.0, 4.0],
            [-4.0, 0.0, 4.0],
            [-4.0, -1.0, -4.0],
            [0.0, -1.0, -4.0],
            [0.0, -1.0, 4.0],
            [-4.0, -1.0, 4.0],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let bvh = TriangleBvh::build(&positions, &triangles);
        let up = [0.0, -1.0, 0.0];
        let alpha = 15.0f64.to_radians();
        // Inverted `bias_normal` auto-orients toward `shading_normal`.
        let v_lit = bvh.cone_visibility([1.5, 0.0, 0.0], [0.0, 1.0, 0.0], up, up, alpha, 32, 1e-3);
        let v_umbra = bvh.cone_visibility([-1.5, 0.0, 0.0], up, up, up, alpha, 32, 1e-3);
        let v_edge = bvh.cone_visibility([0.0, 0.0, 0.0], up, up, up, alpha, 32, 1e-3);
        assert_eq!(v_umbra, 0.0);
        assert_eq!(v_lit, 1.0);
        assert!((v_edge - 0.5).abs() < 0.1, "v_edge={v_edge}");

        // Single isolated triangle at smooth-normal terminator: `dot(n_shade, l) > 0` while
        // `dot(n_face, l) < 0`. Passing `ignore_tri = Some(0)` prevents false self-occlusion.
        let tri_pos = vec![[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
        let single_bvh = TriangleBvh::build(&tri_pos, &[[0, 1, 2]]);
        let n_face = [0.0, -1.0, 0.0];
        let n_shade = try_unit3([0.5, -0.866, 0.0]).unwrap();
        let light = try_unit3([0.98, 0.2, 0.0]).unwrap(); // below n_face, above n_shade
        let v_term = single_bvh.cone_visibility_ignoring(
            [0.0, 0.0, 0.0],
            n_face,
            n_shade,
            light,
            0.0,
            1,
            1e-3,
            Some(0),
        );
        assert_eq!(v_term, 1.0);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        #[test]
        fn bvh_matches_bruteforce_linear_scan_on_random_meshes(
            verts in prop::collection::vec(
                (-5.0f64..5.0, -5.0f64..5.0, -5.0f64..5.0),
                12..40
            ),
            tri_count in 12usize..60,
            seed in any::<u64>(),
        ) {
            let positions: Vec<[f64; 3]> = verts.into_iter().map(|(x, y, z)| [x, y, z]).collect();
            let n = positions.len();
            let mut rng = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            let mut triangles = Vec::with_capacity(tri_count);
            for _ in 0..tri_count {
                let a = (next_u64() as usize % n) as u32;
                let b = (next_u64() as usize % n) as u32;
                let c = (next_u64() as usize % n) as u32;
                triangles.push([a, b, c]);
            }
            let bvh = TriangleBvh::build(&positions, &triangles);
            for r in 0..32 {
                let mut f = || (next_u64() as f64 / u64::MAX as f64) * 10.0 - 5.0;
                let origin = [f(), f(), f()];
                let dir = match r % 4 {
                    0 => [0.0, 0.0, if next_u64() & 1 == 0 { 1.0 } else { -1.0 }],
                    1 => [if next_u64() & 1 == 0 { 1.0 } else { -1.0 }, 0.0, 0.0],
                    _ => [f(), f(), f()],
                };
                if dir == [0.0, 0.0, 0.0] {
                    continue;
                }
                let got = bvh.first_hit(origin, dir, 1e-4, 25.0);
                let expect = brute_first_hit(&positions, &triangles, origin, dir, 1e-4, 25.0);
                match (got, expect) {
                    (Some(g), Some(e)) => {
                        prop_assert_eq!(g.tri_index, e.tri_index);
                        prop_assert!((g.t - e.t).abs() <= 1e-12);
                        let sum = g.bary[0] + g.bary[1] + g.bary[2];
                        prop_assert!((sum - 1.0).abs() <= 1e-12);
                    }
                    (None, None) => {}
                    (g, e) => prop_assert!(false, "mismatch: bvh={g:?} brute={e:?}"),
                }
                prop_assert_eq!(
                    bvh.any_hit(origin, dir, 1e-4, 25.0),
                    expect.is_some()
                );
            }
        }
    }

    #[test]
    fn unified_lbvh_refit_and_query_aabb_match_brute_force_after_deformation() {
        let mut positions = Vec::new();
        let mut triangles = Vec::new();
        let n = 6usize;
        for iy in 0..=n {
            for ix in 0..=n {
                positions.push([ix as f64 * 0.25, iy as f64 * 0.25, 0.0]);
            }
        }
        let s = n + 1;
        for iy in 0..n {
            for ix in 0..n {
                let a = (iy * s + ix) as u32;
                let b = a + 1;
                let c = a + s as u32;
                let d = c + 1;
                triangles.push([a, b, c]);
                triangles.push([b, d, c]);
            }
        }
        let mut bvh = UnifiedLBVH::build_lbvh(&positions, &triangles);
        let (gpu_nodes, tri_order) = bvh.to_gpu_nodes();
        assert!(!gpu_nodes.is_empty());
        assert_eq!(tri_order.len(), triangles.len());

        // Deform all vertices by a non-uniform translation + Z-wave and refit in-place.
        for p in &mut positions {
            p[0] += 1.5;
            p[2] = 0.3 * (p[0] * 2.0 + p[1]).sin();
        }
        assert!(bvh.refit(&positions, &triangles));

        let qmin = [1.8, 0.2, -0.5];
        let qmax = [2.4, 0.9, 0.5];
        let mut got = Vec::new();
        bvh.query_aabb(qmin, qmax, |ti| got.push(ti));
        got.sort_unstable();

        let mut expected = Vec::new();
        for (ti, &[i0, i1, i2]) in triangles.iter().enumerate() {
            let p0 = positions[i0 as usize];
            let p1 = positions[i1 as usize];
            let p2 = positions[i2 as usize];
            let tmin = [0, 1, 2].map(|a| p0[a].min(p1[a]).min(p2[a]));
            let tmax = [0, 1, 2].map(|a| p0[a].max(p1[a]).max(p2[a]));
            if qmin[0] <= tmax[0]
                && qmax[0] >= tmin[0]
                && qmin[1] <= tmax[1]
                && qmax[1] >= tmin[1]
                && qmin[2] <= tmax[2]
                && qmax[2] >= tmin[2]
            {
                expected.push(ti as u32);
            }
        }
        assert_eq!(got, expected);

        // Ray hits after refit must match brute-force on the deformed mesh.
        for sample in 0..8 {
            let ox = 1.6 + sample as f64 * 0.15;
            let oy = 0.2 + sample as f64 * 0.12;
            let orig = [ox, oy, 2.0];
            let dir = [0.0, 0.0, -1.0];
            let hit = bvh.first_hit(orig, dir, 1e-4, 10.0);
            let brute = brute_first_hit(&positions, &triangles, orig, dir, 1e-4, 10.0);
            assert_eq!(hit.map(|h| h.tri_index), brute.map(|h| h.tri_index));
        }
    }
}
