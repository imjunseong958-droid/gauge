//! High-speed exact 3D Voronoi fracture using `crate::bvh::Tree` best-first nearest-neighbor
//! search with exact $4 r_{\max}^2$ bounding-sphere termination pruning and deterministic
//! multi-threaded shard clipping (`std::thread::scope`, zero external threading crates).
//!
//! Proof of exactness ($4 r_{\max}^2$ bound):
//! For any site $s_i$ whose current clipped cell fits inside the ball $\|v - s_i\| \le r_{\max}$,
//! any other site $s_j$ with $\|s_j - s_i\|^2 > 4 r_{\max}^2$ places its bisector plane at distance
//! $\frac{1}{2}\|s_j - s_i\| > r_{\max}$ from $s_i$. By Cauchy–Schwarz, every vertex $v$ of the
//! cell strictly lies on the kept side of that bisector, so $s_j$ can never clip the cell.

use super::{add3, cross3, dot3, len3, merge, mul3, sub3, FractureConstraint, FractureResult};
use crate::bvh::{try_unit3, Tree};
use crate::geo::{AttrColumn, GeoError, GeoTable, PrimKind};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

#[derive(Clone)]
struct ClipFace {
    verts: Vec<[f64; 3]>,
    inside: bool,
    neighbor: Option<usize>,
}

type CutSegment = ([f64; 3], [f64; 3]);

/// Min-heap item ordered by ascending squared distance (finite values only).
#[derive(Clone, Copy)]
struct HeapEntry {
    dist_sq: f64,
    node_idx: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist_sq.to_bits() == other.dist_sq.to_bits() && self.node_idx == other.node_idx
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order so BinaryHeap acts as a min-heap on dist_sq.
        other
            .dist_sq
            .total_cmp(&self.dist_sq)
            .then_with(|| other.node_idx.cmp(&self.node_idx))
    }
}

#[inline]
fn point_aabb_dist_sq(p: [f64; 3], min: [f64; 3], max: [f64; 3]) -> f64 {
    let mut sum = 0.0;
    for k in 0..3 {
        let d = if p[k] < min[k] {
            min[k] - p[k]
        } else if p[k] > max[k] {
            p[k] - max[k]
        } else {
            0.0
        };
        sum += d * d;
    }
    sum
}

#[inline]
fn cell_max_radius_sq(faces: &[ClipFace], site: [f64; 3]) -> f64 {
    let mut r2 = 0.0f64;
    for f in faces {
        for &v in &f.verts {
            let d = sub3(v, site);
            r2 = r2.max(dot3(d, d));
        }
    }
    r2
}

/// Build a balanced median-split spatial `Tree` over Voronoi sites for $O(\log S)$ best-first
/// neighbor queries without introducing any second tree structure.
fn build_site_tree(sites: &[[f64; 3]]) -> (Tree, Vec<(usize, [f64; 3])>) {
    let mut indexed: Vec<(usize, [f64; 3])> = sites.iter().copied().enumerate().collect();
    let about = |item: &(usize, [f64; 3])| (item.1, item.1);
    let tree = Tree::build(
        &mut indexed,
        false,
        Some(&about),
        &mut |slice, (from, to), node| {
            if to - from <= 8 {
                return None;
            }
            let ex = node.max[0] - node.min[0];
            let ey = node.max[1] - node.min[1];
            let ez = node.max[2] - node.min[2];
            let axis = if ex >= ey && ex >= ez {
                0
            } else if ey >= ez {
                1
            } else {
                2
            };
            let mid = (from + to) / 2;
            let local_mid = mid - from;
            slice[from..to].select_nth_unstable_by(local_mid, |a, b| {
                a.1[axis].total_cmp(&b.1[axis]).then_with(|| a.0.cmp(&b.0))
            });
            Some(mid)
        },
    );
    (tree, indexed)
}

struct SiteShardOut {
    site_idx: usize,
    geo: GeoTable,
    /// Surviving shared-interface contributions `(other_site, area, weighted_centroid, normal)`.
    interfaces: Vec<(usize, f64, [f64; 3], [f64; 3])>,
}

fn clip_one_site(
    site_idx: usize,
    si: [f64; 3],
    base_faces: &[ClipFace],
    tree: &Tree,
    indexed_sites: &[(usize, [f64; 3])],
    interior_group: &str,
) -> Result<Option<SiteShardOut>, GeoError> {
    let mut faces = base_faces.to_vec();
    if faces.is_empty() {
        return Ok(None);
    }

    let mut r_max_sq = cell_max_radius_sq(&faces, si);
    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::new();
    if !tree.nodes.is_empty() {
        let root_d2 = point_aabb_dist_sq(si, tree.nodes[0].min, tree.nodes[0].max);
        heap.push(HeapEntry {
            dist_sq: root_d2,
            node_idx: 0,
        });
    }

    let mut leaf_candidates: Vec<(f64, usize, [f64; 3])> = Vec::with_capacity(16);

    while let Some(top) = heap.pop() {
        if faces.is_empty() {
            break;
        }
        // Exact 4*r_max^2 Voronoi termination bound.
        if top.dist_sq > 4.0 * r_max_sq + 1e-6 {
            break;
        }
        let node = tree.nodes[top.node_idx];
        if let Some((start, end)) = node.leaf {
            leaf_candidates.clear();
            for &(j, sj) in &indexed_sites[start..end] {
                if j == site_idx {
                    continue;
                }
                let diff = sub3(sj, si);
                let d2 = dot3(diff, diff);
                if d2 <= 4.0 * r_max_sq + 1e-6 {
                    leaf_candidates.push((d2, j, sj));
                }
            }
            leaf_candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (d2, j, sj) in &leaf_candidates {
                if faces.is_empty() || *d2 > 4.0 * r_max_sq + 1e-6 {
                    break;
                }
                if clip_faces_by_bisector(&mut faces, si, *sj, *j) {
                    r_max_sq = cell_max_radius_sq(&faces, si);
                }
            }
        } else {
            let left = top.node_idx + 1;
            let right = tree.nodes[left].skip;
            let ld2 = point_aabb_dist_sq(si, tree.nodes[left].min, tree.nodes[left].max);
            if ld2 <= 4.0 * r_max_sq + 1e-6 {
                heap.push(HeapEntry {
                    dist_sq: ld2,
                    node_idx: left,
                });
            }
            let rd2 = point_aabb_dist_sq(si, tree.nodes[right].min, tree.nodes[right].max);
            if rd2 <= 4.0 * r_max_sq + 1e-6 {
                heap.push(HeapEntry {
                    dist_sq: rd2,
                    node_idx: right,
                });
            }
        }
    }

    if faces.is_empty() {
        return Ok(None);
    }

    let mut shard = GeoTable::new();
    let mut inside_mask = Vec::with_capacity(faces.len());
    let mut outside_mask = Vec::with_capacity(faces.len());
    let mut interfaces = Vec::new();

    for f in &faces {
        let mut ring = Vec::with_capacity(f.verts.len());
        for &v in &f.verts {
            ring.push(shard.add_point(v)?);
        }
        shard.add_polygon(&ring)?;
        inside_mask.push(f.inside);
        outside_mask.push(!f.inside);

        if let Some(nbr) = f.neighbor
            && site_idx < nbr
        {
            let (area, centroid) = polygon_area_and_centroid(&f.verts);
            if area > 1e-10 {
                // Find neighbor position from original site coordinates via `indexed_sites` lookup
                // not needed: store centroid/area and resolve normal from sites in caller.
                interfaces.push((nbr, area, mul3(centroid, area), [0.0; 3]));
            }
        }
    }

    shard.set_prim_group(interior_group, inside_mask)?;
    shard.set_prim_group("outside", outside_mask)?;
    let mut welded = shard.weld_points(1e-6)?;
    welded.compute_normals()?;

    Ok(Some(SiteShardOut {
        site_idx,
        geo: welded,
        interfaces,
    }))
}

/// Clip `faces` in place against the Voronoi bisector separating `si` from `sj`.
/// Returns `true` if the cell was modified (so the caller should tighten `r_max_sq`).
fn clip_faces_by_bisector(
    faces: &mut Vec<ClipFace>,
    si: [f64; 3],
    sj: [f64; 3],
    nbr_idx: usize,
) -> bool {
    let diff = sub3(sj, si);
    let Some(normal) = try_unit3(diff) else {
        return false;
    };
    let mid = mul3(add3(si, sj), 0.5);
    let plane_d = dot3(normal, mid);

    let mut max_signed = f64::NEG_INFINITY;
    let mut min_signed = f64::INFINITY;
    for f in faces.iter() {
        for &v in &f.verts {
            let s = dot3(normal, v) - plane_d;
            max_signed = max_signed.max(s);
            min_signed = min_signed.min(s);
        }
    }
    if max_signed <= 1e-9 {
        return false;
    }
    if min_signed >= -1e-9 {
        faces.clear();
        return true;
    }

    let mut next_faces = Vec::with_capacity(faces.len() + 2);
    let mut cut_segments: Vec<CutSegment> = Vec::new();

    for f in faces.drain(..) {
        let (clipped, segs) = clip_polygon_halfspace(&f.verts, normal, plane_d);
        if clipped.len() >= 3 {
            next_faces.push(ClipFace {
                verts: clipped,
                inside: f.inside,
                neighbor: f.neighbor,
            });
        }
        cut_segments.extend(segs);
    }

    for loop_pts in stitch_cut_loops(&cut_segments, 1e-6) {
        if loop_pts.len() >= 3 {
            next_faces.push(ClipFace {
                verts: loop_pts,
                inside: true,
                neighbor: Some(nbr_idx),
            });
        }
    }
    *faces = next_faces;
    true
}

/// Exact 3D Voronoi fracture by spatial-tree-pruned ($4 r_{\max}^2$) half-space Sutherland–Hodgman
/// clipping with manifold cap reconstruction and surviving-interface constraint network extraction.
pub fn voronoi_fracture(
    geo: &GeoTable,
    sites: &[[f64; 3]],
    interior_group: &str,
) -> Result<FractureResult, GeoError> {
    geo.validate()?;
    if sites.is_empty() {
        return Err(GeoError::InvalidParameter {
            op: "voronoi_fracture",
            reason: "at least one Voronoi site is required".to_owned(),
        });
    }
    if geo.polygon_count() == 0 {
        return Err(GeoError::EmptyGeometry {
            op: "voronoi_fracture",
        });
    }

    let mut base_faces = Vec::with_capacity(geo.polygon_count());
    for pi in 0..geo.prim_count() {
        if !matches!(geo.prim_kinds[pi], PrimKind::Polygon) {
            continue;
        }
        let Some(pts) = geo.prim_points(pi) else {
            continue;
        };
        base_faces.push(ClipFace {
            verts: pts.iter().map(|&idx| geo.positions[idx as usize]).collect(),
            inside: false,
            neighbor: None,
        });
    }

    let (tree, indexed_sites) = build_site_tree(sites);

    // Deterministic parallel shard clipping using std::thread::scope when site count justifies it.
    let workers = if sites.len() >= 24 {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(sites.len() / 8)
            .max(1)
    } else {
        1
    };

    let raw_shards: Vec<Result<Option<SiteShardOut>, GeoError>> = if workers <= 1 {
        sites
            .iter()
            .enumerate()
            .map(|(i, &si)| {
                clip_one_site(i, si, &base_faces, &tree, &indexed_sites, interior_group)
            })
            .collect()
    } else {
        let chunk_size = sites.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for chunk_idx in 0..workers {
                let start = chunk_idx * chunk_size;
                if start >= sites.len() {
                    break;
                }
                let end = (start + chunk_size).min(sites.len());
                let base_ref = &base_faces;
                let tree_ref = &tree;
                let idx_ref = &indexed_sites;
                handles.push(scope.spawn(move || {
                    let mut out = Vec::with_capacity(end - start);
                    for (offset, &si) in sites[start..end].iter().enumerate() {
                        let i = start + offset;
                        out.push(clip_one_site(
                            i,
                            si,
                            base_ref,
                            tree_ref,
                            idx_ref,
                            interior_group,
                        ));
                    }
                    out
                }));
            }
            let mut all = Vec::with_capacity(sites.len());
            for h in handles {
                if let Ok(part) = h.join() {
                    all.extend(part);
                }
            }
            all
        })
    };

    type ConstraintAcc = (f64, [f64; 3], [f64; 3]);
    let mut piece_geos: Vec<GeoTable> = Vec::new();
    let mut constraint_acc: BTreeMap<(usize, usize), ConstraintAcc> = BTreeMap::new();
    let mut site_to_piece: HashMap<usize, i64> = HashMap::new();

    for item in raw_shards {
        let Some(mut out) = item? else {
            continue;
        };
        let piece_id = piece_geos.len() as i64;
        site_to_piece.insert(out.site_idx, piece_id);
        out.geo.set_prim_attr(
            "piece",
            AttrColumn::Int(vec![piece_id; out.geo.prim_count()]),
        )?;
        let si = sites[out.site_idx];
        for (nbr, area, weighted_c, _) in out.interfaces {
            let n_ij = try_unit3(sub3(sites[nbr], si)).unwrap_or([0.0, 1.0, 0.0]);
            let entry = constraint_acc
                .entry((out.site_idx, nbr))
                .or_insert((0.0, [0.0; 3], n_ij));
            entry.0 += area;
            entry.1 = add3(entry.1, weighted_c);
        }
        piece_geos.push(out.geo);
    }

    let refs: Vec<&GeoTable> = piece_geos.iter().collect();
    let merged = merge(&refs)?;

    let mut constraints = Vec::new();
    for ((sa, sb), (area, weighted_c, normal)) in constraint_acc {
        if let (Some(&pa), Some(&pb)) = (site_to_piece.get(&sa), site_to_piece.get(&sb))
            && area > 1e-10
        {
            constraints.push(FractureConstraint {
                piece_a: pa,
                piece_b: pb,
                contact_area: area,
                normal,
                anchor: mul3(weighted_c, 1.0 / area),
            });
        }
    }

    Ok(FractureResult {
        geo: merged,
        piece_count: piece_geos.len(),
        constraints,
    })
}

/// Clip polygon against half-space `dot(n, x) <= plane_d`.
/// Returns `(kept_polygon, cut_segments_oriented_for_cap)` where each cut segment is oriented
/// `(enter -> exit)` so stitching yields a cap polygon wound CCW around `+n`.
fn clip_polygon_halfspace(
    verts: &[[f64; 3]],
    normal: [f64; 3],
    plane_d: f64,
) -> (Vec<[f64; 3]>, Vec<CutSegment>) {
    const EPS: f64 = 1e-9;
    let n = verts.len();
    if n < 3 {
        return (Vec::new(), Vec::new());
    }
    let dists: Vec<f64> = verts.iter().map(|&v| dot3(normal, v) - plane_d).collect();
    let mut out = Vec::with_capacity(n + 1);
    let mut exits = Vec::new();
    let mut enters = Vec::new();

    for i in 0..n {
        let j = (i + 1) % n;
        let a = verts[i];
        let b = verts[j];
        let da = dists[i];
        let db = dists[j];
        let a_in = da <= EPS;
        let b_in = db <= EPS;

        if a_in && b_in {
            out.push(b);
        } else if a_in && !b_in {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            let p = add3(mul3(a, 1.0 - t), mul3(b, t));
            out.push(p);
            exits.push(p);
        } else if !a_in && b_in {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            let p = add3(mul3(a, 1.0 - t), mul3(b, t));
            out.push(p);
            out.push(b);
            enters.push(p);
        }
    }

    let mut clean: Vec<[f64; 3]> = Vec::with_capacity(out.len());
    for p in out {
        if clean.last().is_none_or(|&prev| len3(sub3(prev, p)) > 1e-8) {
            clean.push(p);
        }
    }
    if clean.len() > 1 && len3(sub3(clean[0], clean[clean.len() - 1])) <= 1e-8 {
        clean.pop();
    }

    let mut segs = Vec::new();
    let pair_count = exits.len().min(enters.len());
    for k in 0..pair_count {
        if len3(sub3(enters[k], exits[k])) > 1e-8 {
            segs.push((enters[k], exits[k]));
        }
    }
    (clean, segs)
}

/// Stitch directed coplanar boundary segments into closed polygon loops.
fn stitch_cut_loops(segments: &[([f64; 3], [f64; 3])], tol: f64) -> Vec<Vec<[f64; 3]>> {
    if segments.len() < 3 {
        return Vec::new();
    }
    let tol_sq = tol * tol;
    let mut used = vec![false; segments.len()];
    let mut loops = Vec::new();

    for start_idx in 0..segments.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let mut ring = vec![segments[start_idx].0, segments[start_idx].1];

        loop {
            let tail = *ring.last().unwrap_or(&segments[start_idx].1);
            let head = ring[0];
            if ring.len() >= 3 && dot3(sub3(tail, head), sub3(tail, head)) <= tol_sq {
                ring.pop();
                loops.push(ring);
                break;
            }
            let mut best: Option<(usize, f64)> = None;
            for (k, &(a, _)) in segments.iter().enumerate() {
                if used[k] {
                    continue;
                }
                let d2 = dot3(sub3(tail, a), sub3(tail, a));
                if d2 <= tol_sq && best.is_none_or(|(_, bd)| d2 < bd) {
                    best = Some((k, d2));
                }
            }
            let Some((next_k, _)) = best else {
                break;
            };
            used[next_k] = true;
            ring.push(segments[next_k].1);
        }
    }
    loops
}

fn polygon_area_and_centroid(verts: &[[f64; 3]]) -> (f64, [f64; 3]) {
    if verts.len() < 3 {
        return (0.0, [0.0; 3]);
    }
    let p0 = verts[0];
    let mut total_area = 0.0;
    let mut weighted = [0.0; 3];
    for i in 1..(verts.len() - 1) {
        let a = verts[i];
        let b = verts[i + 1];
        let area = 0.5 * len3(cross3(sub3(a, p0), sub3(b, p0)));
        let c = mul3(add3(add3(p0, a), b), 1.0 / 3.0);
        total_area += area;
        weighted = add3(weighted, mul3(c, area));
    }
    if total_area > 1e-15 {
        (total_area, mul3(weighted, 1.0 / total_area))
    } else {
        (0.0, p0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sop::seed_box;

    #[test]
    fn spatial_pruned_parallel_voronoi_conserves_volume_and_handles_large_site_counts() {
        let cube = seed_box([2.0, 2.0, 2.0], [1, 1, 1]).expect("box");
        let mut sites = Vec::with_capacity(125);
        // 5x5x5 jittered deterministic grid inside [-1, 1]^3
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        for iz in 0..5 {
            for iy in 0..5 {
                for ix in 0..5 {
                    sites.push([
                        -0.8 + 0.4 * ix as f64 + 0.08 * next(),
                        -0.8 + 0.4 * iy as f64 + 0.08 * next(),
                        -0.8 + 0.4 * iz as f64 + 0.08 * next(),
                    ]);
                }
            }
        }
        let res = voronoi_fracture(&cube, &sites, "inside").expect("125-site voronoi");
        assert_eq!(res.piece_count, 125);
        assert!(
            res.constraints.len() >= 250,
            "3D 5x5x5 Voronoi must extract dense shared interface graph, got {}",
            res.constraints.len()
        );
        // Verify total signed volume of all shards equals original 2^3 = 8.0 cube volume!
        let split = res.geo.split_by_prim_int_attr("piece").expect("split");
        let mut total_vol = 0.0;
        for (_, shard) in split {
            let tris = shard.triangulate_point_indices();
            let mut v6 = 0.0;
            for [i0, i1, i2] in tris {
                let a = shard.positions[i0 as usize];
                let b = shard.positions[i1 as usize];
                let c = shard.positions[i2 as usize];
                v6 += dot3(a, cross3(b, c));
            }
            total_vol += (v6 / 6.0).abs();
        }
        assert!(
            (total_vol - 8.0).abs() < 1e-4,
            "Voronoi shards must conserve exact volume 8.0, got {total_vol}"
        );
    }
}
