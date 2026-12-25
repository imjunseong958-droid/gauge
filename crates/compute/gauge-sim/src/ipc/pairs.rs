//! Which primitives of a deforming mesh may touch each other, and how far they may move.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rayon::prelude::*;

use super::{ccd_edge_edge_ca, ccd_point_triangle_ca};

type Box3 = ([f64; 3], [f64; 3]);
/// `(vertex, triangle)` and `(edge, edge)` pairs, each list in ascending order.
type Near = (Vec<(usize, usize)>, Vec<(usize, usize)>);

/// Fewest pairs worth handing to another thread.
pub(super) const PER_THREAD: usize = 256;

/// The self-collision pairs of one mesh, searched for once and reused while they hold.
///
/// A search is made with every vertex free to roam a room around it (a Verlet list). While each
/// vertex, and the end of its step, stays in its room, the pairs found hold every pair that a new
/// search would find, and testing them again as that search does leaves the same pairs in the same
/// order. No tolerance is needed for that: the rooms are compared as stored, and rounding keeps
/// order, so a box that is padded after it shrank never sticks out of one padded before.
#[derive(Debug)]
pub(super) struct SelfPairs {
    pub(super) triangles: Vec<[u32; 3]>,
    pub(super) edges: Vec<[u32; 2]>,
    /// Pairs closer than this are near.
    reach: f64,
    found: Mutex<Option<Arc<Found>>>,
}

#[derive(Debug)]
struct Found {
    rooms: Vec<Box3>,
    vt: Vec<(u32, u32)>,
    ee: Vec<(u32, u32)>,
}

impl Clone for SelfPairs {
    fn clone(&self) -> Self {
        Self {
            triangles: self.triangles.clone(),
            edges: self.edges.clone(),
            reach: self.reach,
            found: Mutex::default(),
        }
    }
}

impl SelfPairs {
    pub(super) fn new(triangles: Vec<[u32; 3]>, reach: f64) -> Self {
        let mut edges: Vec<[u32; 2]> = triangles
            .iter()
            .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]])
            .filter(|[a, b]| a != b)
            .map(|[a, b]| [a.min(b), a.max(b)])
            .collect();
        edges.sort_unstable();
        edges.dedup();
        Self {
            triangles,
            edges,
            reach,
            found: Mutex::default(),
        }
    }

    /// The pairs whose bounds come within reach at `q`, or on the way along `dq`.
    pub(super) fn near(&self, q: &[f64], dq: Option<&[f64]>) -> Near {
        let verts = swept(q, dq);
        let found = self.found(&verts);
        let (tris, edges) = self.bounds(&verts);
        let vt = found.vt.par_iter().with_min_len(PER_THREAD * 16);
        let ee = found.ee.par_iter().with_min_len(PER_THREAD * 16);
        (
            vt.map(|&(v, t)| (v as usize, t as usize))
                .filter(|&(v, t)| meet(&verts[v], &tris[t]))
                .collect(),
            ee.map(|&(e, f)| (e as usize, f as usize))
                .filter(|&(e, f)| meet(&edges[e], &edges[f]))
                .collect(),
        )
    }

    /// The largest part of `dq`, at most `alpha`, that brings no pair to touch.
    pub(super) fn feasible_step(&self, q: &[f64], dq: &[f64], eta: f64, alpha: f64) -> f64 {
        let (vt, ee) = self.near(q, Some(dq));
        let vt = vt.par_iter().with_min_len(PER_THREAD);
        let alpha = vt
            .fold(
                || alpha,
                |cap, &(v, t)| {
                    let v = v as u32;
                    let [a, b, c] = self.triangles[t];
                    cap.min(ccd_point_triangle_ca(
                        at(q, v),
                        at(dq, v),
                        at(q, a),
                        at(dq, a),
                        at(q, b),
                        at(dq, b),
                        at(q, c),
                        at(dq, c),
                        eta,
                        cap,
                    ))
                },
            )
            .reduce(|| alpha, f64::min);
        let ee = ee.par_iter().with_min_len(PER_THREAD);
        ee.fold(
            || alpha,
            |cap, &(e, f)| {
                let ([a, b], [c, d]) = (self.edges[e], self.edges[f]);
                cap.min(ccd_edge_edge_ca(
                    at(q, a),
                    at(dq, a),
                    at(q, b),
                    at(dq, b),
                    at(q, c),
                    at(dq, c),
                    at(q, d),
                    at(dq, d),
                    eta,
                    cap,
                ))
            },
        )
        .reduce(|| alpha, f64::min)
    }

    /// The last search, if it holds for `verts`, or a new one around them.
    fn found(&self, verts: &[Box3]) -> Arc<Found> {
        // The lock is let go of at once: a search takes long, and stores what it finds under it.
        let last = self.stored().clone();
        let inside = |(room, at): (&Box3, &Box3)| {
            (0..3).all(|k| at.0[k] >= room.0[k] && at.1[k] <= room.1[k])
        };
        if let Some(last) = last
            && last.rooms.len() == verts.len()
            && last.rooms.iter().zip(verts).all(inside)
        {
            return last;
        }
        // Wider rooms are searched for less often but hold more pairs to test each time.
        let slack = 0.25 * self.reach;
        let rooms: Vec<Box3> = verts.iter().map(|b| bound([b], slack)).collect();
        let (tris, edges) = self.bounds(&rooms);
        let grid = Grid::new(&tris);
        let vt = grid.meeting(&rooms, |v, t| !self.triangles[t].contains(&(v as u32)));
        let grid = Grid::new(&edges);
        let ee = grid.meeting(&edges, |e, f| {
            let [a, b] = self.edges[e];
            f > e && !self.edges[f].contains(&a) && !self.edges[f].contains(&b)
        });
        let new = Arc::new(Found { rooms, vt, ee });
        *self.stored() = Some(Arc::clone(&new));
        new
    }

    fn stored(&self) -> MutexGuard<'_, Option<Arc<Found>>> {
        self.found.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Bounds of the triangles and of the edges, which meet where a pair may be within reach.
    fn bounds(&self, verts: &[Box3]) -> (Vec<Box3>, Vec<Box3>) {
        let tris = self.triangles.iter();
        let edges = self.edges.iter();
        (
            tris.map(|t| bound(t.map(|v| &verts[v as usize]), self.reach))
                .collect(),
            edges
                .map(|e| bound(e.map(|v| &verts[v as usize]), 0.5 * self.reach))
                .collect(),
        )
    }
}

#[inline]
fn at(x: &[f64], v: u32) -> [f64; 3] {
    let i = v as usize * 3;
    [x[i], x[i + 1], x[i + 2]]
}

/// Where each vertex is at `q`, or between there and the end of its step.
fn swept(q: &[f64], dq: Option<&[f64]>) -> Vec<Box3> {
    (0..q.len() as u32 / 3)
        .map(|v| {
            let from = at(q, v);
            let Some(dq) = dq else {
                return (from, from);
            };
            let by = at(dq, v);
            let to = [0, 1, 2].map(|k| from[k] + by[k]);
            (
                [0, 1, 2].map(|k| from[k].min(to[k])),
                [0, 1, 2].map(|k| from[k].max(to[k])),
            )
        })
        .collect()
}

#[inline]
fn bound<const N: usize>(parts: [&Box3; N], pad: f64) -> Box3 {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for part in parts {
        for k in 0..3 {
            lo[k] = lo[k].min(part.0[k]);
            hi[k] = hi[k].max(part.1[k]);
        }
    }
    (lo.map(|x| x - pad), hi.map(|x| x + pad))
}

#[inline]
fn meet(a: &Box3, b: &Box3) -> bool {
    (0..3).all(|k| a.1[k] >= b.0[k] && a.0[k] <= b.1[k])
}

/// Most cells that one box is looked up in. A wider one is tested against every other.
const MOST_CELLS: f64 = 64.0;

/// Boxes by the cells they lie in, which are about as wide as most boxes are.
struct Grid<'a> {
    boxes: &'a [Box3],
    per_unit: f64,
    /// `(cell, box)` in order of the cell.
    cells: Vec<(u64, u32)>,
    /// The boxes that lie in too many cells, as those of a vertex that moves far do.
    wide: Vec<u32>,
}

impl<'a> Grid<'a> {
    fn new(boxes: &'a [Box3]) -> Self {
        let width = |(lo, hi): &Box3| (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max);
        let mut widths: Vec<f64> = boxes.iter().map(width).collect();
        let middle = widths.len() / 2;
        let usual = match widths.get(middle) {
            Some(_) => *widths.select_nth_unstable_by(middle, f64::total_cmp).1,
            None => 1.0,
        };
        let mut grid = Self {
            boxes,
            per_unit: 1.0 / usual.max(f64::MIN_POSITIVE),
            cells: Vec::with_capacity(boxes.len() * 8),
            wide: Vec::new(),
        };
        for (i, b) in boxes.iter().enumerate() {
            let i = i as u32;
            match grid.cells_of(b) {
                Some((first, last)) => {
                    each_cell(first, last, |c| grid.cells.push((pack_cell_key(c), i)));
                }
                None => grid.wide.push(i),
            }
        }
        grid.cells.par_sort_unstable();
        grid
    }

    /// The first and the last cell that a box lies in, unless there are too many between them.
    fn cells_of(&self, b: &Box3) -> Option<([i32; 3], [i32; 3])> {
        let (first, last) = (cell(b.0, self.per_unit), cell(b.1, self.per_unit));
        let across = |k: usize| f64::from(last[k]) - f64::from(first[k]) + 1.0;
        (across(0) * across(1) * across(2) <= MOST_CELLS).then_some((first, last))
    }

    /// Every `(query, box)` that meet and are `wanted`, in ascending order.
    fn meeting(
        &self,
        queries: &[Box3],
        wanted: impl Fn(usize, usize) -> bool + Sync,
    ) -> Vec<(u32, u32)> {
        let of_query = |(i, query): (usize, &Box3)| {
            let met = |j: u32| meet(query, &self.boxes[j as usize]) && wanted(i, j as usize);
            let hit = |j: u32| (i as u32, j);
            let Some((first, last)) = self.cells_of(query) else {
                let all = 0..self.boxes.len() as u32;
                return all.filter(|&j| met(j)).map(hit).collect();
            };
            let wide = self.wide.iter().copied();
            let mut hits: Vec<(u32, u32)> = wide.filter(|&j| met(j)).map(hit).collect();
            each_cell(first, last, |c| {
                let key = pack_cell_key(c);
                let start = self.cells.partition_point(|e| e.0 < key);
                for &(_, j) in self.cells[start..].iter().take_while(|e| e.0 == key) {
                    let its_first = cell(self.boxes[j as usize].0, self.per_unit);
                    // The boxes may share several cells. The first of those counts the pair.
                    if met(j) && (0..3).all(|k| c[k] == first[k].max(its_first[k])) {
                        hits.push(hit(j));
                    }
                }
            });
            hits.sort_unstable();
            hits
        };
        let queries = queries.par_iter().enumerate().with_min_len(PER_THREAD);
        queries.map(of_query).flatten_iter().collect()
    }
}

#[inline]
fn cell(p: [f64; 3], per_unit: f64) -> [i32; 3] {
    p.map(|x| (x * per_unit).floor() as i32)
}

#[inline]
fn each_cell(first: [i32; 3], last: [i32; 3], mut f: impl FnMut([i32; 3])) {
    for z in first[2]..=last[2] {
        for y in first[1]..=last[1] {
            for x in first[0]..=last[0] {
                f([x, y, z]);
            }
        }
    }
}

/// A cell's three coordinates in 21 bits each. Cells that far apart may share a key, so what a key
/// finds is still tested.
#[inline]
fn pack_cell_key(c: [i32; 3]) -> u64 {
    const MASK: u64 = (1 << 21) - 1;
    let [x, y, z] = c.map(|x| (i64::from(x) + (1 << 20)) as u64 & MASK);
    x | (y << 21) | (z << 42)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `near` must find: every pair of the mesh, tested one by one.
    fn one_by_one(pairs: &SelfPairs, q: &[f64], dq: Option<&[f64]>) -> Near {
        let verts = swept(q, dq);
        let (tris, edges) = pairs.bounds(&verts);
        let mut near = Near::default();
        for (v, vert) in verts.iter().enumerate() {
            for (t, tri) in tris.iter().enumerate() {
                if meet(vert, tri) && !pairs.triangles[t].contains(&(v as u32)) {
                    near.0.push((v, t));
                }
            }
        }
        for e in 0..edges.len() {
            for f in e + 1..edges.len() {
                let apart = pairs.edges[e].iter().all(|v| !pairs.edges[f].contains(v));
                if meet(&edges[e], &edges[f]) && apart {
                    near.1.push((e, f));
                }
            }
        }
        near
    }

    #[test]
    fn reused_pairs_are_those_of_a_new_search() {
        const SIDE: u32 = 9;
        const REACH: f64 = 0.06;
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
        };
        // Two sheets, one just above the other.
        let (mut q, mut triangles) = (Vec::new(), Vec::new());
        for sheet in 0..2 {
            for i in 0..SIDE * SIDE {
                let (x, z) = (f64::from(i % SIDE), f64::from(i / SIDE));
                q.extend([0.1 * x, 0.05 * f64::from(sheet) + 0.01 * random(), 0.1 * z]);
                if i % SIDE + 1 < SIDE && i / SIDE + 1 < SIDE {
                    let a = sheet * SIDE * SIDE + i;
                    triangles.extend([[a, a + 1, a + SIDE], [a + 1, a + SIDE + 1, a + SIDE]]);
                }
            }
        }
        let pairs = SelfPairs::new(triangles, REACH);
        let (mut searches, mut last) = (0, None::<Arc<Found>>);
        for round in 0..60 {
            // Mostly small moves, and at times one that leaves every room.
            let size = if round % 20 == 19 { 0.2 } else { 0.04 } * REACH;
            let dq: Vec<f64> = q.iter().map(|_| size * random()).collect();
            assert_eq!(pairs.near(&q, None), one_by_one(&pairs, &q, None));
            let swept = pairs.near(&q, Some(&dq));
            assert!(!swept.0.is_empty() && !swept.1.is_empty());
            assert_eq!(swept, one_by_one(&pairs, &q, Some(&dq)));
            q.iter_mut().zip(&dq).for_each(|(x, d)| *x += d);

            let now = pairs.stored().clone();
            let same = matches!((&last, &now), (Some(a), Some(b)) if Arc::ptr_eq(a, b));
            searches += usize::from(!same);
            last = now;
        }
        assert!(
            (3..30).contains(&searches),
            "{searches} searches in 60 rounds"
        );

        // A loose vertex that shoots through both sheets, from far off to farther off.
        q.extend([0.4, 1e3, 0.4]);
        let mut dq = vec![0.0; q.len()];
        *dq.iter_mut().nth_back(1).unwrap() = -1e6;
        let swept = pairs.near(&q, Some(&dq));
        assert!(swept.0.iter().any(|&(v, _)| v == q.len() / 3 - 1));
        assert_eq!(swept, one_by_one(&pairs, &q, Some(&dq)));
        // A mesh of nothing but loose vertices has no pairs.
        let loose = SelfPairs::new(Vec::new(), REACH);
        assert_eq!(loose.near(&q, Some(&dq)), Near::default());
    }

    #[test]
    fn the_step_is_the_shortest_that_any_pair_allows() {
        // A sheet of three triangles falls on one corner of another that stands in its way.
        let q = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.2, 0.10, 0.2],
            [0.6, 0.30, 0.2],
            [0.2, 0.25, 0.6],
        ]
        .concat();
        let dq: Vec<f64> = (0..18)
            .map(|i| if i >= 9 && i % 3 == 1 { -1.0 } else { 0.0 })
            .collect();
        let pairs = SelfPairs::new(vec![[0, 1, 2], [3, 4, 5]], 0.02);
        let (vt, ee) = pairs.near(&q, Some(&dq));
        let alone = |cap| {
            let vt = vt.iter().map(|&(v, t)| {
                let ([a, b, c], v) = (pairs.triangles[t], v as u32);
                let x = |v| (at(&q, v), at(&dq, v));
                let ((p, dp), (a, da), (b, db), (c, dc)) = (x(v), x(a), x(b), x(c));
                ccd_point_triangle_ca(p, dp, a, da, b, db, c, dc, 0.9, cap)
            });
            let ee = ee.iter().map(|&(e, f)| {
                let ([a, b], [c, d]) = (pairs.edges[e], pairs.edges[f]);
                let x = |v| (at(&q, v), at(&dq, v));
                let ((a, da), (b, db), (c, dc), (d, dd)) = (x(a), x(b), x(c), x(d));
                ccd_edge_edge_ca(a, da, b, db, c, dc, d, dd, 0.9, cap)
            });
            vt.chain(ee).fold(cap, f64::min)
        };
        let step = pairs.feasible_step(&q, &dq, 0.9, 1.0);
        assert_eq!(step, alone(1.0));
        assert!((0.08..0.10).contains(&step), "{step}");
        // A cap below that is returned as it is.
        assert_eq!(pairs.feasible_step(&q, &dq, 0.9, 0.05), 0.05);
    }
}
