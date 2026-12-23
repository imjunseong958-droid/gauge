//! Simplicial metric Hodge star builders ([`HodgeStar::from_triangle_mesh`] and
//! [`HodgeStar::from_tet_mesh`]) for unstructured 2D surface triangle meshes and 3D tetrahedral
//! volumes built on Layer-0 [`CellComplex`].
//!
//! - **Triangle meshes (`from_triangle_mesh`)**: Meyer mixed Voronoi dual-area `star0`,
//!   exact half-cotangent `star1` ($\frac{1}{2}\sum_{T \ni e} \cot\theta_{\text{opp}}$) with
//!   positive barycentric fallback on non-Delaunay edges, and `star2 = 1 / A_T`.
//! - **Tetrahedral meshes (`from_tet_mesh`)**: barycentric dual-volume `star0 = \sum V_T / 4`,
//!   exact 3D tetrahedral dihedral-cotangent `star1` ($\frac{1}{6}\sum_{T \ni e} \ell_{e'} \cot\theta_{e'}$,
//!   algebraically identical to P1-FEM stiffness $-\int_T \nabla\phi_i \cdot \nabla\phi_j\,dV$) with
//!   positive barycentric dual-area fallback for SPD safety, `star2 = dual_edge_len / face_area`,
//!   and `star3 = 1 / V_T`.

use std::collections::BTreeMap;

use super::{CellComplex, DecError, HodgeStar};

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

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn avg3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    [
        (a[0] + b[0] + c[0]) / 3.0,
        (a[1] + b[1] + c[1]) / 3.0,
        (a[2] + b[2] + c[2]) / 3.0,
    ]
}

#[inline]
fn avg4(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> [f64; 3] {
    [
        0.25 * (a[0] + b[0] + c[0] + d[0]),
        0.25 * (a[1] + b[1] + c[1] + d[1]),
        0.25 * (a[2] + b[2] + c[2] + d[2]),
    ]
}

#[inline]
fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

#[inline]
fn sort3(mut f: [u32; 3]) -> [u32; 3] {
    if f[0] > f[1] {
        f.swap(0, 1);
    }
    if f[1] > f[2] {
        f.swap(1, 2);
    }
    if f[0] > f[1] {
        f.swap(0, 1);
    }
    f
}

fn build_edge_lookup(complex: &CellComplex) -> BTreeMap<(u32, u32), usize> {
    let mut map = BTreeMap::new();
    for (eid, &[u, v]) in complex.edge_nodes.iter().enumerate() {
        map.insert(edge_key(u, v), eid);
    }
    map
}

fn build_face_lookup(complex: &CellComplex) -> Result<BTreeMap<[u32; 3], usize>, DecError> {
    let mut map = BTreeMap::new();
    for f in 0..complex.n2 {
        let mut verts = [u32::MAX; 3];
        let mut count = 0usize;
        for idx in complex.d1.row_ptr[f]..complex.d1.row_ptr[f + 1] {
            let [u, v] = complex.edge_nodes[complex.d1.col_idx[idx]];
            for cand in [u, v] {
                if !verts[..count].contains(&cand) {
                    if count == 3 {
                        return Err(DecError::InvalidSolverInput {
                            reason: "non-triangular 2-cell in simplicial HodgeStar builder",
                        });
                    }
                    verts[count] = cand;
                    count += 1;
                }
            }
        }
        if count == 3 {
            map.insert(sort3(verts), f);
        }
    }
    Ok(map)
}

fn validate_positions(positions: &[[f64; 3]], expected_n0: usize) -> Result<(), DecError> {
    if positions.len() != expected_n0 {
        return Err(DecError::DimensionMismatch {
            what: "HodgeStar vertex positions",
            expected: expected_n0,
            actual: positions.len(),
        });
    }
    for (i, p) in positions.iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            return Err(DecError::NonFiniteVertex { index: i });
        }
    }
    Ok(())
}

impl HodgeStar {
    /// Build metric DEC Hodge stars for a 3D surface triangle mesh built via
    /// [`CellComplex::from_triangle_mesh`]:
    /// - `star0`: Meyer mixed Voronoi dual vertex areas
    /// - `star1`: exact half-cotangent edge weights with positive barycentric safety fallback
    /// - `star2`: inverse triangle areas `1 / A_T`
    pub fn from_triangle_mesh(
        complex: &CellComplex,
        positions: &[[f64; 3]],
        triangles: &[[u32; 3]],
    ) -> Result<Self, DecError> {
        validate_positions(positions, complex.n0)?;
        if triangles.len() != complex.n2 {
            return Err(DecError::DimensionMismatch {
                what: "HodgeStar triangle count",
                expected: complex.n2,
                actual: triangles.len(),
            });
        }
        let edge_map = build_edge_lookup(complex);
        let mut star0 = vec![0.0; complex.n0];
        let mut cot_star1 = vec![0.0; complex.n1];
        let mut bary_star1 = vec![0.0; complex.n1];
        let mut star2 = vec![0.0; complex.n2];

        for (ti, &[vi, vj, vk]) in triangles.iter().enumerate() {
            for v in [vi, vj, vk] {
                if (v as usize) >= complex.n0 {
                    return Err(DecError::TriangleIndexOutOfBounds {
                        triangle: ti,
                        vertex: v,
                        vertex_count: complex.n0,
                    });
                }
            }
            let (pi, pj, pk) = (
                positions[vi as usize],
                positions[vj as usize],
                positions[vk as usize],
            );
            let e_ij = sub3(pj, pi);
            let e_ik = sub3(pk, pi);
            let e_jk = sub3(pk, pj);
            let e_ji = sub3(pi, pj);
            let e_ki = sub3(pi, pk);
            let e_kj = sub3(pj, pk);

            let l2_ij = dot3(e_ij, e_ij);
            let l2_jk = dot3(e_jk, e_jk);
            let l2_ki = dot3(e_ki, e_ki);

            let dbl_area = norm3(cross3(e_ij, e_ik));
            let area = 0.5 * dbl_area;
            star2[ti] = 1.0 / area.max(1e-18);

            if dbl_area <= 1e-18 {
                continue;
            }

            let dot_i = dot3(e_ij, e_ik);
            let dot_j = dot3(e_jk, e_ji);
            let dot_k = dot3(e_ki, e_kj);

            let half_cot_i = 0.5 * dot_i / dbl_area;
            let half_cot_j = 0.5 * dot_j / dbl_area;
            let half_cot_k = 0.5 * dot_k / dbl_area;

            // Meyer mixed Voronoi vertex areas (sum == area identically).
            if dot_i < 0.0 {
                star0[vi as usize] += 0.5 * area;
                star0[vj as usize] += 0.25 * area;
                star0[vk as usize] += 0.25 * area;
            } else if dot_j < 0.0 {
                star0[vj as usize] += 0.5 * area;
                star0[vi as usize] += 0.25 * area;
                star0[vk as usize] += 0.25 * area;
            } else if dot_k < 0.0 {
                star0[vk as usize] += 0.5 * area;
                star0[vi as usize] += 0.25 * area;
                star0[vj as usize] += 0.25 * area;
            } else {
                // 1/8 * (l_a^2 cot(b) + l_b^2 cot(a)) = 1/4 * (l_a^2 half_cot(b) + l_b^2 half_cot(a))
                star0[vi as usize] += 0.25 * (l2_ij * half_cot_k + l2_ki * half_cot_j);
                star0[vj as usize] += 0.25 * (l2_jk * half_cot_i + l2_ij * half_cot_k);
                star0[vk as usize] += 0.25 * (l2_ki * half_cot_j + l2_jk * half_cot_i);
            }

            let tri_edges = [
                (edge_key(vj, vk), half_cot_i, l2_jk),
                (edge_key(vk, vi), half_cot_j, l2_ki),
                (edge_key(vi, vj), half_cot_k, l2_ij),
            ];
            for (ek, hc, l2) in tri_edges {
                let Some(&eid) = edge_map.get(&ek) else {
                    return Err(DecError::InvalidSolverInput {
                        reason: "triangle edge missing from CellComplex",
                    });
                };
                cot_star1[eid] += hc;
                // Barycentric dual edge length / primal edge length = (2 A_T / (3 l)) / l = 2 A_T / (3 l^2)
                bary_star1[eid] += (2.0 * area) / (3.0 * l2.max(1e-24));
            }
        }

        for s in &mut star0 {
            if *s <= 1e-18 {
                *s = 1e-18;
            }
        }
        let mut star1 = Vec::with_capacity(complex.n1);
        for eid in 0..complex.n1 {
            let bary = bary_star1[eid].max(1e-12);
            let w = if cot_star1[eid] >= -1e-12 * bary {
                cot_star1[eid].max(1e-15)
            } else {
                bary
            };
            star1.push(w);
        }

        Ok(Self {
            star0,
            star1,
            star2,
            star3: vec![1.0; complex.n3],
        })
    }

    /// Build metric DEC Hodge stars for an unstructured 3D tetrahedral mesh built via
    /// [`CellComplex::from_tet_mesh`]:
    /// - `star0`: barycentric dual volumes `sum_{T ni v} V_T / 4`
    /// - `star1`: 3D tetrahedral dihedral-cotangent weights `(1/6) sum l_opp * cot(theta_opp)`
    ///   with positive barycentric dual-area fallback for SPD safety
    /// - `star2`: barycentric dual edge length divided by face area `dual_len / A_f`
    /// - `star3`: inverse tetrahedral volumes `1 / V_T`
    pub fn from_tet_mesh(
        complex: &CellComplex,
        positions: &[[f64; 3]],
        tets: &[[u32; 4]],
    ) -> Result<Self, DecError> {
        validate_positions(positions, complex.n0)?;
        if tets.len() != complex.n3 {
            return Err(DecError::DimensionMismatch {
                what: "HodgeStar tetrahedron count",
                expected: complex.n3,
                actual: tets.len(),
            });
        }
        let edge_map = build_edge_lookup(complex);
        let face_map = build_face_lookup(complex)?;

        let mut star0 = vec![0.0; complex.n0];
        let mut cot_star1 = vec![0.0; complex.n1];
        let mut bary_star1 = vec![0.0; complex.n1];
        let mut face_dual_len = vec![0.0; complex.n2];
        let mut face_area = vec![0.0; complex.n2];
        let mut star3 = vec![0.0; complex.n3];

        // Six (edge, opposite_edge) index pairs inside a tetrahedron [0, 1, 2, 3].
        const EDGE_PAIRS: [((usize, usize), (usize, usize)); 6] = [
            ((0, 1), (2, 3)),
            ((0, 2), (1, 3)),
            ((0, 3), (1, 2)),
            ((1, 2), (0, 3)),
            ((1, 3), (0, 2)),
            ((2, 3), (0, 1)),
        ];

        for (ti, &tet) in tets.iter().enumerate() {
            for v in tet {
                if (v as usize) >= complex.n0 {
                    return Err(DecError::TriangleIndexOutOfBounds {
                        triangle: ti,
                        vertex: v,
                        vertex_count: complex.n0,
                    });
                }
            }
            let p = [
                positions[tet[0] as usize],
                positions[tet[1] as usize],
                positions[tet[2] as usize],
                positions[tet[3] as usize],
            ];
            let d1 = sub3(p[1], p[0]);
            let d2 = sub3(p[2], p[0]);
            let d3 = sub3(p[3], p[0]);
            let signed_6v = dot3(d1, cross3(d2, d3));
            let vol = signed_6v.abs() / 6.0;
            star3[ti] = 1.0 / vol.max(1e-18);

            if vol <= 1e-18 {
                continue;
            }

            let quarter_vol = 0.25 * vol;
            for v in tet {
                star0[v as usize] += quarter_vol;
            }

            let c_tet = avg4(p[0], p[1], p[2], p[3]);

            // Outward area-weighted normals `n_opp[a]` for the face opposite local vertex `a`,
            // oriented so `dot(n_opp[a], p[a] - p_on_face) < 0`.
            // Formula: grad(phi_a) = -n_opp[a] / (3 * V_T), so
            //   -int_T grad(phi_a) . grad(phi_b) dV = -(n_opp[a] . n_opp[b]) / (9 * V_T)
            //                                        = (1/6) * l_opp * cot(theta_opp).
            let opp_faces: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
            let mut n_opp = [[0.0; 3]; 4];
            let mut c_face = [[0.0; 3]; 4];

            for (a, &[b, c, d]) in opp_faces.iter().enumerate() {
                let mut n = cross3(sub3(p[c], p[b]), sub3(p[d], p[b]));
                // Orient outward (away from opposite vertex `a`).
                if dot3(n, sub3(p[a], p[b])) > 0.0 {
                    n = [-n[0], -n[1], -n[2]];
                }
                // `cross` magnitude is `2 * A_f`, so `0.5 * n` is the area-weighted outward normal.
                let area_vec = [0.5 * n[0], 0.5 * n[1], 0.5 * n[2]];
                let af = norm3(area_vec);
                n_opp[a] = area_vec;
                c_face[a] = avg3(p[b], p[c], p[d]);

                let fkey = sort3([tet[b], tet[c], tet[d]]);
                let Some(&fid) = face_map.get(&fkey) else {
                    return Err(DecError::InvalidSolverInput {
                        reason: "tetrahedron face missing from CellComplex",
                    });
                };
                face_area[fid] = af;
                face_dual_len[fid] += norm3(sub3(c_tet, c_face[a]));
            }

            let inv_9v = 1.0 / (9.0 * vol);
            for ((i, j), (k, l)) in EDGE_PAIRS {
                let ek = edge_key(tet[i], tet[j]);
                let Some(&eid) = edge_map.get(&ek) else {
                    return Err(DecError::InvalidSolverInput {
                        reason: "tetrahedron edge missing from CellComplex",
                    });
                };
                // Exact 3D dihedral-cotangent weight: -(n_i . n_j) / (9 V_T) == (1/6) l_kl cot(theta_kl).
                cot_star1[eid] += -dot3(n_opp[i], n_opp[j]) * inv_9v;

                // Barycentric dual 2-cell area inside tet T for edge (i, j) (two triangles sharing
                // edge midpoint `m_ij` and tet centroid `c_tet`, meeting face centroids opposite k & l).
                let m_ij = [
                    0.5 * (p[i][0] + p[j][0]),
                    0.5 * (p[i][1] + p[j][1]),
                    0.5 * (p[i][2] + p[j][2]),
                ];
                let to_ct = sub3(c_tet, m_ij);
                let area_k = 0.5 * norm3(cross3(sub3(c_face[k], m_ij), to_ct));
                let area_l = 0.5 * norm3(cross3(sub3(c_face[l], m_ij), to_ct));
                let edge_len = norm3(sub3(p[j], p[i])).max(1e-18);
                bary_star1[eid] += (area_k + area_l) / edge_len;
            }
        }

        for s in &mut star0 {
            if *s <= 1e-18 {
                *s = 1e-18;
            }
        }
        let mut star1 = Vec::with_capacity(complex.n1);
        for eid in 0..complex.n1 {
            let bary = bary_star1[eid].max(1e-12);
            let w = if cot_star1[eid] >= -1e-12 * bary {
                cot_star1[eid].max(1e-15)
            } else {
                bary
            };
            star1.push(w);
        }
        let mut star2 = Vec::with_capacity(complex.n2);
        for fid in 0..complex.n2 {
            star2.push((face_dual_len[fid] / face_area[fid].max(1e-18)).max(1e-12));
        }

        Ok(Self {
            star0,
            star1,
            star2,
            star3,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graded_box_tet_mesh(xs: &[f64], ys: &[f64], zs: &[f64]) -> (Vec<[f64; 3]>, Vec<[u32; 4]>) {
        let (nx, ny, nz) = (xs.len(), ys.len(), zs.len());
        let mut pos = Vec::with_capacity(nx * ny * nz);
        for &z in zs {
            for &y in ys {
                for &x in xs {
                    pos.push([x, y, z]);
                }
            }
        }
        let idx = |i: usize, j: usize, k: usize| -> u32 { ((k * ny + j) * nx + i) as u32 };
        // Kuhn 6-tet subdivision of each hexahedral cell (strictly Delaunay on orthogonal grids).
        let mut tets = Vec::with_capacity(6 * (nx - 1) * (ny - 1) * (nz - 1));
        for k in 0..(nz - 1) {
            for j in 0..(ny - 1) {
                for i in 0..(nx - 1) {
                    let v000 = idx(i, j, k);
                    let v100 = idx(i + 1, j, k);
                    let v010 = idx(i, j + 1, k);
                    let v110 = idx(i + 1, j + 1, k);
                    let v001 = idx(i, j, k + 1);
                    let v101 = idx(i + 1, j, k + 1);
                    let v011 = idx(i, j + 1, k + 1);
                    let v111 = idx(i + 1, j + 1, k + 1);
                    tets.push([v000, v100, v110, v111]);
                    tets.push([v000, v100, v101, v111]);
                    tets.push([v000, v010, v110, v111]);
                    tets.push([v000, v010, v011, v111]);
                    tets.push([v000, v001, v101, v111]);
                    tets.push([v000, v001, v011, v111]);
                }
            }
        }
        (pos, tets)
    }

    #[test]
    fn triangle_mesh_hodge_star_reproduces_constant_and_linear_harmonics_and_area() {
        // Non-uniform planar 4x4 grid triangulated with diagonals.
        let xs = [0.0, 0.3, 0.9, 1.5];
        let ys = [0.0, 0.4, 0.85, 1.2];
        let (nx, ny) = (xs.len(), ys.len());
        let mut pos = Vec::new();
        for &y in &ys {
            for &x in &xs {
                pos.push([x, y, 0.0]);
            }
        }
        let mut tris = Vec::new();
        for j in 0..(ny - 1) {
            for i in 0..(nx - 1) {
                let a = (j * nx + i) as u32;
                let b = (j * nx + i + 1) as u32;
                let c = ((j + 1) * nx + i + 1) as u32;
                let d = ((j + 1) * nx + i) as u32;
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
        let complex = CellComplex::from_triangle_mesh(&pos, &tris).expect("tri complex");
        let (e10, _) = complex.verify_de_rham_exactness().expect("de rham");
        assert_eq!(e10, 0.0);

        let hs = HodgeStar::from_triangle_mesh(&complex, &pos, &tris).expect("tri hodge");
        // Total mixed Voronoi area must equal rectangle area 1.5 * 1.2 = 1.8.
        let total_area: f64 = hs.star0.iter().sum();
        assert!(
            (total_area - 1.8).abs() < 1e-12,
            "total Voronoi area={total_area}"
        );
        assert!(hs.star1.iter().all(|&w| w > 0.0 && w.is_finite()));
        assert!(hs.star2.iter().all(|&w| w > 0.0 && w.is_finite()));

        // Assemble SPD stiffness L_0 = d0^T star1 d0.
        let l0 = complex.assemble_laplacian_0(&hs.star1, None).expect("L0");
        // Constant field in ker(L_0)
        let ones = vec![1.0; complex.n0];
        let mut out = vec![0.0; complex.n0];
        l0.apply(&ones, &mut out).unwrap();
        assert!(out.iter().all(|v| v.abs() < 1e-13));

        // Linear field f(x, y) = 2.3 x - 1.7 y + 0.5 must be exactly harmonic at interior vertices!
        let f_lin: Vec<f64> = pos.iter().map(|p| 2.3 * p[0] - 1.7 * p[1] + 0.5).collect();
        l0.apply(&f_lin, &mut out).unwrap();
        for j in 1..(ny - 1) {
            for i in 1..(nx - 1) {
                let v = j * nx + i;
                assert!(
                    out[v].abs() < 1e-12,
                    "interior vertex ({i},{j}) linear harmonic residual={}",
                    out[v]
                );
            }
        }
        // Dirichlet energy f^T L_0 f must equal int |grad f|^2 dA = (2.3^2 + 1.7^2) * 1.8.
        let energy: f64 = f_lin.iter().zip(&out).map(|(a, b)| a * b).sum();
        let exact_energy = (2.3 * 2.3 + 1.7 * 1.7) * 1.8;
        assert!(
            (energy - exact_energy).abs() < 1e-11,
            "Dirichlet energy={energy} vs exact={exact_energy}"
        );
    }

    #[test]
    fn tet_mesh_hodge_star_reproduces_3d_linear_harmonics_volume_and_spd_stiffness() {
        // Non-uniform graded 3D Delaunay tetrahedral mesh (anisotropic cell spacings).
        let xs = [0.0, 0.25, 0.7, 1.2];
        let ys = [0.0, 0.2, 0.55, 0.9];
        let zs = [0.0, 0.3, 0.9, 1.5];
        let (pos, tets) = graded_box_tet_mesh(&xs, &ys, &zs);

        let complex = CellComplex::from_tet_mesh(&pos, &tets).expect("tet complex");
        let (e10, e21) = complex.verify_de_rham_exactness().expect("de rham");
        assert_eq!(e10, 0.0);
        assert_eq!(e21, 0.0);

        let hs = HodgeStar::from_tet_mesh(&complex, &pos, &tets).expect("tet hodge");
        // Total barycentric dual volume == 1.2 * 0.9 * 1.5 = 1.62.
        let total_vol: f64 = hs.star0.iter().sum();
        let expected_vol = 1.2 * 0.9 * 1.5;
        assert!(
            (total_vol - expected_vol).abs() < 1e-12,
            "total tet volume={total_vol} vs {expected_vol}"
        );
        let sum_inv_s3: f64 = hs.star3.iter().map(|&s| 1.0 / s).sum();
        assert!((sum_inv_s3 - expected_vol).abs() < 1e-12);
        assert!(hs.star1.iter().all(|&w| w > 0.0 && w.is_finite()));
        assert!(hs.star2.iter().all(|&w| w > 0.0 && w.is_finite()));

        let l0 = complex.assemble_laplacian_0(&hs.star1, None).expect("L0");
        // Constant field in ker(L_0)
        let ones = vec![1.0; complex.n0];
        let mut out = vec![0.0; complex.n0];
        l0.apply(&ones, &mut out).unwrap();
        assert!(out.iter().all(|v| v.abs() < 1e-12));

        // 3D linear harmonic field f(x,y,z) = 1.5 x - 0.8 y + 2.1 z - 0.3
        let f_lin: Vec<f64> = pos
            .iter()
            .map(|p| 1.5 * p[0] - 0.8 * p[1] + 2.1 * p[2] - 0.3)
            .collect();
        l0.apply(&f_lin, &mut out).unwrap();
        for k in 1..3 {
            for j in 1..3 {
                for i in 1..3 {
                    let v = (k * 4 + j) * 4 + i;
                    assert!(
                        out[v].abs() < 1e-11,
                        "3D interior node ({i},{j},{k}) linear harmonic residual={}",
                        out[v]
                    );
                }
            }
        }
        // Dirichlet energy f^T L_0 f == |grad f|^2 * V
        let energy: f64 = f_lin.iter().zip(&out).map(|(a, b)| a * b).sum();
        let exact_energy = (1.5 * 1.5 + 0.8 * 0.8 + 2.1 * 2.1) * expected_vol;
        assert!(
            (energy - exact_energy).abs() < 1e-10,
            "3D Dirichlet energy={energy} vs exact={exact_energy}"
        );

        // Unstructured perturbed tet mesh: exact de Rham, volume conservation, constant kernel, SPD K.
        let mut pos_pert = pos.clone();
        for k in 1..3 {
            for j in 1..3 {
                for i in 1..3 {
                    let v = (k * 4 + j) * 4 + i;
                    pos_pert[v][0] += 0.03 * ((i + j) as f64 - 2.5);
                    pos_pert[v][1] -= 0.025 * ((j + k) as f64 - 2.5);
                    pos_pert[v][2] += 0.04 * ((k as f64) - 1.5);
                }
            }
        }
        let c_pert = CellComplex::from_tet_mesh(&pos_pert, &tets).expect("perturbed tet complex");
        assert_eq!(c_pert.verify_de_rham_exactness().unwrap(), (0.0, 0.0));
        let hs_pert = HodgeStar::from_tet_mesh(&c_pert, &pos_pert, &tets).expect("perturbed hodge");
        assert!((hs_pert.star0.iter().sum::<f64>() - expected_vol).abs() < 1e-12);
        assert!(hs_pert.star1.iter().all(|&w| w > 0.0 && w.is_finite()));
        let k_spd = c_pert
            .assemble_laplacian_0(&hs_pert.star1, Some(&hs_pert.star0))
            .expect("K_spd");
        let probe: Vec<f64> = (0..c_pert.n0)
            .map(|i| ((i * 7 + 3) % 13) as f64 - 6.0)
            .collect();
        k_spd.apply(&probe, &mut out).unwrap();
        let quad: f64 = probe.iter().zip(&out).map(|(a, b)| a * b).sum();
        assert!(quad > 0.0, "K_spd quadratic form must be > 0, got {quad}");
    }

    #[test]
    fn obtuse_sliver_falls_back_to_positive_spd_barycentric_hodge_star() {
        // Deliberately obtuse triangle and obtuse tet sliver still yield strictly positive star1.
        let pos_tri = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.05, 0.0]];
        let tris = [[0, 1, 2]];
        let c_tri = CellComplex::from_triangle_mesh(&pos_tri, &tris).unwrap();
        let hs_tri = HodgeStar::from_triangle_mesh(&c_tri, &pos_tri, &tris).unwrap();
        assert!(hs_tri.star1.iter().all(|&w| w > 0.0 && w.is_finite()));

        let pos_tet = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.05, 0.0],
            [0.5, 0.02, 0.04],
        ];
        let tets = [[0, 1, 2, 3]];
        let c_tet = CellComplex::from_tet_mesh(&pos_tet, &tets).unwrap();
        let hs_tet = HodgeStar::from_tet_mesh(&c_tet, &pos_tet, &tets).unwrap();
        assert!(hs_tet.star1.iter().all(|&w| w > 0.0 && w.is_finite()));
        assert!(hs_tet.star2.iter().all(|&w| w > 0.0 && w.is_finite()));
    }
}
