//! Sparse 6×6 Block Structural Equilibrium Solver for intact Voronoi-fractured rigid clusters.
//!
//! Solves the linearized 6-DOF Cosserat/Timoshenko structural equilibrium $K u = f_{\text{ext}}$
//! over every grounded connected component of intact [`GlueBond`] constraints using matrix-free
//! Block-Jacobi Preconditioned Conjugate Gradient (exact $6\times 6$ Cholesky diagonal blocks).
//!
//! Eliminates Gauss-Seidel XPBD self-weight sag on tall pre-fractured structures while still
//! detecting genuine tensile, bending, shear (with Mohr–Coulomb compression strengthening), and
//! torsional structural overload (e.g. unsupported overhangs) and emitting deterministic breaks.

use crate::accel::{
    rigid_body_nullspace_6dof, AxiomMask, DimensionlessOperatorSpec, OwnedBnnDeflatedOperator,
    PhysicsAccelerator, SimSolveResult, SpdOperator,
};
use gauge_geom::bvh::try_unit3;
use gauge_geom::dec::CsrMatrix;

use super::{
    add3, cross3, dot3, len3, mul3, sub3, BreakEvent, FracturePiece, FracturePlane, GlueBond,
};

/// Optional callback constructing an SPD preconditioner over a grounded cluster's
/// whitened `6*m`-DOF [`DimensionlessOperatorSpec`] and 6-DOF rigid-body near-nullspace.
pub type FracturePrecondBuilder<'a> =
    &'a dyn Fn(&DimensionlessOperatorSpec, &[Vec<f64>]) -> Option<Box<dyn SpdOperator>>;

/// Diagnostics returned by [`super::FractureWorld::solve_static_equilibrium`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StructuralEquilibriumReport {
    /// Number of grounded connected components analyzed.
    pub grounded_clusters: usize,
    /// Number of pieces verified structurally stable and locked at 0.000 mm self-weight sag.
    pub locked_pieces: usize,
    /// Number of overloaded bonds broken due to static tensile/bending/shear/torsion failure.
    pub bonds_broken: usize,
    /// Maximum utilization ratio $\max_b (\sigma_{\text{eff}}(b) / \sigma_{\max}(b))$ over surviving bonds.
    pub max_stress_ratio: f64,
    /// Total PCG iterations spent across all grounded clusters.
    pub pcg_iterations: usize,
    /// Number of grounded components whose solve did not finish. Their stresses are unknown, so
    /// none of their pieces is locked and none of their bonds is judged.
    pub unresolved_clusters: usize,
}

/// Iterations a cluster of `m` pieces may take.
///
/// A bar `m` pieces long needs about `0.04 m^2`: its condition number grows as the fourth power
/// of its length. The second bound is on time, near two seconds for one cluster.
fn max_pcg_iterations(m: usize) -> usize {
    (400 + m * m / 4).min(40_000_000 / m.max(1))
}

/// Orthonormal frame `(e1 = unit_dir, e2, e3)` aligned with bond axis.
fn bond_frame(dir: [f64; 3]) -> [[f64; 3]; 3] {
    let e1 = try_unit3(dir).unwrap_or([0.0, 1.0, 0.0]);
    let ref_v = if e1[0].abs() < 0.8 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let e2 = try_unit3(cross3(e1, ref_v)).unwrap_or([1.0, 0.0, 0.0]);
    let e3 = cross3(e1, e2);
    [e1, e2, e3]
}

#[derive(Clone, Copy)]
struct BeamElem {
    bond_idx: usize,
    /// Local indices inside the cluster `0..m`.
    la: usize,
    lb: usize,
    r_a: [f64; 3],
    r_b: [f64; 3],
    frame: [[f64; 3]; 3],
    /// Local 6-DOF stiffness diagonal `[k_axial, k_shear1, k_shear2, k_torsion, k_bend1, k_bend2]`.
    k_loc: [f64; 6],
    area: f64,
    r_eff: f64,
    max_stress: f64,
}

#[inline]
fn beam_strain(elem: &BeamElem, ua: [f64; 6], ub: [f64; 6]) -> [f64; 6] {
    let pa = add3(
        [ua[0], ua[1], ua[2]],
        cross3([ua[3], ua[4], ua[5]], elem.r_a),
    );
    let pb = add3(
        [ub[0], ub[1], ub[2]],
        cross3([ub[3], ub[4], ub[5]], elem.r_b),
    );
    let (dp, dtheta) = (
        sub3(pb, pa),
        sub3([ub[3], ub[4], ub[5]], [ua[3], ua[4], ua[5]]),
    );
    let [e1, e2, e3] = elem.frame;
    [
        dot3(dp, e1),
        dot3(dp, e2),
        dot3(dp, e3),
        dot3(dtheta, e1),
        dot3(dtheta, e2),
        dot3(dtheta, e3),
    ]
}

#[inline]
fn beam_scatter_forces(elem: &BeamElem, s_loc: [f64; 6], fa: &mut [f64; 6], fb: &mut [f64; 6]) {
    let [e1, e2, e3] = elem.frame;
    let lin = |a, b, c| add3(add3(mul3(e1, a), mul3(e2, b)), mul3(e3, c));
    let (f_w, m_w) = (
        lin(s_loc[0], s_loc[1], s_loc[2]),
        lin(s_loc[3], s_loc[4], s_loc[5]),
    );
    let (tau_a, tau_b) = (
        add3(m_w, cross3(elem.r_a, f_w)),
        add3(m_w, cross3(elem.r_b, f_w)),
    );
    for k in 0..3 {
        fa[k] -= f_w[k];
        fa[k + 3] -= tau_a[k];
        fb[k] += f_w[k];
        fb[k + 3] += tau_b[k];
    }
}

/// Add $B_{\text{node}}^\top K_{\text{loc}} B_{\text{node}}$ into a $6\times 6$ nodal diagonal block.
fn accumulate_beam_diag(elem: &BeamElem, r: [f64; 3], diag: &mut [[f64; 6]; 6]) {
    let [e1, e2, e3] = elem.frame;
    // Translational stiffness: sum_a k_a (e_a e_a^T)
    // Coupling with rotation via r_x: for basis vector e_a, row is [e_a^T, (r x e_a)^T].
    for (a, &e_a) in [e1, e2, e3].iter().enumerate() {
        let k_f = elem.k_loc[a];
        let rxe = cross3(r, e_a);
        let row = [e_a[0], e_a[1], e_a[2], rxe[0], rxe[1], rxe[2]];
        for i in 0..6 {
            for j in 0..6 {
                diag[i][j] += k_f * row[i] * row[j];
            }
        }
        // Pure rotational stiffness: k_rot * (e_a e_a^T) on bottom-right 3x3.
        let k_m = elem.k_loc[a + 3];
        for i in 0..3 {
            for j in 0..3 {
                diag[i + 3][j + 3] += k_m * e_a[i] * e_a[j];
            }
        }
    }
}

fn cholesky_6x6(mut a: [[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let reg = 1e-8 * (0..6).map(|i| a[i][i].abs()).sum::<f64>().max(1.0);
    let mut l = [[0.0f64; 6]; 6];
    for i in 0..6 {
        a[i][i] += reg;
        for j in 0..=i {
            let sum = a[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            l[i][j] = if i == j {
                sum.max(reg).sqrt()
            } else {
                sum / l[j][j]
            };
        }
    }
    l
}

#[inline]
fn cholesky_solve_6x6(l: &[[f64; 6]; 6], b: [f64; 6]) -> [f64; 6] {
    let (mut y, mut x) = ([0.0f64; 6], [0.0f64; 6]);
    for i in 0..6 {
        y[i] = (b[i] - (0..i).map(|k| l[i][k] * y[k]).sum::<f64>()) / l[i][i];
    }
    for i in (0..6).rev() {
        x[i] = (y[i] - ((i + 1)..6).map(|k| l[k][i] * x[k]).sum::<f64>()) / l[i][i];
    }
    x
}

/// Collect world-space levers `r_c` of vertices on `piece` touching any static support plane
/// within `support_tol`.
fn piece_ground_support_levers(
    piece: &FracturePiece,
    planes: &[FracturePlane],
    support_tol: f64,
) -> Vec<([f64; 3], [f64; 3])> {
    let mut supports = Vec::new();
    for plane in planes {
        if dot3(sub3(piece.pose.trans, plane.point), plane.normal)
            > piece.bounding_radius + support_tol
        {
            continue;
        }
        for &lv in &piece.local_vertices {
            let r = piece.pose.rot.rotate_vec(lv);
            if dot3(sub3(add3(piece.pose.trans, r), plane.point), plane.normal) <= support_tol {
                supports.push((r, plane.normal));
            }
        }
    }
    supports
}

/// Partition pieces into connected components over currently intact bonds.
pub(super) fn connected_components(n_pieces: usize, bonds: &[GlueBond]) -> Vec<Vec<usize>> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_pieces];
    for b in bonds {
        if b.intact && b.body_a < n_pieces && b.body_b < n_pieces && b.body_a != b.body_b {
            adj[b.body_a].push(b.body_b);
            adj[b.body_b].push(b.body_a);
        }
    }
    let (mut visited, mut comps, mut stack) = (vec![false; n_pieces], Vec::new(), Vec::new());
    for start in 0..n_pieces {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        let mut comp = Vec::new();
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        comps.push(comp);
    }
    comps
}

struct BlockJacobi6x6 {
    chol: Vec<[[f64; 6]; 6]>,
    pinned: Vec<bool>,
}

impl SpdOperator for BlockJacobi6x6 {
    fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
        for (li, (ch, &pin)) in self.chol.iter().zip(&self.pinned).enumerate() {
            let b = li * 6;
            if pin {
                z_out[b..b + 6].fill(0.0);
            } else {
                z_out[b..b + 6]
                    .copy_from_slice(&cholesky_solve_6x6(ch, std::array::from_fn(|k| r[b + k])));
            }
        }
        Ok(())
    }
}

fn build_cluster_operator_spec(
    comp: &[usize],
    pieces: &[FracturePiece],
    elems: &[BeamElem],
    pinned: &[bool],
    diag: &[[[f64; 6]; 6]],
) -> Option<(DimensionlessOperatorSpec, Vec<Vec<f64>>)> {
    let (m, d) = (comp.len(), 6 * comp.len());
    if m == 0 {
        return None;
    }
    let (mut free_mask, mut node_pos, mut positions) = (
        Vec::with_capacity(d),
        Vec::with_capacity(d),
        Vec::with_capacity(m),
    );
    let mut triplets = Vec::with_capacity(m * 36 + elems.len() * 72);
    for li in 0..m {
        let p = pieces[comp[li]].pose.trans;
        positions.push(p);
        let p32 = [p[0] as f32, p[1] as f32, p[2] as f32];
        let free = !pinned[li];
        for r in 0..6 {
            free_mask.push(free);
            node_pos.push(p32);
            if !free {
                triplets.push((6 * li + r, 6 * li + r, 1.0));
            } else {
                for c in 0..6 {
                    let v = 0.5 * (diag[li][r][c] + diag[li][c][r]);
                    if r == c {
                        triplets.push((6 * li + r, 6 * li + r, v.max(1e-6)));
                    } else if v.abs() > 1e-15 {
                        triplets.push((6 * li + r, 6 * li + c, v));
                    }
                }
            }
        }
    }
    for elem in elems {
        if pinned[elem.la] || pinned[elem.lb] {
            continue;
        }
        let mut blk = [[0.0f64; 6]; 6];
        for (a, &e_a) in elem.frame.iter().enumerate() {
            let (rxa, rxb) = (cross3(elem.r_a, e_a), cross3(elem.r_b, e_a));
            let ra = [e_a[0], e_a[1], e_a[2], rxa[0], rxa[1], rxa[2]];
            let rb = [e_a[0], e_a[1], e_a[2], rxb[0], rxb[1], rxb[2]];
            for i in 0..6 {
                for j in 0..6 {
                    blk[i][j] -= elem.k_loc[a] * ra[i] * rb[j];
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    blk[i + 3][j + 3] -= elem.k_loc[a + 3] * e_a[i] * e_a[j];
                }
            }
        }
        for (i, row) in blk.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                if v.abs() > 1e-15 {
                    triplets.extend([
                        (6 * elem.la + i, 6 * elem.lb + j, v),
                        (6 * elem.lb + j, 6 * elem.la + i, v),
                    ]);
                }
            }
        }
    }
    let k_mat = CsrMatrix::from_triplets(d, d, &triplets).ok()?;
    let spec =
        DimensionlessOperatorSpec::from_csr(&k_mat, node_pos, free_mask, 0, AxiomMask::ELASTICITY)
            .ok()?;
    Some((spec, rigid_body_nullspace_6dof(&positions, pinned)))
}

/// Solve sparse 6×6 block static structural equilibrium over all grounded static clusters,
/// optionally accelerating the cluster PCG solve with `precond_builder` or GEODE 0006 `accel`
/// (automatically falling back to exact 6×6 Block-Jacobi whenever absent or non-descent).
pub(super) fn solve_static_equilibrium_with_preconditioner(
    world: &mut super::FractureWorld,
    precond_builder: Option<FracturePrecondBuilder<'_>>,
    accel: Option<&dyn PhysicsAccelerator>,
) -> StructuralEquilibriumReport {
    let (time, config, pieces, planes) = (world.time, &world.config, &world.pieces, &world.planes);
    let (bonds, break_events, static_cluster_locked, deflation_cache) = (
        &mut world.bonds,
        &mut world.break_events,
        &mut world.static_cluster_locked,
        &mut world.deflation_cache,
    );

    let n = pieces.len();
    static_cluster_locked.fill(false);
    let mut report = StructuralEquilibriumReport::default();
    if n == 0 || !config.enable_static_equilibrium {
        return report;
    }

    let dt =
        (config.step_flicks as f64 / gauge_spacetime::time::FLICKS_PER_SECOND as f64).max(1e-6);
    let e_mod = config.youngs_modulus.max(1e5);
    let nu = config.poissons_ratio.clamp(0.0, 0.48);
    let g_mod = e_mod / (2.0 * (1.0 + nu));
    let mu_c = config.coulomb_cohesion_mu.max(0.0);
    let vel_tol = config.sleep_linear_tol.max(1e-3);
    let ang_tol = config.sleep_angular_tol.max(1e-3);
    let support_tol = 0.025;

    // Iterate fracture cascades (if an overhang snaps, re-evaluate the remaining cluster).
    for _cascade in 0..8 {
        let comps = connected_components(n, bonds);
        let mut any_broken_this_pass = false;
        static_cluster_locked.fill(false);
        report.grounded_clusters = 0;
        report.max_stress_ratio = 0.0;
        report.unresolved_clusters = 0;

        for comp in comps {
            // Only analyze clusters where all pieces are currently quasi-static (no active motion).
            let all_quiet = comp.iter().all(|&pi| {
                let p = &pieces[pi];
                p.inv_mass <= 0.0 || (len3(p.vel) <= vel_tol && len3(p.omega) <= ang_tol)
            });
            if !all_quiet {
                continue;
            }

            // Collect support points (pinned pieces or vertices resting on static planes).
            let m = comp.len();
            let mut global_to_local = vec![usize::MAX; n];
            for (li, &gi) in comp.iter().enumerate() {
                global_to_local[gi] = li;
            }
            let mut has_ground = false;
            let mut pinned = vec![false; m];
            let mut ground_supports: Vec<Vec<([f64; 3], [f64; 3])>> = Vec::with_capacity(m);
            for (li, &gi) in comp.iter().enumerate() {
                let p = &pieces[gi];
                if p.inv_mass <= 0.0 {
                    pinned[li] = true;
                    has_ground = true;
                    ground_supports.push(Vec::new());
                } else {
                    let sup = piece_ground_support_levers(p, planes, support_tol);
                    if !sup.is_empty() {
                        has_ground = true;
                    }
                    ground_supports.push(sup);
                }
            }
            if !has_ground {
                continue;
            }
            report.grounded_clusters += 1;

            // Single grounded shard (no intact bonds): if pinned or resting stably on plane, lock it.
            let mut elems = Vec::new();
            for (bi, b) in bonds.iter().enumerate() {
                if !b.intact {
                    continue;
                }
                let la = global_to_local[b.body_a];
                let lb = global_to_local[b.body_b];
                if la == usize::MAX || lb == usize::MAX {
                    continue;
                }
                let pa = &pieces[b.body_a];
                let pb = &pieces[b.body_b];
                let r_a = pa.pose.rot.rotate_vec(b.local_anchor_a);
                let r_b = pb.pose.rot.rotate_vec(b.local_anchor_b);
                let axis_vec = sub3(pb.pose.trans, pa.pose.trans);
                let l_eff = len3(axis_vec).max(0.02);
                let area = b.contact_area.max(1e-4);
                let r_eff = (area / std::f64::consts::PI).sqrt().max(1e-3);
                let i_bend = 0.25 * area * r_eff * r_eff;
                let j_tors = 0.5 * area * r_eff * r_eff;
                let k_loc = [
                    e_mod * area / l_eff,
                    g_mod * area / l_eff,
                    g_mod * area / l_eff,
                    g_mod * j_tors / l_eff,
                    e_mod * i_bend / l_eff,
                    e_mod * i_bend / l_eff,
                ];
                let max_stress = if b.break_impulse > 0.0 {
                    b.break_impulse / (dt * area)
                } else {
                    0.0
                };
                elems.push(BeamElem {
                    bond_idx: bi,
                    la,
                    lb,
                    r_a,
                    r_b,
                    frame: bond_frame(axis_vec),
                    k_loc,
                    area,
                    r_eff,
                    max_stress,
                });
            }

            if elems.is_empty() {
                if pinned[0] || ground_supports[0].len() >= 3 {
                    static_cluster_locked[comp[0]] = true;
                }
                continue;
            }

            // Assemble nodal 6x6 diagonal blocks + ground foundation springs + gravity RHS.
            let mut diag = vec![[[0.0f64; 6]; 6]; m];
            let mut rhs = vec![[0.0f64; 6]; m];
            let k_gnd = e_mod * 0.25;

            for elem in &elems {
                accumulate_beam_diag(elem, elem.r_a, &mut diag[elem.la]);
                accumulate_beam_diag(elem, elem.r_b, &mut diag[elem.lb]);
            }
            for li in 0..m {
                if pinned[li] {
                    diag[li] = [[0.0; 6]; 6];
                    for (k, row) in diag[li].iter_mut().enumerate() {
                        row[k] = 1.0;
                    }
                    continue;
                }
                let p = &pieces[comp[li]];
                rhs[li] = [
                    p.mass * config.gravity[0],
                    p.mass * config.gravity[1],
                    p.mass * config.gravity[2],
                    0.0,
                    0.0,
                    0.0,
                ];
                // Elastic foundation springs at ground contact points (normal + frictional shear).
                let k_sup = k_gnd / (ground_supports[li].len().max(1) as f64);
                for &(r_c, n_c) in &ground_supports[li] {
                    let frame = bond_frame(n_c);
                    let ks = [k_sup, 0.5 * k_sup, 0.5 * k_sup];
                    for (ax, &e_a) in frame.iter().enumerate() {
                        let rxe = cross3(r_c, e_a);
                        let row = [e_a[0], e_a[1], e_a[2], rxe[0], rxe[1], rxe[2]];
                        for i in 0..6 {
                            for j in 0..6 {
                                let v = ks[ax] * row[i] * row[j];
                                diag[li][i][j] += v;
                            }
                        }
                    }
                }
            }

            let chol: Vec<[[f64; 6]; 6]> = diag.iter().map(|&d| cholesky_6x6(d)).collect();
            let custom_op: Option<Box<dyn SpdOperator>> =
                if precond_builder.is_some() || accel.is_some_and(PhysicsAccelerator::is_active) {
                    build_cluster_operator_spec(&comp, pieces, &elems, &pinned, &diag).and_then(
                        |(spec, v_null)| {
                            if let Some(builder) = precond_builder {
                                return builder(&spec, &v_null);
                            }
                            let basis = deflation_cache
                                .get_or_build(&spec, accel?, &v_null)?
                                .clone();
                            let local: Box<dyn SpdOperator> = Box::new(BlockJacobi6x6 {
                                chol: chol.clone(),
                                pinned: pinned.clone(),
                            });
                            Some(Box::new(OwnedBnnDeflatedOperator::new(
                                spec,
                                basis,
                                Some(local),
                                true,
                            )) as Box<dyn SpdOperator>)
                        },
                    )
                } else {
                    None
                };

            // Matrix-free matvec y = K * x.
            let matvec = |x: &[[f64; 6]], y: &mut [[f64; 6]]| {
                y.fill([0.0; 6]);
                for elem in &elems {
                    let strain = beam_strain(elem, x[elem.la], x[elem.lb]);
                    let s_loc = std::array::from_fn(|k| elem.k_loc[k] * strain[k]);
                    let (mut fa, mut fb) = ([0.0; 6], [0.0; 6]);
                    beam_scatter_forces(elem, s_loc, &mut fa, &mut fb);
                    for k in 0..6 {
                        y[elem.la][k] += fa[k];
                        y[elem.lb][k] += fb[k];
                    }
                }
                for li in 0..m {
                    if pinned[li] {
                        y[li] = x[li];
                        continue;
                    }
                    let k_sup = k_gnd / (ground_supports[li].len().max(1) as f64);
                    let (dx, dt_v) = (
                        [x[li][0], x[li][1], x[li][2]],
                        [x[li][3], x[li][4], x[li][5]],
                    );
                    for &(r_c, n_c) in &ground_supports[li] {
                        let disp = add3(dx, cross3(dt_v, r_c));
                        let dn = dot3(disp, n_c);
                        let f_sup = add3(
                            mul3(n_c, k_sup * dn),
                            mul3(sub3(disp, mul3(n_c, dn)), 0.5 * k_sup),
                        );
                        let tau_sup = cross3(r_c, f_sup);
                        for k in 0..3 {
                            y[li][k] += f_sup[k];
                            y[li][k + 3] += tau_sup[k];
                        }
                    }
                }
            };

            // Preconditioned Conjugate Gradient solve K u = rhs (custom SPD op or 6x6 Block-Jacobi).
            let (mut u, mut r) = (vec![[0.0f64; 6]; m], vec![[0.0f64; 6]; m]);
            let rhs_norm2: f64 = rhs.iter().flat_map(|v| v.iter()).map(|&v| v * v).sum();
            let (mut z, mut p_dir, mut ap) =
                (vec![[0.0; 6]; m], vec![[0.0; 6]; m], vec![[0.0; 6]; m]);
            let flat_len = if custom_op.is_some() { 6 * m } else { 0 };
            let (mut r_flat, mut z_flat) = (vec![0.0; flat_len], vec![0.0; flat_len]);
            let mut apply_precond = |helped: bool, r_in: &[[f64; 6]], z_out: &mut [[f64; 6]]| {
                if let Some(op) = custom_op.as_deref().filter(|_| helped) {
                    for li in 0..m {
                        let src = if pinned[li] { [0.0; 6] } else { r_in[li] };
                        r_flat[li * 6..li * 6 + 6].copy_from_slice(&src);
                    }
                    if op.apply_spd(&r_flat, &mut z_flat).is_ok()
                        && z_flat.iter().all(|v| v.is_finite())
                    {
                        let mut rz_p = 0.0;
                        for li in 0..m {
                            z_out[li] = if pinned[li] {
                                [0.0; 6]
                            } else {
                                std::array::from_fn(|k| z_flat[li * 6 + k])
                            };
                            rz_p += (0..6).map(|k| r_in[li][k] * z_out[li][k]).sum::<f64>();
                        }
                        if rz_p.is_finite() && rz_p > 0.0 {
                            return rz_p;
                        }
                    }
                }
                let mut rz_j = 0.0;
                for li in 0..m {
                    z_out[li] = if pinned[li] {
                        [0.0; 6]
                    } else {
                        cholesky_solve_6x6(&chol[li], r_in[li])
                    };
                    rz_j += (0..6).map(|k| r_in[li][k] * z_out[li][k]).sum::<f64>();
                }
                rz_j
            };

            let mut solved = rhs_norm2 <= 1e-24;
            // What a model does not finish is solved again without it.
            for helped in [true, false] {
                if solved || (helped && custom_op.is_none()) {
                    continue;
                }
                u.fill([0.0; 6]);
                r.copy_from_slice(&rhs);
                let mut rz = apply_precond(helped, &r, &mut z);
                p_dir.copy_from_slice(&z);
                let tol2 = 1e-10 * rhs_norm2;

                for _ in 0..max_pcg_iterations(m) {
                    report.pcg_iterations += 1;
                    matvec(&p_dir, &mut ap);
                    let pap: f64 = p_dir
                        .iter()
                        .zip(ap.iter())
                        .map(|(a, b)| (0..6).map(|k| a[k] * b[k]).sum::<f64>())
                        .sum();
                    if !(pap.is_finite() && pap > 1e-30) {
                        break;
                    }
                    let alpha = rz / pap;
                    let mut r_norm2 = 0.0;
                    for li in 0..m {
                        if pinned[li] {
                            continue;
                        }
                        for k in 0..6 {
                            u[li][k] += alpha * p_dir[li][k];
                            r[li][k] -= alpha * ap[li][k];
                            r_norm2 += r[li][k] * r[li][k];
                        }
                    }
                    if r_norm2 <= tol2 {
                        if helped {
                            let all_fin = u.iter().all(|v| v.iter().all(|c| c.is_finite()));
                            if all_fin {
                                matvec(&u, &mut ap);
                                let mut true_norm2 = 0.0;
                                for li in 0..m {
                                    if pinned[li] {
                                        continue;
                                    }
                                    for k in 0..6 {
                                        let d = rhs[li][k] - ap[li][k];
                                        true_norm2 += d * d;
                                    }
                                }
                                if true_norm2.is_finite() && true_norm2 <= 4.0 * tol2 {
                                    solved = true;
                                }
                            }
                        } else {
                            solved = true;
                        }
                        break;
                    }
                    let rz_new = apply_precond(helped, &r, &mut z);
                    if !(rz_new.is_finite() && rz.abs() > 1e-30) {
                        break;
                    }
                    let beta = rz_new / rz;
                    for li in 0..m {
                        for k in 0..6 {
                            p_dir[li][k] = z[li][k] + beta * p_dir[li][k];
                        }
                    }
                    rz = rz_new;
                }
            }

            if !solved {
                report.unresolved_clusters += 1;
                continue;
            }

            // Evaluate Mohr-Coulomb / Drucker-Prager combined bond stress ratios.
            let mut cluster_failed = Vec::new();
            let mut cluster_max_ratio = 0.0f64;
            for elem in &elems {
                let strain = beam_strain(elem, u[elem.la], u[elem.lb]);
                let f_n = elem.k_loc[0] * strain[0];
                let f_s1 = elem.k_loc[1] * strain[1];
                let f_s2 = elem.k_loc[2] * strain[2];
                let m_t = elem.k_loc[3] * strain[3];
                let m_b1 = elem.k_loc[4] * strain[4];
                let m_b2 = elem.k_loc[5] * strain[5];

                // Tension is positive f_n; compression (-f_n > 0) strengthens shear resistance!
                let tensile = f_n.max(0.0) / elem.area;
                let compression = (-f_n).max(0.0);
                let shear_force = (f_s1 * f_s1 + f_s2 * f_s2).sqrt();
                let shear = (shear_force - mu_c * compression).max(0.0) / elem.area;
                let bend_moment = (m_b1 * m_b1 + m_b2 * m_b2).sqrt();
                let bending = 4.0 * bend_moment / (elem.area * elem.r_eff);
                let torsion = 2.0 * m_t.abs() / (elem.area * elem.r_eff);

                let sigma_eff = tensile + shear + bending + torsion;
                let ratio = if elem.max_stress > 1e-12 {
                    sigma_eff / elem.max_stress
                } else {
                    f64::INFINITY
                };
                if ratio > 1.0 {
                    cluster_failed.push((elem.bond_idx, sigma_eff * elem.area * dt, ratio));
                } else {
                    cluster_max_ratio = cluster_max_ratio.max(ratio);
                }
            }

            if !cluster_failed.is_empty() {
                any_broken_this_pass = true;
                for (bi, eq_impulse, _) in cluster_failed {
                    let b = &mut bonds[bi];
                    if b.intact {
                        b.intact = false;
                        report.bonds_broken += 1;
                        let pa = &pieces[b.body_a];
                        let anchor = add3(pa.pose.trans, pa.pose.rot.rotate_vec(b.local_anchor_a));
                        break_events.push(BreakEvent {
                            time,
                            piece_a: b.piece_a,
                            piece_b: b.piece_b,
                            anchor,
                            impulse: eq_impulse,
                        });
                    }
                }
            } else {
                report.max_stress_ratio = report.max_stress_ratio.max(cluster_max_ratio);
                for &gi in &comp {
                    static_cluster_locked[gi] = true;
                }
            }
        }

        if !any_broken_this_pass {
            break;
        }
    }

    report.locked_pieces = static_cluster_locked.iter().filter(|&&v| v).count();
    report
}

/// Runtime secondary Voronoi shattering helper backing [`super::FractureWorld::impact_fracture_piece`].
pub(super) fn shatter_piece_voronoi(
    world: &mut super::FractureWorld,
    body_idx: usize,
    shard_geo_local: &gauge_geom::geo::GeoTable,
    impact_world: [f64; 3],
    sub_sites: usize,
    sub_bond_scale: f64,
) -> Option<usize> {
    use gauge_geom::lie::Se3;
    use gauge_geom::sop::voronoi_fracture;
    use std::collections::HashMap;

    world.sync_internal_buffers();
    if body_idx >= world.pieces.len() || sub_sites < 2 || shard_geo_local.positions.is_empty() {
        return None;
    }
    let parent = world.pieces[body_idx].clone();
    let impact_local = parent
        .pose
        .rot
        .conjugate()
        .rotate_vec(sub3(impact_world, parent.pose.trans));
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for &p in &shard_geo_local.positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let span = sub3(hi, lo);
    let impact_clamped = [0, 1, 2].map(|k| impact_local[k].clamp(lo[k], hi[k]));
    let sites: Vec<[f64; 3]> = (0..sub_sites)
        .map(|i| {
            let t = (i as f64 + 0.5) / sub_sites as f64;
            let (rad, th, z) = (
                0.12 + 0.36 * t.sqrt(),
                2.399_963_229_728_653_5 * i as f64,
                1.0 - 2.0 * t,
            );
            let xy = (1.0 - z * z).max(0.0).sqrt();
            let dir = [xy * th.cos(), z, xy * th.sin()];
            [0, 1, 2].map(|k| {
                (impact_clamped[k] + dir[k] * rad * span[k].max(1e-3))
                    .clamp(lo[k] + 1e-4, hi[k] - 1e-4)
            })
        })
        .collect();

    let frac = voronoi_fracture(shard_geo_local, &sites, "inside").ok()?;
    let split = frac.geo.split_by_prim_int_attr("piece").ok()?;
    if split.len() < 2 {
        return None;
    }

    for b in &mut world.bonds {
        if b.intact && (b.body_a == body_idx || b.body_b == body_idx) {
            b.intact = false;
        }
    }

    let mut local_id_to_body = HashMap::with_capacity(split.len());
    let mut created_indices = Vec::with_capacity(split.len());
    let mut first = true;

    for (sub_local_id, sub_geo) in split {
        let props = super::polyhedral_mass_properties(&sub_geo, world.config.density);
        let local_vertices: Vec<[f64; 3]> = sub_geo
            .positions
            .iter()
            .map(|&p| sub3(p, props.center_of_mass))
            .collect();
        let world_offset = parent.pose.rot.rotate_vec(props.center_of_mass);
        let world_com = add3(parent.pose.trans, world_offset);
        let sub_vel = add3(parent.vel, cross3(parent.omega, world_offset));
        let piece_id = if first {
            parent.piece_id
        } else {
            let id = world.next_piece_id;
            world.next_piece_id += 1;
            id
        };
        let is_dyn = parent.inv_mass > 0.0;
        let new_piece = FracturePiece {
            piece_id,
            pose: Se3::new(parent.pose.rot, world_com),
            vel: sub_vel,
            omega: parent.omega,
            mass: props.mass,
            inv_mass: if is_dyn { 1.0 / props.mass } else { 0.0 },
            inv_inertia_local: if is_dyn {
                props.inertia_diag.map(|x| 1.0 / x)
            } else {
                [0.0; 3]
            },
            bounding_radius: props.bounding_radius,
            local_vertices,
        };

        let target_idx = if first {
            first = false;
            world.pieces[body_idx] = new_piece;
            world.sleeping[body_idx] = false;
            world.sleep_counters[body_idx] = 0;
            world.static_cluster_locked[body_idx] = false;
            body_idx
        } else {
            world.pieces.push(new_piece);
            world.sleeping.push(false);
            world.sleep_counters.push(0);
            world.static_cluster_locked.push(false);
            world.pieces.len() - 1
        };
        local_id_to_body.insert(sub_local_id, target_idx);
        created_indices.push(target_idx);
    }

    if sub_bond_scale > 0.0 {
        for c in &frac.constraints {
            let (Some(&ba), Some(&bb)) = (
                local_id_to_body.get(&c.piece_a),
                local_id_to_body.get(&c.piece_b),
            ) else {
                continue;
            };
            let aw = add3(parent.pose.trans, parent.pose.rot.rotate_vec(c.anchor));
            let (pa, pb) = (&world.pieces[ba], &world.pieces[bb]);
            let loc = |p: &FracturePiece| p.pose.rot.conjugate().rotate_vec(sub3(aw, p.pose.trans));
            let brk = (world.config.glue_strength * sub_bond_scale * c.contact_area).max(0.0);
            world.bonds.push(GlueBond {
                body_a: ba,
                body_b: bb,
                piece_a: pa.piece_id,
                piece_b: pb.piece_id,
                local_anchor_a: loc(pa),
                local_anchor_b: loc(pb),
                rest_rel_rot: (pa.pose.rot.conjugate() * pb.pose.rot).normalized(),
                contact_area: c.contact_area,
                break_impulse: brk,
                intact: true,
            });
        }
    }

    world.equilibrium_dirty = true;
    Some(created_indices.len())
}
