//! 1D Cosserat Elastic Rod solver (Kugelstadt & Schömer 2016) for cables, wires, ropes, and
//! hair strands, completing Kerf's 0D (rigid) · 1D (rod) · 2D (cloth) · 3D (MPM/fluid) physical
//! primitive stack.
//!
//! Each rod is discretized on the discrete jet bundle $J^1([0,L], SE(3))$ as $N$ centerline
//! positions $p_i \in \mathbb{R}^3$ and $N - 1$ material orthonormal frames $q_e \in SO(3)$
//! (stored as unit [`Quat`]s). Solved via XPBD with:
//! - **Stretch & Shear constraint**: $C_{\mathrm{ss},e} = \frac{p_{i+1}-p_i}{\ell_e} - d_3(q_e)$
//!   coupling centerline strain directly to frame orientation.
//! - **Bend & Twist (Darboux) constraint**: $\Omega_e = \frac{1}{\bar{\ell}_e}\log_{SO(3)}(q_e^{-1} q_{e+1}) - \Omega_e^0$
//!   supporting arbitrary curved/coiled rest shapes and anisotropic bend vs. twist stiffness.
//! - **Kinematic pin & collider contact projection** (reusing [`Collider`]) with zero heap
//!   allocations per step.

use kerf_geom::geo::{AttrColumn, GeoError, GeoTable};
use kerf_geom::lie::Quat;

use crate::world::Collider;

/// Physical material and solver configuration for a [`CosseratRod`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CosseratRodConfig {
    pub gravity: [f64; 3],
    /// Cross-section radius in meters (used for mass, inertia, and collider contact).
    pub radius: f64,
    /// Linear mass density (kg/m).
    pub density: f64,
    /// Stretch/shear compliance ($0$ = nearly inextensible cable).
    pub stretch_compliance: f64,
    /// Bending compliance ($1 / (E I)$).
    pub bend_compliance: f64,
    /// Twisting compliance ($1 / (G J)$).
    pub twist_compliance: f64,
    /// Linear velocity damping per second.
    pub linear_damping: f64,
    /// Angular velocity damping per second.
    pub angular_damping: f64,
    /// Coulomb friction against colliders.
    pub friction: f64,
    /// XPBD Gauss-Seidel iterations per step.
    pub solver_iters: usize,
    /// Enable spatial-hashed segment-segment rod-rod self-collision projection (default `true`).
    pub enable_self_collision: bool,
}

impl Default for CosseratRodConfig {
    fn default() -> Self {
        Self {
            gravity: [0.0, -9.81, 0.0],
            radius: 0.015,
            density: 0.4,
            stretch_compliance: 1e-6,
            bend_compliance: 2e-3,
            twist_compliance: 4e-3,
            linear_damping: 0.3,
            angular_damping: 0.5,
            friction: 0.5,
            solver_iters: 12,
            enable_self_collision: true,
        }
    }
}

/// 1D Cosserat elastic rod state (centerline points + per-segment $SO(3)$ material frames).
#[derive(Clone, Debug)]
pub struct CosseratRod {
    pub config: CosseratRodConfig,
    pub positions: Vec<[f64; 3]>,
    pub velocities: Vec<[f64; 3]>,
    pub inv_masses: Vec<f64>,
    /// Material frames $q_e \in SO(3)$ for edges `0..N-1`; director $d_3 = R(q_e)[0, 0, 1]^\top$.
    pub orientations: Vec<Quat>,
    pub ang_velocities: Vec<[f64; 3]>,
    pub inv_inertias: Vec<f64>,
    pub rest_lengths: Vec<f64>,
    /// Rest Darboux curvature-twist vectors between adjacent frames `0..N-2`.
    pub rest_darboux: Vec<[f64; 3]>,
    /// Pre-allocated scratch buffers (zero heap allocations in [`Self::step`]).
    prev_positions: Vec<[f64; 3]>,
    prev_orientations: Vec<Quat>,
    external_forces: Vec<[f64; 3]>,
}

impl CosseratRod {
    /// Construct a Cosserat rod along an arbitrary 3D polyline `points` (`points.len() >= 2`),
    /// computing parallel-transported Bishop rest frames and exact rest Darboux vectors.
    pub fn from_points(points: Vec<[f64; 3]>, config: CosseratRodConfig) -> Self {
        let n = points.len().max(2);
        let pts = if points.len() >= 2 {
            points
        } else {
            vec![[0.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
        };
        let n_seg = n - 1;
        let mut rest_lengths = Vec::with_capacity(n_seg);
        let mut orientations = Vec::with_capacity(n_seg);
        let mut inv_masses = vec![0.0; n];
        let mut inv_inertias = Vec::with_capacity(n_seg);

        let mut prev_t = [0.0, 0.0, 1.0];
        let mut prev_q = Quat::IDENTITY;

        for e in 0..n_seg {
            let d = sub3(pts[e + 1], pts[e]);
            let len = len3(d).max(1e-5);
            rest_lengths.push(len);
            let t = mul3(d, 1.0 / len);
            let q = if e == 0 {
                quat_align_z(t)
            } else {
                let dq = quat_between_unit_vecs(prev_t, t);
                (dq * prev_q).normalized()
            };
            orientations.push(q);
            prev_t = t;
            prev_q = q;

            let seg_mass = (config.density * len).max(1e-5);
            inv_masses[e] += 0.5 * seg_mass;
            inv_masses[e + 1] += 0.5 * seg_mass;
            // Solid cylinder rotational inertia about centerline axis + bending:
            let r = config.radius.max(1e-4);
            let j_rot = (0.5 * seg_mass * r * r + seg_mass * len * len / 12.0).max(1e-7);
            inv_inertias.push(1.0 / j_rot);
        }

        for m in &mut inv_masses {
            *m = if *m > 1e-10 { 1.0 / *m } else { 0.0 };
        }

        let mut rest_darboux = Vec::with_capacity(n_seg.saturating_sub(1));
        for e in 0..n_seg.saturating_sub(1) {
            let l_bar = 0.5 * (rest_lengths[e] + rest_lengths[e + 1]);
            let omega = (orientations[e].inverse() * orientations[e + 1]).log();
            rest_darboux.push(mul3(omega, 1.0 / l_bar.max(1e-6)));
        }

        Self {
            config,
            prev_positions: pts.clone(),
            prev_orientations: orientations.clone(),
            external_forces: vec![[0.0; 3]; n],
            positions: pts,
            velocities: vec![[0.0; 3]; n],
            inv_masses,
            orientations,
            ang_velocities: vec![[0.0; 3]; n_seg],
            inv_inertias,
            rest_lengths,
            rest_darboux,
        }
    }

    /// Build a straight rod from `start` to `end` with `segments` edges (`segments + 1` nodes).
    pub fn straight(
        start: [f64; 3],
        end: [f64; 3],
        segments: usize,
        config: CosseratRodConfig,
    ) -> Self {
        let segs = segments.max(1);
        let mut pts = Vec::with_capacity(segs + 1);
        for i in 0..=segs {
            let t = i as f64 / segs as f64;
            pts.push([
                start[0] + (end[0] - start[0]) * t,
                start[1] + (end[1] - start[1]) * t,
                start[2] + (end[2] - start[2]) * t,
            ]);
        }
        Self::from_points(pts, config)
    }

    /// Pin node `index` (zero inverse mass) at its current position, or move it to `pos`.
    pub fn pin_node(&mut self, index: usize, pos: Option<[f64; 3]>) {
        if index < self.positions.len() {
            if let Some(p) = pos {
                self.positions[index] = p;
            }
            self.velocities[index] = [0.0; 3];
            self.inv_masses[index] = 0.0;
        }
    }

    /// Pin segment frame `seg_index` (clamped orientation, e.g. cantilevered beam root).
    pub fn pin_orientation(&mut self, seg_index: usize, q: Option<Quat>) {
        if seg_index < self.orientations.len() {
            if let Some(orient) = q {
                self.orientations[seg_index] = orient.normalized();
            }
            self.ang_velocities[seg_index] = [0.0; 3];
            self.inv_inertias[seg_index] = 0.0;
        }
    }

    /// Inject an external force on node `index` for the next [`Self::step`] (used by Phase 9A
    /// two-way coupling).
    pub fn add_node_force(&mut self, index: usize, force: [f64; 3]) {
        if let Some(slot) = self.external_forces.get_mut(index) {
            slot[0] += force[0];
            slot[1] += force[1];
            slot[2] += force[2];
        }
    }

    /// Total centerline arc length.
    pub fn current_length(&self) -> f64 {
        self.positions
            .windows(2)
            .map(|w| len3(sub3(w[1], w[0])))
            .sum()
    }

    /// Rest total arc length.
    pub fn rest_length(&self) -> f64 {
        self.rest_lengths.iter().sum()
    }

    /// Build a multiphysics [`crate::accel::PhysicsGraph`] and incremental-potential gradient
    /// over this Cosserat rod (`n` centerline deformable nodes + `n_seg` Cosserat frame nodes),
    /// populating `stiffness_rot` and `aniso` for anisotropic bending/twist preconditioning.
    pub fn to_physics_graph(
        &self,
        dt: f64,
        pred_pos: &[[f64; 3]],
        pred_rot: &[Quat],
    ) -> (crate::accel::PhysicsGraph, Vec<[f32; 3]>) {
        use crate::accel::{PhysicsCouplingKind, PhysicsEdge, PhysicsGraph, PhysicsNodeKind};
        let n = self.positions.len();
        let n_seg = self.orientations.len();
        let total = n + n_seg;
        let inv_dt2 = (1.0 / (dt * dt).max(1e-12)) as f32;
        let eye = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut node_kind = Vec::with_capacity(total);
        let mut free_mask = Vec::with_capacity(total);
        let mut d_mass = Vec::with_capacity(total);
        let mut node_pos = Vec::with_capacity(total);
        let mut g_phys = vec![[0.0f32; 3]; total];
        for i in 0..n {
            node_kind.push(PhysicsNodeKind::Deformable);
            let w = self.inv_masses[i];
            let free = w > 0.0;
            free_mask.push(free);
            let m = if free { inv_dt2 / (w as f32) } else { 1.0 };
            d_mass.push([m, 0.0, 0.0, 0.0, m, 0.0, 0.0, 0.0, m]);
            node_pos.push([
                self.positions[i][0] as f32,
                self.positions[i][1] as f32,
                self.positions[i][2] as f32,
            ]);
            if free {
                let d = sub3(self.positions[i], pred_pos[i]);
                g_phys[i] = [m * d[0] as f32, m * d[1] as f32, m * d[2] as f32];
            }
        }
        for e in 0..n_seg {
            node_kind.push(PhysicsNodeKind::CosseratRod);
            let wq = self.inv_inertias[e];
            let free = wq > 0.0;
            free_mask.push(free);
            let j = if free { inv_dt2 / (wq as f32) } else { 1.0 };
            d_mass.push([j, 0.0, 0.0, 0.0, j, 0.0, 0.0, 0.0, j]);
            let mid = mul3(add3(self.positions[e], self.positions[e + 1]), 0.5);
            node_pos.push([mid[0] as f32, mid[1] as f32, mid[2] as f32]);
            if free {
                let d_rot = (pred_rot[e].inverse() * self.orientations[e]).log();
                g_phys[n + e] = [
                    j * d_rot[0] as f32,
                    j * d_rot[1] as f32,
                    j * d_rot[2] as f32,
                ];
            }
        }
        let mut edges = Vec::with_capacity(n_seg * 2);
        let mut d_stiff = vec![0.0f32; total];
        let mut d_ext = vec![[0.0f32; 9]; total];
        for e in 0..n_seg {
            let len = self.rest_lengths[e].max(1e-5);
            let k_s = (1.0 / (self.config.stretch_compliance.max(1e-8) * len)) as f32;
            let p_diff = sub3(self.positions[e + 1], self.positions[e]);
            let d3 = self.orientations[e].rotate_vec([0.0, 0.0, 1.0]);
            let c = sub3(mul3(p_diff, 1.0 / len), d3);
            let f_s = mul3(c, f64::from(k_s) / len);
            if free_mask[e] {
                for a in 0..3 {
                    g_phys[e][a] -= f_s[a] as f32;
                }
            }
            if free_mask[e + 1] {
                for a in 0..3 {
                    g_phys[e + 1][a] += f_s[a] as f32;
                }
            }
            if free_mask[n + e] {
                let tau_s = mul3(cross3(d3, c), -f64::from(k_s));
                for a in 0..3 {
                    g_phys[n + e][a] += tau_s[a] as f32;
                }
            }
            let dir = normalize_or(p_diff, [0.0, 0.0, 1.0]);
            let dir32 = [dir[0] as f32, dir[1] as f32, dir[2] as f32];
            let k_pos = k_s / ((len * len) as f32);
            edges.push(PhysicsEdge::new(
                [e as u32, (e + 1) as u32],
                k_pos,
                len as f32,
                dir32,
                ((len3(p_diff) - len) / len).clamp(-5.0, 5.0) as f32,
                PhysicsCouplingKind::Elastic,
                1.0,
            ));
            d_stiff[e] += k_pos;
            d_stiff[e + 1] += k_pos;
            // Exact O(3)-equivariant on-site director Hessian k_s (I - d3 d3^T) on the axial
            // frame node (no un-gauged polar<->axial edges that would break reflection parity).
            if free_mask[n + e] {
                let d3f = [d3[0] as f32, d3[1] as f32, d3[2] as f32];
                for r in 0..3 {
                    for col in 0..3 {
                        let eye_rc = if r == col { 1.0 } else { 0.0 };
                        d_ext[n + e][r * 3 + col] += k_s * (eye_rc - d3f[r] * d3f[col]);
                    }
                }
            }
        }
        for e in 0..n_seg.saturating_sub(1) {
            let l_bar = 0.5 * (self.rest_lengths[e] + self.rest_lengths[e + 1]);
            let k_b = (1.0 / (self.config.bend_compliance.max(1e-8) * l_bar)) as f32;
            let k_t = (1.0 / (self.config.twist_compliance.max(1e-8) * l_bar)) as f32;
            let theta = (self.orientations[e].inverse() * self.orientations[e + 1]).log();
            let err = sub3(theta, mul3(self.rest_darboux[e], l_bar));
            let k_lanes = [k_b, k_b, k_t];
            if free_mask[n + e] {
                for a in 0..3 {
                    g_phys[n + e][a] -= k_lanes[a] * err[a] as f32;
                }
            }
            if free_mask[n + e + 1] {
                for a in 0..3 {
                    g_phys[n + e + 1][a] += k_lanes[a] * err[a] as f32;
                }
            }
            let k_eff = k_b.max(k_t);
            let iso = (k_b.min(k_t) / k_eff.max(1e-12)).clamp(0.05, 1.0);
            let mut edge = PhysicsEdge::new(
                [(n + e) as u32, (n + e + 1) as u32],
                k_eff,
                l_bar as f32,
                [0.0, 0.0, 1.0],
                0.0,
                PhysicsCouplingKind::Bending,
                iso,
            );
            edge.stiffness_rot = k_eff;
            edge.aniso = [
                iso,
                (k_t / k_eff.max(1e-12)).clamp(0.05, 2.0),
                (k_b / k_eff.max(1e-12)).clamp(0.05, 2.0),
            ];
            edges.push(edge);
            d_stiff[n + e] += k_eff;
            d_stiff[n + e + 1] += k_eff;
        }
        edges.sort_by_key(|e| (e.src, e.dst));
        let mut d_phys = vec![eye; total];
        let mut stiff_ratio = vec![0.0f32; total];
        for i in 0..total {
            if free_mask[i] {
                for k in 0..9 {
                    let s_diag = if k % 4 == 0 { d_stiff[i] } else { 0.0 };
                    d_phys[i][k] = d_mass[i][k] + s_diag + d_ext[i][k];
                }
                let tr_s = 3.0 * d_stiff[i] + d_ext[i][0] + d_ext[i][4] + d_ext[i][8];
                let tr_p = (d_phys[i][0] + d_phys[i][4] + d_phys[i][8]).max(1e-12);
                stiff_ratio[i] = (tr_s / tr_p).clamp(0.0, 1.0);
            }
        }
        (
            PhysicsGraph {
                num_nodes: total,
                node_kind,
                free_mask,
                d_phys,
                d_phys6: None,
                d_mass: Some(d_mass),
                d_ext: Some(d_ext),
                stiff_ratio,
                edges,
                rigid_pairs: None,
                d_rigid6: None,
                node_pos: Some(node_pos),
                nullspace_zero_mean: None,
                dof_layout_6dof: false,
            },
            g_phys,
        )
    }

    fn incremental_potential(&self, dt: f64, pred_pos: &[[f64; 3]], pred_rot: &[Quat]) -> f64 {
        let inv_dt2 = 1.0 / (dt * dt).max(1e-12);
        let mut energy = 0.0;
        for i in 0..self.positions.len() {
            if self.inv_masses[i] > 0.0 {
                let d = sub3(self.positions[i], pred_pos[i]);
                energy += 0.5 * (inv_dt2 / self.inv_masses[i]) * dot3(d, d);
            }
        }
        for e in 0..self.orientations.len() {
            if self.inv_inertias[e] > 0.0 {
                let d = (pred_rot[e].inverse() * self.orientations[e]).log();
                energy += 0.5 * (inv_dt2 / self.inv_inertias[e]) * dot3(d, d);
            }
            let len = self.rest_lengths[e].max(1e-5);
            let k_s = 1.0 / (self.config.stretch_compliance.max(1e-8) * len);
            let d3 = self.orientations[e].rotate_vec([0.0, 0.0, 1.0]);
            let c = sub3(
                mul3(sub3(self.positions[e + 1], self.positions[e]), 1.0 / len),
                d3,
            );
            energy += 0.5 * k_s * dot3(c, c);
        }
        for e in 0..self.orientations.len().saturating_sub(1) {
            let l_bar = 0.5 * (self.rest_lengths[e] + self.rest_lengths[e + 1]);
            let k_b = 1.0 / (self.config.bend_compliance.max(1e-8) * l_bar);
            let k_t = 1.0 / (self.config.twist_compliance.max(1e-8) * l_bar);
            let theta = (self.orientations[e].inverse() * self.orientations[e + 1]).log();
            let err = sub3(theta, mul3(self.rest_darboux[e], l_bar));
            energy += 0.5 * (k_b * (err[0] * err[0] + err[1] * err[1]) + k_t * err[2] * err[2]);
        }
        energy
    }

    /// Advance the Cosserat rod by `dt > 0`, automatically consulting the process-wide
    /// [`crate::accel::physics_accelerator`] for an SPD warm-start when active.
    pub fn step(&mut self, dt: f64, colliders: &[Collider]) {
        let accel = crate::accel::physics_accelerator();
        let _ = self.step_internal(dt, colliders, Some(accel.as_ref()));
    }

    /// Advance the Cosserat rod by `dt > 0` with a Lyapunov-energy-guarded SPD global warm-start
    /// whenever `accel` is active, followed by symmetric XPBD polish.
    pub fn step_with_accelerator(
        &mut self,
        dt: f64,
        colliders: &[Collider],
        accel: &dyn crate::accel::PhysicsAccelerator,
    ) -> bool {
        self.step_internal(dt, colliders, Some(accel))
    }

    fn step_internal(
        &mut self,
        dt: f64,
        colliders: &[Collider],
        accel: Option<&dyn crate::accel::PhysicsAccelerator>,
    ) -> bool {
        if !(dt.is_finite() && dt > 0.0) || self.positions.len() < 2 {
            return false;
        }
        let mut used_accel = false;
        let n = self.positions.len();
        let n_seg = self.orientations.len();
        let g = self.config.gravity;
        let lin_damp = (-self.config.linear_damping * dt).exp().clamp(0.0, 1.0);
        let ang_damp = (-self.config.angular_damping * dt).exp().clamp(0.0, 1.0);

        // 1. Predict unconstrained positions and orientations.
        for i in 0..n {
            self.prev_positions[i] = self.positions[i];
            let wi = self.inv_masses[i];
            if wi > 0.0 {
                let f = self.external_forces[i];
                let a = [g[0] + f[0] * wi, g[1] + f[1] * wi, g[2] + f[2] * wi];
                let v = mul3(add3(self.velocities[i], mul3(a, dt)), lin_damp);
                self.velocities[i] = v;
                self.positions[i] = add3(self.positions[i], mul3(v, dt));
            }
            self.external_forces[i] = [0.0; 3];
        }
        for e in 0..n_seg {
            self.prev_orientations[e] = self.orientations[e];
            if self.inv_inertias[e] > 0.0 {
                let w = mul3(self.ang_velocities[e], ang_damp);
                self.ang_velocities[e] = w;
                let dq = Quat::exp(mul3(w, dt));
                self.orientations[e] = (self.orientations[e] * dq).normalized();
            }
        }

        // 1b. Optional Lyapunov-energy-guarded SPD global warm-start.
        if n_seg >= 2
            && let Some(acc) = accel.filter(|a| a.is_active())
        {
            let pred_pos = self.positions.clone();
            let pred_rot = self.orientations.clone();
            let e0 = self.incremental_potential(dt, &pred_pos, &pred_rot);
            let (graph, g_phys) = self.to_physics_graph(dt, &pred_pos, &pred_rot);
            if let Some(Ok(op)) = acc.build_graph_preconditioner(&graph, &g_phys, None) {
                let g_flat: Vec<f64> = g_phys
                    .iter()
                    .flat_map(|v| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])])
                    .collect();
                let mut z_flat = vec![0.0f64; g_flat.len()];
                if op.apply_spd(&g_flat, &mut z_flat).is_ok()
                    && z_flat.iter().all(|v| v.is_finite())
                {
                    let mut alpha = 1.0f64;
                    for _ in 0..4 {
                        for i in 0..n {
                            if self.inv_masses[i] > 0.0 {
                                self.positions[i] = [
                                    pred_pos[i][0] - alpha * z_flat[i * 3],
                                    pred_pos[i][1] - alpha * z_flat[i * 3 + 1],
                                    pred_pos[i][2] - alpha * z_flat[i * 3 + 2],
                                ];
                            }
                        }
                        for e in 0..n_seg {
                            if self.inv_inertias[e] > 0.0 {
                                let b = (n + e) * 3;
                                let d_ang = [
                                    (-alpha * z_flat[b]).clamp(-0.5, 0.5),
                                    (-alpha * z_flat[b + 1]).clamp(-0.5, 0.5),
                                    (-alpha * z_flat[b + 2]).clamp(-0.5, 0.5),
                                ];
                                self.orientations[e] =
                                    (pred_rot[e] * Quat::exp(d_ang)).normalized();
                            }
                        }
                        let e_try = self.incremental_potential(dt, &pred_pos, &pred_rot);
                        if e_try.is_finite() && e_try < e0 {
                            used_accel = true;
                            break;
                        }
                        alpha *= 0.5;
                    }
                    if !used_accel {
                        self.positions = pred_pos;
                        self.orientations = pred_rot;
                    }
                }
            }
        }

        // 2. Symmetric XPBD Gauss-Seidel constraint projection (alternating sweep direction
        //    accelerates cantilever bending stiffness propagation and removes sweep bias).
        let dt2 = dt * dt;
        let iters = self.config.solver_iters.max(1);
        for iter in 0..iters {
            let reverse = (iter & 1) == 1;

            // 2a. Stretch & Shear constraints on each segment e = (i, i+1).
            for step_idx in 0..n_seg {
                let e = if reverse {
                    n_seg - 1 - step_idx
                } else {
                    step_idx
                };
                let w0 = self.inv_masses[e];
                let w1 = self.inv_masses[e + 1];
                let wq = self.inv_inertias[e];
                let len = self.rest_lengths[e];
                let inv_len = 1.0 / len;
                let d3 = self.orientations[e].rotate_vec([0.0, 0.0, 1.0]);
                let p_diff = sub3(self.positions[e + 1], self.positions[e]);
                let c = sub3(mul3(p_diff, inv_len), d3);

                let alpha = self.config.stretch_compliance / (dt2 * len);
                let denom = (w0 + w1) * inv_len * inv_len + wq + alpha;
                if denom <= 1e-15 {
                    continue;
                }
                let inv_denom = 1.0 / denom;

                if w0 > 0.0 {
                    self.positions[e] = add3(self.positions[e], mul3(c, w0 * inv_len * inv_denom));
                }
                if w1 > 0.0 {
                    self.positions[e + 1] =
                        sub3(self.positions[e + 1], mul3(c, w1 * inv_len * inv_denom));
                }
                if wq > 0.0 {
                    // Exact SO(3) tangent step: (d3 x c) x d3 = c_perp moves d3 toward p_diff/len
                    // with zero spurious twist and exact 1/J rotational inertia.
                    let d_omega = mul3(cross3(d3, c), wq * inv_denom);
                    self.orientations[e] = (Quat::exp(d_omega) * self.orientations[e]).normalized();
                }
            }

            // 2b. Bend & Twist (Darboux) constraints between adjacent frames (e, e+1).
            // Energy U = 0.5 * (EI / l_bar) * ||theta - theta0||^2 => XPBD compliance
            // alpha_tilde = (l_bar / (EI * dt^2)) = compliance * l_bar / dt^2 (units 1 / (kg*m^2)).
            let n_bend = n_seg.saturating_sub(1);
            for step_idx in 0..n_bend {
                let e = if reverse {
                    n_bend - 1 - step_idx
                } else {
                    step_idx
                };
                let wq0 = self.inv_inertias[e];
                let wq1 = self.inv_inertias[e + 1];
                if wq0 + wq1 <= 1e-15 {
                    continue;
                }
                let l_bar = 0.5 * (self.rest_lengths[e] + self.rest_lengths[e + 1]);
                let q0 = self.orientations[e];
                let q1 = self.orientations[e + 1];
                let theta = (q0.inverse() * q1).log();
                let theta0 = mul3(self.rest_darboux[e], l_bar);
                let err = sub3(theta, theta0);

                // Per-axis compliance: x, y = bend (1/(EI)); z = twist (1/(GJ)).
                let alphas = [
                    self.config.bend_compliance * l_bar / dt2,
                    self.config.bend_compliance * l_bar / dt2,
                    self.config.twist_compliance * l_bar / dt2,
                ];
                let mut corr = [0.0; 3];
                for axis in 0..3 {
                    let denom = (wq0 + wq1) + alphas[axis];
                    if denom > 1e-15 {
                        corr[axis] = err[axis] / denom;
                    }
                }
                if wq0 > 0.0 {
                    let d0 = Quat::exp(mul3(corr, wq0));
                    self.orientations[e] = (q0 * d0).normalized();
                }
                if wq1 > 0.0 {
                    let d1 = Quat::exp(mul3(corr, -wq1));
                    self.orientations[e + 1] = (q1 * d1).normalized();
                }
            }

            // 2c. Collider contact projection on centerline nodes.
            if !colliders.is_empty() {
                let r = self.config.radius.max(1e-4);
                for i in 0..n {
                    if self.inv_masses[i] <= 0.0 {
                        continue;
                    }
                    for col in colliders {
                        if let Some((n_vec, pen)) = node_vs_collider(self.positions[i], r, col) {
                            self.positions[i] = add3(self.positions[i], mul3(n_vec, pen));
                            // Tangential Coulomb friction projection against previous position.
                            if self.config.friction > 0.0 {
                                let disp = sub3(self.positions[i], self.prev_positions[i]);
                                let dn = dot3(disp, n_vec);
                                let dt_vec = sub3(disp, mul3(n_vec, dn));
                                let dt_len = len3(dt_vec);
                                if dt_len > 1e-10 {
                                    let max_fric = self.config.friction * pen;
                                    let scale = (max_fric / dt_len).min(1.0);
                                    self.positions[i] =
                                        sub3(self.positions[i], mul3(dt_vec, scale));
                                }
                            }
                        }
                    }
                }
            }

            // 2d. Spatial-hashed segment-segment rod-rod self-collision projection (|e1 - e2| > 1).
            if self.config.enable_self_collision && n_seg >= 3 {
                self.project_self_collisions();
            }
        }

        // 3. Recover consistent velocities from XPBD position/orientation deltas.
        let inv_dt = 1.0 / dt;
        for i in 0..n {
            if self.inv_masses[i] > 0.0 {
                self.velocities[i] = mul3(sub3(self.positions[i], self.prev_positions[i]), inv_dt);
            }
        }
        for e in 0..n_seg {
            if self.inv_inertias[e] > 0.0 {
                let dq = self.prev_orientations[e].inverse() * self.orientations[e];
                self.ang_velocities[e] = mul3(dq.log(), inv_dt);
            }
        }
        used_accel
    }

    /// Export the current rod centerline as a polyline [`GeoTable`] carrying point attributes
    /// `"width"` (`Float`, diameter = `2 * radius`) and `"N"` (`Vec3`, material director $d_1$)
    /// ready for `sop::sweep` or `UsdGeomBasisCurves`.
    pub fn to_geo_table(&self) -> Result<GeoTable, GeoError> {
        let mut geo = GeoTable::new();
        let n = self.positions.len();
        let mut indices = Vec::with_capacity(n);
        let mut widths = Vec::with_capacity(n);
        let mut directors = Vec::with_capacity(n);
        for (i, &p) in self.positions.iter().enumerate() {
            let idx = geo.add_point(p)?;
            indices.push(idx);
            widths.push(2.0 * self.config.radius);
            let seg = i.min(self.orientations.len().saturating_sub(1));
            let d1 = self
                .orientations
                .get(seg)
                .map(|q| q.rotate_vec([1.0, 0.0, 0.0]))
                .unwrap_or([1.0, 0.0, 0.0]);
            directors.push(d1);
        }
        if indices.len() >= 2 {
            geo.add_polyline(&indices, false)?;
        }
        geo.set_point_attr("width", AttrColumn::Float(widths))?;
        geo.set_point_attr("N", AttrColumn::Vec3(directors))?;
        Ok(geo)
    }
}

fn node_vs_collider(p: [f64; 3], radius: f64, col: &Collider) -> Option<([f64; 3], f64)> {
    match col {
        Collider::Plane { normal, offset } => {
            let n = normalize_or(*normal, [0.0, 1.0, 0.0]);
            let dist = dot3(p, n) - *offset;
            let pen = radius - dist;
            (pen > 0.0).then_some((n, pen))
        }
        Collider::Sphere { radius: r_other } => {
            let d = len3(p);
            let sum = radius + *r_other;
            if d < sum {
                let n = if d > 1e-10 {
                    mul3(p, 1.0 / d)
                } else {
                    [0.0, 1.0, 0.0]
                };
                Some((n, sum - d))
            } else {
                None
            }
        }
        Collider::Box { half_extents } => {
            let clamped = [
                p[0].clamp(-half_extents[0], half_extents[0]),
                p[1].clamp(-half_extents[1], half_extents[1]),
                p[2].clamp(-half_extents[2], half_extents[2]),
            ];
            let diff = sub3(p, clamped);
            let d = len3(diff);
            if d > 1e-10 {
                if d < radius {
                    Some((mul3(diff, 1.0 / d), radius - d))
                } else {
                    None
                }
            } else {
                // Rod center lies inside the box: push out along nearest face with full depth
                // `radius + min_face_dist` so deep penetrations never stick or invert.
                let dx = half_extents[0] - p[0].abs();
                let dy = half_extents[1] - p[1].abs();
                let dz = half_extents[2] - p[2].abs();
                let (n, face_dist) = if dx <= dy && dx <= dz {
                    ([if p[0] >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0], dx)
                } else if dy <= dz {
                    ([0.0, if p[1] >= 0.0 { 1.0 } else { -1.0 }, 0.0], dy)
                } else {
                    ([0.0, 0.0, if p[2] >= 0.0 { 1.0 } else { -1.0 }], dz)
                };
                Some((n, radius + face_dist))
            }
        }
        Collider::TriangleMesh(mesh) => {
            let b_min = [p[0] - radius, p[1] - radius, p[2] - radius];
            let b_max = [p[0] + radius, p[1] + radius, p[2] + radius];
            let mut best: Option<([f64; 3], f64)> = None;
            mesh.query_aabb(b_min, b_max, |ti| {
                let tri = mesh.triangles()[ti];
                let (closest, _) = crate::ipc::closest_point_on_triangle(p, tri[0], tri[1], tri[2]);
                let diff = sub3(p, closest);
                let d = len3(diff);
                if d < radius {
                    let pen = radius - d;
                    if best.is_none_or(|b| pen > b.1) {
                        let n = if d > 1e-10 {
                            mul3(diff, 1.0 / d)
                        } else {
                            mesh.normals()[ti]
                        };
                        best = Some((n, pen));
                    }
                }
            });
            best
        }
        Collider::SignedDistanceField(sdf) => {
            let d = sdf.sample(p);
            if d < radius {
                let n = normalize_or(sdf.gradient(p), [0.0, 1.0, 0.0]);
                Some((n, radius - d))
            } else {
                None
            }
        }
        Collider::Compound(parts) => {
            let mut best: Option<([f64; 3], f64)> = None;
            for (se3, child) in parts.iter() {
                let lp = se3.inverse().apply_point(p);
                if let Some((ln, pen)) = node_vs_collider(lp, radius, child)
                    && best.is_none_or(|b| pen > b.1)
                {
                    best = Some((se3.rot.rotate_vec(ln), pen));
                }
            }
            best
        }
        Collider::ConvexHull {
            bounding_radius, ..
        } => {
            let d = len3(p);
            let sum = radius + *bounding_radius;
            if d < sum {
                let n = if d > 1e-10 {
                    mul3(p, 1.0 / d)
                } else {
                    [0.0, 1.0, 0.0]
                };
                Some((n, sum - d))
            } else {
                None
            }
        }
    }
}

fn quat_align_z(dir: [f64; 3]) -> Quat {
    quat_between_unit_vecs([0.0, 0.0, 1.0], normalize_or(dir, [0.0, 0.0, 1.0]))
}

fn quat_between_unit_vecs(a: [f64; 3], b: [f64; 3]) -> Quat {
    let c = dot3(a, b).clamp(-1.0, 1.0);
    if c > 1.0 - 1e-12 {
        return Quat::IDENTITY;
    }
    if c < -1.0 + 1e-12 {
        let ortho = cross3(
            a,
            if a[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            },
        );
        return Quat::from_axis_angle(ortho, std::f64::consts::PI);
    }
    let v = cross3(a, b);
    Quat::new(1.0 + c, v[0], v[1], v[2]).normalized()
}

impl CosseratRod {
    /// Spatial-hashed segment-segment self-collision projection (`|e1 - e2| > 1`) with radius
    /// separation `2 * radius` and tangential Coulomb friction.
    fn project_self_collisions(&mut self) {
        crate::ipc::project_rod_self_collisions(
            &mut self.positions,
            &self.prev_positions,
            &self.inv_masses,
            self.orientations.len(),
            self.config.radius,
            self.config.friction,
        );
    }
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
#[inline]
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}
#[inline]
fn normalize_or(v: [f64; 3], fb: [f64; 3]) -> [f64; 3] {
    let l = len3(v);
    if l > 1e-12 && l.is_finite() {
        mul3(v, 1.0 / l)
    } else {
        fb
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cantilevered_cosserat_rod_sags_inextensibly_and_stiff_rod_resists_bending() {
        let mut soft = CosseratRod::straight(
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            8,
            CosseratRodConfig {
                bend_compliance: 25.0,
                stretch_compliance: 1e-7,
                solver_iters: 24,
                ..Default::default()
            },
        );
        soft.pin_node(0, None);
        soft.pin_orientation(0, None);

        let mut stiff = CosseratRod::straight(
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            8,
            CosseratRodConfig {
                bend_compliance: 0.02,
                stretch_compliance: 1e-7,
                solver_iters: 24,
                ..Default::default()
            },
        );
        stiff.pin_node(0, None);
        stiff.pin_orientation(0, None);

        for _ in 0..180 {
            soft.step(1.0 / 240.0, &[]);
            stiff.step(1.0 / 240.0, &[]);
        }

        let soft_tip_y = soft.positions.last().unwrap()[1];
        let stiff_tip_y = stiff.positions.last().unwrap()[1];
        assert!(
            soft_tip_y < stiff_tip_y - 0.15,
            "stiff rod should sag much less than soft rod: soft={soft_tip_y}, stiff={stiff_tip_y}"
        );
        let len_err = (soft.current_length() - soft.rest_length()).abs();
        assert!(
            len_err < 0.05,
            "Cosserat cable stretched excessively: err={len_err}"
        );
    }

    #[test]
    fn twisted_cosserat_rod_propagates_torsion_to_free_end() {
        let mut rod = CosseratRod::straight(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            8,
            CosseratRodConfig {
                gravity: [0.0; 3],
                bend_compliance: 1e-5,
                twist_compliance: 1e-4,
                angular_damping: 0.2,
                solver_iters: 20,
                ..Default::default()
            },
        );
        rod.pin_node(0, None);
        rod.pin_node(8, None);
        let twist_q = Quat::from_axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2);
        rod.pin_orientation(0, Some(twist_q));

        for _ in 0..240 {
            rod.step(1.0 / 240.0, &[]);
        }
        let d1_end = rod.orientations.last().unwrap().rotate_vec([1.0, 0.0, 0.0]);
        assert!(
            d1_end[1] > 0.6,
            "expected twist propagation along rod, got d1_end={d1_end:?}"
        );
    }

    #[test]
    fn cosserat_rod_exports_valid_polyline_geo_table() {
        let rod = CosseratRod::straight([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 6, Default::default());
        let geo = rod.to_geo_table().unwrap();
        assert_eq!(geo.point_count(), 7);
        assert_eq!(geo.prim_count(), 1);
    }

    #[test]
    fn rod_node_inside_box_collider_exits_through_nearest_face() {
        let mut rod = CosseratRod::straight(
            [0.35, -0.1, 0.0],
            [0.35, 0.1, 0.0],
            2,
            CosseratRodConfig {
                gravity: [0.0; 3],
                radius: 0.05,
                ..Default::default()
            },
        );
        let obstacle = Collider::Box {
            half_extents: [0.5, 0.5, 0.5],
        };
        rod.step(1.0 / 120.0, &[obstacle]);
        for p in &rod.positions {
            assert!(
                p[0] >= 0.5 + 0.05 - 1e-4,
                "rod node inside box near +X face should exit to x >= 0.55, got {p:?}"
            );
        }
    }

    #[test]
    fn cosserat_rod_step_with_accelerator_warmstart_lowers_potential_and_stays_stable() {
        use crate::accel::{
            PhysicsAccelerator, PhysicsGraph, SimSolveResult, SolverBackendKind, SolverDescriptor,
            SpdOperator,
        };

        struct Diag3Spd(Vec<f64>);
        impl SpdOperator for Diag3Spd {
            fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
                for (z, (&ri, &di)) in z_out.iter_mut().zip(r.iter().zip(&self.0)) {
                    *z = ri * di;
                }
                Ok(())
            }
        }

        struct MockRodAccel;
        impl PhysicsAccelerator for MockRodAccel {
            fn descriptor(&self) -> SolverDescriptor {
                SolverDescriptor {
                    id: "test.rod.diag3".into(),
                    name: "MockRodDiag3".into(),
                    kind: SolverBackendKind::EmbeddedAccelerator,
                    deterministic: true,
                    version: "0.1.0".into(),
                }
            }
            fn build_graph_preconditioner(
                &self,
                graph: &PhysicsGraph,
                _g_phys: &[[f32; 3]],
                _g_ang: Option<&[[f32; 3]]>,
            ) -> Option<SimSolveResult<Box<dyn SpdOperator>>> {
                let mut inv = Vec::with_capacity(graph.num_nodes * 3);
                for (mat, &free) in graph.d_phys.iter().zip(&graph.free_mask) {
                    for a in 0..3 {
                        inv.push(if free {
                            1.0 / f64::from(mat[a * 3 + a]).max(1e-6)
                        } else {
                            0.0
                        });
                    }
                }
                Some(Ok(Box::new(Diag3Spd(inv))))
            }
        }

        let cfg = CosseratRodConfig {
            gravity: [0.0, -9.81, 0.0],
            stretch_compliance: 1e-5,
            bend_compliance: 1e-3,
            solver_iters: 12,
            ..Default::default()
        };
        let mut rod = CosseratRod::straight([0.0, 1.0, 0.0], [1.0, 1.0, 0.0], 8, cfg);
        rod.pin_node(0, None);
        rod.pin_orientation(0, None);

        let accel = MockRodAccel;
        let mut warmstarted = 0usize;
        for _ in 0..30 {
            if rod.step_with_accelerator(1.0 / 120.0, &[], &accel) {
                warmstarted += 1;
            }
        }
        assert!(
            warmstarted > 0,
            "expected Lyapunov-guarded SPD warm-start to lower Cosserat rod potential"
        );
        assert!(rod
            .positions
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));
        let len_err = (rod.current_length() - rod.rest_length()).abs();
        assert!(
            len_err < 0.05,
            "rod length drift too high under SPD warm-start: {len_err}"
        );
    }

    #[test]
    fn cosserat_rod_self_collision_separates_crossing_strands() {
        let mut rod = CosseratRod::straight(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            4,
            CosseratRodConfig {
                gravity: [0.0; 3],
                radius: 0.08,
                stretch_compliance: 10.0,
                bend_compliance: 10.0,
                solver_iters: 12,
                enable_self_collision: true,
                ..Default::default()
            },
        );
        // Fold segment 3 (nodes 3..4) right across segment 0 (nodes 0..1) at distance 0.02 < 2*radius=0.16.
        rod.positions[0] = [0.0, 0.0, 0.0];
        rod.positions[1] = [0.4, 0.0, 0.0];
        rod.positions[2] = [0.5, 0.3, 0.0];
        rod.positions[3] = [0.2, 0.02, -0.2];
        rod.positions[4] = [0.2, 0.02, 0.2];
        rod.prev_positions = rod.positions.clone();
        rod.step(1.0 / 120.0, &[]);
        let (pa, pb, _, _) = crate::ipc::closest_points_segment_segment(
            rod.positions[0],
            rod.positions[1],
            rod.positions[3],
            rod.positions[4],
        );
        let sep = len3(sub3(pa, pb));
        assert!(
            sep > 0.12,
            "rod-rod self-collision should push crossing segments apart toward 2*radius=0.16, got {sep}"
        );
    }
}
