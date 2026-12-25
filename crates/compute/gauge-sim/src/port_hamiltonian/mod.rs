//! Energy-preserving Port-Hamiltonian multiphysics coupling (van der Schaft 2017;
//! Hairer–Lubich–Wanner 2006; Kotyczka & Lefèvre 2019).
//!
//! Couples heterogeneous physical subsystems — specifically dynamic rigid bodies and DEC
//! deformable soft surfaces ([`crate::surface::SurfaceMeshSpec`]) — through skew-symmetric
//! power-conserving Dirac ports with constitutive spring-damper storage $(k_p, c_p)$:
//! $$H(q, v) = \tfrac{1}{2} v^\top M v + U_{\mathrm{surface}}(q_S) + \sum_{p} \tfrac{1}{2} k_p \|q_{A(p)} - q_{B(p)} - \ell_p\|^2.$$
//!
//! Discretized via the symplectic Implicit Midpoint (1-stage Gauss–Legendre) scheme:
//! $$\left(M + \tfrac{h}{2} R + \tfrac{h^2}{4} K_{\mathrm{coupled}}\right)\bar{v}
//!   = M v^n - \tfrac{h}{2} \nabla U(q^n) + \tfrac{h}{2} f_{\mathrm{ext}},$$
//! $$q^{n+1} = q^n + h \bar{v}, \qquad v^{n+1} = 2 \bar{v} - v^n,$$
//! solved matrix-free on the coupled SPD operator via Jacobi-preconditioned Conjugate Gradient.
//!
//! **Exact discrete passivity & conservation invariant (at CG convergence):**
//! $$H(q^{n+1}, v^{n+1}) - H(q^n, v^n) = - h\,\bar{v}^\top R \bar{v} + h\,\bar{v}^\top f_{\mathrm{ext}}.$$
//! - Zero damping ($R = 0$) & isolated ($f_{\mathrm{ext}} = 0$): **exact discrete energy
//!   conservation** to machine precision regardless of step size $h$ or port stiffness $k_p$.
//! - Positive dissipation ($R \succeq 0$) & isolated: **strict unconditional passivity**
//!   $H_{n+1} \le H_n$, eliminating the artificial energy blowup common in staggered 2-way
//!   RBD↔Cloth coupling.

mod atoms;
mod fsi;
mod generic;
mod hodge;

pub use atoms::*;
pub use fsi::{MonolithicFsiCoupling, MonolithicFsiReport};
pub use generic::*;
pub use hodge::HodgeAuxPreconditioner;

use crate::accel::{
    PhysicsCouplingKind, PhysicsEdge, PhysicsGraph, PhysicsNodeKind, SimSolveError, SimSolveResult,
    SpdOperator,
};
use crate::surface::{SurfaceMeshSpec, SurfaceState};
use gauge_spacetime::Time;

/// Endpoint of a power-conserving Dirac coupling port.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortEndpoint {
    /// Center of mass of rigid body `index` in [`CoupledPhsWorld::bodies`].
    RigidBody(usize),
    /// Vertex `index` of the DEC soft surface in [`CoupledPhsWorld::surface`].
    SurfaceVertex(usize),
}

/// Skew-symmetric power-conserving Dirac port with linear spring storage $k$ and Rayleigh damper $c$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CouplingPort {
    pub a: PortEndpoint,
    pub b: PortEndpoint,
    /// Equilibrium offset vector $\ell = q_A^0 - q_B^0$ (stored at rest so zero-strain is exact).
    pub rest_offset: [f64; 3],
    /// Port elastic stiffness $k \ge 0$.
    pub stiffness: f64,
    /// Port Rayleigh viscous damping $c \ge 0$ (contributes $+c \|\bar{v}_A - \bar{v}_B\|^2$ to dissipation).
    pub damping: f64,
}

/// Translational rigid-body state participating in a Port-Hamiltonian coupled system.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhsRigidBody {
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    /// Mass (`<= 0.0` marks a kinematic/pinned body with zero inverse mass).
    pub mass: f64,
    /// Rayleigh linear drag coefficient $r \ge 0$ (`force = -r * v`).
    pub damping: f64,
}

/// Exact per-tick Hamiltonian energy audit returned by [`CoupledPhsWorld::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyBalanceReport {
    pub h_before: f64,
    pub h_after: f64,
    pub h_rigid_after: f64,
    pub h_surface_after: f64,
    pub h_ports_after: f64,
    /// Exact discrete Rayleigh dissipation $h\,\bar{v}^\top R \bar{v} \ge 0$.
    pub dissipated: f64,
    /// Exact external work $h\,\bar{v}^\top f_{\mathrm{ext}}$.
    pub external_work: f64,
    /// Discrete passivity identity residual $|(H_{n+1} - H_n) + \mathcal{D} - W_{\mathrm{ext}}|$.
    pub balance_residual: f64,
    pub cg_iters: usize,
    pub converged: bool,
}

/// Coupled Port-Hamiltonian multiphysics world joining dynamic rigid bodies and a DEC soft surface.
#[derive(Clone, Debug)]
pub struct CoupledPhsWorld {
    pub bodies: Vec<PhsRigidBody>,
    pub surface_spec: SurfaceMeshSpec,
    pub surface_state: SurfaceState,
    /// Uniform Rayleigh viscous damping coefficient on surface vertices ($r_S \ge 0$).
    pub surface_rayleigh_damping: f64,
    pub ports: Vec<CouplingPort>,
    pub gravity: [f64; 3],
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
pub(super) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl CoupledPhsWorld {
    pub fn new(
        bodies: Vec<PhsRigidBody>,
        surface_spec: SurfaceMeshSpec,
        surface_state: SurfaceState,
        ports: Vec<CouplingPort>,
    ) -> SimSolveResult<Self> {
        surface_spec.validate()?;
        if surface_state.positions.len() != surface_spec.rest_positions().len()
            || surface_state.velocities.len() != surface_spec.rest_positions().len()
        {
            return Err(SimSolveError::InvalidInput(
                "surface_state length mismatch with surface_spec".to_owned(),
            ));
        }
        let nb = bodies.len();
        let nv = surface_spec.rest_positions().len();
        for p in &ports {
            if !(p.stiffness.is_finite() && p.stiffness >= 0.0)
                || !(p.damping.is_finite() && p.damping >= 0.0)
            {
                return Err(SimSolveError::InvalidInput(
                    "port stiffness and damping must be finite and >= 0".to_owned(),
                ));
            }
            for ep in [p.a, p.b] {
                match ep {
                    PortEndpoint::RigidBody(i) if i >= nb => {
                        return Err(SimSolveError::InvalidInput(format!(
                            "port references rigid body {i} out of {nb}"
                        )));
                    }
                    PortEndpoint::SurfaceVertex(v) if v >= nv => {
                        return Err(SimSolveError::InvalidInput(format!(
                            "port references surface vertex {v} out of {nv}"
                        )));
                    }
                    _ => {}
                }
            }
        }
        Ok(Self {
            bodies,
            surface_spec,
            surface_state,
            surface_rayleigh_damping: 0.0,
            ports,
            gravity: [0.0; 3],
        })
    }

    fn endpoint_dof(&self, ep: PortEndpoint) -> usize {
        match ep {
            PortEndpoint::RigidBody(i) => i,
            PortEndpoint::SurfaceVertex(v) => self.bodies.len() + v,
        }
    }

    /// Evaluate decomposed Hamiltonian `(H_total, H_rigid, H_surface, H_ports)`.
    pub fn hamiltonian(&self) -> SimSolveResult<(f64, f64, f64, f64)> {
        let mut h_rigid = 0.0;
        for b in &self.bodies {
            if b.mass > 0.0 {
                h_rigid += 0.5 * b.mass * dot3(b.velocity, b.velocity);
            }
        }

        let op = self.surface_spec.operator();
        let area_mass = op.mass();
        let mut h_surface_ke = 0.0;
        for (i, &v) in self.surface_state.velocities.iter().enumerate() {
            let m = self.surface_spec.area_density * area_mass[i];
            let pinned = self.surface_spec.pinned.get(i).copied().unwrap_or(false);
            if !pinned && m > 0.0 {
                h_surface_ke += 0.5 * m * dot3(v, v);
            }
        }
        let mut h_surface_pe = 0.0;
        let ks = self.surface_spec.stretch_stiffness;
        let kb = self.surface_spec.bending_stiffness;
        let rest_pos = self.surface_spec.rest_positions();
        for axis in 0..3 {
            let disp: Vec<f64> = self
                .surface_state
                .positions
                .iter()
                .zip(rest_pos)
                .map(|(p, r)| p[axis] - r[axis])
                .collect();
            if ks > 0.0 {
                h_surface_pe += ks
                    * op.dirichlet_energy_positive(&disp)
                        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            }
            if kb > 0.0 {
                h_surface_pe += kb
                    * op.energy_bilaplacian_scaled(&disp)
                        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            }
        }
        let h_surface = h_surface_ke + h_surface_pe;

        let mut h_ports = 0.0;
        for p in &self.ports {
            let pa = self.endpoint_pos(p.a);
            let pb = self.endpoint_pos(p.b);
            let disp = sub3(sub3(pa, pb), p.rest_offset);
            h_ports += 0.5 * p.stiffness * dot3(disp, disp);
        }

        Ok((h_rigid + h_surface + h_ports, h_rigid, h_surface, h_ports))
    }

    fn endpoint_pos(&self, ep: PortEndpoint) -> [f64; 3] {
        match ep {
            PortEndpoint::RigidBody(i) => self.bodies[i].position,
            PortEndpoint::SurfaceVertex(v) => self.surface_state.positions[v],
        }
    }

    /// Project the midpoint Port-Hamiltonian SPD operator
    /// $A = M + \tfrac{h}{2} R + \tfrac{h^2}{4} K_{\mathrm{coupled}}$ into a [`PhysicsGraph`]
    /// so an SPD preconditioner can accelerate [`Self::step_with_preconditioner`] or
    /// [`Self::step_monolithic_fsi`].
    pub fn build_physics_graph(&self, dt: f64) -> PhysicsGraph {
        const EYE: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let diag3 = |s: f32| [s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s];
        let safe_unit = |d: [f64; 3]| -> ([f32; 3], f32) {
            let n2 = dot3(d, d);
            if n2.is_finite() && n2 > 1e-24 {
                let l = n2.sqrt();
                (
                    [(d[0] / l) as f32, (d[1] / l) as f32, (d[2] / l) as f32],
                    l as f32,
                )
            } else {
                ([1.0, 0.0, 0.0], 0.0)
            }
        };

        let dt = if dt.is_finite() {
            dt.max(1e-6)
        } else {
            1.0 / 60.0
        };
        let nb = self.bodies.len();
        let nv = self.surface_spec.rest_positions().len();
        let n_nodes = nb + nv;
        let op = self.surface_spec.operator();
        let area_mass = op.mass();

        let mut node_kind = Vec::with_capacity(n_nodes);
        let mut free_mask = Vec::with_capacity(n_nodes);
        let mut d_mass = Vec::with_capacity(n_nodes);
        let mut d_stiff = vec![[0.0f32; 9]; n_nodes];

        for b in &self.bodies {
            node_kind.push(PhysicsNodeKind::RigidLinear);
            if b.mass > 0.0 {
                free_mask.push(true);
                let dm = (b.mass + 0.5 * dt * b.damping.max(0.0)).max(1e-12) as f32;
                d_mass.push(diag3(dm));
            } else {
                free_mask.push(false);
                d_mass.push(EYE);
            }
        }
        for (i, &am) in area_mass.iter().enumerate().take(nv) {
            node_kind.push(PhysicsNodeKind::Deformable);
            let m = self.surface_spec.area_density * am;
            let pinned = self.surface_spec.pinned.get(i).copied().unwrap_or(false);
            if !pinned && m > 0.0 {
                free_mask.push(true);
                let dm = (m * (1.0 + 0.5 * dt * self.surface_rayleigh_damping.max(0.0))).max(1e-12)
                    as f32;
                d_mass.push(diag3(dm));
            } else {
                free_mask.push(false);
                d_mass.push(EYE);
            }
        }

        let ks = self.surface_spec.stretch_stiffness.max(0.0);
        let kb = self.surface_spec.bending_stiffness.max(0.0);
        let rest_pos = self.surface_spec.rest_positions();
        let row_ptr = op.row_ptr();
        let col_idx = op.col_idx();
        let pos_w = op.positive_weights();
        let mut raw_edges: Vec<PhysicsEdge> =
            Vec::with_capacity(col_idx.len() / 2 + self.ports.len());

        if ks > 0.0 {
            let scale = 0.25 * dt * dt * ks;
            for u in 0..nv {
                for idx in row_ptr[u]..row_ptr[u + 1] {
                    let v = col_idx[idx];
                    if v <= u || v >= nv {
                        continue;
                    }
                    let w = pos_w[idx];
                    let k = (scale * w) as f32;
                    if !(w.is_finite() && w > 0.0 && k.is_finite() && k > 0.0) {
                        continue;
                    }
                    let (dir, cur_len) = safe_unit(sub3(
                        self.surface_state.positions[v],
                        self.surface_state.positions[u],
                    ));
                    let dr = sub3(rest_pos[v], rest_pos[u]);
                    let rest_len = dot3(dr, dr).sqrt() as f32;
                    let strain = if rest_len > 1e-6 {
                        ((cur_len - rest_len) / rest_len).clamp(-5.0, 5.0)
                    } else {
                        0.0
                    };
                    raw_edges.push(PhysicsEdge::new(
                        [(nb + u) as u32, (nb + v) as u32],
                        k,
                        rest_len.max(1e-6),
                        dir,
                        strain,
                        PhysicsCouplingKind::Elastic,
                        1.0,
                    ));
                }
            }
        }
        let mut d_ext = vec![[0.0f32; 9]; n_nodes];
        let mut has_ext = false;
        if kb > 0.0 {
            let scale = 0.25 * dt * dt * kb;
            for (i, &d) in op.diag_bilaplacian_scaled().iter().enumerate() {
                let idx = nb + i;
                if free_mask[idx] && d > 0.0 {
                    let add = (scale * d) as f32;
                    d_ext[idx][0] += add;
                    d_ext[idx][4] += add;
                    d_ext[idx][8] += add;
                    has_ext = true;
                }
            }
        }

        for p in &self.ports {
            let (ia, ib) = (self.endpoint_dof(p.a), self.endpoint_dof(p.b));
            if ia == ib || ia >= n_nodes || ib >= n_nodes {
                continue;
            }
            let k = (0.5 * dt * p.damping + 0.25 * dt * dt * p.stiffness) as f32;
            if !(k.is_finite() && k > 0.0) {
                continue;
            }
            let (u, v, sign) = if ia < ib {
                (ia as u32, ib as u32, 1.0f64)
            } else {
                (ib as u32, ia as u32, -1.0f64)
            };
            let diff = mul3(sub3(self.endpoint_pos(p.b), self.endpoint_pos(p.a)), sign);
            let (dir, cur_len) = safe_unit(diff);
            let rest_len = dot3(p.rest_offset, p.rest_offset).sqrt() as f32;
            let strain = if rest_len > 1e-6 {
                ((cur_len - rest_len) / rest_len).clamp(-5.0, 5.0)
            } else {
                0.0
            };
            raw_edges.push(PhysicsEdge::new(
                [u, v],
                k,
                rest_len.max(1e-6),
                dir,
                strain,
                PhysicsCouplingKind::Coupling,
                1.0,
            ));
        }

        raw_edges.sort_by_key(|e| (e.src, e.dst));
        let mut edges = Vec::with_capacity(raw_edges.len());
        let mut idx = 0usize;
        while idx < raw_edges.len() {
            let first = raw_edges[idx];
            let key = (first.src, first.dst);
            let (mut k_sum, mut rl_sum) = (first.stiffness, first.stiffness * first.rest_len);
            let mut dir_sum = [
                first.stiffness * first.edge_dir[0],
                first.stiffness * first.edge_dir[1],
                first.stiffness * first.edge_dir[2],
            ];
            let (mut strain_sum, mut iso_sum) = (
                first.stiffness * first.strain,
                first.stiffness * first.iso_ratio,
            );
            let mut kind = first.kind.as_u8();
            idx += 1;
            while idx < raw_edges.len() && (raw_edges[idx].src, raw_edges[idx].dst) == key {
                let e = raw_edges[idx];
                k_sum += e.stiffness;
                rl_sum += e.stiffness * e.rest_len;
                for c in 0..3 {
                    dir_sum[c] += e.stiffness * e.edge_dir[c];
                }
                strain_sum += e.stiffness * e.strain;
                iso_sum += e.stiffness * e.iso_ratio;
                kind = kind.max(e.kind.as_u8());
                idx += 1;
            }
            let wn = k_sum.max(1e-12);
            let (edge_dir, _) = safe_unit([
                f64::from(dir_sum[0]),
                f64::from(dir_sum[1]),
                f64::from(dir_sum[2]),
            ]);
            edges.push(PhysicsEdge::new(
                [key.0, key.1],
                wn,
                rl_sum / wn,
                edge_dir,
                (strain_sum / wn).clamp(-5.0, 5.0),
                PhysicsCouplingKind::from_u8(kind),
                (iso_sum / wn).clamp(0.0, 1.0),
            ));
        }

        for e in &edges {
            for node_idx in [e.src as usize, e.dst as usize] {
                if free_mask[node_idx] {
                    d_stiff[node_idx][0] += e.stiffness;
                    d_stiff[node_idx][4] += e.stiffness;
                    d_stiff[node_idx][8] += e.stiffness;
                }
            }
        }

        let mut d_phys = vec![EYE; n_nodes];
        let mut stiff_ratio = vec![0.0f32; n_nodes];
        for i in 0..n_nodes {
            if !free_mask[i] {
                continue;
            }
            for c in 0..9 {
                d_phys[i][c] = d_mass[i][c] + d_stiff[i][c] + d_ext[i][c];
            }
            let tr_s = d_stiff[i][0]
                + d_stiff[i][4]
                + d_stiff[i][8]
                + d_ext[i][0]
                + d_ext[i][4]
                + d_ext[i][8];
            let tr_p = (d_phys[i][0] + d_phys[i][4] + d_phys[i][8]).max(1e-12);
            stiff_ratio[i] = (tr_s / tr_p).clamp(0.0, 1.0);
        }

        let mut node_pos = Vec::with_capacity(n_nodes);
        for b in &self.bodies {
            node_pos.push([
                b.position[0] as f32,
                b.position[1] as f32,
                b.position[2] as f32,
            ]);
        }
        for p in self.surface_state.positions.iter().take(nv) {
            node_pos.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        }

        PhysicsGraph {
            num_nodes: n_nodes,
            node_kind,
            free_mask,
            d_phys,
            d_phys6: None,
            d_mass: Some(d_mass),
            d_ext: has_ext.then_some(d_ext),
            stiff_ratio,
            edges,
            rigid_pairs: None,
            d_rigid6: None,
            node_pos: Some(node_pos),
            nullspace_zero_mean: None,
            dof_layout_6dof: false,
        }
    }

    fn apply_surface_k(&self, xs: &[[f64; 3]]) -> SimSolveResult<Vec<[f64; 3]>> {
        let op = self.surface_spec.operator();
        let nv = self.surface_spec.rest_positions().len();
        let (ks, kb) = (
            self.surface_spec.stretch_stiffness,
            self.surface_spec.bending_stiffness,
        );
        let mut out = vec![[0.0; 3]; nv];
        for axis in 0..3 {
            let comp: Vec<f64> = xs.iter().map(|p| p[axis]).collect();
            let mut kx = vec![0.0; nv];
            if ks > 0.0 {
                let mut lx = vec![0.0; nv];
                op.apply_positive(&comp, &mut lx)
                    .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                for i in 0..nv {
                    kx[i] += ks * lx[i];
                }
            }
            if kb > 0.0 {
                let (mut scratch, mut bx) = (vec![0.0; nv], vec![0.0; nv]);
                op.apply_bilaplacian_scaled(&comp, &mut scratch, &mut bx)
                    .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                for i in 0..nv {
                    kx[i] += kb * bx[i];
                }
            }
            for i in 0..nv {
                out[i][axis] = kx[i];
            }
        }
        Ok(out)
    }

    fn apply_coupled_k(&self, u: &[[f64; 3]]) -> SimSolveResult<Vec<[f64; 3]>> {
        let nb = self.bodies.len();
        let mut out = vec![[0.0; 3]; u.len()];
        let surf_k = self.apply_surface_k(&u[nb..])?;
        out[nb..].copy_from_slice(&surf_k);
        for p in &self.ports {
            let (ia, ib) = (self.endpoint_dof(p.a), self.endpoint_dof(p.b));
            let f = mul3(sub3(u[ia], u[ib]), p.stiffness);
            out[ia] = add3(out[ia], f);
            out[ib] = sub3(out[ib], f);
        }
        Ok(out)
    }

    fn apply_coupled_r(&self, mass: &[f64], v: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let (nb, nv) = (self.bodies.len(), self.surface_spec.rest_positions().len());
        let mut out = vec![[0.0; 3]; v.len()];
        for (i, b) in self.bodies.iter().enumerate() {
            if b.damping > 0.0 {
                out[i] = add3(out[i], mul3(v[i], b.damping));
            }
        }
        if self.surface_rayleigh_damping > 0.0 {
            for i in 0..nv {
                let idx = nb + i;
                out[idx] = add3(
                    out[idx],
                    mul3(v[idx], self.surface_rayleigh_damping * mass[idx]),
                );
            }
        }
        for p in &self.ports {
            if p.damping > 0.0 {
                let (ia, ib) = (self.endpoint_dof(p.a), self.endpoint_dof(p.b));
                let fd = mul3(sub3(v[ia], v[ib]), p.damping);
                out[ia] = add3(out[ia], fd);
                out[ib] = sub3(out[ib], fd);
            }
        }
        out
    }

    pub(super) fn assemble_midpoint_system(&self, dt: f64) -> SimSolveResult<PhsMidpointSystem> {
        let nb = self.bodies.len();
        let nv = self.surface_spec.rest_positions().len();
        let n_nodes = nb + nv;
        let op = self.surface_spec.operator();
        let area_mass = op.mass();

        let (mut mass, mut free) = (vec![0.0; n_nodes], vec![false; n_nodes]);
        let (mut q0, mut v0, mut f_ext) = (
            vec![[0.0; 3]; n_nodes],
            vec![[0.0; 3]; n_nodes],
            vec![[0.0; 3]; n_nodes],
        );
        for (i, b) in self.bodies.iter().enumerate() {
            (q0[i], v0[i]) = (b.position, b.velocity);
            if b.mass > 0.0 {
                (mass[i], free[i], f_ext[i]) = (b.mass, true, mul3(self.gravity, b.mass));
            }
        }
        for i in 0..nv {
            let idx = nb + i;
            (q0[idx], v0[idx]) = (
                self.surface_state.positions[i],
                self.surface_state.velocities[i],
            );
            let m = self.surface_spec.area_density * area_mass[i];
            let pinned = self.surface_spec.pinned.get(i).copied().unwrap_or(false);
            if !pinned && m > 0.0 {
                (mass[idx], free[idx], f_ext[idx]) = (m, true, mul3(self.gravity, m));
            }
        }

        let surf_disp: Vec<[f64; 3]> = self
            .surface_spec
            .rest_positions()
            .iter()
            .enumerate()
            .map(|(i, rest_p)| sub3(q0[nb + i], *rest_p))
            .collect();
        let mut grad_u0 = vec![[0.0; 3]; n_nodes];
        grad_u0[nb..].copy_from_slice(&self.apply_surface_k(&surf_disp)?);
        for p in &self.ports {
            let (ia, ib) = (self.endpoint_dof(p.a), self.endpoint_dof(p.b));
            let f = mul3(sub3(sub3(q0[ia], q0[ib]), p.rest_offset), p.stiffness);
            grad_u0[ia] = add3(grad_u0[ia], f);
            grad_u0[ib] = sub3(grad_u0[ib], f);
        }

        let mut rhs = vec![[0.0; 3]; n_nodes];
        for i in 0..n_nodes {
            if free[i] {
                rhs[i] = add3(
                    sub3(mul3(v0[i], mass[i]), mul3(grad_u0[i], 0.5 * dt)),
                    mul3(f_ext[i], 0.5 * dt),
                );
            }
        }

        let (ks, kb) = (
            self.surface_spec.stretch_stiffness,
            self.surface_spec.bending_stiffness,
        );
        let mut diag = vec![1.0; n_nodes];
        for i in 0..nb {
            diag[i] = mass[i] + 0.5 * dt * self.bodies[i].damping;
        }
        for i in 0..nv {
            let mut dk = 0.0;
            if ks > 0.0 {
                dk += ks * op.diag_positive()[i];
            }
            if kb > 0.0 {
                dk += kb * op.diag_bilaplacian_scaled()[i];
            }
            let idx = nb + i;
            diag[idx] =
                mass[idx] * (1.0 + 0.5 * dt * self.surface_rayleigh_damping) + 0.25 * dt * dt * dk;
        }
        for p in &self.ports {
            let add_d = 0.5 * dt * p.damping + 0.25 * dt * dt * p.stiffness;
            diag[self.endpoint_dof(p.a)] += add_d;
            diag[self.endpoint_dof(p.b)] += add_d;
        }
        let inv_diag: Vec<f64> = diag
            .iter()
            .enumerate()
            .map(|(i, &d)| if free[i] && d > 1e-18 { 1.0 / d } else { 0.0 })
            .collect();
        Ok(PhsMidpointSystem {
            mass,
            free,
            q0,
            v0,
            f_ext,
            rhs,
            inv_diag,
        })
    }

    pub(super) fn apply_midpoint_a(
        &self,
        dt: f64,
        sys: &PhsMidpointSystem,
        v: &[[f64; 3]],
    ) -> SimSolveResult<Vec<[f64; 3]>> {
        let rv = self.apply_coupled_r(&sys.mass, v);
        let kv = self.apply_coupled_k(v)?;
        let mut out = vec![[0.0; 3]; v.len()];
        for i in 0..v.len() {
            if sys.free[i] {
                out[i] = add3(
                    add3(mul3(v[i], sys.mass[i]), mul3(rv[i], 0.5 * dt)),
                    mul3(kv[i], 0.25 * dt * dt),
                );
            }
        }
        Ok(out)
    }

    pub(super) fn commit_midpoint_velocity(
        &mut self,
        dt: f64,
        h_before: f64,
        sys: &PhsMidpointSystem,
        v_bar: &[[f64; 3]],
        extra_work: f64,
        (iters, converged): (usize, bool),
    ) -> SimSolveResult<EnergyBalanceReport> {
        let nb = self.bodies.len();
        let nv = self.surface_spec.rest_positions().len();
        let r_vbar = self.apply_coupled_r(&sys.mass, v_bar);
        let dissipated = dt
            * v_bar
                .iter()
                .zip(&r_vbar)
                .map(|(&vb, &rv)| dot3(vb, rv))
                .sum::<f64>();
        let external_work = extra_work
            + dt * v_bar
                .iter()
                .zip(&sys.f_ext)
                .map(|(&vb, &fe)| dot3(vb, fe))
                .sum::<f64>();
        for (i, b) in self.bodies.iter_mut().enumerate() {
            if sys.free[i] {
                b.position = add3(sys.q0[i], mul3(v_bar[i], dt));
                b.velocity = sub3(mul3(v_bar[i], 2.0), sys.v0[i]);
            }
        }
        for i in 0..nv {
            let idx = nb + i;
            if sys.free[idx] {
                self.surface_state.positions[i] = add3(sys.q0[idx], mul3(v_bar[idx], dt));
                self.surface_state.velocities[i] = sub3(mul3(v_bar[idx], 2.0), sys.v0[idx]);
            }
        }
        self.surface_state.step = self.surface_state.step.saturating_add(1);
        self.surface_state.time = Time::from_flicks(
            self.surface_state
                .time
                .flicks()
                .saturating_add(self.surface_spec.step_flicks),
        );
        let (h_after, h_rigid_after, h_surface_after, h_ports_after) = self.hamiltonian()?;
        let balance_residual = ((h_after - h_before) + dissipated - external_work).abs();
        Ok(EnergyBalanceReport {
            h_before,
            h_after,
            h_rigid_after,
            h_surface_after,
            h_ports_after,
            dissipated,
            external_work,
            balance_residual,
            cg_iters: iters,
            converged,
        })
    }

    /// Advance the coupled Port-Hamiltonian system by one symplectic Implicit Midpoint tick of
    /// duration `dt > 0`, returning an exact [`EnergyBalanceReport`].
    pub fn step(
        &mut self,
        dt: f64,
        max_cg_iters: usize,
        cg_tol: f64,
    ) -> SimSolveResult<EnergyBalanceReport> {
        self.step_with_preconditioner(dt, max_cg_iters, cg_tol, None)
    }

    /// Advance the coupled Port-Hamiltonian system by one symplectic Implicit Midpoint tick of
    /// duration `dt > 0` using an optional SPD preconditioner `precond` (e.g. built from
    /// [`Self::build_physics_graph`]), automatically falling back to Jacobi if `r · z <= 0`.
    pub fn step_with_preconditioner(
        &mut self,
        dt: f64,
        max_cg_iters: usize,
        cg_tol: f64,
        precond: Option<&dyn SpdOperator>,
    ) -> SimSolveResult<EnergyBalanceReport> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(SimSolveError::InvalidInput(
                "Port-Hamiltonian step dt must be finite and > 0".to_owned(),
            ));
        }
        let (h_before, _, _, _) = self.hamiltonian()?;
        let sys = self.assemble_midpoint_system(dt)?;
        let n_nodes = sys.free.len();

        let mut r_flat = vec![0.0f64; if precond.is_some() { n_nodes * 3 } else { 0 }];
        let mut z_flat = vec![0.0f64; if precond.is_some() { n_nodes * 3 } else { 0 }];
        let mut apply_precond = |r_in: &[[f64; 3]], z_out: &mut [[f64; 3]]| -> f64 {
            if let Some(op_spd) = precond {
                for i in 0..n_nodes {
                    if sys.free[i] {
                        r_flat[i * 3..i * 3 + 3].copy_from_slice(&r_in[i]);
                    } else {
                        r_flat[i * 3..i * 3 + 3].fill(0.0);
                    }
                }
                if op_spd.apply_spd(&r_flat, &mut z_flat).is_ok()
                    && z_flat.iter().all(|v| v.is_finite())
                {
                    let mut rz_p = 0.0f64;
                    for i in 0..n_nodes {
                        if sys.free[i] {
                            let zi = [z_flat[i * 3], z_flat[i * 3 + 1], z_flat[i * 3 + 2]];
                            z_out[i] = zi;
                            rz_p += dot3(r_in[i], zi);
                        } else {
                            z_out[i] = [0.0; 3];
                        }
                    }
                    if rz_p.is_finite() && rz_p > 0.0 {
                        return rz_p;
                    }
                }
            }
            let mut rz_j = 0.0f64;
            for i in 0..n_nodes {
                z_out[i] = if sys.free[i] {
                    mul3(r_in[i], sys.inv_diag[i])
                } else {
                    [0.0; 3]
                };
                rz_j += dot3(r_in[i], z_out[i]);
            }
            rz_j
        };

        let mut v_bar = sys.v0.clone();
        for i in 0..n_nodes {
            if !sys.free[i] {
                v_bar[i] = [0.0; 3];
            }
        }
        let av0 = self.apply_midpoint_a(dt, &sys, &v_bar)?;
        let mut r: Vec<[f64; 3]> = (0..n_nodes)
            .map(|i| {
                if sys.free[i] {
                    sub3(sys.rhs[i], av0[i])
                } else {
                    [0.0; 3]
                }
            })
            .collect();
        let mut z = vec![[0.0; 3]; n_nodes];
        let mut rz = apply_precond(&r, &mut z);
        let mut p = z.clone();
        let rhs_norm = sys.rhs.iter().map(|&bi| dot3(bi, bi)).sum::<f64>().sqrt();
        let tol_abs = cg_tol * rhs_norm.max(1.0);
        let mut iters = 0usize;

        while iters < max_cg_iters {
            let r_norm = r.iter().map(|&ri| dot3(ri, ri)).sum::<f64>().sqrt();
            if r_norm <= tol_abs {
                break;
            }
            let ap = self.apply_midpoint_a(dt, &sys, &p)?;
            let pap: f64 = p.iter().zip(&ap).map(|(&pi, &api)| dot3(pi, api)).sum();
            if !(pap > 1e-28 && pap.is_finite()) {
                break;
            }
            let alpha = rz / pap;
            for i in 0..n_nodes {
                if sys.free[i] {
                    v_bar[i] = add3(v_bar[i], mul3(p[i], alpha));
                    r[i] = sub3(r[i], mul3(ap[i], alpha));
                }
            }
            let rz_new = apply_precond(&r, &mut z);
            iters += 1;
            let beta = if rz.abs() > 1e-30 { rz_new / rz } else { 0.0 };
            for i in 0..n_nodes {
                if sys.free[i] {
                    p[i] = add3(z[i], mul3(p[i], beta));
                }
            }
            rz = rz_new;
        }
        let r_norm = r.iter().map(|&ri| dot3(ri, ri)).sum::<f64>().sqrt();
        self.commit_midpoint_velocity(dt, h_before, &sys, &v_bar, 0.0, (iters, r_norm <= tol_abs))
    }
}

pub(super) struct PhsMidpointSystem {
    mass: Vec<f64>,
    pub(super) free: Vec<bool>,
    q0: Vec<[f64; 3]>,
    v0: Vec<[f64; 3]>,
    f_ext: Vec<[f64; 3]>,
    pub(super) rhs: Vec<[f64; 3]>,
    pub(super) inv_diag: Vec<f64>,
}

/// Evaluate a Flicks-indexed [`gauge_spacetime::physics::ControlAnnotation`] over the step interval
/// `[t_flicks, t_flicks + dt_flicks)` using exact `Impulse` ($\bar{u}=I_k/\Delta t$), `StepZoh`,
/// `Linear`, Fritsch–Carlson `Pchip`, Kim–Kim–Shin (1995) `Se3LieSpline`, cubic `Bezier`, or
/// Flash–Hogan `MinimumJerk` interpolation.
pub fn evaluate_annotation_at_flicks(
    ann: &gauge_spacetime::physics::ControlAnnotation,
    t_flicks: i64,
    dt_flicks: i64,
) -> Option<EvaluatedAnnotation> {
    use gauge_spacetime::physics::{AnnotationInterpolation as Interp, AnnotationValue as Val};
    use gauge_spacetime::time::FLICKS_PER_SECOND;

    let dt_f = dt_flicks.max(1);
    let dt_sec = (dt_f as f64) / (FLICKS_PER_SECOND as f64);

    if ann.interpolation == Interp::Impulse {
        let t_end = t_flicks.saturating_add(dt_f);
        match &ann.value {
            Val::Scalar(v) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end)
                    .then_some(EvaluatedAnnotation::Scalar(*v / dt_sec));
            }
            Val::Vec(vs) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end)
                    .then(|| EvaluatedAnnotation::Vec(vs.iter().map(|&v| v / dt_sec).collect()));
            }
            Val::Map(m) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end).then(|| {
                    EvaluatedAnnotation::Map(
                        m.iter().map(|(k, &v)| (k.clone(), v / dt_sec)).collect(),
                    )
                });
            }
            Val::Curve(pts) => {
                let mut acc: Vec<f64> = Vec::new();
                let mut hit = false;
                for (kt, kv) in pts {
                    if *kt >= t_flicks && *kt < t_end {
                        hit = true;
                        if acc.len() < kv.len() {
                            acc.resize(kv.len(), 0.0);
                        }
                        for (dst, &v) in acc.iter_mut().zip(kv) {
                            *dst += v / dt_sec;
                        }
                    }
                }
                return hit.then_some(EvaluatedAnnotation::Vec(acc));
            }
            Val::Se3Spline(pts) => {
                for (kt, p) in pts {
                    if *kt >= t_flicks && *kt < t_end {
                        return Some(EvaluatedAnnotation::Se3 {
                            pose: *p,
                            body_twist: [0.0; 6],
                        });
                    }
                }
                return None;
            }
            Val::Bool(b) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end)
                    .then_some(EvaluatedAnnotation::Bool(*b));
            }
            Val::Symbol(s) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end)
                    .then(|| EvaluatedAnnotation::Symbol(s.clone()));
            }
            Val::Color(rgba) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end)
                    .then(|| EvaluatedAnnotation::Color(rgba.map(|v| v / dt_sec)));
            }
            Val::BezierCurve(keys) => {
                let mut acc: Vec<f64> = Vec::new();
                let mut hit = false;
                for k in keys {
                    if k.t_flicks >= t_flicks && k.t_flicks < t_end {
                        hit = true;
                        if acc.len() < k.values.len() {
                            acc.resize(k.values.len(), 0.0);
                        }
                        for (dst, &v) in acc.iter_mut().zip(&k.values) {
                            *dst += v / dt_sec;
                        }
                    }
                }
                return hit.then_some(EvaluatedAnnotation::Vec(acc));
            }
        }
    }

    if t_flicks < ann.t_flicks {
        return None;
    }
    if let Some(dur) = ann.duration_flicks
        && t_flicks > ann.t_flicks.saturating_add(dur)
    {
        return None;
    }

    match &ann.value {
        Val::Scalar(v) => Some(EvaluatedAnnotation::Scalar(*v)),
        Val::Vec(vs) => Some(EvaluatedAnnotation::Vec(vs.clone())),
        Val::Map(m) => Some(EvaluatedAnnotation::Map(m.clone())),
        Val::Bool(b) => Some(EvaluatedAnnotation::Bool(*b)),
        Val::Symbol(s) => Some(EvaluatedAnnotation::Symbol(s.clone())),
        Val::Color(rgba) => Some(EvaluatedAnnotation::Color(*rgba)),
        Val::Curve(pts) => (!pts.is_empty())
            .then(|| EvaluatedAnnotation::Vec(eval_curve_at(pts, t_flicks, ann.interpolation))),
        Val::BezierCurve(keys) => (!keys.is_empty()).then(|| {
            EvaluatedAnnotation::Vec(eval_bezier_curve_at(keys, t_flicks, ann.interpolation))
        }),
        Val::Se3Spline(pts) => (!pts.is_empty()).then(|| {
            let (pose, body_twist) = eval_se3_spline_at(pts, t_flicks, dt_f, ann.interpolation);
            EvaluatedAnnotation::Se3 { pose, body_twist }
        }),
    }
}

/// Flash–Hogan (1985) minimum-jerk quintic $s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$ on $[0, 1]$.
#[inline]
pub fn minimum_jerk_ease(tau: f64) -> f64 {
    let t = tau.clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    t3 * (10.0 + t * (-15.0 + 6.0 * t))
}

/// Evaluate a normalized monotonic cubic Bézier easing curve $(0,0) \to (x_1,y_1) \to (x_2,y_2) \to (1,1)$
/// at horizontal progress `x` in $[0, 1]$ using bracketed Newton–Raphson inversion.
pub fn solve_cubic_bezier_easing(x1: f64, y1: f64, x2: f64, y2: f64, x: f64) -> f64 {
    let target = x.clamp(0.0, 1.0);
    if target <= 0.0 {
        return 0.0;
    }
    if target >= 1.0 {
        return 1.0;
    }
    let cx1 = x1.clamp(0.0, 1.0);
    let cx2 = x2.clamp(0.0, 1.0);
    let cx = 3.0 * cx1;
    let bx = 3.0 * (cx2 - cx1) - cx;
    let ax = 1.0 - cx - bx;
    let cy = 3.0 * y1;
    let by = 3.0 * (y2 - y1) - cy;
    let ay = 1.0 - cy - by;

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut u = target;
    for _ in 0..16 {
        let xu = ((ax * u + bx) * u + cx) * u;
        let err = xu - target;
        if err.abs() < 1e-12 {
            break;
        }
        if err < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let dx = (3.0 * ax * u + 2.0 * bx) * u + cx;
        let next = if dx.abs() > 1e-9 {
            u - err / dx
        } else {
            0.5 * (lo + hi)
        };
        u = if next > lo && next < hi {
            next
        } else {
            0.5 * (lo + hi)
        };
    }
    ((ay * u + by) * u + cy) * u
}

fn eval_bezier_curve_at(
    keys: &[gauge_spacetime::physics::BezierAnnotationKey],
    t_flicks: i64,
    interp: gauge_spacetime::physics::AnnotationInterpolation,
) -> Vec<f64> {
    use gauge_spacetime::physics::AnnotationInterpolation as Interp;

    if keys.len() == 1 || t_flicks <= keys[0].t_flicks {
        return keys[0].values.clone();
    }
    let last = keys.len() - 1;
    if t_flicks >= keys[last].t_flicks {
        return keys[last].values.clone();
    }
    let k = keys
        .partition_point(|k| k.t_flicks <= t_flicks)
        .saturating_sub(1)
        .min(last - 1);
    if interp == Interp::StepZoh || keys[k + 1].t_flicks <= keys[k].t_flicks {
        return keys[k].values.clone();
    }
    let s = ((t_flicks - keys[k].t_flicks) as f64
        / (keys[k + 1].t_flicks - keys[k].t_flicks) as f64)
        .clamp(0.0, 1.0);
    let w = match interp {
        Interp::Linear => s,
        Interp::MinimumJerk => minimum_jerk_ease(s),
        _ => solve_cubic_bezier_easing(
            keys[k].out_tangent[0],
            keys[k].out_tangent[1],
            keys[k + 1].in_tangent[0],
            keys[k + 1].in_tangent[1],
            s,
        ),
    };
    let dim = keys[k].values.len().max(keys[k + 1].values.len());
    (0..dim)
        .map(|c| {
            let y0 = keys[k].values.get(c).copied().unwrap_or(0.0);
            let y1 = keys[k + 1].values.get(c).copied().unwrap_or(0.0);
            y0 + (y1 - y0) * w
        })
        .collect()
}

fn eval_curve_at(
    pts: &[(i64, Vec<f64>)],
    t_flicks: i64,
    interp: gauge_spacetime::physics::AnnotationInterpolation,
) -> Vec<f64> {
    use gauge_spacetime::physics::AnnotationInterpolation as Interp;

    if pts.len() == 1 || t_flicks <= pts[0].0 {
        return pts[0].1.clone();
    }
    let last = pts.len() - 1;
    if t_flicks >= pts[last].0 {
        return pts[last].1.clone();
    }
    let k = pts
        .partition_point(|(kt, _)| *kt <= t_flicks)
        .saturating_sub(1)
        .min(last - 1);
    if interp == Interp::StepZoh || pts[k + 1].0 <= pts[k].0 {
        return pts[k].1.clone();
    }
    let t0 = pts[k].0 as f64;
    let h = pts[k + 1].0 as f64 - t0;
    let s = ((t_flicks as f64 - t0) / h).clamp(0.0, 1.0);
    let dim = pts[k].1.len().max(pts[k + 1].1.len());
    let get = |i: usize, c: usize| pts[i].1.get(c).copied().unwrap_or(0.0);

    if interp == Interp::MinimumJerk || interp == Interp::Bezier {
        let w = if interp == Interp::MinimumJerk {
            minimum_jerk_ease(s)
        } else {
            solve_cubic_bezier_easing(0.42, 0.0, 0.58, 1.0, s)
        };
        return (0..dim)
            .map(|c| get(k, c) + (get(k + 1, c) - get(k, c)) * w)
            .collect();
    }
    if interp != Interp::Pchip || pts.len() < 2 {
        return (0..dim)
            .map(|c| get(k, c) + (get(k + 1, c) - get(k, c)) * s)
            .collect();
    }

    let h00 = (2.0 * s - 3.0) * s * s + 1.0;
    let h10 = ((s - 2.0) * s + 1.0) * s;
    let h01 = (-2.0 * s + 3.0) * s * s;
    let h11 = (s - 1.0) * s * s;
    let sec = |a: usize, b: usize, c: usize| -> (f64, f64) {
        let dt_raw = pts[b].0 - pts[a].0;
        if dt_raw <= 0 {
            return (0.0, 0.0);
        }
        let dt = dt_raw as f64;
        (dt, (get(b, c) - get(a, c)) / dt)
    };
    let slope_at = |i: usize, c: usize| -> f64 {
        if i == 0 {
            let (h0, d0) = sec(0, 1, c);
            if h0 <= 0.0 || pts.len() == 2 {
                return d0;
            }
            let (h1, d1) = sec(1, 2, c);
            if h1 <= 0.0 {
                return d0;
            }
            return clamp_pchip_endpoint(((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1), d0, d1);
        }
        if i == last {
            let (hm1, dm1) = sec(last - 1, last, c);
            if hm1 <= 0.0 || pts.len() == 2 {
                return dm1;
            }
            let (hm2, dm2) = sec(last - 2, last - 1, c);
            if hm2 <= 0.0 {
                return dm1;
            }
            return clamp_pchip_endpoint(
                ((2.0 * hm1 + hm2) * dm1 - hm1 * dm2) / (hm1 + hm2),
                dm1,
                dm2,
            );
        }
        let (hl, dl) = sec(i - 1, i, c);
        let (hr, dr) = sec(i, i + 1, c);
        if hl <= 0.0 || hr <= 0.0 || dl == 0.0 || dr == 0.0 || dl.signum() != dr.signum() {
            return 0.0;
        }
        let (w1, w2) = (2.0 * hr + hl, hr + 2.0 * hl);
        (w1 + w2) / (w1 / dl + w2 / dr)
    };
    (0..dim)
        .map(|c| {
            h00 * get(k, c)
                + h10 * h * slope_at(k, c)
                + h01 * get(k + 1, c)
                + h11 * h * slope_at(k + 1, c)
        })
        .collect()
}

fn clamp_pchip_endpoint(m: f64, d_end: f64, d_adj: f64) -> f64 {
    if d_end == 0.0 || m.signum() != d_end.signum() {
        0.0
    } else if d_end.signum() != d_adj.signum() && m.abs() > 3.0 * d_end.abs() {
        3.0 * d_end
    } else {
        m
    }
}

fn eval_se3_spline_at(
    pts: &[(i64, gauge_geom::lie::Se3)],
    t_flicks: i64,
    dt_flicks: i64,
    interp: gauge_spacetime::physics::AnnotationInterpolation,
) -> (gauge_geom::lie::Se3, [f64; 6]) {
    use gauge_geom::lie::{Se3, Twist};
    use gauge_spacetime::physics::AnnotationInterpolation as Interp;
    use gauge_spacetime::time::FLICKS_PER_SECOND;

    let scale_tw = |t: Twist, s: f64| Twist::new(t.omega.map(|x| x * s), t.v.map(|x| x * s));
    let add_tw = |a: Twist, b: Twist| {
        Twist::new(
            [
                a.omega[0] + b.omega[0],
                a.omega[1] + b.omega[1],
                a.omega[2] + b.omega[2],
            ],
            [a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2]],
        )
    };
    let last = pts.len() - 1;
    let seg_vel = |a: usize, b: usize| -> Twist {
        let dt_raw = pts[b].0 - pts[a].0;
        if dt_raw <= 0 {
            return Twist::ZERO;
        }
        scale_tw(
            pts[a].1.inverse().compose(&pts[b].1).log(),
            1.0 / dt_raw as f64,
        )
    };
    let node_vel = |i: usize| -> Twist {
        if pts.len() < 2 {
            return Twist::ZERO;
        }
        if i == 0 {
            return seg_vel(0, 1);
        }
        if i == last {
            return seg_vel(last - 1, last);
        }
        let (dt_l, dt_r) = (
            (pts[i].0 - pts[i - 1].0) as f64,
            (pts[i + 1].0 - pts[i].0) as f64,
        );
        if dt_l <= 0.0 || dt_r <= 0.0 {
            return Twist::ZERO;
        }
        let d = dt_l + dt_r;
        add_tw(
            scale_tw(seg_vel(i - 1, i), dt_r / d),
            scale_tw(seg_vel(i, i + 1), dt_l / d),
        )
    };
    let sample_pose = |tau: f64| -> Se3 {
        if pts.len() == 1 || tau <= pts[0].0 as f64 {
            return pts[0].1;
        }
        if tau >= pts[last].0 as f64 {
            return pts[last].1;
        }
        let mut k = 0usize;
        while k + 1 < last && (pts[k + 1].0 as f64) <= tau {
            k += 1;
        }
        if interp == Interp::StepZoh || pts[k + 1].0 <= pts[k].0 {
            return pts[k].1;
        }
        let dt_seg = (pts[k + 1].0 - pts[k].0) as f64;
        let u = ((tau - pts[k].0 as f64) / dt_seg).clamp(0.0, 1.0);
        let rel = pts[k].1.inverse().compose(&pts[k + 1].1);
        if interp == Interp::MinimumJerk {
            return pts[k]
                .1
                .compose(&Se3::exp(scale_tw(rel.log(), minimum_jerk_ease(u))));
        }
        if interp == Interp::Bezier {
            let u_bez = solve_cubic_bezier_easing(0.42, 0.0, 0.58, 1.0, u);
            return pts[k].1.compose(&Se3::exp(scale_tw(rel.log(), u_bez)));
        }
        if interp == Interp::Linear || pts.len() == 2 {
            return pts[k].1.compose(&Se3::exp(scale_tw(rel.log(), u)));
        }
        let alpha1 = scale_tw(node_vel(k), dt_seg / 3.0);
        let alpha3 = scale_tw(node_vel(k + 1), dt_seg / 3.0);
        let alpha2 = Se3::exp(scale_tw(alpha1, -1.0))
            .compose(&rel)
            .compose(&Se3::exp(scale_tw(alpha3, -1.0)))
            .log();
        let (u2, u3) = (u * u, u * u * u);
        pts[k]
            .1
            .compose(&Se3::exp(scale_tw(alpha1, 1.0 - (1.0 - u).powi(3))))
            .compose(&Se3::exp(scale_tw(alpha2, 3.0 * u2 - 2.0 * u3)))
            .compose(&Se3::exp(scale_tw(alpha3, u3)))
    };

    let t_f = t_flicks as f64;
    let pose = sample_pose(t_f);
    let h_f = (dt_flicks.max(1) as f64 * 0.25).max(1.0);
    let xi = if t_f + h_f <= pts[last].0 as f64 {
        pose.inverse().compose(&sample_pose(t_f + h_f)).log()
    } else if t_f - h_f >= pts[0].0 as f64 {
        sample_pose(t_f - h_f).inverse().compose(&pose).log()
    } else {
        Twist::ZERO
    };
    let inv_dt = 1.0 / (h_f / FLICKS_PER_SECOND as f64).max(1e-12);
    let body_twist = [
        xi.omega[0] * inv_dt,
        xi.omega[1] * inv_dt,
        xi.omega[2] * inv_dt,
        xi.v[0] * inv_dt,
        xi.v[1] * inv_dt,
        xi.v[2] * inv_dt,
    ];
    (pose, body_twist)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{
        MinresConfig, PhysicsAccelerator, SolverBackendKind, SolverDescriptor, ZeroModelAccelerator,
    };
    use crate::world::DEFAULT_STEP_FLICKS;

    fn make_stiff_coupled_world() -> CoupledPhsWorld {
        let side = 6usize;
        let spacing = 0.2f64;
        let mut rest = Vec::with_capacity(side * side);
        for r in 0..side {
            for c in 0..side {
                rest.push([c as f64 * spacing, 0.0, r as f64 * spacing]);
            }
        }
        let mut tris = Vec::new();
        for r in 0..side - 1 {
            for c in 0..side - 1 {
                let a = (r * side + c) as u32;
                let b = a + 1;
                let d = a + side as u32;
                let e = d + 1;
                tris.push([a, b, e]);
                tris.push([a, e, d]);
            }
        }
        let mut spec = SurfaceMeshSpec::try_new(rest.clone(), tris, DEFAULT_STEP_FLICKS).unwrap();
        spec.stretch_stiffness = 1.0e4;
        spec.bending_stiffness = 0.0;
        spec.area_density = 1.0;
        spec.gravity = [0.0; 3];
        spec.pinned[0] = true;

        let mut state = spec.initial_state();
        for (i, v) in state.velocities.iter_mut().enumerate() {
            if !spec.pinned[i] {
                *v = [0.0, -0.5 * ((i as f64) * 0.3).sin(), 0.2];
            }
        }
        let bodies = vec![
            PhsRigidBody {
                position: [0.5, 0.3, 0.5],
                velocity: [0.2, -0.8, 0.1],
                mass: 2.0,
                damping: 0.0,
            },
            PhsRigidBody {
                position: [0.9, 0.3, 0.9],
                velocity: [-0.3, 0.6, -0.2],
                mass: 1.5,
                damping: 0.0,
            },
        ];
        let ports = vec![
            CouplingPort {
                a: PortEndpoint::RigidBody(0),
                b: PortEndpoint::SurfaceVertex(2 * side + 2),
                rest_offset: sub3(bodies[0].position, rest[2 * side + 2]),
                stiffness: 1.0e5,
                damping: 0.0,
            },
            CouplingPort {
                a: PortEndpoint::RigidBody(1),
                b: PortEndpoint::SurfaceVertex(4 * side + 4),
                rest_offset: sub3(bodies[1].position, rest[4 * side + 4]),
                stiffness: 1.0e5,
                damping: 0.0,
            },
        ];
        CoupledPhsWorld::new(bodies, spec, state, ports).unwrap()
    }

    #[test]
    fn coupled_phs_spd_pcg_conserves_energy_and_cuts_iterations() {
        let dt = 1.0 / 60.0;
        let max_iters = 400;
        let tol = 1e-12;

        let mut world_jac = make_stiff_coupled_world();
        let mut world_ssor = world_jac.clone();

        let rep_jac = world_jac.step(dt, max_iters, tol).unwrap();
        assert!(rep_jac.converged, "Jacobi PCG failed to converge");

        let graph = world_ssor.build_physics_graph(dt);
        assert_eq!(graph.num_nodes, 2 + 36);
        assert_eq!(graph.node_kind[0], PhysicsNodeKind::RigidLinear);
        assert_eq!(graph.node_kind[2], PhysicsNodeKind::Deformable);
        assert!(graph
            .edges
            .iter()
            .any(|e| e.kind == PhysicsCouplingKind::Coupling));
        assert!(graph
            .edges
            .iter()
            .any(|e| e.kind == PhysicsCouplingKind::Elastic));

        // Symmetric Gauss-Seidel (SSOR) SPD preconditioner built directly from PhysicsGraph.
        struct GraphSsorSpd {
            n: usize,
            free: Vec<bool>,
            diag: Vec<f64>,
            adj: Vec<Vec<(usize, f64)>>,
        }
        impl SpdOperator for GraphSsorSpd {
            fn apply_spd(&self, r: &[f64], z: &mut [f64]) -> SimSolveResult<()> {
                let mut y = vec![0.0f64; self.n * 3];
                for i in 0..self.n {
                    if !self.free[i] {
                        continue;
                    }
                    let inv = 1.0 / self.diag[i];
                    for c in 0..3 {
                        let mut s = r[i * 3 + c];
                        for &(j, k) in &self.adj[i] {
                            if j < i && self.free[j] {
                                s += k * y[j * 3 + c];
                            }
                        }
                        y[i * 3 + c] = s * inv;
                    }
                }
                z.fill(0.0);
                for i in (0..self.n).rev() {
                    if !self.free[i] {
                        continue;
                    }
                    let inv = 1.0 / self.diag[i];
                    for c in 0..3 {
                        let mut s = self.diag[i] * y[i * 3 + c];
                        for &(j, k) in &self.adj[i] {
                            if j > i && self.free[j] {
                                s += k * z[j * 3 + c];
                            }
                        }
                        z[i * 3 + c] = s * inv;
                    }
                }
                Ok(())
            }
        }
        let mut adj = vec![Vec::new(); graph.num_nodes];
        for e in &graph.edges {
            let (u, v, k) = (e.src as usize, e.dst as usize, f64::from(e.stiffness));
            adj[u].push((v, k));
            adj[v].push((u, k));
        }
        let op = GraphSsorSpd {
            n: graph.num_nodes,
            free: graph.free_mask.clone(),
            diag: graph
                .d_phys
                .iter()
                .map(|d| f64::from(d[0]).max(1e-12))
                .collect(),
            adj,
        };

        let rep_spd = world_ssor
            .step_with_preconditioner(dt, max_iters, tol, Some(&op))
            .unwrap();
        assert!(rep_spd.converged, "SSOR SPD-PCG failed to converge");
        assert!(
            rep_spd.balance_residual < 1e-11,
            "SPD-PCG broke symplectic energy conservation: |dH| = {:.3e}",
            rep_spd.balance_residual
        );
        assert!(
            rep_spd.cg_iters < rep_jac.cg_iters,
            "SPD-PCG ({} iters) must beat Jacobi PCG ({} iters)",
            rep_spd.cg_iters,
            rep_jac.cg_iters
        );
    }

    #[test]
    fn coupled_phs_monolithic_fsi_minres_converges_and_respects_saddle_preconditioner() {
        struct MockSaddleAccel;
        impl PhysicsAccelerator for MockSaddleAccel {
            fn descriptor(&self) -> SolverDescriptor {
                SolverDescriptor {
                    id: "test.saddle.geode0006".into(),
                    name: "MockSaddleGeode0006".into(),
                    kind: SolverBackendKind::EmbeddedAccelerator,
                    deterministic: true,
                    version: "0006".into(),
                }
            }
            fn build_deflation_basis(
                &self,
                op: &crate::accel::DimensionlessOperatorSpec,
                v_null: &[Vec<f64>],
            ) -> Option<SimSolveResult<crate::accel::DeflationBasis>> {
                let col: Vec<f64> = (0..op.n).map(|i| 1.0 + 0.05 * (i as f64)).collect();
                Some(crate::accel::DeflationBasis::from_raw_columns(
                    op,
                    &[col],
                    v_null,
                    1,
                    2.0 / 3.0,
                ))
            }
        }

        let mut world = make_stiff_coupled_world();
        // Light solid body (low mass => strong added-mass coupling).
        world.bodies[0].mass = 0.05;
        let dual_graph = PhysicsGraph {
            num_nodes: 2,
            node_kind: vec![PhysicsNodeKind::ScalarField; 2],
            free_mask: vec![true; 2],
            d_phys: vec![
                [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            d_phys6: None,
            d_mass: None,
            d_ext: None,
            stiff_ratio: vec![1.0; 2],
            edges: vec![PhysicsEdge::new(
                [0, 1],
                1.0,
                1.0,
                [1.0, 0.0, 0.0],
                0.0,
                PhysicsCouplingKind::ScalarFlux,
                1.0,
            )],
            rigid_pairs: None,
            d_rigid6: None,
            node_pos: None,
            nullspace_zero_mean: None,
            dof_layout_6dof: false,
        };
        let fsi = MonolithicFsiCoupling {
            dual_graph,
            b_entries: vec![(0, 0, [0.0, 1.5, 0.0]), (1, 1, [0.5, -1.0, 0.0])],
            dual_rhs: vec![0.25, -0.15],
            dual_diag_c: vec![0.5, 0.5],
        };
        let cfg = MinresConfig {
            max_iters: 400,
            rel_tol: 1e-10,
        };
        let mut world_zm = world.clone();
        let (e_zm, rep_zm, p_zm) = world_zm
            .step_monolithic_fsi(1.0 / 60.0, &fsi, &ZeroModelAccelerator, cfg)
            .unwrap();
        assert!(rep_zm.converged && rep_zm.fallback_used);
        assert!(e_zm.balance_residual < 1e-8);

        for wrong in crate::accel::wrong::EACH {
            let (_, rep, p) = world
                .clone()
                .step_monolithic_fsi(1.0 / 60.0, &fsi, &wrong, cfg)
                .unwrap();
            assert!(rep.converged, "{wrong:?}: {rep:?}");
            for (a, b) in p_zm.iter().zip(&p) {
                assert!((a - b).abs() < 1e-6, "{wrong:?}: {b} for {a}");
            }
        }

        let (e_acc, rep_acc, p_acc) = world
            .step_monolithic_fsi(1.0 / 60.0, &fsi, &MockSaddleAccel, cfg)
            .unwrap();
        assert!(rep_acc.converged && !rep_acc.fallback_used);
        assert!(
            rep_acc.dirac_schur_used,
            "active GEODE 0006 accelerator should execute Skew-Dirac GMRES path"
        );
        assert!(e_acc.balance_residual < 1e-8);
        assert!(rep_acc.pressure_norm > 1e-4);
        for (a, b) in p_zm.iter().zip(&p_acc) {
            assert!((a - b).abs() < 1e-6, "MINRES pressure mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn coupled_phs_step_dirac_schur_conserves_energy_zero_shot() {
        let mut world_ds = make_stiff_coupled_world();
        let mut world_ref = world_ds.clone();
        let dt = 1.0 / 60.0;
        let rep_ref = world_ref.step(dt, 400, 1e-12).unwrap();
        let (rep_ds, ds) = world_ds
            .step_dirac_schur(
                dt,
                &ZeroModelAccelerator,
                crate::accel::DiracSchurConfig::default(),
                400,
                1e-12,
            )
            .unwrap();
        assert!(rep_ds.converged);
        assert!(ds.basis_rank > 0);
        assert!(
            rep_ds.balance_residual < 1e-10,
            "Dirac-Schur PHS step broke energy conservation: |dH|={:.3e}",
            rep_ds.balance_residual
        );
        for (a, b) in world_ds.bodies.iter().zip(&world_ref.bodies) {
            for c in 0..3 {
                assert!(
                    (a.position[c] - b.position[c]).abs() < 1e-8,
                    "Dirac-Schur body position mismatch: {} vs {}",
                    a.position[c],
                    b.position[c]
                );
            }
        }
        assert!((rep_ds.h_after - rep_ref.h_after).abs() < 1e-9);
    }
}
