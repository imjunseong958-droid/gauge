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

use crate::surface::{SurfaceMeshSpec, SurfaceState};
use kerf_model::Time;
use kerf_oracle::{OracleError, OracleResult};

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
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl CoupledPhsWorld {
    pub fn new(
        bodies: Vec<PhsRigidBody>,
        surface_spec: SurfaceMeshSpec,
        surface_state: SurfaceState,
        ports: Vec<CouplingPort>,
    ) -> OracleResult<Self> {
        surface_spec.validate()?;
        if surface_state.positions.len() != surface_spec.rest_positions().len()
            || surface_state.velocities.len() != surface_spec.rest_positions().len()
        {
            return Err(OracleError::InvalidInput(
                "surface_state length mismatch with surface_spec".to_owned(),
            ));
        }
        let nb = bodies.len();
        let nv = surface_spec.rest_positions().len();
        for p in &ports {
            if !(p.stiffness.is_finite() && p.stiffness >= 0.0)
                || !(p.damping.is_finite() && p.damping >= 0.0)
            {
                return Err(OracleError::InvalidInput(
                    "port stiffness and damping must be finite and >= 0".to_owned(),
                ));
            }
            for ep in [p.a, p.b] {
                match ep {
                    PortEndpoint::RigidBody(i) if i >= nb => {
                        return Err(OracleError::InvalidInput(format!(
                            "port references rigid body {i} out of {nb}"
                        )));
                    }
                    PortEndpoint::SurfaceVertex(v) if v >= nv => {
                        return Err(OracleError::InvalidInput(format!(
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
    pub fn hamiltonian(&self) -> OracleResult<(f64, f64, f64, f64)> {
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
                        .map_err(|e| OracleError::Backend(e.to_string()))?;
            }
            if kb > 0.0 {
                h_surface_pe += kb
                    * op.energy_bilaplacian_scaled(&disp)
                        .map_err(|e| OracleError::Backend(e.to_string()))?;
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

    /// Advance the coupled Port-Hamiltonian system by one symplectic Implicit Midpoint tick of
    /// duration `dt > 0`, returning an exact [`EnergyBalanceReport`].
    pub fn step(
        &mut self,
        dt: f64,
        max_cg_iters: usize,
        cg_tol: f64,
    ) -> OracleResult<EnergyBalanceReport> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(OracleError::InvalidInput(
                "Port-Hamiltonian step dt must be finite and > 0".to_owned(),
            ));
        }
        let (h_before, _, _, _) = self.hamiltonian()?;

        let nb = self.bodies.len();
        let nv = self.surface_spec.rest_positions().len();
        let n_nodes = nb + nv;
        let op = self.surface_spec.operator();
        let area_mass = op.mass();

        // Build per-node masses, free masks, positions, and velocities.
        let mut mass = vec![0.0; n_nodes];
        let mut free = vec![false; n_nodes];
        let mut q0 = vec![[0.0; 3]; n_nodes];
        let mut v0 = vec![[0.0; 3]; n_nodes];
        let mut f_ext = vec![[0.0; 3]; n_nodes];

        for (i, b) in self.bodies.iter().enumerate() {
            q0[i] = b.position;
            v0[i] = b.velocity;
            if b.mass > 0.0 {
                mass[i] = b.mass;
                free[i] = true;
                f_ext[i] = mul3(self.gravity, b.mass);
            }
        }
        for i in 0..nv {
            let idx = nb + i;
            q0[idx] = self.surface_state.positions[i];
            v0[idx] = self.surface_state.velocities[i];
            let m = self.surface_spec.area_density * area_mass[i];
            let pinned = self.surface_spec.pinned.get(i).copied().unwrap_or(false);
            if !pinned && m > 0.0 {
                mass[idx] = m;
                free[idx] = true;
                f_ext[idx] = mul3(self.gravity, m);
            }
        }

        // Helper: apply DEC surface stiffness K_S * x_S to a slice of nv 3D vectors.
        let ks = self.surface_spec.stretch_stiffness;
        let kb = self.surface_spec.bending_stiffness;
        let apply_surface_k = |xs: &[[f64; 3]]| -> OracleResult<Vec<[f64; 3]>> {
            let mut out = vec![[0.0; 3]; nv];
            for axis in 0..3 {
                let comp: Vec<f64> = xs.iter().map(|p| p[axis]).collect();
                let mut kx = vec![0.0; nv];
                if ks > 0.0 {
                    let mut lx = vec![0.0; nv];
                    op.apply_positive(&comp, &mut lx)
                        .map_err(|e| OracleError::Backend(e.to_string()))?;
                    for i in 0..nv {
                        kx[i] += ks * lx[i];
                    }
                }
                if kb > 0.0 {
                    let mut scratch = vec![0.0; nv];
                    let mut bx = vec![0.0; nv];
                    op.apply_bilaplacian_scaled(&comp, &mut scratch, &mut bx)
                        .map_err(|e| OracleError::Backend(e.to_string()))?;
                    for i in 0..nv {
                        kx[i] += kb * bx[i];
                    }
                }
                for i in 0..nv {
                    out[i][axis] = kx[i];
                }
            }
            Ok(out)
        };

        // Helper: apply linear coupled stiffness K_coupled * v (for midpoint velocity / Hessian).
        let apply_k_vel = |u: &[[f64; 3]]| -> OracleResult<Vec<[f64; 3]>> {
            let mut out = vec![[0.0; 3]; n_nodes];
            let surf_k = apply_surface_k(&u[nb..])?;
            out[nb..].copy_from_slice(&surf_k);

            for p in &self.ports {
                let ia = self.endpoint_dof(p.a);
                let ib = self.endpoint_dof(p.b);
                let f = mul3(sub3(u[ia], u[ib]), p.stiffness);
                out[ia] = add3(out[ia], f);
                out[ib] = sub3(out[ib], f);
            }
            Ok(out)
        };

        // Helper: apply Rayleigh dissipation R * v.
        let apply_r = |v: &[[f64; 3]]| -> Vec<[f64; 3]> {
            let mut out = vec![[0.0; 3]; n_nodes];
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
                    let ia = self.endpoint_dof(p.a);
                    let ib = self.endpoint_dof(p.b);
                    let dv = sub3(v[ia], v[ib]);
                    let fd = mul3(dv, p.damping);
                    out[ia] = add3(out[ia], fd);
                    out[ib] = sub3(out[ib], fd);
                }
            }
            out
        };

        // Exact initial gradient grad U(q^n) = K_S (q_S^n - X_0) + sum_p k_p (q_a^n - q_b^n - l_p).
        let surf_disp: Vec<[f64; 3]> = self
            .surface_spec
            .rest_positions()
            .iter()
            .enumerate()
            .map(|(i, rest_p)| sub3(q0[nb + i], *rest_p))
            .collect();
        let mut grad_u0 = vec![[0.0; 3]; n_nodes];
        let surf_grad = apply_surface_k(&surf_disp)?;
        grad_u0[nb..].copy_from_slice(&surf_grad);
        for p in &self.ports {
            let ia = self.endpoint_dof(p.a);
            let ib = self.endpoint_dof(p.b);
            let disp = sub3(sub3(q0[ia], q0[ib]), p.rest_offset);
            let f = mul3(disp, p.stiffness);
            grad_u0[ia] = add3(grad_u0[ia], f);
            grad_u0[ib] = sub3(grad_u0[ib], f);
        }

        // Right-hand side: b = M v^n - (h/2) grad U(q^n) + (h/2) f_ext, zero on pinned DOFs.
        let mut rhs = vec![[0.0; 3]; n_nodes];
        for i in 0..n_nodes {
            if free[i] {
                rhs[i] = add3(
                    sub3(mul3(v0[i], mass[i]), mul3(grad_u0[i], 0.5 * dt)),
                    mul3(f_ext[i], 0.5 * dt),
                );
            }
        }

        // Build Jacobi diagonal preconditioner for A = M + (h/2) R + (h^2/4) K_coupled.
        let mut diag = vec![1.0; n_nodes];
        let surf_diag_k = {
            let mut dk = vec![0.0; nv];
            if ks > 0.0 {
                let dpos = op.diag_positive();
                for i in 0..nv {
                    dk[i] += ks * dpos[i];
                }
            }
            if kb > 0.0 {
                let dbilap = op.diag_bilaplacian_scaled();
                for i in 0..nv {
                    dk[i] += kb * dbilap[i];
                }
            }
            dk
        };
        for i in 0..nb {
            diag[i] = mass[i] + 0.5 * dt * self.bodies[i].damping;
        }
        for (i, &dk) in surf_diag_k.iter().enumerate() {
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

        // Operator A * v = M v + (h/2) R v + (h^2/4) K v (zero on pinned DOFs).
        let apply_a = |v: &[[f64; 3]]| -> OracleResult<Vec<[f64; 3]>> {
            let rv = apply_r(v);
            let kv = apply_k_vel(v)?;
            let mut out = vec![[0.0; 3]; n_nodes];
            for i in 0..n_nodes {
                if free[i] {
                    out[i] = add3(
                        add3(mul3(v[i], mass[i]), mul3(rv[i], 0.5 * dt)),
                        mul3(kv[i], 0.25 * dt * dt),
                    );
                }
            }
            Ok(out)
        };

        // Preconditioned Conjugate Gradient for midpoint velocity v_bar.
        let mut v_bar = v0.clone();
        for i in 0..n_nodes {
            if !free[i] {
                v_bar[i] = [0.0; 3];
            }
        }
        let av0 = apply_a(&v_bar)?;
        let mut r: Vec<[f64; 3]> = (0..n_nodes)
            .map(|i| {
                if free[i] {
                    sub3(rhs[i], av0[i])
                } else {
                    [0.0; 3]
                }
            })
            .collect();
        let mut z: Vec<[f64; 3]> = (0..n_nodes).map(|i| mul3(r[i], inv_diag[i])).collect();
        let mut p = z.clone();
        let mut rz: f64 = r.iter().zip(&z).map(|(&ri, &zi)| dot3(ri, zi)).sum();
        let rhs_norm = rhs.iter().map(|&bi| dot3(bi, bi)).sum::<f64>().sqrt();
        let tol_abs = cg_tol * rhs_norm.max(1.0);
        let mut iters = 0usize;

        while iters < max_cg_iters {
            let r_norm = r.iter().map(|&ri| dot3(ri, ri)).sum::<f64>().sqrt();
            if r_norm <= tol_abs {
                break;
            }
            let ap = apply_a(&p)?;
            let pap: f64 = p.iter().zip(&ap).map(|(&pi, &api)| dot3(pi, api)).sum();
            if !(pap > 1e-28 && pap.is_finite()) {
                break;
            }
            let alpha = rz / pap;
            for i in 0..n_nodes {
                if free[i] {
                    v_bar[i] = add3(v_bar[i], mul3(p[i], alpha));
                    r[i] = sub3(r[i], mul3(ap[i], alpha));
                    z[i] = mul3(r[i], inv_diag[i]);
                }
            }
            let rz_new: f64 = r.iter().zip(&z).map(|(&ri, &zi)| dot3(ri, zi)).sum();
            iters += 1;
            let beta = if rz.abs() > 1e-30 { rz_new / rz } else { 0.0 };
            for i in 0..n_nodes {
                if free[i] {
                    p[i] = add3(z[i], mul3(p[i], beta));
                }
            }
            rz = rz_new;
        }
        let r_norm = r.iter().map(|&ri| dot3(ri, ri)).sum::<f64>().sqrt();
        let converged = r_norm <= tol_abs;

        // Exact dissipation D = h * v_bar^T R v_bar and external work W = h * v_bar^T f_ext.
        let r_vbar = apply_r(&v_bar);
        let dissipated = dt
            * v_bar
                .iter()
                .zip(&r_vbar)
                .map(|(&vb, &rv)| dot3(vb, rv))
                .sum::<f64>();
        let external_work = dt
            * v_bar
                .iter()
                .zip(&f_ext)
                .map(|(&vb, &fe)| dot3(vb, fe))
                .sum::<f64>();

        // Midpoint state update: q^{n+1} = q^n + h v_bar, v^{n+1} = 2 v_bar - v^n.
        for (i, b) in self.bodies.iter_mut().enumerate() {
            if free[i] {
                b.position = add3(q0[i], mul3(v_bar[i], dt));
                b.velocity = sub3(mul3(v_bar[i], 2.0), v0[i]);
            }
        }
        for i in 0..nv {
            let idx = nb + i;
            if free[idx] {
                self.surface_state.positions[i] = add3(q0[idx], mul3(v_bar[idx], dt));
                self.surface_state.velocities[i] = sub3(mul3(v_bar[idx], 2.0), v0[idx]);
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
}
