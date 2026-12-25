//! 3D Surface/Tetrahedral Mesh Subsurface Scattering (Screened-Poisson SPD) and IFT Radiative
//! Adjoint solvers reusing [`ScalarSpdPreconditioner`].

use super::{
    solve_spd_scalar_pcg, PhysicsAccelerator, ScalarSpdPreconditioner, SparseSpdScalarSystem,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

impl SparseSpdScalarSystem {
    /// Build a strictly SPD M-matrix Screened-Poisson operator on a 3D triangle mesh using
    /// non-negative clamped cotangent weights and lumped barycentric vertex areas.
    pub fn build_mesh_screened_poisson(
        vertices: &[[f32; 3]],
        triangles: &[[u32; 3]],
        sigma_a: &[f64],
        diffusivity: &[f64],
    ) -> (Self, Vec<f64>) {
        let n = vertices.len();
        let mut area = vec![0.0f64; n];
        let mut edge_geo = BTreeMap::<(u32, u32), f64>::new();
        for &[ia, ib, ic] in triangles {
            let (a, b, c) = (ia as usize, ib as usize, ic as usize);
            if a >= n || b >= n || c >= n || a == b || b == c || c == a {
                continue;
            }
            let pa = to_f64_3(vertices[a]);
            let pb = to_f64_3(vertices[b]);
            let pc = to_f64_3(vertices[c]);
            let tri_area = 0.5 * norm3(cross3(sub3(pb, pa), sub3(pc, pa)));
            if tri_area <= 1e-18 {
                continue;
            }
            let share = tri_area / 3.0;
            area[a] += share;
            area[b] += share;
            area[c] += share;

            for &(u, v, opp) in &[(a, b, c), (b, c, a), (c, a, b)] {
                let po = to_f64_3(vertices[opp]);
                let e1 = sub3(to_f64_3(vertices[u]), po);
                let e2 = sub3(to_f64_3(vertices[v]), po);
                let sin_t = norm3(cross3(e1, e2)).max(1e-12);
                let cot = (dot3(e1, e2) / sin_t).max(0.05);
                let key = if u < v {
                    (u as u32, v as u32)
                } else {
                    (v as u32, u as u32)
                };
                *edge_geo.entry(key).or_insert(0.0) += 0.5 * cot;
            }
        }

        let mean_area = {
            let sum: f64 = area.iter().sum();
            if sum > 0.0 {
                sum / (n.max(1) as f64)
            } else {
                1.0
            }
        };
        let mut mass = vec![0.0; n];
        let mut diag = vec![0.0; n];
        for i in 0..n {
            let ai = if area[i] > 1e-18 {
                area[i]
            } else {
                mean_area * 1e-3
            };
            area[i] = ai;
            let m = sigma_a.get(i).copied().unwrap_or(1.0).max(1e-12) * ai;
            mass[i] = m;
            diag[i] = m;
        }

        let mut edges = Vec::with_capacity(edge_geo.len());
        for ((u, v), geo_w) in edge_geo {
            let (ui, vi) = (u as usize, v as usize);
            let d0 = diffusivity.get(ui).copied().unwrap_or(0.0).max(0.0);
            let d1 = diffusivity.get(vi).copied().unwrap_or(0.0).max(0.0);
            if d0 + d1 <= 1e-18 {
                continue;
            }
            let w = (2.0 * d0 * d1 / (d0 + d1)) * geo_w;
            if w <= 1e-18 {
                continue;
            }
            let dv = sub3(to_f64_3(vertices[vi]), to_f64_3(vertices[ui]));
            let len = norm3(dv).max(1e-6);
            let dir = [
                (dv[0] / len) as f32,
                (dv[1] / len) as f32,
                (dv[2] / len) as f32,
            ];
            edges.push((u, v, w, len as f32, dir));
            diag[ui] += w;
            diag[vi] += w;
        }
        (
            Self {
                n,
                diag,
                mass,
                ext: vec![0.0; n],
                edges,
                node_pos: vertices.to_vec(),
                coupling_kind: super::PhysicsCouplingKind::RadiativeAniso,
                edge_iso_ratio: None,
            },
            area,
        )
    }

    /// Build a strictly SPD M-matrix Screened-Poisson operator on a 3D tetrahedral mesh.
    pub fn build_tet_screened_poisson(
        vertices: &[[f32; 3]],
        tets: &[[u32; 4]],
        sigma_a: &[f64],
        diffusivity: &[f64],
    ) -> (Self, Vec<f64>) {
        let n = vertices.len();
        let mut vol = vec![0.0f64; n];
        let mut edge_geo = BTreeMap::<(u32, u32), f64>::new();
        for &tet in tets {
            let idx = [
                tet[0] as usize,
                tet[1] as usize,
                tet[2] as usize,
                tet[3] as usize,
            ];
            if idx.iter().any(|&v| v >= n) {
                continue;
            }
            let p = [
                to_f64_3(vertices[idx[0]]),
                to_f64_3(vertices[idx[1]]),
                to_f64_3(vertices[idx[2]]),
                to_f64_3(vertices[idx[3]]),
            ];
            let tv = dot3(sub3(p[1], p[0]), cross3(sub3(p[2], p[0]), sub3(p[3], p[0]))).abs() / 6.0;
            if tv <= 1e-18 {
                continue;
            }
            for &vi in &idx {
                vol[vi] += 0.25 * tv;
            }
            for a in 0..4 {
                for b in (a + 1)..4 {
                    let (u, v) = (idx[a], idx[b]);
                    if u == v {
                        continue;
                    }
                    let len2 = dot3(sub3(p[b], p[a]), sub3(p[b], p[a])).max(1e-12);
                    let key = if u < v {
                        (u as u32, v as u32)
                    } else {
                        (v as u32, u as u32)
                    };
                    *edge_geo.entry(key).or_insert(0.0) += tv / (6.0 * len2);
                }
            }
        }
        let mut mass = vec![0.0; n];
        let mut diag = vec![0.0; n];
        for i in 0..n {
            let vi = vol[i].max(1e-12);
            vol[i] = vi;
            let m = sigma_a.get(i).copied().unwrap_or(1.0).max(1e-12) * vi;
            mass[i] = m;
            diag[i] = m;
        }
        let mut edges = Vec::with_capacity(edge_geo.len());
        for ((u, v), geo_w) in edge_geo {
            let (ui, vi) = (u as usize, v as usize);
            let d0 = diffusivity.get(ui).copied().unwrap_or(0.0).max(0.0);
            let d1 = diffusivity.get(vi).copied().unwrap_or(0.0).max(0.0);
            if d0 + d1 <= 1e-18 {
                continue;
            }
            let w = (2.0 * d0 * d1 / (d0 + d1)) * geo_w;
            if w <= 1e-18 {
                continue;
            }
            let dv = sub3(to_f64_3(vertices[vi]), to_f64_3(vertices[ui]));
            let len = norm3(dv).max(1e-6);
            let dir = [
                (dv[0] / len) as f32,
                (dv[1] / len) as f32,
                (dv[2] / len) as f32,
            ];
            edges.push((u, v, w, len as f32, dir));
            diag[ui] += w;
            diag[vi] += w;
        }
        (
            Self {
                n,
                diag,
                mass,
                ext: vec![0.0; n],
                edges,
                node_pos: vertices.to_vec(),
                coupling_kind: super::PhysicsCouplingKind::RadiativeAniso,
                edge_iso_ratio: None,
            },
            vol,
        )
    }
}

/// Configuration for 3D Mesh / Tet Subsurface Scattering (Screened-Poisson SPD solve).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshSssConfig {
    /// Per-channel RGB diffusion mean free path $\ell_{\text{mfp}}$ in metres.
    pub mfp_rgb: [f32; 3],
    pub tol: f64,
    pub max_iters: usize,
}

impl Default for MeshSssConfig {
    fn default() -> Self {
        Self {
            mfp_rgb: [0.018, 0.008, 0.004],
            tol: 1e-5,
            max_iters: 120,
        }
    }
}

/// Result of a 3D Mesh or Tet Subsurface Scattering solve.
#[derive(Clone, Debug)]
pub struct MeshSssResult {
    /// Per-vertex subsurface scattered exitant RGB radiance ($\ge 0$).
    pub radiance_rgb: Vec<[f32; 3]>,
    pub total_pcg_iters: usize,
    pub accelerator_used: bool,
}

/// Solve 3D Surface-Mesh Subsurface Scattering via Screened-Poisson SPD accelerated by
/// [`PhysicsAccelerator`] (`GEODE 0006` when installed):
/// $-\nabla \cdot (\ell_c^2 \nabla \Phi_c) + \Phi_c = Q_{\text{in},c}$.
pub fn solve_mesh_sss(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    incident_rgb: &[[f32; 3]],
    mfp_scale: Option<&[f32]>,
    cfg: &MeshSssConfig,
    accel: Option<&Arc<dyn PhysicsAccelerator>>,
) -> MeshSssResult {
    let n = vertices.len();
    if n == 0 || incident_rgb.len() != n {
        return MeshSssResult {
            radiance_rgb: Vec::new(),
            total_pcg_iters: 0,
            accelerator_used: false,
        };
    }
    let sigma_a = vec![1.0f64; n];
    let mut radiance_rgb = vec![[0.0f32; 3]; n];
    let mut total_iters = 0usize;
    let mut accel_used = false;
    let mut x = vec![0.0f64; n];

    for c in 0..3 {
        let base_l = f64::from(cfg.mfp_rgb[c].max(0.0));
        if base_l <= 1e-7 {
            for i in 0..n {
                radiance_rgb[i][c] = incident_rgb[i][c].max(0.0);
            }
            continue;
        }
        let diff: Vec<f64> = (0..n)
            .map(|i| {
                let s = f64::from(
                    mfp_scale
                        .and_then(|m| m.get(i).copied())
                        .unwrap_or(1.0)
                        .max(0.0),
                );
                let l = base_l * s;
                l * l
            })
            .collect();
        let (sys, areas) = SparseSpdScalarSystem::build_mesh_screened_poisson(
            vertices, triangles, &sigma_a, &diff,
        );
        let pre = ScalarSpdPreconditioner::build(&sys, None, accel);
        let rhs: Vec<f64> = (0..n)
            .map(|i| areas[i] * f64::from(incident_rgb[i][c].max(0.0)))
            .collect();
        let stats = solve_spd_scalar_pcg(&sys, &pre, &rhs, &mut x, cfg.tol, cfg.max_iters);
        total_iters += stats.iters;
        accel_used |= stats.accelerator_used;
        for i in 0..n {
            radiance_rgb[i][c] = (x[i].max(0.0)) as f32;
        }
    }
    MeshSssResult {
        radiance_rgb,
        total_pcg_iters: total_iters,
        accelerator_used: accel_used,
    }
}

/// Solve 3D Volumetric Tetrahedral-Mesh Subsurface Scattering via Screened-Poisson SPD.
pub fn solve_tet_sss(
    vertices: &[[f32; 3]],
    tets: &[[u32; 4]],
    incident_rgb: &[[f32; 3]],
    cfg: &MeshSssConfig,
    accel: Option<&Arc<dyn PhysicsAccelerator>>,
) -> MeshSssResult {
    let n = vertices.len();
    if n == 0 || incident_rgb.len() != n {
        return MeshSssResult {
            radiance_rgb: Vec::new(),
            total_pcg_iters: 0,
            accelerator_used: false,
        };
    }
    let sigma_a = vec![1.0f64; n];
    let mut radiance_rgb = vec![[0.0f32; 3]; n];
    let mut total_iters = 0usize;
    let mut accel_used = false;
    let mut x = vec![0.0f64; n];

    for c in 0..3 {
        let l = f64::from(cfg.mfp_rgb[c].max(0.0));
        if l <= 1e-7 {
            for i in 0..n {
                radiance_rgb[i][c] = incident_rgb[i][c].max(0.0);
            }
            continue;
        }
        let diff = vec![l * l; n];
        let (sys, vols) =
            SparseSpdScalarSystem::build_tet_screened_poisson(vertices, tets, &sigma_a, &diff);
        let pre = ScalarSpdPreconditioner::build(&sys, None, accel);
        let rhs: Vec<f64> = (0..n)
            .map(|i| vols[i] * f64::from(incident_rgb[i][c].max(0.0)))
            .collect();
        let stats = solve_spd_scalar_pcg(&sys, &pre, &rhs, &mut x, cfg.tol, cfg.max_iters);
        total_iters += stats.iters;
        accel_used |= stats.accelerator_used;
        for i in 0..n {
            radiance_rgb[i][c] = (x[i].max(0.0)) as f32;
        }
    }
    MeshSssResult {
        radiance_rgb,
        total_pcg_iters: total_iters,
        accelerator_used: accel_used,
    }
}

/// Exact discrete IFT adjoint sensitivities for inverse lighting, absorption, and scattering.
#[derive(Clone, Debug)]
pub struct RadiativeAdjointResult {
    pub adjoint_lambda: Vec<f64>,
    /// $\partial \mathcal{L} / \partial Q_i = V_i \lambda_i$ for source density $Q_i$.
    pub grad_source: Vec<f64>,
    /// $\partial \mathcal{L} / \partial \sigma_{a,i} = -V_i \lambda_i \Phi_i$.
    pub grad_sigma_a: Vec<f64>,
    /// $\partial \mathcal{L} / \partial w_e = -(\lambda_u - \lambda_v)(\Phi_u - \Phi_v)$.
    pub grad_edge_conductance: Vec<f64>,
    pub pcg_iters: usize,
    pub rel_res: f64,
    pub accelerator_used: bool,
}

/// Solve the Implicit Function Theorem adjoint $A^\top \lambda = \partial \mathcal{L}/\partial \Phi$
/// reusing the residual-free SPD preconditioner (`GEODE 0006` when installed) and return exact
/// sensitivities wrt emission source $Q$, absorption $\sigma_a$, and edge conductances $w_e$.
pub fn solve_radiative_adjoint_ift(
    system: &SparseSpdScalarSystem,
    cell_volumes: &[f64],
    primal_phi: &[f64],
    loss_grad_phi: &[f64],
    precond: &ScalarSpdPreconditioner,
    tol: f64,
    max_iters: usize,
) -> RadiativeAdjointResult {
    let n = system.n;
    let mut lambda = vec![0.0; n];
    let stats = solve_spd_scalar_pcg(system, precond, loss_grad_phi, &mut lambda, tol, max_iters);
    let grad_source: Vec<f64> = (0..n).map(|i| cell_volumes[i] * lambda[i]).collect();
    let grad_sigma_a: Vec<f64> = (0..n)
        .map(|i| -cell_volumes[i] * lambda[i] * primal_phi[i])
        .collect();
    let grad_edge_conductance: Vec<f64> = system
        .edges
        .iter()
        .map(|&(u, v, _, _, _)| {
            let (ui, vi) = (u as usize, v as usize);
            -(lambda[ui] - lambda[vi]) * (primal_phi[ui] - primal_phi[vi])
        })
        .collect();
    RadiativeAdjointResult {
        adjoint_lambda: lambda,
        grad_source,
        grad_sigma_a,
        grad_edge_conductance,
        pcg_iters: stats.iters,
        rel_res: stats.rel_res,
        accelerator_used: stats.accelerator_used,
    }
}

#[inline]
fn to_f64_3(v: [f32; 3]) -> [f64; 3] {
    [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])]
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
#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::ZeroModelAccelerator;

    #[test]
    fn mesh_sss_preserves_constant_furnace_and_smooths_impulse() {
        let (nu, nv) = (16usize, 8usize);
        let n = nu * nv;
        let idx = |u: usize, v: usize| (u % nu) * nv + (v % nv);
        let mut verts = Vec::with_capacity(n);
        for u in 0..nu {
            let phi = (u as f32) * std::f32::consts::TAU / (nu as f32);
            for v in 0..nv {
                let th = (v as f32) * std::f32::consts::TAU / (nv as f32);
                let rr = 0.5 + 0.2 * th.cos();
                verts.push([rr * phi.cos(), 0.2 * th.sin(), rr * phi.sin()]);
            }
        }
        let mut tris = Vec::with_capacity(n * 2);
        for u in 0..nu {
            for v in 0..nv {
                let a = idx(u, v) as u32;
                let b = idx(u + 1, v) as u32;
                let c = idx(u + 1, v + 1) as u32;
                let d = idx(u, v + 1) as u32;
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
        let cfg = MeshSssConfig {
            mfp_rgb: [0.12, 0.05, 0.02],
            tol: 1e-6,
            max_iters: 200,
        };
        let zero: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);
        let uniform = vec![[1.2, 0.8, 0.4]; n];
        let res_const = solve_mesh_sss(&verts, &tris, &uniform, None, &cfg, Some(&zero));
        for &rgb in &res_const.radiance_rgb {
            assert!((rgb[0] - 1.2).abs() < 1e-4);
            assert!((rgb[1] - 0.8).abs() < 1e-4);
            assert!((rgb[2] - 0.4).abs() < 1e-4);
        }

        let mut impulse = vec![[0.0f32; 3]; n];
        impulse[0] = [10.0, 10.0, 10.0];
        let res_imp = solve_mesh_sss(&verts, &tris, &impulse, None, &cfg, Some(&zero));
        let neighbor = res_imp.radiance_rgb[1];
        assert!(neighbor[0] > neighbor[1] && neighbor[1] > neighbor[2] && neighbor[2] > 0.0);
        for &rgb in &res_imp.radiance_rgb {
            assert!(rgb[0] >= 0.0 && rgb[1] >= 0.0 && rgb[2] >= 0.0);
        }
    }

    #[test]
    fn radiative_adjoint_ift_matches_central_finite_differences() {
        let dims = [4, 4, 4];
        let n = 64;
        let h = 0.25;
        let vols = vec![h * h * h; n];
        let sigma_a: Vec<f64> = (0..n).map(|i| 0.5 + 0.03 * (i as f64)).collect();
        let diff: Vec<f64> = (0..n).map(|i| 0.2 + 0.01 * ((i % 7) as f64)).collect();
        let q: Vec<f64> = (0..n).map(|i| if i == 21 { 5.0 } else { 0.1 }).collect();
        let target: Vec<f64> = (0..n).map(|i| 0.2 + 0.01 * (i as f64)).collect();

        let solve_loss = |sa: &[f64], q_in: &[f64]| -> (f64, Vec<f64>, SparseSpdScalarSystem) {
            let sys = SparseSpdScalarSystem::build_grid_reaction_diffusion_3d(dims, h, sa, &diff);
            let zero: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);
            let pre = ScalarSpdPreconditioner::build(&sys, Some(dims), Some(&zero));
            let rhs: Vec<f64> = (0..n).map(|i| vols[i] * q_in[i]).collect();
            let mut phi = vec![0.0; n];
            solve_spd_scalar_pcg(&sys, &pre, &rhs, &mut phi, 1e-12, 400);
            let loss = 0.5
                * phi
                    .iter()
                    .zip(&target)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>();
            (loss, phi, sys)
        };

        let (_, phi, sys) = solve_loss(&sigma_a, &q);
        let zero: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);
        let pre = ScalarSpdPreconditioner::build(&sys, Some(dims), Some(&zero));
        let dloss_dphi: Vec<f64> = phi.iter().zip(&target).map(|(a, b)| a - b).collect();
        let adj = solve_radiative_adjoint_ift(&sys, &vols, &phi, &dloss_dphi, &pre, 1e-12, 400);

        let eps = 1e-6;
        for &idx in &[0usize, 21, 42] {
            let mut qp = q.clone();
            let mut qm = q.clone();
            qp[idx] += eps;
            qm[idx] -= eps;
            let fd_q = (solve_loss(&sigma_a, &qp).0 - solve_loss(&sigma_a, &qm).0) / (2.0 * eps);
            assert!(
                (adj.grad_source[idx] - fd_q).abs() < 1e-7 * (1.0 + fd_q.abs()),
                "dL/dQ[{idx}] mismatch: analytic={} fd={}",
                adj.grad_source[idx],
                fd_q
            );

            let mut sap = sigma_a.clone();
            let mut sam = sigma_a.clone();
            sap[idx] += eps;
            sam[idx] -= eps;
            let fd_sa = (solve_loss(&sap, &q).0 - solve_loss(&sam, &q).0) / (2.0 * eps);
            assert!(
                (adj.grad_sigma_a[idx] - fd_sa).abs() < 1e-7 * (1.0 + fd_sa.abs()),
                "dL/dsigma_a[{idx}] mismatch: analytic={} fd={}",
                adj.grad_sigma_a[idx],
                fd_sa
            );
        }
    }
}
