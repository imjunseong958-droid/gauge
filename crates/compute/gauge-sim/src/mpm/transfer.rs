//! Sums from the particles to the grid, on several threads and the same to the last bit on any
//! number of them.

use std::ops::Range;

use rayon::prelude::*;

use super::bspline_weights;

/// The 3×3×3 grid nodes around a particle, and how much each of them weighs.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stencil {
    first: [isize; 3],
    frac: [f64; 3],
    weights: [[f64; 3]; 3],
}

impl Stencil {
    #[inline]
    pub(super) fn at(pos: [f64; 3], origin: [f64; 3], inv_dx: f64) -> Self {
        let g = [0, 1, 2].map(|k| (pos[k] - origin[k]) * inv_dx);
        let first = g.map(|x| (x - 0.5).floor() as isize);
        let frac = [0, 1, 2].map(|k| g[k] - first[k] as f64);
        Self {
            first,
            frac,
            weights: frac.map(bspline_weights),
        }
    }

    /// Calls `f(node, weight, node - particle)` for each node in `layers` of the grid, where nodes
    /// count from the first one of those layers.
    #[inline(always)]
    pub(super) fn each(
        &self,
        dims: [usize; 3],
        dx: f64,
        layers: &Range<usize>,
        mut f: impl FnMut(usize, f64, [f64; 3]),
    ) {
        let within = |k: usize| (0..=dims[k] as isize - 3).contains(&self.first[k]);
        if within(0) && within(1) {
            self.walk::<false>(dims, dx, layers, &mut f);
        } else {
            self.walk::<true>(dims, dx, layers, &mut f);
        }
    }

    /// `EDGE` says that nodes may lie outside the grid, which costs a test for each.
    #[inline(always)]
    fn walk<const EDGE: bool>(
        &self,
        dims: [usize; 3],
        dx: f64,
        layers: &Range<usize>,
        f: &mut impl FnMut(usize, f64, [f64; 3]),
    ) {
        let out = |at: isize, from: usize, to: usize| at < from as isize || at >= to as isize;
        let [nx, ny, _] = dims;
        let [x, y, z] = self.first;
        let [wx, wy, wz] = &self.weights;
        let away = self.frac.map(|f| [0.0, 1.0, 2.0].map(|i| (i - f) * dx));
        for k in 0..3 {
            let iz = z + k as isize;
            if out(iz, layers.start, layers.end) {
                continue;
            }
            let layer = (iz as usize - layers.start) * nx * ny;
            for j in 0..3 {
                let iy = y + j as isize;
                if EDGE && out(iy, 0, ny) {
                    continue;
                }
                let row = layer + iy as usize * nx;
                let w_yz = wy[j] * wz[k];
                for i in 0..3 {
                    let ix = x + i as isize;
                    if EDGE && out(ix, 0, nx) {
                        continue;
                    }
                    let d = [away[0][i], away[1][j], away[2][k]];
                    f(row + ix as usize, wx[i] * w_yz, d);
                }
            }
        }
    }
}

/// Fewest particles worth handing to another thread.
pub(super) const PER_THREAD: usize = 512;

/// The grid in bands of whole layers, each with the particles that reach into it.
///
/// Every band lists its particles in the order they are stored in, so a node adds up the same terms
/// in the same order as it would if one thread went through all the particles. A particle that
/// reaches into two bands is listed in both, and adds to either only the nodes there. How thick the
/// bands are changes the time that the sums take and nothing else.
pub(super) struct Bands {
    dims: [usize; 3],
    layers: usize,
    particles: Vec<Vec<u32>>,
}

impl Bands {
    pub(super) fn new<I>(dims: [usize; 3], stencils: I) -> Self
    where
        I: ExactSizeIterator<Item = Stencil> + Clone,
    {
        let nz = dims[2];
        let reach = |s: Stencil| {
            let (first, last) = (
                s.first[2].max(0),
                s.first[2].saturating_add(2).min(nz as isize - 1),
            );
            (first <= last).then_some((first as usize, last as usize))
        };
        let threads = rayon::current_num_threads().min(stencils.len().div_ceil(PER_THREAD));
        let layers = if threads < 2 {
            nz
        } else {
            let of = stencils.clone().filter_map(reach);
            let (lo, hi) = of.fold((nz, 0), |(lo, hi), (a, b)| (lo.min(a), hi.max(b)));
            // Two bands a thread even out how many particles lie in each. In a band of one layer
            // every particle would be listed three times.
            (hi + 1).saturating_sub(lo).div_ceil(2 * threads).max(2)
        };
        let mut particles = vec![Vec::new(); nz.div_ceil(layers)];
        for (p, stencil) in stencils.enumerate() {
            let Some((first, last)) = reach(stencil) else {
                continue;
            };
            for band in &mut particles[first / layers..=last / layers] {
                band.push(p as u32);
            }
        }
        Self {
            dims,
            layers,
            particles,
        }
    }

    /// How many nodes a band has, which is how the grid splits into them.
    pub(super) fn nodes(&self) -> usize {
        self.dims[0] * self.dims[1] * self.layers
    }

    /// Calls `fill(band, layers, particles)` for every band, side by side.
    pub(super) fn fill<T: Send>(
        &self,
        bands: impl IndexedParallelIterator<Item = T>,
        fill: impl Fn(T, &Range<usize>, &[u32]) + Sync,
    ) {
        let bands = bands.zip(&self.particles).enumerate();
        bands.for_each(|(i, (band, particles))| {
            let layers = i * self.layers..((i + 1) * self.layers).min(self.dims[2]);
            fill(band, &layers, particles);
        });
    }
}

/// Build a GEODE 0006 BNN-deflated SPD preconditioner for `(M + dt^2 K) dv = rhs` over active
/// MPM grid nodes, reusing a thread-local [`crate::accel::AmortizedDeflationCache`] keyed by
/// accelerator identity & digest.
pub(super) fn build_impm_bnn_operator(
    grid_geom: ([usize; 3], f64, usize, [usize; 3]),
    active_nodes: &[usize],
    grid_mass: &[f64],
    node_stiff: &[f32],
    axiom: crate::accel::AxiomMask,
    accel: &dyn crate::accel::PhysicsAccelerator,
) -> Option<Box<dyn crate::accel::SpdOperator>> {
    use crate::accel::{
        rigid_body_nullspace_3dof, AmortizedDeflationCache, DimensionlessOperatorSpec,
        OwnedBnnDeflatedOperator,
    };
    use gauge_geom::dec::CsrMatrix;
    use std::cell::RefCell;

    let (dims, dx, pad, hi) = grid_geom;
    let ([nx, ny, nz], n_act) = (dims, active_nodes.len());
    let d = 3 * n_act;
    if n_act == 0 {
        return None;
    }
    let (sy, sz) = (nx, nx * ny);
    let mut cell_to_act = vec![u32::MAX; nx * ny * nz];
    let (mut positions, mut node_pos, mut free_mask, mut diag) = (
        Vec::with_capacity(n_act),
        Vec::with_capacity(d),
        Vec::with_capacity(d),
        vec![0.0f64; d],
    );
    for (k, &idx) in active_nodes.iter().enumerate() {
        cell_to_act[idx] = k as u32;
        let (iz, rem) = (idx / sz, idx % sz);
        let (ix, iy) = (rem % sy, rem / sy);
        let p64 = [ix as f64 * dx, iy as f64 * dx, iz as f64 * dx];
        positions.push(p64);
        let p32 = [p64[0] as f32, p64[1] as f32, p64[2] as f32];
        let free_ax = [
            ix > pad && ix < hi[0],
            iy > pad && iy < hi[1],
            iz > pad && iz < hi[2],
        ];
        let m = grid_mass[idx].max(1e-12);
        for a in 0..3 {
            free_mask.push(free_ax[a]);
            node_pos.push(p32);
            diag[3 * k + a] = if free_ax[a] { m } else { 1.0 };
        }
    }
    let mut triplets = Vec::with_capacity(n_act * 18 + d);
    for (k, &idx) in active_nodes.iter().enumerate() {
        let (iz, rem) = (idx / sz, idx % sz);
        let (ix, iy) = (rem % sy, rem / sy);
        for (ok, n_idx) in [
            (ix + 1 < nx, idx + 1),
            (iy + 1 < ny, idx + sy),
            (iz + 1 < nz, idx + sz),
        ] {
            if !ok || cell_to_act[n_idx] == u32::MAX {
                continue;
            }
            let nb = cell_to_act[n_idx] as usize;
            let ku = f64::from(node_stiff[k]).max(1e-6);
            let kv = f64::from(node_stiff[nb]).max(1e-6);
            let k_e = (2.0 * ku * kv / (ku + kv)).max(1e-6);
            for a in 0..3 {
                let (du, dv) = (3 * k + a, 3 * nb + a);
                if free_mask[du] && free_mask[dv] {
                    triplets.extend([(du, dv, -k_e), (dv, du, -k_e)]);
                    diag[du] += k_e;
                    diag[dv] += k_e;
                }
            }
        }
    }
    for (i, &di) in diag.iter().enumerate() {
        triplets.push((i, i, di.max(1e-12)));
    }
    let k_mat = CsrMatrix::from_triplets(d, d, &triplets).ok()?;
    let spec =
        DimensionlessOperatorSpec::from_csr(&k_mat, node_pos, free_mask.clone(), 0, axiom).ok()?;
    let v_null = rigid_body_nullspace_3dof(&positions, &free_mask);
    thread_local! {
        static CACHE: RefCell<(Option<[u8; 32]>, String, AmortizedDeflationCache)> =
            RefCell::new((None, String::new(), AmortizedDeflationCache::default()));
    }
    let (dig, id) = (accel.digest(), accel.descriptor().id);
    let basis = CACHE.with(|c| {
        let mut g = c.borrow_mut();
        if g.0 != dig || g.1 != id {
            *g = (dig, id, AmortizedDeflationCache::default());
        }
        g.2.get_or_build(&spec, accel, &v_null).cloned()
    })?;
    Some(Box::new(OwnedBnnDeflatedOperator::new(
        spec, basis, None, true,
    )))
}

/// Separating domain wall contact + Coulomb tangential friction shared by explicit and implicit MPM.
#[inline]
pub(super) fn apply_domain_wall_velocity(
    ux: &mut f64,
    uy: &mut f64,
    uz: &mut f64,
    coord: [usize; 3],
    pad: usize,
    hi: [usize; 3],
    friction: f64,
) {
    let keep = 1.0 - friction;
    if (coord[0] <= pad && *ux < 0.0) || (coord[0] >= hi[0] && *ux > 0.0) {
        *ux = 0.0;
        *uy *= keep;
        *uz *= keep;
    }
    if (coord[1] <= pad && *uy < 0.0) || (coord[1] >= hi[1] && *uy > 0.0) {
        *uy = 0.0;
        *ux *= keep;
        *uz *= keep;
    }
    if (coord[2] <= pad && *uz < 0.0) || (coord[2] >= hi[2] && *uz > 0.0) {
        *uz = 0.0;
        *ux *= keep;
        *uy *= keep;
    }
}

/// Shared parallel G2P APIC/Narrow-Band-FLIP gather, advection, and constitutive plasticity update.
pub(super) fn g2p_and_update_particles(
    solver: &mut super::MpmSolver,
    dt: f64,
    pad: usize,
    hi: [usize; 3],
    prev_grid_vel: Option<(&[f64], &[f64], &[f64])>,
    flip_ratio: f64,
) {
    let [nx, ny, nz] = solver.config.dims;
    let dx = solver.config.voxel_size;
    let inv_dx = 1.0 / dx;
    let d_inv = 4.0 * inv_dx * inv_dx;
    let origin = solver.config.origin;
    let material = solver.config.material;
    let stride_y = nx;
    let stride_z = nx * ny;
    let (grid_vx, grid_vy, grid_vz) = (&solver.grid_vx, &solver.grid_vy, &solver.grid_vz);
    let min_pos = [0, 1, 2].map(|k| origin[k] + (pad as f64 + 0.5) * dx);
    let max_pos = [0, 1, 2].map(|k| origin[k] + (hi[k] as f64 - 0.5) * dx);

    solver.particles.par_iter_mut().for_each(|p| {
        let gx = (p.pos[0] - origin[0]) * inv_dx;
        let gy = (p.pos[1] - origin[1]) * inv_dx;
        let gz = (p.pos[2] - origin[2]) * inv_dx;
        let (bx, by, bz) = (
            (gx - 0.5).floor() as isize,
            (gy - 0.5).floor() as isize,
            (gz - 0.5).floor() as isize,
        );
        let (fx, fy, fz) = (gx - bx as f64, gy - by as f64, gz - bz as f64);
        let (wx, wy, wz) = (
            bspline_weights(fx),
            bspline_weights(fy),
            bspline_weights(fz),
        );
        let (mut v_pic, mut v_prev_pic, mut new_c) = ([0.0; 3], [0.0; 3], super::ZERO3);
        for (dz, &wzk) in wz.iter().enumerate() {
            let iz = bz + dz as isize;
            if iz < 0 || iz >= nz as isize {
                continue;
            }
            let dpos_z = (dz as f64 - fz) * dx;
            let base_z = iz as usize * stride_z;
            for (dy, &wyj) in wy.iter().enumerate() {
                let iy = by + dy as isize;
                if iy < 0 || iy >= ny as isize {
                    continue;
                }
                let dpos_y = (dy as f64 - fy) * dx;
                let w_yz = wyj * wzk;
                let base_yz = base_z + iy as usize * stride_y;
                for (dx_i, &wxi) in wx.iter().enumerate() {
                    let ix = bx + dx_i as isize;
                    if ix < 0 || ix >= nx as isize {
                        continue;
                    }
                    let w = wxi * w_yz;
                    if w <= 0.0 {
                        continue;
                    }
                    let dpos_x = (dx_i as f64 - fx) * dx;
                    let idx = base_yz + ix as usize;
                    let gv = [grid_vx[idx], grid_vy[idx], grid_vz[idx]];
                    for a in 0..3 {
                        v_pic[a] += w * gv[a];
                    }
                    if let Some((pvx, pvy, pvz)) = prev_grid_vel {
                        v_prev_pic[0] += w * pvx[idx];
                        v_prev_pic[1] += w * pvy[idx];
                        v_prev_pic[2] += w * pvz[idx];
                    }
                    let s = w * d_inv;
                    for r in 0..3 {
                        new_c[r][0] += s * gv[r] * dpos_x;
                        new_c[r][1] += s * gv[r] * dpos_y;
                        new_c[r][2] += s * gv[r] * dpos_z;
                    }
                }
            }
        }
        p.vel = if prev_grid_vel.is_some() && flip_ratio > 0.0 {
            let wall_dist = (0..3)
                .map(|k| (p.pos[k] - min_pos[k]).min(max_pos[k] - p.pos[k]))
                .fold(f64::INFINITY, f64::min);
            let alpha = flip_ratio * (wall_dist / dx).clamp(0.0, 1.0);
            [0, 1, 2]
                .map(|k| (1.0 - alpha) * v_pic[k] + alpha * (p.vel[k] + v_pic[k] - v_prev_pic[k]))
        } else {
            v_pic
        };
        p.c = new_c;
        for k in 0..3 {
            let next_x = p.pos[k] + dt * v_pic[k];
            if next_x < min_pos[k] {
                p.pos[k] = min_pos[k];
                if p.vel[k] < 0.0 {
                    p.vel[k] = 0.0;
                }
            } else if next_x > max_pos[k] {
                p.pos[k] = max_pos[k];
                if p.vel[k] > 0.0 {
                    p.vel[k] = 0.0;
                }
            } else {
                p.pos[k] = next_x;
            }
        }
        update_particle_constitutive(p, p.effective_material(material), new_c, dt);
    });
}

/// Hencky logarithmic-strain Kirchhoff stress $\tau = U \operatorname{diag}(2\mu\epsilon + \lambda\operatorname{tr}\epsilon) U^\top$
/// shared by Drucker–Prager [`super::MpmMaterial::Sand`] and Von Mises [`super::MpmMaterial::Metal`].
#[inline]
pub(super) fn hencky_kirchhoff_stress(
    f: super::M3,
    youngs_modulus: f64,
    poisson_ratio: f64,
) -> super::M3 {
    let (mu, lambda) = super::lame_params(youngs_modulus, poisson_ratio);
    let (u, s, _v) = super::svd33(f);
    let eps = s.map(|sv| sv.max(1e-4).ln());
    let tr = eps[0] + eps[1] + eps[2];
    let diag = eps.map(|e| 2.0 * mu * e + lambda * tr);
    let mut tau = super::ZERO3;
    for r in 0..3 {
        for c in 0..3 {
            tau[r][c] = u[r][0] * diag[0] * u[c][0]
                + u[r][1] * diag[1] * u[c][1]
                + u[r][2] * diag[2] * u[c][2];
        }
    }
    tau
}

#[inline]
fn update_particle_constitutive(
    p: &mut super::MpmParticle,
    material: super::MpmMaterial,
    new_c: super::M3,
    dt: f64,
) {
    match material {
        super::MpmMaterial::Liquid { .. } => {
            let tr_c = new_c[0][0] + new_c[1][1] + new_c[2][2];
            p.jp = (p.jp * (1.0 + dt * tr_c)).clamp(0.25, 4.0);
        }
        super::MpmMaterial::NeoHookean { .. } => {
            p.f = super::mul33(super::add_id_scaled(new_c, dt), p.f);
            let j = super::det33(p.f);
            if !j.is_finite() || j < 0.15 {
                let (u, mut s, v) = super::svd33(p.f);
                for sv in &mut s {
                    *sv = sv.clamp(0.55, 2.5);
                }
                p.f = super::reconstruct_svd(u, s, v);
            }
        }
        super::MpmMaterial::Snow {
            critical_compression,
            critical_stretch,
            ..
        } => {
            let f_trial = super::mul33(super::add_id_scaled(new_c, dt), p.f);
            let (u, s, v) = super::svd33(f_trial);
            let lo = (1.0 - critical_compression.clamp(1e-3, 0.45)).max(0.2);
            let hi = 1.0 + critical_stretch.clamp(1e-3, 0.5);
            let (mut clamped, mut ratio) = ([0.0; 3], 1.0);
            for k in 0..3 {
                let sk = s[k].max(1e-5);
                clamped[k] = sk.clamp(lo, hi);
                ratio *= sk / clamped[k];
            }
            p.f = super::reconstruct_svd(u, clamped, v);
            p.jp = (p.jp * ratio).clamp(0.1, 20.0);
        }
        super::MpmMaterial::Sand {
            youngs_modulus,
            poisson_ratio,
            friction_angle_deg,
            cohesion,
        } => {
            // Klar et al. (SIGGRAPH 2016) Drucker–Prager cone projection in Hencky log-strain space.
            let f_trial = super::mul33(super::add_id_scaled(new_c, dt), p.f);
            let (u, s, v) = super::svd33(f_trial);
            let (mu, lambda) = super::lame_params(youngs_modulus, poisson_ratio);
            let e = s.map(|sv| sv.clamp(1e-4, 1e2).ln());
            let tr = e[0] + e[1] + e[2];
            let bulk3 = (3.0 * lambda + 2.0 * mu).max(1e-6);
            let e_coh = cohesion.max(0.0) / bulk3;
            let tr_eff = tr - e_coh;
            let e_hat = e.map(|ek| ek - tr / 3.0);
            let e_hat_norm =
                (e_hat[0] * e_hat[0] + e_hat[1] * e_hat[1] + e_hat[2] * e_hat[2]).sqrt();
            let sin_phi = friction_angle_deg.clamp(5.0, 60.0).to_radians().sin();
            let alpha = (2.0_f64 / 3.0).sqrt() * (2.0 * sin_phi / (3.0 - sin_phi));
            let e_proj = if tr_eff > 0.0 || e_hat_norm <= 1e-12 {
                // Cone apex: release tension/excessive dilation back to cohesion tip.
                [e_coh / 3.0; 3]
            } else {
                let dg = e_hat_norm + (bulk3 / (2.0 * mu).max(1e-6)) * alpha * tr_eff;
                if dg <= 0.0 {
                    e
                } else {
                    let scale = 1.0 - dg / e_hat_norm;
                    [0, 1, 2].map(|k| tr / 3.0 + e_hat[k] * scale)
                }
            };
            let s_proj = e_proj.map(|ek| ek.clamp(-3.0, 2.0).exp());
            p.f = super::reconstruct_svd(u, s_proj, v);
        }
        super::MpmMaterial::Metal {
            youngs_modulus,
            poisson_ratio,
            yield_stress,
            hardening,
        } => {
            // Von Mises (J2) deviatoric return mapping with isotropic linear work hardening.
            let f_trial = super::mul33(super::add_id_scaled(new_c, dt), p.f);
            let (u, s, v) = super::svd33(f_trial);
            let (mu, _) = super::lame_params(youngs_modulus, poisson_ratio);
            let e = s.map(|sv| sv.clamp(1e-4, 1e2).ln());
            let tr = e[0] + e[1] + e[2];
            let e_hat = e.map(|ek| ek - tr / 3.0);
            let e_hat_norm =
                (e_hat[0] * e_hat[0] + e_hat[1] * e_hat[1] + e_hat[2] * e_hat[2]).sqrt();
            let eq_p = (p.jp - 1.0).max(0.0);
            let sy = yield_stress.max(1.0) + hardening.max(0.0) * eq_p;
            let f_yield = 2.0 * mu * e_hat_norm - (2.0_f64 / 3.0).sqrt() * sy;
            let e_proj = if f_yield > 0.0 && e_hat_norm > 1e-12 {
                let dg = f_yield / (2.0 * mu + (2.0 / 3.0) * hardening.max(0.0)).max(1e-6);
                let shrink = (1.0 - dg / e_hat_norm).max(0.0);
                p.jp = (p.jp + (2.0_f64 / 3.0).sqrt() * dg).clamp(1.0, 20.0);
                [0, 1, 2].map(|k| tr / 3.0 + e_hat[k] * shrink)
            } else {
                e
            };
            let s_proj = e_proj.map(|ek| ek.clamp(-3.0, 2.0).exp());
            p.f = reconstruct_svd(u, s_proj, v);
        }
    }
}

#[inline]
pub(super) fn reconstruct_svd(u: super::M3, s: [f64; 3], v: super::M3) -> super::M3 {
    let mut us = super::ZERO3;
    for i in 0..3 {
        for k in 0..3 {
            us[i][k] = u[i][k] * s[k];
        }
    }
    super::mul33_t(us, v)
}

/// Deterministic 3×3 rotation-convention SVD (`A = U * diag(S) * V^T`, `det(U) = det(V) = +1`)
/// via cyclic Jacobi eigendecomposition of symmetric `A^T A` + orthonormal completion.
pub(super) fn svd33(a: super::M3) -> (super::M3, [f64; 3], super::M3) {
    let mut ata = super::mul33_ta(a, a);
    let mut v = super::ID3;
    for _ in 0..8 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let apq = ata[p][q];
            if apq.abs() < 1e-14 {
                continue;
            }
            let tau = (ata[q][q] - ata[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            let (app, aqq) = (ata[p][p], ata[q][q]);
            ata[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
            ata[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
            (ata[p][q], ata[q][p]) = (0.0, 0.0);
            let r = 3 - p - q;
            let (arp, arq) = (ata[r][p], ata[r][q]);
            ata[r][p] = c * arp - s * arq;
            ata[p][r] = ata[r][p];
            ata[r][q] = s * arp + c * arq;
            ata[q][r] = ata[r][q];
            for row in &mut v {
                let (vp, vq) = (row[p], row[q]);
                (row[p], row[q]) = (c * vp - s * vq, s * vp + c * vq);
            }
        }
    }
    let mut order = [0usize, 1, 2];
    let evals = [ata[0][0], ata[1][1], ata[2][2]];
    if evals[order[0]] < evals[order[1]] {
        order.swap(0, 1);
    }
    if evals[order[1]] < evals[order[2]] {
        order.swap(1, 2);
    }
    if evals[order[0]] < evals[order[1]] {
        order.swap(0, 1);
    }
    let (mut v_sorted, mut s) = (super::ZERO3, [0.0; 3]);
    for (col, &src) in order.iter().enumerate() {
        s[col] = evals[src].max(0.0).sqrt();
        for row in 0..3 {
            v_sorted[row][col] = v[row][src];
        }
    }
    if super::det33(v_sorted) < 0.0 {
        for row in &mut v_sorted {
            row[2] = -row[2];
        }
    }
    let av = super::mul33(a, v_sorted);
    let (mut u, mut col_ok) = (super::ID3, [false; 3]);
    for col in 0..3 {
        let len =
            (av[0][col] * av[0][col] + av[1][col] * av[1][col] + av[2][col] * av[2][col]).sqrt();
        if len > 1e-10 {
            for row in 0..3 {
                u[row][col] = av[row][col] / len;
            }
            s[col] = len;
            col_ok[col] = true;
        }
    }
    if !col_ok[0] {
        u = super::ID3;
    } else if !col_ok[1] {
        let u0 = [u[0][0], u[1][0], u[2][0]];
        let seed = if u0[0].abs() < 0.8 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let u1 = normalize3(cross3(u0, seed));
        let u2 = cross3(u0, u1);
        for r in 0..3 {
            (u[r][1], u[r][2]) = (u1[r], u2[r]);
        }
    } else if !col_ok[2] {
        let u0 = [u[0][0], u[1][0], u[2][0]];
        let u1_raw = [u[0][1], u[1][1], u[2][1]];
        let dot01 = u0[0] * u1_raw[0] + u0[1] * u1_raw[1] + u0[2] * u1_raw[2];
        let u1 = normalize3([
            u1_raw[0] - dot01 * u0[0],
            u1_raw[1] - dot01 * u0[1],
            u1_raw[2] - dot01 * u0[2],
        ]);
        let u2 = cross3(u0, u1);
        for r in 0..3 {
            (u[r][1], u[r][2]) = (u1[r], u2[r]);
        }
    }
    if super::det33(u) < 0.0 {
        for row in &mut u {
            row[2] = -row[2];
        }
        s[2] = -s[2];
    }
    (u, s, v_sorted)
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
fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if l > 1e-12 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [1.0, 0.0, 0.0]
    }
}
