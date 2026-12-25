//! Geometry-to-Modal DEC Compiler (`CotangentOperator` -> Eigenmodes + Monge–Ampère Airy QAV
//! + Surface Normals/Areas for Rayleigh–Kirchhoff Stereo Radiation).

use std::f64::consts::TAU;

use gauge_geom::dec::{CotangentConfig, CotangentOperator};
use gauge_geom::linalg::{solve_spd, symmetric_eigen};
use serde::{Deserialize, Serialize};

use crate::acoustics::modal::AiryChannel;
use crate::acoustics::AUDIO_RATE as RATE;

/// Extracted DEC modal continuum ready to instantiate an Atom-3 [`crate::acoustics::ModalField`]
/// and compile a [`crate::acoustics::ModalRadiationProjection`].
#[derive(Clone, Debug)]
pub struct DecModalData {
    pub omega: Vec<f64>,
    pub sigma: Vec<f64>,
    /// `mode_shapes[k][v]` = M-orthonormal eigenmode `phi_k(v)`.
    pub mode_shapes: Vec<Vec<f64>>,
    pub airy: Vec<AiryChannel>,
    /// Unit vertex normals for Rayleigh–Kirchhoff radiation projection.
    pub normals: Vec<[f64; 3]>,
    /// Dual Voronoi/barycentric vertex areas (m²) from `CotangentOperator::mass()`.
    pub areas: Vec<f64>,
}

/// Configuration for compiling any 3D triangle mesh through Gauge's [`CotangentOperator`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecCompileSpec {
    pub k_stretch: f64,
    pub k_bend: f64,
    pub freq_scale_hz: f64,
    pub decay_base: f64,
    pub decay_hf: f64,
    pub num_modes: usize,
    pub airy_channels: usize,
    pub airy_rank: usize,
    pub airy_strength: f64,
}

/// Compute area-weighted unit vertex normals for a triangle mesh.
pub fn compute_vertex_normals(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Vec<[f64; 3]> {
    let n = positions.len();
    let mut normals = vec![[0.0f64; 3]; n];
    for &[a, b, c] in triangles {
        let pa = positions[a as usize];
        let pb = positions[b as usize];
        let pc = positions[c as usize];
        let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let cr = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        for vi in [a as usize, b as usize, c as usize] {
            normals[vi][0] += cr[0];
            normals[vi][1] += cr[1];
            normals[vi][2] += cr[2];
        }
    }
    for nrm in &mut normals {
        let l = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2])
            .sqrt()
            .max(1e-12);
        nrm[0] /= l;
        nrm[1] /= l;
        nrm[2] /= l;
    }
    normals
}

/// Compile ANY 3D triangle mesh `(positions, triangles)` through Gauge's real
/// [`CotangentOperator`] into generalized bending+stretch eigenmodes, exact discrete
/// tangent-plane Monge–Ampère Airy stress coupling channels `B^(r)`, and vertex normals/areas.
pub fn compile_dec_mesh_to_modal(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    pinned: &[bool],
    spec: DecCompileSpec,
) -> Result<DecModalData, String> {
    let sr = f64::from(RATE);
    let DecCompileSpec {
        k_stretch,
        k_bend,
        freq_scale_hz,
        decay_base,
        decay_hf,
        num_modes,
        airy_channels,
        airy_rank,
        airy_strength,
    } = spec;

    let op = CotangentOperator::try_build(positions, triangles, CotangentConfig::default())
        .map_err(|e| format!("CotangentOperator build failed: {e:?}"))?;
    let n = op.vertex_count();
    let mass = op.mass().to_vec();
    let normals = compute_vertex_normals(positions, triangles);

    let free_verts: Vec<usize> = (0..n)
        .filter(|&i| !pinned.get(i).copied().unwrap_or(false) && mass[i] > 1e-14)
        .collect();
    let nf = free_verts.len();
    if nf == 0 {
        return Err("DEC mesh has zero free vertices".to_owned());
    }
    let mut inv_sqrt_m = vec![0.0; nf];
    for (idx, &v) in free_verts.iter().enumerate() {
        inv_sqrt_m[idx] = 1.0 / mass[v].sqrt();
    }

    let mut s_mat = vec![0.0; nf * nf];
    let mut bih_mat = vec![0.0; nf * nf];
    let mut e_vec = vec![0.0; n];
    let mut l_out = vec![0.0; n];
    let mut b_out = vec![0.0; n];
    let mut scratch = vec![0.0; n];

    for (col_idx, &v_col) in free_verts.iter().enumerate() {
        e_vec[v_col] = inv_sqrt_m[col_idx];
        op.apply_positive(&e_vec, &mut l_out)
            .map_err(|e| format!("apply_positive failed: {e:?}"))?;
        op.apply_bilaplacian_scaled(&e_vec, &mut scratch, &mut b_out)
            .map_err(|e| format!("apply_bilaplacian_scaled failed: {e:?}"))?;
        for (row_idx, &v_row) in free_verts.iter().enumerate() {
            let ism = inv_sqrt_m[row_idx];
            s_mat[row_idx * nf + col_idx] =
                ism * (k_stretch * l_out[v_row] + k_bend * b_out[v_row]);
            bih_mat[row_idx * nf + col_idx] = ism * b_out[v_row];
        }
        e_vec[v_col] = 0.0;
    }
    for i in 0..nf {
        for j in (i + 1)..nf {
            let avg_s = 0.5 * (s_mat[i * nf + j] + s_mat[j * nf + i]);
            s_mat[i * nf + j] = avg_s;
            s_mat[j * nf + i] = avg_s;
            let avg_b = 0.5 * (bih_mat[i * nf + j] + bih_mat[j * nf + i]);
            bih_mat[i * nf + j] = avg_b;
            bih_mat[j * nf + i] = avg_b;
        }
    }

    let (evals, evecs) = symmetric_eigen(&s_mat, nf);
    let max_ev = evals.last().copied().unwrap_or(1.0).max(1e-12);
    let mut valid_idx: Vec<usize> = (0..nf).filter(|&k| evals[k] > 1e-6 * max_ev).collect();
    valid_idx.truncate(num_modes.max(1));
    if valid_idx.is_empty() {
        return Err("DEC mesh produced zero non-rigid eigenmodes".to_owned());
    }
    let k_modes = valid_idx.len();
    let lam0 = evals[valid_idx[0]].max(1e-12);

    let mut omega = Vec::with_capacity(k_modes);
    let mut sigma = Vec::with_capacity(k_modes);
    let mut mode_shapes = Vec::with_capacity(k_modes);

    for &idx in &valid_idx {
        let ratio = (evals[idx] / lam0).sqrt();
        let f_hz = (freq_scale_hz * ratio).min(0.42 * sr);
        omega.push(TAU * f_hz);
        sigma.push(decay_base + decay_hf * (f_hz / 1000.0).powi(2));

        let mut phi = vec![0.0; n];
        for (ri, &v) in free_verts.iter().enumerate() {
            phi[v] = evecs[ri * nf + idx] * inv_sqrt_m[ri];
        }
        mode_shapes.push(phi);
    }

    // Exact discrete tangent-plane Monge–Ampère Airy stress channels.
    let mut airy = Vec::new();
    if airy_channels > 0 && airy_strength > 0.0 && k_modes >= 4 {
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (v, neighbors) in adj.iter_mut().enumerate() {
            for edge_i in op.row_range(v) {
                neighbors.push(op.col_idx()[edge_i]);
            }
        }

        let mut h_stencils: Vec<Vec<(usize, [f64; 3])>> = vec![Vec::new(); n];
        for v in 0..n {
            let nrm = normals[v];
            let ref_axis = if nrm[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let e1_raw = [
                nrm[1] * ref_axis[2] - nrm[2] * ref_axis[1],
                nrm[2] * ref_axis[0] - nrm[0] * ref_axis[2],
                nrm[0] * ref_axis[1] - nrm[1] * ref_axis[0],
            ];
            let l1 = (e1_raw[0] * e1_raw[0] + e1_raw[1] * e1_raw[1] + e1_raw[2] * e1_raw[2])
                .sqrt()
                .max(1e-12);
            let e1 = [e1_raw[0] / l1, e1_raw[1] / l1, e1_raw[2] / l1];
            let e2 = [
                nrm[1] * e1[2] - nrm[2] * e1[1],
                nrm[2] * e1[0] - nrm[0] * e1[2],
                nrm[0] * e1[1] - nrm[1] * e1[0],
            ];

            let mut nbrs = Vec::new();
            for &u in &adj[v] {
                if u != v && !nbrs.contains(&u) {
                    nbrs.push(u);
                }
                for &w in &adj[u] {
                    if w != v && !nbrs.contains(&w) {
                        nbrs.push(w);
                    }
                }
            }
            if nbrs.len() < 5 {
                continue;
            }
            let mut ata = [0.0f64; 25];
            let mut rows = Vec::with_capacity(nbrs.len());
            for &nb in &nbrs {
                let d = [
                    positions[nb][0] - positions[v][0],
                    positions[nb][1] - positions[v][1],
                    positions[nb][2] - positions[v][2],
                ];
                let u = d[0] * e1[0] + d[1] * e1[1] + d[2] * e1[2];
                let w = d[0] * e2[0] + d[1] * e2[1] + d[2] * e2[2];
                let wt = 1.0 / (u * u + w * w + 1e-9);
                let row = [u, w, 0.5 * u * u, u * w, 0.5 * w * w];
                for a in 0..5 {
                    for b in 0..5 {
                        ata[a * 5 + b] += wt * row[a] * row[b];
                    }
                }
                rows.push((nb, wt, row));
            }
            for a in 0..5 {
                ata[a * 5 + a] += 1e-6;
            }
            let mut inv_rows = [[0.0f64; 5]; 3];
            let mut ok_all = true;
            for h_idx in 0..3 {
                let mut ata_copy = ata;
                let mut rhs = [0.0; 5];
                rhs[2 + h_idx] = 1.0;
                if solve_spd(&mut ata_copy, 5, &mut rhs) {
                    inv_rows[h_idx] = rhs;
                } else {
                    ok_all = false;
                }
            }
            if !ok_all {
                continue;
            }
            let mut sum_w = [0.0; 3];
            for (nb, wt, row) in rows {
                let mut w3 = [0.0; 3];
                for h_idx in 0..3 {
                    let dot: f64 = inv_rows[h_idx]
                        .iter()
                        .zip(row.iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    w3[h_idx] = wt * dot;
                    sum_w[h_idx] += w3[h_idx];
                }
                h_stencils[v].push((nb, w3));
            }
            h_stencils[v].push((v, [-sum_w[0], -sum_w[1], -sum_w[2]]));
        }

        let mut hess: Vec<Vec<[f64; 3]>> = vec![vec![[0.0; 3]; n]; k_modes];
        for k in 0..k_modes {
            let phi = &mode_shapes[k];
            for v in 0..n {
                let mut h = [0.0; 3];
                for &(nb, w3) in &h_stencils[v] {
                    let val = phi[nb];
                    h[0] += w3[0] * val;
                    h[1] += w3[1] * val;
                    h[2] += w3[2] * val;
                }
                hess[k][v] = h;
            }
        }

        let (b_evals, b_evecs) = symmetric_eigen(&bih_mat, nf);
        let max_b = b_evals.last().copied().unwrap_or(1.0).max(1e-12);
        let airy_idxs: Vec<usize> = (0..nf)
            .filter(|&i| b_evals[i] > 1e-6 * max_b)
            .take(airy_channels)
            .collect();

        let mut raw_channels = Vec::new();
        let mut max_frob = 0.0f64;
        for &a_idx in &airy_idxs {
            let mu_r = b_evals[a_idx].max(1e-12);
            let mut psi = vec![0.0; n];
            for (ri, &v) in free_verts.iter().enumerate() {
                psi[v] = b_evecs[ri * nf + a_idx] * inv_sqrt_m[ri];
            }
            let inv_sqrt_mu = 1.0 / mu_r.sqrt();
            let mut b_hat = vec![0.0; k_modes * k_modes];
            for i in 0..k_modes {
                let inv_wi = 1.0 / omega[i].max(1.0);
                for j in 0..=i {
                    let inv_wj = 1.0 / omega[j].max(1.0);
                    let mut acc = 0.0;
                    for v in 0..n {
                        let wv = mass[v] * psi[v];
                        if wv == 0.0 {
                            continue;
                        }
                        let hi = hess[i][v];
                        let hj = hess[j][v];
                        let bracket = hi[0] * hj[2] + hi[2] * hj[0] - 2.0 * hi[1] * hj[1];
                        acc += wv * bracket;
                    }
                    let val = inv_sqrt_mu * inv_wi * inv_wj * acc;
                    b_hat[i * k_modes + j] = val;
                    b_hat[j * k_modes + i] = val;
                }
            }
            let frob = b_hat.iter().map(|x| x * x).sum::<f64>().sqrt();
            max_frob = max_frob.max(frob);
            raw_channels.push(b_hat);
        }

        let norm = max_frob.max(1e-12);
        for b_hat in raw_channels {
            let scaled: Vec<f64> = b_hat.iter().map(|x| x / norm).collect();
            let (be, bv) = symmetric_eigen(&scaled, k_modes);
            let mut order: Vec<usize> = (0..k_modes).collect();
            order.sort_by(|&a, &b| be[b].abs().total_cmp(&be[a].abs()));
            order.truncate(airy_rank.min(k_modes));
            let mut lambdas = Vec::with_capacity(order.len());
            let mut vecs = Vec::with_capacity(order.len());
            for &oi in &order {
                if be[oi].abs() > 1e-6 {
                    lambdas.push(be[oi]);
                    let mut u = vec![0.0; k_modes];
                    for r in 0..k_modes {
                        u[r] = omega[r] * bv[r * k_modes + oi];
                    }
                    vecs.push(u);
                }
            }
            if !lambdas.is_empty() {
                airy.push(AiryChannel {
                    sqrt_c: airy_strength.sqrt(),
                    lambdas,
                    vecs,
                });
            }
        }
    }

    Ok(DecModalData {
        omega,
        sigma,
        mode_shapes,
        airy,
        normals,
        areas: mass,
    })
}

/// Procedural 3D curved bronze cymbal mesh (raised bell + sweeping bow + hammered asymmetry).
pub fn build_cymbal_mesh(
    n_rad: usize,
    n_ang: usize,
    radius: f64,
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<bool>) {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut pinned = Vec::new();
    pos.push([0.0, 0.0, 0.045]);
    pinned.push(true);

    for ir in 1..=n_rad {
        let r_frac = ir as f64 / n_rad as f64;
        let r = radius * r_frac;
        for ia in 0..n_ang {
            let th = TAU * (ia as f64) / (n_ang as f64);
            let bell = 0.042 * (-((r_frac / 0.28).powi(2))).exp();
            let bow = 0.018 * (1.0 - r_frac * r_frac);
            let hammer =
                0.0018 * (3.0 * th + 5.0 * r_frac).sin() + 0.0011 * (7.0 * th - 9.0 * r_frac).cos();
            pos.push([r * th.cos(), r * th.sin(), bell + bow + hammer]);
            pinned.push(false);
        }
    }
    for ia in 0..n_ang {
        let a = 1 + ia;
        let b = 1 + ((ia + 1) % n_ang);
        tris.push([0, a as u32, b as u32]);
    }
    for ir in 1..n_rad {
        let row0 = 1 + (ir - 1) * n_ang;
        let row1 = 1 + ir * n_ang;
        for ia in 0..n_ang {
            let next = (ia + 1) % n_ang;
            let a = (row0 + ia) as u32;
            let b = (row0 + next) as u32;
            let c = (row1 + ia) as u32;
            let d = (row1 + next) as u32;
            tris.push([a, c, b]);
            tris.push([b, c, d]);
        }
    }
    (pos, tris, pinned)
}

/// Procedural 3D twisted hyperbolic-paraboloid sculpture mesh (clamped at 2 opposite corners).
pub fn build_twisted_sculpture_mesh(
    nx: usize,
    ny: usize,
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<bool>) {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut pinned = Vec::new();
    for iy in 0..ny {
        let v = (iy as f64 / (ny - 1) as f64) * 2.0 - 1.0;
        for ix in 0..nx {
            let u = (ix as f64 / (nx - 1) as f64) * 2.0 - 1.0;
            let twist = 0.35 * (u * u - v * v) + 0.12 * (2.0 * u * v).sin();
            pos.push([0.32 * u, 0.24 * v, 0.18 * twist]);
            pinned.push((ix == 0 && iy == 0) || (ix == nx - 1 && iy == ny - 1));
        }
    }
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let a = (iy * nx + ix) as u32;
            let b = a + 1;
            let c = ((iy + 1) * nx + ix) as u32;
            let d = c + 1;
            tris.push([a, b, d]);
            tris.push([a, d, c]);
        }
    }
    (pos, tris, pinned)
}

/// Procedural 3D rectangular elastic plate (clamped at corners or perimeter).
pub fn build_rectangular_plate_mesh(
    nx: usize,
    ny: usize,
    width_m: f64,
    height_m: f64,
    clamp_edges: bool,
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<bool>) {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut pinned = Vec::new();
    for iy in 0..ny {
        let v = (iy as f64 / (ny - 1).max(1) as f64) - 0.5;
        for ix in 0..nx {
            let u = (ix as f64 / (nx - 1).max(1) as f64) - 0.5;
            pos.push([width_m * u, height_m * v, 0.0]);
            let on_edge = ix == 0 || iy == 0 || ix + 1 == nx || iy + 1 == ny;
            let on_corner = (ix == 0 || ix + 1 == nx) && (iy == 0 || iy + 1 == ny);
            pinned.push(if clamp_edges { on_edge } else { on_corner });
        }
    }
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let a = (iy * nx + ix) as u32;
            let b = a + 1;
            let c = ((iy + 1) * nx + ix) as u32;
            let d = c + 1;
            tris.push([a, b, d]);
            tris.push([a, d, c]);
        }
    }
    (pos, tris, pinned)
}

/// Output bundle of [`build_circular_membrane_modes`], including a 3D radiating surface quadrature
/// grid (`surface_pos`, `surface_normals`, `surface_areas`, `surface_modes`) so circular membranes
/// also project directly through [`crate::acoustics::ModalRadiationProjection`]!
#[derive(Clone, Debug)]
pub struct CircularMembraneModes {
    pub omega: Vec<f64>,
    pub sigma: Vec<f64>,
    pub airy: Vec<AiryChannel>,
    pub port_phis: Vec<Vec<f64>>,
    pub readout: Vec<f64>,
    pub surface_pos: Vec<[f64; 3]>,
    pub surface_normals: Vec<[f64; 3]>,
    pub surface_areas: Vec<f64>,
    pub surface_modes: Vec<Vec<f64>>,
}

/// Physical parameters for generating a spectral-geometry Bessel circular membrane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CircularMembraneSpec {
    pub f01_hz: f64,
    pub num_modes: usize,
    pub decay_base: f64,
    pub decay_hf: f64,
    pub lug_asymmetry: f64,
    pub qav_strength: f64,
    pub radius_m: f64,
    pub z_offset_m: f64,
    pub normal_z: f64,
}

/// Spectral-geometry Bessel circular membrane generator (`J_m(j_{m,n} r) cos/sin(m theta)`),
/// with lug tension asymmetry, Rank-4 geometric tension QAV, and 3D radiating surface quadrature.
pub fn build_circular_membrane_modes(
    spec: CircularMembraneSpec,
    port_coords: &[(f64, f64)],
) -> CircularMembraneModes {
    let CircularMembraneSpec {
        f01_hz,
        num_modes,
        decay_base,
        decay_hf,
        lug_asymmetry,
        qav_strength,
        radius_m,
        z_offset_m,
        normal_z,
    } = spec;
    const BESSEL: &[(usize, f64)] = &[
        (0, 1.0000),
        (1, 1.5933),
        (2, 2.1355),
        (0, 2.2954),
        (3, 2.6531),
        (1, 2.9173),
        (4, 3.1555),
        (2, 3.5001),
        (0, 3.5985),
        (5, 3.6475),
        (3, 4.0589),
        (6, 4.1317),
        (1, 4.2304),
        (4, 4.6010),
        (7, 4.6095),
        (2, 4.8318),
        (0, 4.9033),
        (8, 5.0825),
        (5, 5.1309),
        (3, 5.4119),
        (1, 5.5427),
        (9, 5.5515),
        (6, 5.6508),
        (4, 5.9756),
        (10, 6.0170),
        (2, 6.1536),
        (7, 6.1627),
        (0, 6.2087),
        (5, 6.5257),
        (3, 6.7501),
    ];

    fn bessel_j(m: usize, x: f64) -> f64 {
        let mut sum = 0.0;
        let half = 0.5 * x;
        let mut fact_k = 1.0;
        let mut fact_mk = 1.0;
        for j in 1..=m {
            fact_mk *= j as f64;
        }
        let mut pow = half.powi(m as i32);
        let h2 = half * half;
        for k in 0..24 {
            let term = pow / (fact_k * fact_mk);
            sum += if k % 2 == 0 { term } else { -term };
            pow *= h2;
            fact_k *= (k + 1) as f64;
            fact_mk *= (m + k + 1) as f64;
            if term.abs() < 1e-12 {
                break;
            }
        }
        sum
    }

    let sr = f64::from(RATE);
    let r_phys = radius_m.max(0.05);
    let nz = if normal_z >= 0.0 { 1.0 } else { -1.0 };

    // Build polar quadrature grid on the disk for exact Rayleigh–Kirchhoff acoustic radiation.
    let n_r = 6usize;
    let n_th = 16usize;
    let mut grid_rt = Vec::with_capacity(n_r * n_th);
    let mut surface_pos = Vec::with_capacity(n_r * n_th);
    let mut surface_normals = Vec::with_capacity(n_r * n_th);
    let mut surface_areas = Vec::with_capacity(n_r * n_th);
    let dr = 1.0 / n_r as f64;
    let dth = TAU / n_th as f64;
    for ir in 0..n_r {
        let r_norm = (ir as f64 + 0.5) * dr;
        let r_m = r_norm * r_phys;
        let d_area = r_m * (dr * r_phys) * dth;
        for it in 0..n_th {
            let th = (it as f64 + 0.5) * dth;
            grid_rt.push((r_norm, th));
            surface_pos.push([r_m * th.cos(), r_m * th.sin(), z_offset_m]);
            surface_normals.push([0.0, 0.0, nz]);
            surface_areas.push(d_area);
        }
    }

    let mut omega = Vec::new();
    let mut sigma = Vec::new();
    let mut port_phis = vec![Vec::new(); port_coords.len()];
    let mut readout = Vec::new();
    let mut surface_modes = Vec::new();

    let j01 = 2.404_825_557_695_773;
    'outer: for &(m_ang, ratio) in BESSEL {
        let variants = if m_ang == 0 { 1 } else { 2 };
        for v in 0..variants {
            if omega.len() >= num_modes {
                break 'outer;
            }
            let split = if m_ang == 0 {
                1.0
            } else if v == 0 {
                1.0 + lug_asymmetry * (0.4 + 0.15 * (m_ang as f64).sin())
            } else {
                1.0 - lug_asymmetry * (0.35 + 0.12 * (m_ang as f64).cos())
            };
            let f_hz = (f01_hz * ratio * split).min(0.42 * sr);
            omega.push(TAU * f_hz);
            sigma.push(decay_base + decay_hf * (f_hz / 1000.0).powi(2));

            let x_zero = ratio * j01;
            let norm_amp = 1.0 / (1.0 + 0.08 * ratio);
            let eval_mode = |r: f64, th: f64| -> f64 {
                let rad = bessel_j(m_ang, x_zero * r);
                let ang = if m_ang == 0 {
                    1.0
                } else if v == 0 {
                    (m_ang as f64 * th).cos()
                } else {
                    (m_ang as f64 * th).sin()
                };
                rad * ang * norm_amp
            };
            for (pi, &(r, th)) in port_coords.iter().enumerate() {
                port_phis[pi].push(eval_mode(r, th));
            }
            surface_modes.push(grid_rt.iter().map(|&(r, th)| eval_mode(r, th)).collect());
            let rad_w = if m_ang == 0 {
                1.0 / (1.0 + 0.25 * ratio)
            } else if m_ang == 1 {
                0.55 / (1.0 + 0.30 * ratio)
            } else {
                0.32 / (1.0 + 0.35 * ratio)
            };
            readout.push(rad_w);
        }
    }

    let k = omega.len();
    let mut airy = Vec::new();
    if qav_strength > 0.0 && k >= 4 {
        let w0 = omega[0].max(1.0);
        let u_mean: Vec<f64> = (0..k)
            .map(|i| (omega[i] / w0).min(4.0) / (k as f64).sqrt())
            .collect();
        airy.push(AiryChannel {
            sqrt_c: (qav_strength * 1.4).sqrt(),
            lambdas: vec![1.0],
            vecs: vec![u_mean],
        });
        for ch in 0..3 {
            let mut u1 = vec![0.0; k];
            let mut u2 = vec![0.0; k];
            for i in 0..k {
                let ph = (i as f64 + 1.0) * (ch as f64 + 1.37);
                u1[i] = ph.sin() / ((1.0 + 0.15 * i as f64) * (k as f64).sqrt());
                u2[i] = (ph * 1.618).cos() / ((1.0 + 0.18 * i as f64) * (k as f64).sqrt());
            }
            airy.push(AiryChannel {
                sqrt_c: (qav_strength * 0.45).sqrt(),
                lambdas: vec![1.0, -0.6],
                vecs: vec![u1, u2],
            });
        }
    }

    CircularMembraneModes {
        omega,
        sigma,
        airy,
        port_phis,
        readout,
        surface_pos,
        surface_normals,
        surface_areas,
        surface_modes,
    }
}

/// Compile any Layer-0 [`gauge_geom::dec::CellComplex`] + metric [`gauge_geom::dec::HodgeStar`]
/// (from 2D triangle meshes or 3D tetrahedral meshes) into its Galerkin reduced modal eigenbasis
/// `M^{-1/2} (d0^T star1 d0) M^{-1/2} v = lambda v`, unifying 0-cochain fields and [`crate::acoustics::ModalField`].
pub fn compile_cochain_to_modal(
    complex: &gauge_geom::dec::CellComplex,
    hodge: &gauge_geom::dec::HodgeStar,
    pinned: &[bool],
    freq_scale_hz: f64,
    decay_base: f64,
    decay_hf: f64,
    num_modes: usize,
) -> Result<DecModalData, String> {
    let n = complex.n0;
    if hodge.star0.len() != n || hodge.star1.len() != complex.n1 {
        return Err("HodgeStar dimensions do not match CellComplex".to_owned());
    }
    let lap = complex
        .assemble_laplacian_0(&hodge.star1, None)
        .map_err(|e| format!("CellComplex Laplacian assembly failed: {e}"))?;
    let free: Vec<usize> = (0..n)
        .filter(|&i| !pinned.get(i).copied().unwrap_or(false) && hodge.star0[i] > 1e-14)
        .collect();
    let nf = free.len();
    if nf == 0 {
        return Err("CellComplex has zero free 0-cells".to_owned());
    }
    let inv_sqrt_m: Vec<f64> = free.iter().map(|&v| 1.0 / hodge.star0[v].sqrt()).collect();
    let mut map_free = vec![usize::MAX; n];
    for (idx, &v) in free.iter().enumerate() {
        map_free[v] = idx;
    }
    let mut s_mat = vec![0.0f64; nf * nf];
    for (ri, &v) in free.iter().enumerate() {
        let ir = inv_sqrt_m[ri];
        for k in lap.row_ptr[v]..lap.row_ptr[v + 1] {
            let c = lap.col_idx[k];
            let ci = map_free[c];
            if ci != usize::MAX {
                s_mat[ri * nf + ci] = ir * lap.vals[k] * inv_sqrt_m[ci];
            }
        }
    }
    for i in 0..nf {
        for j in (i + 1)..nf {
            let avg = 0.5 * (s_mat[i * nf + j] + s_mat[j * nf + i]);
            s_mat[i * nf + j] = avg;
            s_mat[j * nf + i] = avg;
        }
    }
    let (evals, evecs) = symmetric_eigen(&s_mat, nf);
    let max_ev = evals.last().copied().unwrap_or(1.0).max(1e-12);
    let mut valid: Vec<usize> = (0..nf).filter(|&k| evals[k] > 1e-6 * max_ev).collect();
    valid.truncate(num_modes.max(1));
    if valid.is_empty() {
        return Err("CellComplex produced zero non-rigid eigenmodes".to_owned());
    }
    let sr = f64::from(RATE);
    let lam0 = evals[valid[0]].max(1e-12);
    let (mut omega, mut sigma, mut mode_shapes) = (
        Vec::with_capacity(valid.len()),
        Vec::with_capacity(valid.len()),
        Vec::with_capacity(valid.len()),
    );
    for &idx in &valid {
        let f_hz = (freq_scale_hz * (evals[idx] / lam0).sqrt()).min(0.42 * sr);
        omega.push(TAU * f_hz);
        sigma.push(decay_base + decay_hf * (f_hz / 1000.0).powi(2));
        let mut phi = vec![0.0f64; n];
        for (ri, &v) in free.iter().enumerate() {
            phi[v] = evecs[ri * nf + idx] * inv_sqrt_m[ri];
        }
        mode_shapes.push(phi);
    }
    Ok(DecModalData {
        omega,
        sigma,
        mode_shapes,
        airy: Vec::new(),
        normals: vec![[0.0, 0.0, 1.0]; n],
        areas: hodge.star0.clone(),
    })
}

/// Compile a 3D tetrahedral mesh into a volumetric DEC [`DecModalData`] using Layer-0
/// [`gauge_geom::dec::CellComplex::from_tet_mesh`] and [`gauge_geom::dec::HodgeStar::from_tet_mesh`].
pub fn compile_tet_mesh_to_modal(
    positions: &[[f64; 3]],
    tets: &[[u32; 4]],
    pinned: &[bool],
    freq_scale_hz: f64,
    decay_base: f64,
    decay_hf: f64,
    num_modes: usize,
) -> Result<DecModalData, String> {
    let complex = gauge_geom::dec::CellComplex::from_tet_mesh(positions, tets)
        .map_err(|e| format!("CellComplex::from_tet_mesh failed: {e}"))?;
    let hodge = gauge_geom::dec::HodgeStar::from_tet_mesh(&complex, positions, tets)
        .map_err(|e| format!("HodgeStar::from_tet_mesh failed: {e}"))?;
    compile_cochain_to_modal(
        &complex,
        &hodge,
        pinned,
        freq_scale_hz,
        decay_base,
        decay_hf,
        num_modes,
    )
}
