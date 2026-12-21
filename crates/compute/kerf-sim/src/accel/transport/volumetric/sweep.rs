//! 3D Amanatides–Woo DDA volumetric segment tracing and 3-level nested octahedral Radiance
//! Cascades sweep (with Track 19 non-exponential Gamma transmittance and static-depth-gated
//! Osborne–Sannikov Trilinear Fix).

use rayon::prelude::*;

#[derive(Clone, Copy)]
pub(super) struct Rc3dEnv {
    pub sky: [f64; 3],
    pub ground: [f64; 3],
}

#[derive(Clone, Copy)]
pub(super) struct Rc3dField<'a> {
    pub dims: [usize; 3],
    pub h: f64,
    pub sigma_t: &'a [f64],
    pub clumping: Option<&'a [f32]>,
    pub total_src: &'a [[f64; 3]],
}

pub(super) fn build_rc3d_direction_levels() -> [Vec<[f64; 3]>; 3] {
    fn emit_quad(u0: f64, v0: f64, span: f64, depth: usize, s: [f64; 3], out: &mut Vec<[f64; 3]>) {
        if depth == 0 {
            let cos_t = u0 + 0.5 * span;
            let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
            let phi = (v0 + 0.5 * span) * (0.5 * std::f64::consts::PI);
            out.push([
                s[0] * sin_t * phi.cos(),
                s[1] * cos_t,
                s[2] * sin_t * phi.sin(),
            ]);
        } else {
            let hs = 0.5 * span;
            emit_quad(u0, v0, hs, depth - 1, s, out);
            emit_quad(u0 + hs, v0, hs, depth - 1, s, out);
            emit_quad(u0, v0 + hs, hs, depth - 1, s, out);
            emit_quad(u0 + hs, v0 + hs, hs, depth - 1, s, out);
        }
    }
    let build = |level: usize| {
        let mut dirs = Vec::with_capacity(8 << (2 * level));
        for oct in 0..8usize {
            let s = [
                if (oct & 1) != 0 { 1.0 } else { -1.0 },
                if (oct & 2) != 0 { 1.0 } else { -1.0 },
                if (oct & 4) != 0 { 1.0 } else { -1.0 },
            ];
            emit_quad(0.0, 0.0, 1.0, level, s, &mut dirs);
        }
        dirs
    };
    [build(0), build(1), build(2)]
}

#[inline]
pub(super) fn trace_segment_3d_rgb(
    field: &Rc3dField<'_>,
    p0: [f64; 3],
    p1: [f64; 3],
    accum_rgb: bool,
) -> ([f64; 3], f64, bool) {
    let [nx, ny, nz] = field.dims;
    let h = field.h;
    let sigma_t = field.sigma_t;
    let clumping = field.clumping;
    let total_src = field.total_src;
    let v = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let seg = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if seg <= 1e-12 {
        return ([0.0; 3], 1.0, false);
    }
    let d = [v[0] / seg, v[1] / seg, v[2] / seg];
    let lim = [nx as f64, ny as f64, nz as f64];

    let mut t_enter = 0.0;
    let mut t_exit = seg;
    let mut exited = false;
    for a in 0..3 {
        if d[a].abs() < 1e-14 {
            if p0[a] < 0.0 || p0[a] > lim[a] {
                return ([0.0; 3], 1.0, true);
            }
            continue;
        }
        let inv = 1.0 / d[a];
        let (t0, t1) = (-p0[a] * inv, (lim[a] - p0[a]) * inv);
        let (tmin, tmax) = if t0 < t1 { (t0, t1) } else { (t1, t0) };
        if tmin > t_enter {
            t_enter = tmin;
        }
        if tmax < t_exit {
            t_exit = tmax;
            exited = true;
        }
        if t_enter > t_exit {
            return ([0.0; 3], 1.0, true);
        }
    }
    if t_exit <= t_enter + 1e-12 {
        return ([0.0; 3], 1.0, exited);
    }

    let s0 = t_enter + (1e-9_f64).min(0.25 * (t_exit - t_enter));
    let mut ix = ((p0[0] + d[0] * s0).floor() as isize).clamp(0, nx as isize - 1);
    let mut iy = ((p0[1] + d[1] * s0).floor() as isize).clamp(0, ny as isize - 1);
    let mut iz = ((p0[2] + d[2] * s0).floor() as isize).clamp(0, nz as isize - 1);
    let (sx, sy, sz): (isize, isize, isize) = (
        if d[0] > 0.0 { 1 } else { -1 },
        if d[1] > 0.0 { 1 } else { -1 },
        if d[2] > 0.0 { 1 } else { -1 },
    );
    let (tdx, tdy, tdz) = (
        if d[0].abs() > 1e-14 {
            1.0 / d[0].abs()
        } else {
            f64::INFINITY
        },
        if d[1].abs() > 1e-14 {
            1.0 / d[1].abs()
        } else {
            f64::INFINITY
        },
        if d[2].abs() > 1e-14 {
            1.0 / d[2].abs()
        } else {
            f64::INFINITY
        },
    );
    let mut tmx = if d[0].abs() > 1e-14 {
        ((if d[0] > 0.0 { ix + 1 } else { ix }) as f64 - p0[0]) / d[0]
    } else {
        f64::INFINITY
    };
    let mut tmy = if d[1].abs() > 1e-14 {
        ((if d[1] > 0.0 { iy + 1 } else { iy }) as f64 - p0[1]) / d[1]
    } else {
        f64::INFINITY
    };
    let mut tmz = if d[2].abs() > 1e-14 {
        ((if d[2] > 0.0 { iz + 1 } else { iz }) as f64 - p0[2]) / d[2]
    } else {
        f64::INFINITY
    };

    let mut t_cur = t_enter;

    if let Some(cb) = clumping {
        // Track 19: Semigroup-invariant 2-point Generalized Gauss-Laguerre quadrature for
        // correlated Gamma(k = 1/beta, scale = beta) optical-depth fluctuations.
        // Nodes: lam_pm = 1 + beta +- sqrt(beta * (1 + beta)) > 0 (exact through 3rd moment),
        // computed via lam_m = (1 + beta) / (1 + beta + disc) to prevent cancellation.
        // Integrating two correlated Beer-Lambert channels along the ray is strictly invariant
        // under arbitrary voxel subdivision and satisfies exact white-furnace conservation.
        let mut l_m = [0.0f64; 3];
        let mut l_p = [0.0f64; 3];
        let mut b_m = 1.0f64;
        let mut b_p = 1.0f64;
        let mut tau_sum = 0.0f64;
        let mut beta_tau_sum = 0.0f64;

        let combine = |l_m: [f64; 3],
                       l_p: [f64; 3],
                       b_m: f64,
                       b_p: f64,
                       tau_sum: f64,
                       beta_tau_sum: f64|
         -> ([f64; 3], f64) {
            let beta_bar = if tau_sum > 1e-12 {
                (beta_tau_sum / tau_sum).clamp(0.0, 2.0)
            } else {
                0.0
            };
            let ratio = (beta_bar / (1.0 + beta_bar)).sqrt();
            let w_m = 0.5 + 0.5 * ratio;
            let w_p = 0.5 - 0.5 * ratio;
            (
                [
                    w_m * l_m[0] + w_p * l_p[0],
                    w_m * l_m[1] + w_p * l_p[1],
                    w_m * l_m[2] + w_p * l_p[2],
                ],
                w_m * b_m + w_p * b_p,
            )
        };

        while t_cur < t_exit - 1e-12 {
            let t_next = tmx.min(tmy).min(tmz).min(t_exit);
            let ds_world = (t_next - t_cur).max(0.0) * h;
            if ds_world > 0.0 {
                let cid = ((iz as usize) * ny + (iy as usize)) * nx + (ix as usize);
                let st = sigma_t[cid];
                let dtau = st * ds_world;
                let beta = f64::from(cb[cid].clamp(0.0, 2.0));
                tau_sum += dtau;
                beta_tau_sum += beta * dtau;
                let disc = (beta * (1.0 + beta)).sqrt();
                let lam_p = 1.0 + beta + disc;
                let lam_m = (1.0 + beta) / lam_p;

                let dt_m = lam_m * dtau;
                let dt_p = lam_p * dtau;
                let bs_m = (-dt_m).exp();
                let bs_p = (-dt_p).exp();
                if accum_rgb {
                    let src = total_src[cid];
                    let (coeff_m, coeff_p) = if st > 1e-12 {
                        (-(-dt_m).exp_m1() / st, -(-dt_p).exp_m1() / st)
                    } else {
                        (ds_world, ds_world)
                    };
                    let fm = b_m * coeff_m;
                    let fp = b_p * coeff_p;
                    l_m[0] += fm * src[0];
                    l_m[1] += fm * src[1];
                    l_m[2] += fm * src[2];
                    l_p[0] += fp * src[0];
                    l_p[1] += fp * src[1];
                    l_p[2] += fp * src[2];
                }
                b_m *= bs_m;
                b_p *= bs_p;
                if b_m < 1e-12 && b_p < 1e-12 {
                    let (l_out, _) = combine(l_m, l_p, 0.0, 0.0, tau_sum, beta_tau_sum);
                    return (l_out, 0.0, false);
                }
            }
            t_cur = t_next;
            if tmx <= tmy && tmx <= tmz {
                ix += sx;
                tmx += tdx;
            } else if tmy <= tmz {
                iy += sy;
                tmy += tdy;
            } else {
                iz += sz;
                tmz += tdz;
            }
            if ix < 0
                || ix >= nx as isize
                || iy < 0
                || iy >= ny as isize
                || iz < 0
                || iz >= nz as isize
            {
                let (l_out, b_out) = combine(l_m, l_p, b_m, b_p, tau_sum, beta_tau_sum);
                return (l_out, b_out, true);
            }
        }
        let (l_out, b_out) = combine(l_m, l_p, b_m, b_p, tau_sum, beta_tau_sum);
        return (l_out, b_out, exited);
    }

    let mut l_acc = [0.0f64; 3];
    let mut b_acc = 1.0;

    while t_cur < t_exit - 1e-12 {
        let t_next = tmx.min(tmy).min(tmz).min(t_exit);
        let ds_world = (t_next - t_cur).max(0.0) * h;
        if ds_world > 0.0 {
            let cid = ((iz as usize) * ny + (iy as usize)) * nx + (ix as usize);
            let st = sigma_t[cid];
            let dtau = st * ds_world;
            let bs = (-dtau).exp();
            if accum_rgb {
                let coeff = if st > 1e-12 {
                    -(-dtau).exp_m1() / st
                } else {
                    ds_world
                };
                let src = total_src[cid];
                let f = b_acc * coeff;
                l_acc[0] += f * src[0];
                l_acc[1] += f * src[1];
                l_acc[2] += f * src[2];
            }
            b_acc *= bs;
            if b_acc < 1e-12 {
                return (l_acc, 0.0, false);
            }
        }
        t_cur = t_next;
        if tmx <= tmy && tmx <= tmz {
            ix += sx;
            tmx += tdx;
        } else if tmy <= tmz {
            iy += sy;
            tmy += tdy;
        } else {
            iz += sz;
            tmz += tdz;
        }
        if ix < 0 || ix >= nx as isize || iy < 0 || iy >= ny as isize || iz < 0 || iz >= nz as isize
        {
            return (l_acc, b_acc, true);
        }
    }
    (l_acc, b_acc, exited)
}

pub(super) fn rc3d_sweep_rgb(
    field: &Rc3dField<'_>,
    dir_levels: &[Vec<[f64; 3]>; 3],
    env_cfg: Rc3dEnv,
    include_env: bool,
    bilinear_fix: bool,
) -> Vec<[f64; 3]> {
    let [nx, ny, nz] = field.dims;
    let t_starts = [0.0, 1.5, 6.0];
    let max_reach = ((nx * nx + ny * ny + nz * nz) as f64).sqrt() + 2.0;

    let mut upper_l: Vec<[f64; 3]> = Vec::new();
    let mut upper_b: Vec<f64> = Vec::new();
    let mut upper_dims = [0usize; 3];
    let mut upper_a = 0usize;
    let mut upper_sp = 0.0;
    let mut upper_t = 0.0;

    let env_for = |d: [f64; 3]| -> [f64; 3] {
        if !include_env {
            [0.0; 3]
        } else if d[1] >= 0.0 {
            env_cfg.sky
        } else {
            env_cfg.ground
        }
    };

    for c in (0..3usize).rev() {
        let sp = (1usize << c) as f64;
        let pd = [nx >> c, ny >> c, nz >> c];
        let np = pd[0] * pd[1] * pd[2];
        let a_n = dir_levels[c].len();
        let t0 = t_starts[c];
        let mut cur_l = vec![[0.0; 3]; np * a_n];
        let mut cur_b = vec![0.0; np * a_n];

        if c == 2 {
            let dirs = &dir_levels[2];
            cur_l
                .par_chunks_mut(a_n)
                .zip(cur_b.par_chunks_mut(a_n))
                .enumerate()
                .for_each(|(pid, (l_row, b_row))| {
                    let orig = [
                        ((pid % pd[0]) as f64 + 0.5) * sp,
                        (((pid / pd[0]) % pd[1]) as f64 + 0.5) * sp,
                        ((pid / (pd[0] * pd[1])) as f64 + 0.5) * sp,
                    ];
                    for a in 0..a_n {
                        let d = dirs[a];
                        let p0 = [
                            orig[0] + t0 * d[0],
                            orig[1] + t0 * d[1],
                            orig[2] + t0 * d[2],
                        ];
                        let p1 = [
                            orig[0] + max_reach * d[0],
                            orig[1] + max_reach * d[1],
                            orig[2] + max_reach * d[2],
                        ];
                        let (mut l_seg, b_seg, exited) = trace_segment_3d_rgb(field, p0, p1, true);
                        if exited && b_seg > 0.0 {
                            let env = env_for(d);
                            for ch in 0..3 {
                                l_seg[ch] += b_seg * env[ch];
                            }
                        }
                        l_row[a] = l_seg;
                        b_row[a] = b_seg;
                    }
                });
        } else {
            let child_dirs = &dir_levels[c + 1];
            cur_l
                .par_chunks_mut(a_n)
                .zip(cur_b.par_chunks_mut(a_n))
                .enumerate()
                .for_each(|(pid, (l_row, b_row))| {
                    let orig = [
                        ((pid % pd[0]) as f64 + 0.5) * sp,
                        (((pid / pd[0]) % pd[1]) as f64 + 0.5) * sp,
                        ((pid / (pd[0] * pd[1])) as f64 + 0.5) * sp,
                    ];
                    let (ux_f, uy_f, uz_f) = (
                        orig[0] / upper_sp - 0.5,
                        orig[1] / upper_sp - 0.5,
                        orig[2] / upper_sp - 0.5,
                    );
                    let ux0 = (ux_f.floor() as isize).clamp(0, upper_dims[0] as isize - 1);
                    let uy0 = (uy_f.floor() as isize).clamp(0, upper_dims[1] as isize - 1);
                    let uz0 = (uz_f.floor() as isize).clamp(0, upper_dims[2] as isize - 1);
                    let ux1 = (ux0 + 1).clamp(0, upper_dims[0] as isize - 1);
                    let uy1 = (uy0 + 1).clamp(0, upper_dims[1] as isize - 1);
                    let uz1 = (uz0 + 1).clamp(0, upper_dims[2] as isize - 1);
                    let fx = (ux_f - ux0 as f64).clamp(0.0, 1.0);
                    let fy = (uy_f - uy0 as f64).clamp(0.0, 1.0);
                    let fz = (uz_f - uz0 as f64).clamp(0.0, 1.0);
                    let xs = [(ux0 as usize, 1.0 - fx), (ux1 as usize, fx)];
                    let ys = [(uy0 as usize, 1.0 - fy), (uy1 as usize, fy)];
                    let zs = [(uz0 as usize, 1.0 - fz), (uz1 as usize, fz)];

                    let cx_i = (orig[0].floor() as usize).min(nx - 1);
                    let cy_i = (orig[1].floor() as usize).min(ny - 1);
                    let cz_i = (orig[2].floor() as usize).min(nz - 1);
                    let tau_probe = field.sigma_t[(cz_i * ny + cy_i) * nx + cx_i] * field.h * sp;
                    // Apply Osborne-Sannikov Trilinear Fix in optically thin/moderate regions
                    // (where parallax ringing occurs) while keeping parallel rays in thick cells
                    // (tau_probe >= 1.5) for exact Phi_3D moment matching and 8x lower trace cost.
                    let use_trilinear_fix = bilinear_fix && tau_probe < 1.5;

                    for a in 0..a_n {
                        let mut l_avg = [0.0; 3];
                        let mut b_avg = 0.0;
                        for k in 0..4usize {
                            let ca = a * 4 + k;
                            let d = child_dirs[ca];
                            let p0 = [
                                orig[0] + t0 * d[0],
                                orig[1] + t0 * d[1],
                                orig[2] + t0 * d[2],
                            ];
                            if use_trilinear_fix {
                                for &(iz_u, wz) in &zs {
                                    for &(iy_u, wy) in &ys {
                                        for &(ix_u, wx) in &xs {
                                            let w = wx * wy * wz;
                                            if w <= 1e-12 {
                                                continue;
                                            }
                                            let p1 = [
                                                (ix_u as f64 + 0.5) * upper_sp + upper_t * d[0],
                                                (iy_u as f64 + 0.5) * upper_sp + upper_t * d[1],
                                                (iz_u as f64 + 0.5) * upper_sp + upper_t * d[2],
                                            ];
                                            let (l_seg, b_seg, exited) =
                                                trace_segment_3d_rgb(field, p0, p1, true);
                                            let (lf, bf) = if exited {
                                                (env_for(d), 0.0)
                                            } else {
                                                let uid = ((iz_u * upper_dims[1] + iy_u)
                                                    * upper_dims[0]
                                                    + ix_u)
                                                    * upper_a
                                                    + ca;
                                                (upper_l[uid], upper_b[uid])
                                            };
                                            let qw = 0.25 * w;
                                            for ch in 0..3 {
                                                l_avg[ch] += qw * (l_seg[ch] + b_seg * lf[ch]);
                                            }
                                            b_avg += qw * b_seg * bf;
                                        }
                                    }
                                }
                            } else {
                                let p1 = [
                                    orig[0] + upper_t * d[0],
                                    orig[1] + upper_t * d[1],
                                    orig[2] + upper_t * d[2],
                                ];
                                let (l_seg, b_seg, exited) =
                                    trace_segment_3d_rgb(field, p0, p1, true);
                                let (l_far, b_far) = if exited {
                                    (env_for(d), 0.0)
                                } else {
                                    let mut lf = [0.0; 3];
                                    let mut bf = 0.0;
                                    for &(iz_u, wz) in &zs {
                                        for &(iy_u, wy) in &ys {
                                            for &(ix_u, wx) in &xs {
                                                let w = wx * wy * wz;
                                                let uid = ((iz_u * upper_dims[1] + iy_u)
                                                    * upper_dims[0]
                                                    + ix_u)
                                                    * upper_a
                                                    + ca;
                                                lf[0] += w * upper_l[uid][0];
                                                lf[1] += w * upper_l[uid][1];
                                                lf[2] += w * upper_l[uid][2];
                                                bf += w * upper_b[uid];
                                            }
                                        }
                                    }
                                    (lf, bf)
                                };
                                for ch in 0..3 {
                                    l_avg[ch] += 0.25 * (l_seg[ch] + b_seg * l_far[ch]);
                                }
                                b_avg += 0.25 * b_seg * b_far;
                            }
                        }
                        l_row[a] = l_avg;
                        b_row[a] = b_avg;
                    }
                });
        }
        upper_l = cur_l;
        upper_b = cur_b;
        upper_dims = pd;
        upper_a = a_n;
        upper_sp = sp;
        upper_t = t0;
    }

    let n = nx * ny * nz;
    let a0 = dir_levels[0].len();
    let inv_a0 = 1.0 / (a0 as f64);
    (0..n)
        .map(|pid| {
            let mut s = [0.0; 3];
            for a in 0..a0 {
                let v = upper_l[pid * a0 + a];
                s[0] += v[0];
                s[1] += v[1];
                s[2] += v[2];
            }
            [s[0] * inv_a0, s[1] * inv_a0, s[2] * inv_a0]
        })
        .collect()
}
