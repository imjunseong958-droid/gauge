//! 3D Amanatides–Woo DDA volumetric segment tracing, 3-level nested octahedral Radiance Cascades
//! sweep (Track 19 non-exponential Gamma transmittance, free level-0 Eddington moments, Track 17
//! Redheffer `(R, T)` Star-Product single-shot cascade, and Phase D exact discrete adjoint sweep).

use rayon::prelude::*;

#[derive(Clone, Copy)]
pub(super) struct Rc3dEnv {
    pub sky: [f64; 3],
    pub ground: [f64; 3],
}

impl Rc3dEnv {
    #[inline]
    fn eval(self, d: [f64; 3], enabled: bool) -> [f64; 3] {
        if !enabled {
            [0.0; 3]
        } else if d[1] >= 0.0 {
            self.sky
        } else {
            self.ground
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Rc3dField<'a> {
    pub dims: [usize; 3],
    pub h: f64,
    pub sigma_t: &'a [f64],
    pub clumping: Option<&'a [f32]>,
    /// How much gets through each cell's faces ([`VolumetricWalls`](super::VolumetricWalls)).
    pub walls: Option<&'a [[f32; 6]]>,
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

struct DdaCursor<'a> {
    walls: Option<&'a [[f32; 6]]>,
    dims: [usize; 3],
    i: [isize; 3],
    s: [isize; 3],
    td: [f64; 3],
    tm: [f64; 3],
    t_cur: f64,
    t_exit: f64,
    exited: bool,
}

impl<'a> DdaCursor<'a> {
    #[inline]
    fn new(field: &Rc3dField<'a>, p0: [f64; 3], p1: [f64; 3]) -> Result<Self, bool> {
        let dims = field.dims;
        let v = [0, 1, 2].map(|a| p1[a] - p0[a]);
        let seg = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if seg <= 1e-12 {
            return Err(false);
        }
        let d = [0, 1, 2].map(|a| v[a] / seg);
        let (mut t_enter, mut t_exit, mut exited) = (0.0f64, seg, false);
        for a in 0..3 {
            let lim = dims[a] as f64;
            if d[a].abs() < 1e-14 {
                if p0[a] < 0.0 || p0[a] > lim {
                    return Err(true);
                }
                continue;
            }
            let (t0, t1) = (-p0[a] / d[a], (lim - p0[a]) / d[a]);
            let (tmin, tmax) = if t0 < t1 { (t0, t1) } else { (t1, t0) };
            t_enter = t_enter.max(tmin);
            if tmax < t_exit {
                t_exit = tmax;
                exited = true;
            }
            if t_enter > t_exit {
                return Err(true);
            }
        }
        if t_exit <= t_enter + 1e-12 {
            return Err(exited);
        }
        let s0 = t_enter + (1e-9_f64).min(0.25 * (t_exit - t_enter));
        let (mut i, mut s, mut td, mut tm) =
            ([0; 3], [0; 3], [f64::INFINITY; 3], [f64::INFINITY; 3]);
        for a in 0..3 {
            i[a] = ((p0[a] + d[a] * s0).floor() as isize).clamp(0, dims[a] as isize - 1);
            s[a] = if d[a] > 0.0 { 1 } else { -1 };
            if d[a].abs() > 1e-14 {
                let next = if d[a] > 0.0 { i[a] + 1 } else { i[a] };
                td[a] = 1.0 / d[a].abs();
                tm[a] = (next as f64 - p0[a]) / d[a];
            }
        }
        Ok(Self {
            walls: field.walls,
            dims,
            i,
            s,
            td,
            tm,
            t_cur: t_enter,
            t_exit,
            exited,
        })
    }

    /// The next cell on the way, how much of the way is in it, how much gets through the face it
    /// is left by, and whether that is out of the grid.
    #[inline]
    fn next_voxel(&mut self) -> Option<(usize, f64, f64, bool)> {
        if self.t_cur >= self.t_exit - 1e-12 {
            return None;
        }
        let t_next = self.tm[0].min(self.tm[1]).min(self.tm[2]).min(self.t_exit);
        let ds = (t_next - self.t_cur).max(0.0);
        let cid = ((self.i[2] as usize) * self.dims[1] + (self.i[1] as usize)) * self.dims[0]
            + (self.i[0] as usize);
        self.t_cur = t_next;
        let ax = if self.tm[0] <= self.tm[1] && self.tm[0] <= self.tm[2] {
            0
        } else if self.tm[1] <= self.tm[2] {
            1
        } else {
            2
        };
        if self.tm[ax] > self.t_exit + 1e-9 {
            return Some((cid, ds, 1.0, false)); // The way ends in the cell.
        }
        let face = 2 * ax + usize::from(self.s[ax] > 0);
        let through = self.walls.map_or(1.0, |walls| f64::from(walls[cid][face]));
        self.i[ax] += self.s[ax];
        self.tm[ax] += self.td[ax];
        let oob = self.i[ax] < 0 || self.i[ax] >= self.dims[ax] as isize;
        Some((cid, ds, through, oob))
    }
}

#[inline]
fn ggl2_weights(tau_sum: f64, beta_tau_sum: f64) -> (f64, f64) {
    let beta_bar = if tau_sum > 1e-12 {
        (beta_tau_sum / tau_sum).clamp(0.0, 2.0)
    } else {
        0.0
    };
    let ratio = (beta_bar / (1.0 + beta_bar)).sqrt();
    (0.5 + 0.5 * ratio, 0.5 - 0.5 * ratio)
}

#[inline]
fn ggl2_step(st: f64, ds_w: f64, beta: f64) -> (f64, f64, f64, f64) {
    let dtau = st * ds_w;
    let lp = 1.0 + beta + (beta * (1.0 + beta)).sqrt();
    let (dtm, dtp) = (((1.0 + beta) / lp) * dtau, lp * dtau);
    let (cm, cp) = if st > 1e-12 {
        (-(-dtm).exp_m1() / st, -(-dtp).exp_m1() / st)
    } else {
        (ds_w, ds_w)
    };
    (cm, cp, (-dtm).exp(), (-dtp).exp())
}

#[inline]
fn exp_step(st: f64, ds_w: f64) -> (f64, f64) {
    let dtau = st * ds_w;
    let coeff = if st > 1e-12 {
        -(-dtau).exp_m1() / st
    } else {
        ds_w
    };
    (coeff, (-dtau).exp())
}

#[inline]
pub(super) fn trace_segment_3d_rgb(
    field: &Rc3dField<'_>,
    p0: [f64; 3],
    p1: [f64; 3],
    accum_rgb: bool,
) -> ([f64; 3], f64, bool) {
    let mut cur = match DdaCursor::new(field, p0, p1) {
        Ok(c) => c,
        Err(exited) => return ([0.0; 3], 1.0, exited),
    };
    let (h, sigma_t, total_src) = (field.h, field.sigma_t, field.total_src);

    if let Some(cb) = field.clumping {
        let (mut l_m, mut l_p) = ([0.0; 3], [0.0; 3]);
        let (mut b_m, mut b_p, mut tau_s, mut btau_s) = (1.0, 1.0, 0.0, 0.0);
        let mut out_exited = cur.exited;
        while let Some((cid, ds_grid, through, oob)) = cur.next_voxel() {
            let ds_w = ds_grid * h;
            if ds_w > 0.0 {
                let st = sigma_t[cid];
                let beta = f64::from(cb[cid].clamp(0.0, 2.0));
                tau_s += st * ds_w;
                btau_s += beta * st * ds_w;
                let (cm, cp, em, ep) = ggl2_step(st, ds_w, beta);
                if accum_rgb {
                    for ch in 0..3 {
                        l_m[ch] += b_m * cm * total_src[cid][ch];
                        l_p[ch] += b_p * cp * total_src[cid][ch];
                    }
                }
                b_m *= em;
                b_p *= ep;
            }
            b_m *= through;
            b_p *= through;
            if b_m < 1e-12 && b_p < 1e-12 {
                (b_m, b_p, out_exited) = (0.0, 0.0, false);
                break;
            }
            if oob {
                out_exited = true;
                break;
            }
        }
        let (wm, wp) = ggl2_weights(tau_s, btau_s);
        return (
            [0, 1, 2].map(|c| wm * l_m[c] + wp * l_p[c]),
            wm * b_m + wp * b_p,
            out_exited,
        );
    }

    let (mut l_acc, mut b_acc) = ([0.0; 3], 1.0);
    while let Some((cid, ds_grid, through, oob)) = cur.next_voxel() {
        let ds_w = ds_grid * h;
        if ds_w > 0.0 {
            let (coeff, e) = exp_step(sigma_t[cid], ds_w);
            if accum_rgb {
                let f = b_acc * coeff;
                for ch in 0..3 {
                    l_acc[ch] += f * total_src[cid][ch];
                }
            }
            b_acc *= e;
        }
        b_acc *= through;
        if b_acc < 1e-12 {
            return (l_acc, 0.0, false);
        }
        if oob {
            return (l_acc, b_acc, true);
        }
    }
    (l_acc, b_acc, cur.exited)
}

#[inline]
fn trace_segment_3d_adjoint_rgb(
    field: &Rc3dField<'_>,
    p0: [f64; 3],
    p1: [f64; 3],
    adj_l: [f64; 3],
    adj_src: &mut [[f64; 3]],
) -> (f64, bool) {
    let mut cur = match DdaCursor::new(field, p0, p1) {
        Ok(c) => c,
        Err(exited) => return (1.0, exited),
    };
    let (h, sigma_t) = (field.h, field.sigma_t);

    if let Some(cb) = field.clumping {
        let mut steps: Vec<(usize, f64, f64)> = Vec::new();
        let (mut b_m, mut b_p, mut tau_s, mut btau_s) = (1.0, 1.0, 0.0, 0.0);
        let mut out_exited = cur.exited;
        while let Some((cid, ds_grid, through, oob)) = cur.next_voxel() {
            let ds_w = ds_grid * h;
            if ds_w > 0.0 {
                let st = sigma_t[cid];
                let beta = f64::from(cb[cid].clamp(0.0, 2.0));
                tau_s += st * ds_w;
                btau_s += beta * st * ds_w;
                let (cm, cp, em, ep) = ggl2_step(st, ds_w, beta);
                steps.push((cid, b_m * cm, b_p * cp));
                b_m *= em;
                b_p *= ep;
            }
            b_m *= through;
            b_p *= through;
            if b_m < 1e-12 && b_p < 1e-12 {
                (b_m, b_p, out_exited) = (0.0, 0.0, false);
                break;
            }
            if oob {
                out_exited = true;
                break;
            }
        }
        let (wm, wp) = ggl2_weights(tau_s, btau_s);
        for (cid, fm, fp) in steps {
            let f = wm * fm + wp * fp;
            for ch in 0..3 {
                adj_src[cid][ch] += f * adj_l[ch];
            }
        }
        return (wm * b_m + wp * b_p, out_exited);
    }

    let mut b_acc = 1.0;
    while let Some((cid, ds_grid, through, oob)) = cur.next_voxel() {
        let ds_w = ds_grid * h;
        if ds_w > 0.0 {
            let (coeff, e) = exp_step(sigma_t[cid], ds_w);
            let f = b_acc * coeff;
            for ch in 0..3 {
                adj_src[cid][ch] += f * adj_l[ch];
            }
            b_acc *= e;
        }
        b_acc *= through;
        if b_acc < 1e-12 {
            return (0.0, false);
        }
        if oob {
            return (b_acc, true);
        }
    }
    (b_acc, cur.exited)
}

#[derive(Clone, Copy)]
struct UpperCorner {
    ix: usize,
    iy: usize,
    iz: usize,
    probe_idx: usize,
    weight: f64,
}

#[inline]
fn upper_corners(orig: [f64; 3], upper_sp: f64, udims: [usize; 3]) -> [UpperCorner; 8] {
    let axis = |o: f64, dim: usize| -> [(usize, f64); 2] {
        let uf = o / upper_sp - 0.5;
        let u0 = (uf.floor() as isize).clamp(0, dim as isize - 1);
        let u1 = (u0 + 1).clamp(0, dim as isize - 1);
        let f = (uf - u0 as f64).clamp(0.0, 1.0);
        [(u0 as usize, 1.0 - f), (u1 as usize, f)]
    };
    let (xs, ys, zs) = (
        axis(orig[0], udims[0]),
        axis(orig[1], udims[1]),
        axis(orig[2], udims[2]),
    );
    std::array::from_fn(|slot| {
        let ((ix, wx), (iy, wy), (iz, wz)) =
            (xs[slot & 1], ys[(slot >> 1) & 1], zs[(slot >> 2) & 1]);
        UpperCorner {
            ix,
            iy,
            iz,
            probe_idx: (iz * udims[1] + iy) * udims[0] + ix,
            weight: wx * wy * wz,
        }
    })
}

#[inline]
fn probe_origin(pid: usize, pd: [usize; 3], sp: f64) -> [f64; 3] {
    [
        ((pid % pd[0]) as f64 + 0.5) * sp,
        (((pid / pd[0]) % pd[1]) as f64 + 0.5) * sp,
        ((pid / (pd[0] * pd[1])) as f64 + 0.5) * sp,
    ]
}

#[inline]
fn probe_uses_trilinear_fix(field: &Rc3dField<'_>, orig: [f64; 3], sp: f64, bfix: bool) -> bool {
    // Between walls only a way that light takes says what comes along it.
    if !bfix || field.walls.is_some() {
        return field.walls.is_some();
    }
    let [nx, ny, nz] = field.dims;
    let cid =
        ((orig[2].floor() as usize).min(nz - 1) * ny + (orig[1].floor() as usize).min(ny - 1)) * nx
            + (orig[0].floor() as usize).min(nx - 1);
    field.sigma_t[cid] * field.h * sp < 1.5
}

/// The way from its probe that a ray toward `d`, of the four about `own`, starts at. Between walls it
/// is where the finer ray that goes on into it ends, so that no wall is stepped over.
#[inline]
fn starts_along(field: &Rc3dField<'_>, own: [f64; 3], d: [f64; 3]) -> [f64; 3] {
    match field.walls {
        Some(_) => own,
        None => d,
    }
}

pub(super) fn rc3d_sweep_moments_rgb(
    field: &Rc3dField<'_>,
    dir_levels: &[Vec<[f64; 3]>; 3],
    env_cfg: Rc3dEnv,
    include_env: bool,
    bilinear_fix: bool,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let [nx, ny, nz] = field.dims;
    let t_starts = [0.0, 1.5, 6.0];
    let max_reach = ((nx * nx + ny * ny + nz * nz) as f64).sqrt() + 2.0;

    let (mut upper_l, mut upper_b) = (Vec::<[f64; 3]>::new(), Vec::<f64>::new());
    let (mut udims, mut ua, mut usp, mut ut) = ([0usize; 3], 0usize, 0.0, 0.0);

    for c in (0..3usize).rev() {
        let sp = (1usize << c) as f64;
        let pd = [nx >> c, ny >> c, nz >> c];
        let np = pd[0] * pd[1] * pd[2];
        let a_n = dir_levels[c].len();
        let t0 = t_starts[c];
        let (mut cur_l, mut cur_b) = (vec![[0.0; 3]; np * a_n], vec![0.0; np * a_n]);

        if c == 2 {
            let dirs = &dir_levels[2];
            cur_l
                .par_chunks_mut(a_n)
                .zip(cur_b.par_chunks_mut(a_n))
                .enumerate()
                .for_each(|(pid, (l_row, b_row))| {
                    let orig = probe_origin(pid, pd, sp);
                    for a in 0..a_n {
                        let d = dirs[a];
                        let p0 = [0, 1, 2].map(|ax| orig[ax] + t0 * d[ax]);
                        let p1 = [0, 1, 2].map(|ax| orig[ax] + max_reach * d[ax]);
                        let (mut ls, bs, exited) = trace_segment_3d_rgb(field, p0, p1, true);
                        if exited && bs > 0.0 {
                            let env = env_cfg.eval(d, include_env);
                            for ch in 0..3 {
                                ls[ch] += bs * env[ch];
                            }
                        }
                        l_row[a] = ls;
                        b_row[a] = bs;
                    }
                });
        } else {
            let child_dirs = &dir_levels[c + 1];
            cur_l
                .par_chunks_mut(a_n)
                .zip(cur_b.par_chunks_mut(a_n))
                .enumerate()
                .for_each(|(pid, (l_row, b_row))| {
                    let orig = probe_origin(pid, pd, sp);
                    let corners = upper_corners(orig, usp, udims);
                    let use_tf = probe_uses_trilinear_fix(field, orig, sp, bilinear_fix);
                    for a in 0..a_n {
                        let (mut l_avg, mut b_avg) = ([0.0; 3], 0.0);
                        for k in 0..4usize {
                            let ca = a * 4 + k;
                            let d = child_dirs[ca];
                            let from = starts_along(field, dir_levels[c][a], d);
                            let p0 = [0, 1, 2].map(|ax| orig[ax] + t0 * from[ax]);
                            if use_tf {
                                for uc in corners {
                                    if uc.weight <= 1e-12 {
                                        continue;
                                    }
                                    let p1 = [
                                        (uc.ix as f64 + 0.5) * usp + ut * d[0],
                                        (uc.iy as f64 + 0.5) * usp + ut * d[1],
                                        (uc.iz as f64 + 0.5) * usp + ut * d[2],
                                    ];
                                    let (ls, bs, ex) = trace_segment_3d_rgb(field, p0, p1, true);
                                    let (lf, bf) = if ex {
                                        (env_cfg.eval(d, include_env), 0.0)
                                    } else {
                                        let uid = uc.probe_idx * ua + ca;
                                        (upper_l[uid], upper_b[uid])
                                    };
                                    let qw = 0.25 * uc.weight;
                                    for ch in 0..3 {
                                        l_avg[ch] += qw * (ls[ch] + bs * lf[ch]);
                                    }
                                    b_avg += qw * bs * bf;
                                }
                            } else {
                                let p1 = [0, 1, 2].map(|ax| orig[ax] + ut * d[ax]);
                                let (ls, bs, ex) = trace_segment_3d_rgb(field, p0, p1, true);
                                let (lf, bf) = if ex {
                                    (env_cfg.eval(d, include_env), 0.0)
                                } else {
                                    let (mut ls2, mut bs2) = ([0.0; 3], 0.0);
                                    for uc in corners {
                                        let uid = uc.probe_idx * ua + ca;
                                        for ch in 0..3 {
                                            ls2[ch] += uc.weight * upper_l[uid][ch];
                                        }
                                        bs2 += uc.weight * upper_b[uid];
                                    }
                                    (ls2, bs2)
                                };
                                for ch in 0..3 {
                                    l_avg[ch] += 0.25 * (ls[ch] + bs * lf[ch]);
                                }
                                b_avg += 0.25 * bs * bf;
                            }
                        }
                        l_row[a] = l_avg;
                        b_row[a] = b_avg;
                    }
                });
        }
        (upper_l, upper_b, udims, ua, usp, ut) = (cur_l, cur_b, pd, a_n, sp, t0);
    }

    let n = nx * ny * nz;
    let dirs0 = &dir_levels[0];
    let a0 = dirs0.len();
    let inv_a0 = 1.0 / (a0 as f64);
    let mut m2 = [0.0f64; 3];
    for d in dirs0 {
        for ax in 0..3 {
            m2[ax] += d[ax] * d[ax] * inv_a0;
        }
    }
    let (mut j_out, mut edd_out) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for pid in 0..n {
        let (mut s, mut p_ax) = ([0.0; 3], [0.0; 3]);
        for (a, d) in dirs0.iter().enumerate() {
            let v = upper_l[pid * a0 + a];
            let luma = (v[0] + v[1] + v[2]).max(0.0) / 3.0;
            for ax in 0..3 {
                s[ax] += v[ax];
                p_ax[ax] += (d[ax] * d[ax]) * luma;
            }
        }
        let j = [0, 1, 2].map(|ax| s[ax] * inv_a0);
        let jl = (j[0] + j[1] + j[2]).max(0.0) / 3.0;
        let edd = if jl > 1e-12 {
            [0, 1, 2].map(|ax| ((p_ax[ax] * inv_a0) / (m2[ax].max(1e-9) * jl)).clamp(0.25, 2.5))
        } else {
            [1.0; 3]
        };
        j_out.push(j);
        edd_out.push(edd);
    }
    (j_out, edd_out)
}

pub(super) fn rc3d_sweep_rgb(
    field: &Rc3dField<'_>,
    dir_levels: &[Vec<[f64; 3]>; 3],
    env_cfg: Rc3dEnv,
    include_env: bool,
    bilinear_fix: bool,
) -> Vec<[f64; 3]> {
    rc3d_sweep_moments_rgb(field, dir_levels, env_cfg, include_env, bilinear_fix).0
}

/// Phase D — Exact discrete reverse-mode adjoint of `rc3d_sweep_rgb` (`c = 0 -> 1 -> 2` splat).
pub(super) fn rc3d_sweep_adjoint_rgb(
    field: &Rc3dField<'_>,
    dir_levels: &[Vec<[f64; 3]>; 3],
    adj_j: &[[f64; 3]],
    include_env: bool,
    bilinear_fix: bool,
) -> (Vec<[f64; 3]>, [f64; 3], [f64; 3]) {
    let [nx, ny, nz] = field.dims;
    let n = nx * ny * nz;
    let t_starts = [0.0, 1.5, 6.0];
    let max_reach = ((nx * nx + ny * ny + nz * nz) as f64).sqrt() + 2.0;

    let a0 = dir_levels[0].len();
    let inv_a0 = 1.0 / (a0 as f64);
    let mut cur_adj = vec![[0.0; 3]; n * a0];
    for pid in 0..n {
        let g = [0, 1, 2].map(|c| adj_j[pid][c] * inv_a0);
        for a in 0..a0 {
            cur_adj[pid * a0 + a] = g;
        }
    }

    let mut adj_src = vec![[0.0; 3]; n];
    let (mut adj_sky, mut adj_ground) = ([0.0; 3], [0.0; 3]);
    let accum_env = |d: [f64; 3], g: [f64; 3], sky: &mut [f64; 3], gnd: &mut [f64; 3]| {
        if include_env {
            let dst = if d[1] >= 0.0 { sky } else { gnd };
            for ch in 0..3 {
                dst[ch] += g[ch];
            }
        }
    };

    for c in 0..3usize {
        let sp = (1usize << c) as f64;
        let pd = [nx >> c, ny >> c, nz >> c];
        let np = pd[0] * pd[1] * pd[2];
        let a_n = dir_levels[c].len();
        let t0 = t_starts[c];

        if c == 2 {
            let dirs = &dir_levels[2];
            for pid in 0..np {
                let orig = probe_origin(pid, pd, sp);
                for a in 0..a_n {
                    let g = cur_adj[pid * a_n + a];
                    if g[0].abs() + g[1].abs() + g[2].abs() <= 1e-30 {
                        continue;
                    }
                    let d = dirs[a];
                    let p0 = [0, 1, 2].map(|ax| orig[ax] + t0 * d[ax]);
                    let p1 = [0, 1, 2].map(|ax| orig[ax] + max_reach * d[ax]);
                    let (bs, ex) = trace_segment_3d_adjoint_rgb(field, p0, p1, g, &mut adj_src);
                    if ex && bs > 0.0 {
                        accum_env(
                            d,
                            [0, 1, 2].map(|ch| g[ch] * bs),
                            &mut adj_sky,
                            &mut adj_ground,
                        );
                    }
                }
            }
        } else {
            let usp = (1usize << (c + 1)) as f64;
            let udims = [nx >> (c + 1), ny >> (c + 1), nz >> (c + 1)];
            let child_dirs = &dir_levels[c + 1];
            let ua = child_dirs.len();
            let ut = t_starts[c + 1];
            let mut next_adj = vec![[0.0; 3]; udims[0] * udims[1] * udims[2] * ua];

            for pid in 0..np {
                let orig = probe_origin(pid, pd, sp);
                let corners = upper_corners(orig, usp, udims);
                let use_tf = probe_uses_trilinear_fix(field, orig, sp, bilinear_fix);
                for a in 0..a_n {
                    let ga = cur_adj[pid * a_n + a];
                    if ga[0].abs() + ga[1].abs() + ga[2].abs() <= 1e-30 {
                        continue;
                    }
                    for k in 0..4usize {
                        let ca = a * 4 + k;
                        let d = child_dirs[ca];
                        let from = starts_along(field, dir_levels[c][a], d);
                        let p0 = [0, 1, 2].map(|ax| orig[ax] + t0 * from[ax]);
                        if use_tf {
                            for uc in corners {
                                if uc.weight <= 1e-12 {
                                    continue;
                                }
                                let qw = 0.25 * uc.weight;
                                let gq = [0, 1, 2].map(|ch| ga[ch] * qw);
                                let p1 = [
                                    (uc.ix as f64 + 0.5) * usp + ut * d[0],
                                    (uc.iy as f64 + 0.5) * usp + ut * d[1],
                                    (uc.iz as f64 + 0.5) * usp + ut * d[2],
                                ];
                                let (bs, ex) =
                                    trace_segment_3d_adjoint_rgb(field, p0, p1, gq, &mut adj_src);
                                let g_far = [0, 1, 2].map(|ch| gq[ch] * bs);
                                if ex {
                                    accum_env(d, g_far, &mut adj_sky, &mut adj_ground);
                                } else {
                                    let uid = uc.probe_idx * ua + ca;
                                    for ch in 0..3 {
                                        next_adj[uid][ch] += g_far[ch];
                                    }
                                }
                            }
                        } else {
                            let gq = [0, 1, 2].map(|ch| ga[ch] * 0.25);
                            let p1 = [0, 1, 2].map(|ax| orig[ax] + ut * d[ax]);
                            let (bs, ex) =
                                trace_segment_3d_adjoint_rgb(field, p0, p1, gq, &mut adj_src);
                            let g_far = [0, 1, 2].map(|ch| gq[ch] * bs);
                            if ex {
                                accum_env(d, g_far, &mut adj_sky, &mut adj_ground);
                            } else {
                                for uc in corners {
                                    let uid = uc.probe_idx * ua + ca;
                                    for ch in 0..3 {
                                        next_adj[uid][ch] += uc.weight * g_far[ch];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            cur_adj = next_adj;
        }
    }
    (adj_src, adj_sky, adj_ground)
}

/// Track 17 — Single-shot 3D Volumetric Redheffer `(R, T)` Star-Product Cascade.
pub(super) fn rc3d_redheffer_single_shot_rgb(
    field: &Rc3dField<'_>,
    albedo: [f64; 3],
    dir_levels: &[Vec<[f64; 3]>; 3],
    env_cfg: Rc3dEnv,
) -> Vec<[f64; 3]> {
    let [nx, ny, nz] = field.dims;
    let t_starts = [0.0, 1.5, 6.0];
    let max_reach = ((nx * nx + ny * ny + nz * nz) as f64).sqrt() + 2.0;

    let trace_rt = |p0: [f64; 3], p1: [f64; 3]| -> ([f64; 3], [f64; 3], [f64; 3], bool) {
        let (l_bal, b_bal, exited) = trace_segment_3d_rgb(field, p0, p1, true);
        let tau = if b_bal > 1e-12 { -b_bal.ln() } else { 28.0 };
        let (mut r, mut t) = ([0.0; 3], [0.0; 3]);
        for ch in 0..3 {
            (r[ch], t[ch]) = super::super::redheffer_slab_2port(tau, albedo[ch]);
        }
        (l_bal, r, t, exited)
    };

    let mut upper_l: Vec<[f64; 3]> = Vec::new();
    let mut upper_r: Vec<[f64; 3]> = Vec::new();
    let mut upper_t: Vec<[f64; 3]> = Vec::new();
    let (mut udims, mut ua, mut usp, mut ut) = ([0usize; 3], 0usize, 0.0, 0.0);

    for c in (0..3usize).rev() {
        let sp = (1usize << c) as f64;
        let pd = [nx >> c, ny >> c, nz >> c];
        let np = pd[0] * pd[1] * pd[2];
        let a_n = dir_levels[c].len();
        let t0 = t_starts[c];
        let (mut cur_l, mut cur_r, mut cur_t) = (
            vec![[0.0; 3]; np * a_n],
            vec![[0.0; 3]; np * a_n],
            vec![[0.0; 3]; np * a_n],
        );

        if c == 2 {
            let dirs = &dir_levels[2];
            cur_l
                .par_chunks_mut(a_n)
                .zip(cur_r.par_chunks_mut(a_n).zip(cur_t.par_chunks_mut(a_n)))
                .enumerate()
                .for_each(|(pid, (l_row, (r_row, t_row)))| {
                    let orig = probe_origin(pid, pd, sp);
                    for a in 0..a_n {
                        let d = dirs[a];
                        let p0 = [0, 1, 2].map(|ax| orig[ax] + t0 * d[ax]);
                        let p1 = [0, 1, 2].map(|ax| orig[ax] + max_reach * d[ax]);
                        let (mut ls, rs, ts, exited) = trace_rt(p0, p1);
                        if exited {
                            let ef = env_cfg.eval(d, true);
                            for ch in 0..3 {
                                ls[ch] += ts[ch] * ef[ch];
                            }
                        }
                        (l_row[a], r_row[a], t_row[a]) = (ls, rs, ts);
                    }
                });
        } else {
            let child_dirs = &dir_levels[c + 1];
            cur_l
                .par_chunks_mut(a_n)
                .zip(cur_r.par_chunks_mut(a_n).zip(cur_t.par_chunks_mut(a_n)))
                .enumerate()
                .for_each(|(pid, (l_row, (r_row, t_row)))| {
                    let orig = probe_origin(pid, pd, sp);
                    let corners = upper_corners(orig, usp, udims);
                    for a in 0..a_n {
                        let (mut l_avg, mut r_avg, mut t_avg) = ([0.0; 3], [0.0; 3], [0.0; 3]);
                        for k in 0..4usize {
                            let ca = a * 4 + k;
                            let d = child_dirs[ca];
                            let from = starts_along(field, dir_levels[c][a], d);
                            let p0 = [0, 1, 2].map(|ax| orig[ax] + t0 * from[ax]);
                            let p1 = [0, 1, 2].map(|ax| orig[ax] + ut * d[ax]);
                            let (la, ra, ta, exited) = trace_rt(p0, p1);
                            let (lb, rb, tb) = if exited {
                                (env_cfg.eval(d, true), [0.0; 3], [0.0; 3])
                            } else {
                                let (mut lf, mut rf, mut tf) = ([0.0; 3], [0.0; 3], [0.0; 3]);
                                for uc in corners {
                                    let uid = uc.probe_idx * ua + ca;
                                    for ch in 0..3 {
                                        lf[ch] += uc.weight * upper_l[uid][ch];
                                        rf[ch] += uc.weight * upper_r[uid][ch];
                                        tf[ch] += uc.weight * upper_t[uid][ch];
                                    }
                                }
                                (lf, rf, tf)
                            };
                            for ch in 0..3 {
                                let (rm, _, tm) = super::super::redheffer_star_merge_2port(
                                    (ra[ch], ra[ch], ta[ch]),
                                    (rb[ch], rb[ch], tb[ch]),
                                );
                                let inv = 1.0 / (1.0 - ra[ch] * rb[ch]).max(1e-12);
                                l_avg[ch] +=
                                    0.25 * (la[ch] + ta[ch] * (lb[ch] + rb[ch] * la[ch]) * inv);
                                r_avg[ch] += 0.25 * rm;
                                t_avg[ch] += 0.25 * tm;
                            }
                        }
                        (l_row[a], r_row[a], t_row[a]) = (l_avg, r_avg, t_avg);
                    }
                });
        }
        (upper_l, upper_r, upper_t, udims, ua, usp, ut) = (cur_l, cur_r, cur_t, pd, a_n, sp, t0);
    }

    let n = nx * ny * nz;
    let dirs0 = &dir_levels[0];
    let a0 = dirs0.len();
    let inv_a0 = 1.0 / (a0 as f64);
    (0..n)
        .map(|pid| {
            let mut s = [0.0; 3];
            for (a, d) in dirs0.iter().enumerate() {
                let lf = upper_l[pid * a0 + a];
                let rf = upper_r[pid * a0 + a];
                let eb = env_cfg.eval([-d[0], -d[1], -d[2]], true);
                for ch in 0..3 {
                    s[ch] += lf[ch] + rf[ch] * eb[ch];
                }
            }
            [0, 1, 2].map(|c| s[c] * inv_a0)
        })
        .collect()
}
