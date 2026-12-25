//! Optional preview-only UV hole filling and seam-gutter extension.
//!
//! Raw projected buffers keep unobserved texels at zero precision (`trust_u8 == 0`) so generative
//! backends are never lied to about unobserved regions. When a preview or mip-safe glTF texture is
//! requested, callers opt into [`HoleFillMode::Isotropic`] or [`HoleFillMode::Anisotropic`] to
//! populate a separate filled buffer while keeping `precision` and `trust_u8` untouched.

use std::collections::VecDeque;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Optional hole-filling strategy for preview / UV-gutter-extended textures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HoleFillMode {
    /// Do not synthesize unobserved texels (default; best for precision-guided generation).
    #[default]
    None,
    /// Multi-source BFS nearest seed + Red-Black Gauss-Seidel SOR solving $\Delta A = 0$.
    Isotropic,
    /// Interior Di Zenzo structure tensor + bidirectional isophote ray seeding + strictly convex
    /// 8-neighbor anisotropic diffusion satisfying the discrete maximum principle.
    Anisotropic,
}

/// Multi-source 4-neighbor BFS nearest-known-texel initializer.
fn seed_bfs_unknowns(linear: &mut [[f32; 3]], known: &[bool], aw: usize, ah: usize) {
    let mut visited = known.to_vec();
    let mut queue = VecDeque::new();
    for y in 0..ah {
        let row = y * aw;
        for x in 0..aw {
            let idx = row + x;
            if known[idx] {
                let has_unknown = (x > 0 && !known[idx - 1])
                    || (x + 1 < aw && !known[idx + 1])
                    || (y > 0 && !known[idx - aw])
                    || (y + 1 < ah && !known[idx + aw]);
                if has_unknown {
                    queue.push_back((x, y));
                }
            }
        }
    }
    while let Some((x, y)) = queue.pop_front() {
        let src = linear[y * aw + x];
        let neighbors = [
            (x.wrapping_sub(1), y, x > 0),
            (x + 1, y, x + 1 < aw),
            (x, y.wrapping_sub(1), y > 0),
            (x, y + 1, y + 1 < ah),
        ];
        for (nx, ny, ok) in neighbors {
            if !ok {
                continue;
            }
            let nidx = ny * aw + nx;
            if !visited[nidx] {
                visited[nidx] = true;
                linear[nidx] = src;
                queue.push_back((nx, ny));
            }
        }
    }
}

/// Sanitize known texels to finite non-negative linear values and return per-channel
/// `[min_known, max_known]`, or `None` if lengths mismatch or there is nothing to fill.
fn sanitize_known_bounds(
    linear: &mut [[f32; 3]],
    known: &[bool],
    aw: usize,
    ah: usize,
) -> Option<([f32; 3], [f32; 3])> {
    let npix = aw.checked_mul(ah)?;
    if npix == 0 || linear.len() != npix || known.len() != npix {
        return None;
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [0.0f32; 3];
    let mut any_known = false;
    let mut any_unknown = false;
    for (c, &k) in linear.iter_mut().zip(known) {
        if k {
            any_known = true;
            for ch in 0..3 {
                let v = if c[ch].is_finite() {
                    c[ch].max(0.0)
                } else {
                    0.0
                };
                c[ch] = v;
                lo[ch] = lo[ch].min(v);
                hi[ch] = hi[ch].max(v);
            }
        } else {
            any_unknown = true;
        }
    }
    (any_known && any_unknown).then_some((lo, hi))
}

/// Fill unknown texels via BFS seeding + Red-Black Gauss-Seidel SOR (`omega = 1.65`) on Laplace.
///
/// Preserves HDR known values (`>= 0.0`) and clamps filled texels strictly within per-channel
/// `[min_known, max_known]` (discrete maximum principle).
pub(crate) fn fill_holes_isotropic(
    linear: &mut [[f32; 3]],
    known: &[bool],
    aw: usize,
    ah: usize,
    pde_iters: usize,
) {
    let Some((lo, hi)) = sanitize_known_bounds(linear, known, aw, ah) else {
        return;
    };
    seed_bfs_unknowns(linear, known, aw, ah);
    // Pre-collect unknown pixels split by checkerboard parity and interior/border so each
    // Red-Black SOR iteration touches only unknown texels (exact same update order).
    let mut red_int: Vec<usize> = Vec::new();
    let mut red_edge: Vec<(usize, usize, usize)> = Vec::new();
    let mut black_int: Vec<usize> = Vec::new();
    let mut black_edge: Vec<(usize, usize, usize)> = Vec::new();
    for y in 0..ah {
        let row = y * aw;
        let y_int = y > 0 && y + 1 < ah;
        for x in 0..aw {
            let idx = row + x;
            if known[idx] {
                continue;
            }
            let parity = (x + y) & 1;
            if y_int && x > 0 && x + 1 < aw {
                if parity == 0 {
                    red_int.push(idx);
                } else {
                    black_int.push(idx);
                }
            } else if parity == 0 {
                red_edge.push((x, y, idx));
            } else {
                black_edge.push((x, y, idx));
            }
        }
    }
    if red_int.is_empty() && red_edge.is_empty() && black_int.is_empty() && black_edge.is_empty() {
        return;
    }
    const OMEGA: f64 = 1.65;
    let one_minus_omega = 1.0 - OMEGA;
    let omega_quarter = OMEGA * 0.25;
    for _ in 0..pde_iters {
        for (interior, border) in [(&red_int, &red_edge), (&black_int, &black_edge)] {
            for &idx in interior {
                let l = linear[idx - 1];
                let r = linear[idx + 1];
                let u = linear[idx - aw];
                let d = linear[idx + aw];
                let old = linear[idx];
                linear[idx] = [0, 1, 2].map(|ch| {
                    let sum =
                        f64::from(l[ch]) + f64::from(r[ch]) + f64::from(u[ch]) + f64::from(d[ch]);
                    let next = (one_minus_omega * f64::from(old[ch]) + omega_quarter * sum) as f32;
                    if next.is_finite() {
                        next.clamp(lo[ch], hi[ch])
                    } else {
                        old[ch].clamp(lo[ch], hi[ch])
                    }
                });
            }
            for &(x, y, idx) in border {
                let mut sum = [0.0f64; 3];
                let mut cnt = 0.0f64;
                if x > 0 {
                    let c = linear[idx - 1];
                    sum = [
                        sum[0] + f64::from(c[0]),
                        sum[1] + f64::from(c[1]),
                        sum[2] + f64::from(c[2]),
                    ];
                    cnt += 1.0;
                }
                if x + 1 < aw {
                    let c = linear[idx + 1];
                    sum = [
                        sum[0] + f64::from(c[0]),
                        sum[1] + f64::from(c[1]),
                        sum[2] + f64::from(c[2]),
                    ];
                    cnt += 1.0;
                }
                if y > 0 {
                    let c = linear[idx - aw];
                    sum = [
                        sum[0] + f64::from(c[0]),
                        sum[1] + f64::from(c[1]),
                        sum[2] + f64::from(c[2]),
                    ];
                    cnt += 1.0;
                }
                if y + 1 < ah {
                    let c = linear[idx + aw];
                    sum = [
                        sum[0] + f64::from(c[0]),
                        sum[1] + f64::from(c[1]),
                        sum[2] + f64::from(c[2]),
                    ];
                    cnt += 1.0;
                }
                if cnt > 0.0 {
                    let inv = 1.0 / cnt;
                    let old = linear[idx];
                    linear[idx] = [0, 1, 2].map(|ch| {
                        let next =
                            (one_minus_omega * f64::from(old[ch]) + OMEGA * sum[ch] * inv) as f32;
                        if next.is_finite() {
                            next.clamp(lo[ch], hi[ch])
                        } else {
                            old[ch].clamp(lo[ch], hi[ch])
                        }
                    });
                }
            }
        }
    }
}

fn trace_isophote_ray(
    origin: (usize, usize),
    dir: (f32, f32),
    known: &[bool],
    linear: &[[f32; 3]],
    dims: (usize, usize),
    max_dist: usize,
) -> Option<(f32, [f32; 3])> {
    let (aw, ah) = dims;
    if !(dir.0.is_finite() && dir.1.is_finite()) {
        return None;
    }
    let step = 0.5f32;
    let steps = max_dist * 2;
    for s in 1..=steps {
        let t = s as f32 * step;
        let rx = origin.0 as f32 + dir.0 * t;
        let ry = origin.1 as f32 + dir.1 * t;
        if !(rx.is_finite() && ry.is_finite())
            || rx < 0.0
            || ry < 0.0
            || rx >= aw as f32
            || ry >= ah as f32
        {
            return None;
        }
        let ux = (rx.round() as usize).min(aw - 1);
        let uy = (ry.round() as usize).min(ah - 1);
        if known[uy * aw + ux] {
            let x0 = rx.floor().clamp(0.0, (aw - 1) as f32) as usize;
            let y0 = ry.floor().clamp(0.0, (ah - 1) as f32) as usize;
            let x1 = (x0 + 1).min(aw - 1);
            let y1 = (y0 + 1).min(ah - 1);
            let wx = (rx - x0 as f32).clamp(0.0, 1.0);
            let wy = (ry - y0 as f32).clamp(0.0, 1.0);
            let corners = [
                (x0, y0, (1.0 - wx) * (1.0 - wy)),
                (x1, y0, wx * (1.0 - wy)),
                (x0, y1, (1.0 - wx) * wy),
                (x1, y1, wx * wy),
            ];
            let mut sum = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for (cx, cy, cw) in corners {
                let cidx = cy * aw + cx;
                if known[cidx] && cw > 0.0 {
                    let c = linear[cidx];
                    sum[0] += cw * c[0];
                    sum[1] += cw * c[1];
                    sum[2] += cw * c[2];
                    wsum += cw;
                }
            }
            let color = if wsum > 1e-6 {
                [sum[0] / wsum, sum[1] / wsum, sum[2] / wsum]
            } else {
                linear[uy * aw + ux]
            };
            return Some((t, color));
        }
    }
    None
}

/// Structure-tensor anisotropic PDE inpainting preserving isophote edges under strictly convex
/// 8-neighbor diffusion (discrete maximum principle: zero overshoot outside `[min_known, max_known]`).
pub(crate) fn fill_holes_anisotropic(
    linear: &mut [[f32; 3]],
    known: &[bool],
    aw: usize,
    ah: usize,
    pde_iters: usize,
) {
    let Some((lo, hi)) = sanitize_known_bounds(linear, known, aw, ah) else {
        return;
    };
    let npix = aw * ah;
    let mut raw_j = vec![[0.0f32; 3]; npix];
    let mut grad_valid = vec![0.0f32; npix];

    if aw >= 3 && ah >= 3 {
        for y in 1..(ah - 1) {
            let row = y * aw;
            for x in 1..(aw - 1) {
                let idx = row + x;
                if !known[idx]
                    || !(known[idx - 1] && known[idx + 1] && known[idx - aw] && known[idx + aw])
                {
                    continue;
                }
                let all9 = known[idx - aw - 1]
                    && known[idx - aw + 1]
                    && known[idx + aw - 1]
                    && known[idx + aw + 1];
                let mut jxx = 0.0f32;
                let mut jxy = 0.0f32;
                let mut jyy = 0.0f32;
                if all9 {
                    let tl = linear[idx - aw - 1];
                    let tc = linear[idx - aw];
                    let tr = linear[idx - aw + 1];
                    let ml = linear[idx - 1];
                    let mr = linear[idx + 1];
                    let bl = linear[idx + aw - 1];
                    let bc = linear[idx + aw];
                    let br = linear[idx + aw + 1];
                    for ch in 0..3 {
                        let gx = (3.0 * (tr[ch] - tl[ch])
                            + 10.0 * (mr[ch] - ml[ch])
                            + 3.0 * (br[ch] - bl[ch]))
                            * (1.0 / 32.0);
                        let gy = (3.0 * (bl[ch] - tl[ch])
                            + 10.0 * (bc[ch] - tc[ch])
                            + 3.0 * (br[ch] - tr[ch]))
                            * (1.0 / 32.0);
                        jxx += gx * gx;
                        jxy += gx * gy;
                        jyy += gy * gy;
                    }
                } else {
                    let ml = linear[idx - 1];
                    let mr = linear[idx + 1];
                    let tc = linear[idx - aw];
                    let bc = linear[idx + aw];
                    for ch in 0..3 {
                        let gx = 0.5 * (mr[ch] - ml[ch]);
                        let gy = 0.5 * (bc[ch] - tc[ch]);
                        jxx += gx * gx;
                        jxy += gx * gy;
                        jyy += gy * gy;
                    }
                }
                raw_j[idx] = [jxx, jxy, jyy];
                grad_valid[idx] = 1.0;
            }
        }
    }

    const G_RAD: isize = 4;
    let mut g_kern = [0.0f32; 9];
    for d in -G_RAD..=G_RAD {
        let df = d as f32;
        g_kern[(d + G_RAD) as usize] = (-0.5 * df * df / (1.5 * 1.5)).exp();
    }

    let mut tmp_j = vec![[0.0f32; 3]; npix];
    let mut tmp_w = vec![0.0f32; npix];
    for y in 0..ah {
        let row = y * aw;
        for x in 0..aw {
            let mut acc = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for d in -G_RAD..=G_RAD {
                let nx = x as isize + d;
                if nx >= 0 && nx < aw as isize {
                    let nidx = row + nx as usize;
                    let w = g_kern[(d + G_RAD) as usize] * grad_valid[nidx];
                    if w > 0.0 {
                        let j = raw_j[nidx];
                        acc[0] += w * j[0];
                        acc[1] += w * j[1];
                        acc[2] += w * j[2];
                        wsum += w;
                    }
                }
            }
            tmp_j[row + x] = acc;
            tmp_w[row + x] = wsum;
        }
    }

    let mut tensor = vec![[0.0f32; 3]; npix];
    let mut tensor_known = vec![false; npix];
    let mut any_tensor_known = false;
    for y in 0..ah {
        let row = y * aw;
        for x in 0..aw {
            let idx = row + x;
            if !known[idx] {
                continue;
            }
            let mut acc = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for d in -G_RAD..=G_RAD {
                let ny = y as isize + d;
                if ny >= 0 && ny < ah as isize {
                    let nidx = ny as usize * aw + x;
                    let w = g_kern[(d + G_RAD) as usize];
                    let tw = tmp_w[nidx];
                    if tw > 0.0 {
                        let j = tmp_j[nidx];
                        acc[0] += w * j[0];
                        acc[1] += w * j[1];
                        acc[2] += w * j[2];
                        wsum += w * tw;
                    }
                }
            }
            if wsum > 1e-6 {
                let inv = 1.0 / wsum;
                tensor[idx] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                tensor_known[idx] = true;
                any_tensor_known = true;
            }
        }
    }

    if any_tensor_known {
        let mut t_visited = tensor_known.clone();
        let mut t_queue = VecDeque::new();
        for y in 0..ah {
            let row = y * aw;
            for x in 0..aw {
                let idx = row + x;
                if tensor_known[idx] {
                    let has_nb = (x > 0 && !tensor_known[idx - 1])
                        || (x + 1 < aw && !tensor_known[idx + 1])
                        || (y > 0 && !tensor_known[idx - aw])
                        || (y + 1 < ah && !tensor_known[idx + aw]);
                    if has_nb {
                        t_queue.push_back((x, y));
                    }
                }
            }
        }
        while let Some((x, y)) = t_queue.pop_front() {
            let src = tensor[y * aw + x];
            let neighbors = [
                (x.wrapping_sub(1), y, x > 0),
                (x + 1, y, x + 1 < aw),
                (x, y.wrapping_sub(1), y > 0),
                (x, y + 1, y + 1 < ah),
            ];
            for (nx, ny, ok) in neighbors {
                if !ok {
                    continue;
                }
                let nidx = ny * aw + nx;
                if !t_visited[nidx] {
                    t_visited[nidx] = true;
                    tensor[nidx] = src;
                    t_queue.push_back((nx, ny));
                }
            }
        }

        let mut tensor_nxt = tensor.clone();
        for _ in 0..16 {
            for y in 0..ah {
                let row = y * aw;
                for x in 0..aw {
                    let idx = row + x;
                    if tensor_known[idx] {
                        tensor_nxt[idx] = tensor[idx];
                        continue;
                    }
                    let mut sum = [0.0f32; 3];
                    let mut cnt = 0.0f32;
                    if x > 0 {
                        let t = tensor[idx - 1];
                        sum = [sum[0] + t[0], sum[1] + t[1], sum[2] + t[2]];
                        cnt += 1.0;
                    }
                    if x + 1 < aw {
                        let t = tensor[idx + 1];
                        sum = [sum[0] + t[0], sum[1] + t[1], sum[2] + t[2]];
                        cnt += 1.0;
                    }
                    if y > 0 {
                        let t = tensor[idx - aw];
                        sum = [sum[0] + t[0], sum[1] + t[1], sum[2] + t[2]];
                        cnt += 1.0;
                    }
                    if y + 1 < ah {
                        let t = tensor[idx + aw];
                        sum = [sum[0] + t[0], sum[1] + t[1], sum[2] + t[2]];
                        cnt += 1.0;
                    }
                    if cnt > 0.0 {
                        let inv = 1.0 / cnt;
                        tensor_nxt[idx] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
                    }
                }
            }
            std::mem::swap(&mut tensor, &mut tensor_nxt);
        }
    }

    let mut tangent_coh = vec![(1.0f32, 0.0f32, 0.0f32); npix];
    let mut axis_weights = vec![[1.0f32; 4]; npix];
    for idx in 0..npix {
        if known[idx] {
            continue;
        }
        let [jxx, jxy, jyy] = tensor[idx];
        let trace = jxx + jyy;
        let diff = jxx - jyy;
        let disc = diff.hypot(2.0 * jxy);
        let lam1 = 0.5 * (trace + disc);
        let lam2 = (0.5 * (trace - disc)).max(0.0);
        let coh = ((lam1 - lam2) / (lam1 + lam2 + 1e-8))
            .powi(2)
            .clamp(0.0, 1.0);
        let phi = 0.5 * (2.0 * jxy).atan2(diff);
        let tx = -phi.sin();
        let ty = phi.cos();
        tangent_coh[idx] = (tx, ty, coh);

        let mut theta = ty.atan2(tx);
        if theta < 0.0 {
            theta += std::f32::consts::PI;
        }
        let s = (theta / std::f32::consts::FRAC_PI_4).clamp(0.0, 4.0 - 1e-6);
        let a0 = (s.floor() as usize) & 3;
        let a1 = (a0 + 1) & 3;
        let frac = s - s.floor();
        let w_orth = 0.01 + 0.99 * (1.0 - coh) * (1.0 - coh);
        let boost = (1.0 + 6.0 * coh) - w_orth;
        let mut aw4 = [w_orth; 4];
        aw4[a0] += (1.0 - frac) * boost;
        aw4[a1] += frac * boost;
        axis_weights[idx] = aw4;
    }

    seed_bfs_unknowns(linear, known, aw, ah);
    let known_snapshot = linear.to_vec();
    let seeded: Vec<[f32; 3]> = (0..npix)
        .into_par_iter()
        .map(|idx| {
            if known[idx] {
                return known_snapshot[idx];
            }
            let (tx, ty, coh) = tangent_coh[idx];
            if coh <= 0.15 {
                return known_snapshot[idx];
            }
            let x = idx % aw;
            let y = idx / aw;
            let hit_pos =
                trace_isophote_ray((x, y), (tx, ty), known, &known_snapshot, (aw, ah), 96);
            let hit_neg =
                trace_isophote_ray((x, y), (-tx, -ty), known, &known_snapshot, (aw, ah), 96);
            let ray_rgb = match (hit_pos, hit_neg) {
                (Some((dp, cp)), Some((dn, cn))) => {
                    let wp = 1.0 / dp.max(0.5);
                    let wn = 1.0 / dn.max(0.5);
                    let inv = 1.0 / (wp + wn);
                    [
                        (wp * cp[0] + wn * cn[0]) * inv,
                        (wp * cp[1] + wn * cn[1]) * inv,
                        (wp * cp[2] + wn * cn[2]) * inv,
                    ]
                }
                (Some((_, cp)), None) => cp,
                (None, Some((_, cn))) => cn,
                (None, None) => return known_snapshot[idx],
            };
            let alpha = ((coh - 0.15) / 0.15).clamp(0.0, 1.0);
            let bfs = known_snapshot[idx];
            [
                bfs[0] * (1.0 - alpha) + ray_rgb[0] * alpha,
                bfs[1] * (1.0 - alpha) + ray_rgb[1] * alpha,
                bfs[2] * (1.0 - alpha) + ray_rgb[2] * alpha,
            ]
        })
        .collect();
    linear.copy_from_slice(&seeded);

    let mut cur = linear.to_vec();
    let mut nxt = cur.clone();
    for _ in 0..pde_iters {
        nxt.par_chunks_mut(aw).enumerate().for_each(|(y, out_row)| {
            let row = y * aw;
            for (x, slot) in out_row.iter_mut().enumerate() {
                let idx = row + x;
                if known[idx] {
                    *slot = cur[idx];
                    continue;
                }
                let [w0, w1, w2, w3] = axis_weights[idx];
                let mut sum = [0.0f32; 3];
                let mut wsum = 0.0f32;
                let mut acc = |nidx: usize, w: f32| {
                    let c = cur[nidx];
                    sum[0] += w * c[0];
                    sum[1] += w * c[1];
                    sum[2] += w * c[2];
                    wsum += w;
                };
                if x > 0 {
                    acc(idx - 1, w0);
                }
                if x + 1 < aw {
                    acc(idx + 1, w0);
                }
                if y > 0 {
                    acc(idx - aw, w2);
                }
                if y + 1 < ah {
                    acc(idx + aw, w2);
                }
                if x > 0 && y > 0 {
                    acc(idx - aw - 1, w1);
                }
                if x + 1 < aw && y + 1 < ah {
                    acc(idx + aw + 1, w1);
                }
                if x + 1 < aw && y > 0 {
                    acc(idx - aw + 1, w3);
                }
                if x > 0 && y + 1 < ah {
                    acc(idx + aw - 1, w3);
                }
                if wsum > 0.0 && wsum.is_finite() {
                    let inv = 1.0 / wsum;
                    *slot = [0, 1, 2].map(|ch| {
                        let v = sum[ch] * inv;
                        if v.is_finite() {
                            v.clamp(lo[ch], hi[ch])
                        } else {
                            cur[idx][ch].clamp(lo[ch], hi[ch])
                        }
                    });
                } else {
                    *slot = [0, 1, 2].map(|ch| cur[idx][ch].clamp(lo[ch], hi[ch]));
                }
            }
        });
        std::mem::swap(&mut cur, &mut nxt);
    }
    for (idx, c) in cur.iter_mut().enumerate() {
        if !known[idx] {
            for ch in 0..3 {
                c[ch] = if c[ch].is_finite() {
                    c[ch].clamp(lo[ch], hi[ch])
                } else {
                    lo[ch]
                };
            }
        }
    }
    linear.copy_from_slice(&cur);
}
