//! Rest data and local projections of the co-rotational surface energy.
//!
//! The linearised membrane term $\frac{k_s}{2} \Delta x^\top L_+ \Delta x$ is the sum over edges
//! of $\frac{k_s}{2} w_{ij}^+ \|(x_i - x_j) - (X_i - X_j)\|^2$. The co-rotational energy keeps
//! every weight and replaces each rest edge by its image under the rotation that fits the
//! triangle best, so the quadratic part, and with it the system matrix, stays the same:
//! $$E_s(x) = \frac{k_s}{2} \sum_t \min_{Q_t} \sum_{k \in t} c_{tk} \|e_k - Q_t \bar e_k\|^2,
//! \qquad \sum_{t \ni ij} c_{t,ij} = w_{ij}^+ .$$
//! $\bar e_k$ are the rest edges in the triangle's own plane and $Q_t$ is a $3 \times 2$ matrix
//! with orthonormal columns, the image of the rest tangent frame under a rotation. An edge splits
//! its weight evenly between the triangles that share it.
//!
//! The bending term $\frac{k_b}{2} \|M^{-1/2} L_+ \Delta x\|^2$ becomes
//! $\frac{k_b}{2} \sum_i M_i^{-1} (\|(L_+ x)_i\| - \|(L_+ X)_i\|)^2$: each vertex's Laplacian
//! vector is compared with the nearest vector of its rest length, as the bending constraint of
//! Projective Dynamics does (Bouaziz et al. 2014).

use gauge_geom::dec::{CotangentOperator, DecError};

type V3 = [f64; 3];

#[inline]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn scaled(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// `a * s + b * t`.
#[inline]
fn mix(a: V3, s: f64, b: V3, t: f64) -> V3 {
    [
        a[0] * s + b[0] * t,
        a[1] * s + b[1] * t,
        a[2] * s + b[2] * t,
    ]
}

/// The unit vector along `a`, or `None` when `a` is too short or not finite.
#[inline]
fn unit(a: V3, floor: f64) -> Option<V3> {
    let len = dot(a, a).sqrt();
    (len.is_finite() && len > floor).then(|| scaled(a, 1.0 / len))
}

/// One triangle's rest edges, `v[k] -> v[k + 1]`, in its own plane.
#[derive(Clone, Debug)]
struct TriRest {
    v: [usize; 3],
    /// The share of each edge's positive weight this triangle carries.
    c: [f64; 3],
    /// Rest edges in the coordinates of `basis`.
    e2: [[f64; 2]; 3],
    /// Orthonormal rest tangent frame.
    basis: [V3; 2],
    /// $\sum_k c_k \|\bar e_k\|^2$, the size a singular value is judged against.
    scale: f64,
}

/// An edge of the operator no usable triangle carries. It keeps the linearised term.
#[derive(Clone, Debug)]
struct OrphanEdge {
    lo: usize,
    hi: usize,
    w: f64,
    /// `X_hi - X_lo`.
    rest: V3,
}

/// One triangle's rest 2D inverse edge matrix $D_m^{-1}$ and rest area for 2D Stable Neo-Hookean.
#[derive(Clone, Copy, Debug)]
struct NeoTriRest {
    v: [usize; 3],
    /// Inverse of $[\bar e_1, \bar e_2] \in \mathbb{R}^{2\times 2}$ in the triangle rest plane.
    dm_inv: [[f64; 2]; 2],
    area: f64,
}

/// One interior mesh edge hinge `(e0, e1)` with opposite vertices `(o0, o1)` for discrete shells
/// dihedral bending $\frac{k_b}{2} w_h (\theta - \bar\theta)^2$ (Grinspun et al. 2003).
#[derive(Clone, Copy, Debug)]
struct HingeRest {
    e0: usize,
    e1: usize,
    o0: usize,
    o1: usize,
    rest_angle: f64,
    weight: f64,
}

/// Everything the co-rotational and 2D Stable Neo-Hookean energies need from the rest mesh.
#[derive(Clone, Debug)]
pub(crate) struct CorotRest {
    tris: Vec<TriRest>,
    orphans: Vec<OrphanEdge>,
    /// $(L_+ X)_i$.
    rest_lap: Vec<V3>,
    /// $\|(L_+ X)_i\|$.
    rest_lap_len: Vec<f64>,
    neo_tris: Vec<NeoTriRest>,
    hinges: Vec<HingeRest>,
}

/// Elastic energy and its unmasked gradient at one configuration.
pub(crate) struct CorotElastic {
    pub energy: f64,
    /// `3 * n` entries. The caller zeroes the rows of fixed vertices.
    pub grad: Vec<f64>,
}

impl CorotRest {
    pub(crate) fn build(
        rest: &[V3],
        triangles: &[[u32; 3]],
        op: &CotangentOperator,
    ) -> Result<Self, DecError> {
        let n = rest.len();
        let cols = op.col_idx();
        let weights = op.positive_weights();
        // The slot of the directed entry `a -> b` in the operator's rows.
        let slot = |a: usize, b: usize| -> Option<usize> {
            let range = op.row_range(a);
            let start = range.start;
            cols[range].binary_search(&b).ok().map(|at| start + at)
        };

        let mut share = vec![0u32; cols.len()];
        let mut framed: Vec<([usize; 3], [usize; 3], [V3; 2])> = Vec::new();
        let mut neo_tris = Vec::with_capacity(triangles.len());
        type EdgeOppList = Vec<(usize, f64, bool)>;
        let mut edge_adj: std::collections::BTreeMap<(usize, usize), EdgeOppList> =
            std::collections::BTreeMap::new();
        for tri in triangles {
            let v = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            if v.iter().any(|&i| i >= n) || v[0] == v[1] || v[1] == v[2] || v[2] == v[0] {
                continue;
            }
            let e01 = sub(rest[v[1]], rest[v[0]]);
            let e02 = sub(rest[v[2]], rest[v[0]]);
            let normal = cross(e01, e02);
            let area = 0.5 * dot(normal, normal).sqrt();
            let (Some(b1), Some(nrm)) = (unit(e01, 0.0), unit(normal, 0.0)) else {
                continue;
            };
            let Some(b2) = unit(cross(nrm, b1), 0.0) else {
                continue;
            };
            let dm00 = dot(e01, b1);
            let dm10 = dot(e01, b2);
            let dm01 = dot(e02, b1);
            let dm11 = dot(e02, b2);
            let det = dm00 * dm11 - dm01 * dm10;
            if det.abs() > 1e-18 && area > 1e-18 {
                let inv_det = 1.0 / det;
                neo_tris.push(NeoTriRest {
                    v,
                    dm_inv: [
                        [dm11 * inv_det, -dm01 * inv_det],
                        [-dm10 * inv_det, dm00 * inv_det],
                    ],
                    area,
                });
                for k in 0..3 {
                    let a = v[k];
                    let b = v[(k + 1) % 3];
                    let opp = v[(k + 2) % 3];
                    let (lo, hi, forward) = if a < b { (a, b, true) } else { (b, a, false) };
                    edge_adj
                        .entry((lo, hi))
                        .or_default()
                        .push((opp, area, forward));
                }
            }
            let mut slots = [0usize; 3];
            let mut found = true;
            for k in 0..3 {
                let (a, b) = (v[k], v[(k + 1) % 3]);
                match slot(a.min(b), a.max(b)) {
                    Some(s) => slots[k] = s,
                    None => found = false,
                }
            }
            if !found {
                continue;
            }
            for s in slots {
                share[s] += 1;
            }
            framed.push((v, slots, [b1, b2]));
        }

        let mut hinges = Vec::new();
        for ((lo, hi), inc) in edge_adj {
            if inc.len() != 2 {
                continue;
            }
            let (o0, a0, o1, a1) = if inc[0].2 && !inc[1].2 {
                (inc[0].0, inc[0].1, inc[1].0, inc[1].1)
            } else if !inc[0].2 && inc[1].2 {
                (inc[1].0, inc[1].1, inc[0].0, inc[0].1)
            } else {
                (inc[0].0, inc[0].1, inc[1].0, inc[1].1)
            };
            let e = sub(rest[hi], rest[lo]);
            let e2_len = dot(e, e);
            let denom = a0 + a1;
            if e2_len > 1e-18 && denom > 1e-18 {
                let rest_angle = dihedral_angle(rest[lo], rest[hi], rest[o0], rest[o1]);
                hinges.push(HingeRest {
                    e0: lo,
                    e1: hi,
                    o0,
                    o1,
                    rest_angle,
                    weight: (3.0 * e2_len / denom).min(1e6),
                });
            }
        }

        let mut tris = Vec::with_capacity(framed.len());
        for (v, slots, basis) in framed {
            let mut c = [0.0f64; 3];
            let mut e2 = [[0.0f64; 2]; 3];
            let mut scale = 0.0f64;
            for k in 0..3 {
                let e = sub(rest[v[(k + 1) % 3]], rest[v[k]]);
                e2[k] = [dot(e, basis[0]), dot(e, basis[1])];
                c[k] = weights[slots[k]] / f64::from(share[slots[k]]);
                scale += c[k] * (e2[k][0] * e2[k][0] + e2[k][1] * e2[k][1]);
            }
            if !(scale.is_finite() && scale > 0.0) {
                // Every edge has zero weight, so the triangle carries no energy.
                continue;
            }
            tris.push(TriRest {
                v,
                c,
                e2,
                basis,
                scale,
            });
        }

        let mut orphans = Vec::new();
        for lo in 0..n {
            for k in op.row_range(lo) {
                let hi = cols[k];
                if hi > lo && share[k] == 0 && weights[k] > 0.0 {
                    orphans.push(OrphanEdge {
                        lo,
                        hi,
                        w: weights[k],
                        rest: sub(rest[hi], rest[lo]),
                    });
                }
            }
        }

        let mut rest_lap = vec![[0.0f64; 3]; n];
        let mut axis_in = vec![0.0f64; n];
        let mut axis_out = vec![0.0f64; n];
        for axis in 0..3 {
            for i in 0..n {
                axis_in[i] = rest[i][axis];
            }
            op.apply_positive(&axis_in, &mut axis_out)?;
            for i in 0..n {
                rest_lap[i][axis] = axis_out[i];
            }
        }
        let rest_lap_len = rest_lap.iter().map(|l| dot(*l, *l).sqrt()).collect();

        Ok(Self {
            tris,
            orphans,
            rest_lap,
            rest_lap_len,
            neo_tris,
            hinges,
        })
    }

    /// The elastic energy at `q` (`3 * n` coordinates) with every projection at its optimum, and
    /// its gradient. The gradient of the energy with the projections held fixed is the same
    /// vector, since each projection minimises the energy.
    pub(crate) fn elastic(
        &self,
        op: &CotangentOperator,
        stretch: f64,
        bending: f64,
        q: &[f64],
    ) -> Result<CorotElastic, DecError> {
        let n = self.rest_lap.len();
        let at = |i: usize| -> V3 { [q[i * 3], q[i * 3 + 1], q[i * 3 + 2]] };
        let mut grad = vec![0.0f64; n * 3];
        let mut energy = 0.0f64;

        if stretch > 0.0 {
            let mut sum = 0.0f64;
            for tri in &self.tris {
                let x = [at(tri.v[0]), at(tri.v[1]), at(tri.v[2])];
                let e = [sub(x[1], x[0]), sub(x[2], x[1]), sub(x[0], x[2])];
                let frame = project_triangle(tri, &e);
                for k in 0..3 {
                    let target = mix(frame[0], tri.e2[k][0], frame[1], tri.e2[k][1]);
                    let r = sub(e[k], target);
                    sum += tri.c[k] * dot(r, r);
                    let (a, b) = (tri.v[k] * 3, tri.v[(k + 1) % 3] * 3);
                    let f = stretch * tri.c[k];
                    for axis in 0..3 {
                        grad[b + axis] += f * r[axis];
                        grad[a + axis] -= f * r[axis];
                    }
                }
            }
            for edge in &self.orphans {
                let r = sub(sub(at(edge.hi), at(edge.lo)), edge.rest);
                sum += edge.w * dot(r, r);
                let f = stretch * edge.w;
                for axis in 0..3 {
                    grad[edge.hi * 3 + axis] += f * r[axis];
                    grad[edge.lo * 3 + axis] -= f * r[axis];
                }
            }
            energy += 0.5 * stretch * sum;
        }

        if bending > 0.0 {
            let inv_m = op.inv_mass();
            let mut lap = vec![[0.0f64; 3]; n];
            let mut axis_in = vec![0.0f64; n];
            let mut axis_out = vec![0.0f64; n];
            for axis in 0..3 {
                for i in 0..n {
                    axis_in[i] = q[i * 3 + axis];
                }
                op.apply_positive(&axis_in, &mut axis_out)?;
                for i in 0..n {
                    lap[i][axis] = axis_out[i];
                }
            }
            // `lap` becomes the residual `M^-1 (L x - p)`.
            let mut sum = 0.0f64;
            for i in 0..n {
                let r = sub(lap[i], self.bend_target(i, lap[i]));
                sum += inv_m[i] * dot(r, r);
                lap[i] = scaled(r, inv_m[i]);
            }
            energy += 0.5 * bending * sum;
            for axis in 0..3 {
                for i in 0..n {
                    axis_in[i] = lap[i][axis];
                }
                op.apply_positive(&axis_in, &mut axis_out)?;
                for i in 0..n {
                    grad[i * 3 + axis] += bending * axis_out[i];
                }
            }
        }

        Ok(CorotElastic { energy, grad })
    }

    /// The vector of the rest Laplacian's length nearest to `lap`.
    fn bend_target(&self, i: usize, lap: V3) -> V3 {
        let rest_len = self.rest_lap_len[i];
        if !rest_len.is_finite() || rest_len <= 0.0 {
            return [0.0; 3];
        }
        let len = dot(lap, lap).sqrt();
        if len.is_finite() && len > 1e-12 * rest_len {
            scaled(lap, rest_len / len)
        } else {
            // Every direction is equally near a zero vector. The rest direction is a fixed choice.
            self.rest_lap[i]
        }
    }

    /// Exact $SO(3)$-invariant 2D Stable Neo-Hookean membrane energy
    /// $\Psi_{2D}(F) = \frac{\mu}{2}(\|F\|_F^2 - 2) - \mu(J - 1) + \frac{\lambda}{2}(J - 1)^2$
    /// (with $J = \sqrt{\|f_1 \times f_2\|^2 + \varepsilon^2}$) plus Grinspun discrete dihedral
    /// hinge bending $\frac{k_b}{2} \sum_h w_h (\theta_h - \bar\theta_h)^2$, returning energy and
    /// unmasked analytical gradient.
    pub(crate) fn stable_neohookean(
        &self,
        stretch: f64,
        bending: f64,
        poisson_ratio: f64,
        q: &[f64],
    ) -> CorotElastic {
        let n = self.rest_lap.len();
        let at = |i: usize| -> V3 { [q[i * 3], q[i * 3 + 1], q[i * 3 + 2]] };
        let mut grad = vec![0.0f64; n * 3];
        let mut energy = 0.0f64;

        if stretch > 0.0 {
            let nu = poisson_ratio.clamp(0.0, 0.48);
            let mu = stretch;
            let lambda = stretch * (2.0 * nu / (1.0 - 2.0 * nu).max(0.04));
            const J_EPS2: f64 = 1e-24;
            for tri in &self.neo_tris {
                let x0 = at(tri.v[0]);
                let x1 = at(tri.v[1]);
                let x2 = at(tri.v[2]);
                let e1 = sub(x1, x0);
                let e2 = sub(x2, x0);
                let d = tri.dm_inv;
                let f1 = mix(e1, d[0][0], e2, d[1][0]);
                let f2 = mix(e1, d[0][1], e2, d[1][1]);
                let a = dot(f1, f1);
                let c_len2 = dot(f2, f2);
                let b = dot(f1, f2);
                let ic = a + c_len2;
                let c = cross(f1, f2);
                let j = (dot(c, c) + J_EPS2).sqrt();
                let jm1 = j - 1.0;
                // Exact algebraic identity: ic - 2*j = (ic^2 - 4*j^2)/(ic + 2*j)
                // = ((||f1||^2 - ||f2||^2)^2 + 4*(f1.f2)^2 - 4*J_EPS2)/(ic + 2*j),
                // eliminating catastrophic cancellation near isometric rest (sigma1 ~= sigma2 ~= 1).
                let amc = a - c_len2;
                let ic_minus_2j = (amc * amc + 4.0 * b * b - 4.0 * J_EPS2) / (ic + 2.0 * j);
                energy += tri.area * (0.5 * mu * ic_minus_2j + 0.5 * lambda * jm1 * jm1);

                let coeff_j = (lambda * jm1 - mu) / j;
                let p1 = mix(f1, mu, cross(f2, c), coeff_j);
                let p2 = mix(f2, mu, cross(c, f1), coeff_j);
                let g1 = scaled(mix(p1, d[0][0], p2, d[0][1]), tri.area);
                let g2 = scaled(mix(p1, d[1][0], p2, d[1][1]), tri.area);
                let (i0, i1, i2) = (tri.v[0] * 3, tri.v[1] * 3, tri.v[2] * 3);
                for a in 0..3 {
                    grad[i1 + a] += g1[a];
                    grad[i2 + a] += g2[a];
                    grad[i0 + a] -= g1[a] + g2[a];
                }
            }
        }

        if bending > 0.0 {
            for h in &self.hinges {
                let pe0 = at(h.e0);
                let pe1 = at(h.e1);
                let po0 = at(h.o0);
                let po1 = at(h.o1);
                let e = sub(pe1, pe0);
                let e_len2 = dot(e, e);
                let e_len = e_len2.sqrt();
                if e_len <= 1e-12 {
                    continue;
                }
                let n0 = cross(e, sub(po0, pe0));
                let n1 = cross(sub(po1, pe0), e);
                let n0_sq = dot(n0, n0);
                let n1_sq = dot(n1, n1);
                if n0_sq <= 1e-24 || n1_sq <= 1e-24 {
                    continue;
                }
                let inv_n0 = 1.0 / n0_sq.sqrt();
                let inv_n1 = 1.0 / n1_sq.sqrt();
                let u0 = scaled(n0, inv_n0);
                let u1 = scaled(n1, inv_n1);
                let e_hat = scaled(e, 1.0 / e_len);
                let theta = dot(cross(u0, u1), e_hat).atan2(dot(u0, u1));
                let mut diff = theta - h.rest_angle;
                if diff > std::f64::consts::PI {
                    diff -= std::f64::consts::TAU;
                } else if diff < -std::f64::consts::PI {
                    diff += std::f64::consts::TAU;
                }
                let kw = bending * h.weight;
                energy += 0.5 * kw * diff * diff;
                let s = kw * diff;
                let g_o0 = scaled(n0, -e_len / n0_sq);
                let g_o1 = scaled(n1, -e_len / n1_sq);
                let g_e0 = mix(
                    n0,
                    dot(sub(pe1, po0), e) / (e_len * n0_sq),
                    n1,
                    dot(sub(pe1, po1), e) / (e_len * n1_sq),
                );
                let g_e1 = mix(
                    n0,
                    dot(sub(po0, pe0), e) / (e_len * n0_sq),
                    n1,
                    dot(sub(po1, pe0), e) / (e_len * n1_sq),
                );
                for (vi, gv) in [(h.e0, g_e0), (h.e1, g_e1), (h.o0, g_o0), (h.o1, g_o1)] {
                    let b = vi * 3;
                    for a in 0..3 {
                        grad[b + a] += s * gv[a];
                    }
                }
            }
        }

        CorotElastic { energy, grad }
    }

    /// Positive SPD-projected diagonal Hessian contribution of [`Self::stable_neohookean`].
    pub(crate) fn stable_neohookean_diag(
        &self,
        stretch: f64,
        bending: f64,
        poisson_ratio: f64,
        out_per_vertex: &mut [f64],
    ) {
        if stretch > 0.0 {
            let nu = poisson_ratio.clamp(0.0, 0.48);
            let k_eff = stretch * (1.0 + 2.0 * nu / (1.0 - 2.0 * nu).max(0.04));
            for tri in &self.neo_tris {
                let d = tri.dm_inv;
                let w1 = d[0][0] * d[0][0] + d[0][1] * d[0][1];
                let w2 = d[1][0] * d[1][0] + d[1][1] * d[1][1];
                let d0x = d[0][0] + d[1][0];
                let d0y = d[0][1] + d[1][1];
                let w0 = d0x * d0x + d0y * d0y;
                let scale = tri.area * k_eff;
                out_per_vertex[tri.v[0]] += scale * w0;
                out_per_vertex[tri.v[1]] += scale * w1;
                out_per_vertex[tri.v[2]] += scale * w2;
            }
        }
        if bending > 0.0 {
            for h in &self.hinges {
                let k = bending * h.weight;
                for vi in [h.e0, h.e1, h.o0, h.o1] {
                    out_per_vertex[vi] += k;
                }
            }
        }
    }
}

fn dihedral_angle(pe0: V3, pe1: V3, po0: V3, po1: V3) -> f64 {
    let e = sub(pe1, pe0);
    let Some(e_hat) = unit(e, 1e-12) else {
        return 0.0;
    };
    let Some(u0) = unit(cross(e, sub(po0, pe0)), 1e-12) else {
        return 0.0;
    };
    let Some(u1) = unit(cross(sub(po1, pe0), e), 1e-12) else {
        return 0.0;
    };
    dot(cross(u0, u1), e_hat).atan2(dot(u0, u1))
}

/// The image of the rest tangent frame under the rotation that fits the triangle's edges `e`
/// best: the $3 \times 2$ matrix $Q$ with orthonormal columns that maximises
/// $\operatorname{tr}(Q^\top G)$ for $G = \sum_k c_k e_k \bar e_k^\top$. It is the orthogonal
/// polar factor $U V^\top$ of $G = U \Sigma V^\top$. A flipped triangle needs no special case,
/// since any two orthonormal vectors in space are a rotation of the rest frame. A collapsed
/// triangle leaves one or both columns free, and they fall back to the rest frame.
fn project_triangle(tri: &TriRest, e: &[V3; 3]) -> [V3; 2] {
    let mut g1 = [0.0f64; 3];
    let mut g2 = [0.0f64; 3];
    for k in 0..3 {
        g1 = mix(g1, 1.0, e[k], tri.c[k] * tri.e2[k][0]);
        g2 = mix(g2, 1.0, e[k], tri.c[k] * tri.e2[k][1]);
    }
    let (a, b, d) = (dot(g1, g1), dot(g1, g2), dot(g2, g2));
    if !(a.is_finite() && b.is_finite() && d.is_finite()) {
        return tri.basis;
    }
    // Leading eigenvector of the symmetric `[[a, b], [b, d]]`, by square roots alone so the
    // result is the same on every machine.
    let v1 = if b == 0.0 {
        if a >= d {
            [1.0, 0.0]
        } else {
            [0.0, 1.0]
        }
    } else {
        let half = 0.5 * (a - d);
        let radius = (half * half + b * b).sqrt();
        let raw = if half >= 0.0 {
            [half + radius, b]
        } else {
            [b, radius - half]
        };
        let len = (raw[0] * raw[0] + raw[1] * raw[1]).sqrt();
        if !(len.is_finite() && len > 0.0) {
            return tri.basis;
        }
        [raw[0] / len, raw[1] / len]
    };
    let v2 = [-v1[1], v1[0]];

    let along = mix(g1, v1[0], g2, v1[1]);
    let s1 = dot(along, along).sqrt();
    if !(s1.is_finite() && s1 > 1e-12 * tri.scale) {
        return tri.basis;
    }
    let u1 = scaled(along, 1.0 / s1);
    let across = mix(g1, v2[0], g2, v2[1]);
    let across = mix(across, 1.0, u1, -dot(across, u1));
    let u2 = unit(across, 1e-9 * s1)
        .or_else(|| {
            // The triangle collapsed onto a line. Keep the rest frame's second direction.
            let rest = mix(tri.basis[0], v2[0], tri.basis[1], v2[1]);
            unit(mix(rest, 1.0, u1, -dot(rest, u1)), 1e-6)
        })
        .unwrap_or_else(|| {
            // That direction lies along the line too. Take the coordinate axis furthest from it.
            let mut axis = 0;
            for k in 1..3 {
                if u1[k].abs() < u1[axis].abs() {
                    axis = k;
                }
            }
            let mut pick = [0.0f64; 3];
            pick[axis] = 1.0;
            unit(mix(pick, 1.0, u1, -u1[axis]), 0.0).unwrap_or(tri.basis[1])
        });

    [mix(u1, v1[0], u2, v2[0]), mix(u1, v1[1], u2, v2[1])]
}

/// Cyclic Jacobi eigendecomposition of a small symmetric $m\times m$ matrix `a`, returning
/// `(eigenvalues, eigenvectors_columns)`.
pub(crate) fn jacobi_sym_eig(mut a: Vec<f64>, m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; m * m];
    for i in 0..m {
        v[i * m + i] = 1.0;
    }
    for _ in 0..40 {
        let mut max_off = 0.0f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                max_off = max_off.max(apq.abs());
                if apq.abs() <= 1e-14 {
                    continue;
                }
                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;
                for r in 0..m {
                    if r != p && r != q {
                        let arp = a[r * m + p];
                        let arq = a[r * m + q];
                        a[r * m + p] = c * arp - s * arq;
                        a[p * m + r] = a[r * m + p];
                        a[r * m + q] = s * arp + c * arq;
                        a[q * m + r] = a[r * m + q];
                    }
                    let vrp = v[r * m + p];
                    let vrq = v[r * m + q];
                    v[r * m + p] = c * vrp - s * vrq;
                    v[r * m + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-13 {
            break;
        }
    }
    let evals = (0..m).map(|i| a[i * m + i]).collect();
    (evals, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_neohookean_2d_is_cancellation_free_and_matches_fd_gradient() {
        let rest = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let tris = vec![[0u32, 1, 2]];
        let dec_op = CotangentOperator::try_build(&rest, &tris, Default::default()).unwrap();
        let corot = CorotRest::build(&rest, &tris, &dec_op).unwrap();

        // 1. Pure isotropic tiny stretch (1 + 1e-8) with nu = 0 (lambda = 0):
        //    shear energy 0.5 * mu * (ic - 2j) must stay ~0 with zero catastrophic cancellation.
        let eps = 1e-8;
        let q_iso = vec![0.0, 0.0, 0.0, 1.0 + eps, 0.0, 0.0, 0.0, 1.0 + eps, 0.0];
        let e_iso = corot.stable_neohookean(1.0e5, 0.0, 0.0, &q_iso).energy;
        assert!(
            e_iso.abs() < 1e-16,
            "pure isotropic stretch with nu=0 leaked shear energy: {e_iso:.3e}"
        );

        // 2. Finite-difference gradient parity at finite shear + area stretch.
        let q = vec![0.02, -0.01, 0.03, 1.15, 0.08, -0.02, 0.06, 0.94, 0.05];
        let base = corot.stable_neohookean(2.5e3, 0.0, 0.3, &q);
        let h = 1e-7;
        for i in 0..9 {
            let mut qp = q.clone();
            let mut qm = q.clone();
            qp[i] += h;
            qm[i] -= h;
            let ep = corot.stable_neohookean(2.5e3, 0.0, 0.3, &qp).energy;
            let em = corot.stable_neohookean(2.5e3, 0.0, 0.3, &qm).energy;
            let fd = (ep - em) / (2.0 * h);
            let err = (base.grad[i] - fd).abs() / base.grad[i].abs().max(fd.abs()).max(1.0);
            assert!(
                err < 1e-6,
                "2D Stable Neo-Hookean grad[{i}] mismatch: analytic={} fd={} rel={err:.3e}",
                base.grad[i],
                fd
            );
        }
    }
}
