//! How a solid body rings: the free vibration of a linear elastic solid given by nothing but its
//! closed surface.
//!
//! The displacement is a polynomial and its elastic and kinetic energies are integrals of
//! polynomials over the volume, which the divergence theorem turns into integrals over the
//! surface's triangles. The Ritz method on that space (Visscher et al., *J. Acoust. Soc. Am.* 90,
//! 2154, 1991, as resonant ultrasound spectroscopy uses it) leaves one dense symmetric
//! eigenproblem, and no tetrahedra. A free surface needs no condition of its own. Every
//! frequency comes out at or above the body's own, and closes on it as the degree grows.
//!
//! One polynomial covers the whole body, so bodies whose parts move on their own (a tuning fork,
//! a thin bowl, two bodies in one mesh) come out too stiff.

use kerf_geom::linalg::{symmetric_eigen, symmetric_eigen_tridiagonal};
use rayon::prelude::*;

type V3 = [f64; 3];

/// Shape functions for each component of the displacement, at most. The eigenproblem has three
/// times as many unknowns.
const MAX_FUNCTIONS: usize = 290;
/// The degree a body's thinnest direction gets, enough for shear and for the swelling that
/// bending brings.
const THIN_DEGREE: f64 = 4.0;
/// A shape function that is this close to a combination of the others (as a squared norm) is
/// left out.
const DEPENDENT: f64 = 1e-11;
/// Directions the sound is averaged over, spread evenly about the body's own axes, so that turning
/// the body changes nothing.
const DIRECTIONS: u32 = 128;
const AIR_DENSITY: f64 = 1.2;
const AIR_SPEED: f64 = 343.0;

/// An isotropic elastic solid, in SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElasticSolid {
    pub density: f64,
    pub young: f64,
    pub poisson: f64,
    /// Loss factor `η`: a mode at `ω` dies away as `exp(-η ω t / 2)`.
    pub loss: f64,
}

/// One mode as a strike at one place excites it and air carries it off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StruckMode {
    pub freq_hz: f64,
    /// Rate at which the amplitude decays, from the material's loss and from the sound given off.
    pub decay_rate: f64,
    /// Far-field pressure at one metre for a unit impulse, averaged over directions (Pa / N·s).
    pub gain: f64,
}

/// The free modes of a solid body, lowest first, without the six motions that do not bend it.
#[derive(Clone, Debug)]
pub struct SolidModes {
    frame: Frame,
    /// Degree of each shape function along each axis of the frame.
    powers: Vec<[usize; 3]>,
    /// Per mode, the three components' coefficients on [`Self::powers`]; `∫ ρ |φ|² = 1`.
    shapes: Vec<Vec<f64>>,
    frequencies_hz: Vec<f64>,
    decay_rates: Vec<f64>,
    /// Per mode, the root mean square over directions of `∮ φ·n e^{-ik·y} dS`.
    radiation: Vec<f64>,
    triangles: Vec<[V3; 3]>,
}

/// The body's principal axes, scaled so that it just fills `[-1, 1]³`.
#[derive(Clone, Copy, Debug)]
struct Frame {
    center: V3,
    axes: [V3; 3],
    half: V3,
}

impl Frame {
    fn of(triangles: &[[V3; 3]]) -> Option<Self> {
        let (mut area, mut mean) = (0.0, [0.0; 3]);
        let mut second = [0.0; 9];
        for t in triangles {
            let a = len(cross(sub(t[1], t[0]), sub(t[2], t[0])));
            let c = centroid(t);
            area += a;
            for i in 0..3 {
                mean[i] += a * c[i];
                for j in 0..3 {
                    second[3 * i + j] += a * t.iter().map(|p| p[i] * p[j]).sum::<f64>() / 3.0;
                }
            }
        }
        if !(area > 0.0 && area.is_finite()) {
            return None;
        }
        for i in 0..3 {
            for j in 0..3 {
                second[3 * i + j] = second[3 * i + j] / area - mean[i] * mean[j] / (area * area);
            }
        }
        let scale = second[0] + second[4] + second[8];
        let (_, vectors) = symmetric_eigen(&second.map(|x| x / scale), 3);
        let axes: [V3; 3] = std::array::from_fn(|k| std::array::from_fn(|i| vectors[3 * i + k]));
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in triangles.iter().flatten() {
            for k in 0..3 {
                let x = dot(*p, axes[k]);
                lo[k] = lo[k].min(x);
                hi[k] = hi[k].max(x);
            }
        }
        let mut center = [0.0; 3];
        for k in 0..3 {
            for (c, axis) in center.iter_mut().zip(axes[k]) {
                *c += 0.5 * (lo[k] + hi[k]) * axis;
            }
        }
        let half: V3 = std::array::from_fn(|k| 0.5 * (hi[k] - lo[k]));
        let longest = half.iter().copied().fold(0.0, f64::max);
        half.iter()
            .all(|h| *h > 1e-6 * longest)
            .then_some(Self { center, axes, half })
    }

    fn local(&self, p: V3) -> V3 {
        let d = sub(p, self.center);
        std::array::from_fn(|k| dot(d, self.axes[k]) / self.half[k])
    }

    /// The components of a direction along the axes.
    fn turned(&self, n: V3) -> V3 {
        std::array::from_fn(|k| dot(n, self.axes[k]))
    }
}

impl SolidModes {
    /// The modes at or below `max_hz` of the body inside a closed triangle mesh (metres, wound
    /// either way as long as it is wound one way).
    pub fn of_mesh(
        positions: &[V3],
        triangles: &[[u32; 3]],
        solid: ElasticSolid,
        max_hz: f64,
    ) -> Result<Self, String> {
        let ElasticSolid {
            density,
            young,
            poisson,
            loss,
        } = solid;
        if !(density > 0.0
            && young > 0.0
            && loss >= 0.0
            && [density, young, loss].iter().all(|x| x.is_finite()))
        {
            return Err("density and stiffness must be positive, and loss not negative".into());
        }
        if !(poisson > -1.0 && poisson < 0.5) {
            return Err(format!(
                "Poisson's ratio {poisson} is not between -1 and 0.5"
            ));
        }
        let mut faces = triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| positions.get(i as usize).copied());
                Some([a?, b?, c?])
            })
            .collect::<Option<Vec<[V3; 3]>>>()
            .ok_or("a triangle names a point the mesh does not have")?;
        if faces.iter().flatten().flatten().any(|x| !x.is_finite()) {
            return Err("the mesh has a point that is not finite".into());
        }
        let frame = Frame::of(&faces).ok_or("the mesh encloses no volume")?;
        let (degrees, powers) = shape_functions(frame.half);
        let mut moments = Moments::of(&frame, &faces, degrees);
        if moments.at([0, 0, 0]) < 0.0 {
            faces.iter_mut().for_each(|t| t.swap(1, 2));
            moments.values.iter_mut().for_each(|m| *m = -*m);
        }
        if moments.at([0, 0, 0]) <= 1e-9 {
            return Err("the mesh encloses no volume".into());
        }

        let gram = moments.gram(&powers);
        let (basis, root) = orthonormal(&gram, powers.len());
        let kept = basis.len() / powers.len();
        let stiffness = stiffness(&frame, &powers, &basis, &root, poisson);
        let (values, vectors) = symmetric_eigen_tridiagonal(&stiffness, 3 * kept);

        // `values` is ω² in units of E / ρ, and `|φ|² ρ` integrates to one over the real volume,
        // which is `half[0] half[1] half[2]` times the frame's.
        let speed_sq = young / density;
        let norm = (density * frame.half.iter().product::<f64>())
            .sqrt()
            .recip();
        let mut modes = Self {
            frame,
            shapes: Vec::new(),
            frequencies_hz: Vec::new(),
            decay_rates: Vec::new(),
            radiation: Vec::new(),
            triangles: faces,
            powers,
        };
        for (m, value) in values.iter().enumerate().skip(6) {
            let omega = (value.max(0.0) * speed_sq).sqrt();
            let hz = omega / std::f64::consts::TAU;
            if !hz.is_finite() || hz > max_hz {
                break;
            }
            let n = modes.powers.len();
            let mut shape = vec![0.0; 3 * n];
            for axis in 0..3 {
                for i in 0..kept {
                    let c = norm * vectors[(axis * kept + i) * 3 * kept + m];
                    for (s, b) in shape[axis * n..][..n].iter_mut().zip(&basis[i * n..][..n]) {
                        *s += c * b;
                    }
                }
            }
            modes.shapes.push(shape);
            modes.frequencies_hz.push(hz);
            modes.decay_rates.push(0.5 * loss * omega);
        }
        modes.radiate(degrees);
        Ok(modes)
    }

    pub fn frequencies_hz(&self) -> &[f64] {
        &self.frequencies_hz
    }

    /// The point of the surface nearest to `point`, and the outward normal there.
    pub fn surface_near(&self, point: V3) -> (V3, V3) {
        let mut best = (f64::INFINITY, point, [0.0, 1.0, 0.0]);
        for t in &self.triangles {
            let normal = cross(sub(t[1], t[0]), sub(t[2], t[0]));
            let size = len(normal);
            if size <= 0.0 {
                continue;
            }
            let (at, _) = crate::ipc::closest_point_on_triangle(point, t[0], t[1], t[2]);
            let away = len(sub(at, point));
            if away < best.0 {
                best = (away, at, normal.map(|x| x / size));
            }
        }
        (best.1, best.2)
    }

    /// What a blow along `direction` at `point` sets ringing, when the two bodies touch for
    /// `contact_sec`. The force is taken as half a sine wave, so a long touch leaves the high
    /// modes silent.
    pub fn strike(&self, point: V3, direction: V3, contact_sec: f64) -> Vec<StruckMode> {
        let push = self.frame.turned(direction);
        let at = self.frame.local(point);
        let terms = self.terms_at(at);
        let n = self.powers.len();
        (0..self.shapes.len())
            .map(|m| {
                let omega = std::f64::consts::TAU * self.frequencies_hz[m];
                let moved: f64 = (0..3)
                    .map(|k| push[k] * inner(&self.shapes[m][k * n..][..n], &terms))
                    .sum();
                let turns = omega * contact_sec.max(0.0) / std::f64::consts::PI;
                let force = if (turns - 1.0).abs() < 1e-6 {
                    std::f64::consts::FRAC_PI_4
                } else {
                    (0.5 * std::f64::consts::PI * turns).cos() / (1.0 - turns * turns)
                };
                StruckMode {
                    freq_hz: self.frequencies_hz[m],
                    decay_rate: self.decay_rates[m],
                    gain: (moved * force).abs() * omega * self.radiation[m] * AIR_DENSITY
                        / (4.0 * std::f64::consts::PI),
                }
            })
            .collect()
    }

    fn terms_at(&self, at: V3) -> Vec<f64> {
        let top = |k: usize| self.powers.iter().map(|p| p[k]).max().unwrap_or(0);
        let p: [Vec<f64>; 3] = std::array::from_fn(|k| legendre(at[k], top(k)));
        self.powers
            .iter()
            .map(|d| p[0][d[0]] * p[1][d[1]] * p[2][d[2]])
            .collect()
    }

    /// Fill in how strongly each mode sounds, and the energy that takes from it. Each patch of
    /// the surface sends out its own spherical wave (Rayleigh's integral): right where the body
    /// is small beside the wavelength up to the air it drags along, and blind to the shadow the
    /// body casts where it is large.
    fn radiate(&mut self, degrees: [f64; 3]) {
        let n = self.powers.len();
        let top = degrees.iter().copied().fold(0.0, f64::max);
        let patches: Vec<(V3, V3)> = self
            .triangles
            .iter()
            .flat_map(|t| {
                let local = t.map(|p| self.frame.local(p));
                let order = 1 + (0.6 * top * reach(&local)) as usize;
                let area = cross(sub(t[1], t[0]), sub(t[2], t[0]));
                triangle_points(order.min(top as usize + 2))
                    .into_iter()
                    .map(move |(b, w)| (blend(t, b), area.map(|x| x * w)))
                    .collect::<Vec<_>>()
            })
            .collect();
        // Normal displacement of every mode at every patch, times the patch's area.
        let moved: Vec<Vec<f64>> = patches
            .par_iter()
            .map(|(p, area)| {
                let terms = self.terms_at(self.frame.local(*p));
                let normal = self.frame.turned(*area);
                self.shapes
                    .iter()
                    .map(|s| {
                        (0..3)
                            .map(|k| normal[k] * inner(&s[k * n..][..n], &terms))
                            .sum()
                    })
                    .collect()
            })
            .collect();
        let directions: Vec<V3> = (0..DIRECTIONS)
            .map(|i| {
                let z = 1.0 - (2.0 * f64::from(i) + 1.0) / f64::from(DIRECTIONS);
                let turn = 2.399_963_229_728_653 * f64::from(i);
                let r = (1.0 - z * z).sqrt();
                let d = [r * turn.cos(), r * turn.sin(), z];
                std::array::from_fn(|i| (0..3).map(|k| d[k] * self.frame.axes[k][i]).sum())
            })
            .collect();
        self.radiation = (0..self.shapes.len())
            .into_par_iter()
            .map(|m| {
                let k = std::f64::consts::TAU * self.frequencies_hz[m] / AIR_SPEED;
                let power: f64 = directions
                    .iter()
                    .map(|d| {
                        let (mut re, mut im) = (0.0, 0.0);
                        for ((p, _), row) in patches.iter().zip(&moved) {
                            let (s, c) = (k * dot(*d, sub(*p, self.frame.center))).sin_cos();
                            re += row[m] * c;
                            im += row[m] * s;
                        }
                        re * re + im * im
                    })
                    .sum();
                (power / directions.len() as f64).sqrt()
            })
            .collect();
        for m in 0..self.shapes.len() {
            let omega = std::f64::consts::TAU * self.frequencies_hz[m];
            self.decay_rates[m] += AIR_DENSITY * (omega * self.radiation[m]).powi(2)
                / (8.0 * std::f64::consts::PI * AIR_SPEED);
        }
    }
}

/// The degrees to give each axis and the shape functions they allow, `Σ iₖ / degreeₖ ≤ 1`: a
/// body rings in waves of about one length whichever way they run, so a longer axis takes more.
fn shape_functions(half: V3) -> ([f64; 3], Vec<[usize; 3]>) {
    let longest = half.iter().copied().fold(0.0, f64::max);
    let of = |extra: f64| {
        let degrees = half.map(|h| THIN_DEGREE + extra * h / longest);
        let mut powers = Vec::new();
        for i in 0..=degrees[0] as usize {
            for j in 0..=degrees[1] as usize {
                for k in 0..=degrees[2] as usize {
                    let used =
                        i as f64 / degrees[0] + j as f64 / degrees[1] + k as f64 / degrees[2];
                    if used <= 1.0 + 1e-9 {
                        powers.push([i, j, k]);
                    }
                }
            }
        }
        (degrees, powers)
    };
    let mut best = of(0.0);
    for step in 1..=80 {
        let next = of(0.25 * f64::from(step));
        if next.1.len() > MAX_FUNCTIONS {
            break;
        }
        best = next;
    }
    best.1.sort_by_key(|p| (p[0] + p[1] + p[2], *p));
    best
}

/// Integrals over the body of products of Legendre polynomials, one along each axis.
struct Moments {
    side: [usize; 3],
    values: Vec<f64>,
}

impl Moments {
    fn at(&self, d: [usize; 3]) -> f64 {
        self.values[(d[0] * self.side[1] + d[1]) * self.side[2] + d[2]]
    }

    /// `∫ P_a(x) P_b(y) P_c(z) dV` as the flux of `(∫ P_a dx) P_b P_c` through the surface, for
    /// every degree that a product of two shape functions can have.
    fn of(frame: &Frame, triangles: &[[V3; 3]], degrees: [f64; 3]) -> Self {
        let side = degrees.map(|d| 2 * d as usize + 1);
        let wanted: Vec<[usize; 3]> = (0..side[0])
            .flat_map(|a| (0..side[1]).flat_map(move |b| (0..side[2]).map(move |c| [a, b, c])))
            .filter(|d| (0..3).map(|k| d[k] as f64 / degrees[k]).sum::<f64>() <= 2.0 + 1e-9)
            .collect();
        let top = 2 * degrees.iter().copied().fold(0.0, f64::max) as usize + 1;
        let rules: Vec<Vec<(V3, f64)>> = (0..=top / 2 + 2).map(triangle_points).collect();
        let sums: Vec<Vec<f64>> = triangles
            .par_chunks(64)
            .map(|chunk| {
                let mut sum = vec![0.0; wanted.len()];
                for t in chunk {
                    let t = t.map(|p| frame.local(p));
                    let across = cross(sub(t[1], t[0]), sub(t[2], t[0]))[0];
                    if across == 0.0 {
                        continue;
                    }
                    for (b, w) in &rules[points_for(top, reach(&t)).min(rules.len() - 1)] {
                        let p = blend(&t, *b);
                        let x = legendre(p[0], side[0]);
                        let (y, z) = (legendre(p[1], side[1]), legendre(p[2], side[2]));
                        // ∫ P_a = (P_{a+1} − P_{a−1}) / (2a + 1), and ∫ P_0 = P_1.
                        let along: Vec<f64> = (0..side[0])
                            .map(|a| match a {
                                0 => x[1],
                                _ => (x[a + 1] - x[a - 1]) / (2 * a + 1) as f64,
                            })
                            .collect();
                        let w = w * across;
                        for (s, d) in sum.iter_mut().zip(&wanted) {
                            *s += w * along[d[0]] * y[d[1]] * z[d[2]];
                        }
                    }
                }
                sum
            })
            .collect();
        let mut values = vec![0.0; side.iter().product()];
        for sum in &sums {
            for (d, s) in wanted.iter().zip(sum) {
                values[(d[0] * side[1] + d[1]) * side[2] + d[2]] += s;
            }
        }
        Self { side, values }
    }

    /// `∫ φ_i φ_j`, by writing each product of two Legendre polynomials as a sum of them.
    fn gram(&self, powers: &[[usize; 3]]) -> Vec<f64> {
        let n = powers.len();
        let top = powers.iter().flatten().copied().max().unwrap_or(0) + 1;
        let products: Vec<Vec<(usize, f64)>> = (0..top * top)
            .map(|k| legendre_product(k / top, k % top))
            .collect();
        let mut gram = vec![0.0; n * n];
        gram.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
            for (j, out) in row.iter_mut().enumerate() {
                let [px, py, pz] =
                    std::array::from_fn(|k| &products[powers[i][k] * top + powers[j][k]]);
                for (a, ca) in px {
                    for (b, cb) in py {
                        let c: f64 = pz.iter().map(|(c, cc)| cc * self.at([*a, *b, *c])).sum();
                        *out += ca * cb * c;
                    }
                }
            }
        });
        gram
    }
}

/// `P_i P_j` as the degrees and weights of Legendre polynomials (Adams, 1878).
fn legendre_product(i: usize, j: usize) -> Vec<(usize, f64)> {
    // A(r) = (2r − 1)!! / r!
    let a = |r: usize| (1..=r).fold(1.0, |p, k| p * (2 * k - 1) as f64 / k as f64);
    (0..=i.min(j))
        .map(|r| {
            let degree = i + j - 2 * r;
            let weight = a(r) * a(i - r) * a(j - r) / a(i + j - r) * (2 * degree + 1) as f64
                / (2 * (i + j - r) + 1) as f64;
            (degree, weight)
        })
        .collect()
}

/// Rows of coefficients that make the shape functions orthonormal, and the factor `R` with
/// `R Rᵀ` the Gram matrix (Cholesky, largest pivot first, dropping what depends on the rest).
fn orthonormal(gram: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut left: Vec<f64> = (0..n).map(|i| gram[i * n + i]).collect();
    let start: Vec<f64> = left.clone();
    let mut root = vec![0.0; n * n];
    let mut basis: Vec<f64> = Vec::with_capacity(n * n);
    let mut taken = vec![false; n];
    for step in 0..n {
        let Some(pivot) = (0..n)
            .filter(|&i| !taken[i] && left[i] > DEPENDENT * start[i])
            .max_by(|&a, &b| (left[a] / start[a]).total_cmp(&(left[b] / start[b])))
        else {
            break;
        };
        taken[pivot] = true;
        let size = left[pivot].sqrt();
        let pivot_row = root[pivot * n..][..step].to_vec();
        for i in 0..n {
            let row = &mut root[i * n..][..=step];
            row[step] = (gram[i * n + pivot] - inner(&row[..step], &pivot_row)) / size;
            left[i] -= row[step] * row[step];
        }
        // The new function is the pivot's less its part along those before it.
        let mut fresh = vec![0.0; n];
        fresh[pivot] = 1.0;
        for (before, along) in basis.chunks(n).zip(&pivot_row) {
            for (f, b) in fresh.iter_mut().zip(before) {
                *f -= along * b;
            }
        }
        basis.extend(fresh.iter().map(|f| f / size));
    }
    (basis, root)
}

/// The elastic energy's matrix over the orthonormal functions, for a unit Young's modulus.
fn stiffness(
    frame: &Frame,
    powers: &[[usize; 3]],
    basis: &[f64],
    root: &[f64],
    poisson: f64,
) -> Vec<f64> {
    let n = powers.len();
    let kept = basis.len() / n;
    let place: std::collections::HashMap<[usize; 3], usize> =
        powers.iter().enumerate().map(|(i, p)| (*p, i)).collect();
    // Each function's slope along an axis, written so that inner products are integrals.
    let slopes: [Vec<f64>; 3] = std::array::from_fn(|axis| {
        // P'_d = Σ (2k + 1) P_k over k = d − 1, d − 3, …
        let mut derived = vec![0.0; n * n];
        for (i, p) in powers.iter().enumerate() {
            for k in (0..p[axis]).rev().step_by(2) {
                let mut lower = *p;
                lower[axis] = k;
                let slope = (2 * k + 1) as f64 / frame.half[axis];
                for (d, r) in derived[i * n..][..n]
                    .iter_mut()
                    .zip(&root[place[&lower] * n..])
                {
                    *d += slope * r;
                }
            }
        }
        let mut out = vec![0.0; kept * n];
        out.par_chunks_mut(n).enumerate().for_each(|(f, row)| {
            for (i, c) in basis[f * n..][..n].iter().enumerate() {
                if *c != 0.0 {
                    for (o, d) in row.iter_mut().zip(&derived[i * n..][..n]) {
                        *o += c * d;
                    }
                }
            }
        });
        out
    });
    let shear = 0.5 / (1.0 + poisson);
    let lame = poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
    let size = 3 * kept;
    let mut matrix = vec![0.0; size * size];
    matrix
        .par_chunks_mut(size)
        .enumerate()
        .for_each(|(row, out)| {
            let (a, i) = (row / kept, row % kept);
            for (column, value) in out.iter_mut().enumerate() {
                let (b, j) = (column / kept, column % kept);
                let along =
                    |p: usize, q: usize| inner(&slopes[p][i * n..][..n], &slopes[q][j * n..][..n]);
                *value = if a == b {
                    let all: f64 = (0..3).map(|c| along(c, c)).sum();
                    (lame + shear) * along(a, a) + shear * all
                } else {
                    lame * along(a, b) + shear * along(b, a)
                };
            }
        });
    matrix
}

/// `P_0 … P_top` at `x`.
fn legendre(x: f64, top: usize) -> Vec<f64> {
    let mut p = vec![1.0, x];
    for k in 1..top {
        let next = ((2 * k + 1) as f64 * x * p[k] - k as f64 * p[k - 1]) / (k + 1) as f64;
        p.push(next);
    }
    p
}

/// Gauss points on `[0, 1]`, exact to degree `2 count − 1`.
fn gauss(count: usize) -> Vec<(f64, f64)> {
    let n = count.max(1);
    (0..n)
        .map(|i| {
            let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut slope = 1.0;
            for _ in 0..12 {
                let p = legendre(x, n);
                slope = n as f64 * (x * p[n] - p[n - 1]) / (x * x - 1.0);
                x -= p[n] / slope;
            }
            (0.5 * (1.0 + x), 1.0 / ((1.0 - x * x) * slope * slope))
        })
        .collect()
}

/// Points of a triangle as weights of its corners, with quadrature weights that sum to a half.
fn triangle_points(count: usize) -> Vec<(V3, f64)> {
    let line = gauss(count);
    let mut points = Vec::with_capacity(line.len() * line.len());
    for (u, wu) in &line {
        for (v, wv) in &line {
            points.push(([1.0 - u, u * (1.0 - v), u * v], wu * wv * u));
        }
    }
    points
}

/// Gauss points per side that integrate a polynomial of degree `top` over a triangle reaching
/// `reach` from its middle to rounding: all of them for a large one, few for a small one. On the
/// ellipse of size `ρ` around the triangle the polynomial has grown by at most
/// `(1 + δ + √(δ² + 2δ))^top`, and the rule's error falls as `ρ^{-2 count}`.
fn points_for(top: usize, reach: f64) -> usize {
    let exact = top / 2 + 2;
    (2..exact)
        .find(|&count| {
            (1..60).any(|k| {
                let rho = 1.2f64.powi(k);
                let out = 0.5 * reach * (rho + 1.0 / rho);
                let growth = (1.0 + out + (out * out + 2.0 * out).sqrt()).ln();
                top as f64 * growth - 2.0 * count as f64 * rho.ln() < -32.0
            })
        })
        .unwrap_or(exact)
}

fn reach(t: &[V3; 3]) -> f64 {
    let c = centroid(t);
    t.iter().map(|p| len(sub(*p, c))).fold(0.0, f64::max)
}
fn blend(t: &[V3; 3], b: V3) -> V3 {
    std::array::from_fn(|k| b[0] * t[0][k] + b[1] * t[1][k] + b[2] * t[2][k])
}
fn centroid(t: &[V3; 3]) -> V3 {
    blend(t, [1.0 / 3.0; 3])
}
fn inner(a: &[f64], b: &[f64]) -> f64 {
    kerf_geom::linalg::lanes_dot(a, b)
}
fn sub(a: V3, b: V3) -> V3 {
    std::array::from_fn(|k| a[k] - b[k])
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    std::array::from_fn(|k| {
        let (i, j) = ((k + 1) % 3, (k + 2) % 3);
        a[i] * b[j] - a[j] * b[i]
    })
}
fn len(a: V3) -> f64 {
    dot(a, a).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    const STEEL: ElasticSolid = ElasticSolid {
        density: 7850.0,
        young: 200e9,
        poisson: 0.29,
        loss: 6e-4,
    };

    fn block(size: V3) -> (Vec<V3>, Vec<[u32; 3]>) {
        let points = (0..8usize)
            .map(|i| {
                std::array::from_fn(|k| {
                    if i >> k & 1 == 1 {
                        0.5 * size[k]
                    } else {
                        -0.5 * size[k]
                    }
                })
            })
            .collect();
        let quads = [
            [0, 4, 6, 2],
            [1, 3, 7, 5],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 2, 3, 1],
            [4, 5, 7, 6],
        ];
        let triangles = quads
            .iter()
            .flat_map(|q: &[u32; 4]| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]])
            .collect();
        (points, triangles)
    }

    /// An octahedron divided and pushed out to a sphere.
    fn ball(radius: f64, splits: u32) -> (Vec<V3>, Vec<[u32; 3]>) {
        let axis =
            |k: usize, s: f64| -> V3 { std::array::from_fn(|i| if i == k { s } else { 0.0 }) };
        let mut faces: Vec<[V3; 3]> = (0..8usize)
            .map(|o| {
                let sign = |k: usize| if o >> k & 1 == 1 { -1.0 } else { 1.0 };
                let t = [axis(0, sign(0)), axis(1, sign(1)), axis(2, sign(2))];
                if o.count_ones() % 2 == 1 {
                    [t[0], t[2], t[1]]
                } else {
                    t
                }
            })
            .collect();
        for _ in 0..splits {
            faces = faces
                .iter()
                .flat_map(|[a, b, c]| {
                    let mid = |p: &V3, q: &V3| {
                        let m: V3 = std::array::from_fn(|k| p[k] + q[k]);
                        m.map(|x| x / len(m))
                    };
                    let (ab, bc, ca) = (mid(a, b), mid(b, c), mid(c, a));
                    [[*a, ab, ca], [ab, *b, bc], [ca, bc, *c], [ab, bc, ca]]
                })
                .collect();
        }
        let points = faces
            .iter()
            .flatten()
            .map(|p| p.map(|x| x * radius))
            .collect();
        let triangles = (0..faces.len() as u32)
            .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
            .collect();
        (points, triangles)
    }

    fn moved_to(p: &[V3], turn: f64) -> Vec<V3> {
        let (s, c) = turn.sin_cos();
        p.iter()
            .map(|p| {
                let q = [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]];
                [q[0] + 3.0, c * q[1] - s * q[2] - 1.0, s * q[1] + c * q[2]]
            })
            .collect()
    }

    #[test]
    fn a_ball_rings_at_lambs_frequencies() {
        let (p, t) = ball(0.02, 4);
        let modes = SolidModes::of_mesh(&p, &t, STEEL, 75_000.0).unwrap();
        let shear = (STEEL.young / (2.0 * (1.0 + STEEL.poisson)) / STEEL.density).sqrt();
        // The flat facets hold a little less than the ball does, and shrink its radius by a third
        // of that.
        let volume: f64 = t
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| p[i as usize]);
                dot(a, cross(b, c)) / 6.0
            })
            .sum();
        let radius = (volume * 0.75 / std::f64::consts::PI).cbrt();
        let eta: Vec<f64> = modes
            .frequencies_hz()
            .iter()
            .map(|f| std::f64::consts::TAU * f * radius / shear)
            .collect();
        // Five twisting modes of degree two, at
        // ω a / c_shear = 2.50113 whatever the material, then the five that stretch it, which do depend on it.
        assert_eq!(eta.len(), 10, "{eta:?}");
        for e in &eta[..5] {
            assert!((e - 2.501_13).abs() < 2e-3, "{eta:?}");
        }
        assert!(eta[9] - eta[5] < 1e-3, "{eta:?}");
    }

    #[test]
    fn a_bar_and_a_plate_ring_as_thin_bodies_do() {
        let (length, side) = (0.4, 0.004);
        let (p, t) = block([length, side, side]);
        let bar = SolidModes::of_mesh(&p, &t, STEEL, 1200.0).unwrap();
        let speed = (STEEL.young / STEEL.density).sqrt();
        for (k, root) in [4.730_04f64, 7.853_2, 10.995_6].iter().enumerate() {
            let beam = root * root * side / 12f64.sqrt() * speed
                / (std::f64::consts::TAU * length * length);
            for f in &bar.frequencies_hz()[2 * k..2 * k + 2] {
                assert!((f / beam - 1.0).abs() < 4e-3, "{f} is not {beam}");
            }
        }

        // A free square plate: Leissa (1973), Poisson's ratio 0.3.
        let (width, thick) = (0.3, 0.003);
        let (p, t) = block([width, thick, width]);
        let solid = ElasticSolid {
            poisson: 0.3,
            ..STEEL
        };
        let plate = SolidModes::of_mesh(&p, &t, solid, 700.0).unwrap();
        let unit = thick * (solid.young / (12.0 * solid.density * (1.0 - 0.09))).sqrt()
            / (std::f64::consts::TAU * width * width);
        let found: Vec<f64> = plate.frequencies_hz()[..5]
            .iter()
            .map(|f| f / unit)
            .collect();
        for (f, known) in found.iter().zip([13.468, 19.596, 24.270, 34.801, 34.801]) {
            assert!((f / known - 1.0).abs() < 8e-3, "{found:?}");
        }
    }

    #[test]
    fn where_and_how_a_body_is_struck_shapes_its_sound() {
        let (p, t) = block([0.2, 0.012, 0.05]);
        let modes = SolidModes::of_mesh(&p, &t, STEEL, 12_000.0).unwrap();
        let up = [0.0, 1.0, 0.0];
        let gain = |x: f64, z: f64, contact: f64| modes.strike([x, 0.006, z], up, contact)[0].gain;
        // The first bending mode stands still 0.224 of the length from each end.
        assert!(gain(0.1 - 0.224 * 0.2, 0.0, 0.0) < 0.05 * gain(0.0, 0.0, 0.0));
        // A soft blow keeps the low modes and loses the high ones.
        let share = |contact: f64| {
            let hit = modes.strike([0.09, 0.006, 0.02], up, contact);
            let (low, high): (Vec<_>, Vec<_>) = hit.iter().partition(|m| m.freq_hz < 4000.0);
            let sum = |v: &[&StruckMode]| v.iter().map(|m| m.gain).sum::<f64>();
            sum(&high.iter().collect::<Vec<_>>()) / sum(&low.iter().collect::<Vec<_>>())
        };
        assert!(share(3e-4) < 0.3 * share(5e-5));
        let (at, normal) = modes.surface_near([0.01, 0.4, 0.0]);
        assert!(len(sub(at, [0.01, 0.006, 0.0])) < 1e-12 && len(sub(normal, up)) < 1e-12);
    }

    #[test]
    fn a_body_sounds_the_same_wherever_it_lies() {
        let (p, t) = block([0.12, 0.02, 0.05]);
        let still = SolidModes::of_mesh(&p, &t, STEEL, 20_000.0).unwrap();
        let backwards: Vec<_> = t.iter().map(|[a, b, c]| [*a, *c, *b]).collect();
        let q = moved_to(&p, 0.7);
        let moved = SolidModes::of_mesh(&q, &backwards, STEEL, 20_000.0).unwrap();
        // Corner 7 and the pull along the edge from it to corner 5.
        let edge = |p: &[V3]| {
            let d = sub(p[7], p[5]);
            d.map(|x| x / len(d))
        };
        let (a, b) = (
            still.strike(p[7], edge(&p), 1e-4),
            moved.strike(q[7], edge(&q), 1e-4),
        );
        assert!(a.len() == b.len() && a.len() > 4);
        for (a, b) in a.iter().zip(&b) {
            assert!((a.freq_hz / b.freq_hz - 1.0).abs() < 1e-7);
            assert!(
                (a.gain - b.gain).abs() < 0.02 * a.gain.max(b.gain) + 1e-6,
                "{a:?} {b:?}"
            );
        }
        assert!(SolidModes::of_mesh(&p, &t[..1], STEEL, 1e4).is_err());
    }
}
