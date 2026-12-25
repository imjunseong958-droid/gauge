//! The 3 × 3 algebra a camera solve takes, and dense SVD for its linear steps: rotations by
//! Rodrigues' formula and its inverse (through `gauge_geom::lie::Quat`), the one-sided Jacobi SVD of
//! Hestenes (Golub & Van Loan, *Matrix Computations*, 8.6.4), and, from `gauge_geom::linalg` where
//! every crate finds them, cyclic Jacobi for symmetric matrices (8.5) and Cholesky for the normal
//! equations of [`super::adjust`].
//!
//! Sums of three products are taken in index order everywhere, so that every caller rounds alike.

pub type Vector = [f64; 3];
pub type Matrix = [[f64; 3]; 3];

pub const IDENTITY: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn add(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|k| a[k] + b[k])
}

pub fn minus(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|k| a[k] - b[k])
}

pub fn times(a: Vector, by: f64) -> Vector {
    a.map(|v| v * by)
}

pub fn dot(a: Vector, b: Vector) -> f64 {
    // −0 is the exact identity of addition, so this is a₀b₀ + a₁b₁ + a₂b₂ to the last bit.
    a.iter().zip(b).fold(-0.0, |sum, (x, y)| sum + x * y)
}

pub fn cross(a: Vector, b: Vector) -> Vector {
    // Component k is a_{k+1} b_{k+2} − a_{k+2} b_{k+1}, indices taken cyclically.
    std::array::from_fn(|k| {
        let (next, after) = ((k + 1) % 3, (k + 2) % 3);
        a[next] * b[after] - a[after] * b[next]
    })
}

pub fn length(a: Vector) -> f64 {
    dot(a, a).sqrt()
}

pub fn unit(a: Vector) -> Vector {
    let long = length(a);
    if long > 0.0 {
        times(a, 1.0 / long)
    } else {
        a
    }
}

/// `m v`.
pub fn apply(m: &Matrix, v: Vector) -> Vector {
    m.map(|row| dot(row, v))
}

/// `mᵀ v`.
pub fn apply_back(m: &Matrix, v: Vector) -> Vector {
    std::array::from_fn(|j| dot(column(m, j), v))
}

/// `a b`.
pub fn product(a: &Matrix, b: &Matrix) -> Matrix {
    a.map(|row| std::array::from_fn(|j| dot(row, column(b, j))))
}

pub fn transposed(a: &Matrix) -> Matrix {
    std::array::from_fn(|j| column(a, j))
}

/// `a + b by`.
pub fn plus_scaled(a: &Matrix, b: &Matrix, by: f64) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + by * b[i][j]))
}

pub fn scaled(a: &Matrix, by: f64) -> Matrix {
    // Added to zeros rather than only multiplied, which also makes every −0 a +0.
    plus_scaled(&[[0.0; 3]; 3], a, by)
}

/// Laplace expansion along the first row. The middle minor is taken as it stands and the product
/// subtracted, rather than its cofactor added: the two differ in the sign of a zero.
pub fn determinant(m: &Matrix) -> f64 {
    let minor = |a: usize, b: usize| m[1][a] * m[2][b] - m[1][b] * m[2][a];
    m[0][0] * minor(1, 2) - m[0][1] * minor(0, 2) + m[0][2] * minor(0, 1)
}

/// The matrix of `v ×`.
pub fn skew(v: Vector) -> Matrix {
    let [x, y, z] = v;
    [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]
}

pub fn column(m: &Matrix, j: usize) -> Vector {
    m.map(|row| row[j])
}

pub fn from_columns(a: Vector, b: Vector, c: Vector) -> Matrix {
    transposed(&[a, b, c])
}

/// The adjugate over the determinant: row `i` of the adjugate is the cross product of the two
/// columns after column `i`.
pub fn inverse(m: &Matrix) -> Option<Matrix> {
    let det = determinant(m);
    if det.abs() < 1e-300 {
        return None;
    }
    let columns = transposed(m);
    let adjugate = std::array::from_fn(|i| cross(columns[(i + 1) % 3], columns[(i + 2) % 3]));
    Some(scaled(&adjugate, 1.0 / det))
}

/// The rotation of an axis scaled by its angle (Rodrigues' formula), delegated to `gauge_geom::lie::Quat`.
pub fn rotation(axis: Vector) -> Matrix {
    let [bx, by, bz] = gauge_geom::lie::Quat::exp(axis).to_basis();
    [
        [bx[0], by[0], bz[0]],
        [bx[1], by[1], bz[1]],
        [bx[2], by[2], bz[2]],
    ]
}

/// The axis scaled by its angle of a rotation, the inverse of [`rotation`], delegated to `gauge_geom::lie::Quat`.
pub fn axis_of(r: &Matrix) -> Vector {
    gauge_geom::lie::Quat::from_basis(
        [r[0][0], r[1][0], r[2][0]],
        [r[0][1], r[1][1], r[2][1]],
        [r[0][2], r[1][2], r[2][2]],
    )
    .log()
}

/// The rotation nearest `m`.
pub fn nearest_rotation(m: &Matrix) -> Matrix {
    let (mut u, _, v) = svd3(m);
    let back = transposed(&v);
    // A reflection is not a rotation: turn the least singular direction around.
    if determinant(&product(&u, &back)) < 0.0 {
        u.iter_mut().for_each(|row| row[2] = -row[2]);
    }
    product(&u, &back)
}

/// A rotation part way from `a` to `b`.
pub fn between(a: &Matrix, b: &Matrix, t: f64) -> Matrix {
    let turn = axis_of(&product(b, &transposed(a)));
    product(&rotation(times(turn, t)), a)
}

/// Most sweeps of the Jacobi SVD, and how far from orthogonal two columns may stay.
const SWEEPS: usize = 60;
const ORTHOGONAL: f64 = 1e-15;

/// The plane rotation `(cos, sin)` that makes columns `x` and `y` orthogonal, or `None` when they
/// already are; `worst` is raised to how far from orthogonal they were.
fn jacobi_turn(x: &[f64], y: &[f64], worst: &mut f64) -> Option<(f64, f64)> {
    let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        xx += a * a;
        yy += b * b;
        xy += a * b;
    }
    if xy == 0.0 {
        return None;
    }
    let cosine = xy.abs() / (xx * yy).sqrt().max(1e-300);
    *worst = worst.max(cosine);
    if cosine < ORTHOGONAL {
        return None;
    }
    // The smaller root of t² + 2ζt − 1 = 0 (Golub & Van Loan 8.5.2), for the smaller angle.
    let zeta = (yy - xx) / (2.0 * xy);
    let tangent = if zeta == 0.0 {
        1.0
    } else {
        zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt())
    };
    let cos = 1.0 / (1.0 + tangent * tangent).sqrt();
    Some((cos, cos * tangent))
}

/// Turn columns `p` and `q` of `columns` by `(cos, sin)`.
fn turn_pair(columns: &mut [Vec<f64>], p: usize, q: usize, (cos, sin): (f64, f64)) {
    let (left, right) = columns.split_at_mut(q);
    for (a, b) in left[p].iter_mut().zip(right[0].iter_mut()) {
        let (x, y) = (*a, *b);
        *a = cos * x - sin * y;
        *b = sin * x + cos * y;
    }
}

/// The SVD `A = U diag(s) Vᵀ` of an `m` by `n` matrix in rows (one-sided Jacobi): `U` has
/// `max(m, n)` rows and `n` columns, `s` comes largest first, and `V` is `n` by `n`.
pub fn svd(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let rows = m.max(n);
    // Columns of A, padded with zero rows to at least square, are turned until orthogonal; the
    // same turns applied to the identity give V, and the columns' lengths are the singular values.
    let mut left: Vec<Vec<f64>> = (0..n)
        .map(|j| {
            (0..rows)
                .map(|r| if r < m { a[r * n + j] } else { 0.0 })
                .collect()
        })
        .collect();
    let mut right: Vec<Vec<f64>> = (0..n)
        .map(|j| (0..n).map(|r| if r == j { 1.0 } else { 0.0 }).collect())
        .collect();
    for _ in 0..SWEEPS {
        let mut worst = 0.0f64;
        for p in 0..n {
            for q in p + 1..n {
                if let Some(turn) = jacobi_turn(&left[p], &left[q], &mut worst) {
                    turn_pair(&mut left, p, q, turn);
                    turn_pair(&mut right, p, q, turn);
                }
            }
        }
        if worst < ORTHOGONAL {
            break;
        }
    }
    let lengths: Vec<f64> = left
        .iter()
        .map(|c| c.iter().map(|x| x * x).sum::<f64>().sqrt())
        .collect();
    for (c, length) in left.iter_mut().zip(&lengths) {
        if *length > 1e-300 {
            c.iter_mut().for_each(|x| *x /= length);
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| lengths[j].total_cmp(&lengths[i]));
    // Back to matrices in rows, the columns largest first.
    let in_rows = |columns: &[Vec<f64>], height: usize| -> Vec<f64> {
        (0..height)
            .flat_map(|r| order.iter().map(move |j| columns[*j][r]))
            .collect()
    };
    (
        in_rows(&left, rows),
        order.iter().map(|j| lengths[*j]).collect(),
        in_rows(&right, n),
    )
}

/// The SVD of a 3 by 3 matrix: `U`, its singular values largest first, and `V`.
pub fn svd3(m: &Matrix) -> (Matrix, Vector, Matrix) {
    let flat: Vec<f64> = m.iter().flatten().copied().collect();
    let (u, s, v) = svd(&flat, 3, 3);
    let grid = |x: &[f64]| [[x[0], x[1], x[2]], [x[3], x[4], x[5]], [x[6], x[7], x[8]]];
    let mut left = grid(&u);
    // The column of a zero singular value is undefined: complete the basis.
    if s[2] < 1e-300 {
        let last = cross(column(&left, 0), column(&left, 1));
        for (r, row) in left.iter_mut().enumerate() {
            row[2] = last[r];
        }
    }
    (left, [s[0], s[1], s[2]], grid(&v))
}

/// The unit vector `x` that makes `A x`, of an `m` by `n` matrix in rows, smallest.
pub fn null_vector(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let (_, _, v) = svd(a, m, n);
    // The last column of V, which goes with the least singular value.
    v.chunks(n.max(1))
        .filter_map(|row| row.last().copied())
        .collect()
}

/// The eigenvalues of a symmetric `n` by `n` matrix, smallest first, and their eigenvectors as the
/// columns of a matrix in rows (cyclic Jacobi).
pub use gauge_geom::linalg::symmetric_eigen;

#[cfg(test)]
std::thread_local! {
    static CHOLESKY_WORK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Return and reset the approximate Cholesky factorization work (`n^3 / 3`)
/// accumulated by [`solve_positive`] on the current thread.
#[cfg(test)]
pub(crate) fn take_cholesky_work() -> u64 {
    CHOLESKY_WORK.with(|cell| cell.replace(0))
}

/// Solve `A x = b` in place for a symmetric positive definite `n` by `n` matrix in rows (Cholesky,
/// [`gauge_geom::linalg::solve_spd`]). False when it is not positive definite.
pub fn solve_positive(a: &mut [f64], n: usize, b: &mut [f64]) -> bool {
    #[cfg(test)]
    CHOLESKY_WORK.with(|cell| {
        let dim = n as u64;
        cell.set(cell.get().saturating_add(dim * dim * dim / 3));
    });
    gauge_geom::linalg::solve_spd(a, n, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Row `r` of an `n`-column matrix held in rows.
    fn row(a: &[f64], n: usize, r: usize) -> &[f64] {
        &a[r * n..r * n + n]
    }

    #[test]
    fn an_svd_gives_back_what_it_took() {
        let tall = [
            [3.0, 1.0, 2.0],
            [-1.0, 4.0, 0.5],
            [2.0, 2.0, 7.0],
            [0.1, -3.0, 1.0],
        ];
        let (u, s, v) = svd(tall.as_flattened(), 4, 3);
        for (r, wanted) in tall.iter().enumerate() {
            for (c, entry) in wanted.iter().enumerate() {
                // (U diag(s) Vᵀ)_rc
                let rebuilt: f64 = row(&u, 3, r)
                    .iter()
                    .zip(&s)
                    .zip(row(&v, 3, c))
                    .map(|((left, value), right)| left * value * right)
                    .sum();
                assert!((rebuilt - entry).abs() < 1e-10);
            }
        }
        assert!(s.windows(2).all(|pair| pair[0] >= pair[1]));
    }

    #[test]
    fn eigenvectors_and_cholesky_solve_what_they_were_given() {
        let spd = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]];
        let flat = spd.as_flattened();
        let (values, vectors) = symmetric_eigen(flat, 3);
        let eigen: Matrix = [
            [vectors[0], vectors[1], vectors[2]],
            [vectors[3], vectors[4], vectors[5]],
            [vectors[6], vectors[7], vectors[8]],
        ];
        for (k, value) in values.iter().enumerate() {
            let v = column(&eigen, k);
            assert!(length(minus(apply(&spd, v), times(v, *value))) < 1e-10);
        }
        let mut factored = flat.to_vec();
        let wanted = [1.0, 2.0, 3.0];
        let mut solved = wanted;
        assert!(solve_positive(&mut factored, 3, &mut solved));
        assert!(length(minus(apply(&spd, solved), wanted)) < 1e-12);
    }
}
