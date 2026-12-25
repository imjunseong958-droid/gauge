//! Dense linear algebra on small systems, one copy for every crate: Gaussian elimination with
//! partial pivoting ([`solve_gepp`], [`solve_gepp_dense`]), Cholesky for symmetric positive
//! definite systems ([`solve_spd`]) and cyclic Jacobi for symmetric eigenproblems
//! ([`symmetric_eigen`]), from Golub & Van Loan, *Matrix Computations* (3.4, 4.2, 8.5).
//!
//! Each routine performs the floating-point operations of the copies it replaced in the order
//! they did, so a caller that moved here computes what it computed before, bit for bit. Where
//! those copies differed in a way that changes rounding, the difference is a parameter: the
//! smallest pivot elimination accepts, and how many Jacobi sweeps run before giving up.

/// The solution of `A x = b` for an `N × N` system by Gaussian elimination with partial pivoting,
/// rows taking the first largest pivot of their column. `None` where a pivot is below
/// `pivot_floor` or not finite, or where a component of `x` is not finite.
pub fn solve_gepp<const N: usize>(
    mut a: [[f64; N]; N],
    mut b: [f64; N],
    pivot_floor: f64,
) -> Option<[f64; N]> {
    let mut x = [0.0f64; N];
    gepp_in_place(a.as_flattened_mut(), &mut b, &mut x, N, pivot_floor).then_some(x)
}

/// [`solve_gepp`] on a row-major `n × n` matrix held in a `Vec`. `None` also where `a` is not
/// `n × n` or `b` not `n` long; the empty system has the empty solution.
pub fn solve_gepp_dense(
    mut a: Vec<f64>,
    mut b: Vec<f64>,
    n: usize,
    pivot_floor: f64,
) -> Option<Vec<f64>> {
    if n == 0 {
        return Some(Vec::new());
    }
    if a.len() != n.checked_mul(n)? || b.len() != n {
        return None;
    }
    let mut x = vec![0.0f64; n];
    gepp_in_place(&mut a, &mut b, &mut x, n, pivot_floor).then_some(x)
}

/// Forward elimination and back substitution of [`solve_gepp`] on a row-major `a`, writing the
/// solution into `x`. Entries left of the diagonal are dead once their column is eliminated, so
/// a row swap leaves them as they are.
fn gepp_in_place(a: &mut [f64], b: &mut [f64], x: &mut [f64], n: usize, pivot_floor: f64) -> bool {
    for col in 0..n {
        let mut pivot = col;
        let mut best = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if best < pivot_floor || !best.is_finite() {
            return false;
        }
        if pivot != col {
            for c in col..n {
                a.swap(col * n + c, pivot * n + c);
            }
            b.swap(col, pivot);
        }
        let diag = a[col * n + col];
        for r in (col + 1)..n {
            let f = a[r * n + col] / diag;
            a[r * n + col] = 0.0;
            for c in (col + 1)..n {
                a[r * n + c] -= f * a[col * n + c];
            }
            b[r] -= f * b[col];
        }
    }
    for r in (0..n).rev() {
        let mut s = b[r];
        for c in (r + 1)..n {
            s -= a[r * n + c] * x[c];
        }
        let val = s / a[r * n + r];
        if !val.is_finite() {
            return false;
        }
        x[r] = val;
    }
    true
}

/// Dot product in four lanes, which the compiler can vectorise.
fn lanes_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut lanes = [0.0f64; 4];
    let ((a4, rest_a), (b4, rest_b)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    for (x, y) in a4.iter().zip(b4) {
        for k in 0..4 {
            lanes[k] += x[k] * y[k];
        }
    }
    let mut sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (x, y) in rest_a.iter().zip(rest_b) {
        sum += x * y;
    }
    sum
}

/// Solve `A x = b` in place for a symmetric positive definite `n × n` matrix in rows (Cholesky,
/// `A = L Lᵀ` with `L` left in the lower triangle of `a` and `x` in `b`). False when `A` is not
/// positive definite or `x` is not finite.
pub fn solve_spd(a: &mut [f64], n: usize, b: &mut [f64]) -> bool {
    // Column by column: the diagonal of L from what is left of A's after the columns before,
    // then the entries below it, each row's dot product with this row taken in lanes.
    for j in 0..n {
        let start = j * n;
        let pivot = a[start..start + j]
            .iter()
            .fold(a[start + j], |left, l| left - l * l);
        if !(pivot > 0.0 && pivot.is_finite()) {
            return false;
        }
        let root = pivot.sqrt();
        a[start + j] = root;
        let (done, below) = a.split_at_mut(start + n);
        let factor_row = &done[start..start + j];
        for row in below.chunks_mut(n) {
            row[j] = (row[j] - lanes_dot(&row[..j], factor_row)) / root;
        }
    }
    // `L y = b` from the top, then `Lᵀ x = y` from the bottom, reading `Lᵀ` down L's columns.
    for i in 0..n {
        let row = &a[i * n..i * n + i];
        let left = row
            .iter()
            .zip(&b[..i])
            .fold(b[i], |left, (l, y)| left - l * y);
        b[i] = left / a[i * n + i];
    }
    for i in (0..n).rev() {
        let left = (i + 1..n).fold(b[i], |left, k| left - a[k * n + i] * b[k]);
        b[i] = left / a[i * n + i];
    }
    b.iter().all(|value| value.is_finite())
}

/// How many sweeps [`symmetric_eigen`] runs at most before it stops short of convergence.
pub const JACOBI_SWEEPS: usize = 100;

/// The eigenvalues of a symmetric `n × n` matrix in rows, smallest first, and their eigenvectors
/// as the columns of a matrix in rows (cyclic Jacobi, at most [`JACOBI_SWEEPS`] sweeps).
pub fn symmetric_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    symmetric_eigen_sweeps(a, n, JACOBI_SWEEPS)
}

/// The pairs `(p, q)` with `p < q < n`, row by row: the entries above the diagonal.
fn above_diagonal(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |p| (p + 1..n).map(move |q| (p, q)))
}

/// Turns the pair of entries `i` and `j` of `v` by the plane rotation with cosine `c` and sine
/// `s`: `(x, y)` → `(c x − s y, s x + c y)`.
#[inline]
fn rotate_pair(v: &mut [f64], i: usize, j: usize, c: f64, s: f64) {
    let (x, y) = (v[i], v[j]);
    v[i] = c * x - s * y;
    v[j] = s * x + c * y;
}

/// [`symmetric_eigen`] with at most `max_sweeps` sweeps. It stops early once the squares of the
/// entries off the diagonal sum below `1e-30`, an absolute bound that a matrix with large entries
/// may never reach: there every sweep runs, and the count changes the last bits of the result.
/// Equal eigenvalues keep the order of their diagonal entries.
pub fn symmetric_eigen_sweeps(a: &[f64], n: usize, max_sweeps: usize) -> (Vec<f64>, Vec<f64>) {
    let at = move |r: usize, c: usize| r * n + c;
    let mut m = a.to_vec();
    // The rotations so far, accumulated from the identity; its columns become the eigenvectors.
    let mut basis: Vec<f64> = (0..n * n)
        .map(|k| if k % (n + 1) == 0 { 1.0 } else { 0.0 })
        .collect();
    for _ in 0..max_sweeps {
        let off_diagonal = above_diagonal(n).fold(0.0, |sum, (p, q)| {
            let x = m[at(p, q)];
            sum + x * x
        });
        if off_diagonal < 1e-30 {
            break;
        }
        for (p, q) in above_diagonal(n) {
            let apq = m[at(p, q)];
            if apq.abs() < 1e-300 {
                continue;
            }
            // The smaller root `t = tan θ` of `t² + 2 cot(2θ) t − 1 = 0`, the rotation that zeroes
            // entry (p, q) (Golub & Van Loan 8.5.2).
            let cot2 = (m[at(q, q)] - m[at(p, p)]) / (2.0 * apq);
            let t = if cot2 == 0.0 {
                1.0
            } else {
                cot2.signum() / (cot2.abs() + (cot2 * cot2 + 1.0).sqrt())
            };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            // `m ← Jᵀ m J`: the columns p and q, then the rows; the basis takes the columns.
            for k in 0..n {
                rotate_pair(&mut m, at(k, p), at(k, q), c, s);
            }
            for k in 0..n {
                rotate_pair(&mut m, at(p, k), at(q, k), c, s);
            }
            for k in 0..n {
                rotate_pair(&mut basis, at(k, p), at(k, q), c, s);
            }
        }
    }
    let diagonal: Vec<f64> = (0..n).map(|i| m[at(i, i)]).collect();
    let mut rank: Vec<usize> = (0..n).collect();
    rank.sort_by(|&x, &y| diagonal[x].total_cmp(&diagonal[y]));
    let values = rank.iter().map(|&j| diagonal[j]).collect();
    let vectors = (0..n * n).map(|i| basis[at(i / n, rank[i % n])]).collect();
    (values, vectors)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat_vec(a: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
        (0..n)
            .map(|r| (0..n).map(|c| a[r * n + c] * x[c]).sum())
            .collect()
    }

    fn norm(v: &[f64]) -> f64 {
        v.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// A random `n × n` matrix with a dominant diagonal, so it is well conditioned.
    fn conditioned(seed: &[f64], n: usize) -> Vec<f64> {
        let mut a: Vec<f64> = seed.iter().take(n * n).copied().collect();
        for i in 0..n {
            a[i * n + i] += 2.0 * n as f64 * a[i * n + i].signum().max(0.5);
        }
        a
    }

    proptest::proptest! {
        /// Gaussian elimination is backward stable: the residual of a well-conditioned system
        /// is a few ulps of `‖A‖ ‖x‖`, and the fixed-size and dense forms agree bit for bit.
        #[test]
        fn gepp_solves_and_its_two_forms_agree(
            seed in proptest::collection::vec(-1.0f64..1.0, 36),
            b in proptest::array::uniform6(-10.0f64..10.0),
        ) {
            let n = 6;
            let a = conditioned(&seed, n);
            let fixed: [[f64; 6]; 6] = std::array::from_fn(|r| std::array::from_fn(|c| a[r * n + c]));
            let x = solve_gepp(fixed, b, 1e-12).expect("a dominant diagonal is regular");
            let dense = solve_gepp_dense(a.clone(), b.to_vec(), n, 1e-12).expect("regular");
            for k in 0..n {
                proptest::prop_assert_eq!(x[k].to_bits(), dense[k].to_bits());
            }
            let residual: Vec<f64> = mat_vec(&a, n, &x).iter().zip(b).map(|(l, r)| l - r).collect();
            let scale = a.iter().fold(0.0f64, |m, v| m.max(v.abs())) * norm(&x) * n as f64;
            proptest::prop_assert!(norm(&residual) <= 1e-13 * scale.max(1.0));
        }

        /// Cholesky solves a symmetric positive definite `Bᵀ B + I` to a small residual and
        /// agrees with elimination.
        #[test]
        fn cholesky_solves_spd_systems(
            seed in proptest::collection::vec(-1.0f64..1.0, 25),
            b in proptest::array::uniform5(-10.0f64..10.0),
        ) {
            let n = 5;
            let mut a = vec![0.0; n * n];
            for r in 0..n {
                for c in 0..n {
                    a[r * n + c] = (0..n).map(|k| seed[k * n + r] * seed[k * n + c]).sum::<f64>()
                        + if r == c { 1.0 } else { 0.0 };
                }
            }
            let mut factor = a.clone();
            let mut x = b.to_vec();
            proptest::prop_assert!(solve_spd(&mut factor, n, &mut x));
            let residual: Vec<f64> = mat_vec(&a, n, &x).iter().zip(b).map(|(l, r)| l - r).collect();
            proptest::prop_assert!(norm(&residual) <= 1e-12 * norm(&b).max(1.0));
            let by_gepp = solve_gepp_dense(a, b.to_vec(), n, 1e-12).expect("regular");
            for k in 0..n {
                proptest::prop_assert!((x[k] - by_gepp[k]).abs() <= 1e-11 * (1.0 + x[k].abs()));
            }
        }

        /// Jacobi gives an orthonormal eigenbasis with `A v = λ v`, eigenvalues ascending.
        #[test]
        fn jacobi_diagonalises_symmetric_matrices(
            seed in proptest::collection::vec(-3.0f64..3.0, 16),
        ) {
            let n = 4;
            let a: Vec<f64> = (0..n * n)
                .map(|i| {
                    let (r, c) = (i / n, i % n);
                    seed[r.min(c) * n + r.max(c)]
                })
                .collect();
            let (values, vectors) = symmetric_eigen(&a, n);
            for w in values.windows(2) {
                proptest::prop_assert!(w[0] <= w[1]);
            }
            for k in 0..n {
                let v: Vec<f64> = (0..n).map(|r| vectors[r * n + k]).collect();
                let image = mat_vec(&a, n, &v);
                let off: Vec<f64> = image.iter().zip(&v).map(|(i, x)| i - values[k] * x).collect();
                proptest::prop_assert!(norm(&off) < 1e-10);
                for j in 0..n {
                    let d: f64 = (0..n).map(|r| vectors[r * n + k] * vectors[r * n + j]).sum();
                    let want = if j == k { 1.0 } else { 0.0 };
                    proptest::prop_assert!((d - want).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn refuses_what_is_singular_or_not_positive_definite() {
        assert_eq!(
            solve_gepp([[1.0, 2.0], [2.0, 4.0]], [1.0, 1.0], 1e-12),
            None
        );
        assert_eq!(
            solve_gepp([[f64::NAN, 0.0], [0.0, 1.0]], [1.0, 1.0], 1e-12),
            None
        );
        assert_eq!(solve_gepp_dense(vec![1.0; 3], vec![1.0; 2], 2, 1e-12), None);
        assert_eq!(
            solve_gepp_dense(Vec::new(), Vec::new(), 0, 1e-12),
            Some(Vec::new())
        );
        // The pivot floor is the caller's: 1e-13 is a pivot under one floor and not the other.
        assert!(solve_gepp([[1e-13]], [1.0], 1e-14).is_some());
        assert!(solve_gepp([[1e-13]], [1.0], 1e-12).is_none());
        let mut indefinite = [1.0, 2.0, 2.0, 1.0];
        assert!(!solve_spd(&mut indefinite, 2, &mut [1.0, 1.0]));
    }

    /// The Hilbert matrix of order 8 has condition number near `1.5e10`: elimination with
    /// pivoting still leaves a residual of a few ulps (backward stability), while the error in
    /// `x` grows with the condition number, as Higham's bound `‖δx‖/‖x‖ ≲ κ u` says.
    #[test]
    fn an_ill_conditioned_system_keeps_a_small_residual() {
        const N: usize = 8;
        let a: [[f64; N]; N] =
            std::array::from_fn(|r| std::array::from_fn(|c| 1.0 / (r + c + 1) as f64));
        let truth = [1.0; N];
        let b: [f64; N] = std::array::from_fn(|r| (0..N).map(|c| a[r][c]).sum());
        let x = solve_gepp(a, b, 1e-14).expect("regular, if barely");
        let residual: Vec<f64> = (0..N)
            .map(|r| (0..N).map(|c| a[r][c] * x[c]).sum::<f64>() - b[r])
            .collect();
        assert!(norm(&residual) < 1e-14 * norm(&b), "{residual:?}");
        let error: Vec<f64> = x.iter().zip(truth).map(|(x, t)| x - t).collect();
        assert!(norm(&error) / norm(&truth) < 1.5e10 * f64::EPSILON * 10.0);
        let mut spd = a.as_flattened().to_vec();
        let mut y = b.to_vec();
        assert!(solve_spd(&mut spd, N, &mut y));
        let error: Vec<f64> = y.iter().zip(truth).map(|(y, t)| y - t).collect();
        assert!(norm(&error) / norm(&truth) < 1.5e10 * f64::EPSILON * 10.0);
    }
}
