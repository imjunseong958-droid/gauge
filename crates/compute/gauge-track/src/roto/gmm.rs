//! Colour models made of a few Gaussians with full 3 × 3 covariances, the kind GrabCut keeps for
//! what is in and what is out (C. Rother, V. Kolmogorov and A. Blake, "GrabCut: Interactive
//! Foreground Extraction using Iterated Graph Cuts", SIGGRAPH 2004).
//!
//! A fit has no randomness in it. The colours start as one cluster; the cluster that spreads widest
//! along its main axis is halved across that axis at its mean until there are enough (the binary
//! splitting of Orchard & Bouman, "Color Quantization of Images", IEEE TSP 1991). A few rounds of
//! hard expectation-maximisation then give each colour to the Gaussian that explains it best and
//! refit.

/// One Gaussian: weight, mean, inverse covariance and log normaliser.
#[derive(Clone, Debug, PartialEq)]
pub struct Gauss {
    pub weight: f64,
    pub mean: [f64; 3],
    pub inv: [[f64; 3]; 3],
    /// −log(weight) + ½·log(det Σ) (the 2π term is dropped: it cancels between models).
    pub log_norm: f64,
}

/// A colour model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gmm {
    pub comps: Vec<Gauss>,
}

/// Added to each variance, so that a cluster of one flat colour still has a spread.
const NOISE_FLOOR: f64 = 2e-4;

/// Most components [`Gmm::cost`] sums over.
const MOST_COMPONENTS: usize = 16;

/// Hard EM rounds after the splitting.
const REFITS: usize = 3;

/// Power-iteration steps for a cluster's main axis.
const AXIS_STEPS: usize = 40;

type Sym3 = [[f64; 3]; 3];

/// The cofactor of entry `(r, c)`. Taking the other two rows and columns in cyclic order gives the
/// sign of the cofactor without a separate factor.
fn cofactor(m: &Sym3, r: usize, c: usize) -> f64 {
    let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
    let (c1, c2) = ((c + 1) % 3, (c + 2) % 3);
    m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
}

/// Determinant, expanded along the first row.
fn determinant(m: &Sym3) -> f64 {
    m[0][0] * cofactor(m, 0, 0) + m[0][1] * cofactor(m, 0, 1) + m[0][2] * cofactor(m, 0, 2)
}

/// Inverse as the adjugate over the determinant, or `None` when the matrix is all but singular.
fn inverse(m: &Sym3) -> Option<Sym3> {
    let det = determinant(m);
    if det.abs() < 1e-30 {
        return None;
    }
    Some(std::array::from_fn(|r| {
        std::array::from_fn(|c| cofactor(m, c, r) / det)
    }))
}

fn widen(c: [f32; 3]) -> [f64; 3] {
    c.map(f64::from)
}

/// `a · b`, summed in index order.
fn inner(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The upper triangle of a symmetric 3 × 3, row by row.
const UPPER: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// Count, sum and sum of outer products of the colours of one cluster.
#[derive(Clone, Copy, Default)]
struct Moments {
    count: f64,
    sum: [f64; 3],
    /// Entries of Σ x xᵀ at [`UPPER`].
    outer: [f64; 6],
}

impl Moments {
    fn of_clusters(colours: &[[f32; 3]], cluster: &[usize], clusters: usize) -> Vec<Moments> {
        let mut out = vec![Moments::default(); clusters];
        for (colour, at) in colours.iter().zip(cluster) {
            out[*at].take(*colour);
        }
        out
    }

    fn take(&mut self, colour: [f32; 3]) {
        let x = widen(colour);
        self.count += 1.0;
        for (s, v) in self.sum.iter_mut().zip(x) {
            *s += v;
        }
        for (o, (r, c)) in self.outer.iter_mut().zip(UPPER) {
            *o += x[r] * x[c];
        }
    }

    fn mean(&self) -> [f64; 3] {
        let n = self.count.max(1.0);
        self.sum.map(|s| s / n)
    }

    /// The covariance, with [`NOISE_FLOOR`] on its diagonal.
    fn covariance(&self) -> Sym3 {
        let n = self.count.max(1.0);
        let mean = self.mean();
        let mut out = [[0.0; 3]; 3];
        for (o, (r, c)) in self.outer.iter().zip(UPPER) {
            let v = o / n - mean[r] * mean[c];
            out[r][c] = v;
            out[c][r] = v;
        }
        for (r, row) in out.iter_mut().enumerate() {
            row[r] += NOISE_FLOOR;
        }
        out
    }

    /// The Gaussian of this cluster, holding `count / total` of the colours.
    fn gaussian(&self, total: f64) -> Option<Gauss> {
        let covariance = self.covariance();
        let inv = inverse(&covariance)?;
        let det = determinant(&covariance).max(1e-300);
        let weight = self.count / total;
        Some(Gauss {
            weight,
            mean: self.mean(),
            inv,
            log_norm: -weight.ln() + 0.5 * det.ln(),
        })
    }
}

/// The main axis of a symmetric 3 × 3 and how much it stretches along it, by power iteration from
/// the diagonal direction.
fn main_axis(m: &Sym3) -> ([f64; 3], f64) {
    let mut axis = [0.577; 3];
    let mut stretch = 0.0;
    for _ in 0..AXIS_STEPS {
        let image = m.map(|row| inner(row, axis));
        let norm = inner(image, image).sqrt();
        if norm < 1e-30 {
            break;
        }
        stretch = norm;
        axis = image.map(|v| v / norm);
    }
    (axis, stretch)
}

/// Halve the widest of `clusters` clusters across its main axis, the colours past its mean going to
/// a new cluster `clusters`. False when no cluster has any spread left to split.
fn split_widest(colours: &[[f32; 3]], cluster: &mut [usize], clusters: usize) -> bool {
    let moments = Moments::of_clusters(colours, cluster, clusters);
    let mut widest: Option<(usize, f64, [f64; 3])> = None;
    for (at, m) in moments.iter().enumerate() {
        if m.count < 2.0 {
            continue;
        }
        let (axis, stretch) = main_axis(&m.covariance());
        if stretch > widest.map_or(0.0, |(_, most, _)| most) {
            widest = Some((at, stretch, axis));
        }
    }
    let Some((chosen, stretch, axis)) = widest else {
        return false;
    };
    if stretch <= NOISE_FLOOR * 1.01 {
        return false;
    }
    let cut = inner(axis, moments[chosen].mean());
    for (colour, at) in colours.iter().zip(cluster.iter_mut()) {
        if *at == chosen && inner(axis, widen(*colour)) > cut {
            *at = clusters;
        }
    }
    true
}

impl Gmm {
    /// Fit `k` components to `samples` (at most `max_samples` are used, taken at a fixed stride).
    pub fn fit(samples: &[[f32; 3]], k: usize, max_samples: usize) -> Gmm {
        if samples.is_empty() {
            return Gmm::default();
        }
        let every = samples.len().div_ceil(max_samples.max(1)).max(1);
        let colours: Vec<[f32; 3]> = samples.iter().step_by(every).copied().collect();
        let mut cluster = vec![0; colours.len()];
        let mut clusters = 1;
        while clusters < k && split_widest(&colours, &mut cluster, clusters) {
            clusters += 1;
        }
        let mut model = Gmm::of_clusters(&colours, &cluster, clusters);
        for _ in 0..REFITS {
            for (colour, at) in colours.iter().zip(cluster.iter_mut()) {
                *at = model.best(*colour);
            }
            let refit = Gmm::of_clusters(&colours, &cluster, model.comps.len());
            if refit.comps.is_empty() {
                break;
            }
            model = refit;
        }
        model
    }

    /// One Gaussian for each non-empty cluster that has an inverse covariance.
    fn of_clusters(colours: &[[f32; 3]], cluster: &[usize], clusters: usize) -> Gmm {
        let moments = Moments::of_clusters(colours, cluster, clusters);
        let total = moments.iter().map(|m| m.count).sum::<f64>().max(1.0);
        Gmm {
            comps: moments
                .iter()
                .filter(|m| m.count >= 1.0)
                .filter_map(|m| m.gaussian(total))
                .collect(),
        }
    }

    /// −log of one weighted component's density at `c`, up to the shared constant.
    #[inline]
    fn energy(g: &Gauss, c: [f32; 3]) -> f64 {
        let x = widen(c);
        let d = [x[0] - g.mean[0], x[1] - g.mean[1], x[2] - g.mean[2]];
        let mahalanobis = (0..3).fold(0.0, |q, r| q + d[r] * inner(g.inv[r], d));
        g.log_norm + 0.5 * mahalanobis
    }

    /// The most likely component of colour `c`.
    pub fn best(&self, c: [f32; 3]) -> usize {
        let mut chosen = (0, f64::INFINITY);
        for (at, g) in self.comps.iter().enumerate() {
            let e = Self::energy(g, c);
            if e < chosen.1 {
                chosen = (at, e);
            }
        }
        chosen.0
    }

    /// −log p(c) (up to a constant shared by all models), clamped to a finite range.
    pub fn cost(&self, c: [f32; 3]) -> f64 {
        if self.comps.is_empty() {
            return 10.0;
        }
        let mut energies = [0.0f64; MOST_COMPONENTS];
        let used = self.comps.len().min(MOST_COMPONENTS);
        for (e, g) in energies.iter_mut().zip(&self.comps) {
            *e = Self::energy(g, c);
        }
        let energies = &energies[..used];
        // Subtract the least before exponentiating, so the sum cannot underflow to nothing.
        let least = energies.iter().fold(f64::INFINITY, |a, e| a.min(*e));
        let spread: f64 = energies.iter().map(|e| (least - e).exp()).sum();
        (least - spread.ln()).clamp(-20.0, 60.0)
    }

    pub fn is_empty(&self) -> bool {
        self.comps.is_empty()
    }
}
