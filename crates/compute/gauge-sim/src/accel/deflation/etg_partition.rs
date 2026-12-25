//! Constructive ETG Spectral Diversity $\hat{\delta}(S) = W(\operatorname{conv}(S))$ Island
//! Partitioner & Deflation Rank Allocator (`ZeroModel`, pure `gauge-sim`).
//!
//! Embeds each coupled physical domain $i$ into a 4D dimensionless log-spectral descriptor
//! $$s_i = \bigl(\log_{10}\omega_{\min,i},\; \log_{10}\omega_{\max,i},\; \log_{10} Z_{0,i},\; \log_{10} r_{\text{clock},i}\bigr) \in \mathbb{R}^4$$
//! and estimates convex-hull mean width via $M = 64$ deterministic SplitMix64 isotropic unit
//! directions $\{u_m\}_{m=1}^{64} \subset \mathbb{S}^3$:
//! $$\hat{\delta}(S_C) = \frac{1}{M}\sum_{m=1}^{M}\Bigl(\max_{s \in S_C}\langle u_m, s\rangle - \min_{s \in S_C}\langle u_m, s\rangle\Bigr),$$
//! satisfying exact set monotonicity ($C_1 \subseteq C_2 \implies \hat{\delta}(S_{C_1}) \le \hat{\delta}(S_{C_2})$)
//! and Urysohn/diameter bounds $\frac{c_0}{\sqrt{d}}\operatorname{diam}(S_C) \le \hat{\delta}(S_C) \le \operatorname{diam}(S_C)$
//! (and exact $\max - \min$ on 1D slices).
//!
//! **Epistemic / Open Problem #903 Note:** Lean 4 is not installed in this environment. The
//! partitioning and rank-allocation rules below form a principled `ZeroModel` approximation for
//! Open Problem #903 (constructive finite-$n$ minimum deflation rank), guarded post-hoc at
//! runtime by zero-matvec [`LanczosRitzCertificate`] verification via
//! [`should_grow_rank_from_ritz`].

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use super::ritz::LanczosRitzCertificate;

/// Number of deterministic unit probe directions on $\mathbb{S}^3$ used to estimate mean width.
pub const ETG_NUM_DIRECTIONS: usize = 64;
/// Default deterministic SplitMix64 seed (`"ETG_PART"`).
pub const ETG_DEFAULT_SEED: u64 = 0x4554_475f_5041_5254;
/// Default maximum per-island spectral diversity $\delta_{\max}$ (log-decades).
pub const ETG_DEFAULT_DELTA_MAX: f64 = 2.0;
/// Default weak-coupling edge cut threshold $\tau_{\text{cut}}$.
pub const ETG_DEFAULT_TAU_CUT: f64 = 1e-3;
/// Default normalized-cut regularization weight $\lambda_{\text{cut}}$ for recursive bipartition.
pub const ETG_DEFAULT_LAMBDA_CUT: f64 = 0.25;
/// Default smoothing floor $\eta > 0$ for proportional deflation rank allocation.
pub const ETG_DEFAULT_RANK_ETA: f64 = 0.1;

const LOG_DESCRIPTOR_FLOOR: f64 = 1e-12;

/// Per-domain physical spectral & impedance signature embedded into $\mathbb{R}^4$ log-spectral space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DomainSpectralSignature {
    pub id: String,
    pub omega_min: f64,
    pub omega_max: f64,
    pub z0: f64,
    pub clock_hz: f64,
    pub null_rank: usize,
}

impl DomainSpectralSignature {
    /// Compute the 4D dimensionless log-spectral descriptor
    /// $s_i = (\log_{10}\omega_{\min}, \log_{10}\omega_{\max}, \log_{10} Z_0, \log_{10} r_{\text{clock}})$.
    #[inline]
    pub fn descriptor(&self) -> [f64; 4] {
        let w_min = sanitize_positive(self.omega_min);
        let w_max = sanitize_positive(self.omega_max).max(w_min);
        let z0 = sanitize_positive(self.z0);
        let clock = sanitize_positive(self.clock_hz);
        [w_min.log10(), w_max.log10(), z0.log10(), clock.log10()]
    }
}

#[inline]
fn sanitize_positive(x: f64) -> f64 {
    if x.is_finite() && x > LOG_DESCRIPTOR_FLOOR {
        x
    } else if x.is_finite() {
        LOG_DESCRIPTOR_FLOOR
    } else {
        1.0
    }
}

/// Pairwise coupling edge in the multi-domain EPHS coupling hypergraph.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CouplingHyperedge {
    pub domain_a: usize,
    pub domain_b: usize,
    pub coupling_strength: f64,
    pub is_causal_delay: bool,
}

/// One tightly-coupled, spectrally homogeneous island emitted by [`EtgIslandPartitioner`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectralIsland {
    /// Sorted indices into the input `domains` slice belonging to this island.
    pub domain_indices: Vec<usize>,
    /// Mean-width spectral diversity $\hat{\delta}(S_C)$ of this island.
    pub spectral_diversity: f64,
    /// Aggregate near-nullspace dimension $\sum_{i \in C} r_{\text{null},i}$.
    pub null_rank: usize,
    /// Fastest clock stratum (Hz) present in this island.
    pub max_clock_hz: f64,
}

/// Partitioning result returned by [`EtgIslandPartitioner::partition`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EtgPartitionPlan {
    pub islands: Vec<SpectralIsland>,
    /// Sorted indices into the input `edges` slice that were cut (causal delay, weak coupling,
    /// or recursive spectral bipartition).
    pub cut_edges: Vec<usize>,
    /// Maximum $\hat{\delta}(S_C)$ across all islands in `islands` (`0.0` if empty).
    pub max_island_diversity: f64,
}

/// Deterministic SplitMix64 PRNG generating isotropic unit probe directions on $\mathbb{S}^3$.
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_uniform_open01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_normal_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_uniform_open01();
        let u2 = self.next_uniform_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        (r * theta.cos(), r * theta.sin())
    }

    #[cfg(test)]
    fn next_unit_s3(&mut self) -> [f64; 4] {
        loop {
            let (g0, g1) = self.next_normal_pair();
            let (g2, g3) = self.next_normal_pair();
            let nrm = (g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3).sqrt();
            if nrm.is_finite() && nrm > 1e-12 {
                let inv = 1.0 / nrm;
                return [g0 * inv, g1 * inv, g2 * inv, g3 * inv];
            }
        }
    }
}

fn generate_unit_directions(seed: u64) -> [[f64; 4]; ETG_NUM_DIRECTIONS] {
    // Generate 16 independent SplitMix64 Haar-random O(4) orthonormal frames (16 * 4 = 64 unit
    // directions on S^3). Orthogonal Monte Carlo cuts directional variance while guaranteeing
    // sum_{j=0..4} |<e_j, v>| >= ||v||_2 = 1 on every frame, hence delta_hat(S) >= (1/4) diam(S)
    // deterministically for every subset S in R^4.
    let mut rng = SplitMix64(seed);
    let mut dirs = [[0.0f64; 4]; ETG_NUM_DIRECTIONS];
    let mut block = 0usize;
    while block < ETG_NUM_DIRECTIONS {
        let mut frame = [[0.0f64; 4]; 4];
        let mut ok = true;
        for j in 0..4 {
            let (g0, g1) = rng.next_normal_pair();
            let (g2, g3) = rng.next_normal_pair();
            let mut v = [g0, g1, g2, g3];
            // Two-pass Modified Gram-Schmidt for exact FP64 orthonormality.
            for _ in 0..2 {
                for prev in &frame[..j] {
                    let proj = dot4(prev, &v);
                    for a in 0..4 {
                        v[a] -= proj * prev[a];
                    }
                }
            }
            let nrm = dot4(&v, &v).sqrt();
            if !(nrm.is_finite() && nrm > 1e-10) {
                ok = false;
                break;
            }
            let inv = 1.0 / nrm;
            for x in &mut v {
                *x *= inv;
            }
            frame[j] = v;
        }
        if ok {
            for j in 0..4 {
                if block + j < ETG_NUM_DIRECTIONS {
                    dirs[block + j] = frame[j];
                }
            }
            block += 4;
        }
    }
    dirs
}

#[inline]
fn dot4(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// Exact 1D spectral diversity ($\max - \min$) on a 1D slice (returns `0.0` if fewer than 2 finite values).
pub fn spectral_diversity_1d(values: &[f64]) -> f64 {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut count = 0usize;
    for &v in values {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
            count += 1;
        }
    }
    if count <= 1 {
        0.0
    } else {
        (hi - lo).max(0.0)
    }
}

/// Pure `ZeroModel` ETG Spectral-Diversity Island Partitioner.
///
/// 1. Cuts causal-delay (`is_causal_delay`) and weak (`coupling_strength < tau_cut`) edges,
///    extracting connected components.
/// 2. Recursively bipartitions any island whose mean-width diversity $\hat{\delta}(S_C) > \delta_{\max}$
///    along the widest probe direction $u^* = \arg\max_{u_m} \operatorname{spread}(S_C, u_m)$
///    minimizing weighted child diversity plus Cheeger normalized cut.
#[derive(Clone, Debug, PartialEq)]
pub struct EtgIslandPartitioner {
    pub delta_max: f64,
    pub tau_cut: f64,
    pub lambda_cut: f64,
    pub rank_eta: f64,
    pub seed: u64,
    directions: [[f64; 4]; ETG_NUM_DIRECTIONS],
}

impl Default for EtgIslandPartitioner {
    fn default() -> Self {
        Self::new(
            ETG_DEFAULT_DELTA_MAX,
            ETG_DEFAULT_TAU_CUT,
            ETG_DEFAULT_LAMBDA_CUT,
        )
    }
}

impl EtgIslandPartitioner {
    /// Construct a partitioner with explicit $(\delta_{\max}, \tau_{\text{cut}}, \lambda_{\text{cut}})$
    /// and the canonical deterministic SplitMix64 seed.
    pub fn new(delta_max: f64, tau_cut: f64, lambda_cut: f64) -> Self {
        Self::with_seed(delta_max, tau_cut, lambda_cut, ETG_DEFAULT_SEED)
    }

    /// Construct a partitioner with a custom deterministic SplitMix64 seed.
    pub fn with_seed(delta_max: f64, tau_cut: f64, lambda_cut: f64, seed: u64) -> Self {
        Self {
            delta_max: if delta_max.is_finite() && delta_max >= 0.0 {
                delta_max
            } else {
                ETG_DEFAULT_DELTA_MAX
            },
            tau_cut: if tau_cut.is_finite() && tau_cut >= 0.0 {
                tau_cut
            } else {
                ETG_DEFAULT_TAU_CUT
            },
            lambda_cut: if lambda_cut.is_finite() && lambda_cut >= 0.0 {
                lambda_cut
            } else {
                ETG_DEFAULT_LAMBDA_CUT
            },
            rank_eta: ETG_DEFAULT_RANK_ETA,
            seed,
            directions: generate_unit_directions(seed),
        }
    }

    /// Fixed deterministic unit probe directions $\{u_m\}_{m=1}^{64} \subset \mathbb{S}^3$.
    #[inline]
    pub fn directions(&self) -> &[[f64; 4]; ETG_NUM_DIRECTIONS] {
        &self.directions
    }

    /// Mean-width spectral diversity $\hat{\delta}(S)$ over raw 4D descriptors.
    pub fn mean_width(&self, points: &[[f64; 4]]) -> f64 {
        if points.len() <= 1 {
            return 0.0;
        }
        let mut sum_spread = 0.0f64;
        for u in &self.directions {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for p in points {
                let proj = dot4(u, p);
                lo = lo.min(proj);
                hi = hi.max(proj);
            }
            sum_spread += (hi - lo).max(0.0);
        }
        sum_spread / (ETG_NUM_DIRECTIONS as f64)
    }

    /// Mean-width spectral diversity $\hat{\delta}(S_C)$ for an index subset `indices` of precomputed
    /// 4D descriptors `descriptors`.
    pub fn mean_width_subset(&self, descriptors: &[[f64; 4]], indices: &[usize]) -> f64 {
        if indices.len() <= 1 {
            return 0.0;
        }
        let mut sum_spread = 0.0f64;
        for u in &self.directions {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &idx in indices {
                let proj = dot4(u, &descriptors[idx]);
                lo = lo.min(proj);
                hi = hi.max(proj);
            }
            sum_spread += (hi - lo).max(0.0);
        }
        sum_spread / (ETG_NUM_DIRECTIONS as f64)
    }

    /// Mean-width spectral diversity $\hat{\delta}(S_C)$ directly over domain signatures.
    pub fn spectral_diversity(
        &self,
        domains: &[DomainSpectralSignature],
        indices: &[usize],
    ) -> f64 {
        if indices.len() <= 1 {
            return 0.0;
        }
        let pts: Vec<[f64; 4]> = indices
            .iter()
            .filter_map(|&idx| domains.get(idx).map(DomainSpectralSignature::descriptor))
            .collect();
        self.mean_width(&pts)
    }

    /// Partition coupled multi-physics domains into spectrally homogeneous islands.
    pub fn partition(
        &self,
        domains: &[DomainSpectralSignature],
        edges: &[CouplingHyperedge],
    ) -> EtgPartitionPlan {
        let n = domains.len();
        if n == 0 {
            return EtgPartitionPlan {
                islands: Vec::new(),
                cut_edges: Vec::new(),
                max_island_diversity: 0.0,
            };
        }

        let descriptors: Vec<[f64; 4]> = domains
            .iter()
            .map(DomainSpectralSignature::descriptor)
            .collect();

        // Step 1: Cut causal-delay edges and weak coupling edges (strength < tau_cut).
        let mut edge_active = vec![false; edges.len()];
        let mut cut_edges = Vec::new();
        for (ei, e) in edges.iter().enumerate() {
            if e.domain_a >= n || e.domain_b >= n || e.domain_a == e.domain_b {
                continue;
            }
            if e.is_causal_delay
                || !e.coupling_strength.is_finite()
                || e.coupling_strength < self.tau_cut
            {
                cut_edges.push(ei);
            } else {
                edge_active[ei] = true;
            }
        }

        // Extract initial connected components over active edges.
        let all_nodes: Vec<usize> = (0..n).collect();
        let mut work_queue: VecDeque<Vec<usize>> =
            connected_components(&all_nodes, n, edges, &edge_active).into();
        let mut final_groups: Vec<Vec<usize>> = Vec::new();

        // Step 2: Recursively bipartition any island exceeding delta_max.
        while let Some(component) = work_queue.pop_front() {
            let div = self.mean_width_subset(&descriptors, &component);
            if component.len() <= 1 || div <= self.delta_max {
                final_groups.push(component);
                continue;
            }

            let Some((left, right)) =
                self.find_best_bipartition(&component, &descriptors, n, edges, &edge_active)
            else {
                final_groups.push(component);
                continue;
            };

            // Mark every active edge crossing between `left` and `right` as cut.
            let mut side = vec![0u8; n];
            for &u in &left {
                side[u] = 1;
            }
            for &v in &right {
                side[v] = 2;
            }
            for (ei, e) in edges.iter().enumerate() {
                if edge_active[ei]
                    && ((side[e.domain_a] == 1 && side[e.domain_b] == 2)
                        || (side[e.domain_a] == 2 && side[e.domain_b] == 1))
                {
                    edge_active[ei] = false;
                    cut_edges.push(ei);
                }
            }

            // Refine each half into connected components over remaining active edges so
            // newly disconnected pieces become independent parallel islands immediately.
            for sub in connected_components(&left, n, edges, &edge_active) {
                work_queue.push_back(sub);
            }
            for sub in connected_components(&right, n, edges, &edge_active) {
                work_queue.push_back(sub);
            }
        }

        // Canonical deterministic ordering of islands and cut edge indices.
        for g in &mut final_groups {
            g.sort_unstable();
        }
        final_groups.sort_by_key(|g| g.first().copied().unwrap_or(usize::MAX));
        cut_edges.sort_unstable();
        cut_edges.dedup();

        let mut max_island_diversity = 0.0f64;
        let islands: Vec<SpectralIsland> = final_groups
            .into_iter()
            .map(|domain_indices| {
                let spectral_diversity = self.mean_width_subset(&descriptors, &domain_indices);
                max_island_diversity = max_island_diversity.max(spectral_diversity);
                let null_rank = domain_indices.iter().map(|&i| domains[i].null_rank).sum();
                let max_clock_hz = domain_indices
                    .iter()
                    .map(|&i| domains[i].clock_hz)
                    .filter(|c| c.is_finite() && *c > 0.0)
                    .fold(0.0f64, f64::max);
                SpectralIsland {
                    domain_indices,
                    spectral_diversity,
                    null_rank,
                    max_clock_hz,
                }
            })
            .collect();

        EtgPartitionPlan {
            islands,
            cut_edges,
            max_island_diversity,
        }
    }

    /// Allocate per-island deflation ranks using this partitioner's `rank_eta`.
    pub fn allocate_deflation_ranks(
        &self,
        plan: &EtgPartitionPlan,
        domains: &[DomainSpectralSignature],
        total_budget: usize,
    ) -> Vec<usize> {
        allocate_deflation_ranks_with_eta(plan, domains, total_budget, self.rank_eta)
    }

    /// Find the optimal sweep bipartition $(C_1, C_2)$ along $u^* = \arg\max_{u_m} \operatorname{spread}(S_C, u_m)$
    /// minimizing:
    /// $$\frac{|C_1|\,\hat{\delta}(S_{C_1}) + |C_2|\,\hat{\delta}(S_{C_2})}{|C|}
    ///   + \lambda_{\text{cut}}\,\frac{\operatorname{cut}(C_1, C_2)}{\min(\operatorname{vol}(C_1), \operatorname{vol}(C_2))}.$$
    fn find_best_bipartition(
        &self,
        component: &[usize],
        descriptors: &[[f64; 4]],
        n_domains: usize,
        edges: &[CouplingHyperedge],
        edge_active: &[bool],
    ) -> Option<(Vec<usize>, Vec<usize>)> {
        let m = component.len();
        if m <= 1 {
            return None;
        }

        // Select widest direction u* = argmax_{u_m} spread(S_C, u_m).
        let mut best_dir = 0usize;
        let mut best_spread = -1.0f64;
        for (di, u) in self.directions.iter().enumerate() {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &idx in component {
                let p = dot4(u, &descriptors[idx]);
                lo = lo.min(p);
                hi = hi.max(p);
            }
            let spread = hi - lo;
            if spread > best_spread {
                best_spread = spread;
                best_dir = di;
            }
        }
        if !(best_spread.is_finite() && best_spread > 0.0) {
            return None;
        }

        let u_star = &self.directions[best_dir];
        let mut ordered: Vec<(f64, usize)> = component
            .iter()
            .map(|&idx| (dot4(u_star, &descriptors[idx]), idx))
            .collect();
        ordered.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let sorted_nodes: Vec<usize> = ordered.iter().map(|&(_, idx)| idx).collect();

        // Map domain index -> rank in `sorted_nodes` (or usize::MAX if outside component).
        let mut rank_in_comp = vec![usize::MAX; n_domains];
        for (pos, &node) in sorted_nodes.iter().enumerate() {
            rank_in_comp[node] = pos;
        }

        // Collect internal active edges as (pos_lo, pos_hi, weight) and vertex degrees inside C.
        let mut deg_in_comp = vec![0.0f64; m];
        let mut internal_edges: Vec<(usize, usize, f64)> = Vec::new();
        for (ei, e) in edges.iter().enumerate() {
            if !edge_active[ei] {
                continue;
            }
            let pa = rank_in_comp[e.domain_a];
            let pb = rank_in_comp[e.domain_b];
            if pa == usize::MAX || pb == usize::MAX {
                continue;
            }
            let w = e.coupling_strength.max(0.0);
            deg_in_comp[pa] += w;
            deg_in_comp[pb] += w;
            let (lo, hi) = if pa < pb { (pa, pb) } else { (pb, pa) };
            internal_edges.push((lo, hi, w));
        }

        let total_vol: f64 = deg_in_comp.iter().sum();
        let mut prefix_vol = 0.0f64;
        let mut best_k = 1usize;
        let mut best_obj = f64::INFINITY;

        for k in 1..m {
            prefix_vol += deg_in_comp[k - 1];
            let vol_left = prefix_vol;
            let vol_right = (total_vol - prefix_vol).max(0.0);

            let left = &sorted_nodes[..k];
            let right = &sorted_nodes[k..];
            let div_left = self.mean_width_subset(descriptors, left);
            let div_right = self.mean_width_subset(descriptors, right);
            let weighted_div = ((k as f64) * div_left + ((m - k) as f64) * div_right) / (m as f64);

            let cut_weight: f64 = internal_edges
                .iter()
                .filter_map(|&(lo, hi, w)| (lo < k && hi >= k).then_some(w))
                .sum();
            let min_vol = vol_left.min(vol_right);
            let cheeger_term = if cut_weight <= 0.0 {
                0.0
            } else if min_vol > 0.0 {
                cut_weight / min_vol
            } else {
                1.0
            };

            let obj = weighted_div + self.lambda_cut * cheeger_term;
            if obj < best_obj {
                best_obj = obj;
                best_k = k;
            }
        }

        Some((
            sorted_nodes[..best_k].to_vec(),
            sorted_nodes[best_k..].to_vec(),
        ))
    }
}

fn connected_components(
    nodes: &[usize],
    n_domains: usize,
    edges: &[CouplingHyperedge],
    edge_active: &[bool],
) -> Vec<Vec<usize>> {
    if nodes.is_empty() {
        return Vec::new();
    }
    let mut in_set = vec![false; n_domains];
    for &u in nodes {
        in_set[u] = true;
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_domains];
    for (ei, e) in edges.iter().enumerate() {
        if edge_active[ei] && in_set[e.domain_a] && in_set[e.domain_b] {
            adj[e.domain_a].push(e.domain_b);
            adj[e.domain_b].push(e.domain_a);
        }
    }

    let mut sorted_nodes = nodes.to_vec();
    sorted_nodes.sort_unstable();

    let mut visited = vec![false; n_domains];
    let mut comps = Vec::new();
    let mut q = VecDeque::new();
    for &start in &sorted_nodes {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        q.push_back(start);
        let mut comp = Vec::new();
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

/// Allocate per-island deflation ranks proportional to spectral diversity:
/// $$r_k = r_{\text{null},k} + \left\lfloor (R_{\text{tot}} - \sum_j r_{\text{null},j})\,
///   \frac{\hat{\delta}(S_{C_k}) + \eta}{\sum_j (\hat{\delta}(S_{C_j}) + \eta)} \right\rfloor$$
/// using the canonical smoothing floor $\eta = 0.1$ (`ETG_DEFAULT_RANK_ETA`).
pub fn allocate_deflation_ranks(
    plan: &EtgPartitionPlan,
    domains: &[DomainSpectralSignature],
    total_budget: usize,
) -> Vec<usize> {
    allocate_deflation_ranks_with_eta(plan, domains, total_budget, ETG_DEFAULT_RANK_ETA)
}

/// Same as [`allocate_deflation_ranks`] with an explicit smoothing floor `eta > 0`.
pub fn allocate_deflation_ranks_with_eta(
    plan: &EtgPartitionPlan,
    domains: &[DomainSpectralSignature],
    total_budget: usize,
    eta: f64,
) -> Vec<usize> {
    if plan.islands.is_empty() {
        return Vec::new();
    }
    let eta = if eta.is_finite() && eta > 1e-12 {
        eta
    } else {
        ETG_DEFAULT_RANK_ETA
    };

    let null_ranks: Vec<usize> = plan
        .islands
        .iter()
        .map(|isl| {
            isl.domain_indices
                .iter()
                .filter_map(|&idx| domains.get(idx))
                .map(|d| d.null_rank)
                .sum()
        })
        .collect();
    let total_null: usize = null_ranks.iter().sum();
    let extra_budget = total_budget.saturating_sub(total_null);

    let weights: Vec<f64> = plan
        .islands
        .iter()
        .map(|isl| isl.spectral_diversity.max(0.0) + eta)
        .collect();
    let weight_sum: f64 = weights.iter().sum();

    let mut remaining = extra_budget;
    let mut out = Vec::with_capacity(plan.islands.len());
    for (r_null, w) in null_ranks.into_iter().zip(weights) {
        let extra = if extra_budget == 0 || !(weight_sum > 0.0 && weight_sum.is_finite()) {
            0
        } else {
            let raw = ((extra_budget as f64) * (w / weight_sum)).floor().max(0.0) as usize;
            raw.min(remaining)
        };
        remaining = remaining.saturating_sub(extra);
        out.push(r_null + extra);
    }
    out
}

/// Post-hoc Ritz spectral growth decision for Open Problem #903's principled approximation:
/// returns `true` when the zero-matvec [`LanczosRitzCertificate`] indicates the deflated
/// preconditioned operator still exceeds `cond_target` (or exhibits degenerate/non-finite
/// spectral bounds), signaling the solver to append the minimal Ritz vector via $O(r^2)$
/// rank-1 Cholesky injection (`ritz::append_ritz_vector`).
pub fn should_grow_rank_from_ritz(cert: &LanczosRitzCertificate, cond_target: f64) -> bool {
    if cert.iters == 0 {
        return false;
    }
    if !cert.cond_est.is_finite()
        || !cert.lambda_min_est.is_finite()
        || !cert.lambda_max_est.is_finite()
        || cert.lambda_min_est <= 0.0
        || cert.lambda_max_est <= 0.0
    {
        return true;
    }
    let target = if cond_target.is_finite() && cond_target >= 1.0 {
        cond_target
    } else {
        1.0
    };
    cert.cond_est > target
}

#[cfg(test)]
mod tests {
    use super::*;

    fn euclid_diameter(points: &[[f64; 4]]) -> f64 {
        let mut diam = 0.0f64;
        for (i, pi) in points.iter().enumerate() {
            for pj in &points[i + 1..] {
                let d2 = (0..4)
                    .map(|k| {
                        let diff = pi[k] - pj[k];
                        diff * diff
                    })
                    .sum::<f64>();
                diam = diam.max(d2.sqrt());
            }
        }
        diam
    }

    #[test]
    fn spectral_diversity_exact_monotonicity_and_1d_slice() {
        let part = EtgIslandPartitioner::default();
        let mut rng = SplitMix64(0x1234_5678_9abc_def0);
        let mut all_pts = Vec::new();
        for _ in 0..16 {
            let (a, b) = rng.next_normal_pair();
            let (c, d) = rng.next_normal_pair();
            all_pts.push([a * 2.0, b * 3.0, c * 1.5, d * 2.5]);
        }

        // Exact monotonicity across nested chains: C_0 <= C_1 <= ... <= C_16.
        let mut prev = 0.0f64;
        for k in 1..=all_pts.len() {
            let cur = part.mean_width(&all_pts[..k]);
            assert!(
                cur + 1e-14 >= prev,
                "mean-width monotonicity violated at k={k}: {cur} < {prev}"
            );
            prev = cur;
        }

        // Exact monotonicity across arbitrary random subsets C_1 \subset C_2.
        let sub_a = [0, 3, 7];
        let sub_b = [0, 1, 3, 5, 7, 11];
        let d_a = part.mean_width_subset(&all_pts, &sub_a);
        let d_b = part.mean_width_subset(&all_pts, &sub_b);
        assert!(
            d_a <= d_b + 1e-14,
            "subset monotonicity failed: {d_a} > {d_b}"
        );

        // Exact 1D slice diversity = max - min.
        assert_eq!(spectral_diversity_1d(&[]), 0.0);
        assert_eq!(spectral_diversity_1d(&[4.2]), 0.0);
        assert!((spectral_diversity_1d(&[1.5, -2.0, 6.5, 3.0]) - 8.5).abs() < 1e-14);
    }

    #[test]
    fn spectral_diversity_satisfies_urysohn_diameter_bounds() {
        let part = EtgIslandPartitioner::default();
        // Verify all 64 probe directions are exact unit vectors on S^3.
        for u in part.directions() {
            let nrm = dot4(u, u).sqrt();
            assert!((nrm - 1.0).abs() < 1e-14, "non-unit probe direction: {nrm}");
        }

        // Verify lower and upper bounds: (c0 / sqrt(d)) * diam <= delta_hat <= diam
        // for d = 4, c0 = 0.5 (c0 / sqrt(4) = 0.25) across arbitrary point clouds and 2-point segments.
        let d = 4.0f64;
        let c0 = 0.5f64;
        let lower_factor = c0 / d.sqrt();

        let mut rng = SplitMix64(0xfeed_face_cafe_beef);
        // Test 200 arbitrary segment directions on S^3 (worst-case thin sets for lower bound).
        for _ in 0..200 {
            let dir = rng.next_unit_s3();
            let scale = 1.0 + 9.0 * rng.next_uniform_open01();
            let p0 = [0.0; 4];
            let p1 = [
                dir[0] * scale,
                dir[1] * scale,
                dir[2] * scale,
                dir[3] * scale,
            ];
            let pts = [p0, p1];
            let diam = euclid_diameter(&pts);
            let delta = part.mean_width(&pts);
            assert!(
                delta <= diam + 1e-12,
                "upper bound violated: delta={delta} > diam={diam}"
            );
            assert!(
                delta >= lower_factor * diam,
                "lower Urysohn bound violated: delta={delta} < {} * diam={diam}",
                lower_factor
            );
        }

        // Test 30 random multi-point clouds in R^4.
        for _ in 0..30 {
            let pts: Vec<[f64; 4]> = (0..12)
                .map(|_| {
                    let (a, b) = rng.next_normal_pair();
                    let (c, d) = rng.next_normal_pair();
                    [a * 3.0, b * 1.5, c * 4.0, d * 2.0]
                })
                .collect();
            let diam = euclid_diameter(&pts);
            let delta = part.mean_width(&pts);
            assert!(delta <= diam + 1e-12);
            assert!(delta >= lower_factor * diam);
        }
    }

    #[test]
    fn partitions_mhz_chip_48khz_cavity_and_240hz_mechanics_cleanly() {
        let domains = vec![
            // 0, 1: Stiff MHz electro-thermal chip cluster
            DomainSpectralSignature {
                id: "chip_em".to_owned(),
                omega_min: 1.0e6,
                omega_max: 1.0e9,
                z0: 50.0,
                clock_hz: 960_000.0,
                null_rank: 1,
            },
            DomainSpectralSignature {
                id: "chip_thermal".to_owned(),
                omega_min: 5.0e5,
                omega_max: 5.0e8,
                z0: 35.0,
                clock_hz: 960_000.0,
                null_rank: 1,
            },
            // 2: 48 kHz acoustic room cavity
            DomainSpectralSignature {
                id: "acoustic_cavity".to_owned(),
                omega_min: 200.0,
                omega_max: 1.5e5,
                z0: 413.0,
                clock_hz: 48_000.0,
                null_rank: 1,
            },
            // 3, 4: 240 Hz cloth + rigid mechanics cluster
            DomainSpectralSignature {
                id: "cloth_shell".to_owned(),
                omega_min: 1.0,
                omega_max: 150.0,
                z0: 3.0,
                clock_hz: 240.0,
                null_rank: 6,
            },
            DomainSpectralSignature {
                id: "rigid_body".to_owned(),
                omega_min: 0.5,
                omega_max: 100.0,
                z0: 5.0,
                clock_hz: 240.0,
                null_rank: 6,
            },
        ];

        // Fully coupled non-delay graph + one causal delay edge to verify both Step 1 & Step 2 cuts.
        let edges = vec![
            // Strong intra-chip coupling (edge 0)
            CouplingHyperedge {
                domain_a: 0,
                domain_b: 1,
                coupling_strength: 10.0,
                is_causal_delay: false,
            },
            // Moderate non-delay chip <-> acoustic vibro-thermal coupling (edge 1)
            CouplingHyperedge {
                domain_a: 1,
                domain_b: 2,
                coupling_strength: 0.5,
                is_causal_delay: false,
            },
            // Moderate non-delay acoustic <-> cloth coupling (edge 2)
            CouplingHyperedge {
                domain_a: 2,
                domain_b: 3,
                coupling_strength: 0.5,
                is_causal_delay: false,
            },
            // Strong intra-mechanics cloth <-> rigid contact coupling (edge 3)
            CouplingHyperedge {
                domain_a: 3,
                domain_b: 4,
                coupling_strength: 10.0,
                is_causal_delay: false,
            },
            // Causal WaveLine delay coupling chip <-> rigid (edge 4)
            CouplingHyperedge {
                domain_a: 0,
                domain_b: 4,
                coupling_strength: 5.0,
                is_causal_delay: true,
            },
        ];

        let partitioner = EtgIslandPartitioner::default();
        let plan = partitioner.partition(&domains, &edges);

        assert_eq!(
            plan.islands.len(),
            3,
            "expected 3 clean physical islands, got {:?}",
            plan.islands
        );
        assert_eq!(plan.islands[0].domain_indices, vec![0, 1]);
        assert_eq!(plan.islands[1].domain_indices, vec![2]);
        assert_eq!(plan.islands[2].domain_indices, vec![3, 4]);
        assert!(
            plan.max_island_diversity <= partitioner.delta_max,
            "max island diversity {} exceeded delta_max {}",
            plan.max_island_diversity,
            partitioner.delta_max
        );
        // Cross-island edges 1, 2 (spectral split) and 4 (causal delay) must all be cut;
        // strong intra-island edges 0 and 3 must stay intact.
        assert_eq!(plan.cut_edges, vec![1, 2, 4]);

        // Verify deterministic rank allocation respects null_rank floors and total_budget.
        let budget = 40;
        let ranks_a = allocate_deflation_ranks(&plan, &domains, budget);
        let ranks_b = partitioner.allocate_deflation_ranks(&plan, &domains, budget);
        assert_eq!(ranks_a, ranks_b);
        assert_eq!(ranks_a.len(), 3);
        assert!(ranks_a[0] >= 2);
        assert!(ranks_a[1] >= 1);
        assert!(ranks_a[2] >= 12);
        let sum_ranks: usize = ranks_a.iter().sum();
        assert!(sum_ranks <= budget);
        // Chip and mechanics islands have positive internal spectral diversity > singleton cavity (0.0),
        // so their extra rank above null_rank must strictly exceed the singleton cavity's extra rank.
        let extra_chip = ranks_a[0] - 2;
        let extra_cavity = ranks_a[1] - 1;
        let extra_mech = ranks_a[2] - 12;
        assert!(extra_chip > extra_cavity);
        assert!(extra_mech > extra_cavity);

        // Tight budget below sum(null_rank) preserves mandatory null_rank per island.
        let tight_ranks = allocate_deflation_ranks(&plan, &domains, 5);
        assert_eq!(tight_ranks, vec![2, 1, 12]);
    }

    #[test]
    fn ritz_growth_decision_handles_certified_ill_conditioned_and_converged_cases() {
        // Zero iterations -> no Lanczos data -> false.
        assert!(!should_grow_rank_from_ritz(
            &LanczosRitzCertificate::default(),
            10.0
        ));

        // Well-conditioned solve below target -> false.
        let well_cond = LanczosRitzCertificate {
            lambda_min_est: 0.25,
            lambda_max_est: 2.0,
            cond_est: 8.0,
            min_eig_residual_bound: 1e-4,
            iters: 12,
        };
        assert!(!should_grow_rank_from_ritz(&well_cond, 10.0));

        // Ill-conditioned solve exceeding target -> true (inject minimal Ritz vector).
        let ill_cond = LanczosRitzCertificate {
            lambda_min_est: 1e-3,
            lambda_max_est: 2.0,
            cond_est: 2000.0,
            min_eig_residual_bound: 1e-5,
            iters: 25,
        };
        assert!(should_grow_rank_from_ritz(&ill_cond, 100.0));

        // Degenerate / non-finite spectral certificate -> true.
        let degen = LanczosRitzCertificate {
            lambda_min_est: 0.0,
            lambda_max_est: 1.0,
            cond_est: f64::INFINITY,
            min_eig_residual_bound: 0.0,
            iters: 5,
        };
        assert!(should_grow_rank_from_ritz(&degen, 1e6));
    }

    #[test]
    fn cuts_weak_edges_and_handles_empty_or_singleton_domains() {
        let part = EtgIslandPartitioner::default();
        let empty_plan = part.partition(&[], &[]);
        assert!(empty_plan.islands.is_empty());
        assert!(empty_plan.cut_edges.is_empty());
        assert_eq!(empty_plan.max_island_diversity, 0.0);
        assert!(allocate_deflation_ranks(&empty_plan, &[], 16).is_empty());

        // Two spectrally identical domains linked ONLY by a weak edge (< tau_cut) must separate.
        let domains = vec![
            DomainSpectralSignature {
                id: "rigid_a".to_owned(),
                omega_min: 1.0,
                omega_max: 100.0,
                z0: 10.0,
                clock_hz: 240.0,
                null_rank: 6,
            },
            DomainSpectralSignature {
                id: "rigid_b".to_owned(),
                omega_min: 1.0,
                omega_max: 100.0,
                z0: 10.0,
                clock_hz: 240.0,
                null_rank: 6,
            },
        ];
        let edges = vec![CouplingHyperedge {
            domain_a: 0,
            domain_b: 1,
            coupling_strength: 1e-6, // < tau_cut (1e-3)
            is_causal_delay: false,
        }];
        let plan = part.partition(&domains, &edges);
        assert_eq!(plan.islands.len(), 2);
        assert_eq!(plan.islands[0].domain_indices, vec![0]);
        assert_eq!(plan.islands[1].domain_indices, vec![1]);
        assert_eq!(plan.cut_edges, vec![0]);
        assert_eq!(plan.max_island_diversity, 0.0);
    }
}
