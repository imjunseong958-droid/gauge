//! 3-Pass Structure-Exploiting Graph Compiler & Port-Hamiltonian Runtime ([`AtomicNetwork`]).
//!
//! - **Pass 1 (Causal Delay-Cut Island Partitioning)**: Splits the Kirchhoff network along
//!   `WaveLine` (`>= 1`-sample transport delay) and `OrthogonalScatter` boundaries into
//!   algebraically independent islands.
//! - **Pass 2 (Static Linear MNA Core LU & Schur Impedance Caching)**: Executed per island in
//!   [`crate::acoustics::solver`], skipping matrix assembly, LU, and Schur columns whenever linear
//!   parameters are unchanged.
//! - **Pass 3 (Exact Analytic Schur Elimination of Type-L Leaves & Type-M Modal Nodes)**:
//!   Eliminates 1-DOF linear leaf nodes (`e_v = b_v / d_v`) and pure grounded modal-port nodes
//!   (`F_j = b_v`, exact `Y_port` Schur projection) before dense LU.

use crate::acoustics::atoms::{Junction, Port, PortLaw, PortLawKind, Storage, WaveLine};
use crate::acoustics::modal::ModalField;
use crate::acoustics::solver::{solve_island, IslandSolveContext};

/// Telemetry reported by the 3-pass graph compiler after compilation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompilerStats {
    pub num_islands: usize,
    pub total_free_nodes: usize,
    pub eliminated_leaf_nodes: usize,
    pub eliminated_modal_nodes: usize,
    pub max_core_dim: usize,
    pub sum_core_dim: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NodeClass {
    Core(usize),
    LinearLeaf,
    PureModal(usize, usize),
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Island {
    pub nodes: Vec<usize>,
    pub node_class: Vec<NodeClass>,
    pub core_nodes: Vec<usize>,
    pub storages: Vec<usize>,
    pub waveline_ends: Vec<(usize, bool)>,
    pub linear_laws: Vec<usize>,
    pub nl_laws: Vec<usize>,
    pub transformers: Vec<usize>,
    pub gyrators: Vec<usize>,
    pub modals: Vec<usize>,
    pub modal_f_offsets: Vec<usize>,
    pub total_modal_ports: usize,
    pub modal_elim_ports: Vec<Vec<(usize, usize)>>,
    pub core_modal_ports: Vec<(usize, usize)>,
    pub core_dim: usize,

    pub param_snapshot: Vec<f64>,
    pub cache_valid: bool,
    pub core_lu: Vec<f64>,
    pub core_piv: Vec<usize>,
    pub core_lu_ok: bool,
    pub leaf_inv_diag: Vec<f64>,
    pub cached_nl_e: Vec<f64>,
    pub cached_nl_f: Vec<f64>,
    pub cached_z_full: Vec<f64>,
    pub nl_cache_valid: bool,

    pub b_hist: Vec<f64>,
    pub core_rhs: Vec<f64>,
    pub core_sol: Vec<f64>,
    pub e0: Vec<f64>,
    pub f0: Vec<f64>,
    pub e_out: Vec<f64>,
    pub f_out: Vec<f64>,
    pub col_b: Vec<f64>,
    pub act_e_cols: Vec<f64>,
    pub act_f_cols: Vec<f64>,
    pub z_act: Vec<f64>,
    pub jac: Vec<f64>,
}

/// Complete 5-Atom physical sound network with 3-pass compiled island execution.
#[derive(Clone, Debug)]
pub struct AtomicNetwork {
    pub num_nodes: usize,
    pub storages: Vec<Storage>,
    pub wavelines: Vec<WaveLine>,
    pub modals: Vec<ModalField>,
    pub port_laws: Vec<PortLaw>,
    pub junctions: Vec<Junction>,
    pub oversample: usize,
    pub last_efforts: Vec<f64>,
    pub last_modal_out: Vec<f64>,
    pub last_modal_stereo: Vec<(f64, f64)>,
    pub max_nl_residual: f64,

    compiled: bool,
    islands: Vec<Island>,
    portless_modals: Vec<usize>,
    global_to_local: Vec<(usize, usize)>,
    scattered_endpoints: Vec<(bool, bool)>,
    wl_e_left: Vec<f64>,
    wl_e_right: Vec<f64>,
    stats: CompilerStats,
}

impl AtomicNetwork {
    pub fn new(num_nodes: usize, oversample: usize) -> Self {
        let n = num_nodes.max(1);
        Self {
            num_nodes: n,
            storages: Vec::new(),
            wavelines: Vec::new(),
            modals: Vec::new(),
            port_laws: Vec::new(),
            junctions: Vec::new(),
            oversample: oversample.max(1),
            last_efforts: vec![0.0; n],
            last_modal_out: Vec::new(),
            last_modal_stereo: Vec::new(),
            max_nl_residual: 0.0,
            compiled: false,
            islands: Vec::new(),
            portless_modals: Vec::new(),
            global_to_local: Vec::new(),
            scattered_endpoints: Vec::new(),
            wl_e_left: Vec::new(),
            wl_e_right: Vec::new(),
            stats: CompilerStats::default(),
        }
    }

    pub fn add_storage(&mut self, s: Storage) -> usize {
        self.compiled = false;
        let id = self.storages.len();
        self.storages.push(s);
        id
    }

    pub fn add_waveline(&mut self, w: WaveLine) -> usize {
        self.compiled = false;
        let id = self.wavelines.len();
        self.wavelines.push(w);
        id
    }

    pub fn add_modal(&mut self, mut m: ModalField) -> usize {
        self.compiled = false;
        m.sync_qav_from_q();
        let id = self.modals.len();
        self.modals.push(m);
        self.last_modal_out.push(0.0);
        self.last_modal_stereo.push((0.0, 0.0));
        id
    }

    pub fn add_port_law(&mut self, p: PortLaw) -> usize {
        self.compiled = false;
        let id = self.port_laws.len();
        self.port_laws.push(p);
        id
    }

    pub fn add_junction(&mut self, j: Junction) -> usize {
        self.compiled = false;
        let id = self.junctions.len();
        self.junctions.push(j);
        id
    }

    pub fn compile(&mut self) -> &CompilerStats {
        if !self.compiled {
            self.rebuild_plan();
        }
        &self.stats
    }

    pub fn compiler_stats(&self) -> &CompilerStats {
        &self.stats
    }

    /// Total discrete Hamiltonian energy across all `Storage`, `ModalField`, and unilateral
    /// contact potentials.
    pub fn total_energy(&self) -> f64 {
        let mut h = 0.0;
        for s in &self.storages {
            h += s.energy();
        }
        for m in &self.modals {
            h += m.energy();
        }
        for p in &self.port_laws {
            h += p.potential_energy();
        }
        h
    }

    fn rebuild_plan(&mut self) {
        let n_nodes = self.num_nodes;
        let n_free = n_nodes.saturating_sub(1);

        self.scattered_endpoints = vec![(false, false); self.wavelines.len()];
        for j in &self.junctions {
            if let Junction::OrthogonalScatter { endpoints } = j {
                for &(wi, is_right) in endpoints {
                    if wi < self.scattered_endpoints.len() {
                        if is_right {
                            self.scattered_endpoints[wi].1 = true;
                        } else {
                            self.scattered_endpoints[wi].0 = true;
                        }
                    }
                }
            }
        }
        self.wl_e_left.resize(self.wavelines.len(), 0.0);
        self.wl_e_right.resize(self.wavelines.len(), 0.0);

        // Pass 1: Union-Find across instantaneous algebraic edges (WaveLines are delay-cut).
        let mut parent: Vec<usize> = (0..n_nodes).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        let mut union_nodes = |a: usize, b: usize| {
            if a > 0 && b > 0 && a < n_nodes && b < n_nodes {
                let ra = find(&mut parent, a);
                let rb = find(&mut parent, b);
                if ra != rb {
                    parent[rb] = ra;
                }
            }
        };
        let mut union_port = |p: Port| union_nodes(p.pos, p.neg);

        for s in &self.storages {
            union_port(s.port);
        }
        for (wi, w) in self.wavelines.iter().enumerate() {
            if !self.scattered_endpoints[wi].0 {
                union_port(w.port_left);
            }
            if !self.scattered_endpoints[wi].1 {
                union_port(w.port_right);
            }
        }
        for p in &self.port_laws {
            union_port(p.port);
        }
        for j in &self.junctions {
            match *j {
                Junction::Transformer { a, b, .. } | Junction::Gyrator { a, b, .. } => {
                    let terms = [a.pos, a.neg, b.pos, b.neg];
                    if let Some(f) = terms.into_iter().find(|&x| x > 0) {
                        for t in terms {
                            union_nodes(f, t);
                        }
                    }
                }
                Junction::OrthogonalScatter { .. } => {}
            }
        }
        self.portless_modals.clear();
        for (mi, m) in self.modals.iter().enumerate() {
            if m.ports.is_empty() {
                self.portless_modals.push(mi);
                continue;
            }
            let mut first = None;
            for (p, _) in &m.ports {
                for t in [p.pos, p.neg] {
                    if t > 0 {
                        if let Some(f) = first {
                            union_nodes(f, t);
                        } else {
                            first = Some(t);
                        }
                    }
                }
            }
        }

        let mut root_to_island = vec![usize::MAX; n_nodes];
        let mut island_nodes: Vec<Vec<usize>> = Vec::new();
        self.global_to_local = vec![(usize::MAX, 0); n_nodes];
        for (gn, slot) in self
            .global_to_local
            .iter_mut()
            .enumerate()
            .take(n_nodes)
            .skip(1)
        {
            let r = find(&mut parent, gn);
            let iid = if root_to_island[r] == usize::MAX {
                let id = island_nodes.len();
                root_to_island[r] = id;
                island_nodes.push(Vec::new());
                id
            } else {
                root_to_island[r]
            };
            let ln = island_nodes[iid].len();
            island_nodes[iid].push(gn);
            *slot = (iid, ln);
        }

        let n_islands = island_nodes.len();
        let mut isl_storages = vec![Vec::new(); n_islands];
        let mut isl_wl_ends = vec![Vec::new(); n_islands];
        let mut isl_lin_laws = vec![Vec::new(); n_islands];
        let mut isl_nl_laws = vec![Vec::new(); n_islands];
        let mut isl_tr = vec![Vec::new(); n_islands];
        let mut isl_gyr = vec![Vec::new(); n_islands];
        let mut isl_modals = vec![Vec::new(); n_islands];

        let owner_of_port = |p: Port, g2l: &[(usize, usize)]| -> Option<usize> {
            let gn = if p.pos > 0 { p.pos } else { p.neg };
            if gn > 0 && gn < g2l.len() && g2l[gn].0 != usize::MAX {
                Some(g2l[gn].0)
            } else {
                None
            }
        };

        for (si, s) in self.storages.iter().enumerate() {
            if let Some(iid) = owner_of_port(s.port, &self.global_to_local) {
                isl_storages[iid].push(si);
            }
        }
        for (wi, w) in self.wavelines.iter().enumerate() {
            if !self.scattered_endpoints[wi].0
                && let Some(iid) = owner_of_port(w.port_left, &self.global_to_local)
            {
                isl_wl_ends[iid].push((wi, false));
            }
            if !self.scattered_endpoints[wi].1
                && let Some(iid) = owner_of_port(w.port_right, &self.global_to_local)
            {
                isl_wl_ends[iid].push((wi, true));
            }
        }
        for (pi, p) in self.port_laws.iter().enumerate() {
            if let Some(iid) = owner_of_port(p.port, &self.global_to_local) {
                if p.is_nonlinear() {
                    isl_nl_laws[iid].push(pi);
                } else {
                    isl_lin_laws[iid].push(pi);
                }
            }
        }
        for (ji, j) in self.junctions.iter().enumerate() {
            match *j {
                Junction::Transformer { a, b, .. } => {
                    let iid = owner_of_port(a, &self.global_to_local)
                        .or_else(|| owner_of_port(b, &self.global_to_local));
                    if let Some(iid) = iid {
                        isl_tr[iid].push(ji);
                    }
                }
                Junction::Gyrator { a, b, .. } => {
                    let iid = owner_of_port(a, &self.global_to_local)
                        .or_else(|| owner_of_port(b, &self.global_to_local));
                    if let Some(iid) = iid {
                        isl_gyr[iid].push(ji);
                    }
                }
                Junction::OrthogonalScatter { .. } => {}
            }
        }
        for (mi, m) in self.modals.iter().enumerate() {
            if m.ports.is_empty() {
                continue;
            }
            if let Some(iid) = m
                .ports
                .iter()
                .find_map(|(p, _)| owner_of_port(*p, &self.global_to_local))
            {
                isl_modals[iid].push(mi);
            }
        }

        // Pass 3: Classify nodes per island into LinearLeaf (Type L), PureModal (Type M), or Core.
        self.islands.clear();
        let mut stats = CompilerStats {
            num_islands: n_islands,
            total_free_nodes: n_free,
            ..CompilerStats::default()
        };

        for iid in 0..n_islands {
            let nodes = std::mem::take(&mut island_nodes[iid]);
            let nn = nodes.len();
            let mut has_multi_linear = vec![false; nn];
            let mut has_grounded_linear = vec![false; nn];
            let mut any_diff_modal = vec![false; nn];
            let mut grounded_modal_ports: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nn];

            let mark_linear_port =
                |p: Port, g2l: &[(usize, usize)], multi: &mut [bool], gnd: &mut [bool]| {
                    if p.pos > 0 && p.neg > 0 {
                        multi[g2l[p.pos].1] = true;
                        multi[g2l[p.neg].1] = true;
                    } else if p.pos > 0 {
                        gnd[g2l[p.pos].1] = true;
                    } else if p.neg > 0 {
                        gnd[g2l[p.neg].1] = true;
                    }
                };

            for &si in &isl_storages[iid] {
                mark_linear_port(
                    self.storages[si].port,
                    &self.global_to_local,
                    &mut has_multi_linear,
                    &mut has_grounded_linear,
                );
            }
            for &(wi, is_r) in &isl_wl_ends[iid] {
                let p = if is_r {
                    self.wavelines[wi].port_right
                } else {
                    self.wavelines[wi].port_left
                };
                mark_linear_port(
                    p,
                    &self.global_to_local,
                    &mut has_multi_linear,
                    &mut has_grounded_linear,
                );
            }
            for &pi in &isl_lin_laws[iid] {
                if matches!(
                    self.port_laws[pi].kind,
                    PortLawKind::LinearConductance { .. }
                ) {
                    mark_linear_port(
                        self.port_laws[pi].port,
                        &self.global_to_local,
                        &mut has_multi_linear,
                        &mut has_grounded_linear,
                    );
                }
            }
            for &ji in isl_tr[iid].iter().chain(isl_gyr[iid].iter()) {
                let (a, b) = match self.junctions[ji] {
                    Junction::Transformer { a, b, .. } | Junction::Gyrator { a, b, .. } => (a, b),
                    Junction::OrthogonalScatter { .. } => continue,
                };
                for gn in [a.pos, a.neg, b.pos, b.neg] {
                    if gn > 0 {
                        has_multi_linear[self.global_to_local[gn].1] = true;
                    }
                }
            }
            for (lmi, &mi) in isl_modals[iid].iter().enumerate() {
                for (pj, (p, _)) in self.modals[mi].ports.iter().enumerate() {
                    if p.pos > 0 && p.neg == 0 {
                        grounded_modal_ports[self.global_to_local[p.pos].1].push((lmi, pj));
                    } else {
                        if p.pos > 0 {
                            any_diff_modal[self.global_to_local[p.pos].1] = true;
                        }
                        if p.neg > 0 {
                            any_diff_modal[self.global_to_local[p.neg].1] = true;
                        }
                    }
                }
            }

            let mut node_class = Vec::with_capacity(nn);
            let mut core_nodes = Vec::new();
            let mut modal_elim_ports: Vec<Vec<(usize, usize)>> =
                vec![Vec::new(); isl_modals[iid].len()];

            for ln in 0..nn {
                if !has_multi_linear[ln]
                    && !any_diff_modal[ln]
                    && grounded_modal_ports[ln].is_empty()
                {
                    node_class.push(NodeClass::LinearLeaf);
                    stats.eliminated_leaf_nodes += 1;
                } else if !has_multi_linear[ln]
                    && !any_diff_modal[ln]
                    && !has_grounded_linear[ln]
                    && grounded_modal_ports[ln].len() == 1
                {
                    let (lmi, pj) = grounded_modal_ports[ln][0];
                    node_class.push(NodeClass::PureModal(lmi, pj));
                    modal_elim_ports[lmi].push((pj, ln));
                    stats.eliminated_modal_nodes += 1;
                } else {
                    let cn = core_nodes.len();
                    core_nodes.push(ln);
                    node_class.push(NodeClass::Core(cn));
                }
            }

            let mut modal_f_offsets = Vec::with_capacity(isl_modals[iid].len());
            let mut total_modal_ports = 0usize;
            let mut core_modal_ports = Vec::new();
            for (lmi, &mi) in isl_modals[iid].iter().enumerate() {
                modal_f_offsets.push(total_modal_ports);
                let mp = self.modals[mi].ports.len();
                total_modal_ports += mp;
                for pj in 0..mp {
                    if !modal_elim_ports[lmi].iter().any(|&(epj, _)| epj == pj) {
                        core_modal_ports.push((lmi, pj));
                    }
                }
            }

            let core_dim = core_nodes.len() + isl_tr[iid].len() + core_modal_ports.len();
            stats.max_core_dim = stats.max_core_dim.max(core_dim);
            stats.sum_core_dim += core_dim;

            let m_nl = isl_nl_laws[iid].len();
            self.islands.push(Island {
                nodes,
                node_class,
                core_nodes,
                storages: std::mem::take(&mut isl_storages[iid]),
                waveline_ends: std::mem::take(&mut isl_wl_ends[iid]),
                linear_laws: std::mem::take(&mut isl_lin_laws[iid]),
                nl_laws: std::mem::take(&mut isl_nl_laws[iid]),
                transformers: std::mem::take(&mut isl_tr[iid]),
                gyrators: std::mem::take(&mut isl_gyr[iid]),
                modals: std::mem::take(&mut isl_modals[iid]),
                modal_f_offsets,
                total_modal_ports,
                modal_elim_ports,
                core_modal_ports,
                core_dim,
                param_snapshot: Vec::new(),
                cache_valid: false,
                core_lu: vec![0.0; core_dim * core_dim],
                core_piv: vec![0; core_dim],
                core_lu_ok: true,
                leaf_inv_diag: vec![0.0; nn],
                cached_nl_e: vec![0.0; m_nl * nn],
                cached_nl_f: vec![0.0; m_nl * total_modal_ports],
                cached_z_full: vec![0.0; m_nl * m_nl],
                nl_cache_valid: false,
                b_hist: vec![0.0; nn],
                core_rhs: vec![0.0; core_dim],
                core_sol: vec![0.0; core_dim],
                e0: vec![0.0; nn],
                f0: vec![0.0; total_modal_ports],
                e_out: vec![0.0; nn],
                f_out: vec![0.0; total_modal_ports],
                col_b: vec![0.0; nn],
                act_e_cols: vec![0.0; m_nl * nn],
                act_f_cols: vec![0.0; m_nl * total_modal_ports],
                z_act: vec![0.0; m_nl * m_nl],
                jac: vec![0.0; m_nl * m_nl],
            });
        }

        self.stats = stats;
        self.compiled = true;
    }

    /// Step the entire 5-atom network forward by one base audio sample (`1 / sr`).
    pub fn step(&mut self, sr: f64) {
        if !self.compiled {
            self.rebuild_plan();
        }
        let os = self.oversample;
        let dt = 1.0 / (sr * os as f64);
        for _ in 0..os {
            self.step_sub(dt);
        }
    }

    /// Execute one single sub-step of size `dt` seconds (used directly by anti-aliased
    /// half-band decimators and multirate r-RESPA Dirac couplers).
    pub fn step_sub(&mut self, dt: f64) {
        if !self.compiled {
            self.rebuild_plan();
        }
        for w in &mut self.wavelines {
            w.prepare();
        }
        for m in &mut self.modals {
            m.prepare(dt);
        }
        for p in &mut self.port_laws {
            p.prepare_noise();
        }

        for &mi in &self.portless_modals {
            let (mono, st) = self.modals[mi].commit(&[], dt);
            self.last_modal_out[mi] = mono;
            self.last_modal_stereo[mi] = st;
        }

        self.last_efforts[0] = 0.0;

        let mut ctx = IslandSolveContext {
            storages: &self.storages,
            wavelines: &self.wavelines,
            modals: &mut self.modals,
            port_laws: &self.port_laws,
            junctions: &self.junctions,
            global_to_local: &self.global_to_local,
            last_efforts: &mut self.last_efforts,
            last_modal_out: &mut self.last_modal_out,
            last_modal_stereo: &mut self.last_modal_stereo,
            max_nl_residual: &mut self.max_nl_residual,
        };
        for isl in &mut self.islands {
            solve_island(isl, &mut ctx, dt);
        }

        for s in &mut self.storages {
            let e_bar = self.last_efforts[s.port.pos] - self.last_efforts[s.port.neg];
            s.commit(e_bar, dt);
        }
        for p in &mut self.port_laws {
            let e_bar = self.last_efforts[p.port.pos] - self.last_efforts[p.port.neg];
            p.commit(e_bar, dt);
        }

        for (wi, w) in self.wavelines.iter().enumerate() {
            self.wl_e_left[wi] =
                self.last_efforts[w.port_left.pos] - self.last_efforts[w.port_left.neg];
            self.wl_e_right[wi] =
                self.last_efforts[w.port_right.pos] - self.last_efforts[w.port_right.neg];
        }
        for j in &self.junctions {
            if let Junction::OrthogonalScatter { endpoints } = j {
                let m = endpoints.len();
                if m == 0 {
                    continue;
                }
                let mut sum_b = 0.0;
                for &(wi, is_right) in endpoints {
                    let b = if is_right {
                        self.wavelines[wi].b_right_out
                    } else {
                        self.wavelines[wi].b_left_out
                    };
                    sum_b += b;
                }
                let mean2 = (2.0 / m as f64) * sum_b;
                for &(wi, is_right) in endpoints {
                    let b = if is_right {
                        self.wavelines[wi].b_right_out
                    } else {
                        self.wavelines[wi].b_left_out
                    };
                    let tap = if is_right {
                        self.wl_e_right[wi]
                    } else {
                        self.wl_e_left[wi]
                    };
                    let a_new = (b - mean2) + tap;
                    let e_eff = 0.5 * (a_new + b);
                    if is_right {
                        self.wl_e_right[wi] = e_eff;
                    } else {
                        self.wl_e_left[wi] = e_eff;
                    }
                }
            }
        }
        for (wi, w) in self.wavelines.iter_mut().enumerate() {
            w.commit(self.wl_e_left[wi], self.wl_e_right[wi]);
        }
    }
}

pub(crate) fn attach_pseudospectral_qav(
    modal: ModalField,
    qav: crate::acoustics::spec::PseudospectralQavSpec,
) -> ModalField {
    let k = modal.omega.len();
    let mut mode_mn = Vec::with_capacity(k);
    let mut m = 1usize;
    while mode_mn.len() < k {
        for n in 1..=m {
            mode_mn.push((m, n));
            if mode_mn.len() >= k {
                break;
            }
            if n < m {
                mode_mn.push((n, m));
                if mode_mn.len() >= k {
                    break;
                }
            }
        }
        m += 1;
    }
    modal.with_pseudospectral_qav(
        crate::acoustics::modal::PseudospectralQav::rectangular_plate(
            qav.lx,
            qav.ly,
            &mode_mn,
            qav.grid_n,
            qav.r_channels,
            qav.sqrt_c,
        ),
    )
}

pub(crate) struct DecModalBuild<'a> {
    pub positions: &'a [[f64; 3]],
    pub triangles: &'a [[u32; 3]],
    pub pinned: &'a [bool],
    pub compile: crate::acoustics::dec::DecCompileSpec,
    pub port_specs: &'a [crate::acoustics::spec::DecPortBindingSpec],
    pub mics: Option<&'a crate::acoustics::radiation::StereoMicArray>,
    pub rmt_tail: Option<crate::acoustics::fdn::RmtDiffuseSpec>,
    pub spr: Option<crate::acoustics::radiation_spr::BidirectionalRadiationSpec>,
    pub sr: f64,
}

pub(crate) fn build_dec_modal(
    args: &DecModalBuild<'_>,
) -> Result<
    (
        ModalField,
        Option<crate::acoustics::radiation_spr::BidirectionalRadiationModel>,
    ),
    String,
> {
    let DecModalBuild {
        positions,
        triangles,
        pinned,
        compile,
        port_specs,
        mics,
        rmt_tail,
        spr,
        sr,
    } = *args;
    let data =
        crate::acoustics::dec::compile_dec_mesh_to_modal(positions, triangles, pinned, compile)?;
    let k = data.omega.len();
    let n_verts = positions.len();
    let w0 = data.omega[0].max(1.0);

    let mut ports = Vec::with_capacity(port_specs.len());
    for pb in port_specs {
        let v = pb.vertex.min(n_verts.saturating_sub(1));
        let mut phi: Vec<f64> = (0..k).map(|m| data.mode_shapes[m][v]).collect();
        if pb.rms_normalize {
            let rms = (phi.iter().map(|x| x * x).sum::<f64>() / k.max(1) as f64)
                .sqrt()
                .max(1e-9);
            for x in &mut phi {
                *x /= rms;
            }
        }
        for (m, x) in phi.iter_mut().enumerate() {
            let ratio = data.omega[m] / w0;
            let roll = if pb.hf_rolloff > 0.0 {
                1.0 / (1.0 + pb.hf_rolloff * ratio * ratio)
            } else {
                1.0
            };
            *x *= pb.gain * roll;
        }
        ports.push((Port::from(pb.port), phi));
    }

    let mut readout = vec![0.0; k];
    let inv_area = 1.0 / data.areas.iter().sum::<f64>().max(1e-12);
    for m in 0..k {
        let mut s = 0.0;
        for v in 0..n_verts {
            s += data.areas[v] * inv_area * data.mode_shapes[m][v];
        }
        readout[m] = s;
    }
    let max_r = readout.iter().map(|x| x.abs()).fold(1e-9, f64::max);
    for rw in &mut readout {
        *rw /= max_r;
    }

    let mut modal = ModalField::new(data.omega.clone(), data.sigma, data.airy, ports, readout);
    if let Some(mic_arr) = mics {
        let proj = crate::acoustics::radiation::ModalRadiationProjection::compile(
            positions,
            &data.normals,
            &data.areas,
            &data.mode_shapes,
            &data.omega,
            mic_arr,
            sr,
        );
        modal = modal.with_radiation(proj);
    }
    if let Some(rmt_spec) = rmt_tail {
        modal = modal.with_rmt_tail(crate::acoustics::fdn::RmtDiffuseTail::new(rmt_spec, sr));
    }
    let spr_model = spr.map(|spec| {
        crate::acoustics::radiation_spr::BidirectionalRadiationModel::compile(
            positions,
            &data.areas,
            &data.mode_shapes,
            &data.omega,
            spec,
        )
    });
    Ok((modal, spr_model))
}
