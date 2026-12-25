//! Bounded E-Graph (equality saturation) for SSA scalar expression optimization of a kernel's
//! [`Graph`]: algebraic simplification and color-gauge cancellation
//! (`T^{-1}(T(x)) == x` and `T(T^{-1}(x)) == x` for `T = linear_to_srgb`).
//!
//! Every E-Graph run enforces explicit [`EGraphLimits`] (`max_nodes`, `max_iters`), guaranteeing
//! bounded `O(1)` ms compile time even on adversarial agent-generated kernels.

use crate::ir::{Graph, Op as IrOp, Sym};
use std::collections::HashMap;
use std::hash::Hash;

/// Number of intervals in a baked 1D tone LUT (`LUT1D_ENTRIES + 1 = 1025` sample points covering
/// `[0.0, 1.0]` inclusively with linear interpolation).
pub const LUT1D_ENTRIES: usize = 1024;

/// Resource limits capping E-Graph equality saturation to `O(1)` ms compile time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EGraphLimits {
    pub max_nodes: usize,
    pub max_iters: usize,
}

impl Default for EGraphLimits {
    fn default() -> Self {
        Self {
            max_nodes: 4096,
            max_iters: 8,
        }
    }
}

// ------------------------------------------------------------------------- Core bounded E-Graph

/// Identifier of an equivalence class in an [`EGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct EClassId(pub u32);

/// Trait implemented by language nodes stored in [`EGraph`].
pub(crate) trait ENode: Clone + Eq + Hash {
    /// Rewrite child class ids in place using `f`.
    fn map_children(&mut self, f: impl FnMut(EClassId) -> EClassId);
}

struct EClass<N> {
    nodes: Vec<N>,
}

/// Lightweight, zero-dependency, bounded E-Graph with union-find, hashconsing, congruence closure,
/// and bottom-up cost-based extraction.
pub(crate) struct EGraph<N: ENode> {
    parents: Vec<u32>,
    classes: Vec<EClass<N>>,
    memo: HashMap<N, EClassId>,
    pending: Vec<EClassId>,
    total_nodes: usize,
    limits: EGraphLimits,
}

impl<N: ENode> EGraph<N> {
    pub fn new(limits: EGraphLimits) -> Self {
        Self {
            parents: Vec::new(),
            classes: Vec::new(),
            memo: HashMap::new(),
            pending: Vec::new(),
            total_nodes: 0,
            limits,
        }
    }

    pub fn total_nodes(&self) -> usize {
        self.total_nodes
    }

    pub fn at_node_limit(&self) -> bool {
        self.total_nodes >= self.limits.max_nodes
    }

    pub fn find(&self, mut id: EClassId) -> EClassId {
        while self.parents[id.0 as usize] != id.0 {
            id = EClassId(self.parents[id.0 as usize]);
        }
        id
    }

    pub fn find_mut(&mut self, id: EClassId) -> EClassId {
        let root = self.find(id);
        let mut cur = id.0 as usize;
        while self.parents[cur] != root.0 {
            let next = self.parents[cur] as usize;
            self.parents[cur] = root.0;
            cur = next;
        }
        root
    }

    fn canonicalize(&self, mut node: N) -> N {
        node.map_children(|c| self.find(c));
        node
    }

    /// Add `node` into the E-Graph, returning its equivalence class id (`None` only if the
    /// configured `max_nodes` cap is reached and `node` is not already present).
    pub fn add(&mut self, node: N) -> Option<EClassId> {
        let canon = self.canonicalize(node);
        if let Some(&id) = self.memo.get(&canon) {
            return Some(self.find(id));
        }
        if self.total_nodes >= self.limits.max_nodes {
            return None;
        }
        let id = EClassId(self.parents.len() as u32);
        self.parents.push(id.0);
        self.memo.insert(canon.clone(), id);
        self.classes.push(EClass { nodes: vec![canon] });
        self.total_nodes += 1;
        Some(id)
    }

    /// Merge two equivalence classes, returning `true` if they were distinct.
    pub fn union(&mut self, a: EClassId, b: EClassId) -> bool {
        let ra = self.find_mut(a);
        let rb = self.find_mut(b);
        if ra == rb {
            return false;
        }
        // Keep the smaller id as canonical root for deterministic tie-breaking.
        let (keep, drop_id) = if ra.0 < rb.0 { (ra, rb) } else { (rb, ra) };
        self.parents[drop_id.0 as usize] = keep.0;
        let moved = std::mem::take(&mut self.classes[drop_id.0 as usize].nodes);
        self.classes[keep.0 as usize].nodes.extend(moved);
        self.pending.push(keep);
        true
    }

    /// Restore hashcons and congruence invariants after a batch of unions.
    pub fn rebuild(&mut self) {
        while !self.pending.is_empty() {
            self.pending.clear();
            let mut new_memo: HashMap<N, EClassId> = HashMap::with_capacity(self.memo.len());
            let mut merges: Vec<(EClassId, EClassId)> = Vec::new();
            for class_idx in 0..self.classes.len() {
                let root = self.find(EClassId(class_idx as u32));
                if root.0 as usize != class_idx {
                    continue;
                }
                let mut deduped = Vec::with_capacity(self.classes[class_idx].nodes.len());
                for node in std::mem::take(&mut self.classes[class_idx].nodes) {
                    let canon = self.canonicalize(node);
                    if let Some(&existing) = new_memo.get(&canon) {
                        let existing_root = self.find(existing);
                        if existing_root != root {
                            merges.push((existing_root, root));
                        }
                    } else {
                        new_memo.insert(canon.clone(), root);
                        deduped.push(canon);
                    }
                }
                self.classes[class_idx].nodes = deduped;
            }
            self.memo = new_memo;
            for (a, b) in merges {
                self.union(a, b);
            }
        }
    }

    /// Iterate over all live canonical e-class ids and their nodes.
    pub fn iter_classes(&self) -> impl Iterator<Item = (EClassId, &[N])> {
        self.classes.iter().enumerate().filter_map(|(i, c)| {
            let id = EClassId(i as u32);
            (self.parents[i] == id.0 && !c.nodes.is_empty()).then_some((id, c.nodes.as_slice()))
        })
    }

    pub fn nodes(&self, id: EClassId) -> &[N] {
        let root = self.find(id);
        &self.classes[root.0 as usize].nodes
    }

    /// Bottom-up fixed-point cost extraction returning the minimum-cost node per reachable class.
    pub fn extract_map(
        &self,
        mut node_cost: impl FnMut(&N, &HashMap<EClassId, (u64, N)>) -> Option<u64>,
    ) -> HashMap<EClassId, (u64, N)> {
        let mut best: HashMap<EClassId, (u64, N)> = HashMap::new();
        let mut changed = true;
        let mut guard = 0usize;
        let max_passes = self.classes.len().saturating_add(4);
        while changed && guard < max_passes {
            changed = false;
            guard += 1;
            for (id, nodes) in self.iter_classes() {
                for node in nodes {
                    if let Some(cost) = node_cost(node, &best) {
                        let replace = match best.get(&id) {
                            Some(&(cur_cost, _)) => cost < cur_cost,
                            None => true,
                        };
                        if replace {
                            best.insert(id, (cost, node.clone()));
                            changed = true;
                        }
                    }
                }
            }
        }
        best
    }
}

// ------------------------------------------------------------------------- 1D tone LUT

/// 1024-interval (`1025`-sample) per-channel 1D tone transfer LUT in display-encoded sRGB `[0, 1]^3`,
/// as [`crate::Num::sample_lut1d`] reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct ToneLut1D {
    pub samples: Box<[[f32; 3]; LUT1D_ENTRIES + 1]>,
}

impl ToneLut1D {
    /// Linearly interpolate channel `ch` at sRGB value `v in [0, 1]` (matching WGSL `sample_lut1d_*`).
    #[inline(always)]
    pub fn eval_channel(&self, v: f32, ch: usize) -> f32 {
        let t = v.clamp(0.0, 1.0) * LUT1D_ENTRIES as f32;
        let i0 = (t as usize).min(LUT1D_ENTRIES);
        let i1 = (i0 + 1).min(LUT1D_ENTRIES);
        let frac = t - i0 as f32;
        let a = self.samples[i0][ch];
        let b = self.samples[i1][ch];
        a + (b - a) * frac
    }

    /// Evaluate `(value, derivative)` of channel `ch` at `v` for forward-mode AD (`Dual`).
    #[inline(always)]
    pub fn eval_channel_deriv(&self, v: f32, ch: usize) -> (f32, f32) {
        if v <= 0.0 {
            return (self.samples[0][ch], 0.0);
        }
        if v >= 1.0 {
            return (self.samples[LUT1D_ENTRIES][ch], 0.0);
        }
        let n = LUT1D_ENTRIES as f32;
        let t = v * n;
        let i0 = (t as usize).min(LUT1D_ENTRIES - 1);
        let i1 = i0 + 1;
        let frac = t - i0 as f32;
        let a = self.samples[i0][ch];
        let b = self.samples[i1][ch];
        (a + (b - a) * frac, (b - a) * n)
    }
}

// ------------------------------------------------------------------------- SSA Scalar Expression E-Graph

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ScalarNode {
    Lit(u32),
    Input(u32),
    Add(EClassId, EClassId),
    Sub(EClassId, EClassId),
    Mul(EClassId, EClassId),
    Div(EClassId, EClassId),
    Neg(EClassId),
    Min(EClassId, EClassId),
    Max(EClassId, EClassId),
    Sqrt(EClassId),
    Abs(EClassId),
    Hypot(EClassId, EClassId),
    PowConst(EClassId, u32),
    Pow(EClassId, EClassId),
    Exp(EClassId),
    Ln(EClassId),
    Log10(EClassId),
    Sin(EClassId),
    Cos(EClassId),
    Tan(EClassId),
    Atan2(EClassId, EClassId),
    Hash21(EClassId, EClassId),
    Floor(EClassId),
    Fract(EClassId),
    RemEuclid(EClassId, EClassId),
    LinearToSrgb(EClassId),
    LinearToSrgbExact(EClassId),
    SrgbToLinear(EClassId),
    Lut1D(EClassId, u8, u16),
    Sample2D(u8, EClassId, EClassId, u8),
    SelectAtMost(EClassId, EClassId, EClassId, EClassId),
    SelectLess(EClassId, EClassId, EClassId, EClassId),
}

impl ENode for ScalarNode {
    fn map_children(&mut self, mut f: impl FnMut(EClassId) -> EClassId) {
        match self {
            Self::Lit(_) | Self::Input(_) => {}
            Self::Neg(a)
            | Self::Sqrt(a)
            | Self::Abs(a)
            | Self::PowConst(a, _)
            | Self::Exp(a)
            | Self::Ln(a)
            | Self::Log10(a)
            | Self::Sin(a)
            | Self::Cos(a)
            | Self::Tan(a)
            | Self::Floor(a)
            | Self::Fract(a)
            | Self::LinearToSrgb(a)
            | Self::LinearToSrgbExact(a)
            | Self::SrgbToLinear(a)
            | Self::Lut1D(a, _, _) => *a = f(*a),
            Self::Add(a, b)
            | Self::Mul(a, b)
            | Self::Min(a, b)
            | Self::Max(a, b)
            | Self::Hypot(a, b) => {
                let fa = f(*a);
                let fb = f(*b);
                if fa <= fb {
                    *a = fa;
                    *b = fb;
                } else {
                    *a = fb;
                    *b = fa;
                }
            }
            Self::Sub(a, b)
            | Self::Div(a, b)
            | Self::Pow(a, b)
            | Self::Atan2(a, b)
            | Self::Hash21(a, b)
            | Self::RemEuclid(a, b)
            | Self::Sample2D(_, a, b, _) => {
                *a = f(*a);
                *b = f(*b);
            }
            Self::SelectAtMost(l, r, y, n) | Self::SelectLess(l, r, y, n) => {
                *l = f(*l);
                *r = f(*r);
                *y = f(*y);
                *n = f(*n);
            }
        }
    }
}

fn f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

fn class_lit(eg: &EGraph<ScalarNode>, id: EClassId) -> Option<f32> {
    eg.nodes(id).iter().find_map(|n| match *n {
        ScalarNode::Lit(bits) => Some(f32::from_bits(bits)),
        _ => None,
    })
}

fn class_non_negative(eg: &EGraph<ScalarNode>, id: EClassId, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    eg.nodes(id).iter().any(|n| match *n {
        ScalarNode::Lit(bits) => f32::from_bits(bits) >= 0.0,
        ScalarNode::Abs(_)
        | ScalarNode::Sqrt(_)
        | ScalarNode::Hypot(_, _)
        | ScalarNode::Exp(_)
        | ScalarNode::Fract(_)
        | ScalarNode::Hash21(_, _) => true,
        ScalarNode::Lut1D(_, _, _) => true,
        ScalarNode::Max(a, b) => {
            class_non_negative(eg, a, depth - 1) || class_non_negative(eg, b, depth - 1)
        }
        ScalarNode::Min(a, b)
        | ScalarNode::Add(a, b)
        | ScalarNode::Mul(a, b)
        | ScalarNode::Div(a, b) => {
            class_non_negative(eg, a, depth - 1) && class_non_negative(eg, b, depth - 1)
        }
        ScalarNode::PowConst(a, p) => {
            f32::from_bits(p) == 2.0 || class_non_negative(eg, a, depth - 1)
        }
        ScalarNode::Pow(a, _)
        | ScalarNode::LinearToSrgb(a)
        | ScalarNode::LinearToSrgbExact(a)
        | ScalarNode::SrgbToLinear(a) => class_non_negative(eg, a, depth - 1),
        ScalarNode::SelectAtMost(_, _, y, n) | ScalarNode::SelectLess(_, _, y, n) => {
            class_non_negative(eg, y, depth - 1) && class_non_negative(eg, n, depth - 1)
        }
        _ => false,
    })
}

/// Saturate an SSA [`Graph`] with bounded algebraic + color-gauge E-Graph rewriting, returning a
/// minimum-cost equivalent [`Graph`] and remapped root handles.
pub(crate) fn saturate_ir_graph(
    graph: &Graph,
    roots: &[Sym],
    limits: EGraphLimits,
) -> (Graph, Vec<Sym>) {
    let live = graph.live_mask(roots);
    let live_count = live.iter().filter(|&&b| b).count();
    if live_count == 0 || live_count > limits.max_nodes / 2 {
        return (graph.clone(), roots.to_vec());
    }

    let mut eg = EGraph::<ScalarNode>::new(limits);
    let mut inputs: Vec<String> = Vec::new();
    let mut input_map: HashMap<String, u32> = HashMap::new();
    let mut id_map: Vec<Option<EClassId>> = vec![None; graph.node_count()];

    for idx in 0..graph.node_count() {
        if !live[idx] {
            continue;
        }
        let snode = match graph.node(idx) {
            IrOp::Lit(v) => ScalarNode::Lit(f32_bits(*v)),
            IrOp::Input(name) => {
                let iid = *input_map.entry(name.clone()).or_insert_with(|| {
                    let next = inputs.len() as u32;
                    inputs.push(name.clone());
                    next
                });
                ScalarNode::Input(iid)
            }
            IrOp::Add(a, b) => {
                ScalarNode::Add(id_map[*a as usize].unwrap(), id_map[*b as usize].unwrap())
            }
            IrOp::Sub(a, b) => {
                ScalarNode::Sub(id_map[*a as usize].unwrap(), id_map[*b as usize].unwrap())
            }
            IrOp::Mul(a, b) => {
                ScalarNode::Mul(id_map[*a as usize].unwrap(), id_map[*b as usize].unwrap())
            }
            IrOp::Div(a, b) => {
                ScalarNode::Div(id_map[*a as usize].unwrap(), id_map[*b as usize].unwrap())
            }
            IrOp::Neg(a) => ScalarNode::Neg(id_map[*a as usize].unwrap()),
            IrOp::Min(a, b) => {
                ScalarNode::Min(id_map[*a as usize].unwrap(), id_map[*b as usize].unwrap())
            }
            IrOp::Max(a, b) => {
                ScalarNode::Max(id_map[*a as usize].unwrap(), id_map[*b as usize].unwrap())
            }
            IrOp::Sqrt(a) => ScalarNode::Sqrt(id_map[*a as usize].unwrap()),
            IrOp::Abs(a) => ScalarNode::Abs(id_map[*a as usize].unwrap()),
            IrOp::Hypot(a, b) => {
                ScalarNode::Hypot(id_map[*a as usize].unwrap(), id_map[*b as usize].unwrap())
            }
            IrOp::PowConst(a, p) => {
                ScalarNode::PowConst(id_map[*a as usize].unwrap(), f32_bits(*p))
            }
            IrOp::Pow(a, b) => {
                ScalarNode::Pow(id_map[*a as usize].unwrap(), id_map[*b as usize].unwrap())
            }
            IrOp::Exp(a) => ScalarNode::Exp(id_map[*a as usize].unwrap()),
            IrOp::Ln(a) => ScalarNode::Ln(id_map[*a as usize].unwrap()),
            IrOp::Log10(a) => ScalarNode::Log10(id_map[*a as usize].unwrap()),
            IrOp::Sin(a) => ScalarNode::Sin(id_map[*a as usize].unwrap()),
            IrOp::Cos(a) => ScalarNode::Cos(id_map[*a as usize].unwrap()),
            IrOp::Tan(a) => ScalarNode::Tan(id_map[*a as usize].unwrap()),
            IrOp::Atan2(a, b) => {
                ScalarNode::Atan2(id_map[*a as usize].unwrap(), id_map[*b as usize].unwrap())
            }
            IrOp::Hash21(a, b) => {
                ScalarNode::Hash21(id_map[*a as usize].unwrap(), id_map[*b as usize].unwrap())
            }
            IrOp::Floor(a) => ScalarNode::Floor(id_map[*a as usize].unwrap()),
            IrOp::Fract(a) => ScalarNode::Fract(id_map[*a as usize].unwrap()),
            IrOp::RemEuclid(a, b) => {
                ScalarNode::RemEuclid(id_map[*a as usize].unwrap(), id_map[*b as usize].unwrap())
            }
            IrOp::LinearToSrgb(a) => ScalarNode::LinearToSrgb(id_map[*a as usize].unwrap()),
            IrOp::LinearToSrgbExact(a) => {
                ScalarNode::LinearToSrgbExact(id_map[*a as usize].unwrap())
            }
            IrOp::SrgbToLinear(a) => ScalarNode::SrgbToLinear(id_map[*a as usize].unwrap()),
            IrOp::Lut1D { x, channel, row } => {
                ScalarNode::Lut1D(id_map[*x as usize].unwrap(), *channel, *row)
            }
            IrOp::Sample2D { tex, u, v, channel } => ScalarNode::Sample2D(
                *tex,
                id_map[*u as usize].unwrap(),
                id_map[*v as usize].unwrap(),
                *channel,
            ),
            IrOp::SelectAtMost { lhs, rhs, yes, no } => ScalarNode::SelectAtMost(
                id_map[*lhs as usize].unwrap(),
                id_map[*rhs as usize].unwrap(),
                id_map[*yes as usize].unwrap(),
                id_map[*no as usize].unwrap(),
            ),
            IrOp::SelectLess { lhs, rhs, yes, no } => ScalarNode::SelectLess(
                id_map[*lhs as usize].unwrap(),
                id_map[*rhs as usize].unwrap(),
                id_map[*yes as usize].unwrap(),
                id_map[*no as usize].unwrap(),
            ),
        };
        let Some(cid) = eg.add(snode) else {
            return (graph.clone(), roots.to_vec());
        };
        id_map[idx] = Some(cid);
    }

    let root_classes: Vec<EClassId> = roots
        .iter()
        .map(|r| id_map[r.0 as usize].expect("root is live"))
        .collect();

    let mut rewrites = 0usize;
    let mut gauge_hits = 0usize;
    for _ in 0..limits.max_iters {
        if eg.at_node_limit() {
            break;
        }
        let snapshot: Vec<(EClassId, Vec<ScalarNode>)> = eg
            .iter_classes()
            .map(|(id, nodes)| (id, nodes.to_vec()))
            .collect();
        let mut merges: Vec<(EClassId, ScalarNode, bool)> = Vec::new();
        let mut unions: Vec<(EClassId, EClassId, bool)> = Vec::new();

        for (cid, nodes) in &snapshot {
            for node in nodes {
                match *node {
                    ScalarNode::Add(a, b) => {
                        if let (Some(x), Some(y)) = (class_lit(&eg, a), class_lit(&eg, b)) {
                            let s = x + y;
                            if s.is_finite() {
                                merges.push((*cid, ScalarNode::Lit(f32_bits(s)), false));
                            }
                        } else if class_lit(&eg, a) == Some(0.0) {
                            unions.push((*cid, b, false));
                        } else if class_lit(&eg, b) == Some(0.0) {
                            unions.push((*cid, a, false));
                        } else if a == b {
                            // `x + x == 2 * x`
                            if let Some(two) = eg.add(ScalarNode::Lit(f32_bits(2.0))) {
                                merges.push((*cid, ScalarNode::Mul(a, two), false));
                            }
                        } else {
                            // Factoring `c1 * x + c2 * x -> (c1 + c2) * x`.
                            for na in eg.nodes(a).to_vec() {
                                if let ScalarNode::Mul(a0, a1) = na {
                                    let (x, c1) = if let Some(v) = class_lit(&eg, a0) {
                                        (a1, v)
                                    } else if let Some(v) = class_lit(&eg, a1) {
                                        (a0, v)
                                    } else {
                                        continue;
                                    };
                                    for nb in eg.nodes(b).to_vec() {
                                        if let ScalarNode::Mul(b0, b1) = nb {
                                            let c2 = if b0 == x {
                                                class_lit(&eg, b1)
                                            } else if b1 == x {
                                                class_lit(&eg, b0)
                                            } else {
                                                None
                                            };
                                            if let Some(c2) = c2
                                                && (c1 + c2).is_finite()
                                                && let Some(sum) =
                                                    eg.add(ScalarNode::Lit(f32_bits(c1 + c2)))
                                            {
                                                merges.push((*cid, ScalarNode::Mul(x, sum), false));
                                            }
                                        }
                                    }
                                }
                            }
                            // Constant reassociation `(x + c1) + c2 -> x + (c1 + c2)`.
                            for (side, other) in [(a, b), (b, a)] {
                                if let Some(c2) = class_lit(&eg, other) {
                                    for ns in eg.nodes(side).to_vec() {
                                        if let ScalarNode::Add(l, r) = ns {
                                            if let Some(c1) = class_lit(&eg, r)
                                                && (c1 + c2).is_finite()
                                                && let Some(c) =
                                                    eg.add(ScalarNode::Lit(f32_bits(c1 + c2)))
                                            {
                                                merges.push((*cid, ScalarNode::Add(l, c), false));
                                            } else if let Some(c1) = class_lit(&eg, l)
                                                && (c1 + c2).is_finite()
                                                && let Some(c) =
                                                    eg.add(ScalarNode::Lit(f32_bits(c1 + c2)))
                                            {
                                                merges.push((*cid, ScalarNode::Add(r, c), false));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    ScalarNode::Mul(a, b) => {
                        if let (Some(x), Some(y)) = (class_lit(&eg, a), class_lit(&eg, b)) {
                            let p = x * y;
                            if p.is_finite() {
                                merges.push((*cid, ScalarNode::Lit(f32_bits(p)), false));
                            }
                        } else if class_lit(&eg, a) == Some(0.0) || class_lit(&eg, b) == Some(0.0) {
                            merges.push((*cid, ScalarNode::Lit(f32_bits(0.0)), false));
                        } else if class_lit(&eg, a) == Some(1.0) {
                            unions.push((*cid, b, false));
                        } else if class_lit(&eg, b) == Some(1.0) {
                            unions.push((*cid, a, false));
                        } else {
                            // Affine distribution `(x * c1 + b1) * c2 -> x * (c1*c2) + (b1*c2)`
                            // and constant reassociation `(x * c1) * c2 -> x * (c1 * c2)`.
                            for (side, other) in [(a, b), (b, a)] {
                                if let Some(c2) = class_lit(&eg, other) {
                                    for ns in eg.nodes(side).to_vec() {
                                        match ns {
                                            ScalarNode::Mul(l, r) => {
                                                if let Some(c1) = class_lit(&eg, r)
                                                    && (c1 * c2).is_finite()
                                                    && let Some(c) =
                                                        eg.add(ScalarNode::Lit(f32_bits(c1 * c2)))
                                                {
                                                    merges.push((
                                                        *cid,
                                                        ScalarNode::Mul(l, c),
                                                        false,
                                                    ));
                                                } else if let Some(c1) = class_lit(&eg, l)
                                                    && (c1 * c2).is_finite()
                                                    && let Some(c) =
                                                        eg.add(ScalarNode::Lit(f32_bits(c1 * c2)))
                                                {
                                                    merges.push((
                                                        *cid,
                                                        ScalarNode::Mul(r, c),
                                                        false,
                                                    ));
                                                }
                                            }
                                            ScalarNode::Add(l, r) => {
                                                let (term, b1) = if let Some(v) = class_lit(&eg, r)
                                                {
                                                    (l, v)
                                                } else if let Some(v) = class_lit(&eg, l) {
                                                    (r, v)
                                                } else {
                                                    continue;
                                                };
                                                // Only distribute when `term` is itself `x * c1` so
                                                // distribution strictly reduces op count once folded!
                                                for nt in eg.nodes(term).to_vec() {
                                                    if let ScalarNode::Mul(m0, m1) = nt {
                                                        let (x, c1) = if let Some(v) =
                                                            class_lit(&eg, m1)
                                                        {
                                                            (m0, v)
                                                        } else if let Some(v) = class_lit(&eg, m0) {
                                                            (m1, v)
                                                        } else {
                                                            continue;
                                                        };
                                                        if (c1 * c2).is_finite()
                                                            && (b1 * c2).is_finite()
                                                            && let Some(kc) = eg.add(
                                                                ScalarNode::Lit(f32_bits(c1 * c2)),
                                                            )
                                                            && let Some(kb) = eg.add(
                                                                ScalarNode::Lit(f32_bits(b1 * c2)),
                                                            )
                                                            && let Some(xm) =
                                                                eg.add(ScalarNode::Mul(x, kc))
                                                        {
                                                            merges.push((
                                                                *cid,
                                                                ScalarNode::Add(xm, kb),
                                                                false,
                                                            ));
                                                        }
                                                    }
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }
                    }
                    ScalarNode::Min(a, b) => {
                        if a == b {
                            unions.push((*cid, a, false));
                        } else if let (Some(x), Some(y)) = (class_lit(&eg, a), class_lit(&eg, b)) {
                            merges.push((*cid, ScalarNode::Lit(f32_bits(x.min(y))), false));
                        } else {
                            // `min(min(x, c1), c2) -> min(x, min(c1, c2))`
                            for (side, other) in [(a, b), (b, a)] {
                                if let Some(c2) = class_lit(&eg, other) {
                                    for ns in eg.nodes(side).to_vec() {
                                        if let ScalarNode::Min(l, r) = ns {
                                            if let Some(c1) = class_lit(&eg, r)
                                                && let Some(c) =
                                                    eg.add(ScalarNode::Lit(f32_bits(c1.min(c2))))
                                            {
                                                merges.push((*cid, ScalarNode::Min(l, c), false));
                                            } else if let Some(c1) = class_lit(&eg, l)
                                                && let Some(c) =
                                                    eg.add(ScalarNode::Lit(f32_bits(c1.min(c2))))
                                            {
                                                merges.push((*cid, ScalarNode::Min(r, c), false));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    ScalarNode::Max(a, b) => {
                        if a == b {
                            unions.push((*cid, a, false));
                        } else if let (Some(x), Some(y)) = (class_lit(&eg, a), class_lit(&eg, b)) {
                            merges.push((*cid, ScalarNode::Lit(f32_bits(x.max(y))), false));
                        } else {
                            for (side, other) in [(a, b), (b, a)] {
                                if let Some(c2) = class_lit(&eg, other) {
                                    if c2 == 0.0 && class_non_negative(&eg, side, 4) {
                                        unions.push((*cid, side, false));
                                    }
                                    for ns in eg.nodes(side).to_vec() {
                                        if let ScalarNode::Max(l, r) = ns {
                                            if let Some(c1) = class_lit(&eg, r)
                                                && let Some(c) =
                                                    eg.add(ScalarNode::Lit(f32_bits(c1.max(c2))))
                                            {
                                                merges.push((*cid, ScalarNode::Max(l, c), false));
                                            } else if let Some(c1) = class_lit(&eg, l)
                                                && let Some(c) =
                                                    eg.add(ScalarNode::Lit(f32_bits(c1.max(c2))))
                                            {
                                                merges.push((*cid, ScalarNode::Max(r, c), false));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    ScalarNode::LinearToSrgb(a) => {
                        for na in eg.nodes(a).to_vec() {
                            if let ScalarNode::SrgbToLinear(inner) = na
                                && class_non_negative(&eg, inner, 4)
                            {
                                unions.push((*cid, inner, true));
                            }
                        }
                    }
                    ScalarNode::SrgbToLinear(a) => {
                        for na in eg.nodes(a).to_vec() {
                            if let ScalarNode::LinearToSrgb(inner) = na
                                && class_non_negative(&eg, inner, 4)
                            {
                                unions.push((*cid, inner, true));
                            }
                        }
                    }
                    ScalarNode::PowConst(a, p_bits) => {
                        let p = f32::from_bits(p_bits);
                        if p == 0.0 {
                            merges.push((*cid, ScalarNode::Lit(f32_bits(1.0)), false));
                        } else if p == 1.0 {
                            unions.push((*cid, a, false));
                        } else if p == 2.0 {
                            merges.push((*cid, ScalarNode::Mul(a, a), false));
                        } else {
                            for na in eg.nodes(a).to_vec() {
                                if let ScalarNode::PowConst(inner, q_bits) = na
                                    && class_non_negative(&eg, inner, 4)
                                {
                                    let combined = f32::from_bits(q_bits) * p;
                                    if combined.is_finite() {
                                        if (combined - 1.0).abs() < 1e-6 {
                                            unions.push((*cid, inner, false));
                                        } else {
                                            merges.push((
                                                *cid,
                                                ScalarNode::PowConst(inner, f32_bits(combined)),
                                                false,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut changed = false;
        for (a, b, is_gauge) in unions {
            if eg.union(a, b) {
                changed = true;
                rewrites += 1;
                if is_gauge {
                    gauge_hits += 1;
                }
            }
        }
        for (target, node, is_gauge) in merges {
            if let Some(nid) = eg.add(node)
                && eg.union(target, nid)
            {
                changed = true;
                rewrites += 1;
                if is_gauge {
                    gauge_hits += 1;
                }
            }
        }
        eg.rebuild();
        if !changed {
            break;
        }
    }

    // Extract minimum-cost scalar expressions (penalizing transcendentals heavily so gauge
    // cancellation and algebraic factoring always win).
    let best = eg.extract_map(|node, map| {
        let c = |id: EClassId| -> Option<u64> { map.get(&eg.find(id)).map(|(v, _)| *v) };
        match *node {
            ScalarNode::Lit(_) | ScalarNode::Input(_) => Some(1),
            ScalarNode::Neg(a)
            | ScalarNode::Abs(a)
            | ScalarNode::Floor(a)
            | ScalarNode::Fract(a) => Some(c(a)? + 1),
            ScalarNode::Add(a, b)
            | ScalarNode::Sub(a, b)
            | ScalarNode::Mul(a, b)
            | ScalarNode::Min(a, b)
            | ScalarNode::Max(a, b) => Some(c(a)? + c(b)? + 2),
            ScalarNode::Div(a, b) | ScalarNode::RemEuclid(a, b) => Some(c(a)? + c(b)? + 5),
            ScalarNode::Sqrt(a) => Some(c(a)? + 6),
            ScalarNode::Hypot(a, b) => Some(c(a)? + c(b)? + 8),
            ScalarNode::Lut1D(a, _, _) => Some(c(a)? + 6),
            ScalarNode::Sample2D(_, u, v, _) => Some(c(u)? + c(v)? + 12),
            ScalarNode::Sin(a) | ScalarNode::Cos(a) => Some(c(a)? + 10),
            ScalarNode::Tan(a) => Some(c(a)? + 12),
            ScalarNode::Atan2(a, b) => Some(c(a)? + c(b)? + 14),
            ScalarNode::Hash21(a, b) => Some(c(a)? + c(b)? + 8),
            ScalarNode::PowConst(a, _)
            | ScalarNode::Exp(a)
            | ScalarNode::Ln(a)
            | ScalarNode::Log10(a) => Some(c(a)? + 14),
            ScalarNode::Pow(a, b) => Some(c(a)? + c(b)? + 16),
            ScalarNode::LinearToSrgb(a)
            | ScalarNode::LinearToSrgbExact(a)
            | ScalarNode::SrgbToLinear(a) => Some(c(a)? + 18),
            ScalarNode::SelectAtMost(l, r, y, n) | ScalarNode::SelectLess(l, r, y, n) => {
                Some(c(l)? + c(r)? + c(y)? + c(n)? + 4)
            }
        }
    });

    // Rebuild a fresh compact `ir::Graph` with memoized class reconstruction (preserving CSE!).
    struct ScalarRebuilder<'a> {
        eg: &'a EGraph<ScalarNode>,
        best: &'a HashMap<EClassId, (u64, ScalarNode)>,
        inputs: &'a [String],
        rebuilt: Graph,
        emitted: HashMap<EClassId, Sym>,
    }

    impl ScalarRebuilder<'_> {
        fn emit(&mut self, cid: EClassId) -> Option<Sym> {
            let root = self.eg.find(cid);
            if let Some(&sym) = self.emitted.get(&root) {
                return Some(sym);
            }
            let (_, node) = self.best.get(&root)?;
            let op = match *node {
                ScalarNode::Lit(bits) => IrOp::Lit(f32::from_bits(bits)),
                ScalarNode::Input(iid) => IrOp::Input(self.inputs[iid as usize].clone()),
                ScalarNode::Add(a, b) => IrOp::Add(self.emit(a)?.0, self.emit(b)?.0),
                ScalarNode::Sub(a, b) => IrOp::Sub(self.emit(a)?.0, self.emit(b)?.0),
                ScalarNode::Mul(a, b) => IrOp::Mul(self.emit(a)?.0, self.emit(b)?.0),
                ScalarNode::Div(a, b) => IrOp::Div(self.emit(a)?.0, self.emit(b)?.0),
                ScalarNode::Neg(a) => IrOp::Neg(self.emit(a)?.0),
                ScalarNode::Min(a, b) => IrOp::Min(self.emit(a)?.0, self.emit(b)?.0),
                ScalarNode::Max(a, b) => IrOp::Max(self.emit(a)?.0, self.emit(b)?.0),
                ScalarNode::Sqrt(a) => IrOp::Sqrt(self.emit(a)?.0),
                ScalarNode::Abs(a) => IrOp::Abs(self.emit(a)?.0),
                ScalarNode::Hypot(a, b) => IrOp::Hypot(self.emit(a)?.0, self.emit(b)?.0),
                ScalarNode::PowConst(a, p) => IrOp::PowConst(self.emit(a)?.0, f32::from_bits(p)),
                ScalarNode::Pow(a, b) => IrOp::Pow(self.emit(a)?.0, self.emit(b)?.0),
                ScalarNode::Exp(a) => IrOp::Exp(self.emit(a)?.0),
                ScalarNode::Ln(a) => IrOp::Ln(self.emit(a)?.0),
                ScalarNode::Log10(a) => IrOp::Log10(self.emit(a)?.0),
                ScalarNode::Sin(a) => IrOp::Sin(self.emit(a)?.0),
                ScalarNode::Cos(a) => IrOp::Cos(self.emit(a)?.0),
                ScalarNode::Tan(a) => IrOp::Tan(self.emit(a)?.0),
                ScalarNode::Atan2(a, b) => IrOp::Atan2(self.emit(a)?.0, self.emit(b)?.0),
                ScalarNode::Hash21(a, b) => IrOp::Hash21(self.emit(a)?.0, self.emit(b)?.0),
                ScalarNode::Floor(a) => IrOp::Floor(self.emit(a)?.0),
                ScalarNode::Fract(a) => IrOp::Fract(self.emit(a)?.0),
                ScalarNode::RemEuclid(a, b) => IrOp::RemEuclid(self.emit(a)?.0, self.emit(b)?.0),
                ScalarNode::LinearToSrgb(a) => IrOp::LinearToSrgb(self.emit(a)?.0),
                ScalarNode::LinearToSrgbExact(a) => IrOp::LinearToSrgbExact(self.emit(a)?.0),
                ScalarNode::SrgbToLinear(a) => IrOp::SrgbToLinear(self.emit(a)?.0),
                ScalarNode::Lut1D(a, channel, row) => IrOp::Lut1D {
                    x: self.emit(a)?.0,
                    channel,
                    row,
                },
                ScalarNode::Sample2D(tex, u, v, channel) => IrOp::Sample2D {
                    tex,
                    u: self.emit(u)?.0,
                    v: self.emit(v)?.0,
                    channel,
                },
                ScalarNode::SelectAtMost(l, r, y, n) => IrOp::SelectAtMost {
                    lhs: self.emit(l)?.0,
                    rhs: self.emit(r)?.0,
                    yes: self.emit(y)?.0,
                    no: self.emit(n)?.0,
                },
                ScalarNode::SelectLess(l, r, y, n) => IrOp::SelectLess {
                    lhs: self.emit(l)?.0,
                    rhs: self.emit(r)?.0,
                    yes: self.emit(y)?.0,
                    no: self.emit(n)?.0,
                },
            };
            let sym = self.rebuilt.push_interned(op);
            self.emitted.insert(root, sym);
            Some(sym)
        }
    }

    let mut rebuilt = Graph::default();
    rebuilt.inherit_stats(graph.stats(), rewrites, gauge_hits, eg.total_nodes());
    let mut rebuilder = ScalarRebuilder {
        eg: &eg,
        best: &best,
        inputs: &inputs,
        rebuilt,
        emitted: HashMap::new(),
    };
    let mut new_roots = Vec::with_capacity(root_classes.len());
    for &rc in &root_classes {
        let Some(sym) = rebuilder.emit(rc) else {
            return (graph.clone(), roots.to_vec());
        };
        new_roots.push(sym);
    }
    (rebuilder.rebuilt, new_roots)
}
