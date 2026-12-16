//! Typed SSA graph IR for [`Num`] kernels with algebraic simplification, color-gauge
//! cancellation (`linear_to_srgb(srgb_to_linear(x)) → x`), hash-consed CSE, and dead-code
//! elimination before WGSL code generation.

use crate::Num;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// A symbolic SSA node handle implementing [`Num`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Sym(pub u32);

/// Statistics reported by [`Graph::emit_wgsl_body`] so tests and diagnostics can observe
/// algebraic/gauge reductions mechanically.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphStats {
    pub raw_ops: usize,
    pub folded_constants: usize,
    pub algebraic_rewrites: usize,
    pub gauge_cancellations: usize,
    pub cse_hits: usize,
    pub live_nodes: usize,
    pub egraph_rewrites: usize,
    pub egraph_nodes: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Op {
    Lit(f32),
    Input(String),
    Add(u32, u32),
    Sub(u32, u32),
    Mul(u32, u32),
    Div(u32, u32),
    Neg(u32),
    Min(u32, u32),
    Max(u32, u32),
    Sqrt(u32),
    Abs(u32),
    Hypot(u32, u32),
    PowConst(u32, f32),
    Pow(u32, u32),
    Exp(u32),
    Ln(u32),
    Log10(u32),
    Sin(u32),
    Cos(u32),
    Tan(u32),
    Atan2(u32, u32),
    Hash21(u32, u32),
    Floor(u32),
    Fract(u32),
    RemEuclid(u32, u32),
    LinearToSrgb(u32),
    LinearToSrgbExact(u32),
    SrgbToLinear(u32),
    Lut1D {
        x: u32,
        channel: u8,
        row: u16,
    },
    /// Bilinear clamped 2D image/AOV sample on slot `tex` (`0=src/a`, `1=aux/b`, `2=depth`,
    /// `3=normal`, `4=velocity`, `5=ids`) at normalized UV `(u, v)`, extracting `channel` in `0..4`.
    Sample2D {
        tex: u8,
        u: u32,
        v: u32,
        channel: u8,
    },
    SelectAtMost {
        lhs: u32,
        rhs: u32,
        yes: u32,
        no: u32,
    },
    SelectLess {
        lhs: u32,
        rhs: u32,
        yes: u32,
        no: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum OpKey {
    Lit(u32),
    Input(String),
    Add(u32, u32),
    Sub(u32, u32),
    Mul(u32, u32),
    Div(u32, u32),
    Neg(u32),
    Min(u32, u32),
    Max(u32, u32),
    Sqrt(u32),
    Abs(u32),
    Hypot(u32, u32),
    PowConst(u32, u32),
    Pow(u32, u32),
    Exp(u32),
    Ln(u32),
    Log10(u32),
    Sin(u32),
    Cos(u32),
    Tan(u32),
    Atan2(u32, u32),
    Hash21(u32, u32),
    Floor(u32),
    Fract(u32),
    RemEuclid(u32, u32),
    LinearToSrgb(u32),
    LinearToSrgbExact(u32),
    SrgbToLinear(u32),
    Lut1D(u32, u8, u16),
    Sample2D(u8, u32, u32, u8),
    SelectAtMost(u32, u32, u32, u32),
    SelectLess(u32, u32, u32, u32),
}

fn canon_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

fn op_key(op: &Op) -> OpKey {
    match op {
        Op::Lit(v) => OpKey::Lit(canon_bits(*v)),
        Op::Input(name) => OpKey::Input(name.clone()),
        Op::Add(a, b) => OpKey::Add(*a, *b),
        Op::Sub(a, b) => OpKey::Sub(*a, *b),
        Op::Mul(a, b) => OpKey::Mul(*a, *b),
        Op::Div(a, b) => OpKey::Div(*a, *b),
        Op::Neg(a) => OpKey::Neg(*a),
        Op::Min(a, b) => OpKey::Min(*a, *b),
        Op::Max(a, b) => OpKey::Max(*a, *b),
        Op::Sqrt(a) => OpKey::Sqrt(*a),
        Op::Abs(a) => OpKey::Abs(*a),
        Op::Hypot(a, b) => OpKey::Hypot(*a, *b),
        Op::PowConst(a, p) => OpKey::PowConst(*a, canon_bits(*p)),
        Op::Pow(a, b) => OpKey::Pow(*a, *b),
        Op::Exp(a) => OpKey::Exp(*a),
        Op::Ln(a) => OpKey::Ln(*a),
        Op::Log10(a) => OpKey::Log10(*a),
        Op::Sin(a) => OpKey::Sin(*a),
        Op::Cos(a) => OpKey::Cos(*a),
        Op::Tan(a) => OpKey::Tan(*a),
        Op::Atan2(a, b) => OpKey::Atan2(*a, *b),
        Op::Hash21(a, b) => OpKey::Hash21(*a, *b),
        Op::Floor(a) => OpKey::Floor(*a),
        Op::Fract(a) => OpKey::Fract(*a),
        Op::RemEuclid(a, b) => OpKey::RemEuclid(*a, *b),
        Op::LinearToSrgb(a) => OpKey::LinearToSrgb(*a),
        Op::LinearToSrgbExact(a) => OpKey::LinearToSrgbExact(*a),
        Op::SrgbToLinear(a) => OpKey::SrgbToLinear(*a),
        Op::Lut1D { x, channel, row } => OpKey::Lut1D(*x, *channel, *row),
        Op::Sample2D { tex, u, v, channel } => OpKey::Sample2D(*tex, *u, *v, *channel),
        Op::SelectAtMost { lhs, rhs, yes, no } => OpKey::SelectAtMost(*lhs, *rhs, *yes, *no),
        Op::SelectLess { lhs, rhs, yes, no } => OpKey::SelectLess(*lhs, *rhs, *yes, *no),
    }
}

/// Format an `f32` literal safely for WGSL (always has a decimal point or exponent, never NaN/inf).
pub(crate) fn fmt_f32(v: f32) -> String {
    let v = if !v.is_finite() || v == 0.0 { 0.0 } else { v };
    let text = format!("{v:?}");
    if text.contains('.') || text.contains('e') || text.contains('E') {
        text
    } else {
        format!("{text}.0")
    }
}

/// SSA computation graph built by tracing generic [`Num`] functions over [`Sym`].
#[derive(Clone, Default)]
pub struct Graph {
    nodes: Vec<Op>,
    intern: HashMap<OpKey, u32>,
    stats: GraphStats,
}

thread_local! {
    static ACTIVE: RefCell<Graph> = RefCell::new(Graph::default());
}

impl Graph {
    /// Trace `body` into a fresh optimized SSA [`Graph`].
    pub fn trace<T>(body: impl FnOnce() -> T) -> (Self, T) {
        ACTIVE.with(|cell| *cell.borrow_mut() = Graph::default());
        let out = body();
        let graph = ACTIVE.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        (graph, out)
    }

    /// Reference an external WGSL expression (e.g., `"c.x"` or `"u.p[0u].x"`).
    pub fn input(expr: impl Into<String>) -> Sym {
        ACTIVE.with(|cell| cell.borrow_mut().intern_node(Op::Input(expr.into())))
    }

    /// Sample 4 channels from 2D image/AOV slot `tex` (`0=src/a`, `1=aux/b`, `2=depth`, `3=normal`,
    /// `4=velocity`) at normalized UV `(u, v)`.
    pub fn sample_2d(tex: u8, u: Sym, v: Sym) -> [Sym; 4] {
        ACTIVE.with(|cell| {
            let mut graph = cell.borrow_mut();
            std::array::from_fn(|ch| graph.sample_2d_channel(tex, u.0, v.0, ch as u8))
        })
    }

    pub fn stats(&self) -> GraphStats {
        self.stats
    }

    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub(crate) fn node(&self, idx: usize) -> &Op {
        &self.nodes[idx]
    }

    pub(crate) fn push_interned(&mut self, op: Op) -> Sym {
        self.intern_node(op)
    }

    pub(crate) fn inherit_stats(
        &mut self,
        prev: GraphStats,
        egraph_rewrites: usize,
        gauge_hits: usize,
        egraph_nodes: usize,
    ) {
        self.stats = prev;
        self.stats.egraph_rewrites += egraph_rewrites;
        self.stats.gauge_cancellations += gauge_hits;
        self.stats.egraph_nodes = egraph_nodes;
    }

    /// Run bounded E-Graph equality saturation over `roots`, returning an algebraically simplified
    /// equivalent [`Graph`] and remapped root handles.
    pub fn saturate_egraph(
        &self,
        roots: &[Sym],
        limits: crate::egraph::EGraphLimits,
    ) -> (Self, Vec<Sym>) {
        crate::egraph::saturate_ir_graph(self, roots, limits)
    }

    pub(crate) fn live_mask(&self, roots: &[Sym]) -> Vec<bool> {
        let mut live = vec![false; self.nodes.len()];
        let mut stack: Vec<u32> = roots.iter().map(|s| s.0).collect();
        while let Some(id) = stack.pop() {
            let idx = id as usize;
            if live[idx] {
                continue;
            }
            live[idx] = true;
            match &self.nodes[idx] {
                Op::Lit(_) | Op::Input(_) => {}
                Op::Neg(a)
                | Op::Sqrt(a)
                | Op::Abs(a)
                | Op::PowConst(a, _)
                | Op::Exp(a)
                | Op::Ln(a)
                | Op::Log10(a)
                | Op::Sin(a)
                | Op::Cos(a)
                | Op::Tan(a)
                | Op::Floor(a)
                | Op::Fract(a)
                | Op::LinearToSrgb(a)
                | Op::LinearToSrgbExact(a)
                | Op::SrgbToLinear(a)
                | Op::Lut1D { x: a, .. } => stack.push(*a),
                Op::Add(a, b)
                | Op::Sub(a, b)
                | Op::Mul(a, b)
                | Op::Div(a, b)
                | Op::Min(a, b)
                | Op::Max(a, b)
                | Op::Hypot(a, b)
                | Op::Pow(a, b)
                | Op::Atan2(a, b)
                | Op::RemEuclid(a, b)
                | Op::Hash21(a, b)
                | Op::Sample2D { u: a, v: b, .. } => {
                    stack.push(*a);
                    stack.push(*b);
                }
                Op::SelectAtMost { lhs, rhs, yes, no } | Op::SelectLess { lhs, rhs, yes, no } => {
                    stack.push(*lhs);
                    stack.push(*rhs);
                    stack.push(*yes);
                    stack.push(*no);
                }
            }
        }
        live
    }

    fn as_lit(&self, id: u32) -> Option<f32> {
        match self.nodes[id as usize] {
            Op::Lit(v) => Some(v),
            _ => None,
        }
    }

    fn is_non_negative(&self, id: u32) -> bool {
        match &self.nodes[id as usize] {
            Op::Lit(v) => *v >= 0.0,
            Op::Abs(_)
            | Op::Sqrt(_)
            | Op::Hypot(_, _)
            | Op::Exp(_)
            | Op::Fract(_)
            | Op::Hash21(_, _) => true,
            Op::Max(a, b) => self.is_non_negative(*a) || self.is_non_negative(*b),
            Op::Min(a, b) => self.is_non_negative(*a) && self.is_non_negative(*b),
            Op::Add(a, b) | Op::Mul(a, b) | Op::Div(a, b) => {
                self.is_non_negative(*a) && self.is_non_negative(*b)
            }
            Op::PowConst(a, p) => self.is_non_negative(*a) || *p == 2.0,
            Op::Pow(a, _) => self.is_non_negative(*a),
            Op::LinearToSrgb(a) | Op::LinearToSrgbExact(a) | Op::SrgbToLinear(a) => {
                self.is_non_negative(*a)
            }
            Op::Lut1D { .. } => true,
            Op::SelectAtMost { yes, no, .. } | Op::SelectLess { yes, no, .. } => {
                self.is_non_negative(*yes) && self.is_non_negative(*no)
            }
            _ => false,
        }
    }

    fn is_at_most_one(&self, id: u32) -> bool {
        match &self.nodes[id as usize] {
            Op::Lit(v) => *v <= 1.0,
            Op::Min(a, b) => self.is_at_most_one(*a) || self.is_at_most_one(*b),
            Op::Max(a, b) => self.is_at_most_one(*a) && self.is_at_most_one(*b),
            Op::Mul(a, b) => {
                self.is_non_negative(*a)
                    && self.is_at_most_one(*a)
                    && self.is_non_negative(*b)
                    && self.is_at_most_one(*b)
            }
            Op::PowConst(a, p) => *p >= 0.0 && self.is_non_negative(*a) && self.is_at_most_one(*a),
            Op::Pow(a, b) => {
                self.is_non_negative(*a) && self.is_at_most_one(*a) && self.is_non_negative(*b)
            }
            Op::LinearToSrgb(a) | Op::LinearToSrgbExact(a) | Op::SrgbToLinear(a) => {
                self.is_at_most_one(*a)
            }
            Op::Lut1D { .. } => true,
            Op::SelectAtMost { yes, no, .. } | Op::SelectLess { yes, no, .. } => {
                self.is_at_most_one(*yes) && self.is_at_most_one(*no)
            }
            _ => false,
        }
    }

    fn intern_node(&mut self, op: Op) -> Sym {
        let key = op_key(&op);
        if let Some(&existing) = self.intern.get(&key) {
            if !matches!(op, Op::Lit(_) | Op::Input(_)) {
                self.stats.cse_hits += 1;
            }
            return Sym(existing);
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(op);
        self.intern.insert(key, id);
        Sym(id)
    }

    fn lit(&mut self, value: f32) -> Sym {
        self.intern_node(Op::Lit(if value == 0.0 { 0.0 } else { value }))
    }

    fn add(&mut self, a: u32, b: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let (Some(x), Some(y)) = (self.as_lit(a), self.as_lit(b)) {
            let v = x + y;
            if v.is_finite() {
                self.stats.folded_constants += 1;
                return self.lit(v);
            }
        }
        if self.as_lit(a) == Some(0.0) {
            self.stats.algebraic_rewrites += 1;
            return Sym(b);
        }
        if self.as_lit(b) == Some(0.0) {
            self.stats.algebraic_rewrites += 1;
            return Sym(a);
        }
        if matches!(self.nodes[a as usize], Op::Neg(x) if x == b)
            || matches!(self.nodes[b as usize], Op::Neg(x) if x == a)
        {
            self.stats.algebraic_rewrites += 1;
            return self.lit(0.0);
        }
        // Reassociate `(x + c1) + c2 -> x + (c1 + c2)`.
        if let Some(c2) = self.as_lit(b)
            && let Op::Add(l, r) = self.nodes[a as usize]
        {
            if let Some(c1) = self.as_lit(r)
                && (c1 + c2).is_finite()
            {
                self.stats.algebraic_rewrites += 1;
                let c = self.lit(c1 + c2).0;
                return self.add(l, c);
            }
            if let Some(c1) = self.as_lit(l)
                && (c1 + c2).is_finite()
            {
                self.stats.algebraic_rewrites += 1;
                let c = self.lit(c1 + c2).0;
                return self.add(r, c);
            }
        }
        if let Some(c1) = self.as_lit(a)
            && let Op::Add(l, r) = self.nodes[b as usize]
        {
            if let Some(c2) = self.as_lit(r)
                && (c1 + c2).is_finite()
            {
                self.stats.algebraic_rewrites += 1;
                let c = self.lit(c1 + c2).0;
                return self.add(l, c);
            }
            if let Some(c2) = self.as_lit(l)
                && (c1 + c2).is_finite()
            {
                self.stats.algebraic_rewrites += 1;
                let c = self.lit(c1 + c2).0;
                return self.add(r, c);
            }
        }
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        self.intern_node(Op::Add(x, y))
    }

    fn sub(&mut self, a: u32, b: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let (Some(x), Some(y)) = (self.as_lit(a), self.as_lit(b)) {
            let v = x - y;
            if v.is_finite() {
                self.stats.folded_constants += 1;
                return self.lit(v);
            }
        }
        if a == b {
            self.stats.algebraic_rewrites += 1;
            return self.lit(0.0);
        }
        if self.as_lit(b) == Some(0.0) {
            self.stats.algebraic_rewrites += 1;
            return Sym(a);
        }
        if self.as_lit(a) == Some(0.0) {
            self.stats.algebraic_rewrites += 1;
            return self.neg(b);
        }
        self.intern_node(Op::Sub(a, b))
    }

    fn mul(&mut self, a: u32, b: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let (Some(x), Some(y)) = (self.as_lit(a), self.as_lit(b)) {
            let v = x * y;
            if v.is_finite() {
                self.stats.folded_constants += 1;
                return self.lit(v);
            }
        }
        if self.as_lit(a) == Some(0.0) || self.as_lit(b) == Some(0.0) {
            self.stats.algebraic_rewrites += 1;
            return self.lit(0.0);
        }
        if self.as_lit(a) == Some(1.0) {
            self.stats.algebraic_rewrites += 1;
            return Sym(b);
        }
        if self.as_lit(b) == Some(1.0) {
            self.stats.algebraic_rewrites += 1;
            return Sym(a);
        }
        // Cancel `(x / c) * c -> x` for non-zero constant `c`.
        if let Some(c) = self.as_lit(b)
            && c != 0.0
            && let Op::Div(num, den) = self.nodes[a as usize]
            && self.as_lit(den) == Some(c)
        {
            self.stats.algebraic_rewrites += 1;
            return Sym(num);
        }
        if let Some(c) = self.as_lit(a)
            && c != 0.0
            && let Op::Div(num, den) = self.nodes[b as usize]
            && self.as_lit(den) == Some(c)
        {
            self.stats.algebraic_rewrites += 1;
            return Sym(num);
        }
        // Reassociate `(x * c1) * c2 -> x * (c1 * c2)`.
        if let Some(c2) = self.as_lit(b)
            && let Op::Mul(l, r) = self.nodes[a as usize]
        {
            if let Some(c1) = self.as_lit(r)
                && (c1 * c2).is_finite()
            {
                self.stats.algebraic_rewrites += 1;
                let c = self.lit(c1 * c2).0;
                return self.mul(l, c);
            }
            if let Some(c1) = self.as_lit(l)
                && (c1 * c2).is_finite()
            {
                self.stats.algebraic_rewrites += 1;
                let c = self.lit(c1 * c2).0;
                return self.mul(r, c);
            }
        }
        if let Some(c1) = self.as_lit(a)
            && let Op::Mul(l, r) = self.nodes[b as usize]
        {
            if let Some(c2) = self.as_lit(r)
                && (c1 * c2).is_finite()
            {
                self.stats.algebraic_rewrites += 1;
                let c = self.lit(c1 * c2).0;
                return self.mul(l, c);
            }
            if let Some(c2) = self.as_lit(l)
                && (c1 * c2).is_finite()
            {
                self.stats.algebraic_rewrites += 1;
                let c = self.lit(c1 * c2).0;
                return self.mul(r, c);
            }
        }
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        self.intern_node(Op::Mul(x, y))
    }

    fn div(&mut self, a: u32, b: u32) -> Sym {
        self.stats.raw_ops += 1;
        if self.as_lit(b) == Some(0.0) {
            self.stats.folded_constants += 1;
            return self.lit(0.0);
        }
        if let (Some(x), Some(y)) = (self.as_lit(a), self.as_lit(b))
            && y != 0.0
        {
            let v = x / y;
            if v.is_finite() {
                self.stats.folded_constants += 1;
                return self.lit(v);
            }
        }
        if self.as_lit(b) == Some(1.0) {
            self.stats.algebraic_rewrites += 1;
            return Sym(a);
        }
        if self.as_lit(a) == Some(0.0)
            && let Some(y) = self.as_lit(b)
            && y != 0.0
        {
            self.stats.algebraic_rewrites += 1;
            return self.lit(0.0);
        }
        // Cancel `(x * c) / c -> x` for non-zero constant `c`.
        if let Some(c) = self.as_lit(b)
            && c != 0.0
            && let Op::Mul(l, r) = self.nodes[a as usize]
        {
            if self.as_lit(r) == Some(c) {
                self.stats.algebraic_rewrites += 1;
                return Sym(l);
            }
            if self.as_lit(l) == Some(c) {
                self.stats.algebraic_rewrites += 1;
                return Sym(r);
            }
        }
        self.intern_node(Op::Div(a, b))
    }

    fn neg(&mut self, a: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a) {
            self.stats.folded_constants += 1;
            return self.lit(-x);
        }
        if let Op::Neg(inner) = self.nodes[a as usize] {
            self.stats.algebraic_rewrites += 1;
            return Sym(inner);
        }
        self.intern_node(Op::Neg(a))
    }

    fn min(&mut self, a: u32, b: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let (Some(x), Some(y)) = (self.as_lit(a), self.as_lit(b)) {
            self.stats.folded_constants += 1;
            return self.lit(x.min(y));
        }
        if a == b {
            self.stats.algebraic_rewrites += 1;
            return Sym(a);
        }
        if self.as_lit(b) == Some(1.0) && self.is_at_most_one(a) {
            self.stats.algebraic_rewrites += 1;
            return Sym(a);
        }
        if self.as_lit(a) == Some(1.0) && self.is_at_most_one(b) {
            self.stats.algebraic_rewrites += 1;
            return Sym(b);
        }
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        self.intern_node(Op::Min(x, y))
    }

    fn max(&mut self, a: u32, b: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let (Some(x), Some(y)) = (self.as_lit(a), self.as_lit(b)) {
            self.stats.folded_constants += 1;
            return self.lit(x.max(y));
        }
        if a == b {
            self.stats.algebraic_rewrites += 1;
            return Sym(a);
        }
        if self.as_lit(b) == Some(0.0) && self.is_non_negative(a) {
            self.stats.algebraic_rewrites += 1;
            return Sym(a);
        }
        if self.as_lit(a) == Some(0.0) && self.is_non_negative(b) {
            self.stats.algebraic_rewrites += 1;
            return Sym(b);
        }
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        self.intern_node(Op::Max(x, y))
    }

    fn sqrt(&mut self, a: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a)
            && x >= 0.0
        {
            self.stats.folded_constants += 1;
            return self.lit(x.sqrt());
        }
        self.intern_node(Op::Sqrt(a))
    }

    fn abs(&mut self, a: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a) {
            self.stats.folded_constants += 1;
            return self.lit(x.abs());
        }
        if self.is_non_negative(a) {
            self.stats.algebraic_rewrites += 1;
            return Sym(a);
        }
        self.intern_node(Op::Abs(a))
    }

    fn hypot(&mut self, a: u32, b: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let (Some(x), Some(y)) = (self.as_lit(a), self.as_lit(b)) {
            let v = x.hypot(y);
            if v.is_finite() {
                self.stats.folded_constants += 1;
                return self.lit(v);
            }
        }
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        self.intern_node(Op::Hypot(x, y))
    }

    fn pow_const(&mut self, a: u32, p: f32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a) {
            let v = x.powf(p);
            if v.is_finite() {
                self.stats.folded_constants += 1;
                return self.lit(v);
            }
        }
        if p == 0.0 {
            self.stats.algebraic_rewrites += 1;
            return self.lit(1.0);
        }
        if p == 1.0 {
            self.stats.algebraic_rewrites += 1;
            return Sym(a);
        }
        if p == 2.0 {
            self.stats.algebraic_rewrites += 1;
            return self.mul(a, a);
        }
        // Compose nested constant powers `(x^q)^p -> x^(q*p)` for `x >= 0`.
        if let Op::PowConst(inner, q) = self.nodes[a as usize]
            && self.is_non_negative(inner)
        {
            let combined = q * p;
            if combined.is_finite() {
                self.stats.algebraic_rewrites += 1;
                if (combined - 1.0).abs() < 1e-6 {
                    return Sym(inner);
                }
                return self.pow_const(inner, combined);
            }
        }
        self.intern_node(Op::PowConst(a, p))
    }

    fn pow(&mut self, a: u32, b: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(p) = self.as_lit(b) {
            return self.pow_const(a, p);
        }
        self.intern_node(Op::Pow(a, b))
    }

    fn exp(&mut self, a: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a) {
            let v = x.exp();
            if v.is_finite() {
                self.stats.folded_constants += 1;
                return self.lit(v);
            }
        }
        self.intern_node(Op::Exp(a))
    }

    fn ln(&mut self, a: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a)
            && x > 0.0
        {
            let v = x.ln();
            if v.is_finite() {
                self.stats.folded_constants += 1;
                return self.lit(v);
            }
        }
        self.intern_node(Op::Ln(a))
    }

    fn log10(&mut self, a: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a)
            && x > 0.0
        {
            let v = x.log10();
            if v.is_finite() {
                self.stats.folded_constants += 1;
                return self.lit(v);
            }
        }
        self.intern_node(Op::Log10(a))
    }

    fn sin(&mut self, a: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a) {
            self.stats.folded_constants += 1;
            return self.lit(x.sin());
        }
        self.intern_node(Op::Sin(a))
    }

    fn cos(&mut self, a: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a) {
            self.stats.folded_constants += 1;
            return self.lit(x.cos());
        }
        self.intern_node(Op::Cos(a))
    }

    fn tan(&mut self, a: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a) {
            let v = x.tan();
            if v.is_finite() {
                self.stats.folded_constants += 1;
                return self.lit(v);
            }
        }
        self.intern_node(Op::Tan(a))
    }

    fn atan2(&mut self, a: u32, b: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let (Some(y), Some(x)) = (self.as_lit(a), self.as_lit(b)) {
            self.stats.folded_constants += 1;
            return self.lit(y.atan2(x));
        }
        self.intern_node(Op::Atan2(a, b))
    }

    fn floor(&mut self, a: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a) {
            self.stats.folded_constants += 1;
            return self.lit(x.floor());
        }
        self.intern_node(Op::Floor(a))
    }

    fn fract(&mut self, a: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a) {
            self.stats.folded_constants += 1;
            return self.lit(x - x.floor());
        }
        self.intern_node(Op::Fract(a))
    }

    fn rem_euclid(&mut self, a: u32, b: u32) -> Sym {
        self.stats.raw_ops += 1;
        if self.as_lit(b) == Some(0.0) {
            self.stats.folded_constants += 1;
            return self.lit(0.0);
        }
        if let (Some(x), Some(y)) = (self.as_lit(a), self.as_lit(b))
            && y > 0.0
        {
            let v = x.rem_euclid(y);
            if v.is_finite() {
                self.stats.folded_constants += 1;
                return self.lit(v);
            }
        }
        self.intern_node(Op::RemEuclid(a, b))
    }

    fn hash21(&mut self, a: u32, b: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let (Some(x), Some(y)) = (self.as_lit(a), self.as_lit(b)) {
            self.stats.folded_constants += 1;
            return self.lit(crate::hash21_bits(x, y));
        }
        self.intern_node(Op::Hash21(a, b))
    }

    fn linear_to_srgb(&mut self, a: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a) {
            self.stats.folded_constants += 1;
            return self.lit(x.linear_to_srgb());
        }
        // Color-gauge cancellation: linear_to_srgb(srgb_to_linear(x)) == x for x >= 0.
        if let Op::SrgbToLinear(inner) = self.nodes[a as usize]
            && self.is_non_negative(inner)
        {
            self.stats.gauge_cancellations += 1;
            return Sym(inner);
        }
        self.intern_node(Op::LinearToSrgb(a))
    }

    fn linear_to_srgb_exact(&mut self, a: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a) {
            self.stats.folded_constants += 1;
            return self.lit(x.linear_to_srgb());
        }
        self.intern_node(Op::LinearToSrgbExact(a))
    }

    fn srgb_to_linear(&mut self, a: u32) -> Sym {
        self.stats.raw_ops += 1;
        if let Some(x) = self.as_lit(a) {
            self.stats.folded_constants += 1;
            return self.lit(x.srgb_to_linear());
        }
        // Color-gauge cancellation: srgb_to_linear(linear_to_srgb(x)) == x for x >= 0.
        if let Op::LinearToSrgb(inner) = self.nodes[a as usize]
            && self.is_non_negative(inner)
        {
            self.stats.gauge_cancellations += 1;
            return Sym(inner);
        }
        self.intern_node(Op::SrgbToLinear(a))
    }

    fn lut1d(&mut self, x: u32, channel: u8, row: u16) -> Sym {
        self.stats.raw_ops += 1;
        self.intern_node(Op::Lut1D { x, channel, row })
    }

    fn sample_2d_channel(&mut self, tex: u8, u: u32, v: u32, channel: u8) -> Sym {
        self.stats.raw_ops += 1;
        self.intern_node(Op::Sample2D { tex, u, v, channel })
    }

    fn select_at_most(&mut self, lhs: u32, rhs: u32, yes: u32, no: u32) -> Sym {
        self.stats.raw_ops += 1;
        if yes == no {
            self.stats.algebraic_rewrites += 1;
            return Sym(yes);
        }
        if self.as_lit(lhs) == Some(0.0) && self.is_non_negative(rhs) {
            self.stats.algebraic_rewrites += 1;
            return Sym(yes);
        }
        if let (Some(l), Some(r)) = (self.as_lit(lhs), self.as_lit(rhs)) {
            self.stats.folded_constants += 1;
            return Sym(if l <= r { yes } else { no });
        }
        self.intern_node(Op::SelectAtMost { lhs, rhs, yes, no })
    }

    fn select_less(&mut self, lhs: u32, rhs: u32, yes: u32, no: u32) -> Sym {
        self.stats.raw_ops += 1;
        if yes == no {
            self.stats.algebraic_rewrites += 1;
            return Sym(yes);
        }
        if lhs == rhs {
            self.stats.algebraic_rewrites += 1;
            return Sym(no);
        }
        if let (Some(l), Some(r)) = (self.as_lit(lhs), self.as_lit(rhs)) {
            self.stats.folded_constants += 1;
            return Sym(if l < r { yes } else { no });
        }
        self.intern_node(Op::SelectLess { lhs, rhs, yes, no })
    }

    /// Evaluate the SSA graph generically over any [`Num`] (`f32` for CPU execution, `Dual` for
    /// exact forward-mode AD), given callbacks for named inputs and 2D texture/AOV sampling.
    pub fn eval_generic<N: Num>(
        &self,
        roots: &[Sym],
        input: impl Fn(&str) -> N,
        sample: impl Fn(u8, N, N) -> [N; 4],
    ) -> Vec<N> {
        let live = self.live_mask(roots);
        let mut vals = vec![N::lit(0.0); self.nodes.len()];
        let mut sample_cache: HashMap<(u8, u32, u32), [N; 4]> = HashMap::new();
        for (idx, op) in self.nodes.iter().enumerate() {
            if !live[idx] {
                continue;
            }
            vals[idx] = match op {
                Op::Lit(v) => N::lit(*v),
                Op::Input(name) => input(name),
                Op::Add(a, b) => vals[*a as usize] + vals[*b as usize],
                Op::Sub(a, b) => vals[*a as usize] - vals[*b as usize],
                Op::Mul(a, b) => vals[*a as usize] * vals[*b as usize],
                Op::Div(a, b) => vals[*a as usize] / vals[*b as usize],
                Op::Neg(a) => -vals[*a as usize],
                Op::Min(a, b) => vals[*a as usize].min(vals[*b as usize]),
                Op::Max(a, b) => vals[*a as usize].max(vals[*b as usize]),
                Op::Sqrt(a) => vals[*a as usize].sqrt(),
                Op::Abs(a) => vals[*a as usize].abs(),
                Op::Hypot(a, b) => vals[*a as usize].hypot(vals[*b as usize]),
                Op::PowConst(a, p) => vals[*a as usize].pow(*p),
                Op::Pow(a, b) => vals[*a as usize].powf(vals[*b as usize]),
                Op::Exp(a) => vals[*a as usize].exp(),
                Op::Ln(a) => vals[*a as usize].ln(),
                Op::Log10(a) => vals[*a as usize].log10(),
                Op::Sin(a) => vals[*a as usize].sin(),
                Op::Cos(a) => vals[*a as usize].cos(),
                Op::Tan(a) => vals[*a as usize].tan(),
                Op::Atan2(a, b) => vals[*a as usize].atan2(vals[*b as usize]),
                Op::Floor(a) => vals[*a as usize].floor(),
                Op::Fract(a) => vals[*a as usize].fract(),
                Op::RemEuclid(a, b) => vals[*a as usize].rem_euclid(vals[*b as usize]),
                Op::Hash21(a, b) => vals[*a as usize].hash21(vals[*b as usize]),
                Op::LinearToSrgb(a) => vals[*a as usize].linear_to_srgb(),
                Op::LinearToSrgbExact(a) => vals[*a as usize].linear_to_srgb_exact(),
                Op::SrgbToLinear(a) => vals[*a as usize].srgb_to_linear(),
                Op::Lut1D { x, channel, row } => {
                    vals[*x as usize].sample_lut1d(None, *channel as usize, *row)
                }
                Op::Sample2D { tex, u, v, channel } => {
                    let key = (*tex, *u, *v);
                    let px = *sample_cache
                        .entry(key)
                        .or_insert_with(|| sample(*tex, vals[*u as usize], vals[*v as usize]));
                    px[(*channel as usize).min(3)]
                }
                Op::SelectAtMost { lhs, rhs, yes, no } => {
                    let [out] = vals[*lhs as usize].if_at_most(
                        vals[*rhs as usize],
                        || [vals[*yes as usize]],
                        || [vals[*no as usize]],
                    );
                    out
                }
                Op::SelectLess { lhs, rhs, yes, no } => {
                    let [out] = vals[*lhs as usize].if_less(
                        vals[*rhs as usize],
                        || [vals[*yes as usize]],
                        || [vals[*no as usize]],
                    );
                    out
                }
            };
        }
        roots.iter().map(|s| vals[s.0 as usize]).collect()
    }

    /// Compile `roots` into a dense, dead-code-eliminated, zero-allocation CPU bytecode plan
    /// ([`CpuPlan`]) with pre-resolved input slots, pre-indexed sample caches, and a 128-bit
    /// content fingerprint.
    pub(crate) fn compile_cpu_plan(&self, roots: [Sym; 4]) -> CpuPlan {
        let live = self.live_mask(&roots);
        let mut remap = vec![0u32; self.nodes.len()];
        let mut ops = Vec::with_capacity(self.nodes.len());
        let mut sample_map: HashMap<(u8, u32, u32), u16> = HashMap::new();

        for (idx, op) in self.nodes.iter().enumerate() {
            if !live[idx] {
                continue;
            }
            let new_idx = ops.len() as u32;
            remap[idx] = new_idx;
            let cpu_op = match op {
                Op::Lit(v) => CpuOp::Lit(*v),
                Op::Input(name) => CpuOp::Input(InputSlot::parse(name)),
                Op::Add(a, b) => CpuOp::Add(remap[*a as usize], remap[*b as usize]),
                Op::Sub(a, b) => CpuOp::Sub(remap[*a as usize], remap[*b as usize]),
                Op::Mul(a, b) => CpuOp::Mul(remap[*a as usize], remap[*b as usize]),
                Op::Div(a, b) => CpuOp::Div(remap[*a as usize], remap[*b as usize]),
                Op::Neg(a) => CpuOp::Neg(remap[*a as usize]),
                Op::Min(a, b) => CpuOp::Min(remap[*a as usize], remap[*b as usize]),
                Op::Max(a, b) => CpuOp::Max(remap[*a as usize], remap[*b as usize]),
                Op::Sqrt(a) => CpuOp::Sqrt(remap[*a as usize]),
                Op::Abs(a) => CpuOp::Abs(remap[*a as usize]),
                Op::Hypot(a, b) => CpuOp::Hypot(remap[*a as usize], remap[*b as usize]),
                Op::PowConst(a, p) => CpuOp::PowConst(remap[*a as usize], *p),
                Op::Pow(a, b) => CpuOp::Pow(remap[*a as usize], remap[*b as usize]),
                Op::Exp(a) => CpuOp::Exp(remap[*a as usize]),
                Op::Ln(a) => CpuOp::Ln(remap[*a as usize]),
                Op::Log10(a) => CpuOp::Log10(remap[*a as usize]),
                Op::Sin(a) => CpuOp::Sin(remap[*a as usize]),
                Op::Cos(a) => CpuOp::Cos(remap[*a as usize]),
                Op::Tan(a) => CpuOp::Tan(remap[*a as usize]),
                Op::Atan2(a, b) => CpuOp::Atan2(remap[*a as usize], remap[*b as usize]),
                Op::Floor(a) => CpuOp::Floor(remap[*a as usize]),
                Op::Fract(a) => CpuOp::Fract(remap[*a as usize]),
                Op::RemEuclid(a, b) => CpuOp::RemEuclid(remap[*a as usize], remap[*b as usize]),
                Op::Hash21(a, b) => CpuOp::Hash21(remap[*a as usize], remap[*b as usize]),
                Op::LinearToSrgb(a) | Op::LinearToSrgbExact(a) => {
                    CpuOp::LinearToSrgb(remap[*a as usize])
                }
                Op::SrgbToLinear(a) => CpuOp::SrgbToLinear(remap[*a as usize]),
                Op::Lut1D { x, .. } => CpuOp::ClampUnit(remap[*x as usize]),
                Op::Sample2D { tex, u, v, channel } => {
                    let ru = remap[*u as usize];
                    let rv = remap[*v as usize];
                    let key = (*tex, ru, rv);
                    let next_slot = u16::try_from(sample_map.len()).unwrap_or(u16::MAX);
                    let slot = *sample_map.entry(key).or_insert(next_slot);
                    CpuOp::Sample2D {
                        tex: *tex,
                        u: ru,
                        v: rv,
                        channel: (*channel).min(3),
                        slot,
                    }
                }
                Op::SelectAtMost { lhs, rhs, yes, no } => CpuOp::SelectAtMost {
                    lhs: remap[*lhs as usize],
                    rhs: remap[*rhs as usize],
                    yes: remap[*yes as usize],
                    no: remap[*no as usize],
                },
                Op::SelectLess { lhs, rhs, yes, no } => CpuOp::SelectLess {
                    lhs: remap[*lhs as usize],
                    rhs: remap[*rhs as usize],
                    yes: remap[*yes as usize],
                    no: remap[*no as usize],
                },
            };
            ops.push(cpu_op);
        }

        let roots = [
            remap[roots[0].0 as usize],
            remap[roots[1].0 as usize],
            remap[roots[2].0 as usize],
            remap[roots[3].0 as usize],
        ];
        let fingerprint = fingerprint_cpu_plan(&ops, roots);
        CpuPlan {
            ops,
            sample_slots: sample_map.len().min(u16::MAX as usize),
            roots,
            fingerprint,
        }
    }

    /// Emit dead-code-eliminated WGSL statements computing `roots`, returning `(body, root_exprs, stats)`.
    /// Expects `kpow`, `lin_to_srgb`, and `srgb_to_lin` helpers in scope (plus `sample_lut1d_{r,g,b}`
    /// when any `ToneLut1D` op is present, and `sample_2d_{src,aux,depth,normal,velocity,ids,third}` when
    /// `Sample2D` ops are present).
    pub fn emit_wgsl_body(&self, roots: &[Sym], indent: &str) -> (String, Vec<String>, GraphStats) {
        let live = self.live_mask(roots);

        let atom = |id: u32| -> String {
            match &self.nodes[id as usize] {
                Op::Lit(v) => fmt_f32(*v),
                Op::Input(name) => name.clone(),
                _ => format!("s{id}"),
            }
        };

        let mut body = String::new();
        let mut live_nodes = 0usize;
        let mut sample_vars: HashMap<(u8, u32, u32), String> = HashMap::new();
        for (idx, op) in self.nodes.iter().enumerate() {
            if !live[idx] {
                continue;
            }
            let expr = match op {
                Op::Lit(_) | Op::Input(_) => continue,
                Op::Add(a, b) => format!("{} + {}", atom(*a), atom(*b)),
                Op::Sub(a, b) => format!("{} - {}", atom(*a), atom(*b)),
                Op::Mul(a, b) => format!("{} * {}", atom(*a), atom(*b)),
                Op::Div(a, b) => format!("{} / {}", atom(*a), atom(*b)),
                Op::Neg(a) => format!("-({})", atom(*a)),
                Op::Min(a, b) => format!("min({}, {})", atom(*a), atom(*b)),
                Op::Max(a, b) => format!("max({}, {})", atom(*a), atom(*b)),
                Op::Sqrt(a) => format!("sqrt({})", atom(*a)),
                Op::Abs(a) => format!("abs({})", atom(*a)),
                Op::Hypot(a, b) => format!("length(vec2({}, {}))", atom(*a), atom(*b)),
                Op::PowConst(a, p) => format!("kpow({}, {})", atom(*a), fmt_f32(*p)),
                Op::Pow(a, b) => format!("kpow({}, {})", atom(*a), atom(*b)),
                Op::Exp(a) => format!("exp({})", atom(*a)),
                Op::Ln(a) => format!("log({})", atom(*a)),
                Op::Log10(a) => {
                    format!(
                        "log2({}) * {}",
                        atom(*a),
                        fmt_f32(std::f32::consts::LOG10_2)
                    )
                }
                Op::Sin(a) => format!("sin({})", atom(*a)),
                Op::Cos(a) => format!("cos({})", atom(*a)),
                Op::Tan(a) => format!("tan({})", atom(*a)),
                Op::Atan2(a, b) => format!("atan2({}, {})", atom(*a), atom(*b)),
                Op::Floor(a) => format!("floor({})", atom(*a)),
                Op::Fract(a) => format!("fract({})", atom(*a)),
                Op::RemEuclid(a, b) => {
                    let (sa, sb) = (atom(*a), atom(*b));
                    format!("{sa} - {sb} * floor({sa} / {sb})")
                }
                Op::Hash21(a, b) => format!("khash21({}, {})", atom(*a), atom(*b)),
                Op::LinearToSrgb(a) | Op::LinearToSrgbExact(a) => {
                    format!("lin_to_srgb({})", atom(*a))
                }
                Op::SrgbToLinear(a) => format!("srgb_to_lin({})", atom(*a)),
                Op::Lut1D { x, channel, row } => {
                    let suffix = match channel {
                        0 => "r",
                        1 => "g",
                        _ => "b",
                    };
                    format!("sample_lut1d_{suffix}({}, {row})", atom(*x))
                }
                Op::Sample2D { tex, u, v, channel } => {
                    let key = (*tex, *u, *v);
                    let tex_var = if let Some(existing) = sample_vars.get(&key) {
                        existing.clone()
                    } else {
                        let name = format!("t{}", sample_vars.len());
                        let helper = match tex {
                            0 => "sample_2d_src",
                            1 => "sample_2d_aux",
                            2 => "sample_2d_depth",
                            3 => "sample_2d_normal",
                            4 => "sample_2d_velocity",
                            5 => "sample_2d_ids",
                            _ => "sample_2d_third",
                        };
                        body.push_str(indent);
                        body.push_str(&format!(
                            "let {name}: vec4<f32> = {helper}({}, {});\n",
                            atom(*u),
                            atom(*v)
                        ));
                        sample_vars.insert(key, name.clone());
                        name
                    };
                    let comp = match channel {
                        0 => "x",
                        1 => "y",
                        2 => "z",
                        _ => "w",
                    };
                    format!("{tex_var}.{comp}")
                }
                Op::SelectAtMost { lhs, rhs, yes, no } => format!(
                    "select({}, {}, {} <= {})",
                    atom(*no),
                    atom(*yes),
                    atom(*lhs),
                    atom(*rhs)
                ),
                Op::SelectLess { lhs, rhs, yes, no } => format!(
                    "select({}, {}, {} < {})",
                    atom(*no),
                    atom(*yes),
                    atom(*lhs),
                    atom(*rhs)
                ),
            };
            live_nodes += 1;
            body.push_str(indent);
            body.push_str(&format!("let s{idx}: f32 = {expr};\n"));
        }
        let root_exprs = roots.iter().map(|s| atom(s.0)).collect();
        let mut stats = self.stats;
        stats.live_nodes = live_nodes;
        (body, root_exprs, stats)
    }
}

/// Pre-resolved input operand for zero-allocation CPU bytecode evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum InputSlot {
    Color(u8),
    Px(u8),
    Size(u8),
    Uv(u8),
    WorldPos(u8),
    SurfaceNormal(u8),
    ViewDir(u8),
    Roughness,
    Metallic,
    Curvature,
    PtInfo(u8),
    Uniform { slot: u16, comp: u8 },
    Zero,
}

impl InputSlot {
    fn parse(name: &str) -> Self {
        match name {
            "c.x" => Self::Color(0),
            "c.y" => Self::Color(1),
            "c.z" => Self::Color(2),
            "c.w" => Self::Color(3),
            "px.x" => Self::Px(0),
            "px.y" => Self::Px(1),
            "sz.x" => Self::Size(0),
            "sz.y" => Self::Size(1),
            "uv.x" => Self::Uv(0),
            "uv.y" => Self::Uv(1),
            "wp.x" => Self::WorldPos(0),
            "wp.y" => Self::WorldPos(1),
            "wp.z" => Self::WorldPos(2),
            "wn.x" => Self::SurfaceNormal(0),
            "wn.y" => Self::SurfaceNormal(1),
            "wn.z" => Self::SurfaceNormal(2),
            "vd.x" => Self::ViewDir(0),
            "vd.y" => Self::ViewDir(1),
            "vd.z" => Self::ViewDir(2),
            "mat.x" => Self::Roughness,
            "mat.y" => Self::Metallic,
            "mat.z" => Self::Curvature,
            "pt.x" => Self::PtInfo(0),
            "pt.y" => Self::PtInfo(1),
            _ => {
                if let Some(rest) = name.strip_prefix("u.p[")
                    && let Some((slot_str, tail)) = rest.split_once("u].")
                    && let Ok(slot) = slot_str.parse::<u16>()
                {
                    let comp = match tail {
                        "x" => 0,
                        "y" => 1,
                        "z" => 2,
                        "w" => 3,
                        _ => return Self::Zero,
                    };
                    return Self::Uniform { slot, comp };
                }
                Self::Zero
            }
        }
    }

    #[inline(always)]
    fn eval(self, input: &CpuPixelInput, packed: &[[f32; 4]]) -> f32 {
        match self {
            Self::Color(c) => input.src_px[c as usize],
            Self::Px(c) => input.px[c as usize],
            Self::Size(c) => input.size[c as usize],
            Self::Uv(c) => input.uv[c as usize],
            Self::WorldPos(c) => input.world_pos[c as usize],
            Self::SurfaceNormal(c) => input.surface_normal[c as usize],
            Self::ViewDir(c) => input.view_dir[c as usize],
            Self::Roughness => input.roughness,
            Self::Metallic => input.metallic,
            Self::Curvature => input.curvature,
            Self::PtInfo(c) => input.pt_info[c as usize],
            Self::Uniform { slot, comp } => {
                packed.get(slot as usize).map_or(0.0, |v| v[comp as usize])
            }
            Self::Zero => 0.0,
        }
    }
}

/// Dense, dead-code-eliminated CPU bytecode instruction.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CpuOp {
    Lit(f32),
    Input(InputSlot),
    Add(u32, u32),
    Sub(u32, u32),
    Mul(u32, u32),
    Div(u32, u32),
    Neg(u32),
    Min(u32, u32),
    Max(u32, u32),
    Sqrt(u32),
    Abs(u32),
    Hypot(u32, u32),
    PowConst(u32, f32),
    Pow(u32, u32),
    Exp(u32),
    Ln(u32),
    Log10(u32),
    Sin(u32),
    Cos(u32),
    Tan(u32),
    Atan2(u32, u32),
    Floor(u32),
    Fract(u32),
    RemEuclid(u32, u32),
    Hash21(u32, u32),
    LinearToSrgb(u32),
    SrgbToLinear(u32),
    ClampUnit(u32),
    Sample2D {
        tex: u8,
        u: u32,
        v: u32,
        channel: u8,
        slot: u16,
    },
    SelectAtMost {
        lhs: u32,
        rhs: u32,
        yes: u32,
        no: u32,
    },
    SelectLess {
        lhs: u32,
        rhs: u32,
        yes: u32,
        no: u32,
    },
}

/// Per-pixel or per-surface-point input payload passed to [`CpuPlan::eval_f32`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CpuPixelInput {
    pub(crate) src_px: [f32; 4],
    pub(crate) px: [f32; 2],
    pub(crate) size: [f32; 2],
    pub(crate) uv: [f32; 2],
    pub(crate) world_pos: [f32; 3],
    pub(crate) surface_normal: [f32; 3],
    pub(crate) view_dir: [f32; 3],
    pub(crate) roughness: f32,
    pub(crate) metallic: f32,
    pub(crate) curvature: f32,
    pub(crate) pt_info: [f32; 2],
}

/// Reusable per-thread scratch workspace for zero-allocation CPU kernel execution.
#[derive(Clone, Debug, Default)]
pub struct CpuScratch {
    vals: Vec<f32>,
    sample_epoch: Vec<u32>,
    samples: Vec<[f32; 4]>,
    epoch: u32,
}

impl CpuScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Pre-compacted, zero-allocation CPU bytecode plan built once at [`crate::program::CompiledProgram`]
/// compile time, together with a 128-bit content fingerprint for collision-free GPU pipeline caching.
#[derive(Clone, Debug)]
pub(crate) struct CpuPlan {
    ops: Vec<CpuOp>,
    sample_slots: usize,
    roots: [u32; 4],
    fingerprint: (u64, u64),
}

impl CpuPlan {
    #[inline]
    pub(crate) fn fingerprint(&self) -> (u64, u64) {
        self.fingerprint
    }

    #[inline(always)]
    pub(crate) fn eval_f32(
        &self,
        scratch: &mut CpuScratch,
        input: &CpuPixelInput,
        packed: &[[f32; 4]],
        mut sample: impl FnMut(u8, f32, f32) -> [f32; 4],
    ) -> [f32; 4] {
        if scratch.vals.len() < self.ops.len() {
            scratch.vals.resize(self.ops.len(), 0.0);
        }
        if scratch.samples.len() < self.sample_slots {
            scratch.samples.resize(self.sample_slots, [0.0; 4]);
            scratch.sample_epoch.resize(self.sample_slots, 0);
        }
        scratch.epoch = scratch.epoch.wrapping_add(1);
        if scratch.epoch == 0 {
            scratch.sample_epoch.fill(0);
            scratch.epoch = 1;
        }
        let epoch = scratch.epoch;
        let vals = &mut scratch.vals;

        for (idx, op) in self.ops.iter().enumerate() {
            vals[idx] = match *op {
                CpuOp::Lit(v) => v,
                CpuOp::Input(slot) => slot.eval(input, packed),
                CpuOp::Add(a, b) => vals[a as usize] + vals[b as usize],
                CpuOp::Sub(a, b) => vals[a as usize] - vals[b as usize],
                CpuOp::Mul(a, b) => vals[a as usize] * vals[b as usize],
                CpuOp::Div(a, b) => vals[a as usize] / vals[b as usize],
                CpuOp::Neg(a) => -vals[a as usize],
                CpuOp::Min(a, b) => vals[a as usize].min(vals[b as usize]),
                CpuOp::Max(a, b) => vals[a as usize].max(vals[b as usize]),
                CpuOp::Sqrt(a) => vals[a as usize].sqrt(),
                CpuOp::Abs(a) => vals[a as usize].abs(),
                CpuOp::Hypot(a, b) => vals[a as usize].hypot(vals[b as usize]),
                CpuOp::PowConst(a, p) => vals[a as usize].powf(p),
                CpuOp::Pow(a, b) => vals[a as usize].powf(vals[b as usize]),
                CpuOp::Exp(a) => vals[a as usize].exp(),
                CpuOp::Ln(a) => vals[a as usize].ln(),
                CpuOp::Log10(a) => vals[a as usize].log10(),
                CpuOp::Sin(a) => vals[a as usize].sin(),
                CpuOp::Cos(a) => vals[a as usize].cos(),
                CpuOp::Tan(a) => vals[a as usize].tan(),
                CpuOp::Atan2(a, b) => vals[a as usize].atan2(vals[b as usize]),
                CpuOp::Floor(a) => vals[a as usize].floor(),
                CpuOp::Fract(a) => {
                    let v = vals[a as usize];
                    v - v.floor()
                }
                CpuOp::RemEuclid(a, b) => vals[a as usize].rem_euclid(vals[b as usize]),
                CpuOp::Hash21(a, b) => crate::hash21_bits(vals[a as usize], vals[b as usize]),
                CpuOp::LinearToSrgb(a) => vals[a as usize].linear_to_srgb(),
                CpuOp::SrgbToLinear(a) => vals[a as usize].srgb_to_linear(),
                CpuOp::ClampUnit(a) => vals[a as usize].clamp(0.0, 1.0),
                CpuOp::Sample2D {
                    tex,
                    u,
                    v,
                    channel,
                    slot,
                } => {
                    let s = slot as usize;
                    let fetched =
                        if s < scratch.sample_epoch.len() && scratch.sample_epoch[s] == epoch {
                            scratch.samples[s]
                        } else {
                            let px_s = sample(tex, vals[u as usize], vals[v as usize]);
                            if s < scratch.sample_epoch.len() {
                                scratch.samples[s] = px_s;
                                scratch.sample_epoch[s] = epoch;
                            }
                            px_s
                        };
                    fetched[channel as usize]
                }
                CpuOp::SelectAtMost { lhs, rhs, yes, no } => {
                    if vals[lhs as usize] <= vals[rhs as usize] {
                        vals[yes as usize]
                    } else {
                        vals[no as usize]
                    }
                }
                CpuOp::SelectLess { lhs, rhs, yes, no } => {
                    if vals[lhs as usize] < vals[rhs as usize] {
                        vals[yes as usize]
                    } else {
                        vals[no as usize]
                    }
                }
            };
        }

        [
            vals[self.roots[0] as usize],
            vals[self.roots[1] as usize],
            vals[self.roots[2] as usize],
            vals[self.roots[3] as usize],
        ]
    }
}

fn fingerprint_cpu_plan(ops: &[CpuOp], roots: [u32; 4]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let mut mix = |v: u64| {
        h1 ^= v;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.wrapping_add(v.rotate_left(17));
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    };
    mix(ops.len() as u64);
    for r in roots {
        mix(u64::from(r));
    }
    for op in ops {
        match *op {
            CpuOp::Lit(v) => {
                mix(1);
                mix(u64::from(canon_bits(v)));
            }
            CpuOp::Input(slot) => {
                mix(2);
                match slot {
                    InputSlot::Color(c) => mix((1u64 << 24) | u64::from(c)),
                    InputSlot::Px(c) => mix((2u64 << 24) | u64::from(c)),
                    InputSlot::Size(c) => mix((3u64 << 24) | u64::from(c)),
                    InputSlot::Uv(c) => mix((4u64 << 24) | u64::from(c)),
                    InputSlot::Uniform { slot, comp } => {
                        mix((5u64 << 24) | (u64::from(slot) << 8) | u64::from(comp))
                    }
                    InputSlot::Zero => mix(6u64 << 24),
                    InputSlot::WorldPos(c) => mix((7u64 << 24) | u64::from(c)),
                    InputSlot::SurfaceNormal(c) => mix((8u64 << 24) | u64::from(c)),
                    InputSlot::ViewDir(c) => mix((9u64 << 24) | u64::from(c)),
                    InputSlot::Roughness => mix(10u64 << 24),
                    InputSlot::Metallic => mix(11u64 << 24),
                    InputSlot::Curvature => mix(12u64 << 24),
                    InputSlot::PtInfo(c) => mix((13u64 << 24) | (c as u64)),
                }
            }
            CpuOp::Add(a, b) => {
                mix(3);
                mix((u64::from(a) << 32) | u64::from(b));
            }
            CpuOp::Sub(a, b) => {
                mix(4);
                mix((u64::from(a) << 32) | u64::from(b));
            }
            CpuOp::Mul(a, b) => {
                mix(5);
                mix((u64::from(a) << 32) | u64::from(b));
            }
            CpuOp::Div(a, b) => {
                mix(6);
                mix((u64::from(a) << 32) | u64::from(b));
            }
            CpuOp::Neg(a) => {
                mix(7);
                mix(u64::from(a));
            }
            CpuOp::Min(a, b) => {
                mix(8);
                mix((u64::from(a) << 32) | u64::from(b));
            }
            CpuOp::Max(a, b) => {
                mix(9);
                mix((u64::from(a) << 32) | u64::from(b));
            }
            CpuOp::Sqrt(a) => {
                mix(10);
                mix(u64::from(a));
            }
            CpuOp::Abs(a) => {
                mix(11);
                mix(u64::from(a));
            }
            CpuOp::Hypot(a, b) => {
                mix(12);
                mix((u64::from(a) << 32) | u64::from(b));
            }
            CpuOp::PowConst(a, p) => {
                mix(13);
                mix((u64::from(a) << 32) | u64::from(canon_bits(p)));
            }
            CpuOp::Pow(a, b) => {
                mix(14);
                mix((u64::from(a) << 32) | u64::from(b));
            }
            CpuOp::Exp(a) => {
                mix(15);
                mix(u64::from(a));
            }
            CpuOp::Ln(a) => {
                mix(16);
                mix(u64::from(a));
            }
            CpuOp::Log10(a) => {
                mix(17);
                mix(u64::from(a));
            }
            CpuOp::Sin(a) => {
                mix(18);
                mix(u64::from(a));
            }
            CpuOp::Cos(a) => {
                mix(19);
                mix(u64::from(a));
            }
            CpuOp::Tan(a) => {
                mix(20);
                mix(u64::from(a));
            }
            CpuOp::Atan2(a, b) => {
                mix(21);
                mix((u64::from(a) << 32) | u64::from(b));
            }
            CpuOp::Floor(a) => {
                mix(22);
                mix(u64::from(a));
            }
            CpuOp::Fract(a) => {
                mix(23);
                mix(u64::from(a));
            }
            CpuOp::RemEuclid(a, b) => {
                mix(24);
                mix((u64::from(a) << 32) | u64::from(b));
            }
            CpuOp::Hash21(a, b) => {
                mix(25);
                mix((u64::from(a) << 32) | u64::from(b));
            }
            CpuOp::LinearToSrgb(a) => {
                mix(26);
                mix(u64::from(a));
            }
            CpuOp::SrgbToLinear(a) => {
                mix(27);
                mix(u64::from(a));
            }
            CpuOp::ClampUnit(a) => {
                mix(28);
                mix(u64::from(a));
            }
            CpuOp::Sample2D {
                tex,
                u,
                v,
                channel,
                slot,
            } => {
                mix(29);
                mix((u64::from(tex) << 40) | (u64::from(channel) << 32) | u64::from(slot));
                mix((u64::from(u) << 32) | u64::from(v));
            }
            CpuOp::SelectAtMost { lhs, rhs, yes, no } => {
                mix(30);
                mix((u64::from(lhs) << 32) | u64::from(rhs));
                mix((u64::from(yes) << 32) | u64::from(no));
            }
            CpuOp::SelectLess { lhs, rhs, yes, no } => {
                mix(31);
                mix((u64::from(lhs) << 32) | u64::from(rhs));
                mix((u64::from(yes) << 32) | u64::from(no));
            }
        }
    }
    (h1, h2)
}

impl Add for Sym {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().add(self.0, rhs.0))
    }
}

impl Sub for Sym {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().sub(self.0, rhs.0))
    }
}

impl Mul for Sym {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().mul(self.0, rhs.0))
    }
}

impl Div for Sym {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().div(self.0, rhs.0))
    }
}

impl Neg for Sym {
    type Output = Self;
    fn neg(self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().neg(self.0))
    }
}

impl Num for Sym {
    fn lit(value: f32) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().lit(value))
    }
    fn min(self, other: Self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().min(self.0, other.0))
    }
    fn max(self, other: Self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().max(self.0, other.0))
    }
    fn sqrt(self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().sqrt(self.0))
    }
    fn abs(self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().abs(self.0))
    }
    fn hypot(self, other: Self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().hypot(self.0, other.0))
    }
    fn pow(self, power: f32) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().pow_const(self.0, power))
    }
    fn powf(self, power: Self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().pow(self.0, power.0))
    }
    fn exp(self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().exp(self.0))
    }
    fn ln(self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().ln(self.0))
    }
    fn log10(self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().log10(self.0))
    }
    fn sin(self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().sin(self.0))
    }
    fn cos(self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().cos(self.0))
    }
    fn tan(self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().tan(self.0))
    }
    fn atan2(self, x: Self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().atan2(self.0, x.0))
    }
    fn floor(self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().floor(self.0))
    }
    fn fract(self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().fract(self.0))
    }
    fn rem_euclid(self, by: Self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().rem_euclid(self.0, by.0))
    }
    fn hash21(self, y: Self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().hash21(self.0, y.0))
    }
    fn linear_to_srgb(self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().linear_to_srgb(self.0))
    }
    fn linear_to_srgb_exact(self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().linear_to_srgb_exact(self.0))
    }
    fn srgb_to_linear(self) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().srgb_to_linear(self.0))
    }
    fn if_at_most<const N: usize>(
        self,
        limit: Self,
        yes: impl FnOnce() -> [Self; N],
        no: impl FnOnce() -> [Self; N],
    ) -> [Self; N] {
        let (yes, no) = (yes(), no());
        ACTIVE.with(|cell| {
            let mut graph = cell.borrow_mut();
            std::array::from_fn(|at| graph.select_at_most(self.0, limit.0, yes[at].0, no[at].0))
        })
    }
    fn if_less<const N: usize>(
        self,
        limit: Self,
        yes: impl FnOnce() -> [Self; N],
        no: impl FnOnce() -> [Self; N],
    ) -> [Self; N] {
        let (yes, no) = (yes(), no());
        ACTIVE.with(|cell| {
            let mut graph = cell.borrow_mut();
            std::array::from_fn(|at| graph.select_less(self.0, limit.0, yes[at].0, no[at].0))
        })
    }
    fn sample_lut1d(
        self,
        _lut: Option<&crate::egraph::ToneLut1D>,
        channel: usize,
        row: u16,
    ) -> Self {
        ACTIVE.with(|cell| cell.borrow_mut().lut1d(self.0, channel as u8, row))
    }
}
