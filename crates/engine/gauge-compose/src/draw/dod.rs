//! Global Domain-of-Definition (DoD) / Region-of-Interest (RoI) spatial lattice algebra.
//!
//! Models pixel domains as elements of the bounded axis-aligned integer box lattice
//! `(\mathcal{R}, \cap, \cup)` in `\mathbb{Z}^2`, with bottom element [`PixelBox::EMPTY`] and
//! top element `frame = [0, W) \times [0, H)`:
//!
//! - **Forward DoD pass**: `\mathrm{DoD}(f(A)) = \mathcal{F}_f(\mathrm{DoD}(A))`
//! - **Backward Pull RoI pass**:
//!   `\mathrm{RoI}(n) = \mathrm{DoD}(n) \cap \bigcup_{c \in \mathrm{out}(n)} \mathcal{B}_{n \to c}(\mathrm{RoI}(c))`
//!
//! **Core invariant**: Any operation that breaks transparency preservation (`f(0) != 0`, e.g.
//! `invert`, `noise`, `grain`, `reverse` trackmatte, non-zero offset color operations, inverted
//! alpha masks, matte views) or depends on global frame coordinates/histograms is conservatively
//! promoted to `FullFrame`, guaranteeing zero RoI clipping artifacts across every clip and effect
//! combination.

use gauge_draw::Landing;
use gauge_geom::{Affine, Rect};
use gauge_gpu::{MaskCombine, MaskGeom, MaskSpec};
use gauge_raster::EwaFootprint;

/// Half-open axis-aligned integer pixel rectangle `[x0, x1) × [y0, y1)` in `\mathbb{Z}^2`.
///
/// Any box with `x0 >= x1 || y0 >= y1` represents the empty lattice element `\bot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct PixelBox {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

impl PixelBox {
    /// Bottom lattice element `\bot` (empty pixel domain).
    pub const EMPTY: Self = Self {
        x0: 0,
        y0: 0,
        x1: 0,
        y1: 0,
    };

    /// Full frame `[0, w) × [0, h)`.
    #[inline]
    pub const fn from_size(w: u32, h: u32) -> Self {
        if w == 0 || h == 0 {
            Self::EMPTY
        } else {
            Self {
                x0: 0,
                y0: 0,
                x1: w as i32,
                y1: h as i32,
            }
        }
    }

    /// Construct a box, canonicalizing empty intervals to [`Self::EMPTY`].
    #[inline]
    pub const fn new(x0: i32, y0: i32, x1: i32, y1: i32) -> Self {
        if x0 >= x1 || y0 >= y1 {
            Self::EMPTY
        } else {
            Self { x0, y0, x1, y1 }
        }
    }

    /// Conservative integer pixel box enclosing a floating-point [`Rect`] (floor min, ceil max).
    pub fn from_rect_ceil(rect: Rect) -> Self {
        if !rect.x.is_finite()
            || !rect.y.is_finite()
            || !rect.w.is_finite()
            || !rect.h.is_finite()
            || rect.w <= 0.0
            || rect.h <= 0.0
        {
            return Self::EMPTY;
        }
        let x0 = rect
            .x
            .floor()
            .clamp(i32::MIN as f64 / 2.0, i32::MAX as f64 / 2.0) as i32;
        let y0 = rect
            .y
            .floor()
            .clamp(i32::MIN as f64 / 2.0, i32::MAX as f64 / 2.0) as i32;
        let x1 = rect
            .right()
            .ceil()
            .clamp(i32::MIN as f64 / 2.0, i32::MAX as f64 / 2.0) as i32;
        let y1 = rect
            .bottom()
            .ceil()
            .clamp(i32::MIN as f64 / 2.0, i32::MAX as f64 / 2.0) as i32;
        Self::new(x0, y0, x1, y1)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1
    }

    #[inline]
    pub const fn width(self) -> u32 {
        if self.is_empty() {
            0
        } else {
            (self.x1 - self.x0) as u32
        }
    }

    #[inline]
    pub const fn height(self) -> u32 {
        if self.is_empty() {
            0
        } else {
            (self.y1 - self.y0) as u32
        }
    }

    #[inline]
    pub const fn area(self) -> u64 {
        self.width() as u64 * self.height() as u64
    }

    /// Lattice meet (`\cap`): exact intersection of two pixel boxes.
    #[inline]
    pub fn intersect(self, other: Self) -> Self {
        if self.is_empty() || other.is_empty() {
            return Self::EMPTY;
        }
        Self::new(
            self.x0.max(other.x0),
            self.y0.max(other.y0),
            self.x1.min(other.x1),
            self.y1.min(other.y1),
        )
    }

    /// Lattice join (`\cup`): tight bounding box of the union of two pixel boxes.
    #[inline]
    pub fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Self::new(
            self.x0.min(other.x0),
            self.y0.min(other.y0),
            self.x1.max(other.x1),
            self.y1.max(other.y1),
        )
    }

    /// Minkowski sum `B \oplus [-rx, rx] \times [-ry, ry]`.
    #[inline]
    pub fn dilate(self, rx: i32, ry: i32) -> Self {
        if self.is_empty() {
            return Self::EMPTY;
        }
        let rx = rx.max(0);
        let ry = ry.max(0);
        Self::new(
            self.x0.saturating_sub(rx),
            self.y0.saturating_sub(ry),
            self.x1.saturating_add(rx),
            self.y1.saturating_add(ry),
        )
    }

    /// Clamp `self` to lie within `bounds` (`self \cap bounds`).
    #[inline]
    pub fn clamp_to(self, bounds: Self) -> Self {
        self.intersect(bounds)
    }

    /// Expand outward to integer multiples of `step` (`step >= 1`), clamped to `bounds`.
    pub fn align_to_grid(self, step: i32, bounds: Self) -> Self {
        if self.is_empty() || step <= 1 {
            return self.clamp_to(bounds);
        }
        let x0 = self.x0.div_euclid(step) * step;
        let y0 = self.y0.div_euclid(step) * step;
        let x1 = (self.x1 + step - 1).div_euclid(step) * step;
        let y1 = (self.y1 + step - 1).div_euclid(step) * step;
        Self::new(x0, y0, x1, y1).clamp_to(bounds)
    }

    #[inline]
    pub fn to_rect(self) -> Rect {
        Rect::new(
            f64::from(self.x0),
            f64::from(self.y0),
            f64::from(self.width()),
            f64::from(self.height()),
        )
    }
}

/// Forward affine image of `b`: `\mathrm{AABB}(M(B))`.
pub(super) fn affine_forward_box(m: &Affine, b: PixelBox) -> PixelBox {
    if b.is_empty() {
        return PixelBox::EMPTY;
    }
    PixelBox::from_rect_ceil(m.bounds(&b.to_rect()))
}

/// Backward pull of `r` through affine `m` (`src -> dst`): `\mathrm{AABB}(M^{-1}(R))` dilated by
/// `pad` pixels for bilinear/AA filter support, or `fallback` when `m` is singular.
pub(super) fn affine_backward_box(
    m: &Affine,
    r: PixelBox,
    fallback: PixelBox,
    pad: i32,
) -> PixelBox {
    if r.is_empty() {
        return PixelBox::EMPTY;
    }
    let Some(inv) = m.inverse() else {
        return fallback;
    };
    PixelBox::from_rect_ceil(inv.bounds(&r.to_rect())).dilate(pad, pad)
}

/// Forward projective image of `b` through a `3×3` homography `H`: `\mathrm{AABB}(H(B))`.
/// Conservatively returns `fallback` if any corner crosses or approaches the horizon (`w <= 1e-5`).
#[cfg(test)]
fn homography_forward_box(h: &[[f64; 3]; 3], b: PixelBox, fallback: PixelBox) -> PixelBox {
    if b.is_empty() {
        return PixelBox::EMPTY;
    }
    let corners = [
        (f64::from(b.x0), f64::from(b.y0)),
        (f64::from(b.x1), f64::from(b.y0)),
        (f64::from(b.x0), f64::from(b.y1)),
        (f64::from(b.x1), f64::from(b.y1)),
    ];
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (x, y) in corners {
        let w = h[2][0] * x + h[2][1] * y + h[2][2];
        if !w.is_finite() || w <= 1e-5 {
            return fallback;
        }
        let u = (h[0][0] * x + h[0][1] * y + h[0][2]) / w;
        let v = (h[1][0] * x + h[1][1] * y + h[1][2]) / w;
        if !u.is_finite() || !v.is_finite() {
            return fallback;
        }
        min_x = min_x.min(u);
        min_y = min_y.min(v);
        max_x = max_x.max(u);
        max_y = max_y.max(v);
    }
    PixelBox::from_rect_ceil(Rect::new(min_x, min_y, max_x - min_x, max_y - min_y))
}

/// Backward pull of `r` through a `3×3` homography `H`: `\mathrm{AABB}(H^{-1}(R))` dilated by
/// `pad` pixels, or `fallback` when `H` is singular or crosses the horizon.
#[cfg(test)]
fn homography_backward_box(
    h: &[[f64; 3]; 3],
    r: PixelBox,
    fallback: PixelBox,
    pad: i32,
) -> PixelBox {
    if r.is_empty() {
        return PixelBox::EMPTY;
    }
    let Some(inv) = gauge_geom::mat4::invert_3x3(h) else {
        return fallback;
    };
    let pulled = homography_forward_box(&inv, r, fallback);
    if pulled == fallback {
        fallback
    } else {
        pulled.dilate(pad, pad)
    }
}

/// Exact conservative pixel DoD of cutting [`MaskSpec`]s inside `frame`.
///
/// Mirrors `mask.wgsl::apply_masks` (`start_one` + sequential `combine_mask` across all 6 modes),
/// conservatively promoting inverted additive/difference masks to `frame`.
pub(super) fn mask_specs_dod(specs: &[MaskSpec], frame: PixelBox) -> PixelBox {
    if specs.is_empty() || frame.is_empty() {
        return frame;
    }
    let start_one = matches!(
        specs[0].mode,
        MaskCombine::Subtract | MaskCombine::Intersect | MaskCombine::Darken
    );
    let mut acc = if start_one { frame } else { PixelBox::EMPTY };
    for spec in specs {
        if spec.opacity <= 0.0 {
            match spec.mode {
                MaskCombine::Intersect | MaskCombine::Darken => acc = PixelBox::EMPTY,
                MaskCombine::Add
                | MaskCombine::Subtract
                | MaskCombine::Lighten
                | MaskCombine::Difference => {}
            }
            continue;
        }
        if spec.inverted {
            match spec.mode {
                MaskCombine::Add | MaskCombine::Lighten | MaskCombine::Difference => {
                    acc = frame;
                }
                MaskCombine::Subtract | MaskCombine::Intersect | MaskCombine::Darken => {}
            }
            continue;
        }
        let max_soft = match &spec.geom {
            MaskGeom::Polygon { soft, .. } => soft.iter().copied().fold(0.0f32, f32::max),
            _ => 0.0,
        };
        let wide = (spec.feather.max(0.0) + max_soft.max(0.0)).max(1.0);
        let pad = (wide * 0.5 + spec.expansion.max(0.0)).ceil() as i32 + 2;
        let raw = match &spec.geom {
            MaskGeom::Rect([l, t, r, b]) => {
                let (x0, x1) = (l.min(*r), l.max(*r));
                let (y0, y1) = (t.min(*b), t.max(*b));
                PixelBox::from_rect_ceil(Rect::new(
                    f64::from(x0),
                    f64::from(y0),
                    f64::from(x1 - x0),
                    f64::from(y1 - y0),
                ))
            }
            MaskGeom::Ellipse([cx, cy, rx, ry]) => {
                let (rx, ry) = (rx.abs(), ry.abs());
                PixelBox::from_rect_ceil(Rect::new(
                    f64::from(cx - rx),
                    f64::from(cy - ry),
                    f64::from(2.0 * rx),
                    f64::from(2.0 * ry),
                ))
            }
            MaskGeom::Polygon { points, .. } => {
                if points.len() < 3 {
                    PixelBox::EMPTY
                } else {
                    let mut min_x = f32::INFINITY;
                    let mut min_y = f32::INFINITY;
                    let mut max_x = f32::NEG_INFINITY;
                    let mut max_y = f32::NEG_INFINITY;
                    for &[x, y] in points {
                        min_x = min_x.min(x);
                        min_y = min_y.min(y);
                        max_x = max_x.max(x);
                        max_y = max_y.max(y);
                    }
                    PixelBox::from_rect_ceil(Rect::new(
                        f64::from(min_x),
                        f64::from(min_y),
                        f64::from(max_x - min_x),
                        f64::from(max_y - min_y),
                    ))
                }
            }
        };
        let mb = if raw.is_empty() {
            PixelBox::EMPTY
        } else {
            raw.dilate(pad, pad).clamp_to(frame)
        };
        match spec.mode {
            MaskCombine::Add | MaskCombine::Lighten | MaskCombine::Difference => {
                acc = acc.union(mb);
            }
            MaskCombine::Intersect | MaskCombine::Darken => {
                acc = acc.intersect(mb);
            }
            MaskCombine::Subtract => {}
        }
    }
    acc.clamp_to(frame)
}

/// Spatial domain transfer function of one stage in a clip's GPU effect pipeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum DomainOp {
    /// Transparency-preserving (`f(0) = 0`), shift-invariant pointwise op: `F(B) = B, B(R) = R`.
    #[cfg(test)]
    Pointwise,
    /// Transparency-preserving, shift-invariant local stencil:
    /// `F(B) = B ⊕ [-rx, rx] × [-ry, ry]`, `B(R) = R ⊕ [-rx, rx] × [-ry, ry]`.
    #[cfg(test)]
    Stencil { rx: i32, ry: i32, repeat_edge: bool },
    /// Conservative full-frame promotion: breaks transparency preservation or requires full-frame
    /// coordinates / histograms.
    FullFrame,
}

impl DomainOp {
    /// Forward DoD operator `\mathcal{F}_f(B)` clamped to `frame`.
    pub fn forward(&self, b: PixelBox, frame: PixelBox) -> PixelBox {
        match *self {
            #[cfg(test)]
            Self::Pointwise => b.clamp_to(frame),
            #[cfg(test)]
            Self::Stencil { rx, ry, .. } => b.dilate(rx, ry).clamp_to(frame),
            Self::FullFrame => {
                let _ = b;
                frame
            }
        }
    }

    /// Backward pull RoI operator `\mathcal{B}_f(R)` clamped to `frame`.
    pub fn backward(&self, r: PixelBox, frame: PixelBox) -> PixelBox {
        match *self {
            #[cfg(test)]
            Self::Pointwise => r.clamp_to(frame),
            #[cfg(test)]
            Self::Stencil { rx, ry, .. } => r.dilate(rx, ry).clamp_to(frame),
            Self::FullFrame => {
                let _ = r;
                frame
            }
        }
    }

    /// Whether this op can safely run inside a shifted tight-RoI working buffer.
    pub const fn supports_tight_buffer(&self) -> bool {
        match self {
            #[cfg(test)]
            Self::Pointwise | Self::Stencil { .. } => true,
            Self::FullFrame => false,
        }
    }

    pub const fn is_repeat_stencil(&self) -> bool {
        match self {
            #[cfg(test)]
            Self::Stencil {
                repeat_edge: true, ..
            } => true,
            _ => false,
        }
    }
}

/// Result of forward DoD + backward pull RoI lattice propagation for a clip.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ClipDomainPlan {
    /// Forward DoD after each stage (`len == ops.len() + 1`; index 0 is source DoD).
    pub dods: Vec<PixelBox>,
    /// Backward pulled RoI at each stage (`len == ops.len() + 1`).
    pub rois: Vec<PixelBox>,
    /// Final clip footprint in canvas coordinates (`\mathrm{AABB}(to\_output(\mathrm{DoD}_k \cap crop)) \cap canvas`).
    pub canvas_dod: PixelBox,
    /// True when the clip contributes zero pixels to the output canvas and can be culled early.
    pub culled: bool,
    /// Tight working buffer subrectangle in source pixel space when all ops support tight
    /// shifted execution and the working area is strictly less than half the full frame.
    pub tight_work_box: Option<PixelBox>,
}

/// Count how many 2×2 mip halvings [`Landing::halves`] performs for `size` through `to_output`.
fn halving_steps(mut size: (usize, usize), to_output: &Affine) -> u32 {
    let mut m = *to_output;
    let mut steps = 0u32;
    while Landing::halves(size, &m) {
        steps += 1;
        size = ((size.0 / 2).max(1), (size.1 / 2).max(1));
        m = m.then_apply(&Affine::scale(2.0, 2.0));
        if steps >= 8 {
            break;
        }
    }
    steps
}

/// EWA's mip halvings of a picture of `size` placed through `to_output` and the source-space
/// pullback pad radius its taps reach, as `FrameBuffer::placement_ewa` and
/// `gauge_gpu::Frame::composite_ewa` sample it ([`EwaFootprint`]).
fn ewa_steps_and_pad(size: (usize, usize), to_output: &Affine) -> (u32, i32) {
    let Some(footprint) = EwaFootprint::of(to_output) else {
        return (0, 1);
    };
    if !footprint.minifies() {
        return (0, 1);
    }
    // Tap radius in full-res source pixels is at most `0.5 * sqrt(lambda_max)` (+1 px bilinear).
    let pad = (0.5 * footprint.lambda_max.sqrt()).ceil().clamp(1.0, 64.0) as i32 + 1;
    (footprint.halvings(size), pad)
}

/// Solve forward DoD and backward pull RoI propagation for a single clip chain:
/// `source_dod -> ops[0] -> ... -> ops[k-1] -> crop -> to_output -> canvas`.
#[cfg(test)]
fn solve_clip_domain(
    frame: PixelBox,
    source_dod: PixelBox,
    ops: &[DomainOp],
    crop: Option<Rect>,
    to_output: &Affine,
    canvas: PixelBox,
) -> ClipDomainPlan {
    solve_clip_domain_with(frame, source_dod, ops, crop, to_output, canvas, false)
}

/// Solve forward DoD and backward pull RoI propagation, optionally accounting for EWA's
/// `lambda_min` mip count and `0.5 * sqrt(lambda_max)` tap halo when `ewa` is enabled.
pub(super) fn solve_clip_domain_with(
    frame: PixelBox,
    source_dod: PixelBox,
    ops: &[DomainOp],
    crop: Option<Rect>,
    to_output: &Affine,
    canvas: PixelBox,
    ewa: bool,
) -> ClipDomainPlan {
    let k = ops.len();
    let mut dods = Vec::with_capacity(k + 1);
    let mut cur = source_dod.clamp_to(frame);
    dods.push(cur);

    let mut can_tight = true;
    let mut has_repeat_stencil = false;
    for op in ops {
        if !op.supports_tight_buffer() {
            can_tight = false;
        }
        if op.is_repeat_stencil() {
            has_repeat_stencil = true;
        }
        cur = op.forward(cur, frame);
        dods.push(cur);
    }

    let crop_box = crop.map_or(frame, |r| {
        PixelBox::from_rect_ceil(r).dilate(1, 1).clamp_to(frame)
    });
    let final_dod = dods[k].intersect(crop_box).clamp_to(frame);
    let canvas_dod = affine_forward_box(to_output, final_dod).clamp_to(canvas);

    if final_dod.is_empty() || canvas_dod.is_empty() {
        return ClipDomainPlan {
            dods,
            rois: vec![PixelBox::EMPTY; k + 1],
            canvas_dod: PixelBox::EMPTY,
            culled: true,
            tight_work_box: None,
        };
    }

    // Backward pull RoI: pull canvas demand back through `to_output` (+1 px bilinear/AA pad,
    // expanded to the EWA filter halo when `ewa` is enabled), intersect with `final_dod`, then
    // propagate backward through each op.
    let full_size = (frame.width() as usize, frame.height() as usize);
    let (h_steps, pull_pad) = if ewa {
        ewa_steps_and_pad(full_size, to_output)
    } else {
        (halving_steps(full_size, to_output), 1)
    };
    let mut rois = vec![PixelBox::EMPTY; k + 1];
    let pulled_out = affine_backward_box(to_output, canvas_dod, frame, pull_pad)
        .intersect(final_dod)
        .clamp_to(frame);
    rois[k] = pulled_out;

    // Also track the un-clipped required stencil support (`support`) so that if `canvas_dod`
    // cropped a stencil's interior, the working buffer retains the full halo needed for exact
    // interior values at every pixel in `rois[k]`.
    let mut support = pulled_out;
    let mut work = pulled_out;
    for i in (0..k).rev() {
        support = ops[i].backward(support, frame);
        rois[i] = support.intersect(dods[i]).clamp_to(frame);
        // For a transparency-preserving source/intermediate bounded strictly inside `dods[i]`,
        // we only need pixels inside `dods[i]` plus a 1-px transparent guard ring when clamping.
        let stage_need = if has_repeat_stencil {
            support.intersect(dods[i].dilate(1, 1)).clamp_to(frame)
        } else {
            rois[i]
        };
        work = work.union(stage_need);
    }

    let tight_work_box = if can_tight && !work.is_empty() {
        // Add a transparent guard ring around `work` (clamped to `frame`) so edge-clamped
        // filters and bilinear/EWA sampling see `(0, 0, 0, 0)` on interior cuts and exact frame
        // edges wherever `work` touches `frame`.
        let guard = pull_pad.max(1);
        let mut boxed = work.dilate(guard, guard).clamp_to(frame);
        if h_steps > 0 {
            let align = 1i32 << h_steps.min(6);
            boxed = boxed.align_to_grid(align, frame);
            let tight_size = (boxed.width() as usize, boxed.height() as usize);
            let tight_steps = if ewa {
                ewa_steps_and_pad(tight_size, to_output).0
            } else {
                halving_steps(tight_size, to_output)
            };
            // Only keep tight allocation under mip halving if the aligned box preserves the exact
            // halving count and 2^k grid alignment with the full frame.
            let aligned_ok = boxed.x0 % align == 0
                && boxed.y0 % align == 0
                && (boxed.x1 % align == 0 || boxed.x1 == frame.x1)
                && (boxed.y1 % align == 0 || boxed.y1 == frame.y1)
                && tight_steps == h_steps;
            if !aligned_ok {
                boxed = frame;
            }
        }
        if boxed.area() * 2 < frame.area() && boxed.width() > 0 && boxed.height() > 0 {
            Some(boxed)
        } else {
            None
        }
    } else {
        None
    };

    ClipDomainPlan {
        dods,
        rois,
        canvas_dod,
        culled: false,
        tight_work_box,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_box_satisfies_bounded_lattice_axioms() {
        let top = PixelBox::from_size(3840, 2160);
        let bot = PixelBox::EMPTY;
        let a = PixelBox::new(100, 200, 500, 600);
        let b = PixelBox::new(300, 400, 900, 800);
        let c = PixelBox::new(400, 100, 1200, 500);

        // Commutativity
        assert_eq!(a.intersect(b), b.intersect(a));
        assert_eq!(a.union(b), b.union(a));
        // Associativity
        assert_eq!(a.intersect(b).intersect(c), a.intersect(b.intersect(c)));
        assert_eq!(a.union(b).union(c), a.union(b.union(c)));
        // Idempotence & absorption
        assert_eq!(a.intersect(a), a);
        assert_eq!(a.union(a), a);
        assert_eq!(a.intersect(a.union(b)), a);
        assert_eq!(a.union(a.intersect(b)), a);
        // Bounds
        assert_eq!(a.intersect(top), a);
        assert_eq!(a.union(bot), a);
        assert_eq!(a.intersect(bot), bot);
        assert_eq!(a.union(top), top);
    }

    #[test]
    fn stencil_dilates_forward_and_pulls_backward_tightly() {
        let frame = PixelBox::from_size(3840, 2160);
        let title_dod = PixelBox::new(1800, 1020, 2040, 1140);
        let ops = [
            DomainOp::Stencil {
                rx: 24,
                ry: 24,
                repeat_edge: true,
            },
            DomainOp::Pointwise,
        ];
        let plan = solve_clip_domain(frame, title_dod, &ops, None, &Affine::IDENTITY, frame);
        assert!(!plan.culled);
        assert_eq!(plan.dods[0], title_dod);
        assert_eq!(plan.dods[1], PixelBox::new(1776, 996, 2064, 1164));
        assert_eq!(plan.dods[2], plan.dods[1]);
        let work = plan
            .tight_work_box
            .expect("tight work box for small 4K title");
        // Working box is ~290x170 (< 0.6% of 4K!).
        assert!(work.area() * 100 < frame.area());
        assert!(work.x0 <= 1775 && work.x1 >= 2065);
        assert!(work.y0 <= 995 && work.y1 >= 1165);
    }

    #[test]
    fn full_frame_op_conservatively_disables_tight_buffer() {
        let frame = PixelBox::from_size(3840, 2160);
        let small = PixelBox::new(500, 500, 620, 580);
        let plan = solve_clip_domain(
            frame,
            small,
            &[
                DomainOp::Pointwise,
                DomainOp::FullFrame,
                DomainOp::Pointwise,
            ],
            None,
            &Affine::IDENTITY,
            frame,
        );
        assert!(!plan.culled);
        assert_eq!(plan.dods[2], frame);
        assert_eq!(plan.dods[3], frame);
        assert!(plan.tight_work_box.is_none());
    }

    #[test]
    fn offscreen_clip_is_culled_early() {
        let frame = PixelBox::from_size(3840, 2160);
        let small = PixelBox::new(100, 100, 300, 200);
        let moved_off = Affine::translate(4000.0, 0.0);
        let plan = solve_clip_domain(
            frame,
            small,
            &[DomainOp::Pointwise],
            None,
            &moved_off,
            frame,
        );
        assert!(plan.culled);
        assert!(plan.canvas_dod.is_empty());
    }

    #[test]
    fn homography_and_affine_round_trip_enclose_box() {
        let frame = PixelBox::from_size(1920, 1080);
        let b = PixelBox::new(200, 150, 420, 310);
        let h = [
            [1.1, 0.08, 45.0],
            [-0.04, 0.95, 30.0],
            [1.0e-5, 2.0e-5, 1.0],
        ];
        let fwd = homography_forward_box(&h, b, frame);
        let back = homography_backward_box(&h, fwd, frame, 1);
        assert!(back.x0 <= b.x0 && back.y0 <= b.y0 && back.x1 >= b.x1 && back.y1 >= b.y1);

        // Horizon-crossing homography must conservatively return `frame`.
        let horizon = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.01, 0.0, 1.0]];
        assert_eq!(homography_forward_box(&horizon, b, frame), frame);
    }
}
