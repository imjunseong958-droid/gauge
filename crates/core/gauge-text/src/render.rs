//! Turning a [`Layout`] into coverage.
//!
//! Under a map that only scales evenly and moves (how titles are usually placed) every glyph is
//! drawn from a cache of glyph masks, one per face, glyph, axis setting, size in eighths of a
//! pixel, horizontal pen phase in quarters of a pixel and synthetic style, and added at its whole
//! pixel. Under any other map (rotation, shear, uneven scale) the outlines themselves are carried
//! to the device and all of them filled at once.
//!
//! Synthetic bold pushes each outline out by 2.5 % of the size; synthetic italic shears it by
//! tan 12°.
//!
//! Colour glyphs ([`crate::color`]) put their alpha into the coverage, so that strokes and
//! shadows follow them, and [`draw_color`] / [`rasterize_color`] paint their colours on top.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use skrifa::{
    instance::{LocationRef, Size},
    outline::{DrawSettings, OutlinePen},
    GlyphId, MetadataProvider,
};

use crate::color::{self, ColorImage};
use crate::fonts::{face as face_of, location_of, FaceId};
use crate::layout::{Glyph, Layout};
use crate::raster::{apply, compose, fill, fill_into, xform_scale, Mask, Path, Xform, IDENTITY};

/// How far synthetic italic leans: tan 12°.
pub const SYNTH_ITALIC_SLANT: f32 = 0.2126;
/// How far synthetic bold pushes an outline out, per side, as a fraction of the font size.
pub const SYNTH_BOLD: f32 = 0.025;

/// One step of a glyph outline in font units, y up, as the font draws it.
#[derive(Clone, Copy, Debug)]
enum Step {
    Start([f32; 2]),
    Line([f32; 2]),
    Quad([f32; 2], [f32; 2]),
    Cubic([f32; 2], [f32; 2], [f32; 2]),
    End,
}

/// Keeps what skrifa draws.
#[derive(Default)]
struct Outline(Vec<Step>);

impl OutlinePen for Outline {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.push(Step::Start([x, y]));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.0.push(Step::Line([x, y]));
    }
    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        self.0.push(Step::Quad([cx0, cy0], [x, y]));
    }
    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.0.push(Step::Cubic([cx0, cy0], [cx1, cy1], [x, y]));
    }
    fn close(&mut self) {
        self.0.push(Step::End);
    }
}

type OutlineKey = (FaceId, u32, u32);
type Outlines = HashMap<OutlineKey, Option<Arc<Vec<Step>>>>;

/// The outline of glyph `gid` of `face` at axis setting `instance`, read once and kept.
fn outline(face: FaceId, gid: u32, instance: u32) -> Option<Arc<Vec<Step>>> {
    static OUTLINES: OnceLock<Mutex<Outlines>> = OnceLock::new();
    let held = OUTLINES.get_or_init(Default::default);
    let key = (face, gid, instance);
    if let Some(known) = held
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&key)
    {
        return known.clone();
    }
    let read = read_outline(face, gid, instance).map(Arc::new);
    let mut map = held.lock().unwrap_or_else(PoisonError::into_inner);
    if map.len() > 20_000 {
        map.clear();
    }
    map.insert(key, read.clone());
    read
}

fn read_outline(face: FaceId, gid: u32, instance: u32) -> Option<Vec<Step>> {
    let f = face_of(face);
    let font = f.font()?;
    let glyph = font.outline_glyphs().get(GlyphId::new(gid))?;
    let location = location_of(instance);
    let at = match location.as_deref() {
        Some(loc) => LocationRef::from(loc),
        None => LocationRef::default(),
    };
    let mut pen = Outline::default();
    glyph
        .draw(DrawSettings::unhinted(Size::unscaled(), at), &mut pen)
        .ok()?;
    Some(pen.0)
}

/// The map that moves by `(x, y)`.
fn shift(x: f32, y: f32) -> Xform {
    [1.0, 0.0, 0.0, 1.0, x, y]
}

/// Glyph `g`'s outline, synthetic styles applied, carried by `m` from the glyph's own pixels
/// (origin on its baseline, y down, at its size) to the output.
pub fn glyph_path(g: &Glyph, m: &Xform) -> Path {
    let per_unit = g.size / face_of(g.face).units_per_em();
    let lean = if g.synth_italic {
        SYNTH_ITALIC_SLANT
    } else {
        0.0
    };
    // Font units, y up, to the glyph's own pixels, y down, sheared for synthetic italic.
    let to_pixels: Xform = [per_unit, 0.0, lean * per_unit, -per_unit, 0.0, 0.0];
    let scale = xform_scale(m);
    let mut path = outline_path(
        g.face,
        g.id,
        g.instance,
        &compose(m, &to_pixels),
        scale.max(0.05),
    );
    if g.synth_bold && !path.is_empty() {
        path.embolden(g.size * SYNTH_BOLD * scale);
    }
    path
}

/// The outline of glyph `gid` carried by `t` from font units, its curves cut at `detail`
/// ([`Path::detail`]). Empty where the glyph has no outline.
pub(crate) fn outline_path(face: FaceId, gid: u32, instance: u32, t: &Xform, detail: f32) -> Path {
    let mut path = Path::new();
    path.detail = detail;
    let Some(steps) = outline(face, gid, instance) else {
        return path;
    };
    let to = |[x, y]: [f32; 2]| apply(t, x, y);
    for step in steps.iter() {
        match *step {
            Step::Start(p) => {
                let (x, y) = to(p);
                path.move_to(x, y);
            }
            Step::Line(p) => {
                let (x, y) = to(p);
                path.line_to(x, y);
            }
            Step::Quad(c, p) => {
                let ((cx, cy), (x, y)) = (to(c), to(p));
                path.quad_to(cx, cy, x, y);
            }
            Step::Cubic(c1, c2, p) => {
                let ((ax, ay), (bx, by), (x, y)) = (to(c1), to(c2), to(p));
                path.cubic_to(ax, ay, bx, by, x, y);
            }
            Step::End => path.close(),
        }
    }
    path.close();
    path
}

/// A glyph's coverage, whose top-left pixel sits `(left, top)` from the whole pixel the pen is on.
#[derive(Debug)]
pub struct GlyphMask {
    pub mask: Mask,
    pub left: i32,
    pub top: i32,
}

/// Face, glyph, axis setting, size in 1/8 px, pen phase in 1/4 px, synthetic bold and italic.
type MaskKey = (FaceId, u32, u32, u32, u8, bool, bool);

/// The largest mask one glyph may have, in bytes. A bigger glyph is filled straight into the
/// caller's (clipped) output rather than into a mask of its whole bounds.
const MAX_GLYPH_MASK_BYTES: usize = 16 << 20;
/// The most bytes the glyph-mask cache holds, which every project in the process shares.
const MAX_GLYPH_CACHE_BYTES: usize = 64 << 20;
/// The most glyph masks the cache holds.
const MAX_GLYPH_CACHE_ENTRIES: usize = 16_384;

#[derive(Default)]
struct MaskCache {
    masks: HashMap<MaskKey, Option<Arc<GlyphMask>>>,
    bytes: usize,
}

impl MaskCache {
    fn keep(&mut self, key: MaskKey, mask: Option<Arc<GlyphMask>>, bytes: usize) {
        let full = self.masks.len() > MAX_GLYPH_CACHE_ENTRIES
            || self
                .bytes
                .checked_add(bytes)
                .is_none_or(|total| total > MAX_GLYPH_CACHE_BYTES);
        if full {
            *self = MaskCache::default();
        }
        if let Some(replaced) = self.masks.insert(key, mask) {
            let freed = replaced.map_or(0, |g| mask_bytes(&g.mask));
            self.bytes = self.bytes.saturating_sub(freed);
        }
        self.bytes = self.bytes.saturating_add(bytes);
    }
}

fn mask_bytes(m: &Mask) -> usize {
    m.a.len() * std::mem::size_of::<f32>()
}

fn mask_cache() -> &'static Mutex<MaskCache> {
    static CACHE: OnceLock<Mutex<MaskCache>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// The whole pixels a glyph mask for `path` spans, `(left, top, w, h)`; None for an empty path,
/// or one whose mask would be over [`MAX_GLYPH_MASK_BYTES`].
fn glyph_mask_bounds(path: &Path) -> Option<(i32, i32, usize, usize)> {
    let (x0, y0, x1, y1) = path.bounds()?;
    let left = i32::try_from(x0.floor() as i64).ok()?;
    let top = i32::try_from(y0.floor() as i64).ok()?;
    let extent = |from: i32, to: f32| {
        let n = (to.ceil() as i64).saturating_sub(i64::from(from));
        usize::try_from(n).ok().map(|n| n.max(1))
    };
    let (w, h) = (extent(left, x1)?, extent(top, y1)?);
    let bytes = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))?;
    if bytes > MAX_GLYPH_MASK_BYTES {
        return None;
    }
    Some((left, top, w, h))
}

/// The cached mask of glyph `g` at `px` pixels to the em (to the nearest 1/8) with the pen
/// `frac` of a pixel to the right of a whole pixel (to the nearest 1/4). None for a glyph too big
/// for a mask (over 16 MiB of coverage) or with no outline.
pub fn glyph_mask(g: &Glyph, px: f32, frac: f32) -> Option<Arc<GlyphMask>> {
    let eighths = (px * 8.0).round().max(1.0) as u32;
    let quarter = ((frac.rem_euclid(1.0) * 4.0).round() as u8) % 4;
    let key: MaskKey = (
        g.face,
        g.id,
        g.instance,
        eighths,
        quarter,
        g.synth_bold,
        g.synth_italic,
    );
    let cached = mask_cache()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .masks
        .get(&key)
        .cloned();
    if let Some(known) = cached {
        return known;
    }
    let at_origin = Glyph {
        x: 0.0,
        y: 0.0,
        size: eighths as f32 / 8.0,
        ..*g
    };
    let path = glyph_path(&at_origin, &shift(f32::from(quarter) / 4.0, 0.0));
    // A glyph too big for a mask is not remembered: its caller draws it straight into its own
    // bounded output, and a cache of such keys would only grow with what callers ask for.
    let (left, top, w, h) = glyph_mask_bounds(&path)?;
    let mask = fill(&path, w, h, (-left) as f32, (-top) as f32);
    let bytes = mask_bytes(&mask);
    let made = Some(Arc::new(GlyphMask { mask, left, top }));
    mask_cache()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .keep(key, made.clone(), bytes);
    made
}

/// Whether `m` only scales, evenly and by a positive factor, and moves: then glyph masks apply.
pub fn is_axis_uniform(m: &Xform) -> bool {
    let [sx, shear_y, shear_x, sy, _, _] = *m;
    let unsheared = shear_y.abs() < 1e-6 && shear_x.abs() < 1e-6;
    unsheared && sx > 0.0 && (sx - sy).abs() < 1e-4 * sx.max(1.0)
}

/// Whether something set in style `r` belongs to the selection `run` (None selects all).
fn selected(run: Option<u16>, r: u16) -> bool {
    run.is_none_or(|want| want == r)
}

/// The style each underline of `l` was set in.
fn underline_run(l: &Layout, i: usize) -> u16 {
    l.underline_runs.get(i).copied().unwrap_or(0)
}

/// Add the underlines of `l` set in `run` to `p`, carried through `m`.
fn add_underlines(p: &mut Path, l: &Layout, m: &Xform, run: Option<u16>) {
    for (i, &[x0, y0, x1, y1]) in l.underlines.iter().enumerate() {
        if selected(run, underline_run(l, i)) {
            p.extend(&Path::rect(x0, y0, x1, y1).transformed(m));
        }
    }
}

/// Glyph `g` of a layout drawn under `m`, as a device-space path.
fn placed_glyph_path(g: &Glyph, m: &Xform) -> Path {
    glyph_path(g, &compose(m, &shift(g.x, g.y)))
}

/// One path, in device space under `m`, of the glyphs and underlines of style `run` (None for
/// every style).
pub fn layout_path_run(l: &Layout, m: &Xform, run: Option<u16>) -> Path {
    let mut p = Path::new();
    for g in l.glyphs.iter().filter(|g| selected(run, g.run)) {
        p.extend(&placed_glyph_path(g, m));
    }
    add_underlines(&mut p, l, m, run);
    p
}

/// A box in device space that holds all the layout's ink under `m`: its logical bounds, grown by
/// a share of the largest size to take in overhanging glyphs, then carried through `m`.
pub fn device_bounds(l: &Layout, m: &Xform) -> [f32; 4] {
    let largest = l.glyphs.iter().fold(0.0f32, |s, g| s.max(g.size));
    let pad = largest * 0.35;
    let [left, top, right, bottom] = l.bounds;
    let (left, top, right, bottom) = (left - pad, top - pad, right + pad, bottom + pad);
    let corners = [(left, top), (right, top), (left, bottom), (right, bottom)];
    corners.iter().fold(
        [f32::MAX, f32::MAX, f32::MIN, f32::MIN],
        |[x0, y0, x1, y1], &(x, y)| {
            let (dx, dy) = apply(m, x, y);
            [x0.min(dx), y0.min(dy), x1.max(dx), y1.max(dy)]
        },
    )
}

/// Add the coverage of layout `l`, drawn under `m`, into `out`, whose top-left pixel is device
/// pixel `origin`.
pub fn draw(l: &Layout, m: &Xform, out: &mut Mask, origin: (i32, i32)) {
    draw_run(l, m, out, origin, None)
}

/// [`draw`] for the glyphs and underlines of style `run` only ([`Glyph::run`](crate::Glyph::run));
/// None draws them all.
pub fn draw_run(l: &Layout, m: &Xform, out: &mut Mask, origin: (i32, i32), run: Option<u16>) {
    let (ox, oy) = origin;
    let (painted, plain): (Vec<&Glyph>, Vec<&Glyph>) = l
        .glyphs
        .iter()
        .filter(|g| selected(run, g.run))
        .partition(|g| color::is_color(g.face, g.id));
    // A colour glyph covers as much as its colours do.
    for g in painted {
        if let Some((image, x, y)) = color_glyph(g, m, out.w, out.h, origin, [1.0; 4]) {
            out.add(&image.alpha(), x - ox, y - oy);
        }
    }
    let mut rest = Path::new();
    if is_axis_uniform(m) {
        let scale = m[0];
        for g in plain {
            let px = g.size * scale;
            if px < 0.5 {
                continue;
            }
            let (x, y) = apply(m, g.x, g.y);
            let whole = x.floor();
            match glyph_mask(g, px, x - whole) {
                Some(gm) => out.add(
                    &gm.mask,
                    whole as i32 + gm.left - ox,
                    y.round() as i32 + gm.top - oy,
                ),
                // Too big for a mask, and mostly outside `out` anyway: its outline is filled
                // straight into `out`, which the caller has already bounded.
                None => fill_into(&placed_glyph_path(g, m), out, -ox as f32, -oy as f32),
            }
        }
    } else {
        for g in plain {
            rest.extend(&placed_glyph_path(g, m));
        }
    }
    add_underlines(&mut rest, l, m, run);
    fill_into(&rest, out, -ox as f32, -oy as f32);
}

/// The picture of colour glyph `g` drawn under `m`, clipped to the `w` × `h` pixels from device
/// pixel `origin`, with the device pixel its top-left lands on.
fn color_glyph(
    g: &Glyph,
    m: &Xform,
    w: usize,
    h: usize,
    origin: (i32, i32),
    foreground: [f32; 4],
) -> Option<(ColorImage, i32, i32)> {
    if g.size * xform_scale(m) < 0.5 {
        return None;
    }
    let (ox, oy) = origin;
    let clip = [ox, oy, ox + w as i32, oy + h as i32];
    color::paint(g, &compose(m, &shift(g.x, g.y)), clip, foreground)
}

/// Whether the layout has a colour glyph.
pub fn has_color(l: &Layout) -> bool {
    l.glyphs.iter().any(|g| color::is_color(g.face, g.id))
}

/// Paint the colour glyphs of `l` of style `run` (None: of every style), drawn under `m`, over
/// `out`, whose top-left pixel is device pixel `origin`. Parts that ask for the text's own colour
/// take `foreground` (sRGB RGBA, not premultiplied). Returns whether it painted anything.
pub fn draw_color(
    l: &Layout,
    m: &Xform,
    out: &mut ColorImage,
    origin: (i32, i32),
    run: Option<u16>,
    foreground: [f32; 4],
) -> bool {
    let (ox, oy) = origin;
    let mut any = false;
    let colored = l
        .glyphs
        .iter()
        .filter(|g| selected(run, g.run) && color::is_color(g.face, g.id));
    for g in colored {
        let Some((image, x, y)) = color_glyph(g, m, out.w, out.h, origin, foreground) else {
            continue;
        };
        out.over(&image, x - ox, y - oy);
        any = true;
    }
    any
}

/// The colour glyphs of a layout (or one style `run`), in a picture of the size and at the place
/// of the mask [`rasterize`] gives; None for a layout without any.
pub fn rasterize_color_run(
    l: &Layout,
    m: &Xform,
    run: Option<u16>,
    foreground: [f32; 4],
) -> Option<(ColorImage, i32, i32)> {
    if !has_color(l) {
        return None;
    }
    let (x0, y0, w, h) = raster_area(l, m);
    let mut image = ColorImage::new(w, h);
    let painted = draw_color(l, m, &mut image, (x0, y0), run, foreground);
    painted.then_some((image, x0, y0))
}

/// The colour glyphs of a layout, in a picture of the size and at the place of the mask
/// [`rasterize`] gives; None for a layout without any.
pub fn rasterize_color(
    l: &Layout,
    m: &Xform,
    foreground: [f32; 4],
) -> Option<(ColorImage, i32, i32)> {
    rasterize_color_run(l, m, None, foreground)
}

/// The coverage of a layout (or one style `run`) under `m`, in a mask just large enough, with the
/// device pixel of its top-left: `(mask, x, y)`.
pub fn rasterize_run(l: &Layout, m: &Xform, run: Option<u16>) -> (Mask, i32, i32) {
    let (x0, y0, w, h) = raster_area(l, m);
    let mut mask = Mask::new(w, h);
    draw_run(l, m, &mut mask, (x0, y0), run);
    (mask, x0, y0)
}

/// The coverage of a layout under `m`, in a mask just large enough, with the device pixel of its
/// top-left: `(mask, x, y)`.
pub fn rasterize(l: &Layout, m: &Xform) -> (Mask, i32, i32) {
    rasterize_run(l, m, None)
}

/// The device pixels [`rasterize`] covers for a layout: its top-left and size, one pixel of margin
/// round [`device_bounds`].
fn raster_area(l: &Layout, m: &Xform) -> (i32, i32, usize, usize) {
    let [left, top, right, bottom] = device_bounds(l, m);
    let x0 = left.floor() as i32 - 1;
    let y0 = top.floor() as i32 - 1;
    let span = |from: i32, to: f32| (to.ceil() as i32 + 1 - from).max(1) as usize;
    (x0, y0, span(x0, right), span(y0, bottom))
}

/// The map that moves by `(x, y)` and does nothing else.
pub fn at(x: f32, y: f32) -> Xform {
    let [a, b, c, d, _, _] = IDENTITY;
    [a, b, c, d, x, y]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{layout, ParagraphStyle, TextStyle};

    #[test]
    fn oversized_glyph_mask_is_rejected_before_allocation() {
        let huge = Path::rect(0.0, 0.0, 100_000.0, 100_000.0);
        assert_eq!(glyph_mask_bounds(&huge), None);
        let small = Path::rect(0.0, 0.0, 32.0, 32.0);
        assert!(glyph_mask_bounds(&small).is_some());
    }

    #[test]
    fn cached_and_outline_paths_agree() {
        let style = TextStyle {
            size: 48.0,
            ..TextStyle::default()
        };
        let title = layout("Title 42", &style, &ParagraphStyle::default());
        let total = |m: &Mask| m.a.iter().sum::<f32>();
        // Glyph masks under a plain move; outlines under a rotation small enough to change nothing.
        let (masked, _, _) = rasterize(&title, &at(20.25, 60.0));
        let turn = 1e-4f32;
        let (cos, sin) = (turn.cos(), turn.sin());
        let (outlined, _, _) = rasterize(&title, &[cos, sin, -sin, cos, 20.25, 60.0]);
        let (a, b) = (total(&masked), total(&outlined));
        assert!((a - b).abs() / a < 0.02, "{a} vs {b}");
    }
}
