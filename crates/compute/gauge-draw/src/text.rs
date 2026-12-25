//! Titles and captions, laid out and drawn by `gauge-text`:
//! OpenType shaping, line breaks at `\n`, and antialiased glyphs whose
//! coverage is linear, so they composite correctly in linear light.
//! A character the font lacks is drawn by an installed font that has it,
//! and emoji in their own colours, over the fill (`gauge_text::color`).

use crate::color;
use crate::image::Image;
use gauge_model::Rgba;
use gauge_text::color::ColorImage;
use gauge_text::mask::{stroke, StrokeKind};
use gauge_text::raster::Mask;
pub use gauge_text::Caps;
use gauge_text::{layout, layout_rich, render, Align, ParagraphStyle, StyleRun, TextStyle};
use rayon::prelude::*;
use std::ops::Range;

/// The families generic font names stand for, all bundled.
const GENERIC: &[(&str, &str)] = &[
    ("sans-serif", "Inter"),
    ("serif", "Noto Serif"),
    ("monospace", "JetBrains Mono"),
];

/// Where lines sit against the point they are drawn at.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Justify {
    /// Lines begin at the point.
    Left,
    /// Lines are centered on it.
    #[default]
    Center,
    /// Lines end at it.
    Right,
}

/// A styled sub-range of [`Text::text`] laid out with `gauge_text::layout_rich`.
#[derive(Clone, Debug, PartialEq)]
pub struct RichSpan<'a> {
    /// UTF-8 byte range in [`Text::text`].
    pub range: Range<usize>,
    pub font: Option<&'a str>,
    pub style: Option<&'a str>,
    /// Font size in pixels (overrides [`Text::size`]).
    pub size: Option<f32>,
    pub color: Option<Rgba>,
    pub tracking: Option<f32>,
    pub baseline_shift: Option<f32>,
    pub underline: Option<bool>,
    pub caps: Option<Caps>,
    pub faux_bold: Option<bool>,
    pub faux_italic: Option<bool>,
}

/// Text to draw.
#[derive(Clone, Debug, PartialEq)]
pub struct Text<'a> {
    pub text: &'a str,
    /// A family, or `sans-serif`, `serif`, or `monospace`, or a face's own
    /// name ("Inter Black"). One the machine lacks is drawn in Inter.
    pub font: &'a str,
    /// The face of the family: a style name it has (`Bold`, `Black
    /// Italic`), or a weight from 100 to 900 with or without `Italic`.
    /// Empty for the face `font` names, or the family's Regular.
    pub style: &'a str,
    /// The font size, in pixels.
    pub size: f32,
    pub color: Rgba,
    pub justify: Justify,
    /// An edge around the glyphs, under them: its color and how far it
    /// reaches past them, in pixels.
    pub outline: Option<(Rgba, f32)>,
    /// Where to set a variable font's axes.
    pub axes: &'a [gauge_text::fonts::Axis],
    /// The font's OpenType features to turn on or off, over what it has on by itself.
    pub features: &'a [gauge_text::fonts::Feature],
    /// Optional rich style spans over byte ranges of `text`.
    pub spans: &'a [RichSpan<'a>],
}

/// Draw `text` over `image`, its lines placed against `at`'s x by its
/// justification, and `place` of the block's height above `at`'s y: a half
/// centers the block on it, 1 puts its bottom there.
pub fn draw(image: &mut Image, text: &Text, at: [f32; 2], place: f32) {
    let Some(laid) = laid(text) else {
        return;
    };
    let [_, top, _, bottom] = laid.bounds;
    let baseline = at[1] - (top + (bottom - top) * place);
    let m = render::at(at[0], baseline);
    if text.spans.is_empty() {
        let (glyphs, x, y) = render::rasterize(&laid, &m);
        if let Some((edge, width)) = text.outline.filter(|(_, width)| *width > 0.0) {
            outline(image, &glyphs, (x, y), edge, width);
        }
        fill(image, &laid, &m, None, glyphs, (x, y), text.color, 1.0);
        return;
    }
    if let Some((edge, width)) = text.outline.filter(|(_, width)| *width > 0.0) {
        let (all, x, y) = render::rasterize(&laid, &m);
        outline(image, &all, (x, y), edge, width);
    }
    let run_count = text.spans.len() + 1;
    for run_idx in 0..run_count {
        let run = run_idx as u16;
        let has_glyph = laid.glyphs.iter().any(|g| g.run == run);
        let has_underline = laid.underline_runs.contains(&run);
        if !has_glyph && !has_underline {
            continue;
        }
        let color = run_color(text, run);
        let (glyphs, x, y) = render::rasterize_run(&laid, &m, Some(run));
        fill(image, &laid, &m, Some(run), glyphs, (x, y), color, 1.0);
    }
}

fn run_color(text: &Text, run: u16) -> Rgba {
    if run == 0 {
        text.color
    } else {
        text.spans
            .get(usize::from(run) - 1)
            .and_then(|span| span.color)
            .unwrap_or(text.color)
    }
}

/// Draw `edge` around what `glyphs`, placed at `x`, `y`, covers, reaching `width` pixels past it.
fn outline(image: &mut Image, glyphs: &Mask, (x, y): (i32, i32), edge: Rgba, width: f32) {
    let margin = width.ceil() as i32 + 2;
    let mut room = Mask::new(
        glyphs.w + 2 * margin as usize,
        glyphs.h + 2 * margin as usize,
    );
    room.add(glyphs, margin, margin);
    let around = stroke(&room, width, StrokeKind::Outer);
    cover(image, &around, x - margin, y - margin, edge);
}

fn resolve_family(font: &str) -> &str {
    let trimmed = font.trim();
    let mapped = GENERIC
        .iter()
        .find(|(generic, _)| generic.eq_ignore_ascii_case(trimmed))
        .map_or(trimmed, |(_, family)| *family);
    if mapped.is_empty() {
        "Inter"
    } else {
        mapped
    }
}

/// The lines of `text` laid out, or none for text that draws nothing.
fn laid(text: &Text) -> Option<std::sync::Arc<gauge_text::layout::Layout>> {
    if text.text.trim().is_empty() || text.size <= 0.0 {
        return None;
    }
    let (style, paragraph) = styles(text);
    if text.spans.is_empty() {
        return Some(layout(text.text, &style, &paragraph));
    }
    let runs: Vec<StyleRun> = text
        .spans
        .iter()
        .map(|span| {
            let mut s = style.clone();
            if let Some(font) = span.font.filter(|f| !f.trim().is_empty()) {
                s.family = resolve_family(font).to_owned();
            }
            if let Some(face) = span.style {
                s.style = face.trim().to_owned();
            }
            if let Some(size) = span.size.filter(|&sz| sz.is_finite() && sz > 0.0) {
                s.size = size;
            }
            if let Some(tracking) = span.tracking.filter(|t| t.is_finite()) {
                s.tracking = tracking;
            }
            if let Some(shift) = span.baseline_shift.filter(|b| b.is_finite()) {
                s.baseline_shift = shift;
            }
            if let Some(underline) = span.underline {
                s.underline = underline;
            }
            if let Some(caps) = span.caps {
                s.caps = caps;
            }
            if let Some(faux_bold) = span.faux_bold {
                s.faux_bold = faux_bold;
            }
            if let Some(faux_italic) = span.faux_italic {
                s.faux_italic = faux_italic;
            }
            StyleRun {
                range: span.range.clone(),
                style: s,
            }
        })
        .collect();
    Some(layout_rich(text.text, &style, &runs, &paragraph))
}

/// The character and paragraph styles `text` is laid out in.
fn styles(text: &Text) -> (TextStyle, ParagraphStyle) {
    let style = TextStyle {
        family: resolve_family(text.font).to_owned(),
        style: text.style.trim().to_owned(),
        size: text.size,
        axes: text.axes.to_vec(),
        features: text.features.to_vec(),
        ..TextStyle::default()
    };
    let paragraph = ParagraphStyle {
        align: match text.justify {
            Justify::Left => Align::Left,
            Justify::Center => Align::Center,
            Justify::Right => Align::Right,
        },
        ..ParagraphStyle::default()
    };
    (style, paragraph)
}

/// The box `[left, top, right, bottom]` that [`draw`] lays `text`'s lines in, placed as it places
/// them: none for text that draws nothing. A glyph may reach a little past it, as an italic's
/// overhang does.
pub fn extent(text: &Text, at: [f32; 2], place: f32) -> Option<[f32; 4]> {
    let laid = laid(text)?;
    let [left, top, right, bottom] = laid.bounds;
    let baseline = at[1] - (top + (bottom - top) * place);
    Some([
        at[0] + left,
        baseline + top,
        at[0] + right,
        baseline + bottom,
    ])
}

/// Fill the glyphs of `laid`, whose coverage `glyphs` is placed at `at`, in `color`, and draw
/// its colour glyphs (emoji) over that in their own colours, all at `opacity`.
#[expect(
    clippy::too_many_arguments,
    reason = "Internal glyph fill helper takes layout, transform, optional run, mask, origin, color, and opacity"
)]
fn fill(
    image: &mut Image,
    laid: &gauge_text::Layout,
    m: &gauge_text::Xform,
    run: Option<u16>,
    mut glyphs: Mask,
    (x, y): (i32, i32),
    color: Rgba,
    opacity: f32,
) {
    let alpha = f32::from(color.a) / 255.0 * opacity.clamp(0.0, 1.0);
    let foreground = [
        f32::from(color.r) / 255.0,
        f32::from(color.g) / 255.0,
        f32::from(color.b) / 255.0,
        1.0,
    ];
    let colors = render::rasterize_color_run(laid, m, run, foreground);
    if let Some((colors, _, _)) = &colors {
        // The fill shows only where no colour glyph covers.
        for (covered, painted) in glyphs.a.iter_mut().zip(&colors.px) {
            *covered = (*covered - painted[3]).max(0.0);
        }
    }
    let shown = Rgba {
        a: (alpha * 255.0).round() as u8,
        ..color
    };
    cover(image, &glyphs, x, y, shown);
    if let Some((colors, cx, cy)) = colors {
        paint(image, &colors, cx, cy, alpha);
    }
}

/// Draw `colors` (premultiplied, sRGB-encoded), placed at `x`, `y`, over `image` in linear light,
/// at `opacity`.
fn paint(image: &mut Image, colors: &ColorImage, x: i32, y: i32, opacity: f32) {
    let w = image.w;
    image
        .px
        .par_chunks_mut(w * 4)
        .enumerate()
        .for_each(|(row_y, row)| {
            let cy = row_y as i32 - y;
            if cy < 0 || cy >= colors.h as i32 {
                return;
            }
            let from = x.max(0);
            let to = (x + colors.w as i32).min(w as i32);
            for px in from..to {
                let p = colors.px[cy as usize * colors.w + (px - x) as usize];
                if p[3] <= 0.0 {
                    continue;
                }
                let a = (p[3] * opacity).min(1.0);
                let paint = [
                    color::to_linear(p[0] / p[3]) * a,
                    color::to_linear(p[1] / p[3]) * a,
                    color::to_linear(p[2] / p[3]) * a,
                    a,
                ];
                let pixel = &mut row[px as usize * 4..px as usize * 4 + 4];
                for k in 0..4 {
                    pixel[k] = paint[k] + pixel[k] * (1.0 - a);
                }
            }
        });
}

/// How a piece of text looks at a moment, against how it would rest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    /// Moved by this many pixels.
    pub offset: [f32; 2],
    /// Scaled and turned about its own middle, clockwise, in radians.
    pub scale: f32,
    pub rotation: f32,
    /// 0 to 1.
    pub opacity: f32,
}

/// Draw `text` over `image` as [`draw`] does, with each glyph looking as `look` says. `look` gets which
/// piece the glyph is of how many, counting characters, or words when `by_word`.
pub fn draw_pieces(
    image: &mut Image,
    text: &Text,
    at: [f32; 2],
    place: f32,
    by_word: bool,
    look: &dyn Fn(usize, usize) -> Piece,
) {
    let Some(laid) = laid(text) else {
        return;
    };
    let [_, top, _, bottom] = laid.bounds;
    let baseline = at[1] - (top + (bottom - top) * place);
    // Which piece each glyph is of: the words or characters that came before where it sets.
    let piece_of = |cluster: usize| -> usize {
        let before = &text.text[..cluster.min(text.text.len())];
        if by_word {
            before.split_whitespace().count()
                - usize::from(!before.is_empty() && !before.ends_with(char::is_whitespace))
        } else {
            before.chars().filter(|c| !c.is_whitespace()).count()
        }
    };
    let pieces = if by_word {
        text.text.split_whitespace().count()
    } else {
        text.text.chars().filter(|c| !c.is_whitespace()).count()
    }
    .max(1);
    // Each piece where it is, and how much of it shows: all their outlines go under all their
    // glyphs, so that one's outline does not cover the glyph before it.
    let mut placed = Vec::new();
    for glyph in &laid.glyphs {
        let piece = look(piece_of(glyph.cluster), pieces);
        if piece.opacity <= 0.0 || piece.scale == 0.0 {
            continue;
        }
        // Rasterizing reads the room to leave from the bounds: an em and a half around its pen.
        let em = glyph.size;
        let single = gauge_text::layout::Layout {
            glyphs: vec![*glyph],
            bounds: [
                glyph.x - em * 0.5,
                glyph.y - em * 1.2,
                glyph.x + em * 1.5,
                glyph.y + em * 0.5,
            ],
            ..Default::default()
        };
        // About the glyph's own middle: half its size along the line, and half its height up.
        let (cx, cy) = (glyph.x + glyph.size * 0.25, glyph.y - glyph.size * 0.35);
        let (sin, cos) = piece.rotation.sin_cos();
        let (a, b, c, d) = (
            cos * piece.scale,
            sin * piece.scale,
            -sin * piece.scale,
            cos * piece.scale,
        );
        let m: gauge_text::raster::Xform = [
            a,
            b,
            c,
            d,
            at[0] + piece.offset[0] + cx - (a * cx + c * cy),
            baseline + piece.offset[1] + cy - (b * cx + d * cy),
        ];
        let (mask, x, y) = render::rasterize(&single, &m);
        placed.push((
            single,
            m,
            mask,
            (x, y),
            piece.opacity,
            run_color(text, glyph.run),
        ));
    }
    if let Some((edge, width)) = text.outline.filter(|(_, width)| *width > 0.0) {
        for (_, _, mask, at, opacity, _) in &placed {
            let alpha = f32::from(edge.a) * opacity.clamp(0.0, 1.0);
            let shown = Rgba {
                a: alpha.round() as u8,
                ..edge
            };
            outline(image, mask, *at, shown, width);
        }
    }
    for (single, m, mask, at, opacity, glyph_color) in placed {
        fill(image, &single, &m, None, mask, at, glyph_color, opacity);
    }
    if !laid.underlines.is_empty() {
        let m_base = render::at(at[0], baseline);
        for (&ul, &run) in laid.underlines.iter().zip(&laid.underline_runs) {
            let run_opacity = laid
                .glyphs
                .iter()
                .filter(|g| g.run == run)
                .map(|g| look(piece_of(g.cluster), pieces).opacity)
                .fold(0.0f32, f32::max);
            if run_opacity <= 0.0 {
                continue;
            }
            let ul_layout = gauge_text::layout::Layout {
                underlines: vec![ul],
                underline_runs: vec![run],
                bounds: [ul[0] - 1.0, ul[1] - 1.0, ul[2] + 1.0, ul[3] + 1.0],
                ..Default::default()
            };
            let (mask, ux, uy) = render::rasterize_run(&ul_layout, &m_base, Some(run));
            fill(
                image,
                &ul_layout,
                &m_base,
                Some(run),
                mask,
                (ux, uy),
                run_color(text, run),
                run_opacity,
            );
        }
    }
}

/// Draw `color` over `image` where `mask`, placed at `x`, `y`, covers.
fn cover(image: &mut Image, mask: &Mask, x: i32, y: i32, color: Rgba) {
    let decode = color::decode_table();
    let alpha = f32::from(color.a) / 255.0;
    let paint = [
        decode[usize::from(color.r)] * alpha,
        decode[usize::from(color.g)] * alpha,
        decode[usize::from(color.b)] * alpha,
        alpha,
    ];
    let w = image.w;
    image
        .px
        .par_chunks_mut(w * 4)
        .enumerate()
        .for_each(|(row_y, row)| {
            let my = row_y as i32 - y;
            if my < 0 || my >= mask.h as i32 {
                return;
            }
            let from = x.max(0);
            let to = (x + mask.w as i32).min(w as i32);
            for px in from..to {
                let covered = mask.a[my as usize * mask.w + (px - x) as usize];
                if covered <= 0.0 {
                    continue;
                }
                let pixel = &mut row[px as usize * 4..px as usize * 4 + 4];
                let keep = 1.0 - paint[3] * covered;
                for k in 0..4 {
                    pixel[k] = paint[k] * covered + pixel[k] * keep;
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rest(_: usize, _: usize) -> Piece {
        Piece {
            offset: [0.0, 0.0],
            scale: 1.0,
            rotation: 0.0,
            opacity: 1.0,
        }
    }

    fn sample<'a>() -> Text<'a> {
        Text {
            text: "Gauge it up",
            font: "sans-serif",
            style: "",
            size: 40.0,
            color: Rgba::WHITE,
            justify: Justify::Center,
            outline: None,
            axes: &[],
            features: &[],
            spans: &[],
        }
    }

    fn ink(image: &Image) -> f32 {
        image
            .px
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| pixel[3])
            .sum()
    }

    #[test]
    fn pieces_at_rest_are_what_plain_text_is() {
        let mut plain = Image::new(400, 100);
        draw(&mut plain, &sample(), [200.0, 50.0], 0.5);
        let mut pieces = Image::new(400, 100);
        draw_pieces(&mut pieces, &sample(), [200.0, 50.0], 0.5, false, &rest);
        let off: f32 = plain
            .px
            .iter()
            .zip(&pieces.px)
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(off < ink(&plain) * 0.02, "{off} of {}", ink(&plain));
    }

    #[test]
    fn rich_spans_paint_distinct_colors_via_layout_rich() {
        let spans = [RichSpan {
            range: 5..10,
            font: None,
            style: Some("Bold"),
            size: Some(48.0),
            color: Some(Rgba::rgb(255, 40, 20)),
            tracking: None,
            baseline_shift: None,
            underline: Some(true),
            caps: None,
            faux_bold: None,
            faux_italic: None,
        }];
        let mut t = sample();
        t.text = "GAUGE RICH!";
        t.color = Rgba::rgb(20, 80, 255);
        t.spans = &spans;
        let mut img = Image::new(400, 120);
        draw(&mut img, &t, [200.0, 60.0], 0.5);
        let (mut blue_px, mut red_px) = (0usize, 0usize);
        for px in img.px.as_chunks::<4>().0 {
            if px[3] > 0.5 {
                if px[2] > px[0] * 2.0 {
                    blue_px += 1;
                } else if px[0] > px[2] * 2.0 {
                    red_px += 1;
                }
            }
        }
        assert!(blue_px > 50 && red_px > 50, "blue={blue_px} red={red_px}");
    }
}
