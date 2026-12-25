//! Setting text into lines: choosing a face for each grapheme (with fallback), ordering mixed
//! directions (the Unicode Bidirectional Algorithm, UAX #9), shaping with OpenType through
//! harfrust (kerning, ligatures, marks, complex scripts), breaking lines where UAX #14 allows,
//! then aligning, justifying, spacing lines, tracking, shifting baselines, capitals and small
//! capitals, and underlining. Finished layouts are cached.
//!
//! **Styled ranges** ([`layout_rich`]): each [`StyleRun`] sets a byte range in its own
//! [`TextStyle`]. Shaping never crosses a style change, a line is as tall as its tallest style,
//! and each [`Glyph`] records which style set it (`run`: 0 for the base style, `i + 1` for
//! `runs[i]`) so that a renderer can give each its own colour.
//!
//! Units are pixels with y pointing down. **Point text** (`ParagraphStyle::width == None`) has
//! its origin on the first baseline at the alignment point: the left end of the line for left and
//! justified text, its middle for centred, its right end for right-aligned. **Area text**
//! (`width == Some(w)`) has its origin at the top-left corner of a box `w` wide, and wraps there.

use std::collections::{hash_map::DefaultHasher, HashMap};
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex, OnceLock, PoisonError,
};

use harfrust::{Buffer, Direction, Feature, ShapeOptions, ShaperFont, Tag};
use unicode_bidi::{BidiInfo, Level, ParagraphInfo};
use unicode_segmentation::UnicodeSegmentation as _;

use crate::fonts::{self, FaceId, Resolved};

/// Capitals: as typed, all in capitals, or lower case set as smaller capitals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Caps {
    #[default]
    Normal,
    All,
    Small,
}

/// Where lines sit across the width (or, in vertical text, along the column).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Align {
    #[default]
    Left,
    Center,
    Right,
    Justify,
}

/// How characters are set.
#[derive(Clone, Debug, PartialEq)]
pub struct TextStyle {
    pub family: String,
    pub style: String,
    /// The em size, in pixels.
    pub size: f32,
    /// Extra space after each cluster, in thousandths of an em.
    pub tracking: f32,
    /// Whether the font's kerning (`kern`) applies.
    pub kerning: bool,
    /// Whether the standard ligatures (`liga`, `clig`) apply.
    pub ligatures: bool,
    /// How far the baseline is raised, in pixels (negative lowers it).
    pub baseline_shift: f32,
    pub faux_bold: bool,
    pub faux_italic: bool,
    pub caps: Caps,
    pub underline: bool,
    /// Settings of a variable font's axes. A face without those axes ignores them.
    pub axes: Vec<fonts::Axis>,
    /// OpenType features switched on or off by tag. They win over the font's own defaults and over
    /// `kerning` and `ligatures`; a face without a feature ignores it.
    pub features: Vec<fonts::Feature>,
}

impl Default for TextStyle {
    fn default() -> Self {
        TextStyle {
            family: String::from(fonts::DEFAULT_FAMILY),
            style: String::from("Regular"),
            size: 100.0,
            tracking: 0.0,
            kerning: true,
            ligatures: true,
            baseline_shift: 0.0,
            faux_bold: false,
            faux_italic: false,
            caps: Caps::default(),
            underline: false,
            axes: Vec::new(),
            features: Vec::new(),
        }
    }
}

/// How paragraphs are set.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParagraphStyle {
    pub align: Align,
    /// Pixels added to the font's own line height between lines.
    pub leading: f32,
    /// The width lines wrap at (area text); None for point text, which never wraps.
    pub width: Option<f32>,
    /// The height of the area-text box: a line that would end below it is dropped, unless it is
    /// the first. None lets the text be as tall as it is.
    pub height: Option<f32>,
    /// The paragraph direction; None takes it from the first strongly directional character.
    pub rtl: Option<bool>,
    /// Set vertically: characters run top to bottom in columns, and each paragraph is a column
    /// left of the one before. Alignment then runs along the column (Left at the top, Center,
    /// Right at the bottom).
    pub vertical: bool,
}

fn hash_f32<H: Hasher>(h: &mut H, v: f32) {
    v.to_bits().hash(h);
}

impl Hash for TextStyle {
    fn hash<H: Hasher>(&self, h: &mut H) {
        let TextStyle {
            family,
            style,
            size,
            tracking,
            kerning,
            ligatures,
            baseline_shift,
            faux_bold,
            faux_italic,
            caps,
            underline,
            axes,
            features,
        } = self;
        family.hash(h);
        style.hash(h);
        for v in [size, tracking, baseline_shift] {
            hash_f32(h, *v);
        }
        for flag in [kerning, ligatures, faux_bold, faux_italic] {
            flag.hash(h);
        }
        caps.hash(h);
        underline.hash(h);
        for (tag, at) in axes {
            tag.hash(h);
            hash_f32(h, *at);
        }
        features.hash(h);
    }
}

impl Hash for ParagraphStyle {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.align.hash(h);
        hash_f32(h, self.leading);
        for extent in [self.width, self.height] {
            extent.map(f32::to_bits).hash(h);
        }
        self.rtl.hash(h);
        self.vertical.hash(h);
    }
}

/// A glyph in place: `(x, y)` is its origin, on its baseline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glyph {
    pub face: FaceId,
    pub id: u32,
    pub x: f32,
    pub y: f32,
    pub size: f32,
    /// Where its cluster starts in the text, in bytes.
    pub cluster: usize,
    pub synth_bold: bool,
    pub synth_italic: bool,
    /// The axis setting of its face ([`fonts::instance`]); 0 for the font as it comes.
    pub instance: u32,
    /// The style that set it: 0 for the base style, `i + 1` for `runs[i]` of [`layout_rich`].
    pub run: u16,
}

/// Bytes of the text set in their own style ([`layout_rich`]). Where runs overlap the later one
/// wins; ranges past the end of the text are cut to it.
#[derive(Clone, Debug, PartialEq)]
pub struct StyleRun {
    pub range: Range<usize>,
    pub style: TextStyle,
}

impl Hash for StyleRun {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.range.hash(h);
        self.style.hash(h);
    }
}

/// One line of a layout.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    /// Its bytes of the text, not counting the newline that ends it.
    pub range: Range<usize>,
    pub baseline: f32,
    /// Where its content starts and how wide it is, trailing spaces left out.
    pub x: f32,
    pub width: f32,
    pub ascent: f32,
    pub descent: f32,
    pub glyphs: Range<usize>,
    /// A caret stop `(byte offset, x)` at each character boundary of the line, by byte offset.
    pub carets: Vec<(usize, f32)>,
}

/// Every style one layout uses, by index: 0 is the base style, `i + 1` is run `i`.
struct StyleTable<'a> {
    styles: Vec<&'a TextStyle>,
    /// The face each style resolves to.
    resolved: Vec<Resolved>,
    /// The axis settings each style is shaped and drawn with ([`fonts::style_axes`]).
    axes: Vec<Vec<fonts::Axis>>,
    /// The weight and slant each style asks of a fallback face.
    asks: Vec<(u16, bool)>,
    /// The style of each byte of the text; None when the whole text is in the base style.
    by_byte: Option<Vec<u16>>,
}

impl<'a> StyleTable<'a> {
    fn new(text: &str, base: &'a TextStyle, runs: &'a [StyleRun]) -> Self {
        let styles: Vec<&TextStyle> = std::iter::once(base)
            .chain(runs.iter().map(|run| &run.style))
            .collect();
        let resolved: Vec<Resolved> = styles
            .iter()
            .map(|s| fonts::resolve(&s.family, &s.style))
            .collect();
        let axes = styles
            .iter()
            .zip(&resolved)
            .map(|(s, r)| fonts::style_axes(r, &s.style, &s.axes))
            .collect();
        let asks = styles
            .iter()
            .zip(&resolved)
            .map(|(s, r)| asked_weight_and_slant(s, r))
            .collect();
        let by_byte = (!runs.is_empty()).then(|| {
            let mut owner = vec![0u16; text.len() + 1];
            for (k, run) in runs.iter().enumerate() {
                let lo = run.range.start.min(text.len());
                let hi = run.range.end.min(text.len());
                let index = u16::try_from(k + 1).unwrap_or(u16::MAX);
                if lo < hi {
                    owner[lo..hi].fill(index);
                }
            }
            owner
        });
        StyleTable {
            styles,
            resolved,
            axes,
            asks,
            by_byte,
        }
    }

    /// The style of the byte at `at`.
    fn style_at(&self, at: usize) -> usize {
        let owner = self.by_byte.as_deref().and_then(|v| v.get(at));
        owner.map_or(0, |&s| usize::from(s))
    }

    /// Whether any byte is set in a style of its own.
    fn rich(&self) -> bool {
        self.by_byte.is_some()
    }
}

/// The weight and slant a style asks for: as its name says, else as its face is, made bold for
/// faux or synthetic bold and italic for any kind of italic.
fn asked_weight_and_slant(s: &TextStyle, r: &Resolved) -> (u16, bool) {
    let face = fonts::face(r.face);
    let named = fonts::style_weight(&s.style).unwrap_or(face.info.weight);
    let weight = match s.faux_bold || r.synth_bold {
        true => named.max(700),
        false => named,
    };
    let italic = fonts::style_italic(&s.style) || face.info.italic || s.faux_italic;
    (weight, italic)
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layout {
    pub glyphs: Vec<Glyph>,
    pub lines: Vec<Line>,
    /// Underlines as rectangles `[x0, y0, x1, y1]`.
    pub underlines: Vec<[f32; 4]>,
    /// The style of each underline, in the same order (see [`Glyph::run`]).
    pub underline_runs: Vec<u16>,
    /// The box `[x0, y0, x1, y1]` round the line boxes; area text spans its whole width.
    pub bounds: [f32; 4],
    /// A face asked for was not found, and another stood in.
    pub missing_font: bool,
    /// Lines were dropped because the box is not tall enough for them.
    pub overflow: bool,
    pub text_len: usize,
    /// Set vertically: one line per grapheme, columns running right to left.
    pub vertical: bool,
}

/// A glyph as harfrust shapes it, in pixels, before it is placed on a line.
struct Shaped {
    face: FaceId,
    instance: u32,
    id: u32,
    /// Byte offset of its cluster within the paragraph.
    cluster: usize,
    advance: f32,
    dx: f32,
    dy: f32,
    size: f32,
}

/// Characters shaped together: one face, direction, capitals size and style.
struct ShapedRun {
    bytes: Range<usize>,
    rtl: bool,
    glyphs: Vec<Shaped>,
    /// Index into the [`StyleTable`].
    style: usize,
}

/// One character of a paragraph and what it is set with.
#[derive(Clone, Copy)]
struct CharSlot {
    byte: usize,
    ch: char,
    /// The character handed to the shaper (after capitals are applied).
    shaped: char,
    face: FaceId,
    rtl: bool,
    /// Set as a small capital.
    small: bool,
    style: usize,
}

/// Whether `c` takes its vertical form in vertical text: CJK, its punctuation and symbols, and
/// full-width forms.
fn uses_vertical_form(c: char) -> bool {
    const RANGES: [(u32, u32); 6] = [
        (0x2E80, 0x9FFF),
        (0xF900, 0xFAFF),
        (0xFE10, 0xFE1F),
        (0xFE30, 0xFE4F),
        (0xFF00, 0xFFEF),
        (0x20000, 0x3FFFF),
    ];
    let cp = u32::from(c);
    RANGES.iter().any(|&(lo, hi)| (lo..=hi).contains(&cp))
}

/// The OpenType features to shape a run with, in the order they apply: vertical forms, the
/// style's kerning and ligature switches, then the features it names, which win.
fn feature_settings(style: &TextStyle, vertical_forms: bool) -> Vec<Feature> {
    let mut settings: Vec<([u8; 4], u32)> = Vec::new();
    if vertical_forms {
        settings.extend([(*b"vert", 1), (*b"vrt2", 1)]);
    }
    if !style.kerning {
        settings.push((*b"kern", 0));
    }
    if !style.ligatures {
        settings.extend([(*b"liga", 0), (*b"clig", 0)]);
    }
    settings.extend(style.features.iter().copied());
    settings
        .iter()
        .map(|(tag, value)| Feature::new(Tag::new(tag), *value, ..))
        .collect()
}

/// Shape `chars` (all in `face`, one direction) at `size` px with the axes set as `axes` say.
fn shape(
    chars: &[CharSlot],
    rtl: bool,
    face: FaceId,
    size: f32,
    style: &TextStyle,
    axes: &[fonts::Axis],
    vertical: bool,
) -> Vec<Shaped> {
    let f = fonts::face(face);
    let Some(font) = f.shaping_font() else {
        return Vec::new();
    };
    // The face at the axis settings asked for, sharing the tables harfrust read from it.
    let varied = if axes.is_empty() {
        None
    } else {
        let at = fonts::settled(axes).map(|(tag, value)| (Tag::new(&tag), value));
        Some(font.instance_builder().variations(at).build())
    };
    let instance = fonts::instance(face, axes);
    let shaper = ShaperFont::new(varied.as_ref().unwrap_or(font));
    let mut buffer = Buffer::new();
    for slot in chars {
        let ch = match slot.shaped {
            '\t' => ' ',
            other => other,
        };
        buffer.push(u32::from(ch), slot.byte as u32);
    }
    let direction = match rtl {
        true => Direction::RightToLeft,
        false => Direction::LeftToRight,
    };
    buffer.set_direction(direction);
    buffer.guess_segment_properties();
    let vertical_forms = vertical && chars.first().is_some_and(|c| uses_vertical_form(c.ch));
    let features = feature_settings(style, vertical_forms);
    // Shaping fails only for a buffer without a direction or one shaped before.
    if harfrust::shape(
        &shaper,
        &mut buffer,
        ShapeOptions::new().features(&features),
    )
    .is_err()
    {
        return Vec::new();
    }
    let px_per_unit = size / f.units_per_em();
    let infos = buffer.glyph_infos();
    let positions = buffer.glyph_positions();
    let mut out = Vec::with_capacity(infos.len());
    for (info, pos) in infos.iter().zip(positions) {
        out.push(Shaped {
            face,
            instance,
            id: info.glyph_id,
            cluster: info.cluster as usize,
            advance: pos.x_advance as f32 * px_per_unit,
            dx: pos.x_offset as f32 * px_per_unit,
            dy: pos.y_offset as f32 * px_per_unit,
            size,
        });
    }
    out
}

/// One line of a paragraph, before it is placed in the layout.
struct ParaLine {
    range: Range<usize>,
    glyphs: Vec<Glyph>,
    carets: Vec<(usize, f32)>,
    content: f32,
    left_trim: f32,
    ascent: f32,
    descent: f32,
    /// Underlined stretches `(x0, x1, style)` on the line (rich layouts only).
    underlines: Vec<(f32, f32, u16)>,
}

/// The synthetic bold and italic of glyphs of style `si` drawn in `face`. In the style's own face
/// they are what resolving it, or its faux styles, ask for. A fallback face is also made bold when
/// it is lighter than the style asks and italic when it is upright and the style is not, unless it
/// has the axis for that; a fallback face that draws in colour gets neither.
fn synthetic_style(table: &StyleTable, si: usize, face: FaceId) -> (bool, bool) {
    let style = table.styles[si];
    let own = table.resolved[si];
    let bold = own.synth_bold || style.faux_bold;
    let italic = own.synth_italic || style.faux_italic;
    if face == own.face {
        return (bold, italic);
    }
    let fallback = fonts::face(face);
    if fallback.info.color {
        return (false, false);
    }
    let (weight, slant) = table.asks[si];
    let axes = fallback.axes();
    let has_axis = |tag: &[u8; 4]| axes.iter().any(|a| &a.tag == tag);
    let thin = weight >= 600 && fallback.info.weight <= 500 && !has_axis(b"wght");
    let upright = slant && !fallback.info.italic && !has_axis(b"ital");
    (bold || thin, italic || upright)
}

/// Small capitals are full capitals at this fraction of the size.
const SMALL_CAPS_SCALE: f32 = 0.78;

/// `c` in upper case where that is a single character; else `c` itself.
fn upper_single(c: char) -> char {
    let mut upper = c.to_uppercase();
    let first = upper.next();
    match (first, upper.next()) {
        (Some(u), None) => u,
        _ => c,
    }
}

/// The paragraph's characters, each with its capitals, its style's face and its direction.
fn char_slots(text: &str, base: usize, table: &StyleTable, bidi: &BidiInfo) -> Vec<CharSlot> {
    text.char_indices()
        .map(|(byte, ch)| {
            let style = table.style_at(base + byte);
            let (shaped, small) = match table.styles[style].caps {
                Caps::All => (upper_single(ch), false),
                Caps::Small if ch.is_lowercase() => (upper_single(ch), true),
                Caps::Normal | Caps::Small => (ch, false),
            };
            CharSlot {
                byte,
                ch,
                shaped,
                face: table.resolved[style].face,
                rtl: bidi.levels[byte].is_rtl(),
                small,
                style,
            }
        })
        .collect()
}

/// Give each grapheme cluster one face for all its characters (an emoji sequence, a base with its
/// marks, a character with its variation selector), falling back where its style's face lacks it.
/// Clusters that start with white space keep their style's face.
fn choose_faces(text: &str, slots: &mut [CharSlot], table: &StyleTable) {
    let mut from = 0;
    for (start, grapheme) in text.grapheme_indices(true) {
        let end = start + grapheme.len();
        let count = slots[from..].iter().take_while(|s| s.byte < end).count();
        let members = &mut slots[from..from + count];
        from += count;
        let Some(&lead) = members.first() else {
            continue;
        };
        if lead.shaped.is_whitespace() {
            continue;
        }
        let cluster: Vec<char> = members.iter().map(|s| s.shaped).collect();
        let face = fonts::face_for_cluster(&cluster, lead.face, table.asks[lead.style]);
        for slot in members {
            slot.face = face;
        }
    }
}

/// Shape the paragraph in runs of characters that share face, direction, capitals size and style,
/// adding each style's tracking after every cluster.
fn shape_paragraph(slots: &[CharSlot], table: &StyleTable, vertical: bool) -> Vec<ShapedRun> {
    let same_run = |a: &CharSlot, b: &CharSlot| {
        (a.face, a.rtl, a.small, a.style) == (b.face, b.rtl, b.small, b.style)
    };
    let mut runs = Vec::new();
    for group in slots.chunk_by(same_run) {
        let (Some(first), Some(last)) = (group.first(), group.last()) else {
            continue;
        };
        let style = table.styles[first.style];
        let size = match first.small {
            true => style.size * SMALL_CAPS_SCALE,
            false => style.size,
        };
        let axes = &table.axes[first.style];
        let mut glyphs = shape(group, first.rtl, first.face, size, style, axes, vertical);
        if style.tracking != 0.0 {
            let extra = style.tracking * style.size / 1000.0;
            // After the last glyph of each cluster.
            let mut next_cluster = None;
            for g in glyphs.iter_mut().rev() {
                if next_cluster != Some(g.cluster) {
                    g.advance += extra;
                }
                next_cluster = Some(g.cluster);
            }
        }
        runs.push(ShapedRun {
            bytes: first.byte..last.byte + last.ch.len_utf8(),
            rtl: first.rtl,
            glyphs,
            style: first.style,
        });
    }
    runs
}

/// The advance of each cluster, at the byte its cluster starts.
struct Advances<'t> {
    text: &'t str,
    at: Vec<f32>,
}

impl<'t> Advances<'t> {
    fn new(text: &'t str, runs: &[ShapedRun]) -> Self {
        let mut at = vec![0.0f32; text.len() + 1];
        for g in runs.iter().flat_map(|r| &r.glyphs) {
            at[g.cluster.min(text.len())] += g.advance;
        }
        Advances { text, at }
    }

    /// The width of `bytes`.
    fn width(&self, bytes: Range<usize>) -> f32 {
        self.at[bytes].iter().sum()
    }

    /// Where `bytes` ends without its trailing white space, and how wide that white space is.
    fn trailing_space(&self, bytes: &Range<usize>) -> (usize, f32) {
        self.text[bytes.clone()]
            .char_indices()
            .rev()
            .take_while(|(_, c)| c.is_whitespace())
            .fold((bytes.end, 0.0), |(_, w), (off, _)| {
                let at = bytes.start + off;
                (at, w + self.at[at])
            })
    }
}

/// The lines of a paragraph, as byte ranges. Without a width it is one line. With one, each line
/// runs to the last break opportunity (UAX #14) at which it still fits, trailing spaces aside; a
/// line with no such opportunity runs on to its first.
fn break_lines(text: &str, adv: &Advances, width: Option<f32>) -> Vec<Range<usize>> {
    let mut lines = Vec::new();
    let Some(max) = width else {
        lines.push(0..text.len());
        return lines;
    };
    let mut start = 0usize;
    let mut fallback: Option<usize> = None;
    for (opportunity, _) in unicode_linebreak::linebreaks(text) {
        if let Some(previous) = fallback {
            let (content_end, _) = adv.trailing_space(&(start..opportunity));
            let fits = adv.width(start..content_end) <= max;
            if !fits {
                lines.push(start..previous);
                start = previous;
            }
        }
        fallback = Some(opportunity);
    }
    lines.push(start..text.len());
    lines.retain(|r| !r.is_empty());
    if lines.is_empty() {
        lines.push(0..text.len());
    }
    lines
}

/// What laying out one paragraph needs at hand.
struct Paragraph<'a> {
    text: &'a str,
    /// Where it starts in the whole text.
    base: usize,
    table: &'a StyleTable<'a>,
    para: &'a ParagraphStyle,
    bidi: &'a BidiInfo<'a>,
    info: &'a ParagraphInfo,
    runs: &'a [ShapedRun],
    adv: &'a Advances<'a>,
    /// Metrics of the base style's face at its size.
    metrics: fonts::VMetrics,
}

impl Paragraph<'_> {
    /// Set the line `bytes`, the `index`th of `count`.
    fn line(&self, bytes: Range<usize>, index: usize, count: usize) -> ParaLine {
        let (text, base, table) = (self.text, self.base, self.table);
        let (content_end, trailing) = self.adv.trailing_space(&bytes);
        let content = self.adv.width(bytes.start..content_end);
        // Justified lines, all but the last, share the slack among their spaces.
        let mut space_extra = 0.0;
        if self.para.align == Align::Justify
            && index + 1 < count
            && let Some(max) = self.para.width
        {
            let spaces = text[bytes.start..content_end].matches(' ').count();
            if spaces > 0 {
                space_extra = ((max - content) / spaces as f32).max(0.0);
            }
        }
        // Glyphs in visual order, and the span each cluster takes on the line.
        let (levels, visual) = self.bidi.visual_runs(self.info, bytes.clone());
        let mut pen = 0.0f32;
        let mut glyphs = Vec::new();
        let mut spans: HashMap<usize, (f32, f32, bool)> = HashMap::new();
        for piece in visual {
            let mut overlapping: Vec<&ShapedRun> = self
                .runs
                .iter()
                .filter(|r| r.bytes.start < piece.end && r.bytes.end > piece.start)
                .collect();
            if levels[piece.start].is_rtl() {
                overlapping.reverse();
            }
            for run in overlapping {
                let si = run.style;
                let style = table.styles[si];
                let face = run
                    .glyphs
                    .first()
                    .map_or(table.resolved[si].face, |g| g.face);
                let (synth_bold, synth_italic) = synthetic_style(table, si, face);
                for g in run.glyphs.iter().filter(|g| piece.contains(&g.cluster)) {
                    let from = pen;
                    glyphs.push(Glyph {
                        face: g.face,
                        id: g.id,
                        x: pen + g.dx,
                        y: -g.dy - style.baseline_shift,
                        size: g.size,
                        cluster: base + g.cluster,
                        synth_bold,
                        synth_italic,
                        instance: g.instance,
                        run: si as u16,
                    });
                    pen += g.advance;
                    let widened = space_extra > 0.0
                        && text[g.cluster..].starts_with(' ')
                        && g.cluster < content_end;
                    if widened {
                        pen += space_extra;
                    }
                    let span = spans.entry(g.cluster).or_insert((from, pen, run.rtl));
                    span.0 = span.0.min(from);
                    span.1 = span.1.max(pen);
                }
            }
        }
        let mut starts: Vec<usize> = spans.keys().copied().collect();
        starts.sort_unstable();
        let mut carets = self.carets(&bytes, &starts, &spans);
        // The caret after the line's last character: at the end its cluster reads towards.
        let end_x = match text[bytes.clone()].char_indices().next_back() {
            None => 0.0,
            Some((off, _)) => {
                let last = bytes.start + off;
                match starts.iter().rev().find(|&&s| s <= last) {
                    Some(s) => {
                        let (x0, x1, rtl) = spans[s];
                        if rtl {
                            x0
                        } else {
                            x1
                        }
                    }
                    None => pen,
                }
            }
        };
        carets.push((base + bytes.end, end_x));
        carets.sort_by_key(|&(at, _)| at);
        carets.dedup_by_key(|&mut (at, _)| at);
        let underlines = if table.rich() {
            self.underlined(&starts, &spans, content_end)
        } else {
            Vec::new()
        };
        // Fallback faces, and in rich text other sizes, may reach further up or down.
        let (mut ascent, mut descent) = (self.metrics.ascent, self.metrics.descent);
        let base_style = table.styles[0];
        for g in &glyphs {
            let other_face = g.face != table.resolved[0].face;
            if other_face || (table.rich() && g.size != base_style.size) {
                let m = fonts::face(g.face).metrics(g.size);
                ascent = ascent.max(m.ascent);
                descent = descent.max(m.descent);
            }
        }
        let width = match space_extra > 0.0 {
            true => self.para.width.unwrap_or(content),
            false => content,
        };
        ParaLine {
            range: base + bytes.start..base + bytes.end,
            glyphs,
            carets,
            content: width,
            left_trim: if self.info.level.is_rtl() {
                trailing
            } else {
                0.0
            },
            ascent,
            descent,
            underlines,
        }
    }

    /// A caret stop at each character of each cluster, the cluster's span shared evenly among
    /// its characters in its reading direction.
    fn carets(
        &self,
        bytes: &Range<usize>,
        starts: &[usize],
        spans: &HashMap<usize, (f32, f32, bool)>,
    ) -> Vec<(usize, f32)> {
        let chars: Vec<usize> = self.text[bytes.clone()]
            .char_indices()
            .map(|(off, _)| bytes.start + off)
            .collect();
        let mut carets = Vec::new();
        for (k, &start) in starts.iter().enumerate() {
            let (x0, x1, rtl) = spans[&start];
            let end = starts.get(k + 1).copied().unwrap_or(bytes.end);
            let lo = chars.partition_point(|&b| b < start);
            let hi = chars.partition_point(|&b| b < end).max(lo);
            let members = &chars[lo..hi];
            let share = members.len().max(1) as f32;
            for (i, &b) in members.iter().enumerate() {
                let f = i as f32 / share;
                let x = if rtl {
                    x1 - (x1 - x0) * f
                } else {
                    x0 + (x1 - x0) * f
                };
                carets.push((self.base + b, x));
            }
        }
        carets
    }

    /// The stretches of the line set in underlined styles, neighbouring clusters of one style
    /// joined, left to right. Trailing white space is not underlined.
    fn underlined(
        &self,
        starts: &[usize],
        spans: &HashMap<usize, (f32, f32, bool)>,
        content_end: usize,
    ) -> Vec<(f32, f32, u16)> {
        let mut pieces: Vec<(f32, f32, u16)> = Vec::new();
        for &start in starts.iter().filter(|&&s| s < content_end) {
            let si = self.table.style_at(self.base + start);
            if self.table.styles[si].underline {
                let (x0, x1, _) = spans[&start];
                pieces.push((x0, x1, si as u16));
            }
        }
        pieces.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut joined: Vec<(f32, f32, u16)> = Vec::new();
        for piece in pieces {
            if let Some(last) = joined.last_mut()
                && last.2 == piece.2
                && (piece.0 - last.1).abs() < 0.01
            {
                last.1 = last.1.max(piece.1);
            } else {
                joined.push(piece);
            }
        }
        joined
    }
}

/// Lay out one paragraph (it holds no newline), which starts at byte `base` of the whole text.
fn paragraph(text: &str, base: usize, table: &StyleTable, para: &ParagraphStyle) -> Vec<ParaLine> {
    let base_style = table.styles[0];
    let metrics = fonts::face(table.resolved[0].face).metrics(base_style.size);
    if text.is_empty() {
        return vec![ParaLine {
            range: base..base,
            glyphs: Vec::new(),
            carets: vec![(base, 0.0)],
            content: 0.0,
            left_trim: 0.0,
            ascent: metrics.ascent,
            descent: metrics.descent,
            underlines: Vec::new(),
        }];
    }
    let level = para.rtl.map(|rtl| match rtl {
        true => Level::rtl(),
        false => Level::ltr(),
    });
    let bidi = BidiInfo::new(text, level);
    let mut slots = char_slots(text, base, table, &bidi);
    choose_faces(text, &mut slots, table);
    let runs = shape_paragraph(&slots, table, para.vertical);
    let adv = Advances::new(text, &runs);
    let lines = break_lines(text, &adv, para.width);
    let p = Paragraph {
        text,
        base,
        table,
        para,
        bidi: &bidi,
        info: &bidi.paragraphs[0],
        runs: &runs,
        adv: &adv,
        metrics,
    };
    let count = lines.len();
    lines
        .into_iter()
        .enumerate()
        .map(|(index, bytes)| p.line(bytes, index, count))
        .collect()
}

/// The paragraphs of `text`, split at `\n` with a `\r` before it dropped, each with the byte it
/// starts at.
fn paragraphs(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.split('\n').scan(0usize, |at, p| {
        let start = *at;
        *at += p.len() + 1;
        Some((start, p.strip_suffix('\r').unwrap_or(p)))
    })
}

/// The layout of `text`, whose paragraphs are separated by `\n`, without the cache.
pub fn layout_uncached(text: &str, style: &TextStyle, para: &ParagraphStyle) -> Layout {
    layout_rich_uncached(text, style, &[], para)
}

/// [`layout_uncached`] with [`StyleRun`]s over the base `style`.
pub fn layout_rich_uncached(
    text: &str,
    style: &TextStyle,
    runs: &[StyleRun],
    para: &ParagraphStyle,
) -> Layout {
    let table = StyleTable::new(text, style, runs);
    let pm = fonts::face(table.resolved[0].face).metrics(style.size);
    let natural = pm.ascent + pm.descent + pm.line_gap;
    let line_h = natural.max(style.size * 0.5) + para.leading;
    let out = Layout {
        missing_font: table.resolved.iter().any(|r| r.missing),
        text_len: text.len(),
        ..Layout::default()
    };
    if para.vertical {
        return layout_vertical(text, &table, para, line_h, out);
    }
    let mut lines = Vec::new();
    for (start, p) in paragraphs(text) {
        lines.extend(paragraph(p, start, &table, para));
    }
    stack_lines(lines, &table, para, &pm, line_h, out)
}

/// Place horizontal lines one under another, aligned, and add their underlines and bounds.
fn stack_lines(
    lines: Vec<ParaLine>,
    table: &StyleTable,
    para: &ParagraphStyle,
    pm: &fonts::VMetrics,
    line_h: f32,
    mut out: Layout,
) -> Layout {
    let style = table.styles[0];
    let rich = table.rich();
    let mut baseline = match para.width {
        None => 0.0,
        Some(_) if rich => lines.first().map_or(pm.ascent, |l| l.ascent),
        Some(_) => pm.ascent,
    };
    let box_height = para.width.and(para.height);
    let mut above = 0.0f32;
    for (i, line) in lines.into_iter().enumerate() {
        if i > 0 {
            // In rich text a line with a larger style is pushed further down.
            baseline += match rich {
                true => line_h.max(above + line.ascent + para.leading),
                false => line_h,
            };
            if box_height.is_some_and(|h| baseline + line.descent > h + 0.01) {
                out.overflow = true;
                break;
            }
        }
        above = line.descent;
        let aligned = match (para.width, para.align) {
            (_, Align::Left | Align::Justify) => 0.0,
            (None, Align::Center) => -line.content / 2.0,
            (None, Align::Right) => -line.content,
            (Some(w), Align::Center) => (w - line.content) / 2.0,
            (Some(w), Align::Right) => w - line.content,
        };
        let shift = aligned - line.left_trim;
        let first_glyph = out.glyphs.len();
        out.glyphs.extend(line.glyphs.into_iter().map(|g| Glyph {
            x: g.x + shift,
            y: g.y + baseline,
            ..g
        }));
        let x = shift + line.left_trim;
        if rich {
            for &(x0, x1, si) in &line.underlines {
                let st = table.styles[usize::from(si)];
                let um = fonts::face(table.resolved[usize::from(si)].face).metrics(st.size);
                let y = baseline - st.baseline_shift + um.underline_pos;
                out.underlines
                    .push([x0 + shift, y, x1 + shift, y + um.underline_thickness]);
                out.underline_runs.push(si);
            }
        } else if style.underline && line.content > 0.0 {
            let y = baseline - style.baseline_shift + pm.underline_pos;
            out.underlines
                .push([x, y, x + line.content, y + pm.underline_thickness]);
            out.underline_runs.push(0);
        }
        out.lines.push(Line {
            range: line.range,
            baseline,
            x,
            width: line.content,
            ascent: line.ascent,
            descent: line.descent,
            glyphs: first_glyph..out.glyphs.len(),
            carets: shifted(line.carets, shift),
        });
    }
    let mut left = f32::MAX;
    let mut right = f32::MIN;
    for l in &out.lines {
        left = left.min(l.x);
        right = right.max(l.x + l.width);
    }
    if let Some(w) = para.width {
        left = 0.0;
        right = right.max(w);
    }
    if let (Some(top), Some(bottom)) = (out.lines.first(), out.lines.last()) {
        out.bounds = [
            left,
            top.baseline - top.ascent,
            right.max(left),
            bottom.baseline + bottom.descent,
        ];
    }
    if let Some(h) = box_height {
        // A box of a set height is its own bounds, whatever it holds.
        out.bounds[1] = 0.0;
        out.bounds[3] = h.max(0.0);
    }
    out
}

fn shifted(carets: Vec<(usize, f32)>, by: f32) -> Vec<(usize, f32)> {
    carets.into_iter().map(|(at, x)| (at, x + by)).collect()
}

/// Vertical text: every grapheme becomes a line of its own (so carets, hit testing and selection
/// need nothing new), centred in its column, the lines stacked downwards and the columns, one per
/// paragraph, running leftwards.
fn layout_vertical(
    text: &str,
    table: &StyleTable,
    para: &ParagraphStyle,
    col_w: f32,
    mut out: Layout,
) -> Layout {
    let style = table.styles[0];
    let pm = fonts::face(table.resolved[0].face).metrics(style.size);
    let cell_h = (pm.ascent + pm.descent).max(style.size * 0.5);
    let row = cell_h + style.tracking * style.size / 1000.0;
    let cell_para = ParagraphStyle {
        vertical: true,
        ..ParagraphStyle::default()
    };
    out.vertical = true;
    let rich = table.rich();
    let mut columns = 0usize;
    for (col, (start, p)) in paragraphs(text).enumerate() {
        columns = col + 1;
        let mut cells: Vec<ParaLine> = Vec::new();
        if p.is_empty() {
            cells.extend(paragraph("", start, table, &cell_para));
        }
        for (off, grapheme) in p.grapheme_indices(true) {
            cells.extend(paragraph(grapheme, start + off, table, &cell_para));
        }
        let column_h = row * cells.len() as f32;
        let top = match para.align {
            Align::Center => -column_h / 2.0,
            Align::Right => -column_h,
            Align::Left | Align::Justify => 0.0,
        };
        let centre = -(col as f32) * col_w;
        for (k, cell) in cells.into_iter().enumerate() {
            let baseline = top + row * k as f32;
            let shift = centre - cell.content / 2.0 - cell.left_trim;
            let first_glyph = out.glyphs.len();
            for mut g in cell.glyphs {
                g.x += shift;
                // A vertical form hangs from its vertical origin (OpenType VORG, or vmtx), which
                // for punctuation is not where the horizontal ascent would put it.
                let vertical_form = text
                    .get(g.cluster..)
                    .and_then(|rest| rest.chars().next())
                    .is_some_and(uses_vertical_form);
                let hang = vertical_form
                    .then(|| fonts::face(g.face).vertical_origin(g.id, g.size))
                    .flatten();
                match hang {
                    Some(origin) => g.y += baseline - cell.ascent + origin,
                    None => g.y += baseline,
                }
                out.glyphs.push(g);
            }
            // Underlines run down the right of the cell, which is "below" in vertical-rl.
            let cell_top = baseline - cell.ascent;
            if rich {
                for &(_, x1, si) in &cell.underlines {
                    let st = table.styles[usize::from(si)];
                    let um = fonts::face(table.resolved[usize::from(si)].face).metrics(st.size);
                    let x = x1 + shift - st.baseline_shift + um.underline_pos;
                    out.underlines
                        .push([x, cell_top, x + um.underline_thickness, cell_top + row]);
                    out.underline_runs.push(si);
                }
            } else if style.underline && cell.content > 0.0 {
                let x = shift + cell.left_trim + cell.content + pm.underline_pos;
                out.underlines
                    .push([x, cell_top, x + pm.underline_thickness, cell_top + row]);
                out.underline_runs.push(0);
            }
            out.lines.push(Line {
                range: cell.range,
                baseline,
                x: shift + cell.left_trim,
                width: cell.content,
                ascent: cell.ascent,
                descent: cell.descent,
                glyphs: first_glyph..out.glyphs.len(),
                carets: shifted(cell.carets, shift),
            });
        }
    }
    let top = out
        .lines
        .iter()
        .fold(f32::MAX, |t, l| t.min(l.baseline - l.ascent));
    let bottom = out
        .lines
        .iter()
        .fold(f32::MIN, |b, l| b.max(l.baseline + l.descent));
    let leftmost = -(columns.max(1) as f32 - 0.5) * col_w;
    out.bounds = [leftmost, top, col_w / 2.0, bottom.max(top)];
    out
}

/// Finished layouts by the hash of what made them, each with when it was last used.
type LayoutCache = HashMap<u64, (u64, Arc<Layout>)>;

/// The most layouts kept; past it the least recently used quarter is let go.
const LAYOUT_CACHE_LIMIT: usize = 512;

fn layout_cache() -> &'static Mutex<LayoutCache> {
    static CACHE: OnceLock<Mutex<LayoutCache>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// The layout of `text`, from the cache when the same text was laid out in the same styles.
pub fn layout(text: &str, style: &TextStyle, para: &ParagraphStyle) -> Arc<Layout> {
    layout_rich(text, style, &[], para)
}

/// [`layout`] with [`StyleRun`]s over the base `style`, cached by all of them.
pub fn layout_rich(
    text: &str,
    style: &TextStyle,
    runs: &[StyleRun],
    para: &ParagraphStyle,
) -> Arc<Layout> {
    static TICK: AtomicU64 = AtomicU64::new(0);
    let key = {
        let mut hasher = DefaultHasher::new();
        text.hash(&mut hasher);
        style.hash(&mut hasher);
        para.hash(&mut hasher);
        runs.hash(&mut hasher);
        hasher.finish()
    };
    let now = TICK.fetch_add(1, Ordering::Relaxed);
    {
        let mut cache = layout_cache()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some((used, made)) = cache.get_mut(&key) {
            *used = now;
            return Arc::clone(made);
        }
    }
    let made = Arc::new(layout_rich_uncached(text, style, runs, para));
    let mut cache = layout_cache()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if cache.len() >= LAYOUT_CACHE_LIMIT {
        let mut uses: Vec<u64> = cache.values().map(|&(used, _)| used).collect();
        uses.sort_unstable();
        let oldest_kept = uses[uses.len() / 4];
        cache.retain(|_, (used, _)| *used > oldest_kept);
    }
    cache.insert(key, (now, Arc::clone(&made)));
    made
}

/// How wide `text` is set as point text: its widest line.
pub fn measure(text: &str, style: &TextStyle) -> f32 {
    let laid = layout(text, style, &ParagraphStyle::default());
    laid.lines.iter().fold(0.0, |widest, l| widest.max(l.width))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bidi_reorders_rtl_runs() {
        // Hebrew reads right to left: its first letter in the text is its rightmost on the line.
        let text = "ab \u{5d0}\u{5d1}\u{5d2} cd";
        let style = TextStyle {
            size: 40.0,
            ..TextStyle::default()
        };
        let laid = layout(text, &style, &ParagraphStyle::default());
        let x_at = |byte: usize| laid.glyphs.iter().find(|g| g.cluster == byte).unwrap().x;
        let alef = text.find('\u{5d0}').unwrap();
        let gimel = text.find('\u{5d2}').unwrap();
        let c = text.find('c').unwrap();
        assert!(x_at(alef) > x_at(gimel), "alef right of gimel");
        assert!(x_at(0) < x_at(gimel) && x_at(alef) < x_at(c));
    }
}
