//! Text a viewer cannot read: titles and captions outside title safe, text
//! boxes drawn over each other, captions that go by too fast, flash
//! up too briefly, or follow each other too closely, and, from rendered
//! frames, text too faint against what is behind it.
//!
//! Boxes are laid out by `gauge-text` exactly as the compositor lays them
//! out (`gauge-compose` `draw.rs`, through `gauge-draw` `text::draw`): a
//! caption is Inter at 4.5% of the frame height (at least 12 px), centred,
//! its bottom at 95% of the frame; a title is its font, in the face its
//! `style` and `weight` pick, at `size` frame heights at its axes, centred on
//! the frame, then cropped, scaled, rotated, and moved like any picture. A box
//! is the layout's line boxes, not its ink. Text no installed font can draw is
//! found as it is laid out (`undrawable`).

use crate::qc::{Finding, Rect};
use gauge_lang::Clock;
use gauge_model::{
    Catalog, Clip, Content, Domain, Param, Project, Rgba, Sequence, Time, TrackKind, Value,
};
use gauge_text::fonts::{self, Axis, Feature};
use gauge_text::{layout, Align, ParagraphStyle, TextStyle};

// What a caption is held to, which `captions` goes by as it makes them.
use gauge_lang::caption_characters as characters;
pub use gauge_lang::{CAPTION_GAP_FRAMES, READING_SPEED, SHORT_CAPTION_SIXTHS};
/// The part of the frame titles and captions stay inside.
pub const TITLE_SAFE: f64 = 0.90;

/// How much lighter than what is behind it text has to be, or darker, as a ratio of relative
/// luminance: WCAG's least for text this large.
pub const LEAST_CONTRAST: f64 = 3.0;
/// How much of its ink may be faint before a text is: a little of it over a highlight still reads.
const FAINT_SHARE: f64 = 0.2;
/// A channel apart, in code values of 255, for a pixel to be said to be changed by the text.
const INK: u8 = 8;
/// How much light a pixel of a text drawn white on nothing has to give to be one of its glyphs.
const GLYPH: f64 = 0.25;
/// How many moments of a clip its contrast is read at, a little in from each end and in its middle.
const CONTRAST_MOMENTS: usize = 3;
/// How far past its box a text's outline or shadow is looked for, as a share of the frame's height.
const CONTRAST_MARGIN: f64 = 0.01;
/// The height frames are drawn at to read text against what is behind it. Half of a 1080p frame draws a
/// caption's strokes a few pixels wide.
const CONTRAST_HEIGHT: f64 = 540.0;
/// The most frames a contrast check draws at a time; three for each moment of each clip it reads.
const MOST_CONTRAST_FRAMES: usize = 360;

/// Pixels a box may reach past title safe, or into another box, without a
/// finding: what rounding to whole pixels moves.
const TOLERANCE: f64 = 0.5;
/// The most frames sampled when a title's placement animates.
const MAX_SAMPLES: i64 = 240;
/// What generic font names stand for, as the compositor resolves them.
const GENERIC: &[(&str, &str)] = &[
    ("sans-serif", "Inter"),
    ("serif", "Noto Serif"),
    ("monospace", "JetBrains Mono"),
];
/// The placement properties of a picture, as the compositor reads them.
const GEOMETRY: [&str; 14] = [
    "crop_l",
    "crop_r",
    "crop_t",
    "crop_b",
    "scale",
    "scale_x",
    "scale_y",
    "rotation",
    "anchor_x",
    "anchor_y",
    "x",
    "y",
    "skew",
    "skew_axis",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Caption,
    Title,
}

#[derive(Clone, Copy)]
enum TextSource<'a> {
    Legacy(&'a Clip),
    Overlay(&'a gauge_model::world::OutputOverlay),
}

/// A clip or Layer-E overlay that puts text on the picture.
struct Shown<'a> {
    source: TextSource<'a>,
    id: &'a str,
    start: Time,
    duration: Time,
    kind: Kind,
    text: &'a str,
}

impl Shown<'_> {
    fn end(&self) -> Time {
        self.start + self.duration
    }

    fn time_at(&self, at: Time) -> Time {
        match self.source {
            TextSource::Legacy(clip) => clip.time_at(at),
            TextSource::Overlay(ov) => Time::from_flicks((at.flicks() - ov.start_flicks).max(0)),
        }
    }

    fn describe(&self) -> String {
        let kind = match self.kind {
            Kind::Caption => "caption",
            Kind::Title => "title",
        };
        if let TextSource::Legacy(clip) = self.source
            && let Some(name) = &clip.name
            && !name.trim().is_empty()
        {
            return format!("{kind} \"{}\" (`{}`)", name.trim(), self.id);
        }
        format!("{kind} `{}`", self.id)
    }

    /// Whether the box moves or changes size while the item plays.
    fn animated(&self) -> bool {
        if self.kind != Kind::Title {
            return false;
        }
        match self.source {
            TextSource::Legacy(clip) => {
                GEOMETRY
                    .iter()
                    .any(|name| clip.props.get(*name).is_some_and(Param::varies))
                    || axes_keyed(clip)
            }
            TextSource::Overlay(ov) => {
                GEOMETRY
                    .iter()
                    .any(|name| ov.params.get(*name).is_some_and(Param::varies))
                    || overlay_axes(ov).any(|(_, p)| p.varies())
            }
        }
    }

    /// The box at sequence time `at`, in pixels of the frame:
    /// `[left, top, right, bottom]`.
    fn bounds(&self, sequence: &Sequence, at: Time) -> Option<[f64; 4]> {
        match (self.kind, self.source) {
            (Kind::Caption, _) => caption_box(sequence, self.text),
            (Kind::Title, TextSource::Legacy(clip)) => title_box(sequence, clip, clip.time_at(at)),
            (Kind::Title, TextSource::Overlay(ov)) => {
                overlay_title_box(sequence, ov, self.time_at(at))
            }
        }
    }

    fn font_and_style(&self) -> (String, String) {
        match (self.kind, self.source) {
            (Kind::Caption, _) => ("sans-serif".to_owned(), String::new()),
            (Kind::Title, TextSource::Legacy(clip)) => title_font(clip),
            (Kind::Title, TextSource::Overlay(ov)) => overlay_font(ov),
        }
    }
}

/// The clips and Layer-E overlays of `sequence` whose text shows.
fn shown(sequence: &Sequence) -> Vec<Shown<'_>> {
    let mut shown = Vec::new();
    if let Some(out) = sequence.world.as_ref().and_then(|w| w.output.as_ref()) {
        for ov in out
            .overlays
            .iter()
            .filter(|ov| ov.enabled && ov.opacity > 0.0)
        {
            let text = ov.text.as_deref().or_else(|| match ov.params.get("text") {
                Some(Param::Static(Value::Text(t))) => Some(t.as_str()),
                _ => None,
            });
            let Some(text) = text.filter(|t| !t.trim().is_empty()) else {
                continue;
            };
            let kind = match ov.kind {
                gauge_model::world::OverlayKind::Subtitle => Kind::Caption,
                gauge_model::world::OverlayKind::Title => Kind::Title,
                _ => continue,
            };
            shown.push(Shown {
                source: TextSource::Overlay(ov),
                id: ov.id.as_str(),
                start: Time::from_flicks(ov.start_flicks),
                duration: Time::from_flicks(ov.duration_flicks.max(0)),
                kind,
                text,
            });
        }
    }
    for track in sequence.tracks.iter().filter(|track| track.enabled) {
        for clip in track.clips.iter().filter(|clip| clip.enabled) {
            let item = match (&track.kind, &clip.content) {
                (TrackKind::Subtitle, Content::Caption { text }) => Shown {
                    source: TextSource::Legacy(clip),
                    id: clip.id.as_str(),
                    start: clip.start,
                    duration: clip.duration,
                    kind: Kind::Caption,
                    text,
                },
                (TrackKind::Video, Content::Generator { fx, params, .. })
                    if fx.as_str() == "title" =>
                {
                    let Some(Param::Static(Value::Text(text))) = params.get("text") else {
                        continue;
                    };
                    if matches!(clip.props.get("opacity"), Some(Param::Static(Value::Number(o))) if *o <= 0.0)
                    {
                        continue;
                    }
                    Shown {
                        source: TextSource::Legacy(clip),
                        id: clip.id.as_str(),
                        start: clip.start,
                        duration: clip.duration,
                        kind: Kind::Title,
                        text,
                    }
                }
                _ => continue,
            };
            if !item.text.trim().is_empty() {
                shown.push(item);
            }
        }
    }
    shown
}

/// A title's font axes as they stand, by tag and name.
fn title_axes(clip: &Clip) -> impl Iterator<Item = ([u8; 4], &Param)> {
    let params = match &clip.content {
        Content::Generator { params, .. } => Some(params),
        _ => None,
    };
    gauge_model::TITLE_AXES.iter().filter_map(move |tag| {
        let name = std::str::from_utf8(tag).ok()?;
        Some((*tag, params?.get(name)?))
    })
}

fn overlay_axes(ov: &gauge_model::world::OutputOverlay) -> impl Iterator<Item = ([u8; 4], &Param)> {
    gauge_model::TITLE_AXES.iter().filter_map(move |tag| {
        let name = std::str::from_utf8(tag).ok()?;
        Some((*tag, ov.params.get(name)?))
    })
}

fn axes_keyed(clip: &Clip) -> bool {
    title_axes(clip).any(|(_, param)| param.varies())
}

/// The features a title names that the font it is drawn in has not, with that font's family: they
/// draw nothing. One turned off is not among them, as nothing was asked of the font.
pub(crate) fn features_unread(font: &str, style: &str, features: &str) -> (String, Vec<String>) {
    let family = family_of(font);
    let face =
        fonts::face(fonts::resolve(if family.is_empty() { "Inter" } else { family }, style).face);
    let has = face.features();
    let mut unread: Vec<String> = gauge_model::parse_features(features)
        .unwrap_or_default()
        .into_iter()
        .filter(|(tag, value)| *value != 0 && !has.contains(tag))
        .map(|(tag, _)| String::from_utf8_lossy(&tag).into_owned())
        .collect();
    unread.dedup();
    (face.info.family.clone(), unread)
}

/// The family `font` stands for, as the compositor resolves it.
pub fn family_of(font: &str) -> &str {
    GENERIC
        .iter()
        .find(|(generic, _)| generic.eq_ignore_ascii_case(font.trim()))
        .map_or(font.trim(), |(_, family)| family)
}

/// The frame as the compositor draws it: even sizes.
fn canvas(sequence: &Sequence) -> (f64, f64) {
    let even = |value: u32| f64::from((value.max(2) / 2) * 2);
    (even(sequence.width), even(sequence.height))
}

/// The line boxes of `text` laid out like the compositor lays it out, with
/// `place` of their height above `at`'s y and its x where `align` puts it.
fn laid_box(
    text: &str,
    (font, style, axes, features): (&str, &str, Vec<Axis>, Vec<Feature>),
    size: f64,
    align: Align,
    at: [f64; 2],
    place: f64,
) -> Option<[f64; 4]> {
    if text.trim().is_empty() || size <= 0.0 {
        return None;
    }
    let family = family_of(font);
    let style = TextStyle {
        family: if family.is_empty() { "Inter" } else { family }.to_owned(),
        style: style.trim().to_owned(),
        size: size as f32,
        axes,
        features,
        ..TextStyle::default()
    };
    let paragraph = ParagraphStyle {
        align,
        ..ParagraphStyle::default()
    };
    let laid = layout(text, &style, &paragraph);
    let [left, top, right, bottom] = laid.bounds.map(f64::from);
    if right <= left || bottom <= top {
        return None;
    }
    let baseline = at[1] - (top + (bottom - top) * place);
    Some([
        at[0] + left,
        baseline + top,
        at[0] + right,
        baseline + bottom,
    ])
}

/// Where the compositor draws a caption: Inter at 4.5% of the frame
/// height, centred, its bottom at 95% of the frame.
fn caption_box(sequence: &Sequence, text: &str) -> Option<[f64; 4]> {
    let (w, h) = canvas(sequence);
    let size = (f64::from(sequence.height) * 0.045).max(12.0);
    laid_box(
        text,
        ("sans-serif", "", Vec::new(), Vec::new()),
        size,
        Align::Center,
        [w / 2.0, h * 0.95],
        1.0,
    )
}

/// A property of `clip` at clip time `at`, or its default.
fn number(clip: &Clip, name: &str, at: Time) -> f64 {
    let value = match clip.props.get(name) {
        Some(param) => param.value_at(at),
        None => Catalog::builtin()
            .prop(Domain::Video, name)
            .map_or(Value::Number(0.0), |def| def.default.clone()),
    };
    value.as_number().unwrap_or(0.0)
}

/// Where the compositor draws a title at clip time `at`: laid out on a
/// frame-sized picture, centred, then placed like any picture.
fn title_box(sequence: &Sequence, clip: &Clip, at: Time) -> Option<[f64; 4]> {
    let Content::Generator { params, .. } = &clip.content else {
        return None;
    };
    let def = Catalog::builtin().fx("title")?;
    let get = |name: &str| -> Option<Value> {
        match params.get(name) {
            None => def.find(name).map(|param| param.default.clone()),
            Some(Param::Static(value)) => Some(value.clone()),
            // The compositor refuses animated titles; validation says so.
            Some(Param::Animated(_) | Param::Expr(_)) => None,
        }
    };
    let text = match get("text")? {
        Value::Text(text) => text,
        _ => return None,
    };
    let font = match get("font")? {
        Value::Text(font) if !font.trim().is_empty() => font,
        _ => "sans-serif".to_owned(),
    };
    let style = gauge_model::title_face(
        match &get("style")? {
            Value::Text(style) => style,
            _ => "",
        },
        get("weight")?.as_number().unwrap_or(0.0),
    );
    let size = get("size")?.as_number().unwrap_or(0.08);
    let align = match get("align")? {
        Value::Enum(align) if align == "left" => Align::Left,
        Value::Enum(align) if align == "right" => Align::Right,
        _ => Align::Center,
    };
    // As the compositor sets them: at 0, an axis is left as the font has it. Each moment is measured
    // at what it is then, so a keyed axis is measured at the widest it reaches.
    let axes = title_axes(clip)
        .map(|(tag, param)| {
            let value = param.value_at(at).as_number().unwrap_or(0.0);
            (tag, value as f32)
        })
        .filter(|(_, value)| *value != 0.0)
        .collect();
    // And with the features it names, which change what room the text takes.
    let features = match get("features")? {
        Value::Text(features) => gauge_model::parse_features(&features).unwrap_or_default(),
        _ => Vec::new(),
    };
    let (cw, ch) = canvas(sequence);
    let laid = laid_box(
        &text,
        (&font, &style, axes, features),
        (size * ch).max(1.0),
        align,
        [cw / 2.0, ch / 2.0],
        0.5,
    )?;
    let [l, r, t, b, s, sx, sy, rotation, ax, ay, x, y, skew, skew_axis] =
        GEOMETRY.map(|name| number(clip, name, at));
    // What the crop leaves of the title's picture.
    let (width, height) = (cw * (1.0 - l - r), ch * (1.0 - t - b));
    if width <= 0.0 || height <= 0.0 {
        return None;
    }
    let kept = [
        laid[0].max(cw * l),
        laid[1].max(ch * t),
        laid[2].min(cw * (1.0 - r)),
        laid[3].min(ch * (1.0 - b)),
    ];
    if kept[2] <= kept[0] || kept[3] <= kept[1] {
        return None;
    }
    // position + R(rotation) · slant · scale · (p − anchor), as `place` in the
    // compositor; the title's picture is not fitted, so it keeps its size.
    let position = (
        cw / 2.0 + x * cw + ax * width,
        ch / 2.0 + y * ch + ay * height,
    );
    let anchor = (cw * l + width * (0.5 + ax), ch * t + height * (0.5 + ay));
    let (sin, cos) = rotation.to_radians().sin_cos();
    let (axis_sin, axis_cos) = skew_axis.to_radians().sin_cos();
    let lean = skew.to_radians().tan();
    // Slanted along its own axes turned by `skew_axis`.
    let slant = |dx: f64, dy: f64| {
        let (u, v) = (
            axis_cos * dx + axis_sin * dy,
            -axis_sin * dx + axis_cos * dy,
        );
        let u = u + lean * v;
        (axis_cos * u - axis_sin * v, axis_sin * u + axis_cos * v)
    };
    let (kx, ky) = (s * sx, s * sy);
    let mut placed = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for (px, py) in [
        (kept[0], kept[1]),
        (kept[2], kept[1]),
        (kept[0], kept[3]),
        (kept[2], kept[3]),
    ] {
        let (dx, dy) = slant((px - anchor.0) * kx, (py - anchor.1) * ky);
        let (qx, qy) = (
            position.0 + cos * dx - sin * dy,
            position.1 + sin * dx + cos * dy,
        );
        placed = [
            placed[0].min(qx),
            placed[1].min(qy),
            placed[2].max(qx),
            placed[3].max(qy),
        ];
    }
    (placed[2] > placed[0] && placed[3] > placed[1]).then_some(placed)
}

fn overlay_font(ov: &gauge_model::world::OutputOverlay) -> (String, String) {
    let text = |name: &str| {
        ov.style
            .get(name)
            .filter(|s| !s.trim().is_empty())
            .cloned()
            .or_else(|| match ov.params.get(name) {
                Some(Param::Static(Value::Text(t))) if !t.trim().is_empty() => Some(t.clone()),
                _ => None,
            })
    };
    let weight = ov
        .style
        .get("weight")
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| match ov.params.get("weight") {
            Some(Param::Static(Value::Number(w))) => Some(*w),
            _ => None,
        })
        .unwrap_or(0.0);
    let style = gauge_model::title_face(text("style").as_deref().unwrap_or(""), weight);
    (
        text("font").unwrap_or_else(|| "sans-serif".to_owned()),
        style,
    )
}

fn overlay_title_box(
    sequence: &Sequence,
    ov: &gauge_model::world::OutputOverlay,
    at: Time,
) -> Option<[f64; 4]> {
    let text = ov.text.as_deref().or_else(|| match ov.params.get("text") {
        Some(Param::Static(Value::Text(t))) => Some(t.as_str()),
        _ => None,
    })?;
    let (font, style) = overlay_font(ov);
    let size = ov
        .style
        .get("size")
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| {
            ov.params
                .get("size")
                .and_then(|p| p.value_at(at).as_number())
        })
        .unwrap_or(0.08);
    let align_str = ov
        .style
        .get("align")
        .map(String::as_str)
        .or_else(|| match ov.params.get("align") {
            Some(Param::Static(Value::Enum(a) | Value::Text(a))) => Some(a.as_str()),
            _ => None,
        })
        .unwrap_or("center");
    let align = match align_str {
        "left" => Align::Left,
        "right" => Align::Right,
        _ => Align::Center,
    };
    let axes = overlay_axes(ov)
        .map(|(tag, param)| {
            let value = param.value_at(at).as_number().unwrap_or(0.0);
            (tag, value as f32)
        })
        .filter(|(_, value)| *value != 0.0)
        .collect();
    let features = ov
        .style
        .get("features")
        .map(String::as_str)
        .or_else(|| match ov.params.get("features") {
            Some(Param::Static(Value::Text(f))) => Some(f.as_str()),
            _ => None,
        })
        .and_then(|f| gauge_model::parse_features(f).ok())
        .unwrap_or_default();
    let (cw, ch) = canvas(sequence);
    let [rx, ry, rw, rh] = ov.rect_norm;
    let cx = (rx + rw * 0.5) * cw;
    let cy = (ry + rh * 0.5) * ch;
    let laid = laid_box(
        text,
        (&font, &style, axes, features),
        (size * ch).max(1.0),
        align,
        [cx, cy],
        0.5,
    )?;
    let num = |name: &str| {
        ov.params
            .get(name)
            .and_then(|p| p.value_at(at).as_number())
            .unwrap_or_else(|| {
                Catalog::builtin()
                    .prop(Domain::Video, name)
                    .and_then(|d| d.default.as_number())
                    .unwrap_or(0.0)
            })
    };
    let [l, r, t, b, s, sx, sy, rotation, ax, ay, x, y, skew, skew_axis] = GEOMETRY.map(num);
    let (width, height) = (cw * (1.0 - l - r), ch * (1.0 - t - b));
    if width <= 0.0 || height <= 0.0 {
        return None;
    }
    let kept = [
        laid[0].max(cw * l),
        laid[1].max(ch * t),
        laid[2].min(cw * (1.0 - r)),
        laid[3].min(ch * (1.0 - b)),
    ];
    if kept[2] <= kept[0] || kept[3] <= kept[1] {
        return None;
    }
    let position = (
        cw / 2.0 + x * cw + ax * width,
        ch / 2.0 + y * ch + ay * height,
    );
    let anchor = (cw * l + width * (0.5 + ax), ch * t + height * (0.5 + ay));
    let (sin, cos) = rotation.to_radians().sin_cos();
    let (axis_sin, axis_cos) = skew_axis.to_radians().sin_cos();
    let lean = skew.to_radians().tan();
    let slant = |dx: f64, dy: f64| {
        let (u, v) = (
            axis_cos * dx + axis_sin * dy,
            -axis_sin * dx + axis_cos * dy,
        );
        let u = u + lean * v;
        (axis_cos * u - axis_sin * v, axis_sin * u + axis_cos * v)
    };
    let (kx, ky) = (s * sx, s * sy);
    let mut placed = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for (px, py) in [
        (kept[0], kept[1]),
        (kept[2], kept[1]),
        (kept[0], kept[3]),
        (kept[2], kept[3]),
    ] {
        let (dx, dy) = slant((px - anchor.0) * kx, (py - anchor.1) * ky);
        let (qx, qy) = (
            position.0 + cos * dx - sin * dy,
            position.1 + sin * dx + cos * dy,
        );
        placed = [
            placed[0].min(qx),
            placed[1].min(qy),
            placed[2].max(qx),
            placed[3].max(qy),
        ];
    }
    (placed[2] > placed[0] && placed[3] > placed[1]).then_some(placed)
}

/// Sequence times to look at the text of `items` in `from`–`to`: the first
/// frame, or every frame (up to [`MAX_SAMPLES`], evenly spread) when a box
/// moves.
fn samples(sequence: &Sequence, items: &[&Shown], from: Time, to: Time) -> Vec<Time> {
    if !items.iter().any(|item| item.animated()) {
        return vec![from];
    }
    let frame = sequence.rate.frame_duration();
    let frames = ((to - from).flicks() / frame.flicks().max(1)).max(1);
    let step = (frames + MAX_SAMPLES - 1) / MAX_SAMPLES;
    (0..frames)
        .step_by(step.max(1) as usize)
        .map(|n| from + Time::from_flicks(frame.flicks() * n))
        .collect()
}

/// `box` in fractions of the frame, clipped to it.
fn normalised(sequence: &Sequence, [left, top, right, bottom]: [f64; 4]) -> Rect {
    let (w, h) = canvas(sequence);
    let (x0, y0) = ((left / w).clamp(0.0, 1.0), (top / h).clamp(0.0, 1.0));
    let (x1, y1) = ((right / w).clamp(0.0, 1.0), (bottom / h).clamp(0.0, 1.0));
    Rect {
        x: x0,
        y: y0,
        w: (x1 - x0).max(0.0),
        h: (y1 - y0).max(0.0),
    }
}

/// A frame as it draws: width, height, and RGBA bytes.
pub(crate) type Drawn = (u32, u32, Vec<u8>);

/// How much light a pixel gives, as WCAG reckons it, from 0 to 1.
fn luminance(pixel: &[u8]) -> f64 {
    fn light(code: u8) -> f64 {
        let code = f64::from(code) / 255.0;
        if code <= 0.04045 {
            code / 12.92
        } else {
            ((code + 0.055) / 1.055).powf(2.4)
        }
    }
    let alpha = f64::from(pixel[3]) / 255.0;
    (0.2126 * light(pixel[0]) + 0.7152 * light(pixel[1]) + 0.0722 * light(pixel[2])) * alpha
}

/// What a viewer gets of a text at a moment, from the frame `with` it and `without` it, and its `glyphs`
/// alone, in `area`.
#[derive(Debug, PartialEq)]
struct Reading {
    /// The share of its ink that is faint, and how strong it is where it is faint.
    faint: f64,
    ratio: f64,
    /// Whether anything of it changes the picture.
    shows: bool,
}

/// Reads a text by the picture, as a viewer does. Its ink is where its glyphs are and whatever else it
/// changes, each pixel set against what lies behind it there. That is read a patch at a time, about half
/// a line across, by the strongest of it there, so that fill the colour of the background still reads
/// if it has an outline to set it off, and a text going from a dark part of the picture to a light
/// one is seen to. `None` when none of it is in the area.
fn reading(
    with: &Drawn,
    without: &Drawn,
    glyphs: &Drawn,
    [left, top, right, bottom]: [usize; 4],
) -> Option<Reading> {
    let width = with.0 as usize;
    let patch = ((bottom - top) / 2).max(6);
    let mut patches: std::collections::BTreeMap<(usize, usize), Vec<f64>> = Default::default();
    let (mut shows, mut any_glyph) = (false, false);
    for y in top..bottom {
        for x in left..right {
            let at = (y * width + x) * 4;
            let (here, behind) = (&with.2[at..at + 4], &without.2[at..at + 4]);
            let changed = here.iter().zip(behind).any(|(a, b)| a.abs_diff(*b) >= INK);
            let glyph = luminance(&glyphs.2[at..at + 4]) > GLYPH;
            shows |= changed;
            any_glyph |= glyph;
            if changed || glyph {
                let (a, b) = (luminance(here), luminance(behind));
                let ratio = (a.max(b) + 0.05) / (a.min(b) + 0.05);
                patches
                    .entry((x / patch, y / patch))
                    .or_default()
                    .push(ratio);
            }
        }
    }
    if !any_glyph {
        return None;
    }
    let total: usize = patches.values().map(Vec::len).sum();
    let (mut faint, mut strengths) = (0, Vec::new());
    for ratios in patches.values_mut() {
        ratios.sort_by(f64::total_cmp);
        let strongest = ratios[(ratios.len() * 9 / 10).min(ratios.len() - 1)];
        if strongest < LEAST_CONTRAST {
            faint += ratios.len();
            strengths.push(strongest);
        }
    }
    strengths.sort_by(f64::total_cmp);
    Some(Reading {
        faint: faint as f64 / total.max(1) as f64,
        ratio: strengths
            .get(strengths.len() / 2)
            .copied()
            .unwrap_or(f64::INFINITY),
        shows,
    })
}

/// `project` with the clip or Layer-E overlay `id` of `sequence` left out.
fn without_clip(project: &Project, sequence: &str, id: &str) -> Project {
    let mut project = project.clone();
    for seq in project
        .sequences
        .iter_mut()
        .filter(|found| found.id.as_str() == sequence)
    {
        for clip in seq
            .tracks
            .iter_mut()
            .flat_map(|track| &mut track.clips)
            .filter(|clip| clip.id.as_str() == id)
        {
            clip.enabled = false;
        }
        if let Some(out) = seq.world.as_mut().and_then(|w| w.output.as_mut()) {
            for ov in out.overlays.iter_mut().filter(|ov| ov.id == id) {
                ov.enabled = false;
            }
        }
    }
    project
}

/// `project` with only the clip or Layer-E overlay `id` of `sequence`, white and whole on nothing:
/// where its glyphs are, whatever colour they are.
fn only_glyphs(project: &Project, sequence: &str, id: &str) -> Project {
    let mut project = project.clone();
    for seq in project
        .sequences
        .iter_mut()
        .filter(|found| found.id.as_str() == sequence)
    {
        for clip in seq.tracks.iter_mut().flat_map(|track| &mut track.clips) {
            if clip.id.as_str() != id {
                clip.enabled = false;
                continue;
            }
            clip.props.remove("opacity");
            if let Content::Generator { params, .. } = &mut clip.content {
                params.insert("color".into(), Param::Static(Value::Color(Rgba::WHITE)));
            }
        }
        if let Some(world) = &mut seq.world {
            if let Some(phys) = &mut world.physics {
                for dom in &mut phys.domains {
                    match dom {
                        gauge_model::world::PhysicsDomainSpec::VisualMesh { props, .. } => {
                            props.get_or_insert_with(Default::default).enabled = Some(false);
                        }
                        gauge_model::world::PhysicsDomainSpec::VisualText { enabled, .. } => {
                            *enabled = false;
                        }
                        _ => {}
                    }
                }
                for src in &mut phys.media_sources {
                    src.enabled = false;
                }
            }
            if let Some(out) = &mut world.output {
                for ov in &mut out.overlays {
                    if ov.id != id {
                        ov.enabled = false;
                        continue;
                    }
                    ov.opacity = 1.0;
                    ov.params.remove("opacity");
                    ov.style.insert("color".into(), "#ffffff".into());
                    ov.params
                        .insert("color".into(), Param::Static(Value::Color(Rgba::WHITE)));
                }
            }
        }
    }
    project
}

/// The moments of `item`'s `CONTRAST_MOMENTS` to read it at, where it has come in as far as it does: not
/// while it fades in or reveals itself, which is meant to be faint.
fn steady_moments(item: &Shown<'_>) -> Vec<Time> {
    let at = |step: usize, of: usize| {
        item.start + Time::from_flicks(item.duration.flicks() * step as i64 / of as i64)
    };
    let level = |moment: Time| match item.source {
        TextSource::Legacy(clip) => {
            let opacity = clip
                .props
                .get("opacity")
                .and_then(|param| param.value_at(clip.time_at(moment)).as_number())
                .unwrap_or(1.0);
            let reveal = match &clip.content {
                Content::Generator { params, .. } => params
                    .get("reveal")
                    .and_then(|param| param.value_at(clip.time_at(moment)).as_number())
                    .unwrap_or(1.0),
                _ => 1.0,
            };
            opacity * reveal
        }
        TextSource::Overlay(ov) => {
            let local = item.time_at(moment);
            let opacity = ov
                .params
                .get("opacity")
                .and_then(|param| param.value_at(local).as_number())
                .unwrap_or(ov.opacity);
            let reveal = ov
                .params
                .get("reveal")
                .and_then(|param| param.value_at(local).as_number())
                .unwrap_or(1.0);
            opacity * reveal
        }
    };
    let candidates: Vec<Time> = (1..=11).map(|step| at(step, 12)).collect();
    let most = candidates
        .iter()
        .map(|moment| level(*moment))
        .fold(0.0, f64::max);
    let steady: Vec<Time> = candidates
        .into_iter()
        .filter(|moment| level(*moment) >= most * 0.98)
        .collect();
    if steady.len() <= CONTRAST_MOMENTS {
        return steady;
    }
    (0..CONTRAST_MOMENTS)
        .map(|place| steady[place * (steady.len() - 1) / (CONTRAST_MOMENTS - 1)])
        .collect()
}

/// `contrast` by the compositor, adding to `findings`: how many clips it read and how many there were.
/// `going_on` says how far along it is, from 0 to 1, and whether to keep on, and it reads no more
/// once told not to.
pub fn contrast_of(
    project: &Project,
    catalog: &Catalog,
    sequence: &Sequence,
    range: (Time, Time),
    mut going_on: impl FnMut(f64) -> bool,
    findings: &mut Vec<Finding>,
) -> (usize, usize) {
    let scale = (CONTRAST_HEIGHT / f64::from(sequence.height.max(1))).min(1.0);
    let id = sequence.id.as_str();
    let mut drawn = 0usize;
    let room = contrast_frames(sequence, range).max(1);
    let draw = |shown: &Project, at: Time| {
        drawn += 1;
        if !going_on((drawn as f64 / room as f64).min(1.0)) {
            return None;
        }
        gauge_engine::render::still::draw_frame_with_catalog(shown, catalog, Some(id), at, scale)
            .ok()
            .map(|frame| (frame.width, frame.height, frame.rgba))
    };
    contrast(
        project,
        sequence,
        range,
        MOST_CONTRAST_FRAMES,
        draw,
        findings,
    )
}

/// A clip's crops, which take what they take off a text on purpose if they move.
const CROPS: [&str; 4] = ["crop_l", "crop_r", "crop_t", "crop_b"];

/// How much of a text's ink a crop that cuts none of it leaves, going by pixels.
const CROP_LEAVES: f64 = 0.99;

/// About how many frames [`contrast_of`] draws, for saying how far along it is.
fn contrast_frames(sequence: &Sequence, (from, to): (Time, Time)) -> usize {
    let of = shown(sequence)
        .iter()
        .filter(|item| item.start < to && item.end() > from)
        .count();
    (of * 3 * CONTRAST_MOMENTS).min(MOST_CONTRAST_FRAMES)
}

/// Whether the frame cuts a text off: its box goes past an edge, in pixels of the frame `glyphs` is,
/// and its glyphs reach that edge. A box goes past an edge for what a line could hold with no glyph
/// there, which title safe says something of and this does not.
fn cut_by_frame(glyphs: &Drawn, bounds: [f64; 4], scale: f64) -> bool {
    let (w, h) = (glyphs.0 as usize, glyphs.1 as usize);
    let ink = |x: usize, y: usize| {
        let at = (y * w + x) * 4;
        f64::from(glyphs.2[at]) / 255.0 >= GLYPH
    };
    let past = [
        bounds[0] * scale < 0.0,
        bounds[1] * scale < 0.0,
        bounds[2] * scale > w as f64,
        bounds[3] * scale > h as f64,
    ];
    (past[0] && (0..h).any(|y| ink(0, y)))
        || (past[1] && (0..w).any(|x| ink(x, 0)))
        || (past[2] && (0..h).any(|y| ink(w - 1, y)))
        || (past[3] && (0..w).any(|x| ink(x, h - 1)))
}

/// `project` with the clip or overlay `id` of `sequence` uncropped, for what a crop takes off it.
fn uncropped(mut project: Project, sequence: &str, id: &str) -> Project {
    for seq in project
        .sequences
        .iter_mut()
        .filter(|found| found.id.as_str() == sequence)
    {
        for clip in seq
            .tracks
            .iter_mut()
            .flat_map(|track| &mut track.clips)
            .filter(|clip| clip.id.as_str() == id)
        {
            for name in CROPS {
                clip.props.remove(name);
            }
        }
        if let Some(out) = seq.world.as_mut().and_then(|w| w.output.as_mut()) {
            for ov in out.overlays.iter_mut().filter(|ov| ov.id == id) {
                for name in CROPS {
                    ov.params.remove(name);
                }
            }
        }
    }
    project
}

/// Whether a crop that does not move takes anything off a text item, which a crop that moves is meant to, as
/// a reveal.
fn cropped_still(item: &Shown<'_>) -> bool {
    let props = match item.source {
        TextSource::Legacy(clip) => &clip.props,
        TextSource::Overlay(ov) => &ov.params,
    };
    let at_all = CROPS.iter().any(|name| {
        props
            .get(*name)
            .and_then(|param| param.value_at(Time::ZERO).as_number())
            .is_some_and(|value| value > 0.0)
    });
    at_all
        && !CROPS
            .iter()
            .any(|name| props.get(*name).is_some_and(Param::varies))
}

/// Whether `cropped` has fewer of a text's glyphs than `whole`. By how much ink, not by where, since a crop
/// also moves what it leaves to the middle of the frame; a little either way is its edges falling on
/// other pixels.
fn crop_cuts(whole: &Drawn, cropped: &Drawn) -> bool {
    let ink = |drawn: &Drawn| {
        drawn
            .2
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| f64::from(pixel[0]) / 255.0 >= GLYPH)
            .count() as f64
    };
    ink(cropped) < ink(whole) * CROP_LEAVES
}

/// The moment within `(from, to)` where a text that moves goes furthest past an edge of a frame `(w, h)`
/// with some of it left in the frame, which is not at any of the moments already read: when none is,
/// nothing more need be drawn. Its boxes take no frames to work out.
fn furthest_past(
    item: &Shown,
    sequence: &Sequence,
    (from, to): (Time, Time),
    (w, h): (f64, f64),
) -> Option<Time> {
    if !item.animated() || to <= from {
        return None;
    }
    let past = |at: Time| {
        let [left, top, right, bottom] = item.bounds(sequence, at)?;
        if right <= 0.0 || bottom <= 0.0 || left >= w || top >= h {
            return None;
        }
        let by = (-left).max(-top).max(right - w).max(bottom - h);
        (by > 0.0).then_some(by)
    };
    // On the frames the item has, which what keys it goes by.
    let frame = sequence.rate.frame_duration().flicks().max(1);
    let into = item.time_at(from).flicks() / frame + 1;
    let first = item.start + Time::from_flicks(frame * into);
    samples(sequence, &[item], first, to)
        .into_iter()
        .filter_map(|at| Some((at, past(at)?)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(at, _)| at)
}

/// Titles and captions of `sequence` in `project`, whose media paths are resolved, within a range,
/// too faint against what is behind them or cut off by the frame, read from the picture: `draw` gives
/// the frame of a project at a moment, or `None` if it cannot be drawn. It draws at most `most` frames, spread over what
/// there is, and returns how many clips it read and how many there were. Frames take time, so this
/// is for `look` to be asked for, and for the full check, and is not part of the fast one.
pub(crate) fn contrast(
    project: &Project,
    sequence: &Sequence,
    (from, to): (Time, Time),
    most: usize,
    mut draw: impl FnMut(&Project, Time) -> Option<Drawn>,
    findings: &mut Vec<Finding>,
) -> (usize, usize) {
    let shown: Vec<Shown> = shown(sequence)
        .into_iter()
        .filter(|item| item.start < to && item.end() > from)
        .collect();
    let clock = Clock::of_sequence(sequence);
    let id = sequence.id.as_str();
    let of = shown.len();
    let room = (most / (3 * CONTRAST_MOMENTS)).max(1);
    let picked: Vec<&Shown> = if of <= room {
        shown.iter().collect()
    } else {
        (0..room).map(|place| &shown[place * of / room]).collect()
    };
    for item in &picked {
        let (behind, alone) = (
            without_clip(project, id, item.id),
            only_glyphs(project, id, item.id),
        );
        let mut worst: Option<(Reading, Time)> = None;
        let mut cut: Option<Time> = None;
        let mut cropped: Option<(Drawn, Time)> = None;
        let moments = steady_moments(item);
        for moment in moments.iter().copied() {
            let frames = draw(project, moment)
                .and_then(|with| Some((with, draw(&behind, moment)?, draw(&alone, moment)?)));
            let Some((with, without, glyphs)) = frames else {
                continue;
            };
            let size = (with.0, with.1);
            if size != (without.0, without.1) || size != (glyphs.0, glyphs.1) || with.1 == 0 {
                continue;
            }
            let Some(bounds) = item.bounds(sequence, moment) else {
                continue;
            };
            let scale = f64::from(with.1) / f64::from(sequence.height.max(1));
            if cut.is_none() && cut_by_frame(&glyphs, bounds, scale) {
                cut = Some(moment);
            }
            if cropped.is_none() && cropped_still(item) {
                cropped = Some((glyphs.clone(), moment));
            }
            let margin = CONTRAST_MARGIN * f64::from(sequence.height);
            let place = |value: f64, most: u32| {
                ((value * scale).round().max(0.0) as usize).min(most as usize)
            };
            let area = [
                place(bounds[0] - margin, with.0),
                place(bounds[1] - margin, with.1),
                place(bounds[2] + margin, with.0),
                place(bounds[3] + margin, with.1),
            ];
            if area[0] >= area[2] || area[1] >= area[3] {
                continue;
            }
            let Some(read) = reading(&with, &without, &glyphs, area) else {
                continue;
            };
            if worst
                .as_ref()
                .is_none_or(|(worst, _)| read.faint > worst.faint)
            {
                worst = Some((read, moment));
            }
        }
        // Between the moments read, where a box says so, one more frame of glyphs tells.
        if let (None, Some(first), Some(last)) = (cut, moments.first(), moments.last()) {
            let frame = (f64::from(sequence.width), f64::from(sequence.height));
            if let Some(moment) = furthest_past(item, sequence, (*first, *last), frame)
                && let (Some(glyphs), Some(bounds)) =
                    (draw(&alone, moment), item.bounds(sequence, moment))
            {
                let scale = f64::from(glyphs.1) / f64::from(sequence.height.max(1));
                if cut_by_frame(&glyphs, bounds, scale) {
                    cut = Some(moment);
                }
            }
        }
        if let Some(when) = cut {
            let place = clock.print_position(clock.rate.round(when));
            findings.push(
                Finding::warning(
                    "text.clipped",
                    item.id,
                    format!(
                        "{} is cut off by the edge of the frame at {place}",
                        item.describe()
                    ),
                )
                .during(sequence, item.start, item.end()),
            );
        }
        // A crop that does not move: one frame of its glyphs whole says what it takes off.
        if let Some((glyphs, when)) = cropped {
            let whole = uncropped(alone.clone(), id, item.id);
            if draw(&whole, when).is_some_and(|whole| crop_cuts(&whole, &glyphs)) {
                let place = clock.print_position(clock.rate.round(when));
                findings.push(
                    Finding::warning(
                        "text.clipped",
                        item.id,
                        format!("{} is cut off by its crop at {place}", item.describe()),
                    )
                    .during(sequence, item.start, item.end()),
                );
            }
        }
        let Some((read, when)) = worst else {
            continue;
        };
        if read.faint < FAINT_SHARE {
            continue;
        }
        let place = clock.print_position(clock.rate.round(when));
        let message = if read.shows {
            format!(
                "{} is too faint against what is behind it at {place}: {:.1}:1 over {:.0}% of it, where {LEAST_CONTRAST}:1 is the least that reads; change its color or what is behind it",
                item.describe(),
                read.ratio,
                read.faint * 100.0,
            )
        } else {
            format!(
                "{} does not show at {place}: something covers it, or it is the color of what is behind it",
                item.describe(),
            )
        };
        let ratio = if read.ratio.is_finite() {
            read.ratio
        } else {
            1.0
        };
        findings.push(
            Finding::warning("text.contrast", item.id, message)
                .during(sequence, item.start, item.end())
                .measured((ratio * 100.0).round() / 100.0, LEAST_CONTRAST, ":1"),
        );
    }
    (picked.len(), of)
}

/// Titles and captions that reach outside title safe, and text boxes that
/// cover each other while both show.
pub(crate) fn text(sequence: &Sequence, findings: &mut Vec<Finding>) {
    let shown = shown(sequence);
    let clock = Clock::of_sequence(sequence);
    let (w, h) = canvas(sequence);
    let inset = (1.0 - TITLE_SAFE) / 2.0;
    let safe = [w * inset, h * inset, w * (1.0 - inset), h * (1.0 - inset)];
    for item in &shown {
        let mut worst: Option<(f64, [f64; 4])> = None;
        for at in samples(sequence, &[item], item.start, item.end()) {
            let Some(bounds) = item.bounds(sequence, at) else {
                continue;
            };
            let outside = [
                safe[0] - bounds[0],
                safe[1] - bounds[1],
                bounds[2] - safe[2],
                bounds[3] - safe[3],
            ]
            .into_iter()
            .fold(0.0, f64::max);
            if outside > TOLERANCE && worst.is_none_or(|(most, _)| outside > most) {
                worst = Some((outside, bounds));
            }
        }
        let Some((outside, bounds)) = worst else {
            continue;
        };
        let pixels = outside.round();
        findings.push(
            Finding::warning(
                "text.safe_area",
                item.id,
                format!(
                    "{} reaches {pixels} px outside title safe ({}% of the {}x{} frame) from {} to {}",
                    item.describe(),
                    (TITLE_SAFE * 100.0).round(),
                    sequence.width,
                    sequence.height,
                    clock.print_position(item.start),
                    clock.print_position(item.end()),
                ),
            )
            .during(sequence, item.start, item.end())
            .measured(pixels, 0.0, "px")
            .on(normalised(sequence, bounds)),
        );
    }
    for (index, first) in shown.iter().enumerate() {
        for second in &shown[index + 1..] {
            let from = first.start.max(second.start);
            let to = first.end().min(second.end());
            if from >= to {
                continue;
            }
            let mut worst: Option<(f64, [f64; 4], Time)> = None;
            for at in samples(sequence, &[first, second], from, to) {
                let (Some(a), Some(b)) = (first.bounds(sequence, at), second.bounds(sequence, at))
                else {
                    continue;
                };
                let both = [
                    a[0].max(b[0]),
                    a[1].max(b[1]),
                    a[2].min(b[2]),
                    a[3].min(b[3]),
                ];
                let depth = (both[2] - both[0]).min(both[3] - both[1]);
                if depth > TOLERANCE && worst.is_none_or(|(most, _, _)| depth > most) {
                    worst = Some((depth, both, at));
                }
            }
            let Some((depth, both, _)) = worst else {
                continue;
            };
            // A caption is what the note is about; else the later track's
            // title, which is drawn over the other.
            let (subject, other) = if second.kind == Kind::Caption && first.kind != Kind::Caption {
                (second, first)
            } else if first.kind == Kind::Caption {
                (first, second)
            } else {
                (second, first)
            };
            let pixels = depth.round();
            findings.push(
                Finding::warning(
                    "text.overlap",
                    subject.id,
                    format!(
                        "{} overlaps {} by {pixels} px from {} to {}",
                        subject.describe(),
                        other.describe(),
                        clock.print_position(from),
                        clock.print_position(to),
                    ),
                )
                .during(sequence, from, to)
                .measured(pixels, 0.0, "px")
                .on(normalised(sequence, both)),
            );
        }
    }
}

/// What a finding of text no installed font can draw is called.
pub(crate) const MISSING_GLYPHS: &str = "text.missing_glyphs";

/// The font and face a title is drawn in, as the compositor reads them.
fn title_font(clip: &Clip) -> (String, String) {
    let Content::Generator { params, .. } = &clip.content else {
        return ("sans-serif".to_owned(), String::new());
    };
    let text = |name: &str| match params.get(name) {
        Some(Param::Static(Value::Text(text))) if !text.trim().is_empty() => Some(text.clone()),
        _ => None,
    };
    let weight = match params.get("weight") {
        Some(Param::Static(Value::Number(weight))) => *weight,
        _ => 0.0,
    };
    let style = gauge_model::title_face(text("style").as_deref().unwrap_or(""), weight);
    (
        text("font").unwrap_or_else(|| "sans-serif".to_owned()),
        style,
    )
}

/// Characters that only join or vary others, which no font needs to draw.
fn joins(c: char) -> bool {
    c.is_whitespace()
        || c.is_control()
        || matches!(c as u32, 0x00AD | 0x200B..=0x200F | 0x2060..=0x206F | 0xFE00..=0xFE0F | 0xFEFF | 0xE0000..=0xE0FFF)
}

/// The characters of `text` that neither `font` in `style` nor any font installed here draws: the
/// glyphs they are laid out as are `.notdef`, an empty box. Each once, in the order they come.
pub(crate) fn missing_glyphs(text: &str, font: &str, style: &str) -> Vec<char> {
    let family = family_of(font);
    let laid = layout(
        text,
        &TextStyle {
            family: if family.is_empty() { "Inter" } else { family }.to_owned(),
            style: style.trim().to_owned(),
            size: 40.0,
            ..TextStyle::default()
        },
        &ParagraphStyle::default(),
    );
    let mut starts: Vec<usize> = laid.glyphs.iter().map(|glyph| glyph.cluster).collect();
    starts.sort_unstable();
    starts.dedup();
    let mut missing: Vec<char> = Vec::new();
    for glyph in laid.glyphs.iter().filter(|glyph| glyph.id == 0) {
        let end = starts
            .iter()
            .find(|start| **start > glyph.cluster)
            .copied()
            .unwrap_or(text.len());
        let Some(piece) = text.get(glyph.cluster..end) else {
            continue;
        };
        let face = fonts::face(glyph.face);
        let mut lacking: Vec<char> = piece
            .chars()
            .filter(|c| !joins(*c) && !face.covers(*c))
            .collect();
        if lacking.is_empty() {
            lacking.extend(piece.chars().find(|c| !joins(*c)));
        }
        for c in lacking {
            if !missing.contains(&c) {
                missing.push(c);
            }
        }
    }
    missing
}

/// Titles, captions, and Layer-P 3D texts with characters no font installed here draws,
/// which show as empty boxes: emoji with no emoji font, a script with no font for it.
pub(crate) fn undrawable(sequence: &Sequence, findings: &mut Vec<Finding>) {
    const LISTED: usize = 6;
    for item in shown(sequence) {
        let (font, style) = item.font_and_style();
        let missing = missing_glyphs(item.text, &font, &style);
        if missing.is_empty() {
            continue;
        }
        let mut listed: Vec<String> = missing
            .iter()
            .take(LISTED)
            .map(|c| format!("\"{c}\" (U+{:04X})", *c as u32))
            .collect();
        if missing.len() > LISTED {
            listed.push(format!("{} more", missing.len() - LISTED));
        }
        let remedy = match item.kind {
            Kind::Title => "set `font` to one that has them (`look` with `font`), or take them out",
            Kind::Caption => "install a font that has them, or take them out",
        };
        findings.push(
            Finding::warning(
                MISSING_GLYPHS,
                item.id,
                format!(
                    "{}: no font here draws {}, which show as empty boxes; {remedy}",
                    item.describe(),
                    listed.join(", "),
                ),
            )
            .during(sequence, item.start, item.end()),
        );
    }
    if let Some(phys) = sequence.world.as_ref().and_then(|w| w.physics.as_ref()) {
        let seq_end = sequence.duration();
        for dom in &phys.domains {
            let gauge_model::world::PhysicsDomainSpec::VisualText {
                id,
                text,
                font,
                opacity,
                enabled,
                ..
            } = dom
            else {
                continue;
            };
            if !*enabled || *opacity <= 0.0 || text.trim().is_empty() {
                continue;
            }
            let missing = missing_glyphs(text, font.as_deref().unwrap_or("sans-serif"), "");
            if missing.is_empty() {
                continue;
            }
            let mut listed: Vec<String> = missing
                .iter()
                .take(LISTED)
                .map(|c| format!("\"{c}\" (U+{:04X})", *c as u32))
                .collect();
            if missing.len() > LISTED {
                listed.push(format!("{} more", missing.len() - LISTED));
            }
            findings.push(
                Finding::warning(
                    MISSING_GLYPHS,
                    id.as_str(),
                    format!(
                        "title `{id}`: no font here draws {}, which show as empty boxes; set `font` to one that has them (`look` with `font`), or take them out",
                        listed.join(", "),
                    ),
                )
                .during(sequence, Time::ZERO, seq_end),
            );
        }
    }
}

/// Captions that go by faster than a viewer reads, stay up less than 5/6
/// of a second, or leave less than two frames before the next one.
pub(crate) fn captions(sequence: &Sequence, findings: &mut Vec<Finding>) {
    let rate = sequence.rate;
    let clock = Clock::of_sequence(sequence);
    let second = Time::from_seconds(1.0).unwrap_or(Time::ZERO);
    let shortest = Time::from_flicks(second.flicks() * SHORT_CAPTION_SIXTHS / 6);
    let mut check_lane = |captions: &[(&str, Time, Time, &str)]| {
        for &(id, start, duration, text) in captions {
            let end = start + duration;
            let seconds = duration.seconds();
            let span = || {
                format!(
                    "from {} to {}",
                    clock.print_position(start),
                    clock.print_position(end)
                )
            };
            if seconds > 0.0 {
                let speed = characters(text) as f64 / seconds;
                if speed > READING_SPEED + 1e-9 {
                    let shown = (speed * 10.0).round() / 10.0;
                    findings.push(
                        Finding::warning(
                            "caption.reading_speed",
                            id,
                            format!(
                                "caption `{id}` asks for {shown} characters a second, more than {READING_SPEED} ({} characters in {:.2} s, {})",
                                characters(text),
                                seconds,
                                span(),
                            ),
                        )
                        .during(sequence, start, end)
                        .measured(shown, READING_SPEED, "cps"),
                    );
                }
            }
            if duration < shortest {
                let shown = (seconds * 1000.0).round() / 1000.0;
                findings.push(
                    Finding::warning(
                        "caption.short",
                        id,
                        format!(
                            "caption `{id}` is up for {} ({seconds:.2} s), less than 5/6 of a second, {}",
                            clock.print_duration(duration),
                            span(),
                        ),
                    )
                    .during(sequence, start, end)
                    .measured(shown, (shortest.seconds() * 1000.0).round() / 1000.0, "s"),
                );
            }
        }
        for pair in captions.windows(2) {
            let ((before_id, before_start, before_dur, _), (after_id, after_start, _, _)) =
                (pair[0], pair[1]);
            let before_end = before_start + before_dur;
            let gap = after_start - before_end;
            let frames = rate.frames_round(gap);
            if gap > Time::ZERO && frames < CAPTION_GAP_FRAMES {
                findings.push(
                    Finding::warning(
                        "caption.gap",
                        after_id,
                        format!(
                            "caption `{after_id}` follows `{before_id}` after {frames} frame{} at {}; leave {CAPTION_GAP_FRAMES} frames or none",
                            if frames == 1 { "" } else { "s" },
                            clock.print_position(rate.round(before_end)),
                        ),
                    )
                    .during(sequence, before_end, after_start)
                    .measured(frames as f64, CAPTION_GAP_FRAMES as f64, "frames"),
                );
            }
        }
    };
    if let Some(out) = sequence.world.as_ref().and_then(|w| w.output.as_ref()) {
        let mut world_caps: Vec<(&str, Time, Time, &str)> = out
            .overlays
            .iter()
            .filter(|ov| ov.enabled && ov.kind == gauge_model::world::OverlayKind::Subtitle)
            .filter_map(|ov| {
                let text = ov.text.as_deref().filter(|t| !t.trim().is_empty())?;
                Some((
                    ov.id.as_str(),
                    Time::from_flicks(ov.start_flicks),
                    Time::from_flicks(ov.duration_flicks.max(0)),
                    text,
                ))
            })
            .collect();
        world_caps.sort_by_key(|(_, start, _, _)| *start);
        check_lane(&world_caps);
    }
    for track in sequence
        .tracks
        .iter()
        .filter(|track| track.kind == TrackKind::Subtitle && track.enabled)
    {
        let captions: Vec<(&str, Time, Time, &str)> = track
            .clips
            .iter()
            .filter(|clip| clip.enabled)
            .filter_map(|clip| match &clip.content {
                Content::Caption { text } if !text.trim().is_empty() => {
                    Some((clip.id.as_str(), clip.start, clip.duration, text.as_str()))
                }
                _ => None,
            })
            .collect();
        check_lane(&captions);
    }
}

#[cfg(test)]
mod contrast_tests {
    use super::*;
    use gauge_lang::parse_document;

    fn project(body: &str) -> Project {
        parse_document(
            &format!(
                "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=640x360 audio=48000\n{body}"
            ),
            Catalog::builtin(),
        )
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
    }

    #[test]
    fn it_reads_no_more_frames_than_it_is_given() {
        let body = (0..30)
            .map(|at| {
                format!(
                    "    clip t{at} gen=title@1 at={}f dur=10f\n      set text=\"Word\"\n",
                    at * 10
                )
            })
            .collect::<String>();
        let project = project(&format!("  track V1 video\n{body}"));
        let sequence = &project.sequences[0];
        let mut drawn = 0;
        let (read, of) = contrast(
            &project,
            sequence,
            (Time::ZERO, sequence.duration()),
            18,
            |_, _| {
                drawn += 1;
                None
            },
            &mut Vec::new(),
        );
        assert_eq!((read, of), (2, 30));
        assert!(drawn <= 18, "{drawn}");
    }
}
