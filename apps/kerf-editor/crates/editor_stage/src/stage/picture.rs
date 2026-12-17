//! Where the picture sits on the stage and how it is painted: framed in a
//! neutral studio mat (1:1 snapped to device pixels), drawn whole at its own
//! shape or at the viewer's zoom, with the side of a change reel wiping away,
//! the Before still sweeping over it, optional safe zones, and the activity
//! light round its edge.

use super::activity::paint_edge_light;
use super::reel::paint_compare;
use super::StageView;
use editor_session::session::Session;
use editor_state::model::TimelineShow;
use editor_ui::theme::{self, layout, over_picture, radius};
use gpui::{
    canvas, fill, point, prelude::*, px, quad, size, BorderStyle, Bounds, ContentMask, Context,
    Corners, Pixels, Point, RenderImage, Rgba, Window,
};
use std::sync::Arc;
use std::time::Instant;

/// Action safe: a line this share of the picture in from each edge.
const ACTION_SAFE: f32 = 0.035;
/// Title safe, shown by ticks at its corners: this share in.
pub(super) const TITLE_SAFE: f32 = 0.05;
/// Points of each title-safe tick.
const SAFE_TICK: f32 = 16.0;
/// Points across the cross at the picture's centre.
const SAFE_CROSS: f32 = 12.0;

/// A point in the stage's coordinate space.
pub(super) type Pt = (f64, f64);

/// Width over height of what `session`'s picture shows: the sequence's
/// format; a first cut proposed on an empty program brings its own; with
/// neither, the frame's, else 16:9.
pub fn shown_aspect(session: &Session) -> f32 {
    let timeline = session.timeline();
    let proposed = session
        .state
        .snapshot
        .proposal_timeline
        .as_ref()
        .filter(|proposal| {
            !timeline.has_clips()
                && proposal.width.unwrap_or(0) > 0
                && proposal.height.unwrap_or(0) > 0
        });
    match (
        proposed,
        session.picture.as_ref(),
        timeline.width.unwrap_or(0) > 0 && timeline.height.unwrap_or(0) > 0,
    ) {
        (Some(proposal), _, _) => proposal.aspect(),
        (None, _, true) => timeline.aspect(),
        (None, Some(picture), false) if picture.height > 0 => {
            picture.width as f32 / picture.height as f32
        }
        _ => 16.0 / 9.0,
    }
}

/// The frame's own pixels, for the zoom: the sequence's, else the picture's.
pub(super) fn frame_size(session: &Session) -> (u32, u32) {
    let timeline = session.timeline();
    if timeline.width.unwrap_or(0) > 0 && timeline.height.unwrap_or(0) > 0 {
        (timeline.width.unwrap_or(0), timeline.height.unwrap_or(0))
    } else {
        session
            .picture
            .as_ref()
            .map_or((0, 0), |picture| (picture.width, picture.height))
    }
}

// ---------------------------------------------------------------- placement

/// Where the picture and its studio frame sit within the stage.
#[derive(Clone, Copy, Debug)]
pub(super) struct Placement {
    pub(super) frame: Bounds<Pixels>,
    pub(super) picture: Bounds<Pixels>,
    pub(super) frame_radius: Pixels,
    pub(super) picture_radius: Pixels,
}

/// Whether a picture of `aspect` (width over height) is wide: its caption
/// sits on one line; below it (vertical, square and near-square) the caption
/// wraps over balanced lines.
pub fn wide(aspect: f32) -> bool {
    aspect >= WIDE_FROM
}

/// Where a picture's aspect starts to be wide.
pub const WIDE_FROM: f32 = editor_ui::theme::layout::WIDE;

/// Snaps `bounds` onto whole device pixels at `scale` device pixels to the
/// point so a pre-filtered video frame draws 1:1 with no sub-pixel blur or
/// stroke beating.
pub fn snap_bounds(bounds: Bounds<Pixels>, scale: f32) -> Bounds<Pixels> {
    let scale = scale.max(1.0);
    let x = (f32::from(bounds.origin.x) * scale).round() / scale;
    let y = (f32::from(bounds.origin.y) * scale).round() / scale;
    let w = (f32::from(bounds.size.width) * scale).round().max(1.0) / scale;
    let h = (f32::from(bounds.size.height) * scale).round().max(1.0) / scale;
    Bounds::new(point(px(x), px(y)), size(px(w), px(h)))
}

pub(super) fn place(area: Bounds<Pixels>, aspect: f32, scale: f32) -> Placement {
    // The picture fills its card but for a slim rim, its corners inside the
    // card's own.
    let margin = px(layout::PICTURE_RIM);
    let mat = px(0.0);
    let room = size(
        (area.size.width - margin * 2.0).max(px(40.0)),
        (area.size.height - margin * 2.0).max(px(40.0)),
    );
    let inner = size(room.width - mat * 2.0, room.height - mat * 2.0);
    let (width, height) = if f32::from(inner.width) / f32::from(inner.height) > aspect {
        (inner.height * aspect, inner.height)
    } else {
        (inner.width, inner.width / aspect)
    };
    let picture = snap_bounds(
        Bounds::new(
            point(
                area.origin.x + (area.size.width - width) / 2.0,
                area.origin.y + (area.size.height - height) / 2.0,
            ),
            size(width, height),
        ),
        scale,
    );
    let frame = Bounds::new(
        point(picture.origin.x - mat, picture.origin.y - mat),
        size(
            picture.size.width + mat * 2.0,
            picture.size.height + mat * 2.0,
        ),
    );
    let picture_radius = px((radius::PANEL - layout::PICTURE_RIM).max(0.0));
    let frame_radius = picture_radius + mat;
    Placement {
        frame,
        picture,
        frame_radius,
        picture_radius,
    }
}

/// A frame `width` × `height` drawn whole within `bounds`, centred: never
/// stretched to another shape.
pub(super) fn contain(bounds: Bounds<Pixels>, width: u32, height: u32) -> Bounds<Pixels> {
    if width == 0 || height == 0 {
        return bounds;
    }
    let scale = (f32::from(bounds.size.width) / width as f32)
        .min(f32::from(bounds.size.height) / height as f32);
    let shown = size(px(width as f32 * scale), px(height as f32 * scale));
    Bounds::new(
        point(
            bounds.origin.x + (bounds.size.width - shown.width) / 2.0,
            bounds.origin.y + (bounds.size.height - shown.height) / 2.0,
        ),
        shown,
    )
}

/// The zooms the viewer offers: Fit (0), then shares of the frame's own pixels.
pub const ZOOMS: [f32; 4] = [0.0, 0.5, 1.0, 2.0];

/// A zoom as its menu names it: "Fit", "50%".
pub fn zoom_words(zoom: f32) -> String {
    if zoom <= 0.0 {
        "Fit".to_owned()
    } else {
        format!("{}%", (zoom * 100.0).round() as i64)
    }
}

/// Where a frame `frame` pixels big is drawn over the picture `card` at
/// `zoom`: the card itself at Fit (or with no frame size); else that share
/// of its pixels, one frame pixel a device pixel at 100% (`scale` device
/// pixels to the point), centred on the card.
pub fn zoomed(card: Bounds<Pixels>, frame: (u32, u32), zoom: f32, scale: f32) -> Bounds<Pixels> {
    let (width, height) = frame;
    if zoom <= 0.0 || width == 0 || height == 0 {
        return card;
    }
    let scale = scale.max(1.0);
    let shown = size(
        px(width as f32 * zoom / scale),
        px(height as f32 * zoom / scale),
    );
    Bounds::new(
        point(
            card.center().x - shown.width / 2.0,
            card.center().y - shown.height / 2.0,
        ),
        shown,
    )
}

pub(super) fn to_pt(at: Point<Pixels>) -> Pt {
    (f64::from(f32::from(at.x)), f64::from(f32::from(at.y)))
}

pub(super) fn to_point((x, y): Pt) -> Point<Pixels> {
    point(px(x as f32), px(y as f32))
}

// ------------------------------------------------------------------ canvas

/// The frame currently shown on the stage, with its source RGBA bytes and
/// uploaded dimensions so prepaint can resample cleanly on resize or zoom.
pub(super) struct FramePicture {
    pub(super) id: u64,
    pub(super) image: Arc<RenderImage>,
    pub(super) pixels: Arc<[u8]>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) shown_size: (u32, u32),
}

/// Cached display-sized resample kept when the stage resizes or zooms while
/// showing a paused frame.
pub(super) struct ScaledPicture {
    frame_id: u64,
    size: (u32, u32),
    pub(super) image: Arc<RenderImage>,
}

/// One spatiotemporal interaction pin ready to paint in normalized `[0, 1]^2` picture coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct InteractionPin {
    pub kind: kerf_bridge::InteractionKind,
    pub uv: [f32; 2],
    pub penetrates: bool,
    pub note: String,
}

/// Filters `markers` down to spatiotemporal interaction pins active around `at_sec` (within
/// `window_sec` on either side of `[start_sec, end_sec]`) that have valid normalized screen coords.
pub fn active_interactions(
    markers: &[kerf_bridge::InteractionMarker],
    at_sec: f64,
    window_sec: f64,
) -> Vec<InteractionPin> {
    if !at_sec.is_finite() {
        return Vec::new();
    }
    let pad = window_sec.max(0.0);
    markers
        .iter()
        .filter_map(|m| {
            let [u, v] = m.screen_xy?;
            if !(u.is_finite() && v.is_finite()) {
                return None;
            }
            if at_sec >= m.start_sec - pad && at_sec <= m.end_sec + pad {
                Some(InteractionPin {
                    kind: m.kind,
                    uv: [u.clamp(0.0, 1.0) as f32, v.clamp(0.0, 1.0) as f32],
                    penetrates: m.penetrates,
                    note: m.note.clone(),
                })
            } else {
                None
            }
        })
        .collect()
}

/// What the picture's canvas paints this frame, worked out as the stage
/// draws.
pub(super) struct Painting {
    /// The shape the picture is placed at.
    pub(super) aspect: f32,
    /// The frame's own pixels, and the viewer's zoom on them.
    pub(super) frame_size: (u32, u32),
    pub(super) zoom: f32,
    /// The frame shown, and its pixels.
    pub(super) frame: Option<FramePicture>,
    /// A poster stands in whole over it: the frame is not drawn.
    pub(super) covering: bool,
    /// The frame wiping away as a reel's side changed, and how far.
    pub(super) wipe: Option<(Arc<RenderImage>, f32)>,
    /// The reel's Before still, and where its line is across the picture.
    pub(super) compare: Option<(Arc<RenderImage>, f32)>,
    pub(super) safe_zones: bool,
    /// Active spatiotemporal interaction pins at the playhead (when View ▸ Interactions is on).
    pub(super) interactions: Vec<InteractionPin>,
    /// How clear the light round the picture is, its hue, and since when
    /// it runs.
    pub(super) edge: f32,
    pub(super) hue_color: Rgba,
    pub(super) since: Instant,
}

/// What `picture_canvas`'s prepaint hands to `paint_picture`.
struct Prepared {
    placement: Placement,
    drawn: Bounds<Pixels>,
    framed: bool,
    display: Option<(Bounds<Pixels>, Arc<RenderImage>)>,
}

impl StageView {
    /// The picture as last placed, in the window's coordinates: where what
    /// the workspace flies from the picture leaves from.
    pub fn picture_bounds(&self) -> Option<Bounds<Pixels>> {
        self.picture.get()
    }

    /// The canvas the picture is painted on, filling the stage. As it is
    /// laid out it keeps where the stage and the picture are for skimming
    /// and flights; pictures let go of since it last drew leave the
    /// atlas then, as nothing drawn from now on shows them.
    pub(super) fn picture_canvas(
        &self,
        mut painting: Painting,
        _cx: &Context<Self>,
    ) -> impl IntoElement + use<> {
        let area_cell = self.area.clone();
        let picture_cell = self.picture.clone();
        let scaled_cell = self.scaled.clone();
        let retired = self.retired.clone();
        let session = self.session.clone();
        let (aspect, frame_size, zoom) = (painting.aspect, painting.frame_size, painting.zoom);
        let covering = painting.covering;
        let frame = painting.frame.take();
        canvas(
            move |bounds, window, cx| {
                for image in retired.take() {
                    cx.drop_image(image, Some(window));
                }
                if area_cell.get() != Some(bounds) {
                    area_cell.set(Some(bounds));
                    window.refresh();
                }
                let scale = window.scale_factor().max(1.0);
                let placement = place(bounds, aspect, scale);
                picture_cell.set(Some(placement.picture));
                let drawn = snap_bounds(zoomed(placement.picture, frame_size, zoom, scale), scale);
                let target_rect = if zoom > 0.0 { drawn } else { placement.picture };
                let target_px = (
                    (f32::from(target_rect.size.width) * scale).round().max(1.0) as u32,
                    (f32::from(target_rect.size.height) * scale)
                        .round()
                        .max(1.0) as u32,
                );
                let framed = frame.is_some();
                if !framed || covering {
                    session.read(cx).set_picture_target(target_px);
                }
                let display = if let (Some(frame), false) = (frame, covering) {
                    let card = snap_bounds(contain(target_rect, frame.width, frame.height), scale);
                    let card_px = (
                        (f32::from(card.size.width) * scale).round().max(1.0) as u32,
                        (f32::from(card.size.height) * scale).round().max(1.0) as u32,
                    );
                    // The session scales the frames to come to the card this one is
                    // drawn in, pixel for pixel, so none is scaled again here.
                    session.read(cx).set_picture_target(card_px);
                    let wanted =
                        editor_session::session::fitted_size((frame.width, frame.height), card_px);
                    let image = if frame.shown_size == wanted {
                        if let Some(old) = scaled_cell.borrow_mut().take() {
                            cx.drop_image(old.image, Some(window));
                        }
                        frame.image
                    } else {
                        let frame_id = frame.id;
                        let cached = scaled_cell
                            .borrow()
                            .as_ref()
                            .filter(|entry| entry.frame_id == frame_id && entry.size == wanted)
                            .map(|entry| entry.image.clone());
                        match cached {
                            Some(image) => image,
                            None => match editor_session::session::render_image_scaled(
                                &frame.pixels,
                                frame.width,
                                frame.height,
                                Some(wanted),
                            ) {
                                Some((image, size)) => {
                                    if let Some(old) =
                                        scaled_cell.borrow_mut().replace(ScaledPicture {
                                            frame_id,
                                            size,
                                            image: image.clone(),
                                        })
                                    {
                                        cx.drop_image(old.image, Some(window));
                                    }
                                    image
                                }
                                None => frame.image,
                            },
                        }
                    };
                    Some((card, image))
                } else {
                    if let Some(old) = scaled_cell.borrow_mut().take() {
                        cx.drop_image(old.image, Some(window));
                    }
                    None
                };
                Prepared {
                    placement,
                    drawn,
                    framed,
                    display,
                }
            },
            move |_bounds, prepared: Prepared, window, _cx| {
                paint_picture(prepared, painting, window);
            },
        )
        .absolute()
        .size_full()
    }
}

/// Paints the neutral studio frame, the video frame in it (or nothing under
/// a poster standing in whole), the reel's wipe and Before still, optional
/// safe zones, and the animated light round its edge.
fn paint_picture(prepared: Prepared, painting: Painting, window: &mut Window) {
    let Prepared {
        placement,
        drawn,
        framed,
        display,
    } = prepared;
    let Painting {
        zoom,
        wipe,
        compare,
        safe_zones,
        interactions,
        edge,
        hue_color,
        since,
        ..
    } = painting;
    // Neutral studio monitor frame: subtle border, no device mockup clutter.
    window.paint_quad(quad(
        placement.frame,
        Corners::all(placement.frame_radius),
        over_picture::bezel(),
        px(1.0),
        theme::line2(),
        BorderStyle::Solid,
    ));
    window.paint_quad(quad(
        placement.picture,
        Corners::all(placement.picture_radius),
        theme::overlay_screen(),
        px(0.0),
        theme::line(),
        BorderStyle::Solid,
    ));
    if let Some((card, image)) = display {
        // Whole, at its own shape; zoomed, cut to the picture.
        if zoom > 0.0 {
            window.with_content_mask(
                Some(ContentMask {
                    bounds: placement.picture,
                }),
                |window| {
                    if let Err(error) = window.paint_image(
                        placement.picture,
                        card,
                        Corners::all(placement.picture_radius),
                        image,
                        0,
                        false,
                    ) {
                        log::warn!("the viewer's picture did not draw: {error}");
                    }
                },
            );
        } else {
            if let Err(error) = window.paint_image(
                card,
                card,
                Corners::all(placement.picture_radius),
                image,
                0,
                false,
            ) {
                log::warn!("the viewer's picture did not draw: {error}");
            }
            // What was showing as the side changed, wiping away
            // to the right as what shows now comes in.
            if let Some((from, t)) = &wipe {
                let edge = card.left() + card.size.width * *t;
                let kept = Bounds::from_corners(point(edge, card.top()), card.bottom_right());
                window.with_content_mask(Some(ContentMask { bounds: kept }), |window| {
                    if let Err(error) = window.paint_image(
                        card,
                        card,
                        Corners::all(placement.picture_radius),
                        from.clone(),
                        0,
                        false,
                    ) {
                        log::warn!("the picture wiped away did not draw: {error}");
                    }
                });
                window.paint_quad(fill(
                    Bounds::new(
                        point(edge - px(1.0), card.top()),
                        size(px(2.0), card.size.height),
                    ),
                    over_picture::line(),
                ));
            }
            // What it was, left of the moving line; what it is, right of it.
            if let Some((still, at)) = &compare {
                paint_compare(window, card, placement.picture_radius, still.clone(), *at);
            }
        }
    }
    // Over a picture, not over the words standing in for one.
    if safe_zones && framed {
        window.with_content_mask(
            Some(ContentMask {
                bounds: placement.picture,
            }),
            |window| paint_safe_zones(window, drawn),
        );
    }
    if !interactions.is_empty() && framed {
        window.with_content_mask(
            Some(ContentMask {
                bounds: placement.picture,
            }),
            |window| paint_interactions(window, drawn, &interactions),
        );
    }
    if edge > 0.001 {
        paint_edge_light(window, placement, hue_color, edge, since);
    }
}

/// Crisp, non-animated spatiotemporal interaction pins over the picture:
/// - `Contact3d`: amber (or red on penetration) target reticle + inner crosshair;
/// - `ZSwap`: accent depth-swap bracket pair;
/// - `ScreenOverlap`: subtle neutral corner brackets.
fn paint_interactions(window: &mut Window, picture: Bounds<Pixels>, pins: &[InteractionPin]) {
    let (x, y) = (f32::from(picture.origin.x), f32::from(picture.origin.y));
    let (w, h) = (
        f32::from(picture.size.width),
        f32::from(picture.size.height),
    );
    if w < 24.0 || h < 24.0 {
        return;
    }
    let rect = |left: f32, top: f32, across: f32, down: f32| {
        Bounds::new(
            point(px(left.round()), px(top.round())),
            size(px(across.round().max(1.0)), px(down.round().max(1.0))),
        )
    };
    for pin in pins {
        let cx = x + w * pin.uv[0];
        let cy = y + h * pin.uv[1];
        match pin.kind {
            kerf_bridge::InteractionKind::Contact3d => {
                let color = if pin.penetrates {
                    theme::neg()
                } else {
                    theme::warn()
                };
                let r = 10.0;
                let t = 5.0;
                // Four corner ticks + 8 pt crosshair.
                for line in [
                    rect(cx - r, cy - r, t, 2.0),
                    rect(cx - r, cy - r, 2.0, t),
                    rect(cx + r - t, cy - r, t, 2.0),
                    rect(cx + r - 2.0, cy - r, 2.0, t),
                    rect(cx - r, cy + r - 2.0, t, 2.0),
                    rect(cx - r, cy + r - t, 2.0, t),
                    rect(cx + r - t, cy + r - 2.0, t, 2.0),
                    rect(cx + r - 2.0, cy + r - t, 2.0, t),
                    rect(cx - 4.0, cy - 0.5, 8.0, 1.5),
                    rect(cx - 0.5, cy - 4.0, 1.5, 8.0),
                ] {
                    window.paint_quad(fill(line, color));
                }
            }
            kerf_bridge::InteractionKind::ZSwap => {
                let color = theme::accent();
                let r = 8.0;
                // Left and right depth-crossing brackets + centre dot.
                for line in [
                    rect(cx - r, cy - r, 2.0, r * 2.0),
                    rect(cx - r, cy - r, 5.0, 2.0),
                    rect(cx - r, cy + r - 2.0, 5.0, 2.0),
                    rect(cx + r - 2.0, cy - r, 2.0, r * 2.0),
                    rect(cx + r - 5.0, cy - r, 5.0, 2.0),
                    rect(cx + r - 5.0, cy + r - 2.0, 5.0, 2.0),
                    rect(cx - 2.0, cy - 2.0, 4.0, 4.0),
                ] {
                    window.paint_quad(fill(line, color));
                }
            }
            kerf_bridge::InteractionKind::ScreenOverlap => {
                let color = over_picture::tick();
                let r = 7.0;
                let t = 4.0;
                for line in [
                    rect(cx - r, cy - r, t, 1.0),
                    rect(cx - r, cy - r, 1.0, t),
                    rect(cx + r - t, cy + r - 1.0, t, 1.0),
                    rect(cx + r - 1.0, cy + r - t, 1.0, t),
                ] {
                    window.paint_quad(fill(line, color));
                }
            }
        }
    }
}

/// The broadcast safe zones: action safe, a 1 pt line just inside a rect
/// 3.5% in from every edge; title safe, 5% in, shown by 16 pt ticks at its
/// corners; and a 12 pt cross at the centre.
fn paint_safe_zones(window: &mut Window, picture: Bounds<Pixels>) {
    let (x, y) = (f32::from(picture.origin.x), f32::from(picture.origin.y));
    let (w, h) = (
        f32::from(picture.size.width),
        f32::from(picture.size.height),
    );
    if w < 2.0 * SAFE_TICK || h < 2.0 * SAFE_TICK {
        return;
    }
    let rect = |left: f32, top: f32, across: f32, down: f32| {
        Bounds::new(
            point(px(left.round()), px(top.round())),
            size(px(across.round().max(1.0)), px(down.round().max(1.0))),
        )
    };
    let (ax, ay) = (x + w * ACTION_SAFE, y + h * ACTION_SAFE);
    let (aw, ah) = (w * (1.0 - 2.0 * ACTION_SAFE), h * (1.0 - 2.0 * ACTION_SAFE));
    for line in [
        rect(ax, ay, aw, 1.0),
        rect(ax, ay + ah - 1.0, aw, 1.0),
        rect(ax, ay + 1.0, 1.0, ah - 2.0),
        rect(ax + aw - 1.0, ay + 1.0, 1.0, ah - 2.0),
    ] {
        window.paint_quad(fill(line, theme::lineh()));
    }
    let (tx, ty) = (x + w * TITLE_SAFE, y + h * TITLE_SAFE);
    let (right, bottom) = (x + w * (1.0 - TITLE_SAFE), y + h * (1.0 - TITLE_SAFE));
    let k = SAFE_TICK;
    let tick = over_picture::tick();
    for line in [
        rect(tx, ty, k, 1.0),
        rect(tx, ty + 1.0, 1.0, k - 1.0),
        rect(right - k, ty, k, 1.0),
        rect(right - 1.0, ty + 1.0, 1.0, k - 1.0),
        rect(tx, bottom - 1.0, k, 1.0),
        rect(tx, bottom - k, 1.0, k - 1.0),
        rect(right - k, bottom - 1.0, k, 1.0),
        rect(right - 1.0, bottom - k, 1.0, k - 1.0),
    ] {
        window.paint_quad(fill(line, tick));
    }
    let (cx, cy) = (x + w / 2.0, y + h / 2.0);
    let half = SAFE_CROSS / 2.0;
    window.paint_quad(fill(rect(cx - half, cy, SAFE_CROSS, 1.0), tick));
    window.paint_quad(fill(rect(cx, cy - half, 1.0, SAFE_CROSS), tick));
}
