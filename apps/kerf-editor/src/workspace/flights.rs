//! What travels over the window ([`Flight`]): the picture's stand-in growing
//! out of what it came from, the picture going back into its card, and what
//! is let go as its landing goes. Where each is at a moment (the
//! `*_flight_at` curves), where it lands as that is laid out now, and how it
//! is drawn over everything ([`flown`]).

use super::panel::{picture_in, StageSlot};
use super::{Regions, Workspace};
use editor_ui::motion;
use editor_ui::theme::motion::{STAND_IN_MOST, STAND_IN_RELEASE};
use editor_ui::theme::{self, motion as scene};
use gpui::{
    div, img, point, prelude::*, px, size, AnyElement, App, Bounds, Context, ObjectFit, Pixels,
    RenderImage, Window,
};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Something travelling over the window, from where it leaves to where it
/// lands, an `img` over everything ([`Workspace::flights_now`]).
pub(super) struct Flight {
    image: Arc<RenderImage>,
    /// `image` is a frame of the picture (the stage's own), which leaves
    /// the atlas once it has landed unless the stage still shows it or
    /// another flight carries it; else a poster, the artwork's, which stays.
    frame: bool,
    from: Bounds<Pixels>,
    to: Bounds<Pixels>,
    /// When it leaves.
    started: Instant,
    kind: FlightKind,
}

/// What a flight is, which says how it goes and how it is drawn.
#[derive(Clone, Debug, PartialEq)]
pub enum FlightKind {
    /// The picture's stand-in growing out of what it came from into the
    /// picture, whole on black ([`grow_flight_at`]); it lands where the
    /// picture is to be, and holds there while a picture is coming, until
    /// it comes (the frame shown is no longer `frame`), or nothing is
    /// coming: then, `released`, it fades.
    Grow {
        frame: Option<usize>,
        released: Option<Instant>,
    },
    /// The picture going back into cut `proposal`'s card, whole on black
    /// ([`back_flight_at`]); it lands where the card's picture is drawn.
    Back { proposal: String },
    /// A flight (`was`, drawn as it was) whose landing went away before
    /// it got there, the panel going: it holds where it had got to and fades
    /// there from how clear it was ([`let_go_flight_at`]).
    LetGo { was: Box<FlightKind>, clear: f32 },
}

impl FlightKind {
    /// Where it is `elapsed` after it left: how far along and how clear;
    /// None once it has gone.
    pub fn at(&self, elapsed: Duration) -> Option<(f32, f32)> {
        match self {
            FlightKind::Grow { released, .. } => grow_flight_at(
                elapsed,
                released.map(|at| elapsed.saturating_sub(at.elapsed())),
            ),
            FlightKind::Back { .. } => back_flight_at(elapsed),
            FlightKind::LetGo { clear, .. } => let_go_flight_at(elapsed, *clear),
        }
    }

    /// Whether it flies on when the preview panel closes: the picture's
    /// stand-in lands in the panel, so it is let go; the rest land outside
    /// the panel (a frame going home, the picture going back into its card)
    /// or are already let go.
    pub fn flies_on(&self) -> bool {
        !matches!(self, FlightKind::Grow { .. })
    }
}

/// What is drawn of a flight this frame.
pub(super) struct Drawn {
    bounds: Bounds<Pixels>,
    opacity: f32,
    image: Arc<RenderImage>,
    kind: FlightKind,
}

impl Workspace {
    /// What flies this frame: each flight where it has got to and how
    /// clear, `to` following what it lands on (the picture where it is to
    /// be, a card where the conversation lays it). One that has landed and
    /// faded goes; a frame it carried leaves the atlas unless the stage
    /// still shows it. Frames are asked for while any flies.
    pub(super) fn flights_now(
        &mut self,
        picture_home: Option<Bounds<Pixels>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Vec<Drawn> {
        let now = Instant::now();
        let mut drawn = Vec::new();
        // What was called off goes as what has landed does.
        let mut landed = std::mem::take(&mut self.called_off);
        for flight in std::mem::take(&mut self.flights) {
            // Where it lands, as that is now.
            let to = match &flight.kind {
                FlightKind::Grow { .. } => picture_home,
                FlightKind::Back { proposal } => self.chat.read(cx).cut_picture_bounds(proposal),
                FlightKind::LetGo { .. } => None,
            }
            .unwrap_or(flight.to);
            let mut flight = Flight { to, ..flight };
            self.hold_or_release(&mut flight, cx);
            let Some(elapsed) = now.checked_duration_since(flight.started) else {
                // Not left yet: it waits its turn, unseen.
                window.request_animation_frame();
                self.flights.push(flight);
                continue;
            };
            match flight.kind.at(elapsed) {
                Some((along, opacity)) => {
                    window.request_animation_frame();
                    drawn.push(Drawn {
                        bounds: lerp_bounds(flight.from, flight.to, along),
                        opacity,
                        image: flight.image.clone(),
                        kind: flight.kind.clone(),
                    });
                    self.flights.push(flight);
                }
                None => landed.push(flight),
            }
        }
        for flight in landed {
            if !flight.frame {
                continue;
            }
            let shown = self
                .session
                .read(cx)
                .picture
                .as_ref()
                .is_some_and(|picture| Arc::ptr_eq(&picture.image, &flight.image));
            let flying = self
                .flights
                .iter()
                .any(|other| Arc::ptr_eq(&other.image, &flight.image));
            if !shown && !flying {
                cx.drop_image(flight.image, Some(window));
            }
        }
        drawn
    }

    /// The picture's stand-in, landed, is let go once its picture comes
    /// (the frame shown changed), nothing is coming any more (no render,
    /// Kerf not at work), or it has held for [`STAND_IN_MOST`].
    fn hold_or_release(&self, flight: &mut Flight, cx: &App) {
        let FlightKind::Grow { frame, released } = &mut flight.kind else {
            return;
        };
        if released.is_some() {
            return;
        }
        let elapsed = flight.started.elapsed();
        if elapsed < scene::STAGE {
            return;
        }
        let session = self.session.read(cx);
        let shown = session
            .picture
            .as_ref()
            .map(|picture| Arc::as_ptr(&picture.image) as usize);
        let came = shown.is_some() && shown != *frame;
        let coming = session.state.preview.rendering() || session.state.work.busy();
        if came || !coming || elapsed >= scene::STAGE + STAND_IN_MOST {
            *released = Some(Instant::now());
        }
    }

    /// Where the picture is to be once the panel has come to rest: where
    /// the stage placed it last frame (`stage`, as it was laid out then),
    /// moved by as far as the panel had still to come, else where the stage
    /// would place it in its slot as `regions` lay the window out now.
    pub(super) fn picture_home(
        &self,
        stage: Option<StageSlot>,
        regions: &Regions,
        cx: &App,
    ) -> Bounds<Pixels> {
        let session = self.session.read(cx);
        let placed = stage.and_then(|drawn| {
            self.stage
                .read(cx)
                .picture_bounds()
                .map(|picture| (picture, drawn.panel_top))
        });
        match placed {
            Some((picture, (drawn, rest))) => Bounds::new(
                point(picture.origin.x, picture.origin.y + px(rest - drawn)),
                picture.size,
            ),
            None => picture_in(
                self.picture_slot(regions),
                editor_stage::stage::shown_aspect(session),
            ),
        }
    }

    /// The picture comes in growing out of `origin` (a cut's card, a
    /// footage tile, over the composer), its stand-in `poster` flying from
    /// there to where the picture will be over `STAGE` as the panel comes
    /// in under it, unseen, and the conversation gives way. With nowhere
    /// to grow from, nothing to stand in, or under Reduce Motion, the panel
    /// simply comes in over `STAGE`.
    fn grow_picture(
        &mut self,
        origin: Option<Bounds<Pixels>>,
        poster: Option<Arc<RenderImage>>,
        cx: &mut Context<Self>,
    ) {
        if self.panel_open {
            return;
        }
        self.open_panel(scene::STAGE, cx);
        let (Some(origin), Some(poster), false) = (origin, poster, motion::reduced()) else {
            return;
        };
        let now = Instant::now();
        self.going_back = None;
        self.call_off_picture();
        let shown = self
            .session
            .read(cx)
            .picture
            .as_ref()
            .map(|picture| picture.image.clone());
        let frame = shown.as_ref().map(|image| Arc::as_ptr(image) as usize);
        // The stand-in is the frame shown when there was no poster for it.
        let is_frame = shown.is_some_and(|image| Arc::ptr_eq(&image, &poster));
        self.flights.push(Flight {
            image: poster,
            frame: is_frame,
            from: origin,
            // Where the picture will be follows as it is laid out.
            to: origin,
            started: now,
            kind: FlightKind::Grow {
                frame,
                released: None,
            },
        });
        self.grow = Some(now);
        cx.notify();
    }

    /// A cut's card was pressed: the picture grows out of its picture.
    pub(super) fn grow_from_card(
        &mut self,
        proposal: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let chat = self.chat.read(cx);
        let origin = chat.cut_picture_bounds(proposal);
        let poster = chat.cut_poster(proposal, cx).or_else(|| {
            self.session
                .read(cx)
                .picture
                .as_ref()
                .map(|picture| picture.image.clone())
        });
        self.grow_picture(origin, poster, cx);
        window.refresh();
    }

    /// A cut arrived with the panel closed: the picture grows out of what
    /// its first clip came from, its card where it shows, else its
    /// footage's tile (which it takes), else over the composer.
    pub(super) fn grow_for_cut(&mut self, cx: &mut Context<Self>) {
        let session = self.session.read(cx);
        let cut = session.live_cut();
        let first = cut
            .map(|(_, cut)| cut)
            .into_iter()
            .chain(std::iter::once(session.timeline()))
            .find_map(first_picture_source);
        let card = cut.and_then(|(proposal, _)| {
            let chat = self.chat.read(cx);
            chat.cut_picture_bounds(&proposal.proposal_id)
                .map(|bounds| (bounds, chat.cut_poster(&proposal.proposal_id, cx)))
        });
        let (origin, poster) = match (card, first) {
            (Some((bounds, poster)), _) => (Some(bounds), poster),
            (None, Some(source)) => {
                let poster = session.artwork.poster(&source);
                let tile = self.chat.read(cx).footage_tile_bounds(&source);
                let origin = tile.or_else(|| self.chat.read(cx).over_composer());
                if tile.is_some() {
                    self.chat
                        .update(cx, |chat, cx| chat.take_footage(&source, cx));
                }
                (origin, poster)
            }
            (None, None) => (None, None),
        };
        self.grow_picture(origin, poster, cx);
    }

    /// The picture is put away while its cut's card is in sight: it goes
    /// back into the card's picture over `PANEL` as the panel goes, the
    /// stage not drawn meanwhile. Not under Reduce Motion.
    pub(super) fn send_picture_back(&mut self, cx: &mut Context<Self>) {
        if motion::reduced() || !self.panel_open {
            return;
        }
        let chat = self.chat.read(cx);
        let Some(proposal) = chat.stage_proposal().map(str::to_owned) else {
            return;
        };
        let Some(card) = chat.cut_picture_bounds(&proposal) else {
            return;
        };
        let poster = chat.cut_poster(&proposal, cx);
        let session = self.session.read(cx);
        let image = match (session.picture.as_ref(), poster) {
            (Some(picture), _) => Some((picture.image.clone(), true)),
            (None, poster) => poster.map(|poster| (poster, false)),
        };
        let (Some((image, frame)), Some(from)) = (image, self.stage.read(cx).picture_bounds())
        else {
            return;
        };
        let now = Instant::now();
        self.call_off_picture();
        self.grow = None;
        self.flights.push(Flight {
            image,
            frame,
            from,
            to: card,
            started: now,
            kind: FlightKind::Back { proposal },
        });
        self.going_back = Some(now);
        cx.notify();
    }

    /// The picture's stand-in and the picture going back into its card
    /// are called off, for another to take over.
    fn call_off_picture(&mut self) {
        let (off, on): (Vec<Flight>, Vec<Flight>) = std::mem::take(&mut self.flights)
            .into_iter()
            .partition(|flight| {
                matches!(
                    flight.kind,
                    FlightKind::Grow { .. } | FlightKind::Back { .. }
                )
            });
        self.flights = on;
        self.called_off.extend(off);
    }

    /// As the preview panel closes, the picture's stand-in flying into it
    /// has nowhere to land: it is let go where it has got to, fading there
    /// ([`let_go_flight_at`]). Going before it had grown, the stage is not
    /// drawn as the panel goes.
    pub(super) fn let_flights_go(&mut self) {
        let now = Instant::now();
        let mut stand_in = false;
        for flight in std::mem::take(&mut self.flights) {
            if flight.kind.flies_on() {
                self.flights.push(flight);
                continue;
            }
            stand_in |= matches!(flight.kind, FlightKind::Grow { .. });
            let Some(elapsed) = now.checked_duration_since(flight.started) else {
                self.called_off.push(flight);
                continue;
            };
            match flight.kind.at(elapsed) {
                Some((along, clear)) => {
                    let here = lerp_bounds(flight.from, flight.to, along);
                    let was = Box::new(flight.kind.clone());
                    self.flights.push(Flight {
                        from: here,
                        to: here,
                        started: now,
                        kind: FlightKind::LetGo { was, clear },
                        ..flight
                    });
                }
                None => self.called_off.push(flight),
            }
        }
        if stand_in {
            self.going_back = Some(now);
        }
    }

    /// The picture growing out of what it came from while it still is (its
    /// stand-in landing, the stage showing): since when. Once that is over
    /// it is no longer growing, whenever the window next looks.
    fn growing(&self) -> Option<Instant> {
        self.grow
            .filter(|since| since.elapsed() < scene::STAGE + scene::FLIGHT_LAND.max(scene::SETTLE))
    }

    /// How much of the stage is drawn now: whole, except while the picture
    /// grows ([`grow_shows`]) or goes back into its card (not at all, as
    /// the panel goes).
    pub(super) fn panel_shows(&self) -> f32 {
        let going_back = self
            .going_back
            .is_some_and(|since| since.elapsed() < scene::PANEL);
        if going_back {
            return 0.0;
        }
        self.growing()
            .map(|since| grow_shows(since.elapsed()))
            .unwrap_or(1.0)
    }
}

/// A flight as it is drawn this frame: a frame going home covers its box,
/// rounded as the picture is; the picture growing or going back is shown
/// whole on black, as the stage shows it.
pub(super) fn flown(drawn: Drawn) -> AnyElement {
    let Drawn {
        bounds,
        opacity,
        image,
        kind,
    } = drawn;
    // Let go, it is drawn as it was flying.
    let kind = match kind {
        FlightKind::LetGo { was, .. } => *was,
        kind => kind,
    };
    let whole = matches!(kind, FlightKind::Grow { .. } | FlightKind::Back { .. });
    let radius = theme::radius::CARD;
    let fit = if whole {
        ObjectFit::Contain
    } else {
        ObjectFit::Cover
    };
    div()
        .absolute()
        .left(bounds.origin.x)
        .top(bounds.origin.y)
        .w(bounds.size.width)
        .h(bounds.size.height)
        .opacity(opacity)
        // Cut to its box.
        .overflow_hidden()
        .rounded(px(radius))
        .when(whole, |flight| flight.bg(gpui::black()))
        .child(img(image).size_full().rounded(px(radius)).object_fit(fit))
        .into_any_element()
}

/// Where the picture's stand-in is at `elapsed` as the picture grows out
/// of what it came from: how far along (eased, over [`scene::STAGE`]),
/// whole, holding where it landed until it is let go (`released`, that
/// long after it left; None: not yet), then fading over
/// [`STAND_IN_RELEASE`] over the picture. None once it has gone.
pub fn grow_flight_at(elapsed: Duration, released: Option<Duration>) -> Option<(f32, f32)> {
    let Some(released) = released else {
        let t = elapsed.as_secs_f32() / scene::STAGE.as_secs_f32();
        return Some((motion::ease(t.clamp(0.0, 1.0)), 1.0));
    };
    let fades_from = released.max(scene::STAGE);
    if elapsed >= fades_from + STAND_IN_RELEASE {
        return None;
    }
    let t = elapsed.as_secs_f32() / scene::STAGE.as_secs_f32();
    let fading =
        (elapsed.as_secs_f32() - fades_from.as_secs_f32()) / STAND_IN_RELEASE.as_secs_f32();
    Some((
        motion::ease(t.clamp(0.0, 1.0)),
        1.0 - fading.clamp(0.0, 1.0),
    ))
}

/// Where the picture is at `elapsed` as it goes back into its card: how
/// far along (eased, over [`scene::PANEL`], as the panel goes), whole,
/// then fading over [`scene::FLIGHT_LAND`] over the card's own.
pub fn back_flight_at(elapsed: Duration) -> Option<(f32, f32)> {
    travel_then_fade(elapsed, scene::PANEL, scene::FLIGHT_LAND)
}

/// What flew, let go where it had got to as its landing went away, `clear`
/// as it was then: there (all along), fading from `clear` over
/// [`scene::FLIGHT_LAND`], as one that has landed. None once it has gone.
pub fn let_go_flight_at(elapsed: Duration, clear: f32) -> Option<(f32, f32)> {
    if elapsed >= scene::FLIGHT_LAND {
        return None;
    }
    let fading = elapsed.as_secs_f32() / scene::FLIGHT_LAND.as_secs_f32();
    Some((1.0, clear.clamp(0.0, 1.0) * (1.0 - fading)))
}

/// Eased along over `travel`, whole; then fading over `land`. Under
/// Reduce Motion nothing flies, so this is never asked then.
fn travel_then_fade(elapsed: Duration, travel: Duration, land: Duration) -> Option<(f32, f32)> {
    if elapsed >= travel + land {
        return None;
    }
    let t = elapsed.as_secs_f32() / travel.as_secs_f32().max(f32::EPSILON);
    let fading =
        (elapsed.as_secs_f32() - travel.as_secs_f32()) / land.as_secs_f32().max(f32::EPSILON);
    Some((
        motion::ease(t.clamp(0.0, 1.0)),
        1.0 - fading.clamp(0.0, 1.0),
    ))
}

/// How much of the stage shows `elapsed` after the picture began to grow:
/// once its stand-in has landed, over [`scene::FLIGHT_LAND`].
pub fn grow_shows(elapsed: Duration) -> f32 {
    let t = (elapsed.as_secs_f32() - scene::STAGE.as_secs_f32()) / scene::FLIGHT_LAND.as_secs_f32();
    motion::ease(t.clamp(0.0, 1.0))
}

/// The footage played by the first clip of `timeline`'s first picture track:
/// what the picture grows out of.
fn first_picture_source(timeline: &editor_state::model::Timeline) -> Option<String> {
    timeline
        .tracks
        .iter()
        .filter(|track| track.kind == editor_state::model::TrackKind::Video)
        .find_map(|track| {
            let clip = track
                .clips
                .iter()
                .min_by(|a, b| a.timeline_start.total_cmp(&b.timeline_start))?;
            clip.source_id.clone()
        })
}

/// The rect `along` (0..1) of the way from `from` to `to`.
pub fn lerp_bounds(from: Bounds<Pixels>, to: Bounds<Pixels>, along: f32) -> Bounds<Pixels> {
    let mix = |a: Pixels, b: Pixels| a + (b - a) * along;
    Bounds::new(
        point(
            mix(from.origin.x, to.origin.x),
            mix(from.origin.y, to.origin.y),
        ),
        size(
            mix(from.size.width, to.size.width),
            mix(from.size.height, to.size.height),
        ),
    )
}
