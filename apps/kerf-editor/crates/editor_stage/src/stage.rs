//! The stage: the picture and nothing round it, with its transport over
//! its foot while it rests or the pointer moves over it (playing untouched,
//! the picture is alone). No timeline lies under the picture: time is moved
//! through on the transport's bar, or by its keys.
//!
//! Closed, the stage is a bar one line tall instead ([`StageView::set_form`]):
//! the picture small at its left, Play, the time and the same bar to move
//! through it, and what opens it into the picture again.
//!
//! Nothing colours the picture: the room around it stays neutral. While
//! something works a light runs round just inside the picture's edge (blue
//! for Kerf, amber for rendering, amber winning) and a quiet chip at its top
//! left says what runs. Under Reduce Motion the ring is still.
//!
//! A click on the picture plays or pauses. A pointer only passing over it
//! changes nothing: the picture once showed the program under the pointer,
//! and a picture that moved without being asked read as one out of hand.

mod activity;
mod caption;
pub mod hud;
mod picture;
mod preview;
mod reel;
mod stand_in;
mod transport;

pub use activity::{kerf_cutting, pulse_level};
pub use hud::{render_card_shows, render_stop_holds, RenderCard};
pub use picture::{
    active_interactions, shown_aspect, snap_bounds, wide, zoom_words, zoomed, InteractionPin,
    WIDE_FROM, ZOOMS,
};
pub use preview::{preview_chip_words, preview_offer, previewed_version, PreviewOffer};
pub use reel::{base64_decode, compare_at};
pub use stand_in::{placed_clips, poster_source, releases_cover};
pub use transport::{
    meter_bar_fill, next_volume_step, seek_share, transport_reasons, transport_reasons_typed,
    transport_tip, volume_button_label, TRANSPORT,
};

use activity::{Hue, Said};
use editor_session::session::{BridgeEvent, Session};
use editor_state::store::Change;
use editor_ui::motion::{self, Tween};
use editor_ui::theme::{self, layout, motion as scene};
use editor_ui::ui;
use gpui::{
    div, point, prelude::*, px, App, Bounds, Context, Div, Entity, FocusHandle, Global, KeyContext,
    MouseButton, MouseDownEvent, MouseMoveEvent, Pixels, RenderImage, Subscription, Task, Window,
};
use kerf_bridge::Event;
use picture::{place, FramePicture, Painting, Placement, ScaledPicture};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

/// The viewer's zoom chosen from a menu (the app's View ▸ Viewer Zoom): a
/// percent of the frame's own pixels, 0 to fit it. The window carries it
/// out, bringing the picture in for it.
#[derive(Clone, Debug, PartialEq, gpui::Action)]
#[action(namespace = kerf, no_json)]
pub struct SetZoom {
    pub percent: u32,
}

/// The viewer's render pass chosen from the app's menu (View ▸ Viewer Pass).
#[derive(Clone, Debug, PartialEq, gpui::Action)]
#[action(namespace = kerf, no_json)]
pub struct SetViewerPass {
    pub pass: kerf_bridge::Pass,
}

/// The picture's key context, there while the stage has the focus.
pub const CONTEXT: &str = "Stage";

/// Signals that a keymap was just bound so each stage refreshes its transport
/// shortcut tooltips.
pub fn bind_keys(cx: &mut App) {
    cx.set_global(KeymapBound);
}

/// Set each time a keymap is bound (Settings, View ▸ Keyboard): each stage
/// reads its transport's keys again then.
struct KeymapBound;

impl Global for KeymapBound {}

// --------------------------------------------------------------------- view

pub struct StageView {
    session: Entity<Session>,
    focus_handle: FocusHandle,
    area: Rc<Cell<Option<Bounds<Pixels>>>>,
    /// The picture as last placed, in the window: what a press hits.
    picture: Rc<Cell<Option<Bounds<Pixels>>>>,
    /// The viewer's zoom: 0 fits the frame to the picture; else the share
    /// of its own pixels it is drawn at.
    zoom: f32,
    /// The zoom's menu while it is open, and what drops it as it closes.
    zoom_menu: Option<(Entity<ui::Menu>, Subscription)>,
    hue: Option<Hue>,
    /// The light's hue as it fades out.
    last_hue: Hue,
    edge: Tween,
    edge_since: Instant,
    /// The transport's bar as last laid out, in the window, and whether a
    /// press on it is held: the playhead goes along with the pointer then.
    seek_at: Rc<Cell<Option<Bounds<Pixels>>>>,
    seeking: bool,
    /// The transport over the picture's foot: whether the pointer is over
    /// the picture, when it last moved there and whether that was on the
    /// transport, how much of the transport shows, where it was last laid
    /// out, in the window (a press there is the transport's), and the
    /// timer that draws it gone once the pointer has rested.
    pointer_over: bool,
    pointer_moved: Instant,
    pointer_on_transport: bool,
    controls: Tween,
    transport_at: Rc<Cell<Option<Bounds<Pixels>>>>,
    rests: motion::Redraw,
    /// How far the stage has opened from its bar (0) into the picture (1),
    /// how much of the picture is drawn then (less while it flies in or
    /// out), and where what closes it was laid out, in the window.
    open: f32,
    shows: f32,
    close_at: Rc<Cell<Option<Bounds<Pixels>>>>,
    /// What the chip over the picture said last, kept while it fades out.
    said: Option<Said>,
    /// Ticks the chip's clock once a second while a making runs and
    /// nothing else asks for frames (Reduce Motion).
    clock: Option<Task<()>>,
    /// The snapshot's proposals, their versions and timelines: what the
    /// preview's card says it renders.
    book: Rc<editor_state::book::ProposalBook>,
    /// The proposal whose preview render Stop was pressed on, hidden until
    /// that run ends.
    stopped: Option<String>,
    /// The caption's balanced width on a vertical picture, cached per text/width.
    caption_fit: RefCell<Option<(gpui::SharedString, i32, f32, usize)>>,
    /// The transport's commands' keys in the keymap they were read for.
    keys: (String, HashMap<String, String>),
    /// Why each transport control cannot run, cached per command context.
    transport_asked: Option<(kerf_bridge::CommandContext, HashMap<&'static str, String>)>,
    /// The clips of a cut Kerf builds that have been seen placed, and the
    /// media of the newest: the picture stands in as that clip until its
    /// render comes.
    cut_seen: HashSet<String>,
    cut_newest: Option<String>,
    /// The poster standing in for the picture, and the one before it as it
    /// crossfades over APPEAR.
    stand_in_poster: Option<(String, Instant)>,
    stand_in_before: Option<String>,
    /// Watching what a proposal changed: the segment whose Before still
    /// is asked for or shown ("proposal/index"), the still and since when
    /// its line sweeps; the side last seen, the frame showing as the side
    /// changed (it wipes away once the next frame comes), the wipe, and
    /// the frame last seen.
    compare_key: Option<String>,
    compare: Option<(Arc<RenderImage>, Instant)>,
    reel_side: Option<editor_session::session::ReelSide>,
    wipe_armed: Option<Arc<RenderImage>>,
    wipe: Option<(Arc<RenderImage>, Instant)>,
    last_frame: Option<Arc<RenderImage>>,
    /// Display-sized resample of the paused frame when the stage resized or
    /// zoomed after `Session::show_frame` uploaded it.
    scaled: Rc<RefCell<Option<ScaledPicture>>>,
    /// Pictures let go of, for the atlas to drop as the stage next draws.
    retired: Rc<RefCell<Vec<Arc<RenderImage>>>>,
    _subscriptions: Vec<Subscription>,
}

impl StageView {
    pub fn new(session: Entity<Session>, _window: &mut Window, cx: &mut Context<Self>) -> Self {
        let playhead = session.read(cx).playhead.clone();
        let subscriptions = vec![
            cx.observe(&session, |_, _, cx| cx.notify()),
            // The picture, its caption and the transport's time.
            cx.observe(&playhead, |_, _, cx| cx.notify()),
            // A keymap bound: the transport's tips say its keys.
            cx.observe_global::<KeymapBound>(|this, cx| {
                if this.follow_keymap(cx) {
                    cx.notify();
                }
            }),
            cx.subscribe(&session, |this, _, event: &BridgeEvent, cx| {
                this.bridge_event(&event.0, cx)
            }),
            cx.subscribe(&session, |this, session, change: &Change, cx| {
                this.session_change(&session, change, cx)
            }),
        ];
        Self {
            session,
            focus_handle: cx.focus_handle(),
            area: Rc::new(Cell::new(None)),
            picture: Rc::new(Cell::new(None)),
            zoom: 0.0,
            zoom_menu: None,
            hue: None,
            last_hue: Hue::Kerf,
            edge: Tween::at(0.0),
            edge_since: Instant::now(),
            seek_at: Rc::new(Cell::new(None)),
            seeking: false,
            pointer_over: false,
            pointer_moved: Instant::now(),
            pointer_on_transport: false,
            controls: Tween::at(1.0),
            transport_at: Rc::new(Cell::new(None)),
            rests: motion::Redraw::default(),
            open: 0.0,
            shows: 1.0,
            close_at: Rc::new(Cell::new(None)),
            said: None,
            clock: None,
            book: Rc::default(),
            stopped: None,
            caption_fit: RefCell::new(None),
            keys: (String::new(), HashMap::new()),
            cut_seen: HashSet::new(),
            cut_newest: None,
            transport_asked: None,
            stand_in_poster: None,
            stand_in_before: None,
            compare_key: None,
            compare: None,
            reel_side: None,
            wipe_armed: None,
            wipe: None,
            last_frame: None,
            scaled: Rc::new(RefCell::new(None)),
            retired: Rc::new(RefCell::new(Vec::new())),
            _subscriptions: subscriptions,
        }
    }

    fn bridge_event(&mut self, event: &Event, cx: &mut Context<Self>) {
        match event {
            Event::State { snapshot } => {
                self.book = Rc::new(editor_state::book::ProposalBook::read(snapshot));
                self.follow_cut(cx);
            }
            Event::Preview(_) => {
                if !render_stop_holds(self.stopped.as_deref(), event) {
                    self.stopped = None;
                }
                let cut = self
                    .session
                    .read(cx)
                    .first_cut()
                    .map(|(proposal, _)| proposal.proposal_id.clone());
                if releases_cover(event, cut.as_deref()) && self.cut_newest.is_some() {
                    self.cut_newest = None;
                    cx.notify();
                }
            }
            Event::EffectPreview(preview) => self.hear_compare(preview, cx),
            _ => {}
        }
    }

    fn session_change(
        &mut self,
        session: &Entity<Session>,
        change: &Change,
        cx: &mut Context<Self>,
    ) {
        let state = &session.read(cx).state;
        match change {
            Change::Connection
                if state.connection != editor_state::store::Connection::Connected =>
            {
                self.seeking = false;
                if let Some(old) = self.scaled.borrow_mut().take() {
                    self.retired.borrow_mut().push(old.image);
                }
                cx.notify();
            }
            _ => {}
        }
    }

    /// Click on the picture closes an open zoom menu first, else toggles
    /// play/pause without stealing focus or raising an error toast when
    /// playback is unavailable. A press on the transport over the picture's
    /// foot is the transport's.
    fn press(&mut self, event: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let on_controls = self.controls.target() > 0.5
            && [self.transport_at.get(), self.close_at.get()]
                .into_iter()
                .flatten()
                .any(|control| control.contains(&event.position));
        if on_controls {
            return;
        }
        if self.zoom_menu.take().is_some() {
            window.prevent_default();
            cx.notify();
            return;
        }
        let Some(picture) = self.picture.get() else {
            return;
        };
        if !picture.contains(&event.position) {
            return;
        }
        window.prevent_default();
        self.session.update(cx, |session, cx| {
            session.toggle_playback();
            cx.notify();
        });
    }

    /// The window says which form the stage has: `open` of the way from
    /// its bar to the picture, of which `shows` is drawn once it is open.
    pub fn set_form(&mut self, open: f32, shows: f32, cx: &mut Context<Self>) {
        let (open, shows) = (open.clamp(0.0, 1.0), shows.clamp(0.0, 1.0));
        if (self.open - open).abs() > 0.001 || (self.shows - shows).abs() > 0.001 {
            self.open = open;
            self.shows = shows;
            cx.notify();
        }
    }

    /// The pointer moved over the picture: the transport stays, or comes
    /// back where it had gone.
    fn pointer_moves(&mut self, event: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
        self.pointer_moved = Instant::now();
        let on_transport = self
            .transport_at
            .get()
            .is_some_and(|transport| transport.contains(&event.position));
        let came_or_left = on_transport != self.pointer_on_transport;
        self.pointer_on_transport = on_transport;
        if came_or_left || self.controls.target() < 0.5 {
            cx.notify();
        }
    }

    fn follow(&mut self, cx: &mut Context<Self>) -> Option<Said> {
        self.follow_reel(cx);
        self.end_wipe(cx);
        let chip = self.follow_activity(cx);
        self.follow_posters(cx);
        self.follow_transport(cx);
        self.follow_keymap(cx);
        chip
    }

    fn over_picture(
        &self,
        placed: Option<Placement>,
        over: Over,
        window: &mut Window,
        cx: &Context<Self>,
    ) -> Div {
        let mut overlays = div().absolute().inset_0();
        let Some(placed) = placed else {
            return overlays;
        };
        let lift = over.lift;
        let picture = placed.picture;
        let card_says =
            over.preview_card.is_some() && self.session.read(cx).state.makings.is_empty();
        overlays =
            overlays.children(self.work_chip(&placed, over.chip, over.edge, card_says, window, cx));
        if over.comparing && over.framed {
            overlays = overlays.children(self.compare_tags(picture));
        }
        overlays = overlays
            .children(self.reel_strip_over(picture, cx))
            .children(stand_in::poster_layers(&over.posters, picture))
            .children(
                over.stand_in
                    .map(|words| stand_in::words_over(words, picture)),
            )
            .child(self.on_frame(picture, over.aspect, over.frame_size, lift, window, cx));
        if let Some((title, detail, progress)) = over.preview_card {
            overlays = overlays.child(preview::PreviewCard {
                card: picture,
                title,
                detail,
                progress,
                on_stop: Box::new(
                    cx.listener(|this, _: &gpui::ClickEvent, _, cx| this.stop_render(cx)),
                ),
            });
        } else if let Some(badge) = over.mode_badge {
            let inset_x = f32::from(picture.size.width) * picture::TITLE_SAFE;
            let inset_y = f32::from(picture.size.height) * picture::TITLE_SAFE;
            overlays = overlays.child(
                div()
                    .absolute()
                    .top(picture.origin.y + px(inset_y.max(theme::layout::CHIP_IN)))
                    .left(
                        picture.origin.x + picture.size.width
                            - px(inset_x.max(theme::layout::CHIP_IN)),
                    )
                    .child(
                        div()
                            .relative()
                            .left(px(-140.0))
                            .w(px(140.0))
                            .flex()
                            .justify_end()
                            .child(
                                div()
                                    .px(px(theme::space::S8))
                                    .py(px(3.0))
                                    .rounded(px(theme::radius::CONTROL))
                                    .bg(theme::over_picture::tag())
                                    .border_1()
                                    .border_color(theme::line2())
                                    .child(ui::label(
                                        badge,
                                        theme::text::CONTROL,
                                        theme::over_picture::tag_ink(),
                                    )),
                            ),
                    ),
            );
        }
        overlays
    }
}

/// What the stage lays over the picture this frame, worked out as it draws.
struct Over {
    chip: Option<Said>,
    edge: f32,
    comparing: bool,
    framed: bool,
    posters: Vec<(Arc<RenderImage>, f32)>,
    stand_in: Option<gpui::SharedString>,
    aspect: f32,
    frame_size: (u32, u32),
    preview_card: Option<(String, String, f64)>,
    mode_badge: Option<String>,
    /// How much of the picture's foot the transport has now.
    lift: f32,
}

impl Render for StageView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let chip = self.follow(cx);
        let session = self.session.read(cx);
        let aspect = shown_aspect(session);
        let frame_size = picture::frame_size(session);
        let frame = session.picture.as_ref().map(|picture| FramePicture {
            id: picture.id,
            image: picture.image.clone(),
            pixels: picture.pixels.clone(),
            width: picture.width,
            height: picture.height,
            shown_size: picture.shown_size,
        });
        let framed = frame.is_some();
        let safe_zones = session.prefs.safe_zones;
        let pass = session.viewer_pass();
        let pass_title = (pass != kerf_bridge::Pass::Picture).then_some(pass.title());
        let interactions_on = session.prefs.interactions_overlay;
        let interactions = if interactions_on {
            let fps = session.timeline().rate().max(1.0);
            let at = session.state.position;
            picture::active_interactions(&session.interactions, at, (2.0 / fps).max(0.12))
        } else {
            Vec::new()
        };
        let mode_badge = match (pass_title, interactions_on, interactions.len()) {
            (Some(title), true, n) if n > 0 => Some(format!("{title} · {n} pins")),
            (Some(title), true, _) => Some(format!("{title} · Interactions")),
            (Some(title), false, _) => Some(title.to_owned()),
            (None, true, n) if n > 0 => Some(format!("{n} interactions")),
            (None, true, _) => Some("Interactions".to_owned()),
            (None, false, _) => None,
        };
        let compare = self.compare_now(window);
        let comparing = compare.is_some();
        let wipe = self.wipe_now(window);
        let edge = self.edge.sample(window);
        if edge > 0.0 && !motion::reduced() {
            window.request_animation_frame();
        }
        let posters = self.posters(window, cx);
        let covering = posters.iter().any(|(_, level)| *level >= 1.0);
        let stand_in = self.standing_in(framed, !posters.is_empty(), cx);
        let mut context = KeyContext::default();
        context.add(CONTEXT);

        // The transport shows over the picture's foot while the picture
        // rests, the pointer moves over it or is on the transport, the
        // playhead is held or the zoom's menu is open; playing with the
        // pointer away or at rest, the picture is alone.
        let playing = self.session.read(cx).state.playing;
        let rested = self.pointer_moved + scene::TRANSPORT_REST;
        let stirred = self.pointer_over && (self.pointer_on_transport || Instant::now() < rested);
        if playing && stirred && !self.pointer_on_transport {
            self.rests.at(rested, cx);
        }
        let shows = !playing || stirred || self.seeking || self.zoom_menu.is_some();
        let to = if shows { 1.0 } else { 0.0 };
        if (self.controls.target() - to).abs() > f32::EPSILON {
            self.controls.go(to, scene::FADE);
        }
        let controls = self.controls.sample(window);

        let scale = window.scale_factor();
        let placed = self.area.get().map(|area| {
            place(
                Bounds::new(point(px(0.0), px(0.0)), area.size),
                aspect,
                scale,
            )
        });
        let stage = self.picture_canvas(
            Painting {
                aspect,
                frame_size,
                zoom: self.zoom,
                frame,
                covering,
                wipe,
                compare,
                safe_zones,
                interactions,
                // The bar's small picture has no light round it.
                edge: if self.open < 0.5 { 0.0 } else { edge },
                hue_color: self.last_hue.color(),
                since: self.edge_since,
            },
            cx,
        );
        // Closed, the stage is its bar; the two change places half way.
        if self.open < 0.5 {
            return div()
                .id("stage")
                .size_full()
                .relative()
                .rounded(px(theme::radius::PANEL))
                .bg(theme::card())
                .border_1()
                .border_color(theme::line2())
                .opacity(1.0 - self.open * 2.0)
                .child(self.result_bar(stage.into_any_element(), aspect, cx));
        }
        let overlays = self.over_picture(
            placed,
            Over {
                chip,
                edge,
                comparing,
                framed,
                posters,
                stand_in,
                aspect,
                frame_size,
                preview_card: self.preview_card(cx),
                mode_badge,
                lift: layout::TRANSPORT * controls,
            },
            window,
            cx,
        );
        let width = self
            .area
            .get()
            .map_or(layout::TRANSPORT_ROOMY, |area| f32::from(area.size.width));

        div()
            .id("stage")
            .size_full()
            .relative()
            .bg(theme::surround())
            .opacity((self.open * 2.0 - 1.0) * self.shows)
            .on_hover(cx.listener(|this, over: &bool, _, cx| {
                this.pointer_over = *over;
                this.pointer_moved = Instant::now();
                this.pointer_on_transport &= *over;
                cx.notify();
            }))
            .on_mouse_move(cx.listener(Self::pointer_moves))
            .child(
                div()
                    .id("stage-picture")
                    .track_focus(&self.focus_handle)
                    .key_context(context)
                    .size_full()
                    .relative()
                    .on_mouse_down(MouseButton::Left, cx.listener(Self::press))
                    .child(stage)
                    .child(overlays),
            )
            // Nothing stands round the picture: what moves the playhead is
            // over its foot, and goes while it plays untouched.
            .when(controls > 0.001, |stage| {
                stage
                    .child(self.transport(width, controls, cx))
                    .child(self.close_button(controls))
            })
    }
}
