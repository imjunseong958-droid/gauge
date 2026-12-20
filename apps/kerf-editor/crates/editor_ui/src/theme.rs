//! The editor's design tokens: every colour, type style, radius, spacing,
//! control height, motion and layout size the editor uses, and nothing else.
//! The editor is dark only, so each token has one value.
//!
//! Colours are `0xRRGGBB` / `0xRRGGBBAA` literals turned into [`gpui::Rgba`].

use gpui::{rgb, rgba, FontWeight, Rgba};

// ---------------------------------------------------------------- colour

/// Around a frame; the window's room.
pub fn surround() -> Rgba {
    rgb(0x0e0e0e)
}
/// Bin grid, timeline lanes, scope plots.
pub fn well() -> Rgba {
    rgb(0x121212)
}
/// Toolbar, strips, inspector, bands.
pub fn chrome() -> Rgba {
    rgb(0x171717)
}
/// Menus, tooltips, clips.
pub fn card() -> Rgba {
    rgb(0x1c1c1c)
}
/// Hover fill, segmented track, proposal card, composer.
pub fn raised() -> Rgba {
    rgb(0x262626)
}
/// Selected/on fill, avatars.
pub fn on() -> Rgba {
    rgb(0x303030)
}
/// Hover over a raised surface.
pub fn hover2() -> Rgba {
    rgb(0x363636)
}
/// What opens from a press is a step up from what it opens over.
pub fn popup() -> Rgba {
    raised()
}
pub fn popup_hover() -> Rgba {
    hover2()
}

// The inks are paper, not white: warmed a little, as type on an old page is.
/// Primary text.
pub fn ink() -> Rgba {
    rgb(0xece6da)
}
/// Secondary text, icon default.
pub fn ink2() -> Rgba {
    rgb(0xada79b)
}
/// Tertiary text, meta.
pub fn ink3() -> Rgba {
    rgb(0x878278)
}
/// Disabled.
pub fn dis() -> Rgba {
    rgb(0x5c5c5c)
}
/// Slider/progress track, minor ruler ticks.
pub fn track() -> Rgba {
    rgb(0x3a3a3a)
}

/// Hairlines.
pub fn line() -> Rgba {
    rgba(0xffffff14)
}
/// Control outlines.
pub fn line2() -> Rgba {
    rgba(0xffffff24)
}
/// Hover outline.
pub fn lineh() -> Rgba {
    rgba(0xffffff38)
}

// The colours that say something are faded: printed rather than lit.
/// Primary button, focus ring, selected range.
pub fn accent() -> Rgba {
    rgb(0x4a6ab0)
}
pub fn accent_hover() -> Rgba {
    rgb(0x405e9e)
}
/// Timecode links, accepted text, Kerf at work.
pub fn accent_ink() -> Rgba {
    rgb(0xa0b4d8)
}
pub fn accent_wash() -> Rgba {
    rgba(0x4a6ab024)
}
/// Text on an accent fill.
pub fn accent_text() -> Rgba {
    rgb(0xffffff)
}
/// Sage: pass, additions, connected, a clip a proposal changes.
pub fn pos() -> Rgba {
    rgb(0x86a87c)
}
/// Faded brick: fail, blocking, removals.
pub fn neg() -> Rgba {
    rgb(0xd8806e)
}
/// The playhead: a dusty violet, found at once.
pub fn playhead() -> Rgba {
    rgb(0xa084d4)
}
/// Ochre: what wants a look.
pub fn warn() -> Rgba {
    rgb(0xc8a264)
}

/// The colours a marker on the ruler can be: the nine names a document
/// gives its markers, each its own colour, every one reading at 3:1 or
/// more on the ruler and the lanes ([`contrast`]). A marker with no colour,
/// or one of no name here, is green.
pub mod marker {
    use gpui::{rgb, Rgba};

    /// The names, in the order a menu would offer them.
    pub const NAMES: [&str; 9] = [
        "red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "white",
    ];

    pub fn red() -> Rgba {
        super::neg()
    }
    pub fn orange() -> Rgba {
        rgb(0xe0904a)
    }
    pub fn yellow() -> Rgba {
        super::warn()
    }
    pub fn green() -> Rgba {
        super::pos()
    }
    pub fn cyan() -> Rgba {
        rgb(0x5cb8c4)
    }
    pub fn blue() -> Rgba {
        super::accent_ink()
    }
    pub fn purple() -> Rgba {
        rgb(0xb48ce6)
    }
    pub fn pink() -> Rgba {
        rgb(0xe07ab0)
    }
    pub fn white() -> Rgba {
        super::ink()
    }

    /// The colour of a marker named `name` (any case, spaces round it
    /// ignored); none, or a name not of the nine, is green.
    pub fn named(name: Option<&str>) -> Rgba {
        match name.map(|name| name.trim().to_ascii_lowercase()).as_deref() {
            Some("red") => red(),
            Some("orange") => orange(),
            Some("yellow") => yellow(),
            Some("cyan") => cyan(),
            Some("blue") => blue(),
            Some("purple") => purple(),
            Some("pink") => pink(),
            Some("white") => white(),
            _ => green(),
        }
    }
}

/// The WCAG contrast ratio of two opaque colours, 1..21.
pub fn contrast(a: Rgba, b: Rgba) -> f32 {
    fn channel(value: f32) -> f32 {
        if value <= 0.03928 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        }
    }
    let luminance = |c: Rgba| 0.2126 * channel(c.r) + 0.7152 * channel(c.g) + 0.0722 * channel(c.b);
    let (light, dark) = {
        let (x, y) = (luminance(a), luminance(b));
        if x > y {
            (x, y)
        } else {
            (y, x)
        }
    };
    (light + 0.05) / (dark + 0.05)
}

/// What the editor is doing, in two hues only.
pub mod activity {
    use gpui::{rgb, rgba, Rgba};
    /// Kerf looking or cutting.
    pub fn kerf() -> Rgba {
        super::accent_ink()
    }
    /// The computer rendering or making: the one bright colour.
    pub fn gpu() -> Rgba {
        rgb(0xe0a448)
    }
    /// A chip's ground over the picture.
    pub fn chip() -> Rgba {
        rgba(0x0000008c)
    }
}

/// The black a scrim dims the window with under a dialog or a sheet; the
/// scene's `SCRIM` is how much.
pub fn scrim() -> Rgba {
    rgb(0x000000)
}

/// A cut's picture in the conversation, and what is drawn over it.
pub mod cut {
    use gpui::{rgb, rgba, Rgba};
    /// A cut with no poster yet: its ground, and the accent's glow across
    /// it from the top left (`glow_from`) to nothing (`glow_to`).
    pub fn ground() -> Rgba {
        rgb(0x141720)
    }
    pub fn glow_from() -> Rgba {
        rgba(0x8fb0ff46)
    }
    pub fn glow_to() -> Rgba {
        rgba(0xb4aaff00)
    }
    /// The pointer's place, a line at the picture's foot.
    pub fn scrub() -> Rgba {
        rgba(0xffffffe6)
    }
    /// Over a cut that is on the stage now.
    pub fn on_stage() -> Rgba {
        rgba(0x121212c7)
    }
    /// Under the cut's length, at its foot.
    pub fn length_plate() -> Rgba {
        rgba(0x000000a8)
    }
    /// Under the play mark.
    pub fn play_mark() -> Rgba {
        rgba(0x00000080)
    }
    /// Under what Kerf is doing, at the top left.
    pub fn work_chip() -> Rgba {
        rgba(0x0a0c129e)
    }
    /// The line of light running along the foot while Kerf works, from its
    /// tail (`foot_line_from`) to its head (`foot_line_to`).
    pub fn foot_line_from() -> Rgba {
        rgba(0x8fb0ff00)
    }
    pub fn foot_line_to() -> Rgba {
        rgba(0x8fb0ffcc)
    }
}

/// The shadow under what floats in the room (a proposal's card, the
/// composer, All work's Search), `depth` points deep, under the light its top
/// edge catches: depth here is a step of brightness and a soft shadow,
/// never a blur of what is behind.
pub fn lift(depth: f32) -> Vec<gpui::BoxShadow> {
    use gpui::{px, BoxShadow, Hsla};
    vec![
        BoxShadow::new(px(0.0), px(depth / 2.0), Hsla::from(rgba(0x00000059)))
            .blur_radius(px(depth * 1.5)),
        BoxShadow::new(px(0.0), px(1.0), Hsla::from(rgba(0xffffff12))).inset(),
    ]
}

/// A colour with its alpha replaced by `alpha` (0..1).
pub fn with_alpha(color: Rgba, alpha: f32) -> Rgba {
    Rgba {
        a: alpha.clamp(0.0, 1.0),
        ..color
    }
}

/// The colour `t` of the way from `a` to `b`.
pub fn mix(a: Rgba, b: Rgba, t: f32) -> Rgba {
    let t = t.clamp(0.0, 1.0);
    Rgba {
        r: a.r + (b.r - a.r) * t,
        g: a.g + (b.g - a.g) * t,
        b: a.b + (b.b - a.b) * t,
        a: a.a + (b.a - a.a) * t,
    }
}

// ------------------------------------------------------------------ type

/// A size/line pair, weight and face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TypeStyle {
    pub px: f32,
    pub line: f32,
    pub weight: FontWeight,
    pub mono: bool,
}

const fn style(px: f32, line: f32, medium: bool, mono: bool) -> TypeStyle {
    TypeStyle {
        px,
        line,
        weight: if medium {
            FontWeight::MEDIUM
        } else {
            FontWeight::NORMAL
        },
        mono,
    }
}

pub mod text {
    use super::{style, TypeStyle};
    pub const BODY: TypeStyle = style(13.0, 20.0, false, false);
    pub const BODY_NAME: TypeStyle = style(13.0, 20.0, true, false);
    pub const SIDE: TypeStyle = style(13.0, 20.0, false, false);
    pub const SIDE_NAME: TypeStyle = style(13.0, 20.0, true, false);
    pub const SIDE_NOTE: TypeStyle = style(12.0, 18.0, false, false);
    pub const DISPLAY: TypeStyle = style(26.0, 34.0, true, false);
    pub const READING: TypeStyle = style(14.0, 22.0, false, false);
    pub const TITLE: TypeStyle = style(13.0, 20.0, true, false);
    /// All work's name over its list, and a conversation's name in it.
    pub const SHEET_TITLE: TypeStyle = style(22.0, 30.0, true, false);
    pub const SHEET_NAME: TypeStyle = style(14.0, 20.0, false, false);
    pub const CONTROL: TypeStyle = style(12.0, 16.0, false, false);
    pub const CONTROL_STRONG: TypeStyle = style(12.0, 16.0, true, false);
    pub const META: TypeStyle = style(11.0, 16.0, false, false);
    pub const META_STRONG: TypeStyle = style(11.0, 16.0, true, false);
    pub const TIMECODE: TypeStyle = style(12.0, 16.0, false, true);
    pub const TIMECODE_STRONG: TypeStyle = style(12.0, 16.0, true, true);
    pub const MONO_SMALL: TypeStyle = style(11.0, 16.0, false, true);
    pub const CAPTION: TypeStyle = style(13.0, 18.0, false, false);
    pub const MENU_ITEM: TypeStyle = style(13.0, 20.0, false, false);
    pub const MENU_QUIET: TypeStyle = style(12.0, 18.0, false, false);
    /// The line over a new conversation's composer, at its largest: set
    /// smaller where the column is too narrow for it on one line, never
    /// under `LINE_LEAST` points.
    pub const LINE: TypeStyle = style(40.0, 52.0, false, false);
    pub const LINE_LEAST: f32 = 13.0;
}

// The faces and their families: the settings keep a face, so they are defined
// with the settings in editor_state, which names no gpui.
pub use editor_state::tokens::{
    system_family, Face, ReadingFace, INTER_FAMILY, JETBRAINS_FAMILY, MONO_FAMILY,
    PLEX_HANGUL_FAMILY, PRETENDARD_FAMILY, SERIF_FAMILY, SERIF_HANGUL_FAMILY, UI_FAMILY,
};

// ---------------------------------------------------------- radii and spacing

pub mod radius {
    pub const SMALL: f32 = 6.0;
    pub const CONTROL: f32 = 8.0;
    pub const CARD: f32 = 12.0;
    pub const PANEL: f32 = 16.0;
    /// A proposal's card.
    pub const SHEET: f32 = 14.0;
    /// The composer's box: a line of words with round ends.
    pub const COMPOSER: f32 = 22.0;
}

pub mod space {
    pub const S2: f32 = 2.0;
    pub const S4: f32 = 4.0;
    pub const S6: f32 = 6.0;
    pub const S8: f32 = 8.0;
    pub const S12: f32 = 12.0;
    pub const S16: f32 = 16.0;
}

pub mod height {
    pub const H20: f32 = 20.0;
    pub const H24: f32 = 24.0;
    pub const H28: f32 = 28.0;
    pub const H32: f32 = 32.0;
    pub const H40: f32 = 40.0;
}

// ---------------------------------------------------------------- motion

/// What each scene takes. Durations in milliseconds, distances in points.
pub mod motion {
    use std::time::Duration;

    const fn ms(value: u64) -> Duration {
        Duration::from_millis(value)
    }

    /// Hover and colour changes.
    pub const HOVER: Duration = ms(120);
    /// Popovers and fades.
    pub const FADE: Duration = ms(160);
    /// How long the transport stays over a playing picture once the pointer
    /// over it has come to rest.
    pub const TRANSPORT_REST: Duration = ms(2500);
    /// The segmented control's fill, a switch's knob.
    pub const SEGMENT: Duration = ms(200);
    /// The window's regions moving to a new arrangement (the stage growing).
    pub const STAGE: Duration = ms(850);
    /// A pane opened or closed by hand: the panel, the Media band.
    pub const PANEL: Duration = ms(380);
    /// A button going down under a press; it comes back over `HOVER`.
    pub const PRESS: Duration = ms(90);
    /// Falling back or coming forward: dims.
    pub const SETTLE: Duration = ms(420);
    /// A thing fading in where it is.
    pub const APPEAR: Duration = ms(360);
    /// How long Kerf's answer waits after the request over it as both come in.
    pub const ANSWER_AFTER: Duration = ms(60);
    /// A thing moving up into place.
    pub const RISE: Duration = ms(620);
    /// Settings' pages and a shot's graph coming up into the room.
    pub const PAGE: Duration = ms(520);
    /// A tile appearing.
    pub const POP: Duration = ms(460);
    pub const POP_STAGGER: Duration = ms(70);
    /// Between All work's archived conversations as they unfold.
    pub const UNFOLD_STAGGER: Duration = ms(30);
    /// The light once over a working conversation's title, and the rest after it.
    pub const TITLE_SHIMMER: Duration = ms(2200);
    /// The share of a title's pass the light takes to cross it.
    pub const TITLE_CROSS: f32 = 0.7;
    /// The light once over "Working" while Kerf works.
    pub const WORK_SHIMMER: Duration = ms(1600);
    /// The light once round the picture while something works.
    pub const EDGE_TURN: Duration = ms(3200);
    /// The light and its chip coming and going.
    pub const EDGE_FADE: Duration = ms(420);
    /// A making's clock, and all that moves under Reduce Motion.
    pub const CLOCK_FRAME: Duration = ms(1000);
    /// The working chip's dot, once.
    pub const WORK_PULSE: Duration = ms(1200);
    /// Done: how long a finished render or cut says so.
    pub const DONE_HOLD: Duration = ms(2400);
    /// A flight's fade once landed, over what it became.
    pub const FLIGHT_LAND: Duration = ms(240);
    /// How long what stood in for the picture takes to fade once the picture
    /// has grown.
    pub const STAND_IN_RELEASE: Duration = ms(260);
    /// The most the picture's stand-in holds where it landed while its
    /// picture is coming.
    pub const STAND_IN_MOST: Duration = ms(6000);
    /// How soon what was due and could not be done is tried again (an
    /// exact seek the bridge would not take yet), and how often
    /// `--screenshot` looks whether the window has drawn. Events and frames
    /// wake the editor as they come.
    pub const POLL: Duration = ms(16);
    /// How long `--screenshot` waits, once the run's time is up, for the
    /// window to draw a frame before it reads back what is there.
    pub const CAPTURE_FRAME_WAIT: Duration = ms(3000);
    /// While it waits, how often a window that waits for an event to draw
    /// (an X server with no window manager) is woken again: one wake can
    /// go unheard.
    pub const CAPTURE_REWAKE: Duration = ms(500);
    /// And, when it had drawn nothing before (woken for the capture), how
    /// long what comes in is given to be in place: the longest a scene
    /// takes to come in (`STAGE`), with room.
    pub const CAPTURE_SETTLE: Duration = ms(1200);
    // How long a notice holds: the store keeps it, so these are defined with the
    // store in editor_state.
    pub use editor_state::tokens::motion::{
        NOTICE_BRIEF_HOLD, NOTICE_ERROR_HOLD, NOTICE_HOLD, NOTICE_LONG_HOLD, NOTICE_SHORT_HOLD,
    };
    /// How long the pointer rests, dragging the playhead, before the frame
    /// under it is asked for exactly.
    pub const SCRUB_SETTLE: Duration = ms(50);
    /// Points Settings' pages come up.
    pub const PAGE_RISE: f32 = 16.0;
    /// Points a message rises as it fades in.
    pub const APPEAR_RISE: f32 = 10.0;
    /// The light's tail, a share of the way round.
    pub const EDGE_TAIL: f32 = 0.22;
    /// Points the light is wide, inside the picture's edge.
    pub const EDGE_WIDTH: f32 = 2.0;
    /// The rest of the ring, under the light, as a share of it.
    pub const EDGE_REST: f32 = 0.28;
    /// The ring under Reduce Motion, whole and steady, with no light running.
    pub const EDGE_STILL: f32 = 0.85;
    /// The conversation while a modal covers it.
    pub const SCRIM: f32 = 0.55;
    /// Points a menu or a popover rises as it fades in over `FADE`.
    pub const MENU_RISE: f32 = 4.0;
    /// How long the pointer rests on a control before its tip shows.
    pub const TIP_DELAY: Duration = ms(400);
    /// A tip hidden this recently (or one still showing) makes the next one
    /// show at once, with no fade.
    pub const TIP_QUICK: Duration = ms(300);
    /// The system's Reduce motion setting is read again when a motion
    /// starts and the last read is older than this.
    pub const SYSTEM_POLL: Duration = ms(1000);
    /// Guard window so clicking a menu button that just closed its menu
    /// does not immediately reopen it.
    pub const MENU_REOPEN_GUARD: Duration = ms(500);
    /// How often a running project task is polled for progress.
    pub const TASK_POLL: Duration = ms(100);

    /// The light once round a cut's card while Kerf makes it, and its
    /// tail, a share of the way round.
    pub const CARD_TURN: Duration = ms(2200);
    pub const CARD_TAIL: f32 = 0.3;
    /// A cut card's picture becoming the newest clip placed.
    pub const CARD_CROSSFADE: Duration = ms(600);
    /// Done: the ring going out and the picture lightening.
    pub const CARD_RING: Duration = ms(900);
    /// Done: how long a finished cut's card says so.
    pub const CARD_DONE: Duration = ms(2400);
    /// Done: when its length and play mark come and how long they take;
    /// how long Done takes to go, at its end.
    pub const CARD_MARKS_AFTER: Duration = ms(900);
    pub const CARD_MARKS_FADE: Duration = ms(300);
    pub const CARD_DONE_FADE: Duration = ms(1000);
    /// The Cutting chip's dots: one hop, the share of it between one dot
    /// and the next, and how high (points).
    pub const CHIP_HOP: Duration = ms(1100);
    pub const CHIP_HOP_STAGGER: f32 = 0.14;
    pub const CHIP_HOP_RISE: f32 = 3.0;
    /// Kerf's edits to a first cut being quiet before it renders.
    pub const CUT_SETTLE: Duration = ms(500);
    /// The change reel's Before side: the seek landing on the program just
    /// reopened before it plays; how long it waits to hear the program
    /// reopened.
    pub const REEL_SEEK_LANDS: Duration = ms(300);
    pub const REEL_PROGRAM_WAIT: Duration = ms(1500);
    /// How long Copy says Copied.
    pub const COPIED_HOLD: Duration = ms(1500);
    /// The conversation while what a proposal changed is watched.
    pub const CHAT_BEHIND: f32 = 0.28;
    /// How far a footage tile rises as it pops in.
    pub const FOOTAGE_RISE: f32 = 12.0;
    /// The Before|After line's sweep there and back while a change reel
    /// shows After, and where it turns, as shares of the picture's width.
    pub const COMPARE_SWEEP: Duration = ms(6800);
    pub const COMPARE_FROM: f32 = 0.28;
    pub const COMPARE_TO: f32 = 0.78;
    /// Points of glow either side of the line.
    pub const COMPARE_GLOW: f32 = 8.0;
    /// How many times a pass of the light over a working conversation's
    /// title is drawn: it moves in steps, not every frame.
    pub const TITLE_SHIMMER_STEPS: u32 = 66;

    /// What stands on a new conversation's chat box changes its picture
    /// in beats (`editor_chat`'s pack): a beat of the cranes' walk.
    pub const PERCH_BEAT: Duration = ms(230);
    /// Where a crane walks to, and what falls onto the box, is placed anew
    /// this often: under a frame of any screen, so each frame the window
    /// draws has it a little further on.
    pub const PERCH_FRAME: Duration = ms(8);
    /// How often a crane blinks, and how long its eye is shut.
    pub const PERCH_BLINK: Duration = ms(4600);
    pub const PERCH_BLINK_SHUT: Duration = ms(184);
    /// How long after her mate a crane blinks, so the two never blink as one.
    pub const PERCH_BLINK_APART: Duration = ms(1900);
    /// A new conversation's composer coming down to the window's foot as
    /// the conversation begins.
    pub const COMPOSER_SETTLE: Duration = ms(520);

    /// The one easing curve: cubic-bezier(.32, .72, 0, 1).
    pub const EASE: (f32, f32, f32, f32) = (0.32, 0.72, 0.0, 1.0);
}

// ---------------------------------------------------------------- layout

pub mod layout {
    pub const TOOLBAR: f32 = 48.0;
    /// How far the monitor's card stands in from the window's edge.
    pub const INSET: f32 = 8.0;
    /// The size a window opens at when no other window gives it one.
    pub const WINDOW: (f32, f32) = (1500.0, 940.0);
    /// The least a window shrinks to.
    pub const WINDOW_LEAST: (f32, f32) = (720.0, 480.0);
    /// What a screen keeps around a window opened in its middle, across
    /// and down: the window's title bar, the menu bar, the Dock or a
    /// taskbar. A window opens at `WINDOW` only where that and this fit on
    /// the screen; on a smaller one it fills the screen.
    pub const SCREEN_KEPT: (f32, f32) = (48.0, 120.0);
    /// On macOS, where the toolbar is the title bar: the window buttons'
    /// first left edge (their middle 16 in), and where the toolbar's first
    /// control starts after them. The buttons stand on the middle of the
    /// toolbar's height.
    pub const WINDOW_BUTTONS_LEFT: f32 = 18.0;
    pub const WINDOW_BUTTONS_ROOM: f32 = 84.0;
    /// The window buttons' height, to stand them on the toolbar's middle.
    pub const WINDOW_BUTTON: f32 = 14.0;
    /// How far the line under the composer's box stands up from the
    /// window's foot.
    pub const COMPOSER_FOOT: f32 = 18.0;
    /// A file a turn made, in the conversation: its row, and the widest it
    /// is.
    pub const FILE_ROW: f32 = 60.0;
    pub const FILE_ROW_WIDE: f32 = 460.0;
    /// All work, the sheet over the window: its column at its widest, with
    /// how far what is in it keeps from the window's sides; a row's least
    /// height and how far its words are in from its ends; the room over a
    /// day's name; Search's height and width.
    pub const SHEET_COLUMN: f32 = 1040.0;
    pub const SHEET_MARGIN: f32 = 48.0;
    pub const SHEET_ROW: f32 = 60.0;
    pub const SHEET_ROW_PAD: f32 = 12.0;
    pub const SHEET_DAY: f32 = 28.0;
    pub const SHEET_SEARCH: f32 = 40.0;
    pub const SHEET_SEARCH_WIDE: f32 = 320.0;
    pub const CONVERSATION_COLUMN: f32 = 720.0;
    /// A new conversation's composer stands this share of the room left
    /// over up from the window's foot, its line over it.
    pub const START_UNDER: f32 = 0.47;
    /// The least kept each side of the line.
    pub const LINE_MARGIN: f32 = 32.0;
    /// The transport over the foot of the picture, and the shade under it
    /// that its controls read on, which goes up into the picture to nothing.
    pub const TRANSPORT: f32 = 52.0;
    pub const TRANSPORT_SHADE: f32 = 104.0;
    /// A picture narrower than this has room for Play, the time and the
    /// sound only.
    pub const TRANSPORT_ROOMY: f32 = 420.0;
    /// The transport's Play; and its bar, which says how far through the
    /// program the playhead is: the room a press on it has, how thick it
    /// is drawn, and the knob the pointer takes along it.
    pub const TRANSPORT_PLAY: f32 = 30.0;
    pub const TRANSPORT_SEEK: f32 = 14.0;
    pub const TRANSPORT_SEEK_BAR: f32 = 3.0;
    pub const TRANSPORT_SEEK_KNOB: f32 = 11.0;
    /// The picture's card over the composer: the air between it and the
    /// conversation's words and the air under it; closed, a bar this tall
    /// with the picture's thumbnail in it; open, the most of the room's
    /// height it takes and the least it is given; and the least of that
    /// height left to the conversation over it, which is what the room is
    /// for.
    pub const DOCK_GAP: f32 = 12.0;
    pub const DOCK_UNDER: f32 = 8.0;
    pub const RESULT_BAR: f32 = 44.0;
    pub const RESULT_THUMB: f32 = 28.0;
    /// The most the bar of what Kerf did last opens to, its steps and
    /// files scrolling in it.
    pub const RESULT_WORK_MOST: f32 = 220.0;
    pub const DOCK_MOST: f32 = 0.40;
    pub const DOCK_LEAST: f32 = 160.0;
    pub const CONVERSATION_LEAST: f32 = 180.0;
    /// The widest why a rendered preview is needed is said before the
    /// stage's Render preview button; the rest in its tip.
    pub const PREVIEW_REASON_MOST: f32 = 320.0;
    /// Points a press on an edge or a handle moves before it is a drag.
    pub const DRAG_START: f32 = 4.0;
    /// The widest a notice is, at the conversation's foot; longer words wrap.
    pub const NOTICE_MOST: f32 = 560.0;
    /// How far notices stand above the composer and what stands over it
    /// (Kerf's next steps, what waits to be asked), and, before the
    /// composer has been laid out, up from the window's foot.
    pub const NOTICE_GAP: f32 = 8.0;
    pub const NOTICE_FOOT: f32 = 120.0;
    /// Width over height from which a picture is wide.
    pub const WIDE: f32 = 1.2;

    /// Points wide the ring round what has the keys, just inside its edge.
    pub const FOCUS_RING: f32 = 2.0;
    /// On what is filled with the accent (a primary button), where a ring
    /// inside would not show, it goes round it outside, this far out, as
    /// the design drew every ring.
    pub const FOCUS_RING_OUT: f32 = 1.0;
    /// What a panel one goes into (Settings) leaves of the window
    /// round it at least, and the share of the height to spare above it.
    pub const MODAL_MARGIN: f32 = 48.0;
    pub const MODAL_ABOVE: f32 = 0.25;
    /// A list that scrolls with no bar: the fade at its top while a row is
    /// cut there, and at its foot while there is more below.
    pub const TOP_FADE: f32 = 12.0;
    pub const BOTTOM_FADE: f32 = 32.0;
    /// A tip: its height, its gap from the control, how far it keeps from
    /// the window's sides, and where a control is low enough to have its
    /// tip above (its bottom past `TIP_FLIP_BELOW`, its top past
    /// `TIP_FLIP_ABOVE`).
    pub const TIP_HEIGHT: f32 = 24.0;
    pub const TIP_GAP: f32 = 6.0;
    pub const TIP_EDGE: f32 = 8.0;
    pub const TIP_FLIP_BELOW: f32 = 540.0;
    pub const TIP_FLIP_ABOVE: f32 = 100.0;
    /// The widest a tip's words are set before they wrap.
    pub const TIP_MOST: f32 = 420.0;
    /// A menu's row, and how wide a menu is at least.
    pub const MENU_ROW: f32 = 30.0;
    pub const MENU_LEAST: f32 = 180.0;
    /// A menu's padding inside its edge, and the height a line between its
    /// groups takes.
    pub const MENU_PAD: f32 = 4.0;
    pub const MENU_SEPARATOR: f32 = 9.0;
    /// A cut's picture on its card: at most this wide, an upright one at
    /// most this tall; the room round it for the light; the play mark.
    pub const CARD_PICTURE_WIDEST: f32 = 440.0;
    pub const CARD_PICTURE_TALLEST: f32 = 320.0;
    pub const CARD_PICTURE_RING: f32 = 3.0;
    pub const CARD_PLAY_MARK: f32 = 40.0;
    /// A footage tile under a request.
    pub const FOOTAGE_TILE: (f32, f32) = (112.0, 63.0);
    /// The room over the composer a flight leaves from when it has no tile
    /// to leave from, and how far above the composer's top it starts.
    pub const OVER_COMPOSER: (f32, f32) = (128.0, 72.0);
    pub const OVER_COMPOSER_RISE: f32 = 84.0;
    /// The widest the chip over the picture is: what a making last said is
    /// cut short past it, and said whole in its tip.
    pub const CHIP_MOST: f32 = 420.0;
    /// Points the chip stands in from the picture's top left.
    pub const CHIP_IN: f32 = 12.0;
    /// The widest the composer's folder chip grows before its name is cut.
    pub const COMPOSER_FOLDER_MOST: f32 = 160.0;
    /// Points the Before/After tags and the reel's strip keep in from the
    /// picture's edges, and the widest the strip is.
    pub const COMPARE_TAG_IN: f32 = 12.0;
    pub const REEL_STRIP_IN: f32 = 12.0;
    pub const REEL_STRIP_MOST: f32 = 460.0;
}

// ---------------------------------------------------------------- faces in use

static FACE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static READING: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static PROSE_STEP: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// The interface's face, as chosen in Settings.
pub fn face() -> Face {
    Face::ALL[FACE.load(std::sync::atomic::Ordering::Relaxed) as usize % Face::ALL.len()]
}

/// What the conversation reads in, as chosen in Settings.
pub fn reading_face() -> ReadingFace {
    ReadingFace::ALL
        [READING.load(std::sync::atomic::Ordering::Relaxed) as usize % ReadingFace::ALL.len()]
}

/// Puts a face saved alone in force: `Serif` is IBM Plex with the serif
/// for reading ([`Face::split`]), any other reads in itself.
pub fn set_face(face: Face, prose_step: i32) {
    let (ui, reading) = face.split();
    set_faces(ui, reading, prose_step);
}

/// Puts the interface's face, the conversation's, and the points added to
/// the conversation's size in force. Views draw in them from their next
/// frame (`Window::refresh`).
pub fn set_faces(ui: Face, reading: ReadingFace, prose_step: i32) {
    let (ui, reading) = match (ui, reading) {
        // Serif named as the interface's is the old single choice.
        (Face::Serif, _) => (Face::Plex, ReadingFace::Serif),
        other => other,
    };
    let index = |all: &[Face], face: Face| all.iter().position(|known| *known == face);
    FACE.store(
        index(&Face::ALL, ui).unwrap_or(0) as u8,
        std::sync::atomic::Ordering::Relaxed,
    );
    READING.store(
        ReadingFace::ALL
            .iter()
            .position(|known| *known == reading)
            .unwrap_or(0) as u8,
        std::sync::atomic::Ordering::Relaxed,
    );
    PROSE_STEP.store(
        prose_step.clamp(-2, 6),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Points added to what is said in the conversation.
pub fn prose_step() -> f32 {
    PROSE_STEP.load(std::sync::atomic::Ordering::Relaxed) as f32
}

/// The font of the line over a new conversation's composer: the serif,
/// whatever face the interface is set in, as a title page is.
pub fn line_font() -> gpui::Font {
    font(SERIF_FAMILY, FontWeight::NORMAL, false)
}

/// The interface's font: the chosen face, with Hangul from its partner.
pub fn ui_font(weight: FontWeight) -> gpui::Font {
    font(face().ui(), weight, false)
}

pub fn prose_font(weight: FontWeight) -> gpui::Font {
    font(reading_face().family(face()), weight, false)
}

pub fn mono_font(weight: FontWeight) -> gpui::Font {
    font(face().mono(), weight, true)
}

/// A font in `family` as the editor sets it: Hangul and what else the
/// family lacks from the bundled faces, and tabular figures (and, in mono,
/// the plain zero) so counts and times do not shift as they tick. Settings'
/// samples of each face are set with it.
pub fn font(family: &'static str, weight: FontWeight, mono: bool) -> gpui::Font {
    let hangul = if family == SERIF_FAMILY {
        SERIF_HANGUL_FAMILY
    } else if family == system_family() || family == INTER_FAMILY {
        PRETENDARD_FAMILY
    } else {
        PLEX_HANGUL_FAMILY
    };
    gpui::Font {
        family: family.into(),
        features: font_features(mono),
        fallbacks: Some(gpui::FontFallbacks::from_fonts(vec![
            hangul.to_owned(),
            PRETENDARD_FAMILY.to_owned(),
            JETBRAINS_FAMILY.to_owned(),
        ])),
        weight,
        style: gpui::FontStyle::Normal,
    }
}

/// The OpenType features every face is set with: `tnum` (tabular
/// figures), and in mono `zero` off (the plain zero).
pub fn font_features(mono: bool) -> gpui::FontFeatures {
    static TEXT: std::sync::OnceLock<gpui::FontFeatures> = std::sync::OnceLock::new();
    static MONO: std::sync::OnceLock<gpui::FontFeatures> = std::sync::OnceLock::new();
    let make = |mono: bool| {
        let mut tags = vec![("tnum".to_owned(), 1)];
        if mono {
            tags.push(("zero".to_owned(), 0));
        }
        gpui::FontFeatures(std::sync::Arc::new(tags))
    };
    if mono {
        MONO.get_or_init(|| make(true)).clone()
    } else {
        TEXT.get_or_init(|| make(false)).clone()
    }
}

/// Sets `element`'s type in `style`.
pub fn type_style<E: gpui::Styled>(element: E, style: TypeStyle) -> E {
    let font = if style.mono {
        mono_font(style.weight)
    } else {
        ui_font(style.weight)
    };
    element
        .font(font)
        .text_size(gpui::px(style.px))
        .line_height(gpui::px(style.line))
}

/// Sets `element`'s type for reading: what is said in the conversation.
pub fn reading<E: gpui::Styled>(element: E) -> E {
    let style = text::READING;
    element
        .font(prose_font(style.weight))
        .text_size(gpui::px(style.px + prose_step()))
        .line_height(gpui::px(style.line + prose_step() * 1.5))
}

/// The bundled faces, to register at start.
pub fn bundled_fonts() -> Vec<std::borrow::Cow<'static, [u8]>> {
    macro_rules! fonts {
        ($($name:literal),* $(,)?) => {
            vec![$(std::borrow::Cow::Borrowed(&include_bytes!(concat!("../../../assets/fonts/", $name))[..])),*]
        };
    }
    fonts![
        "IBMPlexSans-Regular.ttf",
        "IBMPlexSans-Medium.ttf",
        "IBMPlexSansKR-Regular.ttf",
        "IBMPlexSansKR-Medium.ttf",
        "IBMPlexMono-Regular.ttf",
        "IBMPlexMono-Medium.ttf",
        "Inter-Regular.ttf",
        "Inter-Medium.ttf",
        "JetBrainsMono-Regular.ttf",
        "JetBrainsMono-Medium.ttf",
        "Pretendard-Regular.ttf",
        "Pretendard-Medium.ttf",
        "NotoSerif-Regular.ttf",
        "NanumMyeongjo-Regular.ttf",
    ]
}

/// The black of a screen around and under a picture.
pub fn overlay_screen() -> Rgba {
    rgb(0x000000)
}

/// What is drawn over the picture, whatever it shows: white over a dark
/// rule reads on any picture.
pub mod over_picture {
    use gpui::{rgb, rgba, Rgba};
    /// A divider line or guide drawn over the picture.
    pub fn line() -> Rgba {
        rgb(0xffffff)
    }
    /// A pill or badge over the picture (black, 60%).
    pub fn tag() -> Rgba {
        rgba(0x00000099)
    }
    /// The words on a tag.
    pub fn tag_ink() -> Rgba {
        rgb(0xffffff)
    }
    /// Title-safe corner ticks and the centre cross (white, 45%).
    pub fn tick() -> Rgba {
        rgba(0xffffff73)
    }
    /// The neutral studio frame surrounding the picture.
    pub fn bezel() -> Rgba {
        rgb(0x09090b)
    }
    /// The shade the transport's controls read on, at the picture's foot
    /// (black, 72%); words that say less there (white, 70%); and the
    /// transport's bar where the playhead has not been (white, 30%).
    pub fn shade() -> Rgba {
        rgba(0x000000b8)
    }
    pub fn quiet_ink() -> Rgba {
        rgba(0xffffffb3)
    }
    pub fn rail() -> Rgba {
        rgba(0xffffff4d)
    }
    /// What a control over the picture is filled with under the pointer
    /// (white, 16%).
    pub fn hover() -> Rgba {
        rgba(0xffffff29)
    }
    /// The ground under the caption at the playhead, and its words.
    pub fn caption_ground() -> Rgba {
        rgba(0x000000b8)
    }
    pub fn caption_ink() -> Rgba {
        rgb(0xffffff)
    }
}
