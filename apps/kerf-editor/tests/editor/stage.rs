//! The picture: the studio preview monitor, its transport and bar, and stand-ins.

use crate::support::event;
use gpui::{point, px, size, Bounds};
use kerf_bridge::event::PreviewSide;
use kerf_editor::artwork::ffmpeg_bin;
use kerf_editor::changes::ClipChange;
use kerf_editor::chip;
use kerf_editor::model::{Snapshot, SnapshotShow, Timeline};
use kerf_editor::session::{fitted_size, resample_bgra};
use kerf_editor::stage::{
    base64_decode, hud, kerf_cutting, meter_bar_fill, next_volume_step, placed_clips,
    poster_source, preview_chip_words, preview_offer, previewed_version, releases_cover,
    seek_share, snap_bounds, transport_reasons, transport_reasons_typed, transport_tip,
    volume_button_label, wide, zoom_words, zoomed, PreviewOffer, TRANSPORT, WIDE_FROM, ZOOMS,
};
use kerf_editor::store::{EditorState, Making, Preview};
use kerf_editor::workspace::render_stop_holds;
use proptest::prelude::*;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::time::{Duration, Instant};

#[test]
fn the_render_preview_button_says_why_a_render_is_needed() {
    let preview = |status: &str, message: Option<&str>| Preview {
        status: status.to_owned(),
        message: message.map(str::to_owned),
        ..Preview::default()
    };
    assert_eq!(
        preview("required", Some("Effects need a render"))
            .reason()
            .as_deref(),
        Some("Effects need a render")
    );
    assert_eq!(
        preview("required", Some("  ")).reason().as_deref(),
        Some("Rendered preview required")
    );
    assert_eq!(
        preview("unavailable", None).reason().as_deref(),
        Some("Rendered preview required")
    );
    for status in ["ready", "live", "running", "stopped", ""] {
        assert_eq!(preview(status, Some("x")).reason(), None, "{status}");
    }
    // As the store keeps it from the bridge's event.
    let mut state = EditorState::default();
    state.apply(&event(
        json!({"type": "preview", "status": "required", "message": "Effects need a render"}),
    ));
    assert_eq!(
        state.preview.reason().as_deref(),
        Some("Effects need a render")
    );
}

proptest! {
    /// A render stopped here keeps its card done with while that render
    /// runs on, and no longer: any other status ends it, another
    /// proposal's render takes over, and other events leave it be.
    #[test]
    fn a_stopped_render_stays_stopped_until_its_run_ends(
        stopped in "[a-c]{0,2}",
        proposal in "[a-c]{0,2}",
        status in prop::sample::select(vec!["running", "done", "stopped", "failed", "required", ""]),
        kind in prop::sample::select(vec!["preview", "state", "agent", "progress"]),
    ) {
        let event = event(json!({"type": kind, "status": status, "proposalId": proposal}));
        let holds = render_stop_holds(Some(&stopped), &event);
        if kind != "preview" {
            prop_assert!(holds);
        } else {
            prop_assert_eq!(holds, status == "running" && proposal == stopped);
        }
        // Nothing stopped, nothing held.
        prop_assert!(!render_stop_holds(None, &event));
    }
}

// ------------------------------------------------------------ the bar

proptest! {
    /// A pointer along the transport's bar is that far through the
    /// program: none of it before the bar, all of it past its end, and
    /// further along is never earlier.
    #[test]
    fn the_bar_takes_the_playhead_where_the_pointer_is(
        left in 0.0f32..900.0, width in 40.0f32..1200.0, x in -200.0f32..2400.0, on in 0.0f32..40.0,
    ) {
        let share = seek_share(x, left, width);
        prop_assert!((0.0..=1.0).contains(&share));
        prop_assert_eq!(seek_share(left - on, left, width), 0.0);
        prop_assert_eq!(seek_share(left + width + on, left, width), 1.0);
        prop_assert!(seek_share(x + on, left, width) >= share);
        let middle = seek_share(left + width / 2.0, left, width);
        prop_assert!((middle - 0.5).abs() < 1e-4);
    }
}

#[test]
fn a_bar_not_laid_out_takes_the_playhead_nowhere() {
    assert_eq!(seek_share(120.0, 40.0, 0.0), 0.0);
    assert_eq!(seek_share(120.0, 40.0, f32::NAN), 0.0);
}

// ------------------------------------------------------------ making chips

proptest! {
    /// The making's line reads the same whatever its case or the words after
    /// its first.
    #[test]
    fn a_making_line_reads_by_its_first_word(ahead in 0u32..20, seconds in 0u64..100_000) {
        prop_assert_eq!(
            chip::phase(&format!("WAITING for a slot, {ahead} ahead, {seconds}s")),
            chip::Phase::Waiting { ahead: Some(ahead) }
        );
        prop_assert_eq!(chip::phase(&format!("running {seconds}s")), chip::Phase::Running);
        let clock = chip::elapsed(seconds);
        let parts: Vec<u64> = clock.split(':').map(|part| part.parse().unwrap()).collect();
        let back = parts.iter().fold(0, |sum, part| sum * 60 + part);
        prop_assert_eq!(back, seconds);
    }

    /// The making's line is whatever its program printed, in any script:
    /// the chip reads it without cutting a character, and the words after
    /// its first do not change how it stands.
    #[test]
    fn a_making_line_in_any_words_is_read_whole(line in any::<String>(), seconds in 0u64..100_000) {
        let phase = chip::phase(&line);
        let shown = chip::makings(&[("a".to_owned(), line.clone(), seconds)]);
        let shown = shown.unwrap_or_default();
        prop_assert!(shown.starts_with("Making a · "), "{shown}");
        if !phase.queued() {
            prop_assert_eq!(shown, format!("Making a · {}", chip::elapsed(seconds)));
        }
        prop_assert_eq!(chip::phase(&format!("running {line}")), chip::Phase::Running);
        prop_assert_eq!(chip::phase(&format!("Asked {line}")), chip::Phase::Asked);
    }
}

#[test]
fn a_making_line_in_another_script_says_its_clock() {
    // Each would cut a character at the end of "asked" or "waiting".
    for line in [
        "Génération de la vidéo 40%",
        "Генерация видео",
        "動画を生成中 40%",
        "aské",
        "é",
        "madeé",
    ] {
        assert_eq!(chip::phase(line), chip::Phase::Other, "{line}");
        assert_eq!(
            chip::makings(&[("a".to_owned(), line.to_owned(), 4)]).as_deref(),
            Some("Making a · 0:04"),
            "{line}"
        );
    }
    assert_eq!(chip::phase("asked…"), chip::Phase::Asked);
    assert_eq!(chip::phase("rendering 40% — vidéo"), chip::Phase::Rendering);
}

#[test]
fn the_chip_names_the_making_and_says_how_it_stands() {
    let making = |name: &str, line: &str, seconds: u64| (name.to_owned(), line.to_owned(), seconds);
    assert_eq!(chip::makings(&[]), None);
    assert_eq!(
        chip::makings(&[making("Harbour", "running 12s", 65)]).as_deref(),
        Some("Making Harbour · 1:05")
    );
    // The one making, ahead of one waiting its turn; the other counted.
    assert_eq!(
        chip::makings(&[
            making("Boat", "waiting, 2 ahead", 3),
            making("Harbour", "rendering 40%", 3700),
        ])
        .as_deref(),
        Some("Making Harbour · 1:01:40 +1")
    );
    // All waiting: the first, queued, with how many are ahead.
    assert_eq!(
        chip::makings(&[
            making("Boat", "waiting, 2 ahead", 3),
            making("Dock", "asked", 1)
        ])
        .as_deref(),
        Some("Making Boat · queued, 2 ahead +1")
    );
    assert_eq!(
        chip::makings(&[making("Dock", "asked", 1)]).as_deref(),
        Some("Making Dock · queued")
    );
    assert_eq!(chip::phase("asked to make it"), chip::Phase::Asked);
    assert_eq!(chip::phase("made 31s"), chip::Phase::Made);
    assert_eq!(chip::phase("askedx"), chip::Phase::Other);
    assert_eq!(chip::stem("harbour.take2.mp4"), "harbour.take2");
    assert_eq!(chip::stem(".hidden"), ".hidden");
}

#[test]
fn the_preview_card_says_what_renders() {
    assert_eq!(hud::title(2), "Rendering preview · v2");
    assert_eq!(hud::title(0), "Rendering preview");
    let moved = ClipChange {
        clip: "c1".into(),
        name: "Logo reveal".into(),
        moved: true,
        old_start: 20.0,
        new_start: 26.5,
        ..ClipChange::default()
    };
    let removed = ClipChange {
        clip: "c2".into(),
        removed: true,
        ..ClipChange::default()
    };
    assert_eq!(
        hud::detail(&[moved.clone(), removed.clone()], "", "", 24.0),
        "Logo reveal → 00:00:26:12 · 2 changes"
    );
    assert_eq!(
        hud::detail(&[removed], "", "", 24.0),
        "c2 removed · 1 change"
    );
    assert_eq!(
        hud::detail(&[], "\n  Tighten the open\nmore", "Rendering", 24.0),
        "Tighten the open"
    );
    assert_eq!(
        hud::detail(&[], "", "  Rendering   frames ", 24.0),
        "Rendering frames"
    );
    assert_eq!(hud::percent(0.416), "42%");
    assert_eq!(hud::percent(1.7), "100%");
}

// ------------------------------------------------------------ zoom & scaling

#[test]
fn the_zoom_draws_the_frame_at_its_own_pixels_centred() {
    assert_eq!(ZOOMS.map(zoom_words), ["Fit", "50%", "100%", "200%"]);
    let card = Bounds::new(point(px(100.0), px(50.0)), size(px(800.0), px(450.0)));
    // Fit, or no frame size: the picture itself.
    assert_eq!(zoomed(card, (1920, 1080), 0.0, 2.0), card);
    assert_eq!(zoomed(card, (0, 0), 1.0, 2.0), card);
    // 100% on a display of two device pixels a point: 960 × 540 points.
    let shown = zoomed(card, (1920, 1080), 1.0, 2.0);
    assert_eq!(shown.size, size(px(960.0), px(540.0)));
    assert_eq!(shown.center(), card.center());
    // 50% on one device pixel a point.
    let shown = zoomed(card, (1920, 1080), 0.5, 1.0);
    assert_eq!(shown.size, size(px(960.0), px(540.0)));
    assert_eq!(shown.center(), card.center());
}

#[test]
fn area_downsampling_keeps_thin_strokes_even_and_preserves_uniform_colors() {
    // Thin 1-pixel horizontal white strokes every 3 rows (like fine text
    // strokes in a 1080p video) downscaled 3:1: linear-light area averaging
    // keeps every row evenly lit instead of dropping/doubling strokes.
    let (sw, sh) = (90u32, 99u32);
    let mut rgba = vec![0u8; (sw * sh * 4) as usize];
    for y in 0..sh {
        let level = if y % 3 == 0 { 255u8 } else { 0u8 };
        for x in 0..sw {
            let at = ((y * sw + x) * 4) as usize;
            rgba[at] = level;
            rgba[at + 1] = level;
            rgba[at + 2] = level;
            rgba[at + 3] = 255;
        }
    }
    let bgra = resample_bgra(&rgba, sw, sh, 30, 33).expect("downsampled");
    let rows: Vec<u8> = (0..33usize).map(|y| bgra[(y * 30 + 15) * 4]).collect();
    let min = *rows.iter().min().unwrap();
    let max = *rows.iter().max().unwrap();
    assert_eq!(
        min, max,
        "even 3:1 strokes must not beat across rows: {rows:?}"
    );
    // 1/3 luminance in linear light encodes to ~156 sRGB (not 85 in sRGB).
    assert!(
        (150..=162).contains(&min),
        "expected linear-light 1/3 brightness (~156), got {min}"
    );

    // Every sRGB code value 0..=255 round-trips bit-exact through downscaling,
    // and RGBA channels land in BGRA order.
    for value in 0..=255u8 {
        let mut solid = Vec::with_capacity(6 * 6 * 4);
        for _ in 0..36 {
            solid.extend_from_slice(&[value, 255 - value, value / 2, 255]);
        }
        let out = resample_bgra(&solid, 6, 6, 3, 3).expect("solid");
        assert_eq!(
            &out[0..4],
            &[value / 2, 255 - value, value, 255],
            "value {value}"
        );
    }
}

proptest! {
    #[test]
    fn fitted_size_preserves_aspect_without_upscaling(
        sw in 16u32..3840,
        sh in 16u32..2160,
        mw in 16u32..3840,
        mh in 16u32..2160,
    ) {
        let (w, h) = fitted_size((sw, sh), (mw, mh));
        prop_assert!(w >= 1 && h >= 1);
        prop_assert!(w <= sw && h <= sh, "never upscales: ({w},{h}) > ({sw},{sh})");
        prop_assert!(w <= mw && h <= mh, "fits max: ({w},{h}) > ({mw},{mh})");
        if sw <= mw && sh <= mh {
            prop_assert_eq!((w, h), (sw, sh));
        }
    }

    #[test]
    fn snap_bounds_aligns_origin_and_size_to_device_pixels(
        x in -100.0f32..1600.0,
        y in -100.0f32..1000.0,
        w in 0.1f32..1600.0,
        h in 0.1f32..1000.0,
        scale in prop::sample::select(vec![1.0f32, 1.5, 2.0, 3.0]),
    ) {
        let snapped = snap_bounds(Bounds::new(point(px(x), px(y)), size(px(w), px(h))), scale);
        for coord in [
            f32::from(snapped.origin.x),
            f32::from(snapped.origin.y),
            f32::from(snapped.size.width),
            f32::from(snapped.size.height),
        ] {
            let dev = coord * scale;
            prop_assert!((dev - dev.round()).abs() < 1e-3, "{coord} * {scale} = {dev}");
        }
        prop_assert!(f32::from(snapped.size.width) * scale >= 1.0 - 1e-3);
        prop_assert!(f32::from(snapped.size.height) * scale >= 1.0 - 1e-3);
    }
}

#[test]
fn a_square_or_near_square_picture_is_framed_and_captioned_as_a_phone() {
    assert!(!wide(9.0 / 16.0));
    assert!(!wide(1.0));
    assert!(!wide(1.19));
    assert!(wide(WIDE_FROM));
    assert!(wide(16.0 / 9.0));
    assert_eq!(WIDE_FROM, 1.2);
}

// ------------------------------------------------------------ making chip clock

fn making(take: u32, line: &str) -> Making {
    Making {
        take,
        line: line.to_owned(),
        since: begun(),
    }
}

fn begun() -> Instant {
    static BEGUN: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *BEGUN.get_or_init(Instant::now)
}

fn at(seconds: u64) -> Instant {
    begun() + Duration::from_secs(seconds)
}

#[test]
fn the_chip_follows_a_making_in_its_own_words() {
    assert_eq!(chip::following(&[]), None);
    // Before its steps have said anything.
    let begun =
        chip::following_at(&[("Harbour".to_owned(), making(2, ""))], at(3)).expect("a chip");
    assert_eq!(begun.said, "Making take 2 of Harbour from its steps…");
    assert_eq!(begun.stands, "0:03");
    assert_eq!(begun.tip, "Making take 2 of Harbour from its steps… · 0:03");
    // Then what the step last said, and its clock.
    let going = chip::following_at(
        &[("Harbour".to_owned(), making(2, "  rendering 40%  "))],
        at(65),
    )
    .expect("a chip");
    assert_eq!(going.said, "Making Harbour: rendering 40%");
    assert_eq!(going.stands, "1:05");
    // The one making goes ahead of one waiting its turn, whose words are in
    // the tip under it; the others are counted after the clock.
    let both = chip::following_at(
        &[
            ("Boat".to_owned(), making(1, "waiting, 2 ahead")),
            ("Harbour".to_owned(), making(3, "running 12s")),
        ],
        at(3700),
    )
    .expect("a chip");
    assert_eq!(both.said, "Making Harbour: running 12s");
    assert_eq!(both.stands, "1:01:40 +1");
    assert_eq!(
        both.tip,
        "Making Harbour: running 12s · 1:01:40\nMaking Boat: waiting, 2 ahead · queued, 2 ahead"
    );
    // All waiting: the first, queued.
    let waiting =
        chip::following_at(&[("Dock".to_owned(), making(1, "asked"))], at(1)).expect("a chip");
    assert_eq!(waiting.said, "Making Dock: asked");
    assert_eq!(waiting.stands, "queued");
}

#[test]
fn a_making_read_before_it_began_says_no_time() {
    // As the window can read a clock a hair before the making's own.
    let later = Making {
        take: 1,
        line: "running".to_owned(),
        since: at(10),
    };
    let chip = chip::following_at(&[("Dock".to_owned(), later)], at(0)).expect("a chip");
    assert_eq!(chip.stands, "0:00");
}

proptest! {
    /// Whatever a making's program prints, the chip says it whole (its
    /// tip too), and its clock or how it waits is said after it, never cut.
    #[test]
    fn the_chip_says_any_line_whole(line in any::<String>(), take in 1u32..20, seconds in 0u64..100_000) {
        let said = chip::following_at(&[("m4".to_owned(), making(take, &line))], at(seconds)).expect("a chip");
        let status = kerf_editor::store::making_status("m4", &making(take, &line));
        prop_assert_eq!(&said.said, &status);
        prop_assert!(said.tip.starts_with(&status));
        prop_assert!(said.tip.ends_with(&said.stands));
    }
}

// ------------------------------------------------------------ transport & stand-ins

#[test]
fn the_transport_runs_from_start_to_end_and_says_why_it_cannot() {
    let ids: Vec<&str> = TRANSPORT.iter().map(|(id, _, _)| *id).collect();
    assert_eq!(
        ids,
        [
            "playback.goToStart",
            "playback.previousFrame",
            "playback.toggle",
            "playback.nextFrame",
            "playback.goToEnd"
        ]
    );
    assert_eq!(transport_tip("Go to start", None), "Go to start");
    assert_eq!(
        transport_tip("Go to end", Some("Not connected")),
        "Go to end · Not connected"
    );
}

#[test]
fn the_chip_says_cutting_only_while_kerf_builds_a_first_cut() {
    assert!(kerf_cutting(true, false, true));
    // Looking at clips there already, or with nothing proposed: looking.
    assert!(!kerf_cutting(true, true, true));
    assert!(!kerf_cutting(true, false, false));
    assert!(!kerf_cutting(false, false, true));
}

fn raw_timeline(value: Value) -> Timeline {
    serde_json::from_value(value).unwrap()
}

#[test]
fn a_poster_stands_in_for_the_topmost_footage_at_the_playhead() {
    let cut = raw_timeline(json!({"tracks": [
        {"id": "V1", "type": "video", "clips": [
            {"id": "one", "timelineStart": 0.0, "duration": 4.0, "sourceId": "a"},
            {"id": "two", "timelineStart": 4.0, "duration": 3.0, "sourceId": "b"}]},
        {"id": "V2", "type": "video", "clips": [
            {"id": "title", "timelineStart": 1.0, "duration": 2.0},
            {"id": "over", "timelineStart": 5.0, "duration": 1.0, "sourceId": "c"}]},
        {"id": "A1", "type": "audio", "clips": [
            {"id": "sound", "timelineStart": 0.0, "duration": 7.0, "sourceId": "s"}]}
    ]}));
    // A title has no media of its own: the footage under it.
    assert_eq!(poster_source(&cut, 1.5).as_deref(), Some("a"));
    assert_eq!(poster_source(&cut, 5.5).as_deref(), Some("c"));
    assert_eq!(poster_source(&cut, 4.5).as_deref(), Some("b"));
    // Past the end, the first footage.
    assert_eq!(poster_source(&cut, 30.0).as_deref(), Some("a"));
    assert_eq!(
        poster_source(&raw_timeline(json!({"tracks": []})), 0.0),
        None
    );
}

#[test]
fn a_cut_built_shows_each_clip_as_it_is_placed() {
    let cut = raw_timeline(json!({"tracks": [
        {"id": "V1", "type": "video", "clips": [
            {"id": "late", "timelineStart": 3.0, "duration": 1.0, "sourceId": "b"},
            {"id": "early", "timelineStart": 0.0, "duration": 3.0, "sourceId": "a"}]}
    ]}));
    let mut seen = HashSet::new();
    assert_eq!(
        placed_clips(&seen, &cut),
        [
            ("early".to_owned(), "a".to_owned()),
            ("late".to_owned(), "b".to_owned())
        ]
    );
    seen.insert("early".to_owned());
    assert_eq!(
        placed_clips(&seen, &cut),
        [("late".to_owned(), "b".to_owned())]
    );
}

proptest! {
    #[test]
    fn base64_reads_back_what_was_written(bytes in proptest::collection::vec(any::<u8>(), 0..64)) {
        const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut text = String::new();
        for chunk in bytes.chunks(3) {
            let n = chunk.iter().enumerate().fold(0u32, |n, (at, byte)| n | u32::from(*byte) << (16 - 8 * at));
            for at in 0..4 {
                if at <= chunk.len() {
                    text.push(TABLE[(n >> (18 - 6 * at) & 63) as usize] as char);
                } else {
                    text.push('=');
                }
            }
        }
        prop_assert_eq!(base64_decode(&text), Some(bytes));
    }
}

#[test]
fn ffmpeg_is_looked_for_where_kerfd_looks() {
    // The order it is looked for in is kerf_engine's (its own tests hold
    // it); the editor runs the very one kerfd finds.
    assert_eq!(
        ffmpeg_bin(),
        std::path::Path::new(kerf_bridge::ffmpeg_bin())
    );
}

#[test]
fn the_cuts_render_coming_releases_the_poster_standing_in() {
    let preview = |status: &str, proposal: &str| {
        event(json!({"type": "preview", "status": status, "proposalId": proposal}))
    };
    assert!(!releases_cover(&preview("running", "p2"), Some("p2")));
    assert!(releases_cover(&preview("ready", "p2"), Some("p2")));
    assert!(releases_cover(&preview("failed", "p2"), Some("p2")));
    // A render of a version before it, or with no cut being built: not yet.
    assert!(!releases_cover(&preview("ready", "p1"), Some("p2")));
    assert!(!releases_cover(&preview("ready", "p2"), None));
    assert!(!releases_cover(
        &event(json!({"type": "render", "status": "complete", "proposalId": "p2"})),
        Some("p2")
    ));
}

#[test]
fn the_transport_says_play_waits_for_a_preview() {
    let gone = transport_reasons(&json!({"connected": false}));
    assert_eq!(gone.len(), TRANSPORT.len());
    let connected = transport_reasons(&json!({"connected": true}));
    assert!(connected.is_empty(), "{connected:?}");
    let required = transport_reasons(&json!({"connected": true, "previewRequired": true}));
    assert_eq!(required.len(), 1);
    assert_eq!(
        required.get("playback.toggle").map(String::as_str),
        Some("Render a preview to play this timeline")
    );
}

// --------------------------------------------------------------- the preview

fn proposals() -> Snapshot {
    Snapshot::from_value(&json!({
        "timeline": {"fps": 24.0, "tracks": []},
        "proposals": [
            {"proposalId": "p3", "status": "pending", "version": 3,
             "versions": [{"version": 1, "proposalId": "p1"}, {"version": 2, "proposalId": "p2"},
                          {"version": 3, "proposalId": "p3"}]},
            {"proposalId": "q", "status": "pending", "version": 1}
        ]
    }))
}

#[test]
fn the_preview_chip_names_the_version_that_plays() {
    let snapshot = proposals();
    let proposals = &snapshot.proposals;
    assert_eq!(previewed_version(proposals, "p2"), Some(2));
    assert_eq!(previewed_version(proposals, "p3"), Some(3));
    // A proposal with no versions listed: its own.
    assert_eq!(previewed_version(proposals, "q"), Some(1));
    assert_eq!(previewed_version(proposals, "gone"), None);
    assert_eq!(preview_chip_words(Some(2)), "Previewing proposal v2");
    assert_eq!(preview_chip_words(None), "Previewing proposal");
}

#[test]
fn a_preview_to_render_says_why() {
    let required = |message: Option<&str>| Preview {
        status: "required".into(),
        message: message.map(str::to_owned),
        ..Preview::default()
    };
    assert_eq!(
        required(Some("Blur needs a render")).reason().as_deref(),
        Some("Blur needs a render")
    );
    // With no reason given, it still says a render is needed.
    assert_eq!(
        required(None).reason().as_deref(),
        Some("Rendered preview required")
    );
    assert_eq!(
        required(Some("  ")).reason().as_deref(),
        Some("Rendered preview required")
    );
    let ready = Preview {
        status: "ready".into(),
        ..Preview::default()
    };
    assert_eq!(ready.reason(), None);
}

/// A proposal previewed live whose shown side needs a render keeps Before|After and Exit
/// preview, and Render preview renders the side shown: the program for Before, the proposal
/// for After.
#[test]
fn a_live_preview_that_needs_a_render_keeps_its_sides_and_renders_the_side_shown() {
    let mut state = EditorState::default();
    state.apply(&event(
        json!({"type": "preview", "status": "live", "proposalId": "p1", "side": "proposed"}),
    ));
    state.apply(&event(
        json!({"type": "preview", "status": "required", "proposalId": "p1",
        "side": "committed", "message": "Blur needs a render"}),
    ));
    let before = preview_offer(&state.preview, false);
    assert_eq!(before.render.as_deref(), Some("Blur needs a render"));
    assert_eq!(before.renders, None, "Before renders the program");
    assert_eq!(before.sides, Some(PreviewSide::Committed));
    assert!(before.exit);

    state.apply(&event(
        json!({"type": "preview", "status": "unavailable", "proposalId": "p1",
        "side": "proposed", "message": "Nothing to show"}),
    ));
    let after = preview_offer(&state.preview, false);
    assert_eq!(after.unavailable.as_deref(), Some("Nothing to show"));
    assert_eq!(after.sides, Some(PreviewSide::Proposed));
    assert!(after.exit);

    state.apply(&event(
        json!({"type": "preview", "status": "required", "proposalId": "p1",
        "side": "proposed"}),
    ));
    let after = preview_offer(&state.preview, false);
    assert_eq!(
        after.renders.as_deref(),
        Some("p1"),
        "After renders the proposal"
    );
    assert_eq!(after.sides, Some(PreviewSide::Proposed));

    // The program needing a render, no proposal previewed: Render preview alone, of the program.
    state.apply(&event(
        json!({"type": "preview", "status": "exited", "proposalId": "p1"}),
    ));
    state.apply(&event(json!({"type": "preview", "status": "required"})));
    assert_eq!(
        preview_offer(&state.preview, false),
        PreviewOffer {
            render: Some("Rendered preview required".to_owned()),
            ..PreviewOffer::default()
        }
    );
}

#[test]
fn transport_vu_meter_and_volume_step_helpers_behave_accurately() {
    assert_eq!(meter_bar_fill(-60.0), 0.0);
    assert_eq!(meter_bar_fill(-90.0), 0.0);
    assert_eq!(meter_bar_fill(f64::NEG_INFINITY), 0.0);
    assert!((meter_bar_fill(-30.0) - 0.5).abs() < 1e-4);
    assert_eq!(meter_bar_fill(0.0), 1.0);
    assert_eq!(meter_bar_fill(3.0), 1.0);

    assert_eq!(volume_button_label(1.0, false), "100%");
    assert_eq!(volume_button_label(0.5, false), "50%");
    assert_eq!(volume_button_label(0.75, true), "Muted");
    assert_eq!(volume_button_label(0.0, false), "Muted");

    assert_eq!(next_volume_step(1.0), 0.75);
    assert_eq!(next_volume_step(0.75), 0.5);
    assert_eq!(next_volume_step(0.5), 0.25);
    assert_eq!(next_volume_step(0.25), 1.0);
}

#[test]
fn typed_transport_reasons_match_json_and_scale_cache_is_deterministic() {
    assert_eq!(WIDE_FROM, kerf_editor::theme::layout::WIDE);

    // Typed transport_reasons_typed must match JSON transport_reasons across states.
    for (connected, preview_required, preview_renderable) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (true, true, true),
    ] {
        let json_ctx = json!({
            "connected": connected,
            "previewRequired": preview_required,
            "previewRenderable": preview_renderable,
        });
        let typed_ctx = kerf_bridge::CommandContext {
            connected,
            preview_required,
            preview_renderable,
            ..Default::default()
        };
        assert_eq!(
            transport_reasons_typed(&typed_ctx),
            transport_reasons(&json_ctx),
            "connected={connected} preview_required={preview_required} preview_renderable={preview_renderable}"
        );
    }

    // Exercise AxisWeights LRU cache across >32 distinct target sizes and verify
    // cache hits and post-eviction rebuilds return bit-exact identical pixels.
    let (sw, sh) = (96u32, 64u32);
    let mut rgba = vec![0u8; (sw * sh * 4) as usize];
    for (i, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        px[0] = ((i * 13) % 256) as u8;
        px[1] = ((i * 29) % 256) as u8;
        px[2] = ((i * 47) % 256) as u8;
        px[3] = 255;
    }
    let baseline = resample_bgra(&rgba, sw, sh, 48, 32).expect("baseline");
    for d in 10u32..48 {
        let _ = resample_bgra(&rgba, sw, sh, d, d).expect("evict");
    }
    let after_eviction = resample_bgra(&rgba, sw, sh, 48, 32).expect("after eviction");
    let cache_hit = resample_bgra(&rgba, sw, sh, 48, 32).expect("cache hit");
    assert_eq!(baseline, after_eviction);
    assert_eq!(baseline, cache_hit);
}

#[test]
fn active_interactions_filters_markers_near_the_playhead() {
    let markers = vec![
        kerf_bridge::InteractionMarker {
            kind: kerf_bridge::InteractionKind::Contact3d,
            start_sec: 1.0,
            end_sec: 1.5,
            peak_sec: 1.25,
            clips: vec!["a".into(), "b".into()],
            screen_xy: Some([0.4, 0.6]),
            penetrates: true,
            note: "3D penetration: a × b".into(),
        },
        kerf_bridge::InteractionMarker {
            kind: kerf_bridge::InteractionKind::ZSwap,
            start_sec: 3.0,
            end_sec: 3.0,
            peak_sec: 3.0,
            clips: vec!["a".into(), "c".into()],
            screen_xy: Some([0.5, 0.5]),
            penetrates: false,
            note: "Z-swap: a → c".into(),
        },
        kerf_bridge::InteractionMarker {
            kind: kerf_bridge::InteractionKind::ScreenOverlap,
            start_sec: 1.0,
            end_sec: 1.5,
            peak_sec: 1.2,
            clips: vec!["x".into(), "y".into()],
            screen_xy: None,
            penetrates: false,
            note: "no screen position".into(),
        },
    ];
    let at_1 = kerf_editor::stage::active_interactions(&markers, 1.2, 0.15);
    assert_eq!(at_1.len(), 1);
    assert_eq!(at_1[0].kind, kerf_bridge::InteractionKind::Contact3d);
    assert!(at_1[0].penetrates);
    assert_eq!(at_1[0].uv, [0.4, 0.6]);

    let at_3 = kerf_editor::stage::active_interactions(&markers, 3.1, 0.15);
    assert_eq!(at_3.len(), 1);
    assert_eq!(at_3[0].kind, kerf_bridge::InteractionKind::ZSwap);

    assert!(kerf_editor::stage::active_interactions(&markers, 5.0, 0.15).is_empty());
}
