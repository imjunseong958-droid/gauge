//! What the compositor draws where the graph cannot be asked: text,
//! blend modes, masks, transitions, and effects.

use gauge_compose::{ComposeError, ComposeOptions, Compositor, Frame};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Rate};

fn compositor(body: &str, captions: bool) -> Result<Compositor, ComposeError> {
    let project = parse_document(
        &format!("gauge 1\nproject name=\"t\"\n{body}"),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            sequence: None,
            captions,
            ..Default::default()
        },
    )
}

fn frame(body: &str, at: i64, captions: bool) -> Frame {
    let compositor = compositor(body, captions).expect("composes");
    compositor.frame(Rate::FPS_24.time_of(at), 1.0)
}

fn pixel(frame: &Frame, x: u32, y: u32) -> [u8; 3] {
    let at = ((y * frame.width + x) * 4) as usize;
    [frame.rgba[at], frame.rgba[at + 1], frame.rgba[at + 2]]
}

/// The bounds of the pixels brighter than `level`, as (left, top, right,
/// bottom), if any are.
fn bright(frame: &Frame, level: u8) -> Option<(u32, u32, u32, u32)> {
    let mut bounds: Option<(u32, u32, u32, u32)> = None;
    for y in 0..frame.height {
        for x in 0..frame.width {
            if pixel(frame, x, y).iter().all(|c| *c > level) {
                let (l, t, r, b) = bounds.unwrap_or((x, y, x, y));
                bounds = Some((l.min(x), t.min(y), r.max(x), b.max(y)));
            }
        }
    }
    bounds
}

const SEQUENCE: &str = "sequence s1 rate=24 size=320x180 audio=48000\n";

#[test]
fn titles_are_centered_on_the_frame() {
    let body = format!(
        "{SEQUENCE}\
         \x20 track V1 video\n\
         \x20   clip t1 gen=title@1 at=0f dur=24f\n\
         \x20     set text=\"GAUGE\" size=0.25\n"
    );
    let frame = frame(&body, 6, false);
    let (left, top, right, bottom) = bright(&frame, 200).expect("the title shows");
    let (x, y) = ((left + right) / 2, (top + bottom) / 2);
    assert!(
        x.abs_diff(160) <= 6 && y.abs_diff(90) <= 8,
        "centered at {x}, {y}"
    );
    // A quarter of the frame tall: capitals about 0.7 of that.
    assert!((25..=45).contains(&(bottom - top)), "{} tall", bottom - top);
}

#[test]
fn titles_aligned_left_begin_at_the_center() {
    let body = format!(
        "{SEQUENCE}\
         \x20 track V1 video\n\
         \x20   clip t1 gen=title@1 at=0f dur=24f\n\
         \x20     set text=\"GAUGE\" size=0.2 align=left x=0.1\n"
    );
    let frame = frame(&body, 0, false);
    let (left, ..) = bright(&frame, 200).expect("the title shows");
    // The center, moved a tenth of the frame right.
    assert!(left.abs_diff(192) <= 6, "begins at {left}");
}

#[test]
fn captions_are_burned_in_only_when_asked() {
    let body = format!(
        "{SEQUENCE}\
         \x20 track S1 subtitle\n\
         \x20   clip c1 caption=\"Hello there\" at=0f dur=24f\n"
    );
    let shown = frame(&body, 3, true);
    let (_, top, _, bottom) = bright(&shown, 200).expect("the caption shows");
    assert!(top > 140 && bottom < 180, "at rows {top}..{bottom}");
    assert!(bright(&frame(&body, 3, false), 200).is_none());
    // Not after it ends.
    assert!(bright(&frame(&body, 30, true), 200).is_none());
}

#[test]
fn blend_modes_combine_with_the_layers_below() {
    let body = format!(
        "{SEQUENCE}\
         \x20 track V1 video\n\
         \x20   clip g1 gen=solid@1 at=0f dur=24f\n\
         \x20     set color=#808080\n\
         \x20 track V2 video\n\
         \x20   clip g2 gen=solid@1 at=0f dur=24f\n\
         \x20     set color=#ff8000 blend=multiply\n\
         \x20 track V3 video\n\
         \x20   clip g3 gen=solid@1 at=0f dur=24f\n\
         \x20     set color=#202020 blend=screen scale=0.5\n"
    );
    let frame = frame(&body, 0, false);
    let multiplied = pixel(&frame, 10, 10);
    assert!(
        multiplied[0].abs_diff(128) <= 2 && multiplied[1].abs_diff(64) <= 2 && multiplied[2] <= 2,
        "{multiplied:?}"
    );
    // Screen lightens: 1 - (1 - a)(1 - b).
    let screened = pixel(&frame, 160, 90);
    assert!(screened[0].abs_diff(144) <= 3, "{screened:?}");
}

#[test]
fn adjustment_layers_take_kernel_effects() {
    let body = format!(
        "{SEQUENCE}\
         \x20 track V1 video\n\
         \x20   clip g1 gen=solid@1 at=0f dur=24f\n\
         \x20     set color=#ff0000\n\
         \x20 track V2 video\n\
         \x20   clip a1 gen=adjustment@1 at=0f dur=12f\n\
         \x20     fx kernel.fx@1 stdlib=\"grade.basic\" p2=0\n"
    );
    // Red is grey while the adjustment layer lasts.
    let [r, g, b] = pixel(&frame(&body, 4, false), 50, 50);
    assert!(
        r.abs_diff(g) <= 1 && g.abs_diff(b) <= 1 && r > 20,
        "{r} {g} {b}"
    );
    assert_eq!(pixel(&frame(&body, 16, false), 50, 50), [255, 0, 0]);
}

#[test]
fn masks_cut_the_picture_and_effects_draw_along_them() {
    let solid = |lines: &str| {
        format!(
            "{SEQUENCE}\
             \x20 track V1 video\n\
             \x20   clip g1 gen=solid@1 at=0f dur=24f\n\
             \x20     set color=#ff0000\n\
             {lines}"
        )
    };
    // A rectangle keeps the middle; outside it the black below shows.
    let kept = frame(
        &solid("\x20     mask k1 rect=0.25,0.25,0.75,0.75\n"),
        4,
        false,
    );
    assert_eq!(pixel(&kept, 160, 90), [255, 0, 0]);
    assert_eq!(pixel(&kept, 10, 10), [0, 0, 0]);
    // Inverted, it cuts the middle out instead.
    let cut = frame(
        &solid("\x20     mask k1 rect=0.25,0.25,0.75,0.75 inverted=true\n"),
        4,
        false,
    );
    assert_eq!(pixel(&cut, 160, 90), [0, 0, 0]);
    assert_eq!(pixel(&cut, 10, 10), [255, 0, 0]);
    // A crop intersects the masks: cropping the left half away leaves
    // the right half (centered), which a mask keeping only the left
    // half empties.
    let cropped = frame(&solid("\x20     set crop_l=0.5\n"), 4, false);
    assert_eq!(pixel(&cropped, 160, 90), [255, 0, 0]);
    let both = frame(
        &solid("\x20     set crop_l=0.5\n\x20     mask k1 rect=0,0,0.5,1\n"),
        4,
        false,
    );
    assert_eq!(pixel(&both, 160, 90), [0, 0, 0]);
    // A mask that cuts nothing is only a path, for effects to read.
    let path = frame(
        &solid("\x20     mask ring rect=0.25,0.25,0.75,0.75 mode=none\n"),
        4,
        false,
    );
    assert_eq!(pixel(&path, 10, 10), [255, 0, 0]);
}

#[test]
fn unsupported_things_are_named() {
    let body = format!(
        "{SEQUENCE}\
         \x20 track V1 video\n\
         \x20   clip a1 gen=adjustment@1 at=0f dur=24f\n\
         \x20     fx kernel.fx@1 stdlib=\"grade.basic\" p0=1\n\
         \x20   clip g1 gen=solid@1 at=24f dur=24f\n\
         \x20   transition x1 from=a1 to=g1 fx=kernel.transition@1 dur=6f\n"
    );
    match compositor(&body, false) {
        Err(error @ ComposeError::Unsupported { .. }) => {
            assert_eq!(error.entity(), Some("a1"), "{error}");
        }
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("a transition out of an adjustment layer draws"),
    }
}

#[test]
fn transitions_dips_and_adjustments_mix_in_linear_light() {
    let at = |body: &str, index: i64| pixel(&frame(body, index, false), 160, 90);
    let cut = |transition: &str| {
        format!(
            "{SEQUENCE}\
             \x20 track V1 video\n\
             \x20   clip g1 gen=solid@1 at=0f dur=24f\n\
             \x20     set color=#ff0000\n\
             \x20   clip g2 gen=solid@1 at=24f dur=24f\n\
             \x20     set color=#0000ff\n\
             {transition}"
        )
    };
    // A dissolve mixes the light of the two halfway through: in linear
    // light, so each half is brighter than the encoded mean.
    let dissolve =
        cut("\x20   transition x1 from=g1 to=g2 fx=kernel.transition@1 dur=12f stdlib=\"transition.dissolve\"\n");
    assert_eq!(at(&dissolve, 17), [255, 0, 0]);
    let [r, g, b] = at(&dissolve, 24);
    assert!(r > 170 && b > 170 && g == 0, "{r} {g} {b}");
    assert_eq!(at(&dissolve, 31), [0, 0, 255]);
    // A dip goes through black at the cut.
    let dip =
        cut("\x20   transition x1 from=g1 to=g2 fx=kernel.transition@1 dur=12f stdlib=\"transition.dip\" c0=#000000\n");
    assert_eq!(at(&dip, 24), [0, 0, 0]);
    // A wipe from the left shows the incoming clip on the left first.
    let wipe =
        cut("\x20   transition x1 from=g1 to=g2 fx=kernel.transition@1 dur=12f stdlib=\"transition.wipe\"\n");
    let middle = frame(&wipe, 24, false);
    assert_eq!(pixel(&middle, 40, 90), [0, 0, 255]);
    assert_eq!(pixel(&middle, 280, 90), [255, 0, 0]);
    // An adjustment layer's effects apply to what is beneath it, inside its
    // frame.
    let adjusted = format!(
        "{SEQUENCE}\
         \x20 track V1 video\n\
         \x20   clip g1 gen=solid@1 at=0f dur=24f\n\
         \x20     set color=#404040\n\
         \x20 track V2 video\n\
         \x20   clip a1 gen=adjustment@1 at=0f dur=24f\n\
         \x20     set scale=0.5\n\
         \x20     fx kernel.fx@1 stdlib=\"grade.basic\" p0=1\n"
    );
    let frame = frame(&adjusted, 4, false);
    assert!(
        pixel(&frame, 160, 90)[0] > 80 && pixel(&frame, 10, 10) == [64, 64, 64],
        "inside={:?} outside={:?}",
        pixel(&frame, 160, 90),
        pixel(&frame, 10, 10)
    );
}

#[test]
fn a_keyframe_curve_moves_the_picture_along_it() {
    // A white solid fading in over 24 frames: out fast along the curve, against steadily.
    let body = |interp: &str| {
        format!(
            "{SEQUENCE}\
             \x20 track V1 video\n\
             \x20   clip g1 gen=solid@1 at=0f dur=48f\n\
             \x20     set color=#ffffff opacity={{0f:0{interp} 24f:1}}\n"
        )
    };
    let middle = |interp: &str| pixel(&frame(&body(interp), 12, false), 160, 90)[0];
    let (steady, swift) = (middle(""), middle(":0.1,0.9,0.2,1"));
    assert!(swift > steady + 20, "{swift} against {steady}");
    let script = gauge_lang::print_document(
        &parse_document(
            &format!("gauge 1\nproject name=\"t\"\n{}", body(":0.1,0.9,0.2,1")),
            Catalog::builtin(),
        )
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project,
        Catalog::builtin(),
        gauge_lang::PrintOptions::default(),
    );
    assert!(script.contains("0f:0:0.1,0.9,0.2,1 "), "{script}");
}

#[test]
fn a_clip_is_slanted_by_its_skew_along_its_axis() {
    // A white solid at half size, from 80 to 240 across and 45 to 135 down.
    let lit = |set: &str, x: u32, y: u32| {
        let body = format!(
            "{SEQUENCE}\
             \x20 track V1 video\n\
             \x20   clip g1 gen=solid@1 at=0f dur=24f\n\
             \x20     set color=#ffffff scale=0.5 {set}\n"
        );
        pixel(&frame(&body, 3, false), x, y)[0] > 128
    };
    // Slanted 45 degrees, its top goes 45 pixels left and its bottom 45 right.
    assert!(lit("skew=45", 40, 47) && lit("skew=45", 280, 133));
    assert!(!lit("skew=45", 230, 47) && !lit("skew=45", 90, 133));
    assert!(!lit("", 40, 47) && lit("", 230, 47));
    // Along an axis turned a quarter, its left side goes down and its right side up.
    assert!(lit("skew=45 skew_axis=90", 81, 140) && !lit("skew=45 skew_axis=90", 81, 50));
    assert!(lit("skew=45 skew_axis=90", 238, 40) && !lit("skew=45 skew_axis=90", 238, 130));
}

#[test]
fn a_clip_sits_on_a_card_of_its_border_color_past_what_its_crop_leaves() {
    // A white solid at half size, from 80 to 240 across and 45 to 135 down, on red.
    let drawn = |set: &str| {
        let body = format!(
            "{SEQUENCE}\
             \x20 track V1 video\n\
             \x20   clip g1 gen=solid@1 at=0f dur=24f\n\
             \x20     set color=#ffffff scale=0.5 border_color=#ff0000 {set}\n"
        );
        frame(&body, 3, false)
    };
    let (red, white, black) = ([255, 0, 0], [255, 255, 255], [0, 0, 0]);
    // A tenth of its height is 18 of its pixels: 9 of the frame's at half size.
    let framed = drawn("border=0.1");
    assert_eq!(pixel(&framed, 160, 90), white);
    assert_eq!(pixel(&framed, 75, 90), red);
    assert_eq!(pixel(&framed, 160, 40), red);
    assert_eq!(pixel(&framed, 245, 130), red);
    assert_eq!(pixel(&framed, 68, 90), black);
    assert_eq!(pixel(&framed, 160, 33), black);
    // A quarter cropped off its left, what is left fits the frame from 100 across, and the card
    // is 9 past that.
    let cropped = drawn("border=0.1 crop_l=0.25");
    assert_eq!(pixel(&cropped, 102, 90), white);
    assert_eq!(pixel(&cropped, 95, 90), red);
    assert_eq!(pixel(&cropped, 88, 90), black);
    // Without one it is drawn as it was, to the byte.
    assert_eq!(drawn("border=0"), drawn(""));
}

#[test]
fn a_clip_is_smeared_where_it_moves_while_its_shutter_is_open() {
    // A white solid a quarter the size of the frame, crossing it 11 pixels a frame.
    let drawn = |set: &str| {
        let body = format!(
            "{SEQUENCE}\
             \x20 track V1 video\n\
             \x20   clip g1 gen=solid@1 at=0f dur=24f\n\
             \x20     set color=#ffffff scale=0.25 {set}\n"
        );
        frame(&body, 12, false)
    };
    // How many pixels of the row through its middle are partly white.
    let soft = |frame: &Frame| {
        (0..320)
            .filter(|x| (20..235).contains(&pixel(frame, *x, 90)[0]))
            .count()
    };
    let moving = "x={0f:-0.4 23f:0.4}";
    assert!(soft(&drawn(moving)) <= 2);
    let smeared = drawn(&format!("{moving} shutter=360"));
    assert!(soft(&smeared) >= 16, "{}", soft(&smeared));
    // Half as long open, half as long a smear.
    let half = soft(&drawn(&format!("{moving} shutter=180")));
    assert!((6..=14).contains(&half), "{half}");
    // About where it is at the frame: its middle is as white as ever.
    assert_eq!(pixel(&smeared, 160, 90), pixel(&drawn(moving), 160, 90));
    // What holds still is drawn as it was, to the byte, and so is the frame before it starts to
    // move, whose shutter shuts before it does.
    assert_eq!(drawn("x=0.1 shutter=180"), drawn("x=0.1"));
    let starting = "x={13f:-0.4 23f:0.4}";
    assert_eq!(drawn(&format!("{starting} shutter=360")), drawn(starting));
}
