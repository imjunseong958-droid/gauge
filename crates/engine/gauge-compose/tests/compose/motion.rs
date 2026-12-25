//! Shapes, particles, and titles that come in, as a frame draws them.

use gauge_compose::{Accel, ComposeOptions, Compositor, Frame};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Rate};

const WIDE: u32 = 320;
const TALL: u32 = 180;

fn frame_with(body: &str, at: i64, accel: Accel) -> Frame {
    let project = parse_document(
        &format!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size={WIDE}x{TALL} audio=48000\n  track V1 video\n{body}"
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
    .frame(Rate::FPS_24.time_of(at), 1.0)
}

fn frame(body: &str, at: i64) -> Frame {
    frame_with(body, at, Accel::Never)
}

fn clip(generator: &str, set: &str) -> String {
    format!("    clip c1 gen={generator}@1 at=0f dur=96f\n      set {set}\n")
}

fn pixel(frame: &Frame, x: u32, y: u32) -> [u8; 3] {
    let at = ((y * frame.width + x) * 4) as usize;
    [frame.rgba[at], frame.rgba[at + 1], frame.rgba[at + 2]]
}

fn lit(frame: &Frame) -> usize {
    frame
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| pixel[0] > 128)
        .count()
}

/// How many lit columns the frame has to the left of `x`, and from there on.
fn lit_either_side(frame: &Frame, x: u32) -> (usize, usize) {
    let (mut left, mut right) = (0, 0);
    for row in 0..frame.height {
        for column in 0..frame.width {
            if pixel(frame, column, row)[0] > 128 {
                if column < x {
                    left += 1;
                } else {
                    right += 1;
                }
            }
        }
    }
    (left, right)
}

/// The most any channel of any pixel differs by.
fn difference(a: &Frame, b: &Frame) -> u8 {
    a.rgba
        .iter()
        .zip(&b.rgba)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0)
}

#[test]
fn a_shape_is_the_size_its_numbers_say_and_the_clip_places_it() {
    let rect = frame(&clip("shape", "width=0.5 height=0.2"), 3);
    // Half the frame's height across, and a fifth of it down.
    let row: Vec<u32> = (0..WIDE)
        .filter(|x| pixel(&rect, *x, TALL / 2)[0] > 128)
        .collect();
    assert_eq!(row.len(), 90);
    assert_eq!(row[0], 115);
    let column = (0..TALL)
        .filter(|y| pixel(&rect, WIDE / 2, *y)[0] > 128)
        .count();
    assert_eq!(column, 36);
    // A clip's own position moves it, as it does any picture.
    let moved = frame(&clip("shape", "width=0.5 height=0.25 x=0.25"), 3);
    let first = (0..WIDE)
        .find(|x| pixel(&moved, *x, TALL / 2)[0] > 128)
        .expect("drawn");
    assert_eq!(first, 115 + 80);
    let ellipse = frame(&clip("shape", "kind=ellipse width=0.5 height=0.5"), 3);
    let area = std::f64::consts::PI * 45.0 * 45.0;
    assert!((lit(&ellipse) as f64 - area).abs() < area * 0.02);
    assert_eq!(pixel(&ellipse, WIDE / 2 - 44, TALL / 2 - 44), [0, 0, 0]);
}

#[test]
fn an_aligned_shape_has_that_side_at_its_x_and_grows_from_it() {
    let lit_row = |set: &str| -> Vec<u32> {
        let drawn = frame(&clip("shape", set), 3);
        (0..WIDE)
            .filter(|x| pixel(&drawn, *x, TALL / 2)[0] > 128)
            .collect()
    };
    // 90 pixels across, its left edge where the clip's x is: the middle, then a quarter left.
    let left = lit_row("width=0.5 height=0.2 align=left");
    assert_eq!((left[0], left.len()), (160, 90), "{left:?}");
    let placed = lit_row("width=0.5 height=0.2 align=left x=-0.25");
    assert_eq!((placed[0], placed.len()), (80, 90), "{placed:?}");
    // Half of it, scaled about that side, still starts there: a bar grows from its left end.
    let half = lit_row("width=0.5 height=0.2 align=left x=-0.25 scale_x=0.5");
    assert_eq!((half[0], half.len()), (80, 45), "{half:?}");
    // A stroke is part of its side.
    let stroked = lit_row("width=0.5 height=0.2 align=left stroke_width=0.1 stroke=#ffffff");
    assert_eq!(stroked[0], 160, "{stroked:?}");
    // Right-aligned, its right edge is there.
    let right = lit_row("width=0.5 height=0.2 align=right");
    assert_eq!(
        (*right.last().unwrap(), right.len()),
        (159, 90),
        "{right:?}"
    );
    // A path is aligned by where its points reach.
    let path = lit_row(
        "kind=path points=\"0.1,0 0.3,0\" closed=false stroke_width=0.02 fill=#ffffff00 align=left",
    );
    assert_eq!(path[0], 160, "{path:?}");
    // Centered, as it was.
    assert_eq!(lit_row("width=0.5 height=0.2 align=center")[0], 115);
}

fn shape_with(set: &str, outlines: &str) -> String {
    format!("    clip c1 gen=shape@1 at=0f dur=96f\n      set {set}\n{outlines}")
}

/// How much of a frame is lit, in pixels, counting what is partly lit in part.
fn covered(frame: &Frame) -> f64 {
    frame
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| gauge_color_share(pixel[0]))
        .sum()
}

/// A display value of white over black as the share of white it is.
fn gauge_color_share(value: u8) -> f64 {
    let v = f64::from(value) / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[test]
fn outlines_combine_to_the_area_they_should() {
    // Squares of 90 pixels, the second 45 pixels right and down: they share a square of 45.
    let second = |mode: &str| {
        format!("      fx shape.outline@1 mode={mode} width=0.5 height=0.5 x=0.25 y=0.25\n")
    };
    for (mode, wanted) in [
        ("add", 8100.0 * 2.0 - 2025.0),
        ("subtract", 8100.0 - 2025.0),
        ("intersect", 2025.0),
        ("difference", (8100.0 - 2025.0) * 2.0),
    ] {
        let drawn = frame(&shape_with("width=0.5 height=0.5", &second(mode)), 3);
        let found = covered(&drawn);
        assert!(
            (found - wanted).abs() < wanted * 0.01,
            "{mode}: {found} against {wanted}"
        );
    }
    // A round hole in the middle of a square, seen through.
    let holed = frame(
        &shape_with(
            "width=0.5 height=0.5",
            "      fx shape.outline@1 mode=subtract kind=ellipse width=0.25 height=0.25\n",
        ),
        3,
    );
    assert_eq!(pixel(&holed, WIDE / 2, TALL / 2), [0, 0, 0]);
    assert_eq!(pixel(&holed, WIDE / 2 - 40, TALL / 2), [255, 255, 255]);
    let wanted = 8100.0 - std::f64::consts::PI * 22.5 * 22.5;
    assert!((covered(&holed) - wanted).abs() < wanted * 0.01);
    // A disabled one is not there. (A later one still is.)
    let on_top = frame(&shape_with("width=0.5 height=0.5", ""), 3);
    assert_eq!(covered(&on_top).round(), 8100.0);
}

#[test]
fn an_outline_moves_and_turns_as_its_keys_say() {
    let at = |frame_at: i64| {
        frame(
            &shape_with(
                "width=0.8 height=0.5",
                "      fx shape.outline@1 mode=subtract width=0.2 height=0.05 x={0f:-0.2 48f:0.2} rotation={0f:0 48f:90}\n",
            ),
            frame_at,
        )
    };
    // Its center is at x=-0.2 of a frame height, 36 pixels left of the middle, and lying flat.
    let start = at(0);
    let (cx, cy) = (WIDE / 2, TALL / 2);
    assert_eq!(pixel(&start, cx - 36, cy), [0, 0, 0]);
    assert_eq!(pixel(&start, cx - 36 + 15, cy), [0, 0, 0]);
    assert_eq!(pixel(&start, cx - 36, cy + 15), [255, 255, 255]);
    // Halfway through its move it has reached the middle, part of the way turned.
    let middle = at(24);
    assert_eq!(pixel(&middle, cx, cy), [0, 0, 0]);
    assert_eq!(pixel(&middle, cx - 36, cy), [255, 255, 255]);
    // At the end it stands up on the other side.
    let end = at(48);
    assert_eq!(pixel(&end, cx + 36, cy), [0, 0, 0]);
    assert_eq!(pixel(&end, cx + 36, cy + 15), [0, 0, 0]);
    assert_eq!(pixel(&end, cx + 36 + 15, cy), [255, 255, 255]);
}

#[test]
fn an_offset_grows_a_shape_by_its_formula_and_animates() {
    // A square of 90 pixels grown by 9 on every side.
    let grown = frame(&shape_with("width=0.5 height=0.5 offset=0.05", ""), 3);
    assert!(
        (covered(&grown) - 108.0 * 108.0).abs() < 100.0,
        "{}",
        covered(&grown)
    );
    let shrunk = frame(&shape_with("width=0.5 height=0.5 offset=-0.05", ""), 3);
    assert!(
        (covered(&shrunk) - 72.0 * 72.0).abs() < 100.0,
        "{}",
        covered(&shrunk)
    );
    // On what outlines come to: a hole gets smaller as the rest grows.
    let holed = frame(
        &shape_with(
            "width=0.5 height=0.5 offset=0.05",
            "      fx shape.outline@1 mode=subtract width=0.25 height=0.25\n",
        ),
        3,
    );
    let wanted = 108.0 * 108.0 - 27.0 * 27.0;
    assert!(
        (covered(&holed) - wanted).abs() < 100.0,
        "{}",
        covered(&holed)
    );
    // A circle's radius moves with the keys.
    let keyed = |at: i64| {
        covered(&frame(
            &shape_with(
                "kind=ellipse width=0.5 height=0.5 offset={0f:0 48f:0.1}",
                "",
            ),
            at,
        ))
    };
    let circle = |radius: f64| std::f64::consts::PI * radius * radius;
    assert!((keyed(0) - circle(45.0)).abs() < circle(45.0) * 0.01);
    assert!(
        (keyed(24) - circle(54.0)).abs() < circle(54.0) * 0.01,
        "{}",
        keyed(24)
    );
    assert!((keyed(48) - circle(63.0)).abs() < circle(63.0) * 0.01);
}

#[test]
fn a_tapered_stroke_is_as_wide_as_its_length_says() {
    let thick = |taper: &str, at: i64| {
        frame(
            &shape_with(
                &format!(
                    "kind=path closed=false points=\"-0.5,0 0.5,0\" fill=#ffffff00 stroke_width=0.1 {taper}"
                ),
                "",
            ),
            at,
        )
    };
    let width = |drawn: &Frame, x: u32| -> f64 {
        (0..TALL)
            .map(|y| gauge_color_share(pixel(drawn, x, y)[0]))
            .sum()
    };
    // From 70 to 250 across a picture 180 high, 18 wide. With none it is 18 all along.
    let plain = thick("", 3);
    for x in [90, 160, 230] {
        assert!((width(&plain, x) - 18.0).abs() < 0.5, "{x}");
    }
    // Over the first half, 90 pixels: a third of that along is a third of its width.
    let tapered = thick("taper_start=0.5", 3);
    for (x, wanted) in [(100, 6.0), (130, 12.0), (160, 18.0), (230, 18.0)] {
        let found = width(&tapered, x);
        assert!(
            (found - wanted).abs() < 1.0,
            "at {x}: {found} against {wanted}"
        );
    }
    // It animates.
    let keyed = |at: i64| width(&thick("taper_start={0f:0 48f:1}", at), 100);
    assert!((keyed(0) - 18.0).abs() < 1.0);
    assert!(keyed(48) < 4.0, "{}", keyed(48));
}

#[test]
fn a_shape_with_none_of_this_draws_as_it_did() {
    // Without an outline, an offset, or a taper, the numbers the old drawing gave.
    let star = frame(
        &clip(
            "shape",
            "kind=star sides=5 width=0.8 height=0.8 stroke_width=0.02 stroke=#ff0000",
        ),
        3,
    );
    let same = frame(
        &clip(
            "shape",
            "kind=star sides=5 width=0.8 height=0.8 stroke_width=0.02 stroke=#ff0000 offset=0 taper_start=0 taper_end=0",
        ),
        3,
    );
    assert_eq!(star.rgba, same.rgba);
}

#[test]
fn a_shape_has_the_color_a_solid_of_that_color_has() {
    for color in ["#808080", "#c04020", "#102030"] {
        let solid = frame(&clip("solid", &format!("color={color} scale=0.5")), 3);
        let shape = frame(
            &clip("shape", &format!("width=0.5 height=0.5 fill={color}")),
            3,
        );
        assert_eq!(
            pixel(&solid, WIDE / 2, TALL / 2),
            pixel(&shape, WIDE / 2, TALL / 2),
            "{color}"
        );
    }
}

#[test]
fn a_shape_is_filled_as_its_fill_kind_says() {
    // A square 90 pixels across, from 115 to 205 and from 45 to 135.
    let drawn = |set: &str| frame(&clip("shape", &format!("width=0.5 height=0.5 {set}")), 3);
    let near = |found: [u8; 3], wanted: [u8; 3], what: &str| {
        let apart = found.iter().zip(wanted).map(|(a, b)| a.abs_diff(b));
        assert!(
            apart.max().unwrap() <= 3,
            "{what}: {found:?}, not {wanted:?}"
        );
    };
    // Black at its top to white at its bottom, blended as an sRGB picture is: half way is half way.
    let linear =
        drawn("fill_kind=linear fill=#000000 fill_2=#ffffff fill_start_y=-0.25 fill_end_y=0.25");
    near(pixel(&linear, 160, 46), [4, 4, 4], "linear, at its start");
    near(pixel(&linear, 160, 90), [129, 129, 129], "linear, half way");
    near(
        pixel(&linear, 160, 134),
        [253, 253, 253],
        "linear, at its end",
    );
    // White in its middle to black 45 pixels out.
    let radial = drawn(
        "fill_kind=radial fill=#ffffff fill_2=#000000 fill_start_y=0 fill_end_x=0.25 fill_end_y=0",
    );
    near(
        pixel(&radial, 182, 90),
        [128, 128, 128],
        "radial, half way out",
    );
    near(pixel(&radial, 204, 90), [2, 2, 2], "radial, at its end");
    // A color at each corner, in reading order.
    let corners =
        drawn("fill_kind=corners fill=#ff0000 fill_2=#00ff00 fill_3=#0000ff fill_4=#ffffff");
    near(pixel(&corners, 115, 45), [254, 1, 0], "top left");
    near(pixel(&corners, 204, 45), [1, 254, 0], "top right");
    near(pixel(&corners, 115, 134), [0, 1, 254], "bottom left");
    near(pixel(&corners, 204, 134), [255, 255, 255], "bottom right");
    // Squares 9 pixels across from its top left corner.
    let checker = drawn(
        "fill_kind=checker fill=#ffffff fill_2=#000000 fill_cell=0.05 fill_start_x=-0.25 fill_start_y=-0.25",
    );
    near(pixel(&checker, 115, 45), [255, 255, 255], "first square");
    near(pixel(&checker, 124, 45), [0, 0, 0], "the one beside it");
    near(
        pixel(&checker, 124, 54),
        [255, 255, 255],
        "the one below that",
    );
    // Lines 2 pixels wide every 18, crossing in its middle, on black.
    let grid = drawn(
        "fill_kind=grid fill=#ffffff fill_2=#000000 fill_cell=0.1 fill_line=0.0111 fill_start_y=0",
    );
    near(
        pixel(&grid, 160, 99),
        [255, 255, 255],
        "on a line down its middle",
    );
    near(pixel(&grid, 169, 99), [0, 0, 0], "between lines");
    near(pixel(&grid, 178, 95), [255, 255, 255], "on the next line");
    // With nothing between its lines, what is under it shows there.
    let over_red = frame(
        &format!(
            "    clip r1 gen=solid@1 at=0f dur=96f\n      set color=#ff0000\n  track V2 video\n{}",
            clip(
                "shape",
                "width=0.5 height=0.5 fill_kind=grid fill=#ffffff fill_2=#00000000 fill_cell=0.1 fill_line=0.0111 fill_start_y=0",
            )
        ),
        3,
    );
    near(pixel(&over_red, 169, 99), [255, 0, 0], "under a grid");
}

#[test]
fn a_path_comes_from_the_document_and_is_measured_from_the_center() {
    let triangle = frame(
        &clip(
            "shape",
            r#"kind=path points="-0.25,0.25 0.25,0.25 0,-0.25""#,
        ),
        3,
    );
    assert_eq!(pixel(&triangle, WIDE / 2, TALL / 2)[0], 255);
    assert_eq!(pixel(&triangle, WIDE / 2 - 40, TALL / 2 - 40)[0], 0);
    // Half base by height, in pixels.
    let area = 0.5 * 90.0 * 90.0;
    assert!((lit(&triangle) as f64 - area).abs() < area * 0.03);
}

#[test]
fn a_stroke_draws_itself_on() {
    let body = clip(
        "shape",
        r##"kind=path points="-0.5,0 0.5,0" closed=false stroke_width=0.05 trim_end={0f:0 24f:1}"##,
    );
    assert_eq!(lit(&frame(&body, 0)), 0, "nothing yet");
    let half = frame(&body, 12);
    let whole = frame(&body, 24);
    let middle = WIDE / 2;
    // Its end is round, so it reaches half a stroke past where the length stops.
    let (left, right) = lit_either_side(&half, middle);
    assert!(left > 800 && right < 50, "{left} {right}");
    let (left, right) = lit_either_side(&whole, middle);
    assert!(
        left > 0 && (left as i64 - right as i64).abs() < 16,
        "{left} {right}"
    );
}

#[test]
fn particles_leave_the_way_they_are_told_and_gravity_pulls_them() {
    let up = clip(
        "particles",
        "rate=100 life=0.5 velocity=0.4 spread=0 vary=0 size=0.02 size_end=0.02 color=#ffffff color_end=#ffffff soft=0",
    );
    let found = frame(&up, 24);
    // 0.4 frame heights a second for half a second, straight up from the middle.
    assert!(pixel(&found, WIDE / 2, TALL / 2 - 30)[0] > 128);
    assert_eq!(pixel(&found, WIDE / 2, TALL / 2 + 30)[0], 0);
    let falling = clip(
        "particles",
        "rate=100 life=1 velocity=0.4 direction=0 spread=0 vary=0 gravity=1 size=0.02 size_end=0.02 color=#ffffff color_end=#ffffff soft=0",
    );
    let arc = frame(&falling, 48);
    // Half a second out it has gone 0.2 across and 0.125 down, in frame heights.
    assert!(pixel(&arc, WIDE / 2 + 36, TALL / 2 + 22)[0] > 128);
    assert_eq!(pixel(&arc, WIDE / 2 + 36, TALL / 2)[0], 0);
}

#[test]
fn particles_physics_bounce_drag_and_random_seek_match() {
    // Emit downward into a floor at +0.25 frame heights below center (y = TALL/2 + 45 = 135).
    let bouncing = clip(
        "particles",
        "rate=80 life=1.5 velocity=0.3 direction=90 spread=20 vary=0.1 gravity=1.8 drag=0.4 bounce=0.8 floor=0.25 turbulence=0.3 size=0.02 size_end=0.02 color=#ffffff color_end=#ffffff soft=0",
    );
    // Scrub out of order (frame 36 -> frame 12 -> frame 36) through the compositor.
    let late_a = frame(&bouncing, 36);
    let _early = frame(&bouncing, 12);
    let late_b = frame(&bouncing, 36);
    assert_eq!(
        late_a.rgba, late_b.rgba,
        "random-seek simulated particles must be bit-identical"
    );
    // Floor sits at y = TALL/2 + 0.25*TALL = 135; with radius ~2px, nothing should light below y = 142.
    let mut above = 0usize;
    let mut below = 0usize;
    for y in 0..TALL {
        for x in 0..WIDE {
            if pixel(&late_a, x, y)[0] > 20 {
                if y > 142 {
                    below += 1;
                } else {
                    above += 1;
                }
            }
        }
    }
    assert!(
        above > 30,
        "expected visible bouncing particles above floor, got {above}"
    );
    assert_eq!(
        below, 0,
        "bouncing particles must stay above the floor plane"
    );
}

const WORDS: &str = "AAAA BBBB";

/// The small variable font `gauge-text` tests with: its I is a stem 100 units wide and 700 high at
/// `wght` 400, 300 wide at 900, and 40 wide at 100, in 1000 to the em.
const TEST_FONT: &str = "Gauge Test Variable";

struct TestFont;

impl gauge_text::fonts::FontSource for TestFont {
    fn faces(&self) -> Vec<gauge_text::fonts::FaceInfo> {
        vec![gauge_text::fonts::FaceInfo {
            family: TEST_FONT.into(),
            style: "Regular".into(),
            weight: 400,
            italic: false,
            index: 0,
            data: gauge_text::fonts::FaceData::Static(include_bytes!(
                "../../../../core/gauge-text/testdata/GaugeTestVariable.ttf"
            )),
            origin: "test",
            names: Vec::new(),
            color: false,
        }]
    }
}

/// A title of a capital I at half a frame high: 90 pixels to the em.
fn stem(set: &str, at: i64) -> f64 {
    gauge_text::fonts::add_source(&TestFont);
    let drawn = frame(
        &clip(
            "title",
            &format!(r#"text="I" font="{TEST_FONT}" size=0.5 {set}"#),
        ),
        at,
    );
    covered(&drawn)
}

#[test]
fn a_titles_weight_changes_its_ink_by_what_the_font_says() {
    // 63 pixels high, and 9 wide at rest.
    let wide = |pixels: f64| pixels * 63.0;
    let close = |found: f64, wanted: f64| {
        assert!(
            (found - wanted).abs() < wanted * 0.03,
            "{found} against {wanted}"
        );
    };
    close(stem("", 3), wide(9.0));
    close(stem("wght=900", 3), wide(27.0));
    close(stem("wght=100", 3), wide(3.6));
    // Another of its axes, and both.
    close(stem("wdth=200", 3), wide(18.0));
    close(stem("wght=900 wdth=200", 3), wide(36.0));
    // Keys move it, from where the clip starts.
    let keyed = "wght={0f:400 48f:900}";
    close(stem(keyed, 0), wide(9.0));
    close(stem(keyed, 24), wide(18.0));
    close(stem(keyed, 48), wide(27.0));
    // And as it comes in, where each piece is drawn on its own.
    close(stem("wght=900 reveal=1", 3), wide(27.0));
}

#[test]
fn a_title_that_sets_no_axis_draws_as_it_does() {
    gauge_text::fonts::add_source(&TestFont);
    let of = |text: &str, font: &str, set: &str| {
        frame(
            &clip(
                "title",
                &format!(r#"text="{text}" font="{font}" size=0.12 {set}"#),
            ),
            3,
        )
        .rgba
    };
    // At 0 an axis is left alone, and at its default it is where the font has it.
    let test = |set: &str| of("II I", TEST_FONT, set);
    assert_eq!(test(""), test("wght=0"));
    assert_eq!(test(""), test("wght=400 wdth=100"));
    assert_ne!(test(""), test("wght=900"));
    // A font without the axis takes no notice.
    assert_eq!(
        of(WORDS, "Inter", ""),
        of(WORDS, "Inter", "wght=900 wdth=75 slnt=-10")
    );
}

#[test]
fn a_titles_outline_goes_around_its_letters_and_under_them() {
    // White letters over blue, with a black edge or none, set all at once or coming in by
    // character and all in by frame 30.
    let drawn = |set: &str, at: i64| {
        frame(
            &format!(
                "    clip b1 gen=solid@1 at=0f dur=96f\n      set color=#2060c0\n  track V2 video\n{}",
                clip(
                    "title",
                    &format!("text=\"Outlined\" size=0.2 color=#ffffff {set}"),
                )
            ),
            at,
        )
    };
    let count = |frame: &Frame, wanted: fn([u8; 3]) -> bool| {
        (0..frame.height)
            .flat_map(|y| (0..frame.width).map(move |x| (x, y)))
            .filter(|(x, y)| wanted(pixel(frame, *x, *y)))
            .count()
    };
    let dark = |p: [u8; 3]| p.iter().all(|value| *value < 40);
    let white = |p: [u8; 3]| p.iter().all(|value| *value > 235);
    let edge = "outline=#000000 outline_width=0.02";
    let reveal = "reveal={0f:0 24f:1} from_y=0.2";
    for (how, at) in [("", 3), (reveal, 30)] {
        let (plain, edged) = (drawn(how, at), drawn(&format!("{how} {edge}"), at));
        assert_eq!(count(&plain, dark), 0, "{how}");
        assert!(count(&edged, dark) > 400, "{how}: {}", count(&edged, dark));
        // Under the letters, it hides none of them: but for a pixel or so of their edges, which
        // blend into black rather than blue, they are as white as they were.
        let (was, is) = (count(&plain, white), count(&edged, white));
        assert!(
            was > 400 && was.abs_diff(is) <= was / 100,
            "{how}: {is} of {was}"
        );
    }
}

/// The columns a frame has anything lit in, from the first to the last.
fn lit_span(frame: &Frame) -> u32 {
    let lit = |column: u32| (0..frame.height).any(|row| pixel(frame, column, row)[0] > 128);
    let first = (0..frame.width).find(|column| lit(*column));
    let last = (0..frame.width).rev().find(|column| lit(*column));
    first.zip(last).map_or(0, |(first, last)| last - first + 1)
}

#[test]
fn a_titles_features_change_what_its_font_draws() {
    let of = |text: &str, set: &str| {
        frame(
            &clip("title", &format!(r#"text="{text}" size=0.2 {set}"#)),
            3,
        )
    };
    // Inter's 1 is narrower than its 0, until figures are tabular.
    let (ones, zeros) = (lit_span(&of("1111", "")), lit_span(&of("0000", "")));
    assert!(ones + 20 < zeros, "{ones} against {zeros}");
    let (tabular, zeros) = (
        lit_span(&of("1111", "features=tnum")),
        lit_span(&of("0000", "features=tnum")),
    );
    assert!(
        tabular.abs_diff(zeros) < 6 && tabular > ones + 15,
        "{tabular} against {zeros}, from {ones}"
    );
    // A feature takes the font's other glyph, and one turned off undoes what the font does by itself.
    assert_ne!(of("0", "").rgba, of("0", "features=zero").rgba);
    assert_ne!(of("->", "").rgba, of("->", "features=-calt").rgba);
    // As it comes in, where each piece is drawn on its own.
    assert_eq!(
        of("0", "features=zero").rgba,
        of("0", "features=zero reveal=1").rgba
    );
    assert_ne!(
        of("0", "reveal=1").rgba,
        of("0", "features=zero reveal=1").rgba
    );
    // None named, or one the font has not, draws as it did.
    assert_eq!(of("Hello 0", "").rgba, of("Hello 0", r#"features="""#).rgba);
    assert_eq!(of("Hello 0", "").rgba, of("Hello 0", "features=smcp").rgba);
    assert_eq!(of("AV", "").rgba, of("AV", "features=+kern").rgba);
}

#[test]
fn a_title_comes_in_from_the_start_of_the_text() {
    let body = clip(
        "title",
        &format!(r#"text="{WORDS}" size=0.2 reveal={{0f:0 24f:1}}"#),
    );
    assert_eq!(lit(&frame(&body, 0)), 0, "nothing yet");
    let middle = WIDE / 2;
    let part = frame(&body, 10);
    let (left, right) = lit_either_side(&part, middle);
    assert!(left > 100 && right < left / 4, "{left} {right}");
    let (left, right) = lit_either_side(&frame(&body, 24), middle);
    assert!(left > 100 && right > 100, "{left} {right}");
}

#[test]
fn a_title_can_come_in_by_word() {
    // Each word waits until the one before has come in.
    let by_word = clip(
        "title",
        &format!(
            r#"text="{WORDS}" size=0.2 reveal=0.4 reveal_by=word reveal_soft=0.01 from_opacity=0"#
        ),
    );
    let (left, right) = lit_either_side(&frame(&by_word, 3), WIDE / 2);
    assert!(left > 100 && right == 0, "{left} {right}");
    let by_char = clip(
        "title",
        &format!(r#"text="{WORDS}" size=0.2 reveal=0.3 reveal_soft=0.01 from_opacity=0"#),
    );
    let (left, _) = lit_either_side(&frame(&by_char, 3), WIDE / 2);
    assert!(left > 100 && left < lit_either_side(&frame(&by_word, 3), WIDE / 2).0);
}

#[test]
fn a_title_comes_in_from_where_it_is_told() {
    let lifted = clip(
        "title",
        &format!(r#"text="{WORDS}" size=0.2 reveal=0 from_y=-0.3 from_opacity=1"#),
    );
    let found = frame(&lifted, 3);
    let rows: Vec<u32> = (0..TALL)
        .filter(|y| (0..WIDE).any(|x| pixel(&found, x, *y)[0] > 128))
        .collect();
    let rest = frame(&clip("title", &format!(r#"text="{WORDS}" size=0.2"#)), 3);
    let rest_rows: Vec<u32> = (0..TALL)
        .filter(|y| (0..WIDE).any(|x| pixel(&rest, x, *y)[0] > 128))
        .collect();
    assert_eq!(rows[0] + 54, rest_rows[0]);
}

#[test]
fn the_gpu_draws_them_as_the_cpu_does() {
    gauge_text::fonts::add_source(&TestFont);
    let scenes = [
        clip(
            "shape",
            "kind=star sides=5 width=0.6 height=0.6 stroke_width=0.02 stroke=#ff0000",
        ),
        clip("particles", "rate=100 life=1 spread=360 size=0.03"),
        clip("title", &format!(r#"text="{WORDS}" size=0.2 reveal=0.5"#)),
        clip(
            "title",
            &format!(r#"text="III I" font="{TEST_FONT}" size=0.3 wght={{0f:100 24f:900}} wdth=150"#),
        ),
        format!(
            "{}      fx kernel.fx@1 op=blur p0=4\n",
            clip("shape", "width=0.4 height=0.4 x=0.1 rotation=20")
        ),
        // Outlines, an offset, and a taper, with what follows them on the picture.
        format!(
            "{}      fx shape.outline@1 mode=subtract kind=ellipse width=0.3 height=0.3 x={{0f:0 24f:0.1}}\n      fx shape.outline@1 mode=add kind=star width=0.5 height=0.5 x=0.4 rotation={{0f:0 24f:90}}\n      fx kernel.fx@1 op=blur p0=2\n",
            clip(
                "shape",
                "kind=rect width=0.6 height=0.6 offset={0f:0 24f:0.03} stroke=#ff0000 stroke_width=0.02 taper_start=0.3 taper_end=0.2 trim_end={0f:0.5 24f:1}"
            )
        ),
    ];
    for scene in scenes {
        let cpu = frame_with(&scene, 12, Accel::Never);
        let auto = frame_with(&scene, 12, Accel::Always);
        let off = difference(&cpu, &auto);
        assert!(off <= 4, "{off} in {scene}");
    }
}

#[test]
fn the_compositor_keeps_moving_them_after_the_first_frame() {
    // One compositor, as playback has, drawing the same clip at new times.
    let body = clip("shape", "width={0f:0.1 24f:0.5} height=0.5");
    let project = parse_document(
        &format!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size={WIDE}x{TALL} audio=48000\n  track V1 video\n{body}"
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    let compositor = Compositor::new(&project, Catalog::builtin(), &ComposeOptions::default())
        .expect("composes");
    let first = compositor.frame(Rate::FPS_24.time_of(0), 1.0);
    let later = compositor.frame(Rate::FPS_24.time_of(24), 1.0);
    assert!(
        lit(&later) > lit(&first) * 4,
        "{} {}",
        lit(&first),
        lit(&later)
    );
}
