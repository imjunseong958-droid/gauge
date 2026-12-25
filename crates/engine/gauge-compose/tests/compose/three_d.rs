//! Clips in depth: where they land, what is in front, and how they are lit.

use gauge_compose::{Accel, ComposeOptions, Compositor, Frame, Pass};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Rate};

fn frame(body: &str, at: i64) -> Frame {
    let project = parse_document(
        &format!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n{body}"
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Auto,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
    .frame(Rate::FPS_24.time_of(at), 1.0)
}

fn pixel(frame: &Frame, x: u32, y: u32) -> [u8; 3] {
    let at = ((y * frame.width + x) * 4) as usize;
    [frame.rgba[at], frame.rgba[at + 1], frame.rgba[at + 2]]
}

/// A white square a quarter of the frame across, with what `set` says.
fn square(set: &str) -> String {
    format!("  track V1 video\n    clip c1 gen=solid@1 at=0f dur=24f\n      set color=#ffffff scale=0.25 {set}\n")
}

/// How many columns across the frame's middle row are lit.
fn width_of(frame: &Frame) -> u32 {
    (0..frame.width)
        .filter(|x| pixel(frame, *x, frame.height / 2)[0] > 128)
        .count() as u32
}

fn height_of(frame: &Frame) -> u32 {
    (0..frame.height)
        .filter(|y| pixel(frame, frame.width / 2, *y)[0] > 128)
        .count() as u32
}

#[test]
fn at_rest_a_clip_in_depth_looks_as_it_does_in_2d() {
    for set in [
        "",
        "x=0.2 y=-0.1",
        "rotation=30",
        "x=0.1 scale_x=2 rotation=-15 anchor_x=0.2",
    ] {
        let flat = frame(&square(set), 3);
        let deep = frame(&square(&format!("{set} three_d=true")), 3);
        let off: u64 = flat
            .rgba
            .iter()
            .zip(&deep.rgba)
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum();
        // Edges may differ as they are filtered; nothing else.
        let mean = off as f64 / flat.rgba.len() as f64;
        assert!(mean < 0.5, "{set}: {mean}");
    }
}

#[test]
fn turning_a_clip_narrows_it_and_tipping_it_shortens_it() {
    let at_rest = frame(&square("three_d=true"), 3);
    let (w, h) = (width_of(&at_rest), height_of(&at_rest));
    let turned = frame(&square("three_d=true rotate_y=60"), 3);
    assert!(
        (f64::from(width_of(&turned)) / f64::from(w) - 0.5).abs() < 0.03,
        "{w} to {}",
        width_of(&turned)
    );
    assert!(height_of(&turned).abs_diff(h) <= 1);
    let tipped = frame(&square("three_d=true rotate_x=60"), 3);
    assert!(
        (f64::from(height_of(&tipped)) / f64::from(h) - 0.5).abs() < 0.03,
        "{h} to {}",
        height_of(&tipped)
    );
    // Perspective: of a clip turned about its middle, the near side is taller than the far side.
    let edge = |x: u32| (0..180).filter(|y| pixel(&turned, x, *y)[0] > 128).count();
    let (mut left, mut right) = (320u32, 0u32);
    for x in 0..320 {
        if edge(x) > 0 {
            left = left.min(x);
            right = right.max(x);
        }
    }
    let (a, b) = (edge(left + 1), edge(right - 1));
    assert_ne!(a, b, "both sides {a} tall, so no perspective");
}

#[test]
fn what_is_nearer_covers_what_is_further_whichever_track_it_is_on() {
    let tracks = |top: &str, bottom: &str| {
        format!("  track V1 video\n    clip c1 gen=solid@1 at=0f dur=24f\n      set color=#ff0000 scale=0.5 three_d=true z={bottom}\n  track V2 video\n    clip c2 gen=solid@1 at=0f dur=24f\n      set color=#0000ff scale=0.5 three_d=true z={top}\n")
    };
    // The higher track is further away, so the lower one shows.
    assert_eq!(pixel(&frame(&tracks("1", "0"), 3), 160, 90), [255, 0, 0]);
    assert_eq!(pixel(&frame(&tracks("0", "1"), 3), 160, 90), [0, 0, 255]);
    // A flat clip between does not part them: it is over the nearer, which is under it, and the
    // further, over it, is behind the nearer still.
    let broken = "  track V1 video\n    clip c1 gen=solid@1 at=0f dur=24f\n      set color=#ff0000 scale=0.5 three_d=true z=0\n  track V2 video\n    clip f gen=solid@1 at=0f dur=24f\n      set color=#00ff00 scale=0.25\n  track V3 video\n    clip c2 gen=solid@1 at=0f dur=24f\n      set color=#0000ff scale=0.25 three_d=true z=5\n";
    assert_eq!(pixel(&frame(broken, 3), 160, 90), [0, 255, 0]);
    assert_eq!(pixel(&frame(broken, 3), 100, 90), [255, 0, 0]);
}

#[test]
fn moving_the_camera_shifts_near_things_more_than_far_things() {
    let scene = |camera: &str| {
        format!(
            "  track V1 video\n    clip far gen=solid@1 at=0f dur=24f\n      set color=#ff0000 scale=0.1 three_d=true z=2\n  track V2 video\n    clip near gen=solid@1 at=0f dur=24f\n      set color=#00ff00 scale=0.1 three_d=true y=0.3\n  track V3 video\n    clip cam gen=camera@1 at=0f dur=24f\n      set {camera}\n"
        )
    };
    let middle = |frame: &Frame, y: u32, channel: usize| {
        let lit: Vec<u32> = (0..frame.width)
            .filter(|x| pixel(frame, *x, y)[channel] > 128)
            .collect();
        f64::from(lit.iter().sum::<u32>()) / lit.len().max(1) as f64
    };
    let rest = frame(&scene("x=0"), 3);
    let moved = frame(&scene("x=0.1"), 3);
    let far_shift = middle(&rest, 90, 0) - middle(&moved, 90, 0);
    let near_shift = middle(&rest, 144, 1) - middle(&moved, 144, 1);
    assert!(
        (near_shift - 32.0).abs() < 1.5,
        "the plane z=0 moves as the camera does: {near_shift}"
    );
    assert!(
        far_shift > 5.0 && far_shift < near_shift * 0.6,
        "{far_shift} {near_shift}"
    );
    // Keyframes move it, and zooming in by field of view makes things larger.
    let zoomed = frame(&scene("fov=20"), 3);
    assert!(width_of(&zoomed) > width_of(&rest));
    let animated = frame(&scene("x={0f:0 24f:0.2}"), 12);
    let at_half = middle(&rest, 144, 1) - middle(&animated, 144, 1);
    assert!((at_half - 32.0).abs() < 1.5, "{at_half}");
}

#[test]
fn lights_fall_off_by_which_way_a_clip_faces_and_only_a_light_darkens() {
    let lit = |light: &str, turn: &str| {
        frame(
            &format!(
                "  track V1 video\n    clip c1 gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true {turn}\n  track V2 video\n    clip l gen=light@1 at=0f dur=24f\n      set {light}\n"
            ),
            3,
        )
    };
    let middle = |frame: &Frame| pixel(frame, 160, 90)[0];
    // A directional light straight on is all of it; turned 60°, half in light, which encodes brighter.
    let on = lit("kind=directional x=0 y=0 z=1", "");
    assert_eq!(middle(&on), 255);
    let turned = lit("kind=directional x=0 y=0 z=1", "rotate_y=60");
    let half = pixel(&turned, 160, 90)[0];
    assert!((180..=195).contains(&half), "{half}");
    // Ambient is the same either way.
    let ambient = lit("kind=ambient intensity=0.5", "rotate_y=60");
    assert!(
        (180..=195).contains(&middle(&ambient)),
        "{}",
        middle(&ambient)
    );
    // A point light near one side lights that side more.
    let side = lit("kind=point x=-0.45 y=0 z=-0.1", "");
    assert!(pixel(&side, 20, 90)[0] > pixel(&side, 300, 90)[0] + 40);
    // Colored light tints.
    let red = lit("kind=ambient color=#ff0000", "");
    assert_eq!(middle(&red), 255);
    assert_eq!(pixel(&red, 160, 90)[1], 0);
    // With no light showing, clips are as they are, and a clip not in depth takes no light.
    let flat = frame(
        "  track V1 video\n    clip c1 gen=solid@1 at=0f dur=24f\n      set color=#ffffff\n  track V2 video\n    clip l gen=light@1 at=0f dur=24f\n      set kind=ambient intensity=0\n",
        3,
    );
    assert_eq!(middle(&flat), 255);
}

#[test]
fn a_frame_keys_by_the_camera() {
    let project = |camera: &str| {
        parse_document(
            &format!("gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n{}  track V2 video\n    clip cam gen=camera@1 at=0f dur=24f\n      set {camera}\n", square("three_d=true")),
            Catalog::builtin(),
        )
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
    };
    let compositor = |camera: &str| {
        Compositor::new(
            &project(camera),
            Catalog::builtin(),
            &ComposeOptions {
                accel: Accel::Always,
                ..ComposeOptions::default()
            },
        )
        .expect("composes")
    };
    let at = Rate::FPS_24.time_of(3);
    assert_ne!(
        compositor("x=0").frame_key(at, 1.0),
        compositor("x=0.1").frame_key(at, 1.0)
    );
}

/// Two clips in depth over nothing: a red one, then a blue one.
fn crossing(red: &str, blue: &str) -> String {
    format!(
        "  track V1 video\n    clip r gen=solid@1 at=0f dur=24f\n      set color=#ff0000 three_d=true {red}\n  track V2 video\n    clip b gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true {blue}\n"
    )
}

/// Where along a line of pixels the colour goes from mostly one to mostly the other.
fn flips(colors: impl Iterator<Item = [u8; 3]>) -> Vec<u32> {
    let mut last = None;
    let mut found = Vec::new();
    for (place, [r, _, b]) in colors.enumerate() {
        if r < 128 && b < 128 {
            continue;
        }
        let red = r > b;
        if last.is_some_and(|last| last != red) {
            found.push(place as u32);
        }
        last = Some(red);
    }
    found
}

fn down_column(frame: &Frame, x: u32) -> Vec<u32> {
    flips((0..frame.height).map(|y| pixel(frame, x, y)))
}

#[test]
fn clips_turned_about_x_are_cut_along_a_row() {
    // Red is 18 pixels near and turned 45 degrees, its foot going back: it comes to z = 0 at
    // 18 / tan 45 = 18 pixels below its middle, so at y = 90 + 18, with red above that and blue below.
    let frame = frame(&crossing("scale=0.5 z=-0.1 rotate_x=45", "scale=0.5"), 0);
    assert_eq!(pixel(&frame, 160, 100), [255, 0, 0]);
    assert_eq!(pixel(&frame, 160, 116), [0, 0, 255]);
    let found = down_column(&frame, 160);
    assert!(found.iter().any(|y| y.abs_diff(108) <= 1), "{found:?}");
}

#[test]
fn three_clips_cross_in_the_order_of_each_pixel() {
    let frame = frame(
        &format!(
            "{}  track V3 video\n    clip g gen=solid@1 at=0f dur=24f\n      set color=#00ff00 three_d=true scale=0.5 z=0.3\n",
            crossing("scale=0.5 z=0.1 rotate_y=45", "scale=0.5"),
        ),
        0,
    );
    // Green is behind both of them wherever they are, whatever its track.
    assert_eq!(pixel(&frame, 170, 90), [0, 0, 255]);
    assert_eq!(pixel(&frame, 186, 90), [255, 0, 0]);
}

/// A floor tipped back 84 degrees, with a square 1.6 frame heights away standing over it. The
/// floor's middle is at `floor`, `y` and `z` in frame heights. Tipped so, the floor is 0.105 lower
/// for every frame height nearer (tan 6 degrees), so the middles (0.75, 4) and (1.065, 1) are of
/// one plane, which is 0.15 below the square's foot where the square is.
fn standing(floor: (&str, &str)) -> String {
    let (y, z) = floor;
    format!(
        "  track V1 video\n    clip floor gen=solid@1 at=0f dur=24f\n      set color=#00ff00 three_d=true rotate_x=-84 y={y} z={z} scale=16\n  track V2 video\n    clip box gen=solid@1 at=0f dur=24f\n      set color=#ff0000 three_d=true scale=0.3 y=0.7 z=1.6\n"
    )
}

/// The rows of column `x` that are red.
fn red_rows(frame: &Frame, x: u32) -> Vec<u32> {
    (0..frame.height)
        .filter(|y| {
            let [r, g, _] = pixel(frame, x, *y);
            r > 200 && g < 60
        })
        .collect()
}

#[test]
fn a_floor_whose_middle_is_nearer_does_not_draw_over_what_stands_on_it() {
    // With the floor's middle far off, it is behind the square by its middle as by every pixel,
    // and the two draw one after the other: all of the square shows.
    let far = red_rows(&frame(&standing(("0.75", "4")), 0), 160);
    assert!(far.len() > 20, "{far:?}");
    // The same plane with its middle nearer than the square: by their middles the floor is in
    // front. They do not cross, and the square is over the floor all the way: it shows as it did.
    let near = red_rows(&frame(&standing(("1.065", "1")), 0), 160);
    assert_eq!(near, far);
    // A floor that is truly higher than the square's foot hides what of the square is under it,
    // as it did: this one cuts the square 0.137 above its middle... so most of it is under.
    let sunk = red_rows(&frame(&standing(("0.75", "1")), 0), 160);
    assert!(!sunk.is_empty() && sunk.len() < far.len(), "{sunk:?}");
    assert_eq!(sunk.first(), far.first());
}

/// A wall filling the frame at z = 0, a small square in front of it, and a light. As `CASTER` has it,
/// the square is 32 by 18 pixels, from x = -80 to -48 about the middle of the frame and y = -9 to 9,
/// and 45 pixels nearer.
fn shadowed(square: &str, light: &str) -> String {
    format!(
        "  track V1 video\n    clip wall gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true\n  track V2 video\n    clip caster gen=solid@1 at=0f dur=24f\n      set color=#00ff00 three_d=true scale=0.1 {square}\n  track V3 video\n    clip sun gen=light@1 at=0f dur=24f\n      set {light}\n"
    )
}

const CASTER: &str = "x=-0.2 z=-0.25";

/// What a channel of a frame is in linear light, which is what lights add up in.
fn linear(value: u8) -> f64 {
    let encoded = f64::from(value) / 255.0;
    if encoded <= 0.04045 {
        encoded / 12.92
    } else {
        ((encoded + 0.055) / 1.055).powf(2.4)
    }
}

fn near(found: f64, wanted: f64) {
    assert!((found - wanted).abs() < 0.02, "{found} against {wanted}");
}

/// The light goes 160 across for every 180 back, so what is 45 pixels in front of the wall falls 40
/// to the right of where it is: from x = -40 to -8, or columns 120 to 152, and rows 81 to 99.
const SLANTED: &str = "kind=directional x=0.5 z=1 shadow=1";

#[test]
fn a_shadow_goes_when_what_casts_it_moves_away() {
    // Moved 0.1 of the frame's width to the right, so is its shadow, by 32 pixels, to columns 152
    // to 184. Where it was is lit now, past the square itself, which is at 101 to 140 from here.
    let moved = frame(&shadowed("x=-0.1 z=-0.25", SLANTED), 0);
    assert!(pixel(&moved, 146, 90)[0] > 120);
    assert!(pixel(&moved, 168, 90)[0] < 8);
    // Keyed right off the frame, and its shadow with it.
    let gone = shadowed("x={0f:-0.2 23f:3} z=-0.25", SLANTED);
    assert!(pixel(&frame(&gone, 0), 136, 90)[0] < 8);
    let last = frame(&gone, 23);
    assert!((0..320).all(|x| pixel(&last, x, 90)[0] > 120));
    // Past the light, it is in nobody's way. The light is 18 pixels from the wall, above x = -64: with
    // the square 45 from the wall it is lit, and with the square 9 from the wall, halfway to the
    // light, it is twice the size on the wall, from -96 to -32, and covers column 120 (x = -40).
    let light = "kind=point x=-0.2 y=0 z=-0.1 shadow=1";
    let past = frame(&shadowed(CASTER, light), 0);
    let lit = linear(pixel(&past, 120, 90)[0]);
    // 18 away over a distance of 30, so 0.6 of it.
    near(lit, 0.6);
    let between = frame(&shadowed("x=-0.2 z=-0.05", light), 0);
    assert!(
        pixel(&between, 120, 90)[0] < 8,
        "{:?}",
        pixel(&between, 120, 90)
    );
}

#[test]
fn only_what_is_opaque_casts() {
    // Half opaque, half a shadow.
    let lit = linear(pixel(&frame(&shadowed(CASTER, SLANTED), 0), 200, 90)[0]);
    let half = frame(&shadowed("x=-0.2 z=-0.25 opacity=0.5", SLANTED), 0);
    near(linear(pixel(&half, 136, 90)[0]), lit / 2.0);
    // A picture of an ellipse casts an ellipse. It is 160 by 90 pixels about the frame's middle, and
    // the light goes 640 across for every 180 back, so its shadow's middle is at 160 to the right.
    let masked = frame(
        "  track V1 video\n    clip wall gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true\n  track V2 video\n    clip caster gen=solid@1 at=0f dur=24f\n      set color=#00ff00 three_d=true scale=0.5 z=-0.25\n      mask k1 ellipse=0.5,0.5,0.5,0.5\n  track V3 video\n    clip sun gen=light@1 at=0f dur=24f\n      set kind=directional z=1 x=2 shadow=1\n",
        0,
    );
    let at = |x: i32, y: i32| pixel(&masked, (160 + x) as u32, (90 + y) as u32);
    // Inside the ellipse, 60 to the left of its middle.
    assert!(at(100, 0)[0] < 8, "{:?}", at(100, 0));
    // In the corner of its box, outside the ellipse.
    assert!(at(85, 40)[0] > 40, "{:?}", at(85, 40));
}

/// A wall at z = 0, and on it, nearer by `z` of the frame's height, a clip 160 by 90 pixels whose right
/// edge is at x = -60 about the frame's middle, or column 100, with a light.
fn edge(z: f64, light: &str) -> String {
    format!(
        "  track V1 video\n    clip wall gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true\n  track V2 video\n    clip caster gen=solid@1 at=0f dur=24f\n      set color=#00ff00 three_d=true scale=0.5 x=-0.4375 z=-{z}\n  track V3 video\n    clip sun gen=light@1 at=0f dur=24f\n      set {light}\n"
    )
}

/// How much of the light gets to each column of the frame's middle row, by what that row is with its
/// shadow and with none.
fn light_getting_there(z: f64, light: &str) -> Vec<f64> {
    let with = frame(&edge(z, &format!("{light} shadow=1")), 0);
    let without = frame(&edge(z, light), 0);
    (0..with.width)
        .map(|x| linear(pixel(&with, x, 90)[0]) / linear(pixel(&without, x, 90)[0]).max(1e-6))
        .collect()
}

/// From the last column where a caster's edge takes all of the light to the first where it takes none,
/// looking out from `around`, so as not to take in the wall behind the clip as it is seen.
fn penumbra(getting: &[f64], around: usize) -> (usize, usize) {
    let dark = (0..=around).rev().find(|x| getting[*x] < 0.01);
    let lit = (around..getting.len()).find(|x| getting[*x] > 0.99);
    (dark.expect("goes dark"), lit.expect("goes light"))
}

#[test]
fn a_point_lights_penumbra_is_as_wide_as_its_disc_says() {
    // The light is 135 pixels up, right over the edge, and 18 across: what is d from the wall has a
    // penumbra 18 d / (135 - d) wide about right below it.
    let light = "x=-0.1875 z=-0.75 size=0.1";
    let width = |z: f64| {
        let getting = light_getting_there(z, light);
        let (dark, lit) = penumbra(&getting, 100);
        let middle = (getting[99] + getting[100]) / 2.0;
        assert!((middle - 0.5).abs() < 0.05, "{z}: {middle}");
        (lit - dark) as f64
    };
    for (z, wanted) in [(0.25, 9.0), (0.5, 36.0)] {
        let found = width(z);
        assert!((found - wanted).abs() < 3.0, "{z}: {found}, not {wanted}");
    }
    // The further from the wall it is, the wider, and the nearer the less.
    let (near, middle, far) = (width(0.1), width(0.3), width(0.5));
    assert!(near < middle && middle < far, "{near} {middle} {far}");
}

#[test]
fn a_clip_with_holes_casts_a_soft_shadow_with_them() {
    // Lit from far to one side, so that its shadow falls clear of it: a clip whose left half a mask
    // takes away casts as a solid clip as wide as what is left, read through its alpha.
    let scene = |caster: &str| {
        format!(
            "  track V1 video\n    clip wall gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true\n  track V2 video\n    clip caster gen=solid@1 at=0f dur=24f\n      set color=#00ff00 three_d=true z=-0.25 {caster}\n  track V3 video\n    clip sun gen=light@1 at=0f dur=24f\n      set kind=directional x=0.7 z=1 size=20 shadow=1\n"
        )
    };
    let holed = frame(
        &scene("scale=0.5 x=-0.4375\n      mask m rect=0.5,0,1,1"),
        0,
    );
    let solid = frame(&scene("scale_x=0.25 scale_y=0.5 x=-0.3125"), 0);
    for x in 90..320 {
        let (a, b) = (
            linear(pixel(&holed, x, 90)[0]),
            linear(pixel(&solid, x, 90)[0]),
        );
        assert!((a - b).abs() < 0.03, "{x}: {a} {b}");
    }
    // That is a shadow, and only that.
    assert!(linear(pixel(&holed, 120, 90)[0]) < 0.01);
    assert!(linear(pixel(&holed, 200, 90)[0]) > 0.5);
}

#[test]
fn a_light_with_no_size_draws_as_it_did() {
    for (with, without) in [
        (
            "kind=directional x=0.5 z=1 shadow=1 size=0",
            "kind=directional x=0.5 z=1 shadow=1",
        ),
        (
            "x=-0.2 y=0 z=-0.5 shadow=1 intensity=2 size=0",
            "x=-0.2 y=0 z=-0.5 shadow=1 intensity=2",
        ),
        // With nothing to block, it does not matter how wide it is.
        (
            "kind=directional x=0.5 z=1 size=20",
            "kind=directional x=0.5 z=1",
        ),
        ("x=-0.2 z=-0.5 size=0.2", "x=-0.2 z=-0.5"),
        (
            "kind=ambient intensity=0.5 size=20",
            "kind=ambient intensity=0.5",
        ),
    ] {
        assert_eq!(
            frame(&shadowed(CASTER, with), 3).rgba,
            frame(&shadowed(CASTER, without), 3).rgba,
            "{with}"
        );
    }
}

#[test]
fn a_lights_size_animates() {
    let scene = edge(0.25, "kind=directional z=1 size={0f:0 23f:20} shadow=1");
    let hard = frame(&edge(0.25, "kind=directional z=1 shadow=1"), 0);
    assert_eq!(frame(&scene, 0).rgba, hard.rgba);
    let wider = frame(&scene, 23);
    assert_eq!(
        wider.rgba,
        frame(&edge(0.25, "kind=directional z=1 size=20 shadow=1"), 0).rgba
    );
    assert_ne!(wider.rgba, hard.rgba);
}

#[test]
fn what_two_clips_take_of_a_light_between_them_is_all_of_it() {
    // Side by side at z = -45 with the line between them at x = -60: from x = -20 on the wall, the
    // rays go up past x = -77 to -48 there, so each clip takes about half of them and together nearly
    // all, where a clip at a time would leave a quarter. Neither hides that part of the wall.
    let scene = |left: bool, right: bool, shadow: f64| {
        let mut body = String::from(
            "  track V1 video\n    clip wall gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true\n",
        );
        if left {
            body += "  track V2 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#00ff00 three_d=true scale=0.5 x=-0.4375 z=-0.25\n";
        }
        if right {
            body += "  track V3 video\n    clip b gen=solid@1 at=0f dur=24f\n      set color=#00ff00 three_d=true scale_x=0.0625 scale_y=0.5 x=-0.15625 z=-0.25\n";
        }
        body += &format!(
            "  track V4 video\n    clip sun gen=light@1 at=0f dur=24f\n      set kind=directional x=0.5 z=1 size=20 shadow={shadow}\n"
        );
        linear(pixel(&frame(&body, 0), 140, 90)[0])
    };
    let whole = scene(true, true, 0.0);
    assert!(whole > 0.5, "{whole}");
    let (left, right) = (
        scene(true, false, 1.0) / whole,
        scene(false, true, 1.0) / whole,
    );
    assert!(
        (left - 0.5).abs() < 0.05 && (right - 0.5).abs() < 0.05,
        "{left} {right}"
    );
    let both = scene(true, true, 1.0) / whole;
    assert!(both < 0.08, "{both}");
}

/// A square a quarter of the frame across, in depth, with a light.
fn deep(set: &str, light: &str) -> String {
    let light = if light.is_empty() {
        String::new()
    } else {
        format!("  track V2 video\n    clip sun gen=light@1 at=0f dur=24f\n      set {light}\n")
    };
    format!(
        "  track V1 video\n    clip solid gen=solid@1 at=0f dur=24f\n      set color=#ffffff scale=0.25 three_d=true {set}\n{light}"
    )
}

#[test]
fn a_clip_with_no_depth_draws_as_it_did() {
    for set in ["", "x=0.2 rotate_y=30"] {
        for light in ["", "kind=directional x=0.5 z=1"] {
            assert_eq!(
                frame(&deep(set, light), 3).rgba,
                frame(&deep(&format!("{set} depth=0"), light), 3).rgba,
                "{set} {light}"
            );
        }
    }
    // Not in depth, depth is nothing.
    let flat = "  track V1 video\n    clip c gen=solid@1 at=0f dur=24f\n      set color=#ffffff scale=0.25 depth=0.5\n";
    let plain = "  track V1 video\n    clip c gen=solid@1 at=0f dur=24f\n      set color=#ffffff scale=0.25\n";
    assert_eq!(frame(flat, 3).rgba, frame(plain, 3).rgba);
}

#[test]
fn a_solids_sides_take_the_light_by_the_way_they_face() {
    // Off to the left, its right side shows, which faces right.
    let set = "x=-0.25 depth=0.5";
    let front = 100;
    let side = 125;
    // A light straight on: all on its front and none on a side square to it.
    let on = frame(&deep(set, "kind=directional z=1"), 3);
    assert_eq!(pixel(&on, front, 90)[0], 255);
    assert!(pixel(&on, side, 90)[0] < 8, "{:?}", pixel(&on, side, 90));
    // Shining to the right, from the left, it lights neither what faces right nor what faces the viewer.
    let from_left = frame(&deep(set, "kind=directional x=1 z=0.001"), 3);
    assert!(
        pixel(&from_left, side, 90)[0] < 8,
        "{:?}",
        pixel(&from_left, side, 90)
    );
    assert!(
        pixel(&from_left, front, 90)[0] < 16,
        "{:?}",
        pixel(&from_left, front, 90)
    );
    // Shining to the left, from the right, it lights that side and hardly the front.
    let from_right = frame(&deep(set, "kind=directional x=-1 z=0.001"), 3);
    assert!(
        pixel(&from_right, side, 90)[0] > 200,
        "{:?}",
        pixel(&from_right, side, 90)
    );
    assert!(
        pixel(&from_right, front, 90)[0] < 16,
        "{:?}",
        pixel(&from_right, front, 90)
    );
    // A light behind a solid does not come through it, as one behind a flat clip does.
    let behind = frame(&deep(set, "kind=directional z=-1"), 3);
    assert!(
        pixel(&behind, front, 90)[0] < 8,
        "{:?}",
        pixel(&behind, front, 90)
    );
    let flat_behind = frame(&deep("x=-0.25", "kind=directional z=-1"), 3);
    assert_eq!(pixel(&flat_behind, front, 90)[0], 255);
    // Ambient light is the same on all of it.
    let ambient = frame(&deep(set, "kind=ambient intensity=0.5"), 3);
    assert_eq!(pixel(&ambient, front, 90), pixel(&ambient, side, 90));
}

#[test]
fn a_title_with_depth_is_lit_on_its_sides_and_keeps_its_holes() {
    let title = |depth: &str| {
        format!(
            "  track V1 video\n    clip words gen=title@1 at=0f dur=24f\n      set text=\"O\" size=0.8 color=#ffffff three_d=true {depth}\n  track V2 video\n    clip sun gen=light@1 at=0f dur=24f\n      set kind=directional x=-0.4 y=0.4 z=1\n"
        )
    };
    let flat = frame(&title(""), 3);
    let deep = frame(&title("depth=0.3"), 3);
    let lit = |frame: &Frame| {
        (0..frame.width * frame.height)
            .filter(|at| pixel(frame, at % frame.width, at / frame.width)[0] > 8)
            .count()
    };
    // More of it, where its sides show, and shades of them: the flat one has one level of light.
    assert!(
        lit(&deep) > lit(&flat) + 100,
        "{} {}",
        lit(&deep),
        lit(&flat)
    );
    let levels = |frame: &Frame| {
        let mut seen = std::collections::BTreeSet::new();
        for at in 0..frame.width * frame.height {
            seen.insert(pixel(frame, at % frame.width, at / frame.width)[0]);
        }
        seen.len()
    };
    assert!(levels(&deep) > levels(&flat) + 10);
    // Its middle is a hole, and the frame shows through it.
    assert_eq!(pixel(&deep, 160, 90)[0], 0, "{:?}", pixel(&deep, 160, 90));
    // Its alpha is whole where it shows and nothing where it does not.
    let at = |x: u32, y: u32| ((y * deep.width + x) * 4 + 3) as usize;
    assert_eq!(deep.rgba[at(160, 90)], 255);
}

#[test]
fn a_clips_depth_animates_and_is_in_the_frames_key() {
    let keyed = deep("x=-0.25 depth={0f:0 23f:0.5}", "");
    assert_eq!(frame(&keyed, 0).rgba, frame(&deep("x=-0.25", ""), 0).rgba);
    let end = frame(&keyed, 23);
    let edge = (0..320)
        .rev()
        .find(|x| pixel(&end, *x, 90)[0] > 128)
        .unwrap();
    assert!(edge.abs_diff(130) <= 1, "{edge}");
    let compositor = |set: &str| {
        let project = parse_document(
            &format!(
                "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n{}",
                deep(set, "")
            ),
            Catalog::builtin(),
        )
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
        Compositor::new(&project, Catalog::builtin(), &ComposeOptions::default()).expect("composes")
    };
    let at = Rate::FPS_24.time_of(3);
    assert_ne!(
        compositor("depth=0.1").frame_key(at, 1.0),
        compositor("depth=0.2").frame_key(at, 1.0)
    );
}

/// A clip turned with `set`, lit by an environment on a hidden track, whose clip is all white on its top
/// half and black below.
fn in_a_sky(set: &str, light: &str) -> String {
    format!(
        "  track V1 video\n    clip c gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true scale=0.5 {set}\n  track sky video enabled=false\n    clip s gen=solid@1 at=0f dur=24f\n      set color=#ffffff\n      mask top rect=0,0,1,0.5\n  track V3 video\n    clip sun gen=light@1 at=0f dur=24f\n      set kind=environment image=sky {light}\n"
    )
}

#[test]
fn an_environment_light_comes_from_where_its_picture_says() {
    // Lit in linear light, and the middle of the frame shows the clip.
    let at_middle = |document: &str| linear(pixel(&frame(document, 3), 160, 90)[0]);
    // Facing the camera, it sees as much sky as ground.
    near(at_middle(&in_a_sky("", "")), 0.5);
    // Tipped back, it faces up more, and tipped forward, down more, each by its turn.
    let up = at_middle(&in_a_sky("rotate_x=60", ""));
    let down = at_middle(&in_a_sky("rotate_x=-60", ""));
    assert!(up > 0.75 || down > 0.75, "{up} {down}");
    assert!(up < 0.25 || down < 0.25, "{up} {down}");
    assert!((up + down - 1.0).abs() < 0.05, "{up} {down}");
    // Its color and intensity go on top, and it adds to other lights.
    near(at_middle(&in_a_sky("", "intensity=0.5")), 0.25);
    let tinted = frame(&in_a_sky("", "color=#ff0000"), 3);
    near(linear(pixel(&tinted, 160, 90)[0]), 0.5);
    assert_eq!(pixel(&tinted, 160, 90)[1], 0);
    // With nothing on the track at that moment, it gives nothing.
    let gone = in_a_sky("", "").replace(
        "clip s gen=solid@1 at=0f dur=24f",
        "clip s gen=solid@1 at=20f dur=4f",
    );
    assert_eq!(pixel(&frame(&gone, 3), 160, 90)[0], 0);
    assert!(pixel(&frame(&gone, 22), 160, 90)[0] > 100);
    // And with no image it is ambient light.
    let plain = in_a_sky("", "").replace("image=sky ", "");
    assert_eq!(pixel(&frame(&plain, 3), 160, 90)[0], 255);
}

#[test]
fn a_solid_in_an_environment_is_lit_on_each_face_by_what_it_faces() {
    // Well below the middle of the frame, the camera looks down onto its top, which faces the sky. Its
    // near top edge is 63 pixels below the middle, and its far one, 90 pixels behind, 46.
    let body = |y: &str| in_a_sky(&format!("depth=0.5 y={y}"), "");
    let at = |frame: &Frame, y: u32| linear(pixel(frame, 160, y)[0]);
    let low = frame(&body("0.6"), 3);
    assert!(at(&low, 145) > 0.9, "{}", at(&low, 145));
    near(at(&low, 170), 0.5);
    // Well above it, the camera looks up at its underside, which faces the dark.
    let high = frame(&body("-0.6"), 3);
    assert!(at(&high, 35) < 0.1, "{}", at(&high, 35));
    near(at(&high, 10), 0.5);
}

#[test]
fn a_frame_lit_by_another_track_is_not_kept_by_a_key_that_cannot_see_it() {
    let project = parse_document(
        &format!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n{}",
            in_a_sky("", "")
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    let compositor = Compositor::new(&project, Catalog::builtin(), &ComposeOptions::default())
        .expect("composes");
    assert_eq!(compositor.frame_key(Rate::FPS_24.time_of(3), 1.0), None);
}

#[test]
fn a_shadow_falls_on_a_clip_that_is_cut() {
    // Crossing and in shadow at once: the wall is cut by a turned clip, and both still take shadows.
    let drawn = frame(
        &format!(
            "  track V1 video\n    clip wall gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true\n  track V2 video\n    clip turned gen=solid@1 at=0f dur=24f\n      set color=#ff0000 three_d=true scale=0.3 x=0.3 z=0.05 rotate_y=45\n  track V3 video\n    clip caster gen=solid@1 at=0f dur=24f\n      set color=#00ff00 three_d=true scale=0.1 x=-0.2 z=-0.25\n  track V4 video\n    clip sun gen=light@1 at=0f dur=24f\n      set {SLANTED}\n"
        ),
        0,
    );
    assert!(
        pixel(&drawn, 136, 90)[0] < 8,
        "{:?}",
        pixel(&drawn, 136, 90)
    );
    assert!(pixel(&drawn, 200, 150)[0] > 120);
}

/// A white square a quarter of the frame across at `z`, and a camera that focuses as `camera` says.
fn focused(z: f64, camera: &str) -> String {
    format!(
        "  track V1 video\n    clip c1 gen=solid@1 at=0f dur=24f\n      set color=#ffffff scale=0.25 three_d=true z={z}\n  track V2 video\n    clip cam gen=camera@1 at=0f dur=24f\n      set {camera}\n"
    )
}

/// How many pixels the left edge of what is in the middle of a row takes to come up: from where it
/// has 2% of what the middle has to where it has 98%, in linear light.
fn edge_width(frame: &Frame, y: u32) -> u32 {
    let row: Vec<f64> = (0..frame.width)
        .map(|x| linear(pixel(frame, x, y)[0]))
        .collect();
    let middle = row[frame.width as usize / 2];
    let first = row.iter().position(|value| *value > middle * 0.02).unwrap();
    let full = row.iter().position(|value| *value > middle * 0.98).unwrap();
    (full - first) as u32
}

#[test]
fn what_is_in_focus_goes_by_what_the_camera_says() {
    // Sharp at the z it names, soft at the z it does not, either way round.
    let at_half = "aperture=0.1 focus=0.5";
    assert!(edge_width(&frame(&focused(0.5, at_half), 3), 90) <= 1);
    assert!(edge_width(&frame(&focused(0.0, at_half), 3), 90) > 5);
    // It animates: a rack from one to the other.
    let rack = "aperture=0.1 focus={0f:0 23f:0.5}";
    assert!(edge_width(&frame(&focused(0.0, rack), 0), 90) <= 1);
    assert!(edge_width(&frame(&focused(0.0, rack), 23), 90) > 5);
    // So does how wide it goes.
    let opening = "aperture={0f:0 23f:0.2} focus=0.5";
    let (shut, open) = (
        edge_width(&frame(&focused(0.0, opening), 0), 90),
        edge_width(&frame(&focused(0.0, opening), 23), 90),
    );
    assert!(shut <= 1 && open > 8, "{shut} {open}");
    // Its focus goes with the camera's own place, as a clip's z does not: moving the camera along
    // leaves the same z in focus.
    let moved = "aperture=0.1 focus=0.5 z=-0.3";
    assert!(edge_width(&frame(&focused(0.5, moved), 3), 90) <= 1);
}

#[test]
fn a_turned_clip_goes_softer_along_its_length() {
    // Its right side goes back, its left comes forward, about a middle in focus.
    let frame = frame(
        "  track V1 video\n    clip c1 gen=solid@1 at=0f dur=24f\n      set color=#ffffff scale=0.5 three_d=true rotate_y=-60\n  track V2 video\n    clip cam gen=camera@1 at=0f dur=24f\n      set aperture=0.1\n",
        3,
    );
    // Top and bottom edges: how many rows each column takes to come up.
    let rise = |x: u32| {
        let column: Vec<f64> = (0..frame.height)
            .map(|y| linear(pixel(&frame, x, y)[0]))
            .collect();
        let most = column[frame.height as usize / 2];
        let first = column
            .iter()
            .position(|value| *value > most * 0.02)
            .unwrap();
        let full = column
            .iter()
            .position(|value| *value > most * 0.98)
            .unwrap();
        full - first
    };
    assert!(rise(160) <= 2, "{}", rise(160));
    assert!(rise(190) > rise(160), "{} {}", rise(190), rise(160));
    assert!(rise(130) > rise(160), "{} {}", rise(130), rise(160));
}

#[test]
fn a_blur_is_each_clips_own_over_what_is_behind_it() {
    // A soft clip in front lets what is behind it show through its edge; a sharp clip in front keeps
    // its edge against a soft one behind.
    let body = |near: f64, far: f64, focus: f64| {
        format!(
            "  track V1 video\n    clip far gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true z={far}\n  track V2 video\n    clip near gen=solid@1 at=0f dur=24f\n      set color=#ff0000 three_d=true scale=0.25 z={near}\n  track V3 video\n    clip cam gen=camera@1 at=0f dur=24f\n      set aperture=0.1 focus={focus}\n"
        )
    };
    let sharp_near = frame(&body(0.0, 1.0, 0.0), 3);
    let row: Vec<[u8; 3]> = (0..320).map(|x| pixel(&sharp_near, x, 90)).collect();
    let mixed = row.iter().filter(|[r, _, b]| *r > 30 && *b > 30).count();
    assert!(mixed <= 2, "{mixed}");
    let soft_near = frame(&body(0.0, 1.0, 1.0), 3);
    let row: Vec<[u8; 3]> = (0..320).map(|x| pixel(&soft_near, x, 90)).collect();
    let mixed = row.iter().filter(|[r, _, b]| *r > 30 && *b > 30).count();
    assert!(mixed > 6, "{mixed}");
}

#[test]
fn clips_that_cross_are_cut_and_blurred() {
    let drawn = frame(
        &format!(
            "{}  track V3 video\n    clip cam gen=camera@1 at=0f dur=24f\n      set aperture=0.05\n",
            crossing("scale=0.5 z=0.1 rotate_y=45", "scale=0.5")
        ),
        0,
    );
    // Well away from the line each side still shows; flat blue at z = 0 stays sharp.
    assert_eq!(pixel(&drawn, 150, 90), [0, 0, 255]);
    let right = pixel(&drawn, 195, 90);
    assert!(right[0] > 200, "{right:?}");
}

/// A square solid, looked at straight on, with a light.
fn beveled(set: &str, light: &str) -> String {
    deep(&format!("depth=0.4 {set}"), light)
}

#[test]
fn a_bevel_of_nothing_is_no_bevel_and_it_needs_a_depth() {
    let light = "kind=directional x=-0.4 y=0.3 z=1";
    assert_eq!(
        frame(&beveled("", light), 3).rgba,
        frame(&beveled("bevel=0", light), 3).rgba
    );
    // Without a depth there is nothing to cut.
    assert_eq!(
        frame(&deep("", light), 3).rgba,
        frame(&deep("bevel=0.1", light), 3).rgba
    );
    // Two bevels meet at half its depth, and no further.
    assert_eq!(
        frame(&beveled("bevel=0.2", light), 3).rgba,
        frame(&beveled("bevel=5", light), 3).rgba
    );
}

#[test]
fn a_title_keeps_its_holes_and_gains_shades_with_a_bevel() {
    let title = |set: &str| {
        format!(
            "  track V1 video\n    clip words gen=title@1 at=0f dur=24f\n      set text=\"O\" size=0.8 color=#ffffff three_d=true depth=0.2 {set}\n  track V2 video\n    clip sun gen=light@1 at=0f dur=24f\n      set kind=directional x=-0.5 y=0.4 z=1\n"
        )
    };
    let (plain, cut) = (frame(&title(""), 3), frame(&title("bevel=0.03"), 3));
    assert_ne!(plain.rgba, cut.rgba);
    assert_eq!(pixel(&cut, 160, 90)[0], 0);
    let levels = |frame: &Frame| {
        let mut seen = std::collections::BTreeSet::new();
        for at in 0..frame.width * frame.height {
            seen.insert(pixel(frame, at % frame.width, at / frame.width)[0]);
        }
        seen.len()
    };
    assert!(
        levels(&cut) > levels(&plain),
        "{} {}",
        levels(&cut),
        levels(&plain)
    );
}

#[test]
fn a_bevels_shadow_is_cut_at_its_faces_only() {
    let scene = |set: &str, light: &str| {
        format!(
            "  track V1 video\n    clip wall gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true z=0.6\n  track V2 video\n    clip s gen=solid@1 at=0f dur=24f\n      set color=#000000 three_d=true scale=0.3 {set}\n  track V3 video\n    clip sun gen=light@1 at=0f dur=24f\n      set {light}\n"
        )
    };
    let dark = |frame: &Frame| {
        (0..frame.width * frame.height)
            .filter(|at| pixel(frame, at % frame.width, at / frame.width)[0] < 128)
            .count() as f64
    };
    // Sideways, it runs across the planes through the solid, and those at the faces are smaller: less of
    // the shadow falls, and yet not so much less as a solid with no depth at all.
    let sideways = "kind=directional x=-1 z=1 shadow=1";
    let (plain, cut) = (
        frame(&scene("depth=0.4", sideways), 3),
        frame(&scene("depth=0.4 bevel=0.2", sideways), 3),
    );
    let flat = frame(&scene("depth=0", sideways), 3);
    assert_ne!(plain.rgba, cut.rgba);
    assert!(dark(&cut) < dark(&plain), "{} {}", dark(&cut), dark(&plain));
    assert!(dark(&cut) > dark(&flat), "{} {}", dark(&cut), dark(&flat));
    // Soft, the same frame comes every time.
    let soft = "kind=directional x=-1 z=1 shadow=1 size=6";
    assert_eq!(
        frame(&scene("depth=0.4 bevel=0.2", soft), 3).rgba,
        frame(&scene("depth=0.4 bevel=0.2", soft), 7).rgba
    );
}

#[test]
fn a_round_bevel_turns_across_its_width() {
    let front = "kind=directional z=1";
    let round = frame(&beveled("bevel=0.1 bevel_profile=round", front), 3);
    let flat = frame(&beveled("bevel=0.1", front), 3);
    let row = |square: &Frame| {
        (0..320)
            .map(|x| linear(pixel(square, x, 90)[0]))
            .collect::<Vec<_>>()
    };
    let (curved, cut) = (row(&round), row(&flat));
    let lit: Vec<usize> = (0..320).filter(|x| curved[*x] > 0.02).collect();
    let (left, right) = (lit[0], lit[lit.len() - 1]);
    // Its face takes all of a light from straight in front, and it takes less toward the outline.
    near(curved[(left + right) / 2], 1.0);
    let band: Vec<f64> = (left..(left + right) / 2)
        .map(|x| curved[x])
        .take_while(|value| *value < 0.995)
        .collect();
    assert!(band.len() >= 10, "{band:?}");
    // The cosine of the way it faces, turning without a step, where a flat cut has one value throughout.
    for pair in band.windows(2) {
        assert!(pair[1] + 0.02 >= pair[0], "{band:?}");
        assert!(pair[1] - pair[0] < 0.35, "{band:?}");
    }
    assert!(band[1] < 0.5, "{band:?}");
    assert!(*band.last().expect("a band") > 0.9, "{band:?}");
    let spread = |values: &[f64]| {
        values.iter().copied().fold(f64::MIN, f64::max)
            - values.iter().copied().fold(f64::MAX, f64::min)
    };
    let cut_band: Vec<f64> = (left + 2..left + 10).map(|x| cut[x]).collect();
    assert!(spread(&cut_band) < 0.02, "{cut_band:?}");
    assert!(spread(&band) > 0.5, "{band:?}");
    // At a quarter of a circle, what lies a third of the way in faces as the circle says.
    let wanted = |share: f64| (1.0 - (1.0 - share) * (1.0 - share)).sqrt();
    let third = band[band.len() / 3];
    assert!(
        (third - wanted(1.0 / 3.0)).abs() < 0.12,
        "{third} of {}",
        wanted(1.0 / 3.0)
    );
    // A light from the left falls on its left side and turns away toward its face.
    let side = frame(
        &beveled("bevel=0.1 bevel_profile=round", "kind=directional x=1 z=0"),
        3,
    );
    let side = row(&side);
    assert!(side[left + 2] > 0.5, "{}", side[left + 2]);
    assert!(side[left + 20] < side[left + 2], "{}", side[left + 20]);
    assert!(side[right - 2] < 0.02, "{}", side[right - 2]);
}

#[test]
fn a_flat_profile_is_what_a_bevel_always_was_and_a_round_one_is_another() {
    let light = "kind=directional x=-0.4 y=0.3 z=1 shadow=1";
    let flat = frame(&beveled("bevel=0.1 bevel_profile=flat", light), 3);
    assert_eq!(flat.rgba, frame(&beveled("bevel=0.1", light), 3).rgba);
    assert_ne!(
        flat.rgba,
        frame(&beveled("bevel=0.1 bevel_profile=round", light), 3).rgba
    );
    // With no bevel, or no depth, it has nothing to shape.
    assert_eq!(
        frame(&beveled("bevel_profile=round", light), 3).rgba,
        frame(&beveled("", light), 3).rgba
    );
}

/// How many pixels a bevel takes from the outline to the face, across the middle and down it.
fn bevel_bands(set: &str) -> (usize, usize) {
    let document = format!(
        "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=640x360 audio=48000\n  track V1 video\n    clip t gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true depth=0.3 bevel=0.05 {set}\n  track V2 video\n    clip l gen=light@1 at=0f dur=24f\n      set kind=directional z=1\n  track V3 video\n    clip k gen=camera@1 at=0f dur=24f\n      set fov=4 z=-12.9\n"
    );
    let project = parse_document(&document, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    let drawn = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            keep_frames: false,
            frame_folder: None,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
    .frame(Rate::FPS_24.time_of(3), 1.0);
    let (w, h) = (drawn.width, drawn.height);
    let band = |line: Vec<u8>| {
        let start = line.iter().position(|value| *value > 8).expect("it shows");
        line[start..]
            .iter()
            .position(|value| *value >= 250)
            .expect("it has a face")
    };
    (
        band((0..w).map(|x| pixel(&drawn, x, h / 2)[0]).collect()),
        band((0..h).map(|y| pixel(&drawn, w / 2, y)[0]).collect()),
    )
}

/// A bevel goes by the world, so a clip scaled unevenly has it as wide across as it has it down, 18
/// pixels here, through a long lens from far back, which takes nothing off for perspective. It used to go by the mean of
/// its two scales, which at 2 to 0.5 came to 30 pixels and 9.
#[test]
fn a_clip_scaled_unevenly_has_a_bevel_as_wide_on_each_side() {
    let (across, down) = bevel_bands("scale=0.4");
    for profile in ["flat", "round"] {
        for (wide, tall) in [(0.64, 0.32), (0.8, 0.2), (0.2, 0.6), (0.3, 0.9)] {
            let (x, y) = bevel_bands(&format!(
                "scale_x={wide} scale_y={tall} bevel_profile={profile}"
            ));
            assert!(
                x.abs_diff(y) <= 3,
                "{profile} at {wide} by {tall}: {x} across and {y} down"
            );
            assert!(
                (12..=20).contains(&x) && (12..=20).contains(&y),
                "{profile} at {wide} by {tall}: {x} across and {y} down"
            );
        }
    }
    assert!(across.abs_diff(down) <= 3, "{across} and {down}");
}

/// A generator a second long on track `track`, with what `set` says.
fn generator(track: u32, id: &str, generator: &str, set: &str) -> String {
    format!(
        "  track V{track} video\n    clip {id} gen={generator}@1 at=0f dur=24f\n      set {set}\n"
    )
}

/// The columns of row `y` that are lit, by its red, green, or blue.
fn lit_columns(frame: &Frame, y: u32) -> Vec<u32> {
    (0..frame.width)
        .filter(|x| pixel(frame, *x, y).iter().any(|channel| *channel > 128))
        .collect()
}

/// Two frame heights back, the default camera sees 1.374 / 3.374 of what is at `z=0`: the frame,
/// 320 pixels across, is 130 there about the middle, from 95 to 225.
const TWO_BACK: f64 = 0.407_18;

#[test]
fn a_generator_in_depth_draws_all_of_itself_and_not_the_frame_it_is_drawn_on() {
    // A bar three frame heights across, 540 pixels, two back: 220 across, from 50 to 270. Its own
    // frame cut it at 95 and 225.
    let bar = generator(
        1,
        "bar",
        "shape",
        "width=3 height=0.3 fill=#ff0000 three_d=true z=2",
    );
    let row = lit_columns(&frame(&bar, 0), 90);
    let wide = 540.0 * TWO_BACK;
    let (first, last) = (row[0], *row.last().unwrap());
    let (left, right) = (160.0 - wide / 2.0, 160.0 + wide / 2.0);
    let edge = |found: u32, wanted: f64| (f64::from(found) - wanted).abs() <= 1.5;
    assert!(
        edge(first, left) && edge(last + 1, right),
        "{first} to {last}"
    );
    assert_eq!(row.len() as u32, last - first + 1, "{row:?}");
    // A line of a title wider than the frame, the same way back: past where its frame was on
    // either side.
    let title = generator(
        1,
        "words",
        "title",
        "text=\"A very long title line that is wider than the frame\" size=0.12 three_d=true z=2",
    );
    let drawn = frame(&title, 0);
    let columns: Vec<u32> = (80..100).flat_map(|y| lit_columns(&drawn, y)).collect();
    let (least, most) = (columns.iter().min().unwrap(), columns.iter().max().unwrap());
    assert!(*least < 90 && *most > 230, "{least} to {most}");
}

#[test]
fn a_floor_made_of_a_shape_reaches_as_far_as_its_numbers_say() {
    let floor = |set: &str| {
        generator(
            1,
            "floor",
            "shape",
            &format!("fill=#0000ff three_d=true rotate_x=90 {set}"),
        )
    };
    let blue = |frame: &Frame, x: u32, y: u32| {
        let [r, g, b] = pixel(frame, x, y);
        r < 30 && g < 30 && b > 200
    };
    // Six frame heights across and eight long, its middle three back and 0.35 down. Its frame's
    // own picture of it was 1.78 across and 1 long, and came no nearer the bottom of the frame than
    // 22 pixels under its middle. The near end of the floor is under the camera: all of it reaches
    // to the bottom of the frame and past its sides.
    let drawn = frame(&floor("width=6 height=8 y=0.35 z=3"), 0);
    for y in [120, 150, 179] {
        assert!(
            (0..320).all(|x| blue(&drawn, x, y)),
            "row {y}: {:?}",
            lit_columns(&drawn, y)
        );
    }
    // Above the horizon there is none of it.
    assert!((0..320).all(|x| !blue(&drawn, x, 60)));
    // One sixty across and sixty long, under a camera looking down: there is no edge of it to see.
    let camera = generator(2, "cam", "camera", "tilt=-30");
    let drawn = frame(
        &[floor("width=60 height=60 y=0.35 z=3"), camera].concat(),
        0,
    );
    for y in 0..180 {
        assert!(
            (0..320).all(|x| blue(&drawn, x, y)),
            "row {y}: {:?}",
            lit_columns(&drawn, y)
        );
    }
}

#[test]
fn what_cuts_a_generator_in_depth_cuts_it_where_it_is_on_its_frame() {
    let bar = |more: &str| {
        let set = format!("width=3 height=0.3 fill=#ff0000 three_d=true z=2\n{more}");
        frame(&generator(1, "bar", "shape", &set), 0)
    };
    let span = |frame: &Frame| {
        let row = lit_columns(frame, 90);
        (row[0], *row.last().unwrap())
    };
    let near = |(first, last): (u32, u32), (left, right): (f64, f64)| {
        let edge = |found: u32, wanted: f64| (f64::from(found) - wanted).abs() <= 1.5;
        assert!(
            edge(first, left) && edge(last + 1, right),
            "{first} to {last}, not {left} to {right}"
        );
    };
    // A mask that keeps the left half of its frame keeps that and none of what is past it: from the
    // frame's left edge, 95, to its middle.
    near(
        span(&bar("      mask k1 rect=0,0,0.5,1")),
        (160.0 - 160.0 * TWO_BACK, 160.0),
    );
    // A crop cuts it at the middle of its frame and leaves what is past the other side, and what is
    // left is put where the crop puts it, the middle of what was left of the frame moved to the
    // middle: from 80 left of that to 270 right of the cut, 80 left of the middle.
    let cut = span(&bar("      set crop_l=0.5"));
    near(
        cut,
        (160.0 - 80.0 * TWO_BACK, 160.0 + (270.0 - 80.0) * TWO_BACK),
    );
}

/// A scene a model films of, `s1`: a backdrop out of depth, a sign in depth, and a car before the
/// sign's right half, as `car` says it. The model films the backdrop and the car. `s2` is the
/// scene laid over a take, which is green all over.
fn filmed_scene(car: &str) -> gauge_model::Project {
    parse_document(
        &format!(
            concat!(
                "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n",
                "  track V1 video\n    clip back gen=solid@1 at=0f dur=24f\n",
                "      set color=#0000ff filmed=true\n",
                "  track V2 video\n    clip sign gen=solid@1 at=0f dur=24f\n",
                "      set color=#ffff00 three_d=true z=1 scale=0.5\n",
                "  track V3 video\n    clip car {car}\n",
                "sequence s2 rate=24 size=320x180 audio=48000\n",
                "  track V1 video\n    clip take gen=solid@1 at=0f dur=24f\n      set color=#00ff00\n",
                "  track V2 video\n    clip world seq=s1 src=0f at=0f dur=24f\n",
            ),
            car = car
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project
}

/// The car as a flat clip in depth, drawn after the sign, and as a mesh, drawn with it pixel by
/// pixel.
const FILMED_CARS: [&str; 2] = [
    "gen=solid@1 at=0f dur=24f\n      set color=#ff0000 filmed=true three_d=true x=0.12 scale=0.2",
    "gen=mesh@1 at=0f dur=24f\n      set color=#ff0000 filmed=true x=0.12 kind=box width=0.2 height=0.2 length=0.1",
];

#[test]
fn what_a_model_films_leaves_its_take_to_show_where_its_scene_is_laid_over_it() {
    const BLUE: [u8; 3] = [0, 0, 255];
    const YELLOW: [u8; 3] = [255, 255, 0];
    const RED: [u8; 3] = [255, 0, 0];
    const GREEN: [u8; 3] = [0, 255, 0];
    // The backdrop alone, the sign alone, the car before the sign, and the car past the sign.
    let (back, sign, before, past) = ((20, 20), (130, 90), (190, 90), (212, 90));
    for car in FILMED_CARS {
        let project = filmed_scene(car);
        let drawn = |sequence: &str| {
            Compositor::new(
                &project,
                Catalog::builtin(),
                &ComposeOptions {
                    sequence: Some(sequence.to_owned()),
                    ..ComposeOptions::default()
                },
            )
            .expect("composes")
            .frame(Rate::FPS_24.time_of(3), 1.0)
        };
        let at = |frame: &Frame, (x, y): (u32, u32)| pixel(frame, x, y);
        // The scene's own sequence shows every clip, filmed or not.
        let scene = drawn("s1");
        assert_eq!(at(&scene, back), BLUE, "{car}");
        assert_eq!(at(&scene, sign), YELLOW, "{car}");
        assert_eq!(at(&scene, before), RED, "{car}");
        assert_eq!(at(&scene, past), RED, "{car}");
        // Over its take, what a model films is the take's, and the sign is Gauge's own, cut
        // where the car stands before it.
        let over = drawn("s2");
        assert_eq!(at(&over, back), GREEN, "{car}");
        assert_eq!(at(&over, sign), YELLOW, "{car}");
        assert_eq!(at(&over, before), GREEN, "{car}");
        assert_eq!(at(&over, past), GREEN, "{car}");
    }
}

/// A clip `a` and then a clip `b`, solids with what their `set` says, with the transition `fx`
/// across their cut from frame 18 to 30, in a scene laid over a green take: the frame `at`.
fn over_take(fx: &str, at: i64, a: &str, b: &str) -> Frame {
    let project = parse_document(
        &format!(
            concat!(
                "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n",
                "  track V1 video\n    clip a gen=solid@1 at=0f dur=24f\n      set {a}\n",
                "    clip b gen=solid@1 at=24f dur=24f\n      set {b}\n",
                "    transition x1 from=a to=b fx={fx} dur=12f\n",
                "sequence s2 rate=24 size=320x180 audio=48000\n",
                "  track V1 video\n    clip take gen=solid@1 at=0f dur=48f\n      set color=#00ff00\n",
                "  track V2 video\n    clip world seq=s1 src=0f at=0f dur=48f\n",
            ),
            a = a,
            b = b,
            fx = fx
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            sequence: Some("s2".to_owned()),
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
    .frame(Rate::FPS_24.time_of(at), 1.0)
}

#[test]
fn a_transition_leaves_clear_the_side_of_it_a_model_films() {
    const BLUE: [u8; 3] = [0, 0, 255];
    const RED: [u8; 3] = [255, 0, 0];
    const GREEN: [u8; 3] = [0, 255, 0];
    // A red clip and then a blue one, with the transition `fx` across their cut from frame 18
    // to 30, in a scene laid over a green take: the frame `at`.
    let over = |fx: &str, at: i64, red: &str, blue: &str| {
        over_take(
            fx,
            at,
            &format!("color=#ff0000{red}"),
            &format!("color=#0000ff{blue}"),
        )
    };
    let filmed = " filmed=true";
    // A horizontal wipe, halfway: the blue has come in over the left half and the red is going out
    // over the right. What a model films of the two is the take's, and the other is drawn.
    let halves = |red: &str, blue: &str| {
        let frame = over(
            "kernel.transition@1 stdlib=\"transition.wipe\" p0=0 p1=0.002",
            24,
            red,
            blue,
        );
        (pixel(&frame, 80, 90), pixel(&frame, 240, 90))
    };
    assert_eq!(halves("", ""), (BLUE, RED));
    assert_eq!(halves(filmed, ""), (BLUE, GREEN));
    assert_eq!(halves("", filmed), (GREEN, RED));
    assert_eq!(halves(filmed, filmed), (GREEN, GREEN));
    // An iris opens the blue from the center, so early on the red is still at the corners:
    // whichever lies over the other, each is whose it is.
    let corner = |red: &str, blue: &str| {
        pixel(
            &over(
                "kernel.transition@1 stdlib=\"transition.iris_reveal\" p0=0.005",
                19,
                red,
                blue,
            ),
            5,
            5,
        )
    };
    assert_eq!(corner("", ""), RED);
    assert_eq!(corner(filmed, ""), GREEN);
    assert_eq!(corner("", filmed), RED);
    // A dissolve halfway from the red Gauge draws to what a model films: half the red and half the
    // take, as the same dissolve of the red and a green clip is.
    let middle = |fx: &str, blue: &str| pixel(&over(fx, 24, "", blue), 160, 90);
    let half = middle("kernel.transition@1 stdlib=\"transition.dissolve\"", filmed);
    assert!(
        half[0].abs_diff(188) <= 3 && half[1].abs_diff(188) <= 3 && half[2] <= 3,
        "{half:?}"
    );
}

#[test]
fn a_transition_with_a_filmed_side_matches_replacing_that_side_with_the_take() {
    const RED: &str = "color=#ff0000";
    const BLUE: &str = "color=#0000ff";
    const FILMED: &str = " filmed=true";
    let clips = |filmed_a: bool| {
        let filmed = |is: bool| if is { FILMED } else { "" };
        (
            format!("{RED}{}", filmed(filmed_a)),
            format!("{BLUE}{}", filmed(!filmed_a)),
        )
    };
    let apart = |x: &Frame, y: &Frame| {
        x.rgba
            .iter()
            .zip(&y.rgba)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0)
    };
    for (fx, at, filmed_a) in [
        (
            "kernel.transition@1 stdlib=\"transition.dissolve\"",
            24,
            true,
        ),
        (
            "kernel.transition@1 stdlib=\"transition.dissolve\"",
            24,
            false,
        ),
        (
            "kernel.transition@1 stdlib=\"transition.wipe\" p0=0 p1=0.04",
            24,
            true,
        ),
        (
            "kernel.transition@1 stdlib=\"transition.wipe\" p0=0 p1=0.04",
            24,
            false,
        ),
        (
            "kernel.transition@1 stdlib=\"transition.iris_reveal\" p0=0.08",
            24,
            true,
        ),
        (
            "kernel.transition@1 stdlib=\"transition.iris_reveal\" p0=0.08",
            24,
            false,
        ),
        (
            "kernel.transition@1 stdlib=\"transition.radial_wave\"",
            24,
            true,
        ),
        (
            "kernel.transition@1 stdlib=\"transition.radial_wave\"",
            24,
            false,
        ),
    ] {
        let (a, b) = clips(filmed_a);
        let (green_a, green_b) = match filmed_a {
            true => ("color=#00ff00".to_owned(), b.clone()),
            false => (a.clone(), "color=#00ff00".to_owned()),
        };
        let off = apart(
            &over_take(fx, at, &a, &b),
            &over_take(fx, at, &green_a, &green_b),
        );
        assert!(
            off <= 2,
            "{fx} at {at}, red filmed {filmed_a}: off by {off}"
        );
    }
}

#[test]
fn rigid_body_mesh_falls_bounces_on_static_floor_and_random_seek_is_bit_identical() {
    let doc = |vel_x: f64| {
        format!(
            "gauge 1\nproject name=\"sim3d\"\nsequence s1 rate=24 size=320x180 audio=48000\n\
             \x20\x20track V1 video\n\
             \x20\x20\x20\x20clip floor gen=solid@1 at=0f dur=48f\n\
             \x20\x20\x20\x20\x20\x20set color=#445566 three_d=true y=0.3 rotate_x=90 physics=static restitution=0.8\n\
             \x20\x20track V2 video\n\
             \x20\x20\x20\x20clip ball gen=mesh@1 at=0f dur=48f\n\
             \x20\x20\x20\x20\x20\x20set kind=sphere width=0.16 height=0.16 length=0.16 color=#ff8822 y=-0.3 physics=dynamic world_gravity=3.2 restitution=0.8 vel_x={vel_x}\n\
             \x20\x20track V3 video\n\
             \x20\x20\x20\x20clip sun gen=light@1 at=0f dur=48f\n\
             \x20\x20\x20\x20\x20\x20set kind=directional x=-0.4 y=-0.5 z=1\n"
        )
    };
    let project = gauge_lang::parse_document(&doc(0.2), Catalog::builtin())
        .unwrap_or_else(|e| panic!("{e:?}"))
        .project;
    let comp = Compositor::new(&project, Catalog::builtin(), &ComposeOptions::default()).unwrap();

    // Measure the ball's vertical center across 48 frames via `in_depth`.
    let ball_y = |f: i64| -> (f64, f64) {
        let world = comp.in_depth(Rate::FPS_24.time_of(f));
        let ball = world.clips.iter().find(|c| c.clip == "ball").expect("ball");
        let min_y = ball
            .corners
            .iter()
            .map(|c| c[1])
            .fold(f64::INFINITY, f64::min);
        let max_y = ball
            .corners
            .iter()
            .map(|c| c[1])
            .fold(f64::NEG_INFINITY, f64::max);
        ((min_y + max_y) * 0.5, max_y)
    };
    let (y0, _) = ball_y(0);
    assert!(
        (y0 - (-0.3)).abs() < 1e-3,
        "ball must start at y=-0.3, got {y0}"
    );

    let mut lowest_center = y0;
    let mut rebounded = false;
    let mut prev = y0;
    for f in 1..48 {
        let (cy, max_y) = ball_y(f);
        assert!(
            max_y <= 0.3 + 2e-3,
            "frame {f}: ball penetrated floor y=0.3 (max_y={max_y})"
        );
        if cy > lowest_center {
            lowest_center = cy;
        } else if lowest_center > 0.15 && cy < prev - 1e-3 {
            rebounded = true;
        }
        prev = cy;
    }
    assert!(
        lowest_center > 0.18,
        "ball must fall toward floor: lowest={lowest_center}"
    );
    assert!(rebounded, "ball must bounce back upward off static floor");

    // Out-of-order scrubbing through Compositor::frame must be bit-identical.
    let late_a = comp.frame(Rate::FPS_24.time_of(30), 1.0);
    let _early = comp.frame(Rate::FPS_24.time_of(6), 1.0);
    let late_b = comp.frame(Rate::FPS_24.time_of(30), 1.0);
    assert_eq!(
        late_a.rgba, late_b.rgba,
        "random-seek 3D physics frame must be bit-identical"
    );

    // Changing initial velocity must invalidate the frame cache key.
    let project2 = gauge_lang::parse_document(&doc(0.6), Catalog::builtin())
        .unwrap_or_else(|e| panic!("{e:?}"))
        .project;
    let comp2 = Compositor::new(&project2, Catalog::builtin(), &ComposeOptions::default()).unwrap();
    assert_ne!(
        comp.frame_key(Rate::FPS_24.time_of(20), 1.0),
        comp2.frame_key(Rate::FPS_24.time_of(20), 1.0),
        "changing physics vel_x must change frame_key"
    );
}

#[test]
fn cloth_sheet_drapes_renders_on_gpu_random_seeks_bit_identical_and_composes_with_surface_kernel() {
    let build_doc = |mesh_kind: &str, cloth_props: &str, extra_fx: &str| {
        format!(
            "gauge 1\nproject name=\"cloth_sim\"\nsequence s1 rate=24 size=256x144 audio=48000\n\
             \x20\x20track V1 video\n\
             \x20\x20\x20\x20clip banner gen=mesh@1 at=0f dur=36f\n\
             \x20\x20\x20\x20\x20\x20set kind={mesh_kind} width=0.65 height=0.45 length=0.15 color=#e05533 z=0.25 physics=cloth {cloth_props}\n\
             {extra_fx}\
             \x20\x20track V2 video\n\
             \x20\x20\x20\x20clip sun gen=light@1 at=0f dur=36f\n\
             \x20\x20\x20\x20\x20\x20set kind=directional x=-0.4 y=-0.4 z=0.9 intensity=1.3\n\
             \x20\x20track V3 video\n\
             \x20\x20\x20\x20clip cam gen=camera@1 at=0f dur=36f\n\
             \x20\x20\x20\x20\x20\x20set fov=40\n"
        )
    };
    let base_props =
        "cloth_pin=corners stretch=10 bending=0.002 world_gravity=2.5 wind_z=1.8 linear_drag=0.4";
    let base_doc = build_doc("grid", base_props, "");
    let project = gauge_lang::parse_document(&base_doc, Catalog::builtin())
        .unwrap_or_else(|e| panic!("{e:?}"))
        .project;
    let cpu_comp =
        Compositor::new(&project, Catalog::builtin(), &ComposeOptions::default()).unwrap();

    let t0 = Rate::FPS_24.time_of(0);
    let t4 = Rate::FPS_24.time_of(4);
    let t18 = Rate::FPS_24.time_of(18);

    // 1. Cloth must visibly deform between rest (t=0f) and draped/billowed frame (t=18f).
    let f0 = cpu_comp.frame(t0, 1.0);
    let f18_a = cpu_comp.frame(t18, 1.0);
    let changed_px = f0
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(f18_a.rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            (i32::from(a[0]) - i32::from(b[0])).abs()
                + (i32::from(a[1]) - i32::from(b[1])).abs()
                + (i32::from(a[2]) - i32::from(b[2])).abs()
                > 8
        })
        .count();
    assert!(
        changed_px > 500,
        "draping cloth must visibly change rendered pixels between t=0f and t=18f (changed={changed_px})"
    );

    // 2. Random-access seeking must be bit-identical.
    let _f4 = cpu_comp.frame(t4, 1.0);
    let f18_b = cpu_comp.frame(t18, 1.0);
    assert_eq!(
        f18_a.rgba, f18_b.rgba,
        "random-seek cloth frame must be bit-identical"
    );

    // 3. Changing any cloth simulation parameter must invalidate frame_key.
    for variant in [
        "cloth_pin=top stretch=10 bending=0.002 world_gravity=2.5 wind_z=1.8 linear_drag=0.4",
        "cloth_pin=corners stretch=40 bending=0.002 world_gravity=2.5 wind_z=1.8 linear_drag=0.4",
        "cloth_pin=corners stretch=10 bending=0.05 world_gravity=2.5 wind_z=1.8 linear_drag=0.4",
        "cloth_pin=corners stretch=10 bending=0.002 world_gravity=2.5 wind_z=-1.0 linear_drag=0.4",
    ] {
        let proj_v =
            gauge_lang::parse_document(&build_doc("grid", variant, ""), Catalog::builtin())
                .unwrap_or_else(|e| panic!("{e:?}"))
                .project;
        let comp_v =
            Compositor::new(&proj_v, Catalog::builtin(), &ComposeOptions::default()).unwrap();
        assert_ne!(
            cpu_comp.frame_key(t18, 1.0),
            comp_v.frame_key(t18, 1.0),
            "changing cloth parameters ({variant}) must change frame_key"
        );
    }

    // 4. Pass::Motion must produce non-zero motion vectors on the billowing cloth.
    let motion_comp = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            pass: gauge_compose::Pass::Motion,
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    let motion_img = motion_comp.frame(t4, 1.0);
    let moving_px = motion_img
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| {
            px[2] > 200
                && ((i32::from(px[0]) - 128).abs() > 2 || (i32::from(px[1]) - 128).abs() > 2)
        })
        .count();
    assert!(
        moving_px > 100,
        "Pass::Motion must report non-zero per-vertex cloth velocity (moving_px={moving_px})"
    );

    // 5. Cloth composes with `kernel.fx@1 op=surface stdlib="surface.curvature_cavity"` (live DEC curvature).
    let surf_doc = build_doc(
        "grid",
        base_props,
        "      fx kernel.fx@1 op=surface stdlib=\"surface.curvature_cavity\" p0=2.5\n",
    );
    let surf_proj = gauge_lang::parse_document(&surf_doc, Catalog::builtin())
        .unwrap_or_else(|e| panic!("{e:?}"))
        .project;
    let surf_comp =
        Compositor::new(&surf_proj, Catalog::builtin(), &ComposeOptions::default()).unwrap();
    let surf_f0 = surf_comp.frame(t0, 1.0);
    let surf_f18 = surf_comp.frame(t18, 1.0);
    assert_ne!(
        surf_f18.rgba, f18_a.rgba,
        "op=surface curvature shader must shade the deformed cloth folds distinctly"
    );
    assert_ne!(
        surf_f0.rgba, surf_f18.rgba,
        "op=surface on draping cloth must evolve with live DEC curvature"
    );

    // 6. Seam-welded split-vertex mesh (`kind=box physics=cloth`) must simulate & render cleanly.
    let box_doc = build_doc("box", base_props, "");
    let box_proj = gauge_lang::parse_document(&box_doc, Catalog::builtin())
        .unwrap_or_else(|e| panic!("{e:?}"))
        .project;
    let box_comp =
        Compositor::new(&box_proj, Catalog::builtin(), &ComposeOptions::default()).unwrap();
    let box_f0 = box_comp.frame(t0, 1.0);
    let box_f18 = box_comp.frame(t18, 1.0);
    assert_ne!(
        box_f0.rgba, box_f18.rgba,
        "seam-welded box cloth must deform without stalling or crashing"
    );

    // 7. GPU execution with zero CPU fallback and tight CPU pixel parity when a GPU driver is present.
    let gpu_comp = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: gauge_compose::Accel::Always,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    let why = gpu_comp.why_on_cpu(t18, 1.0);
    if !why.iter().any(|w| w == "no GPU on this machine") {
        assert!(
            why.is_empty(),
            "physics=cloth kind=grid must run on GPU without CPU fallback, got {why:?}"
        );
        let gpu_f18 = gpu_comp.frame(t18, 1.0);
        let mean_diff: f64 = gpu_f18
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(f18_a.rgba.as_chunks::<4>().0.iter())
            .map(|(g, c)| {
                f64::from((i32::from(g[0]) - i32::from(c[0])).abs())
                    + f64::from((i32::from(g[1]) - i32::from(c[1])).abs())
                    + f64::from((i32::from(g[2]) - i32::from(c[2])).abs())
            })
            .sum::<f64>()
            / (gpu_f18.rgba.len() as f64 / 4.0 * 3.0);
        assert!(
            mean_diff < 2.5,
            "GPU vs CPU cloth frame parity diverged: mean channel diff = {mean_diff:.3}"
        );
    }
}

#[test]
fn cloth_reads_moving_forces_at_each_tick_and_is_carried_by_a_moving_clip() {
    let build = |cloth_props: &str| {
        let doc = format!(
            "gauge 1\nproject name=\"cloth_drive\"\nsequence s1 rate=24 size=256x144 audio=48000\n\
             \x20\x20track V1 video\n\
             \x20\x20\x20\x20clip banner gen=mesh@1 at=0f dur=36f\n\
             \x20\x20\x20\x20\x20\x20set kind=grid width=0.65 height=0.45 length=0.15 color=#e05533 z=0.25 physics=cloth {cloth_props}\n\
             \x20\x20track V2 video\n\
             \x20\x20\x20\x20clip sun gen=light@1 at=0f dur=36f\n\
             \x20\x20\x20\x20\x20\x20set kind=directional x=-0.4 y=-0.4 z=0.9 intensity=1.3\n\
             \x20\x20track V3 video\n\
             \x20\x20\x20\x20clip cam gen=camera@1 at=0f dur=36f\n\
             \x20\x20\x20\x20\x20\x20set fov=40\n"
        );
        let project = gauge_lang::parse_document(&doc, Catalog::builtin())
            .unwrap_or_else(|e| panic!("{e:?}"))
            .project;
        Compositor::new(&project, Catalog::builtin(), &ComposeOptions::default()).unwrap()
    };
    let changed = |a: &[u8], b: &[u8]| {
        a.as_chunks::<4>()
            .0
            .iter()
            .zip(b.as_chunks::<4>().0.iter())
            .filter(|(p, q)| (0..3).any(|c| p[c] != q[c]))
            .count()
    };
    let t4 = Rate::FPS_24.time_of(4);
    let t18 = Rate::FPS_24.time_of(18);
    let rest = "cloth_pin=corners stretch=10 bending=0.002 world_gravity=2.5 linear_drag=0.4";

    // 1. A wind keyed to one value is the wind written as that value, to the bit.
    let steady = build(&format!("{rest} wind_z=1.8"));
    let keyed_steady = build(&format!("{rest} wind_z={{0f:1.8 36f:1.8}}"));
    let steady_18 = steady.frame(t18, 1.0);
    assert_eq!(
        steady_18.rgba,
        keyed_steady.frame(t18, 1.0).rgba,
        "a keyed wind that never changes must simulate as the constant one"
    );

    // 2. A wind that turns at 6f leaves the frames before it alone and changes those after.
    let turning = build(&format!("{rest} wind_z={{0f:1.8 6f:1.8 12f:-3}}"));
    assert_eq!(
        steady.frame(t4, 1.0).rgba,
        turning.frame(t4, 1.0).rgba,
        "the cloth before the wind turns must not know that it will"
    );
    let turning_18 = turning.frame(t18, 1.0);
    let turned_px = changed(&steady_18.rgba, &turning_18.rgba);
    assert!(
        turned_px > 300,
        "a wind that turned must move the cloth (changed={turned_px})"
    );
    let _ = turning.frame(t4, 1.0);
    assert_eq!(
        turning_18.rgba,
        turning.frame(t18, 1.0).rgba,
        "random-seek under a moving wind must be bit-identical"
    );

    // 3. Frames kept for one wind's history must not be served for another's: two winds that
    //    are the same at 18f and differed before it have different keys there.
    let other_past = build(&format!("{rest} wind_z={{0f:1.8 6f:1.8 12f:-1 18f:-3}}"));
    let same_now = build(&format!("{rest} wind_z={{0f:1.8 6f:1.8 12f:-3 18f:-3}}"));
    assert_ne!(
        other_past.frame_key(t18, 1.0),
        same_now.frame_key(t18, 1.0),
        "the wind's past must be in the frame key"
    );

    // 4. A clip that moves carries the pinned edge, and the free cloth lags behind it. With no
    //    gravity and no wind, a cloth that ignored the move would hang exactly as one that was
    //    always where the clip ends up.
    let still = "cloth_pin=top stretch=10 bending=0.002 world_gravity=0 linear_drag=0.4";
    let arrived = build(&format!("{still} x=0.2"));
    let moved = build(&format!("{still} x={{0f:-0.2 18f:0.2}}"));
    let lag_px = changed(&arrived.frame(t18, 1.0).rgba, &moved.frame(t18, 1.0).rgba);
    assert!(
        lag_px > 300,
        "a cloth dragged by its pinned edge must trail it (changed={lag_px})"
    );

    // 5. A cloth nothing holds and nothing pushes stays where it was while its clip slides and
    //    turns away, so the picture is the one of a clip that never moved. This holds only if
    //    the space the cloth is simulated in is the space the picture places it in.
    let loose = "cloth_pin=none stretch=10 bending=0.002 world_gravity=0 linear_drag=0.4";
    let stayed = build(&format!("{loose} x=-0.2 rotate_y=20"));
    let left_behind = build(&format!(
        "{loose} x={{0f:-0.2 18f:0.2}} rotate_y={{0f:20 18f:80}} rotate_x={{0f:0 18f:-35}}"
    ));
    let stayed_18 = stayed.frame(t18, 1.0);
    let cloth_px = stayed_18
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[0] != 0 || p[1] != 0 || p[2] != 0)
        .count();
    let drift_px = changed(&stayed_18.rgba, &left_behind.frame(t18, 1.0).rgba);
    assert!(
        cloth_px > 1000,
        "the cloth must be in the picture ({cloth_px})"
    );
    assert!(
        drift_px * 100 <= cloth_px,
        "a loose cloth must not follow its clip (changed={drift_px} of {cloth_px})"
    );
    eprintln!(
        "[METRIC] cloth drive: turned_px={turned_px}, lag_px={lag_px}, drift_px={drift_px}/{cloth_px}"
    );
}

#[test]
fn geodesic_camera_follows_shortest_se3_arc_without_euler_wobble() {
    let scene = |cam_extra: &str| {
        format!(
            "gauge 1\nproject name=\"geo_cam\"\nsequence s1 rate=24 size=320x180 audio=48000\n\
             \x20\x20track V1 video\n\
             \x20\x20\x20\x20clip cube gen=mesh@1 at=0f dur=25f\n\
             \x20\x20\x20\x20\x20\x20set kind=box width=0.35 height=0.35 length=0.35 color=#44bbff z=0.4\n\
             \x20\x20track V2 video\n\
             \x20\x20\x20\x20clip sun gen=light@1 at=0f dur=25f\n\
             \x20\x20\x20\x20\x20\x20set kind=directional x=-0.4 y=-0.5 z=1\n\
             \x20\x20track V3 video\n\
             \x20\x20\x20\x20clip cam gen=camera@1 at=0f dur=25f\n\
             \x20\x20\x20\x20\x20\x20set {cam_extra}\n"
        )
    };
    let anim = "pan={0f:0 24f:60} tilt={0f:0 24f:50} roll={0f:0 24f:-70} fov=45";
    let render_at = |doc: &str, f: i64| {
        let project = gauge_lang::parse_document(doc, Catalog::builtin())
            .unwrap_or_else(|e| panic!("{e:?}"))
            .project;
        let comp =
            Compositor::new(&project, Catalog::builtin(), &ComposeOptions::default()).unwrap();
        comp.frame(Rate::FPS_24.time_of(f), 1.0)
    };

    let euler_doc = scene(anim);
    let geo_doc = scene(&format!("{anim} geodesic=true"));

    // Endpoints must match bit-for-bit.
    assert_eq!(render_at(&euler_doc, 0).rgba, render_at(&geo_doc, 0).rgba);
    assert_eq!(render_at(&euler_doc, 24).rgba, render_at(&geo_doc, 24).rgba);

    // Midpoint differs from scalar Euler interpolation and matches exact Se3::interpolate(0.5).
    let euler_mid = render_at(&euler_doc, 12);
    let geo_mid = render_at(&geo_doc, 12);
    assert_ne!(
        euler_mid.rgba, geo_mid.rgba,
        "geodesic midpoint must differ from Euler"
    );

    let l0 = gauge_geom::place::Lens {
        at: [0.0; 3],
        pan: 0.0,
        tilt: 0.0,
        roll: 0.0,
        fov: 45.0,
    };
    let l1 = gauge_geom::place::Lens {
        at: [0.0; 3],
        pan: 60.0,
        tilt: 50.0,
        roll: -70.0,
        fov: 45.0,
    };
    let mid_lens = gauge_geom::lie::Se3::from_lens(&l0, (320.0, 180.0))
        .interpolate(&gauge_geom::lie::Se3::from_lens(&l1, (320.0, 180.0)), 0.5)
        .to_lens((320.0, 180.0), 45.0);
    let exact_mid = render_at(
        &scene(&format!(
            "x={} y={} z={} pan={} tilt={} roll={} fov=45",
            mid_lens.at[0],
            mid_lens.at[1],
            mid_lens.at[2],
            mid_lens.pan,
            mid_lens.tilt,
            mid_lens.roll
        )),
        12,
    );
    let max_diff = geo_mid
        .rgba
        .iter()
        .zip(&exact_mid.rgba)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "geodesic camera midpoint must match Se3::interpolate(0.5), max_diff={max_diff}"
    );
}

#[test]
fn analytical_3d_motion_pass_matches_rigid_body_velocity_under_moving_camera() {
    // Dynamic box moving right (+0.96 frame heights/s) and down (+0.48 frame heights/s) with zero
    // gravity, viewed by a stationary camera: over dt = 1/24s at z=0, the screen displacement is
    // exactly (0.96/24 * 180, 0.48/24 * 180) = (+7.2 px, +3.6 px).
    let doc = "gauge 1\nproject name=\"motion3d\"\nsequence s1 rate=24 size=320x180 audio=48000\n\
         \x20\x20track V1 video\n\
         \x20\x20\x20\x20clip box1 gen=mesh@1 at=0f dur=24f\n\
         \x20\x20\x20\x20\x20\x20set kind=box width=0.35 height=0.35 length=0.1 color=#ffffff x=0 y=0 z=0 physics=dynamic world_gravity=0 vel_x=0.96 vel_y=0.48\n";
    let project = gauge_lang::parse_document(doc, Catalog::builtin())
        .unwrap_or_else(|e| panic!("{e:?}"))
        .project;
    let comp = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            pass: gauge_compose::Pass::Motion,
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    // At frame 0, box front face is centered at (160, 90) at z = -0.05 (slightly closer than z=0).
    let f0 = comp.frame(Rate::FPS_24.time_of(0), 1.0);
    let [r, g, b] = pixel(&f0, 160, 90);
    assert_eq!(b, 255, "motion pass blue channel marks hit pixel");
    // Expected screen displacement at z = -0.05 (closer than z=0 by factor rest_dist/(rest_dist - 0.05*h)).
    let h = 180.0_f64;
    let rest_dist = h / 2.0 / (40.0_f64.to_radians() / 2.0).tan();
    let scale_near = rest_dist / (rest_dist - 0.05 * h);
    let most = 0.125 * h;
    let dx = (0.96 / 24.0) * h * scale_near;
    let dy = (0.48 / 24.0) * h * scale_near;
    let exp_r = ((0.5 + 0.5 * (dx / most).clamp(-1.0, 1.0)) * 255.0).round() as u8;
    let exp_g = ((0.5 + 0.5 * (dy / most).clamp(-1.0, 1.0)) * 255.0).round() as u8;
    assert!(
        r.abs_diff(exp_r) <= 2 && g.abs_diff(exp_g) <= 2,
        "analytical optical flow mismatch: got ({r}, {g}), expected ({exp_r}, {exp_g})"
    );

    // Now add a geodesic camera panning right (`pan: 0 -> 12 deg` over 1s): the world appears to
    // flow LEFT relative to the static-camera reading (`r_pan < r`), exercising `Scene::camera_twist`.
    let pan_doc = format!(
        "{doc}  track V2 video\n    clip cam gen=camera@1 at=0f dur=24f\n      set pan={{0f:0 24f:12}} geodesic=true\n"
    );
    let pan_project = gauge_lang::parse_document(&pan_doc, Catalog::builtin())
        .unwrap_or_else(|e| panic!("{e:?}"))
        .project;
    let pan_comp = Compositor::new(
        &pan_project,
        Catalog::builtin(),
        &ComposeOptions {
            pass: gauge_compose::Pass::Motion,
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    let pan_f0 = pan_comp.frame(Rate::FPS_24.time_of(0), 1.0);
    let [r_pan, g_pan, b_pan] = pixel(&pan_f0, 160, 90);
    assert_eq!(b_pan, 255);
    assert!(
        r_pan + 5 < r,
        "panning camera right must shift analytical screen flow left: static_r={r}, pan_r={r_pan}"
    );
    assert!(
        g_pan.abs_diff(g) <= 2,
        "pure horizontal pan should preserve vertical flow: static_g={g}, pan_g={g_pan}"
    );
}

/// The scene drawn for `pass`, on the CPU or wherever it would be.
fn drawn(body: &str, pass: Pass, accel: Accel) -> Compositor {
    let project = parse_document(
        &format!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n{body}"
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
            pass,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
}

/// A red square near the camera on the lowest track, left of the middle, `between` over it,
/// and over that a blue wall far off, with what `wall` says. Along the middle row the square is
/// alone before the wall at 50 across, under where [`FLAT`] is at 170, and gone by 230, where
/// the wall and the flat square still are.
fn parted(between: &str, wall: &str) -> String {
    format!(
        "  track V1 video\n    clip near gen=solid@1 at=0f dur=24f\n      set color=#ff0000 scale=0.5 x=-0.15 three_d=true z=-0.2\n{between}  track V3 video\n    clip far gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true z=0.5 {wall}\n"
    )
}

/// A green square out of depth, over the red square's right edge.
const FLAT: &str =
    "  track V2 video\n    clip flat gen=solid@1 at=0f dur=24f\n      set color=#00ff00 scale=0.3 x=0.1\n";
/// An adjustment that takes the color out of what is under it.
const GREYS: &str = "  track V2 video\n    clip greys gen=adjustment@1 at=0f dur=24f\n      fx kernel.fx@1 stdlib=\"grade.basic\" p2=0\n";

/// On the CPU, and on the GPU where there is one.
const BOTH: [Accel; 2] = [Accel::Never, Accel::Always];

#[test]
fn a_flat_layer_between_clips_in_depth_does_not_part_them() {
    for accel in BOTH {
        let frame =
            drawn(&parted(FLAT, ""), Pass::Picture, accel).frame(Rate::FPS_24.time_of(3), 1.0);
        // The square is nearer than the wall, which is on a track over it and over the flat one.
        assert_eq!(pixel(&frame, 50, 90), [255, 0, 0], "{accel:?}");
        // The flat layer is over the square, whose track is under its own, and the wall behind
        // the square is not drawn there.
        assert_eq!(pixel(&frame, 170, 90), [0, 255, 0], "{accel:?}");
        // And it is under the wall where the wall shows, whose track is over its own.
        assert_eq!(pixel(&frame, 230, 90), [0, 0, 255], "{accel:?}");
        assert_eq!(pixel(&frame, 230, 60), [0, 0, 255], "{accel:?}");
        // A wall half there lets the flat layer show through it, and not through the square.
        let frame = drawn(&parted(FLAT, "opacity=0.5"), Pass::Picture, accel)
            .frame(Rate::FPS_24.time_of(3), 1.0);
        assert_eq!(pixel(&frame, 50, 90), [255, 0, 0], "{accel:?}");
        assert_eq!(pixel(&frame, 170, 90), [0, 255, 0], "{accel:?}");
        let [r, g, b] = pixel(&frame, 230, 90);
        assert!(r == 0 && g > 150 && b > 150, "{accel:?}: {r} {g} {b}");
    }
}

#[test]
fn an_adjustment_between_clips_in_depth_does_not_part_them() {
    for accel in BOTH {
        let frame =
            drawn(&parted(GREYS, ""), Pass::Picture, accel).frame(Rate::FPS_24.time_of(3), 1.0);
        // The square, under the adjustment, is grey, and is before the wall as it was.
        let [r, g, b] = pixel(&frame, 50, 90);
        assert!(
            r.abs_diff(g) <= 1 && g.abs_diff(b) <= 1 && r > 20,
            "{accel:?}: {r} {g} {b}"
        );
        // The wall, over it, keeps its color.
        assert_eq!(pixel(&frame, 230, 90), [0, 0, 255], "{accel:?}");
    }
}

#[test]
fn the_passes_say_what_the_picture_shows_of_clips_in_depth_a_flat_layer_is_between() {
    let at = Rate::FPS_24.time_of(3);
    let close = |a: [u8; 3], b: [u8; 3]| a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= 1);
    for accel in BOTH {
        for hard_edges in [false, true] {
            let project = parse_document(
                &format!(
                    "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n{}",
                    parted(FLAT, "")
                ),
                Catalog::builtin(),
            )
            .unwrap_or_else(|errors| panic!("{errors:?}"))
            .project;
            let options = ComposeOptions {
                accel,
                pass: Pass::Ids,
                hard_edges,
                ..ComposeOptions::default()
            };
            let ids = Compositor::new(&project, Catalog::builtin(), &options).expect("composes");
            let colors = ids.ids();
            let color = |id: &str| colors.iter().find(|(told, _)| told == id).unwrap().1;
            let frame = ids.frame(at, 1.0);
            for (x, id) in [(50, "near"), (170, "flat"), (230, "far")] {
                assert!(
                    close(pixel(&frame, x, 90), color(id)),
                    "{accel:?}, hard {hard_edges}: {x} across is not `{id}`"
                );
            }
        }
        // How far off the square is where it shows, and the wall where it does: each as it is
        // with the other gone.
        let depth = |body: &str| drawn(body, Pass::Depth, accel).frame(at, 1.0);
        let both = depth(&parted(FLAT, ""));
        let near_alone = depth(&parted(FLAT, "opacity=0"));
        let far_alone = depth(
            "  track V3 video\n    clip far gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true z=0.5\n",
        );
        assert!(
            close(pixel(&both, 50, 90), pixel(&near_alone, 50, 90)),
            "{accel:?}"
        );
        assert!(
            close(pixel(&both, 230, 60), pixel(&far_alone, 230, 60)),
            "{accel:?}"
        );
        assert!(
            !close(pixel(&both, 50, 90), pixel(&far_alone, 50, 90)),
            "{accel:?}: the square and the wall are as far off"
        );
    }
}

/// A grey ground out of depth, over it a red square near the camera as `near` has it, then
/// `between`, and over that a blue wall far off, half there: the square is before the wall
/// all over, so what `between` parts is drawn in one piece when it is gone.
fn held_out(near: &str, between: &str) -> String {
    format!(
        "  track V0 video\n    clip ground gen=solid@1 at=0f dur=24f\n      set color=#808080\n  track V1 video\n    clip near gen=solid@1 at=0f dur=24f\n      set color=#ff0000 scale=0.5 x=-0.1 three_d=true z=-0.2 {near}\n{between}  track V3 video\n    clip far gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true z=0.5 scale=0.8 opacity=0.7\n"
    )
}

/// The most and the mean that the bytes of two frames differ by.
fn apart(a: &Frame, b: &Frame) -> (u8, f64) {
    let (mut most, mut sum) = (0u8, 0u64);
    for (a, b) in a.rgba.iter().zip(&b.rgba) {
        let off = a.abs_diff(*b);
        most = most.max(off);
        sum += u64::from(off);
    }
    (most, sum as f64 / a.rgba.len().max(1) as f64)
}

#[test]
fn a_layer_that_changes_nothing_between_clips_in_depth_leaves_the_picture_as_it_was() {
    let at = Rate::FPS_24.time_of(3);
    // A flat layer that draws nothing, and an adjustment that adjusts nothing.
    let nothing = "  track V2 video\n    clip flat gen=solid@1 at=0f dur=24f\n      set color=#00ff00 opacity=0\n";
    let same = "  track V2 video\n    clip same gen=adjustment@1 at=0f dur=24f\n";
    // The square whole, half there, and turned so that its edge, which covers part of each
    // pixel it goes through, lies across the wall.
    let squares = [
        ("whole", ""),
        ("half there", "opacity=0.5"),
        ("turned", "rotation=17"),
        ("turned and half there", "rotation=17 opacity=0.5"),
    ];
    for accel in BOTH {
        for (name, near) in squares {
            let frame = |between: &str| {
                drawn(&held_out(near, between), Pass::Picture, accel).frame(at, 1.0)
            };
            let whole = frame("");
            for (layer, between) in [("a flat layer", nothing), ("an adjustment", same)] {
                let (most, mean) = apart(&whole, &frame(between));
                assert!(
                    most <= 1,
                    "{accel:?}, {name}, parted by {layer}: off by {most} at most, {mean:.4} in the mean"
                );
            }
        }
    }
}

/// Numbers that look random and are the same each time.
struct Numbers(u64);

impl Numbers {
    /// The next, from 0 up to 1.
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, least: f64, most: f64) -> f64 {
        least + (most - least) * self.next()
    }
}

/// Squares in depth facing the camera, one to a track from `V1` up, each `z` away and as `set`
/// has it, with a flat layer that draws nothing on a track of its own under square `under`.
fn stack(squares: &[(f64, String)], under: Option<usize>) -> String {
    let mut body = String::new();
    for (index, (z, set)) in squares.iter().enumerate() {
        if under == Some(index) {
            body += &format!(
                "  track F{index} video\n    clip flat gen=solid@1 at=0f dur=24f\n      set color=#00ff00 opacity=0\n"
            );
        }
        body += &format!(
            "  track V{index} video\n    clip c{index} gen=solid@1 at=0f dur=24f\n      set three_d=true z={z:.3} {set}\n"
        );
    }
    body
}

#[test]
fn a_flat_layer_that_draws_nothing_leaves_clips_in_depth_as_they_were() {
    let at = Rate::FPS_24.time_of(3);
    let mut numbers = Numbers(7);
    let colors = ["#ff0000", "#00ff00", "#0000ff", "#ffff00", "#ff00ff"];
    for round in 0..24 {
        let count = 2 + (numbers.next() * 3.0) as usize;
        let ordered = round % 2 == 0;
        let mut squares: Vec<(f64, String)> = (0..count)
            .map(|index| {
                let set = format!(
                    "color={} scale={:.3} x={:.3} y={:.3}",
                    colors[index],
                    numbers.between(0.3, 0.7),
                    numbers.between(-0.2, 0.2),
                    numbers.between(-0.2, 0.2),
                );
                // Each a way off the next, so that no two are at one depth.
                (index as f64 * 0.3 - 0.4 + numbers.between(0.0, 0.2), set)
            })
            .collect();
        if ordered {
            // The higher the track the nearer, each drawn any way a clip is laid down.
            squares.reverse();
            let blends = ["normal", "screen", "multiply", "difference"];
            for (_, set) in &mut squares {
                let blend = blends[(numbers.next() * 4.0) as usize];
                let opacity = [1.0, 0.5][(numbers.next() * 2.0) as usize];
                *set += &format!(" blend={blend} opacity={opacity}");
            }
        } else {
            // Any track may be the nearer.
            for place in (1..count).rev() {
                let other = (numbers.next() * (place + 1) as f64) as usize;
                let z = squares[place].0;
                squares[place].0 = squares[other].0;
                squares[other].0 = z;
            }
        }
        let under = 1 + (numbers.next() * (count - 1) as f64) as usize;
        for accel in BOTH {
            let frame = |body: &str| drawn(body, Pass::Picture, accel).frame(at, 1.0);
            let whole = frame(&stack(&squares, None));
            let parted = frame(&stack(&squares, Some(under)));
            if ordered {
                // Where the tracks are far to near already, the layer changes no byte.
                assert!(
                    whole.rgba == parted.rgba,
                    "{accel:?}, round {round}: {squares:?} parted under {under}"
                );
                continue;
            }
            // Where they are not, the nearer is still before the farther all over. Along the
            // edge of one that hides another a pixel is shared, and may differ.
            let off = whole
                .rgba
                .as_chunks::<4>()
                .0
                .iter()
                .zip(parted.rgba.as_chunks::<4>().0)
                .filter(|(a, b)| (0..3).any(|k| a[k].abs_diff(b[k]) > 2))
                .count();
            assert!(
                off <= 600,
                "{accel:?}, round {round}: {off} pixels differ, {squares:?} parted under {under}"
            );
        }
    }
}

#[test]
#[ignore = "slow: multi-frame 3D cloth + rigid-body simulation"]
fn cloth_lies_on_the_rigid_bodies_under_it_and_a_thrown_ball_pushes_it() {
    let project_of = |body: &str| {
        parse_document(
            &format!(
                "gauge 1\nproject name=\"drape\"\nsequence s1 rate=24 size=320x180 audio=48000\n{body}"
            ),
            Catalog::builtin(),
        )
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
    };
    let sheet = "\x20\x20track V3 video\n\
         \x20\x20\x20\x20clip sheet gen=mesh@1 at=0f dur=48f\n\
         \x20\x20\x20\x20\x20\x20set kind=grid width=0.5 height=0.5 color=#e05533 y=-0.15 z=0.3 rotate_x=90 physics=cloth cloth_pin=none stretch=10 bending=0.002 linear_drag=0.4\n";
    let floor = "\x20\x20track V1 video\n\
         \x20\x20\x20\x20clip floor gen=solid@1 at=0f dur=48f\n\
         \x20\x20\x20\x20\x20\x20set color=#445566 three_d=true y=0.3 rotate_x=90 physics=static\n";
    let ball = |x: f64| {
        format!(
            "\x20\x20track V2 video\n\
             \x20\x20\x20\x20clip ball gen=mesh@1 at=0f dur=48f\n\
             \x20\x20\x20\x20\x20\x20set kind=sphere width=0.24 height=0.24 length=0.24 color=#ff8822 x={x} y=0.05 z=0.3 physics=static friction=0.8\n"
        )
    };
    let read = |project: &gauge_model::Project, frame: i64| {
        gauge_compose::sequence_cloth_readings(
            project,
            Catalog::builtin(),
            None,
            "sheet",
            &[Rate::FPS_24.time_of(frame)],
        )
        .unwrap()
        .expect("the sheet is simulated")
        .remove(0)
    };

    // 1. Alone, the sheet falls out of the picture; over a ball on a floor it comes to lie on
    //    them: on top of the ball, and nowhere under the floor.
    let alone = read(&project_of(sheet), 48);
    assert_eq!(alone.obstacles, 0);
    assert!(alone.min[1] > 1.0, "nothing holds the sheet: {alone:?}");
    let scene = project_of(&format!("{floor}{}{sheet}", ball(0.0)));
    let draped = read(&scene, 48);
    assert_eq!(draped.obstacles, 2);
    // Before its first tick the sheet says what is in its way all the same.
    assert_eq!(read(&scene, 0).obstacles, 2);
    assert!(draped.touching > 0, "{draped:?}");
    assert!(
        draped.min[1] < 0.05 - 0.12 && draped.min[1] > -0.15,
        "the sheet's top lies on the ball's (y = -0.07): {draped:?}"
    );
    assert!(
        draped.max[1] <= 0.3 - 0.005 + 1e-9,
        "no vertex is under the floor (y = 0.3): {draped:?}"
    );

    // 2. What the cloth meets is in the key of its frames, and in the frames.
    let at = Rate::FPS_24.time_of(40);
    let compose = |project: &gauge_model::Project| {
        Compositor::new(project, Catalog::builtin(), &ComposeOptions::default()).unwrap()
    };
    let shifted = project_of(&format!("{floor}{}{sheet}", ball(0.08)));
    assert_ne!(
        compose(&scene).frame_key(at, 1.0),
        compose(&shifted).frame_key(at, 1.0)
    );
    assert_ne!(read(&scene, 40), read(&shifted, 40));

    // 3. A ball thrown at a hanging sheet pushes it, and a seek gives the frame that playing
    //    through gives.
    let thrown = project_of(
        "\x20\x20track V2 video\n\
         \x20\x20\x20\x20clip ball gen=mesh@1 at=0f dur=48f\n\
         \x20\x20\x20\x20\x20\x20set kind=sphere width=0.2 height=0.2 length=0.2 color=#ff8822 z=-0.3 physics=dynamic world_gravity=0 vel_z=1.2\n\
         \x20\x20track V3 video\n\
         \x20\x20\x20\x20clip sheet gen=mesh@1 at=0f dur=48f\n\
         \x20\x20\x20\x20\x20\x20set kind=grid width=0.6 height=0.5 color=#e05533 z=0.3 physics=cloth cloth_pin=top stretch=10 bending=0.002 world_gravity=0.5 linear_drag=0.4\n",
    );
    assert_eq!(read(&thrown, 0).obstacles, 1);
    let hanging = read(&thrown, 6);
    let pushed = read(&thrown, 20);
    assert!(
        hanging.max[2] < 0.31,
        "the ball has not arrived: {hanging:?}"
    );
    assert!(
        pushed.touching > 0 && pushed.max[2] > 0.5,
        "the ball carries the sheet's middle away from the camera: {pushed:?}"
    );
    let played = compose(&thrown);
    let frames: Vec<Frame> = [8, 14, 20]
        .iter()
        .map(|&f| played.frame(Rate::FPS_24.time_of(f), 1.0))
        .collect();
    let sought = compose(&thrown);
    assert_eq!(sought.frame(Rate::FPS_24.time_of(20), 1.0), frames[2]);
    assert_eq!(sought.frame(Rate::FPS_24.time_of(8), 1.0), frames[0]);
    assert_ne!(frames[0], frames[2]);
}
