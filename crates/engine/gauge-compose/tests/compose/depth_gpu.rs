//! Clips in depth on the GPU against the CPU, the reference: the same scene drawn both ways, within
//! what the architecture says it comes to. Each has to be a scene the GPU really draws, so a fallback
//! cannot pass for a match. On a machine without a GPU there is nothing to compare.

use gauge_compose::{Accel, ComposeOptions, Compositor, Frame, Pass};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Rate};

/// The most a scene may differ from the CPU on average over the frame, in 255ths. What each scene
/// comes to is printed with `--nocapture`.
const MEAN: f64 = 0.05;
/// How far a pixel may be off, in 255ths, and what share of a frame may be off by more. Those are a
/// solid's sides facing straight up or down, where a table of light has no one way round.
const OFF_BY: u8 = 2;
const SHARE_OFF: f64 = 0.0005;

fn compositor_pass(body: &str, accel: Accel, pass: Pass) -> Compositor {
    let text = if body.starts_with("sequence") {
        format!("gauge 1\nproject name=\"t\"\n{body}")
    } else {
        format!("gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=960x540 audio=48000\n{body}")
    };
    let project = parse_document(&text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel,
            pass,
            frame_folder: None,
            keep_frames: false,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
}

fn compositor(body: &str, accel: Accel) -> Compositor {
    compositor_pass(body, accel, Pass::Picture)
}

fn difference(a: &Frame, b: &Frame) -> (f64, f64, u8) {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let (mut sum, mut off, mut most) = (0u64, 0u64, 0u8);
    for (a, b) in a
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.rgba.as_chunks::<4>().0.iter())
    {
        let worst = (0..3).map(|k| a[k].abs_diff(b[k])).max().unwrap_or(0);
        sum += u64::from(worst);
        off += u64::from(worst > OFF_BY);
        most = most.max(worst);
    }
    let pixels = u64::from(a.width) * u64::from(a.height);
    (sum as f64 / pixels as f64, off as f64 / pixels as f64, most)
}

/// The scene drawn both ways for `pass`, which has to draw something and to differ by no more than is stated.
fn holds_pass(name: &str, body: &str, pass: Pass) {
    let at = Rate::FPS_24.time_of(12);
    if gauge_gpu::shared().is_none() {
        eprintln!("{name}: no GPU here");
        return;
    }
    let gpu = compositor_pass(body, Accel::Always, pass);
    assert!(gpu.draws_on_gpu(at, 1.0), "{name} went to the CPU");
    let cpu = compositor_pass(body, Accel::Never, pass);
    // A frame given up partway goes to the CPU, which would pass for a match.
    let drawn = gpu
        .frame_on_gpu(at, 1.0)
        .unwrap_or_else(|| panic!("{name} gave up on the GPU"));
    let reference = cpu.frame(at, 1.0);
    // And so does a kernel the device refuses.
    assert!(gauge_gpu::shared().is_some(), "{name} failed the device");
    assert!(
        reference
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .any(|p| p[..3] != [0, 0, 0]),
        "{name} draws nothing"
    );
    let (mean, off, most) = difference(&drawn, &reference);
    println!(
        "{name:<28} mean {mean:.3}, off by >{OFF_BY} {:.3}%, most {most}",
        off * 100.0
    );
    // Normals and motion encode zero at exact sRGB 0.5 (= 127.5/255), where CPU's LUT and GPU
    // float sRGB conversion legitimately differ by 1/255 across flat background surfaces.
    let max_mean = if matches!(pass, Pass::Normals | Pass::Motion) {
        0.6
    } else {
        MEAN
    };
    assert!(
        mean <= max_mean && off <= SHARE_OFF,
        "{name}: mean {mean:.3}, {:.3}% off by more than {OFF_BY}, at most {most}",
        off * 100.0
    );
}

/// The scene drawn both ways, which has to draw something and to differ by no more than is stated.
fn holds(name: &str, body: &str) {
    holds_pass(name, body, Pass::Picture);
}

/// A white wall, a blue square before it, and a light.
fn wall(light: &str, square: &str) -> String {
    format!(
        "  track V1 video\n    clip w gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true\n  track V2 video\n    clip s {square}\n  track V3 video\n    clip l gen=light@1 at=0f dur=24f\n      set {light}\n"
    )
}

const SQUARE: &str =
    "gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true scale=0.3 z=-0.3";
const TITLE: &str =
    "gen=title@1 at=0f dur=24f\n      set text=\"Soft\" size=0.4 three_d=true z=-0.2";

#[test]
fn a_mesh_among_clips_in_depth_holds_to_the_cpu() {
    // A box across a wall turned about its middle, which it is before on one side and
    // behind on the other, under a light that casts no shadow, with a flat clip over them.
    let crossing = concat!(
        "  track V1 video\n    clip w gen=solid@1 at=0f dur=24f\n",
        "      set color=#c0c0c0 three_d=true scale=0.9 rotate_y=30\n",
        "  track V2 video\n    clip seen gen=camera@1 at=0f dur=24f\n",
        "  track V3 video\n    clip thing gen=mesh@1 at=0f dur=24f\n",
        "      set kind=box width=1 height=0.2 length=0.05 color=#ff0000 rotate_x=20\n",
        "  track V4 video\n    clip l gen=light@1 at=0f dur=24f\n",
        "      set kind=point x=0.2 y=-0.3 z=-1\n",
        "  track V5 video\n    clip over gen=solid@1 at=0f dur=24f\n",
        "      set color=#00ff00 scale=0.1 x=0.4 y=0.4 opacity=0.5\n",
    );
    holds("a mesh across a wall", crossing);
    // And one alone over a flat clip, half clear.
    let alone = concat!(
        "  track V1 video\n    clip back gen=solid@1 at=0f dur=24f\n      set color=#203040\n",
        "  track V2 video\n    clip thing gen=mesh@1 at=0f dur=24f\n",
        "      set kind=sphere width=0.5 height=0.5 length=0.5 color=#ffcc00 opacity=0.6\n",
    );
    holds("a mesh alone", alone);
    // Deferred GPU G-buffer lighting + BVH shadow casters handle hard and soft shadows on meshes
    // directly on the GPU, matching the CPU reference.
    let shadowed = crossing.replace(
        "kind=point x=0.2 y=-0.3 z=-1",
        "kind=point x=0.2 y=-0.3 z=-1 shadow=1",
    );
    holds("a mesh across a wall, shadowed", &shadowed);
    let soft = crossing.replace(
        "kind=point x=0.2 y=-0.3 z=-1",
        "kind=point x=0.2 y=-0.3 z=-1 shadow=0.8 size=0.15",
    );
    holds("a mesh across a wall, soft", &soft);
    let directional = crossing.replace(
        "kind=point x=0.2 y=-0.3 z=-1",
        "kind=directional x=-0.3 y=0.2 z=1 shadow=0.9",
    );
    holds("a mesh under directional shadow", &directional);
}

#[test]
fn clips_a_parent_takes_into_depth_hold_to_the_cpu() {
    // A wall, and before it two cards and a solid on a null that is turned, tipped, and moved
    // back, itself on a null that is turned the other way: under a light on the same null that
    // casts their shadows, seen by a camera on the outer one.
    let rigged = |shadow: &str| {
        format!(
            concat!(
                "  track V1 video\n    clip w gen=solid@1 at=0f dur=24f\n",
                "      set color=#ffffff three_d=true z=1 scale=3\n",
                "  track V2 video\n    clip outer gen=null@1 at=0f dur=24f\n",
                "      set rotate_y=-15 z=0.2\n",
                "  track V3 video\n    clip inner gen=null@1 at=0f dur=24f parent=outer\n",
                "      set x=0.1 rotate_x=-10 rotate_y={{0f:0 24f:80}} z=0.3\n",
                "  track V4 video\n    clip a gen=solid@1 at=0f dur=24f parent=inner\n",
                "      set color=#0000ff three_d=true scale=0.3 x=-0.2\n",
                "  track V5 video\n    clip b gen=solid@1 at=0f dur=24f parent=inner\n",
                "      set color=#ff0000 three_d=true scale=0.3 x=0.2 z=-0.2 rotate_y=20\n",
                "  track V6 video\n    clip c gen=title@1 at=0f dur=24f parent=inner\n",
                "      set text=\"Rig\" size=0.3 three_d=true depth=0.1 y=-0.25\n",
                "  track V7 video\n    clip l gen=light@1 at=0f dur=24f parent=inner\n",
                "      set kind=point x=0.3 y=-0.4 z=-1{shadow}\n",
                "  track V8 video\n    clip seen gen=camera@1 at=0f dur=24f parent=outer\n",
                "      set x=-0.1 z=-0.3 pan=5\n",
            ),
            shadow = shadow
        )
    };
    holds("a rig in depth", &rigged(""));
    holds("a rig in depth, shadowed", &rigged(" shadow=0.8"));
    holds("a rig in depth, softly", &rigged(" shadow=0.8 size=0.2"));
    // A mesh on the rig is the CPU's picture laid among the GPU's, by the same plane.
    let with_mesh = rigged("").replace(
        "gen=solid@1 at=0f dur=24f parent=inner\n      set color=#0000ff three_d=true scale=0.3 x=-0.2",
        "gen=mesh@1 at=0f dur=24f parent=inner\n      set kind=box width=0.3 height=0.3 length=0.3 color=#0000ff x=-0.2",
    );
    assert_ne!(with_mesh, rigged(""));
    holds("a mesh on a rig in depth", &with_mesh);
}

#[test]
fn flat_clips_hold_to_the_cpu() {
    holds(
        "apart",
        "  track V1 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#ff0000 three_d=true scale=0.6 z=0.2 rotate_y=20\n  track V2 video\n    clip b gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true scale=0.4 z=-0.3 rotate_y=-20\n",
    );
    holds(
        "far smaller",
        "  track V1 video\n    clip a gen=title@1 at=0f dur=24f\n      set text=\"Far off\" size=0.3 three_d=true z=4\n",
    );
    holds(
        "camera moved",
        "  track V1 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#ffaa33 three_d=true rotate_x=25 scale=0.7\n  track V2 video\n    clip c gen=camera@1 at=0f dur=24f\n      set x=0.1 y=-0.1 z=-0.2 pan=10 tilt=-5 roll=8 fov=50\n",
    );
}

#[test]
fn crossing_clips_hold_to_the_cpu() {
    holds(
        "two crossing",
        "  track V1 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#ff0000 three_d=true scale=0.6 z=0.1 rotate_y=45\n  track V2 video\n    clip b gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true scale=0.6 rotate_y=-30\n",
    );
    holds(
        "three crossing, one blended",
        "  track V1 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#ff0000 three_d=true scale=0.6 rotate_y=45\n  track V2 video\n    clip b gen=solid@1 at=0f dur=24f\n      set color=#00ff00 three_d=true scale=0.6 rotate_y=-30 opacity=0.6\n  track V3 video\n    clip c gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true scale=0.5 rotate_x=40 blend=screen\n",
    );
}

#[test]
fn clips_in_depth_a_flat_layer_is_between_hold_to_the_cpu() {
    // A red square near the camera on the lowest track, a flat layer over it, and over that
    // what is behind the square: the square hides it, from under the flat layer.
    let parted = |near: &str, between: &str, far: &str| {
        format!(
            "  track V1 video\n    clip near gen=solid@1 at=0f dur=24f\n      set color=#ff0000 scale=0.5 x=-0.15 three_d=true {near}\n  track V2 video\n    clip between {between}\n  track V3 video\n    clip far {far}\n"
        )
    };
    let flat = "gen=solid@1 at=0f dur=24f\n      set color=#00ff00 scale=0.3 x=0.1 opacity=0.8";
    let greys = "gen=adjustment@1 at=0f dur=24f\n      fx kernel.fx@1 stdlib=\"grade.basic\" p2=0";
    let wall = "gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true z=0.5";
    let scenes = [
        ("parted by a flat clip", parted("z=-0.2", flat, wall)),
        ("parted by an adjustment", parted("z=-0.2", greys, wall)),
        ("parted, the nearer half there", parted("z=-0.2 opacity=0.6", flat, wall)),
        (
            "parted, the farther blended",
            parted("z=-0.2", flat, &format!("{wall} blend=screen opacity=0.7")),
        ),
        // The wall shows through the square where the square is partly clear: all over it, and
        // along its edge where that lies across the pixels.
        (
            "parted, the nearer partly clear over a ground",
            format!(
                "  track V0 video\n    clip ground gen=solid@1 at=0f dur=24f\n      set color=#808080\n{}",
                parted("z=-0.2 opacity=0.5", flat, &format!("{wall} opacity=0.7"))
            ),
        ),
        ("parted, the nearer turned", parted("z=-0.2 rotation=17", flat, wall)),
        (
            "parted, the nearer turned and half there, the farther blended",
            parted(
                "z=-0.2 rotation=17 opacity=0.5",
                greys,
                &format!("{wall} blend=multiply opacity=0.7"),
            ),
        ),
        // Two that hide, half there, and the wall between them.
        (
            "parted, between two that hide",
            format!(
                "  track V0 video\n    clip back gen=solid@1 at=0f dur=24f\n      set color=#ffff00 scale=0.7 three_d=true z=0.9 opacity=0.5 rotation=8\n{}",
                parted("z=-0.2 opacity=0.5", flat, wall)
            ),
        ),
        // The square turned through the wall, which it is before on one side only.
        ("parted and crossing", parted("z=0.5 rotate_y=50", flat, wall)),
        (
            "parted, a mesh behind",
            parted(
                "z=-0.2",
                flat,
                "gen=mesh@1 at=0f dur=24f\n      set kind=box width=0.9 height=0.3 length=0.2 color=#0000ff z=0.4 rotate_x=20",
            ),
        ),
        (
            "parted twice",
            format!(
                "{}  track V4 video\n    clip over gen=solid@1 at=0f dur=24f\n      set color=#ffff00 scale=0.2 y=0.2\n  track V5 video\n    clip mid gen=solid@1 at=0f dur=24f\n      set color=#00ffff three_d=true scale=0.6 y=0.15 z=0.1 rotate_x=30\n",
                parted("z=-0.2", flat, wall)
            ),
        ),
    ];
    for (name, scene) in &scenes {
        holds(name, scene);
        holds_pass(&format!("{name}, ids"), scene, Pass::Ids);
        holds_pass(&format!("{name}, depth"), scene, Pass::Depth);
    }
}

#[test]
fn hard_shadows_hold_to_the_cpu() {
    holds("lit", &wall("kind=directional x=0.2 z=1", SQUARE));
    holds(
        "directional shadow",
        &wall("kind=directional x=0.2 z=1 shadow=1", SQUARE),
    );
    holds(
        "point shadow",
        &wall("x=0.2 y=-0.1 z=-0.6 shadow=0.8", SQUARE),
    );
    holds(
        "shadow of a title",
        &wall("kind=directional x=0.2 z=1 shadow=1", TITLE),
    );
}

#[test]
fn soft_shadows_hold_to_the_cpu() {
    holds(
        "soft directional",
        &wall("kind=directional x=0.2 z=1 shadow=1 size=5", SQUARE),
    );
    holds(
        "soft point",
        &wall("x=0.2 y=-0.1 z=-0.6 shadow=1 size=0.1", SQUARE),
    );
    holds(
        "soft all over",
        &wall(
            "kind=directional z=1 shadow=1 size=30",
            "gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true z=-0.3",
        ),
    );
    holds(
        "soft shadow of a title",
        &wall("kind=directional x=0.2 z=1 shadow=1 size=10", TITLE),
    );
    holds(
        "soft through two",
        "  track V1 video\n    clip w gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true\n  track V2 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true scale=0.3 z=-0.3 x=-0.1\n  track V3 video\n    clip b gen=title@1 at=0f dur=24f\n      set text=\"Two\" size=0.3 three_d=true z=-0.5 opacity=0.7\n  track V4 video\n    clip l gen=light@1 at=0f dur=24f\n      set kind=directional x=0.1 z=1 shadow=0.9 size=8\n",
    );
}

#[test]
fn solids_hold_to_the_cpu() {
    let light = "kind=directional x=-0.4 y=0.3 z=1";
    holds(
        "deep square",
        &format!(
            "  track V1 video\n    clip s gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true scale=0.3 x=-0.2 depth=0.3\n  track V2 video\n    clip l gen=light@1 at=0f dur=24f\n      set {light}\n"
        ),
    );
    holds(
        "deep title turned",
        &format!(
            "  track V1 video\n    clip t gen=title@1 at=0f dur=24f\n      set text=\"Depth\" size=0.3 three_d=true depth=0.1 rotate_y=25\n  track V2 video\n    clip l gen=light@1 at=0f dur=24f\n      set {light}\n"
        ),
    );
    holds(
        "deep title with a soft shadow",
        "  track V1 video\n    clip w gen=solid@1 at=0f dur=24f\n      set color=#808080 three_d=true z=0.3\n  track V2 video\n    clip t gen=title@1 at=0f dur=24f\n      set text=\"Depth\" size=0.3 three_d=true depth=0.1\n  track V3 video\n    clip l gen=light@1 at=0f dur=24f\n      set kind=directional x=-0.4 y=0.3 z=1 shadow=1 size=4\n",
    );
    holds(
        "deep title, no light",
        "  track V1 video\n    clip t gen=title@1 at=0f dur=24f\n      set text=\"Depth\" size=0.3 three_d=true depth=0.1 rotate_y=-30 rotate_x=10\n",
    );
}

#[test]
fn bevels_hold_to_the_cpu() {
    let on = |set: &str, light: &str| {
        format!(
            "  track V1 video\n    clip w gen=solid@1 at=0f dur=24f\n      set color=#808080 three_d=true z=0.5\n  track V2 video\n    clip t {set}\n  track V3 video\n    clip l gen=light@1 at=0f dur=24f\n      set {light}\n"
        )
    };
    let title = "gen=title@1 at=0f dur=24f\n      set text=\"Cut\" size=0.3 three_d=true depth=0.1 bevel=0.03";
    let square = "gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true scale=0.4 depth=0.2 bevel=0.04 rotate_y=30 rotate_x=-20";
    holds(
        "beveled title, lit",
        &on(title, "kind=directional x=-0.4 y=0.3 z=1"),
    );
    holds(
        "beveled square, turned",
        &on(square, "kind=directional x=-0.4 y=0.3 z=1"),
    );
    holds(
        "beveled title, hard shadow",
        &on(title, "kind=directional x=-0.4 y=0.3 z=1 shadow=1"),
    );
    holds(
        "beveled title, soft shadow",
        &on(title, "kind=directional x=-0.4 y=0.3 z=1 shadow=1 size=4"),
    );
    holds(
        "beveled square, soft shadow",
        &on(square, "x=0.4 y=-0.3 z=-0.8 shadow=0.8 size=0.1"),
    );
}

#[test]
fn round_bevels_hold_to_the_cpu() {
    let on = |set: &str, light: &str| {
        format!(
            "  track V1 video\n    clip w gen=solid@1 at=0f dur=24f\n      set color=#808080 three_d=true z=0.5\n  track V2 video\n    clip t {set}\n  track V3 video\n    clip l gen=light@1 at=0f dur=24f\n      set {light}\n"
        )
    };
    let title = "gen=title@1 at=0f dur=24f\n      set text=\"Cut\" size=0.3 three_d=true depth=0.1 bevel=0.03 bevel_profile=round";
    let square = "gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true scale=0.4 depth=0.2 bevel=0.04 bevel_profile=round rotate_y=30 rotate_x=-20";
    holds(
        "round title, lit",
        &on(title, "kind=directional x=-0.4 y=0.3 z=1"),
    );
    holds(
        "round square, turned",
        &on(square, "kind=directional x=-0.4 y=0.3 z=1"),
    );
    holds(
        "round title, point light",
        &on(title, "x=0.3 y=-0.2 z=-0.7"),
    );
    holds(
        "round title, hard shadow",
        &on(title, "kind=directional x=-0.4 y=0.3 z=1 shadow=1"),
    );
    holds(
        "round title, soft shadow",
        &on(title, "kind=directional x=-0.4 y=0.3 z=1 shadow=1 size=4"),
    );
    holds(
        "round square, soft shadow",
        &on(square, "x=0.4 y=-0.3 z=-0.8 shadow=0.8 size=0.1"),
    );
}

#[test]
fn bevels_scaled_unevenly_hold_to_the_cpu() {
    let on = |set: &str, light: &str| {
        format!(
            "  track V1 video\n    clip w gen=solid@1 at=0f dur=24f\n      set color=#808080 three_d=true z=0.5\n  track V2 video\n    clip t {set}\n  track V3 video\n    clip l gen=light@1 at=0f dur=24f\n      set {light}\n"
        )
    };
    let square = |profile: &str, rest: &str| {
        format!("gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true scale_x=0.7 scale_y=0.25 depth=0.2 bevel=0.04 bevel_profile={profile} {rest}")
    };
    let title = |profile: &str| {
        format!("gen=title@1 at=0f dur=24f\n      set text=\"Cut\" size=0.3 three_d=true depth=0.1 bevel=0.03 bevel_profile={profile} scale_x=1.5 scale_y=0.7")
    };
    // A size at which a solid's depth comes out as all but a whole number of pixels: a step more or
    // less through it, between 32 and 64 bits, shows along an edge that is turned.
    holds(
        "beveled, with a depth of all but a whole number",
        &on(
            "gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true scale=0.41833 depth=0.2 bevel=0.04 rotation=15",
            "kind=directional x=-0.4 y=0.3 z=1",
        ),
    );
    for profile in ["flat", "round"] {
        holds(
            &format!("{profile} square, uneven"),
            &on(&square(profile, ""), "kind=directional x=-0.4 y=0.3 z=1"),
        );
        holds(
            &format!("{profile} square, uneven and turned"),
            &on(
                &square(profile, "rotate_y=30 rotate_x=-20 rotation=15"),
                "kind=directional x=-0.4 y=0.3 z=1",
            ),
        );
        holds(
            &format!("{profile} title, uneven, soft shadow"),
            &on(
                &title(profile),
                "kind=directional x=-0.4 y=0.3 z=1 shadow=1 size=4",
            ),
        );
    }
}

#[test]
fn a_light_all_around_holds_to_the_cpu() {
    let around = "  track V9 video enabled=false\n    clip e gen=shape@1 at=0f dur=24f\n      set kind=ellipse width=0.6 height=0.9 fill=#ff8000\n";
    holds(
        "environment on flat clips",
        &format!(
            "  track V1 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true scale=0.5 rotate_y=35\n  track V2 video\n    clip l gen=light@1 at=0f dur=24f\n      set kind=environment image=V9 intensity=1.5\n{around}"
        ),
    );
    holds(
        "environment on a solid",
        &format!(
            "  track V1 video\n    clip t gen=title@1 at=0f dur=24f\n      set text=\"Lit\" size=0.4 three_d=true depth=0.1 rotate_y=30\n  track V2 video\n    clip l gen=light@1 at=0f dur=24f\n      set kind=environment image=V9\n{around}"
        ),
    );
    holds(
        "environment on a mesh",
        &format!(
            "  track V1 video\n    clip m gen=mesh@1 at=0f dur=24f\n      set kind=sphere width=0.5 height=0.5 length=0.5 color=#ffffff\n  track V2 video\n    clip l gen=light@1 at=0f dur=24f\n      set kind=environment image=V9 intensity=1.4\n{around}"
        ),
    );
}

#[test]
fn what_goes_into_a_clip_in_depth_holds_to_the_cpu() {
    holds(
        "effect and mask on a clip in depth",
        "  track V1 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true scale=0.7 rotate_y=30\n      fx kernel.fx@1 stdlib=\"grade.basic\" p0=-0.5\n      mask m ellipse=0.5,0.5,0.3,0.4 feather=8\n  track V2 video\n    clip l gen=light@1 at=0f dur=24f\n      set x=0.2 z=-0.5 shadow=1\n",
    );
    holds(
        "a sequence drawn in depth, itself in depth",
        "  track V1 video\n    clip n seq=inner src=0f at=0f dur=24f\n      set three_d=true rotate_y=25 scale=0.8\n  track V2 video\n    clip l gen=light@1 at=0f dur=24f\n      set kind=directional x=0.3 z=1 shadow=1\nsequence inner rate=24 size=960x540 audio=48000\n  track V1 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#40c040 three_d=true scale=0.5 rotate_x=30\n  track V2 video\n    clip b gen=title@1 at=0f dur=24f\n      set text=\"In\" size=0.3 three_d=true z=-0.2\n",
    );
}

#[test]
fn a_scene_laid_over_its_take_is_the_cpus_where_a_model_films_of_it() {
    if gauge_gpu::shared().is_none() {
        eprintln!("no GPU here");
        return;
    }
    // A take, and over it a scene of a sign with a car before it, the car as `car` says.
    let over = |car: &str| {
        format!(
            concat!(
                "sequence s2 rate=24 size=960x540 audio=48000\n",
                "  track V1 video\n    clip take gen=solid@1 at=0f dur=24f\n      set color=#00ff00\n",
                "  track V2 video\n    clip world seq=s1 src=0f at=0f dur=24f\n",
                "sequence s1 rate=24 size=960x540 audio=48000\n",
                "  track V1 video\n    clip sign gen=solid@1 at=0f dur=24f\n",
                "      set color=#ffff00 three_d=true z=1 scale=0.5\n",
                "  track V2 video\n    clip car gen=solid@1 at=0f dur=24f\n",
                "      set color=#ff0000 three_d=true x=0.12 scale=0.2{}\n",
            ),
            car
        )
    };
    let at = Rate::FPS_24.time_of(12);
    // With nothing of it a model's, the GPU draws it.
    assert!(compositor(&over(""), Accel::Always).draws_on_gpu(at, 1.0));
    // What a model films leaves its place clear, which the CPU does: the frame is the CPU's,
    // and the take shows where the car is.
    let filmed = over(" filmed=true");
    let gpu = compositor(&filmed, Accel::Always);
    assert!(!gpu.draws_on_gpu(at, 1.0));
    let frame = gpu.frame(at, 1.0);
    assert_eq!(frame, compositor(&filmed, Accel::Never).frame(at, 1.0));
    let car = ((540 * 960 / 2 + 480 + 115) * 4) as usize;
    assert_eq!(frame.rgba[car..car + 3], [0, 255, 0]);
}

#[test]
fn a_clip_in_depth_in_hdr_holds_to_the_cpu() {
    for color in ["rec2100-pq", "rec2100-hlg"] {
        holds(
            color,
            &format!(
                "sequence s1 rate=24 size=960x540 audio=48000 color={color}\n  track V1 video\n    clip w gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true\n  track V2 video\n    clip s {SQUARE}\n  track V3 video\n    clip l gen=light@1 at=0f dur=24f\n      set kind=directional x=0.2 z=1 shadow=1 size=5 intensity=2\n"
            ),
        );
    }
}

/// What a camera's blur has to hold: a scene, with a camera over it.
fn focused(camera: &str, clips: &str) -> String {
    format!(
        "{clips}  track V9 video\n    clip cam gen=camera@1 at=0f dur=24f\n      set {camera}\n"
    )
}

#[test]
fn a_cameras_blur_holds_to_the_cpu() {
    let square = |set: &str| {
        format!(
            "  track V1 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true {set}\n"
        )
    };
    holds(
        "focus flat",
        &focused("aperture=0.03", &square("z=0.5 scale=0.6")),
    );
    holds(
        "focus wide, one level",
        &focused("aperture=0.1", &square("z=2 scale=0.6")),
    );
    holds(
        "focus turned, many levels",
        &focused("aperture=0.05", &square("rotate_y=60 scale=0.6")),
    );
    holds(
        "focus racked to a plane",
        &focused("aperture=0.1 focus=0.5", &square("z=0.5 scale=0.6")),
    );
    holds(
        "focus off the frame's edge",
        &focused("aperture=0.05", &square("z=0.5 scale=2")),
    );
    holds(
        "focus, plane past the camera",
        &focused("aperture=0.05", &square("rotate_y=85 scale=2 z=-0.2")),
    );
    holds(
        "focus, camera moved",
        &focused(
            "aperture=0.05 focus=0.3 x=0.1 z=-0.2 pan=10 tilt=-5 roll=8",
            &square("rotate_x=25 scale=0.7"),
        ),
    );
    holds(
        "focus on a title, turned",
        &focused(
            "aperture=0.08",
            "  track V1 video\n    clip t gen=title@1 at=0f dur=24f\n      set text=\"Far\" size=0.3 three_d=true rotate_y=50\n",
        ),
    );
}

#[test]
fn a_cameras_blur_through_more_holds_to_the_cpu() {
    holds(
        "focus, two apart",
        &focused(
            "aperture=0.05",
            "  track V1 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true z=0.6\n  track V2 video\n    clip b gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true scale=0.3 z=-0.2\n",
        ),
    );
    holds(
        "focus, two crossing",
        &focused(
            "aperture=0.05",
            "  track V1 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#ff0000 three_d=true scale=0.6 z=0.1 rotate_y=45\n  track V2 video\n    clip b gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true scale=0.6 rotate_y=-30\n",
        ),
    );
    holds(
        "focus on a deep title",
        &focused(
            "aperture=0.05",
            "  track V1 video\n    clip t gen=title@1 at=0f dur=24f\n      set text=\"Deep\" size=0.3 three_d=true depth=0.1 rotate_y=30 z=0.3\n  track V2 video\n    clip l gen=light@1 at=0f dur=24f\n      set kind=directional x=-0.4 y=0.3 z=1\n",
        ),
    );
    holds(
        "focus, beveled, soft shadow",
        &focused(
            "aperture=0.04",
            "  track V1 video\n    clip w gen=solid@1 at=0f dur=24f\n      set color=#808080 three_d=true z=0.5\n  track V2 video\n    clip t gen=title@1 at=0f dur=24f\n      set text=\"Cut\" size=0.3 three_d=true depth=0.1 bevel=0.03\n  track V3 video\n    clip l gen=light@1 at=0f dur=24f\n      set kind=directional x=-0.4 y=0.3 z=1 shadow=1 size=4\n",
        ),
    );
    holds(
        "focus, half there, blended",
        &focused(
            "aperture=0.06",
            "  track V1 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#40c040\n  track V2 video\n    clip b gen=solid@1 at=0f dur=24f\n      set color=#ff8000 three_d=true scale=0.5 z=0.8 opacity=0.5 blend=screen\n",
        ),
    );
    holds(
        "focus in hdr",
        "sequence s1 rate=24 size=960x540 audio=48000 color=rec2100-pq\n  track V1 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true scale=0.5 z=0.5 rotate_y=30\n  track V2 video\n    clip l gen=light@1 at=0f dur=24f\n      set kind=directional z=1 intensity=2\n  track V9 video\n    clip cam gen=camera@1 at=0f dur=24f\n      set aperture=0.05\n",
    );
    holds(
        "focus in a sequence in depth",
        "  track V1 video\n    clip n seq=inner src=0f at=0f dur=24f\n      set three_d=true rotate_y=25 scale=0.8\nsequence inner rate=24 size=960x540 audio=48000\n  track V1 video\n    clip a gen=solid@1 at=0f dur=24f\n      set color=#40c040 three_d=true scale=0.5 z=0.5\n  track V2 video\n    clip cam gen=camera@1 at=0f dur=24f\n      set aperture=0.05\n",
    );
    holds(
        "focus on a 3d mesh over empty sky",
        &focused(
            "aperture=0.04 focus=0.0",
            "  track V1 video\n    clip bg gen=solid@1 at=0f dur=24f\n      set color=#101828\n  track V2 video\n    clip b gen=mesh@1 at=0f dur=24f\n      set kind=sphere width=0.25 height=0.25 length=0.25 color=#ff2e88 x=-0.25 y=-0.15 z=-0.12\n  track V3 video\n    clip c gen=mesh@1 at=0f dur=24f\n      set kind=tube width=0.18 height=0.35 length=0.18 color=#ffb838 x=0.25 y=0.1 z=0.25\n  track V4 video\n    clip l gen=light@1 at=0f dur=24f\n      set kind=directional x=-0.4 y=-0.5 z=1\n",
        ),
    );
}

#[test]
fn generators_that_reach_past_their_frame_hold_to_the_cpu() {
    // A bar and a line of words wider than the frame, two back, and a floor that reaches under the
    // camera and back toward the horizon, each drawn on a picture that goes past its frame.
    let reaching = concat!(
        "  track V1 video\n    clip floor gen=shape@1 at=0f dur=24f\n",
        "      set width=6 height=8 fill=#4080ff three_d=true rotate_x=90 y=0.35 z=3\n",
        "  track V2 video\n    clip bar gen=shape@1 at=0f dur=24f\n",
        "      set width=3 height=0.3 fill=#ff4040 three_d=true z=2 y=-0.3\n",
        "  track V3 video\n    clip words gen=title@1 at=0f dur=24f\n",
        "      set text=\"A line of words wider than the frame\" size=0.12 three_d=true z=2 y=0.1\n",
    );
    holds("past the frame", reaching);
    // Cut by a mask and a crop where they are on the frame.
    let cut = concat!(
        "  track V1 video\n    clip bar gen=shape@1 at=0f dur=24f\n",
        "      set width=3 height=0.3 fill=#ff4040 three_d=true z=2 crop_l=0.3\n",
        "      mask k1 rect=0,0,0.8,1\n",
    );
    holds("past the frame, cut", cut);
    // Under a light that casts a shadow, all of each outline, out of sight or not.
    let lit = format!(
        "{reaching}  track V4 video\n    clip l gen=light@1 at=0f dur=24f\n      set kind=point y=-0.5 z=1 shadow=0.8\n"
    );
    holds("past the frame, shadowed", &lit);
}

#[test]
fn batched_meshes_masked_meshes_and_many_crossing_layers_hold_to_the_cpu() {
    // 1. A 3D mesh with a mask and a GPU effect under a shadow-casting light stays on GPU.
    let masked_mesh = concat!(
        "  track V1 video\n    clip floor gen=solid@1 at=0f dur=24f\n",
        "      set color=#a0a0a0 three_d=true rotate_x=-90 y=0.35 z=1.5 scale=4\n",
        "  track V2 video\n    clip b gen=mesh@1 at=0f dur=24f\n",
        "      set kind=sphere width=0.5 height=0.5 length=0.5 color=#ff6040 z=0.8\n",
        "      mask m ellipse=0.5,0.5,0.22,0.22 feather=4\n",
        "      fx kernel.fx@1 stdlib=\"grade.basic\" p0=0.4\n",
        "  track V3 video\n    clip l gen=light@1 at=0f dur=24f\n",
        "      set kind=directional x=0.3 y=0.8 z=0.6 shadow=0.9\n",
    );
    holds("masked & effected mesh", masked_mesh);

    // 2. Multiple crossing opaque meshes merged into a single Z-buffered GPU G-buffer batch
    //    under hard and soft shadows.
    let multi_mesh = |light: &str| {
        format!(
            concat!(
                "  track V1 video\n    clip floor gen=solid@1 at=0f dur=24f\n",
                "      set color=#b0a890 three_d=true rotate_x=-90 y=0.4 z=2 scale=8\n",
                "  track V2 video\n    clip m1 gen=mesh@1 at=0f dur=24f\n",
                "      set kind=box width=0.45 height=0.45 length=0.45 color=#c04030 x=-0.25 y=0.15 z=1.1 rotate_y=25\n",
                "  track V3 video\n    clip m2 gen=mesh@1 at=0f dur=24f\n",
                "      set kind=sphere width=0.45 height=0.45 length=0.45 color=#3060c0 x=0.05 y=0.15 z=0.9\n",
                "  track V4 video\n    clip m3 gen=mesh@1 at=0f dur=24f\n",
                "      set kind=tube width=0.3 height=0.5 length=0.3 color=#40a050 x=0.28 y=0.12 z=1.2\n",
                "  track V5 video\n    clip l gen=light@1 at=0f dur=24f\n",
                "      set {light}\n",
                "  track V6 video\n    clip amb gen=light@1 at=0f dur=24f\n",
                "      set kind=ambient intensity=0.3\n",
            ),
            light = light
        )
    };
    holds(
        "batched meshes hard shadow",
        &multi_mesh("kind=directional x=0.35 y=1 z=0.45 shadow=0.9"),
    );
    holds(
        "batched meshes soft shadow",
        &multi_mesh("kind=directional x=0.35 y=1 z=0.45 shadow=0.9 size=4"),
    );

    // 3. More than MOST_LAYERS (15) crossing 3D planes force chunked `by_depth_into` merging.
    let mut many = String::new();
    for i in 0..18 {
        let track = i + 1;
        let x = -0.35 + (i as f64) * 0.042;
        let z = 0.2 + ((i % 3) as f64) * 0.05;
        let rot = if i % 2 == 0 { 42 } else { -38 };
        let r = 80 + (i * 9) % 160;
        let g = 60 + (i * 17) % 170;
        let b = 220 - (i * 8) % 160;
        many.push_str(&format!(
            "  track V{track} video\n    clip p{track} gen=solid@1 at=0f dur=24f\n      set color=#{r:02x}{g:02x}{b:02x} three_d=true scale=0.32 x={x:.3} z={z:.3} rotate_y={rot}\n"
        ));
    }
    holds("18 crossing 3d planes", &many);
}

#[test]
fn mesh_ai_guide_passes_hold_to_the_cpu() {
    // Crossing multi-mesh scene with animated camera and moving mesh covering all 5 AI-render
    // guide passes directly through the GPU compute tile-binned rasterizer (`raster_guide`).
    let scene = concat!(
        "  track V1 video\n    clip floor gen=solid@1 at=0f dur=24f\n",
        "      set color=#a0a0a0 three_d=true rotate_x=-90 y=0.35 z=1.8 scale=6\n",
        "  track V2 video\n    clip m1 gen=mesh@1 at=0f dur=24f\n",
        "      set kind=box width=0.4 height=0.4 length=0.4 color=#c04030 x={0f:-0.35 24f:-0.05} y=0.12 z=0.8 rotate_y=25\n",
        "  track V3 video\n    clip m2 gen=mesh@1 at=0f dur=24f\n",
        "      set kind=sphere width=0.32 height=0.32 length=0.32 color=#3060c0 x=0.05 y=0.14 z=0.15\n",
        "  track V4 video\n    clip m3 gen=mesh@1 at=0f dur=24f\n",
        "      set kind=tube width=0.28 height=0.46 length=0.28 color=#40a050 x=0.26 y=0.10 z=1.5\n",
        "  track V5 video\n    clip cam gen=camera@1 at=0f dur=24f\n",
        "      set x={0f:-0.08 24f:0.08}\n",
    );
    holds_pass("mesh guide ids", scene, Pass::Ids);
    holds_pass("mesh guide depth", scene, Pass::Depth);
    holds_pass("mesh guide relative", scene, Pass::Relative);
    holds_pass("mesh guide normals", scene, Pass::Normals);
    holds_pass("mesh guide clay", scene, Pass::Clay);
    holds_pass("mesh guide motion", scene, Pass::Motion);
}

#[test]
fn simultaneous_multi_aov_passes_match_individual_draws() {
    if gauge_gpu::shared().is_none() {
        eprintln!("multi-aov: no GPU here");
        return;
    }
    let body = concat!(
        "  track V1 video\n    clip floor gen=solid@1 at=0f dur=24f\n",
        "      set color=#a0a0a0 three_d=true rotate_x=-90 y=0.35 z=1.8 scale=6\n",
        "  track V2 video\n    clip m1 gen=mesh@1 at=0f dur=24f\n",
        "      set kind=box width=0.4 height=0.4 length=0.4 color=#c04030 x={0f:-0.35 24f:-0.05} y=0.12 z=0.8 rotate_y=25\n",
        "  track V3 video\n    clip m2 gen=mesh@1 at=0f dur=24f\n",
        "      set kind=sphere width=0.32 height=0.32 length=0.32 color=#3060c0 x=0.05 y=0.14 z=0.15\n",
        "  track V4 video\n    clip m3 gen=mesh@1 at=0f dur=24f\n",
        "      set kind=tube width=0.28 height=0.46 length=0.28 color=#40a050 x=0.26 y=0.10 z=1.5\n",
        "  track V5 video\n    clip sun gen=light@1 at=0f dur=24f\n",
        "      set kind=directional x=0.35 y=1 z=0.45 shadow=0.9\n",
        "  track V6 video\n    clip cam gen=camera@1 at=0f dur=24f\n",
        "      set x={0f:-0.08 24f:0.08}\n",
    );
    let text = format!(
        "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=960x540 audio=48000\n{body}"
    );
    let project = parse_document(&text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    let specs: Vec<(&str, ComposeOptions)> = vec![
        (
            "picture",
            ComposeOptions {
                pass: Pass::Picture,
                accel: Accel::Always,
                frame_folder: None,
                keep_frames: false,
                ..ComposeOptions::default()
            },
        ),
        (
            "ids",
            ComposeOptions {
                pass: Pass::Ids,
                hard_edges: true,
                accel: Accel::Always,
                frame_folder: None,
                keep_frames: false,
                ..ComposeOptions::default()
            },
        ),
        (
            "depth",
            ComposeOptions {
                pass: Pass::Depth,
                accel: Accel::Always,
                frame_folder: None,
                keep_frames: false,
                ..ComposeOptions::default()
            },
        ),
        (
            "relative",
            ComposeOptions {
                pass: Pass::Relative,
                accel: Accel::Always,
                frame_folder: None,
                keep_frames: false,
                ..ComposeOptions::default()
            },
        ),
        (
            "normals",
            ComposeOptions {
                pass: Pass::Normals,
                accel: Accel::Always,
                frame_folder: None,
                keep_frames: false,
                ..ComposeOptions::default()
            },
        ),
        (
            "motion",
            ComposeOptions {
                pass: Pass::Motion,
                accel: Accel::Always,
                frame_folder: None,
                keep_frames: false,
                ..ComposeOptions::default()
            },
        ),
        (
            "matte m2",
            ComposeOptions {
                pass: Pass::Ids,
                hard_edges: true,
                matte: vec!["m2".to_owned()],
                accel: Accel::Always,
                frame_folder: None,
                keep_frames: false,
                ..ComposeOptions::default()
            },
        ),
    ];
    let compositors: Vec<Compositor> = specs
        .iter()
        .map(|(_, opts)| Compositor::new(&project, Catalog::builtin(), opts).expect("composes"))
        .collect();
    let refs: Vec<&Compositor> = compositors.iter().collect();
    let at = Rate::FPS_24.time_of(12);

    let batch = Compositor::frame_passes_on_gpu(&refs, at, 1.0);
    assert_eq!(batch.len(), specs.len());
    for ((name, _), (comp, drawn)) in specs.iter().zip(compositors.iter().zip(batch)) {
        let drawn = drawn.unwrap_or_else(|| panic!("{name} fell back to CPU in multi-AOV batch"));
        let solo = comp
            .frame_on_gpu(at, 1.0)
            .unwrap_or_else(|| panic!("{name} fell back to CPU solo"));
        assert_eq!(
            (drawn.width, drawn.height),
            (solo.width, solo.height),
            "{name} size mismatch"
        );
        assert!(
            drawn.rgba == solo.rgba,
            "{name} multi-AOV output diverged from solo GPU pass"
        );
    }

    // 16-bit simultaneous batch matches individual 16-bit draws byte-for-byte.
    let batch16 = Compositor::draw_passes16(&refs, at, 1.0);
    for ((name, _), (comp, drawn16)) in specs.iter().zip(compositors.iter().zip(batch16)) {
        let solo16 = comp.frame16(at, 1.0);
        assert!(
            drawn16.rgba == solo16.rgba,
            "{name} 16-bit multi-AOV diverged from solo frame16"
        );
    }

    // Mixed-format batch (`Rgba8` color/IDs/normals/motion/matte + `Grey16` Depth/Relative, plus
    // `Grey10` Depth/Relative) matches individual `frame16` + grey extraction byte-for-byte.
    for depth_fmt in [
        gauge_compose::PassOutput::Grey16,
        gauge_compose::PassOutput::Grey10,
    ] {
        let formats: Vec<gauge_compose::PassOutput> = specs
            .iter()
            .map(|(_, opts)| {
                if matches!(opts.pass, Pass::Depth | Pass::Relative) {
                    depth_fmt
                } else {
                    gauge_compose::PassOutput::Rgba8
                }
            })
            .collect();
        let mixed = Compositor::draw_passes_as(&refs, &formats, at, 1.0);
        for ((name, _), ((comp, fmt), drawn)) in specs
            .iter()
            .zip(compositors.iter().zip(&formats).zip(mixed))
        {
            let solo = comp.frame_as(at, 1.0, *fmt);
            assert!(
                drawn.rgba == solo.rgba,
                "{name} mixed ({fmt:?}) multi-AOV diverged from solo frame_as"
            );
            if matches!(
                fmt,
                gauge_compose::PassOutput::Grey16 | gauge_compose::PassOutput::Grey10
            ) {
                let solo16 = comp.frame16(at, 1.0);
                let ten = *fmt == gauge_compose::PassOutput::Grey10;
                let expected_grey: Vec<u8> = solo16
                    .rgba
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .flat_map(|px| {
                        let g = u16::from_le_bytes([px[0], px[1]]);
                        let g = if ten {
                            ((u32::from(g) * 1023 + 32_767) / 65_535) as u16
                        } else {
                            g
                        };
                        g.to_le_bytes()
                    })
                    .collect();
                assert!(
                    drawn.rgba == expected_grey,
                    "{name} ({fmt:?}) diverged from frame16 grey extraction"
                );
            }
        }
    }
}

#[test]
fn tlas_multi_mesh_hard_and_soft_shadows_hold_to_the_cpu() {
    let mut tracks = String::from(
        "  track V1 video\n    clip floor gen=solid@1 at=0f dur=24f\n      set color=#a8a8a8 three_d=true rotate_x=-90 y=0.35 z=2.2 scale=8\n",
    );
    let mut track_idx = 2;
    for row in 0..4 {
        for col in 0..4 {
            let x = -0.54 + col as f64 * 0.36;
            let z = 0.25 + row as f64 * 0.60;
            let h = 0.28 + ((row + col) % 3) as f64 * 0.12;
            let y = 0.35 - h * 0.5;
            let kind = match (row + col) % 3 {
                0 => "box",
                1 => "tube",
                _ => "sphere",
            };
            tracks.push_str(&format!(
                "  track V{track_idx} video\n    clip m{track_idx} gen=mesh@1 at=0f dur=24f\n      set kind={kind} width=0.14 height={h:.2} length=0.14 color=#c06040 x={x:.2} y={y:.2} z={z:.2}\n"
            ));
            track_idx += 1;
        }
    }
    let hard_scene = format!(
        "{tracks}  track V{track_idx} video\n    clip sun gen=light@1 at=0f dur=24f\n      set kind=directional x=0.45 y=1 z=0.35 shadow=1.0\n  track V{} video\n    clip cam gen=camera@1 at=0f dur=24f\n      set y=-0.35 z=-0.8 tilt=-14\n",
        track_idx + 1
    );
    holds("tlas 16-mesh hard directional shadows", &hard_scene);

    let soft_dir_scene = format!(
        "{tracks}  track V{track_idx} video\n    clip sun gen=light@1 at=0f dur=24f\n      set kind=directional x=0.45 y=1 z=0.35 shadow=1.0 size=8\n  track V{} video\n    clip cam gen=camera@1 at=0f dur=24f\n      set y=-0.35 z=-0.8 tilt=-14\n",
        track_idx + 1
    );
    holds("tlas 16-mesh soft directional shadows", &soft_dir_scene);

    let soft_point_scene = format!(
        "{tracks}  track V{track_idx} video\n    clip lamp gen=light@1 at=0f dur=24f\n      set kind=point x=0.15 y=-0.45 z=0.70 intensity=1.4 shadow=1.0 size=0.09\n  track V{} video\n    clip cam gen=camera@1 at=0f dur=24f\n      set y=-0.35 z=-0.8 tilt=-14\n",
        track_idx + 1
    );
    holds("tlas 16-mesh soft point shadows", &soft_point_scene);
}

#[test]
fn pbr_metallic_roughness_emissive_holds_to_the_cpu_and_conserves_white_furnace_energy() {
    // 1. White-furnace energy conservation: pure white conductor (`metallic=1`, `albedo=#ffffff`)
    //    inside a unit ambient dome must retain >=95% energy across all roughness levels via
    //    Turquin (2019) multi-scattering compensation (single-scattering GGX loses ~32% at r=0.9).
    let at = Rate::FPS_24.time_of(0);
    for roughness in [0.1_f64, 0.35, 0.65, 0.9] {
        let doc = format!(
            concat!(
                "gauge 1\nproject name=\"furnace\"\n",
                "sequence s1 rate=24 size=160x90 audio=48000\n",
                "  track V1 video\n",
                "    clip ball gen=mesh@1 at=0f dur=24f\n",
                "      set kind=sphere width=0.6 height=0.6 length=0.6 color=#ffffff metallic=1 roughness={roughness} z=0.2\n",
                "  track V2 video\n",
                "    clip dome gen=light@1 at=0f dur=24f\n",
                "      set kind=ambient intensity=1.0\n",
            ),
            roughness = roughness
        );
        let project = parse_document(&doc, Catalog::builtin()).unwrap().project;
        let cpu = Compositor::new(
            &project,
            Catalog::builtin(),
            &ComposeOptions {
                accel: Accel::Never,
                keep_frames: false,
                frame_folder: None,
                ..Default::default()
            },
        )
        .unwrap();
        let frame = cpu.frame(at, 1.0);
        let center = (45 * 160 + 80) * 4;
        let r = frame.rgba[center];
        let g = frame.rgba[center + 1];
        let b = frame.rgba[center + 2];
        assert!(
            r >= 245 && g >= 245 && b >= 245,
            "white furnace energy loss at roughness={roughness}: rgb=({r},{g},{b})"
        );
    }

    // 2. Full PBR scene: metallic chrome extruded 3D title + glossy dielectric sphere + brushed
    //    gold box + HDR emissive neon ring under directional, point, and ambient lights.
    let pbr_scene = concat!(
        "  track V1 video\n",
        "    clip floor gen=solid@1 at=0f dur=24f\n",
        "      set color=#283040 three_d=true rotate_x=-90 y=0.38 z=1.6 scale=6 roughness=0.45 metallic=0.2\n",
        "  track V2 video\n",
        "    clip title gen=title@1 at=0f dur=24f\n",
        "      set text=\"PBR\" size=0.28 color=#d8e4f4 three_d=true depth=0.12 bevel=0.025 bevel_profile=round rotate_y=22 z=0.2 metallic=0.92 roughness=0.18\n",
        "  track V3 video\n",
        "    clip orb gen=mesh@1 at=0f dur=24f\n",
        "      set kind=sphere width=0.28 height=0.28 length=0.28 color=#ff3060 x=-0.34 y=0.18 z=0.4 roughness=0.15 metallic=0.0\n",
        "  track V4 video\n",
        "    clip gold gen=mesh@1 at=0f dur=24f\n",
        "      set kind=box width=0.26 height=0.26 length=0.26 color=#f5c451 x=0.34 y=0.18 z=0.45 rotate_y=-28 roughness=0.32 metallic=0.95\n",
        "  track V5 video\n",
        "    clip neon gen=shape@1 at=0f dur=24f\n",
        "      set kind=ellipse width=0.55 height=0.55 fill=#00000000 stroke=#00f0ff stroke_width=0.025 three_d=true z=0.65 emissive=2.8 roughness=0.5\n",
        "  track V6 video\n",
        "    clip key gen=light@1 at=0f dur=24f\n",
        "      set kind=directional x=0.45 y=-0.6 z=0.8 intensity=1.6 shadow=0.8\n",
        "  track V7 video\n",
        "    clip rim gen=light@1 at=0f dur=24f\n",
        "      set kind=point x=-0.5 y=-0.3 z=-0.2 color=#88ccff intensity=1.4 size=0.08\n",
        "  track V8 video\n",
        "    clip amb gen=light@1 at=0f dur=24f\n",
        "      set kind=ambient intensity=0.22\n",
    );
    holds("pbr chrome, glossy dielectric, gold & emissive", pbr_scene);

    // 3. Unlit scene with emissive > 0 still boosts radiance identically on CPU and GPU.
    let emissive_unlit = concat!(
        "  track V1 video\n",
        "    clip glow gen=solid@1 at=0f dur=24f\n",
        "      set color=#206080 three_d=true scale=0.5 emissive=2.5\n",
    );
    holds("unlit emissive 3d plane", emissive_unlit);
}

#[test]
fn multiscale_anamorphic_hdr_bloom_and_edf_outline_border_hold_to_the_cpu() {
    // 1. HDR emissive 3D scene -> adjustment layer `kernel.fx@1 op=bloom` (circular & anamorphic streak).
    let bloom_base = concat!(
        "  track V1 video\n",
        "    clip bg gen=solid@1 at=0f dur=24f\n",
        "      set color=#0a0e18\n",
        "  track V2 video\n",
        "    clip neon gen=shape@1 at=0f dur=24f\n",
        "      set kind=ellipse width=0.22 height=0.22 fill=#ff2e88 three_d=true z=0.1 emissive=4.5\n",
        "  track V3 video\n",
        "    clip adj gen=adjustment@1 at=0f dur=24f\n",
    );
    holds(
        "kernel.fx op=bloom circular veiling glare",
        &format!("{bloom_base}      fx kernel.fx@1 op=bloom p0=0.8 p1=0.4 p2=1.1 p3=28 p4=0.0\n"),
    );
    holds(
        "kernel.fx op=bloom anamorphic tinted streak",
        &format!(
            "{bloom_base}      fx kernel.fx@1 op=bloom p0=0.75 p1=0.45 p2=1.2 p3=32 p4=0.85 c0=#66e0ff\n"
        ),
    );

    // 2. Mask-aware EDF outline border (`border_mode=outline`) vs legacy backing card (`frame`).
    let outline_scene = concat!(
        "  track V1 video\n",
        "    clip bg gen=solid@1 at=0f dur=24f\n",
        "      set color=#101624\n",
        "  track V2 video\n",
        "    clip card gen=solid@1 at=0f dur=24f\n",
        "      set color=#ee5533 scale=0.65 border=0.045 border_color=#00f0ff border_mode=outline\n",
        "      mask m ellipse=0.5,0.5,0.34,0.34 feather=3\n",
    );
    holds("edf mask-aware outline border", outline_scene);

    // Verify `border_mode=outline` leaves ellipse exterior corners un-bordered (unlike `frame`)
    // while drawing a crisp cyan outline just outside the masked ellipse boundary.
    let make_border_doc = |mode: &str| {
        format!(
            concat!(
                "gauge 1\nproject name=\"border\"\n",
                "sequence s1 rate=24 size=320x180 audio=48000\n",
                "  track V1 video\n",
                "    clip card gen=solid@1 at=0f dur=24f\n",
                "      set color=#ee5533 scale=0.8 border=0.05 border_color=#00f0ff border_mode={mode}\n",
                "      mask m ellipse=0.5,0.5,0.35,0.35\n",
            ),
            mode = mode
        )
    };
    let at = Rate::FPS_24.time_of(0);
    let draw_cpu = |mode: &str| {
        let p = parse_document(&make_border_doc(mode), Catalog::builtin())
            .unwrap()
            .project;
        Compositor::new(
            &p,
            Catalog::builtin(),
            &ComposeOptions {
                accel: Accel::Never,
                keep_frames: false,
                frame_folder: None,
                ..Default::default()
            },
        )
        .unwrap()
        .frame(at, 1.0)
    };
    let outline_frame = draw_cpu("outline");
    let frame_mode = draw_cpu("frame");
    // Top-left corner inside the clip's bounding box (x=65, y=35) is outside the ellipse:
    // `frame` fills it with cyan backing card; `outline` keeps it completely transparent/black!
    let corner_px = (35 * 320 + 65) * 4;
    assert!(
        frame_mode.rgba[corner_px + 2] > 200,
        "legacy frame mode should paint backing card at corner"
    );
    assert!(
        outline_frame.rgba[corner_px + 2] < 5,
        "outline mode must hug the ellipse rather than filling corner: {:?}",
        &outline_frame.rgba[corner_px..corner_px + 4]
    );
    // Right outside the horizontal ellipse edge (center x=160, radius≈0.8*0.35*320=89.6px -> x=254, y=90):
    // `outline` must glow bright cyan!
    let halo_px = (90 * 320 + 254) * 4;
    assert!(
        outline_frame.rgba[halo_px + 1] > 180 && outline_frame.rgba[halo_px + 2] > 200,
        "outline mode must draw cyan contour right outside ellipse edge: {:?}",
        &outline_frame.rgba[halo_px..halo_px + 4]
    );

    // 3. Benchmark 1080p multiscale anamorphic HDR bloom on GPU & check zero-NaN Karis firefly stability.
    let firefly_doc = concat!(
        "gauge 1\nproject name=\"bloom-bench\"\n",
        "sequence s1 rate=24 size=1920x1080 audio=48000\n",
        "  track V1 video\n",
        "    clip bg gen=solid@1 at=0f dur=24f\n",
        "      set color=#0a0e18\n",
        "  track V2 video\n",
        "    clip glint gen=shape@1 at=0f dur=24f\n",
        "      set kind=ellipse width=0.004 height=0.004 fill=#ffffff three_d=true z=0.1 emissive=15.0\n",
        "  track V3 video\n",
        "    clip adj gen=adjustment@1 at=0f dur=24f\n",
        "      fx kernel.fx@1 op=bloom p0=0.8 p1=0.5 p2=1.0 p3=32 p4=0.75 c0=#66e0ff\n",
    );
    let project = parse_document(firefly_doc, Catalog::builtin())
        .unwrap()
        .project;
    let gpu = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Always,
            keep_frames: false,
            frame_folder: None,
            ..Default::default()
        },
    )
    .unwrap();
    let _warm = gpu.frame(at, 1.0);
    let t0 = std::time::Instant::now();
    let out = gpu.frame(at, 1.0);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let center = (540 * 1920 + 960) * 4;
    let streak = (540 * 1920 + 1010) * 4;
    assert!(
        out.rgba[center] > 200 && out.rgba[streak + 2] > out.rgba[streak],
        "expected bright core and cyan horizontal anamorphic streak"
    );
    eprintln!(
        "[bench] 1080p HDR emissive=15 + anamorphic kernel.fx@1 op=bloom GPU frame = {ms:.1} ms"
    );
}

#[test]
fn procedural_patterns_cel_ink_and_nested_dag_memo_match_cpu_and_gpu() {
    let at = Rate::FPS_24.time_of(0);
    let draw = |doc: &str, accel: Accel| {
        let project = parse_document(doc, Catalog::builtin()).unwrap().project;
        Compositor::new(
            &project,
            Catalog::builtin(),
            &ComposeOptions {
                accel,
                keep_frames: false,
                frame_folder: None,
                ..Default::default()
            },
        )
        .unwrap()
        .frame(at, 1.0)
    };
    let max_channel_diff = |a: &gauge_compose::Frame, b: &gauge_compose::Frame| -> u8 {
        assert_eq!((a.width, a.height), (b.width, b.height));
        a.rgba
            .iter()
            .zip(&b.rgba)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0)
    };

    // 1. Procedural `fill_kind=dots` and `fill_kind=triangles` CPU vs GPU parity + real contrast.
    for kind in ["dots", "triangles"] {
        let doc = format!(
            concat!(
                "gauge 1\nproject name=\"pattern_{kind}\"\n",
                "sequence s1 rate=24 size=192x192 audio=48000\n",
                "  track V1 video\n",
                "    clip bg gen=shape@1 at=0f dur=24f\n",
                "      set kind=rect width=1 height=1 fill=#ffd4e8 fill_2=#ff5ca8 fill_kind={kind} fill_cell=0.14 fill_line=0.04\n",
            ),
            kind = kind
        );
        let cpu = draw(&doc, Accel::Never);
        let gpu = draw(&doc, Accel::Always);
        let diff = max_channel_diff(&cpu, &gpu);
        assert!(
            diff <= 3,
            "fill_kind={kind} CPU/GPU mismatch: max_diff={diff}"
        );
        // Must actually render two distinct tones (both background fill and foreground pattern).
        let (mut min_g, mut max_g) = (255u8, 0u8);
        for px in cpu.rgba.as_chunks::<4>().0 {
            min_g = min_g.min(px[1]);
            max_g = max_g.max(px[1]);
        }
        assert!(
            max_g.saturating_sub(min_g) > 80,
            "fill_kind={kind} produced flat output (green range {min_g}..{max_g})"
        );
    }

    // 2. Native 3D `cel_bands` quantization + `ink`/`ink_color` outer silhouette & crease contours.
    let make_3d_doc = |cel: &str, ink: &str| {
        format!(
            concat!(
                "gauge 1\nproject name=\"cel_ink\"\n",
                "sequence s1 rate=24 size=200x200 audio=48000\n",
                "  track V1 video\n",
                "    clip cam gen=camera@1 at=0f dur=24f\n",
                "  track V2 video\n",
                "    clip amb gen=light@1 at=0f dur=24f\n",
                "      set kind=ambient intensity=0.25\n",
                "  track V3 video\n",
                "    clip key gen=light@1 at=0f dur=24f\n",
                "      set kind=directional intensity=1.1 x=-0.4 y=-0.4 z=-0.8\n",
                "  track V4 video\n",
                "    clip ball gen=mesh@1 at=0f dur=24f\n",
                "      set kind=sphere width=0.55 height=0.55 length=0.55 color=#ffe4d4 three_d=true z=1.2 roughness=0.7 cel_bands={cel} ink={ink} ink_color=#ff00cc\n",
            ),
            cel = cel,
            ink = ink
        )
    };
    let smooth_cpu = draw(&make_3d_doc("0", "0"), Accel::Never);
    let cel_cpu = draw(&make_3d_doc("3", "0"), Accel::Never);
    let cel_gpu = draw(&make_3d_doc("3", "0"), Accel::Always);
    assert!(
        max_channel_diff(&smooth_cpu, &cel_cpu) > 15,
        "cel_bands=3 must visibly quantize lighting compared to cel_bands=0"
    );
    let (cel_mean, cel_off, cel_most) = difference(&cel_gpu, &cel_cpu);
    assert!(
        cel_mean <= 0.5 && cel_off <= 0.005,
        "cel_bands=3 CPU/GPU mismatch: mean={cel_mean:.3}, off={:.3}%, max_diff={cel_most}",
        cel_off * 100.0
    );

    let inked_cpu = draw(&make_3d_doc("3", "0.025"), Accel::Never);
    let inked_gpu = draw(&make_3d_doc("3", "0.025"), Accel::Always);
    let magenta_pixels = |fr: &gauge_compose::Frame| -> usize {
        fr.rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 180 && px[1] < 40 && px[2] > 140 && px[3] > 180)
            .count()
    };
    assert_eq!(magenta_pixels(&cel_cpu), 0);
    assert!(
        magenta_pixels(&inked_cpu) > 300,
        "ink=0.025 must draw a visible magenta silhouette contour on CPU"
    );
    assert!(
        magenta_pixels(&inked_gpu) > 300,
        "ink=0.025 must draw a visible magenta silhouette contour on GPU"
    );
    // Compute PSNR between CPU and GPU inked frames (must exceed 38 dB).
    let mse: f64 = inked_cpu
        .rgba
        .iter()
        .zip(&inked_gpu.rgba)
        .map(|(&a, &b)| {
            let d = f64::from(a) - f64::from(b);
            d * d
        })
        .sum::<f64>()
        / inked_cpu.rgba.len() as f64;
    let psnr = if mse == 0.0 {
        99.0
    } else {
        10.0 * (255.0_f64 * 255.0 / mse).log10()
    };
    assert!(
        psnr > 38.0,
        "3D ink CPU/GPU parity PSNR too low: {psnr:.2} dB"
    );

    // 3. Per-frame nested-sequence DAG memoization: identical nested refs render identically on left & right.
    let memo_doc = concat!(
        "gauge 1\nproject name=\"dag_memo\"\n",
        "sequence main rate=24 size=256x128 audio=48000\n",
        "  track V1 video\n",
        "    clip left seq=inner at=0f dur=24f\n",
        "      set x=-0.25\n",
        "  track V2 video\n",
        "    clip right seq=inner at=0f dur=24f\n",
        "      set x=0.25\n",
        "sequence inner rate=24 size=128x128 audio=48000\n",
        "  track V1 video\n",
        "    clip cam gen=camera@1 at=0f dur=24f\n",
        "  track V2 video\n",
        "    clip ball gen=mesh@1 at=0f dur=24f\n",
        "      set kind=box width=0.5 height=0.5 length=0.5 color=#44ccee three_d=true z=1.2 rotate_y=25\n",
    );
    for accel in [Accel::Never, Accel::Always] {
        let fr = draw(memo_doc, accel);
        let mut left_right_max_diff = 0u8;
        let mut lit_px = 0usize;
        for y in 0..128usize {
            for x in 0..128usize {
                let li = (y * 256 + x) * 4;
                let ri = (y * 256 + (x + 128)) * 4;
                if fr.rgba[li + 2] > 100 {
                    lit_px += 1;
                }
                for c in 0..4 {
                    left_right_max_diff =
                        left_right_max_diff.max(fr.rgba[li + c].abs_diff(fr.rgba[ri + c]));
                }
            }
        }
        assert!(
            lit_px > 200,
            "expected visible 3D mesh in memoized nested sequence"
        );
        assert_eq!(
            left_right_max_diff, 0,
            "memoized duplicate nested sequence must match identically ({accel:?})"
        );
    }
}
