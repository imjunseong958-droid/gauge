//! A clip whose picture is a mesh: a thing with every side it has, placed and seen as a clip in
//! depth is, in the picture and in its passes.

use gauge_compose::{Accel, ComposeOptions, Compositor, Frame, MeshAovs, Pass, SurfacePixel};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Rate};

fn compositor(body: &str, pass: Pass) -> Compositor {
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
            pass,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
}

fn frame_at(body: &str, pass: Pass, frame: i64) -> Frame {
    compositor(body, pass).frame(Rate::FPS_24.time_of(frame), 1.0)
}

fn frame(body: &str, pass: Pass) -> Frame {
    frame_at(body, pass, 3)
}

fn pixel(frame: &Frame, x: u32, y: u32) -> [u8; 3] {
    let at = ((y * frame.width + x) * 4) as usize;
    [frame.rgba[at], frame.rgba[at + 1], frame.rgba[at + 2]]
}

fn lit(frame: &Frame, x: u32, y: u32) -> bool {
    pixel(frame, x, y).iter().any(|channel| *channel > 8)
}

/// Where what is drawn reaches: left, top, right, bottom, the last two past its last pixel.
fn reach(frame: &Frame) -> [u32; 4] {
    let (mut left, mut top, mut right, mut bottom) = (frame.width, frame.height, 0, 0);
    for y in 0..frame.height {
        for x in 0..frame.width {
            if lit(frame, x, y) {
                (left, top) = (left.min(x), top.min(y));
                (right, bottom) = (right.max(x + 1), bottom.max(y + 1));
            }
        }
    }
    [left, top, right, bottom]
}

/// Whether `reach` is `wanted`, to within a pixel either way.
fn reaches(reach: [u32; 4], wanted: [u32; 4]) -> bool {
    reach.iter().zip(wanted).all(|(a, b)| a.abs_diff(b) <= 1)
}

fn mesh(id: &str, track: u32, set: &str) -> String {
    format!("  track V{track} video\n    clip {id} gen=mesh@1 at=0f dur=24f\n      set {set}\n")
}

#[test]
fn a_mesh_is_as_large_as_it_says_where_its_clip_is() {
    // Thin as paper, its front is at z=0, where a frame height is the frame's: half the frame's
    // height across and a quarter down, about the middle.
    let thin = "kind=box width=0.5 height=0.25 length=0.0001 color=#ffffff";
    let there = reach(&frame(&mesh("thing", 1, thin), Pass::Picture));
    assert!(reaches(there, [115, 67, 205, 113]), "{there:?}");
    // Moved as a clip is, by shares of the frame, and scaled as one is.
    let moved = frame(
        &mesh("thing", 1, &format!("{thin} x=0.25 y=-0.25 scale=0.5")),
        Pass::Picture,
    );
    assert!(
        reaches(reach(&moved), [217, 33, 263, 56]),
        "{:?}",
        reach(&moved)
    );
    // Pushed back by as far as the default camera stands off, it is half the size.
    let back = frame(
        &mesh("thing", 1, &format!("{thin} z=1.3737387097273113")),
        Pass::Picture,
    );
    let [left, top, right, bottom] = reach(&back);
    assert!(
        (right - left).abs_diff(45) <= 1 && (bottom - top).abs_diff(23) <= 1,
        "{:?}",
        reach(&back)
    );
    // A ball is round, and a cylinder stands on its end with straight sides.
    let ball = frame(
        &mesh("thing", 1, "kind=sphere width=0.5 height=0.5 length=0.5"),
        Pass::Picture,
    );
    assert!(lit(&ball, 160, 90) && lit(&ball, 160, 50) && lit(&ball, 120, 90));
    assert!(!lit(&ball, 125, 55), "a ball has no corner");
    let can = frame(
        &mesh("thing", 1, "kind=tube width=0.5 height=0.5 length=0.5"),
        Pass::Picture,
    );
    assert!(lit(&can, 125, 55), "a cylinder's side goes straight up");
}

#[test]
fn a_mesh_has_more_than_one_side() {
    // Turned a quarter round, a flat clip is edge on and gone. A box shows its side.
    let flat = "  track V1 video\n    clip thing gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true scale=0.5 rotate_y=90\n";
    assert_eq!(reach(&frame(flat, Pass::Picture))[2], 0);
    let turned = mesh(
        "thing",
        1,
        "kind=box width=0.5 height=0.25 length=0.2 rotate_y=90",
    );
    let [left, _, right, _] = reach(&frame(&turned, Pass::Picture));
    // Its length is now across the frame, its nearer face a little larger for being nearer.
    assert!((36..=50).contains(&(right - left)), "{left} to {right}");
    // Turned part of the way under a light from the left, its two sides are lit apart.
    let lit_from_left = format!(
        "{}  track V2 video\n    clip sun gen=light@1 at=0f dur=24f\n      set kind=directional x=1 y=0 z=0.3\n",
        mesh("thing", 1, "kind=box width=0.3 height=0.3 length=0.3 rotate_y=45 color=#ffffff")
    );
    let picture = frame(&lit_from_left, Pass::Picture);
    let (left_side, right_side) = (pixel(&picture, 140, 90)[0], pixel(&picture, 180, 90)[0]);
    assert!(left_side > right_side + 40, "{left_side} and {right_side}");
    // With no light it is its color, flat.
    let unlit = frame(
        &mesh(
            "thing",
            1,
            "kind=box width=0.3 height=0.3 length=0.3 rotate_y=45 color=#ff8000",
        ),
        Pass::Picture,
    );
    assert_eq!(pixel(&unlit, 140, 90), pixel(&unlit, 180, 90));
    let [r, g, b] = pixel(&unlit, 140, 90);
    assert!(r >= 254 && g.abs_diff(128) <= 1 && b == 0, "{r} {g} {b}");
}

#[test]
fn a_camera_going_round_a_mesh_sees_its_other_sides() {
    // A box three times as long as it is wide, twice as far off as a clip at z=0, and a camera
    // that goes a quarter round it, as far from it all the way: a camera's `x` is in frame widths
    // and its `z` in frame heights.
    let body = concat!(
        "  track V1 video\n    clip thing gen=mesh@1 at=0f dur=24f\n",
        "      set kind=box width=0.2 height=0.2 length=0.6 z=1.3737387097273113\n",
        "  track V2 video\n    clip cam gen=camera@1 at=0f dur=24f\n",
        "      set x={0f:0 12f:1.5454560484432252} z={0f:0 12f:2.7474774194546226} pan={0f:0 12f:-90}\n",
    );
    let width = |at: i64| {
        let [left, _, right, _] = reach(&frame_at(body, Pass::Ids, at));
        right - left
    };
    // From the front it is its width across, from the side its length: about three times as wide.
    let (front, side) = (width(0), width(12));
    assert!((16..=24).contains(&front), "{front}");
    assert!(
        (front * 5 / 2..=front * 7 / 2).contains(&side),
        "{front} then {side}"
    );
}

/// A wall turned about its middle, its right side toward the camera, and a wide flat box across
/// it at z=0: the box is before the wall on the left, and behind it on the right.
fn across(wall_track: u32, box_track: u32) -> String {
    format!(
        concat!(
            "  track V{wall} video\n    clip wall gen=solid@1 at=0f dur=24f\n",
            "      set color=#c0c0c0 three_d=true scale=0.9 rotate_y=30\n",
            "  track V{thing} video\n    clip thing gen=mesh@1 at=0f dur=24f\n",
            "      set kind=box width=1 height=0.2 length=0.05 color=#ff0000\n",
        ),
        wall = wall_track,
        thing = box_track,
    )
}

#[test]
fn a_mesh_and_a_clip_in_depth_are_cut_where_they_meet() {
    let same = |a: [u8; 3], b: [u8; 3]| a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= 1);
    // Whichever of the two is on the track above, the same is seen: it goes by depth at each
    // pixel, not by track.
    for (wall, thing) in [(1, 2), (2, 1)] {
        let drawn = compositor(&across(wall, thing), Pass::Ids);
        let ids = drawn.ids();
        let color = |id: &str| ids.iter().find(|(told, _)| told == id).unwrap().1;
        let frame = drawn.frame(Rate::FPS_24.time_of(3), 1.0);
        assert!(
            same(pixel(&frame, 115, 90), color("thing")),
            "{wall} {thing}"
        );
        assert!(
            same(pixel(&frame, 205, 90), color("wall")),
            "{wall} {thing}"
        );
        // Above the box there is only the wall.
        assert!(
            same(pixel(&frame, 115, 40), color("wall")),
            "{wall} {thing}"
        );
        // The picture is cut the same way.
        let picture =
            compositor(&across(wall, thing), Pass::Picture).frame(Rate::FPS_24.time_of(3), 1.0);
        let [r, g, _] = pixel(&picture, 115, 90);
        assert!(r > 200 && g < 40, "{wall} {thing}: {r} {g}");
        let [r, g, _] = pixel(&picture, 205, 90);
        assert!(r.abs_diff(g) <= 2, "{wall} {thing}: {r} {g}");
    }
}

/// The wall and the box of [`across`], each on a track of its own.
fn wall_on(track: u32) -> String {
    format!(
        "  track V{track} video\n    clip wall gen=solid@1 at=0f dur=24f\n      set color=#c0c0c0 three_d=true scale=0.9 rotate_y=30\n"
    )
}

fn box_on(track: u32) -> String {
    format!(
        "  track V{track} video\n    clip thing gen=mesh@1 at=0f dur=24f\n      set kind=box width=1 height=0.2 length=0.05 color=#ff0000\n"
    )
}

#[test]
fn a_track_that_draws_nothing_between_two_in_depth_does_not_part_them() {
    let same = |a: [u8; 3], b: [u8; 3]| a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= 1);
    let drawn = |body: &str| {
        let drawn = compositor(body, Pass::Ids);
        let ids = drawn.ids();
        let color = |id: &str| ids.iter().find(|(told, _)| told == id).unwrap().1;
        (
            drawn.frame(Rate::FPS_24.time_of(3), 1.0),
            color("wall"),
            color("thing"),
        )
    };
    let between = [
        // A camera, as the lines `look` writes for a mesh put one: on a track of its own.
        "  track V2 video\n    clip seen gen=camera@1 at=0f dur=24f\n",
        "  track V2 video\n    clip lamp gen=light@1 at=0f dur=24f\n",
        "  track V2 video\n    clip hand gen=null@1 at=0f dur=24f\n",
        // A track with nothing on it, and one whose clip is over by the frame drawn.
        "  track V2 video\n",
        "  track V2 video\n    clip early gen=solid@1 at=0f dur=2f\n      set color=#00ff00\n",
    ];
    for middle in between {
        for wall_under in [true, false] {
            let body = if wall_under {
                format!("{}{middle}{}", wall_on(1), box_on(3))
            } else {
                format!("{}{middle}{}", box_on(1), wall_on(3))
            };
            let (frame, wall, thing) = drawn(&body);
            // The box before the wall on the left and behind it on the right, by the pixel,
            // whichever of the two is on the track above.
            assert!(same(pixel(&frame, 115, 90), thing), "{middle} {wall_under}");
            assert!(same(pixel(&frame, 205, 90), wall), "{middle} {wall_under}");
        }
    }
    // Nor does a track that does draw: what is over a flat picture is laid over it, and is
    // behind what is under it still where that is the nearer.
    let flat = "  track V2 video\n    clip card gen=solid@1 at=0f dur=24f\n      set color=#00ff00 scale=0.1 y=-0.4\n";
    for wall_under in [true, false] {
        let body = if wall_under {
            format!("{}{flat}{}", wall_on(1), box_on(3))
        } else {
            format!("{}{flat}{}", box_on(1), wall_on(3))
        };
        let (frame, wall, thing) = drawn(&body);
        assert!(same(pixel(&frame, 115, 90), thing), "{wall_under}");
        assert!(same(pixel(&frame, 205, 90), wall), "{wall_under}");
    }
}

#[test]
fn a_depth_pass_has_a_mesh_by_the_pixel() {
    let grey = |frame: &Frame, x: u32, y: u32| {
        let [r, g, b] = pixel(frame, x, y);
        assert!(
            r.abs_diff(g) <= 1 && g.abs_diff(b) <= 1,
            "{r} {g} {b} is not grey"
        );
        r
    };
    // A ball about z=0: its middle bulges toward the camera, nearer than a clip at z=0 would be,
    // and it falls away to its rim, with nothing around it.
    let ball = frame(
        &mesh("thing", 1, "kind=sphere width=0.6 height=0.6 length=0.6"),
        Pass::Depth,
    );
    let greys: Vec<u8> = (0..3)
        .map(|step| grey(&ball, 160 + step * 24, 90))
        .collect();
    assert!(greys[0] > 128 + 10, "{greys:?}");
    assert!(greys.windows(2).all(|pair| pair[1] < pair[0]), "{greys:?}");
    assert_eq!(grey(&ball, 10, 10), 0);
    // The box across the wall: on the left the box is nearer than the wall above it, and on the
    // right the wall, which hides it there, is nearer than a clip at z=0.
    let through = frame(&across(1, 2), Pass::Depth);
    assert!(grey(&through, 115, 90) > grey(&through, 115, 40));
    assert!(grey(&through, 205, 90) > 128);
    // The same pass twice is the same to the byte.
    let at = Rate::FPS_24.time_of(3);
    let drawn = compositor(&across(1, 2), Pass::Depth);
    assert_eq!(drawn.frame(at, 1.0), drawn.frame(at, 1.0));
}

#[test]
fn a_normals_pass_has_a_mesh_by_the_way_each_place_faces() {
    // A ball: its middle faces the camera, its left side the left, and its top up.
    let ball = frame(
        &mesh("thing", 1, "kind=sphere width=0.6 height=0.6 length=0.6"),
        Pass::Normals,
    );
    let [across, up, toward] = pixel(&ball, 160, 90);
    assert!(
        across.abs_diff(128) <= 6 && up.abs_diff(128) <= 6 && toward > 245,
        "{across} {up} {toward}"
    );
    assert!(pixel(&ball, 115, 90)[0] < 40, "{:?}", pixel(&ball, 115, 90));
    assert!(
        pixel(&ball, 205, 90)[0] > 215,
        "{:?}",
        pixel(&ball, 205, 90)
    );
    assert!(
        pixel(&ball, 160, 45)[1] > 215,
        "{:?}",
        pixel(&ball, 160, 45)
    );
    assert!(
        pixel(&ball, 160, 135)[1] < 40,
        "{:?}",
        pixel(&ball, 160, 135)
    );
    assert_eq!(pixel(&ball, 20, 20), [0, 0, 0]);
}

#[test]
fn a_mesh_is_keyed_and_parented_as_a_clip_is() {
    // Keyed across the frame, and carried by a null it is parented to.
    let keyed = mesh(
        "thing",
        1,
        "kind=sphere width=0.2 height=0.2 length=0.2 x={0f:-0.25 12f:0.25}",
    );
    assert!(reach(&frame_at(&keyed, Pass::Ids, 0))[2] < 160);
    assert!(reach(&frame_at(&keyed, Pass::Ids, 12))[0] > 160);
    let carried = concat!(
        "  track V1 video\n    clip rig gen=null@1 at=0f dur=24f\n      set x=0.25\n",
        "  track V2 video\n    clip thing gen=mesh@1 at=0f dur=24f parent=rig\n",
        "      set kind=sphere width=0.2 height=0.2 length=0.2\n",
    );
    assert!(reach(&frame(carried, Pass::Ids))[0] > 160);
    // Holding a rigid pose of its own between its keys (`geodesic=true`), it is carried across
    // the frame all the same, and so it is past its last key.
    let rigid = concat!(
        "  track V1 video\n    clip rig gen=null@1 at=0f dur=24f\n      set x=0.25\n",
        "  track V2 video\n    clip thing gen=mesh@1 at=0f dur=24f parent=rig\n",
        "      set kind=sphere width=0.2 height=0.2 length=0.2 y={0f:0 12f:0.01} geodesic=true\n",
    );
    assert!(reach(&frame_at(rigid, Pass::Ids, 6))[0] > 160);
    assert!(reach(&frame_at(rigid, Pass::Ids, 18))[0] > 160);
    // A parent that flips a picture across or down the frame flips it, rolled on the frame, as
    // it flips one that holds no pose of its own: the same pixels, but for an edge's last bits.
    for flip in ["scale_x=-1", "scale_y=-1", "scale_x=-1 rotation=30"] {
        let under = |held: &str| {
            let body = format!(
                "  track V1 video\n    clip rig gen=null@1 at=0f dur=24f\n      set x=0.1 {flip}\n\
                 \x20 track V2 video\n    clip thing gen=mesh@1 at=0f dur=24f parent=rig\n\
                 \x20     set kind=box width=0.3 height=0.2 length=0.4 x=0.2 rotation=20{held}\n"
            );
            frame(&body, Pass::Ids)
        };
        let (plain, rigid) = (under(""), under(" geodesic=true"));
        let there = (0..180)
            .flat_map(|y| (0..320).map(move |x| (x, y)))
            .filter(|&(x, y)| lit(&plain, x, y))
            .count();
        let apart = (0..180)
            .flat_map(|y| (0..320).map(move |x| (x, y)))
            .filter(|&(x, y)| lit(&plain, x, y) != lit(&rigid, x, y))
            .count();
        assert!(there > 1000, "{flip}: {there} pixels drawn");
        assert!(apart <= 16, "{flip}: {apart} of {there} pixels apart");
    }
    // Its opacity is its own, and at none it is not there.
    let clear = mesh("thing", 1, "kind=box opacity=0");
    assert_eq!(reach(&frame(&clear, Pass::Picture))[2], 0);
}

#[test]
fn a_clip_in_depth_casts_its_shadow_on_a_mesh() {
    // A light shining from the left, a box turned to show it a side, and a clip edge on to the
    // camera standing between the two.
    let scene = |shadow: &str| {
        format!(
            concat!(
                "{}  track V2 video\n    clip screen gen=solid@1 at=0f dur=24f\n",
                "      set color=#ffffff three_d=true rotate_y=90 x=-0.3 scale=0.6\n",
                "  track V3 video\n    clip sun gen=light@1 at=0f dur=24f\n",
                "      set kind=directional x=1 y=0 z=0 shadow={}\n",
            ),
            mesh(
                "thing",
                1,
                "kind=box width=0.3 height=0.3 length=0.3 rotate_y=45 color=#ffffff"
            ),
            shadow
        )
    };
    let lit = pixel(&frame(&scene("0"), Pass::Picture), 140, 90)[0];
    let shadowed = pixel(&frame(&scene("1"), Pass::Picture), 140, 90)[0];
    assert!(
        lit > 180 && shadowed < 20,
        "{lit} lit, {shadowed} in shadow"
    );
}

#[test]
fn a_mesh_casts_its_shadow_on_a_mesh_and_on_a_clip_in_depth() {
    // A light shining from the left, and a tall box standing between it and what it falls on:
    // another box turned to show the light a side, or a clip in depth turned the same way.
    let scene = |receiver: &str, shadow: &str, soft: &str| {
        format!(
            concat!(
                "{}{}",
                "  track V3 video\n    clip sun gen=light@1 at=0f dur=24f\n",
                "      set kind=directional x=1 y=0 z=0 shadow={} {}\n",
            ),
            receiver,
            mesh(
                "post",
                2,
                "kind=box width=0.1 height=0.8 length=0.4 x=-0.3 color=#ffffff"
            ),
            shadow,
            soft
        )
    };
    let boxed = mesh(
        "thing",
        1,
        "kind=box width=0.3 height=0.3 length=0.3 rotate_y=45 color=#ffffff",
    );
    let wall = "  track V1 video\n    clip wall gen=solid@1 at=0f dur=24f\n      set color=#ffffff three_d=true rotate_y=45 scale=0.4\n";
    for (receiver, x) in [(boxed.as_str(), 140), (wall, 150)] {
        let lit = pixel(&frame(&scene(receiver, "0", ""), Pass::Picture), x, 90)[0];
        let shadowed = pixel(&frame(&scene(receiver, "1", ""), Pass::Picture), x, 90)[0];
        assert!(
            lit > 150 && shadowed < 20,
            "{lit} lit, {shadowed} in shadow at {x}"
        );
        // Half a shadow lets half the light by, and a light with a size is still stopped.
        let half = pixel(&frame(&scene(receiver, "0.5", ""), Pass::Picture), x, 90)[0];
        assert!(
            half > shadowed + 40 && half < lit - 20,
            "{half} between {shadowed} and {lit}"
        );
        let soft = pixel(
            &frame(&scene(receiver, "1", "size=2"), Pass::Picture),
            x,
            90,
        )[0];
        assert!(soft < 20, "{soft} under a light with a size");
    }
}

#[test]
fn a_mesh_takes_effects_and_masks_on_its_picture_as_the_camera_sees_it() {
    let thing = |more: &str| {
        format!(
            "{}{more}",
            mesh(
                "thing",
                1,
                "kind=box width=0.5 height=0.5 length=0.1 color=#ff0000"
            )
        )
    };
    let plain = frame(&thing(""), Pass::Picture);
    let [red, ..] = pixel(&plain, 160, 90);
    assert!(red > 150, "{red}");
    // An effect is done to what is drawn of it: its colors inverted, and not the black about it.
    let invert = "      fx kernel.fx@1 code=\"vec4((vec3(1.0) - clamp(color.xyz, vec3(0.0), vec3(1.0))) * step(0.001, color.w), color.w)\"\n";
    let turned = frame(&thing(invert), Pass::Picture);
    let [r, g, _] = pixel(&turned, 160, 90);
    assert!(g > r, "{r} {g}");
    assert_eq!(pixel(&turned, 10, 10), [0, 0, 0]);
    // A mask over the left half of the frame leaves its right half, in the picture and in
    // the pass that says which pixels are its.
    let masked = thing("      mask k1 rect=0,0,0.5,1\n");
    for pass in [Pass::Picture, Pass::Ids] {
        let cut = frame(&masked, pass);
        assert!(lit(&cut, 130, 90), "{pass:?}");
        assert!(!lit(&cut, 190, 90), "{pass:?}");
    }
    // It is still a mesh behind and before what else is in depth: a wall across it hides
    // the same of it with the effect as without.
    let behind = |more: &str| {
        format!(
            "{}{}",
            thing(more),
            "  track V2 video\n    clip wall gen=solid@1 at=0f dur=24f\n      set color=#0000ff three_d=true scale=0.3 z=-0.2\n"
        )
    };
    let [.., blue] = pixel(&frame(&behind(invert), Pass::Picture), 160, 90);
    assert!(blue > 150, "{blue}");
}

/// A glTF model of two flat parts, written three ways: a red sheet 2 across and 1 up, standing on
/// the ground, with no normals and with indices; and on a node under it, moved up by 1 and half
/// the size, a green sheet of the same shape with neither. `.glb`, `.gltf` with its bytes beside
/// it, and `.gltf` with them inside.
fn model(folder: &std::path::Path, kind: &str) -> std::path::PathBuf {
    let sheet: [[f32; 3]; 4] = [
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let mut bytes = Vec::new();
    for corner in sheet {
        bytes.extend(corner.iter().flat_map(|value| value.to_le_bytes()));
    }
    for index in [0u16, 1, 2, 0, 2, 3] {
        bytes.extend(index.to_le_bytes());
    }
    for index in [0, 1, 2, 0, 2, 3] {
        bytes.extend(sheet[index].iter().flat_map(|value| value.to_le_bytes()));
    }
    let buffer = match kind {
        "glb" => String::new(),
        "beside" => "\"uri\":\"model.bin\",".to_owned(),
        _ => {
            const LETTERS: &[u8] =
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut text = String::new();
            for three in bytes.chunks(3) {
                let held = three
                    .iter()
                    .fold(0u32, |held, byte| (held << 8) | u32::from(*byte))
                    << (8 * (3 - three.len()));
                for place in 0..4 {
                    text.push(if place <= three.len() {
                        LETTERS[((held >> (18 - 6 * place)) & 63) as usize] as char
                    } else {
                        '='
                    });
                }
            }
            format!("\"uri\":\"data:application/octet-stream;base64,{text}\",")
        }
    };
    let json = format!(
        concat!(
            "{{\"asset\":{{\"version\":\"2.0\"}},\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],",
            "\"nodes\":[{{\"mesh\":0,\"children\":[1]}},",
            "{{\"mesh\":1,\"translation\":[0,1,0],\"scale\":[0.5,0.5,0.5]}}],",
            "\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":0}},\"indices\":1,\"material\":0}}]}},",
            "{{\"primitives\":[{{\"attributes\":{{\"POSITION\":2}},\"material\":1}}]}}],",
            "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[1,0,0,1]}}}},",
            "{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[0,1,0,1]}}}}],",
            "\"buffers\":[{{{buffer}\"byteLength\":132}}],",
            "\"bufferViews\":[{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":48}},",
            "{{\"buffer\":0,\"byteOffset\":48,\"byteLength\":12}},",
            "{{\"buffer\":0,\"byteOffset\":60,\"byteLength\":72}}],",
            "\"accessors\":[{{\"bufferView\":0,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"}},",
            "{{\"bufferView\":1,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"}},",
            "{{\"bufferView\":2,\"componentType\":5126,\"count\":6,\"type\":\"VEC3\"}}]}}",
        ),
        buffer = buffer
    );
    if kind == "glb" {
        let mut json = json.into_bytes();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let mut file = Vec::new();
        file.extend(b"glTF");
        file.extend(2u32.to_le_bytes());
        file.extend((12 + 8 + json.len() as u32 + 8 + bytes.len() as u32).to_le_bytes());
        file.extend((json.len() as u32).to_le_bytes());
        file.extend(b"JSON");
        file.extend(&json);
        file.extend((bytes.len() as u32).to_le_bytes());
        file.extend(b"BIN\0");
        file.extend(&bytes);
        let path = folder.join("model.glb");
        std::fs::write(&path, file).unwrap();
        return path;
    }
    if kind == "beside" {
        std::fs::write(folder.join("model.bin"), &bytes).unwrap();
    }
    let path = folder.join(format!("{kind}.gltf"));
    std::fs::write(&path, json).unwrap();
    path
}

/// A sequence with one mesh read from the file `name` of the project's folder.
fn from_file(
    folder: &std::path::Path,
    name: &str,
    set: &str,
    pass: Pass,
) -> Result<Compositor, String> {
    let mut project = parse_document(
        &format!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n  track V1 video\n    clip thing gen=mesh@1 at=0f dur=24f\n      set file=\"{name}\" {set}\n"
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    // A document names its files from its own folder.
    project.resolve_paths(Catalog::builtin(), folder);
    Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            pass,
            ..ComposeOptions::default()
        },
    )
    .map_err(|error| error.to_string())
}

#[test]
fn a_mesh_is_read_from_a_gltf_file_a_color_a_part() {
    let folder = tempfile::tempdir().expect("a folder");
    let at = Rate::FPS_24.time_of(3);
    let mut frames = Vec::new();
    for kind in ["glb", "beside", "inside"] {
        let path = model(folder.path(), kind);
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        let drawn = from_file(folder.path(), &name, "height=0.6", Pass::Picture).expect(kind);
        frames.push(drawn.frame(at, 1.0));
    }
    // The three ways a file is written are one model.
    assert!(frames[1] == frames[0] && frames[2] == frames[0]);
    let frame = &frames[0];
    // 1.5 tall in its own units and 0.6 of the frame's height here, about the middle: the red
    // sheet below, 144 across and 72 down, and the green on top of it, half the size, each in
    // its material's color, where its node put it and the right way up.
    assert!(
        reaches(reach(frame), [88, 36, 232, 144]),
        "{:?}",
        reach(frame)
    );
    assert_eq!(pixel(frame, 160, 110), [255, 0, 0]);
    assert_eq!(pixel(frame, 100, 140), [255, 0, 0]);
    assert_eq!(pixel(frame, 160, 55), [0, 255, 0]);
    assert!(!lit(frame, 100, 55) && lit(frame, 130, 55));
    // It is a clip like any other: one color in an ids pass, turned and moved as a clip is.
    let ids = from_file(folder.path(), "model.glb", "height=0.6", Pass::Ids).unwrap();
    let color = ids.ids()[0].1;
    let frame = ids.frame(at, 1.0);
    assert_eq!(pixel(&frame, 160, 110), pixel(&frame, 160, 55));
    assert!(pixel(&frame, 160, 110)
        .iter()
        .zip(color)
        .all(|(a, b)| a.abs_diff(b) <= 1));
    let turned = from_file(
        folder.path(),
        "model.glb",
        "height=0.6 rotate_y=60 x=0.2",
        Pass::Ids,
    )
    .unwrap();
    let [left, _, right, _] = reach(&turned.frame(at, 1.0));
    assert!(left > 160 && (right - left) < 130, "{left} to {right}");
}

#[test]
fn a_file_that_is_no_mesh_is_said_when_the_sequence_is_planned() {
    let folder = tempfile::tempdir().expect("a folder");
    let missing = from_file(folder.path(), "nowhere.glb", "", Pass::Picture)
        .err()
        .unwrap();
    assert!(
        missing.contains("clip `thing`") && missing.contains("cannot be read"),
        "{missing}"
    );
    std::fs::write(
        folder.path().join("empty.gltf"),
        "{\"asset\":{\"version\":\"2.0\"}}",
    )
    .unwrap();
    let empty = from_file(folder.path(), "empty.gltf", "", Pass::Picture)
        .err()
        .unwrap();
    assert!(empty.contains("it has no triangles"), "{empty}");
    std::fs::write(folder.path().join("broken.glb"), b"glTF\x02\0\0\0").unwrap();
    assert!(from_file(folder.path(), "broken.glb", "", Pass::Picture).is_err());
}

/// A file whose accessor starts further into its buffer than any buffer goes is refused when
/// the sequence is planned, and says so: it is not read, and it is no panic (an offset this
/// large overflowed where the accessor's bytes were sought).
#[test]
fn a_file_whose_accessor_starts_past_any_buffer_is_said_when_the_sequence_is_planned() {
    let folder = tempfile::tempdir().expect("a folder");
    let mut file = Writing::default();
    let corners = [-1.0f32, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    let bytes: Vec<u8> = corners
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let points = file.accessor(&bytes, 5126, 3, ",\"byteOffset\":18446744073709551615");
    file.glb(
        folder.path(),
        "far.glb",
        &format!("{SCENE},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{points}}}}}]}}]"),
    );
    let refused = from_file(folder.path(), "far.glb", "", Pass::Picture)
        .err()
        .expect("a file whose accessor is past its bytes");
    assert!(
        refused.contains("clip `thing`") && refused.contains("cannot be read"),
        "{refused}"
    );
}

/// A file whose nodes are no tree is refused, and says so: a node under itself, two each
/// under the other, one under two, and one named twice beside a ring nothing leads to (as
/// many names as nodes, and not each node once).
#[test]
fn a_file_whose_nodes_are_no_tree_is_refused_and_says_so() {
    let folder = tempfile::tempdir().expect("a folder");
    let read = |nodes: &str| {
        let mut file = Writing::default();
        let (points, indices) = file.sheet();
        file.glb(
            folder.path(),
            "nodes.glb",
            &format!(
                "\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":{nodes},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{points}}},\"indices\":{indices}}}]}}]"
            ),
        );
        from_file(folder.path(), "nodes.glb", "", Pass::Picture).map(|_| ())
    };
    for (what, nodes) in [
        ("a node under itself", r#"[{"mesh":0,"children":[0]}]"#),
        (
            "two nodes each under the other",
            r#"[{"mesh":0},{"children":[2]},{"children":[1]}]"#,
        ),
        (
            "a node under two",
            r#"[{"mesh":0,"children":[2]},{"children":[2]},{}]"#,
        ),
        (
            "a node named twice beside a ring",
            r#"[{"mesh":0,"children":[1,1]},{},{"children":[2]}]"#,
        ),
    ] {
        let refused = read(nodes)
            .err()
            .unwrap_or_else(|| panic!("{what} was read"));
        assert!(
            refused.contains("its nodes go round in a ring"),
            "{what}: {refused}"
        );
    }
    read(r#"[{"mesh":0,"children":[1,2]},{},{"children":[3]},{}]"#).expect("a tree of nodes");
}

/// The sheet as a `.glb` named `name` in `folder`, with the views and accessors `change` says
/// and the more of its primitive's JSON it gives, and what it draws, or why it does not.
fn sheet_drawn(
    folder: &std::path::Path,
    name: &str,
    change: impl FnOnce(&mut Writing) -> String,
) -> Result<Frame, String> {
    sheet_with(folder, name, |file| (change(file), String::new()))
}

/// [`sheet_drawn`], with the more of its mesh's JSON too.
fn sheet_with(
    folder: &std::path::Path,
    name: &str,
    change: impl FnOnce(&mut Writing) -> (String, String),
) -> Result<Frame, String> {
    let mut file = Writing::default();
    let (points, indices) = file.sheet();
    let (more, mesh) = change(&mut file);
    file.glb(
        folder,
        name,
        &format!(
            "{SCENE},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{points}}},\"indices\":{indices}{more}}}]{mesh}}}]"
        ),
    );
    posed(folder, name, "", "", Pass::Picture)
        .map(|drawn| drawn.frame(Rate::FPS_24.time_of(3), 1.0))
}

/// A `.glb` is read by the bytes it has, as it always has been: one whose header says the
/// wrong length or version draws as the file it is, and one whose chunks are not within its
/// bytes, or that has no JSON, is refused.
#[test]
fn a_glb_is_drawn_by_the_bytes_it_has_whatever_its_header_says() {
    let folder = tempfile::tempdir().expect("a folder");
    let twin = sheet_drawn(folder.path(), "sheet.glb", |_| String::new()).unwrap();
    let whole = std::fs::read(folder.path().join("sheet.glb")).unwrap();
    let json_end = 20 + u32::from_le_bytes(whole[12..16].try_into().unwrap());
    let said = |at: usize, word: u32| {
        let mut bytes = whole.clone();
        bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        bytes
    };
    let drawn = |bytes: &[u8]| {
        std::fs::write(folder.path().join("said.glb"), bytes).unwrap();
        posed(folder.path(), "said.glb", "", "", Pass::Picture)
            .map(|drawn| drawn.frame(Rate::FPS_24.time_of(3), 1.0))
    };
    for (what, bytes) in [
        ("a length past its end", said(8, u32::MAX)),
        (
            "a length that ends before its buffer's chunk",
            said(8, json_end),
        ),
        (
            "a length that ends inside its buffer",
            said(8, json_end + 12),
        ),
        ("a length short of its header and JSON", said(8, 4)),
        ("version 1", said(4, 1)),
    ] {
        assert!(drawn(&bytes).as_ref() == Ok(&twin), "{what}");
    }
    for (what, bytes) in [
        ("too short for a chunk", whole[..16].to_vec()),
        ("its first chunk not JSON", said(16, 0)),
        ("its JSON chunk past its end", said(12, u32::MAX)),
        (
            "its buffer's chunk past its end",
            whole[..whole.len() - 1].to_vec(),
        ),
    ] {
        let refused = drawn(&bytes).err().unwrap_or_else(|| panic!("{what} drew"));
        assert!(refused.contains("cannot be read"), "{what}: {refused}");
    }
}

/// An accessor is held to its buffer and not to its view, as it always has been: one longer
/// than its view, of a view that runs past its buffer or says no length, or of no elements
/// wherever it starts, draws as its conformant twin does.
#[test]
fn an_accessor_within_its_buffer_draws_as_its_twin_wherever_its_view_ends() {
    let folder = tempfile::tempdir().expect("a folder");
    // The sheet with a morph target of no corners, which moves it nowhere.
    let none = |file: &mut Writing| {
        let target = file.floats(3, &[]);
        format!(",\"targets\":[{{\"POSITION\":{target}}}]")
    };
    let twin = sheet_drawn(folder.path(), "twin.glb", none).unwrap();
    type Change = fn(&mut Writing) -> String;
    let cases: [(&str, Change); 6] = [
        ("an accessor longer than its view", |file| {
            file.views[0] = "{\"buffer\":0,\"byteLength\":36}".into();
            String::new()
        }),
        ("a view past its buffer", |file| {
            file.views[0] = "{\"buffer\":0,\"byteLength\":4096}".into();
            String::new()
        }),
        ("a view of no length", |file| {
            file.views[0] = "{\"buffer\":0}".into();
            String::new()
        }),
        ("an accessor of no elements past its view", |file| {
            let target = file.floats(3, &[]);
            file.accessors[target] = file.accessors[target].replace("}", ",\"byteOffset\":4096}");
            format!(",\"targets\":[{{\"POSITION\":{target}}}]")
        }),
        (
            "an accessor of no elements on a view past its buffer",
            |file| {
                let target = file.floats(3, &[]);
                file.views[target] = "{\"buffer\":0,\"byteOffset\":4096,\"byteLength\":0}".into();
                format!(",\"targets\":[{{\"POSITION\":{target}}}]")
            },
        ),
        ("a conformant twin", |_| String::new()),
    ];
    for (what, change) in cases {
        let drawn = sheet_drawn(folder.path(), "said.glb", change);
        assert!(drawn.as_ref() == Ok(&twin), "{what}: {:?}", drawn.err());
    }
}

/// Morph targets ask for no more than the file's bytes hold: a target that names no corners
/// costs nothing however many there are, targets that read the same numbers are read once
/// whatever their primitives are, and posing more of them than the reader before could hold
/// is refused before it is begun.
#[test]
fn morph_targets_are_held_to_what_the_files_bytes_hold() {
    let folder = tempfile::tempdir().expect("a folder");
    let twin = sheet_drawn(folder.path(), "twin.glb", |_| String::new()).unwrap();
    let empty = sheet_with(folder.path(), "empty.glb", |_| {
        let targets = vec!["{}"; 200_000].join(",");
        let weights = vec!["1"; 200_000].join(",");
        (
            format!(",\"targets\":[{targets}]"),
            format!(",\"weights\":[{weights}]"),
        )
    });
    assert!(empty.as_ref() == Ok(&twin), "{:?}", empty.err());
    // Thirty thousand corners, named by as many targets: read each, they would be 21 GB, and
    // posed, 900 million additions a frame.
    let mut file = Writing::default();
    let corners: Vec<f32> = (0..90_000).map(|at| (at % 7) as f32).collect();
    let points = file.floats(3, &corners);
    let targets = vec![format!("{{\"POSITION\":{points}}}"); 30_000].join(",");
    file.glb(
        folder.path(),
        "many.glb",
        &format!(
            "{SCENE},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{points}}},\"targets\":[{targets}]}}]}}]"
        ),
    );
    let refused = posed(folder.path(), "many.glb", "", "", Pass::Picture)
        .err()
        .expect("thirty thousand targets of thirty thousand corners were read");
    assert!(
        refused.contains("its morph targets ask for more than can be posed"),
        "{refused}"
    );
    // Ten thousand corners with no way they face told, so each triangle's corners are its
    // own, and 52 targets that name one accessor of zeros, as a file whose targets are all
    // zeros is left when its accessors that read the same are made one: drawn as with none.
    for (name, targets) in [("one.glb", 52), ("one_twin.glb", 0)] {
        let mut file = Writing::default();
        let (points, _, indices) = grid(&mut file, 100);
        let zeros = file.floats(3, &[0.0; 3 * 100 * 100]);
        let targets = vec![format!("{{\"POSITION\":{zeros}}}"); targets].join(",");
        file.glb(
            folder.path(),
            name,
            &format!(
                "{SCENE},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{points}}},\"indices\":{indices},\"targets\":[{targets}]}}]}}]"
            ),
        );
    }
    let drawn = |name: &str| {
        posed(folder.path(), name, "", "", Pass::Picture)
            .map(|drawn| drawn.frame(Rate::FPS_24.time_of(3), 1.0))
    };
    let one = drawn("one.glb");
    assert!(
        one.is_ok() && one == drawn("one_twin.glb"),
        "{:?}",
        one.err()
    );
    // Twenty parts of one mesh of a thousand corners, each a group of its triangles, sharing
    // its corners, their faces and 52 targets, as three.js writes a mesh of many materials:
    // drawn as the same parts with no targets are.
    let parts = |file: &mut Writing, targets: usize| {
        let (points, normals, indices) = grid(file, 32);
        let targets: Vec<String> = (0..targets)
            .map(|_| {
                let target = file.floats(3, &[0.0; 3 * 32 * 32]);
                format!("{{\"POSITION\":{target}}}")
            })
            .collect();
        let part = format!(
            "{{\"attributes\":{{\"POSITION\":{points},\"NORMAL\":{normals}}},\"indices\":{indices},\"targets\":[{}]}}",
            targets.join(",")
        );
        format!(
            "{SCENE},\"meshes\":[{{\"primitives\":[{}]}}]",
            vec![part; 20].join(",")
        )
    };
    for (name, targets) in [("parts.gltf", 52), ("parts_twin.gltf", 0)] {
        let mut file = Writing::default();
        let rest = parts(&mut file, targets);
        file.gltf(folder.path(), name, &rest);
    }
    let parts = drawn("parts.gltf");
    assert!(
        parts.is_ok() && parts == drawn("parts_twin.gltf"),
        "{:?}",
        parts.err()
    );
    // A thousand corners with no way they face told, so each triangle's corners are its own,
    // and 120 targets written as bytes, each a share of 127: drawn as the same with none, and
    // where the first lifts the right half of its corners 127 shares, as where it lifts them
    // 1 in floats.
    let lift: Vec<f32> = (0..32 * 32)
        .flat_map(|corner| [0.0, if corner % 32 < 16 { 0.0 } else { 1.0 }, 0.0])
        .collect();
    for (name, targets, up) in [
        ("bytes.gltf", 120, 0),
        ("bytes_twin.gltf", 0, 0),
        ("bytes_moved.gltf", 120, 127),
        ("bytes_floats.gltf", 120, 1),
    ] {
        let mut file = Writing::default();
        let (points, _, indices) = grid(&mut file, 32);
        let targets: Vec<String> = (0..targets)
            .map(|target| {
                let up = if target == 0 { up } else { 0 };
                if up == 1 {
                    return format!("{{\"POSITION\":{}}}", file.floats(3, &lift));
                }
                let lifted: Vec<u8> = (0..32 * 32)
                    .flat_map(|corner| [0, if corner % 32 < 16 { 0 } else { up }, 0, 0])
                    .collect();
                let view = file.view(&lifted);
                file.views[view] = file.views[view].replace("}", ",\"byteStride\":4}");
                file.accessors.push(format!(
                    "{{\"bufferView\":{view},\"componentType\":5120,\"normalized\":true,\"count\":1024,\"type\":\"VEC3\"}}"
                ));
                format!("{{\"POSITION\":{}}}", file.accessors.len() - 1)
            })
            .collect();
        file.gltf(
            folder.path(),
            name,
            &format!(
                "{SCENE},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{points}}},\"indices\":{indices},\"targets\":[{}]}}],\"weights\":[1]}}]",
                targets.join(",")
            ),
        );
    }
    let bytes = drawn("bytes.gltf");
    assert!(
        bytes.is_ok() && bytes == drawn("bytes_twin.gltf"),
        "{:?}",
        bytes.err()
    );
    let moved = drawn("bytes_moved.gltf");
    assert!(
        moved.is_ok() && moved != bytes && moved == drawn("bytes_floats.gltf"),
        "{:?}",
        moved.err()
    );
    // The same lift, named by 52 targets at weights 1/64 to 52/64, on triangles whose corners
    // are each their own: one accessor named by all is drawn as 52 that each hold it.
    let weights: Vec<String> = (1..=52).map(|at| format!("{}", at as f64 / 64.0)).collect();
    for (name, shared) in [("lift_one.gltf", true), ("lift_each.gltf", false)] {
        let mut file = Writing::default();
        let (points, _, indices) = grid(&mut file, 32);
        let one = file.floats(3, &lift);
        let targets: Vec<String> = (0..52)
            .map(|_| {
                let target = if shared { one } else { file.floats(3, &lift) };
                format!("{{\"POSITION\":{target}}}")
            })
            .collect();
        file.gltf(
            folder.path(),
            name,
            &format!(
                "{SCENE},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{points}}},\"indices\":{indices},\"targets\":[{}]}}],\"weights\":[{}]}}]",
                targets.join(","),
                weights.join(",")
            ),
        );
    }
    let lifted = drawn("lift_one.gltf");
    assert!(
        lifted.is_ok() && lifted != bytes && lifted == drawn("lift_each.gltf"),
        "{:?}",
        lifted.err()
    );
}

/// A sheet of `n` by `n` corners, 2 across and 1 up, facing the viewer: the accessors of its
/// corners, the way they face, and its triangles.
fn grid(file: &mut Writing, n: usize) -> (usize, usize, usize) {
    let mut corners = Vec::new();
    for row in 0..n {
        for column in 0..n {
            let (x, y) = (column as f32 / (n - 1) as f32, row as f32 / (n - 1) as f32);
            corners.extend([2.0 * x - 1.0, y, 0.0]);
        }
    }
    let mut triangles = Vec::new();
    for row in 0..n - 1 {
        for column in 0..n - 1 {
            let at = (row * n + column) as u16;
            let (right, up) = (at + 1, at + n as u16);
            triangles.extend([at, right, up + 1, at, up + 1, up]);
        }
    }
    let facing: Vec<f32> = (0..n * n).flat_map(|_| [0.0, 0.0, 1.0]).collect();
    (
        file.floats(3, &corners),
        file.floats(3, &facing),
        file.shorts(&triangles),
    )
}

#[test]
fn a_hidden_track_nesting_a_sequence_with_no_mesh_says_so_too() {
    let folder = tempfile::tempdir().expect("a folder");
    let mut project = parse_document(
        "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n  \
         track V1 video\n    clip c gen=solid@1 at=0f dur=24f\n  \
         track V2 video enabled=false\n    clip n seq=s2 src=0f at=0f dur=24f\n\
         sequence s2 rate=24 size=320x180 audio=48000\n  \
         track V1 video\n    clip thing gen=mesh@1 at=0f dur=24f\n      set file=\"nowhere.glb\"\n",
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    project.resolve_paths(Catalog::builtin(), folder.path());
    let error = Compositor::new(&project, Catalog::builtin(), &ComposeOptions::default())
        .err()
        .expect("a mesh that cannot be read")
        .to_string();
    assert!(
        error.contains("clip `thing`") && error.contains("cannot be read"),
        "{error}"
    );
}

/// A glTF file as it is written: its bytes, and the views and accessors onto them.
#[derive(Default)]
struct Writing {
    bytes: Vec<u8>,
    views: Vec<String>,
    accessors: Vec<String>,
}

impl Writing {
    /// `bytes` as a view of the file's buffer, and which view it is.
    fn view(&mut self, bytes: &[u8]) -> usize {
        while !self.bytes.len().is_multiple_of(4) {
            self.bytes.push(0);
        }
        self.views.push(format!(
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{}}}",
            self.bytes.len(),
            bytes.len()
        ));
        self.bytes.extend(bytes);
        self.views.len() - 1
    }

    fn accessor(&mut self, bytes: &[u8], component: u32, across: usize, more: &str) -> usize {
        let view = self.view(bytes);
        let kind = match across {
            1 => "SCALAR",
            2 => "VEC2",
            3 => "VEC3",
            4 => "VEC4",
            _ => "MAT4",
        };
        let width = match component {
            5121 => 1,
            5123 => 2,
            _ => 4,
        };
        self.accessors.push(format!(
            "{{\"bufferView\":{view},\"componentType\":{component},\"count\":{},\"type\":\"{kind}\"{more}}}",
            bytes.len() / width / across
        ));
        self.accessors.len() - 1
    }

    /// `values` as an accessor of floats, `across` to an element, and which accessor it is.
    fn floats(&mut self, across: usize, values: &[f32]) -> usize {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.accessor(&bytes, 5126, across, "")
    }

    fn shorts(&mut self, values: &[u16]) -> usize {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.accessor(&bytes, 5123, 1, "")
    }

    /// Bytes from 0 to 255 read as shares of 255, `across` to an element.
    fn shares(&mut self, across: usize, values: &[u8]) -> usize {
        self.accessor(values, 5121, across, ",\"normalized\":true")
    }

    /// The file's JSON: `rest`, its other members, and what was written.
    fn json(&self, rest: &str, uri: &str) -> String {
        format!(
            "{{\"asset\":{{\"version\":\"2.0\"}},{rest},\"buffers\":[{{{uri}\"byteLength\":{}}}],\"bufferViews\":[{}],\"accessors\":[{}]}}",
            self.bytes.len(),
            self.views.join(","),
            self.accessors.join(",")
        )
    }

    /// The file as a `.glb` named `name` in `folder`.
    fn glb(&self, folder: &std::path::Path, name: &str, rest: &str) {
        let mut json = self.json(rest, "").into_bytes();
        while !json.len().is_multiple_of(4) {
            json.push(b' ');
        }
        let mut bytes = self.bytes.clone();
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        let mut file = Vec::new();
        file.extend(b"glTF");
        file.extend(2u32.to_le_bytes());
        file.extend((12 + 8 + json.len() as u32 + 8 + bytes.len() as u32).to_le_bytes());
        file.extend((json.len() as u32).to_le_bytes());
        file.extend(b"JSON");
        file.extend(&json);
        file.extend((bytes.len() as u32).to_le_bytes());
        file.extend(b"BIN\0");
        file.extend(&bytes);
        std::fs::write(folder.join(name), file).unwrap();
    }

    /// The file as a `.gltf` named `name` in `folder`, with its bytes beside it.
    fn gltf(&self, folder: &std::path::Path, name: &str, rest: &str) {
        std::fs::write(folder.join(format!("{name}.bin")), &self.bytes).unwrap();
        let json = self.json(rest, &format!("\"uri\":\"{name}.bin\","));
        std::fs::write(folder.join(name), json).unwrap();
    }

    /// A sheet 2 across and 1 up, standing on the ground and facing the viewer, its corners from
    /// the top left round by the top right: the accessors of where they are, and of its indices.
    fn sheet(&mut self) -> (usize, usize) {
        let corners = [-1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0];
        (self.floats(3, &corners), self.shorts(&[0, 1, 2, 0, 2, 3]))
    }
}

/// A PNG file of `width` by `height`, each pixel what `color` says, written with no packing.
fn png(width: u32, height: u32, color: impl Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
    fn crc(bytes: &[u8]) -> u32 {
        let mut crc = !0u32;
        for byte in bytes {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xEDB8_8320 & (!(crc & 1)).wrapping_add(1));
            }
        }
        !crc
    }
    let mut raw = Vec::new();
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            raw.extend(color(x, y));
        }
    }
    let (mut a, mut b) = (1u32, 0u32);
    for byte in &raw {
        a = (a + u32::from(*byte)) % 65521;
        b = (b + a) % 65521;
    }
    let mut packed = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (index, block) in blocks.iter().enumerate() {
        packed.push(u8::from(index + 1 == blocks.len()));
        packed.extend((block.len() as u16).to_le_bytes());
        packed.extend((!(block.len() as u16)).to_le_bytes());
        packed.extend(*block);
    }
    packed.extend(((b << 16) | a).to_be_bytes());
    let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8; 4], data: &[u8]| {
        file.extend((data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend(data);
        file.extend(&body);
        file.extend(crc(&body).to_be_bytes());
    };
    let mut header = Vec::new();
    header.extend(width.to_be_bytes());
    header.extend(height.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]);
    chunk(b"IHDR", &header);
    chunk(b"IDAT", &packed);
    chunk(b"IEND", &[]);
    file
}

/// A sequence with a mesh read from the file `name` of `folder`, `height` 0.5, and `more` tracks.
fn sheet_of(folder: &std::path::Path, name: &str, more: &str, pass: Pass) -> Frame {
    posed(folder, name, "", more, pass)
        .unwrap_or_else(|error| panic!("{error}"))
        .frame(Rate::FPS_24.time_of(3), 1.0)
}

/// The same for two seconds, with `set` said of the mesh as well.
fn posed(
    folder: &std::path::Path,
    name: &str,
    set: &str,
    more: &str,
    pass: Pass,
) -> Result<Compositor, String> {
    let mut project = parse_document(
        &format!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n  track V1 video\n    clip thing gen=mesh@1 at=0f dur=48f\n      set file=\"{name}\" height=0.5 {set}\n{more}"
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    project.resolve_paths(Catalog::builtin(), folder);
    Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            pass,
            ..ComposeOptions::default()
        },
    )
    .map_err(|error| error.to_string())
}

/// [`posed`] in pictures, drawn where `accel` says.
fn posed_on(folder: &std::path::Path, name: &str, set: &str, accel: Accel) -> Compositor {
    let mut project = parse_document(
        &format!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n  track V1 video\n    clip thing gen=mesh@1 at=0f dur=48f\n      set file=\"{name}\" height=0.5 {set}\n"
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    project.resolve_paths(Catalog::builtin(), folder);
    Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
}

const SUN: &str = "  track V2 video\n    clip sun gen=light@1 at=0f dur=24f\n      set kind=directional x=1 y=0 z=0.3\n";
const SCENE: &str = "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0}]";

#[test]
fn a_part_with_a_picture_is_drawn_in_it_with_no_light() {
    let folder = tempfile::tempdir().expect("a folder");
    // A picture in four: red and green above, blue and white below.
    let quarters = png(8, 8, |x, y| match (x < 4, y < 4) {
        (true, true) => [255, 0, 0],
        (false, true) => [0, 255, 0],
        (true, false) => [0, 0, 255],
        (false, false) => [255, 255, 255],
    });
    let mut pictured = Writing::default();
    let (points, indices) = pictured.sheet();
    let normals = pictured.floats(3, &[0.0, 0.0, 1.0].repeat(4));
    let places = pictured.floats(2, &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
    let picture = pictured.view(&quarters);
    pictured.glb(
        folder.path(),
        "pictured.glb",
        &format!(
            concat!(
                "{},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},",
                "\"indices\":{},\"material\":0}}]}}],",
                "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":0}}}}}}],",
                "\"textures\":[{{\"source\":0,\"sampler\":0}}],\"samplers\":[{{\"wrapS\":33071,\"wrapT\":33071}}],",
                "\"images\":[{{\"bufferView\":{},\"mimeType\":\"image/png\"}}]",
            ),
            SCENE, points, normals, places, indices, picture
        ),
    );
    // The same sheet with no picture, in its material's white.
    let mut plain = Writing::default();
    let (points, indices) = plain.sheet();
    let normals = plain.floats(3, &[0.0, 0.0, 1.0].repeat(4));
    plain.glb(
        folder.path(),
        "plain.glb",
        &format!(
            "{SCENE},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{points},\"NORMAL\":{normals}}},\"indices\":{indices},\"material\":0}}]}}],\"materials\":[{{}}]"
        ),
    );

    // 180 across and 90 down about the middle, each quarter of the picture where it was laid.
    let frame = sheet_of(folder.path(), "pictured.glb", "", Pass::Picture);
    assert!(
        reaches(reach(&frame), [70, 45, 250, 135]),
        "{:?}",
        reach(&frame)
    );
    assert_eq!(pixel(&frame, 115, 67), [255, 0, 0]);
    assert_eq!(pixel(&frame, 205, 67), [0, 255, 0]);
    assert_eq!(pixel(&frame, 115, 112), [0, 0, 255]);
    assert_eq!(pixel(&frame, 205, 112), [255, 255, 255]);
    // A light from the side dims the plain sheet, and leaves the picture as it is.
    let lit = sheet_of(folder.path(), "pictured.glb", SUN, Pass::Picture);
    assert!(lit == frame);
    let plain_lit = sheet_of(folder.path(), "plain.glb", SUN, Pass::Picture);
    assert_eq!(
        pixel(
            &sheet_of(folder.path(), "plain.glb", "", Pass::Picture),
            115,
            67
        ),
        [255; 3]
    );
    assert!(
        pixel(&plain_lit, 115, 67)[0] < 200,
        "{:?}",
        pixel(&plain_lit, 115, 67)
    );
    // In its passes it is the shape it is, whatever is laid over it.
    for pass in [Pass::Ids, Pass::Depth] {
        let with = sheet_of(folder.path(), "pictured.glb", "", pass);
        assert!(with == sheet_of(folder.path(), "plain.glb", "", pass));
        assert_eq!(pixel(&with, 115, 67), pixel(&with, 205, 112));
    }
}

/// A JPEG of 16 by 16, all of it one orange: 224, 128, 32.
const ORANGE: &[u8] = &[
    0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x02, 0x00, 0x00, 0x01,
    0x00, 0x01, 0x00, 0x00, 0xff, 0xfe, 0x00, 0x0f, 0x4c, 0x61, 0x76, 0x63, 0x36, 0x33, 0x2e, 0x31,
    0x2e, 0x31, 0x30, 0x32, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x08, 0x04, 0x04, 0x04, 0x04, 0x04,
    0x05, 0x05, 0x05, 0x05, 0x05, 0x05, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06,
    0x06, 0x06, 0x06, 0x07, 0x07, 0x07, 0x08, 0x08, 0x08, 0x07, 0x07, 0x07, 0x06, 0x06, 0x07, 0x07,
    0x08, 0x08, 0x08, 0x08, 0x09, 0x09, 0x09, 0x08, 0x08, 0x08, 0x08, 0x09, 0x09, 0x0a, 0x0a, 0x0a,
    0x0c, 0x0c, 0x0b, 0x0b, 0x0e, 0x0e, 0x0e, 0x11, 0x11, 0x14, 0xff, 0xc4, 0x00, 0x4c, 0x00, 0x01,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x05, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x06, 0x07, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x11, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x10, 0x00,
    0x10, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x00, 0x03, 0x11, 0x00, 0xff, 0xda, 0x00, 0x0c, 0x03,
    0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0xa4, 0x02, 0x7e, 0x6e, 0xff, 0xd9,
];

#[test]
fn a_picture_beside_the_file_is_read_and_one_far_off_is_read_small() {
    let folder = tempfile::tempdir().expect("a folder");
    std::fs::write(folder.path().join("an orange.jpg"), ORANGE).unwrap();
    // Squares of black and white, a texel each: from far off they are an even grey.
    let checks = png(256, 256, |x, y| [if (x + y) % 2 == 0 { 255 } else { 0 }; 3]);
    std::fs::write(folder.path().join("checks.png"), checks).unwrap();
    for (picture, name) in [
        ("an%20orange.jpg", "orange.gltf"),
        ("checks.png", "checks.gltf"),
    ] {
        let mut file = Writing::default();
        let (points, indices) = file.sheet();
        // With no normals told, and the picture laid twice across and twice down: it starts
        // again.
        let places = file.floats(2, &[0.0, 0.0, 2.0, 0.0, 2.0, 2.0, 0.0, 2.0]);
        file.gltf(
            folder.path(),
            name,
            &format!(
                concat!(
                    "{},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"TEXCOORD_0\":{}}},",
                    "\"indices\":{},\"material\":0}}]}}],",
                    "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":0}}}}}}],",
                    "\"textures\":[{{\"source\":0}}],\"images\":[{{\"uri\":\"{}\"}}]",
                ),
                SCENE, points, places, indices, picture
            ),
        );
    }
    let orange = sheet_of(folder.path(), "orange.gltf", "", Pass::Picture);
    for (x, y) in [(75, 50), (160, 90), (245, 130)] {
        let [r, g, b] = pixel(&orange, x, y);
        assert!(
            r.abs_diff(224) <= 3 && g.abs_diff(128) <= 3 && b.abs_diff(32) <= 3,
            "{:?}",
            pixel(&orange, x, y)
        );
    }
    // 512 texels across 180 pixels and down 90 are noise if each place reads the picture as it
    // is; read at the size they are on the screen they are grey, and half the light of white is
    // 188.
    let checks = sheet_of(folder.path(), "checks.gltf", "", Pass::Picture);
    for y in 50..130 {
        for x in 75..245 {
            let grey = pixel(&checks, x, y)[0];
            assert!(grey.abs_diff(188) <= 6, "{grey} at {x}, {y}");
        }
    }
    // A picture that is none is said, with which.
    std::fs::write(folder.path().join("checks.png"), b"\x89PNG and no more").unwrap();
    std::fs::write(
        folder.path().join("again.gltf"),
        std::fs::read(folder.path().join("checks.gltf")).unwrap(),
    )
    .unwrap();
    let said = from_file(folder.path(), "again.gltf", "", Pass::Picture)
        .err()
        .expect("no picture");
    assert!(said.contains("its picture 0"), "{said}");
}

#[test]
fn corners_given_colors_are_drawn_in_them_with_no_light() {
    let folder = tempfile::tempdir().expect("a folder");
    let mut file = Writing::default();
    let (points, indices) = file.sheet();
    // Red on the left and blue on the right, as bytes, with how clear each is.
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];
    let colors = file.shares(4, &[red, blue, blue, red].concat());
    file.glb(
        folder.path(),
        "colored.glb",
        &format!(
            "{SCENE},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{points},\"COLOR_0\":{colors}}},\"indices\":{indices}}}]}}]"
        ),
    );
    let frame = sheet_of(folder.path(), "colored.glb", SUN, Pass::Picture);
    let [r, g, b] = pixel(&frame, 72, 90);
    assert!(r > 250 && g == 0 && b < 40, "{:?}", pixel(&frame, 72, 90));
    let [r, g, b] = pixel(&frame, 247, 90);
    assert!(r < 40 && g == 0 && b > 250, "{:?}", pixel(&frame, 247, 90));
    // Halfway it is half of each, in light: 188 of 255.
    let [r, _, b] = pixel(&frame, 160, 90);
    assert!(r.abs_diff(188) <= 2 && b.abs_diff(188) <= 2, "{r} {b}");
    // The clip's color is for a part with none of its own.
    let tinted = sheet_of(folder.path(), "colored.glb", "", Pass::Picture);
    assert!(tinted == sheet_of(folder.path(), "colored.glb", SUN, Pass::Picture));
}

/// Where the sheet of `name` reaches at `frame`, with `set` said of its clip.
fn reach_at(folder: &std::path::Path, name: &str, set: &str, frame: i64) -> [u32; 4] {
    let drawn =
        posed(folder, name, set, "", Pass::Picture).unwrap_or_else(|error| panic!("{error}"));
    reach(&drawn.frame(Rate::FPS_24.time_of(frame), 1.0))
}

#[test]
fn a_files_animation_moves_its_nodes_as_the_clip_runs_or_as_its_seconds_say() {
    let folder = tempfile::tempdir().expect("a folder");
    // A sheet whose node goes half its own width to the right in a second, and one before it
    // that is never asked for.
    let mut file = Writing::default();
    let (points, indices) = file.sheet();
    let times = file.floats(1, &[0.0, 1.0]);
    let places = file.floats(3, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    let away = file.floats(3, &[0.0, 0.0, 0.0, 0.0, 50.0, 0.0]);
    file.glb(
        folder.path(),
        "slides.glb",
        &format!(
            concat!(
                "\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"children\":[1]}},{{\"mesh\":0}}],",
                "\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{}}},\"indices\":{}}}]}}],",
                "\"animations\":[{{\"channels\":[{{\"sampler\":0,\"target\":{{\"node\":1,\"path\":\"translation\"}}}}],",
                "\"samplers\":[{{\"input\":{},\"output\":{}}}]}},",
                "{{\"name\":\"slide\",\"channels\":[{{\"sampler\":0,\"target\":{{\"node\":0,\"path\":\"translation\"}}}}],",
                "\"samplers\":[{{\"input\":{},\"output\":{}}}]}}]",
            ),
            points, indices, times, away, times, places
        ),
    );
    let rest = [70, 45, 250, 135];
    let by = |pixels: u32| [rest[0] + pixels, rest[1], rest[2] + pixels, rest[3]];
    let at = |set: &str, frame: i64| reach_at(folder.path(), "slides.glb", set, frame);
    // Asked for no animation, it is at rest however long the clip has run.
    assert!(reaches(at("", 0), rest) && reaches(at("", 12), rest));
    // Named, or numbered, it is as far into it as the clip has run: its own size is the one it
    // has at rest, so half its width is 90 pixels.
    assert!(reaches(at("animation=\"slide\"", 0), rest));
    assert!(
        reaches(at("animation=\"slide\"", 12), by(45)),
        "{:?}",
        at("animation=\"slide\"", 12)
    );
    assert!(reaches(at("animation=\"1\"", 18), by(67)));
    // Past its end it starts again, or stays at its end.
    assert!(reaches(at("animation=\"slide\"", 36), by(45)));
    // (There its right side is past the frame's.)
    let held = at("animation=\"slide\" loop=false", 36);
    assert!(held[0].abs_diff(160) <= 1 && held[2] == 320, "{held:?}");
    // `seconds` says how far into it in place of the clip's time: held, or keyed at any speed
    // and either way.
    assert!(reaches(at("animation=\"slide\" seconds=0.5", 0), by(45)));
    assert!(reaches(at("animation=\"slide\" seconds=0.5", 30), by(45)));
    assert!(reaches(
        at("animation=\"slide\" seconds={0f:0 48f:1}", 12),
        by(22)
    ));
    assert!(reaches(
        at("animation=\"slide\" seconds={0f:1 24f:0}", 6),
        by(67)
    ));
    // In its passes it is where it is in the picture.
    for pass in [Pass::Ids, Pass::Depth] {
        let drawn = posed(folder.path(), "slides.glb", "animation=\"slide\"", "", pass).unwrap();
        let there = reach(&drawn.frame(Rate::FPS_24.time_of(12), 1.0));
        assert!(reaches(there, by(45)), "{there:?}");
    }
    // An animation the file has none of is said, with those it has.
    let said = posed(
        folder.path(),
        "slides.glb",
        "animation=\"walk\"",
        "",
        Pass::Picture,
    )
    .err()
    .expect("no such animation");
    assert!(
        said.contains("has no animation `walk`: it has `0`, `slide`"),
        "{said}"
    );
}

/// `bends.glb` in `folder`: a sheet whose left corners are one bone's and whose right corners
/// are another's, which goes up by the sheet's height in a second of its animation `lift`. Its
/// corners go round from the top left.
fn bending_sheet(folder: &std::path::Path) {
    let mut file = Writing::default();
    let (points, indices) = file.sheet();
    let joints = file.accessor(
        &[0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        5121,
        4,
        "",
    );
    let weights = file.floats(4, &[1.0, 0.0, 0.0, 0.0].repeat(4));
    let times = file.floats(1, &[0.0, 1.0]);
    let places = file.floats(3, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    file.glb(
        folder,
        "bends.glb",
        &format!(
            concat!(
                "\"scene\":0,\"scenes\":[{{\"nodes\":[0,1,2]}}],",
                "\"nodes\":[{{\"mesh\":0,\"skin\":0}},{{}},{{}}],\"skins\":[{{\"joints\":[1,2]}}],",
                "\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"JOINTS_0\":{},\"WEIGHTS_0\":{}}},\"indices\":{}}}]}}],",
                "\"animations\":[{{\"name\":\"lift\",\"channels\":[{{\"sampler\":0,\"target\":{{\"node\":2,\"path\":\"translation\"}}}}],",
                "\"samplers\":[{{\"input\":{},\"output\":{}}}]}}]",
            ),
            points, joints, weights, indices, times, places
        ),
    );
}

#[test]
fn a_skin_bends_a_mesh_with_its_bones() {
    let folder = tempfile::tempdir().expect("a folder");
    bending_sheet(folder.path());
    for pass in [Pass::Picture, Pass::Ids, Pass::Depth] {
        let drawn = posed(folder.path(), "bends.glb", "animation=\"lift\"", "", pass).unwrap();
        // At rest it is the sheet: 180 across and 90 down about the middle.
        let rest = drawn.frame(Rate::FPS_24.time_of(0), 1.0);
        assert!(
            reaches(reach(&rest), [70, 45, 250, 135]),
            "{:?}",
            reach(&rest)
        );
        // A second in, its right side is its own height higher and its left where it was.
        let bent = drawn.frame(Rate::FPS_24.time_of(24), 1.0);
        assert!(
            reaches(reach(&bent), [70, 0, 250, 135]),
            "{:?}",
            reach(&bent)
        );
        assert!(lit(&bent, 245, 20) && !lit(&bent, 245, 60));
        assert!(lit(&bent, 75, 120) && !lit(&bent, 75, 30));
    }
}

#[test]
fn a_place_on_a_mesh_at_rest_stays_with_its_surface_where_a_skin_moves_it() {
    let folder = tempfile::tempdir().expect("a folder");
    bending_sheet(folder.path());
    let aovs = |accel: Accel, frame: i64| {
        posed_on(folder.path(), "bends.glb", "animation=\"lift\"", accel)
            .mesh_aovs(Rate::FPS_24.time_of(frame), 1.0)
    };
    let (rest, bent) = (aovs(Accel::Never, 0), aovs(Accel::Never, 24));
    assert_eq!(rest.clips, ["thing"]);
    let covered = |aovs: &MeshAovs| {
        let pixels = &aovs.pixels;
        (0..pixels.h)
            .flat_map(|y| (0..pixels.w).map(move |x| (x, y)))
            .map(|(x, y)| ((x, y), pixels.at(x, y)))
            .filter(|(_, pixel)| pixel.triangle.is_some())
            .collect::<Vec<_>>()
    };
    let less = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let far = |a: [f32; 3], b: [f32; 3]| less(a, b).iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let (at_rest, now) = (covered(&rest), covered(&bent));
    // The sheet, 180 by 90 pixels, and both its triangles, each pixel the clip's.
    assert!(
        (15_000..17_000).contains(&at_rest.len()),
        "{}",
        at_rest.len()
    );
    for (_, pixel) in at_rest.iter().chain(&now) {
        assert_eq!(pixel.entity, Some(0));
        assert!(pixel.primitive.is_some_and(|primitive| primitive < 2));
    }
    // At rest the world has each place on the sheet moved as one: by the same everywhere.
    let place = |pixel: &SurfacePixel| pixel.canonical.expect("a place at rest");
    let moved = less(at_rest[0].1.world, place(&at_rest[0].1));
    for (_, pixel) in &at_rest {
        assert!(far(less(pixel.world, place(pixel)), moved) < 1e-4);
    }
    // Bent, the right side is up in the world, by as much as the sheet is tall, while every
    // place on the sheet it shows is one the sheet has at rest.
    let (_, up) = now
        .iter()
        .find(|((x, y), _)| (*x, *y) == (245, 20))
        .expect("the bent sheet's right side");
    let (_, there) = at_rest
        .iter()
        .min_by(|a, b| far(place(&a.1), place(up)).total_cmp(&far(place(&b.1), place(up))))
        .expect("the sheet at rest");
    assert!(far(place(there), place(up)) < 0.01);
    assert!(there.world[1] - up.world[1] > 0.3, "{there:?} {up:?}");
    let reach = at_rest
        .iter()
        .fold([f32::MAX, f32::MIN, f32::MAX, f32::MIN], |r, (_, p)| {
            let at = place(p);
            [
                r[0].min(at[0]),
                r[1].max(at[0]),
                r[2].min(at[1]),
                r[3].max(at[1]),
            ]
        });
    for (_, pixel) in &now {
        let at = place(pixel);
        assert!(at[0] >= reach[0] - 0.01 && at[0] <= reach[1] + 0.01);
        assert!(at[1] >= reach[2] - 0.01 && at[1] <= reach[3] + 0.01);
    }
    // The GPU, where there is one, reads its own visibility buffer to the same surfaces, as near
    // as its arithmetic lets it: it may fuse multiplies and adds and divide to 2.5 ULP, so a
    // pixel right on an edge may see the other side of it. Every other pixel stands for the
    // same surface, and its numbers are the CPU's to within a hundred-thousandth of their size.
    if gauge_gpu::shared().is_some() {
        for (frame, cpu) in [(0, &rest), (24, &bent)] {
            let gpu = aovs(Accel::Always, frame);
            assert_eq!(gpu.clips, cpu.clips);
            let (g, c) = (&gpu.pixels, &cpu.pixels);
            assert_eq!((g.w, g.h), (c.w, c.h));
            // Motion is in pixels: as near as the frame is wide.
            let width = c.w as f32;
            let near = |g: f32, c: f32, size: f32| (g - c).abs() <= 1e-5 * size.max(c.abs());
            let mut on_edges = 0;
            // Of those, how many differ in which subsamples are covered, which one the pixel
            // stands for, and its triangle: said where there are too many.
            let mut differ = [0; 3];
            for (x, y) in (0..c.h).flat_map(|y| (0..c.w).map(move |x| (x, y))) {
                let (g, c) = (g.at(x, y), c.at(x, y));
                let which = |p: &SurfacePixel| {
                    let known = (p.motion.is_some(), p.canonical.is_some());
                    (
                        p.covered,
                        p.sample,
                        p.triangle,
                        p.entity,
                        p.primitive,
                        known,
                    )
                };
                if which(&g) != which(&c) {
                    on_edges += 1;
                    differ[0] += usize::from(g.covered != c.covered);
                    differ[1] += usize::from(g.sample != c.sample);
                    differ[2] += usize::from(g.triangle != c.triangle);
                    continue;
                }
                let numbers = |p: &SurfacePixel| {
                    let (moved, rest) = (
                        p.motion.unwrap_or_default(),
                        p.canonical.unwrap_or_default(),
                    );
                    [p.depth, p.normal[0], p.normal[1], p.normal[2]]
                        .into_iter()
                        .chain(p.world)
                        .chain(rest)
                        .map(|v| (v, 1.0))
                        .chain(moved.map(|v| (v, width)))
                        .collect::<Vec<_>>()
                };
                for ((gv, _), (cv, size)) in numbers(&g).into_iter().zip(numbers(&c)) {
                    assert!(
                        near(gv, cv, size),
                        "frame {frame} at {x} {y}: {gv} on the GPU, {cv} on the CPU"
                    );
                }
            }
            assert!(
                on_edges <= c.w * c.h / 1000,
                "frame {frame}: {on_edges} pixels stand for other surfaces than the CPU's \
                 (covered, subsample, triangle: {differ:?})"
            );
        }
    }
}

#[test]
fn a_morph_target_reshapes_a_mesh_by_its_weight() {
    let folder = tempfile::tempdir().expect("a folder");
    // The sheet, and a target that takes its two right corners up by the sheet's height.
    // Its corners go round from the top left: the second and third are on the right.
    let mut file = Writing::default();
    let (points, indices) = file.sheet();
    let lifted = file.floats(
        3,
        &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    );
    let times = file.floats(1, &[0.0, 1.0]);
    let weights = file.floats(1, &[0.0, 1.0]);
    let written = |file: &mut Writing, name: &str, rest: &str| {
        let animations = format!(
            concat!(
                "\"animations\":[{{\"name\":\"lift\",\"channels\":[{{\"sampler\":0,\"target\":{{\"node\":0,\"path\":\"weights\"}}}}],",
                "\"samplers\":[{{\"input\":{},\"output\":{}}}]}}]",
            ),
            times, weights
        );
        std::mem::take(file).glb(
            folder.path(),
            name,
            &format!(
                concat!(
                    "\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"mesh\":0}}],",
                    "\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{}}},\"indices\":{},",
                    "\"targets\":[{{\"POSITION\":{}}}]}}]{}}}],{}",
                ),
                points, indices, lifted, rest, animations
            ),
        );
    };
    let mut again = Writing {
        bytes: file.bytes.clone(),
        views: file.views.clone(),
        accessors: file.accessors.clone(),
    };
    written(&mut file, "morph.glb", "");
    written(&mut again, "half.glb", ",\"weights\":[0.5]");
    // With the animation, it is the sheet at its start and has its right side its own
    // height higher a second in, in the picture and in the passes.
    for pass in [Pass::Picture, Pass::Ids, Pass::Depth] {
        let drawn = posed(folder.path(), "morph.glb", "animation=\"lift\"", "", pass).unwrap();
        let rest = drawn.frame(Rate::FPS_24.time_of(0), 1.0);
        assert!(
            reaches(reach(&rest), [70, 45, 250, 135]),
            "{:?}",
            reach(&rest)
        );
        let lifted = drawn.frame(Rate::FPS_24.time_of(24), 1.0);
        assert!(
            reaches(reach(&lifted), [70, 0, 250, 135]),
            "{:?}",
            reach(&lifted)
        );
        assert!(lit(&lifted, 245, 20) && !lit(&lifted, 245, 60));
        // Half a second in it is half way.
        let half = drawn.frame(Rate::FPS_24.time_of(12), 1.0);
        assert!(
            lit(&half, 245, 60) && !lit(&half, 245, 100),
            "{:?}",
            reach(&half)
        );
    }
    // With no animation named it is as its mesh's own weights have it: half way.
    let still = posed(folder.path(), "half.glb", "", "", Pass::Ids).unwrap();
    let frame = still.frame(Rate::FPS_24.time_of(0), 1.0);
    // It is half as tall again at rest, and is fitted to its clip as it is at rest: its
    // right side up, its left side down.
    assert!(
        reaches(reach(&frame), [100, 45, 220, 135]),
        "{:?}",
        reach(&frame)
    );
    assert!(
        lit(&frame, 215, 60) && !lit(&frame, 215, 120),
        "{:?}",
        reach(&frame)
    );
    assert!(
        lit(&frame, 105, 120) && !lit(&frame, 105, 60),
        "{:?}",
        reach(&frame)
    );
}

#[test]
fn a_files_camera_sees_the_mesh_as_the_file_has_it_wherever_the_clip_is() {
    let folder = tempfile::tempdir().expect("a folder");
    // The sheet, 2 across and 1 up about x and z at 0. A camera 5 from the sheet's middle and
    // to its right, turned to look at it, that goes in a second to straight before it; and one
    // a unit to the right of that place, tipped a quarter turn about its own line.
    let mut file = Writing::default();
    let (points, indices) = file.sheet();
    let times = file.floats(1, &[0.0, 1.0]);
    let places = file.floats(3, &[3.0, 0.5, 4.0, 0.0, 0.5, 5.0]);
    let (sin, cos) = (0.6f32.atan2(0.8) / 2.0).sin_cos();
    let turns = file.floats(4, &[0.0, sin, 0.0, cos, 0.0, 0.0, 0.0, 1.0]);
    let half = std::f32::consts::FRAC_1_SQRT_2;
    file.glb(
        folder.path(),
        "seen.glb",
        &format!(
            concat!(
                "\"scene\":0,\"scenes\":[{{\"nodes\":[0,1,2]}}],\"nodes\":[{{\"mesh\":0}},",
                "{{\"camera\":0,\"translation\":[3,0.5,4],\"rotation\":[0,{},0,{}]}},",
                "{{\"camera\":0,\"name\":\"tipped\",\"translation\":[1,0.5,5],\"rotation\":[0,0,{},{}]}}],",
                "\"cameras\":[{{\"name\":\"main\",\"type\":\"perspective\",\"perspective\":{{\"yfov\":0.5,\"znear\":0.1}}}}],",
                "\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{}}},\"indices\":{}}}]}}],",
                "\"animations\":[{{\"name\":\"move\",\"channels\":[",
                "{{\"sampler\":0,\"target\":{{\"node\":1,\"path\":\"translation\"}}}},",
                "{{\"sampler\":1,\"target\":{{\"node\":1,\"path\":\"rotation\"}}}}],",
                "\"samplers\":[{{\"input\":{},\"output\":{}}},{{\"input\":{},\"output\":{}}}]}}]",
            ),
            sin, cos, half, half, points, indices, times, places, times, turns
        ),
    );
    // Where the clip puts the mesh changes where the camera is said to be, and not what it sees.
    for set in [
        "animation=\"move\"",
        "animation=\"move\" x=0.2 y=-0.1 z=0.7 rotate_y=30 rotate_x=10 scale=1.5",
    ] {
        let mesh = posed(folder.path(), "seen.glb", set, "", Pass::Picture).unwrap();
        let held = mesh.mesh_file("thing").unwrap();
        assert_eq!(held.animations, [("move".to_owned(), 1.0)]);
        assert_eq!(held.playing, Some(0));
        assert_eq!(held.size, [2.0, 1.0, 0.0]);
        let names: Vec<&str> = held
            .cameras
            .iter()
            .map(|camera| camera.name.as_str())
            .collect();
        assert_eq!(names, ["main", "main"]);
        let seen = |camera: usize, frame: i64| {
            let at = Rate::FPS_24.time_of(frame);
            let place = mesh.mesh_camera("thing", camera, at).expect("a camera");
            let fov = place.fov.expect("a lens");
            assert!((fov - 0.5f64.to_degrees()).abs() < 1e-9);
            let camera = format!(
                "  track V2 video\n    clip cam gen=camera@1 at=0f dur=48f\n      set x={} y={} z={} pan={} tilt={} roll={} fov={fov}\n",
                place.x, place.y, place.z, place.pan, place.tilt, place.roll
            );
            let through = posed(folder.path(), "seen.glb", set, &camera, Pass::Picture).unwrap();
            reach(&through.frame(at, 1.0))
        };
        // From the right, the sheet's near end is larger and its middle is the frame's: where
        // the file's own numbers put its corners, by hand.
        let from_right = seen(0, 0);
        assert!(
            reaches(from_right, [110, 50, 224, 130]),
            "{set}: {from_right:?}"
        );
        // Straight on from 5 away through a lens of half a radian, it is 141 across and 70.5
        // down about the middle.
        let straight = seen(0, 24);
        assert!(reaches(straight, [90, 55, 230, 125]), "{set}: {straight:?}");
        // Tipped a quarter turn the way glTF turns, the sheet stands on end above the middle.
        let tipped = seen(1, 0);
        assert!(reaches(tipped, [125, 0, 195, 90]), "{set}: {tipped:?}");
    }
    // Outside its clip, and of a camera the file has not, there is nothing to say.
    let mesh = posed(folder.path(), "seen.glb", "", "", Pass::Picture).unwrap();
    assert!(mesh
        .mesh_camera("thing", 0, Rate::FPS_24.time_of(48))
        .is_none());
    assert!(mesh
        .mesh_camera("thing", 2, Rate::FPS_24.time_of(0))
        .is_none());
    assert!(mesh.mesh_file("nothing").is_err());
}

#[test]
fn what_is_added_to_a_set_is_hidden_by_the_sets_sides_before_it() {
    let folder = tempfile::tempdir().expect("a folder");
    // A set of two walls a unit apart, the near one half as wide, with the camera that saw
    // them from 5 before the near one.
    let mut file = Writing::default();
    let far = file.floats(
        3,
        &[
            -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 0.0, -1.0, -1.0, 0.0, -1.0,
        ],
    );
    let near = file.floats(
        3,
        &[-1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0],
    );
    let indices = file.shorts(&[0, 1, 2, 0, 2, 3]);
    file.glb(
        folder.path(),
        "set.glb",
        &format!(
            concat!(
                "\"scene\":0,\"scenes\":[{{\"nodes\":[0,1]}}],",
                "\"nodes\":[{{\"mesh\":0}},{{\"camera\":0,\"translation\":[0,0.5,5]}}],",
                "\"cameras\":[{{\"type\":\"perspective\",\"perspective\":{{\"yfov\":0.5,\"znear\":0.1}}}}],",
                "\"meshes\":[{{\"primitives\":[",
                "{{\"attributes\":{{\"POSITION\":{}}},\"indices\":{},\"material\":0}},",
                "{{\"attributes\":{{\"POSITION\":{}}},\"indices\":{},\"material\":1}}]}}],",
                "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[0,0,1,1]}}}},",
                "{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[0,1,0,1]}}}}]",
            ),
            far, indices, near, indices
        ),
    );
    let set = posed(folder.path(), "set.glb", "", "", Pass::Picture).unwrap();
    let place = set
        .mesh_camera("thing", 0, Rate::FPS_24.time_of(0))
        .unwrap();
    // A camera the file does not hold, said to be where the file's is, is put where it is:
    // all but its lens, which is no part of where it stands.
    let said = gauge_compose::FileView {
        eye: [0.0, 0.5, 5.0],
        ..gauge_compose::FileView::ORIGIN
    };
    let view = set
        .mesh_view("thing", &said, Rate::FPS_24.time_of(0))
        .unwrap();
    assert_eq!(view.fov, None);
    assert_eq!(
        gauge_compose::CameraPlace {
            fov: place.fov,
            ..view
        },
        place
    );
    // Turned a quarter round to look along the file's x, it pans a quarter round.
    let aside = gauge_compose::FileView {
        right: [0.0, 0.0, 1.0],
        forward: [1.0, 0.0, 0.0],
        ..said
    };
    let aside = set
        .mesh_view("thing", &aside, Rate::FPS_24.time_of(0))
        .unwrap();
    assert!((aside.pan - place.pan - 90.0).abs() < 1e-9, "{aside:?}");
    assert!(set
        .mesh_view("thing", &said, Rate::FPS_24.time_of(48))
        .is_none());
    // The set is a unit long and half the frame's height tall, so its walls are a quarter of
    // the frame's height either side of its clip's z, the far one behind. A red ball between
    // them, across the near wall's edge, on a track under the set's.
    let with_ball = |z: f64, pass: Pass| {
        let more = format!(
            concat!(
                "  track V2 video\n    clip ball gen=mesh@1 at=0f dur=48f\n",
                "      set kind=sphere width=0.2 height=0.2 length=0.2 color=#ff0000 z={}\n",
                "  track V3 video\n    clip cam gen=camera@1 at=0f dur=48f\n",
                "      set x={} y={} z={} pan={} tilt={} roll={} fov={}\n",
            ),
            z,
            place.x,
            place.y,
            place.z,
            place.pan,
            place.tilt,
            place.roll,
            place.fov.unwrap()
        );
        posed(folder.path(), "set.glb", "", &more, pass)
            .unwrap()
            .frame(Rate::FPS_24.time_of(0), 1.0)
    };
    // Between the walls: the near wall hides its left half, and it hides the far wall.
    let between = with_ball(0.0, Pass::Picture);
    assert_eq!(pixel(&between, 150, 90), [0, 255, 0]);
    assert_eq!(pixel(&between, 170, 90), [255, 0, 0]);
    // Before both, all of it shows; behind both, none of it.
    let before = with_ball(-0.5, Pass::Picture);
    assert_eq!(pixel(&before, 150, 90), [255, 0, 0]);
    assert_eq!(pixel(&before, 170, 90), [255, 0, 0]);
    let behind = with_ball(0.5, Pass::Picture);
    assert_eq!(pixel(&behind, 150, 90), [0, 255, 0]);
    assert_eq!(pixel(&behind, 170, 90), [0, 0, 255]);
    // And so in the passes: where the ball shows it is its own clip, nearer than the far wall
    // and farther than the near one.
    let ids = with_ball(0.0, Pass::Ids);
    assert_ne!(pixel(&ids, 170, 90), pixel(&ids, 150, 90));
    assert_eq!(pixel(&ids, 150, 90), pixel(&ids, 190, 60));
    let depth = with_ball(0.0, Pass::Depth);
    let grey = |x: u32, y: u32| pixel(&depth, x, y)[0];
    assert!(grey(150, 90) > grey(170, 90) && grey(170, 90) > grey(190, 60));
}

#[test]
fn textured_and_colored_gltfs_match_cpu_on_gpu_and_share_multi_aov_bins() {
    if gauge_gpu::shared().is_none() {
        eprintln!("no GPU; skipping");
        return;
    }
    let folder = tempfile::tempdir().expect("a folder");

    // 1. Textured glTF with Clamp wrap + baseColorFactor tint (exercises GPU cache_key hit).
    let grad = png(16, 16, |x, y| {
        [(x * 16).min(255) as u8, (y * 16).min(255) as u8, 220]
    });
    let mut g1 = Writing::default();
    let (pts, idx) = g1.sheet();
    let nrm = g1.floats(3, &[0.0, 0.0, 1.0].repeat(4));
    let uvs = g1.floats(2, &[-0.2, -0.2, 1.2, -0.2, 1.2, 1.2, -0.2, 1.2]);
    let pic = g1.view(&grad);
    g1.glb(
        folder.path(),
        "grad_clamp.glb",
        &format!(
            concat!(
                "{},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},",
                "\"indices\":{},\"material\":0}}]}}],",
                "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[0.9,0.8,1.0,1.0],\"baseColorTexture\":{{\"index\":0}}}}}}],",
                "\"textures\":[{{\"source\":0,\"sampler\":0}}],\"samplers\":[{{\"wrapS\":33071,\"wrapT\":33071}}],",
                "\"images\":[{{\"bufferView\":{},\"mimeType\":\"image/png\"}}]",
            ),
            SCENE, pts, nrm, uvs, idx, pic
        ),
    );

    // 2. Second distinct textured glTF with Mirror + Repeat wrap + mipmapped 128×128 checkerboard
    // (exercises multi-atlas merging + trilinear mipmap sampling + non-zero Motion vectors).
    let checks = png(128, 128, |x, y| {
        if ((x / 2) + (y / 2)) % 2 == 0 {
            [240, 200, 60]
        } else {
            [30, 80, 190]
        }
    });
    let mut g2 = Writing::default();
    let (pts, idx) = g2.sheet();
    let nrm = g2.floats(3, &[0.0, 0.0, 1.0].repeat(4));
    let uvs = g2.floats(2, &[-0.5, 0.0, 2.5, 0.0, 2.5, 2.5, -0.5, 2.5]);
    let pic = g2.view(&checks);
    g2.glb(
        folder.path(),
        "checks_mirror.glb",
        &format!(
            concat!(
                "{},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},",
                "\"indices\":{},\"material\":0}}]}}],",
                "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":0}}}}}}],",
                "\"textures\":[{{\"source\":0,\"sampler\":0}}],\"samplers\":[{{\"wrapS\":33648,\"wrapT\":10497}}],",
                "\"images\":[{{\"bufferView\":{},\"mimeType\":\"image/png\"}}]",
            ),
            SCENE, pts, nrm, uvs, idx, pic
        ),
    );

    // 3. Vertex-colored glTF (`COLOR_0` linear interpolation, unlit despite sun light).
    let mut g3 = Writing::default();
    let (pts, idx) = g3.sheet();
    let cols = g3.shares(
        4,
        &[
            [255u8, 30, 30, 255],
            [30, 255, 30, 255],
            [30, 30, 255, 255],
            [255, 255, 30, 255],
        ]
        .concat(),
    );
    g3.glb(
        folder.path(),
        "vcolor.glb",
        &format!(
            "{SCENE},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{pts},\"COLOR_0\":{cols}}},\"indices\":{idx}}}]}}]"
        ),
    );

    // Single textured glTF GPU vs CPU + second-frame GPU texture cache hit check.
    let single_doc = format!(
        concat!(
            "gauge 1\nproject name=\"SingleTex\"\nsequence s1 rate=24 size=320x180\n",
            "  track V1 video\n    clip t1 gen=mesh@1 at=0f dur=24f\n",
            "      set file=\"{}\" height=0.6 rotate_y=25\n",
        ),
        folder.path().join("grad_clamp.glb").display()
    );
    let single_proj = parse_document(&single_doc, Catalog::builtin())
        .unwrap_or_else(|e| panic!("{e:?}"))
        .project;
    let make_comp = |proj: &gauge_model::Project, pass: Pass, accel: gauge_compose::Accel| {
        Compositor::new(
            proj,
            Catalog::builtin(),
            &ComposeOptions {
                pass,
                accel,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let at = Rate::FPS_24.time_of(4);
    let single_gpu = make_comp(&single_proj, Pass::Picture, gauge_compose::Accel::Always);
    let single_cpu = make_comp(&single_proj, Pass::Picture, gauge_compose::Accel::Never);
    let g_f1 = single_gpu
        .frame_on_gpu(at, 1.0)
        .expect("single glTF on GPU");
    let g_f2 = single_gpu
        .frame_on_gpu(at, 1.0)
        .expect("single glTF cache hit");
    assert_eq!(g_f1.rgba, g_f2.rgba, "cached texture atlas diverged");
    let c_f1 = single_cpu.frame(at, 1.0);
    let diff_stats = |a: &gauge_compose::Frame, b: &gauge_compose::Frame| -> (f64, f64, u8) {
        let mut sum = 0u64;
        let mut over2 = 0usize;
        let mut most = 0u8;
        for (&x, &y) in a.rgba.iter().zip(&b.rgba) {
            let d = x.abs_diff(y);
            sum += u64::from(d);
            most = most.max(d);
            if d > 2 {
                over2 += 1;
            }
        }
        (
            sum as f64 / a.rgba.len() as f64,
            over2 as f64 / a.rgba.len() as f64,
            most,
        )
    };
    let (mean, over2, most) = diff_stats(&g_f1, &c_f1);
    assert!(
        mean < 0.25 && over2 < 0.002,
        "single textured glTF GPU vs CPU: mean {mean:.3}, >2 {:.3}%, most {most}",
        over2 * 100.0
    );

    // Mixed scene: TWO distinct textured glTFs + vertex-colored glTF + lit box under sun shadow.
    let mixed_doc = format!(
        concat!(
            "gauge 1\nproject name=\"MixedGltf\"\nsequence s1 rate=24 size=320x180\n",
            "  track V1 video\n",
            "    clip t1 gen=mesh@1 at=0f dur=24f\n",
            "      set file=\"{}\" height=0.55 x=-0.35 z=0.05 rotate_y=20\n",
            "  track V2 video\n",
            "    clip t2 gen=mesh@1 at=0f dur=24f\n",
            "      set file=\"{}\" height=0.55 x={{0f:0.05 12f:0.25}} z=-0.02 rotate_y=-18\n",
            "  track V3 video\n",
            "    clip vc gen=mesh@1 at=0f dur=24f\n",
            "      set file=\"{}\" height=0.45 x=0.42 z=0.08 rotate_y=-25\n",
            "  track V4 video\n",
            "    clip box gen=mesh@1 at=0f dur=24f\n",
            "      set kind=box width=0.25 height=0.25 length=0.25 color=#d05040 x=-0.1 y=0.05 z=-0.12 rotate_y=30\n",
            "  track V5 video\n",
            "    clip sun gen=light@1 at=0f dur=24f\n",
            "      set kind=directional rotate_y=45 rotate_x=30 shadow=1\n",
        ),
        folder.path().join("grad_clamp.glb").display(),
        folder.path().join("checks_mirror.glb").display(),
        folder.path().join("vcolor.glb").display(),
    );
    let mixed_proj = parse_document(&mixed_doc, Catalog::builtin())
        .unwrap_or_else(|e| panic!("{e:?}"))
        .project;
    let passes = [
        ("Picture", Pass::Picture),
        ("Ids", Pass::Ids),
        ("Depth", Pass::Depth),
        ("Normals", Pass::Normals),
        ("Motion", Pass::Motion),
        ("Clay", Pass::Clay),
    ];
    let gpu_comps: Vec<Compositor> = passes
        .iter()
        .map(|(_, pass)| make_comp(&mixed_proj, *pass, gauge_compose::Accel::Always))
        .collect();
    let refs: Vec<&Compositor> = gpu_comps.iter().collect();
    let batch = Compositor::frame_passes_on_gpu(&refs, at, 1.0);
    assert_eq!(batch.len(), passes.len());

    for ((name, pass), (gpu_comp, drawn)) in passes.iter().zip(gpu_comps.iter().zip(batch)) {
        let drawn = drawn.unwrap_or_else(|| panic!("{name} fell back to CPU in multi-AOV batch"));
        let solo = gpu_comp
            .frame_on_gpu(at, 1.0)
            .unwrap_or_else(|| panic!("{name} fell back to CPU solo"));
        assert_eq!(
            drawn.rgba, solo.rgba,
            "{name} multi-AOV batch diverged from solo GPU pass"
        );
        let cpu = make_comp(&mixed_proj, *pass, gauge_compose::Accel::Never).frame(at, 1.0);
        let (mean, over2, most) = diff_stats(&drawn, &cpu);
        assert!(
            mean < 1.0 && over2 < 0.005,
            "mixed glTF {name} GPU vs CPU: mean {mean:.3}, >2 {:.3}%, most {most}",
            over2 * 100.0
        );
    }
}

/// Build a minimal valid animated glTF (embedded base64 buffer) with:
/// - `Root` node translating along +X (`0 -> 2.0` over `1.0s`) and turning +90° around Y
/// - `Arm_L` child node (small box offset left) oscillating along +Y over `1.0s`
/// - Named morph target `"squash"` that flattens Y by 50% and widens X by 40%
fn write_rigged_test_gltf(path: &std::path::Path) {
    // Unit cube vertices (8 corners) and 12 triangles (36 indices).
    let positions: [[f32; 3]; 8] = [
        [-0.2, -0.2, -0.2],
        [0.2, -0.2, -0.2],
        [0.2, 0.2, -0.2],
        [-0.2, 0.2, -0.2],
        [-0.2, -0.2, 0.2],
        [0.2, -0.2, 0.2],
        [0.2, 0.2, 0.2],
        [-0.2, 0.2, 0.2],
    ];
    // Morph target "squash": flatten Y by 50%, widen X by 40%.
    let squash: [[f32; 3]; 8] = positions.map(|[x, y, z]| [x * 0.4, -y * 0.5, z * 0.2]);
    let indices: [u16; 36] = [
        0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 4, 5, 0, 5, 1, 2, 6, 7, 2, 7, 3, 0, 3, 7, 0, 7, 4,
        1, 5, 6, 1, 6, 2,
    ];
    let times: [f32; 2] = [0.0, 1.0];
    let root_trans: [[f32; 3]; 2] = [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]];
    // Root rotates 90 degrees around Y: q(0) = [0,0,0,1], q(1) = [0, sin(45°), 0, cos(45°)].
    let s45 = std::f32::consts::FRAC_1_SQRT_2;
    let root_rot: [[f32; 4]; 2] = [[0.0, 0.0, 0.0, 1.0], [0.0, s45, 0.0, s45]];
    let arm_trans: [[f32; 3]; 2] = [[-0.45, 0.0, 0.0], [-0.45, 0.55, 0.0]];

    let mut bin = Vec::new();
    let push_f32 = |buf: &mut Vec<u8>, vals: &[f32]| -> (usize, usize) {
        while !buf.len().is_multiple_of(4) {
            buf.push(0);
        }
        let off = buf.len();
        for v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        (off, buf.len() - off)
    };
    let push_u16 = |buf: &mut Vec<u8>, vals: &[u16]| -> (usize, usize) {
        while !buf.len().is_multiple_of(4) {
            buf.push(0);
        }
        let off = buf.len();
        for v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        (off, buf.len() - off)
    };
    let pos_flat: Vec<f32> = positions.into_iter().flatten().collect();
    let sq_flat: Vec<f32> = squash.into_iter().flatten().collect();
    let rt_flat: Vec<f32> = root_trans.into_iter().flatten().collect();
    let rr_flat: Vec<f32> = root_rot.into_iter().flatten().collect();
    let at_flat: Vec<f32> = arm_trans.into_iter().flatten().collect();

    let (pos_off, pos_len) = push_f32(&mut bin, &pos_flat);
    let (sq_off, sq_len) = push_f32(&mut bin, &sq_flat);
    let (idx_off, idx_len) = push_u16(&mut bin, &indices);
    let (t_off, t_len) = push_f32(&mut bin, &times);
    let (rt_off, rt_len) = push_f32(&mut bin, &rt_flat);
    let (rr_off, rr_len) = push_f32(&mut bin, &rr_flat);
    let (at_off, at_len) = push_f32(&mut bin, &at_flat);

    let bin_path = path.with_extension("bin");
    std::fs::write(&bin_path, &bin).unwrap();
    let bin_name = bin_path.file_name().unwrap().to_string_lossy().into_owned();
    let gltf = serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"name": "Root", "mesh": 0, "children": [1], "translation": [0.0, 0.0, 0.0]},
            {"name": "Arm_L", "mesh": 0, "translation": [-0.45, 0.0, 0.0]}
        ],
        "meshes": [{
            "extras": {"targetNames": ["squash"]},
            "primitives": [{
                "attributes": {"POSITION": 0},
                "indices": 2,
                "targets": [{"POSITION": 1}]
            }]
        }],
        "animations": [{
            "name": "Walk",
            "samplers": [
                {"input": 3, "output": 4, "interpolation": "LINEAR"},
                {"input": 3, "output": 5, "interpolation": "LINEAR"},
                {"input": 3, "output": 6, "interpolation": "LINEAR"}
            ],
            "channels": [
                {"sampler": 0, "target": {"node": 0, "path": "translation"}},
                {"sampler": 1, "target": {"node": 0, "path": "rotation"}},
                {"sampler": 2, "target": {"node": 1, "path": "translation"}}
            ]
        }],
        "buffers": [{"uri": bin_name, "byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": pos_off, "byteLength": pos_len},
            {"buffer": 0, "byteOffset": sq_off, "byteLength": sq_len},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": idx_len},
            {"buffer": 0, "byteOffset": t_off, "byteLength": t_len},
            {"buffer": 0, "byteOffset": rt_off, "byteLength": rt_len},
            {"buffer": 0, "byteOffset": rr_off, "byteLength": rr_len},
            {"buffer": 0, "byteOffset": at_off, "byteLength": at_len}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 8, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5123, "count": 36, "type": "SCALAR"},
            {"bufferView": 3, "componentType": 5126, "count": 2, "type": "SCALAR"},
            {"bufferView": 4, "componentType": 5126, "count": 2, "type": "VEC3"},
            {"bufferView": 5, "componentType": 5126, "count": 2, "type": "VEC4"},
            {"bufferView": 6, "componentType": 5126, "count": 2, "type": "VEC3"}
        ]
    });
    std::fs::write(path, serde_json::to_vec(&gltf).unwrap()).unwrap();
}

#[test]
fn mesh_4d_controls_retime_parts_extrapolate_morph_and_report_health() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rigged.gltf");
    write_rigged_test_gltf(&path);
    let file = path.display();

    // 1. Inspect bones, morph targets, and motion health via Compositor::mesh_file.
    let base_doc = format!(
        "  track V1 video\n    clip actor gen=mesh@1 at=0f dur=72f\n      set file=\"{file}\" height=0.4 z=2.0 animation=\"Walk\"\n"
    );
    let comp = compositor(&base_doc, Pass::Picture);
    let info = comp.mesh_file("actor").expect("mesh_file");
    assert_eq!(info.bones, vec!["Root", "Arm_L"]);
    assert_eq!(info.morph_targets, vec!["squash"]);
    let health = info.motion_health.expect("motion_health");
    assert!(health.bones_checked >= 1);

    // 2. Per-part freeze (`arms=0`) keeps Arm_L lower than unedited Walk at t=0.75s (frame 18).
    let frozen_arms_doc = format!(
        "  track V1 video\n    clip actor gen=mesh@1 at=0f dur=72f\n      set file=\"{file}\" height=0.4 z=2.0 animation=\"Walk\" parts=\"arms=0\"\n"
    );
    let full_18 = frame_at(&base_doc, Pass::Picture, 18);
    let frozen_18 = frame_at(&frozen_arms_doc, Pass::Picture, 18);
    assert_ne!(
        reach(&full_18),
        reach(&frozen_18),
        "freezing arms=0 must change silhouette compared to full animation"
    );
    // In glTF Y-up -> Gauge Y-down, moving Arm_L up (+Y) makes top edge smaller (higher on screen).
    assert!(
        reach(&full_18)[1] < reach(&frozen_18)[1],
        "animated arm should reach higher on screen than frozen arm: full={:?} frozen={:?}",
        reach(&full_18),
        reach(&frozen_18)
    );

    // 3. `past_end=extrapolate` continues moving past t=1.0s (frame 36) whereas `past_end=hold` stops.
    let hold_doc = format!(
        "  track V1 video\n    clip actor gen=mesh@1 at=0f dur=72f\n      set file=\"{file}\" height=0.4 z=2.5 animation=\"Walk\" past_end=hold parts=\"turn=0\"\n"
    );
    let extrap_doc = format!(
        "  track V1 video\n    clip actor gen=mesh@1 at=0f dur=72f\n      set file=\"{file}\" height=0.4 z=2.5 animation=\"Walk\" past_end=extrapolate parts=\"turn=0\"\n"
    );
    let hold_36 = reach(&frame_at(&hold_doc, Pass::Picture, 36));
    let extrap_36 = reach(&frame_at(&extrap_doc, Pass::Picture, 36));
    assert!(
        extrap_36[2] > hold_36[2] + 5,
        "extrapolate must continue advancing right past animation end: hold={hold_36:?} extrap={extrap_36:?}"
    );

    // 4. Keyframeable morph target override (`morphs="squash=1.0"` + `morph_weight=1.0` vs `0.0`).
    let rest_morph_doc = format!(
        "  track V1 video\n    clip actor gen=mesh@1 at=0f dur=24f\n      set file=\"{file}\" height=0.5 z=1.5 morphs=\"squash=1.0\" morph_weight=0\n"
    );
    let full_morph_doc = format!(
        "  track V1 video\n    clip actor gen=mesh@1 at=0f dur=24f\n      set file=\"{file}\" height=0.5 z=1.5 morphs=\"squash=1.0\" morph_weight=1\n"
    );
    let rest_box = reach(&frame_at(&rest_morph_doc, Pass::Picture, 0));
    let squash_box = reach(&frame_at(&full_morph_doc, Pass::Picture, 0));
    let rest_w = rest_box[2] - rest_box[0];
    let rest_h = rest_box[3] - rest_box[1];
    let sq_w = squash_box[2] - squash_box[0];
    let sq_h = squash_box[3] - squash_box[1];
    assert!(
        sq_w > rest_w && sq_h < rest_h,
        "squash morph must widen and flatten the mesh: rest=({rest_w}x{rest_h}) squash=({sq_w}x{sq_h})"
    );
}

#[test]
fn usda_mesh_renders_and_legacy_proxy_kinds_are_rejected() {
    use gauge_compose::Accel;
    use gauge_model::Time;

    // 1. Legacy coarse built-in proxies (`car`, `human`, `room`) are strictly rejected by the catalog.
    for legacy in ["car", "human", "room"] {
        let bad_doc = format!(
            "gauge 1\nproject name=\"legacy\"\nsequence s1 rate=24 size=160x90\n  track V1 video\n    clip p gen=mesh@1 at=0f dur=24f\n      set kind={legacy}\n"
        );
        assert!(
            gauge_lang::parse_document(&bad_doc, Catalog::builtin()).is_err(),
            "legacy proxy kind={legacy} should be rejected"
        );
    }

    // 2. Author a procedural quad/n-gon GeoTable, export to OpenUSD (.usda), and render via `gen=mesh@1 file=`.
    let tmp = tempfile::tempdir().unwrap();
    let usda_path = tmp.path().join("hero.usda");
    let geo = gauge_geom::sop::seed_box([1.2, 1.0, 1.4], [2, 2, 2]).unwrap();
    let geo = gauge_geom::sop::subdivide_catmull_clark(&geo, 1).unwrap();
    let mut stage = gauge_interchange::usd::UsdStage::new("World");
    stage.children.push(gauge_interchange::usd::UsdPrim::Mesh(
        gauge_interchange::usd::UsdMesh::from_geo("Hero", geo),
    ));
    std::fs::write(&usda_path, gauge_interchange::usd::write_usda(&stage)).unwrap();

    let doc = format!(
        "gauge 1\n\
        project name=\"usda_render\"\n\
        sequence s1 rate=24 size=320x180 audio=48000\n  \
          track V1 video\n    \
            clip stage gen=mesh@1 at=0f dur=24f\n      \
              set kind=box width=5.0 height=2.6 length=5.0 color=#556070 x=0 y=0 z=2.8\n  \
          track V2 video\n    \
            clip hero gen=mesh@1 at=0f dur=24f\n      \
              set file=\"{}\" height=0.9 color=#c83228 x=0 y=0.1 z=2.2 rotate_y=28\n",
        usda_path.display().to_string().replace('\\', "/")
    );
    let proj = gauge_lang::parse_document(&doc, Catalog::builtin())
        .unwrap()
        .project;
    let cpu = Compositor::new(
        &proj,
        Catalog::builtin(),
        &ComposeOptions {
            pass: Pass::Clay,
            accel: Accel::Never,
            ..Default::default()
        },
    )
    .unwrap();
    let f0_cpu = cpu.frame(Time::ZERO, 1.0);
    let non_black = f0_cpu
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 10 || px[1] > 10 || px[2] > 10)
        .count();
    assert!(
        non_black > 500,
        "rendered OpenUSD .usda mesh should cover frame pixels (non_black={non_black})"
    );

    // 3. Animated OpenUSD `.usda` (`xformOp:transform.timeSamples`) plays back smoothly across frames.
    let anim_path = tmp.path().join("moving_shard.usda");
    let shard = gauge_geom::sop::seed_box([0.5, 0.5, 0.5], [1, 1, 1]).unwrap();
    let mut anim_stage = gauge_interchange::usd::UsdStage::new("World");
    anim_stage.fps = 24.0;
    anim_stage.start_frame = Some(0.0);
    anim_stage.end_frame = Some(12.0);
    let mut xf = gauge_interchange::usd::UsdXform::new("Shard_0");
    xf.transform = gauge_interchange::usd::UsdTransform::TimeSampledMatrices(vec![
        (
            0.0,
            gauge_interchange::usd::UsdTransform::matrix_from_se3(
                [-0.6, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ),
        ),
        (
            12.0,
            gauge_interchange::usd::UsdTransform::matrix_from_se3(
                [0.6, 0.2, 0.0],
                [0.0, (0.5f64).sin(), 0.0, (0.5f64).cos()],
            ),
        ),
    ]);
    xf.children.push(gauge_interchange::usd::UsdPrim::Mesh(
        gauge_interchange::usd::UsdMesh::from_geo("Geo", shard),
    ));
    anim_stage
        .children
        .push(gauge_interchange::usd::UsdPrim::Xform(xf));
    std::fs::write(&anim_path, gauge_interchange::usd::write_usda(&anim_stage)).unwrap();

    let anim_doc = format!(
        "gauge 1\n\
        project name=\"usda_anim\"\n\
        sequence s1 rate=24 size=160x90 audio=48000\n  \
          track V1 video\n    \
            clip shard gen=mesh@1 at=0f dur=24f\n      \
              set file=\"{}\" animation=\"usd\" height=0.6 color=#e05030 z=2.0\n",
        anim_path.display().to_string().replace('\\', "/")
    );
    let anim_proj = gauge_lang::parse_document(&anim_doc, Catalog::builtin())
        .unwrap()
        .project;
    let anim_comp = Compositor::new(
        &anim_proj,
        Catalog::builtin(),
        &ComposeOptions {
            pass: Pass::Clay,
            accel: Accel::Never,
            ..Default::default()
        },
    )
    .unwrap();
    let f0 = anim_comp.frame(Time::ZERO, 1.0);
    let f10 = anim_comp.frame(Rate::FPS_24.time_of(10), 1.0);
    let changed_px = f0
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(f10.rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a[0].abs_diff(b[0]) > 8)
        .count();
    assert!(
        changed_px > 50,
        "animated OpenUSD .usda shard should move between frame 0 and frame 10 (changed_px={changed_px})"
    );
}

#[test]
fn camera_look_at_tracks_3d_subject_in_vertical_orbit() {
    let doc = concat!(
        "gauge 1\n",
        "project name=\"look_at_orbit\"\n",
        "sequence s1 rate=24 size=180x320 audio=48000\n",
        "  track V1 video\n",
        "    clip hero gen=mesh@1 at=0f dur=24f\n",
        "      set kind=sphere width=0.25 height=0.25 length=0.25 color=#ff2020 x=-0.12 y=0.06 z=2.2\n",
        "  track V2 video\n",
        "    clip cam gen=camera@1 at=0f dur=24f\n",
        "      set x={0f:-0.65 12f:0.65} y=-0.12 z=0.4 look_at=\"hero\" fov=42\n",
    );
    let project = gauge_lang::parse_document(doc, Catalog::builtin())
        .unwrap()
        .project;
    let comp = Compositor::new(&project, Catalog::builtin(), &ComposeOptions::default()).unwrap();

    for frame_idx in [0, 6, 12] {
        let fr = comp.frame(Rate::FPS_24.time_of(frame_idx), 1.0);
        let (mut sx, mut sy, mut n) = (0.0, 0.0, 0usize);
        for y in 0..fr.height as usize {
            for x in 0..fr.width as usize {
                let i = (y * fr.width as usize + x) * 4;
                if fr.rgba[i] > 120 && fr.rgba[i + 1] < 60 && fr.rgba[i + 2] < 60 {
                    sx += x as f64;
                    sy += y as f64;
                    n += 1;
                }
            }
        }
        assert!(
            n > 40,
            "hero must stay visible at frame {frame_idx} (n={n})"
        );
        let cx = sx / n as f64;
        let cy = sy / n as f64;
        assert!(
            (cx - 90.0).abs() < 3.0 && (cy - 160.0).abs() < 3.0,
            "look_at camera must keep target centered on 9:16 frame {frame_idx}: got ({cx:.1}, {cy:.1})"
        );
    }
}

#[test]
fn camera_toric_framing_holds_headroom_and_horizontal_offset() {
    // Subject placed at awkward height/y/z (`height=1.62 y=0.44 z=0.35`): without `framing`,
    // blind coordinates clip off-screen; with `framing=full headroom=0.12 frame_x=-0.15`,
    // Toric projective framing must land top near y=0.12 and center x near 0.35.
    let doc = concat!(
        "gauge 1\n",
        "project name=\"toric_framing\"\n",
        "sequence s1 rate=24 size=320x180 audio=48000\n",
        "  track V1 video\n",
        "    clip hero gen=mesh@1 at=0f dur=12f\n",
        "      set kind=box width=0.35 height=1.62 length=0.25 color=#30d060 y=0.44 z=0.35\n",
        "  track V2 video\n",
        "    clip cam gen=camera@1 at=0f dur=12f\n",
        "      set look_at=\"hero\" framing=full headroom=0.12 frame_x=-0.15 fov=39\n",
    );
    let project = gauge_lang::parse_document(doc, Catalog::builtin())
        .unwrap()
        .project;
    let comp = Compositor::new(&project, Catalog::builtin(), &ComposeOptions::default()).unwrap();
    let fr = comp.frame(Rate::FPS_24.time_of(0), 1.0);
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (fr.width, 0u32, fr.height, 0u32);
    let mut n = 0usize;
    for y in 0..fr.height {
        for x in 0..fr.width {
            let i = ((y * fr.width + x) * 4) as usize;
            if fr.rgba[i + 1] > 100 && fr.rgba[i] < 80 {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                n += 1;
            }
        }
    }
    assert!(n > 200, "hero must be clearly framed (n={n})");
    let top_frac = min_y as f64 / fr.height as f64;
    let bot_frac = (max_y + 1) as f64 / fr.height as f64;
    let cx_frac = ((min_x + max_x) as f64 * 0.5) / fr.width as f64;
    assert!(
        (top_frac - 0.12).abs() < 0.05,
        "expected headroom ~0.12, got top={top_frac:.3} (bot={bot_frac:.3})"
    );
    assert!(
        bot_frac < 0.98,
        "full framing must not clip bottom edge (bot={bot_frac:.3})"
    );
    assert!(
        (cx_frac - 0.35).abs() < 0.05,
        "expected frame_x=-0.15 -> screen cx ~0.35, got {cx_frac:.3}"
    );
}

#[test]
fn camera_toric_avoid_clears_bottom_pill_overlay() {
    let doc = concat!(
        "gauge 1\n",
        "project name=\"toric_avoid\"\n",
        "sequence s1 rate=24 size=320x180 audio=48000\n",
        "  track V1 video\n",
        "    clip hero gen=mesh@1 at=0f dur=12f\n",
        "      set kind=box width=0.35 height=1.62 length=0.25 color=#30d060 y=0.3 z=0.4\n",
        "  track V2 video\n",
        "    clip pill_bg gen=shape@1 at=0f dur=12f\n",
        "      set kind=rect x=0 y=0.38 width=0.8 height=0.12 fill=#202030\n",
        "  track V3 video\n",
        "    clip cam gen=camera@1 at=0f dur=12f\n",
        "      set look_at=\"hero\" framing=full headroom=0.08 avoid=\"pill_bg\" fov=39\n",
    );
    let project = gauge_lang::parse_document(doc, Catalog::builtin())
        .unwrap()
        .project;
    let comp = Compositor::new(&project, Catalog::builtin(), &ComposeOptions::default()).unwrap();
    let fr = comp.frame(Rate::FPS_24.time_of(0), 1.0);
    let (mut min_y, mut max_y, mut n) = (fr.height, 0u32, 0usize);
    for y in 0..fr.height {
        for x in 0..fr.width {
            let i = ((y * fr.width + x) * 4) as usize;
            if fr.rgba[i + 1] > 100 && fr.rgba[i] < 80 {
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                n += 1;
            }
        }
    }
    assert!(n > 100, "hero must stay clearly visible (n={n})");
    let top_frac = min_y as f64 / fr.height as f64;
    let bot_frac = (max_y + 1) as f64 / fr.height as f64;
    // Pill sits at `cy=0.88, h=0.12` -> `top=0.82`; Toric `avoid="pill_bg"` must keep mesh strictly above it!
    assert!(
        (top_frac - 0.08).abs() < 0.05,
        "expected headroom ~0.08, got {top_frac:.3}"
    );
    assert!(
        bot_frac <= 0.82,
        "avoid=\"pill_bg\" must keep subject bottom strictly above pill top (0.82), got {bot_frac:.3}"
    );
}

#[test]
fn gltf_pbr_materials_unlit_emissive_backface_culling_and_gpu_parity() {
    use gauge_compose::Accel;

    let folder = tempfile::tempdir().expect("tempdir");
    let red_tex = png(8, 8, |_, _| [255, 0, 0]);

    // 1. Multi-material glTF: left half = PBR textured (roughness=0.35, metallic=0.1, doubleSided=false),
    //    right half = KHR_materials_unlit textured, bottom strip = dark base + bright green emissiveFactor.
    let mut w = Writing::default();
    let p_left = w.floats(
        3,
        &[
            -1.0, 0.5, 0.0, // TL
            -1.0, -0.5, 0.0, // BL
            0.0, -0.5, 0.0, // BR
            0.0, 0.5, 0.0, // TR
        ],
    );
    let p_right = w.floats(
        3,
        &[
            0.0, 0.5, 0.0, // TL
            0.0, -0.5, 0.0, // BL
            1.0, -0.5, 0.0, // BR
            1.0, 0.5, 0.0, // TR
        ],
    );
    let p_glow = w.floats(
        3,
        &[
            -0.5, -0.1, 0.05, // TL
            -0.5, -0.5, 0.05, // BL
            0.5, -0.5, 0.05, // BR
            0.5, -0.1, 0.05, // TR
        ],
    );
    let normals = w.floats(3, &[0.0, 0.0, 1.0].repeat(4));
    let uvs = w.floats(2, &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]);
    let idx = w.accessor(&[0u8, 1, 2, 0, 2, 3], 5121, 1, ""); // glTF CCW facing +Z (toward camera)
    let img_view = w.view(&red_tex);
    w.glb(
        folder.path(),
        "pbr_mix.glb",
        &format!(
            concat!(
                "{},\"meshes\":[{{\"primitives\":[",
                "{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},\"indices\":{},\"material\":0}},",
                "{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},\"indices\":{},\"material\":1}},",
                "{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{}}},\"indices\":{},\"material\":2}}",
                "]}}],",
                "\"materials\":[",
                "{{\"doubleSided\":false,\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":0}},\"roughnessFactor\":0.35,\"metallicFactor\":0.1}}}},",
                "{{\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":0}},\"roughnessFactor\":0.35}},\"extensions\":{{\"KHR_materials_unlit\":{{}}}}}},",
                "{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[0.02,0.02,0.02,1.0],\"roughnessFactor\":0.8,\"metallicFactor\":0.0}},\"emissiveFactor\":[0.0,1.5,0.0]}}",
                "],",
                "\"textures\":[{{\"source\":0}}],\"images\":[{{\"bufferView\":{},\"mimeType\":\"image/png\"}}]",
            ),
            SCENE, p_left, normals, uvs, idx, p_right, normals, uvs, idx, p_glow, normals, idx, img_view
        ),
    );

    let file = folder.path().join("pbr_mix.glb");
    let make_doc = |rot_y: i32| {
        format!(
            "gauge 1\n\
             project name=\"pbr_mix\"\n\
             sequence s1 rate=24 size=320x180 audio=48000\n  \
               track V1 video\n    \
                 clip m gen=mesh@1 at=0f dur=24f\n      \
                   set file=\"{}\" height=0.5 rotate_y={rot_y}\n  \
               track L1 video\n    \
                 clip sun gen=light@1 at=0f dur=24f\n      \
                   set kind=directional x=0.9 y=0.0 z=0.35 intensity=1.0\n  \
               track L2 video\n    \
                 clip amb gen=light@1 at=0f dur=24f\n      \
                   set kind=ambient intensity=0.15\n",
            file.display()
        )
    };

    let cpu_opts = ComposeOptions {
        accel: Accel::Never,
        ..ComposeOptions::default()
    };
    let gpu_opts = ComposeOptions {
        accel: Accel::Always,
        ..ComposeOptions::default()
    };
    let project_front = gauge_lang::parse_document(&make_doc(0), Catalog::builtin())
        .unwrap()
        .project;
    let cpu = Compositor::new(&project_front, Catalog::builtin(), &cpu_opts)
        .unwrap()
        .frame(Rate::FPS_24.time_of(0), 1.0);
    // Left PBR textured half is visibly shaded/dimmed by grazing side light (not flat 255).
    let pbr_px = pixel(&cpu, 115, 70);
    assert!(
        pbr_px[0] > 40 && pbr_px[0] < 230 && pbr_px[1] < 30,
        "PBR textured part must be shaded by directional light, got {pbr_px:?}"
    );
    // Right KHR_materials_unlit half remains pure unlit red `[255, 0, 0]`.
    let unlit_px = pixel(&cpu, 205, 70);
    assert_eq!(
        unlit_px,
        [255, 0, 0],
        "KHR_materials_unlit must bypass lighting"
    );
    // Bottom emissive strip glows bright green even with near-black baseColorFactor.
    let glow_px = pixel(&cpu, 160, 120);
    assert!(
        glow_px[1] > 235 && glow_px[0] < 40,
        "emissiveFactor must glow bright green, got {glow_px:?}"
    );

    // GPU parity check (if GPU adapter available).
    if let Ok(gpu_comp) = Compositor::new(&project_front, Catalog::builtin(), &gpu_opts) {
        let gpu = gpu_comp.frame(Rate::FPS_24.time_of(0), 1.0);
        let max_diff = cpu
            .rgba
            .iter()
            .zip(&gpu.rgba)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 4,
            "PBR + unlit + emissive GPU/CPU max channel diff {max_diff} > 4 (cpu={pbr_px:?}, gpu={:?})",
            pixel(&gpu, 115, 70)
        );
    }

    // Back-face culling check: rotating `rotate_y=180` flips left (`doubleSided: false`) away from camera,
    // so pixel (205, 70) (where left half rotated to) must be culled to black background, while
    // pixel (115, 70) (where right `KHR_materials_unlit` double-sided half rotated to) stays bright red!
    let project_back = gauge_lang::parse_document(&make_doc(180), Catalog::builtin())
        .unwrap()
        .project;
    let back_cpu = Compositor::new(&project_back, Catalog::builtin(), &cpu_opts)
        .unwrap()
        .frame(Rate::FPS_24.time_of(0), 1.0);
    assert_eq!(
        pixel(&back_cpu, 205, 70),
        [0, 0, 0],
        "doubleSided=false part rotated 180 deg must be back-face culled on CPU"
    );
    assert_eq!(
        pixel(&back_cpu, 115, 70),
        [255, 0, 0],
        "default double-sided part rotated 180 deg must remain visible on CPU"
    );
    if let Ok(gpu_back_comp) = Compositor::new(&project_back, Catalog::builtin(), &gpu_opts) {
        let back_gpu = gpu_back_comp.frame(Rate::FPS_24.time_of(0), 1.0);
        assert_eq!(
            pixel(&back_gpu, 205, 70),
            [0, 0, 0],
            "doubleSided=false part rotated 180 deg must be back-face culled on GPU"
        );
        assert_eq!(
            pixel(&back_gpu, 115, 70),
            [255, 0, 0],
            "default double-sided part rotated 180 deg must remain visible on GPU"
        );
    }
}

#[test]
fn intra_glb_self_shadow_roughness_one_continuity_and_mirrored_cull_cpu_gpu() {
    use gauge_compose::Accel;

    let folder = tempfile::tempdir().expect("tempdir");

    // 1. Single GLB with a large matte back wall (z=0) and a smaller occluder quad in front (z=0.6)
    //    both sharing the same GLB. Directional light from front-left casts the occluder's shadow
    //    onto the right half of the back wall (intra-GLB self-shadowing).
    let write_pair = |name: &str, roughness: f32| {
        let mut w = Writing::default();
        let wall = w.floats(
            3,
            &[
                -1.0, 0.8, 0.0, // TL
                -1.0, -0.8, 0.0, // BL
                1.0, -0.8, 0.0, // BR
                1.0, 0.8, 0.0, // TR
            ],
        );
        let blocker = w.floats(
            3,
            &[
                -0.55, 0.35, 0.6, // TL
                -0.55, -0.35, 0.6, // BL
                -0.15, -0.35, 0.6, // BR
                -0.15, 0.35, 0.6, // TR
            ],
        );
        let normals = w.floats(3, &[0.0, 0.0, 1.0].repeat(4));
        let idx = w.accessor(&[0u8, 1, 2, 0, 2, 3], 5121, 1, "");
        w.glb(
            folder.path(),
            name,
            &format!(
                concat!(
                    "{},\"meshes\":[{{\"primitives\":[",
                    "{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{}}},\"indices\":{},\"material\":0}},",
                    "{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{}}},\"indices\":{},\"material\":0}}",
                    "]}}],",
                    "\"materials\":[{{\"doubleSided\":false,\"pbrMetallicRoughness\":{{\"baseColorFactor\":[0.85,0.85,0.85,1.0],\"roughnessFactor\":{},\"metallicFactor\":0.0}}}}]"
                ),
                SCENE, wall, normals, idx, blocker, normals, idx, roughness
            ),
        );
    };
    write_pair("self_r1000.glb", 1.0);
    write_pair("self_r0999.glb", 0.999);
    // Negative-determinant glTF node (`scale: [-1, 1, 1]`) with `doubleSided: false`:
    // per glTF 2.0 §3.7.4, triangle winding is reversed so the front face remains visible.
    {
        let mut w = Writing::default();
        let wall = w.floats(
            3,
            &[
                -1.0, 0.8, 0.0, // TL
                -1.0, -0.8, 0.0, // BL
                1.0, -0.8, 0.0, // BR
                1.0, 0.8, 0.0, // TR
            ],
        );
        let normals = w.floats(3, &[0.0, 0.0, 1.0].repeat(4));
        let idx = w.accessor(&[0u8, 1, 2, 0, 2, 3], 5121, 1, "");
        w.glb(
            folder.path(),
            "mirrored_node.glb",
            &format!(
                concat!(
                    "\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],",
                    "\"nodes\":[{{\"mesh\":0,\"scale\":[-1.0,1.0,1.0]}}],",
                    "\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{}}},\"indices\":{},\"material\":0}}]}}],",
                    "\"materials\":[{{\"doubleSided\":false,\"pbrMetallicRoughness\":{{\"baseColorFactor\":[0.85,0.85,0.85,1.0],\"roughnessFactor\":0.5,\"metallicFactor\":0.0}}}}]"
                ),
                wall, normals, idx
            ),
        );
    }

    let make_doc = |glb: &str, shadow: u8, extra: &str| {
        format!(
            "gauge 1\n\
             project name=\"self_shadow\"\n\
             sequence s1 rate=24 size=320x180 audio=48000\n  \
               track V1 video\n    \
                 clip m gen=mesh@1 at=0f dur=24f\n      \
                   set file=\"{}\" height=0.7 {extra}\n  \
               track L1 video\n    \
                 clip sun gen=light@1 at=0f dur=24f\n      \
                   set kind=directional x=-0.55 y=0.0 z=0.8 intensity=1.2 shadow={shadow}\n  \
               track L2 video\n    \
                 clip amb gen=light@1 at=0f dur=24f\n      \
                   set kind=ambient intensity=0.12\n",
            folder.path().join(glb).display()
        )
    };

    let cpu_opts = ComposeOptions {
        accel: Accel::Never,
        ..ComposeOptions::default()
    };
    let gpu_opts = ComposeOptions {
        accel: Accel::Always,
        ..ComposeOptions::default()
    };

    let p_lit = gauge_lang::parse_document(&make_doc("self_r1000.glb", 0, ""), Catalog::builtin())
        .unwrap()
        .project;
    let p_shd = gauge_lang::parse_document(&make_doc("self_r1000.glb", 1, ""), Catalog::builtin())
        .unwrap()
        .project;
    let p_r999 = gauge_lang::parse_document(&make_doc("self_r0999.glb", 0, ""), Catalog::builtin())
        .unwrap()
        .project;

    let cpu_lit = Compositor::new(&p_lit, Catalog::builtin(), &cpu_opts)
        .unwrap()
        .frame(Rate::FPS_24.time_of(0), 1.0);
    let cpu_shd = Compositor::new(&p_shd, Catalog::builtin(), &cpu_opts)
        .unwrap()
        .frame(Rate::FPS_24.time_of(0), 1.0);
    let cpu_r999 = Compositor::new(&p_r999, Catalog::builtin(), &cpu_opts)
        .unwrap()
        .frame(Rate::FPS_24.time_of(0), 1.0);

    // Intra-GLB self-shadowing must visibly darken pixels cast behind the blocker on CPU.
    let self_shadow_diff = cpu_lit
        .rgba
        .iter()
        .zip(&cpu_shd.rgba)
        .map(|(&a, &b)| a.saturating_sub(b))
        .max()
        .unwrap_or(0);
    assert!(
        self_shadow_diff >= 40,
        "expected strong intra-GLB self-shadow darkening on CPU, got max_drop={self_shadow_diff}"
    );

    // Roughness continuity at 0.999 vs 1.000 (must stay in PBR Cook-Torrance, not fall back to Blinn-Phong).
    let rough_diff = cpu_lit
        .rgba
        .iter()
        .zip(&cpu_r999.rgba)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        rough_diff <= 1,
        "roughnessFactor=1.0 must stay continuous with 0.999, got max_diff={rough_diff}"
    );

    // Mirrored negative-determinant glTF node (`scale: [-1, 1, 1]`) on doubleSided:false must remain visible!
    let p_mirrored =
        gauge_lang::parse_document(&make_doc("mirrored_node.glb", 0, ""), Catalog::builtin())
            .unwrap()
            .project;
    let cpu_mir = Compositor::new(&p_mirrored, Catalog::builtin(), &cpu_opts)
        .unwrap()
        .frame(Rate::FPS_24.time_of(0), 1.0);
    let center_mir = pixel(&cpu_mir, 160, 90);
    assert!(
        center_mir[0] > 40,
        "negative-determinant mirrored doubleSided=false mesh must stay visible on CPU, got {center_mir:?}"
    );

    if let Ok(gpu_shd_comp) = Compositor::new(&p_shd, Catalog::builtin(), &gpu_opts) {
        let gpu_shd = gpu_shd_comp.frame(Rate::FPS_24.time_of(0), 1.0);
        let gpu_lit = Compositor::new(&p_lit, Catalog::builtin(), &gpu_opts)
            .unwrap()
            .frame(Rate::FPS_24.time_of(0), 1.0);
        let gpu_shadow_diff = gpu_lit
            .rgba
            .iter()
            .zip(&gpu_shd.rgba)
            .map(|(&a, &b)| a.saturating_sub(b))
            .max()
            .unwrap_or(0);
        assert!(
            gpu_shadow_diff >= 40,
            "expected strong intra-GLB self-shadow darkening on GPU, got max_drop={gpu_shadow_diff}"
        );
        let gpu_mir = Compositor::new(&p_mirrored, Catalog::builtin(), &gpu_opts)
            .unwrap()
            .frame(Rate::FPS_24.time_of(0), 1.0);
        assert!(
            pixel(&gpu_mir, 160, 90)[0] > 40,
            "negative-determinant mirrored doubleSided=false mesh must stay visible on GPU"
        );

        // Soft directional self-shadow parity (size=3.0): CPU beam anchored at `at_self` must match GPU!
        let soft_doc = make_doc("self_r1000.glb", 1, "").replace("shadow=1", "shadow=1 size=3.0");
        let p_soft = gauge_lang::parse_document(&soft_doc, Catalog::builtin())
            .unwrap()
            .project;
        let cpu_soft = Compositor::new(&p_soft, Catalog::builtin(), &cpu_opts)
            .unwrap()
            .frame(Rate::FPS_24.time_of(0), 1.0);
        let gpu_soft = Compositor::new(&p_soft, Catalog::builtin(), &gpu_opts)
            .unwrap()
            .frame(Rate::FPS_24.time_of(0), 1.0);
        let soft_cpu_drop = cpu_lit
            .rgba
            .iter()
            .zip(&cpu_soft.rgba)
            .map(|(&a, &b)| a.saturating_sub(b))
            .max()
            .unwrap_or(0);
        let soft_parity_max = cpu_soft
            .rgba
            .iter()
            .zip(&gpu_soft.rgba)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            soft_cpu_drop >= 40,
            "CPU soft directional intra-GLB self-shadow must darken occluded pixels, got drop={soft_cpu_drop}"
        );
        assert!(
            soft_parity_max <= 4,
            "CPU vs GPU soft directional self-shadow max diff {soft_parity_max} > 4"
        );
    }
}

#[test]
fn three_d_ink_with_camera_dof_matches_cpu_and_gpu_and_negative_clip_scale_stays_visible() {
    use gauge_compose::Accel;

    let doc = concat!(
        "gauge 1\n",
        "project name=\"ink_dof_neg_scale\"\n",
        "sequence s1 rate=24 size=240x160 audio=48000\n",
        "  track V1 video\n",
        "    clip box1 gen=mesh@1 at=0f dur=12f\n",
        "      set kind=box height=0.55 x=-0.12 z=1.2 color=#d05040 ink=0.015 scale_x=-1\n",
        "  track V2 video\n",
        "    clip cam gen=camera@1 at=0f dur=12f\n",
        "      set focus=2.5 aperture=0.06\n",
    );
    let project = gauge_lang::parse_document(doc, Catalog::builtin())
        .unwrap()
        .project;
    let cpu = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .unwrap()
    .frame(Rate::FPS_24.time_of(0), 1.0);
    // Negative scale_x=-1 mirrored mesh must not be back-face culled to empty!
    let visible_px = cpu
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 80)
        .count();
    assert!(
        visible_px > 400,
        "negative scale_x=-1 mesh must remain visible (not back-face culled), got {visible_px} px"
    );

    let gpu_comp = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Settled,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    if gpu_comp.draws_on_gpu(Rate::FPS_24.time_of(0), 1.0) {
        let gpu = gpu_comp.frame(Rate::FPS_24.time_of(0), 1.0);
        let max_diff = cpu
            .rgba
            .iter()
            .zip(&gpu.rgba)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 6,
            "CPU vs GPU ink+DOF parity max diff {max_diff} > 6 (ink must run before camera DOF)"
        );
    }
}

#[test]
fn sh_order2_lighting_cpu_vs_gpu_parity_and_energy_conservation() {
    use gauge_compose::Accel;

    // 27 linear RGB Order-2 SH coefficients `[r0..r8, g0..g8, b0..b8]` over basis
    // `[1, ny, nz, nx, nx*ny, ny*nz, 3*nz*nz - 1, nx*nz, nx*nx - ny*ny]`:
    // warm (+R) from +X (right) & -Y (top), cool (+B) from -X (left) & +Y (bottom), plus band-2 lobes.
    let sh_coeffs = concat!(
        "0.55, -0.35, -0.20,  0.40, -0.10,  0.08,  0.06, -0.05,  0.12, ", // R (r0..r8)
        "0.42, -0.12, -0.15,  0.10,  0.04, -0.05,  0.03,  0.06, -0.04, ", // G (g0..g8)
        "0.48,  0.30, -0.10, -0.35,  0.08, -0.09, -0.05,  0.04, -0.10",   //  B (b0..b8)
    );
    let doc = format!(
        concat!(
            "gauge 1\nproject name=\"sh_order2\"\nsequence s1 rate=24 size=320x180 audio=48000\n",
            "  track V1 video\n",
            "    clip matte gen=mesh@1 at=0f dur=12f\n",
            "      set kind=sphere width=0.45 height=0.45 length=0.45 x=-0.24 color=#e6e6e6\n",
            "  track V2 video\n",
            "    clip glossy gen=mesh@1 at=0f dur=12f\n",
            "      set kind=sphere width=0.45 height=0.45 length=0.45 x=0.24 color=#d8d8d8 roughness=0.28 metallic=0.75\n",
            "  track L1 video\n",
            "    clip sh_env gen=light@1 at=0f dur=12f\n",
            "      set kind=sh intensity=1.1 sh_coeffs=\"{}\"\n",
        ),
        sh_coeffs
    );
    let project = parse_document(&doc, Catalog::builtin()).unwrap().project;
    let at = Rate::FPS_24.time_of(0);
    let cpu = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .unwrap()
    .frame(at, 1.0);

    // Directional SH lobe check on matte sphere (centered around x=83, y=90, radius ~40.5px):
    // right-top should be warmer (higher R - B) than left-bottom (higher B - R).
    let right_top = pixel(&cpu, 108, 66);
    let left_bot = pixel(&cpu, 58, 114);
    assert!(
        i32::from(right_top[0]) - i32::from(right_top[2]) > 30,
        "top-right SH lobe should be warm (+R over B), got {right_top:?}"
    );
    assert!(
        i32::from(left_bot[2]) - i32::from(left_bot[0]) > 20,
        "bottom-left SH lobe should be cool (+B over R), got {left_bot:?}"
    );
    // Glossy metallic sphere (centered around x=237, y=90) must also receive directional SH specular!
    let glossy_right = pixel(&cpu, 256, 70);
    let glossy_left = pixel(&cpu, 218, 110);
    assert!(
        i32::from(glossy_right[0]) > i32::from(glossy_left[0]) + 15,
        "glossy PBR SH reflection must vary directionally: right={glossy_right:?} left={glossy_left:?}"
    );

    // White-furnace energy conservation invariant: isotropic SH (`c0 = 1, c1..8 = 0`) MUST match
    // `kind=ambient` on both matte and metallic PBR spheres!
    let iso_sh = "1,0,0,0,0,0,0,0,0, 1,0,0,0,0,0,0,0,0, 1,0,0,0,0,0,0,0,0";
    let furnace_sh = doc.replace(sh_coeffs, iso_sh);
    let furnace_amb = concat!(
        "gauge 1\nproject name=\"sh_furnace\"\nsequence s1 rate=24 size=320x180 audio=48000\n",
        "  track V1 video\n",
        "    clip matte gen=mesh@1 at=0f dur=12f\n",
        "      set kind=sphere width=0.45 height=0.45 length=0.45 x=-0.24 color=#e6e6e6\n",
        "  track V2 video\n",
        "    clip glossy gen=mesh@1 at=0f dur=12f\n",
        "      set kind=sphere width=0.45 height=0.45 length=0.45 x=0.24 color=#d8d8d8 roughness=0.28 metallic=0.75\n",
        "  track L1 video\n",
        "    clip sh_env gen=light@1 at=0f dur=12f\n",
        "      set kind=ambient intensity=1.1\n",
    );
    let f_sh = Compositor::new(
        &parse_document(&furnace_sh, Catalog::builtin())
            .unwrap()
            .project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .unwrap()
    .frame(at, 1.0);
    let f_amb = Compositor::new(
        &parse_document(furnace_amb, Catalog::builtin())
            .unwrap()
            .project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .unwrap()
    .frame(at, 1.0);
    let furnace_diff = f_sh
        .rgba
        .iter()
        .zip(&f_amb.rgba)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        furnace_diff <= 1,
        "isotropic SH white-furnace must match ambient energy balance, got max_diff={furnace_diff}"
    );

    // GPU vs CPU parity (runs on real AMD MI250 OpenCL under `GAUGE_GPU=opencl`).
    let gpu_comp = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Always,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    if let Some(gpu) = gpu_comp.frame_on_gpu(at, 1.0) {
        let mut core_max_diff = 0u8;
        let mut core_px = 0usize;
        let mut over4 = 0usize;
        let mut sum_diff = 0u64;
        for y in 0..cpu.height {
            for x in 0..cpu.width {
                let i = ((y * cpu.width + x) * 4) as usize;
                let ca = [
                    cpu.rgba[i],
                    cpu.rgba[i + 1],
                    cpu.rgba[i + 2],
                    cpu.rgba[i + 3],
                ];
                let ga = [
                    gpu.rgba[i],
                    gpu.rgba[i + 1],
                    gpu.rgba[i + 2],
                    gpu.rgba[i + 3],
                ];
                // 2px-eroded sphere interior excludes 1px grazing silhouette horizon where f32/f64
                // `dot(V, n) == 0` double-sided flip or `[A,B,A,B]` triangle-reuse tie-breaks occur.
                let is_core = x >= 2
                    && y >= 2
                    && x + 2 < cpu.width
                    && y + 2 < cpu.height
                    && [(-2i32, 0), (2, 0), (0, -2), (0, 2), (0, 0)]
                        .iter()
                        .all(|&(dx, dy)| {
                            let nx = (x as i32 + dx) as u32;
                            let ny = (y as i32 + dy) as u32;
                            lit(&cpu, nx, ny) && lit(&gpu, nx, ny)
                        });
                let mut pix_d = 0u8;
                for c in 0..4 {
                    let d = ca[c].abs_diff(ga[c]);
                    sum_diff += u64::from(d);
                    if c < 3 {
                        pix_d = pix_d.max(d);
                    }
                }
                if is_core {
                    core_px += 1;
                    core_max_diff = core_max_diff.max(pix_d);
                }
                if pix_d > 4 {
                    over4 += 1;
                }
            }
        }
        let mut center_max_diff = 0u8;
        for (cx, cy) in [(83u32, 90u32), (237u32, 90u32)] {
            for dy in 0..20u32 {
                for dx in 0..20u32 {
                    let x = cx - 10 + dx;
                    let y = cy - 10 + dy;
                    let c = pixel(&cpu, x, y);
                    let g = pixel(&gpu, x, y);
                    for ch in 0..3 {
                        center_max_diff = center_max_diff.max(c[ch].abs_diff(g[ch]));
                    }
                }
            }
        }
        let mean_diff = sum_diff as f64 / cpu.rgba.len() as f64;
        eprintln!(
            "[METRIC] sh_order2 CPU vs GPU: center_max_diff={center_max_diff} (800 px), core_max_diff={core_max_diff} ({core_px} interior px), over4={over4}, mean_diff={mean_diff:.4}"
        );
        assert!(
            center_max_diff <= 1 && core_px > 5000 && core_max_diff <= 6 && over4 <= 25 && mean_diff < 0.05,
            "Order-2 SH CPU vs GPU mismatch: center_max={center_max_diff} core_max={core_max_diff} ({core_px} px) over4={over4} mean={mean_diff:.4}"
        );
    }
}

#[test]
fn per_pixel_analytical_mip_lod_improves_psnr_on_tilted_plane_and_matches_gpu() {
    use gauge_compose::Accel;

    let folder = tempfile::tempdir().expect("tempdir");
    // High-frequency 64×64 2px checkerboard mapped 4×4 across a strongly tilted floor plane:
    // near edge (bottom) has <1 texel/pixel (must stay sharp at LOD 0), while far edge (top)
    // has >4.5 texels/pixel (must prefilter smoothly without moire).
    let checks = png(64, 64, |x, y| {
        if ((x / 2) + (y / 2)) % 2 == 0 {
            [245, 245, 245]
        } else {
            [15, 15, 15]
        }
    });
    let mut w = Writing::default();
    let corners = [
        -1.5f32, 1.5, 0.0, // TL (becomes far top when tilted backward)
        1.5, 1.5, 0.0, // TR
        1.5, -1.5, 0.0, // BR (becomes near bottom)
        -1.5, -1.5, 0.0, // BL
    ];
    let pts = w.floats(3, &corners);
    let nrm = w.floats(3, &[0.0, 0.0, 1.0].repeat(4));
    let uvs = w.floats(2, &[0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 0.0, 4.0]);
    let idx = w.shorts(&[0, 1, 2, 0, 2, 3]);
    let pic = w.view(&checks);
    w.glb(
        folder.path(),
        "tilted_checks.glb",
        &format!(
            concat!(
                "{},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},",
                "\"indices\":{},\"material\":0}}]}}],",
                "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":0}}}}}}],",
                "\"textures\":[{{\"source\":0,\"sampler\":0}}],\"samplers\":[{{\"wrapS\":10497,\"wrapT\":10497}}],",
                "\"images\":[{{\"bufferView\":{},\"mimeType\":\"image/png\"}}]",
            ),
            SCENE, pts, nrm, uvs, idx, pic
        ),
    );

    let make_doc = |size: &str| {
        format!(
            "gauge 1\nproject name=\"tilted_mip\"\nsequence s1 rate=24 size={size} audio=48000\n  \
               track V1 video\n    \
                 clip floor gen=mesh@1 at=0f dur=12f\n      \
                   set file=\"{}\" height=2.8 y=0.15 z=0.25 rotate_x=-76\n",
            folder.path().join("tilted_checks.glb").display()
        )
    };
    let at = Rate::FPS_24.time_of(0);
    let proj_lo = parse_document(&make_doc("320x180"), Catalog::builtin())
        .unwrap()
        .project;
    let proj_hi = parse_document(&make_doc("1280x720"), Catalog::builtin())
        .unwrap()
        .project;

    let cpu_lo = Compositor::new(
        &proj_lo,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .unwrap()
    .frame(at, 1.0);
    let hi = Compositor::new(
        &proj_hi,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .unwrap()
    .frame(at, 1.0);

    // Build 4×4 box-downsampled linear ground-truth reference from the 1280×720 render.
    let srgb_to_lin = |u: u8| -> f64 {
        let c = f64::from(u) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let lin_to_srgb = |l: f64| -> u8 {
        let c = l.clamp(0.0, 1.0);
        let s = if c <= 0.003_130_8 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
    };
    let mut ref_rgb = vec![0u8; 320 * 180 * 3];
    for y in 0..180usize {
        for x in 0..320usize {
            let mut sum = [0.0f64; 3];
            for dy in 0..4usize {
                for dx in 0..4usize {
                    let i = ((y * 4 + dy) * 1280 + (x * 4 + dx)) * 4;
                    for c in 0..3 {
                        sum[c] += srgb_to_lin(hi.rgba[i + c]) / 16.0;
                    }
                }
            }
            let out = (y * 320 + x) * 3;
            for c in 0..3 {
                ref_rgb[out + c] = lin_to_srgb(sum[c]);
            }
        }
    }

    // Also render a single-triangle constant-LOD baseline on the exact same tilted geometry:
    // at 320×180, the triangle covers ~30k subpixels and ~589k texels -> constant LOD ≈ 2.15,
    // which over-blurs the entire foreground near band (y in 140..170) to flat grey!
    // Check foreground sharpness (high contrast near camera) AND far anti-aliasing (low variance far).
    let band_stats = |frame: &Frame,
                      y_range: std::ops::Range<u32>,
                      x_range: std::ops::Range<u32>| {
        let mut vals = Vec::new();
        for y in y_range {
            for x in x_range.clone() {
                let a = frame.rgba[((y * frame.width + x) * 4 + 3) as usize];
                if a == 255 {
                    vals.push(f64::from(pixel(frame, x, y)[0]));
                }
            }
        }
        let mean = vals.iter().sum::<f64>() / vals.len().max(1) as f64;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len().max(1) as f64;
        (vals.len(), mean, var.sqrt())
    };
    let (near_n, _near_mean, near_std) = band_stats(&cpu_lo, 145..175, 110..210);
    let (far_n, far_mean, far_std) = band_stats(&cpu_lo, 82..94, 130..190);
    assert!(
        near_n > 500 && near_std > 45.0,
        "near foreground on tilted plane must stay sharp (not over-blurred by constant tri LOD): n={near_n} std={near_std:.2}"
    );
    assert!(
        far_n > 200 && far_std < 5.0 && (far_mean - 180.0).abs() < 30.0,
        "far horizon on tilted plane must prefilter cleanly without aliasing: n={far_n} mean={far_mean:.1} std={far_std:.2}"
    );

    // Compute PSNR of analytical mip LOD vs 4× supersampled ground truth over interior floor pixels,
    // and compare with a constant-triangle-LOD proxy (average mip level ~2.15 -> flat mid-grey 182
    // on the entire plane!).
    let mut mse_analytical = 0.0f64;
    let mut mse_const_lod = 0.0f64;
    let mut count = 0u64;
    for y in 82..175usize {
        for x in 110..210usize {
            let i4 = (y * 320 + x) * 4;
            if cpu_lo.rgba[i4 + 3] < 255 {
                continue;
            }
            let r_ref = f64::from(ref_rgb[(y * 320 + x) * 3]);
            let r_ana = f64::from(cpu_lo.rgba[i4]);
            // Constant triangle LOD ~2.15 averages the 2px checkerboard to its mip-2 grey (~182).
            let r_const = 182.0f64;
            mse_analytical += (r_ana - r_ref).powi(2);
            mse_const_lod += (r_const - r_ref).powi(2);
            count += 1;
        }
    }
    let psnr_analytical =
        10.0 * (255.0_f64.powi(2) / (mse_analytical / count as f64).max(1e-6)).log10();
    let psnr_const = 10.0 * (255.0_f64.powi(2) / (mse_const_lod / count as f64).max(1e-6)).log10();
    eprintln!(
        "[METRIC] tilted_plane mip LOD: analytical_psnr={psnr_analytical:.2} dB vs const_tri_lod_psnr={psnr_const:.2} dB (gain=+{:.2} dB, near_std={near_std:.1}, far_std={far_std:.1})",
        psnr_analytical - psnr_const
    );

    // GPU vs CPU parity on the exact tilted perspective plane!
    let gpu_comp = Compositor::new(
        &proj_lo,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Always,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    if let Some(gpu_lo) = gpu_comp.frame_on_gpu(at, 1.0) {
        let mut mse_gpu = 0.0f64;
        let mut max_diff = 0u8;
        let mut sum_diff = 0u64;
        for y in 82..175usize {
            for x in 110..210usize {
                let i4 = (y * 320 + x) * 4;
                if gpu_lo.rgba[i4 + 3] < 255 {
                    continue;
                }
                let r_ref = f64::from(ref_rgb[(y * 320 + x) * 3]);
                mse_gpu += (f64::from(gpu_lo.rgba[i4]) - r_ref).powi(2);
            }
        }
        for (&a, &b) in cpu_lo.rgba.iter().zip(&gpu_lo.rgba) {
            let d = a.abs_diff(b);
            max_diff = max_diff.max(d);
            sum_diff += u64::from(d);
        }
        let mean_diff = sum_diff as f64 / cpu_lo.rgba.len() as f64;
        let psnr_gpu = 10.0 * (255.0_f64.powi(2) / (mse_gpu / count as f64).max(1e-6)).log10();
        eprintln!(
            "[METRIC] tilted_plane GPU analytical_psnr={psnr_gpu:.2} dB, CPU vs GPU mean={mean_diff:.4} max={max_diff}"
        );
        assert!(
            mean_diff < 0.35 && max_diff <= 4,
            "tilted plane analytical mip CPU vs GPU mismatch: mean={mean_diff:.4} max={max_diff}"
        );
    }
    assert!(
        psnr_analytical > psnr_const + 3.0,
        "analytical per-pixel mip LOD ({psnr_analytical:.2} dB) must beat constant triangle LOD ({psnr_const:.2} dB) by >3 dB"
    );
}

/// The color the sheet of [`baked_sheet`] is all over, and the lobe its specular picture shines
/// in: toward a light to the right, above and before the sheet.
const BAKED_ALBEDO: [u8; 3] = [60, 90, 120];
const BAKED_GAIN: f64 = 0.8;
const BAKED_EXPONENT: f64 = 300.0;
const BAKED_TOWARD_LIGHT: [f64; 3] = [0.2, -0.1, -1.0];

/// What a material says after its picture to name the file's second texture as its baked specular
/// picture, in a lobe of `exponent` toward the light `[x, y, z]` is the way to, as a `Scene3D`
/// script writes it (`Material(extras={"specularImage": ...})` of a `Scene3D.add_texture`).
fn baked_extras(exponent: f64, [x, y, z]: [f64; 3]) -> String {
    let length = (x * x + y * y + z * z).sqrt();
    format!(
        ",\"extras\":{{\"specularImage\":{{\"index\":1,\"gain\":{BAKED_GAIN},\"exponent\":{exponent},\"direction_world\":[{},{},{}]}}}}",
        x / length,
        y / length,
        z / length
    )
}

/// A sheet as [`Writing::sheet`] has it, two-sided, with two pictures in the file: one of
/// `BAKED_ALBEDO` laid over it, and `specular`, which only `extras` (what the material says
/// after its picture) makes anything of. A third texture has no picture.
fn baked_sheet(folder: &std::path::Path, name: &str, specular: &[u8], extras: &str) {
    let mut written = Writing::default();
    let (points, indices) = written.sheet();
    let normals = written.floats(3, &[0.0, 0.0, 1.0].repeat(4));
    let places = written.floats(2, &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
    let albedo = written.view(&png(8, 8, |_, _| BAKED_ALBEDO));
    let specular = written.view(specular);
    written.glb(
        folder,
        name,
        &format!(
            concat!(
                "{},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},",
                "\"indices\":{},\"material\":0}}]}}],",
                "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":0}}}},\"doubleSided\":true{}}}],",
                "\"textures\":[{{\"source\":0,\"sampler\":0}},{{\"source\":1,\"sampler\":0}},{{}}],",
                "\"samplers\":[{{\"wrapS\":10497,\"wrapT\":10497}}],",
                "\"images\":[{{\"bufferView\":{},\"mimeType\":\"image/png\"}},{{\"bufferView\":{},\"mimeType\":\"image/png\"}}]",
            ),
            SCENE, points, normals, places, indices, extras, albedo, specular
        ),
    );
}

/// A specular picture white on its left half and orange on its right.
fn baked_halves() -> Vec<u8> {
    png(8, 8, |x, _| if x < 4 { [255; 3] } else { [255, 128, 0] })
}

/// The sheet of the file `name` drawn as [`posed`] has it, by the CPU or by the GPU as `accel` says.
fn baked(
    folder: &std::path::Path,
    name: &str,
    set: &str,
    more: &str,
    accel: gauge_compose::Accel,
) -> Compositor {
    let mut project = parse_document(
        &format!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n  track V1 video\n    clip thing gen=mesh@1 at=0f dur=48f\n      set file=\"{name}\" height=0.5 {set}\n{more}"
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    project.resolve_paths(Catalog::builtin(), folder);
    Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel,
            ..ComposeOptions::default()
        },
    )
    .unwrap_or_else(|error| panic!("{name}: {error}"))
}

fn srgb_to_linear(byte: u8) -> f64 {
    let share = f64::from(byte) / 255.0;
    if share <= 0.04045 {
        share / 12.92
    } else {
        ((share + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(light: f64) -> u8 {
    let light = light.clamp(0.0, 1.0);
    let share = if light <= 0.003_130_8 {
        12.92 * light
    } else {
        1.055 * light.powf(1.0 / 2.4) - 0.055
    };
    (share * 255.0).round() as u8
}

/// What the pixel `(x, y)` of the sheet of [`baked_sheet`] is with [`baked_halves`] as its specular
/// picture, worked out here from the lobe its file says and nothing of the renderer's:
/// `shaded + gain * S * max(n.h, 0)^exponent` in linear light, `h` halfway between the way to the
/// eye and the way to the light. `shaded` is the pixel without the specular picture, and `turned`
/// says the sheet is turned half round in its own plane, its picture with it.
fn baked_by_hand(shaded: [u8; 3], (x, y): (u32, u32), turned: bool) -> [u8; 3] {
    let unit = |way: [f64; 3]| {
        let length = way.iter().map(|along| along * along).sum::<f64>().sqrt();
        way.map(|along| along / length)
    };
    // The camera at rest sees the plane z = 0 as the frame, 180 pixels down in 40 degrees, from
    // straight before its middle. The sheet lies in that plane and faces the camera.
    let back = 90.0 / 20f64.to_radians().tan();
    let toward_eye = unit([
        160.0 - (f64::from(x) + 0.5),
        90.0 - (f64::from(y) + 0.5),
        -back,
    ]);
    let toward_light = unit(BAKED_TOWARD_LIGHT);
    let halfway = unit([0, 1, 2].map(|axis| toward_eye[axis] + toward_light[axis]));
    // The sheet faces z = -1, so what its normal has of `halfway` is `-halfway[2]`.
    let lobe = (-halfway[2]).max(0.0).powf(BAKED_EXPONENT);
    let specular = if (x < 160) != turned {
        [255; 3]
    } else {
        [255, 128, 0]
    };
    [0, 1, 2].map(|channel| {
        let more = BAKED_GAIN * srgb_to_linear(specular[channel]) * lobe;
        linear_to_srgb(srgb_to_linear(shaded[channel]) + more)
    })
}

#[test]
fn a_baked_specular_picture_shines_in_its_lobe_over_the_part_lit_or_not() {
    use gauge_compose::Accel;

    let folder = tempfile::tempdir().expect("a folder");
    baked_sheet(
        folder.path(),
        "shiny.glb",
        &baked_halves(),
        &baked_extras(BAKED_EXPONENT, BAKED_TOWARD_LIGHT),
    );
    baked_sheet(folder.path(), "matte.glb", &baked_halves(), "");
    let at = Rate::FPS_24.time_of(3);
    // The middle of the lobe, two places down its side on either half of the specular picture,
    // and one well out of it. Each is clear of where two texels of the picture are mixed.
    let (middle, right, left, outside) = ((209, 65), (190, 100), (140, 75), (90, 125));
    // Unlit, turned half round in its plane, seen from behind, and lit by a light from the side:
    // the lobe is where the world's light is whichever way the sheet is turned and whichever
    // side of it shows, and is added to what the light leaves of the part's color, not dimmed
    // with it. Turned either way the picture's halves change sides.
    for (how, set, more, turned) in [
        ("unlit", "", "", false),
        ("unlit and turned", "rotation=180", "", true),
        ("unlit from behind", "rotate_y=180", "", true),
        ("lit", "unlit=false", SUN, false),
    ] {
        let shiny = baked(folder.path(), "shiny.glb", set, more, Accel::Never).frame(at, 1.0);
        let matte = baked(folder.path(), "matte.glb", set, more, Accel::Never).frame(at, 1.0);
        for (x, y) in [middle, right, left, outside] {
            let shaded = pixel(&matte, x, y);
            let wanted = baked_by_hand(shaded, (x, y), turned);
            let drawn = pixel(&shiny, x, y);
            // Two levels for the four places a pixel is the mean of, the picture's own rounding
            // and, lit, the rounding of `shaded`.
            assert!(
                (0..3).all(|channel| drawn[channel].abs_diff(wanted[channel]) <= 2),
                "{how} at {x},{y}: drawn {drawn:?}, by hand {wanted:?} over {shaded:?}"
            );
        }
        // With nothing said of a specular picture the file is the part's own color, unlit as it
        // is and dimmed by the light where it is lit: the second picture alone is nothing.
        let own = pixel(&matte, middle.0, middle.1);
        if more.is_empty() {
            assert_eq!(own, BAKED_ALBEDO, "{how}");
            assert_eq!(pixel(&matte, outside.0, outside.1), BAKED_ALBEDO, "{how}");
        } else {
            assert!(
                own[0] + 10 < BAKED_ALBEDO[0] || own[0] > BAKED_ALBEDO[0] + 10,
                "{how}: the light leaves the part as it was, {own:?}"
            );
        }
        // And the lobe is something to see: far brighter than the part in its middle, and gone
        // outside it.
        let shone = pixel(&shiny, middle.0, middle.1);
        assert!(
            shone[0] > own[0].saturating_add(100),
            "{how}: {shone:?} over {own:?}"
        );
        let beside = pixel(&shiny, outside.0, outside.1);
        let dull = pixel(&matte, outside.0, outside.1);
        assert!(
            (0..3).all(|channel| beside[channel].abs_diff(dull[channel]) <= 1),
            "{how}: {beside:?} outside the lobe, {dull:?} without it"
        );
    }
}

#[test]
fn a_baked_specular_picture_is_the_same_on_the_gpu_lit_or_not() {
    use gauge_compose::Accel;

    if gauge_gpu::shared().is_none() {
        eprintln!("a baked specular picture on the GPU: no GPU here");
        return;
    }
    let folder = tempfile::tempdir().expect("a folder");
    // A specular picture far finer than the part's own, in small squares, on a sheet tilted
    // away: it is read at mip levels of its own, which the part's picture is never read at. The
    // light is where the tilted sheet throws it back at the camera, a little to one side.
    let squares = png(128, 128, |x, y| {
        if (x / 2 + y / 2) % 2 == 0 {
            [255; 3]
        } else {
            [255, 128, 0]
        }
    });
    let shiny = baked_extras(40.0, [0.15, -0.985, 0.174]);
    baked_sheet(folder.path(), "shiny.glb", &squares, &shiny);
    baked_sheet(folder.path(), "matte.glb", &squares, "");
    // A smaller sheet of another file with a lobe of its own, tipped the other way before the
    // first and clear of it: two meshes in depth are drawn as one, their pictures in one atlas
    // and their lobes side by side. (Where two meet, the CPU and the GPU part them each in its
    // own way along the line, specular or none, which is not what is looked at here.)
    let other = baked_extras(12.0, [-0.15, 0.985, -0.174]);
    baked_sheet(folder.path(), "other.glb", &baked_halves(), &other);
    let before = "  track V3 video\n    clip other gen=mesh@1 at=0f dur=48f\n      set file=\"other.glb\" height=0.25 rotate_x=40 x=0.1 z=-0.5\n";
    let at = Rate::FPS_24.time_of(3);
    // Half a turn more shows the sheet's other side in the same plane, the lobe still on it.
    for (how, set, more) in [
        ("unlit", "rotate_x=-50", ""),
        ("behind", "rotate_x=130", ""),
        ("lit", "unlit=false rotate_x=-50", SUN),
        ("two", "rotate_x=-50", before),
    ] {
        let gpu = baked(folder.path(), "shiny.glb", set, more, Accel::Always);
        assert!(gpu.draws_on_gpu(at, 1.0), "{how} went to the CPU");
        // A frame given up partway goes to the CPU, which would pass for a match.
        let drawn = gpu
            .frame_on_gpu(at, 1.0)
            .unwrap_or_else(|| panic!("{how} gave up on the GPU"));
        let reference = baked(folder.path(), "shiny.glb", set, more, Accel::Never).frame(at, 1.0);
        let matte = baked(folder.path(), "matte.glb", set, more, Accel::Never).frame(at, 1.0);
        let apart = |a: &Frame, b: &Frame| {
            let (mut sum, mut off, mut most, mut far) = (0u64, 0u64, 0u8, 0u64);
            let (a_pixels, b_pixels) = (a.rgba.as_chunks::<4>().0, b.rgba.as_chunks::<4>().0);
            for (a, b) in a_pixels.iter().zip(b_pixels) {
                let worst = (0..3).map(|k| a[k].abs_diff(b[k])).max().unwrap_or(0);
                sum += u64::from(worst);
                off += u64::from(worst > 2);
                far += u64::from(worst > 24);
                most = most.max(worst);
            }
            let pixels = f64::from(a.width * a.height);
            (sum as f64 / pixels, off as f64 / pixels, most, far)
        };
        // The lobe is over a good part of the sheet, so there is something to hold to.
        let (_, _, _, shone) = apart(&reference, &matte);
        assert!(shone > 1500, "{how}: the lobe is over {shone} pixels");
        // What the scenes in depth hold to (`depth_gpu`), and what the meshes here do.
        let (mean, off, most, _) = apart(&drawn, &reference);
        println!(
            "baked specular, {how:<6} mean {mean:.4}, off by >2 {:.4}%, most {most}",
            off * 100.0
        );
        assert!(
            mean <= 0.05 && off <= 0.0005 && most <= 4,
            "{how}: mean {mean:.4}, {:.4}% off by more than 2, at most {most}",
            off * 100.0
        );
    }
}

#[test]
fn a_specular_picture_said_wrong_is_no_specular_and_fails_nothing() {
    use gauge_compose::Accel;

    let folder = tempfile::tempdir().expect("a folder");
    let at = Rate::FPS_24.time_of(3);
    baked_sheet(folder.path(), "matte.glb", &baked_halves(), "");
    let matte = baked(folder.path(), "matte.glb", "", "", Accel::Never).frame(at, 1.0);
    assert_eq!(pixel(&matte, 209, 65), BAKED_ALBEDO);
    // What a material says of its specular picture with `wrong` said of `field`, or with nothing
    // said of it where `wrong` is empty, and the rest said right. `extras` and `specularImage`
    // are the whole of what holds the lobe, said as something else.
    let right = [
        ("index", "1"),
        ("gain", "0.8"),
        ("exponent", "200"),
        ("direction_world", "[0.2,-0.1,-1.0]"),
    ];
    let said = |field: &str, wrong: &str| -> String {
        let lobe: Vec<String> = right
            .iter()
            .map(|(name, value)| (name, if *name == field { wrong } else { value }))
            .filter(|(_, value)| !value.is_empty())
            .map(|(name, value)| format!("\"{name}\":{value}"))
            .collect();
        match field {
            "extras" => format!(",\"extras\":{wrong}"),
            "specularImage" => format!(",\"extras\":{{\"specularImage\":{wrong}}}"),
            _ => format!(",\"extras\":{{\"specularImage\":{{{}}}}}", lobe.join(",")),
        }
    };
    // Texture 9 is one the file has not, and texture 2 one with no picture.
    let wrong = [
        ("extras", "3"),
        ("extras", "[1]"),
        ("extras", "null"),
        ("specularImage", "1"),
        ("specularImage", "\"1\""),
        ("specularImage", "{}"),
        ("index", ""),
        ("index", "9"),
        ("index", "2"),
        ("index", "-1"),
        ("index", "1.5"),
        ("index", "\"1\""),
        ("gain", ""),
        ("gain", "0"),
        ("gain", "-0.8"),
        ("gain", "\"0.8\""),
        ("gain", "null"),
        ("exponent", ""),
        ("exponent", "0"),
        ("exponent", "-200"),
        ("exponent", "[200]"),
        ("direction_world", ""),
        ("direction_world", "[0,0,0]"),
        ("direction_world", "[0.2,-1.0]"),
        ("direction_world", "[0.2,-0.1,-1.0,0]"),
        ("direction_world", "[\"a\",\"b\",\"c\"]"),
        ("direction_world", "1"),
    ];
    // The GPU's picture too, where there is a GPU: its kernel is given the lobe as it was read,
    // and has none of the CPU's own care for a lobe that sends nothing.
    let matte_gpu = gauge_gpu::shared().is_some().then(|| {
        baked(folder.path(), "matte.glb", "", "", Accel::Always)
            .frame_on_gpu(at, 1.0)
            .expect("the GPU draws the sheet")
    });
    for (row, (field, wrong)) in wrong.iter().enumerate() {
        let name = format!("wrong{row}.glb");
        baked_sheet(folder.path(), &name, &baked_halves(), &said(field, wrong));
        let drawn = baked(folder.path(), &name, "", "", Accel::Never).frame(at, 1.0);
        let lit = pixel(&drawn, 209, 65);
        assert!(drawn == matte, "{field} said as `{wrong}`: {lit:?}");
        if let Some(matte_gpu) = &matte_gpu {
            let drawn = baked(folder.path(), &name, "", "", Accel::Always)
                .frame_on_gpu(at, 1.0)
                .unwrap_or_else(|| panic!("{field} said as `{wrong}` gave up on the GPU"));
            let most = drawn
                .rgba
                .iter()
                .zip(&matte_gpu.rgba)
                .map(|(a, b)| a.abs_diff(*b))
                .max();
            let lit = pixel(&drawn, 209, 65);
            assert!(
                most <= Some(1),
                "{field} said as `{wrong}` on the GPU: {lit:?}"
            );
        }
    }
    // A specular picture that is no picture is none either, and the part's own is still read.
    let all_right = said("", "");
    baked_sheet(folder.path(), "unread.glb", b"no picture", &all_right);
    let unread = baked(folder.path(), "unread.glb", "", "", Accel::Never).frame(at, 1.0);
    assert!(unread == matte, "{:?}", pixel(&unread, 209, 65));
    // Said right, the same words make the lobe, so each of those above was turned down for
    // what was wrong in it.
    baked_sheet(folder.path(), "right.glb", &baked_halves(), &all_right);
    let shiny = baked(folder.path(), "right.glb", "", "", Accel::Never).frame(at, 1.0);
    let lit = pixel(&shiny, 209, 65);
    assert!(lit[0] > 200, "{lit:?}");
}

#[test]
fn declarative_handles_and_unlit_override_without_rewriting_glb() {
    use gauge_compose::Accel;

    let folder = tempfile::tempdir().expect("tempdir");
    // Build a skinned 2-handle vertical quad with `KHR_materials_unlit` and a bright orange texture:
    // - Joint 0 (`handle_0_bottom`, node 1) at glTF (0, -0.5, 0)
    // - Joint 1 (`handle_1_top`, node 2) at glTF (0, +0.5, 0)
    // - Top edge vertices bound 100% to joint 1, middle row 50/50, bottom edge 100% to joint 0.
    let orange = png(4, 4, |_, _| [255, 160, 40]);
    let mut w = Writing::default();
    let pts = w.floats(
        3,
        &[
            -0.35, -0.5, 0.0, // 0: BL
            0.35, -0.5, 0.0, // 1: BR
            -0.35, 0.0, 0.0, // 2: ML
            0.35, 0.0, 0.0, // 3: MR
            -0.35, 0.5, 0.0, // 4: TL
            0.35, 0.5, 0.0, // 5: TR
        ],
    );
    let nrm = w.floats(3, &[0.0, 0.0, 1.0].repeat(6));
    let uvs = w.floats(
        2,
        &[0.0, 1.0, 1.0, 1.0, 0.0, 0.5, 1.0, 0.5, 0.0, 0.0, 1.0, 0.0],
    );
    let joints = w.accessor(
        &[
            0u8, 1, 0, 0, // 0
            0, 1, 0, 0, // 1
            0, 1, 0, 0, // 2
            0, 1, 0, 0, // 3
            1, 0, 0, 0, // 4
            1, 0, 0, 0, // 5
        ],
        5121,
        4,
        "",
    );
    let weights = w.floats(
        4,
        &[
            1.0, 0.0, 0.0, 0.0, // 0: bottom
            1.0, 0.0, 0.0, 0.0, // 1: bottom
            0.5, 0.5, 0.0, 0.0, // 2: middle (blended via DQS!)
            0.5, 0.5, 0.0, 0.0, // 3: middle
            1.0, 0.0, 0.0, 0.0, // 4: top
            1.0, 0.0, 0.0, 0.0, // 5: top
        ],
    );
    // Column-major 4×4 inverse bind matrices: translate by (0, +0.5, 0) for bottom, (0, -0.5, 0) for top.
    let ibm = w.floats(
        16,
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.0, 1.0, 1.0,
            0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.5, 0.0, 1.0,
        ],
    );
    let idx = w.shorts(&[0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4]);
    let img_view = w.view(&orange);
    w.glb(
        folder.path(),
        "skinned_unlit.glb",
        &format!(
            concat!(
                "\"scene\":0,\"scenes\":[{{\"nodes\":[0,1,2]}}],",
                "\"nodes\":[",
                "{{\"mesh\":0,\"skin\":0}},",
                "{{\"name\":\"handle_0_bottom\",\"translation\":[0.0,-0.5,0.0]}},",
                "{{\"name\":\"handle_1_top\",\"translation\":[0.0,0.5,0.0]}}",
                "],",
                "\"skins\":[{{\"joints\":[1,2],\"inverseBindMatrices\":{}}}],",
                "\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{},\"JOINTS_0\":{},\"WEIGHTS_0\":{}}},\"indices\":{},\"material\":0}}]}}],",
                "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":0}}}},\"extensions\":{{\"KHR_materials_unlit\":{{}}}}}}],",
                "\"textures\":[{{\"source\":0}}],\"images\":[{{\"bufferView\":{},\"mimeType\":\"image/png\"}}]"
            ),
            ibm, pts, nrm, uvs, joints, weights, idx, img_view
        ),
    );
    let glb_path = folder.path().join("skinned_unlit.glb");
    let glb_before = std::fs::read(&glb_path).unwrap();

    let make_doc = |extra_set: &str| {
        format!(
            "gauge 1\nproject name=\"handles_unlit\"\nsequence s1 rate=24 size=320x180 audio=48000\n  \
               track V1 video\n    \
                 clip m gen=mesh@1 at=0f dur=12f\n      \
                   set file=\"{}\" height=0.6 {extra_set}\n  \
               track L1 video\n    \
                 clip sun gen=light@1 at=0f dur=12f\n      \
                   set kind=directional x=0.92 y=0.0 z=0.38 intensity=1.0\n  \
               track L2 video\n    \
                 clip amb gen=light@1 at=0f dur=12f\n      \
                   set kind=ambient intensity=0.10\n",
            glb_path.display()
        )
    };
    let at = Rate::FPS_24.time_of(0);
    let render = |extra: &str, accel: Accel| {
        let proj = parse_document(&make_doc(extra), Catalog::builtin())
            .unwrap()
            .project;
        let comp = Compositor::new(
            &proj,
            Catalog::builtin(),
            &ComposeOptions {
                accel,
                ..ComposeOptions::default()
            },
        )
        .unwrap();
        if accel == Accel::Always {
            comp.frame_on_gpu(at, 1.0)
        } else {
            Some(comp.frame(at, 1.0))
        }
    };

    // 1. Default (`unlit=auto`): KHR_materials_unlit stays unlit `[255, 160, 40]` and upright.
    let f_auto = render("", Accel::Never).unwrap();
    let auto_px = pixel(&f_auto, 160, 90);
    assert!(
        auto_px[0] >= 254 && auto_px[1].abs_diff(160) <= 1 && auto_px[2].abs_diff(40) <= 1,
        "default KHR_materials_unlit must stay pure unlit orange, got {auto_px:?}"
    );

    // 2. `unlit=false`: switches KHR_materials_unlit glTF to relightable Cook-Torrance PBR
    //    WITHOUT modifying the `.glb`! Under grazing directional light, center dims visibly.
    let f_relight = render("unlit=false roughness=0.4", Accel::Never).unwrap();
    let relight_px = pixel(&f_relight, 160, 90);
    assert!(
        relight_px[0] > 40 && relight_px[0] < 215,
        "unlit=false must enable Cook-Torrance PBR shading on KHR_materials_unlit glTF, got {relight_px:?}"
    );
    if let Some(g_relight) = render("unlit=false roughness=0.4", Accel::Always) {
        let diff = f_relight
            .rgba
            .iter()
            .zip(&g_relight.rgba)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(diff <= 4, "unlit=false CPU vs GPU max_diff={diff} > 4");
    }

    // 3. `handles=` moves top handle right (+0.35 frame heights = +63px) via DQS while bottom stays put!
    let f_by_name = render(
        "unlit=false handles=\"handle_1_top:0.35,0,0\"",
        Accel::Never,
    )
    .unwrap();
    let f_by_idx = render("unlit=false handles=\"1:0.35,0,0\"", Accel::Never).unwrap();
    let f_by_sub = render("unlit=false handles=\"top:0.35,0,0\"", Accel::Never).unwrap();
    assert_eq!(
        f_by_name.rgba, f_by_idx.rgba,
        "numeric joint index `1:` must match exact node name `handle_1_top:` bit-for-bit"
    );
    assert_eq!(
        f_by_name.rgba, f_by_sub.rgba,
        "substring `top:` must match `handle_1_top:` bit-for-bit"
    );
    // Top row (y=46) shifted right by ~+63 px from x=160 -> x=223, while old x=160 is now empty!
    assert!(
        !lit(&f_by_name, 160, 46) && lit(&f_by_name, 223, 46),
        "top handle must shift +63px right to x=223: old={:?} new={:?}",
        pixel(&f_by_name, 160, 46),
        pixel(&f_by_name, 223, 46)
    );
    // Bottom row (y=134) stays anchored around x=160!
    assert!(
        lit(&f_by_name, 160, 134) && !lit(&f_by_name, 223, 134),
        "bottom handle must stay anchored at x=160: stay={:?} far={:?}",
        pixel(&f_by_name, 160, 134),
        pixel(&f_by_name, 223, 134)
    );
    // Rotation via handles (`rx,ry,rz` conjugated into glTF Y-up) also moves top right-shifted!
    let f_rot = render("unlit=false handles=\"top:0.25,0,0,0,0,35\"", Accel::Never).unwrap();
    assert_ne!(
        f_rot.rgba, f_by_name.rgba,
        "handle rotation override must deform skinned mesh via DQS"
    );
    if let Some(g_handles) = render("unlit=false handles=\"top:0.35,0,0\"", Accel::Always) {
        let diff = f_by_name
            .rgba
            .iter()
            .zip(&g_handles.rgba)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        eprintln!("[METRIC] handles+unlit=false CPU vs GPU: max_diff={diff}");
        assert!(
            diff <= 4,
            "handles+unlit=false CPU vs GPU max_diff={diff} > 4"
        );
    }

    // 4. `unlit=true` on a standard lit primitive box forces 1:1 unlit color bypassing directional light.
    let lit_box_doc = concat!(
        "gauge 1\nproject name=\"unlit_true\"\nsequence s1 rate=24 size=160x90 audio=48000\n",
        "  track V1 video\n    clip b gen=mesh@1 at=0f dur=12f\n",
        "      set kind=box width=0.5 height=0.5 length=0.5 color=#c88040 unlit=true\n",
        "  track L1 video\n    clip sun gen=light@1 at=0f dur=12f\n",
        "      set kind=directional x=0.95 y=0 z=0.2 intensity=1.0\n",
    );
    let f_unlit_true = Compositor::new(
        &parse_document(lit_box_doc, Catalog::builtin())
            .unwrap()
            .project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .unwrap()
    .frame(at, 1.0);
    assert_eq!(
        pixel(&f_unlit_true, 80, 45),
        [0xc8, 0x80, 0x40],
        "unlit=true must force exact 1:1 unlit color"
    );

    // Zero `.glb` file rewrite!
    assert_eq!(
        std::fs::read(&glb_path).unwrap(),
        glb_before,
        "glb bytes must remain completely untouched"
    );
}

/// A sheet 2 across and 1 up hung on two bones at the middle of its foot, `left` with its left
/// corners and `right` with its right ones, as a `mesh` clip `thing` half a frame tall for two
/// seconds, with `set` said of it and `more` tracks.
fn hung_sheet(
    folder: &std::path::Path,
    set: &str,
    more: &str,
    accel: gauge_compose::Accel,
) -> Compositor {
    shared_sheet(folder, set, more, accel, 1.0)
}

/// `hung_sheet`, with `share` of each right corner hung on `right` and the rest of it on `left`.
fn shared_sheet(
    folder: &std::path::Path,
    set: &str,
    more: &str,
    accel: gauge_compose::Accel,
    share: f32,
) -> Compositor {
    let mut file = Writing::default();
    let (points, indices) = file.sheet();
    let joints = file.accessor(
        &[0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        5121,
        4,
        "",
    );
    let (whole, shared) = ([1.0, 0.0, 0.0, 0.0], [share, 1.0 - share, 0.0, 0.0]);
    let weights = file.floats(4, &[whole, shared, shared, whole].concat());
    file.glb(
        folder,
        "hung.glb",
        &format!(
            concat!(
                "\"scene\":0,\"scenes\":[{{\"nodes\":[0,1,2]}}],",
                "\"nodes\":[{{\"mesh\":0,\"skin\":0}},{{\"name\":\"left\"}},{{\"name\":\"right\"}}],",
                "\"skins\":[{{\"joints\":[1,2]}}],",
                "\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"JOINTS_0\":{},\"WEIGHTS_0\":{}}},\"indices\":{}}}]}}]",
            ),
            points, joints, weights, indices
        ),
    );
    let mut project = parse_document(
        &format!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n  track V1 video\n    clip thing gen=mesh@1 at=0f dur=48f\n      set file=\"hung.glb\" height=0.5 {set}\n{more}"
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{set}: {errors:?}"))
    .project;
    project.resolve_paths(Catalog::builtin(), folder);
    Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel,
            ..ComposeOptions::default()
        },
    )
    .unwrap_or_else(|error| panic!("{set}: {error}"))
}

#[test]
fn keyframed_handles_bend_a_mesh_as_their_blend_held_still_does() {
    use gauge_compose::Accel;

    let folder = tempfile::tempdir().expect("a folder");
    let at = |frame: i64| Rate::FPS_24.time_of(frame);
    let drawn = |set: &str, frame: i64| {
        hung_sheet(folder.path(), set, "", Accel::Never).frame(at(frame), 1.0)
    };
    let held = |handles: &str, frame: i64| drawn(&format!("handles=\"{handles}\""), frame);

    // The right side goes up a fifth of a frame over a second. At each key the mesh is as that
    // key held still has it, and after the last it stays; halfway it is halfway, to the byte.
    let lifts = "handles={0f:right:0,0,0 24f:right:0,-0.2,0}";
    assert!(drawn(lifts, 0) == held("right:0,0,0", 0));
    assert!(drawn(lifts, 12) == held("right:0,-0.1,0", 12));
    assert!(drawn(lifts, 24) == held("right:0,-0.2,0", 24));
    assert!(drawn(lifts, 40) == held("right:0,-0.2,0", 40));
    // At rest the sheet is 180 across and 90 down about the middle; its right side rises 36.
    let tops = [0, 12, 24].map(|frame| reach(&drawn(lifts, frame))[1]);
    assert!(
        tops.iter()
            .zip([45, 27, 9])
            .all(|(top, wanted)| top.abs_diff(wanted) <= 1),
        "{tops:?}"
    );

    // A turn, a curve between the keys, and a bone only the second key names: between them the
    // mesh is the model's blend of the two held still, and that is each bone halfway where the
    // curve is halfway, the turn too.
    let (first, second) = ("left:0,0,0", "left:0.05,0,0;right:0,-0.2,0,0,0,40");
    let turns = format!("handles={{0f:{first}:ease 24f:{second}}}");
    let halfway = gauge_model::handles::blend_keys(first, second, 0.5).expect("two keys");
    let bent = drawn(&turns, 12);
    assert!(bent == held(&halfway, 12), "{halfway}");
    let by_hand = held("left:0.025,0,0;right:0,-0.1,0,0,0,20", 12);
    let apart = bent
        .rgba
        .iter()
        .zip(&by_hand.rgba)
        .map(|(a, b)| a.abs_diff(*b))
        .max();
    assert!(
        apart <= Some(1),
        "{halfway}: {apart:?} apart from each bone halfway"
    );
    assert!(bent != drawn(&turns, 0) && bent != drawn(&turns, 24));
    // Eased, a quarter of the way in time is less than a quarter of the way there.
    let early = gauge_model::handles::blend_keys(first, second, 0.15625).expect("two keys");
    assert!(drawn(&turns, 6) == held(&early, 6), "{early}");
}

/// A corner hung on two bones goes where the blend of their two motions puts it, each by its
/// weight. For two bones that turn about one axis through one point that is a turn about it
/// too: with `w` of the corner on a bone turned by `t` and the rest on one at rest, by the
/// angle whose half has the tangent `w sin(t/2) / (1 - w + w cos(t/2))`. Two bones more than
/// half a turn apart are blended the short way round, through the half turn.
#[test]
fn a_corner_shared_by_two_bones_turns_by_their_blend_the_short_way_round() {
    use gauge_compose::Accel;

    let folder = tempfile::tempdir().expect("a folder");
    let drawn = |share: f32, handles: &str| {
        let set = format!("handles=\"{handles}\"");
        shared_sheet(folder.path(), &set, "", Accel::Never, share)
            .frame(Rate::FPS_24.time_of(0), 1.0)
    };
    // Pixels that are plainly another colour: an edge that lands a hair elsewhere is not one.
    let apart = |a: &Frame, b: &Frame| {
        let differs =
            |(a, b): &(&[u8; 4], &[u8; 4])| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > 64);
        let (a, b) = (a.rgba.as_chunks::<4>().0, b.rgba.as_chunks::<4>().0);
        a.iter().zip(b).filter(differs).count()
    };
    for (share, turn) in [
        (0.25_f32, 170.0_f64),
        (0.75, 170.0),
        (0.3, -160.0),
        (0.6, 150.0),
    ] {
        let (w, half) = (f64::from(share), (turn / 2.0).to_radians());
        let blend = 2.0
            * (w * half.sin())
                .atan2(1.0 - w + w * half.cos())
                .to_degrees();
        let shared = drawn(share, &format!("right:0,0,0,0,0,{turn}"));
        let turned = drawn(1.0, &format!("right:0,0,0,0,0,{blend:.5}"));
        let unshared = drawn(1.0, &format!("right:0,0,0,0,0,{turn}"));
        let by_weight = drawn(1.0, &format!("right:0,0,0,0,0,{:.5}", w * turn));
        let (off, others) = (
            apart(&shared, &turned),
            [apart(&shared, &unshared), apart(&shared, &by_weight)],
        );
        assert!(
            off <= 8,
            "{share} of {turn}: {off} pixels off a turn of {blend}"
        );
        assert!(
            others[0] > 150 && others[1] > 30,
            "{share} of {turn}: {others:?} pixels apart from the whole turn and the weighted one"
        );
    }
    let apart_bones = drawn(0.5, "left:0,0,0,0,0,100;right:0,0,0,0,0,-100");
    let half_turn = drawn(1.0, "left:0,0,0,0,0,100;right:0,0,0,0,0,180");
    let no_turn = drawn(1.0, "left:0,0,0,0,0,100;right:0,0,0,0,0,0");
    let (off, other) = (
        apart(&apart_bones, &half_turn),
        apart(&apart_bones, &no_turn),
    );
    assert!(
        off <= 8 && other > 150,
        "{off} pixels off a half turn, {other} off none"
    );
}

#[test]
fn keyframed_handles_bend_a_mesh_the_same_on_the_gpu() {
    use gauge_compose::Accel;

    if gauge_gpu::shared().is_none() {
        eprintln!("keyframed handles on the GPU: no GPU here");
        return;
    }
    let folder = tempfile::tempdir().expect("a folder");
    let turns = "handles={0f:left:0,0,0:ease 24f:left:0.05,0,0;right:0,-0.2,0,0,0,40}";
    for (how, set, more) in [
        ("unlit", turns.to_owned(), ""),
        ("lit", format!("unlit=false {turns}"), SUN),
    ] {
        let mut frames = Vec::new();
        for frame in [0, 6, 12, 24] {
            let at = Rate::FPS_24.time_of(frame);
            let gpu = hung_sheet(folder.path(), &set, more, Accel::Always);
            assert!(
                gpu.draws_on_gpu(at, 1.0),
                "{how} at {frame} went to the CPU"
            );
            // A frame given up partway goes to the CPU, which would pass for a match.
            let drawn = gpu
                .frame_on_gpu(at, 1.0)
                .unwrap_or_else(|| panic!("{how} at {frame} gave up on the GPU"));
            let reference = hung_sheet(folder.path(), &set, more, Accel::Never).frame(at, 1.0);
            let most = drawn
                .rgba
                .iter()
                .zip(&reference.rgba)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            println!("keyframed handles, {how:<5} frame {frame:>2}: most {most} apart");
            assert!(most <= 4, "{how} at {frame}: CPU and GPU {most} apart");
            frames.push(drawn);
        }
        // The GPU's own frames bend as the keys go, so it is not one pose that matched.
        assert!(
            frames.windows(2).all(|pair| pair[0] != pair[1]),
            "{how}: the mesh did not move on the GPU"
        );
    }
}

#[test]
fn geodesic_cubic_se3_camera_and_mesh_velocity_smoothness() {
    let centroid_x = |frame: &Frame| -> f64 {
        let mut sx = 0.0f64;
        let mut n = 0.0f64;
        for y in 0..frame.height {
            for x in 0..frame.width {
                if lit(frame, x, y) {
                    sx += f64::from(x);
                    n += 1.0;
                }
            }
        }
        assert!(n > 20.0, "expected visible silhouette, got {n} px");
        sx / n
    };

    // 1. Mesh with 3 sparse keyframes making a sharp V-turn at frame 12:
    //    x: -0.35 -> 0.00 -> -0.35, rotate_y: -50 -> 0 -> +50.
    //    At interior keyframe f=12, piecewise geodesic has a sharp corner velocity jump in x,
    //    whereas `cubic=true` has continuous C¹ body-frame twist (zero velocity jump at f=12).
    let make_mesh_doc = |cubic: bool| {
        format!(
            concat!(
                "gauge 1\nproject name=\"mesh_cubic\"\nsequence s1 rate=24 size=320x180 audio=48000\n",
                "  track V1 video\n    clip m gen=mesh@1 at=0f dur=25f\n",
                "      set kind=box width=0.18 height=0.18 length=0.18 color=#ffffff ",
                "x={{0f:-0.30 12f:0.05 24f:-0.30}} z={{0f:0.0 12f:0.35 24f:0.0}} ",
                "rotate_y={{0f:-45 12f:0 24f:45}} geodesic=true cubic={}\n",
            ),
            cubic
        )
    };
    let comp_geo = Compositor::new(
        &parse_document(&make_mesh_doc(false), Catalog::builtin())
            .unwrap()
            .project,
        Catalog::builtin(),
        &ComposeOptions {
            pass: Pass::Ids,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    let comp_cub = Compositor::new(
        &parse_document(&make_mesh_doc(true), Catalog::builtin())
            .unwrap()
            .project,
        Catalog::builtin(),
        &ComposeOptions {
            pass: Pass::Ids,
            ..ComposeOptions::default()
        },
    )
    .unwrap();

    // Exact keyframe interpolation at f=0, f=12, f=24!
    for kf in [0, 12, 24] {
        let t = Rate::FPS_24.time_of(kf);
        assert_eq!(
            comp_geo.frame(t, 1.0).rgba,
            comp_cub.frame(t, 1.0).rgba,
            "mesh cubic spline must interpolate exact keyframe at f={kf}"
        );
    }
    // Velocity jump across interior keyframe f=12: compare |v(12->13) - v(11->12)|!
    let jump = |comp: &Compositor| -> f64 {
        let x_prev = centroid_x(&comp.frame(Rate::FPS_24.time_of(11), 1.0));
        let x_mid = centroid_x(&comp.frame(Rate::FPS_24.time_of(12), 1.0));
        let x_next = centroid_x(&comp.frame(Rate::FPS_24.time_of(13), 1.0));
        ((x_next - x_mid) - (x_mid - x_prev)).abs()
    };
    let mesh_jump_geo = jump(&comp_geo);
    let mesh_jump_cub = jump(&comp_cub);
    eprintln!(
        "[METRIC] mesh SE(3) corner velocity jump at f=12: geodesic={mesh_jump_geo:.3} px/f^2 vs cubic={mesh_jump_cub:.3} px/f^2"
    );
    assert!(
        mesh_jump_cub < mesh_jump_geo * 0.35,
        "mesh cubic spline must drastically smooth corner velocity jump: geo={mesh_jump_geo:.3}, cub={mesh_jump_cub:.3}"
    );

    // 2. Camera with 3 sparse keyframes making a sharp corner pan/truck at f=12!
    let make_cam_doc = |cubic: bool| {
        format!(
            concat!(
                "gauge 1\nproject name=\"cam_cubic\"\nsequence s1 rate=24 size=320x180 audio=48000\n",
                "  track V1 video\n    clip m gen=mesh@1 at=0f dur=25f\n",
                "      set kind=box width=0.18 height=0.18 length=0.18 z=0.4 color=#ffffff\n",
                "  track V2 video\n    clip cam gen=camera@1 at=0f dur=25f\n",
                "      set x={{0f:-0.30 12f:0.05 24f:-0.30}} pan={{0f:-18 12f:0 24f:18}} ",
                "geodesic=true cubic={}\n",
            ),
            cubic
        )
    };
    let cam_geo = Compositor::new(
        &parse_document(&make_cam_doc(false), Catalog::builtin())
            .unwrap()
            .project,
        Catalog::builtin(),
        &ComposeOptions {
            pass: Pass::Ids,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    let cam_cub = Compositor::new(
        &parse_document(&make_cam_doc(true), Catalog::builtin())
            .unwrap()
            .project,
        Catalog::builtin(),
        &ComposeOptions {
            pass: Pass::Ids,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    for kf in [0, 12, 24] {
        let t = Rate::FPS_24.time_of(kf);
        assert_eq!(
            cam_geo.frame(t, 1.0).rgba,
            cam_cub.frame(t, 1.0).rgba,
            "camera cubic spline must interpolate exact keyframe at f={kf}"
        );
    }
    let cam_jump_geo = jump(&cam_geo);
    let cam_jump_cub = jump(&cam_cub);
    eprintln!(
        "[METRIC] camera SE(3) corner velocity jump at f=12: geodesic={cam_jump_geo:.3} px/f^2 vs cubic={cam_jump_cub:.3} px/f^2"
    );
    assert!(
        cam_jump_cub < cam_jump_geo * 0.35,
        "camera cubic spline must drastically smooth corner velocity jump: geo={cam_jump_geo:.3}, cub={cam_jump_cub:.3}"
    );
}

#[test]
fn static_concave_glb_bg_shell_catches_dynamic_physics_sphere() {
    use gauge_compose::Accel;

    let folder = tempfile::tempdir().expect("tempdir");
    // Build a concave parabolic bowl `.glb` (`bg_shell.glb`) in glTF Y-up space:
    // x in [-1, 1], z in [-1, 1], y_gltf = -0.5 + 0.5 * (x^2 + z^2) (bottom at y_gltf=-0.5,
    // rim at corners y_gltf=+0.5, so tall = 1.0 and middle_y = 0.0).
    // Mapped to Gauge Y-down with `height=0.8`: bowl interior is OPEN on top (-Y = -0.4),
    // bowl floor sits at y = +0.40, and side walls rise up to y = 0.0 / -0.40!
    // A coarse bounding box would be solid from y=-0.40..+0.40 and eject any sphere inside it,
    // whereas `Collider::TriangleMesh` catches the sphere cleanly inside the concave dish!
    let n = 10usize;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    for iz in 0..=n {
        for ix in 0..=n {
            let x = -1.0f32 + 2.0 * (ix as f32 / n as f32);
            let z = -1.0f32 + 2.0 * (iz as f32 / n as f32);
            let y = -0.5 + 0.5 * (x * x + z * z);
            positions.extend_from_slice(&[x, y, z]);
            // Inward-pointing surface normal in glTF Y-up: (-dy/dx, 1, -dy/dz) normalized.
            let (nx, ny, nz) = (-x, 1.0f32, -z);
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            normals.extend_from_slice(&[nx / len, ny / len, nz / len]);
        }
    }
    let mut indices = Vec::new();
    let row = (n + 1) as u16;
    for iz in 0..n as u16 {
        for ix in 0..n as u16 {
            let i00 = iz * row + ix;
            let i10 = i00 + 1;
            let i01 = i00 + row;
            let i11 = i01 + 1;
            indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
        }
    }
    let mut w = Writing::default();
    let pts = w.floats(3, &positions);
    let nrm = w.floats(3, &normals);
    let idx = w.shorts(&indices);
    w.glb(
        folder.path(),
        "bg_shell.glb",
        &format!(
            "{SCENE},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{pts},\"NORMAL\":{nrm}}},\"indices\":{idx},\"material\":0}}]}}],\
             \"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[0.2,0.4,0.7,1.0],\"roughnessFactor\":0.8}}}}]"
        ),
    );
    let shell_path = folder.path().join("bg_shell.glb");

    // Drop a bright red dynamic sphere from INSIDE the concave rim (`y = -0.05`, well inside the
    // bowl's AABB `[-0.4, +0.4]`, above the bowl floor at `y = +0.40`) with lateral velocity `vel_x = 0.35`.
    // Position an elevated camera looking down into the bowl so the front rim does not occlude the ball!
    let doc = format!(
        concat!(
            "gauge 1\nproject name=\"concave_shell\"\nsequence s1 rate=24 size=320x180 audio=48000\n",
            "  track V1 video\n    clip bg_shell gen=mesh@1 at=0f dur=48f\n",
            "      set file=\"{}\" height=0.8 y=0.0 z=0.4 physics=static restitution=0.35 friction=0.3\n",
            "  track V2 video\n    clip ball gen=mesh@1 at=0f dur=48f\n",
            "      set kind=sphere width=0.14 height=0.14 length=0.14 color=#ff2020 ",
            "x=0.0 y=-0.05 z=0.4 physics=dynamic vel_x=0.35 mass=1.0 world_gravity=2.4 restitution=0.35 friction=0.3\n",
            "  track V3 video\n    clip cam gen=camera@1 at=0f dur=48f\n",
            "      set y=-0.85 z=-0.30 look_at=bg_shell\n",
        ),
        shell_path.display()
    );
    let project = parse_document(&doc, Catalog::builtin()).unwrap().project;
    let comp = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            pass: Pass::Ids,
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    let ball_id_color = comp
        .ids()
        .into_iter()
        .find(|(id, _)| id == "ball")
        .unwrap()
        .1;

    let ball_centroid = |frame: &Frame| -> Option<(f64, f64, usize)> {
        let (mut sx, mut sy, mut n) = (0.0, 0.0, 0usize);
        for y in 0..frame.height {
            for x in 0..frame.width {
                let p = pixel(frame, x, y);
                if p.iter().zip(ball_id_color).all(|(a, b)| a.abs_diff(b) <= 2) {
                    sx += f64::from(x);
                    sy += f64::from(y);
                    n += 1;
                }
            }
        }
        (n > 10).then(|| (sx / n as f64, sy / n as f64, n))
    };

    let (x0, y0, _) =
        ball_centroid(&comp.frame(Rate::FPS_24.time_of(0), 1.0)).expect("ball visible at frame 0");
    let (x12, y12, _) = ball_centroid(&comp.frame(Rate::FPS_24.time_of(12), 1.0))
        .expect("ball visible at frame 12");
    let (x36, y36, _) = ball_centroid(&comp.frame(Rate::FPS_24.time_of(36), 1.0))
        .expect("ball visible at frame 36");
    eprintln!(
        "[METRIC] concave bg_shell sphere trajectory: f0=({x0:.1},{y0:.1}) -> f12=({x12:.1},{y12:.1}) -> f36=({x36:.1},{y36:.1})"
    );
    // 1. Ball must fall DOWNWARD into the concave interior (y increases from ~83 toward ~125;
    //    a solid AABB collider would have popped it UPWARD above the rim!).
    assert!(
        y12 > y0 + 10.0,
        "ball must fall down into concave bowl interior, not pop out of coarse AABB: y0={y0:.1} y12={y12:.1}"
    );
    // 2. Ball must stay caught INSIDE the bowl at f=36 (1.5s of gravity would drop it >400px off
    //    the bottom of the 180px screen if it fell through the floor!).
    assert!(
        y36 > y0 + 10.0 && y36 < 165.0 && (x36 - 160.0).abs() < 75.0,
        "concave bg_shell TriangleMeshCollider must catch and retain the sphere at f=36: ({x36:.1}, {y36:.1})"
    );
    // 3. Random-seek determinism: fresh compositor seeking straight to f=36 matches bit-for-bit!
    let fresh = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            pass: Pass::Ids,
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        comp.frame(Rate::FPS_24.time_of(36), 1.0).rgba,
        fresh.frame(Rate::FPS_24.time_of(36), 1.0).rgba,
        "random seek to frame 36 with static TriangleMeshCollider must be bit-identical"
    );
}

#[test]
fn pass_motion_dynamic_physics_runs_on_gpu_with_cpu_parity_and_zoom() {
    use gauge_compose::Accel;

    // Dynamic moving rigid box placed off-center under moderate velocity + camera zoom
    // (`fov: 40 -> 16`, passing through `fov=34` at f=6) compared against a static `fov=34` camera
    // so the silhouette at f=6 is IDENTICAL and ONLY `focal_dot` differs!
    let make_doc = |zoom_fov: &str| {
        format!(
            concat!(
                "gauge 1\nproject name=\"phys_motion\"\nsequence s1 rate=24 size=320x180 audio=48000\n",
                "  track V1 video\n    clip box1 gen=mesh@1 at=0f dur=24f\n",
                "      set kind=box width=0.28 height=0.28 length=0.28 color=#e06040 ",
                "x=0.22 y=0.14 z=0.2 physics=dynamic vel_x=0.55 vel_y=0.20 mass=1.0 world_gravity=0.4\n",
                "  track V2 video\n    clip cam gen=camera@1 at=0f dur=24f\n",
                "      set fov={}\n",
            ),
            zoom_fov
        )
    };
    let at = Rate::FPS_24.time_of(6);
    let proj_zoom = parse_document(&make_doc("{0f:40 24f:16}"), Catalog::builtin())
        .unwrap()
        .project;
    let proj_nozoom = parse_document(&make_doc("34"), Catalog::builtin())
        .unwrap()
        .project;

    let cpu_zoom = Compositor::new(
        &proj_zoom,
        Catalog::builtin(),
        &ComposeOptions {
            pass: Pass::Motion,
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .unwrap()
    .frame(at, 1.0);
    let cpu_nozoom = Compositor::new(
        &proj_nozoom,
        Catalog::builtin(),
        &ComposeOptions {
            pass: Pass::Motion,
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .unwrap()
    .frame(at, 1.0);

    // 1. Verify CPU `screen_velocity_with_zoom` visibly incorporates `focal_dot` zoom flow!
    let zoom_delta = cpu_zoom
        .rgba
        .iter()
        .zip(&cpu_nozoom.rgba)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        zoom_delta >= 5,
        "zooming camera must change dynamic physics analytical motion vectors via focal_dot, got max_delta={zoom_delta}"
    );

    // 2. Verify GPU `Pass::Motion` runs directly on GPU (zero CPU fallback!) with CPU parity!
    if gauge_gpu::shared().is_none() {
        eprintln!("pass_motion_dynamic_physics_runs_on_gpu_with_cpu_parity_and_zoom: no GPU here");
        return;
    }
    let gpu_motion_comp = Compositor::new(
        &proj_zoom,
        Catalog::builtin(),
        &ComposeOptions {
            pass: Pass::Motion,
            accel: Accel::Always,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    assert!(
        gpu_motion_comp.draws_on_gpu(at, 1.0),
        "Pass::Motion with physics=dynamic MUST run on GPU without CPU fallback"
    );
    let gpu_zoom = gpu_motion_comp
        .frame_on_gpu(at, 1.0)
        .expect("Pass::Motion with physics=dynamic must return Some from frame_on_gpu");

    // Check interior covered pixels (`blue > 250` marks non-empty motion pixels) for non-zero
    // motion and tight CPU vs GPU agreement!
    let mut covered = 0usize;
    let mut max_rg_diff = 0u8;
    let mut sum_rg_diff = 0u64;
    let mut sum_r = 0u64;
    let mut sum_g = 0u64;
    for i in (0..cpu_zoom.rgba.len()).step_by(4) {
        if cpu_zoom.rgba[i + 2] > 250
            && gpu_zoom.rgba[i + 2] > 250
            && cpu_zoom.rgba[i + 3] == 255
            && gpu_zoom.rgba[i + 3] == 255
        {
            covered += 1;
            let dr = cpu_zoom.rgba[i].abs_diff(gpu_zoom.rgba[i]);
            let dg = cpu_zoom.rgba[i + 1].abs_diff(gpu_zoom.rgba[i + 1]);
            max_rg_diff = max_rg_diff.max(dr).max(dg);
            sum_rg_diff += u64::from(dr) + u64::from(dg);
            sum_r += u64::from(gpu_zoom.rgba[i]);
            sum_g += u64::from(gpu_zoom.rgba[i + 1]);
        }
    }
    let mean_rg_diff = sum_rg_diff as f64 / (covered.max(1) * 2) as f64;
    let avg_r = sum_r as f64 / covered.max(1) as f64;
    let avg_g = sum_g as f64 / covered.max(1) as f64;
    eprintln!(
        "[METRIC] physics=dynamic Pass::Motion GPU vs CPU (with zoom): covered={covered} px, mean_rg_diff={mean_rg_diff:.3}, max_rg_diff={max_rg_diff}, avg_rg=({avg_r:.1}, {avg_g:.1})"
    );
    assert!(
        covered > 500,
        "expected >500 covered dynamic box motion pixels, got {covered}"
    );
    assert!(
        avg_r > 136.0 && avg_g > 136.0,
        "moving dynamic box (+vx, +vy) must encode positive motion > 128 mid-grey, got ({avg_r:.1}, {avg_g:.1})"
    );
    assert!(
        mean_rg_diff < 2.0 && max_rg_diff <= 5,
        "physics=dynamic Pass::Motion CPU vs GPU divergence: mean={mean_rg_diff:.3}, max={max_rg_diff}"
    );

    // 3. Multi-AOV GPU batch (`Picture` + `Motion` + `Depth`) shares BinnedMeshes cleanly!
    let gpu_pic = Compositor::new(
        &proj_zoom,
        Catalog::builtin(),
        &ComposeOptions {
            pass: Pass::Picture,
            accel: Accel::Always,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    let gpu_depth = Compositor::new(
        &proj_zoom,
        Catalog::builtin(),
        &ComposeOptions {
            pass: Pass::Depth,
            accel: Accel::Always,
            ..ComposeOptions::default()
        },
    )
    .unwrap();
    let batch = Compositor::frame_passes_on_gpu(&[&gpu_pic, &gpu_motion_comp, &gpu_depth], at, 1.0);
    assert_eq!(batch.len(), 3);
    let batch_motion = batch[1]
        .as_ref()
        .expect("multi-AOV batch Motion with physics=dynamic must run on GPU");
    assert_eq!(
        batch_motion.rgba, gpu_zoom.rgba,
        "multi-AOV batched GPU Motion must match solo GPU Motion bit-for-bit"
    );
}

/// A skinned sheet of three joints, written as `cage.glb` in `folder`. Joints 0 and 1 hang
/// under a node turned a quarter round z and twice the size; joint 2 (`free`) is under none.
/// The first corner bound to each joint is where the joint is, so that it goes where the joint
/// goes whatever turns the joint.
fn caged(folder: &std::path::Path) -> std::path::PathBuf {
    let mut w = Writing::default();
    // The joints at rest in the file's world: 2·Rz(90°) of what each says under `rig`.
    let pts = w.floats(
        3,
        &[
            -0.2, 0.5, 0.1, // 0: where joint 0 is
            0.35, 0.5, 0.0, // 1
            0.0, -0.5, 0.0, // 2: where joint 1 is
            0.35, -0.5, 0.0, // 3
            0.6, 0.0, 0.0, // 4: where joint 2 is
        ],
    );
    let nrm = w.floats(3, &[0.0, 0.0, 1.0].repeat(5));
    let joints = w.accessor(
        &[0u8, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0],
        5121,
        4,
        "",
    );
    let weights = w.floats(4, &[1.0, 0.0, 0.0, 0.0].repeat(5));
    // Each joint's way back from where it is at rest: for those under `rig`, turned back,
    // halved, and then moved back by what the joint says.
    let ibm = w.floats(
        16,
        &[
            0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, -0.25, -0.1, -0.05,
            1.0, // joint 0
            0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.25, 0.0, 0.0,
            1.0, // joint 1
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.6, 0.0, 0.0,
            1.0, // joint 2
        ],
    );
    let idx = w.shorts(&[0, 1, 3, 0, 3, 2, 1, 4, 3]);
    w.glb(
        folder,
        "cage.glb",
        &format!(
            concat!(
                "\"scene\":0,\"scenes\":[{{\"nodes\":[0,1,4]}}],",
                "\"nodes\":[",
                "{{\"mesh\":0,\"skin\":0}},",
                "{{\"name\":\"rig\",\"rotation\":[0,0,0.7071067811865476,0.7071067811865476],\"scale\":[2,2,2],\"children\":[2,3]}},",
                "{{\"name\":\"handle_0_bottom\",\"translation\":[0.25,0.1,0.05]}},",
                "{{\"name\":\"handle_1_top\",\"translation\":[-0.25,0.0,0.0]}},",
                "{{\"name\":\"free\",\"translation\":[0.6,0.0,0.0]}}",
                "],",
                "\"skins\":[{{\"joints\":[2,3,4],\"inverseBindMatrices\":{}}}],",
                "\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"JOINTS_0\":{},\"WEIGHTS_0\":{}}},\"indices\":{}}}]}}]"
            ),
            ibm, pts, nrm, joints, weights, idx
        ),
    );
    folder.join("cage.glb")
}

/// What a `handles=` entry moves is asked for where it is: each joint of a skinned mesh's file
/// is where the corner bound to it is drawn, however the clip is placed, sized, turned, and
/// parented, and an entry moves it as far as the answer says one more of `dx`, `dy`, `dz` does.
#[test]
fn a_cage_s_handles_are_where_what_hangs_on_them_is_and_go_as_far_as_they_say() {
    let folder = tempfile::tempdir().expect("tempdir");
    let file = caged(folder.path());
    let at = Rate::FPS_24.time_of(3);
    let of = |parent: &str, set: &str, more: &str| {
        compositor(
            &format!(
                "  track V1 video\n    clip m gen=mesh@1 at=0f dur=24f{parent}\n      set file=\"{}\" height=0.6 {set}\n{more}",
                file.display()
            ),
            Pass::Picture,
        )
    };
    let corners = |compositor: &Compositor| {
        let world = compositor.in_depth(at);
        world
            .clips
            .iter()
            .find(|clip| clip.clip == "m")
            .expect("the mesh is in depth")
            .corners
            .clone()
    };
    let near = |a: [f64; 3], b: [f64; 3]| (0..3).all(|axis| (a[axis] - b[axis]).abs() < 1e-9);
    // What each entry says, and the text that says it: joint 0 by its number with a turn,
    // joint 1 by part of its name, joint 2 by its whole name.
    let said = [
        [0.07, -0.04, 0.11],
        [0.02, 0.03, -0.05],
        [-0.06, 0.05, 0.02],
    ];
    let entries =
        "handles=\"0:0.07,-0.04,0.11,10,20,30 handle_1:0.02,0.03,-0.05;free:-0.06,0.05,0.02\"";
    let rig = "  track V2 video\n    clip rig gen=null@1 at=0f dur=24f\n      set z=0.8 rotate_y=25 y=0.1\n";
    let placings = [
        ("as it is", "", "", ""),
        (
            "placed, sized and turned",
            "",
            "x=0.2 y=-0.1 z=0.5 scale=1.4 rotation=25 rotate_x=20 rotate_y=-35",
            "",
        ),
        (
            "under a parent",
            " parent=rig",
            "x=0.15 scale=0.8 rotate_x=10",
            rig,
        ),
    ];
    for (name, parent, set, more) in placings {
        let rest = of(parent, set, more);
        let moved = of(parent, &format!("{set} {entries}"), more);
        let (still, gone) = (rest.mesh_handles("m", at), moved.mesh_handles("m", at));
        let names: Vec<(usize, &str)> = still
            .iter()
            .map(|handle| (handle.index, handle.name.as_str()))
            .collect();
        assert_eq!(
            names,
            [(0, "handle_0_bottom"), (1, "handle_1_top"), (2, "free")],
            "{name}"
        );
        for (handles, compositor) in [(&still, &rest), (&gone, &moved)] {
            let drawn = corners(compositor);
            for handle in handles {
                assert!(
                    drawn.iter().any(|corner| near(*corner, handle.world)),
                    "{name}: joint {} is at {:?}, where no corner of {drawn:?} is",
                    handle.index,
                    handle.world
                );
            }
        }
        for ((before, after), by) in still.iter().zip(&gone).zip(said) {
            let told = [0, 1, 2].map(|axis| {
                before.world[axis]
                    + (0..3)
                        .map(|way| before.axes[way][axis] * by[way])
                        .sum::<f64>()
            });
            assert!(
                near(after.world, told),
                "{name}: joint {} went to {:?}, and was told {told:?}",
                before.index,
                after.world
            );
            assert_ne!(before.world, after.world, "{name}: joint {}", before.index);
        }
    }
    // A joint under no node of its file's goes as the document says a handle does: `dx` a
    // frame height right at `scale=1`, `dy` one down, `dz` one away.
    let free = &of("", "", "").mesh_handles("m", at)[2];
    let (right, down, away) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    for (way, along) in free.axes.iter().zip([right, down, away]) {
        assert!(near(*way, along), "{:?}", free.axes);
    }
    // Outside the clip, of a mesh that is of no file, of a file with no skin, and of what is
    // no mesh, there is none.
    assert!(of("", "", "")
        .mesh_handles("m", Rate::FPS_24.time_of(24))
        .is_empty());
    assert!(of("", "", rig).mesh_handles("rig", at).is_empty());
    let solid = compositor(
        &mesh("m", 1, "kind=box width=0.3 height=0.3 length=0.3"),
        Pass::Picture,
    );
    assert!(solid.mesh_handles("m", at).is_empty());
    let mut bare = Writing::default();
    let (corners_of, indices) = bare.sheet();
    bare.glb(
        folder.path(),
        "bare.glb",
        &format!(
            "\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"mesh\":0}}],\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{corners_of}}},\"indices\":{indices}}}]}}]"
        ),
    );
    let unskinned = compositor(
        &format!(
            "  track V1 video\n    clip m gen=mesh@1 at=0f dur=24f\n      set file=\"{}\" height=0.6\n",
            folder.path().join("bare.glb").display()
        ),
        Pass::Picture,
    );
    assert!(unskinned.mesh_handles("m", at).is_empty());
}

/// An RGBA PNG file (color type 6) of `width` by `height`, uncompressed zlib blocks.
fn png_rgba(width: u32, height: u32, color: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    fn crc(bytes: &[u8]) -> u32 {
        let mut crc = !0u32;
        for byte in bytes {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xEDB8_8320 & (!(crc & 1)).wrapping_add(1));
            }
        }
        !crc
    }
    let mut raw = Vec::new();
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            raw.extend(color(x, y));
        }
    }
    let (mut a, mut b) = (1u32, 0u32);
    for byte in &raw {
        a = (a + u32::from(*byte)) % 65521;
        b = (b + a) % 65521;
    }
    let mut packed = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (index, block) in blocks.iter().enumerate() {
        packed.push(u8::from(index + 1 == blocks.len()));
        packed.extend((block.len() as u16).to_le_bytes());
        packed.extend((!(block.len() as u16)).to_le_bytes());
        packed.extend(*block);
    }
    packed.extend(((b << 16) | a).to_be_bytes());
    let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8; 4], data: &[u8]| {
        file.extend((data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend(data);
        file.extend(&body);
        file.extend(crc(&body).to_be_bytes());
    };
    let mut header = Vec::new();
    header.extend(width.to_be_bytes());
    header.extend(height.to_be_bytes());
    header.extend([8, 6, 0, 0, 0]);
    chunk(b"IHDR", &header);
    chunk(b"IDAT", &packed);
    chunk(b"IEND", &[]);
    file
}

fn render_project_pass(
    folder: &std::path::Path,
    body: &str,
    pass: Pass,
    accel: gauge_compose::Accel,
) -> Frame {
    let mut project = parse_document(
        &format!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n{body}"
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    project.resolve_paths(Catalog::builtin(), folder);
    let comp = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            pass,
            accel,
            ..ComposeOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("compositor: {e}"));
    comp.frame(Rate::FPS_24.time_of(1), 1.0)
}

#[test]
fn gltf_pbr_maps_normal_metallic_roughness_emissive_occlusion() {
    use gauge_compose::Accel;

    let folder = tempfile::tempdir().expect("tempdir");
    // 1. normalTexture: left half flat (128, 128, 255), right half tilted UP +Y (128, 240, 180)
    //    in OpenGL/glTF tangent convention (+Y = -dp/dv = sky -Y in Gauge).
    for (name, uvs) in [
        ("norm.glb", [0.0f32, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]),
        // Horizontally mirrored UVs: right side of quad now reads left texel, left reads right;
        // bitangent sign must keep green +Y tilted UP toward sky (-Y) on both orientations!
        (
            "norm_mirror.glb",
            [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        ),
    ] {
        let mut w = Writing::default();
        let (pts, idx) = w.sheet();
        let nrm = w.floats(3, &[0.0, 0.0, 1.0].repeat(4));
        let uv = w.floats(2, &uvs);
        let img = w.view(&png(8, 8, |x, _| {
            if x < 4 {
                [128, 128, 255]
            } else {
                [128, 240, 180]
            }
        }));
        w.glb(
            folder.path(),
            name,
            &format!(
                concat!(
                    "{},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},",
                    "\"indices\":{},\"material\":0}}]}}],",
                    "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[0.8,0.8,0.8,1.0],\"roughnessFactor\":0.9}},",
                    "\"normalTexture\":{{\"index\":0,\"scale\":1.0}},\"doubleSided\":true}}],",
                    "\"textures\":[{{\"source\":0,\"sampler\":0}}],",
                    "\"samplers\":[{{\"wrapS\":33071,\"wrapT\":33071}}],",
                    "\"images\":[{{\"bufferView\":{},\"mimeType\":\"image/png\"}}]"
                ),
                SCENE, pts, nrm, uv, idx, img
            ),
        );
    }
    // Overhead light shining downward (+Y) and away from camera (+Z) onto the front face (-Z),
    // i.e. light source lies toward sky (-Y) and in front (-Z).
    let sky_light = "  track V2 video\n    clip sun gen=light@1 at=0f dur=24f\n      set kind=directional x=0 y=0.95 z=0.3 intensity=1.2\n";
    let f_norm = render_project_pass(
        folder.path(),
        &format!(
            "  track V1 video\n    clip m gen=mesh@1 at=0f dur=24f\n      set file=\"norm.glb\" height=0.5\n{sky_light}"
        ),
        Pass::Picture,
        Accel::Never,
    );
    let flat_px = pixel(&f_norm, 115, 90);
    let bump_px = pixel(&f_norm, 205, 90);
    assert!(
        bump_px[0] > flat_px[0] + 40,
        "glTF +Y green normal bump must tilt toward sky (-Y): flat={flat_px:?}, bump={bump_px:?}"
    );
    let f_mirror = render_project_pass(
        folder.path(),
        &format!(
            "  track V1 video\n    clip m gen=mesh@1 at=0f dur=24f\n      set file=\"norm_mirror.glb\" height=0.5\n{sky_light}"
        ),
        Pass::Picture,
        Accel::Never,
    );
    let mirror_bump = pixel(&f_mirror, 115, 90);
    let mirror_flat = pixel(&f_mirror, 205, 90);
    assert!(
        mirror_bump[0] > mirror_flat[0] + 40,
        "mirrored UV normal bump must still tilt toward sky (-Y): bump={mirror_bump:?}, flat={mirror_flat:?}"
    );

    // 2. metallicRoughnessTexture with OMITTED metallicFactor (must default to 1.0 per glTF 2.0
    //    §3.9.2) AND reusing the same image index as both sRGB baseColorTexture & linear MR map.
    {
        let mut w = Writing::default();
        let (pts, idx) = w.sheet();
        let nrm = w.floats(3, &[0.0, 0.0, 1.0].repeat(4));
        let uv = w.floats(2, &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        // Left: G=220 (rough), B=0 (dielectric). Right: G=40 (smooth), B=255 (metallic).
        let mr_img = w.view(&png(8, 8, |x, _| {
            if x < 4 {
                [200, 220, 0]
            } else {
                [200, 40, 255]
            }
        }));
        w.glb(
            folder.path(),
            "mr.glb",
            &format!(
                concat!(
                    "{},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},",
                    "\"indices\":{},\"material\":0}}]}}],",
                    "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[0.9,0.7,0.2,1.0],",
                    "\"metallicRoughnessTexture\":{{\"index\":0}}}},\"doubleSided\":true}}],",
                    "\"textures\":[{{\"source\":0,\"sampler\":0}}],",
                    "\"samplers\":[{{\"wrapS\":33071,\"wrapT\":33071}}],",
                    "\"images\":[{{\"bufferView\":{},\"mimeType\":\"image/png\"}}]"
                ),
                SCENE, pts, nrm, uv, idx, mr_img
            ),
        );
        // Same image index reused as both sRGB baseColorTexture and linear metallicRoughnessTexture.
        let mut w2 = Writing::default();
        let (pts2, idx2) = w2.sheet();
        let nrm2 = w2.floats(3, &[0.0, 0.0, 1.0].repeat(4));
        let uv2 = w2.floats(2, &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        let shared = w2.view(&png(8, 8, |x, _| {
            if x < 4 {
                [220, 220, 0]
            } else {
                [220, 40, 255]
            }
        }));
        w2.glb(
            folder.path(),
            "shared_img.glb",
            &format!(
                concat!(
                    "{},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},",
                    "\"indices\":{},\"material\":0}}]}}],",
                    "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":0}},",
                    "\"metallicRoughnessTexture\":{{\"index\":0}}}},\"doubleSided\":true}}],",
                    "\"textures\":[{{\"source\":0,\"sampler\":0}}],",
                    "\"samplers\":[{{\"wrapS\":33071,\"wrapT\":33071}}],",
                    "\"images\":[{{\"bufferView\":{},\"mimeType\":\"image/png\"}}]"
                ),
                SCENE, pts2, nrm2, uv2, idx2, shared
            ),
        );
    }
    // Off-axis directional light (outside specular peak): diffuse dielectric (B=0) stays bright
    // while smooth conductor (B=255, diffuse_albedo=0) turns dark.
    let side_light = "  track V2 video\n    clip sun gen=light@1 at=0f dur=24f\n      set kind=directional x=0.8 y=0 z=0.6 intensity=1.0\n";
    let f_mr = render_project_pass(
        folder.path(),
        &format!(
            "  track V1 video\n    clip m gen=mesh@1 at=0f dur=24f\n      set file=\"mr.glb\" height=0.5\n{side_light}"
        ),
        Pass::Picture,
        Accel::Never,
    );
    let diel = pixel(&f_mr, 115, 90);
    let metal = pixel(&f_mr, 205, 90);
    assert!(
        diel[0] > metal[0] + 80,
        "omitted metallicFactor with metallicRoughnessTexture must default to 1.0: diel={diel:?}, metal={metal:?}"
    );
    let f_shared = render_project_pass(
        folder.path(),
        &format!(
            "  track V1 video\n    clip m gen=mesh@1 at=0f dur=24f\n      set file=\"shared_img.glb\" height=0.5\n{side_light}"
        ),
        Pass::Picture,
        Accel::Never,
    );
    let sh_l = pixel(&f_shared, 115, 90);
    let sh_r = pixel(&f_shared, 205, 90);
    assert!(
        sh_l[0] > sh_r[0] + 60,
        "shared image as sRGB baseColor + linear MR: left={sh_l:?}, right={sh_r:?}"
    );

    // 3. emissiveTexture: even with zero lights, left half black (0) and right half glowing (255).
    {
        let mut w = Writing::default();
        let (pts, idx) = w.sheet();
        let nrm = w.floats(3, &[0.0, 0.0, 1.0].repeat(4));
        let uv = w.floats(2, &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        let em_img = w.view(&png(
            8,
            8,
            |x, _| if x < 4 { [0, 0, 0] } else { [255, 180, 0] },
        ));
        w.glb(
            folder.path(),
            "emissive.glb",
            &format!(
                concat!(
                    "{},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},",
                    "\"indices\":{},\"material\":0}}]}}],",
                    "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[0.0,0.0,0.0,1.0]}},",
                    "\"emissiveFactor\":[1.0,1.0,1.0],\"emissiveTexture\":{{\"index\":0}},\"doubleSided\":true}}],",
                    "\"textures\":[{{\"source\":0,\"sampler\":0}}],",
                    "\"samplers\":[{{\"wrapS\":33071,\"wrapT\":33071}}],",
                    "\"images\":[{{\"bufferView\":{},\"mimeType\":\"image/png\"}}]"
                ),
                SCENE, pts, nrm, uv, idx, em_img
            ),
        );
    }
    let f_em = render_project_pass(
        folder.path(),
        "  track V1 video\n    clip m gen=mesh@1 at=0f dur=24f\n      set file=\"emissive.glb\" height=0.5\n",
        Pass::Picture,
        Accel::Never,
    );
    assert_eq!(pixel(&f_em, 115, 90), [0, 0, 0]);
    let glow = pixel(&f_em, 205, 90);
    assert!(
        glow[0] >= 250 && glow[1] >= 170 && glow[2] <= 2,
        "glow={glow:?}"
    );

    // 4. occlusionTexture: left half R=0 (occluded), right half R=255 (unoccluded).
    //    MUST darken indirect `ambient` light, MUST NOT darken direct `directional` light!
    {
        let mut w = Writing::default();
        let (pts, idx) = w.sheet();
        let nrm = w.floats(3, &[0.0, 0.0, 1.0].repeat(4));
        let uv = w.floats(2, &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        let occ_img = w.view(&png(
            8,
            8,
            |x, _| if x < 4 { [0, 255, 255] } else { [255, 0, 0] },
        ));
        w.glb(
            folder.path(),
            "occ.glb",
            &format!(
                concat!(
                    "{},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},",
                    "\"indices\":{},\"material\":0}}]}}],",
                    "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[0.8,0.8,0.8,1.0],\"roughnessFactor\":1.0}},",
                    "\"occlusionTexture\":{{\"index\":0,\"strength\":0.8}},\"doubleSided\":true}}],",
                    "\"textures\":[{{\"source\":0,\"sampler\":0}}],",
                    "\"samplers\":[{{\"wrapS\":33071,\"wrapT\":33071}}],",
                    "\"images\":[{{\"bufferView\":{},\"mimeType\":\"image/png\"}}]"
                ),
                SCENE, pts, nrm, uv, idx, occ_img
            ),
        );
    }
    let f_occ_amb = render_project_pass(
        folder.path(),
        "  track V1 video\n    clip m gen=mesh@1 at=0f dur=24f\n      set file=\"occ.glb\" height=0.5\n  track V2 video\n    clip a gen=light@1 at=0f dur=24f\n      set kind=ambient intensity=1.0\n",
        Pass::Picture,
        Accel::Never,
    );
    let occ_l = pixel(&f_occ_amb, 115, 90);
    let occ_r = pixel(&f_occ_amb, 205, 90);
    assert!(
        occ_r[0] > occ_l[0] + 80,
        "occlusionTexture must darken indirect ambient light: left={occ_l:?}, right={occ_r:?}"
    );
    let f_occ_dir = render_project_pass(
        folder.path(),
        "  track V1 video\n    clip m gen=mesh@1 at=0f dur=24f\n      set file=\"occ.glb\" height=0.5\n  track V2 video\n    clip d gen=light@1 at=0f dur=24f\n      set kind=directional x=0 y=0 z=1 intensity=1.0\n",
        Pass::Picture,
        Accel::Never,
    );
    let dir_l = pixel(&f_occ_dir, 115, 90);
    let dir_r = pixel(&f_occ_dir, 205, 90);
    assert!(
        dir_l[0].abs_diff(dir_r[0]) <= 1 && dir_l[0] > 100,
        "occlusionTexture must NOT darken direct directional light: left={dir_l:?}, right={dir_r:?}"
    );
}

#[test]
fn gltf_alpha_mode_mask_and_blend() {
    use gauge_compose::Accel;

    let folder = tempfile::tempdir().expect("tempdir");
    // 1. alphaMode=MASK with RGBA baseColorTexture: left transparent (a=40), right opaque (a=230).
    {
        let mut w = Writing::default();
        let (pts, idx) = w.sheet();
        let nrm = w.floats(3, &[0.0, 0.0, 1.0].repeat(4));
        let uv = w.floats(2, &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        let rgba_img = w.view(&png_rgba(8, 8, |x, _| {
            if x < 4 {
                [0, 255, 0, 40]
            } else {
                [0, 255, 0, 230]
            }
        }));
        w.glb(
            folder.path(),
            "mask.glb",
            &format!(
                concat!(
                    "{},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},",
                    "\"indices\":{},\"material\":0}}]}}],",
                    "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":0}}}},",
                    "\"alphaMode\":\"MASK\",\"alphaCutoff\":0.5,\"doubleSided\":true}}],",
                    "\"textures\":[{{\"source\":0,\"sampler\":0}}],",
                    "\"samplers\":[{{\"wrapS\":33071,\"wrapT\":33071}}],",
                    "\"images\":[{{\"bufferView\":{},\"mimeType\":\"image/png\"}}]"
                ),
                SCENE, pts, nrm, uv, idx, rgba_img
            ),
        );
    }
    let mask_scene = concat!(
        "  track V1 video\n",
        "    clip bg gen=solid@1 at=0f dur=24f\n",
        "      set color=#ff0000\n",
        "  track V2 video\n",
        "    clip card gen=mesh@1 at=0f dur=24f\n",
        "      set file=\"mask.glb\" height=0.5\n",
    );
    let f_mask = render_project_pass(folder.path(), mask_scene, Pass::Picture, Accel::Never);
    assert_eq!(
        pixel(&f_mask, 115, 90),
        [255, 0, 0],
        "left half must be cut out"
    );
    assert_eq!(
        pixel(&f_mask, 205, 90),
        [0, 255, 0],
        "right half must stay opaque"
    );
    // Depth guide pass also respects MASK cutout.
    let f_depth = render_project_pass(
        folder.path(),
        "  track V1 video\n    clip card gen=mesh@1 at=0f dur=24f\n      set file=\"mask.glb\" height=0.5\n",
        Pass::Depth,
        Accel::Never,
    );
    assert_eq!(
        pixel(&f_depth, 115, 90),
        [0, 0, 0],
        "masked-out pixel has no depth"
    );
    assert!(
        pixel(&f_depth, 205, 90)[0] > 20,
        "opaque pixel writes depth"
    );

    // 2. alphaMode=MASK with COLOR_0 VEC4 vertex alpha (left a=0.1 cut out, right a=0.9 kept).
    {
        let mut w = Writing::default();
        let (pts, idx) = w.sheet();
        let nrm = w.floats(3, &[0.0, 0.0, 1.0].repeat(4));
        let cols = w.floats(
            4,
            &[
                0.0, 0.0, 1.0, 0.1, // top-left
                0.0, 0.0, 1.0, 0.9, // top-right
                0.0, 0.0, 1.0, 0.9, // bottom-right
                0.0, 0.0, 1.0, 0.1, // bottom-left
            ],
        );
        w.glb(
            folder.path(),
            "mask_va.glb",
            &format!(
                concat!(
                    "{},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"COLOR_0\":{}}},",
                    "\"indices\":{},\"material\":0}}]}}],",
                    "\"materials\":[{{\"alphaMode\":\"MASK\",\"alphaCutoff\":0.5,\"doubleSided\":true}}]"
                ),
                SCENE, pts, nrm, cols, idx
            ),
        );
    }
    let f_va = render_project_pass(
        folder.path(),
        "  track V1 video\n    clip m gen=mesh@1 at=0f dur=24f\n      set file=\"mask_va.glb\" height=0.5\n",
        Pass::Picture,
        Accel::Never,
    );
    assert_eq!(pixel(&f_va, 115, 90), [0, 0, 0]);
    assert!(pixel(&f_va, 205, 90)[2] >= 250);

    // 3. alphaMode=BLEND: front green pane (a=0.5, glTF z=+0.2 -> closer to camera in Gauge!)
    //    declared BEFORE back red pane (a=0.5, glTF z=-0.2) over opaque blue background.
    //    Exact back-to-front Porter-Duff src-over in linear light:
    //      red over blue -> [0.5, 0, 0.5], then green over that -> [0.25, 0.5, 0.25]!
    for (name, front_first) in [("blend_fb.glb", true), ("blend_bf.glb", false)] {
        let mut w = Writing::default();
        let make_quad = |z: f32| [-1.0, 1.0, z, 1.0, 1.0, z, 1.0, 0.0, z, -1.0, 0.0, z];
        let p_front = w.floats(3, &make_quad(0.2));
        let p_back = w.floats(3, &make_quad(-0.2));
        let nrm = w.floats(3, &[0.0, 0.0, 1.0].repeat(4));
        let idx = w.shorts(&[0, 1, 2, 0, 2, 3]);
        let prim_front = format!(
            "{{\"attributes\":{{\"POSITION\":{p_front},\"NORMAL\":{nrm}}},\"indices\":{idx},\"material\":0}}"
        );
        let prim_back = format!(
            "{{\"attributes\":{{\"POSITION\":{p_back},\"NORMAL\":{nrm}}},\"indices\":{idx},\"material\":1}}"
        );
        let prims = if front_first {
            format!("{prim_front},{prim_back}")
        } else {
            format!("{prim_back},{prim_front}")
        };
        w.glb(
            folder.path(),
            name,
            &format!(
                concat!(
                    "{},\"meshes\":[{{\"primitives\":[{}]}}],",
                    "\"materials\":[",
                    "{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[0.0,1.0,0.0,0.5]}},\"alphaMode\":\"BLEND\",\"doubleSided\":true,\"extensions\":{{\"KHR_materials_unlit\":{{}}}}}},",
                    "{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[1.0,0.0,0.0,0.5]}},\"alphaMode\":\"BLEND\",\"doubleSided\":true,\"extensions\":{{\"KHR_materials_unlit\":{{}}}}}}",
                    "]"
                ),
                SCENE, prims
            ),
        );
    }
    let expected = [
        linear_to_srgb(0.25),
        linear_to_srgb(0.5),
        linear_to_srgb(0.25),
    ];
    for name in ["blend_fb.glb", "blend_bf.glb"] {
        let f_blend = render_project_pass(
            folder.path(),
            &format!(
                "  track V1 video\n    clip bg gen=solid@1 at=0f dur=24f\n      set color=#0000ff\n  track V2 video\n    clip glass gen=mesh@1 at=0f dur=24f\n      set file=\"{name}\" height=0.5\n"
            ),
            Pass::Picture,
            Accel::Never,
        );
        let got = pixel(&f_blend, 160, 90);
        assert!(
            (0..3).all(|c| got[c].abs_diff(expected[c]) <= 2),
            "{name}: got {got:?}, expected {expected:?} (order-independent back-to-front BLEND)"
        );
    }
}

#[test]
fn gltf_pbr_maps_and_mask_match_on_gpu() {
    use gauge_compose::Accel;

    if gauge_gpu::shared().is_none() {
        eprintln!("gltf PBR maps on GPU: no GPU here");
        return;
    }
    let folder = tempfile::tempdir().expect("tempdir");
    let mut w = Writing::default();
    let (pts, idx) = w.sheet();
    let nrm = w.floats(3, &[0.0, 0.0, 1.0].repeat(4));
    let uv = w.floats(2, &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
    let base_img = w.view(&png_rgba(16, 16, |x, y| {
        let alpha = if x < 3 { 40 } else { 255 };
        if (x / 4 + y / 4) % 2 == 0 {
            [220, 180, 140, alpha]
        } else {
            [110, 150, 210, alpha]
        }
    }));
    let norm_img = w.view(&png(16, 16, |x, _| {
        if x < 8 {
            [128, 128, 255]
        } else {
            [160, 220, 190]
        }
    }));
    let mr_img = w.view(&png(
        16,
        16,
        |_, y| {
            if y < 8 {
                [0, 200, 0]
            } else {
                [0, 70, 230]
            }
        },
    ));
    let em_img = w.view(&png(16, 16, |x, y| {
        if x >= 12 && y >= 12 {
            [180, 90, 20]
        } else {
            [0, 0, 0]
        }
    }));
    let occ_img = w.view(&png(
        16,
        16,
        |x, _| if x < 8 { [60, 0, 0] } else { [255, 0, 0] },
    ));
    w.glb(
        folder.path(),
        "pbr_all.glb",
        &format!(
            concat!(
                "{},\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},",
                "\"indices\":{},\"material\":0}}]}}],",
                "\"materials\":[{{",
                "\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":0}},\"metallicRoughnessTexture\":{{\"index\":2}}}},",
                "\"normalTexture\":{{\"index\":1,\"scale\":0.9}},",
                "\"emissiveFactor\":[0.8,0.8,0.8],\"emissiveTexture\":{{\"index\":3}},",
                "\"occlusionTexture\":{{\"index\":4,\"strength\":0.75}},",
                "\"alphaMode\":\"MASK\",\"alphaCutoff\":0.5,\"doubleSided\":true",
                "}}],",
                "\"textures\":[{{\"source\":0,\"sampler\":0}},{{\"source\":1,\"sampler\":0}},{{\"source\":2,\"sampler\":0}},{{\"source\":3,\"sampler\":0}},{{\"source\":4,\"sampler\":0}}],",
                "\"samplers\":[{{\"wrapS\":33071,\"wrapT\":33071}}],",
                "\"images\":[",
                "{{\"bufferView\":{},\"mimeType\":\"image/png\"}},",
                "{{\"bufferView\":{},\"mimeType\":\"image/png\"}},",
                "{{\"bufferView\":{},\"mimeType\":\"image/png\"}},",
                "{{\"bufferView\":{},\"mimeType\":\"image/png\"}},",
                "{{\"bufferView\":{},\"mimeType\":\"image/png\"}}",
                "]"
            ),
            SCENE, pts, nrm, uv, idx, base_img, norm_img, mr_img, em_img, occ_img
        ),
    );
    let lights = concat!(
        "  track V2 video\n",
        "    clip sun gen=light@1 at=0f dur=24f\n",
        "      set kind=directional x=-0.4 y=0.7 z=0.6 intensity=1.1\n",
        "  track V3 video\n",
        "    clip amb gen=light@1 at=0f dur=24f\n",
        "      set kind=ambient intensity=0.35\n",
    );
    let at = Rate::FPS_24.time_of(1);
    let gpu = baked(
        folder.path(),
        "pbr_all.glb",
        "rotate_y=20 rotate_x=-15",
        lights,
        Accel::Always,
    );
    assert!(
        gpu.draws_on_gpu(at, 1.0),
        "pbr_all.glb must run on GPU raster_lit_ext"
    );
    let drawn = gpu
        .frame_on_gpu(at, 1.0)
        .expect("pbr_all.glb should not fall back to CPU");
    let cpu = baked(
        folder.path(),
        "pbr_all.glb",
        "rotate_y=20 rotate_x=-15",
        lights,
        Accel::Never,
    )
    .frame(at, 1.0);
    let (mut sum, mut off, mut most) = (0u64, 0u64, 0u8);
    for (a, b) in drawn
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cpu.rgba.as_chunks::<4>().0)
    {
        let worst = (0..4).map(|k| a[k].abs_diff(b[k])).max().unwrap_or(0);
        sum += u64::from(worst);
        off += u64::from(worst > 2);
        most = most.max(worst);
    }
    let pixels = f64::from(cpu.width * cpu.height);
    let mean = sum as f64 / pixels;
    let off_pct = off as f64 / pixels;
    assert!(
        mean <= 0.15 && off_pct <= 0.002 && most <= 6,
        "GPU vs CPU parity failed: mean={mean:.4}, off>2={:.4}%, most={most}",
        off_pct * 100.0
    );
    // Regression: guide passes on `alphaMode=MASK` must fall back cleanly to CPU masked depth
    // rather than drawing unmasked lit RGB via `shade_gbuffer` under `Accel::Always`.
    let body = "  track V1 video\n    clip thing gen=mesh@1 at=0f dur=24f\n      set file=\"pbr_all.glb\" height=0.5\n";
    let d_gpu = render_project_pass(folder.path(), body, Pass::Depth, Accel::Always);
    let d_cpu = render_project_pass(folder.path(), body, Pass::Depth, Accel::Never);
    assert_eq!(
        d_gpu.rgba, d_cpu.rgba,
        "MASK depth guide pass must match CPU"
    );
}

#[test]
fn gvdb_usda_volume_renders_in_compositor_with_mesh_z_occlusion() {
    use gauge_interchange::gvdb::{write_gvdb, GvdbArchive};
    use gauge_interchange::usd::{write_usda, UsdPrim, UsdStage, UsdTransform, UsdVolume};
    use gauge_sim::fluid::{FluidConfig, FluidEmitter, FluidGrid};

    // Simulate a bright hot pyro plume and serialize to lossless `.gvdb` + `def Volume` `.usda`.
    let cfg = FluidConfig {
        dims: [16, 20, 16],
        voxel_size: 0.1,
        origin: [-0.8, 0.0, -0.8],
        pressure_iters: 30,
        ..FluidConfig::default()
    };
    let mut grid = FluidGrid::new(cfg).unwrap();
    let em = FluidEmitter {
        center: [0.0, 0.8, 0.0],
        radius: 0.45,
        density_rate: 8.0,
        temperature: 2400.0,
        fuel_rate: 2.0,
        velocity: [0.0, 0.5, 0.0],
    };
    for _ in 0..8 {
        grid.step(std::slice::from_ref(&em), 1.0 / 30.0);
    }
    let (rho, temp) = grid.extract_sparse_volumes(1e-3);
    let (lo, hi) = rho.world_bounds();

    let dir = tempfile::tempdir().unwrap();
    let mut archive = GvdbArchive::new();
    archive.insert("density", rho);
    archive.insert("temperature", temp);
    std::fs::write(dir.path().join("plume.gvdb"), write_gvdb(&archive).unwrap()).unwrap();

    let mut stage = UsdStage::new("World");
    stage.children.push(UsdPrim::Volume(UsdVolume {
        name: "PyroPlume".to_owned(),
        file_path: "plume.gvdb".to_owned(),
        file_path_time_samples: Vec::new(),
        grid_name: "density".to_owned(),
        voxel_size: 0.1,
        extent: [
            [lo[0] as f64, lo[1] as f64, lo[2] as f64],
            [hi[0] as f64, hi[1] as f64, hi[2] as f64],
        ],
        transform: UsdTransform::Identity,
    }));
    std::fs::write(dir.path().join("plume.usda"), write_usda(&stage)).unwrap();

    // 1. Volume alone rendered through `gauge-compose`'s real 3D camera and lights.
    let solo = concat!(
        "  track V1 video\n",
        "    clip vol gen=mesh@1 at=0f dur=24f\n",
        "      set file=\"plume.usda\" height=0.8 z=0.0\n",
        "  track V2 video\n",
        "    clip sun gen=light@1 at=0f dur=24f\n",
        "      set kind=directional x=-0.4 y=0.6 z=0.6 intensity=1.2\n",
    );
    let vol_only = render_project_pass(dir.path(), solo, Pass::Picture, Accel::Never);
    let bright_solo = vol_only
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[0] > 20 || p[1] > 20 || p[2] > 20)
        .count();
    assert!(
        bright_solo > 100,
        "volume must render visibly inside gauge-compose 3D scene: bright_px={bright_solo}"
    );

    // 2. Place a solid blue box IN FRONT of the volume (z=-0.5) vs BEHIND it (z=0.5):
    //    the real Z-buffer must occlude the fire/smoke behind the front box while letting the
    //    warm plume shine in front of the rear box!
    let front_box = format!(
        "{solo}  track V3 video\n    clip blocker gen=mesh@1 at=0f dur=24f\n      set kind=box width=0.5 height=0.5 length=0.1 z=-0.5 color=#0020ff\n"
    );
    let back_box = format!(
        "{solo}  track V3 video\n    clip blocker gen=mesh@1 at=0f dur=24f\n      set kind=box width=0.5 height=0.5 length=0.1 z=0.5 color=#0020ff\n"
    );
    let front_img = render_project_pass(dir.path(), &front_box, Pass::Picture, Accel::Never);
    let back_img = render_project_pass(dir.path(), &back_box, Pass::Picture, Accel::Never);
    let center_front = pixel(&front_img, front_img.width / 2, front_img.height / 2);
    let center_back = pixel(&back_img, back_img.width / 2, back_img.height / 2);
    assert!(
        center_front[2] > center_front[0] + 30,
        "front blue box must Z-occlude the volume at center: front={center_front:?}"
    );
    assert!(
        center_back[0] > center_front[0] + 20,
        "volume in front of rear box must add warm fire/smoke radiance: front={center_front:?}, back={center_back:?}"
    );

    // 3. When a GPU is available, verify GPU sparse volume raymarcher matches CPU reference.
    if gauge_gpu::shared().is_some() {
        let gpu_solo = render_project_pass(dir.path(), solo, Pass::Picture, Accel::Always);
        assert_eq!(gpu_solo.rgba.len(), vol_only.rgba.len());
        let mut sum_diff = 0u64;
        let mut most = 0u8;
        for (&a, &b) in gpu_solo.rgba.iter().zip(&vol_only.rgba) {
            let d = a.abs_diff(b);
            sum_diff += u64::from(d);
            most = most.max(d);
        }
        let mean = sum_diff as f64 / gpu_solo.rgba.len().max(1) as f64;
        assert!(
            mean < 1.5 && most <= 8,
            "GPU sparse volume raymarcher diverged from CPU reference: mean={mean:.3} max={most}"
        );
    }
}

#[test]
fn cloth_contact_ipc_drapes_in_compositor_timeline() {
    let body = concat!(
        "  track V1 video\n",
        "    clip ball gen=mesh@1 at=0f dur=48f\n",
        "      set kind=sphere width=0.24 height=0.24 length=0.24 y=0.05 z=0.3 physics=static color=#4060cc\n",
        "  track V2 video\n",
        "    clip silk gen=mesh@1 at=0f dur=48f\n",
        "      set kind=grid width=0.5 height=0.5 y=-0.15 z=0.3 rotate_x=90 physics=cloth cloth_pin=none cloth_contact=ipc stretch=10 bending=0.002 linear_drag=0.4 color=#e85040\n",
        "  track V3 video\n",
        "    clip sun gen=light@1 at=0f dur=48f\n",
        "      set kind=directional x=-0.3 y=0.7 z=0.5 intensity=1.0\n",
    );
    let project = parse_document(
        &format!(
            "gauge 1\nproject name=\"ipc_cloth\"\nsequence s1 rate=24 size=320x180 audio=48000\n{body}"
        ),
        Catalog::builtin(),
    )
    .unwrap()
    .project;
    let readings = gauge_compose::sequence_cloth_readings(
        &project,
        Catalog::builtin(),
        None,
        "silk",
        &[Rate::FPS_24.time_of(0), Rate::FPS_24.time_of(18)],
    )
    .unwrap()
    .expect("silk is simulated with cloth_contact=ipc");
    assert_eq!(readings[1].obstacles, 1);
    assert!(
        readings[1].max[1] > readings[0].max[1] + 0.05,
        "cloth_contact=ipc sheet must drape downward under gravity: r0={:?}, r18={:?}",
        readings[0],
        readings[1]
    );
    // Ball sits at y = 0.05 with radius 0.12 (top at y = -0.07, +Y down); IPC barrier must keep
    // the sheet's top strictly above the ball's top!
    assert!(
        readings[1].min[1] < 0.05 - 0.12,
        "cloth_contact=ipc must support the sheet above the ball top (y=-0.07): {:?}",
        readings[1]
    );

    let comp = compositor(body, Pass::Picture);
    let f0 = comp.frame(Rate::FPS_24.time_of(0), 1.0);
    let f18 = comp.frame(Rate::FPS_24.time_of(18), 1.0);
    let diff = f0
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(f18.rgba.as_chunks::<4>().0)
        .filter(|(a, b)| a[0].abs_diff(b[0]) > 15 || a[1].abs_diff(b[1]) > 15)
        .count();
    assert!(
        diff > 40,
        "cloth_contact=ipc cloth must visibly animate in compositor: diff_px={diff}"
    );
}
