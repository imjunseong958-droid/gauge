//! Light by way of other surfaces: from mesh to mesh (a light of `kind=bounce`), and inside one (a
//! mesh's `subsurface`).

use gauge_compose::{Accel, ComposeOptions, Compositor, LinearFrame, ReferenceQuality};
use gauge_geom::vdb::SparseVolume;
use gauge_interchange::gvdb::{write_gvdb, GvdbArchive};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Rate};

const SIZE: (usize, usize) = (160, 90);

fn compositor(body: &str) -> Compositor {
    let (w, h) = SIZE;
    let text = format!(
        "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size={w}x{h} audio=48000\n{body}"
    );
    let project = parse_document(&text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    let options = ComposeOptions {
        accel: Accel::Never,
        ..ComposeOptions::default()
    };
    Compositor::new(&project, Catalog::builtin(), &options).expect("composes")
}

fn light(body: &str) -> LinearFrame {
    compositor(body).scene_radiance(Rate::FPS_24.time_of(3), 1.0)
}

/// A clip of generator `fx` alone on a track.
fn clip(id: &str, fx: &str, set: &str) -> String {
    format!("  track T{id} video\n    clip {id} gen={fx}@1 at=0f dur=24f\n      set {set}\n")
}

const BOUNCE: &str = "kind=bounce";

/// A room open to the camera, red on the left and green on the right, a box in it, and a lamp
/// under its ceiling.
fn room(more: &str) -> String {
    let wall = |id: &str, set: &str| clip(id, "mesh", &format!("kind=box roughness=1 {set}"));
    [
        wall(
            "floor",
            "width=1.2 height=0.05 length=1 y=0.45 color=#cccccc",
        ),
        wall(
            "ceiling",
            "width=1.2 height=0.05 length=1 y=-0.45 color=#cccccc",
        ),
        wall(
            "back",
            "width=1.2 height=0.95 length=0.05 z=0.5 color=#cccccc",
        ),
        wall(
            "left",
            "width=0.05 height=0.95 length=1 x=-0.32 color=#cc2222",
        ),
        wall(
            "right",
            "width=0.05 height=0.95 length=1 x=0.32 color=#22cc22",
        ),
        wall(
            "block",
            "width=0.25 height=0.35 length=0.25 y=0.24 x=0.06 z=0.1 rotate_y=25 color=#cccccc",
        ),
        clip("lamp", "light", "kind=point y=-0.35 z=0 shadow=1 size=0.1"),
        more.to_owned(),
    ]
    .concat()
}

fn at(frame: &LinearFrame, x: usize, y: usize) -> [f32; 3] {
    let from = (y * SIZE.0 + x) * 3;
    [frame.rgb[from], frame.rgb[from + 1], frame.rgb[from + 2]]
}

#[test]
fn walls_color_what_stands_by_them_and_fill_its_shadow() {
    let without = light(&room(""));
    let with = light(&room(&clip("gi", "light", BOUNCE)));
    // The front of the block faces away from the lamp.
    let block = (78, 65);
    assert!(at(&without, block.0, block.1)[0] < 0.01);
    assert!(at(&with, block.0, block.1)
        .iter()
        .all(|light| *light > 0.02));
    // The back wall by the red one, and by the green one.
    let (red, green) = (at(&with, 45, 45), at(&with, 114, 45));
    assert!(red[0] > 1.1 * red[1], "{red:?}");
    assert!(green[1] > 1.1 * green[0], "{green:?}");
    // Light only comes to a place with it.
    for (with, without) in with.rgb.iter().zip(&without.rgb) {
        assert!(*with >= without - 1e-4, "{with} under {without}");
    }
}

#[test]
fn a_ball_alone_is_lit_from_all_around_as_it_was() {
    // Nothing is in the way of any of it, and nothing sends the ball light.
    let ball = clip(
        "ball",
        "mesh",
        "kind=sphere width=0.6 height=0.6 length=0.6 color=#bbbbbb",
    );
    let sky = clip("sky", "light", "kind=ambient intensity=0.8");
    let without = light(&[ball.as_str(), &sky].concat());
    let with = light(&[ball.as_str(), &sky, &clip("gi", "light", BOUNCE)].concat());
    for (a, b) in with.rgb.iter().zip(&without.rgb) {
        assert!((a - b).abs() < 0.02 * b.max(0.05), "{a} for {b}");
    }
}

#[test]
fn a_room_keeps_out_what_is_all_around_as_much_as_the_light_says() {
    let lit = |gi: &str| {
        let sky = clip("sky", "light", "kind=ambient");
        light(&room(&(sky + gi)).replace("kind=point", "kind=point intensity=0"))
    };
    let corner = |frame: &LinearFrame| at(frame, 48, 70)[1];
    let none = corner(&lit(""));
    let all = corner(&lit(&clip("gi", "light", BOUNCE)));
    let half = corner(&lit(&clip("gi", "light", "kind=bounce intensity=0.5")));
    assert!(all < 0.8 * none, "{all} of {none}");
    assert!(
        (half - (all + none) / 2.0).abs() < 1e-3,
        "{half} between {all} and {none}"
    );
}

#[test]
fn light_goes_round_a_mesh_it_goes_into() {
    let lit = |set: &str| {
        let ball = format!("kind=sphere width=0.8 height=0.8 length=0.8 color=#ffffff {set}");
        let sun = clip("sun", "light", "kind=directional x=1 y=0 z=0");
        light(&(clip("ball", "mesh", &ball) + &sun))
    };
    let (hard, soft) = (lit(""), lit("subsurface=0.12 subsurface_color=#ff4020"));
    // Just past where the light ends, on the dark side.
    let (dark, glows) = (at(&hard, 84, 45), at(&soft, 84, 45));
    assert!(dark[0] < 0.01, "{dark:?}");
    assert!(glows[0] > 0.03 && glows[0] > 2.0 * glows[2], "{glows:?}");
    // And the side that is lit gives it up.
    assert!(at(&soft, 52, 45)[0] < at(&hard, 52, 45)[0]);
}

#[test]
fn the_parts_of_the_light_add_up_to_it() {
    let sky = clip("sky", "light", "kind=ambient intensity=0.3 color=#88aaff");
    let gi = clip("gi", "light", BOUNCE);
    let body = room(&(sky + &gi)).replace("roughness=1", "roughness=0.4 subsurface=0.02");
    let compositor = compositor(&body);
    assert!(compositor.has_indirect_light());
    let at = Rate::FPS_24.time_of(3);
    let whole = compositor.scene_radiance(at, 1.0);
    let parts = compositor.scene_radiance_parts(at, 1.0);
    let beside = [
        &parts.indirect_diffuse,
        &parts.indirect_specular,
        &parts.volume,
        &parts.subsurface,
    ];
    assert_eq!(parts.direct.alpha, whole.alpha);
    for (index, light) in whole.rgb.iter().enumerate() {
        let sum = parts.direct.rgb[index] + beside.iter().map(|part| part[index]).sum::<f32>();
        assert!(
            (sum - light).abs() < 1e-4 * light.max(1.0),
            "{sum} for {light}"
        );
    }
    let is_some = |part: &[f32]| part.iter().any(|light| *light > 0.01);
    assert!(is_some(&parts.direct.rgb) && is_some(&parts.indirect_specular));
    assert!(is_some(&parts.subsurface) && !is_some(&parts.volume));

    // Without inside light, what is sent on is spread by the surface itself.
    let matt = room(&gi);
    let matt = self::compositor(&matt).scene_radiance_parts(at, 1.0);
    assert!(is_some(&matt.indirect_diffuse) && !is_some(&matt.subsurface));
    assert!(!self::compositor(&room("")).has_indirect_light());
}

#[test]
fn the_parts_say_what_the_surfaces_are() {
    let gi = clip("gi", "light", BOUNCE);
    let shown = |body: &str| {
        let parts = compositor(body).scene_radiance_parts(Rate::FPS_24.time_of(3), 1.0);
        (parts.direct.alpha, parts.albedo, parts.pbr)
    };
    let near = |is: &[f32], should: &[f32]| {
        assert!(
            is.iter().zip(should).all(|(a, b)| (a - b).abs() < 1e-4),
            "{is:?} for {should:?}"
        );
    };
    let color = |srgb: u8| linear(f32::from(srgb) / 255.0);
    // The red wall, and the back one, whatever light is on them.
    let (_, albedo, pbr) = shown(&room(&gi));
    for (x, srgb) in [(41, [0xcc, 0x22, 0x22]), (70, [0xcc; 3])] {
        let pixel = 45 * SIZE.0 + x;
        near(&albedo[pixel * 3..][..3], &srgb.map(color));
        near(&pbr[pixel * 4..][..4], &[1.0, 0.0, 1.0, 0.0]);
    }

    // One ball, over nothing: light over its albedo is what came to it to its very edge, where
    // what it is made of is said of it alone.
    let ball = |set: &str| {
        let ball = "kind=sphere width=0.6 height=0.6 length=0.6 color=#bbbbbb";
        shown(&(clip("ball", "mesh", &format!("{ball} {set}")) + &gi))
    };
    let (alpha, albedo, pbr) = ball("roughness=0.4 metallic=0.25 emissive=2");
    let own = color(0xbb);
    let mut edge = 0;
    for (index, alpha) in alpha.iter().enumerate() {
        near(&albedo[index * 3..][..3], &[own * 0.75 * alpha; 3]);
        let pbr = &pbr[index * 4..][..4];
        match *alpha > 0.0 {
            true => near(pbr, &[0.4, 0.25, 1.0, own * 2.0]),
            false => assert!(pbr.iter().all(|value| value.is_nan())),
        }
        edge += u32::from(*alpha > 0.0 && *alpha < 1.0);
    }
    assert!(edge > 50, "{edge}");
}

/// `srgb`, a display's number, as light.
fn linear(srgb: f32) -> f32 {
    match srgb <= 0.04045 {
        true => srgb / 12.92,
        false => ((srgb + 0.055) / 1.055).powf(2.4),
    }
}

#[test]
fn a_wall_keeps_the_light_of_one_side_from_the_smoke_of_the_other() {
    let dims = [24; 3];
    let smoke =
        SparseVolume::from_dense(dims, 0.05, [-0.6; 3], &vec![0.6; 24 * 24 * 24], 0.0, 1e-3);
    let mut archive = GvdbArchive::new();
    archive.insert("density", smoke);
    let dir = tempfile::tempdir().expect("a folder");
    let path = dir.path().join("smoke.gvdb");
    std::fs::write(&path, write_gvdb(&archive).expect("a volume")).expect("written");
    let file = path.display().to_string().replace('\\', "/");
    let lit = |gi: &str| {
        light(
            &[
                clip("smoke", "mesh", &format!("file=\"{file}\" height=0.8")),
                // Seen edge on.
                clip(
                    "wall",
                    "mesh",
                    "kind=box width=0.01 height=2 length=2 color=#000000",
                ),
                clip("sun", "light", "kind=directional x=1 y=0 z=0 shadow=1"),
                gi.to_owned(),
            ]
            .concat(),
        )
    };
    // Light goes from the left to the right.
    let by_light = |gi: &str| {
        let frame = lit(gi);
        (at(&frame, 60, 45)[1], at(&frame, 100, 45)[1])
    };
    let ((near, leaks), (kept, dark)) = (by_light(""), by_light(&clip("gi", "light", BOUNCE)));
    assert!(leaks > 0.2 * near, "{leaks} by {near}");
    assert!(dark < 0.05 * kept, "{dark} by {kept}");
    assert!(kept > 0.5 * near, "{kept} for {near}");
}

#[test]
fn the_reference_is_what_the_probes_come_near() {
    let at = Rate::FPS_24.time_of(3);
    let quality = ReferenceQuality {
        across: 2,
        paths: 32,
    };
    let room = compositor(&room(&clip("gi", "light", BOUNCE)));
    let (quick, reference) = (
        room.scene_radiance(at, 0.5),
        room.scene_radiance_reference(at, 0.5, quality),
    );
    assert_eq!(
        (reference.width, reference.height),
        (quick.width, quick.height)
    );
    let mean = |frame: &LinearFrame| frame.rgb.iter().sum::<f32>() / frame.rgb.len() as f32;
    let (near, truth) = (mean(&quick), mean(&reference));
    assert!((near - truth).abs() < 0.15 * truth, "{near} for {truth}");
    assert_ne!(quick.rgb, reference.rgb);
    assert_eq!(
        reference.rgb,
        room.scene_radiance_reference(at, 0.5, quality).rgb
    );
}

#[test]
fn the_reference_of_a_scene_without_bounced_light_differs_at_its_edges_alone() {
    let quality = ReferenceQuality::default();
    let ball = clip("ball", "mesh", "kind=box width=0.6 height=0.4 length=0.2");
    let sky = clip("sky", "light", "kind=ambient intensity=0.8");
    let ball = compositor(&[ball, sky].concat());
    let at = Rate::FPS_24.time_of(3);
    let (quick, fine) = (
        ball.scene_radiance(at, 1.0),
        ball.scene_radiance_reference(at, 1.0, quality),
    );
    for (pixel, alpha) in quick.alpha.iter().enumerate() {
        if *alpha == 1.0 && fine.alpha[pixel] == 1.0 {
            let (a, b) = (quick.rgb[pixel * 3], fine.rgb[pixel * 3]);
            assert!((a - b).abs() < 0.01 * a.max(0.05), "{b} for {a}");
        }
    }
}
