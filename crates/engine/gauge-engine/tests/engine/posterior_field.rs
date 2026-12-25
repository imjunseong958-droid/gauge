//! What a held-out Posterior v2 file says of how well a pixel is known
//! (`gauge_render::gpb2::pack`: `precision`, `anisotropy`) is what the texture projection
//! (`gauge_world::projection::project_multiframe_uv`) says of the same surface point seen by the
//! same cameras: a model is trained on the numbers it is served.

use gauge_compose::Accel;
use gauge_engine::analysis::projection::{
    project_multiframe_uv, FrameObservation, ProjectionConfig, ProjectionMeshRef, WorldCameraKey,
};
use gauge_engine::render::gpb2::{pack, Anchors, HoldoutOptions, PackOptions, PacketOptions};
use gauge_generate_api::gpb2::{verify_cross_time_holdout, Container, Gpb2Manifest, Kind};
use gauge_lang::parse_document;
use gauge_model::Catalog;

const WIDTH: usize = 64;
const HEIGHT: usize = 36;
const ASPECT: f64 = WIDTH as f64 / HEIGHT as f64;

/// The camera of frames 0 and 1, which faces the box's front head on.
const AHEAD: WorldCameraKey = WorldCameraKey {
    x: 0.0,
    y: 0.0,
    z: 0.0,
    pan: 0.0,
    tilt: 0.0,
    roll: 0.0,
    fov: 40.0,
};

/// The camera of frame 2, far to the right and turned back to the box.
const ASIDE: WorldCameraKey = WorldCameraKey {
    x: 1.1,
    pan: -50.0,
    ..AHEAD
};

#[test]
fn a_held_out_pixel_is_known_as_the_projection_knows_its_surface_point() {
    // Frame 1 of a box seen head on, held out and observed from frame 0, through the same
    // camera, and from frame 2, through one that sees its front at a grazing angle.
    let text = format!(
        concat!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size={}x{} audio=48000\n",
            "  track V1 video\n    clip cg gen=mesh@1 at=0f dur=3f\n",
            "      set kind=box width=0.9 height=0.6 length=0.2 z=0.5 color=#cc7733\n",
            "  track V2 video\n    clip fill gen=light@1 at=0f dur=3f\n      set kind=ambient intensity=0.8\n",
            "  track V3 video\n    clip ahead gen=camera@1 at=0f dur=2f\n      set fov={}\n",
            "    clip aside gen=camera@1 at=2f dur=1f\n      set fov={} x={} pan={}\n",
        ),
        WIDTH, HEIGHT, AHEAD.fov, ASIDE.fov, ASIDE.x, ASIDE.pan
    );
    let project = parse_document(&text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    let folder = tempfile::tempdir().expect("a folder");
    let out = folder.path().join("held.gpb2");
    let options = PackOptions {
        target: None,
        packets: PacketOptions {
            accel: Accel::Never,
            ..PacketOptions::default()
        },
        frames: Some(0..3),
        holdout: Some(HoldoutOptions {
            anchors: Anchors::Frames(vec![0, 2]),
            nearest: 2,
            ..HoldoutOptions::default()
        }),
    };
    pack(&project, Catalog::builtin(), &options, &out).expect("packs");
    let bytes = std::fs::read(&out).expect("the file");
    let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
    verify_cross_time_holdout(&file).expect("it holds to its holdout");
    let manifest: Gpb2Manifest = file.manifest_as().expect("a manifest");

    // The two say the same cameras: the file's eye of each frame is the projection's.
    let (ahead, aside) = (AHEAD.to_gauge_camera(ASPECT), ASIDE.to_gauge_camera(ASPECT));
    for (frame, camera) in [(0, &ahead), (1, &ahead), (2, &aside)] {
        let eye = manifest.stream_c[frame]
            .camera
            .world_from_camera
            .translation_m;
        for axis in 0..3 {
            assert!((eye[axis] - camera.eye[axis]).abs() < 1e-9, "frame {frame}");
        }
    }

    let pixels = WIDTH * HEIGHT;
    let float = |name: &str, at: usize| file.tensor(name).expect(name).float(at).expect(name);
    let count = |pixel: usize| {
        file.tensor("obs_count")
            .expect("obs_count")
            .integer(pixels + pixel)
            .expect("a count")
    };
    let point = |pixel: usize| -> [f64; 3] {
        std::array::from_fn(|axis| f64::from(float("world_xyz", (pixels + pixel) * 3 + axis)))
    };
    // The front is a plane across the camera's way: every point frame 1 sees is as far ahead.
    let seen: Vec<usize> = (0..pixels).filter(|pixel| count(*pixel) == 2).collect();
    assert!(seen.len() > 200, "{}", seen.len());
    let depth = point(seen[0])[2] - ahead.eye[2];
    for pixel in &seen {
        assert!((point(*pixel)[2] - ahead.eye[2] - depth).abs() < 1e-5);
    }

    // The same plane as the projection has a surface: all of it frame 1's camera sees, its
    // texture two texels a pixel of frame 1, so that a texel's middle is where a pixel's
    // subsample is (a quarter or three quarters of the way across it).
    let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
    let positions = corners.map(|(u, v)| AHEAD.unproject_pixel(u, v, depth, ASPECT));
    let uvs = corners.map(|(u, v)| [u as f32, v as f32]);
    let observation = |camera: WorldCameraKey| FrameObservation {
        width: WIDTH as u32,
        height: HEIGHT as u32,
        rgb_u8: vec![128; pixels * 3],
        camera,
        object_pose: None,
        valid_mask: None,
        deformed_positions: None,
    };
    let (texels_across, texels_down) = (2 * WIDTH, 2 * HEIGHT);
    let projected = project_multiframe_uv(
        ProjectionMeshRef {
            positions: &positions,
            normals: None,
            uvs: &uvs,
            triangles: &[[0, 1, 2], [0, 2, 3]],
        },
        &[observation(AHEAD), observation(ASIDE)],
        texels_across as u32,
        texels_down as u32,
        &ProjectionConfig {
            fit_specular: false,
            ..ProjectionConfig::default()
        },
    )
    .expect("projects");
    let field = projected.epistemic_field();
    let metric = field.anisotropy.expect("a metric");

    let near = |a: f64, b: f64, within: f64| (a - b).abs() <= within * a.abs().max(b.abs());
    let mut lopsided = 0;
    for pixel in &seen {
        // The texel whose middle is the point the pixel stands for.
        let (u, v, _) = AHEAD
            .project_world(point(*pixel), ASPECT)
            .expect("ahead of the camera");
        let (across, down) = (u * texels_across as f64, v * texels_down as f64);
        let (column, row) = (across.floor(), down.floor());
        assert!(
            (across - column - 0.5).abs() < 0.01 && (down - row - 0.5).abs() < 0.01,
            "({across}, {down})"
        );
        let texel = row as usize * texels_across + column as usize;
        assert_eq!(field.observation_count[texel], 2);
        let at = pixels + pixel;
        let precision = f64::from(float("precision", at));
        assert!(
            near(precision, f64::from(field.precision[texel]), 1e-4),
            "pixel {pixel}: {precision} and {}",
            field.precision[texel]
        );
        // A texel is half a pixel across and half down: per pixel, the metric is four times
        // what it is per texel. The file's is a half, good to one part in 2048.
        let said: [f64; 3] = std::array::from_fn(|k| f64::from(float("anisotropy", at * 3 + k)));
        for k in 0..3 {
            let per_pixel = 4.0 * f64::from(metric[texel][k]);
            assert!(
                (said[k] - per_pixel).abs() <= 2e-3 * said[0].max(said[2]),
                "pixel {pixel}: {said:?} and four times {:?}",
                metric[texel]
            );
        }
        lopsided += usize::from(said[0] < 0.98 * said[2] && said[2] < precision);
    }
    // The grazing camera is in it, for the little it weighs: the front was sampled less finely
    // across than down, and less finely each way than by the head-on camera alone.
    assert_eq!(lopsided, seen.len());
}
