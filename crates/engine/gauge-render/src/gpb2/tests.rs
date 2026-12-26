use super::*;
use gauge_generate_api::gpb2::{split, verify_cross_time_holdout, Container, FrameEncoder};
use gauge_generate_api::posterior::{f16_from_f32, f32_from_f16};
use gauge_model::Rate;

/// A room around a box and a ball that moves, lit, seen by a camera that moves and then by
/// another: a cut at frame 3. `more` adds tracks.
fn scene(more: &str) -> Project {
    scene_after("", more)
}

/// [`scene`], with the tracks of `first` before all of its own.
fn scene_after(first: &str, more: &str) -> Project {
    scene_saying("", first, more)
}

fn open_stage_usda_path() -> String {
    static PATH: std::sync::OnceLock<(tempfile::TempDir, String)> = std::sync::OnceLock::new();
    PATH.get_or_init(|| {
        let dir = tempfile::tempdir().expect("tempdir for open stage usda");
        let path = dir.path().join("stage_shell.usda");
        // 5-face open-front quad enclosure (4 x 2.5 x 4, Y-up, open on +Z facing camera after
        // Gauge's X-180 glTF/USD frame conversion) — exercises native `.usda` loading in gpb2.
        let usda = r#"#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
)

def Xform "World"
{
    def Mesh "StageShell"
    {
        int[] faceVertexCounts = [4, 4, 4, 4, 4]
        int[] faceVertexIndices = [
            0, 3, 2, 1,
            0, 4, 7, 3,
            1, 2, 6, 5,
            0, 1, 5, 4,
            3, 7, 6, 2
        ]
        point3f[] points = [
            (-2.0, -1.25, -2.0),
            (2.0, -1.25, -2.0),
            (2.0, 1.25, -2.0),
            (-2.0, 1.25, -2.0),
            (-2.0, -1.25, 2.0),
            (2.0, -1.25, 2.0),
            (2.0, 1.25, 2.0),
            (-2.0, 1.25, 2.0)
        ]
        uniform token subdivisionScheme = "none"
    }
}
"#;
        std::fs::write(&path, usda).expect("write stage_shell.usda");
        let escaped = path.display().to_string().replace('\\', "/");
        (dir, escaped)
    })
    .1
    .clone()
}

/// [`scene_after`], with `keys` more on its sequence's line.
fn scene_saying(keys: &str, first: &str, more: &str) -> Project {
    let stage_usda = open_stage_usda_path();
    let text = format!(
        concat!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=64x36 audio=48000{}\n",
            "{}",
            "  track V1 video\n    clip room gen=mesh@1 at=0f dur=6f role=shell\n",
            "      set file=\"{}\" height=2.5 z=1.0 color=#8899aa\n",
            "  track V2 video\n    clip crate gen=mesh@1 at=0f dur=6f\n",
            "      set kind=box width=0.4 length=0.4 height=0.4 z=0.4 x=-0.1 color=#cc7733 rotate_y=30\n",
            "  track V3 video\n    clip orb gen=mesh@1 at=0f dur=6f\n",
            "      set kind=sphere width=0.3 length=0.3 height=0.3 y=0.1 color=#44aa66 x={{0f:0.15 5f:0.25}} z={{0f:0.2 5f:0.4}}\n",
            "  track V4 video\n    clip key gen=light@1 at=0f dur=6f\n",
            "      set kind=directional x=1 y=-1 z=0.5 intensity=1.5\n",
            "  track V5 video\n    clip cam1 gen=camera@1 at=0f dur=3f\n",
            "      set x={{0f:-0.05 2f:0.0}} pan={{0f:-4 2f:0}} fov=50\n",
            "    clip cam2 gen=camera@1 at=3f dur=3f\n",
            "      set x={{3f:0.02 5f:0.06}} pan={{3f:2 5f:6}} tilt=-4 fov=50\n",
            "{}"
        ),
        keys, first, stage_usda, more
    );
    gauge_lang::parse_document(&text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
}

fn options(holdout: Option<HoldoutOptions>) -> PackOptions {
    PackOptions {
        target: None,
        packets: PacketOptions {
            accel: Accel::Never,
            ..PacketOptions::default()
        },
        frames: Some(0..6),
        holdout,
    }
}

fn packed(project: &Project, options: &PackOptions) -> (Vec<u8>, PackReport) {
    let folder = tempfile::tempdir().expect("a folder");
    let out = folder.path().join("shot.gpb2");
    let report = pack(project, Catalog::builtin(), options, &out).expect("packs");
    (std::fs::read(&out).expect("the file"), report)
}

/// Frame `k`'s bytes of tensor `name` of `file`.
fn slice<'a>(file: &'a Container<'_>, name: &str, k: usize) -> &'a [u8] {
    let view = file.tensor(name).unwrap_or_else(|| panic!("no `{name}`"));
    let bytes = view.data.expect("bytes");
    let frame = bytes.len() / view.entry.shape[0] as usize;
    &bytes[k * frame..(k + 1) * frame]
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

fn halves(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|half| u16::from_le_bytes(*half))
        .collect()
}

fn is_nan_half(half: u16) -> bool {
    half & 0x7c00 == 0x7c00 && half & 0x03ff != 0
}

#[test]
fn a_packed_frame_holds_the_numbers_the_engine_computed() {
    let project = scene("");
    let (bytes, report) = packed(&project, &options(None));
    let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
    file.verify_hashes()
        .expect("every tensor is the bytes its hash names");
    let manifest: Gpb2Manifest = file.manifest_as().expect("a manifest");
    assert_eq!((manifest.frames, manifest.size), (6, [64, 36]));
    assert_eq!(report.tensors, PLAIN);
    for entry in &file.entries {
        let spec = tensor_spec(&entry.name).expect("a tensor of the catalog");
        assert_eq!(
            (entry.dtype, entry.shape),
            (spec.dtype, [6, 36, 64, spec.channels])
        );
    }
    use Continuity::{Continuous, Cut, Seek};
    let continuity: Vec<Continuity> = manifest
        .stream_c
        .iter()
        .map(|c| c.clock.continuity)
        .collect();
    assert_eq!(
        continuity,
        [Seek, Continuous, Continuous, Cut, Continuous, Continuous]
    );
    assert_eq!(manifest.stream_c[0].clock.shot_id, "cam1");
    assert_eq!(manifest.stream_c[5].clock.shot_id, "cam2");
    let entities = manifest.extra["gauge"]["entities"]
        .as_array()
        .expect("entities")
        .clone();
    let inst_of = |clip: &str| {
        entities
            .iter()
            .find(|entity| entity["clip"] == clip)
            .and_then(|entity| entity["inst_id"].as_u64())
            .unwrap_or_else(|| panic!("`{clip}` is an entity"))
    };
    let room = entities.iter().find(|entity| entity["clip"] == "room");
    assert_eq!(room.expect("the room")["role"], "shell");
    // What the engine computes, asked of it directly.
    let compositor = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .expect("composes");
    let half = |value: f32| f16_from_f32(value);
    let mut covered = 0;
    for (k, follows) in continuity.iter().map(|c| *c == Continuous).enumerate() {
        let at = Rate::FPS_24.time_of(k as i64);
        let aovs = compositor.mesh_aovs(at, 1.0);
        let light = compositor.scene_radiance(at, 1.0);
        let radiance: Vec<u16> = light.rgb.iter().map(|v| half(*v)).collect();
        assert_eq!(halves(slice(&file, "direct_radiance", k)), radiance);
        let depth = words(slice(&file, "depth", k));
        let world = words(slice(&file, "world_xyz", k));
        let rest = words(slice(&file, "canonical_xyz", k));
        let ids = words(slice(&file, "entity_id", k));
        let normals = halves(slice(&file, "normals_cam", k));
        let motion = halves(slice(&file, "motion_bwd", k));
        for y in 0..36 {
            for x in 0..64 {
                let (p, at) = (aovs.pixels.at(x, y), y * 64 + x);
                if p.triangle.is_none() {
                    assert_eq!(f32::from_bits(depth[at]), f32::INFINITY);
                    assert!(f32::from_bits(world[at * 3]).is_nan());
                    assert!(f32::from_bits(rest[at * 3]).is_nan());
                    assert_eq!(ids[at], 0);
                    continue;
                }
                covered += 1;
                assert_eq!(depth[at], p.depth.to_bits(), "depth at {x} {y} of {k}");
                assert_eq!(world[at * 3..at * 3 + 3], p.world.map(f32::to_bits));
                let place = p.canonical.expect("a shape has a rest pose");
                assert_eq!(rest[at * 3..at * 3 + 3], place.map(f32::to_bits));
                assert_eq!(normals[at * 3..at * 3 + 3], p.normal.map(half));
                // The first frame and the cut follow no frame, though the cut has one before it.
                match p.motion.filter(|_| follows) {
                    Some(moved) => assert_eq!(motion[at * 2..at * 2 + 2], moved.map(half)),
                    None => assert!(motion[at * 2..at * 2 + 2].iter().all(|v| is_nan_half(*v))),
                }
                let clip = &aovs.clips[p.entity.expect("a mesh's") as usize];
                assert_eq!(u64::from(ids[at]), inst_of(clip));
            }
        }
    }
    assert!(covered > 6 * 1000, "{covered}");
    assert!(report.f16_infinite.is_empty(), "{:?}", report.f16_infinite);
}

#[test]
fn a_document_with_bounced_light_is_packed_in_the_parts_of_its_light() {
    let project =
        scene("  track gi video\n    clip gi gen=light@1 at=0f dur=6f\n      set kind=bounce\n");
    let (bytes, report) = packed(&project, &options(None));
    let mut names = PLAIN.to_vec();
    names.splice(1..1, BESIDE);
    assert_eq!(report.tensors, names);
    let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
    let whole = compositor_of(&project).scene_radiance(Rate::FPS_24.time_of(2), 1.0);
    let parts: Vec<Vec<u16>> = std::iter::once("direct_radiance")
        .chain(BESIDE[..4].iter().copied())
        .map(|name| halves(slice(&file, name, 2)))
        .collect();
    for (at, light) in whole.rgb.iter().enumerate() {
        let sum: f32 = parts.iter().map(|part| f32_from_f16(part[at])).sum();
        assert!(
            (sum - light).abs() < 2e-3 * light.max(1.0),
            "{sum} for {light}"
        );
    }
    assert!(parts[1].iter().any(|light| f32_from_f16(*light) > 0.01));
    // What the surfaces are, as the engine has it.
    let shown = compositor_of(&project).scene_radiance_parts(Rate::FPS_24.time_of(2), 1.0);
    for (name, values) in ["albedo", "pbr"]
        .into_iter()
        .zip([&shown.albedo, &shown.pbr])
    {
        let held = halves(slice(&file, name, 2));
        assert_eq!(held.len(), values.len());
        for (half, value) in held.iter().zip(values) {
            assert!(*half == f16_from_f32(*value) || (is_nan_half(*half) && value.is_nan()));
        }
        assert!(values.iter().any(|value| *value > 0.1), "{name}");
    }

    // A held-out file shows no part of a target frame's own light.
    let held = HoldoutOptions::default();
    let (_, report) = packed(&project, &options(Some(held)));
    assert!(!report
        .tensors
        .iter()
        .any(|name| BESIDE.contains(&name.as_str())));
}

#[test]
fn a_target_is_drawn_beside_all_a_session_is_sent() {
    let project =
        scene("  track gi video\n    clip gi gen=light@1 at=0f dur=6f\n      set kind=bounce\n");
    let mut asked = options(None);
    asked.frames = Some(0..2);
    let (plain, _) = packed(&project, &asked);
    asked.target = Some(parse_target("across=2,paths=8", "target").expect("a target"));
    let (bytes, report) = packed(&project, &asked);
    let (plain, file) = (
        Container::parse(&plain, Kind::File).expect("a .gpb2 file"),
        Container::parse(&bytes, Kind::File).expect("a .gpb2 file"),
    );
    let (last, before) = report.tensors.split_last().expect("tensors");
    assert_eq!(last, "target_rgb");
    for name in before {
        assert_eq!(slice(&file, name, 1), slice(&plain, name, 1), "{name}");
    }
    let manifest: Gpb2Manifest = file.manifest_as().expect("a manifest");
    assert_eq!(manifest.extra["target"]["paths"], 8);
    let quality = asked.target.unwrap();
    let drawn =
        compositor_of(&project).scene_radiance_reference(Rate::FPS_24.time_of(1), 1.0, quality);
    let halves = halves(slice(&file, "target_rgb", 1));
    for (half, light) in halves.iter().zip(&drawn.rgb) {
        assert!((f32_from_f16(*half) - light).abs() <= 1e-3 * light.max(1.0));
    }

    // A held-out file's target is what was held out.
    asked.holdout = Some(HoldoutOptions::default());
    let folder = tempfile::tempdir().expect("a folder");
    let refused = pack(
        &project,
        Catalog::builtin(),
        &asked,
        &folder.path().join("a.gpb2"),
    );
    assert!(refused.unwrap_err().contains("what was held out"));
    for wrong in ["across=0", "paths=x", "rays=3", "across"] {
        assert!(parse_target(wrong, "--target").is_err(), "{wrong}");
    }
}

/// The entities of a packed file: each clip's `inst_id`.
#[test]
fn a_length_is_in_the_metres_the_document_says_unless_another_is_asked() {
    let one_frame = |metres: Option<f64>| PackOptions {
        target: None,
        packets: PacketOptions {
            accel: Accel::Never,
            metres_per_frame_height: metres,
            ..PacketOptions::default()
        },
        frames: Some(0..1),
        holdout: None,
    };
    // The camera's place, the depth of each pixel, and what the file says a frame height is.
    let lengths = |project: &Project, metres: Option<f64>| {
        let (bytes, _) = packed(project, &one_frame(metres));
        let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
        let manifest: Gpb2Manifest = file.manifest_as().expect("a manifest");
        (
            manifest.stream_c[0].camera.world_from_camera.translation_m,
            slice(&file, "depth", 0).to_vec(),
            manifest.extra["gauge"]["metres_per_frame_height"].clone(),
        )
    };
    let unsaid = scene("");
    let said = scene_saying(" metres=2", "", "");
    let (eye, depth, metres) = lengths(&unsaid, None);
    assert_eq!(metres, 1.0);
    assert!(eye.iter().any(|place| *place != 0.0));

    // Twice a length is the same bits with one more in the exponent, so the document's 2 is
    // told apart from an asked 2 by nothing.
    let (said_eye, said_depth, said_metres) = lengths(&said, None);
    assert_eq!(said_metres, 2.0);
    assert_eq!(said_eye, eye.map(|place| place * 2.0));
    assert_ne!(said_depth, depth);
    assert_eq!(
        (said_eye, said_depth, said_metres),
        lengths(&unsaid, Some(2.0))
    );

    // What is asked is what is told, whatever the document says.
    assert_eq!(lengths(&said, Some(1.0)), (eye, depth, metres));
    let (asked_eye, _, asked_metres) = lengths(&said, Some(4.0));
    assert_eq!(asked_metres, 4.0);
    assert_eq!(asked_eye, eye.map(|place| place * 4.0));
}

fn inst_ids_of(file: &[u8]) -> Vec<(String, u64)> {
    let file = Container::parse(file, Kind::File).expect("a .gpb2 file");
    let manifest: Gpb2Manifest = file.manifest_as().expect("a manifest");
    let mut said: Vec<(String, u64)> = manifest.extra["gauge"]["entities"]
        .as_array()
        .expect("entities")
        .iter()
        .map(|entity| {
            (
                entity["clip"].as_str().expect("a clip").to_owned(),
                entity["inst_id"].as_u64().expect("an inst_id"),
            )
        })
        .collect();
    said.sort();
    said
}

#[test]
fn a_mesh_keeps_its_inst_id_whatever_else_the_document_holds() {
    let (before, _) = packed(&scene(""), &options(None));
    let earlier = concat!(
        "  track V0 video\n    clip early gen=solid@1 at=0f dur=6f\n      set color=#000000 opacity=0\n",
        "  track V00 video\n    clip lamp gen=light@1 at=0f dur=6f\n      set intensity=0\n",
    );
    let (after, _) = packed(&scene_after(earlier, ""), &options(None));
    let ids = inst_ids_of(&before);
    assert_eq!(ids.len(), 3);
    assert_eq!(inst_ids_of(&after), ids);
    assert!(ids.iter().all(|(_, id)| *id != 0));
    // As `entity_id` has them.
    let file = Container::parse(&after, Kind::File).expect("a .gpb2 file");
    let mut found: Vec<u64> = words(slice(&file, "entity_id", 0))
        .into_iter()
        .filter(|id| *id != 0)
        .map(u64::from)
        .collect();
    found.sort_unstable();
    found.dedup();
    assert!(found
        .iter()
        .all(|id| ids.iter().any(|(_, known)| known == id)));
    // One that hashes to what another has is hashed again, and says so.
    let probed = inst_ids(["a", "b", "c"]);
    assert_eq!(probed.len(), 3);
    assert!(probed.values().all(|inst| inst.id != 0 && inst.probes == 0));
}

#[test]
fn frames_past_the_sequence_are_refused() {
    let folder = tempfile::tempdir().expect("a folder");
    let out = folder.path().join("shot.gpb2");
    let past = PackOptions {
        target: None,
        frames: Some(0..7),
        ..options(None)
    };
    let refused = pack(&scene(""), Catalog::builtin(), &past, &out).expect_err("refused");
    assert!(refused.contains("0..6"), "{refused}");
    assert!(!out.exists());
}

/// A paired reference is its frame: where its mask keeps a pixel, the place at rest it says is
/// that frame's `canonical_xyz` to the bit, of the reference's entity, and the one similarity
/// that takes those places to the frame's `world_xyz` takes each of them there; its light is
/// the frame's. Every frame names it by the bytes the file holds.
#[test]
fn a_reference_says_the_places_at_rest_its_frame_says() {
    let project = scene("");
    for (frame, clip, metres) in [(1, "orb", None), (4, "crate", Some(1.7)), (2, "room", None)] {
        let mut asked = options(None);
        asked.packets.metres_per_frame_height = metres;
        asked.packets.refs = vec![
            RefAsk {
                frame: 0,
                clip: "crate".to_owned(),
            },
            RefAsk {
                frame,
                clip: clip.to_owned(),
            },
        ];
        let (bytes, report) = packed(&project, &asked);
        let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
        file.verify_hashes().expect("the bytes its hashes name");
        let manifest: Gpb2Manifest = file.manifest_as().expect("a manifest");
        // The second of the file's two references.
        let about = &manifest.extra["gauge"]["refs"]["held"][1];
        assert_eq!(report.refs[1], *about);
        assert_eq!(
            (&about["frame"], &about["clip"]),
            (&json!(frame), &json!(clip))
        );
        let inst = manifest.extra["gauge"]["entities"]
            .as_array()
            .expect("entities")
            .iter()
            .find(|entity| entity["clip"] == clip)
            .and_then(|entity| entity["inst_id"].as_u64())
            .expect("an entity");
        let (k, pixels) = (frame as usize, 64 * 36);
        let named = &manifest.stream_c[0].paired_refs[1];
        assert_eq!(named.entity_id.map(u64::from), Some(inst));
        assert_eq!(named.size, [64, 36]);
        for stream_c in &manifest.stream_c {
            assert_eq!(stream_c.paired_refs.len(), 2);
            assert_eq!(&stream_c.paired_refs[1], named);
        }
        for (name, said) in [
            ("ref_rgb", Some(&named.ref_rgb)),
            ("ref_canonical_xyz", Some(&named.ref_canonical_xyz)),
            ("ref_mask", named.ref_mask.as_ref()),
        ] {
            let entry = file.tensor(name).expect("held").entry;
            assert_eq!(entry.shape[..3], [2, 36, 64], "`{name}`");
            assert_eq!(Some(&sha256(slice(&file, name, 1))), said, "`{name}`");
        }
        assert_eq!(
            slice(&file, "ref_rgb", 1),
            slice(&file, "direct_radiance", k)
        );
        let mask = slice(&file, "ref_mask", 1);
        let said = words(slice(&file, "ref_canonical_xyz", 1));
        let rest = words(slice(&file, "canonical_xyz", k));
        let world = words(slice(&file, "world_xyz", k));
        let ids = words(slice(&file, "entity_id", k));
        let place = |words: &[u32], at: usize| {
            [0, 1, 2].map(|axis| f64::from(f32::from_bits(words[at * 3 + axis])))
        };
        let kept: Vec<usize> = (0..pixels).filter(|at| mask[*at] == 255).collect();
        assert_eq!(kept.len() as u64, about["pixels"].as_u64().expect("pixels"));
        assert!(kept.len() > 30, "{clip} at {frame}: {}", kept.len());
        for at in 0..pixels {
            if mask[at] == 255 {
                assert_eq!(said[at * 3..at * 3 + 3], rest[at * 3..at * 3 + 3]);
                assert_eq!(u64::from(ids[at]), inst);
            } else {
                assert_eq!(mask[at], 0);
                assert!(place(&said, at).iter().all(|value| value.is_nan()));
            }
        }
        let from: Vec<[f64; 3]> = kept.iter().map(|at| place(&said, *at)).collect();
        let to: Vec<[f64; 3]> = kept.iter().map(|at| place(&world, *at)).collect();
        let fit = Sim3::align_points(&from, &to).expect("a mesh placed by a similarity");
        let off = from
            .iter()
            .zip(&to)
            .map(|(rest, world)| distance(fit.apply_point(*rest), *world))
            .fold(0.0, f64::max);
        // As near as the `f32`s the places are held in say: a hundred-thousandth of their size.
        let size = to
            .iter()
            .flatten()
            .fold(0.0f64, |most, v| most.max(v.abs()));
        assert!(
            off <= 1e-5 * size,
            "{clip} at {frame}: {off} off, of {size}"
        );
        // The gauge: the mesh's box at rest holds every place said, in the file's metres.
        let gauge = &about["gauge"];
        let metres = metres.unwrap_or(1.0);
        assert_eq!(gauge["metres_per_frame_height"], json!(metres));
        for axis in 0..3 {
            let low = gauge["rest_box_m"][0][axis].as_f64().expect("a box");
            let high = gauge["rest_box_m"][1][axis].as_f64().expect("a box");
            assert!(from
                .iter()
                .all(|at| at[axis] >= low - 1e-5 && at[axis] <= high + 1e-5));
        }
    }
}

#[test]
fn a_reference_of_no_mesh_no_frame_or_a_held_out_frame_is_refused() {
    let project = scene(concat!(
        "  track V6 video\n    clip late gen=mesh@1 at=3f dur=3f\n",
        "      set kind=box width=0.2 length=0.2 height=0.2 x=0.3 color=#ffffff\n",
    ));
    let folder = tempfile::tempdir().expect("a folder");
    let out = folder.path().join("shot.gpb2");
    let near = HoldoutOptions {
        anchors: Anchors::Frames(vec![0, 5]),
        ..HoldoutOptions::default()
    };
    for (frame, clip, holdout, why) in [
        (0, "cam1", None, "is no mesh of sequence `s1`"),
        (0, "nobody", None, "is no mesh of sequence `s1`"),
        (6, "orb", None, "frame 6 is not of sequence `s1`"),
        (-1, "orb", None, "frame -1 is not of sequence `s1`"),
        (0, "late", None, "fills no pixel of frame 0"),
        (
            2,
            "orb",
            Some(near.clone()),
            "frame 2 is held out of this file",
        ),
    ] {
        let mut asked = options(holdout);
        asked.packets.refs = vec![RefAsk {
            frame,
            clip: clip.to_owned(),
        }];
        let refused = pack(&project, Catalog::builtin(), &asked, &out).expect_err("refused");
        assert!(refused.contains(why), "{frame}:{clip}: {refused}");
        assert!(!out.exists());
    }
    // An anchor frame is shown as it is, and so may be a reference.
    let mut asked = options(Some(near));
    asked.packets.refs = vec![RefAsk {
        frame: 5,
        clip: "orb".to_owned(),
    }];
    pack(&project, Catalog::builtin(), &asked, &out).expect("packs");
    assert_eq!(
        parse_ref(" 12 : hero ", "--ref"),
        Ok(RefAsk {
            frame: 12,
            clip: "hero".to_owned()
        })
    );
    for said in ["hero", "x:hero", "3:"] {
        let refused = parse_ref(said, "--ref").expect_err("refused");
        assert!(refused.contains("`--ref` is `<frame>:<clip>`"), "{refused}");
    }
}

#[test]
fn a_manifest_longer_than_its_room_moves_the_data_after_it() {
    let project = scene("");
    let (whole, _) = packed(&project, &options(None));
    let folder = tempfile::tempdir().expect("a folder");
    let out = folder.path().join("shot.gpb2");
    let no_room = Limits {
        reserve: 0,
        reserve_per_frame: 0,
        ..LIMITS
    };
    pack_with(&project, Catalog::builtin(), &options(None), &out, no_room).expect("packs");
    let moved = std::fs::read(&out).expect("the file");
    let moved = Container::parse(&moved, Kind::File).expect("a .gpb2 file");
    moved.verify_hashes().expect("hashes");
    let whole = Container::parse(&whole, Kind::File).expect("a .gpb2 file");
    assert!(moved.header.data_offset < whole.header.data_offset);
    assert_eq!(moved.manifest, whole.manifest);
    for entry in &whole.entries {
        assert_eq!(
            moved.tensor(&entry.name).expect("it").data,
            whole.tensor(&entry.name).expect("it").data,
            "`{}`",
            entry.name
        );
    }
}

#[test]
fn a_pack_that_fails_leaves_what_was_there() {
    let folder = tempfile::tempdir().expect("a folder");
    let out = folder.path().join("shot.gpb2");
    let project = scene("");
    let (before, _) = packed(&project, &options(None));
    std::fs::write(&out, &before).expect("written");
    let tiny = Limits {
        max_manifest: 1024,
        ..LIMITS
    };
    let refused = pack_with(&project, Catalog::builtin(), &options(None), &out, tiny)
        .expect_err("too long a manifest");
    assert!(refused.contains("splitting the range"), "{refused}");
    assert_eq!(std::fs::read(&out).expect("it"), before);
    let left: Vec<_> = std::fs::read_dir(folder.path())
        .expect("the folder")
        .map(|entry| entry.expect("an entry").file_name())
        .collect();
    assert_eq!(left, ["shot.gpb2"]);
    // Nor does it write over what is not a .gpb2 file, as a document.
    let document = folder.path().join("project.gauge");
    std::fs::write(&document, b"gauge 1\n").expect("written");
    let refused =
        pack(&project, Catalog::builtin(), &options(None), &document).expect_err("refused");
    assert!(refused.contains("not a .gpb2 file"), "{refused}");
    assert_eq!(std::fs::read(&document).expect("it"), b"gauge 1\n");
}

/// No light a document can say is brighter than a half holds, so the count is of light written
/// as it comes.
#[test]
fn light_a_half_cannot_hold_is_counted() {
    let folder = tempfile::tempdir().expect("a folder");
    let path = folder.path().join("shot.gpb2");
    let mut file = Writing::create(&path, &["direct_radiance"], 1, 0, [2, 1], LIMITS).expect("it");
    let light = [70000.0, 1.0, 2.0, 3.0, 65504.0, -1e6];
    file.frame(&[floats("direct_radiance", &light, [2, 1])])
        .expect("a frame");
    assert_eq!(
        file.f16_infinite(),
        BTreeMap::from([("direct_radiance".to_owned(), 2)])
    );
}

#[test]
fn the_shot_is_the_camera_the_compositor_sees_through() {
    let mixed = scene_after(
        "",
        // On the cameras' own track, the last of the scene's.
        "    transition x1 from=cam1 to=cam2 fx=kernel.transition@1 dur=2f\n",
    );
    let (bytes, _) = packed(&mixed, &options(None));
    let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
    let manifest: Gpb2Manifest = file.manifest_as().expect("a manifest");
    let compositor = Compositor::new(
        &mixed,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .expect("composes");
    let shots: Vec<&str> = manifest
        .stream_c
        .iter()
        .map(|c| c.clock.shot_id.as_str())
        .collect();
    let seen: Vec<String> = (0..6)
        .map(|k| {
            compositor
                .scene_at(Rate::FPS_24.time_of(k), 1.0)
                .camera_clip
                .expect("a camera clip")
        })
        .collect();
    assert_eq!(shots, seen);
    let cut = shots
        .iter()
        .position(|shot| *shot == "cam2")
        .expect("a cut");
    assert!(
        cut < 3,
        "the compositor sees through cam2 from {cut}: {shots:?}"
    );
    assert_eq!(manifest.stream_c[cut].clock.continuity, Continuity::Cut);
}

#[test]
fn a_session_is_sent_a_frame_as_the_file_holds_it() {
    let project = scene("");
    let (bytes, _) = packed(&project, &options(None));
    let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
    let manifest: Gpb2Manifest = file.manifest_as().expect("a manifest");
    let mut packets =
        Packets::new(&project, Catalog::builtin(), &options(None).packets).expect("packets");
    let mut encoder = FrameEncoder::new();
    assert_eq!(manifest.stream_c.len(), 6);
    for (k, stream_c) in manifest.stream_c.iter().enumerate() {
        let request = packets.request(k as i64);
        assert_eq!(&request.stream_c, stream_c, "frame {k}'s Stream C");
        let body = encoder.encode(&[request]).expect("a request frame");
        let sent = split(&body, Kind::Request).expect("a request frame");
        let names: Vec<&str> = sent[0]
            .entries
            .iter()
            .map(|entry| entry.name.as_str())
            .collect();
        assert_eq!(names, PLAIN);
        for tensor in sent[0].tensors() {
            let held = file.tensor(&tensor.entry.name).expect("the file holds it");
            assert_eq!(tensor.entry.dtype, held.entry.dtype);
            assert_eq!(tensor.entry.shape[1..], held.entry.shape[1..]);
            assert_eq!(tensor.entry.shape[0], 1);
            assert_eq!(
                tensor.data.expect("bytes"),
                slice(&file, &tensor.entry.name, k),
                "frame {k}'s `{}`",
                tensor.entry.name
            );
        }
    }
}

/// What a model remembers of a frame is where each surface was in it: read from there by
/// `motion_bwd` it lands on the frame, as the camera moves and as a mesh does.
#[test]
fn the_frame_before_moved_by_its_motion_is_the_frame_but_where_uncovered() {
    let (bytes, _) = packed(&scene(""), &options(None));
    let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
    let floats = |name: &str, k: usize| -> Vec<f32> {
        let bytes = slice(&file, name, k);
        match tensor_spec(name).expect("a tensor of the catalog").dtype {
            Dtype::F16 => halves(bytes).into_iter().map(f32_from_f16).collect(),
            _ => words(bytes).into_iter().map(f32::from_bits).collect(),
        }
    };
    let ids = |k: usize| words(slice(&file, "entity_id", k));
    let orb = inst_ids_of(&bytes)
        .into_iter()
        .find(|(clip, _)| clip == "orb")
        .expect("the orb")
        .1 as u32;
    for k in [0, 3] {
        // The first frame, and the cut: nothing is remembered.
        let ids = ids(k);
        assert!(floats("motion_bwd", k).iter().all(|v| v.is_nan()));
        for (at, share) in floats("disocclusion", k).into_iter().enumerate() {
            assert_eq!(share, f32::from(u8::from(ids[at] != 0)));
        }
    }
    // How far on its mesh what is read is from what is there: moved, and left where it was.
    let (mut moved, mut left, mut read) = ([0.0f64; 2], [0.0f64; 2], [0u32; 2]);
    let mut uncovered = 0;
    for k in [1, 2, 4, 5] {
        let (before, now) = (floats("canonical_xyz", k - 1), floats("canonical_xyz", k));
        let (ids_before, ids_now) = (ids(k - 1), ids(k));
        let (motion, new) = (floats("motion_bwd", k), floats("disocclusion", k));
        for at in (0..64 * 36).filter(|at| ids_now[*at] != 0) {
            assert!((0.0..=1.0).contains(&new[at]));
            // To what halves hold of a motion: a pixel is read a thousandth of one off at most.
            if new[at] > 0.01 {
                uncovered += 1;
                continue;
            }
            let (x, y) = ((at % 64) as f32, (at / 64) as f32);
            let (from_x, from_y) = (x + motion[at * 2], y + motion[at * 2 + 1]);
            let mut place = [0.0f32; 3];
            for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                let (column, row) = (from_x.floor() + dx, from_y.floor() + dy);
                let share = (1.0 - (from_x - column).abs()) * (1.0 - (from_y - row).abs());
                if share > 0.0 {
                    let (column, row) = (column.min(63.0), row.min(35.0));
                    let there = row as usize * 64 + column as usize;
                    let same = ids_before[there] == ids_now[at];
                    assert!(same || share < 0.02, "frame {k} at {x} {y}: {share}");
                    for axis in 0..3 {
                        place[axis] += share * before[there * 3 + axis];
                    }
                }
            }
            let off = |place: &[f32]| {
                let by = |axis: usize| f64::from(place[axis] - now[at * 3 + axis]);
                distance([by(0), by(1), by(2)], [0.0; 3])
            };
            if ids_before[at] == ids_now[at] {
                let of = usize::from(ids_now[at] == orb);
                read[of] += 1;
                moved[of] += off(&place);
                left[of] += off(&before[at * 3..at * 3 + 3]);
            }
        }
    }
    // Nearly all the room, and the middle of the orb, some ten pixels across, are carried over.
    assert!(read[0] > 4 * 2000 && read[1] > 4 * 20, "{read:?}");
    for of in 0..2 {
        assert!(moved[of] < 0.15 * left[of], "{moved:?} {left:?} {read:?}");
    }
    // What the camera turned to, what stands beside the crate and the orb, and their edges.
    assert!((200..1000).contains(&uncovered), "{uncovered}");
}

/// A room seen from within reaches past the camera, where its triangles are far larger than the
/// canvas: what an `f32` cannot hold of them is not motion, or a model's memory of a scene that
/// stands still creeps and blurs.
#[test]
fn what_stands_still_has_no_motion_and_nothing_new() {
    let project = gauge_lang::parse_document(
        concat!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=320x180 audio=48000\n",
            "  track V1 video\n    clip room gen=mesh@1 at=0f dur=2f role=shell\n",
            "      set kind=box width=4 length=5 height=2.5 z=0.5 color=#8899aa\n",
            "  track V2 video\n    clip crate gen=mesh@1 at=0f dur=2f\n",
            "      set kind=box width=0.4 length=0.4 height=0.4 z=0.4 x=-0.1 color=#cc7733\n",
            "  track V3 video\n    clip cam gen=camera@1 at=0f dur=2f\n",
            "      set x=0.05 pan=8 tilt=-4 fov=50\n",
        ),
        Catalog::builtin(),
    )
    .expect("a document")
    .project;
    let (bytes, _) = packed(
        &project,
        &PackOptions {
            frames: Some(0..2),
            ..options(None)
        },
    );
    let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
    let most = |name: &str| {
        let values = halves(slice(&file, name, 1)).into_iter().map(f32_from_f16);
        values.fold(0.0f32, |most, value| most.max(value.abs()))
    };
    let (motion, new) = (most("motion_bwd"), most("disocclusion"));
    assert!(motion < 1e-3 && new < 1e-3, "{motion} pixels, {new}");
}

#[test]
fn a_held_out_frame_observes_nothing_of_itself() {
    let holdout = HoldoutOptions {
        anchors: Anchors::Near(2),
        seed: 7,
        keep_ratio: 0.75,
        patch: 8,
        ..HoldoutOptions::default()
    };
    let options = options(Some(holdout));
    let (bytes, report) = packed(&scene(""), &options);
    let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
    file.verify_hashes().expect("hashes");
    let held = verify_cross_time_holdout(&file).expect("it holds to its holdout");
    assert_eq!(held.targets, 6);
    assert!(held.observed > 2000, "{held:?}");
    assert_eq!(Some(held.observed), report.observed);
    // A pixel is observed exactly where its precision is above 0, and it is finite there; where
    // it is not, hidden or seen by no anchor, it carries nothing of an observation.
    let float = |name: &str, at: usize| file.tensor(name).expect(name).float(at).expect(name);
    let integer = |name: &str, at: usize| file.tensor(name).expect(name).integer(at).expect(name);
    let (mut observed, mut unobserved, mut several) = (0, 0, 0);
    for at in 0..6 * 64 * 36 {
        let precision = float("precision", at);
        let metric: Vec<f32> = (0..3).map(|c| float("anisotropy", at * 3 + c)).collect();
        if integer("obs_source_frame", at) >= 0 {
            observed += 1;
            assert!(precision > 0.0 && precision.is_finite(), "{precision}");
            assert!(integer("obs_count", at) >= 1);
            assert!(metric[0] >= 0.0 && metric[2] >= 0.0 && metric[0] + metric[2] > 0.0);
            // Positive semi-definite, to a half's rounding.
            assert!(
                metric[1] * metric[1] <= metric[0] * metric[2] * 1.01 + 1e-6,
                "{metric:?}"
            );
            several += usize::from(integer("obs_count", at) > 1);
            continue;
        }
        unobserved += 1;
        assert_eq!(precision, 0.0);
        assert_eq!(integer("obs_source_frame", at), -1);
        assert_eq!(integer("obs_count", at), 0);
        assert_eq!(float("footage_alpha", at), 0.0);
        assert_eq!(float("residual", at), 0.0);
        assert_eq!(metric, [0.0; 3]);
        for channel in 0..3 {
            assert_eq!(float("footage_rgb", at * 3 + channel), 0.0);
        }
    }
    assert_eq!(
        (observed, unobserved),
        (held.observed, held.unobserved),
        "every frame is a target"
    );
    assert!(several > 1000, "{several}");
    let manifest: Gpb2Manifest = file.manifest_as().expect("a manifest");
    assert_eq!(
        manifest
            .cross_time_holdout
            .expect("a holdout")
            .observation_version,
        gauge_generate_api::gpb2::HOLDOUT_OBSERVATION_VERSION
    );
    assert_eq!(report.tensors[PLAIN.len()..], HELD_OUT);
    // The same file again, to the byte: the hidden patches are the seed's.
    assert_eq!(packed(&scene(""), &options).0, bytes);
    // Frame 2 drawn otherwise, and no other: a picture over half of all of it, and a light on
    // it alone. Its observations are what they were, bit for bit; what it truly looks like is
    // not.
    let only_two = concat!(
        "  track V8 video\n    clip over gen=solid@1 at=2f dur=1f\n      set color=#ff00ff opacity=0.5\n",
        "  track V9 video\n    clip flash gen=light@1 at=2f dur=1f\n      set intensity=4 x=0.1 y=-0.2 z=0.1\n",
    );
    let (changed, _) = packed(&scene(only_two), &options);
    let changed = Container::parse(&changed, Kind::File).expect("a .gpb2 file");
    verify_cross_time_holdout(&changed).expect("it holds to its holdout");
    let observed = [
        "direct_radiance",
        "footage_rgb",
        "footage_alpha",
        "precision",
        "anisotropy",
        "residual",
        "obs_count",
        "obs_source_frame",
        "exposure_mask",
    ];
    for name in observed {
        assert_eq!(slice(&changed, name, 2), slice(&file, name, 2), "`{name}`");
    }
    assert_ne!(
        slice(&changed, "target_rgb", 2),
        slice(&file, "target_rgb", 2)
    );
    // A surface of an anchor of frame 2 lit otherwise, by a light on frame 1 alone: what frame 2
    // observes of it changes.
    let lit = "  track V8 video\n    clip flash gen=light@1 at=1f dur=1f\n      set intensity=4 x=0.1 y=-0.2 z=0.1\n";
    let (anchor, _) = packed(&scene(lit), &options);
    let anchor = Container::parse(&anchor, Kind::File).expect("a .gpb2 file");
    assert_ne!(
        slice(&anchor, "footage_rgb", 2),
        slice(&file, "footage_rgb", 2)
    );
    // Something flat over an anchor frame, a solid and a title, is no surface's light: no frame
    // observes it, and no frame's light has it.
    let flat = concat!(
        "  track V8 video\n    clip over gen=solid@1 at=1f dur=1f\n      set color=#ff00ff opacity=0.5\n",
        "  track V9 video\n    clip words gen=title@1 at=1f dur=1f\n      set text=\"OVER\" size=0.4\n",
    );
    let (covered, _) = packed(&scene(flat), &options);
    let covered = Container::parse(&covered, Kind::File).expect("a .gpb2 file");
    for k in 0..6 {
        for name in [
            "footage_rgb",
            "direct_radiance",
            "target_rgb",
            "obs_source_frame",
        ] {
            assert_eq!(
                slice(&covered, name, k),
                slice(&file, name, k),
                "`{name}` of {k}"
            );
        }
    }
}

#[test]
fn listed_anchors_observe_the_targets_nearest_them() {
    let holdout = HoldoutOptions {
        anchors: Anchors::Frames(vec![0, 3, 5]),
        nearest: 1,
        seed: 3,
        ..HoldoutOptions::default()
    };
    let (bytes, _) = packed(&scene(""), &options(Some(holdout)));
    let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
    let held = verify_cross_time_holdout(&file).expect("it holds to its holdout");
    assert_eq!(held.targets, 3);
    let manifest: Gpb2Manifest = file.manifest_as().expect("a manifest");
    let targets: Vec<(u32, Vec<u32>)> = manifest
        .cross_time_holdout
        .expect("a holdout")
        .targets
        .into_iter()
        .map(|target| (target.frame, target.anchors))
        .collect();
    assert_eq!(targets, [(1, vec![0]), (2, vec![3]), (4, vec![3])]);
    let roles: Vec<&str> = manifest
        .stream_c
        .iter()
        .map(|c| c.extra["role"].as_str().expect("a role"))
        .collect();
    assert_eq!(
        roles,
        ["anchor", "target", "target", "anchor", "target", "anchor"]
    );
}

/// A box seen against nothing, lit, for 20 frames: `cg` is its clip, and `before` what comes
/// before it on its track.
fn a_box(before: &str, cg: &str) -> Project {
    let text = format!(
        concat!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=64x36 audio=48000\n",
            "  track V1 video\n{}{}",
            "  track V2 video\n    clip key gen=light@1 at=0f dur=20f\n",
            "      set kind=directional x=1 y=-1 z=0.5 intensity=1.5\n",
            "  track V3 video\n    clip cam gen=camera@1 at=0f dur=20f\n      set fov=50\n",
            "  track V4 video\n    clip fill gen=light@1 at=0f dur=20f\n      set kind=ambient intensity=0.3\n",
        ),
        before, cg
    );
    gauge_lang::parse_document(&text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
}

const BOX: &str = "kind=box width=0.4 length=0.4 height=0.4 z=0.4 x=-0.1 color=#cc7733 rotate_y=30";

fn compositor_of(project: &Project) -> Compositor {
    Compositor::new(
        project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
}

/// Every tensor of `a` is `b`'s, frame by frame.
fn same_tensors(a: &[u8], b: &[u8]) {
    let (a, b) = (
        Container::parse(a, Kind::File).expect("a .gpb2 file"),
        Container::parse(b, Kind::File).expect("a .gpb2 file"),
    );
    assert_eq!(a.entries.len(), b.entries.len());
    for entry in &a.entries {
        for k in 0..entry.shape[0] as usize {
            assert_eq!(
                slice(&a, &entry.name, k),
                slice(&b, &entry.name, k),
                "`{}` of frame {k}",
                entry.name
            );
        }
    }
}

/// The scene's light is of the meshes `mesh_aovs` sees, each whole: a transition into one from a
/// picture, or a mesh faded, is not in it, and a pixel a mesh covers is lit and covered.
#[test]
fn the_light_of_a_frame_is_of_the_meshes_its_surfaces_are() {
    let alone = a_box(
        "",
        &format!("    clip cg gen=mesh@1 at=8f dur=12f\n      set {BOX}\n"),
    );
    let into = a_box(
        "    clip plate gen=solid@1 at=0f dur=10f\n      set color=#ff00ff\n",
        &format!(
            "    clip cg gen=mesh@1 at=10f dur=10f\n      set {BOX}\n    transition x1 from=plate to=cg fx=kernel.transition@1 dur=4f\n"
        ),
    );
    let faded = a_box(
        "",
        &format!("    clip cg gen=mesh@1 at=8f dur=12f\n      set {BOX} opacity=0.5\n"),
    );
    let by_itself = compositor_of(&alone);
    for project in [&into, &faded] {
        let compositor = compositor_of(project);
        let mut seen = 0;
        for k in 8..12 {
            let at = Rate::FPS_24.time_of(k);
            let aovs = compositor.mesh_aovs(at, 1.0);
            let light = compositor.scene_radiance(at, 1.0);
            assert!(
                light == by_itself.scene_radiance(at, 1.0),
                "the light of {k}"
            );
            for y in 0..36 {
                for x in 0..64 {
                    let (p, at) = (aovs.pixels.at(x, y), y * 64 + x);
                    // Covered as the surfaces are: a pixel whole where all four of its
                    // subsamples are, and in part at a silhouette.
                    let covered = p.covered.count_ones() as f32 / 4.0;
                    assert_eq!(light.alpha[at], covered, "({x}, {y}) of {k}");
                    if p.entity.is_none() {
                        continue;
                    }
                    seen += 1;
                    assert!(
                        light.rgb[at * 3..at * 3 + 3].iter().any(|v| *v > 0.0),
                        "({x}, {y}) of {k} is black"
                    );
                }
            }
        }
        assert!(seen > 4 * 100, "{seen}");
    }
    // Held out, each frame is what the mesh alone gives.
    let holdout = HoldoutOptions {
        anchors: Anchors::Near(2),
        seed: 5,
        ..HoldoutOptions::default()
    };
    let all = PackOptions {
        target: None,
        frames: Some(0..20),
        ..options(Some(holdout))
    };
    let (alone, _) = packed(&alone, &all);
    for project in [&into, &faded] {
        let (bytes, _) = packed(project, &all);
        same_tensors(&bytes, &alone);
    }
}

/// An anchor frame is observed where its meshes cover a pixel whole, and nowhere else: not
/// where nothing is, nor at a silhouette.
#[test]
fn an_anchor_frame_is_observed_where_a_mesh_covers_it_whole() {
    let project = a_box(
        "",
        &format!("    clip cg gen=mesh@1 at=0f dur=20f\n      set {BOX}\n"),
    );
    let holdout = HoldoutOptions {
        anchors: Anchors::Frames(vec![0, 3, 5]),
        nearest: 1,
        seed: 3,
        ..HoldoutOptions::default()
    };
    let (bytes, _) = packed(&project, &options(Some(holdout)));
    let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
    verify_cross_time_holdout(&file).expect("it holds to its holdout");
    let compositor = compositor_of(&project);
    let float = |name: &str, at: usize| file.tensor(name).expect(name).float(at).expect(name);
    let integer = |name: &str, at: usize| file.tensor(name).expect(name).integer(at).expect(name);
    let pixels = 64 * 36;
    let (mut nothing, mut part, mut whole) = (0, 0, 0);
    for k in [0usize, 3, 5] {
        let alpha = compositor
            .scene_radiance(Rate::FPS_24.time_of(k as i64), 1.0)
            .alpha;
        for (pixel, alpha) in alpha.iter().enumerate() {
            let at = k * pixels + pixel;
            let rgb: Vec<f32> = (0..3).map(|c| float("footage_rgb", at * 3 + c)).collect();
            if *alpha == 1.0 {
                whole += 1;
                assert_eq!(integer("obs_source_frame", at), k as i64);
                assert_eq!(integer("obs_count", at), 1);
                // One sight of itself, through its own camera: a pixel of it covers one pixel
                // of it, so its metric is its weight along each axis and nothing across them.
                let weight = float("precision", at);
                assert!(weight > 0.0 && weight.is_finite(), "{weight}");
                let half = f32_from_f16(f16_from_f32(weight));
                let metric: Vec<f32> = (0..3).map(|c| float("anisotropy", at * 3 + c)).collect();
                assert_eq!(metric, [half, 0.0, half]);
                assert_eq!(float("residual", at), 0.0);
                assert_eq!(float("footage_alpha", at), 1.0);
                continue;
            }
            match *alpha == 0.0 {
                true => nothing += 1,
                false => part += 1,
            }
            assert_eq!(integer("obs_source_frame", at), -1, "{pixel} of {k}");
            assert_eq!(integer("obs_count", at), 0);
            assert_eq!(float("precision", at), 0.0);
            for channel in 0..3 {
                assert_eq!(float("anisotropy", at * 3 + channel), 0.0);
            }
            assert_eq!(float("footage_alpha", at), 0.0);
            assert_eq!(rgb, [0.0; 3]);
        }
    }
    assert!(
        nothing > 0 && part > 0 && whole > 0,
        "{nothing} {part} {whole}"
    );
}

/// A wide box whose front faces the camera of frames 0 and 1 head on, lit, and a camera at
/// frame 2 that has moved far to the right and turned back to it: frame 2 sees the same front
/// at a grazing angle, foreshortened along `x`, and from further off.
fn a_front_seen_twice() -> Project {
    let text = concat!(
        "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=64x36 audio=48000\n",
        "  track V1 video\n    clip cg gen=mesh@1 at=0f dur=3f\n",
        "      set kind=box width=0.9 height=0.6 length=0.2 z=0.5 color=#cc7733\n",
        "  track V2 video\n    clip key gen=light@1 at=0f dur=3f\n",
        "      set kind=directional x=0.3 y=-0.4 z=1 intensity=1.5\n",
        "  track V3 video\n    clip fill gen=light@1 at=0f dur=3f\n      set kind=ambient intensity=0.3\n",
        "  track V4 video\n    clip ahead gen=camera@1 at=0f dur=2f\n      set fov=40\n",
        "    clip aside gen=camera@1 at=2f dur=1f\n      set fov=40 x=1.1 pan=-50\n",
    );
    gauge_lang::parse_document(text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
}

/// Frames 0..3 of [`a_front_seen_twice`], frame 1 (and every other frame not of `anchors`)
/// observed from `anchors`.
fn front_observed_from(anchors: &[u32]) -> Vec<u8> {
    let holdout = HoldoutOptions {
        anchors: Anchors::Frames(anchors.to_vec()),
        nearest: anchors.len() as u32,
        ..HoldoutOptions::default()
    };
    let options = PackOptions {
        target: None,
        frames: Some(0..3),
        ..options(Some(holdout))
    };
    packed(&a_front_seen_twice(), &options).0
}

/// What frame 1 of a file of [`front_observed_from`] observes at each pixel: its precision, its
/// metric, its colour and how many anchors saw it.
fn observed_of_frame_1(bytes: &[u8]) -> Vec<(f32, [f32; 3], [f32; 3], i64)> {
    let file = Container::parse(bytes, Kind::File).expect("a .gpb2 file");
    verify_cross_time_holdout(&file).expect("it holds to its holdout");
    let float = |name: &str, at: usize| file.tensor(name).expect(name).float(at).expect(name);
    let pixels = 64 * 36;
    (pixels..2 * pixels)
        .map(|at| {
            (
                float("precision", at),
                std::array::from_fn(|c| float("anisotropy", at * 3 + c)),
                std::array::from_fn(|c| float("footage_rgb", at * 3 + c)),
                file.tensor("obs_count")
                    .expect("obs_count")
                    .integer(at)
                    .expect("a count"),
            )
        })
        .collect()
}

/// What two sets of anchors know of a pixel adds: the precision of both together is the sum of
/// each set's, the metric the sum of theirs, and the colour the mean of theirs by their
/// precisions, as the natural parameters of a Gaussian add.
#[test]
fn what_two_anchors_know_of_a_pixel_adds() {
    let (ahead, aside, both) = (
        observed_of_frame_1(&front_observed_from(&[0])),
        observed_of_frame_1(&front_observed_from(&[2])),
        observed_of_frame_1(&front_observed_from(&[0, 2])),
    );
    // A half holds a number to within one part in 2048, and three of them are compared.
    let near = |a: f32, b: f32| (a - b).abs() <= 2e-3 * a.abs().max(b.abs()) + 1e-6;
    let (mut twice, mut once) = (0, 0);
    for (((la, ga, ca, na), (lb, gb, cb, nb)), (l, g, c, n)) in ahead.iter().zip(&aside).zip(&both)
    {
        assert_eq!(*n, na + nb);
        assert!((l - (la + lb)).abs() <= 1e-6 * l.abs(), "{l} {la} {lb}");
        for k in 0..3 {
            assert!(near(g[k], ga[k] + gb[k]), "{g:?} {ga:?} {gb:?}");
        }
        match n {
            0 => {
                assert_eq!((*l, *c), (0.0, [0.0; 3]));
                continue;
            }
            1 => once += 1,
            _ => twice += 1,
        }
        for k in 0..3 {
            let mean = (la * ca[k] + lb * cb[k]) / (la + lb);
            assert!(near(c[k], mean), "{c:?} {ca:?} {cb:?} by {la} {lb}");
        }
    }
    assert!(twice > 200 && once > 20, "{twice} {once}");
}

/// A head-on sight of a surface knows it better than a grazing one from further off, and the
/// metric says along which way the grazing one saw it foreshortened.
#[test]
fn a_head_on_anchor_knows_a_pixel_better_than_a_grazing_one() {
    let (ahead, aside) = (
        observed_of_frame_1(&front_observed_from(&[0])),
        observed_of_frame_1(&front_observed_from(&[2])),
    );
    let mut seen = 0;
    for ((la, ga, _, na), (lb, gb, _, nb)) in ahead.iter().zip(&aside) {
        if (*na, *nb) != (1, 1) {
            continue;
        }
        seen += 1;
        // Head on, through the very camera of frame 1: a pixel covers one pixel there.
        assert!((ga[0] / la - 1.0).abs() < 2e-3 && (ga[2] / la - 1.0).abs() < 2e-3);
        assert!(ga[1].abs() / la < 2e-3, "{ga:?} {la}");
        // From aside the front is 50 degrees off and further away: it weighs less than half,
        assert!(*lb < 0.5 * la, "{lb} {la}");
        // a pixel of frame 1 covers less than one of its pixels each way, and along `x`, the
        // way it sees the front foreshortened, less than along `y`.
        let (across, down) = (gb[0] / lb, gb[2] / lb);
        assert!(down < 1.0 && across < 0.6 * down, "{gb:?} {lb}");
    }
    assert!(seen > 200, "{seen}");
}

/// A pack that panics part of the way leaves nothing of itself, and what was at its name.
#[test]
fn a_pack_that_panics_leaves_no_part_of_itself() {
    let folder = tempfile::tempdir().expect("a folder");
    let out = folder.path().join("shot.gpb2");
    let project = scene("");
    let (before, _) = packed(&project, &options(None));
    std::fs::write(&out, &before).expect("written");
    let panics = Limits {
        panic_after: Some(2),
        ..LIMITS
    };
    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pack_with(&project, Catalog::builtin(), &options(None), &out, panics)
    }));
    assert!(ended.is_err(), "it panics");
    assert_eq!(std::fs::read(&out).expect("it"), before);
    let left: Vec<_> = std::fs::read_dir(folder.path())
        .expect("the folder")
        .map(|entry| entry.expect("an entry").file_name())
        .collect();
    assert_eq!(left, ["shot.gpb2"]);
}

/// A manifest is refused before the frames are all drawn only where those so far say it is well
/// past what a reader takes; otherwise as it is, when whole.
#[test]
fn a_manifest_is_refused_early_only_when_clearly_too_long() {
    // Many lights on the first frame and none after: its Stream C, times the frames, is past
    // the whole manifest, though not twice it.
    let lights: String = (0..30)
        .map(|n| {
            format!(
                "  track L{n} video\n    clip lamp{n} gen=light@1 at=0f dur=1f\n      set intensity=0.01 x=0.{n:02}1 y=-0.2{n} z=0.1{n}\n"
            )
        })
        .collect();
    let project = scene(&lights);
    let (bytes, _) = packed(&project, &options(None));
    let manifest_len = u64::from_le_bytes(bytes[24..32].try_into().expect("8 bytes"));
    let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
    let manifest: Gpb2Manifest = file.manifest_as().expect("a manifest");
    let first = serde_json::to_vec(&manifest.stream_c[0])
        .expect("json")
        .len() as u64;
    assert!(
        (manifest_len + 1..=2 * manifest_len).contains(&(first * 6)),
        "{first} × 6 is not past {manifest_len}, or is past twice it"
    );
    let folder = tempfile::tempdir().expect("a folder");
    let out = folder.path().join("shot.gpb2");
    let at_most = |max_manifest: u64| Limits {
        max_manifest,
        ..LIMITS
    };
    let pack_in =
        |limits: Limits| pack_with(&project, Catalog::builtin(), &options(None), &out, limits);
    // Room enough, just: packed.
    pack_in(at_most(manifest_len)).expect("packs");
    assert_eq!(std::fs::read(&out).expect("it"), bytes);
    std::fs::remove_file(&out).expect("removed");
    // A byte short: refused when whole, by its length.
    let refused = pack_in(at_most(manifest_len - 1)).expect_err("refused");
    assert!(
        refused.contains(&format!("manifest is {manifest_len} bytes")),
        "{refused}"
    );
    // Far short: refused early, as about so long.
    let refused = pack_in(at_most(1024)).expect_err("refused");
    assert!(refused.contains("would be about"), "{refused}");
    assert_eq!(std::fs::read_dir(folder.path()).expect("it").count(), 0);
}

/// What a render model answers a packed file with, as the reference server does: the file's
/// frames, size and each frame's Stream C, and an `hdr_linear_rgb` that is `footage_rgb` byte
/// for byte wherever the policy holds the model to it, and light of the model's own elsewhere,
/// some of it brighter than white and some below black.
fn answered(packed: &Container<'_>) -> Vec<u8> {
    use gauge_generate_api::gpb2::{encode, Data, TensorOut};
    use gauge_generate_api::posterior::{Continuity, Dtype};
    let manifest: Gpb2Manifest = packed.manifest_as().expect("a manifest");
    let [width, height] = manifest.size;
    let footage = packed.tensor("footage_rgb").expect("footage_rgb");
    let footage = footage.data.expect("bytes");
    let precision = packed.tensor("precision").expect("precision");
    let mut made = Vec::with_capacity(footage.len());
    let mut confidence = Vec::with_capacity(footage.len() / 3);
    for (pixel, seen) in footage.as_chunks::<6>().0.iter().enumerate() {
        let threshold = manifest.stream_c[pixel / (width * height) as usize]
            .policy
            .preserve_observed_min_precision
            .expect("a frame that holds the model to what is observed");
        let known = precision.float(pixel).expect("a precision");
        if f64::from(known) >= threshold {
            made.extend_from_slice(seen);
            confidence.extend_from_slice(&f16_from_f32(1.0).to_le_bytes());
        } else {
            for light in [2.5f32, 0.125, -0.25] {
                made.extend_from_slice(&f16_from_f32(light).to_le_bytes());
            }
            confidence.extend_from_slice(&f16_from_f32(0.25).to_le_bytes());
        }
    }
    let shape = |channels| [manifest.frames, height, width, channels];
    let tensors = [
        TensorOut {
            name: "hdr_linear_rgb",
            dtype: Dtype::F16,
            shape: shape(3),
            data: Data::Inline(&made),
        },
        TensorOut {
            name: "confidence",
            dtype: Dtype::F16,
            shape: shape(1),
            data: Data::Inline(&confidence),
        },
    ];
    let said = gauge_generate_api::gpb2::manifest_object(&manifest).expect("an object");
    encode(Kind::File, 0, Continuity::Continuous, said, &tensors, true).expect("a file")
}

/// A render model's answer used as footage is the answer: read as a media's frames, before
/// anything is done to them, every pixel the model was held to is the `footage_rgb` it was
/// sent, bit for bit, in the bytes and in the floats the compositor is handed; and what the
/// model made of the rest, above white and below black, is as it made it.
#[test]
fn an_answer_read_as_footage_is_the_footage_wherever_the_model_was_held_to_it() {
    use gauge_decode::packets::PacketFootage;
    use gauge_generate_api::gpb2::{verify_posterior_consistency, EVERY_OBSERVED_PIXEL};
    let holdout = HoldoutOptions {
        anchors: Anchors::Near(2),
        seed: 7,
        keep_ratio: 0.75,
        patch: 8,
        ..HoldoutOptions::default()
    };
    let mut asked = options(Some(holdout));
    asked.packets.policy.preserve_observed_min_precision = Some(EVERY_OBSERVED_PIXEL);
    let (bytes, _) = packed(&scene(""), &asked);
    let sent = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
    let folder = tempfile::tempdir().expect("a folder");
    let path = folder.path().join("answer.gpb2");
    std::fs::write(&path, answered(&sent)).expect("written");
    let path = path.to_str().expect("a path");

    let footage = PacketFootage::open(path).expect("an answer is footage");
    assert_eq!((footage.frames(), footage.size()), (6, (64, 36)));
    assert_eq!(footage.rate(), Some(Rate::FPS_24));
    let (mut held, mut free) = (0, 0);
    for frame in 0..6usize {
        let seen = slice(&sent, "footage_rgb", frame);
        let precision: Vec<f32> = words(slice(&sent, "precision", frame))
            .into_iter()
            .map(f32::from_bits)
            .collect();
        let read = footage.frame_bytes(frame as i64).expect("a frame");
        held += verify_posterior_consistency(seen, &precision, EVERY_OBSERVED_PIXEL, &read)
            .expect("observed pixels are the footage's");
        let floats = footage.rgba(frame as i64).expect("a frame");
        assert_eq!(floats.len(), 64 * 36 * 4);
        for (pixel, light) in floats.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(light[3], 1.0, "a made frame is opaque");
            let back: Vec<u8> = light[..3]
                .iter()
                .flat_map(|value| f16_from_f32(*value).to_le_bytes())
                .collect();
            if precision[pixel] > 0.0 {
                assert_eq!(back, seen[pixel * 6..pixel * 6 + 6], "pixel {pixel}");
            } else {
                assert_eq!(light[..3], [2.5, 0.125, -0.25], "pixel {pixel}");
                free += 1;
            }
        }
    }
    assert!(held > 2000 && free > 2000, "{held} held, {free} made");
    let past = footage.frame_bytes(6).expect_err("past the last");
    assert!(past.contains("it has 6 frames"), "{past}");

    // The packets a model is sent hold no frames one made: they are no footage.
    let request = folder.path().join("request.gpb2");
    std::fs::write(&request, &bytes).expect("written");
    let refused = PacketFootage::open(request.to_str().expect("a path"))
        .err()
        .expect("packets with no answer are refused");
    assert!(
        refused.contains("it holds what a render model is sent, not the frames one made"),
        "{refused}"
    );
}

#[test]
fn bullet_time_warp_scales_stream_c_speed_ratio_and_physics_twists() {
    let doc = r#"gauge 1
project name="warp_gpb2"
sequence s1 rate=24 size=64x36 audio=48000
  track V1 video
    clip orb gen=mesh@1 at=0f dur=12f
      set kind=sphere three_d=true physics=dynamic width=0.3 height=0.3 length=0.3 x=-0.1 y=0.0 z=1.5 vel_x=0.6 vel_y=0.0 vel_z=0.0 world_gravity=0.0
"#;
    let project = gauge_lang::parse_document(doc, Catalog::builtin())
        .expect("parses")
        .project;
    let freeze_at = gauge_model::Time::from_seconds(2.0 / 24.0).expect("valid time");
    let freeze_dur = gauge_model::Time::from_seconds(4.0 / 24.0).expect("valid time");
    let warp = gauge_model::TimeWarp::bullet_time(freeze_at, freeze_dur, gauge_model::Time::ZERO)
        .expect("valid bullet-time warp");
    let mut opts = options(None);
    opts.packets.warp = Some(warp);
    opts.frames = Some(0..8);
    let (bytes, _) = packed(&project, &opts);
    let file = Container::parse(&bytes, Kind::File).expect("gpb2 file");
    let manifest: Gpb2Manifest = file.manifest_as().expect("manifest");
    assert_eq!(manifest.stream_c.len(), 8);
    // Frame 1 (t = 1/24s): normal time -> speed_ratio == 1.0 and non-zero linear velocity.
    let f1 = &manifest.stream_c[1];
    assert!(
        (f1.clock.speed_ratio - 1.0).abs() < 1e-6,
        "expected normal speed_ratio before freeze: {}",
        f1.clock.speed_ratio
    );
    let v1 = f1
        .entities
        .first()
        .expect("dynamic entity must be visible")
        .velocity;
    assert!(
        v1.linear[0].abs() > 0.1,
        "expected non-zero linear velocity before freeze: {v1:?}"
    );
    // Frame 3 (t = 3/24s, inside [2/24, 6/24] freeze): speed_ratio == 0.0 and velocity == 0.
    let f3 = &manifest.stream_c[3];
    assert!(
        f3.clock.speed_ratio.abs() < 1e-6,
        "expected zero speed_ratio inside bullet-time freeze: {}",
        f3.clock.speed_ratio
    );
    let v3 = f3
        .entities
        .first()
        .expect("dynamic entity must be visible during freeze")
        .velocity;
    assert!(
        v3.linear.iter().all(|c| c.abs() < 1e-6) && v3.angular.iter().all(|c| c.abs() < 1e-6),
        "expected zero observer-pulled-back twist during freeze: {v3:?}"
    );
}

#[test]
fn dsl_sequence_warp_drives_gpb2_without_options_override() {
    let doc = r#"gauge 1
project name="dsl_warp"
sequence s1 rate=24 size=64x36 audio=48000
  warp bullet_time at=2f dur=4f
  track V1 video
    clip orb gen=mesh@1 at=0f dur=12f
      set kind=sphere three_d=true physics=dynamic width=0.3 height=0.3 length=0.3 x=-0.1 y=0.0 z=1.5 vel_x=0.6 vel_y=0.0 vel_z=0.0 world_gravity=0.0
"#;
    let project = gauge_lang::parse_document(doc, Catalog::builtin())
        .expect("parses")
        .project;
    let mut opts = options(None);
    // Explicitly leave opts.packets.warp = None so the .gauge document's warp drives everything.
    opts.packets.warp = None;
    opts.frames = Some(0..8);
    let (bytes, _) = packed(&project, &opts);
    let file = Container::parse(&bytes, Kind::File).expect("gpb2 file");
    let manifest: Gpb2Manifest = file.manifest_as().expect("manifest");
    assert!((manifest.stream_c[1].clock.speed_ratio - 1.0).abs() < 1e-6);
    assert!(manifest.stream_c[3].clock.speed_ratio.abs() < 1e-6);
    let v3 = manifest.stream_c[3]
        .entities
        .first()
        .expect("orb visible")
        .velocity;
    assert!(v3.linear.iter().all(|c| c.abs() < 1e-6));
}

#[test]
fn footage_behind_the_meshes_keeps_the_background_and_is_none_where_nothing_is_left() {
    // Pure 3D World project with a shell and a plate by role, a shell named as before roles
    // (`bg_shell_old`), a mesh named so whose document says it is in front (`bg_shell_fg`),
    // `fg_0`, and a light: must detect a real background layer, retain the background
    // meshes and the light, and strip the foreground meshes.
    let world_doc = concat!(
        "gauge 1\n",
        "project name=\"pure_world\"\n",
        "sequence s1 rate=16 size=320x192\n",
        "  track V1 video\n",
        "    clip sky gen=mesh@1 at=0f dur=8f role=shell\n",
        "      set kind=box height=4.0 z=2.0\n",
        "  track V1b video\n",
        "    clip far gen=mesh@1 at=0f dur=8f role=plate\n",
        "      set kind=box height=2.0 z=6.0\n",
        "  track V1c video\n",
        "    clip bg_shell_old gen=mesh@1 at=0f dur=8f\n",
        "      set kind=box height=2.0 z=7.0\n",
        "  track V1d video\n",
        "    clip bg_shell_fg gen=mesh@1 at=0f dur=8f role=foreground\n",
        "      set kind=box height=0.5 z=3.0\n",
        "  track V2 video\n",
        "    clip fg_0 gen=mesh@1 at=0f dur=8f\n",
        "      set kind=box height=0.6 z=2.0\n",
        "  track V_light video\n",
        "    clip key_light gen=light@1 at=0f dur=8f\n",
        "      set intensity=1.2\n",
    );
    let world_proj = gauge_lang::parse_document(world_doc, Catalog::builtin())
        .expect("valid pure world doc")
        .project;
    let clean = footage::without_foreground(&world_proj, &world_proj.sequences[0])
        .expect("pure world project with a shell must have a clean background layer");
    let kept_ids: Vec<&str> = clean.sequences[0]
        .tracks
        .iter()
        .flat_map(|t| &t.clips)
        .map(|c| c.id.as_str())
        .collect();
    assert_eq!(
        kept_ids,
        ["sky", "far", "bg_shell_old", "key_light"],
        "background meshes and the light that lights them are kept, foreground meshes not"
    );

    // Foreground-mesh + light + camera + null + signal ONLY (no media, no shell, no
    // visual generator) must return None instead of rendering a fake black background.
    let no_bg_doc = concat!(
        "gauge 1\n",
        "project name=\"light_only_fg\"\n",
        "sequence s1 rate=16 size=320x192\n",
        "  track V1 video\n",
        "    clip fg_0 gen=mesh@1 at=0f dur=8f\n",
        "      set kind=box height=0.6 z=2.0\n",
        "  track V_light video\n",
        "    clip key_light gen=light@1 at=0f dur=8f\n",
        "      set intensity=1.0\n",
        "  track V_cam video\n",
        "    clip cam1 gen=camera@1 at=0f dur=8f\n",
        "  track V_null video\n",
        "    clip rig1 gen=null@1 at=0f dur=8f\n",
        "  track V_sig video\n",
        "    clip sig1 gen=signal@1 at=0f dur=8f\n",
    );
    let no_bg_proj = gauge_lang::parse_document(no_bg_doc, Catalog::builtin())
        .expect("valid light-only fg doc")
        .project;
    assert!(
        footage::without_foreground(&no_bg_proj, &no_bg_proj.sequences[0]).is_none(),
        "light/camera/null/signal + foreground mesh only must return None (no fake black bg)"
    );
}

/// A box that moves over a plain wall, with a red disc that moves under it as what it stands for
/// in the footage does.
fn over_footage() -> Project {
    gauge_lang::parse_document(
        concat!(
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=160x96 audio=48000\n",
            "  track V1 video\n    clip wall gen=solid@1 at=0f dur=7f\n      set color=#3a5572\n",
            "  track V2 video\n    clip actor gen=shape@1 at=0f dur=7f\n",
            "      set kind=ellipse width=0.18 height=0.30 fill=#e64422 x={0f:-0.3 6f:0.3} y=0.05\n",
            "  track V3 video\n    clip crate gen=mesh@1 at=0f dur=7f\n",
            "      set kind=box width=0.1 height=0.1 length=0.1 x={0f:-0.3 6f:0.3} y=0.05 z=0.2\n",
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project
}

fn with_footage(plate: Plate) -> PackOptions {
    let mut options = options(None);
    options.frames = None;
    options.packets.footage = Some(FootageAsk { plate, trust: None });
    options
}

fn floats_of(bytes: &[u8]) -> Vec<f32> {
    words(bytes).into_iter().map(f32::from_bits).collect()
}

/// How many pixels of a frame's `footage_rgb` are the red of the disc.
fn red(file: &Container<'_>, k: usize) -> usize {
    let rgb: Vec<f32> = halves(slice(file, "footage_rgb", k))
        .into_iter()
        .map(f32_from_f16)
        .collect();
    let pixels = rgb.as_chunks::<3>().0;
    pixels.iter().filter(|px| px[0] > 4.0 * px[2]).count()
}

/// The footage behind the meshes is carried whole, and is known only where no mesh is drawn over
/// it, so that a model held to it keeps the meshes; and a session is sent it as a file holds it.
#[test]
fn footage_behind_the_meshes_is_known_where_no_mesh_is_drawn() {
    let project = over_footage();
    let (bytes, report) = packed(&project, &with_footage(Plate::Behind));
    assert_eq!(report.cleaned, None);
    let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
    let light = compositor_of(&project);
    let mut hidden = 0;
    for k in 0..7 {
        let seen = red(&file, k);
        assert!(seen > 300, "the disc is in the footage of {k}: {seen}");
        let precision = floats_of(slice(&file, "precision", k));
        let alpha = light
            .scene_radiance(Rate::FPS_24.time_of(k as i64), 1.0)
            .alpha;
        for (known, covered) in precision.iter().zip(&alpha) {
            assert_eq!(*known, if *covered > 0.0 { 0.0 } else { 1.0 });
            hidden += usize::from(*covered > 0.0);
        }
        // The wall's #3a5572, as light.
        let corner = halves(slice(&file, "footage_rgb", k))[2];
        assert!((f32_from_f16(corner) - 0.168).abs() < 0.002);
    }
    assert!(hidden > 0);

    let options = with_footage(Plate::Behind);
    let mut packets = Packets::new(&project, Catalog::builtin(), &options.packets).expect("draws");
    packets.ready(0..7).expect("ready");
    // After frame 2, as in the file: what moved since is of the frame sent before.
    packets.request(2);
    let sent = packets.request(3);
    assert!(sent
        .tensors
        .iter()
        .any(|tensor| tensor.name == "footage_rgb"));
    for tensor in &sent.tensors {
        let held = slice(&file, &tensor.name, 3);
        assert_eq!(tensor.bytes().expect("bytes"), held, "{}", tensor.name);
    }
}

/// A clean plate has what moves taken out of it, and what was filled in is not said to be known.
#[test]
fn a_clean_plate_has_no_actor_and_does_not_claim_what_it_filled_in() {
    let project = over_footage();
    let (bytes, report) = packed(&project, &with_footage(Plate::Clean));
    let cleaned = report.cleaned.expect("what cleaning came to");
    assert!(cleaned.ghost_reduction > 0.85, "{cleaned:?}");
    let file = Container::parse(&bytes, Kind::File).expect("a .gpb2 file");
    let (raw, _) = packed(&project, &with_footage(Plate::Behind));
    let raw = Container::parse(&raw, Kind::File).expect("a .gpb2 file");
    for k in 0..7 {
        assert!(red(&file, k) * 20 < red(&raw, k), "frame {k}");
        let precision = floats_of(slice(&file, "precision", k));
        let rgb = |file, k| halves(slice(file, "footage_rgb", k));
        let (clean, seen) = (rgb(&file, k), rgb(&raw, k));
        let mut filled = 0;
        for (at, known) in precision.iter().enumerate() {
            let changed = clean[at * 3..at * 3 + 3] != seen[at * 3..at * 3 + 3];
            assert!(
                !changed || *known == 0.0,
                "a pixel made up is said to be known"
            );
            filled += usize::from(*known == 0.0);
        }
        assert!(filled > 400 && filled < precision.len() / 2, "{filled}");
    }
}

#[test]
fn footage_that_cannot_be_had_is_refused_with_why() {
    let project = over_footage();
    let folder = tempfile::tempdir().expect("a folder");
    let out = folder.path().join("shot.gpb2");
    let refused = |options: &PackOptions| {
        pack(&project, Catalog::builtin(), options, &out).expect_err("refused")
    };
    let mut few = with_footage(Plate::Clean);
    few.frames = Some(0..2);
    assert!(refused(&few).contains("three frames or more"));
    let missing = refused(&with_footage(Plate::Media("m9".to_owned())));
    assert!(missing.contains("no media `m9`"), "{missing}");
    let mut held = with_footage(Plate::Behind);
    held.holdout = Some(HoldoutOptions::default());
    assert!(refused(&held).contains("held out"));
    let mut target = with_footage(Plate::Behind);
    target.target = Some(ReferenceQuality::default());
    assert!(refused(&target).contains("the meshes alone"));
    assert!(!out.exists());
    assert!(parse_footage(None, Some("m1"), "--footage").is_err());
}

#[test]
fn trackless_metric_world_gpb2_packets_units_entities_and_without_foreground() {
    use gauge_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
    use gauge_geom::lie::Se3;
    use gauge_model::time::FLICKS_PER_SECOND;
    use gauge_model::world::{
        ColliderDecl, LightDecl, LightKind, ObserverCut, OutputGraph, PhysicsDomainSpec,
        PhysicsSystem, SensorDecl, SensorKind, SpatialFrame, World,
    };

    let doc = "gauge 1\n\nproject name=\"TracklessGpb2\"\n\nsequence main rate=24 size=64x48 metres=2.0 audio=48000\n";
    let mut project = gauge_lang::parse_document(doc, Catalog::builtin())
        .expect("parse empty seq")
        .project;
    assert!(project.sequences[0].tracks.is_empty());

    let mut phys = PhysicsSystem {
        gravity: [0.0, 0.0, 0.0],
        ground_y: None,
        substeps: 2,
        ..PhysicsSystem::default()
    };
    phys.domains.push(PhysicsDomainSpec::RigidBody {
        id: "moving_box".to_owned(),
        collider: ColliderDecl::Box {
            half_extents: [0.35, 0.35, 0.25],
        },
        mass: 2.0,
        pose: Se3::from_translation([-0.6, 0.0, 0.0]),
        linear_vel: [1.2, 0.0, 0.0],
        angular_vel: [0.0; 3],
        friction: 0.5,
        restitution: 0.1,
        color: [0.2, 0.75, 0.3],
        is_static: false,
    });
    let box_graph = |size: [f64; 3]| GeoGraphSpec {
        nodes: vec![GeoNode {
            id: "b".to_owned(),
            op: GeoOp::SeedBox {
                size,
                divs: [1, 1, 1],
            },
        }],
        output: "b".to_owned(),
    };
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "hero_mesh".to_owned(),
        asset_path: None,
        geo_graph: Some(box_graph([0.6, 0.6, 0.4])),
        pose: Se3::from_translation([0.6, 0.0, 0.0]),
        scale: [1.0, 1.0, 1.0],
        is_environment_shell: false,
        material_override: Some("plastic".to_owned()),
        props: None,
    });
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "room_shell".to_owned(),
        asset_path: None,
        geo_graph: Some(box_graph([5.0, 4.0, 0.2])),
        pose: Se3::from_translation([0.0, 0.0, -1.5]),
        scale: [1.0, 1.0, 1.0],
        is_environment_shell: true,
        material_override: Some("matte".to_owned()),
        props: None,
    });
    phys.lights.push(LightDecl {
        id: "key".to_owned(),
        kind: LightKind::Point,
        pose: Se3::from_translation([0.0, 1.5, 2.5]),
        color_rgb: [1.0, 1.0, 1.0],
        intensity: 8.0,
        radius_m: Some(0.2),
        spot_cone_deg: None,
        environment_path: None,
        shadow: false,
        ..Default::default()
    });
    phys.sensors.push(SensorDecl {
        id: "cam_a".to_owned(),
        kind: SensorKind::Camera,
        pose: Se3::from_translation([0.0, 0.0, 3.0]),
        mount_domain: None,
        width: Some(64),
        height: Some(48),
        fov_y_deg: Some(50.0),
        toric: None,
    });
    phys.sensors.push(SensorDecl {
        id: "cam_b".to_owned(),
        kind: SensorKind::Camera,
        pose: Se3::from_translation([0.5, 0.0, 3.0]),
        mount_domain: None,
        width: Some(64),
        height: Some(48),
        fov_y_deg: Some(50.0),
        toric: None,
    });
    let frame_flicks = FLICKS_PER_SECOND / 24;
    let output = OutputGraph {
        cuts: vec![
            ObserverCut {
                id: "c0".to_owned(),
                observer_id: "cam_a".to_owned(),
                out_start_flicks: 0,
                duration_flicks: frame_flicks * 2,
                world_start_flicks: 0,
                ..ObserverCut::default()
            },
            ObserverCut {
                id: "c1".to_owned(),
                observer_id: "cam_b".to_owned(),
                out_start_flicks: frame_flicks * 2,
                duration_flicks: frame_flicks * 2,
                world_start_flicks: frame_flicks * 2,
                ..ObserverCut::default()
            },
        ],
        ..OutputGraph::default()
    };
    project.sequences[0].world = Some(World {
        frame: SpatialFrame::MetricYUp,
        fps: Some(24.0),
        seconds: Some(4.0 / 24.0),
        physics: Some(Box::new(phys)),
        output: Some(Box::new(output)),
        ..World::default()
    });

    // 1) Entities table contains foreground & shell Layer-P domains.
    let opts = PacketOptions {
        accel: Accel::Never,
        ..PacketOptions::default()
    };
    let mut packets = Packets::new(&project, Catalog::builtin(), &opts).expect("packets");
    assert_eq!(packets.metres_per_frame_height(), 2.0);
    let entities = packets.entities();
    let role_of = |name: &str| {
        entities
            .iter()
            .find(|e| e["clip"] == name)
            .and_then(|e| e["role"].as_str())
            .map(str::to_owned)
    };
    assert_eq!(role_of("moving_box").as_deref(), Some("foreground"));
    assert_eq!(role_of("hero_mesh").as_deref(), Some("foreground"));
    assert_eq!(role_of("room_shell").as_deref(), Some("shell"));

    // 2) Frame 0 tensors & StreamC are in exact SI meters (NOT double-scaled by mpfh = 2.0).
    let f0 = packets.request(0);
    assert_eq!(f0.stream_c.clock.shot_id, "cam_a");
    let cam_t = f0.stream_c.camera.world_from_camera.translation_m;
    assert!(
        (cam_t[0]).abs() < 1e-6 && (cam_t[1]).abs() < 1e-6 && (cam_t[2] - 3.0).abs() < 1e-6,
        "MetricYUp camera translation must be 3.0m (not 6.0m): {cam_t:?}"
    );
    assert!(
        f0.stream_c.lighting.lights.iter().any(|l| l
            .position_m
            .is_some_and(|p| (p[1] - 1.5).abs() < 1e-6 && (p[2] - 2.5).abs() < 1e-6)),
        "MetricYUp light position must not double-scale: {:?}",
        f0.stream_c.lighting.lights
    );
    let depth_t = f0
        .tensors
        .iter()
        .find(|t| t.name == "depth")
        .expect("depth tensor");
    let depth_vals = floats_of(depth_t.bytes().expect("depth bytes"));
    let hero_depth = depth_vals[24 * 64 + 44];
    assert!(
        hero_depth.is_finite() && hero_depth > 2.4 && hero_depth < 3.2,
        "MetricYUp depth at hero_mesh (z=0.2 front from cam z=3 -> 2.8m) must not double-scale, got {hero_depth}"
    );
    let box_inst = packets.inst["moving_box"].id;
    let box_vis = f0
        .stream_c
        .entities
        .iter()
        .find(|e| e.inst_id == box_inst)
        .expect("moving_box must appear in StreamC.entities");
    assert!(
        (box_vis.velocity.linear[0] - 1.2).abs() < 1e-3,
        "MetricYUp entity velocity must be 1.2 m/s (not 2.4 m/s): {:?}",
        box_vis.velocity
    );

    // 3) Frame 1 -> Continuous, Frame 2 -> Cut onto cam_b.
    let f1 = packets.request(1);
    assert_eq!(f1.stream_c.clock.continuity, Continuity::Continuous);
    let f2 = packets.request(2);
    assert_eq!(f2.stream_c.clock.shot_id, "cam_b");
    assert_eq!(f2.stream_c.clock.continuity, Continuity::Cut);

    // 4) without_foreground retains only environment shell & Plate::Behind works on trackless world.
    let bg = without_foreground(&project, &project.sequences[0])
        .expect("without_foreground must retain is_environment_shell VisualMesh");
    let bg_domains = &bg.sequences[0]
        .world
        .as_ref()
        .unwrap()
        .physics
        .as_ref()
        .unwrap()
        .domains;
    assert_eq!(bg_domains.len(), 1);
    assert_eq!(bg_domains[0].id(), "room_shell");
    let behind_opts = PacketOptions {
        accel: Accel::Never,
        footage: Some(FootageAsk {
            plate: Plate::Behind,
            trust: None,
        }),
        ..PacketOptions::default()
    };
    let mut behind_packets =
        Packets::new(&project, Catalog::builtin(), &behind_opts).expect("Plate::Behind packets");
    behind_packets.ready(0..2).expect("ready behind plate");
    let fb = behind_packets.request(0);
    assert!(fb.tensors.iter().any(|t| t.name == "footage_rgb"));
}
