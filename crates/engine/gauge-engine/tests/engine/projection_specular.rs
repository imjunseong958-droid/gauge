//! End-to-end check of authored-mesh multi-frame camera projection (`gauge_world::projection`):
//! 1. Multi-view glossy observations decompose into base albedo + Rank-2 Blinn-Phong specular map,
//!    strictly lowering unexplained multi-view residual while keeping unobserved UV gutter texels
//!    at `trust_u8 == 0` and `precision == 0.0`.
//! 2. The resulting glTF `materials[].extras.specularImage` rendered by `gauge_compose::Compositor`
//!    from an unseen novel view matches `evaluate_rank2_atlas` and beats diffuse-only.

use std::f64::consts::TAU;

use gauge_compose::{Accel, ComposeOptions, Compositor, Frame};
use gauge_engine::analysis::projection::{
    evaluate_rank2_atlas, project_multiframe_uv, unproject_with_camera, world_to_gltf_centered,
    FrameObservation, HoleFillMode, ProjectionConfig, ProjectionMeshRef, ProjectionResult,
    WorldCameraKey,
};
use gauge_engine::analysis::scene_glb::textures::png_of;
use gauge_model::{Catalog, Rate};

type Vector = [f64; 3];

fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn along(from: Vector, way: Vector, by: f64) -> Vector {
    [0, 1, 2].map(|axis| from[axis] + way[axis] * by)
}

fn unit(a: Vector) -> Vector {
    along([0.0; 3], a, 1.0 / dot(a, a).sqrt())
}

fn to_srgb(light: f64) -> u8 {
    let light = light.clamp(0.0, 1.0);
    let share = if light <= 0.003_130_8 {
        12.92 * light
    } else {
        1.055 * light.powf(1.0 / 2.4) - 0.055
    };
    (share * 255.0).round() as u8
}

const ASPECT: f64 = 1.6;
const MIDDLE: Vector = [0.0, 0.0, 0.15];
const ACROSS: Vector = [1.0, 0.0, 0.0];
const SIZE: (f64, f64) = (1.4, 0.9);
const TOWARD_LIGHT: Vector = [0.10, -0.643, -0.766];
const SHINE: f64 = 40.0;

fn down_and_facing() -> (Vector, Vector) {
    let (sin, cos) = 20f64.to_radians().sin_cos();
    ([0.0, cos, -sin], [0.0, -sin, -cos])
}

fn met(eye: Vector, way: Vector) -> Option<((f64, f64), Vector)> {
    let (down, facing) = down_and_facing();
    let toward = dot(way, facing);
    if toward.abs() < 1e-12 {
        return None;
    }
    let by = dot(along(MIDDLE, eye, -1.0), facing) / toward;
    if by <= 0.0 {
        return None;
    }
    let from_middle = along(along(eye, way, by), MIDDLE, -1.0);
    Some((
        (
            dot(from_middle, ACROSS) / SIZE.0 + 0.5,
            dot(from_middle, down) / SIZE.1 + 0.5,
        ),
        unit(along([0.0; 3], way, -1.0)),
    ))
}

fn place((across, down): (f64, f64)) -> (f64, f64) {
    (0.04 + 0.92 * across, 0.04 + 0.92 * down)
}

fn truth((across, down): (f64, f64), toward_eye: Vector) -> ([f64; 3], f64) {
    let (_, facing) = down_and_facing();
    let wave = (TAU * across).sin() * (TAU * down).cos();
    let halfway = unit(along(toward_eye, unit(TOWARD_LIGHT), 1.0));
    let lobe = dot(facing, halfway).max(0.0).powf(SHINE);
    (
        [
            (0.10 + 0.04 * wave + 0.62 * lobe).min(1.0),
            (0.14 - 0.05 * wave + 0.60 * lobe).min(1.0),
            (0.20 + 0.06 * wave + 0.58 * lobe).min(1.0),
        ],
        lobe,
    )
}

fn ray(key: WorldCameraKey, (x, y): (u32, u32), (width, height): (u32, u32)) -> (Vector, Vector) {
    let camera = key.to_gauge_camera(ASPECT);
    let through = unproject_with_camera(
        &camera,
        (f64::from(x) + 0.5) / f64::from(width),
        (f64::from(y) + 0.5) / f64::from(height),
        1.0,
        ASPECT,
    );
    (camera.eye, along(through, camera.eye, -1.0))
}

fn seeing(turn: f64, up: f64, near: f64) -> WorldCameraKey {
    let rest = WorldCameraKey::default().to_gauge_camera(ASPECT).eye;
    let far = MIDDLE[2] - rest[2];
    let (sin, cos) = turn.to_radians().sin_cos();
    WorldCameraKey {
        x: -far * sin / ASPECT,
        y: -up,
        z: far * (1.0 - cos) + near,
        pan: turn,
        tilt: -(up / far).atan().to_degrees(),
        ..WorldCameraKey::default()
    }
}

fn glb(
    corners: &[[f32; 3]],
    places: &[[f32; 2]],
    triangles: &[[u32; 3]],
    baked: &ProjectionResult,
    specular: bool,
) -> Vec<u8> {
    let (_, facing) = down_and_facing();
    let mut bytes = Vec::new();
    let mut views = Vec::new();
    let mut view = |part: Vec<u8>| {
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        views.push(format!(
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{}}}",
            bytes.len(),
            part.len()
        ));
        bytes.extend(part);
        views.len() - 1
    };
    let floats = |values: &mut dyn Iterator<Item = f32>| -> Vec<u8> {
        values.flat_map(f32::to_le_bytes).collect()
    };
    let points = view(floats(&mut corners.iter().flatten().copied()));
    let normal = [facing[0] as f32, -facing[1] as f32, -facing[2] as f32];
    let normals = view(floats(&mut corners.iter().flat_map(|_| normal)));
    let laid = view(floats(&mut places.iter().flatten().copied()));
    let indices = view(
        triangles
            .iter()
            .flatten()
            .flat_map(|index| index.to_le_bytes())
            .collect(),
    );
    let base_rgb = baked.filled_rgb_u8.as_deref().unwrap_or(&baked.rgb_u8);
    let albedo = view(png_of(base_rgb, baked.width, baked.height).expect("albedo png"));
    let shine = view(
        png_of(
            baked
                .specular_rgb_u8
                .as_deref()
                .expect("a specular picture"),
            baked.width,
            baked.height,
        )
        .expect("specular png"),
    );
    let extras = if specular {
        let [x, y, z] = baked.specular_dir_world;
        format!(
            ",\"extras\":{{\"specularImage\":{{\"index\":1,\"gain\":{},\"exponent\":{},\"direction_world\":[{x},{y},{z}]}}}}",
            baked.specular_gain, baked.specular_exponent
        )
    } else {
        String::new()
    };
    let count = corners.len();
    let mut json = format!(
        concat!(
            "{{\"asset\":{{\"version\":\"2.0\"}},\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"mesh\":0}}],",
            "\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2}},\"indices\":3,\"material\":0}}]}}],",
            "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[1,1,1,1],\"metallicFactor\":0,\"roughnessFactor\":1,",
            "\"baseColorTexture\":{{\"index\":0}}}},\"doubleSided\":true,\"extensions\":{{\"KHR_materials_unlit\":{{}}}}{extras}}}],",
            "\"textures\":[{{\"source\":0,\"sampler\":0}},{{\"source\":1,\"sampler\":0}}],",
            "\"samplers\":[{{\"magFilter\":9729,\"minFilter\":9987,\"wrapS\":10497,\"wrapT\":10497}}],",
            "\"images\":[{{\"bufferView\":{albedo},\"mimeType\":\"image/png\"}},{{\"bufferView\":{shine},\"mimeType\":\"image/png\"}}],",
            "\"extensionsUsed\":[\"KHR_materials_unlit\"],",
            "\"accessors\":[{{\"bufferView\":{points},\"componentType\":5126,\"count\":{count},\"type\":\"VEC3\"}},",
            "{{\"bufferView\":{normals},\"componentType\":5126,\"count\":{count},\"type\":\"VEC3\"}},",
            "{{\"bufferView\":{laid},\"componentType\":5126,\"count\":{count},\"type\":\"VEC2\"}},",
            "{{\"bufferView\":{indices},\"componentType\":5125,\"count\":{},\"type\":\"SCALAR\"}}],",
            "\"buffers\":[{{\"byteLength\":{}}}],\"bufferViews\":[{}]}}",
        ),
        triangles.len() * 3,
        bytes.len(),
        views.join(","),
        extras = extras,
        albedo = albedo,
        shine = shine,
        points = points,
        normals = normals,
        laid = laid,
        indices = indices,
        count = count,
    )
    .into_bytes();
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }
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
    file
}

fn drawn(
    folder: &std::path::Path,
    name: &str,
    (middle, tall): (Vector, f64),
    key: WorldCameraKey,
    (width, height): (u32, u32),
) -> Frame {
    use gauge_model::world::physics::{Quat, Se3};
    use gauge_model::world::{
        ObserverCut, OutputGraph, PhysicsDomainSpec, PhysicsSystem, SensorDecl, SensorKind,
        SpatialFrame, VisualMeshProps, World,
    };
    use gauge_model::{ColorSpace, Id, Project, Sequence, Time};

    let cam = key.to_gauge_camera(ASPECT);
    let mut phys = PhysicsSystem {
        ground_y: None,
        ..PhysicsSystem::default()
    };
    phys.sensors.push(SensorDecl {
        id: "cam".into(),
        kind: SensorKind::Camera,
        pose: Se3::new(
            Quat::from_euler_yxz_deg(key.tilt, key.pan, key.roll),
            cam.eye,
        ),
        mount_domain: None,
        width: None,
        height: None,
        fov_y_deg: Some(key.fov),
        toric: None,
    });
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "thing".into(),
        asset_path: Some(name.to_owned()),
        geo_graph: None,
        pose: Se3::from_translation(middle),
        scale: [1.0; 3],
        is_environment_shell: false,
        material_override: None,
        props: Some(Box::new(VisualMeshProps {
            fit_height: Some(tall),
            unlit: Some(true),
            ..VisualMeshProps::default()
        })),
    });
    let output = OutputGraph {
        cuts: vec![ObserverCut {
            id: "c1".into(),
            observer_id: "cam".into(),
            out_start_flicks: 0,
            duration_flicks: Rate::FPS_24.time_of(24).flicks(),
            world_start_flicks: 0,
            ..ObserverCut::default()
        }],
        ..OutputGraph::default()
    };
    let mut project = Project::new("t");
    project.sequences.push(Sequence {
        id: Id::new("s1").unwrap(),
        name: "s1".into(),
        rate: Rate::FPS_24,
        drop_frame: false,
        width,
        height,
        sample_rate: 48_000,
        color: ColorSpace::Rec709,
        start: Time::ZERO,
        metres: None,
        tracks: Vec::new(),
        markers: Vec::new(),
        world: Some(World {
            frame: SpatialFrame::LegacyFrameHeightsYDown,
            fps: Some(24.0),
            seconds: Some(1.0),
            physics: Some(Box::new(phys)),
            output: Some(Box::new(output)),
            ..World::default()
        }),
        warp: None,
    });
    project.resolve_paths(Catalog::builtin(), folder);
    Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
    .frame(Rate::FPS_24.time_of(0), 1.0)
}

#[test]
fn projected_specular_atlas_renders_novel_view_and_lowers_residual() {
    let (down, facing) = down_and_facing();
    let (mut corners, mut places, mut triangles) = (Vec::new(), Vec::new(), Vec::new());
    for row in 0..=6u32 {
        for column in 0..=8u32 {
            let share = (f64::from(column) / 8.0, f64::from(row) / 6.0);
            let across = along(MIDDLE, ACROSS, (share.0 - 0.5) * SIZE.0);
            corners.push(along(across, down, (share.1 - 0.5) * SIZE.1));
            let (u, v) = place(share);
            places.push([u as f32, v as f32]);
            if row < 6 && column < 8 {
                let first = row * 9 + column;
                triangles.push([first, first + 10, first + 1]);
                triangles.push([first, first + 9, first + 10]);
            }
        }
    }
    let normals = vec![facing; corners.len()];
    let mesh = ProjectionMeshRef {
        positions: &corners,
        normals: Some(&normals),
        uvs: &places,
        triangles: &triangles,
    };
    let seen = (192u32, 120u32);
    let observations: Vec<FrameObservation> = [-18.0, -12.0, -6.0, 0.0, 6.0, 12.0, 18.0]
        .into_iter()
        .map(|turn| {
            let camera = seeing(turn, 0.0, 0.0);
            let mut rgb = Vec::with_capacity((seen.0 * seen.1 * 3) as usize);
            for y in 0..seen.1 {
                for x in 0..seen.0 {
                    let (eye, way) = ray(camera, (x, y), seen);
                    let light = met(eye, way)
                        .map_or([0.0; 3], |(share, toward_eye)| truth(share, toward_eye).0);
                    rgb.extend(light.map(to_srgb));
                }
            }
            FrameObservation {
                width: seen.0,
                height: seen.1,
                rgb_u8: rgb,
                camera,
                object_pose: None,
                valid_mask: None,
                deformed_positions: None,
            }
        })
        .collect();

    let diffuse_only = project_multiframe_uv(
        mesh,
        &observations,
        128,
        128,
        &ProjectionConfig {
            fit_specular: false,
            ..Default::default()
        },
    )
    .expect("diffuse projection");
    let baked = project_multiframe_uv(
        mesh,
        &observations,
        128,
        128,
        &ProjectionConfig {
            fill_holes: HoleFillMode::Isotropic,
            ..Default::default()
        },
    )
    .expect("specular projection");

    assert!(baked.specular_rgb_u8.is_some() && baked.specular_gain > 0.0);
    // Corner gutter pixel outside [0.04, 0.96] stays unobserved in trust/precision even with fill.
    assert_eq!(baked.observation_count[0], 0);
    assert_eq!(baked.trust_u8[0], 0);
    assert_eq!(baked.precision[0], 0.0);
    assert!(baked.filled_rgb_u8.is_some());

    // Explaining the glossy lobe with Rank-2 significantly cuts unexplained multi-view residual.
    let (_, r1_mean, _) = diffuse_only.summary_stats();
    let (_, r2_mean, _) = baked.summary_stats();
    assert!(
        r2_mean < r1_mean * 0.5,
        "Rank-2 residual ({r2_mean}) should be well below diffuse-only ({r1_mean})"
    );

    let folder = tempfile::tempdir().expect("tempdir");
    let placed = world_to_gltf_centered(&corners);
    for (name, specular) in [("shiny.glb", true), ("matte.glb", false)] {
        let file = glb(
            &placed.gltf_positions,
            &places,
            &triangles,
            &baked,
            specular,
        );
        std::fs::write(folder.path().join(name), file).expect("write glb");
    }

    let novel = seeing(9.0, 0.14, 0.12);
    let size = (160u32, 100u32);
    let shiny = drawn(
        folder.path(),
        "shiny.glb",
        (placed.mid_world, placed.tall_world),
        novel,
        size,
    );
    let matte = drawn(
        folder.path(),
        "matte.glb",
        (placed.mid_world, placed.tall_world),
        novel,
        size,
    );

    let mut shiny_err_model = 0.0f64;
    let mut shiny_err_truth = 0.0f64;
    let mut matte_err_truth = 0.0f64;
    let mut count = 0usize;
    let mut highlight_count = 0usize;

    let srgb_to_lin = |byte: u8| -> f64 {
        let s = f64::from(byte) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    for y in 0..size.1 {
        for x in 0..size.0 {
            let (eye, way) = ray(novel, (x, y), size);
            let Some((share, toward_eye)) = met(eye, way) else {
                continue;
            };
            if !(0.08..=0.92).contains(&share.0) || !(0.08..=0.92).contains(&share.1) {
                continue;
            }
            let (u, v) = place(share);
            let model = evaluate_rank2_atlas(&baked, u, v, facing, toward_eye);
            let (gt, lobe) = truth(share, toward_eye);
            let o = ((y * size.0 + x) * 4) as usize;
            let sp = [0, 1, 2].map(|c| srgb_to_lin(shiny.rgba[o + c]));
            let mp = [0, 1, 2].map(|c| srgb_to_lin(matte.rgba[o + c]));
            let dm: f64 = (0..3).map(|c| (sp[c] - f64::from(model[c])).powi(2)).sum();
            shiny_err_model += dm;
            count += 1;
            if lobe > 0.2 {
                let ds: f64 = (0..3).map(|c| (sp[c] - gt[c]).powi(2)).sum();
                let da: f64 = (0..3).map(|c| (mp[c] - gt[c]).powi(2)).sum();
                shiny_err_truth += ds;
                matte_err_truth += da;
                highlight_count += 1;
            }
        }
    }
    assert!(
        count > 100 && highlight_count > 10,
        "count={count} highlight={highlight_count}"
    );
    let rms_model = (shiny_err_model / (count as f64 * 3.0)).sqrt();
    let rms_shiny = (shiny_err_truth / (highlight_count as f64 * 3.0)).sqrt();
    let rms_matte = (matte_err_truth / (highlight_count as f64 * 3.0)).sqrt();
    assert!(
        rms_model < 0.03,
        "compositor diverged from evaluate_rank2_atlas: rms={rms_model}"
    );
    assert!(
        rms_shiny * 2.0 < rms_matte,
        "specular render ({rms_shiny}) should beat diffuse-only ({rms_matte}) on highlight"
    );
}
