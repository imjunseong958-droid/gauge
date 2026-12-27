//! Layer-P 3D PBR energy conservation, HDR emissive + anamorphic bloom, and CPU/GPU parity.

use gauge_compose::{Accel, ComposeOptions, Compositor, Frame, Pass};
use gauge_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
use gauge_geom::lie::{Quat, Se3};
use gauge_model::world::{
    LightDecl, LightKind, ObserverCut, OutputGraph, OutputKernelOp, PhysicsDomainSpec,
    PhysicsSystem, SensorDecl, SensorKind, SpatialFrame, VisualMeshProps, World,
};
use gauge_model::{Catalog, ColorSpace, Id, Project, Rate, Sequence, Time};
use std::collections::BTreeMap;

fn box_graph(size: [f64; 3]) -> GeoGraphSpec {
    GeoGraphSpec {
        nodes: vec![GeoNode {
            id: "b".into(),
            op: GeoOp::SeedBox {
                size,
                divs: [1, 1, 1],
            },
        }],
        output: "b".into(),
    }
}

fn sphere_graph(radius: f64) -> GeoGraphSpec {
    GeoGraphSpec {
        nodes: vec![GeoNode {
            id: "s".into(),
            op: GeoOp::SeedSphere {
                radius,
                subdivisions: 3,
            },
        }],
        output: "s".into(),
    }
}

fn make_project(w: u32, h: u32, phys: PhysicsSystem, optical_ops: Vec<OutputKernelOp>) -> Project {
    let world = World {
        frame: SpatialFrame::MetricYUp,
        fps: Some(24.0),
        seconds: Some(1.0),
        physics: Some(Box::new(phys)),
        output: Some(Box::new(OutputGraph {
            cuts: vec![ObserverCut {
                id: "c0".into(),
                observer_id: "cam".into(),
                out_start_flicks: 0,
                duration_flicks: Rate::FPS_24.time_of(24).flicks(),
                ..ObserverCut::default()
            }],
            optical_ops,
            ..OutputGraph::default()
        })),
        ..World::default()
    };
    let mut project = Project::new("depth_gpu");
    project.sequences.push(Sequence {
        id: Id::new("s1").unwrap(),
        name: "s1".into(),
        rate: Rate::FPS_24,
        drop_frame: false,
        width: w,
        height: h,
        sample_rate: 48_000,
        color: ColorSpace::Rec709,
        start: Time::ZERO,
        metres: None,
        tracks: Vec::new(),
        markers: Vec::new(),
        world: Some(world),
        warp: None,
    });
    project
}

fn draw(project: &Project, accel: Accel, pass: Pass) -> Frame {
    Compositor::new(
        project,
        Catalog::builtin(),
        &ComposeOptions {
            accel,
            pass,
            keep_frames: false,
            frame_folder: None,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
    .frame(Rate::FPS_24.time_of(6), 1.0)
}

fn mean_diff(a: &Frame, b: &Frame) -> f64 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let sum: u64 = a
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.rgba.as_chunks::<4>().0.iter())
        .map(|(x, y)| u64::from((0..3).map(|c| x[c].abs_diff(y[c])).max().unwrap_or(0)))
        .sum();
    sum as f64 / (u64::from(a.width) * u64::from(a.height)) as f64
}

#[test]
fn pbr_ggx_multiscatter_furnace_and_cpu_gpu_parity() {
    // 1. White-furnace test: white sphere under unit ambient must preserve energy across roughness.
    for roughness in [0.1, 0.5, 0.9] {
        let mut phys = PhysicsSystem {
            ground_y: None,
            ..PhysicsSystem::default()
        };
        phys.domains.push(PhysicsDomainSpec::VisualMesh {
            id: "ball".into(),
            asset_path: None,
            geo_graph: Some(sphere_graph(0.8)),
            pose: Se3::IDENTITY,
            scale: [1.0; 3],
            is_environment_shell: false,
            material_override: None,
            props: Some(Box::new(VisualMeshProps {
                color_rgb: Some([1.0, 1.0, 1.0]),
                roughness: Some(roughness),
                metallic: Some(0.0),
                ..VisualMeshProps::default()
            })),
        });
        phys.lights.push(LightDecl {
            id: "amb".into(),
            kind: LightKind::Ambient,
            intensity: 1.0,
            ..LightDecl::default()
        });
        phys.sensors.push(SensorDecl {
            id: "cam".into(),
            kind: SensorKind::Camera,
            pose: Se3::from_translation([0.0, 0.0, 2.5]),
            fov_y_deg: Some(50.0),
            ..SensorDecl::default()
        });
        let proj = make_project(160, 90, phys, Vec::new());
        let frame = draw(&proj, Accel::Never, Pass::Picture);
        let center = (45 * 160 + 80) * 4;
        assert!(
            frame.rgba[center] >= 245
                && frame.rgba[center + 1] >= 245
                && frame.rgba[center + 2] >= 245,
            "white furnace energy loss at roughness={roughness}: {:?}",
            &frame.rgba[center..center + 3]
        );
    }

    // 2. Full PBR scene: dielectric sphere, brushed gold box, and emissive core under key+point+ambient.
    let mut phys = PhysicsSystem {
        ground_y: None,
        ..PhysicsSystem::default()
    };
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "orb".into(),
        asset_path: None,
        geo_graph: Some(sphere_graph(0.45)),
        pose: Se3::from_translation([-0.7, 0.0, 0.0]),
        scale: [1.0; 3],
        is_environment_shell: false,
        material_override: None,
        props: Some(Box::new(VisualMeshProps {
            color_rgb: Some([1.0, 0.15, 0.35]),
            roughness: Some(0.15),
            metallic: Some(0.0),
            ..VisualMeshProps::default()
        })),
    });
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "gold".into(),
        asset_path: None,
        geo_graph: Some(box_graph([0.65, 0.65, 0.65])),
        pose: Se3::new(
            Quat::from_axis_angle([0.0, 1.0, 0.0], 0.45),
            [0.7, 0.0, 0.0],
        ),
        scale: [1.0; 3],
        is_environment_shell: false,
        material_override: None,
        props: Some(Box::new(VisualMeshProps {
            color_rgb: Some([0.95, 0.72, 0.25]),
            roughness: Some(0.3),
            metallic: Some(0.95),
            ..VisualMeshProps::default()
        })),
    });
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "emissive_bar".into(),
        asset_path: None,
        geo_graph: Some(box_graph([0.2, 0.9, 0.2])),
        pose: Se3::from_translation([0.0, 0.0, -0.3]),
        scale: [1.0; 3],
        is_environment_shell: false,
        material_override: None,
        props: Some(Box::new(VisualMeshProps {
            color_rgb: Some([0.0, 0.9, 1.0]),
            emissive: Some(3.0),
            roughness: Some(0.5),
            ..VisualMeshProps::default()
        })),
    });
    phys.lights.push(LightDecl {
        id: "key".into(),
        kind: LightKind::Directional,
        pose: Se3::from_translation([0.5, 0.8, 0.9]),
        intensity: 1.5,
        shadow: true,
        shadow_strength: Some(0.8),
        ..LightDecl::default()
    });
    phys.lights.push(LightDecl {
        id: "rim".into(),
        kind: LightKind::Point,
        pose: Se3::from_translation([-1.2, 0.8, 1.4]),
        color_rgb: [0.55, 0.8, 1.0],
        intensity: 2.0,
        radius_m: Some(0.1),
        shadow: false,
        ..LightDecl::default()
    });
    phys.lights.push(LightDecl {
        id: "amb".into(),
        kind: LightKind::Ambient,
        intensity: 0.22,
        ..LightDecl::default()
    });
    phys.sensors.push(SensorDecl {
        id: "cam".into(),
        kind: SensorKind::Camera,
        pose: Se3::from_translation([0.0, 0.0, 3.2]),
        fov_y_deg: Some(50.0),
        ..SensorDecl::default()
    });

    let proj = make_project(320, 180, phys, Vec::new());
    for pass in [Pass::Picture, Pass::Depth, Pass::Normals, Pass::Ids] {
        let cpu = draw(&proj, Accel::Never, pass);
        let gpu = draw(&proj, Accel::Always, pass);
        let d = mean_diff(&cpu, &gpu);
        assert!(
            d < 1.0,
            "CPU/GPU parity mismatch for {pass:?}: mean_diff={d:.3}"
        );
    }
}

#[test]
fn hdr_emissive_and_anamorphic_bloom_optical_op_hold_cpu_gpu_parity() {
    let mut phys = PhysicsSystem {
        ground_y: None,
        ..PhysicsSystem::default()
    };
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "backdrop".into(),
        asset_path: None,
        geo_graph: Some(box_graph([12.0, 8.0, 0.1])),
        pose: Se3::from_translation([0.0, 0.0, -2.0]),
        scale: [1.0; 3],
        is_environment_shell: true,
        material_override: None,
        props: Some(Box::new(VisualMeshProps {
            unlit: Some(true),
            color_rgb: Some([0.01, 0.015, 0.03]),
            ..VisualMeshProps::default()
        })),
    });
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "glint".into(),
        asset_path: None,
        geo_graph: Some(sphere_graph(0.18)),
        pose: Se3::IDENTITY,
        scale: [1.0; 3],
        is_environment_shell: false,
        material_override: None,
        props: Some(Box::new(VisualMeshProps {
            color_rgb: Some([1.0, 0.3, 0.6]),
            emissive: Some(6.0),
            ..VisualMeshProps::default()
        })),
    });
    phys.sensors.push(SensorDecl {
        id: "cam".into(),
        kind: SensorKind::Camera,
        pose: Se3::from_translation([0.0, 0.0, 3.0]),
        fov_y_deg: Some(50.0),
        ..SensorDecl::default()
    });
    let mut params = BTreeMap::new();
    params.insert("p0".into(), 0.75);
    params.insert("p1".into(), 0.45);
    params.insert("p2".into(), 1.2);
    params.insert("p3".into(), 24.0);
    params.insert("p4".into(), 0.8);
    let bloom = OutputKernelOp {
        id: "bloom".into(),
        kind: "kernel.fx".into(),
        op: Some("bloom".into()),
        params,
        aux: Some("#66e0ff".into()),
        ..OutputKernelOp::default()
    };
    let proj = make_project(320, 180, phys, vec![bloom]);
    let cpu = draw(&proj, Accel::Never, Pass::Picture);
    let gpu = draw(&proj, Accel::Always, Pass::Picture);
    let center = (90 * 320 + 160) * 4;
    let halo = (90 * 320 + 185) * 4;
    assert!(cpu.rgba[center] > 200, "bright emissive core expected");
    assert!(
        cpu.rgba[halo + 2] > 20,
        "expected bloom halo outside core: {:?}",
        &cpu.rgba[halo..halo + 4]
    );
    let d = mean_diff(&cpu, &gpu);
    assert!(d < 1.5, "bloom CPU/GPU mismatch: mean_diff={d:.3}");
}
