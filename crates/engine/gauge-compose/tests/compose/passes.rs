//! Passes on Layer-P scenes: `Pass::Ids`, `Pass::Depth`, `Pass::Relative`, `Pass::Normals`,
//! `Pass::Clay`, and `Pass::Cue`.

use gauge_compose::{Accel, ComposeOptions, Compositor, Frame, Pass};
use gauge_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
use gauge_geom::lie::{Quat, Se3};
use gauge_model::world::{
    LightDecl, LightKind, ObserverCut, OutputGraph, PhysicsDomainSpec, PhysicsSystem, SensorDecl,
    SensorKind, SpatialFrame, VisualMeshProps, World,
};
use gauge_model::{Catalog, ColorSpace, Id, Project, Rate, Sequence, Time};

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

fn scene_project(phys: PhysicsSystem) -> Project {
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
            ..OutputGraph::default()
        })),
        ..World::default()
    };
    let mut project = Project::new("passes");
    project.sequences.push(Sequence {
        id: Id::new("s1").unwrap(),
        name: "s1".into(),
        rate: Rate::FPS_24,
        drop_frame: false,
        width: 320,
        height: 180,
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

fn base_scene() -> PhysicsSystem {
    let mut phys = PhysicsSystem {
        ground_y: None,
        ..PhysicsSystem::default()
    };
    // Back wall at z = -2.0, near box in front at z = 0.0, tilted floor below.
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "wall".into(),
        asset_path: None,
        geo_graph: Some(box_graph([3.0, 2.0, 0.1])),
        pose: Se3::from_translation([0.0, 0.0, -2.0]),
        scale: [1.0; 3],
        is_environment_shell: false,
        material_override: None,
        props: Some(Box::new(VisualMeshProps {
            color_rgb: Some([0.75, 0.75, 0.75]),
            ..VisualMeshProps::default()
        })),
    });
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "near_box".into(),
        asset_path: None,
        geo_graph: Some(box_graph([0.6, 0.6, 0.2])),
        pose: Se3::from_translation([0.0, 0.0, 0.0]),
        scale: [1.0; 3],
        is_environment_shell: false,
        material_override: None,
        props: Some(Box::new(VisualMeshProps {
            color_rgb: Some([0.9, 0.1, 0.1]),
            ..VisualMeshProps::default()
        })),
    });
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "floor".into(),
        asset_path: None,
        geo_graph: Some(box_graph([6.0, 0.1, 6.0])),
        pose: Se3::from_translation([0.0, -0.7, -0.5]),
        scale: [1.0; 3],
        is_environment_shell: false,
        material_override: None,
        props: Some(Box::new(VisualMeshProps {
            color_rgb: Some([0.25, 0.25, 0.28]),
            ..VisualMeshProps::default()
        })),
    });
    phys.lights.push(LightDecl {
        id: "sun".into(),
        kind: LightKind::Directional,
        pose: Se3::from_translation([0.5, 0.8, 1.0]),
        intensity: 1.4,
        shadow: true,
        shadow_strength: Some(0.8),
        ..LightDecl::default()
    });
    phys.sensors.push(SensorDecl {
        id: "cam".into(),
        kind: SensorKind::Camera,
        pose: Se3::from_translation([0.0, 0.0, 2.5]),
        fov_y_deg: Some(50.0),
        ..SensorDecl::default()
    });
    phys
}

fn compositor(phys: PhysicsSystem, pass: Pass) -> Compositor {
    Compositor::new(
        &scene_project(phys),
        Catalog::builtin(),
        &ComposeOptions {
            pass,
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
}

fn pixel(frame: &Frame, x: u32, y: u32) -> [u8; 3] {
    let at = ((y * frame.width + x) * 4) as usize;
    [frame.rgba[at], frame.rgba[at + 1], frame.rgba[at + 2]]
}

fn same(a: [u8; 3], b: [u8; 3]) -> bool {
    a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= 2)
}

#[test]
fn ids_depth_and_relative_passes_separate_entities_and_order_distance() {
    let at = Rate::FPS_24.time_of(3);
    let ids_comp = compositor(base_scene(), Pass::Ids);
    let ids = ids_comp.ids();
    let id_names: Vec<&str> = ids.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(&id_names[..3], ["wall", "near_box", "floor"]);
    let color = |id: &str| ids.iter().find(|(told, _)| told == id).unwrap().1;
    let ids_frame = ids_comp.frame(at, 1.0);
    assert!(same(pixel(&ids_frame, 160, 90), color("near_box")));
    assert!(same(pixel(&ids_frame, 110, 90), color("wall")));
    assert!(same(pixel(&ids_frame, 160, 170), color("floor")));

    let depth = compositor(base_scene(), Pass::Depth).frame(at, 1.0);
    let relative = compositor(base_scene(), Pass::Relative).frame(at, 1.0);
    let grey = |f: &Frame, x: u32, y: u32| pixel(f, x, y)[0];
    assert!(grey(&depth, 160, 90) > grey(&depth, 110, 90));
    assert!(grey(&relative, 160, 90) > grey(&relative, 110, 90));
    // Floor comes closer toward bottom of frame.
    let rows: Vec<u8> = (145..180)
        .step_by(5)
        .map(|y| grey(&depth, 160, y))
        .collect();
    assert!(rows.windows(2).all(|p| p[1] >= p[0]), "{rows:?}");
    assert_eq!(Pass::parse("relative"), Some(Pass::Relative));
    assert_eq!(Pass::Relative.name(), "relative");
    assert_ne!(
        compositor(base_scene(), Pass::Relative).frame_key(at, 1.0),
        compositor(base_scene(), Pass::Depth).frame_key(at, 1.0)
    );
}

#[test]
fn normals_clay_and_cue_passes_reflect_3d_orientation_and_identity() {
    let at = Rate::FPS_24.time_of(3);
    let normals = compositor(base_scene(), Pass::Normals).frame(at, 1.0);
    let near = |a: [u8; 3], b: [u8; 3]| a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= 4);
    // Front face of near_box faces the camera (+Z toward eye -> [128, 128, 255]).
    assert!(
        near(pixel(&normals, 160, 90), [128, 128, 255]),
        "{:?}",
        pixel(&normals, 160, 90)
    );

    // Tilted plane normals flip X sign between +40 deg and -40 deg yaw.
    let turned = |deg: f64| {
        let mut phys = PhysicsSystem {
            ground_y: None,
            ..PhysicsSystem::default()
        };
        phys.domains.push(PhysicsDomainSpec::VisualMesh {
            id: "side".into(),
            asset_path: None,
            geo_graph: Some(box_graph([1.2, 1.2, 0.05])),
            pose: Se3::new(
                Quat::from_axis_angle([0.0, 1.0, 0.0], deg.to_radians()),
                [0.0; 3],
            ),
            scale: [1.0; 3],
            is_environment_shell: false,
            material_override: None,
            props: None,
        });
        phys.sensors.push(SensorDecl {
            id: "cam".into(),
            kind: SensorKind::Camera,
            pose: Se3::from_translation([0.0, 0.0, 2.5]),
            fov_y_deg: Some(50.0),
            ..SensorDecl::default()
        });
        pixel(&compositor(phys, Pass::Normals).frame(at, 1.0), 160, 90)
    };
    let (a, b) = (turned(40.0), turned(-40.0));
    assert!((a[0] > 128) != (b[0] > 128), "{a:?} vs {b:?}");

    // Clay strips surface albedo; Cue preserves clip identity hue while shading by 3D facing.
    let ball = |rgb: [f64; 3]| {
        let mut phys = PhysicsSystem {
            ground_y: None,
            ..PhysicsSystem::default()
        };
        phys.domains.push(PhysicsDomainSpec::VisualMesh {
            id: "ball".into(),
            asset_path: None,
            geo_graph: Some(sphere_graph(0.7)),
            pose: Se3::IDENTITY,
            scale: [1.0; 3],
            is_environment_shell: false,
            material_override: None,
            props: Some(Box::new(VisualMeshProps {
                color_rgb: Some(rgb),
                ..VisualMeshProps::default()
            })),
        });
        phys.sensors.push(SensorDecl {
            id: "cam".into(),
            kind: SensorKind::Camera,
            pose: Se3::from_translation([0.0, 0.0, 2.5]),
            fov_y_deg: Some(50.0),
            ..SensorDecl::default()
        });
        phys
    };
    let red_clay = compositor(ball([0.9, 0.05, 0.05]), Pass::Clay).frame(at, 1.0);
    let blue_clay = compositor(ball([0.05, 0.1, 0.9]), Pass::Clay).frame(at, 1.0);
    assert_eq!(
        red_clay.rgba, blue_clay.rgba,
        "clay must ignore surface color"
    );
    let ul = pixel(&red_clay, 142, 72);
    let lr = pixel(&red_clay, 178, 108);
    assert!(
        ul[0].abs_diff(ul[1]) <= 1 && ul[1].abs_diff(ul[2]) <= 1,
        "{ul:?}"
    );
    assert!(ul[0] > lr[0] + 10, "ul={ul:?} lr={lr:?}");

    let red_cue = compositor(ball([0.9, 0.05, 0.05]), Pass::Cue).frame(at, 1.0);
    let blue_cue = compositor(ball([0.05, 0.1, 0.9]), Pass::Cue).frame(at, 1.0);
    assert_eq!(
        red_cue.rgba, blue_cue.rgba,
        "cue depends on identity, not albedo"
    );
    let cue_ul = pixel(&red_cue, 142, 72);
    let cue_lr = pixel(&red_cue, 178, 108);
    let lum = |p: [u8; 3]| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]);
    assert!(
        lum(cue_ul) > lum(cue_lr) + 15,
        "ul={cue_ul:?} lr={cue_lr:?}"
    );
}
