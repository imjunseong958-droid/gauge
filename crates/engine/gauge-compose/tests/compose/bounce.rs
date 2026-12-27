//! Unified Layer-P radiative transport (`SimEnv` Split-RC 3D GI + indirect specular + direct sum
//! conservation), `LightKind::Bounce` gating (`has_indirect_light`), and `VisualMesh` PBR/albedo
//! radiance decomposition.

use gauge_compose::{Accel, ComposeOptions, Compositor};
use gauge_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
use gauge_geom::lie::Se3;
use gauge_model::world::{
    ColliderDecl, LightDecl, LightKind, ObserverCut, OutputGraph, PhysicsDomainSpec, PhysicsSystem,
    SensorDecl, SensorKind, SpatialFrame, VisualMeshProps, World,
};
use gauge_model::{Catalog, ColorSpace, Id, Project, Rate, Sequence, Time};

const SIZE: (usize, usize) = (96, 64);

fn sphere_graph(radius: f64) -> GeoGraphSpec {
    GeoGraphSpec {
        nodes: vec![GeoNode {
            id: "s".into(),
            op: GeoOp::SeedSphere {
                radius,
                subdivisions: 2,
            },
        }],
        output: "s".into(),
    }
}

fn srgb_to_lin(v: u8) -> f64 {
    let s = f64::from(v) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn compositor(phys: PhysicsSystem) -> Compositor {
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
    let mut project = Project::new("bounce");
    project.sequences.push(Sequence {
        id: Id::new("s1").unwrap(),
        name: "s1".into(),
        rate: Rate::FPS_24,
        drop_frame: false,
        width: SIZE.0 as u32,
        height: SIZE.1 as u32,
        sample_rate: 48_000,
        color: ColorSpace::Rec709,
        start: Time::ZERO,
        metres: None,
        tracks: Vec::new(),
        markers: Vec::new(),
        world: Some(world),
        warp: None,
    });
    Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .expect("composes")
}

/// Cornell-style static RigidBody room so `SimEnv`'s Split-RC 3D GI transport shades indirect
/// diffuse + specular bounce between red/green walls and central block.
fn cornell_room(with_bounce_light: bool) -> PhysicsSystem {
    let mut phys = PhysicsSystem {
        gravity: [0.0, 0.0, 0.0],
        ground_y: None,
        substeps: 1,
        ..PhysicsSystem::default()
    };
    let mut wall = |id: &str, half: [f64; 3], pos: [f64; 3], color: [f32; 3]| {
        phys.domains.push(PhysicsDomainSpec::RigidBody {
            id: id.into(),
            pose: Se3::from_translation(pos),
            linear_vel: [0.0; 3],
            angular_vel: [0.0; 3],
            mass: 0.0,
            restitution: 0.1,
            friction: 0.5,
            collider: ColliderDecl::Box { half_extents: half },
            color,
            is_static: true,
        });
    };
    wall("floor", [1.5, 0.08, 1.5], [0.0, -0.9, 0.0], [0.8, 0.8, 0.8]);
    wall(
        "ceiling",
        [1.5, 0.08, 1.5],
        [0.0, 0.9, 0.0],
        [0.8, 0.8, 0.8],
    );
    wall("back", [1.5, 1.0, 0.08], [0.0, 0.0, -1.2], [0.8, 0.8, 0.8]);
    wall(
        "left",
        [0.08, 1.0, 1.5],
        [-1.1, 0.0, 0.0],
        [0.85, 0.12, 0.12],
    );
    wall(
        "right",
        [0.08, 1.0, 1.5],
        [1.1, 0.0, 0.0],
        [0.12, 0.85, 0.12],
    );
    wall(
        "block",
        [0.3, 0.4, 0.3],
        [0.0, -0.45, -0.2],
        [0.82, 0.82, 0.82],
    );
    phys.lights.push(LightDecl {
        id: "sun".into(),
        kind: LightKind::Directional,
        pose: Se3::from_translation([0.5, 0.9, 0.6]),
        intensity: 1.8,
        shadow: true,
        shadow_strength: Some(1.0),
        ..LightDecl::default()
    });
    if with_bounce_light {
        phys.lights.push(LightDecl {
            id: "gi".into(),
            kind: LightKind::Bounce,
            intensity: 1.0,
            ..LightDecl::default()
        });
    }
    phys.sensors.push(SensorDecl {
        id: "cam".into(),
        kind: SensorKind::Camera,
        pose: Se3::from_translation([0.0, 0.0, 2.2]),
        fov_y_deg: Some(55.0),
        ..SensorDecl::default()
    });
    phys
}

#[test]
fn sim_env_split_rc_radiance_parts_sum_to_total_and_bounce_gates_indirect_flag() {
    let direct_only = compositor(cornell_room(false));
    assert!(!direct_only.has_indirect_light());

    let gi_comp = compositor(cornell_room(true));
    assert!(gi_comp.has_indirect_light());

    let t = Rate::FPS_24.time_of(1);
    let whole = gi_comp.scene_radiance(t, 1.0);
    let parts = gi_comp.scene_radiance_parts(t, 1.0);
    assert_eq!(parts.direct.alpha, whole.alpha);
    for (i, &w) in whole.rgb.iter().enumerate() {
        let sum = parts.direct.rgb[i]
            + parts.indirect_diffuse[i]
            + parts.indirect_specular[i]
            + parts.volume[i]
            + parts.subsurface[i];
        assert!(
            (sum - w).abs() < 1e-3 * w.max(1.0),
            "pixel channel {i}: sum={sum} vs whole={w}"
        );
    }
    assert!(
        parts.direct.rgb.iter().any(|&v| v > 0.05),
        "expected non-zero direct radiance"
    );
    assert!(
        parts.indirect_diffuse.iter().any(|&v| v > 0.005),
        "expected non-zero Split-RC indirect diffuse radiance"
    );
    assert!(
        parts.albedo.iter().any(|&v| v > 0.5),
        "expected non-zero surface albedo"
    );
}

#[test]
fn visual_mesh_radiance_parts_expose_exact_albedo_roughness_metallic_and_emissive() {
    let mut phys = PhysicsSystem {
        gravity: [0.0, 0.0, 0.0],
        ground_y: None,
        ..PhysicsSystem::default()
    };
    let own = srgb_to_lin(0xbb);
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "ball".into(),
        asset_path: None,
        geo_graph: Some(sphere_graph(0.65)),
        pose: Se3::IDENTITY,
        scale: [1.0; 3],
        is_environment_shell: false,
        material_override: None,
        props: Some(Box::new(VisualMeshProps {
            color_rgb: Some([own; 3]),
            roughness: Some(0.4),
            metallic: Some(0.25),
            emissive: Some(2.0),
            ..VisualMeshProps::default()
        })),
    });
    phys.lights.push(LightDecl {
        id: "gi".into(),
        kind: LightKind::Bounce,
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

    let comp = compositor(phys);
    let t = Rate::FPS_24.time_of(2);
    let parts = comp.scene_radiance_parts(t, 1.0);
    let center = (SIZE.1 / 2) * SIZE.0 + (SIZE.0 / 2);
    assert!((parts.direct.alpha[center] - 1.0).abs() < 1e-4);
    let alb = &parts.albedo[center * 3..center * 3 + 3];
    for c in alb {
        assert!((f64::from(*c) - own * 0.75).abs() < 1e-3, "albedo={alb:?}");
    }
    let pbr = &parts.pbr[center * 4..center * 4 + 4];
    assert!(
        (pbr[0] - 0.4).abs() < 1e-3
            && (pbr[1] - 0.25).abs() < 1e-3
            && (pbr[2] - 1.0).abs() < 1e-3
            && (f64::from(pbr[3]) - own * 2.0).abs() < 1e-3,
        "pbr={pbr:?}"
    );
    // Uncovered corner pixels carry NaN PBR finish.
    assert!(parts.pbr[..4].iter().all(|v| v.is_nan()));
}
