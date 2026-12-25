//! Integration tests for Houdini-style declarative DOP simulations (`gauge scene`, `op: "sim"`):
//! 1. SOP Voronoi Fracture -> RBD Fracture DOP with glue bonds + blast impulse -> animated `.usda`
//!    (`xformOp:transform.timeSamples`).
//! 2. SOP Grid -> IPC Cloth DOP over spherical obstacle -> penetration-free `.usda`.

use gauge_world::scene_glb::{run_scene_request, SceneRequest};
use serde_json::json;

#[test]
fn rbd_fracture_dop_breaks_bonds_and_exports_time_sampled_usda() {
    let tmp = tempfile::tempdir().unwrap();
    let req_json = json!({
        "op": "sim",
        "solver": "rbd_fracture",
        "name": "pillar_smash",
        "usd_out": "pillar_smash.usda",
        "frames": 12,
        "fps": 24.0,
        "substeps": 4,
        "density": 2400.0,
        "gravity": [0.0, -9.81, 0.0],
        "ground_y": -2.0,
        "glue_strength": 50.0,
        "impulses": [
            { "frame": 1, "point": [0.0, 0.0, 0.0], "radius": 2.5, "impulse": [12000.0, 2000.0, 0.0] }
        ],
        "graph": {
            "output": "shards",
            "nodes": [
                { "id": "box", "op": "seed_box", "size": [1.2, 1.2, 1.2], "divs": [1, 1, 1] },
                { "id": "shards", "op": "voronoi_fracture", "input": "box", "count": 5, "seed": 11 }
            ]
        }
    });

    let req: SceneRequest = serde_json::from_value(req_json).unwrap();
    let out = run_scene_request(&req, tmp.path()).unwrap();
    let rep: serde_json::Value = serde_json::from_str(&out).unwrap();

    assert_eq!(rep["solver"].as_str(), Some("rbd_fracture"));
    assert_eq!(rep["piece_count"].as_u64(), Some(5));
    assert!(rep["initial_bonds"].as_u64().unwrap() >= 4);
    assert!(
        rep["broken_bonds"].as_u64().unwrap() >= 1,
        "blast impulse should shatter glue bonds: {rep}"
    );
    assert!(rep["max_speed"].as_f64().unwrap() > 1.0);
    assert!(rep["usd_bytes"].as_u64().unwrap() > 1000);

    let usda = std::fs::read_to_string(tmp.path().join("pillar_smash.usda")).unwrap();
    assert!(usda.starts_with("#usda 1.0"));
    assert!(usda.contains("startTimeCode = 0.0"));
    assert!(usda.contains("endTimeCode = 11.0"));
    assert!(usda.contains("matrix4d xformOp:transform.timeSamples = {"));
    let parsed_meshes = gauge_interchange::usd::read_usda_meshes(&usda).unwrap();
    assert_eq!(parsed_meshes.len(), 5);
}

#[test]
fn ipc_cloth_dop_drapes_without_penetrating_sphere_and_exports_usda() {
    let tmp = tempfile::tempdir().unwrap();
    let req_json = json!({
        "op": "sim",
        "solver": "ipc_cloth",
        "name": "silk_drape",
        "usd_out": "silk_drape.usda",
        "frames": 6,
        "fps": 24.0,
        "substeps": 2,
        "gravity": [0.0, -9.81, 0.0],
        "stretch_stiffness": 10.0,
        "bending_stiffness": 0.1,
        "d_hat": 0.05,
        "kappa": 800.0,
        "enable_self_collision": false,
        "obstacles": [
            { "kind": "sphere", "center": [0.0, 0.0, 0.0], "radius": 0.45 }
        ],
        "graph": {
            "output": "sheet",
            "nodes": [
                { "id": "grid", "op": "seed_grid", "width": 1.2, "depth": 1.2, "rows": 4, "cols": 4 },
                { "id": "sheet", "op": "transform", "input": "grid", "translate": [0.0, 0.52, 0.0] }
            ]
        }
    });

    let req: SceneRequest = serde_json::from_value(req_json).unwrap();
    let out = run_scene_request(&req, tmp.path()).unwrap();
    let rep: serde_json::Value = serde_json::from_str(&out).unwrap();

    assert_eq!(rep["solver"].as_str(), Some("ipc_cloth"));
    let clearance = rep["min_obstacle_clearance"].as_f64().unwrap();
    assert!(
        clearance > 0.0,
        "IPC cloth must remain strictly collision-free outside sphere: clearance={clearance}"
    );
    assert!(
        rep["min_y"].as_f64().unwrap() < 0.50,
        "cloth corners should drape downward under gravity: min_y={}",
        rep["min_y"]
    );
    let usda = std::fs::read_to_string(tmp.path().join("silk_drape.usda")).unwrap();
    let meshes = gauge_interchange::usd::read_usda_meshes(&usda).unwrap();
    assert_eq!(meshes.len(), 1);
    assert_eq!(meshes[0].1.point_count(), 25);
}

#[test]
fn smoke_fluid_dop_simulates_pyro_and_renders_acescg_volumetric_exr() {
    let tmp = tempfile::tempdir().unwrap();
    let req_json = json!({
        "op": "sim",
        "solver": "smoke_fluid",
        "name": "torch_plume",
        "usd_out": "torch_plume.usda",
        "exr_out": "torch_plume.exr",
        "dims": [16, 24, 16],
        "voxel_size": 0.1,
        "origin": [-0.8, 0.0, -0.8],
        "frames": 8,
        "fps": 24.0,
        "substeps": 2,
        "buoyancy_beta": 0.015,
        "vorticity_confinement": 1.6,
        "emitters": [
            {
                "center": [0.0, 0.4, 0.0],
                "radius": 0.3,
                "density_rate": 5.0,
                "temperature": 2100.0,
                "fuel_rate": 1.5,
                "velocity": [0.0, 0.6, 0.0]
            }
        ],
        "render": {
            "width": 64,
            "height": 64,
            "camera_pos": [0.0, 1.0, 2.8],
            "camera_target": [0.0, 0.8, 0.0],
            "shadow_steps": 8
        }
    });

    let req: SceneRequest = serde_json::from_value(req_json).unwrap();
    let out = run_scene_request(&req, tmp.path()).unwrap();
    let rep: serde_json::Value = serde_json::from_str(&out).unwrap();

    assert_eq!(rep["solver"].as_str(), Some("smoke_fluid"));
    assert!(rep["active_volume_blocks"].as_u64().unwrap() > 0);
    assert!(rep["exr_bytes"].as_u64().unwrap() > 1000);
    assert!(
        rep["volume_stats"]["occupied_pixels"].as_u64().unwrap() > 50,
        "volumetric raymarch must hit the rising smoke/fire plume: {rep}"
    );
    assert!(
        rep["volume_stats"]["max_alpha"].as_f64().unwrap() > 0.1,
        "Beer-Lambert optical extinction must produce visible alpha: {rep}"
    );
    assert!(
        rep["volume_stats"]["max_emission"].as_f64().unwrap() > 0.01,
        "hot combustion plume must produce ACEScg blackbody fire emission: {rep}"
    );

    let exr_bytes = std::fs::read(tmp.path().join("torch_plume.exr")).unwrap();
    let decoded = gauge_interchange::exr::read_exr(&exr_bytes).unwrap();
    assert_eq!(decoded.width, 64);
    assert_eq!(decoded.height, 64);
    for ch in ["R", "G", "B", "A", "depth.Z", "density", "emission"] {
        assert!(
            decoded.channels.contains_key(ch),
            "missing volumetric EXR channel `{ch}`"
        );
    }

    let usda = std::fs::read_to_string(tmp.path().join("torch_plume.usda")).unwrap();
    assert!(usda.contains("def Volume"));
    assert!(usda.contains("torch_plume.gvdb"));
    assert!(usda.contains("density"));
    assert!(usda.contains("temperature"));
    let gvdb_bytes = std::fs::read(tmp.path().join("torch_plume.gvdb")).unwrap();
    let gvdb = gauge_interchange::gvdb::read_gvdb(&gvdb_bytes).unwrap();
    assert!(gvdb.get("density").unwrap().active_block_count() > 0);
    assert!(gvdb.get("temperature").unwrap().active_block_count() > 0);
}

#[test]
fn inverse_design_bilevel_adjoint_recovers_gravity_compensated_wrangle_params() {
    let tmp = tempfile::tempdir().unwrap();
    // Under gravity g_y = -9.81 and anchor stiffness k = 50, every vertex sags by g_y / k = -0.1962.
    // The bi-level IFT adjoint + Dual-Number Wrangle Jacobian + L-BFGS must automatically discover
    // the gravity-precompensated Wrangle shift p1 ~ 1.0 + 0.1962 = 1.1962 and scale p3 so the
    // settled elastic equilibrium lands squarely on target_centroid & target_rms_extent!
    let req_json = json!({
        "op": "inverse_design",
        "name": "precompensated_arch",
        "usd_out": "precompensated_arch.usda",
        "wrangle": "vec4(P.x * p3 + p0, P.y * p4 + p1, P.z * p5 + p2, 1.0)",
        "init_params": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        "optimize_params": [0, 1, 2, 3, 4, 5],
        "target_centroid": [0.25, 1.0, -0.15],
        "target_rms_extent": [0.75, 0.6, 0.5],
        "physics": {
            "gravity": [0.0, -9.81, 0.0],
            "anchor_stiffness": 50.0,
            "edge_stiffness": 15.0
        },
        "max_iters": 40,
        "grad_tol": 1e-6,
        "graph": {
            "output": "box",
            "nodes": [
                { "id": "box", "op": "seed_box", "size": [1.0, 1.0, 1.0], "divs": [2, 2, 2] }
            ]
        }
    });

    let req: SceneRequest = serde_json::from_value(req_json).unwrap();
    let out = run_scene_request(&req, tmp.path()).unwrap();
    let rep: serde_json::Value = serde_json::from_str(&out).unwrap();

    assert_eq!(rep["used_implicit_adjoint"].as_bool(), Some(true));
    let init_loss = rep["initial_loss"].as_f64().unwrap();
    let final_loss = rep["final_loss"].as_f64().unwrap();
    assert!(
        final_loss < init_loss * 1e-6 && final_loss < 1e-8,
        "bi-level IFT adjoint + L-BFGS must converge tightly: init={init_loss}, final={final_loss}, rep={rep}"
    );
    // Check gravity precompensation on p1: target_y (1.0) - g_y / k (-0.1962) = 1.1962.
    let p1 = rep["optimized_params"][1].as_f64().unwrap();
    assert!(
        (p1 - (1.0 + 9.81 / 50.0)).abs() < 1e-3,
        "rest-shape y-offset p1 should precompensate gravity sag: got p1={p1}"
    );
    let centroid = rep["final_centroid"].as_array().unwrap();
    assert!((centroid[0].as_f64().unwrap() - 0.25).abs() < 1e-3);
    assert!((centroid[1].as_f64().unwrap() - 1.0).abs() < 1e-3);
    assert!((centroid[2].as_f64().unwrap() + 0.15).abs() < 1e-3);

    let usda = std::fs::read_to_string(tmp.path().join("precompensated_arch.usda")).unwrap();
    let parsed = gauge_interchange::usd::read_usda_meshes(&usda).unwrap();
    assert_eq!(parsed.len(), 1);
}

#[test]
fn mpm_continuum_dop_simulates_liquid_and_reconstructs_watertight_usda_and_gvdb() {
    let tmp = tempfile::tempdir().unwrap();
    let req_json = json!({
        "op": "sim",
        "solver": "mpm",
        "name": "liquid_drop",
        "usd_out": "liquid_drop.usda",
        "gvdb_out": "liquid_drop.gvdb",
        "material": { "kind": "liquid", "bulk_modulus": 300.0, "gamma": 3.0, "viscosity": 0.04 },
        "dims": [20, 20, 20],
        "voxel_size": 0.1,
        "origin": [-1.0, 0.0, -1.0],
        "particle_spacing": 0.075,
        "density": 1000.0,
        "frames": 8,
        "fps": 24.0,
        "gravity": [0.0, -9.81, 0.0],
        "boundary_friction": 0.15,
        "graph": {
            "output": "drop",
            "nodes": [
                { "id": "cube", "op": "seed_box", "size": [0.45, 0.45, 0.45], "divs": [1, 1, 1] },
                { "id": "drop", "op": "transform", "input": "cube", "translate": [0.0, 0.9, 0.0] }
            ]
        }
    });

    let req: SceneRequest = serde_json::from_value(req_json).unwrap();
    let out = run_scene_request(&req, tmp.path()).unwrap();
    let rep: serde_json::Value = serde_json::from_str(&out).unwrap();

    assert_eq!(rep["solver"].as_str(), Some("mpm"));
    assert!(rep["piece_count"].as_u64().unwrap() >= 100);
    assert!(rep["active_volume_blocks"].as_u64().unwrap() > 0);
    assert!(rep["usd_bytes"].as_u64().unwrap() > 500);

    let usda = std::fs::read_to_string(tmp.path().join("liquid_drop.usda")).unwrap();
    let meshes = gauge_interchange::usd::read_usda_meshes(&usda).unwrap();
    assert_eq!(meshes.len(), 1);
    assert!(meshes[0].1.point_count() >= 40);

    let gvdb_bytes = std::fs::read(tmp.path().join("liquid_drop.gvdb")).unwrap();
    let gvdb = gauge_interchange::gvdb::read_gvdb(&gvdb_bytes).unwrap();
    assert!(gvdb.get("density").unwrap().active_block_count() > 0);
}

#[test]
fn articulation_urdf_dop_simulates_pd_arm_and_exports_usdskel() {
    let tmp = tempfile::tempdir().unwrap();
    let urdf = r#"<?xml version="1.0"?>
<robot name="demo_arm">
  <link name="base">
    <inertial><mass value="5.0"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
    <visual><geometry><box size="0.2 0.2 0.2"/></geometry></visual>
  </link>
  <link name="arm">
    <inertial><origin xyz="0.5 0 0"/><mass value="1.5"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
    <visual><origin xyz="0.5 0 0"/><geometry><box size="1.0 0.08 0.08"/></geometry></visual>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="arm"/>
    <origin xyz="0 0.2 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="150" velocity="8"/>
  </joint>
</robot>"#;

    let req_json = json!({
        "op": "sim",
        "solver": "articulation",
        "name": "demo_arm",
        "usd_out": "demo_arm.usda",
        "urdf_xml": urdf,
        "initial_q": [0.0],
        "target_q": [0.9],
        "kp": 160.0,
        "kd": 24.0,
        "max_effort": 150.0,
        "frames": 18,
        "fps": 24.0,
        "substeps": 8
    });
    let req: SceneRequest = serde_json::from_value(req_json).unwrap();
    let out = run_scene_request(&req, tmp.path()).unwrap();
    let rep: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(rep["solver"].as_str(), Some("articulation"));
    assert_eq!(rep["piece_count"].as_u64(), Some(2));
    assert!(rep["usd_bytes"].as_u64().unwrap() > 200);

    let usda = std::fs::read_to_string(tmp.path().join("demo_arm.usda")).unwrap();
    let roots = gauge_interchange::usd::read_usda_skel_roots(&usda).unwrap();
    assert_eq!(roots.len(), 1);
    assert_eq!(roots[0].skeleton.joints, vec!["base", "base/shoulder"]);
    assert_eq!(roots[0].animation.as_ref().unwrap().samples.len(), 18);
    assert_eq!(roots[0].meshes.len(), 1);
}

#[test]
fn cosserat_rod_dop_simulates_hanging_cable_and_exports_basis_curves() {
    let tmp = tempfile::tempdir().unwrap();
    let req_json = json!({
        "op": "sim",
        "solver": "cosserat_rod",
        "name": "cable",
        "usd_out": "cable.usda",
        "start": [0.0, 1.0, 0.0],
        "end": [1.0, 1.0, 0.0],
        "segments": 10,
        "pinned_nodes": [0],
        "frames": 16,
        "fps": 24.0,
        "substeps": 8,
        "ground_y": -0.5
    });
    let req: SceneRequest = serde_json::from_value(req_json).unwrap();
    let out = run_scene_request(&req, tmp.path()).unwrap();
    let rep: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(rep["solver"].as_str(), Some("cosserat_rod"));
    assert_eq!(rep["piece_count"].as_u64(), Some(11));
    assert!(
        rep["min_y"].as_f64().unwrap() < 0.85,
        "cable tip should sag under gravity"
    );
    let usda = std::fs::read_to_string(tmp.path().join("cable.usda")).unwrap();
    assert!(usda.contains("def BasisCurves \"cable\""));
}

#[test]
fn coupled_multiphysics_dop_pours_mpm_into_cup_with_zero_momentum_residual() {
    let tmp = tempfile::tempdir().unwrap();
    let req_json = json!({
        "op": "sim",
        "solver": "coupled",
        "name": "cup_pour",
        "usd_out": "cup_pour.usda",
        "solids": [
            {
                "name": "cup",
                "shape": {
                    "kind": "cup",
                    "outer_radius": 0.22,
                    "inner_radius": 0.16,
                    "height": 0.30,
                    "bottom_thickness": 0.05
                },
                "position": [0.0, 0.05, 0.0],
                "kinematic": true
            }
        ],
        "mpm": {
            "graph": {
                "output": "drop",
                "nodes": [
                    { "id": "cube", "op": "seed_box", "size": [0.16, 0.12, 0.16], "divs": [1, 1, 1] },
                    { "id": "drop", "op": "transform", "input": "cube", "translate": [0.0, 0.20, 0.0] }
                ]
            },
            "material": { "kind": "liquid", "bulk_modulus": 300.0, "gamma": 3.0, "viscosity": 0.02 },
            "dims": [16, 16, 16],
            "voxel_size": 0.05,
            "origin": [-0.4, 0.0, -0.4],
            "particle_spacing": 0.04,
            "density": 1000.0
        },
        "frames": 8,
        "fps": 24.0,
        "substeps": 4,
        "ground_y": 0.0
    });
    let req: SceneRequest = serde_json::from_value(req_json).unwrap();
    let out = run_scene_request(&req, tmp.path()).unwrap();
    let rep: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(rep["solver"].as_str(), Some("coupled"));
    assert!(rep["piece_count"].as_u64().unwrap() > 10);
    assert!(
        rep["momentum_residual"].as_f64().unwrap() < 1e-9,
        "coupled MPM Newton 3rd-law residual must vanish, got {:?}",
        rep["momentum_residual"]
    );
    let usda = std::fs::read_to_string(tmp.path().join("cup_pour.usda")).unwrap();
    assert!(usda.contains("def Mesh \"mpm_surface\""));
}
