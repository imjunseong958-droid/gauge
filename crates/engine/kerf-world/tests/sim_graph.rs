//! Integration tests for Houdini-style declarative DOP simulations (`kerf scene`, `op: "sim"`):
//! 1. SOP Voronoi Fracture -> RBD Fracture DOP with glue bonds + blast impulse -> animated `.usda`
//!    (`xformOp:transform.timeSamples`).
//! 2. SOP Grid -> IPC Cloth DOP over spherical obstacle -> penetration-free `.usda`.

use kerf_world::scene_glb::{run_scene_request, SceneRequest};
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
    let parsed_meshes = kerf_interchange::usd::read_usda_meshes(&usda).unwrap();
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
    let meshes = kerf_interchange::usd::read_usda_meshes(&usda).unwrap();
    assert_eq!(meshes.len(), 1);
    assert_eq!(meshes[0].1.point_count(), 25);
}
