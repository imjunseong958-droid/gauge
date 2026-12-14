use kerf_world::scene_glb::{run_scene_request, SceneRequest};
use serde_json::json;

#[test]
fn geo_graph_pipeline_runs_wrangle_vdb_fracture_and_writes_valid_glb() {
    let tmp = tempfile::tempdir().unwrap();
    let req_json = json!({
        "op": "geo",
        "name": "fractured_rock",
        "out": "rock.glb",
        "constraints_out": "constraints.json",
        "split_by": "piece",
        "graph": {
            "output": "shards",
            "nodes": [
                { "id": "base", "op": "seed_icosphere", "radius": 1.0, "subdivisions": 2 },
                {
                    "id": "sculpt",
                    "op": "wrangle",
                    "input": "base",
                    "code": "P + N * (p0 * sin(P.x * 4.0) * cos(P.y * 3.0))",
                    "target": "P",
                    "params": [0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                },
                { "id": "vdb_rock", "op": "vdb_from_geo", "input": "sculpt", "voxel_size": 0.14 },
                { "id": "vdb_s", "op": "vdb_smooth", "input": "vdb_rock", "iterations": 1, "strength": 0.4 },
                { "id": "remesh", "op": "vdb_to_geo", "input": "vdb_s" },
                { "id": "shards", "op": "voronoi_fracture", "input": "remesh", "count": 5, "seed": 7 }
            ]
        }
    });

    let req: SceneRequest = serde_json::from_value(req_json).unwrap();
    let answer = run_scene_request(&req, tmp.path()).unwrap();
    let report: serde_json::Value = serde_json::from_str(&answer).unwrap();

    assert_eq!(report["piece_count"].as_u64(), Some(5));
    assert!(report["bytes"].as_u64().unwrap() > 1000);
    assert!(report["constraints"].as_array().unwrap().len() >= 4);
    assert!(tmp.path().join("constraints.json").is_file());

    // Verify binary .glb parses cleanly with 1 parent group + 5 shard mesh nodes.
    let glb_bytes = std::fs::read(tmp.path().join("rock.glb")).unwrap();
    let parsed = kerf_geom::glb::Glb::parse(&glb_bytes).unwrap();
    let gltf: serde_json::Value = serde_json::from_slice(parsed.json).unwrap();
    assert_eq!(gltf["nodes"].as_array().unwrap().len(), 6);
    assert_eq!(gltf["meshes"].as_array().unwrap().len(), 5);
    assert!(gltf["asset"]["extras"]["kerf_geo_hash"].is_string());
    assert!(gltf["asset"]["extras"]["fracture_constraints"].is_array());
}
