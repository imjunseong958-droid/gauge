//! Inspector pure-data projection and protocol EditOp tests.

use editor_state::inspector::{
    bounds_label, current_bpm, manifold_badge, op_add_track_fx, op_set_bus_send,
    op_set_sequence_tempo, op_set_sequence_warp, op_set_track_send, op_set_track_solo,
    spreadsheet_rows, warp_summary, GeoAttrClass,
};
use editor_state::model::{
    GeoSpreadsheet, SequenceInfo, ViewTempo, ViewTempoPoint, ViewWarp, ViewWarpKnot,
};
use serde_json::json;

#[test]
fn phase8_audio_timing_edit_ops_round_trip_to_protocol_schema() {
    let solo = op_set_track_solo("A1", true, Some("s1"));
    let solo_json = serde_json::to_value(&solo).unwrap();
    assert_eq!(solo_json["op"], "set-track");
    assert_eq!(solo_json["track"], "A1");
    assert_eq!(solo_json["solo"], true);

    let fx = op_add_track_fx("A1", "audio.kernel@1", Some("s1"));
    let fx_json = serde_json::to_value(&fx).unwrap();
    assert_eq!(fx_json["op"], "track-fx-add");
    assert_eq!(fx_json["params"]["code"], "vec2(left, right)");

    let send = op_set_track_send("A1", "verb", -6.0, true, Some("s1"));
    let send_json = serde_json::to_value(&send).unwrap();
    assert_eq!(send_json["op"], "track-send-set");
    assert_eq!(send_json["to"], "verb");
    assert_eq!(send_json["preFader"], true);

    let bus_send = op_set_bus_send("stem", "verb", -12.0, false, Some("s1"));
    let bus_json = serde_json::to_value(&bus_send).unwrap();
    assert_eq!(bus_json["op"], "bus-send-set");
    assert_eq!(bus_json["bus"], "stem");

    let tempo = op_set_sequence_tempo(Some(128.0), Some("s1"));
    let tempo_json = serde_json::to_value(&tempo).unwrap();
    assert_eq!(tempo_json["op"], "set-sequence");
    assert_eq!(tempo_json["tempo"], 128.0);

    let warp = op_set_sequence_warp(Some(0.5), 4.0, Some("s1"));
    let warp_json = serde_json::to_value(&warp).unwrap();
    assert_eq!(warp_json["warp"]["knots"][1]["world"], 2.0);
    assert_eq!(warp_json["warp"]["afterRate"], 0.5);
}

#[test]
fn phase8_warp_and_tempo_summaries_reflect_sequence_state() {
    let seq = SequenceInfo {
        id: "s1".to_owned(),
        tempo: Some(ViewTempo {
            points: vec![ViewTempoPoint {
                beat: 0.0,
                bpm: 132.0,
            }],
        }),
        warp: Some(ViewWarp {
            knots: vec![
                ViewWarpKnot {
                    obs: 0.0,
                    world: 0.0,
                    interp: "linear".to_owned(),
                },
                ViewWarpKnot {
                    obs: 4.0,
                    world: 2.0,
                    interp: "linear".to_owned(),
                },
            ],
            before_rate: 0.5,
            after_rate: 0.5,
        }),
        ..Default::default()
    };
    assert_eq!(current_bpm(&seq), Some(132.0));
    assert_eq!(warp_summary(&seq), "0.50× · 2 knots");
}

#[test]
fn phase8_spreadsheet_projection_exposes_all_four_attribute_classes() {
    let json_sheet = json!({
        "point_count": 42,
        "vertex_count": 240,
        "prim_count": 80,
        "polygon_count": 80,
        "polyline_count": 0,
        "bounds": [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        "manifold": {
            "point_count": 42,
            "edge_count": 120,
            "face_count": 80,
            "watertight": true,
            "boundary_edges": 0,
            "non_manifold_edges": 0,
            "inconsistent_winding_edges": 0,
            "euler_characteristic": 2
        },
        "content_hash": "abc123",
        "detail": { "subdiv": { "type": "int", "value": 2 } },
        "point_attrs": [{ "name": "P", "attr_type": "vec3", "len": 42, "sample": [{ "type": "vec3", "value": [0.0, 0.5, 0.0] }] }],
        "vertex_attrs": [{ "name": "uv", "attr_type": "vec2", "len": 240, "sample": [{ "type": "vec2", "value": [0.5, 0.5] }] }],
        "prim_attrs": [{ "name": "area", "attr_type": "float", "len": 80, "sample": [{ "type": "float", "value": 0.125 }] }],
        "point_groups": [{ "name": "top", "active": 12, "total": 42 }],
        "prim_groups": []
    });
    let sheet: GeoSpreadsheet = serde_json::from_value(json_sheet).unwrap();
    assert_eq!(manifold_badge(&sheet), "Watertight · χ=2");
    assert!(bounds_label(&sheet).contains("0.50"));
    assert_eq!(spreadsheet_rows(&sheet, GeoAttrClass::Detail).len(), 1);
    assert_eq!(spreadsheet_rows(&sheet, GeoAttrClass::Primitive).len(), 1);
    assert_eq!(spreadsheet_rows(&sheet, GeoAttrClass::Point).len(), 2); // P + group:top
    assert_eq!(spreadsheet_rows(&sheet, GeoAttrClass::Vertex).len(), 1);
}
