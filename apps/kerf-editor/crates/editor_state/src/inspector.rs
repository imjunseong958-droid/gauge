//! Pure, GPUI-free state, typed `EditOp` builders, and 4-class Geometry Spreadsheet table
//! projections for the unified editor Inspector (Audio & Timing + Geometry Spreadsheet).

use crate::model::{
    EditOp, EditParam, EditTempo, EditWarp, EditWarpKnot, GeoSpreadsheet, SequenceInfo, Timeline,
    ViewParam,
};
use serde_json::json;
use std::collections::BTreeMap;

/// Top-level page inside the unified Inspector modal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InspectorTab {
    #[default]
    AudioTiming,
    Geometry,
}

/// Which of the 4 Houdini-style `GeoTable` attribute classes the Geometry Spreadsheet displays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GeoAttrClass {
    Detail,
    Primitive,
    #[default]
    Point,
    Vertex,
}

impl GeoAttrClass {
    pub const ALL: [Self; 4] = [Self::Detail, Self::Primitive, Self::Point, Self::Vertex];

    pub fn label(self) -> &'static str {
        match self {
            Self::Detail => "Detail",
            Self::Primitive => "Primitive",
            Self::Point => "Point",
            Self::Vertex => "Vertex",
        }
    }
}

/// Quick-add audio insert FX presets surfaced in the track mixer strip.
pub const QUICK_TRACK_FX: &[(&str, &str)] = &[
    ("audio.eq@1", "EQ"),
    ("audio.comp@1", "Comp"),
    ("audio.reverb@1", "Reverb"),
    ("audio.kernel@1", "Kernel"),
];

/// Read a numeric static or first-keyframe value from a [`ViewParam`] (e.g. send level in dB).
pub fn param_number(param: &ViewParam, fallback: f64) -> f64 {
    match param {
        ViewParam::Value(v) => v.as_f64().unwrap_or(fallback),
        ViewParam::Keyed(keys) => keys
            .first()
            .and_then(|k| k.value.as_f64())
            .unwrap_or(fallback),
    }
}

/// Current active [`SequenceInfo`] of `timeline`, matching `timeline.sequence` or falling back to
/// the first sequence.
pub fn active_sequence(timeline: &Timeline) -> Option<&SequenceInfo> {
    if let Some(id) = timeline.sequence.as_deref()
        && let Some(found) = timeline.sequences.iter().find(|s| s.id == id)
    {
        return Some(found);
    }
    timeline.sequences.first()
}

/// Read the active sequence's primary BPM (from the first tempo point), if a tempo map is set.
pub fn current_bpm(seq: &SequenceInfo) -> Option<f64> {
    seq.tempo
        .as_ref()
        .and_then(|t| t.points.first())
        .map(|p| p.bpm)
}

/// Human-readable summary of a sequence's [`ViewWarp`] (e.g. `"0.50× · 2 knots"` or `"1.00× (linear)"`).
pub fn warp_summary(seq: &SequenceInfo) -> String {
    let Some(warp) = seq.warp.as_ref() else {
        return "Linear (1.00×)".to_owned();
    };
    let n = warp.knots.len();
    if n >= 2 {
        let first = &warp.knots[0];
        let last = &warp.knots[n - 1];
        let d_obs = (last.obs - first.obs).abs();
        let d_world = (last.world - first.world).abs();
        if d_obs > 1e-6 {
            return format!("{:.2}× · {n} knots", d_world / d_obs);
        }
    }
    format!("Custom · {n} knots (after {:.2}×)", warp.after_rate)
}

/// Build an [`EditOp::SetTrack`] toggling `solo` on `track_id`.
pub fn op_set_track_solo(track_id: &str, solo: bool, sequence: Option<&str>) -> EditOp {
    EditOp::SetTrack {
        track: track_id.to_owned(),
        sequence: sequence.map(str::to_owned),
        name: None,
        bus: None,
        enabled: None,
        locked: None,
        muted: None,
        solo: Some(solo),
        params: BTreeMap::new(),
        role: None,
        sync_locked: None,
    }
}

/// Build an [`EditOp::SetTrack`] toggling `muted` on `track_id`.
pub fn op_set_track_muted(track_id: &str, muted: bool, sequence: Option<&str>) -> EditOp {
    EditOp::SetTrack {
        track: track_id.to_owned(),
        sequence: sequence.map(str::to_owned),
        name: None,
        bus: None,
        enabled: None,
        locked: None,
        muted: Some(muted),
        solo: None,
        params: BTreeMap::new(),
        role: None,
        sync_locked: None,
    }
}

/// Build an [`EditOp::TrackFxAdd`] appending `fx` onto `track_id`.
pub fn op_add_track_fx(track_id: &str, fx: &str, sequence: Option<&str>) -> EditOp {
    let mut params = BTreeMap::new();
    if fx.starts_with("audio.kernel") {
        params.insert(
            "code".to_owned(),
            EditParam::from_json(json!("vec2(left, right)")),
        );
    }
    EditOp::TrackFxAdd {
        track: track_id.to_owned(),
        fx: fx.to_owned(),
        params,
        index: None,
        sequence: sequence.map(str::to_owned),
    }
}

/// Build an [`EditOp::TrackFxSet`] toggling `enabled` on a track insert effect.
pub fn op_toggle_track_fx(
    track_id: &str,
    index: usize,
    enabled: bool,
    sequence: Option<&str>,
) -> EditOp {
    EditOp::TrackFxSet {
        track: track_id.to_owned(),
        index,
        enabled: Some(enabled),
        params: BTreeMap::new(),
        sequence: sequence.map(str::to_owned),
    }
}

/// Build an [`EditOp::TrackFxRemove`] deleting a track insert effect.
pub fn op_remove_track_fx(track_id: &str, index: usize, sequence: Option<&str>) -> EditOp {
    EditOp::TrackFxRemove {
        track: track_id.to_owned(),
        index,
        sequence: sequence.map(str::to_owned),
    }
}

/// Build an [`EditOp::TrackSendSet`] configuring a parallel track aux send into `bus_id`.
pub fn op_set_track_send(
    track_id: &str,
    bus_id: &str,
    level_db: f64,
    pre_fader: bool,
    sequence: Option<&str>,
) -> EditOp {
    EditOp::TrackSendSet {
        track: track_id.to_owned(),
        to: bus_id.to_owned(),
        level: Some(EditParam::from_json(json!(level_db.clamp(-60.0, 12.0)))),
        pre_fader: Some(pre_fader),
        sequence: sequence.map(str::to_owned),
    }
}

/// Build an [`EditOp::TrackSendRemove`] deleting a track aux send to `bus_id`.
pub fn op_remove_track_send(track_id: &str, bus_id: &str, sequence: Option<&str>) -> EditOp {
    EditOp::TrackSendRemove {
        track: track_id.to_owned(),
        to: bus_id.to_owned(),
        sequence: sequence.map(str::to_owned),
    }
}

/// Build an [`EditOp::BusSendSet`] configuring a parallel bus-to-bus aux send.
pub fn op_set_bus_send(
    bus_id: &str,
    to_bus: &str,
    level_db: f64,
    pre_fader: bool,
    sequence: Option<&str>,
) -> EditOp {
    EditOp::BusSendSet {
        bus: bus_id.to_owned(),
        to: to_bus.to_owned(),
        level: Some(EditParam::from_json(json!(level_db.clamp(-60.0, 12.0)))),
        pre_fader: Some(pre_fader),
        sequence: sequence.map(str::to_owned),
    }
}

/// Build an [`EditOp::BusSendRemove`] deleting a bus aux send to `to_bus`.
pub fn op_remove_bus_send(bus_id: &str, to_bus: &str, sequence: Option<&str>) -> EditOp {
    EditOp::BusSendRemove {
        bus: bus_id.to_owned(),
        to: to_bus.to_owned(),
        sequence: sequence.map(str::to_owned),
    }
}

/// Build an [`EditOp::SetSequence`] setting a constant BPM or clearing the tempo map (`None`).
pub fn op_set_sequence_tempo(bpm: Option<f64>, sequence: Option<&str>) -> EditOp {
    let tempo = match bpm {
        Some(v) => EditTempo::Bpm(v.clamp(20.0, 300.0)),
        None => EditTempo::Clear { clear: true },
    };
    EditOp::SetSequence {
        width: None,
        height: None,
        name: None,
        rate: None,
        sample_rate: None,
        color: None,
        start: None,
        metres: None,
        tempo: Some(tempo),
        warp: None,
        sequence: sequence.map(str::to_owned),
    }
}

/// Build an [`EditOp::SetSequence`] setting a uniform observer-to-world time warp rate over
/// `[0, duration_sec]` or clearing the warp (`None`).
pub fn op_set_sequence_warp(
    rate: Option<f64>,
    duration_sec: f64,
    sequence: Option<&str>,
) -> EditOp {
    let warp = match rate {
        Some(r) => {
            let rate = r.clamp(0.1, 4.0);
            let span = duration_sec.max(1.0);
            EditWarp::Knots {
                knots: vec![
                    EditWarpKnot {
                        obs: 0.0,
                        world: 0.0,
                        interp: Some("linear".to_owned()),
                    },
                    EditWarpKnot {
                        obs: span,
                        world: span * rate,
                        interp: Some("linear".to_owned()),
                    },
                ],
                before_rate: rate,
                after_rate: rate,
            }
        }
        None => EditWarp::Clear { clear: true },
    };
    EditOp::SetSequence {
        width: None,
        height: None,
        name: None,
        rate: None,
        sample_rate: None,
        color: None,
        start: None,
        metres: None,
        tempo: None,
        warp: Some(warp),
        sequence: sequence.map(str::to_owned),
    }
}

/// Formatted single row in the Geometry Spreadsheet inspector view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpreadsheetRow {
    pub name: String,
    pub kind: String,
    pub count: usize,
    pub preview: String,
}

/// Format the manifold topological health badge for a [`GeoSpreadsheet`].
pub fn manifold_badge(sheet: &GeoSpreadsheet) -> String {
    let m = &sheet.manifold;
    if m.watertight {
        format!("Watertight · χ={}", m.euler_characteristic)
    } else if m.non_manifold_edges > 0 {
        format!(
            "Non-manifold ({} edges) · χ={}",
            m.non_manifold_edges, m.euler_characteristic
        )
    } else {
        format!(
            "Open ({} boundary edges) · χ={}",
            m.boundary_edges, m.euler_characteristic
        )
    }
}

/// Format world AABB bounds of a [`GeoSpreadsheet`] concisely.
pub fn bounds_label(sheet: &GeoSpreadsheet) -> String {
    match sheet.bounds {
        Some((min, max)) => format!(
            "[{:.2}, {:.2}, {:.2}] → [{:.2}, {:.2}, {:.2}]",
            min[0], min[1], min[2], max[0], max[1], max[2]
        ),
        None => "Empty".to_owned(),
    }
}

/// Project `sheet` into display rows for the chosen [`GeoAttrClass`].
pub fn spreadsheet_rows(sheet: &GeoSpreadsheet, class: GeoAttrClass) -> Vec<SpreadsheetRow> {
    match class {
        GeoAttrClass::Detail => sheet
            .detail
            .iter()
            .map(|(name, val)| SpreadsheetRow {
                name: name.clone(),
                kind: "detail".to_owned(),
                count: 1,
                preview: format!("{val:?}"),
            })
            .collect(),
        GeoAttrClass::Primitive => {
            let mut rows: Vec<SpreadsheetRow> = sheet
                .prim_attrs
                .iter()
                .map(|c| SpreadsheetRow {
                    name: c.name.clone(),
                    kind: format!("{:?}", c.attr_type).to_ascii_lowercase(),
                    count: c.len,
                    preview: format_sample(&c.sample),
                })
                .collect();
            for g in &sheet.prim_groups {
                rows.push(SpreadsheetRow {
                    name: format!("group:{}", g.name),
                    kind: "prim_group".to_owned(),
                    count: g.active,
                    preview: format!("{} / {} prims", g.active, g.total),
                });
            }
            rows
        }
        GeoAttrClass::Point => {
            let mut rows: Vec<SpreadsheetRow> = sheet
                .point_attrs
                .iter()
                .map(|c| SpreadsheetRow {
                    name: c.name.clone(),
                    kind: format!("{:?}", c.attr_type).to_ascii_lowercase(),
                    count: c.len,
                    preview: format_sample(&c.sample),
                })
                .collect();
            for g in &sheet.point_groups {
                rows.push(SpreadsheetRow {
                    name: format!("group:{}", g.name),
                    kind: "point_group".to_owned(),
                    count: g.active,
                    preview: format!("{} / {} pts", g.active, g.total),
                });
            }
            rows
        }
        GeoAttrClass::Vertex => sheet
            .vertex_attrs
            .iter()
            .map(|c| SpreadsheetRow {
                name: c.name.clone(),
                kind: format!("{:?}", c.attr_type).to_ascii_lowercase(),
                count: c.len,
                preview: format_sample(&c.sample),
            })
            .collect(),
    }
}

fn format_sample<T: std::fmt::Debug>(sample: &[T]) -> String {
    if sample.is_empty() {
        return "—".to_owned();
    }
    let shown: Vec<String> = sample.iter().take(3).map(|v| format!("{v:?}")).collect();
    if sample.len() > 3 {
        format!("{} … (+{})", shown.join(", "), sample.len() - 3)
    } else {
        shown.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ViewTempo, ViewTempoPoint, ViewWarp, ViewWarpKnot};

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
}
