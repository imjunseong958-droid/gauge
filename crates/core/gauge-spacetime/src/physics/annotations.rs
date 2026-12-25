//! Unified Flicks-indexed spatiotemporal [`ControlAnnotation`] schema for Layer P.
//!
//! Replaces MIDI/piano-roll/automation tracks across all domains (mechanics, acoustics,
//! analog circuits, chips, fluids, lights, cameras, and auto-recorded physical events) with
//! a single typed boundary-port stream indexed in exact integer `Flicks`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use gauge_geom::lie::Se3;

/// Temporal interpolation semantics for a Flicks-indexed [`ControlAnnotation`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AnnotationInterpolation {
    /// Impulse-invariant excitation ($\bar{u} = I_k / \Delta t$ across multirate strata).
    Impulse,
    /// Zero-order hold (stepped digital clocks, gates, triggers, discrete symbols/bools).
    StepZoh,
    /// Continuous $C^0$ piecewise-linear trajectory (default).
    #[default]
    Linear,
    /// Monotonicity-preserving $C^1$ Fritsch–Carlson PCHIP spline (forces, voltages, pressures).
    Pchip,
    /// Cumulative cubic B-spline on $SE(3)$ (Kim–Kim–Shin 1995) yielding $C^2$ pose + body twist.
    Se3LieSpline,
    /// Monotonic cubic Bezier easing curve ($x_1, x_2 \in [0, 1]$) on [`AnnotationValue::BezierCurve`].
    Bezier,
    /// Flash–Hogan (1985) minimum-jerk quintic $s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$ ($C^2$ rest-to-rest).
    MinimumJerk,
}

impl AnnotationInterpolation {
    pub const fn id(self) -> &'static str {
        match self {
            Self::Impulse => "impulse",
            Self::StepZoh => "step_zoh",
            Self::Linear => "linear",
            Self::Pchip => "pchip",
            Self::Se3LieSpline => "se3_lie_spline",
            Self::Bezier => "bezier",
            Self::MinimumJerk => "minimum_jerk",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "impulse" => Some(Self::Impulse),
            "step_zoh" | "step" | "zoh" => Some(Self::StepZoh),
            "linear" => Some(Self::Linear),
            "pchip" => Some(Self::Pchip),
            "se3_lie_spline" | "se3" => Some(Self::Se3LieSpline),
            "bezier" => Some(Self::Bezier),
            "minimum_jerk" | "min_jerk" => Some(Self::MinimumJerk),
            _ => None,
        }
    }
}

/// Provenance of a [`ControlAnnotation`] record (user/code/adjoint input vs Layer-P auto-recorded event).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AnnotationOrigin {
    /// Authored by code combinators, interactive control, or differentiable adjoint optimizer.
    #[default]
    UserControl,
    /// Automatically emitted back into [`AnnotationTable`] by Layer-P simulation sensors/events
    /// (impacts, fractures, acoustic energy peaks, optical state transitions).
    AutoRecordedEvent,
}

impl AnnotationOrigin {
    pub const fn id(self) -> &'static str {
        match self {
            Self::UserControl => "user_control",
            Self::AutoRecordedEvent => "auto_recorded_event",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "user_control" => Some(Self::UserControl),
            "auto_recorded_event" => Some(Self::AutoRecordedEvent),
            _ => None,
        }
    }
}

/// One Flicks-indexed keyframe of an [`AnnotationValue::BezierCurve`] carrying normalized cubic
/// Bezier easing handles (`out_tangent = [x1, y1]`, `in_tangent = [x2, y2]`, $x_1, x_2 \in [0, 1]$).
#[derive(Clone, Debug, PartialEq)]
pub struct BezierAnnotationKey {
    pub t_flicks: i64,
    pub values: Vec<f64>,
    pub out_tangent: [f64; 2],
    pub in_tangent: [f64; 2],
}

/// Typed boundary excitation or recorded physical observation payload carried by a [`ControlAnnotation`].
#[derive(Clone, Debug, PartialEq)]
pub enum AnnotationValue {
    Scalar(f64),
    Vec(Vec<f64>),
    Map(BTreeMap<String, f64>),
    /// Flicks-indexed multi-channel trajectory `[(t_flicks, [v0, v1, ...])]`.
    Curve(Vec<(i64, Vec<f64>)>),
    /// Flicks-indexed $SE(3)$ pose spline `[(t_flicks, Se3)]`.
    Se3Spline(Vec<(i64, Se3)>),
    /// Discrete boolean gate/switch/visibility state.
    Bool(bool),
    /// Discrete symbolic state (material, caption text, camera/phoneme/semantic token).
    Symbol(String),
    /// Linear RGBA color (`[r, g, b, a]`).
    Color([f64; 4]),
    /// Flicks-indexed cubic-Bezier eased multi-channel curve.
    BezierCurve(Vec<BezierAnnotationKey>),
}

impl AnnotationValue {
    pub fn push_numbers(&self, out: &mut Vec<f64>) {
        match self {
            Self::Scalar(v) => out.push(*v),
            Self::Vec(vs) => out.extend(vs.iter().copied()),
            Self::Map(m) => out.extend(m.values().copied()),
            Self::Curve(pts) => {
                for (_, vs) in pts {
                    out.extend(vs.iter().copied());
                }
            }
            Self::Se3Spline(pts) => {
                for (_, p) in pts {
                    out.extend(p.trans);
                    out.extend([p.rot.w, p.rot.x, p.rot.y, p.rot.z]);
                }
            }
            Self::Bool(_) | Self::Symbol(_) => {}
            Self::Color(rgba) => out.extend(rgba),
            Self::BezierCurve(keys) => {
                for k in keys {
                    out.extend(k.values.iter().copied());
                    out.extend(k.out_tangent);
                    out.extend(k.in_tangent);
                }
            }
        }
    }

    /// Canonical compact JSON encoding matching `gauge-lang` `world_json` (`{"kind":...,"data":...}`).
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        match self {
            Self::Scalar(v) => {
                let _ = write!(out, "{{\"kind\":\"scalar\",\"data\":{}}}", json_f64(*v));
            }
            Self::Vec(vs) => {
                out.push_str("{\"kind\":\"vec\",\"data\":[");
                write_f64_list(&mut out, vs);
                out.push_str("]}");
            }
            Self::Map(m) => {
                out.push_str("{\"kind\":\"map\",\"data\":{");
                for (i, (k, v)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_str(&mut out, k);
                    let _ = write!(out, ":{}", json_f64(*v));
                }
                out.push_str("}}");
            }
            Self::Curve(pts) => {
                out.push_str("{\"kind\":\"curve\",\"data\":[");
                for (i, (t, vs)) in pts.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "[{t},[");
                    write_f64_list(&mut out, vs);
                    out.push_str("]]");
                }
                out.push_str("]}");
            }
            Self::Se3Spline(pts) => {
                out.push_str("{\"kind\":\"se3_spline\",\"data\":[");
                for (i, (t, p)) in pts.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "[{t},{{\"pos\":[");
                    write_f64_list(&mut out, &p.trans);
                    out.push_str("],\"q_wxyz\":[");
                    write_f64_list(&mut out, &[p.rot.w, p.rot.x, p.rot.y, p.rot.z]);
                    out.push_str("]}]");
                }
                out.push_str("]}");
            }
            Self::Bool(b) => {
                let _ = write!(out, "{{\"kind\":\"bool\",\"data\":{b}}}");
            }
            Self::Symbol(s) => {
                out.push_str("{\"kind\":\"symbol\",\"data\":");
                write_json_str(&mut out, s);
                out.push('}');
            }
            Self::Color(rgba) => {
                out.push_str("{\"kind\":\"color\",\"data\":[");
                write_f64_list(&mut out, rgba);
                out.push_str("]}");
            }
            Self::BezierCurve(keys) => {
                out.push_str("{\"kind\":\"bezier_curve\",\"data\":[");
                for (i, k) in keys.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "[{},[", k.t_flicks);
                    write_f64_list(&mut out, &k.values);
                    out.push_str("],[");
                    write_f64_list(&mut out, &k.out_tangent);
                    out.push_str("],[");
                    write_f64_list(&mut out, &k.in_tangent);
                    out.push_str("]]");
                }
                out.push_str("]}");
            }
        }
        out
    }
}

/// Unified Flicks-indexed spatiotemporal control excitation or auto-recorded physical event.
///
/// Post-DAW/Post-NLE architecture: robot joint torques, cello bow forces, analog circuit CV/audio
/// voltages, chip VDD pulses, fluid nozzles, lights, camera $SE(3)$ trajectories, and auto-recorded
/// impacts/fractures all share this single typed boundary-port record (`FLICKS_PER_SECOND = 705_600_000`).
#[derive(Clone, Debug, PartialEq)]
pub struct ControlAnnotation {
    pub id: String,
    pub domain: String,
    pub port: String,
    pub t_flicks: i64,
    pub duration_flicks: Option<i64>,
    pub value: AnnotationValue,
    pub interpolation: AnnotationInterpolation,
    pub origin: AnnotationOrigin,
    pub tags: BTreeMap<String, String>,
}

impl ControlAnnotation {
    /// Exact start timestamp as a typed Flicks [`crate::Time`].
    #[inline]
    pub const fn at_time(&self) -> crate::Time {
        crate::Time::from_flicks(self.t_flicks)
    }

    /// Exact active window duration as a typed Flicks [`crate::Time`], if bounded.
    #[inline]
    pub fn duration_time(&self) -> Option<crate::Time> {
        self.duration_flicks.map(crate::Time::from_flicks)
    }

    /// Exact end timestamp in flicks (`t_flicks + duration_flicks.unwrap_or(0)`).
    #[inline]
    pub const fn end_flicks(&self) -> i64 {
        match self.duration_flicks {
            Some(d) => self.t_flicks.saturating_add(d),
            None => self.t_flicks,
        }
    }

    /// Canonical compact JSON object matching `gauge-lang` `world_json` (`physics.annotations[*]`).
    pub fn to_json(&self) -> String {
        let mut out = String::from("{");
        out.push_str("\"id\":");
        write_json_str(&mut out, &self.id);
        out.push_str(",\"domain\":");
        write_json_str(&mut out, &self.domain);
        out.push_str(",\"port\":");
        write_json_str(&mut out, &self.port);
        let _ = write!(out, ",\"t_flicks\":{}", self.t_flicks);
        if let Some(dur) = self.duration_flicks {
            let _ = write!(out, ",\"duration_flicks\":{dur}");
        }
        out.push_str(",\"interpolation\":");
        write_json_str(&mut out, self.interpolation.id());
        out.push_str(",\"origin\":");
        write_json_str(&mut out, self.origin.id());
        out.push_str(",\"value\":");
        out.push_str(&self.value.to_json());
        if !self.tags.is_empty() {
            out.push_str(",\"tags\":{");
            for (i, (k, v)) in self.tags.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json_str(&mut out, k);
                out.push(':');
                write_json_str(&mut out, v);
            }
            out.push('}');
        }
        out.push('}');
        out
    }
}

/// Ordered Flicks-indexed table of [`ControlAnnotation`] records (for dataset export, agent
/// inspection, and Layer-P -> Layer-E read-only auto-annotation back-recording).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnnotationTable {
    pub records: Vec<ControlAnnotation>,
}

impl AnnotationTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, record: ControlAnnotation) {
        self.records.push(record);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn to_json(&self) -> String {
        let mut out = String::from("[");
        for (i, rec) in self.records.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&rec.to_json());
        }
        out.push(']');
        out
    }

    pub fn to_jsonl(&self) -> String {
        let mut out = String::new();
        for rec in &self.records {
            out.push_str(&rec.to_json());
            out.push('\n');
        }
        out
    }
}

fn json_f64(v: f64) -> String {
    if !v.is_finite() || v == 0.0 {
        return "0".to_owned();
    }
    format!("{v}")
}

fn write_f64_list(out: &mut String, vs: &[f64]) {
    for (i, &v) in vs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_f64(v));
    }
}

fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
