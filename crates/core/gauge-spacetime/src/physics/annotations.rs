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

/// Evaluated Flicks-indexed [`ControlAnnotation`] value at a simulation or observation step.
#[derive(Clone, Debug, PartialEq)]
pub enum EvaluatedAnnotation {
    Scalar(f64),
    Vec(Vec<f64>),
    Map(BTreeMap<String, f64>),
    /// Evaluated $SE(3)$ pose together with body twist $\mathcal{V} = (\omega, v) \in \mathfrak{se}(3)$.
    Se3 {
        pose: Se3,
        body_twist: [f64; 6],
    },
    /// Discrete boolean gate/switch/visibility value.
    Bool(bool),
    /// Discrete symbolic state (material, caption, semantic token).
    Symbol(String),
    /// Linear RGBA color `[r, g, b, a]`.
    Color([f64; 4]),
}

impl EvaluatedAnnotation {
    /// First scalar channel (or `0.0` if empty/non-numeric).
    pub fn as_scalar(&self) -> f64 {
        match self {
            Self::Scalar(v) => *v,
            Self::Vec(vs) => vs.first().copied().unwrap_or(0.0),
            Self::Map(m) => m.values().next().copied().unwrap_or(0.0),
            Self::Se3 { .. } | Self::Symbol(_) => 0.0,
            Self::Bool(b) => {
                if *b {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Color(rgba) => rgba[0],
        }
    }

    /// Boolean projection (`Bool` directly, or nonzero scalar/first channel).
    pub fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Symbol(s) => !s.is_empty() && s != "false" && s != "0",
            _ => self.as_scalar() != 0.0,
        }
    }

    /// Linear RGBA color projection, if this annotation carries color or 3/4-channel vector data.
    pub fn as_color(&self) -> Option<[f64; 4]> {
        match self {
            Self::Color(rgba) => Some(*rgba),
            Self::Vec(vs) if vs.len() >= 4 => Some([vs[0], vs[1], vs[2], vs[3]]),
            Self::Vec(vs) if vs.len() == 3 => Some([vs[0], vs[1], vs[2], 1.0]),
            _ => None,
        }
    }

    /// Vector view (allocates for `Scalar` / `Map` / `Color` values).
    pub fn to_vec(&self) -> Vec<f64> {
        match self {
            Self::Scalar(v) => vec![*v],
            Self::Vec(vs) => vs.clone(),
            Self::Map(m) => m.values().copied().collect(),
            Self::Se3 { pose, .. } => vec![
                pose.trans[0],
                pose.trans[1],
                pose.trans[2],
                pose.rot.w,
                pose.rot.x,
                pose.rot.y,
                pose.rot.z,
            ],
            Self::Bool(b) => vec![if *b { 1.0 } else { 0.0 }],
            Self::Symbol(_) => Vec::new(),
            Self::Color(rgba) => rgba.to_vec(),
        }
    }

    /// Named parameter lookup (falling back to positional index `idx` on `Vec`/`Scalar`/`Color`).
    pub fn get_field(&self, key: &str, idx: usize) -> Option<f64> {
        match self {
            Self::Map(m) => m.get(key).copied(),
            Self::Vec(vs) => vs.get(idx).copied(),
            Self::Scalar(v) if idx == 0 => Some(*v),
            Self::Bool(b) if idx == 0 => Some(if *b { 1.0 } else { 0.0 }),
            Self::Color(rgba) => match key {
                "r" => Some(rgba[0]),
                "g" => Some(rgba[1]),
                "b" => Some(rgba[2]),
                "a" => Some(rgba[3]),
                _ => rgba.get(idx).copied(),
            },
            _ => None,
        }
    }
}

/// Evaluate a Flicks-indexed [`ControlAnnotation`] over the step interval
/// `[t_flicks, t_flicks + dt_flicks)` using exact `Impulse` ($\bar{u}=I_k/\Delta t$), `StepZoh`,
/// `Linear`, Fritsch–Carlson `Pchip`, Kim–Kim–Shin (1995) `Se3LieSpline`, cubic `Bezier`, or
/// Flash–Hogan `MinimumJerk` interpolation.
pub fn evaluate_annotation_at_flicks(
    ann: &ControlAnnotation,
    t_flicks: i64,
    dt_flicks: i64,
) -> Option<EvaluatedAnnotation> {
    use crate::time::FLICKS_PER_SECOND;
    use AnnotationInterpolation as Interp;
    use AnnotationValue as Val;

    let dt_f = dt_flicks.max(1);
    let dt_sec = (dt_f as f64) / (FLICKS_PER_SECOND as f64);

    if ann.interpolation == Interp::Impulse {
        let t_end = t_flicks.saturating_add(dt_f);
        match &ann.value {
            Val::Scalar(v) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end)
                    .then_some(EvaluatedAnnotation::Scalar(*v / dt_sec));
            }
            Val::Vec(vs) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end)
                    .then(|| EvaluatedAnnotation::Vec(vs.iter().map(|&v| v / dt_sec).collect()));
            }
            Val::Map(m) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end).then(|| {
                    EvaluatedAnnotation::Map(
                        m.iter().map(|(k, &v)| (k.clone(), v / dt_sec)).collect(),
                    )
                });
            }
            Val::Curve(pts) => {
                let mut acc: Vec<f64> = Vec::new();
                let mut hit = false;
                for (kt, kv) in pts {
                    if *kt >= t_flicks && *kt < t_end {
                        hit = true;
                        if acc.len() < kv.len() {
                            acc.resize(kv.len(), 0.0);
                        }
                        for (dst, &v) in acc.iter_mut().zip(kv) {
                            *dst += v / dt_sec;
                        }
                    }
                }
                return hit.then_some(EvaluatedAnnotation::Vec(acc));
            }
            Val::Se3Spline(pts) => {
                for (kt, p) in pts {
                    if *kt >= t_flicks && *kt < t_end {
                        return Some(EvaluatedAnnotation::Se3 {
                            pose: *p,
                            body_twist: [0.0; 6],
                        });
                    }
                }
                return None;
            }
            Val::Bool(b) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end)
                    .then_some(EvaluatedAnnotation::Bool(*b));
            }
            Val::Symbol(s) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end)
                    .then(|| EvaluatedAnnotation::Symbol(s.clone()));
            }
            Val::Color(rgba) => {
                return (ann.t_flicks >= t_flicks && ann.t_flicks < t_end)
                    .then(|| EvaluatedAnnotation::Color(rgba.map(|v| v / dt_sec)));
            }
            Val::BezierCurve(keys) => {
                let mut acc: Vec<f64> = Vec::new();
                let mut hit = false;
                for k in keys {
                    if k.t_flicks >= t_flicks && k.t_flicks < t_end {
                        hit = true;
                        if acc.len() < k.values.len() {
                            acc.resize(k.values.len(), 0.0);
                        }
                        for (dst, &v) in acc.iter_mut().zip(&k.values) {
                            *dst += v / dt_sec;
                        }
                    }
                }
                return hit.then_some(EvaluatedAnnotation::Vec(acc));
            }
        }
    }

    if t_flicks < ann.t_flicks {
        return None;
    }
    if let Some(dur) = ann.duration_flicks
        && t_flicks > ann.t_flicks.saturating_add(dur)
    {
        return None;
    }

    match &ann.value {
        Val::Scalar(v) => Some(EvaluatedAnnotation::Scalar(*v)),
        Val::Vec(vs) => Some(EvaluatedAnnotation::Vec(vs.clone())),
        Val::Map(m) => Some(EvaluatedAnnotation::Map(m.clone())),
        Val::Bool(b) => Some(EvaluatedAnnotation::Bool(*b)),
        Val::Symbol(s) => Some(EvaluatedAnnotation::Symbol(s.clone())),
        Val::Color(rgba) => Some(EvaluatedAnnotation::Color(*rgba)),
        Val::Curve(pts) => (!pts.is_empty())
            .then(|| EvaluatedAnnotation::Vec(eval_curve_at(pts, t_flicks, ann.interpolation))),
        Val::BezierCurve(keys) => (!keys.is_empty()).then(|| {
            EvaluatedAnnotation::Vec(eval_bezier_curve_at(keys, t_flicks, ann.interpolation))
        }),
        Val::Se3Spline(pts) => (!pts.is_empty()).then(|| {
            let (pose, body_twist) = eval_se3_spline_at(pts, t_flicks, dt_f, ann.interpolation);
            EvaluatedAnnotation::Se3 { pose, body_twist }
        }),
    }
}

/// Flash–Hogan (1985) minimum-jerk quintic $s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$ on $[0, 1]$.
#[inline]
pub fn minimum_jerk_ease(tau: f64) -> f64 {
    let t = tau.clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    t3 * (10.0 + t * (-15.0 + 6.0 * t))
}

/// Evaluate a normalized monotonic cubic Bézier easing curve $(0,0) \to (x_1,y_1) \to (x_2,y_2) \to (1,1)$
/// at horizontal progress `x` in $[0, 1]$ using bracketed Newton–Raphson inversion.
pub fn solve_cubic_bezier_easing(x1: f64, y1: f64, x2: f64, y2: f64, x: f64) -> f64 {
    let target = x.clamp(0.0, 1.0);
    if target <= 0.0 {
        return 0.0;
    }
    if target >= 1.0 {
        return 1.0;
    }
    let cx1 = x1.clamp(0.0, 1.0);
    let cx2 = x2.clamp(0.0, 1.0);
    let cx = 3.0 * cx1;
    let bx = 3.0 * (cx2 - cx1) - cx;
    let ax = 1.0 - cx - bx;
    let cy = 3.0 * y1;
    let by = 3.0 * (y2 - y1) - cy;
    let ay = 1.0 - cy - by;

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut u = target;
    for _ in 0..16 {
        let xu = ((ax * u + bx) * u + cx) * u;
        let err = xu - target;
        if err.abs() < 1e-12 {
            break;
        }
        if err < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let dx = (3.0 * ax * u + 2.0 * bx) * u + cx;
        let next = if dx.abs() > 1e-9 {
            u - err / dx
        } else {
            0.5 * (lo + hi)
        };
        u = if next > lo && next < hi {
            next
        } else {
            0.5 * (lo + hi)
        };
    }
    ((ay * u + by) * u + cy) * u
}

fn eval_bezier_curve_at(
    keys: &[BezierAnnotationKey],
    t_flicks: i64,
    interp: AnnotationInterpolation,
) -> Vec<f64> {
    use AnnotationInterpolation as Interp;

    if keys.len() == 1 || t_flicks <= keys[0].t_flicks {
        return keys[0].values.clone();
    }
    let last = keys.len() - 1;
    if t_flicks >= keys[last].t_flicks {
        return keys[last].values.clone();
    }
    let k = keys
        .partition_point(|k| k.t_flicks <= t_flicks)
        .saturating_sub(1)
        .min(last - 1);
    if interp == Interp::StepZoh || keys[k + 1].t_flicks <= keys[k].t_flicks {
        return keys[k].values.clone();
    }
    let s = ((t_flicks - keys[k].t_flicks) as f64
        / (keys[k + 1].t_flicks - keys[k].t_flicks) as f64)
        .clamp(0.0, 1.0);
    let w = match interp {
        Interp::Linear => s,
        Interp::MinimumJerk => minimum_jerk_ease(s),
        _ => solve_cubic_bezier_easing(
            keys[k].out_tangent[0],
            keys[k].out_tangent[1],
            keys[k + 1].in_tangent[0],
            keys[k + 1].in_tangent[1],
            s,
        ),
    };
    let dim = keys[k].values.len().max(keys[k + 1].values.len());
    (0..dim)
        .map(|c| {
            let y0 = keys[k].values.get(c).copied().unwrap_or(0.0);
            let y1 = keys[k + 1].values.get(c).copied().unwrap_or(0.0);
            y0 + (y1 - y0) * w
        })
        .collect()
}

fn eval_curve_at(
    pts: &[(i64, Vec<f64>)],
    t_flicks: i64,
    interp: AnnotationInterpolation,
) -> Vec<f64> {
    use AnnotationInterpolation as Interp;

    if pts.len() == 1 || t_flicks <= pts[0].0 {
        return pts[0].1.clone();
    }
    let last = pts.len() - 1;
    if t_flicks >= pts[last].0 {
        return pts[last].1.clone();
    }
    let k = pts
        .partition_point(|(kt, _)| *kt <= t_flicks)
        .saturating_sub(1)
        .min(last - 1);
    if interp == Interp::StepZoh || pts[k + 1].0 <= pts[k].0 {
        return pts[k].1.clone();
    }
    let t0 = pts[k].0 as f64;
    let h = pts[k + 1].0 as f64 - t0;
    let s = ((t_flicks as f64 - t0) / h).clamp(0.0, 1.0);
    let dim = pts[k].1.len().max(pts[k + 1].1.len());
    let get = |i: usize, c: usize| pts[i].1.get(c).copied().unwrap_or(0.0);

    if interp == Interp::MinimumJerk || interp == Interp::Bezier {
        let w = if interp == Interp::MinimumJerk {
            minimum_jerk_ease(s)
        } else {
            solve_cubic_bezier_easing(0.42, 0.0, 0.58, 1.0, s)
        };
        return (0..dim)
            .map(|c| get(k, c) + (get(k + 1, c) - get(k, c)) * w)
            .collect();
    }
    if interp != Interp::Pchip || pts.len() < 2 {
        return (0..dim)
            .map(|c| get(k, c) + (get(k + 1, c) - get(k, c)) * s)
            .collect();
    }

    let h00 = (2.0 * s - 3.0) * s * s + 1.0;
    let h10 = ((s - 2.0) * s + 1.0) * s;
    let h01 = (-2.0 * s + 3.0) * s * s;
    let h11 = (s - 1.0) * s * s;
    let sec = |a: usize, b: usize, c: usize| -> (f64, f64) {
        let dt_raw = pts[b].0 - pts[a].0;
        if dt_raw <= 0 {
            return (0.0, 0.0);
        }
        let dt = dt_raw as f64;
        (dt, (get(b, c) - get(a, c)) / dt)
    };
    let slope_at = |i: usize, c: usize| -> f64 {
        if i == 0 {
            let (h0, d0) = sec(0, 1, c);
            if h0 <= 0.0 || pts.len() == 2 {
                return d0;
            }
            let (h1, d1) = sec(1, 2, c);
            if h1 <= 0.0 {
                return d0;
            }
            return clamp_pchip_endpoint(((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1), d0, d1);
        }
        if i == last {
            let (hm1, dm1) = sec(last - 1, last, c);
            if hm1 <= 0.0 || pts.len() == 2 {
                return dm1;
            }
            let (hm2, dm2) = sec(last - 2, last - 1, c);
            if hm2 <= 0.0 {
                return dm1;
            }
            return clamp_pchip_endpoint(
                ((2.0 * hm1 + hm2) * dm1 - hm1 * dm2) / (hm1 + hm2),
                dm1,
                dm2,
            );
        }
        let (hl, dl) = sec(i - 1, i, c);
        let (hr, dr) = sec(i, i + 1, c);
        if hl <= 0.0 || hr <= 0.0 || dl == 0.0 || dr == 0.0 || dl.signum() != dr.signum() {
            return 0.0;
        }
        let (w1, w2) = (2.0 * hr + hl, hr + 2.0 * hl);
        (w1 + w2) / (w1 / dl + w2 / dr)
    };
    (0..dim)
        .map(|c| {
            h00 * get(k, c)
                + h10 * h * slope_at(k, c)
                + h01 * get(k + 1, c)
                + h11 * h * slope_at(k + 1, c)
        })
        .collect()
}

fn clamp_pchip_endpoint(m: f64, d_end: f64, d_adj: f64) -> f64 {
    if d_end == 0.0 || m.signum() != d_end.signum() {
        0.0
    } else if d_end.signum() != d_adj.signum() && m.abs() > 3.0 * d_end.abs() {
        3.0 * d_end
    } else {
        m
    }
}

fn eval_se3_spline_at(
    pts: &[(i64, Se3)],
    t_flicks: i64,
    dt_flicks: i64,
    interp: AnnotationInterpolation,
) -> (Se3, [f64; 6]) {
    use crate::time::FLICKS_PER_SECOND;
    use gauge_geom::lie::Twist;
    use AnnotationInterpolation as Interp;

    let scale_tw = |t: Twist, s: f64| Twist::new(t.omega.map(|x| x * s), t.v.map(|x| x * s));
    let add_tw = |a: Twist, b: Twist| {
        Twist::new(
            [
                a.omega[0] + b.omega[0],
                a.omega[1] + b.omega[1],
                a.omega[2] + b.omega[2],
            ],
            [a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2]],
        )
    };
    let last = pts.len() - 1;
    let seg_vel = |a: usize, b: usize| -> Twist {
        let dt_raw = pts[b].0 - pts[a].0;
        if dt_raw <= 0 {
            return Twist::ZERO;
        }
        scale_tw(
            pts[a].1.inverse().compose(&pts[b].1).log(),
            1.0 / dt_raw as f64,
        )
    };
    let node_vel = |i: usize| -> Twist {
        if pts.len() < 2 {
            return Twist::ZERO;
        }
        if i == 0 {
            return seg_vel(0, 1);
        }
        if i == last {
            return seg_vel(last - 1, last);
        }
        let (dt_l, dt_r) = (
            (pts[i].0 - pts[i - 1].0) as f64,
            (pts[i + 1].0 - pts[i].0) as f64,
        );
        if dt_l <= 0.0 || dt_r <= 0.0 {
            return Twist::ZERO;
        }
        let d = dt_l + dt_r;
        add_tw(
            scale_tw(seg_vel(i - 1, i), dt_r / d),
            scale_tw(seg_vel(i, i + 1), dt_l / d),
        )
    };
    let sample_pose = |tau: f64| -> Se3 {
        if pts.len() == 1 || tau <= pts[0].0 as f64 {
            return pts[0].1;
        }
        if tau >= pts[last].0 as f64 {
            return pts[last].1;
        }
        let mut k = 0usize;
        while k + 1 < last && (pts[k + 1].0 as f64) <= tau {
            k += 1;
        }
        if interp == Interp::StepZoh || pts[k + 1].0 <= pts[k].0 {
            return pts[k].1;
        }
        let dt_seg = (pts[k + 1].0 - pts[k].0) as f64;
        let u = ((tau - pts[k].0 as f64) / dt_seg).clamp(0.0, 1.0);
        let rel = pts[k].1.inverse().compose(&pts[k + 1].1);
        if interp == Interp::MinimumJerk {
            return pts[k]
                .1
                .compose(&Se3::exp(scale_tw(rel.log(), minimum_jerk_ease(u))));
        }
        if interp == Interp::Bezier {
            let u_bez = solve_cubic_bezier_easing(0.42, 0.0, 0.58, 1.0, u);
            return pts[k].1.compose(&Se3::exp(scale_tw(rel.log(), u_bez)));
        }
        if interp == Interp::Linear || pts.len() == 2 {
            return pts[k].1.compose(&Se3::exp(scale_tw(rel.log(), u)));
        }
        let alpha1 = scale_tw(node_vel(k), dt_seg / 3.0);
        let alpha3 = scale_tw(node_vel(k + 1), dt_seg / 3.0);
        let alpha2 = Se3::exp(scale_tw(alpha1, -1.0))
            .compose(&rel)
            .compose(&Se3::exp(scale_tw(alpha3, -1.0)))
            .log();
        let (u2, u3) = (u * u, u * u * u);
        pts[k]
            .1
            .compose(&Se3::exp(scale_tw(alpha1, 1.0 - (1.0 - u).powi(3))))
            .compose(&Se3::exp(scale_tw(alpha2, 3.0 * u2 - 2.0 * u3)))
            .compose(&Se3::exp(scale_tw(alpha3, u3)))
    };

    let t_f = t_flicks as f64;
    let pose = sample_pose(t_f);
    let h_f = (dt_flicks.max(1) as f64 * 0.25).max(1.0);
    let xi = if t_f + h_f <= pts[last].0 as f64 {
        pose.inverse().compose(&sample_pose(t_f + h_f)).log()
    } else if t_f - h_f >= pts[0].0 as f64 {
        sample_pose(t_f - h_f).inverse().compose(&pose).log()
    } else {
        Twist::ZERO
    };
    let inv_dt = 1.0 / (h_f / FLICKS_PER_SECOND as f64).max(1e-12);
    let body_twist = [
        xi.omega[0] * inv_dt,
        xi.omega[1] * inv_dt,
        xi.omega[2] * inv_dt,
        xi.v[0] * inv_dt,
        xi.v[1] * inv_dt,
        xi.v[2] * inv_dt,
    ];
    (pose, body_twist)
}
