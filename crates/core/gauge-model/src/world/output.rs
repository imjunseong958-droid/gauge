//! Thin Layer-E post-observer view and finishing DAG (`OutputGraph`) attached to a [`super::World`].
//!
//! Consumes frozen Layer-P sensor observations (`ObserverCut` temporal pullback charts) and applies
//! pure functional optical/audio finishing kernels (`OutputKernelOp`, supporting all 8 `kernel.fx`
//! operators, all 38 `kernel_stdlib` filters/grades/optics, LUTs, custom DSL kernels, masks, and
//! Layer-E audio finishing ops) plus screen-space overlays (`OutputOverlay`) with strictly zero
//! feedback into Layer-P state or simulation.

use std::collections::{BTreeMap, HashSet};

use crate::id::Id;
use crate::model::{Align, Effect, Mask};
use crate::time::FLICKS_PER_SECOND;
use crate::time_warp::TimeWarp;
use crate::value::{Param, Value};
use gauge_spacetime::physics::ControlAnnotation;

/// One Flicks-indexed observation cut (temporal pullback chart $\tau_i$) in a Layer-E [`OutputGraph`].
///
/// Maps output observation time $t_{\text{out}} \in [\text{out\_start}, \text{out\_end})$ back to
/// frozen Layer-P world time $t_{\text{world}}$ for a named observer (`observer_id`, e.g. a
/// `SensorKind::Camera` / `SensorKind::AcousticMic`), optionally decoupling audio (J/L-cuts),
/// applying a per-cut [`TimeWarp`], binary transition kernel, and per-cut optical/audio finishing.
#[derive(Clone, Debug, PartialEq)]
pub struct ObserverCut {
    pub id: String,
    pub observer_id: String,
    /// Visual compositing layer (`0` = primary cut layer; non-overlap is enforced per layer).
    pub layer: i32,
    pub out_start_flicks: i64,
    pub duration_flicks: i64,
    pub world_start_flicks: i64,
    pub time_scale: f64,
    /// Optional non-linear observer-to-world [`TimeWarp`] overriding constant `time_scale`.
    pub warp: Option<TimeWarp>,
    /// Optional decoupled audio observer id (J/L-cut); defaults to `observer_id` when `None`.
    pub audio_observer_id: Option<String>,
    /// Audio start offset relative to `out_start_flicks` (`< 0` = J-cut, `> 0` = L-cut).
    pub audio_offset_flicks: i64,
    /// Optional incoming transition kind (`transition.dissolve`, `transition.whip_blur`, `kernel.transition`, etc.).
    pub transition: Option<String>,
    pub transition_flicks: i64,
    pub transition_code: Option<String>,
    pub transition_params: BTreeMap<String, Param>,
    pub transition_aux: Option<String>,
    pub transition_align: Align,
    /// Optional audio crossfade curve (`equal-power` | `linear`).
    pub audio_crossfade: Option<String>,
    /// Per-cut optical finishing ops applied to this observer's render before transitions/master grade.
    pub optical_ops: Vec<OutputKernelOp>,
    /// Per-cut audio finishing ops applied before master audio finishing.
    pub audio_ops: Vec<OutputKernelOp>,
    /// Normalized screen-space placement `[x, y, width, height]` (default full-frame `[0, 0, 1, 1]`).
    pub rect_norm: [f64; 4],
    pub blend: Option<String>,
    pub opacity: f64,
    pub masks: Vec<Mask>,
}

impl Default for ObserverCut {
    fn default() -> Self {
        Self {
            id: String::new(),
            observer_id: String::new(),
            layer: 0,
            out_start_flicks: 0,
            duration_flicks: FLICKS_PER_SECOND,
            world_start_flicks: 0,
            time_scale: 1.0,
            warp: None,
            audio_observer_id: None,
            audio_offset_flicks: 0,
            transition: None,
            transition_flicks: 0,
            transition_code: None,
            transition_params: BTreeMap::new(),
            transition_aux: None,
            transition_align: Align::Center,
            audio_crossfade: None,
            optical_ops: Vec::new(),
            audio_ops: Vec::new(),
            rect_norm: [0.0, 0.0, 1.0, 1.0],
            blend: None,
            opacity: 1.0,
            masks: Vec::new(),
        }
    }
}

impl ObserverCut {
    #[inline]
    pub const fn out_end_flicks(&self) -> i64 {
        self.out_start_flicks.saturating_add(self.duration_flicks)
    }

    /// True if `out_flicks` lies in `[out_start_flicks, out_end_flicks)`.
    #[inline]
    pub const fn contains_out_flicks(&self, out_flicks: i64) -> bool {
        out_flicks >= self.out_start_flicks && out_flicks < self.out_end_flicks()
    }

    /// Map an output Flicks timestamp back to frozen Layer-P world time in Flicks.
    ///
    /// When `self.warp` is set, evaluates `world_start_flicks + warp.world_time(local_out)`;
    /// otherwise evaluates the affine chart `world_start_flicks + round((out - out_start) * time_scale)`.
    /// Clamped non-negative so Layer-P observations never read before $t = 0$.
    pub fn out_to_world_flicks(&self, out_flicks: i64) -> i64 {
        let local = out_flicks.saturating_sub(self.out_start_flicks);
        let mapped = if let Some(warp) = &self.warp {
            let local_t = crate::Time::from_flicks(local.max(0));
            self.world_start_flicks
                .saturating_add(warp.eval(local_t).flicks())
        } else {
            let scaled = (local as f64 * self.time_scale).round();
            if scaled.is_finite() {
                self.world_start_flicks
                    .saturating_add(scaled.clamp(i64::MIN as f64, i64::MAX as f64) as i64)
            } else {
                self.world_start_flicks
            }
        };
        mapped.max(0)
    }

    /// Normalized incoming transition progress $u \in [0, 1]$ at `out_flicks`, if this cut carries
    /// a transition (`transition.is_some() && transition_flicks > 0`) spanning `out_flicks`.
    pub fn transition_progress_at(&self, out_flicks: i64) -> Option<f64> {
        if self.transition.is_none() || self.transition_flicks <= 0 {
            return None;
        }
        let d = self.transition_flicks;
        let start = match self.transition_align {
            Align::Start => self.out_start_flicks,
            Align::Center => self.out_start_flicks.saturating_sub(d / 2),
            Align::End => self.out_start_flicks.saturating_sub(d),
        };
        let end = start.saturating_add(d);
        if out_flicks < start || out_flicks >= end {
            return None;
        }
        Some(((out_flicks - start) as f64 / d as f64).clamp(0.0, 1.0))
    }

    /// Effective audio observer id (`audio_observer_id`, falling back to `observer_id`).
    #[inline]
    pub fn effective_audio_observer(&self) -> &str {
        self.audio_observer_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(self.observer_id.as_str())
    }

    /// Lower this cut's transition specification (`transition`, `transition_code`,
    /// `transition_aux`, `transition_params`) into a canonical `kernel.transition` parameter map.
    pub fn to_transition_params(&self) -> crate::Params {
        let mut params = self.transition_params.clone();
        if let Some(kind) = self
            .transition
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "kernel.transition")
        {
            params
                .entry("stdlib".to_owned())
                .or_insert_with(|| Param::Static(Value::Text(kind.to_owned())));
        }
        if let Some(code) = self
            .transition_code
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            params.insert(
                "code".to_owned(),
                Param::Static(Value::Text(code.to_owned())),
            );
        }
        if let Some(aux) = self
            .transition_aux
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            params.insert("aux".to_owned(), Param::Static(Value::Text(aux.to_owned())));
        }
        params
    }
}

/// Pure functional post-observer optical or audio finishing kernel in a Layer-E [`OutputGraph`].
///
/// Supports 100% of `kernel.fx` (all 8 operators: `map` with 38 `kernel_stdlib` filters/grades/optics/
/// stylize/mattes and custom DSL `code`, `blur`, `unsharp`, `bloom`, `bokeh`, `sdf_outline`, `lut`),
/// regional masking/blending/temporal scoping (adjustment-layer parity), and all Layer-E audio
/// finishing processors (`audio.eq`, `audio.eq3`, `audio.limiter`, `audio.compressor`, `audio.gate`,
/// `audio.deesser`, `audio.denoise`, `audio.delay`, `audio.reverb`, `audio.kernel`).
#[derive(Clone, Debug, PartialEq)]
pub struct OutputKernelOp {
    pub id: String,
    pub kind: String,
    /// Optional explicit `kernel.fx` operator (`map`, `blur`, `unsharp`, `bloom`, `bokeh`, `sdf_outline`, `lut`).
    pub op: Option<String>,
    /// Optional inline Kernel DSL source (`video` or `audio` kernel).
    pub code: Option<String>,
    /// Scalar static parameters (`p0..p7`, `gain`, `threshold`, `ratio`, `radius`, etc.).
    pub params: BTreeMap<String, f64>,
    /// Rich typed/animatable/expression parameters (`c0`, `c1`, keyframed `p0..p7`, audio-reactive `Expr`).
    pub typed_params: BTreeMap<String, Param>,
    /// Optional auxiliary source id (overlay, matte, or observer) for dual-input kernels.
    pub aux: Option<String>,
    /// Optional external asset path (e.g. `.cube` / `.3dl` LUT file).
    pub asset_path: Option<String>,
    /// Optional temporal activation window in output Flicks (`None` = active over entire sequence).
    pub start_flicks: Option<i64>,
    pub duration_flicks: Option<i64>,
    /// Optional spatial region masks (adjustment-layer parity).
    pub masks: Vec<Mask>,
    /// Optional compositing blend mode (`normal`, `screen`, `multiply`, ...).
    pub blend: Option<String>,
    /// Regional compositing opacity in `[0, 1]` (default `1.0`).
    pub opacity: f64,
    /// Wet/dry mix in `[0, 1]` (default `1.0`).
    pub mix: f64,
    pub enabled: bool,
}

impl Default for OutputKernelOp {
    fn default() -> Self {
        Self {
            id: String::new(),
            kind: String::new(),
            op: None,
            code: None,
            params: BTreeMap::new(),
            typed_params: BTreeMap::new(),
            aux: None,
            asset_path: None,
            start_flicks: None,
            duration_flicks: None,
            masks: Vec::new(),
            blend: None,
            opacity: 1.0,
            mix: 1.0,
            enabled: true,
        }
    }
}

impl OutputKernelOp {
    /// True if this op is enabled and covers `out_flicks`.
    pub fn is_active_at(&self, out_flicks: i64) -> bool {
        if !self.enabled {
            return false;
        }
        if let Some(start) = self.start_flicks {
            if out_flicks < start {
                return false;
            }
            if let Some(dur) = self.duration_flicks
                && out_flicks >= start.saturating_add(dur)
            {
                return false;
            }
        }
        true
    }

    /// End timestamp in Flicks when temporally bounded.
    pub fn end_flicks(&self) -> Option<i64> {
        match (self.start_flicks, self.duration_flicks) {
            (Some(s), Some(d)) => Some(s.saturating_add(d)),
            _ => None,
        }
    }

    /// Lower an optical [`OutputKernelOp`] into a catalog [`Effect`] (`kernel.fx@1`) for direct
    /// execution through `gauge-compose::draw::kernel` (CPU + GPU E-Graph fusion, AOVs, LUTs, etc.).
    pub fn to_optical_effect(&self) -> Effect {
        let mut params = BTreeMap::new();
        let kind_trimmed = self.kind.trim();
        let is_op_kind = matches!(
            kind_trimmed,
            "map" | "blur" | "unsharp" | "bloom" | "bokeh" | "sdf_outline" | "lut" | "surface"
        );
        if let Some(op) = self.op.as_deref().filter(|s| !s.is_empty()) {
            params.insert("op".to_owned(), Param::Static(Value::Enum(op.to_owned())));
        } else if is_op_kind {
            params.insert(
                "op".to_owned(),
                Param::Static(Value::Enum(kind_trimmed.to_owned())),
            );
        } else if self.asset_path.is_some()
            && self.code.is_none()
            && crate::kernel_stdlib::get(kind_trimmed).is_none()
        {
            params.insert(
                "op".to_owned(),
                Param::Static(Value::Enum("lut".to_owned())),
            );
        }
        if let Some(code) = self.code.as_deref().filter(|s| !s.is_empty()) {
            params.insert(
                "code".to_owned(),
                Param::Static(Value::Text(code.to_owned())),
            );
        }
        if !is_op_kind && kind_trimmed != "kernel.fx" && !kind_trimmed.is_empty() {
            params.insert(
                "stdlib".to_owned(),
                Param::Static(Value::Text(kind_trimmed.to_owned())),
            );
        }
        if let Some(aux) = self.aux.as_deref().filter(|s| !s.is_empty()) {
            params.insert("aux".to_owned(), Param::Static(Value::Text(aux.to_owned())));
            if let Some(color) = crate::Rgba::parse(aux) {
                params.insert("c0".to_owned(), Param::Static(Value::Color(color)));
            }
        }
        if let Some(path) = self.asset_path.as_deref().filter(|s| !s.is_empty()) {
            params.insert(
                "file".to_owned(),
                Param::Static(Value::Text(path.to_owned())),
            );
        }
        params.insert("mix".to_owned(), Param::Static(Value::Number(self.mix)));
        for (k, &v) in &self.params {
            params.insert(k.clone(), Param::Static(Value::Number(v)));
        }
        for (k, p) in &self.typed_params {
            params.insert(k.clone(), p.clone());
        }
        Effect {
            fx: Id::new("kernel.fx").expect("`kernel.fx` is a valid id"),
            version: 1,
            enabled: self.enabled,
            params,
        }
    }

    /// Lower an audio finishing [`OutputKernelOp`] into a catalog [`Effect`] (`audio.*@1`) for
    /// direct execution through `gauge-audio::fx::Chain` (32-sample control rate + full PDC).
    pub fn to_audio_effect(&self) -> Option<Effect> {
        let fx_name = if self.kind.starts_with("audio.") {
            self.kind.as_str()
        } else {
            return None;
        };
        let fx_id = Id::new(fx_name).ok()?;
        let mut params = BTreeMap::new();
        if let Some(code) = self.code.as_deref().filter(|s| !s.is_empty()) {
            params.insert(
                "code".to_owned(),
                Param::Static(Value::Text(code.to_owned())),
            );
        }
        if (self.mix - 1.0).abs() > 1e-12 {
            params.insert("mix".to_owned(), Param::Static(Value::Number(self.mix)));
        }
        for (k, &v) in &self.params {
            params.insert(k.clone(), Param::Static(Value::Number(v)));
        }
        for (k, p) in &self.typed_params {
            params.insert(k.clone(), p.clone());
        }
        Some(Effect {
            fx: fx_id,
            version: 1,
            enabled: self.enabled,
            params,
        })
    }
}

/// Screen-space 2D overlay category in a Layer-E [`OutputGraph`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OverlayKind {
    #[default]
    Title,
    Subtitle,
    Hud,
    Graphic,
    Vector,
    Shape,
    Particles,
    SoundViz,
    Solid,
    Mask,
}

impl OverlayKind {
    pub const ALL: [Self; 10] = [
        Self::Title,
        Self::Subtitle,
        Self::Hud,
        Self::Graphic,
        Self::Vector,
        Self::Shape,
        Self::Particles,
        Self::SoundViz,
        Self::Solid,
        Self::Mask,
    ];

    pub const fn id(self) -> &'static str {
        match self {
            Self::Title => "title",
            Self::Subtitle => "subtitle",
            Self::Hud => "hud",
            Self::Graphic => "graphic",
            Self::Vector => "vector",
            Self::Shape => "shape",
            Self::Particles => "particles",
            Self::SoundViz => "sound_viz",
            Self::Solid => "solid",
            Self::Mask => "mask",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.id() == id)
    }
}

/// Compositing stage at which a Layer-E [`OutputOverlay`] is applied relative to master `optical_ops`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OverlayStage {
    /// Composited onto the observer picture *before* master `optical_ops` (receives grade/bloom).
    PreGrade,
    /// Composited *after* master `optical_ops` (clean crisp titles/HUD/graphics; default).
    #[default]
    PostGrade,
    /// Final burn-in pass (subtitles/captions, gated by `ComposeOptions::captions`).
    BurnIn,
}

impl OverlayStage {
    pub const ALL: [Self; 3] = [Self::PreGrade, Self::PostGrade, Self::BurnIn];

    pub const fn id(self) -> &'static str {
        match self {
            Self::PreGrade => "pre_grade",
            Self::PostGrade => "post_grade",
            Self::BurnIn => "burn_in",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.id() == id)
    }
}

/// Screen-space 2D overlay (titles, subtitles, HUD, shapes, particles, sound viz, graphics, mattes)
/// composited strictly in Layer E.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputOverlay {
    pub id: String,
    pub kind: OverlayKind,
    pub stage: OverlayStage,
    pub z_order: i32,
    pub start_flicks: i64,
    pub duration_flicks: i64,
    pub text: Option<String>,
    pub asset_path: Option<String>,
    /// Normalized screen-space rectangle `[x, y, width, height]`.
    pub rect_norm: [f64; 4],
    pub opacity: f64,
    pub blend: Option<String>,
    pub style: BTreeMap<String, String>,
    /// Typed/animatable/expression parameters (title font axes/reveal, shape/particles/soundviz, 2D transform).
    pub params: BTreeMap<String, Param>,
    pub masks: Vec<Mask>,
    pub effects: Vec<OutputKernelOp>,
    pub enabled: bool,
}

impl Default for OutputOverlay {
    fn default() -> Self {
        Self {
            id: String::new(),
            kind: OverlayKind::Title,
            stage: OverlayStage::PostGrade,
            z_order: 0,
            start_flicks: 0,
            duration_flicks: FLICKS_PER_SECOND,
            text: None,
            asset_path: None,
            rect_norm: [0.0, 0.0, 1.0, 1.0],
            opacity: 1.0,
            blend: None,
            style: BTreeMap::new(),
            params: BTreeMap::new(),
            masks: Vec::new(),
            effects: Vec::new(),
            enabled: true,
        }
    }
}

impl OutputOverlay {
    #[inline]
    pub const fn end_flicks(&self) -> i64 {
        self.start_flicks.saturating_add(self.duration_flicks)
    }

    #[inline]
    pub const fn is_active_at(&self, out_flicks: i64) -> bool {
        self.enabled && out_flicks >= self.start_flicks && out_flicks < self.end_flicks()
    }
}

/// Granular typed mutation over a sequence's Layer-E [`OutputGraph`] (preserves Layer-P digest!).
#[derive(Clone, Debug, PartialEq)]
pub enum OutputEdit {
    UpsertCut(ObserverCut),
    RemoveCut { id: String },
    UpsertOpticalOp(OutputKernelOp),
    RemoveOpticalOp { id: String },
    SetOpticalOpEnabled { id: String, enabled: bool },
    UpsertAudioOp(OutputKernelOp),
    RemoveAudioOp { id: String },
    SetAudioOpEnabled { id: String, enabled: bool },
    UpsertOverlay(OutputOverlay),
    RemoveOverlay { id: String },
}

/// Thin Layer-E post-observer view and finishing DAG attached to a [`super::World`].
///
/// Consumes frozen Layer-P sensor observations (`cuts`) and applies pure functional optical/audio
/// post-kernels (`optical_ops`, `audio_ops`) and screen-space overlays (`overlays`) with strictly
/// zero feedback into Layer-P state or simulation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OutputGraph {
    pub cuts: Vec<ObserverCut>,
    pub optical_ops: Vec<OutputKernelOp>,
    pub audio_ops: Vec<OutputKernelOp>,
    pub overlays: Vec<OutputOverlay>,
    /// Layer-E-only Flicks control annotations (mutating these never invalidates Layer-P physics!).
    pub annotations: Vec<ControlAnnotation>,
}

impl OutputGraph {
    pub fn is_empty(&self) -> bool {
        self.cuts.is_empty()
            && self.optical_ops.is_empty()
            && self.audio_ops.is_empty()
            && self.overlays.is_empty()
            && self.annotations.is_empty()
    }

    /// Total output duration spanned by all cuts, overlays, and bounded ops, in integer Flicks.
    pub fn duration_flicks(&self) -> i64 {
        let cuts_end = self
            .cuts
            .iter()
            .map(ObserverCut::out_end_flicks)
            .max()
            .unwrap_or(0);
        let overlays_end = self
            .overlays
            .iter()
            .map(OutputOverlay::end_flicks)
            .max()
            .unwrap_or(0);
        let ops_end = self
            .optical_ops
            .iter()
            .chain(&self.audio_ops)
            .filter_map(OutputKernelOp::end_flicks)
            .max()
            .unwrap_or(0);
        cuts_end.max(overlays_end).max(ops_end).max(0)
    }

    /// Return all active [`ObserverCut`]s covering `out_flicks`, sorted by `(layer, out_start_flicks)`.
    pub fn active_cuts_at(&self, out_flicks: i64) -> Vec<&ObserverCut> {
        let mut active: Vec<&ObserverCut> = self
            .cuts
            .iter()
            .filter(|c| c.contains_out_flicks(out_flicks))
            .collect();
        active.sort_by_key(|c| (c.layer, c.out_start_flicks));
        active
    }

    /// Apply a granular [`OutputEdit`] in place.
    pub fn apply_edit(&mut self, edit: &OutputEdit) {
        let upsert = |list: &mut Vec<OutputKernelOp>, op: &OutputKernelOp| {
            if let Some(slot) = list.iter_mut().find(|o| o.id == op.id) {
                *slot = op.clone();
            } else {
                list.push(op.clone());
            }
        };
        match edit {
            OutputEdit::UpsertCut(cut) => {
                if let Some(slot) = self.cuts.iter_mut().find(|c| c.id == cut.id) {
                    *slot = cut.clone();
                } else {
                    self.cuts.push(cut.clone());
                }
            }
            OutputEdit::RemoveCut { id } => self.cuts.retain(|c| c.id != *id),
            OutputEdit::UpsertOpticalOp(op) => upsert(&mut self.optical_ops, op),
            OutputEdit::RemoveOpticalOp { id } => self.optical_ops.retain(|o| o.id != *id),
            OutputEdit::SetOpticalOpEnabled { id, enabled } => {
                if let Some(slot) = self.optical_ops.iter_mut().find(|o| o.id == *id) {
                    slot.enabled = *enabled;
                }
            }
            OutputEdit::UpsertAudioOp(op) => upsert(&mut self.audio_ops, op),
            OutputEdit::RemoveAudioOp { id } => self.audio_ops.retain(|o| o.id != *id),
            OutputEdit::SetAudioOpEnabled { id, enabled } => {
                if let Some(slot) = self.audio_ops.iter_mut().find(|o| o.id == *id) {
                    slot.enabled = *enabled;
                }
            }
            OutputEdit::UpsertOverlay(ov) => {
                if let Some(slot) = self.overlays.iter_mut().find(|o| o.id == ov.id) {
                    *slot = ov.clone();
                } else {
                    self.overlays.push(ov.clone());
                }
            }
            OutputEdit::RemoveOverlay { id } => self.overlays.retain(|o| o.id != *id),
        }
    }

    /// Resolve all relative asset file paths stored inside this Layer-E graph.
    pub fn resolve_paths(&mut self, resolve: &mut impl FnMut(&mut String)) {
        let resolve_op = |op: &mut OutputKernelOp, resolve: &mut dyn FnMut(&mut String)| {
            if let Some(path) = &mut op.asset_path {
                resolve(path);
            }
        };
        for c in &mut self.cuts {
            for op in c.optical_ops.iter_mut().chain(&mut c.audio_ops) {
                resolve_op(op, resolve);
            }
        }
        for op in self.optical_ops.iter_mut().chain(&mut self.audio_ops) {
            resolve_op(op, resolve);
        }
        for ov in &mut self.overlays {
            if let Some(path) = &mut ov.asset_path {
                resolve(path);
            }
            for op in &mut ov.effects {
                resolve_op(op, resolve);
            }
        }
    }

    pub fn numbers(&self) -> Vec<f64> {
        let mut out = Vec::new();
        let push_op = |op: &OutputKernelOp, out: &mut Vec<f64>| {
            out.extend(op.params.values().copied());
            out.push(op.opacity);
            out.push(op.mix);
        };
        for c in &self.cuts {
            out.push(c.time_scale);
            out.extend(c.rect_norm);
            out.push(c.opacity);
            for op in c.optical_ops.iter().chain(&c.audio_ops) {
                push_op(op, &mut out);
            }
        }
        for op in self.optical_ops.iter().chain(&self.audio_ops) {
            push_op(op, &mut out);
        }
        for ov in &self.overlays {
            out.extend(ov.rect_norm);
            out.push(ov.opacity);
            for op in &ov.effects {
                push_op(op, &mut out);
            }
        }
        for ann in &self.annotations {
            ann.value.push_numbers(&mut out);
        }
        out
    }

    pub fn referenced_files(&self) -> Vec<&str> {
        let mut files = Vec::new();
        for c in &self.cuts {
            for op in c.optical_ops.iter().chain(&c.audio_ops) {
                if let Some(p) = op.asset_path.as_deref() {
                    files.push(p);
                }
            }
        }
        for op in self.optical_ops.iter().chain(&self.audio_ops) {
            if let Some(p) = op.asset_path.as_deref() {
                files.push(p);
            }
        }
        for ov in &self.overlays {
            if let Some(p) = ov.asset_path.as_deref() {
                files.push(p);
            }
            for op in &ov.effects {
                if let Some(p) = op.asset_path.as_deref() {
                    files.push(p);
                }
            }
        }
        files
    }

    /// Validate Layer-E structural invariants (unique IDs, positive durations, per-layer cut
    /// non-overlap, bounded opacity/mix, non-empty `audio.kernel` code).
    pub fn validate_issues(&self, seq_id: &str) -> Vec<(&'static str, String)> {
        let mut issues = Vec::new();
        let mut seen = HashSet::<&str>::new();
        for c in &self.cuts {
            if c.id.trim().is_empty() || c.observer_id.trim().is_empty() {
                issues.push((
                    "world.output.cut",
                    format!(
                        "sequence `{seq_id}` output cut `{}` requires non-empty id and observer_id",
                        c.id
                    ),
                ));
            }
            if !seen.insert(c.id.as_str()) {
                issues.push((
                    "world.output.duplicate",
                    format!("sequence `{seq_id}` output graph defines `{}` twice", c.id),
                ));
            }
            if c.out_start_flicks < 0 || c.duration_flicks <= 0 || c.world_start_flicks < 0 {
                issues.push((
                    "world.output.cut",
                    format!(
                        "sequence `{seq_id}` output cut `{}` requires non-negative starts and duration_flicks > 0",
                        c.id
                    ),
                ));
            }
            if !c.time_scale.is_finite() || c.time_scale == 0.0 {
                issues.push((
                    "world.output.cut",
                    format!(
                        "sequence `{seq_id}` output cut `{}` requires finite non-zero time_scale",
                        c.id
                    ),
                ));
            }
            if c.transition_flicks < 0 || c.transition_flicks > c.duration_flicks {
                issues.push((
                    "world.output.cut",
                    format!(
                        "sequence `{seq_id}` output cut `{}` transition_flicks must lie in [0, duration_flicks]",
                        c.id
                    ),
                ));
            }
            if !c.opacity.is_finite()
                || !(0.0..=1.0).contains(&c.opacity)
                || c.rect_norm[2] < 0.0
                || c.rect_norm[3] < 0.0
            {
                issues.push((
                    "world.output.cut",
                    format!(
                        "sequence `{seq_id}` output cut `{}` requires opacity in [0, 1] and non-negative rect size",
                        c.id
                    ),
                ));
            }
            for op in c.optical_ops.iter().chain(&c.audio_ops) {
                validate_output_op(seq_id, op, None, &mut issues);
            }
        }
        // Non-overlap is enforced per compositing layer so multi-layer PiP/split-screen is valid.
        let mut by_layer: BTreeMap<i32, Vec<&ObserverCut>> = BTreeMap::new();
        for c in &self.cuts {
            by_layer.entry(c.layer).or_default().push(c);
        }
        for mut ordered in by_layer.into_values() {
            ordered.sort_by_key(|c| (c.out_start_flicks, c.out_end_flicks()));
            for pair in ordered.windows(2) {
                if pair[0].out_end_flicks() > pair[1].out_start_flicks {
                    issues.push((
                        "world.output.cut_overlap",
                        format!(
                            "sequence `{seq_id}` output cuts `{}` and `{}` overlap in output time on layer {}",
                            pair[0].id, pair[1].id, pair[0].layer
                        ),
                    ));
                }
            }
        }
        for op in self.optical_ops.iter().chain(&self.audio_ops) {
            validate_output_op(seq_id, op, Some(&mut seen), &mut issues);
        }
        for ov in &self.overlays {
            if ov.id.trim().is_empty() {
                issues.push((
                    "world.output.overlay",
                    format!("sequence `{seq_id}` output overlay requires non-empty id"),
                ));
            }
            if !seen.insert(ov.id.as_str()) {
                issues.push((
                    "world.output.duplicate",
                    format!("sequence `{seq_id}` output graph defines `{}` twice", ov.id),
                ));
            }
            if ov.start_flicks < 0 || ov.duration_flicks <= 0 {
                issues.push((
                    "world.output.overlay",
                    format!(
                        "sequence `{seq_id}` output overlay `{}` requires start_flicks >= 0 and duration_flicks > 0",
                        ov.id
                    ),
                ));
            }
            if !ov.opacity.is_finite() || !(0.0..=1.0).contains(&ov.opacity) {
                issues.push((
                    "world.output.overlay",
                    format!(
                        "sequence `{seq_id}` output overlay `{}` requires opacity in [0, 1]",
                        ov.id
                    ),
                ));
            }
            if ov.rect_norm[2] < 0.0 || ov.rect_norm[3] < 0.0 {
                issues.push((
                    "world.output.overlay",
                    format!(
                        "sequence `{seq_id}` output overlay `{}` requires non-negative width/height",
                        ov.id
                    ),
                ));
            }
            for op in &ov.effects {
                validate_output_op(seq_id, op, None, &mut issues);
            }
        }
        issues
    }
}

fn validate_output_op<'a>(
    seq_id: &str,
    op: &'a OutputKernelOp,
    seen: Option<&mut HashSet<&'a str>>,
    issues: &mut Vec<(&'static str, String)>,
) {
    if op.id.trim().is_empty() || op.kind.trim().is_empty() {
        issues.push((
            "world.output.op",
            format!(
                "sequence `{seq_id}` output op `{}` requires non-empty id and kind",
                op.id
            ),
        ));
    }
    if let Some(seen) = seen
        && !seen.insert(op.id.as_str())
    {
        issues.push((
            "world.output.duplicate",
            format!("sequence `{seq_id}` output graph defines `{}` twice", op.id),
        ));
    }
    if !op.opacity.is_finite()
        || !(0.0..=1.0).contains(&op.opacity)
        || !op.mix.is_finite()
        || !(0.0..=1.0).contains(&op.mix)
    {
        issues.push((
            "world.output.op",
            format!(
                "sequence `{seq_id}` output op `{}` requires opacity and mix in [0, 1]",
                op.id
            ),
        ));
    }
    if let Some(dur) = op.duration_flicks
        && dur <= 0
    {
        issues.push((
            "world.output.op",
            format!(
                "sequence `{seq_id}` output op `{}` requires duration_flicks > 0",
                op.id
            ),
        ));
    }
    if op.kind == "audio.kernel"
        && let Some(code) = op.code.as_deref()
        && code.trim().is_empty()
    {
        issues.push((
            "kernel.code_empty",
            format!(
                "sequence `{seq_id}` audio.kernel `{}` requires non-empty code",
                op.id
            ),
        ));
    }
}
