//! Lowering Layer-E `OutputGraph` typed `EditOp`s into `gauge_model::Op::Output`.

use super::{invalid, sequence_or_first};
use gauge_model::{
    ObserverCut, Op, OutputEdit, OutputKernelOp, OutputOverlay, OverlayKind, OverlayStage, Project,
};
use gauge_protocol::{EditOp, RuntimeError};

fn sec_to_flicks(sec: f64, label: &str) -> Result<i64, RuntimeError> {
    if !sec.is_finite() {
        return Err(invalid(format!("{label} must be finite")));
    }
    Ok((sec * gauge_model::time::FLICKS_PER_SECOND as f64).round() as i64)
}

pub(super) fn lower_output_edit(project: &Project, op: &EditOp) -> Result<Op, RuntimeError> {
    let (seq_opt, edit) = match op {
        EditOp::OutputCutSet {
            id,
            observer_id,
            layer,
            out_start,
            duration,
            world_start,
            time_scale,
            audio_observer_id,
            audio_offset,
            transition,
            transition_duration,
            blend,
            opacity,
            sequence,
        } => (
            sequence,
            OutputEdit::UpsertCut(ObserverCut {
                id: id.clone(),
                observer_id: observer_id.clone(),
                layer: layer.unwrap_or(0),
                out_start_flicks: sec_to_flicks(*out_start, "out_start")?,
                duration_flicks: sec_to_flicks(*duration, "duration")?,
                world_start_flicks: sec_to_flicks(*world_start, "world_start")?,
                time_scale: time_scale.unwrap_or(1.0),
                audio_observer_id: audio_observer_id.clone(),
                audio_offset_flicks: sec_to_flicks(audio_offset.unwrap_or(0.0), "audio_offset")?,
                transition: transition.clone(),
                transition_flicks: sec_to_flicks(
                    transition_duration.unwrap_or(0.0),
                    "transition_duration",
                )?,
                blend: blend.clone(),
                opacity: opacity.unwrap_or(1.0),
                ..Default::default()
            }),
        ),
        EditOp::OutputCutRemove { id, sequence } => {
            (sequence, OutputEdit::RemoveCut { id: id.clone() })
        }
        EditOp::OutputOpSet {
            channel,
            id,
            kind,
            kernel_op,
            code,
            asset_path,
            params,
            mix,
            opacity,
            blend,
            enabled,
            sequence,
        } => {
            let item = OutputKernelOp {
                id: id.clone(),
                kind: kind.clone(),
                op: kernel_op.clone(),
                code: code.clone(),
                asset_path: asset_path.clone(),
                params: params.clone(),
                mix: mix.unwrap_or(1.0),
                opacity: opacity.unwrap_or(1.0),
                blend: blend.clone(),
                enabled: enabled.unwrap_or(true),
                ..Default::default()
            };
            let edit = match channel.as_str() {
                "optical" => OutputEdit::UpsertOpticalOp(item),
                "audio" => OutputEdit::UpsertAudioOp(item),
                other => return Err(invalid(format!("unknown output channel `{other}`"))),
            };
            (sequence, edit)
        }
        EditOp::OutputOpToggle {
            channel,
            id,
            enabled,
            sequence,
        } => {
            let edit = match channel.as_str() {
                "optical" => OutputEdit::SetOpticalOpEnabled {
                    id: id.clone(),
                    enabled: *enabled,
                },
                "audio" => OutputEdit::SetAudioOpEnabled {
                    id: id.clone(),
                    enabled: *enabled,
                },
                other => return Err(invalid(format!("unknown output channel `{other}`"))),
            };
            (sequence, edit)
        }
        EditOp::OutputOpRemove {
            channel,
            id,
            sequence,
        } => {
            let edit = match channel.as_str() {
                "optical" => OutputEdit::RemoveOpticalOp { id: id.clone() },
                "audio" => OutputEdit::RemoveAudioOp { id: id.clone() },
                other => return Err(invalid(format!("unknown output channel `{other}`"))),
            };
            (sequence, edit)
        }
        EditOp::OutputOverlaySet {
            id,
            kind,
            stage,
            z_order,
            start,
            duration,
            text,
            asset_path,
            rect_norm,
            opacity,
            blend,
            enabled,
            sequence,
        } => {
            let k = OverlayKind::from_id(kind)
                .ok_or_else(|| invalid(format!("unknown overlay kind `{kind}`")))?;
            let st = match stage.as_deref() {
                Some(s) => OverlayStage::from_id(s)
                    .ok_or_else(|| invalid(format!("unknown overlay stage `{s}`")))?,
                None => OverlayStage::PostGrade,
            };
            (
                sequence,
                OutputEdit::UpsertOverlay(OutputOverlay {
                    id: id.clone(),
                    kind: k,
                    stage: st,
                    z_order: z_order.unwrap_or(0),
                    start_flicks: sec_to_flicks(*start, "start")?,
                    duration_flicks: sec_to_flicks(*duration, "duration")?,
                    text: text.clone(),
                    asset_path: asset_path.clone(),
                    rect_norm: rect_norm.unwrap_or([0.0, 0.0, 1.0, 1.0]),
                    opacity: opacity.unwrap_or(1.0),
                    blend: blend.clone(),
                    enabled: enabled.unwrap_or(true),
                    ..Default::default()
                }),
            )
        }
        EditOp::OutputOverlayRemove { id, sequence } => {
            (sequence, OutputEdit::RemoveOverlay { id: id.clone() })
        }
        _ => unreachable!(),
    };
    Ok(Op::Output {
        sequence: sequence_or_first(project, seq_opt)?.id.clone(),
        edit,
    })
}
