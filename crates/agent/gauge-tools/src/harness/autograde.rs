//! Differentiable Auto-Grade Solver for `look` with `matchGrade`.
//!
//! Renders the clip's source frame and the reference target frame (from a sequence position or
//! media), extracts stratified opaque sRGB pixel clouds, solves for the optimal 10-parameter
//! ASC CDL grade via `gauge_kernel::autograde::solve_cdl_match_sliced_ot` (3D Sliced Wasserstein
//! Optimal Transport + `Dual` forward-mode AD + Levenberg-Marquardt), and returns a ready-to-apply
//! `fx <clip> add kernel.fx@1 stdlib="grade.cdl" …` script.

use super::tools::MatchGradeInput;
use super::{program, program_position};
use crate::{GaugeMcpRouter, McpCode, McpError};
use gauge_compose::{Accel, ComposeOptions, Compositor};
use gauge_kernel::autograde::{extract_srgb_samples, solve_cdl_match_sliced_ot};
use gauge_lang::Clock;
use gauge_model::{Clip, Content, Id, Project, Sequence, Speed, Time, Track, TrackKind};
use serde_json::{json, Value};

/// Analysis width for fast frame sampling during 3D color cloud extraction.
const MATCH_WIDTH: f64 = 480.0;
/// Maximum stratified opaque pixel samples extracted per frame for Sliced Wasserstein OT.
const MATCH_SAMPLES: usize = 256;

fn round4(v: f32) -> f64 {
    ((f64::from(v) * 10_000.0).round() / 10_000.0) + 0.0
}

fn find_clip<'a>(seq: &'a Sequence, clip_id: &str) -> Option<&'a Clip> {
    seq.tracks
        .iter()
        .flat_map(|t| &t.clips)
        .find(|c| c.id.as_str() == clip_id)
}

impl GaugeMcpRouter {
    /// Handle `look` with `matchGrade`: solve an ASC CDL grade matching `clip` to a target frame.
    pub(crate) fn match_grade_clip(
        &self,
        project: &Project,
        sequence_id: Option<&str>,
        revision: u64,
        req: &MatchGradeInput,
    ) -> Result<Value, McpError> {
        let seq = program(project, sequence_id)?;
        let Some(clip) = find_clip(seq, &req.clip) else {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("clip `{}` not found in sequence `{}`", req.clip, seq.id),
            ));
        };
        if req.target_at.is_none() && req.target_media.is_none() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`matchGrade` requires `targetAt` (sequence position) and/or `targetMedia` (media id)",
            ));
        }

        let clock = Clock::of_sequence(seq);
        let src_time = match &req.at {
            Some(at) => program_position(project, seq, at)?,
            None => Time::from_flicks(clip.start.flicks() + clip.duration.flicks() / 2),
        };
        let duration = seq.duration();
        if src_time.is_negative() || src_time >= duration {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!(
                    "source position `{}` is outside sequence `{}`",
                    clock.print_position(src_time),
                    seq.id
                ),
            ));
        }

        let catalog = self.catalog();
        let mut resolved = project.clone();
        gauge_runtime::resolve_media_paths_with_catalog(&mut resolved, &catalog, &self.dir);
        let scale = (MATCH_WIDTH / f64::from(seq.width.max(1))).clamp(0.1, 1.0);

        let compositor = Compositor::new(
            &resolved,
            &catalog,
            &ComposeOptions {
                sequence: Some(seq.id.to_string()),
                accel: Accel::Always,
                ..Default::default()
            },
        )
        .map_err(|e| McpError::new(McpCode::RenderFailed, e.to_string()))?;
        let src_frame = compositor.frame(src_time, scale);

        let (dst_frame, target_label) = if let Some(media_id) = &req.target_media {
            let Some(media) = resolved.media(media_id.as_str()).cloned() else {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!("media `{media_id}` not found in project"),
                ));
            };
            let target_time = match &req.target_at {
                Some(at) => program_position(&resolved, seq, at)?,
                None => Time::ZERO,
            };
            let target_seq_id = Id::new("autograde_ref").expect("valid id");
            let one_frame = seq.rate.time_of(1).flicks().max(1);
            let clip_dur = Time::from_flicks(
                (target_time.flicks() + one_frame).max(media.duration.flicks().max(one_frame)),
            );
            let ref_clip = Clip::new(
                Id::new("ref_clip").expect("valid id"),
                Content::Media {
                    media: media.id.clone(),
                    source_in: Time::ZERO,
                    speed: Speed::ONE,
                },
                Time::ZERO,
                clip_dur,
            );
            let mut ref_track = Track::new(Id::new("V1").expect("valid id"), TrackKind::Video);
            ref_track.clips.push(ref_clip);
            let mut ref_seq = seq.clone();
            ref_seq.id = target_seq_id.clone();
            ref_seq.tracks = vec![ref_track];
            let mut ref_project = resolved.clone();
            ref_project.sequences.push(ref_seq);
            let ref_comp = Compositor::new(
                &ref_project,
                &catalog,
                &ComposeOptions {
                    sequence: Some(target_seq_id.to_string()),
                    accel: Accel::Always,
                    ..Default::default()
                },
            )
            .map_err(|e| McpError::new(McpCode::RenderFailed, e.to_string()))?;
            let frame = ref_comp.frame(target_time, scale);
            (
                frame,
                format!("{media_id}@{}", clock.print_position(target_time)),
            )
        } else {
            let at_str = req.target_at.as_deref().expect("checked above");
            let target_time = program_position(project, seq, at_str)?;
            if target_time.is_negative() || target_time >= duration {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!("`targetAt` `{at_str}` is outside sequence `{}`", seq.id),
                ));
            }
            (compositor.frame(target_time, scale), at_str.to_owned())
        };

        let srgb_to_linear = |c: f32| {
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        let src_samples: Vec<[f32; 3]> = extract_srgb_samples(&src_frame.rgba, MATCH_SAMPLES)
            .into_iter()
            .map(|rgb| rgb.map(srgb_to_linear))
            .collect();
        let dst_samples: Vec<[f32; 3]> = extract_srgb_samples(&dst_frame.rgba, MATCH_SAMPLES)
            .into_iter()
            .map(|rgb| rgb.map(srgb_to_linear))
            .collect();
        if src_samples.is_empty() || dst_samples.is_empty() {
            return Err(McpError::new(
                McpCode::RenderFailed,
                "source or target frame has no opaque pixels to match",
            ));
        }

        let sol = solve_cdl_match_sliced_ot(&src_samples, &dst_samples, 40);
        let g = sol.grade;
        let power_spread = (g.power[0] - g.power[1])
            .abs()
            .max((g.power[1] - g.power[2]).abs())
            .max((g.power[0] - g.power[2]).abs());
        let script = if power_spread <= 0.002 {
            let power = (g.power[0] + g.power[1] + g.power[2]) / 3.0;
            format!(
                "fx {} add kernel.fx@1 stdlib=\"grade.cdl\" p0={} p1={} p2={} p3={} p4={} p5={} p6={} p7={}",
                req.clip,
                round4(g.slope[0]),
                round4(g.slope[1]),
                round4(g.slope[2]),
                round4(g.offset[0]),
                round4(g.offset[1]),
                round4(g.offset[2]),
                round4(power),
                round4(g.saturation),
            )
        } else {
            // Preserve all 10 ASC CDL degrees of freedom (including per-channel RGB power) using a
            // constant parameterized sign-preserving kernel so GPU_CACHE compiles once (0% thrash)
            // and negative BT.2020/wide-gamut channels are never clipped before saturation.
            // Both stages are `op=map`, so Gauge's E-Graph fuses them into a single GPU pass.
            const CDL_POWER_SAT_DSL: &str = "let a = color.w; let rgb = color.xyz / max(a, 1e-5); let mag = abs(rgb); let p = sign(rgb) * pow(max(mag, vec3(1e-7)), max(vec3(p0, p1, p2), vec3(0.05))) * step(vec3(1e-7), mag); vec4(mix(vec3(luma(p)), p, max(p3, 0.0)) * a, a)";
            format!(
                "fx {} add kernel.fx@1 stdlib=\"grade.cdl\" p0={} p1={} p2={} p3={} p4={} p5={} p6=1 p7=1\n\
                 fx {} add kernel.fx@1 code=\"{CDL_POWER_SAT_DSL}\" p0={} p1={} p2={} p3={}",
                req.clip,
                round4(g.slope[0]),
                round4(g.slope[1]),
                round4(g.slope[2]),
                round4(g.offset[0]),
                round4(g.offset[1]),
                round4(g.offset[2]),
                req.clip,
                round4(g.power[0]),
                round4(g.power[1]),
                round4(g.power[2]),
                round4(g.saturation),
            )
        };

        Ok(json!({
            "sequence": seq.id.to_string(),
            "revision": revision,
            "clip": req.clip,
            "at": clock.print_position(src_time),
            "target": target_label,
            "cdl": {
                "slope": [round4(g.slope[0]), round4(g.slope[1]), round4(g.slope[2])],
                "offset": [round4(g.offset[0]), round4(g.offset[1]), round4(g.offset[2])],
                "power": [round4(g.power[0]), round4(g.power[1]), round4(g.power[2])],
                "saturation": round4(g.saturation),
            },
            "beforeRms": round4(sol.before_rms),
            "afterRms": round4(sol.after_rms),
            "iterations": sol.iterations,
            "converged": sol.converged,
            "script": script,
        }))
    }
}
