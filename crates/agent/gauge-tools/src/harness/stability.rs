//! Temporal stability (`look` with `flicker`) and L5 camera sensor matching (`look` with `matchSensor`).

use super::tools::{FlickerWith, MatchSensorInput};
use super::{program, program_position};
use crate::{GaugeMcpRouter, McpCode, McpError};
use gauge_compose::{Accel, ComposeOptions, Compositor};
use gauge_engine::analysis::flicker::{
    analyze_sequence, FlickerOptions, DEFAULT_MAX_FRAMES, MAX_ANALYSIS_FRAMES,
};
use gauge_engine::analysis::sensor::{measure_fingerprint, solve_sensor_match};
use gauge_lang::Clock;
use gauge_model::world::{
    MediaSourceDecl, MediaSourceKind, ObserverCut, OutputGraph, SensorDecl, SensorKind, World,
};
use gauge_model::{Id, Project, Sequence, Time};
use serde_json::{json, Value};

fn find_world_video_mid(seq: &Sequence, target_id: &str) -> Option<(Time, Option<(i64, i64)>)> {
    let world = seq.world.as_ref()?;
    if let Some(out) = world.output.as_deref()
        && let Some(cut) = out.cuts.iter().find(|c| c.id == target_id)
    {
        return Some((
            Time::from_flicks(cut.out_start_flicks + cut.duration_flicks / 2),
            Some((cut.out_start_flicks, cut.duration_flicks)),
        ));
    }
    if let Some(ms) = world.physics.as_deref().and_then(|p| {
        p.media_sources.iter().find(|m| {
            m.id == target_id
                && matches!(
                    m.kind,
                    MediaSourceKind::BackdropPlate | MediaSourceKind::VideoScreen
                )
        })
    }) {
        let dur = ms
            .duration_flicks
            .unwrap_or_else(|| seq.duration().flicks().max(1));
        return Some((
            Time::from_flicks(ms.start_flicks + dur / 2),
            ms.duration_flicks.map(|d| (ms.start_flicks, d)),
        ));
    }
    if target_id == "world" || target_id == seq.id.as_str() {
        return Some((Time::from_flicks(seq.duration().flicks() / 2), None));
    }
    None
}

impl GaugeMcpRouter {
    /// Handle `look` with `flicker`: physics-grounded temporal stability (TCSF, Lagrangian L2
    /// global/local decomposition, cut-robust MAD, and baseline `unrender` comparison).
    pub(crate) fn look_flicker(
        &self,
        project: &Project,
        sequence_id: Option<&str>,
        revision: u64,
        from: Option<&str>,
        to: Option<&str>,
        opts_in: Option<&FlickerWith>,
    ) -> Result<Value, McpError> {
        let seq = program(project, sequence_id)?;
        let duration = seq.duration();
        if !duration.is_positive() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("sequence `{}` is empty", seq.id),
            ));
        }
        let clock = Clock::of_sequence(seq);
        let from_time = match from {
            Some(s) => program_position(project, seq, s)?,
            None => Time::ZERO,
        };
        let to_time = match to {
            Some(s) => program_position(project, seq, s)?,
            None => duration,
        };
        if from_time.is_negative() || to_time > duration || to_time <= from_time {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!(
                    "`from`–`to` must lie inside sequence `{}` (0..{}) with `to` after `from`",
                    seq.id,
                    clock.print_position(duration)
                ),
            ));
        }
        let max_frames = opts_in
            .and_then(|o| o.max_frames)
            .unwrap_or(DEFAULT_MAX_FRAMES);
        if !(3..=MAX_ANALYSIS_FRAMES).contains(&max_frames) {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("`flicker.maxFrames` must be between 3 and {MAX_ANALYSIS_FRAMES}"),
            ));
        }
        let frame_flicks = seq.rate.frame_duration().flicks().max(1);
        let available_frames = ((to_time.flicks() - from_time.flicks()) / frame_flicks) as usize;
        if available_frames < 3 {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "temporal flicker analysis requires at least 3 frames in range",
            ));
        }
        let analyzed_frames = available_frames.min(max_frames);
        let analyzed_to = Time::from_flicks(
            (from_time.flicks() + analyzed_frames as i64 * frame_flicks).min(to_time.flicks()),
        );
        let opts = FlickerOptions {
            max_frames,
            compensate_camera: opts_in.and_then(|o| o.compensate_camera).unwrap_or(true),
            regions: opts_in.and_then(|o| o.regions).unwrap_or(true),
        };
        let catalog = self.catalog();
        let mut resolved = project.clone();
        gauge_runtime::resolve_media_paths_with_catalog(&mut resolved, &catalog, &self.dir);
        let report = analyze_sequence(
            &resolved,
            &catalog,
            Some(seq.id.as_str()),
            from_time,
            analyzed_to,
            &opts,
        )
        .map_err(|e| McpError::new(McpCode::RenderFailed, e.to_string()))?;

        Ok(json!({
            "sequence": seq.id.to_string(),
            "revision": revision,
            "from": clock.print_position(from_time),
            "to": clock.print_position(analyzed_to),
            "flicker": report,
        }))
    }

    /// Handle `look` with `matchSensor`: measure source clip & target footage sensor fingerprints
    /// at native 1:1 pixel scale (multiscale noise, Poisson–Gaussian NLF, Gaussian-ACF correlation
    /// length, slanted-edge PSF & overshoot) and emit a calibrated `kernel.fx@1` or Layer-E
    /// `output optical_op` script.
    pub(crate) fn match_sensor_clip(
        &self,
        project: &Project,
        sequence_id: Option<&str>,
        revision: u64,
        req: &MatchSensorInput,
    ) -> Result<Value, McpError> {
        let seq = program(project, sequence_id)?;
        let Some((default_mid, target_window)) = find_world_video_mid(seq, &req.clip) else {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!(
                    "world video target `{}` not found in sequence `{}`",
                    req.clip, seq.id
                ),
            ));
        };
        if req.target_at.is_none() && req.target_media.is_none() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`matchSensor` requires `targetAt` (sequence position) and/or `targetMedia` (media id)",
            ));
        }

        let clock = Clock::of_sequence(seq);
        let src_time = match &req.at {
            Some(at) => program_position(project, seq, at)?,
            None => default_mid,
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
        // Measure at native 1:1 sensor pixel scale (`1.0`) so pixel-level grain and edge PSF
        // widths are not distorted by downsampling and match emitted canvas-pixel parameters.
        let scale = 1.0;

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
            if media.video.is_none() {
                return Err(McpError::new(
                    McpCode::NoVideo,
                    format!("media `{media_id}` has no video stream"),
                ));
            }
            let media_clock = Clock::of_media(&media);
            let target_time = match &req.target_at {
                Some(at) => media_clock
                    .position(at)
                    .map_err(|e| McpError::new(McpCode::InvalidArguments, e))?,
                None => Time::ZERO,
            };
            if target_time.is_negative() || target_time >= media.duration {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!(
                        "`targetAt` `{}` is outside media `{media_id}` (0..{})",
                        media_clock.print_position(target_time),
                        media_clock.print_position(media.duration)
                    ),
                ));
            }
            let target_seq_id = Id::new("sensor_match_ref").expect("valid id");
            let one_frame = media.rate.time_of(1).flicks().max(1);
            let clip_dur = Time::from_flicks(media.duration.flicks().max(one_frame));
            let mut world = World::metric_y_up();
            world.seconds = Some(clip_dur.seconds().max(0.05));
            let phys = world.physics_mut();
            phys.media_sources.push(MediaSourceDecl {
                id: "ref_plate".to_owned(),
                kind: MediaSourceKind::BackdropPlate,
                media_path: media.path.clone(),
                duration_flicks: Some(clip_dur.flicks().max(1)),
                ..MediaSourceDecl::default()
            });
            phys.sensors.push(SensorDecl {
                id: "ref_cam".to_owned(),
                kind: SensorKind::Camera,
                ..SensorDecl::default()
            });
            let mut out = OutputGraph::default();
            out.cuts.push(ObserverCut {
                id: "c0".to_owned(),
                observer_id: "ref_cam".to_owned(),
                duration_flicks: clip_dur.flicks().max(1),
                ..ObserverCut::default()
            });
            world.output = Some(Box::new(out));
            let (width, height) = media
                .video
                .as_ref()
                .map_or((seq.width, seq.height), |v| (v.width, v.height));
            let ref_seq = Sequence {
                id: target_seq_id.clone(),
                name: seq.name.clone(),
                rate: media.rate,
                drop_frame: seq.drop_frame,
                width,
                height,
                sample_rate: seq.sample_rate,
                color: seq.color,
                metres: seq.metres,
                tracks: Vec::new(),
                markers: Vec::new(),
                world: Some(world),
                warp: None,
                start: Time::ZERO,
            };
            let mut ref_project = resolved.clone();
            // Replace sequences so a user sequence named `sensor_match_ref` cannot collide.
            ref_project.sequences = vec![ref_seq];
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
                format!("{media_id}@{}", media_clock.print_position(target_time)),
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

        let src_fp = measure_fingerprint(
            &src_frame.rgba,
            src_frame.width as usize,
            src_frame.height as usize,
        );
        let dst_fp = measure_fingerprint(
            &dst_frame.rgba,
            dst_frame.width as usize,
            dst_frame.height as usize,
        );
        let sol = solve_sensor_match(&req.clip, &src_fp, &dst_fp);
        let (start_flicks, duration_flicks) = match target_window {
            Some((s, d)) => (Some(s), Some(d)),
            None => (None, None),
        };
        let script = sol
            .optical_ops(&req.clip)
            .into_iter()
            .map(|mut op| {
                op.start_flicks = start_flicks;
                op.duration_flicks = duration_flicks;
                gauge_lang::print_op(
                    project,
                    &catalog,
                    &gauge_model::Op::Output {
                        sequence: seq.id.clone(),
                        edit: gauge_model::world::OutputEdit::UpsertOpticalOp(op),
                    },
                )
            })
            .collect::<Vec<_>>()
            .join("\n");

        Ok(json!({
            "sequence": seq.id.to_string(),
            "revision": revision,
            "clip": req.clip,
            "at": clock.print_position(src_time),
            "target": target_label,
            "source": sol.source,
            "targetFingerprint": sol.target,
            "addBlurSigmaPx": sol.add_blur_sigma_px,
            "addUnsharpAmount": sol.add_unsharp_amount,
            "addUnsharpRadius": sol.add_unsharp_radius,
            "grainIntensity": sol.grain_intensity,
            "grainSize": sol.grain_size,
            "grainSaturation": sol.grain_saturation,
            "grainTones": sol.grain_tones,
            "script": script,
        }))
    }
}
