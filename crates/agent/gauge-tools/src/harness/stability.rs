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
use gauge_model::{Clip, Content, Id, Project, Sequence, Speed, Time, Track, TrackKind};
use serde_json::{json, Value};

fn find_video_clip<'a>(seq: &'a Sequence, clip_id: &str) -> Option<&'a Clip> {
    seq.tracks
        .iter()
        .filter(|t| t.kind == TrackKind::Video)
        .flat_map(|t| &t.clips)
        .find(|c| c.id.as_str() == clip_id)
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
    /// length, slanted-edge PSF & overshoot) and emit a calibrated `kernel.fx@1`
    /// (`op=blur`, `op=unsharp`, `stdlib="grade.film_grain"`) script.
    pub(crate) fn match_sensor_clip(
        &self,
        project: &Project,
        sequence_id: Option<&str>,
        revision: u64,
        req: &MatchSensorInput,
    ) -> Result<Value, McpError> {
        let seq = program(project, sequence_id)?;
        let Some(clip) = find_video_clip(seq, &req.clip) else {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!(
                    "video clip `{}` not found in sequence `{}`",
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
            ref_seq.rate = media.rate;
            if let Some(video) = &media.video {
                ref_seq.width = video.width;
                ref_seq.height = video.height;
            }
            ref_seq.tracks = vec![ref_track];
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
            "script": sol.script,
        }))
    }
}
