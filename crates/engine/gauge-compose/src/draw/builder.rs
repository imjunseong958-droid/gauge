//! How a Layer-P/E sequence is planned for drawing ([`Builder`]).

use super::*;

/// Plans a sequence's Layer-P physics/visual domains and Layer-E output graph, gathering
/// media sources and kernel effects to validate up front.
pub(super) struct Builder<'a> {
    pub(super) project: &'a Project,
    pub(super) clips: Vec<ClipSource>,
    /// Optical effects to prepare/validate up front (e.g. LUT files and DSL programs).
    pub(super) effects: Vec<Effect>,
    /// The program is an HDR sequence, so footage keeps what SDR could not show.
    pub(super) hdr: bool,
}

/// Say what of `sequence`'s sound the effects that draw it do not hear: what the mixer left
/// out of its plan.
pub(crate) fn silent_to_effects(
    sequence: &Sequence,
    left: std::result::Result<&[gauge_audio::PlanError], &gauge_audio::PlanError>,
) {
    for error in left.unwrap_or_default() {
        log::warn!(
            "in sequence `{}`, silent to effects that draw its sound: {error}",
            sequence.id
        );
    }
}

impl<'a> Builder<'a> {
    pub(super) fn sequence(&mut self, sequence: &'a Sequence) -> Result<SequencePlan> {
        let (width, height) = canvas(sequence);
        let mut sounds = Vec::new();
        let metres_per_frame_height = sequence.metres_per_frame_height();
        let frame = sequence
            .world
            .as_ref()
            .map_or(gauge_model::world::SpatialFrame::MetricYUp, |w| w.frame);
        let mut physics_digest: Option<u64> = None;
        let env_cache = sequence
            .world
            .as_ref()
            .filter(|w| w.physics.is_some())
            .and_then(|world| {
                let spec = gauge_world::env::EnvSpec::from_world(
                    sequence.id.as_str(),
                    world,
                    metres_per_frame_height,
                );
                three_d::physics::env_cache::SimEnvTimelineCache::new(spec, 0).ok()
            })
            .map(|cache| {
                physics_digest = Some(cache.digest());
                Arc::new(std::sync::Mutex::new(cache))
            });
        let output = sequence
            .world
            .as_ref()
            .and_then(|w| w.output.as_deref())
            .filter(|o| !o.is_empty())
            .cloned();
        let output_digest = sequence
            .world
            .as_ref()
            .map(gauge_model::World::output_digest)
            .filter(|_| output.is_some());
        let mut overlay_pictures = HashMap::new();
        let mut overlay_sources = HashMap::new();
        if let Some(graph) = output.as_ref() {
            for op in &graph.optical_ops {
                if op.enabled {
                    self.effects.push(op.to_optical_effect());
                }
            }
            for cut in &graph.cuts {
                for op in &cut.optical_ops {
                    if op.enabled {
                        self.effects.push(op.to_optical_effect());
                    }
                }
            }
            for ov in &graph.overlays {
                if !ov.enabled {
                    continue;
                }
                for op in &ov.effects {
                    if op.enabled {
                        self.effects.push(op.to_optical_effect());
                    }
                }
                if let Some(gen_id) = match ov.kind {
                    gauge_model::world::OverlayKind::Shape => Some("shape"),
                    gauge_model::world::OverlayKind::Particles => Some("particles"),
                    _ => None,
                } && let Some(src) = domains::source(gen_id)
                {
                    overlay_sources.insert(ov.id.clone(), src);
                }
                if matches!(
                    ov.kind,
                    gauge_model::world::OverlayKind::Graphic
                        | gauge_model::world::OverlayKind::Vector
                ) && let Some(asset_path) = ov
                    .asset_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let (src_path, src_rate, src_frames, src_w, src_h, alpha, deep) =
                        if let Some(media) = self.project.media(asset_path)
                            && let Some(video) = media.video
                        {
                            let made = crate::packets::names_packets(&media.path);
                            let alpha = video.alpha && !made;
                            let deep = if made {
                                Some(crate::footage::input_transform(
                                    gauge_model::ColorSpace::Linear709,
                                    self.hdr,
                                ))
                            } else {
                                video
                                    .is_deep()
                                    .then(|| crate::footage::input_transform(video.color, self.hdr))
                            };
                            (
                                media.path.clone(),
                                media.rate,
                                frame_count(media.rate, media.duration),
                                video.width,
                                video.height,
                                alpha,
                                deep,
                            )
                        } else {
                            let dur = Time::from_flicks(ov.duration_flicks.max(1));
                            (
                                asset_path.to_owned(),
                                sequence.rate,
                                frame_count(sequence.rate, dur).max(1),
                                width,
                                height,
                                true,
                                None,
                            )
                        };
                    let dur = Time::from_flicks(ov.duration_flicks.max(1));
                    self.clips.push(ClipSource {
                        path: src_path,
                        rate: src_rate,
                        frames: src_frames,
                        width: src_w,
                        height: src_h,
                        alpha,
                        deep,
                        retime: gauge_model::Retime::Frames,
                        map: TimeMap::new(Time::ZERO, dur, Time::ZERO, &gauge_model::Speed::ONE)
                            .into_owned(),
                    });
                    overlay_pictures.insert(ov.id.clone(), self.clips.len() - 1);
                }
            }
        }
        let mut visual_meshes = Vec::new();
        let mut visual_texts = Vec::new();
        let mut world_lights = Vec::new();
        let mut world_sensors = Vec::new();
        let mut world_annotations = Vec::new();
        let mut world_media = Vec::new();
        let mut has_environment_shell = false;
        if let Some(world) = sequence.world.as_ref()
            && let Some(phys) = world.physics.as_deref()
        {
            // Fold Layer-P visual declarative digest (VisualMesh, LightDecl, visual MediaSourceDecl,
            // etc., excluding pure-audio `AudioBed` sources so audio-only gain/timing edits never
            // invalidate video frame/section cache keys) into `physics_digest`.
            let mut visual_phys = phys.clone();
            visual_phys
                .media_sources
                .retain(|m| m.kind != gauge_model::world::MediaSourceKind::AudioBed);
            let visual_world = gauge_model::World {
                frame: world.frame,
                clock_strata: world.clock_strata.clone(),
                fps: world.fps,
                seconds: world.seconds,
                physics: Some(Box::new(visual_phys)),
                ..gauge_model::World::default()
            };
            let p_bytes = visual_world.physics_digest();
            let p_u64 = u64::from_le_bytes(p_bytes[..8].try_into().unwrap_or([0; 8]));
            physics_digest = Some(physics_digest.unwrap_or(0) ^ p_u64);

            let is_metric = frame == gauge_model::world::SpatialFrame::MetricYUp;
            let lift_se3 = |t: gauge_geom::lie::Se3| {
                if is_metric {
                    t
                } else {
                    gauge_geom::space::legacy_world_to_metric_se3(t, metres_per_frame_height)
                }
            };
            let length_scale = if is_metric {
                1.0
            } else {
                metres_per_frame_height
            };
            for (idx, domain) in phys.domains.iter().enumerate() {
                match domain {
                    gauge_model::world::PhysicsDomainSpec::VisualMesh {
                        id,
                        asset_path,
                        geo_graph,
                        pose,
                        scale,
                        is_environment_shell,
                        material_override,
                        props,
                    } => {
                        let mut lifted_props = props.as_deref().cloned();
                        if let Some(p) = lifted_props.as_mut()
                            && let Some(fh) = p.fit_height.as_mut()
                        {
                            *fh *= length_scale;
                        }
                        let is_shell = *is_environment_shell
                            || lifted_props
                                .as_ref()
                                .and_then(|p| p.role.as_deref())
                                .is_some_and(|r| r == "shell");
                        if is_shell
                            && lifted_props
                                .as_ref()
                                .and_then(|p| p.enabled)
                                .unwrap_or(true)
                        {
                            has_environment_shell = true;
                        }
                        let model_id = Id::new(id.as_str()).unwrap_or_else(|_| {
                            Id::new(format!("vm_{idx}")).expect("valid synthetic visual mesh id")
                        });
                        let lifted_scale =
                            if lifted_props.as_ref().and_then(|p| p.fit_height).is_some() {
                                *scale
                            } else {
                                [
                                    scale[0] * length_scale,
                                    scale[1] * length_scale,
                                    scale[2] * length_scale,
                                ]
                            };
                        visual_meshes.push(VisualMeshPlan {
                            id: model_id,
                            raw_id: id.clone(),
                            asset_path: asset_path.clone(),
                            geo_graph: geo_graph.clone(),
                            pose_metric: lift_se3(*pose),
                            scale: lifted_scale,
                            is_environment_shell: is_shell,
                            material_override: material_override.clone(),
                            props: lifted_props,
                            fps: sequence.rate.fps(),
                        });
                    }
                    gauge_model::world::PhysicsDomainSpec::VisualText {
                        id,
                        text,
                        pose,
                        scale,
                        parent,
                        font,
                        size_m,
                        color_rgb,
                        opacity,
                        enabled,
                    } => {
                        let model_id = Id::new(id.as_str()).unwrap_or_else(|_| {
                            Id::new(format!("vt_{idx}")).expect("valid synthetic visual text id")
                        });
                        visual_texts.push(VisualTextPlan {
                            id: model_id,
                            raw_id: id.clone(),
                            text: text.clone(),
                            pose_metric: lift_se3(*pose),
                            scale: *scale,
                            parent: parent.clone(),
                            font: font.clone(),
                            size_m: *size_m * length_scale,
                            color_rgb: *color_rgb,
                            opacity: *opacity,
                            enabled: *enabled,
                        });
                    }
                    _ => {}
                }
            }
            world_lights = phys
                .lights
                .iter()
                .map(|light| {
                    let mut lifted = light.clone();
                    lifted.pose = lift_se3(light.pose);
                    if !is_metric {
                        if let Some(r) = lifted.radius_m.as_mut() {
                            *r *= length_scale;
                        }
                        if lifted.kind == gauge_model::world::LightKind::Directional {
                            lifted.pose.trans = [
                                -lifted.pose.trans[0],
                                -lifted.pose.trans[1],
                                -lifted.pose.trans[2],
                            ];
                        }
                    }
                    lifted
                })
                .collect();
            world_sensors = phys
                .sensors
                .iter()
                .map(|sensor| {
                    let mut lifted = sensor.clone();
                    lifted.pose = lift_se3(sensor.pose);
                    lifted
                })
                .collect();
            world_annotations = phys
                .annotations
                .iter()
                .map(|ann| {
                    let mut lifted = ann.clone();
                    if !is_metric
                        && let gauge_model::world::AnnotationValue::Se3Spline(pts) =
                            &mut lifted.value
                    {
                        for (_, p) in pts.iter_mut() {
                            *p = lift_se3(*p);
                        }
                    }
                    lifted
                })
                .collect();
            for (idx, ms) in phys.media_sources.iter().enumerate() {
                if !ms.enabled {
                    continue;
                }
                if !matches!(
                    ms.kind,
                    gauge_model::world::MediaSourceKind::VideoScreen
                        | gauge_model::world::MediaSourceKind::BackdropPlate
                ) {
                    continue;
                }
                let raw_path = ms.media_path.trim();
                if raw_path.is_empty() {
                    continue;
                }
                let matched_media = self
                    .project
                    .media(raw_path)
                    .or_else(|| self.project.media.iter().find(|m| m.path == raw_path));
                let (
                    src_path,
                    src_rate,
                    src_frames,
                    src_w,
                    src_h,
                    alpha,
                    deep,
                    color_depth,
                    media_dur_flicks,
                ) = if let Some(media) = matched_media
                    && let Some(video) = media.video
                {
                    let made = crate::packets::names_packets(&media.path);
                    let alpha = video.alpha && !made;
                    let deep = if made {
                        Some(crate::footage::input_transform(
                            gauge_model::ColorSpace::Linear709,
                            self.hdr,
                        ))
                    } else {
                        video
                            .is_deep()
                            .then(|| crate::footage::input_transform(video.color, self.hdr))
                    };
                    let color_depth = if made {
                        (gauge_model::ColorSpace::Linear709, 16, alpha)
                    } else {
                        (video.color, video.bits, alpha)
                    };
                    (
                        media.path.clone(),
                        media.rate,
                        frame_count(media.rate, media.duration).max(1),
                        video.width,
                        video.height,
                        alpha,
                        deep,
                        color_depth,
                        Some(media.duration.flicks()),
                    )
                } else {
                    let is_still = std::path::Path::new(raw_path)
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|ext| {
                            matches!(
                                ext.to_ascii_lowercase().as_str(),
                                "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tga" | "tif" | "tiff"
                            )
                        });
                    let span = ms
                        .duration_flicks
                        .filter(|&d| d > 0)
                        .map(Time::from_flicks)
                        .unwrap_or_else(|| {
                            sequence
                                .duration()
                                .max(Time::from_seconds(1.0).unwrap_or(Time::ZERO))
                        });
                    let frames = if is_still {
                        1
                    } else {
                        frame_count(sequence.rate, span).max(1)
                    };
                    (
                        raw_path.to_owned(),
                        sequence.rate,
                        frames,
                        width,
                        height,
                        true,
                        None,
                        (gauge_model::ColorSpace::Rec709, 8, true),
                        ms.duration_flicks.filter(|&d| d > 0),
                    )
                };
                let file_stamp = std::fs::metadata(&src_path)
                    .ok()
                    .and_then(|meta| Some((meta.len(), meta.modified().ok()?)));
                let map_span = Time::from_flicks(i64::MAX / 4);
                self.clips.push(ClipSource {
                    path: src_path.clone(),
                    rate: src_rate,
                    frames: src_frames,
                    width: src_w,
                    height: src_h,
                    alpha,
                    deep,
                    retime: gauge_model::Retime::Frames,
                    map: TimeMap::new(Time::ZERO, map_span, Time::ZERO, &gauge_model::Speed::ONE)
                        .into_owned(),
                });
                let model_id = Id::new(ms.id.as_str()).unwrap_or_else(|_| {
                    Id::new(format!("wm_{idx}")).expect("valid synthetic world media id")
                });
                world_media.push(WorldMediaPlan {
                    id: model_id,
                    kind: ms.kind,
                    clip_source_idx: self.clips.len() - 1,
                    src_size: (src_w, src_h),
                    pose_metric: lift_se3(ms.pose),
                    size_m: ms.size_m,
                    start_flicks: ms.start_flicks,
                    source_in_flicks: ms.source_in_flicks,
                    duration_flicks: ms.duration_flicks,
                    media_duration_flicks: media_dur_flicks,
                    rate_scale: ms.rate_scale,
                    loop_media: ms.loop_media,
                    file_stamp,
                    src_path,
                    color_depth,
                });
            }
        }
        if output.is_some() || env_cache.is_some() {
            sounds.push(SoundPlan {
                id: "__world_mix".to_owned(),
                stem: None,
            });
        }
        Ok(SequencePlan {
            id: sequence.id.clone(),
            env_cache,
            frame,
            metres_per_frame_height,
            physics_digest,
            audio_digest: None,
            audio_table: None,
            warp: sequence.warp.clone(),
            output,
            output_digest,
            overlay_pictures,
            overlay_sources,
            visual_meshes,
            visual_texts,
            world_lights,
            world_sensors,
            world_annotations,
            has_environment_shell,
            world_media,
            name: sequence.name.clone(),
            width,
            height,
            rate: sequence.rate,
            drop_frame: sequence.drop_frame,
            duration: sequence.duration(),
            sounds,
        })
    }
}
