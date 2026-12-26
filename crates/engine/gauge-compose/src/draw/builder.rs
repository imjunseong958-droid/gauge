//! How a project's sequences are planned for drawing ([`Builder`]): each track's clips with their
//! spans and transitions, each clip's source, effects, blend, and how large it is ever shown,
//! nested sequences once each, and what is refused as unsupported; with the number for all about a
//! clip that does not change over time that its frames are kept by.

use super::*;

/// Nested sequences deeper than this are refused, as the graph refuses
/// them.
pub(super) const MAX_NESTING: usize = 16;

/// Plans a program's sequences, the program's first and then those nested in it, gathering the
/// media they decode and the effects they run.
pub(super) struct Builder<'a> {
    pub(super) project: &'a Project,
    pub(super) catalog: &'a Catalog,
    /// Planned sequences by index; `None` while one is being planned.
    pub(super) sequences: Vec<Option<SequencePlan>>,
    /// The index of each nested sequence planned.
    pub(super) built: HashMap<Id, usize>,
    pub(super) clips: Vec<ClipSource>,
    pub(super) nesting: Vec<Id>,
    /// The effects of every clip planned, for the LUT files they name.
    pub(super) effects: Vec<Effect>,
    /// The program is an HDR sequence, so footage keeps what SDR could not show.
    pub(super) hdr: bool,
}

/// A clip's span on its track, from when to when it shows with its transitions' handles.
type Span = (Time, Time);

/// A video transition (`kernel.transition`) on a track: the places on the track of the clips it
/// leaves and enters, what it is with its parameters, and from when to when.
type Mix = (usize, usize, FxDef, Params, Time, Time);

/// What a clip draws from, the source's size in its own pixels, whether it is fitted to the
/// canvas, and whether its picture may be clear in places.
type Sourced = (Source, (u32, u32), bool, bool);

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
        let mut tracks = Vec::new();
        let mut captions = Vec::new();
        let mut sounds = Vec::new();
        for track in &sequence.tracks {
            match track.kind {
                TrackKind::Audio => sounds.push(SoundPlan {
                    id: track.id.to_string(),
                    stem: None,
                }),
                TrackKind::Video if track.enabled => tracks.push(self.track(sequence, track)?),
                // Effects read hidden tracks too; one that cannot be drawn
                // reads as empty, unless a sequence it holds could not be
                // planned, which leaves that sequence no plan to draw by.
                TrackKind::Video => {
                    let planned = self.sequences.len();
                    match self.track(sequence, track) {
                        Ok(plan) => tracks.push(plan),
                        Err(error) if self.sequences[planned..].iter().any(Option::is_none) => {
                            return Err(error)
                        }
                        Err(_) => tracks.push(TrackPlan {
                            id: track.id.clone(),
                            shows: false,
                            shown: Vec::new(),
                            pairs: Vec::new(),
                        }),
                    }
                }
                TrackKind::Subtitle if track.enabled => push_captions(track, &mut captions),
                _ => {}
            }
        }
        let rigs = rigs(sequence, &tracks);
        let metres_per_frame_height = sequence.metres_per_frame_height();
        let frame = sequence.world.as_ref().map_or(
            gauge_model::world::SpatialFrame::LegacyFrameHeightsYDown,
            |w| w.frame,
        );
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
        // Never run legacy `SequencePhysics` alongside a unified `SimEnvTimelineCache`:
        // a sequence with `world.physics` uses `SimEnv` as its single physics authority.
        let physics = if env_cache.is_some() {
            None
        } else {
            match three_d::physics::build_sequence_physics(
                &tracks,
                &rigs,
                (width, height),
                sequence.rate,
            ) {
                Some((world, digest)) => {
                    physics_digest = Some(digest);
                    Some(Arc::new(std::sync::Mutex::new(world)))
                }
                None => None,
            }
        };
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
            // Fold Layer-P declarative digest (VisualMesh, LightDecl, MediaSourceDecl, etc.) into
            // `physics_digest` so edits to visual assets/screens invalidate frame keys without
            // ever depending on Layer-E `OutputGraph`.
            let p_bytes = world.physics_digest();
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
                        visual_meshes.push(VisualMeshPlan {
                            id: model_id,
                            raw_id: id.clone(),
                            asset_path: asset_path.clone(),
                            geo_graph: geo_graph.clone(),
                            pose_metric: lift_se3(*pose),
                            scale: *scale,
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
                    if !is_metric && lifted.kind == gauge_model::world::LightKind::Directional {
                        lifted.pose.trans = [
                            -lifted.pose.trans[0],
                            -lifted.pose.trans[1],
                            -lifted.pose.trans[2],
                        ];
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
                let (src_path, src_rate, src_frames, src_w, src_h, alpha, deep, media_dur_flicks) =
                    if let Some(media) = matched_media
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
                            frame_count(media.rate, media.duration).max(1),
                            video.width,
                            video.height,
                            alpha,
                            deep,
                            Some(media.duration.flicks()),
                        )
                    } else {
                        let is_still = std::path::Path::new(raw_path)
                            .extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|ext| {
                                matches!(
                                    ext.to_ascii_lowercase().as_str(),
                                    "png"
                                        | "jpg"
                                        | "jpeg"
                                        | "webp"
                                        | "bmp"
                                        | "tga"
                                        | "tif"
                                        | "tiff"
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
                            ms.duration_flicks.filter(|&d| d > 0),
                        )
                    };
                let map_span = Time::from_flicks(i64::MAX / 4);
                self.clips.push(ClipSource {
                    path: src_path,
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
                });
            }
        }
        if (output.is_some() || env_cache.is_some())
            && !sounds.iter().any(|sound| sound.id == "__world_mix")
        {
            sounds.push(SoundPlan {
                id: "__world_mix".to_owned(),
                stem: None,
            });
        }
        Ok(SequencePlan {
            id: sequence.id.clone(),
            rigs,
            physics,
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
            tracks,
            sounds,
            captions,
        })
    }

    fn track(&mut self, sequence: &'a Sequence, track: &'a Track) -> Result<TrackPlan> {
        let rate = sequence.rate;
        let mut spans: Vec<Span> = track
            .clips
            .iter()
            .map(|clip| (clip.start, clip.end()))
            .collect();
        let mut mixes = Vec::new();
        for transition in &track.transitions {
            let (Some(from), Some(to)) = (
                track.clip_index(transition.from.as_str()),
                track.clip_index(transition.to.as_str()),
            ) else {
                continue;
            };
            let cut = track.clips[from].end();
            let (before, after) = transition.split_at_cut(rate);
            let (start, end) = (cut - before, cut + after);
            let fx = transition.fx.as_str();
            if fx != kernel::KERNEL_TRANSITION {
                return Err(unsupported(&transition.id, format!("transition `{fx}`")));
            }
            let def = self
                .catalog
                .fx(fx)
                .ok_or_else(|| ComposeError::Invalid(format!("unknown transition `{fx}`")))?;
            kernel::transition_program(&transition.params).map_err(|err| {
                ComposeError::Invalid(format!("transition `{}`: {err}", transition.id))
            })?;
            // Both clips show through the transition, which mixes them.
            spans[from].1 = end;
            spans[to].0 = start;
            mixes.push((from, to, def.clone(), transition.params.clone(), start, end));
        }
        let (shown, places) = self.shown(sequence, track, spans, &mixes)?;
        let pairs = pairs(mixes, &places);
        Ok(TrackPlan {
            id: track.id.clone(),
            shows: track.enabled,
            shown,
            pairs,
        })
    }

    /// The clips of `track` it shows, each over its span of `spans` as the graph clamps it, and
    /// each one's place among them, by its place on the track. `mixes` are the track's video
    /// transitions.
    fn shown(
        &mut self,
        sequence: &'a Sequence,
        track: &'a Track,
        spans: Vec<Span>,
        mixes: &[Mix],
    ) -> Result<(Vec<Shown>, HashMap<usize, usize>)> {
        let mut shown = Vec::new();
        // Each clip's place in `shown`, by its place on the track.
        let mut places = HashMap::new();
        for (index, (clip, (from, to))) in track.clips.iter().zip(spans).enumerate() {
            if !clip.enabled || matches!(clip.content, Content::Caption { .. }) {
                continue;
            }
            let adjustment =
                matches!(&clip.content, Content::Generator { fx, .. } if fx == "adjustment");
            let mixed = mixes.iter().any(|mix| mix.0 == index || mix.1 == index);
            if adjustment && mixed {
                return Err(unsupported(&clip.id, "a transition on an adjustment layer"));
            }
            let (from, to) = if adjustment {
                (clip.start, clip.end())
            } else {
                match self.span(clip, from, to) {
                    Some(span) => span,
                    None => continue,
                }
            };
            let Some(plan) = self.clip(sequence, clip, from, to, !mixed)? else {
                continue;
            };
            places.insert(index, shown.len());
            shown.push(Shown { plan, from, to });
        }
        Ok((shown, places))
    }

    /// The part of a shown clip its source covers, as the graph clamps it.
    fn span(&self, clip: &Clip, mut lo: Time, mut hi: Time) -> Option<(Time, Time)> {
        let length = match &clip.content {
            Content::Media { media, .. } => self.project.media(media.as_str()).map(|m| m.duration),
            Content::Sequence { sequence, .. } => self
                .project
                .sequence(sequence.as_str())
                .filter(|seq| !seq.is_procedural(self.project))
                .map(Sequence::duration),
            Content::Generator { .. } | Content::Caption { .. } => None,
        };
        if let Some(length) = length {
            let ends = (clip.played_at(Time::ZERO)?, clip.played_at(length)?);
            let (earliest, latest) = if clip.speed().is_reverse() {
                (ends.1, ends.0)
            } else {
                ends
            };
            lo = lo.max(earliest);
            hi = hi.min(latest);
        }
        (lo < hi).then_some((lo, hi))
    }

    /// A clip's plan, or nothing for a clip without a picture. `entering`
    /// is false for a clip a transition reveals.
    fn clip(
        &mut self,
        sequence: &'a Sequence,
        clip: &'a Clip,
        lo: Time,
        hi: Time,
        entering: bool,
    ) -> Result<Option<ClipPlan>> {
        let canvas = canvas(sequence);
        let (source, size, fit, alpha) = match &clip.content {
            Content::Media { media, .. } => {
                let Some(sourced) = self.media_source(clip, media)? else {
                    return Ok(None);
                };
                sourced
            }
            Content::Sequence {
                sequence: nested, ..
            } => self.nested_source(clip, nested)?,
            Content::Generator { fx, params, .. } => {
                self.generator_source(clip, fx.as_str(), params, canvas)?
            }
            Content::Caption { .. } => return Ok(None),
        };
        let animated = clip.parent.is_some()
            || clip.physics().carries_state()
            || !matches!(param(clip, "path"), Param::Static(Value::Text(text)) if text.is_empty())
            || Geometry::NAMES
                .iter()
                .any(|name| param(clip, name).varies());
        // A mesh is in depth whether it says so or not.
        let three_d = matches!(param(clip, "three_d"), Param::Static(Value::Bool(true)))
            || matches!(source, Source::Mesh);
        if matches!(source, Source::Mesh) {
            three_d::mesh::check(clip).map_err(|why| {
                ComposeError::Invalid(format!("clip `{}`: its mesh's file {why}", clip.id))
            })?;
        }
        let effects = self.picture_effects(clip)?;
        let blend = blend_of(clip)?;
        self.effects.extend(effects.iter().cloned());
        let media = match &clip.content {
            Content::Media { media, .. } => self.project.media(media.as_str()),
            _ => None,
        };
        let digest = clip_digest(clip, self.catalog, media);
        let path = motion_path(clip, canvas);
        let mut plan = ClipPlan {
            clip: clip.clone(),
            source,
            size,
            fit,
            letterboxed: false,
            alpha,
            plain: false,
            animated,
            three_d,
            filmed: clip.filmed(),
            shown: 1.0,
            blend,
            effects,
            path,
            digest,
            reads_sequence_time: false,
        };
        let largest = largest_shown(clip, &plan, sequence.rate, (lo, hi), canvas, animated)?;
        if matches!(plan.source, Source::Media { .. }) {
            // A parent can scale it past anything its own properties say.
            let moved = clip.parent.is_some() || plan.path.is_some() || three_d;
            plan.shown = if moved { 1.0 } else { largest.clamp(1e-6, 1.0) };
            plan.letterboxed = !alpha && !moved && letterboxed(&plan, canvas);
            // What a render model made is floats, with no frame as it decoded to hand on.
            let deep = media.is_some_and(|media| {
                crate::packets::names_packets(&media.path)
                    || media.video.is_some_and(|video| video.is_deep())
            });
            plan.plain = !alpha
                && !deep
                && clip.retime == gauge_model::Retime::Frames
                && !moved
                && self.nesting.len() == 1
                && entering
                && size == canvas
                && untouched(&plan);
        }
        Ok(Some(plan))
    }

    /// What a media clip draws from: its media's picture, decoded as the clip plays it. Nothing
    /// for media without one.
    fn media_source(&mut self, clip: &Clip, media: &Id) -> Result<Option<Sourced>> {
        let media = self.project.media(media.as_str()).ok_or_else(|| {
            ComposeError::Invalid(format!("clip `{}` uses missing media", clip.id))
        })?;
        let Some(video) = media.video else {
            return Ok(None);
        };
        // Frames a render model made (a `.gpb2` answer) are what the file's format says they
        // are, whatever the media's line says of colour: linear Rec.709 light, and opaque.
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
        self.clips.push(ClipSource {
            path: media.path.clone(),
            rate: media.rate,
            frames: frame_count(media.rate, media.duration),
            width: video.width,
            height: video.height,
            alpha,
            deep,
            retime: clip.retime,
            map: own_time_map(clip),
        });
        Ok(Some((
            Source::Media {
                picture: self.clips.len() - 1,
            },
            (video.width, video.height),
            true,
            alpha,
        )))
    }

    /// What a clip holding sequence `nested` draws from: that sequence, planned once however many
    /// clips hold it, and refused nested too deep or in itself.
    fn nested_source(&mut self, clip: &Clip, nested: &Id) -> Result<Sourced> {
        if self.nesting.len() >= MAX_NESTING || self.nesting.contains(nested) {
            return Err(unsupported(&clip.id, "sequences nested this deep"));
        }
        let inner = self.project.sequence(nested.as_str()).ok_or_else(|| {
            ComposeError::Invalid(format!(
                "clip `{}` uses missing sequence `{nested}`",
                clip.id
            ))
        })?;
        let index = match self.built.get(nested) {
            Some(index) => *index,
            None => {
                self.nesting.push(nested.clone());
                let index = self.sequences.len();
                self.sequences.push(None);
                let plan = self.sequence(inner);
                self.nesting.pop();
                self.sequences[index] = Some(plan?);
                self.built.insert(nested.clone(), index);
                index
            }
        };
        Ok((
            Source::Nested {
                sequence: index,
                map: own_time_map(clip),
                angle: clip.angle.clone(),
            },
            gauge_model::program::canvas(inner),
            true,
            true,
        ))
    }

    /// What generator `fx` draws from, the size of the canvas: a solid, a title, an adjustment
    /// layer, a mesh, nothing for a null, a camera, a light, or a signal, and else what a crate
    /// draws (`crate::domains`).
    fn generator_source(
        &self,
        clip: &Clip,
        fx: &str,
        params: &gauge_model::Params,
        canvas: (u32, u32),
    ) -> Result<Sourced> {
        Ok(match fx {
            "solid" => (
                Source::Solid(color(self.catalog, &clip.id, params, "solid", "color")?),
                canvas,
                false,
                true,
            ),
            "title" => (
                Source::Title(self.title(clip, params)?),
                canvas,
                false,
                true,
            ),
            "sound" => (
                Source::Sound(self.sound_show(clip, params)?),
                canvas,
                false,
                true,
            ),
            "adjustment" => (Source::Adjustment, canvas, false, true),
            "mesh" => (Source::Mesh, canvas, false, true),
            "null" | "camera" | "light" | gauge_model::SIGNAL => {
                (Source::Nothing, canvas, false, true)
            }
            other => match domains::source(other) {
                Some(source) => (Source::Drawn(source), canvas, false, true),
                None => return Err(unsupported(&clip.id, format!("generator `{other}`"))),
            },
        })
    }

    /// A clip's enabled effects on its picture: each one a crate runs (`crate::domains`), but a
    /// shape's outline, which is part of the shape, and none on its sound.
    fn picture_effects(&self, clip: &Clip) -> Result<Vec<Effect>> {
        let mut effects = Vec::new();
        for effect in clip.effects.iter().filter(|effect| effect.enabled) {
            let def = self.catalog.fx(effect.fx.as_str()).ok_or_else(|| {
                ComposeError::Invalid(format!("clip `{}` uses unknown effect", clip.id))
            })?;
            if def.domain != Domain::Video {
                continue;
            }
            match effect.fx.as_str() {
                // Part of the shape, which reads it where it draws.
                gauge_model::SHAPE_OUTLINE => {}
                id if domains::effect(id).is_some() => effects.push(effect.clone()),
                other => {
                    return Err(unsupported(
                        &clip.id,
                        format!("effect `{other}` on a picture"),
                    ))
                }
            }
        }
        Ok(effects)
    }

    /// A sound track drawn, as its parameters say, which do not animate.
    fn sound_show(&self, clip: &Clip, params: &gauge_model::Params) -> Result<SoundShow> {
        let def = self.catalog.fx("sound").expect(
            "Gauge draws with the bundled catalog, looks perhaps added, which defines `sound`",
        );
        let get = |name: &str| -> Result<Value> {
            match params.get(name) {
                None => Ok(def
                    .find(name)
                    .expect("the bundled `sound` defines every parameter read here")
                    .default
                    .clone()),
                Some(Param::Static(value)) => Ok(value.clone()),
                Some(Param::Animated(_) | Param::Expr(_)) => {
                    Err(unsupported(&clip.id, format!("animated sound `{name}`")))
                }
            }
        };
        let number = |name: &str| -> Result<f64> { Ok(get(name)?.as_number().unwrap_or(0.0)) };
        Ok(SoundShow {
            track: match get("track")? {
                Value::Text(track) => track,
                _ => String::new(),
            },
            heard: match get("kind")? {
                Value::Enum(kind) if kind == "waveform" => Heard::Waveform,
                _ => Heard::Spectrum,
            },
            width: number("width")?,
            height: number("height")?,
            bars: number("bars")?.round().max(2.0) as usize,
            color: match get("color")? {
                Value::Color(color) => color,
                _ => Rgba::WHITE,
            },
            line: number("line")?,
            window: number("window")?,
        })
    }

    /// A title's text and look, which do not animate.
    fn title(&self, clip: &Clip, params: &gauge_model::Params) -> Result<TitlePlan> {
        let def = self.catalog.fx("title").expect(
            "Gauge draws with the bundled catalog, looks perhaps added, which defines `title`",
        );
        let get = |name: &str| -> Result<Value> {
            match params.get(name) {
                None => Ok(def
                    .find(name)
                    .expect("the bundled `title` defines every parameter read here")
                    .default
                    .clone()),
                Some(Param::Static(value)) => Ok(value.clone()),
                Some(Param::Animated(_) | Param::Expr(_)) => {
                    Err(unsupported(&clip.id, format!("animated title `{name}`")))
                }
            }
        };
        let text = match get("text")? {
            Value::Text(text) => text,
            _ => String::new(),
        };
        let spans_raw = match get("spans")? {
            Value::Text(raw) => raw,
            _ => String::new(),
        };
        let spans = parse_title_spans(&text, &spans_raw)
            .map_err(|msg| unsupported(&clip.id, format!("invalid title `spans`: {msg}")))?;
        Ok(TitlePlan {
            text,
            font: match get("font")? {
                Value::Text(font) if !font.trim().is_empty() => font,
                _ => "sans-serif".to_owned(),
            },
            style: gauge_model::title_face(
                match &get("style")? {
                    Value::Text(style) => style,
                    _ => "",
                },
                get("weight")?.as_number().unwrap_or(0.0),
            ),
            size: get("size")?.as_number().unwrap_or(0.08),
            color: match get("color")? {
                Value::Color(color) => color,
                _ => Rgba::WHITE,
            },
            outline: match (get("outline")?, get("outline_width")?.as_number()) {
                (Value::Color(edge), Some(width)) if edge.a > 0 && width > 0.0 => {
                    Some((edge, width))
                }
                _ => None,
            },
            justify: match get("align")? {
                Value::Enum(align) if align == "left" => Justify::Left,
                Value::Enum(align) if align == "right" => Justify::Right,
                _ => Justify::Center,
            },
            axes: gauge_model::TITLE_AXES
                .iter()
                .filter_map(|tag| Some((*tag, params.get(std::str::from_utf8(tag).ok()?)?.clone())))
                .collect(),
            // The document is refused where they do not read; a title built past it draws without.
            features: match get("features")? {
                Value::Text(features) => gauge_model::parse_features(&features).unwrap_or_default(),
                _ => Vec::new(),
            },
            spans,
            reveal: title_reveal(def, params),
        })
    }
}

/// The captions of subtitle track `track` that say something, onto `captions`.
/// How the own time of `clip`, one of media or of a nested sequence, maps onto its source: its
/// time map as of a clip starting at zero.
fn own_time_map(clip: &Clip) -> TimeMap<'static> {
    clip.time_map()
        .expect("a clip of media or of a nested sequence plays a source")
        .starting(Time::ZERO)
        .into_owned()
}

fn push_captions(track: &Track, captions: &mut Vec<CaptionPlan>) {
    for clip in track.clips.iter().filter(|clip| clip.enabled) {
        if let Content::Caption { text } = &clip.content
            && !text.trim().is_empty()
        {
            captions.push(CaptionPlan {
                text: text.clone(),
                from: clip.start,
                to: clip.end(),
            });
        }
    }
}

/// The clips of `tracks` that other clips of `sequence` move with, by their ids.
fn rigs(sequence: &Sequence, tracks: &[TrackPlan]) -> HashMap<Id, Rig> {
    let parents: std::collections::HashSet<&Id> = sequence
        .tracks
        .iter()
        .flat_map(|track| &track.clips)
        .filter_map(|clip| clip.parent.as_ref())
        .collect();
    tracks
        .iter()
        .flat_map(|track: &TrackPlan| &track.shown)
        .map(|shown| &shown.plan)
        .filter(|plan| parents.contains(&plan.clip.id))
        .map(|plan| {
            (
                plan.clip.id.clone(),
                Rig {
                    clip: plan.clip.clone(),
                    size: plan.size,
                    fit: plan.fit,
                    path: plan.path.clone(),
                    in_depth: plan.three_d || is_null(&plan.clip),
                    digest: plan.digest,
                },
            )
        })
        .collect()
}

/// A track's transitions `mixes`, by the places in what it shows of the clips they mix,
/// as `places` has them: one whose clips do not show mixes nothing, and one with one of them alone
/// mixes it with nothing.
fn pairs(mixes: Vec<Mix>, places: &HashMap<usize, usize>) -> Vec<Pair> {
    mixes
        .into_iter()
        .filter_map(|(from, to, def, params, start, end)| {
            let (from, to, from_nothing) = match (places.get(&from), places.get(&to)) {
                (Some(from), Some(to)) => (*from, *to, false),
                // One side alone mixes with nothing.
                (Some(only), None) => (*only, *only, false),
                (None, Some(only)) => (*only, *only, true),
                // Neither shows: nothing to draw.
                (None, None) => return None,
            };
            Some(Pair {
                from,
                to,
                from_nothing,
                def,
                params,
                start,
                end,
            })
        })
        .collect()
}

/// A clip's blend mode, which does not animate.
fn blend_of(clip: &Clip) -> Result<Blend> {
    let blend = match param(clip, "blend") {
        Param::Static(Value::Enum(blend) | Value::Text(blend)) => blend
            .parse::<Blend>()
            .map_err(|_| unsupported(&clip.id, format!("blend `{blend}`")))?,
        Param::Static(_) => Blend::Normal,
        Param::Animated(_) | Param::Expr(_) => {
            return Err(unsupported(&clip.id, "animated `blend`"))
        }
    };
    Ok(blend)
}

/// The most of its size clip `clip`, planned as `plan`, is shown at on a canvas of `canvas` across
/// the frames at `rate` between `lo` and `hi`: at each when it animates, and at the first when it
/// does not. Refused where its crop leaves nothing of it.
fn largest_shown(
    clip: &Clip,
    plan: &ClipPlan,
    rate: Rate,
    (lo, hi): (Time, Time),
    canvas: (u32, u32),
    animated: bool,
) -> Result<f64> {
    let frames = Frames::new(rate, clip, lo, hi);
    let cw = f64::from(canvas.0);
    let ch = f64::from(canvas.1);
    let mut largest: f64 = 0.0;
    for time in frames.times() {
        let [l, r, t, b] = ["crop_l", "crop_r", "crop_t", "crop_b"]
            .map(|name| number(&param(clip, name).value_at(time)));
        if l + r >= 1.0 || t + b >= 1.0 {
            return Err(ComposeError::Invalid(format!(
                "clip `{}` is cropped away entirely",
                clip.id
            )));
        }
        let (_, scale) = place(plan, (cw, ch), time);
        largest = largest.max(scale.x.abs()).max(scale.y.abs());
        if !animated {
            break;
        }
    }
    Ok(largest)
}

/// A title's reveal, as `params` set it over the defaults of `def`, the title's: none where they
/// do not set one.
fn title_reveal(def: &FxDef, params: &gauge_model::Params) -> Option<Box<Reveals>> {
    let raw = |name: &str| {
        params.get(name).cloned().unwrap_or_else(|| {
            Param::Static(
                def.find(name)
                    .expect("the bundled `title` defines every parameter read here")
                    .default
                    .clone(),
            )
        })
    };
    // Left at rest, it draws as plain text does.
    params.contains_key("reveal").then(|| Box::new(Reveals {
        reveal: raw("reveal"),
        by_word: matches!(params.get("reveal_by"), Some(Param::Static(Value::Enum(by))) if by == "word"),
        soft: raw("reveal_soft"),
        from: [raw("from_x"), raw("from_y")],
        scale: raw("from_scale"),
        rotation: raw("from_rotation"),
        opacity: raw("from_opacity"),
    }))
}

/// A number for everything about `clip` that does not change over time, wherever it starts, and
/// the file it shows. `None` when it draws on something the document does not hold.
pub(super) fn clip_digest(clip: &Clip, catalog: &Catalog, media: Option<&Media>) -> Option<u64> {
    // A light wrapped from another track depends on what that track draws, hidden or not.
    if let Content::Generator { fx, params, .. } = &clip.content {
        let wraps =
            |param: &Param| !matches!(param, Param::Static(Value::Text(track)) if track.is_empty());
        if fx.as_str() == "light" && params.get("image").is_some_and(wraps) {
            return None;
        }
    }
    for effect in &clip.effects {
        let def = catalog.fx(effect.fx.as_str())?;
        let outside = def.params.iter().any(|param| {
            matches!(
                param.ty,
                ParamType::Track | ParamType::Sound | ParamType::File(_)
            ) && !effect_text_is_empty(effect, &param.name)
        });
        if outside {
            return None;
        }
    }
    let mut hash = DefaultHasher::new();
    let mut unplaced = clip.clone();
    unplaced.start = Time::ZERO;
    format!("{unplaced:?}").hash(&mut hash);
    // A file a generator reads, a mesh's, replaced under the same name is another picture.
    if let Content::Generator { fx, params, .. } = &clip.content {
        let def = catalog.fx(fx.as_str())?;
        for param in &def.params {
            if !matches!(param.ty, ParamType::File(_)) {
                continue;
            }
            if let Some(Param::Static(Value::Text(path))) = params.get(&param.name)
                && !path.is_empty()
            {
                let file = std::fs::metadata(path).ok()?;
                file.len().hash(&mut hash);
                file.modified().ok()?.hash(&mut hash);
            }
        }
    }
    if let Some(media) = media {
        format!("{media:?}").hash(&mut hash);
        // A file replaced under the same name is another picture.
        let file = std::fs::metadata(&media.path).ok()?;
        file.len().hash(&mut hash);
        file.modified().ok()?.hash(&mut hash);
    }
    Some(hash.finish())
}

/// Whether effect parameter `name` holds no text, as a track or file not chosen does.
pub(super) fn effect_text_is_empty(effect: &Effect, name: &str) -> bool {
    match effect.params.get(name) {
        Some(Param::Static(Value::Text(text))) => text.is_empty(),
        Some(_) => false,
        None => true,
    }
}

/// Whether a clip is a null: it draws nothing, and is there for other clips to move with.
pub(super) fn is_null(clip: &Clip) -> bool {
    matches!(&clip.content, Content::Generator { fx, .. } if fx.as_str() == "null")
}

/// Whether the graph pads a clip's picture to the canvas with black:
/// media left where fitting puts it (flipped and cropped included), without
/// masks, that does not fill the canvas.
pub(super) fn letterboxed(plan: &ClipPlan, canvas: (u32, u32)) -> bool {
    let clip = &plan.clip;
    let static_number = |name: &str| match param(clip, name) {
        Param::Static(Value::Number(n)) => Some(n),
        _ => None,
    };
    if let [Some(l), Some(r), Some(t), Some(b)] =
        ["crop_l", "crop_r", "crop_t", "crop_b"].map(static_number)
    {
        let (sw, sh) = (f64::from(plan.size.0), f64::from(plan.size.1));
        let (fw, fh) = fitted(
            sw * (1.0 - l - r),
            sh * (1.0 - t - b),
            f64::from(canvas.0),
            f64::from(canvas.1),
        );
        if fw >= f64::from(canvas.0) && fh >= f64::from(canvas.1) {
            return false;
        }
    }
    let unit = |axis: &str| match (static_number("scale"), static_number(axis)) {
        (Some(scale), Some(factor)) => ((scale * factor).abs() - 1.0).abs() < 5e-7,
        _ => false,
    };
    clip.masks.is_empty()
        && [
            "x", "y", "rotation", "skew", "anchor_x", "anchor_y", "border",
        ]
        .iter()
        .all(|name| static_number(name) == Some(0.0))
        && unit("scale_x")
        && unit("scale_y")
}

/// Whether a clip is its picture unmoved and untouched.
pub(super) fn untouched(plan: &ClipPlan) -> bool {
    let clip = &plan.clip;
    let is = |name: &str, value: f64| matches!(param(clip, name), Param::Static(Value::Number(n)) if n == value);
    plan.blend == Blend::Normal
        && plan.effects.is_empty()
        && clip.masks.is_empty()
        && [
            "x", "y", "rotation", "skew", "anchor_x", "anchor_y", "crop_l", "crop_r", "crop_t",
            "crop_b", "border",
        ]
        .iter()
        .all(|name| is(name, 0.0))
        && ["scale", "scale_x", "scale_y", "opacity"]
            .iter()
            .all(|name| is(name, 1.0))
}

pub(super) fn color(
    catalog: &Catalog,
    entity: &Id,
    params: &gauge_model::Params,
    fx: &str,
    name: &str,
) -> Result<Rgba> {
    match params.get(name) {
        None => Ok(
            match catalog
                .fx(fx)
                .and_then(|def| def.find(name))
                .map(|def| &def.default)
            {
                Some(Value::Color(color)) => *color,
                _ => Rgba::BLACK,
            },
        ),
        Some(Param::Static(Value::Color(color))) => Ok(*color),
        Some(_) => Err(unsupported(entity, format!("animated `{name}`"))),
    }
}

pub(super) fn unsupported(entity: &Id, what: impl Into<String>) -> ComposeError {
    ComposeError::Unsupported {
        entity: entity.to_string(),
        what: what.into(),
    }
}

/// The frames a clip shows between `lo` and `hi`, as clip times.
pub(super) struct Frames {
    pub(super) start: Time,
    pub(super) rate: Rate,
    pub(super) first: i64,
    pub(super) last: i64,
}

impl Frames {
    pub(super) fn new(rate: Rate, clip: &Clip, lo: Time, hi: Time) -> Self {
        let frame = rate.frame_duration().flicks();
        let ceil = |time: Time| -(-time.flicks()).div_euclid(frame);
        Self {
            start: clip.start,
            rate,
            first: ceil(lo),
            last: (ceil(hi) - 1).max(ceil(lo)),
        }
    }

    pub(super) fn times(&self) -> impl Iterator<Item = Time> + '_ {
        (self.first..=self.last).map(|frame| self.rate.time_of(frame) - self.start)
    }
}
