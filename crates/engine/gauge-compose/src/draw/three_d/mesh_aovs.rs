//! The lossless AOVs of a sequence's meshes, read from one visibility buffer of their triangles.

use super::*;
use gauge_raster::zbuf::{self, NextCamera, RasterTris, SurfaceAovs, SurfaceCamera};

impl Drawing {
    /// See [`Compositor::mesh_aovs`](crate::Compositor::mesh_aovs).
    pub fn mesh_aovs(&self, at: Time, scale: f64) -> crate::MeshAovs {
        let Some(sequence) = self.sequences.first() else {
            return crate::MeshAovs {
                pixels: SurfaceAovs {
                    w: 0,
                    h: 0,
                    words: Vec::new(),
                },
                clips: Vec::new(),
            };
        };
        let size = output_size(sequence.width, sequence.height, scale);
        let mpfh = if sequence.metres_per_frame_height.is_finite()
            && sequence.metres_per_frame_height > 0.0
        {
            sequence.metres_per_frame_height
        } else {
            1.0
        };
        let before = at - self.step;
        let mut specs: Vec<(&ClipPlan, Placement, u32)> = Vec::new();
        let mut clips = Vec::new();
        for track in sequence.tracks.iter().filter(|track| track.shows) {
            for shown in track.shown.iter().filter(|shown| shown.shows(at)) {
                let plan = &shown.plan;
                if !plan.three_d || !matches!(plan.source, Source::Mesh) {
                    continue;
                }
                let time = plan.clip.time_at(at);
                if number(&param(&plan.clip, "opacity").value_at(time)) <= 0.0 {
                    continue;
                }
                let placement = sequence.placement(plan, at).scaled(scale);
                specs.push((plan, placement, clips.len() as u32));
                clips.push(plan.clip.id.to_string());
            }
        }

        // Resolve Layer-P world time and observer camera (honoring active OutputGraph cut on
        // trackless worlds) once so both VisualMesh and SimEnv share one exact metric frustum.
        let active_cut = sequence
            .tracks
            .is_empty()
            .then(|| {
                sequence.output.as_ref().and_then(|g| {
                    let out_flicks = at.flicks();
                    g.cuts
                        .iter()
                        .filter(|c| c.contains_out_flicks(out_flicks))
                        .max_by_key(|c| c.layer)
                })
            })
            .flatten();
        let world_at = active_cut.map_or_else(
            || {
                sequence
                    .warp
                    .as_ref()
                    .map_or(at, |w| w.eval(at).max(Time::ZERO))
            },
            |c| Time::from_flicks(c.out_to_world_flicks(at.flicks())),
        );
        let before_world_at = (before >= Time::ZERO).then(|| {
            active_cut.map_or_else(
                || {
                    sequence
                        .warp
                        .as_ref()
                        .map_or(before, |w| w.eval(before).max(Time::ZERO))
                },
                |c| Time::from_flicks(c.out_to_world_flicks(before.flicks())),
            )
        });
        let pure_layer_p = specs.is_empty()
            && sequence.active_camera(at).is_none()
            && sequence.env_cache.is_some();

        let mut env_hidden: std::collections::HashSet<&str> =
            clips.iter().map(String::as_str).collect();
        for vm in &sequence.visual_meshes {
            env_hidden.insert(vm.raw_id.as_str());
        }
        let sampled_env = sequence.env_cache.as_ref().and_then(|env_arc| {
            if pure_layer_p {
                let mut cache = env_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let obs_id = active_cut.map_or("", |c| c.observer_id.as_str());
                cache.sample_frame_for_observer_excluding(world_at, obs_id, &env_hidden)
            } else {
                let sample = {
                    let mut cache = env_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    cache.sample_frame_excluding(world_at, &env_hidden)?
                };
                let cam = physics::env_cache::resolve_env_camera(
                    sequence,
                    &sample,
                    at,
                    self.step,
                    size,
                    !specs.is_empty(),
                );
                Some((sample, cam))
            }
        });

        let (scene, last) = if pure_layer_p && let Some((sample, cam)) = sampled_env.as_ref() {
            let span_flicks = self.step.flicks().max(1);
            let states = super::world::resolve_domain_states(
                sequence,
                Some(&sample.prop_poses),
                world_at,
                span_flicks,
                false,
            );
            let cam = super::world::apply_toric_camera(
                sequence,
                *cam,
                (world_at, span_flicks),
                size,
                &states,
                Some(&sample.prop_poses),
                &[],
            );
            let cur_cam = world_scene::metric_camera_to_scene(cam, mpfh, size);
            let cur_scene = Scene::from_world_parts(
                cur_cam,
                Vec::new(),
                mesh::InTheWay::default(),
                HashMap::new(),
                Indirect::default(),
            );
            let prev_scene = (before >= Time::ZERO).then(|| {
                let prev_cam =
                    world_scene::pose_to_scene_camera(cam.prev_pose, cam.fov_y_deg, mpfh, size);
                Scene::from_world_parts(
                    prev_cam,
                    Vec::new(),
                    mesh::InTheWay::default(),
                    HashMap::new(),
                    Indirect::default(),
                )
            });
            (cur_scene, prev_scene)
        } else {
            let scene = Scene::at(sequence, at, size);
            let last = (before >= Time::ZERO).then(|| {
                // `ahead` by a step back: the camera and the parents that show now, as they were.
                Scene::ahead(sequence, at, Time::ZERO - self.step, size)
            });
            (scene, last)
        };

        let packed = if !specs.is_empty() {
            // Where each was a frame back, as the motion pass has where it is a frame on.
            let earlier: Vec<Placement> = specs
                .iter()
                .map(
                    |(plan, placement, _)| match sequence.moving(plan, at, scale) {
                        Some(moving) => {
                            let (there, moved) = moving.to(before);
                            there.with(moved.then_apply(&placement.to_output))
                        }
                        None => *placement,
                    },
                )
                .collect();
            let moved = last.as_ref().map(|last| (last, earlier.as_slice()));
            mesh::pack_gpu_tris(&scene, &specs, size, moved, false, true)
        } else if !sequence.visual_meshes.is_empty() {
            world_scene::pack_visual_meshes_for_aovs(
                &scene,
                last.as_ref(),
                sequence,
                sampled_env.as_ref().map(|(s, _)| s),
                (world_at, before_world_at, self.step.flicks().max(1)),
                size,
                &mut clips,
            )
        } else {
            mesh::pack_gpu_tris(&scene, &[], size, None, false, true)
        };
        let f = |v: Vector| v.map(|value| value as f32);
        let height = scene.camera.height.max(1.0);
        let camera = SurfaceCamera {
            right: f(scene.camera.right),
            down: f(scene.camera.down),
            forward: f(scene.camera.forward),
            focal: scene.camera.focal as f32,
            center: [scene.camera.center.0 as f32, scene.camera.center.1 as f32],
            eye: f(scene.camera.eye.map(|value| value / height)),
            height: height as f32,
            next: last.as_ref().map(|last| {
                let (focal, center) = last.camera_projection();
                NextCamera {
                    focal,
                    center,
                    near: last.camera_near(),
                }
            }),
        };
        let gpu_size = (size.0 as u32, size.1 as u32);
        let on_gpu = || {
            let gpu = self.gpu()?;
            let mut frame = gpu.frame();
            let binned = frame.bin_meshes(
                &packed.tris,
                packed.stride,
                gpu_size,
                (packed.tile_shift, packed.max_nodes),
                packed.textures.as_ref().map(|t| (t.words(), t.cache_key())),
                &packed.part_materials,
            )?;
            let aovs = frame.vis_emit_aovs(&binned, Some(&packed.canonical), &camera)?;
            frame.read_surface_aovs(&aovs)
        };
        let mut pixels = (!packed.tris.is_empty())
            .then(on_gpu)
            .flatten()
            .unwrap_or_else(|| {
                let materials: Vec<f32> = packed.part_materials.iter().flatten().copied().collect();
                let tris = RasterTris {
                    tris: &packed.tris,
                    stride: packed.stride as usize,
                    materials: &materials,
                    textures: packed.textures.as_ref().map_or(&[], |t| t.words()),
                };
                let vis = zbuf::visibility(&tris, size);
                zbuf::surface_aovs(&tris, Some(&packed.canonical), &vis, size, &camera)
            });
        let metric_out = sequence.frame == gauge_model::world::SpatialFrame::MetricYUp;
        if metric_out && !packed.tris.is_empty() {
            convert_surface_aovs_legacy_to_metric(&mut pixels, mpfh);
        }
        if let Some((sample, cam)) = sampled_env {
            let mut env_aovs =
                physics::env_cache::render_sim_env_surface_aovs(&sample, cam, size, self.gpu());
            if !metric_out {
                convert_surface_aovs_metric_to_legacy(&mut env_aovs, mpfh);
            }
            // Remap SimEnv entity IDs into `clips` using canonical Layer-P domain names so word 12
            // indexes `clips` cleanly and aligns with `Compositor::ids()` and `gpb2::Packets::entities`.
            let env_entity_names: std::collections::HashMap<u32, String> = sequence
                .env_cache
                .as_ref()
                .map(|env_arc| {
                    let cache = env_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let mut map = std::collections::HashMap::new();
                    if let Some(name) = cache.entity_name_for_id(1) {
                        map.insert(1, name.to_owned());
                    }
                    for &eid in &sample.soup.tri_entity_ids {
                        if eid != 0
                            && !map.contains_key(&eid)
                            && let Some(name) = cache.entity_name_for_id(eid)
                        {
                            map.insert(eid, name.to_owned());
                        }
                    }
                    map
                })
                .unwrap_or_default();
            let mut env_entity_to_clip: std::collections::HashMap<u32, u32> =
                std::collections::HashMap::new();
            let mut map_env_entity = |eid: u32, clips: &mut Vec<String>| -> u32 {
                *env_entity_to_clip.entry(eid).or_insert_with(|| {
                    let name = env_entity_names
                        .get(&eid)
                        .cloned()
                        .unwrap_or_else(|| format!("sim_env:entity:{eid}"));
                    if let Some(existing) = clips.iter().position(|c| c == &name) {
                        existing as u32
                    } else {
                        let idx = clips.len() as u32;
                        clips.push(name);
                        idx
                    }
                })
            };
            if packed.tris.is_empty() {
                let stride = zbuf::SURFACE_AOV_WORDS;
                for px in env_aovs.words.chunks_exact_mut(stride) {
                    if px[12] != zbuf::VIS_EMPTY {
                        px[12] = map_env_entity(px[12], &mut clips);
                    }
                }
                pixels = env_aovs;
            } else {
                let stride = zbuf::SURFACE_AOV_WORDS;
                let n = size.0 * size.1;
                for i in 0..n {
                    let base = i * stride;
                    let cur_tri = pixels.words[base + 12];
                    let env_tri = env_aovs.words[base + 12];
                    if env_tri == zbuf::VIS_EMPTY {
                        continue;
                    }
                    let cur_d = f32::from_bits(pixels.words[base]);
                    let env_d = f32::from_bits(env_aovs.words[base]);
                    if cur_tri == zbuf::VIS_EMPTY
                        || (env_d.is_finite() && (!cur_d.is_finite() || env_d < cur_d))
                    {
                        pixels.words[base..base + stride]
                            .copy_from_slice(&env_aovs.words[base..base + stride]);
                        pixels.words[base + 12] = map_env_entity(env_tri, &mut clips);
                    }
                }
            }
        }
        crate::MeshAovs { pixels, clips }
    }

    /// Extract per-pixel linear `albedo` (`[W*H*3]`) and `pbr` (`[W*H*4]`) for pure-`SimEnv`
    /// sequences without adding a `draw::output -> draw::three_d` module edge.
    pub(in crate::draw) fn sim_env_albedo_pbr(
        &self,
        at: Time,
        size: (usize, usize),
        gpu: Option<&gauge_gpu::Gpu>,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let seq = self.sequences.first()?;
        let env_arc = seq.env_cache.as_ref()?;
        let world_at = seq.warp.as_ref().map_or(at, |w| w.eval(at).max(Time::ZERO));
        let sample = {
            let mut cache = env_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.sample_frame(world_at)?
        };
        let cam = physics::env_cache::resolve_env_camera(seq, &sample, at, self.step, size, false);
        Some(physics::env_cache::render_sim_env_albedo_pbr(
            &sample, cam, size, gpu,
        ))
    }
}

/// Lift covered legacy Y-down frame-height [`SurfaceAovs`] pixels into canonical Metric Y-Up SI
/// meters (`depth` in meters, `world`/`canonical` lifted via [`gauge_geom::place::legacy_world_to_metric`];
/// camera-space `normal` and pixel-space `motion` are invariant under orthogonal `diag(1,-1,-1)`).
fn convert_surface_aovs_legacy_to_metric(aovs: &mut SurfaceAovs, mpfh: f64) {
    let stride = zbuf::SURFACE_AOV_WORDS;
    for px in aovs.words.chunks_exact_mut(stride) {
        if px[12] == zbuf::VIS_EMPTY {
            continue;
        }
        let d = f64::from(f32::from_bits(px[0])) * mpfh;
        px[0] = (d as f32).to_bits();
        let w = gauge_geom::place::legacy_world_to_metric(
            [
                f64::from(f32::from_bits(px[6])),
                f64::from(f32::from_bits(px[7])),
                f64::from(f32::from_bits(px[8])),
            ],
            mpfh,
        );
        px[6] = (w[0] as f32).to_bits();
        px[7] = (w[1] as f32).to_bits();
        px[8] = (w[2] as f32).to_bits();
        if px[14] & (1 << 9) != 0 {
            let c = gauge_geom::place::legacy_world_to_metric(
                [
                    f64::from(f32::from_bits(px[9])),
                    f64::from(f32::from_bits(px[10])),
                    f64::from(f32::from_bits(px[11])),
                ],
                mpfh,
            );
            px[9] = (c[0] as f32).to_bits();
            px[10] = (c[1] as f32).to_bits();
            px[11] = (c[2] as f32).to_bits();
        }
    }
}

/// Project covered Metric Y-Up SI meter [`SurfaceAovs`] pixels into legacy Y-down frame heights
/// (exact inverse of [`convert_surface_aovs_legacy_to_metric`]).
fn convert_surface_aovs_metric_to_legacy(aovs: &mut SurfaceAovs, mpfh: f64) {
    let inv = 1.0 / mpfh;
    let stride = zbuf::SURFACE_AOV_WORDS;
    for px in aovs.words.chunks_exact_mut(stride) {
        if px[12] == zbuf::VIS_EMPTY {
            continue;
        }
        let d = f64::from(f32::from_bits(px[0])) * inv;
        px[0] = (d as f32).to_bits();
        let wx = f64::from(f32::from_bits(px[6])) * inv;
        let wy = -f64::from(f32::from_bits(px[7])) * inv;
        let wz = -f64::from(f32::from_bits(px[8])) * inv;
        px[6] = (wx as f32).to_bits();
        px[7] = (wy as f32).to_bits();
        px[8] = (wz as f32).to_bits();
        if px[14] & (1 << 9) != 0 {
            let cx = f64::from(f32::from_bits(px[9])) * inv;
            let cy = -f64::from(f32::from_bits(px[10])) * inv;
            let cz = -f64::from(f32::from_bits(px[11])) * inv;
            px[9] = (cx as f32).to_bits();
            px[10] = (cy as f32).to_bits();
            px[11] = (cz as f32).to_bits();
        }
    }
}
