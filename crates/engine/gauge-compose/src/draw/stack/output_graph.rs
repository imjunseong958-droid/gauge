//! Native Layer-E [`OutputGraph`] video compositor under `draw::stack`.
//!
//! Executes pure-functional post-observer cuts (temporal pullback charts $\tau_i$ across named
//! Layer-P cameras), binary transitions (`kernel.transition` + all 11 stdlib transitions + custom
//! DSL), per-cut and master optical finishing ops (all 8 `kernel.fx` operators + 38 stdlib
//! filters/grades/optics + LUTs + custom DSL + 4-plane AOVs + regional masks/blends), and all 10
//! Layer-E [`OverlayKind`] screen-space overlays (`PreGrade`, `PostGrade`, `BurnIn`) with strictly
//! zero feedback into Layer-P physics state or cache keys.

use super::*;
use gauge_kernel::program::InputMask;
use gauge_model::world::{
    ObserverCut, OutputGraph, OutputKernelOp, OutputOverlay, OverlayKind, OverlayStage,
};
use std::collections::BTreeSet;

/// Bundled evaluation context for a single frame of a Layer-E [`OutputGraph`].
#[derive(Clone, Copy)]
struct OutputCtx<'a> {
    plan: &'a SequencePlan,
    graph: &'a OutputGraph,
    at: Time,
    scale: f64,
    size: (usize, usize),
}

fn parse_blend(name: Option<&str>) -> Blend {
    name.map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<Blend>().ok())
        .unwrap_or(Blend::Normal)
}

fn is_full_rect(rect: [f64; 4]) -> bool {
    rect[0].abs() <= 1e-6
        && rect[1].abs() <= 1e-6
        && (rect[2] - 1.0).abs() <= 1e-6
        && (rect[3] - 1.0).abs() <= 1e-6
}

fn composite_norm(dst: &mut Image, src: &Image, rect_norm: [f64; 4], opacity: f32, blend: Blend) {
    let opacity = opacity.clamp(0.0, 1.0);
    if opacity <= 0.0 || src.w == 0 || src.h == 0 || dst.w == 0 || dst.h == 0 {
        return;
    }
    if is_full_rect(rect_norm) && src.w == dst.w && src.h == dst.h {
        composite(dst, src, opacity, blend);
        return;
    }
    let rw = rect_norm[2].max(1e-6) * dst.w as f64;
    let rh = rect_norm[3].max(1e-6) * dst.h as f64;
    let sx = rw / src.w as f64;
    let sy = rh / src.h as f64;
    let tx = rect_norm[0] * dst.w as f64;
    let ty = rect_norm[1] * dst.h as f64;
    let m = Affine::translate(tx, ty).then_apply(&Affine::scale(sx, sy));
    let whole = Rect::new(0.0, 0.0, src.w as f64, src.h as f64);
    composite_placed(dst, src, &m, whole, opacity, blend);
}

fn apply_masks(image: &mut Image, masks: &[gauge_model::Mask], at: Time) {
    if masks.is_empty() {
        return;
    }
    let prepared = mask::prepare(masks, (image.w as f64, image.h as f64), 1.0, at);
    if let Some(covered) = mask::coverage(&prepared, image.w, image.h) {
        image.mul_coverage(&covered);
    }
}

fn linear_crossfade(a: &Image, b: &Image, u: f32) -> Image {
    let u = u.clamp(0.0, 1.0);
    let inv = 1.0 - u;
    let mut out = a.clone();
    let n = out.px.len().min(b.px.len());
    for i in 0..n {
        out.px[i] = out.px[i] * inv + b.px[i] * u;
    }
    out
}

fn style_color(ov: &OutputOverlay, key: &str, at: Time, fallback: Rgba) -> Rgba {
    if let Some(param) = ov.params.get(key)
        && let Value::Color(c) = param.value_at(at)
    {
        return c;
    }
    if let Some(raw) = ov.style.get(key)
        && let Some(c) = Rgba::parse(raw.trim())
    {
        return c;
    }
    fallback
}

fn style_number(ov: &OutputOverlay, key: &str, at: Time, fallback: f64) -> f64 {
    if let Some(param) = ov.params.get(key)
        && let Some(v) = param.value_at(at).as_number()
        && v.is_finite()
    {
        return v;
    }
    if let Some(raw) = ov.style.get(key)
        && let Ok(v) = raw.trim().parse::<f64>()
        && v.is_finite()
    {
        return v;
    }
    fallback
}

fn style_text<'a>(ov: &'a OutputOverlay, key: &str, fallback: &'a str) -> &'a str {
    if let Some(Param::Static(Value::Text(s) | Value::Enum(s))) = ov.params.get(key)
        && !s.trim().is_empty()
    {
        return s.as_str();
    }
    ov.style
        .get(key)
        .map(String::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(fallback)
}

fn caption_size(sequence: &SequencePlan, scale: f64) -> f64 {
    (f64::from(sequence.height) * 0.045).max(12.0) * scale
}

fn format_hud_timecode(at: Time, rate: Rate) -> String {
    let fps = rate.fps().round().max(1.0) as i64;
    let total_frames = ((at.seconds().max(0.0)) * fps as f64).floor() as i64;
    let frames = total_frames % fps;
    let total_secs = total_frames / fps;
    let secs = total_secs % 60;
    let mins = (total_secs / 60) % 60;
    let hours = total_secs / 3600;
    format!("{hours:02}:{mins:02}:{secs:02}:{frames:02}")
}

impl Drawing {
    /// Execute a trackless Layer-E [`OutputGraph`] for `plan` at output time `at` and `scale`.
    pub(in crate::draw) fn draw_output_graph(
        &self,
        plan: &SequencePlan,
        graph: &OutputGraph,
        at: Time,
        scale: f64,
        size: (usize, usize),
    ) -> Image {
        let pass = self.current_pass();
        let ctx = OutputCtx {
            plan,
            graph,
            at,
            scale,
            size,
        };
        let mut canvas = self.draw_output_graph_scene(ctx, pass);
        if pass == Pass::Picture {
            self.apply_output_graph_post(&mut canvas, plan, graph, at, scale);
        }
        canvas
    }

    /// Apply Layer-E master finishing (`PreGrade` overlays -> master `optical_ops` with lazy AOVs
    /// -> `PostGrade` overlays -> `BurnIn` subtitles) onto `canvas`.
    pub(in crate::draw) fn apply_output_graph_post(
        &self,
        canvas: &mut Image,
        plan: &SequencePlan,
        graph: &OutputGraph,
        at: Time,
        scale: f64,
    ) {
        let ctx = OutputCtx {
            plan,
            graph,
            at,
            scale,
            size: (canvas.w, canvas.h),
        };
        let out_flicks = at.flicks();
        self.draw_output_overlays(canvas, ctx, OverlayStage::PreGrade);

        let active_ops: Vec<&OutputKernelOp> = graph
            .optical_ops
            .iter()
            .filter(|op| op.is_active_at(out_flicks))
            .collect();
        if !active_ops.is_empty() {
            let lowered: Vec<Effect> = active_ops.iter().map(|op| op.to_optical_effect()).collect();
            let req = kernel::required_inputs(&lowered);
            let depth_aov = req
                .contains(InputMask::DEPTH)
                .then(|| self.draw_output_graph_scene(ctx, Pass::Depth));
            let normal_aov = req
                .contains(InputMask::NORMAL)
                .then(|| self.draw_output_graph_scene(ctx, Pass::Normals));
            let velocity_aov = req.contains(InputMask::VELOCITY).then(|| {
                let mut motion = self.draw_output_graph_scene(ctx, Pass::Motion);
                output::whole_or_nothing(&mut motion);
                motion
            });
            let ids_aov = req
                .contains(InputMask::IDS)
                .then(|| self.draw_output_graph_scene(ctx, Pass::Ids));
            self.apply_output_optical_ops(
                canvas,
                ctx,
                &active_ops,
                (
                    depth_aov.as_ref(),
                    normal_aov.as_ref(),
                    velocity_aov.as_ref(),
                    ids_aov.as_ref(),
                ),
            );
        }

        self.draw_output_overlays(canvas, ctx, OverlayStage::PostGrade);
        if self.captions {
            self.draw_output_overlays(canvas, ctx, OverlayStage::BurnIn);
        }
    }

    /// Render the cut layers of `ctx.graph` (with per-cut optical ops & transitions) for `pass`.
    fn draw_output_graph_scene(&self, ctx: OutputCtx<'_>, pass: Pass) -> Image {
        let (w, h) = ctx.size;
        if ctx.graph.cuts.is_empty() {
            return self
                .render_default_world_pass(ctx.plan, ctx.at, ctx.size, pass)
                .unwrap_or_else(|| spare::clear(w, h));
        }

        let out_flicks = ctx.at.flicks();
        let layers: BTreeSet<i32> = ctx.graph.cuts.iter().map(|c| c.layer).collect();
        let mut canvas = spare::clear(w, h);
        let audio = kernel::sequence_audio_at(ctx.plan, ctx.at);

        for layer in layers {
            let transition_cut = ctx
                .graph
                .cuts
                .iter()
                .filter(|c| c.layer == layer)
                .find_map(|c| c.transition_progress_at(out_flicks).map(|u| (c, u)));

            if let Some((incoming, u)) = transition_cut {
                let outgoing = ctx
                    .graph
                    .cuts
                    .iter()
                    .filter(|c| {
                        c.layer == layer
                            && c.id != incoming.id
                            && c.out_start_flicks < incoming.out_start_flicks
                    })
                    .max_by_key(|c| c.out_start_flicks);

                let img_a = outgoing
                    .map(|c| self.render_observer_cut(ctx, c, pass))
                    .unwrap_or_else(|| spare::clear(w, h));
                let img_b = self.render_observer_cut(ctx, incoming, pass);

                let blended = if pass == Pass::Picture {
                    let tr_params = incoming.to_transition_params();
                    let third = incoming
                        .transition_aux
                        .as_deref()
                        .and_then(|aux| self.resolve_output_aux(ctx, aux));
                    kernel::run_transition_cpu(
                        &tr_params,
                        (&img_a, &img_b, third.as_ref()),
                        u as f32,
                        ctx.at,
                        audio,
                    )
                    .unwrap_or_else(|| linear_crossfade(&img_a, &img_b, u as f32))
                } else if u < 0.5 {
                    img_a
                } else {
                    img_b
                };

                let mut layer_img = blended;
                apply_masks(&mut layer_img, &incoming.masks, ctx.at);
                composite_norm(
                    &mut canvas,
                    &layer_img,
                    incoming.rect_norm,
                    incoming.opacity as f32,
                    parse_blend(incoming.blend.as_deref()),
                );
                continue;
            }

            for cut in ctx
                .graph
                .cuts
                .iter()
                .filter(|c| c.layer == layer && c.contains_out_flicks(out_flicks))
            {
                let mut img = self.render_observer_cut(ctx, cut, pass);
                apply_masks(&mut img, &cut.masks, ctx.at);
                composite_norm(
                    &mut canvas,
                    &img,
                    cut.rect_norm,
                    cut.opacity as f32,
                    parse_blend(cut.blend.as_deref()),
                );
            }
        }
        canvas
    }

    pub(in crate::draw) fn render_default_world_pass(
        &self,
        plan: &SequencePlan,
        at: Time,
        size: (usize, usize),
        pass: Pass,
    ) -> Option<Image> {
        let env_arc = plan.env_cache.as_ref()?;
        let world_at = plan
            .warp
            .as_ref()
            .map_or(at, |w| w.eval(at).max(Time::ZERO));
        let hidden: std::collections::HashSet<&str> = plan
            .visual_meshes
            .iter()
            .map(|vm| vm.raw_id.as_str())
            .collect();
        let (sample, cam) = {
            let mut cache = env_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.sample_frame_for_observer_excluding(world_at, "", &hidden)?
        };
        let id_color = |id: &Id| {
            let [r, g, b, _] = self.id_color(id);
            [r, g, b]
        };
        Some(
            three_d::world_scene::render_world_view_rendered(three_d::world_scene::WorldView {
                plan,
                sample: &sample,
                cam,
                world_at,
                step: self.step,
                size,
                pass,
                gpu: None,
                draw_sky: pass == Pass::Picture,
                pictures: &self.pictures,
                id_color: &id_color,
            })
            .into_flat_image(),
        )
    }

    /// Render one [`ObserverCut`] by pulling `ctx.at` back to Layer-P `world_at`, sampling the
    /// named camera observer from `SimEnvTimelineCache`, and running per-cut `optical_ops`.
    fn render_observer_cut(&self, ctx: OutputCtx<'_>, cut: &ObserverCut, pass: Pass) -> Image {
        let (w, h) = ctx.size;
        let out_flicks = ctx.at.flicks();
        let world_at = Time::from_flicks(cut.out_to_world_flicks(out_flicks));
        let Some(env_arc) = ctx.plan.env_cache.as_ref() else {
            return spare::clear(w, h);
        };
        let hidden: std::collections::HashSet<&str> = ctx
            .plan
            .visual_meshes
            .iter()
            .map(|vm| vm.raw_id.as_str())
            .collect();
        let Some((sample, cam)) = ({
            let mut cache = env_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.sample_frame_for_observer_excluding(world_at, &cut.observer_id, &hidden)
        }) else {
            return spare::clear(w, h);
        };

        let id_color = |id: &Id| {
            let [r, g, b, _] = self.id_color(id);
            [r, g, b]
        };
        let mut img =
            three_d::world_scene::render_world_view_rendered(three_d::world_scene::WorldView {
                plan: ctx.plan,
                sample: &sample,
                cam,
                world_at,
                step: self.step,
                size: ctx.size,
                pass,
                gpu: None,
                draw_sky: pass == Pass::Picture,
                pictures: &self.pictures,
                id_color: &id_color,
            })
            .into_flat_image();

        if pass == Pass::Picture && !cut.optical_ops.is_empty() {
            let active_ops: Vec<&OutputKernelOp> = cut
                .optical_ops
                .iter()
                .filter(|op| op.is_active_at(out_flicks))
                .collect();
            if !active_ops.is_empty() {
                let lowered: Vec<Effect> =
                    active_ops.iter().map(|op| op.to_optical_effect()).collect();
                let req = kernel::required_inputs(&lowered);
                let render_aov = |p: Pass| {
                    three_d::world_scene::render_world_view_rendered(
                        three_d::world_scene::WorldView {
                            plan: ctx.plan,
                            sample: &sample,
                            cam,
                            world_at,
                            step: self.step,
                            size: ctx.size,
                            pass: p,
                            gpu: None,
                            draw_sky: false,
                            pictures: &self.pictures,
                            id_color: &id_color,
                        },
                    )
                    .into_flat_image()
                };
                let depth_aov = req
                    .contains(InputMask::DEPTH)
                    .then(|| render_aov(Pass::Depth));
                let normal_aov = req
                    .contains(InputMask::NORMAL)
                    .then(|| render_aov(Pass::Normals));
                let velocity_aov = req.contains(InputMask::VELOCITY).then(|| {
                    let mut motion = render_aov(Pass::Motion);
                    output::whole_or_nothing(&mut motion);
                    motion
                });
                let ids_aov = req.contains(InputMask::IDS).then(|| render_aov(Pass::Ids));
                self.apply_output_optical_ops(
                    &mut img,
                    ctx,
                    &active_ops,
                    (
                        depth_aov.as_ref(),
                        normal_aov.as_ref(),
                        velocity_aov.as_ref(),
                        ids_aov.as_ref(),
                    ),
                );
            }
        }
        img
    }

    /// Execute a sequence of active [`OutputKernelOp`]s on `picture`, batching unmasked full-opacity
    /// `Normal`-blend runs for E-Graph kernel fusion while honoring regional `masks`, `blend`, and
    /// `opacity` (full adjustment-layer parity) on scoped ops.
    fn apply_output_optical_ops(
        &self,
        picture: &mut Image,
        ctx: OutputCtx<'_>,
        ops: &[&OutputKernelOp],
        aovs: kernel::CpuAovs<'_>,
    ) {
        let (audio, onset) = kernel::sequence_audio_at(ctx.plan, ctx.at);
        let pic_ctx = OutputCtx {
            size: (picture.w, picture.h),
            ..ctx
        };
        let mut idx = 0usize;
        while idx < ops.len() {
            let op = ops[idx];
            let blend = parse_blend(op.blend.as_deref());
            let opacity = (op.opacity as f32).clamp(0.0, 1.0);
            let scoped =
                !op.masks.is_empty() || blend != Blend::Normal || (opacity - 1.0).abs() > 1e-6;
            if !scoped {
                let mut batch = vec![op.to_optical_effect()];
                let mut end = idx + 1;
                while end < ops.len() {
                    let next = ops[end];
                    let next_blend = parse_blend(next.blend.as_deref());
                    let next_opacity = (next.opacity as f32).clamp(0.0, 1.0);
                    if !next.masks.is_empty()
                        || next_blend != Blend::Normal
                        || (next_opacity - 1.0).abs() > 1e-6
                    {
                        break;
                    }
                    batch.push(next.to_optical_effect());
                    end += 1;
                }
                kernel::run_effects_cpu(
                    picture,
                    &batch,
                    ctx.at,
                    ctx.scale,
                    audio,
                    onset,
                    aovs,
                    |aux_id| self.resolve_output_aux(pic_ctx, aux_id),
                );
                idx = end;
            } else {
                if opacity > 0.0 {
                    let mut wet = picture.clone();
                    let effect = [op.to_optical_effect()];
                    kernel::run_effects_cpu(
                        &mut wet,
                        &effect,
                        ctx.at,
                        ctx.scale,
                        audio,
                        onset,
                        aovs,
                        |aux_id| self.resolve_output_aux(pic_ctx, aux_id),
                    );
                    let (pw, ph) = (picture.w, picture.h);
                    let prepared = mask::prepare(&op.masks, (pw as f64, ph as f64), 1.0, ctx.at);
                    let weight: Vec<f32> = match mask::coverage(&prepared, pw, ph) {
                        Some(cov) => cov.into_iter().map(|c| c * opacity).collect(),
                        None => vec![opacity; pw * ph],
                    };
                    weigh_in(picture, wet, &weight, blend);
                }
                idx += 1;
            }
        }
    }

    /// Resolve a dual-input `aux` id for `OutputGraph` kernels or transitions: checks named
    /// `OutputOverlay`s first, then named Layer-P `SensorKind::Camera` observers.
    fn resolve_output_aux(&self, ctx: OutputCtx<'_>, aux_id: &str) -> Option<Image> {
        let _guard = AuxTrackGuard::enter(aux_id)?;
        if let Some(ov) = ctx
            .graph
            .overlays
            .iter()
            .find(|ov| ov.id == aux_id && ov.is_active_at(ctx.at.flicks()))
        {
            return self.render_output_overlay(ctx, ov);
        }
        let env_arc = ctx.plan.env_cache.as_ref()?;
        let world_at = ctx
            .plan
            .warp
            .as_ref()
            .map_or(ctx.at, |w| w.eval(ctx.at).max(Time::ZERO));
        let hidden: std::collections::HashSet<&str> = ctx
            .plan
            .visual_meshes
            .iter()
            .map(|vm| vm.raw_id.as_str())
            .collect();
        let (sample, cam) = {
            let mut cache = env_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !cache.spec().cameras.iter().any(|c| c.name == aux_id) {
                return None;
            }
            cache.sample_frame_for_observer_excluding(world_at, aux_id, &hidden)?
        };
        let id_color = |id: &Id| {
            let [r, g, b, _] = self.id_color(id);
            [r, g, b]
        };
        Some(
            three_d::world_scene::render_world_view_rendered(three_d::world_scene::WorldView {
                plan: ctx.plan,
                sample: &sample,
                cam,
                world_at,
                step: self.step,
                size: ctx.size,
                pass: Pass::Picture,
                gpu: None,
                draw_sky: true,
                pictures: &self.pictures,
                id_color: &id_color,
            })
            .into_flat_image(),
        )
    }

    /// Composite all active [`OutputOverlay`]s for `stage` sorted by `z_order` onto `canvas`.
    fn draw_output_overlays(&self, canvas: &mut Image, ctx: OutputCtx<'_>, stage: OverlayStage) {
        let out_flicks = ctx.at.flicks();
        let mut overlays: Vec<&OutputOverlay> = ctx
            .graph
            .overlays
            .iter()
            .filter(|ov| ov.stage == stage && ov.is_active_at(out_flicks))
            .collect();
        if overlays.is_empty() {
            return;
        }
        overlays.sort_by_key(|ov| ov.z_order);

        for ov in overlays {
            let Some(mut img) = self.render_output_overlay(ctx, ov) else {
                continue;
            };
            let local_at = Time::from_flicks(out_flicks.saturating_sub(ov.start_flicks).max(0));
            apply_masks(&mut img, &ov.masks, local_at);
            if !ov.effects.is_empty() {
                let active_fx: Vec<&OutputKernelOp> = ov
                    .effects
                    .iter()
                    .filter(|op| op.is_active_at(out_flicks))
                    .collect();
                if !active_fx.is_empty() {
                    self.apply_output_optical_ops(
                        &mut img,
                        ctx,
                        &active_fx,
                        (None, None, None, None),
                    );
                }
            }
            composite_norm(
                canvas,
                &img,
                ov.rect_norm,
                ov.opacity as f32,
                parse_blend(ov.blend.as_deref()),
            );
        }
    }

    /// Render a single [`OutputOverlay`] to a CPU linear [`Image`] for GPU upload reuse.
    pub(in crate::draw) fn render_output_overlay_image(
        &self,
        plan: &SequencePlan,
        graph: &OutputGraph,
        ov: &OutputOverlay,
        at: Time,
        scale: f64,
        size: (usize, usize),
    ) -> Option<Image> {
        let ctx = OutputCtx {
            plan,
            graph,
            at,
            scale,
            size,
        };
        self.render_output_overlay(ctx, ov)
    }

    /// Rasterize a single [`OutputOverlay`] across all 10 [`OverlayKind`] variants.
    fn render_output_overlay(&self, ctx: OutputCtx<'_>, ov: &OutputOverlay) -> Option<Image> {
        let (cw, ch) = ctx.size;
        let rw = ((ov.rect_norm[2].max(1e-4) * cw as f64).round() as usize).max(1);
        let rh = ((ov.rect_norm[3].max(1e-4) * ch as f64).round() as usize).max(1);
        let local_at = Time::from_flicks(ctx.at.flicks().saturating_sub(ov.start_flicks).max(0));

        match ov.kind {
            OverlayKind::Solid => {
                let color = style_color(ov, "color", local_at, Rgba::BLACK);
                Some(Image::filled(rw, rh, premultiplied(color)))
            }
            OverlayKind::Title => {
                let body = ov.text.as_deref().unwrap_or("");
                if body.is_empty() {
                    return None;
                }
                let font = style_text(ov, "font", "sans-serif");
                let weight = style_number(ov, "weight", local_at, 0.0);
                let style = gauge_model::title_face(style_text(ov, "style", ""), weight);
                let size_frac = style_number(ov, "size", local_at, 0.08).max(0.005);
                let px_size = (size_frac * ch as f64).max(1.0) as f32;
                let color = style_color(ov, "color", local_at, Rgba::WHITE);
                let outline_width = style_number(ov, "outline_width", local_at, 0.0);
                let outline_color = style_color(
                    ov,
                    "outline",
                    local_at,
                    Rgba {
                        a: 0,
                        ..Rgba::BLACK
                    },
                );
                let outline = (outline_color.a > 0 && outline_width > 0.0)
                    .then_some((outline_color, (outline_width * ch as f64) as f32));
                let justify = match style_text(ov, "align", "center") {
                    "left" => Justify::Left,
                    "right" => Justify::Right,
                    _ => Justify::Center,
                };
                let axes: Vec<([u8; 4], f32)> = gauge_model::TITLE_AXES
                    .iter()
                    .filter_map(|tag| {
                        let name = std::str::from_utf8(tag).ok()?;
                        let val = style_number(ov, name, local_at, 0.0) as f32;
                        (val != 0.0).then_some((*tag, val))
                    })
                    .collect();
                let mut image = Image::new(rw, rh);
                let label = Text {
                    text: body,
                    font,
                    style: &style,
                    size: px_size,
                    color,
                    justify,
                    outline,
                    axes: &axes,
                    features: &[],
                    spans: &[],
                };
                let anchor_x = match justify {
                    Justify::Left => rw as f32 * 0.05,
                    Justify::Right => rw as f32 * 0.95,
                    Justify::Center => rw as f32 * 0.5,
                };
                let dx = style_number(ov, "x", local_at, 0.0) as f32 * rw as f32;
                let dy = style_number(ov, "y", local_at, 0.0) as f32 * rh as f32;
                text::draw(
                    &mut image,
                    &label,
                    [anchor_x + dx, rh as f32 * 0.5 + dy],
                    0.5,
                );
                let crop_l = style_number(ov, "crop_l", local_at, 0.0).clamp(0.0, 1.0);
                let crop_r = style_number(ov, "crop_r", local_at, 0.0).clamp(0.0, 1.0);
                let crop_t = style_number(ov, "crop_t", local_at, 0.0).clamp(0.0, 1.0);
                let crop_b = style_number(ov, "crop_b", local_at, 0.0).clamp(0.0, 1.0);
                if crop_l > 0.0 || crop_r > 0.0 || crop_t > 0.0 || crop_b > 0.0 {
                    let x0 = (crop_l * rw as f64).round() as usize;
                    let x1 = ((1.0 - crop_r) * rw as f64).round().max(0.0) as usize;
                    let y0 = (crop_t * rh as f64).round() as usize;
                    let y1 = ((1.0 - crop_b) * rh as f64).round().max(0.0) as usize;
                    let pixels = image.pixels_mut();
                    for py in 0..rh {
                        let row = py * rw;
                        let out_y = py < y0 || py >= y1;
                        for px in 0..rw {
                            if out_y || px < x0 || px >= x1 {
                                pixels[row + px] = [0.0; 4];
                            }
                        }
                    }
                }
                Some(image)
            }
            OverlayKind::Subtitle => {
                let body = ov.text.as_deref().unwrap_or("").trim();
                if body.is_empty() {
                    return None;
                }
                let size_frac = style_number(ov, "size", local_at, 0.0);
                let px_size = if size_frac > 0.0 {
                    (size_frac * ch as f64).max(10.0)
                } else {
                    caption_size(ctx.plan, ctx.scale)
                };
                let color = style_color(ov, "color", local_at, Rgba::WHITE);
                let outline_color = style_color(
                    ov,
                    "outline",
                    local_at,
                    Rgba {
                        a: 217,
                        ..Rgba::BLACK
                    },
                );
                let mut image = Image::new(rw, rh);
                let label = Text {
                    text: body,
                    font: style_text(ov, "font", "sans-serif"),
                    style: "",
                    size: px_size as f32,
                    color,
                    justify: Justify::Center,
                    outline: Some((outline_color, (px_size * 0.06) as f32)),
                    axes: &[],
                    features: &[],
                    spans: &[],
                };
                let y = if is_full_rect(ov.rect_norm) {
                    rh as f32 * 0.95
                } else {
                    rh as f32 * 0.5
                };
                let place = if is_full_rect(ov.rect_norm) { 1.0 } else { 0.5 };
                text::draw(&mut image, &label, [rw as f32 * 0.5, y], place);
                Some(image)
            }
            OverlayKind::Hud => {
                let bg = style_color(
                    ov,
                    "background",
                    local_at,
                    Rgba {
                        r: 12,
                        g: 16,
                        b: 22,
                        a: 185,
                    },
                );
                let mut image = Image::filled(rw, rh, premultiplied(bg));
                let owned_tc;
                let body = match ov.text.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(t) => t,
                    None => {
                        owned_tc = format_hud_timecode(ctx.at, ctx.plan.rate);
                        owned_tc.as_str()
                    }
                };
                let color = style_color(ov, "color", local_at, Rgba::WHITE);
                let size_frac = style_number(ov, "size", local_at, 0.032).max(0.01);
                let px_size = (size_frac * ch as f64).max(10.0) as f32;
                let label = Text {
                    text: body,
                    font: style_text(ov, "font", "monospace"),
                    style: "",
                    size: px_size,
                    color,
                    justify: Justify::Left,
                    outline: None,
                    axes: &[],
                    features: &[],
                    spans: &[],
                };
                text::draw(&mut image, &label, [rw as f32 * 0.04, rh as f32 * 0.5], 0.5);
                Some(image)
            }
            OverlayKind::Shape | OverlayKind::Particles => {
                let &source = ctx.plan.overlay_sources.get(&ov.id)?;
                let run = SourceRun::new(local_at, (rw, rh));
                Some(source.draw_params(&ov.params, &[], &run))
            }
            OverlayKind::SoundViz => {
                let track = style_text(ov, "track", "__world_mix").to_owned();
                let heard = if style_text(ov, "kind", "spectrum") == "waveform" {
                    Heard::Waveform
                } else {
                    Heard::Spectrum
                };
                let show = SoundShow {
                    track,
                    heard,
                    width: style_number(ov, "width", local_at, 0.8).clamp(0.05, 2.0),
                    height: style_number(ov, "height", local_at, 0.35).clamp(0.05, 2.0),
                    bars: style_number(ov, "bars", local_at, 32.0).round().max(2.0) as usize,
                    color: style_color(ov, "color", local_at, Rgba::WHITE),
                    line: style_number(ov, "line", local_at, 0.008).max(0.001),
                    window: style_number(ov, "window", local_at, 0.05).clamp(0.005, 1.0),
                };
                let run = SourceRun::new(local_at, (rw, rh));
                Some(self.sound_on_at(ctx.plan, &show, ctx.at.seconds(), &run))
            }
            OverlayKind::Graphic | OverlayKind::Vector => {
                let &pic_idx = ctx.plan.overlay_pictures.get(&ov.id)?;
                let decoded = self
                    .pictures
                    .picture(pic_idx, local_at, (rw as u32, rh as u32))?;
                Some((*decoded).clone())
            }
            OverlayKind::Mask => {
                let mut image = Image::filled(rw, rh, [1.0, 1.0, 1.0, 1.0]);
                apply_masks(&mut image, &ov.masks, local_at);
                Some(image)
            }
        }
    }
}
