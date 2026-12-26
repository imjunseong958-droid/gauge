//! Native GPU execution for Layer-E [`OutputGraph`] compositions under `draw::gpu`.
//!
//! Runs cuts, binary transitions (`kernel::run_transition_gpu` and GPU linear crossfade via
//! `frame.between`), per-cut and master `OutputKernelOp`s (E-Graph fused `kernel::run_program_gpu`,
//! `kernel::run_non_map_op_gpu`, lazy GPU 4-plane AOVs, and regional masked/blended `mix_weighted`),
//! and Layer-E overlays (`Solid`, `Mask`, `Shape`, `Particles` natively on GPU; text/media/sound
//! uploaded once) without CPU readback between passes.

use super::*;
use gauge_kernel::program::InputMask;
use gauge_model::world::{
    ObserverCut, OutputGraph, OutputKernelOp, OutputOverlay, OverlayKind, OverlayStage,
};
use std::collections::BTreeSet;

/// Bundled GPU evaluation context for a single frame of a Layer-E [`OutputGraph`].
#[derive(Clone, Copy)]
struct GpuOutputCtx<'a> {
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

/// Whether one [`OutputKernelOp`] can execute natively on the GPU at `at`.
fn gpu_can_run_output_op(op: &OutputKernelOp, at: Time) -> bool {
    let effect = op.to_optical_effect();
    if kernel::leaves_alone(&effect, at) {
        return true;
    }
    if effect.fx.as_str() != kernel::KERNEL_FX {
        return false;
    }
    match kernel::kernel_op(&effect.params) {
        kernel::KernelOp::Map => {
            let Ok((src, _)) = kernel::resolve_fx_source(&effect.params) else {
                return false;
            };
            kernel::compile_cached(&[src]).is_ok()
        }
        kernel::KernelOp::Surface => {
            let Ok((src, _)) = three_d::surface::resolve_surface_source(&effect.params) else {
                return false;
            };
            three_d::surface::compile_surface_cached(&[src]).is_ok()
        }
        _ => true,
    }
}

fn gpu_apply_masks(
    frame: &mut GpuFrame<'static>,
    pic: GpuPicture,
    masks: &[gauge_model::Mask],
    at: Time,
) -> Option<GpuPicture> {
    if masks.is_empty() {
        return Some(pic);
    }
    let specs = gpu_mask_specs(
        masks,
        (f64::from(pic.w), f64::from(pic.h)),
        1.0,
        at,
        (0.0, 0.0),
    );
    if specs.is_empty() {
        return Some(pic);
    }
    frame.mask(pic, &specs)
}

fn gpu_composite_norm(
    frame: &mut GpuFrame<'static>,
    canvas: GpuPicture,
    src: &GpuPicture,
    rect_norm: [f64; 4],
    opacity: f32,
    blend: Blend,
) -> GpuPicture {
    let opacity = opacity.clamp(0.0, 1.0);
    if opacity <= 0.0 || src.w == 0 || src.h == 0 || canvas.w == 0 || canvas.h == 0 {
        return canvas;
    }
    let whole = Rect::new(0.0, 0.0, f64::from(src.w), f64::from(src.h));
    if is_full_rect(rect_norm) && src.w == canvas.w && src.h == canvas.h {
        return frame.composite(canvas, src, &Affine::IDENTITY, whole, opacity, blend);
    }
    let rw = rect_norm[2].max(1e-6) * f64::from(canvas.w);
    let rh = rect_norm[3].max(1e-6) * f64::from(canvas.h);
    let sx = rw / f64::from(src.w);
    let sy = rh / f64::from(src.h);
    let tx = rect_norm[0] * f64::from(canvas.w);
    let ty = rect_norm[1] * f64::from(canvas.h);
    let m = Affine::translate(tx, ty).then_apply(&Affine::scale(sx, sy));
    frame.composite(canvas, src, &m, whole, opacity, blend)
}

type GpuAovCallback<'a> = &'a mut dyn FnMut(&mut GpuFrame<'static>, Pass) -> Option<GpuPicture>;

impl Drawing {
    /// Whether the GPU can execute a trackless Layer-E [`OutputGraph`] for `plan` at `(at, scale)`.
    pub(super) fn gpu_can_draw_output_graph(
        &self,
        gpu: &Gpu,
        plan: &SequencePlan,
        graph: &OutputGraph,
        at: Time,
        scale: f64,
    ) -> bool {
        let (w, h) = output_size(plan.width, plan.height, scale);
        if !gpu.fits(w, h) {
            return false;
        }
        let pass = self.current_pass();
        if pass == Pass::Picture {
            let out_flicks = at.flicks();
            for cut in &graph.cuts {
                let active = cut.contains_out_flicks(out_flicks)
                    || cut.transition_progress_at(out_flicks).is_some();
                if !active {
                    continue;
                }
                if !cut
                    .optical_ops
                    .iter()
                    .filter(|op| op.is_active_at(out_flicks))
                    .all(|op| gpu_can_run_output_op(op, at))
                {
                    return false;
                }
            }
            if !self.gpu_can_run_output_post(gpu, plan, graph, at, scale) {
                return false;
            }
        }
        true
    }

    /// Whether the GPU can execute Layer-E master finishing (`PreGrade`/`PostGrade`/`BurnIn`
    /// overlays + master `optical_ops`) on `plan` at `(at, scale)`.
    pub(super) fn gpu_can_run_output_post(
        &self,
        gpu: &Gpu,
        plan: &SequencePlan,
        graph: &OutputGraph,
        at: Time,
        scale: f64,
    ) -> bool {
        let (w, h) = output_size(plan.width, plan.height, scale);
        if !gpu.fits(w, h) {
            return false;
        }
        let out_flicks = at.flicks();
        if !graph
            .optical_ops
            .iter()
            .filter(|op| op.is_active_at(out_flicks))
            .all(|op| gpu_can_run_output_op(op, at))
        {
            return false;
        }
        for ov in graph
            .overlays
            .iter()
            .filter(|ov| ov.is_active_at(out_flicks))
        {
            if !ov
                .effects
                .iter()
                .filter(|op| op.is_active_at(out_flicks))
                .all(|op| gpu_can_run_output_op(op, at))
            {
                return false;
            }
        }
        true
    }

    /// Populate human-readable diagnostic reasons when an `OutputGraph` frame runs on CPU.
    pub(super) fn why_output_graph_on_cpu(
        &self,
        gpu: &Gpu,
        plan: &SequencePlan,
        graph: &OutputGraph,
        at: Time,
        scale: f64,
        why: &mut Vec<String>,
    ) {
        let (w, h) = output_size(plan.width, plan.height, scale);
        if !gpu.fits(w, h) {
            why.push(format!("{w}x{h} is larger than the GPU can hold"));
        }
        let out_flicks = at.flicks();
        for cut in &graph.cuts {
            for op in cut
                .optical_ops
                .iter()
                .filter(|op| op.is_active_at(out_flicks))
            {
                if !gpu_can_run_output_op(op, at) {
                    why.push(format!("cut `{}`: `{}` has no GPU kernel", cut.id, op.kind));
                }
            }
        }
        for op in graph
            .optical_ops
            .iter()
            .filter(|op| op.is_active_at(out_flicks))
        {
            if !gpu_can_run_output_op(op, at) {
                why.push(format!("output_graph: `{}` has no GPU kernel", op.kind));
            }
        }
    }

    /// Execute a trackless Layer-E [`OutputGraph`] natively on GPU.
    pub(super) fn gpu_draw_output_graph(
        &self,
        frame: &mut GpuFrame<'static>,
        plan: &SequencePlan,
        graph: &OutputGraph,
        at: Time,
        scale: f64,
        size: (usize, usize),
    ) -> Option<GpuPicture> {
        let pass = self.current_pass();
        let ctx = GpuOutputCtx {
            plan,
            graph,
            at,
            scale,
            size,
        };
        let mut canvas = self.gpu_draw_output_graph_scene(frame, ctx, pass)?;
        if pass == Pass::Picture {
            canvas = self.gpu_apply_output_graph_post_inner(frame, canvas, ctx, None)?;
        }
        Some(canvas)
    }

    /// Apply Layer-E master finishing on GPU after hybrid legacy tracks rendered into `canvas`.
    pub(super) fn gpu_apply_hybrid_output_post(
        &self,
        frame: &mut GpuFrame<'static>,
        canvas: GpuPicture,
        (index, plan, graph): (usize, &SequencePlan, &OutputGraph),
        (at, scale): (Time, f64),
        angle: Option<&gauge_model::Id>,
        mut multi: Option<&mut MultiPassCache>,
    ) -> Option<GpuPicture> {
        let ctx = GpuOutputCtx {
            plan,
            graph,
            at,
            scale,
            size: (canvas.w as usize, canvas.h as usize),
        };
        let mut render_hybrid_aov = |frame: &mut GpuFrame<'static>, p: Pass| {
            let cache_ref = multi.as_deref_mut();
            self.with_pass(p, || {
                self.gpu_draw_cached(frame, index, at, scale, angle, cache_ref)
            })
        };
        self.gpu_apply_output_graph_post_inner(frame, canvas, ctx, Some(&mut render_hybrid_aov))
    }

    fn gpu_apply_output_graph_post_inner(
        &self,
        frame: &mut GpuFrame<'static>,
        mut canvas: GpuPicture,
        ctx: GpuOutputCtx<'_>,
        mut custom_aov: Option<GpuAovCallback<'_>>,
    ) -> Option<GpuPicture> {
        let out_flicks = ctx.at.flicks();
        canvas = self.gpu_draw_output_overlays(frame, canvas, ctx, OverlayStage::PreGrade)?;

        let active_ops: Vec<&OutputKernelOp> = ctx
            .graph
            .optical_ops
            .iter()
            .filter(|op| op.is_active_at(out_flicks))
            .collect();
        if !active_ops.is_empty() {
            let lowered: Vec<Effect> = active_ops.iter().map(|op| op.to_optical_effect()).collect();
            let req = kernel::required_inputs(&lowered);
            let mut render_aov = |frame: &mut GpuFrame<'static>, p: Pass| match &mut custom_aov {
                Some(f) => f(frame, p),
                None => self.gpu_draw_output_graph_scene(frame, ctx, p),
            };
            let depth_aov = if req.contains(InputMask::DEPTH) {
                Some(render_aov(frame, Pass::Depth)?)
            } else {
                None
            };
            let normal_aov = if req.contains(InputMask::NORMAL) {
                Some(render_aov(frame, Pass::Normals)?)
            } else {
                None
            };
            let velocity_aov = if req.contains(InputMask::VELOCITY) {
                let raw = render_aov(frame, Pass::Motion)?;
                Some(frame.whole_or_nothing(raw)?)
            } else {
                None
            };
            let ids_aov = if req.contains(InputMask::IDS) {
                Some(render_aov(frame, Pass::Ids)?)
            } else {
                None
            };
            let applied = self.gpu_apply_output_optical_ops(
                frame,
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
            if let Some(p) = depth_aov {
                frame.release(p);
            }
            if let Some(p) = normal_aov {
                frame.release(p);
            }
            if let Some(p) = velocity_aov {
                frame.release(p);
            }
            if let Some(p) = ids_aov {
                frame.release(p);
            }
            canvas = applied?;
        }

        canvas = self.gpu_draw_output_overlays(frame, canvas, ctx, OverlayStage::PostGrade)?;
        if self.captions {
            canvas = self.gpu_draw_output_overlays(frame, canvas, ctx, OverlayStage::BurnIn)?;
        }
        Some(canvas)
    }

    fn gpu_draw_output_graph_scene(
        &self,
        frame: &mut GpuFrame<'static>,
        ctx: GpuOutputCtx<'_>,
        pass: Pass,
    ) -> Option<GpuPicture> {
        let (w, h) = ctx.size;
        if ctx.graph.cuts.is_empty() {
            return Some(
                self.gpu_render_default_world_pass(frame, ctx.plan, ctx.at, ctx.size, pass)
                    .unwrap_or_else(|| frame.clear(w as u32, h as u32)),
            );
        }

        let out_flicks = ctx.at.flicks();
        let layers: BTreeSet<i32> = ctx.graph.cuts.iter().map(|c| c.layer).collect();
        let mut canvas = frame.clear(w as u32, h as u32);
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

                let pic_a = match outgoing {
                    Some(c) => self.gpu_render_observer_cut(frame, ctx, c, pass)?,
                    None => frame.clear(w as u32, h as u32),
                };
                let pic_b = self.gpu_render_observer_cut(frame, ctx, incoming, pass)?;

                let blended = if pass == Pass::Picture {
                    let tr_params = incoming.to_transition_params();
                    let third = incoming
                        .transition_aux
                        .as_deref()
                        .and_then(|aux| self.resolve_output_aux_gpu(frame, ctx, aux));
                    let mixed = kernel::run_transition_gpu(
                        frame,
                        &tr_params,
                        (&pic_a, &pic_b, third.as_ref()),
                        u as f32,
                        ctx.at,
                        audio,
                    );
                    if let Some(t) = third {
                        frame.release(t);
                    }
                    match mixed {
                        Some(m) => {
                            frame.release(pic_a);
                            frame.release(pic_b);
                            m
                        }
                        None => {
                            let cross = frame.between(pic_a, &pic_b, u as f32);
                            frame.release(pic_b);
                            cross
                        }
                    }
                } else if u < 0.5 {
                    frame.release(pic_b);
                    pic_a
                } else {
                    frame.release(pic_a);
                    pic_b
                };

                let masked = gpu_apply_masks(frame, blended, &incoming.masks, ctx.at)?;
                canvas = gpu_composite_norm(
                    frame,
                    canvas,
                    &masked,
                    incoming.rect_norm,
                    incoming.opacity as f32,
                    parse_blend(incoming.blend.as_deref()),
                );
                frame.release(masked);
                continue;
            }

            for cut in ctx
                .graph
                .cuts
                .iter()
                .filter(|c| c.layer == layer && c.contains_out_flicks(out_flicks))
            {
                let pic = self.gpu_render_observer_cut(frame, ctx, cut, pass)?;
                let masked = gpu_apply_masks(frame, pic, &cut.masks, ctx.at)?;
                canvas = gpu_composite_norm(
                    frame,
                    canvas,
                    &masked,
                    cut.rect_norm,
                    cut.opacity as f32,
                    parse_blend(cut.blend.as_deref()),
                );
                frame.release(masked);
            }
        }
        Some(canvas)
    }

    fn gpu_render_default_world_pass(
        &self,
        frame: &mut GpuFrame<'static>,
        plan: &SequencePlan,
        at: Time,
        size: (usize, usize),
        pass: Pass,
    ) -> Option<GpuPicture> {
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
        let flat =
            three_d::world_scene::render_world_view_rendered(three_d::world_scene::WorldView {
                plan,
                sample: &sample,
                cam,
                world_at,
                step: self.step,
                size,
                pass,
                gpu: Some(frame.gpu()),
                draw_sky: pass == Pass::Picture,
                pictures: &self.pictures,
                id_color: &id_color,
            })
            .into_flat_image();
        Some(frame.image(&flat))
    }

    fn gpu_render_observer_cut(
        &self,
        frame: &mut GpuFrame<'static>,
        ctx: GpuOutputCtx<'_>,
        cut: &ObserverCut,
        pass: Pass,
    ) -> Option<GpuPicture> {
        let (w, h) = ctx.size;
        let out_flicks = ctx.at.flicks();
        let world_at = Time::from_flicks(cut.out_to_world_flicks(out_flicks));
        let Some(env_arc) = ctx.plan.env_cache.as_ref() else {
            return Some(frame.clear(w as u32, h as u32));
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
            return Some(frame.clear(w as u32, h as u32));
        };

        let id_color = |id: &Id| {
            let [r, g, b, _] = self.id_color(id);
            [r, g, b]
        };
        let flat =
            three_d::world_scene::render_world_view_rendered(three_d::world_scene::WorldView {
                plan: ctx.plan,
                sample: &sample,
                cam,
                world_at,
                step: self.step,
                size: ctx.size,
                pass,
                gpu: Some(frame.gpu()),
                draw_sky: pass == Pass::Picture,
                pictures: &self.pictures,
                id_color: &id_color,
            })
            .into_flat_image();
        let mut pic = frame.image(&flat);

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
                let render_aov = |frame: &mut GpuFrame<'static>, p: Pass| {
                    let aov_flat = three_d::world_scene::render_world_view_rendered(
                        three_d::world_scene::WorldView {
                            plan: ctx.plan,
                            sample: &sample,
                            cam,
                            world_at,
                            step: self.step,
                            size: ctx.size,
                            pass: p,
                            gpu: Some(frame.gpu()),
                            draw_sky: false,
                            pictures: &self.pictures,
                            id_color: &id_color,
                        },
                    )
                    .into_flat_image();
                    frame.image(&aov_flat)
                };
                let depth_aov = req
                    .contains(InputMask::DEPTH)
                    .then(|| render_aov(frame, Pass::Depth));
                let normal_aov = req
                    .contains(InputMask::NORMAL)
                    .then(|| render_aov(frame, Pass::Normals));
                let velocity_aov = if req.contains(InputMask::VELOCITY) {
                    let raw = render_aov(frame, Pass::Motion);
                    Some(frame.whole_or_nothing(raw)?)
                } else {
                    None
                };
                let ids_aov = req
                    .contains(InputMask::IDS)
                    .then(|| render_aov(frame, Pass::Ids));
                let applied = self.gpu_apply_output_optical_ops(
                    frame,
                    pic,
                    ctx,
                    &active_ops,
                    (
                        depth_aov.as_ref(),
                        normal_aov.as_ref(),
                        velocity_aov.as_ref(),
                        ids_aov.as_ref(),
                    ),
                );
                if let Some(p) = depth_aov {
                    frame.release(p);
                }
                if let Some(p) = normal_aov {
                    frame.release(p);
                }
                if let Some(p) = velocity_aov {
                    frame.release(p);
                }
                if let Some(p) = ids_aov {
                    frame.release(p);
                }
                pic = applied?;
            }
        }
        Some(pic)
    }

    fn gpu_apply_output_optical_ops(
        &self,
        frame: &mut GpuFrame<'static>,
        mut picture: GpuPicture,
        ctx: GpuOutputCtx<'_>,
        ops: &[&OutputKernelOp],
        aovs: kernel::GpuAovs<'_>,
    ) -> Option<GpuPicture> {
        let pic_ctx = GpuOutputCtx {
            size: (picture.w as usize, picture.h as usize),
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
                picture =
                    self.gpu_run_output_effect_batch(frame, picture, pic_ctx, &batch, aovs)?;
                idx = end;
            } else {
                if opacity > 0.0 {
                    let wet = frame.copy(&picture);
                    let effect = [op.to_optical_effect()];
                    let wet = match self
                        .gpu_run_output_effect_batch(frame, wet, pic_ctx, &effect, aovs)
                    {
                        Some(w) => w,
                        None => {
                            frame.release(picture);
                            return None;
                        }
                    };
                    let mut weight = frame.filled(picture.w, picture.h, [1.0; 4]);
                    if !op.masks.is_empty() {
                        let specs = gpu_mask_specs(
                            &op.masks,
                            (f64::from(picture.w), f64::from(picture.h)),
                            1.0,
                            ctx.at,
                            (0.0, 0.0),
                        );
                        if !specs.is_empty() {
                            weight = match frame.mask(weight, &specs) {
                                Some(m) => m,
                                None => {
                                    frame.release(picture);
                                    frame.release(wet);
                                    return None;
                                }
                            };
                        }
                    }
                    picture = frame.mix_weighted(picture, wet, &weight, opacity, blend);
                    frame.release(weight);
                }
                idx += 1;
            }
        }
        Some(picture)
    }

    /// Execute a contiguous run of lowered [`Effect`]s on GPU with E-Graph `op=map` fusion and
    /// `OutputGraph`-aware `aux` resolution (tracks, overlays, and Layer-P camera observers).
    fn gpu_run_output_effect_batch(
        &self,
        frame: &mut GpuFrame<'static>,
        mut picture: GpuPicture,
        ctx: GpuOutputCtx<'_>,
        effects: &[Effect],
        aovs: kernel::GpuAovs<'_>,
    ) -> Option<GpuPicture> {
        let mut i = 0;
        while i < effects.len() {
            let effect = &effects[i];
            if kernel::leaves_alone(effect, ctx.at) {
                i += 1;
                continue;
            }
            if effect.fx.as_str() != kernel::KERNEL_FX {
                frame.release(picture);
                return None;
            }
            let op = kernel::kernel_op(&effect.params);
            if op == kernel::KernelOp::Surface {
                i += 1;
                continue;
            }
            if op == kernel::KernelOp::Map {
                let mut k_effects = Vec::new();
                let mut j = i;
                while let Some(next_fx) = effects.get(j) {
                    if kernel::leaves_alone(next_fx, ctx.at) {
                        j += 1;
                        continue;
                    }
                    if next_fx.fx.as_str() != kernel::KERNEL_FX
                        || kernel::kernel_op(&next_fx.params) != kernel::KernelOp::Map
                    {
                        break;
                    }
                    k_effects.push(next_fx.clone());
                    j += 1;
                }
                if k_effects.is_empty() {
                    i = j;
                    continue;
                }
                let (audio, onset) = kernel::sequence_audio_at(ctx.plan, ctx.at);
                let Some(batches) = kernel::fuse_kernel_run(&k_effects, ctx.at, audio, onset)
                else {
                    frame.release(picture);
                    return None;
                };
                for batch in &batches {
                    let aux_pic = match batch.aux.as_deref() {
                        Some(aux_id) if batch.program.inputs().contains(InputMask::AUX) => {
                            self.resolve_output_aux_gpu(frame, ctx, aux_id)
                        }
                        _ => None,
                    };
                    let next = kernel::run_program_gpu(
                        frame,
                        &picture,
                        &batch.program,
                        &batch.uniforms,
                        (aux_pic.as_ref(), None),
                        aovs,
                    );
                    if let Some(aux) = aux_pic {
                        frame.release(aux);
                    }
                    let Some(next) = next else {
                        frame.release(picture);
                        return None;
                    };
                    frame.release(picture);
                    picture = next;
                }
                i = j;
            } else {
                picture =
                    kernel::run_non_map_op_gpu(frame, picture, effect, op, ctx.at, ctx.scale)?;
                i += 1;
            }
        }
        Some(picture)
    }

    fn resolve_output_aux_gpu(
        &self,
        frame: &mut GpuFrame<'static>,
        ctx: GpuOutputCtx<'_>,
        aux_id: &str,
    ) -> Option<GpuPicture> {
        if let Ok(Some(track_pic)) =
            self.render_aux_track_gpu(frame, ctx.plan, aux_id, ctx.at, ctx.scale)
        {
            return Some(track_pic);
        }
        let _guard = effects::AuxTrackGuard::enter(aux_id)?;
        if let Some(ov) = ctx
            .graph
            .overlays
            .iter()
            .find(|ov| ov.id == aux_id && ov.is_active_at(ctx.at.flicks()))
        {
            return self.gpu_render_output_overlay(frame, ctx, ov);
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
        let flat =
            three_d::world_scene::render_world_view_rendered(three_d::world_scene::WorldView {
                plan: ctx.plan,
                sample: &sample,
                cam,
                world_at,
                step: self.step,
                size: ctx.size,
                pass: Pass::Picture,
                gpu: Some(frame.gpu()),
                draw_sky: true,
                pictures: &self.pictures,
                id_color: &id_color,
            })
            .into_flat_image();
        Some(frame.image(&flat))
    }

    fn gpu_draw_output_overlays(
        &self,
        frame: &mut GpuFrame<'static>,
        mut canvas: GpuPicture,
        ctx: GpuOutputCtx<'_>,
        stage: OverlayStage,
    ) -> Option<GpuPicture> {
        let out_flicks = ctx.at.flicks();
        let mut overlays: Vec<&OutputOverlay> = ctx
            .graph
            .overlays
            .iter()
            .filter(|ov| ov.stage == stage && ov.is_active_at(out_flicks))
            .collect();
        if overlays.is_empty() {
            return Some(canvas);
        }
        overlays.sort_by_key(|ov| ov.z_order);

        for ov in overlays {
            let Some(mut pic) = self.gpu_render_output_overlay(frame, ctx, ov) else {
                continue;
            };
            let local_at = Time::from_flicks(out_flicks.saturating_sub(ov.start_flicks).max(0));
            if ov.kind != OverlayKind::Mask && !ov.masks.is_empty() {
                pic = match gpu_apply_masks(frame, pic, &ov.masks, local_at) {
                    Some(m) => m,
                    None => {
                        frame.release(canvas);
                        return None;
                    }
                };
            }
            if !ov.effects.is_empty() {
                let active_fx: Vec<&OutputKernelOp> = ov
                    .effects
                    .iter()
                    .filter(|op| op.is_active_at(out_flicks))
                    .collect();
                if !active_fx.is_empty() {
                    pic = match self.gpu_apply_output_optical_ops(
                        frame,
                        pic,
                        ctx,
                        &active_fx,
                        (None, None, None, None),
                    ) {
                        Some(p) => p,
                        None => {
                            frame.release(canvas);
                            return None;
                        }
                    };
                }
            }
            canvas = gpu_composite_norm(
                frame,
                canvas,
                &pic,
                ov.rect_norm,
                ov.opacity as f32,
                parse_blend(ov.blend.as_deref()),
            );
            frame.release(pic);
        }
        Some(canvas)
    }

    fn gpu_render_output_overlay(
        &self,
        frame: &mut GpuFrame<'static>,
        ctx: GpuOutputCtx<'_>,
        ov: &OutputOverlay,
    ) -> Option<GpuPicture> {
        let (cw, ch) = ctx.size;
        let rw = ((ov.rect_norm[2].max(1e-4) * cw as f64).round() as usize).max(1);
        let rh = ((ov.rect_norm[3].max(1e-4) * ch as f64).round() as usize).max(1);
        let local_at = Time::from_flicks(ctx.at.flicks().saturating_sub(ov.start_flicks).max(0));

        match ov.kind {
            OverlayKind::Solid => {
                let color = style_color(ov, "color", local_at, Rgba::BLACK);
                Some(frame.filled(rw as u32, rh as u32, premultiplied(color)))
            }
            OverlayKind::Mask => {
                let solid = frame.filled(rw as u32, rh as u32, [1.0, 1.0, 1.0, 1.0]);
                gpu_apply_masks(frame, solid, &ov.masks, local_at)
            }
            OverlayKind::Shape => {
                let run = SourceRun::new(local_at, (rw, rh));
                if let Some(data) = build_gpu_shape_params(&ov.params, &[], &run, None)
                    && let Some(pic) = frame.draw_shape(&data)
                {
                    return Some(pic);
                }
                let img = self.render_output_overlay_image(
                    ctx.plan, ctx.graph, ov, ctx.at, ctx.scale, ctx.size,
                )?;
                Some(frame.image(&img))
            }
            OverlayKind::Particles => {
                let run = SourceRun::new(local_at, (rw, rh));
                if let Some(data) = build_gpu_particles_params(&ov.params, &run, None)
                    && let Some(pic) = frame.draw_particles(&data)
                {
                    return Some(pic);
                }
                let img = self.render_output_overlay_image(
                    ctx.plan, ctx.graph, ov, ctx.at, ctx.scale, ctx.size,
                )?;
                Some(frame.image(&img))
            }
            OverlayKind::Title
            | OverlayKind::Subtitle
            | OverlayKind::Hud
            | OverlayKind::SoundViz
            | OverlayKind::Graphic
            | OverlayKind::Vector => {
                let img = self.render_output_overlay_image(
                    ctx.plan, ctx.graph, ov, ctx.at, ctx.scale, ctx.size,
                )?;
                Some(frame.image(&img))
            }
        }
    }
}

/// Build 16x16 tile-binned alive particles from parameter maps for both legacy particle clips and
/// Layer-E `OverlayKind::Particles`.
pub(super) fn build_gpu_particles_params(
    params: &Params,
    run: &SourceRun,
    roi: Option<dod::PixelBox>,
) -> Option<gauge_gpu::motion::GpuParticlesData> {
    use gauge_gpu::motion::{GpuParticle, GpuParticlesData, TILE_SIZE};
    const MAX_PARTICLE_TILE_REFS: usize = 4_000_000;

    let (w, h) = roi.map_or(run.picture(), |r| (r.width() as usize, r.height() as usize));
    if w == 0 || h == 0 {
        return None;
    }
    let (ox, oy) = roi.map_or((0.0f32, 0.0f32), |r| (r.x0 as f32, r.y0 as f32));
    let emitter = gauge_motion::emitter_for_params(params, run);
    let splats = emitter.alive_splats(run.at);
    if splats.is_empty() {
        return Some(GpuParticlesData {
            width: w as u32,
            height: h as u32,
            particles: Vec::new(),
            tile_offsets: Vec::new(),
            tile_refs: Vec::new(),
        });
    }

    let tiles_x = w.div_ceil(TILE_SIZE);
    let tiles_y = h.div_ceil(TILE_SIZE);
    let tile_count = tiles_x * tiles_y;
    let mut counts = vec![0u32; tile_count];
    let mut particles: Vec<GpuParticle> = Vec::with_capacity(splats.len());
    let mut p_tiles: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(splats.len());
    let mut total_refs = 0usize;

    for (raw_pos_rad, color) in splats {
        let pos_rad = [
            raw_pos_rad[0] - ox,
            raw_pos_rad[1] - oy,
            raw_pos_rad[2],
            raw_pos_rad[3],
        ];
        let reach = pos_rad[2] + 1.0;
        let x_from = (pos_rad[0] - reach).floor().clamp(0.0, w as f32) as usize;
        let x_to = (pos_rad[0] + reach).ceil().clamp(0.0, w as f32) as usize;
        let y_from = (pos_rad[1] - reach).floor().clamp(0.0, h as f32) as usize;
        let y_to = (pos_rad[1] + reach).ceil().clamp(0.0, h as f32) as usize;
        if x_to <= x_from || y_to <= y_from {
            continue;
        }
        let (tx0, tx1) = (x_from / TILE_SIZE, x_to.div_ceil(TILE_SIZE));
        let (ty0, ty1) = (y_from / TILE_SIZE, y_to.div_ceil(TILE_SIZE));
        total_refs = total_refs.checked_add((tx1 - tx0) * (ty1 - ty0))?;
        if total_refs > MAX_PARTICLE_TILE_REFS {
            return None;
        }
        for ty in ty0..ty1 {
            let row = ty * tiles_x;
            for count in &mut counts[row + tx0..row + tx1] {
                *count += 1;
            }
        }
        particles.push(GpuParticle { pos_rad, color });
        p_tiles.push((tx0, tx1, ty0, ty1));
    }

    if particles.is_empty() {
        return Some(GpuParticlesData {
            width: w as u32,
            height: h as u32,
            particles,
            tile_offsets: Vec::new(),
            tile_refs: Vec::new(),
        });
    }

    let mut tile_offsets = vec![0u32; tile_count + 1];
    let mut cursor = 0u32;
    for (tile, &count) in counts.iter().enumerate() {
        tile_offsets[tile] = cursor;
        cursor += count;
    }
    tile_offsets[tile_count] = cursor;
    let mut tile_refs = vec![0u32; cursor as usize];
    let mut write = tile_offsets[..tile_count].to_vec();
    for (p_idx, &(tx0, tx1, ty0, ty1)) in p_tiles.iter().enumerate() {
        for ty in ty0..ty1 {
            let row = ty * tiles_x;
            for slot in &mut write[row + tx0..row + tx1] {
                tile_refs[*slot as usize] = p_idx as u32;
                *slot += 1;
            }
        }
    }

    Some(GpuParticlesData {
        width: w as u32,
        height: h as u32,
        particles,
        tile_offsets,
        tile_refs,
    })
}
