//! A clip's, adjustment layer's, or camera's `kernel.fx` effects run on its picture via Gauge's
//! unified programmable kernel engine (`kernel.rs`).

use super::*;

use std::cell::RefCell;

thread_local! {
    static AUX_TRACK_STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// RAII cycle guard preventing recursive `aux=<track>` evaluation (`V1 -> V2 -> V1`).
pub(super) struct AuxTrackGuard {
    active: bool,
}

impl AuxTrackGuard {
    pub(super) fn enter(track_id: &str) -> Option<Self> {
        AUX_TRACK_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            if stack.iter().any(|id| id == track_id) {
                return None;
            }
            stack.push(track_id.to_owned());
            Some(Self { active: true })
        })
    }
}

impl Drop for AuxTrackGuard {
    fn drop(&mut self) {
        if self.active {
            AUX_TRACK_STACK.with(|stack| {
                stack.borrow_mut().pop();
            });
        }
    }
}

impl Drawing {
    /// Render a referenced video track `id` (even when disabled) into a canvas-sized [`Image`]
    /// for `kernel.fx@1 aux=<track>` shaders, returning `None` on missing track or cycle.
    pub(super) fn render_aux_track_cpu(
        &self,
        sequence: &SequencePlan,
        id: &str,
        at: Time,
        scale: f64,
    ) -> Option<Image> {
        let _guard = AuxTrackGuard::enter(id)?;
        let track = sequence
            .tracks
            .iter()
            .find(|track| track.id.as_str() == id)?;
        self.with_pass(Pass::Picture, || {
            let (w, h) = output_size(sequence.width, sequence.height, scale);
            let mut canvas = Image::new(w, h);
            let in_depth = track.shown.iter().any(|shown| shown.plan.three_d);
            let scene = in_depth.then(|| self.scene(sequence, &[track], at, scale, (w, h), 0));
            let moment = Moment {
                at,
                scale,
                scene: scene.as_ref(),
                clears: false,
                radiance: false,
            };
            self.track(&mut canvas, sequence, track, &moment);
            Some(canvas)
        })
    }

    /// Run a clip's effects on its picture at clip time `time`, placed as `placed` says.
    pub(super) fn effects(
        &self,
        picture: &mut Image,
        plan: &ClipPlan,
        time: Time,
        placed: &Placed,
    ) {
        let (audio, onset) = kernel::sequence_audio_at(placed.sequence, placed.at);
        kernel::run_effects_cpu(
            picture,
            &plan.effects,
            time,
            placed.scale,
            audio,
            onset,
            (None, None, None, None),
            |track_id| {
                self.render_aux_track_cpu(placed.sequence, track_id, placed.at, placed.scale)
            },
        );
    }

    /// Run a `gen=camera` clip's optical effect stack on the rendered sequence `canvas` with
    /// optional 3D AOV planes (`depth`, `normal`, `velocity`, `ids`) bound to `kernel.fx` stages.
    pub(super) fn camera_effects_cpu(
        &self,
        canvas: &mut Image,
        sequence: &SequencePlan,
        camera: &ClipPlan,
        at: Time,
        scale: f64,
        aovs: kernel::CpuAovs<'_>,
    ) {
        let time = camera.clip.time_at(at);
        let (audio, onset) = kernel::sequence_audio_at(sequence, at);
        kernel::run_effects_cpu(
            canvas,
            &camera.effects,
            time,
            scale,
            audio,
            onset,
            aovs,
            |track_id| self.render_aux_track_cpu(sequence, track_id, at, scale),
        );
    }

    /// An adjustment layer: its effects on the picture beneath it, weighed
    /// against that picture by its opacity, masks, and frame.
    pub(super) fn adjust(
        &self,
        canvas: &mut Image,
        sequence: &SequencePlan,
        plan: &ClipPlan,
        at: Time,
        scale: f64,
    ) {
        let (w, h) = (canvas.w, canvas.h);
        let time = plan.clip.time_at(at);
        let mut adjusted = canvas.clone();
        let placed = Placed {
            sequence,
            at,
            scale,
        };
        self.effects(&mut adjusted, plan, time, &placed);
        let weight = self.adjustment_weight(sequence, plan, at, scale, (w, h));
        weigh_in(canvas, adjusted, &weight, plan.blend);
    }

    /// How much an adjustment layer at sequence time `at` weighs at each pixel of a `w` × `h` canvas
    /// drawn at `scale`: as much as its opacity, masks, and frame cover there.
    fn adjustment_weight(
        &self,
        sequence: &SequencePlan,
        plan: &ClipPlan,
        at: Time,
        scale: f64,
        (w, h): (usize, usize),
    ) -> Vec<f32> {
        let placement = sequence.placement(plan, at).scaled(scale);
        let time = placement.time();
        let size = (f64::from(plan.size.0), f64::from(plan.size.1));
        let mut frame = Image::filled(w, h, [1.0; 4]);
        let masks = mask::prepare(&plan.clip.masks, size, scale, time);
        if let Some(covered) = mask::coverage(&masks, w, h) {
            frame.mul_coverage(&covered);
        }
        let place = placement
            .to_output
            .then_apply(&Affine::scale(1.0 / scale, 1.0 / scale));
        frame = match crop_rect(plan, time, size, scale, (w, h)) {
            Some(crop) => frame.transformed_within(w, h, &place, crop),
            None if identity(&place) => frame,
            None => frame.transformed(w, h, &place),
        };
        let opacity = number(&param(&plan.clip, "opacity").value_at(time)) as f32;
        frame
            .px
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| pixel[3] * opacity)
            .collect()
    }
}

/// Prepare and validate all effects up front (e.g. compiling `kernel.fx` DSL sources).
pub(super) fn files_named(effects: &[Effect]) -> Result<Files> {
    let mut files = Files::new();
    for effect in effects {
        if let Some(code) = domains::effect(effect.fx.as_str()) {
            code.prepare(effect, &mut files)
                .map_err(ComposeError::Invalid)?;
        }
    }
    Ok(files)
}

/// `adjusted`, the picture beneath an adjustment layer with its effects done to it, weighed against
/// that picture on `canvas` by `weight` at each pixel and laid over it with `blend`.
pub(super) fn weigh_in(canvas: &mut Image, mut adjusted: Image, weight: &[f32], blend: Blend) {
    if blend == Blend::Normal {
        for ((pixel, adjusted), weight) in canvas
            .px
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(adjusted.px.as_chunks::<4>().0.iter())
            .zip(weight)
        {
            for k in 0..4 {
                pixel[k] += (adjusted[k] - pixel[k]) * weight;
            }
        }
    } else {
        adjusted.mul_coverage(weight);
        composite(canvas, &adjusted, 1.0, blend);
    }
}

/// Where a clip's effects run: on its picture at sequence time `at`, drawn
/// at `scale` of `sequence`'s canvas.
pub(super) struct Placed<'a> {
    pub(super) sequence: &'a SequencePlan,
    pub(super) at: Time,
    pub(super) scale: f64,
}
