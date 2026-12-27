//! Shared kernel effect helpers (`AuxTrackGuard`, `files_named`, `weigh_in`) used by Layer-E
//! `OutputGraph` optical ops.

use super::*;
use std::cell::RefCell;

thread_local! {
    static AUX_TRACK_STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// RAII cycle guard preventing recursive `aux=<id>` evaluation (`A -> B -> A`).
pub(super) struct AuxTrackGuard {
    active: bool,
}

impl AuxTrackGuard {
    pub(super) fn enter(id: &str) -> Option<Self> {
        AUX_TRACK_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            if stack.iter().any(|existing| existing == id) {
                return None;
            }
            stack.push(id.to_owned());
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

/// `adjusted`, the picture beneath an optical op with its effects done to it, weighed against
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
