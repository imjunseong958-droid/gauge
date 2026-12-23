//! GEODE 0006 Mori–Zwanzig internal-state (`z_c`) 2-hop passive GENERIC closure state & runtime.

mod mori_zwanzig;

pub(crate) use mori_zwanzig::apply_mori_zwanzig_cpu;

use kerf_sim::accel::SubgridClosureState;
use std::any::Any;

/// Existential per-grid state storing GEODE 0006 Mori–Zwanzig internal memory `z_c`.
#[derive(Clone, Debug, Default)]
pub struct GeodeMzState {
    pub mz_internal: Vec<f32>,
}

impl GeodeMzState {
    pub fn new(mz_len: usize) -> Self {
        Self {
            mz_internal: vec![0.0; mz_len],
        }
    }
}

impl SubgridClosureState for GeodeMzState {
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn reset(&mut self) {
        self.mz_internal.fill(0.0);
    }

    fn total_subgrid_energy(&self) -> f32 {
        0.0
    }

    fn internal_state(&self) -> Option<&[f32]> {
        (!self.mz_internal.is_empty()).then_some(self.mz_internal.as_slice())
    }

    fn internal_state_mut(&mut self) -> Option<&mut [f32]> {
        (!self.mz_internal.is_empty()).then_some(self.mz_internal.as_mut_slice())
    }

    fn clone_box(&self) -> Box<dyn SubgridClosureState> {
        Box::new(self.clone())
    }
}
