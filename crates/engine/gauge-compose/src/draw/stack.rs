//! CPU rendering entrypoint for Layer-P worlds and Layer-E `OutputGraph` compositions.

use super::*;

mod output_graph;
mod radiance;

impl Drawing {
    /// Sequence `index` at its time `at`, at `scale` of its canvas, transparent where nothing is.
    pub(super) fn draw(&self, index: usize, at: Time, scale: f64) -> Image {
        let plan = &self.sequences[index];
        let (w, h) = output_size(plan.width, plan.height, scale);
        if let Some(graph) = plan.output.as_ref() {
            return self.draw_output_graph(plan, graph, at, scale, (w, h));
        }
        let pass = self.current_pass();
        self.render_default_world_pass(plan, at, (w, h), pass)
            .unwrap_or_else(|| spare::clear(w, h))
    }
}
