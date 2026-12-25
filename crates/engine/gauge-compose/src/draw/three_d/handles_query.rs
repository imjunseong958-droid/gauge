//! Where the joints a mesh clip's `handles` move are, for whoever draws them over the picture.

use super::*;

impl Drawing {
    /// See [`Compositor::mesh_handles`](crate::Compositor::mesh_handles).
    pub fn mesh_handles(&self, id: &str, at: Time) -> Vec<crate::MeshHandle> {
        let Some((sequence, plan)) = self.mesh_plan(id) else {
            return Vec::new();
        };
        let time = plan.clip.time_at(at);
        if time.is_negative() || time >= plan.clip.duration {
            return Vec::new();
        }
        let size = (sequence.width as usize, sequence.height as usize);
        let scene = Scene::at(sequence, at, size);
        mesh::handles(&scene, plan, &sequence.placement(plan, at))
    }
}
