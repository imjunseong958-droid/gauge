//! The light of a scene's meshes as it is, before any display is fitted to it: whole, or in the
//! parts that add up to it.

use super::*;
use output::DoneWith;
use three_d::mesh::indirect::{self, LightPart};

impl Drawing {
    /// See [`Compositor::scene_radiance`](crate::Compositor::scene_radiance).
    pub fn scene_radiance(&self, at: Time, scale: f64) -> crate::LinearFrame {
        let _done = DoneWith(self, at);
        let mut drawn =
            self.scene_radiance_images(at, scale.clamp(1.0 / 16.0, 1.0), &[LightPart::All]);
        linear_frame(drawn.remove(0))
    }

    /// See [`Compositor::scene_radiance_parts`](crate::Compositor::scene_radiance_parts).
    pub fn scene_radiance_parts(&self, at: Time, scale: f64) -> crate::RadianceParts {
        let _done = DoneWith(self, at);
        let parts = [
            LightPart::Direct,
            LightPart::IndirectDiffuse,
            LightPart::IndirectSpecular,
            LightPart::Volume,
            LightPart::Subsurface,
        ];
        let drawn = self.scene_radiance_images(at, scale.clamp(1.0 / 16.0, 1.0), &parts);
        let mut drawn = drawn.into_iter().map(linear_frame);
        let direct = drawn.next().expect("a picture for each part");
        let mut rgb = || drawn.next().expect("a picture for each part").rgb;
        crate::RadianceParts {
            direct,
            indirect_diffuse: rgb(),
            indirect_specular: rgb(),
            volume: rgb(),
            subsurface: rgb(),
        }
    }

    /// See [`Compositor::has_indirect_light`](crate::Compositor::has_indirect_light).
    pub fn has_indirect_light(&self) -> bool {
        let mut shown = self.sequences[0]
            .tracks
            .iter()
            .flat_map(|track| &track.shown);
        shown.any(|shown| indirect::asked_of(&shown.plan.clip))
    }

    /// The program's meshes at `at`, at `scale` of its canvas, as lit, transparent where none
    /// is: the meshes [`Drawing::mesh_aovs`] sees, each whole (no transition, fade, mask or ink)
    /// and nearest first by the pixel, lit and shadowed by the whole scene, with nothing else
    /// drawn (no flat clip, title, solid or adjustment, in depth or not), no effect beyond a
    /// mesh's surface, no camera effect and no caption.
    ///
    /// One picture for each of `parts`, the light of that part: those of every part but the whole
    /// add up to it.
    pub(super) fn scene_radiance_images(
        &self,
        at: Time,
        scale: f64,
        parts: &[LightPart],
    ) -> Vec<Image> {
        let _memo = CpuNestedMemoGuard::enter();
        let plan = &self.sequences[0];
        let (w, h) = output_size(plan.width, plan.height, scale);
        let tracks = self.in_order(plan, at, scale, None);
        // Lit by the whole scene, whatever of it is drawn.
        let mut scene = in_depth(&tracks, at).then(|| self.scene(plan, &tracks, at, scale, (w, h)));
        let mut draw = |part: &LightPart| {
            if let Some(scene) = &mut scene {
                scene.indirect.part = *part;
            }
            let moment = Moment {
                at,
                scale,
                scene: scene.as_ref(),
                clears: false,
                radiance: true,
            };
            // The meshes `mesh_aovs` sees, each whole, by the pixel: the clips in depth that are
            // meshes and show then, on tracks that show, transitions, fades and masks aside.
            let meshes: Vec<three_d::Layer> = plan
                .tracks
                .iter()
                .filter(|track| track.shows)
                .flat_map(|track| &track.shown)
                .filter(|shown| {
                    shown.shows(at)
                        && shown.plan.three_d
                        && matches!(shown.plan.source, Source::Mesh)
                })
                .filter_map(|shown| self.mesh(plan, shown, &moment, (w, h)))
                .collect();
            let mut canvas = spare::clear(w, h);
            three_d::composite_by_depth(&mut canvas, &meshes, false, None);
            canvas
        };
        parts.iter().map(&mut draw).collect()
    }
}

/// `image` in the linear numbers it is drawn in.
fn linear_frame(image: Image) -> crate::LinearFrame {
    let linear = match image.encoding {
        kerf_draw::ColorEncoding::SrgbEncoded => image.to_linear(),
        _ => image,
    };
    let pixels = linear.px.as_chunks::<4>().0;
    let rgb = pixels
        .iter()
        .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
        .collect();
    let alpha = pixels.iter().map(|pixel| pixel[3]).collect();
    let (width, height) = (linear.w as u32, linear.h as u32);
    spare::keep(linear);
    crate::LinearFrame {
        width,
        height,
        rgb,
        alpha,
    }
}
