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
            self.scene_radiance_images(at, scale.clamp(1.0 / 16.0, 1.0), &[LightPart::All], 0);
        linear_frame(drawn.remove(0))
    }

    /// See [`Compositor::scene_radiance_reference`](crate::Compositor::scene_radiance_reference).
    pub fn scene_radiance_reference(
        &self,
        at: Time,
        scale: f64,
        quality: crate::ReferenceQuality,
    ) -> crate::LinearFrame {
        let _done = DoneWith(self, at);
        let scale = scale.clamp(1.0 / 16.0, 1.0);
        let across = quality.across.max(1);
        let plan = &self.sequences[0];
        let (w, h) = output_size(plan.width, plan.height, scale);
        let mut drawn = self.scene_radiance_images(
            at,
            scale * f64::from(across),
            &[LightPart::All],
            quality.paths.max(1),
        );
        averaged(&linear_frame(drawn.remove(0)), (w, h))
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
            LightPart::Albedo,
            LightPart::Finish,
            LightPart::Glow,
        ];
        let drawn = self.scene_radiance_images(at, scale.clamp(1.0 / 16.0, 1.0), &parts, 0);
        let mut drawn = drawn.into_iter().map(linear_frame);
        let direct = drawn.next().expect("a picture for each part");
        let mut rgb = || drawn.next().expect("a picture for each part").rgb;
        crate::RadianceParts {
            direct,
            indirect_diffuse: rgb(),
            indirect_specular: rgb(),
            volume: rgb(),
            subsurface: rgb(),
            albedo: rgb(),
            pbr: material_seen(&rgb(), &rgb()),
        }
    }

    /// See [`Compositor::has_indirect_light`](crate::Compositor::has_indirect_light).
    pub fn has_indirect_light(&self) -> bool {
        let plan = &self.sequences[0];
        let legacy = plan
            .tracks
            .iter()
            .flat_map(|track| &track.shown)
            .any(|shown| indirect::asked_of(&shown.plan.clip));
        if legacy {
            return true;
        }
        plan.env_cache.as_ref().is_some_and(|env_arc| {
            let cache = env_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.spec().has_indirect_transport()
        })
    }

    /// The program's meshes at `at`, at `scale` of its canvas, as lit, transparent where none
    /// is: the meshes [`Drawing::mesh_aovs`] sees, each whole (no transition, fade, mask or ink)
    /// and nearest first by the pixel, lit and shadowed by the whole scene, with nothing else
    /// drawn (no flat clip, title, solid or adjustment, in depth or not), no effect beyond a
    /// mesh's surface, no camera effect and no caption.
    ///
    /// One picture for each of `parts`, the light of that part, or what the surfaces are: those of
    /// every part that is light, but the whole, add up to it. Light by way of other surfaces is
    /// gathered as [`Drawing::scene`] says of `paths`.
    pub(super) fn scene_radiance_images(
        &self,
        at: Time,
        scale: f64,
        parts: &[LightPart],
        paths: u32,
    ) -> Vec<Image> {
        let _memo = CpuNestedMemoGuard::enter();
        let plan = &self.sequences[0];
        let (w, h) = output_size(plan.width, plan.height, scale);
        let has_track_meshes = plan
            .tracks
            .iter()
            .filter(|track| track.shows)
            .flat_map(|track| &track.shown)
            .any(|shown| {
                shown.shows(at) && shown.plan.three_d && matches!(shown.plan.source, Source::Mesh)
            });
        if !has_track_meshes
            && (plan.env_cache.is_some() || !plan.visual_meshes.is_empty())
            && let Some(world_images) = three_d::world_scene::render_world_radiance_images(
                plan,
                at,
                (w, h),
                parts,
                self.gpu(),
            )
        {
            return world_images;
        }
        let tracks = self.in_order(plan, at, scale, None);
        // Lit by the whole scene, whatever of it is drawn.
        let mut scene =
            in_depth(&tracks, at).then(|| self.scene(plan, &tracks, at, scale, (w, h), paths));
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

/// [`crate::RadianceParts::pbr`] of the pictures of [`LightPart::Finish`] and [`LightPart::Glow`]:
/// the mean over what a pixel sees of surfaces, however much of it that is and whatever smoke is
/// before it.
fn material_seen(finish: &[f32], glow: &[f32]) -> Vec<f32> {
    let (finish, glow) = (finish.as_chunks::<3>().0, glow.as_chunks::<3>().0);
    let seen = finish.iter().zip(glow);
    seen.flat_map(|([rough, metallic, seen], [open, given, _])| {
        [rough, metallic, open, given].map(|sum| match *seen > 0.0 {
            true => sum / seen,
            false => f32::NAN,
        })
    })
    .collect()
}

/// `image` in the linear numbers it is drawn in.
fn linear_frame(image: Image) -> crate::LinearFrame {
    let linear = match image.encoding {
        gauge_draw::ColorEncoding::SrgbEncoded => image.to_linear(),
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

/// `fine` on `size` pixels, each the mean of what of `fine` it covers.
fn averaged(fine: &crate::LinearFrame, (w, h): (usize, usize)) -> crate::LinearFrame {
    let (fine_w, fine_h) = (fine.width as usize, fine.height as usize);
    // The fine pixels a pixel covers, and how much of each: whole but where rounding the canvas to
    // whole pixels sized the two unalike.
    let covers = |at: usize, of: usize, fine: usize| {
        let wide = fine as f64 / of as f64;
        let (from, to) = (at as f64 * wide, (at + 1) as f64 * wide);
        (from.floor() as usize..(to.ceil() as usize).min(fine)).map(move |fine| {
            let share = (fine as f64 + 1.0).min(to) - (fine as f64).max(from);
            (fine, share / wide)
        })
    };
    let pixels: Vec<[f32; 4]> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| {
            let mut sum = [0.0f64; 4];
            for (row, down) in covers(y, h, fine_h) {
                for (column, across) in covers(x, w, fine_w) {
                    let (at, share) = (row * fine_w + column, down * across);
                    for c in 0..3 {
                        sum[c] += share * f64::from(fine.rgb[at * 3 + c]);
                    }
                    sum[3] += share * f64::from(fine.alpha[at]);
                }
            }
            sum.map(|value| value as f32)
        })
        .collect();
    crate::LinearFrame {
        width: w as u32,
        height: h as u32,
        rgb: pixels.iter().flat_map(|p| [p[0], p[1], p[2]]).collect(),
        alpha: pixels.iter().map(|p| p[3]).collect(),
    }
}
