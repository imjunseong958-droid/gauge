//! Light parts and indirect lighting descriptors for Layer-P 3D shading and radiance passes.

use super::*;

/// A part of the light of a picture. They add up to it, but for the last three, which are no light:
/// they say what its surfaces are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::draw) enum LightPart {
    #[default]
    All,
    /// Straight from a light, or given off by the surface.
    Direct,
    IndirectDiffuse,
    IndirectSpecular,
    /// Of smoke and fire.
    Volume,
    /// Spread under the surface it comes out of.
    Subsurface,
    /// How much of the light that comes to a surface it sends on every way.
    Albedo,
    /// How rough and how metallic it is, and 1.
    Finish,
    /// How much of the light all around its own creases let through, the luminance of what it
    /// gives off, and 0.
    Glow,
}

impl LightPart {
    /// Whether light of the part `of` is in it.
    pub fn has(self, of: Self) -> bool {
        self == Self::All || self == of
    }

    /// What a surface of `mat` and `color` is, where this is not light; `unlit` where what it is
    /// drawn as is all its own.
    pub fn of_surface(self, mat: &PartMaterial, color: [f32; 3], unlit: bool) -> Option<[f32; 3]> {
        let metallic = mat.metallic.clamp(0.0, 1.0);
        match self {
            // As a bounce has it: what is unlit sends on nothing that comes to it.
            Self::Albedo if unlit => Some([0.0; 3]),
            Self::Albedo => Some(color.map(|c| c * (1.0 - metallic))),
            Self::Finish => Some([mat.roughness.clamp(0.045, 1.0), metallic, 1.0]),
            Self::Glow => {
                let given = |c: usize| match unlit {
                    true => color[c],
                    false => color[c] * mat.clip_emissive.max(0.0) + mat.emissive_rgb[c].max(0.0),
                };
                let luminance = 0.2126 * given(0) + 0.7152 * given(1) + 0.0722 * given(2);
                Some([mat.occlusion.clamp(0.0, 1.0), luminance, 0.0])
            }
            _ => None,
        }
    }

    /// 1 where light of the part `of` is in it, else 0.
    pub fn share(self, of: Self) -> f32 {
        f32::from(u8::from(self.has(of)))
    }
}

/// How a scene has its indirect light, and which part of its light is drawn.
#[derive(Default)]
pub(in crate::draw) struct Indirect {
    /// From 0, none of it, to 1: how much of the light all around comes by indirect probes.
    pub amount: f32,
    /// How far apart its light asks the probes to be, in frame heights; 0 for default.
    pub finest: f64,
    pub part: LightPart,
}

/// The light at each corner of a mesh after it has spread inside it.
pub(in crate::draw::three_d) struct Spread(Vec<[f32; 3]>);

impl Spread {
    /// The light at a place that is `shares` of each of `corners`.
    pub(super) fn at(&self, corners: [u32; 3], shares: [f64; 3]) -> [f32; 3] {
        let mut sum = [0.0; 3];
        for (corner, share) in corners.iter().zip(shares) {
            for (sum, light) in sum.iter_mut().zip(self.0[*corner as usize]) {
                *sum += light * share as f32;
            }
        }
        sum
    }
}
