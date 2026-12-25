//! The light the surfaces of a projected mesh send one another, and the lights that made what was
//! filmed of them.
//!
//! What a matt surface sends on is what was filmed of it, so the light between surfaces is
//! gathered from the footage itself, by the engine's radiance cascades, and needs no albedo and no
//! equilibrium (Yu et al. 1999). What is left is `filmed = albedo (ambient open + key lit +
//! between)`. The last term is known in the footage's own unit, and that says how much of the
//! picture is light and how much albedo, which filmed light alone never does. Every smooth surface
//! has a mean albedo of its own, so that only how light changes along a surface tells of the
//! lights, and a red wall is not taken for red light.

use gauge_geom::bvh::{try_unit3, TriangleBvh};
use rayon::prelude::*;

use super::super::math::{cross3, dot3, sub3};
use super::super::{ProjectionMeshRef, ProjectionResult};
use super::ShadowAlbedoConfig;
use crate::transport::{
    DirectLightEnv, GiSceneRef, SceneLighting, SplitRadianceCascades3D, SurfaceMaterial,
};

/// Cells the longest way across a mesh is divided into for the probes of its light.
const CELLS_ACROSS: f64 = 48.0;
/// Texels the lights are found by, and the ways light is looked for along from each: too few to
/// take long, and free of the error of the probes, which all the texels are then filled by.
const FOUND_BY: usize = 4096;
const RAYS: usize = 256;
/// Texels the way of the key light is looked for by, ways tried over all, and rounds nearer.
const LOOKED_AT: usize = 1024;
const WAYS: usize = 384;
const NEARER: usize = 5;
/// The least share of what the lights leave unexplained that the light between surfaces must
/// explain for its unit to be believed.
const BELIEVED: f64 = 0.25;
/// The cosine between two faces that meet, above which they are one surface.
const SMOOTH: f64 = 0.8;
/// Times the light of what was not filmed is made up from what was found.
const ROUNDS: usize = 3;

/// A texel's place on the mesh.
#[derive(Clone, Copy)]
pub(super) struct Place {
    at: [f64; 3],
    faces: [f64; 3],
    /// Which way its triangle faces, where it has one.
    flat: Option<[f64; 3]>,
    triangle: u32,
}

impl Place {
    /// `None` where no triangle owns the texel or it faces no way.
    pub fn of(
        mesh: ProjectionMeshRef<'_>,
        normals: &[[f64; 3]],
        triangle: u32,
        corners: [f32; 3],
    ) -> Option<Self> {
        let of = mesh.triangles.get(triangle as usize)?;
        let share = corners.map(f64::from);
        let mean = |values: &[[f64; 3]]| {
            [0, 1, 2].map(|axis| {
                (0..3)
                    .map(|corner| share[corner] * values[of[corner] as usize][axis])
                    .sum::<f64>()
            })
        };
        let [a, b, c] = of.map(|corner| mesh.positions[corner as usize]);
        let flat = try_unit3(cross3(sub3(b, a), sub3(c, a)));
        Some(Self {
            at: mean(mesh.positions),
            faces: try_unit3(mean(normals)).or(flat)?,
            flat,
            triangle,
        })
    }

    /// How much of a key light toward `key` gets there, and that by the cosine it falls at.
    pub fn lit(
        &self,
        bvh: &TriangleBvh,
        key: [f64; 3],
        rays: usize,
        config: &ShadowAlbedoConfig,
    ) -> (f64, f64) {
        let turned = |way: [f64; 3], turn: bool| if turn { way.map(|v| -v) } else { way };
        let falls = dot3(self.faces, key);
        let faces = turned(self.faces, config.double_sided && falls < 0.0);
        let cosine = if config.double_sided {
            falls.abs()
        } else {
            falls.max(0.0)
        };
        if cosine <= 1e-8 {
            return (0.0, 0.0);
        }
        let out = self.flat.unwrap_or(faces);
        let toward = if config.double_sided { key } else { faces };
        let seen = bvh.cone_visibility_ignoring(
            self.at,
            turned(out, dot3(out, toward) < 0.0),
            faces,
            key,
            config.light_angular_radius_deg.to_radians(),
            rays,
            config.shadow_bias,
            Some(self.triangle),
        );
        (seen, seen * cosine)
    }
}

impl Place {
    /// The light of `lighting` that comes here, looked for along `rays` ways spread by the cosine
    /// to the way it faces: truer than the probes, and slower.
    fn comes(&self, bvh: &TriangleBvh, lighting: &dyn SceneLighting, rays: usize) -> [f32; 3] {
        let from = [0, 1, 2].map(|c| self.at[c] + 2e-4 * self.faces[c]);
        let (mut sum, mut looked) = ([0.0f32; 3], 0.0f32);
        for off in ways(rays) {
            let Some(way) = try_unit3([0, 1, 2].map(|c| self.faces[c] + off[c])) else {
                continue;
            };
            let light = match bvh.first_hit(from, way, 1e-4, 1e5) {
                Some(hit) => {
                    let at = [0, 1, 2].map(|c| from[c] + hit.t * way[c]);
                    lighting.leaving(hit.tri_index, at, way, way)
                }
                None => lighting.afar(way),
            };
            (0..3).for_each(|c| sum[c] += light[c]);
            looked += 1.0;
        }
        sum.map(|light| light / looked.max(1.0))
    }
}

/// What every texel of an atlas sends on.
struct Sending<'a> {
    mesh: ProjectionMeshRef<'a>,
    size: [usize; 2],
    places: &'a [Option<Place>],
    texels: &'a [[f32; 3]],
    /// By triangle, where the texel at a place is another's.
    means: Vec<[f32; 3]>,
}

impl<'a> Sending<'a> {
    fn new(
        mesh: ProjectionMeshRef<'a>,
        size: [usize; 2],
        places: &'a [Option<Place>],
        texels: &'a [[f32; 3]],
    ) -> Self {
        let mut sums = vec![[0.0f64; 4]; mesh.triangles.len() + 1];
        for (place, sent) in places.iter().zip(texels) {
            let Some(place) = place else { continue };
            for sum in [place.triangle as usize, mesh.triangles.len()] {
                (0..3).for_each(|c| sums[sum][c] += f64::from(sent[c]));
                sums[sum][3] += 1.0;
            }
        }
        let all = sums[mesh.triangles.len()];
        let mean = |sum: &[f64; 4]| {
            let sum = if sum[3] > 0.0 { sum } else { &all };
            [0, 1, 2].map(|c| (sum[c] / sum[3].max(1.0)) as f32)
        };
        Self {
            mesh,
            size,
            places,
            texels,
            means: sums.iter().map(mean).collect(),
        }
    }
}

impl SceneLighting for Sending<'_> {
    fn leaving(&self, tri: u32, p: [f64; 3], _: [f64; 3], _: [f64; 3]) -> [f32; 3] {
        let of = self.mesh.triangles[tri as usize];
        let [a, b, c] = of.map(|corner| self.mesh.positions[corner as usize]);
        let (u, v, to) = (sub3(b, a), sub3(c, a), sub3(p, a));
        let across = cross3(u, v);
        let area = dot3(across, across).max(1e-300);
        let share = [
            dot3(cross3(to, v), across) / area,
            dot3(cross3(u, to), across) / area,
        ];
        let share = [1.0 - share[0] - share[1], share[0], share[1]];
        let texel = [0, 1].map(|axis| {
            let at: f64 = (0..3)
                .map(|k| share[k] * f64::from(self.mesh.uvs[of[k] as usize][axis]))
                .sum();
            let side = self.size[axis] as f64;
            (at * side).floor().clamp(0.0, side - 1.0) as usize
        });
        let index = texel[1] * self.size[0] + texel[0];
        match &self.places[index] {
            Some(place) if place.triangle == tri => self.texels[index],
            _ => self.means[tri as usize],
        }
    }

    fn afar(&self, _: [f64; 3]) -> [f32; 3] {
        [0.0; 3]
    }

    fn all_around(&self, _: [f64; 3]) -> [f32; 3] {
        [0.0; 3]
    }
}

/// Surfaces that send nothing under a sky of 1 all around.
struct Sky;

impl SceneLighting for Sky {
    fn leaving(&self, _: u32, _: [f64; 3], _: [f64; 3], _: [f64; 3]) -> [f32; 3] {
        [0.0; 3]
    }

    fn afar(&self, _: [f64; 3]) -> [f32; 3] {
        [1.0; 3]
    }

    fn all_around(&self, _: [f64; 3]) -> [f32; 3] {
        [1.0; 3]
    }
}

/// A mesh light is gathered on.
pub(super) struct Mesh<'a> {
    pub bvh: &'a TriangleBvh,
    pub of: ProjectionMeshRef<'a>,
    pub places: &'a [Option<Place>],
    /// Which way each triangle faces, and what it sends on of light that is not filmed: nothing,
    /// as what was filmed has it all.
    faces: Vec<[f64; 3]>,
    black: Vec<SurfaceMaterial>,
    cell: f64,
}

impl<'a> Mesh<'a> {
    pub fn new(
        bvh: &'a TriangleBvh,
        of: ProjectionMeshRef<'a>,
        places: &'a [Option<Place>],
    ) -> Self {
        let faces = of.triangles.iter().map(|corners| {
            let [a, b, c] = corners.map(|corner| of.positions[corner as usize]);
            try_unit3(cross3(sub3(b, a), sub3(c, a))).unwrap_or([0.0, 1.0, 0.0])
        });
        let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for at in of.positions {
            for axis in 0..3 {
                low[axis] = low[axis].min(at[axis]);
                high[axis] = high[axis].max(at[axis]);
            }
        }
        let across = sub3(high, low);
        Self {
            bvh,
            of,
            places,
            faces: faces.collect(),
            black: vec![SurfaceMaterial::from_albedo([0.0; 3]); of.triangles.len()],
            cell: dot3(across, across).sqrt() / CELLS_ACROSS,
        }
    }

    fn scene(&'a self, lighting: &'a dyn SceneLighting) -> GiSceneRef<'a> {
        GiSceneRef {
            bvh: self.bvh,
            tri_normals: &self.faces,
            tri_materials: &self.black,
            ground_y: f64::NEG_INFINITY,
            light_env: DirectLightEnv::from_key_and_ambient([0.0, 1.0, 0.0], [0.0; 3], [0.0; 3]),
            enable_shadows: false,
            lighting: Some(lighting),
        }
    }

    /// The light of `lighting` that comes to every texel, over all it faces.
    fn gathered(&self, lighting: &dyn SceneLighting) -> Vec<[f32; 3]> {
        let seen: Vec<_> = self
            .places
            .iter()
            .flatten()
            .map(|p| (p.at, p.faces))
            .collect();
        let scene = self.scene(lighting);
        let probes =
            SplitRadianceCascades3D::build_with_geode_dsa(&scene, &seen, self.cell, 1, false, None);
        let at = |place: &Option<Place>| {
            place.map_or([0.0; 3], |p| probes.irradiance_in(&scene, p.at, p.faces))
        };
        self.places.par_iter().map(at).collect()
    }
}

/// What a texel is explained by: how open it is, how lit, and what comes to it from surfaces.
#[derive(Clone, Copy)]
struct Seen {
    weight: f64,
    filmed: [f64; 3],
    open: f64,
    between: [f64; 3],
    surface: usize,
}

/// Sums over a surface's texels of the products of how open, how lit, between, 1 and filmed.
type Moments = [[f64; 5]; 5];

/// How far what is filmed is from `ambient` and `key`, each surface at the albedo that fits best.
fn left(surfaces: &[Moments], [ambient, key]: [f64; 2], between: f64) -> f64 {
    let comes = [ambient, key, between];
    let one = |of: &Moments| {
        let filmed: f64 = (0..3).map(|i| comes[i] * of[i][4]).sum();
        let all: f64 = (0..3)
            .flat_map(|i| (0..3).map(move |j| comes[i] * comes[j] * of[i][j]))
            .sum();
        // Without light between surfaces the unit is open, and no albedo is too high.
        let most = if between > 0.0 { 1.0 } else { f64::INFINITY };
        let albedo = if all > 0.0 {
            (filmed / all).clamp(0.0, most)
        } else {
            0.0
        };
        of[4][4] - 2.0 * albedo * filmed + albedo * albedo * all
    };
    // Rounding may take a perfect fit below 0.
    surfaces.iter().map(one).sum::<f64>().max(0.0)
}

/// The lights that `cost` is least at, looked for by factors about `unit` and then ever nearer.
fn least(cost: impl Fn([f64; 2]) -> f64, unit: f64, given: [Option<f64>; 2]) -> ([f64; 2], f64) {
    let tried = |given: Option<f64>| match given {
        Some(light) => vec![light],
        None => std::iter::once(0.0)
            .chain((-6..=8).map(|k| unit * 2f64.powi(k)))
            .collect(),
    };
    let mut best = ([0.0; 2], f64::INFINITY);
    let keys = tried(given[1]);
    for ambient in tried(given[0]) {
        for &key in &keys {
            let of = cost([ambient, key]);
            if of < best.1 {
                best = ([ambient, key], of);
            }
        }
    }
    let mut step = 0.5;
    while step > 1e-3 {
        let from = best;
        for by in (0..9).map(|k| [k / 3 - 1, k % 3 - 1]) {
            let lights = [0, 1].map(|i| match given[i] {
                Some(light) => light,
                None => from.0[i] * 2f64.powf(step * f64::from(by[i])),
            });
            let of = cost(lights);
            if of < best.1 {
                best = (lights, of);
            }
        }
        // Also where nothing is left, so that it ends.
        if best.1 >= from.1 * (1.0 - 1e-9) || best.1 <= 0.0 {
            step *= 0.5;
        }
    }
    best
}

/// The lights by channel where each texel's key light is `lit`, `given` what is known of them.
struct Found {
    /// Ambient and key, by channel.
    lights: [[f64; 2]; 3],
    left: f64,
    absolute: bool,
}

fn found(seen: &[Seen], lit: &[f64], given: [Option<[f64; 3]>; 2]) -> Found {
    let count = seen.iter().map(|s| s.surface + 1).max().unwrap_or(0);
    let channels = [0, 1, 2].map(|c| {
        let mut surfaces: Vec<Moments> = vec![[[0.0; 5]; 5]; count];
        for (seen, &lit) in seen.iter().zip(lit) {
            let of = [seen.open, lit, seen.between[c], 1.0, seen.filmed[c]];
            for i in 0..5 {
                (0..5).for_each(|j| surfaces[seen.surface][i][j] += seen.weight * of[i] * of[j]);
            }
        }
        let mean = |i: usize| {
            let sum = |j: usize| surfaces.iter().map(|of| of[i][j]).sum::<f64>();
            let texels: f64 = surfaces.iter().map(|of| of[3][3]).sum();
            sum(3) / texels.max(1e-300)
        };
        let means = [mean(0), mean(1), mean(2), mean(4)];
        (surfaces, means, given.map(|light| light.map(|l| l[c])))
    });
    let fit = |between: f64| {
        channels.each_ref().map(|(surfaces, means, given)| {
            least(|l| left(surfaces, l, between), means[3].max(1e-9), *given)
        })
    };
    let (with, without) = (fit(1.0), fit(0.0));
    let sum = |fits: &[([f64; 2], f64); 3]| fits.iter().map(|fit| fit.1).sum::<f64>();
    let all: f64 = channels.iter().flat_map(|c| &c.0).map(|of| of[4][4]).sum();
    let absolute = given.iter().any(Option::is_some)
        || (sum(&with) <= (1.0 - BELIEVED) * sum(&without) && sum(&without) > 1e-9 * all);
    if absolute {
        return Found {
            left: sum(&with),
            lights: with.map(|fit| fit.0),
            absolute,
        };
    }
    // As much light then comes to the surfaces as white would send on, 1 on the mean.
    let fits = channels.each_ref().map(|(surfaces, means, _)| {
        let rest = (1.0 - means[2]).max(0.1);
        let lights = |share: f64| {
            let of = |share: f64, mean: f64| {
                if mean > 1e-9 {
                    share * rest / mean
                } else {
                    0.0
                }
            };
            [of(1.0 - share, means[0]), of(share, means[1])]
        };
        let cost = |share: f64| left(surfaces, lights(share), 1.0);
        let (mut best, mut step) = ((0.0, cost(0.0)), 1.0 / 16.0);
        for k in 1..=16 {
            let share = f64::from(k) * step;
            best = if cost(share) < best.1 {
                (share, cost(share))
            } else {
                best
            };
        }
        while step > 1e-4 {
            step *= 0.5;
            for share in [best.0 - step, best.0 + step] {
                if (0.0..=1.0).contains(&share) && cost(share) < best.1 {
                    best = (share, cost(share));
                }
            }
        }
        (lights(best.0), best.1)
    });
    Found {
        left: sum(&fits),
        lights: fits.map(|fit| fit.0),
        absolute,
    }
}

/// Which smooth surface each triangle is of: those that share an edge and nearly face one way.
fn surfaces(mesh: ProjectionMeshRef<'_>, faces: &[[f64; 3]]) -> Vec<usize> {
    let mut of: Vec<usize> = (0..mesh.triangles.len()).collect();
    fn first(of: &mut [usize], mut at: usize) -> usize {
        while of[at] != at {
            of[at] = of[of[at]];
            at = of[at];
        }
        at
    }
    let mut edges = std::collections::HashMap::new();
    for (triangle, corners) in mesh.triangles.iter().enumerate() {
        let places = corners.map(|c| mesh.positions[c as usize].map(|v| (v + 0.0).to_bits()));
        for k in 0..3 {
            let (a, b) = (places[k], places[(k + 1) % 3]);
            let other = *edges.entry((a.min(b), a.max(b))).or_insert(triangle);
            if dot3(faces[triangle], faces[other]) > SMOOTH {
                let (one, two) = (first(&mut of, triangle), first(&mut of, other));
                of[one.max(two)] = one.min(two);
            }
        }
    }
    (0..of.len()).map(|at| first(&mut of, at)).collect()
}

/// `count` ways spread evenly over all.
fn ways(count: usize) -> impl Iterator<Item = [f64; 3]> {
    (0..count).map(move |i| {
        let z = 1.0 - (2 * i + 1) as f64 / count as f64;
        let (sin, cos) = (i as f64 * 2.399_963_229_728_653).sin_cos();
        let r = (1.0 - z * z).sqrt();
        [r * cos, r * sin, z]
    })
}

/// The lights that made what was filmed of a mesh, and what of them comes to each texel.
pub(super) struct Lights {
    pub ambient: [f64; 3],
    pub key: [f64; 3],
    pub toward: [f64; 3],
    /// By texel: how much of the key light gets there, and that by the cosine it falls at.
    pub lit: Vec<(f64, f64)>,
    /// By texel: all the light that comes to it.
    pub comes: Vec<[f64; 3]>,
    /// Whether the light between surfaces told how much of the picture is light.
    pub absolute: bool,
}

impl Mesh<'_> {
    /// `given` is the ambient and the key light where they are known, `toward` the way of the key
    /// light where it is, or else a guess of it.
    pub fn lights(
        &self,
        filmed: &ProjectionResult,
        given: [Option<[f64; 3]>; 2],
        toward: ([f64; 3], bool),
        config: &ShadowAlbedoConfig,
    ) -> Lights {
        let weight = |index: usize| {
            let (precision, off) = (filmed.precision[index], filmed.residual[index]);
            let off = f64::from(off) / 0.08;
            let weight = f64::from(precision) / (1.0 + off * off);
            let sound = filmed.linear_rgb[index].iter().all(|v| v.is_finite());
            let seen = self.places[index].is_some() && filmed.observation_count[index] > 0;
            Some(weight).filter(|w| seen && sound && *w > 0.0 && w.is_finite())
        };
        let known: Vec<(usize, f64)> = (0..self.places.len())
            .filter_map(|index| Some((index, weight(index)?)))
            .collect();
        let size = [filmed.width as usize, filmed.height as usize];
        let few: Vec<(usize, f64)> = known
            .iter()
            .step_by(known.len().div_ceil(FOUND_BY).max(1))
            .copied()
            .collect();
        let straight = |lighting: &dyn SceneLighting| -> Vec<[f64; 3]> {
            let comes = |&(index, _): &(usize, f64)| {
                let light = self.places[index].map(|p| p.comes(self.bvh, lighting, RAYS));
                light.unwrap_or_default().map(f64::from)
            };
            few.par_iter().map(comes).collect()
        };
        let sky = straight(&Sky);
        let open: Vec<f32> = self.gathered(&Sky).iter().map(|sky| sky[0]).collect();
        // What was not filmed is taken to send what was on the mean, until more is known.
        let total: f64 = known.iter().map(|(_, w)| w).sum();
        let mean = [0, 1, 2].map(|c| {
            let sum: f64 = known
                .iter()
                .map(|&(i, w)| w * f64::from(filmed.linear_rgb[i][c].max(0.0)))
                .sum();
            (sum / total.max(1e-300)) as f32
        });
        let mut sends = vec![mean; self.places.len()];
        for &(index, _) in &known {
            sends[index] = filmed.linear_rgb[index].map(|v| v.max(0.0));
        }
        let guessed = known.len() < self.places.iter().flatten().count();

        let lit_from = |key: [f64; 3]| -> Vec<(f64, f64)> {
            let lit = |place: &Option<Place>| {
                place.map_or((0.0, 0.0), |p| {
                    p.lit(self.bvh, key, config.shadow_rays, config)
                })
            };
            self.places.par_iter().map(lit).collect()
        };
        let mut way = toward.0;
        let (mut lit, mut comes) = (Vec::new(), Vec::new());
        let of = surfaces(self.of, &self.faces);
        let mut lights = Found {
            lights: [[0.0; 2]; 3],
            left: 0.0,
            absolute: false,
        };
        for round in 0..if guessed { ROUNDS } else { 1 } {
            let sending = Sending::new(self.of, size, self.places, &sends);
            let between = straight(&sending);
            let seen: Vec<Seen> = (0..few.len())
                .map(|at| Seen {
                    weight: few[at].1,
                    filmed: sends[few[at].0].map(f64::from),
                    open: sky[at][0],
                    between: between[at],
                    surface: self.places[few[at].0].map_or(0, |p| of[p.triangle as usize]),
                })
                .collect();
            let between = self.gathered(&sending);
            if !toward.1 {
                way = self.way_of_key(&few, &seen, given, way, config);
            }
            if round == 0 || !toward.1 {
                lit = lit_from(way);
            }
            let cosines: Vec<f64> = few.iter().map(|&(index, _)| lit[index].1).collect();
            lights = found(&seen, &cosines, given);
            comes = (0..self.places.len())
                .map(|index| {
                    [0, 1, 2].map(|c| {
                        lights.lights[c][0] * f64::from(open[index])
                            + lights.lights[c][1] * lit[index].1
                            + f64::from(between[index][c])
                    })
                })
                .collect();
            let albedo = [0, 1, 2].map(|c| {
                let come: f64 = known.iter().map(|&(i, w)| w * comes[i][c]).sum();
                (f64::from(mean[c]) * total / come.max(1e-300)).min(1.0)
            });
            for (index, sends) in sends.iter_mut().enumerate() {
                if weight(index).is_none() {
                    *sends = [0, 1, 2].map(|c| (albedo[c] * comes[index][c]) as f32);
                }
            }
        }
        Lights {
            ambient: lights.lights.map(|l| l[0]),
            key: lights.lights.map(|l| l[1]),
            toward: way,
            lit,
            comes,
            absolute: lights.absolute,
        }
    }

    /// The way of the key light that explains what was filmed best, whatever its strength.
    fn way_of_key(
        &self,
        known: &[(usize, f64)],
        seen: &[Seen],
        given: [Option<[f64; 3]>; 2],
        guess: [f64; 3],
        config: &ShadowAlbedoConfig,
    ) -> [f64; 3] {
        let every = known.len().div_ceil(LOOKED_AT).max(1);
        let few: Vec<_> = known.iter().step_by(every).collect();
        let seen: Vec<Seen> = seen.iter().step_by(every).copied().collect();
        let left = |way: [f64; 3], rays: usize| {
            let lit: Vec<f64> = few
                .iter()
                .filter_map(|(index, _)| self.places[*index])
                .map(|place| place.lit(self.bvh, way, rays, config).1)
                .collect();
            found(&seen, &lit, given).left
        };
        let best = |ways: Vec<[f64; 3]>, rays: usize| {
            let tried: Vec<_> = ways.into_par_iter().map(|w| (left(w, rays), w)).collect();
            tried.into_iter().min_by(|a, b| a.0.total_cmp(&b.0))
        };
        let all = ways(WAYS).chain([guess]).collect();
        let mut way = best(all, 1).map_or(guess, |(_, way)| way);
        let mut far = (4.0 / WAYS as f64).sqrt();
        let rays = config.shadow_rays.min(8);
        for _ in 0..NEARER {
            let near = ways(24).map(|off| [0, 1, 2].map(|axis| way[axis] + far * off[axis]));
            let near = near.filter_map(try_unit3).chain([way]).collect();
            way = best(near, rays).map_or(way, |(_, way)| way);
            far *= 0.5;
        }
        way
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::{
        compute_vertex_normals, rasterize_uv_owners, separate_shadow_albedo, SheafHarmonization,
    };

    const SIZE: [usize; 2] = [96, 48];
    const AMBIENT: [f64; 3] = [0.5, 0.6, 0.8];
    const KEY: [f64; 3] = [3.0, 2.7, 2.2];

    /// A floor, a red wall, a grey one, and a box: eight sides, each a cell of a 4 by 2 atlas.
    struct Room {
        positions: Vec<[f64; 3]>,
        uvs: Vec<[f32; 2]>,
        triangles: Vec<[u32; 3]>,
    }

    impl Room {
        fn new() -> Self {
            let sides: [([f64; 3], [f64; 3], [f64; 3]); 8] = [
                ([-1.0, 0.0, -1.0], [0.0, 0.0, 2.0], [2.0, 0.0, 0.0]),
                ([-1.0, 0.0, -1.0], [0.0, 1.2, 0.0], [0.0, 0.0, 2.0]),
                ([-1.0, 0.0, -1.0], [2.0, 0.0, 0.0], [0.0, 1.2, 0.0]),
                ([-0.4, 0.5, -0.3], [0.0, 0.0, 0.5], [0.5, 0.0, 0.0]),
                ([-0.4, 0.0, -0.3], [0.0, 0.0, 0.5], [0.0, 0.5, 0.0]),
                ([0.1, 0.0, -0.3], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]),
                ([-0.4, 0.0, -0.3], [0.0, 0.5, 0.0], [0.5, 0.0, 0.0]),
                ([-0.4, 0.0, 0.2], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]),
            ];
            let (mut positions, mut uvs, mut triangles) = (Vec::new(), Vec::new(), Vec::new());
            for (index, (from, u, v)) in sides.into_iter().enumerate() {
                let first = positions.len() as u32;
                for [a, b] in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] {
                    positions.push([0, 1, 2].map(|axis| from[axis] + a * u[axis] + b * v[axis]));
                    let cell = [(index % 4) as f64, (index / 4) as f64];
                    uvs.push([((cell[0] + a) / 4.0) as f32, ((cell[1] + b) / 2.0) as f32]);
                }
                triangles.push([first, first + 1, first + 2]);
                triangles.push([first, first + 2, first + 3]);
            }
            Self {
                positions,
                uvs,
                triangles,
            }
        }

        fn mesh(&self) -> ProjectionMeshRef<'_> {
            ProjectionMeshRef {
                positions: &self.positions,
                normals: None,
                uvs: &self.uvs,
                triangles: &self.triangles,
            }
        }
    }

    fn albedo(triangle: u32, texel: usize) -> [f64; 3] {
        let tiles = (texel % SIZE[0] / 6 + texel / SIZE[0] / 6).is_multiple_of(2);
        match triangle / 2 {
            0 if tiles => [0.62, 0.6, 0.56],
            0 => [0.5, 0.49, 0.46],
            1 => [0.75, 0.2, 0.15],
            2 => [0.6, 0.6, 0.6],
            _ => [0.45, 0.55, 0.7],
        }
    }

    /// The room filmed under the lights, light followed by paths from side to side, and what of
    /// it is its albedo.
    fn filmed(room: &Room, toward: [f64; 3]) -> (ProjectionResult, Vec<[f64; 3]>) {
        let mesh = room.mesh();
        let normals = compute_vertex_normals(&room.positions, &room.triangles);
        let (owners, corners) = rasterize_uv_owners(&room.uvs, &room.triangles, SIZE[0], SIZE[1]);
        let places: Vec<_> = owners
            .iter()
            .zip(&corners)
            .map(|(&triangle, &corners)| Place::of(mesh, &normals, triangle, corners))
            .collect();
        let bvh = TriangleBvh::build(&room.positions, &room.triangles);
        let followed = |lighting: &dyn SceneLighting| -> Vec<[f32; 3]> {
            let comes = |p: &Option<Place>| p.map_or([0.0; 3], |p| p.comes(&bvh, lighting, 400));
            places.par_iter().map(comes).collect()
        };
        let config = ShadowAlbedoConfig::default();
        let open = followed(&Sky);
        let texels = SIZE[0] * SIZE[1];
        let own: Vec<_> = (0..texels).map(|i| albedo(owners[i], i)).collect();
        let first: Vec<[f64; 3]> = (0..texels)
            .map(|i| {
                let lit = places[i].map_or(0.0, |p| p.lit(&bvh, toward, 32, &config).1);
                [0, 1, 2].map(|c| AMBIENT[c] * f64::from(open[i][0]) + KEY[c] * lit)
            })
            .collect();
        let mut sent = vec![[0.0f32; 3]; texels];
        for _ in 0..6 {
            let between = followed(&Sending::new(mesh, SIZE, &places, &sent));
            sent = (0..texels)
                .map(|i| {
                    [0, 1, 2].map(|c| (own[i][c] * (first[i][c] + f64::from(between[i][c]))) as f32)
                })
                .collect();
        }
        (projected(sent), own)
    }

    fn projected(linear_rgb: Vec<[f32; 3]>) -> ProjectionResult {
        let texels = linear_rgb.len();
        ProjectionResult {
            width: SIZE[0] as u32,
            height: SIZE[1] as u32,
            rgb_u8: vec![0; texels * 3],
            linear_rgb,
            filled_rgb_u8: None,
            filled_linear_rgb: None,
            precision: vec![1.0; texels],
            residual: vec![0.0; texels],
            observation_count: vec![1; texels],
            anisotropy: vec![[1.0, 0.0, 1.0]; texels],
            trust_u8: vec![255; texels],
            specular_rgb_u8: None,
            specular_gain: 0.0,
            specular_dir_world: [0.0; 3],
            specular_exponent: 0.0,
            sheaf: SheafHarmonization::identity(1),
            total_mesh_texels: texels,
            observed_texels: texels,
            unobserved_texels: 0,
            observed_ratio: 1.0,
        }
    }

    /// How far `found` is from the albedo on the mean, as it is and at the best unit by channel.
    fn off(found: &[[f32; 3]], own: &[[f64; 3]], of: impl Fn(usize) -> bool) -> [f64; 2] {
        let texels: Vec<usize> = (0..own.len()).filter(|&i| of(i)).collect();
        let shares = [0, 1, 2].map(|c| -> Vec<f64> {
            let share = |&i: &usize| f64::from(found[i][c]) / own[i][c];
            texels.iter().map(share).collect()
        });
        let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
        let by = |unit: &dyn Fn(&[f64]) -> f64| {
            let of = |shares: &Vec<f64>| {
                let unit = unit(shares);
                mean(
                    &shares
                        .iter()
                        .map(|s| (s / unit - 1.0).abs())
                        .collect::<Vec<_>>(),
                )
            };
            mean(&shares.each_ref().map(of))
        };
        [by(&|_| 1.0), by(&mean)]
    }

    fn near(found: [f64; 3], own: [f64; 3], by: f64) -> bool {
        (0..3).all(|c| (found[c] / own[c] - 1.0).abs() < by)
    }

    #[test]
    fn the_light_between_surfaces_tells_the_lights_and_the_albedo() {
        let room = Room::new();
        let toward = try_unit3([0.5, 0.8, 0.45]).unwrap();
        let (mut filmed, own) = filmed(&room, toward);
        let known = ShadowAlbedoConfig {
            key_to_light_dir: Some(toward),
            interreflections: true,
            ..Default::default()
        };
        let sought = ShadowAlbedoConfig {
            key_to_light_dir: None,
            ..known.clone()
        };
        let mut with = 0.0f64;
        for config in [&known, &sought] {
            let found = separate_shadow_albedo(room.mesh(), &filmed, None, config).unwrap();
            assert!(found.absolute);
            assert!(dot3(found.key_to_light_dir, toward) > 3.0f64.to_radians().cos());
            assert!(
                near(found.estimated_ambient_rgb, AMBIENT, 0.08),
                "{:?}",
                found.estimated_ambient_rgb
            );
            assert!(
                near(found.estimated_key_rgb, KEY, 0.08),
                "{:?}",
                found.estimated_key_rgb
            );
            let off = off(&found.albedo_linear, &own, |_| true);
            assert!(off[0] < 0.04, "{off:?}");
            with = with.max(off[1]);
        }
        // Without it the light of the walls is left in the albedo, whatever the unit.
        let alone = ShadowAlbedoConfig {
            interreflections: false,
            ..known.clone()
        };
        let found = separate_shadow_albedo(room.mesh(), &filmed, None, &alone).unwrap();
        let without = off(&found.albedo_linear, &own, |_| true);
        assert!(
            !found.absolute && without[1] > 3.0 * with,
            "{without:?} {with}"
        );

        // The box was not filmed but for its top.
        for i in own.len() / 2..own.len() {
            filmed.observation_count[i] = 0;
            filmed.linear_rgb[i] = [0.0; 3];
        }
        let found = separate_shadow_albedo(room.mesh(), &filmed, None, &known).unwrap();
        let part = off(&found.albedo_linear, &own, |i| i < own.len() / 2);
        assert!(found.absolute && part[0] < 0.1, "{part:?}");
    }

    #[test]
    fn a_surface_nothing_shines_on_but_the_lights_is_told_in_no_unit() {
        // Only the floor is there, lit all over by the same.
        let mut floor = Room::new();
        floor.triangles.truncate(2);
        let (owners, _) = rasterize_uv_owners(&floor.uvs, &floor.triangles, SIZE[0], SIZE[1]);
        let texel = |i: usize| albedo(owners[i], i);
        let own: Vec<_> = (0..owners.len()).map(texel).collect();
        let flat = projected(
            own.iter()
                .map(|own| own.map(|a| (a * 2.5) as f32))
                .collect(),
        );
        let toward = try_unit3([0.5, 0.8, 0.45]).unwrap();
        let config = ShadowAlbedoConfig {
            key_to_light_dir: Some(toward),
            interreflections: true,
            ..Default::default()
        };
        let found = separate_shadow_albedo(floor.mesh(), &flat, None, &config).unwrap();
        assert!(!found.absolute);
        let off = off(&found.albedo_linear, &own, |i| owners[i] != u32::MAX);
        assert!(off[1] < 0.02, "{off:?}");
    }
}
