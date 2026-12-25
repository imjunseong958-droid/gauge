//! The light a surface gathers, by following paths: what the probes of
//! [`super::SplitRadianceCascades3D`] come near quickly, slowly and without their grid. Every
//! surface is taken as opaque.

use super::{
    add3, dot3, env_brdf_approx, first_met, mul3, normalize_or, sub3, GiSceneRef, SurfaceMaterial,
};

/// How many surfaces a path is followed to at most.
const LONGEST: u32 = 24;
/// How many it is always followed to; past them it ends by chance, the likelier the less it carries.
const SURE: u32 = 3;
/// How far off a surface a path starts, along the way it faces.
const OFF: f64 = 2e-4;

/// About which ways, and by which weights, a surface gathers light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lobe {
    /// As a matt surface: by the cosine to the way it faces.
    Matt,
    /// As a GGX surface of `roughness` does toward `view`.
    Glossy { view: [f64; 3], roughness: f32 },
}

impl GiSceneRef<'_> {
    /// The mean light over `lobe` that a surface at `p` facing `n` gathers from all it sees, by
    /// `paths` paths: from surfaces however often light went between them, and from all around
    /// where nothing is in the way. The same place gives the same light each time.
    pub fn gathered_by_paths(&self, p: [f64; 3], n: [f64; 3], lobe: Lobe, paths: u32) -> [f32; 3] {
        let mut chance = Chance::at(p, n);
        let turn = [chance.next(), chance.next()];
        let from = add3(p, mul3(n, OFF));
        let (mut sum, mut weights) = ([0.0f64; 3], 0.0f64);
        for index in 0..paths.max(1) {
            // The first ways are spread evenly (the R2 sequence), turned anew at each place.
            let even = f64::from(index);
            let u = [
                (turn[0] + even * 0.754_877_666_246_692_7).fract(),
                (turn[1] + even * 0.569_840_290_998_053_2).fract(),
            ];
            let Some((dir, weight)) = toward(n, lobe, u) else {
                continue;
            };
            let light = self.along(from, dir, &mut chance);
            for c in 0..3 {
                sum[c] += weight * f64::from(light[c]);
            }
            weights += weight;
        }
        if weights <= 0.0 {
            return [0.0; 3];
        }
        sum.map(|light| (light / weights) as f32)
    }

    /// One path's guess of the light that comes to `from` out of the way `dir`.
    fn along(&self, mut from: [f64; 3], mut dir: [f64; 3], chance: &mut Chance) -> [f32; 3] {
        let (mut light, mut carried) = ([0.0f32; 3], [1.0f32; 3]);
        for surface in 1..=LONGEST {
            let Some(met) = first_met(self, from, dir, None) else {
                let sky = self.sky(dir);
                return [0, 1, 2].map(|c| light[c] + carried[c] * sky[c]);
            };
            let view = mul3(dir, -1.0);
            let sent = self.direct_light(met.p, met.n, view, &met.mat, met.tri);
            for c in 0..3 {
                light[c] += carried[c] * sent[c];
            }
            let (matt, glossy, glossy_mean) = sends_on(&met.mat, dot3(met.n, view) as f32);
            let (of_matt, of_glossy) = (most(matt), most(glossy));
            if of_matt + of_glossy <= 0.0 {
                break;
            }
            let share = of_glossy / (of_matt + of_glossy);
            let u = [chance.next(), chance.next()];
            let (lobe, albedo, likely) = if (chance.next() as f32) < share {
                let roughness = met.mat.roughness;
                (Lobe::Glossy { view, roughness }, glossy, share)
            } else {
                (Lobe::Matt, matt, 1.0 - share)
            };
            let Some((next, weight)) = toward(met.n, lobe, u) else {
                break;
            };
            let weight = match lobe {
                Lobe::Matt => weight as f32,
                Lobe::Glossy { .. } => weight as f32 / glossy_mean,
            };
            for c in 0..3 {
                carried[c] *= albedo[c] * weight / likely;
            }
            if surface >= SURE {
                let stays = most(carried).min(0.95);
                if (chance.next() as f32) >= stays {
                    break;
                }
                carried = carried.map(|share| share / stays);
            }
            from = add3(met.p, mul3(met.n, OFF));
            dir = next;
        }
        light
    }
}

/// How much of what comes to it a surface seen at the cosine `n_dot_v` sends on, matt and glossy,
/// as the split-sum shading has it, and the glossy lobe's mean weight.
fn sends_on(mat: &SurfaceMaterial, n_dot_v: f32) -> ([f32; 3], [f32; 3], f32) {
    let metallic = mat.metallic.clamp(0.0, 1.0);
    let f0_d = mat.dielectric_f0();
    let f0 = [0, 1, 2].map(|c| f0_d * (1.0 - metallic) + mat.albedo[c] * metallic);
    let [scale, bias] = env_brdf_approx(mat.roughness.clamp(0.04, 1.0), n_dot_v.max(1e-4));
    let mean = (scale + bias).clamp(0.05, 1.0);
    let glossy = f0.map(|f0| {
        let again = 1.0 + f0 * (1.0 - mean) / mean;
        ((f0 * scale + bias) * again).clamp(0.0, 1.0)
    });
    let matt = [0, 1, 2].map(|c| mat.albedo[c] * (1.0 - metallic) * (1.0 - glossy[c]));
    (matt, glossy, mean)
}

/// A way out of a surface facing `n`, picked by `u` as `lobe` weighs them, and what is left of its
/// weight; `None` where it goes into the surface.
fn toward(n: [f64; 3], lobe: Lobe, u: [f64; 2]) -> Option<([f64; 3], f64)> {
    let side = if n[0].abs() < 0.8 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let x = normalize_or(sub3(side, mul3(n, dot3(side, n))), side);
    let y = cross(n, x);
    let out = |way: [f64; 3]| add3(add3(mul3(x, way[0]), mul3(y, way[1])), mul3(n, way[2]));
    let (sin, cos) = (std::f64::consts::TAU * u[1]).sin_cos();
    match lobe {
        Lobe::Matt => {
            let r = u[0].sqrt();
            Some((out([r * cos, r * sin, (1.0 - u[0]).sqrt()]), 1.0))
        }
        Lobe::Glossy { view, roughness } => {
            let alpha = f64::from(roughness.clamp(0.04, 1.0)).powi(2);
            let v = [dot3(view, x), dot3(view, y), dot3(view, n).max(1e-4)];
            let v = normalize_or(v, [0.0, 0.0, 1.0]);
            // The facets `view` sees, by how much of each it sees (Heitz 2018).
            let stretched = normalize_or([alpha * v[0], alpha * v[1], v[2]], [0.0, 0.0, 1.0]);
            let flat = stretched[0].hypot(stretched[1]);
            let t1 = if flat > 1e-9 {
                [-stretched[1] / flat, stretched[0] / flat, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let t2 = cross(stretched, t1);
            let r = u[0].sqrt();
            let (a, b) = (r * cos, r * sin);
            let s = 0.5 * (1.0 + stretched[2]);
            let b = (1.0 - s) * (1.0 - a * a).max(0.0).sqrt() + s * b;
            let up = (1.0 - a * a - b * b).max(0.0).sqrt();
            let facet = add3(add3(mul3(t1, a), mul3(t2, b)), mul3(stretched, up));
            let facet = [alpha * facet[0], alpha * facet[1], facet[2].max(1e-9)];
            let facet = normalize_or(facet, [0.0, 0.0, 1.0]);
            let l = sub3(mul3(facet, 2.0 * dot3(v, facet)), v);
            if l[2] <= 0.0 {
                return None;
            }
            // Of the light along `l`, what other facets do not keep: G2 / G1.
            let a2 = alpha * alpha;
            let shade = |z: f64| (a2 + (1.0 - a2) * z * z).sqrt();
            let (to_v, to_l) = (shade(v[2]), shade(l[2]));
            let weight = l[2] * (v[2] + to_v) / (l[2] * to_v + v[2] * to_l);
            Some((out(l), weight))
        }
    }
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn most(rgb: [f32; 3]) -> f32 {
    rgb.into_iter().fold(0.0, f32::max)
}

/// Numbers from 0 to 1 that look picked by chance, the same ones for the same place
/// (SplitMix64).
struct Chance(u64);

impl Chance {
    fn at(p: [f64; 3], n: [f64; 3]) -> Self {
        let mut chance = Self(0);
        for value in p.into_iter().chain(n) {
            chance.0 ^= value.to_bits();
            chance.step();
        }
        chance
    }

    fn step(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        self.0 ^= z;
        z
    }

    fn next(&mut self) -> f64 {
        (self.step() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::DirectLightEnv;
    use gauge_geom::bvh::TriangleBvh;

    /// A closed box seen from inside, one unit across, whose walls give off `light` and send on
    /// `albedo` of what comes to them.
    struct Glows([f32; 3]);
    impl crate::transport::SceneLighting for Glows {
        fn leaving(&self, _: u32, _: [f64; 3], _: [f64; 3], _: [f64; 3]) -> [f32; 3] {
            self.0
        }
        fn afar(&self, _: [f64; 3]) -> [f32; 3] {
            panic!("a path got out of a closed box")
        }
        fn all_around(&self, _: [f64; 3]) -> [f32; 3] {
            [0.0; 3]
        }
    }

    /// What `ask` makes of the box, its walls of `mat` and lit as `lighting` says.
    fn in_box<T>(
        mat: SurfaceMaterial,
        lighting: &dyn crate::transport::SceneLighting,
        ask: impl FnOnce(&GiSceneRef<'_>) -> T,
    ) -> T {
        let corners: Vec<[f64; 3]> = (0..8)
            .map(|i| [i & 1, (i >> 1) & 1, (i >> 2) & 1].map(|v| f64::from(v) - 0.5))
            .collect();
        let quads = [
            ([0, 4, 5, 1], [0.0, 1.0, 0.0]),
            ([2, 3, 7, 6], [0.0, -1.0, 0.0]),
            ([0, 2, 6, 4], [1.0, 0.0, 0.0]),
            ([1, 5, 7, 3], [-1.0, 0.0, 0.0]),
            ([0, 1, 3, 2], [0.0, 0.0, 1.0]),
            ([4, 6, 7, 5], [0.0, 0.0, -1.0]),
        ];
        let (mut triangles, mut normals) = (Vec::new(), Vec::new());
        for ([a, b, c, d], n) in quads {
            triangles.extend([[a, b, c], [a, c, d]]);
            normals.extend([n; 2]);
        }
        ask(&GiSceneRef {
            bvh: &TriangleBvh::build(&corners, &triangles),
            tri_normals: &normals,
            tri_materials: &vec![mat; normals.len()],
            ground_y: f64::NEG_INFINITY,
            light_env: DirectLightEnv::from_key_and_ambient([0.0, 1.0, 0.0], [0.0; 3], [0.0; 3]),
            enable_shadows: true,
            lighting: Some(lighting),
        })
    }

    fn gathered(mat: SurfaceMaterial, lobe: Lobe) -> f32 {
        in_box(mat, &Glows([0.5; 3]), |scene| {
            scene.gathered_by_paths([0.1, -0.5, 0.05], [0.0, 1.0, 0.0], lobe, 4096)[0]
        })
    }

    /// The floor alone gives off light, the most in its middle.
    struct FloorGlows;
    impl crate::transport::SceneLighting for FloorGlows {
        fn leaving(&self, tri: u32, p: [f64; 3], _: [f64; 3], _: [f64; 3]) -> [f32; 3] {
            let light = 1.0 - 2.0 * (p[0] * p[0] + p[2] * p[2]);
            [if tri < 2 { light as f32 } else { 0.0 }; 3]
        }
        fn afar(&self, _: [f64; 3]) -> [f32; 3] {
            [0.0; 3]
        }
        fn all_around(&self, _: [f64; 3]) -> [f32; 3] {
            [0.0; 3]
        }
    }

    #[test]
    fn the_probes_come_near_the_paths_in_a_closed_box() {
        let mut mat = SurfaceMaterial::from_albedo([0.6; 3]);
        mat.roughness = 1.0;
        let places: Vec<([f64; 3], [f64; 3])> = (0..6 * 400)
            .map(|index| {
                let (side, at) = (index / 400, index % 400);
                let (axis, out) = (side / 2, if side % 2 == 0 { 1.0 } else { -1.0 });
                let (mut p, mut n) = ([0.0; 3], [0.0; 3]);
                p[axis] = -0.5 * out;
                n[axis] = out;
                p[(axis + 1) % 3] = f64::from(at as u32 / 20) / 20.0 - 0.475;
                p[(axis + 2) % 3] = f64::from(at as u32 % 20) / 20.0 - 0.475;
                (p, n)
            })
            .collect();
        in_box(mat, &FloorGlows, |scene| {
            let probes = crate::transport::SplitRadianceCascades3D::build_with_geode_dsa(
                scene, &places, 0.1, 2, true, None,
            );
            let (mut near, mut truth) = (0.0, 0.0);
            for &(p, n) in places.iter().step_by(17) {
                near += probes.irradiance_in(scene, p, n)[0];
                truth += scene.gathered_by_paths(p, n, Lobe::Matt, 256)[0];
            }
            assert!((near / truth - 1.0).abs() < 0.04, "{near} of {truth}");
        });
    }

    #[test]
    fn light_between_walls_adds_up_to_what_it_must() {
        // Walls that give off `e` and send on `a` of what comes hold `e / (1 - a)`.
        let mut mat = SurfaceMaterial::from_albedo([0.6; 3]);
        mat.roughness = 1.0;
        let (matt, glossy, _) = sends_on(&mat, 1.0);
        let least = matt[0] + glossy[0];
        let glossy_lobe = Lobe::Glossy {
            view: normalize_or([0.5, 1.0, 0.0], [0.0, 1.0, 0.0]),
            roughness: 0.4,
        };
        for lobe in [Lobe::Matt, glossy_lobe] {
            let light = gathered(mat, lobe);
            // The surface shades a little brighter seen from the side.
            let (low, high) = (0.5 / (1.0 - least), 0.5 / (1.0 - least - 0.05));
            assert!(
                light > 0.97 * low && light < 1.03 * high,
                "{light}: {low}..{high}"
            );
        }
    }

    #[test]
    fn walls_that_send_nothing_on_give_their_own_light_alone() {
        let mut mat = SurfaceMaterial::from_albedo([0.0; 3]);
        mat.metallic = 1.0;
        mat.roughness = 1.0;
        let light = gathered(mat, Lobe::Matt);
        assert!((light - 0.5).abs() < 0.03, "{light}");
    }

    #[test]
    fn ways_are_picked_as_the_lobe_weighs_them() {
        // The mean cosine of cosine-weighted ways is 2/3; a smooth surface sends back one way.
        let n = normalize_or([0.3, 0.8, -0.2], [0.0, 1.0, 0.0]);
        let mut chance = Chance(7);
        let count = 20_000;
        let mean: f64 = (0..count)
            .map(|_| {
                let (way, _) = toward(n, Lobe::Matt, [chance.next(), chance.next()]).unwrap();
                assert!((dot3(way, way) - 1.0).abs() < 1e-9);
                dot3(way, n)
            })
            .sum::<f64>()
            / f64::from(count);
        assert!((mean - 2.0 / 3.0).abs() < 0.01, "{mean}");
        let view = normalize_or([1.0, 1.0, 0.0], n);
        let mirrored = sub3(mul3(n, 2.0 * dot3(view, n)), view);
        let lobe = Lobe::Glossy {
            view,
            roughness: 0.04,
        };
        for _ in 0..200 {
            let (way, weight) = toward(n, lobe, [chance.next(), chance.next()]).unwrap();
            assert!(dot3(way, mirrored) > 0.99 && weight <= 1.0 + 1e-9);
        }
    }
}
