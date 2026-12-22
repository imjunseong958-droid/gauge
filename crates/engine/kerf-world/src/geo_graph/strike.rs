//! The sound of geometry struck as one solid body.

use kerf_audio::foley::{FoleyEvent, ModalMaterial, ModalMode};
use kerf_geom::bvh::try_unit3;
use kerf_geom::geo::GeoTable;
use kerf_model::time::FLICKS_PER_SECOND;
use kerf_model::Time;
use kerf_sim::{ElasticSolid, SolidModes};
use serde::Deserialize;

/// What a solid body is made of: a named material, any of whose constants may be replaced.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct SolidMaterial {
    pub name: ModalMaterial,
    /// kg/m³.
    #[serde(default)]
    pub density: Option<f64>,
    /// Young's modulus, Pa.
    #[serde(default)]
    pub young: Option<f64>,
    #[serde(default)]
    pub poisson: Option<f64>,
    /// Loss factor `η`: a mode at `ω` dies away as `exp(-η ω t / 2)`.
    #[serde(default)]
    pub loss: Option<f64>,
}

impl SolidMaterial {
    /// Handbook values for the body itself: concrete, steel, oak (its mean over grain directions),
    /// soda-lime glass, porcelain. Loss is what a held or resting piece shows, not a hung one.
    fn elastic(&self) -> ElasticSolid {
        let (density, young, poisson, loss) = match self.name {
            ModalMaterial::Concrete => (2400.0, 30e9, 0.20, 1.2e-2),
            ModalMaterial::Metal => (7850.0, 200e9, 0.29, 1.0e-3),
            ModalMaterial::Wood => (700.0, 6e9, 0.35, 2.0e-2),
            ModalMaterial::Glass => (2500.0, 70e9, 0.22, 2.0e-3),
            ModalMaterial::Ceramic => (2400.0, 70e9, 0.20, 3.0e-3),
        };
        ElasticSolid {
            density: self.density.unwrap_or(density),
            young: self.young.unwrap_or(young),
            poisson: self.poisson.unwrap_or(poisson),
            loss: self.loss.unwrap_or(loss),
        }
    }
}

/// One blow on a solid body.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct SolidStrike {
    /// Where, in metres; the nearest point of the surface is struck.
    pub point: [f64; 3],
    /// Which way the blow pushes; straight into the surface when not given.
    #[serde(default)]
    pub direction: Option<[f64; 3]>,
    #[serde(default)]
    pub time_sec: f64,
    /// N·s.
    #[serde(default = "one")]
    pub impulse: f64,
    /// How long the two bodies touch: about 0.1 ms for metal on metal, 1 ms and more for felt.
    #[serde(default = "a_hard_touch")]
    pub contact_ms: f64,
}

fn one() -> f64 {
    1.0
}

fn a_hard_touch() -> f64 {
    0.2
}

/// The sound of each of `strikes` on the solid body inside a closed mesh in metres, from the
/// body's own modes.
pub fn strike_solid(
    mesh: &GeoTable,
    material: &SolidMaterial,
    strikes: &[SolidStrike],
) -> Result<Vec<FoleyEvent>, String> {
    let extent = mesh
        .positions
        .iter()
        .flatten()
        .fold(0.0f64, |m, x| m.max(x.abs()));
    let mesh = mesh.weld_points(1e-9 * extent).map_err(|e| e.to_string())?;
    let report = mesh.manifold_report();
    if !report.watertight {
        return Err("the mesh is not closed, so there is no solid body to strike".into());
    }
    let triangles = mesh.triangulate_point_indices();
    let bodies = separate_bodies(mesh.positions.len(), &triangles);
    if bodies > 1 {
        return Err(format!(
            "the mesh holds {bodies} separate surfaces; strike one body at a time"
        ));
    }
    let modes = SolidModes::of_mesh(&mesh.positions, &triangles, material.elastic(), 20_000.0)?;
    if modes.frequencies_hz().is_empty() {
        return Err("the body is so small and stiff that it rings above what can be heard".into());
    }
    strikes
        .iter()
        .map(|hit| {
            let sizes = [hit.time_sec, hit.impulse, hit.contact_ms];
            if sizes.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err("a strike's time, impulse and contact cannot be negative".into());
            }
            let (at, normal) = modes.surface_near(hit.point);
            let push = match hit.direction {
                Some(d) => try_unit3(d).ok_or("a strike's direction has no length")?,
                None => normal.map(|x| -x),
            };
            let struck = modes.strike(at, push, 1e-3 * hit.contact_ms);
            // The loudness follows the impulse, as every other event's does; the modes say only
            // how it is shared out.
            let whole = struck.iter().map(|m| m.gain * m.gain).sum::<f64>().sqrt();
            Ok(FoleyEvent::Struck {
                time: Time::from_flicks((hit.time_sec * FLICKS_PER_SECOND as f64).round() as i64),
                impulse: hit.impulse,
                position: at,
                modes: struck
                    .iter()
                    .filter(|m| m.freq_hz >= 20.0 && m.gain > 1e-4 * whole)
                    .map(|m| ModalMode {
                        freq_hz: m.freq_hz,
                        decay_rate: m.decay_rate,
                        gain: m.gain / whole,
                    })
                    .collect(),
                pitch_scale: 1.0,
            })
        })
        .collect()
}

/// How many surfaces share no point with one another.
fn separate_bodies(points: usize, triangles: &[[u32; 3]]) -> usize {
    fn root(up: &mut [usize], mut i: usize) -> usize {
        while up[i] != i {
            up[i] = up[up[i]];
            i = up[i];
        }
        i
    }
    let mut up: Vec<usize> = (0..points).collect();
    for t in triangles {
        let [a, b, c] = t.map(|i| root(&mut up, i as usize));
        up[b] = a;
        up[c] = a;
    }
    let mut roots: Vec<usize> = triangles
        .iter()
        .map(|t| root(&mut up, t[0] as usize))
        .collect();
    roots.sort_unstable();
    roots.dedup();
    roots.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_struck_solid_sounds_like_its_shape_and_its_material() {
        let bar = |scale: f64| {
            kerf_geom::sop::seed_box([0.2 * scale, 0.01 * scale, 0.03 * scale], [1, 1, 1]).unwrap()
        };
        let of = |name| SolidMaterial {
            name,
            density: None,
            young: None,
            poisson: None,
            loss: None,
        };
        let hit = SolidStrike {
            point: [0.0, 1.0, 0.0],
            direction: None,
            time_sec: 0.25,
            impulse: 2.0,
            contact_ms: 0.1,
        };
        let modes = |scale: f64, name| {
            let events = strike_solid(&bar(scale), &of(name), &[hit]).unwrap();
            let [FoleyEvent::Struck { modes, time, .. }] = &events[..] else {
                panic!("{events:?}");
            };
            assert_eq!(time.flicks(), FLICKS_PER_SECOND / 4);
            modes.clone()
        };
        let steel = modes(1.0, ModalMaterial::Metal);
        // Beam theory for a free bar, which a bar this thick rings a little under.
        let beam = 4.730_04f64.powi(2) * 0.01 / 12f64.sqrt() * (200e9f64 / 7850.0).sqrt()
            / (std::f64::consts::TAU * 0.04);
        assert!(
            (steel[0].freq_hz / beam - 1.0).abs() < 0.015,
            "{steel:?} {beam}"
        );
        // Twice the size sounds an octave lower; wood lies lower still and dies sooner.
        let large = modes(2.0, ModalMaterial::Metal);
        assert!((large[0].freq_hz * 2.0 / steel[0].freq_hz - 1.0).abs() < 1e-6);
        let wood = modes(1.0, ModalMaterial::Wood);
        assert!(wood[0].freq_hz < 0.7 * steel[0].freq_hz);
        assert!(wood[0].decay_rate > 5.0 * steel[0].decay_rate);

        let mut apart = bar(1.0);
        apart.positions.iter_mut().for_each(|p| p[0] += 1.0);
        let two = kerf_geom::sop::merge(&[&bar(1.0), &apart]).unwrap();
        assert!(strike_solid(&two, &of(ModalMaterial::Metal), &[hit]).is_err());
        let sheet = kerf_geom::sop::seed_grid(1.0, 1.0, 2, 2).unwrap();
        assert!(strike_solid(&sheet, &of(ModalMaterial::Metal), &[hit]).is_err());
    }
}
