//! Light that reaches a surface by way of others: bounced between the meshes of a scene
//! ([`Bounce`], asked for by a light of `kind=bounce`), and spread inside one ([`Spread`], a
//! mesh's `subsurface`).
//!
//! Both are solved by `gauge-world` and `gauge-sim`, in frame heights, and read where a surface is
//! shaded ([`Scene::shade_as`]), so that each thing the scene draws takes them alike. What is all
//! around (an ambient, environment or SH light) then reaches a surface only where no mesh is in
//! its way, and through the probes in place of by itself.

use super::*;
use gauge_geom::bvh::TriangleBvh;
use gauge_world::{
    DirectLightEnv, GiSceneRef, Lobe, SceneLighting, SplitRadianceCascades3D, SurfaceMaterial,
};
use std::collections::{HashMap, HashSet};

/// How far apart probes are where the light does not say, in frame heights.
const FINEST: f64 = 0.1;
/// The most cells of probes the picture may see: twice as wide apart while it sees more.
const MOST_CELLS: usize = 6_000;
/// How many pixels apart the places are that say where probes are needed.
const EVERY: usize = 2;
/// How often light is followed from surface to surface before the rest is solved for at once.
const FOLLOWED: u8 = 2;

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

    /// Whether it is light, and not what a surface is.
    pub fn is_light(self) -> bool {
        !matches!(self, Self::Albedo | Self::Finish | Self::Glow)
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
    /// From 0, none of it, to 1: how much of the light all around comes by the probes.
    pub amount: f32,
    /// How far apart its light asks the probes to be, in frame heights; 0 for [`FINEST`].
    pub finest: f64,
    pub part: LightPart,
    /// How many paths gather the light of a place, in place of the probes; 0 for the probes.
    pub paths: u32,
    pub bounce: Option<Bounce>,
}

/// What a run of triangles is made of.
struct Surface {
    clip: Id,
    material: PartMaterial,
    unlit: bool,
}

/// The meshes of a scene as light goes between them, in frame heights.
pub(in crate::draw) struct Bounce {
    height: f64,
    bvh: TriangleBvh,
    normals: Vec<Vector>,
    materials: Vec<SurfaceMaterial>,
    /// Which of `surfaces` each triangle is of, and its color.
    of: Vec<(u32, [f32; 3])>,
    surfaces: Vec<Surface>,
    /// `None` where paths gather the light.
    probes: Option<SplitRadianceCascades3D>,
}

/// A scene as what lights the triangles of a [`Bounce`].
struct Lit<'a> {
    scene: &'a Scene,
    height: f64,
    of: &'a [(u32, [f32; 3])],
    surfaces: &'a [Surface],
}

impl SceneLighting for Lit<'_> {
    fn leaving(&self, tri: u32, p: Vector, n: Vector, view: Vector) -> [f32; 3] {
        let (surface, color) = self.of[tri as usize];
        let surface = &self.surfaces[surface as usize];
        if surface.unlit {
            return color;
        }
        let at = times(p, self.height);
        self.scene.shade_as(
            (LightPart::Direct, true),
            add(at, view),
            &surface.clip,
            (surface.material, color),
            (at, n),
            true,
        )
    }

    fn afar(&self, dir: Vector) -> [f32; 3] {
        self.scene.afar(dir)
    }

    fn all_around(&self, n: Vector) -> [f32; 3] {
        self.scene.all_around(n)
    }
}

/// The triangles of the meshes light goes between, as they are gathered.
#[derive(Default)]
struct Gathered {
    corners: Vec<Vector>,
    /// The way each corner faces.
    facing: Vec<Vector>,
    triangles: Vec<[u32; 3]>,
    normals: Vec<Vector>,
    of: Vec<(u32, [f32; 3])>,
    surfaces: Vec<Surface>,
}

impl Gathered {
    fn take(&mut self, scene: &Scene, plan: &ClipPlan, placement: &Placement) {
        let (mesh, space, points) = at_moment(scene, plan, placement);
        let normals = normals_in_world(&mesh, &space);
        let height = scene.camera.height;
        let clip = &plan.clip.id;
        let clip_material = scene.material(clip);
        let first_surface = self.surfaces.len() as u32;
        self.surfaces.extend(mesh.parts.iter().map(|part| Surface {
            clip: clip.clone(),
            material: part.resolved_material(clip_material),
            unlit: part.is_unlit(clip_material),
        }));
        let painted = super::super::surface::evaluate_mesh_surface(
            scene,
            plan,
            &mesh,
            &points,
            &normals,
            placement.time(),
            None,
        );
        let first = self.corners.len() as u32;
        self.corners
            .extend(points.iter().map(|point| times(*point, 1.0 / height)));
        self.facing.extend(&normals);
        // A triangle is one color to the light it sends on: its picture's, at about its size.
        let sizes: Vec<f32> = (0..mesh.tris().len())
            .map(|triangle| mesh.texels_across(triangle).max(1.0).log2())
            .collect();
        for (index, corners) in mesh.tris().iter().enumerate() {
            let Some(which) = mesh.part_index_of(index) else {
                continue;
            };
            let part = &mesh.parts[which];
            if part.alpha_mode == super::super::gltf::AlphaMode::Blend && part.alpha < 0.5 {
                continue;
            }
            let [a, b, c] = corners.map(|corner| points[corner as usize]);
            let normal = cross(minus(b, a), minus(c, a));
            if dot(normal, normal) <= 0.0 {
                continue;
            }
            let middle = [1.0 / 3.0; 3];
            let color = match painted.as_deref() {
                Some(painted) => {
                    mesh.surface_color(part, index, middle, (0.0, None, &sizes), painted)
                }
                None if part.has_albedo => mesh.own_color(part, index, middle, 0.0, None, &sizes),
                None => part.color,
            };
            // The way its corners face says which of its sides is out.
            let out = corners
                .iter()
                .fold([0.0; 3], |sum, corner| add(sum, normals[*corner as usize]));
            let normal = unit(normal);
            self.normals.push(if dot(normal, out) < 0.0 {
                times(normal, -1.0)
            } else {
                normal
            });
            self.triangles.push(corners.map(|corner| first + corner));
            self.of.push((first_surface + which as u32, color));
        }
    }

    /// The places `scene` sees on a picture of `(w, h)`, and the ways they face.
    fn seen(
        &self,
        scene: &Scene,
        bvh: &TriangleBvh,
        (w, h): (usize, usize),
    ) -> Vec<(Vector, Vector)> {
        let camera = &scene.camera;
        let eye = times(camera.eye, 1.0 / camera.height);
        (0..h.div_ceil(EVERY))
            .into_par_iter()
            .flat_map_iter(|row| (0..w.div_ceil(EVERY)).map(move |column| (column, row)))
            .filter_map(|(column, row)| {
                let across = (column * EVERY) as f64 + 0.5 - camera.center.0;
                let down = (row * EVERY) as f64 + 0.5 - camera.center.1;
                let way = unit(add(
                    times(camera.forward, camera.focal),
                    add(times(camera.right, across), times(camera.down, down)),
                ));
                let hit = bvh.first_hit(eye, way, NEAR, f64::INFINITY)?;
                let corners = self.triangles[hit.tri_index as usize];
                let normal = corners
                    .iter()
                    .zip(hit.bary)
                    .fold([0.0; 3], |sum, (corner, share)| {
                        add(sum, times(self.facing[*corner as usize], share))
                    });
                let normal = unit(normal);
                let toward = if dot(normal, way) > 0.0 { -1.0 } else { 1.0 };
                Some((add(eye, times(way, hit.t)), times(normal, toward)))
            })
            .collect()
    }
}

/// How far apart probes go for `seen`: `finest`, or twice, four times … that, so that
/// [`MOST_CELLS`] hold them.
fn apart(seen: &[(Vector, Vector)], finest: f64) -> f64 {
    let mut cell = finest;
    for _ in 0..16 {
        let cells: HashSet<[i64; 3]> = seen
            .iter()
            .map(|(at, _)| at.map(|value| (value / cell).floor() as i64))
            .collect();
        if cells.len() <= MOST_CELLS {
            break;
        }
        cell *= 2.0;
    }
    cell
}

impl Bounce {
    /// The light that goes between `meshes`, each with where it is, under the lights of `scene`,
    /// whose shadows are ready, for what it sees on a picture of `size`.
    pub fn of<'a>(
        scene: &Scene,
        meshes: impl Iterator<Item = (&'a ClipPlan, Placement)>,
        size: (usize, usize),
    ) -> Option<Self> {
        let mut gathered = Gathered::default();
        for (plan, placement) in meshes.filter(|(plan, _)| !is_volume_clip(plan)) {
            gathered.take(scene, plan, &placement);
        }
        if gathered.triangles.is_empty() {
            return None;
        }
        let height = scene.camera.height;
        let bvh = TriangleBvh::build(&gathered.corners, &gathered.triangles);
        let seen = match scene.indirect.paths {
            0 => gathered.seen(scene, &bvh, size),
            _ => Vec::new(),
        };
        let finest = match scene.indirect.finest {
            finest if finest > 0.0 => finest,
            _ => FINEST,
        };
        let Gathered {
            normals,
            of,
            surfaces,
            ..
        } = gathered;
        let materials: Vec<SurfaceMaterial> = of
            .iter()
            .map(|(surface, color)| {
                let surface = &surfaces[*surface as usize];
                // What is unlit gives off its color, and sends on nothing that comes to it.
                let albedo = if surface.unlit { [0.0; 3] } else { *color };
                SurfaceMaterial {
                    roughness: surface.material.roughness,
                    metallic: surface.material.metallic,
                    ..SurfaceMaterial::from_albedo(albedo)
                }
            })
            .collect();
        let lit = Lit {
            scene,
            height,
            of: &of,
            surfaces: &surfaces,
        };
        let probes = (scene.indirect.paths == 0).then(|| {
            SplitRadianceCascades3D::build_with_geode_dsa(
                &between(&bvh, &normals, &materials, &lit),
                &seen,
                apart(&seen, finest),
                FOLLOWED,
                true,
                None,
            )
        });
        Some(Self {
            height,
            bvh,
            normals,
            materials,
            of,
            surfaces,
            probes,
        })
    }

    /// How much light gets from one place to another, 0 where a mesh is between them.
    pub fn lets_through(&self, from: Vector, to: Vector) -> f32 {
        let way = times(minus(to, from), 1.0 / self.height);
        let far = dot(way, way).sqrt().max(1e-12);
        let from = times(from, 1.0 / self.height);
        let hit = self.bvh.any_hit(from, times(way, 1.0 / far), 1e-6, far);
        f32::from(u8::from(!hit))
    }

    /// The light a place `at` of `scene` that faces `normal` gathers from all it sees, as a
    /// matt surface does.
    pub fn diffuse(&self, scene: &Scene, at: Vector, normal: Vector) -> [f32; 3] {
        let paths = scene.indirect.paths;
        self.with(scene, |scene| {
            let at = times(at, 1.0 / self.height);
            match &self.probes {
                Some(probes) => probes.irradiance_in(scene, at, normal),
                None => scene.gathered_by_paths(at, normal, Lobe::Matt, paths),
            }
        })
    }

    /// The light it gathers about the mirrored way of `view`, as a surface of `roughness` does.
    pub fn glossy(
        &self,
        scene: &Scene,
        at: Vector,
        normal: Vector,
        view: Vector,
        roughness: f32,
    ) -> [f32; 3] {
        let paths = scene.indirect.paths;
        self.with(scene, |scene| {
            let at = times(at, 1.0 / self.height);
            match &self.probes {
                Some(probes) => probes.reflected_in(scene, at, normal, view, roughness),
                None => {
                    let lobe = Lobe::Glossy { view, roughness };
                    scene.gathered_by_paths(at, normal, lobe, paths)
                }
            }
        })
    }

    fn with(&self, scene: &Scene, ask: impl FnOnce(&GiSceneRef<'_>) -> [f32; 3]) -> [f32; 3] {
        let lit = Lit {
            scene,
            height: self.height,
            of: &self.of,
            surfaces: &self.surfaces,
        };
        ask(&between(&self.bvh, &self.normals, &self.materials, &lit))
    }
}

/// Triangles as `lit` lights them, with no ground under them and no sky of their own.
fn between<'a>(
    bvh: &'a TriangleBvh,
    normals: &'a [Vector],
    materials: &'a [SurfaceMaterial],
    lit: &'a Lit<'a>,
) -> GiSceneRef<'a> {
    GiSceneRef {
        bvh,
        tri_normals: normals,
        tri_materials: materials,
        ground_y: f64::NEG_INFINITY,
        light_env: DirectLightEnv::from_key_and_ambient([0.0, 1.0, 0.0], [0.0; 3], [0.0; 3]),
        enable_shadows: true,
        lighting: Some(lit),
    }
}

/// Whether `clip` asks at any moment for light that goes from surface to surface, or inside one.
pub(in crate::draw) fn asked_of(clip: &Clip) -> bool {
    let Content::Generator { fx, params, .. } = &clip.content else {
        return false;
    };
    match fx.as_str() {
        "light" => matches!(
            params.get("kind"),
            Some(Param::Static(Value::Enum(kind))) if kind == "bounce"
        ),
        "mesh" => match params.get("subsurface") {
            Some(Param::Static(far)) => number(far) > 0.0,
            far => far.is_some(),
        },
        _ => false,
    }
}

/// How far light goes inside the mesh of `plan` at `at`, by color, in frame heights: `None` where
/// it does not go in.
pub(in crate::draw) fn subsurface(plan: &ClipPlan, at: Time) -> Option<[f32; 3]> {
    if !is_generator(&plan.clip, "mesh") {
        return None;
    }
    let def = Catalog::builtin().fx("mesh");
    let read = |name: &str| generated(def, &plan.clip, name, at);
    let far = read("subsurface")?.as_number()? as f32;
    let color = match read("subsurface_color") {
        Some(Value::Color(color)) => premultiplied(Rgba { a: 255, ..color }),
        _ => [1.0; 4],
    };
    (far > 0.0).then(|| [0, 1, 2].map(|c| far * color[c]))
}

/// The light at each corner of a mesh after it has spread inside it.
pub(in crate::draw::three_d) struct Spread(Vec<[f32; 3]>);

impl Spread {
    /// The light of `scene` on `mesh`, whose corners are at `points` and face along `normals`,
    /// having gone as `far` in it as [`subsurface`] says. Its colour is laid over it after, so
    /// that a picture on the surface stays sharp.
    pub(super) fn of(
        scene: &Scene,
        clip: &Id,
        mesh: &Mesh,
        (points, normals): (&[Vector], &[Vector]),
        far: [f32; 3],
    ) -> Self {
        // A corner is one place, however many ways its sides face there.
        let mut places: HashMap<[u64; 3], u32> = HashMap::new();
        let mut at = Vec::new();
        let place: Vec<u32> = points
            .iter()
            .map(|point| {
                *places
                    .entry(point.map(|value| (value + 0.0).to_bits()))
                    .or_insert_with(|| {
                        at.push(point.map(|value| (value / scene.camera.height) as f32));
                        at.len() as u32 - 1
                    })
            })
            .collect();
        let light: Vec<[f32; 3]> = points
            .par_iter()
            .zip(normals)
            .map(|(point, normal)| {
                scene
                    .lit_by(LightPart::All, clip, *point, *normal, true)
                    .unwrap_or([1.0; 3])
            })
            .collect();
        let mut sum = vec![([0.0f32; 3], 0.0f32); at.len()];
        for (place, light) in place.iter().zip(&light) {
            let (sum, count) = &mut sum[*place as usize];
            for (sum, light) in sum.iter_mut().zip(light) {
                *sum += light;
            }
            *count += 1.0;
        }
        let light: Vec<[f32; 3]> = sum
            .into_iter()
            .map(|(sum, count)| sum.map(|value| value / count))
            .collect();
        let triangles: Vec<[u32; 3]> = mesh
            .tris()
            .iter()
            .map(|corners| corners.map(|corner| place[corner as usize]))
            .filter(|[a, b, c]| a != b && b != c && a != c)
            .collect();
        let config = gauge_sim::accel::MeshSssConfig {
            mfp_rgb: far,
            ..Default::default()
        };
        let spread = gauge_sim::accel::solve_mesh_sss(&at, &triangles, &light, None, &config, None);
        Self(
            place
                .iter()
                .map(|place| spread.radiance_rgb[*place as usize])
                .collect(),
        )
    }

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
