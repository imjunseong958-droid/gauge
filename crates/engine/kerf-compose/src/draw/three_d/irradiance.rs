//! Light from all around a scene, by the way it comes: a picture's, or Spherical Harmonics.

use super::*;

/// Evaluate real Order-2 Spherical Harmonics irradiance `max(E(n), 0)` for unit world normal
/// `n = [nx, ny, nz]`.
///
/// Uses the exact unnormalized 9-term polynomial basis matching standard Ramamoorthi–Hanrahan
/// least-squares SH normal equations (shared identically by `kerf-gpu/src/depth.wgsl::sh_eval`):
/// `B(n) = [1.0, ny, nz, nx, nx*ny, ny*nz, 3*nz*nz - 1.0, nx*nz, nx*nx - ny*ny]`.
#[inline]
pub(super) fn eval_sh_order2(coeffs: &[[f32; 9]; 3], normal: Vector) -> [f32; 3] {
    let (x, y, z) = (normal[0] as f32, normal[1] as f32, normal[2] as f32);
    let basis = [
        1.0,
        y,
        z,
        x,
        x * y,
        y * z,
        3.0 * z * z - 1.0,
        x * z,
        x * x - y * y,
    ];
    [0, 1, 2].map(|c| {
        let mut acc = 0.0f32;
        for k in 0..9 {
            acc += coeffs[c][k] * basis[k];
        }
        acc.max(0.0)
    })
}

/// How much light comes to a surface facing each way, from a picture wrapped all around it as a
/// panorama, with its middle straight ahead of the camera and its top straight up. Flat clips have no
/// shine, so this is all of a picture that they can show.
pub(super) struct Irradiance {
    /// Unconvolved radiance cells for specular IBL reflections (`roughness -> 0`).
    radiance: Vec<[f32; 3]>,
    /// Cosine-convolved diffuse irradiance cells (`roughness -> 1`).
    /// By rows from straight up to straight down, and by columns from straight behind the camera,
    /// going round by its right.
    values: Vec<[f32; 3]>,
}

impl Irradiance {
    /// Cells of the table across and down. Light this spread out holds no detail to lose.
    const ACROSS: usize = 32;
    const DOWN: usize = 16;

    /// The way the place `(column, row)` of the table lies, by its cell's middle.
    fn way_of(column: usize, row: usize) -> Vector {
        let around = ((column as f64 + 0.5) / Self::ACROSS as f64 - 0.5) * std::f64::consts::TAU;
        let down = (row as f64 + 0.5) / Self::DOWN as f64 * std::f64::consts::PI;
        let (ring, up) = down.sin_cos();
        [ring * around.sin(), -up, ring * around.cos()]
    }

    pub(super) fn of(picture: &Image) -> Self {
        let (across, down) = (Self::ACROSS, Self::DOWN);
        // A few reads of the picture to a cell, which is all that a cell's worth of light needs.
        let radiance: Vec<[f32; 3]> = (0..across * down)
            .into_par_iter()
            .map(|cell| {
                let (column, row) = (cell % across, cell / across);
                let mut sum = [0.0f32; 3];
                for step_y in 0..4 {
                    for step_x in 0..4 {
                        let u = (column as f32 + (step_x as f32 + 0.5) / 4.0) / across as f32;
                        let v = (row as f32 + (step_y as f32 + 0.5) / 4.0) / down as f32;
                        let pixel = picture
                            .sample_bilinear_clamped(u * picture.w as f32, v * picture.h as f32);
                        for (sum, value) in sum.iter_mut().zip(pixel) {
                            *sum += value;
                        }
                    }
                }
                sum.map(|value| value / 16.0)
            })
            .collect();
        let values = (0..across * down)
            .into_par_iter()
            .map(|cell| {
                let facing = Self::way_of(cell % across, cell / across);
                let mut sum = [0.0f64; 3];
                for (source, light) in radiance.iter().enumerate() {
                    let way = Self::way_of(source % across, source / across);
                    let cosine = dot(facing, way);
                    if cosine <= 0.0 {
                        continue;
                    }
                    // Cells near the top and bottom of a panorama cover less of what is around.
                    let row = (source / across) as f64;
                    let solid_angle = (std::f64::consts::TAU / across as f64)
                        * (std::f64::consts::PI / down as f64)
                        * ((row + 0.5) / down as f64 * std::f64::consts::PI).sin();
                    for (sum, value) in sum.iter_mut().zip(light) {
                        *sum += f64::from(*value) * cosine * solid_angle;
                    }
                }
                sum.map(|value| (value / std::f64::consts::PI) as f32)
            })
            .collect();
        Self { radiance, values }
    }

    fn sample_table(table: &[[f32; 3]], normal: Vector) -> [f32; 3] {
        let (across, down) = (Self::ACROSS, Self::DOWN);
        let around = normal[0].atan2(normal[2]) / std::f64::consts::TAU + 0.5;
        let from_up = (-normal[1]).clamp(-1.0, 1.0).acos() / std::f64::consts::PI;
        let (x, y) = (around * across as f64 - 0.5, from_up * down as f64 - 0.5);
        let (left, top) = (x.floor(), y.floor());
        let (right_part, lower_part) = ((x - left) as f32, (y - top) as f32);
        let at = |column: f64, row: f64| {
            let column = (column as i64).rem_euclid(across as i64) as usize;
            let row = (row.max(0.0) as usize).min(down - 1);
            table[row * across + column]
        };
        let mix = |a: [f32; 3], b: [f32; 3], by: f32| {
            [
                a[0] + (b[0] - a[0]) * by,
                a[1] + (b[1] - a[1]) * by,
                a[2] + (b[2] - a[2]) * by,
            ]
        };
        mix(
            mix(at(left, top), at(left + 1.0, top), right_part),
            mix(at(left, top + 1.0), at(left + 1.0, top + 1.0), right_part),
            lower_part,
        )
    }

    /// The diffuse light on a surface whose outside faces along `normal`, a unit long.
    pub(super) fn toward(&self, normal: Vector) -> [f32; 3] {
        Self::sample_table(&self.values, normal)
    }

    /// The unconvolved panorama radiance coming from `way`, a unit long (for glossy specular IBL).
    pub(super) fn radiance_toward(&self, way: Vector) -> [f32; 3] {
        Self::sample_table(&self.radiance, way)
    }
}

impl Scene {
    /// The light of what is all around, from the way `way`, a unit long, with nothing in it.
    pub(super) fn from_afar(&self, way: Vector) -> [f32; 3] {
        self.around(way, Irradiance::radiance_toward)
    }

    /// What of it a surface that faces `normal` gathers, with nothing in its way.
    pub(super) fn all_around(&self, normal: Vector) -> [f32; 3] {
        self.around(normal, Irradiance::toward)
    }

    fn around(&self, way: Vector, read: fn(&Irradiance, Vector) -> [f32; 3]) -> [f32; 3] {
        let mut sum = [0.0; 3];
        for light in &self.lights {
            let (color, light) = match light {
                Light::Ambient(color) => (color, [1.0; 3]),
                Light::Environment(color, _, Some(table)) => (color, read(table, way)),
                Light::Sh { tint, coeffs } => (tint, eval_sh_order2(coeffs, way)),
                _ => continue,
            };
            for c in 0..3 {
                sum[c] += color[c] * light[c];
            }
        }
        sum
    }
}
