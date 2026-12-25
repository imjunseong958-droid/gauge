//! Order-1 ($L_0, L_1$) and Order-2 ($L_0, L_1, L_2$) real Spherical Harmonics light probe fitting
//! matching the exact 9-term basis used by `gauge-compose::draw::three_d::eval_sh_order2` and
//! `gauge-gpu::depth.wgsl::sh_eval`.

use std::f64::consts::FRAC_1_SQRT_2;

use serde::{Deserialize, Serialize};

use super::math::{norm3, unit3, PIVOT_FLOOR};
use gauge_geom::linalg::solve_gepp;

/// Unnormalized real Order-2 SH basis:
/// `B(n) = [1.0, ny, nz, nx, nx*ny, ny*nz, 3.0*nz*nz - 1.0, nx*nz, nx*nx - ny*ny]`,
/// matching `gauge-compose::draw::three_d::eval_sh_order2` and `gauge-gpu::depth.wgsl::sh_eval`.
#[inline]
pub fn sh9_basis(n: [f64; 3]) -> [f64; 9] {
    let (x, y, z) = (n[0], n[1], n[2]);
    [
        1.0,
        y,
        z,
        x,
        x * y,
        y * z,
        3.0 * z * z - 1.0,
        x * z,
        x * x - y * y,
    ]
}

/// Estimated scene illumination from observed surface normals and linear radiance via
/// Order-1 and Order-2 Spherical Harmonics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShLightProbe {
    /// Order-1 SH coefficients per RGB channel: `[c0, cx, cy, cz]` where
    /// `E(n) ≈ c0 + cx*nx + cy*ny + cz*nz`.
    pub sh_rgb: [[f64; 4]; 3],
    /// Order-2 SH coefficients per RGB channel (`[[r0..r8], [g0..g8], [b0..b8]]`) over [`sh9_basis`].
    #[serde(default)]
    pub sh9_rgb: [[f64; 9]; 3],
    /// Extracted ambient light linear RGB `[r, g, b]`.
    pub ambient_rgb: [f64; 3],
    /// Unit direction pointing *toward* the dominant key light in Gauge world coordinates.
    pub key_to_light_dir: [f64; 3],
    /// Unit shine direction for Gauge's `gen=light@1 kind=directional` (`-key_to_light_dir`).
    pub key_shine_dir: [f64; 3],
    /// Extracted key light normalized linear RGB tint `[r, g, b]`.
    pub key_color_rgb: [f64; 3],
    /// Extracted key light scalar intensity.
    pub key_intensity: f64,
    /// Number of valid positive-weight surface samples used in the fit.
    pub sample_count: usize,
}

impl ShLightProbe {
    /// Flat 27-float Order-2 SH coefficient buffer `[r0..r8, g0..g8, b0..b8]` matching
    /// `gen=light@1 kind=sh` in `gauge-compose` and `gauge-gpu`.
    pub fn sh_coeffs_flat(&self) -> [f64; 27] {
        let mut out = [0.0f64; 27];
        out[0..9].copy_from_slice(&self.sh9_rgb[0]);
        out[9..18].copy_from_slice(&self.sh9_rgb[1]);
        out[18..27].copy_from_slice(&self.sh9_rgb[2]);
        out
    }

    /// Evaluate Order-2 SH irradiance `max(E(n), 0)` at world normal `normal`.
    pub fn eval_sh9(&self, normal: [f64; 3]) -> [f64; 3] {
        let b = sh9_basis(unit3(normal));
        [0, 1, 2].map(|ch| {
            let mut acc = 0.0;
            for (c, bv) in self.sh9_rgb[ch].iter().zip(&b) {
                acc += c * bv;
            }
            acc.max(0.0)
        })
    }

    /// Evaluate Order-1 SH irradiance `max(E(n), 0)` at world normal `normal`.
    pub fn eval_sh4(&self, normal: [f64; 3]) -> [f64; 3] {
        let n = unit3(normal);
        [0, 1, 2].map(|ch| {
            (self.sh_rgb[ch][0]
                + self.sh_rgb[ch][1] * n[0]
                + self.sh_rgb[ch][2] * n[1]
                + self.sh_rgb[ch][3] * n[2])
                .max(0.0)
        })
    }
}

/// Fit Order-1 (`4 × 4`) and Order-2 (`9 × 9`) SH irradiance probes from unweighted
/// `(world_normal, linear_rgb)` samples.
pub fn estimate_sh_lighting(samples: &[([f64; 3], [f32; 3])]) -> ShLightProbe {
    let weighted: Vec<([f64; 3], [f32; 3], f64)> =
        samples.iter().map(|&(n, rgb)| (n, rgb, 1.0)).collect();
    estimate_sh_lighting_weighted(&weighted)
}

/// Fit Order-1 (`4 × 4`) and Order-2 (`9 × 9`) SH irradiance probes from precision-weighted
/// `(world_normal, linear_rgb, weight)` samples via Tikhonov-regularized normal equations.
///
/// Weighting by projection precision prevents unobserved or grazing/high-residual texels from
/// distorting the fitted illumination probe. Note: when `linear_rgb` is baked radiance rather than
/// albedo-divided irradiance, low-order albedo harmonics ($l \le 2$) remain coupled with lighting.
pub fn estimate_sh_lighting_weighted(samples: &[([f64; 3], [f32; 3], f64)]) -> ShLightProbe {
    let mut ata4 = [[0.0f64; 4]; 4];
    let mut aty4 = [[0.0f64; 4]; 3];
    let mut ata9 = [[0.0f64; 9]; 9];
    let mut aty9 = [[0.0f64; 9]; 3];
    let mut count = 0usize;
    let mut weight_sum = 0.0f64;

    for &(n_raw, rgb, w) in samples {
        if !(w > 0.0 && w.is_finite()) {
            continue;
        }
        let len = norm3(n_raw);
        if !(len > 1e-6 && len.is_finite()) {
            continue;
        }
        if !(rgb[0].is_finite() && rgb[1].is_finite() && rgb[2].is_finite()) {
            continue;
        }
        let n = [n_raw[0] / len, n_raw[1] / len, n_raw[2] / len];
        let b4 = [1.0, n[0], n[1], n[2]];
        let b9 = sh9_basis(n);
        let y_rgb = [
            f64::from(rgb[0].max(0.0)),
            f64::from(rgb[1].max(0.0)),
            f64::from(rgb[2].max(0.0)),
        ];
        for r in 0..4 {
            let wr = w * b4[r];
            for c in 0..4 {
                ata4[r][c] += wr * b4[c];
            }
            for ch in 0..3 {
                aty4[ch][r] += wr * y_rgb[ch];
            }
        }
        for r in 0..9 {
            let wr = w * b9[r];
            for c in 0..9 {
                ata9[r][c] += wr * b9[c];
            }
            for ch in 0..3 {
                aty9[ch][r] += wr * y_rgb[ch];
            }
        }
        count += 1;
        weight_sum += w;
    }

    if count == 0 || !weight_sum.is_finite() || weight_sum <= 1e-15 {
        return ShLightProbe {
            sh_rgb: [[0.5, 0.0, 0.0, 0.0]; 3],
            sh9_rgb: [[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 3],
            ambient_rgb: [0.45, 0.45, 0.45],
            key_to_light_dir: [0.0, -FRAC_1_SQRT_2, -FRAC_1_SQRT_2],
            key_shine_dir: [0.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2],
            key_color_rgb: [1.0, 1.0, 1.0],
            key_intensity: 0.8,
            sample_count: 0,
        };
    }

    // Normalize normal equations by `weight_sum` so uniform scaling of weights is exact invariant
    // and small-weight systems stay well above `solve_gepp`'s pivot floor.
    let inv_w = 1.0 / weight_sum;
    for row in &mut ata4 {
        for v in row {
            *v *= inv_w;
        }
    }
    for row in &mut aty4 {
        for v in row {
            *v *= inv_w;
        }
    }
    for row in &mut ata9 {
        for v in row {
            *v *= inv_w;
        }
    }
    for row in &mut aty9 {
        for v in row {
            *v *= inv_w;
        }
    }

    let lambda4 = 1e-3;
    for (i, row) in ata4.iter_mut().enumerate() {
        row[i] += lambda4;
    }
    // SO(3)-rotation-invariant band ridges weighted by each unnormalized basis function's mean
    // squared norm over S²: L0 = [1], L1 = [1/3; 3], L2 = [1/15, 1/15, 4/5, 1/15, 4/15].
    const L0_RIDGE: f64 = 1e-5;
    const L1_RIDGE: f64 = 3e-4;
    const L2_RIDGE: f64 = 1.5e-3;
    let reg9 = [
        L0_RIDGE,
        L1_RIDGE / 3.0,
        L1_RIDGE / 3.0,
        L1_RIDGE / 3.0,
        L2_RIDGE / 15.0,
        L2_RIDGE / 15.0,
        L2_RIDGE * (4.0 / 5.0),
        L2_RIDGE / 15.0,
        L2_RIDGE * (4.0 / 15.0),
    ];
    for (i, row) in ata9.iter_mut().enumerate() {
        row[i] += reg9[i];
    }

    let mut sh_rgb = [[0.0f64; 4]; 3];
    let mut sh9_rgb = [[0.0f64; 9]; 3];
    for ch in 0..3 {
        sh_rgb[ch] = solve_gepp(ata4, aty4[ch], PIVOT_FLOOR).unwrap_or([0.5, 0.0, 0.0, 0.0]);
        sh9_rgb[ch] = solve_gepp(ata9, aty9[ch], PIVOT_FLOOR).unwrap_or([
            sh_rgb[ch][0],
            sh_rgb[ch][2],
            sh_rgb[ch][3],
            sh_rgb[ch][1],
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]);
    }

    let luma_grad = [
        0.2126 * sh_rgb[0][1] + 0.7152 * sh_rgb[1][1] + 0.0722 * sh_rgb[2][1],
        0.2126 * sh_rgb[0][2] + 0.7152 * sh_rgb[1][2] + 0.0722 * sh_rgb[2][2],
        0.2126 * sh_rgb[0][3] + 0.7152 * sh_rgb[1][3] + 0.0722 * sh_rgb[2][3],
    ];
    let grad_mag = norm3(luma_grad);
    let key_to_light_dir = if grad_mag > 1e-6 {
        [
            luma_grad[0] / grad_mag,
            luma_grad[1] / grad_mag,
            luma_grad[2] / grad_mag,
        ]
    } else {
        unit3([-0.3, -0.65, -0.7])
    };
    let key_shine_dir = [
        -key_to_light_dir[0],
        -key_to_light_dir[1],
        -key_to_light_dir[2],
    ];

    let key_proj = [0, 1, 2].map(|ch| {
        (sh_rgb[ch][1] * key_to_light_dir[0]
            + sh_rgb[ch][2] * key_to_light_dir[1]
            + sh_rgb[ch][3] * key_to_light_dir[2])
            .max(0.0)
    });
    let key_raw = [key_proj[0] * 1.5, key_proj[1] * 1.5, key_proj[2] * 1.5];
    let key_max = key_raw[0].max(key_raw[1]).max(key_raw[2]);
    let (key_color_rgb, key_intensity) = if key_max > 1e-4 {
        (
            [
                key_raw[0] / key_max,
                key_raw[1] / key_max,
                key_raw[2] / key_max,
            ],
            key_max.clamp(0.15, 4.0),
        )
    } else {
        ([1.0, 1.0, 1.0], 0.35)
    };
    let ambient_rgb = [0, 1, 2].map(|ch| (sh_rgb[ch][0] - 0.35 * key_raw[ch]).clamp(0.08, 1.5));

    ShLightProbe {
        sh_rgb,
        sh9_rgb,
        ambient_rgb,
        key_to_light_dir,
        key_shine_dir,
        key_color_rgb,
        key_intensity,
        sample_count: count,
    }
}
