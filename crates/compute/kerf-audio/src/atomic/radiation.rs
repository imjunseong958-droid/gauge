//! Rayleigh–Kirchhoff modal acoustic radiation projection, virtual stereo microphone arrays,
//! and Weyl/GOE Random Matrix Theory (RMT) high-frequency diffuse shimmer tail.
//!
//! Replaces raw single-vertex "piezo pickup" modal readouts with two complementary physical
//! acoustic layers:
//! 1. [`ModalRadiationProjection`]: compile-time projection of a 3D radiating surface's vertex
//!    normals, areas, and mode shapes onto a 2-capsule [`StereoMicArray`] (ORTF, XY, AB,
//!    top/bottom drum mics, or custom 3D placement). Captures surface-integrated monopole/dipole
//!    radiation, near-field phase interference via quadrature `(v_k, omega_k q_k)` in `O(K)` per
//!    sample, Rayleigh self-radiation damping, and fractional centroid-to-mic ITD delay.
//! 2. [`RmtDiffuseTail`]: ultra-lightweight 4–18 kHz physical wave-chaos reservoir whose modal
//!    spacing ratios follow the Gaussian Orthogonal Ensemble (GOE) Wigner surmise and whose energy
//!    is fed strictly passively from the DEC [`crate::atomic::ModalField`]'s Airy-QAV nonlinear
//!    stress flux and high-band velocity.

use std::f64::consts::{PI, TAU};

use serde::{Deserialize, Serialize};

use crate::synth::{OnePoleTpt, Rng};

/// Speed of sound in air at 20 °C (m/s).
pub const SPEED_OF_SOUND: f64 = 343.0;

/// One virtual studio microphone capsule in 3D space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicCapsule {
    /// Capsule 3D position in meters.
    pub position: [f64; 3],
    /// Capsule aim direction (will be normalized).
    pub aim: [f64; 3],
    /// Polar directivity in `[0.0, 1.0]`: `0.0` = omni, `0.5` = cardioid, `1.0` = figure-8.
    #[serde(default = "default_cardioid")]
    pub directivity: f64,
    /// Electrical polarity (`+1.0` normal, `-1.0` phase-inverted e.g. snare bottom mic).
    #[serde(default = "default_polarity")]
    pub polarity: f64,
    /// Linear capsule trim gain.
    #[serde(default = "default_gain")]
    pub gain: f64,
}

fn default_cardioid() -> f64 {
    0.5
}
fn default_polarity() -> f64 {
    1.0
}
fn default_gain() -> f64 {
    1.0
}

impl MicCapsule {
    #[inline]
    fn unit_aim(&self) -> [f64; 3] {
        let a = self.aim;
        let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        if len > 1e-12 {
            [a[0] / len, a[1] / len, a[2] / len]
        } else {
            [0.0, 0.0, -1.0]
        }
    }

    /// Evaluate first-order directional sensitivity `D(u) = (1 - d) + d * (u · aim)` for unit
    /// arrival direction `u` pointing from microphone toward the sound source.
    #[inline]
    fn pattern(&self, dir_mic_to_src: [f64; 3]) -> f64 {
        let aim = self.unit_aim();
        let cos_th =
            dir_mic_to_src[0] * aim[0] + dir_mic_to_src[1] * aim[1] + dir_mic_to_src[2] * aim[2];
        let d = self.directivity.clamp(0.0, 1.0);
        ((1.0 - d) + d * cos_th).clamp(-1.0, 1.0)
    }
}

/// Stereo pair of virtual microphones positioned around a radiating 3D surface.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StereoMicArray {
    pub left: MicCapsule,
    pub right: MicCapsule,
    /// Surface dipole obliquity weight in `[0.0, 1.0]`:
    /// `0.0` = baffled monopole (closed cabinet/shell), `1.0` = unbaffled open dipole (cymbal).
    #[serde(default = "default_dipole_blend")]
    pub dipole_blend: f64,
    /// Characteristic radiating aperture radius (m) controlling acoustic short-circuit rolloff.
    #[serde(default = "default_aperture_m")]
    pub aperture_m: f64,
    /// Strength of compile-time Rayleigh self-radiation damping added to modal `sigma_k`.
    #[serde(default = "default_rad_damping")]
    pub radiation_damping: f64,
}

fn default_dipole_blend() -> f64 {
    0.55
}
fn default_aperture_m() -> f64 {
    0.18
}
fn default_rad_damping() -> f64 {
    0.35
}

impl StereoMicArray {
    /// Classic ORTF overhead stereo pair (17 cm spacing, ±55° cardioids) centered above origin.
    pub fn ortf(height_m: f64, offset_y_m: f64) -> Self {
        let half_sep = 0.085;
        let angle = 55.0_f64.to_radians();
        let sin_a = angle.sin();
        let cos_a = angle.cos();
        Self {
            left: MicCapsule {
                position: [-half_sep, offset_y_m, height_m],
                aim: [-sin_a * 0.45, -offset_y_m * 0.35, -cos_a],
                directivity: 0.5,
                polarity: 1.0,
                gain: 1.0,
            },
            right: MicCapsule {
                position: [half_sep, offset_y_m, height_m],
                aim: [sin_a * 0.45, -offset_y_m * 0.35, -cos_a],
                directivity: 0.5,
                polarity: 1.0,
                gain: 1.0,
            },
            dipole_blend: 0.85,
            aperture_m: 0.22,
            radiation_damping: 0.30,
        }
    }

    /// Close spaced AB stereo pair for wide 3D sculptures and resonant instruments.
    pub fn spaced_ab(half_spacing_m: f64, dist_m: f64, height_m: f64) -> Self {
        Self {
            left: MicCapsule {
                position: [-half_spacing_m, -dist_m, height_m],
                aim: [0.18, 0.85, -0.45],
                directivity: 0.35,
                polarity: 1.0,
                gain: 1.0,
            },
            right: MicCapsule {
                position: [half_spacing_m, -dist_m, height_m],
                aim: [-0.18, 0.85, -0.45],
                directivity: 0.35,
                polarity: 1.0,
                gain: 1.0,
            },
            dipole_blend: 0.65,
            aperture_m: 0.20,
            radiation_damping: 0.25,
        }
    }

    /// Close stereo drum-head miking (slightly angled off-axis cardioid pair).
    pub fn drum_head_close(z_sign: f64, polarity: f64) -> Self {
        Self {
            left: MicCapsule {
                position: [-0.11, -0.14, 0.14 * z_sign],
                aim: [0.35, 0.45, -0.80 * z_sign],
                directivity: 0.5,
                polarity,
                gain: 1.0,
            },
            right: MicCapsule {
                position: [0.11, -0.14, 0.14 * z_sign],
                aim: [-0.35, 0.45, -0.80 * z_sign],
                directivity: 0.5,
                polarity,
                gain: 1.0,
            },
            dipole_blend: 0.35,
            aperture_m: 0.175,
            radiation_damping: 0.40,
        }
    }
}

/// Fractional ITD delay line for a single microphone channel (zero heap alloc per sample).
#[derive(Clone, Debug)]
struct FracDelay {
    buf: Vec<f64>,
    write: usize,
    delay_samples: f64,
}

impl FracDelay {
    fn new(delay_samples: f64) -> Self {
        let d = delay_samples.max(0.0);
        let cap = ((d.ceil() as usize) + 8).next_power_of_two().max(16);
        Self {
            buf: vec![0.0; cap],
            write: 0,
            delay_samples: d,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let mask = self.buf.len() - 1;
        self.write = (self.write + 1) & mask;
        self.buf[self.write] = x;
        if self.delay_samples < 1e-6 {
            return x;
        }
        let di = self.delay_samples.floor() as usize;
        let frac = self.delay_samples - di as f64;
        let i0 = self.write.wrapping_sub(di) & mask;
        let i1 = self.write.wrapping_sub(di + 1) & mask;
        self.buf[i0] + frac * (self.buf[i1] - self.buf[i0])
    }
}

/// Pre-projected Rayleigh–Kirchhoff stereo acoustic radiation operator for a [`ModalField`].
///
/// For each mode `k`, the complex surface integral `H_{m,k} = Re + i Im` over the 3D mesh is
/// evaluated in `O(K)` per sample using the already-available symplectic modal pair
/// `(v_k, omega_k * q_k)`, followed by exact centroid-to-mic fractional ITD delay.
#[derive(Clone, Debug)]
pub struct ModalRadiationProjection {
    pub vel_l: Vec<f64>,
    pub disp_l: Vec<f64>,
    pub vel_r: Vec<f64>,
    pub disp_r: Vec<f64>,
    /// Extra Rayleigh self-radiation damping `sigma_rad_k` (1/s) computed at compile time.
    pub rad_sigma: Vec<f64>,
    delay_l: FracDelay,
    delay_r: FracDelay,
}

impl ModalRadiationProjection {
    /// Compile-time Rayleigh–Kirchhoff projection from a 3D surface mesh onto `mics`.
    ///
    /// - `positions`: vertex 3D positions (m), length `V`.
    /// - `normals`: unit vertex normals, length `V`.
    /// - `areas`: dual vertex areas (m²), length `V`.
    /// - `mode_shapes`: `mode_shapes[k][v]`, `K` modes × `V` vertices.
    /// - `omega`: modal angular frequencies `omega_k` (rad/s), length `K`.
    pub fn compile(
        positions: &[[f64; 3]],
        normals: &[[f64; 3]],
        areas: &[f64],
        mode_shapes: &[Vec<f64>],
        omega: &[f64],
        mics: &StereoMicArray,
        sample_rate: f64,
    ) -> Self {
        let k_modes = omega.len();
        let n_verts = positions.len().min(normals.len()).min(areas.len());
        if k_modes == 0 || n_verts == 0 {
            return Self::from_mono_weights(&vec![1.0; k_modes]);
        }

        // Compute area-weighted surface centroid for relative phase reference & mean ITD.
        let mut total_area = 0.0;
        let mut centroid = [0.0; 3];
        for v in 0..n_verts {
            let a = areas[v].max(0.0);
            total_area += a;
            centroid[0] += a * positions[v][0];
            centroid[1] += a * positions[v][1];
            centroid[2] += a * positions[v][2];
        }
        let inv_area = 1.0 / total_area.max(1e-12);
        centroid[0] *= inv_area;
        centroid[1] *= inv_area;
        centroid[2] *= inv_area;

        let dist_centroid = |pos: [f64; 3]| -> f64 {
            let dx = pos[0] - centroid[0];
            let dy = pos[1] - centroid[1];
            let dz = pos[2] - centroid[2];
            (dx * dx + dy * dy + dz * dz).sqrt().max(0.03)
        };
        let r_bar_l = dist_centroid(mics.left.position);
        let r_bar_r = dist_centroid(mics.right.position);
        // Remove common bulk travel delay so attacks stay sample-aligned, while preserving exact
        // inter-microphone ITD!
        let r_min = r_bar_l.min(r_bar_r);
        let itd_l_samples = ((r_bar_l - r_min) / SPEED_OF_SOUND) * sample_rate;
        let itd_r_samples = ((r_bar_r - r_min) / SPEED_OF_SOUND) * sample_rate;

        let dip = mics.dipole_blend.clamp(0.0, 1.0);
        let ap = mics.aperture_m.max(0.02);

        let project_mic = |cap: &MicCapsule, r_bar: f64| -> (Vec<f64>, Vec<f64>) {
            let mut vr = vec![0.0; k_modes];
            let mut vi = vec![0.0; k_modes];
            for k in 0..k_modes {
                let kw = omega[k] / SPEED_OF_SOUND;
                // Frequency-dependent Rayleigh acoustic radiation transfer:
                // smoothly rises (+6 dB/oct below baffle cutoff) and levels off above ka ~ 1.
                let ka = kw * ap;
                let rad_tf = ka / (1.0 + ka * ka).sqrt();
                let phi = &mode_shapes[k];
                let mut re_sum = 0.0;
                let mut im_sum = 0.0;
                for v in 0..n_verts {
                    let a = areas[v];
                    if a <= 0.0 {
                        continue;
                    }
                    let d = [
                        cap.position[0] - positions[v][0],
                        cap.position[1] - positions[v][1],
                        cap.position[2] - positions[v][2],
                    ];
                    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(0.03);
                    let u_src_to_mic = [d[0] / r, d[1] / r, d[2] / r];
                    let u_mic_to_src = [-u_src_to_mic[0], -u_src_to_mic[1], -u_src_to_mic[2]];
                    let n_dot_d = normals[v][0] * u_src_to_mic[0]
                        + normals[v][1] * u_src_to_mic[1]
                        + normals[v][2] * u_src_to_mic[2];
                    let obliq = (1.0 - dip) + dip * n_dot_d;
                    let pat = cap.pattern(u_mic_to_src);
                    let amp = (a * inv_area) * obliq * pat * (r_bar / r) * phi[v];
                    let phase = -kw * (r - r_bar);
                    let (s, c) = phase.sin_cos();
                    re_sum += amp * c;
                    im_sum += amp * s;
                }
                let scale = cap.polarity * cap.gain * rad_tf;
                vr[k] = scale * re_sum;
                vi[k] = scale * im_sum;
            }
            (vr, vi)
        };

        let (mut vel_l, mut disp_l) = project_mic(&mics.left, r_bar_l);
        let (mut vel_r, mut disp_r) = project_mic(&mics.right, r_bar_r);

        // Normalize overall gain to order 1 across modes so radiation weights stay consistent
        // across different mesh sizes while preserving exact relative modal radiation efficiency!
        let mut energy_norm = 0.0;
        for k in 0..k_modes {
            energy_norm += vel_l[k] * vel_l[k]
                + disp_l[k] * disp_l[k]
                + vel_r[k] * vel_r[k]
                + disp_r[k] * disp_r[k];
        }
        let rms_gain = (energy_norm / (2.0 * k_modes as f64)).sqrt().max(1e-12);
        let norm_scale = 0.65 / rms_gain;
        for k in 0..k_modes {
            vel_l[k] *= norm_scale;
            disp_l[k] *= norm_scale;
            vel_r[k] *= norm_scale;
            disp_r[k] *= norm_scale;
        }

        // Estimate modal Rayleigh self-radiation damping via sampled sinc(k_w r_{uv}) kernel:
        // R_kk(w) ~ sum_{u,v} (A_u phi_k(u))(A_v phi_k(v)) sinc(k_w r_{uv}).
        // Subsample up to 48 area-weighted vertices so compile time stays < 2 ms even on dense meshes.
        let step = (n_verts / 48).max(1);
        let sample_verts: Vec<usize> = (0..n_verts).step_by(step).collect();
        let ns = sample_verts.len();
        let mut rad_sigma = vec![0.0; k_modes];
        if mics.radiation_damping > 0.0 && ns > 0 {
            let mut dist_mat = vec![0.0; ns * ns];
            for a in 0..ns {
                let va = sample_verts[a];
                for b in (a + 1)..ns {
                    let vb = sample_verts[b];
                    let dx = positions[va][0] - positions[vb][0];
                    let dy = positions[va][1] - positions[vb][1];
                    let dz = positions[va][2] - positions[vb][2];
                    let r = (dx * dx + dy * dy + dz * dz).sqrt();
                    dist_mat[a * ns + b] = r;
                    dist_mat[b * ns + a] = r;
                }
            }
            for k in 0..k_modes {
                let kw = omega[k] / SPEED_OF_SOUND;
                let phi = &mode_shapes[k];
                let mut w_phi = vec![0.0; ns];
                let mut norm2 = 0.0;
                for (a, &va) in sample_verts.iter().enumerate() {
                    let wp = areas[va] * phi[va];
                    w_phi[a] = wp;
                    norm2 += wp * wp;
                }
                if norm2 <= 1e-18 {
                    continue;
                }
                let mut r_kk = 0.0;
                for a in 0..ns {
                    r_kk += w_phi[a] * w_phi[a];
                    for b in (a + 1)..ns {
                        let x = kw * dist_mat[a * ns + b];
                        let sinc = if x > 1e-5 {
                            x.sin() / x
                        } else {
                            1.0 - x * x / 6.0
                        };
                        r_kk += 2.0 * w_phi[a] * w_phi[b] * sinc;
                    }
                }
                // Efficiency ratio in [0, ~ns], scaled into physically plausible air-loading damping.
                let eff = (r_kk / (norm2 * ns as f64)).clamp(0.0, 1.0);
                let ka = kw * ap;
                let rad_factor = (ka * ka) / (1.0 + ka * ka);
                rad_sigma[k] = mics.radiation_damping * (0.2 + 2.8 * eff) * rad_factor;
            }
        }

        Self {
            vel_l,
            disp_l,
            vel_r,
            disp_r,
            rad_sigma,
            delay_l: FracDelay::new(itd_l_samples),
            delay_r: FracDelay::new(itd_r_samples),
        }
    }

    /// Fallback projection from legacy scalar readout weights (identical stereo channels, zero ITD).
    pub fn from_mono_weights(readout: &[f64]) -> Self {
        let k = readout.len();
        Self {
            vel_l: readout.to_vec(),
            disp_l: vec![0.0; k],
            vel_r: readout.to_vec(),
            disp_r: vec![0.0; k],
            rad_sigma: vec![0.0; k],
            delay_l: FracDelay::new(0.0),
            delay_r: FracDelay::new(0.0),
        }
    }

    /// Evaluate stereo radiated acoustic pressure in `O(K)` from midpoint velocity `v_bar` and
    /// displacement `q` using exact quadrature phase reconstruction + fractional ITD delay.
    #[inline]
    pub fn evaluate_stereo(
        &mut self,
        v_bar: &[f64],
        q: &[f64],
        omega: &[f64],
        omega_scale: f64,
    ) -> (f64, f64) {
        let k = v_bar
            .len()
            .min(q.len())
            .min(omega.len())
            .min(self.vel_l.len());
        let mut l = 0.0;
        let mut r = 0.0;
        for i in 0..k {
            let vb = v_bar[i];
            let wq = omega[i] * omega_scale * q[i];
            l += self.vel_l[i] * vb + self.disp_l[i] * wq;
            r += self.vel_r[i] * vb + self.disp_r[i] * wq;
        }
        (self.delay_l.process(l), self.delay_r.process(r))
    }
}

/// Configuration for the Weyl / GOE Random Matrix Theory high-frequency (4–18 kHz) diffuse tail.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RmtDiffuseSpec {
    /// Crossover frequency (Hz) where the RMT diffuse wave reservoir begins (typically `3500..4500`).
    pub crossover_hz: f64,
    /// Upper thermoelastic rolloff frequency (Hz) (typically `15000..18000`).
    pub upper_hz: f64,
    /// Base high-frequency decay rate (1/s) at `crossover_hz` (smaller = longer bronze shimmer).
    pub decay_rate: f64,
    /// Coupling gain from nonlinear Airy-QAV stress flux into the RMT diffuse field.
    pub qav_coupling: f64,
    /// Coupling gain from direct high-frequency modal velocity into the RMT diffuse field.
    pub direct_coupling: f64,
    /// Output mix gain of the RMT stereo diffuse tail.
    pub wet_gain: f64,
    /// Deterministic seed for GOE level spacing & stereo decorrelation.
    #[serde(default = "default_rmt_seed")]
    pub seed: u64,
}

fn default_rmt_seed() -> u64 {
    0x60E0_C7BA_15E3_9901
}

impl Default for RmtDiffuseSpec {
    fn default() -> Self {
        Self {
            crossover_hz: 3_800.0,
            upper_hz: 16_800.0,
            decay_rate: 1.45,
            qav_coupling: 0.42,
            direct_coupling: 0.14,
            wet_gain: 0.55,
            seed: default_rmt_seed(),
        }
    }
}

/// Passive 8-channel Weyl/GOE orthogonal scattering high-frequency shimmer reservoir.
///
/// Delay lengths are sampled with **GOE Wigner-surmise spacing** ($P(s) = \frac{\pi}{2} s e^{-\frac{\pi}{4} s^2}$)
/// around the Weyl asymptotic mean spacing so resonant peaks exhibit quantum-chaotic level
/// repulsion (zero metallic comb-filtering) while staying strictly passive (`Q^T Q = I`, `g < 1`).
#[derive(Clone, Debug)]
pub struct RmtDiffuseTail {
    spec: RmtDiffuseSpec,
    lines: Vec<Vec<f64>>,
    delays: [usize; 8],
    writes: [usize; 8],
    /// Per-line decay gain `< 1.0`.
    gains: [f64; 8],
    /// Strictly passive TPT high-pass / low-pass filters (`|H(e^jw)| <= 1` everywhere).
    hp_g: f64,
    lp_g: f64,
    hp_flt: [OnePoleTpt; 8],
    lp_flt: [OnePoleTpt; 8],
    /// Allpass dispersion states for dense metallic wave-chaos shimmer.
    ap_state: [f64; 8],
    ap_coeff: [f64; 8],
    /// Energy-band envelope of the Airy-QAV stress cascade driving wave-turbulence modulation.
    qav_flux_env: f64,
    /// Unit-circle complex phasors at GOE-repelled high frequencies (zero per-sample sin() calls!).
    carrier_re: [f64; 8],
    carrier_im: [f64; 8],
    rot_cos: [f64; 8],
    rot_sin: [f64; 8],
    phasor_step: u32,
    rng: Rng,
}

impl RmtDiffuseTail {
    /// Sample a GOE Wigner-surmise spacing `s > 0` via exact inverse CDF:
    /// `F(s) = 1 - exp(-(pi/4) s^2)  =>  s = sqrt(-(4/pi) ln(1 - u))`.
    fn sample_goe_spacing(rng: &mut Rng) -> f64 {
        let u = rng.uniform().clamp(1e-6, 1.0 - 1e-6);
        (-(4.0 / PI) * (1.0 - u).ln()).sqrt()
    }

    pub fn new(spec: RmtDiffuseSpec, sample_rate: f64) -> Self {
        let mut rng = Rng::new(spec.seed);
        let mut delays = [0usize; 8];
        let mut cursor = 131.0;
        for slot in &mut delays {
            let s = Self::sample_goe_spacing(&mut rng);
            cursor += 28.0 + 34.0 * s;
            let mut d = (cursor.round() as usize).max(67);
            if d.is_multiple_of(2) {
                d += 1;
            }
            *slot = d;
        }
        let mut lines = Vec::with_capacity(8);
        let mut gains = [0.0; 8];
        let mut ap_coeff = [0.0; 8];
        let mut rot_cos = [1.0; 8];
        let mut rot_sin = [0.0; 8];

        let f_lo = spec.crossover_hz.clamp(1_500.0, 12_000.0);
        let f_hi = spec.upper_hz.clamp(f_lo + 1_500.0, 0.45 * sample_rate);
        let hp_g = OnePoleTpt::lp_coeff(f_lo, sample_rate);
        let lp_g = OnePoleTpt::lp_coeff(f_hi, sample_rate);

        let mut f_cursor = f_lo;
        let mean_df = (f_hi - f_lo) / 9.0;
        for i in 0..8 {
            let d = delays[i];
            let cap = (d + 8).next_power_of_two().max(128);
            lines.push(vec![0.0; cap]);
            let tau_sec = d as f64 / sample_rate;
            gains[i] = (-spec.decay_rate.max(0.05) * tau_sec).exp().min(0.996);
            ap_coeff[i] = 0.48 + 0.04 * (i as f64);
            let s = Self::sample_goe_spacing(&mut rng);
            f_cursor = (f_cursor + mean_df * (0.45 + 0.55 * s)).min(f_hi);
            let (si, co) = (TAU * f_cursor / sample_rate).sin_cos();
            rot_cos[i] = co;
            rot_sin[i] = si;
        }

        Self {
            spec,
            lines,
            delays,
            writes: [0; 8],
            gains,
            hp_g,
            lp_g,
            hp_flt: [OnePoleTpt::default(); 8],
            lp_flt: [OnePoleTpt::default(); 8],
            ap_state: [0.0; 8],
            ap_coeff,
            qav_flux_env: 0.0,
            carrier_re: [1.0; 8],
            carrier_im: [0.0; 8],
            rot_cos,
            rot_sin,
            phasor_step: 0,
            rng,
        }
    }

    /// Step the passive GOE diffuse tail with instantaneous nonlinear Airy-QAV stress flux
    /// `qav_flux` and high-band modal velocity `hf_vel`. Returns stereo `(left, right)`.
    #[inline]
    pub fn step(&mut self, qav_flux: f64, hf_vel: f64) -> (f64, f64) {
        let flux_in = qav_flux.abs().min(50.0);
        let coeff = if flux_in > self.qav_flux_env {
            0.035
        } else {
            0.0012
        };
        self.qav_flux_env += coeff * (flux_in - self.qav_flux_env);

        let mut x = [0.0f64; 8];
        let mut sum = 0.0;
        for i in 0..8 {
            let mask = self.lines[i].len() - 1;
            let idx = self.writes[i].wrapping_sub(self.delays[i]) & mask;
            let raw = self.lines[i][idx] * self.gains[i];
            let lp = self.lp_flt[i].process_lp_g(raw, self.lp_g);
            let hp = self.hp_flt[i].process_hp_g(lp, self.hp_g);
            let g_ap = self.ap_coeff[i];
            let ap_out = -g_ap * hp + self.ap_state[i];
            self.ap_state[i] = hp + g_ap * ap_out;
            x[i] = ap_out;
            sum += ap_out;
        }

        let mean2 = 0.25 * sum;
        let mut out_l = 0.0;
        let mut out_r = 0.0;
        let qav_amp = self.spec.qav_coupling * self.qav_flux_env;
        let dir_amp = self.spec.direct_coupling * hf_vel;

        self.phasor_step = self.phasor_step.wrapping_add(1);
        let renorm = (self.phasor_step & 1023) == 0;

        for i in 0..8 {
            let re = self.carrier_re[i];
            let im = self.carrier_im[i];
            let mut n_re = re * self.rot_cos[i] - im * self.rot_sin[i];
            let mut n_im = re * self.rot_sin[i] + im * self.rot_cos[i];
            if renorm {
                let inv = 1.0 / (n_re * n_re + n_im * n_im).sqrt().max(1e-12);
                n_re *= inv;
                n_im *= inv;
            }
            self.carrier_re[i] = n_re;
            self.carrier_im[i] = n_im;

            let grain = 0.65 * n_im + 0.35 * self.rng.bipolar();
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let inject = qav_amp * grain + sign * dir_amp * (0.5 + 0.5 * grain.abs());

            let next = (x[i] - mean2) + inject;
            let mask = self.lines[i].len() - 1;
            let w = (self.writes[i] + 1) & mask;
            self.lines[i][w] = next;
            self.writes[i] = w;

            if i % 2 == 0 {
                out_l += x[i];
                out_r += 0.22 * x[i];
            } else {
                out_l += 0.22 * x[i];
                out_r += x[i];
            }
        }
        let g = self.spec.wet_gain * 0.28;
        (out_l * g, out_r * g)
    }

    /// Current RMS-like stored energy proxy (for passivity verification tests).
    pub fn energy(&self) -> f64 {
        self.lines
            .iter()
            .flat_map(|v| v.iter())
            .map(|x| 0.5 * x * x)
            .sum()
    }
}
