//! Phase 3 Performance Physics, Reference-Driven Automatic Physical Parameter Fitting
//! ([`match_timbre`]), and Live-Audio Re-Amping ([`reamp_audio_through_graph`]).
//!
//! 1. **Minimum-Jerk Muscle Trajectory** (Flash & Hogan 1985): $C^2$-smooth fifth-order minimum-jerk
//!    polynomials $s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$ for human wrist/bow/breath/pedal control.
//! 2. **Kuramoto Coupled Ensemble Groove + $1/f^\beta$ Pink-Noise Micro-Timing**: integrates
//!    $\dot{\theta}_i = \omega_0 + \Delta\omega_i + \frac{K}{N}\sum_j \sin(\theta_j - \theta_i + \alpha_{ij}) + \xi_i^{\text{pink}}(t)$
//!    so multi-player rhythms lock into a living, persistent phase pocket with fractal human drift.
//! 3. **Ornstein–Uhlenbeck Strike Humanization**: smooth correlated drift of strike coordinates
//!    `(r, theta)` and velocity across consecutive hits using [`crate::synth::OuDrift`].
//! 4. **Optimal-Transport + Modulation-Scattering Physical Inverse Fitting ([`match_timbre`])**:
//!    deterministic Separable CMA-ES (Ros & Hansen 2008) + coordinate pattern polish minimizing
//!    `ERB-W1` + temporal modulation scattering distance from [`crate::atlas`].

use std::f64::consts::TAU;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::atlas::{erb_w1_slices, extract_fingerprint, AcousticFingerprint};
use crate::atomic::runtime::{render_atomic_graph, CompiledAtomicGraph};
use crate::atomic::spec::{AtomicAutomationCurve, AtomicAutomationTarget, AtomicGraphSpec};
use crate::synth::{OuDrift, PinkNoise, Rng};
use crate::CHANNELS;

/// Flash & Hogan (1985) minimum-jerk trajectory basis $s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$
/// for $\tau \in [0, 1]$ with zero velocity and zero acceleration at both endpoints.
#[inline]
pub fn minimum_jerk(tau: f64) -> f64 {
    let t = tau.clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    t3 * (10.0 + t * (-15.0 + 6.0 * t))
}

/// Build an [`AtomicAutomationCurve`] transitioning smoothly between `v_start` and `v_end`
/// over `[t_start, t_end]` along a minimum-jerk biomechanical profile.
pub fn minimum_jerk_curve(
    target: AtomicAutomationTarget,
    t_start: f64,
    t_end: f64,
    v_start: f64,
    v_end: f64,
    steps: usize,
) -> AtomicAutomationCurve {
    let n = steps.max(2);
    let t0 = t_start.min(t_end);
    let t1 = t_start.max(t_end);
    let dt = t1 - t0;
    let mut points = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let tau = i as f64 / n as f64;
        let s = minimum_jerk(tau);
        points.push((t0 + dt * tau, v_start + (v_end - v_start) * s));
    }
    AtomicAutomationCurve { target, points }
}

/// Chain multiple `(time_sec, value)` waypoints with $C^2$ minimum-jerk segments (ideal for
/// expressive bow pressure/velocity phrases, half-pedal damping, or legato pitch glides).
pub fn minimum_jerk_phrase(
    target: AtomicAutomationTarget,
    waypoints: &[(f64, f64)],
    steps_per_seg: usize,
) -> AtomicAutomationCurve {
    if waypoints.len() <= 1 {
        return AtomicAutomationCurve {
            target,
            points: waypoints.to_vec(),
        };
    }
    let n = steps_per_seg.max(2);
    let mut points = Vec::with_capacity((waypoints.len() - 1) * n + 1);
    for (seg_idx, win) in waypoints.windows(2).enumerate() {
        let (t0, v0) = win[0];
        let (t1, v1) = win[1];
        let start_i = usize::from(seg_idx > 0);
        for i in start_i..=n {
            let tau = i as f64 / n as f64;
            let s = minimum_jerk(tau);
            points.push((t0 + (t1 - t0) * tau, v0 + (v1 - v0) * s));
        }
    }
    AtomicAutomationCurve { target, points }
}

/// Configuration for a multi-player Kuramoto coupled groove oscillator with $1/f^\beta$ pink-noise
/// fractal micro-timing fluctuations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KuramotoGrooveSpec {
    /// Nominal ensemble tempo in beats per minute.
    pub bpm: f64,
    /// Number of coupled rhythmic players (e.g., kick, snare, hat, bass).
    pub players: usize,
    /// Mutual phase-locking coupling strength $K \ge 0$ (rad/s).
    pub coupling_k: f64,
    /// Preferred pocket phase offset $\phi_i^*$ (radians, positive = laid back, negative = ahead).
    #[serde(default)]
    pub phase_offsets_rad: Vec<f64>,
    /// Per-player intrinsic tempo drift bias $\Delta\omega_i$ (rad/s).
    #[serde(default)]
    pub natural_detune_rad_s: Vec<f64>,
    /// RMS $1/f$ pink-noise micro-timing excursion (milliseconds, typical human: `3.0..12.0`).
    #[serde(default = "default_pink_jitter_ms")]
    pub pink_jitter_ms: f64,
    /// Off-beat 8th-note swing ratio in `[0.50, 0.72]` (`0.50` = straight, `0.667` = triplet swing).
    #[serde(default = "default_swing_ratio")]
    pub swing_ratio: f64,
    /// Deterministic PRNG seed.
    #[serde(default = "default_perf_seed")]
    pub seed: u64,
}

fn default_pink_jitter_ms() -> f64 {
    5.5
}
fn default_swing_ratio() -> f64 {
    0.5
}
fn default_perf_seed() -> u64 {
    0xA70B_E475_2026_0001
}

/// Result of integrating a [`KuramotoGrooveSpec`] over a sequence of nominal beat positions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KuramotoGrooveResult {
    /// Realized onset times in seconds for each player: `onsets_sec[player][event_idx]`.
    pub onsets_sec: Vec<Vec<f64>>,
    /// Mean Kuramoto phase-coherence order parameter $R \in [0, 1]$ across the passage.
    pub mean_order_parameter: f64,
}

/// Integrate the $N$-player Kuramoto groove ODE with $1/f$ pink-noise phase perturbations and
/// evaluate humanized onset times (seconds) for every nominal beat position in `beat_positions`.
pub fn generate_kuramoto_pocket(
    spec: &KuramotoGrooveSpec,
    beat_positions: &[f64],
) -> KuramotoGrooveResult {
    let n = spec.players.max(1);
    let bpm = spec.bpm.clamp(30.0, 300.0);
    let beat_sec = 60.0 / bpm;
    let omega_0 = TAU / beat_sec;
    let k_cpl = spec.coupling_k.max(0.0);
    let swing = spec.swing_ratio.clamp(0.5, 0.72);
    let jitter_rad = (spec.pink_jitter_ms.max(0.0) * 1e-3) * omega_0;

    if beat_positions.is_empty() {
        return KuramotoGrooveResult {
            onsets_sec: vec![Vec::new(); n],
            mean_order_parameter: 1.0,
        };
    }

    let max_beat = beat_positions
        .iter()
        .copied()
        .fold(0.0f64, f64::max)
        .max(1.0);
    let total_sec = (max_beat + 1.0) * beat_sec;
    let dt = 0.005; // 200 Hz phase integration grid
    let steps = ((total_sec / dt).ceil() as usize).max(2);

    let offsets: Vec<f64> = (0..n)
        .map(|i| spec.phase_offsets_rad.get(i).copied().unwrap_or(0.0))
        .collect();
    let detunes: Vec<f64> = (0..n)
        .map(|i| spec.natural_detune_rad_s.get(i).copied().unwrap_or(0.0))
        .collect();

    let mut rng = Rng::new(spec.seed);
    let mut pinks = vec![PinkNoise::default(); n];
    // Start players near their preferred pocket phase offsets.
    let mut theta: Vec<f64> = offsets.iter().map(|&o| -o).collect();
    let mut history_dev = vec![Vec::with_capacity(steps + 1); n];
    for i in 0..n {
        history_dev[i].push(theta[i]);
    }

    let mut order_sum = 0.0;
    let mut k1 = vec![0.0; n];
    let mut k2 = vec![0.0; n];
    let mut mid = vec![0.0; n];
    let mut noise = vec![0.0; n];

    let eval_rhs = |th: &[f64], n_vec: &[f64], out: &mut [f64]| {
        let inv_n = 1.0 / n as f64;
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..n {
                // Sakaguchi-Kuramoto frustration term shifts equilibrium to preferred pocket offset!
                let frust = offsets[j] - offsets[i];
                sum += (th[j] - th[i] + frust).sin();
            }
            // Weak restoring pull to the shared metrical pulse + mutual coupling + 1/f micro-drift
            out[i] = omega_0 + detunes[i] + k_cpl * inv_n * sum + n_vec[i];
        }
    };

    for step in 1..=steps {
        for i in 0..n {
            // Smooth 1/f fluctuation in instantaneous angular velocity (rad/s)
            noise[i] = pinks[i].next(&mut rng) * jitter_rad * 2.4;
        }
        eval_rhs(&theta, &noise, &mut k1);
        for i in 0..n {
            mid[i] = theta[i] + 0.5 * dt * k1[i];
        }
        eval_rhs(&mid, &noise, &mut k2);
        let ref_phase = omega_0 * (step as f64 * dt);
        let mut cx = 0.0;
        let mut sy = 0.0;
        for i in 0..n {
            theta[i] += dt * k2[i];
            let aligned = theta[i] + offsets[i];
            let (s, c) = aligned.sin_cos();
            cx += c;
            sy += s;
            // Store bounded phase deviation relative to nominal beat clock (in radians)
            let dev = (theta[i] - ref_phase).clamp(-0.45 * TAU, 0.45 * TAU);
            history_dev[i].push(dev);
        }
        order_sum += cx.hypot(sy) / n as f64;
    }

    let mut onsets_sec = vec![Vec::with_capacity(beat_positions.len()); n];
    for &b in beat_positions {
        let b_floor = b.floor();
        let frac = b - b_floor;
        // Apply smooth swing warp on off-beat 8th notes around frac = 0.5
        let swung_frac = if (swing - 0.5).abs() > 1e-6 {
            if frac < 0.5 {
                (frac / 0.5) * swing
            } else {
                swing + ((frac - 0.5) / 0.5) * (1.0 - swing)
            }
        } else {
            frac
        };
        let nominal_sec = (b_floor + swung_frac) * beat_sec;
        let idx = ((nominal_sec / dt).round() as usize).min(steps);
        for i in 0..n {
            // Negative phase lag => onset occurs later in time (`t = t_nom - dev / omega_0`)
            let t_real = (nominal_sec - history_dev[i][idx] / omega_0).max(0.0);
            onsets_sec[i].push(t_real);
        }
    }

    KuramotoGrooveResult {
        onsets_sec,
        mean_order_parameter: order_sum / steps as f64,
    }
}

/// Continuous Ornstein–Uhlenbeck humanization model for percussion strike landing coordinates
/// `(r, theta)` and velocity across consecutive hits.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StrikeHumanizeSpec {
    pub base_r: f64,
    pub base_theta: f64,
    pub base_vel: f64,
    pub r_sigma: f64,
    pub theta_sigma: f64,
    pub vel_sigma: f64,
    /// OU mean-reversion rate (1/s); smaller = longer wrist-position memory across hits.
    pub ou_theta_hz: f64,
    pub seed: u64,
}

/// Realized humanized physical strike parameters at a single onset.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HumanizedStrike {
    pub time_sec: f64,
    pub radius: f64,
    pub angle_rad: f64,
    pub velocity: f64,
}

/// Generate temporally correlated `(r, theta, velocity)` strike variations using Kerf's exact
/// Gillespie Ornstein–Uhlenbeck process ([`crate::synth::OuDrift`]).
pub fn humanize_strikes(spec: &StrikeHumanizeSpec, onsets_sec: &[f64]) -> Vec<HumanizedStrike> {
    if onsets_sec.is_empty() {
        return Vec::new();
    }
    let avg_dt = if onsets_sec.len() >= 2 {
        ((onsets_sec[onsets_sec.len() - 1] - onsets_sec[0]) / (onsets_sec.len() - 1) as f64)
            .clamp(0.02, 2.0)
    } else {
        0.25
    };
    let mut ou_r = OuDrift::new(spec.ou_theta_hz, spec.r_sigma, avg_dt, spec.seed ^ 0x1111);
    let mut ou_th = OuDrift::new(
        spec.ou_theta_hz,
        spec.theta_sigma,
        avg_dt,
        spec.seed ^ 0x2222,
    );
    let mut ou_v = OuDrift::new(
        spec.ou_theta_hz * 1.4,
        spec.vel_sigma,
        avg_dt,
        spec.seed ^ 0x3333,
    );

    onsets_sec
        .iter()
        .map(|&t| HumanizedStrike {
            time_sec: t,
            radius: (spec.base_r + ou_r.step()).clamp(0.01, 0.96),
            angle_rad: spec.base_theta + ou_th.step(),
            velocity: (spec.base_vel + ou_v.step()).max(0.05),
        })
        .collect()
}

/// Re-amp a recorded mono audio signal (`input_mono`, 48 kHz) directly into an Atom-4 `FlowSource`
/// (`flow_source_id`) of any declarative 5-Atom [`AtomicGraphSpec`], returning 48 kHz stereo PCM.
pub fn reamp_audio_through_graph(
    spec: &AtomicGraphSpec,
    input_mono: &[f64],
    flow_source_id: usize,
    input_gain: f64,
) -> Result<Vec<f32>, String> {
    let mut compiled = CompiledAtomicGraph::compile(spec)?;
    let mut out = vec![0.0f32; input_mono.len() * CHANNELS];
    compiled.render_block_reamp(input_mono, flow_source_id, input_gain, &mut out);
    Ok(out)
}

/// Physical parameter search bound for [`match_timbre`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimbreParamBound {
    pub name: String,
    pub min: f64,
    pub max: f64,
    /// When true, search uniformly in log space (recommended for frequencies, stiffness, decay).
    #[serde(default)]
    pub log_scale: bool,
}

impl TimbreParamBound {
    #[inline]
    pub fn decode(&self, u: f64) -> f64 {
        let t = u.clamp(0.0, 1.0);
        if self.log_scale && self.min > 0.0 && self.max > self.min {
            (self.min.ln() + t * (self.max.ln() - self.min.ln())).exp()
        } else {
            self.min + t * (self.max - self.min)
        }
    }
}

/// Configuration for automatic physical-parameter timbre matching ([`match_timbre`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimbreMatchConfig {
    /// Duration (seconds) rendered per candidate evaluation.
    pub duration_sec: f64,
    /// Population size $\lambda$ per Separable CMA-ES generation (parallelized via `rayon`).
    pub population: usize,
    /// Number of CMA-ES generations.
    pub generations: usize,
    /// Number of deterministic coordinate-search local polish sweeps after CMA-ES.
    pub local_polish_iters: usize,
    /// Weight on 1D Optimal-Transport `ERB-W1` spectral distance.
    pub erb_w1_weight: f64,
    /// Weight on 24-dim multi-scale temporal modulation scattering L2 distance.
    pub mod_weight: f64,
    /// Weight on perceptual brightness/attack/decay/roughness/low-end descriptor distance.
    pub descriptor_weight: f64,
    /// Optional weight on Phase 6A unbiased 1D Debiased Sinkhorn Divergence $S_\varepsilon$
    /// over ERB spectral mass (`0.0` disables Sinkhorn; e.g. `1.5` blends with ERB-W1).
    #[serde(default)]
    pub sinkhorn_weight: f64,
    /// Entropic regularization $\varepsilon$ for Debiased Sinkhorn Divergence (default `0.02`).
    #[serde(default = "default_sinkhorn_eps")]
    pub sinkhorn_eps: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

fn default_sinkhorn_eps() -> f64 {
    0.02
}

impl Default for TimbreMatchConfig {
    fn default() -> Self {
        Self {
            duration_sec: 0.35,
            population: 12,
            generations: 14,
            local_polish_iters: 4,
            erb_w1_weight: 4.0,
            mod_weight: 1.2,
            descriptor_weight: 0.8,
            sinkhorn_weight: 0.0,
            sinkhorn_eps: 0.02,
            seed: 0xC4A3_5EED_2026_0003,
        }
    }
}

/// Output of [`match_timbre`] containing recovered physical parameters and convergence diagnostics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimbreMatchResult {
    pub best_params: Vec<f64>,
    pub erb_w1: f64,
    pub total_loss: f64,
    pub evaluations: usize,
    pub history_best_loss: Vec<f64>,
    pub matched_fingerprint: AcousticFingerprint,
}

fn timbre_loss(
    target: &AcousticFingerprint,
    cand: &AcousticFingerprint,
    cfg: &TimbreMatchConfig,
) -> (f64, f64) {
    let w1 = erb_w1_slices(&target.erb_spectrum, &cand.erb_spectrum);
    let mod_sq: f64 = target
        .mod_scattering
        .iter()
        .zip(cand.mod_scattering.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let mod_d = (mod_sq / target.mod_scattering.len().max(1) as f64).sqrt();
    let desc_d = ((target.brightness - cand.brightness).powi(2)
        + (target.attack_sharpness - cand.attack_sharpness).powi(2)
        + ((target.decay_sec - cand.decay_sec) * 0.5).powi(2)
        + (target.roughness - cand.roughness).powi(2)
        + (target.low_end - cand.low_end).powi(2))
    .sqrt();
    let sinkhorn = if cfg.sinkhorn_weight > 0.0 {
        let b = target.erb_spectrum.len().min(cand.erb_spectrum.len());
        let p: Vec<f64> = target.erb_spectrum[..b]
            .iter()
            .map(|&v| v.max(0.0))
            .collect();
        let q: Vec<f64> = cand.erb_spectrum[..b].iter().map(|&v| v.max(0.0)).collect();
        let mut cost = vec![0.0; b * b];
        let inv_b = 1.0 / (b.saturating_sub(1).max(1) as f64);
        for i in 0..b {
            for j in 0..b {
                let d = (i as f64 - j as f64) * inv_b;
                cost[i * b + j] = d * d;
            }
        }
        let (s_div, _) = crate::atomic::adjoint::debiased_sinkhorn_divergence_and_grad(
            &q,
            &p,
            &cost,
            cfg.sinkhorn_eps.max(1e-3),
            40,
        );
        s_div.max(0.0)
    } else {
        0.0
    };
    let total = cfg.erb_w1_weight * w1
        + cfg.mod_weight * mod_d
        + cfg.descriptor_weight * desc_d
        + cfg.sinkhorn_weight * sinkhorn;
    (total, w1)
}

/// Automatically recover physical parameters of any parameterized 5-Atom graph `build_spec(&params)`
/// to match a reference 48 kHz stereo waveform `target_stereo`.
///
/// Uses **Separable CMA-ES** (diagonal covariance adaptation with cumulative step-size control,
/// Ros & Hansen 2008) parallelized across `rayon`, followed by deterministic coordinate pattern
/// polish, minimizing `ERB-W1` Optimal Transport + temporal modulation scattering distance.
pub fn match_timbre<F>(
    target_stereo: &[f32],
    bounds: &[TimbreParamBound],
    cfg: &TimbreMatchConfig,
    build_spec: F,
) -> Result<TimbreMatchResult, String>
where
    F: Fn(&[f64]) -> AtomicGraphSpec + Sync,
{
    let dim = bounds.len();
    if dim == 0 {
        return Err("match_timbre requires at least 1 parameter bound".to_owned());
    }
    if target_stereo.len() < CHANNELS * 64 {
        return Err("match_timbre target_stereo buffer is too short".to_owned());
    }

    let target_fp = extract_fingerprint(target_stereo);
    let lambda = cfg.population.max(4);
    let mu = (lambda / 2).max(2);

    // Log-linear recombination weights w_i summing to 1.
    let raw_w: Vec<f64> = (0..mu)
        .map(|i| ((mu as f64 + 0.5).ln() - ((i + 1) as f64).ln()).max(0.0))
        .collect();
    let w_sum: f64 = raw_w.iter().sum::<f64>().max(1e-12);
    let weights: Vec<f64> = raw_w.iter().map(|w| w / w_sum).collect();
    let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();

    let d = dim as f64;
    let c_sigma = (mu_eff + 2.0) / (d + mu_eff + 5.0);
    let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (d + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
    let c_c = (4.0 + mu_eff / d) / (d + 4.0 + 2.0 * mu_eff / d);
    let c_1 = 2.0 / ((d + 1.3).powi(2) + mu_eff);
    let c_mu = (2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((d + 2.0).powi(2) + mu_eff)).min(1.0 - c_1);
    let chi_n = d.sqrt() * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d));

    let mut mean = vec![0.5f64; dim];
    let mut diag_c = vec![1.0f64; dim];
    let mut p_sigma = vec![0.0f64; dim];
    let mut p_c = vec![0.0f64; dim];
    let mut sigma = 0.28f64;
    let mut rng = Rng::new(cfg.seed);

    let eval_u = |u: &[f64]| -> Result<(f64, f64, AcousticFingerprint), String> {
        let params: Vec<f64> = bounds
            .iter()
            .zip(u.iter())
            .map(|(b, &ui)| b.decode(ui))
            .collect();
        let spec = build_spec(&params);
        let pcm = render_atomic_graph(&spec, cfg.duration_sec)?;
        let fp = extract_fingerprint(&pcm);
        let (loss, w1) = timbre_loss(&target_fp, &fp, cfg);
        Ok((loss, w1, fp))
    };

    let mut best_u = mean.clone();
    let (mut best_loss, mut best_w1, mut best_fp) = eval_u(&best_u)?;
    let mut evaluations = 1usize;
    let mut history_best_loss = Vec::with_capacity(cfg.generations + 1);
    history_best_loss.push(best_loss);

    for _gen in 0..cfg.generations {
        let diag_d: Vec<f64> = diag_c.iter().map(|c| c.clamp(1e-4, 16.0).sqrt()).collect();
        // Pre-draw all z_k deterministically on the main thread so rayon parallelism is bit-exact!
        let mut zs = Vec::with_capacity(lambda);
        let mut us = Vec::with_capacity(lambda);
        for _ in 0..lambda {
            let mut z = vec![0.0; dim];
            let mut u = vec![0.0; dim];
            for j in 0..dim {
                let g = rng.normal();
                z[j] = g;
                u[j] = (mean[j] + sigma * diag_d[j] * g).clamp(0.0, 1.0);
            }
            zs.push(z);
            us.push(u);
        }

        let evals: Vec<Result<(f64, f64, AcousticFingerprint), String>> =
            us.par_iter().map(|u| eval_u(u)).collect();
        evaluations += lambda;

        let mut scored = Vec::with_capacity(lambda);
        for (idx, res) in evals.into_iter().enumerate() {
            let (loss, w1, fp) = res?;
            if loss < best_loss {
                best_loss = loss;
                best_w1 = w1;
                best_u = us[idx].clone();
                best_fp = fp;
            }
            scored.push((loss, idx));
        }
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Update mean & sep-CMA-ES evolution paths.
        let mut new_mean = vec![0.0; dim];
        let mut z_mean = vec![0.0; dim];
        for (rank, &(_, idx)) in scored.iter().take(mu).enumerate() {
            let w = weights[rank];
            for j in 0..dim {
                new_mean[j] += w * us[idx][j];
                z_mean[j] += w * zs[idx][j];
            }
        }
        let mut p_sig_norm2 = 0.0;
        let cs_factor = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        for j in 0..dim {
            p_sigma[j] = (1.0 - c_sigma) * p_sigma[j] + cs_factor * z_mean[j];
            p_sig_norm2 += p_sigma[j] * p_sigma[j];
        }
        let p_sig_norm = p_sig_norm2.sqrt();
        let cc_factor = (c_c * (2.0 - c_c) * mu_eff).sqrt();
        for j in 0..dim {
            let step_j = (new_mean[j] - mean[j]) / sigma.max(1e-6);
            p_c[j] = (1.0 - c_c) * p_c[j] + cc_factor * step_j;
            let mut rank_mu = 0.0;
            for (rank, &(_, idx)) in scored.iter().take(mu).enumerate() {
                let dz = (us[idx][j] - mean[j]) / sigma.max(1e-6);
                rank_mu += weights[rank] * dz * dz;
            }
            diag_c[j] = ((1.0 - c_1 - c_mu) * diag_c[j] + c_1 * p_c[j] * p_c[j] + c_mu * rank_mu)
                .clamp(1e-4, 4.0);
        }
        mean = new_mean;
        sigma = (sigma * ((c_sigma / d_sigma) * (p_sig_norm / chi_n - 1.0)).exp()).clamp(0.01, 0.5);
        history_best_loss.push(best_loss);
    }

    // Deterministic coordinate pattern polish around best_u (tightens final ERB-W1).
    let mut step = 0.05;
    for _ in 0..cfg.local_polish_iters {
        let mut probes = Vec::with_capacity(dim * 2);
        for j in 0..dim {
            for sgn in [-1.0, 1.0] {
                let mut u = best_u.clone();
                u[j] = (u[j] + sgn * step).clamp(0.0, 1.0);
                probes.push(u);
            }
        }
        let res: Vec<Result<(f64, f64, AcousticFingerprint), String>> =
            probes.par_iter().map(|u| eval_u(u)).collect();
        evaluations += probes.len();
        let mut improved = false;
        for (u, r) in probes.into_iter().zip(res) {
            let (loss, w1, fp) = r?;
            if loss < best_loss {
                best_loss = loss;
                best_w1 = w1;
                best_u = u;
                best_fp = fp;
                improved = true;
            }
        }
        if !improved {
            step *= 0.5;
        }
    }

    let best_params = bounds
        .iter()
        .zip(best_u.iter())
        .map(|(b, &ui)| b.decode(ui))
        .collect();

    Ok(TimbreMatchResult {
        best_params,
        erb_w1: best_w1,
        total_loss: best_loss,
        evaluations,
        history_best_loss,
        matched_fingerprint: best_fp,
    })
}

/// Gradient-based physical modal parameter recovery wired directly to Phase 6A
/// [`crate::atomic::SymplecticModalAdjoint`] (exact discrete symplectic IFT backpropagation)
/// with Adam optimization on waveform L2 loss.
pub fn match_modal_timbre_adjoint(
    solver: &crate::atomic::SymplecticModalAdjoint,
    target_audio: &[f64],
    init: &crate::atomic::SymplecticAdjointParams,
    drive: &[f64],
    dt: f64,
    iters: usize,
    lr: f64,
) -> (crate::atomic::SymplecticAdjointParams, Vec<f64>) {
    let n = target_audio.len().min(drive.len());
    let mut params = init.clone();
    let k = params.omega.len();
    let r = params.airy_sqrt_c.len();
    let (mut m_w, mut v_w) = (vec![0.0; k], vec![0.0; k]);
    let (mut m_s, mut v_s) = (vec![0.0; k], vec![0.0; k]);
    let (mut m_a, mut v_a) = (vec![0.0; r], vec![0.0; r]);
    let (mut m_i, mut v_i) = (0.0, 0.0);
    let mut history = Vec::with_capacity(iters);
    let (b1, b2, eps): (f64, f64, f64) = (0.9, 0.999, 1e-8);

    for step in 1..=iters.max(1) {
        let (audio, trace) = solver.forward(&params, &drive[..n], dt, true);
        let mut d_audio = vec![0.0; n];
        let mut loss = 0.0;
        let inv_n = 1.0 / (n.max(1) as f64);
        for t in 0..n {
            let err = audio[t] - target_audio[t];
            loss += 0.5 * err * err * inv_n;
            d_audio[t] = err * inv_n;
        }
        history.push(loss);
        let g = solver.backward(&params, &trace, &d_audio, dt);
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);

        for j in 0..k {
            m_w[j] = b1 * m_w[j] + (1.0 - b1) * g.d_omega[j];
            v_w[j] = b2 * v_w[j] + (1.0 - b2) * g.d_omega[j] * g.d_omega[j];
            let step_w = (m_w[j] / bc1) / ((v_w[j] / bc2).sqrt() + eps);
            params.omega[j] = (params.omega[j] - lr * 50.0 * step_w).max(50.0);

            m_s[j] = b1 * m_s[j] + (1.0 - b1) * g.d_sigma[j];
            v_s[j] = b2 * v_s[j] + (1.0 - b2) * g.d_sigma[j] * g.d_sigma[j];
            let step_s = (m_s[j] / bc1) / ((v_s[j] / bc2).sqrt() + eps);
            params.sigma[j] = (params.sigma[j] - lr * 2.0 * step_s).clamp(0.1, 200.0);
        }
        for ri in 0..r {
            m_a[ri] = b1 * m_a[ri] + (1.0 - b1) * g.d_airy_sqrt_c[ri];
            v_a[ri] = b2 * v_a[ri] + (1.0 - b2) * g.d_airy_sqrt_c[ri] * g.d_airy_sqrt_c[ri];
            let step_a = (m_a[ri] / bc1) / ((v_a[ri] / bc2).sqrt() + eps);
            params.airy_sqrt_c[ri] = (params.airy_sqrt_c[ri] - lr * step_a).max(0.0);
        }
        m_i = b1 * m_i + (1.0 - b1) * g.d_tanh_i_sat;
        v_i = b2 * v_i + (1.0 - b2) * g.d_tanh_i_sat * g.d_tanh_i_sat;
        params.tanh_i_sat =
            (params.tanh_i_sat - lr * (m_i / bc1) / ((v_i / bc2).sqrt() + eps)).max(0.05);
    }
    (params, history)
}
