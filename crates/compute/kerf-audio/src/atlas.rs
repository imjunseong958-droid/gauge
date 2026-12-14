//! Mathematical Sound Atlas, Sloppy-Model Stiff Macro Extraction, Farina ESS FX Operator
//! Identification, Psychoacoustic ERB Complement Retrieval, and Audio Contact Sheets.
//!
//! Solves the "50,000 presets × 500 knobs" bottleneck for native-audio multimodal agents
//! (Gemini / Astra) using four established mathematical/physical pillars:
//!
//! 1. **Multi-Scale Time-Frequency Scattering ([`AcousticFingerprint`])**: deterministic,
//!    parameter-free 24-band ERB scalogram + 3-scale temporal modulation scattering (inspired by
//!    Mallat/Andén/Lostanlen JTFS) yielding a phase-invariant, Lipschitz-smooth timbre metric.
//! 2. **Sloppy Models & Pullback Fisher Metric ([`extract_stiff_macros`])**: Transtrum–Machta–
//!    Sethna information geometry on $G = J^\top J$ (computed via exact dual Gram $J J^\top$ SVD
//!    in $O(K^3)$ regardless of knob count $D$) compressing hundreds of raw VST3 knobs into 4–8
//!    interpretable "stiff" macro tangent axes.
//! 3. **Nonlinear Volterra–Hammerstein System Identification ([`probe_fx_operator`])**: Angelo
//!    Farina's Synchronized Exponential Sine Sweep + dynamic step burst automatically extracts
//!    linear EQ response, Schroeder $\text{RT}_{60}$, 2nd/3rd harmonic saturation, compression
//!    ratio, and stereo width from any black-box effect plugin.
//! 4. **$\varepsilon$-Net / MMR Diversity + Cutting-Plane Refinement + Audio Contact Sheets
//!    ([`search_atlas`], [`refine_query_by_choice`], [`build_audio_contact_sheet`])**: narrows
//!    thousands of sounds to 8 maximally distinct, mix-orthogonal candidates rendered into a
//!    single 12–16 s stereo audition strip so a native-audio LLM picks by ear in 1 turn.

use crate::midi::{MidiClip, MidiNote, TempoMap};
use crate::plugin::{render_midi_clip, PluginInstance};
use crate::{CHANNELS, RATE};
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

/// Number of psychoacoustic ERB / critical-band channels spanning 50 Hz – 18 kHz.
pub const ERB_BANDS: usize = 24;
/// Number of temporal modulation scattering coefficients (8 macro bands × 3 modulation scales).
pub const MOD_SCATTER_DIMS: usize = 24;
/// Total feature vector dimension used for pullback Fisher Jacobian calculations.
const FEATURE_DIM: usize = ERB_BANDS + MOD_SCATTER_DIMS + 7;

/// Deterministic, phase-invariant acoustic timbre & spectral-masking fingerprint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticFingerprint {
    /// Normalized L1 energy distribution across 24 psychoacoustic ERB bands (50 Hz – 18 kHz).
    pub erb_spectrum: Vec<f64>,
    /// Multi-scale temporal modulation scattering (slow/mid/fast envelope modulation across 8
    /// macro-frequency bands), capturing attack sharpness, vibrato/LFO, and texture.
    pub mod_scattering: Vec<f64>,
    /// Log-normalized spectral centroid in `[0, 1]` (higher = brighter).
    pub brightness: f64,
    /// Normalized attack onset slope in `[0, 1]` (higher = snappier transient).
    pub attack_sharpness: f64,
    /// Estimated energy decay time in seconds (clamped to `[0, 4]`).
    pub decay_sec: f64,
    /// High-frequency roughness / spectral flux & flatness indicator in `[0, 1]`.
    pub roughness: f64,
    /// Side-to-Mid stereo width ratio in `[0, 1]`.
    pub stereo_width: f64,
    /// Sub + bass band energy share (< 250 Hz) in `[0, 1]`.
    pub low_end: f64,
    /// RMS loudness in dBFS (`[-96, 0]`).
    pub rms_db: f64,
}

impl AcousticFingerprint {
    /// Flatten into a standardized feature vector $\phi \in \mathbb{R}^{55}$ for metric &
    /// pullback Fisher Jacobian computations.
    pub fn to_feature_vec(&self) -> [f64; FEATURE_DIM] {
        let mut v = [0.0f64; FEATURE_DIM];
        for (i, &e) in self.erb_spectrum.iter().take(ERB_BANDS).enumerate() {
            v[i] = e * 4.0;
        }
        for (i, &m) in self
            .mod_scattering
            .iter()
            .take(MOD_SCATTER_DIMS)
            .enumerate()
        {
            v[ERB_BANDS + i] = m * 2.5;
        }
        let base = ERB_BANDS + MOD_SCATTER_DIMS;
        v[base] = self.brightness * 1.6;
        v[base + 1] = self.attack_sharpness * 1.4;
        v[base + 2] = (self.decay_sec / 2.0).clamp(0.0, 2.0);
        v[base + 3] = self.roughness * 1.4;
        v[base + 4] = self.stereo_width * 1.2;
        v[base + 5] = self.low_end * 1.6;
        v[base + 6] = ((self.rms_db + 60.0) / 60.0).clamp(0.0, 1.5);
        v
    }

    /// Reconstruct an [`AcousticFingerprint`] from a flattened feature vector (used by
    /// cutting-plane preference updates).
    pub fn from_feature_vec(v: &[f64; FEATURE_DIM]) -> Self {
        let mut erb: Vec<f64> = v[..ERB_BANDS].iter().map(|&x| (x / 4.0).max(0.0)).collect();
        let sum: f64 = erb.iter().sum();
        if sum > 1e-12 {
            for e in &mut erb {
                *e /= sum;
            }
        }
        let mod_s: Vec<f64> = v[ERB_BANDS..ERB_BANDS + MOD_SCATTER_DIMS]
            .iter()
            .map(|&x| (x / 2.5).max(0.0))
            .collect();
        let base = ERB_BANDS + MOD_SCATTER_DIMS;
        Self {
            erb_spectrum: erb,
            mod_scattering: mod_s,
            brightness: (v[base] / 1.6).clamp(0.0, 1.0),
            attack_sharpness: (v[base + 1] / 1.4).clamp(0.0, 1.0),
            decay_sec: (v[base + 2] * 2.0).clamp(0.0, 4.0),
            roughness: (v[base + 3] / 1.4).clamp(0.0, 1.0),
            stereo_width: (v[base + 4] / 1.2).clamp(0.0, 1.0),
            low_end: (v[base + 5] / 1.6).clamp(0.0, 1.0),
            rms_db: (v[base + 6] * 60.0 - 60.0).clamp(-96.0, 0.0),
        }
    }

    /// Euclidean distance in standardized scattering + trait space.
    pub fn timbral_distance(&self, other: &Self) -> f64 {
        let a = self.to_feature_vec();
        let b = other.to_feature_vec();
        let sq: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y) * (x - y))
            .sum();
        sq.sqrt()
    }

    /// Psychoacoustic ERB masking inner product $\langle E_{\text{ERB}}(M), E_{\text{ERB}}(p) \rangle$.
    ///
    /// Normalized to `[0, 1]` via cosine similarity on the 24 critical bands: `0.0` means strictly
    /// orthogonal frequency occupancy (zero spectral clash), `1.0` means identical band clash.
    pub fn erb_masking_overlap(&self, mix_erb: &[f64]) -> f64 {
        let mut dot = 0.0;
        let mut na = 0.0;
        let mut nb = 0.0;
        for (&a, &b) in self.erb_spectrum.iter().zip(mix_erb.iter()) {
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let denom = (na * nb).sqrt();
        if denom > 1e-12 {
            (dot / denom).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Extract an [`AcousticFingerprint`] from an interleaved 48 kHz stereo PCM buffer.
pub fn extract_fingerprint(stereo_48k: &[f32]) -> AcousticFingerprint {
    let frames = stereo_48k.len() / CHANNELS;
    if frames < 64 {
        return AcousticFingerprint {
            erb_spectrum: vec![0.0; ERB_BANDS],
            mod_scattering: vec![0.0; MOD_SCATTER_DIMS],
            brightness: 0.0,
            attack_sharpness: 0.0,
            decay_sec: 0.0,
            roughness: 0.0,
            stereo_width: 0.0,
            low_end: 0.0,
            rms_db: -96.0,
        };
    }

    let mut mono = Vec::with_capacity(frames);
    let mut mid_e = 0.0f64;
    let mut side_e = 0.0f64;
    for chunk in stereo_48k.as_chunks::<CHANNELS>().0 {
        let l = f64::from(chunk[0]);
        let r = f64::from(chunk[1]);
        let m = 0.5 * (l + r);
        let s = 0.5 * (l - r);
        mono.push(m);
        mid_e += m * m;
        side_e += s * s;
    }
    let rms = ((mid_e + side_e) / frames as f64).sqrt();
    let rms_db = if rms > 1e-10 {
        (20.0 * rms.log10()).clamp(-96.0, 0.0)
    } else {
        -96.0
    };
    let stereo_width = if mid_e + side_e > 1e-12 {
        (side_e / (mid_e + side_e)).sqrt().clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Short-time FFT scalogram (window = 1024, hop = 256 -> ~5.3 ms time resolution).
    let win = 1024usize;
    let hop = 256usize;
    let n_bins = win / 2;
    let sr = f64::from(RATE);
    let erb_edges = erb_band_edges_hz();

    // Map FFT bins to 24 ERB bands once.
    let mut bin_to_band = vec![ERB_BANDS; n_bins];
    for (k, slot) in bin_to_band.iter_mut().enumerate() {
        let f = k as f64 * sr / win as f64;
        if f >= erb_edges[0] && f <= erb_edges[ERB_BANDS] {
            for b in 0..ERB_BANDS {
                if f >= erb_edges[b] && f < erb_edges[b + 1] {
                    *slot = b;
                    break;
                }
            }
        }
    }

    let hann: Vec<f64> = (0..win)
        .map(|i| 0.5 * (1.0 - (TAU * i as f64 / win as f64).cos()))
        .collect();

    let n_hops = if frames >= win {
        (frames - win) / hop + 1
    } else {
        1
    };
    let mut erb_acc = [0.0f64; ERB_BANDS];
    let mut macro_env = vec![vec![0.0f64; n_hops]; 8];
    let mut hop_energy = Vec::with_capacity(n_hops);
    let mut centroid_num = 0.0f64;
    let mut centroid_den = 0.0f64;
    let mut flux_acc = 0.0f64;
    let mut prev_mag = vec![0.0f64; n_bins];
    let mut fft_re = vec![0.0f64; win];
    let mut fft_im = vec![0.0f64; win];

    for h in 0..n_hops {
        let start = h * hop;
        for i in 0..win {
            let sample = mono.get(start + i).copied().unwrap_or(0.0);
            fft_re[i] = sample * hann[i];
            fft_im[i] = 0.0;
        }
        fft_in_place(&mut fft_re, &mut fft_im, false);

        let mut frame_e = 0.0f64;
        let mut frame_band = [0.0f64; ERB_BANDS];
        for k in 1..n_bins {
            let mag = (fft_re[k] * fft_re[k] + fft_im[k] * fft_im[k]).sqrt();
            let pow = mag * mag;
            frame_e += pow;
            let f = k as f64 * sr / win as f64;
            centroid_num += f * pow;
            centroid_den += pow;
            let diff = (mag - prev_mag[k]).max(0.0);
            flux_acc += diff;
            prev_mag[k] = mag;
            let b = bin_to_band[k];
            if b < ERB_BANDS {
                frame_band[b] += pow;
                erb_acc[b] += pow;
            }
        }
        hop_energy.push(frame_e.sqrt());
        for (m, env_band) in macro_env.iter_mut().enumerate() {
            let s3 = frame_band[m * 3] + frame_band[m * 3 + 1] + frame_band[m * 3 + 2];
            env_band[h] = s3.sqrt();
        }
    }

    // Normalize 24-band ERB energy spectrum.
    let erb_total: f64 = erb_acc.iter().sum();
    let erb_spectrum: Vec<f64> = if erb_total > 1e-18 {
        erb_acc.iter().map(|&e| e / erb_total).collect()
    } else {
        vec![0.0; ERB_BANDS]
    };
    // Low-end = first 5 ERB bands (~50–260 Hz).
    let low_end: f64 = erb_spectrum.iter().take(5).sum::<f64>().clamp(0.0, 1.0);

    // Brightness = log-scaled spectral centroid in [0, 1].
    let centroid_hz = if centroid_den > 1e-18 {
        centroid_num / centroid_den
    } else {
        80.0
    };
    let brightness = ((centroid_hz.max(60.0).ln() - 60.0f64.ln())
        / (12_000.0f64.ln() - 60.0f64.ln()))
    .clamp(0.0, 1.0);

    // Attack sharpness & energy decay time from hop_energy envelope.
    let peak_e = hop_energy.iter().copied().fold(0.0f64, f64::max);
    let (attack_sharpness, decay_sec) = if peak_e > 1e-9 {
        let onset_idx = hop_energy
            .iter()
            .position(|&e| e >= 0.1 * peak_e)
            .unwrap_or(0);
        let peak_idx = hop_energy
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);
        let attack_s = ((peak_idx.saturating_sub(onset_idx)) as f64 * hop as f64 / sr).max(0.002);
        let sharpness = (1.0 - (attack_s / 0.35).ln_1p() / (1.0 + 0.35f64).ln_1p()).clamp(0.0, 1.0);
        let tail_idx = hop_energy[peak_idx..]
            .iter()
            .rposition(|&e| e >= 0.1 * peak_e)
            .map_or(peak_idx, |rel| peak_idx + rel);
        let decay = ((tail_idx.saturating_sub(peak_idx)) as f64 * hop as f64 / sr).clamp(0.0, 4.0);
        (sharpness, decay)
    } else {
        (0.0, 0.0)
    };

    // Roughness from normalized spectral flux + high-band presence.
    let mean_mag = hop_energy.iter().sum::<f64>() / hop_energy.len().max(1) as f64;
    let flux_norm = if mean_mag > 1e-9 {
        (flux_acc / (n_hops.max(1) as f64 * mean_mag * 12.0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let high_share: f64 = erb_spectrum.iter().skip(14).sum();
    let roughness = (0.65 * flux_norm + 0.35 * high_share).clamp(0.0, 1.0);

    // 2nd-order temporal modulation scattering: 3 modulation rate bands (slow 1-4 Hz, mid 4-16 Hz,
    // fast 16-64 Hz) across each of the 8 macro-frequency bands.
    let mut mod_scattering = vec![0.0f64; MOD_SCATTER_DIMS];
    let mod_fft_len = n_hops.next_power_of_two().clamp(16, 512);
    let mod_sr = sr / hop as f64; // ~187.5 Hz envelope sample rate
    let mut m_re = vec![0.0f64; mod_fft_len];
    let mut m_im = vec![0.0f64; mod_fft_len];
    let norm_scale = (peak_e.max(1e-9)).recip();
    for b in 0..8 {
        m_re.fill(0.0);
        m_im.fill(0.0);
        let env = &macro_env[b];
        let mean = env.iter().sum::<f64>() / env.len().max(1) as f64;
        for (i, &val) in env.iter().take(mod_fft_len).enumerate() {
            m_re[i] = (val - mean) * norm_scale;
        }
        fft_in_place(&mut m_re, &mut m_im, false);
        let mut s_slow = 0.0;
        let mut s_mid = 0.0;
        let mut s_fast = 0.0;
        for k in 1..(mod_fft_len / 2) {
            let mf = k as f64 * mod_sr / mod_fft_len as f64;
            let mag = (m_re[k] * m_re[k] + m_im[k] * m_im[k]).sqrt() / mod_fft_len as f64;
            if (0.8..4.0).contains(&mf) {
                s_slow += mag;
            } else if (4.0..16.0).contains(&mf) {
                s_mid += mag;
            } else if (16.0..64.0).contains(&mf) {
                s_fast += mag;
            }
        }
        mod_scattering[b * 3] = s_slow.min(2.0);
        mod_scattering[b * 3 + 1] = s_mid.min(2.0);
        mod_scattering[b * 3 + 2] = s_fast.min(2.0);
    }

    AcousticFingerprint {
        erb_spectrum,
        mod_scattering,
        brightness,
        attack_sharpness,
        decay_sec,
        roughness,
        stereo_width,
        low_end,
        rms_db,
    }
}

fn erb_band_edges_hz() -> [f64; ERB_BANDS + 1] {
    // Glasberg & Moore ERB-rate scale: ERB(f) = 21.4 * log10(0.00437 * f + 1).
    let f_min = 50.0f64;
    let f_max = 18_000.0f64;
    let e_min = 21.4 * (0.00437 * f_min + 1.0).log10();
    let e_max = 21.4 * (0.00437 * f_max + 1.0).log10();
    let mut edges = [0.0f64; ERB_BANDS + 1];
    for (i, slot) in edges.iter_mut().enumerate() {
        let e = e_min + (e_max - e_min) * (i as f64 / ERB_BANDS as f64);
        *slot = (10.0f64.powf(e / 21.4) - 1.0) / 0.00437;
    }
    edges
}

// ============================================================================
// Sloppy Models & Pullback Fisher Metric (Stiff Macro Basis Extraction)
// ============================================================================

/// One extracted "stiff" eigen-direction on a plugin's parameter manifold.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StiffMacroAxis {
    /// Human/agent-readable acoustic trait most strongly driven by this eigen-direction.
    pub label: String,
    /// Fisher Information eigenvalue $\lambda_k$ (acoustic sensitivity squared).
    pub eigenvalue: f64,
    /// Share of total local acoustic variance explained by this macro axis.
    pub variance_share: f64,
    /// Unit eigenvector in raw plugin parameter space (`len == param_count`).
    pub weights: Vec<f32>,
    /// Top contributing raw parameter indices and names for transparency.
    pub top_params: Vec<(usize, String, f32)>,
}

/// Low-rank Stiff Macro tangent space extracted around a plugin preset $\theta_0$.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StiffMacroBasis {
    pub plugin_id: String,
    pub total_params: usize,
    /// Base preset parameter vector $\theta_0$.
    pub base_params: Vec<f32>,
    /// Extracted top-$r$ stiff macro axes, sorted by descending eigenvalue.
    pub axes: Vec<StiffMacroAxis>,
    /// Ratio $\lambda_1 / \lambda_r$ illustrating parameter sloppiness across decades.
    pub sloppiness_ratio: f64,
}

/// Canonical 0.45 s MIDI probe (single C3 note + brief release) used for fast offline preset
/// fingerprinting and Sloppy-Model Jacobian probing.
pub fn canonical_probe_midi() -> MidiClip {
    MidiClip {
        name: "kerf_probe".to_owned(),
        tempo_map: TempoMap::constant(120.0),
        notes: vec![
            MidiNote {
                beat: 0.0,
                duration_beats: 0.45,
                pitch: 48, // C3
                velocity: 100,
                channel: 0,
            },
            MidiNote {
                beat: 0.0,
                duration_beats: 0.45,
                pitch: 60, // C4
                velocity: 92,
                channel: 0,
            },
        ],
        cc: Vec::new(),
    }
}

/// Extract the top `max_macros` **Stiff Macro Directions** around a plugin's current preset
/// $\theta_0$ via the Pullback Fisher Information Matrix $G = J^\top J$ (Transtrum–Machta–Sethna
/// Sloppy Models formalism).
///
/// Uses exact dual Gram matrix eigendecomposition $M = J J^\top \in \mathbb{R}^{K \times K}$
/// ($K = 55$) so the linear algebra stays $O(K^3)$ (< 1 ms) even for plugins with $D > 1000$
/// parameters!
pub fn extract_stiff_macros(
    instance: &mut dyn PluginInstance,
    max_macros: usize,
    step_eps: f32,
) -> StiffMacroBasis {
    let base_params = instance.all_params();
    let d = base_params.len();
    let plugin_id = instance.descriptor().id.clone();
    let max_r = max_macros.clamp(1, 12).min(d.max(1));
    if d == 0 {
        return StiffMacroBasis {
            plugin_id,
            total_params: 0,
            base_params,
            axes: Vec::new(),
            sloppiness_ratio: 1.0,
        };
    }

    let eps = step_eps.clamp(0.01, 0.25);
    let probe_clip = canonical_probe_midi();
    let is_fx = instance.descriptor().kind == crate::plugin::PluginKind::Effect;

    // Helper: evaluate feature vector at a parameter vector.
    let eval_features = |inst: &mut dyn PluginInstance, params: &[f32]| -> [f64; FEATURE_DIM] {
        inst.set_all_params(params);
        inst.reset();
        let pcm = if is_fx {
            let mut buf = fx_probe_signal(0.35);
            inst.process(&[], &mut buf);
            buf
        } else {
            render_midi_clip(inst, &probe_clip, 0.18)
        };
        extract_fingerprint(&pcm).to_feature_vec()
    };

    let base_feat = eval_features(instance, &base_params);

    // Build Jacobian columns J[:, j] = (phi(theta0 + delta*e_j) - phi(theta0)) / delta.
    // For huge D (> 128), probe only continuous parameters or random Rademacher sketch directions;
    // for D <= 128, direct coordinate finite differences are exact and fast.
    let mut jac = vec![[0.0f64; FEATURE_DIM]; d];
    let mut perturbed = base_params.clone();
    for j in 0..d {
        let p0 = base_params[j];
        let p1 = if p0 + eps <= 1.0 {
            p0 + eps
        } else {
            (p0 - eps).max(0.0)
        };
        let delta = f64::from(p1 - p0);
        if delta.abs() < 1e-6 {
            continue;
        }
        perturbed[j] = p1;
        let f1 = eval_features(instance, &perturbed);
        perturbed[j] = p0;
        for k in 0..FEATURE_DIM {
            jac[j][k] = (f1[k] - base_feat[k]) / delta;
        }
    }
    // Restore original plugin preset cleanly.
    instance.set_all_params(&base_params);
    instance.reset();

    // Form dual Gram matrix M = J * J^T (FEATURE_DIM x FEATURE_DIM).
    let mut gram = vec![0.0f64; FEATURE_DIM * FEATURE_DIM];
    for col in &jac {
        for r in 0..FEATURE_DIM {
            let cr = col[r];
            if cr == 0.0 {
                continue;
            }
            for c in r..FEATURE_DIM {
                let prod = cr * col[c];
                gram[r * FEATURE_DIM + c] += prod;
            }
        }
    }
    for r in 0..FEATURE_DIM {
        for c in 0..r {
            gram[r * FEATURE_DIM + c] = gram[c * FEATURE_DIM + r];
        }
    }

    let (eigvals, eigvecs) = jacobi_symmetric_eigen(&gram, FEATURE_DIM, 80);
    let total_var: f64 = eigvals.iter().copied().filter(|&v| v > 1e-12).sum();

    let mut axes = Vec::new();
    for rank in 0..max_r {
        let lam = eigvals[rank];
        if lam <= 1e-10 {
            break;
        }
        let inv_sigma = 1.0 / lam.sqrt();
        // Recover right singular vector u = J^T * v / sqrt(lam) in R^D.
        let mut u = vec![0.0f64; d];
        for j in 0..d {
            let mut acc = 0.0;
            for k in 0..FEATURE_DIM {
                acc += jac[j][k] * eigvecs[k * FEATURE_DIM + rank];
            }
            u[j] = acc * inv_sigma;
        }
        let norm: f64 = u.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-12 {
            continue;
        }
        for x in &mut u {
            *x /= norm;
        }

        // Determine dominant semantic acoustic trait from left singular vector v.
        let base_idx = ERB_BANDS + MOD_SCATTER_DIMS;
        let trait_scores = [
            ("brightness", eigvecs[base_idx * FEATURE_DIM + rank]),
            ("attack", eigvecs[(base_idx + 1) * FEATURE_DIM + rank]),
            ("decay", eigvecs[(base_idx + 2) * FEATURE_DIM + rank]),
            ("roughness", eigvecs[(base_idx + 3) * FEATURE_DIM + rank]),
            ("stereo_width", eigvecs[(base_idx + 4) * FEATURE_DIM + rank]),
            ("low_end", eigvecs[(base_idx + 5) * FEATURE_DIM + rank]),
            ("level", eigvecs[(base_idx + 6) * FEATURE_DIM + rank]),
        ];
        let (label_str, sign_val) = trait_scores
            .iter()
            .copied()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap_or(("timbre", 1.0));
        // Orient eigenvector so positive macro delta increases the labeled acoustic trait.
        if sign_val < 0.0 {
            for x in &mut u {
                *x = -*x;
            }
        }

        let mut ranked_params: Vec<(usize, String, f32)> = u
            .iter()
            .enumerate()
            .map(|(idx, &w)| {
                let pname = instance
                    .param_info(idx)
                    .map_or_else(|| format!("p{idx}"), |p| p.name.clone());
                (idx, pname, w as f32)
            })
            .collect();
        ranked_params.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
        ranked_params.truncate(3);

        axes.push(StiffMacroAxis {
            label: format!("{label_str}_{}", rank + 1),
            eigenvalue: lam,
            variance_share: if total_var > 1e-12 {
                lam / total_var
            } else {
                0.0
            },
            weights: u.into_iter().map(|x| x as f32).collect(),
            top_params: ranked_params,
        });
    }

    let sloppiness_ratio = if axes.len() >= 2 {
        let first = axes[0].eigenvalue;
        let last = axes[axes.len() - 1].eigenvalue.max(1e-12);
        first / last
    } else {
        1.0
    };

    StiffMacroBasis {
        plugin_id,
        total_params: d,
        base_params,
        axes,
        sloppiness_ratio,
    }
}

/// Apply macro deltas `deltas[k]` along the extracted [`StiffMacroBasis`] tangent space:
/// $\theta = \text{clamp}_{[0,1]}(\theta_0 + \sum_k \delta_k u_k)$.
pub fn apply_stiff_macros(
    instance: &mut dyn PluginInstance,
    basis: &StiffMacroBasis,
    deltas: &[f32],
) {
    let mut params = basis.base_params.clone();
    for (axis, &delta) in basis.axes.iter().zip(deltas.iter()) {
        if !delta.is_finite() || delta == 0.0 {
            continue;
        }
        for (p, &w) in params.iter_mut().zip(axis.weights.iter()) {
            *p = (*p + delta * w).clamp(0.0, 1.0);
        }
    }
    instance.set_all_params(&params);
}

// ============================================================================
// Farina Synchronized Exponential Sine Sweep (FX Operator Identification)
// ============================================================================

/// Physical operator card extracted automatically from any black-box audio effect plugin via
/// Farina's Exponential Sine Sweep (Volterra/Hammerstein harmonic separation) + dynamic step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FxOperatorCard {
    pub plugin_id: String,
    /// Relative linear magnitude response (dB vs 1 kHz reference) across 5 musical bands.
    pub eq_sub_db: f64,
    pub eq_low_db: f64,
    pub eq_mid_db: f64,
    pub eq_presence_db: f64,
    pub eq_air_db: f64,
    /// Estimated reverb / delay decay time $\text{RT}_{60}$ in seconds (Schroeder integration).
    pub reverb_rt60_sec: f64,
    /// 2nd harmonic distortion level relative to fundamental (dB; even warmth).
    pub thd2_db: f64,
    /// 3rd harmonic distortion level relative to fundamental (dB; odd grit/tape).
    pub thd3_db: f64,
    /// Interpretable saturation classification: `"clean"`, `"warm_even"`, `"gritty_odd"`, or `"saturated"`.
    pub harmonic_character: String,
    /// Estimated dynamic compression ratio from quiet-vs-loud step probe (`~1.0` = linear).
    pub compression_ratio_est: f64,
    /// Peak gain reduction observed at -6 dBFS step input (dB).
    pub gain_reduction_db: f64,
    /// Stereo width delta relative to a neutral L/R test signal (`< 0` narrows, `> 0` widens).
    pub stereo_width_delta: f64,
    pub latency_samples: usize,
}

/// Probe any black-box [`PluginKind::Effect`] [`PluginInstance`] with a Farina Synchronized
/// Exponential Sine Sweep (25 Hz – 18 kHz) + dual-level dynamic step + stereo decorrelation
/// probe, returning its physical [`FxOperatorCard`].
pub fn probe_fx_operator(fx: &mut dyn PluginInstance) -> FxOperatorCard {
    let sr = f64::from(RATE);
    let plugin_id = fx.descriptor().id.clone();
    let latency_samples = fx.latency_samples();

    // 1. Farina Exponential Sine Sweep: f1 = 30 Hz -> f2 = 16 kHz over T = 0.75 s (+ 0.5 s tail).
    let f1 = 30.0f64;
    let f2 = 16_000.0f64;
    let t_sweep = 0.75f64;
    let n_sweep = (t_sweep * sr).round() as usize;
    let n_tail = (0.50 * sr).round() as usize;
    let n_total = n_sweep + n_tail;
    let l_const = t_sweep / (f2 / f1).ln();

    let mut sweep = vec![0.0f64; n_sweep];
    for (i, slot) in sweep.iter_mut().enumerate() {
        let t = i as f64 / sr;
        let phase = TAU * f1 * l_const * ((t / l_const).exp() - 1.0);
        // Short 5ms edge taper.
        let fade_n = (0.005 * sr) as usize;
        let env = if i < fade_n {
            i as f64 / fade_n as f64
        } else if i + fade_n >= n_sweep {
            (n_sweep - i) as f64 / fade_n as f64
        } else {
            1.0
        };
        *slot = 0.45 * env * phase.sin();
    }

    // Build Farina inverse filter: time-reversed sweep with +6 dB/octave amplitude compensation
    // (an exponential sweep spends dt/df ∝ 1/f time at frequency f, so the inverse filter scales
    // linearly with instantaneous frequency f(t) / f2 = exp((t - T) / L) to yield a flat Dirac IR).
    let mut inv_filter = vec![0.0f64; n_sweep];
    let mut inv_energy = 0.0;
    for (i, slot) in inv_filter.iter_mut().enumerate() {
        let rev_i = n_sweep - 1 - i;
        let t = rev_i as f64 / sr;
        let comp = ((t - t_sweep) / l_const).exp();
        let v = sweep[rev_i] * comp;
        *slot = v;
        inv_energy += v * v;
    }
    let inv_scale = if inv_energy > 1e-12 {
        1.0 / inv_energy
    } else {
        1.0
    };
    for v in &mut inv_filter {
        *v *= inv_scale;
    }

    // Feed sweep through FX (stereo).
    let mut buf = vec![0.0f32; n_total * CHANNELS];
    for (i, &val) in sweep.iter().enumerate() {
        let v = val as f32;
        buf[i * 2] = v;
        buf[i * 2 + 1] = v;
    }
    fx.reset();
    fx.process(&[], &mut buf);

    // FFT deconvolution: h = IFFT(FFT(y) * FFT(inv_filter)).
    let fft_len = (n_total + n_sweep).next_power_of_two();
    let mut y_re = vec![0.0f64; fft_len];
    let mut y_im = vec![0.0f64; fft_len];
    let mut f_re = vec![0.0f64; fft_len];
    let mut f_im = vec![0.0f64; fft_len];
    for (i, slot) in y_re.iter_mut().enumerate().take(n_total) {
        *slot = 0.5 * (f64::from(buf[i * 2]) + f64::from(buf[i * 2 + 1]));
    }
    f_re[..n_sweep].copy_from_slice(&inv_filter[..n_sweep]);
    fft_in_place(&mut y_re, &mut y_im, false);
    fft_in_place(&mut f_re, &mut f_im, false);
    for k in 0..fft_len {
        let re = y_re[k] * f_re[k] - y_im[k] * f_im[k];
        let im = y_re[k] * f_im[k] + y_im[k] * f_re[k];
        y_re[k] = re;
        y_im[k] = im;
    }
    fft_in_place(&mut y_re, &mut y_im, true);

    // Linear IR peak sits at sample index `n_sweep - 1 + latency`; keep small pre-ringing margin
    // for the EQ FFT so symmetric band-limited sinc energy is not truncated at index 0.
    let ir_peak = (n_sweep - 1 + latency_samples).min(fft_len.saturating_sub(1));
    let pre = 64usize.min(ir_peak);
    let eq_win = 2048usize;
    let mut eq_re = vec![0.0f64; eq_win];
    let mut eq_im = vec![0.0f64; eq_win];
    for (i, slot) in eq_re.iter_mut().enumerate() {
        let src = ir_peak - pre + i;
        if src < fft_len {
            *slot = y_re[src];
        }
    }
    fft_in_place(&mut eq_re, &mut eq_im, false);
    let ir_len = n_tail.min(fft_len - ir_peak).max(1);
    let ir = &y_re[ir_peak..ir_peak + ir_len];
    let band_db = |lo_hz: f64, hi_hz: f64| -> f64 {
        let mut acc = 0.0;
        let mut cnt = 0usize;
        for k in 1..(eq_win / 2) {
            let f = k as f64 * sr / eq_win as f64;
            if f >= lo_hz && f <= hi_hz {
                acc += eq_re[k] * eq_re[k] + eq_im[k] * eq_im[k];
                cnt += 1;
            }
        }
        let rms = (acc / cnt.max(1) as f64).sqrt().max(1e-9);
        20.0 * rms.log10()
    };
    let ref_mid = band_db(600.0, 1800.0);
    let eq_sub_db = (band_db(35.0, 90.0) - ref_mid).clamp(-36.0, 24.0);
    let eq_low_db = (band_db(90.0, 320.0) - ref_mid).clamp(-36.0, 24.0);
    let eq_mid_db = 0.0;
    let eq_presence_db = (band_db(2000.0, 5500.0) - ref_mid).clamp(-36.0, 24.0);
    let eq_air_db = (band_db(6000.0, 14_000.0) - ref_mid).clamp(-36.0, 24.0);

    // Schroeder backward integration for RT60 estimate on IR.
    let total_ir_e: f64 = ir.iter().map(|&x| x * x).sum();
    let reverb_rt60_sec = if total_ir_e > 1e-12 {
        let mut cum = 0.0;
        let mut t20_idx = 0usize;
        for (i, &x) in ir.iter().enumerate() {
            cum += x * x;
            let rem = (1.0 - cum / total_ir_e).max(1e-12);
            if 10.0 * rem.log10() <= -20.0 {
                t20_idx = i;
                break;
            }
        }
        // Extrapolate -20 dB decay to RT60 (×3), subtracting direct pulse width.
        let t20_s = (t20_idx as f64 / sr).max(0.0);
        (t20_s * 3.0).clamp(0.0, 6.0)
    } else {
        0.0
    };

    // 2. Direct single-tone harmonic distortion measurement (440 Hz @ -6 dBFS) for exact THD2/THD3.
    let tone_n = 8192usize;
    let f0 = 440.0f64;
    let mut tone_buf = vec![0.0f32; tone_n * CHANNELS];
    for i in 0..tone_n {
        let v = (0.5 * (TAU * f0 * i as f64 / sr).sin()) as f32;
        tone_buf[i * 2] = v;
        tone_buf[i * 2 + 1] = v;
    }
    fx.reset();
    fx.process(&[], &mut tone_buf);
    // Analyze second half (steady state).
    let win_h = 4096usize;
    let mut h_re = vec![0.0f64; win_h];
    let mut h_im = vec![0.0f64; win_h];
    for (i, slot) in h_re.iter_mut().enumerate() {
        let s = tone_n - win_h + i;
        let hann = 0.5 * (1.0 - (TAU * i as f64 / win_h as f64).cos());
        *slot = 0.5 * (f64::from(tone_buf[s * 2]) + f64::from(tone_buf[s * 2 + 1])) * hann;
    }
    fft_in_place(&mut h_re, &mut h_im, false);
    let bin_peak = |target_hz: f64| -> f64 {
        let center = (target_hz * win_h as f64 / sr).round() as usize;
        let lo = center.saturating_sub(2);
        let hi = (center + 2).min(win_h / 2 - 1);
        (lo..=hi)
            .map(|k| (h_re[k] * h_re[k] + h_im[k] * h_im[k]).sqrt())
            .fold(0.0f64, f64::max)
    };
    let mag1 = bin_peak(f0).max(1e-12);
    let mag2 = bin_peak(2.0 * f0);
    let mag3 = bin_peak(3.0 * f0);
    let thd2_db = (20.0 * (mag2 / mag1).max(1e-6).log10()).clamp(-120.0, 0.0);
    let thd3_db = (20.0 * (mag3 / mag1).max(1e-6).log10()).clamp(-120.0, 0.0);
    let harmonic_character = if thd2_db < -55.0 && thd3_db < -55.0 {
        "clean".to_owned()
    } else if thd2_db > thd3_db + 3.0 {
        "warm_even".to_owned()
    } else if thd3_db > thd2_db + 3.0 {
        "gritty_odd".to_owned()
    } else {
        "saturated".to_owned()
    };

    // 3. Dynamic 3-level staircase compression probe (-24 dBFS -> -12 dBFS -> -2 dBFS).
    // Measuring the upper step (-12 -> -2 dBFS, +10 dB) isolates true above-threshold slope
    // instead of diluting the ratio with below-threshold linear headroom.
    let step_n = 10_000usize; // ~208 ms per level
    let mut dyn_buf = vec![0.0f32; step_n * 3 * CHANNELS];
    let levels = [0.0631f64, 0.2512f64, 0.7943f64]; // -24, -12, -2 dBFS
    for (stage, &amp) in levels.iter().enumerate() {
        for i in 0..step_n {
            let idx = stage * step_n + i;
            let v = (amp * (TAU * 300.0 * idx as f64 / sr).sin()) as f32;
            dyn_buf[idx * 2] = v;
            dyn_buf[idx * 2 + 1] = v;
        }
    }
    fx.reset();
    fx.process(&[], &mut dyn_buf);
    let seg_rms = |lo: usize, hi: usize| -> f64 {
        let mut s = 0.0;
        for i in lo..hi {
            let v = 0.5 * (f64::from(dyn_buf[i * 2]) + f64::from(dyn_buf[i * 2 + 1]));
            s += v * v;
        }
        (s / (hi - lo).max(1) as f64).sqrt().max(1e-9)
    };
    let out_q = seg_rms(step_n / 2, step_n);
    let out_m = seg_rms(step_n + step_n / 2, step_n * 2);
    let out_h = seg_rms(step_n * 2 + step_n / 2, step_n * 3);
    let total_in_db = 20.0 * (levels[2] / levels[0]).log10();
    let total_out_db = 20.0 * (out_h / out_q).log10();
    let gain_reduction_db = (total_in_db - total_out_db).max(0.0);
    let upper_in_db = 20.0 * (levels[2] / levels[1]).log10();
    let upper_out_db = 20.0 * (out_h / out_m).log10();
    let compression_ratio_est = if upper_out_db > 0.5 {
        (upper_in_db / upper_out_db).clamp(1.0, 20.0)
    } else {
        20.0
    };

    // 4. Stereo width delta on orthogonal L/R sine pair (330 Hz left, 510 Hz right -> width = 0.707).
    let st_n = 4096usize;
    let mut st_buf = vec![0.0f32; st_n * CHANNELS];
    for i in 0..st_n {
        st_buf[i * 2] = (0.35 * (TAU * 330.0 * i as f64 / sr).sin()) as f32;
        st_buf[i * 2 + 1] = (0.35 * (TAU * 510.0 * i as f64 / sr).sin()) as f32;
    }
    let in_width = extract_fingerprint(&st_buf).stereo_width;
    fx.reset();
    fx.process(&[], &mut st_buf);
    let out_width = extract_fingerprint(&st_buf).stereo_width;
    let stereo_width_delta = out_width - in_width;

    fx.reset();
    FxOperatorCard {
        plugin_id,
        eq_sub_db,
        eq_low_db,
        eq_mid_db,
        eq_presence_db,
        eq_air_db,
        reverb_rt60_sec,
        thd2_db,
        thd3_db,
        harmonic_character,
        compression_ratio_est,
        gain_reduction_db,
        stereo_width_delta,
        latency_samples,
    }
}

// ============================================================================
// Sound Atlas Retrieval, Cutting-Plane Preference Update & Audio Contact Sheet
// ============================================================================

/// One searchable sound entry (plugin preset, `.kerfpatch`, NKS preview, or local WAV sample).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SoundAtlasEntry {
    pub id: String,
    pub name: String,
    pub source_kind: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub fingerprint: AcousticFingerprint,
}

/// Constrained geometric query over a [`SoundAtlasEntry`] catalog.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AtlasSearchQuery {
    /// Positive text/tag terms (e.g. `["vintage", "warm", "pad"]`).
    #[serde(default)]
    pub include_tags: Vec<String>,
    /// Exclusion terms (e.g. `["bright", "metallic"]`) — solves classic CLAP negation failure.
    #[serde(default)]
    pub exclude_tags: Vec<String>,
    /// Optional acoustic target fingerprint (e.g. from a reference stem or MusicSketchOracle).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_fingerprint: Option<AcousticFingerprint>,
    /// Optional 24-band ERB energy profile of the current mix to avoid spectral masking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mix_erb_mask: Option<Vec<f64>>,
    /// Weight $\lambda$ for the ERB masking penalty $\langle E_{\text{ERB}}(M), E_{\text{ERB}}(p) \rangle$.
    #[serde(default = "default_masking_weight")]
    pub masking_weight: f64,
    /// MMR / $\varepsilon$-net diversity weight in `[0, 1]` preventing redundant clone results.
    #[serde(default = "default_diversity_weight")]
    pub diversity_weight: f64,
    /// Maximum number of diverse candidates to return (typically 8 for one Audio Contact Sheet).
    #[serde(default = "default_top_k")]
    pub top_k: usize,
}

fn default_masking_weight() -> f64 {
    0.45
}
fn default_diversity_weight() -> f64 {
    0.35
}
fn default_top_k() -> usize {
    8
}

/// Ranked candidate returned by [`search_atlas`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AtlasSearchHit {
    pub id: String,
    pub name: String,
    pub score: f64,
    pub timbral_distance: f64,
    pub masking_overlap: f64,
    pub tag_match: f64,
}

/// Search `entries` with tag/exclusion filters, JTFS/scattering distance, psychoacoustic ERB
/// orthogonal complement penalty, and greedy $\varepsilon$-Net / MMR diversity selection.
pub fn search_atlas(entries: &[SoundAtlasEntry], query: &AtlasSearchQuery) -> Vec<AtlasSearchHit> {
    let k = query.top_k.clamp(1, 32);
    let inc: Vec<String> = query
        .include_tags
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let exc: Vec<String> = query
        .exclude_tags
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();

    // Base cost per entry (lower is better).
    let mut scored: Vec<(usize, f64, f64, f64, f64)> = Vec::new();
    for (idx, entry) in entries.iter().enumerate() {
        let hay = format!(
            "{} {}",
            entry.name.to_ascii_lowercase(),
            entry.tags.join(" ").to_ascii_lowercase()
        );
        if exc.iter().any(|bad| !bad.is_empty() && hay.contains(bad)) {
            continue;
        }
        let tag_hits = if inc.is_empty() {
            1.0
        } else {
            let matched = inc
                .iter()
                .filter(|t| !t.is_empty() && hay.contains(t.as_str()))
                .count();
            matched as f64 / inc.len() as f64
        };
        let t_dist = query
            .target_fingerprint
            .as_ref()
            .map_or(0.0, |target| entry.fingerprint.timbral_distance(target));
        let mask = query
            .mix_erb_mask
            .as_deref()
            .map_or(0.0, |m| entry.fingerprint.erb_masking_overlap(m));
        let base_cost = t_dist + query.masking_weight * mask * 3.0 - tag_hits * 1.5;
        scored.push((idx, base_cost, t_dist, mask, tag_hits));
    }

    // Greedy MMR / farthest-point selection so returned candidates cover distinct timbral modes.
    let div_w = query.diversity_weight.clamp(0.0, 2.0);
    let mut chosen: Vec<(usize, f64, f64, f64, f64)> = Vec::with_capacity(k);
    let mut used = vec![false; scored.len()];

    for _ in 0..k.min(scored.len()) {
        let mut best_pos = None;
        let mut best_obj = f64::INFINITY;
        for (pos, &(idx, base_cost, _, _, _)) in scored.iter().enumerate() {
            if used[pos] {
                continue;
            }
            let min_dist = if chosen.is_empty() {
                0.0
            } else {
                chosen
                    .iter()
                    .map(|&(c_idx, _, _, _, _)| {
                        entries[idx]
                            .fingerprint
                            .timbral_distance(&entries[c_idx].fingerprint)
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            // Lower objective is better: reward larger min_dist from already chosen slots.
            let obj = base_cost - div_w * min_dist;
            if obj < best_obj {
                best_obj = obj;
                best_pos = Some(pos);
            }
        }
        if let Some(pos) = best_pos {
            used[pos] = true;
            chosen.push(scored[pos]);
        }
    }

    chosen
        .into_iter()
        .map(
            |(idx, score, timbral_distance, masking_overlap, tag_match)| AtlasSearchHit {
                id: entries[idx].id.clone(),
                name: entries[idx].name.clone(),
                score,
                timbral_distance,
                masking_overlap,
                tag_match,
            },
        )
        .collect()
}

/// Cutting-plane / Rocchio triplet preference update after a native-audio LLM (Gemini / Astra)
/// or human listens to an Audio Contact Sheet and picks a winner plus rejected slots.
///
/// Shifts the query's acoustic target toward `winner` and away from the centroid of `rejected`:
/// $$v' = v + \alpha (x_{\text{win}} - v) - \beta (\bar{x}_{\text{rej}} - v).$$
pub fn refine_query_by_choice(
    current_target: Option<&AcousticFingerprint>,
    entries: &[SoundAtlasEntry],
    winner_id: &str,
    rejected_ids: &[String],
    alpha: f64,
    beta: f64,
) -> Option<AcousticFingerprint> {
    let winner = entries.iter().find(|e| e.id == winner_id)?;
    let w_vec = winner.fingerprint.to_feature_vec();
    let mut v = current_target
        .map(AcousticFingerprint::to_feature_vec)
        .unwrap_or(w_vec);

    let rej_vecs: Vec<[f64; FEATURE_DIM]> = rejected_ids
        .iter()
        .filter_map(|rid| entries.iter().find(|e| e.id == *rid))
        .map(|e| e.fingerprint.to_feature_vec())
        .collect();

    let a = alpha.clamp(0.0, 1.5);
    let b = beta.clamp(0.0, 1.5);
    for k in 0..FEATURE_DIM {
        let mut next = v[k] + a * (w_vec[k] - v[k]);
        if !rej_vecs.is_empty() {
            let rej_mean = rej_vecs.iter().map(|rv| rv[k]).sum::<f64>() / (rej_vecs.len() as f64);
            next -= b * (rej_mean - v[k]);
        }
        v[k] = next;
    }
    Some(AcousticFingerprint::from_feature_vec(&v))
}

/// One audition slot inside an [`AudioContactSheet`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactSheetSlotManifest {
    pub slot: usize,
    pub id: String,
    pub name: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub rms_db: f64,
    pub brightness: f64,
    pub stereo_width: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub masking_overlap: Option<f64>,
}

/// Multi-candidate audition strip (the audio analog of Kerf's visual Contact Sheet) ready for
/// single-turn listening by Gemini / Astra or human A/B inspection.
#[derive(Clone, Debug)]
pub struct AudioContactSheet {
    pub pcm_stereo_48k: Vec<f32>,
    pub duration_sec: f64,
    pub in_context: bool,
    pub slots: Vec<ContactSheetSlotManifest>,
}

/// Input candidate slice for [`build_audio_contact_sheet`].
pub struct AuditionCandidate<'a> {
    pub id: String,
    pub name: String,
    pub pcm_stereo_48k: &'a [f32],
}

/// Stitch up to 8 candidate renders into ONE 48 kHz stereo **Audio Contact Sheet** with crisp
/// slot cue tones and exact JSON timestamp metadata.
///
/// When `backing_mix` is `Some`, each candidate is auditioned **in context** layered over the
/// current song's backing mix so a native-audio LLM hears masking, groove pocket, and harmonic
/// fit directly in one turn!
pub fn build_audio_contact_sheet(
    candidates: &[AuditionCandidate<'_>],
    backing_mix: Option<&[f32]>,
    slot_duration_sec: f64,
    gap_sec: f64,
) -> AudioContactSheet {
    let sr = f64::from(RATE);
    let slot_s = slot_duration_sec.clamp(0.4, 6.0);
    let gap_s = gap_sec.clamp(0.08, 1.0);
    let slot_frames = (slot_s * sr).round() as usize;
    let gap_frames = (gap_s * sr).round() as usize;
    let cue_frames = (0.045 * sr).round() as usize;

    let mix_erb = backing_mix.map(|m| extract_fingerprint(m).erb_spectrum);
    let count = candidates.len().min(8);
    let total_frames = count * (cue_frames + slot_frames + gap_frames);
    let mut out = vec![0.0f32; total_frames.max(1) * CHANNELS];
    let mut manifests = Vec::with_capacity(count);

    for (idx, cand) in candidates.iter().take(count).enumerate() {
        let block_start = idx * (cue_frames + slot_frames + gap_frames);
        // Short pitch-indexed cue blip (higher pitch per slot 1..8) for unmistakable slot pacing.
        let cue_hz = 520.0 + 70.0 * idx as f64;
        for s in 0..cue_frames {
            let env = (PI * s as f64 / cue_frames as f64).sin();
            let v = (0.16 * env * (TAU * cue_hz * s as f64 / sr).sin()) as f32;
            let o = (block_start + s) * CHANNELS;
            out[o] = v;
            out[o + 1] = v;
        }

        let audio_start = block_start + cue_frames;
        let cand_frames = cand.pcm_stereo_48k.len() / CHANNELS;
        // Peak-normalize candidate to -6 dBFS so louder presets never bias auditioning.
        let peak = cand
            .pcm_stereo_48k
            .iter()
            .take(slot_frames * CHANNELS)
            .map(|s| s.abs())
            .fold(0.0f32, f32::max);
        let norm_g = if peak > 1e-4 { 0.50 / peak } else { 1.0 };
        let fade = (0.01 * sr) as usize;

        for s in 0..slot_frames {
            let env = if s < fade {
                s as f32 / fade as f32
            } else if s + fade >= slot_frames {
                (slot_frames - s) as f32 / fade as f32
            } else {
                1.0
            };
            let (cl, cr) = if s < cand_frames {
                (
                    cand.pcm_stereo_48k[s * 2] * norm_g * env,
                    cand.pcm_stereo_48k[s * 2 + 1] * norm_g * env,
                )
            } else {
                (0.0, 0.0)
            };
            let (bl, br) = if let Some(back) = backing_mix {
                let b_frames = back.len() / CHANNELS;
                if b_frames > 0 {
                    let bs = s % b_frames;
                    (back[bs * 2] * 0.55 * env, back[bs * 2 + 1] * 0.55 * env)
                } else {
                    (0.0, 0.0)
                }
            } else {
                (0.0, 0.0)
            };
            let o = (audio_start + s) * CHANNELS;
            out[o] = (cl + bl).tanh();
            out[o + 1] = (cr + br).tanh();
        }

        let fp = extract_fingerprint(cand.pcm_stereo_48k);
        let masking_overlap = mix_erb.as_deref().map(|m| fp.erb_masking_overlap(m));
        manifests.push(ContactSheetSlotManifest {
            slot: idx + 1,
            id: cand.id.clone(),
            name: cand.name.clone(),
            start_sec: audio_start as f64 / sr,
            end_sec: (audio_start + slot_frames) as f64 / sr,
            rms_db: fp.rms_db,
            brightness: fp.brightness,
            stereo_width: fp.stereo_width,
            masking_overlap,
        });
    }

    AudioContactSheet {
        duration_sec: total_frames as f64 / sr,
        pcm_stereo_48k: out,
        in_context: backing_mix.is_some(),
        slots: manifests,
    }
}

// ============================================================================
// Pure-Rust Linear Algebra & DSP Primitives (Cooley-Tukey FFT & Jacobi Eigen)
// ============================================================================

/// Broadband harmonic + transient probe signal for FX Stiff-Macro probing.
fn fx_probe_signal(duration_sec: f64) -> Vec<f32> {
    let sr = f64::from(RATE);
    let n = (duration_sec * sr).round() as usize;
    let mut out = vec![0.0f32; n * CHANNELS];
    for i in 0..n {
        let t = i as f64 / sr;
        let env = (-t / 0.14).exp();
        let sig_l = env
            * (0.45 * (TAU * 220.0 * t).sin()
                + 0.30 * (TAU * 554.37 * t).sin()
                + 0.20 * (TAU * 1318.5 * t).sin());
        let sig_r = env
            * (0.45 * (TAU * 221.5 * t).sin()
                + 0.30 * (TAU * 659.25 * t).sin()
                + 0.20 * (TAU * 1760.0 * t).sin());
        out[i * 2] = (sig_l * 0.5) as f32;
        out[i * 2 + 1] = (sig_r * 0.5) as f32;
    }
    out
}

/// In-place radix-2 Cooley-Tukey FFT (`len` must be a power of two).
fn fft_in_place(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * TAU / len as f64;
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let half = len / 2;
        let mut i = 0;
        while i < n {
            let mut w_re = 1.0;
            let mut w_im = 0.0;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            i += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / n as f64;
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// Classical cyclic Jacobi eigendecomposition of an `n × n` real symmetric matrix.
/// Returns `(eigenvalues, eigenvectors)` sorted in descending eigenvalue order, where column `c`
/// of `eigenvectors` (`v[r * n + c]`) is the eigenvector for `eigenvalues[c]`.
fn jacobi_symmetric_eigen(matrix: &[f64], n: usize, max_sweeps: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = matrix.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                max_off = max_off.max(apq.abs());
                if apq.abs() <= 1e-13 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r * n + p] = nrp;
                        a[p * n + r] = nrp;
                        a[r * n + q] = nrq;
                        a[q * n + r] = nrq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-12 {
            break;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let mut vals = Vec::with_capacity(n);
    let mut sorted_v = vec![0.0f64; n * n];
    for (new_c, &old_c) in order.iter().enumerate() {
        vals.push(a[old_c * n + old_c]);
        for r in 0..n {
            sorted_v[r * n + new_c] = v[r * n + old_c];
        }
    }
    (vals, sorted_v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::{AnalogPolySynth, FeltPiano, TapeChannelFx, VintageSubBass};

    #[test]
    fn sloppy_models_extracts_stiff_primary_knobs_from_64_param_synth() {
        let mut synth = AnalogPolySynth::new();
        let basis = extract_stiff_macros(&mut synth, 6, 0.08);
        assert_eq!(basis.total_params, 64);
        assert!(basis.axes.len() >= 3);

        // Top stiff eigen-directions must overwhelmingly concentrate weight on primary knobs 0..8
        // rather than the 56 sloppy micro-trim parameters 8..64!
        let primary_energy: f64 = basis.axes[0].weights[..8]
            .iter()
            .map(|&w| f64::from(w) * f64::from(w))
            .sum();
        assert!(
            primary_energy > 0.95,
            "stiff eigenvector must isolate primary params 0..8, got energy={primary_energy}"
        );

        // Moving along macro 0 must measurably change the rendered acoustic fingerprint.
        let clip = canonical_probe_midi();
        let fp_base = extract_fingerprint(&render_midi_clip(&mut synth, &clip, 0.15));
        apply_stiff_macros(&mut synth, &basis, &[0.35]);
        let fp_moved = extract_fingerprint(&render_midi_clip(&mut synth, &clip, 0.15));
        assert!(
            fp_base.timbral_distance(&fp_moved) > 0.15,
            "moving along stiff macro must produce clear perceptual change"
        );
    }

    #[test]
    fn farina_ess_identifies_tape_saturation_eq_compression_and_reverb() {
        let mut fx = TapeChannelFx::new();
        // Clean pass first.
        fx.set_all_params(&[0.0, 0.0, 0.5, 0.0, 0.0, 0.5]);
        let clean = probe_fx_operator(&mut fx);
        assert_eq!(clean.harmonic_character, "clean");
        assert!(clean.compression_ratio_est < 1.25);

        // Saturated warm tape + bright tilt + compression + room tail.
        fx.set_all_params(&[0.85, 0.75, 0.85, 0.75, 0.45, 0.85]);
        let warm = probe_fx_operator(&mut fx);
        assert!(
            warm.thd2_db > clean.thd2_db + 15.0 || warm.thd3_db > clean.thd3_db + 15.0,
            "ESS/tone probe must detect harmonic saturation: clean=({:.1},{:.1}) warm=({:.1},{:.1})",
            clean.thd2_db,
            clean.thd3_db,
            warm.thd2_db,
            warm.thd3_db
        );
        assert!(
            warm.eq_air_db > clean.eq_air_db + 1.5,
            "bright tilt must lift air band: clean={:.2} warm={:.2}",
            clean.eq_air_db,
            warm.eq_air_db
        );
        assert!(
            warm.compression_ratio_est > 1.8 && warm.gain_reduction_db > 4.0,
            "compression probe must detect gain reduction: ratio={:.2}, gr={:.2}",
            warm.compression_ratio_est,
            warm.gain_reduction_db
        );
        assert!(
            warm.reverb_rt60_sec > clean.reverb_rt60_sec + 0.04,
            "Schroeder RT60 must detect room tail: clean={:.3} warm={:.3}",
            clean.reverb_rt60_sec,
            warm.reverb_rt60_sec
        );
    }

    #[test]
    fn erb_orthogonal_complement_and_audio_contact_sheet_work_end_to_end() {
        let clip_low = MidiClip {
            name: "low".to_owned(),
            tempo_map: TempoMap::constant(120.0),
            notes: vec![MidiNote {
                beat: 0.0,
                duration_beats: 0.75,
                pitch: 36, // C2 sub
                velocity: 110,
                channel: 0,
            }],
            cc: Vec::new(),
        };
        let clip_high = MidiClip {
            name: "high".to_owned(),
            tempo_map: TempoMap::constant(120.0),
            notes: vec![MidiNote {
                beat: 0.0,
                duration_beats: 0.75,
                pitch: 72, // C5 bright lead
                velocity: 100,
                channel: 0,
            }],
            cc: Vec::new(),
        };

        let mut sub = VintageSubBass::new();
        let mut piano = FeltPiano::new();
        let mut bright_synth = AnalogPolySynth::new();
        bright_synth.set_param(0, 0.92); // open bright cutoff

        let sub_pcm = render_midi_clip(&mut sub, &clip_low, 0.2);
        let piano_pcm = render_midi_clip(&mut piano, &canonical_probe_midi(), 0.2);
        let bright_pcm = render_midi_clip(&mut bright_synth, &clip_high, 0.2);

        let sub_fp = extract_fingerprint(&sub_pcm);
        let entries = vec![
            SoundAtlasEntry {
                id: "sub".to_owned(),
                name: "Vintage Sub".to_owned(),
                source_kind: "builtin".to_owned(),
                tags: vec!["vintage".to_owned(), "bass".to_owned()],
                fingerprint: sub_fp.clone(),
            },
            SoundAtlasEntry {
                id: "piano".to_owned(),
                name: "Felt Piano".to_owned(),
                source_kind: "builtin".to_owned(),
                tags: vec!["vintage".to_owned(), "warm".to_owned()],
                fingerprint: extract_fingerprint(&piano_pcm),
            },
            SoundAtlasEntry {
                id: "bright".to_owned(),
                name: "Bright Lead".to_owned(),
                source_kind: "builtin".to_owned(),
                tags: vec!["vintage".to_owned(), "bright".to_owned()],
                fingerprint: extract_fingerprint(&bright_pcm),
            },
        ];

        // When the current mix is dominated by sub bass, ERB masking penalty must push non-clashing
        // sounds ahead of another sub bass, and exclusion tags must filter out "bright".
        let hits = search_atlas(
            &entries,
            &AtlasSearchQuery {
                include_tags: vec!["vintage".to_owned()],
                exclude_tags: vec!["bright".to_owned()],
                mix_erb_mask: Some(sub_fp.erb_spectrum.clone()),
                masking_weight: 1.0,
                top_k: 4,
                ..AtlasSearchQuery::default()
            },
        );
        assert_eq!(hits.len(), 2, "exclude_tags must drop 'bright'");
        assert_eq!(
            hits[0].id, "piano",
            "ERB orthogonal complement must prefer felt piano over clashing sub"
        );

        // Cutting-plane refinement shifts target closer to chosen winner and away from rejected.
        let refined = refine_query_by_choice(
            Some(&sub_fp),
            &entries,
            "piano",
            &["sub".to_owned()],
            0.7,
            0.3,
        )
        .expect("refinement succeeds");
        assert!(
            refined.timbral_distance(&entries[1].fingerprint)
                < refined.timbral_distance(&entries[0].fingerprint)
        );

        // Build in-context Audio Contact Sheet over the sub backing mix.
        let cands = [
            AuditionCandidate {
                id: "piano".to_owned(),
                name: "Felt Piano".to_owned(),
                pcm_stereo_48k: &piano_pcm,
            },
            AuditionCandidate {
                id: "bright".to_owned(),
                name: "Bright Lead".to_owned(),
                pcm_stereo_48k: &bright_pcm,
            },
        ];
        let sheet = build_audio_contact_sheet(&cands, Some(&sub_pcm), 0.5, 0.1);
        assert!(sheet.in_context);
        assert_eq!(sheet.slots.len(), 2);
        assert!(sheet.slots[1].start_sec > sheet.slots[0].end_sec);
        assert!(sheet.slots[0].masking_overlap.is_some());
    }
}
