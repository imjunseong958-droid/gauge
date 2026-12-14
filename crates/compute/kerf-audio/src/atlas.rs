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
use crate::plugin::{
    process_fx_chunked, render_midi_clip, PluginInstance, DEFAULT_PLUGIN_BLOCK_FRAMES,
};
use crate::{CHANNELS, RATE};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

/// Number of psychoacoustic ERB / critical-band channels spanning 50 Hz – 18 kHz.
pub const ERB_BANDS: usize = 24;
/// Number of temporal modulation scattering coefficients (8 macro bands × 3 modulation scales).
pub const MOD_SCATTER_DIMS: usize = 24;
/// Total feature vector dimension used for pullback Fisher Jacobian calculations.
pub const FEATURE_DIM: usize = ERB_BANDS + MOD_SCATTER_DIMS + 7;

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

    /// Closed-form 1D Wasserstein-1 Optimal Transport distance between 24-band ERB spectra:
    /// $$W_1(p, q) = \frac{1}{B} \sum_{b=0}^{B-1} |F_p(b) - F_q(b)| \in [0, 1].$$
    ///
    /// Unlike bin-wise $L_2$, $W_1$ varies smoothly when spectral formants or pitch harmonics
    /// shift across adjacent critical bands (Villani 2003).
    pub fn erb_wasserstein_distance(&self, other: &Self) -> f64 {
        erb_w1_slices(&self.erb_spectrum, &other.erb_spectrum)
    }

    /// Optimal-Transport spectral masking complement cost relative to a mix's ERB spectrum:
    /// lower when candidate energy sits inside unoccupied ERB valleys of `mix_erb`.
    pub fn erb_complement_ot_cost(&self, mix_erb: &[f64]) -> f64 {
        let n = ERB_BANDS.min(self.erb_spectrum.len()).min(mix_erb.len());
        if n == 0 {
            return 0.0;
        }
        // Build the normalized spectral valley distribution complementary to the live mix.
        let max_m = mix_erb
            .iter()
            .take(n)
            .copied()
            .fold(0.0f64, f64::max)
            .max(1e-9);
        let mut comp = [0.0f64; ERB_BANDS];
        let mut sum = 0.0;
        for i in 0..n {
            let v = (max_m - mix_erb[i]).max(0.0);
            comp[i] = v;
            sum += v;
        }
        if sum <= 1e-12 {
            return 0.0;
        }
        for c in comp.iter_mut().take(n) {
            *c /= sum;
        }
        erb_w1_slices(&self.erb_spectrum[..n], &comp[..n])
    }

    /// Combined scattering-Euclidean + 1D ERB Wasserstein product metric.
    ///
    /// As the $\ell_2$-product of two valid metrics ($L_2$ on $\phi$ and $W_1$ on ERB CDFs),
    /// this distance strictly satisfies symmetry, identity of indiscernibles, and the triangle
    /// inequality while remaining smooth under frequency/formant translations.
    pub fn timbral_distance(&self, other: &Self) -> f64 {
        let a = self.to_feature_vec();
        let b = other.to_feature_vec();
        feature_and_w1_distance(&a, &self.erb_spectrum, &b, &other.erb_spectrum)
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

/// Fast closed-form 1D Wasserstein-1 distance between two ERB probability vectors.
#[inline]
pub fn erb_w1_slices(p: &[f64], q: &[f64]) -> f64 {
    let n = ERB_BANDS.min(p.len()).min(q.len());
    if n == 0 {
        return 0.0;
    }
    let sum_p: f64 = p[..n].iter().map(|&x| x.max(0.0)).sum();
    let sum_q: f64 = q[..n].iter().map(|&x| x.max(0.0)).sum();
    if sum_p <= 1e-12 && sum_q <= 1e-12 {
        return 0.0;
    }
    let inv_p = if sum_p > 1e-12 { 1.0 / sum_p } else { 0.0 };
    let inv_q = if sum_q > 1e-12 { 1.0 / sum_q } else { 0.0 };
    let mut cdf_p = 0.0;
    let mut cdf_q = 0.0;
    let mut acc = 0.0;
    for i in 0..n {
        cdf_p += p[i].max(0.0) * inv_p;
        cdf_q += q[i].max(0.0) * inv_q;
        acc += (cdf_p - cdf_q).abs();
    }
    (acc / n as f64).clamp(0.0, 1.0)
}

#[inline]
pub(crate) fn feature_and_w1_distance(
    a: &[f64; FEATURE_DIM],
    erb_a: &[f64],
    b: &[f64; FEATURE_DIM],
    erb_b: &[f64],
) -> f64 {
    let mut sq = 0.0f64;
    for i in 0..FEATURE_DIM {
        let d = a[i] - b[i];
        sq += d * d;
    }
    let w1 = erb_w1_slices(erb_a, erb_b) * 1.5;
    (sq + w1 * w1).sqrt()
}

// ============================================================================
// Cached STFT / Real-FFT Tables (Zero Per-Call Trigonometric Recomputation)
// ============================================================================

struct FftPlan {
    n: usize,
    bit_rev: Vec<usize>,
    /// Stage twiddle tables `(re, im)` for forward FFT (`sign = -1`); inverse uses `(re, -im)`.
    stage_twiddles: Vec<Vec<(f64, f64)>>,
}

impl FftPlan {
    fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two() && n >= 2);
        let mut bit_rev = vec![0usize; n];
        let bits = n.trailing_zeros();
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS - bits);
        }
        let mut stage_twiddles = Vec::new();
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let mut tw = Vec::with_capacity(half);
            let step = -TAU / len as f64;
            for k in 0..half {
                let (s, c) = (step * k as f64).sin_cos();
                tw.push((c, s));
            }
            stage_twiddles.push(tw);
            len <<= 1;
        }
        Self {
            n,
            bit_rev,
            stage_twiddles,
        }
    }

    fn execute(&self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        let n = self.n;
        debug_assert!(re.len() == n && im.len() == n);
        for (i, &j) in self.bit_rev.iter().enumerate() {
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let im_sign = if inverse { -1.0 } else { 1.0 };
        let mut len = 2usize;
        for tw in &self.stage_twiddles {
            let half = len / 2;
            let mut i = 0usize;
            while i < n {
                for (k, &(w_re, w_im_fwd)) in tw.iter().enumerate() {
                    let w_im = w_im_fwd * im_sign;
                    let a = i + k;
                    let b = a + half;
                    let u_re = re[a];
                    let u_im = im[a];
                    let v_re = re[b] * w_re - im[b] * w_im;
                    let v_im = re[b] * w_im + im[b] * w_re;
                    re[a] = u_re + v_re;
                    im[a] = u_im + v_im;
                    re[b] = u_re - v_re;
                    im[b] = u_im - v_im;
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
}

/// Real-to-complex FFT plan of length $N$ using an internal $N/2$-point complex FFT.
struct RealFftPlan {
    half_plan: FftPlan,
    /// Unpack twiddles $W_N^k = (\cos(-2\pi k/N), \sin(-2\pi k/N))$ for $k \in 0..N/2$.
    unpack_twiddles: Vec<(f64, f64)>,
}

impl RealFftPlan {
    fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two() && n >= 4);
        let half = n / 2;
        let mut unpack_twiddles = Vec::with_capacity(half);
        let step = -TAU / n as f64;
        for k in 0..half {
            let (s, c) = (step * k as f64).sin_cos();
            unpack_twiddles.push((c, s));
        }
        Self {
            half_plan: FftPlan::new(half),
            unpack_twiddles,
        }
    }

    /// Compute positive-frequency spectrum bins `1..N/2` of real input `x[0..N]` into
    /// `(out_re[0..N/2], out_im[0..N/2])` using scratch `(z_re[0..N/2], z_im[0..N/2])`.
    fn forward_real(
        &self,
        x: &[f64],
        z_re: &mut [f64],
        z_im: &mut [f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
    ) {
        let m = self.half_plan.n;
        for k in 0..m {
            z_re[k] = x[2 * k];
            z_im[k] = x[2 * k + 1];
        }
        self.half_plan.execute(z_re, z_im, false);
        // DC bin.
        out_re[0] = z_re[0] + z_im[0];
        out_im[0] = 0.0;
        for k in 1..m {
            let mk = m - k;
            let zr = z_re[k];
            let zi = z_im[k];
            let zmr = z_re[mk];
            let zmi = -z_im[mk]; // conjugate of Z[m - k]
            let even_re = 0.5 * (zr + zmr);
            let even_im = 0.5 * (zi + zmi);
            // O_k = -i/2 * (Z_k - conj(Z_{m-k})) = (0.5*(zi - zmi), -0.5*(zr - zmr))
            let odd_re = 0.5 * (zi - zmi);
            let odd_im = -0.5 * (zr - zmr);
            let (wr, wi) = self.unpack_twiddles[k];
            let t_re = wr * odd_re - wi * odd_im;
            let t_im = wr * odd_im + wi * odd_re;
            out_re[k] = even_re + t_re;
            out_im[k] = even_im + t_im;
        }
    }
}

struct StftContext {
    hann: Vec<f64>,
    bin_to_band: Vec<usize>,
    bin_freqs: Vec<f64>,
    rfft_1024: RealFftPlan,
    mod_plans: [RealFftPlan; 6], // lengths 16, 32, 64, 128, 256, 512
}

fn stft_context() -> &'static StftContext {
    static CTX: OnceLock<StftContext> = OnceLock::new();
    CTX.get_or_init(|| {
        let win = 1024usize;
        let n_bins = win / 2;
        let sr = f64::from(RATE);
        let erb_edges = erb_band_edges_hz();
        let mut bin_to_band = vec![ERB_BANDS; n_bins];
        let mut bin_freqs = vec![0.0f64; n_bins];
        for k in 0..n_bins {
            let f = k as f64 * sr / win as f64;
            bin_freqs[k] = f;
            if f >= erb_edges[0] && f <= erb_edges[ERB_BANDS] {
                for b in 0..ERB_BANDS {
                    if f >= erb_edges[b] && f < erb_edges[b + 1] {
                        bin_to_band[k] = b;
                        break;
                    }
                }
            }
        }
        let hann: Vec<f64> = (0..win)
            .map(|i| 0.5 * (1.0 - (TAU * i as f64 / win as f64).cos()))
            .collect();
        StftContext {
            hann,
            bin_to_band,
            bin_freqs,
            rfft_1024: RealFftPlan::new(win),
            mod_plans: [
                RealFftPlan::new(16),
                RealFftPlan::new(32),
                RealFftPlan::new(64),
                RealFftPlan::new(128),
                RealFftPlan::new(256),
                RealFftPlan::new(512),
            ],
        }
    })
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

    // Short-time Real-FFT scalogram (window = 1024, hop = 256 -> ~5.3 ms time resolution).
    let ctx = stft_context();
    let win = 1024usize;
    let hop = 256usize;
    let n_bins = win / 2;
    let sr = f64::from(RATE);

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
    let mut prev_mag = [0.0f64; 512];
    let mut windowed = [0.0f64; 1024];
    let mut z_re = [0.0f64; 512];
    let mut z_im = [0.0f64; 512];
    let mut spec_re = [0.0f64; 512];
    let mut spec_im = [0.0f64; 512];

    for h in 0..n_hops {
        let start = h * hop;
        let avail = frames.saturating_sub(start).min(win);
        for i in 0..avail {
            windowed[i] = mono[start + i] * ctx.hann[i];
        }
        windowed[avail..win].fill(0.0);
        ctx.rfft_1024
            .forward_real(&windowed, &mut z_re, &mut z_im, &mut spec_re, &mut spec_im);

        let mut frame_e = 0.0f64;
        let mut frame_band = [0.0f64; ERB_BANDS];
        for k in 1..n_bins {
            let pow = spec_re[k] * spec_re[k] + spec_im[k] * spec_im[k];
            let mag = pow.sqrt();
            frame_e += pow;
            centroid_num += ctx.bin_freqs[k] * pow;
            centroid_den += pow;
            let diff = (mag - prev_mag[k]).max(0.0);
            flux_acc += diff;
            prev_mag[k] = mag;
            let b = ctx.bin_to_band[k];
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

    // 2nd-order temporal modulation scattering via cached real-FFT plan.
    let mut mod_scattering = vec![0.0f64; MOD_SCATTER_DIMS];
    let mod_fft_len = n_hops.next_power_of_two().clamp(16, 512);
    let plan_idx = (mod_fft_len.trailing_zeros() - 4) as usize;
    let mod_plan = &ctx.mod_plans[plan_idx];
    let mod_half = mod_fft_len / 2;
    let mod_sr = sr / hop as f64; // ~187.5 Hz envelope sample rate
    let mut m_in = [0.0f64; 512];
    let mut m_zr = [0.0f64; 256];
    let mut m_zi = [0.0f64; 256];
    let mut m_re = [0.0f64; 256];
    let mut m_im = [0.0f64; 256];
    let norm_scale = (peak_e.max(1e-9)).recip();
    let inv_mod_len = 1.0 / mod_fft_len as f64;
    let df_mod = mod_sr * inv_mod_len;

    for (b, env) in macro_env.iter().enumerate() {
        m_in[..mod_fft_len].fill(0.0);
        let mean = env.iter().sum::<f64>() / env.len().max(1) as f64;
        for (i, &val) in env.iter().take(mod_fft_len).enumerate() {
            m_in[i] = (val - mean) * norm_scale;
        }
        mod_plan.forward_real(
            &m_in[..mod_fft_len],
            &mut m_zr[..mod_half],
            &mut m_zi[..mod_half],
            &mut m_re[..mod_half],
            &mut m_im[..mod_half],
        );
        let mut s_slow = 0.0;
        let mut s_mid = 0.0;
        let mut s_fast = 0.0;
        for k in 1..mod_half {
            let mf = k as f64 * df_mod;
            let mag = (m_re[k] * m_re[k] + m_im[k] * m_im[k]).sqrt() * inv_mod_len;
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
// Sloppy Models & Pullback Fisher Metric (Sparse Group Testing + OMP + Geodesic)
// ============================================================================

/// Discrete switch/mode gate separated out during Whitney-stratified macro extraction so
/// discontinuous jumps (waveform selectors, filter topology switches) never corrupt continuous
/// tangent derivatives.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiscreteStratumGate {
    pub param_index: usize,
    pub name: String,
    pub discrete_steps: u32,
    pub current_value: f32,
}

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
    /// Optional piecewise-linear curved geodesic trajectory knots `(macro_delta, param_vec)`
    /// respecting the bounded hypercube $[0, 1]^D$ (MBAM / logit-retraction manifold sweep).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub geodesic_knots: Vec<(f32, Vec<f32>)>,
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
    /// Discrete mode/topology switches separated by Whitney stratification.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub discrete_gates: Vec<DiscreteStratumGate>,
    /// Number of audio probe evaluations spent extracting this basis (tracks group-testing
    /// / compressed-sensing sample efficiency).
    #[serde(default)]
    pub probe_evals: usize,
}

/// Canonical 0.45 s MIDI probe (C3 + C4 dyad) used for fast offline preset fingerprinting
/// and Sloppy-Model Jacobian probing.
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
        ..MidiClip::default()
    }
}

/// Compact multi-condition micro-probe (~0.85 s) covering low register, soft velocity layer,
/// hard velocity chord, and legato overlap so multi-sampled and expressive instruments reveal
/// velocity-switch, register, and glide behavior within one short render.
pub fn multi_condition_probe_midi() -> MidiClip {
    MidiClip {
        name: "kerf_multi_probe".to_owned(),
        tempo_map: TempoMap::constant(120.0),
        notes: vec![
            MidiNote {
                beat: 0.0,
                duration_beats: 0.35,
                pitch: 36, // C2 low register
                velocity: 105,
                channel: 0,
            },
            MidiNote {
                beat: 0.42,
                duration_beats: 0.30,
                pitch: 60, // C4 soft velocity layer
                velocity: 45,
                channel: 0,
            },
            MidiNote {
                beat: 0.80,
                duration_beats: 0.38,
                pitch: 60, // C4 hard dyad
                velocity: 120,
                channel: 0,
            },
            MidiNote {
                beat: 0.80,
                duration_beats: 0.38,
                pitch: 67, // G4
                velocity: 116,
                channel: 0,
            },
            MidiNote {
                beat: 1.08,
                duration_beats: 0.32,
                pitch: 69, // A4 legato overlap
                velocity: 96,
                channel: 0,
            },
        ],
        ..MidiClip::default()
    }
}

#[inline]
fn deterministic_rademacher(seed: u64) -> f64 {
    // SplitMix64 hash -> {-1.0, +1.0}.
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if (z & 1) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Extract the top `max_macros` **Stiff Macro Directions** around a plugin's current preset
/// $\theta_0$ via the Pullback Fisher Information Matrix $G = J^\top J$ (Transtrum–Machta–Sethna
/// Sloppy Models formalism), accelerated by:
///
/// 1. **Whitney Stratification**: isolates discrete switches (`discrete_steps > 0`) from
///    continuous coordinates so discontinuities do not corrupt tangent derivatives.
/// 2. **Structural Priors + Hierarchical Adaptive Group Testing**: uses CLAP `remote_pages` and
///    `group_id`/`module` hierarchies to prune dormant/sloppy parameter banks in $O(s \log(D/s))$
///    renders instead of $O(D)$!
/// 3. **Compressed Sensing OMP Fallback**: if $> 48$ continuous parameters remain active after
///    group pruning, recovers the sparse Jacobian rows from $m = 48$ Rademacher directional
///    probes via Orthogonal Matching Pursuit (Tropp & Gilbert 2007).
/// 4. **Dual Gram Eigendecomposition**: solves $M = J J^\top \in \mathbb{R}^{K \times K}$
///    ($K = 55$) in $O(K^3)$ (< 1 ms) regardless of $D$.
pub fn extract_stiff_macros(
    instance: &mut dyn PluginInstance,
    max_macros: usize,
    step_eps: f32,
) -> StiffMacroBasis {
    let base_params = instance.all_params();
    let d = base_params.len();
    let desc = instance.descriptor().clone();
    let plugin_id = desc.id.clone();
    let max_r = max_macros.clamp(1, 12).min(d.max(1));
    if d == 0 {
        return StiffMacroBasis {
            plugin_id,
            total_params: 0,
            base_params,
            axes: Vec::new(),
            sloppiness_ratio: 1.0,
            discrete_gates: Vec::new(),
            probe_evals: 0,
        };
    }

    let eps = step_eps.clamp(0.01, 0.25);
    let probe_clip = canonical_probe_midi();
    let is_fx = desc.kind == crate::plugin::PluginKind::Effect;

    // 1. Whitney stratification: split discrete switches vs continuous coordinates.
    let mut discrete_gates = Vec::new();
    let mut cont_indices = Vec::with_capacity(d);
    for (j, &p0) in base_params.iter().enumerate() {
        if let Some(info) = desc.params.get(j)
            && info.discrete_steps > 0
        {
            discrete_gates.push(DiscreteStratumGate {
                param_index: j,
                name: info.name.clone(),
                discrete_steps: info.discrete_steps,
                current_value: p0,
            });
            continue;
        }
        cont_indices.push(j);
    }
    if cont_indices.is_empty() {
        // All parameters are discrete; fall back to probing all so caller still gets directions.
        cont_indices.extend(0..d);
    }

    let mut probe_evals = 0usize;
    let mut eval_features = |inst: &mut dyn PluginInstance, params: &[f32]| -> [f64; FEATURE_DIM] {
        probe_evals += 1;
        inst.set_all_params(params);
        inst.reset();
        let pcm = if is_fx {
            let mut buf = fx_probe_signal(0.35);
            process_fx_chunked(inst, &mut buf, DEFAULT_PLUGIN_BLOCK_FRAMES);
            buf
        } else {
            render_midi_clip(inst, &probe_clip, 0.18)
        };
        extract_fingerprint(&pcm).to_feature_vec()
    };

    let base_feat = eval_features(instance, &base_params);
    let mut perturbed = base_params.clone();

    // Helper: test a group of parameters simultaneously with deterministic Rademacher signs.
    let mut test_group = |inst: &mut dyn PluginInstance, group: &[usize], salt: u64| -> f64 {
        let mut any_moved = false;
        for &j in group {
            let p0 = base_params[j];
            let s = deterministic_rademacher((j as u64).wrapping_mul(1_000_003) ^ salt) as f32;
            let cand = p0 + s * eps;
            let p1 = if (0.0..=1.0).contains(&cand) {
                cand
            } else {
                (p0 - s * eps).clamp(0.0, 1.0)
            };
            if (p1 - p0).abs() > 1e-6 {
                perturbed[j] = p1;
                any_moved = true;
            }
        }
        if !any_moved {
            return 0.0;
        }
        let f1 = eval_features(inst, &perturbed);
        for &j in group {
            perturbed[j] = base_params[j];
        }
        let sq: f64 = f1
            .iter()
            .zip(base_feat.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum();
        sq.sqrt() / f64::from(eps)
    };

    // 2. Stage-1 Adaptive Hierarchical Group Testing when continuous dimension > 24.
    let active_candidates: Vec<usize> = if cont_indices.len() <= 24 {
        cont_indices.clone()
    } else {
        let mut is_prior = vec![false; d];
        let mut active = Vec::new();
        // Always include author-curated CLAP remote-control / macro page indices directly.
        for page in &desc.remote_pages {
            for &idx in &page.param_indices {
                if idx < d
                    && !is_prior[idx]
                    && desc.params.get(idx).is_none_or(|p| p.discrete_steps == 0)
                {
                    is_prior[idx] = true;
                    active.push(idx);
                }
            }
        }
        // Group remaining continuous parameters by (group_id, module) bank.
        let mut by_bank: BTreeMap<(u32, String), Vec<usize>> = BTreeMap::new();
        for &j in &cont_indices {
            if is_prior[j] {
                continue;
            }
            let key = desc.params.get(j).map_or_else(
                || ((j / 8) as u32, String::new()),
                |p| {
                    if p.module.is_empty() && p.group_id == 0 {
                        ((j / 8) as u32, String::new())
                    } else {
                        (p.group_id, p.module.clone())
                    }
                },
            );
            by_bank.entry(key).or_default().push(j);
        }
        let mut leaf_groups: Vec<Vec<usize>> = Vec::new();
        for (_, idxs) in by_bank {
            for chunk in idxs.chunks(12) {
                leaf_groups.push(chunk.to_vec());
            }
        }

        // Measure reference sensitivity scale from prior group (if present).
        let mut max_resp = if !active.is_empty() {
            test_group(instance, &active, 0xA11CE)
        } else {
            0.0
        };

        // If many leaf groups (> 24), run a coarse super-group pass first (binary hierarchy!).
        let candidate_leaves: Vec<Vec<usize>> = if leaf_groups.len() > 24 {
            let mut super_resps: Vec<(Vec<Vec<usize>>, f64)> = Vec::new();
            for super_chunk in leaf_groups.chunks(4) {
                let flat: Vec<usize> = super_chunk.iter().flatten().copied().collect();
                let r = test_group(instance, &flat, 0x50FE_0001);
                max_resp = max_resp.max(r);
                super_resps.push((super_chunk.to_vec(), r));
            }
            let thresh = (max_resp * 0.015).max(0.02);
            super_resps
                .into_iter()
                .filter(|(_, r)| *r >= thresh)
                .flat_map(|(sub, _)| sub)
                .collect()
        } else {
            leaf_groups
        };

        let mut leaf_resps: Vec<(Vec<usize>, f64)> = Vec::with_capacity(candidate_leaves.len());
        for (gi, grp) in candidate_leaves.into_iter().enumerate() {
            let r = test_group(instance, &grp, 0x1EAF_0000u64 + gi as u64);
            max_resp = max_resp.max(r);
            leaf_resps.push((grp, r));
        }
        let leaf_thresh = (max_resp * 0.015).max(0.02);
        for (grp, r) in leaf_resps {
            if r >= leaf_thresh {
                active.extend(grp);
            }
        }
        active.sort_unstable();
        active.dedup();
        if active.is_empty() {
            cont_indices.iter().copied().take(24).collect()
        } else {
            active
        }
    };

    // 3. Stage-2 Jacobian construction: exact finite differences when |active| <= 48,
    //    or Rademacher Compressed Sensing + Orthogonal Matching Pursuit (OMP) when |active| > 48.
    let mut jac = vec![[0.0f64; FEATURE_DIM]; d];
    if active_candidates.len() <= 48 {
        for &j in &active_candidates {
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
    } else {
        // Compressed Sensing: m = 48 Rademacher measurements -> OMP sparse row recovery.
        let n_act = active_candidates.len();
        let m = 48usize.min(n_act);
        let mut omega = vec![0.0f64; m * n_act];
        let mut y_mat = vec![[0.0f64; FEATURE_DIM]; m];
        let inv_sqrt_m = 1.0 / (m as f64).sqrt();

        for row in 0..m {
            for (c, &j) in active_candidates.iter().enumerate() {
                let p0 = base_params[j];
                let s = deterministic_rademacher(
                    (row as u64).wrapping_mul(6_364_136_223_846_793_005) ^ (j as u64),
                );
                let step = (s as f32) * eps * 0.5;
                let p1 = (p0 + step).clamp(0.0, 1.0);
                let actual_delta = f64::from(p1 - p0);
                omega[row * n_act + c] = actual_delta * inv_sqrt_m;
                perturbed[j] = p1;
            }
            let f1 = eval_features(instance, &perturbed);
            for &j in &active_candidates {
                perturbed[j] = base_params[j];
            }
            for k in 0..FEATURE_DIM {
                y_mat[row][k] = (f1[k] - base_feat[k]) * inv_sqrt_m;
            }
        }

        // Recover each feature row J[k, active] with Orthogonal Matching Pursuit (sparsity <= 14).
        let sparsity = 14usize.min(m / 2).min(n_act);
        let mut y_col = vec![0.0f64; m];
        for k in 0..FEATURE_DIM {
            for row in 0..m {
                y_col[row] = y_mat[row][k];
            }
            let x_hat = omp_recover(&omega, m, n_act, &y_col, sparsity);
            for (c, &j) in active_candidates.iter().enumerate() {
                jac[j][k] = x_hat[c];
            }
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
                let pname = desc
                    .params
                    .get(idx)
                    .map_or_else(|| format!("p{idx}"), |p| p.name.clone());
                (idx, pname, w as f32)
            })
            .collect();
        ranked_params.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
        ranked_params.truncate(3);

        let weights_f32: Vec<f32> = u.into_iter().map(|x| x as f32).collect();
        let geodesic_knots = build_logit_geodesic_knots(&base_params, &weights_f32);

        axes.push(StiffMacroAxis {
            label: format!("{label_str}_{}", rank + 1),
            eigenvalue: lam,
            variance_share: if total_var > 1e-12 {
                lam / total_var
            } else {
                0.0
            },
            weights: weights_f32,
            top_params: ranked_params,
            geodesic_knots,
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
        discrete_gates,
        probe_evals,
    }
}

/// Build smooth logit-retraction geodesic knots along a macro direction on the open hypercube
/// $(0, 1)^D$, preventing hard clipping stalls at box boundaries while matching the exact
/// linear tangent $\theta_0 + \delta u$ near $\delta = 0$.
fn build_logit_geodesic_knots(base: &[f32], weights: &[f32]) -> Vec<(f32, Vec<f32>)> {
    let knot_deltas = [-0.6f32, -0.3, 0.0, 0.3, 0.6];
    let mut knots = Vec::with_capacity(knot_deltas.len());
    for &delta in &knot_deltas {
        let mut p = Vec::with_capacity(base.len());
        for (&b, &w) in base.iter().zip(weights.iter()) {
            if w.abs() < 1e-6 || delta == 0.0 {
                p.push(b);
                continue;
            }
            // Bernoulli Fisher exponential map: d(theta)/d(delta) = w at delta=0,
            // smoothly approaching 0/1 asymptotically without hard corner kinks.
            let bc = f64::from(b).clamp(1e-3, 1.0 - 1e-3);
            let var = bc * (1.0 - bc);
            let eta0 = (bc / (1.0 - bc)).ln();
            let eta = eta0 + f64::from(delta) * f64::from(w) / var.max(0.04);
            let sig = 1.0 / (1.0 + (-eta.clamp(-12.0, 12.0)).exp());
            p.push(sig.clamp(0.0, 1.0) as f32);
        }
        knots.push((delta, p));
    }
    knots
}

/// Orthogonal Matching Pursuit (Tropp & Gilbert 2007) solving $\min_x \|A x - y\|_2$ subject
/// to $\|x\|_0 \le s$, where `a` is row-major `m × n`.
fn omp_recover(a: &[f64], m: usize, n: usize, y: &[f64], max_sparsity: usize) -> Vec<f64> {
    let mut x = vec![0.0f64; n];
    let y_norm_sq: f64 = y.iter().map(|&v| v * v).sum();
    if y_norm_sq <= 1e-18 || m == 0 || n == 0 {
        return x;
    }

    let mut col_norms = vec![0.0f64; n];
    for c in 0..n {
        let mut s = 0.0;
        for r in 0..m {
            let v = a[r * n + c];
            s += v * v;
        }
        col_norms[c] = s.sqrt();
    }

    let mut support: Vec<usize> = Vec::with_capacity(max_sparsity);
    let mut residual = y.to_vec();
    let mut coeffs = Vec::new();

    for _ in 0..max_sparsity {
        // Select column with largest normalized correlation to residual.
        let mut best_c = None;
        let mut best_corr = 1e-12;
        for c in 0..n {
            if col_norms[c] <= 1e-12 || support.contains(&c) {
                continue;
            }
            let mut dot = 0.0;
            for r in 0..m {
                dot += a[r * n + c] * residual[r];
            }
            let score = dot.abs() / col_norms[c];
            if score > best_corr {
                best_corr = score;
                best_c = Some(c);
            }
        }
        let Some(c_new) = best_c else {
            break;
        };
        support.push(c_new);
        let k = support.len();

        // Solve normal equations (A_S^T A_S + 1e-9 I) c = A_S^T y via Gaussian elimination.
        let mut ata = vec![0.0f64; k * k];
        let mut aty = vec![0.0f64; k];
        for i in 0..k {
            let ci = support[i];
            let mut rhs = 0.0;
            for r in 0..m {
                rhs += a[r * n + ci] * y[r];
            }
            aty[i] = rhs;
            for j in i..k {
                let cj = support[j];
                let mut dot = 0.0;
                for r in 0..m {
                    dot += a[r * n + ci] * a[r * n + cj];
                }
                if i == j {
                    dot += 1e-9;
                }
                ata[i * k + j] = dot;
                ata[j * k + i] = dot;
            }
        }
        coeffs = solve_dense_symmetric(&mut ata, &mut aty, k);

        // Update residual r = y - A_S * coeffs.
        let mut res_sq = 0.0;
        for r in 0..m {
            let mut pred = 0.0;
            for (i, &ci) in support.iter().enumerate() {
                pred += a[r * n + ci] * coeffs[i];
            }
            let diff = y[r] - pred;
            residual[r] = diff;
            res_sq += diff * diff;
        }
        if res_sq <= 1e-6 * y_norm_sq {
            break;
        }
    }

    for (i, &ci) in support.iter().enumerate() {
        if let Some(&val) = coeffs.get(i) {
            x[ci] = val;
        }
    }
    x
}

fn solve_dense_symmetric(a: &mut [f64], b: &mut [f64], n: usize) -> Vec<f64> {
    for k in 0..n {
        let mut piv_row = k;
        let mut piv_val = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if piv_val < 1e-14 {
            continue;
        }
        if piv_row != k {
            for c in k..n {
                a.swap(k * n + c, piv_row * n + c);
            }
            b.swap(k, piv_row);
        }
        let diag = a[k * n + k];
        for r in (k + 1)..n {
            let factor = a[r * n + k] / diag;
            a[r * n + k] = 0.0;
            for c in (k + 1)..n {
                a[r * n + c] -= factor * a[k * n + c];
            }
            b[r] -= factor * b[k];
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in (i + 1)..n {
            s -= a[i * n + c] * x[c];
        }
        let diag = a[i * n + i];
        x[i] = if diag.abs() > 1e-14 { s / diag } else { 0.0 };
    }
    x
}

/// Apply macro deltas `deltas[k]` along the extracted [`StiffMacroBasis`].
///
/// When `geodesic_knots` are present on an axis, interpolates smoothly along the bounded
/// logit-retraction geodesic curve and sums offsets relative to $\theta_0$; otherwise falls
/// back to the exact linear tangent $\text{clamp}_{[0,1]}(\theta_0 + \sum_k \delta_k u_k)$.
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
        if axis.geodesic_knots.len() >= 2 && axis.geodesic_knots[0].1.len() == params.len() {
            let curved = eval_geodesic_knots(&axis.geodesic_knots, delta);
            for ((p, &b), &c) in params
                .iter_mut()
                .zip(basis.base_params.iter())
                .zip(curved.iter())
            {
                *p = (*p + (c - b)).clamp(0.0, 1.0);
            }
        } else {
            for (p, &w) in params.iter_mut().zip(axis.weights.iter()) {
                *p = (*p + delta * w).clamp(0.0, 1.0);
            }
        }
    }
    instance.set_all_params(&params);
}

fn eval_geodesic_knots(knots: &[(f32, Vec<f32>)], delta: f32) -> Vec<f32> {
    if delta <= knots[0].0 {
        return knots[0].1.clone();
    }
    let last = knots.len() - 1;
    if delta >= knots[last].0 {
        return knots[last].1.clone();
    }
    for w in knots.windows(2) {
        let (d0, ref p0) = w[0];
        let (d1, ref p1) = w[1];
        if delta >= d0 && delta <= d1 {
            let span = (d1 - d0).max(1e-6);
            let t = (delta - d0) / span;
            return p0
                .iter()
                .zip(p1.iter())
                .map(|(&a, &b)| a + t * (b - a))
                .collect();
        }
    }
    knots[last].1.clone()
}

// ============================================================================
// Farina Synchronized Exponential Sine Sweep + Time-Varying FX Identification
// ============================================================================

/// Physical operator card extracted automatically from any black-box audio effect plugin via
/// Farina's Exponential Sine Sweep (Volterra/Hammerstein harmonic separation) + dynamic step
/// + periodic LFO modulation detector.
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
    /// Detected periodic LFO modulation rate (Hz) for chorus/tremolo/phaser (`0.0` if static).
    #[serde(default)]
    pub lfo_mod_rate_hz: f64,
    /// Detected periodic LFO modulation depth in `[0, 1]`.
    #[serde(default)]
    pub lfo_mod_depth: f64,
    /// Estimated dynamic gain-reduction attack time (ms) from step-up transition.
    #[serde(default)]
    pub comp_attack_ms: f64,
    /// Estimated dynamic gain-reduction release time (ms) from step-down transition.
    #[serde(default)]
    pub comp_release_ms: f64,
}

/// Probe any black-box [`PluginKind::Effect`] [`PluginInstance`] with a Farina Synchronized
/// Exponential Sine Sweep (30 Hz – 16 kHz) + dual-level dynamic attack/release staircase +
/// periodic LFO modulation detector + stereo decorrelation probe, returning its physical
/// [`FxOperatorCard`].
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
    let fade_n = (0.005 * sr) as usize;
    for (i, slot) in sweep.iter_mut().enumerate() {
        let t = i as f64 / sr;
        let phase = TAU * f1 * l_const * ((t / l_const).exp() - 1.0);
        let env = if i < fade_n {
            i as f64 / fade_n as f64
        } else if i + fade_n >= n_sweep {
            (n_sweep - i) as f64 / fade_n as f64
        } else {
            1.0
        };
        *slot = 0.45 * env * phase.sin();
    }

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

    // Feed sweep through FX in bounded blocks (safe for real CLAP/VST3/SHM plugins!).
    let mut buf = vec![0.0f32; n_total * CHANNELS];
    for (i, &val) in sweep.iter().enumerate() {
        let v = val as f32;
        buf[i * 2] = v;
        buf[i * 2 + 1] = v;
    }
    fx.reset();
    process_fx_chunked(fx, &mut buf, DEFAULT_PLUGIN_BLOCK_FRAMES);

    // FFT deconvolution: h = IFFT(FFT(y) * FFT(inv_filter)).
    let fft_len = (n_total + n_sweep).next_power_of_two();
    let plan_big = FftPlan::new(fft_len);
    let mut y_re = vec![0.0f64; fft_len];
    let mut y_im = vec![0.0f64; fft_len];
    let mut f_re = vec![0.0f64; fft_len];
    let mut f_im = vec![0.0f64; fft_len];
    for (i, slot) in y_re.iter_mut().enumerate().take(n_total) {
        *slot = 0.5 * (f64::from(buf[i * 2]) + f64::from(buf[i * 2 + 1]));
    }
    f_re[..n_sweep].copy_from_slice(&inv_filter[..n_sweep]);
    plan_big.execute(&mut y_re, &mut y_im, false);
    plan_big.execute(&mut f_re, &mut f_im, false);
    for k in 0..fft_len {
        let re = y_re[k] * f_re[k] - y_im[k] * f_im[k];
        let im = y_re[k] * f_im[k] + y_im[k] * f_re[k];
        y_re[k] = re;
        y_im[k] = im;
    }
    plan_big.execute(&mut y_re, &mut y_im, true);

    let ir_peak = (n_sweep - 1 + latency_samples).min(fft_len.saturating_sub(1));
    let pre = 64usize.min(ir_peak);
    let eq_win = 2048usize;
    let eq_plan = FftPlan::new(eq_win);
    let mut eq_re = vec![0.0f64; eq_win];
    let mut eq_im = vec![0.0f64; eq_win];
    for (i, slot) in eq_re.iter_mut().enumerate() {
        let src = ir_peak - pre + i;
        if src < fft_len {
            *slot = y_re[src];
        }
    }
    eq_plan.execute(&mut eq_re, &mut eq_im, false);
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
        let t20_s = (t20_idx as f64 / sr).max(0.0);
        (t20_s * 3.0).clamp(0.0, 6.0)
    } else {
        0.0
    };

    // 2. Single-tone harmonic distortion + time-varying LFO modulation detector (440 Hz @ -6 dBFS).
    let tone_n = 32_768usize; // ~0.68 s -> resolves LFO rates down to ~1.5 Hz cleanly
    let f0 = 440.0f64;
    let mut tone_buf = vec![0.0f32; tone_n * CHANNELS];
    for i in 0..tone_n {
        let v = (0.5 * (TAU * f0 * i as f64 / sr).sin()) as f32;
        tone_buf[i * 2] = v;
        tone_buf[i * 2 + 1] = v;
    }
    fx.reset();
    process_fx_chunked(fx, &mut tone_buf, DEFAULT_PLUGIN_BLOCK_FRAMES);

    let win_h = 4096usize;
    let plan_h = FftPlan::new(win_h);
    let mut h_re = vec![0.0f64; win_h];
    let mut h_im = vec![0.0f64; win_h];
    for (i, slot) in h_re.iter_mut().enumerate() {
        let s = tone_n - win_h + i;
        let hann = 0.5 * (1.0 - (TAU * i as f64 / win_h as f64).cos());
        *slot = 0.5 * (f64::from(tone_buf[s * 2]) + f64::from(tone_buf[s * 2 + 1])) * hann;
    }
    plan_h.execute(&mut h_re, &mut h_im, false);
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

    // Envelope modulation spectrum over the steady-state portion of `tone_buf` (blocks of 256 samples -> 187.5 Hz).
    let (lfo_mod_rate_hz, lfo_mod_depth) = detect_lfo_modulation(&tone_buf[8192 * CHANNELS..], sr);

    // 3. Dynamic 4-stage staircase compression + attack/release probe (-24 -> -12 -> -2 -> -12 dBFS).
    // Dropping back to -12 dBFS (rather than silence/-24) keeps direct signal above any short
    // reverb tail so compressor gain recovery is clearly observable even on channel strips with room.
    let step_n = 10_000usize; // ~208 ms per level
    let mut dyn_buf = vec![0.0f32; step_n * 4 * CHANNELS];
    let levels = [0.0631f64, 0.2512f64, 0.7943f64, 0.2512f64];
    for (stage, &amp) in levels.iter().enumerate() {
        for i in 0..step_n {
            let idx = stage * step_n + i;
            let v = (amp * (TAU * 300.0 * idx as f64 / sr).sin()) as f32;
            dyn_buf[idx * 2] = v;
            dyn_buf[idx * 2 + 1] = v;
        }
    }
    fx.reset();
    process_fx_chunked(fx, &mut dyn_buf, DEFAULT_PLUGIN_BLOCK_FRAMES);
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
    let out_rel_steady = seg_rms(step_n * 3 + step_n / 2, step_n * 4);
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
    let (comp_attack_ms, comp_release_ms) = if gain_reduction_db > 1.5 {
        estimate_comp_attack_release(&dyn_buf, step_n, out_h, out_rel_steady, sr)
    } else {
        (0.0, 0.0)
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
    process_fx_chunked(fx, &mut st_buf, DEFAULT_PLUGIN_BLOCK_FRAMES);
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
        lfo_mod_rate_hz,
        lfo_mod_depth,
        comp_attack_ms,
        comp_release_ms,
    }
}

fn detect_lfo_modulation(steady_stereo: &[f32], sr: f64) -> (f64, f64) {
    let block = 256usize;
    let frames = steady_stereo.len() / CHANNELS;
    let n_blocks = frames / block;
    if n_blocks < 16 {
        return (0.0, 0.0);
    }
    let mut env = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        let mut sq = 0.0;
        let base = b * block;
        for i in 0..block {
            let l = f64::from(steady_stereo[(base + i) * CHANNELS]);
            let r = f64::from(steady_stereo[(base + i) * CHANNELS + 1]);
            let m = 0.5 * (l + r);
            sq += m * m;
        }
        env.push((sq / block as f64).sqrt());
    }
    let mean = env.iter().sum::<f64>() / env.len() as f64;
    if mean <= 1e-6 {
        return (0.0, 0.0);
    }
    let fft_n = n_blocks.next_power_of_two().clamp(16, 256);
    let plan = FftPlan::new(fft_n);
    let mut re = vec![0.0f64; fft_n];
    let mut im = vec![0.0f64; fft_n];
    let n_used = n_blocks.min(fft_n);
    for i in 0..n_used {
        let hann = 0.5 * (1.0 - (TAU * i as f64 / n_used as f64).cos());
        re[i] = (env[i] - mean) * hann;
    }
    plan.execute(&mut re, &mut im, false);
    let env_sr = sr / block as f64;
    let mut best_hz = 0.0;
    let mut best_mag = 0.0;
    for k in 1..(fft_n / 2) {
        let hz = k as f64 * env_sr / fft_n as f64;
        if !(0.4..=20.0).contains(&hz) {
            continue;
        }
        let mag = (re[k] * re[k] + im[k] * im[k]).sqrt() * (4.0 / n_used as f64);
        if mag > best_mag {
            best_mag = mag;
            best_hz = hz;
        }
    }
    let depth = (best_mag / mean).clamp(0.0, 1.0);
    if depth < 0.03 {
        (0.0, 0.0)
    } else {
        (best_hz, depth)
    }
}

fn estimate_comp_attack_release(
    dyn_buf: &[f32],
    step_n: usize,
    steady_high: f64,
    steady_low: f64,
    sr: f64,
) -> (f64, f64) {
    let win = 160usize; // ~3.3 ms (~1 full cycle of 300 Hz probe)
    let hop = 40usize; // ~0.83 ms time resolution
    let win_rms = |start_frame: usize| -> f64 {
        let mut s = 0.0;
        let end = (start_frame + win).min(dyn_buf.len() / CHANNELS);
        for i in start_frame..end {
            let v = 0.5 * (f64::from(dyn_buf[i * 2]) + f64::from(dyn_buf[i * 2 + 1]));
            s += v * v;
        }
        (s / (end - start_frame).max(1) as f64).sqrt()
    };

    // Attack: stage 2 start (`step_n * 2`), find overshoot peak within first 20 ms and time to settle.
    let atk_start = step_n * 2;
    let mut peak_atk = steady_high;
    let mut peak_off = 0usize;
    let search_atk = (step_n / 6).min(1200);
    let mut off = 0usize;
    while off < search_atk {
        let r = win_rms(atk_start + off);
        if r > peak_atk {
            peak_atk = r;
            peak_off = off;
        }
        off += hop;
    }
    let mut attack_ms = 0.0;
    if peak_atk > steady_high * 1.02 {
        let target = steady_high + 0.37 * (peak_atk - steady_high);
        let mut t_frames = peak_off + hop;
        while t_frames + win < step_n {
            if win_rms(atk_start + t_frames) <= target {
                break;
            }
            t_frames += hop;
        }
        attack_ms = ((t_frames - peak_off) as f64 / sr * 1000.0).clamp(0.5, 200.0);
    }

    // Release: stage 3 start (`step_n * 3`), locate minimum ducked trough (skipping any short
    // comb/reverb bleed from stage 2) and measure 63% recovery time back toward `steady_low`.
    let rel_start = step_n * 3;
    let mut dip_rel = f64::INFINITY;
    let mut dip_off = 0usize;
    let search_rel = step_n / 2;
    let mut off = 0usize;
    while off < search_rel {
        let r = win_rms(rel_start + off);
        if r < dip_rel {
            dip_rel = r;
            dip_off = off;
        }
        off += hop;
    }
    let mut release_ms = 0.0;
    if steady_low > dip_rel * 1.02 {
        let target = steady_low - 0.37 * (steady_low - dip_rel);
        let mut t_frames = dip_off + hop;
        while t_frames + win < step_n {
            if win_rms(rel_start + t_frames) >= target {
                break;
            }
            t_frames += hop;
        }
        release_ms = ((t_frames - dip_off) as f64 / sr * 1000.0).clamp(1.0, 400.0);
    }
    (attack_ms, release_ms)
}

// ============================================================================
// Sound Atlas Retrieval, Persistent ACCPM Cutting-Plane & Audio Contact Sheet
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

/// Search `entries` with tag/exclusion filters, scattering + 1D Wasserstein OT distance,
/// psychoacoustic ERB orthogonal complement penalty, and greedy $\varepsilon$-Net / MMR diversity.
pub fn search_atlas(entries: &[SoundAtlasEntry], query: &AtlasSearchQuery) -> Vec<AtlasSearchHit> {
    let k = query.top_k.clamp(1, 32);
    let inc: Vec<String> = query
        .include_tags
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let exc: Vec<String> = query
        .exclude_tags
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let target_vec = query
        .target_fingerprint
        .as_ref()
        .map(AcousticFingerprint::to_feature_vec);
    let target_erb = query
        .target_fingerprint
        .as_ref()
        .map(|t| t.erb_spectrum.as_slice());

    // Precompute feature vectors once for zero redundant allocations inside MMR loop.
    let mut scored: Vec<(usize, [f64; FEATURE_DIM], f64, f64, f64, f64)> = Vec::new();
    for (idx, entry) in entries.iter().enumerate() {
        let name_lo = entry.name.to_ascii_lowercase();
        let has_term = |term: &str| -> bool {
            name_lo.contains(term)
                || entry
                    .tags
                    .iter()
                    .any(|t| t.to_ascii_lowercase().contains(term))
        };
        if exc.iter().any(|bad| has_term(bad)) {
            continue;
        }
        let tag_hits = if inc.is_empty() {
            1.0
        } else {
            let matched = inc.iter().filter(|t| has_term(t)).count();
            matched as f64 / inc.len() as f64
        };
        let fvec = entry.fingerprint.to_feature_vec();
        let t_dist = match (&target_vec, target_erb) {
            (Some(tv), Some(terb)) => {
                feature_and_w1_distance(&fvec, &entry.fingerprint.erb_spectrum, tv, terb)
            }
            _ => 0.0,
        };
        let mask = query
            .mix_erb_mask
            .as_deref()
            .map_or(0.0, |m| entry.fingerprint.erb_masking_overlap(m));
        let base_cost = t_dist + query.masking_weight * mask * 3.0 - tag_hits * 1.5;
        scored.push((idx, fvec, base_cost, t_dist, mask, tag_hits));
    }

    // Greedy MMR / farthest-point selection so returned candidates cover distinct timbral modes.
    let div_w = query.diversity_weight.clamp(0.0, 2.0);
    let mut chosen: Vec<(usize, [f64; FEATURE_DIM], f64, f64, f64, f64)> = Vec::with_capacity(k);
    let mut used = vec![false; scored.len()];
    let mut min_dists = vec![f64::INFINITY; scored.len()];

    for _ in 0..k.min(scored.len()) {
        let mut best_pos = None;
        let mut best_obj = f64::INFINITY;
        for (pos, &(_, _, base_cost, _, _, _)) in scored.iter().enumerate() {
            if used[pos] {
                continue;
            }
            let min_dist = if chosen.is_empty() {
                0.0
            } else {
                min_dists[pos]
            };
            let obj = base_cost - div_w * min_dist;
            if obj < best_obj {
                best_obj = obj;
                best_pos = Some(pos);
            }
        }
        if let Some(pos) = best_pos {
            used[pos] = true;
            let picked = scored[pos];
            let picked_idx = picked.0;
            let picked_vec = picked.1;
            chosen.push(picked);
            // Incrementally maintain min distance to chosen set in O(N) per round (not O(k*N)).
            for (other_pos, &(other_idx, ref other_vec, _, _, _, _)) in scored.iter().enumerate() {
                if !used[other_pos] {
                    let d = feature_and_w1_distance(
                        other_vec,
                        &entries[other_idx].fingerprint.erb_spectrum,
                        &picked_vec,
                        &entries[picked_idx].fingerprint.erb_spectrum,
                    );
                    if d < min_dists[other_pos] {
                        min_dists[other_pos] = d;
                    }
                }
            }
        }
    }

    chosen
        .into_iter()
        .map(
            |(idx, _, score, timbral_distance, masking_overlap, tag_match)| AtlasSearchHit {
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

/// One accumulated half-space preference constraint `(rejected - winner)^T x <= rhs` representing
/// "user/agent preferred `winner` over `rejected`" across multi-turn Contact Sheet auditions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreferenceConstraint {
    pub winner: Vec<f64>,
    pub rejected: Vec<f64>,
}

/// Persistent Analytic Center Cutting-Plane Method (ACCPM) preference polytope (Boyd &
/// Vandenberghe §8.5; Atkinson & Vaidya 1995).
///
/// Accumulates pairwise preference cuts across audition turns without forgetting earlier rounds
/// (unlike stateless Rocchio shifts), contracting the feasible timbre volume exponentially with
/// turn count while tolerating noisy preference reversals via soft-margin barrier slacks.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PreferencePolytope {
    #[serde(default)]
    pub constraints: Vec<PreferenceConstraint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor: Option<Vec<f64>>,
}

impl PreferencePolytope {
    /// Record one audition choice (`winner` preferred over every vector in `rejected`).
    pub fn add_choice(&mut self, winner: &[f64; FEATURE_DIM], rejected: &[[f64; FEATURE_DIM]]) {
        self.anchor = Some(winner.to_vec());
        for r in rejected {
            self.constraints.push(PreferenceConstraint {
                winner: winner.to_vec(),
                rejected: r.to_vec(),
            });
        }
    }

    /// Compute the regularized analytic center of the accumulated preference polytope inside the
    /// feasible feature bounding box, returned as an [`AcousticFingerprint`] query target.
    pub fn analytic_center(&self) -> Option<AcousticFingerprint> {
        let anchor = self.anchor.as_ref()?;
        if anchor.len() != FEATURE_DIM {
            return None;
        }
        let mut x = [0.0f64; FEATURE_DIM];
        x.copy_from_slice(anchor);
        if self.constraints.is_empty() {
            return Some(AcousticFingerprint::from_feature_vec(&x));
        }

        // Feature bounding box matching AcousticFingerprint::to_feature_vec ranges.
        let mut lo = [0.0f64; FEATURE_DIM];
        let mut hi = [4.0f64; FEATURE_DIM];
        hi[ERB_BANDS..(ERB_BANDS + MOD_SCATTER_DIMS)].fill(5.0);
        let base = ERB_BANDS + MOD_SCATTER_DIMS;
        hi[base] = 1.6;
        hi[base + 1] = 1.4;
        hi[base + 2] = 2.0;
        hi[base + 3] = 1.4;
        hi[base + 4] = 1.2;
        hi[base + 5] = 1.6;
        hi[base + 6] = 1.5;
        lo[0] = 0.0;

        // Precompute normalized half-space normals a_i^T x <= b_i.
        let mut cuts: Vec<([f64; FEATURE_DIM], f64)> = Vec::with_capacity(self.constraints.len());
        for c in &self.constraints {
            if c.winner.len() != FEATURE_DIM || c.rejected.len() != FEATURE_DIM {
                continue;
            }
            let mut a = [0.0f64; FEATURE_DIM];
            let mut norm_sq = 0.0;
            let mut w_sq = 0.0;
            let mut r_sq = 0.0;
            for k in 0..FEATURE_DIM {
                let d = c.rejected[k] - c.winner[k];
                a[k] = d;
                norm_sq += d * d;
                w_sq += c.winner[k] * c.winner[k];
                r_sq += c.rejected[k] * c.rejected[k];
            }
            let norm = norm_sq.sqrt();
            if norm > 1e-9 {
                let inv = 1.0 / norm;
                for v in &mut a {
                    *v *= inv;
                }
                let b = 0.5 * (r_sq - w_sq) * inv;
                cuts.push((a, b));
            }
        }
        if cuts.is_empty() {
            return Some(AcousticFingerprint::from_feature_vec(&x));
        }

        // Smooth soft-barrier objective:
        //   F(x) = sum_i phi_delta(b_i - a_i^T x) + 0.35 * ||x - anchor||^2
        // where phi_delta(s) = -ln(s + delta) for s > 0, smooth quadratic penalty for violated cuts.
        let delta = 0.15f64;
        let reg = 0.35f64;
        for iter in 0..32 {
            let mut grad = [0.0f64; FEATURE_DIM];
            let mut hess_diag = [reg * 2.0; FEATURE_DIM];
            for k in 0..FEATURE_DIM {
                grad[k] = 2.0 * reg * (x[k] - anchor[k]);
            }
            for (a, b) in &cuts {
                let mut dot = 0.0;
                for k in 0..FEATURE_DIM {
                    dot += a[k] * x[k];
                }
                let slack = *b - dot;
                let (d1, d2) = if slack >= 0.0 {
                    let denom = slack + delta;
                    (1.0 / denom, 1.0 / (denom * denom))
                } else {
                    // Soft-margin continuation so conflicting user rounds remain strictly well-posed.
                    let slope = 1.0 / delta - slack / (delta * delta);
                    (slope, 1.0 / (delta * delta))
                };
                for k in 0..FEATURE_DIM {
                    grad[k] += d1 * a[k];
                    hess_diag[k] += d2 * a[k] * a[k];
                }
            }
            let step_scale = 0.65 / (1.0 + 0.04 * iter as f64);
            let mut max_step = 0.0f64;
            for k in 0..FEATURE_DIM {
                let dx = (grad[k] / hess_diag[k].max(1e-6)).clamp(-0.5, 0.5);
                let next = (x[k] - step_scale * dx).clamp(lo[k], hi[k]);
                max_step = max_step.max((next - x[k]).abs());
                x[k] = next;
            }
            if max_step < 1e-4 {
                break;
            }
        }

        Some(AcousticFingerprint::from_feature_vec(&x))
    }
}

/// Persistent ACCPM cutting-plane refinement: adds the new `(winner_id, rejected_ids)` half-spaces
/// to `polytope` and returns its updated analytic-center acoustic query target.
pub fn refine_query_cutting_plane(
    polytope: &mut PreferencePolytope,
    entries: &[SoundAtlasEntry],
    winner_id: &str,
    rejected_ids: &[String],
) -> Option<AcousticFingerprint> {
    let winner = entries.iter().find(|e| e.id == winner_id)?;
    let w_vec = winner.fingerprint.to_feature_vec();
    let rej_vecs: Vec<[f64; FEATURE_DIM]> = rejected_ids
        .iter()
        .filter(|rid| rid.as_str() != winner_id)
        .filter_map(|rid| entries.iter().find(|e| e.id == *rid))
        .map(|e| e.fingerprint.to_feature_vec())
        .collect();
    polytope.add_choice(&w_vec, &rej_vecs);
    polytope.analytic_center()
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
// Pure-Rust Linear Algebra & Probe Primitives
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
    use crate::plugin::{
        AnalogPolySynth, FeltPiano, PluginDescriptor, PluginFormat, PluginKind, PluginMidiEvent,
        PluginParamInfo, TapeChannelFx, VintageSubBass,
    };

    #[test]
    fn sloppy_models_extracts_stiff_primary_knobs_from_64_param_synth() {
        let mut synth = AnalogPolySynth::new();
        let basis = extract_stiff_macros(&mut synth, 6, 0.08);
        assert_eq!(basis.total_params, 64);
        assert!(basis.axes.len() >= 3);
        // Hierarchical group testing must require far fewer evaluations than naive D+1=65!
        assert!(
            basis.probe_evals <= 25,
            "group testing should prune sloppy banks in <= 25 evals, used {}",
            basis.probe_evals
        );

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
    fn sparse_group_testing_scales_sublinearly_on_512_param_synth() {
        struct HugeSynth {
            desc: PluginDescriptor,
            params: Vec<f32>,
            phase: f64,
        }
        impl HugeSynth {
            fn new() -> Self {
                let mut params = Vec::with_capacity(512);
                for i in 0..512 {
                    params.push(PluginParamInfo {
                        id: i as u32,
                        name: format!("p_{i:03}"),
                        default: 0.5,
                        min: 0.0,
                        max: 1.0,
                        discrete_steps: if i == 511 { 4 } else { 0 },
                        group_id: (i / 8) as u32,
                        module: format!("Bank{:02}", i / 8),
                    });
                }
                Self {
                    desc: PluginDescriptor {
                        id: "test.huge_512".to_owned(),
                        name: "Huge 512".to_owned(),
                        vendor: "Test".to_owned(),
                        format: PluginFormat::Builtin,
                        kind: PluginKind::Instrument,
                        path: None,
                        tags: Vec::new(),
                        params,
                        remote_pages: Vec::new(),
                    },
                    params: vec![0.5; 512],
                    phase: 0.0,
                }
            }
        }
        impl PluginInstance for HugeSynth {
            fn descriptor(&self) -> &PluginDescriptor {
                &self.desc
            }
            fn get_param(&self, index: usize) -> f32 {
                self.params.get(index).copied().unwrap_or(0.0)
            }
            fn set_param(&mut self, index: usize, value: f32) {
                if let Some(p) = self.params.get_mut(index) {
                    *p = value.clamp(0.0, 1.0);
                }
            }
            fn reset(&mut self) {
                self.phase = 0.0;
            }
            fn get_state_chunk(&self) -> Vec<u8> {
                Vec::new()
            }
            fn set_state_chunk(&mut self, _chunk: &[u8]) -> Result<(), String> {
                Ok(())
            }
            fn process(&mut self, _events: &[PluginMidiEvent], audio_inout: &mut [f32]) {
                // Only params 42 and 217 actually affect sound (true sparsity s = 2 in D = 512).
                let freq = 180.0 + 1800.0 * f64::from(self.params[42]);
                let width = f64::from(self.params[217]);
                let frames = audio_inout.len() / CHANNELS;
                let step = TAU * freq / f64::from(RATE);
                for s in 0..frames {
                    self.phase += step;
                    let base = (self.phase.sin() * 0.4) as f32;
                    let side = ((self.phase * 2.0).sin() * 0.25 * width) as f32;
                    audio_inout[s * 2] = base + side;
                    audio_inout[s * 2 + 1] = base - side;
                }
            }
        }

        let mut huge = HugeSynth::new();
        let basis = extract_stiff_macros(&mut huge, 4, 0.1);
        // Discrete gate 511 must be stratified cleanly.
        assert_eq!(basis.discrete_gates.len(), 1);
        assert_eq!(basis.discrete_gates[0].param_index, 511);
        // Must take dramatically fewer probes than 512!
        assert!(
            basis.probe_evals < 65,
            "hierarchical group testing on 512 params must use < 65 evals (8x+ faster), got {}",
            basis.probe_evals
        );
        // Recovered stiff directions must concentrate energy on true active params 42 and 217.
        let top_energy: f64 = basis
            .axes
            .iter()
            .take(2)
            .map(|ax| f64::from(ax.weights[42]).powi(2) + f64::from(ax.weights[217]).powi(2))
            .sum();
        assert!(
            top_energy > 1.7,
            "must recover both true active params 42 & 217 out of 512, got energy={top_energy}"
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
        assert!(
            warm.comp_release_ms > 1.0,
            "compression probe must report positive release time, got {}",
            warm.comp_release_ms
        );
    }

    #[test]
    fn time_varying_lfo_fx_probe_detects_tremolo_rate_and_depth() {
        struct TremoloFx {
            desc: PluginDescriptor,
            phase: f64,
        }
        impl PluginInstance for TremoloFx {
            fn descriptor(&self) -> &PluginDescriptor {
                &self.desc
            }
            fn get_param(&self, _: usize) -> f32 {
                0.0
            }
            fn set_param(&mut self, _: usize, _: f32) {}
            fn reset(&mut self) {
                self.phase = 0.0;
            }
            fn get_state_chunk(&self) -> Vec<u8> {
                Vec::new()
            }
            fn set_state_chunk(&mut self, _: &[u8]) -> Result<(), String> {
                Ok(())
            }
            fn process(&mut self, _: &[PluginMidiEvent], audio_inout: &mut [f32]) {
                let step = TAU * 5.0 / f64::from(RATE); // 5 Hz LFO
                for pair in audio_inout.as_chunks_mut::<2>().0 {
                    let mod_g = (1.0 + 0.55 * self.phase.sin()) as f32;
                    pair[0] *= mod_g;
                    pair[1] *= mod_g;
                    self.phase += step;
                }
            }
        }
        let mut trem = TremoloFx {
            desc: PluginDescriptor {
                id: "test.tremolo".to_owned(),
                name: "Tremolo".to_owned(),
                vendor: "Test".to_owned(),
                format: PluginFormat::Builtin,
                kind: PluginKind::Effect,
                path: None,
                tags: Vec::new(),
                params: Vec::new(),
                remote_pages: Vec::new(),
            },
            phase: 0.0,
        };
        let card = probe_fx_operator(&mut trem);
        assert!(
            (card.lfo_mod_rate_hz - 5.0).abs() < 1.2 && card.lfo_mod_depth > 0.25,
            "LFO detector must measure ~5 Hz modulation, got rate={:.2} Hz depth={:.2}",
            card.lfo_mod_rate_hz,
            card.lfo_mod_depth
        );
    }

    #[test]
    fn wasserstein_erb_metric_is_monotone_in_spectral_shift_and_accpm_tracks_multi_round_cuts() {
        let mut b0 = vec![0.0; ERB_BANDS];
        b0[3] = 1.0;
        let mut b1 = vec![0.0; ERB_BANDS];
        b1[5] = 1.0;
        let mut b2 = vec![0.0; ERB_BANDS];
        b2[15] = 1.0;
        assert!(
            erb_w1_slices(&b0, &b1) < erb_w1_slices(&b0, &b2),
            "1D Wasserstein W1 must strictly reflect spectral distance across bands"
        );
        // Verify triangle inequality: W1(b0, b2) <= W1(b0, b1) + W1(b1, b2) + eps.
        assert!(
            erb_w1_slices(&b0, &b2) <= erb_w1_slices(&b0, &b1) + erb_w1_slices(&b1, &b2) + 1e-12
        );

        // Multi-round ACCPM PreferencePolytope stays closer to chosen winners than rejected cuts.
        let mk = |id: &str, band: usize, bright: f64| -> SoundAtlasEntry {
            let mut erb = vec![0.0; ERB_BANDS];
            erb[band] = 1.0;
            SoundAtlasEntry {
                id: id.to_owned(),
                name: id.to_owned(),
                source_kind: "test".to_owned(),
                tags: Vec::new(),
                fingerprint: AcousticFingerprint {
                    erb_spectrum: erb,
                    mod_scattering: vec![0.0; MOD_SCATTER_DIMS],
                    brightness: bright,
                    attack_sharpness: 0.5,
                    decay_sec: 0.5,
                    roughness: 0.2,
                    stereo_width: 0.5,
                    low_end: if band < 5 { 1.0 } else { 0.0 },
                    rms_db: -18.0,
                },
            }
        };
        let entries = vec![
            mk("dark", 2, 0.1),
            mk("warm_mid", 8, 0.45),
            mk("harsh_hi", 20, 0.95),
        ];
        let mut poly = PreferencePolytope::default();
        let c1 = refine_query_cutting_plane(
            &mut poly,
            &entries,
            "warm_mid",
            &["harsh_hi".to_owned(), "dark".to_owned()],
        )
        .expect("ACCPM round 1");
        assert!(
            c1.timbral_distance(&entries[1].fingerprint)
                < c1.timbral_distance(&entries[2].fingerprint)
        );
        assert!(
            c1.timbral_distance(&entries[1].fingerprint)
                < c1.timbral_distance(&entries[0].fingerprint)
        );
        assert_eq!(poly.constraints.len(), 2);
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
            ..MidiClip::default()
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
            ..MidiClip::default()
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
