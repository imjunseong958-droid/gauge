//! Perceptual Acoustic Fingerprinting (24-band ERB scalogram + 3-scale temporal modulation
//! scattering + 1D Wasserstein-1 ERB Optimal Transport) and multi-candidate Audio Contact Sheets.
//!
//! Used by Gauge's Post-DAW 5-Atom Sound Physics Engine, Layer-E audio mixer, and physics foley
//! diagnostics so both humans and multimodal agents can measure spectral balance, ERB masking
//! overlap, stereo width, and loudness, or audition up to 8 pure-code sound design variations
//! side-by-side in context over a backing mix in a single stereo WAV.

use crate::{CHANNELS, RATE};
use gauge_geom::fft::Plan;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

/// Number of psychoacoustic ERB / critical-band channels spanning 50 Hz – 18 kHz.
pub const ERB_BANDS: usize = 24;
/// Number of temporal modulation scattering coefficients (8 macro bands × 3 modulation scales).
pub const MOD_SCATTER_DIMS: usize = 24;
/// Total feature vector dimension for timbral distance computations.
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
    /// Flatten into a standardized feature vector $\phi \in \mathbb{R}^{55}$.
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

    /// Closed-form 1D Wasserstein-1 Optimal Transport distance between 24-band ERB spectra.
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
    pub fn timbral_distance(&self, other: &Self) -> f64 {
        let a = self.to_feature_vec();
        let b = other.to_feature_vec();
        let mut sq = 0.0f64;
        for i in 0..FEATURE_DIM {
            let d = a[i] - b[i];
            sq += d * d;
        }
        let w1 = erb_w1_slices(&self.erb_spectrum, &other.erb_spectrum) * 1.5;
        (sq + w1 * w1).sqrt()
    }

    /// Psychoacoustic ERB masking cosine overlap in `[0, 1]` (`0.0` = strictly orthogonal).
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

/// Real-to-complex FFT plan of length $N$ using an internal $N/2$-point complex FFT.
struct RealFftPlan {
    half_plan: Plan,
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
            half_plan: Plan::new(half),
            unpack_twiddles,
        }
    }

    fn forward_real(
        &self,
        x: &[f64],
        z_re: &mut [f64],
        z_im: &mut [f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
    ) {
        let m = self.half_plan.size();
        for k in 0..m {
            z_re[k] = x[2 * k];
            z_im[k] = x[2 * k + 1];
        }
        self.half_plan.execute(z_re, z_im, false);
        out_re[0] = z_re[0] + z_im[0];
        out_im[0] = 0.0;
        for k in 1..m {
            let mk = m - k;
            let zr = z_re[k];
            let zi = z_im[k];
            let zmr = z_re[mk];
            let zmi = -z_im[mk];
            let even_re = 0.5 * (zr + zmr);
            let even_im = 0.5 * (zi + zmi);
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
    mod_plans: [RealFftPlan; 6],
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

    let erb_total: f64 = erb_acc.iter().sum();
    let erb_spectrum: Vec<f64> = if erb_total > 1e-18 {
        erb_acc.iter().map(|&e| e / erb_total).collect()
    } else {
        vec![0.0; ERB_BANDS]
    };
    let low_end: f64 = erb_spectrum.iter().take(5).sum::<f64>().clamp(0.0, 1.0);

    let centroid_hz = if centroid_den > 1e-18 {
        centroid_num / centroid_den
    } else {
        80.0
    };
    let brightness = ((centroid_hz.max(60.0).ln() - 60.0f64.ln())
        / (12_000.0f64.ln() - 60.0f64.ln()))
    .clamp(0.0, 1.0);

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

    let mean_mag = hop_energy.iter().sum::<f64>() / hop_energy.len().max(1) as f64;
    let flux_norm = if mean_mag > 1e-9 {
        (flux_acc / (n_hops.max(1) as f64 * mean_mag * 12.0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let high_share: f64 = erb_spectrum.iter().skip(14).sum();
    let roughness = (0.65 * flux_norm + 0.35 * high_share).clamp(0.0, 1.0);

    let mut mod_scattering = vec![0.0f64; MOD_SCATTER_DIMS];
    let mod_fft_len = n_hops.next_power_of_two().clamp(16, 512);
    let plan_idx = (mod_fft_len.trailing_zeros() - 4) as usize;
    let mod_plan = &ctx.mod_plans[plan_idx];
    let mod_half = mod_fft_len / 2;
    let mod_sr = sr / hop as f64;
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

/// Multi-candidate audition strip ready for single-turn listening by humans or audio agents.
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

/// Stitch up to 8 candidate renders into ONE 48 kHz stereo Audio Contact Sheet with crisp
/// slot cue tones and exact timestamp metadata (dry or in-context over `backing_mix`).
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_stereo(freq_hz: f64, dur_sec: f64) -> Vec<f32> {
        let frames = (dur_sec * f64::from(RATE)).round() as usize;
        let mut buf = Vec::with_capacity(frames * CHANNELS);
        for i in 0..frames {
            let v = (0.5 * (TAU * freq_hz * i as f64 / f64::from(RATE)).sin()) as f32;
            buf.push(v);
            buf.push(v);
        }
        buf
    }

    #[test]
    fn erb_wasserstein_and_contact_sheet_work_end_to_end() {
        let low = sine_stereo(120.0, 0.6);
        let mid = sine_stereo(900.0, 0.6);
        let high = sine_stereo(5_500.0, 0.6);

        let fp_low = extract_fingerprint(&low);
        let fp_mid = extract_fingerprint(&mid);
        let fp_high = extract_fingerprint(&high);

        assert!(fp_low.low_end > fp_high.low_end);
        assert!(fp_high.brightness > fp_low.brightness);
        assert!(
            fp_low.erb_wasserstein_distance(&fp_high) > fp_low.erb_wasserstein_distance(&fp_mid)
        );
        assert!(fp_high.erb_masking_overlap(&fp_low.erb_spectrum) < 0.15);

        let sheet = build_audio_contact_sheet(
            &[
                AuditionCandidate {
                    id: "low".into(),
                    name: "Bass".into(),
                    pcm_stereo_48k: &low,
                },
                AuditionCandidate {
                    id: "high".into(),
                    name: "Bell".into(),
                    pcm_stereo_48k: &high,
                },
            ],
            Some(&low),
            0.5,
            0.1,
        );
        assert!(sheet.in_context);
        assert_eq!(sheet.slots.len(), 2);
        assert!(
            sheet.slots[1].masking_overlap.unwrap() < sheet.slots[0].masking_overlap.unwrap(),
            "High bell must mask low backing bass less than low bass"
        );
    }
}
