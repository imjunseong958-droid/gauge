//! Cohesive natural-parameter epistemic field view (`Field<D>`) shared by UV-atlas
//! [`super::ProjectionResult`] and UV-free [`super::VdtmResult`].
//!
//! Unifies the exponential-family natural parameters $(\eta = \Lambda \mu, \Lambda)$ together with
//! multi-view residual RMS, observation multiplicity, continuous epistemic trust `trust_u8`,
//! active mesh support count, and optional 2×2 pullback metric tensor `anisotropy` under one
//! zero-copy view type.

use serde::{Deserialize, Serialize};

/// Aggregated epistemic coverage and quality summary over observed samples of an
/// [`EpistemicFieldView`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EpistemicFieldStats {
    /// Total valid samples covered by the field view (`<= width * height`).
    pub total_samples: usize,
    /// Active mesh-domain samples (`total_mesh_texels` for UV atlas, `mesh_pixels` for VDTM).
    pub support_samples: usize,
    /// Number of samples with `observation_count > 0 && precision > 0 && precision.is_finite()`.
    pub observed_samples: usize,
    /// Observed fraction `observed_samples / support_samples` in `[0, 1]` (matching
    /// `ProjectionResult::observed_ratio` and `VdtmResult::observed_ratio`).
    pub observed_ratio: f64,
    /// Mean natural-parameter precision $\bar{\Lambda}$ across observed samples.
    pub mean_precision: f64,
    /// Mean multi-view RMS residual across observed samples with finite non-negative residual.
    pub mean_residual: f64,
    /// Maximum multi-view RMS residual across observed samples with finite non-negative residual.
    pub max_residual: f64,
    /// Mean normalized continuous epistemic trust in `[0, 1]` across observed samples.
    pub mean_trust: f64,
}

/// Zero-copy natural-parameter view over any calibrated camera-projected radiance field
/// (UV-atlas [`super::ProjectionResult`] or novel-view [`super::VdtmResult`]).
#[derive(Clone, Copy, Debug)]
pub struct EpistemicFieldView<'a> {
    pub width: u32,
    pub height: u32,
    /// Active mesh-domain sample count (`total_mesh_texels` for UV atlas, `mesh_pixels` for VDTM).
    pub support_samples: usize,
    /// Observed linear-light RGB mean $\mu \in \mathbb{R}_{\ge 0}^3$ (`[0, 0, 0]` where unobserved).
    pub linear_rgb: &'a [[f32; 3]],
    /// Display-encoded sRGB `u8` (`width * height * 3`; `[0, 0, 0]` where unobserved).
    pub rgb_u8: &'a [u8],
    /// Natural-parameter precision $\Lambda = \sum w_{\mathrm{eff},t}$ (`0.0` iff unobserved).
    pub precision: &'a [f32],
    /// Multi-view RMS RGB disagreement (`0.0` for $\le 1$ view).
    pub residual: &'a [f32],
    /// Number of unoccluded mask-valid observations per sample.
    pub observation_count: &'a [u16],
    /// Calibrated continuous epistemic trust (`0` strictly iff unobserved, `1..=255` where observed).
    pub trust_u8: &'a [u8],
    /// Optional symmetric 2×2 pullback metric `[g_uu, g_uv, g_vv]` (UV-atlas projection).
    pub anisotropy: Option<&'a [[f32; 3]]>,
}

/// Canonical `(mean_precision, mean_residual, max_residual)` reduction directly over parallel
/// `(precision, residual, observation_count)` slices (preserving exact legacy parity for both
/// `ProjectionResult::summary_stats` and `VdtmResult::summary_stats`).
pub(super) fn summary_stats_raw(
    precision: &[f32],
    residual: &[f32],
    observation_count: &[u16],
    require_valid_residual: bool,
) -> (f64, f64, f64) {
    let mut prec_sum = 0.0f64;
    let mut resid_sum = 0.0f64;
    let mut resid_max = 0.0f64;
    let mut prec_count = 0usize;
    let mut resid_count = 0usize;
    for ((&p, &r), &cnt) in precision.iter().zip(residual).zip(observation_count) {
        if cnt > 0 && p.is_finite() && p > 0.0 {
            let r_ok = r.is_finite() && r >= 0.0;
            if require_valid_residual && !r_ok {
                continue;
            }
            prec_sum += f64::from(p);
            prec_count += 1;
            if r_ok {
                let rf = f64::from(r);
                resid_sum += rf;
                resid_max = resid_max.max(rf);
                resid_count += 1;
            }
        }
    }
    if prec_count == 0 {
        (0.0, 0.0, 0.0)
    } else {
        let mean_prec = prec_sum / prec_count as f64;
        let mean_resid = if resid_count > 0 {
            resid_sum / resid_count as f64
        } else {
            0.0
        };
        (mean_prec, mean_resid, resid_max)
    }
}

impl<'a> EpistemicFieldView<'a> {
    /// Total valid sample count bounded by `width * height` and every parallel slice (`precision`,
    /// `residual`, `observation_count`, `trust_u8`, `linear_rgb`, `rgb_u8 / 3`, and optional
    /// `anisotropy`) so indexing `0..self.len()` is always panic-free.
    #[inline]
    pub fn len(&self) -> usize {
        let grid_cap = (self.width as usize).saturating_mul(self.height as usize);
        let base = grid_cap
            .min(self.precision.len())
            .min(self.residual.len())
            .min(self.observation_count.len())
            .min(self.trust_u8.len())
            .min(self.linear_rgb.len())
            .min(self.rgb_u8.len() / 3);
        match self.anisotropy {
            Some(aniso) => base.min(aniso.len()),
            None => base,
        }
    }

    /// Whether the field holds zero valid samples.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether sample `idx` has at least one finite positive-precision observation.
    #[inline]
    pub fn is_observed(&self, idx: usize) -> bool {
        idx < self.len()
            && self.observation_count[idx] > 0
            && self.precision[idx].is_finite()
            && self.precision[idx] > 0.0
    }

    /// Return the observed finite non-negative linear-light RGB mean $\mu_i$, or `None` when
    /// unobserved, non-finite, or negative.
    #[inline]
    pub fn mean_rgb_linear(&self, idx: usize) -> Option<[f32; 3]> {
        if !self.is_observed(idx) {
            return None;
        }
        let mu = self.linear_rgb[idx];
        (mu[0].is_finite()
            && mu[1].is_finite()
            && mu[2].is_finite()
            && mu[0] >= 0.0
            && mu[1] >= 0.0
            && mu[2] >= 0.0)
            .then_some(mu)
    }

    /// Return the exponential-family natural parameter $\eta_i = \Lambda_i \mu_i$ in `f32`, or
    /// `None` when unobserved, non-finite, negative, or overflowing `f32`.
    #[inline]
    pub fn natural_eta(&self, idx: usize) -> Option<[f32; 3]> {
        let mu = self.mean_rgb_linear(idx)?;
        let lam = f64::from(self.precision[idx]);
        let eta = [
            (lam * f64::from(mu[0])) as f32,
            (lam * f64::from(mu[1])) as f32,
            (lam * f64::from(mu[2])) as f32,
        ];
        eta.iter().all(|v| v.is_finite()).then_some(eta)
    }

    /// Compute aggregated epistemic statistics strictly over observed samples.
    pub fn stats(&self) -> EpistemicFieldStats {
        let total = self.len();
        let mut prec_sum = 0.0f64;
        let mut resid_sum = 0.0f64;
        let mut resid_max = 0.0f64;
        let mut trust_sum = 0u64;
        let mut obs_count = 0usize;
        let mut resid_count = 0usize;

        for idx in 0..total {
            let cnt = self.observation_count[idx];
            let p = self.precision[idx];
            if cnt > 0 && p.is_finite() && p > 0.0 {
                prec_sum += f64::from(p);
                trust_sum += u64::from(self.trust_u8[idx]);
                obs_count += 1;
                let r = self.residual[idx];
                if r.is_finite() && r >= 0.0 {
                    let rf = f64::from(r);
                    resid_sum += rf;
                    resid_max = resid_max.max(rf);
                    resid_count += 1;
                }
            }
        }

        let support = self.support_samples.min(total);
        if obs_count == 0 {
            EpistemicFieldStats {
                total_samples: total,
                support_samples: support,
                ..EpistemicFieldStats::default()
            }
        } else {
            let observed_ratio = if support > 0 {
                (obs_count as f64 / support as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
            EpistemicFieldStats {
                total_samples: total,
                support_samples: support,
                observed_samples: obs_count,
                observed_ratio,
                mean_precision: prec_sum / obs_count as f64,
                mean_residual: if resid_count > 0 {
                    resid_sum / resid_count as f64
                } else {
                    0.0
                },
                max_residual: resid_max,
                mean_trust: trust_sum as f64 / (obs_count as f64 * 255.0),
            }
        }
    }

    /// Return `(mean_precision, mean_residual, max_residual)` strictly over observed samples.
    #[inline]
    pub fn summary_stats(&self) -> (f64, f64, f64) {
        let s = self.stats();
        (s.mean_precision, s.mean_residual, s.max_residual)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epistemic_field_view_natural_parameters_support_ratio_and_guards() {
        let linear_rgb = [
            [0.0, 0.0, 0.0],
            [0.5, 0.25, 0.125],
            [1.0, 0.0, 0.5],
            [f32::NAN, 0.1, 0.2],
            [2.0, 0.0, 0.0],
        ];
        let rgb_u8 = vec![0u8; 5 * 3];
        let precision = [0.0f32, 2.0, 4.0, 1.0, f32::MAX];
        let residual = [0.99f32, 0.05, 0.15, -0.5, f32::NAN];
        let observation_count = [0u16, 1, 3, 2, 1];
        let trust_u8 = [0u8, 128, 255, 100, 200];

        // 2x2 grid caps len() at 4 even though slices have 5 elements; support_samples = 3.
        let view = EpistemicFieldView {
            width: 2,
            height: 2,
            support_samples: 3,
            linear_rgb: &linear_rgb,
            rgb_u8: &rgb_u8,
            precision: &precision,
            residual: &residual,
            observation_count: &observation_count,
            trust_u8: &trust_u8,
            anisotropy: None,
        };

        assert_eq!(view.len(), 4);
        assert!(!view.is_observed(0));
        assert!(view.is_observed(1));
        assert!(view.is_observed(2));
        assert!(!view.is_observed(4)); // beyond width * height
        assert_eq!(view.mean_rgb_linear(0), None);
        assert_eq!(view.natural_eta(0), None);
        assert_eq!(view.natural_eta(1), Some([1.0, 0.5, 0.25]));
        assert_eq!(view.natural_eta(2), Some([4.0, 0.0, 2.0]));
        // Non-finite linear_rgb rejected safely.
        assert_eq!(view.mean_rgb_linear(3), None);
        assert_eq!(view.natural_eta(3), None);

        let st = view.stats();
        assert_eq!(st.total_samples, 4);
        assert_eq!(st.support_samples, 3);
        assert_eq!(st.observed_samples, 3);
        assert!((st.observed_ratio - 1.0).abs() < 1e-12);
        assert!((st.mean_precision - (2.0 + 4.0 + 1.0) / 3.0).abs() < 1e-6);
        // Residual at idx 3 is negative (-0.5) so excluded from mean/max residual.
        assert!((st.mean_residual - 0.10).abs() < 1e-6);
        assert!((st.max_residual - 0.15).abs() < 1e-6);

        // Overflowing f32 product (`f32::MAX * 2.0`) returns None instead of Some([Inf, ...]).
        let full_view = EpistemicFieldView {
            width: 5,
            height: 1,
            support_samples: 5,
            linear_rgb: &linear_rgb,
            rgb_u8: &rgb_u8,
            precision: &precision,
            residual: &residual,
            observation_count: &observation_count,
            trust_u8: &trust_u8,
            anisotropy: None,
        };
        assert_eq!(full_view.natural_eta(4), None);

        // `summary_stats_raw` strict mode (VDTM parity) excludes invalid-residual samples from precision.
        let (mp_proj, _, _) = summary_stats_raw(
            &precision[..4],
            &residual[..4],
            &observation_count[..4],
            false,
        );
        let (mp_vdtm, _, _) = summary_stats_raw(
            &precision[..4],
            &residual[..4],
            &observation_count[..4],
            true,
        );
        assert!((mp_proj - 7.0 / 3.0).abs() < 1e-6);
        assert!((mp_vdtm - 3.0).abs() < 1e-6);
    }
}
