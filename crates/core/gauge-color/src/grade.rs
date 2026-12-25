//! The signal Lumetri-style colour correction operates on.
//!
//! Whites and blacks, highlights and shadows, contrast, curves, wheels and keys are all defined
//! over a perceptual 0 (black) … 1 (white) signal rather than over linear light. For a Rec. 709
//! sequence that signal is the sRGB-encoded value and 1 is SDR white.
//!
//! For a Rec. 2100 sequence the signal is the working space's own HDR encoding, rescaled so that
//! 1 is the grade's *HDR White* in cd/m² (Basic Correction ▸ HDR White; the curves use their own
//! HDR Range). Sliders and curves then cover black … HDR White just as they cover black … white
//! in SDR, and anything brighter than HDR White, such as speculars, becomes a value above 1 that
//! is carried through rather than clipped:
//!
//! - **PQ** (SMPTE ST 2084): `PQ⁻¹(nits / 10000)` divided by `PQ⁻¹(white / 10000)`.
//! - **HLG** (ITU-R BT.2100): undo the OOTF of a display whose peak is `white`, with system gamma
//!   1.2 + 0.42·log10(white / 1000) (BT.2100 note 5f), then apply the HLG OETF. On a
//!   1000 cd/m² display BT.2408's 203 cd/m² reference white comes out at 0.75.
//!
//! Linear values are working units: 1.0 is [`crate::REFERENCE_WHITE_NITS`] in an HDR working
//! space, as everywhere in [`crate::transform`].

use crate::spaces::{Gamut, WorkingSpace};
use crate::{
    hlg_inverse_oetf, hlg_oetf, linear_to_srgb, pq_eotf, pq_inverse_eotf, srgb_to_linear,
    REFERENCE_WHITE_NITS,
};

/// The signal a grading operation works on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GradeSpace {
    /// sRGB-encoded display values, clamped to 0…1 on the way back (the classic SDR behaviour).
    Sdr,
    /// PQ signal normalised to `white` cd/m².
    Pq { white: f32, norm: f32 },
    /// HLG signal of a display with peak `white` cd/m² (`gamma` = its system gamma).
    Hlg { white: f32, gamma: f32 },
}

/// Working units → cd/m².
const NITS_PER_UNIT: f32 = REFERENCE_WHITE_NITS as f32;
/// The absolute scale of PQ.
const PQ_FULL_SCALE_NITS: f32 = 10_000.0;
/// Graded HLG signals are kept up to this (about 28× the display peak).
const HLG_SIGNAL_CEILING: f32 = 1.5;

impl GradeSpace {
    /// The grading space of a working space, with HDR White `white_nits` (ignored for SDR).
    pub fn new(working: WorkingSpace, white_nits: f32) -> Self {
        let white = white_nits.clamp(100.0, PQ_FULL_SCALE_NITS);
        if working == WorkingSpace::Rec2100Pq {
            let norm = pq_inverse_eotf(white / PQ_FULL_SCALE_NITS);
            Self::Pq { white, norm }
        } else if working == WorkingSpace::Rec2100Hlg {
            let gamma = 1.2 + 0.42 * (white / 1000.0).log10();
            Self::Hlg { white, gamma }
        } else {
            Self::Sdr
        }
    }

    /// Whether the signal is an HDR one.
    pub fn is_hdr(&self) -> bool {
        *self != Self::Sdr
    }

    #[cfg(test)]
    /// HDR White in cd/m² (None for SDR).
    pub fn white_nits(&self) -> Option<f32> {
        match self {
            Self::Pq { white, .. } => Some(*white),
            Self::Hlg { white, .. } => Some(*white),
            Self::Sdr => None,
        }
    }

    /// Working linear → grading signal (1 = white; HDR values above HDR White are > 1).
    #[inline]
    pub fn encode(&self, linear: [f32; 3]) -> [f32; 3] {
        match *self {
            Self::Sdr => linear.map(|v| linear_to_srgb(v.max(0.0))),
            Self::Pq { norm, .. } => linear.map(|v| pq_signal(v, norm)),
            Self::Hlg { white, gamma } => hlg_signal(linear, white, gamma),
        }
    }

    /// Grading signal → working linear. SDR clamps to 0…1 (white); HDR keeps values above HDR
    /// White up to 10 000 cd/m² (PQ) or the HLG signal's range.
    #[inline]
    pub fn decode(&self, signal: [f32; 3]) -> [f32; 3] {
        match *self {
            Self::Sdr => signal.map(|s| srgb_to_linear(s.clamp(0.0, 1.0))),
            Self::Pq { norm, .. } => signal.map(|s| pq_linear(s, norm)),
            Self::Hlg { white, gamma } => hlg_linear(signal, white, gamma),
        }
    }

    #[cfg(test)]
    /// The signal of a grey of `nits` cd/m² (HDR) — what a nit-scaled slider position means.
    pub fn signal_of_nits(&self, nits: f32) -> f32 {
        let grey = nits / NITS_PER_UNIT;
        let [_, green, _] = self.encode([grey; 3]);
        green
    }

    #[cfg(test)]
    /// The cd/m² of a grey of signal `s` (HDR).
    pub fn nits_of_signal(&self, s: f32) -> f32 {
        let [_, green, _] = self.decode([s; 3]);
        green * NITS_PER_UNIT
    }
}

/// One channel, working linear → PQ signal relative to the HDR White's PQ value `norm`.
fn pq_signal(linear: f32, norm: f32) -> f32 {
    let relative = linear.max(0.0) * NITS_PER_UNIT / PQ_FULL_SCALE_NITS;
    pq_inverse_eotf(relative.min(1.0)) / norm
}

/// The inverse of [`pq_signal`].
fn pq_linear(signal: f32, norm: f32) -> f32 {
    let absolute = (signal * norm).clamp(0.0, 1.0);
    pq_eotf(absolute) * PQ_FULL_SCALE_NITS / NITS_PER_UNIT
}

/// Working linear → HLG signal for a display with peak `white`: light relative to the peak,
/// the inverse OOTF to scene light, then the OETF.
fn hlg_signal(linear: [f32; 3], white: f32, gamma: f32) -> [f32; 3] {
    let display = linear.map(|v| v.max(0.0) * NITS_PER_UNIT / white);
    let luminance = bt2020_luminance(display);
    if luminance <= 0.0 {
        return [0.0; 3];
    }
    let gain = luminance.powf((1.0 - gamma) / gamma);
    display.map(|d| hlg_oetf(d * gain))
}

/// The inverse of [`hlg_signal`]. Signals past 1 (brighter than the display peak) are kept up to
/// [`HLG_SIGNAL_CEILING`].
fn hlg_linear(signal: [f32; 3], white: f32, gamma: f32) -> [f32; 3] {
    let scene = signal.map(|s| hlg_inverse_oetf(s.clamp(0.0, HLG_SIGNAL_CEILING)));
    let luminance = bt2020_luminance(scene);
    if luminance <= 0.0 {
        return [0.0; 3];
    }
    let gain = luminance.powf(gamma - 1.0);
    scene.map(|e| e * gain * white / NITS_PER_UNIT)
}

/// BT.2020 luminance of linear RGB, in single precision.
fn bt2020_luminance(rgb: [f32; 3]) -> f32 {
    let w = Gamut::Bt2020.luma().map(|v| v as f32);
    w[0] * rgb[0] + w[1] * rgb[1] + w[2] * rgb[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(got: f32, want: f32, tolerance: f32) -> bool {
        (got - want).abs() < tolerance
    }

    #[test]
    fn pq_known_nit_values() {
        // With HDR White at 10 000 the signal is plain PQ: BT.2408 puts 203 cd/m² near 58 % and
        // 1000 cd/m² near 75.2 %.
        let plain = GradeSpace::new(WorkingSpace::Rec2100Pq, 10_000.0);
        for (nits, signal) in [(203.0, 0.5807), (1000.0, 0.7518), (100.0, 0.5081)] {
            assert!(near(plain.signal_of_nits(nits), signal, 1e-3));
        }
        // With HDR White at 1000, 1000 cd/m² is 1 and reference white is 0.5807 / 0.7518.
        let grade = GradeSpace::new(WorkingSpace::Rec2100Pq, 1000.0);
        assert!(near(grade.signal_of_nits(1000.0), 1.0, 1e-4));
        assert!(near(grade.signal_of_nits(203.0), 0.5807 / 0.7518, 1e-3));
        // brighter than HDR White: above 1, unclipped, and back to 4000 cd/m²
        let bright = grade.signal_of_nits(4000.0);
        assert!(bright > 1.1);
        assert!(near(grade.nits_of_signal(bright), 4000.0, 4.0));
        let samples = [
            0.05f32, 1.0, 26.0, 100.0, 203.0, 600.0, 1000.0, 2500.0, 10_000.0,
        ];
        for nits in samples {
            let grey = [nits / REFERENCE_WHITE_NITS as f32; 3];
            let [again, _, _] = grade.decode(grade.encode(grey));
            let again = again * REFERENCE_WHITE_NITS as f32;
            assert!(
                (again - nits).abs() <= nits * 2e-3 + 1e-3,
                "{nits} → {again}"
            );
        }
    }

    #[test]
    fn hlg_known_nit_values() {
        // On a 1000 cd/m² HLG display reference white is 75 % (BT.2408) and the peak 100 %.
        let grade = GradeSpace::new(WorkingSpace::Rec2100Hlg, 1000.0);
        let reference = grade.signal_of_nits(203.0);
        assert!(near(reference, 0.75, 2e-3), "{reference}");
        assert!(near(grade.signal_of_nits(1000.0), 1.0, 1e-3));
        // the 18 % grey card, about 26 cd/m² there (BT.2408 table), sits near 38 %
        let card = grade.signal_of_nits(26.0);
        assert!(near(card, 0.38, 0.01), "{card}");
        // a coloured round trip, since the inverse OOTF depends on luminance
        let colour = [2.0f32, 0.5, 0.25];
        let again = grade.decode(grade.encode(colour));
        let close = colour
            .iter()
            .zip(again)
            .all(|(want, got)| (want - got).abs() < 1e-3 * want.max(1.0));
        assert!(close, "{again:?}");
        // BT.2100 raises system gamma for brighter displays: 1.2 + 0.42 log10(Lw / 1000)
        match GradeSpace::new(WorkingSpace::Rec2100Hlg, 2000.0) {
            GradeSpace::Hlg { gamma, .. } => {
                assert!((gamma - 1.2 - 0.42 * 2f32.log10()).abs() < 1e-5)
            }
            other => panic!("{other:?}"),
        }
    }
}
