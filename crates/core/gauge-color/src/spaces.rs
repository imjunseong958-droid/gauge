//! RGB primaries and the 3×3 matrices that move linear light between them, the source colour
//! spaces a clip can be interpreted as (Interpret Footage ▸ Color Management), and the colour
//! settings of a sequence.
//!
//! Broadcast and camera gamuts share the D65 white point, so going between them is RGB → XYZ →
//! RGB with no white-point adaptation in between. Academy ACES gamuts (`AcesCg` / AP1 and
//! `Aces2065_1` / AP0) use the D60 white point; conversions crossing white points apply Bradford
//! chromatic adaptation (`bradford_adapt`). The RGB → XYZ matrix of a space is its normalised
//! primary matrix, derived from the chromaticities as in SMPTE RP 177.

use serde::{Deserialize, Serialize};

use crate::log::LogCurve;

/// A row-major 3×3 matrix.
pub type Mat3 = [[f64; 3]; 3];

/// CIE 1931 chromaticity of the D65 white point.
pub const D65: [f64; 2] = [0.3127, 0.329];

/// CIE 1931 chromaticity of the Academy ACES D60 white point (SMPTE ST 2065-1 / S-2014-004).
pub const D60: [f64; 2] = [0.32168, 0.33767];

/// The identity [`Mat3`].
pub const IDENTITY: Mat3 = diagonal(1.0);

/// `k` times the identity.
const fn diagonal(k: f64) -> Mat3 {
    [[k, 0.0, 0.0], [0.0, k, 0.0], [0.0, 0.0, k]]
}

/// A set of RGB primaries (D65 for broadcast/camera gamuts; D60 for Academy ACES AP1/AP0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Gamut {
    Bt709,
    Bt2020,
    P3D65,
    /// Sony S-Gamut3.Cine.
    SGamut3Cine,
    /// Sony S-Gamut3.
    SGamut3,
    /// Panasonic V-Gamut.
    VGamut,
    /// Canon Cinema Gamut.
    CinemaGamut,
    /// ARRI Wide Gamut 3.
    Awg3,
    /// ARRI Wide Gamut 4.
    Awg4,
    /// DJI D-Gamut.
    DGamut,
    /// Fujifilm F-Gamut C (F-Log2 C). F-Gamut itself has the BT.2020 primaries.
    FGamutC,
    /// Academy ACEScg working space (AP1 primaries, D60 white point, S-2014-004).
    AcesCg,
    /// Academy ACES2065-1 archival interchange space (AP0 primaries, D60 white point, ST 2065-1).
    Aces2065_1,
}

/// A chromaticity, for laying out the primaries table.
const fn xy(x: f64, y: f64) -> [f64; 2] {
    [x, y]
}

impl Gamut {
    /// Chromaticities of the red, green and blue primaries. Taken from ITU-R BT.709-6 and
    /// BT.2020-2, SMPTE EG 432-1 for P3, Academy S-2014-004 / ST 2065-1 for ACES AP1/AP0, and
    /// for the camera gamuts the vendor documents the crate README lists.
    pub fn primaries(self) -> [[f64; 2]; 3] {
        use Gamut as G;
        //            red                 green               blue
        match self {
            G::Bt709 => [xy(0.64, 0.33), xy(0.30, 0.60), xy(0.15, 0.06)],
            G::Bt2020 => [xy(0.708, 0.292), xy(0.17, 0.797), xy(0.131, 0.046)],
            G::P3D65 => [xy(0.68, 0.32), xy(0.265, 0.69), xy(0.15, 0.06)],
            G::SGamut3Cine => [xy(0.766, 0.275), xy(0.225, 0.8), xy(0.089, -0.087)],
            G::SGamut3 => [xy(0.73, 0.28), xy(0.14, 0.855), xy(0.1, -0.05)],
            G::VGamut => [xy(0.73, 0.28), xy(0.165, 0.84), xy(0.1, -0.03)],
            G::CinemaGamut => [xy(0.74, 0.27), xy(0.17, 1.14), xy(0.08, -0.1)],
            G::Awg3 => [xy(0.684, 0.313), xy(0.221, 0.848), xy(0.0861, -0.102)],
            G::Awg4 => [xy(0.7347, 0.2653), xy(0.1424, 0.8576), xy(0.0991, -0.0308)],
            G::DGamut => [xy(0.71, 0.31), xy(0.21, 0.88), xy(0.09, -0.08)],
            G::FGamutC => [xy(0.7347, 0.2653), xy(0.0263, 0.9737), xy(0.1173, -0.0224)],
            G::AcesCg => [xy(0.713, 0.293), xy(0.165, 0.830), xy(0.128, 0.044)],
            G::Aces2065_1 => [xy(0.7347, 0.2653), xy(0.0, 1.0), xy(0.0001, -0.077)],
        }
    }

    /// CIE 1931 reference white point of this gamut (`D60` for ACES, `D65` otherwise).
    pub const fn white_point(self) -> [f64; 2] {
        match self {
            Self::AcesCg | Self::Aces2065_1 => D60,
            _ => D65,
        }
    }

    /// Linear RGB to CIE XYZ, scaled so that RGB white has Y = 1 at [`Self::white_point`].
    pub fn to_xyz(self) -> Mat3 {
        npm(self.primaries(), self.white_point())
    }

    /// How much each of R, G, B contributes to luminance: the Y row of [`Gamut::to_xyz`].
    pub fn luma(self) -> [f64; 3] {
        let [_, y_row, _] = self.to_xyz();
        y_row
    }
}

/// XYZ of a chromaticity at unit luminance (Y = 1).
fn unit_luminance_xyz([x, y]: [f64; 2]) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// Bradford cone-response matrix (Lindbloom / Academy ACES chromatic adaptation standard).
const BRADFORD: Mat3 = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

/// Bradford XYZ chromatic adaptation matrix moving `src_white` to `dst_white`.
pub fn bradford_adapt(src_white: [f64; 2], dst_white: [f64; 2]) -> Mat3 {
    if src_white == dst_white {
        return IDENTITY;
    }
    let src_cone = mul_vec(&BRADFORD, unit_luminance_xyz(src_white));
    let dst_cone = mul_vec(&BRADFORD, unit_luminance_xyz(dst_white));
    let scale = [
        [dst_cone[0] / src_cone[0], 0.0, 0.0],
        [0.0, dst_cone[1] / src_cone[1], 0.0],
        [0.0, 0.0, dst_cone[2] / src_cone[2]],
    ];
    let inv_b = inverse(&BRADFORD);
    mul(&inv_b, &mul(&scale, &BRADFORD))
}

/// Normalised primary matrix (SMPTE RP 177): the RGB → XYZ matrix whose columns are the three
/// primaries, each scaled so that R = G = B = 1 lands on the white point `white`.
pub fn npm(primaries: [[f64; 2]; 3], white: [f64; 2]) -> Mat3 {
    let [red, green, blue] = primaries.map(unit_luminance_xyz);
    let mut columns: Mat3 = [[0.0; 3]; 3];
    for row in 0..3 {
        columns[row] = [red[row], green[row], blue[row]];
    }
    // how much of each primary it takes to make white
    let gains = mul_vec(&inverse(&columns), unit_luminance_xyz(white));
    columns.map(|row| [row[0] * gains[0], row[1] * gains[1], row[2] * gains[2]])
}

/// The matrix product `lhs · rhs`.
pub fn mul(lhs: &Mat3, rhs: &Mat3) -> Mat3 {
    std::array::from_fn(|row| {
        std::array::from_fn(|col| (0..3).map(|k| lhs[row][k] * rhs[k][col]).sum())
    })
}

/// The matrix-vector product `m · v`.
pub fn mul_vec(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

/// `p·s − q·r`, the determinant of the 2×2 matrix `[[p, q], [r, s]]`.
#[inline]
fn det2(p: f64, q: f64, r: f64, s: f64) -> f64 {
    p * s - q * r
}

/// The inverse of `m` by the adjugate over the determinant (non-finite when `m` is singular).
pub fn inverse(m: &Mat3) -> Mat3 {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    // transposed cofactors
    let adjugate = [
        [det2(e, f, h, i), det2(c, b, i, h), det2(b, c, e, f)],
        [det2(f, d, i, g), det2(a, c, g, i), det2(c, a, f, d)],
        [det2(d, e, g, h), det2(b, a, h, g), det2(a, b, d, e)],
    ];
    let determinant = a * adjugate[0][0] - b * det2(d, f, g, i) + c * adjugate[2][0];
    let reciprocal = 1.0 / determinant;
    adjugate.map(|row| row.map(|v| v * reciprocal))
}

/// Linear RGB in `src` → linear RGB in `dst` (with Bradford chromatic adaptation when white points differ).
pub fn gamut_matrix(src: Gamut, dst: Gamut) -> Mat3 {
    if src == dst {
        return IDENTITY;
    }
    let from_xyz = inverse(&dst.to_xyz());
    let to_xyz = src.to_xyz();
    if src.white_point() == dst.white_point() {
        mul(&from_xyz, &to_xyz)
    } else {
        let adapt = bradford_adapt(src.white_point(), dst.white_point());
        mul(&from_xyz, &mul(&adapt, &to_xyz))
    }
}

/// The matrix in single precision, for per-pixel use.
pub fn to_f32(m: &Mat3) -> [[f32; 3]; 3] {
    m.map(|row| row.map(|v| v as f32))
}

/// `m · c` in single precision.
#[inline]
pub fn apply3(m: &[[f32; 3]; 3], c: [f32; 3]) -> [f32; 3] {
    let dot = |w: [f32; 3]| w[0] * c[0] + w[1] * c[1] + w[2] * c[2];
    [dot(m[0]), dot(m[1]), dot(m[2])]
}

/// How a colour space's signal becomes light.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Curve {
    /// Display-referred SDR (BT.709 / BT.1886 / sRGB) — decoded with the sRGB curve like the rest
    /// of the pipeline; 1.0 = SDR white.
    Sdr,
    Srgb,
    Linear,
    /// SMPTE ST 2084, absolute.
    Pq,
    /// ARIB STD-B67 / BT.2100 HLG (scene light; the OOTF is applied separately).
    Hlg,
    Log(LogCurve),
}

/// Source colour spaces offered by Interpret Footage ▸ Color Management.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColorSpace {
    #[default]
    Rec709,
    Srgb,
    /// Rec. 2020 SDR (BT.2020 primaries, BT.709-style transfer).
    Rec2020,
    /// Display P3 (D65) SDR.
    P3D65,
    /// Rec. 2100 PQ (BT.2020 primaries, ST 2084).
    Rec2100Pq,
    /// Rec. 2100 HLG.
    Rec2100Hlg,
    SLog3SGamut3Cine,
    SLog3SGamut3,
    VLogVGamut,
    CLog2CinemaGamut,
    CLog3CinemaGamut,
    LogC3Awg3,
    LogC4Awg4,
    /// Apple Log (BT.2020 primaries).
    AppleLog,
    DLogDGamut,
    /// Fujifilm F-Log / F-Gamut (BT.2020 primaries).
    FLogFGamut,
    /// Fujifilm F-Log2 / F-Gamut (BT.2020 primaries).
    FLog2FGamut,
    /// Fujifilm F-Log2 C / F-Gamut C.
    FLog2CFGamutC,
    /// Linear light with BT.709 primaries (EXR-style float sources).
    Linear709,
    /// Academy ACEScg linear VFX working space (AP1 primaries, D60 white point).
    AcesCg,
    /// Academy ACES2065-1 linear archival interchange space (AP0 primaries, D60 white point).
    Aces2065_1,
}

/// Everything fixed about one [`ColorSpace`].
struct SpaceRow {
    space: ColorSpace,
    /// Written to commands and project files; must never change.
    id: &'static str,
    /// Shown in the UI.
    label: &'static str,
    gamut: Gamut,
    curve: Curve,
}

const fn row(
    space: ColorSpace,
    id: &'static str,
    label: &'static str,
    gamut: Gamut,
    curve: Curve,
) -> SpaceRow {
    SpaceRow {
        space,
        id,
        label,
        gamut,
        curve,
    }
}

const SPACE_COUNT: usize = 21;

/// One row per colour space, in declaration order (checked when [`ColorSpace::ALL`] is built).
const SPACE_ROWS: [SpaceRow; SPACE_COUNT] = {
    use ColorSpace as S;
    use Curve::Log;
    use Gamut as G;
    use LogCurve as L;
    [
        row(S::Rec709, "rec709", "Rec. 709", G::Bt709, Curve::Sdr),
        row(S::Srgb, "srgb", "sRGB", G::Bt709, Curve::Srgb),
        row(S::Rec2020, "rec2020", "Rec. 2020", G::Bt2020, Curve::Sdr),
        row(S::P3D65, "p3d65", "P3 D65", G::P3D65, Curve::Sdr),
        row(
            S::Rec2100Pq,
            "rec2100-pq",
            "Rec. 2100 PQ",
            G::Bt2020,
            Curve::Pq,
        ),
        row(
            S::Rec2100Hlg,
            "rec2100-hlg",
            "Rec. 2100 HLG",
            G::Bt2020,
            Curve::Hlg,
        ),
        row(
            S::SLog3SGamut3Cine,
            "slog3-sgamut3cine",
            "Sony S-Log3 / S-Gamut3.Cine",
            G::SGamut3Cine,
            Log(L::SLog3),
        ),
        row(
            S::SLog3SGamut3,
            "slog3-sgamut3",
            "Sony S-Log3 / S-Gamut3",
            G::SGamut3,
            Log(L::SLog3),
        ),
        row(
            S::VLogVGamut,
            "vlog-vgamut",
            "Panasonic V-Log / V-Gamut",
            G::VGamut,
            Log(L::VLog),
        ),
        row(
            S::CLog2CinemaGamut,
            "clog2-cinemagamut",
            "Canon Log 2 / Cinema Gamut",
            G::CinemaGamut,
            Log(L::CLog2),
        ),
        row(
            S::CLog3CinemaGamut,
            "clog3-cinemagamut",
            "Canon Log 3 / Cinema Gamut",
            G::CinemaGamut,
            Log(L::CLog3),
        ),
        row(
            S::LogC3Awg3,
            "logc3-awg3",
            "ARRI LogC3 / ARRI Wide Gamut 3",
            G::Awg3,
            Log(L::LogC3),
        ),
        row(
            S::LogC4Awg4,
            "logc4-awg4",
            "ARRI LogC4 / ARRI Wide Gamut 4",
            G::Awg4,
            Log(L::LogC4),
        ),
        row(
            S::AppleLog,
            "applelog",
            "Apple Log / Rec. 2020",
            G::Bt2020,
            Log(L::AppleLog),
        ),
        row(
            S::DLogDGamut,
            "dlog-dgamut",
            "DJI D-Log / D-Gamut",
            G::DGamut,
            Log(L::DLog),
        ),
        row(
            S::FLogFGamut,
            "flog-fgamut",
            "Fujifilm F-Log / F-Gamut",
            G::Bt2020,
            Log(L::FLog),
        ),
        row(
            S::FLog2FGamut,
            "flog2-fgamut",
            "Fujifilm F-Log2 / F-Gamut",
            G::Bt2020,
            Log(L::FLog2),
        ),
        row(
            S::FLog2CFGamutC,
            "flog2c-fgamutc",
            "Fujifilm F-Log2 C / F-Gamut C",
            G::FGamutC,
            Log(L::FLog2),
        ),
        row(
            S::Linear709,
            "linear709",
            "Linear (Rec. 709 primaries)",
            G::Bt709,
            Curve::Linear,
        ),
        row(
            S::AcesCg,
            "acescg",
            "ACEScg (AP1 Linear)",
            G::AcesCg,
            Curve::Linear,
        ),
        row(
            S::Aces2065_1,
            "aces2065-1",
            "ACES2065-1 (AP0 Linear)",
            G::Aces2065_1,
            Curve::Linear,
        ),
    ]
};

impl ColorSpace {
    /// Every colour space, in declaration order.
    pub const ALL: [ColorSpace; SPACE_COUNT] = {
        let mut spaces = [ColorSpace::Rec709; SPACE_COUNT];
        let mut k = 0;
        while k < SPACE_COUNT {
            assert!(
                SPACE_ROWS[k].space as usize == k,
                "SPACE_ROWS is out of order"
            );
            spaces[k] = SPACE_ROWS[k].space;
            k += 1;
        }
        spaces
    };

    /// The colour space a document names by `id` (see [`ColorSpace::id`]).
    pub fn from_id(id: &str) -> Option<ColorSpace> {
        SPACE_ROWS.iter().find(|r| r.id == id).map(|r| r.space)
    }

    /// The stable name commands and project files use for this colour space.
    pub fn id(self) -> &'static str {
        SPACE_ROWS[self as usize].id
    }

    /// The name shown to people.
    pub fn label(self) -> &'static str {
        SPACE_ROWS[self as usize].label
    }

    /// The primaries of the source's linear light.
    pub fn gamut(self) -> Gamut {
        SPACE_ROWS[self as usize].gamut
    }

    /// The transfer function of the source's signal.
    pub fn curve(self) -> Curve {
        SPACE_ROWS[self as usize].curve
    }

    /// Whether the source can exceed SDR white, so needs tone mapping into an SDR working space.
    pub fn is_hdr(self) -> bool {
        !matches!(self.curve(), Curve::Sdr | Curve::Srgb | Curve::Linear)
    }

    /// Whether the source is camera log footage.
    pub fn is_log(self) -> bool {
        matches!(self.curve(), Curve::Log(_))
    }
}

/// Sequence working colour space (Sequence Settings ▸ Color).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WorkingSpace {
    #[default]
    Rec709,
    Rec2100Pq,
    Rec2100Hlg,
    /// Linear scene-referred Academy ACEScg (AP1 primaries, D60 white point) for VFX/film pipelines.
    AcesCg,
}

impl WorkingSpace {
    /// The stable name project files use.
    pub fn id(self) -> &'static str {
        match self {
            Self::Rec709 => "rec709",
            Self::Rec2100Pq => "rec2100-pq",
            Self::Rec2100Hlg => "rec2100-hlg",
            Self::AcesCg => "acescg",
        }
    }

    /// Rec. 2100 and scene-referred ACEScg are HDR / extended-range; Rec. 709 is SDR.
    pub fn is_hdr(self) -> bool {
        matches!(self, Self::Rec2100Pq | Self::Rec2100Hlg | Self::AcesCg)
    }
}

/// A sequence's colour settings, as the renderer needs them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ColorPipeline {
    pub working: WorkingSpace,
    /// Composite in linear BT.2020 primaries even for a Rec. 709 sequence.
    pub wide_gamut: bool,
    /// Tone map HDR and log media into an SDR working space (Auto Tone Map Media).
    pub auto_tone_map: bool,
}

impl ColorPipeline {
    /// A plain Rec. 709 sequence with automatic tone mapping on.
    pub const REC709: ColorPipeline = ColorPipeline {
        working: WorkingSpace::Rec709,
        wide_gamut: false,
        auto_tone_map: true,
    };

    /// A scene-referred linear Academy ACEScg VFX/film working pipeline (AP1, D60, no SDR tone map).
    pub const ACESCG: ColorPipeline = ColorPipeline {
        working: WorkingSpace::AcesCg,
        wide_gamut: true,
        auto_tone_map: false,
    };

    /// The primaries pictures are composited in: ACEScg (AP1) for ACEScg sequences, BT.2020 for
    /// HDR or wide-gamut broadcast sequences, BT.709 otherwise.
    pub fn working_gamut(&self) -> Gamut {
        if self.working == WorkingSpace::AcesCg {
            return Gamut::AcesCg;
        }
        match (self.working.is_hdr(), self.wide_gamut) {
            (false, false) => Gamut::Bt709,
            _ => Gamut::Bt2020,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_matrix_near(got: &Mat3, want: &Mat3, tolerance: f64) {
        for (i, (g_row, w_row)) in got.iter().zip(want).enumerate() {
            for (j, (g, w)) in g_row.iter().zip(w_row).enumerate() {
                assert!((g - w).abs() < tolerance, "{i}{j}: {g}");
            }
        }
    }

    #[test]
    fn bt709_npm_matches_published_matrix() {
        // IEC 61966-2-1 publishes the BT.709 / sRGB RGB→XYZ matrix to four places.
        let published = [
            [0.4124, 0.3576, 0.1805],
            [0.2126, 0.7152, 0.0722],
            [0.0193, 0.1192, 0.9505],
        ];
        assert_matrix_near(&Gamut::Bt709.to_xyz(), &published, 1e-4);
        // and BT.2020-2 table 4 its luma weights
        let weights = Gamut::Bt2020.luma();
        for (got, want) in weights.into_iter().zip([0.2627, 0.6780, 0.0593]) {
            assert!((got - want).abs() < 1e-4);
        }
    }

    #[test]
    fn bt2020_to_709_matches_bt2087() {
        // ITU-R BT.2087-0 gives linear BT.709 → BT.2020 to four places.
        let bt2087 = [
            [0.6274, 0.3293, 0.0433],
            [0.0691, 0.9195, 0.0114],
            [0.0164, 0.0880, 0.8956],
        ];
        assert_matrix_near(&gamut_matrix(Gamut::Bt709, Gamut::Bt2020), &bt2087, 1e-4);
        // camera gamuts: white stays white, and there and back is the identity
        let cameras = [
            Gamut::SGamut3Cine,
            Gamut::Awg4,
            Gamut::CinemaGamut,
            Gamut::DGamut,
            Gamut::VGamut,
        ];
        for cam in cameras {
            let to_709 = gamut_matrix(cam, Gamut::Bt709);
            let white = mul_vec(&to_709, [1.0; 3]);
            assert!(
                white.iter().all(|v| (v - 1.0).abs() < 1e-9),
                "{cam:?}: {white:?}"
            );
            let round_trip = mul(&gamut_matrix(Gamut::Bt709, cam), &to_709);
            assert_matrix_near(&round_trip, &IDENTITY, 1e-9);
        }
    }

    #[test]
    fn acescg_and_aces2065_1_match_academy_spec_and_bradford_round_trip() {
        // Academy S-2014-004 AP0 (ACES2065-1) -> AP1 (ACEScg) matrix (shared D60 white).
        let ap0_to_ap1_spec = [
            [1.4514393161, -0.2365107469, -0.2149285693],
            [-0.0765537734, 1.1762296998, -0.0996759264],
            [0.0083161484, -0.0060324498, 0.9977163014],
        ];
        assert_matrix_near(
            &gamut_matrix(Gamut::Aces2065_1, Gamut::AcesCg),
            &ap0_to_ap1_spec,
            1e-4,
        );

        // ACEScg (AP1, D60) -> Linear Rec.709 (D65) with Bradford chromatic adaptation.
        let ap1_to_709_spec = [
            [1.70505, -0.62179, -0.08326],
            [-0.13026, 1.14080, -0.01055],
            [-0.02400, -0.12897, 1.15297],
        ];
        let ap1_to_709 = gamut_matrix(Gamut::AcesCg, Gamut::Bt709);
        assert_matrix_near(&ap1_to_709, &ap1_to_709_spec, 5e-4);

        // Cross-white-point conversions (D60 <-> D65) preserve neutral white and invert exactly.
        for aces in [Gamut::AcesCg, Gamut::Aces2065_1] {
            for target in [Gamut::Bt709, Gamut::Bt2020, Gamut::P3D65] {
                let fwd = gamut_matrix(aces, target);
                let inv = gamut_matrix(target, aces);
                let white = mul_vec(&fwd, [1.0; 3]);
                assert!(
                    white.iter().all(|v| (v - 1.0).abs() < 1e-9),
                    "{aces:?}->{target:?}: {white:?}"
                );
                assert_matrix_near(&mul(&inv, &fwd), &IDENTITY, 1e-9);
            }
        }

        // ColorSpace metadata and stable ID lookup.
        assert_eq!(ColorSpace::from_id("acescg"), Some(ColorSpace::AcesCg));
        assert_eq!(
            ColorSpace::from_id("aces2065-1"),
            Some(ColorSpace::Aces2065_1)
        );
        assert_eq!(ColorSpace::AcesCg.curve(), Curve::Linear);
        assert_eq!(ColorSpace::Aces2065_1.curve(), Curve::Linear);
        assert!(!ColorSpace::AcesCg.is_log());
        assert_eq!(ColorSpace::AcesCg.gamut(), Gamut::AcesCg);
        assert_eq!(ColorSpace::Aces2065_1.gamut(), Gamut::Aces2065_1);
        assert_eq!(WorkingSpace::AcesCg.id(), "acescg");
        assert!(WorkingSpace::AcesCg.is_hdr());
        assert_eq!(ColorPipeline::ACESCG.working_gamut(), Gamut::AcesCg);
    }
}
