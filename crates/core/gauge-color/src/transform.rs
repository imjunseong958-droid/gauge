//! Getting pictures into the working space and out of it again.
//!
//! **Units.** Linear values are measured against *reference white*: 1.0 is SDR white for SDR
//! media and 203 cd/m² (ITU-R BT.2408 HDR reference white) for HDR. An SDR clip dropped into an
//! HDR sequence keeps its numbers, HDR highlights are simply numbers above 1, and log footage
//! decodes to scene-linear reflectance, with an 18 % grey card at 0.18.
//!
//! **In** ([`InputTransform`]), in this order: a per-channel table that undoes the transfer
//! curve; for HLG, the BT.2100 OOTF of a 1000 cd/m² display (system gamma 1.2); a 3×3 matrix to
//! the working primaries; tone mapping, but only for HDR or log media entering an SDR working
//! space with Auto Tone Map on; and gamut mapping, but only when the source primaries reach
//! beyond the working ones.
//!
//! **Out** ([`HdrOutput`]): an HDR sequence's working picture becomes either SDR BT.709 display
//! light (for monitors and SDR files, tone- and gamut-mapped) or an encoded PQ or HLG signal (for
//! HDR files). Colours outside the target gamut lose just enough saturation, towards their own
//! luminance, to fit ([`desaturate_into_gamut`]); colours already inside — BT.709 content, for
//! instance — pass unchanged.
//!
//! **Tone mapping** is the BT.2390 EETF, a Hermite knee in the PQ domain, evaluated on
//! max(R, G, B) and applied to all three channels as one gain so hue and saturation survive.
//! **Gamut compression** of camera footage follows the shape of the ACES Reference Gamut
//! Compression: each channel's distance from the achromatic axis is left alone up to 0.8 and
//! squeezed so that 1.25 lands on the boundary (power 1.2). Colours within 80 % of the boundary
//! are untouched.

use crate::log::signal_from_normalized;
#[cfg(test)]
use crate::log::{normalized_from_signal, Domain};
use crate::spaces::{apply3, gamut_matrix, to_f32, ColorPipeline, ColorSpace, Curve, Gamut};
use crate::{hlg_inverse_oetf, pq_eotf, pq_inverse_eotf, srgb_to_linear, Range};
#[cfg(test)]
use crate::{hlg_oetf, linear_to_srgb};

/// BT.2408 HDR reference white.
pub const REFERENCE_WHITE_NITS: f64 = 203.0;
/// Nominal peak of an HLG display (BT.2100 Note 5c) and the default mastering peak of PQ media
/// without metadata.
pub const HDR_PEAK_NITS: f64 = 1000.0;
/// Source peak assumed when tone mapping log media: the curve's own peak, capped here so the
/// BT.2390 knee starts above mid grey (≈ 45 cd/m², i.e. 0.22 in working units).
pub const LOG_PEAK_NITS: f64 = 4000.0;

/// BT.2100 HLG system gamma at the nominal 1000 cd/m² peak.
const HLG_SYSTEM_GAMMA: f64 = 1.2;
/// The absolute scale of PQ, in cd/m².
const PQ_NITS: f64 = 10_000.0;

/// Luma weights and the scale to working units of the HLG OOTF.
type HlgOotf = ([f32; 3], f32);

/// Weighted sum of three channels.
#[inline]
fn weighted(w: [f32; 3], c: [f32; 3]) -> f32 {
    w[0] * c[0] + w[1] * c[1] + w[2] * c[2]
}

/// A gamut's luminance weights in single precision.
fn luma_weights(gamut: Gamut) -> [f32; 3] {
    gamut.luma().map(|w| w as f32)
}

/// The HLG OOTF parameters for a 1000 cd/m² display, in working units.
fn hlg_ootf() -> HlgOotf {
    let scale = HDR_PEAK_NITS / REFERENCE_WHITE_NITS;
    (luma_weights(Gamut::Bt2020), scale as f32)
}

/// The exponent the OOTF applies to luminance: system gamma − 1.
fn hlg_ootf_power() -> f32 {
    (HLG_SYSTEM_GAMMA - 1.0) as f32
}

/// The peak a log curve is tone mapped from, in cd/m².
fn log_source_peak(peak_linear: f64) -> f64 {
    let nits = peak_linear * REFERENCE_WHITE_NITS;
    nits.clamp(REFERENCE_WHITE_NITS, LOG_PEAK_NITS)
}

/// Applies an SDR curve to a signed value, mirroring it below zero.
fn mirrored(v: f64, curve: fn(f32) -> f32) -> f64 {
    let negative = v < 0.0;
    let magnitude = if negative { -v } else { v };
    let out = curve(magnitude as f32) as f64;
    if negative {
        -out
    } else {
        out
    }
}

/// Decode one channel: decoder-normalised signal → working-linear (no OOTF, no matrix).
pub fn decode_channel(v: f64, curve: Curve, range: Range) -> f64 {
    match curve {
        Curve::Linear => v,
        Curve::Sdr | Curve::Srgb => mirrored(v, srgb_to_linear),
        Curve::Pq => {
            let relative = pq_eotf(v as f32) as f64;
            relative * PQ_NITS / REFERENCE_WHITE_NITS
        }
        // Scene light 0..1. The OOTF mixes the channels, so it runs per pixel instead.
        Curve::Hlg => {
            let signal = v.clamp(0.0, 1.0) as f32;
            hlg_inverse_oetf(signal) as f64
        }
        Curve::Log(log) => {
            let signal = signal_from_normalized(v, range, log.domain());
            log.decode(signal)
        }
    }
}

#[cfg(test)]
/// Encode one channel: working-linear → decoder-normalised signal (inverse of [`decode_channel`]).
pub fn encode_channel(l: f64, curve: Curve, range: Range) -> f64 {
    match curve {
        Curve::Linear => l,
        Curve::Sdr | Curve::Srgb => mirrored(l, linear_to_srgb),
        Curve::Pq => {
            let relative = l.max(0.0) * REFERENCE_WHITE_NITS / PQ_NITS;
            pq_inverse_eotf(relative as f32) as f64
        }
        Curve::Hlg => {
            let scene = l.clamp(0.0, 1.0) as f32;
            hlg_oetf(scene) as f64
        }
        Curve::Log(log) => normalized_from_signal(log.encode(l), range, log.domain()),
    }
}

/// A sampled signal → linear lookup with linear interpolation over `[lo, hi]` (values outside
/// clamp), so log footage keeps its super-whites.
#[derive(Clone, Debug)]
pub struct DecodeTable {
    pub lo: f32,
    pub hi: f32,
    pub values: Vec<f32>,
}

impl DecodeTable {
    /// Samples `f` at `n` evenly spaced inputs from `lo` to `hi`.
    pub fn new(lo: f32, hi: f32, n: usize, f: impl Fn(f64) -> f64) -> Self {
        let start = lo as f64;
        let span = (hi - lo) as f64;
        let last = (n - 1) as f64;
        let mut values = Vec::with_capacity(n);
        for k in 0..n {
            let input = start + span * k as f64 / last;
            values.push(f(input) as f32);
        }
        Self { lo, hi, values }
    }

    /// The decode table for a colour space's curve. Log curves get a wider, finer table that
    /// keeps signals a little below black and above white.
    pub fn for_curve(curve: Curve, range: Range) -> Self {
        let (lo, hi, n) = if matches!(curve, Curve::Log(_)) {
            (-0.1, 1.1, 8192)
        } else {
            (0.0, 1.0, 4096)
        };
        Self::new(lo, hi, n, |v| decode_channel(v, curve, range))
    }

    /// Linearly interpolated value at `v`; inputs outside `[lo, hi]` take the end values.
    #[inline]
    pub fn lookup(&self, v: f32) -> f32 {
        let intervals = self.values.len() - 1;
        let unit = ((v - self.lo) / (self.hi - self.lo)).clamp(0.0, 1.0);
        let position = unit * intervals as f32;
        let below = (position as usize).min(intervals - 1);
        let fraction = position - below as f32;
        let (a, b) = (self.values[below], self.values[below + 1]);
        a + (b - a) * fraction
    }
}

/// The cubic Hermite basis at `t` for the start value, the start tangent and the end value
/// (the end tangent's weight is not needed: BT.2390 makes it 0).
fn hermite_weights(t: f64) -> [f64; 3] {
    let squared = t * t;
    let cubed = t * t * t;
    [
        2.0 * cubed - 3.0 * squared + 1.0,
        cubed - 2.0 * squared + t,
        -2.0 * cubed + 3.0 * squared,
    ]
}

/// ITU-R BT.2390 EETF: maps `nits` from a display with peak `src_peak` to one with peak
/// `dst_peak` (black level 0). Identity when `dst_peak ≥ src_peak`.
pub fn bt2390_eetf(nits: f64, src_peak: f64, dst_peak: f64) -> f64 {
    let nothing_to_compress = dst_peak >= src_peak;
    if nothing_to_compress || nits <= 0.0 {
        let ceiling = src_peak.max(dst_peak);
        return nits.max(0.0).min(ceiling);
    }
    let encode = |n: f64| pq_inverse_eotf((n / PQ_NITS).clamp(0.0, 1.0) as f32) as f64;
    // everything in PQ, relative to the source peak
    let source_max = encode(src_peak);
    let target_max = encode(dst_peak) / source_max;
    let e = (encode(nits) / source_max).min(1.0);
    let knee = 1.5 * target_max - 0.5;
    let mapped = if e < knee {
        e
    } else {
        let t = (e - knee) / (1.0 - knee);
        let [h_start, h_slope, h_end] = hermite_weights(t);
        h_start * knee + h_slope * (1.0 - knee) + h_end * target_max
    };
    pq_eotf((mapped * source_max) as f32) as f64 * PQ_NITS
}

/// Tone-mapping operator in working units: BT.2390 on max(R,G,B), applied as a ratio.
#[derive(Clone, Debug)]
pub struct ToneMap {
    pub src_peak_nits: f64,
    pub dst_peak_nits: f64,
    /// max(R,G,B) (working units) → scale factor, sampled in the PQ domain.
    table: DecodeTable,
}

impl ToneMap {
    pub fn new(src_peak_nits: f64, dst_peak_nits: f64) -> Self {
        // The gain is tabulated against the PQ signal, which gives the shadows enough samples.
        let gain_at = |pq_signal: f64| {
            let nits = pq_eotf(pq_signal as f32) as f64 * PQ_NITS;
            if nits <= 1e-6 {
                return 1.0;
            }
            bt2390_eetf(nits, src_peak_nits, dst_peak_nits) / nits
        };
        Self {
            src_peak_nits,
            dst_peak_nits,
            table: DecodeTable::new(0.0, 1.0, 4096, gain_at),
        }
    }

    /// The scale factor by max(R,G,B), PQ-encoded.
    pub fn table(&self) -> &DecodeTable {
        &self.table
    }

    /// Scales the colour so that its largest channel follows the EETF.
    #[inline]
    pub fn apply(&self, c: [f32; 3]) -> [f32; 3] {
        let brightest = c[0].max(c[1]).max(c[2]);
        if brightest <= 0.0 {
            return c;
        }
        let white = REFERENCE_WHITE_NITS as f32;
        let nits = brightest * white;
        let gain = if nits >= self.src_peak_nits as f32 {
            // at or past the source peak everything lands on the target peak
            let target = (self.dst_peak_nits / REFERENCE_WHITE_NITS) as f32;
            target / brightest
        } else {
            let pq_signal = pq_inverse_eotf(nits / PQ_NITS as f32);
            self.table.lookup(pq_signal)
        };
        c.map(|v| v * gain)
    }
}

/// Compress out-of-gamut colours towards the achromatic axis (see module docs). Used on input,
/// where camera gamuts extend well beyond the working gamut.
#[inline]
pub fn gamut_compress(c: [f32; 3]) -> [f32; 3] {
    // distances up to THRESHOLD are kept; LIMIT is pulled onto the gamut boundary (distance 1)
    const THRESHOLD: f32 = 0.8;
    const LIMIT: f32 = 1.25;
    const POWER: f32 = 1.2;
    let achromatic = c[0].max(c[1]).max(c[2]);
    if achromatic <= 1e-9 {
        return c.map(|v| v.max(0.0));
    }
    let room = LIMIT - THRESHOLD;
    let scale = room / ((room / (1.0 - THRESHOLD)).powf(POWER) - 1.0).powf(1.0 / POWER);
    let squeeze = |distance: f32| {
        let x = (distance - THRESHOLD) / scale;
        THRESHOLD + scale * x / (1.0 + x.powf(POWER)).powf(1.0 / POWER)
    };
    c.map(|v| {
        let distance = (achromatic - v) / achromatic;
        if distance < THRESHOLD {
            v
        } else {
            achromatic - squeeze(distance) * achromatic
        }
    })
}

/// Source → working-space conversion for one colour space.
#[derive(Clone, Debug)]
pub struct InputTransform {
    pub source: ColorSpace,
    pub table: DecodeTable,
    matrix: [[f32; 3]; 3],
    identity_matrix: bool,
    /// HLG OOTF luma weights (BT.2020) and the scale to working units.
    hlg: Option<HlgOotf>,
    tone: Option<ToneMap>,
    compress: bool,
    /// Display-referred wide-gamut media (BT.2020 / P3 / HDR): desaturate into the working gamut
    /// with these luma weights instead of the camera-gamut compression.
    desaturate: Option<[f32; 3]>,
}

impl InputTransform {
    /// `src_peak_nits` is the mastering/content peak of PQ media when the file signals it.
    pub fn new(
        src: ColorSpace,
        range: Range,
        pipe: &ColorPipeline,
        src_peak_nits: Option<f64>,
    ) -> Self {
        let curve = src.curve();
        let source_gamut = src.gamut();
        let working_gamut = pipe.working_gamut();
        let same_gamut = source_gamut == working_gamut;
        // the brightest light the source can carry, for tone mapping
        let source_peak = match curve {
            Curve::Pq => {
                let mastered = src_peak_nits.unwrap_or(HDR_PEAK_NITS);
                mastered.clamp(REFERENCE_WHITE_NITS, PQ_NITS)
            }
            Curve::Hlg => HDR_PEAK_NITS,
            Curve::Log(log) => log_source_peak(log.peak_linear()),
            Curve::Sdr | Curve::Srgb | Curve::Linear => REFERENCE_WHITE_NITS,
        };
        let needs_tone_map = pipe.auto_tone_map && src.is_hdr() && !pipe.working.is_hdr();
        let tone = if needs_tone_map {
            Some(ToneMap::new(source_peak, REFERENCE_WHITE_NITS))
        } else {
            None
        };
        // Camera gamuts (log media) are compressed softly. Display gamuts are only desaturated
        // where they must be, so their in-gamut colours (BT.709 content in a BT.2020 file, say)
        // come through exactly.
        let reaches_outside = !same_gamut && !gamut_within(source_gamut, working_gamut);
        let (compress, desaturate) = match (reaches_outside, src.is_log()) {
            (false, _) => (false, None),
            (true, true) => (true, None),
            (true, false) => (false, Some(luma_weights(working_gamut))),
        };
        InputTransform {
            source: src,
            table: DecodeTable::for_curve(curve, range),
            matrix: to_f32(&gamut_matrix(source_gamut, working_gamut)),
            identity_matrix: same_gamut,
            hlg: (curve == Curve::Hlg).then(hlg_ootf),
            tone,
            compress,
            desaturate,
        }
    }

    /// Source → the working picture of an HDR sequence: BT.709 primaries, as everywhere, with what
    /// lies past them kept as values below 0 and above 1, for [`HdrOutput`] to deliver. Log media,
    /// which can run far past any display, is tone mapped to the HDR peak.
    pub fn extended(src: ColorSpace, range: Range) -> Self {
        let curve = src.curve();
        let tone = if let Curve::Log(log) = curve {
            let peak = log_source_peak(log.peak_linear());
            (peak > HDR_PEAK_NITS).then(|| ToneMap::new(peak, HDR_PEAK_NITS))
        } else {
            None
        };
        InputTransform {
            source: src,
            table: DecodeTable::for_curve(curve, range),
            matrix: to_f32(&gamut_matrix(src.gamut(), Gamut::Bt709)),
            identity_matrix: src.gamut() == Gamut::Bt709,
            hlg: (curve == Curve::Hlg).then(hlg_ootf),
            tone,
            compress: false,
            desaturate: None,
        }
    }

    /// The per-pixel stage (input: the table's output).
    #[inline]
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut c = rgb;
        if let Some((weights, scale)) = self.hlg {
            let luminance = weighted(weights, c).max(0.0);
            let ootf_gain = scale * luminance.powf(hlg_ootf_power());
            c = c.map(|v| v * ootf_gain);
        }
        if !self.identity_matrix {
            c = apply3(&self.matrix, c);
        }
        if let Some(tone) = &self.tone {
            c = tone.apply(c);
        }
        if self.compress {
            c = gamut_compress(c);
        }
        match self.desaturate {
            Some(weights) => desaturate_into_gamut(c, weights),
            None => c,
        }
    }

    /// The transform as plain numbers, for a shader that runs [`InputTransform::convert`].
    pub fn stages(&self) -> InputStages<'_> {
        let matrix = if self.identity_matrix {
            None
        } else {
            Some(self.matrix)
        };
        InputStages {
            table: &self.table,
            hlg: self.hlg,
            hlg_power: hlg_ootf_power(),
            matrix,
            tone: self.tone.as_ref(),
            compress: self.compress,
            desaturate: self.desaturate,
        }
    }

    /// Signal → working linear for one RGB triple (table + pixel stage).
    pub fn convert(&self, rgb: [f32; 3]) -> [f32; 3] {
        let linear = rgb.map(|v| self.table.lookup(v));
        self.apply(linear)
    }
}

/// The working picture of an HDR sequence on its way out.
#[derive(Clone, Debug)]
pub struct HdrOutput {
    /// PQ; otherwise HLG.
    pub pq: bool,
    /// BT.709 primaries to BT.2020.
    pub to_bt2020: [[f32; 3]; 3],
    pub bt2020_luma: [f32; 3],
    pub bt709_luma: [f32; 3],
    /// From the HDR peak to SDR white.
    pub tone: ToneMap,
    /// The HLG OOTF's scale from working units, and its gamma.
    pub hlg_scale: f32,
    pub hlg_gamma: f32,
}

impl HdrOutput {
    /// For a sequence in `space`; `None` when that is not an HDR signal.
    pub fn new(space: ColorSpace) -> Option<Self> {
        let pq = match space.curve() {
            Curve::Pq => true,
            Curve::Hlg => false,
            _ => return None,
        };
        let (bt2020_luma, hlg_scale) = hlg_ootf();
        Some(HdrOutput {
            pq,
            to_bt2020: to_f32(&gamut_matrix(Gamut::Bt709, Gamut::Bt2020)),
            bt2020_luma,
            bt709_luma: luma_weights(Gamut::Bt709),
            tone: ToneMap::new(HDR_PEAK_NITS, REFERENCE_WHITE_NITS),
            hlg_scale,
            hlg_gamma: HLG_SYSTEM_GAMMA as f32,
        })
    }

    /// Working → the signal of an HDR file, full range, BT.2020.
    pub fn signal(&self, c: [f32; 3]) -> [f32; 3] {
        let wide = apply3(&self.to_bt2020, c);
        let display = desaturate_into_gamut(wide, self.bt2020_luma);
        if self.pq {
            let white = REFERENCE_WHITE_NITS as f32;
            return display.map(|v| pq_inverse_eotf(v * white / PQ_NITS as f32));
        }
        // Undo the OOTF that `InputTransform::apply` performs for a 1000 cd/m² display.
        let display_luminance = weighted(self.bt2020_luma, display);
        if display_luminance <= 0.0 {
            return [0.0; 3];
        }
        let scene_luminance = (display_luminance / self.hlg_scale).powf(1.0 / self.hlg_gamma);
        let gain = scene_luminance.powf(1.0 - self.hlg_gamma) / self.hlg_scale;
        display.map(|v| crate::hlg_oetf((v * gain).min(1.0)))
    }

    /// Working → linear SDR BT.709, for monitors and SDR files.
    pub fn sdr(&self, c: [f32; 3]) -> [f32; 3] {
        let mapped = self.tone.apply(c);
        desaturate_into_gamut(mapped, self.bt709_luma)
    }
}

/// What [`InputTransform::apply`] does to a pixel, in order after the table.
#[derive(Clone, Copy, Debug)]
pub struct InputStages<'a> {
    pub table: &'a DecodeTable,
    /// The HLG OOTF's luma weights and scale to working units.
    pub hlg: Option<HlgOotf>,
    pub hlg_power: f32,
    pub matrix: Option<[[f32; 3]; 3]>,
    pub tone: Option<&'a ToneMap>,
    pub compress: bool,
    pub desaturate: Option<[f32; 3]>,
}

/// Whether every colour of `inner` is also a colour of `outer`, so going from one to the other
/// needs no gamut mapping. Only the nesting BT.709 ⊂ everything and P3 ⊂ BT.2020 is relied on.
fn gamut_within(inner: Gamut, outer: Gamut) -> bool {
    match (inner, outer) {
        (Gamut::Bt709, _) | (Gamut::P3D65, Gamut::Bt2020) => true,
        _ => inner == outer,
    }
}

/// Bring a colour with negative components into gamut by desaturating towards its luminance
/// (`luma` = the target gamut's Y weights) just enough that the smallest component is 0. In-gamut
/// colours are unchanged; hue and luminance are preserved.
#[inline]
pub fn desaturate_into_gamut(c: [f32; 3], luma: [f32; 3]) -> [f32; 3] {
    let lowest = c[0].min(c[1]).min(c[2]);
    if lowest >= 0.0 {
        return c;
    }
    let grey = weighted(luma, c);
    if grey <= 0.0 {
        return [0.0; 3];
    }
    // the fraction of the way from grey to `c` at which the lowest channel reaches zero
    let keep = grey / (grey - lowest);
    c.map(|v| (grey + (v - grey) * keep).max(0.0))
}

#[cfg(test)]
/// Convenience: a log colour space → display Rec. 709 (tone mapped), used for the built-in
/// camera conversion LUTs.
pub fn log_to_rec709(src: ColorSpace, rgb_signal: [f32; 3], range: Range) -> [f32; 3] {
    let to_working = InputTransform::new(src, range, &ColorPipeline::REC709, None);
    to_working
        .convert(rgb_signal)
        .map(|v| linear_to_srgb(v.clamp(0.0, 1.0)))
}

#[cfg(test)]
/// Decoder-normalised value of a curve-domain value — re-exported for callers that build their
/// own tables.
pub fn domain_value(v: f64, range: Range, d: Domain) -> f64 {
    signal_from_normalized(v, range, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spaces::WorkingSpace;

    fn tone_mapped_pipeline(working: WorkingSpace) -> ColorPipeline {
        ColorPipeline {
            working,
            ..ColorPipeline::REC709
        }
    }

    #[test]
    fn channel_roundtrips_every_curve() {
        let ranges = [Range::Limited, Range::Full];
        for (space, range) in ColorSpace::ALL
            .into_iter()
            .flat_map(|s| ranges.map(|r| (s, r)))
        {
            let curve = space.curve();
            for percent in 1..100 {
                let v = percent as f64 / 100.0;
                // Apple Log has no code values below its black floor
                let below_floor = domain_value(v, range, Domain::Ire) < 0.0;
                if space == ColorSpace::AppleLog && below_floor {
                    continue;
                }
                let linear = decode_channel(v, curve, range);
                let again = encode_channel(linear, curve, range);
                assert!(
                    (again - v).abs() < 2e-4,
                    "{space:?} {range:?}: {v} → {linear} → {again}"
                );
            }
        }
    }

    #[test]
    fn pq_and_hlg_reference_white() {
        // BT.2408 table 1: 203 cd/m² is PQ ≈ 58 %, which decodes to 1.0
        let pq_reference = pq_inverse_eotf(203.0 / 10_000.0) as f64;
        assert!((pq_reference - 0.58).abs() < 0.002, "{pq_reference}");
        let decoded = decode_channel(pq_reference, Curve::Pq, Range::Full);
        assert!((decoded - 1.0).abs() < 1e-3);
        // BT.2408: HLG 75 % on a 1000 cd/m² display is about 203 cd/m², so about 1.0 working
        let hlg_in = InputTransform::new(
            ColorSpace::Rec2100Hlg,
            Range::Full,
            &tone_mapped_pipeline(WorkingSpace::Rec2100Hlg),
            None,
        );
        let white = hlg_in.convert([0.75; 3]);
        assert!((white[0] - 1.0).abs() < 0.01, "{white:?}");
    }

    #[test]
    fn eetf_properties() {
        let (source, target) = (1000.0, 203.0);
        // untouched below the knee, and the source peak lands on the target peak
        assert!((bt2390_eetf(1.0, source, target) - 1.0).abs() < 1e-3);
        assert!((bt2390_eetf(source, source, target) - target).abs() < 0.5);
        // monotone (within rounding) and never past the target
        let mut previous = 0.0;
        for nits in 1..=1000 {
            let out = bt2390_eetf(nits as f64, source, target);
            assert!(
                out >= previous - 1e-3 && out <= target + 0.05,
                "{nits}: {out}"
            );
            previous = out;
        }
        // reference white ends up near 0.8 of SDR white (about 90 % on the sRGB curve)
        let reference = bt2390_eetf(203.0, source, target) / 203.0;
        assert!((0.7..0.9).contains(&reference), "{reference}");
        // a larger target than source is the identity
        assert_eq!(bt2390_eetf(500.0, 203.0, 1000.0), 500.0f64.min(1000.0));
    }

    #[test]
    fn hdr_output_undoes_hdr_input() {
        let colours = [
            [1.0, 1.0, 1.0],
            [0.2, 0.5, 0.1],
            [4.0, 3.0, 2.0],
            [0.02, 0.02, 0.03],
        ];
        for space in [ColorSpace::Rec2100Pq, ColorSpace::Rec2100Hlg] {
            let into = InputTransform::extended(space, Range::Full);
            let out = HdrOutput::new(space).expect("HDR");
            for colour in colours {
                let again = into.convert(out.signal(colour));
                let close = colour
                    .iter()
                    .zip(again)
                    .all(|(want, got)| (got - want).abs() < 2e-2 * (1.0 + want));
                assert!(close, "{space:?} {colour:?} came back {again:?}");
            }
        }
        assert!(HdrOutput::new(ColorSpace::Rec709).is_none());
    }
}
