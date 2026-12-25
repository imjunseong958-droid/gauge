//! Camera log curves, each written from its manufacturer's published formula.
//!
//! A curve maps scene-linear reflectance *x* (an 18 % grey card is 0.18) to a signal *y* and
//! back. The signal is expressed in whatever normalisation the manufacturer's document uses,
//! which is one of two ([`Domain`]):
//!
//! * full-scale 10-bit code values divided by 1023 — how Sony, Panasonic, ARRI, DJI and Fujifilm
//!   write their formulas (S-Log3 black, for example, is 95/1023);
//! * "IRE", where code 64 is 0 and code 940 is 1 — how Canon writes Canon Log 2 and 3. Apple
//!   Log is handled the same way.
//!
//! Decoders hand over a value already normalised for the file's range flag;
//! [`signal_from_normalized`] moves it into the domain a curve expects. The crate README
//! tabulates every formula with its source document.

use crate::Range;

/// The normalisation a curve's published formula uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    /// 10-bit code value / 1023.
    CodeValue,
    /// Video-range normalised (code 64 → 0, code 940 → 1).
    Ire,
}

/// A camera log encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LogCurve {
    /// Sony S-Log3.
    SLog3,
    /// Panasonic V-Log.
    VLog,
    /// Canon Log 2.
    CLog2,
    /// Canon Log 3.
    CLog3,
    /// ARRI LogC3 (ALEXA classic/Mini/LF, EI 800).
    LogC3,
    /// ARRI LogC4 (ALEXA 35).
    LogC4,
    /// Apple Log (iPhone 15 Pro and later).
    AppleLog,
    /// DJI D-Log.
    DLog,
    /// Fujifilm F-Log.
    FLog,
    /// Fujifilm F-Log2 (also the curve of F-Log2 C).
    FLog2,
}

// 10-bit code-value landmarks.
const CODE_MAX: f64 = 1023.0;
const VIDEO_BLACK: f64 = 64.0;
/// Code 940 − code 64.
const VIDEO_SPAN: f64 = 876.0;

/// Video-range normalised (64 → 0, 940 → 1) to full-scale code value / 1023.
fn video_to_full(v: f64) -> f64 {
    (VIDEO_BLACK + VIDEO_SPAN * v) / CODE_MAX
}

/// Full-scale code value / 1023 to video-range normalised.
fn full_to_video(v: f64) -> f64 {
    (CODE_MAX * v - VIDEO_BLACK) / VIDEO_SPAN
}

impl LogCurve {
    #[cfg(test)]
    pub const ALL: [LogCurve; 10] = [
        LogCurve::SLog3,
        LogCurve::VLog,
        LogCurve::CLog2,
        LogCurve::CLog3,
        LogCurve::LogC3,
        LogCurve::LogC4,
        LogCurve::AppleLog,
        LogCurve::DLog,
        LogCurve::FLog,
        LogCurve::FLog2,
    ];

    /// Which normalisation the curve's formula is written in.
    pub fn domain(self) -> Domain {
        if matches!(self, Self::CLog2 | Self::CLog3 | Self::AppleLog) {
            Domain::Ire
        } else {
            Domain::CodeValue
        }
    }

    #[cfg(test)]
    /// Scene-linear → signal (curve domain).
    pub fn encode(self, linear: f64) -> f64 {
        match self {
            Self::SLog3 => slog3_encode(linear),
            Self::VLog => vlog_encode(linear),
            Self::CLog2 => canon_encode(&CANON_LOG_2, linear),
            Self::CLog3 => canon_encode(&CANON_LOG_3, linear),
            Self::LogC3 => logc3_encode(linear),
            Self::LogC4 => logc4_encode(linear),
            Self::AppleLog => apple_log_encode(linear),
            Self::DLog => dlog_encode(linear),
            Self::FLog => F_LOG.encode(linear),
            Self::FLog2 => F_LOG2.encode(linear),
        }
    }

    /// Signal (curve domain) → scene-linear.
    pub fn decode(self, signal: f64) -> f64 {
        match self {
            Self::SLog3 => slog3_decode(signal),
            Self::VLog => vlog_decode(signal),
            Self::CLog2 => clog2_decode(signal),
            Self::CLog3 => clog3_decode(signal),
            Self::LogC3 => logc3_decode(signal),
            Self::LogC4 => logc4_decode(signal),
            Self::AppleLog => apple_log_decode(signal),
            Self::DLog => dlog_decode(signal),
            Self::FLog => F_LOG.decode(signal),
            Self::FLog2 => F_LOG2.decode(signal),
        }
    }

    /// The scene-linear value the largest code (1023) decodes to; tone mapping uses it as the
    /// source's peak.
    pub fn peak_linear(self) -> f64 {
        let full_white = 1.0;
        self.decode(match self.domain() {
            Domain::CodeValue => full_white,
            Domain::Ire => full_to_video(full_white),
        })
    }
}

/// Decoder-normalised value (0..1 in the file's range) → curve-domain signal.
pub fn signal_from_normalized(v: f64, range: Range, domain: Domain) -> f64 {
    match (range, domain) {
        (Range::Limited, Domain::CodeValue) => video_to_full(v),
        (Range::Full, Domain::Ire) => full_to_video(v),
        // the file's normalisation already is the curve's
        (Range::Limited, Domain::Ire) | (Range::Full, Domain::CodeValue) => v,
    }
}

#[cfg(test)]
/// Curve-domain signal → decoder-normalised value (0..1 in the file's range).
pub fn normalized_from_signal(signal: f64, range: Range, domain: Domain) -> f64 {
    match (range, domain) {
        (Range::Limited, Domain::CodeValue) => full_to_video(signal),
        (Range::Full, Domain::Ire) => video_to_full(signal),
        (Range::Limited, Domain::Ire) | (Range::Full, Domain::CodeValue) => signal,
    }
}

// Sony S-Log3 — "Technical Summary for S-Gamut3.Cine/S-Log3 and S-Gamut3/S-Log3" (2014).
// Code values: 95 is black, 420 mid grey; the linear toe ends at reflectance 0.01125, code
// 171.2102946929.

const SLOG3_TOE_LINEAR: f64 = 0.011_25;
const SLOG3_TOE_CODE: f64 = 171.210_294_692_9;
const SLOG3_BLACK_CODE: f64 = 95.0;
const SLOG3_GREY_CODE: f64 = 420.0;
const SLOG3_CODES_PER_DECADE: f64 = 261.5;
/// The curve puts 0.18 + 0.01 a decade-scaled distance from mid grey.
const SLOG3_GREY_SHIFTED: f64 = 0.18 + 0.01;

#[cfg(test)]
pub fn slog3_encode(linear: f64) -> f64 {
    let code = if linear >= SLOG3_TOE_LINEAR {
        let decades = ((linear + 0.01) / SLOG3_GREY_SHIFTED).log10();
        SLOG3_GREY_CODE + decades * SLOG3_CODES_PER_DECADE
    } else {
        let toe_rise = SLOG3_TOE_CODE - SLOG3_BLACK_CODE;
        linear * toe_rise / SLOG3_TOE_LINEAR + SLOG3_BLACK_CODE
    };
    code / CODE_MAX
}

pub fn slog3_decode(signal: f64) -> f64 {
    let code = signal * CODE_MAX;
    if signal >= SLOG3_TOE_CODE / CODE_MAX {
        let decades = (code - SLOG3_GREY_CODE) / SLOG3_CODES_PER_DECADE;
        10f64.powf(decades) * SLOG3_GREY_SHIFTED - 0.01
    } else {
        (code - SLOG3_BLACK_CODE) * SLOG3_TOE_LINEAR / (SLOG3_TOE_CODE - SLOG3_BLACK_CODE)
    }
}

// Panasonic V-Log — "V-Log/V-Gamut Reference Manual" (rev. 1.0, 2014). Linear below reflectance
// 0.01 (signal 0.181), then c·log10(x + b) + d.

const VLOG_TOE_SLOPE: f64 = 5.6;
const VLOG_TOE_OFFSET: f64 = 0.125;
const VLOG_LOG_B: f64 = 0.008_73;
const VLOG_LOG_C: f64 = 0.241_514;
const VLOG_LOG_D: f64 = 0.598_206;

#[cfg(test)]
pub fn vlog_encode(linear: f64) -> f64 {
    if linear < 0.01 {
        return VLOG_TOE_SLOPE * linear + VLOG_TOE_OFFSET;
    }
    VLOG_LOG_C * (linear + VLOG_LOG_B).log10() + VLOG_LOG_D
}

pub fn vlog_decode(signal: f64) -> f64 {
    if signal < 0.181 {
        return (signal - VLOG_TOE_OFFSET) / VLOG_TOE_SLOPE;
    }
    let exponent = (signal - VLOG_LOG_D) / VLOG_LOG_C;
    10f64.powf(exponent) - VLOG_LOG_B
}

// Canon Log 2 and 3 — "Canon Log Gamma Curves: Description of the Canon Log, Canon Log 2 and
// Canon Log 3" (white paper, 2018). Canon's formulas take x = reflectance / 0.9 and return IRE.
// Both are odd-symmetric log segments, ±slope·log10(gain·|x| + 1) + offset; Canon Log 3 adds a
// straight segment across black.

/// Canon's input is reflectance divided by this.
const CANON_REFLECTANCE_SCALE: f64 = 0.9;

/// The straight middle segment of Canon Log 3.
struct CanonLinear {
    /// Last input on the line.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the test-only encoders read it")
    )]
    input_end: f64,
    /// Last signal on the line.
    signal_end: f64,
    slope: f64,
    offset: f64,
}

struct CanonCurve {
    gain: f64,
    slope: f64,
    /// Offset of the negative log segment.
    lower_offset: f64,
    /// Offset of the positive log segment.
    upper_offset: f64,
    /// Inputs below this are on the negative log segment.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the test-only encoders read it")
    )]
    input_low: f64,
    /// Signals below this are on the negative log segment.
    signal_low: f64,
    linear: Option<CanonLinear>,
}

const CANON_LOG_2: CanonCurve = CanonCurve {
    gain: 87.099_375_46,
    slope: 0.241_360_77,
    lower_offset: 0.092_864_125,
    upper_offset: 0.092_864_125,
    input_low: 0.0,
    signal_low: 0.092_864_125,
    linear: None,
};

const CANON_LOG_3: CanonCurve = CanonCurve {
    gain: 14.983_25,
    slope: 0.367_268_45,
    lower_offset: 0.127_839_01,
    upper_offset: 0.122_405_37,
    input_low: -0.014,
    signal_low: 0.097_465_473,
    linear: Some(CanonLinear {
        input_end: 0.014,
        signal_end: 0.152_778_91,
        slope: 1.975_479_8,
        offset: 0.125_122_19,
    }),
};

#[cfg(test)]
fn canon_encode(curve: &CanonCurve, reflectance: f64) -> f64 {
    let x = reflectance / CANON_REFLECTANCE_SCALE;
    let log_part = |magnitude: f64| curve.slope * (magnitude * curve.gain + 1.0).log10();
    if x < curve.input_low {
        return -log_part(-x) + curve.lower_offset;
    }
    match &curve.linear {
        Some(line) if x <= line.input_end => line.slope * x + line.offset,
        _ => log_part(x) + curve.upper_offset,
    }
}

fn canon_decode(curve: &CanonCurve, signal: f64) -> f64 {
    let unlog = |decades: f64| (10f64.powf(decades / curve.slope) - 1.0) / curve.gain;
    let x = if signal < curve.signal_low {
        -unlog(curve.lower_offset - signal)
    } else {
        match &curve.linear {
            Some(line) if signal <= line.signal_end => (signal - line.offset) / line.slope,
            _ => unlog(signal - curve.upper_offset),
        }
    };
    x * CANON_REFLECTANCE_SCALE
}

#[cfg(test)]
pub fn clog2_encode(reflectance: f64) -> f64 {
    canon_encode(&CANON_LOG_2, reflectance)
}

pub fn clog2_decode(signal: f64) -> f64 {
    canon_decode(&CANON_LOG_2, signal)
}

#[cfg(test)]
pub fn clog3_encode(reflectance: f64) -> f64 {
    canon_encode(&CANON_LOG_3, reflectance)
}

pub fn clog3_decode(signal: f64) -> f64 {
    canon_decode(&CANON_LOG_3, signal)
}

// ARRI LogC3 and Fujifilm F-Log / F-Log2 share one shape: a straight toe e·x + f, then
// c·log10(a·x + b) + d.

/// A straight toe joined to a base-10 log segment.
struct ToeAndLog {
    /// a, b: the affine map inside the log.
    a: f64,
    b: f64,
    /// c, d: scale and offset of the log.
    c: f64,
    d: f64,
    /// e, f: slope and offset of the toe.
    e: f64,
    f: f64,
    /// Where the toe ends, in scene-linear (encoding side).
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the test-only encoders read it")
    )]
    linear_cut: f64,
    /// Where the toe ends, in signal (decoding side).
    signal_cut: f64,
}

impl ToeAndLog {
    #[cfg(test)]
    fn log_segment(&self, linear: f64) -> f64 {
        self.c * (self.a * linear + self.b).log10() + self.d
    }

    #[cfg(test)]
    fn toe(&self, linear: f64) -> f64 {
        self.e * linear + self.f
    }

    /// `10^((y − d) / c)`, i.e. `a·x + b` on the log segment.
    fn antilog(&self, signal: f64) -> f64 {
        10f64.powf((signal - self.d) / self.c)
    }

    fn toe_inverse(&self, signal: f64) -> f64 {
        (signal - self.f) / self.e
    }
}

// ARRI LogC3, "ALEXA Log C Curve — Usage in VFX" (2017): the EI 800 row of the scene-linear
// table. The toe ends where the two pieces meet: signal = e·cut + f.

const LOGC3_LINEAR_CUT: f64 = 0.010_591;
const LOGC3_E: f64 = 5.367_655;
const LOGC3_F: f64 = 0.092_809;

const LOGC3_EI800: ToeAndLog = ToeAndLog {
    a: 5.555_556,
    b: 0.052_272,
    c: 0.247_190,
    d: 0.385_537,
    e: LOGC3_E,
    f: LOGC3_F,
    linear_cut: LOGC3_LINEAR_CUT,
    signal_cut: LOGC3_E * LOGC3_LINEAR_CUT + LOGC3_F,
};

#[cfg(test)]
pub fn logc3_encode(linear: f64) -> f64 {
    let curve = &LOGC3_EI800;
    if linear <= curve.linear_cut || linear.is_nan() {
        curve.toe(linear)
    } else {
        curve.log_segment(linear)
    }
}

pub fn logc3_decode(signal: f64) -> f64 {
    let curve = &LOGC3_EI800;
    if signal <= curve.signal_cut || signal.is_nan() {
        curve.toe_inverse(signal)
    } else {
        (curve.antilog(signal) - curve.b) / curve.a
    }
}

// Fujifilm, "GFX ETERNA Technical Guide - White Paper" v1.01 (2026): the F-Log, F-Log2 C and
// F-Log2 conversion formulas, identical to the F-Log and F-Log2 data sheets. Input is
// scene-linear reflection, output code value / 1023; 0 % reflectance is code 95 and 18 % is 470
// (F-Log) or 400 (F-Log2).

const F_LOG: ToeAndLog = ToeAndLog {
    a: 0.555_556,
    b: 0.009_468,
    c: 0.344_676,
    d: 0.790_453,
    e: 8.735_631,
    f: 0.092_864,
    linear_cut: 0.000_89,
    signal_cut: 0.100_537_775_223_865,
};

const F_LOG2: ToeAndLog = ToeAndLog {
    a: 5.555_556,
    b: 0.064_829,
    c: 0.245_281,
    d: 0.384_316,
    e: 8.799_461,
    f: 0.092_864,
    linear_cut: 0.000_889,
    signal_cut: 0.100_686_685_370_811,
};

impl ToeAndLog {
    // Fujifilm's form of the two directions (the cut points are inclusive of the log segment).

    #[cfg(test)]
    fn encode(&self, linear: f64) -> f64 {
        let on_log = linear >= self.linear_cut;
        if on_log {
            self.log_segment(linear)
        } else {
            self.toe(linear)
        }
    }

    fn decode(&self, signal: f64) -> f64 {
        let on_log = signal >= self.signal_cut;
        if on_log {
            self.antilog(signal) / self.a - self.b / self.a
        } else {
            self.toe_inverse(signal)
        }
    }
}

// ARRI LogC4 — "ARRI LogC4 Logarithmic Color Space — Specification" (2022). The spec defines
// its constants by formula; they are derived here the same way.

struct LogC4Constants {
    a: f64,
    b: f64,
    c: f64,
    /// Slope of the linear extension below zero signal.
    s: f64,
    /// Scene-linear value at zero signal.
    t: f64,
}

fn logc4_constants() -> LogC4Constants {
    let a = (262_144.0 - 16.0) / 117.45;
    let b = 928.0 / CODE_MAX;
    let c = 95.0 / CODE_MAX;
    // s: the slope of the log segment at zero signal, so the extension joins it smoothly
    let slope_exponent = 7.0 - 14.0 * c / b;
    let s = (7.0 * std::f64::consts::LN_2 * 2f64.powf(slope_exponent)) / (a * b);
    // t: the log segment evaluated at zero signal
    let zero_exponent = 14.0 * (-c / b) + 6.0;
    let t = (2f64.powf(zero_exponent) - 64.0) / a;
    LogC4Constants { a, b, c, s, t }
}

#[cfg(test)]
pub fn logc4_encode(linear: f64) -> f64 {
    let k = logc4_constants();
    if linear < k.t || linear.is_nan() {
        return (linear - k.t) / k.s;
    }
    let stops = (k.a * linear + 64.0).log2() - 6.0;
    stops / 14.0 * k.b + k.c
}

pub fn logc4_decode(signal: f64) -> f64 {
    let k = logc4_constants();
    if signal < 0.0 || signal.is_nan() {
        return signal * k.s + k.t;
    }
    let stops = 14.0 * (signal - k.c) / k.b + 6.0;
    (2f64.powf(stops) - 64.0) / k.a
}

// Apple Log — "Apple Log Profile" white paper (2023). A parabola from the black floor R0 up to
// Rt, then a base-2 log.

const APPLE_R0: f64 = -0.056_410_88;
const APPLE_RT: f64 = 0.01;
const APPLE_C: f64 = 47.287_112_36;
const APPLE_BETA: f64 = 0.009_640_52;
const APPLE_GAMMA: f64 = 0.085_504_79;
const APPLE_DELTA: f64 = 0.693_369_45;
/// The signal at Rt, where the parabola meets the log.
const APPLE_PT: f64 = APPLE_C * (APPLE_RT - APPLE_R0) * (APPLE_RT - APPLE_R0);

#[cfg(test)]
pub fn apple_log_encode(reflectance: f64) -> f64 {
    if reflectance >= APPLE_RT {
        APPLE_GAMMA * (reflectance + APPLE_BETA).log2() + APPLE_DELTA
    } else if reflectance >= APPLE_R0 {
        let above_floor = reflectance - APPLE_R0;
        APPLE_C * above_floor * above_floor
    } else {
        0.0
    }
}

pub fn apple_log_decode(signal: f64) -> f64 {
    if signal >= APPLE_PT {
        2f64.powf((signal - APPLE_DELTA) / APPLE_GAMMA) - APPLE_BETA
    } else if signal >= 0.0 {
        (signal / APPLE_C).sqrt() + APPLE_R0
    } else {
        APPLE_R0
    }
}

// DJI D-Log — "White Paper on D-Log and D-Gamut of DJI Cinema Color System" (2017).

const DLOG_TOE_SLOPE: f64 = 6.025;
const DLOG_TOE_OFFSET: f64 = 0.0929;
const DLOG_LOG_GAIN: f64 = 0.9892;
const DLOG_LOG_BIAS: f64 = 0.0108;

#[cfg(test)]
pub fn dlog_encode(linear: f64) -> f64 {
    if linear > 0.0078 || linear.is_nan() {
        let decades = (linear * DLOG_LOG_GAIN + DLOG_LOG_BIAS).log10();
        return decades * 0.256_663 + 0.584_555;
    }
    DLOG_TOE_SLOPE * linear + DLOG_TOE_OFFSET
}

pub fn dlog_decode(signal: f64) -> f64 {
    if signal > 0.14 || signal.is_nan() {
        let antilog = 10f64.powf(3.896_16 * signal - 2.277_52);
        return (antilog - DLOG_LOG_BIAS) / DLOG_LOG_GAIN;
    }
    (signal - DLOG_TOE_OFFSET) / DLOG_TOE_SLOPE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_every_curve() {
        for curve in LogCurve::ALL {
            // from −1 % up to 40× mid grey, denser near black
            for step in 0..=400 {
                let x = -0.01 + (step as f64 / 400.0).powi(3) * 8.0;
                let y = curve.encode(x);
                let x_again = curve.decode(y);
                let tolerance = 1e-6 * x.abs().max(1.0) + 1e-9;
                assert!(
                    (x_again - x).abs() <= tolerance,
                    "{curve:?}: {x} → {y} → {x_again}"
                );
            }
            // strictly increasing signal
            let signals: Vec<f64> = (0..=1000).map(|n| curve.encode(n as f64 / 100.0)).collect();
            let mut below = f64::NEG_INFINITY;
            for (n, y) in signals.into_iter().enumerate() {
                assert!(y > below, "{curve:?} not increasing at {n}");
                below = y;
            }
        }
    }

    /// Reference points from the published specifications (code values are 10-bit).
    #[test]
    fn published_reference_values() {
        fn code_value(curve: LogCurve, x: f64) -> f64 {
            let y = curve.encode(x);
            match curve.domain() {
                Domain::Ire => 64.0 + y * 876.0,
                Domain::CodeValue => y * 1023.0,
            }
        }
        fn check(got: f64, want: f64, tolerance: f64, what: &str) {
            assert!((got - want).abs() <= tolerance, "{what}: {got} vs {want}");
        }
        use LogCurve as L;
        // (curve, reflectance, 10-bit code, tolerance)
        let codes = [
            // Sony technical summary, table 1
            (L::SLog3, 0.0, 95.0, 0.01, "S-Log3 0%"),
            (L::SLog3, 0.18, 420.0, 0.01, "S-Log3 18%"),
            (L::SLog3, 0.9, 598.0, 0.5, "S-Log3 90%"),
            // Panasonic V-Log manual
            (L::VLog, 0.0, 128.0, 0.5, "V-Log 0%"),
            (L::VLog, 0.18, 433.0, 0.5, "V-Log 18%"),
            (L::VLog, 0.9, 602.0, 0.5, "V-Log 90%"),
            // ARRI LogC3, EI 800
            (L::LogC3, 0.18, 400.0, 0.5, "LogC3 18% code"),
            // Fujifilm white paper code-value table
            (L::FLog, 0.0, 95.0, 0.5, "F-Log 0%"),
            (L::FLog, 0.18, 470.0, 0.5, "F-Log 18%"),
            (L::FLog, 0.9, 705.0, 0.6, "F-Log 90%"),
            (L::FLog2, 0.0, 95.0, 0.5, "F-Log2 0%"),
            (L::FLog2, 0.18, 400.0, 0.5, "F-Log2 18%"),
            (L::FLog2, 0.9, 570.0, 0.5, "F-Log2 90%"),
        ];
        for (curve, x, code, tolerance, what) in codes {
            check(code_value(curve, x), code, tolerance, what);
        }
        // (curve, reflectance, signal in the curve's own domain, tolerance)
        let signals = [
            (L::LogC3, 0.18, 0.391, 0.0006, "LogC3 18%"),
            // ARRI LogC4 spec example; zero sits at code 95
            (L::LogC4, 0.18, 0.278_4, 0.0005, "LogC4 18%"),
            (L::LogC4, 0.0, 95.0 / 1023.0, 1e-9, "LogC4 0"),
            // Apple Log: white-paper figure, and the R0 floor encodes to 0
            (L::AppleLog, 0.18, 0.488, 0.001, "Apple Log 18%"),
            (L::AppleLog, -0.056_410_88, 0.0, 1e-12, "Apple Log R0"),
            // DJI white paper
            (L::DLog, 0.0, 0.0929, 1e-9, "D-Log 0"),
            (L::DLog, 0.18, 0.398, 0.002, "D-Log 18%"),
            // Fujifilm: the decoding cut is where the encoding's pieces meet, to the published
            // rounding
            (L::FLog, 0.000_89, 0.100_537_775_223_865, 2e-4, "F-Log cut"),
            (
                L::FLog2,
                0.000_889,
                0.100_686_685_370_811,
                2e-4,
                "F-Log2 cut",
            ),
        ];
        for (curve, x, signal, tolerance, what) in signals {
            check(curve.encode(x), signal, tolerance, what);
        }
        // Canon: mid grey is 39.2 % IRE on Log 2 (±0.7) and 34.3 % on Log 3
        check(L::CLog2.encode(0.18) * 100.0, 39.2, 0.7, "C-Log2 18%");
        check(L::CLog3.encode(0.18) * 100.0, 34.3, 0.2, "C-Log3 18%");
    }

    #[test]
    fn domain_conversion_roundtrip() {
        let ranges = [Range::Limited, Range::Full];
        let domains = [Domain::CodeValue, Domain::Ire];
        for (range, domain) in ranges.into_iter().flat_map(|r| domains.map(|d| (r, d))) {
            for v in [0.0, 0.25, 0.8, 1.0] {
                let there = signal_from_normalized(v, range, domain);
                let back = normalized_from_signal(there, range, domain);
                assert!((back - v).abs() < 1e-12);
            }
        }
        // S-Log3 mid grey is code 420 in a limited-range file
        let mid_grey =
            signal_from_normalized((420.0 - 64.0) / 876.0, Range::Limited, Domain::CodeValue);
        assert!((LogCurve::SLog3.decode(mid_grey) - 0.18).abs() < 1e-6);
    }
}
