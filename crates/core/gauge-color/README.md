# gauge-color

The colour science behind Gauge's renderer and effects. It depends on no other workspace crate and
covers Y'CbCr coefficients, SDR and HDR transfer functions, camera log curves, RGB gamuts,
colour-managed input (with tone and gamut mapping) and output, the grading signal, and LUT files.

## Units and primaries

Pictures are composited in linear light where **1.0 means reference white**. For SDR media that
is SDR white; for HDR it is **203 cd/m²**, the HDR Reference White of ITU-R BT.2408. Consequences:

* an SDR clip placed in an HDR sequence keeps its values (the BT.2408 SDR-in-HDR mapping);
* HDR highlights are simply values above 1.0;
* log footage decodes to scene-linear reflectance, so an 18 % grey card is 0.18.

The working primaries are BT.709 in every sequence, because Gauge's effects and colours are
defined in them. In an HDR sequence, colours beyond BT.709 survive as components below 0 or
above 1 (`InputTransform::extended`), and `HdrOutput` turns them back into a BT.2020 signal.

## Camera log curves

Every curve follows its manufacturer's published document. The documents use one of two signal
normalisations ("Domain" below): **CV**, the 10-bit code value divided by 1023 (full scale), or
**IRE**, video range scaled so that code 64 is 0 and code 940 is 1. Decoders already account for
the file's range flag; `log::signal_from_normalized` then converts their normalised value into
the curve's domain, which lets one formula serve both limited- and full-range files.

Decoding formulas (signal y → scene-linear x):

| Curve | Gamut | Domain | Decode | Source |
|---|---|---|---|---|
| Sony S-Log3 | S-Gamut3.Cine / S-Gamut3 | CV | y ≥ 171.2102946929/1023: x = 10^((1023y − 420)/261.5)·0.19 − 0.01; else x = (1023y − 95)·0.01125/(171.2102946929 − 95) | Sony, *Technical Summary for S-Gamut3.Cine/S-Log3 and S-Gamut3/S-Log3* (2014) |
| Panasonic V-Log | V-Gamut | CV | y < 0.181: x = (y − 0.125)/5.6; else x = 10^((y − d)/c) − b with b = 0.00873, c = 0.241514, d = 0.598206 | Panasonic, *V-Log/V-Gamut Reference Manual* (2014) |
| Canon Log 2 | Cinema Gamut | IRE | x' = ±(10^(±(y − 0.092864125)/0.24136077) − 1)/87.09937546, the sign set by y against 0.092864125; x = 0.9·x' (Canon's x is reflectance / 0.9) | Canon, *Canon Log Gamma Curves* white paper (2018) |
| Canon Log 3 | Cinema Gamut | IRE | y < 0.097465473: x' = −(10^((0.12783901 − y)/0.36726845) − 1)/14.98325; y ≤ 0.15277891: x' = (y − 0.12512219)/1.9754798; else x' = (10^((y − 0.12240537)/0.36726845) − 1)/14.98325; x = 0.9·x' | the same white paper |
| ARRI LogC3 (EI 800) | ARRI Wide Gamut 3 | CV | y > e·cut + f: x = (10^((y − d)/c) − b)/a; else x = (y − f)/e; cut 0.010591, a 5.555556, b 0.052272, c 0.247190, d 0.385537, e 5.367655, f 0.092809 | ARRI, *ALEXA Log C Curve — Usage in VFX* (2017), EI 800 row |
| ARRI LogC4 | ARRI Wide Gamut 4 | CV | a = (2¹⁸ − 16)/117.45, b = 928/1023, c = 95/1023, s = 7·ln2·2^(7 − 14c/b)/(a·b), t = (2^(6 − 14c/b) − 64)/a; y ≥ 0: x = (2^(14(y − c)/b + 6) − 64)/a; else x = y·s + t | ARRI, *ARRI LogC4 Logarithmic Color Space — Specification* (2022) |
| Apple Log | BT.2020 | IRE | R0 = −0.05641088, Rt = 0.01, c = 47.28711236, β = 0.00964052, γ = 0.08550479, δ = 0.69336945; P ≥ c(Rt − R0)²: x = 2^((P − δ)/γ) − β; else x = √(P/c) + R0 | Apple, *Apple Log Profile* white paper (2023) |
| DJI D-Log | D-Gamut | CV | y ≤ 0.14: x = (y − 0.0929)/6.025; else x = (10^(3.89616y − 2.27752) − 0.0108)/0.9892 | DJI, *White Paper on D-Log and D-Gamut of DJI Cinema Color System* (2017) |
| Fujifilm F-Log | F-Gamut (the BT.2020 primaries) | CV | y ≥ cut2: x = 10^((y − d)/c)/a − b/a; else x = (y − f)/e; a 0.555556, b 0.009468, c 0.344676, d 0.790453, e 8.735631, f 0.092864, cut1 0.00089, cut2 0.100537775223865 | Fujifilm, *GFX ETERNA Technical Guide – White Paper* v1.01 (2026), F-Log conversion formula (as in the F-Log data sheet) |
| Fujifilm F-Log2 / F-Log2 C | F-Gamut / F-Gamut C (R 0.7347, 0.2653; G 0.0263, 0.9737; B 0.1173, −0.0224) | CV | same form; a 5.555556, b 0.064829, c 0.245281, d 0.384316, e 8.799461, f 0.092864, cut1 0.000889, cut2 0.100686685370811 | the same document, F-Log2 C / F-Log2 conversion formula |

Encoding uses the exact inverses those documents give. DJI **D-Log M** is not supported: DJI
publishes only conversion LUTs for it, not a formula, and Gauge does not reverse-engineer curves
from third-party LUTs. (Re-checked in October 2026: DJI's white papers still cover only D-Log /
D-Gamut, so interpret D-Log M footage with a LUT.)

Gamut primaries, x/y, all with a D65 white:

| Gamut | Source | R | G | B |
|---|---|---|---|---|
| BT.709 | ITU-R BT.709-6 | 0.640, 0.330 | 0.300, 0.600 | 0.150, 0.060 |
| BT.2020 | ITU-R BT.2020-2 | 0.708, 0.292 | 0.170, 0.797 | 0.131, 0.046 |
| P3 D65 | SMPTE EG 432-1 | 0.680, 0.320 | 0.265, 0.690 | 0.150, 0.060 |
| S-Gamut3.Cine | Sony technical summary | 0.766, 0.275 | 0.225, 0.800 | 0.089, −0.087 |
| S-Gamut3 | Sony technical summary | 0.730, 0.280 | 0.140, 0.855 | 0.100, −0.050 |
| V-Gamut | Panasonic reference manual | 0.730, 0.280 | 0.165, 0.840 | 0.100, −0.030 |
| Cinema Gamut | Canon white paper | 0.740, 0.270 | 0.170, 1.140 | 0.080, −0.100 |
| ARRI Wide Gamut 3 | ARRI Log C document | 0.6840, 0.3130 | 0.2210, 0.8480 | 0.0861, −0.1020 |
| ARRI Wide Gamut 4 | ARRI LogC4 specification | 0.7347, 0.2653 | 0.1424, 0.8576 | 0.0991, −0.0308 |
| D-Gamut | DJI white paper | 0.71, 0.31 | 0.21, 0.88 | 0.09, −0.08 |

The RGB ↔ XYZ matrices are computed from these chromaticities as SMPTE RP 177 normalised primary
matrices.

## HDR transfer functions

* **PQ** (SMPTE ST 2084 / BT.2100) decodes to absolute cd/m², which is then divided by 203.
* **HLG** (ARIB STD-B67 / BT.2100): the inverse OETF gives scene light, the BT.2100 OOTF
  `Fd = Lw·Ys^(γ−1)·E` (Lw = 1000 cd/m², γ = 1.2, Ys the BT.2020 luminance) gives display light,
  and that is divided by 203. A 75 % HLG signal therefore lands on reference white, as BT.2408
  intends. Writing HLG applies the inverse OOTF and then the OETF.

## Tone mapping into SDR

HDR and log sources entering a Rec. 709 working space are tone mapped while **Auto Tone Map
Media** is on (it is by default), using the **ITU-R BT.2390 EETF**:

1. take m = max(R, G, B) in working units, convert it to cd/m² (×203), PQ-encode it, and divide
   by the PQ value of the source peak;
2. with maxLum = PQ(target peak)/PQ(source peak) and the knee KS = 1.5·maxLum − 0.5, values below
   KS pass unchanged and a Hermite spline maps the rest onto [KS, maxLum];
3. multiply R, G and B by m'/m, which leaves hue and saturation alone.

The source peak is the content's mastering peak for PQ when known (1000 cd/m² otherwise),
1000 cd/m² for HLG, and for log footage the curve's own peak but at most 4000 cd/m², which keeps
the knee above mid grey. The target peak is 203 cd/m², SDR white, so HDR reference white ends
up near 0.79 linear (about 90 % on the sRGB curve).

## The grading signal (`grade`)

Lumetri's controls act on a 0…1 signal, which `GradeSpace` derives from the working space:

| Working space | Signal for working-linear `c` (1.0 = 203 cd/m² in HDR) | What 1.0 is |
|---|---|---|
| Rec. 709 | the sRGB curve, clamped back to 0…1 | SDR white |
| Rec. 2100 PQ | `PQ⁻¹(c·203/10000) / PQ⁻¹(W/10000)` (SMPTE ST 2084) | HDR White `W` cd/m² |
| Rec. 2100 HLG | `F = c·203/W`, `Y = BT.2020 luma(F)`, `E = F·Y^((1−γ)/γ)`, signal = HLG OETF(E), with γ = 1.2 + 0.42·log10(W/1000) (the BT.2100 inverse OOTF, note 5f) | display peak `W` |

`W` is Lumetri's HDR White (Basic Correction) or HDR Range (Curves), 1000 cd/m² by default.
Light above `W` becomes a signal above 1 and is kept: PQ up to 10 000 cd/m², HLG up to signal
1.5. Reference points: 100 / 203 / 1000 cd/m² are 0.508 / 0.581 / 0.752 of the plain PQ signal
(BT.2408); on a 1000 cd/m² HLG display 203 cd/m² is 0.75 and 26 cd/m² (an 18 % grey card) about
0.38 (BT.2408).

## HDR static metadata

`HdrMetadata` carries the mastering display's maximum and minimum luminance, MaxCLL and MaxFALL
(0 meaning unknown). It sets the tone-mapping source peak of PQ media: MaxCLL (the brightest pixel
in the content) when known, otherwise the mastering peak, clamped to 203…10 000 cd/m². With no
metadata, 1000 cd/m² is assumed.

## Gamut mapping

* **Camera gamuts wider than the working gamut** (on input) are compressed per channel towards
  the achromatic axis, in the manner of the ACES Reference Gamut Compression: each channel's
  distance d = (max − c)/max is kept below 0.8, and distances from 0.8 to 1.25 are squeezed into
  0.8–1.0 along a power-1.2 curve. Anything within 80 % of the boundary is left exactly as is.
* **Display-referred wide-gamut input** (BT.2020, P3, PQ or HLG media in a narrower working
  gamut) and **output** (a BT.2020 working picture going to a BT.709 monitor or file) are handled
  by `desaturate_into_gamut`: a colour with a negative component is pulled towards its BT.709
  luminance only as far as needed to fit. In-gamut colours, such as BT.709 media in a
  wide-gamut sequence, come back unchanged.

## LUTs

* `.cube`: the published Cube LUT 1.0 text format — `TITLE`, `LUT_1D_SIZE` (2–65536),
  `LUT_3D_SIZE` (2–256), `DOMAIN_MIN`/`DOMAIN_MAX`, the older `LUT_1D_INPUT_RANGE` and
  `LUT_3D_INPUT_RANGE`, comments, and CRLF line ends. A file giving both sizes is a 1D shaper
  followed by a cube. Red varies fastest.
* `.3dl`: an optional `3DMESH` / `Mesh <in> <out>` header, the input mesh line (an uneven mesh
  becomes a 1D shaper), then `n³` integer rows with blue varying fastest. The output depth comes
  from the header or else from the largest value. Gauge writes 33-point files with a 10-bit mesh
  and 12-bit output.
* Cubes are interpolated **tetrahedrally**.

Gauge does not ship LUT files: its camera conversions are computed from the code in this crate.
