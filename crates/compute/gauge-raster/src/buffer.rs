//! Unified CPU pixel buffer ([`FrameBuffer`]) shared across raster, draw, effects, image,
//! tracking, and GPU upload/readback paths.
//!
//! Pixels are stored tightly packed in row-major premultiplied RGBA `f32` (`w * h * 4` floats,
//! 16 bytes/pixel, identical to `wgpu::TextureFormat::Rgba32Float`), tagged with their transfer
//! gauge ([`ColorEncoding::Linear`], [`ColorEncoding::SrgbEncoded`], or
//! [`ColorEncoding::RawData`]).

use crate::{transfer, Px};
use gauge_geom::{Affine, Rect};
use rayon::prelude::*;

/// Transfer-function gauge carried by a [`FrameBuffer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorEncoding {
    /// Premultiplied linear-light RGBA `f32` (compositor & GPU working space).
    #[default]
    Linear,
    /// Premultiplied sRGB-encoded RGBA `f32` (the raster effects that work on encoded values, and
    /// patch fill).
    SrgbEncoded,
    /// Non-color numeric data (normals, depth, UV, metallic/roughness, occlusion, precision,
    /// residual): bypasses sRGB transfer encoding/decoding on conversion and export.
    RawData,
}

/// Borrowed planes of a 10- or 12-bit little-endian planar Y'CbCr frame.
#[derive(Clone, Copy)]
pub struct Yuv16Planes<'a> {
    pub planes: [&'a [u8]; 3],
    pub strides: [usize; 3],
    pub size: (usize, usize),
    pub chroma_shift: (u32, u32),
    pub bits: u8,
    pub matrix: gauge_color::Matrix,
    pub full_range: bool,
}

/// The single canonical CPU pixel buffer across Gauge's compute and engine crates.
///
/// Always stores premultiplied RGBA `f32` in row-major order (`px.len() == w * h * 4`).
/// [`Self::pixels`] / [`Self::pixels_mut`] provide zero-copy `&[[f32; 4]]` views while
/// `&self.px` provides the flat `&[f32]` slice needed for GPU texture uploads.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameBuffer {
    pub w: usize,
    pub h: usize,
    /// Four floats a pixel, `w * h * 4` in all.
    pub px: Vec<f32>,
    /// Transfer-function gauge of [`Self::px`].
    pub encoding: ColorEncoding,
}

impl FrameBuffer {
    /// A transparent linear-light picture.
    pub fn new(w: usize, h: usize) -> Self {
        Self::with_encoding(w, h, ColorEncoding::Linear)
    }

    /// A transparent picture with an explicit [`ColorEncoding`].
    pub fn with_encoding(w: usize, h: usize, encoding: ColorEncoding) -> Self {
        Self {
            w,
            h,
            px: vec![0.0; w * h * 4],
            encoding,
        }
    }

    /// A linear-light picture of one premultiplied color.
    pub fn filled(w: usize, h: usize, color: Px) -> Self {
        Self::filled_with(w, h, color, ColorEncoding::Linear)
    }

    /// A picture of one premultiplied color with an explicit [`ColorEncoding`].
    pub fn filled_with(w: usize, h: usize, color: Px, encoding: ColorEncoding) -> Self {
        let mut image = Self::with_encoding(w, h, encoding);
        image.fill(color);
        image
    }

    /// Wrap an existing flat RGBA `f32` vector (`w * h * 4` floats) as a linear-light buffer.
    pub fn from_px(w: usize, h: usize, px: Vec<f32>) -> Self {
        Self::from_px_with(w, h, px, ColorEncoding::Linear)
    }

    /// Wrap an existing flat RGBA `f32` vector (`w * h * 4` floats) with an explicit encoding.
    pub fn from_px_with(w: usize, h: usize, px: Vec<f32>, encoding: ColorEncoding) -> Self {
        debug_assert_eq!(px.len(), w * h * 4);
        Self { w, h, px, encoding }
    }

    /// Width as `u32`, as GPU textures and the `u32`-sized raster APIs take it.
    #[inline]
    pub fn width(&self) -> u32 {
        self.w as u32
    }

    /// Height as `u32`, as GPU textures and the `u32`-sized raster APIs take it.
    #[inline]
    pub fn height(&self) -> u32 {
        self.h as u32
    }

    /// Dimensions `(w, h)`.
    #[inline]
    pub fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    /// Whether the buffer has zero area.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.w.min(self.h) == 0
    }

    /// Pixel index for `(x, y)` in [`Self::pixels`].
    #[inline]
    pub fn idx(&self, x: u32, y: u32) -> usize {
        y as usize * self.w + x as usize
    }

    /// Zero-copy slice of tightly packed RGBA `[f32; 4]` pixels.
    #[inline]
    pub fn pixels(&self) -> &[Px] {
        self.px.as_chunks::<4>().0
    }

    /// Zero-copy mutable slice of tightly packed RGBA `[f32; 4]` pixels.
    #[inline]
    pub fn pixels_mut(&mut self) -> &mut [Px] {
        self.px.as_chunks_mut::<4>().0
    }

    /// Zero-copy flat `f32` slice (`w * h * 4` floats, identical to `Rgba32Float`).
    #[inline]
    pub fn as_f32(&self) -> &[f32] {
        &self.px
    }

    /// Parallel mutable row iterator yielding `(y, &mut [[f32; 4]])`.
    pub fn rows_mut(&mut self) -> impl IndexedParallelIterator<Item = (usize, &mut [Px])> {
        let w = self.w.max(1);
        self.pixels_mut().par_chunks_mut(w).enumerate()
    }

    /// Every pixel made one premultiplied color, by a few cores, each a part of the picture.
    /// One core took longer than drawing a plain frame with the picture. Memory takes it only
    /// so fast, though, which a few cores reach: a row to each core made a render, with its
    /// other frames and its encoder at work, slower than one core did, and four cores left a
    /// frame drawn alone waiting on them.
    pub fn fill(&mut self, color: Px) {
        const PARTS: usize = 8;
        let part = (self.px.len().div_ceil(PARTS).div_ceil(4) * 4).max(4);
        self.px.par_chunks_mut(part).for_each(|part| {
            for pixel in part.as_chunks_mut::<4>().0 {
                *pixel = color;
            }
        });
    }

    // ------------------------------------------------------------------ gauge transitions

    /// Convert premultiplied linear-light pixels to premultiplied sRGB-encoded pixels in place
    /// (zero allocation). No-op when already [`ColorEncoding::SrgbEncoded`] or
    /// [`ColorEncoding::RawData`].
    pub fn encode_srgb_in_place(&mut self) {
        match self.encoding {
            ColorEncoding::SrgbEncoded | ColorEncoding::RawData => return,
            ColorEncoding::Linear => {}
        }
        self.pixels_mut().par_iter_mut().for_each(|pixel| {
            let a = pixel[3];
            *pixel = if a <= 1e-6 {
                [0.0; 4]
            } else {
                let channel = |c: f32| transfer::to_encoded(c / a) * a;
                [channel(pixel[0]), channel(pixel[1]), channel(pixel[2]), a]
            };
        });
        self.encoding = ColorEncoding::SrgbEncoded;
    }

    /// Convert premultiplied sRGB-encoded pixels to premultiplied linear-light pixels in place
    /// (zero allocation). No-op when already [`ColorEncoding::Linear`] or
    /// [`ColorEncoding::RawData`].
    pub fn decode_linear_in_place(&mut self) {
        match self.encoding {
            ColorEncoding::Linear | ColorEncoding::RawData => return,
            ColorEncoding::SrgbEncoded => {}
        }
        self.pixels_mut().par_iter_mut().for_each(|pixel| {
            let a = pixel[3];
            *pixel = if a <= 1e-6 {
                [0.0; 4]
            } else {
                let channel = |c: f32| transfer::to_linear(c / a) * a;
                [channel(pixel[0]), channel(pixel[1]), channel(pixel[2]), a]
            };
        });
        self.encoding = ColorEncoding::Linear;
    }

    /// Owned zero-allocation conversion to [`ColorEncoding::SrgbEncoded`] (passthrough for
    /// [`ColorEncoding::RawData`]).
    pub fn into_srgb_encoded(mut self) -> Self {
        self.encode_srgb_in_place();
        self
    }

    /// Borrowed conversion to [`ColorEncoding::SrgbEncoded`] (clones if already sRGB-encoded or
    /// [`ColorEncoding::RawData`]).
    pub fn to_srgb_encoded(&self) -> Self {
        match self.encoding {
            ColorEncoding::SrgbEncoded | ColorEncoding::RawData => return self.clone(),
            ColorEncoding::Linear => {}
        }
        let mut out = Self::with_encoding(self.w, self.h, ColorEncoding::SrgbEncoded);
        out.pixels_mut()
            .par_iter_mut()
            .zip(self.pixels().par_iter())
            .for_each(|(dst, linear)| {
                let a = linear[3];
                *dst = if a <= 1e-6 {
                    [0.0; 4]
                } else {
                    let channel = |c: f32| transfer::to_encoded(c / a) * a;
                    [
                        channel(linear[0]),
                        channel(linear[1]),
                        channel(linear[2]),
                        a,
                    ]
                };
            });
        out
    }

    /// Owned zero-allocation conversion to [`ColorEncoding::Linear`] (passthrough for
    /// [`ColorEncoding::RawData`]).
    pub fn into_linear(mut self) -> Self {
        self.decode_linear_in_place();
        self
    }

    /// Borrowed conversion to [`ColorEncoding::Linear`] (clones if already linear or
    /// [`ColorEncoding::RawData`]).
    pub fn to_linear(&self) -> Self {
        match self.encoding {
            ColorEncoding::Linear | ColorEncoding::RawData => return self.clone(),
            ColorEncoding::SrgbEncoded => {}
        }
        let mut out = Self::with_encoding(self.w, self.h, ColorEncoding::Linear);
        out.pixels_mut()
            .par_iter_mut()
            .zip(self.pixels().par_iter())
            .for_each(|(dst, encoded)| {
                let a = encoded[3];
                *dst = if a <= 1e-6 {
                    [0.0; 4]
                } else {
                    let channel = |c: f32| transfer::to_linear(c / a) * a;
                    [
                        channel(encoded[0]),
                        channel(encoded[1]),
                        channel(encoded[2]),
                        a,
                    ]
                };
            });
        out
    }

    /// Owned zero-allocation conversion to [`ColorEncoding::Linear`] clamping alpha to `[0, 1]`.
    /// When decoding from [`ColorEncoding::SrgbEncoded`], RGB is zeroed for `alpha <= 1e-6`
    /// (matching [`Self::decode_srgb_into_linear`] on an identity offset/scale rectangle).
    /// [`ColorEncoding::RawData`] clamps alpha without applying any transfer curve.
    pub fn into_linear_clamped(mut self) -> Self {
        let decode = match self.encoding {
            ColorEncoding::SrgbEncoded => true,
            ColorEncoding::Linear | ColorEncoding::RawData => false,
        };
        self.pixels_mut().par_iter_mut().for_each(|pixel| {
            let alpha = pixel[3].clamp(0.0, 1.0);
            if decode {
                let channel = |c: f32| {
                    if alpha <= 1e-6 {
                        0.0
                    } else {
                        transfer::to_linear(c / alpha) * alpha
                    }
                };
                *pixel = [
                    channel(pixel[0]),
                    channel(pixel[1]),
                    channel(pixel[2]),
                    alpha,
                ];
            } else {
                pixel[3] = alpha;
            }
        });
        if self.encoding != ColorEncoding::RawData {
            self.encoding = ColorEncoding::Linear;
        }
        self
    }

    /// Resample this buffer back into a linear-light `dst` rectangle using nearest-neighbour
    /// lookup at `(x * ratio + offset[0], y * ratio + offset[1])`, decoding from
    /// [`ColorEncoding::SrgbEncoded`] when needed.
    pub fn decode_srgb_into_linear(&self, dst: &mut Self, offset: [f64; 2], ratio: f64) {
        let out_enc = match self.encoding {
            ColorEncoding::RawData => ColorEncoding::RawData,
            ColorEncoding::Linear | ColorEncoding::SrgbEncoded => ColorEncoding::Linear,
        };
        if dst.w == 0 || dst.h == 0 {
            dst.encoding = out_enc;
            return;
        }
        let decode = match self.encoding {
            ColorEncoding::SrgbEncoded => true,
            ColorEncoding::Linear | ColorEncoding::RawData => false,
        };
        let (bw, bh) = (self.w as i64, self.h as i64);
        let src_pixels = self.pixels();
        let width = dst.w;
        dst.pixels_mut()
            .par_iter_mut()
            .enumerate()
            .for_each(|(index, out)| {
                let (x, y) = ((index % width) as f64, (index / width) as f64);
                let column = (x * ratio + offset[0]).round() as i64;
                let row = (y * ratio + offset[1]).round() as i64;
                let pixel = if (0..bw).contains(&column) && (0..bh).contains(&row) {
                    src_pixels
                        .get((row * bw + column) as usize)
                        .copied()
                        .unwrap_or([0.0; 4])
                } else {
                    [0.0; 4]
                };
                let alpha = pixel[3].clamp(0.0, 1.0);
                if decode {
                    let channel = |c: f32| {
                        if alpha <= 1e-6 {
                            0.0
                        } else {
                            transfer::to_linear(c / alpha) * alpha
                        }
                    };
                    *out = [
                        channel(pixel[0]),
                        channel(pixel[1]),
                        channel(pixel[2]),
                        alpha,
                    ];
                } else {
                    *out = [pixel[0], pixel[1], pixel[2], alpha];
                }
            });
        dst.encoding = out_enc;
    }

    // ------------------------------------------------------------------ byte / bit-depth I/O

    /// Straight 16-bit little-endian RGBA, `stride` bytes a row, with each pixel's code values
    /// (0..1) taken into linear light by `convert`. Opaque unless `alpha` says the picture's
    /// transparency counts.
    pub fn from_rgba16(
        rgba: &[u8],
        (w, h): (usize, usize),
        stride: usize,
        alpha: bool,
        convert: impl Fn([f32; 3]) -> [f32; 3] + Sync,
    ) -> Self {
        let mut image = Self::new(w, h);
        if w == 0 || h == 0 {
            return image;
        }
        image
            .px
            .par_chunks_mut(w * 4)
            .enumerate()
            .for_each(|(y, row)| {
                let line = &rgba[y * stride..y * stride + w * 8];
                for (pixel, bytes) in row
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(line.as_chunks::<8>().0.iter())
                {
                    let code = |at: usize| {
                        f32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]])) / 65535.0
                    };
                    let a = if alpha { code(6) } else { 1.0 };
                    let [r, g, b] = convert([code(0), code(2), code(4)]);
                    pixel.copy_from_slice(&[r * a, g * a, b * a, a]);
                }
            });
        image
    }

    /// Deep (10- or 12-bit little-endian) planar Y'CbCr frames decoded directly to linear light
    /// using ITU-R BT.601 / BT.709 / BT.2020 coefficients matching `planes.wgsl::planes_codes`.
    ///
    /// Decoding planar 10/12-bit YUV directly avoids `libswscale`'s ~255/256 limited-range
    /// 10-to-16-bit scaling bias and yields bit-exact CPU/GPU parity on HDR PQ/HLG footage.
    pub fn from_yuv16(yuv: Yuv16Planes<'_>, convert: impl Fn([f32; 3]) -> [f32; 3] + Sync) -> Self {
        let (w, h) = yuv.size;
        let mut image = Self::new(w, h);
        if w == 0 || h == 0 {
            return image;
        }
        let (kr, kb) = yuv.matrix.kr_kb();
        let kg = 1.0 - kr - kb;
        let step = 2f32.powi(i32::from(yuv.bits) - 8);
        let top = 2f32.powi(i32::from(yuv.bits)) - 1.0;
        let (luma_from, luma_span, chroma_span) = if yuv.full_range {
            (0.0, top, top)
        } else {
            (16.0 * step, 219.0 * step, 224.0 * step)
        };
        let chroma_mid = 128.0 * step;
        let mix_rv = 2.0 * (1.0 - kr);
        let mix_gu = 2.0 * (1.0 - kb) * kb / kg;
        let mix_gv = 2.0 * (1.0 - kr) * kr / kg;
        let mix_bu = 2.0 * (1.0 - kb);
        let (across, down) = yuv.chroma_shift;
        let [py, pcb, pcr] = yuv.planes;
        let [sy, scb, scr] = yuv.strides;

        let read_u16 = |plane: &[u8], off: usize| -> f32 {
            f32::from(u16::from_le_bytes([plane[off], plane[off + 1]]))
        };

        image
            .px
            .par_chunks_mut(w * 4)
            .enumerate()
            .for_each(|(y, row)| {
                let y_off = y * sy;
                let cy = y >> down;
                let cb_off = cy * scb;
                let cr_off = cy * scr;
                for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let cx = x >> across;
                    let lv = (read_u16(py, y_off + x * 2) - luma_from) / luma_span;
                    let bv = (read_u16(pcb, cb_off + cx * 2) - chroma_mid) / chroma_span;
                    let rv = (read_u16(pcr, cr_off + cx * 2) - chroma_mid) / chroma_span;
                    let r = (lv + mix_rv * rv).clamp(0.0, 1.0);
                    let g = (lv - mix_gu * bv - mix_gv * rv).clamp(0.0, 1.0);
                    let b = (lv + mix_bu * bv).clamp(0.0, 1.0);
                    // Match `planes.wgsl::planes_codes` (`round(rgb * 65535.0) / 65535.0`).
                    let quant = |v: f32| (v * 65535.0).round() / 65535.0;
                    let [lr, lg, lb] = convert([quant(r), quant(g), quant(b)]);
                    pixel.copy_from_slice(&[lr, lg, lb, 1.0]);
                }
            });
        image
    }

    /// Straight sRGB-encoded RGBA bytes, `stride` bytes a row, in linear
    /// light. Opaque unless `alpha` says the picture's transparency counts.
    pub fn from_rgba8(rgba: &[u8], w: usize, h: usize, stride: usize, alpha: bool) -> Self {
        let decode = transfer::decode_table();
        let mut image = Self::new(w, h);
        if w == 0 || h == 0 {
            return image;
        }
        image
            .px
            .par_chunks_mut(w * 4)
            .enumerate()
            .for_each(|(y, row)| {
                let line = &rgba[y * stride..y * stride + w * 4];
                for (pixel, bytes) in row
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(line.as_chunks::<4>().0.iter())
                {
                    let a = if alpha {
                        f32::from(bytes[3]) / 255.0
                    } else {
                        1.0
                    };
                    pixel[0] = decode[usize::from(bytes[0])] * a;
                    pixel[1] = decode[usize::from(bytes[1])] * a;
                    pixel[2] = decode[usize::from(bytes[2])] * a;
                    pixel[3] = a;
                }
            });
        image
    }

    /// The picture over black as straight sRGB-encoded RGBA bytes, opaque.
    /// Converts from [`ColorEncoding::SrgbEncoded`] to linear light first if needed.
    pub fn to_rgba8_over_black(&self) -> Vec<u8> {
        if self.is_empty() {
            return Vec::new();
        }
        let raw = match self.encoding {
            ColorEncoding::SrgbEncoded => return self.to_linear().to_rgba8_over_black(),
            ColorEncoding::Linear => false,
            ColorEncoding::RawData => true,
        };
        let mut out = vec![0u8; self.w * self.h * 4];
        out.par_chunks_mut(self.w * 4)
            .zip(self.px.par_chunks(self.w * 4))
            .for_each(|(out, row)| {
                for (bytes, pixel) in out
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(row.as_chunks::<4>().0.iter())
                {
                    if raw {
                        let q = |v: f32| {
                            if v.is_nan() {
                                0
                            } else {
                                (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                            }
                        };
                        bytes[0] = q(pixel[0]);
                        bytes[1] = q(pixel[1]);
                        bytes[2] = q(pixel[2]);
                    } else {
                        bytes[0] = transfer::encode(pixel[0]);
                        bytes[1] = transfer::encode(pixel[1]);
                        bytes[2] = transfer::encode(pixel[2]);
                    }
                    bytes[3] = 255;
                }
            });
        out
    }

    /// The brightest value any pixel holds.
    pub fn peak(&self) -> f32 {
        self.pixels()
            .par_iter()
            .map(|pixel| pixel[0].max(pixel[1]).max(pixel[2]))
            .reduce(|| 0.0, f32::max)
    }

    /// The lowest value any pixel holds, as a straight color: below 0 for a color BT.709 cannot hold.
    pub fn floor(&self) -> f32 {
        debug_assert_eq!(
            self.encoding,
            ColorEncoding::Linear,
            "floor expects linear-light pixels"
        );
        self.pixels()
            .par_iter()
            .map(|pixel| {
                let lowest = pixel[0].min(pixel[1]).min(pixel[2]);
                if pixel[3] > 0.0 {
                    lowest / pixel[3]
                } else {
                    lowest.min(0.0)
                }
            })
            .reduce(|| 0.0, f32::min)
    }

    /// This picture over black as 16-bit little-endian RGBA with `signal` making each pixel's code
    /// values, 0 to 1, for an HDR master.
    /// Converts from [`ColorEncoding::SrgbEncoded`] to linear light first if needed; non-color
    /// [`ColorEncoding::RawData`] buffers bypass `signal` and quantize straight linearly.
    pub fn to_signal16_over_black(&self, signal: impl Fn([f32; 3]) -> [f32; 3] + Sync) -> Vec<u8> {
        if self.is_empty() {
            return Vec::new();
        }
        match self.encoding {
            ColorEncoding::SrgbEncoded => return self.to_linear().to_signal16_over_black(signal),
            ColorEncoding::RawData => return self.to_rgba16_over_black(),
            ColorEncoding::Linear => {}
        }
        let mut out = vec![0u8; self.w * self.h * 8];
        out.par_chunks_mut(self.w * 8)
            .zip(self.px.par_chunks(self.w * 4))
            .for_each(|(out, row)| {
                for (bytes, pixel) in out
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip(row.as_chunks::<4>().0.iter())
                {
                    let clean = |v: f32| if v.is_nan() { 0.0 } else { v };
                    let codes = signal([clean(pixel[0]), clean(pixel[1]), clean(pixel[2])]);
                    for (channel, value) in codes.into_iter().enumerate() {
                        let code = (value.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                        bytes[channel * 2..channel * 2 + 2].copy_from_slice(&code.to_le_bytes());
                    }
                    bytes[6..8].copy_from_slice(&u16::MAX.to_le_bytes());
                }
            });
        out
    }

    /// This picture over black as 16-bit little-endian sRGB-encoded RGBA (or straight linear 16-bit
    /// for [`ColorEncoding::RawData`]), for a master that keeps more than 8 bits.
    /// Converts from [`ColorEncoding::SrgbEncoded`] to linear light first if needed.
    pub fn to_rgba16_over_black(&self) -> Vec<u8> {
        if self.is_empty() {
            return Vec::new();
        }
        let raw = match self.encoding {
            ColorEncoding::SrgbEncoded => return self.to_linear().to_rgba16_over_black(),
            ColorEncoding::Linear => false,
            ColorEncoding::RawData => true,
        };
        let mut out = vec![0u8; self.w * self.h * 8];
        out.par_chunks_mut(self.w * 8)
            .zip(self.px.par_chunks(self.w * 4))
            .for_each(|(out, row)| {
                for (bytes, pixel) in out
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip(row.as_chunks::<4>().0.iter())
                {
                    for channel in 0..3 {
                        let value = if pixel[channel].is_nan() {
                            0.0
                        } else {
                            pixel[channel].clamp(0.0, 1.0)
                        };
                        let encoded = if raw {
                            value
                        } else {
                            transfer::linear_to_srgb(value)
                        };
                        let code = (encoded * 65535.0 + 0.5) as u16;
                        bytes[channel * 2..channel * 2 + 2].copy_from_slice(&code.to_le_bytes());
                    }
                    bytes[6..8].copy_from_slice(&u16::MAX.to_le_bytes());
                }
            });
        out
    }

    // ------------------------------------------------------------------ pixel access & sampling

    /// The pixel at column `x`, row `y` (which must be inside the picture).
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> Px {
        self.pixels()[x + y * self.w]
    }

    #[inline]
    pub fn set(&mut self, x: u32, y: u32, px: Px) {
        let i = self.idx(x, y);
        self.pixels_mut()[i] = px;
    }

    /// The pixel at `x`, `y`, the nearest edge pixel outside the picture.
    #[inline]
    pub fn get_clamped(&self, x: isize, y: isize) -> Px {
        if self.is_empty() {
            return [0.0; 4];
        }
        self.get(clamp_into(x, self.w), clamp_into(y, self.h))
    }

    /// The pixel at `x`, `y`, transparent outside the picture.
    #[inline]
    pub fn get_or_clear(&self, x: isize, y: isize) -> Px {
        match (usize::try_from(x), usize::try_from(y)) {
            (Ok(col), Ok(row)) if col < self.w && row < self.h => self.get(col, row),
            _ => [0.0; 4],
        }
    }

    /// The four pixels around a sample whose upper-left neighbour is `(col, row)`, read by `read`:
    /// upper left, upper right, lower left, lower right.
    #[inline]
    fn quad(&self, col: isize, row: isize, read: impl Fn(&Self, isize, isize) -> Px) -> [Px; 4] {
        [
            read(self, col, row),
            read(self, col + 1, row),
            read(self, col, row + 1),
            read(self, col + 1, row + 1),
        ]
    }

    /// Bilinear sample at continuous `f32` pixel coordinates (pixel centers at
    /// +0.5), transparent outside.
    #[inline]
    pub fn sample_bilinear(&self, x: f32, y: f32) -> Px {
        let ((col, tx), (row, ty)) = (cell_f32(x), cell_f32(y));
        blend_quad(self.quad(col, row, Self::get_or_clear), tx, ty)
    }

    /// Bilinear sample at continuous `f32` coordinates, nearest edge pixel outside.
    #[inline]
    pub fn sample_bilinear_clamped(&self, x: f32, y: f32) -> Px {
        if self.is_empty() {
            return [0.0; 4];
        }
        // Pulling the position inside the outermost pixel centres first makes every read land
        // inside the picture.
        let gx = (x - 0.5).clamp(0.0, self.w as f32 - 1.0);
        let gy = (y - 0.5).clamp(0.0, self.h as f32 - 1.0);
        let (col, row) = (gx.floor() as usize, gy.floor() as usize);
        let (next_col, next_row) = ((col + 1).min(self.w - 1), (row + 1).min(self.h - 1));
        let quad = [
            self.get(col, row),
            self.get(next_col, row),
            self.get(col, next_row),
            self.get(next_col, next_row),
        ];
        blend_quad(quad, gx - col as f32, gy - row as f32)
    }

    /// Bilinear sample at continuous `f64` pixel coordinates (pixel centres at +0.5), the
    /// fraction between pixels kept in `f64` until the blend; transparent outside.
    #[inline]
    pub fn sample_bilinear_f64(&self, x: f64, y: f64) -> Px {
        let ((col, tx), (row, ty)) = (cell_f64(x), cell_f64(y));
        blend_quad(self.quad(col, row, Self::get_or_clear), tx, ty)
    }

    /// Bilinear sample at continuous `f64` coordinates with edge pixels repeated outside.
    #[inline]
    pub fn sample_bilinear_clamped_f64(&self, x: f64, y: f64) -> Px {
        let ((col, tx), (row, ty)) = (cell_f64(x), cell_f64(y));
        blend_quad(self.quad(col, row, Self::get_clamped), tx, ty)
    }

    // ------------------------------------------------------------------ resampling & blending

    /// This picture drawn into a transparent `w` × `h` one through `m`,
    /// which maps its pixels to the new picture's: bilinear, from a picture
    /// halved first while `m` shrinks it to under half.
    pub fn transformed(&self, w: usize, h: usize, m: &Affine) -> Self {
        self.transformed_within(w, h, m, Rect::new(0.0, 0.0, self.w as f64, self.h as f64))
    }

    /// [`Self::transformed`] of only `rect` of this picture (a crop, in
    /// its pixels). Colors are sampled inside it, its edge pixels carrying
    /// on past it, and each new pixel is covered by as much of it as falls
    /// in the pixel, so its edges are sharp and antialiased wherever they
    /// land, without a dark fringe.
    pub fn transformed_within(&self, w: usize, h: usize, m: &Affine, rect: Rect) -> Self {
        let mut out = Self::with_encoding(w, h, self.encoding);
        if w == 0 || h == 0 {
            return out;
        }
        let Some(placement) = self.placement(w, h, m, rect) else {
            return out;
        };
        out.px
            .par_chunks_mut(w * 4)
            .enumerate()
            .skip(placement.at.rows.start)
            .take(placement.at.rows.len())
            .for_each(|(y, row)| {
                for x in placement.at.columns.clone() {
                    if let Some(sample) = placement.sample(x, y) {
                        row[x * 4..x * 4 + 4].copy_from_slice(&sample);
                    }
                }
            });
        out
    }

    /// How this picture lands in a `w` × `h` one through `m`, cropped to
    /// `rect`, to sample it there; none where it lands nowhere.
    pub fn placement(&self, w: usize, h: usize, m: &Affine, rect: Rect) -> Option<Placement<'_>> {
        m.inverse()?;
        if rect.w <= 0.0 || rect.h <= 0.0 || self.w == 0 || self.h == 0 {
            return None;
        }
        if !Landing::halves((self.w, self.h), m) {
            return Some(Placement {
                image: std::borrow::Cow::Borrowed(self),
                at: Landing::new((self.w, self.h), (w, h), m, rect)?,
            });
        }
        // Shrinking to under half: from a picture halved first, and halved again for as long
        // as it still shrinks so. The last of them is the one placed, and is handed over as
        // it is: a copy of it was a picture written twice.
        let halved = |m: &Affine, rect: Rect| {
            (
                m.then_apply(&Affine::scale(2.0, 2.0)),
                Rect::new(rect.x / 2.0, rect.y / 2.0, rect.w / 2.0, rect.h / 2.0),
            )
        };
        let mut half = self.downsample2();
        let (mut m, mut rect) = halved(m, rect);
        loop {
            m.inverse()?;
            if rect.w <= 0.0 || rect.h <= 0.0 || half.w == 0 || half.h == 0 {
                return None;
            }
            if !Landing::halves((half.w, half.h), &m) {
                break;
            }
            half = half.downsample2();
            (m, rect) = halved(&m, rect);
        }
        let at = Landing::new((half.w, half.h), (w, h), &m, rect)?;
        Some(Placement {
            image: std::borrow::Cow::Owned(half),
            at,
        })
    }

    /// How this picture lands in a `w` × `h` one through `m` using mip-assisted anisotropic EWA
    /// matching `gauge_gpu::Frame::composite_ewa`: halved [`EwaFootprint::halvings`] times,
    /// falling back identically to [`Self::placement`]'s unhalved landing where `m` does not
    /// shrink it ([`EwaFootprint::minifies`]).
    pub fn placement_ewa(
        &self,
        w: usize,
        h: usize,
        m: &Affine,
        rect: Rect,
    ) -> Option<Placement<'_>> {
        let footprint = EwaFootprint::of(m)?;
        if rect.w <= 0.0 || rect.h <= 0.0 || self.w == 0 || self.h == 0 {
            return None;
        }
        if !footprint.minifies() {
            return Some(Placement {
                image: std::borrow::Cow::Borrowed(self),
                at: Landing::new((self.w, self.h), (w, h), m, rect)?,
            });
        }
        let mut cur_m = *m;
        let mut cur_rect = rect;
        let mut mip_img: Option<Self> = None;
        for _ in 0..footprint.halvings((self.w, self.h)) {
            let next = mip_img.as_ref().unwrap_or(self).downsample2();
            mip_img = Some(next);
            cur_m = cur_m.then_apply(&Affine::scale(2.0, 2.0));
            cur_rect = Rect::new(
                cur_rect.x / 2.0,
                cur_rect.y / 2.0,
                cur_rect.w / 2.0,
                cur_rect.h / 2.0,
            );
        }
        let (sw, sh) = mip_img.as_ref().map_or((self.w, self.h), |p| (p.w, p.h));
        let at = Landing::new((sw, sh), (w, h), &cur_m, cur_rect)?;
        Some(Placement {
            image: match mip_img {
                Some(img) => std::borrow::Cow::Owned(img),
                None => std::borrow::Cow::Borrowed(self),
            },
            at,
        })
    }

    /// The picture at half its size, each pixel the mean of four, preserving [`Self::encoding`].
    pub fn downsample2(&self) -> Self {
        let mut half = Self::with_encoding((self.w / 2).max(1), (self.h / 2).max(1), self.encoding);
        half.rows_mut().for_each(|(row, line)| {
            let top = 2 * row as isize;
            for (col, out) in line.iter_mut().enumerate() {
                let [nw, ne, sw, se] = self.quad(2 * col as isize, top, Self::get_clamped);
                *out = std::array::from_fn(|k| (nw[k] + ne[k] + sw[k] + se[k]) * 0.25);
            }
        });
        half
    }

    /// `self × (1 − t) + other × t`, a cross-fade of premultiplied pictures
    /// of one size.
    pub fn lerp(mut self, other: &Self, t: f32) -> Self {
        if (other.w, other.h) != (self.w, self.h) {
            return self;
        }
        debug_assert_eq!(
            self.encoding, other.encoding,
            "lerp requires matching ColorEncoding"
        );
        self.px
            .iter_mut()
            .zip(&other.px)
            .for_each(|(mine, theirs)| *mine += (theirs - *mine) * t);
        self
    }

    /// Keep `coverage` of each pixel (one value a pixel).
    pub fn mul_coverage(&mut self, coverage: &[f32]) {
        self.pixels_mut()
            .par_iter_mut()
            .zip(coverage.par_iter())
            .for_each(|(pixel, &covered)| {
                for value in pixel {
                    *value *= covered;
                }
            });
    }

    /// Change each pixel's straight color, in its current encoding, leaving its
    /// alpha; `f` also gets the pixel's column and row.
    pub fn map_rgb(&mut self, f: impl Fn([f32; 3], usize, usize) -> [f32; 3] + Sync) {
        let w = self.w;
        if w == 0 {
            return;
        }
        self.px
            .par_chunks_mut(w * 4)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let alpha = pixel[3];
                    if alpha <= 1e-6 {
                        continue;
                    }
                    let [r, g, b] = f([pixel[0] / alpha, pixel[1] / alpha, pixel[2] / alpha], x, y);
                    pixel[0] = r * alpha;
                    pixel[1] = g * alpha;
                    pixel[2] = b * alpha;
                }
            });
    }

    /// Change each pixel's straight sRGB-encoded color (0..1), for
    /// corrections written for encoded values.
    pub fn map_encoded(&mut self, f: impl Fn([f32; 3]) -> [f32; 3] + Sync) {
        match self.encoding {
            ColorEncoding::Linear => {
                self.map_rgb(|rgb, _, _| f(rgb.map(transfer::to_encoded)).map(transfer::to_linear));
            }
            ColorEncoding::SrgbEncoded | ColorEncoding::RawData => {
                self.map_rgb(|rgb, _, _| f(rgb));
            }
        }
    }
}

/// `i` pulled into `0..n` (`n` > 0).
#[inline]
fn clamp_into(i: isize, n: usize) -> usize {
    i.clamp(0, n as isize - 1) as usize
}

/// The pixel at or left of (above) a continuous `f32` coordinate's sample point, measured
/// between pixel centres, and how far the point is past its centre.
#[inline]
fn cell_f32(v: f32) -> (isize, f32) {
    let shifted = v - 0.5;
    let base = shifted.floor();
    (base as isize, shifted - base)
}

/// [`cell_f32`] for an `f64` coordinate; only the fraction is narrowed to `f32`.
#[inline]
fn cell_f64(v: f64) -> (isize, f32) {
    let shifted = v - 0.5;
    let base = shifted.floor();
    (base as isize, (shifted - base) as f32)
}

/// Bilinear blend of `[upper left, upper right, lower left, lower right]`: first across by `tx`,
/// then down by `ty`.
#[inline]
fn blend_quad(q: [Px; 4], tx: f32, ty: f32) -> Px {
    std::array::from_fn(|k| {
        let upper = q[0][k] + (q[1][k] - q[0][k]) * tx;
        let lower = q[2][k] + (q[3][k] - q[2][k]) * tx;
        upper + (lower - upper) * ty
    })
}

/// Where a picture lands in another: the numbers that place it, whichever
/// processor then samples it.
#[derive(Clone, Debug, PartialEq)]
pub struct Landing {
    /// The other picture's pixels to this one's.
    pub inverse: Affine,
    /// The part of this picture that shows, in its pixels.
    pub rect: Rect,
    /// Distances across and down this picture, in its pixels, over these,
    /// are distances in the other's.
    pub across: f64,
    pub down: f64,
    /// Colors come from the pixels inside the crop.
    pub lo: [f64; 2],
    pub hi: [f64; 2],
    /// The rows and columns of the other picture it can land on.
    pub rows: std::ops::Range<usize>,
    pub columns: std::ops::Range<usize>,
}

impl Landing {
    /// `rect` of a picture of `size` placed through `m`, its pixels to those
    /// of a picture of `canvas`. `None` when nothing can land.
    pub fn new(
        size: (usize, usize),
        canvas: (usize, usize),
        m: &Affine,
        rect: Rect,
    ) -> Option<Self> {
        let inverse = m.inverse()?;
        if rect.w <= 0.0 || rect.h <= 0.0 || size.0 == 0 || size.1 == 0 {
            return None;
        }
        let (w, h) = canvas;
        let bounds = m.bounds(&rect);
        let y0 = (bounds.y.floor().max(0.0) as usize).min(h);
        let y1 = (bounds.bottom().ceil().max(0.0) as usize).min(h);
        let x0 = (bounds.x.floor().max(0.0) as usize).min(w);
        let x1 = (bounds.right().ceil().max(0.0) as usize).min(w);
        Some(Self {
            inverse,
            rect,
            across: inverse.a.hypot(inverse.c).max(1e-12),
            down: inverse.b.hypot(inverse.d).max(1e-12),
            lo: [rect.x.floor().max(0.0), rect.y.floor().max(0.0)],
            hi: [
                rect.right().ceil().min(size.0 as f64),
                rect.bottom().ceil().min(size.1 as f64),
            ],
            rows: y0..y1.max(y0),
            columns: x0..x1.max(x0),
        })
    }

    /// Whether a picture of `size` placed through `m` shrinks to under half,
    /// and so is sampled from itself at half its size.
    pub fn halves(size: (usize, usize), m: &Affine) -> bool {
        let length = |p: f64, q: f64| (p * p + q * q).sqrt();
        let least_stretch = length(m.a, m.b).min(length(m.c, m.d)).max(1e-6);
        size.0 >= 4 && size.1 >= 4 && 1.0 / least_stretch >= 2.0
    }
}

/// A picture placed in another, sampled at the other's pixels.
pub struct Placement<'a> {
    image: std::borrow::Cow<'a, FrameBuffer>,
    pub at: Landing,
}

impl Placement<'_> {
    /// The premultiplied color at pixel `x`, `y` of the other picture, if
    /// any of this one covers it.
    #[inline]
    pub fn sample(&self, x: usize, y: usize) -> Option<Px> {
        let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
        let at = &self.at;
        let m = &at.inverse;
        let (u, v) = (m.a * px + m.c * py + m.e, m.b * px + m.d * py + m.f);
        let rect = &at.rect;
        let edge = |inside: f64, scale: f64| (inside / scale + 0.5).clamp(0.0, 1.0);
        let covered = edge(u - rect.x, at.across)
            * edge(rect.right() - u, at.across)
            * edge(v - rect.y, at.down)
            * edge(rect.bottom() - v, at.down);
        if covered <= 0.0 {
            return None;
        }
        let [lo_x, lo_y] = at.lo;
        let [hi_x, hi_y] = at.hi;
        let sample = self.image.sample_bilinear_clamped(
            u.clamp(lo_x + 0.5, (hi_x - 0.5).max(lo_x + 0.5)) as f32,
            v.clamp(lo_y + 0.5, (hi_y - 0.5).max(lo_y + 0.5)) as f32,
        );
        let covered = covered as f32;
        Some(sample.map(|value| value * covered))
    }

    /// Precompute per-placement EWA filter axes and tap counts matching
    /// `gauge-gpu/src/picture.wgsl::composite_ewa`.
    pub fn ewa_params(&self) -> EwaParams {
        let m = &self.at.inverse;
        let (ux, uy, vx, vy) = (m.a as f32, m.c as f32, m.b as f32, m.d as f32);
        let ga = ux * ux + vx * vx;
        let gb = ux * uy + vx * vy;
        let gc = uy * uy + vy * vy;
        let half_tr = 0.5 * (ga + gc);
        let diff = 0.5 * (ga - gc);
        let disc = (diff * diff + gb * gb).sqrt();
        let lambda_max = (half_tr + disc).max(0.0);
        let lambda_min = (half_tr - disc).max(0.0);
        if lambda_max <= 1.0001 {
            return EwaParams {
                active: false,
                major_uv: [0.0; 2],
                minor_uv: [0.0; 2],
                n_maj: 1,
                n_min: 1,
            };
        }
        let vmax = if gb.abs() > 1e-10 * (ga + gc).max(1.0) {
            let e1 = [lambda_max - gc, gb];
            let e2 = [gb, lambda_max - ga];
            let d1 = e1[0] * e1[0] + e1[1] * e1[1];
            let d2 = e2[0] * e2[0] + e2[1] * e2[1];
            let chosen = if d1 >= d2 { e1 } else { e2 };
            let inv_len = 1.0
                / (chosen[0] * chosen[0] + chosen[1] * chosen[1])
                    .max(1e-20)
                    .sqrt();
            [chosen[0] * inv_len, chosen[1] * inv_len]
        } else if gc > ga {
            [0.0, 1.0]
        } else {
            [1.0, 0.0]
        };
        let vmin = [-vmax[1], vmax[0]];
        EwaParams {
            active: true,
            major_uv: [ux * vmax[0] + uy * vmax[1], vx * vmax[0] + vy * vmax[1]],
            minor_uv: [ux * vmin[0] + uy * vmin[1], vx * vmin[0] + vy * vmin[1]],
            n_maj: lambda_max.sqrt().ceil().clamp(1.0, 8.0) as usize,
            n_min: lambda_min.sqrt().ceil().clamp(1.0, 2.0) as usize,
        }
    }

    /// Sample using anisotropic Heckbert EWA matching `gauge-gpu/src/picture.wgsl::composite_ewa`.
    #[inline]
    pub fn sample_ewa(&self, x: usize, y: usize, ewa: &EwaParams) -> Option<Px> {
        if !ewa.active {
            return self.sample(x, y);
        }
        let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
        let at = &self.at;
        let m = &at.inverse;
        let (u, v) = (m.a * px + m.c * py + m.e, m.b * px + m.d * py + m.f);
        let rect = &at.rect;
        let edge = |inside: f64, scale: f64| (inside / scale + 0.5).clamp(0.0, 1.0);
        let covered = edge(u - rect.x, at.across)
            * edge(rect.right() - u, at.across)
            * edge(v - rect.y, at.down)
            * edge(rect.bottom() - v, at.down);
        if covered <= 0.0 {
            return None;
        }
        let x_lo = (at.lo[0] + 0.5) as f32;
        let x_hi = ((at.hi[0] - 0.5) as f32).max(x_lo);
        let y_lo = (at.lo[1] + 0.5) as f32;
        let y_hi = ((at.hi[1] - 0.5) as f32).max(y_lo);
        let (uf, vf) = (u as f32, v as f32);
        let mut acc = [0.0f32; 4];
        let mut wsum = 0.0f32;
        for j in 0..ewa.n_min {
            let tj = if ewa.n_min > 1 {
                (j as f32 + 0.5) / ewa.n_min as f32 - 0.5
            } else {
                0.0
            };
            for i in 0..ewa.n_maj {
                let ti = if ewa.n_maj > 1 {
                    (i as f32 + 0.5) / ewa.n_maj as f32 - 0.5
                } else {
                    0.0
                };
                let w = (-2.0 * (ti * ti + tj * tj)).exp();
                let sx = (uf + ewa.major_uv[0] * ti + ewa.minor_uv[0] * tj).clamp(x_lo, x_hi);
                let sy = (vf + ewa.major_uv[1] * ti + ewa.minor_uv[1] * tj).clamp(y_lo, y_hi);
                let s = self.image.sample_bilinear_clamped(sx, sy);
                for k in 0..4 {
                    acc[k] += s[k] * w;
                }
                wsum += w;
            }
        }
        let inv_w = covered as f32 / wsum.max(1e-8);
        Some(acc.map(|value| value * inv_w))
    }
}

/// How much of a picture one pixel of another covers when the picture is placed in it through
/// an affine map: the eigenvalues of the pullback metric `G = JᵀJ` of the map's inverse `J`,
/// the squared lengths of the axes of the pixel's footprint ellipse, in the picture's pixels.
/// Where the map shrinks the picture, EWA samples it along the ellipse from a copy halved
/// until the ellipse's minor axis is about a pixel long (Heckbert 1989, with mip levels).
/// `FrameBuffer::placement_ewa`, `gauge_gpu`'s `Frame::composite_ewa` and the compositor's
/// region-of-interest planning read it, so the three halve alike.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EwaFootprint {
    pub lambda_max: f64,
    pub lambda_min: f64,
}

impl EwaFootprint {
    /// The footprint of a picture placed through `m`; none where `m` has no inverse.
    pub fn of(m: &Affine) -> Option<Self> {
        let inv = m.inverse()?;
        let (ux, uy, vx, vy) = (inv.a, inv.c, inv.b, inv.d);
        let ga = ux * ux + vx * vx;
        let gb = ux * uy + vx * vy;
        let gc = uy * uy + vy * vy;
        let half_tr = 0.5 * (ga + gc);
        let diff = 0.5 * (ga - gc);
        let disc = (diff * diff + gb * gb).sqrt();
        Some(Self {
            lambda_max: (half_tr + disc).max(0.0),
            lambda_min: (half_tr - disc).max(0.0),
        })
    }

    /// Whether the map shrinks the picture along some direction (`lambda_max > 1 + 1e-4`).
    /// Where it does not, EWA is the plain bilinear sample.
    pub fn minifies(&self) -> bool {
        self.lambda_max > 1.0 + 1e-4
    }

    /// How many times a picture of `size` is halved before it is sampled:
    /// `floor(0.5 · log2(max(lambda_min, 1)))`, at most 6, and none once a side is under 4
    /// pixels. A halving takes `(w, h)` to `(max(w / 2, 1), max(h / 2, 1))`.
    pub fn halvings(&self, size: (usize, usize)) -> u32 {
        let target = (0.5 * self.lambda_min.max(1.0).log2())
            .floor()
            .clamp(0.0, 6.0) as u32;
        let (mut w, mut h) = size;
        let mut steps = 0;
        for _ in 0..target {
            if w < 4 || h < 4 {
                break;
            }
            (w, h) = ((w / 2).max(1), (h / 2).max(1));
            steps += 1;
        }
        steps
    }
}

/// Precomputed anisotropic EWA filter parameters for an affine [`Placement`].
#[derive(Clone, Copy, Debug)]
pub struct EwaParams {
    active: bool,
    major_uv: [f32; 2],
    minor_uv: [f32; 2],
    n_maj: usize,
    n_min: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_isomorphism_between_flat_f32_and_packed_pixels() {
        let mut fb = FrameBuffer::new(7, 5);
        for y in 0..5 {
            for x in 0..7 {
                let p = [x as f32 * 0.1, y as f32 * 0.2, 0.3, 0.9];
                fb.set(x as u32, y as u32, p);
            }
        }
        assert_eq!(fb.as_f32().len(), 7 * 5 * 4);
        assert_eq!(fb.pixels().len(), 7 * 5);
        for (i, p) in fb.pixels().iter().enumerate() {
            assert_eq!(&fb.as_f32()[i * 4..i * 4 + 4], p);
        }
    }

    #[test]
    fn gauge_conversions_are_idempotent_and_in_place_exact() {
        let mut fb = FrameBuffer::new(16, 12);
        for (i, p) in fb.pixels_mut().iter_mut().enumerate() {
            let a = if i % 7 == 0 {
                0.0
            } else if i % 11 == 0 {
                5e-7
            } else {
                (i as f32 / 192.0).clamp(0.05, 1.0)
            };
            let r = ((i * 13) % 100) as f32 / 100.0;
            let g = ((i * 29) % 100) as f32 / 100.0;
            let b = ((i * 47) % 100) as f32 / 100.0;
            *p = [r * a, g * a, b * a, a];
        }

        // Borrowed vs in-place sRGB encoding must be bit-for-bit identical.
        let enc_borrowed = fb.to_srgb_encoded();
        let enc_inplace = fb.clone().into_srgb_encoded();
        assert_eq!(enc_borrowed.encoding, ColorEncoding::SrgbEncoded);
        assert_eq!(enc_borrowed, enc_inplace);
        // Idempotence on SrgbEncoded.
        assert_eq!(enc_borrowed.to_srgb_encoded(), enc_borrowed);
        assert_eq!(enc_borrowed.clone().into_srgb_encoded(), enc_borrowed);

        // Borrowed vs in-place linear decoding must be bit-for-bit identical.
        let lin_borrowed = enc_borrowed.to_linear();
        let lin_inplace = enc_borrowed.clone().into_linear();
        assert_eq!(lin_borrowed.encoding, ColorEncoding::Linear);
        assert_eq!(lin_borrowed, lin_inplace);
        // Idempotence on Linear.
        assert_eq!(lin_borrowed.to_linear(), lin_borrowed);
        assert_eq!(lin_borrowed.clone().into_linear(), lin_borrowed);

        // Identity fast-path `into_linear_clamped` must match `decode_srgb_into_linear` bit-for-bit.
        let mut resampled = FrameBuffer::new(fb.w, fb.h);
        enc_borrowed.decode_srgb_into_linear(&mut resampled, [0.0, 0.0], 1.0);
        let fast = enc_borrowed.clone().into_linear_clamped();
        assert_eq!(resampled, fast);
        for (a, b) in resampled.px.iter().zip(&fast.px) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Byte export and `map_encoded` must respect `ColorEncoding` rather than double-encoding.
        assert_eq!(
            enc_borrowed.to_rgba8_over_black(),
            lin_borrowed.to_rgba8_over_black()
        );
        let mut via_linear = lin_borrowed.clone();
        via_linear.map_encoded(|[r, g, b]| [r * 0.5, g * 0.5, b * 0.5]);
        let mut via_srgb = enc_borrowed.clone();
        via_srgb.map_encoded(|[r, g, b]| [r * 0.5, g * 0.5, b * 0.5]);
        assert_eq!(via_srgb.encoding, ColorEncoding::SrgbEncoded);
        for (a, b) in via_linear.px.iter().zip(&via_srgb.into_linear().px) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }

        // Empty buffers must not panic across sampling, I/O, resampling, or optical flow.
        let mut empty = FrameBuffer::new(0, 0);
        assert_eq!(empty.sample_bilinear_clamped(0.5, 0.5), [0.0; 4]);
        assert!(empty.to_rgba8_over_black().is_empty());
        assert!(FrameBuffer::from_rgba8(&[], 0, 0, 0, true).is_empty());
        assert!(empty.transformed(0, 0, &Affine::IDENTITY).is_empty());
        enc_borrowed.decode_srgb_into_linear(&mut empty, [0.0, 0.0], 1.0);
        assert!(crate::flow::interpolate(&empty, &empty, 0.5).is_empty());
    }

    #[test]
    fn bytes_come_back_through_linear_light() {
        let rgba: Vec<u8> = (0..=255u8).flat_map(|v| [v, 255 - v, v / 2, 255]).collect();
        let image = FrameBuffer::from_rgba8(&rgba, 16, 16, 64, false);
        assert_eq!(image.to_rgba8_over_black(), rgba);
    }

    #[test]
    fn bilinear_f64_at_centres_is_exact() {
        let mut img = FrameBuffer::new(3, 3);
        img.set(1, 1, [0.5, 0.25, 0.125, 1.0]);
        assert_eq!(img.sample_bilinear_f64(1.5, 1.5), [0.5, 0.25, 0.125, 1.0]);
        let half = img.sample_bilinear_f64(2.0, 1.5);
        assert!((half[3] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn raw_data_encoding_skips_srgb_transfer_everywhere() {
        let mut raw = FrameBuffer::with_encoding(2, 1, ColorEncoding::RawData);
        let p0 = [0.5, 0.25, 1.0, 1.0];
        let p1 = [0.0, 0.5, 0.75, 0.5];
        raw.set(0, 0, p0);
        raw.set(1, 0, p1);

        let before = raw.px.clone();
        assert_eq!(raw.to_linear().encoding, ColorEncoding::RawData);
        assert_eq!(raw.to_linear().px, before);
        assert_eq!(raw.to_srgb_encoded().encoding, ColorEncoding::RawData);
        assert_eq!(raw.to_srgb_encoded().px, before);
        assert_eq!(raw.clone().into_linear_clamped().px, before);

        let mut in_place = raw.clone();
        in_place.encode_srgb_in_place();
        assert_eq!(in_place.encoding, ColorEncoding::RawData);
        assert_eq!(in_place.px, before);
        in_place.decode_linear_in_place();
        assert_eq!(in_place.encoding, ColorEncoding::RawData);
        assert_eq!(in_place.px, before);

        // Linear 8-bit and 16-bit quantization (no sRGB gamma boost on 0.5 -> ~128, not 188).
        let b8 = raw.to_rgba8_over_black();
        assert!(
            b8[0].abs_diff(128) <= 1,
            "expected linear ~128, got {}",
            b8[0]
        );
        assert!(
            b8[1].abs_diff(64) <= 1,
            "expected linear ~64, got {}",
            b8[1]
        );
        assert_eq!(b8[2], 255);
        let b16 = raw.to_rgba16_over_black();
        let r16 = u16::from_le_bytes([b16[0], b16[1]]);
        let g16 = u16::from_le_bytes([b16[2], b16[3]]);
        assert!(
            r16.abs_diff(32768) <= 1,
            "expected linear ~32768, got {r16}"
        );
        assert!(
            g16.abs_diff(16384) <= 1,
            "expected linear ~16384, got {g16}"
        );
        // `to_signal16_over_black` must also bypass any HDR OETF closure on RawData.
        assert_eq!(raw.to_signal16_over_black(|_| [1.0, 1.0, 1.0]), b16);

        // `map_encoded` preserves RawData and operates straight without gamma decode/encode.
        let mut mapped = raw.clone();
        mapped.map_encoded(|[r, g, b]| [r * 0.5, g * 0.5, b * 0.5]);
        assert_eq!(mapped.encoding, ColorEncoding::RawData);
        assert!((mapped.px[0] - 0.25).abs() < 1e-6);
        assert!((mapped.px[1] - 0.125).abs() < 1e-6);
    }

    #[test]
    fn an_ewa_footprint_halves_until_its_minor_axis_is_about_a_pixel() {
        let halvings =
            |m: Affine, size| EwaFootprint::of(&m).map(|f| (f.minifies(), f.halvings(size)));
        // An eighth the size: lambda_min = 64, three halvings, as long as a side stays 4 or more.
        let eighth = Affine::scale(0.125, 0.125);
        assert_eq!(halvings(eighth, (256, 256)), Some((true, 3)));
        assert_eq!(halvings(eighth, (16, 300)), Some((true, 3)));
        assert_eq!(halvings(eighth, (8, 300)), Some((true, 2)));
        assert_eq!(halvings(eighth, (3, 300)), Some((true, 0)));
        // At most six, however small.
        assert_eq!(
            halvings(Affine::scale(1e-4, 1e-4), (1 << 12, 1 << 12)),
            Some((true, 6))
        );
        // Shrunk one way only: filtered along that axis, never halved.
        assert_eq!(
            halvings(Affine::scale(1.0 / 16.0, 1.0), (256, 256)),
            Some((true, 0))
        );
        // Turned, moved or enlarged: plain bilinear.
        let turned = Affine::rotate_deg(33.0).then_apply(&Affine::translate(5.0, -2.0));
        assert_eq!(halvings(turned, (256, 256)), Some((false, 0)));
        assert_eq!(
            halvings(Affine::scale(3.0, 1.5), (256, 256)),
            Some((false, 0))
        );
        assert_eq!(halvings(Affine::scale(0.0, 1.0), (256, 256)), None);
    }
}
