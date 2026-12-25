//! Pure-Rust multi-channel 32-bit floating-point OpenEXR 2.0 (`.exr`) writer and reader.
//!
//! Produces standards-compliant ILM / ASWF OpenEXR single-part scanline files (magic
//! `0x01312f76`, version 2, `NO_COMPRESSION`, 32-bit IEEE 754 `FLOAT` channels) supporting:
//! - Arbitrary film/VFX AOV channel layouts (`R`, `G`, `B`, `A`, `depth.Z`, `normal.X/Y/Z`,
//!   `velocity.X/Y`, `crypto_object00.R`, ...) stored in strict ASCII lexicographical order as
//!   mandated by the OpenEXR specification.
//! - First-class CIE 1931 `chromaticities` header attribute populated directly from
//!   [`gauge_color::Gamut`] (e.g. Academy ACEScg AP1/D60, ACES2065-1 AP0/D60, Rec. 709/D65).
//! - Lossless bit-for-bit `f32` round-trip (`write_exr` → `read_exr`) with zero unsafe code and
//!   zero external C/C++ dependencies.

use std::collections::BTreeMap;

use gauge_color::Gamut;

use crate::{InterchangeCode, InterchangeError};

const EXR_MAGIC: [u8; 4] = [0x76, 0x2f, 0x31, 0x01];
const EXR_VERSION: u8 = 2;
const FLAG_TILED: u32 = 0x200;
const FLAG_LONG_NAMES: u32 = 0x400;
const FLAG_NON_IMAGE: u32 = 0x800;
const FLAG_MULTIPART: u32 = 0x1000;

const PIXEL_TYPE_FLOAT: i32 = 2;
const COMPRESSION_NONE: u8 = 0;
const LINE_ORDER_INCREASING_Y: u8 = 0;

/// CIE 1931 chromaticities stored in the OpenEXR `chromaticities` header attribute.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExrChromaticities {
    pub red: [f32; 2],
    pub green: [f32; 2],
    pub blue: [f32; 2],
    pub white: [f32; 2],
}

impl ExrChromaticities {
    /// Derive OpenEXR chromaticities directly from a [`gauge_color::Gamut`] (e.g.
    /// [`Gamut::AcesCg`], [`Gamut::Aces2065_1`], [`Gamut::Bt709`]).
    pub fn from_gamut(gamut: Gamut) -> Self {
        let [r, g, b] = gamut.primaries();
        let w = gamut.white_point();
        Self {
            red: [r[0] as f32, r[1] as f32],
            green: [g[0] as f32, g[1] as f32],
            blue: [b[0] as f32, b[1] as f32],
            white: [w[0] as f32, w[1] as f32],
        }
    }
}

/// Multi-channel 32-bit float scanline OpenEXR image.
///
/// Channel data is stored row-major (`y * width + x`) with `y = 0` at the top scanline.
/// [`BTreeMap`] guarantees the strict ASCII lexicographical channel ordering required by OpenEXR.
#[derive(Clone, Debug, PartialEq)]
pub struct ExrImage {
    pub width: u32,
    pub height: u32,
    pub channels: BTreeMap<String, Vec<f32>>,
    pub chromaticities: Option<ExrChromaticities>,
    pub pixel_aspect_ratio: f32,
    pub string_attrs: BTreeMap<String, String>,
}

impl ExrImage {
    /// Create an empty multi-channel EXR image container with optional [`Gamut`] chromaticities.
    pub fn new(width: u32, height: u32, gamut: Option<Gamut>) -> Self {
        let mut string_attrs = BTreeMap::new();
        if let Some(g) = gamut {
            let cs = match g {
                Gamut::AcesCg => Some("ACEScg"),
                Gamut::Aces2065_1 => Some("ACES2065-1"),
                Gamut::Bt709 => Some("Linear Rec.709 (sRGB)"),
                Gamut::Bt2020 => Some("Linear Rec.2020"),
                Gamut::P3D65 => Some("Linear P3-D65"),
                _ => None,
            };
            if let Some(label) = cs {
                string_attrs.insert("colorSpace".to_owned(), label.to_owned());
            }
        }
        Self {
            width,
            height,
            channels: BTreeMap::new(),
            chromaticities: gamut.map(ExrChromaticities::from_gamut),
            pixel_aspect_ratio: 1.0,
            string_attrs,
        }
    }

    /// Insert or replace one 32-bit float channel (`len == width * height`).
    pub fn insert_channel(
        &mut self,
        name: impl Into<String>,
        pixels: Vec<f32>,
    ) -> Result<(), InterchangeError> {
        let name = name.into();
        let expected = (self.width as usize).saturating_mul(self.height as usize);
        if pixels.len() != expected {
            return Err(InterchangeError::new(
                InterchangeCode::InputInvalid,
                format!(
                    "EXR channel `{name}` length {} does not match {}x{} ({expected})",
                    pixels.len(),
                    self.width,
                    self.height
                ),
            ));
        }
        if name.is_empty() || name.as_bytes().contains(&0) {
            return Err(InterchangeError::new(
                InterchangeCode::InputInvalid,
                "EXR channel name must be non-empty and contain no NUL bytes",
            ));
        }
        self.channels.insert(name, pixels);
        Ok(())
    }

    /// Insert interleaved RGBA (`width * height * 4` floats) as standard `R`, `G`, `B`, `A` channels.
    pub fn insert_rgba(&mut self, rgba: &[[f32; 4]]) -> Result<(), InterchangeError> {
        let expected = (self.width as usize).saturating_mul(self.height as usize);
        if rgba.len() != expected {
            return Err(InterchangeError::new(
                InterchangeCode::InputInvalid,
                format!(
                    "RGBA pixel slice length {} does not match {}x{} ({expected})",
                    rgba.len(),
                    self.width,
                    self.height
                ),
            ));
        }
        let mut r = Vec::with_capacity(expected);
        let mut g = Vec::with_capacity(expected);
        let mut b = Vec::with_capacity(expected);
        let mut a = Vec::with_capacity(expected);
        for px in rgba {
            r.push(px[0]);
            g.push(px[1]);
            b.push(px[2]);
            a.push(px[3]);
        }
        self.insert_channel("R", r)?;
        self.insert_channel("G", g)?;
        self.insert_channel("B", b)?;
        self.insert_channel("A", a)?;
        Ok(())
    }
}

fn push_cstr(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(s.as_bytes());
    buf.push(0);
}

fn push_attr(buf: &mut Vec<u8>, name: &str, type_name: &str, payload: &[u8]) {
    push_cstr(buf, name);
    push_cstr(buf, type_name);
    let len = i32::try_from(payload.len()).unwrap_or(i32::MAX);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(payload);
}

fn validate_image_for_write(img: &ExrImage) -> Result<usize, InterchangeError> {
    if img.width == 0 || img.height == 0 {
        return Err(InterchangeError::new(
            InterchangeCode::InputInvalid,
            "EXR image dimensions must be non-zero",
        ));
    }
    if img.channels.is_empty() {
        return Err(InterchangeError::new(
            InterchangeCode::InputInvalid,
            "EXR image must contain at least one channel",
        ));
    }
    let pixel_count = (img.width as usize)
        .checked_mul(img.height as usize)
        .ok_or_else(|| {
            InterchangeError::new(InterchangeCode::InputInvalid, "EXR dimensions overflow")
        })?;
    for (name, data) in &img.channels {
        if name.is_empty() || name.as_bytes().contains(&0) || name.len() > 255 {
            return Err(InterchangeError::new(
                InterchangeCode::InputInvalid,
                format!("invalid EXR channel name `{name}`"),
            ));
        }
        if data.len() != pixel_count {
            return Err(InterchangeError::new(
                InterchangeCode::InputInvalid,
                format!(
                    "EXR channel `{name}` length {} != {}x{}",
                    data.len(),
                    img.width,
                    img.height
                ),
            ));
        }
    }
    for name in img.string_attrs.keys() {
        if name.is_empty() || name.as_bytes().contains(&0) || name.len() > 255 {
            return Err(InterchangeError::new(
                InterchangeCode::InputInvalid,
                format!("invalid EXR attribute name `{name}`"),
            ));
        }
    }
    Ok(pixel_count)
}

/// Encode an [`ExrImage`] into a standards-compliant 32-bit float OpenEXR 2.0 byte buffer.
pub fn write_exr(img: &ExrImage) -> Result<Vec<u8>, InterchangeError> {
    let pixel_count = validate_image_for_write(img)?;
    let needs_long_names =
        img.channels.keys().any(|k| k.len() > 31) || img.string_attrs.keys().any(|k| k.len() > 31);

    let width = img.width as usize;
    let height = img.height as usize;
    let n_ch = img.channels.len();
    let scanline_bytes = width
        .checked_mul(n_ch)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| {
            InterchangeError::new(InterchangeCode::InputInvalid, "EXR scanline size overflow")
        })?;
    let scanline_bytes_i32 = i32::try_from(scanline_bytes).map_err(|_| {
        InterchangeError::new(
            InterchangeCode::InputInvalid,
            "EXR scanline exceeds 2 GiB chunk limit",
        )
    })?;

    let mut out = Vec::with_capacity(1024 + pixel_count * n_ch * 4);
    out.extend_from_slice(&EXR_MAGIC);
    let version_field: u32 =
        u32::from(EXR_VERSION) | if needs_long_names { FLAG_LONG_NAMES } else { 0 };
    out.extend_from_slice(&version_field.to_le_bytes());

    // 1. `channels` (`chlist`) — BTreeMap guarantees strict ASCII lexicographical order.
    let mut chlist = Vec::new();
    for name in img.channels.keys() {
        push_cstr(&mut chlist, name);
        chlist.extend_from_slice(&PIXEL_TYPE_FLOAT.to_le_bytes());
        chlist.push(0u8); // pLinear = 0
        chlist.extend_from_slice(&[0u8; 3]); // reserved
        chlist.extend_from_slice(&1i32.to_le_bytes()); // xSampling
        chlist.extend_from_slice(&1i32.to_le_bytes()); // ySampling
    }
    chlist.push(0u8); // end of chlist
    push_attr(&mut out, "channels", "chlist", &chlist);

    // 2. Optional `chromaticities`
    if let Some(c) = img.chromaticities {
        let mut payload = Vec::with_capacity(32);
        for v in [
            c.red[0], c.red[1], c.green[0], c.green[1], c.blue[0], c.blue[1], c.white[0],
            c.white[1],
        ] {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        push_attr(&mut out, "chromaticities", "chromaticities", &payload);
    }

    // 3. `compression`
    push_attr(&mut out, "compression", "compression", &[COMPRESSION_NONE]);

    // 4. `dataWindow` and `displayWindow`
    let x_max = i32::try_from(img.width - 1).map_err(|_| {
        InterchangeError::new(InterchangeCode::InputInvalid, "EXR width exceeds i32")
    })?;
    let y_max = i32::try_from(img.height - 1).map_err(|_| {
        InterchangeError::new(InterchangeCode::InputInvalid, "EXR height exceeds i32")
    })?;
    let mut box2i = [0u8; 16];
    box2i[0..4].copy_from_slice(&0i32.to_le_bytes());
    box2i[4..8].copy_from_slice(&0i32.to_le_bytes());
    box2i[8..12].copy_from_slice(&x_max.to_le_bytes());
    box2i[12..16].copy_from_slice(&y_max.to_le_bytes());
    push_attr(&mut out, "dataWindow", "box2i", &box2i);
    push_attr(&mut out, "displayWindow", "box2i", &box2i);

    // 5. `lineOrder`, `pixelAspectRatio`, `screenWindowCenter`, `screenWindowWidth`
    push_attr(
        &mut out,
        "lineOrder",
        "lineOrder",
        &[LINE_ORDER_INCREASING_Y],
    );
    push_attr(
        &mut out,
        "pixelAspectRatio",
        "float",
        &img.pixel_aspect_ratio.to_le_bytes(),
    );
    let mut swc = [0u8; 8];
    swc[0..4].copy_from_slice(&0.0f32.to_le_bytes());
    swc[4..8].copy_from_slice(&0.0f32.to_le_bytes());
    push_attr(&mut out, "screenWindowCenter", "v2f", &swc);
    push_attr(
        &mut out,
        "screenWindowWidth",
        "float",
        &1.0f32.to_le_bytes(),
    );

    // 6. Custom string attributes (e.g. `colorSpace`, `software`, `gaugeGeoHash`)
    for (k, v) in &img.string_attrs {
        if matches!(
            k.as_str(),
            "channels"
                | "chromaticities"
                | "compression"
                | "dataWindow"
                | "displayWindow"
                | "lineOrder"
                | "pixelAspectRatio"
                | "screenWindowCenter"
                | "screenWindowWidth"
        ) {
            continue;
        }
        push_attr(&mut out, k, "string", v.as_bytes());
    }

    // End of header
    out.push(0u8);

    // Scanline offset table
    let chunk_stride = 8u64 + scanline_bytes as u64;
    let first_chunk_offset = out.len() as u64 + (height as u64) * 8u64;
    for y in 0..height {
        let offset = first_chunk_offset + (y as u64) * chunk_stride;
        out.extend_from_slice(&offset.to_le_bytes());
    }

    // Scanline pixel chunks
    let channel_slices: Vec<&[f32]> = img.channels.values().map(Vec::as_slice).collect();
    for y in 0..height {
        out.extend_from_slice(&(y as i32).to_le_bytes());
        out.extend_from_slice(&scanline_bytes_i32.to_le_bytes());
        let row_start = y * width;
        let row_end = row_start + width;
        for ch in &channel_slices {
            for &val in &ch[row_start..row_end] {
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
    }

    Ok(out)
}

// --------------------------------------------------------------------------- OpenEXR reader

fn read_err(msg: impl Into<String>) -> InterchangeError {
    InterchangeError::new(InterchangeCode::InputInvalid, msg)
}

fn read_cstr<'a>(data: &'a [u8], pos: &mut usize) -> Result<&'a str, InterchangeError> {
    let start = *pos;
    let rel_nul = data[start..]
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| read_err("unterminated NUL string in EXR header"))?;
    let s = std::str::from_utf8(&data[start..start + rel_nul])
        .map_err(|_| read_err("non-UTF-8 string in EXR header"))?;
    *pos = start + rel_nul + 1;
    Ok(s)
}

fn read_u32_le(data: &[u8], pos: &mut usize) -> Result<u32, InterchangeError> {
    let end = pos
        .checked_add(4)
        .filter(|&e| e <= data.len())
        .ok_or_else(|| read_err("unexpected EOF reading u32"))?;
    let mut b = [0u8; 4];
    b.copy_from_slice(&data[*pos..end]);
    *pos = end;
    Ok(u32::from_le_bytes(b))
}

fn read_i32_le(data: &[u8], pos: &mut usize) -> Result<i32, InterchangeError> {
    Ok(read_u32_le(data, pos)? as i32)
}

fn read_u64_le(data: &[u8], pos: &mut usize) -> Result<u64, InterchangeError> {
    let end = pos
        .checked_add(8)
        .filter(|&e| e <= data.len())
        .ok_or_else(|| read_err("unexpected EOF reading u64"))?;
    let mut b = [0u8; 8];
    b.copy_from_slice(&data[*pos..end]);
    *pos = end;
    Ok(u64::from_le_bytes(b))
}

fn read_f32_le(data: &[u8], pos: &mut usize) -> Result<f32, InterchangeError> {
    Ok(f32::from_bits(read_u32_le(data, pos)?))
}

/// Decode an uncompressed 32-bit float single-part scanline OpenEXR 2.0 byte buffer.
pub fn read_exr(bytes: &[u8]) -> Result<ExrImage, InterchangeError> {
    if bytes.len() < 8 {
        return Err(read_err("EXR buffer too short"));
    }
    if bytes[0..4] != EXR_MAGIC {
        return Err(read_err("invalid EXR magic header"));
    }
    let mut pos = 4usize;
    let version_field = read_u32_le(bytes, &mut pos)?;
    let version = (version_field & 0xff) as u8;
    if version != EXR_VERSION {
        return Err(read_err(format!("unsupported EXR version {version}")));
    }
    if (version_field & (FLAG_TILED | FLAG_NON_IMAGE | FLAG_MULTIPART)) != 0 {
        return Err(read_err(
            "only single-part scanline OpenEXR files are supported by read_exr",
        ));
    }

    let mut channel_names: Vec<String> = Vec::new();
    let mut compression: Option<u8> = None;
    let mut data_window: Option<[i32; 4]> = None;
    let mut chromaticities: Option<ExrChromaticities> = None;
    let mut pixel_aspect_ratio: f32 = 1.0;
    let mut string_attrs: BTreeMap<String, String> = BTreeMap::new();

    loop {
        if pos >= bytes.len() {
            return Err(read_err("unexpected EOF inside EXR header"));
        }
        if bytes[pos] == 0 {
            pos += 1;
            break;
        }
        let attr_name = read_cstr(bytes, &mut pos)?.to_owned();
        let attr_type = read_cstr(bytes, &mut pos)?.to_owned();
        let attr_size = read_i32_le(bytes, &mut pos)?;
        if attr_size < 0 {
            return Err(read_err(format!(
                "negative size {attr_size} for EXR attribute `{attr_name}`"
            )));
        }
        let payload_start = pos;
        let payload_end = pos
            .checked_add(attr_size as usize)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| {
                read_err(format!("truncated payload for EXR attribute `{attr_name}`"))
            })?;
        let payload = &bytes[payload_start..payload_end];
        pos = payload_end;

        match (attr_name.as_str(), attr_type.as_str()) {
            ("channels", "chlist") => {
                let mut cpos = 0usize;
                while cpos < payload.len() {
                    if payload[cpos] == 0 {
                        break;
                    }
                    let cname = read_cstr(payload, &mut cpos)?.to_owned();
                    let ptype = read_i32_le(payload, &mut cpos)?;
                    if ptype != PIXEL_TYPE_FLOAT {
                        return Err(read_err(format!(
                            "channel `{cname}` pixel type {ptype} unsupported (expected FLOAT=2)"
                        )));
                    }
                    // pLinear (1) + reserved (3)
                    cpos = cpos
                        .checked_add(4)
                        .filter(|&e| e <= payload.len())
                        .ok_or_else(|| read_err("truncated chlist entry"))?;
                    let xs = read_i32_le(payload, &mut cpos)?;
                    let ys = read_i32_le(payload, &mut cpos)?;
                    if xs != 1 || ys != 1 {
                        return Err(read_err(format!(
                            "subsampled EXR channel `{cname}` ({xs}x{ys}) unsupported"
                        )));
                    }
                    channel_names.push(cname);
                }
            }
            ("compression", "compression") if payload.len() == 1 => {
                compression = Some(payload[0]);
            }
            ("dataWindow", "box2i") if payload.len() == 16 => {
                let mut bpos = 0usize;
                data_window = Some([
                    read_i32_le(payload, &mut bpos)?,
                    read_i32_le(payload, &mut bpos)?,
                    read_i32_le(payload, &mut bpos)?,
                    read_i32_le(payload, &mut bpos)?,
                ]);
            }
            ("pixelAspectRatio", "float") if payload.len() == 4 => {
                let mut fpos = 0usize;
                pixel_aspect_ratio = read_f32_le(payload, &mut fpos)?;
            }
            ("chromaticities", "chromaticities") if payload.len() == 32 => {
                let mut cpos = 0usize;
                chromaticities = Some(ExrChromaticities {
                    red: [
                        read_f32_le(payload, &mut cpos)?,
                        read_f32_le(payload, &mut cpos)?,
                    ],
                    green: [
                        read_f32_le(payload, &mut cpos)?,
                        read_f32_le(payload, &mut cpos)?,
                    ],
                    blue: [
                        read_f32_le(payload, &mut cpos)?,
                        read_f32_le(payload, &mut cpos)?,
                    ],
                    white: [
                        read_f32_le(payload, &mut cpos)?,
                        read_f32_le(payload, &mut cpos)?,
                    ],
                });
            }
            (_, "string") => {
                if let Ok(val) = std::str::from_utf8(payload) {
                    string_attrs.insert(attr_name, val.to_owned());
                }
            }
            _ => {}
        }
    }

    if compression != Some(COMPRESSION_NONE) {
        return Err(read_err(format!(
            "unsupported EXR compression {compression:?} (expected NO_COMPRESSION=0)"
        )));
    }
    let [x_min, y_min, x_max, y_max] =
        data_window.ok_or_else(|| read_err("EXR header missing dataWindow"))?;
    if x_max < x_min || y_max < y_min {
        return Err(read_err("EXR dataWindow has negative dimensions"));
    }
    if channel_names.is_empty() {
        return Err(read_err("EXR header has no channels"));
    }

    let width = u32::try_from(i64::from(x_max) - i64::from(x_min) + 1)
        .map_err(|_| read_err("EXR width overflow"))?;
    let height = u32::try_from(i64::from(y_max) - i64::from(y_min) + 1)
        .map_err(|_| read_err("EXR height overflow"))?;
    let w = width as usize;
    let h = height as usize;
    let pixel_count = w
        .checked_mul(h)
        .ok_or_else(|| read_err("EXR pixel count overflow"))?;
    let expected_chunk_bytes = w
        .checked_mul(channel_names.len())
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| read_err("EXR chunk size overflow"))?;

    // Read scanline offset table
    let mut offsets = Vec::with_capacity(h);
    for _ in 0..h {
        let off = read_u64_le(bytes, &mut pos)?;
        offsets.push(off as usize);
    }

    let mut buffers: Vec<Vec<f32>> = vec![vec![0.0; pixel_count]; channel_names.len()];

    for offset in offsets {
        if offset >= bytes.len() {
            return Err(read_err("EXR scanline offset out of bounds"));
        }
        let mut cpos = offset;
        let y_coord = read_i32_le(bytes, &mut cpos)?;
        let data_size = read_i32_le(bytes, &mut cpos)?;
        if data_size as usize != expected_chunk_bytes {
            return Err(read_err(format!(
                "EXR scanline y={y_coord} size {data_size} != expected {expected_chunk_bytes}"
            )));
        }
        if y_coord < y_min || y_coord > y_max {
            return Err(read_err(format!(
                "EXR scanline y={y_coord} outside dataWindow [{y_min}, {y_max}]"
            )));
        }
        let row = (y_coord - y_min) as usize;
        let row_start = row * w;
        for buf in &mut buffers {
            for x in 0..w {
                buf[row_start + x] = read_f32_le(bytes, &mut cpos)?;
            }
        }
    }

    let mut channels = BTreeMap::new();
    for (name, data) in channel_names.into_iter().zip(buffers) {
        channels.insert(name, data);
    }

    Ok(ExrImage {
        width,
        height,
        channels,
        chromaticities,
        pixel_aspect_ratio,
        string_attrs,
    })
}
