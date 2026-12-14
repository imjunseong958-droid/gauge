//! Pure-Rust Native Instruments NKS (`.nksf` / `.nksfx`) RIFF `NIKS` + `NISI` MessagePack
//! metadata scraper and `.previews/*.ogg` preview locator.
//!
//! Unlocks closed commercial libraries (Kontakt, Omnisphere NKS banks, Arturia, Massive X) for
//! Kerf's Sound Atlas search without executing proprietary plugin binaries.

use kerf_audio::plugin::PluginPresetMeta;
use std::fs;
use std::path::Path;

/// Parsed Native Instruments NKS `NISI` metadata summary.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NksMetadata {
    pub name: String,
    pub author: String,
    pub vendor: String,
    pub device_type: String,
    pub bankchain: Vec<String>,
    pub types: Vec<String>,
    pub modes: Vec<String>,
    pub uuid: String,
    pub preview_ogg_path: Option<String>,
}

/// Parse a `.nksf` / `.nksfx` RIFF `NIKS` container and extract its `NISI` MessagePack metadata.
pub fn parse_nksf(bytes: &[u8]) -> Result<NksMetadata, String> {
    // RIFF header: "RIFF" <u32 size> "NIKS"
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"NIKS" {
        return Err("not a valid NKS RIFF/NIKS file".to_owned());
    }
    let mut cur = 12usize;
    while cur + 8 <= bytes.len() {
        let tag = &bytes[cur..cur + 4];
        let size = u32::from_le_bytes([
            bytes[cur + 4],
            bytes[cur + 5],
            bytes[cur + 6],
            bytes[cur + 7],
        ]) as usize;
        cur += 8;
        if cur + size > bytes.len() {
            break;
        }
        if tag == b"NISI" {
            // NISI chunk starts with a 4-byte version header (typically 1u32 LE) followed by a
            // MessagePack map. Fall back to offset 0 if byte 0 is already a MessagePack map tag.
            let payload = &bytes[cur..cur + size];
            let mp_start = if payload.len() >= 5 && is_msgpack_map(payload[4]) {
                4
            } else {
                0
            };
            let val = decode_msgpack(&payload[mp_start..])?;
            return Ok(extract_nks_meta(&val));
        }
        cur += size + (size & 1); // RIFF 2-byte word alignment
    }
    Err("NKS file missing `NISI` metadata chunk".to_owned())
}

/// Inspect an `.nksf` / `.nksfx` file on disk, resolve any companion `.previews/<file>.ogg`
/// audio preview, and return a [`PluginPresetMeta`] ready for Sound Atlas indexing.
pub fn inspect_nksf_file(path: &Path) -> Result<PluginPresetMeta, String> {
    let bytes = fs::read(path).map_err(|e| format!("reading NKS {}: {e}", path.display()))?;
    let mut meta = parse_nksf(&bytes)?;
    if let (Some(parent), Some(fname)) = (path.parent(), path.file_name().and_then(|s| s.to_str()))
    {
        let preview = parent.join(".previews").join(format!("{fname}.ogg"));
        if preview.is_file() {
            meta.preview_ogg_path = Some(preview.to_string_lossy().into_owned());
        }
    }
    let name = if meta.name.is_empty() {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("nks_preset")
            .to_owned()
    } else {
        meta.name.clone()
    };
    let mut tags = vec!["nks".to_owned()];
    for s in meta
        .types
        .iter()
        .chain(meta.modes.iter())
        .chain(meta.bankchain.iter())
    {
        let clean = s.trim().to_ascii_lowercase();
        if !clean.is_empty() && !tags.contains(&clean) {
            tags.push(clean);
        }
    }
    if meta.preview_ogg_path.is_some() {
        tags.push("has_preview_ogg".to_owned());
    }
    let plugin_slug = meta
        .bankchain
        .first()
        .map(|b| b.to_ascii_lowercase().replace(' ', "_"))
        .unwrap_or_else(|| "nks".to_owned());

    Ok(PluginPresetMeta {
        preset_id: if meta.uuid.is_empty() {
            format!("nks:{}", path.display())
        } else {
            format!("nks:{}", meta.uuid)
        },
        name,
        plugin_id: format!("nks.{plugin_slug}"),
        location_kind: "nks".to_owned(),
        location: path.to_string_lossy().into_owned(),
        load_key: meta.preview_ogg_path,
        tags,
        creator: if !meta.author.is_empty() {
            meta.author
        } else {
            meta.vendor
        },
        soundpack: meta.bankchain.join(" / "),
    })
}

fn is_msgpack_map(b: u8) -> bool {
    (0x80..=0x8F).contains(&b) || b == 0xDE || b == 0xDF
}

// ============================================================================
// Compact Zero-Dependency MessagePack Reader for NKS NISI Chunks
// ============================================================================

#[derive(Debug)]
enum MpVal {
    Other,
    Str(String),
    Array(Vec<MpVal>),
    Map(Vec<(String, MpVal)>),
}

fn decode_msgpack(bytes: &[u8]) -> Result<MpVal, String> {
    let mut cur = 0usize;
    decode_mp_rec(bytes, &mut cur, 0)
}

fn decode_mp_rec(b: &[u8], cur: &mut usize, depth: usize) -> Result<MpVal, String> {
    if depth > 16 || *cur >= b.len() {
        return Err("truncated or overly nested MessagePack payload".to_owned());
    }
    let tag = b[*cur];
    *cur += 1;
    match tag {
        0x00..=0x7F | 0xC0 | 0xC2 | 0xC3 | 0xE0..=0xFF => Ok(MpVal::Other),
        0x80..=0x8F => decode_mp_map(b, cur, usize::from(tag & 0x0F), depth + 1),
        0x90..=0x9F => decode_mp_arr(b, cur, usize::from(tag & 0x0F), depth + 1),
        0xA0..=0xBF => decode_mp_str(b, cur, usize::from(tag & 0x1F)),
        0xC4 => {
            let len = read_be_u8(b, cur)? as usize;
            skip_mp_bytes(b, cur, len)
        }
        0xC5 => {
            let len = read_be_u16(b, cur)? as usize;
            skip_mp_bytes(b, cur, len)
        }
        0xC6 => {
            let len = read_be_u32(b, cur)? as usize;
            skip_mp_bytes(b, cur, len)
        }
        0xCA | 0xCE | 0xD2 => {
            let _ = read_be_u32(b, cur)?;
            Ok(MpVal::Other)
        }
        0xCB | 0xCF | 0xD3 => {
            let _ = read_be_u64(b, cur)?;
            Ok(MpVal::Other)
        }
        0xCC | 0xD0 => {
            let _ = read_be_u8(b, cur)?;
            Ok(MpVal::Other)
        }
        0xCD | 0xD1 => {
            let _ = read_be_u16(b, cur)?;
            Ok(MpVal::Other)
        }
        0xD9 => {
            let len = read_be_u8(b, cur)? as usize;
            decode_mp_str(b, cur, len)
        }
        0xDA => {
            let len = read_be_u16(b, cur)? as usize;
            decode_mp_str(b, cur, len)
        }
        0xDB => {
            let len = read_be_u32(b, cur)? as usize;
            decode_mp_str(b, cur, len)
        }
        0xDC => {
            let len = read_be_u16(b, cur)? as usize;
            decode_mp_arr(b, cur, len, depth + 1)
        }
        0xDD => {
            let len = read_be_u32(b, cur)? as usize;
            decode_mp_arr(b, cur, len, depth + 1)
        }
        0xDE => {
            let len = read_be_u16(b, cur)? as usize;
            decode_mp_map(b, cur, len, depth + 1)
        }
        0xDF => {
            let len = read_be_u32(b, cur)? as usize;
            decode_mp_map(b, cur, len, depth + 1)
        }
        other => Err(format!("unsupported MessagePack tag 0x{other:02x}")),
    }
}

fn decode_mp_str(b: &[u8], cur: &mut usize, len: usize) -> Result<MpVal, String> {
    if *cur + len > b.len() {
        return Err("truncated MessagePack string".to_owned());
    }
    let s = String::from_utf8_lossy(&b[*cur..*cur + len]).into_owned();
    *cur += len;
    Ok(MpVal::Str(s))
}

fn skip_mp_bytes(b: &[u8], cur: &mut usize, len: usize) -> Result<MpVal, String> {
    if *cur + len > b.len() {
        return Err("truncated MessagePack bin".to_owned());
    }
    *cur += len;
    Ok(MpVal::Other)
}

fn decode_mp_arr(b: &[u8], cur: &mut usize, len: usize, depth: usize) -> Result<MpVal, String> {
    let mut out = Vec::with_capacity(len.min(1024));
    for _ in 0..len.min(4096) {
        out.push(decode_mp_rec(b, cur, depth)?);
    }
    Ok(MpVal::Array(out))
}

fn decode_mp_map(b: &[u8], cur: &mut usize, len: usize, depth: usize) -> Result<MpVal, String> {
    let mut out = Vec::with_capacity(len.min(1024));
    for _ in 0..len.min(4096) {
        let k = match decode_mp_rec(b, cur, depth)? {
            MpVal::Str(s) => s,
            other => format!("{other:?}"),
        };
        let v = decode_mp_rec(b, cur, depth)?;
        out.push((k, v));
    }
    Ok(MpVal::Map(out))
}

fn read_be_u8(b: &[u8], cur: &mut usize) -> Result<u8, String> {
    if *cur >= b.len() {
        return Err("truncated u8".to_owned());
    }
    let v = b[*cur];
    *cur += 1;
    Ok(v)
}

fn read_be_u16(b: &[u8], cur: &mut usize) -> Result<u16, String> {
    if *cur + 2 > b.len() {
        return Err("truncated u16".to_owned());
    }
    let v = u16::from_be_bytes([b[*cur], b[*cur + 1]]);
    *cur += 2;
    Ok(v)
}

fn read_be_u32(b: &[u8], cur: &mut usize) -> Result<u32, String> {
    if *cur + 4 > b.len() {
        return Err("truncated u32".to_owned());
    }
    let v = u32::from_be_bytes([b[*cur], b[*cur + 1], b[*cur + 2], b[*cur + 3]]);
    *cur += 4;
    Ok(v)
}

fn read_be_u64(b: &[u8], cur: &mut usize) -> Result<u64, String> {
    if *cur + 8 > b.len() {
        return Err("truncated u64".to_owned());
    }
    let v = u64::from_be_bytes([
        b[*cur],
        b[*cur + 1],
        b[*cur + 2],
        b[*cur + 3],
        b[*cur + 4],
        b[*cur + 5],
        b[*cur + 6],
        b[*cur + 7],
    ]);
    *cur += 8;
    Ok(v)
}

fn flatten_strings(v: &MpVal, out: &mut Vec<String>) {
    match v {
        MpVal::Str(s) => {
            if !s.is_empty() {
                out.push(s.clone());
            }
        }
        MpVal::Array(arr) => {
            for item in arr {
                flatten_strings(item, out);
            }
        }
        MpVal::Other | MpVal::Map(_) => {}
    }
}

fn extract_nks_meta(val: &MpVal) -> NksMetadata {
    let mut meta = NksMetadata::default();
    let MpVal::Map(entries) = val else {
        return meta;
    };
    for (k, v) in entries {
        match (k.as_str(), v) {
            ("name", MpVal::Str(s)) => meta.name = s.clone(),
            ("author", MpVal::Str(s)) => meta.author = s.clone(),
            ("vendor", MpVal::Str(s)) => meta.vendor = s.clone(),
            ("deviceType", MpVal::Str(s)) => meta.device_type = s.clone(),
            ("uuid", MpVal::Str(s)) => meta.uuid = s.clone(),
            ("bankchain", other) => flatten_strings(other, &mut meta.bankchain),
            ("types", other) => flatten_strings(other, &mut meta.types),
            ("modes", other) => flatten_strings(other, &mut meta.modes),
            _ => {}
        }
    }
    meta
}
