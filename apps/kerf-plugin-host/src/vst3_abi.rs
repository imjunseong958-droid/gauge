//! Steinberg VST3 `.vstpreset` binary container parser for Sound Atlas preset discovery.
//!
//! Real-time audio hosting in `kerf-plugin-host` uses CLAP 1.2 (`clap_abi`) and built-in DSP
//! instruments/effects; `.vstpreset` metadata inspection remains supported without loading any
//! native plugin binary.

use kerf_audio::plugin::PluginPresetMeta;
use std::fs;
use std::path::Path;

/// Parsed contents of a standard Steinberg `.vstpreset` binary file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VstPresetData {
    pub version: u32,
    pub class_id: String,
    pub component_state: Option<Vec<u8>>,
    pub controller_state: Option<Vec<u8>>,
    pub info_xml: Option<String>,
}

/// Parse a Steinberg `.vstpreset` file (`"VST3"` header + chunk list `List` with `Comp`, `Cont`,
/// and `Info` chunks) cleanly without loading any plugin binary.
pub fn parse_vstpreset(bytes: &[u8]) -> Result<VstPresetData, String> {
    // Official Steinberg .vstpreset header layout (48 bytes):
    //   0..4   : "VST3"
    //   4..8   : version (i32 LE, typically 1)
    //   8..40  : ASCII hex Class ID (32 bytes)
    //   40..48 : chunk_list_offset (i64 LE)
    if bytes.len() < 48 || &bytes[0..4] != b"VST3" {
        return Err("not a valid .vstpreset file (missing VST3 header)".to_owned());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let class_id = String::from_utf8_lossy(&bytes[8..40])
        .trim_end_matches('\0')
        .to_owned();
    let list_off = i64::from_le_bytes([
        bytes[40], bytes[41], bytes[42], bytes[43], bytes[44], bytes[45], bytes[46], bytes[47],
    ]);
    if list_off < 48 || (list_off as usize) + 8 > bytes.len() {
        return Err("invalid .vstpreset chunk list offset".to_owned());
    }
    let mut cur = list_off as usize;
    if &bytes[cur..cur + 4] != b"List" {
        return Err("missing `List` chunk list marker in .vstpreset".to_owned());
    }
    cur += 4;
    let entry_count =
        u32::from_le_bytes([bytes[cur], bytes[cur + 1], bytes[cur + 2], bytes[cur + 3]]) as usize;
    cur += 4;

    let mut component_state = None;
    let mut controller_state = None;
    let mut info_xml = None;

    for _ in 0..entry_count.min(256) {
        if cur + 20 > bytes.len() {
            break;
        }
        let chunk_id = &bytes[cur..cur + 4];
        let offset = i64::from_le_bytes([
            bytes[cur + 4],
            bytes[cur + 5],
            bytes[cur + 6],
            bytes[cur + 7],
            bytes[cur + 8],
            bytes[cur + 9],
            bytes[cur + 10],
            bytes[cur + 11],
        ]);
        let size = i64::from_le_bytes([
            bytes[cur + 12],
            bytes[cur + 13],
            bytes[cur + 14],
            bytes[cur + 15],
            bytes[cur + 16],
            bytes[cur + 17],
            bytes[cur + 18],
            bytes[cur + 19],
        ]);
        cur += 20;
        if offset < 0 || size < 0 {
            continue;
        }
        let start = offset as usize;
        let end = start.saturating_add(size as usize);
        if end > bytes.len() {
            continue;
        }
        let slice = &bytes[start..end];
        match chunk_id {
            b"Comp" => component_state = Some(slice.to_vec()),
            b"Cont" => controller_state = Some(slice.to_vec()),
            b"Info" => info_xml = Some(String::from_utf8_lossy(slice).into_owned()),
            _ => {}
        }
    }

    Ok(VstPresetData {
        version,
        class_id,
        component_state,
        controller_state,
        info_xml,
    })
}

/// Convert a `.vstpreset` file on disk into a [`PluginPresetMeta`] record for Sound Atlas.
pub fn inspect_vstpreset_file(path: &Path) -> Result<PluginPresetMeta, String> {
    let bytes = fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    let parsed = parse_vstpreset(&bytes)?;
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("vstpreset")
        .to_owned();
    let mut tags = vec!["vst3".to_owned(), "vstpreset".to_owned()];
    let mut creator = String::new();
    if let Some(xml) = &parsed.info_xml {
        // Lightweight XML attribute scrape for common Steinberg MetaInfo tags.
        for attr in ["MusicalCategory", "MusicalInstrument", "MusicalCharacter"] {
            if let Some(v) = extract_xml_attr_value(xml, attr) {
                for tok in v.split(['|', ',', '/']) {
                    let clean = tok.trim().to_ascii_lowercase();
                    if !clean.is_empty() && !tags.contains(&clean) {
                        tags.push(clean);
                    }
                }
            }
        }
        if let Some(v) = extract_xml_attr_value(xml, "PlugInName")
            && !v.is_empty()
        {
            tags.push(v.to_ascii_lowercase());
        }
        if let Some(v) = extract_xml_attr_value(xml, "Author") {
            creator = v;
        }
    }
    Ok(PluginPresetMeta {
        preset_id: format!("vstpreset:{}:{}", parsed.class_id, path.display()),
        name,
        plugin_id: format!("vst3.{}", parsed.class_id.to_ascii_lowercase()),
        location_kind: "file".to_owned(),
        location: path.to_string_lossy().into_owned(),
        load_key: Some(parsed.class_id),
        tags,
        creator,
        soundpack: String::new(),
    })
}

fn extract_xml_attr_value(xml: &str, attr_id: &str) -> Option<String> {
    let marker = format!("id=\"{attr_id}\"");
    let pos = xml.find(&marker)?;
    let rest = &xml[pos..];
    let val_marker = "value=\"";
    let vpos = rest.find(val_marker)? + val_marker.len();
    let after = &rest[vpos..];
    let end = after.find('"')?;
    Some(after[..end].to_owned())
}
