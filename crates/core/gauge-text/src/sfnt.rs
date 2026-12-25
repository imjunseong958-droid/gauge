//! Just enough of the SFNT container (TrueType, OpenType and their `ttcf` collections) to list
//! fonts without loading them: for each face, its table directory and then only its `name` and
//! `OS/2` tables are read, so scanning a folder of system fonts reads a few kilobytes per file.
//! [`read_charset`] reads one face's `cmap` the same way, to learn which characters it has.

use std::io::{Read, Seek, SeekFrom};

/// Tables holding outlines skrifa can draw (TrueType `glyf`, `CFF `, `CFF2`, `VARC`). A face with
/// none of them, bitmap-only or with Apple `hvgl` outlines, has nothing for the renderer to fill.
const OUTLINE_TABLES: [&[u8; 4]; 4] = [b"glyf", b"CFF ", b"CFF2", b"VARC"];
/// Colour bitmap tables the renderer can draw (`render::color`): `CBDT`, as in Noto Color Emoji,
/// and `sbix`, as in Apple Color Emoji. Such a face is listed even with no outlines.
pub(crate) const COLOR_BITMAP_TABLES: [&[u8; 4]; 2] = [b"CBDT", b"sbix"];
/// Tables that make a face a colour face: the [`COLOR_BITMAP_TABLES`] and `COLR`.
pub(crate) const COLOR_TABLES: [&[u8; 4]; 3] = [b"CBDT", b"sbix", b"COLR"];

/// The most bytes read for any one table or header.
const MAX_READ: usize = 4 << 20;
/// The most faces taken from one collection.
const MAX_FACES: u32 = 256;
/// How much of `OS/2` is read: up to and including `fsSelection` in every version.
const OS2_PREFIX: usize = 78;

/// What font discovery learns of one face of a font file.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceNames {
    pub index: u32,
    pub family: String,
    pub style: String,
    pub full_name: String,
    /// More names that [`crate::fonts::resolve`] accepts in place of the family: the full name,
    /// the PostScript name and, where this is the Regular of a legacy (name ID 1) family such as
    /// "Inter Black", that legacy family name.
    pub names: Vec<String>,
    pub weight: u16,
    pub italic: bool,
    /// Whether it has any of the [`COLOR_TABLES`].
    pub color: bool,
}

/// Big-endian integers at byte offsets of a buffer; None past its end.
trait BigEndian {
    fn u16_at(&self, at: usize) -> Option<u16>;
    fn u32_at(&self, at: usize) -> Option<u32>;
}

impl BigEndian for [u8] {
    fn u16_at(&self, at: usize) -> Option<u16> {
        let bytes = self.get(at..at.checked_add(2)?)?;
        Some(u16::from_be_bytes(bytes.try_into().ok()?))
    }
    fn u32_at(&self, at: usize) -> Option<u32> {
        let bytes = self.get(at..at.checked_add(4)?)?;
        Some(u32::from_be_bytes(bytes.try_into().ok()?))
    }
}

/// Exactly `len` bytes from byte `at` of the file; None for a short file or a length over
/// [`MAX_READ`].
fn chunk<R: Read + Seek>(file: &mut R, at: u64, len: usize) -> Option<Vec<u8>> {
    if len > MAX_READ {
        return None;
    }
    file.seek(SeekFrom::Start(at)).ok()?;
    let mut buf = vec![0; len];
    file.read_exact(&mut buf).ok()?;
    Some(buf)
}

/// The faces of a font file, single or collection, that have something to draw: an outline table
/// (`OUTLINE_TABLES`) or a colour bitmap table (`COLOR_BITMAP_TABLES`).
pub fn read_faces<R: Read + Seek>(r: &mut R) -> Vec<FaceNames> {
    let starts = face_offsets(r);
    let mut found = Vec::new();
    for (index, start) in (0u32..).zip(starts) {
        if let Some(face) = read_face(r, u64::from(start), index) {
            found.push(face);
        }
    }
    found
}

/// Where each face's table directory starts: at 0 for a single font, else as a collection's
/// header lists them.
fn face_offsets<R: Read + Seek>(r: &mut R) -> Vec<u32> {
    let Some(header) = chunk(r, 0, 12) else {
        return Vec::new();
    };
    if !header.starts_with(b"ttcf") {
        return vec![0];
    }
    let count = header.u32_at(8).unwrap_or(0).min(MAX_FACES) as usize;
    match chunk(r, 12, count * 4) {
        Some(list) => (0..count).filter_map(|i| list.u32_at(4 * i)).collect(),
        None => Vec::new(),
    }
}

/// One record of a face's table directory.
struct TableRecord {
    tag: [u8; 4],
    offset: u64,
    length: usize,
}

/// A face's table directory.
struct Directory(Vec<TableRecord>);

impl Directory {
    /// Read the directory of the face at `at`; None where no sfnt face starts there.
    fn read<R: Read + Seek>(r: &mut R, at: u64) -> Option<Directory> {
        let header = chunk(r, at, 12)?;
        let version: [u8; 4] = header[..4].try_into().ok()?;
        let known = [[0, 1, 0, 0], *b"OTTO", *b"true"];
        if !known.contains(&version) {
            return None;
        }
        let tables = usize::from(header.u16_at(4)?);
        let records = chunk(r, at + 12, tables * 16)?;
        let mut list = Vec::with_capacity(tables);
        for rec in records.as_chunks::<16>().0 {
            list.push(TableRecord {
                tag: rec[..4].try_into().ok()?,
                offset: u64::from(rec.u32_at(8)?),
                length: rec.u32_at(12)? as usize,
            });
        }
        Some(Directory(list))
    }

    /// Where table `tag` is and how long, by the first record with that tag.
    fn find(&self, tag: &[u8; 4]) -> Option<(u64, usize)> {
        let rec = self.0.iter().find(|rec| &rec.tag == tag)?;
        Some((rec.offset, rec.length))
    }

    fn has_any(&self, tags: &[&[u8; 4]]) -> bool {
        self.0.iter().any(|rec| tags.contains(&&rec.tag))
    }
}

/// The code points face `index` of a file maps, as sorted ranges that do not touch, and whether
/// it is a colour face ([`COLOR_TABLES`]). Reads the table directory, `maxp` and `cmap` only.
pub(crate) fn read_charset<R: Read + Seek>(
    r: &mut R,
    index: u32,
) -> Option<(Vec<(u32, u32)>, bool)> {
    let start = *face_offsets(r).get(index as usize)?;
    let dir = Directory::read(r, u64::from(start))?;
    let color = dir.has_any(&COLOR_TABLES);
    // numGlyphs follows the 4-byte version of `maxp`.
    let glyphs = dir
        .find(b"maxp")
        .and_then(|(at, len)| chunk(r, at, len.min(6)))
        .and_then(|maxp| maxp.u16_at(4))
        .map_or(u32::from(u16::MAX), u32::from);
    let (at, len) = dir.find(b"cmap")?;
    let cmap = chunk(r, at, len)?;
    Some((charset_of(&cmap, glyphs), color))
}

/// The code points that the fullest subtable of a `cmap` maps to a real glyph (not glyph 0), as
/// sorted ranges.
pub(crate) fn charset_of(cmap: &[u8], glyphs: u32) -> Vec<(u32, u32)> {
    use skrifa::raw::tables::cmap::{Cmap, CmapIterLimits};
    use skrifa::raw::{FontData, FontRead};
    let Ok(table) = Cmap::read(FontData::new(cmap)) else {
        return Vec::new();
    };
    let Some((_, _, subtable)) = table.best_subtable() else {
        return Vec::new();
    };
    let limits = CmapIterLimits {
        max_char: char::MAX as u32,
        glyph_count: glyphs,
    };
    let mut mapped: Vec<u32> = subtable
        .iter_with_limits(limits)
        .filter_map(|(c, glyph)| (glyph.to_u32() != 0).then_some(c))
        .collect();
    mapped.sort_unstable();
    let mut ranges: Vec<(u32, u32)> = Vec::new();
    for c in mapped {
        match ranges.last_mut() {
            Some((_, end)) if c <= *end + 1 => *end = (*end).max(c),
            _ => ranges.push((c, c)),
        }
    }
    ranges
}

/// [`read_faces`] of font data already in memory.
pub fn read_faces_bytes(data: &[u8]) -> Vec<FaceNames> {
    read_faces(&mut std::io::Cursor::new(data))
}

/// The names of the face whose table directory is at `at`; None when it has no outlines and no
/// colour bitmaps, or no usable `name` table.
fn read_face<R: Read + Seek>(r: &mut R, at: u64, index: u32) -> Option<FaceNames> {
    let dir = Directory::read(r, at)?;
    if !dir.has_any(&OUTLINE_TABLES) && !dir.has_any(&COLOR_BITMAP_TABLES) {
        return None;
    }
    let os2_at = dir.find(b"OS/2");
    let (name_at, name_len) = dir.find(b"name")?;
    let table = NameTable(chunk(r, name_at, name_len)?);
    // Typographic names (16, 17) first, then the legacy four-style ones (1, 2).
    let family = table.get(16).or_else(|| table.get(1))?;
    let style = match table.get(17).or_else(|| table.get(2)) {
        Some(s) => s,
        None => String::from("Regular"),
    };
    let full_name = match table.get(4) {
        Some(n) => n,
        None => format!("{family} {style}"),
    };
    let legacy_regular = table
        .get(2)
        .is_none_or(|sub| sub.eq_ignore_ascii_case("Regular"));
    let legacy_family = table.get(1).filter(|_| legacy_regular);
    let mut names: Vec<String> = Vec::new();
    let candidates = [Some(full_name.clone()), table.get(6), legacy_family];
    for name in candidates.into_iter().flatten() {
        let same = |other: &String| other.eq_ignore_ascii_case(&name);
        if !same(&family) && !names.iter().any(same) {
            names.push(name);
        }
    }
    // usWeightClass at 4, fsSelection (bit 0: italic) at 62.
    let os2 = os2_at.and_then(|(at, len)| chunk(r, at, len.min(OS2_PREFIX)));
    let weight = os2.as_ref().map_or(400, |t| t.u16_at(4).unwrap_or(400));
    let flagged = os2
        .as_ref()
        .and_then(|t| t.u16_at(62))
        .is_some_and(|sel| sel & 1 == 1);
    let lower = style.to_ascii_lowercase();
    let italic = flagged || ["italic", "oblique"].iter().any(|w| lower.contains(w));
    Some(FaceNames {
        index,
        color: dir.has_any(&COLOR_TABLES),
        family,
        style,
        full_name,
        names,
        weight,
        italic,
    })
}

/// A `name` table's bytes.
struct NameTable(Vec<u8>);

impl NameTable {
    /// How much a record of this platform, encoding and language is wanted (lower is better):
    /// Windows Unicode in US English, Windows Unicode in any language, the Unicode platform,
    /// then Mac Roman. None for any other.
    fn preference(platform: u16, encoding: u16, language: u16) -> Option<u8> {
        match (platform, encoding) {
            (3, 1 | 10) if language == 0x409 => Some(0),
            (3, 1 | 10) => Some(1),
            (0, _) => Some(2),
            (1, 0) => Some(3),
            _ => None,
        }
    }

    /// Name `id` in the most wanted record that has it; None where it is missing or blank, or
    /// where the table is cut short before a record that would have been taken.
    fn get(&self, id: u16) -> Option<String> {
        let t = self.0.as_slice();
        let count = usize::from(t.u16_at(2)?);
        let strings = usize::from(t.u16_at(4)?);
        let mut chosen: Option<(u8, String)> = None;
        for record in (0..count).map(|i| 6 + 12 * i) {
            let field = |k: usize| t.u16_at(record + 2 * k);
            let (platform, encoding, language) = (field(0)?, field(1)?, field(2)?);
            let name_id = field(3)?;
            let (len, offset) = (usize::from(field(4)?), usize::from(field(5)?));
            if name_id != id {
                continue;
            }
            let Some(rank) = Self::preference(platform, encoding, language) else {
                continue;
            };
            if chosen.as_ref().is_some_and(|(best, _)| *best <= rank) {
                continue;
            }
            // Decoded only once it would be taken: a hostile table can aim thousands of records
            // at one huge string.
            let start = strings + offset;
            let raw = t.get(start..start + len)?;
            chosen = Some((rank, decode_name(platform, raw)));
        }
        let (_, text) = chosen?;
        (!text.trim().is_empty()).then_some(text)
    }
}

/// A name string's bytes as text: UTF-16BE on the Unicode and Windows platforms (an odd last
/// byte dropped), ASCII with `?` for the rest on the Mac.
fn decode_name(platform: u16, raw: &[u8]) -> String {
    if platform == 1 {
        return raw
            .iter()
            .map(|&b| if b.is_ascii() { char::from(b) } else { '?' })
            .collect();
    }
    let units: Vec<u16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| u16::from_be_bytes(pair))
        .collect();
    String::from_utf16_lossy(&units)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where the directory record of table `tag` starts in a single-face font.
    fn record_of(font: &[u8], tag: &[u8; 4]) -> usize {
        let tables = usize::from(font.u16_at(4).unwrap());
        (0..tables)
            .map(|i| 12 + 16 * i)
            .find(|&at| &font[at..at + 4] == tag)
            .unwrap()
    }

    #[test]
    fn faces_without_outline_tables_are_left_out() {
        use skrifa::MetadataProvider;
        // A copy of Inter Regular whose `glyf` record is renamed has no outline tables, as a face
        // of bitmaps only, or with its outlines in Apple's `hvgl`, has none. `gxyz` sorts where
        // `glyf` did, so the directory stays in order.
        let inter = crate::fonts::INTER_REGULAR;
        let glyf = record_of(inter, b"glyf");
        let mut outlineless = inter.to_vec();
        outlineless[glyf..glyf + 4].copy_from_slice(b"gxyz");
        // skrifa still maps 'A' to a glyph in the copy, but finds no outline for it.
        let copy = skrifa::FontRef::new(&outlineless).unwrap();
        let a = copy.charmap().map('A').unwrap();
        assert!(copy.outline_glyphs().get(a).is_none());
        assert_eq!(read_faces_bytes(&outlineless), Vec::new());
        assert_eq!(read_faces_bytes(inter).len(), 1);

        // Both faces in one collection, sharing one copy of the tables after the header and the
        // two directories. In a collection, table offsets count from the start of the file.
        let tables = usize::from(inter.u16_at(4).unwrap());
        let dir_len = 12 + 16 * tables;
        let header_len = 12 + 4 * 2;
        let data_at = (header_len + 2 * dir_len) as u32;
        let relocated = |face: &[u8]| -> Vec<u8> {
            let mut dir = face[..dir_len].to_vec();
            for rec in dir[12..].as_chunks_mut::<16>().0 {
                let moved = rec.u32_at(8).unwrap() + data_at;
                rec[8..12].copy_from_slice(&moved.to_be_bytes());
            }
            dir
        };
        let mut ttc = Vec::new();
        ttc.extend_from_slice(b"ttcf");
        ttc.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        ttc.extend_from_slice(&2u32.to_be_bytes());
        for dir_at in [header_len, header_len + dir_len] {
            ttc.extend_from_slice(&(dir_at as u32).to_be_bytes());
        }
        ttc.extend(relocated(&outlineless));
        ttc.extend(relocated(inter));
        ttc.extend_from_slice(inter);
        // Only the face with outlines is listed, under its index in the collection.
        let listed: Vec<(u32, String, String)> = read_faces_bytes(&ttc)
            .into_iter()
            .map(|f| (f.index, f.family, f.style))
            .collect();
        assert_eq!(listed, vec![(1, "Inter".into(), "Regular".into())]);
    }
}
