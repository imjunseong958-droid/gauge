//! Pure-Rust binary sparse $8^3$ volume container (`.kvdb`) for [`kerf_geom::vdb::SparseVolume`].
//!
//! Stores multiple named sparse scalar grids (e.g. `"density"`, `"temperature"`, `"sdf"`) in a
//! compact, deterministic little-endian binary stream where empty $8^3$ macro-blocks occupy zero
//! bytes on disk. Referenced directly by `UsdVolVolume` prims in `.usda` stages and loaded natively
//! by both `kerf-compose` (real-time 3D Z-buffer compositing) and `kerf-world` (offline EXR plates).

use std::collections::BTreeMap;

use kerf_geom::vdb::{SparseVolume, LEAF_VOXELS};

use crate::{InterchangeCode, InterchangeError};

const KVDB_MAGIC: &[u8; 8] = b"KVDB\0\0\0\x01";
const MAX_GRIDS: usize = 64;
const MAX_ACTIVE_BLOCKS: usize = 131_072;

/// Multi-grid sparse volume archive (`.kvdb`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KvdbArchive {
    pub grids: BTreeMap<String, SparseVolume>,
}

impl KvdbArchive {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, name: impl Into<String>, grid: SparseVolume) {
        self.grids.insert(name.into(), grid);
    }

    pub fn get(&self, name: &str) -> Option<&SparseVolume> {
        self.grids.get(name)
    }
}

fn err_kvdb(msg: impl Into<String>) -> InterchangeError {
    InterchangeError::new(
        InterchangeCode::InputInvalid,
        format!("kvdb: {}", msg.into()),
    )
}

/// Serialize a [`KvdbArchive`] into deterministic binary `.kvdb` bytes (zero bytes for empty blocks).
pub fn write_kvdb(archive: &KvdbArchive) -> Result<Vec<u8>, InterchangeError> {
    if archive.grids.len() > MAX_GRIDS {
        return Err(err_kvdb(format!(
            "archive has {} grids (max {MAX_GRIDS})",
            archive.grids.len()
        )));
    }
    let mut out = Vec::new();
    out.extend_from_slice(KVDB_MAGIC);
    out.extend_from_slice(&(archive.grids.len() as u32).to_le_bytes());

    for (name, grid) in &archive.grids {
        let name_bytes = name.as_bytes();
        let name_len = u32::try_from(name_bytes.len())
            .map_err(|_| err_kvdb("grid name exceeds u32 length"))?;
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(name_bytes);

        out.extend_from_slice(&grid.voxel_size.to_le_bytes());
        for c in grid.origin {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for d in grid.dims {
            let du = u32::try_from(d).map_err(|_| err_kvdb("grid dim exceeds u32"))?;
            out.extend_from_slice(&du.to_le_bytes());
        }
        out.extend_from_slice(&grid.background.to_le_bytes());

        let active_count = grid.active_block_count();
        if active_count > MAX_ACTIVE_BLOCKS {
            return Err(err_kvdb(format!(
                "grid `{name}` has {active_count} active blocks (max {MAX_ACTIVE_BLOCKS})"
            )));
        }
        out.extend_from_slice(&(active_count as u32).to_le_bytes());

        for ([bx, by, bz], tile) in grid.iter_active_blocks() {
            out.extend_from_slice(&bx.to_le_bytes());
            out.extend_from_slice(&by.to_le_bytes());
            out.extend_from_slice(&bz.to_le_bytes());
            for &v in tile {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    Ok(out)
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], InterchangeError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| err_kvdb("unexpected EOF (offset overflow)"))?;
        if end > self.bytes.len() {
            return Err(err_kvdb(format!(
                "unexpected EOF reading {n} bytes at offset {}",
                self.pos
            )));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32, InterchangeError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, InterchangeError> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

/// Deserialize a binary `.kvdb` stream back into a [`KvdbArchive`].
pub fn read_kvdb(bytes: &[u8]) -> Result<KvdbArchive, InterchangeError> {
    let mut r = Reader { bytes, pos: 0 };
    let magic = r.take(8)?;
    if magic != KVDB_MAGIC {
        return Err(err_kvdb("invalid KVDB header magic"));
    }
    let grid_count = r.read_u32()? as usize;
    if grid_count > MAX_GRIDS {
        return Err(err_kvdb(format!(
            "too many grids ({grid_count} > {MAX_GRIDS})"
        )));
    }
    let mut archive = KvdbArchive::new();
    for _ in 0..grid_count {
        let name_len = r.read_u32()? as usize;
        if name_len > 4096 {
            return Err(err_kvdb("grid name length exceeds 4096 bytes"));
        }
        let name_bytes = r.take(name_len)?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|e| err_kvdb(format!("non-UTF8 grid name: {e}")))?
            .to_owned();

        let voxel_size = r.read_f32()?;
        let origin = [r.read_f32()?, r.read_f32()?, r.read_f32()?];
        let dims = [
            r.read_u32()? as usize,
            r.read_u32()? as usize,
            r.read_u32()? as usize,
        ];
        let background = r.read_f32()?;
        let active_count = r.read_u32()? as usize;
        if active_count > MAX_ACTIVE_BLOCKS {
            return Err(err_kvdb(format!(
                "grid `{name}` active blocks {active_count} exceeds {MAX_ACTIVE_BLOCKS}"
            )));
        }

        let mut entries = Vec::with_capacity(active_count);
        for _ in 0..active_count {
            let bx = r.read_u32()?;
            let by = r.read_u32()?;
            let bz = r.read_u32()?;
            let raw = r.take(LEAF_VOXELS * 4)?;
            let mut tile = [0.0f32; LEAF_VOXELS];
            for (dst, chunk) in tile.iter_mut().zip(raw.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*chunk);
            }
            entries.push(([bx, by, bz], tile));
        }

        let grid = SparseVolume::from_sparse_blocks(dims, voxel_size, origin, background, entries)
            .map_err(|e| err_kvdb(e.to_string()))?;
        archive.insert(name, grid);
    }
    Ok(archive)
}
