//! The container every Posterior v2 tensor travels in: a `.kpb2` training file, a request
//! frame of a session and a response frame are one layout, so a model reads a frame live
//! exactly as it read it in training.
//!
//! A container is a 64-byte header, a JSON manifest, and the data, each tensor uncompressed,
//! little-endian and starting on a multiple of 64 bytes from the container's start, so a
//! memory map of a file reads each tensor in place. All numbers of the header are
//! little-endian:
//!
//! | Bytes | What |
//! |---|---|
//! | 0..4 | magic: `KPB2` a file, `KPRQ` a request frame, `KPRS` a response frame |
//! | 4..8 | `u32` version, [`FORMAT_VERSION`]; another is refused |
//! | 8..16 | `u64` the container's length, a multiple of 64 |
//! | 16..24 | `u64` where the manifest starts: 64 |
//! | 24..32 | `u64` the manifest's length |
//! | 32..40 | `u64` where the data starts, a multiple of 64 |
//! | 40..48 | `u64` the data's length, to the container's end |
//! | 48..56 | `u64` a frame's `seq_id`; 0 in a file |
//! | 56 | `u8` a request frame's [`Continuity`] code; 0 otherwise |
//! | 57..60 | zero |
//! | 60..64 | `u32` flags: 0; a container with any set is refused |
//!
//! The manifest is a JSON object whose `tensors` are [`TensorEntry`]s; each tensor's
//! `offset` counts from the start of the data. A frame's tensor may instead name a slab sent
//! before (`slab`), and then has no bytes here. Containers are self-delimiting: a body of
//! several is each after the other ([`split`]), and one read as it comes is handed on frame by
//! frame, each as soon as its own bytes are in ([`read_next`]).

use crate::posterior::{tensor_spec, well_formed_name, Continuity, Dtype, StreamC};
use crate::Sha256;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::Digest;
use std::fmt;
use std::io::Write;

/// The version of the container, at bytes 4..8.
pub const FORMAT_VERSION: u32 = 2;

/// The header's length, and where the manifest starts.
pub const HEADER_LEN: u64 = 64;

/// What every tensor, and the data and container lengths, are a multiple of.
pub const ALIGN: u64 = 64;

/// The most bytes a manifest may be: a manifest is metadata, and one past this is a file
/// that is not one.
pub const MAX_MANIFEST_LEN: u64 = 64 << 20;

/// Which container it is, by its magic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// A `.kpb2` file: frames of a shot, for a batch or for training ([`Kpb2Manifest`]).
    File,
    /// A request frame of a session ([`RequestManifest`]).
    Request,
    /// A response frame of a session ([`ResponseManifest`]).
    Response,
}

impl Kind {
    pub const fn magic(self) -> [u8; 4] {
        match self {
            Kind::File => *b"KPB2",
            Kind::Request => *b"KPRQ",
            Kind::Response => *b"KPRS",
        }
    }

    pub fn from_magic(magic: [u8; 4]) -> Option<Self> {
        [Kind::File, Kind::Request, Kind::Response]
            .into_iter()
            .find(|kind| kind.magic() == magic)
    }
}

/// Why a container is refused. A container is read only where every check passes: nothing of
/// one refused is read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kpb2Error {
    /// Shorter than its header says, or than a header.
    Truncated { need: u64, have: u64 },
    /// Not a container of the kind asked for.
    Magic { found: [u8; 4], wanted: Kind },
    /// A version this Kerf does not read.
    UnknownVersion(u32),
    /// Flags this Kerf does not read.
    UnknownFlags(u32),
    /// The header says what cannot be.
    Header(String),
    /// The manifest is not what this kind's is.
    Manifest(String),
    /// A tensor's entry is wrong.
    Tensor { name: String, why: String },
    /// A tensor's bytes are not those its SHA-256 names.
    Hash { name: String },
}

impl fmt::Display for Kpb2Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Kpb2Error::Truncated { need, have } => write!(
                formatter,
                "the container is cut short: it needs {need} bytes and has {have}"
            ),
            Kpb2Error::Magic { found, wanted } => write!(
                formatter,
                "it is not a {} container: it starts {:?}",
                String::from_utf8_lossy(&wanted.magic()),
                String::from_utf8_lossy(found)
            ),
            Kpb2Error::UnknownVersion(version) => write!(
                formatter,
                "the container is of version {version}, and this Kerf reads version {FORMAT_VERSION}"
            ),
            Kpb2Error::UnknownFlags(flags) => write!(
                formatter,
                "the container sets flags {flags:#x}, which this Kerf does not read"
            ),
            Kpb2Error::Header(why) => write!(formatter, "the container's header is wrong: {why}"),
            Kpb2Error::Manifest(why) => {
                write!(formatter, "the container's manifest is wrong: {why}")
            }
            Kpb2Error::Tensor { name, why } => write!(formatter, "tensor `{name}`: {why}"),
            Kpb2Error::Hash { name } => write!(
                formatter,
                "tensor `{name}` is not the bytes its SHA-256 names: it changed or was cut"
            ),
        }
    }
}

impl std::error::Error for Kpb2Error {}

pub type Result<T> = std::result::Result<T, Kpb2Error>;

/// A tensor as a manifest lists it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: Dtype,
    /// `[T, H, W, C]`: frames, rows, columns, channels.
    pub shape: [u32; 4],
    /// Where its bytes start, from the start of the data; none where it names a slab.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<u64>,
    /// Its bytes: the product of its shape times its dtype's size.
    pub length: u64,
    /// The SHA-256 of its bytes. Every tensor of a file has one; a frame's may not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<Sha256>,
    /// The slab its bytes were sent as, in place of bytes here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slab: Option<Sha256>,
}

/// The bytes `shape` of `dtype` takes, where that fits in a `u64`.
pub fn byte_length(dtype: Dtype, shape: [u32; 4]) -> Option<u64> {
    shape.iter().try_fold(dtype.size(), |bytes, &extent| {
        bytes.checked_mul(u64::from(extent))
    })
}

/// The SHA-256 of `bytes`.
pub fn sha256(bytes: &[u8]) -> Sha256 {
    Sha256::parse(&hex::encode(sha2::Sha256::digest(bytes))).expect("a SHA-256 is 64 hex digits")
}

/// A tensor to write: its name, dtype and shape, and its bytes here or a slab sent before.
#[derive(Clone, Copy, Debug)]
pub struct TensorOut<'a> {
    pub name: &'a str,
    pub dtype: Dtype,
    pub shape: [u32; 4],
    pub data: Data<'a>,
}

/// Where a written tensor's bytes are.
#[derive(Clone, Copy, Debug)]
pub enum Data<'a> {
    Inline(&'a [u8]),
    Slab(&'a Sha256),
}

/// The header of a container, as read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub kind: Kind,
    pub total_len: u64,
    pub manifest_len: u64,
    pub data_offset: u64,
    pub data_len: u64,
    pub seq_id: u64,
    pub continuity: Continuity,
}

fn round_up(value: u64) -> Option<u64> {
    value
        .checked_add(ALIGN - 1)
        .map(|value| value / ALIGN * ALIGN)
}

fn tensor_error(name: &str, why: impl Into<String>) -> Kpb2Error {
    Kpb2Error::Tensor {
        name: name.to_owned(),
        why: why.into(),
    }
}

/// Whether `entry` is a tensor a container may hold: a name that can be one, a shape its
/// length agrees with, and for a tensor of the catalog its dtype and channels.
fn check_entry(entry: &TensorEntry) -> Result<()> {
    let name = &entry.name;
    if !well_formed_name(name) {
        return Err(tensor_error(
            name,
            "a tensor's name is lowercase letters, digits and `_`, starting with a letter",
        ));
    }
    if let Some(spec) = tensor_spec(name)
        && (spec.dtype != entry.dtype || spec.channels != entry.shape[3])
    {
        return Err(tensor_error(
            name,
            format!(
                "it is {}×{}, and the catalog says {}×{}",
                entry.dtype.name(),
                entry.shape[3],
                spec.dtype.name(),
                spec.channels
            ),
        ));
    }
    let length = byte_length(entry.dtype, entry.shape)
        .ok_or_else(|| tensor_error(name, "its shape is too large to address"))?;
    if length != entry.length {
        return Err(tensor_error(
            name,
            format!(
                "its shape and dtype take {length} bytes, and it says {}",
                entry.length
            ),
        ));
    }
    Ok(())
}

/// Write a container of `kind`: `manifest` (an object, without `tensors`), and `tensors`,
/// each `hashed` or not. A file's tensors are always hashed and always inline.
pub fn write<W: Write>(
    out: &mut W,
    kind: Kind,
    seq_id: u64,
    continuity: Continuity,
    manifest: Map<String, Value>,
    tensors: &[TensorOut<'_>],
    hashed: bool,
) -> std::io::Result<u64> {
    let invalid = |why: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, why);
    let hashed = hashed || kind == Kind::File;
    let mut entries = Vec::with_capacity(tensors.len());
    let mut data_len = 0u64;
    for tensor in tensors {
        let length = byte_length(tensor.dtype, tensor.shape)
            .ok_or_else(|| invalid(format!("tensor `{}` is too large", tensor.name)))?;
        let mut entry = TensorEntry {
            name: tensor.name.to_owned(),
            dtype: tensor.dtype,
            shape: tensor.shape,
            offset: None,
            length,
            sha256: None,
            slab: None,
        };
        match tensor.data {
            Data::Inline(bytes) => {
                if bytes.len() as u64 != length {
                    return Err(invalid(format!(
                        "tensor `{}` has {} bytes and its shape takes {length}",
                        tensor.name,
                        bytes.len()
                    )));
                }
                entry.offset = Some(data_len);
                entry.sha256 = hashed.then(|| sha256(bytes));
                data_len = round_up(data_len + length)
                    .ok_or_else(|| invalid("the container is too large".to_owned()))?;
            }
            Data::Slab(slab) => {
                if kind == Kind::File {
                    return Err(invalid(format!(
                        "tensor `{}` names a slab: a file holds every tensor's bytes",
                        tensor.name
                    )));
                }
                entry.slab = Some(slab.clone());
            }
        }
        check_entry(&entry).map_err(|error| invalid(error.to_string()))?;
        if entries
            .iter()
            .any(|said: &TensorEntry| said.name == entry.name)
        {
            return Err(invalid(format!("tensor `{}` is written twice", entry.name)));
        }
        entries.push(entry);
    }
    let mut manifest = manifest;
    manifest.insert(
        "tensors".to_owned(),
        serde_json::to_value(&entries).map_err(|error| invalid(error.to_string()))?,
    );
    let manifest = serde_json::to_vec(&kerf_protocol::canonical_json(&Value::Object(manifest)))
        .map_err(|error| invalid(error.to_string()))?;
    let manifest_len = manifest.len() as u64;
    let data_offset = round_up(HEADER_LEN + manifest_len)
        .ok_or_else(|| invalid("the manifest is too large".to_owned()))?;
    let total_len = data_offset + data_len;
    let mut header = [0u8; HEADER_LEN as usize];
    header[0..4].copy_from_slice(&kind.magic());
    header[4..8].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    header[8..16].copy_from_slice(&total_len.to_le_bytes());
    header[16..24].copy_from_slice(&HEADER_LEN.to_le_bytes());
    header[24..32].copy_from_slice(&manifest_len.to_le_bytes());
    header[32..40].copy_from_slice(&data_offset.to_le_bytes());
    header[40..48].copy_from_slice(&data_len.to_le_bytes());
    header[48..56].copy_from_slice(&seq_id.to_le_bytes());
    header[56] = if kind == Kind::Request {
        continuity.code()
    } else {
        0
    };
    out.write_all(&header)?;
    out.write_all(&manifest)?;
    let zeros = [0u8; ALIGN as usize];
    out.write_all(&zeros[..(data_offset - HEADER_LEN - manifest_len) as usize])?;
    for tensor in tensors {
        if let Data::Inline(bytes) = tensor.data {
            out.write_all(bytes)?;
            let pad = round_up(bytes.len() as u64).unwrap_or_default() - bytes.len() as u64;
            out.write_all(&zeros[..pad as usize])?;
        }
    }
    Ok(total_len)
}

/// [`write`] to a new buffer.
pub fn encode(
    kind: Kind,
    seq_id: u64,
    continuity: Continuity,
    manifest: Map<String, Value>,
    tensors: &[TensorOut<'_>],
    hashed: bool,
) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    write(
        &mut out, kind, seq_id, continuity, manifest, tensors, hashed,
    )?;
    Ok(out)
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    let mut word = [0u8; 4];
    word.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(word)
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    let mut word = [0u8; 8];
    word.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(word)
}

/// The header at the start of `bytes`, checked against itself and `bytes`' length.
pub fn read_header(bytes: &[u8]) -> Result<Header> {
    let have = bytes.len() as u64;
    if have < HEADER_LEN {
        return Err(Kpb2Error::Truncated {
            need: HEADER_LEN,
            have,
        });
    }
    let header = header_alone(bytes)?;
    if header.total_len > have {
        return Err(Kpb2Error::Truncated {
            need: header.total_len,
            have,
        });
    }
    Ok(header)
}

/// The next container of a body as it comes, its bytes whole: none where the body ends before
/// its first byte. Its header is checked before the rest is read, and one longer than `most`
/// bytes is refused unread; one cut short is an error of kind `UnexpectedEof`. A reader hands
/// each frame of a stream on as soon as it is whole, before the frames after it arrive.
pub fn read_next<R: std::io::Read>(reader: &mut R, most: u64) -> std::io::Result<Option<Vec<u8>>> {
    let invalid = |error: Kpb2Error| std::io::Error::new(std::io::ErrorKind::InvalidData, error);
    let mut head = [0u8; HEADER_LEN as usize];
    let mut filled = 0;
    while filled < head.len() {
        match reader.read(&mut head[filled..]) {
            Ok(0) if filled == 0 => return Ok(None),
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    invalid(Kpb2Error::Truncated {
                        need: HEADER_LEN,
                        have: filled as u64,
                    }),
                ));
            }
            Ok(read) => filled += read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    let header = header_alone(&head).map_err(invalid)?;
    if header.total_len > most {
        return Err(invalid(Kpb2Error::Header(format!(
            "the container is {} bytes, more than the {most} read",
            header.total_len
        ))));
    }
    // Memory grows as bytes come, never on the header's word alone: a header that says more
    // than follows it costs what followed.
    use std::io::Read as _;
    let rest = header.total_len - HEADER_LEN;
    let mut bytes = head.to_vec();
    let read = reader.by_ref().take(rest).read_to_end(&mut bytes)? as u64;
    if read < rest {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            invalid(Kpb2Error::Truncated {
                need: header.total_len,
                have: HEADER_LEN + read,
            }),
        ));
    }
    Ok(Some(bytes))
}

/// The most bytes one response frame of frames `size` takes: its header, the longest manifest,
/// and every tensor of the catalog at the widest dtype, each padded. What a reader of a
/// session's answer takes from the server's word at most.
pub fn most_response_frame(size: [u32; 2]) -> u64 {
    let pixels = u64::from(size[0]) * u64::from(size[1]);
    let widest = Dtype::ALL
        .iter()
        .map(|dtype| dtype.size())
        .max()
        .unwrap_or(4);
    crate::posterior::CATALOG
        .iter()
        .fold(HEADER_LEN + MAX_MANIFEST_LEN + ALIGN, |most, spec| {
            let bytes = pixels
                .saturating_mul(u64::from(spec.channels))
                .saturating_mul(widest);
            most.saturating_add(bytes).saturating_add(ALIGN)
        })
}

/// The header of the first 64 bytes of `bytes`, checked against itself alone.
fn header_alone(bytes: &[u8]) -> Result<Header> {
    let mut magic = [0u8; 4];
    magic.copy_from_slice(&bytes[0..4]);
    let kind = Kind::from_magic(magic).ok_or(Kpb2Error::Magic {
        found: magic,
        wanted: Kind::File,
    })?;
    let version = u32_at(bytes, 4);
    if version != FORMAT_VERSION {
        return Err(Kpb2Error::UnknownVersion(version));
    }
    let flags = u32_at(bytes, 60);
    if flags != 0 {
        return Err(Kpb2Error::UnknownFlags(flags));
    }
    if bytes[57..60] != [0, 0, 0] {
        return Err(Kpb2Error::Header("bytes 57..60 are not zero".to_owned()));
    }
    let total_len = u64_at(bytes, 8);
    let manifest_offset = u64_at(bytes, 16);
    let manifest_len = u64_at(bytes, 24);
    let data_offset = u64_at(bytes, 32);
    let data_len = u64_at(bytes, 40);
    let seq_id = u64_at(bytes, 48);
    let continuity = Continuity::from_code(bytes[56]).ok_or_else(|| {
        Kpb2Error::Header(format!("continuity {} is none this Kerf knows", bytes[56]))
    })?;
    if manifest_offset != HEADER_LEN {
        return Err(Kpb2Error::Header(format!(
            "the manifest starts at {manifest_offset}, not {HEADER_LEN}"
        )));
    }
    if manifest_len > MAX_MANIFEST_LEN {
        return Err(Kpb2Error::Header(format!(
            "the manifest is {manifest_len} bytes, more than {MAX_MANIFEST_LEN}"
        )));
    }
    if !data_offset.is_multiple_of(ALIGN) || !total_len.is_multiple_of(ALIGN) {
        return Err(Kpb2Error::Header(
            "the data or the container does not end on a multiple of 64 bytes".to_owned(),
        ));
    }
    if HEADER_LEN + manifest_len > data_offset {
        return Err(Kpb2Error::Header(
            "the manifest runs into the data".to_owned(),
        ));
    }
    if data_offset.checked_add(data_len) != Some(total_len) {
        return Err(Kpb2Error::Header(
            "the data does not run to the container's end".to_owned(),
        ));
    }
    Ok(Header {
        kind,
        total_len,
        manifest_len,
        data_offset,
        data_len,
        seq_id,
        continuity,
    })
}

/// A container's manifest as its bytes say it, its `tensors` taken out of it: refused unless
/// every tensor's entry is one a container of the header's kind may hold, within the data the
/// header says there is.
fn read_manifest(
    header: &Header,
    manifest_bytes: &[u8],
) -> Result<(Map<String, Value>, Vec<TensorEntry>)> {
    let kind = header.kind;
    let mut manifest: Map<String, Value> = serde_json::from_slice(manifest_bytes)
        .map_err(|error| Kpb2Error::Manifest(format!("it is not a JSON object: {error}")))?;
    let entries: Vec<TensorEntry> = match manifest.remove("tensors") {
        Some(listed) => serde_json::from_value(listed)
            .map_err(|error| Kpb2Error::Manifest(format!("`tensors`: {error}")))?,
        None => return Err(Kpb2Error::Manifest("it has no `tensors`".to_owned())),
    };
    let mut placed: Vec<(u64, u64, &str)> = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        check_entry(entry)?;
        if entries[..index].iter().any(|said| said.name == entry.name) {
            return Err(tensor_error(&entry.name, "it is listed twice"));
        }
        match (entry.offset, &entry.slab) {
            (Some(offset), None) => {
                if !offset.is_multiple_of(ALIGN) {
                    return Err(tensor_error(
                        &entry.name,
                        "it does not start on a multiple of 64 bytes",
                    ));
                }
                let end = offset
                    .checked_add(entry.length)
                    .filter(|end| *end <= header.data_len)
                    .ok_or_else(|| {
                        tensor_error(&entry.name, "its bytes run past the container's end")
                    })?;
                placed.push((offset, end, &entry.name));
            }
            (None, Some(_)) if kind != Kind::File => {}
            (None, Some(_)) => {
                return Err(tensor_error(
                    &entry.name,
                    "it names a slab, and a file holds every tensor's bytes",
                ));
            }
            _ => {
                return Err(tensor_error(
                    &entry.name,
                    "it has either both an `offset` and a `slab`, or neither",
                ));
            }
        }
        if kind == Kind::File && entry.sha256.is_none() {
            return Err(tensor_error(
                &entry.name,
                "it has no SHA-256, which every tensor of a file has",
            ));
        }
    }
    placed.sort_unstable();
    for pair in placed.windows(2) {
        if pair[1].0 < pair[0].1 {
            return Err(tensor_error(
                pair[1].2,
                format!("its bytes overlap those of `{}`", pair[0].2),
            ));
        }
    }
    Ok((manifest, entries))
}

/// A container read in place: its header, its manifest, and each tensor's bytes as a slice of
/// the bytes it was read from, never copied.
#[derive(Clone, Debug)]
pub struct Container<'a> {
    pub header: Header,
    /// The manifest, with `tensors` taken out of it into [`Container::entries`].
    pub manifest: Map<String, Value>,
    pub entries: Vec<TensorEntry>,
    /// The container's own bytes.
    pub bytes: &'a [u8],
}

/// A tensor of a container, its bytes in place.
#[derive(Clone, Copy, Debug)]
pub struct TensorView<'a> {
    pub entry: &'a TensorEntry,
    /// Its bytes, or none where it names a slab.
    pub data: Option<&'a [u8]>,
}

impl<'a> Container<'a> {
    /// The container at the start of `bytes`, of `kind`: refused unless the header, manifest
    /// and every tensor's entry are what they say. The bytes after it are not read.
    pub fn parse(bytes: &'a [u8], kind: Kind) -> Result<Self> {
        let header = read_header(bytes).map_err(|error| match error {
            Kpb2Error::Magic { found, .. } => Kpb2Error::Magic {
                found,
                wanted: kind,
            },
            other => other,
        })?;
        if header.kind != kind {
            return Err(Kpb2Error::Magic {
                found: header.kind.magic(),
                wanted: kind,
            });
        }
        let bytes = &bytes[..header.total_len as usize];
        let manifest_bytes =
            &bytes[HEADER_LEN as usize..(HEADER_LEN + header.manifest_len) as usize];
        let (manifest, entries) = read_manifest(&header, manifest_bytes)?;
        Ok(Self {
            header,
            manifest,
            entries,
            bytes,
        })
    }

    /// Each tensor, its bytes in place.
    pub fn tensors(&self) -> impl Iterator<Item = TensorView<'_>> {
        self.entries.iter().map(|entry| TensorView {
            entry,
            data: self.data_of(entry),
        })
    }

    fn data_of(&self, entry: &TensorEntry) -> Option<&'a [u8]> {
        let start = self.header.data_offset + entry.offset?;
        Some(&self.bytes[start as usize..(start + entry.length) as usize])
    }

    /// The tensor of `name`.
    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.entries
            .iter()
            .find(|entry| entry.name == name)
            .map(|entry| TensorView {
                entry,
                data: self.data_of(entry),
            })
    }

    /// Check every tensor that has a SHA-256 against its bytes.
    pub fn verify_hashes(&self) -> Result<()> {
        for tensor in self.tensors() {
            if let (Some(said), Some(data)) = (&tensor.entry.sha256, tensor.data)
                && sha256(data) != *said
            {
                return Err(Kpb2Error::Hash {
                    name: tensor.entry.name.clone(),
                });
            }
        }
        Ok(())
    }

    /// The manifest, `tensors` included, as `M`.
    pub fn manifest_as<M: DeserializeOwned>(&self) -> Result<M> {
        let mut manifest = self.manifest.clone();
        manifest.insert(
            "tensors".to_owned(),
            serde_json::to_value(&self.entries)
                .map_err(|error| Kpb2Error::Manifest(error.to_string()))?,
        );
        serde_json::from_value(Value::Object(manifest))
            .map_err(|error| Kpb2Error::Manifest(error.to_string()))
    }
}

/// Each container of `kind` in `body`, one after the other: refused at the first that is not
/// one, or where bytes are left over.
pub fn split(body: &[u8], kind: Kind) -> Result<Vec<Container<'_>>> {
    let mut found = Vec::new();
    let mut rest = body;
    while !rest.is_empty() {
        let container = Container::parse(rest, kind)?;
        rest = &rest[container.header.total_len as usize..];
        found.push(container);
    }
    Ok(found)
}

/// The tensor a `.kpb2` file is footage by: the frames a render model made.
pub const FOOTAGE_TENSOR: &str = "hdr_linear_rgb";

/// A `.kpb2` file read where it lies: its header and manifest, and no tensor's bytes, which
/// are read from the file as they are asked for. A file of many frames is known, checked and
/// played without ever being held whole.
#[derive(Clone, Debug)]
pub struct FileIndex {
    pub header: Header,
    /// The manifest, with `tensors` taken out of it into [`FileIndex::entries`].
    pub manifest: Map<String, Value>,
    pub entries: Vec<TensorEntry>,
}

/// What a `.kpb2` file a render model answered is as footage: frame `n` of it is slice `n` of
/// [`FOOTAGE_TENSOR`], linear Rec.709 radiance, scene-referred, three `f16`s a pixel from the
/// top left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Footage {
    pub frames: u32,
    /// Width and height.
    pub size: [u32; 2],
    /// The time from a frame to the next: the first frame's `dt_flicks`.
    pub dt_flicks: i64,
    /// Where frame 0's bytes start, from the start of the file.
    pub offset: u64,
    /// The bytes of one frame.
    pub frame_bytes: u64,
}

impl Footage {
    /// Where frame `frame`'s bytes start, from the start of the file; none past the last.
    pub fn frame_offset(&self, frame: u32) -> Option<u64> {
        (frame < self.frames).then(|| self.offset + u64::from(frame) * self.frame_bytes)
    }
}

fn invalid(error: Kpb2Error) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, error)
}

impl FileIndex {
    /// The index of the `.kpb2` file `reader` is at the start of, which is `have` bytes long:
    /// refused, as [`Container::parse`] refuses it, unless the header, the manifest and every
    /// tensor's entry are what they say. What is wrong with the file is an error of kind
    /// `InvalidData` holding the [`Kpb2Error`].
    pub fn read<R: std::io::Read>(reader: &mut R, have: u64) -> std::io::Result<Self> {
        let mut head = [0u8; HEADER_LEN as usize];
        if have < HEADER_LEN {
            return Err(invalid(Kpb2Error::Truncated {
                need: HEADER_LEN,
                have,
            }));
        }
        reader.read_exact(&mut head)?;
        let header = header_alone(&head).map_err(invalid)?;
        if header.kind != Kind::File {
            return Err(invalid(Kpb2Error::Magic {
                found: header.kind.magic(),
                wanted: Kind::File,
            }));
        }
        if header.total_len > have {
            return Err(invalid(Kpb2Error::Truncated {
                need: header.total_len,
                have,
            }));
        }
        let mut manifest = vec![0u8; header.manifest_len as usize];
        reader.read_exact(&mut manifest)?;
        let (manifest, entries) = read_manifest(&header, &manifest).map_err(invalid)?;
        Ok(Self {
            header,
            manifest,
            entries,
        })
    }

    /// The entry of the tensor of `name`.
    pub fn entry(&self, name: &str) -> Option<&TensorEntry> {
        self.entries.iter().find(|entry| entry.name == name)
    }

    /// What the file is as footage. Refused where it holds no [`FOOTAGE_TENSOR`], which is a
    /// file of what a render model is sent and not of what one made, and where that tensor is
    /// not the frames and size the manifest says, or the manifest says no time between frames.
    pub fn footage(&self) -> Result<Footage> {
        #[derive(Deserialize)]
        struct Said {
            frames: u32,
            size: [u32; 2],
            stream_c: Vec<Timed>,
        }
        #[derive(Deserialize)]
        struct Timed {
            clock: Ticking,
        }
        #[derive(Deserialize)]
        struct Ticking {
            dt_flicks: i64,
        }
        let entry = self.entry(FOOTAGE_TENSOR).ok_or_else(|| {
            tensor_error(
                FOOTAGE_TENSOR,
                "the file has none: it holds what a render model is sent, not the frames one made, so it has no picture to show until a render model answers it",
            )
        })?;
        let said: Said = serde_json::from_value(Value::Object(self.manifest.clone()))
            .map_err(|error| Kpb2Error::Manifest(error.to_string()))?;
        let [width, height] = said.size;
        if said.frames == 0 || width == 0 || height == 0 {
            return Err(Kpb2Error::Manifest(format!(
                "it says {} frames of {width}x{height}, which is no picture",
                said.frames
            )));
        }
        if entry.shape != [said.frames, height, width, 3] || entry.dtype != Dtype::F16 {
            return Err(tensor_error(
                FOOTAGE_TENSOR,
                format!(
                    "it is {} {:?}, and the manifest says {} frames of {width}x{height}",
                    entry.dtype.name(),
                    entry.shape,
                    said.frames
                ),
            ));
        }
        let dt_flicks = said
            .stream_c
            .first()
            .map(|first| first.clock.dt_flicks)
            .filter(|dt| *dt > 0)
            .ok_or_else(|| {
                Kpb2Error::Manifest(
                    "its first frame's clock says no time to the next frame (`dt_flicks`), so it has no frame rate"
                        .to_owned(),
                )
            })?;
        let offset = entry
            .offset
            .ok_or_else(|| tensor_error(FOOTAGE_TENSOR, "it has no bytes in the file"))?;
        Ok(Footage {
            frames: said.frames,
            size: said.size,
            dt_flicks,
            offset: self.header.data_offset + offset,
            frame_bytes: entry.length / u64::from(said.frames),
        })
    }

    /// Check every tensor's bytes in `file`, the file this is the index of, against its
    /// SHA-256, as [`Container::verify_hashes`] does of a container held whole: read through
    /// once, never held. What is wrong is an error of kind `InvalidData` holding the
    /// [`Kpb2Error::Hash`].
    pub fn verify_hashes<R: std::io::Read + std::io::Seek>(
        &self,
        file: &mut R,
    ) -> std::io::Result<()> {
        let mut block = vec![0u8; 1 << 20];
        for entry in &self.entries {
            let (Some(said), Some(offset)) = (&entry.sha256, entry.offset) else {
                continue;
            };
            file.seek(std::io::SeekFrom::Start(self.header.data_offset + offset))?;
            let mut hash = sha2::Sha256::new();
            let mut left = entry.length;
            while left > 0 {
                let most = left.min(block.len() as u64) as usize;
                file.read_exact(&mut block[..most])?;
                hash.update(&block[..most]);
                left -= most as u64;
            }
            let found = Sha256::parse(&hex::encode(hash.finalize()));
            if found.as_ref() != Some(said) {
                return Err(invalid(Kpb2Error::Hash {
                    name: entry.name.clone(),
                }));
            }
        }
        Ok(())
    }
}

impl TensorView<'_> {
    /// Element `index` of an `f16` or `f32` tensor, as an `f32`; none past its end or of
    /// another dtype.
    pub fn float(&self, index: usize) -> Option<f32> {
        let data = self.data?;
        match self.entry.dtype {
            Dtype::F16 => {
                let at = index.checked_mul(2)?;
                let bytes = data.get(at..at + 2)?;
                Some(crate::posterior::f32_from_f16(u16::from_le_bytes([
                    bytes[0], bytes[1],
                ])))
            }
            Dtype::F32 => {
                let at = index.checked_mul(4)?;
                let bytes = data.get(at..at + 4)?;
                Some(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            }
            _ => None,
        }
    }

    /// Element `index` of an integer tensor, as an `i64`; none past its end or of a float
    /// dtype.
    pub fn integer(&self, index: usize) -> Option<i64> {
        let data = self.data?;
        let size = self.entry.dtype.size() as usize;
        let at = index.checked_mul(size)?;
        let bytes = data.get(at..at + size)?;
        match self.entry.dtype {
            Dtype::U8 => Some(i64::from(bytes[0])),
            Dtype::U16 => Some(i64::from(u16::from_le_bytes([bytes[0], bytes[1]]))),
            Dtype::U32 => Some(i64::from(u32::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3],
            ]))),
            Dtype::I32 => Some(i64::from(i32::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3],
            ]))),
            Dtype::F16 | Dtype::F32 => None,
        }
    }

    /// The elements of one frame: `[H, W, C]` of `[T, H, W, C]`.
    pub fn frame_len(&self) -> usize {
        let [_, height, width, channels] = self.entry.shape;
        height as usize * width as usize * channels as usize
    }
}

/// What a `.kpb2` file's manifest says: its frames, their size, each tensor, each frame's
/// Stream C, and how it was held out where it is training data.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Kpb2Manifest {
    /// `T`.
    pub frames: u32,
    /// Width and height of every tensor.
    pub size: [u32; 2],
    #[serde(default)]
    pub tensors: Vec<TensorEntry>,
    /// Each frame's Stream C, whole: `T` of them.
    pub stream_c: Vec<StreamC>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cross_time_holdout: Option<CrossTimeHoldout>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

/// How a training file was made so that no frame sees itself: each target frame's observed
/// colours were reprojected from other frames alone, and some of them were hidden.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossTimeHoldout {
    /// The frames the model is to make, each with the anchor frames its observations came
    /// from.
    pub targets: Vec<HoldoutTarget>,
    /// The tensor of what each target frame truly looked like (`target_rgb`).
    pub target_tensor: String,
    /// The tensor of which frame each pixel's observation came from (`obs_source_frame`): of
    /// the anchors it was fused from, the one that weighs most.
    pub source_tensor: String,
    pub exposure: PartialExposure,
    /// What a target's observation is ([`HOLDOUT_OBSERVATION_VERSION`]). A file that does not
    /// say is of version 1.
    #[serde(default = "first_observation_version")]
    pub observation_version: u32,
}

/// What a held-out frame's observation is, which [`verify_cross_time_holdout`] refuses any
/// other of.
///
/// - 1: `precision` is `+inf` where a pixel is observed, and `footage_rgb` the colour of the
///   one nearest anchor that saw it.
/// - 2: `precision` is finite, the sum of the weights of the anchors that saw the pixel, and
///   `footage_rgb` their colours' mean by those weights; `anisotropy` may be there.
pub const HOLDOUT_OBSERVATION_VERSION: u32 = 2;

fn first_observation_version() -> u32 {
    1
}

/// The `min_precision` that holds a model to every observed pixel
/// ([`verify_posterior_consistency`]): the least number above 0, which the precision of every
/// observed pixel is at least, and that of an unobserved one, 0, is not.
pub const EVERY_OBSERVED_PIXEL: f64 = f64::MIN_POSITIVE;

/// A target frame `t` and the anchors `s`, each not `t`, it was observed from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HoldoutTarget {
    pub frame: u32,
    pub anchors: Vec<u32>,
}

/// Which observed pixels were hidden from the model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartialExposure {
    /// How they were chosen: `patches`, `entities`, `handles`, or a later way's name.
    pub method: String,
    /// The share of observed pixels left exposed.
    pub keep_ratio: f64,
    pub seed: u64,
    /// The tensor of which pixels were left (`exposure_mask`), where there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask_tensor: Option<String>,
}

/// What [`verify_cross_time_holdout`] counted.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HoldoutReport {
    pub targets: u32,
    /// Pixels of target frames with an observation, each from an anchor.
    pub observed: u64,
    /// Pixels of target frames with none.
    pub unobserved: u64,
}

/// Check that a training file holds to its holdout: every target frame `t` has anchors, none
/// of them `t`, and every pixel of `t` observed from a frame was observed from one of its
/// anchors, never from `t` itself; where an exposure mask hides a pixel, it carries no
/// observation; and the target tensor is there, the size of the frames. The file's own word is
/// not taken for it: where a pixel of `t` has no observation, or is hidden, its light
/// (`direct_radiance`, which a model is always shown), its footage, its footage's alpha, its
/// precision and its anisotropy are each 0 where the file has them; and where it has one, its
/// precision, where the file has it, is finite and above 0, and its anisotropy finite. A file whose observations are of
/// another version than [`HOLDOUT_OBSERVATION_VERSION`] is refused before any pixel is read.
/// What is wrong is the first pixel that is.
pub fn verify_cross_time_holdout(
    file: &Container<'_>,
) -> std::result::Result<HoldoutReport, String> {
    let manifest: Kpb2Manifest = file.manifest_as().map_err(|error| error.to_string())?;
    let holdout = manifest
        .cross_time_holdout
        .as_ref()
        .ok_or("the file says no cross-time holdout")?;
    if holdout.observation_version != HOLDOUT_OBSERVATION_VERSION {
        return Err(format!(
            "the holdout's observations are of version {}, and this Kerf reads version {HOLDOUT_OBSERVATION_VERSION}: its precision and footage do not mean what they do here, so pack the file again",
            holdout.observation_version
        ));
    }
    let frames = manifest.frames;
    let [width, height] = manifest.size;
    let target = file
        .tensor(&holdout.target_tensor)
        .ok_or_else(|| format!("it has no target tensor `{}`", holdout.target_tensor))?;
    if target.entry.shape[..3] != [frames, height, width] {
        return Err(format!(
            "target tensor `{}` is not {frames} frames of {width}×{height}",
            holdout.target_tensor
        ));
    }
    let source = file
        .tensor(&holdout.source_tensor)
        .ok_or_else(|| format!("it has no source tensor `{}`", holdout.source_tensor))?;
    if source.entry.dtype != Dtype::I32 || source.entry.shape != [frames, height, width, 1] {
        return Err(format!(
            "source tensor `{}` is not i32×1 of {frames} frames of {width}×{height}",
            holdout.source_tensor
        ));
    }
    let mask = match &holdout.exposure.mask_tensor {
        Some(name) => {
            let mask = file
                .tensor(name)
                .ok_or_else(|| format!("it has no exposure mask `{name}`"))?;
            if mask.entry.dtype != Dtype::U8 || mask.entry.shape != [frames, height, width, 1] {
                return Err(format!(
                    "exposure mask `{name}` is not u8×1 of {frames} frames of {width}×{height}"
                ));
            }
            Some(mask)
        }
        None => None,
    };
    if holdout.targets.is_empty() {
        return Err("the holdout names no target frames".to_owned());
    }
    // What carries an observation into a frame, by the catalog's names: none of it may be
    // where a target frame's pixel has no observation, whatever the source tensor says.
    let mut carriers = Vec::new();
    for name in [
        "direct_radiance",
        "footage_rgb",
        "footage_alpha",
        "precision",
        "anisotropy",
    ] {
        let Some(view) = file.tensor(name) else {
            continue;
        };
        let spec = crate::posterior::tensor_spec(name).expect("a tensor of the catalog");
        if view.entry.dtype != spec.dtype
            || view.entry.shape != [frames, height, width, spec.channels]
        {
            return Err(format!(
                "`{name}` is not {}×{} of {frames} frames of {width}×{height}",
                spec.dtype.name(),
                spec.channels
            ));
        }
        carriers.push((name, spec.channels as usize, view));
    }
    let pixels = height as usize * width as usize;
    let mut report = HoldoutReport::default();
    let mut seen = Vec::new();
    for target in &holdout.targets {
        let t = target.frame;
        if t >= frames {
            return Err(format!(
                "target frame {t} is past the file's {frames} frames"
            ));
        }
        if seen.contains(&t) {
            return Err(format!("target frame {t} is listed twice"));
        }
        seen.push(t);
        if target.anchors.is_empty() {
            return Err(format!("target frame {t} has no anchor frames"));
        }
        if let Some(anchor) = target
            .anchors
            .iter()
            .find(|anchor| **anchor == t || **anchor >= frames)
        {
            return Err(format!(
                "target frame {t} names anchor {anchor}: an anchor is another frame of the file"
            ));
        }
        for pixel in 0..pixels {
            let at = t as usize * pixels + pixel;
            let from = source
                .integer(at)
                .ok_or("the source tensor has no bytes here")?;
            let (row, column) = (pixel / width as usize, pixel % width as usize);
            let hidden = match &mask {
                Some(mask) => {
                    mask.integer(at)
                        .ok_or("the exposure mask has no bytes here")?
                        == 0
                }
                None => false,
            };
            if from < 0 || hidden {
                for (name, channels, view) in &carriers {
                    for channel in 0..*channels {
                        let value = view
                            .float(at * channels + channel)
                            .ok_or_else(|| format!("`{name}` has no bytes here"))?;
                        if value != 0.0 {
                            return Err(format!(
                                "pixel ({column}, {row}) of target frame {t} has no observation, and its `{name}` is {value}, not 0"
                            ));
                        }
                    }
                }
            }
            if from < 0 {
                report.unobserved += 1;
                continue;
            }
            if from == i64::from(t) {
                return Err(format!(
                    "pixel ({column}, {row}) of target frame {t} is observed from frame {t} itself"
                ));
            }
            if !target
                .anchors
                .iter()
                .any(|anchor| i64::from(*anchor) == from)
            {
                return Err(format!(
                    "pixel ({column}, {row}) of target frame {t} is observed from frame {from}, which is none of its anchors"
                ));
            }
            if hidden {
                return Err(format!(
                    "pixel ({column}, {row}) of target frame {t} is hidden and still carries an observation"
                ));
            }
            if let Some((_, _, precision)) = carriers.iter().find(|(name, ..)| *name == "precision")
            {
                let known = precision.float(at).ok_or("`precision` has no bytes here")?;
                if !(known.is_finite() && known > 0.0) {
                    return Err(format!(
                        "pixel ({column}, {row}) of target frame {t} is observed, and its `precision` is {known}, not a finite number above 0"
                    ));
                }
            }
            if let Some((_, channels, anisotropy)) =
                carriers.iter().find(|(name, ..)| *name == "anisotropy")
            {
                for channel in 0..*channels {
                    let metric = anisotropy
                        .float(at * channels + channel)
                        .ok_or("`anisotropy` has no bytes here")?;
                    if !metric.is_finite() {
                        return Err(format!(
                            "pixel ({column}, {row}) of target frame {t} is observed, and its `anisotropy` is {metric}, not a finite number"
                        ));
                    }
                }
            }
            report.observed += 1;
        }
        report.targets += 1;
    }
    Ok(report)
}

/// What a request frame's manifest says beside its tensors.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RequestManifest {
    /// The frame's Stream C as an RFC 7386 merge patch over the session's last
    /// ([`crate::posterior::merge_patch`]); the first frame's is whole. A server that answers a
    /// body of frames with a success has taken every frame's patch, whether it made the frame or
    /// not; one that refuses the body took none of them.
    pub stream_c: Value,
    #[serde(default)]
    pub tensors: Vec<TensorEntry>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

/// What a response frame's manifest says beside its tensors.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResponseManifest {
    /// How long the model took over the frame, in milliseconds.
    pub elapsed_ms: f64,
    /// The root mean square of what the model made less `footage_rgb`, over the pixels the
    /// policy says are observed; none where it says none are.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_consistency_rms: Option<f64>,
    /// Why the frame was not made; then it has no tensors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// What the model learned of the scene's surfaces, as its own: which tensors of this
    /// frame hold it and what they mean.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_memory_delta: Option<Value>,
    #[serde(default)]
    pub tensors: Vec<TensorEntry>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

/// `value`, a manifest, as the object [`write`] is handed, without its `tensors`.
pub fn manifest_object<M: Serialize>(value: &M) -> std::io::Result<Map<String, Value>> {
    match serde_json::to_value(value) {
        Ok(Value::Object(mut map)) => {
            map.remove("tensors");
            Ok(map)
        }
        Ok(_) => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "a manifest is a JSON object",
        )),
        Err(error) => Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, error)),
    }
}

/// A tensor of a frame, owned: its bytes, or a slab sent before.
#[derive(Clone, Debug, PartialEq)]
pub struct PacketTensor {
    pub name: String,
    pub dtype: Dtype,
    pub shape: [u32; 4],
    pub data: PacketData,
}

/// Where an owned tensor's bytes are.
#[derive(Clone, Debug, PartialEq)]
pub enum PacketData {
    Inline(Vec<u8>),
    Slab(Sha256),
}

impl PacketTensor {
    /// A float tensor of `values`, as `f16` (nearest, ties to even) or `f32`.
    pub fn floats(name: &str, dtype: Dtype, shape: [u32; 4], values: &[f32]) -> Self {
        let bytes = match dtype {
            Dtype::F16 => values
                .iter()
                .flat_map(|value| crate::posterior::f16_from_f32(*value).to_le_bytes())
                .collect(),
            _ => values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        };
        Self {
            name: name.to_owned(),
            dtype,
            shape,
            data: PacketData::Inline(bytes),
        }
    }

    /// An integer tensor of `values`, each as `dtype` holds it (wrapping where it does not).
    pub fn integers(name: &str, dtype: Dtype, shape: [u32; 4], values: &[i64]) -> Self {
        let bytes = values
            .iter()
            .flat_map(|value| match dtype {
                Dtype::U8 => vec![*value as u8],
                Dtype::U16 => (*value as u16).to_le_bytes().to_vec(),
                Dtype::I32 => (*value as i32).to_le_bytes().to_vec(),
                _ => (*value as u32).to_le_bytes().to_vec(),
            })
            .collect();
        Self {
            name: name.to_owned(),
            dtype,
            shape,
            data: PacketData::Inline(bytes),
        }
    }

    /// The bytes it holds, where it holds them here.
    pub fn bytes(&self) -> Option<&[u8]> {
        match &self.data {
            PacketData::Inline(bytes) => Some(bytes),
            PacketData::Slab(_) => None,
        }
    }

    /// The elements of a float tensor held here, as `f32`s.
    pub fn to_floats(&self) -> Option<Vec<f32>> {
        let bytes = self.bytes()?;
        match self.dtype {
            Dtype::F16 => Some(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|half| crate::posterior::f32_from_f16(u16::from_le_bytes(*half)))
                    .collect(),
            ),
            Dtype::F32 => Some(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word))
                    .collect(),
            ),
            _ => None,
        }
    }

    fn out(&self) -> TensorOut<'_> {
        TensorOut {
            name: &self.name,
            dtype: self.dtype,
            shape: self.shape,
            data: match &self.data {
                PacketData::Inline(bytes) => Data::Inline(bytes),
                PacketData::Slab(slab) => Data::Slab(slab),
            },
        }
    }
}

/// One frame a session is sent: its sequence number, its whole Stream C (whose clock says its
/// continuity), and its tensors of Streams A and B, each `[1, H, W, C]`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameRequest {
    pub seq_id: u64,
    pub stream_c: StreamC,
    pub tensors: Vec<PacketTensor>,
}

/// One frame a session answers.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameResponse {
    pub seq_id: u64,
    pub manifest: ResponseManifest,
    pub tensors: Vec<PacketTensor>,
}

impl FrameResponse {
    /// The tensor of `name`.
    pub fn tensor(&self, name: &str) -> Option<&PacketTensor> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }
}

/// The frames of one session as they are sent: each Stream C a merge patch over the one
/// before it ([`crate::posterior::merge_diff`]), the first whole.
#[derive(Clone, Debug, Default)]
pub struct FrameEncoder {
    last: Option<Value>,
}

impl FrameEncoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// A body of `frames`, one after the other.
    pub fn encode(&mut self, frames: &[FrameRequest]) -> std::io::Result<Vec<u8>> {
        let mut body = Vec::new();
        for frame in frames {
            let now = serde_json::to_value(&frame.stream_c)
                .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
            let patch = match &self.last {
                Some(last) => crate::posterior::merge_diff(last, &now),
                None => now.clone(),
            };
            let manifest = RequestManifest {
                stream_c: patch,
                tensors: Vec::new(),
                extra: Map::new(),
            };
            let tensors: Vec<TensorOut<'_>> = frame.tensors.iter().map(PacketTensor::out).collect();
            write(
                &mut body,
                Kind::Request,
                frame.seq_id,
                frame.stream_c.clock.continuity,
                manifest_object(&manifest)?,
                &tensors,
                false,
            )?;
            self.last = Some(now);
        }
        Ok(body)
    }
}

/// The response frames of `body`, each tensor's bytes copied out and checked against its
/// SHA-256 where it has one.
pub fn decode_responses(body: &[u8]) -> Result<Vec<FrameResponse>> {
    split(body, Kind::Response)?
        .into_iter()
        .map(|frame| {
            frame.verify_hashes()?;
            let manifest: ResponseManifest = frame.manifest_as()?;
            let tensors = frame
                .tensors()
                .map(|view| {
                    let data = match (view.data, &view.entry.slab) {
                        (Some(bytes), _) => PacketData::Inline(bytes.to_vec()),
                        (None, Some(slab)) => PacketData::Slab(slab.clone()),
                        (None, None) => unreachable_entry(&view.entry.name)?,
                    };
                    Ok(PacketTensor {
                        name: view.entry.name.clone(),
                        dtype: view.entry.dtype,
                        shape: view.entry.shape,
                        data,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(FrameResponse {
                seq_id: frame.header.seq_id,
                manifest,
                tensors,
            })
        })
        .collect()
}

/// A parsed entry has bytes here or a slab; one with neither was refused when it was read.
fn unreachable_entry(name: &str) -> Result<PacketData> {
    Err(tensor_error(name, "it has neither bytes nor a slab"))
}

/// One frame of pixel-aligned multi-AOV geometry, radiance, and Stream C metadata fed into the
/// single canonical Posterior v2 `.kpb2` file writer ([`encode_canonical_sequence_kpb2`]).
pub struct CanonicalSequenceFrame<'a> {
    pub width: u32,
    pub height: u32,
    /// Linear Rec.709 scene-referred radiance `[H * W * 3]` (encoded as `f16`).
    pub direct_radiance: &'a [f32],
    /// Planar Camera-Z depth in metres `[H * W]` (`+inf` on sky/miss, encoded as `f32`).
    pub depth: &'a [f32],
    /// World-space surface XYZ `[H * W * 3]` (`NaN` on sky/miss, encoded as `f32`).
    pub world_xyz: &'a [f32],
    /// Rest-frame / canonical-pose entity XYZ `[H * W * 3]` (`NaN` on sky/miss, encoded as `f32`).
    pub canonical_xyz: &'a [f32],
    /// Camera-space unit surface normals `[H * W * 3]` (`NaN` on sky/miss, encoded as `f16`).
    pub normals_cam: &'a [f32],
    /// Backward optical flow in pixels to the previous frame (`+x right, +y down`, `[H * W * 2]`, `f16`).
    pub motion_bwd: &'a [f32],
    /// Per-pixel instance ID `[H * W]` (`0` on sky/miss, encoded as `u32`).
    pub entity_id: &'a [u32],
    /// Structured per-frame Stream C world state (camera, clock, lighting, entities, audio window).
    pub stream_c: StreamC,
    /// Optional decomposed Stream A linear radiance passes `[H * W * 3]` (encoded as `f16`).
    pub indirect_diffuse: Option<&'a [f32]>,
    pub indirect_specular: Option<&'a [f32]>,
    pub volume_radiance: Option<&'a [f32]>,
    pub sss_radiance: Option<&'a [f32]>,
}

/// Canonical Posterior v2 `.kpb2` sequence writer shared across interactive simulation rollouts
/// (`kerf-world`) and offline dataset generation, guaranteeing `canonical_xyz`, `entity_id`,
/// `normals_cam`, `motion_bwd`, and `StreamC` schema compliance in one place.
pub fn encode_canonical_sequence_kpb2(
    frames: &[CanonicalSequenceFrame<'_>],
    extra: Map<String, Value>,
) -> Result<Vec<u8>> {
    if frames.is_empty() {
        return Err(Kpb2Error::Manifest(
            "cannot encode an empty frame sequence to `.kpb2`".to_owned(),
        ));
    }
    let t = u32::try_from(frames.len())
        .map_err(|_| Kpb2Error::Manifest("frame count exceeds u32::MAX".to_owned()))?;
    let (w, h) = (frames[0].width, frames[0].height);
    let n_px = (w as usize)
        .checked_mul(h as usize)
        .ok_or_else(|| Kpb2Error::Manifest("frame resolution overflow".to_owned()))?;
    let total_px = frames
        .len()
        .checked_mul(n_px)
        .ok_or_else(|| Kpb2Error::Manifest("sequence pixel count overflow".to_owned()))?;

    let mut rgb_f16 = Vec::with_capacity(total_px * 6);
    let mut depth_f32 = Vec::with_capacity(total_px * 4);
    let mut world_f32 = Vec::with_capacity(total_px * 12);
    let mut canonical_f32 = Vec::with_capacity(total_px * 12);
    let mut norm_f16 = Vec::with_capacity(total_px * 6);
    let mut flow_f16 = Vec::with_capacity(total_px * 4);
    let mut id_u32 = Vec::with_capacity(total_px * 4);
    let opt_names = [
        "indirect_diffuse",
        "indirect_specular",
        "volume_radiance",
        "sss_radiance",
    ];
    fn opt_of<'a>(f: &CanonicalSequenceFrame<'a>) -> [Option<&'a [f32]>; 4] {
        [
            f.indirect_diffuse,
            f.indirect_specular,
            f.volume_radiance,
            f.sss_radiance,
        ]
    }
    let mut opt_bufs: [Option<Vec<u8>>; 4] = std::array::from_fn(|k| {
        frames
            .iter()
            .all(|f| opt_of(f)[k].is_some())
            .then(|| Vec::with_capacity(total_px * 6))
    });
    let mut stream_c = Vec::with_capacity(frames.len());
    let pack_f16 = |dst: &mut Vec<u8>, src: &[f32]| {
        for &v in src {
            dst.extend_from_slice(&crate::posterior::f16_from_f32(v).to_le_bytes());
        }
    };
    let pack_f32 = |dst: &mut Vec<u8>, src: &[f32]| {
        for &v in src {
            dst.extend_from_slice(&v.to_le_bytes());
        }
    };

    for (fi, f) in frames.iter().enumerate() {
        if f.width != w || f.height != h {
            return Err(Kpb2Error::Manifest(format!(
                "frame {fi} size {}x{} disagrees with frame 0 size {w}x{h}",
                f.width, f.height
            )));
        }
        if f.direct_radiance.len() != n_px * 3
            || f.depth.len() != n_px
            || f.world_xyz.len() != n_px * 3
            || f.canonical_xyz.len() != n_px * 3
            || f.normals_cam.len() != n_px * 3
            || f.motion_bwd.len() != n_px * 2
            || f.entity_id.len() != n_px
        {
            return Err(Kpb2Error::Manifest(format!(
                "frame {fi} AOV buffer lengths do not match {w}x{h}"
            )));
        }
        pack_f16(&mut rgb_f16, f.direct_radiance);
        pack_f32(&mut depth_f32, f.depth);
        pack_f32(&mut world_f32, f.world_xyz);
        pack_f32(&mut canonical_f32, f.canonical_xyz);
        pack_f16(&mut norm_f16, f.normals_cam);
        pack_f16(&mut flow_f16, f.motion_bwd);
        for &id in f.entity_id {
            id_u32.extend_from_slice(&id.to_le_bytes());
        }
        for (slot, slice) in opt_bufs.iter_mut().zip(opt_of(f)) {
            if let (Some(dst), Some(src)) = (slot.as_mut(), slice) {
                if src.len() != n_px * 3 {
                    return Err(Kpb2Error::Manifest(format!(
                        "frame {fi} optional transport buffer length does not match {w}x{h}"
                    )));
                }
                pack_f16(dst, src);
            }
        }
        stream_c.push(f.stream_c.clone());
    }

    let mk = |name, dtype, ch, bytes| TensorOut {
        name,
        dtype,
        shape: [t, h, w, ch],
        data: Data::Inline(bytes),
    };
    let mut tensors = vec![
        mk("direct_radiance", Dtype::F16, 3, &rgb_f16),
        mk("depth", Dtype::F32, 1, &depth_f32),
        mk("world_xyz", Dtype::F32, 3, &world_f32),
        mk("canonical_xyz", Dtype::F32, 3, &canonical_f32),
        mk("normals_cam", Dtype::F16, 3, &norm_f16),
        mk("motion_bwd", Dtype::F16, 2, &flow_f16),
        mk("entity_id", Dtype::U32, 1, &id_u32),
    ];
    for (name, buf) in opt_names.into_iter().zip(&opt_bufs) {
        if let Some(bytes) = buf {
            tensors.push(mk(name, Dtype::F16, 3, bytes));
        }
    }

    let kpb2_manifest = Kpb2Manifest {
        frames: t,
        size: [w, h],
        tensors: Vec::new(),
        stream_c,
        cross_time_holdout: None,
        extra,
    };
    let manifest =
        manifest_object(&kpb2_manifest).map_err(|e| Kpb2Error::Manifest(e.to_string()))?;
    encode(Kind::File, 0, Continuity::Cut, manifest, &tensors, true)
        .map_err(|e| Kpb2Error::Manifest(e.to_string()))
}

/// Minimum eigenvalue $\lambda_{\min}(G)$ of a packed symmetric 2×2 pullback metric tensor
/// `[g11, g12, g22]`, matching `eigen_2x2_symmetric` in `services/kerf-gen`.
#[inline]
pub fn metric_tensor_min_eigenvalue(g11: f32, g12: f32, g22: f32) -> f32 {
    let trace = g11 + g22;
    let diff = g11 - g22;
    let disc = (diff * diff + 4.0 * g12 * g12).max(0.0).sqrt();
    0.5 * (trace - disc)
}

/// Check that a model kept what the policy says is observed: every pixel whose `precision` is
/// `min_precision` or more is, in `made` (`hdr_linear_rgb`), the `footage_rgb` it was sent, bit
/// for bit — except pixels gated as sub-Nyquist ($\lambda_{\min}(G) < 0.999$) when
/// `use_metric_nyquist_gating` is enabled and `anisotropy` (`[g11, g12, g22]` per pixel) is given.
pub fn verify_posterior_consistency_with_policy(
    footage_rgb: &[u8],
    precision: &[f32],
    anisotropy: Option<&[f32]>,
    min_precision: f64,
    use_metric_nyquist_gating: bool,
    made: &[u8],
) -> std::result::Result<u64, String> {
    if footage_rgb.len() != precision.len() * 6 || made.len() != footage_rgb.len() {
        return Err(format!(
            "the footage ({} bytes), the precision ({} pixels) and what was made ({} bytes) are not of the same pixels",
            footage_rgb.len(),
            precision.len(),
            made.len()
        ));
    }
    if let Some(aniso) = anisotropy
        && aniso.len() != precision.len() * 3
    {
        return Err(format!(
            "the anisotropy ({} floats) does not match the precision ({} pixels × 3)",
            aniso.len(),
            precision.len()
        ));
    }
    let mut observed = 0;
    for (pixel, known) in precision.iter().enumerate() {
        if f64::from(*known) < min_precision {
            continue;
        }
        if use_metric_nyquist_gating && let Some(aniso) = anisotropy {
            let at3 = pixel * 3;
            let (g11, g12, g22) = (aniso[at3], aniso[at3 + 1], aniso[at3 + 2]);
            if g11.is_finite()
                && g12.is_finite()
                && g22.is_finite()
                && metric_tensor_min_eigenvalue(g11, g12, g22) < 0.999
            {
                continue;
            }
        }
        let at = pixel * 6..pixel * 6 + 6;
        if footage_rgb[at.clone()] != made[at] {
            return Err(format!(
                "pixel {pixel} is observed (precision {known}) and the model changed it"
            ));
        }
        observed += 1;
    }
    Ok(observed)
}

/// Check that a model kept what the policy says is observed: every pixel whose `precision` is
/// `min_precision` or more is, in `made` (`hdr_linear_rgb`), the `footage_rgb` it was sent, bit
/// for bit. Both are `f16` RGB of the same pixels, `precision` one `f32` a pixel, finite where
/// Kerf wrote it: `min_precision` is a threshold on it, [`EVERY_OBSERVED_PIXEL`] for every
/// pixel with any observation. Gives back how many pixels were held to; what is wrong is the
/// first pixel that is.
pub fn verify_posterior_consistency(
    footage_rgb: &[u8],
    precision: &[f32],
    min_precision: f64,
    made: &[u8],
) -> std::result::Result<u64, String> {
    verify_posterior_consistency_with_policy(
        footage_rgb,
        precision,
        None,
        min_precision,
        false,
        made,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::posterior::{f16_from_f32, PosteriorPolicy};

    #[test]
    fn nyquist_gating_default_is_true_and_consistency_honors_metric_eigenvalue() {
        assert!(PosteriorPolicy::default().use_metric_nyquist_gating);
        let de: PosteriorPolicy = serde_json::from_str(r#"{"mode":"forward"}"#).unwrap();
        assert!(de.use_metric_nyquist_gating);

        let rgb = |v: f32| -> Vec<u8> {
            let h = f16_from_f32(v).to_le_bytes();
            vec![h[0], h[1], h[0], h[1], h[0], h[1]]
        };
        let mut footage = rgb(0.25);
        footage.extend(rgb(0.75));
        let mut made = rgb(0.9); // Pixel 0 changed (sub-Nyquist)
        made.extend(rgb(0.75)); // Pixel 1 kept (Nyquist-adequate)
        let precision = [8.0f32, 8.0];
        // Pixel 0 has lambda_min = 0.25 < 0.999 (sub-Nyquist); Pixel 1 has lambda_min = 2.0 >= 1.0.
        let aniso = [0.25f32, 0.0, 2.0, 2.0, 0.0, 3.0];

        // With Nyquist gating enabled, pixel 0 is allowed to synthesize finer detail; pixel 1 is held.
        let kept = verify_posterior_consistency_with_policy(
            &footage,
            &precision,
            Some(&aniso),
            1.0,
            true,
            &made,
        )
        .expect("sub-Nyquist pixel should be gated");
        assert_eq!(kept, 1);

        // With Nyquist gating disabled, changing pixel 0 must fail consistency.
        assert!(verify_posterior_consistency_with_policy(
            &footage,
            &precision,
            Some(&aniso),
            1.0,
            false,
            &made
        )
        .is_err());
    }
}
