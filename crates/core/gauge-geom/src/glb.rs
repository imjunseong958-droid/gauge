//! Binary glTF 2.0 (`.glb`): the container, the accessors that read numbers out of a file's
//! buffers, and what of glTF's JSON more than one of Gauge's readers reads ([`json`]). What a
//! reader makes of it (a compositor's mesh, a fit's cage, a world's anchor) is its own.
//!
//! Every length a file gives is held to the bytes it has before anything is read or set aside
//! by it, in arithmetic that cannot overflow: any bytes give what they hold or an [`Error`],
//! never a panic, and nothing is allocated by a length the bytes do not back.

pub mod json;

use std::fmt;

/// The first four bytes of a `.glb`.
pub const MAGIC: [u8; 4] = *b"glTF";

/// The bytes before a `.glb`'s JSON: its header (magic, version, length) and its JSON chunk's
/// (length, kind).
pub const HEAD: usize = 20;

/// A chunk's kind: JSON.
pub const JSON: u32 = 0x4E4F_534A;
/// A chunk's kind: the binary buffer.
pub const BIN: u32 = 0x004E_4942;
/// A chunk's own header: its length and its kind.
const CHUNK_HEAD: u64 = 8;

/// Why bytes are not a `.glb`, or an accessor of one does not read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Fewer bytes than a header and a JSON chunk's own header.
    TooShort { length: u64 },
    /// It does not start with [`MAGIC`].
    NotGlb,
    /// Its header says a version of glTF other than 2.
    Version(u32),
    /// Its header says more bytes than it has.
    CutShort { said: u64, has: u64 },
    /// Its first chunk is not its JSON.
    FirstNotJson,
    /// Its JSON chunk runs past the length its header says.
    JsonPastEnd { chunk: u32, total: u64 },
    /// A chunk after its JSON runs past the length its header says.
    ChunkPastEnd { at: u64, chunk: u32, total: u64 },
    /// A chunk runs past the bytes the file has.
    EndsEarly,
    /// No chunk is its JSON.
    NoJson,
    /// An accessor named is not in the file, or is named by something other than a number.
    NoAccessor,
    /// An accessor is sparse, which is not read.
    Sparse,
    /// An accessor's components are of no kind glTF has.
    NoComponentType,
    /// An accessor's elements are of a type that is not read.
    NoShape,
    /// An accessor names no buffer view the file has.
    NoView,
    /// A buffer view names no buffer the file has.
    NoBuffer,
    /// A buffer view runs past its buffer.
    ViewPastBuffer,
    /// An accessor's elements run past its buffer view.
    PastView,
    /// An accessor starts past the end of its buffer view.
    StartPastView,
    /// An accessor's elements run past its buffer.
    BufferEndsEarly,
    /// Its nodes are no tree: one is under itself, or under two.
    Ring,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { length } => write!(
                f,
                "its {length} bytes are too few for a `.glb`'s header and JSON chunk"
            ),
            Self::NotGlb => f.write_str("it is not a `.glb`: it does not start with `glTF`"),
            Self::Version(version) => {
                write!(f, "it is glTF version {version}, and only 2 is read")
            }
            Self::CutShort { said, has } => write!(
                f,
                "it is cut short: its header says {said} bytes and it has {has}"
            ),
            Self::FirstNotJson => f.write_str("its first chunk is not JSON"),
            Self::JsonPastEnd { chunk, total } => write!(
                f,
                "its JSON chunk of {chunk} bytes runs past its end at {total}"
            ),
            Self::ChunkPastEnd { at, chunk, total } => write!(
                f,
                "its chunk at byte {at} of {chunk} bytes runs past its end at {total}"
            ),
            Self::EndsEarly => f.write_str("it ends early"),
            Self::NoJson => f.write_str("it has no JSON"),
            Self::NoAccessor => f.write_str("an accessor is missing"),
            Self::Sparse => f.write_str("a sparse accessor is not read"),
            Self::NoComponentType => f.write_str("an accessor has no component type"),
            Self::NoShape => f.write_str("an accessor is of a type that is not read"),
            Self::NoView => f.write_str("an accessor has no buffer view"),
            Self::NoBuffer => f.write_str("a buffer is missing"),
            Self::ViewPastBuffer => f.write_str("a buffer view runs past its buffer"),
            Self::PastView => f.write_str("an accessor runs past its buffer view"),
            Self::StartPastView => f.write_str("an accessor starts past its buffer view's end"),
            Self::BufferEndsEarly => f.write_str("a buffer ends early"),
            Self::Ring => f.write_str("its nodes go round in a ring"),
        }
    }
}

impl std::error::Error for Error {}

/// The little-endian word at `at` of a header.
fn word(head: &[u8; HEAD], at: usize) -> u32 {
    let mut four = [0u8; 4];
    if let Some(bytes) = head.get(at..at + 4) {
        four.copy_from_slice(bytes);
    }
    u32::from_le_bytes(four)
}

/// The length of the JSON chunk of a `.glb` of `length` bytes whose first [`HEAD`] bytes are
/// `head`, as its header says it, held to itself and to `length`: it starts with [`MAGIC`], is
/// version 2, says no more bytes than it has, starts with its JSON, and the JSON ends where the
/// file does or before. Nothing past the header need be read to know it.
pub fn json_length(head: &[u8; HEAD], length: u64) -> Result<u32, Error> {
    if head[..4] != MAGIC {
        return Err(Error::NotGlb);
    }
    let (version, total, chunk, kind) = (
        word(head, 4),
        u64::from(word(head, 8)),
        word(head, 12),
        word(head, 16),
    );
    if version != 2 {
        return Err(Error::Version(version));
    }
    if total > length {
        return Err(Error::CutShort {
            said: total,
            has: length,
        });
    }
    if kind != JSON {
        return Err(Error::FirstNotJson);
    }
    if HEAD as u64 + u64::from(chunk) > total {
        return Err(Error::JsonPastEnd { chunk, total });
    }
    Ok(chunk)
}

/// A `.glb`'s JSON and, where it has one, its binary buffer.
///
/// A file can be read two ways. [`Glb::parse`] holds it to its header, as glTF writes one:
/// version 2, the length it says, its JSON first. [`Glb::by_file`] reads it by the bytes it
/// has ([`chunks`]), as Gauge's compositor always has: a header that says the wrong length or
/// version still reads, where its chunks lie within the file. Neither reads past the bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Glb<'a> {
    pub json: &'a [u8],
    pub bin: Option<&'a [u8]>,
}

/// One chunk of a `.glb`: its kind and its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk<'a> {
    pub kind: u32,
    pub bytes: &'a [u8],
}

/// The chunks of `bytes` from just after a `.glb`'s 12-byte header, each found by the length
/// its own 8 bytes say, while those 8 bytes are within the file: what the header says of its
/// version and length is not read. A chunk said to run past the file is [`Error::EndsEarly`],
/// and nothing is read after it.
pub fn chunks(bytes: &[u8]) -> impl Iterator<Item = Result<Chunk<'_>, Error>> {
    let mut at = Some(12usize);
    std::iter::from_fn(move || {
        let from = at?;
        let head = bytes.get(from..from.checked_add(8)?)?;
        let word =
            |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
        let (length, kind) = (word(0), word(4));
        let chunk = usize::try_from(length)
            .ok()
            .and_then(|length| (from + 8).checked_add(length))
            .and_then(|end| Some((end, bytes.get(from + 8..end)?)));
        Some(match chunk {
            Some((end, bytes)) => {
                at = Some(end);
                Ok(Chunk { kind, bytes })
            }
            None => {
                at = None;
                Err(Error::EndsEarly)
            }
        })
    })
}

impl<'a> Glb<'a> {
    /// `bytes`, which start with [`MAGIC`], read by their [`chunks`]: the last JSON chunk is
    /// its JSON and the last `BIN` chunk its buffer, as the compositor has always read them.
    pub fn by_file(bytes: &'a [u8]) -> Result<Self, Error> {
        if !bytes.starts_with(&MAGIC) {
            return Err(Error::NotGlb);
        }
        let (mut json, mut bin) = (None, None);
        for chunk in chunks(bytes) {
            let chunk = chunk?;
            match chunk.kind {
                JSON => json = Some(chunk.bytes),
                BIN => bin = Some(chunk.bytes),
                _ => {}
            }
        }
        Ok(Self {
            json: json.ok_or(Error::NoJson)?,
            bin,
        })
    }

    /// The chunks of `bytes`, held as [`json_length`] holds its header, with every chunk after
    /// the JSON ending where the file does or before. The buffer is the first `BIN` chunk after
    /// the JSON, and bytes past the length its header says are not its.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        let length = bytes.len() as u64;
        let head = bytes
            .first_chunk::<HEAD>()
            .ok_or(Error::TooShort { length })?;
        let chunk = json_length(head, length)?;
        // Within `total`, which is within `bytes`: every range below is.
        let total = u64::from(word(head, 8));
        let range = |from: u64, to: u64| {
            let (from, to) = (usize::try_from(from).ok()?, usize::try_from(to).ok()?);
            bytes.get(from..to)
        };
        let json_end = HEAD as u64 + u64::from(chunk);
        let json = range(HEAD as u64, json_end).ok_or(Error::JsonPastEnd { chunk, total })?;
        let (mut at, mut bin) = (json_end, None);
        while at + CHUNK_HEAD <= total {
            let Some(&[l0, l1, l2, l3, k0, k1, k2, k3]) =
                range(at, at + CHUNK_HEAD).and_then(|bytes| bytes.first_chunk::<8>())
            else {
                break;
            };
            let (chunk, kind) = (
                u32::from_le_bytes([l0, l1, l2, l3]),
                u32::from_le_bytes([k0, k1, k2, k3]),
            );
            let end = at + CHUNK_HEAD + u64::from(chunk);
            if end > total {
                return Err(Error::ChunkPastEnd { at, chunk, total });
            }
            if kind == BIN && bin.is_none() {
                bin = range(at + CHUNK_HEAD, end);
            }
            at = end;
        }
        Ok(Self { json, bin })
    }
}

/// A `.glb` of `json` and `bin`: the JSON padded with spaces and the buffer with zeros, each to
/// a multiple of four bytes, and no buffer chunk where `bin` is empty.
pub fn write(json: &[u8], bin: &[u8]) -> Vec<u8> {
    let json_padded = json.len().next_multiple_of(4);
    let bin_padded = bin.len().next_multiple_of(4);
    let total = 12 + 8 + json_padded + if bin.is_empty() { 0 } else { 8 + bin_padded };
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&MAGIC);
    for word in [2, total as u32, json_padded as u32, JSON] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out.extend_from_slice(json);
    out.resize(HEAD + json_padded, b' ');
    if !bin.is_empty() {
        for word in [bin_padded as u32, BIN] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.extend_from_slice(bin);
        out.resize(total, 0);
    }
    out
}

/// What each number of an accessor is, as glTF numbers its kinds after OpenGL's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Component {
    I8,
    U8,
    I16,
    U16,
    U32,
    F32,
}

impl Component {
    /// The kind glTF numbers `gl`, where it has one.
    pub fn of(gl: u64) -> Option<Self> {
        Some(match gl {
            5120 => Self::I8,
            5121 => Self::U8,
            5122 => Self::I16,
            5123 => Self::U16,
            5125 => Self::U32,
            5126 => Self::F32,
            _ => return None,
        })
    }

    /// How many bytes one takes.
    pub fn width(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::U32 | Self::F32 => 4,
        }
    }

    /// The one that `bytes` starts with, as it is: none where they are too few.
    pub fn value(self, bytes: &[u8]) -> Option<f64> {
        Some(match self {
            Self::I8 => f64::from(*bytes.first()? as i8),
            Self::U8 => f64::from(*bytes.first()?),
            Self::I16 => f64::from(i16::from_le_bytes(*bytes.first_chunk()?)),
            Self::U16 => f64::from(u16::from_le_bytes(*bytes.first_chunk()?)),
            Self::U32 => f64::from(u32::from_le_bytes(*bytes.first_chunk()?)),
            Self::F32 => f64::from(f32::from_le_bytes(*bytes.first_chunk()?)),
        })
    }

    /// The whole number that `bytes` starts with, for the kinds an index is written in.
    pub fn index(self, bytes: &[u8]) -> Option<u32> {
        match self {
            Self::U8 => bytes.first().map(|byte| u32::from(*byte)),
            Self::U16 => Some(u32::from(u16::from_le_bytes(*bytes.first_chunk()?))),
            Self::U32 => Some(u32::from_le_bytes(*bytes.first_chunk()?)),
            Self::I8 | Self::I16 | Self::F32 => None,
        }
    }

    /// The most a whole number of this kind holds: what one is a share of where its accessor
    /// is normalized. A float is a share of 1.
    pub fn most(self) -> f64 {
        match self {
            Self::I8 => 127.0,
            Self::U8 => 255.0,
            Self::I16 => 32767.0,
            Self::U16 => 65535.0,
            Self::U32 => 4294967295.0,
            Self::F32 => 1.0,
        }
    }
}

/// How many numbers an element of an accessor is, by its `type`: the types Gauge reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Shape {
    Scalar,
    Vec2,
    Vec3,
    Vec4,
    Mat4,
}

impl Shape {
    /// How many numbers an element is.
    pub fn across(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vec2 => 2,
            Self::Vec3 => 3,
            Self::Vec4 => 4,
            Self::Mat4 => 16,
        }
    }
}

/// The elements of an accessor, each held to lie within its buffer view: `len` of them, a
/// stride apart, each `across` numbers of one [`Component`].
#[derive(Clone, Copy, Debug)]
pub struct Elements<'a> {
    /// The view's bytes from the accessor's first element.
    bytes: &'a [u8],
    count: usize,
    stride: usize,
    component: Component,
    across: usize,
    normalized: bool,
}

impl<'a> Elements<'a> {
    /// `count` elements from the start of `bytes`, `stride` apart (or packed, where the stride
    /// is less than an element), each `across` numbers of `component`: none of them past the
    /// end of `bytes`, or [`Error::PastView`].
    pub fn new(
        bytes: &'a [u8],
        count: usize,
        stride: usize,
        component: Component,
        across: usize,
        normalized: bool,
    ) -> Result<Self, Error> {
        let size = component.width() * across;
        let stride = stride.max(size);
        if count > 0 {
            let end = (count - 1)
                .checked_mul(stride)
                .and_then(|start| start.checked_add(size))
                .ok_or(Error::PastView)?;
            if end > bytes.len() {
                return Err(Error::PastView);
            }
        }
        Ok(Self {
            bytes,
            count,
            stride,
            component,
            across,
            normalized,
        })
    }

    /// The first `count` elements of `bytes`, as [`Elements::new`] has them, or as many of
    /// them as lie whole within `bytes`: none read past them, and none set aside by `count`.
    pub fn prefix(
        bytes: &'a [u8],
        count: usize,
        stride: usize,
        component: Component,
        across: usize,
        normalized: bool,
    ) -> Self {
        let size = component.width() * across;
        let whole = match bytes.len().checked_sub(size) {
            Some(past) => past / stride.max(size).max(1) + 1,
            None => 0,
        };
        Self {
            bytes,
            count: count.min(whole),
            stride: stride.max(size),
            component,
            across,
            normalized,
        }
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn component(&self) -> Component {
        self.component
    }

    /// How many numbers an element is.
    pub fn across(&self) -> usize {
        self.across
    }

    /// Whether its whole numbers are shares of the most they can hold, as its accessor says.
    pub fn normalized(&self) -> bool {
        self.normalized
    }

    /// The bytes of element `index`.
    pub fn get(&self, index: usize) -> Option<&'a [u8]> {
        if index >= self.count {
            return None;
        }
        let start = index * self.stride;
        self.bytes
            .get(start..start + self.component.width() * self.across)
    }

    /// The bytes of each element, in order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &'a [u8]> + use<'a> {
        let this = *self;
        (0..self.count).map(move |index| this.get(index).unwrap_or_default())
    }

    /// Every number of every element, in order: floats as they are, and whole numbers as they
    /// are or, with `normalize`, as shares of the most they can hold, none less than -1.
    pub fn numbers(&self, normalize: bool) -> Vec<f64> {
        let (component, width) = (self.component, self.component.width());
        let shares = normalize && component != Component::F32;
        let mut out = Vec::with_capacity(self.count * self.across);
        for element in self.iter() {
            for bytes in element.chunks_exact(width) {
                let value = component.value(bytes).unwrap_or_default();
                out.push(if shares {
                    (value / component.most()).max(-1.0)
                } else {
                    value
                });
            }
        }
        out
    }
}
