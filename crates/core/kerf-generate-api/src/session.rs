//! A live session's bookkeeping, whatever carries its frames: which bytes of a frame go in it and
//! which are sent once as a slab and named after ([`SlabLedger`]), and what number and
//! continuity each frame goes out with, and in what order what comes back reaches the caller
//! ([`StreamState`]). Nothing here sends anything: a driver asks it, sends, and tells it what
//! came back.
//!
//! Slabs. A tensor's bytes are named by their SHA-256. Bytes the model's side holds are named and
//! never sent again, in this session or a later one the same ledger keeps. Bytes it does not
//! hold go in the frame until what has been sent of them in frames reaches what a round trip
//! costs ([`SlabLedger::new`]); then they are sent once as a slab, and named from then on. This
//! is the break-even rule of the ski-rental problem: whatever the frames to come, it never sends
//! more than twice what a sender that knew them would (Karlin, Manasse, Rudolph and Sleator,
//! "Competitive snoopy caching", 1988). Bytes that repeat (a still background, a plate, a
//! reference, an environment) are sent once; bytes that never repeat are never sent twice.
//!
//! Continuity. A frame's continuity says what the model may keep from the frame sent before it,
//! as the engine saw them. The model has that only where it was sent that frame in this session
//! and made it. So a frame is sent as a [`Continuity::Seek`] where the engine says it follows on
//! (continuous, a cut, or the same frame again after an edit) and the model cannot hold what it
//! follows: it is the first of a session; the frame before it was a drag's, whose state a model
//! drops; a frame before it was answered with an error or not at all; or the driver said the
//! chain broke ([`StreamState::break_continuity`]: a frame drawn and not sent, a session opened
//! again). A frame the engine says is a seek or a drag's is sent as it says. Nothing is ever sent
//! as following on that the engine did not say follows on.
//!
//! Order. Each frame sent is numbered from 0, one more each time ([`Sent::seq_id`]), and reaches
//! the caller exactly once, in that order: made ([`Outcome::Made`]), or dropped
//! ([`Outcome::Dropped`]) where the model answered why it did not make it, or where the answer
//! it was sent in ended without it ([`StreamState::unanswered`]). An answer for a frame already
//! handed on (late: after it was given up, or a second time) is dropped and counted
//! ([`StreamState::late`]), never handed on; one for a number never sent is refused.

use crate::kpb2::{sha256, FrameRequest, FrameResponse, PacketData};
use crate::posterior::Continuity;
use crate::Sha256;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Where one tensor of a frame goes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Its bytes in the frame.
    Inline,
    /// Sent once as a slab before the frame, and named in it.
    Upload { sha256: Sha256, bytes: Vec<u8> },
    /// Named in the frame: the model's side holds the slab, or the frame named it already.
    Held(Sha256),
}

/// How many distinct bytes a ledger counts the sends of in frames at most: past it, it forgets
/// those counts and starts again. What the model's side holds is never forgotten.
const MOST_COUNTED: usize = 1 << 16;

/// Which bytes the model's side holds as slabs, and how much of each other has been sent in
/// frames: what decides, tensor by tensor, where a frame's bytes go ([`SlabLedger::place`]).
#[derive(Clone, Debug)]
pub struct SlabLedger {
    round_trip_bytes: u64,
    held: HashSet<Sha256>,
    sent_inline: HashMap<Sha256, u64>,
}

impl Default for SlabLedger {
    fn default() -> Self {
        Self::new(Self::ROUND_TRIP_BYTES)
    }
}

impl SlabLedger {
    /// What a slab's round trip (its `HEAD` and `PUT`) costs, said as the bytes that would be
    /// sent in its time: 64 KiB, as long as a 5 ms round trip takes at 100 Mbit/s.
    pub const ROUND_TRIP_BYTES: u64 = 64 << 10;

    /// A ledger that holds nothing yet, with a slab's round trip costing `round_trip_bytes`:
    /// bytes of length `B` go in frames until `B` times the frames they went in reaches
    /// `round_trip_bytes`, and then once as a slab. At 0, every tensor is a slab from the first.
    pub fn new(round_trip_bytes: u64) -> Self {
        Self {
            round_trip_bytes,
            held: HashSet::new(),
            sent_inline: HashMap::new(),
        }
    }

    /// Whether the model's side holds slab `sha256`, as far as this ledger knows.
    pub fn holds(&self, sha256: &Sha256) -> bool {
        self.held.contains(sha256)
    }

    /// Take it that the model's side holds slab `sha256`: one the driver sent itself, as a
    /// paired reference before a session opens.
    pub fn hold(&mut self, sha256: Sha256) {
        self.sent_inline.remove(&sha256);
        self.held.insert(sha256);
    }

    /// Take it that the model's side does not hold slab `sha256`: where sending it failed.
    pub fn forget(&mut self, sha256: &Sha256) {
        self.held.remove(sha256);
    }

    /// Stop taking it that the model's side holds slab `sha256`, without taking it that it
    /// does not: where a frame that named it was not made, or a session was opened again. The
    /// next frame with its bytes sends it as a slab once more, as [`Placement::Upload`], for
    /// the driver to ask the server whether it holds it and send it where not.
    pub fn doubt(&mut self, sha256: &Sha256) {
        if self.held.remove(sha256) {
            self.sent_inline
                .insert(sha256.clone(), self.round_trip_bytes);
        }
    }

    /// [`SlabLedger::doubt`] every slab held.
    pub fn doubt_all(&mut self) {
        let held: Vec<Sha256> = self.held.iter().cloned().collect();
        held.iter().for_each(|sha256| self.doubt(sha256));
    }

    /// Where each tensor of `frame` goes, in its order. A tensor uploaded or held is made to
    /// name its slab in `frame`, the bytes of one uploaded moved to its [`Placement::Upload`]
    /// for the driver to send before the frame; one that names a slab already stays as it is.
    pub fn place(&mut self, frame: &mut FrameRequest) -> Vec<Placement> {
        let mut placed = Vec::with_capacity(frame.tensors.len());
        for tensor in &mut frame.tensors {
            let bytes = match &mut tensor.data {
                PacketData::Slab(named) => {
                    placed.push(Placement::Held(named.clone()));
                    continue;
                }
                PacketData::Inline(bytes) => bytes,
            };
            let sha256 = sha256(bytes);
            if self.held.contains(&sha256) {
                tensor.data = PacketData::Slab(sha256.clone());
                placed.push(Placement::Held(sha256));
                continue;
            }
            let sent = self.sent_inline.get(&sha256).copied().unwrap_or(0);
            if sent >= self.round_trip_bytes {
                self.hold(sha256.clone());
                let bytes = std::mem::take(bytes);
                tensor.data = PacketData::Slab(sha256.clone());
                placed.push(Placement::Upload { sha256, bytes });
                continue;
            }
            if sent == 0 && self.sent_inline.len() >= MOST_COUNTED {
                self.sent_inline.clear();
            }
            *self.sent_inline.entry(sha256).or_insert(0) += bytes.len() as u64;
            placed.push(Placement::Inline);
        }
        placed
    }
}

/// A frame as it was sent: its number in the session, the caller's own tag for it (the
/// sequence's frame), the continuity the engine said, and the one it was sent with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sent {
    pub seq_id: u64,
    pub tag: i64,
    pub asked: Continuity,
    pub continuity: Continuity,
}

/// What became of a frame sent.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    /// The model made it.
    Made(FrameResponse),
    /// It was not made, and why: the model's own word, or that no answer came for it.
    Dropped(String),
}

/// A frame sent, and what became of it, as it reaches the caller.
#[derive(Clone, Debug, PartialEq)]
pub struct Delivery {
    pub sent: Sent,
    pub outcome: Outcome,
}

/// The frames of one session: their numbers and continuity as they go out, and what comes back
/// for them, handed on in order. A new one is of a new session: its first frame is a seek.
#[derive(Clone, Debug, Default)]
pub struct StreamState {
    next_seq: u64,
    /// Whether the model holds the state of the frame sent last, as the engine drew it.
    intact: bool,
    /// Frames sent and not yet handed on, each with its answer where one came.
    waiting: BTreeMap<u64, (Sent, Option<FrameResponse>)>,
    late: u64,
}

impl StreamState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number `frame` as the next sent, its continuity as the model can take it (a seek where
    /// it cannot hold what the frame follows on from), and wait for its answer. `tag` is the
    /// caller's own, handed back with it.
    pub fn admit(&mut self, frame: &mut FrameRequest, tag: i64) -> Sent {
        let asked = frame.stream_c.clock.continuity;
        let continuity = match asked {
            Continuity::Continuous | Continuity::Cut | Continuity::EditDelta if !self.intact => {
                Continuity::Seek
            }
            said => said,
        };
        frame.stream_c.clock.continuity = continuity;
        frame.seq_id = self.next_seq;
        self.next_seq += 1;
        self.intact = continuity != Continuity::DragPreview;
        let sent = Sent {
            seq_id: frame.seq_id,
            tag,
            asked,
            continuity,
        };
        self.waiting.insert(sent.seq_id, (sent, None));
        sent
    }

    /// The model no longer holds what the next frame would follow on from: it is sent as a
    /// seek unless the engine says it is one already, or a drag's.
    pub fn break_continuity(&mut self) {
        self.intact = false;
    }

    /// Take an answer as it comes, and hand on every frame now answered in order. An answer
    /// for a frame already handed on is counted late and dropped; one for a number never sent
    /// is refused.
    pub fn receive(&mut self, response: FrameResponse) -> Result<Vec<Delivery>, String> {
        let seq_id = response.seq_id;
        match self.waiting.get_mut(&seq_id) {
            Some((_, slot @ None)) => *slot = Some(response),
            Some((_, Some(_))) => {
                self.late += 1;
                return Ok(Vec::new());
            }
            None if seq_id < self.next_seq => {
                self.late += 1;
                return Ok(Vec::new());
            }
            None => {
                return Err(format!(
                    "an answer came for frame {seq_id}, and no frame of that number was sent"
                ));
            }
        }
        Ok(self.hand_on(None))
    }

    /// Give up on every frame sent that has no answer yet, `why`: each is handed on, in order,
    /// as dropped, with those answered after it.
    pub fn unanswered(&mut self, why: &str) -> Vec<Delivery> {
        self.hand_on(Some(why))
    }

    /// Frames handed on in order from the first waiting, while each has an answer, or, given
    /// `why`, all of them.
    fn hand_on(&mut self, why: Option<&str>) -> Vec<Delivery> {
        let mut handed = Vec::new();
        while let Some(entry) = self.waiting.first_entry() {
            if entry.get().1.is_none() && why.is_none() {
                break;
            }
            let (sent, answer) = entry.remove();
            let outcome = match answer {
                Some(made) if made.manifest.error.is_none() => Outcome::Made(made),
                Some(refused) => Outcome::Dropped(refused.manifest.error.unwrap_or_default()),
                None => Outcome::Dropped(why.unwrap_or_default().to_owned()),
            };
            if matches!(outcome, Outcome::Dropped(_)) {
                self.intact = false;
            }
            handed.push(Delivery { sent, outcome });
        }
        handed
    }

    /// How many answers came for a frame already handed on.
    pub fn late(&self) -> u64 {
        self.late
    }

    /// How many frames are sent and not yet handed on.
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }
}

/// Execution provenance of a Posterior v2 render model backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OracleBackendKind {
    ZeroModel,
    LocalModel,
    RemoteApi,
    Composite,
}

/// Self-describing metadata for provenance and inspection.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OracleDescriptor {
    pub id: String,
    pub name: String,
    pub kind: OracleBackendKind,
    pub deterministic: bool,
    pub version: String,
}

/// Shared execution context passed to Posterior v2 oracle calls.
#[derive(Clone, Debug, Default)]
pub struct OracleContext {
    pub seed: u64,
    pub cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub budget_ms: Option<u64>,
    pub work_dir: Option<std::path::PathBuf>,
}

impl OracleContext {
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    pub fn request_cancel(&self) {
        self.cancel
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Uniform error contract for Posterior v2 render oracle calls.
#[derive(Debug, thiserror::Error)]
pub enum OracleError {
    #[error("oracle unavailable: {0}")]
    Unavailable(String),
    #[error("oracle execution cancelled")]
    Cancelled,
    #[error("invalid oracle input: {0}")]
    InvalidInput(String),
    #[error("oracle failed to converge: {0}")]
    ConvergenceFailed(String),
    #[error("oracle backend error: {0}")]
    Backend(String),
}

pub type OracleResult<T> = Result<T, OracleError>;

/// A slab the model's side holds, and whether its bytes were sent for it now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlabPut {
    pub sha256: Sha256,
    /// False where the model's side held it already, and no bytes were sent.
    pub sent: bool,
}

/// A render model that makes frames from what the engine draws, spoken to in Posterior v2
/// ([`crate::posterior`]): whichever model it is, the engine hands it the same packets and reads
/// back the same tensors, so another model plugs in with no change here.
pub trait PosteriorOracle: Send + Sync {
    fn descriptor(&self) -> OracleDescriptor;

    /// The models it serves, their modes and chunk sizes, and the tensors each reads.
    fn capabilities(&self, ctx: &OracleContext) -> OracleResult<crate::posterior::Capabilities>;

    /// Have the model's side hold `bytes` as a slab, sent only where it does not already.
    fn put_slab(&self, bytes: &[u8], ctx: &OracleContext) -> OracleResult<SlabPut>;

    /// A session of `open`'s model, at its size, its paired references sent as slabs first.
    fn open_session(
        &self,
        open: &crate::posterior::SessionOpen,
        ctx: &OracleContext,
    ) -> OracleResult<Box<dyn PosteriorSession + '_>>;

    /// What the model makes of a `.kpb2` file, as a `.kpb2` file: by `model`, or the one it
    /// serves where it serves one.
    fn posterior(
        &self,
        kpb2: &[u8],
        model: Option<&str>,
        ctx: &OracleContext,
    ) -> OracleResult<Vec<u8>>;
}

/// An open session of a [`PosteriorOracle`]: frames in, frames out, in order.
pub trait PosteriorSession: Send {
    fn id(&self) -> &str;

    fn chunk_frames(&self) -> u32;

    fn step(
        &mut self,
        frames: &[FrameRequest],
        ctx: &OracleContext,
    ) -> OracleResult<Vec<FrameResponse>>;

    fn stream(
        &mut self,
        frames: &[FrameRequest],
        ctx: &OracleContext,
        made: &mut dyn FnMut(FrameResponse),
    ) -> OracleResult<Option<String>> {
        self.step(frames, ctx)?.into_iter().for_each(made);
        Ok(None)
    }

    fn close(self: Box<Self>, ctx: &OracleContext)
        -> OracleResult<crate::posterior::SessionClosed>;
}

/// The Stream C clock of frame `current` of `project` in a session whose last frame was
/// `previous`: its time, the time to the next frame, the shot it is of and how fast that plays,
/// and the step it is from the last ([`kerf_model::continuity`]).
pub fn stream_clock(
    previous: Option<&kerf_model::FrameAsk>,
    current: &kerf_model::FrameAsk,
    project: &kerf_model::Project,
) -> crate::posterior::Clock {
    let reading = kerf_model::continuity(previous, current, project);
    crate::posterior::Clock {
        time_flicks: current.time.flicks(),
        dt_flicks: reading.dt.flicks(),
        speed_ratio: reading.speed_ratio,
        shot_id: reading
            .shot
            .as_ref()
            .unwrap_or(&current.sequence)
            .to_string(),
        continuity: match reading.continuity {
            kerf_model::Continuity::Continuous => Continuity::Continuous,
            kerf_model::Continuity::Cut => Continuity::Cut,
            kerf_model::Continuity::Seek => Continuity::Seek,
            kerf_model::Continuity::EditDelta => Continuity::EditDelta,
            kerf_model::Continuity::DragPreview => Continuity::DragPreview,
        },
        transition_alpha: None,
    }
}
