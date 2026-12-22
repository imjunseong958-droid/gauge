//! A document's frames streamed live through a Posterior v2 provider's render model, as a
//! playhead asks for them, and the frames the model made written as one `.kpb2` file: what
//! `kerf posterior stream` does for the person, and `produce` `kpb2.live` for an agent.
//!
//! Each frame is drawn as `kerf posterior pack` packs it ([`Packets::request`]) and sent in one
//! session a chunk at a time ([`live::drive`]). The provider is spoken to with the person's key,
//! which goes in a request's header alone: it is in no answer, error or file of this module.

use kerf_engine::render::kpb2::{PacketOptions, Packets};
use kerf_generate::api::kpb2::Kind;
use kerf_generate::api::session::Outcome;
use kerf_generate::live::{self, Ask, LiveOptions, LiveRef, Made, OracleContext};
use kerf_generate::posterior::PosteriorClient;
use kerf_model::{Catalog, Project};
use serde_json::{json, Value};
use std::path::Path;

/// A stream that wrote nothing: why, and what it said of each frame where it got that far.
#[derive(Debug)]
pub struct NotStreamed {
    pub why: String,
    pub said: Option<Value>,
}

impl From<String> for NotStreamed {
    fn from(why: String) -> Self {
        Self { why, said: None }
    }
}

/// `a..b` (from frame a up to, not with, b) or `a..=b`, several joined by commas, as the frames
/// of `whole` a playhead asks for in turn: `0..8,24..32` plays 8 frames, seeks and plays 8 more.
/// A refusal names what was asked as `named` (`--frames`, `kpb2.frames`).
pub fn asks(said: &str, whole: &std::ops::Range<i64>, named: &str) -> Result<Vec<i64>, String> {
    let mut asked = Vec::new();
    for part in said
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
    {
        let range = kerf_engine::render::kpb2::parse_frames(part, named)?;
        if !range.is_empty() && (range.start < whole.start || range.end > whole.end) {
            return Err(format!(
                "frames {part} are not all of the sequence: its frames are {}..{}",
                whole.start, whole.end
            ));
        }
        asked.extend(range);
    }
    if asked.is_empty() {
        return Err(format!("`{named} {said}` asks for no frame"));
    }
    Ok(asked)
}

/// A stream checked as far as it can be without the provider: its frames drawn as asked, and
/// where they go.
pub struct Prepared {
    packets: Packets,
    sequence: kerf_model::Id,
    asked: Vec<i64>,
}

impl Prepared {
    /// How many frames it asks for.
    pub fn frames(&self) -> usize {
        self.asked.len()
    }
}

/// The frames `asked` of `project` (each frame of its sequence when none, `named` in a refusal),
/// to be drawn as `packet_options` says and written to `out`: refused, before any provider is
/// looked for, where the sequence, scale, size of a frame height or frames are not of the
/// document, or where `out` is something other than a `.kpb2` file or an empty file.
pub fn prepare(
    project: &Project,
    catalog: &Catalog,
    packet_options: &PacketOptions,
    asked: Option<&str>,
    named: &str,
    out: &Path,
) -> Result<Prepared, String> {
    out.file_name()
        .ok_or_else(|| format!("{} names no file", out.display()))?;
    if let Ok(there) = std::fs::metadata(out) {
        let mut magic = [0u8; 4];
        let is_kpb2 = there.is_file()
            && std::fs::File::open(out)
                .and_then(|mut file| std::io::Read::read_exact(&mut file, &mut magic))
                .is_ok()
            && magic == Kind::File.magic();
        if !(is_kpb2 || (there.is_file() && there.len() == 0)) {
            return Err(format!(
                "{} is there and is not a .kpb2 file: the frames are written over a .kpb2 file alone",
                out.display()
            ));
        }
    }
    let mut packets = Packets::new(project, catalog, packet_options)?;
    let whole = packets.frames();
    let asked = match asked {
        Some(said) => asks(said, &whole, named)?,
        None => whole.clone().collect(),
    };
    if let (Some(first), Some(last)) = (asked.iter().min(), asked.iter().max()) {
        packets.ready(*first..*last + 1)?;
    }
    let sequence = match packet_options.sequence.as_deref() {
        Some(id) => project.sequence(id),
        None => project.sequences.first(),
    }
    .map(|sequence| sequence.id.clone())
    .ok_or("the project has no such sequence".to_owned())?;
    Ok(Prepared {
        packets,
        sequence,
        asked,
    })
}

/// The frames `prepared` streamed through `client`'s model as `options` says; those it made
/// written to `out` as a `.kpb2` file, in the order asked. Answers what happened to each frame,
/// the session's slabs and `out`, as JSON.
///
/// Refused, writing nothing, where the model made no frame or the provider could not be spoken
/// to. `out` is written beside itself under another name and takes its name when whole: a
/// stream that fails leaves what was there.
pub fn stream(
    prepared: Prepared,
    project: &Project,
    client: &PosteriorClient,
    options: &LiveOptions,
    out: &Path,
) -> Result<Value, NotStreamed> {
    let Prepared {
        mut packets,
        sequence,
        asked,
    } = prepared;
    let name = out
        .file_name()
        .ok_or_else(|| format!("{} names no file", out.display()))?;
    let size = packets.size();
    let asks: Vec<Ask> = asked.iter().copied().map(Ask::play).collect();
    // The references every frame names, which the session is sent before it opens.
    let options = &LiveOptions {
        refs: packets
            .refs()
            .iter()
            .map(|held| LiveRef {
                said: held.said.clone(),
                slabs: held.slabs().map(<[u8]>::to_vec).collect(),
            })
            .collect(),
        ..options.clone()
    };
    let refs: Vec<Value> = packets
        .refs()
        .iter()
        .map(kerf_engine::render::kpb2::Reference::about)
        .collect();
    let mut made = Vec::new();
    let report = live::drive(
        client,
        project,
        &sequence,
        size,
        &asks,
        &mut |frame| packets.request(frame),
        options,
        &OracleContext::default(),
        &mut |delivery, stream_c| {
            if let Outcome::Made(response) = &delivery.outcome {
                made.push(Made {
                    frame: delivery.sent.tag,
                    stream_c: stream_c.clone(),
                    response: response.clone(),
                });
            }
        },
    )?;
    let dropped: Vec<Value> = report
        .frames
        .iter()
        .filter_map(|frame| {
            let why = frame.dropped.as_ref()?;
            Some(json!({"frame": frame.frame, "why": why}))
        })
        .collect();
    let mut said = serde_json::to_value(&report).map_err(|error| error.to_string())?;
    if !refs.is_empty() {
        said["refs"] = json!(refs);
    }
    said["made"] = json!(made.len());
    said["dropped"] = json!(dropped.len());
    if made.is_empty() {
        let why = dropped
            .first()
            .and_then(|first| first["why"].as_str())
            .unwrap_or("none was asked for");
        return Err(NotStreamed {
            why: format!("the model made no frame: {why}"),
            said: Some(said),
        });
    }
    let mut extra = serde_json::Map::new();
    extra.insert(
        "kerf_stream".to_owned(),
        json!({
            "model": report.model,
            "frames": made.iter().map(|frame| frame.frame).collect::<Vec<_>>(),
            "dropped": dropped,
        }),
    );
    let partial = out.with_file_name(format!(
        ".{}.{}.partial",
        name.to_string_lossy(),
        std::process::id()
    ));
    let written = std::fs::File::create(&partial)
        .map_err(|error| error.to_string())
        .and_then(|file| {
            let mut file = std::io::BufWriter::new(file);
            live::write_made(&mut file, size, &made, extra)?;
            std::io::Write::flush(&mut file).map_err(|error| error.to_string())
        })
        .and_then(|()| std::fs::rename(&partial, out).map_err(|error| error.to_string()));
    if let Err(why) = written {
        let _ = std::fs::remove_file(&partial);
        return Err(format!("cannot write {}: {why}", out.display()).into());
    }
    said["out"] = json!(out);
    Ok(said)
}
