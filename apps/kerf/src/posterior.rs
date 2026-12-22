//! `kerf posterior`: Posterior v2, the protocol a render model is spoken to in, from a terminal:
//! the contract this Kerf speaks, what a provider of `generation.json` serves, a small scene run
//! through it end to end, a document's frames packed as a `.kpb2` file, and a `.kpb2` file read
//! and checked.

use anyhow::{bail, Context, Result};
use clap::Subcommand;
use kerf_engine::compose::Accel;
use kerf_engine::render::kpb2::{
    pack, parse_footage, parse_frames, parse_holdout, parse_policy, parse_ref, parse_target,
    FootageAsk, HoldoutOptions, PackOptions, PacketOptions, Packets, RefAsk,
};
use kerf_generate::api::kpb2::{self, Container, Kind, Kpb2Manifest, TensorView};
use kerf_generate::api::posterior::{tensor_spec, PosteriorPolicy};
use kerf_generate::live::LiveOptions;
use kerf_generate::posterior::{client, probe, ProbeOptions};
use kerf_model::Content;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Debug, Subcommand)]
pub enum PosteriorAction {
    /// Print Posterior v2 as this Kerf speaks it, as JSON: its version and header, the
    /// container's layout, the paths, the transports and every tensor of the catalog.
    Contract,
    /// Ask a Posterior v2 provider of `generation.json` what it serves, and say where it reads
    /// a tensor differently from this Kerf. Fails where it does.
    Check {
        /// The provider, by its name in `generation.json`; the only one there when absent.
        #[arg(long)]
        provider: Option<String>,
    },
    /// Run a small scene through a Posterior v2 provider as Kerf would: what it serves, a
    /// slab sent once, a session of frames with a cut, and the same frames as one `.kpb2`
    /// file. Every observed pixel is checked to come back unchanged. Prints what it found.
    Probe {
        /// The provider, by its name in `generation.json`; the only one there when absent.
        #[arg(long)]
        provider: Option<String>,
        /// The model; the first that does `forward` when absent.
        #[arg(long)]
        model: Option<String>,
        /// Width and height of the frames.
        #[arg(long, default_value = "16x8")]
        size: String,
        /// How many frames.
        #[arg(long, default_value_t = 6)]
        frames: u32,
        /// The frame that is a cut.
        #[arg(long, default_value_t = 3)]
        cut_at: u32,
    },
    /// Pack frames of a document as a `.kpb2` file, each tensor the number the engine computed:
    /// the picture as linear light, and the surface each pixel sees (depth, its place in the
    /// world and on its mesh at rest, normal, motion, which mesh), with each frame's camera,
    /// clock, lights and the meshes in view. Needs no key and no network.
    Pack {
        /// The `.kerf` document, or its project's folder.
        project: PathBuf,
        /// The sequence, by its id; the first when absent.
        #[arg(long = "seq")]
        sequence: Option<String>,
        /// The sequence's frames: `a..b` (from frame a up to, not with, b) or `a..=b`; all of
        /// them when absent.
        #[arg(long)]
        frames: Option<String>,
        /// The share of the sequence's size the frames are drawn at, from 1/16 to 1.
        #[arg(long, default_value_t = 1.0)]
        scale: f64,
        /// What every frame asks of the model: a mode (`forward`, `inverse`, `relight`,
        /// `harmonize`, `complete`, `compose_4d`), or a whole policy as JSON.
        #[arg(long)]
        policy: Option<String>,
        /// Hold each target frame out of its own observations, as training data:
        /// `anchors=near2` (every frame a target, observed from up to 2 frames on each side) or
        /// `anchors=0+8+16` (those frames shown as themselves, each other frame observed from
        /// the `nearest=2` of them nearest it), `seed=N`, `exposure=0.75` (the share of patches
        /// left observed) and `patch=16` (a patch's side in pixels), each optional,
        /// comma-separated. Each frame's Stream C says its role, `target` or `anchor`. What a
        /// target's anchors saw of a pixel is fused by how well each saw it: `precision` is the
        /// sum of their weights, finite and 0 where none saw it, `footage_rgb` their colours'
        /// mean by those weights, and `anisotropy` how finely, and along which way, they sampled
        /// its surface (the file's manifest says each exactly).
        #[arg(long, num_args = 0..=1, default_missing_value = "")]
        holdout: Option<String>,
        /// Draw each frame again as well as the engine can, as the `target_rgb` a model is to make
        /// of it, beside all a live session is sent for the frame: `across=2` (as many times the
        /// pixels each way, averaged) and `paths=64` (how many paths gather bounced light at a
        /// place, in place of the engine's probes), each optional, comma-separated. Slow.
        #[arg(long, num_args = 0..=1, default_missing_value = "", conflicts_with = "holdout")]
        target: Option<String>,
        /// A paired reference every frame names, `<frame>:<clip>`: that frame of the sequence
        /// as the `gen=mesh` clip shows in it, its light with where each of the clip's pixels
        /// is on the mesh at rest. May be given more than once. The file holds each as
        /// `ref_rgb`, `ref_canonical_xyz` and `ref_mask`, and says the gauge of its places.
        #[arg(long = "ref", value_name = "FRAME:CLIP")]
        refs: Vec<String>,
        /// The footage every frame carries beside what the engine draws, as `footage_rgb`:
        /// `behind` (what the sequence shows with its foreground meshes taken off), `clean`
        /// (that, with what moves in front of the background taken out and filled in from the
        /// other frames; three frames or more), or the id of a media that is a picture of each
        /// frame. `precision` says how far each pixel of it is to be kept: 0 where a mesh is
        /// drawn over what is behind it, and where a clean plate was filled in.
        /// A model is held to what is known by the policy's `preserve_observed_min_precision`.
        #[arg(long, conflicts_with_all = ["holdout", "target"])]
        footage: Option<String>,
        /// With `--footage`, a media whose grey is how far each pixel of it is believed: white
        /// wholly, black not at all.
        #[arg(long, requires = "footage")]
        trust: Option<String>,
        /// How many metres a frame height is: the catalog's lengths are metres, and a
        /// document's world is in frame heights. What the sequence says (`metres=` on its
        /// line) when absent, and 1 where it says nothing.
        #[arg(long)]
        metres_per_frame_height: Option<f64>,
        /// Measure the surfaces on the CPU, even where there is a GPU.
        #[arg(long)]
        cpu: bool,
        /// The `.kpb2` file to write.
        #[arg(short = 'o', long = "out")]
        out: PathBuf,
    },
    /// Pack every sequence with a mesh of many documents as training data for a render model: a
    /// folder of `.kpb2` files of a few frames each, every one as `pack` writes it with
    /// `--target`, or with `--holdout` where that is said. A file that is there already is left
    /// as it is, so a run that was stopped goes on where it was; delete a file to have it made
    /// again. What cannot be packed is said at the end, and the rest is packed.
    Dataset {
        /// The `.kerf` documents, or their projects' folders.
        #[arg(required = true)]
        projects: Vec<PathBuf>,
        /// How many frames a file holds at most.
        #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..))]
        each: u32,
        /// The share of a sequence's size the frames are drawn at, from 1/16 to 1.
        #[arg(long, default_value_t = 1.0)]
        scale: f64,
        /// What every frame asks of the model, as `pack` takes it.
        #[arg(long)]
        policy: Option<String>,
        /// How well targets are drawn, as `pack` takes it.
        #[arg(long, conflicts_with = "holdout")]
        target: Option<String>,
        /// Hold frames out across time in place of drawing targets, as `pack` takes it.
        #[arg(long, num_args = 0..=1, default_missing_value = "")]
        holdout: Option<String>,
        /// Measure the surfaces on the CPU, even where there is a GPU.
        #[arg(long)]
        cpu: bool,
        /// The folder to write to, made where there is none.
        #[arg(short = 'o', long = "out")]
        out: PathBuf,
    },
    /// Stream frames of a document live through a Posterior v2 provider's render model, as a
    /// playhead asks for them: each drawn as `pack` packs it, sent in a session a chunk at a
    /// time, bytes that repeat sent once as a slab, a seek or cut sent as one. Writes the frames
    /// the model made as a `.kpb2` file, in the order asked, and prints each frame's fate.
    Stream {
        /// The `.kerf` document, or its project's folder.
        project: PathBuf,
        /// The sequence, by its id; the first when absent.
        #[arg(long = "seq")]
        sequence: Option<String>,
        /// The frames the playhead asks for, in order: `a..b` (from frame a up to, not with,
        /// b) or `a..=b`, several joined by commas, as `0..8,24..32` (a seek between them);
        /// all the sequence's when absent.
        #[arg(long)]
        frames: Option<String>,
        /// How many frames one request carries: one the model takes; the most it takes up to
        /// 8 when absent.
        #[arg(long)]
        chunk: Option<u32>,
        /// The provider, by its name in `generation.json`; the only one there when absent.
        #[arg(long)]
        provider: Option<String>,
        /// The model; the first that does `forward` when absent.
        #[arg(long)]
        model: Option<String>,
        /// The share of the sequence's size the frames are drawn at, from 1/16 to 1.
        #[arg(long, default_value_t = 1.0)]
        scale: f64,
        /// What every frame asks of the model: a mode, or a whole policy as JSON.
        #[arg(long)]
        policy: Option<String>,
        /// A paired reference the session keeps and every frame names, `<frame>:<clip>`, as
        /// `pack --ref` takes it: sent as slabs before the session opens. May be given more
        /// than once.
        #[arg(long = "ref", value_name = "FRAME:CLIP")]
        refs: Vec<String>,
        /// The footage every frame carries beside what the engine draws, as `footage_rgb`:
        /// `behind` (what the sequence shows with its foreground meshes taken off), `clean`
        /// (that, with what moves in front of the background taken out and filled in from the
        /// other frames; three frames or more), or the id of a media that is a picture of each
        /// frame. `precision` says how far each pixel of it is to be kept: 0 where a mesh is
        /// drawn over what is behind it, and where a clean plate was filled in.
        /// A model is held to what is known by the policy's `preserve_observed_min_precision`.
        #[arg(long)]
        footage: Option<String>,
        /// With `--footage`, a media whose grey is how far each pixel of it is believed: white
        /// wholly, black not at all.
        #[arg(long, requires = "footage")]
        trust: Option<String>,
        /// How many metres a frame height is; what the sequence says (`metres=` on its line)
        /// when absent, and 1 where it says nothing.
        #[arg(long)]
        metres_per_frame_height: Option<f64>,
        /// Measure the surfaces on the CPU, even where there is a GPU.
        #[arg(long)]
        cpu: bool,
        /// The `.kpb2` file the frames made are written to.
        #[arg(short = 'o', long = "out")]
        out: PathBuf,
    },
    /// Read a `.kpb2` file: its frames, its tensors, each checked against its SHA-256, the
    /// paired references its frames name, each found among those it holds, and, where it is
    /// training data, that no target frame is its own observation.
    Inspect {
        /// The `.kpb2` file.
        file: PathBuf,
        /// Also check that every frame keeps what it observes: where its `precision` says a
        /// pixel is observed, its `footage_rgb` is, bit for bit, what was made of it
        /// (`hdr_linear_rgb`, or else `target_rgb` on frames not held out). Fails where not.
        #[arg(long)]
        verify: bool,
    },
}

/// `--frames`, as [`parse_frames`] reads it.
fn frames(said: &str) -> Result<std::ops::Range<i64>> {
    parse_frames(said, "--frames").map_err(anyhow::Error::msg)
}

/// Where `path` is, however it is spelled: the part of it that exists resolved (links, `..`),
/// and the rest, which cannot be a link, put after it as written.
fn resolved(path: &std::path::Path) -> Option<std::path::PathBuf> {
    use std::path::Component;
    if let Ok(found) = kerf_paths::canonicalize(path) {
        return Some(found);
    }
    let parts: Vec<Component<'_>> = path.components().collect();
    let (there, mut at) = (0..parts.len()).rev().find_map(|k| {
        let prefix: std::path::PathBuf = parts[..k].iter().collect();
        let prefix = match prefix.as_os_str().is_empty() {
            true => std::path::PathBuf::from("."),
            false => prefix,
        };
        kerf_paths::canonicalize(&prefix)
            .ok()
            .map(|found| (k, found))
    })?;
    for part in &parts[there..] {
        match part {
            Component::ParentDir => {
                at.pop();
            }
            Component::Normal(name) => at.push(name),
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }
    Some(at)
}

/// Whether `a` and `b` are one file, where both are: the same device and inode.
#[cfg(unix)]
fn one_file(a: &std::path::Path, b: &std::path::Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
        _ => false,
    }
}

#[cfg(not(unix))]
fn one_file(_: &std::path::Path, _: &std::path::Path) -> bool {
    false
}

/// Refused where `out` is the document or a file it names, however either is spelled: a `.kpb2`
/// file is written elsewhere.
fn refuse_clash(
    document: &std::path::Path,
    project: &kerf_model::Project,
    out: &std::path::Path,
) -> Result<()> {
    let beside = document.parent().unwrap_or(std::path::Path::new("."));
    let mut named = std::iter::once(document.to_path_buf())
        .chain(project.media.iter().map(|media| beside.join(&media.path)));
    let target =
        resolved(out).with_context(|| format!("cannot tell where {} is", out.display()))?;
    if let Some(clash) =
        named.find(|path| resolved(path).as_ref() == Some(&target) || one_file(out, path))
    {
        bail!(
            "{} is {}, which the document is or names: write the .kpb2 file elsewhere",
            out.display(),
            clash.display()
        );
    }
    if let Some(parent) = out.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("cannot make {}", parent.display()))?;
    }
    Ok(())
}

/// `--policy`, as [`parse_policy`] reads it.
fn policy(said: &str) -> Result<PosteriorPolicy> {
    parse_policy(said, "--policy").map_err(anyhow::Error::msg)
}

/// Each `--ref`, as [`parse_ref`] reads it.
fn refs(said: &[String]) -> Result<Vec<RefAsk>> {
    said.iter()
        .map(|said| parse_ref(said, "--ref").map_err(anyhow::Error::msg))
        .collect()
}

/// `--footage` and `--trust`, as [`parse_footage`] reads them.
fn footage(said: Option<&str>, trust: Option<&str>) -> Result<Option<FootageAsk>> {
    parse_footage(said, trust, "--footage").map_err(anyhow::Error::msg)
}

/// `--holdout`, as [`parse_holdout`] reads it.
fn holdout(said: &str) -> Result<HoldoutOptions> {
    parse_holdout(said, "--holdout").map_err(anyhow::Error::msg)
}

/// `--target`, as [`parse_target`] reads it.
fn target(said: &str) -> Result<kerf_engine::compose::ReferenceQuality> {
    parse_target(said, "--target").map_err(anyhow::Error::msg)
}

/// Frame `k` of a tensor of a file of `frames` frames.
fn frame_of<'a>(view: &TensorView<'a>, frames: u32, k: u32) -> Result<&'a [u8]> {
    let bytes = view
        .data
        .with_context(|| format!("`{}` names a slab, not bytes", view.entry.name))?;
    let length = bytes.len() / frames.max(1) as usize;
    Ok(&bytes[k as usize * length..(k as usize + 1) * length])
}

/// Whether each frame keeps what it observes, by [`kpb2::verify_posterior_consistency`].
fn consistency(read: &Container<'_>, manifest: &Kpb2Manifest) -> Result<Value> {
    let (Some(footage), Some(precision)) = (read.tensor("footage_rgb"), read.tensor("precision"))
    else {
        return Ok(json!(
            "nothing observed: the file has no footage_rgb and precision"
        ));
    };
    let Some((against, made)) = ["hdr_linear_rgb", "target_rgb"]
        .into_iter()
        .find_map(|name| read.tensor(name).map(|view| (name, view)))
    else {
        return Ok(json!(
            "nothing made to check against: no hdr_linear_rgb or target_rgb"
        ));
    };
    // A held-out frame's target is what it truly looked like, not what it observes.
    let held_out: Vec<u32> = match (&manifest.cross_time_holdout, against) {
        (Some(holdout), "target_rgb") => {
            holdout.targets.iter().map(|target| target.frame).collect()
        }
        _ => Vec::new(),
    };
    let (mut checked, mut observed) = (0u32, 0u64);
    for k in (0..manifest.frames).filter(|k| !held_out.contains(k)) {
        let known: Vec<f32> = frame_of(&precision, manifest.frames, k)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        let least = manifest
            .stream_c
            .get(k as usize)
            .and_then(|c| c.policy.preserve_observed_min_precision)
            .unwrap_or(kpb2::EVERY_OBSERVED_PIXEL);
        observed += kpb2::verify_posterior_consistency(
            frame_of(&footage, manifest.frames, k)?,
            &known,
            least,
            frame_of(&made, manifest.frames, k)?,
        )
        .map_err(|why| anyhow::anyhow!("frame {k} does not keep what it observes: {why}"))?;
        checked += 1;
    }
    Ok(json!({
        "against": against,
        "frames": checked,
        "held_out_frames_not_checked": held_out.len(),
        "observed_pixels_kept": observed,
    }))
}

/// The paired references the frames of a file name, each once, in the order first named: its
/// entity and size, how many frames name it, whether the file holds its tensors (a slice of
/// `ref_rgb`, `ref_canonical_xyz` and `ref_mask` whose SHA-256 is the one named), and what the
/// file's manifest says of it, its gauge with it. Refused where the file holds reference
/// tensors and a frame names one that is none of their slices.
fn paired_refs(read: &Container<'_>, manifest: &Kpb2Manifest) -> Result<Vec<Value>> {
    // Each slice `[1, H, W, C]` of a reference tensor, by its SHA-256.
    let slices = |name: &str| -> Option<Vec<kerf_generate::api::Sha256>> {
        let view = read.tensor(name)?;
        let bytes = view.data?;
        let count = view.entry.shape[0].max(1) as usize;
        // A tensor with a side of nothing holds no slice, and none can be asked of it.
        let each = (bytes.len() / count).max(1);
        Some(bytes.chunks(each).map(kpb2::sha256).collect())
    };
    let held = [
        slices("ref_rgb"),
        slices("ref_canonical_xyz"),
        slices("ref_mask"),
    ];
    let said = manifest.extra.get("kerf").and_then(|kerf| kerf.get("refs"));
    let mut named: Vec<(&kerf_generate::api::posterior::PairedRef, u32)> = Vec::new();
    for reference in manifest.stream_c.iter().flat_map(|c| &c.paired_refs) {
        match named.iter_mut().find(|(known, _)| *known == reference) {
            Some((_, frames)) => *frames += 1,
            None => named.push((reference, 1)),
        }
    }
    named
        .into_iter()
        .map(|(reference, frames)| {
            let wanted = [
                Some(&reference.ref_rgb),
                Some(&reference.ref_canonical_xyz),
                reference.ref_mask.as_ref(),
            ];
            let found = held
                .iter()
                .zip(wanted)
                .all(|(slices, wanted)| match (slices, wanted) {
                    (Some(slices), Some(wanted)) => slices.contains(wanted),
                    (_, None) => true,
                    (None, Some(_)) => false,
                });
            if !found && held[0].is_some() {
                bail!(
                    "a frame names the reference {}, and none of the file's is it",
                    reference.ref_rgb
                );
            }
            let about = said
                .and_then(|said| said["held"].as_array())
                .and_then(|held| {
                    held.iter()
                        .find(|about| about["ref_rgb"] == json!(reference.ref_rgb))
                });
            Ok(json!({
                "entity_id": reference.entity_id,
                "size": reference.size,
                "ref_rgb": reference.ref_rgb,
                "frames_naming": frames,
                "held": found,
                "frame": about.map(|about| &about["frame"]),
                "clip": about.map(|about| &about["clip"]),
                "pixels": about.map(|about| &about["pixels"]),
                "gauge": about.map(|about| &about["gauge"]),
            }))
        })
        .collect()
}

/// `kerf posterior dataset`: a file of `out` for each run of `each` frames of each sequence with a
/// mesh of `projects`, packed as `options` say.
fn dataset(projects: &[PathBuf], each: i64, options: &PackOptions, out: &Path) -> Result<()> {
    std::fs::create_dir_all(out).with_context(|| format!("cannot make {}", out.display()))?;
    let (mut made, mut there, mut frames) = (Vec::new(), 0u32, 0u32);
    let mut failed: Vec<Value> = Vec::new();
    let mut names = std::collections::HashSet::new();
    for asked in projects {
        let mut fail = |why: String, file: Option<&str>| {
            failed.push(json!({"project": asked, "file": file, "why": why}));
        };
        let loaded = crate::direct::resolve_document(Some(asked), None).and_then(|document| {
            let (project, catalog, _) =
                kerf_engine::render::still::load_project_document_with_catalog(&document)?;
            Ok((document, project, catalog))
        });
        let (document, project, catalog) = match loaded {
            Ok(loaded) => loaded,
            Err(why) => {
                fail(format!("{why:#}"), None);
                continue;
            }
        };
        // A folder's document is often `main.kerf`: what says which it is, is the folder.
        let named = document.parent().and_then(Path::file_name);
        let named = [named, document.file_stem()]
            .into_iter()
            .flatten()
            .map(|part| part.to_string_lossy())
            .collect::<Vec<_>>()
            .join("-");
        let with_meshes: Vec<&str> = project
            .sequences
            .iter()
            .filter(|sequence| {
                sequence.tracks.iter().flat_map(|track| &track.clips).any(
                    |clip| matches!(&clip.content, Content::Generator { fx, .. } if fx == "mesh"),
                )
            })
            .map(|sequence| sequence.id.as_str())
            .collect();
        if with_meshes.is_empty() {
            fail("no sequence of it has a mesh".to_owned(), None);
        }
        for sequence in with_meshes {
            let mut options = options.clone();
            options.packets.sequence = Some(sequence.to_owned());
            let whole = match Packets::new(&project, &catalog, &options.packets) {
                Ok(packets) => packets.frames(),
                Err(why) => {
                    fail(why, None);
                    continue;
                }
            };
            for first in whole.clone().step_by(each as usize) {
                let run = first..(first + each).min(whole.end);
                let name = format!("{named}-{sequence}-{:06}.kpb2", run.start);
                if !names.insert(name.clone()) {
                    fail(
                        "another document has a file of this name".to_owned(),
                        Some(&name),
                    );
                    continue;
                }
                let file = out.join(&name);
                if file.exists() {
                    there += 1;
                    continue;
                }
                options.frames = Some(run);
                match pack(&project, &catalog, &options, &file) {
                    Ok(report) => {
                        frames += report.frames;
                        made.push(name);
                    }
                    Err(why) => fail(why, Some(&name)),
                }
            }
        }
    }
    let none = made.is_empty() && there == 0;
    crate::say!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "out": out,
            "made": made,
            "frames": frames,
            "already_there": there,
            "failed": failed,
        }))?
    );
    if none {
        anyhow::bail!("nothing was packed");
    }
    Ok(())
}

/// `kerf posterior stream`: the frames `said_frames` of the document `project`, streamed
/// through the provider's model ([`kerf_tools::posterior::stream`]), those made written to `out`.
fn stream(
    project: &std::path::Path,
    packet_options: &PacketOptions,
    said_frames: Option<&str>,
    provider: Option<&str>,
    options: &LiveOptions,
    out: &std::path::Path,
) -> Result<()> {
    let document = crate::direct::resolve_document(Some(project), None)?;
    let (project, catalog, _) =
        kerf_engine::render::still::load_project_document_with_catalog(&document)?;
    refuse_clash(&document, &project, out)?;
    // Everything that needs no provider is checked before its settings and key are read.
    let prepared = kerf_tools::posterior::prepare(
        &project,
        &catalog,
        packet_options,
        said_frames,
        "--frames",
        out,
    )
    .map_err(anyhow::Error::msg)?;
    let client = client(provider).map_err(anyhow::Error::msg)?;
    match kerf_tools::posterior::stream(prepared, &project, &client, options, out) {
        Ok(said) => {
            crate::say!("{}", serde_json::to_string_pretty(&said)?);
            Ok(())
        }
        Err(not) => {
            if let Some(said) = not.said {
                crate::say!("{}", serde_json::to_string_pretty(&said)?);
            }
            bail!("{}", not.why)
        }
    }
}

fn size(said: &str) -> Result<[u32; 2]> {
    let (width, height) = said
        .split_once('x')
        .context("`--size` is a width and a height, as 16x8")?;
    let [width, height] = [width, height].map(|side| side.trim().parse::<u32>().unwrap_or(0));
    if width == 0 || height == 0 {
        bail!("`--size` is a width and a height above 0, as 16x8");
    }
    Ok([width, height])
}

pub fn run(action: &PosteriorAction) -> Result<()> {
    match action {
        PosteriorAction::Contract => {
            crate::say!("{}", kerf_generate::posterior::contract());
        }
        PosteriorAction::Check { provider } => {
            let client = client(provider.as_deref()).map_err(anyhow::Error::msg)?;
            let capabilities = client.capabilities().map_err(anyhow::Error::msg)?;
            let disagreements = capabilities.disagreements();
            crate::say!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "provider": client.provider(),
                    "url": client.url(),
                    "capabilities": capabilities,
                    "disagreements": disagreements,
                }))?
            );
            if !disagreements.is_empty() {
                bail!(
                    "{} reads Posterior v2 differently from this Kerf: {}",
                    client.url(),
                    disagreements.join("; ")
                );
            }
        }
        PosteriorAction::Probe {
            provider,
            model,
            size: said,
            frames,
            cut_at,
        } => {
            let client = client(provider.as_deref()).map_err(anyhow::Error::msg)?;
            let report = probe(
                &client,
                &ProbeOptions {
                    model: model.clone(),
                    size: size(said)?,
                    frames: *frames,
                    cut_at: (*cut_at < *frames).then_some(*cut_at),
                    ..Default::default()
                },
            )
            .map_err(anyhow::Error::msg)?;
            crate::say!("{}", serde_json::to_string_pretty(&report)?);
        }
        PosteriorAction::Pack {
            project,
            sequence,
            frames: said_frames,
            scale,
            policy: said_policy,
            holdout: said_holdout,
            target: said_target,
            refs: said_refs,
            footage: said_footage,
            trust,
            metres_per_frame_height,
            cpu,
            out,
        } => {
            let document = crate::direct::resolve_document(Some(project), None)?;
            let (project, catalog, _) =
                kerf_engine::render::still::load_project_document_with_catalog(&document)?;
            // A file the document is, or names, is never written over.
            refuse_clash(&document, &project, out)?;
            let options = PackOptions {
                packets: PacketOptions {
                    sequence: sequence.clone(),
                    scale: *scale,
                    policy: said_policy
                        .as_deref()
                        .map(policy)
                        .transpose()?
                        .unwrap_or_default(),
                    metres_per_frame_height: *metres_per_frame_height,
                    accel: if *cpu { Accel::Never } else { Accel::Settled },
                    refs: refs(said_refs)?,
                    footage: footage(said_footage.as_deref(), trust.as_deref())?,
                    warp: None,
                },
                frames: said_frames.as_deref().map(frames).transpose()?,
                holdout: said_holdout.as_deref().map(holdout).transpose()?,
                target: said_target.as_deref().map(target).transpose()?,
            };
            let report = pack(&project, &catalog, &options, out).map_err(anyhow::Error::msg)?;
            let mut said = serde_json::to_value(&report)?;
            said["out"] = json!(out);
            crate::say!("{}", serde_json::to_string_pretty(&said)?);
        }
        PosteriorAction::Dataset {
            projects,
            each,
            scale,
            policy: said_policy,
            target: said_target,
            holdout: said_holdout,
            cpu,
            out,
        } => {
            let holdout = said_holdout.as_deref().map(holdout).transpose()?;
            let options = PackOptions {
                packets: PacketOptions {
                    scale: *scale,
                    policy: said_policy
                        .as_deref()
                        .map(policy)
                        .transpose()?
                        .unwrap_or_default(),
                    accel: if *cpu { Accel::Never } else { Accel::Settled },
                    ..PacketOptions::default()
                },
                frames: None,
                target: match &holdout {
                    Some(_) => None,
                    None => Some(target(said_target.as_deref().unwrap_or_default())?),
                },
                holdout,
            };
            dataset(projects, i64::from(*each), &options, out)?;
        }
        PosteriorAction::Stream {
            project,
            sequence,
            frames: said_frames,
            chunk,
            provider,
            model,
            scale,
            policy: said_policy,
            refs: said_refs,
            footage: said_footage,
            trust,
            metres_per_frame_height,
            cpu,
            out,
        } => stream(
            project,
            &PacketOptions {
                sequence: sequence.clone(),
                scale: *scale,
                policy: said_policy
                    .as_deref()
                    .map(policy)
                    .transpose()?
                    .unwrap_or_default(),
                metres_per_frame_height: *metres_per_frame_height,
                accel: if *cpu { Accel::Never } else { Accel::Settled },
                refs: refs(said_refs)?,
                footage: footage(said_footage.as_deref(), trust.as_deref())?,
                warp: None,
            },
            said_frames.as_deref(),
            provider.as_deref(),
            &LiveOptions {
                model: model.clone(),
                chunk: *chunk,
                ..LiveOptions::default()
            },
            out,
        )?,
        PosteriorAction::Inspect { file, verify } => {
            let bytes =
                std::fs::read(file).with_context(|| format!("cannot read {}", file.display()))?;
            let read = Container::parse(&bytes, Kind::File)
                .with_context(|| format!("{} is not a .kpb2 file", file.display()))?;
            read.verify_hashes()
                .with_context(|| format!("{} is not as it was written", file.display()))?;
            let manifest: Kpb2Manifest = read.manifest_as()?;
            let holdout = match &manifest.cross_time_holdout {
                Some(_) => Some(
                    kpb2::verify_cross_time_holdout(&read)
                        .map_err(anyhow::Error::msg)
                        .with_context(|| {
                            format!("{} does not hold to its holdout", file.display())
                        })?,
                ),
                None => None,
            };
            let consistency = match verify {
                true => Some(consistency(&read, &manifest).with_context(|| {
                    format!("{} does not keep what it observes", file.display())
                })?),
                false => None,
            };
            let refs = paired_refs(&read, &manifest)
                .with_context(|| format!("{} does not hold its references", file.display()))?;
            let tensors: Vec<serde_json::Value> = read
                .entries
                .iter()
                .map(|entry| {
                    serde_json::json!({
                        "name": entry.name,
                        "dtype": entry.dtype,
                        "shape": entry.shape,
                        "stream": tensor_spec(&entry.name).map(|spec| spec.stream),
                    })
                })
                .collect();
            crate::say!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "frames": manifest.frames,
                    "size": manifest.size,
                    "bytes": bytes.len(),
                    "tensors": tensors,
                    "hashes": "verified",
                    "paired_refs": refs,
                    "cross_time_holdout": holdout,
                    "posterior_consistency": consistency,
                }))?
            );
        }
    }
    Ok(())
}
