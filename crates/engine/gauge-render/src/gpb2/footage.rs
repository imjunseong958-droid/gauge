//! The footage a frame's packet carries beside what the engine draws ([`FootageAsk`]):
//! `footage_rgb`, `footage_alpha`, and in `precision` how far each pixel of it is to be kept.
//!
//! What is behind the meshes and what is seen of the frame itself are told apart by precision
//! alone. A plate from behind them is known only where no mesh is drawn over it: a model held to
//! the plate under a mesh would take the mesh away. A picture of the frame is known wherever it is
//! believed, the meshes' own pixels included.

use super::{floats, generator, Packets, Seen};
use gauge_compose::{ComposeOptions, Compositor};
use gauge_generate_api::gpb2::PacketTensor;
use gauge_model::{Catalog, Clip, Content, Id, Project, Sequence, Speed, Time, Track, TrackKind};
use serde_json::{json, Value};

/// The tensors of a frame's footage, in a file's order.
pub(super) const FOOTAGE: [&str; 3] = ["footage_rgb", "footage_alpha", "precision"];

/// The most bytes of pictures held at once while footage is cleaned.
const MOST_HELD: usize = 2 * 1024 * 1024 * 1024;

/// The footage every frame carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FootageAsk {
    pub plate: Plate,
    /// A media whose grey, frame for frame with the sequence, is how far each pixel is believed:
    /// white wholly, black not at all.
    pub trust: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Plate {
    /// What the sequence shows with its foreground meshes taken off.
    Behind,
    /// [`Plate::Behind`] with what moves in front of its still or panned background taken out, and
    /// what was behind it filled in from the other frames.
    Clean,
    /// A media of the project, frame for frame with the sequence: a picture of the frame itself,
    /// as a projection of reference photographs onto its meshes is.
    Media(String),
}

/// The footage `said`: `behind`, `clean`, or a media's id; with the media `trust`, where there is
/// one.
pub fn parse_footage(
    said: Option<&str>,
    trust: Option<&str>,
    named: &str,
) -> Result<Option<FootageAsk>, String> {
    let trust = trust.map(str::trim).filter(|said| !said.is_empty());
    let plate = match said.map(str::trim).filter(|said| !said.is_empty()) {
        None if trust.is_some() => {
            return Err(format!(
                "trust is of footage: `{named}` says which, `behind`, `clean` or a media's id"
            ))
        }
        None => return Ok(None),
        Some("behind") => Plate::Behind,
        Some("clean") => Plate::Clean,
        Some(media) => Plate::Media(media.to_owned()),
    };
    Ok(Some(FootageAsk {
        plate,
        trust: trust.map(str::to_owned),
    }))
}

/// What cleaning a plate came to.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Cleaned {
    /// How much less of what moved is left where it was: 0 is all of it, 1 none.
    pub ghost_reduction: f64,
    /// The share of the background seen in no frame, and so made up from what is around it.
    pub inpainted_fraction: f64,
}

/// A picture drawn frame for frame with the sequence.
struct Shown {
    compositor: Compositor,
    /// Of a media, how long it is: past its end it shows nothing, but one of a single frame shows
    /// it throughout.
    lasts: Option<Time>,
}

impl Shown {
    /// What it shows at `at`, three bytes a pixel, or why it shows nothing.
    fn picture(&self, at: Time, scale: f64, [width, height]: [u32; 2]) -> Result<Vec<u8>, String> {
        let at = match self.lasts {
            Some(Time::ZERO) => Time::ZERO,
            Some(lasts) if at >= lasts => return Err("it ends before the frame".to_owned()),
            _ => at,
        };
        let frame = self.compositor.frame(at, scale);
        if let Some(problem) = self.compositor.problems().first() {
            return Err(problem.clone());
        }
        if (frame.width, frame.height) != (width, height) {
            return Err(format!(
                "it is drawn {}x{} where the frames are {width}x{height}",
                frame.width, frame.height
            ));
        }
        let pixels = frame.rgba.as_chunks::<4>().0;
        Ok(pixels.iter().flat_map(|px| [px[0], px[1], px[2]]).collect())
    }
}

/// What draws the footage of a sequence's frames.
pub(super) struct Footage {
    ask: FootageAsk,
    plate: Shown,
    trust: Option<Shown>,
    /// Of [`Plate::Clean`], the frames cleaned: the first, and each one's picture with where
    /// something was taken out of it.
    clean: Option<(i64, Vec<[Vec<u8>; 2]>)>,
    pub(super) cleaned: Option<Cleaned>,
}

impl Footage {
    pub(super) fn new(
        project: &Project,
        catalog: &Catalog,
        sequence: &Sequence,
        ask: &FootageAsk,
    ) -> Result<Self, String> {
        let drawn = |project: &Project, lasts: Option<Time>| {
            Compositor::new(
                project,
                catalog,
                &ComposeOptions {
                    sequence: Some(sequence.id.to_string()),
                    captions: false,
                    ..ComposeOptions::default()
                },
            )
            .map(|compositor| Shown { compositor, lasts })
            .map_err(|error| error.to_string())
        };
        let media = |media: &str| {
            let (project, lasts) = only_media(project, sequence, media)?;
            drawn(&project, Some(lasts))
        };
        let plate = match &ask.plate {
            Plate::Behind | Plate::Clean => {
                let behind = without_foreground(project, sequence).ok_or_else(|| {
                    format!(
                        "sequence `{}` shows nothing behind its meshes: there is no footage of it",
                        sequence.id
                    )
                })?;
                drawn(&behind, None)?
            }
            Plate::Media(id) => media(id)?,
        };
        let trust = ask.trust.as_deref().map(media).transpose()?;
        Ok(Self {
            ask: ask.clone(),
            plate,
            trust,
            clean: None,
            cleaned: None,
        })
    }

    /// What a file's manifest says of it.
    pub(super) fn about(&self) -> Value {
        let plate = match &self.ask.plate {
            Plate::Behind => json!("behind"),
            Plate::Clean => json!("clean"),
            Plate::Media(media) => json!({ "media": media }),
        };
        json!({
            "plate": plate,
            "trust": self.ask.trust,
            "cleaned": self.cleaned,
            "footage_rgb": "the plate, linearised from the 8 bits a display shows, whole: under the meshes too",
            "precision": "how far a pixel of the plate is believed, 1 wholly and 0 not at all: `trust` where there is one, else 1. Of a plate from behind the meshes it is 0 where any mesh is drawn over the pixel; of a clean one, 0 also where something was taken out and what is there was filled in. In the unit in which a pixel seen once has variance 1",
        })
    }
}

/// Every renderable 3D entity of `sequence` (`(id, role)` where `role` is `"foreground"`,
/// `"shell"`, or `"plate"`): legacy `gen=mesh` track clips plus Layer-P `World::physics`
/// domains (`VisualMesh`, `RigidBody`, `Articulation`, cloth/rod/MPM/FEM/fracture/fluid/chip,
/// and `"ground"` when `ground_y` is finite), deduplicated preserving the first role.
pub(super) fn world_entities(sequence: &Sequence) -> Vec<(String, &'static str)> {
    let mut out: Vec<(String, &'static str)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut push = |id: &str, role: &'static str| {
        if !id.is_empty() && seen.insert(id.to_owned()) {
            out.push((id.to_owned(), role));
        }
    };
    for clip in sequence.tracks.iter().flat_map(|track| &track.clips) {
        if generator(clip) == Some("mesh") {
            push(clip.id.as_str(), clip.role.id());
        }
    }
    if let Some(phys) = sequence.world.as_ref().and_then(|w| w.physics.as_deref()) {
        use gauge_model::world::PhysicsDomainSpec;
        for domain in &phys.domains {
            match domain {
                PhysicsDomainSpec::VisualMesh {
                    id,
                    is_environment_shell,
                    props,
                    ..
                } => {
                    let role = match props.as_deref().and_then(|p| p.role.as_deref()) {
                        Some("shell") => "shell",
                        Some("plate") => "plate",
                        Some("foreground") => "foreground",
                        _ if *is_environment_shell => "shell",
                        _ => "foreground",
                    };
                    push(id, role);
                }
                PhysicsDomainSpec::VisualText { id, .. } => push(id, "foreground"),
                PhysicsDomainSpec::RigidBody { id, is_static, .. } => {
                    push(id, if *is_static { "shell" } else { "foreground" });
                }
                PhysicsDomainSpec::Articulation { id, .. }
                | PhysicsDomainSpec::Fracture { id, .. }
                | PhysicsDomainSpec::Cloth { id, .. }
                | PhysicsDomainSpec::TetFem { id, .. }
                | PhysicsDomainSpec::Mpm { id, .. }
                | PhysicsDomainSpec::Fluid { id, .. }
                | PhysicsDomainSpec::CosseratRod { id, .. }
                | PhysicsDomainSpec::ChipCochainField { id, .. } => push(id, "foreground"),
                PhysicsDomainSpec::AcousticCavity { .. }
                | PhysicsDomainSpec::AcousticBody { .. }
                | PhysicsDomainSpec::AnalogCircuit { .. } => {}
            }
        }
        if phys.ground_y.is_some_and(f64::is_finite) {
            push("ground", "shell");
        }
    }
    out
}

fn is_layer_p_background_mesh(d: &gauge_model::world::PhysicsDomainSpec) -> bool {
    let gauge_model::world::PhysicsDomainSpec::VisualMesh {
        is_environment_shell,
        props,
        ..
    } = d
    else {
        return false;
    };
    if props.as_deref().and_then(|p| p.enabled) == Some(false) {
        return false;
    }
    *is_environment_shell
        || props
            .as_deref()
            .and_then(|p| p.role.as_deref())
            .is_some_and(|r| matches!(r, "shell" | "plate"))
}

/// `project` with the foreground meshes of `sequence` taken off, where anything is left to see.
/// What is background to the world (`role=shell|plate`, Layer-P `VisualMesh` with
/// `is_environment_shell = true` or `role=shell|plate`, and enabled Layer-P `BackdropPlate`s)
/// stays, as do the lights.
///
/// It is a whole project because a [`Compositor`] draws one: it has no way to leave clips out.
pub fn without_foreground(project: &Project, sequence: &Sequence) -> Option<Project> {
    let foreground = |clip: &Clip| generator(clip) == Some("mesh") && !clip.role.is_background();
    let shows = |clip: &Clip| match &clip.content {
        Content::Media { .. } => true,
        Content::Generator { fx, .. } => {
            !foreground(clip) && !matches!(fx.as_str(), "camera" | "light" | "null" | "signal")
        }
        _ => false,
    };
    let track_background = sequence
        .tracks
        .iter()
        .filter(|track| track.enabled)
        .flat_map(|track| &track.clips)
        .any(|clip| clip.enabled && shows(clip));
    let world_background = sequence
        .world
        .as_ref()
        .and_then(|w| w.physics.as_deref())
        .is_some_and(|phys| {
            phys.domains.iter().any(is_layer_p_background_mesh)
                || phys.media_sources.iter().any(|m| {
                    m.enabled && m.kind == gauge_model::world::MediaSourceKind::BackdropPlate
                })
        });
    if !track_background && !world_background {
        return None;
    }
    let mut cloned = project.clone();
    if let Some(held) = cloned
        .sequences
        .iter_mut()
        .find(|held| held.id == sequence.id)
    {
        for track in &mut held.tracks {
            track.clips.retain(|clip| !foreground(clip));
        }
        if let Some(world) = held.world.as_mut()
            && let Some(phys) = world.physics.as_deref_mut()
        {
            phys.domains.retain(is_layer_p_background_mesh);
            phys.media_sources.retain(|m| {
                m.enabled && m.kind == gauge_model::world::MediaSourceKind::BackdropPlate
            });
            phys.ground_y = None;
        }
    }
    Some(cloned)
}

/// `project` with nothing in `sequence` but `media`, from its first frame, for as long as the
/// sequence is; and how long it lasts, zero for one of a single frame.
fn only_media(
    project: &Project,
    sequence: &Sequence,
    media: &str,
) -> Result<(Project, Time), String> {
    let held = project
        .media(media)
        .ok_or_else(|| format!("the project has no media `{media}` to take footage from"))?;
    let Some(video) = &held.video else {
        return Err(format!(
            "media `{media}` has no picture to take footage from"
        ));
    };
    // Bars beside a picture of another shape would be footage that says black.
    let [width, height] = [sequence.width, sequence.height].map(f64::from);
    let [own_width, own_height] = [video.width, video.height].map(|side| f64::from(side).max(1.0));
    if (own_width / own_height * height - width).abs() > 1.0 + width / own_width {
        return Err(format!(
            "media `{media}` is {own_width}x{own_height}, not the shape of sequence `{}`'s {width}x{height}: it is no picture of its frames",
            sequence.id
        ));
    }
    let lasts = match held.duration <= held.rate.frame_duration() {
        true => Time::ZERO,
        false => held.duration,
    };
    let id = |name: &str| Id::new(name).expect("a name that is an id");
    let clip = Clip::new(
        id("footage"),
        Content::Media {
            media: held.id.clone(),
            source_in: Time::ZERO,
            speed: Speed::ONE,
        },
        Time::ZERO,
        sequence.duration(),
    );
    let only = with_tracks(project, sequence, |tracks| {
        let mut track = Track::new(id("V1"), TrackKind::Video);
        track.clips.push(clip);
        *tracks = vec![track];
    });
    Ok((only, lasts))
}

fn with_tracks(
    project: &Project,
    sequence: &Sequence,
    change: impl FnOnce(&mut Vec<Track>),
) -> Project {
    let mut project = project.clone();
    if let Some(held) = project
        .sequences
        .iter_mut()
        .find(|held| held.id == sequence.id)
    {
        change(&mut held.tracks);
    }
    project
}

/// The linear light of each 8-bit value of a display's.
fn linear(value: u8) -> f32 {
    static LINEAR: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LINEAR.get_or_init(|| {
        std::array::from_fn(|value| gauge_color::srgb_to_linear(value as f32 / 255.0))
    })[usize::from(value)]
}

impl Packets {
    /// Get ready the footage of `frames`, where any is asked for: asked before a frame of them is
    /// ([`Packets::request`]). A clean plate is made of all of them at once, and footage that
    /// cannot be read at the first of them is refused.
    pub fn ready(&mut self, frames: std::ops::Range<i64>) -> Result<(), String> {
        let Some(footage) = &self.footage else {
            return Ok(());
        };
        let size = self.size();
        let scale = self.options.scale;
        let unread = |why| format!("the footage could not be drawn: {why}");
        let first = self.sequence.rate.time_of(frames.start);
        for shown in std::iter::once(&footage.plate).chain(&footage.trust) {
            shown.picture(first, scale, size).map_err(unread)?;
        }
        if footage.ask.plate != Plate::Clean {
            return Ok(());
        }
        let [width, height] = size.map(|side| side as usize);
        let count = usize::try_from(frames.end - frames.start).unwrap_or(0);
        if count < 3 || width < 16 || height < 16 {
            return Err(format!(
                "a clean plate is made of three frames or more, of 16x16 or more: {count} of {width}x{height} are too few to say what moves"
            ));
        }
        if count.saturating_mul(width * height * 3) > MOST_HELD {
            return Err(format!(
                "{count} frames of {width}x{height} are more than a clean plate is made of at once: ask for fewer, or a smaller scale"
            ));
        }
        let mut pictures = Vec::with_capacity(count);
        let mut covered = Vec::with_capacity(count);
        for frame in frames.clone() {
            let at = self.sequence.rate.time_of(frame);
            pictures.push(footage.plate.picture(at, scale, size).map_err(unread)?);
            // Where a foreground mesh stands, the thing it stands for is in the footage.
            let seen = self.see(frame);
            covered.push(
                (0..seen.pixels())
                    .map(|at| self.stands_in_front(&seen, at))
                    .collect::<Vec<bool>>(),
            );
        }
        let made = gauge_track::homography_motion::reconstruct_clean_plate_rgb(
            &pictures,
            width,
            height,
            Some(&covered),
        )
        .ok_or("no background could be found behind what moves in these frames")?;
        let clean = made
            .clean_frames
            .into_iter()
            .zip(made.orig_masks)
            .map(|(picture, taken)| [picture, taken])
            .collect();
        let footage = self.footage.as_mut().expect("footage, found above");
        footage.clean = Some((frames.start, clean));
        footage.cleaned = Some(Cleaned {
            ghost_reduction: made.ghost_reduction_ratio,
            inpainted_fraction: made.inpainted_fraction,
        });
        Ok(())
    }

    /// Its tensors put among the `names` of a file's, before those of the surface.
    pub(super) fn name_footage(&self, names: &mut Vec<&str>) {
        if self.footage.is_some() {
            let before = names.iter().position(|name| *name == "depth");
            let before = before.expect("depth, of every file");
            names.splice(before..before, FOOTAGE);
        }
    }

    fn stands_in_front(&self, seen: &Seen, at: usize) -> bool {
        let pixel = seen.pixel(at);
        let clip = seen.clip_of(&pixel).filter(|_| pixel.triangle.is_some());
        clip.is_some_and(|id| {
            self.sequence
                .tracks
                .iter()
                .flat_map(|track| &track.clips)
                .any(|clip| clip.id == id && !clip.role.is_background())
                || world_entities(&self.sequence)
                    .iter()
                    .any(|(eid, role)| eid == id && *role == "foreground")
        })
    }

    /// The footage of the frame `seen` is of, whose pixels the meshes cover by `alpha`. Where it
    /// shows nothing at the frame, none of it is known.
    pub(super) fn footage(&self, seen: &Seen, alpha: &[f32]) -> Vec<PacketTensor> {
        let Some(footage) = &self.footage else {
            return Vec::new();
        };
        let size = self.size();
        let shown = |shown: &Shown| shown.picture(seen.at, self.options.scale, size).ok();
        let (rgb, taken) = match &footage.clean {
            Some((first, made)) => {
                let index = usize::try_from(seen.frame - first).ok();
                match index.and_then(|index| made.get(index)) {
                    Some([rgb, taken]) => (Some(rgb.clone()), Some(taken)),
                    None => (None, None),
                }
            }
            None => (shown(&footage.plate), None),
        };
        let trust = footage.trust.as_ref().map(shown);
        let behind = !matches!(footage.ask.plate, Plate::Media(_));
        let believed = |at: usize| match &trust {
            None => 1.0,
            Some(None) => 0.0,
            Some(Some(trust)) => f32::from(trust[at * 3]) / 255.0,
        };
        let precision: Vec<f32> = (0..seen.pixels())
            .map(|at| {
                let hidden = behind && alpha[at] > 0.0;
                let filled = taken.is_some_and(|taken| taken[at] > 0);
                match rgb.is_none() || hidden || filled {
                    true => 0.0,
                    false => believed(at),
                }
            })
            .collect();
        let cover = vec![f32::from(u8::from(rgb.is_some())); seen.pixels()];
        let rgb: Vec<f32> = match rgb {
            Some(rgb) => rgb.into_iter().map(linear).collect(),
            None => vec![0.0; seen.pixels() * 3],
        };
        FOOTAGE
            .iter()
            .zip([rgb, cover, precision])
            .map(|(name, values)| floats(name, &values, size))
            .collect()
    }
}
