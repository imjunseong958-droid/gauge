//! What a pack is asked for, as a terminal's flags and an agent's tool say it, and the target a
//! render model is to make of a frame a session is sent: the frame drawn again by the engine as
//! well as it can ([`Compositor::scene_radiance_reference`]).

use super::{floats, Anchors, HoldoutOptions, PackOptions, Packets};
use gauge_compose::ReferenceQuality;
use gauge_generate_api::gpb2::PacketTensor;
use gauge_generate_api::posterior::PosteriorPolicy;
use serde_json::{json, Value};

/// The frames `said` names: `a..b` (from frame a up to, not with, b) or `a..=b`. How a pack's
/// frames are said wherever one is asked for, a terminal's `--frames` or an agent's tool; a
/// refusal names what was asked as `named` (`--frames`, `gpb2.frames`).
pub fn parse_frames(said: &str, named: &str) -> Result<std::ops::Range<i64>, String> {
    let wrong = || format!("`{named}` is `a..b` or `a..=b`, as 0..24, and `{said}` is not");
    let (first, last) = said.split_once("..").ok_or_else(wrong)?;
    let (last, past) = match last.strip_prefix('=') {
        Some(last) => (last, 1),
        None => (last, 0),
    };
    let first: i64 = first.trim().parse().map_err(|_| wrong())?;
    let last: i64 = last.trim().parse().map_err(|_| wrong())?;
    let end = last.checked_add(past).ok_or_else(wrong)?;
    Ok(first..end)
}

/// What every frame asks of the model, as `said`: a mode by its name (`forward`, `inverse`,
/// `relight`, `harmonize`, `complete`, `compose_4d`), or a whole policy as JSON. A policy of a
/// mode this Gauge does not know is refused: it would be asked of no model. A refusal names what
/// was asked as `named` (`--policy`, `gpb2.policy`).
pub fn parse_policy(said: &str, named: &str) -> Result<PosteriorPolicy, String> {
    let policy = if said.trim_start().starts_with('{') {
        serde_json::from_str(said).map_err(|error| format!("`{named}` is not a policy: {error}"))?
    } else {
        let mode: gauge_generate_api::posterior::Mode =
            serde_json::from_value(Value::String(said.trim().to_owned()))
                .map_err(|_| format!("`{named}` is a mode or a policy as JSON"))?;
        PosteriorPolicy {
            mode,
            ..PosteriorPolicy::default()
        }
    };
    if policy.mode == gauge_generate_api::posterior::Mode::Unknown {
        return Err(format!(
            "`{named} {said}` asks for no mode this Gauge knows"
        ));
    }
    Ok(policy)
}

/// The holdout `said`: `anchors=…,nearest=…,seed=…,exposure=…,patch=…`, each optional and
/// comma-separated: the anchors as `nearN` (every frame a target, observed from up to N frames
/// on each side) or as frames of the file joined by `+` (those shown as themselves, each other
/// frame observed from the `nearest` of them nearest it), `exposure` the share of patches left
/// observed ([`HoldoutOptions::keep_ratio`]) and `patch` a patch's side in pixels. Empty is
/// every default. A refusal names what was asked as `named` (`--holdout`, `gpb2.holdout`).
pub fn parse_holdout(said: &str, named: &str) -> Result<HoldoutOptions, String> {
    let mut options = HoldoutOptions::default();
    let mut nearest_said = false;
    for part in said
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
    {
        let (key, value) = part
            .split_once('=')
            .ok_or_else(|| format!("`{named}` takes `key=value`s, and `{part}` is not one"))?;
        let number = || format!("`{named} {key}=` is a number, and `{value}` is not");
        match key {
            "anchors" => {
                options.anchors = match value.strip_prefix("near") {
                    Some(reach) => Anchors::Near(reach.parse().map_err(|_| number())?),
                    None => Anchors::Frames(
                        value
                            .split('+')
                            .map(|frame| frame.trim().parse::<u32>())
                            .collect::<Result<_, _>>()
                            .map_err(|_| {
                                format!(
                                    "`anchors={value}` is `nearN`, or frames of the file joined by `+`"
                                )
                            })?,
                    ),
                };
            }
            "nearest" => {
                options.nearest = value.parse().map_err(|_| number())?;
                nearest_said = true;
                if options.nearest == 0 {
                    return Err(format!(
                        "`{named} nearest=` is 1 or more: how many anchors observe a target"
                    ));
                }
            }
            "seed" => options.seed = value.parse().map_err(|_| number())?,
            "exposure" => options.keep_ratio = value.parse().map_err(|_| number())?,
            "patch" => options.patch = value.parse().map_err(|_| number())?,
            _ => {
                return Err(format!(
                    "`{named}` has no `{key}`: it takes anchors, nearest, seed, exposure and patch"
                ))
            }
        }
    }
    if nearest_said && matches!(options.anchors, Anchors::Near(_)) {
        return Err(format!(
            "`{named} nearest=` is for anchors listed as frames (`anchors=0+8+16`): with \
             `anchors=nearN` every frame is observed from the N on each side of it"
        ));
    }
    Ok(options)
}

/// The most pixels across a pixel of a target is drawn by, and the most paths of each.
const MOST: (u32, u32) = (16, 65_536);

/// How well targets are drawn, as `said`: `across=2` (how many times as many pixels are drawn
/// across and down) and `paths=64` (how many paths gather the light of each), each optional and
/// comma-separated. Empty is every default. A refusal names what was asked as `named`.
pub fn parse_target(said: &str, named: &str) -> Result<ReferenceQuality, String> {
    let mut quality = ReferenceQuality::default();
    for part in said
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
    {
        let (key, value) = part.split_once('=').unwrap_or((part, ""));
        let (held, most) = match key {
            "across" => (&mut quality.across, MOST.0),
            "paths" => (&mut quality.paths, MOST.1),
            _ => {
                return Err(format!(
                    "`{named}` has no `{key}`: it takes across and paths"
                ))
            }
        };
        *held = value
            .parse()
            .ok()
            .filter(|value| (1..=most).contains(value))
            .ok_or_else(|| {
                format!("`{named} {key}=` is a number from 1 to {most}, and `{value}` is not")
            })?;
    }
    Ok(quality)
}

pub(super) fn refuse_both(options: &PackOptions) -> Result<(), String> {
    let footage = options.packets.footage.is_some();
    match (&options.holdout, &options.target) {
        (Some(_), Some(_)) => Err(
            "a file held out across time has its target: what was held out. Ask for one or the other"
                .to_owned(),
        ),
        (Some(_), None) if footage => Err(
            "a file held out across time has its footage: what its anchors saw. Ask for one or the other"
                .to_owned(),
        ),
        (None, Some(_)) if footage => Err(
            "a target is the light of the meshes alone, which footage behind them is no part of: ask for one or the other"
                .to_owned(),
        ),
        _ => Ok(()),
    }
}

/// What a file's manifest says of its targets.
pub(super) fn target_said(quality: ReferenceQuality) -> Value {
    json!({
        "tensor": "target_rgb",
        "across": quality.across,
        "paths": quality.paths,
        "is": "the light of the frame whole, which Stream A comes near: drawn on `across` times as many pixels each way and averaged, and where the document asks for bounced light with that light followed by `paths` paths a place in place of the engine's probes. Smoke and light inside a mesh are solved as in Stream A. Every other tensor is what a session is sent for the frame",
    })
}

impl Packets {
    /// Frame `frame` as a model is to make it.
    pub(super) fn target(&self, frame: i64, quality: ReferenceQuality) -> PacketTensor {
        let at = self.sequence.rate.time_of(frame);
        let drawn = self
            .compositor
            .scene_radiance_reference(at, self.options.scale, quality);
        floats("target_rgb", &drawn.rgb, self.size())
    }
}

/// A paired reference asked for: a frame of the sequence, and the mesh clip it is of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefAsk {
    pub frame: i64,
    pub clip: String,
}

/// The reference `said`: `<frame>:<clip>`, a frame of the sequence and a `gen=mesh` clip's id,
/// as `12:hero`. A refusal names what was asked as `named` (`--ref`, `gpb2.refs`).
pub fn parse_ref(said: &str, named: &str) -> Result<RefAsk, String> {
    let wrong = || format!("`{named}` is `<frame>:<clip>`, as 12:hero, and `{said}` is not");
    let (frame, clip) = said.split_once(':').ok_or_else(wrong)?;
    let frame = frame.trim().parse().map_err(|_| wrong())?;
    let clip = clip.trim();
    if clip.is_empty() {
        return Err(wrong());
    }
    Ok(RefAsk {
        frame,
        clip: clip.to_owned(),
    })
}
