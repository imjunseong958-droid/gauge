//! What the clips of a guide say they are (`prompt=` on a clip), for a model that reads it.
//!
//! A step's prompt says what the whole shot is, and a guide of plain solids does not say which
//! solid is which: handed two like boxes and "a red car and a white van", a model made both
//! red and white. A clip of the guide's sequence that says `prompt="a red car"` is handed over
//! with its own words and a mask of where the guide shows it, frame by frame, as the guide is
//! drawn, so the model is told what is where. Clips that say the same words are one region.

use gauge_model::making::{Ask, Source, Step};
use gauge_model::{Project, TrackKind};

/// Words clips of a guide say they are, and the clips that say them, by their ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Said {
    pub prompt: String,
    pub clips: Vec<String>,
}

/// The `render` step of `steps` that draws the guide `ask` hands its model, where a step of
/// them draws it.
pub(crate) fn guide_drawn<'a>(steps: &'a [Step], ask: &Ask) -> Option<&'a Step> {
    let Some(Source::Made(name)) = &ask.guide else {
        return None;
    };
    steps
        .iter()
        .find(|step| matches!(step, Step::Render { to, .. } if to == name))
}

/// What the clips of a guide of `sequence` say they are, as the guide draws them: of only what
/// a model films where `only_filmed` says so. Each prompt once, with the clips that say it, in
/// the order the first of them is told. A clip says nothing to a model where the guide does not
/// draw it: one that is off, on a track that is off, that draws no picture (a camera, a light),
/// or that a model does not film in a guide of only what one films. A nested sequence is drawn
/// as one clip, so what its own clips say is not heard.
pub fn said(project: &Project, sequence: &str, only_filmed: bool) -> Vec<Said> {
    let Some(sequence) = project.sequence(sequence) else {
        return Vec::new();
    };
    let mut said: Vec<Said> = Vec::new();
    let mut record = |prompt: &str, id: String| {
        let prompt = prompt.trim();
        if prompt.is_empty() {
            return;
        }
        match said.iter_mut().find(|region| region.prompt == prompt) {
            Some(region) => {
                if !region.clips.contains(&id) {
                    region.clips.push(id);
                }
            }
            None => said.push(Said {
                prompt: prompt.to_owned(),
                clips: vec![id],
            }),
        }
    };
    if let Some(phys) = sequence.world.as_ref().and_then(|w| w.physics.as_ref()) {
        let ann_filmed = |domain: &str| {
            phys.annotations
                .iter()
                .any(|a| a.domain == domain && a.tags.get("filmed").is_some_and(|v| v == "true"))
        };
        let ann_prompt = |domain: &str| -> Option<&str> {
            phys.annotations.iter().find_map(|a| {
                if a.domain != domain {
                    return None;
                }
                if let Some(p) = a.tags.get("prompt").map(String::as_str)
                    && !p.trim().is_empty()
                {
                    return Some(p);
                }
                if a.port == "prompt"
                    && let gauge_model::world::AnnotationValue::Symbol(s) = &a.value
                    && !s.trim().is_empty()
                {
                    return Some(s.as_str());
                }
                None
            })
        };
        for domain in &phys.domains {
            match domain {
                gauge_model::world::PhysicsDomainSpec::VisualMesh { id, props, .. } => {
                    let enabled = props.as_deref().and_then(|p| p.enabled).unwrap_or(true);
                    let opacity = props.as_deref().and_then(|p| p.opacity).unwrap_or(1.0);
                    let filmed = props
                        .as_deref()
                        .and_then(|p| p.filmed)
                        .unwrap_or_else(|| ann_filmed(id));
                    if !enabled || opacity <= 0.0 || (only_filmed && !filmed) {
                        continue;
                    }
                    let prompt = props
                        .as_deref()
                        .and_then(|p| p.prompt.as_deref())
                        .filter(|s| !s.trim().is_empty())
                        .or_else(|| ann_prompt(id));
                    if let Some(prompt) = prompt {
                        record(prompt, id.clone());
                    }
                }
                gauge_model::world::PhysicsDomainSpec::VisualText {
                    id,
                    enabled,
                    opacity,
                    ..
                } => {
                    if !*enabled || *opacity <= 0.0 || (only_filmed && !ann_filmed(id)) {
                        continue;
                    }
                    if let Some(prompt) = ann_prompt(id) {
                        record(prompt, id.clone());
                    }
                }
                _ => {}
            }
        }
    }
    let tracks = sequence
        .tracks
        .iter()
        .filter(|track| track.enabled && track.kind == TrackKind::Video);
    for track in tracks {
        for clip in &track.clips {
            let drawn = clip.enabled && clip.draws() && (!only_filmed || clip.filmed());
            let Some(prompt) = clip.prompt().filter(|_| drawn) else {
                continue;
            };
            record(prompt, clip.id.to_string());
        }
    }
    said
}
