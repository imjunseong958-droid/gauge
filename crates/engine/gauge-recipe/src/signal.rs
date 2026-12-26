//! A signal: a number over time that a recipe hands a model.
//!
//! A guide says where things are, and a prompt what they are. Neither says
//! when: the frame a ball lands on, how a light comes up, how much smoke
//! there is from one second to the next. A signal does, as a number from 0
//! to 1 for each frame, and the prompt says what it is of.
//!
//! It is a clip of the project, `gen=signal@1`, that draws nothing and
//! whose `value` is keyframed as any number is, so it is cut, moved,
//! proposed, and merged with the rest of its sequence:
//!
//! ```text
//! clip bounce gen=signal@1 at=0f dur=96f
//!   set value={0f:0 11f:0 12f:1 13f:0 35f:0 36f:1 37f:0}
//! ```
//!
//! A `generate` line names it, `signal=bounce`, and the request holds what
//! it comes to on each frame of its sequence, from the sequence's first:
//!
//! ```json
//! "signals": [{ "name": "bounce", "rate": 24.0, "values": [0.0, 0.0, 1.0] }]
//! ```
//!
//! Where the clip is not, before it and after it, and where it or its
//! track is turned off, the signal is 0. A model's program brings the values to the frames
//! the model makes; Gauge does not know how a model reads one.

use gauge_model::{Content, Project, Value, SIGNAL, SIGNAL_VALUE};
use serde::Serialize;
use sha2::{Digest, Sha256};

/// A signal as a model is handed it, and as a request holds it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Signal {
    /// The clip it is, by its id.
    pub name: String,
    /// The frames a second its values are at, which is its sequence's rate.
    pub rate: f64,
    /// What it is on each frame of its sequence, from the first: 0 to 1.
    pub values: Vec<f64>,
}

impl Signal {
    /// The signal clip `id` of `project` is. What is wrong is said as a
    /// `generate` line's `signal=` is read.
    pub fn read(project: &Project, id: &str) -> std::result::Result<Self, String> {
        for sequence in &project.sequences {
            let Some(world) = &sequence.world else {
                continue;
            };
            let from_physics = world
                .physics
                .as_ref()
                .and_then(|p| p.annotations.iter().find(|a| a.id == id));
            let from_output = world
                .output
                .as_ref()
                .and_then(|o| o.annotations.iter().find(|a| a.id == id));
            if let Some((ann, is_physics)) = from_physics
                .map(|a| (a, true))
                .or_else(|| from_output.map(|a| (a, false)))
            {
                let rate = sequence.rate;
                let dt = rate.frame_duration().flicks().max(1);
                let frames = rate.frames_round(sequence.duration()).max(0);
                let values = (0..frames)
                    .map(|frame| {
                        let out_t = rate.time_of(frame).flicks();
                        let eval_t = if is_physics
                            && let Some(out) = &world.output
                            && let Some(cut) = out
                                .cuts
                                .iter()
                                .filter(|c| c.contains_out_flicks(out_t))
                                .max_by_key(|c| c.layer)
                        {
                            cut.out_to_world_flicks(out_t)
                        } else {
                            out_t
                        };
                        let read =
                            gauge_model::world::evaluate_annotation_at_flicks(ann, eval_t, dt)
                                .map_or(0.0, |ev| ev.as_scalar());
                        if read.is_finite() {
                            (read.clamp(0.0, 1.0) * 1e4).round() / 1e4
                        } else {
                            0.0
                        }
                    })
                    .collect();
                return Ok(Self {
                    name: id.to_owned(),
                    rate: rate.fps(),
                    values,
                });
            }
        }
        let at = project
            .locate(id)
            .ok_or_else(|| format!("`signal={id}`: {}", project.no_clip(id)))?;
        let clip = project.clip_at(at);
        let params = match &clip.content {
            Content::Generator { fx, params, .. } if fx.as_str() == SIGNAL => params,
            _ => {
                return Err(format!(
                    "`signal={id}` names a clip that is not a signal: a signal is a `gen={SIGNAL}@1` clip, whose `{SIGNAL_VALUE}` is keyframed"
                ))
            }
        };
        let sequence = &project.sequences[at.sequence];
        let on = clip.enabled && sequence.tracks[at.track].enabled;
        let rate = sequence.rate;
        let value = params.get(SIGNAL_VALUE);
        let frames = rate.frames_round(sequence.duration()).max(0);
        let values = (0..frames)
            .map(|frame| {
                let time = rate.time_of(frame);
                if !on || time < clip.start || time >= clip.end() {
                    return 0.0;
                }
                let read = match value.map(|value| value.value_at(clip.time_at(time))) {
                    Some(Value::Number(number)) if number.is_finite() => number,
                    _ => 0.0,
                };
                // To four places, which is finer than a model follows and the same on any machine.
                (read.clamp(0.0, 1.0) * 1e4).round() / 1e4
            })
            .collect();
        Ok(Self {
            name: id.to_owned(),
            rate: rate.fps(),
            values,
        })
    }

    /// As a model is handed it, in a request.
    pub fn handed(&self) -> gauge_generate_api::Signal {
        gauge_generate_api::Signal {
            name: self.name.clone(),
            rate: self.rate,
            values: self.values.clone(),
        }
    }

    /// The value it holds on every frame, where it never changes: such a
    /// signal says nothing of when.
    pub fn steady(&self) -> Option<f64> {
        let first = *self.values.first()?;
        self.values
            .iter()
            .all(|value| *value == first)
            .then_some(first)
    }

    /// A hash of what a model is handed of it, as the request writes it: a take is held to
    /// that, and not to the rest of the sequence the clip is in.
    pub(crate) fn hash(&self) -> String {
        let mut hasher = Sha256::new();
        let asked = serde_json::to_value(self).expect("a name and numbers serialize");
        let canonical = match asked {
            serde_json::Value::Object(map) => {
                let sorted: std::collections::BTreeMap<_, _> = map.into_iter().collect();
                let mut out = serde_json::Map::with_capacity(sorted.len());
                for (k, v) in sorted {
                    out.insert(k, v);
                }
                serde_json::Value::Object(out)
            }
            other => other,
        };
        hasher.update(canonical.to_string());
        hex::encode(hasher.finalize())
    }
}
