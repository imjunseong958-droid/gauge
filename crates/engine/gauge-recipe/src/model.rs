//! A model a recipe asks for a file, and what reaches it.
//!
//! Gauge has no model of its own and knows none by name. A recipe's `generate` line says what
//! is wanted in words any model takes: a prompt, what guides it, how long, what size, a seed.
//! Gauge writes that as a request ([`GenerateRequest`]), a JSON file
//! beside what the take's steps made ([`REQUEST_FILE`]), and hands it to a [`Generator`], which
//! asks the model however it is reached and writes the file at the request's `out`.
//!
//! The engine knows no server and runs no program for a model: what reaches the models a
//! person has set up is `gauge-generate`'s, which a host hands the engine. A generator says
//! which models it reaches and what each takes ([`Catalog`]), so whoever writes a recipe, an
//! agent included, learns it without anything being run.
//!
//! `signals` holds each signal the line names ([`super::signal`]): a number for each frame of
//! the clip's sequence, at that sequence's rate.
//!
//! For a model whose `reads` has `regions`, `regions` holds what the clips of the guide Gauge
//! draws say they are ([`super::regions`]): each prompt once, with a grey video drawn as the
//! guide is, white where the guide shows the clips that say it:
//! `[{"prompt": "a red car", "mask": "…/region1.mp4"}]`.

use super::{moves::Moves, signal::Signal};
use gauge_media::error::Result;
use std::path::PathBuf;

pub use gauge_generate_api::{
    Catalog, CatalogModel, GenerateError, GenerateRequest, Generation, Generator, HostResult,
    ModelSpec, Region, REQUEST_FILE, REQUEST_VERSION,
};
pub use gauge_model::making::{names_a_guide, Ask, Source, FILES, MOVES, REGIONS, SIGNAL};

/// The request a model is asked of what `ask` asks, with every file where it is:
/// `file` says where one of the project is, and `made` where one a step
/// made is, the one this writes among them. `signals` and `moves` are the ones it
/// names, read from the project, and `regions` what clips of its guide say they are.
pub(crate) fn request(
    ask: &Ask,
    file: &dyn Fn(&str) -> Result<PathBuf>,
    made: &dyn Fn(&str) -> PathBuf,
    signals: &[Signal],
    moves: &[Moves],
    regions: Vec<Region>,
) -> Result<GenerateRequest> {
    let place = |source: &Source| -> Result<String> {
        Ok(match source {
            Source::File(named) | Source::FileFrame { file: named, .. } => file(named)?,
            Source::Made(name) | Source::MadeFrame { name, .. } => made(name),
        }
        .to_string_lossy()
        .into_owned())
    };
    let optional = |source: &Option<Source>| source.as_ref().map(place).transpose();
    Ok(GenerateRequest {
        version: REQUEST_VERSION,
        model: ask.model.clone(),
        prompt: ask.prompt.clone(),
        guide: optional(&ask.guide)?,
        guides: ask
            .guides
            .iter()
            .map(|(name, source)| Ok((name.clone(), place(source)?)))
            .collect::<Result<_>>()?,
        first: optional(&ask.first)?,
        last: optional(&ask.last)?,
        references: ask.references.iter().map(place).collect::<Result<_>>()?,
        seconds: ask.seconds,
        size: ask.size.map(|(width, height)| [width, height]),
        seed: ask.seed,
        signals: signals.iter().map(Signal::handed).collect(),
        moves: moves.iter().map(Moves::handed).collect(),
        regions,
        more: ask.more.clone(),
        out: made(&ask.out).to_string_lossy().into_owned(),
        from: ask.from,
    })
}
