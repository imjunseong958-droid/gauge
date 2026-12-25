//! A shot as a graph, for whoever shows or changes one: the editor's bridge,
//! for a person, and an agent's tools (`gauge-mcp`), for an agent.
//!
//! What a person sees in the editor's graph an agent reads with `look`, and
//! what a person sets there an agent sets with `edit`, so both go through
//! the one reading and the one rule here:
//!
//! - [`graph`]: the steps that make a media laid out with what they read
//!   ([`gauge_engine::recipe::graph()`]).
//! - [`signals`]: a signal's keys read from the onsets of a sound.
//! - [`takes`]: a shot's takes held to its guide by where its subjects are,
//!   to choose among them by.
//! - [`tracks`]: where a thing goes and the matte of a thing, read from
//!   footage: a clip that follows a point, and a mask that holds to an object.
//!
//! A change to a shot's steps is the same for both: `step` lines of an edit
//! of the document, which undo takes back.
//!
//! Nothing here runs a step or asks a server.

mod error;
pub mod graph;
pub mod signals;
pub mod takes;
pub mod tracks;

pub use error::ShotError;
