//! Motion graphics drawn from numbers: what a document can say in a line and a frame can draw alone,
//! with no state carried from the frame before, so any frame can be drawn first.

pub mod outline;
pub mod particles;
pub mod shape;
mod sources;

pub use outline::Combine;
pub use particles::Emitter;
pub use shape::{Figure, Outline, Paint, Shape};
pub use sources::{
    emitter_for_clip, emitter_for_params, shape_for_clip, shape_for_params, SOURCES,
};
