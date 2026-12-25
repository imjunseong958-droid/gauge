//! The text form of Gauge projects.
//!
//! A project is a `.gauge` document: the canonical file that people, agents,
//! and version control all read. Every change is a script of edit
//! operations in the same vocabulary. Both directions are deterministic.

mod captions;
mod diff;
mod doc;
mod facts;
mod forward;
pub mod legacy;
mod lex;
mod making;
pub mod preset;
mod reference;
mod script;
mod sound;
mod text;
mod world;

pub use captions::{
    caption_characters, caption_script, is_a_sound_note, to_srt, to_vtt, Word, CAPTION_GAP_FRAMES,
    READING_SPEED, SHORT_CAPTION_SIXTHS,
};
pub use diff::diff_text;
pub use doc::{
    keyed_as_a_script_writes, keyed_as_written, parse_document, parse_document_as_far_as_read,
    parse_document_relaxed, print_document, words_as_lexed, Document, PrintOptions, Written,
    VERSION,
};
pub use facts::{
    airs, Barred, Breaks, Facts, NoFacts, Place, Snap, Snaps, Speech, BEAT, WORD_SLACK,
};
pub use forward::{bring_forward, Forwarded};
pub use making::print_step;
pub use reference::{fx_reference, property_reference, reference, reference_compact};
pub use script::{
    apply_script, apply_script_expanded, apply_script_expanded_with, apply_script_with,
    expand_script_for, print_op, print_ops, sequence_position, Applied,
};
pub use sound::{EdgeSound, Heard, Sound};
pub use text::{parse_fx_ref, print_param, Clock};
