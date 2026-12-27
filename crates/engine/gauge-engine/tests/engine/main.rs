//! gauge-engine's integration tests, one test binary, each former test file a module. kept_sound and sections stay binaries of their own: they count renders through the process-wide section counters (`section_stats`), which tests running beside them would move.

mod delivery;
mod footage_color;
mod frame_cache;
mod live_mix;
mod media_index;
mod models;
mod posterior_field;
mod program_render;
mod projection_specular;
mod recipe_render;
mod shot_fixtures;
mod sound_effects;
mod sound_place;
