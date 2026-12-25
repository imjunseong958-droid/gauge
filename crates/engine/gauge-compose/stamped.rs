// What the stamp of the code that draws frames is made of (`build.rs`), named once for the
// stamp and for the test that holds it to them (`tests/compose/frame_cache.rs`): both take
// this file in as it is.

/// The folders whose files are that code, from this crate's. Only the foundation crates
/// `gauge-compose` actually draws with are named here, so edits to unrelated crates such as
/// `gauge-lang`, `gauge-protocol`, `gauge-secrets`, or `gauge-generate-api` do not change the
/// stamp and force a cascading rebuild.
const STAMPED_FOLDERS: [&str; 14] = [
    "../../core/gauge-color/src",
    "../../core/gauge-geom/src",
    "../../core/gauge-model/src",
    "../../core/gauge-text/src",
    "../../core/gauge-text/fonts",
    "../../compute/gauge-kernel/src",
    "../../compute/gauge-raster/src",
    "../../compute/gauge-draw/src",
    "../../compute/gauge-gpu-cl/src",
    "../../compute/gauge-sim/src",
    "../../compute/gauge-gpu/src",
    "../../compute/gauge-motion/src",
    "../gauge-decode/src",
    "src",
];

/// The kinds of file in them that are that code: Rust, the kernels and what they are written
/// out with for OpenCL, the catalogs, the tables of a look, and the fonts text is drawn in.
const STAMPED_KINDS: [&str; 6] = ["rs", "wgsl", "cl", "tsv", "cube", "ttf"];
