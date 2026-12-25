//! Quality control checks, edit/text/brand lints, speech cut diagnostics, and sync alignment.

pub mod brand;
pub mod cuts;
pub mod lined_up;
pub mod lint;
pub mod qc;
pub mod qc_full;
pub mod text_lint;

pub use qc::{
    check, check_with_catalog, qc_cache_stats, CheckReport, Finding, Rect, Row, RowDef, Severity,
    Summary,
};
pub use qc_full::{check_full, check_full_with, QcLimits, FULL_ROWS};
pub use text_lint::{CAPTION_GAP_FRAMES, READING_SPEED, SHORT_CAPTION_SIXTHS, TITLE_SAFE};
