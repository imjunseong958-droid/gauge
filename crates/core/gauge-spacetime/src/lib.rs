//! Layer P pure 4D spacetime IR.
//!
//! Owns the exact integer `Flicks` clock (`time`), stratified temporal warps
//! (`time_warp`), bounded rolling history (`recent`), and canonical metric Y-up
//! 4D physics / `ControlAnnotation` / `DiracPortDecl` / `MultirateClockStrata`
//! declarations (`physics`).
//!
//! By design this crate has zero dependency on Layer E editorial/NLE types
//! (clips, tracks, sequences, transitions, or LUTs).

pub mod physics;
pub mod recent;
pub mod time;
pub mod time_warp;

pub use physics::{
    evaluate_annotation_at_flicks, minimum_jerk_ease, solve_cubic_bezier_easing,
    AnnotationInterpolation, AnnotationOrigin, AnnotationTable, AnnotationValue,
    BezierAnnotationKey, ColliderDecl, ControlAnnotation, DiracCouplingKind, DiracPortDecl,
    EmitterDecl, EmitterKind, EvaluatedAnnotation, FluidAdvectionDecl, FluidMultiphaseDecl,
    FluidTurbulenceDecl, GeoGraphSpec, LightDecl, LightKind, MediaSourceDecl, MediaSourceKind,
    MpmIntegratorDecl, MpmMaterialDecl, MultirateClockStrata, PhysicsDomainSpec, PhysicsSystem,
    Quat, Se3, SensorDecl, SensorKind, SpatialFrame, ToricFramingDecl, VisualMeshProps,
};
pub use recent::Recent;
pub use time::{
    format_timecode, restate_timecode, Rate, Ratio, Time, TimeError, FLICKS_PER_SECOND, MAX_TIME,
};
pub use time_warp::{Preimage, Stratum, StratumKind, TimeWarp, WarpInterp, WarpKnot};
