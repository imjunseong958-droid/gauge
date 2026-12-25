//! Picture foreground/resize/crop helpers (`gauge picture`), the procedural glTF scene builder
//! (`gauge scene`), and deterministic multi-frame camera projection onto authored meshes
//! (`gauge scene`, `op: "project"`). Pure Rust with zero FFmpeg or GPU dependencies.

pub mod backend;
pub mod env;
pub mod geo_graph;
pub mod inverse_design;
pub mod picture;
pub mod projection;
mod resample;
pub mod scene_glb;
pub mod sensors_foley;
pub mod sim_graph;
mod transport;
pub mod volume;

pub use transport::{
    DirectLightEnv, GiSceneRef, Lobe, SceneLighting, SceneTransportInput, SceneTransportOutput,
    SplitRadianceCascades3D, SurfaceMaterial, TransportConfig,
};
