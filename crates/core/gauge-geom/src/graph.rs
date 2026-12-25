//! Declarative Houdini-style procedural geometry DAG (`GeoGraphSpec`) shared across `.gauge` IR
//! (`gauge-model`, `gauge-lang`, `gauge-protocol`), live compositing (`gauge-compose`), and world
//! asset evaluation (`gauge-world`).
//!
//! All geometry starts from the 5 canonical atomic topological seeds (`seed_line`, `seed_grid`,
//! `seed_box`, `seed_sphere`, `seed_tube`) and composes pure SOP, Sparse VDB SDF, Skeleton/DQS,
//! and E-Graph-optimized Geometry Wrangle operators into a deterministic DAG.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::geo::{AttrClass, GeoError};
use crate::skel::{IkTarget, Skeleton};
use crate::sop::PromoteMode;

fn default_ones() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

fn default_divs() -> [usize; 3] {
    [1, 1, 1]
}

fn default_true() -> bool {
    true
}

fn default_half_width() -> f64 {
    3.0
}

fn default_interior_group() -> String {
    "inside".to_owned()
}

fn default_wrangle_target() -> String {
    "P".to_owned()
}

fn default_one_f64() -> f64 {
    1.0
}

fn default_grid_div() -> usize {
    4
}

fn default_ico_subdiv() -> usize {
    2
}

fn default_half() -> f64 {
    0.5
}

fn default_tube_cols() -> usize {
    24
}

fn default_one_usize() -> usize {
    1
}

fn default_up_end() -> [f64; 3] {
    [0.0, 1.0, 0.0]
}

fn default_line_pts() -> usize {
    8
}

fn default_fracture_count() -> usize {
    8
}

fn default_promote_mean() -> PromoteMode {
    PromoteMode::Mean
}

fn default_capture_falloff() -> f64 {
    0.15
}

fn default_ik_iters() -> usize {
    40
}

/// Complete declarative SOP / Sparse VDB / Geometry Wrangle directed acyclic graph.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct GeoGraphSpec {
    pub nodes: Vec<GeoNode>,
    /// Terminal node id to return (defaults to the last node when omitted or empty).
    #[serde(default)]
    pub output: String,
}

/// One named node in a [`GeoGraphSpec`].
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct GeoNode {
    pub id: String,
    #[serde(flatten)]
    pub op: GeoOp,
}

/// Boolean operation mode for [`GeoOp::VdbBoolean`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VdbBoolMode {
    Union,
    Subtract,
    Intersect,
}

/// Tagged procedural SOP / VDB / Geometry Wrangle operation over the 5 procedural mesh seeds.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum GeoOp {
    /// Procedural 1D curve seed (`closed` + optional circular `radius` absorbs circle profiles).
    SeedLine {
        #[serde(default)]
        start: [f64; 3],
        #[serde(default = "default_up_end")]
        end: [f64; 3],
        #[serde(default = "default_line_pts")]
        points: usize,
        #[serde(default)]
        closed: bool,
        #[serde(default)]
        radius: Option<f64>,
    },
    /// Atomic 2D planar quad grid on $y = 0$ (`1×1` is a single quad sheet).
    SeedGrid {
        #[serde(default = "default_one_f64")]
        width: f64,
        #[serde(default = "default_one_f64")]
        depth: f64,
        #[serde(default = "default_grid_div")]
        rows: usize,
        #[serde(default = "default_grid_div")]
        cols: usize,
    },
    /// Atomic 3D watertight subdivided quad cuboid.
    SeedBox {
        #[serde(default = "default_ones")]
        size: [f64; 3],
        #[serde(default = "default_divs")]
        divs: [usize; 3],
    },
    /// Atomic 3D isotropic geodesic icosphere ($\chi = 2$).
    SeedSphere {
        #[serde(default = "default_one_f64")]
        radius: f64,
        #[serde(default = "default_ico_subdiv")]
        subdivisions: usize,
    },
    /// Atomic 3D $S^1 \times I$ cylinder / frustum / pipe with watertight caps and UVs.
    SeedTube {
        #[serde(default = "default_half")]
        radius_bottom: f64,
        #[serde(default = "default_half")]
        radius_top: f64,
        #[serde(default = "default_one_f64")]
        height: f64,
        #[serde(default = "default_tube_cols")]
        cols: usize,
        #[serde(default = "default_one_usize")]
        rows: usize,
        #[serde(default = "default_true")]
        capped: bool,
    },
    Merge {
        inputs: Vec<String>,
    },
    Transform {
        input: String,
        #[serde(default)]
        translate: [f64; 3],
        #[serde(default)]
        rotate_deg: [f64; 3],
        #[serde(default = "default_ones")]
        scale: [f64; 3],
    },
    Scatter {
        input: String,
        count: usize,
        #[serde(default)]
        seed: u64,
        #[serde(default)]
        relax_iters: usize,
    },
    CopyToPoints {
        template: String,
        targets: String,
    },
    Extrude {
        input: String,
        distance: f64,
        #[serde(default)]
        inset: f64,
        #[serde(default)]
        group: Option<String>,
    },
    Subdivide {
        input: String,
        #[serde(default = "default_one_usize")]
        levels: usize,
    },
    Sweep {
        backbone: String,
        profile: String,
        #[serde(default)]
        twist_deg: f64,
        #[serde(default = "default_one_f64")]
        scale_start: f64,
        #[serde(default = "default_one_f64")]
        scale_end: f64,
        #[serde(default = "default_true")]
        cap_ends: bool,
    },
    VdbFromGeo {
        input: String,
        voxel_size: f64,
        #[serde(default = "default_half_width")]
        half_width: f64,
    },
    VdbBoolean {
        a: String,
        b: String,
        mode: VdbBoolMode,
        #[serde(default)]
        blend_radius: f64,
    },
    VdbOffset {
        input: String,
        delta: f64,
    },
    VdbSmooth {
        input: String,
        #[serde(default = "default_one_usize")]
        iterations: usize,
        #[serde(default = "default_half")]
        strength: f64,
    },
    VdbToGeo {
        input: String,
    },
    VoronoiFracture {
        input: String,
        #[serde(default)]
        sites: Vec<[f64; 3]>,
        #[serde(default)]
        sites_input: Option<String>,
        #[serde(default = "default_fracture_count")]
        count: usize,
        #[serde(default)]
        seed: u64,
        #[serde(default = "default_interior_group")]
        interior_group: String,
    },
    Wrangle {
        input: String,
        code: String,
        #[serde(default = "default_wrangle_target")]
        target: String,
        #[serde(default)]
        group: Option<String>,
        #[serde(default)]
        time: f32,
        #[serde(default)]
        u: f32,
        #[serde(default)]
        params: [f32; 8],
        #[serde(default = "default_true")]
        recompute_normals: bool,
    },
    DecSmooth {
        input: String,
        dt: f64,
        #[serde(default = "default_one_usize")]
        steps: usize,
    },
    ComputeNormals {
        input: String,
    },
    ComputeCurvature {
        input: String,
    },
    AttribPromote {
        input: String,
        name: String,
        from: AttrClass,
        to: AttrClass,
        #[serde(default = "default_promote_mean")]
        mode: PromoteMode,
    },
    GroupByBounds {
        input: String,
        group: String,
        min: [f64; 3],
        max: [f64; 3],
    },
    DeleteByGroup {
        input: String,
        group: String,
        #[serde(default)]
        invert: bool,
    },
    BoneCaptureProximity {
        input: String,
        skeleton: Skeleton,
        #[serde(default = "default_capture_falloff")]
        falloff: f64,
    },
    BoneDeformDqs {
        input: String,
        skeleton: Skeleton,
        #[serde(default)]
        q: Vec<f64>,
        #[serde(default)]
        ik_targets: Vec<IkTarget>,
        #[serde(default = "default_ik_iters")]
        ik_iters: usize,
    },
    LoadUrdf {
        urdf_xml: String,
        #[serde(default)]
        q: Vec<f64>,
    },
}

impl GeoOp {
    /// Node ids directly referenced as inputs by this operation.
    pub fn input_ids(&self) -> Vec<&str> {
        match self {
            Self::SeedLine { .. }
            | Self::SeedGrid { .. }
            | Self::SeedBox { .. }
            | Self::SeedSphere { .. }
            | Self::SeedTube { .. }
            | Self::LoadUrdf { .. } => Vec::new(),
            Self::Merge { inputs } => inputs.iter().map(String::as_str).collect(),
            Self::Transform { input, .. }
            | Self::Scatter { input, .. }
            | Self::Extrude { input, .. }
            | Self::Subdivide { input, .. }
            | Self::VdbFromGeo { input, .. }
            | Self::VdbOffset { input, .. }
            | Self::VdbSmooth { input, .. }
            | Self::VdbToGeo { input }
            | Self::Wrangle { input, .. }
            | Self::DecSmooth { input, .. }
            | Self::ComputeNormals { input }
            | Self::ComputeCurvature { input }
            | Self::AttribPromote { input, .. }
            | Self::GroupByBounds { input, .. }
            | Self::DeleteByGroup { input, .. }
            | Self::BoneCaptureProximity { input, .. }
            | Self::BoneDeformDqs { input, .. } => vec![input.as_str()],
            Self::CopyToPoints { template, targets } => vec![template.as_str(), targets.as_str()],
            Self::Sweep {
                backbone, profile, ..
            } => vec![backbone.as_str(), profile.as_str()],
            Self::VdbBoolean { a, b, .. } => vec![a.as_str(), b.as_str()],
            Self::VoronoiFracture {
                input, sites_input, ..
            } => {
                let mut out = vec![input.as_str()];
                if let Some(s) = sites_input {
                    out.push(s.as_str());
                }
                out
            }
        }
    }
}

impl GeoGraphSpec {
    /// Parse a JSON-encoded [`GeoGraphSpec`] (as carried by `gen=mesh@1 geo="..."`).
    pub fn parse_json(text: &str) -> Result<Self, GeoError> {
        serde_json::from_str::<Self>(text).map_err(|err| GeoError::InvalidParameter {
            op: "geo_graph",
            reason: format!("invalid GeoGraph JSON: {err}"),
        })
    }

    /// Validate DAG structure: non-empty nodes, unique non-empty ids, topological input order,
    /// and valid output node id.
    pub fn validate(&self) -> Result<(), GeoError> {
        if self.nodes.is_empty() {
            return Err(GeoError::InvalidParameter {
                op: "geo_graph",
                reason: "geo graph has no nodes".to_owned(),
            });
        }
        let mut seen: HashSet<&str> = HashSet::with_capacity(self.nodes.len());
        for node in &self.nodes {
            if node.id.trim().is_empty() {
                return Err(GeoError::InvalidParameter {
                    op: "geo_graph",
                    reason: "geo node id must not be empty".to_owned(),
                });
            }
            if !seen.insert(node.id.as_str()) {
                return Err(GeoError::InvalidParameter {
                    op: "geo_graph",
                    reason: format!("duplicate geo node id `{}`", node.id),
                });
            }
            for dep in node.op.input_ids() {
                if !seen.contains(dep) || dep == node.id.as_str() {
                    return Err(GeoError::InvalidParameter {
                        op: "geo_graph",
                        reason: format!(
                            "geo node `{}` references missing or non-topological input `{dep}`",
                            node.id
                        ),
                    });
                }
            }
        }
        if !self.output.is_empty() && !seen.contains(self.output.as_str()) {
            return Err(GeoError::InvalidParameter {
                op: "geo_graph",
                reason: format!("geo graph output `{}` does not name a node", self.output),
            });
        }
        Ok(())
    }

    /// Whether any node in this graph contains a Wrangle shader that can depend on clip time `t`,
    /// normalized progress `u`, or animated `p0..p7` parameters.
    pub fn is_time_dependent(&self) -> bool {
        self.nodes.iter().any(|node| match &node.op {
            GeoOp::Wrangle { code, .. } => {
                // Any wrangle may read `t`, `u`, `p0..p7`, or `c0`/`c1` injected from the clip.
                !code.trim().is_empty()
            }
            _ => false,
        })
    }

    /// Canonical structural 64-bit FNV-1a content digest insensitive to JSON whitespace or key order.
    pub fn canonical_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        // Serialize to serde_json::Value and walk keys in canonical BTreeMap order so whitespace
        // and field order never perturb the Merkle digest.
        fn hash_json(h: &mut u64, val: &serde_json::Value) {
            match val {
                serde_json::Value::Null => mix(h, &[0]),
                serde_json::Value::Bool(b) => mix(h, &[1, u8::from(*b)]),
                serde_json::Value::Number(n) => {
                    mix(h, &[2]);
                    if let Some(f) = n.as_f64() {
                        let bits = if f == 0.0 {
                            0.0f64.to_bits()
                        } else {
                            f.to_bits()
                        };
                        mix(h, &bits.to_le_bytes());
                    } else {
                        mix(h, n.to_string().as_bytes());
                    }
                }
                serde_json::Value::String(s) => {
                    mix(h, &[3]);
                    mix(h, &(s.len() as u64).to_le_bytes());
                    mix(h, s.as_bytes());
                }
                serde_json::Value::Array(arr) => {
                    mix(h, &[4]);
                    mix(h, &(arr.len() as u64).to_le_bytes());
                    for item in arr {
                        hash_json(h, item);
                    }
                }
                serde_json::Value::Object(map) => {
                    mix(h, &[5]);
                    let ordered: BTreeMap<&str, &serde_json::Value> =
                        map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                    mix(h, &(ordered.len() as u64).to_le_bytes());
                    for (k, v) in ordered {
                        mix(h, &(k.len() as u64).to_le_bytes());
                        mix(h, k.as_bytes());
                        hash_json(h, v);
                    }
                }
            }
        }
        if let Ok(val) = serde_json::to_value(self) {
            hash_json(&mut h, &val);
        }
        h
    }
}
