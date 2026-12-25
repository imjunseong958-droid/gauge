//! Declarative serde-serializable ZeroModel Real2Sim specification ([`Real2SimSpec`]) and
//! unified runner ([`run_real2sim_spec`]) shared by `SimEnv`, `gauge scene` (`op: "real2sim"`),
//! `gauge worker` (`env.real2sim`), and `gpy`.

use gauge_geom::dec::{CellComplex, HodgeStar};
use serde::{Deserialize, Serialize};

use super::operators::{
    GridDownsampleOperator, ObservationModality, ObservationOperator, PointProbeOperator,
    TactileShearOperator,
};
use super::real2sim::{
    solve_physics_woodbury, PhysicsWoodburyConfig, PhysicsWoodburyResult, Real2SimPrior,
};
use super::real2sim_mf::{
    invert_edge_conductivity, MaterialInversionConfig, MaterialInversionResult,
};
use crate::accel::{
    AmortizedDeflationCache, AxiomMask, PhysicsAccelerator, SimSolveError, SimSolveResult,
};
use crate::port_hamiltonian::{AmortizedSolveCtx, GenericLinearProblem};

/// Scalar or per-DOF field specification in [`Real2SimSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ScalarOrField {
    Scalar(f64),
    Field(Vec<f64>),
}

impl ScalarOrField {
    fn expand(&self, len: usize, fallback: f64) -> Vec<f64> {
        match self {
            Self::Scalar(v) => vec![*v; len],
            Self::Field(a) if a.len() == len => a.clone(),
            Self::Field(_) => vec![fallback; len],
        }
    }
}

/// Declarative ZeroModel Real2Sim inverse request (`mode: "source" | "conductivity"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Real2SimSpec {
    /// `"source"` (default) or `"conductivity"`.
    #[serde(default = "default_mode")]
    pub mode: String,
    /// Structured grid dimensions `[nx, ny]` (2D) or `[nx, ny, nz]` (3D).
    #[serde(default)]
    pub grid: Vec<usize>,
    #[serde(default = "default_one")]
    pub dx: f64,
    #[serde(default)]
    pub conductivity: Option<ScalarOrField>,
    #[serde(default)]
    pub robin_h: Option<ScalarOrField>,
    #[serde(default)]
    pub t_ambient: f64,
    /// `"grid_downsample"` (default 2D), `"point_probe"`, or `"tactile_shear"`.
    #[serde(default = "default_sensor")]
    pub sensor: String,
    #[serde(default = "default_stride")]
    pub stride: usize,
    #[serde(default)]
    pub psf_sigma: f64,
    #[serde(default = "default_stride")]
    pub psf_radius: usize,
    #[serde(default)]
    pub indices: Option<Vec<usize>>,
    #[serde(default)]
    pub coords_yx: Option<Vec<[f64; 2]>>,
    pub y_obs: Vec<f64>,
    #[serde(default)]
    pub f_nom: Option<Vec<f64>>,
    #[serde(default)]
    pub u_nom: Option<Vec<f64>>,
    /// `"isotropic"` (default), `"diagonal"`, `"spde_matern"`, or `"irls_sparse"`.
    #[serde(default = "default_prior")]
    pub prior: String,
    #[serde(default)]
    pub prior_var: Option<ScalarOrField>,
    #[serde(default = "default_sigma_obs")]
    pub sigma_obs: f64,
    #[serde(default = "default_sigma_q")]
    pub sigma_q: f64,
    #[serde(default = "default_corr_length")]
    pub corr_length: f64,
    #[serde(default = "default_stride")]
    pub power: usize,
    #[serde(default = "default_irls_iters")]
    pub irls_iters: usize,
    #[serde(default = "default_irls_eps")]
    pub irls_eps: f64,
    #[serde(default = "default_passivity_lower")]
    pub passivity_lower: Option<f64>,
    #[serde(default)]
    pub passivity_upper: Option<f64>,
    #[serde(default = "default_as_iters")]
    pub max_active_set_iters: usize,
    #[serde(default = "default_direct_max")]
    pub direct_schur_max_dim: usize,
    #[serde(default)]
    pub k_init: Option<ScalarOrField>,
    #[serde(default = "default_mat_bounds")]
    pub bounds: (f64, f64),
    #[serde(default = "default_sigma_log")]
    pub sigma_log_prior: f64,
    #[serde(default = "default_irls_iters")]
    pub gn_steps: usize,
    #[serde(default = "default_damping")]
    pub damping: f64,
}

fn default_mode() -> String {
    "source".to_owned()
}
fn default_sensor() -> String {
    "grid_downsample".to_owned()
}
fn default_prior() -> String {
    "isotropic".to_owned()
}
fn default_one() -> f64 {
    1.0
}
fn default_stride() -> usize {
    1
}
fn default_sigma_obs() -> f64 {
    0.08
}
fn default_sigma_q() -> f64 {
    2.0
}
fn default_corr_length() -> f64 {
    1.5
}
fn default_irls_iters() -> usize {
    3
}
fn default_irls_eps() -> f64 {
    0.02
}
fn default_passivity_lower() -> Option<f64> {
    Some(0.0)
}
fn default_as_iters() -> usize {
    8
}
fn default_direct_max() -> usize {
    1024
}
fn default_mat_bounds() -> (f64, f64) {
    (1e-3, 1e6)
}
fn default_sigma_log() -> f64 {
    0.75
}
fn default_damping() -> f64 {
    0.8
}

/// Tagged Real2Sim output returned by [`run_real2sim_spec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Real2SimOutput {
    Source(PhysicsWoodburyResult),
    Conductivity(MaterialInversionResult),
}

fn build_obs_op(
    spec: &Real2SimSpec,
    n: usize,
    dx: f64,
) -> SimSolveResult<Box<dyn ObservationOperator>> {
    match spec.sensor.as_str() {
        "point_probe" => {
            if let Some(ref coords) = spec.coords_yx {
                if spec.grid.len() < 2 {
                    return Err(SimSolveError::InvalidInput(
                        "point_probe coords_yx requires 2D grid".to_owned(),
                    ));
                }
                Ok(Box::new(
                    PointProbeOperator::from_grid_coords(
                        spec.grid[0],
                        spec.grid[1],
                        coords,
                        ObservationModality::TactileArray,
                    )?
                    .with_sigma_obs(spec.sigma_obs),
                ))
            } else {
                let idxs = spec.indices.clone().unwrap_or_else(|| (0..n).collect());
                Ok(Box::new(
                    PointProbeOperator::from_indices(n, idxs, ObservationModality::TactileArray)
                        .with_sigma_obs(spec.sigma_obs),
                ))
            }
        }
        "tactile_shear" if spec.grid.len() == 2 => Ok(Box::new(
            TactileShearOperator::from_grid_blocks(
                spec.grid[0],
                spec.grid[1],
                spec.stride.max(1),
                spec.stride.max(1),
                dx,
            )?
            .with_sigma_obs(spec.sigma_obs),
        )),
        _ if spec.grid.len() == 2 => Ok(Box::new(
            GridDownsampleOperator::new(
                spec.grid[0],
                spec.grid[1],
                spec.stride.max(1),
                ObservationModality::IrThermography,
            )
            .with_psf(spec.psf_sigma, spec.psf_radius)
            .with_sigma_obs(spec.sigma_obs),
        )),
        _ => Ok(Box::new(
            PointProbeOperator::from_indices(
                n,
                (0..n).collect(),
                ObservationModality::IrThermography,
            )
            .with_sigma_obs(spec.sigma_obs),
        )),
    }
}

/// Execute a declarative [`Real2SimSpec`] reusing `accel` and `cache` (`GEODE 0006` deflation).
pub fn run_real2sim_spec(
    spec: &Real2SimSpec,
    accel: &dyn PhysicsAccelerator,
    cache: &mut AmortizedDeflationCache,
) -> SimSolveResult<Real2SimOutput> {
    let dx = spec.dx.max(1e-6);
    let complex = match spec.grid.as_slice() {
        [nx, ny] => CellComplex::from_grid_2d(*nx, *ny, dx, dx),
        [nx, ny, nz] => CellComplex::from_grid_3d(*nx, *ny, *nz, dx, dx, dx),
        _ => {
            return Err(SimSolveError::InvalidInput(
                "real2sim `grid` must have 2 or 3 dims".to_owned(),
            ))
        }
    }
    .map_err(|e| SimSolveError::Backend(e.to_string()))?;

    let (n, n1) = (complex.n0, complex.n1);
    let base_hs = HodgeStar::unit(&complex);
    let robin_h = spec
        .robin_h
        .as_ref()
        .map_or_else(|| vec![0.08; n], |v| v.expand(n, 0.08));
    let obs_op = build_obs_op(spec, n, dx)?;
    let f_nom = match &spec.f_nom {
        Some(f) if f.len() == n => f.clone(),
        _ => robin_h.iter().map(|&h| h * spec.t_ambient).collect(),
    };
    let v_null = vec![vec![1.0; n]];

    if spec.mode == "conductivity" {
        let k_init = spec
            .k_init
            .as_ref()
            .map_or_else(|| vec![1.0; n1], |v| v.expand(n1, 1.0));
        let cfg = MaterialInversionConfig {
            bounds: spec.bounds,
            sigma_log_prior: spec.sigma_log_prior,
            sigma_obs: spec.sigma_obs,
            gn_steps: spec.gn_steps,
            damping: spec.damping,
            ..MaterialInversionConfig::default()
        };
        let mut ctx = AmortizedSolveCtx {
            accel,
            cache,
            v_null: &v_null,
            local_precond: None,
            tol: cfg.pde_tol,
            max_iters: cfg.pde_max_iters,
        };
        let res = invert_edge_conductivity(
            &complex,
            &base_hs,
            &robin_h,
            obs_op.as_ref(),
            (&f_nom, &spec.y_obs, &k_init),
            &mut ctx,
            cfg,
        )?;
        return Ok(Real2SimOutput::Conductivity(res));
    }

    let k_edge: Vec<f64> = match &spec.conductivity {
        Some(ScalarOrField::Field(a)) if a.len() == n1 => a.iter().map(|v| v.max(1e-12)).collect(),
        Some(ScalarOrField::Field(a)) if a.len() == n => {
            let kn: Vec<f64> = a.iter().map(|v| v.max(1e-12)).collect();
            complex
                .edge_nodes
                .iter()
                .map(|&[u, v]| {
                    let (ku, kv) = (kn[u as usize], kn[v as usize]);
                    2.0 * ku * kv / (ku + kv)
                })
                .collect()
        }
        Some(ScalarOrField::Scalar(s)) => vec![s.max(1e-12); n1],
        _ => vec![1.0; n1],
    };
    let scaled = base_hs
        .with_scaled_star1(&k_edge)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let k_mat = complex
        .assemble_laplacian_0(&scaled.star1, Some(&robin_h))
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let pde = GenericLinearProblem {
        k_mat,
        free_mask: vec![true; n],
        node_pos: complex
            .node_pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect(),
        cochain_grade: 0,
        axiom_mask: AxiomMask::DIFFUSION,
    };
    let mut ctx = AmortizedSolveCtx {
        accel,
        cache,
        v_null: &v_null,
        local_precond: None,
        tol: 1e-13,
        max_iters: 1200,
    };
    let u_nom = match &spec.u_nom {
        Some(u) if u.len() == n => u.clone(),
        _ => {
            let mut u0 = vec![0.0; n];
            let (_, _) = pde.solve_amortized(&f_nom, &mut u0, &mut ctx)?;
            u0
        }
    };
    let prior = match spec.prior.as_str() {
        "spde_matern" => Real2SimPrior::spde_matern(&complex, spec.corr_length, spec.power)?,
        "irls_sparse" => Real2SimPrior::IrlsSparse {
            iters: spec.irls_iters,
            eps: spec.irls_eps,
        },
        "diagonal" => Real2SimPrior::Diagonal(
            spec.prior_var
                .as_ref()
                .map_or_else(|| vec![spec.sigma_q.powi(2); n], |v| v.expand(n, 4.0)),
        ),
        _ => Real2SimPrior::Isotropic,
    };
    let cfg = PhysicsWoodburyConfig {
        sigma_obs: spec.sigma_obs,
        sigma_q: spec.sigma_q,
        prior,
        passivity_lower: spec.passivity_lower,
        passivity_upper: spec.passivity_upper,
        max_active_set_iters: spec.max_active_set_iters,
        direct_schur_max_dim: spec.direct_schur_max_dim,
        ..PhysicsWoodburyConfig::default()
    };
    let res = solve_physics_woodbury(
        &pde,
        (&f_nom, &u_nom),
        obs_op.as_ref(),
        &spec.y_obs,
        None,
        &mut ctx,
        cfg,
    )?;
    Ok(Real2SimOutput::Source(res))
}

/// Run a [`Real2SimSpec`] directly against a live [`crate::port_hamiltonian::CochainFieldSolver`],
/// inheriting omitted mesh/material/state fields from `chip` and optionally writing back the
/// solved posterior (`apply`).
pub fn run_real2sim_on_chip_domain(
    chip: &mut crate::port_hamiltonian::CochainFieldSolver,
    mut spec: Real2SimSpec,
    apply: bool,
    inherit_dx: bool,
    inherit_t_ambient: bool,
    accel: &dyn PhysicsAccelerator,
    cache: &mut AmortizedDeflationCache,
) -> SimSolveResult<Real2SimOutput> {
    if spec.grid.is_empty() {
        let [nx, ny, nz] = chip.config.dims;
        spec.grid = if nz >= 2 {
            vec![nx, ny, nz]
        } else {
            vec![nx, ny]
        };
    }
    if inherit_dx {
        spec.dx = chip.config.voxel_size;
    }
    if inherit_t_ambient {
        spec.t_ambient = chip.config.ambient_temp_k;
    }
    if spec.conductivity.is_none() {
        spec.conductivity = Some(ScalarOrField::Field(chip.thermal_conductivity_edges()));
    }
    if spec.k_init.is_none() {
        spec.k_init = Some(ScalarOrField::Field(chip.thermal_conductivity_edges()));
    }
    if spec.robin_h.is_none() {
        spec.robin_h = Some(ScalarOrField::Field(chip.robin_h_nodal().to_vec()));
    }
    if spec.u_nom.is_none() {
        spec.u_nom = Some(chip.temperature_field().to_vec());
    }
    let out = run_real2sim_spec(&spec, accel, cache)?;
    if apply {
        match &out {
            Real2SimOutput::Source(res) => {
                chip.apply_real2sim_source_posterior(&res.u_posterior, &res.q_posterior);
            }
            Real2SimOutput::Conductivity(res) => {
                chip.apply_real2sim_conductivity_posterior(&res.theta_posterior, &res.u_posterior);
            }
        }
    }
    Ok(out)
}
