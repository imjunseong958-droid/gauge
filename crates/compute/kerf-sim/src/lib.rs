//! Deterministic world simulation engine for Industrial Kerf.
//!
//! Combines:
//! - [`world`]: 3D rigid bodies on $SE(3)$ ([`kerf_geom::lie::Se3`]), colliders, XPBD variational
//!   constraints, and physics-driven particle fields.
//! - [`solver`]: `flicks`-quantized fixed-step Symplectic + XPBD solver with decoupled
//!   $SO(3) \times \mathbb{R}^3$ center-of-mass sub-step interpolation.
//! - [`cache`]: [`WorldTimeline`] temporal checkpoint cache with causal invalidation, guaranteeing
//!   bit-identical random-access seeking vs sequential stepping.
//! - [`director`]: inverse goal-constraint shooting solver (exact 1-pass `Jet64<3>` AD) and
//!   smooth $SE(3)$ tracking-camera planner for agent-directed scenes.
//! - [`accel`]: incremental-potential formulation bridging `WorldSpec` to pluggable
//!   [`accel::PhysicsOptimizer`] solvers (including guarded accelerated minimizers).
//! - [`surface`]: Discrete Exterior Calculus (DEC) variational soft-surface stretch/bi-Laplacian
//!   bending and implicit heat-flow smoothing built on [`kerf_geom::dec::CotangentOperator`].
//! - `obstacle`: one-way contact of a soft surface with rigid shapes ([`SurfaceObstacle`]), a
//!   position projection after each surface tick.

pub mod accel;
pub mod acoustics;
pub mod arena;
pub mod articulation;
pub mod avoid;
pub mod cache;
mod corot;
pub mod coupling;
mod diff_rollout;
pub mod director;
pub mod fluid;
pub mod fracture;
pub mod ipc;
pub mod mpm;
mod obstacle;
pub mod port_hamiltonian;
pub mod rod;
pub mod sensors;
pub mod solver;
pub mod stl;
pub mod surface;
mod tet;
pub mod world;

pub use accel::{
    admittance_to_scattering, allocate_deflation_ranks, allocate_deflation_ranks_with_eta,
    apply_spd_guarded, cayley_admittance_block_2port, cayley_admittance_to_redheffer,
    default_physics_optimizer, load_physics_accelerator_override, physics_accelerator,
    physics_accelerator_digest, physics_accelerator_manifest, power_wave_exchange,
    power_waves_to_effort_flow, redheffer_slab_2port, redheffer_star_merge_2port,
    redheffer_star_product, redheffer_to_cayley_admittance, register_physics_accelerator,
    register_physics_accelerator_loader, rigid_body_nullspace_3dof, rigid_body_nullspace_6dof,
    scattering_to_admittance, should_grow_rank_from_ritz, solve_csr_pcg, solve_fgmres_dsa,
    solve_implicit_adjoint, solve_implicit_adjoint_preconditioned, solve_mesh_sss,
    solve_multiroom_acoustic_diffusion, solve_multiroom_acoustic_laplace_decay,
    solve_preconditioned_minres, solve_radiative_adjoint_ift, solve_scene_transfer,
    solve_spd_scalar_pcg, solve_tet_sss, solve_volumetric_rc_dsa,
    solve_volumetric_rc_dsa_adjoint_ift, solve_volumetric_rc_dsa_clumped,
    solve_volumetric_rc_dsa_grid, solve_volumetric_rc_redheffer_single_shot, spectral_diversity_1d,
    verify_metriplectic_closure_passivity, AcousticDiffusionConfig, AcousticDiffusionResult,
    AcousticLaplaceDecayConfig, AcousticLaplaceDecayResult, AcousticRoomGrid, AdjointConfig,
    AdjointSolution, AmortizedDeflationCache, AxiomMask, BnnDeflatedOperator,
    BnnSaddlePreconditioner, CayleyDiracPort, ClosureMetrics, CoupledRoomModel, CouplingHyperedge,
    DeflationBasis, DimensionlessOperatorSpec, DomainSpectralSignature, DsaPrecondMode,
    EtgIslandPartitioner, EtgPartitionPlan, FgmresDsaResult, GeometricFilter, GraphTopologyOwned,
    GraphTopologyRef, LbfgsPhysicsOptimizer, LinearGridPreconditioner, LinearGridSpec,
    MeshSssConfig, MeshSssResult, MinresConfig, MinresSolution, MoriZwanzigClosureReport,
    NoopGeometricFilter, OptimizeConfig, OptimizeOutcome, OwnedBnnDeflatedOperator,
    PhysicsAccelerator, PhysicsAcceleratorLoader, PhysicsCouplingKind, PhysicsEdge, PhysicsGraph,
    PhysicsNodeKind, PhysicsOptimizer, PortScatteringMatrix, PreconditionedVariationalDriver,
    RadiativeAdjointResult, SaddlePreconditioner, ScalarPcgResult, ScalarSpdPreconditioner,
    SceneTransferSolver, SimSolveError, SimSolveResult, SlotTelemetry, SlotTelemetrySnapshot,
    SolveContext, SolverBackendKind, SolverDescriptor, SolverManifest, SparseSpdScalarSystem,
    SpdOperator, SpectralIsland, SubgridClosureReport, SubgridClosureState, VariationalDriverMode,
    VariationalEnergy, VariationalState, VolumetricRcAdjointResult, VolumetricRcDsaConfig,
    VolumetricRcDsaResult, ZeroModelAccelerator,
};
pub use acoustics::{
    clamp_spurious_port_waves, clamp_spurious_port_waves_with_temp,
    compile_3d_cavity_modes_with_medium, ClockStratum, CoupledAcousticCavity,
    FlicksMultirateScheduler, PassivityClampReport, StratumClock, StratumEvent, StratumTickCounts,
};
pub use arena::{
    ArenaDispatchSummary, ArenaEventKind, ArenaHeader, ArenaImpulseEvent, ArenaSolverDomain,
    BodyKind, BodySoA, EventAndObsOut, GeodeNodeRole, GridBrickPool, NodeKind, NodeSoA, SceneGeo,
    WorldArena, WorldArenaActiveGeodeMap, WORLD_ARENA_BUFFER_COUNT,
};
pub use articulation::{
    hydroelastic_normal_force, hydroelastic_sphere_plane, hydroelastic_sphere_sphere,
    ArticulationConfig, ArticulationContactPatch, ArticulationState, HillMuscleSpec,
    HydroelasticParams, HydroelasticPatch, JointActuator, LoopClosureConstraint,
    LoopConstraintKind, SpatialMat, SpatialVec, TendonSpec, TendonWaypoint,
};
pub use avoid::{solve_cbf_avoidance, ActorTrack, AvoidanceResult, CbfConfig};
pub use cache::{
    CoupledSurfaceChannel, MultiphysicsTimeline, SurfaceContactMode, SurfaceFrameTransform,
    SurfaceStepDrive, SurfaceTimeline, SurfaceVbdHook, WorldTimeline,
};
pub use coupling::{
    couple_cloth_with_solids, couple_rod_with_solids, step_rigid_bodies_xpbd,
    step_rigid_bodies_xpbd_with_materials, AcousticCavityStepMetrics, CoupledClothDomain,
    CoupledFluidDomain, CoupledMultiphysicsWorld, CouplingStepReport, DiracDomainRef, DynamicSolid,
    NamedDomain, ResolvedDiracPort, SolidGeometry, SolidOwner, SolidReaction, SolidSample,
};
pub use diff_rollout::{
    apply_saltation_adjoint, apply_saltation_forward, backprop_surface_rollout,
    backprop_tet_rollout, diff_articulation_torque_rollout, nilsas_block_deflated_adjoint,
    rollout_and_backprop_contact_amortized, rollout_and_backprop_generic_amortized,
    rollout_surface_checkpointed, rollout_tet_checkpointed, select_lyapunov_adjoint_regime,
    solve_block_spd_amortized, ArticulationAdjointResult, ContactRolloutAdjointConfig,
    ContactRolloutStep, ContactRolloutSystem, FiniteHorizonContactAdjointResult,
    GenericRolloutAdjoint, LyapunovAdjointRegime, NilsasAdjointResult, NilsasConfig,
    NilsasStepOperator, SaltationEvent, StepStateLossGrads, SurfaceRolloutAdjoint,
    SurfaceRolloutTrajectory, TetRolloutAdjoint, TetRolloutTrajectory,
};
pub use director::{plan_tracking_camera, solve_launch_velocity, LaunchSolution, TrajectoryGoal};
pub use fluid::{
    apply_subgrid_closure_mac_velocities, AdvectionScheme, CoarseBrickPreconditioner, FluidConfig,
    FluidEmitter, FluidGrid, FluidStabilityMetrics, FluidStepStats, MgVcyclePreconditioner,
    MgpcgWorkspace, MultiphaseConfig, MultiphaseState, SparseVolumeGrid, TurbulenceModel,
    WavePacketSgsConfig, EMPTY_BLOCK, VOLUME_BLOCK_DIM, VOLUME_BLOCK_VOXELS,
};
pub use fracture::{
    broadphase_aabb_pairs, compute_convex_aabb, gjk_epa_convex, polyhedral_mass_properties,
    BreakEvent, ConvexContact, FracturePiece, FracturePlane, FracturePrecondBuilder,
    FractureSimConfig, FractureWorld, GlueBond, PolyhedralInertia, StructuralEquilibriumReport,
};
pub use ipc::{
    build_surface_ipc_driver, build_surface_ipc_driver_with_accelerator, build_surface_ipc_problem,
    ccd_edge_edge_ca, ccd_point_plane, ccd_point_sphere, ccd_point_triangle_ca,
    closest_point_on_triangle, closest_points_segment_segment, ipc_barrier, ipc_friction_mollifier,
    solve_variable_metric_pdhg_friction, step_surface_ipc, IpcConfig, IpcObstacle,
    IpcSurfaceEnergy, PdhgFrictionConfig, PdhgFrictionOutcome, PlanarDatConfig, PlanarDatFilter,
    PlanarDatReport,
};
pub use mpm::{MpmConfig, MpmIntegrator, MpmMaterial, MpmParticle, MpmSolver, MpmStepStats};
pub use obstacle::SurfaceObstacle;
pub use port_hamiltonian::{
    run_coupled_chip_pde, AmortizedSolveCtx, AtomCochainField, AtomDiracPort, AtomPortLaw,
    AtomPortLawKind, AtomStorage, AtomWaveLine, ChipMultiphysicsReport, ChipStepMetrics,
    CochainFieldConfig, CochainFieldSolver, ContactAlSsnConfig, ContactAlSsnSolution,
    CoupledPhsWorld, CouplingPort, EnergyBalanceReport, EnergyEntropyAudit, GenericLinearProblem,
    HodgeAuxPreconditioner, MatrixFreeContactAlSsn, MonolithicFsiReport, MultirateClock,
    MultirateDiracPort, MultirateEnergyAudit, PhsRigidBody, PortEndpoint, PortImpedance,
};
pub use rod::{CosseratRod, CosseratRodConfig};
pub use sensors::{
    sample_force_torque, sample_tactile_array, sample_tactile_from_patches, scan_lidar,
    solve_physics_woodbury, ForceTorqueReading, ForceTorqueSpec, GridDownsampleOperator,
    ImuReading, ImuSpec, ImuState, LidarPoint, LidarScan, LidarSpec, ObservationModality,
    ObservationOperator, PhysicsWoodburyConfig, PhysicsWoodburyResult, PointProbeOperator,
    TactileArrayReading, TactileArraySpec,
};
pub use solver::{interpolate_state, rollout_position_and_jacobian_v0, step_world};
pub use stl::{
    evaluate_stl, smooth_max, smooth_min, solve_stl_velocity, StlEvaluation, StlFormula,
    StlPredicate, StlSolution, StlSolveConfig,
};
pub use surface::{
    build_surface_variational_problem, smooth_surface_heat, solve_surface_step_pcg,
    solve_surface_vbd, step_surface_variational, SurfaceElasticModel, SurfaceMeshSpec,
    SurfaceModalBasis, SurfacePin, SurfaceState, SurfaceVariationalEnergy, VbdConfig,
    VertexColoring, DEFAULT_COROTATIONAL_ITERATIONS, MIN_SURFACE_COMPLIANCE,
};
pub use tet::{
    couple_tet_with_solids, step_tet_fem, step_tet_fem_with_accelerator, TetMeshSpec, TetState,
    TetVariationalEnergy,
};
pub use world::{
    Collider, Constraint, ParticleFieldSpec, RigidBody, SimParticle, TriangleMeshCollider,
    WorldSpec, WorldState, DEFAULT_STEP_FLICKS, MAX_SIM_PARTICLES,
};
