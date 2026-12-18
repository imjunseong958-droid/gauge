//! Temporal checkpoint caches ([`WorldTimeline`], [`SurfaceTimeline`]) enabling bit-identical
//! random-access scrubbing and causal edit invalidation over stateful physics simulations.

use crate::ipc::{step_surface_ipc, IpcConfig, IpcObstacle};
use crate::obstacle::{project_obstacles, SurfaceObstacle};
use crate::solver::{interpolate_state, step_world};
use crate::surface::{
    solve_surface_step_pcg, solve_surface_vbd, SurfaceMeshSpec, SurfaceState, VbdConfig,
};
use crate::world::{Collider, WorldSpec, WorldState};
use kerf_model::Recent;
use kerf_model::{Time, TimeWarp};
use kerf_oracle::{OptimizeConfig, OracleContext, OracleError, OracleResult};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

/// Deterministic random-access timeline over a [`WorldSpec`] backed by periodic state checkpoints.
///
/// Seeking to any [`Time`] finds the nearest cached checkpoint at or before the quantized tick,
/// replays deterministically from there, and performs exact $SE(3)$ geodesic interpolation when
/// `time` lies strictly between ticks.
pub struct WorldTimeline {
    spec: WorldSpec,
    checkpoint_stride: u64,
    max_checkpoints: usize,
    checkpoints: BTreeMap<u64, WorldState>,
    order: VecDeque<u64>,
    replay_steps: u64,
    /// Solver-emitted contact/friction impulses keyed by discrete tick (`1..=max_recorded_step`).
    impulse_log: BTreeMap<u64, Vec<crate::arena::ArenaImpulseEvent>>,
    /// Highest consecutive tick whose solver impulses have been recorded since tick 0.
    recorded_impulse_step: u64,
}

impl WorldTimeline {
    /// Create a timeline with the given checkpoint stride (in ticks) and maximum retained
    /// checkpoints (step 0 is always retained).
    pub fn new(spec: WorldSpec, checkpoint_stride: u64, max_checkpoints: usize) -> Self {
        let mut checkpoints = BTreeMap::new();
        checkpoints.insert(0, spec.initial_state());
        Self {
            spec,
            checkpoint_stride: checkpoint_stride.max(1),
            max_checkpoints: max_checkpoints.max(2),
            checkpoints,
            order: VecDeque::new(),
            replay_steps: 0,
            impulse_log: BTreeMap::new(),
            recorded_impulse_step: 0,
        }
    }

    pub fn spec(&self) -> &WorldSpec {
        &self.spec
    }

    pub fn cached_checkpoints(&self) -> usize {
        self.checkpoints.len()
    }

    /// Total fixed simulation ticks stepped so far (for diagnostics and cache-hit assertions).
    pub fn replay_steps(&self) -> u64 {
        self.replay_steps
    }

    /// Discard all checkpoints causally affected by an edit at `edit_time`, keeping everything
    /// strictly before `edit_time` intact.
    pub fn invalidate_from(&mut self, edit_time: Time) {
        let step_flicks = self.spec.step_flicks.max(1);
        let from_step = (edit_time.flicks().max(0) / step_flicks) as u64;
        if from_step == 0 {
            self.checkpoints.clear();
            self.order.clear();
            self.checkpoints.insert(0, self.spec.initial_state());
            self.impulse_log.clear();
            self.recorded_impulse_step = 0;
            return;
        }
        let stale: Vec<u64> = self
            .checkpoints
            .range(from_step..)
            .map(|(step, _)| *step)
            .collect();
        for step in stale {
            self.checkpoints.remove(&step);
        }
        self.order.retain(|&step| step < from_step);
        let stale_imp: Vec<u64> = self
            .impulse_log
            .range(from_step..)
            .map(|(step, _)| *step)
            .collect();
        for step in stale_imp {
            self.impulse_log.remove(&step);
        }
        self.recorded_impulse_step = self.recorded_impulse_step.min(from_step.saturating_sub(1));
    }

    /// Replace the world specification starting at `edit_time` and causally invalidate future
    /// checkpoints.
    pub fn update_spec(&mut self, spec: WorldSpec, edit_time: Time) {
        self.spec = spec;
        self.invalidate_from(edit_time);
    }

    fn record_step_impulses(&mut self, state: &WorldState) {
        if !state.contact_impulses.is_empty() {
            self.impulse_log
                .insert(state.step, state.contact_impulses.clone());
        }
        if state.step == self.recorded_impulse_step + 1 {
            self.recorded_impulse_step = state.step;
        }
    }

    /// Collect all solver-emitted contact and friction impulse events across ticks `1..=target_step`
    /// up to `duration`, stepping only un-recorded ticks without rebuilding a second simulation.
    pub fn impulses_up_to(&mut self, duration: Time) -> Vec<crate::arena::ArenaImpulseEvent> {
        let step_flicks = self.spec.step_flicks.max(1);
        let target_step = ((duration.flicks().max(0) / step_flicks).min(120 * 600)) as u64;
        if target_step > self.recorded_impulse_step {
            let mut state = self.state_at_step(self.recorded_impulse_step);
            while state.step < target_step {
                step_world(&self.spec, &mut state);
                self.replay_steps += 1;
                self.record_step_impulses(&state);
                if state.step.is_multiple_of(self.checkpoint_stride) {
                    self.insert_checkpoint(state.step, state.clone());
                }
            }
        }
        let mut out = Vec::new();
        for (_, events) in self.impulse_log.range(1..=target_step) {
            out.extend_from_slice(events);
        }
        out
    }

    /// Deterministic world state at exact tick `target_step`.
    pub fn state_at_step(&mut self, target_step: u64) -> WorldState {
        if let Some(hit) = self.checkpoints.get(&target_step) {
            return hit.clone();
        }
        let mut state = self
            .checkpoints
            .range(..=target_step)
            .next_back()
            .map(|(_, s)| s.clone())
            .unwrap_or_else(|| self.spec.initial_state());

        while state.step < target_step {
            step_world(&self.spec, &mut state);
            self.replay_steps += 1;
            self.record_step_impulses(&state);
            if state.step.is_multiple_of(self.checkpoint_stride) {
                self.insert_checkpoint(state.step, state.clone());
            }
        }
        state
    }

    /// Deterministic world state at any [`Time`], quantized to `spec.step_flicks` with geodesic
    /// $SE(3)$ interpolation for sub-tick times.
    pub fn state_at(&mut self, time: Time) -> WorldState {
        let flicks = time.flicks();
        if flicks <= 0 {
            return self.state_at_step(0);
        }
        let step_flicks = self.spec.step_flicks.max(1);
        let step_lo = (flicks / step_flicks) as u64;
        let rem = flicks % step_flicks;
        let lo = self.state_at_step(step_lo);
        if rem == 0 {
            return lo;
        }
        let hi = if let Some(hit) = self.checkpoints.get(&(step_lo + 1)) {
            hit.clone()
        } else {
            let mut next = lo.clone();
            step_world(&self.spec, &mut next);
            self.replay_steps += 1;
            self.record_step_impulses(&next);
            if next.step.is_multiple_of(self.checkpoint_stride) {
                self.insert_checkpoint(next.step, next.clone());
            }
            next
        };
        let alpha = rem as f64 / step_flicks as f64;
        interpolate_state(&lo, &hi, alpha)
    }

    /// Evaluate the world at observer time `obs_time` through a possibly non-monotone [`TimeWarp`]
    /// $\tau = \omega(t)$, pulling every body twist and particle velocity back to observer time
    /// via the Maurer–Cartan chain rule on $T(SE(3))$:
    ///
    /// $$\xi_{\text{obs}}(t) = \dot{\omega}(t)\,\xi_{\text{world}}\big(\omega(t)\big).$$
    ///
    /// Because XPBD runs on world proper time $\tau$, bullet-time freezes ($\dot{\omega}=0$) and
    /// rewinds ($\dot{\omega}<0$) reuse existing checkpoints with zero re-simulation.
    pub fn state_at_warped(&mut self, obs_time: Time, warp: &TimeWarp) -> WorldState {
        let world_time = warp.eval(obs_time);
        let rate = warp.rate_at(obs_time);
        let mut state = self.state_at(world_time);
        if rate != 1.0 {
            for body in &mut state.bodies {
                body.twist = body.twist.scale(rate);
            }
            for particle in &mut state.particles {
                particle.vel = [
                    particle.vel[0] * rate,
                    particle.vel[1] * rate,
                    particle.vel[2] * rate,
                ];
            }
        }
        state
    }

    fn insert_checkpoint(&mut self, step: u64, state: WorldState) {
        if step == 0 || self.checkpoints.contains_key(&step) {
            return;
        }
        self.checkpoints.insert(step, state);
        self.order.push_back(step);
        while self.checkpoints.len() > self.max_checkpoints {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if oldest != 0 {
                self.checkpoints.remove(&oldest);
            }
        }
    }
}

/// What one tick of a [`SurfaceTimeline`] reads in place of its spec's constants: the forces,
/// stiffnesses and pin placement at the time the tick ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceStepDrive {
    pub gravity: [f64; 3],
    pub stretch_stiffness: f64,
    pub bending_stiffness: f64,
    pub linear_damping: f64,
    /// Where the hard-pinned vertices are at the end of the tick, as a rigid motion of their rest
    /// positions: `(rotation rows, translation)`. `None` leaves them where the state has them.
    pub pin_frame: Option<([[f64; 3]; 3], [f64; 3])>,
}

impl SurfaceStepDrive {
    fn is_valid(&self) -> bool {
        let pins_finite = self
            .pin_frame
            .is_none_or(|(rot, trans)| rot.iter().flatten().chain(&trans).all(|v| v.is_finite()));
        self.gravity.iter().all(|g| g.is_finite())
            && [
                self.stretch_stiffness,
                self.bending_stiffness,
                self.linear_damping,
            ]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
            && pins_finite
    }
}

/// Optional GPU-accelerated Graph-Colored VBD step hook injected by higher layers (`kerf-compose` /
/// `kerf-world`) into [`SurfaceTimeline`].
///
/// Receives `(spec, state, optional_plane_barrier)` where `optional_plane_barrier` is
/// `(unit_normal, offset, kappa, d_hat)` in `f32`, and returns `true` if the GPU backend advanced
/// `state` by one tick (`spec.step_flicks`). Returning `false` transparently falls back to CPU
/// [`solve_surface_vbd`].
pub type SurfaceVbdHook = Arc<
    dyn Fn(&SurfaceMeshSpec, &mut SurfaceState, Option<([f32; 3], f32, f32, f32)>) -> bool
        + Send
        + Sync,
>;

/// Contact resolution strategy used by [`SurfaceTimeline`] against rigid obstacles.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum SurfaceContactMode {
    /// Post-step swept-face PBD projection (default; fastest, bit-identical with legacy timelines).
    #[default]
    Projection,
    /// Intersection-free Incremental Potential Contact ($C^2$ log-barrier + CCD + L-BFGS)
    /// solved variatonally inside each tick for sphere/plane obstacles, with swept projection
    /// fallback for box/triangle-mesh obstacles.
    Ipc(IpcConfig),
    /// Graph-Colored Augmented Vertex Block Descent (Chen et al., SIGGRAPH 2024/2025) with
    /// optional GPU compute acceleration via [`SurfaceTimeline::with_vbd_hook`] and deterministic
    /// Rayon CPU [`solve_surface_vbd`] fallback.
    Vbd(VbdConfig),
}

/// Deterministic random-access timeline over a [`SurfaceMeshSpec`] backed by periodic state
/// checkpoints and exact [`solve_surface_step_pcg`], IPC+L-BFGS, or Graph-Colored AVBD integration.
///
/// Seeking to any [`Time`] finds the nearest cached checkpoint at or before the clip-local tick
/// (`time - spawn_flicks`), replays deterministically from there, and linearly interpolates free
/// vertex positions and velocities for sub-tick times while holding pinned/isolated vertices
/// bitwise invariant. Pinned vertices that a [`SurfaceStepDrive`] moves are interpolated too.
pub struct SurfaceTimeline {
    spec: SurfaceMeshSpec,
    initial_state: SurfaceState,
    spawn_flicks: i64,
    max_iters: usize,
    grad_tol: f64,
    checkpoint_stride: u64,
    max_checkpoints: usize,
    checkpoints: BTreeMap<u64, SurfaceState>,
    order: VecDeque<u64>,
    replay_steps: u64,
    /// Entry `k` drives the tick from step `k` to step `k + 1`. Empty for none.
    drive: Vec<SurfaceStepDrive>,
    /// Whether any entry of `drive` places the pinned vertices.
    pins_move: bool,
    /// Entry `k` holds the obstacles at the end of the tick from step `k` to step `k + 1`.
    /// Empty for none.
    obstacles: Vec<Vec<SurfaceObstacle>>,
    /// Whether `obstacles` is given tick by tick as it is needed ([`Self::push_obstacles`]), in
    /// place of its last entry holding for every later tick.
    obstacles_streamed: bool,
    contact_mode: SurfaceContactMode,
    vbd_hook: Option<SurfaceVbdHook>,
}

impl SurfaceTimeline {
    /// Default PCG iteration cap per tick for interactive / compositor cloth stepping.
    pub const DEFAULT_MAX_ITERS: usize = 128;
    /// Default 3D gradient norm convergence tolerance per tick.
    pub const DEFAULT_GRAD_TOL: f64 = 1e-6;

    /// Build a validated deterministic timeline for `spec` starting from `initial_state` at
    /// `spawn_flicks`. Velocities on pinned or isolated (`M_i == 0`) vertices are zeroed.
    pub fn try_new(
        spec: SurfaceMeshSpec,
        mut initial_state: SurfaceState,
        spawn_flicks: i64,
        checkpoint_stride: u64,
        max_checkpoints: usize,
    ) -> OracleResult<Self> {
        spec.validate()?;
        let n = spec.rest_positions().len();
        if initial_state.positions.len() != n || initial_state.velocities.len() != n {
            return Err(OracleError::InvalidInput(format!(
                "surface initial state lengths ({}, {}) != vertex count {n}",
                initial_state.positions.len(),
                initial_state.velocities.len()
            )));
        }
        if !initial_state
            .positions
            .iter()
            .chain(&initial_state.velocities)
            .flatten()
            .all(|v| v.is_finite())
        {
            return Err(OracleError::InvalidInput(
                "surface initial state contains non-finite coordinates or velocities".to_owned(),
            ));
        }
        let mass = spec.operator().mass();
        for i in 0..n {
            if spec.pinned[i] || mass[i] <= 0.0 {
                initial_state.velocities[i] = [0.0; 3];
            }
        }
        initial_state.step = 0;
        initial_state.time = Time::ZERO;

        let mut checkpoints = BTreeMap::new();
        checkpoints.insert(0, initial_state.clone());
        Ok(Self {
            spec,
            initial_state,
            spawn_flicks: spawn_flicks.max(0),
            max_iters: Self::DEFAULT_MAX_ITERS,
            grad_tol: Self::DEFAULT_GRAD_TOL,
            checkpoint_stride: checkpoint_stride.max(1),
            max_checkpoints: max_checkpoints.max(2),
            checkpoints,
            order: VecDeque::new(),
            replay_steps: 0,
            drive: Vec::new(),
            pins_move: false,
            obstacles: Vec::new(),
            obstacles_streamed: false,
            contact_mode: SurfaceContactMode::Projection,
            vbd_hook: None,
        })
    }

    /// Select the obstacle contact resolution strategy (`Projection`, `Ipc`, or `Vbd`).
    pub fn with_contact_mode(mut self, mode: SurfaceContactMode) -> Self {
        self.contact_mode = mode;
        self
    }

    /// Attach an optional GPU Graph-Colored VBD step hook invoked when
    /// [`SurfaceContactMode::Vbd`] is selected.
    pub fn with_vbd_hook(mut self, hook: SurfaceVbdHook) -> Self {
        self.vbd_hook = Some(hook);
        self
    }

    /// Keep the free vertices out of rigid shapes: entry `k` holds the obstacles, in the
    /// surface's space, at the end of the tick from step `k` to step `k + 1`, and the last entry
    /// holds for every later tick. Each tick projects the vertices out of them after its solve
    /// (see [`SurfaceObstacle`]); the surface does not push them back. The table must be set
    /// before the first seek. An empty table leaves the surface unobstructed, bit for bit.
    pub fn with_obstacles(mut self, obstacles: Vec<Vec<SurfaceObstacle>>) -> OracleResult<Self> {
        if !obstacles.iter().flatten().all(SurfaceObstacle::is_valid) {
            return Err(OracleError::InvalidInput(
                "a surface obstacle is not finite or has a negative coefficient".to_owned(),
            ));
        }
        self.obstacles = obstacles;
        self.obstacles_streamed = false;
        self.checkpoints.clear();
        self.order.clear();
        self.checkpoints.insert(0, self.initial_state.clone());
        Ok(self)
    }

    /// Take the obstacles tick by tick ([`Self::push_obstacles`]) in place of a whole table. A
    /// tick whose obstacles have not been given yet is not stepped, so every state is still a
    /// function of the spec, the initial state and the entries alone.
    pub fn with_streamed_obstacles(mut self) -> Self {
        self.obstacles.clear();
        self.obstacles_streamed = true;
        self.checkpoints.clear();
        self.order.clear();
        self.checkpoints.insert(0, self.initial_state.clone());
        self
    }

    /// How many ticks have their obstacles.
    pub fn obstacle_ticks(&self) -> usize {
        self.obstacles.len()
    }

    /// The obstacles at the end of the tick from step `step`, where it has any.
    pub fn obstacles_at(&self, step: u64) -> &[SurfaceObstacle] {
        self.obstacles_of(step).map_or(&[], |(now, _)| now)
    }

    /// Give the obstacles at the end of the next tick that has none yet, which is tick
    /// [`Self::obstacle_ticks`]. Only after [`Self::with_streamed_obstacles`].
    pub fn push_obstacles(&mut self, obstacles: Vec<SurfaceObstacle>) -> OracleResult<()> {
        if !self.obstacles_streamed {
            return Err(OracleError::InvalidInput(
                "the surface timeline does not take its obstacles tick by tick".to_owned(),
            ));
        }
        if !obstacles.iter().all(SurfaceObstacle::is_valid) {
            return Err(OracleError::InvalidInput(
                "a surface obstacle is not finite or has a negative coefficient".to_owned(),
            ));
        }
        self.obstacles.push(obstacles);
        Ok(())
    }

    /// The obstacles at the end of the tick from step `step`, and one tick earlier.
    fn obstacles_of(&self, step: u64) -> Option<(&[SurfaceObstacle], &[SurfaceObstacle])> {
        let last = self.obstacles.len().checked_sub(1)?;
        let at = usize::try_from(step).ok()?;
        if self.obstacles_streamed && at > last {
            return None;
        }
        // Past the table its last entry holds, so nothing has moved since the tick before.
        let before = if at > last {
            last
        } else {
            at.saturating_sub(1)
        };
        Some((&self.obstacles[at.min(last)], &self.obstacles[before]))
    }

    /// Drive each tick by its own [`SurfaceStepDrive`]: entry `k` holds what the tick from step
    /// `k` to step `k + 1` reads, and the last entry holds for every later tick. The states stay
    /// a function of the spec, the initial state and this table alone, so the table must be set
    /// before the first seek. An empty table leaves the spec's constants in force.
    pub fn with_drive(mut self, drive: Vec<SurfaceStepDrive>) -> OracleResult<Self> {
        if let Some(at) = drive.iter().position(|entry| !entry.is_valid()) {
            return Err(OracleError::InvalidInput(format!(
                "surface drive entry {at} is not finite or has a negative coefficient"
            )));
        }
        self.pins_move = drive.iter().any(|entry| entry.pin_frame.is_some());
        self.drive = drive;
        self.checkpoints.clear();
        self.order.clear();
        self.checkpoints.insert(0, self.initial_state.clone());
        Ok(self)
    }

    /// Advance `state` by one tick, under the drive of that tick when there is one.
    fn advance(&mut self, state: &mut SurfaceState) -> bool {
        let entry = usize::try_from(state.step)
            .ok()
            .map(|step| step.min(self.drive.len().saturating_sub(1)))
            .and_then(|at| self.drive.get(at).copied());
        if let Some(entry) = entry {
            self.spec.gravity = entry.gravity;
            self.spec.stretch_stiffness = entry.stretch_stiffness;
            self.spec.bending_stiffness = entry.bending_stiffness;
            self.spec.linear_damping = entry.linear_damping;
            if let Some((rot, trans)) = entry.pin_frame {
                let rest = self.spec.rest_positions();
                for (i, pos) in state.positions.iter_mut().enumerate() {
                    if self.spec.pinned[i] {
                        let x = rest[i];
                        for axis in 0..3 {
                            pos[axis] = rot[axis][0] * x[0]
                                + rot[axis][1] * x[1]
                                + rot[axis][2] * x[2]
                                + trans[axis];
                        }
                    }
                }
            }
        }
        if self.obstacles.is_empty() && !self.obstacles_streamed {
            if let SurfaceContactMode::Vbd(vbd_cfg) = self.contact_mode {
                if let Some(hook) = &self.vbd_hook
                    && hook(&self.spec, state, None)
                {
                    return true;
                }
                let dt = Time::from_flicks(self.spec.step_flicks.max(1)).seconds();
                return solve_surface_vbd(&self.spec, state, dt, &[], vbd_cfg).is_ok();
            }
            return solve_surface_step_pcg(&self.spec, state, self.max_iters, self.grad_tol)
                .is_ok();
        }
        let Some((now, before)) = self.obstacles_of(state.step) else {
            return false;
        };
        let old = state.positions.clone();
        match self.contact_mode {
            SurfaceContactMode::Projection => {
                if solve_surface_step_pcg(&self.spec, state, self.max_iters, self.grad_tol).is_err()
                {
                    return false;
                }
                project_obstacles(&self.spec, &old, state, now, before);
                true
            }
            SurfaceContactMode::Vbd(vbd_cfg) => {
                let mut ipc_obs = Vec::new();
                let mut gpu_plane: Option<([f32; 3], f32, f32, f32)> = None;
                let mut residual_now = Vec::new();
                let mut residual_before = Vec::new();
                for (idx, obs) in now.iter().enumerate() {
                    if !obs.active {
                        continue;
                    }
                    match &obs.collider {
                        Collider::Sphere { radius } => {
                            ipc_obs.push(IpcObstacle::Sphere {
                                center: obs.trans,
                                radius: *radius + obs.margin,
                            });
                            residual_now.push(obs.clone());
                            if let Some(prev) = before.get(idx) {
                                residual_before.push(prev.clone());
                            }
                        }
                        Collider::Plane { normal, offset } => {
                            let rot_n = [
                                obs.rot[0][0] * normal[0]
                                    + obs.rot[0][1] * normal[1]
                                    + obs.rot[0][2] * normal[2],
                                obs.rot[1][0] * normal[0]
                                    + obs.rot[1][1] * normal[1]
                                    + obs.rot[1][2] * normal[2],
                                obs.rot[2][0] * normal[0]
                                    + obs.rot[2][1] * normal[1]
                                    + obs.rot[2][2] * normal[2],
                            ];
                            let local_p =
                                [normal[0] * offset, normal[1] * offset, normal[2] * offset];
                            let world_p = [
                                obs.rot[0][0] * local_p[0]
                                    + obs.rot[0][1] * local_p[1]
                                    + obs.rot[0][2] * local_p[2]
                                    + obs.trans[0]
                                    + rot_n[0] * obs.margin,
                                obs.rot[1][0] * local_p[0]
                                    + obs.rot[1][1] * local_p[1]
                                    + obs.rot[1][2] * local_p[2]
                                    + obs.trans[1]
                                    + rot_n[1] * obs.margin,
                                obs.rot[2][0] * local_p[0]
                                    + obs.rot[2][1] * local_p[1]
                                    + obs.rot[2][2] * local_p[2]
                                    + obs.trans[2]
                                    + rot_n[2] * obs.margin,
                            ];
                            ipc_obs.push(IpcObstacle::Plane {
                                point: world_p,
                                normal: rot_n,
                            });
                            if gpu_plane.is_none() {
                                let d_off = world_p[0] * rot_n[0]
                                    + world_p[1] * rot_n[1]
                                    + world_p[2] * rot_n[2];
                                gpu_plane = Some((
                                    [rot_n[0] as f32, rot_n[1] as f32, rot_n[2] as f32],
                                    d_off as f32,
                                    vbd_cfg.contact_kappa as f32,
                                    vbd_cfg.d_hat as f32,
                                ));
                            }
                        }
                        Collider::Box { .. }
                        | Collider::TriangleMesh(_)
                        | Collider::ConvexHull { .. }
                        | Collider::Compound(_)
                        | Collider::SignedDistanceField(_) => {
                            residual_now.push(obs.clone());
                            if let Some(prev) = before.get(idx) {
                                residual_before.push(prev.clone());
                            }
                        }
                    }
                }
                let used_gpu = self
                    .vbd_hook
                    .as_ref()
                    .is_some_and(|hook| hook(&self.spec, state, gpu_plane));
                if used_gpu {
                    if !residual_now.is_empty() {
                        project_obstacles(&self.spec, &old, state, &residual_now, &residual_before);
                    }
                    return true;
                }
                let dt = Time::from_flicks(self.spec.step_flicks.max(1)).seconds();
                if solve_surface_vbd(&self.spec, state, dt, &ipc_obs, vbd_cfg).is_ok() {
                    if !residual_now.is_empty() {
                        project_obstacles(&self.spec, &old, state, &residual_now, &residual_before);
                    }
                    true
                } else {
                    if solve_surface_step_pcg(&self.spec, state, self.max_iters, self.grad_tol)
                        .is_err()
                    {
                        return false;
                    }
                    project_obstacles(&self.spec, &old, state, now, before);
                    true
                }
            }
            SurfaceContactMode::Ipc(ipc_cfg) => {
                let mut ipc_obs = Vec::new();
                let mut residual_now = Vec::new();
                let mut residual_before = Vec::new();
                for (idx, obs) in now.iter().enumerate() {
                    if !obs.active {
                        continue;
                    }
                    match &obs.collider {
                        Collider::Sphere { radius } => {
                            ipc_obs.push(IpcObstacle::Sphere {
                                center: obs.trans,
                                radius: *radius + obs.margin,
                            });
                        }
                        Collider::Plane { normal, offset } => {
                            let rot_n = [
                                obs.rot[0][0] * normal[0]
                                    + obs.rot[0][1] * normal[1]
                                    + obs.rot[0][2] * normal[2],
                                obs.rot[1][0] * normal[0]
                                    + obs.rot[1][1] * normal[1]
                                    + obs.rot[1][2] * normal[2],
                                obs.rot[2][0] * normal[0]
                                    + obs.rot[2][1] * normal[1]
                                    + obs.rot[2][2] * normal[2],
                            ];
                            let local_p =
                                [normal[0] * offset, normal[1] * offset, normal[2] * offset];
                            let world_p = [
                                obs.rot[0][0] * local_p[0]
                                    + obs.rot[0][1] * local_p[1]
                                    + obs.rot[0][2] * local_p[2]
                                    + obs.trans[0]
                                    + rot_n[0] * obs.margin,
                                obs.rot[1][0] * local_p[0]
                                    + obs.rot[1][1] * local_p[1]
                                    + obs.rot[1][2] * local_p[2]
                                    + obs.trans[1]
                                    + rot_n[1] * obs.margin,
                                obs.rot[2][0] * local_p[0]
                                    + obs.rot[2][1] * local_p[1]
                                    + obs.rot[2][2] * local_p[2]
                                    + obs.trans[2]
                                    + rot_n[2] * obs.margin,
                            ];
                            ipc_obs.push(IpcObstacle::Plane {
                                point: world_p,
                                normal: rot_n,
                            });
                        }
                        Collider::Box { .. }
                        | Collider::TriangleMesh(_)
                        | Collider::ConvexHull { .. }
                        | Collider::Compound(_)
                        | Collider::SignedDistanceField(_) => {
                            residual_now.push(obs.clone());
                            if let Some(prev) = before.get(idx) {
                                residual_before.push(prev.clone());
                            }
                        }
                    }
                }
                if ipc_obs.is_empty() && !ipc_cfg.enable_self_collision {
                    if solve_surface_step_pcg(&self.spec, state, self.max_iters, self.grad_tol)
                        .is_err()
                    {
                        return false;
                    }
                    project_obstacles(&self.spec, &old, state, now, before);
                    return true;
                }
                let dt = Time::from_flicks(self.spec.step_flicks.max(1)).seconds();
                let registry = kerf_oracle::global_oracle_registry();
                let opt_cfg = OptimizeConfig {
                    max_iters: self.max_iters.clamp(16, 64),
                    grad_tol: self.grad_tol.max(1e-4),
                    require_monotone_descent: true,
                };
                match step_surface_ipc(
                    &self.spec,
                    state,
                    dt,
                    &ipc_obs,
                    ipc_cfg,
                    registry.physics.as_ref(),
                    &opt_cfg,
                    &OracleContext::default(),
                ) {
                    Ok((next, _)) => {
                        *state = next;
                        if !residual_now.is_empty() {
                            project_obstacles(
                                &self.spec,
                                &old,
                                state,
                                &residual_now,
                                &residual_before,
                            );
                        }
                        true
                    }
                    Err(_) => {
                        // Safe deterministic fallback if initial geometry already starts interpenetrated.
                        if solve_surface_step_pcg(&self.spec, state, self.max_iters, self.grad_tol)
                            .is_err()
                        {
                            return false;
                        }
                        project_obstacles(&self.spec, &old, state, now, before);
                        true
                    }
                }
            }
        }
    }

    /// Override the per-tick PCG iteration cap and gradient tolerance.
    pub fn with_solver_limits(mut self, max_iters: usize, grad_tol: f64) -> Self {
        self.max_iters = max_iters.max(1);
        if grad_tol.is_finite() && grad_tol >= 0.0 {
            self.grad_tol = grad_tol;
        }
        self
    }

    /// The spec. Under a drive, its gravity, stiffnesses and damping are those of the tick
    /// stepped last.
    pub fn spec(&self) -> &SurfaceMeshSpec {
        &self.spec
    }

    pub fn spawn_flicks(&self) -> i64 {
        self.spawn_flicks
    }

    pub fn cached_checkpoints(&self) -> usize {
        self.checkpoints.len()
    }

    /// Total fixed DEC simulation ticks stepped so far.
    pub fn replay_steps(&self) -> u64 {
        self.replay_steps
    }

    /// Discard all checkpoints causally affected by an edit at sequence time `edit_time`.
    pub fn invalidate_from(&mut self, edit_time: Time) {
        let rel = edit_time.flicks().saturating_sub(self.spawn_flicks).max(0);
        let step_flicks = self.spec.step_flicks.max(1);
        let from_step = (rel / step_flicks) as u64;
        if from_step == 0 {
            self.checkpoints.clear();
            self.order.clear();
            self.checkpoints.insert(0, self.initial_state.clone());
            return;
        }
        let stale: Vec<u64> = self
            .checkpoints
            .range(from_step..)
            .map(|(step, _)| *step)
            .collect();
        for step in stale {
            self.checkpoints.remove(&step);
        }
        self.order.retain(|&step| step < from_step);
    }

    /// Deterministic surface state at exact clip-local tick `target_step`.
    pub fn state_at_step(&mut self, target_step: u64) -> SurfaceState {
        if let Some(hit) = self.checkpoints.get(&target_step) {
            return hit.clone();
        }
        let mut state = self
            .checkpoints
            .range(..=target_step)
            .next_back()
            .map(|(_, s)| s.clone())
            .unwrap_or_else(|| self.initial_state.clone());

        while state.step < target_step {
            if !self.advance(&mut state) {
                break;
            }
            self.replay_steps += 1;
            if state.step.is_multiple_of(self.checkpoint_stride) {
                self.insert_checkpoint(state.step, state.clone());
            }
        }
        state
    }

    /// Deterministic surface state at sequence time `time`. Returns the rest `initial_state`
    /// unchanged for `time <= spawn_flicks`, and linearly interpolates free vertices between
    /// adjacent ticks when `time` falls strictly between quantized steps.
    pub fn state_at(&mut self, time: Time) -> SurfaceState {
        let rel_flicks = time.flicks().saturating_sub(self.spawn_flicks);
        if rel_flicks <= 0 {
            return self.initial_state.clone();
        }
        let step_flicks = self.spec.step_flicks.max(1);
        let step_lo = (rel_flicks / step_flicks) as u64;
        let rem = rel_flicks % step_flicks;
        let lo = self.state_at_step(step_lo);
        if rem == 0 {
            return lo;
        }
        let hi = if let Some(hit) = self.checkpoints.get(&(step_lo + 1)) {
            hit.clone()
        } else {
            let mut next = lo.clone();
            if self.advance(&mut next) {
                self.replay_steps += 1;
                if next.step.is_multiple_of(self.checkpoint_stride) {
                    self.insert_checkpoint(next.step, next.clone());
                }
            }
            next
        };
        let alpha = rem as f64 / step_flicks as f64;
        interpolate_surface_state(
            &self.spec,
            &lo,
            &hi,
            alpha,
            Time::from_flicks(rel_flicks),
            self.pins_move,
        )
    }

    /// Evaluate the deformed soft surface at observer time `obs_time` through a possibly
    /// non-monotone [`TimeWarp`], scaling vertex velocities by $\dot{\omega}(t)$ without
    /// re-simulating the DEC surface solver.
    pub fn state_at_warped(&mut self, obs_time: Time, warp: &TimeWarp) -> SurfaceState {
        let world_time = warp.eval(obs_time);
        let rate = warp.rate_at(obs_time);
        let mut state = self.state_at(world_time);
        if rate != 1.0 {
            for vel in &mut state.velocities {
                *vel = [vel[0] * rate, vel[1] * rate, vel[2] * rate];
            }
        }
        state
    }

    fn insert_checkpoint(&mut self, step: u64, state: SurfaceState) {
        if step == 0 || self.checkpoints.contains_key(&step) {
            return;
        }
        self.checkpoints.insert(step, state);
        self.order.push_back(step);
        while self.checkpoints.len() > self.max_checkpoints {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if oldest != 0 {
                self.checkpoints.remove(&oldest);
            }
        }
    }
}

fn interpolate_surface_state(
    spec: &SurfaceMeshSpec,
    lo: &SurfaceState,
    hi: &SurfaceState,
    alpha: f64,
    time: Time,
    pins_move: bool,
) -> SurfaceState {
    let a = alpha.clamp(0.0, 1.0);
    let mass = spec.operator().mass();
    let n = lo.positions.len();
    let mut positions = Vec::with_capacity(n);
    let mut velocities = Vec::with_capacity(n);
    for i in 0..n {
        if pins_move && spec.pinned[i] {
            let p0 = lo.positions[i];
            let p1 = hi.positions[i];
            positions.push([
                p0[0] + (p1[0] - p0[0]) * a,
                p0[1] + (p1[1] - p0[1]) * a,
                p0[2] + (p1[2] - p0[2]) * a,
            ]);
            velocities.push([0.0; 3]);
        } else if spec.pinned[i] || mass[i] <= 0.0 {
            positions.push(lo.positions[i]);
            velocities.push([0.0; 3]);
        } else {
            let p0 = lo.positions[i];
            let p1 = hi.positions[i];
            let v0 = lo.velocities[i];
            let v1 = hi.velocities[i];
            positions.push([
                p0[0] + (p1[0] - p0[0]) * a,
                p0[1] + (p1[1] - p0[1]) * a,
                p0[2] + (p1[2] - p0[2]) * a,
            ]);
            velocities.push([
                v0[0] + (v1[0] - v0[0]) * a,
                v0[1] + (v1[1] - v0[1]) * a,
                v0[2] + (v1[2] - v0[2]) * a,
            ]);
        }
    }
    SurfaceState {
        positions,
        velocities,
        step: lo.step,
        time,
    }
}

/// Optional rigid-to-surface frame mapping `(rotation_rows, translation)` transforming sequence
/// world coordinates into a cloth [`SurfaceTimeline`]'s simulation frame.
pub type SurfaceFrameTransform = ([[f64; 3]; 3], [f64; 3]);

/// One deformable DEC/VBD/IPC surface channel registered inside a [`MultiphysicsTimeline`].
pub struct CoupledSurfaceChannel {
    pub timeline: SurfaceTimeline,
    /// When set, rigid bodies from the unified timeline are streamed as obstacles in this
    /// surface's simulation space tick-by-tick up to the queried time.
    pub rigid_to_surface: Option<SurfaceFrameTransform>,
    /// Contact safety margin in simulation units (e.g. frame heights).
    pub contact_margin: f64,
}

type CoupledCheckpoint = (
    crate::coupling::CoupledMultiphysicsWorld,
    Option<crate::coupling::CouplingStepReport>,
);

/// Checkpoint-backed deterministic timeline for a [`crate::coupling::CoupledMultiphysicsWorld`]
/// (MPM, Eulerian fluid, Cosserat rods, Featherstone articulations, two-way rigid/cloth).
struct CoupledWorldTimeline {
    initial: crate::coupling::CoupledMultiphysicsWorld,
    step_flicks: i64,
    checkpoint_stride: u64,
    max_checkpoints: usize,
    checkpoints: BTreeMap<u64, CoupledCheckpoint>,
    order: VecDeque<u64>,
    replay_steps: u64,
}

impl CoupledWorldTimeline {
    fn new(
        world: crate::coupling::CoupledMultiphysicsWorld,
        step_flicks: i64,
        checkpoint_stride: u64,
        max_checkpoints: usize,
    ) -> Self {
        let mut checkpoints = BTreeMap::new();
        checkpoints.insert(0, (world.clone(), None));
        Self {
            initial: world,
            step_flicks: step_flicks.max(1),
            checkpoint_stride: checkpoint_stride.max(1),
            max_checkpoints: max_checkpoints.max(2),
            checkpoints,
            order: VecDeque::new(),
            replay_steps: 0,
        }
    }

    fn dt_seconds(&self) -> f64 {
        Time::from_flicks(self.step_flicks).seconds()
    }

    fn state_at_step(&mut self, target_step: u64) -> CoupledCheckpoint {
        if let Some(hit) = self.checkpoints.get(&target_step) {
            return hit.clone();
        }
        let (base_step, mut world, mut last_report) = self
            .checkpoints
            .range(..=target_step)
            .next_back()
            .map(|(&s, (w, r))| (s, w.clone(), r.clone()))
            .unwrap_or_else(|| (0, self.initial.clone(), None));
        let dt = self.dt_seconds();
        for step in (base_step + 1)..=target_step {
            let Ok(report) = world.step(dt) else {
                break;
            };
            last_report = Some(report);
            self.replay_steps += 1;
            if step.is_multiple_of(self.checkpoint_stride) {
                self.insert_checkpoint(step, (world.clone(), last_report.clone()));
            }
        }
        (world, last_report)
    }

    fn state_at(&mut self, at: Time) -> (u64, CoupledCheckpoint) {
        let flicks = at.flicks().max(0);
        let step = (flicks / self.step_flicks) as u64;
        (step, self.state_at_step(step))
    }

    fn invalidate_from(&mut self, edit_time: Time) {
        let from_step = (edit_time.flicks().max(0) / self.step_flicks) as u64;
        if from_step == 0 {
            self.checkpoints.clear();
            self.order.clear();
            self.checkpoints.insert(0, (self.initial.clone(), None));
            return;
        }
        let stale: Vec<u64> = self
            .checkpoints
            .range(from_step..)
            .map(|(s, _)| *s)
            .collect();
        for s in stale {
            self.checkpoints.remove(&s);
        }
        self.order.retain(|&s| s < from_step);
    }

    fn insert_checkpoint(&mut self, step: u64, ckpt: CoupledCheckpoint) {
        if step == 0 || self.checkpoints.contains_key(&step) {
            return;
        }
        while self.checkpoints.len() >= self.max_checkpoints {
            if let Some(oldest) = self.order.pop_front() {
                self.checkpoints.remove(&oldest);
            } else {
                break;
            }
        }
        self.checkpoints.insert(step, ckpt);
        self.order.push_back(step);
    }
}

/// Single unified deterministic multiphysics timeline backed by `kerf-sim`'s [`WorldTimeline`],
/// [`SurfaceTimeline`] channels, optional [`crate::coupling::CoupledMultiphysicsWorld`]
/// (MPM / Fluid / CosseratRod / Articulation / Port-Hamiltonian), and [`crate::arena::WorldArena`].
///
/// Shared via `Arc<Mutex<MultiphysicsTimeline>>` and indexed by Merkle content digest across
/// timeline scrubbing, live preview, Posterior (`.kpb2`) `Pass::Cue`, Modal Foley extraction, and
/// 4D acoustics (`audio.world_mic` / FDTD) so every observer reads one deterministic physical state.
pub struct MultiphysicsTimeline {
    digest: u64,
    rigid: Option<WorldTimeline>,
    surfaces: std::collections::HashMap<String, CoupledSurfaceChannel>,
    coupled: Option<CoupledWorldTimeline>,
    arena: crate::arena::WorldArena,
}

impl MultiphysicsTimeline {
    /// Create a new unified timeline tagged with its canonical Merkle content digest.
    pub fn new(digest: u64) -> Self {
        Self {
            digest,
            rigid: None,
            surfaces: std::collections::HashMap::new(),
            coupled: None,
            arena: crate::arena::WorldArena::new(),
        }
    }

    /// Attach the sequence's rigid-body [`WorldSpec`] to this unified timeline.
    pub fn with_rigid(
        mut self,
        spec: WorldSpec,
        checkpoint_stride: u64,
        max_checkpoints: usize,
    ) -> Self {
        self.rigid = Some(WorldTimeline::new(spec, checkpoint_stride, max_checkpoints));
        self
    }

    /// Register a deformable DEC/VBD/IPC surface channel keyed by clip/entity id.
    pub fn add_surface(&mut self, id: impl Into<String>, channel: CoupledSurfaceChannel) {
        self.surfaces.insert(id.into(), channel);
    }

    /// Attach a two-way [`crate::coupling::CoupledMultiphysicsWorld`] (MPM, Fluid, Rods,
    /// Articulations, dynamic SDFs) evaluated on the same deterministic `Flicks` clock.
    pub fn with_coupled_world(
        mut self,
        world: crate::coupling::CoupledMultiphysicsWorld,
        step_flicks: i64,
        checkpoint_stride: u64,
        max_checkpoints: usize,
    ) -> Self {
        self.coupled = Some(CoupledWorldTimeline::new(
            world,
            step_flicks,
            checkpoint_stride,
            max_checkpoints,
        ));
        self
    }

    /// Content digest uniquely identifying this timeline's initial conditions and parameters.
    pub fn digest(&self) -> u64 {
        self.digest
    }

    /// Access the rigid-body [`WorldSpec`], if this timeline includes rigid bodies.
    pub fn rigid_spec(&self) -> Option<&WorldSpec> {
        self.rigid.as_ref().map(WorldTimeline::spec)
    }

    /// Whether a named deformable surface channel is registered.
    pub fn has_surface(&self, id: &str) -> bool {
        self.surfaces.contains_key(id)
    }

    /// Registered deformable surface channel ids.
    pub fn surface_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.surfaces.keys().cloned().collect();
        ids.sort();
        ids
    }

    /// Total deterministic simulation steps replayed across rigid, surface, and coupled solvers.
    pub fn total_replay_steps(&self) -> u64 {
        let rigid = self.rigid.as_ref().map_or(0, WorldTimeline::replay_steps);
        let surfaces: u64 = self
            .surfaces
            .values()
            .map(|c| c.timeline.replay_steps())
            .sum();
        let coupled = self.coupled.as_ref().map_or(0, |c| c.replay_steps);
        rigid + surfaces + coupled
    }

    /// Causally invalidate all cached checkpoints at or after `edit_time`.
    pub fn invalidate_from(&mut self, edit_time: Time) {
        if let Some(rigid) = &mut self.rigid {
            rigid.invalidate_from(edit_time);
        }
        for ch in self.surfaces.values_mut() {
            ch.timeline.invalidate_from(edit_time);
        }
        if let Some(coupled) = &mut self.coupled {
            coupled.invalidate_from(edit_time);
        }
    }

    /// Deterministically sample the rigid-body state at observer time `obs_at` (with optional
    /// non-monotone [`TimeWarp`] velocity pullback).
    pub fn rigid_state_warped(
        &mut self,
        obs_at: Time,
        warp: Option<&TimeWarp>,
    ) -> Option<WorldState> {
        let rigid = self.rigid.as_mut()?;
        Some(match warp {
            Some(w) => rigid.state_at_warped(obs_at, w),
            None => rigid.state_at(obs_at),
        })
    }

    /// Ensure surface `id` has received all rigid-body obstacles up to `world_at`, then return
    /// its deterministic [`SurfaceState`] and spec reference.
    pub fn sample_surface(&mut self, id: &str, world_at: Time) -> Option<SurfaceState> {
        self.sync_surface_obstacles(id, world_at);
        let ch = self.surfaces.get_mut(id)?;
        Some(ch.timeline.state_at(world_at))
    }

    /// Sample surface `id` together with its spec and active obstacles at `world_at` (ensuring at
    /// least the first tick's obstacles are populated for pre-motion readings).
    pub fn sample_surface_with_obstacles(
        &mut self,
        id: &str,
        world_at: Time,
    ) -> Option<(SurfaceState, Vec<SurfaceObstacle>)> {
        let spawn = self.surfaces.get(id)?.timeline.spawn_flicks();
        let first = Time::from_flicks(spawn.saturating_add(1));
        self.sync_surface_obstacles(id, world_at.max(first));
        let ch = self.surfaces.get_mut(id)?;
        let state = ch.timeline.state_at(world_at);
        let obstacles = ch
            .timeline
            .obstacles_at(state.step.saturating_sub(1))
            .iter()
            .filter(|o| o.active)
            .cloned()
            .collect();
        Some((state, obstacles))
    }

    /// Read the [`SurfaceMeshSpec`] of a registered deformable surface channel.
    pub fn surface_spec(&self, id: &str) -> Option<&SurfaceMeshSpec> {
        self.surfaces.get(id).map(|ch| ch.timeline.spec())
    }

    /// Feed rigid-body poses from the unified rigid timeline into surface `id`'s streamed
    /// obstacle table up to `world_at`.
    fn sync_surface_obstacles(&mut self, id: &str, world_at: Time) {
        let (Some(rigid), Some(ch)) = (self.rigid.as_mut(), self.surfaces.get_mut(id)) else {
            return;
        };
        let Some((rows, shift)) = ch.rigid_to_surface else {
            return;
        };
        let spawn = ch.timeline.spawn_flicks();
        let rel = world_at.flicks().saturating_sub(spawn);
        if rel <= 0 {
            return;
        }
        let step_flicks = crate::world::DEFAULT_STEP_FLICKS;
        let ticks = rel / step_flicks + i64::from(rel % step_flicks != 0);
        let margin = ch.contact_margin;
        while (ch.timeline.obstacle_ticks() as i64) < ticks {
            let end = spawn + (ch.timeline.obstacle_ticks() as i64 + 1) * step_flicks;
            let bodies = rigid.state_at(Time::from_flicks(end)).bodies;
            let obs = bodies_to_surface_obstacles(&bodies, end, &rows, &shift, margin);
            if ch.timeline.push_obstacles(obs).is_err() {
                return;
            }
        }
    }

    /// Collect solver-emitted contact/friction impulses up to `duration` from the single cached
    /// rigid timeline without rebuilding a duplicate simulation.
    pub fn impulses_up_to(&mut self, duration: Time) -> Vec<crate::arena::ArenaImpulseEvent> {
        match self.rigid.as_mut() {
            Some(rigid) => rigid.impulses_up_to(duration),
            None => Vec::new(),
        }
    }

    /// Sample the optional two-way [`crate::coupling::CoupledMultiphysicsWorld`] at `at`.
    pub fn coupled_state_at(
        &mut self,
        at: Time,
    ) -> Option<crate::coupling::CoupledMultiphysicsWorld> {
        self.coupled.as_mut().map(|c| c.state_at(at).1 .0)
    }

    /// Synchronize and return the unified 6-buffer OpenCL/GPU-ready [`crate::arena::WorldArena`]
    /// snapshot at world time `at`.
    pub fn arena_at(&mut self, at: Time) -> &crate::arena::WorldArena {
        if let Some(coupled_tl) = self.coupled.as_mut() {
            let dt = coupled_tl.dt_seconds();
            let (step, (world, report)) = coupled_tl.state_at(at);
            if let Some(report) = report.as_ref() {
                self.arena.sync_from_coupled_with_report(
                    &world,
                    report,
                    dt,
                    step as u32,
                    at.seconds(),
                );
            } else {
                self.arena.obs_out.clear();
                self.arena
                    .sync_from_coupled(&world, dt, step as u32, at.seconds());
            }
        } else if let Some(rigid_tl) = self.rigid.as_mut() {
            let dt = rigid_tl.spec().dt_seconds();
            let state = rigid_tl.state_at(at);
            self.arena
                .sync_from_world(rigid_tl.spec(), &state, dt, at.seconds());
        } else {
            self.arena.bodies.clear();
            self.arena.nodes.clear();
            self.arena.scene_geo.clear();
            self.arena.obs_out.events.clear();
            self.arena.refresh_header(0.0, [0.0; 3], 0, at.seconds());
        }
        // Append any standalone surface channels into the arena's unified NodeSoA.
        if !self.surfaces.is_empty() {
            let mut ids: Vec<String> = self.surfaces.keys().cloned().collect();
            ids.sort();
            let base_entity = (self.arena.bodies.len() as u32) + 1;
            for (si, id) in ids.iter().enumerate() {
                if let Some(state) = self.sample_surface(id, at)
                    && let Some(ch) = self.surfaces.get(id)
                {
                    let spec = ch.timeline.spec();
                    let mass = spec.operator().mass();
                    let eid = base_entity + si as u32;
                    for (vi, (&p, &v)) in state
                        .positions
                        .iter()
                        .zip(state.velocities.iter())
                        .enumerate()
                    {
                        let m = if spec.pinned.get(vi).copied().unwrap_or(false) {
                            0.0
                        } else {
                            mass.get(vi).copied().unwrap_or(1.0) as f32
                        };
                        self.arena
                            .nodes
                            .pos_mass
                            .push([p[0] as f32, p[1] as f32, p[2] as f32, m]);
                        self.arena.nodes.vel_param.push([
                            v[0] as f32,
                            v[1] as f32,
                            v[2] as f32,
                            0.0,
                        ]);
                        self.arena.nodes.aux_frame.push([0.0; 4]);
                        self.arena.nodes.kind_owner.push([
                            crate::arena::NodeKind::ClothVertex as u32,
                            eid,
                            si as u32,
                            vi as u32,
                        ]);
                    }
                }
            }
            self.arena.header.node_count = self.arena.nodes.len() as u32;
        }
        &self.arena
    }

    /// The shared [`MultiphysicsTimeline`] of a sequence's world, by its content `digest`, built
    /// the first time it is asked for. The sixteen asked for most lately are kept, so compositor
    /// scrubbing, `.kpb2` cue passes, Foley, 4D acoustics and the director read one simulation.
    pub fn shared_or_insert<F>(digest: u64, build: F) -> Arc<std::sync::Mutex<MultiphysicsTimeline>>
    where
        F: FnOnce() -> MultiphysicsTimeline,
    {
        static SEQUENCES: SharedTimelines = std::sync::Mutex::new(Recent::holding(16));
        shared_in(&SEQUENCES, digest, build)
    }

    /// The same for a world that belongs to no sequence, such as one particle field. These are
    /// kept apart from the sequences' worlds: a field whose parameters are keyed is a new world
    /// each frame, and must not push out a world that every frame of a sequence reads.
    pub fn shared_field_or_insert<F>(
        digest: u64,
        build: F,
    ) -> Arc<std::sync::Mutex<MultiphysicsTimeline>>
    where
        F: FnOnce() -> MultiphysicsTimeline,
    {
        static FIELDS: SharedTimelines = std::sync::Mutex::new(Recent::holding(8));
        shared_in(&FIELDS, digest, build)
    }
}

/// The timelines asked for most lately, by digest.
type SharedTimelines = std::sync::Mutex<Recent<u64, Arc<std::sync::Mutex<MultiphysicsTimeline>>>>;

/// The timeline `kept` holds under `digest`, built while it is held where there is none, so
/// that two who ask at once are given the one.
fn shared_in(
    kept: &SharedTimelines,
    digest: u64,
    build: impl FnOnce() -> MultiphysicsTimeline,
) -> Arc<std::sync::Mutex<MultiphysicsTimeline>> {
    let mut kept = kept
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(timeline) = kept.get(&digest) {
        return Arc::clone(timeline);
    }
    let timeline = Arc::new(std::sync::Mutex::new(build()));
    kept.insert(digest, Arc::clone(&timeline));
    timeline
}

fn bodies_to_surface_obstacles(
    bodies: &[crate::world::RigidBody],
    flicks: i64,
    rows: &[[f64; 3]; 3],
    shift: &[f64; 3],
    margin: f64,
) -> Vec<SurfaceObstacle> {
    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    bodies
        .iter()
        .map(|body| {
            let (rot, trans) = if matches!(body.collider, Collider::Plane { .. }) {
                (*rows, *shift)
            } else {
                let basis = body.pose.rot.to_basis();
                (
                    [0, 1, 2].map(|r| [0, 1, 2].map(|c| dot3(rows[r], basis[c]))),
                    [0, 1, 2].map(|r| dot3(rows[r], body.pose.trans) + shift[r]),
                )
            };
            SurfaceObstacle {
                collider: body.collider.clone(),
                rot,
                trans,
                friction: body.friction.max(0.0),
                margin,
                active: body.is_active_at(flicks),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::SurfaceElasticModel;
    use crate::world::DEFAULT_STEP_FLICKS;

    fn mini_sheet(nx: usize, ny: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut pos = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                pos.push([
                    (i as f64 / (nx - 1) as f64 - 0.5) * 0.5,
                    (j as f64 / (ny - 1) as f64 - 0.5) * 0.5,
                    0.0,
                ]);
            }
        }
        let mut tris = Vec::new();
        for j in 0..(ny - 1) {
            for i in 0..(nx - 1) {
                let v00 = (j * nx + i) as u32;
                let v10 = (j * nx + i + 1) as u32;
                let v01 = ((j + 1) * nx + i) as u32;
                let v11 = ((j + 1) * nx + i + 1) as u32;
                tris.push([v00, v10, v11]);
                tris.push([v00, v11, v01]);
            }
        }
        (pos, tris)
    }

    #[test]
    fn surface_timeline_random_seek_is_bit_identical_and_respects_spawn() {
        let (pos, tris) = mini_sheet(5, 5);
        let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
        spec.gravity = [0.0, 2.0, 1.0];
        spec.stretch_stiffness = 10.0;
        spec.bending_stiffness = 0.005;
        spec.pinned[0] = true;
        spec.pinned[4] = true;

        let spawn = DEFAULT_STEP_FLICKS * 12;
        let init = spec.initial_state();
        let mut seq_tl =
            SurfaceTimeline::try_new(spec.clone(), init.clone(), spawn, 4, 16).unwrap();
        let mut rnd_tl = SurfaceTimeline::try_new(spec, init.clone(), spawn, 4, 16).unwrap();

        // At and before spawn_flicks, surface remains bitwise at rest.
        assert_eq!(seq_tl.state_at(Time::ZERO).positions, init.positions);
        assert_eq!(
            seq_tl.state_at(Time::from_flicks(spawn)).positions,
            init.positions
        );

        let probes = [
            Time::from_flicks(spawn + DEFAULT_STEP_FLICKS * 5 + DEFAULT_STEP_FLICKS / 2),
            Time::from_flicks(spawn + DEFAULT_STEP_FLICKS * 11),
            Time::from_flicks(spawn + DEFAULT_STEP_FLICKS * 23 + DEFAULT_STEP_FLICKS / 3),
        ];
        let sequential: Vec<SurfaceState> = probes.iter().map(|&t| seq_tl.state_at(t)).collect();
        // Verify real motion on free bottom-center vertex while pinned corners stay bitwise exact.
        assert!(
            sequential[2].positions[22][1] > init.positions[22][1] + 1e-3,
            "cloth bottom must sag under gravity"
        );
        assert_eq!(sequential[2].positions[0], init.positions[0]);
        assert_eq!(sequential[2].positions[4], init.positions[4]);

        // Seek backwards and forwards in scrambled order: must match sequential bit-for-bit.
        assert_eq!(rnd_tl.state_at(probes[2]), sequential[2]);
        assert_eq!(rnd_tl.state_at(probes[0]), sequential[0]);
        assert_eq!(rnd_tl.state_at(probes[1]), sequential[1]);
        assert_eq!(rnd_tl.state_at(probes[2]), sequential[2]);

        // Causal invalidation discards checkpoints at/after edit time without breaking replay.
        rnd_tl.invalidate_from(probes[1]);
        assert_eq!(rnd_tl.state_at(probes[2]), sequential[2]);
    }

    fn driven_spec(model: SurfaceElasticModel) -> SurfaceMeshSpec {
        let (pos, tris) = mini_sheet(5, 4);
        let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
        spec.gravity = [0.3, 2.0, 1.0];
        spec.stretch_stiffness = 12.0;
        spec.bending_stiffness = 0.004;
        spec.linear_damping = 0.3;
        spec.pinned[0] = true;
        spec.pinned[4] = true;
        spec.elastic = model;
        spec
    }

    fn constants_of(spec: &SurfaceMeshSpec) -> SurfaceStepDrive {
        SurfaceStepDrive {
            gravity: spec.gravity,
            stretch_stiffness: spec.stretch_stiffness,
            bending_stiffness: spec.bending_stiffness,
            linear_damping: spec.linear_damping,
            pin_frame: None,
        }
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(16))]

        /// A drive that repeats the spec's constants changes no bit of any state, so a document
        /// whose cloth parameters do not move simulates as it did before ticks could be driven.
        #[test]
        fn constant_drive_is_bit_identical_to_no_drive(
            corotational in proptest::bool::ANY,
            entries in 1usize..40,
            probe_a in 0i64..30,
            probe_b in 0i64..30,
            part in 0i64..DEFAULT_STEP_FLICKS,
        ) {
            let model = if corotational {
                SurfaceElasticModel::COROTATIONAL
            } else {
                SurfaceElasticModel::Linearized
            };
            let spec = driven_spec(model);
            let init = spec.initial_state();
            let drive = vec![constants_of(&spec); entries];
            let mut plain = SurfaceTimeline::try_new(spec.clone(), init.clone(), 0, 4, 16).unwrap();
            let mut driven = SurfaceTimeline::try_new(spec, init, 0, 4, 16)
                .unwrap()
                .with_drive(drive)
                .unwrap();
            for step in [probe_a, probe_b] {
                let at = Time::from_flicks(step * DEFAULT_STEP_FLICKS + part);
                proptest::prop_assert_eq!(plain.state_at(at), driven.state_at(at));
            }
        }

        /// Under a drive that changes every tick, a seek in any order gives the bits of stepping
        /// tick by tick with that tick's values, and the pinned vertices sit where the drive
        /// puts them.
        #[test]
        fn varying_drive_seeks_bit_identically_to_stepping_tick_by_tick(
            corotational in proptest::bool::ANY,
            wind in -3.0f64..3.0,
            turn in -0.2f64..0.2,
            first in 1u64..24,
            second in 1u64..24,
        ) {
            let model = if corotational {
                SurfaceElasticModel::COROTATIONAL
            } else {
                SurfaceElasticModel::Linearized
            };
            let spec = driven_spec(model);
            let drive: Vec<SurfaceStepDrive> = (0..12)
                .map(|k| {
                    let t = k as f64 + 1.0;
                    let (sin, cos) = (turn * t).sin_cos();
                    SurfaceStepDrive {
                        gravity: [wind * (0.4 * t).sin(), 2.0, wind * (0.3 * t).cos()],
                        stretch_stiffness: 12.0 + t,
                        bending_stiffness: 0.004 * t,
                        linear_damping: 0.3 + 0.01 * t,
                        pin_frame: Some((
                            [[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]],
                            [0.01 * t, 0.0, 0.0],
                        )),
                    }
                })
                .collect();

            // The reference: one solve per tick with that tick's values, and no cache.
            let reference = |target: u64| {
                let mut spec = spec.clone();
                let mut state = spec.initial_state();
                while state.step < target {
                    let entry = drive[(state.step as usize).min(drive.len() - 1)];
                    spec.gravity = entry.gravity;
                    spec.stretch_stiffness = entry.stretch_stiffness;
                    spec.bending_stiffness = entry.bending_stiffness;
                    spec.linear_damping = entry.linear_damping;
                    let (rot, trans) = entry.pin_frame.unwrap();
                    for i in [0usize, 4] {
                        let x = spec.rest_positions()[i];
                        for axis in 0..3 {
                            state.positions[i][axis] = rot[axis][0] * x[0]
                                + rot[axis][1] * x[1]
                                + rot[axis][2] * x[2]
                                + trans[axis];
                        }
                    }
                    solve_surface_step_pcg(
                        &spec,
                        &mut state,
                        SurfaceTimeline::DEFAULT_MAX_ITERS,
                        SurfaceTimeline::DEFAULT_GRAD_TOL,
                    )
                    .unwrap();
                }
                state
            };

            let mut timeline = SurfaceTimeline::try_new(spec.clone(), spec.initial_state(), 0, 4, 8)
                .unwrap()
                .with_drive(drive.clone())
                .unwrap();
            for target in [first, second, first] {
                let expected = reference(target);
                proptest::prop_assert_eq!(&timeline.state_at_step(target), &expected);
                proptest::prop_assert!(expected.positions[0] != spec.rest_positions()[0] || turn == 0.0);
            }
            timeline.invalidate_from(Time::from_flicks(DEFAULT_STEP_FLICKS * 3));
            proptest::prop_assert_eq!(timeline.state_at_step(second), reference(second));

            // A pinned vertex between two ticks lies between its two placements.
            let lo = reference(first).positions[4];
            let hi = reference(first + 1).positions[4];
            let mid = timeline
                .state_at(Time::from_flicks(first as i64 * DEFAULT_STEP_FLICKS + DEFAULT_STEP_FLICKS / 2))
                .positions[4];
            for axis in 0..3 {
                proptest::prop_assert!((mid[axis] - 0.5 * (lo[axis] + hi[axis])).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn multiphysics_timeline_shares_merkle_cache_and_syncs_world_arena() {
        use crate::rod::{CosseratRod, CosseratRodConfig};
        use crate::world::RigidBody;

        let mut rigid_spec = WorldSpec::default();
        rigid_spec
            .bodies
            .push(RigidBody::static_plane([0.0, 1.0, 0.0], 0.0));
        rigid_spec.bodies.push(RigidBody::dynamic_sphere(
            [0.0, 1.5, 0.0],
            [0.0; 3],
            0.25,
            1.0,
        ));

        let (pos, tris) = mini_sheet(2, 2);
        let mut cloth_spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
        cloth_spec.pinned[0] = true;
        let cloth_init = cloth_spec.initial_state();
        let cloth_tl = SurfaceTimeline::try_new(cloth_spec, cloth_init, 0, 4, 16)
            .unwrap()
            .with_streamed_obstacles();

        let mut coupled = crate::coupling::CoupledMultiphysicsWorld::default();
        coupled.rods.push(CosseratRod::straight(
            [0.0, 1.0, 0.0],
            [0.5, 1.0, 0.0],
            4,
            CosseratRodConfig::default(),
        ));

        let digest = 0x5068_6173_6536_0001u64;
        let shared_a = MultiphysicsTimeline::shared_or_insert(digest, || {
            let mut tl = MultiphysicsTimeline::new(digest)
                .with_rigid(rigid_spec.clone(), 4, 16)
                .with_coupled_world(coupled, DEFAULT_STEP_FLICKS, 4, 16);
            tl.add_surface(
                "flag",
                CoupledSurfaceChannel {
                    timeline: cloth_tl,
                    rigid_to_surface: Some((
                        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        [0.0; 3],
                    )),
                    contact_margin: 0.005,
                },
            );
            tl
        });
        let shared_b = MultiphysicsTimeline::shared_or_insert(digest, || {
            panic!("Merkle cache hit must reuse the existing MultiphysicsTimeline")
        });
        assert!(Arc::ptr_eq(&shared_a, &shared_b));

        let t1 = Time::from_flicks(DEFAULT_STEP_FLICKS * 8);
        let t2 = Time::from_flicks(DEFAULT_STEP_FLICKS * 16);
        let (rigid_t2, cloth_t2, steps_after_first) = {
            let mut tl = shared_a.lock().unwrap();
            let r2 = tl.rigid_state_warped(t2, None).unwrap();
            let c2 = tl.sample_surface("flag", t2).unwrap();
            let arena = tl.arena_at(t1);
            // Coupled rod (5 nodes) + cloth (4 vertices) = 9 unified nodes
            assert_eq!(arena.header.node_count, 9);
            (r2, c2, tl.total_replay_steps())
        };

        // Second consumer reading the same cached time incurs zero extra replay steps and gets
        // bit-identical state.
        let mut tl_b = shared_b.lock().unwrap();
        let rigid_t2_again = tl_b.rigid_state_warped(t2, None).unwrap();
        let cloth_t2_again = tl_b.sample_surface("flag", t2).unwrap();
        assert_eq!(rigid_t2.bodies[1].pose, rigid_t2_again.bodies[1].pose);
        assert_eq!(cloth_t2.positions, cloth_t2_again.positions);
        assert_eq!(tl_b.total_replay_steps(), steps_after_first);
    }
}
