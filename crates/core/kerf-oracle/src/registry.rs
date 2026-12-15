//! Runtime registry assembling zero-model defaults and optional neural oracles.

use crate::audio::{AudioOracle, MusicSketchOracle, SilentAudioOracle};
use crate::physics::{BacktrackingGradientOptimizer, MonotoneGuardedOptimizer, PhysicsOptimizer};
#[cfg(feature = "render")]
use crate::render::RenderOracle;
use crate::OracleDescriptor;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock, RwLock};

static GLOBAL_ORACLE_REGISTRY: OnceLock<RwLock<Option<OracleRegistry>>> = OnceLock::new();

fn global_registry_slot() -> &'static RwLock<Option<OracleRegistry>> {
    GLOBAL_ORACLE_REGISTRY.get_or_init(|| RwLock::new(None))
}

/// Install a process-wide [`OracleRegistry`] used by physics, acoustics, and render entry points
/// whenever a caller does not pass an explicit registry.
pub fn register_global_oracle_registry(registry: OracleRegistry) {
    let mut guard = global_registry_slot()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = Some(registry);
}

/// Install the default process-wide [`OracleRegistry`] only if none has been registered yet
/// (so custom neural/guarded registrations are never overwritten by startup init).
pub fn register_global_oracle_registry_if_unset<F: FnOnce() -> OracleRegistry>(build: F) {
    let mut guard = global_registry_slot()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.is_none() {
        *guard = Some(build());
    }
}

/// Return a clone of the active process-wide [`OracleRegistry`], falling back to
/// [`OracleRegistry::zero_model`] if none has been registered.
pub fn global_oracle_registry() -> OracleRegistry {
    let guard = global_registry_slot()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.clone().unwrap_or_else(|| {
        OracleRegistry::zero_model().with_physics(Arc::new(crate::LbfgsPhysicsOptimizer::default()))
    })
}

/// Snapshot of active oracle descriptors for provenance, telemetry, and agent inspection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleManifest {
    pub physics: OracleDescriptor,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render: Option<OracleDescriptor>,
    pub audio: OracleDescriptor,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub music: Option<OracleDescriptor>,
}

/// Dependency-injected bundle of 4D oracles.
///
/// [`OracleRegistry::zero_model`] constructs a 100% deterministic, offline-capable default stack
/// with no external model dependencies; callers may override any slot with a neural sidecar or
/// remote backend (using [`Self::with_guarded_physics`] to wrap neural physics optimizers in
/// [`MonotoneGuardedOptimizer`]).
#[derive(Clone)]
pub struct OracleRegistry {
    pub physics: Arc<dyn PhysicsOptimizer>,
    #[cfg(feature = "render")]
    pub render: Option<Arc<dyn RenderOracle>>,
    pub audio: Arc<dyn AudioOracle>,
    pub music: Option<Arc<dyn MusicSketchOracle>>,
}

impl Default for OracleRegistry {
    fn default() -> Self {
        Self::zero_model()
    }
}

impl OracleRegistry {
    /// Construct the deterministic zero-model default oracle stack.
    pub fn zero_model() -> Self {
        Self {
            physics: Arc::new(BacktrackingGradientOptimizer::default()),
            #[cfg(feature = "render")]
            render: None,
            audio: Arc::new(SilentAudioOracle),
            music: None,
        }
    }

    /// Replace the active [`PhysicsOptimizer`] directly (for deterministic analytical solvers
    /// such as [`crate::LbfgsPhysicsOptimizer`]; prefer [`Self::with_guarded_physics`] for
    /// learned/neural proposers).
    pub fn with_physics(mut self, physics: Arc<dyn PhysicsOptimizer>) -> Self {
        self.physics = physics;
        self
    }

    /// Install a neural or custom [`PhysicsOptimizer`] guarded by the current analytical fallback
    /// via [`MonotoneGuardedOptimizer`] so energy monotonicity $E(q) \le E(q_0)$ and pinned-DOF
    /// invariance are never violated.
    pub fn with_guarded_physics(mut self, primary: Arc<dyn PhysicsOptimizer>) -> Self {
        let fallback = Arc::clone(&self.physics);
        self.physics = Arc::new(MonotoneGuardedOptimizer::new(primary, fallback));
        self
    }

    #[cfg(feature = "render")]
    pub fn with_render(mut self, render: Arc<dyn RenderOracle>) -> Self {
        self.render = Some(render);
        self
    }

    pub fn with_audio(mut self, audio: Arc<dyn AudioOracle>) -> Self {
        self.audio = audio;
        self
    }

    pub fn with_music(mut self, music: Arc<dyn MusicSketchOracle>) -> Self {
        self.music = Some(music);
        self
    }

    /// Inspect all active oracle backends for agent/MCP status reporting.
    pub fn manifest(&self) -> OracleManifest {
        #[cfg(feature = "render")]
        let render = self.render.as_ref().map(|r| r.descriptor());
        #[cfg(not(feature = "render"))]
        let render = None;
        OracleManifest {
            physics: self.physics.descriptor(),
            render,
            audio: self.audio.descriptor(),
            music: self.music.as_ref().map(|m| m.descriptor()),
        }
    }

    /// Stable 64-bit digest of the active oracle manifest for cache-key soundness.
    pub fn manifest_digest(&self) -> u64 {
        self.manifest().digest()
    }
}

impl OracleManifest {
    /// Deterministic 64-bit FNV-1a digest over all active oracle descriptors so swapping any
    /// physics, audio, render, or music solver immediately invalidates derived caches.
    pub fn digest(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut feed = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let mut feed_desc = |tag: u8, opt: Option<&OracleDescriptor>| {
            feed(&[tag]);
            match opt {
                Some(d) => {
                    feed(&[1]);
                    feed(&(d.id.len() as u64).to_le_bytes());
                    feed(d.id.as_bytes());
                    feed(&(d.version.len() as u64).to_le_bytes());
                    feed(d.version.as_bytes());
                    feed(&[d.kind as u8, u8::from(d.deterministic)]);
                }
                None => feed(&[0]),
            }
        };
        feed_desc(1, Some(&self.physics));
        feed_desc(2, self.render.as_ref());
        feed_desc(3, Some(&self.audio));
        feed_desc(4, self.music.as_ref());
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AcousticFrameRequest, EnergyEvaluation, OptimizeConfig, OptimizeOutcome, OracleBackendKind,
        OracleContext, OracleError, OracleResult, VariationalEnergy, VariationalState,
    };
    use kerf_geom::lie::Se3;

    /// Quadratic spring potential $E(q) = \frac{1}{2} \sum_i k_i (q_i - t_i)^2$.
    struct QuadraticPotential {
        target: Vec<f64>,
        stiffness: Vec<f64>,
    }

    impl VariationalEnergy for QuadraticPotential {
        fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
            let mut energy = 0.0;
            let mut grad = Vec::with_capacity(q.len());
            for i in 0..q.len() {
                let diff = q[i] - self.target[i];
                energy += 0.5 * self.stiffness[i] * diff * diff;
                grad.push(self.stiffness[i] * diff);
            }
            EnergyEvaluation {
                energy,
                residual_grad: grad,
            }
        }
    }

    enum BadMode {
        IncreaseEnergy,
        NanOutput,
        MutatePinnedDof,
        ReturnCancelled,
    }

    /// Adversarial neural mock covering energy inflation, NaN outputs, pinned-DOF mutation
    /// cheats, and cancellation propagation.
    struct BadNeuralProposer {
        mode: BadMode,
    }

    impl PhysicsOptimizer for BadNeuralProposer {
        fn descriptor(&self) -> OracleDescriptor {
            OracleDescriptor {
                id: "test.bad_neural".to_owned(),
                name: "Adversarial Neural Proposer".to_owned(),
                kind: OracleBackendKind::LocalModel,
                deterministic: true,
                version: "0.0.1".to_owned(),
            }
        }

        fn minimize(
            &self,
            state: &VariationalState,
            _energy: &dyn VariationalEnergy,
            _cfg: &OptimizeConfig,
            _ctx: &OracleContext,
        ) -> OracleResult<OptimizeOutcome> {
            let q = match self.mode {
                BadMode::IncreaseEnergy => state.q.iter().map(|&v| v + 100.0).collect(),
                BadMode::NanOutput => vec![f64::NAN; state.q.len()],
                BadMode::MutatePinnedDof => {
                    // Moves pinned DOF 0 directly onto target (5.0), strictly lowering energy
                    // while cheating the pin constraint!
                    vec![5.0, 2.0, -3.0]
                }
                BadMode::ReturnCancelled => return Err(OracleError::Cancelled),
            };
            Ok(OptimizeOutcome {
                q,
                initial_energy: 1.0,
                final_energy: 0.0, // Dishonestly claims 0 energy!
                grad_norm: 0.0,
                iterations: 1,
                converged: true,
                fallback_used: false,
                source: self.descriptor(),
            })
        }
    }

    #[test]
    fn zero_model_registry_runs_physics_and_audio_offline() {
        let reg = OracleRegistry::zero_model();
        let ctx = OracleContext::default();

        // Variational Physics (with pinned DOF 0 and free DOFs 1, 2)
        let pot = QuadraticPotential {
            target: vec![5.0, 2.0, -3.0],
            stiffness: vec![10.0, 4.0, 2.0],
        };
        let state = VariationalState {
            q: vec![0.0, 0.0, 0.0],
            q_tilde: vec![0.0, 0.0, 0.0],
            inv_mass: vec![0.0, 1.0, 1.0],
            dt: 1.0 / 60.0,
        };
        let out = reg
            .physics
            .minimize(&state, &pot, &OptimizeConfig::default(), &ctx)
            .expect("variational solve succeeds");
        assert!(out.converged);
        assert!(out.final_energy <= out.initial_energy);
        assert_eq!(out.q[0], 0.0, "pinned DOF must stay fixed");
        assert!((out.q[1] - 2.0).abs() < 1e-6);
        assert!((out.q[2] + 3.0).abs() < 1e-6);

        // Spatial Audio
        let audio = reg
            .audio
            .render_spatial_audio(
                &AcousticFrameRequest {
                    time_secs: 0.0,
                    sample_rate: 48_000,
                    num_samples: 128,
                    listener_pose: Se3::IDENTITY,
                    listener_velocity: [0.0; 3],
                    sources: Vec::new(),
                    transfers: Vec::new(),
                    dry_signals: Vec::new(),
                },
                &ctx,
            )
            .expect("silent audio succeeds");
        assert_eq!(audio.interleaved_f32.len(), 256);

        let manifest = reg.manifest();
        assert_eq!(manifest.physics.kind, OracleBackendKind::ZeroModel);
        assert!(manifest.render.is_none());
    }

    #[test]
    fn monotone_guard_rejects_bad_energy_nan_pinned_cheats_and_propagates_cancel() {
        let pot = QuadraticPotential {
            target: vec![5.0, 2.0, -3.0],
            stiffness: vec![10.0, 4.0, 2.0],
        };
        let state = VariationalState {
            q: vec![0.0, 0.0, 0.0],
            q_tilde: vec![0.0, 0.0, 0.0],
            inv_mass: vec![0.0, 1.0, 1.0],
            dt: 1.0 / 60.0,
        };
        let ctx = OracleContext::default();
        let cfg = OptimizeConfig::default();

        for mode in [
            BadMode::IncreaseEnergy,
            BadMode::NanOutput,
            BadMode::MutatePinnedDof,
        ] {
            let reg = OracleRegistry::zero_model()
                .with_guarded_physics(Arc::new(BadNeuralProposer { mode }));
            let out = reg
                .physics
                .minimize(&state, &pot, &cfg, &ctx)
                .expect("guard falls back cleanly");
            assert!(out.fallback_used, "bad proposal must trigger fallback");
            assert!(out.converged);
            assert!(out.final_energy < out.initial_energy);
            assert_eq!(out.q[0], 0.0, "pinned DOF must remain untouched");
            assert!((out.q[1] - 2.0).abs() < 1e-6);
            assert!((out.q[2] + 3.0).abs() < 1e-6);
        }

        // Cancellation returned by primary must propagate immediately rather than falling back.
        let reg_cancel =
            OracleRegistry::zero_model().with_guarded_physics(Arc::new(BadNeuralProposer {
                mode: BadMode::ReturnCancelled,
            }));
        let err = reg_cancel
            .physics
            .minimize(&state, &pot, &cfg, &ctx)
            .expect_err("cancelled primary must propagate Cancelled");
        assert!(matches!(err, OracleError::Cancelled));
    }

    #[test]
    fn cancelled_context_and_invalid_inputs_are_rejected_cleanly() {
        let reg = OracleRegistry::zero_model();
        let ctx = OracleContext::default();
        ctx.request_cancel();
        // Even with max_iters == 0, cancelled context must return Cancelled.
        let pot = QuadraticPotential {
            target: vec![1.0],
            stiffness: vec![1.0],
        };
        let state = VariationalState {
            q: vec![0.0],
            q_tilde: vec![0.0],
            inv_mass: vec![1.0],
            dt: 1.0 / 60.0,
        };
        let err_zero = reg
            .physics
            .minimize(
                &state,
                &pot,
                &OptimizeConfig {
                    max_iters: 0,
                    ..OptimizeConfig::default()
                },
                &ctx,
            )
            .expect_err("max_iters == 0 must still honor cancellation");
        assert!(matches!(err_zero, OracleError::Cancelled));

        // NaN dt must be rejected cleanly without panicking.
        let ok_ctx = OracleContext::default();
        let bad_dt = VariationalState {
            dt: f64::NAN,
            ..state
        };
        let err_dt = reg
            .physics
            .minimize(&bad_dt, &pot, &OptimizeConfig::default(), &ok_ctx)
            .expect_err("NaN dt must be rejected");
        assert!(matches!(err_dt, OracleError::InvalidInput(_)));
    }

    #[cfg(feature = "render")]
    #[test]
    fn music_sketch_oracle_bridges_generator_and_honors_cancellation() {
        use crate::{GeneratorMusicOracle, MusicSketchRequest, MusicSketchRole};
        use kerf_generate_api::{Catalog, GenerateError, Generation, Generator, HostResult};
        use std::sync::Mutex;

        struct StubMusicGen {
            catalog: Catalog,
            seen_prompt: Mutex<Option<String>>,
            seen_role: Mutex<Option<String>>,
        }

        impl Generator for StubMusicGen {
            fn catalog(&self) -> &Catalog {
                &self.catalog
            }
            fn generate(
                &self,
                generation: &Generation<'_>,
                _on_line: &mut dyn FnMut(&str),
            ) -> HostResult<()> {
                if generation.cancellation.is_cancelled() {
                    return Err(GenerateError::Cancelled);
                }
                *self.seen_prompt.lock().unwrap() = Some(generation.request.prompt.clone());
                *self.seen_role.lock().unwrap() = generation.request.more.get("role").cloned();
                Ok(())
            }
        }

        let stub = Arc::new(StubMusicGen {
            catalog: Catalog::default(),
            seen_prompt: Mutex::new(None),
            seen_role: Mutex::new(None),
        });
        struct ArcGen(Arc<StubMusicGen>);
        impl Generator for ArcGen {
            fn catalog(&self) -> &Catalog {
                self.0.catalog()
            }
            fn generate(
                &self,
                generation: &Generation<'_>,
                on_line: &mut dyn FnMut(&str),
            ) -> HostResult<()> {
                self.0.generate(generation, on_line)
            }
        }

        let oracle = Arc::new(GeneratorMusicOracle::new(
            "test.music_sketch",
            "Stub Music Sketch Oracle",
            OracleBackendKind::RemoteApi,
            ArcGen(Arc::clone(&stub)),
        ));
        let reg = OracleRegistry::zero_model().with_music(oracle);
        let manifest = reg.manifest();
        assert_eq!(
            manifest.music.as_ref().map(|d| d.id.as_str()),
            Some("test.music_sketch")
        );

        let req = MusicSketchRequest {
            model: "music-v1".to_owned(),
            prompt: "warm 80s analog poly pad".to_owned(),
            negative_prompt: Some("no drums, not harsh".to_owned()),
            bpm: Some(118.0),
            key: Some("F minor".to_owned()),
            duration_secs: 3.0,
            role: MusicSketchRole::TimbreQuery,
            reference_audio_path: None,
            output_path: Some("/tmp/kerf_test_sketch.wav".to_owned()),
        };

        let ctx = OracleContext::default();
        let resp = reg
            .music
            .as_ref()
            .unwrap()
            .generate_sketch(&req, &ctx)
            .expect("music sketch succeeds");
        assert_eq!(resp.role, MusicSketchRole::TimbreQuery);
        assert_eq!(
            resp.audio_path.as_deref(),
            Some("/tmp/kerf_test_sketch.wav")
        );
        assert_eq!(
            stub.seen_prompt.lock().unwrap().as_deref(),
            Some("warm 80s analog poly pad")
        );
        assert_eq!(
            stub.seen_role.lock().unwrap().as_deref(),
            Some("timbre_query")
        );

        // Cancellation must be honored immediately.
        ctx.request_cancel();
        let err = reg
            .music
            .as_ref()
            .unwrap()
            .generate_sketch(&req, &ctx)
            .expect_err("cancelled context must fail");
        assert!(matches!(err, OracleError::Cancelled));

        // Zero/non-finite duration must be rejected.
        let ok_ctx = OracleContext::default();
        let bad_req = MusicSketchRequest {
            duration_secs: 0.0,
            ..req
        };
        let err_dur = reg
            .music
            .as_ref()
            .unwrap()
            .generate_sketch(&bad_req, &ok_ctx)
            .expect_err("zero duration must fail");
        assert!(matches!(err_dur, OracleError::InvalidInput(_)));
    }
}
