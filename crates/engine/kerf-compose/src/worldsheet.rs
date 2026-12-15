//! A program compiled once from its document, for everything that plays it: the compositor that
//! draws its pictures, playback, and a render.
//!
//! The document (`kerf_model::Project`, as `.kerf` text reads and writes it) is what is authored;
//! a [`CompiledWorldsheet`] is what is executed. It is made from a copy of the document, which it
//! keeps as it was, and nothing in it is written back. Each part is compiled when it is first
//! asked for and then kept, so that whatever asks for it again (a drawing for each pass, the
//! sound a render mixes and the sound playback plays, whether either can be made) is given that
//! same part, not another compiled from the document again:
//!
//! - its sound, as the mixer plans it ([`kerf_audio::Program`]): what playback plays and a render
//!   writes, and what effects that draw a sound track hear of it;
//! - its pictures, as the compositor plans them: each sequence with its tracks and clips, nested
//!   sequences once each, and the media they decode. A drawing of them
//!   ([`crate::Compositor::from_worldsheet`]) adds only what its own options ask.

use crate::draw::Planned;
use crate::ComposeError;
use kerf_model::merkle::{catalog_digest, file_stamps_digest_in_dir, MerkleHash, ProjectMerkle};
use kerf_model::program::{program_sequence, ProgramError};
use kerf_model::{Catalog, Project, Rate, Sequence, Time};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Maximum cached compiled worldsheets retained in process memory.
const WORLDSHEET_CACHE_CAP: usize = 32;

static WORLDSHEET_CACHE_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WORLDSHEET_CACHE_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A program's sound as the mixer plans it, with what it leaves out; or why it cannot plan it.
type Heard = Result<(kerf_audio::Program, Vec<kerf_audio::PlanError>), kerf_audio::PlanError>;

/// One sequence of a project compiled for playing: see the [module](self).
pub struct CompiledWorldsheet {
    project: Arc<Project>,
    catalog: Arc<Catalog>,
    /// The program's sequence, by its place in the project.
    sequence: usize,
    /// Optional project directory used to resolve relative audio/MIDI/patch/foley sidecars.
    base_dir: Option<PathBuf>,
    heard: OnceLock<Heard>,
    pictures: OnceLock<Result<Planned, ComposeError>>,
}

impl std::fmt::Debug for CompiledWorldsheet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledWorldsheet")
            .field("sequence", &self.sequence().id)
            .finish_non_exhaustive()
    }
}

impl CompiledWorldsheet {
    /// The plan of `sequence` of `project` (its first when `None`), with `catalog`'s effects. It
    /// fails only where there is no such sequence; what of the sequence cannot be played is said
    /// by the part that cannot ([`Self::sound`], [`Self::drawable`]).
    pub fn compile(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
    ) -> Result<Self, ProgramError> {
        Self::compile_in_dir(project, catalog, sequence, None)
    }

    /// [`Self::compile`] resolving relative sidecar paths (`.mid`, `.kerfpatch`, SFX/Foley JSON)
    /// against `base_dir` when provided.
    pub fn compile_in_dir(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
    ) -> Result<Self, ProgramError> {
        Self::compile_shared_in_dir(
            Arc::new(project.clone()),
            Arc::new(catalog.clone()),
            sequence,
            base_dir.map(Path::to_path_buf),
        )
    }

    /// Process-wide Merkle-keyed LRU version of [`Self::compile`]. Repeated checks, proxy setups,
    /// and preview renders against the same `(sequence Merkle root, catalog digest, file stamps)`
    /// share the compiled sound and picture plans in O(1).
    pub fn compile_cached(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
    ) -> Result<Arc<Self>, ProgramError> {
        Self::compile_cached_in_dir(project, catalog, sequence, None)
    }

    /// [`Self::compile_cached`] with explicit sidecar resolution directory `base_dir`.
    pub fn compile_cached_in_dir(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
    ) -> Result<Arc<Self>, ProgramError> {
        let top = program_sequence(project, sequence)?;
        let merkle = ProjectMerkle::compute(project);
        let seq_hash = merkle
            .sequence(top.id.as_str())
            .map_or(merkle.root, |s| s.root);
        let key: (MerkleHash, MerkleHash, MerkleHash) = (
            seq_hash,
            catalog_digest(catalog),
            file_stamps_digest_in_dir(project, catalog, base_dir),
        );

        type CacheKey = (MerkleHash, MerkleHash, MerkleHash);
        type CacheEntry = (CacheKey, Arc<CompiledWorldsheet>);
        static CACHE: OnceLock<Mutex<VecDeque<CacheEntry>>> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(WORLDSHEET_CACHE_CAP)));
        {
            let mut guard = cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(pos) = guard.iter().position(|(k, _)| *k == key)
                && let Some(entry) = guard.remove(pos)
            {
                let hit = Arc::clone(&entry.1);
                guard.push_back(entry);
                WORLDSHEET_CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(hit);
            }
        }
        WORLDSHEET_CACHE_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let compiled = Arc::new(Self::compile_in_dir(
            project,
            catalog,
            Some(top.id.as_str()),
            base_dir,
        )?);
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            guard.remove(pos);
        }
        if guard.len() >= WORLDSHEET_CACHE_CAP {
            guard.pop_front();
        }
        guard.push_back((key, Arc::clone(&compiled)));
        Ok(compiled)
    }

    /// Return cumulative `(hits, misses)` for [`Self::compile_cached`].
    pub fn cache_stats() -> (u64, u64) {
        (
            WORLDSHEET_CACHE_HITS.load(std::sync::atomic::Ordering::Relaxed),
            WORLDSHEET_CACHE_MISSES.load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// [`Self::compile`] of a document and catalog already shared, which it keeps as they are.
    pub fn compile_shared(
        project: Arc<Project>,
        catalog: Arc<Catalog>,
        sequence: Option<&str>,
    ) -> Result<Self, ProgramError> {
        Self::compile_shared_in_dir(project, catalog, sequence, None)
    }

    /// [`Self::compile_shared`] with explicit sidecar resolution directory `base_dir`.
    pub fn compile_shared_in_dir(
        project: Arc<Project>,
        catalog: Arc<Catalog>,
        sequence: Option<&str>,
        base_dir: Option<PathBuf>,
    ) -> Result<Self, ProgramError> {
        let top = program_sequence(&project, sequence)?;
        let sequence = project
            .sequences
            .iter()
            .position(|other| std::ptr::eq(other, top))
            .expect("the program's sequence is one of the project's");
        Ok(Self {
            project,
            catalog,
            sequence,
            base_dir,
            heard: OnceLock::new(),
            pictures: OnceLock::new(),
        })
    }

    /// The document it was compiled from, as it was.
    pub fn project(&self) -> &Arc<Project> {
        &self.project
    }

    /// The catalog its effects were compiled with.
    pub fn catalog(&self) -> &Arc<Catalog> {
        &self.catalog
    }

    /// Optional project directory used to resolve relative sidecars.
    pub fn base_dir(&self) -> Option<&Path> {
        self.base_dir.as_deref()
    }

    /// The program's sequence.
    pub fn sequence(&self) -> &Sequence {
        &self.project.sequences[self.sequence]
    }

    /// The size of the program's frames, made even as a render encodes them.
    pub fn size(&self) -> (u32, u32) {
        kerf_model::program::canvas(self.sequence())
    }

    /// The rate the program's frames are counted at.
    pub fn rate(&self) -> Rate {
        self.sequence().rate
    }

    /// How long the program is.
    pub fn duration(&self) -> Time {
        self.sequence().duration()
    }

    /// The program's sound as a render mixes it: refused, with the first reason, where the mixer
    /// cannot mix any part of it.
    pub fn sound(&self) -> Result<&kerf_audio::Program, &kerf_audio::PlanError> {
        match self.heard() {
            Ok((program, [])) => Ok(program),
            Ok((_, [first, ..])) => Err(first),
            Err(error) => Err(error),
        }
    }

    /// The program's sound as far as the mixer can mix it, and what it leaves out: what effects
    /// that draw a sound track hear, which a fault elsewhere should not silence.
    pub fn heard(
        &self,
    ) -> Result<(&kerf_audio::Program, &[kerf_audio::PlanError]), &kerf_audio::PlanError> {
        self.heard
            .get_or_init(|| {
                let project_arc = Arc::clone(&self.project);
                let catalog_arc = Arc::clone(&self.catalog);
                let base_dir_owned = self.base_dir.clone();
                let foley_provider = move |seq_id: &str, mat: kerf_audio::foley::ModalMaterial| {
                    let Some(seq) = project_arc.sequence(seq_id) else {
                        return Vec::new();
                    };
                    crate::draw::extract_foley_events_for_sequence(
                        &project_arc,
                        &catalog_arc,
                        seq,
                        base_dir_owned.as_deref(),
                        mat,
                    )
                };
                kerf_audio::Program::lenient_in_dir_with_foley(
                    &self.project,
                    &self.catalog,
                    Some(self.sequence().id.as_str()),
                    self.base_dir.as_deref(),
                    Some(&foley_provider),
                )
            })
            .as_ref()
            .map(|(program, left)| (program, left.as_slice()))
    }

    /// Whether the compositor can draw the program: why not, where it cannot.
    pub fn drawable(&self) -> Result<(), ComposeError> {
        self.pictures()?.drawable()
    }

    /// The program's pictures as they are planned once for every drawing of them.
    pub(crate) fn pictures(&self) -> Result<&Planned, ComposeError> {
        self.pictures
            .get_or_init(|| {
                let top = self.sequence();
                let heard = self.heard();
                crate::draw::silent_to_effects(top, heard.map(|(_, left)| left));
                let heard = heard.ok().map(|(program, _)| program.clone());
                Planned::new_in_dir(
                    &self.project,
                    &self.catalog,
                    top,
                    heard,
                    self.base_dir.as_deref(),
                )
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_audio::{Library, Mixer};

    struct SilentLibrary;
    impl Library for SilentLibrary {
        fn open(&self, _path: &str) -> Option<Box<dyn kerf_audio::Reader>> {
            None
        }
    }

    #[test]
    fn compile_in_dir_resolves_relative_audio_foley_sidecar_and_caches_stamps() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sidecar = dir.path().join("impacts.json");
        std::fs::write(
            &sidecar,
            r#"[{"kind":"impact","time":0.05,"impulse":18.0,"position":[0.0,0.0,0.0],"material":"metal"}]"#,
        )
        .expect("write foley sidecar");

        let src = r#"kerf 1

sequence main rate=24 size=320x180 audio=48000
  track a1 audio
    clip f1 gen=audio.foley@1 at=0s dur=1s
      set file="impacts.json"
"#;
        let project = kerf_lang::parse_document(src, Catalog::builtin())
            .expect("parse project")
            .project;
        let plan = CompiledWorldsheet::compile_cached_in_dir(
            &project,
            Catalog::builtin(),
            Some("main"),
            Some(dir.path()),
        )
        .expect("compile_cached_in_dir");
        assert_eq!(plan.base_dir(), Some(dir.path()));
        let prog = plan.sound().expect("relative foley sidecar must resolve");

        let mut mixer = Mixer::new(prog, Arc::new(SilentLibrary), 0);
        let mut buf = vec![0.0f32; 48_000 * 2];
        mixer.pull(&mut buf);
        let peak = buf.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
        assert!(
            peak > 1e-3,
            "expected audible modal foley from relative sidecar, got peak={peak}"
        );
    }

    #[test]
    fn live_physics_to_foley_synthesizes_impact_audio_and_vbd_cloth_drapes() {
        let src = r#"kerf 1

sequence main rate=24 size=320x180 audio=48000
  track v1 video
    clip floor gen=mesh@1 at=0s dur=1.5s
      set kind=box
      set physics=static
      set y=0.35
      set scale_x=2.0
      set scale_y=0.1
  track v2 video
    clip ball gen=mesh@1 at=0s dur=1.5s
      set kind=ball
      set physics=dynamic
      set y=-0.35
      set scale=0.16
      set mass=2.0
      set restitution=0.6
  track v3 video
    clip flag gen=mesh@1 at=0s dur=1.5s
      set kind=sheet
      set physics=cloth
      set cloth_pin=top
      set cloth_contact=vbd
      set x=0.45
      set scale=0.3
  track a1 audio
    clip foley_live gen=audio.foley@1 at=0s dur=1.5s
      set events="physics"
      set material=metal
"#;
        let project = kerf_lang::parse_document(src, Catalog::builtin())
            .expect("parse live physics+foley project")
            .project;

        // 1. Live physics-to-foley extraction detects the ball hitting the floor without sidecars.
        let events = crate::sequence_foley_events(
            &project,
            Catalog::builtin(),
            Some("main"),
            kerf_audio::foley::ModalMaterial::Metal,
        )
        .expect("sequence_foley_events");
        assert!(
            !events.is_empty(),
            "falling dynamic sphere hitting static floor must emit at least one impact foley event"
        );

        // 2. CompiledWorldsheet wires events="physics" straight into the streaming audio mixer.
        let plan = CompiledWorldsheet::compile(&project, Catalog::builtin(), Some("main"))
            .expect("compile worldsheet");
        let prog = plan.sound().expect("live physics foley audio program");
        let mut mixer = Mixer::new(prog, Arc::new(SilentLibrary), 0);
        let mut buf = vec![0.0f32; 72_000 * 2];
        mixer.pull(&mut buf);
        let peak = buf.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
        assert!(
            peak > 1e-3,
            "expected audible live physics-synchronized modal foley, got peak={peak}"
        );

        // 3. Inline cloth_contact=vbd drapes deterministically under gravity with finite vertices.
        let readings = crate::sequence_cloth_readings(
            &project,
            Catalog::builtin(),
            Some("main"),
            "flag",
            &[Time::ZERO, Time::from_seconds(0.5).unwrap()],
        )
        .expect("cloth_readings")
        .expect("flag cloth present");
        assert_eq!(readings.len(), 2);
        assert!(readings[1].vertices > 4);
        assert!(readings[1].center.iter().all(|c| c.is_finite()));
        assert!(
            readings[1].drop > 0.0 || readings[1].speed > 0.0,
            "VBD cloth should deform under gravity, got {:?}",
            readings[1]
        );
    }
}
