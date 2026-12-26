//! Gauge's compositor: a sequence drawn frame by frame from Gauge's model, in
//! linear light, with 2D/3D primitives (`gauge-draw`), unified programmable
//! kernels and 4-AOV camera optics (`gauge-kernel` / `gauge-gpu`), and media
//! decoded by libav. `draw` says how each part of a sequence is drawn.

mod alone;
mod disk;
mod domains;
mod draw;
pub(crate) use gauge_decode::footage;
pub(crate) use gauge_decode::packets;
mod frames;
pub mod sim_gpu;
mod worldsheet;
pub(crate) use gauge_decode::sound;

use gauge_model::{Catalog, Project, Rate, Time};

pub use draw::kernel::{kernel_scene_warnings, validate_kernels, KernelCompileError};
pub use draw::three_d::mesh::clip_geo_spreadsheet;
pub use draw::three_d::surface::apply_geometry_wrangle_gpu;
pub use gauge_decode::footage::decode_video_frame_rgb8;
pub use gauge_model::program::ComposeError;
pub use worldsheet::{CausalSliceReport, CompiledWorldsheet, ProgramIdentity, SpacetimeWindow};

/// Where frames are drawn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Accel {
    /// On the GPU when it can draw the frame and the frame is large enough to gain from it. The
    /// CPU draws until the GPU's kernels are built, which a viewer should not wait for.
    #[default]
    Auto,
    /// As [`Accel::Auto`] chooses, with the first frame that is the GPU's waiting for its
    /// kernels to be built: for a render. The CPU's picture of a frame and the GPU's are
    /// within 1 of 255 of each other and not the same bytes, and how many frames the CPU has
    /// drawn by the time the kernels are built is not the same from one run to the next, so a
    /// file whose first frames were the CPU's was not the same file twice.
    Settled,
    /// On the CPU, the reference.
    Never,
    /// On the GPU whenever it can draw the frame, whatever its size.
    Always,
}

/// What of a sequence is drawn: its picture, or a pass of it. It is the document's to name, in a
/// `render` step under a media's line, so the model holds it ([`gauge_model::Pass`]).
pub use gauge_model::Pass;

/// Pixel encoding requested from [`Compositor::frame_as`] or [`Compositor::draw_passes_as`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PassOutput {
    /// 8-bit sRGB RGBA (`4` bytes/pixel).
    Rgba8,
    /// 16-bit little-endian RGBA (`8` bytes/pixel; signal values for HDR `Pass::Picture`).
    Rgba16,
    /// 16-bit little-endian single-channel grey (`2` bytes/pixel, red channel of sRGB 16-bit).
    Grey16,
    /// 10-bit rounded single-channel grey in 16-bit little-endian slots (`2` bytes/pixel).
    Grey10,
    /// 8-bit planar YUV 4:2:0 (`yuv420p`, `1.5` bytes/pixel, BT.709 limited range).
    Yuv420p,
    /// 10-bit planar little-endian YUV 4:2:0 (`yuv420p10le`, `3` bytes/pixel;
    /// BT.2020 limited range for HDR PQ/HLG sequences, BT.709 limited range for SDR).
    Yuv420p10,
}

#[derive(Clone, Debug, Default)]
pub struct ComposeOptions {
    /// The sequence to draw; the first one when absent.
    pub sequence: Option<String>,
    /// Draw captions into the picture, as a render burns them in. A viewer
    /// that shows captions itself leaves them out.
    pub captions: bool,
    pub accel: Accel,
    /// Keep frames in memory by what they depend on, to give again to any compositor asked for the
    /// same picture. Worth it where frames are asked for again, as playback and previews do, and
    /// not for a render, which only passes through them.
    pub keep_frames: bool,
    /// A folder to keep frames in between sessions and renders, by what they depend on:
    /// [`default_frame_folder`] for the user's own.
    pub frame_folder: Option<std::path::PathBuf>,
    /// What is drawn: the picture, unless it says otherwise.
    pub pass: Pass,
    /// The clips of the sequence to draw alone as one matte, in place of any pass: white where
    /// a pixel is one of those clips', as [`Pass::Ids`] has it, and black everywhere else, so
    /// what stands before them is cut out of it. None draws no matte.
    pub matte: Vec<String>,
    /// In [`Pass::Ids`] and a matte, each clip is laid down whole where it covers half a pixel
    /// or more and not at all where it covers less, so that every pixel is one clip's color or
    /// black, with none between two: as a file of the pass is written, for what reads it to take
    /// each pixel for one clip's. A feathered mask then cuts where it is half through. Else a
    /// clip covers as much of a pixel as it does, and where two share a pixel it is between
    /// their colors, as measuring how much of each clip shows reads it.
    pub hard_edges: bool,
    /// The rate frames are asked for at, where it is not the sequence's: a motion pass says how
    /// far things go from one frame to the next, and a frame is this long.
    pub rate: Option<Rate>,
    /// The size of the file the frames are fitted into, filling it and cut to its shape, where
    /// that is not the sequence's shape: a motion pass measures by the height of what such a
    /// file keeps of a frame, so that what it says is true of the file.
    pub shape: Option<(u32, u32)>,
    /// Draw only the clips of the sequence a model films (`filmed=true`), with its cameras and
    /// lights and what its clips move with: a guide without what Gauge draws over the take.
    /// Refused where the sequence has no such clip.
    pub only_filmed: bool,
    /// Optional non-monotone observer-to-world [`gauge_model::TimeWarp`] decoupling observer/camera
    /// time from simulated physics proper time (bullet-time freezes, rewinds, per-shot retiming).
    pub warp: Option<gauge_model::TimeWarp>,
    /// Optional project directory used to resolve relative audio/MIDI/patch/foley sidecars when
    /// constructing a [`Compositor`] directly from a [`Project`].
    pub base_dir: Option<std::path::PathBuf>,
    /// Tier-2 optical residual oracle mode (`Auto`, `Off`, or explicit `.gmdl` capsule path).
    pub glint: gauge_gpu::optical::OpticalMode,
    /// Optional GLINT ODE step count override (`1..=4`; `None` uses capsule default).
    pub glint_nfe: Option<u32>,
}

pub use gauge_gpu::optical::OpticalMode;

/// A stamp of the code that draws frames: what was drawn under one stamp is what would be drawn
/// again, given the same [`Compositor::frame_key`]. Anything kept by frame keys outside this crate
/// is kept under it.
pub const DRAW_STAMP: &str = env!("GAUGE_DRAW_STAMP");

pub use alone::{draws_effect, effects_on_picture, Alone};
pub use disk::{
    default_frame_folder, frame_cache_stats, is_kept_file, is_making_file, is_stamp,
    remove_stamped, FrameCacheStats,
};
pub use draw::{
    gpu_settled, sequence_cloth_readings, sequence_foley_events, sequence_world_spec, ClothReading,
    Form, InDepth, SequenceWorldSpec, World, ID_COLORS,
};

/// One frame of straight RGBA, row by row: 8 bits a component, or 16 from
/// [`Compositor::frame16`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// A sequence ready to draw.
pub struct Compositor {
    drawing: draw::Drawing,
}

/// Skeletal animation health metrics for a rigged glTF file:
/// constant bone-length verification and joint acceleration smoothness.
#[derive(Clone, Debug, PartialEq)]
pub struct MotionHealth {
    /// Maximum relative drift of any bone length across sampled frames, in percent (`0.0` = rigid).
    pub max_bone_length_drift_pct: f64,
    /// Root-mean-square joint second-difference acceleration (in file units / s²).
    pub rms_joint_accel: f64,
    /// Peak joint second-difference acceleration (in file units / s²).
    pub max_joint_accel: f64,
    /// Number of parent-child bone edges verified.
    pub bones_checked: usize,
}

/// What the file of a `gen=mesh` clip holds besides its triangles.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshFile {
    pub triangles: usize,
    /// How wide, tall, and long it is at rest, for a height of 1.
    pub size: [f64; 3],
    /// Its animations: what the file calls each, and how many seconds it lasts.
    pub animations: Vec<(String, f64)>,
    /// Which of them the clip plays.
    pub playing: Option<usize>,
    pub cameras: Vec<MeshCamera>,
    /// Named skeleton joints / animated nodes available for `parts=` retiming.
    pub bones: Vec<String>,
    /// Named (or indexed) morph targets available for `morphs=` deformation.
    pub morph_targets: Vec<String>,
    /// Bone-length constancy and joint-motion smoothness for the active (or first) animation.
    pub motion_health: Option<MotionHealth>,
}

/// A camera in a mesh's file.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshCamera {
    pub name: String,
    /// How much it sees down its picture, in degrees: none for one with no perspective.
    pub fov: Option<f64>,
    /// How wide its picture is for its height, where the file says.
    pub aspect: Option<f64>,
}

/// Where a camera is, in the words of a `gen=camera@1` clip: `x` in frame widths, `y` and `z`
/// in frame heights, and the rest in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraPlace {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub pan: f64,
    pub tilt: f64,
    pub roll: f64,
    pub fov: Option<f64>,
}

/// One joint of the skin of a `gen=mesh` clip's file, as the clip has it at a moment
/// ([`Compositor::mesh_handles`]): what a `handles=` entry moves.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshHandle {
    /// Its number among its skin's joints, which a `handles=` entry may name it by.
    pub index: usize,
    /// What the file calls its node: empty where it calls it nothing.
    pub name: String,
    /// Where it is in the world of [`Compositor::in_depth`]: frame heights from the frame's
    /// middle, x right, y down, z away.
    pub world: [f64; 3],
    /// How far in that world one more of its entry's `dx`, of its `dy`, and of its `dz` moves
    /// it, the clip being sized, turned, and parented as it is then.
    pub axes: [[f64; 3]; 3],
}

/// Where a camera is in the space of a mesh's file, which is glTF's: x to the right, y up, and
/// z toward the viewer, in the file's own units. One the file does not hold: a set rebuilt
/// from a frame was seen from its origin, along its z backward.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FileView {
    pub eye: [f64; 3],
    /// The way its picture's right is, and the way it looks: each of length 1.
    pub right: [f64; 3],
    pub forward: [f64; 3],
}

impl FileView {
    /// The camera at the file's origin, looking along its z backward with its y up.
    pub const ORIGIN: Self = Self {
        eye: [0.0; 3],
        right: [1.0, 0.0, 0.0],
        forward: [0.0, 0.0, -1.0],
    };
}

/// Where a clip of footage has its media's picture on the program's frame at a moment
/// ([`Compositor::lands`]): the numbers the frame is drawn from, with nothing drawn and no
/// file read.
#[derive(Clone, Debug, PartialEq)]
pub struct Landing {
    /// The frame of its media it shows then, counted from 0.
    pub frame: i64,
    /// What its crop leaves of the picture: left, top, right, bottom, each a share of it.
    pub kept: [f64; 4],
    /// How opaque it is then, a transition's fade apart.
    pub opacity: f64,
    /// Whether masks cut its picture.
    pub masked: bool,
    /// The effects done to its picture, by their ids, in order: a look as the effects it
    /// stands for. What a look sets of the clip's own place is in where it lands, and what
    /// an effect does to the picture is not.
    pub effects: Vec<String>,
    /// Where a place in the picture is on the frame, both in shares: (x, y) goes to
    /// (a x + c y + e, b x + d y + f), the six in that order.
    to_frame: [f64; 6],
}

impl Landing {
    /// Where on the frame a place in the media's picture is, each across and down from 0
    /// to 1. Past 0 or 1 it is off the frame.
    pub fn on_frame(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        let [a, b, c, d, e, f] = self.to_frame;
        [a * x + c * y + e, b * x + d * y + f]
    }
}

/// The lossless AOVs of a program's meshes at a moment ([`Compositor::mesh_aovs`]).
#[derive(Clone, Debug, PartialEq)]
pub struct MeshAovs {
    /// Each pixel's, as [`SurfacePixel`] says: a pixel's `entity` is its clip's place in
    /// `clips`.
    pub pixels: SurfaceAovs,
    /// The ids of the clips whose meshes they are.
    pub clips: Vec<String>,
}

pub use gauge_raster::zbuf::{SurfaceAovs, SurfacePixel};

/// A mesh at rest ([`Compositor::mesh_rest`]), in frame heights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshRest {
    /// The least and the greatest its corners are along each axis.
    pub low: [f64; 3],
    pub high: [f64; 3],
    /// The clip's `height` at its first frame.
    pub height: f64,
}

/// A picture of a moment as light, before any display is fitted to it
/// ([`Compositor::scene_radiance`]).
#[derive(Clone, Debug, PartialEq)]
pub struct LinearFrame {
    pub width: u32,
    pub height: u32,
    /// Linear Rec.709 light over black, three floats a pixel, row by row from the top: the
    /// numbers the picture is drawn in, with nothing clamped or rounded.
    pub rgb: Vec<f32>,
    /// How much of each pixel is covered, from 0 to 1, one float a pixel.
    pub alpha: Vec<f32>,
}

/// A [`LinearFrame`] by how its light comes to the camera
/// ([`Compositor::scene_radiance_parts`]): the four after `direct` are linear light as its is, and
/// the five add up to the whole. With them is what the surfaces are that sent it.
#[derive(Clone, Debug, PartialEq)]
pub struct RadianceParts {
    /// Straight from a light to a surface and from there to the camera, or given off by it.
    pub direct: LinearFrame,
    /// What surfaces sent on to a surface, and what is all around, spread by it every way.
    pub indirect_diffuse: Vec<f32>,
    /// The same, mirrored by it.
    pub indirect_specular: Vec<f32>,
    /// Of smoke and fire.
    pub volume: Vec<f32>,
    /// Spread under the surface it comes out of.
    pub subsurface: Vec<f32>,
    /// How much of the light that comes to the surfaces they send on every way, over black as the
    /// light is: light over it is what came to them, at a silhouette and through smoke too.
    pub albedo: Vec<f32>,
    /// Four floats a pixel, the mean of the surfaces seen: how rough, how metallic, how much of
    /// the light all around their own creases let through, and the luminance of the light they
    /// give off. NaN where none is.
    pub pbr: Vec<f32>,
}

/// How well [`Compositor::scene_radiance_reference`] draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReferenceQuality {
    /// How many times as many pixels are drawn across and down, and averaged.
    pub across: u32,
    /// How many paths gather the light that comes to a place by way of other surfaces, each of
    /// those pixels and each way of sending it on (matt, glossy).
    pub paths: u32,
}

impl Default for ReferenceQuality {
    fn default() -> Self {
        Self {
            across: 2,
            paths: 64,
        }
    }
}

/// How the program's scene is seen and lit at a moment ([`Compositor::scene_at`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SceneAt {
    pub camera: SceneCamera,
    /// The camera clip the scene is seen through, by its id; none where no camera clip shows
    /// and the sequence's own camera does.
    pub camera_clip: Option<String>,
    pub lights: Vec<SceneLight>,
}

/// A light of the program's scene at a moment ([`Compositor::scene_at`]), as it lights the
/// picture: its color is linear Rec.709 times its intensity.
#[derive(Clone, Debug, PartialEq)]
pub enum SceneLight {
    /// The same from every way.
    Ambient { color: [f32; 3] },
    /// From a place in the world of [`Compositor::in_depth`], a disc `radius` wide, both in
    /// frame heights.
    Point {
        place: [f64; 3],
        color: [f32; 3],
        radius: f64,
    },
    /// From far away, shining the unit way `way`.
    Directional { way: [f64; 3], color: [f32; 3] },
    /// From all around, as the track `track` shows it.
    Environment { color: [f32; 3], track: String },
    /// Order-2 real spherical harmonics, `coeffs` a row of nine for each of red, green and blue
    /// over the basis `[1, y, z, x, xy, yz, 3z² - 1, xz, x² - y²]` of the way the light comes
    /// from, times `tint`.
    Sh {
        tint: [f32; 3],
        coeffs: [[f32; 9]; 3],
    },
}

/// The sequence's active 3D pinhole camera at a moment, expressed in frame-height world units
/// (`+X` right, `+Y` down, `+Z` forward; matches [`Compositor::in_depth`] world coordinates).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneCamera {
    pub eye: [f64; 3],
    pub right: [f64; 3],
    pub down: [f64; 3],
    pub forward: [f64; 3],
    /// Focal length divided by frame height (`0.5 / tan(fov / 2)`).
    pub focal_norm: f64,
}

impl Compositor {
    pub fn new(
        project: &Project,
        catalog: &Catalog,
        options: &ComposeOptions,
    ) -> Result<Self, ComposeError> {
        Ok(Self {
            drawing: draw::Drawing::new(project, catalog, options)?,
        })
    }

    /// A compositor of `plan`'s program, drawing it as [`Self::new`] would draw the document it
    /// was compiled from with `options`, from the pictures the plan holds planned: none of the
    /// program is planned again for it. `options` name the plan's sequence, or none.
    pub fn from_worldsheet(
        plan: &CompiledWorldsheet,
        options: &ComposeOptions,
    ) -> Result<Self, ComposeError> {
        Ok(Self {
            drawing: draw::Drawing::of(plan, options)?,
        })
    }

    /// A compositor for each of `options`, each a pass of one sequence, that draw together what is
    /// the same in every pass: each clip's picture before a pass is made of it, and what of it the
    /// camera sees at each pixel, are drawn once a frame for all of them, and each makes its pass of
    /// that. Each draws what [`Self::new`] with its options would, byte for byte.
    ///
    /// They are for drawing the same frames at about the same time, as renders of the passes side
    /// by side do: one that asks for what another is drawing waits for it, and what is drawn is
    /// kept until each has taken it, or a few hundred megabytes of it are. A clip with effects, or
    /// that nests a sequence, is drawn by each, as its picture may be another in each pass.
    ///
    /// All of them are of the same sequence, and each draws only the clips a model films or each
    /// draws them all. The sequence is planned once for all of them.
    pub fn passes(
        project: &Project,
        catalog: &Catalog,
        options: &[ComposeOptions],
    ) -> Result<Vec<Self>, ComposeError> {
        one_sequence(options)?;
        let Some(first) = options.first() else {
            return Ok(Vec::new());
        };
        let plan = CompiledWorldsheet::compile(project, catalog, first.sequence.as_deref())
            .map_err(|error| ComposeError::Invalid(error.to_string()))?;
        Self::passes_of(&plan, options)
    }

    /// [`Self::passes`] of `plan`'s program.
    pub fn passes_of(
        plan: &CompiledWorldsheet,
        options: &[ComposeOptions],
    ) -> Result<Vec<Self>, ComposeError> {
        one_sequence(options)?;
        let mut compositors = Vec::with_capacity(options.len());
        for together in options.chunks(draw::MOST_SHARING) {
            let shared = (together.len() > 1)
                .then(|| std::sync::Arc::new(draw::Shared::new(together.len())));
            for (me, options) in together.iter().enumerate() {
                let mut drawing = draw::Drawing::of(plan, options)?;
                if let Some(shared) = &shared {
                    drawing.share_with(shared.clone(), me);
                }
                compositors.push(Self { drawing });
            }
        }
        Ok(compositors)
    }

    /// The color each clip that draws has in [`Pass::Ids`], as the bytes of a frame: the program's
    /// clips from its lowest track up, then those of the sequences it nests. Along an edge two
    /// clips share a pixel, which is then between their colors, unless the pass is drawn with
    /// [`ComposeOptions::hard_edges`]. The first [`ID_COLORS`] each have a color of their own,
    /// and after them the colors come round.
    pub fn ids(&self) -> Vec<(String, [u8; 3])> {
        self.drawing.ids()
    }

    /// What the file of the program's `gen=mesh` clip `clip` holds.
    pub fn mesh_file(&self, clip: &str) -> Result<MeshFile, String> {
        self.drawing.mesh_file(clip)
    }

    /// The joints of the skin of the file of the program's `gen=mesh` clip `clip` at sequence
    /// time `at`, each where the clip's `animation` and its `handles` have it then and the clip
    /// puts it: what its `handles` move. None for a clip that is no mesh of a file, for a file
    /// with no skin, and outside the clip.
    pub fn mesh_handles(&self, clip: &str, at: Time) -> Vec<MeshHandle> {
        self.drawing.mesh_handles(clip, at)
    }

    /// Where camera `camera` of the file of the program's mesh clip `clip` is at sequence time
    /// `at`, were it a camera of the sequence: the mesh being where its clip puts it then, and
    /// its file's animation as far in as the clip has it. `None` outside the clip.
    pub fn mesh_camera(&self, clip: &str, camera: usize, at: Time) -> Option<CameraPlace> {
        self.drawing.mesh_camera(clip, camera, at)
    }

    /// Where a camera at `view` in the space of the file of the program's mesh clip `clip` is
    /// at sequence time `at`, were it a camera of the sequence, the mesh being where its clip
    /// puts it then: as [`Self::mesh_camera`], for a camera the file does not hold. Its `fov`
    /// is none, a lens being no part of where a camera is.
    pub fn mesh_view(&self, clip: &str, view: &FileView, at: Time) -> Option<CameraPlace> {
        self.drawing.mesh_view(clip, view, at)
    }

    /// The active 3D pinhole camera of the program at sequence time `at` (including keyframed
    /// `gen=camera` transforms, `geodesic=true` $SE(3)$ geodesics, and parent rigs), in
    /// frame-height world coordinates matching [`Self::in_depth`].
    pub fn camera_at(&self, at: Time) -> Option<SceneCamera> {
        self.drawing.camera_at(at)
    }

    /// The camera and the lights of the program's scene at sequence time `at` as a frame drawn
    /// at `scale` has them, the lights in the order its tracks do: in the world of
    /// [`Self::mesh_aovs`] at that scale, which is [`Self::camera_at`]'s but where rounding the
    /// canvas to whole pixels changes its shape.
    pub fn scene_at(&self, at: Time, scale: f64) -> SceneAt {
        self.drawing.scene_at(at, scale)
    }

    /// The scene's light at sequence time `at`, at `scale` of the canvas: the program's meshes as
    /// lit, over black, the meshes [`Self::mesh_aovs`] sees and each whole as it counts them, with
    /// no transition, fade, mask or ink of a clip. They are lit and shadowed by the whole
    /// scene, and nothing else is drawn: no flat clip, in depth or not, no title, solid or
    /// adjustment, no effect beyond a mesh's surface, no camera effect, no caption, no display
    /// or HDR signal fitted. Drawn by the CPU's path, the reference.
    pub fn scene_radiance(&self, at: Time, scale: f64) -> LinearFrame {
        self.drawing.scene_radiance(at, scale)
    }

    /// [`Self::scene_radiance`] in the parts that add up to it.
    pub fn scene_radiance_parts(&self, at: Time, scale: f64) -> RadianceParts {
        self.drawing.scene_radiance_parts(at, scale)
    }

    /// [`Self::scene_radiance`] as it is meant: with `quality`'s pixels finer than the canvas, and
    /// with the light a `kind=bounce` light asks for followed path by path in place of its probes.
    /// Slow. What a render model is to make of [`Self::scene_radiance_parts`]. Smoke and light
    /// inside a mesh are solved as they are there. The same document gives the same numbers.
    pub fn scene_radiance_reference(
        &self,
        at: Time,
        scale: f64,
        quality: ReferenceQuality,
    ) -> LinearFrame {
        self.drawing.scene_radiance_reference(at, scale, quality)
    }

    /// Whether the document asks at any moment for light that goes from surface to surface (a
    /// light of `kind=bounce`) or inside one (a mesh's `subsurface`).
    pub fn has_indirect_light(&self) -> bool {
        self.drawing.has_indirect_light()
    }

    /// What the program has in depth at sequence time `at`, in the world its frame is drawn
    /// from: each clip in depth that draws as its corners and its surface, where the document
    /// puts it and its parents and its file's animation have it then. Nothing is drawn for
    /// it. It is in frame heights, so it is the same whatever size the sequence is, but for
    /// footage fitted to the frame, which is fitted to whole pixels of it.
    pub fn in_depth(&self, at: Time) -> World {
        self.drawing.in_depth(at)
    }

    /// Observer-frame $T(SE(3))$ twists (linear in frame heights/s, angular in rad/s) of every
    /// simulated rigid body at observer time `at`, pulled back through [`ComposeOptions::warp`].
    pub fn physics_twists_at(
        &self,
        at: Time,
    ) -> std::collections::HashMap<String, gauge_geom::lie::Twist> {
        self.drawing.physics_twists_at(at)
    }

    /// Pointer identity of the sequence's shared `Arc<Mutex<SimEnvTimelineCache>>`, if Layer-1
    /// `World::physics` is active (matches [`CompiledWorldsheet::env_cache_ptr`]).
    pub fn env_cache_ptr(&self) -> Option<usize> {
        self.drawing.env_cache_ptr()
    }

    /// The lossless AOVs of the program's mesh clips at sequence time `at`, drawn at `scale`:
    /// for each pixel, the depth, normal, motion to the frame before (none at the first),
    /// place in the world and on its mesh at rest of the surface it sees, and which clip and
    /// triangle that is, as [`SurfacePixel`] says, all from one visibility buffer of their
    /// triangles. Meshes hide
    /// each other by depth alone, whatever tracks they are on, and every part counts as
    /// opaque but where `alphaMode=MASK` cuts it. Nothing else is in it: a clip in depth that
    /// is a flat picture, and anything not in depth, are not. A place on a mesh at rest is
    /// where it is on the mesh as [`World`]'s own space has it, at the size the clip has at
    /// its first frame, before any animation, skin, morph, or simulation moves it; a mesh whose
    /// corners then are not the ones it has has none.
    pub fn mesh_aovs(&self, at: Time, scale: f64) -> MeshAovs {
        self.drawing.mesh_aovs(at, scale)
    }

    /// The box the mesh of the program's `gen=mesh` clip `clip` fills at rest, in the space
    /// [`Self::mesh_aovs`] says a place at rest in, and the `height` the clip has at its first
    /// frame, which sizes it: what tells one clip's places at rest from those of another, or of
    /// the same clip sized otherwise. None for a clip that is no mesh of the sequence, and for
    /// a mesh with no corner.
    pub fn mesh_rest(&self, clip: &str) -> Option<MeshRest> {
        self.drawing.mesh_rest(clip)
    }

    /// Where the program's clip `clip` has its media's picture on the frame at sequence time
    /// `at`: the placing a frame is drawn by, its crop, fit, scale, turn, and move, its motion
    /// path, and its parents', as [`Self::frame`] puts it down. It is answered from the clip's
    /// start to its end, and past them where a transition draws it. It is refused, with why,
    /// for a clip that does not show then, one that plays no footage, and one in depth, which
    /// a camera puts on the frame.
    pub fn lands(&self, clip: &str, at: Time) -> Result<Landing, String> {
        self.drawing.lands(clip, at)
    }

    /// The program's clips drawn at sequence time `at`, by their ids: on tracks that show,
    /// and past their own ends where a transition draws them, as [`Self::frame`] draws them.
    pub fn showing(&self, at: Time) -> Vec<String> {
        self.drawing.showing(at)
    }

    /// The canvas, made even as a render makes it.
    pub fn size(&self) -> (u32, u32) {
        self.drawing.size()
    }

    pub fn rate(&self) -> Rate {
        self.drawing.rate()
    }

    pub fn duration(&self) -> Time {
        self.drawing.duration()
    }

    /// The picture at sequence time `at` over black, at `scale` of the
    /// canvas (1 is full size).
    pub fn frame(&self, at: Time, scale: f64) -> Frame {
        self.drawing.frame(at, scale)
    }

    /// The picture at sequence time `at` over black, at `scale` of the canvas, as 16-bit
    /// little-endian RGBA, for a master that keeps more than 8 bits. Kept only on disk.
    pub fn frame16(&self, at: Time, scale: f64) -> Frame {
        self.drawing.frame16(at, scale)
    }

    /// The picture at sequence time `at` over black, at `scale` of the canvas, encoded as
    /// `output` (`Rgba8`, `Rgba16`, `Grey16`, `Grey10`, `Yuv420p`, or `Yuv420p10`).
    pub fn frame_as(&self, at: Time, scale: f64, output: PassOutput) -> Frame {
        self.drawing.frame_as(at, scale, output)
    }

    /// Stream `times` in order at `scale` encoded as `output`, using a 2-slot asynchronous GPU
    /// staging readback ring so GPU execution and DMA transfer of frame `N + 1` overlap with
    /// `emit` (for example piping frame `N` into FFmpeg). Stops immediately without deadlocking
    /// or leaking staging buffers if `check_stop` or `emit` returns `Err`.
    pub fn stream_frames_as<E>(
        &self,
        times: &[Time],
        scale: f64,
        output: PassOutput,
        check_stop: impl FnMut() -> Result<(), E>,
        emit: impl FnMut(Frame) -> Result<(), E>,
    ) -> Result<(), E> {
        self.drawing
            .stream_frames_as(times, scale, output, check_stop, emit)
    }

    /// Draw multiple passes (`Picture`, `Ids`, `Depth`, `Relative`, `Normals`, `Motion`, mattes)
    /// simultaneously at sequence time `at` and `scale`, sharing a single GPU frame, 3D scene
    /// evaluation, GPU tile-binned mesh grid, and command submission across all GPU-eligible
    /// passes. Returns one [`Frame`] per compositor in the same order.
    pub fn draw_passes(compositors: &[&Self], at: Time, scale: f64) -> Vec<Frame> {
        let drawings: Vec<&draw::Drawing> = compositors.iter().map(|c| &c.drawing).collect();
        let outputs = vec![PassOutput::Rgba8; drawings.len()];
        draw::Drawing::draw_passes_as(&drawings, &outputs, at, scale)
    }

    /// 16-bit counterpart of [`Self::draw_passes`].
    pub fn draw_passes16(compositors: &[&Self], at: Time, scale: f64) -> Vec<Frame> {
        let drawings: Vec<&draw::Drawing> = compositors.iter().map(|c| &c.drawing).collect();
        let outputs = vec![PassOutput::Rgba16; drawings.len()];
        draw::Drawing::draw_passes_as(&drawings, &outputs, at, scale)
    }

    /// Mixed-format counterpart of [`Self::draw_passes`] allowing 8-bit color passes (`Picture`,
    /// `Ids`, `Normals`, `Motion`, mattes) and 16-bit/10-bit single-channel grey passes (`Depth`,
    /// `Relative`) to share ONE GPU frame, ONE tile-binned mesh grid, and ONE readback batch.
    pub fn draw_passes_as(
        compositors: &[&Self],
        outputs: &[PassOutput],
        at: Time,
        scale: f64,
    ) -> Vec<Frame> {
        let drawings: Vec<&draw::Drawing> = compositors.iter().map(|c| &c.drawing).collect();
        draw::Drawing::draw_passes_as(&drawings, outputs, at, scale)
    }

    /// Simultaneous GPU-only counterpart of [`Self::draw_passes`] for testing multi-AOV GPU parity
    /// without silent CPU fallback.
    pub fn frame_passes_on_gpu(compositors: &[&Self], at: Time, scale: f64) -> Vec<Option<Frame>> {
        let drawings: Vec<&draw::Drawing> = compositors.iter().map(|c| &c.drawing).collect();
        draw::Drawing::frame_passes_on_gpu(&drawings, at, scale)
    }

    /// A number for everything the frame at sequence time `at` depends on: two frames with the same
    /// number are the same picture, whichever document or compositor they come from. `None` when
    /// the frame depends on more than the document says, such as a LUT file or another track.
    pub fn frame_key(&self, at: Time, scale: f64) -> Option<u64> {
        self.drawing.frame_key(at, scale)
    }

    /// Wait for the frames asked to be kept on disk to be there.
    pub fn flush_frames(&self) {
        self.drawing.flush_frames();
    }

    /// Whether the frame at sequence time `at` is kept, and would not be drawn.
    pub fn is_kept(&self, at: Time, scale: f64) -> bool {
        self.frame_key(at, scale).is_some_and(frames::has)
    }

    /// The least share of the canvas that goes to the GPU when nothing says it must: smaller frames
    /// are the CPU's, which at [`Accel::Auto`] can cost a scene in depth every core it has.
    pub fn smallest_on_gpu(&self) -> f64 {
        self.drawing.smallest_on_gpu()
    }

    /// Whether the GPU would draw the frame at sequence time `at`, at `scale` of the canvas: every
    /// part of it has a kernel, and there is a GPU to run them. A frame that is one clip untouched
    /// is the decoded picture itself and draws on neither.
    pub fn draws_on_gpu(&self, at: Time, scale: f64) -> bool {
        self.drawing.draws_on_gpu(at, scale)
    }

    /// Why the CPU draws the frame at sequence time `at`, one line a cause: none where the GPU does.
    pub fn why_on_cpu(&self, at: Time, scale: f64) -> Vec<String> {
        self.drawing.why_on_cpu(at, scale)
    }

    /// The picture at sequence time `at` as the GPU draws it, or `None` where [`Self::frame`] would give
    /// it to the CPU, even partway through, which a test cannot tell from a match by the picture.
    pub fn frame_on_gpu(&self, at: Time, scale: f64) -> Option<Frame> {
        self.drawing.frame_on_gpu(at, scale)
    }

    /// Media that could not be read, each with why. Their clips draw
    /// nothing.
    pub fn problems(&self) -> Vec<String> {
        self.drawing.problems()
    }
}

/// Passes drawn together are of one sequence, drawn whole or of what a model films.
fn one_sequence(options: &[ComposeOptions]) -> Result<(), ComposeError> {
    let drawn = |options: &ComposeOptions| (options.sequence.clone(), options.only_filmed);
    match options.first() {
        Some(first) if options.iter().any(|other| drawn(other) != drawn(first)) => {
            Err(ComposeError::Invalid(
                "the passes drawn together are of one sequence, drawn whole or of what a model films"
                    .to_owned(),
            ))
        }
        _ => Ok(()),
    }
}

/// Evaluate every procedural geometry domain in `sequence.world.physics` (`VisualMesh`,
/// `Fracture`, `Cloth`, `TetFem`, `Mpm`) plus any legacy `gen=mesh@1` clips on `sequence.tracks`,
/// returning their 4-class Geometry Spreadsheets keyed by domain/clip id.
pub fn sequence_geo_spreadsheets(
    sequence: &gauge_model::Sequence,
    target_id: Option<&str>,
    at: Time,
    max_rows: usize,
) -> std::collections::BTreeMap<String, gauge_geom::geo::GeoSpreadsheet> {
    let rows = max_rows.clamp(1, 256);
    let mut sheets = std::collections::BTreeMap::new();
    let eval_sec = at.seconds().max(0.0) as f32;
    let total_sec = sequence.duration().seconds().max(0.0) as f32;
    let u = if total_sec > 1e-6 {
        (eval_sec / total_sec).clamp(0.0, 1.0)
    } else {
        0.0
    };
    if let Some(physics) = sequence
        .world
        .as_ref()
        .and_then(|world| world.physics.as_deref())
    {
        let ctx = gauge_world::geo_graph::GeoEvalContext {
            time: Some(eval_sec),
            u: Some(u),
            param_overrides: [None; 8],
        };
        for domain in &physics.domains {
            let id = domain.id();
            if let Some(want) = target_id
                && id != want
            {
                continue;
            }
            let graph = match domain {
                gauge_model::world::PhysicsDomainSpec::VisualMesh {
                    geo_graph: Some(g), ..
                }
                | gauge_model::world::PhysicsDomainSpec::Fracture { graph: g, .. }
                | gauge_model::world::PhysicsDomainSpec::Cloth { graph: g, .. }
                | gauge_model::world::PhysicsDomainSpec::TetFem { graph: g, .. }
                | gauge_model::world::PhysicsDomainSpec::Mpm { graph: g, .. } => g,
                _ => continue,
            };
            if let Ok(eval) = gauge_world::geo_graph::eval_geo_graph_with_context(graph, &ctx) {
                sheets.insert(id.to_owned(), eval.geo.spreadsheet(rows));
            }
        }
    }
    for track in &sequence.tracks {
        for clip in &track.clips {
            if let Some(want) = target_id
                && clip.id.as_str() != want
            {
                continue;
            }
            if sheets.contains_key(clip.id.as_str()) {
                continue;
            }
            if let Some(sheet) = clip_geo_spreadsheet(clip, at, rows) {
                sheets.insert(clip.id.to_string(), sheet);
            }
        }
    }
    sheets
}

#[cfg(test)]
mod geo_spreadsheet_tests {
    use super::*;
    use gauge_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
    use gauge_geom::lie::Se3;
    use gauge_model::world::{PhysicsDomainSpec, PhysicsSystem, World};
    use gauge_model::{Id, Sequence};

    #[test]
    fn sequence_geo_spreadsheets_evaluates_trackless_world_physics_domains() {
        let box_graph = GeoGraphSpec {
            nodes: vec![GeoNode {
                id: "b".into(),
                op: GeoOp::SeedBox {
                    size: [1.0, 2.0, 3.0],
                    divs: [1, 1, 1],
                },
            }],
            output: "b".into(),
        };
        let cloth_graph = GeoGraphSpec {
            nodes: vec![GeoNode {
                id: "g".into(),
                op: GeoOp::SeedGrid {
                    width: 2.0,
                    depth: 2.0,
                    rows: 4,
                    cols: 4,
                },
            }],
            output: "g".into(),
        };
        let mut world = World::metric_y_up();
        world.seconds = Some(2.0);
        world.physics = Some(Box::new(PhysicsSystem {
            domains: vec![
                PhysicsDomainSpec::VisualMesh {
                    id: "hero_mesh".into(),
                    asset_path: None,
                    geo_graph: Some(box_graph),
                    pose: Se3::IDENTITY,
                    scale: [1.0, 1.0, 1.0],
                    is_environment_shell: false,
                    material_override: None,
                    props: None,
                },
                PhysicsDomainSpec::Cloth {
                    id: "cape_cloth".into(),
                    graph: cloth_graph,
                    stretch_stiffness: 100.0,
                    bending_stiffness: 1.0,
                    damping: 0.1,
                    use_ipc: false,
                    pinned_vertices: Vec::new(),
                    area_density: None,
                    contact_margin: None,
                    self_collision: false,
                },
            ],
            ..PhysicsSystem::default()
        }));
        let seq = Sequence {
            id: Id::new("main").unwrap(),
            name: "Main".into(),
            rate: Rate::FPS_24,
            drop_frame: false,
            width: 320,
            height: 180,
            sample_rate: 48_000,
            color: gauge_model::ColorSpace::Rec709,
            start: Time::ZERO,
            metres: None,
            tracks: Vec::new(),
            markers: Vec::new(),
            world: Some(world),
            warp: None,
        };

        let all = sequence_geo_spreadsheets(&seq, None, Time::ZERO, 8);
        assert!(all.contains_key("hero_mesh"));
        assert!(all.contains_key("cape_cloth"));
        assert!(all["hero_mesh"].point_count >= 8);
        assert!(all["cape_cloth"].point_count >= 16);

        let filtered = sequence_geo_spreadsheets(&seq, Some("hero_mesh"), Time::ZERO, 8);
        assert_eq!(filtered.len(), 1);
        assert!(filtered.contains_key("hero_mesh"));
    }
}
