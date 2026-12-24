//! A frame drawn on the GPU: the same walk as the CPU's, through the sequence's tracks and each
//! clip's picture, masks, effects, and placing, with the numbers worked out by the same functions.
//! [`Drawing::gpu_can_draw`] decides for a whole frame before anything is decoded, and whatever it
//! refuses (Morph Cut, effects without a kernel) the CPU draws.

use super::*;
use kerf_gpu::{
    AsDecoded, Frame as GpuFrame, Gpu, MaskCombine, MaskGeom, MaskSpec, Picture as GpuPicture,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, Once, PoisonError};
use std::time::Duration;

/// Frames with fewer pixels than this gain nothing: the CPU draws them before a GPU round trip is
/// over.
const SMALLEST_PIXELS: usize = 640 * 360;

/// The least share of a canvas whose frame has [`SMALLEST_PIXELS`], once rounded to whole pixels.
fn smallest_on_gpu_of(width: u32, height: u32) -> f64 {
    let area = f64::from(width.max(1)) * f64::from(height.max(1));
    let mut scale = (SMALLEST_PIXELS as f64 / area).sqrt().min(1.0);
    while scale < 1.0 && {
        let (w, h) = output_size(width, height, scale);
        w * h < SMALLEST_PIXELS
    } {
        scale = (scale * 1.01).min(1.0);
    }
    scale
}

/// Whether the thread that builds the device and its kernels is at it, and what rings when it
/// is done.
static WARMING: Mutex<bool> = Mutex::new(false);
static WARMED: Condvar = Condvar::new();

fn warming() -> MutexGuard<'static, bool> {
    WARMING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The device being built, from when this is made until it is dropped.
struct Warming;

impl Warming {
    fn begin() -> Self {
        *warming() = true;
        Self
    }
}

impl Drop for Warming {
    fn drop(&mut self) {
        *warming() = false;
        WARMED.notify_all();
    }
}

/// Wait while the device and its kernels are being built, for at most `within`: `false` when
/// they still are.
///
/// The first time a viewer's compositor is asked for the GPU (to draw a frame large enough for
/// it, or to say whether it could draw one), it starts building them, once, on a thread of
/// their own, and that thread loads the GPU's libraries: the Vulkan loader, each driver it
/// finds, and LLVM with Mesa's. A process that exits meanwhile runs those libraries'
/// destructors under it, and now and then dies of it as it ends (a test binary whose tests had
/// all passed, of SIGSEGV). So whoever is about to exit waits here, once nothing of its own
/// can ask any more.
pub fn gpu_settled(within: Duration) -> bool {
    let (still, _) = WARMED
        .wait_timeout_while(warming(), within, |still| *still)
        .unwrap_or_else(PoisonError::into_inner);
    !*still
}

/// The device, once it and every kernel are built.
fn ready_gpu() -> Option<&'static Gpu> {
    kerf_gpu::shared().filter(|gpu| gpu.depth_kernels().is_some() && gpu.pass_kernels().is_some())
}

/// A clip's picture with all done to it that is done to the picture itself, as [`Ready`] on the CPU.
struct GpuReady {
    picture: GpuPicture,
    /// When that is, and its picture's pixels to output pixels then.
    placement: Placement,
    crop: Option<Rect>,
    opacity: f32,
    /// Nothing can have left a hole in it.
    opaque: bool,
}

/// Shared GPU 3D scene and lock-free tile-binned mesh cache across simultaneous AI-render
/// AOV passes rendered inside a single [`GpuFrame`] (`Compositor::draw_passes`).
///
/// Invariant: every `BinnedMeshes` entry is keyed by `(ordered clip_ids, motion_step_flicks)` and
/// is strictly immutable once written by `bin_meshes`, so `Picture`, `Ids`, `Depth`, `Relative`,
/// `Normals`, and `Motion` all consume the exact same GPU tile grid without re-projecting,
/// re-uploading, or re-binning meshes.
struct MultiPassCache {
    /// Lightweight bare clone of sequence 0's `three_d::Scene::at`, populated on the first pass.
    bare_scene: Option<three_d::Scene>,
    /// Shared GPU bare depth scene (`0` lights/casters/meshes) reused by all guide passes.
    bare_built: Option<kerf_gpu::depth::Scene>,
    /// Cached next-frame scenes keyed by motion step flicks (`three_d::Scene::ahead`).
    next_scenes: HashMap<i64, three_d::Scene>,
    /// Motion step of a non-simulated `Pass::Motion` drawing in the batch so the first pass packs
    /// `RASTER_MOTION_STRIDE = 36` once and every subsequent pass (including `Motion`) reuses it.
    motion_step: Option<Time>,
    /// Cached GPU-resident tile-binned meshes keyed by `(ordered clip_ids, motion_step_flicks)`.
    binned: HashMap<(Vec<u32>, Option<i64>), Option<kerf_gpu::depth::BinnedMeshes>>,
}

/// How the clips in depth of a sequence are seen and lit at a moment, and what they read ready.
struct Depth<'c> {
    scene: three_d::Scene,
    built: kerf_gpu::depth::Scene,
    /// The pictures of those that stand in a light's way, which drawing them need not make again.
    ready: Vec<(kerf_model::Id, GpuReady)>,
    /// A number for each clip, to tell the one drawn from those in a light's way.
    numbers: Vec<kerf_model::Id>,
    /// The distance fields of those with a bevel that stand in a light's way, which drawing them need
    /// not make again.
    distances: Vec<(kerf_model::Id, kerf_gpu::depth::Distance)>,
    /// Where a clip that does not cross another writes how far off it is, for a camera's blur.
    depths: Option<kerf_gpu::depth::Depths>,
    /// Optional multi-pass cache shared across simultaneous AOV passes in one `GpuFrame`.
    multi: Option<&'c mut MultiPassCache>,
    /// Depth-bearing `SimEnv` foreground layer for `by_depth`.
    env: Option<three_d::physics::env_cache::GpuSimEnvLayer>,
}

impl Depth<'_> {
    fn number(&mut self, clip: &kerf_model::Id) -> u32 {
        let place = self.numbers.iter().position(|id| id == clip);
        place.unwrap_or_else(|| {
            self.numbers.push(clip.clone());
            self.numbers.len() - 1
        }) as u32
    }
}

/// One effect of a clip as a unified programmable kernel (`kernel.fx@1`).
enum Op {
    /// Programmable unified kernel (`kernel.fx@1`): E-Graph-fused WGSL compute shader (`op=map`,
    /// 4-binding or 8-binding 4-AOV camera optical stack) or native multiscale/PSF/JFA operator
    /// (`blur`, `unsharp`, `bloom`, `bokeh`, `sdf_outline`).
    KernelProgram {
        effect: kerf_model::Effect,
        at: Time,
    },
}

/// Execution context for GPU kernel ops.
#[derive(Clone, Copy)]
struct OpCtx<'a> {
    sequence: &'a SequencePlan,
    at: Time,
    scale: f64,
}

/// What a clip's picture is before its effects, in numbers.
struct Shape {
    /// The size it decodes at or is drawn at.
    source: (usize, usize),
    /// How many of those pixels a source pixel is.
    source_per: f64,
    /// The size its effects see: the canvas when letterboxed.
    size: (usize, usize),
    to_output: Affine,
    /// What a generator in depth that reaches past its frame is drawn on ([`Reach`]).
    past: Option<SourceRun>,
}

/// Metadata returned alongside an asynchronous GPU frame submission ([`Drawing::gpu_frame_submit_async`]).
pub(super) struct AsyncGpuMeta {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) needs_stretch_grey: bool,
    pub(super) gpu_was_rgba16: bool,
}

impl Drawing {
    /// The frame at `at`, when the GPU draws it.
    pub(super) fn gpu_frame(&self, at: Time, scale: f64) -> Option<Frame> {
        let hdr = self.hdr.clone().filter(|_| self.pass == Pass::Picture);
        let mut frame = self.gpu_frame_as(at, scale, move |mut frame, canvas| match &hdr {
            Some(output) => {
                let sdr = frame.hdr_output(canvas, output, false);
                frame.finish(&sdr)
            }
            None => frame.finish(canvas),
        })?;
        self.finish_pass_bytes(&mut frame.rgba);
        Some(frame)
    }

    /// The frame at `at` at 16 bits a component, when the GPU draws it.
    pub(super) fn gpu_frame16(&self, at: Time, scale: f64) -> Option<Frame> {
        let hdr = self.hdr.clone().filter(|_| self.pass == Pass::Picture);
        let mut frame = self.gpu_frame_as(at, scale, move |mut frame, canvas| match &hdr {
            Some(output) => {
                let signal = frame.hdr_output(canvas, output, true);
                frame.finish_signal(&signal)
            }
            None => frame.finish16(canvas),
        })?;
        self.finish_pass_bytes16(&mut frame.rgba);
        Some(frame)
    }

    /// Single-channel 16-bit (or 10-bit rounded) greyscale frame at `at`, reading back 2 bytes per
    /// pixel directly from the GPU (`finish_grey16.wgsl`, 4x less PCIe bandwidth than `gpu_frame16`).
    pub(super) fn gpu_frame_grey(&self, at: Time, scale: f64, ten_bit: bool) -> Option<Frame> {
        if !self.matte.is_empty() || (self.hdr.is_some() && self.pass == Pass::Picture) {
            let rgba16 = self.gpu_frame16(at, scale)?;
            return Some(Frame {
                width: rgba16.width,
                height: rgba16.height,
                rgba: output::rgba16_to_grey(&rgba16.rgba, ten_bit),
            });
        }
        let needs_stretch = self.pass == Pass::Relative;
        let gpu_ten = ten_bit && !needs_stretch;
        let mut frame = self.gpu_frame_as(at, scale, move |frame, canvas| {
            if gpu_ten {
                frame.finish_grey10(canvas)
            } else {
                frame.finish_grey16(canvas)
            }
        })?;
        if needs_stretch {
            output::stretch_grey16_in_place(&mut frame.rgba, ten_bit);
        }
        Some(frame)
    }

    /// Directly packed 8-bit planar YUV 4:2:0 (`yuv420p`, 1.5 B/px, BT.709 limited range) frame
    /// finished on GPU via `finish_yuv420.wgsl` (62.5% less PCIe readback than `gpu_frame`).
    pub(super) fn gpu_frame_yuv420p(&self, at: Time, scale: f64) -> Option<Frame> {
        if !self.matte.is_empty() || self.pass == Pass::Relative {
            let rgba = self.gpu_frame(at, scale)?;
            return Some(Frame {
                width: rgba.width,
                height: rgba.height,
                rgba: output::rgba8_to_yuv420p(
                    &rgba.rgba,
                    rgba.width,
                    rgba.height,
                    kerf_color::Matrix::Bt709,
                    kerf_color::Range::Limited,
                ),
            });
        }
        let hdr = self.hdr.clone().filter(|_| self.pass == Pass::Picture);
        self.gpu_frame_as(at, scale, move |mut frame, canvas| match &hdr {
            Some(output) => {
                let sdr = frame.hdr_output(canvas, output, false);
                frame.finish_yuv420p(&sdr, kerf_gpu::YuvOutput::BT709_LIMITED)
            }
            None => frame.finish_yuv420p(canvas, kerf_gpu::YuvOutput::BT709_LIMITED),
        })
    }

    /// Directly packed 10-bit planar little-endian YUV 4:2:0 (`yuv420p10le`, 3 B/px) frame
    /// finished on GPU via `finish_p010.wgsl`, fusing PQ/HLG/sRGB OETF + BT.2020/BT.709 Y'CbCr
    /// in a single GPU pass (62.5% less PCIe readback than `gpu_frame16`).
    pub(super) fn gpu_frame_yuv420p10(&self, at: Time, scale: f64) -> Option<Frame> {
        if !self.matte.is_empty() || self.pass == Pass::Relative {
            let rgba16 = self.gpu_frame16(at, scale)?;
            let matrix = if self.hdr.is_some() && self.pass == Pass::Picture {
                kerf_color::Matrix::Bt2020Ncl
            } else {
                kerf_color::Matrix::Bt709
            };
            return Some(Frame {
                width: rgba16.width,
                height: rgba16.height,
                rgba: output::rgba16_to_yuv420p10(
                    &rgba16.rgba,
                    rgba16.width,
                    rgba16.height,
                    matrix,
                    kerf_color::Range::Limited,
                ),
            });
        }
        let yuv = match self.hdr.as_ref().filter(|_| self.pass == Pass::Picture) {
            Some(output) if output.pq => kerf_gpu::YuvOutput::BT2020_PQ_LIMITED,
            Some(_) => kerf_gpu::YuvOutput::BT2020_HLG_LIMITED,
            None => kerf_gpu::YuvOutput::BT709_LIMITED,
        };
        self.gpu_frame_as(at, scale, move |frame, canvas| {
            frame.finish_yuv420p10(canvas, yuv)
        })
    }

    /// Record and asynchronously submit one GPU frame without blocking on `device.poll`, returning
    /// a [`kerf_gpu::PendingReadback`] suitable for the 2-slot [`kerf_gpu::ReadbackRing`].
    pub(super) fn gpu_frame_submit_async(
        &self,
        at: Time,
        scale: f64,
        output: PassOutput,
    ) -> Option<(kerf_gpu::PendingReadback<'static>, AsyncGpuMeta)> {
        if matches!(output, PassOutput::Yuv420p | PassOutput::Yuv420p10)
            && (!self.matte.is_empty() || self.pass == Pass::Relative)
        {
            return None;
        }
        let plan = &self.sequences[0];
        let (w, h) = output_size(plan.width, plan.height, scale);
        if matches!(self.accel, Accel::Auto | Accel::Settled) && w * h < SMALLEST_PIXELS {
            return None;
        }
        let gpu = self.gpu()?;
        if !self.gpu_can_draw(gpu, 0, at, scale) {
            return None;
        }
        let mut frame = gpu.frame();
        let mut canvas = self.gpu_draw_cached(&mut frame, 0, at, scale, None, None)?;
        if self.pass == Pass::Motion {
            canvas = frame.whole_or_nothing(canvas)?;
        } else if self.pass == Pass::Picture {
            canvas = self.refine_picture_gpu(&mut frame, canvas, at);
        }
        let hdr = self.hdr.as_ref().filter(|_| self.pass == Pass::Picture);
        let needs_stretch_grey = matches!(output, PassOutput::Grey16 | PassOutput::Grey10)
            && self.pass == Pass::Relative;
        let direct_grey = self.matte.is_empty() && hdr.is_none();
        let mut gpu_was_rgba16 = false;
        let (target, finish_mode) = match (output, hdr) {
            (PassOutput::Rgba8, Some(out_hdr)) => {
                let sdr = frame.hdr_output(&canvas, out_hdr, false);
                frame.release(canvas);
                (sdr, kerf_gpu::Finish::Eight)
            }
            (PassOutput::Rgba8, None) => (canvas, kerf_gpu::Finish::Eight),
            (PassOutput::Rgba16, Some(out_hdr)) => {
                let signal = frame.hdr_output(&canvas, out_hdr, true);
                frame.release(canvas);
                (signal, kerf_gpu::Finish::Signal)
            }
            (PassOutput::Rgba16, None) => (canvas, kerf_gpu::Finish::Sixteen),
            (PassOutput::Grey16, _) if direct_grey => (canvas, kerf_gpu::Finish::Grey16),
            (PassOutput::Grey10, _) if direct_grey => {
                let mode = if needs_stretch_grey {
                    kerf_gpu::Finish::Grey16
                } else {
                    kerf_gpu::Finish::Grey10
                };
                (canvas, mode)
            }
            (PassOutput::Grey16 | PassOutput::Grey10, Some(out_hdr)) => {
                gpu_was_rgba16 = true;
                let signal = frame.hdr_output(&canvas, out_hdr, true);
                frame.release(canvas);
                (signal, kerf_gpu::Finish::Signal)
            }
            (PassOutput::Grey16 | PassOutput::Grey10, None) => {
                gpu_was_rgba16 = true;
                (canvas, kerf_gpu::Finish::Sixteen)
            }
            (PassOutput::Yuv420p, Some(out_hdr)) => {
                let sdr = frame.hdr_output(&canvas, out_hdr, false);
                frame.release(canvas);
                (
                    sdr,
                    kerf_gpu::Finish::Yuv420p(kerf_gpu::YuvOutput::BT709_LIMITED),
                )
            }
            (PassOutput::Yuv420p, None) => (
                canvas,
                kerf_gpu::Finish::Yuv420p(kerf_gpu::YuvOutput::BT709_LIMITED),
            ),
            (PassOutput::Yuv420p10, Some(out_hdr)) => {
                let yuv = if out_hdr.pq {
                    kerf_gpu::YuvOutput::BT2020_PQ_LIMITED
                } else {
                    kerf_gpu::YuvOutput::BT2020_HLG_LIMITED
                };
                (canvas, kerf_gpu::Finish::Yuv420p10(yuv))
            }
            (PassOutput::Yuv420p10, None) => (
                canvas,
                kerf_gpu::Finish::Yuv420p10(kerf_gpu::YuvOutput::BT709_LIMITED),
            ),
        };
        let pending = frame.finish_async(&target, finish_mode);
        Some((
            pending,
            AsyncGpuMeta {
                width: w as u32,
                height: h as u32,
                needs_stretch_grey,
                gpu_was_rgba16,
            },
        ))
    }

    fn gpu_frame_as(
        &self,
        at: Time,
        scale: f64,
        finish: impl FnOnce(GpuFrame<'static>, &GpuPicture) -> Option<Vec<u8>>,
    ) -> Option<Frame> {
        let plan = &self.sequences[0];
        let (w, h) = output_size(plan.width, plan.height, scale);
        if matches!(self.accel, Accel::Auto | Accel::Settled) && w * h < SMALLEST_PIXELS {
            return None;
        }
        let gpu = self.gpu()?;
        if !self.gpu_can_draw(gpu, 0, at, scale) {
            return None;
        }
        let mut frame = gpu.frame();
        let mut canvas = self.gpu_draw_cached(&mut frame, 0, at, scale, None, None)?;
        if self.pass == Pass::Motion {
            canvas = frame.whole_or_nothing(canvas)?;
        } else if self.pass == Pass::Picture {
            canvas = self.refine_picture_gpu(&mut frame, canvas, at);
        }
        let rgba = finish(frame, &canvas)?;
        Some(Frame {
            width: w as u32,
            height: h as u32,
            rgba,
        })
    }

    /// Draw multiple same-sequence AOV passes (`Picture`, `Ids`, `Depth`, `Relative`, `Normals`,
    /// `Motion`, mattes) simultaneously inside ONE [`GpuFrame`], sharing one 3D scene setup, one
    /// GPU tile-binned mesh grid (`BinnedMeshes`), and one command submission + readback
    /// (`Frame::finish_many`).
    ///
    /// Returns a `Vec<Option<Frame>>` aligned with `drawings`: entries that cannot run in the
    /// shared GPU batch (e.g. `Accel::Never`, different sequence/only_filmed, unsupported GPU op)
    /// are returned as `None` so the caller falls back cleanly to per-pass `frame()`.
    pub(super) fn gpu_frame_passes(
        drawings: &[&Drawing],
        outputs: &[PassOutput],
        at: Time,
        scale: f64,
    ) -> Vec<Option<Frame>> {
        let mut results: Vec<Option<Frame>> = vec![None; drawings.len()];
        if drawings.len() < 2 {
            return results;
        }
        let scale = scale.clamp(1.0 / 16.0, 1.0);
        // Find the first GPU-eligible drawing to anchor the shared sequence & GPU handle.
        struct Anchor<'a> {
            gpu: &'static Gpu,
            size: (usize, usize),
            seq_name: &'a str,
            only_filmed: bool,
            first: usize,
        }
        let mut anchor: Option<Anchor<'_>> = None;
        let mut eligible: Vec<usize> = Vec::with_capacity(drawings.len());
        for (i, drawing) in drawings.iter().enumerate() {
            let plan = &drawing.sequences[0];
            let (w, h) = output_size(plan.width, plan.height, scale);
            if matches!(drawing.accel, Accel::Auto | Accel::Settled) && w * h < SMALLEST_PIXELS {
                continue;
            }
            let Some(gpu) = drawing.gpu() else {
                continue;
            };
            if !drawing.gpu_can_draw(gpu, 0, at, scale) {
                continue;
            }
            match &anchor {
                None => {
                    anchor = Some(Anchor {
                        gpu,
                        size: (w, h),
                        seq_name: plan.name.as_str(),
                        only_filmed: drawing.only_filmed,
                        first: i,
                    });
                    eligible.push(i);
                }
                Some(a)
                    if a.size == (w, h)
                        && plan.name.as_str() == a.seq_name
                        && drawing.only_filmed == a.only_filmed
                        && drawing.ids == drawings[a.first].ids
                        && plan.tracks.len() == drawings[a.first].sequences[0].tracks.len() =>
                {
                    eligible.push(i);
                }
                Some(_) => {}
            }
        }
        let Some(Anchor {
            gpu, size: (w, h), ..
        }) = anchor
        else {
            return results;
        };
        if eligible.len() < 2 {
            return results;
        }

        // Deduplicate derived passes inside the batch:
        // 1. `Pass::Relative` (with no matte) derives directly from a `Pass::Depth` pass in the
        //    same bit-depth/channel class (`Rgba8`, `Rgba16`, or `Grey16|Grey10`).
        // 2. Matte passes (`Pass::Ids` with non-empty `matte`) derive from the first `Pass::Ids`
        //    pass matching `(hard, output)` (for `Rgba8` / `Rgba16`).
        let depth_class = |fmt: PassOutput| match fmt {
            PassOutput::Rgba8 => Some(0usize),
            PassOutput::Rgba16 => Some(1usize),
            PassOutput::Grey16 | PassOutput::Grey10 => Some(2usize),
            PassOutput::Yuv420p | PassOutput::Yuv420p10 => None,
        };
        let mut depth_primary_by_class: [Option<usize>; 3] = [None; 3];
        for &i in &eligible {
            let d = drawings[i];
            if d.pass == Pass::Depth
                && d.matte.is_empty()
                && let Some(class) = depth_class(outputs[i])
                && depth_primary_by_class[class].is_none()
            {
                depth_primary_by_class[class] = Some(i);
            }
        }
        let mut ids_primary: HashMap<(bool, PassOutput), usize> = HashMap::new();
        for &i in &eligible {
            let d = drawings[i];
            if d.pass == Pass::Ids
                && d.matte.is_empty()
                && matches!(outputs[i], PassOutput::Rgba8 | PassOutput::Rgba16)
            {
                ids_primary.entry((d.hard, outputs[i])).or_insert(i);
            }
        }
        for &i in &eligible {
            let d = drawings[i];
            if d.pass == Pass::Ids && matches!(outputs[i], PassOutput::Rgba8 | PassOutput::Rgba16) {
                ids_primary.entry((d.hard, outputs[i])).or_insert(i);
            }
        }

        let mut primary: Vec<usize> = Vec::with_capacity(eligible.len());
        let mut derived: Vec<(usize, usize)> = Vec::new();
        for &i in &eligible {
            let d = drawings[i];
            if d.pass == Pass::Relative
                && d.matte.is_empty()
                && let Some(class) = depth_class(outputs[i])
                && let Some(src) = depth_primary_by_class[class]
            {
                derived.push((i, src));
                continue;
            }
            if d.pass == Pass::Ids
                && !d.matte.is_empty()
                && let Some(&src) = ids_primary.get(&(d.hard, outputs[i]))
                && src != i
            {
                derived.push((i, src));
                continue;
            }
            primary.push(i);
        }

        // Order `Pass::Picture` first so it builds the full lit scene and populates `bare_scene`
        // and `binned` once for every guide pass that follows.
        primary.sort_by_key(|&i| {
            if drawings[i].pass == Pass::Picture {
                0u8
            } else {
                1u8
            }
        });

        let motion_step = primary
            .iter()
            .copied()
            .find(|&i| drawings[i].pass == Pass::Motion)
            .map(|i| drawings[i].step);

        // If a `Grey10` depth pass has a derived `Pass::Relative` consumer, read it back at full
        // 16-bit (`Finish::Grey16`) first so `Relative` stretches exact 16-bit depth, then round
        // the `Depth` buffer to 10-bit after derivation.
        let has_derived_consumer: std::collections::HashSet<usize> =
            derived.iter().map(|&(_, src)| src).collect();

        let mut frame = gpu.frame();
        let mut cache = MultiPassCache {
            bare_scene: None,
            bare_built: None,
            next_scenes: HashMap::new(),
            motion_step,
            binned: HashMap::new(),
        };

        let mut queued: Vec<(usize, kerf_gpu::Finish, kerf_gpu::QueuedOutput)> =
            Vec::with_capacity(primary.len());
        for &i in &primary {
            let drawing = drawings[i];
            let fmt = outputs[i];
            let Some(mut canvas) =
                drawing.gpu_draw_cached(&mut frame, 0, at, scale, None, Some(&mut cache))
            else {
                return results;
            };
            if drawing.pass == Pass::Motion {
                let Some(cleaned) = frame.whole_or_nothing(canvas) else {
                    return results;
                };
                canvas = cleaned;
            } else if drawing.pass == Pass::Picture {
                canvas = drawing.refine_picture_gpu(&mut frame, canvas, at);
            }
            let hdr = drawing
                .hdr
                .as_ref()
                .filter(|_| drawing.pass == Pass::Picture);
            let direct_grey = drawing.matte.is_empty() && hdr.is_none();
            let (out_pic, finish_mode) = match (fmt, hdr) {
                (PassOutput::Rgba8, Some(output)) => {
                    let sdr = frame.hdr_output(&canvas, output, false);
                    frame.release(canvas);
                    (sdr, kerf_gpu::Finish::Eight)
                }
                (PassOutput::Rgba8, None) => (canvas, kerf_gpu::Finish::Eight),
                (PassOutput::Rgba16, Some(output)) => {
                    let signal = frame.hdr_output(&canvas, output, true);
                    frame.release(canvas);
                    (signal, kerf_gpu::Finish::Signal)
                }
                (PassOutput::Rgba16, None) => (canvas, kerf_gpu::Finish::Sixteen),
                (PassOutput::Grey16, _) if direct_grey => (canvas, kerf_gpu::Finish::Grey16),
                (PassOutput::Grey10, _) if direct_grey => {
                    let mode =
                        if drawing.pass == Pass::Relative || has_derived_consumer.contains(&i) {
                            kerf_gpu::Finish::Grey16
                        } else {
                            kerf_gpu::Finish::Grey10
                        };
                    (canvas, mode)
                }
                (PassOutput::Grey16 | PassOutput::Grey10, Some(output)) => {
                    let signal = frame.hdr_output(&canvas, output, true);
                    frame.release(canvas);
                    (signal, kerf_gpu::Finish::Signal)
                }
                (PassOutput::Grey16 | PassOutput::Grey10, None) => {
                    (canvas, kerf_gpu::Finish::Sixteen)
                }
                (PassOutput::Yuv420p, Some(output))
                    if drawing.matte.is_empty() && drawing.pass != Pass::Relative =>
                {
                    let sdr = frame.hdr_output(&canvas, output, false);
                    frame.release(canvas);
                    (
                        sdr,
                        kerf_gpu::Finish::Yuv420p(kerf_gpu::YuvOutput::BT709_LIMITED),
                    )
                }
                (PassOutput::Yuv420p, None)
                    if drawing.matte.is_empty() && drawing.pass != Pass::Relative =>
                {
                    (
                        canvas,
                        kerf_gpu::Finish::Yuv420p(kerf_gpu::YuvOutput::BT709_LIMITED),
                    )
                }
                (PassOutput::Yuv420p, Some(output)) => {
                    let sdr = frame.hdr_output(&canvas, output, false);
                    frame.release(canvas);
                    (sdr, kerf_gpu::Finish::Eight)
                }
                (PassOutput::Yuv420p, None) => (canvas, kerf_gpu::Finish::Eight),
                (PassOutput::Yuv420p10, Some(output))
                    if drawing.matte.is_empty() && drawing.pass != Pass::Relative =>
                {
                    let yuv = if output.pq {
                        kerf_gpu::YuvOutput::BT2020_PQ_LIMITED
                    } else {
                        kerf_gpu::YuvOutput::BT2020_HLG_LIMITED
                    };
                    (canvas, kerf_gpu::Finish::Yuv420p10(yuv))
                }
                (PassOutput::Yuv420p10, None)
                    if drawing.matte.is_empty() && drawing.pass != Pass::Relative =>
                {
                    (
                        canvas,
                        kerf_gpu::Finish::Yuv420p10(kerf_gpu::YuvOutput::BT709_LIMITED),
                    )
                }
                (PassOutput::Yuv420p10, Some(output)) => {
                    let signal = frame.hdr_output(&canvas, output, true);
                    frame.release(canvas);
                    (signal, kerf_gpu::Finish::Signal)
                }
                (PassOutput::Yuv420p10, None) => (canvas, kerf_gpu::Finish::Sixteen),
            };
            // Encode finish + copy to staging and immediately release `out_pic` back into
            // `frame.working` so peak VRAM stays bounded to a single frame's textures.
            queued.push((i, finish_mode, frame.queue_finish(out_pic, finish_mode)));
        }

        let mut indices = Vec::with_capacity(queued.len());
        let mut modes = Vec::with_capacity(queued.len());
        let mut gpu_outputs = Vec::with_capacity(queued.len());
        for (idx, mode, out) in queued {
            indices.push(idx);
            modes.push(mode);
            gpu_outputs.push(out);
        }
        let Some(raw_bytes) = frame.read_queued(gpu_outputs) else {
            return results;
        };

        // Keep raw pre-finish bytes ONLY when a derived pass reads from a source whose own
        // finalization mutates its bytes (e.g. a matte-bearing `Ids`, or a `Grey10` depth pass
        // read back as `Grey16` before in-place 10-bit rounding).
        let mut raw_by_index: HashMap<usize, Vec<u8>> = HashMap::new();
        let mut deferred_grey10: Vec<usize> = Vec::new();
        let need_raw: std::collections::HashSet<usize> = derived
            .iter()
            .filter(|&&(_, src)| {
                drawings[src].pass == Pass::Relative || !drawings[src].matte.is_empty()
            })
            .map(|&(_, src)| src)
            .collect();
        for ((i, mode), mut bytes) in indices.into_iter().zip(modes).zip(raw_bytes) {
            if need_raw.contains(&i) {
                raw_by_index.insert(i, bytes.clone());
            }
            let fmt = outputs[i];
            match (fmt, mode) {
                (PassOutput::Rgba8, _) => drawings[i].finish_pass_bytes(&mut bytes),
                (PassOutput::Rgba16, _) => drawings[i].finish_pass_bytes16(&mut bytes),
                (PassOutput::Grey16, kerf_gpu::Finish::Grey16) => {
                    if drawings[i].pass == Pass::Relative {
                        output::stretch_grey16_in_place(&mut bytes, false);
                    }
                }
                (PassOutput::Grey10, kerf_gpu::Finish::Grey16) => {
                    if drawings[i].pass == Pass::Relative {
                        output::stretch_grey16_in_place(&mut bytes, true);
                    } else if has_derived_consumer.contains(&i) {
                        // Defer 10-bit rounding until after derived `Relative` reads full 16-bit.
                        deferred_grey10.push(i);
                    } else {
                        output::grey16_to_grey10_in_place(&mut bytes);
                    }
                }
                (PassOutput::Grey10, kerf_gpu::Finish::Grey10) => {}
                (PassOutput::Grey16 | PassOutput::Grey10, _) => {
                    drawings[i].finish_pass_bytes16(&mut bytes);
                    bytes = output::rgba16_to_grey(&bytes, fmt == PassOutput::Grey10);
                }
                (PassOutput::Yuv420p, kerf_gpu::Finish::Yuv420p(_))
                | (PassOutput::Yuv420p10, kerf_gpu::Finish::Yuv420p10(_)) => {}
                (PassOutput::Yuv420p, _) => {
                    drawings[i].finish_pass_bytes(&mut bytes);
                    bytes = output::rgba8_to_yuv420p(
                        &bytes,
                        w as u32,
                        h as u32,
                        kerf_color::Matrix::Bt709,
                        kerf_color::Range::Limited,
                    );
                }
                (PassOutput::Yuv420p10, _) => {
                    drawings[i].finish_pass_bytes16(&mut bytes);
                    let matrix = if drawings[i].hdr.is_some() && drawings[i].pass == Pass::Picture {
                        kerf_color::Matrix::Bt2020Ncl
                    } else {
                        kerf_color::Matrix::Bt709
                    };
                    bytes = output::rgba16_to_yuv420p10(
                        &bytes,
                        w as u32,
                        h as u32,
                        matrix,
                        kerf_color::Range::Limited,
                    );
                }
            }
            results[i] = Some(Frame {
                width: w as u32,
                height: h as u32,
                rgba: bytes,
            });
        }
        if !derived.is_empty() {
            let built_derived: Vec<(usize, Option<Frame>)> = derived
                .par_iter()
                .map(|&(dst, src)| {
                    let source_bytes = raw_by_index
                        .get(&src)
                        .map(Vec::as_slice)
                        .or_else(|| results[src].as_ref().map(|f| f.rgba.as_slice()));
                    let frame = source_bytes.map(|bytes| {
                        let rgba = match outputs[dst] {
                            PassOutput::Rgba8 => drawings[dst].derived_pass_bytes(bytes),
                            PassOutput::Rgba16 => drawings[dst].derived_pass_bytes16(bytes),
                            PassOutput::Grey16 => output::derived_relative_grey16(bytes, false),
                            PassOutput::Grey10 => output::derived_relative_grey16(bytes, true),
                            PassOutput::Yuv420p | PassOutput::Yuv420p10 => unreachable!(),
                        };
                        Frame {
                            width: w as u32,
                            height: h as u32,
                            rgba,
                        }
                    });
                    (dst, frame)
                })
                .collect();
            for (dst, frame) in built_derived {
                results[dst] = frame;
            }
        }
        for i in deferred_grey10 {
            if let Some(frame) = results[i].as_mut() {
                output::grey16_to_grey10_in_place(&mut frame.rgba);
            }
        }
        results
    }

    pub(super) fn gpu(&self) -> Option<&'static Gpu> {
        match self.accel {
            Accel::Never => None,
            // Built here if they are not yet, with whoever else asks meanwhile waiting too.
            Accel::Always | Accel::Settled => ready_gpu(),
            // Building the kernels takes a second or two, which a viewer should not wait for: the
            // CPU draws until they are ready.
            Accel::Auto => {
                static STARTED: Once = Once::new();
                static READY: AtomicBool = AtomicBool::new(false);
                STARTED.call_once(|| {
                    // Counted from here, so that [`gpu_settled`] never finds it between
                    // started and running.
                    let warming = Warming::begin();
                    std::thread::spawn(move || {
                        let _warming = warming;
                        READY.store(ready_gpu().is_some(), Ordering::Release);
                    });
                });
                if READY.load(Ordering::Acquire) {
                    ready_gpu()
                } else {
                    None
                }
            }
        }
    }

    /// The least of the canvas [`Self::gpu_frame_as`] goes to the GPU for at [`Accel::Auto`].
    pub(crate) fn smallest_on_gpu(&self) -> f64 {
        let plan = &self.sequences[0];
        smallest_on_gpu_of(plan.width, plan.height)
    }

    /// Why the CPU draws the frame at `at`, one line a cause; none where the GPU draws it.
    pub(crate) fn why_on_cpu(&self, at: Time, scale: f64) -> Vec<String> {
        let scale = scale.clamp(1.0 / 16.0, 1.0);
        let Some(gpu) = ready_gpu() else {
            return vec!["no GPU on this machine".to_owned()];
        };
        if self.gpu_can_draw(gpu, 0, at, scale) {
            return Vec::new();
        }
        let plan = &self.sequences[0];
        let (w, h) = output_size(plan.width, plan.height, scale);
        let mut why = Vec::new();
        if !gpu.fits(w, h) {
            why.push(format!("{w}x{h} is larger than the GPU can hold"));
        }
        if !self.gpu_can_draw_depth(gpu, plan, at, scale, None) {
            why.push("more clips in depth at once than the GPU can hold".to_owned());
        }
        for track in plan.tracks.iter().filter(|track| track.drawn(None)) {
            for shown in &track.shown {
                if !shown.shows(at) {
                    continue;
                }
                self.why_clip_on_cpu(gpu, plan, shown, at, scale, &mut why);
            }
        }
        if why.is_empty() {
            why.push("something in it has no kernel".to_owned());
        }
        why
    }

    fn why_clip_on_cpu(
        &self,
        gpu: &Gpu,
        sequence: &SequencePlan,
        shown: &Shown,
        at: Time,
        scale: f64,
        why: &mut Vec<String>,
    ) {
        if self.gpu_can_draw_clip(gpu, sequence, shown, at, scale) {
            return;
        }
        let plan = &shown.plan;
        let clip = plan.clip.id.as_str();
        if matches!(plan.source, Source::Mesh) {
            why.push(format!(
                "clip `{clip}` is a masked or effected mesh under shadows or an environment light, which the CPU draws"
            ));
            return;
        }
        let time = plan.clip.time_at(at);
        let reach = self.gpu_reach(sequence, plan, at, scale);
        let shape = self.gpu_shape(sequence, plan, at, scale, reach);
        if !gpu.fits(shape.source.0, shape.source.1) {
            why.push(format!("clip `{clip}` is larger than the GPU can hold"));
        }
        let mut named = false;
        for (index, effect) in plan.effects.iter().enumerate() {
            if self
                .gpu_ops_of(sequence, plan, (time, at, scale), &shape, Some(index))
                .is_none()
            {
                why.push(format!("clip `{clip}`: `{}` has no kernel here", effect.fx));
                named = true;
            }
        }
        if self.nests_filmed(plan, time) {
            why.push(format!(
                "clip `{clip}`: a model films a clip of its sequence, whose place the CPU leaves clear"
            ));
            named = true;
        }
        if !named && matches!(plan.source, Source::Nested { .. }) {
            why.push(format!(
                "clip `{clip}`: something in its sequence has no kernel"
            ));
        }
    }

    /// Whether the GPU would draw the frame at `at`.
    pub(crate) fn draws_on_gpu(&self, at: Time, scale: f64) -> bool {
        self.gpu()
            .is_some_and(|gpu| self.gpu_can_draw(gpu, 0, at, scale.clamp(1.0 / 16.0, 1.0)))
    }

    /// Whether the kernels can draw sequence `index` at its time `at`.
    fn gpu_can_draw(&self, gpu: &Gpu, index: usize, at: Time, scale: f64) -> bool {
        self.gpu_can_draw_of(gpu, index, at, scale, None)
    }

    fn gpu_can_draw_of(
        &self,
        gpu: &Gpu,
        index: usize,
        at: Time,
        scale: f64,
        angle: Option<&kerf_model::Id>,
    ) -> bool {
        let plan = &self.sequences[index];
        let (w, h) = output_size(plan.width, plan.height, scale);
        if !gpu.fits(w, h) || !self.gpu_can_draw_depth(gpu, plan, at, scale, angle) {
            return false;
        }
        let mut gpu_native = 0usize;
        let mut cpu_fallback = 0usize;
        for track in plan.tracks.iter().filter(|track| track.drawn(angle)) {
            for shown in &track.shown {
                if !shown.shows(at) {
                    continue;
                }
                if self.gpu_can_draw_clip(gpu, plan, shown, at, scale) {
                    if !matches!(shown.plan.source, Source::Nothing) {
                        gpu_native += 1;
                    }
                } else if self.gpu_can_fallback_clip(gpu, plan, shown, at, scale) {
                    cpu_fallback += 1;
                } else {
                    return false;
                }
            }
        }
        if self.current_pass() == Pass::Picture
            && let Some(camera) = plan.active_camera(at)
            && !camera.effects.is_empty()
        {
            let shape = Shape {
                size: (w, h),
                source: (w, h),
                to_output: Affine::IDENTITY,
                source_per: scale,
                past: None,
            };
            let time = camera.clip.time_at(at);
            if self
                .gpu_ops(plan, camera, time, at, scale, &shape)
                .is_none()
            {
                return false;
            }
        }
        // Keep single-clip CPU-only timelines on CPU (avoiding upload+readback overhead),
        // while allowing hybrid GPU+CPU execution on multi-clip frames so one CPU-only effect
        // does not demote an entire 4K/3D composition off the GPU.
        cpu_fallback == 0 || gpu_native > 0
    }

    /// Whether a clip lacking a native GPU kernel (e.g. CPU-only effect or `retime=flow`) can be
    /// rendered individually on CPU via [`Drawing::ready`] and uploaded once into a hybrid GPU
    /// frame without demoting other GPU tracks.
    fn gpu_can_fallback_clip(
        &self,
        gpu: &Gpu,
        sequence: &SequencePlan,
        shown: &Shown,
        at: Time,
        scale: f64,
    ) -> bool {
        let plan = &shown.plan;
        if matches!(
            plan.source,
            Source::Adjustment | Source::Mesh | Source::Nothing
        ) {
            return false;
        }
        let time = plan.clip.time_at(at);
        if self.nests_filmed(plan, time) {
            return false;
        }
        let reach = self.gpu_reach(sequence, plan, at, scale);
        let shape = self.gpu_shape(sequence, plan, at, scale, reach);
        let past = shape.past.as_ref().map(frame_in);
        let tall = past.map_or(f64::from(plan.size.1) * shape.source_per, |past| past.h);
        let pad = border(plan, time, tall).map_or(0, |(width, _, _)| 2 * width.ceil() as usize);
        gpu.fits(shape.source.0 + pad, shape.source.1 + pad)
    }

    /// Whether the kernels can draw what is in depth in this sequence at its time `at`. A camera's
    /// blur needs a little more room than a picture; and a light all around may read a track that does
    /// not show.
    fn gpu_can_draw_depth(
        &self,
        gpu: &Gpu,
        plan: &SequencePlan,
        at: Time,
        scale: f64,
        angle: Option<&kerf_model::Id>,
    ) -> bool {
        let tracks = || plan.tracks.iter().filter(|track| track.drawn(angle));
        let in_depth = tracks().filter(|track| {
            track
                .shown
                .iter()
                .any(|shown| shown.shows(at) && shown.plan.three_d)
        });
        let count = in_depth.count();
        if count == 0 {
            return true;
        }
        let (w, h) = output_size(plan.width, plan.height, scale);
        // Chunked depth compositing handles arbitrarily many 3D clips in bounded VRAM as long as
        // at least two stacked layer rows fit within the device's max 2D texture height.
        if count >= 2 && !gpu.fits(w, h * 2) {
            return false;
        }
        if self.current_pass() != Pass::Picture {
            return true;
        }
        let scene = three_d::Scene::at(plan, at, (w, h));
        if scene.has_aperture() && !gpu.fits(w + kerf_gpu::focus::SUMS_WIDER, h) {
            return false;
        }
        // Light by way of other surfaces is solved for and read by the CPU.
        let under_surface = |shown: &Shown| {
            shown.shows(at) && three_d::mesh::indirect::subsurface(&shown.plan, at).is_some()
        };
        if scene.indirect.amount > 0.0 || tracks().any(|t| t.shown.iter().any(under_surface)) {
            return false;
        }
        scene.environments().iter().all(|wanted| {
            plan.tracks
                .iter()
                .find(|track| track.id.as_str() == wanted)
                .and_then(|track| track.shown.iter().find(|shown| shown.shows(at)))
                .is_none_or(|shown| self.gpu_can_draw_clip(gpu, plan, shown, at, scale))
        })
    }

    /// Whether the sequence clip `plan` holds shows, at the clip's time `time`, a clip a model
    /// films, or a clip of a sequence that does: it leaves its place clear in a sequence drawn
    /// as a clip of another, which the CPU does.
    fn nests_filmed(&self, plan: &ClipPlan, time: Time) -> bool {
        let Source::Nested {
            sequence,
            map,
            angle,
        } = &plan.source
        else {
            return false;
        };
        let inner = &self.sequences[*sequence];
        let shown = map.nested_clamped(time, inner.rate, inner.duration);
        inner
            .tracks
            .iter()
            .filter(|track| track.drawn(angle.as_ref()))
            .flat_map(|track| &track.shown)
            .any(|clip| {
                clip.shows(shown)
                    && (clip.plan.filmed
                        || self.nests_filmed(&clip.plan, clip.plan.clip.time_at(shown)))
            })
    }

    fn gpu_can_draw_clip(
        &self,
        gpu: &Gpu,
        sequence: &SequencePlan,
        shown: &Shown,
        at: Time,
        scale: f64,
    ) -> bool {
        let plan = &shown.plan;
        if matches!(plan.source, Source::Adjustment) && self.current_pass() != Pass::Picture {
            return true;
        }
        // A mesh is shaded via the GPU deferred G-buffer kernel (`depth.wgsl::gbuffer`), including
        // shadows (planes + mesh BVHs), environment IBL, masks, reveal wipes, and any GPU-capable
        // post-raster effects. Only meshes carrying a CPU-only effect under shadows/IBL stay on CPU.
        if matches!(plan.source, Source::Mesh) {
            if self.current_pass() != Pass::Picture
                || self.gpu_mesh_gbuffer_eligible(sequence, shown, at, scale)
            {
                return true;
            }
            let size = output_size(sequence.width, sequence.height, scale);
            let scene = three_d::Scene::at(sequence, at, size);
            return !scene.casts_shadows() && scene.environments().is_empty();
        }
        let time = plan.clip.time_at(at);
        if let Source::Nested {
            sequence: nested,
            map,
            angle,
        } = &plan.source
        {
            let inner = &self.sequences[*nested];
            let shown = map.nested_clamped(time, inner.rate, inner.duration);
            if self.nests_filmed(plan, time)
                || !self.gpu_can_draw_of(gpu, *nested, shown, scale, angle.as_ref())
            {
                return false;
            }
        }
        let reach = self.gpu_reach(sequence, plan, at, scale);
        let shape = self.gpu_shape(sequence, plan, at, scale, reach);
        // A card behind it makes its picture larger.
        let past = shape.past.as_ref().map(frame_in);
        let tall = past.map_or(f64::from(plan.size.1) * shape.source_per, |past| past.h);
        let pad = border(plan, time, tall).map_or(0, |(width, _, _)| 2 * width.ceil() as usize);
        gpu.fits(shape.source.0 + pad, shape.source.1 + pad)
            && self
                .gpu_ops(sequence, plan, time, at, scale, &shape)
                .is_some()
    }

    /// How far past its frame a clip in depth is drawn at sequence time `at`, as the scene then sees
    /// it ([`Drawing::reach`]), for deciding where the frame is drawn before it is.
    fn gpu_reach(
        &self,
        sequence: &SequencePlan,
        plan: &ClipPlan,
        at: Time,
        scale: f64,
    ) -> Option<Reach> {
        if !plan.three_d {
            return None;
        }
        let size = output_size(sequence.width, sequence.height, scale);
        let scene = three_d::Scene::at(sequence, at, size);
        let scene = if self.current_pass() == Pass::Picture {
            scene
        } else {
            scene.bare()
        };
        self.reach(sequence, plan, at, scale, Some(&scene))
    }

    /// The numbers [`Drawing::input`] works out for a clip's picture at sequence time `at`, a
    /// generator's reaching as far past its frame as `reach` says.
    fn gpu_shape(
        &self,
        sequence: &SequencePlan,
        plan: &ClipPlan,
        at: Time,
        scale: f64,
        reach: Option<Reach>,
    ) -> Shape {
        let time = plan.clip.time_at(at);
        let canvas = output_size(sequence.width, sequence.height, scale);
        let past = match &plan.source {
            Source::Title(_) | Source::Sound(_) | Source::Drawn(_) => {
                reach.map(|reach| reach.run(time, canvas, scale))
            }
            _ => None,
        };
        let (source, per_source) = match &plan.source {
            Source::Media { .. } => {
                let factor = plan.shown * scale;
                let w = ((f64::from(plan.size.0) * factor).round() as usize).max(1);
                let h = ((f64::from(plan.size.1) * factor).round() as usize).max(1);
                ((w, h), w as f64 / f64::from(plan.size.0))
            }
            Source::Nested {
                sequence: nested, ..
            } => {
                let inner = &self.sequences[*nested];
                let size = output_size(inner.width, inner.height, scale);
                (size, size.0 as f64 / f64::from(inner.width))
            }
            Source::Solid(_) | Source::Title(_) | Source::Sound(_) | Source::Drawn(_) => {
                match (past, reach) {
                    (Some(run), Some(reach)) => (run.picture(), scale * reach.per),
                    _ => (canvas, scale),
                }
            }
            // It works on the canvas beneath it, unplaced.
            Source::Adjustment | Source::Nothing | Source::Mesh => {
                return Shape {
                    source: canvas,
                    source_per: scale,
                    size: canvas,
                    to_output: Affine::IDENTITY,
                    past: None,
                }
            }
        };
        let place = sequence.placement(plan, at).scaled(scale).to_output;
        if plan.letterboxed {
            Shape {
                source,
                source_per: per_source,
                size: canvas,
                to_output: Affine::IDENTITY,
                past: None,
            }
        } else {
            let (x, y) = past.map_or((0.0, 0.0), |run| (run.beyond.0 as f64, run.beyond.1 as f64));
            Shape {
                source,
                source_per: per_source,
                size: source,
                to_output: place
                    .then_apply(&Affine::scale(1.0 / per_source, 1.0 / per_source))
                    .then_apply(&Affine::translate(-x, -y)),
                past,
            }
        }
    }

    /// A clip's effects as kernels, or `None` when any of them has none.
    fn gpu_ops(
        &self,
        sequence: &SequencePlan,
        plan: &ClipPlan,
        time: Time,
        at: Time,
        scale: f64,
        shape: &Shape,
    ) -> Option<Vec<Op>> {
        self.gpu_ops_of(sequence, plan, (time, at, scale), shape, None)
    }

    /// [`Self::gpu_ops`] for all of a clip's effects, or for `only` the one, to say which has no kernel.
    /// `moment` is the time in the clip, the time in the sequence, and the scale.
    fn gpu_ops_of(
        &self,
        _sequence: &SequencePlan,
        plan: &ClipPlan,
        (time, _at, _scale): (Time, Time, f64),
        _shape: &Shape,
        only: Option<usize>,
    ) -> Option<Vec<Op>> {
        let mut ops = Vec::with_capacity(plan.effects.len());
        for (index, effect) in plan.effects.iter().enumerate() {
            if only.is_some_and(|only| only != index) {
                continue;
            }
            if kernel::leaves_alone(effect, time) {
                continue;
            }
            if effect.fx.as_str() != kernel::KERNEL_FX {
                return None;
            }
            match kernel::kernel_op(&effect.params) {
                kernel::KernelOp::Map => {
                    let (src, _) = kernel::resolve_fx_source(&effect.params).ok()?;
                    let _ = kernel::compile_cached(&[src]).ok()?;
                }
                kernel::KernelOp::Surface => {
                    let (src, _) = three_d::surface::resolve_surface_source(&effect.params).ok()?;
                    let _ = three_d::surface::compile_surface_cached(&[src]).ok()?;
                    continue;
                }
                _ => {}
            }
            ops.push(Op::KernelProgram {
                effect: effect.clone(),
                at: time,
            });
        }
        Some(ops)
    }

    /// Sequence `index` at its time `at`, transparent where nothing is.
    fn gpu_draw(
        &self,
        frame: &mut GpuFrame<'static>,
        index: usize,
        at: Time,
        scale: f64,
        angle: Option<&kerf_model::Id>,
    ) -> Option<GpuPicture> {
        self.gpu_draw_cached(frame, index, at, scale, angle, None)
    }

    /// Sequence `index` at its time `at`, optionally sharing 3D scene and tile-binned GPU meshes
    /// via `multi` across simultaneous AOV passes in the same [`GpuFrame`].
    fn gpu_draw_cached(
        &self,
        frame: &mut GpuFrame<'static>,
        index: usize,
        at: Time,
        scale: f64,
        angle: Option<&kerf_model::Id>,
        mut multi: Option<&mut MultiPassCache>,
    ) -> Option<GpuPicture> {
        let plan = &self.sequences[index];
        let (w, h) = output_size(plan.width, plan.height, scale);
        let pass = self.current_pass();
        let active_cam = (pass == Pass::Picture)
            .then(|| plan.active_camera(at))
            .flatten()
            .filter(|cam| !cam.effects.is_empty());
        let cam_mask = active_cam.map_or(kerf_kernel::program::InputMask::EMPTY, |cam| {
            kernel::required_inputs(&cam.effects)
        });
        if let Some(cache) = multi.as_deref_mut()
            && cam_mask.contains(kerf_kernel::program::InputMask::VELOCITY)
        {
            cache.motion_step.get_or_insert(self.step);
        }
        let mut local_multi =
            (multi.is_none() && cam_mask.needs_aov_layout()).then(|| MultiPassCache {
                bare_scene: None,
                bare_built: None,
                next_scenes: HashMap::new(),
                motion_step: cam_mask
                    .contains(kerf_kernel::program::InputMask::VELOCITY)
                    .then_some(self.step),
                binned: HashMap::new(),
            });
        let tracks = self.in_order(plan, at, scale, angle);
        let has_depth_run = tracks.iter().any(|track| track.lone_in_depth(at).is_some());
        let env_rendered =
            self.draw_sim_env_rendered(plan, at, (w, h), Some(frame.gpu()), has_depth_run);
        let mut depth = if tracks.iter().any(|track| track.in_depth(at)) {
            let cache_ref = multi.as_deref_mut().or(local_multi.as_mut());
            Some(self.gpu_depth(frame, plan, &tracks, at, scale, (w, h), cache_ref)?)
        } else {
            None
        };
        let (mut canvas, env_layer) = three_d::physics::env_cache::GpuSimEnvLayer::upload(
            frame,
            env_rendered,
            has_depth_run && depth.is_some(),
            (w as u32, h as u32),
        );
        if let Some(d) = depth.as_mut() {
            d.env = env_layer;
        }
        canvas = self.gpu_lay_tracks(
            frame,
            canvas,
            plan,
            &tracks,
            0,
            depth.as_mut(),
            (at, scale),
            (w, h),
        )?;
        if let Some(env_layer) = depth.as_mut().and_then(|d| d.env.take()) {
            env_layer.release(frame);
        }
        if let Some(camera) = active_cam {
            drop(depth);
            let depth_aov = if cam_mask.contains(kerf_kernel::program::InputMask::DEPTH) {
                let cache_ref = multi.as_deref_mut().or(local_multi.as_mut());
                Some(self.with_pass(Pass::Depth, || {
                    self.gpu_draw_cached(frame, index, at, scale, angle, cache_ref)
                })?)
            } else {
                None
            };
            let normal_aov = if cam_mask.contains(kerf_kernel::program::InputMask::NORMAL) {
                let cache_ref = multi.as_deref_mut().or(local_multi.as_mut());
                Some(self.with_pass(Pass::Normals, || {
                    self.gpu_draw_cached(frame, index, at, scale, angle, cache_ref)
                })?)
            } else {
                None
            };
            let velocity_aov = if cam_mask.contains(kerf_kernel::program::InputMask::VELOCITY) {
                let cache_ref = multi.as_deref_mut().or(local_multi.as_mut());
                let raw = self.with_pass(Pass::Motion, || {
                    self.gpu_draw_cached(frame, index, at, scale, angle, cache_ref)
                })?;
                Some(frame.whole_or_nothing(raw)?)
            } else {
                None
            };
            let ids_aov = if cam_mask.contains(kerf_kernel::program::InputMask::IDS) {
                let cache_ref = multi.or(local_multi.as_mut());
                Some(self.with_pass(Pass::Ids, || {
                    self.gpu_draw_cached(frame, index, at, scale, angle, cache_ref)
                })?)
            } else {
                None
            };
            let shape = Shape {
                size: (w, h),
                source: (w, h),
                to_output: Affine::IDENTITY,
                source_per: scale,
                past: None,
            };
            let time = camera.clip.time_at(at);
            let ops = self.gpu_ops(plan, camera, time, at, scale, &shape)?;
            let ctx = OpCtx {
                sequence: plan,
                at,
                scale,
            };
            canvas = self.run_gpu_ops_with_aovs(
                frame,
                canvas,
                &ops,
                &ctx,
                (
                    depth_aov.as_ref(),
                    normal_aov.as_ref(),
                    velocity_aov.as_ref(),
                    ids_aov.as_ref(),
                ),
            )?;
            if let Some(p) = depth_aov {
                frame.release(p);
            }
            if let Some(p) = normal_aov {
                frame.release(p);
            }
            if let Some(p) = velocity_aov {
                frame.release(p);
            }
            if let Some(p) = ids_aov {
                frame.release(p);
            }
        }
        if self.captions && pass == Pass::Picture {
            for caption in plan.captions.iter().filter(|caption| caption.shows(at)) {
                if let Some(roi) = caption_extent(caption, plan, scale, (w, h)) {
                    let key = caption_roi_key(caption, plan, scale, (w, h), roi);
                    let picture = frame
                        .image_kept(&key, || caption_on_roi(caption, plan, scale, (w, h), roi));
                    let whole = Rect::new(0.0, 0.0, f64::from(picture.w), f64::from(picture.h));
                    let placed = Affine::translate(f64::from(roi.x0), f64::from(roi.y0));
                    canvas = frame.composite(canvas, &picture, &placed, whole, 1.0, Blend::Normal);
                    frame.release(picture);
                }
            }
        }
        Some(canvas)
    }

    /// Two clips mixed by a `kernel.transition` at sequence time `at`, over `canvas`, as
    /// [`Drawing::pair`] draws them.
    fn gpu_pair(
        &self,
        frame: &mut GpuFrame<'static>,
        canvas: GpuPicture,
        (sequence, track): (&SequencePlan, &TrackPlan),
        pair: &Pair,
        mut depth: Option<&mut Depth>,
        (at, scale): (Time, f64),
    ) -> Option<GpuPicture> {
        let (w, h) = (canvas.w, canvas.h);
        let (from, to) = (&track.shown[pair.from], &track.shown[pair.to]);
        let mut side = |frame: &mut GpuFrame<'static>, shown: Option<&Shown>| {
            let empty = frame.clear(w, h);
            match shown.filter(|shown| shown.shows(at)) {
                Some(shown) => self.gpu_layer(
                    frame,
                    empty,
                    (sequence, shown),
                    depth.as_deref_mut(),
                    (at, scale),
                    Blend::Normal,
                ),
                None => Some(empty),
            }
        };
        // One clip alone: it enters from nothing, or leaves into it.
        let (outgoing, incoming) = match (pair.from == pair.to, pair.from_nothing) {
            (false, _) => (Some(from), Some(to)),
            (true, true) => (None, Some(to)),
            (true, false) => (Some(from), None),
        };
        let a = side(frame, outgoing)?;
        let b = side(frame, incoming)?;
        let p = progress(at, pair.start, pair.end) as f32;
        let audio = kernel::sequence_audio_at(sequence, at);
        // The track its `aux` names, where it reads one: a track the GPU cannot draw sends the
        // whole frame to the CPU.
        let third = match kernel::transition_track(&pair.params) {
            Some(id) => self
                .render_aux_track_gpu(frame, sequence, id, at, scale)
                .ok()?,
            None => None,
        };
        let pictures = (&a, &b, third.as_ref());
        let mixed = kernel::run_transition_gpu(frame, &pair.params, pictures, p, at, audio)?;
        frame.release(a);
        frame.release(b);
        if let Some(third) = third {
            frame.release(third);
        }
        let out = if self.is_hard() {
            let colors = [&from.plan.clip.id, &to.plan.clip.id].map(|id| self.id_color(id));
            frame.lay_hard(canvas, &mixed, &colors)?
        } else {
            // A fade from or to nothing keeps the one clip's blend mode; between two they mix normally.
            let blend = match (from.shows(at), to.shows(at)) {
                (true, false) => from.plan.blend,
                (false, true) => to.plan.blend,
                _ if pair.from == pair.to => from.plan.blend,
                _ => Blend::Normal,
            };
            let whole = Rect::new(0.0, 0.0, f64::from(w), f64::from(h));
            frame.composite(
                canvas,
                &mixed,
                &Affine::IDENTITY,
                whole,
                1.0,
                self.blend(blend),
            )
        };
        frame.release(mixed);
        Some(out)
    }

    /// A clip over `canvas` at sequence time `at` with `blend`, as [`Drawing::layer`] draws it.
    fn gpu_layer(
        &self,
        frame: &mut GpuFrame<'static>,
        canvas: GpuPicture,
        (sequence, shown): (&SequencePlan, &Shown),
        depth: Option<&mut Depth>,
        (at, scale): (Time, f64),
        blend: Blend,
    ) -> Option<GpuPicture> {
        let plan = &shown.plan;
        if !self.is_hard() || matches!(plan.source, Source::Nothing | Source::Adjustment) {
            return self.gpu_lay(frame, canvas, (sequence, shown), depth, (at, scale), blend);
        }
        let alone = frame.clear(canvas.w, canvas.h);
        let alone = self.gpu_lay(
            frame,
            alone,
            (sequence, shown),
            depth,
            (at, scale),
            Blend::Normal,
        )?;
        let out = frame.lay_hard(canvas, &alone, &[self.id_color(&plan.clip.id)])?;
        frame.release(alone);
        Some(out)
    }

    /// [`Self::gpu_layer`], with the clip covering as much of each pixel as it does.
    fn gpu_lay(
        &self,
        frame: &mut GpuFrame<'static>,
        canvas: GpuPicture,
        (sequence, shown): (&SequencePlan, &Shown),
        mut depth: Option<&mut Depth>,
        (at, scale): (Time, f64),
        blend: Blend,
    ) -> Option<GpuPicture> {
        let plan = &shown.plan;
        let clip = &plan.clip;
        if matches!(plan.source, Source::Nothing) {
            return Some(canvas);
        }
        if matches!(plan.source, Source::Adjustment) {
            if self.current_pass() != Pass::Picture {
                return Some(canvas);
            }
            let shape = self.gpu_shape(sequence, plan, at, scale, None);
            let ops = self.gpu_ops(sequence, plan, clip.time_at(at), at, scale, &shape)?;
            return self.gpu_adjust(frame, canvas, (sequence, plan, at, scale), &ops);
        }
        let blend = self.blend(blend);
        let size = (canvas.w, canvas.h);
        if matches!(plan.source, Source::Mesh) {
            if self.gpu_mesh_gbuffer_eligible(sequence, shown, at, scale)
                && let Some(depth) = depth.as_deref_mut()
            {
                let Some((drawn, opacity)) =
                    self.gpu_mesh_shade(frame, sequence, shown, depth, (at, scale), size, None)?
                else {
                    return Some(canvas);
                };
                let whole = Rect::new(0.0, 0.0, f64::from(size.0), f64::from(size.1));
                let over =
                    frame.composite(canvas, &drawn, &Affine::IDENTITY, whole, opacity, blend);
                frame.release(drawn);
                return Some(over);
            }
            // Drawn on the CPU, as the scene sees it, and laid over what is there.
            let moment = Moment {
                at,
                scale,
                scene: depth.as_deref().map(|depth| &depth.scene),
                clears: false,
                radiance: false,
            };
            let Some(mesh) =
                self.mesh(sequence, shown, &moment, (size.0 as usize, size.1 as usize))
            else {
                return Some(canvas);
            };
            let drawn = frame.image(&mesh.picture);
            let whole = Rect::new(0.0, 0.0, f64::from(size.0), f64::from(size.1));
            let over = frame.composite(
                canvas,
                &drawn,
                &Affine::IDENTITY,
                whole,
                mesh.opacity,
                blend,
            );
            frame.release(drawn);
            return Some(over);
        }
        if let (true, Some(depth)) = (plan.three_d, depth) {
            let ready = match depth.ready.iter().position(|(id, _)| *id == clip.id) {
                Some(place) => Some(depth.ready.swap_remove(place).1),
                None => {
                    let scene = Some(&depth.scene);
                    self.gpu_ready(frame, sequence, shown, (at, scale), size, scene)?
                }
            };
            // Media that cannot be read draws nothing, as on the CPU.
            let Some(ready) = ready else {
                return Some(canvas);
            };
            let drawn = self.gpu_project(frame, depth, plan, &ready, size, None)?;
            let whole = Rect::new(0.0, 0.0, f64::from(size.0), f64::from(size.1));
            let canvas = frame.composite(
                canvas,
                &drawn,
                &Affine::IDENTITY,
                whole,
                ready.opacity,
                blend,
            );
            frame.release(drawn);
            frame.release(ready.picture);
            return Some(canvas);
        }
        let Some(ready) = self.gpu_ready(frame, sequence, shown, (at, scale), size, None)? else {
            return Some(canvas);
        };
        let whole = Rect::new(
            0.0,
            0.0,
            f64::from(ready.picture.w),
            f64::from(ready.picture.h),
        );
        let kept = ready.crop.unwrap_or(whole);
        // A picture that moves while its shutter is open is smeared over where it goes; a pass,
        // which says one thing of each pixel, is not.
        let smeared = (self.current_pass() == Pass::Picture)
            .then(|| sequence.smeared(plan, &ready.placement, scale, kept))
            .flatten();
        let canvas = match smeared {
            Some(places) => {
                frame.smeared(canvas, &ready.picture, &places, kept, ready.opacity, blend)
            }
            None if self.current_pass() == Pass::Picture => frame.composite_ewa(
                canvas,
                &ready.picture,
                &ready.placement.to_output,
                kept,
                ready.opacity,
                blend,
            ),
            None => frame.composite(
                canvas,
                &ready.picture,
                &ready.placement.to_output,
                kept,
                ready.opacity,
                blend,
            ),
        };
        frame.release(ready.picture);
        Some(canvas)
    }

    /// How the clips in depth of `tracks` are seen and lit at `at`, with their pictures ready when a
    /// light casts shadows, and only then, and the pictures of the lights all around.
    #[expect(
        clippy::too_many_arguments,
        reason = "GPU depth setup threads frame, sequence, tracks, timing, canvas size, and optional multi-pass cache"
    )]
    fn gpu_depth<'c>(
        &self,
        frame: &mut GpuFrame<'static>,
        plan: &SequencePlan,
        tracks: &[&TrackPlan],
        at: Time,
        scale: f64,
        size: (usize, usize),
        mut multi: Option<&'c mut MultiPassCache>,
    ) -> Option<Depth<'c>> {
        let scene = if self.current_pass() == Pass::Picture {
            let full = three_d::Scene::at(plan, at, size);
            if let Some(cache) = multi.as_deref_mut()
                && cache.bare_scene.is_none()
            {
                cache.bare_scene = Some(full.bare_clone());
            }
            full
        } else if let Some(cache) = multi.as_deref_mut() {
            if let Some(bare) = &cache.bare_scene {
                bare.bare_clone()
            } else {
                let bare = three_d::Scene::at(plan, at, size).bare();
                cache.bare_scene = Some(bare.bare_clone());
                bare
            }
        } else {
            three_d::Scene::at(plan, at, size).bare()
        };
        let canvas = (size.0 as u32, size.1 as u32);
        // Pre-register every showing 3D clip in deterministic track order so simultaneous passes
        // (`Picture`, `Ids`, `Depth`, `Relative`, `Normals`, `Motion`) assign identical `clip_id`
        // integers and hit the exact same cached `BinnedMeshes` entries.
        let mut depth_numbers: Vec<kerf_model::Id> = Vec::new();
        for shown in tracks
            .iter()
            .flat_map(|track| &track.shown)
            .filter(|shown| {
                shown.shows(at)
                    && shown.plan.three_d
                    && !matches!(shown.plan.source, Source::Nothing | Source::Adjustment)
            })
        {
            if !depth_numbers.iter().any(|id| id == &shown.plan.clip.id) {
                depth_numbers.push(shown.plan.clip.id.clone());
            }
        }
        let number_of = |numbers: &mut Vec<kerf_model::Id>, id: &kerf_model::Id| -> u32 {
            numbers
                .iter()
                .position(|known| known == id)
                .unwrap_or_else(|| {
                    numbers.push(id.clone());
                    numbers.len() - 1
                }) as u32
        };
        let mut distances = Vec::new();
        let mut ready: Vec<(kerf_model::Id, GpuReady)> = Vec::new();
        let mut casters = Vec::new();
        let mut mesh_casters = Vec::new();
        if scene.casts_shadows() {
            for shown in tracks
                .iter()
                .flat_map(|track| &track.shown)
                .filter(|shown| {
                    shown.shows(at)
                        && shown.plan.three_d
                        && !matches!(shown.plan.source, Source::Nothing | Source::Adjustment)
                })
            {
                if matches!(shown.plan.source, Source::Mesh) {
                    let placement = plan.placement(&shown.plan, at).scaled(scale);
                    let time = placement.time();
                    let opacity = number(&param(&shown.plan.clip, "opacity").value_at(time)) as f32;
                    if opacity <= 0.0 {
                        continue;
                    }
                    let number = number_of(&mut depth_numbers, &shown.plan.clip.id);
                    let standing_mesh =
                        three_d::mesh::Standing::of(&scene, &shown.plan, &placement, opacity);
                    mesh_casters.push(standing_mesh.to_gpu_caster(scene.camera_eye(), number));
                    continue;
                }
                let Some(one) =
                    self.gpu_ready(frame, plan, shown, (at, scale), canvas, Some(&scene))?
                else {
                    continue;
                };
                let time = one.placement.time();
                let (pw, ph) = (f64::from(one.picture.w), f64::from(one.picture.h));
                let plane = three_d::Plane::of(&scene, &shown.plan, (pw, ph), &one.placement);
                let height = size.1 as f64;
                let deep = three_d::depth_of(&shown.plan, time, height);
                let bevel = three_d::bevel_of(&shown.plan, time, height);
                let round = three_d::bevel_is_round(&shown.plan);
                let number = number_of(&mut depth_numbers, &shown.plan.clip.id);
                let crop = one.crop.unwrap_or_else(|| Rect::new(0.0, 0.0, pw, ph));
                let distance = if bevel > 0.0 {
                    let width = bevel / plane.pixel_size();
                    let distance = gpu_distance(frame, &one.picture, crop, width, plane.stretch())?;
                    distances.push((shown.plan.clip.id.clone(), distance.clone()));
                    Some(distance)
                } else {
                    None
                };
                // One stand-in to each way its outline is taken in, as few as a bevel makes of them.
                let mut by_inset: Vec<(f64, Vec<kerf_gpu::depth::Plane>)> = Vec::new();
                for (plane, inset) in scene.casting_planes(&plane, deep, (bevel, round)) {
                    match by_inset.iter_mut().find(|(kept, _)| *kept == inset) {
                        Some((_, planes)) => planes.push(plane),
                        None => by_inset.push((inset, vec![plane])),
                    }
                }
                let place = ready.len();
                for (inset, planes) in by_inset {
                    let taken_in = match (&distance, inset > 0.0) {
                        (Some(distance), true) => {
                            let eroded = frame.eroded(&one.picture, distance, inset as f32)?;
                            Some(eroded)
                        }
                        _ => None,
                    };
                    casters.push((number, planes, crop, place, taken_in));
                }
                ready.push((shown.plan.clip.id.clone(), one));
            }
        }
        let mut around = Vec::new();
        for (light, wanted) in scene.environments_by_light() {
            let shown = plan
                .tracks
                .iter()
                .find(|track| track.id.as_str() == wanted)
                .and_then(|track| track.shown.iter().find(|shown| shown.shows(at)));
            let Some(shown) = shown else {
                continue;
            };
            if let Some(one) =
                self.gpu_ready_inner(frame, plan, shown, (at, scale), canvas, None, false)?
            {
                around.push((light, one.picture));
            }
        }
        let standing: Vec<kerf_gpu::depth::Caster<'_>> = casters
            .iter()
            .map(|(clip, planes, crop, place, taken_in)| {
                let one = &ready[*place].1;
                kerf_gpu::depth::Caster {
                    clip: *clip,
                    picture: taken_in.as_ref().unwrap_or(&one.picture),
                    opaque: one.opaque && taken_in.is_none(),
                    opacity: one.opacity,
                    crop: edges(*crop),
                    planes: planes.clone(),
                }
            })
            .collect();
        let environments: Vec<kerf_gpu::depth::Environment<'_>> = around
            .iter()
            .map(|(light, picture)| kerf_gpu::depth::Environment {
                light: *light,
                picture,
            })
            .collect();
        let built = if self.current_pass() != Pass::Picture
            && let Some(cache) = multi.as_deref_mut()
        {
            if let Some(cached) = &cache.bare_built {
                cached.clone()
            } else {
                let b = frame.depth_scene(&scene.seen(), &[], &[], &[])?;
                cache.bare_built = Some(b.clone());
                b
            }
        } else {
            frame.depth_scene(
                &scene.seen_with_materials(&depth_numbers),
                &standing,
                &environments,
                &mesh_casters,
            )?
        };
        drop(standing);
        drop(environments);
        for (_, picture) in around {
            frame.release(picture);
        }
        for (.., taken_in) in casters {
            if let Some(picture) = taken_in {
                frame.release(picture);
            }
        }
        Some(Depth {
            scene,
            built,
            ready,
            numbers: depth_numbers,
            distances,
            depths: None,
            multi,
            env: None,
        })
    }

    /// A clip in depth, as `ready` has it, on a picture of `size`, transparent around it, out of focus
    /// as far as the camera has it.
    fn gpu_project(
        &self,
        frame: &mut GpuFrame<'static>,
        depth: &mut Depth,
        plan: &ClipPlan,
        ready: &GpuReady,
        size: (u32, u32),
        depths: Option<kerf_gpu::depth::Depths>,
    ) -> Option<GpuPicture> {
        let (pw, ph) = (f64::from(ready.picture.w), f64::from(ready.picture.h));
        let number = depth.number(&plan.clip.id);
        let depths = depths.or_else(|| {
            depth.scene.has_aperture().then(|| {
                depth
                    .depths
                    .get_or_insert_with(|| frame.depths(size))
                    .clone()
            })
        });
        let scene = &depth.scene;
        let time = ready.placement.time();
        let plane = three_d::Plane::of(scene, plan, (pw, ph), &ready.placement);
        let smaller = three_d::read_smaller(scene, &plane, (pw, ph)).map(|by| {
            let (sw, sh) = three_d::smaller_size((pw, ph), by);
            let empty = frame.clear(sw as u32, sh as u32);
            let whole = Rect::new(0.0, 0.0, pw, ph);
            let small = frame.composite(
                empty,
                &ready.picture,
                &Affine::scale(by, by),
                whole,
                1.0,
                Blend::Normal,
            );
            (small, by)
        });
        let height = f64::from(size.1);
        let deep = three_d::depth_of(plan, time, height);
        let bevel = three_d::bevel_of(plan, time, height);
        let crop = ready.crop.unwrap_or_else(|| Rect::new(0.0, 0.0, pw, ph));
        let by = smaller.as_ref().map_or(1.0, |(_, by)| *by);
        let reading = smaller.as_ref().map_or(&ready.picture, |(small, _)| small);
        // In the pixels it is read at.
        let per = plane.pixel_size() / by;
        let distance = if bevel > 0.0 {
            let kept = depth
                .distances
                .iter()
                .find(|(id, _)| *id == plan.clip.id && by == 1.0)
                .map(|(_, distance)| distance.clone());
            let read_crop = Rect::new(crop.x * by, crop.y * by, crop.w * by, crop.h * by);
            Some(match kept {
                Some(distance) => distance,
                None => gpu_distance(frame, reading, read_crop, bevel / per, plane.stretch())?,
            })
        } else {
            None
        };
        let drawn = frame.project(
            &depth.built,
            &kerf_gpu::depth::Project {
                picture: reading,
                by: by as f32,
                clip: number,
                plane: scene.plane_for_gpu(&plane),
                back: (deep > 0.0).then(|| (scene.back_for_gpu(&plane, deep), ready.opaque)),
                crop: edges(crop),
                bevel: distance.as_ref().map(|distance| kerf_gpu::depth::Bevel {
                    distance,
                    width: (bevel / per) as f32,
                    depth: (deep / per) as f32,
                    round: three_d::bevel_is_round(plan),
                    stretch: plane.stretch() as f32,
                    least_steps: three_d::bevel_steps(deep / per) as f32,
                }),
            },
            size,
            depths.as_ref(),
        );
        if let Some((small, _)) = smaller {
            frame.release(small);
        }
        match (drawn, depths) {
            (Some(drawn), Some(depths)) if scene.has_aperture() => {
                gpu_out_of_focus(frame, scene, drawn, &depths, false)
            }
            (drawn, _) => drawn,
        }
    }

    /// True when a `Source::Mesh` clip can be rasterized and shaded on the GPU:
    /// - `Pass::Picture`: via the GPU compute 3D rasterizer (`raster_lit`) for solids/flat glTFs or
    ///   the tight-cropped G-buffer kernel (`gbuffer`) for textured glTFs, including GPU masks,
    ///   reveal wipes, and GPU-capable post-raster effects.
    /// - AI guide passes (`Ids`, `Depth`, `Relative`, `Normals`, `Clay`, and `Motion`, including
    ///   `physics=dynamic` rigid bodies): directly via the GPU compute 3D rasterizer (`raster_guide`).
    fn gpu_mesh_gbuffer_eligible(
        &self,
        sequence: &SequencePlan,
        shown: &Shown,
        at: Time,
        scale: f64,
    ) -> bool {
        let plan = &shown.plan;
        match self.current_pass() {
            Pass::Picture => {
                if plan.effects.is_empty() {
                    return true;
                }
                let time = plan.clip.time_at(at);
                let shape = self.gpu_shape(sequence, plan, at, scale, None);
                self.gpu_ops(sequence, plan, time, at, scale, &shape)
                    .is_some()
            }
            Pass::Ids
            | Pass::Depth
            | Pass::Relative
            | Pass::Normals
            | Pass::Clay
            | Pass::Motion => true,
            Pass::Cue => false,
        }
    }

    /// Rasterize one or more GPU-rasterizable 3D meshes in a single lock-free tile-binned
    /// 2×2 MSAA compute pass for the active `self.current_pass()` (`Picture`, `Ids`, `Depth`, `Relative`,
    /// `Normals`, `Clay`, or `Motion`).
    #[expect(
        clippy::too_many_arguments,
        reason = "GPU mesh rasterization threads frame, sequence, depth scene, mesh specs, timing, size, and optional depth target"
    )]
    fn gpu_raster_meshes(
        &self,
        frame: &mut GpuFrame<'static>,
        sequence: &SequencePlan,
        depth: &mut Depth<'_>,
        specs: &[(&ClipPlan, Placement, u32)],
        (at, scale): (Time, f64),
        size: (u32, u32),
        depths: Option<&kerf_gpu::depth::Depths>,
        ink: Option<(f32, [f32; 4])>,
    ) -> Option<Option<GpuPicture>> {
        let canvas_usize = (size.0 as usize, size.1 as usize);
        let bin_step = if self.current_pass() == Pass::Motion {
            Some(self.step)
        } else {
            depth.multi.as_deref().and_then(|cache| cache.motion_step)
        };
        let cache_key = depth.multi.as_ref().map(|_| {
            (
                specs.iter().map(|(_, _, id)| *id).collect::<Vec<u32>>(),
                bin_step.map(Time::flicks),
            )
        });

        let cached_bin = cache_key
            .as_ref()
            .and_then(|key| depth.multi.as_deref()?.binned.get(key).cloned());
        let binned = match cached_bin {
            Some(Some(binned)) => binned,
            Some(None) => return Some(None),
            None => {
                let use_shared = depth.multi.is_none() && self.sharing.is_some();
                let next_placements: Option<Vec<Placement>> = bin_step.map(|step| {
                    specs
                        .iter()
                        .map(
                            |(plan, placement, _)| match sequence.moving(plan, at, scale) {
                                Some(moving) => {
                                    let (there, moved) = moving.to(at + step);
                                    there.with(moved.then_apply(&placement.to_output))
                                }
                                None => *placement,
                            },
                        )
                        .collect()
                });
                let has_multi = depth.multi.is_some();
                let owned_next: Option<three_d::Scene>;
                let next_scene_ref: Option<&three_d::Scene> = match bin_step {
                    Some(step) => {
                        if let Some(cache) = depth.multi.as_deref_mut() {
                            let entry =
                                cache.next_scenes.entry(step.flicks()).or_insert_with(|| {
                                    three_d::Scene::ahead(sequence, at, step, canvas_usize)
                                });
                            Some(&*entry)
                        } else {
                            owned_next =
                                Some(three_d::Scene::ahead(sequence, at, step, canvas_usize));
                            owned_next.as_ref()
                        }
                    }
                    None => None,
                };
                let include_surface =
                    self.current_pass() == Pass::Picture || use_shared || has_multi;
                let clip_ids: Vec<u32> = specs.iter().map(|(_, _, id)| *id).collect();
                let pack = || {
                    three_d::mesh::pack_gpu_tris(
                        &depth.scene,
                        specs,
                        canvas_usize,
                        next_scene_ref.zip(next_placements.as_deref()),
                        include_surface,
                        false,
                    )
                };
                let packed = if use_shared {
                    self.shared_packed_tris(
                        sequence,
                        (at, scale),
                        canvas_usize,
                        bin_step.map(Time::flicks),
                        clip_ids,
                        pack,
                    )
                } else {
                    std::sync::Arc::new(pack())
                };
                let built = if packed.tris.is_empty() {
                    None
                } else {
                    Some(frame.bin_meshes(
                        &packed.tris,
                        packed.stride,
                        size,
                        (packed.tile_shift, packed.max_nodes),
                        packed.textures.as_ref().map(|t| (t.words(), t.cache_key())),
                        &packed.part_materials,
                    )?)
                };
                if let (Some(cache), Some(key)) = (depth.multi.as_deref_mut(), cache_key) {
                    cache.binned.insert(key, built.clone());
                }
                match built {
                    Some(binned) => binned,
                    None => return Some(None),
                }
            }
        };

        let drawn = match self.current_pass() {
            Pass::Picture => {
                if let Some((ink_px, ink_color)) = ink {
                    let raw_depths = depths.map(|_| frame.depths(size));
                    let lit = frame.raster_lit(&binned, &depth.built, raw_depths.as_ref())?;
                    let normals = frame.raster_guide(
                        &binned,
                        &depth.scene.seen(),
                        kerf_gpu::depth::GuideMode::Normals,
                        &[],
                        None,
                    )?;
                    let inked = frame.ink_contour(&lit, Some(&normals), ink_px, ink_color)?;
                    if let (Some(raw), Some(dst)) = (raw_depths, depths) {
                        frame.dilate_depth(&inked, &raw, dst, ink_px)?;
                        frame.release_depths(raw);
                    }
                    frame.release(lit);
                    frame.release(normals);
                    inked
                } else {
                    frame.raster_lit(&binned, &depth.built, depths)?
                }
            }
            Pass::Ids => {
                let max_id = specs
                    .iter()
                    .map(|(_, _, clip_id)| *clip_id as usize)
                    .max()
                    .unwrap_or(0);
                let mut id_colors = vec![[0.0f32; 4]; max_id + 1];
                for (plan, _, clip_id) in specs {
                    id_colors[*clip_id as usize] = self.id_color(&plan.clip.id);
                }
                frame.raster_guide(
                    &binned,
                    &depth.scene.seen(),
                    kerf_gpu::depth::GuideMode::Ids { hard: true },
                    &id_colors,
                    depths,
                )?
            }
            Pass::Depth | Pass::Relative => frame.raster_guide(
                &binned,
                &depth.scene.seen(),
                kerf_gpu::depth::GuideMode::Depth {
                    near_unit: depth.scene.near_unit(),
                },
                &[],
                depths,
            )?,
            Pass::Normals => frame.raster_guide(
                &binned,
                &depth.scene.seen(),
                kerf_gpu::depth::GuideMode::Normals,
                &[],
                depths,
            )?,
            Pass::Clay => frame.raster_guide(
                &binned,
                &depth.scene.seen(),
                kerf_gpu::depth::GuideMode::Clay,
                &[],
                depths,
            )?,
            Pass::Cue => return None,
            Pass::Motion => {
                let step = self.step;
                let owned_next: Option<three_d::Scene>;
                let next_scene: &three_d::Scene = if let Some(cache) = depth.multi.as_deref_mut() {
                    cache
                        .next_scenes
                        .entry(step.flicks())
                        .or_insert_with(|| three_d::Scene::ahead(sequence, at, step, canvas_usize))
                } else {
                    owned_next = Some(three_d::Scene::ahead(sequence, at, step, canvas_usize));
                    owned_next.as_ref()?
                };
                let (next_focal, next_center) = next_scene.camera_projection();
                let height = f64::from(size.1) * self.kept;
                frame.raster_guide(
                    &binned,
                    &depth.scene.seen(),
                    kerf_gpu::depth::GuideMode::Motion {
                        next_focal,
                        next_center,
                        next_near: next_scene.camera_near(),
                        most_motion: three_d::motion_max(height),
                    },
                    &[],
                    depths,
                )?
            }
        };
        Some(Some(drawn))
    }

    /// Rasterize and shade a single mesh clip on the GPU (via lock-free compute rasterization for
    /// solids/flat glTFs and all AI guide passes, or via tight-cropped DoD G-buffer for textured
    /// glTFs), with full lights, plane + mesh BVH shadows, environment IBL, optional depth-of-field
    /// blur, reveal wipes, masks, and GPU effects.
    #[expect(
        clippy::too_many_arguments,
        reason = "GPU mesh shading threads frame, sequence, clip, depth scene, timing, size, and optional depth target"
    )]
    fn gpu_mesh_shade(
        &self,
        frame: &mut GpuFrame<'static>,
        sequence: &SequencePlan,
        shown: &Shown,
        depth: &mut Depth,
        (at, scale): (Time, f64),
        size: (u32, u32),
        depths: Option<kerf_gpu::depth::Depths>,
    ) -> Option<Option<(GpuPicture, f32)>> {
        let plan = &shown.plan;
        let clip = &plan.clip;
        let placement = sequence.placement(plan, at).scaled(scale);
        let time = placement.time();
        let opacity = number(&param(clip, "opacity").value_at(time)) as f32;
        if opacity <= 0.0 {
            return Some(None);
        }
        let number = depth.number(&clip.id);
        let depths = depths.or_else(|| {
            depth.scene.has_aperture().then(|| {
                depth
                    .depths
                    .get_or_insert_with(|| frame.depths(size))
                    .clone()
            })
        });
        let ink_opt = (self.current_pass() == Pass::Picture)
            .then(|| three_d::mesh::clip_ink(plan, time, f64::from(size.1)))
            .flatten();
        let max_storage = frame.gpu().max_storage_buffer_binding_size();
        let is_picture = self.current_pass() == Pass::Picture;
        let use_gpu_raster = three_d::mesh::can_gpu_raster(
            plan,
            time,
            is_picture,
            is_picture && ink_opt.is_none(),
            max_storage,
        );
        let drawn = if use_gpu_raster {
            let Some(drawn) = self.gpu_raster_meshes(
                frame,
                sequence,
                depth,
                &[(plan, placement, number)],
                (at, scale),
                size,
                depths.as_ref(),
                ink_opt,
            )?
            else {
                return Some(None);
            };
            Some(drawn)
        } else {
            if !is_picture || !three_d::mesh::can_gpu_gbuffer(&depth.scene, plan, time) {
                return None;
            }
            let Some(cropped) = three_d::mesh::draw_gbuffer(
                &depth.scene,
                plan,
                &placement,
                (size.0 as usize, size.1 as usize),
            ) else {
                return Some(None);
            };
            if let Some((ink_px, ink_color)) = ink_opt {
                let raw_depths = depths.as_ref().map(|_| frame.depths(size));
                let lit = frame.shade_gbuffer(
                    &depth.built,
                    &cropped.albedo,
                    &cropped.gbuf,
                    cropped.origin,
                    number,
                    size,
                    raw_depths.as_ref(),
                )?;
                let inked = frame.ink_contour(&lit, None, ink_px, ink_color)?;
                if let (Some(raw), Some(dst)) = (raw_depths, depths.as_ref()) {
                    frame.dilate_depth(&inked, &raw, dst, ink_px)?;
                    frame.release_depths(raw);
                }
                frame.release(lit);
                Some(inked)
            } else {
                frame.shade_gbuffer(
                    &depth.built,
                    &cropped.albedo,
                    &cropped.gbuf,
                    cropped.origin,
                    number,
                    size,
                    depths.as_ref(),
                )
            }
        };
        let mut drawn = match (drawn, depths) {
            (Some(drawn), Some(depths)) if depth.scene.has_aperture() => {
                gpu_out_of_focus(frame, &depth.scene, drawn, &depths, true)
            }
            (drawn, _) => drawn,
        }?;
        if !clip.masks.is_empty() {
            let frame_size = (f64::from(plan.size.0), f64::from(plan.size.1));
            let specs = gpu_mask_specs(&clip.masks, frame_size, scale, time, (0.0, 0.0));
            if !specs.is_empty() {
                drawn = frame.mask(drawn, &specs)?;
            }
        }
        if self.current_pass() == Pass::Picture && !plan.effects.is_empty() {
            let shape = self.gpu_shape(sequence, plan, at, scale, None);
            let ops = self.gpu_ops(sequence, plan, time, at, scale, &shape)?;
            if !ops.is_empty() {
                let ctx = OpCtx {
                    sequence,
                    at,
                    scale,
                };
                drawn = self.run_gpu_ops_ctx(frame, drawn, &ops, &ctx)?;
            }
        }
        Some(Some((drawn, opacity)))
    }

    /// `tracks` from `tracks[from]` up over `canvas`, which has those under it, as
    /// [`Drawing::lay_tracks`] lays them. A run of clips in depth with clips that hide them is
    /// always given the canvas without those, which here costs less than reading their pictures
    /// back to learn whether any of the run shows through one: where none does it changes
    /// nothing (`by_depth.wgsl`).
    #[expect(
        clippy::too_many_arguments,
        reason = "laying tracks threads frame, canvas, sequence, tracks, where to start, depth scene, timing, and size"
    )]
    fn gpu_lay_tracks(
        &self,
        frame: &mut GpuFrame<'static>,
        mut canvas: GpuPicture,
        plan: &SequencePlan,
        tracks: &[&TrackPlan],
        from: usize,
        mut depth: Option<&mut Depth>,
        (at, scale): (Time, f64),
        size: (usize, usize),
    ) -> Option<GpuPicture> {
        let steps = {
            let moment = Moment {
                at,
                scale,
                scene: depth.as_deref().map(|depth| &depth.scene),
                clears: false,
                radiance: false,
            };
            self.steps(
                plan,
                tracks,
                from,
                &moment,
                depth.as_deref().is_some_and(|d| d.env.is_some()),
            )
        };
        // Whether a step after `after` wants the canvas as it was before step `kept`.
        let wanted = |kept: usize, after: usize| {
            steps[after + 1..]
                .iter()
                .any(|step| step.kept_from == Some(kept))
        };
        let mut kept: Vec<Option<GpuPicture>> = steps.iter().map(|_| None).collect();
        for (index, step) in steps.iter().enumerate() {
            if wanted(index, index) {
                kept[index] = Some(frame.copy(&canvas));
            }
            let Some(depth) = depth
                .as_deref_mut()
                .filter(|_| !step.crossing.run.is_empty())
            else {
                canvas = self.gpu_render_track(
                    frame,
                    canvas,
                    plan,
                    tracks[step.first],
                    depth.as_deref_mut(),
                    (at, scale),
                    size,
                )?;
                continue;
            };
            let without = match step.hidden.is_empty() && !step.env_hides {
                true => None,
                false => {
                    let (under, from) = match step.kept_from {
                        Some(from) => {
                            // The last to want it has it, and any before that one a copy of it.
                            let under = match wanted(from, index) {
                                true => kept[from].as_ref().map(|kept| frame.copy(kept)),
                                false => kept[from].take(),
                            };
                            (under?, steps[from].first)
                        }
                        None => (frame.clear(canvas.w, canvas.h), 0),
                    };
                    let saved_env = depth.env.take();
                    let rendered = self.gpu_lay_tracks(
                        frame,
                        under,
                        plan,
                        &step.under(tracks),
                        from,
                        Some(&mut *depth),
                        (at, scale),
                        size,
                    );
                    depth.env = saved_env;
                    Some(rendered?)
                }
            };
            canvas = self.gpu_crossing(
                frame,
                canvas,
                plan,
                &step.crossing,
                depth,
                (at, scale),
                without.as_ref(),
            )?;
            if let Some(without) = without {
                frame.release(without);
            }
        }
        for kept in kept.into_iter().flatten() {
            frame.release(kept);
        }
        Some(canvas)
    }

    /// True when a `Source::Mesh` clip can be merged into a single unified GPU 3D raster pass (or
    /// occlusion-exact G-buffer bin) alongside other opaque normal-blended meshes in a crossing run.
    fn gpu_mesh_batchable(&self, sequence: &SequencePlan, shown: &Shown, at: Time) -> bool {
        if self.current_pass() == Pass::Picture && self.is_hard() {
            return false;
        }
        let plan = &shown.plan;
        if !matches!(plan.source, Source::Mesh)
            || (self.current_pass() == Pass::Picture && plan.blend != Blend::Normal)
            || !plan.clip.masks.is_empty()
            || (self.current_pass() == Pass::Picture
                && kernel::has_non_surface_effects(&plan.effects))
        {
            return false;
        }
        let time = sequence.placement(plan, at).time();
        if self.current_pass() == Pass::Picture
            && three_d::mesh::clip_ink(plan, time, 1.0).is_some()
        {
            return false;
        }
        let opacity = number(&param(&plan.clip, "opacity").value_at(time)) as f32;
        opacity >= 1.0 - 1e-6
    }

    /// Clips in depth that cross, each cut where it meets another, over `canvas`.
    ///
    /// - Opaque normal-blended GPU-rasterizable 3D meshes in a crossing run collapse into ONE
    ///   lock-free tile-binned 2×2 MSAA GPU raster pass (`raster_lit` / `raster_guide`),
    ///   avoiding CPU rasterization and G-buffer upload while handling multi-mesh silhouettes at
    ///   subsample resolution.
    /// - Textured/vertex-colored glTF meshes in `Pass::Picture` pack into occlusion-exact G-buffer
    ///   bins via `draw_gbuffer_bins`.
    /// - Runs still exceeding a single stacked GPU batch (e.g. >28 4K or >32 1080p layers) are
    ///   merged in bounded-VRAM chunks using carried nearest-depth output.
    /// - The clips that hide those of the run ([`Drawing::crossing_run`]) are laid with them and
    ///   drawn by none, so a run with any goes down in one batch, each mesh a layer of it or the
    ///   meshes drawn together one. One too long for a batch goes to the CPU. `without` is the
    ///   canvas without them, over which what shows through one of them is seen
    ///   ([`three_d::composite_by_depth`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "a crossing threads frame, canvas, sequence, the run, depth scene, timing, and the canvas without what hides"
    )]
    fn gpu_crossing(
        &self,
        frame: &mut GpuFrame<'static>,
        canvas: GpuPicture,
        sequence: &SequencePlan,
        crossing: &Crossing,
        depth: &mut Depth,
        (at, scale): (Time, f64),
        without: Option<&GpuPicture>,
    ) -> Option<GpuPicture> {
        let (run, hides) = (crossing.run.as_slice(), crossing.hides.as_slice());
        let size = (canvas.w, canvas.h);
        let max_dim = frame.gpu().max_texture_dimension();
        let max_rows = (max_dim / size.1.max(1)).max(1) as usize;
        let max_cols = if depth.scene.has_aperture() {
            1usize
        } else {
            (max_dim / size.0.max(1)).max(1) as usize
        };
        let max_batch = kerf_gpu::depth::MOST_LAYERS.min((max_cols * max_rows).max(2));

        let mut gpu_raster_specs: Vec<(&ClipPlan, Placement, u32)> = Vec::new();
        let mut mesh_bins: Vec<three_d::mesh::BatchedGbuffer> = Vec::new();
        let remaining_owned: Vec<&Shown>;
        let active_run: &[&Shown] = if !depth.scene.has_aperture()
            && run
                .iter()
                .filter(|shown| self.gpu_mesh_batchable(sequence, shown, at))
                .count()
                >= 2
        {
            let mut cpu_gbuf_specs = Vec::new();
            let mut others = Vec::new();
            let require_fit = self.current_pass() == Pass::Picture;
            let max_storage = frame.gpu().max_storage_buffer_binding_size();
            for &shown in run {
                if self.gpu_mesh_batchable(sequence, shown, at) {
                    let placement = sequence.placement(&shown.plan, at).scaled(scale);
                    let clip_id = depth.number(&shown.plan.clip.id);
                    if three_d::mesh::can_gpu_raster(
                        &shown.plan,
                        placement.time(),
                        require_fit,
                        require_fit,
                        max_storage,
                    ) {
                        gpu_raster_specs.push((&shown.plan, placement, clip_id));
                    } else if require_fit
                        && three_d::mesh::can_gpu_gbuffer(
                            &depth.scene,
                            &shown.plan,
                            placement.time(),
                        )
                    {
                        cpu_gbuf_specs.push((&shown.plan, placement, clip_id));
                    } else {
                        others.push(shown);
                    }
                } else {
                    others.push(shown);
                }
            }
            if !cpu_gbuf_specs.is_empty() {
                mesh_bins = three_d::mesh::draw_gbuffer_bins(
                    &depth.scene,
                    &cpu_gbuf_specs,
                    (size.0 as usize, size.1 as usize),
                );
            }
            let mesh_layers = usize::from(!gpu_raster_specs.is_empty()) + mesh_bins.len();
            // With nothing to hide them and nothing to cross, the meshes drawn together are
            // the picture.
            if others.is_empty() && mesh_layers <= 1 && hides.is_empty() && depth.env.is_none() {
                if !gpu_raster_specs.is_empty() {
                    if let Some(drawn) = self.gpu_raster_meshes(
                        frame,
                        sequence,
                        depth,
                        &gpu_raster_specs,
                        (at, scale),
                        size,
                        None,
                        None,
                    )? {
                        let whole = Rect::new(0.0, 0.0, f64::from(size.0), f64::from(size.1));
                        let out = frame.composite(
                            canvas,
                            &drawn,
                            &Affine::IDENTITY,
                            whole,
                            1.0,
                            Blend::Normal,
                        );
                        frame.release(drawn);
                        return Some(out);
                    }
                    return Some(canvas);
                }
                if let Some(bin) = mesh_bins.pop() {
                    let drawn = frame.shade_gbuffer(
                        &depth.built,
                        &bin.cropped.albedo,
                        &bin.cropped.gbuf,
                        bin.cropped.origin,
                        bin.clip_id,
                        size,
                        None,
                    )?;
                    let whole = Rect::new(0.0, 0.0, f64::from(size.0), f64::from(size.1));
                    let out = frame.composite(
                        canvas,
                        &drawn,
                        &Affine::IDENTITY,
                        whole,
                        1.0,
                        Blend::Normal,
                    );
                    frame.release(drawn);
                    return Some(out);
                }
                return Some(canvas);
            }
            remaining_owned = others;
            &remaining_owned
        } else {
            run
        };

        let has_gpu_raster = !gpu_raster_specs.is_empty();
        let has_env = depth.env.is_some();
        let env_hides = depth.env.as_ref().is_some_and(|e| e.is_hiding());
        let total_layers = hides.len()
            + active_run.len()
            + usize::from(has_gpu_raster)
            + mesh_bins.len()
            + usize::from(has_env);
        if total_layers == hides.len() + usize::from(env_hides) {
            return Some(canvas);
        }
        // What is merged a batch at a time is one picture to the next batch, which those that
        // hide would then hide a second time.
        if total_layers > max_batch && (!hides.is_empty() || env_hides) {
            return None;
        }
        let env_blend = self.blend(Blend::Normal);
        if total_layers <= max_batch {
            let mut layers = frame.depth_layers(size, total_layers as u32);
            // Those that hide first, so that a clip of the run at the depth of one is over it,
            // as its track is.
            if let Some(env) = depth.env.as_mut() {
                env.lay(frame, &mut layers, size.0, env_blend, true);
            }
            self.gpu_crossing_lay(
                frame,
                sequence,
                hides,
                depth,
                &mut layers,
                (at, scale),
                size,
            )?;
            layers.hide();
            if let Some(env) = depth.env.as_mut() {
                env.lay(frame, &mut layers, size.0, env_blend, false);
            }
            self.gpu_crossing_lay(
                frame,
                sequence,
                active_run,
                depth,
                &mut layers,
                (at, scale),
                size,
            )?;
            if has_gpu_raster {
                let depths = layers.next_depths();
                if let Some(drawn) = self.gpu_raster_meshes(
                    frame,
                    sequence,
                    depth,
                    &gpu_raster_specs,
                    (at, scale),
                    size,
                    Some(&depths),
                    None,
                )? {
                    frame.lay(&mut layers, &drawn, 1.0, Blend::Normal);
                    frame.release(drawn);
                }
            }
            for bin in &mesh_bins {
                let depths = layers.next_depths();
                let drawn = frame.shade_gbuffer(
                    &depth.built,
                    &bin.cropped.albedo,
                    &bin.cropped.gbuf,
                    bin.cropped.origin,
                    bin.clip_id,
                    size,
                    Some(&depths),
                )?;
                frame.lay(&mut layers, &drawn, 1.0, Blend::Normal);
                frame.release(drawn);
            }
            return frame.by_depth(canvas, layers, self.is_hard(), without);
        }

        // Chunked bounded-VRAM depth compositing across `SimEnv`, `active_run`, GPU-rasterized meshes, and `mesh_bins`.
        enum Entry<'a> {
            SimEnv,
            Clip(&'a Shown),
            GpuRaster,
            Bin(&'a three_d::mesh::BatchedGbuffer),
        }
        let mut entries: Vec<Entry<'_>> = Vec::with_capacity(total_layers);
        if has_env {
            entries.push(Entry::SimEnv);
        }
        for &shown in active_run {
            entries.push(Entry::Clip(shown));
        }
        if has_gpu_raster {
            entries.push(Entry::GpuRaster);
        }
        for bin in &mesh_bins {
            entries.push(Entry::Bin(bin));
        }

        let step = (max_batch - 1).max(1);
        let mut accum: Option<(GpuPicture, kerf_gpu::depth::Depths)> = None;
        let mut start = 0usize;
        while start < entries.len() {
            let slots = if accum.is_some() { step } else { max_batch };
            let end = (start + slots).min(entries.len());
            let is_last = end == entries.len();
            let batch = &entries[start..end];
            let layer_count = batch.len() + usize::from(accum.is_some());
            let mut layers = frame.depth_layers(size, layer_count as u32);
            if let Some((prev_pic, prev_depth)) = accum.take() {
                frame.copy_depths(&layers, &prev_depth);
                frame.lay(&mut layers, &prev_pic, 1.0, Blend::Normal);
                frame.release(prev_pic);
                frame.release_depths(prev_depth);
            }
            for entry in batch {
                match entry {
                    Entry::SimEnv => {
                        if let Some(env) = depth.env.as_mut() {
                            env.lay(frame, &mut layers, size.0, env_blend, false);
                        }
                    }
                    Entry::Clip(shown) => {
                        self.gpu_crossing_lay(
                            frame,
                            sequence,
                            std::slice::from_ref(shown),
                            depth,
                            &mut layers,
                            (at, scale),
                            size,
                        )?;
                    }
                    Entry::GpuRaster => {
                        let depths = layers.next_depths();
                        if let Some(drawn) = self.gpu_raster_meshes(
                            frame,
                            sequence,
                            depth,
                            &gpu_raster_specs,
                            (at, scale),
                            size,
                            Some(&depths),
                            None,
                        )? {
                            frame.lay(&mut layers, &drawn, 1.0, Blend::Normal);
                            frame.release(drawn);
                        }
                    }
                    Entry::Bin(bin) => {
                        let depths = layers.next_depths();
                        let drawn = frame.shade_gbuffer(
                            &depth.built,
                            &bin.cropped.albedo,
                            &bin.cropped.gbuf,
                            bin.cropped.origin,
                            bin.clip_id,
                            size,
                            Some(&depths),
                        )?;
                        frame.lay(&mut layers, &drawn, 1.0, Blend::Normal);
                        frame.release(drawn);
                    }
                }
            }
            if is_last {
                return frame.by_depth(canvas, layers, self.is_hard(), None);
            }
            let empty = frame.clear(size.0, size.1);
            let next_depth = frame.depths(size);
            let merged =
                frame.by_depth_into(empty, layers, self.is_hard(), Some(&next_depth), None)?;
            accum = Some((merged, next_depth));
            start = end;
        }
        Some(canvas)
    }

    /// Shade or project each clip in `batch` and append it into `layers`.
    #[expect(
        clippy::too_many_arguments,
        reason = "layer laying threads frame, sequence, batch, depth scene, target layers, timing, and size"
    )]
    fn gpu_crossing_lay(
        &self,
        frame: &mut GpuFrame<'static>,
        sequence: &SequencePlan,
        batch: &[&Shown],
        depth: &mut Depth,
        layers: &mut kerf_gpu::depth::Layers,
        (at, scale): (Time, f64),
        size: (u32, u32),
    ) -> Option<()> {
        for shown in batch {
            let id = &shown.plan.clip.id;
            if matches!(shown.plan.source, Source::Mesh) {
                if self.gpu_mesh_gbuffer_eligible(sequence, shown, at, scale) {
                    let depths = layers.next_depths();
                    let Some((drawn, opacity)) = self.gpu_mesh_shade(
                        frame,
                        sequence,
                        shown,
                        depth,
                        (at, scale),
                        size,
                        Some(depths),
                    )?
                    else {
                        continue;
                    };
                    let (drawn, opacity) = if self.is_hard() {
                        (frame.harden(drawn, opacity, &[self.id_color(id)])?, 1.0)
                    } else {
                        (drawn, opacity)
                    };
                    frame.lay(layers, &drawn, opacity, self.blend(shown.plan.blend));
                    frame.release(drawn);
                    continue;
                }
                // Drawn on the CPU, as the scene sees it, and laid with the rest.
                let moment = Moment {
                    at,
                    scale,
                    scene: Some(&depth.scene),
                    clears: false,
                    radiance: false,
                };
                let Some(mesh) =
                    self.mesh(sequence, shown, &moment, (size.0 as usize, size.1 as usize))
                else {
                    continue;
                };
                let drawn = frame.image(&mesh.picture);
                let (drawn, opacity) = if self.is_hard() {
                    (
                        frame.harden(drawn, mesh.opacity, &[self.id_color(id)])?,
                        1.0,
                    )
                } else {
                    (drawn, mesh.opacity)
                };
                frame.lay_depths(layers, &mesh.depth, size.0);
                frame.lay(layers, &drawn, opacity, self.blend(shown.plan.blend));
                frame.release(drawn);
                continue;
            }
            let ready = match depth.ready.iter().position(|(kept, _)| kept == id) {
                Some(place) => Some(depth.ready.swap_remove(place).1),
                None => {
                    let scene = Some(&depth.scene);
                    self.gpu_ready(frame, sequence, shown, (at, scale), size, scene)?
                }
            };
            let Some(ready) = ready else {
                continue;
            };
            let depths = layers.next_depths();
            let drawn = self.gpu_project(frame, depth, &shown.plan, &ready, size, Some(depths))?;
            let (drawn, opacity) = if self.is_hard() {
                (
                    frame.harden(drawn, ready.opacity, &[self.id_color(id)])?,
                    1.0,
                )
            } else {
                (drawn, ready.opacity)
            };
            frame.lay(layers, &drawn, opacity, self.blend(shown.plan.blend));
            frame.release(drawn);
            frame.release(ready.picture);
        }
        Some(())
    }

    /// A shown clip's picture with its effects and reveal done, as [`Drawing::ready`] makes it, a
    /// generator in depth reaching as far past its frame as `scene` may see of it. `None` when the
    /// frame has to go to the CPU, and `Some(None)` when the clip draws nothing.
    fn gpu_ready(
        &self,
        frame: &mut GpuFrame<'static>,
        sequence: &SequencePlan,
        shown: &Shown,
        moment: (Time, f64),
        canvas: (u32, u32),
        scene: Option<&three_d::Scene>,
    ) -> Option<Option<GpuReady>> {
        self.gpu_ready_inner(frame, sequence, shown, moment, canvas, scene, true)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "gpu_ready_inner adds an explicit allow_tight_roi flag for full-canvas environment map reads"
    )]
    fn gpu_ready_inner(
        &self,
        frame: &mut GpuFrame<'static>,
        sequence: &SequencePlan,
        shown: &Shown,
        (at, scale): (Time, f64),
        canvas: (u32, u32),
        scene: Option<&three_d::Scene>,
        allow_tight_roi: bool,
    ) -> Option<Option<GpuReady>> {
        let plan = &shown.plan;
        let clip = &plan.clip;
        let time = clip.time_at(at);
        let reach = self.reach(sequence, plan, at, scale, scene);
        let shape = self.gpu_shape(sequence, plan, at, scale, reach);
        let nested_on_cpu = match &plan.source {
            Source::Nested {
                sequence: nested,
                map,
                angle,
            } => {
                let inner = &self.sequences[*nested];
                let inner_at = map.nested_clamped(time, inner.rate, inner.duration);
                !self.gpu_can_draw_of(frame.gpu(), *nested, inner_at, scale, angle.as_ref())
            }
            _ => false,
        };
        let ops = if nested_on_cpu {
            None
        } else {
            self.gpu_ops(sequence, plan, time, at, scale, &shape)
        };
        let Some(ops) = ops else {
            // Hybrid multi-clip fallback: evaluate only this clip on CPU and upload its finished
            // linear picture so all other GPU/3D tracks stay on the device.
            if self.nests_filmed(plan, time) {
                return None;
            }
            let Some(ready) = self.ready(
                sequence,
                shown,
                at,
                scale,
                (canvas.0 as usize, canvas.1 as usize),
                scene,
            ) else {
                return Some(None);
            };
            if !frame.gpu().fits(ready.picture.w, ready.picture.h) {
                return None;
            }
            let picture = frame.image(&ready.picture);
            return Some(Some(GpuReady {
                picture,
                placement: ready.placement,
                crop: ready.crop,
                opacity: ready.opacity,
                opaque: false,
            }));
        };
        let ctx = OpCtx {
            sequence,
            at,
            scale,
        };
        let shutter = number(&param(clip, "shutter").value_at(time));
        let past_rect = shape.past.as_ref().map(frame_in);
        let tall_for_border = past_rect.map_or(f64::from(plan.size.1) * shape.source_per, |p| p.h);
        let bordered = border(plan, time, tall_for_border);
        let allow_tight = allow_tight_roi
            && ops.is_empty()
            && !plan.three_d
            && !plan.letterboxed
            && bordered.is_none()
            && !(shutter.is_finite() && shutter > 0.0)
            && matches!(
                plan.source,
                Source::Title(_)
                    | Source::Drawn(_)
                    | Source::Solid(_)
                    | Source::Sound(_)
                    | Source::Media { .. }
            );
        let mut roi_offset: Option<dod::PixelBox> = None;
        if allow_tight {
            let frame_box = dod::PixelBox::from_size(shape.size.0 as u32, shape.size.1 as u32);
            let canvas_box = dod::PixelBox::from_size(canvas.0, canvas.1);
            let (cw, ch) = output_size(sequence.width, sequence.height, scale);
            let run = shape.past.unwrap_or_else(|| SourceRun::new(time, (cw, ch)));
            let src_dod = self.gpu_source_dod(plan, &run, frame_box);
            let at_past = past_rect.map_or((0.0, 0.0), |p| (p.x, p.y));
            let mask_specs = gpu_mask_specs(
                &plan.clip.masks,
                (f64::from(plan.size.0), f64::from(plan.size.1)),
                shape.source_per,
                time,
                at_past,
            );
            let masked_dod = if mask_specs.is_empty() {
                src_dod
            } else {
                src_dod.intersect(dod::mask_specs_dod(&mask_specs, frame_box))
            };
            let dom_ops = self.gpu_domain_ops(&ops);
            let pre_crop = match past_rect {
                Some(past) => {
                    let whole = Rect::new(0.0, 0.0, shape.size.0 as f64, shape.size.1 as f64);
                    crop_past(plan, time, past, whole)
                }
                None => crop_rect(
                    plan,
                    time,
                    (f64::from(plan.size.0), f64::from(plan.size.1)),
                    shape.source_per,
                    shape.size,
                ),
            };
            let dom_plan = dod::solve_clip_domain_with(
                frame_box,
                masked_dod,
                &dom_ops,
                pre_crop,
                &shape.to_output,
                canvas_box,
                self.current_pass() == Pass::Picture,
            );
            if dom_plan.culled {
                return Some(None);
            }
            roi_offset = dom_plan.tight_work_box;
        }
        let (mut picture, mut crop, mut to_output): (GpuPicture, Option<Rect>, Affine) =
            if let Some(roi) = roi_offset {
                let Some((pic, crop)) =
                    self.gpu_clip_input_roi(frame, sequence, plan, at, scale, &shape, roi)?
                else {
                    return Some(None);
                };
                let shifted_to_output = shape
                    .to_output
                    .then_apply(&Affine::translate(f64::from(roi.x0), f64::from(roi.y0)));
                (pic, crop, shifted_to_output)
            } else {
                // Media that cannot be read draws nothing, as on the CPU.
                let Some((pic, crop)) =
                    self.gpu_clip_input(frame, sequence, plan, at, scale, canvas, &shape)?
                else {
                    return Some(None);
                };
                (pic, crop, shape.to_output)
            };
        picture = self.run_gpu_ops_ctx(frame, picture, &ops, &ctx)?;
        if let Some((width, color, mode)) = bordered {
            let whole = Rect::new(0.0, 0.0, f64::from(picture.w), f64::from(picture.h));
            let kept = crop.unwrap_or(whole);
            let pad = width.ceil();
            let card = Rect::new(
                kept.x + pad - width,
                kept.y + pad - width,
                kept.w + 2.0 * width,
                kept.h + 2.0 * width,
            );
            let (fw, fh) = (picture.w + 2 * pad as u32, picture.h + 2 * pad as u32);
            let moved = Affine::translate(pad, pad);
            let framed = match mode {
                BorderMode::Frame => {
                    let solid = frame.filled(fw, fh, color);
                    let framed = frame.clear(fw, fh);
                    let framed = frame.composite(
                        framed,
                        &solid,
                        &Affine::IDENTITY,
                        card,
                        1.0,
                        Blend::Normal,
                    );
                    frame.release(solid);
                    frame.composite(framed, &picture, &moved, kept, 1.0, Blend::Normal)
                }
                BorderMode::Outline => {
                    let padded = frame.clear(fw, fh);
                    let padded =
                        frame.composite(padded, &picture, &moved, kept, 1.0, Blend::Normal);
                    let first = bevel::first_jump(width);
                    let jumps = bevel::jumps(first);
                    let far = bevel::reach(first);
                    let dist = frame.distance(&padded, edges(card), &jumps, far, 1.0)?;
                    let outlined = frame.outline_border(&padded, &dist, width as f32, color)?;
                    frame.release(padded);
                    outlined
                }
            };
            frame.release(picture);
            picture = framed;
            to_output = to_output.then_apply(&Affine::translate(-pad, -pad));
            crop = Some(card);
        }
        let opacity = number(&param(clip, "opacity").value_at(time)) as f32;
        let opaque = ops.is_empty()
            && bordered.is_none()
            && clip.masks.is_empty()
            && match &plan.source {
                Source::Solid(color) => color.a == 255,
                _ => plan.letterboxed,
            };
        let placement = Placement::of(plan, at, to_output);
        if self.current_pass() != Pass::Picture {
            let out_size = (canvas.0 as usize, canvas.1 as usize);
            picture = self.gpu_as_pass(
                frame,
                (sequence, plan),
                picture,
                &placement,
                (at, scale),
                out_size,
            )?;
        }
        Some(Some(GpuReady {
            picture,
            placement,
            crop,
            opacity,
            opaque,
        }))
    }

    /// Shade a clip's GPU picture for a guide pass, matching [`Drawing::as_pass`].
    fn gpu_as_pass(
        &self,
        frame: &mut GpuFrame<'static>,
        (sequence, plan): (&SequencePlan, &ClipPlan),
        picture: GpuPicture,
        placement: &Placement,
        (at, scale): (Time, f64),
        size: (usize, usize),
    ) -> Option<GpuPicture> {
        let to_output = &placement.to_output;
        let pic_size = (f64::from(picture.w), f64::from(picture.h));
        match self.current_pass() {
            Pass::Picture => Some(picture),
            Pass::Ids => {
                let [r, g, b, _] = self.id_color(&plan.clip.id);
                frame.shade_flat(picture, [r, g, b])
            }
            Pass::Depth | Pass::Relative if plan.three_d => {
                let scene = three_d::Scene::at(sequence, at, size);
                let depth = scene.depth_for_gpu(plan, pic_size, placement);
                frame.shade_depth(picture, &depth)
            }
            Pass::Depth | Pass::Relative => frame.shade_flat(picture, [0.0; 3]),
            Pass::Normals if plan.three_d => {
                let scene = three_d::Scene::at(sequence, at, size);
                let color = scene.facing_for_gpu(plan, pic_size, placement);
                frame.shade_flat(picture, color)
            }
            Pass::Normals => frame.shade_flat(picture, [0.0; 3]),
            Pass::Clay if plan.three_d => {
                let scene = three_d::Scene::at(sequence, at, size);
                let color = scene.clay_for_gpu(plan, pic_size, placement);
                frame.shade_flat(picture, color)
            }
            Pass::Clay => frame.shade_flat(picture, three_d::clay_backdrop_color()),
            Pass::Cue if plan.three_d => {
                let [r, g, b, _] = self.id_color(&plan.clip.id);
                let scene = three_d::Scene::at(sequence, at, size);
                let color = scene.cue_for_gpu(plan, pic_size, placement, [r, g, b]);
                frame.shade_flat(picture, color)
            }
            Pass::Cue => {
                let [r, g, b, _] = self.id_color(&plan.clip.id);
                frame.shade_flat(picture, [r, g, b])
            }
            Pass::Motion => {
                let Some(moving) = sequence.moving(plan, at, scale) else {
                    return frame.shade_flat(picture, three_d::motion_color((0.0, 0.0), 1.0));
                };
                let (there, moved) = moving.to(at + self.step);
                let height = size.1 as f64 * self.kept;
                if plan.three_d {
                    let now = three_d::Scene::at(sequence, at, size);
                    let next = three_d::Scene::ahead(sequence, at, self.step, size);
                    let there = there.with(moved.then_apply(to_output));
                    let motion = three_d::motion_for_gpu(
                        (&now, &next),
                        plan,
                        pic_size,
                        (placement, &there),
                        height,
                    );
                    frame.shade_motion_3d(picture, &motion)
                } else {
                    let motion = three_d::motion_flat_for_gpu(to_output, &moved, height);
                    frame.shade_motion_flat(picture, &motion)
                }
            }
        }
    }

    /// An adjustment layer, as [`Drawing::adjust`] draws it: its effects on the picture beneath
    /// it, weighed against that picture by its opacity, masks, and frame.
    fn gpu_adjust(
        &self,
        frame: &mut GpuFrame<'static>,
        canvas: GpuPicture,
        placed: (&SequencePlan, &ClipPlan, Time, f64),
        ops: &[Op],
    ) -> Option<GpuPicture> {
        let (sequence, plan, at, scale) = placed;
        let (w, h) = (canvas.w as usize, canvas.h as usize);
        let mut adjusted = frame.copy(&canvas);
        let ctx = OpCtx {
            sequence,
            at,
            scale,
        };
        adjusted = self.run_gpu_ops_ctx(frame, adjusted, ops, &ctx)?;
        let placement = sequence.placement(plan, at).scaled(scale);
        let time = placement.time();
        let size = (f64::from(plan.size.0), f64::from(plan.size.1));
        let mut weight = frame.filled(canvas.w, canvas.h, [1.0; 4]);
        let specs = gpu_mask_specs(&plan.clip.masks, size, scale, time, (0.0, 0.0));
        if !specs.is_empty() {
            weight = frame.mask(weight, &specs)?;
        }
        let place = placement
            .to_output
            .then_apply(&Affine::scale(1.0 / scale, 1.0 / scale));
        let crop = crop_rect(plan, time, size, scale, (w, h));
        if crop.is_some() || !identity(&place) {
            let whole = Rect::new(0.0, 0.0, w as f64, h as f64);
            let empty = frame.clear(canvas.w, canvas.h);
            let placed = frame.composite(
                empty,
                &weight,
                &place,
                crop.unwrap_or(whole),
                1.0,
                Blend::Normal,
            );
            frame.release(weight);
            weight = placed;
        }
        let opacity = number(&param(&plan.clip, "opacity").value_at(time)) as f32;
        let out = frame.mix_weighted(canvas, adjusted, &weight, opacity, plan.blend);
        frame.release(weight);
        Some(out)
    }

    /// A clip's picture before its masks and effects. `None` when the frame has to go to the CPU,
    /// and `Some(None)` when the clip draws nothing.
    fn gpu_source(
        &self,
        frame: &mut GpuFrame<'static>,
        sequence: &SequencePlan,
        plan: &ClipPlan,
        time: Time,
        scale: f64,
        shape: &Shape,
    ) -> Option<Option<GpuPicture>> {
        let (cw, ch) = output_size(sequence.width, sequence.height, scale);
        let run = shape.past.unwrap_or_else(|| SourceRun::new(time, (cw, ch)));
        Some(Some(match &plan.source {
            // Frames a render model made are float linear light already: they go up as the
            // working picture they are, 32 bits a component, with nothing to convert.
            Source::Media { picture } if self.pictures.made_by_a_model(*picture) => {
                let (w, h) = shape.source;
                let size = (w as u32, h as u32);
                let Some(made) = self.pictures.picture(*picture, time, size) else {
                    return Some(None);
                };
                frame.image(&made)
            }
            Source::Media { picture } => {
                let (w, h) = shape.source;
                let size = (w as u32, h as u32);
                let Some(decoded) = self.pictures.decoded(*picture, time, size) else {
                    return Some(None);
                };
                // A frame as it decoded, in linear light. Another clip that shows the same frame
                // takes the bytes that went up for this one.
                let alpha = decoded.alpha;
                let mut taken = |held: &Arc<crate::footage::VideoFrame>| {
                    frame.decoded(held, |rgba| {
                        if (rgba.width(), rgba.height()) != size {
                            return None;
                        }
                        let stride = rgba.stride(0) as u32;
                        let yuv = crate::footage::yuv_of(rgba).map(|p| kerf_gpu::Yuv {
                            planes: p.planes,
                            strides: p.strides,
                            size: p.size,
                            chroma_shift: p.chroma_shift,
                            bits: p.bits,
                            matrix: p.matrix,
                            full_range: p.full_range,
                            chroma_smooth: p.chroma_smooth,
                        });
                        Some(match (decoded.deep, yuv) {
                            (Some(input), Some(yuv)) => AsDecoded::Yuv16(yuv, input),
                            (None, Some(yuv)) => AsDecoded::Yuv(yuv),
                            (Some(input), None) => AsDecoded::Rgba16 {
                                rgba: rgba.data(0),
                                size,
                                stride,
                                alpha,
                                input,
                            },
                            (None, None) => AsDecoded::Rgba8 {
                                rgba: rgba.data(0),
                                size,
                                stride,
                                alpha,
                            },
                        })
                    })
                };
                let shown = taken(&decoded.picture)?;
                match &decoded.toward {
                    // Between two frames: each in linear light, then interpolated along optical
                    // flow (`Retime::Flow`) or cross-faded (`Retime::Blend`).
                    Some((next, along)) => {
                        let next = taken(next)?;
                        let between = if plan.clip.retime == kerf_model::Retime::Flow {
                            let out = frame.optical_flow(&shown, &next, *along)?;
                            frame.release(shown);
                            out
                        } else {
                            frame.between(shown, &next, *along)
                        };
                        frame.release(next);
                        between
                    }
                    None => shown,
                }
            }
            Source::Nested {
                sequence: nested,
                map,
                angle,
            } => {
                let inner = &self.sequences[*nested];
                let shown = map.nested_clamped(time, inner.rate, inner.duration);
                let memo_key = format!(
                    "nested:{}:{:?}:{}:{}:{}:{}",
                    self as *const Drawing as usize,
                    self.current_pass(),
                    *nested,
                    shown.flicks(),
                    scale.to_bits(),
                    angle.as_ref().map_or("", |id| id.as_str()),
                );
                frame.picture_memo(&memo_key, |frame| {
                    self.gpu_draw(frame, *nested, shown, scale, angle.as_ref())
                })?
            }
            Source::Solid(color) => frame.filled(cw as u32, ch as u32, premultiplied(*color)),
            Source::Title(title) => {
                let key = title_key(title, &run);
                frame.image_kept(&key, || title_on(title, &run))
            }
            Source::Sound(show) => match self.sound_gpu_data(sequence, plan, show, &run, None) {
                Some(data) => frame.draw_sound(&data)?,
                None => {
                    let (sw, sh) = run.picture();
                    frame.clear(sw as u32, sh as u32)
                }
            },
            Source::Drawn(source) => {
                let render_gpu = |frame: &mut GpuFrame<'static>| -> Option<GpuPicture> {
                    match source.id() {
                        "shape" => {
                            let data = build_gpu_shape(&plan.clip, &run)?;
                            frame.draw_shape(&data)
                        }
                        "particles" => {
                            let data = build_gpu_particles(&plan.clip, &run)?;
                            frame.draw_particles(&data)
                        }
                        _ => None,
                    }
                };
                match drawn_key(source.id(), &plan.clip, &run) {
                    Some(key) => {
                        if let Some(pic) = frame.picture_kept(&key, render_gpu) {
                            pic
                        } else {
                            frame.image_kept(&key, || source.draw(&plan.clip, &run))
                        }
                    }
                    None => frame.image(&source.draw(&plan.clip, &run)),
                }
            }
            Source::Adjustment | Source::Nothing | Source::Mesh => return None,
        }))
    }

    /// Render a single video track's active clips, transitions, and dips onto `canvas`.
    #[expect(
        clippy::too_many_arguments,
        reason = "GPU track rendering threads frame, canvas, sequence, track, optional depth scene, timing, and size"
    )]
    fn gpu_render_track(
        &self,
        frame: &mut GpuFrame<'static>,
        mut canvas: GpuPicture,
        plan: &SequencePlan,
        track: &TrackPlan,
        mut depth: Option<&mut Depth>,
        (at, scale): (Time, f64),
        (_w, _h): (usize, usize),
    ) -> Option<GpuPicture> {
        for (index, shown) in track.shown.iter().enumerate() {
            if !shown.shows(at) {
                continue;
            }
            canvas = match track.pair_at(index, at) {
                // Drawn once, at the first of its clips that shows.
                Some(pair) if index == pair.from || !track.shown[pair.from].shows(at) => {
                    let on = (plan, track);
                    self.gpu_pair(frame, canvas, on, pair, depth.as_deref_mut(), (at, scale))?
                }
                Some(_) => canvas,
                None => {
                    let (on, moment) = ((plan, shown), (at, scale));
                    let blend = shown.plan.blend;
                    self.gpu_layer(frame, canvas, on, depth.as_deref_mut(), moment, blend)?
                }
            };
        }
        Some(canvas)
    }

    /// Conservative source Domain-of-Definition in `frame_box` source pixels.
    fn gpu_source_dod(
        &self,
        plan: &ClipPlan,
        run: &SourceRun,
        frame_box: dod::PixelBox,
    ) -> dod::PixelBox {
        match &plan.source {
            Source::Title(title) => {
                let Some(mut rect) = title_extent(title, run.size, run.at) else {
                    return dod::PixelBox::EMPTY;
                };
                rect.x += run.beyond.0 as f64;
                rect.y += run.beyond.1 as f64;
                dod::PixelBox::from_rect_ceil(rect)
                    .dilate(2, 2)
                    .clamp_to(frame_box)
            }
            Source::Drawn(source) => match source.id() {
                "shape" => shape_dod(&plan.clip, run).clamp_to(frame_box),
                "particles" => particles_dod(&plan.clip, run).clamp_to(frame_box),
                _ => frame_box,
            },
            Source::Sound(show) => {
                let mut rect = sound_extent(show, run.size);
                rect.x += run.beyond.0 as f64;
                rect.y += run.beyond.1 as f64;
                let pad = (show.line * run.size.1 as f64 * 0.5).ceil() as i32 + 2;
                dod::PixelBox::from_rect_ceil(rect)
                    .dilate(pad, pad)
                    .clamp_to(frame_box)
            }
            Source::Solid(color) => {
                if color.a == 0 {
                    dod::PixelBox::EMPTY
                } else {
                    frame_box
                }
            }
            _ => frame_box,
        }
    }

    /// Translate clip GPU [`Op`]s into conservative [`dod::DomainOp`] lattice transfer functions.
    fn gpu_domain_ops(&self, ops: &[Op]) -> Vec<dod::DomainOp> {
        vec![dod::DomainOp::FullFrame; ops.len()]
    }

    /// Draw a clip's GPU source picture directly inside the tight working subrectangle `roi`,
    /// shifting analytic masks and clip crop into `roi`-local pixel coordinates.
    #[expect(
        clippy::too_many_arguments,
        reason = "tight-RoI clip input mirrors gpu_clip_input with an explicit source-space RoI box"
    )]
    fn gpu_clip_input_roi(
        &self,
        frame: &mut GpuFrame<'static>,
        sequence: &SequencePlan,
        plan: &ClipPlan,
        at: Time,
        scale: f64,
        shape: &Shape,
        roi: dod::PixelBox,
    ) -> Option<Option<(GpuPicture, Option<Rect>)>> {
        let time = plan.clip.time_at(at);
        let (cw, ch) = output_size(sequence.width, sequence.height, scale);
        let run = shape.past.unwrap_or_else(|| SourceRun::new(time, (cw, ch)));
        let (rw, rh) = (roi.width(), roi.height());
        let mut picture = match &plan.source {
            Source::Title(title) => {
                let key = title_roi_key(title, &run, roi);
                frame.image_kept(&key, || title_on_roi(title, &run, roi))
            }
            Source::Solid(color) => frame.filled(rw, rh, premultiplied(*color)),
            Source::Sound(show) => {
                let roi_rect = (roi.x0 as u32, roi.y0 as u32, rw, rh);
                match self.sound_gpu_data(sequence, plan, show, &run, Some(roi_rect)) {
                    Some(data) => frame.draw_sound(&data)?,
                    None => frame.clear(rw, rh),
                }
            }
            Source::Drawn(source) => {
                let render_gpu = |frame: &mut GpuFrame<'static>| -> Option<GpuPicture> {
                    match source.id() {
                        "shape" => {
                            let data = build_gpu_shape_roi(&plan.clip, &run, Some(roi))?;
                            frame.draw_shape(&data)
                        }
                        "particles" => {
                            let data = build_gpu_particles_roi(&plan.clip, &run, Some(roi))?;
                            frame.draw_particles(&data)
                        }
                        _ => None,
                    }
                };
                match drawn_key(source.id(), &plan.clip, &run) {
                    Some(base_key) => {
                        let key = format!("{base_key}|roi={},{},{rw}x{rh}", roi.x0, roi.y0);
                        if let Some(pic) = frame.picture_kept(&key, render_gpu) {
                            pic
                        } else {
                            let full =
                                frame.image_kept(&base_key, || source.draw(&plan.clip, &run));
                            let sub =
                                frame.crop_subrect(&full, roi.x0 as u32, roi.y0 as u32, rw, rh);
                            frame.release(full);
                            sub
                        }
                    }
                    None => {
                        let full = frame.image(&source.draw(&plan.clip, &run));
                        let sub = frame.crop_subrect(&full, roi.x0 as u32, roi.y0 as u32, rw, rh);
                        frame.release(full);
                        sub
                    }
                }
            }
            Source::Media { .. } => {
                let Some(full) = self.gpu_source(frame, sequence, plan, time, scale, shape)? else {
                    return Some(None);
                };
                if roi.x0 >= 0 && roi.y0 >= 0 && roi.x1 as u32 <= full.w && roi.y1 as u32 <= full.h
                {
                    let sub = frame.crop_subrect(&full, roi.x0 as u32, roi.y0 as u32, rw, rh);
                    frame.release(full);
                    sub
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        let size = (f64::from(plan.size.0), f64::from(plan.size.1));
        let source_per = shape.source_per;
        let past = shape.past.as_ref().map(frame_in);
        let full_crop = match past {
            Some(past) => {
                let whole = Rect::new(0.0, 0.0, shape.size.0 as f64, shape.size.1 as f64);
                crop_past(plan, time, past, whole)
            }
            None => crop_rect(plan, time, size, source_per, shape.size),
        };
        let crop = full_crop.map(|r| {
            let lx0 = (r.x - f64::from(roi.x0)).clamp(0.0, f64::from(rw));
            let ly0 = (r.y - f64::from(roi.y0)).clamp(0.0, f64::from(rh));
            let lx1 = (r.right() - f64::from(roi.x0)).clamp(lx0, f64::from(rw));
            let ly1 = (r.bottom() - f64::from(roi.y0)).clamp(ly0, f64::from(rh));
            Rect::new(lx0, ly0, lx1 - lx0, ly1 - ly0)
        });
        let at_past = past.map_or((0.0, 0.0), |p| (p.x, p.y));
        let specs = gpu_mask_specs(
            &plan.clip.masks,
            size,
            source_per,
            time,
            (at_past.0 - f64::from(roi.x0), at_past.1 - f64::from(roi.y0)),
        );
        if !specs.is_empty() {
            picture = frame.mask(picture, &specs)?;
        }
        Some(Some((picture, crop)))
    }

    /// Draw a clip's GPU source picture at `at` with letterboxing or analytic clip masks applied,
    /// matching CPU [`Drawing::input`].
    #[expect(
        clippy::too_many_arguments,
        reason = "GPU clip input mirrors Drawing::input parameters"
    )]
    fn gpu_clip_input(
        &self,
        frame: &mut GpuFrame<'static>,
        sequence: &SequencePlan,
        plan: &ClipPlan,
        at: Time,
        scale: f64,
        canvas: (u32, u32),
        shape: &Shape,
    ) -> Option<Option<(GpuPicture, Option<Rect>)>> {
        let time = plan.clip.time_at(at);
        let Some(mut picture) = self.gpu_source(frame, sequence, plan, time, scale, shape)? else {
            return Some(None);
        };
        let size = (f64::from(plan.size.0), f64::from(plan.size.1));
        let source_per = shape.source_per;
        let past = shape.past.as_ref().map(frame_in);
        let mut crop = match past {
            Some(past) => {
                let whole = Rect::new(0.0, 0.0, f64::from(picture.w), f64::from(picture.h));
                crop_past(plan, time, past, whole)
            }
            None => crop_rect(
                plan,
                time,
                size,
                source_per,
                (picture.w as usize, picture.h as usize),
            ),
        };
        if plan.letterboxed {
            let place = sequence.placement(plan, at).scaled(scale).to_output;
            let m = place.then_apply(&Affine::scale(1.0 / source_per, 1.0 / source_per));
            let whole = Rect::new(0.0, 0.0, picture.w as f64, picture.h as f64);
            let boxed = frame.filled(canvas.0, canvas.1, [0.0, 0.0, 0.0, 1.0]);
            let boxed = frame.composite(
                boxed,
                &picture,
                &m,
                crop.take().unwrap_or(whole),
                1.0,
                Blend::Normal,
            );
            frame.release(picture);
            picture = boxed;
        } else {
            let at_past = past.map_or((0.0, 0.0), |past| (past.x, past.y));
            let specs = gpu_mask_specs(&plan.clip.masks, size, source_per, time, at_past);
            if !specs.is_empty() {
                picture = frame.mask(picture, &specs)?;
            }
        }
        Some(Some((picture, crop)))
    }

    /// Run a sequence of `kernel.fx` GPU ops with no 3D camera AOVs.
    fn run_gpu_ops_ctx(
        &self,
        frame: &mut GpuFrame<'static>,
        picture: GpuPicture,
        ops: &[Op],
        ctx: &OpCtx<'_>,
    ) -> Option<GpuPicture> {
        self.run_gpu_ops_with_aovs(frame, picture, ops, ctx, (None, None, None, None))
    }

    /// Render a referenced video track `id` (even when disabled) into a canvas-sized [`GpuPicture`]
    /// for `kernel.fx@1 aux=<track>` shaders. Returns `Ok(None)` when the track is absent or
    /// cyclic, and `Err(())` when the referenced track needs CPU rendering (e.g. 3D clips or a GPU
    /// fallback inside that track) so the caller falls back cleanly to CPU.
    fn render_aux_track_gpu(
        &self,
        frame: &mut GpuFrame<'static>,
        sequence: &SequencePlan,
        id: &str,
        at: Time,
        scale: f64,
    ) -> std::result::Result<Option<GpuPicture>, ()> {
        let Some(_guard) = effects::AuxTrackGuard::enter(id) else {
            return Ok(None);
        };
        let Some(track) = sequence.tracks.iter().find(|track| track.id.as_str() == id) else {
            return Ok(None);
        };
        if track
            .shown
            .iter()
            .any(|shown| shown.plan.three_d && shown.shows(at))
        {
            return Err(());
        }
        self.with_pass(Pass::Picture, || {
            let (w, h) = output_size(sequence.width, sequence.height, scale);
            let canvas = frame.clear(w as u32, h as u32);
            match self.gpu_render_track(frame, canvas, sequence, track, None, (at, scale), (w, h)) {
                Some(rendered) => Ok(Some(rendered)),
                None => Err(()),
            }
        })
    }

    /// Run a sequence of `kernel.fx` GPU ops, fusing maximal contiguous `op=map` runs via the
    /// E-Graph compiler and executing non-`map` operators (`blur`, `unsharp`, `bloom`, `bokeh`,
    /// `sdf_outline`) natively on GPU.
    fn run_gpu_ops_with_aovs(
        &self,
        frame: &mut GpuFrame<'static>,
        mut picture: GpuPicture,
        ops: &[Op],
        ctx: &OpCtx<'_>,
        aovs: kernel::GpuAovs<'_>,
    ) -> Option<GpuPicture> {
        let mut i = 0;
        while i < ops.len() {
            let Op::KernelProgram { effect, at } = &ops[i];
            let op = kernel::kernel_op(&effect.params);
            if op == kernel::KernelOp::Surface {
                i += 1;
                continue;
            }
            if op == kernel::KernelOp::Map {
                let mut k_effects = Vec::new();
                let mut j = i;
                while let Some(Op::KernelProgram {
                    effect: next_fx, ..
                }) = ops.get(j)
                {
                    if kernel::kernel_op(&next_fx.params) != kernel::KernelOp::Map {
                        break;
                    }
                    k_effects.push(next_fx.clone());
                    j += 1;
                }
                let (audio, onset) = kernel::sequence_audio_at(ctx.sequence, ctx.at);
                let batches = kernel::fuse_kernel_run(&k_effects, *at, audio, onset)?;
                for batch in &batches {
                    let aux_pic = match batch.aux.as_deref() {
                        Some(track_id)
                            if batch
                                .program
                                .inputs()
                                .contains(kerf_kernel::program::InputMask::AUX) =>
                        {
                            match self.render_aux_track_gpu(
                                frame,
                                ctx.sequence,
                                track_id,
                                ctx.at,
                                ctx.scale,
                            ) {
                                Ok(pic) => pic,
                                Err(()) => {
                                    frame.release(picture);
                                    return None;
                                }
                            }
                        }
                        _ => None,
                    };
                    let next = kernel::run_program_gpu(
                        frame,
                        &picture,
                        &batch.program,
                        &batch.uniforms,
                        (aux_pic.as_ref(), None),
                        aovs,
                    );
                    if let Some(aux) = aux_pic {
                        frame.release(aux);
                    }
                    let next = match next {
                        Some(next) => next,
                        None => {
                            frame.release(picture);
                            return None;
                        }
                    };
                    frame.release(picture);
                    picture = next;
                }
                i = j;
            } else {
                picture = kernel::run_non_map_op_gpu(frame, picture, effect, op, *at, ctx.scale)?;
                i += 1;
            }
        }
        Some(picture)
    }
}

/// Deterministic GPU texture cache key for known pure [`Source::Drawn`] generators (`shape`,
/// `particles`), reusing rasterized GPU textures across frames, `key.trackmatte` reads,
/// `time.posterizetime` held frames, and multi-AOV passes whenever their evaluated inputs match.
fn drawn_key(source_id: &str, clip: &kerf_model::Clip, run: &SourceRun) -> Option<String> {
    use kerf_model::{Content, Value};
    use std::fmt::Write;
    let params = match &clip.content {
        Content::Generator { params, .. } => params,
        _ => return None,
    };
    let write_value = |out: &mut String, name: &str, value: &Value| {
        let _ = write!(out, "|{name:?}=");
        match value {
            Value::Number(v) => {
                let bits = if *v == 0.0 { 0.0_f64 } else { *v }.to_bits();
                let _ = write!(out, "n:{bits:x}");
            }
            Value::Bool(b) => {
                let _ = write!(out, "b:{b}");
            }
            Value::Text(s) => {
                let _ = write!(out, "t:{s:?}");
            }
            Value::Color(c) => {
                let _ = write!(out, "c:{:02x}{:02x}{:02x}{:02x}", c.r, c.g, c.b, c.a);
            }
            Value::Enum(e) => {
                let _ = write!(out, "e:{e:?}");
            }
        }
    };
    let ((w, h), (across, down)) = (run.size, run.beyond);
    let time = run.at;
    match source_id {
        "shape" => {
            let mut key = format!("drawn|shape|{w}x{h}+{across}+{down}");
            for (name, param) in params {
                write_value(&mut key, name, &param.value_at(time));
            }
            for effect in &clip.effects {
                if effect.enabled && effect.fx.as_str() == kerf_model::SHAPE_OUTLINE {
                    key.push_str("|outline");
                    for (name, param) in &effect.params {
                        write_value(&mut key, name, &param.value_at(time));
                    }
                }
            }
            Some(key)
        }
        "particles" => {
            let mut key = format!(
                "drawn|particles|{w}x{h}+{across}+{down}|t={}",
                time.flicks()
            );
            for (name, param) in params {
                write_value(&mut key, name, &param.value_at(time));
            }
            key.push_str("|at0");
            for (name, param) in params {
                write_value(&mut key, name, &param.value_at(Time::ZERO));
            }
            Some(key)
        }
        _ => None,
    }
}

/// Tight pixel Domain-of-Definition of a `gen=shape@1` clip in source picture coordinates.
fn shape_dod(clip: &kerf_model::Clip, run: &SourceRun) -> dod::PixelBox {
    let (w, h) = run.picture();
    if w == 0 || h == 0 {
        return dod::PixelBox::EMPTY;
    }
    let frame_box = dod::PixelBox::from_size(w as u32, h as u32);
    let (shape, center) = kerf_motion::shape_for_clip(clip, run);
    let (contours, closed) = shape.contours();
    let placed: Vec<Vec<[f32; 2]>> = contours
        .iter()
        .map(|contour| {
            contour
                .iter()
                .map(|p| [p[0] + center[0], p[1] + center[1]])
                .collect()
        })
        .collect();
    let mut acc = dod::PixelBox::EMPTY;
    if shape.fill.shows() && closed && placed.iter().any(|c| c.len() >= 3) {
        let mut p_min = [f32::INFINITY; 2];
        let mut p_max = [f32::NEG_INFINITY; 2];
        for p in placed.iter().flatten() {
            p_min[0] = p_min[0].min(p[0]);
            p_min[1] = p_min[1].min(p[1]);
            p_max[0] = p_max[0].max(p[0]);
            p_max[1] = p_max[1].max(p[1]);
        }
        if p_min[0] <= p_max[0] && p_min[1] <= p_max[1] {
            let fill_box = dod::PixelBox::from_rect_ceil(Rect::new(
                f64::from(p_min[0]) - 1.0,
                f64::from(p_min[1]) - 1.0,
                f64::from(p_max[0] - p_min[0]) + 2.0,
                f64::from(p_max[1] - p_min[1]) + 2.0,
            ));
            acc = acc.union(fill_box);
        }
    }
    for (ab, halves) in shape.stroke_segments(&placed, closed) {
        let reach = f64::from(halves[0].max(halves[1])) + 2.0;
        let x0 = f64::from(ab[0].min(ab[2])) - reach;
        let y0 = f64::from(ab[1].min(ab[3])) - reach;
        let x1 = f64::from(ab[0].max(ab[2])) + reach;
        let y1 = f64::from(ab[1].max(ab[3])) + reach;
        acc = acc.union(dod::PixelBox::from_rect_ceil(Rect::new(
            x0,
            y0,
            x1 - x0,
            y1 - y0,
        )));
    }
    acc.clamp_to(frame_box)
}

/// Tight pixel Domain-of-Definition of a `gen=particles@1` clip in source picture coordinates.
fn particles_dod(clip: &kerf_model::Clip, run: &SourceRun) -> dod::PixelBox {
    let (w, h) = run.picture();
    if w == 0 || h == 0 {
        return dod::PixelBox::EMPTY;
    }
    let frame_box = dod::PixelBox::from_size(w as u32, h as u32);
    let emitter = kerf_motion::emitter_for_clip(clip, run);
    let splats = emitter.alive_splats(run.at);
    if splats.is_empty() {
        return dod::PixelBox::EMPTY;
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (pos_rad, _) in splats {
        let reach = f64::from(pos_rad[2]) + 2.0;
        min_x = min_x.min(f64::from(pos_rad[0]) - reach);
        min_y = min_y.min(f64::from(pos_rad[1]) - reach);
        max_x = max_x.max(f64::from(pos_rad[0]) + reach);
        max_y = max_y.max(f64::from(pos_rad[1]) + reach);
    }
    dod::PixelBox::from_rect_ceil(Rect::new(min_x, min_y, max_x - min_x, max_y - min_y))
        .clamp_to(frame_box)
}

/// Build Y-band-binned fill edges and 16x16 tile-binned stroke segments for GPU `gen=shape@1`
/// rasterization, returning `None` if memory bounds are exceeded (clean CPU fallback).
fn build_gpu_shape(
    clip: &kerf_model::Clip,
    run: &SourceRun,
) -> Option<kerf_gpu::motion::GpuShapeData> {
    build_gpu_shape_roi(clip, run, None)
}

/// Build [`kerf_gpu::motion::GpuShapeData`] either for the full `run.picture()` or shifted directly
/// into the tight RoI subrectangle `roi`.
fn build_gpu_shape_roi(
    clip: &kerf_model::Clip,
    run: &SourceRun,
    roi: Option<dod::PixelBox>,
) -> Option<kerf_gpu::motion::GpuShapeData> {
    use kerf_gpu::motion::{GpuPaint, GpuShapeData, GpuStrokeSeg, TILE_SIZE};
    const MAX_FILL_BAND_REFS: usize = 512_000;
    const MAX_STROKE_TILE_REFS: usize = 2_000_000;

    let (w, h) = roi.map_or(run.picture(), |r| (r.width() as usize, r.height() as usize));
    if w == 0 || h == 0 {
        return None;
    }
    let (ox, oy) = roi.map_or((0.0f32, 0.0f32), |r| (r.x0 as f32, r.y0 as f32));
    let (shape, raw_center) = kerf_motion::shape_for_clip(clip, run);
    let center = [raw_center[0] - ox, raw_center[1] - oy];
    let (contours, closed) = shape.contours();
    let placed: Vec<Vec<[f32; 2]>> = contours
        .iter()
        .map(|contour| {
            contour
                .iter()
                .map(|p| [p[0] + center[0], p[1] + center[1]])
                .collect()
        })
        .collect();

    let mut fill_bbox = [0u32; 4];
    let mut around = [0.0f32; 4];
    let mut fill_edges: Vec<[f32; 4]> = Vec::new();
    let mut fill_band_offsets: Vec<u32> = Vec::new();
    let mut fill_band_refs: Vec<u32> = Vec::new();

    if shape.fill.shows() && closed && placed.iter().any(|c| c.len() >= 3) {
        let mut a_min = [f32::INFINITY; 2];
        let mut a_max = [f32::NEG_INFINITY; 2];
        for p in contours.iter().flatten() {
            a_min[0] = a_min[0].min(p[0]);
            a_min[1] = a_min[1].min(p[1]);
            a_max[0] = a_max[0].max(p[0]);
            a_max[1] = a_max[1].max(p[1]);
        }
        if a_min[0] <= a_max[0] && a_min[1] <= a_max[1] {
            around = [a_min[0], a_min[1], a_max[0], a_max[1]];
        }

        let mut p_min = [f32::INFINITY; 2];
        let mut p_max = [f32::NEG_INFINITY; 2];
        for p in placed.iter().flatten() {
            p_min[0] = p_min[0].min(p[0]);
            p_min[1] = p_min[1].min(p[1]);
            p_max[0] = p_max[0].max(p[0]);
            p_max[1] = p_max[1].max(p[1]);
        }
        let x0 = p_min[0].floor().clamp(0.0, w as f32) as u32;
        let y0 = p_min[1].floor().clamp(0.0, h as f32) as u32;
        let x1 = p_max[0].ceil().clamp(0.0, w as f32) as u32;
        let y1 = p_max[1].ceil().clamp(0.0, h as f32) as u32;
        fill_bbox = [x0, y0, x1, y1];

        if x1 > x0 && y1 > y0 {
            let num_bands = h.div_ceil(TILE_SIZE);
            let mut band_counts = vec![0u32; num_bands];
            let mut edge_bands: Vec<(usize, usize)> = Vec::new();
            let mut total_refs = 0usize;

            for contour in &placed {
                let n = contour.len();
                if n < 3 {
                    continue;
                }
                for i in 0..n {
                    let a = contour[i];
                    let b = contour[(i + 1) % n];
                    if a[1] == b[1] {
                        continue;
                    }
                    let (lo, hi) = if a[1] < b[1] { (a, b) } else { (b, a) };
                    // Edges strictly right of `w` never flip left-parity or intersect `[0, w)`.
                    if lo[0].min(hi[0]) >= w as f32 {
                        continue;
                    }
                    let y_from = lo[1].floor().clamp(0.0, h as f32) as usize;
                    let y_to = hi[1].ceil().clamp(0.0, h as f32) as usize;
                    if y_to <= y_from {
                        continue;
                    }
                    let b0 = y_from / TILE_SIZE;
                    let b1 = y_to.div_ceil(TILE_SIZE);
                    total_refs = total_refs.checked_add(b1 - b0)?;
                    if total_refs > MAX_FILL_BAND_REFS {
                        return None;
                    }
                    for count in &mut band_counts[b0..b1] {
                        *count += 1;
                    }
                    fill_edges.push([lo[0], lo[1], hi[1], (hi[0] - lo[0]) / (hi[1] - lo[1])]);
                    edge_bands.push((b0, b1));
                }
            }

            if !fill_edges.is_empty() {
                fill_band_offsets = vec![0u32; num_bands + 1];
                let mut cursor = 0u32;
                for (band, &count) in band_counts.iter().enumerate() {
                    fill_band_offsets[band] = cursor;
                    cursor += count;
                }
                fill_band_offsets[num_bands] = cursor;
                fill_band_refs = vec![0u32; cursor as usize];
                let mut write = fill_band_offsets[..num_bands].to_vec();
                for (edge_idx, &(b0, b1)) in edge_bands.iter().enumerate() {
                    for slot in &mut write[b0..b1] {
                        fill_band_refs[*slot as usize] = edge_idx as u32;
                        *slot += 1;
                    }
                }
            }
        }
    }

    let raw_stroke = shape.stroke_segments(&placed, closed);
    let mut stroke_segs: Vec<GpuStrokeSeg> = Vec::new();
    let mut stroke_tile_offsets: Vec<u32> = Vec::new();
    let mut stroke_tile_refs: Vec<u32> = Vec::new();

    if !raw_stroke.is_empty() {
        let tiles_x = w.div_ceil(TILE_SIZE);
        let tiles_y = h.div_ceil(TILE_SIZE);
        let tile_count = tiles_x * tiles_y;
        let mut counts = vec![0u32; tile_count];
        let mut seg_tiles: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(raw_stroke.len());
        let mut total_refs = 0usize;

        for (ab, halves) in raw_stroke {
            let reach = halves[0].max(halves[1]) + 1.0;
            let x_from = (ab[0].min(ab[2]) - reach).floor().clamp(0.0, w as f32) as usize;
            let x_to = (ab[0].max(ab[2]) + reach).ceil().clamp(0.0, w as f32) as usize;
            let y_from = (ab[1].min(ab[3]) - reach).floor().clamp(0.0, h as f32) as usize;
            let y_to = (ab[1].max(ab[3]) + reach).ceil().clamp(0.0, h as f32) as usize;
            if x_to <= x_from || y_to <= y_from {
                continue;
            }
            let (tx0, tx1) = (x_from / TILE_SIZE, x_to.div_ceil(TILE_SIZE));
            let (ty0, ty1) = (y_from / TILE_SIZE, y_to.div_ceil(TILE_SIZE));
            total_refs = total_refs.checked_add((tx1 - tx0) * (ty1 - ty0))?;
            if total_refs > MAX_STROKE_TILE_REFS {
                return None;
            }
            for ty in ty0..ty1 {
                let row = ty * tiles_x;
                for count in &mut counts[row + tx0..row + tx1] {
                    *count += 1;
                }
            }
            stroke_segs.push(GpuStrokeSeg {
                ab,
                halves: [halves[0], halves[1], 0.0, 0.0],
            });
            seg_tiles.push((tx0, tx1, ty0, ty1));
        }

        if !stroke_segs.is_empty() {
            stroke_tile_offsets = vec![0u32; tile_count + 1];
            let mut cursor = 0u32;
            for (tile, &count) in counts.iter().enumerate() {
                stroke_tile_offsets[tile] = cursor;
                cursor += count;
            }
            stroke_tile_offsets[tile_count] = cursor;
            stroke_tile_refs = vec![0u32; cursor as usize];
            let mut write = stroke_tile_offsets[..tile_count].to_vec();
            for (seg_idx, &(tx0, tx1, ty0, ty1)) in seg_tiles.iter().enumerate() {
                for ty in ty0..ty1 {
                    let row = ty * tiles_x;
                    for slot in &mut write[row + tx0..row + tx1] {
                        stroke_tile_refs[*slot as usize] = seg_idx as u32;
                        *slot += 1;
                    }
                }
            }
        }
    }

    let paint = match shape.fill {
        kerf_motion::Paint::Solid(c) => GpuPaint::Solid(c),
        kerf_motion::Paint::Linear { from, to, colors } => GpuPaint::Linear { from, to, colors },
        kerf_motion::Paint::Radial { from, to, colors } => GpuPaint::Radial { from, to, colors },
        kerf_motion::Paint::Corners(colors) => GpuPaint::Corners(colors),
        kerf_motion::Paint::Checker { from, cell, colors } => {
            GpuPaint::Checker { from, cell, colors }
        }
        kerf_motion::Paint::Grid {
            from,
            cell,
            line,
            colors,
        } => GpuPaint::Grid {
            from,
            cell,
            line,
            colors,
        },
        kerf_motion::Paint::Dots {
            from,
            cell,
            radius,
            colors,
        } => GpuPaint::Dots {
            from,
            cell,
            radius,
            colors,
        },
        kerf_motion::Paint::Triangles {
            from,
            cell,
            radius,
            colors,
        } => GpuPaint::Triangles {
            from,
            cell,
            radius,
            colors,
        },
    };

    Some(GpuShapeData {
        width: w as u32,
        height: h as u32,
        center,
        fill_bbox,
        around,
        paint,
        fill_edges,
        fill_band_offsets,
        fill_band_refs,
        stroke_color: shape.stroke,
        stroke_segs,
        stroke_tile_offsets,
        stroke_tile_refs,
    })
}

/// Build 16x16 tile-binned alive particles (preserving exact oldest-first Porter-Duff `over`
/// layering) for GPU `gen=particles@1` rasterization, returning `None` if tile refs exceed cap.
fn build_gpu_particles(
    clip: &kerf_model::Clip,
    run: &SourceRun,
) -> Option<kerf_gpu::motion::GpuParticlesData> {
    build_gpu_particles_roi(clip, run, None)
}

/// Build [`kerf_gpu::motion::GpuParticlesData`] either for the full `run.picture()` or shifted
/// directly into the tight RoI subrectangle `roi`.
fn build_gpu_particles_roi(
    clip: &kerf_model::Clip,
    run: &SourceRun,
    roi: Option<dod::PixelBox>,
) -> Option<kerf_gpu::motion::GpuParticlesData> {
    use kerf_gpu::motion::{GpuParticle, GpuParticlesData, TILE_SIZE};
    const MAX_PARTICLE_TILE_REFS: usize = 4_000_000;

    let (w, h) = roi.map_or(run.picture(), |r| (r.width() as usize, r.height() as usize));
    if w == 0 || h == 0 {
        return None;
    }
    let (ox, oy) = roi.map_or((0.0f32, 0.0f32), |r| (r.x0 as f32, r.y0 as f32));
    let emitter = kerf_motion::emitter_for_clip(clip, run);
    let splats = emitter.alive_splats(run.at);
    if splats.is_empty() {
        return Some(GpuParticlesData {
            width: w as u32,
            height: h as u32,
            particles: Vec::new(),
            tile_offsets: Vec::new(),
            tile_refs: Vec::new(),
        });
    }

    let tiles_x = w.div_ceil(TILE_SIZE);
    let tiles_y = h.div_ceil(TILE_SIZE);
    let tile_count = tiles_x * tiles_y;
    let mut counts = vec![0u32; tile_count];
    let mut particles: Vec<GpuParticle> = Vec::with_capacity(splats.len());
    let mut p_tiles: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(splats.len());
    let mut total_refs = 0usize;

    for (raw_pos_rad, color) in splats {
        let pos_rad = [
            raw_pos_rad[0] - ox,
            raw_pos_rad[1] - oy,
            raw_pos_rad[2],
            raw_pos_rad[3],
        ];
        let reach = pos_rad[2] + 1.0;
        let x_from = (pos_rad[0] - reach).floor().clamp(0.0, w as f32) as usize;
        let x_to = (pos_rad[0] + reach).ceil().clamp(0.0, w as f32) as usize;
        let y_from = (pos_rad[1] - reach).floor().clamp(0.0, h as f32) as usize;
        let y_to = (pos_rad[1] + reach).ceil().clamp(0.0, h as f32) as usize;
        if x_to <= x_from || y_to <= y_from {
            continue;
        }
        let (tx0, tx1) = (x_from / TILE_SIZE, x_to.div_ceil(TILE_SIZE));
        let (ty0, ty1) = (y_from / TILE_SIZE, y_to.div_ceil(TILE_SIZE));
        total_refs = total_refs.checked_add((tx1 - tx0) * (ty1 - ty0))?;
        if total_refs > MAX_PARTICLE_TILE_REFS {
            return None;
        }
        for ty in ty0..ty1 {
            let row = ty * tiles_x;
            for count in &mut counts[row + tx0..row + tx1] {
                *count += 1;
            }
        }
        particles.push(GpuParticle { pos_rad, color });
        p_tiles.push((tx0, tx1, ty0, ty1));
    }

    if particles.is_empty() {
        return Some(GpuParticlesData {
            width: w as u32,
            height: h as u32,
            particles,
            tile_offsets: Vec::new(),
            tile_refs: Vec::new(),
        });
    }

    let mut tile_offsets = vec![0u32; tile_count + 1];
    let mut cursor = 0u32;
    for (tile, &count) in counts.iter().enumerate() {
        tile_offsets[tile] = cursor;
        cursor += count;
    }
    tile_offsets[tile_count] = cursor;
    let mut tile_refs = vec![0u32; cursor as usize];
    let mut write = tile_offsets[..tile_count].to_vec();
    for (p_idx, &(tx0, tx1, ty0, ty1)) in p_tiles.iter().enumerate() {
        for ty in ty0..ty1 {
            let row = ty * tiles_x;
            for slot in &mut write[row + tx0..row + tx1] {
                tile_refs[*slot as usize] = p_idx as u32;
                *slot += 1;
            }
        }
    }

    Some(GpuParticlesData {
        width: w as u32,
        height: h as u32,
        particles,
        tile_offsets,
        tile_refs,
    })
}

/// Convert cutting clip masks at `at` into analytic GPU [`MaskSpec`] primitives (exact box/ellipse
/// SDFs or polygon vertices), eliminating CPU mask rasterization and full-frame uploads.
fn gpu_mask_specs(
    masks: &[kerf_model::Mask],
    size: (f64, f64),
    scale: f64,
    at: Time,
    offset: (f64, f64),
) -> Vec<MaskSpec> {
    let (w, h) = (size.0 * scale, size.1 * scale);
    let (ox, oy) = offset;
    masks
        .iter()
        .filter(|m| mask::cuts(m))
        .filter_map(|m| {
            let mode = match m.mode {
                kerf_model::MaskMode::Add => MaskCombine::Add,
                kerf_model::MaskMode::Subtract => MaskCombine::Subtract,
                kerf_model::MaskMode::Intersect => MaskCombine::Intersect,
                kerf_model::MaskMode::Lighten => MaskCombine::Lighten,
                kerf_model::MaskMode::Darken => MaskCombine::Darken,
                kerf_model::MaskMode::Difference => MaskCombine::Difference,
                kerf_model::MaskMode::None => return None,
            };
            let number = |name: &str| {
                m.params
                    .get(name)
                    .and_then(|param| param.value_at(at).as_number())
                    .or_else(|| {
                        kerf_model::Catalog::builtin()
                            .mask_prop(name)
                            .and_then(|def| def.default.as_number())
                    })
                    .unwrap_or(0.0)
            };
            let shape = m.shape.at(at);
            let geom = match shape.as_ref() {
                kerf_model::MaskShape::Rect([l, t, r, b]) => MaskGeom::Rect([
                    (l * w + ox) as f32,
                    (t * h + oy) as f32,
                    (r * w + ox) as f32,
                    (b * h + oy) as f32,
                ]),
                kerf_model::MaskShape::Ellipse([x, y, rx, ry]) => MaskGeom::Ellipse([
                    (x * w + ox) as f32,
                    (y * h + oy) as f32,
                    (rx * w) as f32,
                    (ry * h) as f32,
                ]),
                kerf_model::MaskShape::Polygon { points, soft, .. } => MaskGeom::Polygon {
                    points: points
                        .iter()
                        .map(|[x, y]| [(x * w + ox) as f32, (y * h + oy) as f32])
                        .collect(),
                    soft: soft.iter().map(|s| (s * scale) as f32).collect(),
                },
                kerf_model::MaskShape::Moving(keys) => match keys.first().map(|k| &k.shape) {
                    Some(kerf_model::MaskShape::Rect([l, t, r, b])) => MaskGeom::Rect([
                        (l * w + ox) as f32,
                        (t * h + oy) as f32,
                        (r * w + ox) as f32,
                        (b * h + oy) as f32,
                    ]),
                    Some(kerf_model::MaskShape::Ellipse([x, y, rx, ry])) => MaskGeom::Ellipse([
                        (x * w + ox) as f32,
                        (y * h + oy) as f32,
                        (rx * w) as f32,
                        (ry * h) as f32,
                    ]),
                    Some(kerf_model::MaskShape::Polygon { points, soft, .. }) => {
                        MaskGeom::Polygon {
                            points: points
                                .iter()
                                .map(|[x, y]| [(x * w + ox) as f32, (y * h + oy) as f32])
                                .collect(),
                            soft: soft.iter().map(|s| (s * scale) as f32).collect(),
                        }
                    }
                    _ => MaskGeom::Polygon {
                        points: Vec::new(),
                        soft: Vec::new(),
                    },
                },
            };
            Some(MaskSpec {
                geom,
                feather: (number("feather").max(0.0) * scale) as f32,
                expansion: (number("expansion") * scale) as f32,
                opacity: number("opacity").clamp(0.0, 1.0) as f32,
                inverted: m.inverted,
                mode,
            })
        })
        .collect()
}

/// A rectangle by its edges: left, top, right, bottom.
fn edges(rect: Rect) -> [f32; 4] {
    [
        rect.x as f32,
        rect.y as f32,
        rect.right() as f32,
        rect.bottom() as f32,
    ]
}

/// How far each pixel of `picture` is from its outline, as far as a bevel `width` pixels wide asks.
/// `drawn` with each pixel blurred by its own radius, as `focus::blurred` makes it on the CPU: the same
/// box, radii, and sizes, from what the frame has drawn so far, which takes waiting for it.
fn gpu_out_of_focus(
    frame: &mut GpuFrame<'static>,
    scene: &three_d::Scene,
    drawn: GpuPicture,
    depths: &kerf_gpu::depth::Depths,
    zero_no_depth: bool,
) -> Option<GpuPicture> {
    let focus = scene.focus_for_gpu(zero_no_depth);
    let found = frame.focus_found(&drawn, depths, &focus)?;
    let (w, h) = (drawn.w as usize, drawn.h as usize);
    // With no alpha there is nothing to spread, and with no radius nowhere to spread it.
    if found.right < found.left || found.most < super::focus::NO_BLUR {
        return Some(drawn);
    }
    let margin = super::focus::margin(found.reach);
    let area = [
        found.left.saturating_sub(margin),
        found.top.saturating_sub(margin),
        (found.right + margin).min(w - 1),
        (found.bottom + margin).min(h - 1),
    ];
    let levels = super::focus::levels(found.least, found.most);
    let mut gathered = Vec::with_capacity(levels.len());
    for (index, radius) in levels.iter().enumerate() {
        // A radius this small is the picture itself.
        if *radius < super::focus::NO_BLUR {
            gathered.push((None, *radius, 1));
            continue;
        }
        let by = super::focus::gathered_by(*radius);
        // A pixel reads the levels either side of its radius.
        let least = index.checked_sub(1).map_or(-1.0, |below| levels[below]);
        let most = levels.get(index + 1).copied().unwrap_or(f32::MAX);
        let picture = frame.focus_gathered(
            &drawn,
            depths,
            &focus,
            (*radius, by as u32),
            area,
            (least, most),
        )?;
        gathered.push((Some(picture), *radius, by));
    }
    let reading: Vec<(&GpuPicture, f32, u32)> = gathered
        .iter()
        .map(|(picture, radius, by)| (picture.as_ref().unwrap_or(&drawn), *radius, *by as u32))
        .collect();
    let out = frame.focused(depths, &focus, &reading, area, (drawn.w, drawn.h));
    drop(reading);
    for (picture, ..) in gathered {
        if let Some(picture) = picture {
            frame.release(picture);
        }
    }
    frame.release(drawn);
    out
}

fn gpu_distance(
    frame: &mut GpuFrame<'static>,
    picture: &GpuPicture,
    crop: Rect,
    width: f64,
    stretch: f64,
) -> Option<kerf_gpu::depth::Distance> {
    let first = bevel::first_jump(bevel::reaching(width, stretch));
    frame.distance(
        picture,
        edges(crop),
        &bevel::jumps(first),
        bevel::reach(first),
        stretch as f32,
    )
}
