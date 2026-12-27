//! GPU frame execution for Layer-P worlds and Layer-E `OutputGraph` compositions.

mod output_graph;

use super::*;
use gauge_gpu::{Frame as GpuFrame, Gpu, MaskCombine, MaskGeom, MaskSpec, Picture as GpuPicture};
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
pub fn gpu_settled(within: Duration) -> bool {
    let (still, _) = WARMED
        .wait_timeout_while(warming(), within, |still| *still)
        .unwrap_or_else(PoisonError::into_inner);
    !*still
}

/// The device, once it and every kernel are built.
fn ready_gpu() -> Option<&'static Gpu> {
    gauge_gpu::shared().filter(|gpu| gpu.depth_kernels().is_some() && gpu.pass_kernels().is_some())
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

    /// Single-channel 16-bit (or 10-bit rounded) greyscale frame at `at`.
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

    /// Directly packed 8-bit planar YUV 4:2:0 (`yuv420p`) frame finished on GPU.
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
                    gauge_color::Matrix::Bt709,
                    gauge_color::Range::Limited,
                ),
            });
        }
        let hdr = self.hdr.clone().filter(|_| self.pass == Pass::Picture);
        self.gpu_frame_as(at, scale, move |mut frame, canvas| match &hdr {
            Some(output) => {
                let sdr = frame.hdr_output(canvas, output, false);
                frame.finish_yuv420p(&sdr, gauge_gpu::YuvOutput::BT709_LIMITED)
            }
            None => frame.finish_yuv420p(canvas, gauge_gpu::YuvOutput::BT709_LIMITED),
        })
    }

    /// Directly packed 10-bit planar little-endian YUV 4:2:0 (`yuv420p10le`) frame finished on GPU.
    pub(super) fn gpu_frame_yuv420p10(&self, at: Time, scale: f64) -> Option<Frame> {
        if !self.matte.is_empty() || self.pass == Pass::Relative {
            let rgba16 = self.gpu_frame16(at, scale)?;
            let matrix = if self.hdr.is_some() && self.pass == Pass::Picture {
                gauge_color::Matrix::Bt2020Ncl
            } else {
                gauge_color::Matrix::Bt709
            };
            return Some(Frame {
                width: rgba16.width,
                height: rgba16.height,
                rgba: output::rgba16_to_yuv420p10(
                    &rgba16.rgba,
                    rgba16.width,
                    rgba16.height,
                    matrix,
                    gauge_color::Range::Limited,
                ),
            });
        }
        let yuv = match self.hdr.as_ref().filter(|_| self.pass == Pass::Picture) {
            Some(output) if output.pq => gauge_gpu::YuvOutput::BT2020_PQ_LIMITED,
            Some(_) => gauge_gpu::YuvOutput::BT2020_HLG_LIMITED,
            None => gauge_gpu::YuvOutput::BT709_LIMITED,
        };
        self.gpu_frame_as(at, scale, move |frame, canvas| {
            frame.finish_yuv420p10(canvas, yuv)
        })
    }

    /// Record and asynchronously submit one GPU frame without blocking on `device.poll`.
    pub(super) fn gpu_frame_submit_async(
        &self,
        at: Time,
        scale: f64,
        output: PassOutput,
    ) -> Option<(gauge_gpu::PendingReadback<'static>, AsyncGpuMeta)> {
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
        let canvas = self.gpu_draw_pass(&mut frame, at, scale)?;
        let needs_stretch_grey = matches!(output, PassOutput::Grey16 | PassOutput::Grey10)
            && self.pass == Pass::Relative;
        let (target, finish_mode, gpu_was_rgba16) =
            self.finish_pass_target(&mut frame, canvas, output, needs_stretch_grey, true);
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

    fn finish_pass_target(
        &self,
        frame: &mut GpuFrame<'static>,
        canvas: GpuPicture,
        output: PassOutput,
        force_grey16: bool,
        allow_yuv: bool,
    ) -> (GpuPicture, gauge_gpu::Finish, bool) {
        let hdr = self.hdr.as_ref().filter(|_| self.pass == Pass::Picture);
        let direct_grey = self.matte.is_empty() && hdr.is_none();
        let direct_yuv = allow_yuv || (self.matte.is_empty() && self.pass != Pass::Relative);
        let mut was_rgba16 = false;
        let (pic, mode) = match (output, hdr) {
            (PassOutput::Rgba8, Some(out)) => {
                let sdr = frame.hdr_output(&canvas, out, false);
                frame.release(canvas);
                (sdr, gauge_gpu::Finish::Eight)
            }
            (PassOutput::Rgba8, None) => (canvas, gauge_gpu::Finish::Eight),
            (PassOutput::Rgba16, Some(out)) => {
                let sig = frame.hdr_output(&canvas, out, true);
                frame.release(canvas);
                (sig, gauge_gpu::Finish::Signal)
            }
            (PassOutput::Rgba16, None) => (canvas, gauge_gpu::Finish::Sixteen),
            (PassOutput::Grey16, _) if direct_grey => (canvas, gauge_gpu::Finish::Grey16),
            (PassOutput::Grey10, _) if direct_grey => (
                canvas,
                if force_grey16 {
                    gauge_gpu::Finish::Grey16
                } else {
                    gauge_gpu::Finish::Grey10
                },
            ),
            (PassOutput::Grey16 | PassOutput::Grey10, Some(out)) => {
                was_rgba16 = true;
                let sig = frame.hdr_output(&canvas, out, true);
                frame.release(canvas);
                (sig, gauge_gpu::Finish::Signal)
            }
            (PassOutput::Grey16 | PassOutput::Grey10, None) => {
                was_rgba16 = true;
                (canvas, gauge_gpu::Finish::Sixteen)
            }
            (PassOutput::Yuv420p, Some(out)) => {
                let sdr = frame.hdr_output(&canvas, out, false);
                frame.release(canvas);
                let m = if direct_yuv {
                    gauge_gpu::Finish::Yuv420p(gauge_gpu::YuvOutput::BT709_LIMITED)
                } else {
                    gauge_gpu::Finish::Eight
                };
                (sdr, m)
            }
            (PassOutput::Yuv420p, None) => {
                let m = if direct_yuv {
                    gauge_gpu::Finish::Yuv420p(gauge_gpu::YuvOutput::BT709_LIMITED)
                } else {
                    gauge_gpu::Finish::Eight
                };
                (canvas, m)
            }
            (PassOutput::Yuv420p10, Some(out)) if direct_yuv => {
                let yuv = if out.pq {
                    gauge_gpu::YuvOutput::BT2020_PQ_LIMITED
                } else {
                    gauge_gpu::YuvOutput::BT2020_HLG_LIMITED
                };
                (canvas, gauge_gpu::Finish::Yuv420p10(yuv))
            }
            (PassOutput::Yuv420p10, None) if direct_yuv => (
                canvas,
                gauge_gpu::Finish::Yuv420p10(gauge_gpu::YuvOutput::BT709_LIMITED),
            ),
            (PassOutput::Yuv420p10, Some(out)) => {
                let sig = frame.hdr_output(&canvas, out, true);
                frame.release(canvas);
                (sig, gauge_gpu::Finish::Signal)
            }
            (PassOutput::Yuv420p10, None) => (canvas, gauge_gpu::Finish::Sixteen),
        };
        (pic, mode, was_rgba16)
    }

    fn gpu_draw_pass(
        &self,
        frame: &mut GpuFrame<'static>,
        at: Time,
        scale: f64,
    ) -> Option<GpuPicture> {
        let use_opt = self.pass == Pass::Picture && self.current_optical_oracle().is_active();
        let mut canvas = self.gpu_draw_sequence(frame, 0, at, scale)?;
        if self.pass == Pass::Motion {
            canvas = frame.whole_or_nothing(canvas)?;
        } else if use_opt {
            canvas = self.refine_picture_gpu(frame, canvas, at, scale, None);
        }
        Some(canvas)
    }

    fn gpu_draw_sequence(
        &self,
        frame: &mut GpuFrame<'static>,
        index: usize,
        at: Time,
        scale: f64,
    ) -> Option<GpuPicture> {
        let plan = &self.sequences[index];
        let (w, h) = output_size(plan.width, plan.height, scale);
        if let Some(graph) = plan.output.as_ref() {
            return self.gpu_draw_output_graph(frame, plan, graph, at, scale, (w, h));
        }
        let pass = self.current_pass();
        if let Some(pic) = self.gpu_render_default_world_pass(frame, plan, at, (w, h), pass) {
            return Some(pic);
        }
        Some(frame.clear(w as u32, h as u32))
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
        let canvas = self.gpu_draw_pass(&mut frame, at, scale)?;
        let rgba = finish(frame, &canvas)?;
        Some(Frame {
            width: w as u32,
            height: h as u32,
            rgba,
        })
    }

    /// Draw multiple same-sequence AOV passes simultaneously inside ONE [`GpuFrame`].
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
                        && drawing.ids == drawings[a.first].ids =>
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

        primary.sort_by_key(|&i| {
            if drawings[i].pass == Pass::Picture {
                0u8
            } else {
                1u8
            }
        });

        let has_derived_consumer: std::collections::HashSet<usize> =
            derived.iter().map(|&(_, src)| src).collect();

        let mut frame = gpu.frame();
        let mut queued: Vec<(usize, gauge_gpu::Finish, gauge_gpu::QueuedOutput)> =
            Vec::with_capacity(primary.len());
        for &i in &primary {
            let drawing = drawings[i];
            let fmt = outputs[i];
            let Some(canvas) = drawing.gpu_draw_pass(&mut frame, at, scale) else {
                return results;
            };
            let force_grey16 = drawing.pass == Pass::Relative || has_derived_consumer.contains(&i);
            let (out_pic, finish_mode, _) =
                drawing.finish_pass_target(&mut frame, canvas, fmt, force_grey16, false);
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
                (PassOutput::Grey16, gauge_gpu::Finish::Grey16) => {
                    if drawings[i].pass == Pass::Relative {
                        output::stretch_grey16_in_place(&mut bytes, false);
                    }
                }
                (PassOutput::Grey10, gauge_gpu::Finish::Grey16) => {
                    if drawings[i].pass == Pass::Relative {
                        output::stretch_grey16_in_place(&mut bytes, true);
                    } else if has_derived_consumer.contains(&i) {
                        deferred_grey10.push(i);
                    } else {
                        output::grey16_to_grey10_in_place(&mut bytes);
                    }
                }
                (PassOutput::Grey10, gauge_gpu::Finish::Grey10) => {}
                (PassOutput::Grey16 | PassOutput::Grey10, _) => {
                    drawings[i].finish_pass_bytes16(&mut bytes);
                    bytes = output::rgba16_to_grey(&bytes, fmt == PassOutput::Grey10);
                }
                (PassOutput::Yuv420p, gauge_gpu::Finish::Yuv420p(_))
                | (PassOutput::Yuv420p10, gauge_gpu::Finish::Yuv420p10(_)) => {}
                (PassOutput::Yuv420p, _) => {
                    drawings[i].finish_pass_bytes(&mut bytes);
                    bytes = output::rgba8_to_yuv420p(
                        &bytes,
                        w as u32,
                        h as u32,
                        gauge_color::Matrix::Bt709,
                        gauge_color::Range::Limited,
                    );
                }
                (PassOutput::Yuv420p10, _) => {
                    drawings[i].finish_pass_bytes16(&mut bytes);
                    let matrix = if drawings[i].hdr.is_some() && drawings[i].pass == Pass::Picture {
                        gauge_color::Matrix::Bt2020Ncl
                    } else {
                        gauge_color::Matrix::Bt709
                    };
                    bytes = output::rgba16_to_yuv420p10(
                        &bytes,
                        w as u32,
                        h as u32,
                        matrix,
                        gauge_color::Range::Limited,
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
            Accel::Always | Accel::Settled => ready_gpu(),
            Accel::Auto => {
                static STARTED: Once = Once::new();
                static READY: AtomicBool = AtomicBool::new(false);
                STARTED.call_once(|| {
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
        let mut why = Vec::new();
        if let Some(graph) = plan.output.as_ref() {
            self.why_output_graph_on_cpu(gpu, plan, graph, at, scale, &mut why);
        } else {
            let (w, h) = output_size(plan.width, plan.height, scale);
            if !gpu.fits(w, h) {
                why.push(format!("{w}x{h} is larger than the GPU can hold"));
            }
        }
        if why.is_empty() {
            why.push("something in it has no kernel".to_owned());
        }
        why
    }

    /// Whether the GPU would draw the frame at `at`.
    pub(crate) fn draws_on_gpu(&self, at: Time, scale: f64) -> bool {
        self.gpu()
            .is_some_and(|gpu| self.gpu_can_draw(gpu, 0, at, scale.clamp(1.0 / 16.0, 1.0)))
    }

    /// Whether the GPU can draw sequence `index` at `at` and `scale`.
    fn gpu_can_draw(&self, gpu: &Gpu, index: usize, at: Time, scale: f64) -> bool {
        let plan = &self.sequences[index];
        if let Some(graph) = plan.output.as_ref() {
            return self.gpu_can_draw_output_graph(gpu, plan, graph, at, scale);
        }
        let (w, h) = output_size(plan.width, plan.height, scale);
        gpu.fits(w, h)
    }
}

fn build_gpu_shape_params(
    params: &Params,
    effects: &[Effect],
    run: &SourceRun,
) -> Option<gauge_gpu::motion::GpuShapeData> {
    use gauge_gpu::motion::{GpuPaint, GpuShapeData, GpuStrokeSeg, TILE_SIZE};
    const MAX_FILL_BAND_REFS: usize = 512_000;
    const MAX_STROKE_TILE_REFS: usize = 2_000_000;

    let (w, h) = run.picture();
    if w == 0 || h == 0 {
        return None;
    }
    let (shape, center) = gauge_motion::shape_for_params(params, effects, run);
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
        gauge_motion::Paint::Solid(c) => GpuPaint::Solid(c),
        gauge_motion::Paint::Linear { from, to, colors } => GpuPaint::Linear { from, to, colors },
        gauge_motion::Paint::Radial { from, to, colors } => GpuPaint::Radial { from, to, colors },
        gauge_motion::Paint::Corners(colors) => GpuPaint::Corners(colors),
        gauge_motion::Paint::Checker { from, cell, colors } => {
            GpuPaint::Checker { from, cell, colors }
        }
        gauge_motion::Paint::Grid {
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
        gauge_motion::Paint::Dots {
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
        gauge_motion::Paint::Triangles {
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

/// Convert cutting masks at `at` into analytic GPU [`MaskSpec`] primitives.
fn gpu_mask_specs(
    masks: &[gauge_model::Mask],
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
                gauge_model::MaskMode::Add => MaskCombine::Add,
                gauge_model::MaskMode::Subtract => MaskCombine::Subtract,
                gauge_model::MaskMode::Intersect => MaskCombine::Intersect,
                gauge_model::MaskMode::Lighten => MaskCombine::Lighten,
                gauge_model::MaskMode::Darken => MaskCombine::Darken,
                gauge_model::MaskMode::Difference => MaskCombine::Difference,
                gauge_model::MaskMode::None => return None,
            };
            let number = |name: &str| {
                m.params
                    .get(name)
                    .and_then(|param| param.value_at(at).as_number())
                    .or_else(|| {
                        gauge_model::Catalog::builtin()
                            .mask_prop(name)
                            .and_then(|def| def.default.as_number())
                    })
                    .unwrap_or(0.0)
            };
            let shape = m.shape.at(at);
            let geom = match shape.as_ref() {
                gauge_model::MaskShape::Rect([l, t, r, b]) => MaskGeom::Rect([
                    (l * w + ox) as f32,
                    (t * h + oy) as f32,
                    (r * w + ox) as f32,
                    (b * h + oy) as f32,
                ]),
                gauge_model::MaskShape::Ellipse([x, y, rx, ry]) => MaskGeom::Ellipse([
                    (x * w + ox) as f32,
                    (y * h + oy) as f32,
                    (rx * w) as f32,
                    (ry * h) as f32,
                ]),
                gauge_model::MaskShape::Polygon { points, soft, .. } => MaskGeom::Polygon {
                    points: points
                        .iter()
                        .map(|[x, y]| [(x * w + ox) as f32, (y * h + oy) as f32])
                        .collect(),
                    soft: soft.iter().map(|s| (s * scale) as f32).collect(),
                },
                gauge_model::MaskShape::Moving(keys) => match keys.first().map(|k| &k.shape) {
                    Some(gauge_model::MaskShape::Rect([l, t, r, b])) => MaskGeom::Rect([
                        (l * w + ox) as f32,
                        (t * h + oy) as f32,
                        (r * w + ox) as f32,
                        (b * h + oy) as f32,
                    ]),
                    Some(gauge_model::MaskShape::Ellipse([x, y, rx, ry])) => MaskGeom::Ellipse([
                        (x * w + ox) as f32,
                        (y * h + oy) as f32,
                        (rx * w) as f32,
                        (ry * h) as f32,
                    ]),
                    Some(gauge_model::MaskShape::Polygon { points, soft, .. }) => {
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
