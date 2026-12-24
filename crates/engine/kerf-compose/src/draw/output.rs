//! A program's frames as they leave it: kept in memory and on disk by a number for all they are
//! drawn from ([`Drawing::frame_key`]), one clip alone untouched given as decoded, drawn on the GPU
//! where it can draw them and else on the CPU, and brought out of linear light, at 8 bits or 16,
//! a depth pass stretched to its own nearest and farthest and a matte made of an ids pass.

use super::*;
use crate::disk;

/// A motion pass's picture with every pixel a thing's or nothing's. One that things cover half
/// of or more says how far they go, as if they covered it all, and one they cover less of says
/// nothing: left as it is drawn, a pixel part covered over nothing is a darker color, which reads
/// as something going up and to the left.
pub(super) fn whole_or_nothing(image: &mut Image) {
    image.px.par_chunks_mut(4).for_each(|pixel| {
        let covered = pixel[3];
        if covered >= 0.5 {
            for channel in &mut pixel[..3] {
                *channel /= covered;
            }
            pixel[3] = 1.0;
        } else {
            pixel.fill(0.0);
        }
    });
}

/// Per-slot metadata held alongside an in-flight [`kerf_gpu::PendingReadback`] in
/// [`Drawing::stream_frames_as`].
struct AsyncSlotMeta {
    at: Time,
    width: u32,
    height: u32,
    output: PassOutput,
    needs_stretch_grey: bool,
    gpu_was_rgba16: bool,
    kept: Option<u64>,
    on_disk: Option<(u128, disk::DiskFormat)>,
}

/// A frame being drawn, which the drawings that share their work are told the drawing is done
/// with once it is, whichever way it was drawn ([`Drawing::done_with`]).
pub(super) struct DoneWith<'a>(pub(super) &'a Drawing, pub(super) Time);

impl Drop for DoneWith<'_> {
    fn drop(&mut self) {
        self.0.done_with(self.1);
    }
}

/// Store `frame` into whichever of the in-memory and on-disk caches are active, cloning pixel
/// bytes at most once and sharing the `Arc<Frame>` across both when both are active.
fn cache_frame(
    kept: Option<u64>,
    disk: Option<(&Arc<disk::DiskFrames>, u128, disk::DiskFormat)>,
    frame: &Frame,
) {
    if kept.is_none() && disk.is_none() {
        return;
    }
    let shared = Arc::new(frame.clone());
    if let Some(key) = kept {
        frames::put_shared(key, shared.clone());
    }
    if let Some((disk, dkey, fmt)) = disk {
        disk.put_as_shared(dkey, fmt, shared);
    }
}

impl Drawing {
    /// The picture at sequence time `at` over black, at `scale` of the
    /// canvas (1 is full size).
    pub fn frame(&self, at: Time, scale: f64) -> Frame {
        let _done = DoneWith(self, at);
        let key = (self.keep_frames || self.disk.is_some())
            .then(|| self.frame_key(at, scale))
            .flatten();
        let kept = key.filter(|_| self.keep_frames);
        if let Some(frame) = kept.and_then(frames::get) {
            return frame;
        }
        let on_disk = self.disk_key(key, at, scale);
        if let Some((disk, key)) = self.disk.as_ref().zip(on_disk)
            && let Some(frame) = disk.get(key, false)
        {
            if let Some(kept) = kept {
                frames::put(kept, frame.clone());
            }
            return frame;
        }
        let frame = self.draw_frame(at, scale);
        cache_frame(
            kept,
            self.disk
                .as_ref()
                .zip(on_disk)
                .map(|(d, k)| (d, k, disk::DiskFormat::Rgba8)),
            &frame,
        );
        frame
    }

    /// See [`Compositor::flush_frames`](crate::Compositor::flush_frames).
    pub fn flush_frames(&self) {
        if let Some(disk) = &self.disk {
            disk.flush();
        }
    }

    /// A frame's key on disk: longer than in memory, since it stays longer and there are more.
    pub(super) fn disk_key(&self, key: Option<u64>, at: Time, scale: f64) -> Option<u128> {
        self.disk.as_ref()?;
        let first = key?;
        let mut hash = DefaultHasher::new();
        first.hash(&mut hash);
        scale.clamp(1.0 / 16.0, 1.0).to_bits().hash(&mut hash);
        self.hdr.as_ref().map(|output| output.pq).hash(&mut hash);
        self.hash_sequence(&mut hash, 0, at)?;
        Some(u128::from(first) << 64 | u128::from(hash.finish()))
    }

    /// See [`Compositor::frame16`](crate::Compositor::frame16).
    pub fn frame16(&self, at: Time, scale: f64) -> Frame {
        let _done = DoneWith(self, at);
        let key = self
            .disk
            .is_some()
            .then(|| self.frame_key(at, scale))
            .flatten();
        let on_disk = self.disk_key(key, at, scale);
        if let Some((disk, key)) = self.disk.as_ref().zip(on_disk)
            && let Some(frame) = disk.get(key, true)
        {
            return frame;
        }
        let frame = self.draw_frame16(at, scale);
        if let Some((disk, key)) = self.disk.as_ref().zip(on_disk) {
            disk.put(key, true, frame.clone());
        }
        frame
    }

    /// Draw a single frame encoded according to `output` (`Rgba8`, `Rgba16`, `Grey16`, `Grey10`,
    /// `Yuv420p`, or `Yuv420p10`).
    pub fn frame_as(&self, at: Time, scale: f64, output: PassOutput) -> Frame {
        match output {
            PassOutput::Rgba8 => self.frame(at, scale),
            PassOutput::Rgba16 => self.frame16(at, scale),
            PassOutput::Grey16 | PassOutput::Grey10 => {
                let ten_bit = output == PassOutput::Grey10;
                let _done = DoneWith(self, at);
                let key = self
                    .disk
                    .is_some()
                    .then(|| self.frame_key(at, scale))
                    .flatten();
                let on_disk = self.disk_key(key, at, scale);
                if let Some((disk, dkey)) = self.disk.as_ref().zip(on_disk)
                    && let Some(rgba16) = disk.get(dkey, true)
                {
                    return Frame {
                        width: rgba16.width,
                        height: rgba16.height,
                        rgba: rgba16_to_grey(&rgba16.rgba, ten_bit),
                    };
                }
                let clamped = scale.clamp(1.0 / 16.0, 1.0);
                if let Some(frame) = self.gpu_frame_grey(at, clamped, ten_bit) {
                    return frame;
                }
                let rgba16 = self.draw_frame16(at, clamped);
                Frame {
                    width: rgba16.width,
                    height: rgba16.height,
                    rgba: rgba16_to_grey(&rgba16.rgba, ten_bit),
                }
            }
            PassOutput::Yuv420p => {
                let _done = DoneWith(self, at);
                let key = self
                    .disk
                    .is_some()
                    .then(|| self.frame_key(at, scale))
                    .flatten();
                let on_disk = self.disk_key(key, at, scale);
                if let Some((disk, dkey)) = self.disk.as_ref().zip(on_disk)
                    && let Some(frame) = disk.get_as(dkey, disk::DiskFormat::Yuv420p)
                {
                    return frame;
                }
                let clamped = scale.clamp(1.0 / 16.0, 1.0);
                let frame = self
                    .gpu_frame_yuv420p(at, clamped)
                    .unwrap_or_else(|| self.draw_cpu_yuv420p(at, clamped));
                if let Some((disk, dkey)) = self.disk.as_ref().zip(on_disk) {
                    disk.put_as(dkey, disk::DiskFormat::Yuv420p, frame.clone());
                }
                frame
            }
            PassOutput::Yuv420p10 => {
                let _done = DoneWith(self, at);
                let key = self
                    .disk
                    .is_some()
                    .then(|| self.frame_key(at, scale))
                    .flatten();
                let on_disk = self.disk_key(key, at, scale);
                if let Some((disk, dkey)) = self.disk.as_ref().zip(on_disk)
                    && let Some(frame) = disk.get_as(dkey, disk::DiskFormat::Yuv420p10)
                {
                    return frame;
                }
                let clamped = scale.clamp(1.0 / 16.0, 1.0);
                let frame = self
                    .gpu_frame_yuv420p10(at, clamped)
                    .unwrap_or_else(|| self.draw_cpu_yuv420p10(at, clamped));
                if let Some((disk, dkey)) = self.disk.as_ref().zip(on_disk) {
                    disk.put_as(dkey, disk::DiskFormat::Yuv420p10, frame.clone());
                }
                frame
            }
        }
    }

    /// Stream `times` in order using a 2-slot asynchronous GPU staging readback ring so GPU
    /// execution and DMA of frame `N + 1` overlap with `emit` (e.g. FFmpeg pipe writes) of
    /// frame `N`. Falls back transparently to CPU drawing for frames that cannot run on GPU,
    /// preserving strict frame ordering and clean cancellation without leaking staging buffers.
    pub fn stream_frames_as<E>(
        &self,
        times: &[Time],
        scale: f64,
        output: PassOutput,
        mut check_stop: impl FnMut() -> std::result::Result<(), E>,
        mut emit: impl FnMut(Frame) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let clamped = scale.clamp(1.0 / 16.0, 1.0);
        let disk_format = match output {
            PassOutput::Rgba8 => Some(disk::DiskFormat::Rgba8),
            PassOutput::Rgba16 => Some(disk::DiskFormat::Rgba16),
            PassOutput::Yuv420p => Some(disk::DiskFormat::Yuv420p),
            PassOutput::Yuv420p10 => Some(disk::DiskFormat::Yuv420p10),
            PassOutput::Grey16 | PassOutput::Grey10 => None,
        };
        let mut ring: kerf_gpu::ReadbackRing<'static, AsyncSlotMeta> =
            kerf_gpu::ReadbackRing::new();

        let finish_slot = |bytes: Option<Vec<u8>>,
                           meta: AsyncSlotMeta,
                           emit: &mut dyn FnMut(Frame) -> std::result::Result<(), E>|
         -> std::result::Result<(), E> {
            let frame = match bytes {
                Some(mut raw) => {
                    match meta.output {
                        PassOutput::Rgba8 => self.finish_pass_bytes(&mut raw),
                        PassOutput::Rgba16 => self.finish_pass_bytes16(&mut raw),
                        PassOutput::Grey16 | PassOutput::Grey10 if meta.gpu_was_rgba16 => {
                            self.finish_pass_bytes16(&mut raw);
                            raw = rgba16_to_grey(&raw, meta.output == PassOutput::Grey10);
                        }
                        PassOutput::Grey16 | PassOutput::Grey10 if meta.needs_stretch_grey => {
                            stretch_grey16_in_place(&mut raw, meta.output == PassOutput::Grey10);
                        }
                        PassOutput::Grey16
                        | PassOutput::Grey10
                        | PassOutput::Yuv420p
                        | PassOutput::Yuv420p10 => {}
                    }
                    Frame {
                        width: meta.width,
                        height: meta.height,
                        rgba: raw,
                    }
                }
                None => self.draw_cpu_as(meta.at, clamped, meta.output),
            };
            cache_frame(
                meta.kept,
                self.disk
                    .as_ref()
                    .zip(meta.on_disk)
                    .map(|(disk, (dkey, fmt))| (disk, dkey, fmt)),
                &frame,
            );
            emit(frame)
        };

        for &at in times {
            check_stop()?;
            let _done = DoneWith(self, at);
            let want_mem = self.keep_frames && output == PassOutput::Rgba8;
            let key = (want_mem || self.disk.is_some())
                .then(|| self.frame_key(at, clamped))
                .flatten();
            let kept = want_mem.then_some(key).flatten();
            if let Some(frame) = kept.and_then(frames::get) {
                while let Some((bytes, meta)) = ring.pop() {
                    check_stop()?;
                    finish_slot(bytes, meta, &mut emit)?;
                }
                emit(frame)?;
                continue;
            }
            let on_disk = self.disk_key(key, at, clamped);
            if let (Some(disk), Some(dkey)) = (self.disk.as_ref(), on_disk) {
                let hit = match disk_format {
                    Some(fmt) => disk.get_as(dkey, fmt),
                    None => disk.get(dkey, true).map(|rgba16| Frame {
                        width: rgba16.width,
                        height: rgba16.height,
                        rgba: rgba16_to_grey(&rgba16.rgba, output == PassOutput::Grey10),
                    }),
                };
                if let Some(frame) = hit {
                    if let Some(kept) = kept {
                        frames::put(kept, frame.clone());
                    }
                    while let Some((bytes, meta)) = ring.pop() {
                        check_stop()?;
                        finish_slot(bytes, meta, &mut emit)?;
                    }
                    emit(frame)?;
                    continue;
                }
            }

            if let Some((pending, gpu_meta)) = self.gpu_frame_submit_async(at, clamped, output) {
                let slot_meta = AsyncSlotMeta {
                    at,
                    width: gpu_meta.width,
                    height: gpu_meta.height,
                    output,
                    needs_stretch_grey: gpu_meta.needs_stretch_grey,
                    gpu_was_rgba16: gpu_meta.gpu_was_rgba16,
                    kept,
                    on_disk: on_disk.zip(disk_format),
                };
                if let Some((bytes, older)) = ring.push(pending, slot_meta) {
                    check_stop()?;
                    finish_slot(bytes, older, &mut emit)?;
                }
            } else {
                while let Some((bytes, meta)) = ring.pop() {
                    check_stop()?;
                    finish_slot(bytes, meta, &mut emit)?;
                }
                let frame = self.draw_cpu_as(at, clamped, output);
                cache_frame(
                    kept,
                    self.disk
                        .as_ref()
                        .zip(on_disk.zip(disk_format))
                        .map(|(disk, (dkey, fmt))| (disk, dkey, fmt)),
                    &frame,
                );
                emit(frame)?;
            }
        }

        while let Some((bytes, meta)) = ring.pop() {
            check_stop()?;
            finish_slot(bytes, meta, &mut emit)?;
        }
        Ok(())
    }

    fn draw_cpu_as(&self, at: Time, scale: f64, output: PassOutput) -> Frame {
        match output {
            PassOutput::Rgba8 => self.draw_frame(at, scale),
            PassOutput::Rgba16 => self.draw_frame16(at, scale),
            PassOutput::Grey16 | PassOutput::Grey10 => {
                let rgba16 = self.draw_frame16(at, scale);
                Frame {
                    width: rgba16.width,
                    height: rgba16.height,
                    rgba: rgba16_to_grey(&rgba16.rgba, output == PassOutput::Grey10),
                }
            }
            PassOutput::Yuv420p => self.draw_cpu_yuv420p(at, scale),
            PassOutput::Yuv420p10 => self.draw_cpu_yuv420p10(at, scale),
        }
    }

    pub(super) fn draw_cpu_yuv420p(&self, at: Time, scale: f64) -> Frame {
        let rgba8 = self.draw_frame(at, scale);
        Frame {
            width: rgba8.width,
            height: rgba8.height,
            rgba: rgba8_to_yuv420p(
                &rgba8.rgba,
                rgba8.width,
                rgba8.height,
                kerf_color::Matrix::Bt709,
                kerf_color::Range::Limited,
            ),
        }
    }

    pub(super) fn draw_cpu_yuv420p10(&self, at: Time, scale: f64) -> Frame {
        let rgba16 = self.draw_frame16(at, scale);
        let matrix = if self.hdr.is_some() && self.pass == Pass::Picture {
            kerf_color::Matrix::Bt2020Ncl
        } else {
            kerf_color::Matrix::Bt709
        };
        Frame {
            width: rgba16.width,
            height: rgba16.height,
            rgba: rgba16_to_yuv420p10(
                &rgba16.rgba,
                rgba16.width,
                rgba16.height,
                matrix,
                kerf_color::Range::Limited,
            ),
        }
    }

    /// Draw multiple passes of a sequence simultaneously at `(at, scale)` with per-pass pixel
    /// encoding `outputs`, sharing one GPU frame, one 3D scene setup, one lock-free tile-binned
    /// mesh grid (`BinnedMeshes`), and one command submission + readback across all GPU-eligible
    /// passes (deriving `Pass::Relative` from `Pass::Depth` and mattes from `Pass::Ids` without
    /// extra GPU passes).
    pub fn draw_passes_as(
        drawings: &[&Drawing],
        outputs: &[PassOutput],
        at: Time,
        scale: f64,
    ) -> Vec<Frame> {
        assert_eq!(drawings.len(), outputs.len());
        if drawings.is_empty() {
            return Vec::new();
        }
        if drawings.len() == 1 {
            return vec![drawings[0].frame_as(at, scale, outputs[0])];
        }
        let _dones: Vec<DoneWith<'_>> = drawings.iter().map(|d| DoneWith(d, at)).collect();
        let mut out: Vec<Option<Frame>> = vec![None; drawings.len()];
        let mut keys: Vec<(Option<u64>, Option<u128>)> = Vec::with_capacity(drawings.len());
        let mut missing_idx: Vec<usize> = Vec::with_capacity(drawings.len());
        for (i, (d, &fmt)) in drawings.iter().zip(outputs).enumerate() {
            let disk_fmt = match fmt {
                PassOutput::Rgba8 => disk::DiskFormat::Rgba8,
                PassOutput::Rgba16 | PassOutput::Grey16 | PassOutput::Grey10 => {
                    disk::DiskFormat::Rgba16
                }
                PassOutput::Yuv420p => disk::DiskFormat::Yuv420p,
                PassOutput::Yuv420p10 => disk::DiskFormat::Yuv420p10,
            };
            let mem_cacheable = matches!(fmt, PassOutput::Rgba8);
            let key = if !mem_cacheable {
                d.disk.is_some().then(|| d.frame_key(at, scale)).flatten()
            } else {
                (d.keep_frames || d.disk.is_some())
                    .then(|| d.frame_key(at, scale))
                    .flatten()
            };
            let kept = mem_cacheable
                .then_some(key)
                .flatten()
                .filter(|_| d.keep_frames);
            if let Some(frame) = kept.and_then(frames::get) {
                out[i] = Some(frame);
                keys.push((kept, None));
                continue;
            }
            let on_disk = d.disk_key(key, at, scale);
            if let Some((disk, dkey)) = d.disk.as_ref().zip(on_disk)
                && let Some(cached) = disk.get_as(dkey, disk_fmt)
            {
                let frame = match fmt {
                    PassOutput::Grey16 => Frame {
                        width: cached.width,
                        height: cached.height,
                        rgba: rgba16_to_grey(&cached.rgba, false),
                    },
                    PassOutput::Grey10 => Frame {
                        width: cached.width,
                        height: cached.height,
                        rgba: rgba16_to_grey(&cached.rgba, true),
                    },
                    PassOutput::Rgba8
                    | PassOutput::Rgba16
                    | PassOutput::Yuv420p
                    | PassOutput::Yuv420p10 => cached,
                };
                if let Some(kept) = kept {
                    frames::put(kept, frame.clone());
                }
                out[i] = Some(frame);
                keys.push((kept, on_disk));
                continue;
            }
            keys.push((kept, on_disk));
            missing_idx.push(i);
        }

        if missing_idx.len() >= 2 {
            let missing_drawings: Vec<&Drawing> =
                missing_idx.iter().map(|&i| drawings[i]).collect();
            let missing_outputs: Vec<PassOutput> =
                missing_idx.iter().map(|&i| outputs[i]).collect();
            let gpu_frames = Self::gpu_frame_passes(&missing_drawings, &missing_outputs, at, scale);
            for (slot, drawn) in missing_idx.iter().zip(gpu_frames) {
                if let Some(frame) = drawn {
                    let fmt = outputs[*slot];
                    let (kept, on_disk) = keys[*slot];
                    let put_fmt = match fmt {
                        PassOutput::Rgba8 => Some(disk::DiskFormat::Rgba8),
                        PassOutput::Rgba16 => Some(disk::DiskFormat::Rgba16),
                        PassOutput::Yuv420p => Some(disk::DiskFormat::Yuv420p),
                        PassOutput::Yuv420p10 => Some(disk::DiskFormat::Yuv420p10),
                        PassOutput::Grey16 | PassOutput::Grey10 => None,
                    };
                    cache_frame(
                        kept,
                        put_fmt
                            .zip(drawings[*slot].disk.as_ref().zip(on_disk))
                            .map(|(disk_fmt, (disk, dkey))| (disk, dkey, disk_fmt)),
                        &frame,
                    );
                    out[*slot] = Some(frame);
                }
            }
        }

        out.into_iter()
            .enumerate()
            .map(|(i, frame)| match frame {
                Some(frame) => frame,
                None => {
                    let fmt = outputs[i];
                    let clamped = scale.clamp(1.0 / 16.0, 1.0);
                    let frame = match fmt {
                        PassOutput::Rgba8 => drawings[i].draw_frame(at, scale),
                        PassOutput::Rgba16 => drawings[i].draw_frame16(at, scale),
                        PassOutput::Grey16 | PassOutput::Grey10 => {
                            let ten_bit = fmt == PassOutput::Grey10;
                            if let Some(grey) = drawings[i].gpu_frame_grey(at, clamped, ten_bit) {
                                grey
                            } else {
                                let rgba16 = drawings[i].draw_frame16(at, clamped);
                                Frame {
                                    width: rgba16.width,
                                    height: rgba16.height,
                                    rgba: rgba16_to_grey(&rgba16.rgba, ten_bit),
                                }
                            }
                        }
                        PassOutput::Yuv420p => drawings[i]
                            .gpu_frame_yuv420p(at, clamped)
                            .unwrap_or_else(|| drawings[i].draw_cpu_yuv420p(at, clamped)),
                        PassOutput::Yuv420p10 => drawings[i]
                            .gpu_frame_yuv420p10(at, clamped)
                            .unwrap_or_else(|| drawings[i].draw_cpu_yuv420p10(at, clamped)),
                    };
                    let (kept, on_disk) = keys[i];
                    let put_fmt = match fmt {
                        PassOutput::Rgba8 => Some(disk::DiskFormat::Rgba8),
                        PassOutput::Rgba16 => Some(disk::DiskFormat::Rgba16),
                        PassOutput::Yuv420p => Some(disk::DiskFormat::Yuv420p),
                        PassOutput::Yuv420p10 => Some(disk::DiskFormat::Yuv420p10),
                        PassOutput::Grey16 | PassOutput::Grey10 => None,
                    };
                    cache_frame(
                        kept,
                        put_fmt
                            .zip(drawings[i].disk.as_ref().zip(on_disk))
                            .map(|(disk_fmt, (disk, dkey))| (disk, dkey, disk_fmt)),
                        &frame,
                    );
                    frame
                }
            })
            .collect()
    }

    /// See [`Compositor::frame_passes_on_gpu`](crate::Compositor::frame_passes_on_gpu).
    pub(crate) fn frame_passes_on_gpu(
        drawings: &[&Drawing],
        at: Time,
        scale: f64,
    ) -> Vec<Option<Frame>> {
        let outputs = vec![PassOutput::Rgba8; drawings.len()];
        Self::gpu_frame_passes(drawings, &outputs, at, scale)
    }

    /// The frame at `at` as the GPU draws it, or `None` where [`Drawing::frame`] would give it to the
    /// CPU, even partway through.
    pub(crate) fn frame_on_gpu(&self, at: Time, scale: f64) -> Option<Frame> {
        self.gpu_frame(at, scale.clamp(1.0 / 16.0, 1.0))
    }

    pub(super) fn draw_frame16(&self, at: Time, scale: f64) -> Frame {
        let scale = scale.clamp(1.0 / 16.0, 1.0);
        if let Some(frame) = self.gpu_frame16(at, scale) {
            return frame;
        }
        let mut image = self.draw(0, at, scale);
        if self.pass == Pass::Motion {
            whole_or_nothing(&mut image);
        } else if self.pass == Pass::Picture {
            self.refine_picture_cpu(&mut image, at);
        }
        let mut rgba = match &self.hdr {
            Some(output) if self.pass == Pass::Picture => {
                image.to_signal16_over_black(|c| output.signal(c))
            }
            _ => image.to_rgba16_over_black(),
        };
        self.finish_pass_bytes16(&mut rgba);
        let (width, height) = (image.w as u32, image.h as u32);
        spare::keep(image);
        Frame {
            width,
            height,
            rgba,
        }
    }

    pub(super) fn draw_frame(&self, at: Time, scale: f64) -> Frame {
        if scale >= 1.0
            && self.hdr.is_none()
            && self.pass == Pass::Picture
            && !self.optical_oracle.is_active()
            && let Some(frame) = self.plain_frame(at)
        {
            return frame;
        }
        let scale = scale.clamp(1.0 / 16.0, 1.0);
        if let Some(frame) = self.gpu_frame(at, scale) {
            return frame;
        }
        let mut image = self.draw(0, at, scale);
        if self.pass == Pass::Motion {
            whole_or_nothing(&mut image);
        } else if self.pass == Pass::Picture {
            self.refine_picture_cpu(&mut image, at);
        }
        // A pass is numbers, which no display is to be fitted to.
        if let Some(output) = self.hdr.as_ref().filter(|_| self.pass == Pass::Picture) {
            image.px.par_chunks_mut(4).for_each(|pixel| {
                let sdr = output.sdr([pixel[0], pixel[1], pixel[2]]);
                pixel[..3].copy_from_slice(&sdr);
            });
        }
        let mut rgba = image.to_rgba8_over_black();
        self.finish_pass_bytes(&mut rgba);
        let (width, height) = (image.w as u32, image.h as u32);
        spare::keep(image);
        Frame {
            width,
            height,
            rgba,
        }
    }

    /// Compute finished 8-bit pass bytes directly from an unmodified source pass (`Depth` ->
    /// `Relative`, or `Ids` -> `Matte`) in a single parallel pass without an intermediate copy.
    pub(super) fn derived_pass_bytes(&self, src: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; src.len()];
        if self.pass == Pass::Relative && self.matte.is_empty() {
            let (least, most) = src
                .par_chunks(16_384)
                .map(|chunk| {
                    let (mut lo, mut hi) = (u8::MAX, 0u8);
                    for p in chunk.as_chunks::<4>().0 {
                        if p[0] > 0 {
                            lo = lo.min(p[0]);
                            hi = hi.max(p[0]);
                        }
                    }
                    (lo, hi)
                })
                .reduce(|| (u8::MAX, 0u8), |a, b| (a.0.min(b.0), a.1.max(b.1)));
            if most == 0 {
                out.par_chunks_mut(16_384)
                    .zip(src.par_chunks(16_384))
                    .for_each(|(dst, s)| dst.copy_from_slice(s));
                return out;
            }
            let mut lut = [0u8; 256];
            let span = f64::from(most - least).max(1.0);
            for v in least..=most {
                lut[usize::from(v)] = if most > least {
                    (1.0 + f64::from(v - least) / span * 254.0).round() as u8
                } else {
                    u8::MAX
                };
            }
            out.par_chunks_mut(16_384)
                .zip(src.par_chunks(16_384))
                .for_each(|(dst, s)| {
                    for (dp, sp) in dst
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(s.as_chunks::<4>().0)
                    {
                        let g = lut[usize::from(sp[0])];
                        *dp = if sp[0] > 0 { [g, g, g, sp[3]] } else { *sp };
                    }
                });
            return out;
        }
        if self.pass != Pass::Relative && !self.matte.is_empty() {
            let matte = &self.matte;
            out.par_chunks_mut(16_384)
                .zip(src.par_chunks(16_384))
                .for_each(|(dst, s)| {
                    for (dp, sp) in dst
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(s.as_chunks::<4>().0)
                    {
                        let its = matte.iter().any(|color| {
                            color[0].abs_diff(sp[0]) <= NEAR
                                && color[1].abs_diff(sp[1]) <= NEAR
                                && color[2].abs_diff(sp[2]) <= NEAR
                        });
                        let v = if its { u8::MAX } else { 0 };
                        *dp = [v, v, v, sp[3]];
                    }
                });
            return out;
        }
        out.par_chunks_mut(16_384)
            .zip(src.par_chunks(16_384))
            .for_each(|(dst, s)| dst.copy_from_slice(s));
        self.finish_pass_bytes(&mut out);
        out
    }

    /// 16-bit counterpart of [`Self::derived_pass_bytes`].
    pub(super) fn derived_pass_bytes16(&self, src: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; src.len()];
        out.par_chunks_mut(32_768)
            .zip(src.par_chunks(32_768))
            .for_each(|(dst, s)| dst.copy_from_slice(s));
        self.finish_pass_bytes16(&mut out);
        out
    }

    /// Finish 8-bit pass bytes after sRGB encoding: relative-depth stretching and matte selection.
    pub(super) fn finish_pass_bytes(&self, rgba: &mut [u8]) {
        if self.pass == Pass::Relative {
            stretch_to_its_own(rgba);
        }
        if !self.matte.is_empty() {
            rgba.par_chunks_mut(4).for_each(|pixel| {
                let its = self.matte.iter().any(|color| {
                    color
                        .iter()
                        .zip(pixel.iter())
                        .all(|(a, b)| a.abs_diff(*b) <= NEAR)
                });
                pixel[..3].fill(if its { u8::MAX } else { 0 });
            });
        }
    }

    /// Finish 16-bit pass bytes after sRGB encoding: relative-depth stretching and matte selection.
    pub(super) fn finish_pass_bytes16(&self, rgba: &mut [u8]) {
        if self.pass == Pass::Relative {
            stretch_to_its_own16(rgba);
        }
        if !self.matte.is_empty() {
            rgba.par_chunks_mut(8).for_each(|pixel| {
                let byte = |at: usize| {
                    let code = u16::from_le_bytes([pixel[at * 2], pixel[at * 2 + 1]]);
                    ((u32::from(code) * 255 + 32_767) / 65_535) as u8
                };
                let its = self
                    .matte
                    .iter()
                    .any(|color| (0..3).all(|at| color[at].abs_diff(byte(at)) <= NEAR));
                pixel[..6].fill(if its { u8::MAX } else { 0 });
            });
        }
    }

    /// Zero-Copy Tier-2 optical residual refinement recorded directly onto `frame`'s command
    /// encoder before `finish*` / `finish_async` / `queue_finish` (zero CPU readback).
    pub(super) fn refine_picture_gpu(
        &self,
        frame: &mut kerf_gpu::Frame<'_>,
        canvas: kerf_gpu::Picture,
        at: Time,
    ) -> kerf_gpu::Picture {
        if self.pass != Pass::Picture || !self.optical_oracle.is_active() {
            return canvas;
        }
        let is_cut_or_seek = {
            let mut last = self
                .optical_last_at
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cut = last.is_none_or(|prev| (at - prev).flicks().abs() > self.step.flicks() * 2);
            *last = Some(at);
            cut
        };
        let mut sess_guard = self
            .optical_session
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if sess_guard.is_none() {
            let spec = kerf_gpu::optical::OpticalSessionSpec {
                width: canvas.w,
                height: canvas.h,
                nfe: self.glint_nfe,
                ..Default::default()
            };
            match self.optical_oracle.open_session(Some(frame.gpu()), &spec) {
                Ok(s) => *sess_guard = Some(s),
                Err(_) => return canvas,
            }
        }
        let Some(session) = sess_guard.as_mut() else {
            return canvas;
        };
        if is_cut_or_seek {
            session.reset_temporal_state();
        }
        let dst = frame.take(canvas.w, canvas.h);
        let frame_idx = if self.step.flicks() > 0 {
            (at.flicks().max(0) / self.step.flicks()) as u64
        } else {
            0
        };
        let inputs = kerf_gpu::optical::OpticalFrameGpuInputs {
            width: canvas.w,
            height: canvas.h,
            frame_index: frame_idx,
            is_cut_or_seek,
            base_radiance: &canvas.view,
            indirect_diffuse: None,
            indirect_specular: None,
            volume_radiance: None,
            sss_radiance: None,
            albedo: None,
            pbr: None,
            depth: None,
            normals: None,
            motion_bwd: None,
            ids: None,
            surface_aovs: None,
            nfe_override: self.glint_nfe,
        };
        let gpu = frame.gpu();
        match session.refine_gpu(gpu, frame.encoder_mut(), &inputs, &dst.view) {
            Ok(_) => {
                frame.release(canvas);
                dst
            }
            Err(_) => {
                frame.release(dst);
                canvas
            }
        }
    }

    /// CPU fallback Tier-2 optical residual refinement on linear RGBA `image`.
    pub(super) fn refine_picture_cpu(&self, image: &mut Image, at: Time) {
        if self.pass != Pass::Picture || !self.optical_oracle.is_active() {
            return;
        }
        let (w, h) = (image.w, image.h);
        if w == 0 || h == 0 {
            return;
        }
        let is_cut_or_seek = {
            let mut last = self
                .optical_last_at
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cut = last.is_none_or(|prev| (at - prev).flicks().abs() > self.step.flicks() * 2);
            *last = Some(at);
            cut
        };
        let mut sess_guard = self
            .optical_session
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if sess_guard.is_none() {
            let spec = kerf_gpu::optical::OpticalSessionSpec {
                width: w as u32,
                height: h as u32,
                nfe: self.glint_nfe,
                ..Default::default()
            };
            match self.optical_oracle.open_session(None, &spec) {
                Ok(s) => *sess_guard = Some(s),
                Err(_) => return,
            }
        }
        let Some(session) = sess_guard.as_mut() else {
            return;
        };
        if is_cut_or_seek {
            session.reset_temporal_state();
        }
        let mut base_rgb = Vec::with_capacity(w * h * 3);
        for px in image.px.as_chunks::<4>().0 {
            base_rgb.extend_from_slice(&px[0..3]);
        }
        let frame_idx = if self.step.flicks() > 0 {
            (at.flicks().max(0) / self.step.flicks()) as u64
        } else {
            0
        };
        let inputs = kerf_gpu::optical::OpticalFrameCpuInputs {
            width: w as u32,
            height: h as u32,
            frame_index: frame_idx,
            is_cut_or_seek,
            base_rgb: &base_rgb,
            indirect_diffuse: None,
            indirect_specular: None,
            volume_radiance: None,
            sss_radiance: None,
            albedo: None,
            normals_cam: None,
            depth: None,
            pbr: None,
            motion_bwd: None,
            disocclusion: None,
            canonical_xyz: None,
            entity_id: None,
            footage_rgb: None,
            precision: None,
            anisotropy: None,
            fixed_noise: None,
            nfe_override: self.glint_nfe,
        };
        if let Ok(out) = session.refine_cpu(&inputs)
            && out.hdr_rgb.len() == w * h * 3
        {
            for (dst, src) in image
                .px
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(out.hdr_rgb.as_chunks::<3>().0)
            {
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
            }
        }
    }

    /// See [`Compositor::frame_key`](crate::Compositor::frame_key).
    pub fn frame_key(&self, at: Time, scale: f64) -> Option<u64> {
        let mut hash = DefaultHasher::new();
        scale.clamp(1.0 / 16.0, 1.0).to_bits().hash(&mut hash);
        self.hdr.as_ref().map(|output| output.pq).hash(&mut hash);
        self.captions.hash(&mut hash);
        // Only where it is not the picture, so that a picture's number is what it was.
        if self.pass != Pass::Picture {
            self.pass.hash(&mut hash);
        }
        if self.pass == Pass::Picture && self.optical_oracle.is_active() {
            kerf_gpu::optical::optical_residual_digest_u64_for(self.optical_oracle.as_ref())
                .hash(&mut hash);
            self.glint_nfe.hash(&mut hash);
        }
        // A motion pass (or a Picture pass whose active camera optics read velocity AOV) depends
        // on how far things go in a frame and the height of what the file keeps of it.
        let camera_reads_velocity = self.pass == Pass::Picture
            && self.sequences[0].active_camera(at).is_some_and(|cam| {
                !cam.effects.is_empty()
                    && kernel::required_inputs(&cam.effects)
                        .contains(kerf_kernel::program::InputMask::VELOCITY)
            });
        if self.pass == Pass::Motion || camera_reads_velocity {
            self.step.flicks().hash(&mut hash);
            self.kept.to_bits().hash(&mut hash);
        }
        self.matte.hash(&mut hash);
        // Only where it is, so that a pass drawn soft has the number it had.
        if self.hard {
            self.hard.hash(&mut hash);
        }
        // And so with this. Each clip left out keeps its place among the colors of an ids
        // pass, which the clips drawn do not say: a frame of the same clips with no other
        // in the sequence has other colors.
        if self.only_filmed {
            self.only_filmed.hash(&mut hash);
        }
        if let Some(warp) = self.sequences[0].warp.as_ref() {
            warp.eval(at).flicks().hash(&mut hash);
            warp.rate_at(at).to_bits().hash(&mut hash);
        }
        self.hash_sequence(&mut hash, 0, at)?;
        Some(hash.finish())
    }

    /// Hash everything sequence `index` at its time `at` draws from.
    pub(super) fn hash_sequence(
        &self,
        hash: &mut DefaultHasher,
        index: usize,
        at: Time,
    ) -> Option<()> {
        self.hash_sequence_of(hash, index, at, None)
    }

    /// [`Drawing::hash_sequence`], of the one track `angle` when it names one.
    pub(super) fn hash_sequence_of(
        &self,
        hash: &mut DefaultHasher,
        index: usize,
        at: Time,
        angle: Option<&Id>,
    ) -> Option<()> {
        let plan = &self.sequences[index];
        (
            plan.width,
            plan.height,
            plan.rate.fps().to_bits(),
            plan.drop_frame,
        )
            .hash(hash);
        if let Some(digest) = plan.physics_digest {
            digest.hash(hash);
            kerf_sim::accel::physics_accelerator_digest_u64().hash(hash);
            at.flicks().hash(hash);
        }
        if let Some(warp) = plan.warp.as_ref() {
            1u8.hash(hash);
            warp.eval(at).flicks().hash(hash);
            warp.rate_at(at).to_bits().hash(hash);
        } else {
            0u8.hash(hash);
        }
        if let Some(digest) = plan.audio_digest {
            digest.hash(hash);
            at.flicks().hash(hash);
        }
        for track in plan.tracks.iter().filter(|track| track.drawn(angle)) {
            for (place, shown) in track.shown.iter().enumerate() {
                if !shown.shows(at) {
                    continue;
                }
                self.hash_shown(hash, plan, shown, at)?;
                hash_pairs(hash, track, place, at)?;
            }
        }
        if self.captions {
            for caption in plan.captions.iter().filter(|caption| caption.shows(at)) {
                caption.text.hash(hash);
            }
        }
        Some(())
    }

    /// Hash everything clip `shown` of sequence `plan` at its time `at` draws from, but for the
    /// transitions that mix it: the clip, its parents, and a sequence it nests.
    fn hash_shown(
        &self,
        hash: &mut DefaultHasher,
        plan: &SequencePlan,
        shown: &Shown,
        at: Time,
    ) -> Option<()> {
        let clip = &shown.plan;
        let time = clip.clip.time_at(at);
        clip.digest?.hash(hash);
        time.flicks().hash(hash);
        clip.shown.to_bits().hash(hash);
        clip.letterboxed.hash(hash);
        // All of a parent, its place in depth with the rest, and when in it this is.
        for rig in plan.parents_of(&clip.clip) {
            rig.digest?.hash(hash);
            rig.clip.time_at(at).flicks().hash(hash);
        }
        if clip.reads_sequence_time {
            at.flicks().hash(hash);
        }
        if let Source::Nested {
            sequence: nested,
            map,
            angle,
        } = &clip.source
        {
            let inner = &self.sequences[*nested];
            let shown = map.nested_clamped(time, inner.rate, inner.duration);
            self.hash_sequence_of(hash, *nested, shown, angle.as_ref())?;
        }
        Some(())
    }

    /// A frame that is one media clip alone, untouched, at full size: its
    /// picture as decoded, which drawing it would give again.
    pub(super) fn plain_frame(&self, at: Time) -> Option<Frame> {
        let plan = &self.sequences[0];
        if self.captions && plan.captions.iter().any(|caption| caption.shows(at)) {
            return None;
        }
        let mut showing = plan
            .tracks
            .iter()
            .filter(|track| track.shows)
            .flat_map(|track| track.shown.iter().filter(|shown| shown.shows(at)));
        let shown = showing.next()?;
        if showing.next().is_some() || !shown.plan.plain {
            return None;
        }
        let Source::Media { picture } = shown.plan.source else {
            return None;
        };
        let rgba = self.pictures.rgba(picture, shown.plan.clip.time_at(at))?;
        Some(Frame {
            width: plan.width,
            height: plan.height,
            rgba,
        })
    }
}

/// Hash the transitions of `track` that mix its clip `place` at `at`, and how far each has got.
/// None where one names a track to read: what that track shows is not in the hash.
fn hash_pairs(hash: &mut DefaultHasher, track: &TrackPlan, place: usize, at: Time) -> Option<()> {
    for pair in track.pairs.iter().filter(|pair| {
        pair.start <= at && at < pair.end && (pair.from == place || pair.to == place)
    }) {
        if kernel::aux_track(&pair.params).is_some() {
            return None;
        }
        format!("{}{:?}", pair.def.id, pair.params).hash(hash);
        (pair.from == place, pair.from_nothing).hash(hash);
        progress(at, pair.start, pair.end).to_bits().hash(hash);
        if pair.def.id.as_str() == kernel::KERNEL_TRANSITION {
            at.flicks().hash(hash);
        }
    }
    Some(())
}

/// A depth pass's greys stretched to the nearest and the farthest it has, as they are
/// written: what is in depth goes from one above black, the farthest, to white, the
/// nearest, and what is not stays black. A frame with one distance alone is white there.
fn stretch_to_its_own(rgba: &mut [u8]) {
    let (least, most) = rgba
        .par_chunks(16_384)
        .map(|chunk| {
            let (mut lo, mut hi) = (u8::MAX, 0u8);
            for pixel in chunk.as_chunks::<4>().0 {
                if pixel[0] > 0 {
                    lo = lo.min(pixel[0]);
                    hi = hi.max(pixel[0]);
                }
            }
            (lo, hi)
        })
        .reduce(|| (u8::MAX, 0u8), |a, b| (a.0.min(b.0), a.1.max(b.1)));
    if most == 0 {
        return;
    }
    let mut lut = [0u8; 256];
    let span = f64::from(most - least).max(1.0);
    for v in least..=most {
        lut[usize::from(v)] = if most > least {
            (1.0 + f64::from(v - least) / span * 254.0).round() as u8
        } else {
            u8::MAX
        };
    }
    rgba.par_chunks_mut(16_384).for_each(|chunk| {
        for pixel in chunk.as_chunks_mut::<4>().0 {
            if pixel[0] > 0 {
                let grey = lut[usize::from(pixel[0])];
                pixel[..3].fill(grey);
            }
        }
    });
}

/// [`stretch_to_its_own`] for 16-bit RGBA, little-endian: the farthest is a 255th of white, a step
/// above black at 8 bits, so that it is not taken for black at any depth the file has.
fn stretch_to_its_own16(rgba: &mut [u8]) {
    let grey = |pixel: &[u8]| u16::from_le_bytes([pixel[0], pixel[1]]);
    let (least, most) = rgba
        .par_chunks(32_768)
        .map(|chunk| {
            let (mut lo, mut hi) = (u16::MAX, 0u16);
            for pixel in chunk.as_chunks::<8>().0 {
                let g = grey(pixel);
                if g > 0 {
                    lo = lo.min(g);
                    hi = hi.max(g);
                }
            }
            (lo, hi)
        })
        .reduce(|| (u16::MAX, 0u16), |a, b| (a.0.min(b.0), a.1.max(b.1)));
    if most == 0 {
        return;
    }
    const FARTHEST: f64 = 65_535.0 / 255.0;
    let span = f64::from(most - least).max(1.0);
    rgba.par_chunks_mut(32_768).for_each(|chunk| {
        for pixel in chunk.as_chunks_mut::<8>().0 {
            let here = grey(pixel);
            if here > 0 {
                let stretched = if most > least {
                    (FARTHEST + f64::from(here - least) / span * (65_535.0 - FARTHEST)).round()
                        as u16
                } else {
                    u16::MAX
                };
                let bytes = stretched.to_le_bytes();
                for channel in 0..3 {
                    pixel[channel * 2..channel * 2 + 2].copy_from_slice(&bytes);
                }
            }
        }
    });
}

/// Stretch a single-channel 16-bit little-endian depth buffer in place to `Pass::Relative` range
/// (and optionally round to 10-bit code values for `PassOutput::Grey10`).
pub(super) fn stretch_grey16_in_place(grey: &mut [u8], ten_bit: bool) {
    let (least, most) = grey
        .par_chunks(16_384)
        .map(|chunk| {
            let (mut lo, mut hi) = (u16::MAX, 0u16);
            for pixel in chunk.as_chunks::<2>().0 {
                let g = u16::from_le_bytes(*pixel);
                if g > 0 {
                    lo = lo.min(g);
                    hi = hi.max(g);
                }
            }
            (lo, hi)
        })
        .reduce(|| (u16::MAX, 0u16), |a, b| (a.0.min(b.0), a.1.max(b.1)));
    if most == 0 {
        return;
    }
    const FARTHEST: f64 = 65_535.0 / 255.0;
    let span = f64::from(most - least).max(1.0);
    grey.par_chunks_mut(16_384).for_each(|chunk| {
        for pixel in chunk.as_chunks_mut::<2>().0 {
            let here = u16::from_le_bytes(*pixel);
            if here > 0 {
                let mut stretched = if most > least {
                    (FARTHEST + f64::from(here - least) / span * (65_535.0 - FARTHEST)).round()
                        as u16
                } else {
                    u16::MAX
                };
                if ten_bit {
                    stretched = ((u32::from(stretched) * 1023 + 32_767) / 65_535) as u16;
                }
                *pixel = stretched.to_le_bytes();
            }
        }
    });
}

/// Derive a 16-bit (or 10-bit rounded) `Pass::Relative` grey buffer directly from a 16-bit
/// `Pass::Depth` grey buffer in one parallel allocation + transform.
pub(super) fn derived_relative_grey16(src_grey16: &[u8], ten_bit: bool) -> Vec<u8> {
    let mut out = vec![0u8; src_grey16.len()];
    let (least, most) = src_grey16
        .par_chunks(16_384)
        .map(|chunk| {
            let (mut lo, mut hi) = (u16::MAX, 0u16);
            for pixel in chunk.as_chunks::<2>().0 {
                let g = u16::from_le_bytes(*pixel);
                if g > 0 {
                    lo = lo.min(g);
                    hi = hi.max(g);
                }
            }
            (lo, hi)
        })
        .reduce(|| (u16::MAX, 0u16), |a, b| (a.0.min(b.0), a.1.max(b.1)));
    if most == 0 {
        return out;
    }
    const FARTHEST: f64 = 65_535.0 / 255.0;
    let span = f64::from(most - least).max(1.0);
    out.par_chunks_mut(16_384)
        .zip(src_grey16.par_chunks(16_384))
        .for_each(|(dst, src)| {
            for (dp, sp) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<2>().0)
            {
                let here = u16::from_le_bytes(*sp);
                if here > 0 {
                    let mut stretched = if most > least {
                        (FARTHEST + f64::from(here - least) / span * (65_535.0 - FARTHEST)).round()
                            as u16
                    } else {
                        u16::MAX
                    };
                    if ten_bit {
                        stretched = ((u32::from(stretched) * 1023 + 32_767) / 65_535) as u16;
                    }
                    *dp = stretched.to_le_bytes();
                }
            }
        });
    out
}

/// Round a 16-bit single-channel grey buffer to 10-bit code values in place (`PassOutput::Grey10`).
pub(super) fn grey16_to_grey10_in_place(grey: &mut [u8]) {
    grey.par_chunks_mut(16_384).for_each(|chunk| {
        for pixel in chunk.as_chunks_mut::<2>().0 {
            let g = u16::from_le_bytes(*pixel);
            *pixel = (((u32::from(g) * 1023 + 32_767) / 65_535) as u16).to_le_bytes();
        }
    });
}

/// Extract single-channel 16-bit (or 10-bit rounded) grey pixels from 16-bit RGBA bytes in parallel.
pub(super) fn rgba16_to_grey(rgba16: &[u8], ten_bit: bool) -> Vec<u8> {
    let pixels = rgba16.len() / 8;
    let mut out = vec![0u8; pixels * 2];
    out.par_chunks_mut(8_192)
        .zip(rgba16.par_chunks(32_768))
        .for_each(|(dst, src)| {
            for (dp, sp) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<8>().0)
            {
                let g = u16::from_le_bytes([sp[0], sp[1]]);
                let g = if ten_bit {
                    ((u32::from(g) * 1023 + 32_767) / 65_535) as u16
                } else {
                    g
                };
                *dp = g.to_le_bytes();
            }
        });
    out
}

/// Convert 8-bit sRGB RGBA bytes into tightly packed 8-bit planar YUV 4:2:0 (`yuv420p`) using
/// the same color matrix and 2x2 chroma box average as `finish_yuv420.wgsl`.
pub(super) fn rgba8_to_yuv420p(
    rgba: &[u8],
    width: u32,
    height: u32,
    matrix: kerf_color::Matrix,
    range: kerf_color::Range,
) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let y_len = w * h;
    let c_len = cw * ch;
    let mut out = vec![0u8; y_len + 2 * c_len];
    if w == 0 || h == 0 {
        return out;
    }

    let (kr, kb) = matrix.kr_kb();
    let kg = 1.0 - kr - kb;
    let (y_off, y_scale, c_off, c_scale) = match range {
        kerf_color::Range::Limited => (16.0f32, 219.0f32, 128.0f32, 224.0f32),
        kerf_color::Range::Full => (0.0f32, 255.0f32, 128.0f32, 255.0f32),
    };
    let inv_2kb = 1.0 / (2.0 * (1.0 - kb));
    let inv_2kr = 1.0 / (2.0 * (1.0 - kr));
    let (y_plane, uv_planes) = out.split_at_mut(y_len);
    let (u_plane, v_plane) = uv_planes.split_at_mut(c_len);

    y_plane
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, y_row)| {
            let src_row = &rgba[y * w * 4..(y + 1) * w * 4];
            for (x, dst) in y_row.iter_mut().enumerate() {
                let p = x * 4;
                let r = f32::from(src_row[p]) / 255.0;
                let g = f32::from(src_row[p + 1]) / 255.0;
                let b = f32::from(src_row[p + 2]) / 255.0;
                let luma = kr * r + kg * g + kb * b;
                *dst = (y_off + y_scale * luma + 0.5).clamp(0.0, 255.0) as u8;
            }
        });

    u_plane
        .par_chunks_mut(cw)
        .zip(v_plane.par_chunks_mut(cw))
        .enumerate()
        .for_each(|(cy, (u_row, v_row))| {
            let y0 = cy * 2;
            let y1 = (y0 + 1).min(h - 1);
            let row0 = &rgba[y0 * w * 4..(y0 + 1) * w * 4];
            let row1 = &rgba[y1 * w * 4..(y1 + 1) * w * 4];
            for cx in 0..cw {
                let x0 = cx * 2;
                let x1 = (x0 + 1).min(w - 1);
                let (p0, p1) = (x0 * 4, x1 * 4);
                let r = (f32::from(row0[p0])
                    + f32::from(row0[p1])
                    + f32::from(row1[p0])
                    + f32::from(row1[p1]))
                    * (0.25 / 255.0);
                let g = (f32::from(row0[p0 + 1])
                    + f32::from(row0[p1 + 1])
                    + f32::from(row1[p0 + 1])
                    + f32::from(row1[p1 + 1]))
                    * (0.25 / 255.0);
                let b = (f32::from(row0[p0 + 2])
                    + f32::from(row0[p1 + 2])
                    + f32::from(row1[p0 + 2])
                    + f32::from(row1[p1 + 2]))
                    * (0.25 / 255.0);
                let y = kr * r + kg * g + kb * b;
                let cb = (b - y) * inv_2kb;
                let cr = (r - y) * inv_2kr;
                u_row[cx] = (c_off + c_scale * cb + 0.5).clamp(0.0, 255.0) as u8;
                v_row[cx] = (c_off + c_scale * cr + 0.5).clamp(0.0, 255.0) as u8;
            }
        });
    out
}

/// Convert 16-bit little-endian RGBA (sRGB or PQ/HLG signal) bytes into tightly packed 10-bit
/// planar little-endian YUV 4:2:0 (`yuv420p10le`) matching `finish_p010.wgsl`.
pub(super) fn rgba16_to_yuv420p10(
    rgba16: &[u8],
    width: u32,
    height: u32,
    matrix: kerf_color::Matrix,
    range: kerf_color::Range,
) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let y_bytes = w * h * 2;
    let c_bytes = cw * ch * 2;
    let mut out = vec![0u8; y_bytes + 2 * c_bytes];
    if w == 0 || h == 0 {
        return out;
    }

    let (kr, kb) = matrix.kr_kb();
    let kg = 1.0 - kr - kb;
    let (y_off, y_scale, c_off, c_scale) = match range {
        kerf_color::Range::Limited => (64.0f32, 876.0f32, 512.0f32, 896.0f32),
        kerf_color::Range::Full => (0.0f32, 1023.0f32, 512.0f32, 1023.0f32),
    };
    let inv_2kb = 1.0 / (2.0 * (1.0 - kb));
    let inv_2kr = 1.0 / (2.0 * (1.0 - kr));
    let sample = |row: &[u8], off: usize| -> f32 {
        f32::from(u16::from_le_bytes([row[off], row[off + 1]])) / 65_535.0
    };
    let (y_plane, uv_planes) = out.split_at_mut(y_bytes);
    let (u_plane, v_plane) = uv_planes.split_at_mut(c_bytes);

    y_plane
        .par_chunks_mut(w * 2)
        .enumerate()
        .for_each(|(y, y_row)| {
            let src_row = &rgba16[y * w * 8..(y + 1) * w * 8];
            for (x, dst) in y_row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let p = x * 8;
                let r = sample(src_row, p);
                let g = sample(src_row, p + 2);
                let b = sample(src_row, p + 4);
                let luma = kr * r + kg * g + kb * b;
                let code = (y_off + y_scale * luma + 0.5).clamp(0.0, 1023.0) as u16;
                *dst = code.to_le_bytes();
            }
        });

    u_plane
        .par_chunks_mut(cw * 2)
        .zip(v_plane.par_chunks_mut(cw * 2))
        .enumerate()
        .for_each(|(cy, (u_row, v_row))| {
            let y0 = cy * 2;
            let y1 = (y0 + 1).min(h - 1);
            let row0 = &rgba16[y0 * w * 8..(y0 + 1) * w * 8];
            let row1 = &rgba16[y1 * w * 8..(y1 + 1) * w * 8];
            for cx in 0..cw {
                let x0 = cx * 2;
                let x1 = (x0 + 1).min(w - 1);
                let (p0, p1) = (x0 * 8, x1 * 8);
                let r = (sample(row0, p0) + sample(row0, p1) + sample(row1, p0) + sample(row1, p1))
                    * 0.25;
                let g = (sample(row0, p0 + 2)
                    + sample(row0, p1 + 2)
                    + sample(row1, p0 + 2)
                    + sample(row1, p1 + 2))
                    * 0.25;
                let b = (sample(row0, p0 + 4)
                    + sample(row0, p1 + 4)
                    + sample(row1, p0 + 4)
                    + sample(row1, p1 + 4))
                    * 0.25;
                let y = kr * r + kg * g + kb * b;
                let cb = (b - y) * inv_2kb;
                let cr = (r - y) * inv_2kr;
                let uc = (c_off + c_scale * cb + 0.5).clamp(0.0, 1023.0) as u16;
                let vc = (c_off + c_scale * cr + 0.5).clamp(0.0, 1023.0) as u16;
                u_row[cx * 2..cx * 2 + 2].copy_from_slice(&uc.to_le_bytes());
                v_row[cx * 2..cx * 2 + 2].copy_from_slice(&vc.to_le_bytes());
            }
        });
    out
}
