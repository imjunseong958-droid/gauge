//! Generic SHA-256 content-addressed VRAM storage-buffer slab cache and checked compute submission
//! helpers for first-party compute crates (`gauge-geode`, custom vision models, etc.).
//!
//! Keeps `gauge-gpu` completely schema-free: callers pass raw aligned bytes and a 32-byte digest,
//! compile their own WGSL pipelines via [`Gpu::build`], and submit work via [`Gpu::submit_checked`]
//! and [`Gpu::read_f32_buffer`].

use super::{now, Gpu};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use wgpu::util::DeviceExt;

/// One read-only VRAM storage buffer uploaded once and shared across dispatches by content digest.
pub struct CachedDeviceSlab {
    pub digest: [u8; 32],
    pub bytes: u64,
    pub buffer: wgpu::Buffer,
}

/// Content-addressed LRU cache of read-only GPU storage slabs bounded by a caller-supplied VRAM cap.
#[derive(Default)]
pub struct DeviceSlabCache {
    entries: HashMap<[u8; 32], Arc<CachedDeviceSlab>>,
    lru: VecDeque<[u8; 32]>,
    total_bytes: u64,
    hits: u64,
    misses: u64,
}

impl DeviceSlabCache {
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub fn stats(&self) -> (usize, u64, u64) {
        (self.entries.len(), self.hits, self.misses)
    }

    /// Upload `bytes` once under `digest`, evicting least-recently-used slabs as needed to stay
    /// within `max_vram_bytes`.
    pub fn upload_once(
        &mut self,
        device: &wgpu::Device,
        digest: [u8; 32],
        bytes: &[u8],
        max_vram_bytes: u64,
    ) -> Result<Arc<CachedDeviceSlab>, String> {
        if let Some(hit) = self.entries.get(&digest) {
            self.hits += 1;
            self.lru.retain(|k| k != &digest);
            self.lru.push_back(digest);
            return Ok(Arc::clone(hit));
        }

        let upload = if bytes.is_empty() {
            &[0u8; 64][..]
        } else {
            bytes
        };
        let needed = upload.len() as u64;
        if needed > max_vram_bytes {
            return Err(format!(
                "device slab {needed} bytes exceeds VRAM budget {max_vram_bytes} bytes"
            ));
        }
        while self.total_bytes.saturating_add(needed) > max_vram_bytes {
            let Some(oldest) = self.lru.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            }
        }

        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gauge-gpu-device-slab"),
            contents: upload,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let slab = Arc::new(CachedDeviceSlab {
            digest,
            bytes: needed,
            buffer,
        });
        self.entries.insert(digest, Arc::clone(&slab));
        self.lru.push_back(digest);
        self.total_bytes = self.total_bytes.saturating_add(needed);
        self.misses += 1;
        Ok(slab)
    }
}

/// Rows and columns of 64-invocation workgroups covering `elements` within `max_per_dim`.
pub fn workgroup_grid_64(elements: u32, max_per_dim: u32) -> (u32, u32) {
    let groups = elements.div_ceil(64).max(1);
    let rows = groups.div_ceil(max_per_dim.max(1));
    (groups.div_ceil(rows), rows)
}

/// Result of a validated [`Gpu::submit_checked`] command submission.
pub struct CheckedSubmission(pub Option<wgpu::SubmissionIndex>);

impl Gpu {
    /// Device submission queue for writing reusable buffers and submitting compute encoders.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Whether the underlying GPU device has faulted and callers should stay on CPU.
    pub fn is_failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }

    /// Dispatch a 2D grid of 64-thread workgroups covering `elements` without exceeding
    /// `max_compute_workgroups_per_dimension`.
    pub fn dispatch_elements_64(&self, pass: &mut wgpu::ComputePass<'_>, elements: u32) {
        let most = self.device.limits().max_compute_workgroups_per_dimension;
        let (columns, rows) = workgroup_grid_64(elements, most);
        pass.dispatch_workgroups(columns, rows, 1);
    }

    /// Ensure a read-only storage slab with `digest` is resident in VRAM (uploaded once per digest).
    pub fn ensure_device_slab(
        &self,
        digest: [u8; 32],
        bytes: &[u8],
        max_vram_bytes: u64,
    ) -> Result<Arc<CachedDeviceSlab>, String> {
        let mut cache = self
            .slab_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        cache.upload_once(&self.device, digest, bytes, max_vram_bytes)
    }

    /// Submit compute work wrapped in serialized `OutOfMemory` and `Validation` error scopes.
    ///
    /// Returns `None` if the device has faulted, `record` returned `None`, or wgpu reported a
    /// validation/OOM error (logged once per `what` label).
    pub fn submit_checked(
        &self,
        what: &'static str,
        record: impl FnOnce(&wgpu::Device, &wgpu::Queue) -> Option<wgpu::CommandBuffer>,
    ) -> Option<CheckedSubmission> {
        if self.is_failed() {
            return None;
        }
        let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
        let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let cmd = record(&self.device, &self.queue);
        let sub = cmd.map(|c| CheckedSubmission(self.queue.submit([c])));
        let val_err = now(val_scope.pop());
        let oom_err = now(oom_scope.pop());
        if self.turned_down_scope(what, [val_err, oom_err]) {
            return None;
        }
        sub
    }

    /// Read back `expected_floats` `f32` values from a `MAP_READ | COPY_DST` staging buffer after
    /// `submission` completes, unmapping cleanly on both success and failure.
    pub fn read_f32_buffer(
        &self,
        staging: &wgpu::Buffer,
        submission: Option<wgpu::SubmissionIndex>,
        expected_floats: usize,
    ) -> Option<Vec<f32>> {
        self.map_f32_buffer(staging, submission, expected_floats)
    }

    fn turned_down_scope(&self, what: &'static str, errors: [Option<wgpu::Error>; 2]) -> bool {
        static SAID: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
        let Some(error) = errors.into_iter().flatten().next() else {
            return self.is_failed();
        };
        let mut said = SAID.lock().unwrap_or_else(PoisonError::into_inner);
        if !said.contains(&what) {
            said.push(what);
            eprintln!("gauge-gpu: {what} runs on the CPU: {error}");
        }
        true
    }
}
