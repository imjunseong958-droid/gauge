//! The OpenCL device kernels run on: found once, its context and one queue that runs what it is
//! handed in order.

use opencl3::command_queue::CommandQueue;
use opencl3::context::Context;
use opencl3::device::{
    get_all_devices, Device, CL_DEVICE_TYPE_ACCELERATOR, CL_DEVICE_TYPE_CPU, CL_DEVICE_TYPE_GPU,
};
use opencl3::kernel::Kernel;
use opencl3::memory::{
    Buffer, CL_MAP_WRITE, CL_MEM_ALLOC_HOST_PTR, CL_MEM_HOST_WRITE_ONLY, CL_MEM_READ_WRITE,
    CL_MEM_USE_HOST_PTR,
};
use opencl3::program::Program;
use opencl3::types::{cl_mem, CL_BLOCKING};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

/// Bytes on the device.
pub(crate) type Memory = Buffer<u8>;

/// Bump whenever OpenCL codegen / binary cache layout changes.
const BINARY_CACHE_VERSION: &str = "gauge-opencl-bin-v3";

pub(crate) struct Cl {
    pub context: Context,
    pub queue: CommandQueue,
    /// What the device calls itself.
    pub name: String,
    /// It is a CPU that runs OpenCL, as a GPU's driver on a CPU is to wgpu.
    pub on_cpu: bool,
    /// When explicitly opted in (`GAUGE_OPENCL_EXACT=1` on a `cl_khr_fp64` device), promotes float
    /// quotients, roots, and powers through doubles and disables FMA contraction.
    pub exact: bool,
    /// The most bytes one buffer holds.
    pub most_bytes: u64,
    /// The most a kernel's work group holds.
    pub most_in_group: usize,
    /// Bytes of workgroup-local (`__local`) memory per compute unit.
    pub local_mem_size: u64,
    /// Device + driver + precision fingerprint keying the on-disk compiled binary cache.
    cache_tag: String,
    /// Optional on-disk directory caching compiled OpenCL program binaries (`CL_PROGRAM_BINARIES`).
    cache_dir: Option<PathBuf>,
    /// Programs built, by their source.
    programs: HashMap<String, Arc<Program>>,
}

impl Cl {
    /// The first OpenCL device that is a GPU or an accelerator, or with `software` any, a CPU
    /// last. `None` where there is no OpenCL library, or no such device, or it will not open.
    pub fn open(software: bool) -> Option<Self> {
        let mut found = None;
        let mut kinds = vec![CL_DEVICE_TYPE_GPU, CL_DEVICE_TYPE_ACCELERATOR];
        if software {
            kinds.push(CL_DEVICE_TYPE_CPU);
        }
        for kind in kinds {
            // No library, and no platform, are both an error here: there is nothing to run on.
            let Ok(devices) = get_all_devices(kind) else {
                return None;
            };
            if let Some(id) = devices.first() {
                found = Some((Device::new(*id), kind == CL_DEVICE_TYPE_CPU));
                break;
            }
        }
        let (device, on_cpu) = found?;
        let context = Context::from_device(&device).ok()?;
        let queue = CommandQueue::create_default_with_properties(&context, 0, 0).ok()?;
        let extensions = device.extensions().unwrap_or_default();
        let name = device.name().unwrap_or_default().trim().to_owned();
        let driver = device
            .driver_version()
            .unwrap_or_default()
            .trim()
            .to_owned();
        let has_fp64 = extensions
            .split_whitespace()
            .any(|ext| ext == "cl_khr_fp64");
        // Default to native FP32 + FMA contraction so accelerators like MI250 avoid blanket FP64
        // promotions and VGPR doubling; opt into strict FP64 promotion with `GAUGE_OPENCL_EXACT=1`.
        let exact_requested = std::env::var("GAUGE_OPENCL_EXACT").is_ok_and(|v| {
            v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
        });
        let exact = has_fp64 && exact_requested;
        let cache_disabled = std::env::var("GAUGE_OPENCL_CACHE")
            .is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("off"));
        let cache_dir = (!cache_disabled)
            .then(|| gauge_paths::cache_dir().map(|dir| dir.join("opencl-programs")))
            .flatten();
        let cache_tag = format!("{BINARY_CACHE_VERSION}|{name}|{driver}|{exact}");
        Some(Self {
            name,
            on_cpu,
            exact,
            most_bytes: device.max_mem_alloc_size().unwrap_or(0),
            most_in_group: device.max_work_group_size().unwrap_or(1),
            local_mem_size: device.local_mem_size().unwrap_or(0),
            context,
            queue,
            cache_tag,
            cache_dir,
            programs: HashMap::new(),
        })
    }

    fn cache_path(&self, source: &str) -> Option<PathBuf> {
        let dir = self.cache_dir.as_ref()?;
        let mut hasher = Sha256::new();
        hasher.update(self.cache_tag.as_bytes());
        hasher.update([0u8]);
        hasher.update(source.as_bytes());
        let key = hex::encode(hasher.finalize());
        Some(dir.join(format!("{key}.bin")))
    }

    /// `source` built, or what its compiler said. Loads from the persistent content-addressed
    /// OpenCL binary cache when available (turning ~35s cold AMDGCN LLVM builds into ~50ms),
    /// falling back transparently to source compilation if a cached binary is absent or stale.
    pub fn program(&mut self, source: &str) -> Result<Arc<Program>, String> {
        if let Some(built) = self.programs.get(source) {
            return Ok(built.clone());
        }
        let cache_file = self.cache_path(source);
        if let Some(path) = &cache_file
            && let Ok(bytes) = fs::read(path)
            && !bytes.is_empty()
            && let Ok(loaded) =
                Program::create_and_build_from_binary(&self.context, &[bytes.as_slice()], "")
        {
            let built = Arc::new(loaded);
            self.programs.insert(source.to_owned(), built.clone());
            return Ok(built);
        }
        let built = Arc::new(Program::create_and_build_from_source(
            &self.context,
            source,
            "",
        )?);
        if let Some(path) = &cache_file
            && let Ok(binaries) = built.get_binaries()
            && let Some(first) = binaries.first()
            && !first.is_empty()
        {
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            // Made new beside and renamed: a link at its name is replaced, never written
            // through. The cache is best effort.
            let _ = gauge_paths::write_replacing(path, first);
        }
        self.programs.insert(source.to_owned(), built.clone());
        Ok(built)
    }

    pub fn kernel(&mut self, source: &str, name: &str) -> Result<Kernel, String> {
        let program = self.program(source)?;
        Kernel::create(&program, name).map_err(|error| error.to_string())
    }

    /// `bytes` of device memory without initial zero-fill (for `mapped_at_creation` buffers that
    /// the host overwrites completely before any kernel reads them).
    pub fn memory_uninitialized(&self, bytes: usize) -> Result<Memory, String> {
        let bytes = bytes.max(1);
        #[expect(
            unsafe_code,
            reason = "OpenCL's buffer is made through its C interface; no host memory is handed to it"
        )]
        unsafe {
            Buffer::<u8>::create(
                &self.context,
                CL_MEM_READ_WRITE,
                bytes,
                std::ptr::null_mut(),
            )
        }
        .map_err(|error| error.to_string())
    }

    /// `bytes` of memory, every one of them 0.
    pub fn memory(&self, bytes: usize) -> Result<Memory, String> {
        let bytes = bytes.max(1);
        let mut memory = self.memory_uninitialized(bytes)?;
        #[expect(
            unsafe_code,
            reason = "fills the buffer just made, within its length, from a pattern that lives through the call"
        )]
        unsafe {
            self.queue
                .enqueue_fill_buffer(&mut memory, &[0u8], 0, bytes, &[])
        }
        .map_err(|error| error.to_string())?;
        Ok(memory)
    }

    /// Allocate and persistently map a write-only page-locked host staging buffer
    /// (`CL_MEM_ALLOC_HOST_PTR | CL_MEM_HOST_WRITE_ONLY`) for non-blocking H2D ring DMA.
    pub fn pinned_upload_buffer(&self, bytes: usize) -> Result<(Memory, *mut u8), String> {
        let bytes = bytes.max(256);
        #[expect(
            unsafe_code,
            reason = "allocates a page-locked OpenCL staging buffer and maps it once for host writes"
        )]
        let (mem, ptr) = unsafe {
            let mem = Buffer::<u8>::create(
                &self.context,
                CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR | CL_MEM_HOST_WRITE_ONLY,
                bytes,
                std::ptr::null_mut(),
            )
            .map_err(|error| error.to_string())?;
            let mut mapped: cl_mem = std::ptr::null_mut();
            self.queue
                .enqueue_map_buffer(&mem, CL_BLOCKING, CL_MAP_WRITE, 0, bytes, &mut mapped, &[])
                .map_err(|error| error.to_string())?;
            if mapped.is_null() {
                return Err("clEnqueueMapBuffer returned null".to_owned());
            }
            (mem, mapped.cast::<u8>())
        };
        Ok((mem, ptr))
    }

    /// Pin and register an existing cacheable write-back host allocation with OpenCL
    /// (`CL_MEM_USE_HOST_PTR`) so even the first D2H readback runs at full PCIe SDMA speed while
    /// keeping full write-back CPU read bandwidth.
    ///
    /// # Safety
    /// The caller must ensure `ptr` remains valid and unmoved for `bytes` bytes until the returned
    /// [`Memory`] is dropped.
    #[expect(
        unsafe_code,
        reason = "registers a pinned host slice with OpenCL via CL_MEM_USE_HOST_PTR; caller upholds lifetime and immobility"
    )]
    pub unsafe fn register_host_buffer(
        &self,
        ptr: *mut u8,
        bytes: usize,
    ) -> Result<Memory, String> {
        // SAFETY: Caller guarantees `ptr` points to at least `bytes` valid, immobile bytes that
        // outlive the returned `Buffer<u8>`.
        unsafe {
            Buffer::<u8>::create(
                &self.context,
                CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR,
                bytes,
                ptr.cast(),
            )
        }
        .map_err(|error| error.to_string())
    }
}
