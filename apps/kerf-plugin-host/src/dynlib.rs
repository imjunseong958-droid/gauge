//! Minimal cross-platform dynamic library loader (`dlopen`/`dlsym` on Unix,
//! `LoadLibraryW`/`GetProcAddress` on Windows) for loading CLAP and VST3 plugin binaries
//! inside the crash-isolated `kerf-plugin-host` worker process.

#![expect(
    unsafe_code,
    reason = "native CLAP/VST3 plugin hosting requires OS dynamic library loading"
)]

use std::ffi::{c_void, CString};
use std::path::{Path, PathBuf};

/// Loaded native shared library handle that unloads cleanly on drop.
pub struct DynLib {
    #[cfg(unix)]
    handle: *mut c_void,
    #[cfg(windows)]
    handle: windows_sys::Win32::Foundation::HMODULE,
    binary_path: PathBuf,
}

impl DynLib {
    /// Resolve a CLAP or VST3 file or bundle directory to its actual executable shared library
    /// binary and load it into this worker process.
    pub fn open_plugin(path: &Path) -> Result<Self, String> {
        let bin_path = resolve_plugin_binary(path)?;
        Self::open_raw(&bin_path)
    }

    pub fn binary_path(&self) -> &Path {
        &self.binary_path
    }

    #[cfg(unix)]
    fn open_raw(path: &Path) -> Result<Self, String> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| format!("plugin path contains NUL byte: {}", path.display()))?;
        // SAFETY: `c_path` is a valid NUL-terminated C string; `RTLD_LOCAL | RTLD_NOW` isolates
        // plugin symbols from each other and resolves missing symbols immediately.
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            // SAFETY: `dlerror` returns a thread-local C string describing the last dlopen failure.
            let err_ptr = unsafe { libc::dlerror() };
            let msg = if err_ptr.is_null() {
                "unknown dlopen error".to_owned()
            } else {
                // SAFETY: `err_ptr` is non-null and NUL-terminated per POSIX `dlerror`.
                unsafe { std::ffi::CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(format!("dlopen({}) failed: {msg}", path.display()));
        }
        Ok(Self {
            handle,
            binary_path: path.to_path_buf(),
        })
    }

    #[cfg(windows)]
    fn open_raw(path: &Path) -> Result<Self, String> {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 path.
        let handle =
            unsafe { windows_sys::Win32::System::LibraryLoader::LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            return Err(format!("LoadLibraryW({}) failed", path.display()));
        }
        Ok(Self {
            handle,
            binary_path: path.to_path_buf(),
        })
    }

    /// Look up an exported C symbol by exact name.
    pub fn symbol(&self, name: &str) -> Option<*const c_void> {
        let c_name = CString::new(name).ok()?;
        #[cfg(unix)]
        {
            // SAFETY: `self.handle` is a live handle returned by `dlopen` and `c_name` is valid.
            let ptr = unsafe { libc::dlsym(self.handle, c_name.as_ptr()) };
            if ptr.is_null() {
                None
            } else {
                Some(ptr as *const c_void)
            }
        }
        #[cfg(windows)]
        {
            // SAFETY: `self.handle` is a live HMODULE and `c_name` is valid ASCII.
            let ptr = unsafe {
                windows_sys::Win32::System::LibraryLoader::GetProcAddress(
                    self.handle,
                    c_name.as_ptr().cast::<u8>(),
                )
            };
            ptr.map(|f| f as *const c_void)
        }
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `dlopen` and is dropped at most once.
            unsafe {
                libc::dlclose(self.handle);
            }
        }
        #[cfg(windows)]
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `LoadLibraryW` and is dropped at most once.
            unsafe {
                windows_sys::Win32::Foundation::FreeLibrary(self.handle);
            }
        }
    }
}

/// Resolve a `.clap` or `.vst3` file or bundle directory to the platform's loadable shared object.
pub fn resolve_plugin_binary(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if !path.is_dir() {
        return Err(format!("plugin path does not exist: {}", path.display()));
    }
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("plugin");

    #[cfg(target_os = "macos")]
    {
        let mac_bin = path.join("Contents/MacOS").join(stem);
        if mac_bin.is_file() {
            return Ok(mac_bin);
        }
        if let Ok(entries) = std::fs::read_dir(path.join("Contents/MacOS")) {
            for e in entries.flatten() {
                if e.path().is_file() {
                    return Ok(e.path());
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        let arch_dir = if cfg!(target_arch = "aarch64") {
            "Contents/aarch64-linux"
        } else {
            "Contents/x86_64-linux"
        };
        let linux_so = path.join(arch_dir).join(format!("{stem}.so"));
        if linux_so.is_file() {
            return Ok(linux_so);
        }
        if let Ok(entries) = std::fs::read_dir(path.join(arch_dir)) {
            for e in entries.flatten() {
                if e.path().extension().and_then(|s| s.to_str()) == Some("so") {
                    return Ok(e.path());
                }
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        let win_bin = path
            .join("Contents/x86_64-win")
            .join(format!("{stem}.vst3"));
        if win_bin.is_file() {
            return Ok(win_bin);
        }
        let win_clap = path
            .join("Contents/x86_64-win")
            .join(format!("{stem}.clap"));
        if win_clap.is_file() {
            return Ok(win_clap);
        }
    }

    Err(format!(
        "could not locate native plugin binary inside bundle {}",
        path.display()
    ))
}
