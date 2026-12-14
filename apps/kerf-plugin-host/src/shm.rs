//! Zero-copy memory-mapped `kerf-plugin-host-shm-v2` shared-memory worker endpoint.
//!
//! Uses `libc::mmap` (`MAP_SHARED`) on Unix for direct in-place read/write access to the host's
//! 256 KiB `/dev/shm` ring file, with a portable `std::fs::File` fallback on non-Unix platforms.

#![cfg_attr(
    unix,
    expect(
        unsafe_code,
        reason = "zero-copy SHM audio transport maps the shared IPC file via libc::mmap"
    )
)]

use kerf_audio::midi::ScheduledMidiKind;
use kerf_audio::plugin::PluginMidiEvent;
use kerf_audio::plugin_bridge::shm_layout;
use std::fs::{File, OpenOptions};
use std::path::Path;

#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom, Write};

pub struct ShmWorkerView {
    #[cfg(unix)]
    ptr: *mut u8,
    #[cfg(unix)]
    len: usize,
    #[cfg(not(unix))]
    file: File,
    _keep_open: File,
}

#[derive(Clone, Copy, Debug)]
pub struct ShmHeader {
    pub cmd: u32,
    pub frames: usize,
    pub event_count: usize,
    pub param_count: usize,
    pub param_index: usize,
    pub param_value: f32,
}

impl ShmWorkerView {
    pub fn open(path: &Path, len: usize) -> Result<Self, String> {
        if len < shm_layout::TOTAL_BYTES {
            return Err(format!("SHM region too small ({len} bytes)"));
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|e| format!("opening SHM {}: {e}", path.display()))?;

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            // SAFETY: `file` is open R/W with length >= `len`; mapping `MAP_SHARED` into this
            // worker process provides direct access to the host's shared memory region.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(format!("mmap({}) failed", path.display()));
            }
            let view = Self {
                ptr: ptr.cast::<u8>(),
                len,
                _keep_open: file,
            };
            if &view.as_slice()[0..8] != shm_layout::MAGIC {
                return Err("invalid KSHM2 magic in shared memory".to_owned());
            }
            Ok(view)
        }

        #[cfg(not(unix))]
        {
            let file_clone = file
                .try_clone()
                .map_err(|e| format!("cloning SHM handle: {e}"))?;
            let mut view = Self {
                file,
                _keep_open: file_clone,
            };
            let mut magic = [0u8; 8];
            view.read_bytes(0, &mut magic)?;
            if &magic != shm_layout::MAGIC {
                return Err("invalid KSHM2 magic in shared memory".to_owned());
            }
            Ok(view)
        }
    }

    #[cfg(unix)]
    #[inline]
    fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for `self.len` bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[cfg(unix)]
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is writable for `self.len` bytes; protocol is strictly half-duplex
        // (host blocks on doorbell read while worker mutates the mapped audio buffer).
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    #[cfg(not(unix))]
    fn read_bytes(&mut self, offset: usize, dst: &mut [u8]) -> Result<(), String> {
        self.file
            .seek(SeekFrom::Start(offset as u64))
            .map_err(|e| e.to_string())?;
        self.file.read_exact(dst).map_err(|e| e.to_string())
    }

    #[cfg(not(unix))]
    fn write_bytes(&mut self, offset: usize, src: &[u8]) -> Result<(), String> {
        self.file
            .seek(SeekFrom::Start(offset as u64))
            .map_err(|e| e.to_string())?;
        self.file.write_all(src).map_err(|e| e.to_string())
    }

    pub fn read_header(&mut self) -> Result<ShmHeader, String> {
        let mut hdr = [0u8; shm_layout::HEADER_BYTES];
        #[cfg(unix)]
        hdr.copy_from_slice(&self.as_slice()[0..shm_layout::HEADER_BYTES]);
        #[cfg(not(unix))]
        self.read_bytes(0, &mut hdr)?;

        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes([hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]])
        };
        let f32_at = |off: usize| -> f32 {
            f32::from_le_bytes([hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]])
        };
        Ok(ShmHeader {
            cmd: u32_at(8),
            frames: (u32_at(12) as usize).min(shm_layout::MAX_FRAMES),
            event_count: (u32_at(16) as usize).min(shm_layout::MAX_EVENTS),
            param_count: (u32_at(20) as usize).min(shm_layout::MAX_PARAMS),
            param_index: u32_at(24) as usize,
            param_value: f32_at(28),
        })
    }

    pub fn read_events(
        &mut self,
        count: usize,
        out: &mut Vec<PluginMidiEvent>,
    ) -> Result<(), String> {
        out.clear();
        if count == 0 {
            return Ok(());
        }
        let n = count.min(shm_layout::MAX_EVENTS);
        let bytes_len = n * shm_layout::EVENT_STRIDE;
        #[cfg(unix)]
        let slice =
            &self.as_slice()[shm_layout::EVENTS_OFFSET..shm_layout::EVENTS_OFFSET + bytes_len];
        #[cfg(not(unix))]
        let mut owned = vec![0u8; bytes_len];
        #[cfg(not(unix))]
        self.read_bytes(shm_layout::EVENTS_OFFSET, &mut owned)?;
        #[cfg(not(unix))]
        let slice = owned.as_slice();

        for i in 0..n {
            if let Some(ev) = unpack_shm_event(&slice[i * 24..(i + 1) * 24]) {
                out.push(ev);
            }
        }
        Ok(())
    }

    pub fn read_params(&mut self, count: usize, out: &mut Vec<f32>) -> Result<(), String> {
        out.clear();
        let n = count.min(shm_layout::MAX_PARAMS);
        let bytes_len = n * 4;
        #[cfg(unix)]
        let slice =
            &self.as_slice()[shm_layout::PARAMS_OFFSET..shm_layout::PARAMS_OFFSET + bytes_len];
        #[cfg(not(unix))]
        let mut owned = vec![0u8; bytes_len];
        #[cfg(not(unix))]
        self.read_bytes(shm_layout::PARAMS_OFFSET, &mut owned)?;
        #[cfg(not(unix))]
        let slice = owned.as_slice();

        for chunk in slice.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*chunk));
        }
        Ok(())
    }

    pub fn read_audio(&mut self, frames: usize, out: &mut Vec<f32>) -> Result<(), String> {
        let samples = frames * 2;
        let bytes_len = samples * 4;
        out.resize(samples, 0.0);
        #[cfg(unix)]
        {
            let slice =
                &self.as_slice()[shm_layout::AUDIO_OFFSET..shm_layout::AUDIO_OFFSET + bytes_len];
            for (dst, chunk) in out.iter_mut().zip(slice.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*chunk);
            }
        }
        #[cfg(not(unix))]
        {
            let mut owned = vec![0u8; bytes_len];
            self.read_bytes(shm_layout::AUDIO_OFFSET, &mut owned)?;
            for (dst, chunk) in out.iter_mut().zip(owned.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*chunk);
            }
        }
        Ok(())
    }

    pub fn write_audio(&mut self, audio: &[f32]) -> Result<(), String> {
        let bytes_len = audio.len() * 4;
        #[cfg(unix)]
        {
            let dst = &mut self.as_mut_slice()
                [shm_layout::AUDIO_OFFSET..shm_layout::AUDIO_OFFSET + bytes_len];
            for (chunk, &s) in dst.as_chunks_mut::<4>().0.iter_mut().zip(audio.iter()) {
                *chunk = s.to_le_bytes();
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let mut raw = Vec::with_capacity(bytes_len);
            for &s in audio {
                raw.extend_from_slice(&s.to_le_bytes());
            }
            self.write_bytes(shm_layout::AUDIO_OFFSET, &raw)
        }
    }
}

#[cfg(unix)]
impl Drop for ShmWorkerView {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was mapped with `mmap` of length `self.len`.
            unsafe {
                libc::munmap(self.ptr.cast(), self.len);
            }
        }
    }
}

fn unpack_shm_event(src: &[u8]) -> Option<PluginMidiEvent> {
    if src.len() < 24 {
        return None;
    }
    let sample_offset = u32::from_le_bytes([src[0], src[1], src[2], src[3]]) as usize;
    let kind_tag = src[4];
    let channel = src[5];
    let d1 = src[6];
    let d2 = src[7];
    let param_index = u32::from_le_bytes([src[8], src[9], src[10], src[11]]);
    let val_a = f32::from_le_bytes([src[12], src[13], src[14], src[15]]);
    let val_b = f32::from_le_bytes([src[16], src[17], src[18], src[19]]);
    let val_c = f32::from_le_bytes([src[20], src[21], src[22], src[23]]);

    let kind = match kind_tag {
        0 => ScheduledMidiKind::NoteOn {
            channel,
            pitch: d1,
            velocity: d2,
        },
        1 => ScheduledMidiKind::NoteOff { channel, pitch: d1 },
        2 => ScheduledMidiKind::ControlChange {
            channel,
            controller: d1,
            value: val_a,
        },
        3 => ScheduledMidiKind::PitchBend {
            channel,
            value: val_a,
        },
        4 => ScheduledMidiKind::Aftertouch {
            channel,
            pitch: Some(d1),
            pressure: val_a,
        },
        5 => ScheduledMidiKind::Aftertouch {
            channel,
            pitch: None,
            pressure: val_a,
        },
        6 => ScheduledMidiKind::ProgramChange {
            channel,
            program: d1,
            bank_msb: if d2 == 0xFF { None } else { Some(d2) },
            bank_lsb: if src[8] == 0xFF { None } else { Some(src[8]) },
        },
        7 => ScheduledMidiKind::NoteExpression {
            channel,
            pitch: d1,
            tuning_semitones: val_a,
            pressure: val_b,
            brightness: val_c,
        },
        8 => ScheduledMidiKind::ParamAutomation {
            param_index,
            value: val_a,
        },
        _ => return None,
    };
    Some(PluginMidiEvent {
        sample_offset,
        kind,
    })
}
