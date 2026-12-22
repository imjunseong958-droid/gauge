//! A mixer pulled from an audio device's callback must not allocate there: once its clips are
//! open and it has played a block as long, a block allocates nothing. (A delay drawn out longer
//! than it has been grows its line, twofold at least, so seldom.)

use counting::{ALLOCATED, COUNTING};
use kerf_audio::{Decoded, Library, Mixer, Program, Reader, RATE};
use kerf_model::Catalog;
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;

#[expect(
    unsafe_code,
    reason = "counting allocations takes a global allocator, which is an unsafe trait"
)]
mod counting {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// The system's allocator, counting what it is asked for while `COUNTING` is on.
    struct Counting;

    pub(crate) static COUNTING: AtomicBool = AtomicBool::new(false);
    pub(crate) static ALLOCATED: AtomicUsize = AtomicUsize::new(0);

    // SAFETY: every call is passed on to the system's allocator unchanged.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if COUNTING.load(Ordering::Relaxed) {
                ALLOCATED.fetch_add(1, Ordering::Relaxed);
            }
            // SAFETY: the caller's layout, passed on unchanged.
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: `ptr` came from the system's allocator with this layout.
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            if COUNTING.load(Ordering::Relaxed) {
                ALLOCATED.fetch_add(1, Ordering::Relaxed);
            }
            // SAFETY: `ptr` came from the system's allocator with this layout.
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static GLOBAL: Counting = Counting;
}

struct Signals(HashMap<String, Arc<Vec<f32>>>);

impl Library for Signals {
    fn open(&self, path: &str) -> Option<Box<dyn Reader>> {
        self.0
            .get(path)
            .map(|sound| Box::new(Decoded(sound.clone())) as Box<dyn Reader>)
    }
}

/// Every clip starts at 0, so none opens while the blocks counted play: keyframed gain and pan,
/// effects whose parameters move, a clip at another speed, a nested sequence played backward
/// through a bus, the denoiser, and a limiter on the mix.
const PROJECT: &str = "\
kerf 1
project name=\"realtime\"
media a path=\"a\" rate=24 dur=6s audio=2ch@48000
sequence s1 rate=24 size=64x36 audio=48000
  bus master
    fx audio.limiter limit_db=-3 release_ms=80
    fx audio.reverb size=0.5 mix=0.2
  track A1 audio bus=master
    clip a1 media=a src=0s at=0s dur=4s
      set gain={0f:-12 48f:0:ease 96f:-6} pan={0f:-1 96f:1:ease-in}
      fx audio.eq lowcut_hz={0f:40 96f:200} presence_db={0f:0 96f:6}
      fx audio.delay time_ms={0f:300 96f:80} feedback=0.4 mix=0.3
      fx audio.compressor threshold_db=-20 ratio=4
      fx audio.passive_eq low_boost_db={0f:0 96f:10} high_boost_db=6
      fx audio.compressor model=opto threshold_db=-24
      fx audio.compressor model=fet threshold_db=-24 attack_ms=0.05
      fx audio.analog_fx kind=transformer drive=2
  track A2 audio bus=master
    clip f1 media=a src=0s at=0s dur=3s speed=1.5
      fx audio.denoise reduction_db=10 noise_db=-50
  track A3 audio
    clip n1 seq=inner src=0s at=0s dur=4s speed=-1
sequence inner rate=24 size=64x36 audio=48000
  bus squash
    fx audio.compressor threshold_db=-24 ratio=6
  track B1 audio bus=squash
    clip i1 media=a src=0s at=0s dur=4s
";

#[test]
fn a_block_once_as_long_allocates_nothing() {
    let project = kerf_lang::parse_document(PROJECT, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    let program = Program::new(&project, Catalog::builtin(), None).expect("the sound plans");
    let tone: Vec<f32> = (0..6 * RATE as usize)
        .flat_map(|at| {
            let value =
                (0.5 * (at as f64 / f64::from(RATE) * 440.0 * std::f64::consts::TAU).sin()) as f32;
            [value, value * 0.8]
        })
        .collect();
    let library: Arc<dyn Library> =
        Arc::new(Signals(HashMap::from([("a".to_owned(), Arc::new(tone))])));
    let mut mixer = Mixer::new(&program, library, 0);
    let mut block = vec![0.0f32; 512 * 2];
    // Half a second to open every clip and grow every buffer.
    for _ in 0..(RATE as usize / 2 / 512) {
        mixer.pull(&mut block);
    }
    COUNTING.store(true, Ordering::Relaxed);
    // Two seconds, while every animated parameter moves.
    for _ in 0..(2 * RATE as usize / 512) {
        mixer.pull(&mut block);
    }
    COUNTING.store(false, Ordering::Relaxed);
    assert!(block.iter().any(|sample| sample.abs() > 0.01), "it sounds");
    assert_eq!(
        ALLOCATED.load(Ordering::Relaxed),
        0,
        "allocations in blocks"
    );
}
