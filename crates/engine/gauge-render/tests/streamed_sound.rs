//! A file whose sound a render decodes from its start, as it does Matroska's: read backward, out
//! of order, past its end, by many clips, and kept, it is decoded once, its decodes end when
//! nothing reads on, a render keeps only the blocks the program reads, and a cancel or a file
//! that does not answer stops it.
//!
//! The only test of this file, since decodes are counted for the whole process
//! (`sound_decodes`).

use gauge_media::error::EngineError;
use gauge_media::process::ffmpeg::resolve_ffmpeg_bin;
use gauge_media::process::sidecar::CancellationToken;
use gauge_model::{Catalog, Project};
use gauge_render::sections::{sound_decodes, SoundDecodes};
use gauge_render::{render_program, CacheFolder, RenderOptions, RenderPreset};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const RATE: usize = 48_000;
/// Bytes in a block of the decoded sound: ten seconds of stereo floats.
const BLOCK_BYTES: u64 = 480_000 * 2 * 4;

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn run(program: &str, args: &[&str]) -> Option<Vec<u8>> {
    let output = Command::new(program).args(args).output().ok()?;
    output.status.success().then_some(output.stdout)
}

/// The file's sound as FFmpeg decodes it whole: stereo floats at 48 kHz.
fn decoded(path: &Path) -> Vec<f32> {
    let path = path.to_str().expect("UTF-8");
    let args = [
        "-v",
        "error",
        "-i",
        path,
        "-vn",
        "-af",
        "aformat=sample_fmts=flt:sample_rates=48000:channel_layouts=stereo",
        "-f",
        "f32le",
        "-",
    ];
    run(resolve_ffmpeg_bin(), &args)
        .expect("FFmpeg decodes it")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

/// Where second `seconds` starts among stereo samples.
fn at(seconds: usize) -> usize {
    seconds * RATE * 2
}

fn parse(text: &str) -> Project {
    gauge_lang::parse_document(text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
}

const SEC: i64 = 705_600_000;
const FRAME_25: i64 = SEC / 25;

fn bed(id: &str, media: &str, src: i64, start: i64, dur: i64, extra: &str) -> String {
    format!(
        "      media_source {id} kind=audio_bed media=\"{media}\" pos=0,0,0 q=1,0,0,0 size=1,1 start={start} source_in={src} dur={dur}{extra}\n"
    )
}

/// A project of `media`, whose first sequence has Layer-P audio beds.
fn project(media: &str, seconds: f64, sources: &str) -> Project {
    parse(&format!(
        "gauge 1\nproject name=\"Streamed\"\n{media}\
         sequence s1 rate=25 size=64x36 audio=48000\n\
         \x20 world seconds={seconds}\n\
         \x20   physics\n{sources}"
    ))
}

/// The sound `project` mixes, with nothing kept and its scratch files in `folder`.
fn mixed(
    project: &Project,
    folder: &Path,
    cancellation: &CancellationToken,
) -> Result<Vec<f32>, EngineError> {
    let (mixed, _) = gauge_render::mix_sound(
        project,
        Catalog::builtin(),
        None,
        None,
        &CacheFolder::At(folder.join("sections")),
        cancellation,
    )?;
    Ok(std::fs::read(mixed.path())
        .expect("the mix")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect())
}

/// What was decoded and put in scratch files since `before`; how many decodes are open now, and
/// the most ever.
fn since(before: SoundDecodes) -> SoundDecodes {
    let now = sound_decodes();
    SoundDecodes {
        streams: now.streams - before.streams,
        streamed: now.streamed - before.streamed,
        sought: now.sought - before.sought,
        scratch_files: now.scratch_files - before.scratch_files,
        scratch_bytes: now.scratch_bytes - before.scratch_bytes,
        ..now
    }
}

/// The blocks of decoded sound kept in `folder`, and how large each is.
fn kept_blocks(folder: &Path) -> Vec<u64> {
    fn walk(folder: &Path, into: &mut Vec<u64>) {
        for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                if !path.ends_with("making") {
                    walk(&path, into);
                }
            } else if path.extension().is_some_and(|extension| extension == "f32") {
                into.push(entry.metadata().expect("a file").len());
            }
        }
    }
    let mut sizes = Vec::new();
    walk(folder, &mut sizes);
    sizes
}

/// `project` rendered to `out` with its sound as PCM, keeping what it keeps in `sections`.
fn render(project: &Project, out: &Path, sections: &Path) {
    render_program::<fn(f64)>(
        project,
        None,
        None,
        &RenderOptions {
            output: out.to_string_lossy().into_owned(),
            preset: RenderPreset::ProRes422Hq,
            force_software: true,
            frame_cache: CacheFolder::Off,
            section_cache: CacheFolder::At(sections.to_owned()),
            ..RenderOptions::default()
        },
        None,
    )
    .unwrap_or_else(|error| panic!("{}: {error}", out.display()));
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn fifo(path: &Path) -> bool {
    Command::new("mkfifo")
        .arg(path)
        .status()
        .is_ok_and(|status| status.success())
}

#[test]
#[ignore = "slow e2e: full streamed audio decode/render pipeline"]
fn a_sound_decoded_from_its_start_is_decoded_once_and_kept_where_it_is_read() {
    // A file that does not answer is given up on after three seconds, not the minutes a slow
    // disk is given. Set before any thread starts: this is the only test of the process.
    #[expect(
        unsafe_code,
        reason = "set before the test starts any thread, in a process running only this test"
    )]
    unsafe {
        std::env::set_var("GAUGE_MEDIA_PROBE_TIMEOUT_MS", "3000");
    }
    let ffmpeg = resolve_ffmpeg_bin();
    if run(ffmpeg, &["-version"]).is_none() {
        eprintln!("skipping: ffmpeg is not installed");
        return;
    }
    let dir = tempfile::tempdir().expect("a folder");
    // 57 seconds of noise in Matroska, whose times are milliseconds: six blocks, the last short.
    // The project says it is 80 seconds long, so clips can read past its end.
    let long = dir.path().join("long.mkv");
    let source = "anoisesrc=color=pink:sample_rate=48000:seed=11:amplitude=0.3:d=57";
    let made = run(
        ffmpeg,
        &[
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            source,
            "-ac",
            "2",
            "-c:a",
            "flac",
            long.to_str().expect("UTF-8"),
        ],
    );
    assert!(made.is_some(), "FFmpeg makes the file");
    let whole = decoded(&long);
    assert_eq!(whole.len(), at(57));
    let media = |name: &str, path: &Path| {
        format!(
            "media {name} path=\"{}\" rate=25 dur=80s audio=2ch@48000\n",
            path.display()
        )
    };
    let one = media("m", &long);
    let cancel = CancellationToken::new();

    // Forward, the whole file once: each block is read once, as it is decoded, so nothing goes
    // in a scratch file.
    let before = sound_decodes();
    let forward = project(&one, 57.0, &bed("f1", "m", 0, 0, 57 * SEC, ""));
    let heard = mixed(&forward, dir.path(), &cancel).expect("the mix");
    let did = since(before);
    assert!(heard == whole, "the file");
    assert_eq!((did.streams, did.streamed), (1, 6), "{did:?}");
    assert_eq!((did.scratch_files, did.scratch_bytes), (0, 0), "{did:?}");

    // Backward, from 25 seconds in to 5: blocks 2, 1 and 0 are asked for in that order, and the
    // decode that reaches block 2 keeps the two it passes, in one scratch file. Read backward
    // across block 2's start, the clip asks for block 1 and then block 2 again, by when forty
    // other blocks have been read, of short clips of forty other files on another source, which
    // a render holds no more of in memory: block 2 is still not decoded again.
    let wav = dir.path().join("short.wav");
    let source = "anoisesrc=color=white:sample_rate=48000:seed=7:amplitude=0.2:d=1";
    let made = run(
        ffmpeg,
        &[
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            source,
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            wav.to_str().expect("UTF-8"),
        ],
    );
    assert!(made.is_some(), "FFmpeg makes the file");
    let short = decoded(&wav);
    let mut others = one.clone();
    let mut sources = bed("r1", "m", 5 * SEC, 0, 20 * SEC, " rate=-1");
    for other in 0..40 {
        let path = dir.path().join(format!("short{other}.wav"));
        std::fs::copy(&wav, &path).expect("a copy");
        others.push_str(&format!(
            "media w{other} path=\"{}\" rate=25 dur=1s audio=2ch@48000\n",
            path.display()
        ));
        sources.push_str(&bed(
            &format!("v{other}"),
            &format!("w{other}"),
            0,
            2 * other * FRAME_25,
            2 * FRAME_25,
            "",
        ));
    }
    let before = sound_decodes();
    let heard = mixed(&project(&others, 20.0, &sources), dir.path(), &cancel).expect("the mix");
    let did = since(before);
    let reversed: Vec<f32> = whole[at(5)..at(25)]
        .as_chunks::<2>()
        .0
        .iter()
        .rev()
        .flatten()
        .copied()
        .collect();
    // Two twenty-fifths of a second of each short file, one after another.
    let mut beside = short[..2 * RATE * 2 / 25].repeat(40);
    beside.resize(reversed.len(), 0.0);
    let both: Vec<f32> = reversed.iter().zip(&beside).map(|(a, b)| a + b).collect();
    assert!(heard == both, "the clip backward is the file backward");
    assert_eq!(
        (did.streams, did.streamed, did.sought),
        (1, 3, 40),
        "{did:?}"
    );
    assert_eq!(
        (did.scratch_files, did.scratch_bytes),
        (1, 2 * BLOCK_BYTES),
        "{did:?}"
    );

    // Forty files of twelve seconds, each read from 11 seconds in and then from 1: the decode
    // that reaches block 1 of each keeps the block 0 it passes. Forty files' blocks, one
    // scratch file.
    let twelve = dir.path().join("twelve.mkv");
    let source = "anoisesrc=color=pink:sample_rate=48000:seed=13:amplitude=0.3:d=12";
    let made = run(
        ffmpeg,
        &[
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            source,
            "-ac",
            "2",
            "-c:a",
            "flac",
            twelve.to_str().expect("UTF-8"),
        ],
    );
    assert!(made.is_some(), "FFmpeg makes the file");
    let short = decoded(&twelve);
    let (mut files, mut sources) = (String::new(), String::new());
    for file in 0..40 {
        let path = dir.path().join(format!("twelve{file}.mkv"));
        std::fs::copy(&twelve, &path).expect("a copy");
        files.push_str(&media(&format!("t{file}"), &path));
        sources.push_str(&bed(
            &format!("a{file}"),
            &format!("t{file}"),
            275 * FRAME_25,
            24 * file * FRAME_25,
            12 * FRAME_25,
            "",
        ));
        sources.push_str(&bed(
            &format!("b{file}"),
            &format!("t{file}"),
            25 * FRAME_25,
            (24 * file + 12) * FRAME_25,
            12 * FRAME_25,
            "",
        ));
    }
    let before = sound_decodes();
    let heard = mixed(&project(&files, 38.4, &sources), dir.path(), &cancel).expect("the mix");
    let did = since(before);
    let piece = |from: usize| &short[from * 2 * RATE / 25..(from + 12) * 2 * RATE / 25];
    assert!(heard == [piece(275), piece(25)].concat().repeat(40));
    assert_eq!((did.streams, did.streamed), (40, 80), "{did:?}");
    assert_eq!(
        (did.scratch_files, did.scratch_bytes),
        (1, 40 * BLOCK_BYTES),
        "{did:?}"
    );

    // Out of order: from 41, 11, 31 and 1 seconds in, two seconds each. The decode that reaches
    // block 4 keeps blocks 0, 1 and 3, one after another in its scratch file, which is as long
    // as they are, with no room left for block 2.
    let before = sound_decodes();
    let shuffled = project(
        &one,
        8.0,
        &[
            bed("o1", "m", 41 * SEC, 0, 2 * SEC, ""),
            bed("o2", "m", 11 * SEC, 2 * SEC, 2 * SEC, ""),
            bed("o3", "m", 31 * SEC, 4 * SEC, 2 * SEC, ""),
            bed("o4", "m", SEC, 6 * SEC, 2 * SEC, ""),
        ]
        .concat(),
    );
    let heard = mixed(&shuffled, dir.path(), &cancel).expect("the mix");
    let did = since(before);
    let pieces = [41, 11, 31, 1].map(|from| &whole[at(from)..at(from + 2)]);
    assert!(heard == pieces.concat(), "each piece is the file's");
    assert_eq!((did.streams, did.streamed), (1, 5), "{did:?}");
    assert_eq!(
        (did.scratch_files, did.scratch_bytes),
        (1, 3 * BLOCK_BYTES),
        "{did:?}"
    );

    // Past the end: from 52 seconds in for 20, over the last block and two past it, which are
    // known to be empty once the decode has ended, and are not decoded.
    let before = sound_decodes();
    let past = project(&one, 20.0, &bed("e1", "m", 52 * SEC, 0, 20 * SEC, ""));
    let heard = mixed(&past, dir.path(), &cancel).expect("the mix");
    let did = since(before);
    let mut ended = whole[at(52)..].to_vec();
    ended.resize(at(20), 0.0);
    assert!(heard == ended, "the file, then silence");
    assert_eq!((did.streams, did.streamed), (1, 6), "{did:?}");
    assert_eq!(did.open, 0, "{did:?}");

    // Ten copies of the file, a second of each one after another: each decode ends when its
    // source does, so no more run at once than sources the mixer reads at a time, 1.4 seconds of
    // them, meets: three.
    let copies: Vec<PathBuf> = (0..10)
        .map(|copy| {
            let path = dir.path().join(format!("copy{copy}.mkv"));
            std::fs::copy(&long, &path).expect("a copy");
            path
        })
        .collect();
    let all: String = copies
        .iter()
        .enumerate()
        .map(|(copy, path)| media(&format!("c{copy}"), path))
        .collect();
    let before = sound_decodes();
    let mut sources = String::new();
    for copy in 0..10 {
        sources.push_str(&bed(
            &format!("k{copy}"),
            &format!("c{copy}"),
            SEC,
            copy * SEC,
            SEC,
            "",
        ));
    }
    let heard = mixed(&project(&all, 10.0, &sources), dir.path(), &cancel).expect("the mix");
    let did = since(before);
    assert!(
        heard == whole[at(1)..at(2)].repeat(10),
        "each copy's second"
    );
    assert_eq!(did.streams, 10, "{did:?}");
    assert!(did.most_open <= 3, "{did:?}");

    // All ten at once, for 25 seconds, with no more than four decodes allowed to
    // run: each one past the fourth stops the one read least lately, which first reads on
    // to keep the two blocks it has still to read. None starts again: each file is
    // decoded once as far as it is read, three blocks, thirty in all.
    let overlapping: String = (0..10)
        .map(|copy| bed(&format!("t{copy}"), &format!("c{copy}"), 0, 0, 25 * SEC, ""))
        .collect();
    let ten: Vec<f32> = whole[..at(25)]
        .iter()
        .map(|one| (0..10).fold(0.0f32, |sum, _| sum + one))
        .collect();
    gauge_render::set_decode_ceiling(Some(4));
    let before = sound_decodes();
    let heard = mixed(&project(&all, 25.0, &overlapping), dir.path(), &cancel).expect("the mix");
    let did = since(before);
    gauge_render::set_decode_ceiling(None);
    assert!(heard == ten, "ten copies, four decodes at a time");
    assert_eq!(
        (did.streams, did.streamed, did.most_open),
        (10, 30, 4),
        "{did:?}"
    );

    // All ten at once, for 25 seconds, across two blocks' borders: more files than
    // decodes kept running for files nothing reads, and no active decode is stopped for
    // another, so all ten run and none starts again. Each file is decoded once as far as it is
    // read: three blocks, thirty in all.
    let before = sound_decodes();
    let heard = mixed(&project(&all, 25.0, &overlapping), dir.path(), &cancel).expect("the mix");
    let did = since(before);
    assert!(heard == ten, "ten copies at once");
    assert_eq!(
        (did.streams, did.streamed, did.most_open),
        (10, 30, 10),
        "{did:?}"
    );

    // The ten in turn, and then again further on: five seconds of each across the first block's
    // end, and then five across the third's. Past the eighth file a decode nothing reads now is
    // stopped for the next, once it has read on to keep what its next slice reads, so that it
    // does not start again: each file is decoded once as far as it is read, blocks 0 to 3, forty
    // in all, however many files take turns. What they keep is in one scratch file.
    let before = sound_decodes();
    let mut sources = String::new();
    for (round, from) in [7i64, 27].into_iter().enumerate() {
        for copy in 0..10i64 {
            let start = 5 * (10 * round as i64 + copy);
            sources.push_str(&bed(
                &format!("r{round}c{copy}"),
                &format!("c{copy}"),
                from * SEC,
                start * SEC,
                5 * SEC,
                "",
            ));
        }
    }
    let heard = mixed(&project(&all, 100.0, &sources), dir.path(), &cancel).expect("the mix");
    let did = since(before);
    let turns = [
        whole[at(7)..at(12)].repeat(10),
        whole[at(27)..at(32)].repeat(10),
    ]
    .concat();
    assert!(heard == turns, "each copy's pieces");
    assert_eq!((did.streams, did.streamed), (10, 40), "{did:?}");
    assert_eq!(did.scratch_files, 1, "{did:?}");

    // Kept: a render of three seconds from 45 seconds in keeps the block it reads, not the four
    // its decode passes on the way.
    let kept = dir.path().join("kept");
    let late = |extra: &str| project(&one, 3.0, &bed("l1", "m", 45 * SEC, 0, 3 * SEC, extra));
    let before = sound_decodes();
    render(&late(""), &dir.path().join("late.mov"), &kept);
    let did = since(before);
    assert_eq!((did.streams, did.streamed), (1, 5), "{did:?}");
    assert_eq!(kept_blocks(&kept), [BLOCK_BYTES]);
    // Made quieter, it is mixed again from the block kept, with nothing decoded, and is the
    // render of the same that decodes it afresh.
    let quieter = late(" gain=-6");
    let before = sound_decodes();
    render(&quieter, &dir.path().join("quieter.mov"), &kept);
    let did = since(before);
    assert_eq!(
        (did.streams, did.streamed, did.sought),
        (0, 0, 0),
        "{did:?}"
    );
    render(
        &quieter,
        &dir.path().join("fresh.mov"),
        &dir.path().join("fresh"),
    );
    let again = decoded(&dir.path().join("quieter.mov"));
    assert!(!again.is_empty() && again == decoded(&dir.path().join("fresh.mov")));

    // A file that does not answer: FFprobe, waiting on it, is given up on, and the mix fails
    // naming the file.
    let stalled = dir.path().join("stalled.mkv");
    if !fifo(&stalled) {
        eprintln!("skipping the stalled files: no mkfifo");
        return;
    }
    let started = Instant::now();
    let failed = mixed(
        &project(
            &media("s", &stalled),
            2.0,
            &bed("q1", "s", 0, 0, 2 * SEC, ""),
        ),
        dir.path(),
        &cancel,
    )
    .expect_err("a file that does not answer fails the mix")
    .to_string();
    assert!(
        failed.contains("stalled.mkv") && failed.contains("GAUGE_MEDIA_PROBE_TIMEOUT_MS"),
        "{failed}"
    );
    assert!(started.elapsed() < Duration::from_secs(60));

    // A file that stops answering halfway through its decode: a cancel stops the decode.
    let halting = dir.path().join("halting.mkv");
    assert!(fifo(&halting));
    let (done, hold) = std::sync::mpsc::channel::<()>();
    {
        let (bytes, halting) = (std::fs::read(&long).expect("the file"), halting.clone());
        // Not waited for: should the mix not open the pipe again, the writer waits to open it
        // until the test is over.
        std::thread::spawn(move || {
            use std::io::Write;
            // FFprobe reads what it wants of the whole file; FFmpeg is given half of it, and
            // then nothing more for as long as the pipe is held.
            let open = || std::fs::File::options().write(true).open(&halting);
            if let Ok(mut pipe) = open() {
                let _ = pipe.write_all(&bytes);
            }
            let pipe = open().map(|mut pipe| {
                let _ = pipe.write_all(&bytes[..bytes.len() / 2]);
                pipe
            });
            let _ = hold.recv();
            drop(pipe);
        });
    }
    let halts = project(
        &media("h", &halting),
        2.0,
        &bed("h1", "h", 40 * SEC, 0, 2 * SEC, ""),
    );
    let before = sound_decodes();
    let stop = CancellationToken::new();
    let (mixing, folder, cancelled) = (stop.clone(), dir.path().to_owned(), Instant::now());
    let (result, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = result.send(mixed(&halts, &folder, &mixing).map(|_| ()));
    });
    // Cancelled once the decode has read the two whole blocks it was given and waits for more.
    let deadline = Instant::now() + Duration::from_secs(60);
    while since(before).streamed < 2 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    let read = since(before);
    stop.cancel();
    let ended = finished.recv_timeout(Duration::from_secs(20));
    let _ = done.send(());
    assert_eq!(
        (read.streams, read.streamed, read.open),
        (1, 2, 1),
        "the decode waits: {read:?}"
    );
    assert!(
        matches!(ended, Ok(Err(EngineError::Cancelled))),
        "a cancel stops a decode that waits: {ended:?} after {:?}",
        cancelled.elapsed()
    );
    // It was the decode that waited, and it is over.
    let did = since(before);
    assert_eq!((did.streams, did.open), (1, 0), "{did:?}");
}
