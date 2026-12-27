//! The mixer's properties, through its public interface: projects written as documents, media
//! that are made-up signals.

use gauge_audio::{Decoded, Library, Mixer, Program, Reader, RATE};
use gauge_model::{Catalog, Project};
use std::collections::HashMap;
use std::sync::Arc;

/// Media by path: each a signal made here.
struct Signals(HashMap<String, Arc<Vec<f32>>>);

impl Library for Signals {
    fn open(&self, path: &str) -> Option<Box<dyn Reader>> {
        self.0
            .get(path)
            .map(|sound| Box::new(Decoded(sound.clone())) as Box<dyn Reader>)
    }
}

const SECONDS: usize = 6;

/// A tone at `hertz`, the same in both channels, at `level`.
fn tone(hertz: f64, level: f64) -> Vec<f32> {
    (0..SECONDS * RATE as usize)
        .flat_map(|at| {
            let value = (level
                * (at as f64 / f64::from(RATE) * hertz * std::f64::consts::TAU).sin())
                as f32;
            [value, value]
        })
        .collect()
}

/// Noise, another in each channel, louder and softer by turns.
fn noise(seed: u64, level: f32) -> Vec<f32> {
    hiss(seed, level, true)
}

/// Noise, another in each channel, steady or louder and softer by turns.
fn hiss(seed: u64, level: f32, swells: bool) -> Vec<f32> {
    let mut state = seed;
    (0..SECONDS * RATE as usize * 2)
        .map(|at| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let swell = if !swells || (at / 2 / 12_000) % 3 == 0 {
                1.0
            } else {
                0.2
            };
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * level * swell
        })
        .collect()
}

fn library(signals: &[(&str, Vec<f32>)]) -> Arc<dyn Library> {
    Arc::new(Signals(
        signals
            .iter()
            .map(|(path, sound)| ((*path).to_owned(), Arc::new(sound.clone())))
            .collect(),
    ))
}

fn project(body: &str) -> Project {
    let text = format!(
        "gauge 1\nproject name=\"mix\"\n\
         media a path=\"a\" rate=24 dur=6s audio=2ch@48000\n\
         media b path=\"b\" rate=24 dur=6s audio=2ch@48000\n\
         media c path=\"c\" rate=24 dur=6s audio=2ch@48000\n\
         {body}"
    );
    gauge_lang::parse_document(&text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
}

fn program(project: &Project) -> Program {
    Program::new(project, Catalog::builtin(), None).expect("the sound plans")
}

fn sources() -> Arc<dyn Library> {
    library(&[
        ("a", tone(440.0, 0.5)),
        ("b", noise(0x2545_F491_4F6C_DD1D, 0.8)),
        ("c", tone(97.0, 0.6)),
    ])
}

/// Everything the Layer-P/E mixer does, at once: multiple audio_beds with offsets, gain, rate
/// scaling, and every Layer-E audio_op effect (eq3, eq, compressor, gate, deesser, denoise,
/// delay, reverb, limiter).
const EVERYTHING: &str = "\
sequence s1 rate=24 size=64x36 audio=48000
  world seconds=5
    physics
      media_source a1 kind=audio_bed media=\"a\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=1411200000 gain=-6
      media_source a2 kind=audio_bed media=\"b\" pos=0,0,0 q=1,0,0,0 size=1,1 start=1411200000 source_in=705600000 dur=1411200000
      media_source f1 kind=audio_bed media=\"a\" pos=0,0,0 q=1,0,0,0 size=1,1 start=1411200000 dur=705600000 rate=1.5
      media_source c1 kind=audio_bed media=\"c\" pos=0,0,0 q=1,0,0,0 size=1,1 start=352800000 source_in=705600000 dur=1058400000 gain=-3
    output
      audio_op eq3 kind=audio.eq3 params=\"{\\\"low\\\":4,\\\"mid\\\":-2,\\\"high\\\":3}\"
      audio_op eq kind=audio.eq params=\"{\\\"lowcut_hz\\\":120,\\\"presence_db\\\":2}\"
      audio_op comp kind=audio.compressor params=\"{\\\"threshold_db\\\":-20,\\\"ratio\\\":4,\\\"attack_ms\\\":5,\\\"release_ms\\\":100,\\\"makeup_db\\\":3}\"
      audio_op gate kind=audio.gate params=\"{\\\"threshold_db\\\":-30}\"
      audio_op deess kind=audio.deesser params=\"{\\\"amount\\\":0.7}\"
      audio_op denoise kind=audio.denoise params=\"{\\\"reduction_db\\\":10,\\\"noise_db\\\":-50}\"
      audio_op delay kind=audio.delay params=\"{\\\"time_ms\\\":120,\\\"feedback\\\":0.5,\\\"mix\\\":0.4}\"
      audio_op reverb kind=audio.reverb params=\"{\\\"size\\\":0.6,\\\"mix\\\":0.3}\"
      audio_op lim kind=audio.limiter params=\"{\\\"limit_db\\\":-3,\\\"release_ms\\\":80}\"
";

#[test]
#[ignore = "slow: exhaustive audio mix block-size invariance sweep"]
fn blocks_of_any_size_mix_the_same_samples_as_one_pass() {
    let project = project(EVERYTHING);
    let program = program(&project);
    let frames = 5 * RATE as usize;
    let whole = program.render(sources(), 0, frames);
    assert!(whole.iter().any(|sample| sample.abs() > 0.05), "it sounds");
    for block in [1usize, 7, 64, 1000, 4097] {
        let mut mixer = Mixer::new(&program, sources(), 0);
        let mut cut = Vec::with_capacity(whole.len());
        let mut sizes = [block, block * 3 + 1].into_iter().cycle();
        while cut.len() < whole.len() {
            let size = sizes.next().unwrap().min((whole.len() - cut.len()) / 2);
            let mut out = vec![0.0; size * 2];
            mixer.pull(&mut out);
            cut.extend(out);
        }
        let first_different = whole.iter().zip(&cut).position(|(a, b)| a != b);
        assert_eq!(
            first_different, None,
            "blocks of {block} differ from one pass"
        );
        assert_eq!(mixer.position(), frames as i64);
    }
}

#[test]
fn a_mix_is_the_same_every_time() {
    let project = project(EVERYTHING);
    let first = program(&project).render(sources(), 12_345, 2 * RATE as usize);
    let again = program(&project).render(sources(), 12_345, 2 * RATE as usize);
    assert!(first == again);
}

/// Where nothing holds stateful filter memory (placing, trimming, gain), a mix started anywhere,
/// as playback starts one where it seeks, is the rest of one started earlier, sample for sample.
#[test]
fn a_mix_started_anywhere_is_the_rest_of_one_started_before() {
    let project = project(
        "\
sequence s1 rate=24 size=64x36 audio=48000
  world seconds=4
    physics
      media_source a1 kind=audio_bed media=\"a\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=1411200000 gain=-3
      media_source a2 kind=audio_bed media=\"b\" pos=0,0,0 q=1,0,0,0 size=1,1 start=1411200000 source_in=705600000 dur=1411200000
      media_source c1 kind=audio_bed media=\"c\" pos=0,0,0 q=1,0,0,0 size=1,1 start=352800000 source_in=705600000 dur=1058400000 gain=-2
",
    );
    let program = program(&project);
    let frames = 4 * RATE as usize;
    let whole = program.render(sources(), 0, frames);
    for at in [1usize, 4_801, 47_999, 96_000, 100_003, 150_000] {
        let rest = program.render(sources(), at as i64, frames - at);
        assert!(rest == whole[at * 2..], "started at {at}");
    }
}

#[test]
fn silence_in_is_silence_out() {
    let project = project(EVERYTHING);
    let silent = library(&[
        ("a", vec![0.0; SECONDS * RATE as usize * 2]),
        ("b", vec![0.0; SECONDS * RATE as usize * 2]),
        ("c", vec![0.0; SECONDS * RATE as usize * 2]),
    ]);
    let mixed = program(&project).render(silent, 0, 5 * RATE as usize);
    assert!(mixed.iter().all(|sample| *sample == 0.0));
}

fn rms(samples: impl Iterator<Item = f32>) -> f64 {
    let (sum, count) = samples.fold((0.0, 0usize), |(sum, count), sample| {
        (sum + f64::from(sample).powi(2), count + 1)
    });
    (sum / count.max(1) as f64).sqrt()
}

#[test]
fn a_linear_mix_of_two_sources_is_the_sum_of_each_alone() {
    let make = |a_on: bool, b_on: bool| {
        let mut phys = String::new();
        if a_on {
            phys.push_str("      media_source a1 kind=audio_bed media=\"a\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=2116800000 gain=-4\n");
        }
        if b_on {
            phys.push_str("      media_source b1 kind=audio_bed media=\"b\" pos=0,0,0 q=1,0,0,0 size=1,1 start=352800000 dur=1411200000 gain=-2\n");
        }
        format!(
            "sequence s1 rate=24 size=64x36 audio=48000\n  world seconds=3\n    physics\n{phys}    output\n      audio_op eq3 kind=audio.eq3 params=\"{{\\\"low\\\":5,\\\"mid\\\":-3,\\\"high\\\":2}}\"\n      audio_op delay kind=audio.delay params=\"{{\\\"time_ms\\\":90,\\\"feedback\\\":0.6,\\\"mix\\\":0.5}}\"\n      audio_op rev kind=audio.reverb params=\"{{\\\"size\\\":0.8,\\\"mix\\\":0.4}}\"\n"
        )
    };
    let frames = 3 * RATE as usize;
    let mixed = program(&project(&make(true, true))).render(sources(), 0, frames);
    let first = program(&project(&make(true, false))).render(sources(), 0, frames);
    let second = program(&project(&make(false, true))).render(sources(), 0, frames);
    let error = rms(mixed
        .iter()
        .zip(first.iter().zip(&second))
        .map(|(mix, (a, b))| mix - (a + b)));
    let level = rms(mixed.iter().copied());
    assert!(level > 0.05);
    assert!(error / level < 1e-6, "the sum is {:e} off", error / level);
}

#[test]
fn another_speed_keeps_the_pitch_and_the_length() {
    let text = "\
sequence s1 rate=24 size=64x36 audio=48000
  world seconds=2
    physics
      media_source a1 kind=audio_bed media=\"a\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=1411200000 rate=1.5
";
    let mixed = program(&project(text)).render(sources(), 0, 2 * RATE as usize);
    // Zero crossings of the left channel over a stretch: a 440 Hz tone crosses 880 times a second.
    let crossings = |from: f64, seconds: f64| {
        let lo = (from * f64::from(RATE)) as usize;
        let hi = lo + (seconds * f64::from(RATE)) as usize;
        let left: Vec<f32> = mixed[lo * 2..hi * 2].iter().step_by(2).copied().collect();
        left.windows(2)
            .filter(|pair| (pair[0] < 0.0) != (pair[1] < 0.0))
            .count() as f64
            / seconds
    };
    let rate = crossings(0.2, 0.5);
    assert!(
        (rate - 880.0).abs() < 880.0 * 0.03,
        "at 1.5: {rate} crossings a second"
    );
    let tail = rms(mixed[(1.9 * f64::from(RATE)) as usize * 2..]
        .iter()
        .copied());
    assert!(
        (tail - 0.5 / std::f64::consts::SQRT_2).abs() < 0.05,
        "{tail}"
    );
}

#[test]
fn no_sample_leaves_a_limiter_over_its_limit() {
    let text = "\
sequence s1 rate=24 size=64x36 audio=48000
  world seconds=4
    physics
      media_source a1 kind=audio_bed media=\"a\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=2822400000 gain=12
    output
      audio_op lim kind=audio.limiter params=\"{\\\"limit_db\\\":-6,\\\"release_ms\\\":50}\"
";
    let mixed = program(&project(text)).render(sources(), 0, 4 * RATE as usize);
    let limit = 10f32.powf(-6.0 / 20.0);
    let peak = mixed
        .iter()
        .fold(0f32, |peak, sample| peak.max(sample.abs()));
    assert!(peak <= limit * (1.0 + 1e-6), "{peak} over {limit}");
    // It takes the level down to the limit, not under it.
    assert!(peak > limit * 0.95, "{peak}");
}

#[test]
fn denoising_takes_the_noise_down_and_leaves_a_tone_over_it() {
    let text = "\
sequence s1 rate=24 size=64x36 audio=48000
  world seconds=4
    physics
      media_source a1 kind=audio_bed media=\"a\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=2822400000
    output
      audio_op dn kind=audio.denoise params=\"{\\\"reduction_db\\\":20,\\\"noise_db\\\":-40}\"
";
    // White noise at -40 dB, alone and under a tone.
    let hiss = hiss(5, 0.01 * 12f32.sqrt(), false);
    let tone = tone(440.0, 0.5);
    let both: Vec<f32> = tone.iter().zip(&hiss).map(|(a, b)| a + b).collect();
    let denoised = |sound: Vec<f32>| {
        program(&project(text)).render(library(&[("a", sound)]), 0, 4 * RATE as usize)
    };
    let steady = |samples: &[f32]| samples[RATE as usize * 2..RATE as usize * 6].to_vec();
    let alone = steady(&denoised(hiss.clone()));
    let under = steady(&denoised(both));
    let (hiss, tone) = (steady(&hiss), steady(&tone));
    let noise = rms(hiss.iter().copied());
    let left = rms(alone.iter().copied());
    assert!(
        20.0 * (left / noise).log10() < -10.0,
        "the noise alone is {left} after, {noise} before"
    );
    // The tone comes back where it was, and less of the noise with it.
    let off = rms(under.iter().zip(&tone).map(|(made, tone)| made - tone));
    assert!(off < noise * 0.5, "{off} off the tone, the noise {noise}");
}

/// Layer-P `AnalogCircuit` + `media_source` + Layer-E `audio_op` chain must be bit-for-bit
/// chunk-size invariant across arbitrary block cuts.
#[test]
fn unified_atomic_and_foley_tracks_are_chunk_size_invariant() {
    let graph_json = serde_json::to_string(&gauge_audio::atomic::atomic_snare_spec(
        185.0, 1.35, 1.0, 0.25, 5.0,
    ))
    .unwrap();
    let doc = format!(
        "\
sequence s1 rate=24 size=64x36 audio=48000
  world seconds=1
    physics
      circuit a1 pos=0,0,0 q=1,0,0,0 graph={graph_json:?}
      media_source b1 kind=audio_bed media=\"a\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=705600000 gain=-12
    output
      audio_op eq3 kind=audio.eq3 params=\"{{\\\"low\\\":1,\\\"mid\\\":0,\\\"high\\\":2}}\"
      audio_op rev kind=audio.reverb params=\"{{\\\"size\\\":0.6,\\\"mix\\\":0.35}}\"
      audio_op lim kind=audio.limiter params=\"{{\\\"limit_db\\\":-2,\\\"release_ms\\\":60}}\"
"
    );
    let proj = project(&doc);
    let prog = program(&proj);
    let frames = RATE as usize / 2;
    let whole = prog.render(sources(), 0, frames);
    assert!(
        rms(whole.iter().copied()) > 0.005,
        "unified Layer-P circuit + media_source + audio_op must emit audible stereo signal"
    );
    for block in [1usize, 13, 257, 1024] {
        let mut mixer = Mixer::new(&prog, sources(), 0);
        let mut cut = Vec::with_capacity(whole.len());
        while cut.len() < whole.len() {
            let n = block.min((whole.len() - cut.len()) / 2);
            let mut buf = vec![0.0f32; n * 2];
            mixer.pull(&mut buf);
            cut.extend_from_slice(&buf);
        }
        assert_eq!(
            whole, cut,
            "unified audio mix diverged at block size {block}"
        );
    }
}

/// Programmable `audio.kernel` (`KernelDomain::Audio`) must evaluate `left`/`right`/`phase`/`p0`
/// analytically in streaming playback and stay bit-for-bit invariant across arbitrary block sizes.
#[test]
fn audio_kernel_effect_matches_analytic_dsp_and_is_chunk_size_invariant() {
    let doc = r#"
sequence s1 rate=24 size=64x36 audio=48000
  world seconds=1
    physics
      media_source a1 kind=audio_bed media="a" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=705600000 gain=-18
    output
      audio_op k1 kind=audio.kernel code="vec2(left * p0 + 0.25 * sin(phase), right * p0 - 0.25 * sin(phase))" params="{\"freq\":220,\"p0\":0.5}" mix=1.0
"#;
    let proj = project(doc);
    let prog = program(&proj);
    let frames = 4096usize;
    let whole = prog.render(sources(), 0, frames);
    assert!(
        rms(whole.iter().copied()) > 0.1,
        "audio.kernel carrier + processed signal must be audible"
    );
    // Late samples must show opposite-sign stereo carrier (+/-0.25*sin).
    let tail_diff: f32 = whole[whole.len() - 512..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[l, r]| (l - r).abs())
        .fold(0.0f32, f32::max);
    assert!(
        tail_diff > 0.3,
        "expected opposing stereo kernel carrier in tail, got max |L-R|={tail_diff}"
    );
    for block in [1usize, 17, 137, 512] {
        let mut mixer = Mixer::new(&prog, sources(), 0);
        let mut cut = Vec::with_capacity(whole.len());
        while cut.len() < whole.len() {
            let n = block.min((whole.len() - cut.len()) / 2);
            let mut buf = vec![0.0f32; n * 2];
            mixer.pull(&mut buf);
            cut.extend_from_slice(&buf);
        }
        assert_eq!(whole, cut, "audio.kernel diverged at block size {block}");
    }
}
