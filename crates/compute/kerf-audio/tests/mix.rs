//! The mixer's properties, through its public interface: projects written as documents, media
//! that are made-up signals.

use kerf_audio::{Decoded, Library, Mixer, Program, Reader, RATE};
use kerf_model::{Catalog, Param, Project, Time, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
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
        "kerf 1\nproject name=\"mix\"\n\
         media a path=\"a\" rate=24 dur=6s audio=2ch@48000\n\
         media b path=\"b\" rate=24 dur=6s audio=2ch@48000\n\
         media c path=\"c\" rate=24 dur=6s audio=2ch@48000\n\
         {body}"
    );
    kerf_lang::parse_document(&text, Catalog::builtin())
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

/// Everything the mixer does, at once: keyframed gain and pan, a crossfade, every effect, a
/// speed ramp, a reversed clip, a clip at another speed, and a nested sequence whose bus
/// compresses it, under a program bus that limits.
const EVERYTHING: &str = "\
sequence s1 rate=24 size=64x36 audio=48000
  bus master_fx
    fx audio.limiter limit_db=-3 release_ms=80
  bus verb to=master_fx
    fx audio.reverb size=0.6 mix=0.3
  track A1 audio bus=verb
    clip a1 media=a src=0s at=0s dur=2s
      set gain={0f:-12 12f:0:0.42,0,0.58,1 30f:-6:ease} pan={0f:-1 48f:1:ease-in}
      fx audio.eq3 low=4 mid=-2 high=3
      fx audio.compressor threshold_db=-20 ratio=4 attack_ms=5 release_ms=100 makeup_db=3
      fx audio.passive_eq low_boost_db=8 low_cut_db=6 high_boost_db=5 high_cut_db=3
      fx audio.compressor model=opto threshold_db=-24
      fx audio.compressor model=fet threshold_db=-24 attack_ms=0.05
      fx audio.analog_fx kind=transformer drive=2
    clip a2 media=b src=1s at=2s dur=2s
      fx audio.gate threshold_db=-30
      fx audio.deesser amount=0.7
    transition x1 from=a1 to=a2 fx=crossfade@1 dur=12f
  track A2 audio
    clip r1 media=c src=1s at=0.5s dur=1.5s speed=-1
      fx audio.denoise reduction_db=10 noise_db=-50
    clip f1 media=a src=0s at=2s dur=1s speed=1.5
      fx audio.delay time_ms=120 feedback=0.5 mix=0.4
    clip p1 media=b src=0s at=3s dur=2s speed={0f:0.5 48f:2:ease}
  track A3 audio
    clip n1 seq=inner src=0s at=1s dur=3s
      set gain=-3
      fx audio.eq lowcut_hz=120 presence_db=2
sequence inner rate=24 size=64x36 audio=48000
  bus squash
    fx audio.compressor threshold_db=-24 ratio=6 attack_ms=2 release_ms=150 makeup_db=6
  track B1 audio bus=squash
    clip i1 media=c src=0s at=0s dur=3s
  track B2 audio bus=squash
    clip i2 media=b src=2s at=0.5s dur=2s speed=0.75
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

/// Where nothing holds what it heard (placing, trimming, gain and pan however they move,
/// crossfades, playing backward, buses' levels, nested sequences), a mix started anywhere, as
/// playback starts one where it seeks, is the rest of one started earlier, sample for sample.
#[test]
fn a_mix_started_anywhere_is_the_rest_of_one_started_before() {
    let project = project(
        "\
sequence s1 rate=24 size=64x36 audio=48000
  bus b gain=-3 pan=0.2
  track A1 audio bus=b
    clip a1 media=a src=0s at=0s dur=2s
      set gain={0f:-12 12f:0:ease 40f:-6} pan={0f:-1 48f:1:ease-in}
    clip a2 media=b src=1s at=2s dur=2s
    transition x1 from=a1 to=a2 fx=crossfade@1 dur=12f curve=equal-power
  track A2 audio
    clip r1 media=c src=1s at=0.5s dur=1.5s speed=-1
    clip n1 seq=inner src=0.5s at=2s dur=2s
      set gain=-2
sequence inner rate=24 size=64x36 audio=48000
  bus ib gain=-4
  track B1 audio bus=ib
    clip i1 media=c src=0s at=0s dur=3s
  track B2 audio
    clip i2 media=a src=0s at=1s dur=2s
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
fn a_linear_bus_mixes_two_clips_as_the_sum_of_each_alone() {
    let both = "\
sequence s1 rate=24 size=64x36 audio=48000
  bus room gain={0f:-2 48f:1} pan=0.3
    fx audio.eq3 low=5 mid=-3 high=2
    fx audio.delay time_ms=90 feedback=0.6 mix=0.5
    fx audio.reverb size=0.8 mix=0.4
  track A1 audio bus=room
    clip a1 media=a src=0s at=0s dur=3s
      set gain=-4 pan={0f:-0.5 72f:0.5}
  track A2 audio bus=room
    clip b1 media=b src=0s at=0.5s dur=2s
      fx audio.eq lowcut_hz=150 presence_db=-4
";
    let frames = 3 * RATE as usize;
    let mixed = program(&project(both)).render(sources(), 0, frames);
    let alone = |muted: &str| {
        let text = both.replace(
            &format!("  track {muted} audio"),
            &format!("  track {muted} audio muted=true"),
        );
        program(&project(&text)).render(sources(), 0, frames)
    };
    let (first, second) = (alone("A2"), alone("A1"));
    let error = rms(mixed
        .iter()
        .zip(first.iter().zip(&second))
        .map(|(mix, (a, b))| mix - (a + b)));
    let level = rms(mixed.iter().copied());
    assert!(level > 0.05);
    assert!(error / level < 1e-6, "the sum is {:e} off", error / level);
}

#[test]
fn a_compressor_on_a_nested_bus_hears_the_submix() {
    let nested = |inner: &str| {
        format!(
            "sequence s1 rate=24 size=64x36 audio=48000
  track A1 audio
    clip n1 seq=inner src=0s at=0s dur=4s
{inner}"
        )
    };
    let compressor =
        "fx audio.compressor threshold_db=-30 ratio=8 attack_ms=1 release_ms=200 makeup_db=0";
    // Two clips summed on a bus that compresses them.
    let on_the_bus = nested(&format!(
        "sequence inner rate=24 size=64x36 audio=48000
  bus squash
    {compressor}
  track B1 audio bus=squash
    clip i1 media=a src=0s at=0s dur=4s
  track B2 audio bus=squash
    clip i2 media=b src=0s at=0s dur=4s
"
    ));
    // The same compressor on each clip, which is what pushing it down onto them would play.
    let on_each_clip = nested(&format!(
        "sequence inner rate=24 size=64x36 audio=48000
  track B1 audio
    clip i1 media=a src=0s at=0s dur=4s
      {compressor}
  track B2 audio
    clip i2 media=b src=0s at=0s dur=4s
      {compressor}
"
    ));
    // The submix itself as one file, through the compressor.
    let on_the_sum = nested(&format!(
        "sequence inner rate=24 size=64x36 audio=48000
  track B1 audio
    clip i1 media=c src=0s at=0s dur=4s
      {compressor}
"
    ));
    let (a, b) = (tone(440.0, 0.5), noise(7, 0.8));
    let sum: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
    let media = library(&[("a", a), ("b", b), ("c", sum)]);
    let frames = 4 * RATE as usize;
    let bus = program(&project(&on_the_bus)).render(media.clone(), 0, frames);
    let each = program(&project(&on_each_clip)).render(media.clone(), 0, frames);
    let summed = program(&project(&on_the_sum)).render(media, 0, frames);
    let level = rms(bus.iter().copied());
    let to_sum = rms(bus.iter().zip(&summed).map(|(a, b)| a - b)) / level;
    let to_each = rms(bus.iter().zip(&each).map(|(a, b)| a - b)) / level;
    assert!(
        to_sum < 1e-6,
        "the bus is {to_sum:e} off its submix compressed"
    );
    assert!(
        to_each > 0.1,
        "a compressor on each clip should not sound like one on their sum ({to_each:e})"
    );
}

#[test]
fn keyframed_gain_and_pan_follow_their_curves_at_every_sample() {
    let text = "\
sequence s1 rate=24 size=64x36 audio=48000
  track A1 audio
    clip a1 media=a src=0s at=0s dur=2s
      set gain={0f:-30 20f:0:0.1,0.9,0.2,1 40f:-6:ease-out} pan={0f:-0.8 24f:0.6:0.3,0,0.7,1}
";
    let project = project(text);
    let clip = project.clip("a1").expect("a1");
    let (gain, pan) = (&clip.props["gain"], &clip.props["pan"]);
    let source = tone(440.0, 0.5);
    let mixed = program(&project).render(library(&[("a", source.clone())]), 0, 2 * RATE as usize);
    let number = |param: &Param, at: Time| param.value_at(at).as_number().unwrap();
    let mut worst: f64 = 0.0;
    for (n, frame) in mixed.as_chunks::<2>().0.iter().enumerate() {
        let at = kerf_audio::time_of(n as i64);
        let level = 10f64.powf(number(gain, at) / 20.0);
        let angle = (number(pan, at).clamp(-1.0, 1.0) + 1.0) * std::f64::consts::FRAC_PI_4;
        let (l, r) = (
            (std::f64::consts::SQRT_2 * angle.cos()).min(1.0),
            (std::f64::consts::SQRT_2 * angle.sin()).min(1.0),
        );
        let input = f64::from(source[n * 2]);
        worst = worst
            .max((f64::from(frame[0]) - input * level * l).abs())
            .max((f64::from(frame[1]) - input * level * r).abs());
    }
    assert!(worst < 1e-6, "{worst:e} off the curves");
}

/// The largest step from one sample to the next, in either channel.
fn largest_step(mixed: &[f32]) -> f64 {
    mixed
        .as_chunks::<2>()
        .0
        .windows(2)
        .flat_map(|pair| [pair[1][0] - pair[0][0], pair[1][1] - pair[0][1]])
        .fold(0.0, |most, step| most.max(f64::from(step.abs())))
}

/// A parameter that keyframes move plays the same samples however the blocks are cut, and on a
/// steady tone takes no step from one sample to the next larger than the tone takes with the
/// parameter held anywhere along its move: nothing clicks on the way. Each row is a parameter
/// of a clip or of an effect, written with `{}` where its value goes, and the two values it
/// moves between over two seconds.
#[test]
#[ignore = "slow: exhaustive multi-block audio mix click sweep"]
fn a_keyed_parameter_moves_without_a_click_however_the_blocks_are_cut() {
    let rows = [
        ("set pan={}", -1.0, 1.0),
        ("fx audio.eq3 low={} mid=2 high=-3", -12.0, 12.0),
        ("fx audio.eq3 low=1 mid={} high=-3", -12.0, 12.0),
        ("fx audio.eq3 low=1 mid=2 high={}", -12.0, 12.0),
        ("fx audio.eq lowcut_hz={} presence_db=3", 20.0, 300.0),
        ("fx audio.eq lowcut_hz=80 presence_db={}", -12.0, 12.0),
        ("fx audio.limiter limit_db=-9 release_ms={}", 10.0, 1000.0),
        ("fx audio.compressor threshold_db={} ratio=4", -40.0, -6.0),
        ("fx audio.compressor threshold_db=-24 ratio={}", 1.0, 20.0),
        ("fx audio.compressor attack_ms={}", 0.5, 500.0),
        ("fx audio.compressor release_ms={}", 10.0, 2000.0),
        ("fx audio.compressor makeup_db={}", 0.0, 12.0),
        (
            "fx audio.compressor model=opto threshold_db={}",
            -40.0,
            -6.0,
        ),
        (
            "fx audio.compressor model=fet threshold_db=-24 attack_ms={}",
            0.02,
            0.8,
        ),
        ("fx audio.passive_eq low_boost_db={}", 0.0, 14.0),
        ("fx audio.passive_eq low_cut_db={}", 0.0, 18.0),
        ("fx audio.passive_eq low_boost_db=10 low_hz={}", 20.0, 200.0),
        (
            "fx audio.passive_eq high_boost_db=10 high_hz={}",
            3000.0,
            16_000.0,
        ),
        (
            "fx audio.passive_eq high_cut_db=10 high_cut_hz={}",
            5000.0,
            20_000.0,
        ),
        ("fx audio.passive_eq high_boost_db={}", 0.0, 18.0),
        ("fx audio.passive_eq high_cut_db={}", 0.0, 16.0),
        ("fx audio.gate threshold_db={} ratio=4", -60.0, 0.0),
        ("fx audio.gate threshold_db=-6 ratio={}", 1.0, 20.0),
        ("fx audio.gate threshold_db=-6 attack_ms={}", 0.5, 500.0),
        ("fx audio.gate threshold_db=-6 release_ms={}", 10.0, 2000.0),
        ("fx audio.deesser amount={}", 0.0, 1.0),
        ("fx audio.denoise reduction_db={} noise_db=-30", 0.0, 60.0),
        ("fx audio.denoise reduction_db=20 noise_db={}", -80.0, -20.0),
        ("fx audio.reverb size=0.6 mix={}", 0.0, 1.0),
    ];
    let frames = 2 * RATE as usize;
    let media = library(&[("a", tone(440.0, 0.5))]);
    let plan = |line: &str, value: &str| {
        let text = format!(
            "sequence s1 rate=24 size=64x36 audio=48000\n  track A1 audio\n    \
             clip a1 media=a src=0s at=0s dur=3s\n      {}\n",
            line.replace("{}", value)
        );
        program(&project(&text))
    };
    for (line, from, to) in rows {
        let keyed = plan(line, &format!("{{0f:{from} 48f:{to}}}"));
        let whole = keyed.render(media.clone(), 0, frames);
        for block in [5usize, 33, 1000] {
            let mut mixer = Mixer::new(&keyed, media.clone(), 0);
            let mut cut = vec![0.0; whole.len()];
            for out in cut.chunks_mut(block * 2) {
                mixer.pull(out);
            }
            assert!(cut == whole, "`{line}`: blocks of {block} differ");
        }
        let held = [from, (from + to) / 2.0, to]
            .map(|value| {
                largest_step(&plan(line, &value.to_string()).render(media.clone(), 0, frames))
            })
            .into_iter()
            .fold(0.0, f64::max);
        let moving = largest_step(&whole);
        assert!(
            moving <= held * 1.02,
            "`{line}`: a step of {moving} while it moves, {held} at most while it is held"
        );
    }
}

#[test]
fn an_equal_power_crossfade_keeps_the_power_of_two_uncorrelated_sounds() {
    let text = "\
sequence s1 rate=24 size=64x36 audio=48000
  track A1 audio
    clip a1 media=b src=0s at=0s dur=2s
    clip a2 media=c src=1s at=2s dur=2s
    transition x1 from=a1 to=a2 fx=crossfade@1 dur=24f curve=equal-power
";
    let (b, c) = (hiss(3, 0.5, false), hiss(11, 0.5, false));
    let mixed =
        program(&project(text)).render(library(&[("b", b), ("c", c)]), 0, 4 * RATE as usize);
    // Steady power before, through, and after the crossfade, a tenth of a second at a time.
    let window = |from: f64| {
        let lo = (from * f64::from(RATE)) as usize * 2;
        rms(mixed[lo..lo + 4_800 * 2].iter().copied())
    };
    let before = window(0.5);
    let (during, after) = (
        (15..25).map(|tenth| window(f64::from(tenth) / 10.0)),
        window(3.0),
    );
    for level in during.chain([after]) {
        assert!(
            (20.0 * (level / before).log10()).abs() < 0.5,
            "{level} against {before}"
        );
    }
}

#[test]
fn another_speed_keeps_the_pitch_and_the_length() {
    let text = "\
sequence s1 rate=24 size=64x36 audio=48000
  track A1 audio
    clip a1 media=a src=0s at=0s dur=2s speed=1.5
    clip a2 media=a src=0s at=2s dur=2s speed={0f:0.6 48f:1.8:ease}
";
    let mixed = program(&project(text)).render(sources(), 0, 4 * RATE as usize);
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
    for (from, what) in [(0.2, "at 1.5"), (2.2, "ramping"), (3.4, "ramping")] {
        let rate = crossings(from, 0.5);
        assert!(
            (rate - 880.0).abs() < 880.0 * 0.03,
            "{what}: {rate} crossings a second"
        );
    }
    // Heard to the end of each clip, at the tone's level.
    let tail = rms(mixed[(3.9 * f64::from(RATE)) as usize * 2..]
        .iter()
        .copied());
    assert!(
        (tail - 0.5 / std::f64::consts::SQRT_2).abs() < 0.05,
        "{tail}"
    );
}

#[test]
fn a_track_alone_is_what_it_feeds_its_bus() {
    let text = "\
sequence s1 rate=24 size=64x36 audio=48000
  bus loud gain=12
  track A1 audio bus=loud
    clip a1 media=a src=0s at=0s dur=2s
      set gain=-6
  track A2 audio
    clip b1 media=b src=0s at=0s dur=2s
";
    let program = program(&project(text));
    assert_eq!(program.tracks().collect::<Vec<_>>(), ["A1", "A2"]);
    let alone = program.track("A1").expect("A1 is heard");
    let stem = alone.render(sources(), 0, RATE as usize);
    let source = tone(440.0, 0.5);
    let expected = 10f32.powf(-6.0 / 20.0);
    for (made, was) in stem.iter().zip(&source) {
        assert!((made - was * expected).abs() < 1e-6);
    }
    assert!(program.track("A9").is_none());
}

#[test]
fn no_sample_leaves_a_limiter_over_its_limit() {
    let text = "\
sequence s1 rate=24 size=64x36 audio=48000
  bus top
    fx audio.limiter limit_db=-6 release_ms=50
  track A1 audio bus=top
    clip a1 media=a src=0s at=0s dur=4s
      set gain=12
  track A2 audio bus=top
    clip b1 media=b src=0s at=1s dur=3s
      set gain=6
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
  track A1 audio
    clip a1 media=a src=0s at=0s dur=4s
      fx audio.denoise reduction_db=20 noise_db=-40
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

/// A parameter that is not a number (which a document's expressions never give, but a model
/// made or edited in code can hold) silences the clip whose gain it is, centres the clip whose
/// pan it is, and leaves an effect in its range; nothing else hears it, not even the filters on
/// the bus all of them feed.
#[test]
fn a_parameter_that_is_not_a_number_stays_where_it_is() {
    const BUS: &str = "\
sequence s1 rate=24 size=64x36 audio=48000
  bus b
    fx audio.eq3 low=4 high=-3
    fx audio.compressor threshold_db=-20 ratio=4
  track A1 audio bus=b
    clip a1 media=a src=0s at=0s dur=3s
";
    let three = format!(
        "{BUS}  track A2 audio bus=b\n    clip a2 media=b src=0s at=0s dur=3s\n  track A3 audio bus=b\n    clip a3 media=c src=0s at=0s dur=3s\n      fx audio.delay time_ms=90 feedback=0.5 mix=0.4\n"
    );
    let nan = || Param::Static(Value::Number(f64::NAN));
    let mut odd = project(&three);
    let tracks = &mut odd.sequences[0].tracks;
    tracks[0].clips[0].props.insert("pan".into(), nan());
    tracks[1].clips[0].props.insert("gain".into(), nan());
    tracks[2].clips[0].effects[0]
        .params
        .insert("time_ms".into(), nan());
    let mixed = program(&odd).render(sources(), 0, 3 * RATE as usize);
    // `a1` in the centre, `a2` silent, `a3`'s delay as short as it goes.
    let expected = program(&project(&format!(
        "{BUS}  track A3 audio bus=b\n    clip a3 media=c src=0s at=0s dur=3s\n      fx audio.delay time_ms=1 feedback=0.5 mix=0.4\n"
    )))
    .render(sources(), 0, 3 * RATE as usize);
    assert!(rms(expected.iter().copied()) > 0.05, "it sounds");
    assert!(mixed == expected);
}

/// A library that counts the files it opens.
struct Counted {
    library: Arc<dyn Library>,
    opened: AtomicUsize,
}

impl Library for Counted {
    fn open(&self, path: &str) -> Option<Box<dyn Reader>> {
        self.opened.fetch_add(1, Ordering::Relaxed);
        self.library.open(path)
    }
}

/// A clip that plays a nested sequence backward is heard from the end of its mix, so all of it is
/// mixed before its first sample: mixers of the same program that each start anew (a picture
/// drawing the sound about each of its frames, playback seeking) mix it once between them, and
/// each hears what it would alone.
#[test]
fn a_nested_sequence_played_backward_is_mixed_once_for_every_mixer_of_its_program() {
    let project = project(
        "\
sequence s1 rate=24 size=64x36 audio=48000
  track A1 audio
    clip n1 seq=inner src=0s at=0s dur=3s speed=-1
sequence inner rate=24 size=64x36 audio=48000
  bus squash
    fx audio.compressor threshold_db=-24 ratio=6 attack_ms=2 release_ms=150 makeup_db=6
  track B1 audio bus=squash
    clip i1 media=b src=0s at=0s dur=3s
",
    );
    let shared = program(&project);
    let counted = Arc::new(Counted {
        library: sources(),
        opened: AtomicUsize::new(0),
    });
    let library: Arc<dyn Library> = counted.clone();
    let rate = i64::from(RATE);
    // Later and then earlier, so that the mix is read further along than it was first mixed.
    for at in [2 * rate, rate / 2, 0, rate] {
        let heard = shared.render(library.clone(), at, 4800);
        assert!(heard.iter().any(|sample| sample.abs() > 0.01), "it sounds");
        // A program planned afresh keeps nothing another mixer made.
        let alone = program(&project).render(sources(), at, 4800);
        assert!(heard == alone, "from {at}, as a mixer alone hears it");
    }
    assert_eq!(
        counted.opened.load(Ordering::Relaxed),
        1,
        "the nested sequence's media is read by one mix"
    );
}

/// Parallel routing DAG with asymmetric lookahead latencies (direct path latency 0 + aux bus
/// carrying `audio.limiter` with non-zero lookahead) must align BOTH paths to the exact same
/// sample via Leiserson–Saxe longest-path retiming (`DelayFifo` edge slack).
#[test]
fn parallel_aux_send_dag_aligns_direct_and_delayed_bus_to_exact_sample() {
    let impulse_sample = 2048usize;
    let total_frames = 8192usize;
    let mut impulse = vec![0.0f32; total_frames * 2];
    // Below limiter threshold (-1 dBFS ≈ 0.891) so limiter acts as a pure unity-gain lookahead
    // delay line without altering amplitude.
    impulse[impulse_sample * 2] = 0.25;
    impulse[impulse_sample * 2 + 1] = 0.25;
    let lib = library(&[("a", impulse)]);

    let doc = "\
sequence s1 rate=24 size=64x36 audio=48000
  bus aux_lim
    fx audio.limiter limit_db=-1 release_ms=50
  track A1 audio
    send aux_lim level=0
    clip c1 media=a src=0s at=0s dur=1s
";
    let proj = project(doc);
    let prog = program(&proj);
    let mut mixer = Mixer::new(&prog, lib.clone(), 0);
    assert!(
        mixer.pdc_latency_samples() > 0,
        "aux bus limiter must report positive lookahead PDC latency"
    );
    let mut out = vec![0.0f32; total_frames * 2];
    mixer.pull(&mut out);

    // Direct (0.25) + latency-compensated aux_lim (0.25) must constructively sum to 0.50 on
    // the exact sample `impulse_sample`, with zero smeared twin peak elsewhere.
    let peak_l = out[impulse_sample * 2];
    let peak_r = out[impulse_sample * 2 + 1];
    assert!(
        (peak_l - 0.5).abs() < 1e-4 && (peak_r - 0.5).abs() < 1e-4,
        "expected constructive aligned sum 0.5 at sample {impulse_sample}, got ({peak_l}, {peak_r})"
    );
    for f in 0..total_frames {
        if f != impulse_sample {
            assert!(
                out[f * 2].abs() < 1e-5 && out[f * 2 + 1].abs() < 1e-5,
                "uncompensated twin impulse leaked at sample {f}: ({}, {})",
                out[f * 2],
                out[f * 2 + 1]
            );
        }
    }
}

/// Unified DAG carrying `tempo`, pre/post aux sends, track insert FX, `audio.synth`, `audio.sfx`,
/// `audio.foley`, and `audio.analog_fx` must be bit-for-bit chunk-size invariant across arbitrary
/// block cuts.
#[test]
fn unified_synth_sfx_foley_analog_fx_dag_is_chunk_size_invariant() {
    let score_json = r#"{"notes":[{"beat":0.0,"duration_beats":1.0,"freq_hz":261.6256,"velocity":0.82},{"beat":0.5,"duration_beats":0.75,"freq_hz":391.9954,"velocity":0.76}]}"#;
    let doc = format!(
        "\
sequence s1 rate=24 size=64x36 audio=48000
  tempo bpm=120
  bus master
    fx audio.limiter limit_db=-2 release_ms=60
  bus tape to=master gain=-3
    fx audio.analog_fx kind=tape drive=1.5 mix=0.8
  track A1 audio bus=master gain=-2 pan=-0.2
    fx audio.eq3 low=1 mid=0 high=2
    send tape level=-6 pre=true
    clip m1 gen=audio.synth@1 at=0s dur=1s
      set recipe=\"sav_felt_piano\" score={score_json:?}
  track A2 audio bus=master gain=-4
    send tape level=-9
    clip sfx1 gen=audio.sfx@1 at=0s dur=1s
      set kind=riser intensity=0.6
  track A3 audio bus=master gain=-3
    clip f1 gen=audio.foley@1 at=0s dur=1s
      set material=metal scale=0.9
"
    );
    let proj = project(&doc);
    let prog = program(&proj);
    let frames = RATE as usize / 2;
    let whole = prog.render(sources(), 0, frames);
    assert!(
        rms(whole.iter().copied()) > 0.01,
        "unified Synth+SFX+Foley+AnalogFX DAG must emit audible stereo signal"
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
            "unified audio DAG diverged at block size {block}"
        );
    }
}

/// Programmable `audio.kernel` (`KernelDomain::Audio`) must evaluate `left`/`right`/`phase`/`p0`
/// analytically in the streaming DAG and stay bit-for-bit invariant across arbitrary block sizes.
#[test]
fn audio_kernel_effect_matches_analytic_dsp_and_is_chunk_size_invariant() {
    let doc = r#"
sequence s1 rate=24 size=64x36 audio=48000
  bus master
    fx audio.kernel code="vec2(left * p0 + 0.25 * sin(phase), right * p0 - 0.25 * sin(phase))" freq=220 p0=0.5 mix=1.0
  track A1 audio bus=master
    clip sfx1 gen=audio.sfx@1 at=0s dur=1s
      set kind=impact intensity=0.4
"#;
    let proj = project(doc);
    let prog = program(&proj);
    let frames = 4096usize;
    let whole = prog.render(sources(), 0, frames);
    assert!(
        rms(whole.iter().copied()) > 0.1,
        "audio.kernel carrier + processed signal must be audible"
    );
    // Late samples (where impact has decayed) must still show opposite-sign stereo carrier (+/-0.25*sin).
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
