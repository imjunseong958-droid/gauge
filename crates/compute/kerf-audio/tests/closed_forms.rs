//! What the mixer makes of a document, held to what the document says in closed form: where each
//! source sample lands, the decibel and pan laws, the shapes of crossfades, the transfer functions
//! of the filters, the impulse responses of the echoes, and the static curves of the dynamics.
//! `mix.rs` holds the mixer to the properties that need no formula (blocks of any size, sums of
//! linear paths, curves followed at every sample).

use kerf_audio::{Decoded, Library, Program, Reader, RATE};
use kerf_model::{Catalog, Project};
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, SQRT_2, TAU};
use std::sync::Arc;

const SECONDS: usize = 4;
/// Frames in a second.
const R: usize = RATE as usize;

struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

/// Tones at three heights that are loud and soft by turns, a little noise under them, and the
/// right channel not quite the left.
fn music() -> Vec<f32> {
    let mut noise = Noise(0x9E37_79B9_7F4A_7C15);
    (0..SECONDS * R)
        .flat_map(|at| {
            let t = at as f64 / f64::from(RATE);
            let loud = if (at / 24_000) % 2 == 0 { 0.6 } else { 0.05 };
            let tones = |shift: f64| {
                [(220.0, 0.5), (1_700.0, 0.3), (6_500.0, 0.2)]
                    .iter()
                    .map(|(hertz, share)| share * (TAU * hertz * t + shift).sin())
                    .sum::<f64>()
            };
            [
                (loud * tones(0.0) + 0.02 * noise.next()) as f32,
                (loud * tones(0.4) + 0.02 * noise.next()) as f32,
            ]
        })
        .collect()
}

/// Hiss in bursts, bright (each sample less the one before), as sibilants are.
fn hiss() -> Vec<f32> {
    let mut noise = Noise(0x2545_F491_4F6C_DD1D);
    let mut last = [0.0, 0.0];
    (0..SECONDS * R)
        .flat_map(|at| {
            let on = if (at / 9_600) % 3 == 0 { 0.4 } else { 0.01 };
            let mut frame = [0.0f32; 2];
            for (channel, value) in frame.iter_mut().enumerate() {
                let next = noise.next();
                *value = (on * (next - last[channel])) as f32;
                last[channel] = next;
            }
            frame
        })
        .collect()
}

/// The same value in every sample of both channels.
fn steady(level: f64) -> Vec<f32> {
    vec![level as f32; SECONDS * R * 2]
}

/// Nothing but one frame, `at`, of `left` and `right`.
fn click(at: usize, left: f32, right: f32) -> Vec<f32> {
    let mut samples = vec![0.0; SECONDS * R * 2];
    samples[at * 2] = left;
    samples[at * 2 + 1] = right;
    samples
}

struct Signals(HashMap<String, Arc<Vec<f32>>>);

impl Library for Signals {
    fn open(&self, path: &str) -> Option<Box<dyn Reader>> {
        self.0
            .get(path)
            .map(|sound| Box::new(Decoded(sound.clone())) as Box<dyn Reader>)
    }
}

/// A sequence `s1` with these tracks and buses, over media `m` and `h`, each four seconds.
fn project(body: &str) -> Project {
    let text = format!(
        "kerf 1\nproject name=\"laws\"\n\
         media m path=\"m\" rate=24 dur={SECONDS}s audio=2ch@48000\n\
         media h path=\"h\" rate=24 dur={SECONDS}s audio=2ch@48000\n\
         sequence s1 rate=24 size=64x36 audio=48000\n{body}"
    );
    kerf_lang::parse_document(&text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
}

/// What the mixer makes of the whole of `body`, with `m` and `h` these signals.
fn mixed_from(body: &str, m: &[f32], h: &[f32]) -> Vec<f32> {
    let program = Program::new(&project(body), Catalog::builtin(), None).expect("the sound plans");
    let frames = kerf_audio::sample_of(program.duration()) as usize;
    let library = Signals(
        [("m", m), ("h", h)]
            .into_iter()
            .map(|(path, sound)| (path.to_owned(), Arc::new(sound.to_vec())))
            .collect(),
    );
    program.render(Arc::new(library), 0, frames)
}

/// What the mixer makes of the whole of `body`, with `m` the music and `h` the hiss.
fn mixed(body: &str) -> Vec<f32> {
    mixed_from(body, &music(), &hiss())
}

/// The most any sample of `made` is off `wanted`, frame by frame; they are as long.
fn off(made: &[f32], wanted: impl Fn(usize) -> [f64; 2]) -> f64 {
    made.as_chunks::<2>()
        .0
        .iter()
        .enumerate()
        .fold(0.0, |most: f64, (n, frame)| {
            let wanted = wanted(n);
            most.max((f64::from(frame[0]) - wanted[0]).abs())
                .max((f64::from(frame[1]) - wanted[1]).abs())
        })
}

/// Frame `n` of a signal, as numbers; silence outside it.
fn frame(signal: &[f32], n: i64) -> [f64; 2] {
    usize::try_from(n)
        .ok()
        .and_then(|n| signal.get(n * 2..n * 2 + 2))
        .map_or([0.0; 2], |frame| [f64::from(frame[0]), f64::from(frame[1])])
}

fn amplitude(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

fn decibels(ratio: f64) -> f64 {
    20.0 * ratio.log10()
}

/// The pan law: a cosine law brought to unity at the centre and held there.
fn pan(p: f64) -> [f64; 2] {
    let angle = (p + 1.0) * FRAC_PI_4;
    [
        (SQRT_2 * angle.cos()).min(1.0),
        (SQRT_2 * angle.sin()).min(1.0),
    ]
}

fn rms(samples: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = samples.fold((0.0, 0usize), |(sum, count), sample| {
        (sum + sample * sample, count + 1)
    });
    (sum / count.max(1) as f64).sqrt()
}

const CLIP: &str = "  track A1 audio\n    clip c1 media=m src=0s at=0s dur=3s\n";

fn with(fx: &str) -> String {
    format!("{CLIP}      fx {fx}\n")
}

/// A clip with nothing on it is its media's own samples, each at the sample the document puts
/// it: bit for bit, from the start, from later in the media, and played backward.
#[test]
fn a_clip_is_its_media_sample_for_sample_where_the_document_puts_it() {
    let m = music();
    let whole = mixed(CLIP);
    assert_eq!(whole.len(), 3 * R * 2);
    assert_eq!(whole[..], m[..3 * R * 2]);

    // Half a second into the media, a quarter of a second into the sequence.
    let later = mixed("  track A1 audio\n    clip c1 media=m src=0.5s at=0.25s dur=2s\n");
    assert_eq!(later.len(), (2 * R + R / 4) * 2);
    let shift = (R / 2) as i64 - (R / 4) as i64;
    assert_eq!(
        off(&later, |n| if n < R / 4 {
            [0.0; 2]
        } else {
            frame(&m, n as i64 + shift)
        }),
        0.0
    );

    // Backward: the same three seconds of the media, last frame first, each channel its own.
    let forward = mixed("  track A1 audio\n    clip c1 media=m src=0.5s at=0s dur=3s\n");
    let backward = mixed("  track A1 audio\n    clip c1 media=m src=0.5s at=0s dur=3s speed=-1\n");
    assert_eq!(backward.len(), forward.len());
    let frames = forward.len() / 2;
    assert_eq!(
        off(&backward, |n| frame(&forward, (frames - 1 - n) as i64)),
        0.0
    );
}

/// A level in decibels is `10^(dB/20)`, and a pan the cosine law: on a clip, and on buses, where
/// each bus's level and pan are laid over what feeds it.
#[test]
fn gain_and_pan_are_the_decibel_and_cosine_laws() {
    let (m, h) = (music(), hiss());
    let made = mixed(&format!("{CLIP}      set gain=-4.5 pan=0.35\n"));
    let (level, [left, right]) = (amplitude(-4.5), pan(0.35));
    let worst = off(&made, |n| {
        let [l, r] = frame(&m, n as i64);
        [l * level * left, r * level * right]
    });
    assert!(worst < 1e-6, "a clip: {worst:e}");

    // All the way to a side is that side alone, as loud as it was.
    for (side, keeps) in [(-1.0, 0), (1.0, 1)] {
        let made = mixed(&format!("{CLIP}      set pan={side}\n"));
        let worst = off(&made, |n| {
            let mut wanted = [0.0; 2];
            wanted[keeps] = frame(&m, n as i64)[keeps];
            wanted
        });
        assert!(worst < 1e-6, "pan {side}: {worst:e}");
    }

    // Two tracks are the sum of each as it is placed.
    let made = mixed(
        "  track A1 audio\n    clip c1 media=m src=0s at=0s dur=3s\n  track A2 audio\n    clip c2 media=h src=0s at=1s dur=2s\n      set gain=-3 pan=-0.6\n",
    );
    let (level, [left, right]) = (amplitude(-3.0), pan(-0.6));
    let worst = off(&made, |n| {
        let (first, [l, r]) = (frame(&m, n as i64), frame(&h, n as i64 - R as i64));
        [first[0] + l * level * left, first[1] + r * level * right]
    });
    assert!(worst < 1e-6, "two tracks: {worst:e}");

    // A bus into a bus: the first's level and pan on its track, the second's level on both.
    let made = mixed(
        "  bus b1 gain=-2 pan=0.2 to=b2\n  bus b2 gain=3\n  track A1 audio bus=b1\n    clip c1 media=m src=0s at=0s dur=3s\n  track A2 audio bus=b2\n    clip c2 media=h src=0s at=0s dur=3s\n",
    );
    let (inner, outer, [left, right]) = (amplitude(-2.0), amplitude(3.0), pan(0.2));
    let worst = off(&made, |n| {
        let ([ml, mr], [hl, hr]) = (frame(&m, n as i64), frame(&h, n as i64));
        [
            outer * (inner * left * ml + hl),
            outer * (inner * right * mr + hr),
        ]
    });
    assert!(worst < 1e-6, "buses into buses: {worst:e}");
}

/// A crossfade plays both clips across the cut, each from its handle: over the fade's length
/// centred on the cut, the outgoing clip at `curve(1 - u)` and the incoming at `curve(u)`, `u`
/// the share of the fade played; a straight line, or a quarter sine for equal power.
#[test]
fn a_crossfade_is_its_curve_on_both_clips_across_the_cut() {
    let (m, h) = (music(), hiss());
    // Eighteen frames at 24 a second: 36 000 samples, about the cut at two seconds.
    let (cut, length) = (2 * R as i64, 36_000i64);
    let (start, end) = (cut - length / 2, cut + length / 2);
    for (curve, shape) in [
        ("linear", (|u: f64| u) as fn(f64) -> f64),
        ("equal-power", |u: f64| (u * FRAC_PI_2).sin()),
    ] {
        let made = mixed(&format!(
            "  track A1 audio\n    clip c1 media=m src=0s at=0s dur=2s\n    clip c2 media=h src=1s at=2s dur=1.5s\n    transition x1 from=c1 to=c2 fx=crossfade@1 dur=18f curve={curve}\n"
        ));
        assert_eq!(made.len(), (3 * R + R / 2) * 2);
        let worst = off(&made, |n| {
            let n = n as i64;
            let u = ((n - start) as f64 / length as f64).clamp(0.0, 1.0);
            // The outgoing clip plays on to the end of the fade, the incoming from its start.
            let out = if n < end { frame(&m, n) } else { [0.0; 2] };
            let into = if n >= start {
                frame(&h, n - cut + R as i64)
            } else {
                [0.0; 2]
            };
            let (down, up) = (shape(1.0 - u), shape(u));
            [out[0] * down + into[0] * up, out[1] * down + into[1] * up]
        });
        assert!(worst < 1e-6, "{curve}: {worst:e}");
    }
}

/// A clip of a nested sequence is that sequence's own mix, its buses and all, placed and trimmed
/// as a clip of media is.
#[test]
fn a_nested_sequence_is_its_own_mix_placed_as_a_clip() {
    let (m, h) = (music(), hiss());
    let made = mixed(
        "  track A1 audio\n    clip n1 seq=inner src=0.5s at=0.25s dur=2s\n      set gain=-2\n\
         sequence inner rate=24 size=64x36 audio=48000\n  bus ib gain=-3\n  track B1 audio bus=ib\n    clip i1 media=m src=0s at=0s dur=3s\n  track B2 audio\n    clip i2 media=h src=0s at=1s dur=2s\n",
    );
    let (outer, bus) = (amplitude(-2.0), amplitude(-3.0));
    let worst = off(&made, |n| {
        if n < R / 4 {
            return [0.0; 2];
        }
        // The inner sequence's sample this one plays.
        let inner = (n - R / 4 + R / 2) as i64;
        let (first, second) = (frame(&m, inner), frame(&h, inner - R as i64));
        [
            outer * (bus * first[0] + second[0]),
            outer * (bus * first[1] + second[1]),
        ]
    });
    assert!(worst < 1e-6, "{worst:e}");
}

/// A track that is muted adds exactly nothing, whatever is on it.
#[test]
fn a_muted_track_adds_exactly_nothing() {
    let loud = "  track A2 audio muted=true\n    clip c2 media=h src=0s at=0s dur=3s\n      set gain=12\n      fx audio.delay time_ms=80 feedback=0.8 mix=1\n";
    assert_eq!(mixed(&format!("{CLIP}{loud}")), mixed(CLIP));
    assert!(mixed(loud).iter().all(|sample| *sample == 0.0));
}

/// A second-order filter `(b0 + b1 z⁻¹ + b2 z⁻²) / (a0 + a1 z⁻¹ + a2 z⁻²)` at `hertz`: what it
/// does to a tone there, as a level and a turn of phase.
fn biquad([b0, b1, b2]: [f64; 3], [a0, a1, a2]: [f64; 3], hertz: f64) -> (f64, f64) {
    let w = TAU * hertz / f64::from(RATE);
    // z⁻¹ = cos w − j sin w, z⁻² = cos 2w − j sin 2w.
    let part = |c0: f64, c1: f64, c2: f64| {
        (
            c0 + c1 * w.cos() + c2 * (2.0 * w).cos(),
            -c1 * w.sin() - c2 * (2.0 * w).sin(),
        )
    };
    let ((nr, ni), (dr, di)) = (part(b0, b1, b2), part(a0, a1, a2));
    let under = dr * dr + di * di;
    ((nr * dr + ni * di) / under, (ni * dr - nr * di) / under)
}

/// The Audio EQ Cookbook's filters (Bristow-Johnson), by their analog prototypes' parameters.
#[derive(Clone, Copy)]
enum Cookbook {
    /// A shelf below `0` Hz of `1` dB, with Q `2`.
    LowShelf(f64, f64, f64),
    /// A shelf above `0` Hz of `1` dB, with Q `2`.
    HighShelf(f64, f64, f64),
    /// A bell at `0` Hz of `1` dB, `2` octaves wide between its half-gain points.
    BellOctaves(f64, f64, f64),
    /// A bell at `0` Hz of `1` dB, with Q `2`.
    BellQ(f64, f64, f64),
    /// Two poles cutting below `0` Hz, with Q `1`.
    Highpass(f64, f64),
}

impl Cookbook {
    fn response(self, hertz: f64) -> (f64, f64) {
        let w0 = |f0: f64| TAU * f0 / f64::from(RATE);
        match self {
            Self::LowShelf(f0, db, q) | Self::HighShelf(f0, db, q) => {
                let (a, cos) = (10f64.powf(db / 40.0), w0(f0).cos());
                let beta = 2.0 * a.sqrt() * w0(f0).sin() / (2.0 * q);
                // The high shelf is the low shelf with the sign of every cosine turned.
                let s = if matches!(self, Self::LowShelf(..)) {
                    1.0
                } else {
                    -1.0
                };
                biquad(
                    [
                        a * ((a + 1.0) - s * (a - 1.0) * cos + beta),
                        s * 2.0 * a * ((a - 1.0) - s * (a + 1.0) * cos),
                        a * ((a + 1.0) - s * (a - 1.0) * cos - beta),
                    ],
                    [
                        (a + 1.0) + s * (a - 1.0) * cos + beta,
                        -s * 2.0 * ((a - 1.0) + s * (a + 1.0) * cos),
                        (a + 1.0) + s * (a - 1.0) * cos - beta,
                    ],
                    hertz,
                )
            }
            Self::BellOctaves(f0, db, _) | Self::BellQ(f0, db, _) => {
                let (a, w0) = (10f64.powf(db / 40.0), w0(f0));
                let alpha = match self {
                    Self::BellOctaves(_, _, octaves) => {
                        w0.sin() * (2f64.ln() / 2.0 * octaves * w0 / w0.sin()).sinh()
                    }
                    Self::BellQ(_, _, q) => w0.sin() / (2.0 * q),
                    _ => unreachable!(),
                };
                biquad(
                    [1.0 + alpha * a, -2.0 * w0.cos(), 1.0 - alpha * a],
                    [1.0 + alpha / a, -2.0 * w0.cos(), 1.0 - alpha / a],
                    hertz,
                )
            }
            Self::Highpass(f0, q) => {
                let (w0, alpha) = (w0(f0), w0(f0).sin() / (2.0 * q));
                biquad(
                    [
                        (1.0 + w0.cos()) / 2.0,
                        -(1.0 + w0.cos()),
                        (1.0 + w0.cos()) / 2.0,
                    ],
                    [1.0 + alpha, -2.0 * w0.cos(), 1.0 - alpha],
                    hertz,
                )
            }
        }
    }
}

/// What a clip's effects do to a tone at each of `hertz`, measured: the Fourier transform of what
/// comes back of one click, over the click's, in each channel.
fn measured(fx: &str, hertz: &[f64]) -> Vec<[(f64, f64); 2]> {
    const AT: usize = 64;
    let levels = [0.5f32, -0.25];
    let made = mixed_from(&with(fx), &click(AT, levels[0], levels[1]), &[]);
    hertz
        .iter()
        .map(|hertz| {
            let w = TAU * hertz / f64::from(RATE);
            let mut sums = [(0.0, 0.0); 2];
            for (n, frame) in made.as_chunks::<2>().0.iter().enumerate().skip(AT) {
                let turn = w * (n - AT) as f64;
                for channel in 0..2 {
                    let sample = f64::from(frame[channel]) / f64::from(levels[channel]);
                    sums[channel].0 += sample * turn.cos();
                    sums[channel].1 -= sample * turn.sin();
                }
            }
            sums
        })
        .collect()
}

/// The equalizers are the cookbook's filters, one after another: `audio.eq3` a low shelf at
/// 250 Hz and a high shelf at 4 kHz, each with Q 1/√2, about a bell an octave wide at 1 kHz;
/// `audio.eq` a low cut with Q 0.707 and a presence bell at 3 kHz with Q 1. Held to their
/// transfer functions across the band, in level and in phase, and to what each must do where
/// its definition says it outright.
#[test]
fn the_equalizers_have_the_cookbooks_transfer_functions() {
    let shelf = SQRT_2 / 2.0;
    let cases: [(&str, Vec<Cookbook>); 4] = [
        (
            "audio.eq3 low=6 mid=-4 high=3",
            vec![
                Cookbook::LowShelf(250.0, 6.0, shelf),
                Cookbook::BellOctaves(1000.0, -4.0, 1.0),
                Cookbook::HighShelf(4000.0, 3.0, shelf),
            ],
        ),
        (
            "audio.eq3 mid=5",
            vec![Cookbook::BellOctaves(1000.0, 5.0, 1.0)],
        ),
        (
            "audio.eq lowcut_hz=180 presence_db=4",
            vec![
                Cookbook::Highpass(180.0, 0.707),
                Cookbook::BellQ(3000.0, 4.0, 1.0),
            ],
        ),
        (
            "audio.eq presence_db=-6",
            vec![Cookbook::BellQ(3000.0, -6.0, 1.0)],
        ),
    ];
    let hertz: Vec<f64> = [
        20.0, 45.0, 90.0, 180.0, 250.0, 400.0, 707.0, 1000.0, 1414.0, 2100.0, 3000.0, 4000.0,
        6300.0, 9000.0, 14_000.0, 20_000.0, 23_500.0,
    ]
    .into();
    for (fx, filters) in cases {
        for (hertz, made) in hertz.iter().zip(measured(fx, &hertz)) {
            let wanted = filters.iter().fold((1.0, 0.0), |(re, im), filter| {
                let (r, i) = filter.response(*hertz);
                (re * r - im * i, re * i + im * r)
            });
            for (re, im) in made {
                let apart = (re - wanted.0).hypot(im - wanted.1);
                assert!(apart < 1e-4, "{fx} at {hertz} Hz: {apart:e} off");
            }
        }
    }

    // What the definitions say with no coefficients: a bell is its gain at its centre, a shelf
    // its gain at the end it shelves and nothing at the other, and a low cut with Q 0.707 is
    // 20·log₁₀(0.707) dB at its corner, nothing far above it and everything at nought.
    let level = |fx: &str, hertz: f64| {
        let (re, im) = measured(fx, &[hertz])[0][0];
        decibels(re.hypot(im))
    };
    let nyquist = f64::from(RATE) / 2.0;
    for (fx, hertz, wanted) in [
        ("audio.eq3 mid=5", 1000.0, 5.0),
        ("audio.eq presence_db=-6", 3000.0, -6.0),
        ("audio.eq3 low=6", 0.0, 6.0),
        ("audio.eq3 low=6", nyquist, 0.0),
        ("audio.eq3 high=-9", nyquist, -9.0),
        ("audio.eq3 high=-9", 0.0, 0.0),
        ("audio.eq lowcut_hz=180", 180.0, decibels(0.707)),
        ("audio.eq lowcut_hz=180", nyquist, 0.0),
    ] {
        let made = level(fx, hertz);
        assert!(
            (made - wanted).abs() < 1e-3,
            "{fx} at {hertz} Hz: {made} dB, not {wanted}"
        );
    }
    assert!(level("audio.eq lowcut_hz=180", 0.0) < -80.0);
}

/// An effect on a bus that one track feeds is that effect on the track's clip: the same filter,
/// the same echoes, heard from the same sample.
#[test]
fn an_effect_on_a_bus_is_the_effect_on_what_feeds_it() {
    for fx in [
        "audio.eq3 low=-3 high=4",
        "audio.delay time_ms=60",
        "audio.reverb size=0.7 mix=0.35",
    ] {
        let on_bus = mixed(&format!("  bus b\n    fx {fx}\n  track A1 audio bus=b\n    clip c1 media=m src=0s at=0s dur=3s\n"));
        let on_clip = mixed(&with(fx));
        let worst = off(&on_bus, |n| frame(&on_clip, n as i64));
        assert!(worst < 1e-6, "{fx}: {worst:e}");
    }
}

/// `audio.delay` repeats the sound every `time_ms`, the `k`th repeat at `mix · feedbackᵏ`, for as
/// many as six repeats that are a hundredth or more: `y[n] = x[n] + Σ mix·feedbackᵏ·x[n − k·d]`,
/// `d` the whole samples in `time_ms`. Held to it on a click, which comes back as that sum's
/// terms, and on music.
#[test]
fn a_delay_is_the_sound_and_its_repeats_each_softer_by_the_feedback() {
    let (time, feedback, mix) = (137.0f64, 0.55f64, 0.45f64);
    let fx = format!("audio.delay time_ms={time} feedback={feedback} mix={mix}");
    let d = (time * f64::from(RATE) / 1000.0) as i64;
    let repeats: Vec<(i64, f64)> = (1..=6)
        .map(|k| (k * d, mix * feedback.powi(k as i32)))
        .filter(|(_, level)| *level >= 0.01)
        .collect();
    assert_eq!(repeats.len(), 6, "all six are loud enough here");
    let wanted = |source: &[f32], n: usize| {
        let mut out = frame(source, n as i64);
        for (delay, level) in &repeats {
            let back = frame(source, n as i64 - delay);
            out[0] += level * back[0];
            out[1] += level * back[1];
        }
        out
    };
    let click = click(100, 0.5, -0.25);
    let made = mixed_from(&with(&fx), &click, &[]);
    let worst = off(&made, |n| wanted(&click, n));
    assert!(worst < 1e-7, "a click: {worst:e}");
    let m = music();
    let worst = off(&mixed(&with(&fx)), |n| wanted(&m, n));
    assert!(worst < 1e-6, "music: {worst:e}");

    // A repeat under a hundredth is not made, nor any after it.
    let quiet = mixed_from(
        &with("audio.delay time_ms=100 feedback=0.1 mix=0.5"),
        &click,
        &[],
    );
    let heard: Vec<usize> = quiet
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
        .filter(|(_, frame)| frame[0] != 0.0)
        .map(|(n, _)| n)
        .collect();
    assert_eq!(heard, [100, 100 + 4800]);
}

/// The echoes are linear and never clip: a sound twice as loud comes back twice as loud, past
/// full scale too, which is left to what follows (a limiter, a bus that turns it down).
#[test]
fn echoes_scale_with_the_sound_and_go_over_full_scale_unclipped() {
    let h = hiss();
    for fx in [
        "audio.delay time_ms=60 feedback=0.8 mix=0.9",
        "audio.reverb size=0.7 mix=0.35",
    ] {
        let body =
            format!("  track A1 audio\n    clip c1 media=h src=0s at=0s dur=3s\n      fx {fx}\n");
        let once = mixed_from(&body, &[], &h);
        let doubled: Vec<f32> = h.iter().map(|sample| sample * 2.0).collect();
        let twice = mixed_from(&body, &[], &doubled);
        let worst = off(&twice, |n| {
            frame(&once, n as i64).map(|sample| sample * 2.0)
        });
        assert!(worst < 1e-5, "{fx}: {worst:e}");
        if fx.starts_with("audio.delay") {
            assert!(
                once.iter().any(|sample| sample.abs() > 1.2),
                "the echoes go over 1"
            );
        }
    }
}

/// A reverb is the sound itself and reflections after it: nothing changes before the first
/// reflection, which is no sooner than 12 ms; a click later comes back the same, later; and
/// `mix=0` is the sound alone.
#[test]
fn a_reverb_adds_only_what_follows_the_sound() {
    let fx = "audio.reverb size=0.7 mix=0.35";
    let early = click(100, 0.5, -0.25);
    let made = mixed_from(&with(fx), &early, &[]);
    let first = 12 * R / 1000;
    for (n, frame) in made.as_chunks::<2>().0.iter().enumerate().take(100 + first) {
        let wanted = if n == 100 { [0.5, -0.25] } else { [0.0; 2] };
        assert_eq!(*frame, wanted, "frame {n}");
    }
    let tail = rms(made[(100 + first) * 2..].iter().map(|s| f64::from(*s)));
    assert!(tail > 1e-4, "reflections follow: {tail:e}");

    let moved = mixed_from(&with(fx), &click(100 + 7_001, 0.5, -0.25), &[]);
    assert_eq!(made[..made.len() - 7_001 * 2], moved[7_001 * 2..]);

    let m = music();
    assert_eq!(mixed(&with("audio.reverb size=0.7 mix=0")), m[..3 * R * 2]);
}

/// What a clip's effect does to a sound that stays at `level`, once it has settled: its gain in
/// decibels.
fn settled(fx: &str, level: f64) -> f64 {
    let made = mixed_from(&with(fx), &steady(level), &[]);
    let last = &made[made.len() - 2..];
    assert_eq!(last[0], last[1]);
    decibels(f64::from(last[0]) / level)
}

/// A compressor's static curve: a sound under the knee keeps its level but for the makeup, and
/// one over it comes out `1/ratio` as far over the threshold as it went in,
/// `gain = (threshold − level)·(1 − 1/ratio) + makeup` dB. The knee is 9 dB wide about the
/// threshold, and through it the gain falls from the one to the other without a step.
#[test]
fn a_compressor_follows_its_static_curve() {
    let (threshold, ratio, makeup) = (-18.0, 4.0, 2.0);
    let fx = format!(
        "audio.compressor threshold_db={threshold} ratio={ratio} attack_ms=10 release_ms=120 makeup_db={makeup}"
    );
    for level in [-40.0, -30.0, -23.0] {
        let gain = settled(&fx, amplitude(level));
        assert!((gain - makeup).abs() < 1e-4, "{level} dB: {gain} dB");
    }
    for level in [-13.0, -9.0, -3.0, 0.0] {
        let wanted = (threshold - level) * (1.0 - 1.0 / ratio) + makeup;
        let gain = settled(&fx, amplitude(level));
        assert!(
            (gain - wanted).abs() < 1e-4,
            "{level} dB: {gain} dB, not {wanted}"
        );
    }
    let through: Vec<f64> = (0..=18)
        .map(|step| settled(&fx, amplitude(-22.5 + 0.5 * f64::from(step))))
        .collect();
    assert!((through[0] - makeup).abs() < 1e-4);
    for pair in through.windows(2) {
        assert!(
            pair[1] <= pair[0] + 1e-9 && pair[0] - pair[1] < 0.5,
            "{through:?}"
        );
    }
}

/// A compressor's gain moves in time: when a quiet sound turns loud the gain falls from nought
/// to its settled value without ever turning back, sooner for a shorter attack; when the sound
/// turns quiet again the gain rises back the same way, sooner for a shorter release.
#[test]
fn a_compressor_closes_over_its_attack_and_opens_over_its_release() {
    // Quiet for a second, loud for a second, quiet again.
    let (quiet, loud) = (0.01, 0.5);
    let steps: Vec<f32> = (0..SECONDS * R)
        .flat_map(|at| {
            let level = if (R..2 * R).contains(&at) {
                loud
            } else {
                quiet
            };
            [level as f32; 2]
        })
        .collect();
    let gains = |attack: f64, release: f64| -> Vec<f64> {
        let fx = format!(
            "audio.compressor threshold_db=-30 ratio=8 attack_ms={attack} release_ms={release}"
        );
        mixed_from(&with(&fx), &steps, &[])
            .as_chunks::<2>()
            .0
            .iter()
            .zip(steps.as_chunks::<2>().0)
            .map(|(made, was)| decibels(f64::from(made[0]) / f64::from(was[0])))
            .collect()
    };
    let (fast, slow) = (gains(5.0, 50.0), gains(50.0, 500.0));
    let settled = (-30.0 - decibels(loud)) * (1.0 - 1.0 / 8.0);
    for (name, gains) in [("fast", &fast), ("slow", &slow)] {
        assert!(gains[..R].iter().all(|gain| gain.abs() < 1e-4), "{name}");
        // Falling while the sound is loud, to where the static curve says.
        for pair in gains[R..2 * R].windows(2) {
            assert!(pair[1] <= pair[0] + 1e-4, "{name}: {pair:?}");
        }
        assert!((gains[2 * R - 1] - settled).abs() < 1e-3, "{name}");
        // Rising once it is quiet, back to nought.
        for pair in gains[2 * R..3 * R].windows(2) {
            assert!(pair[1] >= pair[0] - 1e-4, "{name}: {pair:?}");
        }
        assert!(gains[3 * R - 1].abs() < 1e-3, "{name}");
    }
    // A millisecond into the loud and twenty into the quiet, the shorter time has moved further.
    let (closing, opening) = (R + R / 1000, 2 * R + R / 50);
    assert!(
        fast[closing] < slow[closing] - 1.0,
        "{} {}",
        fast[closing],
        slow[closing]
    );
    assert!(
        fast[opening] > slow[opening] + 1.0,
        "{} {}",
        fast[opening],
        slow[opening]
    );
}

/// A gate's static curve: a sound over the knee about its threshold passes as it is; one under
/// the knee is brought down by `2·(ratio − 1)` dB for each dB it is under the threshold (the
/// ratio is of powers); and none is brought down by more than the gate's range, a little over
/// 24 dB. Through the knee the gain falls from the one to the other without a step.
#[test]
fn a_gate_follows_its_static_curve_down_to_its_range() {
    let (threshold, ratio) = (-24.0f64, 3.0f64);
    let fx = format!("audio.gate threshold_db={threshold} ratio={ratio} attack_ms=2 release_ms=60");
    let gain = |level: f64| settled(&fx, amplitude(level));
    for level in [-21.0, -12.0, 0.0] {
        assert!(gain(level).abs() < 1e-4, "{level} dB: {} dB", gain(level));
    }
    let range = decibels(0.061_25);
    for level in [-27.0, -28.0, -29.0, -30.0, -31.0, -40.0, -60.0] {
        let wanted = (2.0 * (ratio - 1.0) * (level - threshold)).max(range);
        assert!(
            (gain(level) - wanted).abs() < 1e-4,
            "{level} dB: {} dB, not {wanted}",
            gain(level)
        );
    }
    let through: Vec<f64> = (0..=20)
        .map(|step| gain(-21.0 - 0.25 * f64::from(step)))
        .collect();
    for pair in through.windows(2) {
        assert!(
            pair[1] <= pair[0] + 1e-4 && pair[0] - pair[1] < 1.5,
            "{through:?}"
        );
    }
}

/// What its effect has no cause to change comes back as it went in, in time: a sound under a
/// limiter's limit, and one a de-esser is set to leave alone.
#[test]
fn a_limiter_under_its_limit_and_a_de_esser_at_nought_change_nothing() {
    let m = music();
    for fx in [
        "audio.limiter limit_db=-0.5 release_ms=60",
        "audio.deesser amount=0",
    ] {
        let made = mixed(&with(fx));
        let worst = off(&made, |n| frame(&m, n as i64));
        assert!(worst < 1e-6, "{fx}: {worst:e}");
    }
}

/// A clip at another speed keeps its pitch, so it is other samples than its media's, but as
/// many as its length says and as loud as the part of the media it plays.
#[test]
fn a_clip_at_another_speed_is_as_long_and_as_loud() {
    let m = music();
    for (speed, seconds) in [(1.5, 2.0), (0.7, 2.5)] {
        let made = mixed(&format!(
            "  track A1 audio\n    clip c1 media=m src=0s at=0s dur={seconds}s speed={speed}\n"
        ));
        let frames = (seconds * f64::from(RATE)) as usize;
        assert_eq!(made.len(), frames * 2, "at {speed}");
        let played = (seconds * speed * f64::from(RATE)) as usize;
        let level = decibels(
            rms(made.iter().map(|s| f64::from(*s)))
                / rms(m[..played * 2].iter().map(|s| f64::from(*s))),
        );
        assert!(level.abs() < 0.5, "at {speed}: {level} dB");
    }
}

/// Denoising gives its sound back in time: what stands over the noise comes out where it went
/// in, not later by the transform it is made with.
#[test]
fn denoising_is_in_time() {
    let m = music();
    let made = mixed(&with("audio.denoise reduction_db=12 noise_db=-40"));
    let apart = |late: usize| {
        rms(made[late * 2..]
            .iter()
            .zip(&m)
            .map(|(made, dry)| f64::from(made - dry)))
            / rms(m[..made.len()].iter().map(|dry| f64::from(*dry)))
    };
    assert!(apart(0) < 0.05, "{}", apart(0));
    // The transform's hop late, it would be another sound.
    assert!(apart(1200) > 0.5, "{}", apart(1200));
}

/// Sequences nested sixteen deep are mixed and one deeper is refused, naming the clip that goes
/// too deep, however the nesting is reached: straight down, or through a sequence the program
/// also holds higher up. A clip that is not heard is not looked into.
#[test]
fn sequences_nest_sixteen_deep_and_no_deeper() {
    // `n1` holds `n2`, ... `n{depth}` holds media; `top` is the program's tracks.
    let project = |depth: usize, top: &str| {
        let mut text = format!(
            "kerf 1\nproject name=\"nesting\"\n\
             media m path=\"m.wav\" rate=24 dur={SECONDS}s audio=2ch@48000\n\
             sequence s1 rate=24 size=64x36 audio=48000\n{top}"
        );
        for level in 1..=depth {
            let source = if level == depth {
                "media=m".to_owned()
            } else {
                format!("seq=n{}", level + 1)
            };
            text.push_str(&format!(
                "sequence n{level} rate=24 size=64x36 audio=48000\n  track B1 audio\n    clip c{level} {source} src=0s at=0s dur=1s\n"
            ));
        }
        kerf_lang::parse_document(&text, Catalog::builtin())
            .unwrap_or_else(|errors| panic!("{errors:?}"))
            .project
    };
    let holding = |sequence: &str| {
        format!("  track A1 audio\n    clip t1 seq={sequence} src=0s at=0s dur=1s\n")
    };
    // `n8` is planned first where it is shallow, then reached again eight deeper.
    let twice = format!(
        "{}  track A2 audio\n    clip t2 seq=n1 src=0s at=0s dur=1s\n",
        holding("n8")
    );
    for top in [holding("n1"), twice] {
        for depth in 13..=17 {
            let planned = Program::new(&project(depth, &top), Catalog::builtin(), None);
            if depth <= 16 {
                assert!(planned.is_ok(), "{depth} deep: {:?}", planned.err());
            } else {
                assert_eq!(
                    planned.err(),
                    Some(kerf_audio::PlanError::Unsupported {
                        entity: "c16".into(),
                        what: "sequences nested this deep".into(),
                    }),
                    "{depth} deep"
                );
            }
        }
    }
    // Played from past the end of what it holds (which a document cannot say, but a model
    // edited can hold): not heard at all.
    let mut unheard = project(20, &holding("n1"));
    if let kerf_model::Content::Sequence { source_in, .. } =
        &mut unheard.sequences[0].tracks[0].clips[0].content
    {
        *source_in = kerf_model::Time::from_seconds(2.0).expect("a time");
    }
    assert!(Program::new(&unheard, Catalog::builtin(), None).is_ok());
}

/// Three seconds of a tone peaking at `level`, for the times where `on` is so.
fn tone(hertz: f64, level: f64, on: impl Fn(f64) -> bool) -> Vec<f32> {
    (0..SECONDS * R)
        .flat_map(|at| {
            let t = at as f64 / R as f64;
            let value = if on(t) { (TAU * hertz * t).sin() } else { 0.0 };
            [(level * value) as f32; 2]
        })
        .collect()
}

/// The size of partial `hertz` of the left channel over the last second, which holds whole turns
/// of any whole number of hertz.
fn partial(made: &[f32], hertz: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for n in 2 * R..3 * R {
        let (sin, cos) = (TAU * hertz * n as f64 / R as f64).sin_cos();
        re += frame(made, n as i64)[0] * cos;
        im += frame(made, n as i64)[0] * sin;
    }
    2.0 * re.hypot(im) / R as f64
}

/// What the harmonics of `hertz` add up to, against it.
fn distortion(made: &[f32], hertz: f64) -> f64 {
    let harmonics = (2..10).map(|k| partial(made, hertz * f64::from(k)).powi(2));
    harmonics.sum::<f64>().sqrt() / partial(made, hertz)
}

/// Decibels the effect `fx` lifts a tone of `hertz` by.
fn lift(fx: &str, hertz: f64) -> f64 {
    let made = mixed_from(&with(fx), &tone(hertz, 0.05, |_| true), &hiss());
    decibels(partial(&made, hertz) / 0.05)
}

/// The passive equalizer is flat at nought, reaches what each control asks for where it asks,
/// and lets the low boost and cut overlap into a lift with a dip above it.
#[test]
fn a_passive_eq_gives_what_is_asked_and_its_lows_interact() {
    let near = |fx: &str, hertz: f64, wanted: f64, within: f64| {
        let got = lift(&format!("audio.passive_eq {fx}"), hertz);
        assert!((got - wanted).abs() < within, "{fx} at {hertz}: {got}");
    };
    for hertz in [20.0, 100.0, 1_000.0, 8_000.0, 20_000.0] {
        near("", hertz, 0.0, 0.1);
    }
    near("low_hz=200 low_boost_db=12", 4.0, 12.0, 0.2);
    near("low_hz=200 low_cut_db=12", 4.0, -12.0, 0.2);
    near("low_hz=60 low_boost_db=12", 3_000.0, 0.0, 0.3);
    for hertz in [3_000.0, 8_000.0, 16_000.0] {
        near(
            &format!("high_hz={hertz} high_boost_db=10 width=0"),
            hertz,
            10.0,
            0.2,
        );
    }
    near("high_cut_db=10 high_cut_hz=5000", 23_900.0, -10.0, 0.5);
    let named = lift("audio.passive_eq low_hz=60 low_boost_db=12", 60.0);
    assert!((8.0..12.0).contains(&named), "{named}");
    let both = "audio.passive_eq low_hz=60 low_boost_db=12 low_cut_db=10";
    let curve = [20.0, 30.0, 60.0, 120.0, 250.0, 500.0, 1_000.0, 3_000.0].map(|f| lift(both, f));
    println!("named {named}, both: {curve:.1?}");
    assert!(curve[0] > 2.0 && curve[4] < -1.0, "{curve:?}");
}

/// Both hardware models settle on the static curve the clean one has over its knee.
#[test]
fn the_hardware_compressors_settle_on_their_ratio() {
    for (model, within) in [("opto", 0.3), ("fet", 0.6)] {
        for (ratio, over) in [(3.0, 12.0), (4.0, 20.0), (12.0, 10.0)] {
            let level = -30.0 + over;
            let peak = SQRT_2 * amplitude(level);
            let made = mixed_from(
                &with(&format!(
                    "audio.compressor model={model} threshold_db=-30 ratio={ratio} \
                     attack_ms=0.1 release_ms=1000"
                )),
                &tone(1_000.0, peak, |_| true),
                &hiss(),
            );
            let reduced = -decibels(partial(&made, 1_000.0) / peak);
            let wanted = over * (1.0 - 1.0 / ratio);
            println!("{model} {ratio}:1 {over} over: {reduced} for {wanted}");
            assert!((reduced - wanted).abs() < within, "{model}: {reduced}");
        }
    }
}

/// Seconds from 1.5 s, where a loud tone held for `held` seconds ends in one under the threshold,
/// until the reduction in decibels is down to `left` of what it was.
fn recovery(fx: &str, held: f64, left: f64) -> f64 {
    let loud = amplitude(-10.0);
    let quiet = amplitude(-40.0);
    let sound: Vec<f32> = tone(2_000.0, 1.0, |_| true)
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let t = (i / 2) as f64 / R as f64;
            let on = (1.5 - held..1.5).contains(&t);
            x * if on { loud } else { quiet } as f32
        })
        .collect();
    let made = mixed_from(&with(fx), &sound, &hiss());
    // Over one turn of the tone at a time.
    let reduction = |from: usize| {
        let level = |signal: &[f32]| rms((from..from + 24).map(|n| frame(signal, n as i64)[0]));
        -decibels(level(&made) / level(&sound))
    };
    let start = 3 * R / 2;
    let full = reduction(start - 24);
    let at = (start..3 * R - 24).step_by(24);
    let done = at.clone().find(|n| reduction(*n) < full * left);
    (done.unwrap_or(3 * R) - start) as f64 / R as f64
}

/// The opto cell lets half go in about 60 ms, and the rest slowly, and slower for having been
/// held longer: what is published of the LA-2A (0.06 s, then 0.5 to 5 s).
#[test]
fn an_opto_lets_go_in_two_stages_and_remembers() {
    let fx = "audio.compressor model=opto threshold_db=-28 ratio=3";
    let half = recovery(fx, 1.4, 0.5);
    let (brief, long) = (recovery(fx, 0.05, 0.1), recovery(fx, 1.4, 0.1));
    println!("half {half}, nine tenths {brief} after 50 ms, {long} after 1.4 s");
    assert!((0.04..0.08).contains(&half), "{half}");
    assert!(brief < 0.25 && long > 0.5, "{brief} {long}");
}

/// At its fastest the FET holds a burst down from its first turn, to within a decibel of where it
/// settles, and lets more of it through when slower. It bends the tone by less than the 0.5% the 1176 is specified to.
#[test]
fn a_fet_catches_the_first_peak() {
    let peak = |fx: &str| {
        let made = mixed_from(&with(fx), &tone(1_000.0, 0.8, |t| t > 1.0), &hiss());
        (R..R + 48).fold(0.0, |most: f64, n| {
            most.max(frame(&made, n as i64)[0].abs())
        })
    };
    let fet = "audio.compressor model=fet threshold_db=-20 ratio=12 release_ms=1100";
    let fast = peak(&format!("{fet} attack_ms=0.02"));
    let slow = peak(&format!("{fet} attack_ms=0.8"));
    let clean = peak("audio.compressor threshold_db=-20 ratio=12 attack_ms=0.5");
    println!("fast {fast}, slow {slow}, clean {clean}");
    assert!(
        fast < 0.25 && fast < slow && slow < clean,
        "{fast} {slow} {clean}"
    );

    let made = mixed_from(
        &with(&format!("{fet} attack_ms=0.2")),
        &tone(1_000.0, 0.8, |_| true),
        &hiss(),
    );
    let bent = distortion(&made, 1_000.0);
    println!("bent {bent}");
    assert!((1e-4..5e-3).contains(&bent), "{bent}");
}

/// The transformer bends as Jensen's data sheet has the JT-115K-E: 0.065% at 20 Hz, 17.5 dB
/// under the level that makes 1%, and next to nothing (0.001%) at 1 kHz.
#[test]
fn a_transformer_bends_the_lows_as_its_data_sheet_says() {
    let bent = |hertz: f64, db: f64, drive: f64| {
        let made = mixed_from(
            &with(&format!("audio.analog_fx kind=transformer drive={drive}")),
            &tone(hertz, amplitude(db), |_| true),
            &hiss(),
        );
        100.0 * distortion(&made, hertz)
    };
    let (small, large, high) = (
        bent(20.0, -17.5, 1.0),
        bent(20.0, 0.0, 1.0),
        bent(1_000.0, -17.5, 1.0),
    );
    println!(
        "20 Hz {small}% {large}%, 1 kHz {high}%, driven {}%",
        bent(40.0, 0.0, 6.0)
    );
    assert!((0.055..0.075).contains(&small), "{small}");
    assert!((0.85..1.15).contains(&large), "{large}");
    assert!(high < 0.001, "{high}");
}
