//! Sound effects and buses, heard: what each does to the sound a render mixes.

use gauge_engine::process::ffmpeg::resolve_ffmpeg_bin;
use gauge_engine::render::{mix_sound, CacheFolder};
use gauge_engine::CancellationToken;
use gauge_lang::parse_document;
use gauge_model::Catalog;
use std::path::Path;
use std::process::Command;

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn ffmpeg(args: &[&str]) {
    let output = Command::new(resolve_ffmpeg_bin())
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(args)
        .output()
        .expect("ffmpeg runs");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// A sound file from an expression.
fn source(dir: &Path, name: &str, expression: &str, seconds: f64) -> String {
    let path = dir.join(name);
    let path = path.to_str().expect("UTF-8 path").to_owned();
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("aevalsrc={expression}:s=48000:d={seconds}"),
        "-ac",
        "2",
        "-c:a",
        "pcm_f32le",
        &path,
    ]);
    path
}

/// What a sequence with these sound tracks mixes, left channel only.
fn mixed(dir: &Path, media: &[(&str, &str)], body: &str) -> Vec<f32> {
    let lines: String = media
        .iter()
        .map(|(id, path)| format!("media {id} path=\"{path}\" rate=48 dur=192f audio=2ch@48000\n"))
        .collect();
    let project = parse_document(
        &format!(
            "gauge 1\nproject name=\"t\"\n{lines}sequence s1 rate=48 size=64x36 audio=48000\n{body}"
        ),
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    let (out, _) = mix_sound(
        &project,
        Catalog::builtin(),
        None,
        None,
        &CacheFolder::At(dir.join("sections")),
        &CancellationToken::new(),
    )
    .expect("mixes");
    std::fs::read(out.path())
        .expect("the mix")
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect()
}

fn rms(samples: &[f32]) -> f64 {
    (samples.iter().map(|s| f64::from(s * s)).sum::<f64>() / samples.len().max(1) as f64).sqrt()
}

fn seconds(samples: &[f32], from: f64, to: f64) -> &[f32] {
    let at = |t: f64| ((t * 48_000.0) as usize).min(samples.len());
    &samples[at(from)..at(to)]
}

const TONE: &str = "0.5*sin(2*PI*440*t)";
const BED: &str =
    "      media_source c1 kind=audio_bed media=m start=0 source_in=0 dur=2822400000\n";

/// Each Layer-E audio_op against the same Layer-P audio_bed with nothing on it.
fn with_effect(dir: &Path, path: &str, kind: &str, params_json: &str) -> (Vec<f32>, Vec<f32>) {
    let plain = mixed(
        dir,
        &[("m", path)],
        &format!("  world seconds=4\n    physics gravity=0,0,0 substeps=1\n{BED}"),
    );
    let escaped = params_json.replace('"', "\\\"");
    let effected = mixed(
        dir,
        &[("m", path)],
        &format!(
            "  world seconds=4\n    physics gravity=0,0,0 substeps=1\n{BED}    output\n      audio_op fx1 kind={kind} params=\"{escaped}\"\n"
        ),
    );
    (plain, effected)
}

#[test]
fn a_compressor_brings_a_loud_sound_down_and_makeup_brings_it_back() {
    let dir = tempfile::tempdir().expect("a folder");
    let path = source(dir.path(), "tone.wav", TONE, 4.0);
    let (plain, squeezed) = with_effect(
        dir.path(),
        &path,
        "audio.compressor",
        r#"{"threshold_db":-30,"ratio":8,"attack_ms":5}"#,
    );
    let (before, after) = (
        rms(seconds(&plain, 1.0, 3.0)),
        rms(seconds(&squeezed, 1.0, 3.0)),
    );
    assert!(after < before * 0.5, "{before} to {after}");
    let (_, raised) = with_effect(
        dir.path(),
        &path,
        "audio.compressor",
        r#"{"threshold_db":-30,"ratio":8,"attack_ms":5,"makeup_db":12}"#,
    );
    let louder = rms(seconds(&raised, 1.0, 3.0));
    assert!((louder / after - 3.98).abs() < 0.5, "{after} to {louder}");
}

#[test]
fn a_gate_closes_on_what_is_quiet_and_leaves_what_is_loud() {
    let dir = tempfile::tempdir().expect("a folder");
    // Loud for a second, then very quiet.
    let path = source(
        dir.path(),
        "drop.wav",
        "if(lt(t\\,2)\\,0.5\\,0.003)*sin(2*PI*440*t)",
        4.0,
    );
    let (plain, gated) = with_effect(
        dir.path(),
        &path,
        "audio.gate",
        r#"{"threshold_db":-30,"ratio":20,"release_ms":50}"#,
    );
    assert!(rms(seconds(&gated, 0.5, 1.5)) > rms(seconds(&plain, 0.5, 1.5)) * 0.7);
    assert!(rms(seconds(&gated, 3.0, 3.9)) < rms(seconds(&plain, 3.0, 3.9)) * 0.5);
}

#[test]
fn a_delay_repeats_the_sound_when_it_says() {
    let dir = tempfile::tempdir().expect("a folder");
    // A short burst at the start, then nothing.
    let path = source(
        dir.path(),
        "burst.wav",
        "if(lt(t\\,0.05)\\,0.5*sin(2*PI*1000*t)\\,0)",
        4.0,
    );
    let (plain, echoed) = with_effect(
        dir.path(),
        &path,
        "audio.delay",
        r#"{"time_ms":500,"feedback":0.5,"mix":1}"#,
    );
    assert!(rms(seconds(&plain, 0.5, 0.56)) < 1e-4);
    let first = rms(seconds(&echoed, 0.5, 0.56));
    let second = rms(seconds(&echoed, 1.0, 1.06));
    assert!(first > 0.05, "{first}");
    assert!((second / first - 0.5).abs() < 0.1, "{first} then {second}");
    assert!(
        rms(seconds(&echoed, 0.2, 0.45)) < 1e-3,
        "nothing before the echo"
    );
}

#[test]
fn reverb_leaves_a_tail() {
    let dir = tempfile::tempdir().expect("a folder");
    let path = source(
        dir.path(),
        "burst.wav",
        "if(lt(t\\,0.05)\\,0.5*sin(2*PI*1000*t)\\,0)",
        4.0,
    );
    let (plain, wet) = with_effect(
        dir.path(),
        &path,
        "audio.reverb",
        r#"{"size":0.8,"mix":0.8}"#,
    );
    assert!(rms(seconds(&plain, 0.1, 0.3)) < 1e-4);
    assert!(rms(seconds(&wet, 0.1, 0.3)) > 0.01);
}

#[test]
fn denoising_takes_a_steady_noise_down_and_keeps_what_stands_above_it() {
    let dir = tempfile::tempdir().expect("a folder");
    let path = dir.path().join("noisy.wav");
    let path = path.to_str().expect("UTF-8 path");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "anoisesrc=c=white:a=0.05:r=48000:d=4:s=7",
        "-ac",
        "2",
        "-c:a",
        "pcm_f32le",
        path,
    ]);
    let params = r#"{"reduction_db":30,"noise_db":-20}"#;
    let (plain, clean) = with_effect(dir.path(), path, "audio.denoise", params);
    assert!(rms(seconds(&clean, 2.0, 3.5)) < rms(seconds(&plain, 2.0, 3.5)) * 0.6);
    let loud = source(dir.path(), "loud.wav", TONE, 4.0);
    let (plain, kept) = with_effect(dir.path(), &loud, "audio.denoise", params);
    assert!(rms(seconds(&kept, 2.0, 3.5)) > rms(seconds(&plain, 2.0, 3.5)) * 0.8);
}

#[test]
fn a_de_esser_takes_down_highs_and_leaves_lows() {
    let dir = tempfile::tempdir().expect("a folder");
    let high = source(dir.path(), "high.wav", "0.4*sin(2*PI*9000*t)", 4.0);
    let (plain, softer) = with_effect(dir.path(), &high, "audio.deesser", r#"{"amount":1}"#);
    assert!(rms(seconds(&softer, 1.0, 3.0)) < rms(seconds(&plain, 1.0, 3.0)) * 0.9);
    let low = source(dir.path(), "low.wav", "0.4*sin(2*PI*200*t)", 4.0);
    let (plain, same) = with_effect(dir.path(), &low, "audio.deesser", r#"{"amount":1}"#);
    let (a, b) = (
        rms(seconds(&plain, 1.0, 3.0)),
        rms(seconds(&same, 1.0, 3.0)),
    );
    assert!((a - b).abs() < a * 0.1, "{a} {b}");
}

#[test]
fn audio_bed_gain_scales_audio() {
    let dir = tempfile::tempdir().expect("a folder");
    let path = source(dir.path(), "tone.wav", TONE, 4.0);
    let media = [("m", path.as_str())];
    let through = |gain: &str| {
        rms(seconds(
            &mixed(
                dir.path(),
                &media,
                &format!(
                    "  world seconds=4\n    physics gravity=0,0,0 substeps=1\n      media_source c1 kind=audio_bed media=m start=0 source_in=0 dur=2822400000{gain}\n"
                ),
            ),
            1.0,
            3.0,
        ))
    };
    let plain = through("");
    let minus_6 = through(" gain=-6");
    let minus_12 = through(" gain=-12");
    assert!((minus_6 / plain - 0.501).abs() < 0.01, "{plain} {minus_6}");
    assert!(
        (minus_12 / plain - 0.251).abs() < 0.01,
        "{plain} {minus_12}"
    );
}

#[test]
fn master_audio_op_compressor_hears_world_audio() {
    let dir = tempfile::tempdir().expect("a folder");
    let a = source(dir.path(), "a.wav", "0.5*sin(2*PI*300*t)", 4.0);
    let (dry, compressed) = with_effect(
        dir.path(),
        &a,
        "audio.compressor",
        r#"{"threshold_db":-24,"ratio":20,"attack_ms":2,"release_ms":50}"#,
    );
    let (before, after) = (
        rms(seconds(&dry, 1.0, 3.0)),
        rms(seconds(&compressed, 1.0, 3.0)),
    );
    assert!(after < before * 0.7, "{before} against {after}");
}
