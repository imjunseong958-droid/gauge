//! What a kept frame depends on: the same picture under the same number, whichever document or
//! compositor asks, and another number whenever the picture could differ.

use gauge_compose::{ComposeOptions, Compositor};
use gauge_lang::parse_document;
use gauge_model::{Catalog, Rate};
use std::path::Path;
use std::process::Command;

const HALF_SEC: i64 = 352_800_000;
const ONE_SEC: i64 = 705_600_000;

#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
fn footage(dir: &Path) -> String {
    let path = dir.join("footage.mp4");
    let ffmpeg = std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_owned());
    let output = Command::new(ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi"])
        .args(["-i", "testsrc2=s=160x90:r=24:d=2"])
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        .arg(&path)
        .output()
        .expect("ffmpeg runs");
    assert!(output.status.success());
    path.display().to_string()
}

struct Media {
    _dir: tempfile::TempDir,
    path: String,
}

impl Media {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("a folder");
        let path = footage(dir.path());
        Self { _dir: dir, path }
    }

    fn compositor(&self, world_body: &str, keep: bool) -> Compositor {
        let document = format!(
            "gauge 1\nproject name=\"t\"\nmedia m path=\"{}\" rate=24 dur=48f video=160x90\nsequence s1 rate=24 size=160x90 audio=48000\n{world_body}",
            self.path
        );
        let project = parse_document(&document, Catalog::builtin())
            .unwrap_or_else(|errors| panic!("{errors:?}"))
            .project;
        Compositor::new(
            &project,
            Catalog::builtin(),
            &ComposeOptions {
                keep_frames: keep,
                ..ComposeOptions::default()
            },
        )
        .expect("composes")
    }

    fn key(&self, body: &str, frame: i64) -> Option<u64> {
        self.compositor(body, false)
            .frame_key(Rate::FPS_24.time_of(frame), 1.0)
    }
}

fn base_world(extra_output: &str) -> String {
    format!(
        concat!(
            "  world seconds=1.0\n",
            "    physics gravity=0,0,0\n",
            "      sensor cam kind=camera pos=0,0,3 fov=50\n",
            "      media_source bg kind=backdrop_plate media=m start=0 dur={ONE_SEC}\n",
            "    output\n",
            "      cut c0 observer=cam out=0 dur={ONE_SEC} world=0\n",
            "{extra_output}",
        ),
        ONE_SEC = ONE_SEC,
        extra_output = extra_output,
    )
}

#[test]
fn an_edit_leaves_the_frames_it_does_not_touch() {
    let media = Media::new();
    let plain = base_world("");
    let edited = base_world(&format!(
        "      optical_op g2 kind=grade.basic start={HALF_SEC} dur={HALF_SEC} params=\"{{\\\"p0\\\":0.4}}\"\n"
    ));
    // Frame 3 is before HALF_SEC (untouched); frame 15 is inside g2.
    assert_eq!(media.key(&plain, 3), media.key(&edited, 3));
    assert_ne!(media.key(&plain, 15), media.key(&edited, 15));
    assert!(media.key(&plain, 3).is_some());
}

#[test]
fn what_changes_the_picture_changes_the_number() {
    let media = Media::new();
    let plain = base_world("");
    let base = media.key(&plain, 6);
    for changed in [
        base_world(&format!(
            "      optical_op g kind=grade.basic start=0 dur={ONE_SEC} params=\"{{\\\"p0\\\":0.4}}\"\n"
        )),
        base_world(&format!(
            "      optical_op b kind=kernel.fx op=blur start=0 dur={ONE_SEC} params=\"{{\\\"p0\\\":4.0}}\"\n"
        )),
        base_world(&format!(
            "      overlay o kind=solid start=0 dur={HALF_SEC} opacity=0.5 style=\"{{\\\"color\\\":\\\"#ff0000\\\"}}\"\n"
        )),
        format!(
            concat!(
                "  world seconds=1.0\n",
                "    physics gravity=0,0,0\n",
                "      sensor cam kind=camera pos=0,0,3 fov=50\n",
                "      media_source bg kind=backdrop_plate media=m start=0 source_in=58800000 dur={ONE_SEC}\n",
                "    output\n",
                "      cut c0 observer=cam out=0 dur={ONE_SEC} world=0\n",
            ),
            ONE_SEC = ONE_SEC,
        ),
    ] {
        assert_ne!(base, media.key(&changed, 6), "{changed}");
    }
    // An overlay active only in the first half does not affect frame 20.
    let over = base_world(&format!(
        "      overlay t1 kind=solid start=0 dur={HALF_SEC} style=\"{{\\\"color\\\":\\\"#ff0000\\\"}}\"\n"
    ));
    assert_ne!(base, media.key(&over, 6));
    assert_eq!(media.key(&plain, 20), media.key(&over, 20));
    // Another scale is another picture.
    let compositor = media.compositor(&plain, false);
    let at = Rate::FPS_24.time_of(6);
    assert_ne!(compositor.frame_key(at, 1.0), compositor.frame_key(at, 0.5));
}

#[test]
fn a_kept_frame_comes_back_to_a_new_compositor() {
    let media = Media::new();
    let body = base_world(&format!(
        "      optical_op g kind=grade.basic start=0 dur={ONE_SEC} params=\"{{\\\"p0\\\":0.15}}\"\n"
    ));
    let at = Rate::FPS_24.time_of(9);
    let first = media.compositor(&body, true);
    assert!(!first.is_kept(at, 1.0));
    let drawn = first.frame(at, 1.0);
    let again = media.compositor(&body, true);
    assert!(again.is_kept(at, 1.0));
    assert_eq!(again.frame(at, 1.0), drawn);
    let passing = media.compositor(
        &base_world(&format!(
            "      optical_op g kind=grade.basic start=0 dur={ONE_SEC} params=\"{{\\\"p0\\\":0.33}}\"\n"
        )),
        false,
    );
    passing.frame(at, 1.0);
    assert!(!passing.is_kept(at, 1.0));
}

#[test]
fn compositors_of_one_plan_draw_what_the_document_draws() {
    let media = Media::new();
    let text = format!(
        concat!(
            "gauge 1\nproject name=\"t\"\n",
            "media m path=\"{path}\" rate=24 dur=48f video=160x90\n",
            "sequence s1 rate=24 size=160x90 audio=48000\n",
            "  world seconds=1.0\n",
            "    physics gravity=0,0,0\n",
            "      sensor cam kind=camera pos=0,0,3 fov=50\n",
            "      media_source bg kind=backdrop_plate media=m start=0 dur={ONE_SEC}\n",
            "      visual_mesh b pos=0,0,0 color=0.8,0.4,0.2 graph=\"{{\\\"nodes\\\":[{{\\\"id\\\":\\\"b\\\",\\\"op\\\":\\\"seed_box\\\",\\\"size\\\":[0.8,0.8,0.8],\\\"divs\\\":[1,1,1]}}],\\\"output\\\":\\\"b\\\"}}\"\n",
            "      light key kind=directional pos=1,1,1 intensity=1.4\n",
            "    output\n",
            "      cut c0 observer=cam out=0 dur={ONE_SEC} world=0\n",
            "sequence inner rate=24 size=160x90 audio=48000\n",
        ),
        path = media.path,
        ONE_SEC = ONE_SEC,
    );
    let project = parse_document(&text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    let catalog = Catalog::builtin();
    let plan = gauge_compose::CompiledWorldsheet::compile(&project, catalog, None).expect("plans");
    let depth = ComposeOptions {
        pass: gauge_compose::Pass::Depth,
        ..ComposeOptions::default()
    };
    for options in [ComposeOptions::default(), depth] {
        let alone = Compositor::new(&project, catalog, &options).expect("composes");
        let first = Compositor::from_worldsheet(&plan, &options).expect("composes");
        let times: Vec<_> = (0..24)
            .step_by(5)
            .map(|n| Rate::FPS_24.time_of(n))
            .collect();
        for &at in &times {
            first.frame(at, 1.0);
        }
        let second = Compositor::from_worldsheet(&plan, &options).expect("composes");
        let passes =
            Compositor::passes_of(&plan, std::slice::from_ref(&options)).expect("composes");
        for at in times {
            let drawn = alone.frame(at, 1.0);
            let key = alone.frame_key(at, 1.0);
            assert!(options.pass != gauge_compose::Pass::Picture || key.is_some());
            for of_plan in [&first, &second, &passes[0]] {
                assert_eq!(of_plan.frame_key(at, 1.0), key, "{at:?}");
                assert_eq!(of_plan.frame(at, 1.0), drawn, "{at:?}");
            }
        }
    }
    let other = ComposeOptions {
        sequence: Some("inner".to_owned()),
        ..ComposeOptions::default()
    };
    assert!(Compositor::from_worldsheet(&plan, &other).is_err());
    assert_eq!(**plan.project(), project);
}
