//! A `render` step has Gauge draw a sequence of the project, which is how a guide blocked
//! with Gauge's own clips reaches the steps after it.

use crate::models::none;
#[cfg(unix)]
use crate::models::{answers_with_its_guide, models};
use gauge_engine::recipe;
use gauge_engine::CancellationToken;
use gauge_lang::parse_document;
use gauge_model::Catalog;

#[test]
fn a_render_step_draws_a_sequence_of_the_project_as_a_take() {
    let folder = tempfile::tempdir().expect("a folder");
    let directory = folder.path();
    let project = parse_document(
        "gauge 1\nproject name=\"shots\"\n\
         media m1 path=\"shots/block.mp4\" rate=24 dur=1s video=160x90\n\
         \x20 render s2 {out}\n\
         sequence s1 rate=24 size=160x90 audio=48000\n\
         \x20 world seconds=0.5\n\
         sequence s2 rate=24 size=160x90 audio=48000\n\
         \x20 world seconds=0.5\n\
         \x20   output\n\
         \x20     overlay g1 kind=solid start=0 dur=352800000 rect=0,0,1,1 style=\"{\\\"color\\\":\\\"#406080\\\"}\"\n",
        Catalog::builtin(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"))
    .project;
    let models = none();
    let plan = recipe::plan(&project, directory, "m1", &models).expect("a plan");
    assert_eq!(
        plan.steps,
        [format!(
            "Gauge renders sequence s2 to {}",
            directory
                .join("shots/block.takes/.making-001.mp4")
                .display()
        )]
    );
    let mut said = Vec::new();
    let made = recipe::make(
        &project,
        directory,
        &plan,
        &models,
        &CancellationToken::new(),
        |line| said.push(line.to_owned()),
    )
    .expect("a take");
    assert_eq!(made.stored, "shots/block.takes/001.mp4");
    let take = directory.join(&made.stored);
    let info = gauge_engine::info(&take.to_string_lossy()).expect("a file that reads as media");
    assert_eq!((info.width, info.height), (Some(160), Some(90)));
    let seconds = info.duration.expect("a length");
    assert!((seconds - 0.5).abs() < 0.1, "{seconds}");
    assert!(
        said.iter().any(|line| line.starts_with("rendering s2:")),
        "{said:?}"
    );
}

/// The steps of a shot from a guide, held by the document under the media they make: Gauge
/// draws the guide from a sequence, as its depth and at the size and rate the step names,
/// and the model is handed the file. Nothing beside the project says how the shot is made.
#[cfg(unix)]
#[test]
fn a_guide_is_drawn_from_a_sequence_and_handed_to_a_model_by_steps_in_the_document() {
    let folder = tempfile::tempdir().expect("a folder");
    let directory = folder.path();
    // A model that answers with its guide: what it was handed is the take.
    let models = models(&[("shot", None)], answers_with_its_guide);
    let document = "gauge 1\nproject name=\"shots\"\n\
         media depth path=\"shots/depth.mp4\" rate=12 dur=6f video=160x90\n\
         \x20 render s2 {guide.mp4} pass=depth size=160x90 rate=12\n\
         \x20 generate model=shot prompt=\"a red car on a wet street\" guide={guide.mp4} seed=7\n\
         sequence s1 rate=24 size=320x180 audio=48000\n\
         \x20 world seconds=0.5\n\
         sequence s2 rate=24 size=320x180 audio=48000\n\
         \x20 world frame=legacy_y_down seconds=0.5\n\
         \x20   physics gravity=0,0,0 substeps=1\n\
         \x20     visual_mesh road pos=0,0.75,4 q=0.743145,-0.669131,0,0 scale=16,16,0.02 color=0.251,0.267,0.282 graph=\"{\\\"nodes\\\":[{\\\"id\\\":\\\"b\\\",\\\"op\\\":\\\"seed_box\\\",\\\"size\\\":[1,1,1],\\\"divs\\\":[1,1,1]}],\\\"output\\\":\\\"b\\\"}\"\n\
         \x20     sensor cam kind=camera pos=0,0,0 fov=40\n\
         \x20   output\n\
         \x20     cut c1 observer=cam out=0 dur=352800000 world=0\n";
    let project = parse_document(document, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
    let plan = recipe::plan(&project, directory, "depth", &models).expect("a plan");
    assert_eq!(plan.steps.len(), 2);
    assert_eq!(
        plan.steps[0],
        format!(
            "Gauge renders the depth of sequence s2 at 160x90, 12 frames a second to {}",
            directory
                .join("shots/depth.takes/001.work/guide.mp4")
                .display()
        )
    );
    assert!(plan.notes.is_empty(), "{:?}", plan.notes);
    let mut said = Vec::new();
    let made = recipe::make(
        &project,
        directory,
        &plan,
        &models,
        &CancellationToken::new(),
        |line| {
            said.push(line.to_owned());
        },
    )
    .expect("a take");
    assert_eq!(made.stored, "shots/depth.takes/001.mp4");
    assert!(
        said.iter().any(|line| line.starts_with("rendering s2:")),
        "{said:?}"
    );
    // The take is the guide, as the step said it is drawn: half a second at 12 a second.
    for file in [
        "shots/depth.takes/001.mp4",
        "shots/depth.takes/001.work/guide.mp4",
    ] {
        let info = gauge_engine::info(&directory.join(file).to_string_lossy()).expect("media");
        assert_eq!((info.width, info.height), (Some(160), Some(90)), "{file}");
        assert!((info.fps.expect("a rate") - 12.0).abs() < 0.01, "{file}");
        assert!(
            (info.duration.expect("a length") - 0.5).abs() < 0.1,
            "{file}"
        );
    }
    // Once the media is the take, it is made; the scene its guide is drawn from changing
    // asks for it again, and says which sequence.
    let taken = |document: &str| {
        parse_document(
            &document.replace(
                "path=\"shots/depth.mp4\"",
                "path=\"shots/depth.takes/001.mp4\"",
            ),
            Catalog::builtin(),
        )
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
    };
    let wants = |project: &gauge_model::Project| {
        recipe::unmade(
            project,
            directory,
            project.media("depth").expect("the media"),
        )
        .map(|unmade| unmade.reason())
    };
    assert_eq!(wants(&taken(document)), None);
    assert_eq!(
        wants(&taken(&document.replace("pos=0,0.75,4", "pos=0,0.75,3"))),
        Some("sequence s2 changed after its file was made".to_owned())
    );
}

#[cfg(unix)]
#[test]
fn clay_pass_and_frame_anchored_first_and_ref_extract_exact_frames() {
    use std::cell::RefCell;

    let folder = tempfile::tempdir().expect("tempdir");
    let directory = folder.path();

    // 1. Render a 12-frame 3-color source video `src.mp4`:
    //    frames 0..4 RED, frames 4..8 GREEN, frames 8..12 BLUE.
    //    At 12 fps: 4f = 235_200_000, 8f = 470_400_000, 12f = 705_600_000.
    let src_doc = "gauge 1\nproject name=\"src\"\n\
         media m_src path=\"src.mp4\" rate=12 dur=12f video=160x90\n\
         \x20 render s_src {out}\n\
         sequence s_src rate=12 size=160x90 audio=48000\n\
         \x20 world seconds=1\n\
         \x20   output\n\
         \x20     overlay c0 kind=solid start=0 dur=235200000 rect=0,0,1,1 style=\"{\\\"color\\\":\\\"#e02020\\\"}\"\n\
         \x20     overlay c1 kind=solid start=235200000 dur=235200000 rect=0,0,1,1 style=\"{\\\"color\\\":\\\"#20c020\\\"}\"\n\
         \x20     overlay c2 kind=solid start=470400000 dur=235200000 rect=0,0,1,1 style=\"{\\\"color\\\":\\\"#2040e0\\\"}\"\n";
    let src_proj = parse_document(src_doc, Catalog::builtin()).unwrap().project;
    let src_plan = recipe::plan(&src_proj, directory, "m_src", &none()).unwrap();
    let src_made = recipe::make(
        &src_proj,
        directory,
        &src_plan,
        &none(),
        &CancellationToken::new(),
        |_| {},
    )
    .unwrap();
    std::fs::copy(directory.join(&src_made.stored), directory.join("src.mp4")).unwrap();

    // Helper: read center RGB pixel of an extracted still image via ffmpeg raw rgb24.
    let center_rgb = |path: &std::path::Path| -> [u8; 3] {
        let mut cmd =
            std::process::Command::new(gauge_engine::process::ffmpeg::resolve_ffmpeg_bin());
        cmd.args([
            "-v",
            "error",
            "-i",
            &path.to_string_lossy(),
            "-vf",
            "scale=8:8",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]);
        let out = gauge_sidecar::output(&mut cmd).expect("ffmpeg read still");
        assert!(
            out.status.success(),
            "{:?}",
            String::from_utf8_lossy(&out.stderr)
        );
        let idx = (4 * 8 + 4) * 3;
        [out.stdout[idx], out.stdout[idx + 1], out.stdout[idx + 2]]
    };

    // 2. Recipe with `pass=clay`, `first=src.mp4@0f` (Frame 0 -> RED), `ref=src.mp4@6f` (Frame 6 -> GREEN).
    let captured_anchored: RefCell<Option<(String, String)>> = RefCell::new(None);
    let gen_anchored = models(&[("shot", None)], |g| {
        let first = g.request.first.clone().expect("first extracted");
        let r0 = g
            .request
            .references
            .first()
            .cloned()
            .expect("ref extracted");
        *captured_anchored.borrow_mut() = Some((first, r0));
        answers_with_its_guide(g)
    });
    let doc_anchored = "gauge 1\nproject name=\"proxy\"\n\
         media shot path=\"shots/clay_shot.mp4\" rate=12 dur=12f video=160x90\n\
         \x20 render s_proxy {clay.mp4} pass=clay size=160x90 rate=12\n\
         \x20 generate model=shot prompt=\"clay test\" guide={clay.mp4} first=src.mp4@0f ref=src.mp4@6f seed=1\n\
         sequence s_proxy rate=12 size=160x90 audio=48000\n\
         \x20 world frame=legacy_y_down seconds=1\n\
         \x20   physics gravity=0,0,0 substeps=1\n\
         \x20     visual_mesh cube pos=0,0,2 scale=0.6,0.6,0.6 color=0.8,0.8,0.8 graph=\"{\\\"nodes\\\":[{\\\"id\\\":\\\"b\\\",\\\"op\\\":\\\"seed_box\\\",\\\"size\\\":[1,1,1],\\\"divs\\\":[1,1,1]}],\\\"output\\\":\\\"b\\\"}\"\n\
         \x20     sensor cam kind=camera pos=0,0,0 fov=40\n\
         \x20   output\n\
         \x20     cut c1 observer=cam out=0 dur=705600000 world=0\n";
    let proj_anchored = parse_document(doc_anchored, Catalog::builtin())
        .unwrap()
        .project;
    let plan_anchored = recipe::plan(&proj_anchored, directory, "shot", &gen_anchored).unwrap();
    assert!(
        plan_anchored.steps[0].contains("clay"),
        "expected clay pass in plan: {:?}",
        plan_anchored.steps
    );
    let made = recipe::make(
        &proj_anchored,
        directory,
        &plan_anchored,
        &gen_anchored,
        &CancellationToken::new(),
        |_| {},
    )
    .unwrap();
    let info = gauge_engine::info(&directory.join(&made.stored).to_string_lossy()).unwrap();
    assert_eq!((info.width, info.height), (Some(160), Some(90)));

    let (first_path, ref_path) = captured_anchored.into_inner().expect("captured");
    let first_rgb = center_rgb(std::path::Path::new(&first_path));
    let ref_rgb = center_rgb(std::path::Path::new(&ref_path));
    assert!(
        first_rgb[0] > 180 && first_rgb[1] < 60 && first_rgb[2] < 60,
        "first=src.mp4@0f must extract Frame 0 (RED), got {first_rgb:?}"
    );
    assert!(
        ref_rgb[1] > 140 && ref_rgb[0] < 70 && ref_rgb[2] < 70,
        "ref=src.mp4@6f must extract Frame 6 (GREEN), got {ref_rgb:?}"
    );

    // 3. Backwards compatibility: `first=src.mp4` without anchor extracts last frame (BLUE).
    let captured_last: RefCell<Option<String>> = RefCell::new(None);
    let gen_last = models(&[("shot", None)], |g| {
        *captured_last.borrow_mut() = g.request.first.clone();
        answers_with_its_guide(g)
    });
    let doc_last = doc_anchored.replace("first=src.mp4@0f ref=src.mp4@6f", "first=src.mp4");
    let proj_last = parse_document(&doc_last, Catalog::builtin())
        .unwrap()
        .project;
    let plan_last = recipe::plan(&proj_last, directory, "shot", &gen_last).unwrap();
    recipe::make(
        &proj_last,
        directory,
        &plan_last,
        &gen_last,
        &CancellationToken::new(),
        |_| {},
    )
    .unwrap();
    let last_path = captured_last.into_inner().expect("captured last");
    let last_rgb = center_rgb(std::path::Path::new(&last_path));
    assert!(
        last_rgb[2] > 180 && last_rgb[0] < 60 && last_rgb[1] < 90,
        "unanchored first=src.mp4 must keep extracting last frame (BLUE), got {last_rgb:?}"
    );
}
