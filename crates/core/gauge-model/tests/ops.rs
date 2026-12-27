use gauge_model::making::Step;
use gauge_model::world::{
    MediaSourceDecl, MediaSourceKind, ObserverCut, OutputEdit, OutputKernelOp, OutputOverlay,
    OverlayKind, OverlayStage,
};
use gauge_model::{
    apply, validate, AudioInfo, Catalog, ColorSpace, Id, Media, Op, Project, Rate, Report,
    Sequence, SequenceChange, Synced, Time, TimeWarp, VideoInfo, WarpInterp, WarpKnot, World,
};

fn f(n: i64) -> Time {
    Rate::FPS_24.time_of(n)
}

fn id(text: &str) -> Id {
    Id::new(text).unwrap()
}

fn media_item(name: &str, path: &str, frames: i64, video: bool, audio: bool) -> Media {
    Media {
        id: id(name),
        path: path.into(),
        rate: Rate::FPS_24,
        drop_frame: false,
        start: Time::ZERO,
        duration: f(frames),
        video: video.then_some(VideoInfo {
            width: 1920,
            height: 1080,
            alpha: false,
            bits: 8,
            color: ColorSpace::Rec709,
        }),
        audio: audio.then_some(AudioInfo {
            channels: 2,
            sample_rate: 48_000,
        }),
        reel: None,
        recipe: None,
        steps: Vec::new(),
        sync: None,
    }
}

fn empty_sequence(name: &str) -> Sequence {
    Sequence {
        id: id(name),
        name: "Main".into(),
        rate: Rate::FPS_24,
        drop_frame: false,
        width: 1920,
        height: 1080,
        sample_rate: 48_000,
        color: ColorSpace::Rec709,
        start: Rate::FPS_24.time_of(86_400),
        metres: None,
        world: None,
        warp: None,
    }
}

fn plate(id_name: &str, media: &str, start_frames: i64, dur_frames: i64) -> MediaSourceDecl {
    MediaSourceDecl {
        id: id_name.into(),
        media_path: media.into(),
        kind: MediaSourceKind::BackdropPlate,
        start_flicks: f(start_frames).flicks(),
        duration_flicks: Some(f(dur_frames).flicks()),
        ..Default::default()
    }
}

fn base_project() -> Project {
    let mut project = Project::new("CoreOps");
    project
        .media
        .push(media_item("m1", "a.mp4", 240, true, true));
    project
        .media
        .push(media_item("m2", "b.wav", 240, false, true));
    project.sequences.push(empty_sequence("s1"));
    project
}

fn run(project: &Project, ops: Vec<Op>) -> (Project, Report) {
    apply(project, Catalog::builtin(), &ops).expect("ops should succeed")
}

fn rejects(project: &Project, ops: Vec<Op>) -> &'static str {
    let err = apply(project, Catalog::builtin(), &ops).expect_err("ops should fail");
    err.diagnostics[0].code
}

#[test]
fn sequence_add_set_remove_and_rate_timecode_restatement() {
    let project = base_project();
    let (added, _) = run(&project, vec![Op::AddSequence(empty_sequence("s2"))]);
    assert!(added.sequence("s2").is_some());

    // Changing sequence rate restates the start timecode to keep wall-clock digits.
    let (retimed, _) = run(
        &added,
        vec![Op::SetSequence {
            sequence: id("s2"),
            change: SequenceChange {
                rate: Some(Rate::FPS_30),
                size: Some((1280, 720)),
                metres: Some(Some(2.0)),
                ..Default::default()
            },
        }],
    );
    let s2 = retimed.sequence("s2").unwrap();
    assert_eq!(s2.rate, Rate::FPS_30);
    assert_eq!(s2.width, 1280);
    assert_eq!(s2.height, 720);
    assert_eq!(s2.metres_per_frame_height(), 2.0);
    assert_eq!(s2.start, Rate::FPS_30.time_of(108_000));

    // Removing retires the sequence id so it can never be reused.
    let (removed, _) = run(&retimed, vec![Op::RemoveSequence { sequence: id("s2") }]);
    assert!(removed.sequence("s2").is_none());
    assert!(removed.retired.contains(&id("s2")));
    assert_eq!(
        rejects(&removed, vec![Op::AddSequence(empty_sequence("s2"))]),
        "id.retired"
    );
}

#[test]
fn add_sequence_refuses_non_empty_world() {
    let project = base_project();
    let mut seq = empty_sequence("s2");
    seq.world = Some(World::metric_y_up());
    assert_eq!(
        rejects(&project, vec![Op::AddSequence(seq)]),
        "sequence.not_empty"
    );
}

#[test]
fn set_world_and_output_edits_preserve_invariants() {
    let project = base_project();
    let mut world = World::metric_y_up();
    world.seconds = Some(5.0);
    world
        .physics_mut()
        .media_sources
        .push(plate("bg", "m1", 0, 120));

    let (with_world, _) = run(
        &project,
        vec![Op::SetWorld {
            sequence: id("s1"),
            world: Some(world),
        }],
    );
    assert_eq!(with_world.sequences[0].duration(), f(120));

    let cut = ObserverCut {
        id: "cut1".into(),
        observer_id: "cam1".into(),
        out_start_flicks: 0,
        duration_flicks: f(96).flicks(),
        world_start_flicks: 0,
        time_scale: 1.0,
        ..Default::default()
    };
    let overlay = OutputOverlay {
        id: "title1".into(),
        kind: OverlayKind::Title,
        stage: OverlayStage::PostGrade,
        start_flicks: 0,
        duration_flicks: f(48).flicks(),
        text: Some("Opening".into()),
        ..Default::default()
    };
    let grade = OutputKernelOp {
        id: "grade1".into(),
        kind: "color.grade".into(),
        ..Default::default()
    };
    let (edited, _) = run(
        &with_world,
        vec![
            Op::Output {
                sequence: id("s1"),
                edit: OutputEdit::UpsertCut(cut),
            },
            Op::Output {
                sequence: id("s1"),
                edit: OutputEdit::UpsertOverlay(overlay),
            },
            Op::Output {
                sequence: id("s1"),
                edit: OutputEdit::UpsertOpticalOp(grade),
            },
        ],
    );
    let out = edited.sequences[0]
        .world
        .as_ref()
        .unwrap()
        .output
        .as_deref()
        .unwrap();
    assert_eq!(out.cuts.len(), 1);
    assert_eq!(out.overlays.len(), 1);
    assert_eq!(out.optical_ops.len(), 1);
}

#[test]
fn media_relink_replace_remove_and_sync_invariants() {
    let project = base_project();
    let mut world = World::metric_y_up();
    world
        .physics_mut()
        .media_sources
        .push(plate("bg", "m1", 0, 120));
    let (project, _) = run(
        &project,
        vec![
            Op::SetWorld {
                sequence: id("s1"),
                world: Some(world),
            },
            Op::RelinkMedia {
                media: id("m1"),
                path: "renamed.mp4".into(),
            },
            Op::SyncMedia {
                media: id("m2"),
                sync: Some(Synced {
                    with: id("m1"),
                    at: f(12),
                }),
            },
        ],
    );
    assert_eq!(project.media("m1").unwrap().path, "renamed.mp4");
    assert_eq!(project.synced_to("m2"), Some((&id("m1"), f(12))));

    // Sync rings are rejected.
    assert_eq!(
        rejects(
            &project,
            vec![Op::SyncMedia {
                media: id("m1"),
                sync: Some(Synced {
                    with: id("m2"),
                    at: Time::ZERO,
                }),
            }],
        ),
        "sync.ring"
    );

    // Media referenced by Layer-P media_sources cannot be removed.
    assert_eq!(
        rejects(&project, vec![Op::RemoveMedia { media: id("m1") }]),
        "media.in_use"
    );

    // Replacing media with one too short for media_sources is rejected by validation.
    assert_eq!(
        rejects(
            &project,
            vec![Op::ReplaceMedia(media_item(
                "m1",
                "short.mp4",
                60,
                true,
                true
            ))]
        ),
        "media.range"
    );

    // Replacing video media with audio-only is rejected when used by BackdropPlate.
    assert_eq!(
        rejects(
            &project,
            vec![Op::ReplaceMedia(media_item(
                "m1",
                "audio.wav",
                240,
                false,
                true
            ))]
        ),
        "media.stream"
    );

    // Removing unused media retires its id and detaches synced dependents with a note.
    let (cleared, _) = run(
        &project,
        vec![Op::SetWorld {
            sequence: id("s1"),
            world: None,
        }],
    );
    let (removed, report) = run(&cleared, vec![Op::RemoveMedia { media: id("m1") }]);
    assert!(removed.media("m1").is_none());
    assert!(removed.retired.contains(&id("m1")));
    assert!(removed.media("m2").unwrap().sync.is_none());
    assert_eq!(report.notes.len(), 1);
}

#[test]
fn remove_sequence_refuses_sequence_rendered_by_making_step() {
    let project = base_project();
    let step = Step::Render {
        sequence: "s1".into(),
        to: "out".into(),
        size: None,
        rate: None,
        pass: gauge_model::Pass::Picture,
        matte: None,
        only_filmed: false,
        from: None,
        seconds: None,
        policy: None,
    };
    let (with_step, _) = run(
        &project,
        vec![Op::AddStep {
            media: id("m1"),
            index: None,
            step,
        }],
    );
    assert_eq!(
        rejects(&with_step, vec![Op::RemoveSequence { sequence: id("s1") }]),
        "sequence.in_use"
    );
}

#[test]
fn failing_transaction_is_atomic_and_validates_time_warp() {
    let project = base_project();
    let bad_warp = TimeWarp::Piecewise {
        knots: vec![
            WarpKnot {
                obs: f(24),
                world: Time::ZERO,
                interp: WarpInterp::Linear,
            },
            WarpKnot {
                obs: f(12),
                world: f(12),
                interp: WarpInterp::Linear,
            },
        ],
        before_rate: 1.0,
        after_rate: 1.0,
    };
    let err = apply(
        &project,
        Catalog::builtin(),
        &[
            Op::AddSequence(empty_sequence("s2")),
            Op::SetSequence {
                sequence: id("s1"),
                change: SequenceChange {
                    warp: Some(Some(bad_warp)),
                    ..Default::default()
                },
            },
        ],
    )
    .expect_err("non-monotone warp must fail");
    assert_eq!(err.diagnostics[0].code, "warp.invalid");
    assert!(validate(&project, Catalog::builtin()).is_empty());
    assert!(project.sequence("s2").is_none());
}
