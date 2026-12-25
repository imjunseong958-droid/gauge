//! Edit semantics on a small sync scenario: picture on V1, its linked sound
//! on A1, and a music bed on A2.

use gauge_model::time::{format_timecode, parse_timecode};
use gauge_model::{
    apply, validate, AudioInfo, Catalog, Clip, ClipChange, Content, Edge, Id, Media, NewClip, Op,
    Param, Params, Project, Rate, Ratio, Sequence, Time, Track, TrackKind, Value, VideoInfo,
};
use gauge_model::{Align, SequenceChange, TrackChange, TrackRoleChange};

fn f(n: i64) -> Time {
    Rate::FPS_24.time_of(n)
}

fn id(text: &str) -> Id {
    Id::new(text).unwrap()
}

fn media_clip(
    clip: &str,
    media: &str,
    source: i64,
    start: i64,
    frames: i64,
    link: Option<&str>,
) -> Clip {
    let mut clip = Clip::new(
        id(clip),
        Content::Media {
            media: id(media),
            source_in: f(source),
            speed: Ratio::ONE.into(),
        },
        f(start),
        f(frames),
    );
    clip.link = link.map(id);
    clip
}

fn track(name: &str, kind: TrackKind, clips: Vec<Clip>) -> Track {
    let mut track = Track::new(id(name), kind);
    track.clips = clips;
    track
}

/// V1: c1 [0,48) c2 [48,96) · A1: a1, a2 linked to them · A2: music [0,192)
fn scene() -> Project {
    let mut project = Project::new("test");
    project.media.push(Media {
        id: id("m1"),
        path: "camera.mov".into(),
        rate: Rate::FPS_24,
        drop_frame: false,
        start: Time::ZERO,
        duration: f(2400),
        video: Some(VideoInfo {
            width: 1920,
            height: 1080,
            alpha: false,
            ..Default::default()
        }),
        audio: Some(AudioInfo {
            channels: 2,
            sample_rate: 48_000,
        }),
        reel: None,
        recipe: None,
        steps: Vec::new(),
        sync: None,
    });
    project.media.push(Media {
        id: id("m2"),
        path: "music.wav".into(),
        rate: Rate::FPS_24,
        drop_frame: false,
        start: Time::ZERO,
        duration: f(7200),
        video: None,
        audio: Some(AudioInfo {
            channels: 2,
            sample_rate: 48_000,
        }),
        reel: None,
        recipe: None,
        steps: Vec::new(),
        sync: None,
    });
    project.sequences.push(Sequence {
        buses: Vec::new(),
        id: id("s1"),
        name: "Main".into(),
        rate: Rate::FPS_24,
        drop_frame: false,
        width: 1920,
        height: 1080,
        sample_rate: 48_000,
        color: Default::default(),
        start: f(24 * 3600),
        metres: None,
        tracks: vec![
            track(
                "V1",
                TrackKind::Video,
                vec![
                    media_clip("c1", "m1", 0, 0, 48, Some("L1")),
                    media_clip("c2", "m1", 240, 48, 48, Some("L2")),
                ],
            ),
            track(
                "A1",
                TrackKind::Audio,
                vec![
                    media_clip("a1", "m1", 0, 0, 48, Some("L1")),
                    media_clip("a2", "m1", 240, 48, 48, Some("L2")),
                ],
            ),
            track(
                "A2",
                TrackKind::Audio,
                vec![media_clip("music", "m2", 0, 0, 192, None)],
            ),
        ],
        markers: Vec::new(),
        world: None,
        warp: None,
        tempo: None,
    });
    assert_eq!(validate(&project, Catalog::builtin()), vec![]);
    project
}

fn run(project: &Project, ops: Vec<Op>) -> Project {
    match apply(project, Catalog::builtin(), &ops) {
        Ok((project, _)) => project,
        Err(rejected) => panic!("rejected: {:?}", rejected),
    }
}

fn rejects(project: &Project, ops: Vec<Op>) -> &'static str {
    apply(project, Catalog::builtin(), &ops)
        .expect_err("expected a rejection")
        .diagnostics[0]
        .code
}

/// `(id, start, end)` in frames for each clip on a track.
fn layout(project: &Project, track: &str) -> Vec<(String, i64, i64)> {
    let rate = Rate::FPS_24;
    project.sequences[0]
        .track(track)
        .unwrap()
        .clips
        .iter()
        .map(|c| {
            (
                c.id.to_string(),
                rate.frames_exact(c.start).unwrap(),
                rate.frames_exact(c.end()).unwrap(),
            )
        })
        .collect()
}

fn source_in(project: &Project, clip: &str) -> i64 {
    Rate::FPS_24
        .frames_exact(project.clip(clip).unwrap().source_range().unwrap().0)
        .unwrap()
}

fn lock(track: &str) -> Op {
    Op::SetTrack {
        sequence: id("s1"),
        track: id(track),
        change: TrackChange {
            locked: Some(true),
            ..TrackChange::default()
        },
    }
}

fn new_media(source: i64) -> NewClip {
    NewClip::new(Content::Media {
        media: id("m1"),
        source_in: f(source),
        speed: Ratio::ONE.into(),
    })
}

fn row(clip: &str, start: i64, end: i64) -> (String, i64, i64) {
    (clip.to_owned(), start, end)
}

#[test]
fn insert_opens_time_on_every_unlocked_track_and_links_targets() {
    let project = run(
        &scene(),
        vec![Op::Insert {
            sequence: id("s1"),
            at: f(48),
            duration: f(24),
            targets: vec![(id("V1"), new_media(480)), (id("A1"), new_media(480))],
        }],
    );
    assert_eq!(
        layout(&project, "V1"),
        vec![row("c1", 0, 48), row("c3", 48, 72), row("c2", 72, 120)]
    );
    assert_eq!(
        layout(&project, "A1"),
        vec![row("a1", 0, 48), row("c4", 48, 72), row("a2", 72, 120)]
    );
    assert_eq!(
        layout(&project, "A2"),
        vec![row("music", 0, 48), row("c5", 72, 216)]
    );
    assert_eq!(
        project.clip("c3").unwrap().link,
        project.clip("c4").unwrap().link
    );
    assert_eq!(source_in(&project, "c5"), 48);
}

#[test]
fn overwrite_trims_and_splits_only_the_target_track() {
    let project = run(
        &scene(),
        vec![Op::Overwrite {
            sequence: id("s1"),
            at: f(36),
            duration: f(24),
            targets: vec![(id("V1"), new_media(1000))],
        }],
    );
    assert_eq!(
        layout(&project, "V1"),
        vec![row("c1", 0, 36), row("c3", 36, 60), row("c2", 60, 96)]
    );
    assert_eq!(source_in(&project, "c2"), 252);
    assert_eq!(layout(&project, "A1"), layout(&scene(), "A1"));
}

#[test]
fn a_title_generator_inserts_like_media_and_only_on_picture_tracks() {
    let mut params = Params::new();
    params.insert("text".into(), Param::Static(Value::Text("Day One".into())));
    let title = || {
        NewClip::new(Content::Generator {
            fx: id("title"),
            version: 1,
            params: params.clone(),
        })
    };
    let project = run(
        &scene(),
        vec![Op::Insert {
            sequence: id("s1"),
            at: f(48),
            duration: f(24),
            targets: vec![(id("V1"), title())],
        }],
    );
    assert_eq!(
        layout(&project, "V1"),
        vec![row("c1", 0, 48), row("c3", 48, 72), row("c2", 72, 120)]
    );
    let Content::Generator { fx, params, .. } = &project.clip("c3").unwrap().content else {
        panic!("c3 is a generator");
    };
    assert_eq!(fx.as_str(), "title");
    assert_eq!(params["text"], Param::Static(Value::Text("Day One".into())));
    assert_eq!(validate(&project, Catalog::builtin()), vec![]);
    // A picture generator has no place on a sound track.
    assert!(apply(
        &scene(),
        Catalog::builtin(),
        &[Op::Overwrite {
            sequence: id("s1"),
            at: f(0),
            duration: f(24),
            targets: vec![(id("A2"), title())],
        }],
    )
    .is_err());
}

#[test]
fn the_frame_rate_changes_only_while_the_sequence_is_empty_and_keeps_the_start() {
    let set_rate = |rate: Rate| Op::SetSequence {
        sequence: id("s1"),
        change: SequenceChange {
            rate: Some(rate),
            ..SequenceChange::default()
        },
    };
    assert_eq!(
        rejects(&scene(), vec![set_rate(Rate::FPS_30)]),
        "sequence.conform"
    );
    // The same rate is no change at all.
    run(&scene(), vec![set_rate(Rate::FPS_24)]);
    let mut empty = scene();
    for track in &mut empty.sequences[0].tracks {
        track.clips.clear();
    }
    // 01:00:00:00 at 24 fps reads 01:00:00:00 at 29.97 too.
    let project = run(&empty, vec![set_rate(Rate::FPS_29_97)]);
    let sequence = &project.sequences[0];
    assert_eq!(sequence.rate, Rate::FPS_29_97);
    assert_eq!(
        Rate::FPS_29_97.frames_exact(sequence.start),
        Some(30 * 3600)
    );
    assert!(!sequence.drop_frame);
    assert_eq!(validate(&project, Catalog::builtin()), vec![]);
    // A drop-frame start stays drop-frame only where the rate has it.
    let mut drop = project.clone();
    (drop.sequences[0].start, drop.sequences[0].drop_frame) =
        parse_timecode("01:00:00;00", Rate::FPS_29_97).unwrap();
    let at_30 = run(&drop, vec![set_rate(Rate::FPS_30)]);
    assert!(!at_30.sequences[0].drop_frame);
    assert_eq!(
        format_timecode(at_30.sequences[0].start, Rate::FPS_30, false),
        "01:00:00:00"
    );
    assert_eq!(validate(&at_30, Catalog::builtin()), vec![]);
    let fps_59 = Rate::new(60_000, 1001).unwrap();
    let at_59 = run(&drop, vec![set_rate(fps_59)]);
    assert!(at_59.sequences[0].drop_frame);
    assert_eq!(
        format_timecode(at_59.sequences[0].start, fps_59, true),
        "01:00:00;00"
    );
    assert_eq!(validate(&at_59, Catalog::builtin()), vec![]);
    // A start given with the rate is taken as it is.
    let given = run(
        &empty,
        vec![Op::SetSequence {
            sequence: id("s1"),
            change: SequenceChange {
                rate: Some(Rate::FPS_25),
                start: Some((Time::ZERO, false)),
                ..SequenceChange::default()
            },
        }],
    );
    assert_eq!(given.sequences[0].start, Time::ZERO);
}

#[test]
fn ripple_delete_refuses_to_desync_and_succeeds_when_the_bed_is_locked() {
    let scene = scene();
    assert_eq!(
        rejects(
            &scene,
            vec![Op::RippleDelete {
                clips: vec![id("c1")]
            }]
        ),
        "ripple.blocked"
    );
    let project = run(
        &scene,
        vec![
            lock("A2"),
            Op::RippleDelete {
                clips: vec![id("c1")],
            },
        ],
    );
    assert_eq!(layout(&project, "V1"), vec![row("c2", 0, 48)]);
    assert_eq!(layout(&project, "A1"), vec![row("a2", 0, 48)]);
    assert_eq!(layout(&project, "A2"), vec![row("music", 0, 192)]);
}

#[test]
fn ripple_deleting_clips_apart_closes_each_gap_as_one_at_a_time_would() {
    let mut scene = scene();
    scene.sequences[0].tracks = vec![track(
        "V1",
        TrackKind::Video,
        vec![
            media_clip("c1", "m1", 0, 0, 24, None),
            media_clip("c2", "m1", 240, 48, 24, None),
            media_clip("c3", "m1", 480, 96, 24, None),
        ],
    )];
    let both = run(
        &scene,
        vec![Op::RippleDelete {
            clips: vec![id("c1"), id("c2")],
        }],
    );
    assert_eq!(layout(&both, "V1"), vec![row("c3", 48, 72)]);
    let one_at_a_time = run(
        &scene,
        vec![
            Op::RippleDelete {
                clips: vec![id("c2")],
            },
            Op::RippleDelete {
                clips: vec![id("c1")],
            },
        ],
    );
    assert_eq!(both, one_at_a_time);
}

fn sync(track: &str, on: bool) -> Op {
    Op::SetTrackRole {
        sequence: id("s1"),
        track: id(track),
        change: TrackRoleChange {
            sync_locked: Some(on),
            ..TrackRoleChange::default()
        },
    }
}

#[test]
fn ripple_edits_leave_tracks_that_are_not_sync_locked_where_they_are() {
    let scene = scene();
    assert!(scene.sequences[0].tracks.iter().all(|t| t.sync_locked));

    // Ripple delete: the bed is not cut, and does not move.
    let project = run(
        &scene,
        vec![
            sync("A2", false),
            Op::RippleDelete {
                clips: vec![id("c1")],
            },
        ],
    );
    assert_eq!(layout(&project, "V1"), vec![row("c2", 0, 48)]);
    assert_eq!(layout(&project, "A1"), vec![row("a2", 0, 48)]);
    assert_eq!(layout(&project, "A2"), vec![row("music", 0, 192)]);
    assert!(!project.sequences[0].track("A2").unwrap().sync_locked);

    // Ripple trim: the edited tracks move even when they are not
    // sync-locked themselves; the bed stays.
    let project = run(
        &scene,
        vec![
            sync("V1", false),
            sync("A1", false),
            sync("A2", false),
            Op::Trim {
                clip: id("c1"),
                edge: Edge::Out,
                delta: f(-12),
                ripple: true,
            },
        ],
    );
    assert_eq!(
        layout(&project, "V1"),
        vec![row("c1", 0, 36), row("c2", 36, 84)]
    );
    assert_eq!(
        layout(&project, "A1"),
        vec![row("a1", 0, 36), row("a2", 36, 84)]
    );
    assert_eq!(layout(&project, "A2"), vec![row("music", 0, 192)]);

    // Insert: only the target and the sync-locked tracks open.
    let project = run(
        &scene,
        vec![
            sync("A1", false),
            Op::Insert {
                sequence: id("s1"),
                at: f(48),
                duration: f(24),
                targets: vec![(id("V1"), new_media(480))],
            },
        ],
    );
    assert_eq!(
        layout(&project, "V1"),
        vec![row("c1", 0, 48), row("c3", 48, 72), row("c2", 72, 120)]
    );
    assert_eq!(
        layout(&project, "A1"),
        vec![row("a1", 0, 48), row("a2", 48, 96)]
    );
    assert_eq!(
        layout(&project, "A2"),
        vec![row("music", 0, 48), row("c4", 72, 216)]
    );

    // With every track sync-locked, ripple behaves as before.
    assert_eq!(
        rejects(
            &run(&scene, vec![sync("A2", true)]),
            vec![Op::RippleDelete {
                clips: vec![id("c1")]
            }]
        ),
        "ripple.blocked"
    );
}

#[test]
fn track_roles_take_known_spellings_and_clear() {
    let set = |role: Option<&str>| Op::SetTrackRole {
        sequence: id("s1"),
        track: id("A2"),
        change: TrackRoleChange {
            role: Some(role.map(str::to_owned)),
            sync_locked: None,
        },
    };
    let role = |project: &Project| project.sequences[0].track("A2").unwrap().role.clone();
    let music = run(&scene(), vec![set(Some(" Music "))]);
    assert_eq!(role(&music).as_deref(), Some("music"));
    assert!(music.sequences[0].track("A2").unwrap().sync_locked);
    let free = run(&music, vec![set(Some("Room tone"))]);
    assert_eq!(role(&free).as_deref(), Some("Room tone"));
    assert_eq!(role(&run(&free, vec![set(None)])), None);
    assert_eq!(role(&run(&free, vec![set(Some("  "))])), None);
    assert_eq!(rejects(&scene(), vec![set(Some("a\nb"))]), "track.role");
    let missing = Op::SetTrackRole {
        sequence: id("s1"),
        track: id("A9"),
        change: TrackRoleChange::default(),
    };
    assert_eq!(rejects(&scene(), vec![missing]), "ref.missing");
}

#[test]
fn extract_cuts_every_track_and_closes_the_range() {
    let project = run(
        &scene(),
        vec![Op::Extract {
            sequence: id("s1"),
            from: f(24),
            to: f(48),
            tracks: None,
        }],
    );
    assert_eq!(
        layout(&project, "V1"),
        vec![row("c1", 0, 24), row("c2", 24, 72)]
    );
    assert_eq!(
        layout(&project, "A2"),
        vec![row("music", 0, 24), row("c3", 24, 168)]
    );
    assert_eq!(source_in(&project, "c3"), 48);
}

/// The clip after `clip` on `track`: what a cut through `clip` left on its far side.
fn tail_of(project: &Project, track: &str, clip: &str) -> Id {
    let clips = &project.sequences[0].track(track).unwrap().clips;
    let at = clips.iter().position(|c| c.id.as_str() == clip).unwrap();
    clips[at + 1].id.clone()
}

#[test]
fn a_range_cut_out_of_linked_clips_leaves_their_far_parts_linked() {
    // 12–36 is inside c1 and its sound a1, so each is cut in two.
    for close in [false, true] {
        let (sequence, from, to, tracks) = (id("s1"), f(12), f(36), None);
        let op = if close {
            Op::Extract {
                sequence,
                from,
                to,
                tracks,
            }
        } else {
            Op::Lift {
                sequence,
                from,
                to,
                tracks,
            }
        };
        let project = run(&scene(), vec![op]);
        let picture = tail_of(&project, "V1", "c1");
        let sound = tail_of(&project, "A1", "a1");
        let link = project.clip(picture.as_str()).unwrap().link.clone();
        assert!(link.is_some(), "close={close}: the picture's far part");
        assert_eq!(
            project.clip(sound.as_str()).unwrap().link,
            link,
            "close={close}: its sound moves with it"
        );
        // The near parts keep the link they had, and the far ones have one of their own.
        assert_eq!(project.clip("c1").unwrap().link, Some(id("L1")));
        assert_eq!(project.clip("a1").unwrap().link, Some(id("L1")));
        assert_ne!(link, Some(id("L1")));
        // A clip that was linked to nothing still is.
        let bed = tail_of(&project, "A2", "music");
        assert_eq!(project.clip(bed.as_str()).unwrap().link, None);
        assert_eq!(validate(&project, Catalog::builtin()), vec![]);
    }
}

#[test]
fn an_overwrite_through_linked_clips_leaves_their_far_parts_linked() {
    // A picture and its sound laid over the middle of c1 and a1.
    let project = run(
        &scene(),
        vec![Op::Overwrite {
            sequence: id("s1"),
            at: f(12),
            duration: f(24),
            targets: vec![(id("V1"), new_media(1000)), (id("A1"), new_media(1000))],
        }],
    );
    // c1 [0,12), the new clip [12,36), then what is left of c1 [36,48).
    let picture = &project.sequences[0].track("V1").unwrap().clips[2];
    let sound = &project.sequences[0].track("A1").unwrap().clips[2];
    assert_eq!((picture.start, picture.end()), (f(36), f(48)));
    assert!(picture.link.is_some());
    assert_eq!(sound.link, picture.link);
    assert_ne!(picture.link, Some(id("L1")));
    assert_eq!(validate(&project, Catalog::builtin()), vec![]);
}

#[test]
fn trims_follow_links_and_respect_neighbors() {
    let scene = scene();
    let shorter = run(
        &scene,
        vec![Op::Trim {
            clip: id("c1"),
            edge: Edge::Out,
            delta: f(-12),
            ripple: false,
        }],
    );
    assert_eq!(layout(&shorter, "V1")[0], row("c1", 0, 36));
    assert_eq!(layout(&shorter, "A1")[0], row("a1", 0, 36));
    assert_eq!(
        rejects(
            &scene,
            vec![Op::Trim {
                clip: id("c1"),
                edge: Edge::Out,
                delta: f(12),
                ripple: false
            }]
        ),
        "trim.collision"
    );
    assert_eq!(
        rejects(
            &scene,
            vec![Op::Trim {
                clip: id("c1"),
                edge: Edge::In,
                delta: f(-12),
                ripple: false
            }]
        ),
        "trim.too_far"
    );
}

#[test]
fn ripple_trims_shift_downstream_material() {
    let scene = scene();
    let shorter = run(
        &scene,
        vec![
            lock("A2"),
            Op::Trim {
                clip: id("c1"),
                edge: Edge::Out,
                delta: f(-12),
                ripple: true,
            },
        ],
    );
    assert_eq!(
        layout(&shorter, "V1"),
        vec![row("c1", 0, 36), row("c2", 36, 84)]
    );
    assert_eq!(
        layout(&shorter, "A1"),
        vec![row("a1", 0, 36), row("a2", 36, 84)]
    );

    let longer = run(
        &scene,
        vec![Op::Trim {
            clip: id("c2"),
            edge: Edge::In,
            delta: f(-24),
            ripple: true,
        }],
    );
    assert_eq!(
        layout(&longer, "V1"),
        vec![row("c1", 0, 48), row("c2", 48, 120)]
    );
    assert_eq!(source_in(&longer, "c2"), 216);
    assert_eq!(
        layout(&longer, "A2"),
        vec![row("music", 0, 48), row("c3", 72, 216)]
    );
}

#[test]
fn a_roll_alone_moves_one_track_s_cut_for_a_j_or_l_cut() {
    // The sound comes in half a second before its picture: a J cut.
    let j = run(
        &scene(),
        vec![Op::Roll {
            clip: id("a1"),
            delta: f(-12),
            alone: true,
        }],
    );
    assert_eq!(layout(&j, "V1"), vec![row("c1", 0, 48), row("c2", 48, 96)]);
    assert_eq!(layout(&j, "A1"), vec![row("a1", 0, 36), row("a2", 36, 96)]);
    // The two stay linked, and each pair still plays one moment of its media together.
    assert_eq!(j.clip("a2").unwrap().link, j.clip("c2").unwrap().link);
    assert_eq!(source_in(&j, "a2"), source_in(&j, "c2") - 12);
    // The picture's cut alone, the sound running on under the next shot: an L cut.
    let l = run(
        &scene(),
        vec![Op::Roll {
            clip: id("c1"),
            delta: f(-12),
            alone: true,
        }],
    );
    assert_eq!(layout(&l, "V1"), vec![row("c1", 0, 36), row("c2", 36, 96)]);
    assert_eq!(layout(&l, "A1"), vec![row("a1", 0, 48), row("a2", 48, 96)]);
}

#[test]
fn a_cut_through_one_of_two_linked_clips_links_the_other_to_the_part_under_it() {
    // The sound comes in half a second before its picture, and time is opened where the
    // picture starts: the sound is cut there, and the picture is not.
    let project = run(
        &scene(),
        vec![
            Op::Roll {
                clip: id("a1"),
                delta: f(-12),
                alone: true,
            },
            Op::Insert {
                sequence: id("s1"),
                at: f(48),
                duration: f(24),
                targets: vec![(id("V1"), new_media(600)), (id("A1"), new_media(600))],
            },
        ],
    );
    assert_eq!(
        layout(&project, "A1"),
        vec![
            row("a1", 0, 36),
            row("a2", 36, 48),
            row("c4", 48, 72),
            row("c5", 72, 120)
        ]
    );
    // The picture is linked to the sound that plays under it, and the half second that
    // stayed before the insert to nothing.
    let picture = project.clip("c2").unwrap();
    assert_eq!((picture.start, picture.end()), (f(72), f(120)));
    assert!(picture.link.is_some());
    assert_eq!(project.clip("c5").unwrap().link, picture.link);
    assert_eq!(project.clip("a2").unwrap().link, None);
    // So taking the picture out takes its sound, and leaves what came before.
    let project = run(
        &project,
        vec![Op::Delete {
            clips: vec![id("c2")],
        }],
    );
    assert!(project.clip("c5").is_none());
    assert!(project.clip("a2").is_some());
}

#[test]
fn roll_moves_the_cut_on_linked_tracks() {
    let project = run(
        &scene(),
        vec![Op::Roll {
            clip: id("c1"),
            delta: f(12),
            alone: false,
        }],
    );
    assert_eq!(
        layout(&project, "V1"),
        vec![row("c1", 0, 60), row("c2", 60, 96)]
    );
    assert_eq!(
        layout(&project, "A1"),
        vec![row("a1", 0, 60), row("a2", 60, 96)]
    );
    assert_eq!(source_in(&project, "c2"), 252);
    assert_eq!(
        rejects(
            &scene(),
            vec![Op::Roll {
                clip: id("c2"),
                delta: f(6),
                alone: false,
            }]
        ),
        "roll.no_cut"
    );
}

#[test]
fn slip_changes_only_the_source() {
    let project = run(
        &scene(),
        vec![Op::Slip {
            clip: id("c2"),
            delta: f(24),
        }],
    );
    assert_eq!(layout(&project, "V1"), layout(&scene(), "V1"));
    assert_eq!(
        (source_in(&project, "c2"), source_in(&project, "a2")),
        (264, 264)
    );
    assert_eq!(
        rejects(
            &scene(),
            vec![Op::Slip {
                clip: id("c1"),
                delta: f(-1)
            }]
        ),
        "clip.source_range"
    );
}

#[test]
fn slide_adjusts_both_neighbors() {
    let mut scene = scene();
    let picture = &mut scene.sequences[0].tracks[0];
    for clip in &mut picture.clips {
        clip.link = None;
    }
    picture
        .clips
        .push(media_clip("c3", "m1", 600, 96, 48, None));
    for clip in &mut scene.sequences[0].tracks[1].clips {
        clip.link = None;
    }
    let project = run(
        &scene,
        vec![Op::Slide {
            clip: id("c2"),
            delta: f(12),
        }],
    );
    assert_eq!(
        layout(&project, "V1"),
        vec![row("c1", 0, 60), row("c2", 60, 108), row("c3", 108, 144)]
    );
    assert_eq!(
        (source_in(&project, "c2"), source_in(&project, "c3")),
        (240, 612)
    );
}

#[test]
fn split_links_the_tails_of_linked_clips() {
    let project = run(
        &scene(),
        vec![Op::Split {
            clip: id("c1"),
            at: f(24),
            tail: Some(id("c1b")),
        }],
    );
    assert_eq!(
        layout(&project, "V1")[..2],
        [row("c1", 0, 24), row("c1b", 24, 48)]
    );
    assert_eq!(
        layout(&project, "A1")[..2],
        [row("a1", 0, 24), row("c3", 24, 48)]
    );
    let tail_link = project.clip("c1b").unwrap().link.clone();
    assert!(tail_link.is_some());
    assert_eq!(project.clip("c3").unwrap().link, tail_link);
    assert_ne!(project.clip("c1").unwrap().link, tail_link);
    assert_eq!(source_in(&project, "c1b"), 24);
}

#[test]
fn move_carries_linked_clips_and_refuses_overlap() {
    let project = run(
        &scene(),
        vec![Op::Move {
            clip: id("c2"),
            track: None,
            delta: f(48),
        }],
    );
    assert_eq!(layout(&project, "V1")[1], row("c2", 96, 144));
    assert_eq!(layout(&project, "A1")[1], row("a2", 96, 144));
    assert_eq!(
        rejects(
            &scene(),
            vec![Op::Move {
                clip: id("c2"),
                track: None,
                delta: f(-12)
            }]
        ),
        "move.collision"
    );
}

#[test]
fn set_validates_against_the_catalog() {
    let half = Param::Static(Value::Number(0.5));
    let project = run(
        &scene(),
        vec![Op::Set {
            clip: id("c1"),
            changes: vec![ClipChange::Param("opacity".into(), Some(half.clone()))],
        }],
    );
    assert_eq!(project.clip("c1").unwrap().props["opacity"], half);
    assert_eq!(
        rejects(
            &scene(),
            vec![Op::Set {
                clip: id("c1"),
                changes: vec![ClipChange::Param("gain".into(), Some(half))]
            }]
        ),
        "param.unknown"
    );
}

#[test]
fn set_takes_keyed_handles_and_refuses_a_key_that_does_not_read() {
    let mesh = NewClip::new(Content::Generator {
        fx: id("mesh"),
        version: 1,
        params: Params::new(),
    });
    let scene = run(
        &scene(),
        vec![Op::Insert {
            sequence: id("s1"),
            at: f(48),
            duration: f(24),
            targets: vec![(id("V1"), mesh)],
        }],
    );
    let keyed = |keys: &[(i64, &str)]| {
        Param::Animated(
            keys.iter()
                .map(|(at, handles)| gauge_model::Keyframe {
                    at: f(*at),
                    value: Value::Text((*handles).into()),
                    interp: gauge_model::Interp::Ease,
                })
                .collect(),
        )
    };
    let set = |name: &str, param: Param| {
        vec![Op::Set {
            clip: id("c3"),
            changes: vec![ClipChange::Param(name.into(), Some(param))],
        }]
    };
    let moving = keyed(&[(0, "0:0,0,0"), (12, "0:0.1,0,0,0,0,10;top:0,0.2,0")]);
    let project = run(&scene, set("handles", moving.clone()));
    let Content::Generator { params, .. } = &project.clip("c3").unwrap().content else {
        panic!("c3 is a generator");
    };
    assert_eq!(params["handles"], moving);
    assert_eq!(validate(&project, Catalog::builtin()), vec![]);
    for unread in [
        "0:0,0",
        "0:0.1,0,0 top:0,0.2,0",
        "0:0,0,0;0:0.1,0,0",
        "to p:0,0,0",
        "0:0,0,NaN",
        "",
    ] {
        let one_bad_key = keyed(&[(0, "0:0,0,0"), (12, unread)]);
        assert_eq!(
            rejects(&scene, set("handles", one_bad_key)),
            "param.invalid",
            "{unread}"
        );
    }
    // Held still it takes any text, as it always has: what does not read moves nothing.
    let loose = Param::Static(Value::Text("0:0.1,0,0 top:0,0.2".into()));
    run(&scene, set("handles", loose));
    // And no other text takes keys.
    assert_eq!(
        rejects(&scene, set("animation", keyed(&[(0, "0:0,0,0")]))),
        "param.invalid"
    );
}

#[test]
fn speed_keeps_the_source_range() {
    let project = run(
        &scene(),
        vec![
            lock("A2"),
            Op::Speed {
                clip: id("c2"),
                speed: Ratio::parse("2").unwrap().into(),
            },
        ],
    );
    assert_eq!(layout(&project, "V1")[1], row("c2", 48, 72));
    let clip = project.clip("c2").unwrap();
    assert_eq!(clip.source_range(), Some((f(240), f(288))));
}

#[test]
fn transitions_need_handles_and_drop_when_their_cut_opens() {
    let dissolve = |from: &str, to: &str| Op::AddTransition {
        id: None,
        from: id(from),
        to: id(to),
        fx: id("kernel.transition"),
        version: 1,
        duration: f(12),
        align: Align::Center,
        params: Params::new(),
    };
    let project = run(&scene(), vec![dissolve("c1", "c2")]);
    assert_eq!(project.sequences[0].tracks[0].transitions.len(), 1);

    let mut short = scene();
    short.sequences[0].tracks[0].clips[1] = media_clip("c2", "m1", 0, 48, 48, Some("L2"));
    short.sequences[0].tracks[1].clips[1] = media_clip("a2", "m1", 0, 48, 48, Some("L2"));
    let rejected = apply(&short, Catalog::builtin(), &[dissolve("c1", "c2")]).unwrap_err();
    assert_eq!(rejected.diagnostics[0].code, "transition.handles");
    // Only the side that is short is named, in frames, with the lines that
    // would give the transition what it plays.
    let message = &rejected.diagnostics[0].message;
    assert_eq!(
        message,
        "transition `t1` from `c1` to `c2` plays 6 frames of `c2` from before its first, \
         where its media has 0: `slip c2 +6f` first, to play it from later in its media; \
         or give it `align=start`, to play all of it after the cut"
    );

    let (opened, report) = apply(
        &project,
        Catalog::builtin(),
        &[Op::Insert {
            sequence: id("s1"),
            at: f(48),
            duration: f(24),
            targets: vec![(id("V1"), new_media(480))],
        }],
    )
    .unwrap();
    assert!(opened.sequences[0].tracks[0].transitions.is_empty());
    assert!(report.notes[0].contains("removed transition"));
}

#[test]
fn a_failing_operation_leaves_the_project_untouched() {
    let scene = scene();
    let rejected = apply(
        &scene,
        Catalog::builtin(),
        &[
            Op::Trim {
                clip: id("c1"),
                edge: Edge::Out,
                delta: f(-12),
                ripple: false,
            },
            Op::Delete {
                clips: vec![id("missing")],
            },
        ],
    )
    .unwrap_err();
    assert_eq!(rejected.op, Some(1));
    assert_eq!(layout(&scene, "V1")[0], row("c1", 0, 48));
}

#[test]
fn locked_tracks_refuse_edits() {
    assert_eq!(
        rejects(
            &scene(),
            vec![
                lock("V1"),
                Op::Delete {
                    clips: vec![id("c1")]
                }
            ]
        ),
        "track.locked"
    );
}

#[test]
fn delete_takes_linked_partners_and_keeps_gaps() {
    let (project, report) = apply(
        &scene(),
        Catalog::builtin(),
        &[Op::Delete {
            clips: vec![id("c1")],
        }],
    )
    .unwrap();
    assert_eq!(layout(&project, "V1"), vec![row("c2", 48, 96)]);
    assert_eq!(layout(&project, "A1"), vec![row("a2", 48, 96)]);
    assert_eq!(report.removed, vec![id("a1"), id("c1")]);
}

#[test]
fn validation_reports_broken_invariants() {
    let mut broken = scene();
    broken.sequences[0].tracks[0].clips[1].start = f(40);
    broken.sequences[0].tracks[1].clips[0].content = Content::Caption { text: "hi".into() };
    broken.sequences[0].tracks[2].clips[0].duration = Time::from_flicks(f(10).flicks() + 1);
    let codes: Vec<_> = validate(&broken, Catalog::builtin())
        .into_iter()
        .map(|d| d.code)
        .collect();
    for expected in ["clip.overlap", "clip.domain", "clip.misaligned"] {
        assert!(
            codes.contains(&expected),
            "{expected} missing from {codes:?}"
        );
    }
}

#[test]
fn physics_cloth_validates_on_mesh_and_warns_on_non_mesh() {
    let mut bad = scene();
    bad.sequences[0].tracks[0].clips[0]
        .props
        .insert("physics".into(), Param::Static(Value::Enum("cloth".into())));
    let diags = validate(&bad, Catalog::builtin());
    assert!(
        diags.iter().any(|d| d.code == "physics.cloth_no_mesh"),
        "non-mesh clip with physics=cloth must emit physics.cloth_no_mesh: {diags:?}"
    );

    let mut good = scene();
    let clip = &mut good.sequences[0].tracks[0].clips[0];
    let mut params = std::collections::BTreeMap::new();
    params.insert("kind".into(), Param::Static(Value::Enum("grid".into())));
    clip.content = Content::Generator {
        fx: id("mesh"),
        version: 1,
        params,
    };
    clip.props
        .insert("physics".into(), Param::Static(Value::Enum("cloth".into())));
    clip.props.insert(
        "cloth_pin".into(),
        Param::Static(Value::Enum("corners".into())),
    );
    clip.props
        .insert("stretch".into(), Param::Static(Value::Number(12.0)));
    clip.props
        .insert("bending".into(), Param::Static(Value::Number(0.002)));
    clip.props
        .insert("wind_z".into(), Param::Static(Value::Number(1.5)));
    let good_diags = validate(&good, Catalog::builtin());
    assert!(
        !good_diags.iter().any(|d| d.code == "physics.cloth_no_mesh"
            || d.code == "param.invalid"
            || d.code == "param.unknown"),
        "gen=mesh@1 kind=grid physics=cloth must validate cleanly: {good_diags:?}"
    );
}

#[test]
fn mesh_geo_graph_validates_and_hashes_canonically_in_merkle_dag() {
    let catalog = Catalog::builtin();
    let mut p1 = scene();
    let mut params1 = std::collections::BTreeMap::new();
    params1.insert(
        "geo".into(),
        Param::Static(Value::Text(
            r#"{"nodes":[{"id":"s","op":"seed_sphere","radius":0.5,"subdivisions":2}],"output":"s"}"#
                .into(),
        )),
    );
    p1.sequences[0].tracks[0].clips[0].content = Content::Generator {
        fx: id("mesh"),
        version: 1,
        params: params1,
    };
    let diags = validate(&p1, catalog);
    assert!(
        diags
            .iter()
            .all(|d| d.severity != gauge_model::Severity::Error),
        "valid GeoGraphSpec must pass validation: {diags:?}"
    );

    let mut p2 = scene();
    let mut params2 = std::collections::BTreeMap::new();
    params2.insert(
        "geo".into(),
        Param::Static(Value::Text(
            r#"{ "output": "s", "nodes": [ { "subdivisions": 2, "radius": 0.5, "op": "seed_sphere", "id": "s" } ] }"#
                .into(),
        )),
    );
    p2.sequences[0].tracks[0].clips[0].content = Content::Generator {
        fx: id("mesh"),
        version: 1,
        params: params2,
    };
    assert_eq!(
        gauge_model::ProjectMerkle::compute(&p1).root,
        gauge_model::ProjectMerkle::compute(&p2).root,
        "whitespace/key-order differences in geo DAG JSON must not bust Merkle-DAG cache"
    );

    let mut bad = scene();
    let mut bad_params = std::collections::BTreeMap::new();
    bad_params.insert(
        "geo".into(),
        Param::Static(Value::Text(
            r#"{"nodes":[{"id":"t","op":"transform","input":"missing"}],"output":"t"}"#.into(),
        )),
    );
    bad.sequences[0].tracks[0].clips[0].content = Content::Generator {
        fx: id("mesh"),
        version: 1,
        params: bad_params,
    };
    let bad_diags = validate(&bad, catalog);
    assert!(
        bad_diags.iter().any(|d| d.code == "mesh.invalid_geo_graph"),
        "missing input node in geo DAG must produce validation error: {bad_diags:?}"
    );
}

#[test]
fn deleted_ids_are_retired_and_never_reused() {
    let project = scene();
    let catalog = Catalog::builtin();
    let victim = project.sequences[0].tracks[0]
        .clips
        .last()
        .unwrap()
        .id
        .clone();
    let (after, _) = apply(
        &project,
        catalog,
        &[Op::Delete {
            clips: vec![victim.clone()],
        }],
    )
    .unwrap();
    assert!(after.retired.contains(&victim));
    let mut ids = after.id_gen();
    let prefix = victim
        .as_str()
        .trim_end_matches(|c: char| c.is_ascii_digit());
    assert_ne!(ids.next(prefix), victim);
    let mut reused = after.clone();
    reused.sequences[0].tracks[0].clips[0].id = victim.clone();
    assert!(gauge_model::validate(&reused, catalog)
        .iter()
        .any(|d| d.code == "id.retired"));
}

/// What `m1` would be read from another file: `frames` long at 24 fps,
/// with picture and sound as asked.
fn camera_take(frames: i64, video: bool, audio: bool) -> Media {
    Media {
        id: id("m1"),
        path: "media/take2.mov".into(),
        rate: Rate::FPS_24,
        drop_frame: false,
        start: Time::ZERO,
        duration: f(frames),
        video: video.then_some(VideoInfo {
            width: 1280,
            height: 720,
            alpha: false,
            ..Default::default()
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

/// The codes and entities of a rejection's diagnostics, sorted. Each
/// message names its entity.
fn rejection(project: &Project, ops: Vec<Op>) -> Vec<(&'static str, String)> {
    let rejected = apply(project, Catalog::builtin(), &ops).expect_err("expected a rejection");
    let mut found: Vec<_> = rejected
        .diagnostics
        .iter()
        .map(|d| {
            let entity = d.entity.as_ref().map(Id::to_string).unwrap_or_default();
            assert!(
                d.message.contains(&format!("`{entity}`")),
                "{} does not name {entity}",
                d.message
            );
            (d.code, entity)
        })
        .collect();
    found.sort();
    found
}

#[test]
fn replacing_media_keeps_its_id_and_every_clip_s_timing() {
    let scene = scene();
    let replacement = Media {
        id: id("m1"),
        path: "media/take2-0123abcd.mov".into(),
        rate: Rate::FPS_30,
        drop_frame: false,
        start: Rate::FPS_30.time_of(30 * 3600),
        duration: Rate::FPS_30.time_of(900),
        video: Some(VideoInfo {
            width: 3840,
            height: 2160,
            alpha: true,
            ..Default::default()
        }),
        audio: Some(AudioInfo {
            channels: 6,
            sample_rate: 96_000,
        }),
        reel: Some("B002".into()),
        recipe: None,
        steps: Vec::new(),
        sync: None,
    };
    let (project, report) = apply(
        &scene,
        Catalog::builtin(),
        &[Op::ReplaceMedia(replacement.clone())],
    )
    .unwrap();
    assert_eq!(project.media("m1"), Some(&replacement));
    assert_eq!(project.media[1], scene.media[1]);
    assert_eq!(project.sequences, scene.sequences);
    assert_eq!(report, gauge_model::Report::default());
    assert_eq!(source_in(&project, "c2"), 240);
}

#[test]
fn replacing_media_refuses_a_file_its_clips_no_longer_fit() {
    let scene = scene();
    // c2 and a2 play 240–288 of m1.
    assert_eq!(
        rejection(&scene, vec![Op::ReplaceMedia(camera_take(200, true, true))]),
        vec![
            ("clip.source_range", "a2".to_owned()),
            ("clip.source_range", "c2".to_owned())
        ]
    );
    assert_eq!(
        rejection(
            &scene,
            vec![Op::ReplaceMedia(camera_take(2400, true, false))]
        ),
        vec![
            ("clip.domain", "a1".to_owned()),
            ("clip.domain", "a2".to_owned())
        ]
    );
    assert_eq!(
        rejection(
            &scene,
            vec![Op::ReplaceMedia(camera_take(2400, false, true))]
        ),
        vec![
            ("clip.domain", "c1".to_owned()),
            ("clip.domain", "c2".to_owned())
        ]
    );
    let mut unknown = camera_take(2400, true, true);
    unknown.id = id("m9");
    assert_eq!(
        rejects(&scene, vec![Op::ReplaceMedia(unknown)]),
        "ref.missing"
    );
    assert_eq!(
        rejects(&scene, vec![Op::ReplaceMedia(camera_take(0, true, true))]),
        "media.duration"
    );
}

#[test]
fn replacing_media_refuses_a_file_too_short_for_a_transition_s_handles() {
    // c1 plays 240–288 and dissolves into c2, which plays 24–72.
    let mut scene = scene();
    scene.sequences[0].tracks[0].clips[0] = media_clip("c1", "m1", 240, 0, 48, Some("L1"));
    scene.sequences[0].tracks[0].clips[1] = media_clip("c2", "m1", 24, 48, 48, Some("L2"));
    scene.sequences[0].tracks[1].clips[0] = media_clip("a1", "m1", 240, 0, 48, Some("L1"));
    scene.sequences[0].tracks[1].clips[1] = media_clip("a2", "m1", 24, 48, 48, Some("L2"));
    let dissolved = run(
        &scene,
        vec![Op::AddTransition {
            id: Some(id("t1")),
            from: id("c1"),
            to: id("c2"),
            fx: id("kernel.transition"),
            version: 1,
            duration: f(12),
            align: Align::Center,
            params: Params::new(),
        }],
    );
    // Every clip still fits 290 frames, but the dissolve needs 6 frames
    // after c1's last.
    let rejected = apply(
        &dissolved,
        Catalog::builtin(),
        &[Op::ReplaceMedia(camera_take(290, true, true))],
    )
    .unwrap_err();
    assert_eq!(rejected.diagnostics.len(), 1);
    let diagnostic = &rejected.diagnostics[0];
    assert_eq!(diagnostic.code, "transition.handles");
    assert!(
        diagnostic.message.contains("`c1`") && diagnostic.message.contains("`c2`"),
        "{}",
        diagnostic.message
    );
    run(
        &dissolved,
        vec![Op::ReplaceMedia(camera_take(294, true, true))],
    );
}

#[test]
fn overlapping_transitions_on_same_clip_are_rejected() {
    let mut scene = scene();
    scene.sequences[0].tracks[0].clips = vec![
        media_clip("c1", "m1", 100, 0, 48, None),
        media_clip("c2", "m1", 200, 48, 24, None),
        media_clip("c3", "m1", 300, 72, 48, None),
    ];
    scene.sequences[0].tracks[1].clips.clear();
    // First dissolve c1->c2 (30f centered => 15f after cut on c2) is valid (< 24f).
    let with_first = run(
        &scene,
        vec![Op::AddTransition {
            id: Some(id("t1")),
            from: id("c1"),
            to: id("c2"),
            fx: id("kernel.transition"),
            version: 1,
            duration: f(30),
            align: Align::Center,
            params: Params::new(),
        }],
    );
    // Second dissolve c2->c3 (30f centered => 15f before cut on c2) overlaps t1 (15+15=30 > 24f).
    assert_eq!(
        rejects(
            &with_first,
            vec![Op::AddTransition {
                id: Some(id("t2")),
                from: id("c2"),
                to: id("c3"),
                fx: id("kernel.transition"),
                version: 1,
                duration: f(30),
                align: Align::Center,
                params: Params::new(),
            }]
        ),
        "transition.overlap"
    );
    // A 16f dissolve (8f before cut: 15 + 8 = 23 <= 24f) fits without overlap.
    run(
        &with_first,
        vec![Op::AddTransition {
            id: Some(id("t2")),
            from: id("c2"),
            to: id("c3"),
            fx: id("kernel.transition"),
            version: 1,
            duration: f(16),
            align: Align::Center,
            params: Params::new(),
        }],
    );
}

/// Stateful differential property check for incremental `Steps`:
/// compares a single batched `Steps` run (and every intermediate `Steps::locate`)
/// against a reference model that runs each accepted op individually through a fresh
/// `apply(&prev, catalog, &[op])` (which rebuilds `IdGen`, `clip_index`, full
/// `housekeep()`, and full `retire_missing` on every step).
#[test]
fn incremental_steps_matches_single_op_reference_on_random_sequences() {
    use gauge_model::{Effect, Mask, MaskMode, MaskShape, Steps};

    let catalog = Catalog::builtin();

    // Deterministic xorshift64 so failures are reproducible without flakiness.
    let mut seed: u64 = 0x5EED_CAFE_1234_ABCD;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for trial in 0..40 {
        let mut start = scene();
        // Add an extra video track V2 for moves, links, followers, and parents.
        start.sequences[0]
            .tracks
            .push(Track::new(id("V2"), TrackKind::Video));

        let mut reference = start.clone();
        let mut accepted_ops: Vec<Op> = Vec::new();
        let mut ref_notes: Vec<String> = Vec::new();

        for _ in 0..35 {
            let v1_clips: Vec<Id> = reference.sequences[0].tracks[0]
                .clips
                .iter()
                .map(|c| c.id.clone())
                .collect();
            let v2_clips: Vec<Id> = reference.sequences[0].tracks[3]
                .clips
                .iter()
                .map(|c| c.id.clone())
                .collect();
            let all_clips: Vec<Id> = reference.sequences[0]
                .tracks
                .iter()
                .flat_map(|t| &t.clips)
                .map(|c| c.id.clone())
                .collect();
            let transitions: Vec<Id> = reference.sequences[0]
                .tracks
                .iter()
                .flat_map(|t| &t.transitions)
                .map(|t| t.id.clone())
                .collect();
            let markers: Vec<Id> = reference.sequences[0]
                .markers
                .iter()
                .map(|m| m.id.clone())
                .collect();

            let pick_clip = |list: &[Id], r: u64| -> Option<Id> {
                (!list.is_empty()).then(|| list[(r as usize) % list.len()].clone())
            };

            let r = next_u64();
            let op = match r % 19 {
                0 => {
                    // Insert linked V1+A1 or single V2 clip.
                    let at = f(((next_u64() % 12) * 12) as i64);
                    let dur = f((12 + (next_u64() % 3) * 12) as i64);
                    let src = f((120 + (next_u64() % 20) * 24) as i64);
                    let targets = if next_u64() % 2 == 0 {
                        vec![
                            (
                                id("V1"),
                                NewClip::new(Content::Media {
                                    media: id("m1"),
                                    source_in: src,
                                    speed: Ratio::ONE.into(),
                                }),
                            ),
                            (
                                id("A1"),
                                NewClip::new(Content::Media {
                                    media: id("m1"),
                                    source_in: src,
                                    speed: Ratio::ONE.into(),
                                }),
                            ),
                        ]
                    } else {
                        vec![(
                            id("V2"),
                            NewClip::new(Content::Generator {
                                fx: id("solid"),
                                version: 1,
                                params: Params::new(),
                            }),
                        )]
                    };
                    Op::Insert {
                        sequence: id("s1"),
                        at,
                        duration: dur,
                        targets,
                    }
                }
                1 => {
                    let at = f(((next_u64() % 14) * 12) as i64);
                    let dur = f((12 + (next_u64() % 3) * 12) as i64);
                    let track_id = if next_u64() % 2 == 0 { "V1" } else { "V2" };
                    Op::Overwrite {
                        sequence: id("s1"),
                        at,
                        duration: dur,
                        targets: vec![(
                            id(track_id),
                            NewClip::new(Content::Generator {
                                fx: id("solid"),
                                version: 1,
                                params: Params::new(),
                            }),
                        )],
                    }
                }
                2 => {
                    let Some(clip) = pick_clip(&all_clips, next_u64()) else {
                        continue;
                    };
                    Op::Delete { clips: vec![clip] }
                }
                3 => {
                    let Some(clip) = pick_clip(&v1_clips, next_u64()) else {
                        continue;
                    };
                    Op::RippleDelete { clips: vec![clip] }
                }
                4 => {
                    let Some(clip) = pick_clip(&all_clips, next_u64()) else {
                        continue;
                    };
                    let found = reference.clip(clip.as_str()).unwrap();
                    let mid = found.start + f(6);
                    Op::Split {
                        clip,
                        at: mid,
                        tail: None,
                    }
                }
                5 => Op::Blade {
                    sequence: id("s1"),
                    at: f(((1 + next_u64() % 10) * 12) as i64),
                    tracks: None,
                },
                6 => {
                    let Some(clip) = pick_clip(&all_clips, next_u64()) else {
                        continue;
                    };
                    let delta = if next_u64() % 2 == 0 { f(6) } else { f(-6) };
                    Op::Trim {
                        clip,
                        edge: if next_u64() % 2 == 0 {
                            Edge::Out
                        } else {
                            Edge::In
                        },
                        delta,
                        ripple: next_u64() % 2 == 0,
                    }
                }
                7 => {
                    let Some(clip) = pick_clip(&v1_clips, next_u64()) else {
                        continue;
                    };
                    Op::Roll {
                        clip,
                        delta: if next_u64() % 2 == 0 { f(6) } else { f(-6) },
                        alone: next_u64() % 2 == 0,
                    }
                }
                8 => {
                    let Some(clip) = pick_clip(&v1_clips, next_u64()) else {
                        continue;
                    };
                    Op::Slip {
                        clip,
                        delta: if next_u64() % 2 == 0 { f(6) } else { f(-6) },
                    }
                }
                9 => {
                    let Some(clip) = pick_clip(&v1_clips, next_u64()) else {
                        continue;
                    };
                    Op::Slide {
                        clip,
                        delta: if next_u64() % 2 == 0 { f(6) } else { f(-6) },
                    }
                }
                10 => {
                    let Some(clip) = pick_clip(&v2_clips, next_u64()) else {
                        continue;
                    };
                    Op::Move {
                        clip,
                        track: None,
                        delta: if next_u64() % 2 == 0 { f(12) } else { f(-12) },
                    }
                }
                11 => {
                    let Some(clip) = pick_clip(&v1_clips, next_u64()) else {
                        continue;
                    };
                    let mut changes = vec![ClipChange::Param(
                        "opacity".into(),
                        Some(Param::Static(Value::Number(0.5))),
                    )];
                    if let Some(parent) = pick_clip(&v2_clips, next_u64())
                        && parent != clip
                        && next_u64() % 2 == 0
                    {
                        changes.push(ClipChange::Parent(Some(parent)));
                    }
                    Op::Set { clip, changes }
                }
                12 => {
                    let Some(clip) = pick_clip(&v1_clips, next_u64()) else {
                        continue;
                    };
                    Op::FxAdd {
                        clip,
                        effect: Effect {
                            fx: id("kernel.fx"),
                            version: 1,
                            enabled: true,
                            params: Params::new(),
                        },
                        index: None,
                    }
                }
                13 => {
                    if v1_clips.len() < 2 {
                        continue;
                    }
                    let idx = (next_u64() as usize) % (v1_clips.len() - 1);
                    Op::AddTransition {
                        id: None,
                        from: v1_clips[idx].clone(),
                        to: v1_clips[idx + 1].clone(),
                        fx: id("kernel.transition"),
                        version: 1,
                        duration: f(6),
                        align: Align::Center,
                        params: Params::new(),
                    }
                }
                14 => {
                    if let Some(tid) = pick_clip(&transitions, next_u64()) {
                        Op::RemoveTransition { id: tid }
                    } else if let Some(mid) = pick_clip(&markers, next_u64()) {
                        Op::RemoveMarker { id: mid }
                    } else {
                        Op::AddMarker {
                            sequence: id("s1"),
                            id: None,
                            at: f(((next_u64() % 10) * 12) as i64),
                            duration: f(0),
                            name: Some("mk".into()),
                            color: None,
                            note: None,
                        }
                    }
                }
                15 => {
                    if v1_clips.is_empty() || v2_clips.is_empty() {
                        continue;
                    }
                    let a = v1_clips[(next_u64() as usize) % v1_clips.len()].clone();
                    let b = v2_clips[(next_u64() as usize) % v2_clips.len()].clone();
                    if next_u64() % 2 == 0 {
                        Op::Link {
                            clips: vec![a, b],
                            group: None,
                        }
                    } else {
                        Op::Unlink { clips: vec![a] }
                    }
                }
                16 => {
                    if v1_clips.is_empty() || v2_clips.is_empty() {
                        continue;
                    }
                    let follower = v2_clips[(next_u64() as usize) % v2_clips.len()].clone();
                    let leader = v1_clips[(next_u64() as usize) % v1_clips.len()].clone();
                    if next_u64() % 3 == 0 {
                        Op::Detach {
                            clips: vec![follower],
                        }
                    } else {
                        Op::Attach {
                            clips: vec![follower],
                            to: leader,
                        }
                    }
                }
                17 => {
                    let from = f(((next_u64() % 8) * 12) as i64);
                    let to = from + f(12);
                    if next_u64() % 2 == 0 {
                        Op::Lift {
                            sequence: id("s1"),
                            from,
                            to,
                            tracks: Some(vec![id("V2")]),
                        }
                    } else {
                        Op::Extract {
                            sequence: id("s1"),
                            from,
                            to,
                            tracks: Some(vec![id("V1"), id("A1")]),
                        }
                    }
                }
                _ => {
                    let Some(clip) = pick_clip(&v1_clips, next_u64()) else {
                        continue;
                    };
                    Op::MaskAdd {
                        clip,
                        mask: Mask {
                            name: id(&format!("m{}", next_u64() % 5)),
                            shape: MaskShape::Rect([0.1, 0.1, 0.8, 0.8]),
                            mode: MaskMode::Add,
                            inverted: false,
                            params: Params::new(),
                        },
                        index: None,
                    }
                }
            };

            // Only retain ops that succeed individually on the reference model.
            if let Ok((next_ref, step_report)) =
                apply(&reference, catalog, std::slice::from_ref(&op))
            {
                reference = next_ref;
                ref_notes.extend(step_report.notes);
                accepted_ops.push(op);
            }
        }

        // Now replay the entire accepted sequence through one incremental `Steps` batch,
        // verifying `Steps::locate` matches `Project::locate` at every intermediate step.
        let mut steps = Steps::new(&start, catalog);
        for (i, op) in accepted_ops.iter().enumerate() {
            steps
                .step(op)
                .unwrap_or_else(|e| panic!("trial {trial} step {i} ({op:?}) failed: {e:?}"));
            let current = steps.project();
            for seq in &current.sequences {
                for track in &seq.tracks {
                    for clip in &track.clips {
                        assert_eq!(
                            steps.locate(clip.id.as_str()),
                            current.locate(clip.id.as_str()),
                            "trial {trial} step {i}: clip_index mismatch for `{}`",
                            clip.id
                        );
                    }
                }
            }
        }
        let (batched, batch_report) = steps
            .finish()
            .unwrap_or_else(|e| panic!("trial {trial} finish failed: {e:?}"));
        assert_eq!(
            batched, reference,
            "trial {trial}: batched Steps diverged from single-op reference"
        );
        assert_eq!(
            batch_report.notes, ref_notes,
            "trial {trial}: housekeeping notes diverged from single-op reference"
        );
    }
}

#[test]
fn relational_indexes_handle_dense_graphs_track_shifts_and_initial_broken_invariants() {
    use gauge_model::Transition;
    let catalog = Catalog::builtin();

    // 1. Pre-existing malformed project: singleton link, dangling parent, broken transition,
    //    and orphaned follower must be swept on step 1 identically to single-op `apply`.
    let mut malformed = scene();
    malformed.sequences[0].tracks[0].clips[0].link = Some(id("L_lone"));
    malformed.sequences[0].tracks[0].clips[0].parent = Some(id("ghost_parent"));
    malformed.sequences[0].tracks[0].clips[1].follows = Some(id("ghost_leader"));
    malformed.sequences[0].tracks[0]
        .transitions
        .push(Transition {
            id: id("t_broken"),
            from: id("c1"),
            to: id("ghost_clip"),
            fx: id("kernel.transition"),
            version: 1,
            duration: f(6),
            align: Align::Center,
            params: Params::new(),
        });
    let cleanup_ops = vec![
        Op::Set {
            clip: id("c1"),
            changes: vec![ClipChange::Name(Some("touched".into()))],
        },
        Op::AddTrack {
            sequence: id("s1"),
            id: id("V0"),
            kind: TrackKind::Video,
            index: Some(0),
        },
        Op::RemoveTrack {
            sequence: id("s1"),
            track: id("V0"),
        },
    ];
    let mut reference = malformed.clone();
    let mut ref_notes = Vec::new();
    for op in &cleanup_ops {
        let (next, rep) = apply(&reference, catalog, std::slice::from_ref(op)).unwrap();
        reference = next;
        ref_notes.extend(rep.notes);
    }
    let (batched, batch_report) = apply(&malformed, catalog, &cleanup_ops).unwrap();
    assert_eq!(batched, reference);
    assert_eq!(batch_report.notes, ref_notes);
    assert!(batched.sequences[0].tracks[0].transitions.is_empty());
    assert!(batched.sequences[0].tracks[0].clips[0].link.is_none());
    assert!(batched.sequences[0].tracks[0].clips[0].parent.is_none());
    assert!(batched.sequences[0].tracks[0].clips[1].follows.is_none());

    // 2. Dense relational graph: linked V1/A1 pairs, multi-hop followers & parents,
    //    adjacent transitions, track-index shift (AddTrack at 0), split retargeting,
    //    ripple_delete riders, refollow, and transition removal.
    let mut start = scene();
    start.sequences[0]
        .tracks
        .push(Track::new(id("V2"), TrackKind::Video));
    start.sequences[0]
        .tracks
        .push(Track::new(id("V3"), TrackKind::Video));
    let mut dense_ops = Vec::new();
    for i in 0..8 {
        let at = f(240 + i * 24);
        let new_media = |clip_id: &str| {
            let mut nc = NewClip::new(Content::Media {
                media: id("m1"),
                source_in: f(240 + i * 24),
                speed: Ratio::ONE.into(),
            });
            nc.id = Some(id(clip_id));
            nc
        };
        let new_shape = |clip_id: &str| {
            let mut nc = NewClip::new(Content::Generator {
                fx: id("shape"),
                version: 1,
                params: Params::new(),
            });
            nc.id = Some(id(clip_id));
            nc
        };
        dense_ops.push(Op::Overwrite {
            sequence: id("s1"),
            at,
            duration: f(24),
            targets: vec![
                (id("V1"), new_media(&format!("va{i}"))),
                (id("A1"), new_media(&format!("aa{i}"))),
            ],
        });
        dense_ops.push(Op::Overwrite {
            sequence: id("s1"),
            at,
            duration: f(24),
            targets: vec![(id("V2"), new_shape(&format!("f{i}")))],
        });
        dense_ops.push(Op::Attach {
            clips: vec![id(&format!("f{i}"))],
            to: id(&format!("va{i}")),
        });
        // Multi-hop parent chain: va{i} <- f{i}
        dense_ops.push(Op::Set {
            clip: id(&format!("f{i}")),
            changes: vec![ClipChange::Parent(Some(id(&format!("va{i}"))))],
        });
        if i % 2 == 0 {
            dense_ops.push(Op::Overwrite {
                sequence: id("s1"),
                at,
                duration: f(12),
                targets: vec![(id("V3"), new_shape(&format!("g{i}")))],
            });
            // Multi-hop follower + parent chain: g{i} -> f{i} -> va{i}
            dense_ops.push(Op::Attach {
                clips: vec![id(&format!("g{i}"))],
                to: id(&format!("f{i}")),
            });
            dense_ops.push(Op::Set {
                clip: id(&format!("g{i}")),
                changes: vec![ClipChange::Parent(Some(id(&format!("f{i}"))))],
            });
        }
        if i > 0 {
            dense_ops.push(Op::AddTransition {
                id: Some(id(&format!("tr{i}"))),
                from: id(&format!("va{}", i - 1)),
                to: id(&format!("va{i}")),
                fx: id("kernel.transition"),
                version: 1,
                duration: f(6),
                align: Align::Center,
                params: Params::new(),
            });
        }
    }
    // Shift track indices, split a clip with an outgoing transition & linked partner,
    // ripple-delete with riders, delete a followed+parented clip, move with followers,
    // and unlink/relink groups.
    dense_ops.extend([
        Op::AddTrack {
            sequence: id("s1"),
            id: id("V_pre"),
            kind: TrackKind::Video,
            index: Some(0),
        },
        Op::Split {
            clip: id("va1"),
            at: f(240 + 36),
            tail: Some(id("va1_tail")),
        },
        Op::SetTransition {
            id: id("tr2"),
            duration: Some(f(8)),
            align: None,
            params: vec![],
        },
        Op::RippleDelete {
            clips: vec![id("va3")],
        },
        Op::Delete {
            clips: vec![id("va5")],
        },
        Op::Move {
            clip: id("va7"),
            track: None,
            delta: f(24),
        },
        Op::Unlink {
            clips: vec![id("va6")],
        },
        Op::RemoveTrack {
            sequence: id("s1"),
            track: id("V_pre"),
        },
    ]);

    let mut reference = start.clone();
    let mut ref_notes = Vec::new();
    for (idx, op) in dense_ops.iter().enumerate() {
        let (next, rep) = apply(&reference, catalog, std::slice::from_ref(op))
            .unwrap_or_else(|e| panic!("ref step {idx} ({op:?}) failed: {e:?}"));
        reference = next;
        ref_notes.extend(rep.notes);
    }
    let (batched, batch_report) = apply(&start, catalog, &dense_ops).unwrap();
    assert_eq!(batched, reference);
    assert_eq!(batch_report.notes, ref_notes);
}

#[test]
fn incremental_indexes_handle_remove_sequence_ripple_followed_links_overlaps_and_duplicates() {
    use gauge_model::Transition;
    let catalog = Catalog::builtin();
    let make_seq = |seq_id: &str, name: &str| Sequence {
        buses: Vec::new(),
        id: id(seq_id),
        name: name.into(),
        rate: Rate::FPS_24,
        drop_frame: false,
        width: 1920,
        height: 1080,
        sample_rate: 48_000,
        color: Default::default(),
        start: Time::ZERO,
        metres: None,
        tracks: Vec::new(),
        markers: Vec::new(),
        world: None,
        warp: None,
        tempo: None,
    };

    // 1. RemoveSequence on empty s2 must not emit spurious refollow notes for live followers in s1.
    let mut two_seq = scene();
    two_seq.sequences[0]
        .tracks
        .push(Track::new(id("V2"), TrackKind::Video));
    let mut follower = Clip::new(
        id("fol1"),
        Content::Generator {
            fx: id("shape"),
            version: 1,
            params: Params::new(),
        },
        f(0),
        f(24),
    );
    follower.follows = Some(id("c1"));
    two_seq.sequences[0].tracks[3].clips.push(follower);
    let empty_s2 = make_seq("s2", "Empty");
    two_seq.sequences.push(empty_s2);
    let (after_rm_seq, rep_rm_seq) = apply(
        &two_seq,
        catalog,
        &[Op::RemoveSequence { sequence: id("s2") }],
    )
    .unwrap();
    assert!(
        rep_rm_seq.notes.is_empty(),
        "unexpected notes: {:?}",
        rep_rm_seq.notes
    );
    assert_eq!(after_rm_seq.clip("fol1").unwrap().follows, Some(id("c1")));

    // 2. RippleDelete removing both a leader (A) and a follower (F) whose leader (C) shifts:
    //    G (following F) must pick stand-in from F's pre-op start (X2), not post-shift start (X1).
    let mut rd_proj = Project::new("rd");
    rd_proj.media = scene().media;
    let mut s1 = make_seq("s1", "Main");
    let v1 = track(
        "V1",
        TrackKind::Video,
        vec![
            media_clip("A", "m1", 0, 0, 24, None),
            media_clip("C", "m1", 24, 24, 24, None),
        ],
    );
    let mut v2 = track(
        "V2",
        TrackKind::Video,
        vec![
            media_clip("X1", "m1", 0, 0, 24, None),
            media_clip("F", "m1", 24, 24, 24, None),
            media_clip("X2", "m1", 48, 48, 24, None),
        ],
    );
    v2.sync_locked = false;
    v2.clips[1].follows = Some(id("C"));
    let mut v3 = track(
        "V3",
        TrackKind::Video,
        vec![media_clip("G", "m1", 24, 24, 24, None)],
    );
    v3.sync_locked = false;
    v3.clips[0].follows = Some(id("F"));
    s1.tracks = vec![v1, v2, v3];
    rd_proj.sequences.push(s1);
    let (after_rd, _) = apply(
        &rd_proj,
        catalog,
        &[Op::RippleDelete {
            clips: vec![id("A"), id("F")],
        }],
    )
    .unwrap();
    assert_eq!(after_rd.clip("G").unwrap().follows, Some(id("X2")));

    // 3A. Op::Link with duplicate clip IDs must clear the singleton group and retire its ID.
    let s = scene();
    let (after_dup_link, _) = apply(
        &s,
        catalog,
        &[Op::Link {
            clips: vec![id("c1"), id("c1")],
            group: Some(id("L_dup")),
        }],
    )
    .unwrap();
    assert!(after_dup_link.clip("c1").unwrap().link.is_none());
    assert!(after_dup_link.retired.contains(&id("L_dup")));

    // 3B. Cross-sequence link group cleared per sequence when unlinking one partner in s2.
    let mut xseq = scene();
    let mut s2 = make_seq("s2", "Second");
    s2.tracks.push(track(
        "V1",
        TrackKind::Video,
        vec![
            media_clip("b1", "m1", 0, 0, 24, None),
            media_clip("b2", "m1", 24, 24, 24, None),
        ],
    ));
    xseq.sequences.push(s2);
    let (after_xseq, _) = apply(
        &xseq,
        catalog,
        &[
            Op::Link {
                clips: vec![id("b1"), id("b2")],
                group: Some(id("L1")),
            },
            Op::Unlink {
                clips: vec![id("b1")],
            },
        ],
    )
    .unwrap();
    assert!(after_xseq.clip("b2").unwrap().link.is_none());
    assert_eq!(after_xseq.clip("c1").unwrap().link, Some(id("L1")));

    // 4. Insert overlapping two adjacent followers on V1 breaks their transition immediately
    //    and drops `sorted_non_overlapping` before the overlap is later deleted.
    let mut ov = Project::new("ov");
    ov.media = scene().media;
    let mut ov_seq = make_seq("s1", "Main");
    let mut ov_v1 = track(
        "V1",
        TrackKind::Video,
        vec![
            media_clip("F1", "m1", 24, 24, 24, None),
            media_clip("F2", "m1", 48, 48, 24, None),
        ],
    );
    ov_v1.clips[0].follows = Some(id("M"));
    ov_v1.clips[1].follows = Some(id("M"));
    ov_v1.transitions.push(Transition {
        id: id("tr_f"),
        from: id("F1"),
        to: id("F2"),
        fx: id("kernel.transition"),
        version: 1,
        duration: f(6),
        align: Align::Center,
        params: Params::new(),
    });
    let mut ov_v2 = track(
        "V2",
        TrackKind::Video,
        vec![media_clip("M", "m1", 0, 0, 12, None)],
    );
    ov_v2.sync_locked = false;
    ov_seq.tracks = vec![ov_v1, ov_v2];
    ov.sequences.push(ov_seq);
    let mut nc = NewClip::new(Content::Media {
        media: id("m1"),
        source_in: f(0),
        speed: Ratio::ONE.into(),
    });
    nc.id = Some(id("N"));
    let (after_ov, rep_ov) = apply(
        &ov,
        catalog,
        &[
            Op::Insert {
                sequence: id("s1"),
                at: f(36),
                duration: f(24),
                targets: vec![(id("V1"), nc)],
            },
            Op::Delete {
                clips: vec![id("N")],
            },
        ],
    )
    .unwrap();
    assert!(after_ov.sequences[0].tracks[0].transitions.is_empty());
    assert!(
        rep_ov
            .notes
            .iter()
            .any(|n| n.contains("removed transition `tr_f`")),
        "expected transition removal note, got {:?}",
        rep_ov.notes
    );

    // 5. Duplicate-ID followers under `!unique_ids`: detaching the first `"F"` must not
    //    prevent the second `"F"` from being carried when `"A"` moves.
    let mut dup = Project::new("dup");
    dup.media = scene().media;
    let mut dup_seq = make_seq("s1", "Main");
    let dup_v1 = track(
        "V1",
        TrackKind::Video,
        vec![media_clip("A", "m1", 0, 0, 24, None)],
    );
    let mut dup_v2 = track(
        "V2",
        TrackKind::Video,
        vec![
            media_clip("F", "m1", 0, 0, 24, None),
            media_clip("F", "m1", 24, 24, 24, None),
        ],
    );
    dup_v2.clips[0].follows = Some(id("A"));
    dup_v2.clips[1].follows = Some(id("A"));
    dup_seq.tracks = vec![dup_v1, dup_v2];
    dup.sequences.push(dup_seq);
    let (after_dup, _) = apply(
        &dup,
        catalog,
        &[
            Op::Detach {
                clips: vec![id("F")],
            },
            Op::Move {
                clip: id("A"),
                track: None,
                delta: f(48),
            },
        ],
    )
    .unwrap();
    assert_eq!(after_dup.sequences[0].tracks[1].clips[1].start, f(72));

    // 6. RemoveTrack on an empty track holding a dangling transition must retire its ID.
    let mut tr_rm = scene();
    let mut empty_tr = Track::new(id("V_empty"), TrackKind::Video);
    empty_tr.transitions.push(Transition {
        id: id("tr_ghost"),
        from: id("c1"),
        to: id("c2"),
        fx: id("kernel.transition"),
        version: 1,
        duration: f(6),
        align: Align::Center,
        params: Params::new(),
    });
    tr_rm.sequences[0].tracks.push(empty_tr);
    let (after_tr_rm, _) = apply(
        &tr_rm,
        catalog,
        &[Op::RemoveTrack {
            sequence: id("s1"),
            track: id("V_empty"),
        }],
    )
    .unwrap();
    assert!(after_tr_rm.retired.contains(&id("tr_ghost")));
}

#[test]
fn audit_regressions_parent_cycle_linked_move_slide_and_replace_media_sync() {
    let catalog = Catalog::builtin();

    // 1. Pre-existing parent cycle in a corrupted document must not hang check_parent().
    let mut cyc = scene();
    cyc.sequences[0].tracks[0].clips[0].parent = Some(id("c2"));
    cyc.sequences[0].tracks[0].clips[1].parent = Some(id("c1"));
    let mut extra = Clip::new(
        id("c3"),
        Content::Generator {
            fx: id("solid"),
            version: 1,
            params: Params::new(),
        },
        f(96),
        f(24),
    );
    extra.parent = None;
    cyc.sequences[0].tracks[0].clips.push(extra);
    assert_eq!(
        rejects(
            &cyc,
            vec![Op::Set {
                clip: id("c3"),
                changes: vec![ClipChange::Parent(Some(id("c1")))],
            }]
        ),
        "clip.parent"
    );

    // 2. Linked clips moved onto the same target track must reject pairwise overlap.
    let mut linked_mv = scene();
    let mut v2 = Track::new(id("V2"), TrackKind::Video);
    let mut c_other = Clip::new(
        id("c_v2"),
        Content::Generator {
            fx: id("solid"),
            version: 1,
            params: Params::new(),
        },
        f(0),
        f(48),
    );
    c_other.link = Some(id("L1"));
    v2.clips.push(c_other);
    linked_mv.sequences[0].tracks.push(v2);
    assert_eq!(
        rejects(
            &linked_mv,
            vec![Op::Move {
                clip: id("c_v2"),
                track: Some(id("V1")),
                delta: f(0),
            }]
        ),
        "move.collision"
    );

    // 3. Op::Slide on two adjacent linked clips on the same track must succeed without self-collision.
    let mut slide_proj = scene();
    slide_proj.sequences[0].tracks[0].clips = vec![
        media_clip("c0", "m1", 100, 0, 48, None),
        media_clip("c1", "m1", 200, 48, 24, Some("LS")),
        media_clip("c2", "m1", 300, 72, 24, Some("LS")),
        media_clip("c3", "m1", 400, 96, 48, None),
    ];
    slide_proj.sequences[0].tracks[1].clips.clear();
    let (slid, _) = apply(
        &slide_proj,
        catalog,
        &[Op::Slide {
            clip: id("c1"),
            delta: f(12),
        }],
    )
    .expect("adjacent linked clips on same track must slide together");
    let v1 = &slid.sequences[0].tracks[0].clips;
    assert_eq!(v1[0].duration, f(60));
    assert_eq!(v1[1].start, f(60));
    assert_eq!(v1[2].start, f(84));
    assert_eq!(v1[3].start, f(108));

    // 4. Op::ReplaceMedia preserves existing sync metadata when replacement leaves sync=None.
    let mut sync_proj = scene();
    sync_proj.media[0].sync = Some(gauge_model::Synced {
        with: id("m1"),
        at: f(4),
    });
    let mut repl = camera_take(2400, true, true);
    assert!(repl.sync.is_none());
    repl.path = "updated.mov".to_owned();
    let (replaced, _) = apply(&sync_proj, catalog, &[Op::ReplaceMedia(repl)]).unwrap();
    assert_eq!(replaced.media[0].sync, sync_proj.media[0].sync);
}

#[test]
fn kernel_stdlib_validation_rejects_unknown_and_wrong_kind() {
    let catalog = Catalog::builtin();
    let mut bad_typo = scene();
    let mut params = gauge_model::Params::new();
    params.insert(
        "stdlib".into(),
        Param::Static(Value::Text("optics.depth_fogg".into())),
    );
    bad_typo.sequences[0].tracks[0].clips[0]
        .effects
        .push(gauge_model::Effect {
            fx: id("kernel.fx"),
            version: 1,
            enabled: true,
            params,
        });
    let diags = validate(&bad_typo, catalog);
    let err = diags
        .iter()
        .find(|d| d.code == "kernel.stdlib_unknown")
        .expect("unknown stdlib must fail validation");
    assert!(
        err.message.contains("optics.depth_fog"),
        "expected typo suggestion in: {}",
        err.message
    );

    let mut wrong_kind = scene();
    let mut tr_params = gauge_model::Params::new();
    tr_params.insert(
        "stdlib".into(),
        Param::Static(Value::Text("transition.dissolve".into())),
    );
    wrong_kind.sequences[0].tracks[0].clips[0]
        .effects
        .push(gauge_model::Effect {
            fx: id("kernel.fx"),
            version: 1,
            enabled: true,
            params: tr_params,
        });
    let diags2 = validate(&wrong_kind, catalog);
    assert!(
        diags2.iter().any(|d| d.code == "kernel.stdlib_kind"),
        "transition stdlib on kernel.fx must fail with kernel.stdlib_kind: {diags2:?}"
    );
}

#[test]
fn phase4_validation_and_channel_ops() {
    let catalog = Catalog::builtin();
    let mut base = scene();
    let bus_id = id("B1");
    let seq_id = id("s1");
    let a1 = id("A1");
    let v1 = id("V1");

    // 1. Add bus, configure sequence tempo + warp, audio track solo/params, track fx, and track/bus sends.
    let warp = gauge_model::TimeWarp::piecewise(
        vec![
            gauge_model::WarpKnot::new(Time::ZERO, Time::ZERO, gauge_model::WarpInterp::Linear),
            gauge_model::WarpKnot::new(f(24), f(12), gauge_model::WarpInterp::Smoothstep),
        ],
        1.0,
        1.0,
    )
    .unwrap();
    let mut ak_params = Params::new();
    ak_params.insert(
        "code".into(),
        Param::Static(Value::Text("vec2(left, right)".into())),
    );
    let audio_fx = gauge_model::Effect {
        fx: id("audio.kernel"),
        version: 1,
        enabled: true,
        params: ak_params,
    };
    let (after, _) = apply(
        &base,
        catalog,
        &[
            Op::AddBus {
                sequence: seq_id.clone(),
                bus: gauge_model::Bus::new(bus_id.clone()),
            },
            Op::SetSequence {
                sequence: seq_id.clone(),
                change: SequenceChange {
                    tempo: Some(Some(gauge_model::TempoSpec::constant(128.0))),
                    warp: Some(Some(warp.clone())),
                    ..SequenceChange::default()
                },
            },
            Op::SetTrack {
                sequence: seq_id.clone(),
                track: a1.clone(),
                change: TrackChange {
                    solo: Some(true),
                    params: vec![("gain".into(), Some(Param::Static(Value::Number(-3.0))))],
                    ..TrackChange::default()
                },
            },
            Op::TrackFx {
                sequence: seq_id.clone(),
                track: a1.clone(),
                change: gauge_model::BusFx::Add {
                    effect: audio_fx.clone(),
                    index: None,
                },
            },
            Op::SetSend {
                sequence: seq_id.clone(),
                target: gauge_model::SendTarget::Track(a1.clone()),
                change: gauge_model::SendChange::Set(gauge_model::AudioSend {
                    to: bus_id.clone(),
                    level: Param::Static(Value::Number(-6.0)),
                    pre_fader: true,
                }),
            },
        ],
    )
    .expect("phase 4 sequence/track/send/fx ops should apply cleanly");
    assert!(validate(&after, catalog).iter().all(|d| !d.is_error()));
    let seq = &after.sequences[0];
    assert_eq!(seq.tempo, Some(gauge_model::TempoSpec::constant(128.0)));
    assert_eq!(seq.warp, Some(warp));
    let track_a1 = seq.track("A1").unwrap();
    assert!(track_a1.solo);
    assert_eq!(
        track_a1.params.get("gain"),
        Some(&Param::Static(Value::Number(-3.0)))
    );
    assert_eq!(track_a1.effects.len(), 1);
    assert_eq!(track_a1.sends.len(), 1);
    assert!(track_a1.sends[0].pre_fader);

    // 2. Non-audio tracks reject solo, audio params, and track effects.
    let mut bad_video = after.clone();
    bad_video.sequences[0].tracks[0].solo = true;
    bad_video.sequences[0].tracks[0]
        .params
        .insert("gain".into(), Param::Static(Value::Number(-1.0)));
    bad_video.sequences[0].tracks[0].effects.push(audio_fx);
    let video_errs: Vec<_> = validate(&bad_video, catalog)
        .into_iter()
        .filter(|d| d.is_error())
        .map(|d| d.code)
        .collect();
    assert!(
        video_errs.iter().filter(|c| **c == "bus.track").count() >= 3,
        "{video_errs:?}"
    );
    let _ = v1;

    // 3. Invalid warp, unknown audio.world_mic emitter, empty audio.kernel code, and bad expr track ref.
    let mut broken = after.clone();
    broken.sequences[0].warp = Some(gauge_model::TimeWarp::Piecewise {
        knots: vec![
            gauge_model::WarpKnot::new(f(12), f(12), gauge_model::WarpInterp::Linear),
            gauge_model::WarpKnot::new(f(12), f(24), gauge_model::WarpInterp::Linear),
        ],
        before_rate: 1.0,
        after_rate: 1.0,
    });
    let mut wm_params = Params::new();
    wm_params.insert(
        "emitter".into(),
        Param::Static(Value::Text("ghost_clip".into())),
    );
    broken.sequences[0].tracks[1]
        .effects
        .push(gauge_model::Effect {
            fx: id("audio.world_mic"),
            version: 1,
            enabled: true,
            params: wm_params,
        });
    let mut empty_ak = Params::new();
    empty_ak.insert("code".into(), Param::Static(Value::Text("   ".into())));
    broken.sequences[0].buses[0]
        .effects
        .push(gauge_model::Effect {
            fx: id("audio.kernel"),
            version: 1,
            enabled: true,
            params: empty_ak,
        });
    broken.sequences[0].tracks[1].sends[0].level =
        Param::Expr(gauge_model::expr::Expression::parse("audio(NO_SUCH_TRACK)").unwrap());
    let codes: Vec<_> = validate(&broken, catalog)
        .into_iter()
        .filter(|d| d.is_error())
        .map(|d| d.code)
        .collect();
    for expected in [
        "warp.invalid",
        "audio.emitter_unknown",
        "kernel.code_empty",
        "track.read",
    ] {
        assert!(
            codes.contains(&expected),
            "missing `{expected}` in {codes:?}"
        );
    }

    // 4. gen=mesh@1 file accepts .usda and .gvdb in addition to .glb/.gltf.
    for ext in ["assets/stage.usda", "assets/smoke.gvdb"] {
        let mut p = base.clone();
        let mut gp = Params::new();
        gp.insert("file".into(), Param::Static(Value::Text(ext.into())));
        p.sequences[0].tracks[0].clips.push(Clip::new(
            id("m_ext"),
            Content::Generator {
                fx: id("mesh"),
                version: 1,
                params: gp,
            },
            f(100),
            f(24),
        ));
        let errs: Vec<_> = validate(&p, catalog)
            .into_iter()
            .filter(|d| d.is_error())
            .collect();
        assert!(errs.is_empty(), "`{ext}` should validate cleanly: {errs:?}");
    }
    base.retired.clear();
}
