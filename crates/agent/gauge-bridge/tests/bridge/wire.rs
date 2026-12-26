//! The bridge's commands and events as JSON: what the editor was sent reads as events that
//! write the very same text, a command or event written reads back as itself, an event this
//! build does not know reads as one to ignore, and an edit's parameter value, whatever JSON it
//! was written as, writes back the text it was read from.

use gauge_bridge::event::{
    AgentState, AgentUpdate, CaptionsExport, ConnectionStatus, ConversationSummary, ErrorCode,
    ErrorEvent, Export, ExportStatus, InteractionKind, InteractionMarker, ListedModel,
    MeterReading, Preview, PreviewSide, PreviewStatus, QueuedRender, RenderCodec, RenderExport,
    RenderQuality, RenderStatus, Snapshot, TimelineView, ToolState, ViewObserverCut,
    ViewOutputGraph, ViewOutputKernelOp, ViewOutputOverlay, ViewWorld,
};
use gauge_bridge::{AgentSettings, Command, Event, Mode};
use gauge_model::{Content, Interp, Param, Rgba, Time, Value};
use gauge_runtime::EditParam;
use proptest::collection::{btree_map, vec};
use proptest::option;
use proptest::prelude::*;
use proptest::sample::select;
use serde_json::{json, Value as Json};
use std::collections::BTreeSet;

/// One event of each kind (and of each status the session gave) the editor was sent in a
/// recorded session, as it got them, with the recording machine's paths and names made
/// neutral, less the kinds and fields this version of the wire no longer has.
const SAMPLES: &str = include_str!("wire_samples.jsonl");

#[test]
fn what_the_editor_was_sent_reads_as_events_that_write_the_same_text() {
    for line in SAMPLES.lines() {
        let event: Event =
            serde_json::from_str(line).unwrap_or_else(|error| panic!("{error}: {line}"));
        assert_ne!(event, Event::Unknown, "{line}");
        let written = gauge_protocol::canonical_json(&serde_json::to_value(&event).unwrap());
        assert_eq!(serde_json::to_string(&written).unwrap(), line);
    }
}

#[test]
fn an_event_this_build_does_not_know_reads_as_one_to_ignore() {
    for newer in [
        json!({"type": "from_a_newer_gauge"}),
        json!({"type": "from_a_newer_gauge", "status": "ready", "items": [1, 2]}),
    ] {
        assert_eq!(
            serde_json::from_value::<Event>(newer.clone()).unwrap(),
            Event::Unknown,
            "{newer}"
        );
    }
}

#[test]
fn a_snapshot_reads_past_what_an_older_gauged_wrote_that_nothing_here_reads() {
    // `reviewRevision`: what a gauged with review notes wrote, and a journal's receipt may still
    // carry. The snapshot reads as it does without it.
    let plain = json!({"type": "state", "snapshot": {"document": "gauge 1\n", "revision": 4}});
    let mut older = plain.clone();
    older["snapshot"]["reviewRevision"] = json!(7);
    let read: Event = serde_json::from_value(older).unwrap();
    assert_eq!(read, serde_json::from_value::<Event>(plain).unwrap());
    assert!(matches!(&read, Event::State { snapshot } if snapshot.revision == 4));
}

#[test]
fn a_world_output_graph_and_unknown_legacy_fields_read_cleanly() {
    let event = json!({"type": "state", "snapshot": {"timeline": {
        "duration": 2.0,
        "properties": {"video": []},
        "maskProperties": [],
        "markers": [{"id": "m1", "time": 0.5}],
        "world": {
            "frame": "metric_y_up",
            "seconds": 2.0,
            "sensors": ["cam0"],
            "output": {
                "cuts": [{"id": "c1", "observerId": "cam0", "outStart": 0.0, "duration": 2.0, "worldStart": 0.0, "timeScale": 1.0, "opacity": 1.0}],
                "opticalOps": [{"id": "f1", "kind": "grade.filmic", "mix": 1.0, "opacity": 1.0, "enabled": true}],
                "audioOps": [{"id": "a1", "kind": "audio.limiter", "mix": 1.0, "opacity": 1.0, "enabled": true}],
                "overlays": [{"id": "t1", "kind": "title", "stage": "post_grade", "start": 0.0, "duration": 1.0, "text": "Hi", "rectNorm": [0.0, 0.0, 1.0, 1.0], "opacity": 1.0, "enabled": true}]
            }
        }
    }}});
    let Event::State { snapshot } = serde_json::from_value(event).unwrap() else {
        panic!("not a state");
    };
    let timeline = snapshot.timeline;
    assert!(timeline.has_world_program());
    assert!(timeline.has_clips());
    let output = timeline.world.as_ref().unwrap().output.as_ref().unwrap();
    assert_eq!(output.cuts.len(), 1);
    assert_eq!(output.optical_ops.len(), 1);
    assert_eq!(output.audio_ops.len(), 1);
    assert_eq!(output.overlays.len(), 1);
}

proptest! {
    #[test]
    fn an_event_written_reads_back_as_itself_and_writes_the_same_json(event in event()) {
        let written = serde_json::to_string(&event).unwrap();
        let read: Event = serde_json::from_str(&written).unwrap();
        prop_assert_eq!(&read, &event);
        prop_assert_eq!(serde_json::to_string(&read).unwrap(), written);
    }

    #[test]
    fn a_command_written_reads_back_as_itself_and_writes_the_same_json(command in command()) {
        let written = serde_json::to_string(&command).unwrap();
        let read: Command = serde_json::from_str(&written).unwrap();
        let value: serde_json::Value = serde_json::from_str(&written).unwrap();
        prop_assert_eq!(value["type"].as_str(), Some(command.kind()));
        prop_assert_eq!(&read, &command);
        prop_assert_eq!(serde_json::to_string(&read).unwrap(), written);
    }

    /// The editor asks for a chat's mode by the name the person's own file gives it: each of
    /// the three is written as that name and read back as itself, a turn that names none
    /// leaves it to the file, and a name that is none of them asks, never lets more through.
    #[test]
    fn a_chat_turn_names_its_mode_as_the_file_does_and_any_other_name_asks(name in "[a-z-]{0,14}") {
        let read = |turn: Json| match serde_json::from_value(turn) {
            Ok(Command::Agent { permissions, .. }) => permissions,
            other => panic!("not a chat turn: {other:?}"),
        };
        let turn =
            |permissions: Json| read(json!({"type": "agent", "text": "cut it", "permissions": permissions}));
        for mode in [Mode::Ask, Mode::AcceptEdits, Mode::Auto] {
            prop_assert_eq!(turn(json!(mode.name())), Some(mode));
            let written = serde_json::to_value(Command::Agent {
                text: "cut it".into(),
                focus: None,
                conversation: None,
                at: None,
                permissions: Some(mode),
                settings: AgentSettings::default(),
            })
            .unwrap();
            prop_assert_eq!(&written["permissions"], &json!(mode.name()));
        }
        prop_assert_eq!(turn(Json::Null), None);
        prop_assert_eq!(read(json!({"type": "agent", "text": "cut it"})), None);
        prop_assume!(!["ask", "accept-edits", "auto"].contains(&name.as_str()));
        prop_assert_eq!(turn(json!(name)), Some(Mode::Ask));
    }

    /// gauged journals a typed edit by its text and checks a retried request against it, so a
    /// parameter's value reads into an `EditParam` that writes the very text it came as: one
    /// value, `null`, keys as they write themselves, keys written as gauged has also always read
    /// them (`at` as `24.0`, no `interp`, fields beside), and what gauged refuses.
    #[test]
    fn a_parameter_value_reads_as_a_type_that_writes_the_text_it_came_as(json in param_json()) {
        let written = serde_json::to_string(&json).unwrap();
        let read: EditParam = serde_json::from_str(&written).unwrap();
        prop_assert_eq!(serde_json::to_string(&read).unwrap(), written);
    }

    /// The editor draws and inspects a keyed parameter at the playhead from the timeline view
    /// alone, so what it reads there is what gauged's model renders: on each key, and between.
    #[test]
    fn a_keyed_parameter_reads_at_any_moment_as_the_model_works_it_out(
        opacity in vec((1i64..20, 0u8..=100, interp()), 1..6),
        fill in vec((1i64..20, any::<[u8; 3]>(), interp()), 1..6),
        between in vec(-0.5f64..8.0, 0..12),
    ) {
        let spaced = |keys: Vec<(i64, String)>| {
            let mut frame = 0;
            keys.into_iter()
                .map(|(gap, key)| {
                    let at = format!("{frame}f:{key}");
                    frame += gap;
                    at
                })
                .collect::<Vec<_>>()
        };
        let opacity = spaced(
            opacity
                .into_iter()
                .map(|(gap, level, interp)| (gap, format!("{}:{interp}", f64::from(level) / 100.0)))
                .collect(),
        );
        let fill = spaced(
            fill.into_iter()
                .map(|(gap, [r, g, b], interp)| (gap, format!("#{r:02x}{g:02x}{b:02x}:{interp}")))
                .collect(),
        );
        let document = format!(
            "gauge 1\nproject name=\"Keys\"\nsequence s1 rate=30 size=64x36\n  track V1 video\n    \
             clip g1 gen=shape@1 at=0f dur=240f\n      set opacity={{{}}} fill={{{}}}\n",
            opacity.join(" "),
            fill.join(" "),
        );
        let project = gauge_runtime::parse_document(&document).expect("a document");
        let model = project.clip("g1").expect("its clip");
        let Content::Generator { params, .. } = &model.content else {
            panic!("not a generator");
        };
        let view = gauge_runtime::proposal_timeline_view(&document, "").expect("its view");
        let shown = &view.tracks[0].clips[0];
        for (name, param) in [("opacity", &model.props["opacity"]), ("fill", &params["fill"])] {
            let Param::Animated(keys) = param else {
                panic!("{name} is not keyed");
            };
            let times = keys
                .iter()
                .map(|key| key.at)
                .chain(between.iter().filter_map(|seconds| Time::from_seconds(*seconds)));
            for at in times {
                let read = shown.props[name].value_at(at.seconds());
                match param.value_at(at) {
                    Value::Number(number) => {
                        let read = read.as_f64().expect("a number");
                        prop_assert!((read - number).abs() < 1e-9, "{name} at {at:?}: {read} for {number}");
                    }
                    Value::Color(color) => {
                        let read = read.as_str().and_then(Rgba::parse).expect("a color");
                        let apart = [read.r.abs_diff(color.r), read.g.abs_diff(color.g),
                            read.b.abs_diff(color.b), read.a.abs_diff(color.a)];
                        // A channel halfway between two may round either way.
                        prop_assert!(apart.iter().all(|apart| *apart <= 1), "{name} at {at:?}: {read} for {color}");
                    }
                    other => panic!("{name} came to {other:?}"),
                }
            }
        }
    }
}

/// How a keyframe eases to the next, as a document writes it: by name, or a curve's handles.
fn interp() -> impl Strategy<Value = String> {
    prop_oneof![
        select(vec!["linear", "hold", "ease-in", "ease-out", "ease"]).prop_map(str::to_owned),
        (0u8..=100, -100i16..=200, 0u8..=100, -100i16..=200).prop_map(|(x1, y1, x2, y2)| {
            let unit = |value: f64| value / 100.0;
            format!(
                "{},{},{},{}",
                unit(f64::from(x1)),
                unit(f64::from(y1)),
                unit(f64::from(x2)),
                unit(f64::from(y2))
            )
        }),
    ]
}

/// Seconds, levels and progress: whole ones, which stay floats, and any other finite one.
fn number() -> impl Strategy<Value = f64> {
    prop_oneof![
        (-100_000_i32..100_000).prop_map(f64::from),
        proptest::num::f64::NORMAL | proptest::num::f64::ZERO,
    ]
}

fn text() -> impl Strategy<Value = String> {
    any::<String>()
}

fn some_text() -> impl Strategy<Value = Option<String>> {
    option::of(text())
}

fn event() -> impl Strategy<Value = Event> {
    prop_oneof![
        (number(), number(), any::<u64>()).prop_map(|(position, duration, dropped)| {
            Event::Clock {
                position,
                duration,
                dropped,
            }
        }),
        any::<bool>().prop_map(|playing| Event::Playback { playing }),
        text().prop_map(|text| Event::Caption { text }),
        Just(Event::ViewerReset),
        meter(),
        error(),
        (
            select(vec![
                ConnectionStatus::Connecting,
                ConnectionStatus::Ready,
                ConnectionStatus::Disconnected,
            ]),
            some_text(),
        )
            .prop_map(|(status, message)| Event::Connection { status, message }),
        preview(),
        export(),
        vec(conversation(), 0..4).prop_map(|items| Event::Conversations { items }),
        agent(),
        vec(queued_render(), 0..4).prop_map(|jobs| Event::RenderQueue { jobs }),
        (text(), any::<u32>(), text()).prop_map(|(media, take, line)| Event::MediaMaking {
            media,
            take,
            line,
        }),
        state(),
        models(),
        interactions(),
    ]
}

fn interactions() -> impl Strategy<Value = Event> {
    let kind = select(vec![
        InteractionKind::Contact3d,
        InteractionKind::ZSwap,
        InteractionKind::ScreenOverlap,
    ]);
    let marker = (
        kind,
        number(),
        number(),
        number(),
        vec(text(), 0..3),
        option::of([number(), number()]),
        any::<bool>(),
        text(),
    )
        .prop_map(
            |(kind, start_sec, end_sec, peak_sec, clips, screen_xy, penetrates, note)| {
                InteractionMarker {
                    kind,
                    start_sec,
                    end_sec,
                    peak_sec,
                    clips,
                    screen_xy,
                    penetrates,
                    note,
                }
            },
        );
    (any::<u64>(), vec(marker, 0..3))
        .prop_map(|(revision, markers)| Event::Interactions { revision, markers })
}

/// A snapshot whose timeline carries a Layer-P World + Layer-E OutputGraph summary.
fn state() -> impl Strategy<Value = Event> {
    (
        text(),
        option::of(number()),
        vec(text(), 0..3),
        any::<bool>(),
    )
        .prop_map(|(frame, seconds, sensors, enabled)| Event::State {
            snapshot: Box::new(Snapshot {
                timeline: TimelineView {
                    world: Some(ViewWorld {
                        frame,
                        seconds,
                        domains: 1,
                        sensors,
                        lights: 1,
                        media_sources: 0,
                        annotations: 0,
                        output: Some(ViewOutputGraph {
                            cuts: vec![ViewObserverCut {
                                id: "c1".into(),
                                observer_id: "cam0".into(),
                                layer: 0,
                                out_start: 0.0,
                                duration: 2.0,
                                world_start: 0.0,
                                time_scale: 1.0,
                                audio_observer_id: None,
                                audio_offset: 0.0,
                                transition: None,
                                transition_duration: 0.0,
                                blend: None,
                                opacity: 1.0,
                            }],
                            optical_ops: vec![ViewOutputKernelOp {
                                id: "op1".into(),
                                kind: "grade.filmic".into(),
                                op: None,
                                code: None,
                                asset_path: None,
                                params: Default::default(),
                                mix: 1.0,
                                opacity: 1.0,
                                blend: None,
                                enabled,
                            }],
                            audio_ops: vec![ViewOutputKernelOp {
                                id: "a1".into(),
                                kind: "audio.limiter".into(),
                                op: None,
                                code: None,
                                asset_path: None,
                                params: Default::default(),
                                mix: 1.0,
                                opacity: 1.0,
                                blend: None,
                                enabled,
                            }],
                            overlays: vec![ViewOutputOverlay {
                                id: "t1".into(),
                                kind: "title".into(),
                                stage: "post_grade".into(),
                                z_order: 0,
                                start: 0.0,
                                duration: 1.0,
                                text: Some("Title".into()),
                                asset_path: None,
                                rect_norm: [0.0, 0.0, 1.0, 1.0],
                                opacity: 1.0,
                                blend: None,
                                enabled,
                            }],
                            annotations: 0,
                        }),
                    }),
                    ..TimelineView::default()
                },
                ..Snapshot::default()
            }),
        })
}

/// Values under names of `names`, as what a model takes says them.
fn said(
    names: Vec<&'static str>,
) -> impl Strategy<Value = serde_json::Map<String, serde_json::Value>> {
    btree_map(
        select(names),
        text().prop_map(serde_json::Value::from),
        0..3,
    )
    .prop_map(|said| {
        said.into_iter()
            .map(|(name, value)| (name.to_owned(), value))
            .collect()
    })
}

/// The person's models as `look` lists them, with what their file says of each under names
/// of its own (none of them one the listing names itself).
fn models() -> impl Strategy<Value = Event> {
    let model = (
        (text(), some_text(), some_text()),
        (option::of(number()), option::of(number())),
        (option::of(vec(text(), 0..3)), said(vec!["steps", "cfg"])),
        (said(vec!["style", "seed", "license"]), some_text()),
    )
        .prop_map(
            |((name, about, size), (rate, seconds), (reads, more), (other, guide))| ListedModel {
                name,
                about,
                size,
                rate,
                seconds,
                reads,
                more,
                other,
                guide,
            },
        );
    (text(), any::<bool>(), vec(model, 0..3), some_text()).prop_map(
        |(file, exists, models, error)| Event::Models {
            file,
            exists,
            models,
            error,
        },
    )
}

fn meter() -> impl Strategy<Value = Event> {
    (
        option::of([number(), number()]),
        option::of([number(), number()]),
        option::of(number()),
        option::of(number()),
        option::of(number()),
    )
        .prop_map(|(peak, rms, momentary, short_term, at)| {
            Event::Meter(MeterReading {
                peak,
                rms,
                momentary,
                short_term,
                at,
            })
        })
}

/// A refusal's code: one of the names this build has, or any other (a newer gauged's).
fn code() -> impl Strategy<Value = ErrorCode> {
    prop_oneof![
        select(vec![
            "REVISION_CONFLICT",
            "CANCELLED",
            "INVALID_RENDER_OUTPUT"
        ])
        .prop_map(ErrorCode::from_name),
        text().prop_map(|name| ErrorCode::from_name(&name)),
    ]
}

fn error() -> impl Strategy<Value = Event> {
    (
        text(),
        option::of(code()),
        some_text(),
        some_text(),
        some_text(),
        some_text(),
        some_text(),
    )
        .prop_map(|(message, code, command, job_id, media, format, why)| {
            Event::Error(ErrorEvent {
                message,
                why,
                code,
                command: command.map(|name| gauge_bridge::CommandName::from_name(&name)),
                job_id,
                media,
                format,
            })
        })
}

fn preview() -> impl Strategy<Value = Event> {
    (
        select(vec![
            PreviewStatus::Ready,
            PreviewStatus::Live,
            PreviewStatus::Required,
            PreviewStatus::Unavailable,
            PreviewStatus::Running,
            PreviewStatus::Completed,
            PreviewStatus::Failed,
            PreviewStatus::Stopped,
            PreviewStatus::Exited,
        ]),
        some_text(),
        option::of(select(vec![PreviewSide::Committed, PreviewSide::Proposed])),
        some_text(),
        option::of(number()),
        some_text(),
    )
        .prop_map(|(status, proposal_id, side, path, progress, message)| {
            Event::Preview(Preview {
                status,
                proposal_id,
                side,
                path,
                progress,
                message,
            })
        })
}

fn export_status() -> impl Strategy<Value = ExportStatus> {
    select(vec![
        ExportStatus::Queued,
        ExportStatus::Running,
        ExportStatus::Completed,
        ExportStatus::Failed,
        ExportStatus::Cancelled,
    ])
}

/// What a render is made for: as gauged names it, or any other name (a newer gauged's), or
/// none.
fn quality() -> impl Strategy<Value = Option<RenderQuality>> {
    option::of(prop_oneof![
        select(vec!["preview", "full", "review", "master"]).prop_map(RenderQuality::from_name),
        text().prop_map(|name| RenderQuality::from_name(&name)),
    ])
}

/// A render's codec: as gauged names it, or any other name, or none.
fn codec() -> impl Strategy<Value = Option<RenderCodec>> {
    option::of(prop_oneof![
        select(vec!["h264", "hevc", "hevc_hdr", "prores_hq"]).prop_map(RenderCodec::from_name),
        text().prop_map(|name| RenderCodec::from_name(&name)),
    ])
}

fn export() -> impl Strategy<Value = Event> {
    let render = (
        export_status(),
        text(),
        text(),
        some_text(),
        number(),
        quality(),
        codec(),
        some_text(),
        some_text(),
    )
        .prop_map(
            |(status, job_id, name, path, progress, quality, codec, sequence, message)| {
                Export::Render(RenderExport {
                    status,
                    job_id,
                    name,
                    path,
                    progress,
                    quality,
                    codec,
                    sequence,
                    message,
                })
            },
        );
    let captions = (
        export_status(),
        text(),
        text(),
        some_text(),
        option::of(number()),
        some_text(),
    )
        .prop_map(|(status, kind, format, path, progress, message)| {
            Export::Captions(CaptionsExport {
                status,
                kind,
                format,
                path,
                progress,
                message,
            })
        });
    prop_oneof![render, captions].prop_map(Event::Export)
}

fn conversation() -> impl Strategy<Value = ConversationSummary> {
    (
        text(),
        text(),
        text(),
        text(),
        any::<bool>(),
        any::<usize>(),
    )
        .prop_map(
            |(id, title, created, updated, archived, count)| ConversationSummary {
                id,
                title,
                created,
                updated,
                archived,
                count,
            },
        )
}

fn agent() -> impl Strategy<Value = Event> {
    let tool_state = select(vec![ToolState::Running, ToolState::Done, ToolState::Failed]);
    let update = prop_oneof![
        text().prop_map(|text| AgentUpdate::Delta { text }),
        text().prop_map(|text| AgentUpdate::Thinking { text }),
        (text(), option::of(number())).prop_map(|(text, at)| AgentUpdate::Steered { text, at }),
        text().prop_map(|text| AgentUpdate::Status { text }),
        (text(), tool_state, text(), option::of(any::<bool>())).prop_map(
            |(id, state, text, rendered)| AgentUpdate::Tool {
                id,
                state,
                text,
                rendered,
            }
        ),
        text().prop_map(|text| AgentUpdate::Done { text }),
    ];
    let state = select(vec![
        AgentState::Running,
        AgentState::AwaitingReview,
        AgentState::Aborted,
        AgentState::Completed,
        AgentState::Failed,
    ]);
    prop_oneof![
        update.prop_map(Event::Agent),
        (state, some_text()).prop_map(|(state, message)| Event::AgentState { state, message }),
        any::<bool>().prop_map(|busy| Event::AgentBusy { busy }),
    ]
}

/// Where a render job stands: as gauged names it, or any other name (a newer gauged's).
fn render_status() -> impl Strategy<Value = RenderStatus> {
    prop_oneof![
        select(vec![
            "queued",
            "running",
            "completed",
            "failed",
            "cancelled"
        ])
        .prop_map(RenderStatus::from_name),
        text().prop_map(|name| RenderStatus::from_name(&name)),
    ]
}

fn queued_render() -> impl Strategy<Value = QueuedRender> {
    (
        text(),
        text(),
        quality(),
        codec(),
        some_text(),
        render_status(),
        number(),
        some_text(),
        some_text(),
    )
        .prop_map(
            |(job_id, name, quality, codec, sequence, status, progress, output_path, error)| {
                QueuedRender {
                    job_id,
                    name,
                    quality,
                    codec,
                    sequence,
                    status,
                    progress,
                    output_path,
                    error,
                }
            },
        )
}

fn command() -> impl Strategy<Value = Command> {
    prop_oneof![
        (number(), any::<bool>()).prop_map(|(position, scrub)| Command::Seek { position, scrub }),
        Just(Command::Play),
        Just(Command::Pause),
        (proptest::num::f32::NORMAL | proptest::num::f32::ZERO)
            .prop_map(|value| Command::Volume { value }),
        any::<u64>().prop_map(|revision| Command::Undo { revision }),
        any::<u64>().prop_map(|revision| Command::Redo { revision }),
        (text(), any::<u64>()).prop_map(|(proposal_id, revision)| Command::Accept {
            proposal_id,
            revision,
        }),
        (text(), any::<u64>()).prop_map(|(proposal_id, revision)| Command::Reject {
            proposal_id,
            revision,
        }),
        text().prop_map(|pass| Command::ViewerPass { pass }),
        Just(Command::Interactions),
    ]
}

/// A number (whole, or a float), a bool, or a text.
fn one_value() -> impl Strategy<Value = Json> {
    prop_oneof![
        any::<i64>().prop_map(Json::from),
        number().prop_map(Json::from),
        any::<bool>().prop_map(Json::from),
        text().prop_map(Json::from),
    ]
}

/// What a parameter's value may come as: anything a typed op's value could hold, and keys
/// written each of the ways a client has written them, or gauged refuses them.
fn param_json() -> impl Strategy<Value = Json> {
    let at = prop_oneof![
        any::<i64>().prop_map(Json::from),
        any::<u64>().prop_map(Json::from),
        (-1000i32..1000).prop_map(|frames| Json::from(f64::from(frames))),
        number().prop_map(Json::from),
        Just(json!("1s")),
        Just(Json::Null),
    ];
    let interp = prop_oneof![
        interp().prop_map(Json::from),
        Just(json!("0.250,0.1,0.75,0.90")),
        Just(json!("wobble")),
        Just(json!(3)),
        Just(Json::Null),
    ];
    let key = (
        option::of(at),
        option::of(one_value()),
        option::of(interp),
        option::of(one_value()),
        any::<bool>(),
    )
        .prop_map(|(at, value, interp, beside, backwards)| {
            let mut fields = vec![
                ("at", at),
                ("value", value),
                ("interp", interp),
                ("frame", beside),
            ];
            if backwards {
                fields.reverse();
            }
            let key: serde_json::Map<String, Json> = fields
                .into_iter()
                .filter_map(|(name, field)| field.map(|field| (name.to_owned(), field)))
                .collect();
            Json::Object(key)
        });
    let keys = vec(prop_oneof![9 => key, 1 => one_value()], 0..4);
    let leaf = prop_oneof![Just(Json::Null), one_value()];
    let any_json = leaf.clone().prop_recursive(3, 16, 4, |inner| {
        prop_oneof![
            vec(inner.clone(), 0..4).prop_map(Json::Array),
            btree_map(text(), inner, 0..4)
                .prop_map(|fields| Json::Object(fields.into_iter().collect())),
        ]
    });
    prop_oneof![
        leaf,
        keys.clone().prop_map(|keys| json!({ "keys": keys })),
        (keys, any_json.clone()).prop_map(|(keys, beside)| json!({ "keys": keys, "loop": beside })),
        any_json,
    ]
}

/// The wire as files, for an editor written in any language to be built against: one command
/// of each kind as the bridge reads it, every field said and none at its default, and then
/// more of a kind that holds something said in more ways than one (an edit's `op`, a
/// conversation's `action`, who answers a request), so that each way is in a line. A wire that
/// is no longer read as these files say is another version, whose files go in a `bridge-vN`
/// folder of their own beside this one.
const COMMANDS: &str = include_str!("../../../../../fixtures/protocol/bridge-v3/commands.jsonl");

/// One event of each kind as the bridge writes it, and then more of a kind for each status,
/// stage or shape it comes in, beside [`COMMANDS`] and kept as they are.
const EVENTS: &str = include_str!("../../../../../fixtures/protocol/bridge-v3/events.jsonl");

/// What an `error` may say it is about that is no command: nothing sends one.
const NOT_COMMANDS: [&str; 2] = ["conversation", "media_make"];

/// Commands the files have no line for, each with why.
const NEVER_ON_THE_WIRE: [(&str, &str); 2] = [
    (
        "reload",
        "the bridge's own workers send it, and it is never read from or written as JSON",
    ),
    (
        "changed",
        "the bridge's own workers send it, and it is never read from or written as JSON",
    ),
];

/// The `type` a line of the files names.
fn kind_of(line: &str) -> String {
    let value: Json = serde_json::from_str(line).unwrap_or_else(|error| panic!("{error}: {line}"));
    value["type"]
        .as_str()
        .unwrap_or_else(|| panic!("no type: {line}"))
        .to_owned()
}

/// The lines that are in a file more than once: a kind may have several, each saying something
/// the others do not.
fn repeated(lines: &str) -> Vec<&str> {
    let mut seen = BTreeSet::new();
    lines.lines().filter(|line| !seen.insert(*line)).collect()
}

/// A field renamed, retyped, added or taken out of a command changes what one of these lines
/// reads as or writes back, and a command added or renamed is one the file has no line for.
#[test]
fn each_command_of_the_wire_as_filed_reads_as_its_kind_and_writes_the_same_text() {
    // A bump means a new `bridge-vN` folder: these files stay as version 3 was.
    assert_eq!(gauge_bridge::WIRE_VERSION, 3);
    let mut kinds = Vec::new();
    let mut differ = Vec::new();
    for line in COMMANDS.lines() {
        let kind = kind_of(line);
        let command: Command =
            serde_json::from_str(line).unwrap_or_else(|error| panic!("{error}: {line}"));
        assert_eq!(command.kind(), kind, "{line}");
        let written = serde_json::to_string(&gauge_protocol::canonical_json(
            &serde_json::to_value(&command).unwrap(),
        ))
        .unwrap();
        if written != line {
            differ.push(format!("filed:   {line}\nwritten: {written}"));
        }
        kinds.push(kind);
    }
    assert!(differ.is_empty(), "{}", differ.join("\n\n"));
    assert!(repeated(COMMANDS).is_empty(), "{:?}", repeated(COMMANDS));

    let mut filed = kinds;
    filed.sort();
    filed.dedup();
    let mut named: Vec<String> = gauge_bridge::CommandName::NAMES
        .iter()
        .filter(|name| !NOT_COMMANDS.contains(name))
        .filter(|name| NEVER_ON_THE_WIRE.iter().all(|(never, _)| never != *name))
        .map(|name| (*name).to_owned())
        .collect();
    named.sort();
    assert_eq!(filed, named);

    for (name, why) in NEVER_ON_THE_WIRE {
        assert!(
            serde_json::from_value::<Command>(json!({"type": name})).is_err(),
            "`{name}` reads, though {why}"
        );
    }
}

/// A field renamed, retyped, added or taken out of an event changes what one of these lines
/// reads as or writes back, and an event added or renamed is one the file has no line for.
#[test]
fn each_event_of_the_wire_as_filed_reads_as_its_kind_and_writes_the_same_text() {
    // A bump means a new `bridge-vN` folder: these files stay as version 3 was.
    assert_eq!(gauge_bridge::WIRE_VERSION, 3);
    let mut kinds = Vec::new();
    let mut differ = Vec::new();
    for line in EVENTS.lines() {
        let event: Event =
            serde_json::from_str(line).unwrap_or_else(|error| panic!("{error}: {line}"));
        assert_ne!(event, Event::Unknown, "{line}");
        let written = serde_json::to_string(&gauge_protocol::canonical_json(
            &serde_json::to_value(&event).unwrap(),
        ))
        .unwrap();
        if written != line {
            differ.push(format!("filed:   {line}\nwritten: {written}"));
        }
        kinds.push(kind_of(line));
    }
    assert!(differ.is_empty(), "{}", differ.join("\n\n"));
    assert!(repeated(EVENTS).is_empty(), "{:?}", repeated(EVENTS));

    // Every kind there is has a line, and each line is of the kind it says.
    for line in EVENTS.lines() {
        let event: Event = serde_json::from_str(line).unwrap();
        assert_eq!(event_kind(&event), Some(kind_of(line).as_str()), "{line}");
    }
    let mut filed = kinds;
    filed.sort();
    filed.dedup();
    let mut every: Vec<String> = EVENT_KINDS.iter().map(|kind| (*kind).to_owned()).collect();
    every.sort();
    assert_eq!(filed, every);
}

/// An event's kind as the wire names it, each written out: an event added to the bridge
/// does not compile here until it is given its name, and then has no line in the file until
/// it is given one.
fn event_kind(event: &Event) -> Option<&'static str> {
    Some(match event {
        Event::State { .. } => "state",
        Event::Connection { .. } => "connection",
        Event::Error(_) => "error",
        Event::Agent(_) => "agent",
        Event::AgentBusy { .. } => "agent_busy",
        Event::AgentState { .. } => "agent_state",
        Event::AgentNext { .. } => "agent_next",
        Event::AgentFocus { .. } => "agent_focus",
        Event::AgentContext { .. } => "agent_context",
        Event::Models { .. } => "models",
        Event::Conversations { .. } => "conversations",
        Event::Conversation(_) => "conversation",
        Event::Clock { .. } => "clock",
        Event::Playback { .. } => "playback",
        Event::Caption { .. } => "caption",
        Event::Meter(_) => "meter",
        Event::ViewerReset => "viewer_reset",
        Event::Preview(_) => "preview",
        Event::EffectPreview(_) => "effect_preview",
        Event::Export(_) => "export",
        Event::RenderQueue { .. } => "render_queue",
        Event::MediaStatus(_) => "media_status",
        Event::MediaMaking { .. } => "media_making",
        Event::MediaMade { .. } => "media_made",
        Event::MediaMakeCancelled { .. } => "media_make_cancelled",
        Event::Interactions { .. } => "interactions",
        Event::GeoSpreadsheet { .. } => "geo_spreadsheet",
        Event::Unknown => return None,
    })
}

/// Every kind of event there is: [`event_kind`] is held to it by the test below.
const EVENT_KINDS: &[&str] = &[
    "state",
    "connection",
    "error",
    "agent",
    "agent_busy",
    "agent_state",
    "agent_next",
    "agent_focus",
    "agent_context",
    "models",
    "conversations",
    "conversation",
    "clock",
    "playback",
    "caption",
    "meter",
    "viewer_reset",
    "preview",
    "effect_preview",
    "export",
    "render_queue",
    "media_status",
    "media_making",
    "media_made",
    "media_make_cancelled",
    "interactions",
    "geo_spreadsheet",
];

// ------------------------------------------------- what a command or an event holds

/// The names the wire has for what a type holds, written once: as the list the files are held
/// to, and as a `match` with an arm for each, which gives a value its name. What is added to
/// the type does not compile here until it has an arm, and its arm is a name the files have no
/// line for until one is filed. `never` holds what only a reader makes and nothing sends, which
/// needs no line.
macro_rules! wire_names {
    (
        $(#[$about:meta])*
        fn $name:ident($Held:ty) in $NAMES:ident {
            $($value:pat => $said:literal,)+
        }
        $(never { $($unsent:pat => $unsaid:literal,)+ })?
    ) => {
        $(#[$about])*
        const $NAMES: &[&str] = &[$($said),+];

        #[deny(clippy::wildcard_enum_match_arm, clippy::match_wildcard_for_single_variants)]
        fn $name(value: &$Held) -> &'static str {
            match value {
                $($value => $said,)+
                $($($unsent => $unsaid,)+)?
            }
        }
    };
}

/// How a value's name is said where it is filed.
#[derive(Clone, Copy)]
enum Said {
    /// The value is its name, as text.
    Itself,
    /// The value is an object, and its name is under this key.
    Under(&'static str),
    /// Nothing names it: what it reads as is told by its shape alone.
    Shape,
}

/// What a line of the files has at `path`: keys from the top with a dot between them, where
/// `*` is each item of a list or each value of an object, and `**` is what is there and all
/// that is under it. An empty path is the line itself.
fn at<'a>(line: &'a Json, path: &str) -> Vec<&'a Json> {
    fn each(value: &Json) -> Vec<&Json> {
        match value {
            Json::Array(items) => items.iter().collect(),
            Json::Object(fields) => fields.values().collect(),
            _ => Vec::new(),
        }
    }
    fn under(value: &Json) -> Vec<&Json> {
        let mut all = vec![value];
        for inner in each(value) {
            all.extend(under(inner));
        }
        all
    }
    let mut found = vec![line];
    for key in path.split('.').filter(|key| !key.is_empty()) {
        found = found
            .into_iter()
            .flat_map(|value| match key {
                "*" => each(value),
                "**" => under(value),
                key => value.get(key).into_iter().collect(),
            })
            .collect();
    }
    found
}

/// What the lines of `lines` have at `places`, each the kind of line and the path in it.
fn filed_at(lines: &str, places: &[(&str, &str)]) -> Vec<Json> {
    let mut found = Vec::new();
    for line in lines.lines() {
        let line: Json = serde_json::from_str(line).unwrap();
        for (kind, path) in places {
            if line["type"] == *kind {
                found.extend(at(&line, path).into_iter().cloned());
            }
        }
    }
    found
}

/// The texts the lines of `lines` have at `places`; a `null` there is nothing said.
fn texts_at(lines: &str, places: &[(&str, &str)]) -> BTreeSet<String> {
    filed_at(lines, places)
        .iter()
        .filter(|value| !value.is_null())
        .map(|value| {
            value
                .as_str()
                .unwrap_or_else(|| panic!("{places:?} holds {value}, which is no text"))
                .to_owned()
        })
        .collect()
}

/// Hold the files to `names`: each is filed at one of `places`. Text kept as text, with no
/// type whose values the compiler could count, is held to its list this way too.
fn every_name_is_filed(what: &str, lines: &str, places: &[(&str, &str)], names: &[&str]) {
    let filed = texts_at(lines, places);
    let missing: Vec<&&str> = names
        .iter()
        .filter(|name| !filed.contains(**name))
        .collect();
    assert!(
        missing.is_empty(),
        "no line has {what} {missing:?} at {places:?}: file one for each"
    );
}

/// Hold the files to a type: each value filed at `places` reads as one, by the name it is
/// said by, and every name of `names` is filed there. Where a value has a name, a `null` in
/// its place is nothing said; where its shape alone tells it, `null` is a shape too.
fn every_value_is_filed<T>(
    what: &str,
    lines: &str,
    places: &[(&str, &str)],
    said: Said,
    read: impl Fn(&Json) -> Option<T>,
    name: impl Fn(&T) -> &'static str,
    names: &[&str],
) {
    let mut filed = BTreeSet::new();
    for value in filed_at(lines, places) {
        if value.is_null() && !matches!(said, Said::Shape) {
            continue;
        }
        let read = read(&value).unwrap_or_else(|| panic!("{value} does not read as {what}"));
        let name = name(&read);
        match said {
            Said::Itself => assert_eq!(value, name, "{what} is read as another than it says"),
            Said::Under(key) => assert_eq!(value[key], name, "{what} of {value}"),
            Said::Shape => {}
        }
        filed.insert(name);
    }
    let missing: Vec<&&str> = names
        .iter()
        .filter(|name| !filed.contains(**name))
        .collect();
    assert!(
        missing.is_empty(),
        "no line has {what} {missing:?} at {places:?}: file one for each"
    );
}

/// A value read as serde reads it.
fn as_read<T: serde::de::DeserializeOwned>(value: &Json) -> Option<T> {
    serde_json::from_value(value.clone()).ok()
}

/// How a key moves toward the next, by the name a key says, or as a curve's four numbers.
fn interp_read(value: &Json) -> Option<Interp> {
    Interp::parse(value.as_str()?)
}

wire_names! {
    fn conversations_action_name(gauge_bridge::ConversationsRequest) in CONVERSATIONS_ACTIONS {
        gauge_bridge::ConversationsRequest::List => "list",
        gauge_bridge::ConversationsRequest::Open { .. } => "open",
        gauge_bridge::ConversationsRequest::Archive { .. } => "archive",
        gauge_bridge::ConversationsRequest::Rename { .. } => "rename",
        gauge_bridge::ConversationsRequest::Delete { .. } => "delete",
    }
}

wire_names! {
    /// A curve has no name: it is said as its four numbers.
    fn interp_name(Interp) in INTERPS {
        Interp::Linear => "linear",
        Interp::Hold => "hold",
        Interp::EaseIn => "ease-in",
        Interp::EaseOut => "ease-out",
        Interp::Ease => "ease",
        Interp::Bezier(_) => "a curve",
    }
}

wire_names! {
    fn chat_provider_name(gauge_bridge::ChatProvider) in CHAT_PROVIDERS {
        gauge_bridge::ChatProvider::Anthropic => "anthropic",
        gauge_bridge::ChatProvider::Openai => "openai",
        gauge_bridge::ChatProvider::ClaudeCode => "claude-code",
        gauge_bridge::ChatProvider::Codex => "codex",
    }
}

wire_names! {
    fn api_mode_name(gauge_bridge::OpenAiApiMode) in API_MODES {
        gauge_bridge::OpenAiApiMode::Chat => "chat",
        gauge_bridge::OpenAiApiMode::Responses => "responses",
    }
}

wire_names! {
    fn chat_mode_name(Mode) in CHAT_MODES {
        Mode::Ask => "ask",
        Mode::AcceptEdits => "accept-edits",
        Mode::Auto => "auto",
    }
}

wire_names! {
    fn focus_scope_name(gauge_bridge::FocusScope) in FOCUS_SCOPES {
        gauge_bridge::FocusScope::Clip => "clip",
        gauge_bridge::FocusScope::Range => "range",
        gauge_bridge::FocusScope::Sequence => "sequence",
    }
}

wire_names! {
    /// An entry of `effects`, which nothing names: an id, or an object with it.
    fn preview_effect_name(gauge_bridge::PreviewEffect) in PREVIEW_EFFECTS {
        gauge_bridge::PreviewEffect::Id(_) => "id",
        gauge_bridge::PreviewEffect::Params { .. } => "params",
    }
}

/// What the wire keeps as text and the bridge reads as one of a few words, with no type for
/// the compiler to count: the lines are held to these lists, and the lists to nothing.
const CAPTION_FORMATS: &[&str] = &["srt", "vtt"];
const CONTEXT_UNITS: &[&str] = &["units", "tokens"];

/// A value renamed inside a command, or one added to what a command holds, is one the file has
/// no line for.
#[test]
fn each_value_a_command_of_the_wire_holds_is_filed() {
    every_value_is_filed(
        "a conversations action",
        COMMANDS,
        &[("conversations", "")],
        Said::Under("action"),
        as_read,
        conversations_action_name,
        CONVERSATIONS_ACTIONS,
    );
    every_value_is_filed(
        "a provider",
        COMMANDS,
        &[("agent", "provider")],
        Said::Itself,
        as_read,
        chat_provider_name,
        CHAT_PROVIDERS,
    );
    every_value_is_filed(
        "an apiMode",
        COMMANDS,
        &[("agent", "apiMode")],
        Said::Itself,
        as_read,
        api_mode_name,
        API_MODES,
    );
    every_value_is_filed(
        "a chat's permissions",
        COMMANDS,
        &[("agent", "permissions")],
        Said::Itself,
        |value| Mode::named(value.as_str()?),
        chat_mode_name,
        CHAT_MODES,
    );
    every_value_is_filed(
        "a focus's scope",
        COMMANDS,
        &[("agent", "focus.scope"), ("agent_steer", "focus.scope")],
        Said::Itself,
        as_read,
        focus_scope_name,
        FOCUS_SCOPES,
    );
    every_value_is_filed(
        "an effect to preview",
        COMMANDS,
        &[("effect_previews", "effects.*")],
        Said::Shape,
        as_read,
        preview_effect_name,
        PREVIEW_EFFECTS,
    );
    every_name_is_filed(
        "the quality",
        COMMANDS,
        &[("export", "quality")],
        RenderQuality::NAMES,
    );
    every_name_is_filed(
        "the codec",
        COMMANDS,
        &[("export", "codec")],
        RenderCodec::NAMES,
    );
    every_name_is_filed(
        "the captions format",
        COMMANDS,
        &[("export_captions", "format")],
        CAPTION_FORMATS,
    );
}

wire_names! {
    fn connection_status_name(ConnectionStatus) in CONNECTION_STATUSES {
        ConnectionStatus::Connecting => "connecting",
        ConnectionStatus::Ready => "ready",
        ConnectionStatus::Disconnected => "disconnected",
    }
}

wire_names! {
    fn agent_update_name(AgentUpdate) in AGENT_UPDATES {
        AgentUpdate::Delta { .. } => "delta",
        AgentUpdate::Thinking { .. } => "thinking",
        AgentUpdate::Steered { .. } => "steered",
        AgentUpdate::Status { .. } => "status",
        AgentUpdate::Tool { .. } => "tool",
        AgentUpdate::Done { .. } => "done",
    }
    never {
        AgentUpdate::Other { .. } => "",
    }
}

wire_names! {
    fn tool_state_name(ToolState) in TOOL_STATES {
        ToolState::Running => "running",
        ToolState::Done => "done",
        ToolState::Failed => "failed",
    }
}

wire_names! {
    fn agent_state_name(AgentState) in AGENT_STATES {
        AgentState::Running => "running",
        AgentState::AwaitingReview => "awaiting_review",
        AgentState::Aborted => "aborted",
        AgentState::Completed => "completed",
        AgentState::Failed => "failed",
    }
}

wire_names! {
    fn preview_status_name(PreviewStatus) in PREVIEW_STATUSES {
        PreviewStatus::Ready => "ready",
        PreviewStatus::Live => "live",
        PreviewStatus::Required => "required",
        PreviewStatus::Unavailable => "unavailable",
        PreviewStatus::Running => "running",
        PreviewStatus::Completed => "completed",
        PreviewStatus::Failed => "failed",
        PreviewStatus::Stopped => "stopped",
        PreviewStatus::Exited => "exited",
    }
    never {
        PreviewStatus::Other => "",
    }
}

wire_names! {
    /// An `export`, which nothing names: a captions file has `kind`, and a render has none.
    fn export_shape_name(Export) in EXPORTS {
        Export::Captions(_) => "captions",
        Export::Render(_) => "render",
    }
}

wire_names! {
    fn export_status_name(ExportStatus) in EXPORT_STATUSES {
        ExportStatus::Queued => "queued",
        ExportStatus::Running => "running",
        ExportStatus::Completed => "completed",
        ExportStatus::Failed => "failed",
        ExportStatus::Cancelled => "cancelled",
    }
}

wire_names! {
    fn pending_proposal_name(gauge_bridge::event::PendingProposal) in PENDING_PROPOSALS {
        gauge_bridge::event::PendingProposal::Pending { .. } => "pending",
        gauge_bridge::event::PendingProposal::Accepted { .. } => "accepted",
        gauge_bridge::event::PendingProposal::Rejected { .. } => "rejected",
    }
}

wire_names! {
    fn freshness_name(gauge_bridge::event::ProposalFreshness) in FRESHNESSES {
        gauge_bridge::event::ProposalFreshness::Current => "current",
        gauge_bridge::event::ProposalFreshness::Stale => "stale",
    }
}

wire_names! {
    fn track_kind_name(gauge_bridge::event::ViewTrackKind) in TRACK_KINDS {
        gauge_bridge::event::ViewTrackKind::Video => "video",
        gauge_bridge::event::ViewTrackKind::Audio => "audio",
        gauge_bridge::event::ViewTrackKind::Subtitle => "subtitle",
    }
}

wire_names! {
    /// A parameter as a timeline has it, which nothing names: its keys, or its one value.
    fn view_param_name(gauge_bridge::event::ViewParam) in VIEW_PARAMS {
        gauge_bridge::event::ViewParam::Keyed(_) => "keyed",
        gauge_bridge::event::ViewParam::Value(_) => "value",
    }
}

wire_names! {
    fn interaction_kind_name(InteractionKind) in INTERACTION_KINDS {
        InteractionKind::Contact3d => "contact3d",
        InteractionKind::ZSwap => "z_swap",
        InteractionKind::ScreenOverlap => "screen_overlap",
    }
}

/// A value renamed inside an event, or one added to what an event holds (a status, a stage, a
/// kind of agent update), is one the file has no line for.
#[test]
fn each_value_an_event_of_the_wire_holds_is_filed() {
    every_value_is_filed(
        "a connection's status",
        EVENTS,
        &[("connection", "status")],
        Said::Itself,
        as_read,
        connection_status_name,
        CONNECTION_STATUSES,
    );
    every_value_is_filed(
        "an agent update",
        EVENTS,
        &[("agent", "")],
        Said::Under("kind"),
        as_read,
        agent_update_name,
        AGENT_UPDATES,
    );
    every_value_is_filed(
        "a tool's state",
        EVENTS,
        &[("agent", "state")],
        Said::Itself,
        as_read,
        tool_state_name,
        TOOL_STATES,
    );
    every_value_is_filed(
        "an agent's state",
        EVENTS,
        &[("agent_state", "state")],
        Said::Itself,
        as_read,
        agent_state_name,
        AGENT_STATES,
    );
    every_value_is_filed(
        "a preview's status",
        EVENTS,
        &[("preview", "status")],
        Said::Itself,
        as_read,
        preview_status_name,
        PREVIEW_STATUSES,
    );
    every_value_is_filed(
        "an export",
        EVENTS,
        &[("export", "")],
        Said::Shape,
        as_read,
        export_shape_name,
        EXPORTS,
    );
    every_value_is_filed(
        "an export's status",
        EVENTS,
        &[("export", "status")],
        Said::Itself,
        as_read,
        export_status_name,
        EXPORT_STATUSES,
    );
    every_value_is_filed(
        "the pending proposal",
        EVENTS,
        &[("state", "snapshot.pendingProposal")],
        Said::Under("status"),
        as_read,
        pending_proposal_name,
        PENDING_PROPOSALS,
    );
    every_value_is_filed(
        "a proposal's freshness",
        EVENTS,
        &[("state", "snapshot.proposals.*.freshness")],
        Said::Itself,
        as_read,
        freshness_name,
        FRESHNESSES,
    );
    every_value_is_filed(
        "a track's type",
        EVENTS,
        &[("state", "snapshot.**.tracks.*.type")],
        Said::Itself,
        as_read,
        track_kind_name,
        TRACK_KINDS,
    );
    every_value_is_filed(
        "a timeline's parameter",
        EVENTS,
        &[
            ("state", "snapshot.**.clips.*.props.*"),
            ("state", "snapshot.**.effects.*.params.*"),
        ],
        Said::Shape,
        as_read,
        view_param_name,
        VIEW_PARAMS,
    );
    every_value_is_filed(
        "a key's interp",
        EVENTS,
        &[("state", "snapshot.**.interp")],
        Said::Shape,
        interp_read,
        interp_name,
        INTERPS,
    );

    // What gauged names and a newer one may name otherwise: the names this build has.
    every_name_is_filed(
        "the projection's status",
        EVENTS,
        &[("state", "snapshot.projectionStatus")],
        gauge_bridge::event::ProjectionStatus::NAMES,
    );
    every_name_is_filed(
        "a proposal's status",
        EVENTS,
        &[("state", "snapshot.proposals.*.status")],
        gauge_bridge::event::ProposalStatus::NAMES,
    );
    every_name_is_filed(
        "an author's kind",
        EVENTS,
        &[("state", "snapshot.proposals.*.author.kind")],
        gauge_bridge::event::AuthorKind::NAMES,
    );
    every_name_is_filed(
        "a render job's status",
        EVENTS,
        &[("render_queue", "jobs.*.status")],
        RenderStatus::NAMES,
    );
    for places in [
        [("export", "quality")],
        [("render_queue", "jobs.*.quality")],
    ] {
        every_name_is_filed("the quality", EVENTS, &places, RenderQuality::NAMES);
    }
    for places in [[("export", "codec")], [("render_queue", "jobs.*.codec")]] {
        every_name_is_filed("the codec", EVENTS, &places, RenderCodec::NAMES);
    }
    every_name_is_filed(
        "the context's unit",
        EVENTS,
        &[("agent_context", "unit")],
        CONTEXT_UNITS,
    );
    every_name_is_filed(
        "the captions format",
        EVENTS,
        &[("export", "format")],
        CAPTION_FORMATS,
    );
    every_value_is_filed(
        "an interaction's kind",
        EVENTS,
        &[("interactions", "markers.*.kind")],
        Said::Itself,
        as_read,
        interaction_kind_name,
        INTERACTION_KINDS,
    );
}
