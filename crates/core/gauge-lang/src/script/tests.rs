use super::*;
use crate::doc::parse_document;
use std::collections::BTreeSet;

const BASE: &str = r#"gauge 1
project name="t"

media m1 path="a.mov" rate=24 dur=00:10:00:00 video=1920x1080 audio=2ch@48000

sequence s1 name="Main" rate=24 size=1920x1080 audio=48000 start=01:00:00:00
  track V1 video
    clip c1 media=m1 src=00:00:10:00 at=01:00:00:00 dur=00:00:04:00 link=L1
    clip c2 media=m1 src=00:01:00:00 at=01:00:04:00 dur=00:00:03:00 link=L2
  track A1 audio
    clip a1 media=m1 src=00:00:10:00 at=01:00:00:00 dur=00:00:04:00 link=L1
    clip a2 media=m1 src=00:01:00:00 at=01:00:04:00 dur=00:00:03:00 link=L2
"#;

fn base() -> Project {
    parse_document(BASE, Catalog::builtin()).unwrap().project
}

fn run(project: &Project, script: &str) -> Applied {
    apply_script(project, Catalog::builtin(), script).unwrap_or_else(|errors| panic!("{errors:#?}"))
}

fn fails(project: &Project, script: &str) -> Diagnostic {
    apply_script(project, Catalog::builtin(), script)
        .expect_err("expected the script to fail")
        .remove(0)
}

#[test]
fn errors_name_the_failing_line_and_change_nothing() {
    let project = base();
    let error = fails(&project, "set c1 opacity=0.5\n\nroll c2 +6f\n");
    assert_eq!((error.code, error.span.unwrap().line), ("roll.no_cut", 3));
    assert_eq!(project, base());

    let error = fails(&project, "zoom c1");
    assert!(error.message.contains("unknown command `zoom`"));
    let error = fails(&project, "trim c1 sideways -1f");
    assert_eq!(error.span.unwrap().column, 9);
}

/// The commands the reference documents: the first word of each line of its script blocks
/// that is not a note under another, and of each `·` alternative on it.
fn documented_commands(reference: &str) -> BTreeSet<&str> {
    reference
        .split("```")
        .skip(1)
        .step_by(2)
        .flat_map(str::lines)
        .filter(|line| !line.starts_with(' '))
        .flat_map(|line| line.split('·'))
        .filter_map(|form| form.split_whitespace().next())
        .flat_map(|word| word.split('|'))
        .collect()
}

#[test]
fn an_unknown_command_is_answered_with_the_commands_the_reference_documents() {
    let project = base();
    let message = fails(&project, "zoom c1").message;
    let listed: BTreeSet<&str> = message
        .split_once("commands are ")
        .expect("the commands, listed")
        .1
        .split(", ")
        .collect();
    let reference = crate::reference::reference(Catalog::builtin());
    assert_eq!(listed, documented_commands(&reference));
    // Each is one a script takes: alone it is refused for what it lacks, not as unknown.
    for command in listed {
        let unknown = apply_script(&project, Catalog::builtin(), command)
            .is_err_and(|errors| errors.iter().any(|e| e.message.contains("unknown command")));
        assert!(!unknown, "{command}");
    }
}

#[test]
fn printed_operations_replay_to_the_same_project() {
    let project = base();
    let applied = run(
        &project,
        r#"
insert media=m1 src=00:02:00:00 dur=36f at=01:00:02:00 on=V1,A1 as=c3,a3 opacity=0.8 name="cutaway"
slip c3 +6f
split c2 at=01:00:08:00 as=c2b
fx c3 add kernel.fx p0=1.2
set c3 scale={0f:1 24f:1.2:ease} reset=opacity
transition add from=c1 to=c3 fx=kernel.transition dur=6f align=start c0=#ffffff
marker add at=01:00:01:00 dur=12f name="note" note="check \"sync\""
extract from=01:00:09:00 to=01:00:09:12
track add V2 video before=V1 name="Overlay"
overwrite gen=title text="Day One" dur=48f at=01:00:00:00 on=V2 y=0.3
"#,
    );
    let printed = print_ops(&project, Catalog::builtin(), &applied.ops);
    let replayed = run(&project, &printed);
    assert_eq!(replayed.project, applied.project, "{printed}");
    assert!(!printed.contains("use "), "{printed}");
}

#[test]
fn macros_lower_loops_grid_and_pills_into_canonical_ops() {
    let doc = r#"gauge 1
project name="macros"
sequence s1 name="Main" rate=24 size=1280x720 audio=48000
  track V1 video
  track V2 video
  track V3 video
  track V4 video
"#;
    let project = parse_document(doc, Catalog::builtin()).unwrap().project;
    let script = r#"
let step = 24f
grid rows=2 cols=2 at=0f dur=96f on=V1,V2,V3,V4 gap=0.02 prefix=quad gen=shape@1
for (i, col) in [#ff5080, #50a0ff, #60d080, #f0c040]
  set quad_${i} fill=${col}
end
track add V5 video name="PillBG"
track add V6 video name="PillTxt"
pills on=V5,V6 prefix=sub y=0.38 bg=#161624 color=#ffffff size=0.042
  0f..24f "First caption"
  24f..48f "Second caption"
  48f..72f "Third caption"
end
"#;
    let applied = run(&project, script);
    // 4 grid clips + 4 color sets + 2 named tracks (AddTrack+SetTrack each) + 3*2 pill clips = 18 ops.
    assert_eq!(applied.ops.len(), 18);
    for i in 0..4 {
        assert!(applied.project.clip(&format!("quad_{i}")).is_some());
    }
    for i in 0..3 {
        assert!(applied.project.clip(&format!("sub_{i}_bg")).is_some());
        assert!(applied.project.clip(&format!("sub_{i}_txt")).is_some());
    }
    // Canonical printed document is pure flat `.gauge` that round-trips cleanly.
    let printed = crate::doc::print_document(
        &applied.project,
        Catalog::builtin(),
        crate::doc::PrintOptions::default(),
    );
    let reparsed = parse_document(&printed, Catalog::builtin())
        .unwrap()
        .project;
    assert_eq!(reparsed, applied.project);
}

#[test]
fn lens_upsert_reconciles_grid_and_pills_idempotently() {
    let doc = "gauge 1\nproject name=\"lens\"\nsequence main rate=24 size=1280x720 audio=48000\n  track V1 video\n";
    let p0 = parse_document(doc, Catalog::builtin()).unwrap().project;

    // 1. `grid` and `pills` auto-create missing tracks and assign deterministic provenance IDs.
    let p1 = run(
        &p0,
        r#"
use main
grid rows=1 cols=2 at=0f dur=48f on=G1,G2 prefix=split gap=0.02
pills on=V2,V3 prefix=sub y=0.38 bg=#161624 color=#ffffff size=0.048
  0f..24f "First line"
  24f..48f "Second line"
  48f..72f "Third line"
end
"#,
    )
    .project;
    assert!(p1.clip("split_0").is_some());
    assert!(p1.clip("split_1").is_some());
    assert!(p1.clip("sub_2_txt").is_some());

    // 2. Simulate a human GUI edit adding an effect on `sub_1_txt`, then re-run `grid` and `pills`
    //    with updated style/text + `prune=true` in place!
    let p2 = run(&p1, "use main\nfx sub_1_txt add kernel.fx p0=0.25\n").project;
    let p3 = run(
        &p2,
        r#"
use main
grid rows=1 cols=2 at=0f dur=48f on=G1,G2 prefix=split gap=0.05
pills on=V2,V3 prefix=sub y=0.34 bg=#201830 color=#ffe066 size=0.052 prune=true
  0f..24f "Updated first line"
  24f..48f "Updated second line"
end
"#,
    )
    .project;
    // Human-added effect on `sub_1_txt` survives in-place Lens reconciliation!
    let sub1 = p3.clip("sub_1_txt").expect("sub_1_txt kept its ID");
    assert_eq!(
        sub1.effects.len(),
        1,
        "human-added effect must be preserved"
    );
    assert!(
        p3.clip("sub_2_txt").is_none(),
        "prune=true removes trailing row"
    );
    // Re-running `pills` after retiring `sub_0_bg` automatically advances generation without `id.retired`.
    let p4 = run(&p3, "use main\ndelete sub_0_bg sub_0_txt\n").project;
    let p5 = run(
        &p4,
        "use main\npills on=V2,V3 prefix=sub y=0.38\n  0f..24f \"Fresh gen\"\nend\n",
    )
    .project;
    assert!(p5.clip("sub_g2_0_txt").is_some());
}

#[test]
fn batched_multi_line_script_matches_line_by_line_and_attributes_validation_errors() {
    let project = base();
    let script_lines = [
        "track add V2 video name=\"Overlay\"",
        "overwrite gen=shape@1 at=0f dur=24f on=V2 as=g0 fill=#336699",
        "overwrite gen=shape@1 at=g0.end dur=24f on=V2 as=g1 fill=#4477aa",
        "overwrite gen=shape@1 at=g1.end dur=24f on=V2 as=g2 fill=#5588bb",
        "set g0 opacity=0.8",
        "set g1 opacity=0.7 parent=g0",
        "fx g2 add kernel.fx p0=0.25",
        "transition add from=g0 to=g1 fx=kernel.transition dur=6f",
        "marker add at=g1.start as=mk1 name=\"cut\"",
        "delete g2",
        "set g0 scale=1.1",
    ];
    let script = script_lines.join("\n");

    // Batched multi-line execution.
    let batched = run(&project, &script);

    // Reference: apply one line at a time.
    let mut stepped = project.clone();
    for line in &script_lines {
        stepped = run(&stepped, line).project;
    }
    assert_eq!(batched.project, stepped);

    // `print_ops` batched replay produces the exact same project.
    let printed = print_ops(&project, Catalog::builtin(), &batched.ops);
    let replayed = run(&project, &printed);
    assert_eq!(replayed.project, batched.project, "{printed}");

    // A validation-only error (`mask.shape` is checked by `validate`, not `Editor::mask_add`)
    // on line 2 of a 4-line script must still report `line == 2` and leave nothing changed.
    let bad_script = concat!(
        "set c1 opacity=0.9\n",
        "mask c1 add bad rect=0,0,0,0\n",
        "set c1 scale=1.1\n",
        "set c2 opacity=0.8\n",
    );
    let err = fails(&project, bad_script);
    assert_eq!(err.code, "mask.shape");
    assert_eq!(err.span.expect("span attributed to failing line").line, 2);
}

#[test]
fn phase4_tempo_warp_and_audio_channel_scripts_round_trip() {
    let project = base();
    let script = concat!(
        "use s1\n",
        "bus add B1 gain=-2\n",
        "bus add B2 to=B1\n",
        "bus fx B2 add audio.kernel@1 code=\"vec2(left, right)\"\n",
        "bus send B2 set B1 level=-9 pre=true\n",
        "track add A2 audio solo=true gain=-3 pan=0.25\n",
        "track fx A2 add audio.kernel@1 code=\"vec2(left * 0.5, right * 0.5)\"\n",
        "track send A2 set B1 level=-6 pre=true\n",
        "tempo points={0:120 8:136}\n",
        "warp knots={0f->0f 24f->12f@smoothstep}\n",
        "warp compose knots={0f->0f 24f->24f} after=0.5\n",
    );
    let ran = run(&project, script);
    let seq = &ran.project.sequences[0];
    assert!(seq.tempo.is_some());
    assert!(matches!(
        seq.warp,
        Some(gauge_model::TimeWarp::Composed { .. })
    ));
    let a2 = seq.track("A2").expect("A2 added");
    assert!(a2.solo);
    assert_eq!(a2.effects.len(), 1);
    assert_eq!(a2.sends.len(), 1);
    assert!(a2.sends[0].pre_fader);

    let printed = print_ops(&project, Catalog::builtin(), &ran.ops);
    let replayed = run(&project, &printed);
    assert_eq!(replayed.project, ran.project, "{printed}");
}
