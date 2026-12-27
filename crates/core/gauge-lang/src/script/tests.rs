use super::*;
use crate::doc::parse_document;
use std::collections::BTreeSet;

const BASE: &str = r#"gauge 1
project name="t"

media m1 path="a.mov" rate=24 dur=00:10:00:00 video=1920x1080 audio=2ch@48000

sequence s1 name="Main" rate=24 size=1920x1080 audio=48000 start=01:00:00:00
  world frame=metric_y_up seconds=10
    physics
      media_source bg kind=backdrop_plate media=m1 start=0 dur=7056000000
    output
      cut c1 observer=cam_main out=0 dur=7056000000 world=0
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
    let error = fails(
        &project,
        "sequence set s1 name=\"Renamed\"\n\nmedia remove missing\n",
    );
    assert_eq!((error.code, error.span.unwrap().line), ("ref.missing", 3));
    assert_eq!(project, base());

    let error = fails(&project, "zoom c1");
    assert!(error.message.contains("unknown command `zoom`"));
    let error = fails(&project, "media relink m1 path=\"x.mov\" bogus=1");
    assert_eq!(error.span.unwrap().column, 30);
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
media add m2 path="b.mov" rate=24 dur=00:05:00:00 video=1920x1080 audio=2ch@48000
media relink m2 path="b_v2.mov"
media sync m2 with=m1@1.5s
sequence add s2 name="Alt" rate=24 size=1280x720 audio=48000
use s1
output cut c2 observer=cam_wide out=7056000000 dur=2822400000 world=0
output optical_op grade1 kind=kernel.fx start=0 dur=7056000000
output toggle optical_op grade1 enabled=false
output overlay title1 kind=title text="Day One" start=0 dur=1411200000
warp knots={0f->0f 24f->12f@smoothstep}
"#,
    );
    let printed = print_ops(&project, Catalog::builtin(), &applied.ops);
    let replayed = run(&project, &printed);
    assert_eq!(replayed.project, applied.project, "{printed}");
    assert!(printed.contains("use s1\n"), "{printed}");
}

#[test]
fn macros_lower_loops_into_canonical_output_ops() {
    let project = base();
    let script = r#"
let step = 705600000
for (i, label) in ["First caption", "Second caption", "Third caption"]
  output overlay sub_${i} kind=subtitle text="${label}" start=${i * step} dur=${step}
end
"#;
    let applied = run(&project, script);
    assert_eq!(applied.ops.len(), 3);
    let world = applied.project.sequences[0].world.as_ref().unwrap();
    let graph = world.output.as_ref().unwrap();
    for i in 0..3 {
        let id = format!("sub_{i}");
        assert!(graph.overlays.iter().any(|o| o.id == id));
    }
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
fn batched_multi_line_script_matches_line_by_line_and_attributes_validation_errors() {
    let project = base();
    let script_lines = [
        "media add m2 path=\"b.mov\" rate=24 dur=120f video=1920x1080",
        "output cut c2 observer=cam_b out=7056000000 dur=705600000 world=0",
        "output optical_op g1 kind=kernel.fx start=0 dur=705600000",
        "output toggle optical_op g1 enabled=false",
        "output overlay t1 kind=title text=\"One\" start=0 dur=705600000",
        "output remove overlay t1",
        "sequence set s1 name=\"Edited\"",
    ];
    let script = script_lines.join("\n");

    let batched = run(&project, &script);

    let mut stepped = project.clone();
    for line in &script_lines {
        stepped = run(&stepped, line).project;
    }
    assert_eq!(batched.project, stepped);

    let printed = print_ops(&project, Catalog::builtin(), &batched.ops);
    let replayed = run(&project, &printed);
    assert_eq!(replayed.project, batched.project, "{printed}");

    // A validation-only error (`world.output.cut_overlap` is checked by `validate`, not `Editor::output`)
    // on line 2 of a 3-line script must still report `line == 2` and leave nothing changed.
    let bad_script = concat!(
        "sequence set s1 name=\"Before\"\n",
        "output cut overlap observer=cam_main out=0 dur=705600000 world=0\n",
        "sequence set s1 name=\"After\"\n",
    );
    let err = fails(&project, bad_script);
    assert_eq!(err.code, "world.output.cut_overlap");
    assert_eq!(err.span.expect("span attributed to failing line").line, 2);
}

#[test]
fn warp_scripts_round_trip() {
    let project = base();
    let script = concat!(
        "use s1\n",
        "warp knots={0f->0f 24f->12f@smoothstep}\n",
        "warp compose knots={0f->0f 24f->24f} after=0.5\n",
    );
    let ran = run(&project, script);
    let seq = &ran.project.sequences[0];
    assert!(matches!(
        seq.warp,
        Some(gauge_model::TimeWarp::Composed { .. })
    ));

    let printed = print_ops(&project, Catalog::builtin(), &ran.ops);
    let replayed = run(&project, &printed);
    assert_eq!(replayed.project, ran.project, "{printed}");
}
