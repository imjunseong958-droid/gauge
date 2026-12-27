use super::*;
use crate::doc::parse_document;
use crate::script::apply_script;

const BASE: &str = r#"gauge 1
project name="t"

media m1 path="a.mov" rate=24 dur=00:10:00:00 video=1920x1080 audio=2ch@48000
media m2 path="b.mov" rate=24 dur=00:05:00:00 video=1920x1080 audio=2ch@48000

sequence s1 name="Main" rate=24 size=1920x1080 audio=48000
  world frame=metric_y_up seconds=4
    physics
      media_source bg kind=backdrop_plate media=m1 start=0 dur=2822400000
    output
      cut c1 observer=cam_main out=0 dur=2822400000 world=0
sequence s2 name="Second" rate=24 size=1920x1080 audio=48000
  world frame=metric_y_up seconds=4
"#;

fn base() -> Project {
    parse_document(BASE, Catalog::builtin()).unwrap().project
}

fn edited(script: &str) -> Project {
    apply_script(&base(), Catalog::builtin(), script)
        .unwrap_or_else(|errors| panic!("{errors:#?}"))
        .project
}

fn forward(current: &Project, script: &str) -> Forwarded {
    bring_forward(&base(), current, Catalog::builtin(), script)
        .unwrap_or_else(|errors| panic!("{errors:#?}"))
}

fn refused(current: &Project, script: &str) -> Diagnostic {
    bring_forward(&base(), current, Catalog::builtin(), script)
        .expect_err("expected the script to be refused")
        .remove(0)
}

#[test]
fn non_overlapping_media_and_sequence_edits_bring_forward_cleanly() {
    let current = edited("media relink m2 path=\"b_new.mov\"\nsequence set s2 name=\"Alt\"");
    let forwarded = forward(
        &current,
        "use s1\noutput overlay t1 kind=title text=\"Opening\" start=0 dur=705600000\n",
    );
    assert_eq!(forwarded.project.media("m2").unwrap().path, "b_new.mov");
    assert_eq!(forwarded.project.sequence("s2").unwrap().name, "Alt");
    let graph = forwarded
        .project
        .sequence("s1")
        .unwrap()
        .world
        .as_ref()
        .unwrap()
        .output
        .as_ref()
        .unwrap();
    assert!(graph.overlays.iter().any(|o| o.id == "t1"));
}

#[test]
fn conflicting_sequence_or_world_edit_is_refused() {
    let staged = "use s1\nworld set seconds=6\n  physics\n    media_source bg kind=backdrop_plate media=m1 start=0 dur=2822400000\n";
    let current = edited("use s1\nworld set seconds=5\n  physics\n    media_source bg kind=backdrop_plate media=m1 start=0 dur=2822400000\n");
    let changed = refused(&current, staged);
    assert_eq!(changed.code, "forward.changed");
    assert_eq!(
        changed.message,
        "sequence `s1` has changed since this was proposed"
    );
    assert_eq!(changed.span.map(|span| span.line), Some(2));
}

#[test]
fn removed_media_refuses_proposal_that_touches_it() {
    let current = edited("media remove m2");
    let gone = refused(&current, "media relink m2 path=\"c.mov\"");
    assert_eq!(gone.code, "ref.missing");
    assert_eq!(gone.span.map(|span| span.line), Some(1));
}

#[test]
fn conflicting_media_edit_is_refused_while_other_media_forwards() {
    let current = edited("media relink m2 path=\"b_other.mov\"");
    let conflict = refused(&current, "media relink m2 path=\"b_mine.mov\"");
    assert_eq!(conflict.code, "forward.changed");
    assert_eq!(
        conflict.message,
        "media `m2` has changed since this was proposed"
    );

    let ok = forward(&current, "media relink m1 path=\"a_mine.mov\"");
    assert_eq!(ok.project.media("m1").unwrap().path, "a_mine.mov");
    assert_eq!(ok.project.media("m2").unwrap().path, "b_other.mov");
}
