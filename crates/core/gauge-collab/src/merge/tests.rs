use super::*;
use gauge_lang::parse_document;

const BASE: &str = r#"gauge 1
project name="Short Film"

media m1 path="a.mov" rate=24 dur=00:10:00:00 video=1920x1080 audio=2ch@48000
media m2 path="b.mov" rate=24 dur=00:05:00:00 video=1920x1080 audio=2ch@48000

sequence s1 name="Main" rate=24 size=1920x1080 audio=48000
  world frame=metric_y_up seconds=6
    physics gravity=0,-9.81,0 substeps=4
      sensor cam_main kind=camera pos=0,1.5,4 q=1,0,0,0
      media_source bg kind=backdrop_plate media=m1 start=0 dur=4233600000
    output
      cut c0 observer=cam_main out=0 dur=4233600000 world=0
"#;

fn edit(text: &str, edits: &[(&str, &str)]) -> String {
    let mut out = text.to_owned();
    for (from, to) in edits {
        assert!(out.contains(from), "missing `{from}` in:\n{out}");
        out = out.replacen(from, to, 1);
    }
    out
}

fn project(text: &str) -> Project {
    parse_document(text, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:#?}"))
        .project
}

fn merge(base: &str, ours: &str, theirs: &str) -> MergedDocument {
    merge_documents(base, ours, theirs, Catalog::builtin()).unwrap_or_else(|e| panic!("{e}"))
}

fn conflict(path: &str, what: &str, kept: &'static str) -> Conflict {
    Conflict {
        path: path.to_owned(),
        what: what.to_owned(),
        kept,
    }
}

fn renames(pairs: &[(&str, &str)]) -> Vec<(Id, Id)> {
    pairs
        .iter()
        .map(|&(a, b)| (Id::new(a).unwrap(), Id::new(b).unwrap()))
        .collect()
}

#[test]
fn disjoint_edits_merge_cleanly() {
    let ours = edit(BASE, &[("name=\"Main\"", "name=\"Director Cut\"")]);
    let theirs = edit(BASE, &[("path=\"b.mov\"", "path=\"b_v2.mov\"")]);
    let merged = merge(BASE, &ours, &theirs);
    assert!(merged.conflicts.is_empty(), "{:?}", merged.conflicts);
    assert!(merged.renamed.is_empty());
    let p = project(&merged.text);
    assert_eq!(p.sequence("s1").unwrap().name, "Director Cut");
    assert_eq!(p.media("m2").unwrap().path, "b_v2.mov");
}

#[test]
fn colliding_media_and_sequence_additions_get_fresh_ids_and_rewrite_references() {
    let ours = edit(
        BASE,
        &[(
            "media m2 path=\"b.mov\" rate=24 dur=00:05:00:00 video=1920x1080 audio=2ch@48000\n",
            "media m2 path=\"b.mov\" rate=24 dur=00:05:00:00 video=1920x1080 audio=2ch@48000\nmedia m3 path=\"ours.mov\" rate=24 dur=00:01:00:00 video=1920x1080\n",
        )],
    );
    let theirs = edit(
        BASE,
        &[
            (
                "media m2 path=\"b.mov\" rate=24 dur=00:05:00:00 video=1920x1080 audio=2ch@48000\n",
                "media m2 path=\"b.mov\" rate=24 dur=00:05:00:00 video=1920x1080 audio=2ch@48000\nmedia m3 path=\"theirs.mov\" rate=24 dur=00:01:00:00 video=1920x1080\n",
            ),
            (
                "media_source bg kind=backdrop_plate media=m1 start=0 dur=4233600000\n",
                "media_source bg kind=backdrop_plate media=m1 start=0 dur=4233600000\n      media_source fg kind=backdrop_plate media=m3 start=0 dur=705600000\n",
            ),
        ],
    );
    let merged = merge(BASE, &ours, &theirs);
    assert!(merged.conflicts.is_empty(), "{:?}", merged.conflicts);
    assert_eq!(merged.renamed, renames(&[("m3", "m4")]));
    let p = project(&merged.text);
    assert_eq!(p.media("m3").unwrap().path, "ours.mov");
    assert_eq!(p.media("m4").unwrap().path, "theirs.mov");
    let phys = p
        .sequence("s1")
        .unwrap()
        .world
        .as_ref()
        .unwrap()
        .physics
        .as_deref()
        .unwrap();
    let fg = phys.media_sources.iter().find(|ms| ms.id == "fg").unwrap();
    assert_eq!(fg.media_path, "m4");
}

#[test]
fn conflicting_fields_and_removed_against_changed_keep_ours() {
    let ours = edit(BASE, &[("name=\"Main\"", "name=\"Ours\"")]);
    let theirs = edit(BASE, &[("name=\"Main\"", "name=\"Theirs\"")]);
    let merged = merge(BASE, &ours, &theirs);
    assert_eq!(
        merged.conflicts,
        vec![conflict(
            "sequence s1",
            "name changed on both sides",
            "ours"
        )]
    );
    assert_eq!(project(&merged.text).sequence("s1").unwrap().name, "Ours");

    let ours_changed = edit(BASE, &[("path=\"b.mov\"", "path=\"b_ours.mov\"")]);
    let theirs_removed = edit(
        BASE,
        &[(
            "media m2 path=\"b.mov\" rate=24 dur=00:05:00:00 video=1920x1080 audio=2ch@48000\n",
            "",
        )],
    );
    let merged = merge(BASE, &ours_changed, &theirs_removed);
    assert_eq!(
        merged.conflicts,
        vec![conflict("media m2", "changed here, removed there", "ours")]
    );
    assert_eq!(
        project(&merged.text).media("m2").unwrap().path,
        "b_ours.mov"
    );
}

#[test]
fn removed_media_referenced_by_other_side_sync_is_restored() {
    let ours_del_m2 = edit(
        BASE,
        &[(
            "media m2 path=\"b.mov\" rate=24 dur=00:05:00:00 video=1920x1080 audio=2ch@48000\n",
            "",
        )],
    );
    let theirs_sync = edit(
        BASE,
        &[(
            "media m1 path=\"a.mov\" rate=24 dur=00:10:00:00 video=1920x1080 audio=2ch@48000\n",
            "media m1 path=\"a.mov\" rate=24 dur=00:10:00:00 video=1920x1080 audio=2ch@48000 sync=m2@1s\n",
        )],
    );
    let merged = merge(BASE, &ours_del_m2, &theirs_sync);
    assert!(merged.text.contains("media m2 "), "{}", merged.text);
    assert!(merged.text.contains("sync=m2@"), "{}", merged.text);
}

#[test]
fn file_added_on_both_sides_merges_from_empty_base_and_identical_sides_noop() {
    let a = "gauge 1\nproject name=\"New\"\nmedia m1 path=\"a.mov\" rate=24 dur=24f video=1920x1080\nsequence s1 rate=24 size=1920x1080\n";
    let b = "gauge 1\nproject name=\"New\"\nmedia m1 path=\"b.mov\" rate=24 dur=24f video=1920x1080\nsequence s1 rate=24 size=1920x1080\n";
    let merged = merge("", a, b);
    assert!(merged.conflicts.is_empty(), "{:?}", merged.conflicts);
    assert_eq!(merged.renamed, renames(&[("m1", "m2")]));

    let same = merge(BASE, BASE, BASE);
    assert!(same.conflicts.is_empty());
    assert_eq!(project(&same.text), project(BASE));
}

#[test]
fn merges_world_physics_and_output_graph_by_id_without_conflicts() {
    let base = "\
gauge 1
project name=\"WorldMerge\"
sequence s1 rate=24 size=1920x1080
  world seconds=4
    physics gravity=0,-9.81,0 substeps=4
      sensor cam_main kind=camera pos=0,1.5,4 q=1,0,0,0
    output
      cut c0 observer=cam_main out=0 dur=705600000 world=0
";
    let ours = "\
gauge 1
project name=\"WorldMerge\"
sequence s1 rate=24 size=1920x1080
  world seconds=4
    physics gravity=0,-9.81,0 substeps=4
      sensor cam_main kind=camera pos=0,1.5,4 q=1,0,0,0
      sensor mic_main kind=acoustic_mic pos=0,1.5,2 q=1,0,0,0
    output
      cut c0 observer=cam_main out=0 dur=705600000 world=0
      optical_op grade0 kind=grade.filmic
";
    let theirs = "\
gauge 1
project name=\"WorldMerge\"
sequence s1 rate=24 size=1920x1080
  world seconds=4
    physics gravity=0,-9.81,0 substeps=4
      sensor cam_main kind=camera pos=0,1.5,4 q=1,0,0,0
      media_source bed0 kind=audio_bed media=\"bed.wav\" pos=0,0,0 q=1,0,0,0 size=1,1
    output
      cut c0 observer=cam_main out=0 dur=705600000 world=0
      audio_op lim0 kind=audio.limiter
      overlay title0 kind=title start=0 dur=352800000 rect=0.1,0.8,0.8,0.1 text=\"Hi\"
";
    let merged = merge(base, ours, theirs);
    assert!(merged.conflicts.is_empty(), "{:?}", merged.conflicts);
    assert!(merged.text.contains("sensor mic_main"), "{}", merged.text);
    assert!(merged.text.contains("media_source bed0"), "{}", merged.text);
    assert!(merged.text.contains("optical_op grade0"), "{}", merged.text);
    assert!(merged.text.contains("audio_op lim0"), "{}", merged.text);
    assert!(merged.text.contains("overlay title0"), "{}", merged.text);
}

#[test]
fn summarize_reports_media_and_sequence_changes() {
    let before = project(BASE);
    let after = project(&edit(
        BASE,
        &[
            ("name=\"Short Film\"", "name=\"Feature\""),
            ("path=\"b.mov\"", "path=\"b_new.mov\""),
            ("name=\"Main\"", "name=\"Final\""),
        ],
    ));
    let lines = summarize(&before, &after);
    assert!(lines.iter().any(|l| l.contains("Feature")), "{lines:?}");
    assert!(lines.iter().any(|l| l.contains("media m2")), "{lines:?}");
    assert!(lines.iter().any(|l| l.contains("sequence s1")), "{lines:?}");
}
