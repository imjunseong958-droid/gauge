//! The public QC check: its findings, where they are on the picture and
//! the timeline, and the summary the editor shows as rows.

use gauge_lang::{apply_script, parse_document};
use gauge_model::{Catalog, Project};
use gauge_qc::{check, CheckReport, Finding, Severity};
use gauge_text::{layout, Align, ParagraphStyle, TextStyle};
use tempfile::TempDir;

/// A 1080p spot: a title over the whole of it, and captions with room to
/// read them, two seconds apart.
const CLEAN: &str = "gauge 1
project name=\"QC\"
sequence s1 rate=24 size=1920x1080
  track V1 video
    clip bg gen=title@1 at=00:00:00:00 dur=00:00:24:00
      set text=\"Atlas\" size=0.1
  track V2 video name=\"Lower thirds\"
  track S1 subtitle
    clip cap1 caption=\"The city is still asleep\" at=00:00:01:00 dur=00:00:04:15
    clip cap2 caption=\"First light on the valley road\" at=00:00:06:00 dur=00:00:04:12
    clip cap3 caption=\"We open before the city does\" at=00:00:16:00 dur=00:00:03:19
";

fn project(script: &str) -> Project {
    let catalog = Catalog::builtin();
    let project = parse_document(CLEAN, catalog)
        .unwrap_or_else(|error| panic!("{error:#?}"))
        .project;
    if script.is_empty() {
        return project;
    }
    apply_script(&project, catalog, script)
        .unwrap_or_else(|error| panic!("{error:#?}"))
        .project
}

fn run(project: &Project) -> CheckReport {
    let directory = TempDir::new().unwrap();
    check(project, directory.path())
}

fn with<'a>(report: &'a CheckReport, code: &str) -> Vec<&'a Finding> {
    report
        .findings
        .iter()
        .filter(|finding| finding.code == code)
        .collect()
}

fn row<'a>(report: &'a CheckReport, code: &str) -> &'a gauge_qc::Row {
    report
        .summary
        .rows
        .iter()
        .find(|row| row.code == code)
        .unwrap_or_else(|| panic!("no row {code}: {:#?}", report.summary))
}

/// The line boxes of Inter text centred at `x` with its bottom at `bottom`.
fn inter(text: &str, size: f64, x: f64, place: f64, y: f64) -> [f64; 4] {
    let style = TextStyle {
        family: "Inter".into(),
        size: size as f32,
        ..TextStyle::default()
    };
    let paragraph = ParagraphStyle {
        align: Align::Center,
        ..ParagraphStyle::default()
    };
    let [l, t, r, b] = layout(text, &style, &paragraph).bounds.map(f64::from);
    let height = b - t;
    let top = y - height * place;
    [x + l, top, x + r, top + height]
}

#[test]
fn a_caption_over_a_lower_third_overlaps_it_by_its_depth() {
    // The caption as the compositor draws it: Inter at 4.5% of the frame
    // height, its bottom at 95% of the frame.
    let caption = inter("We open before the city does", 48.6, 960.0, 1.0, 1026.0);
    // A lower third left of centre whose bottom is 8 px below the
    // caption's top. The title is centred on the frame, then moved.
    let title = inter("Atlas Coffee", 0.04 * 1080.0, 960.0, 0.5, 540.0);
    let (x, y) = (-0.18, (caption[1] + 8.0 - title[3]) / 1080.0);
    let script = format!(
        "overwrite gen=title at=00:00:15:00 dur=00:00:05:00 on=V2 as=lt1\n\
         set lt1 text=\"Atlas Coffee\" size=0.04 x={x} y={y:.7} name=\"Lower third\""
    );
    let report = run(&project(&script));
    let overlaps = with(&report, "text.overlap");
    assert_eq!(overlaps.len(), 1, "{:#?}", report.findings);
    let overlap = overlaps[0];
    assert_eq!(overlap.severity, Severity::Warning);
    assert_eq!(overlap.entity.as_deref(), Some("cap3"));
    assert_eq!(overlap.value, Some(8.0), "{overlap:?}");
    assert_eq!(overlap.unit.as_deref(), Some("px"));
    assert!(
        overlap
            .message
            .contains("caption `cap3` overlaps title \"Lower third\" (`lt1`) by 8 px"),
        "{}",
        overlap.message
    );
    // While both show: the caption's 16:00 to its end at 19:19.
    assert_eq!(overlap.sequence.as_deref(), Some("s1"));
    assert_eq!(overlap.at, Some(16.0));
    assert!((overlap.duration.unwrap() - (3.0 + 19.0 / 24.0)).abs() < 1e-9);
    assert_eq!(overlap.timecode.as_deref(), Some("00:00:16:00"));
    // The intersection, in fractions of the frame.
    let shifted = [title[0] + x * 1920.0, title[2] + x * 1920.0];
    let rect = overlap.rect.unwrap();
    let close = |a: f64, b: f64| (a - b).abs() < 0.01 / 1080.0;
    assert!(
        close(rect.x, shifted[0].max(caption[0]) / 1920.0),
        "{rect:?}"
    );
    assert!(
        close(
            rect.w,
            (shifted[1].min(caption[2]) - shifted[0].max(caption[0])) / 1920.0
        ),
        "{rect:?}"
    );
    assert!(close(rect.y, caption[1] / 1080.0), "{rect:?}");
    assert!(close(rect.h, 8.0 / 1080.0), "{rect:?}");

    let overlap_row = row(&report, "text.overlap");
    assert!(!overlap_row.passed);
    assert_eq!(overlap_row.value, "1 at 00:00:16:00");
    assert_eq!(overlap_row.at, Some(16.0));
    assert_eq!(overlap_row.count, 1);
    assert_eq!(overlap_row.blocking, 0);
    assert_eq!(report.summary.passed, report.summary.total - 1);
    // A warning, not a block: the cut still delivers.
    assert!(report.valid);

    // Raised clear of the caption, nothing overlaps.
    let lifted = format!("{script}\nset lt1 y={:.7}", y - 12.0 / 1080.0);
    let report = run(&project(&lifted));
    assert!(
        with(&report, "text.overlap").is_empty(),
        "{:#?}",
        report.findings
    );
    assert!(row(&report, "text.overlap").passed);
}

#[test]
fn fast_short_and_crowded_captions_are_flagged() {
    // 43 characters in a second and a half; a caption up for half a
    // second (which also reads too fast); one that starts a frame after
    // the one before ends.
    let script = "set cap1 caption=\"Every cup by hand, since nineteen sixty-two\"\n\
                  trim cap1 out to=00:00:02:12\n\
                  trim cap2 out to=00:00:06:12\n\
                  overwrite caption=\"Roasted\" at=00:00:06:13 dur=00:00:02:00 on=S1 as=cap4";
    let report = run(&project(script));
    let fast = with(&report, "caption.reading_speed");
    assert_eq!(fast.len(), 2, "{:#?}", report.findings);
    assert_eq!(fast[0].entity.as_deref(), Some("cap1"));
    assert_eq!(fast[1].entity.as_deref(), Some("cap2"));
    assert_eq!(fast[1].value, Some(60.0));
    assert_eq!(fast[0].value, Some(28.7), "{:?}", fast[0]);
    assert_eq!(fast[0].limit, Some(17.0));
    assert_eq!(fast[0].unit.as_deref(), Some("cps"));
    assert_eq!(fast[0].at, Some(1.0));
    assert_eq!(fast[0].duration, Some(1.5));

    let short = with(&report, "caption.short");
    assert_eq!(short.len(), 1, "{:#?}", report.findings);
    assert_eq!(short[0].entity.as_deref(), Some("cap2"));
    assert_eq!(short[0].value, Some(0.5));
    assert_eq!(short[0].limit, Some(0.833));

    let gaps = with(&report, "caption.gap");
    assert_eq!(gaps.len(), 1, "{:#?}", report.findings);
    assert_eq!(gaps[0].entity.as_deref(), Some("cap4"));
    assert_eq!(gaps[0].value, Some(1.0));
    assert_eq!(gaps[0].timecode.as_deref(), Some("00:00:06:12"));
    assert!((gaps[0].duration.unwrap() - 1.0 / 24.0).abs() < 1e-9);

    for code in ["caption.reading_speed", "caption.short", "caption.gap"] {
        assert!(!row(&report, code).passed, "{code}");
    }
    assert_eq!(
        row(&report, "caption.reading_speed").value,
        "2 · first at 00:00:01:00"
    );
    assert_eq!(
        row(&report, "caption.reading_speed").limit.as_deref(),
        Some("≤ 17 cps")
    );
    // Back to back is fine.
    let chained = run(&project(
        "trim cap2 out to=00:00:06:12\noverwrite caption=\"Roasted\" at=00:00:10:12 dur=00:00:02:00 on=S1 as=cap4",
    ));
    assert!(
        with(&chained, "caption.gap").is_empty(),
        "{:#?}",
        chained.findings
    );
}

struct TestFont;

impl gauge_text::fonts::FontSource for TestFont {
    fn faces(&self) -> Vec<gauge_text::fonts::FaceInfo> {
        vec![gauge_text::fonts::FaceInfo {
            family: "Gauge Test Variable".into(),
            style: "Regular".into(),
            weight: 400,
            italic: false,
            index: 0,
            data: gauge_text::fonts::FaceData::Static(include_bytes!(
                "../../../../core/gauge-text/testdata/GaugeTestVariable.ttf"
            )),
            origin: "test",
            names: Vec::new(),
            color: false,
        }]
    }
}

/// A title of 50 capital I in the variable test font, at 0.1 of the frame's height: each is 32.4
/// pixels across at the font's default weight, or 1620 in all and inside title safe's 1728, and 54
/// at its heaviest, or 2700.
fn long_title(set: &str) -> Project {
    gauge_text::fonts::add_source(&TestFont);
    let text = "I".repeat(50);
    project(&format!(
        "set bg text=\"{text}\" font=\"Gauge Test Variable\" size=0.1 {set}"
    ))
}

/// Thirty 1s in Inter at 0.1 of the frame's height: 44 pixels each as they come, or 1318 in all
/// and inside title safe's 1728, and 70 each as tabular figures, or 2100.
#[test]
fn a_title_is_measured_with_its_features() {
    let safe = |set: &str| {
        let text = "1".repeat(30);
        let titled = project(&format!("set bg text=\"{text}\" size=0.1 {set}"));
        with(&run(&titled), "text.safe_area").len()
    };
    assert_eq!(safe(""), 0);
    assert_eq!(safe("features=tnum"), 1);
    // Off, or one Inter has not, it takes the room it did.
    assert_eq!(safe("features=-tnum"), 0);
    assert_eq!(safe("features=smcp"), 0);
}

#[test]
fn a_keyed_axis_is_measured_at_the_widest_it_reaches() {
    let safe = |set: &str| with(&run(&long_title(set)), "text.safe_area").len();
    // Starts inside, and only its end reaches outside: the first frame alone would pass it.
    let report = run(&long_title("wght={0f:400 24f:500}"));
    let outside = with(&report, "text.safe_area");
    assert_eq!(outside.len(), 1);
    let reach = outside[0].value.unwrap();
    assert!((reach - 54.0).abs() < 2.0, "{reach}");
    // Over and back again, it is the middle that reaches furthest.
    assert_eq!(safe("wght={0f:400 12f:900 24f:400}"), 1);
    // Keyed but in reach all along.
    assert_eq!(safe("wght={0f:100 24f:400}"), 0);
}

#[test]
fn text_outside_title_safe_is_flagged() {
    // A title pushed toward the top edge, and one far too wide.
    let script = "overwrite gen=title at=00:00:02:00 dur=00:00:02:00 on=V2 as=t2\n\
                  set t2 text=\"Top\" size=0.1 y=-0.47";
    let report = run(&project(script));
    let outside = with(&report, "text.safe_area");
    assert_eq!(outside.len(), 1, "{:#?}", report.findings);
    let finding = outside[0];
    assert_eq!(finding.entity.as_deref(), Some("t2"));
    assert!(finding.value.unwrap() > 0.0);
    assert_eq!(finding.at, Some(2.0));
    assert_eq!(finding.rect.unwrap().y, 0.0, "clipped to the frame");
    assert!(!row(&report, "text.safe_area").passed);
    assert_eq!(row(&report, "text.safe_area").value, "1 at 00:00:02:00");

    let wide = run(&project(
        "set cap1 caption=\"A caption that runs on and on across the whole of the frame and past its edges\"",
    ));
    let outside = with(&wide, "text.safe_area");
    assert!(
        outside
            .iter()
            .any(|finding| finding.entity.as_deref() == Some("cap1")),
        "{:#?}",
        wide.findings
    );
}

#[test]
fn the_check_is_deterministic_and_keeps_the_mcp_shape() {
    let script = "set cap1 caption=\"Every cup by hand, since nineteen sixty-two\"\n\
                  trim cap1 out to=00:00:02:12\n\
                  overwrite gen=title at=00:00:16:00 dur=00:00:02:00 on=V2 as=lt1\n\
                  set lt1 text=\"Atlas Coffee\" size=0.08 y=0.4";
    let project = project(script);
    let first = run(&project);
    let second = run(&project);
    assert_eq!(first, second);
    assert_eq!(
        serde_json::to_string(&first).unwrap(),
        serde_json::to_string(&second).unwrap()
    );
    assert!(!first.findings.is_empty());

    // MCP clients keep reading valid and findings, each with severity,
    // code, entity, and message.
    let json = first.to_json();
    assert_eq!(json["valid"], true);
    assert!(json.get("summary").is_none());
    for finding in json["findings"].as_array().unwrap() {
        for key in ["severity", "code", "entity", "message"] {
            assert!(finding.get(key).is_some(), "{key}: {finding}");
        }
        assert_eq!(finding["severity"], "warning");
    }
    // The full report carries the summary for the editor.
    let full = serde_json::to_value(&first).unwrap();
    assert_eq!(full["summary"]["total"], gauge_qc::qc::ROWS.len());
    assert!(full["summary"]["rows"][0].get("name").is_some());
}

#[test]
fn a_sequence_with_nothing_on_it_yet_is_said_and_blocks_nothing() {
    // A new project's first sequence is empty until something is cut into it, and work goes
    // on beside it: footage is imported, a guide is blocked in a sequence of its own.
    let project = project("sequence add s2 rate=24 size=1920x1080");
    let report = run(&project);
    assert!(report.valid, "{:#?}", report.findings);
    let empty = with(&report, "sequence.empty");
    assert_eq!(empty.len(), 1, "{:#?}", report.findings);
    assert_eq!(empty[0].severity, Severity::Info);
    assert_eq!(empty[0].entity.as_deref(), Some("s2"));
    assert_eq!(empty[0].sequence.as_deref(), Some("s2"));
    assert!(empty[0].message.contains("`s2`"), "{:?}", empty[0]);
    assert!(with(&report, "unrenderable").is_empty());
    // Nothing fails for it, so the rows the editor shows pass as they did.
    assert!(row(&report, "render").passed);
    assert_eq!(report.summary.blocking, 0);
}

/// What renders the sound is what QC asks whether it can be rendered: an EQ whose low cut moves
/// over the clip, which the mixer mixes, is not unrenderable.
#[test]
fn a_moving_eq_on_a_sound_is_renderable() {
    let directory = TempDir::new().unwrap();
    // A second of silence: QC reads no samples.
    let sound = directory.path().join("tone.wav");
    let samples = 48_000u32 * 2 * 2;
    let mut wav = Vec::new();
    wav.extend(b"RIFF");
    wav.extend((36 + samples).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes());
    wav.extend(2u16.to_le_bytes());
    wav.extend(48_000u32.to_le_bytes());
    wav.extend((48_000u32 * 4).to_le_bytes());
    wav.extend(4u16.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend(samples.to_le_bytes());
    wav.resize(wav.len() + samples as usize, 0);
    std::fs::write(&sound, wav).unwrap();
    let text = format!(
        "gauge 1\nproject name=\"QC\"\n\
         media m path=\"{}\" rate=24 dur=1s audio=2ch@48000\n\
         sequence s1 rate=24 size=1920x1080 audio=48000\n\
         \x20 track V1 video\n\
         \x20   clip bg gen=title@1 at=0f dur=24f\n\
         \x20     set text=\"Atlas\" size=0.1\n\
         \x20 track A1 audio\n\
         \x20   clip a1 media=m src=0f at=0f dur=24f\n\
         \x20     fx audio.eq lowcut_hz={{0f:40 24f:200}}\n",
        sound.display()
    );
    let project = parse_document(&text, Catalog::builtin())
        .unwrap_or_else(|error| panic!("{error:#?}"))
        .project;
    let report = check(&project, directory.path());
    assert!(
        with(&report, "unrenderable").is_empty(),
        "{:#?}",
        report.findings
    );
    assert!(row(&report, "render").passed);
}

#[test]
fn missing_media_blocks_and_is_counted() {
    let script =
        "media add m1 path=\"/nowhere/shot.mov\" rate=24 dur=00:00:10:00 video=1920x1080\n\
                  track add V0 video before=V1\n\
                  overwrite media=m1 at=00:00:00:00 dur=00:00:02:00 on=V0 as=v0";
    let report = run(&project(script));
    assert!(!report.valid);
    let missing = row(&report, "media");
    assert!(!missing.passed);
    assert_eq!(missing.blocking, 1);
    assert_eq!(
        report.summary.blocking,
        report
            .summary
            .rows
            .iter()
            .map(|row| row.blocking)
            .sum::<usize>()
    );
    assert!(report.summary.blocking >= 1);
    assert_eq!(
        with(&report, "missing_media")[0].message,
        "media `m1` is missing: no file at `/nowhere/shot.mov`"
    );

    // A file of the project is named as the document names it, not by
    // where the project folder is on this computer.
    let directory = TempDir::new().unwrap();
    let mut inside = project(script);
    let gone = directory.path().join("media").join("gone.mov");
    for media in inside
        .media
        .iter_mut()
        .filter(|media| media.id.as_str() == "m1")
    {
        media.path = gone.to_string_lossy().into_owned();
    }
    let report = check(&inside, directory.path());
    assert_eq!(
        with(&report, "missing_media")[0].message,
        format!(
            "media `m1` is missing: no file at `{}`",
            std::path::Path::new("media").join("gone.mov").display()
        )
    );
}

#[test]
fn cuts_nothing_has_heard_are_said_not_to_be_checked() {
    // A sound clip cut out of the middle of its media, which nothing has transcribed.
    let cut = project(
        "media add m1 path=\"talk.wav\" rate=24 dur=00:01:00:00 audio=2ch@48000\n\
         track add A1 audio\n\
         overwrite media=m1 src=00:00:10:00 at=00:00:00:00 dur=00:00:04:00 on=A1 as=a1",
    );
    let report = run(&cut);
    let unheard = with(&report, "cut.unheard");
    assert_eq!(unheard.len(), 1, "{:#?}", report.findings);
    assert_eq!(unheard[0].severity, Severity::Info);
    assert_eq!(unheard[0].entity.as_deref(), Some("m1"));
    assert_eq!(unheard[0].value, Some(2.0));
    assert!(
        unheard[0]
            .message
            .starts_with("2 cuts of `m1` were not checked for words"),
        "{}",
        unheard[0].message
    );
    // The row does not read as though it had looked and found none.
    let words = row(&report, "cut.in_word");
    assert!(words.passed);
    assert_eq!(words.value, "0 in words · 2 not checked");
    assert_eq!(words.count, 0);
    // With no sound cut there is nothing to say.
    let clean = run(&project(""));
    assert_eq!(row(&clean, "cut.in_word").value, "0 in words");
}

#[test]
fn invalid_kernel_dsl_code_blocks_delivery_naming_clip_and_transition() {
    let broken = project(
        "overwrite gen=solid@1 at=00:00:00:00 dur=00:00:02:00 on=V1 as=a1 color=#ff0000\n\
         overwrite gen=solid@1 at=00:00:02:00 dur=00:00:02:00 on=V1 as=a2 color=#0000ff\n\
         fx a1 add kernel.fx@1 code=\"vec4(not_a_symbol, 1.0)\"\n\
         transition add from=a1 to=a2 fx=kernel.transition@1 dur=12f as=tr1 code=\"mix(a, b, missing_var)\"",
    );
    let report = run(&broken);
    assert!(!report.valid);
    assert!(!row(&report, "render").passed);
    let errs = with(&report, "kernel.compile");
    assert_eq!(errs.len(), 2, "{:#?}", report.findings);
    assert!(errs.iter().all(|f| f.severity == Severity::Error));
    assert!(errs
        .iter()
        .any(|f| f.entity.as_deref() == Some("a1") && f.message.contains("effect #1")));
    assert!(errs.iter().any(|f| f.entity.as_deref() == Some("tr1")));

    // Disabling a broken clip effect clears its kernel.compile error.
    let disabled_fx = project(
        "overwrite gen=solid@1 at=00:00:00:00 dur=00:00:02:00 on=V1 as=a1 color=#ff0000\n\
         fx a1 add kernel.fx@1 code=\"vec4(not_a_symbol, 1.0)\"\n\
         fx a1 set 1 enabled=false",
    );
    let disabled_report = run(&disabled_fx);
    assert!(
        with(&disabled_report, "kernel.compile").is_empty(),
        "{:#?}",
        disabled_report.findings
    );

    // Valid inline DSL on both clip and transition passes cleanly.
    let valid = project(
        "overwrite gen=solid@1 at=00:00:00:00 dur=00:00:02:00 on=V1 as=a1 color=#ff0000\n\
         overwrite gen=solid@1 at=00:00:02:00 dur=00:00:02:00 on=V1 as=a2 color=#0000ff\n\
         fx a1 add kernel.fx@1 code=\"vec4(color.rgb * (1.0 + p0 * audio.y), color.a)\" p0=0.25\n\
         transition add from=a1 to=a2 fx=kernel.transition@1 dur=12f as=tr1 code=\"mix(a, b, smoothstep(0.0, 1.0, u))\"",
    );
    let clean = run(&valid);
    assert!(
        with(&clean, "kernel.compile").is_empty(),
        "{:#?}",
        clean.findings
    );
    assert!(row(&clean, "render").passed, "{:#?}", clean.findings);
}

#[test]
fn a_kernel_reading_scene_depth_where_none_is_given_is_warned_of() {
    // Footage and a transition are given no scene passes: what they read of one is nothing.
    let off_camera = project(
        "overwrite gen=solid@1 at=00:00:00:00 dur=00:00:02:00 on=V1 as=a1 color=#ff0000\n\
         overwrite gen=solid@1 at=00:00:02:00 dur=00:00:02:00 on=V1 as=a2 color=#0000ff\n\
         fx a1 add kernel.fx@1 code=\"vec4(color.rgb * depth(uv), color.a)\"\n\
         fx a2 add kernel.fx@1 stdlib=optics.depth_fog\n\
         transition add from=a1 to=a2 fx=kernel.transition@1 dur=12f as=tr1 code=\"mix(a, b, sample(normal, uv).r)\"",
    );
    let report = run(&off_camera);
    let warned = with(&report, "kernel.no_scene");
    assert_eq!(warned.len(), 3, "{:#?}", report.findings);
    assert!(warned.iter().all(|f| f.severity == Severity::Warning));
    assert!(warned
        .iter()
        .any(|f| f.entity.as_deref() == Some("a1") && f.message.contains("`depth`")));
    assert!(warned.iter().any(|f| f.entity.as_deref() == Some("a2")));
    assert!(warned
        .iter()
        .any(|f| f.entity.as_deref() == Some("tr1") && f.message.contains("`normal`")));
    // It still renders: the warning blocks nothing.
    assert!(report.valid, "{:#?}", report.findings);

    // On a camera the same program is given the scene, and nothing is said.
    let on_camera = project(
        "overwrite gen=camera@1 at=00:00:00:00 dur=00:00:02:00 on=V2 as=cam\n\
         fx cam add kernel.fx@1 code=\"vec4(color.rgb * depth(uv), color.a)\"",
    );
    let clean = run(&on_camera);
    assert!(
        with(&clean, "kernel.no_scene").is_empty(),
        "{:#?}",
        clean.findings
    );
}
