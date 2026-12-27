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
  world seconds=24
    output
      overlay bg kind=title start=0 dur=16934400000 text=\"Atlas\" style=\"{\\\"size\\\":\\\"0.1\\\"}\"
      overlay cap1 kind=subtitle start=705600000 dur=3263400000 text=\"The city is still asleep\"
      overlay cap2 kind=subtitle start=4233600000 dur=3175200000 text=\"First light on the valley road\"
      overlay cap3 kind=subtitle start=11289600000 dur=2675400000 text=\"We open before the city does\"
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
    // caption's top. `rect_norm` center is `(rx + rw/2, ry + rh/2) = (0.5 + x, 0.5 + y)`.
    let title = inter("Atlas Coffee", 0.04 * 1080.0, 960.0, 0.5, 540.0);
    let (x, y) = (-0.18, (caption[1] + 8.0 - title[3]) / 1080.0);
    let script = format!(
        "output overlay lt1 kind=title start=10584000000 dur=3528000000 rect={:.7},{:.7},1,1 text=\"Atlas Coffee\" style=\"{{\\\"size\\\":\\\"0.04\\\"}}\"",
        x, y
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
            .contains("caption `cap3` overlaps title `lt1` by 8 px"),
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
    let lifted = format!(
        "output overlay lt1 kind=title start=10584000000 dur=3528000000 rect={:.7},{:.7},1,1 text=\"Atlas Coffee\" style=\"{{\\\"size\\\":\\\"0.04\\\"}}\"",
        x,
        y - 12.0 / 1080.0
    );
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
    let f24 = 29_400_000_i64;
    let script = format!(
        "output overlay cap1 kind=subtitle start={} dur={} text=\"Every cup by hand, since nineteen sixty-two\"\n\
         output overlay cap2 kind=subtitle start={} dur={} text=\"First light on the valley road\"\n\
         output overlay cap4 kind=subtitle start={} dur={} text=\"Roasted\"",
        24 * f24,
        36 * f24,
        144 * f24,
        12 * f24,
        157 * f24,
        48 * f24,
    );
    let report = run(&project(&script));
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
    let chained = run(&project(&format!(
        "output overlay cap2 kind=subtitle start={} dur={} text=\"First light on the valley road\"\n\
         output overlay cap4 kind=subtitle start={} dur={} text=\"Roasted\"",
        144 * f24,
        12 * f24,
        156 * f24,
        48 * f24,
    )));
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
fn long_title_with_wght(wght: gauge_model::Param) -> Project {
    gauge_text::fonts::add_source(&TestFont);
    let text = "I".repeat(50);
    let mut p = project("");
    let ov = p.sequences[0]
        .world
        .as_mut()
        .unwrap()
        .output
        .as_deref_mut()
        .unwrap()
        .overlays
        .iter_mut()
        .find(|o| o.id == "bg")
        .unwrap();
    ov.text = Some(text);
    ov.style.insert("font".into(), "Gauge Test Variable".into());
    ov.style.insert("size".into(), "0.1".into());
    ov.params.insert("wght".into(), wght);
    p
}

/// Thirty 1s in Inter at 0.1 of the frame's height: 44 pixels each as they come, or 1318 in all
/// and inside title safe's 1728, and 70 each as tabular figures, or 2100.
#[test]
fn a_title_is_measured_with_its_features() {
    let safe = |features: Option<&str>| {
        let text = "1".repeat(30);
        let style = match features {
            Some(f) => format!("{{\\\"size\\\":\\\"0.1\\\",\\\"features\\\":\\\"{f}\\\"}}"),
            None => "{\\\"size\\\":\\\"0.1\\\"}".to_owned(),
        };
        let titled = project(&format!(
            "output overlay bg kind=title start=0 dur=16934400000 text=\"{text}\" style=\"{style}\""
        ));
        with(&run(&titled), "text.safe_area").len()
    };
    assert_eq!(safe(None), 0);
    assert_eq!(safe(Some("tnum")), 1);
    // Off, or one Inter has not, it takes the room it did.
    assert_eq!(safe(Some("-tnum")), 0);
    assert_eq!(safe(Some("smcp")), 0);
}

#[test]
fn a_keyed_axis_is_measured_at_the_widest_it_reaches() {
    use gauge_model::{Interp, Keyframe, Param, Rate, Value};
    let rate = Rate::FPS_24;
    let kf = |frames: &[(i64, f64)]| {
        Param::Animated(
            frames
                .iter()
                .map(|&(f, v)| Keyframe {
                    at: rate.time_of(f),
                    value: Value::Number(v),
                    interp: Interp::Linear,
                })
                .collect(),
        )
    };
    let safe = |frames: &[(i64, f64)]| {
        with(&run(&long_title_with_wght(kf(frames))), "text.safe_area").len()
    };
    // Starts inside, and only its end reaches outside: the first frame alone would pass it.
    let report = run(&long_title_with_wght(kf(&[(0, 400.0), (24, 500.0)])));
    let outside = with(&report, "text.safe_area");
    assert_eq!(outside.len(), 1);
    let reach = outside[0].value.unwrap();
    assert!((reach - 54.0).abs() < 2.0, "{reach}");
    // Over and back again, it is the middle that reaches furthest.
    assert_eq!(safe(&[(0, 400.0), (12, 900.0), (24, 400.0)]), 1);
    // Keyed but in reach all along.
    assert_eq!(safe(&[(0, 100.0), (24, 400.0)]), 0);
}

#[test]
fn text_outside_title_safe_is_flagged() {
    // A title pushed toward the top edge, and one far too wide.
    let script = "output overlay t2 kind=title start=1411200000 dur=1411200000 rect=0,-0.47,1,1 text=\"Top\" style=\"{\\\"size\\\":\\\"0.1\\\"}\"";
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
        "output overlay cap1 kind=subtitle start=705600000 dur=3263400000 text=\"A caption that runs on and on across the whole of the frame and past its edges\"",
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
    let f24 = 29_400_000_i64;
    let script = format!(
        "output overlay cap1 kind=subtitle start={} dur={} text=\"Every cup by hand, since nineteen sixty-two\"\n\
         output overlay lt1 kind=title start={} dur={} rect=0,0.4,1,1 text=\"Atlas Coffee\" style=\"{{\\\"size\\\":\\\"0.08\\\"}}\"",
        24 * f24,
        36 * f24,
        384 * f24,
        48 * f24,
    );
    let project = project(&script);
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

/// What renders the sound is what QC asks whether it can be rendered: a Layer-E audio.eq op
/// on a Layer-P audio_bed, which the mixer mixes, is not unrenderable.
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
         \x20 world seconds=1\n\
         \x20   physics\n\
         \x20     media_source a1 kind=audio_bed media=\"m\" pos=0,0,0 q=1,0,0,0 size=1,1 start=0 dur=705600000\n\
         \x20   output\n\
         \x20     overlay bg kind=title start=0 dur=705600000 text=\"Atlas\" style=\"{{\\\"size\\\":\\\"0.1\\\"}}\"\n\
         \x20     audio_op eq kind=audio.eq params=\"{{\\\"lowcut_hz\\\":120}}\"\n",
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
    let mut proj =
        project("media add m1 path=\"/nowhere/shot.mov\" rate=24 dur=00:00:10:00 video=1920x1080");
    proj.sequences[0]
        .world
        .as_mut()
        .unwrap()
        .physics_mut()
        .media_sources
        .push(gauge_model::world::MediaSourceDecl {
            id: "v0".into(),
            kind: gauge_model::world::MediaSourceKind::BackdropPlate,
            media_path: "m1".into(),
            duration_flicks: Some(1_411_200_000),
            ..Default::default()
        });
    let report = run(&proj);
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
    let mut inside = proj;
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
    // A sound source cut out of the middle of its media, which nothing has transcribed.
    let mut cut = project("media add m1 path=\"talk.wav\" rate=24 dur=00:01:00:00 audio=2ch@48000");
    cut.sequences[0]
        .world
        .as_mut()
        .unwrap()
        .physics_mut()
        .media_sources
        .push(gauge_model::world::MediaSourceDecl {
            id: "a1".into(),
            kind: gauge_model::world::MediaSourceKind::AudioBed,
            media_path: "m1".into(),
            source_in_flicks: 7_056_000_000,
            duration_flicks: Some(2_822_400_000),
            ..Default::default()
        });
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
        "output cut a1 observer=cam out=0 dur=1411200000 world=0\n\
         output cut tr1 observer=cam out=1411200000 dur=1411200000 world=1411200000 transition=kernel.transition trans_dur=352800000 trans_code=\"mix(a, b, missing_var)\"\n\
         output optical_op fx1 kind=kernel.fx code=\"vec4(not_a_symbol, 1.0)\"",
    );
    let report = run(&broken);
    assert!(!report.valid);
    assert!(!row(&report, "render").passed);
    let errs = with(&report, "kernel.compile");
    assert_eq!(errs.len(), 2, "{:#?}", report.findings);
    assert!(errs.iter().all(|f| f.severity == Severity::Error));
    assert!(errs.iter().any(|f| f.entity.as_deref() == Some("fx1")));
    assert!(errs.iter().any(|f| f.entity.as_deref() == Some("tr1")));

    // Disabling a broken optical_op clears its kernel.compile error.
    let disabled_fx = project(
        "output optical_op fx1 kind=kernel.fx code=\"vec4(not_a_symbol, 1.0)\" enabled=false",
    );
    let disabled_report = run(&disabled_fx);
    assert!(
        with(&disabled_report, "kernel.compile").is_empty(),
        "{:#?}",
        disabled_report.findings
    );

    // Valid inline DSL on both optical_op and cut transition passes cleanly.
    let valid = project(
        "output cut a1 observer=cam out=0 dur=1411200000 world=0\n\
         output cut tr1 observer=cam out=1411200000 dur=1411200000 world=1411200000 transition=kernel.transition trans_dur=352800000 trans_code=\"mix(a, b, smoothstep(0.0, 1.0, u))\"\n\
         output optical_op fx1 kind=kernel.fx code=\"vec4(color.rgb * (1.0 + p0 * audio.y), color.a)\" params=\"{\\\"p0\\\":0.25}\"",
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
    // A sequence with no 3D camera/world scene gives no scene passes to a transition or optical op.
    let off_camera = project(
        "output cut a1 observer=cam out=0 dur=1411200000 world=0\n\
         output cut tr1 observer=cam out=1411200000 dur=1411200000 world=1411200000 transition=kernel.transition trans_dur=352800000 trans_code=\"mix(a, b, sample(normal, uv).r)\"",
    );
    let report = run(&off_camera);
    let warned = with(&report, "kernel.no_scene");
    assert!(!warned.is_empty(), "{:#?}", report.findings);
    assert!(warned.iter().all(|f| f.severity == Severity::Warning));
    assert!(warned
        .iter()
        .any(|f| f.entity.as_deref() == Some("tr1") && f.message.contains("`normal`")));
    // It still renders: the warning blocks nothing.
    assert!(report.valid, "{:#?}", report.findings);
}
